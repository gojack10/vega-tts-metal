use crate::gpu::*;
use crate::llm_ops::*;

use ndarray::{Array1, Array2, Array3};
use std::hash::{Hash, Hasher};
use std::fs;
use std::io::{BufReader, BufWriter, Read, Write as IoWrite};
use std::path::Path;

pub const VOCAB_SIZE: usize = 155776;
pub const TRIM_OFFSET: usize = 151647; // First token ID in trimmed output vocab (im_end)
pub const TRIMMED_VOCAB: usize = 4107;  // 155753 - 151647 + 1 = IDs 151647..=155753

/// GPU weight buffers for one transformer layer.
pub struct GpuLayerWeights {
    pub wqkv: metal::Buffer,       // [4096, 1024] bf16
    pub wo: metal::Buffer,         // [1024, 2048] bf16
    pub w1: metal::Buffer,         // [3072, 1024] bf16
    pub w3: metal::Buffer,         // [3072, 1024] bf16
    pub w2: metal::Buffer,         // [1024, 3072] bf16
    pub attn_norm_w: metal::Buffer, // [1024] f32 (converted from bf16)
    pub ffn_norm_w: metal::Buffer,  // [1024] f32
    pub q_norm_w: Vec<f32>,         // [128] - CPU copy for per-head norm
    pub k_norm_w: Vec<f32>,         // [128] - CPU copy for per-head norm
    pub q_norm_w_gpu: metal::Buffer, // [128] f32 on GPU for per-head RMSNorm kernel
    pub k_norm_w_gpu: metal::Buffer, // [128] f32 on GPU for per-head RMSNorm kernel
    // f32 copies of weight matrices for cblas_sgemm during prefill
    pub wqkv_f32: Vec<f32>,        // [4096, 1024] f32
    pub wo_f32: Vec<f32>,          // [1024, 2048] f32
    pub w1_f32: Vec<f32>,          // [3072, 1024] f32
    pub w3_f32: Vec<f32>,          // [3072, 1024] f32
    pub w2_f32: Vec<f32>,          // [1024, 3072] f32
}

/// Run a single transformer layer using GPU matvec + GPU RMSNorm + GPU SiLU
/// + GPU RoPE + CPU attention.
/// x: [seq_len, DIM] as flat f32 on CPU.
/// Returns the updated x on CPU.
pub fn run_layer_gpu(
    gpu: &GpuContext,
    x: &Array2<f32>,
    gw: &GpuLayerWeights,
    _freqs_cis: &Array3<f32>,
    freqs_gpu: &metal::Buffer,
) -> Array2<f32> {
    let seq_len = x.nrows();

    // ========== ATTENTION ==========

    // 1. RMSNorm before attention (GPU)
    let x_flat = x.as_slice().unwrap();
    let x_buf = gpu.upload_f32(x_flat);
    let norm_out_buf = gpu.alloc_buffer((seq_len * DIM * 4) as u64);
    gpu.gpu_rms_norm(
        &x_buf,
        &gw.attn_norm_w,
        &norm_out_buf,
        seq_len as u32,
        DIM as u32,
        NORM_EPS,
    );

    // 2. Fused QKV projection (GPU matvec per row)
    // wqkv is [4096, 1024], we need x_norm[s,:] @ wqkv.T for each s
    // That's wqkv @ x_norm[s,:] for each s (since linear = input @ weight.T)
    // Actually: linear(input, weight) = input @ weight.T
    //   input[s,:] is [1024], weight is [4096, 1024]
    //   output[s,:] = weight @ input[s,:] which is [4096]
    // So for each row s, we do matvec with wqkv[4096, 1024] @ x_norm_row[1024] -> [4096]
    let x_norm_data = gpu.read_f32(&norm_out_buf, seq_len * DIM);
    let qkv_out_size = N_HEAD * HEAD_DIM + 2 * N_LOCAL_HEADS * HEAD_DIM; // 4096

    let mut qkv_flat = vec![0.0f32; seq_len * qkv_out_size];
    for s in 0..seq_len {
        let row_start = s * DIM;
        let row_end = row_start + DIM;
        let row_result = gpu.matvec_f32(
            &gw.wqkv,
            &x_norm_data[row_start..row_end],
            qkv_out_size,
            DIM,
        );
        qkv_flat[s * qkv_out_size..(s + 1) * qkv_out_size].copy_from_slice(&row_result);
    }

    // 3. Split Q, K, V
    let q_size = N_HEAD * HEAD_DIM; // 2048
    let kv_size = N_LOCAL_HEADS * HEAD_DIM; // 1024

    let mut q_3d = Array3::<f32>::zeros((seq_len, N_HEAD, HEAD_DIM));
    let mut k_3d = Array3::<f32>::zeros((seq_len, N_LOCAL_HEADS, HEAD_DIM));
    let mut v_3d = Array3::<f32>::zeros((seq_len, N_LOCAL_HEADS, HEAD_DIM));

    for s in 0..seq_len {
        let base = s * qkv_out_size;
        for i in 0..q_size {
            let h = i / HEAD_DIM;
            let d = i % HEAD_DIM;
            q_3d[[s, h, d]] = qkv_flat[base + i];
        }
        for i in 0..kv_size {
            let h = i / HEAD_DIM;
            let d = i % HEAD_DIM;
            k_3d[[s, h, d]] = qkv_flat[base + q_size + i];
            v_3d[[s, h, d]] = qkv_flat[base + q_size + kv_size + i];
        }
    }

    // 4. QK norm (per-head RMSNorm) - stay on CPU since it's cheap and per-head
    let q_normed = per_head_rms_norm(&q_3d, &Array1::from(gw.q_norm_w.clone()), NORM_EPS);
    let k_normed = per_head_rms_norm(&k_3d, &Array1::from(gw.k_norm_w.clone()), NORM_EPS);

    // 5. RoPE (GPU)
    let q_flat: Vec<f32> = q_normed.iter().cloned().collect();
    let k_flat_data: Vec<f32> = k_normed.iter().cloned().collect();

    let q_buf = gpu.upload_f32(&q_flat);
    let k_buf = gpu.upload_f32(&k_flat_data);
    let q_rope_buf = gpu.alloc_buffer((seq_len * N_HEAD * HEAD_DIM * 4) as u64);
    let k_rope_buf = gpu.alloc_buffer((seq_len * N_LOCAL_HEADS * HEAD_DIM * 4) as u64);

    gpu.gpu_rope(
        &q_buf,
        freqs_gpu,
        &q_rope_buf,
        seq_len as u32,
        N_HEAD as u32,
        HEAD_DIM as u32,
    );
    gpu.gpu_rope(
        &k_buf,
        freqs_gpu,
        &k_rope_buf,
        seq_len as u32,
        N_LOCAL_HEADS as u32,
        HEAD_DIM as u32,
    );

    let q_rope_data = gpu.read_f32(&q_rope_buf, seq_len * N_HEAD * HEAD_DIM);
    let k_rope_data = gpu.read_f32(&k_rope_buf, seq_len * N_LOCAL_HEADS * HEAD_DIM);

    let q_rope = Array3::from_shape_vec((seq_len, N_HEAD, HEAD_DIM), q_rope_data)
        .expect("reshape q_rope");
    let k_rope = Array3::from_shape_vec((seq_len, N_LOCAL_HEADS, HEAD_DIM), k_rope_data)
        .expect("reshape k_rope");

    // 6. GQA Causal Attention (CPU - most complex, small seq_len)
    let attn_out = gqa_causal_attention(&q_rope, &k_rope, &v_3d, N_HEAD, N_LOCAL_HEADS, HEAD_DIM);

    // 7. Output projection (GPU matvec) + residual
    // wo is [1024, 2048], attn_out[s,:] is [2048]
    // linear(attn_out, wo) = attn_out @ wo.T = for each s: wo @ attn_out[s,:]
    let attn_flat = attn_out.as_slice().unwrap();
    let attn_cols = N_HEAD * HEAD_DIM; // 2048
    let mut proj = Array2::<f32>::zeros((seq_len, DIM));
    for s in 0..seq_len {
        let row_start = s * attn_cols;
        let row_end = row_start + attn_cols;
        let row_result = gpu.matvec_f32(&gw.wo, &attn_flat[row_start..row_end], DIM, attn_cols);
        for j in 0..DIM {
            proj[[s, j]] = row_result[j];
        }
    }

    let h = x + &proj;

    // ========== FFN ==========

    // 8. RMSNorm before FFN (GPU)
    let h_flat = h.as_slice().unwrap();
    let h_buf = gpu.upload_f32(h_flat);
    let h_norm_buf = gpu.alloc_buffer((seq_len * DIM * 4) as u64);
    gpu.gpu_rms_norm(
        &h_buf,
        &gw.ffn_norm_w,
        &h_norm_buf,
        seq_len as u32,
        DIM as u32,
        NORM_EPS,
    );
    let h_norm_data = gpu.read_f32(&h_norm_buf, seq_len * DIM);

    // 9. SwiGLU (GPU matvec + GPU silu_mul)
    // gate = silu(w1 @ h_norm[s,:]) for each s, w1 is [3072, 1024]
    // up = w3 @ h_norm[s,:] for each s, w3 is [3072, 1024]
    let mut gate_flat = vec![0.0f32; seq_len * INTERMEDIATE_SIZE];
    let mut up_flat = vec![0.0f32; seq_len * INTERMEDIATE_SIZE];

    for s in 0..seq_len {
        let row_start = s * DIM;
        let row_end = row_start + DIM;
        let gate_row = gpu.matvec_f32(&gw.w1, &h_norm_data[row_start..row_end], INTERMEDIATE_SIZE, DIM);
        let up_row = gpu.matvec_f32(&gw.w3, &h_norm_data[row_start..row_end], INTERMEDIATE_SIZE, DIM);
        gate_flat[s * INTERMEDIATE_SIZE..(s + 1) * INTERMEDIATE_SIZE].copy_from_slice(&gate_row);
        up_flat[s * INTERMEDIATE_SIZE..(s + 1) * INTERMEDIATE_SIZE].copy_from_slice(&up_row);
    }

    // silu(gate) * up (GPU)
    let total_intermediate = (seq_len * INTERMEDIATE_SIZE) as u32;
    let gate_buf = gpu.upload_f32(&gate_flat);
    let up_buf = gpu.upload_f32(&up_flat);
    let gate_up_buf = gpu.alloc_buffer((seq_len * INTERMEDIATE_SIZE * 4) as u64);
    gpu.gpu_silu_mul(&gate_buf, &up_buf, &gate_up_buf, total_intermediate);
    let gate_up_data = gpu.read_f32(&gate_up_buf, seq_len * INTERMEDIATE_SIZE);

    // w2 @ gate_up[s,:] for each s, w2 is [1024, 3072]
    let mut ffn_out = Array2::<f32>::zeros((seq_len, DIM));
    for s in 0..seq_len {
        let row_start = s * INTERMEDIATE_SIZE;
        let row_end = row_start + INTERMEDIATE_SIZE;
        let ffn_row = gpu.matvec_f32(&gw.w2, &gate_up_data[row_start..row_end], DIM, INTERMEDIATE_SIZE);
        for j in 0..DIM {
            ffn_out[[s, j]] = ffn_row[j];
        }
    }

    // 10. Residual
    &h + &ffn_out
}

// =====================================================================
// KV Cache for autoregressive generation
// =====================================================================

/// KV cache for one slow transformer layer.
/// Stores K and V for all positions.
/// K: [N_LOCAL_HEADS, max_seq_len, HEAD_DIM]
/// V: [N_LOCAL_HEADS, max_seq_len, HEAD_DIM]
pub struct SlowKvCache {
    pub k: Vec<f32>, // flat: [N_LOCAL_HEADS * max_seq * HEAD_DIM]
    pub v: Vec<f32>,
    pub max_seq: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub len: usize, // current sequence length
}

impl SlowKvCache {
    pub fn new(n_heads: usize, max_seq: usize, head_dim: usize) -> Self {
        let size = n_heads * max_seq * head_dim;
        SlowKvCache {
            k: vec![0.0f32; size],
            v: vec![0.0f32; size],
            max_seq,
            n_heads,
            head_dim,
            len: 0,
        }
    }

    /// Append K/V vectors for one or more positions.
    /// k_new: [n_positions, n_heads * head_dim] (flat per position)
    /// v_new: [n_positions, n_heads * head_dim] (flat per position)
    pub fn append(&mut self, k_new: &[f32], v_new: &[f32], n_positions: usize) {
        let stride = self.n_heads * self.head_dim;
        assert_eq!(k_new.len(), n_positions * stride);
        assert_eq!(v_new.len(), n_positions * stride);

        for pos_offset in 0..n_positions {
            let pos = self.len + pos_offset;
            assert!(pos < self.max_seq, "KV cache overflow");
            for h in 0..self.n_heads {
                for d in 0..self.head_dim {
                    let new_idx = pos_offset * stride + h * self.head_dim + d;
                    let cache_idx = h * self.max_seq * self.head_dim + pos * self.head_dim + d;
                    self.k[cache_idx] = k_new[new_idx];
                    self.v[cache_idx] = v_new[new_idx];
                }
            }
        }
        self.len += n_positions;
    }

    /// Get K value at [head, pos, dim]
    #[inline]
    pub fn get_k(&self, h: usize, pos: usize, d: usize) -> f32 {
        self.k[h * self.max_seq * self.head_dim + pos * self.head_dim + d]
    }

    /// Get V value at [head, pos, dim]
    #[inline]
    pub fn get_v(&self, h: usize, pos: usize, d: usize) -> f32 {
        self.v[h * self.max_seq * self.head_dim + pos * self.head_dim + d]
    }
}

/// GPU-resident KV cache for one slow transformer layer.
/// Backed by Metal buffers in shared memory (unified memory on Apple Silicon).
/// K: [N_LOCAL_HEADS, max_seq_len, HEAD_DIM]
/// V: [N_LOCAL_HEADS, max_seq_len, HEAD_DIM]
pub struct GpuSlowKvCache {
    pub k_buf: metal::Buffer,
    pub v_buf: metal::Buffer,
    pub max_seq: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub len: usize,
}

impl GpuSlowKvCache {
    pub fn new(gpu: &GpuContext, n_heads: usize, max_seq: usize, head_dim: usize) -> Self {
        let size_bytes = (n_heads * max_seq * head_dim * std::mem::size_of::<f32>()) as u64;
        let k_buf = gpu.alloc_buffer(size_bytes);
        let v_buf = gpu.alloc_buffer(size_bytes);
        // Zero-initialize
        unsafe {
            std::ptr::write_bytes(k_buf.contents() as *mut u8, 0, size_bytes as usize);
            std::ptr::write_bytes(v_buf.contents() as *mut u8, 0, size_bytes as usize);
        }
        GpuSlowKvCache {
            k_buf,
            v_buf,
            max_seq,
            n_heads,
            head_dim,
            len: 0,
        }
    }

    /// Append K/V vectors for one or more positions directly into GPU buffers.
    /// k_new: [n_positions, n_heads * head_dim] (flat per position)
    /// v_new: [n_positions, n_heads * head_dim] (flat per position)
    pub fn append(&mut self, k_new: &[f32], v_new: &[f32], n_positions: usize) {
        let stride = self.n_heads * self.head_dim;
        assert_eq!(k_new.len(), n_positions * stride);
        assert_eq!(v_new.len(), n_positions * stride);

        let k_ptr = self.k_buf.contents() as *mut f32;
        let v_ptr = self.v_buf.contents() as *mut f32;

        for pos_offset in 0..n_positions {
            let pos = self.len + pos_offset;
            assert!(pos < self.max_seq, "GPU KV cache overflow");
            for h in 0..self.n_heads {
                let new_base = pos_offset * stride + h * self.head_dim;
                let cache_base = h * self.max_seq * self.head_dim + pos * self.head_dim;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        k_new.as_ptr().add(new_base),
                        k_ptr.add(cache_base),
                        self.head_dim,
                    );
                    std::ptr::copy_nonoverlapping(
                        v_new.as_ptr().add(new_base),
                        v_ptr.add(cache_base),
                        self.head_dim,
                    );
                }
            }
        }
        self.len += n_positions;
    }

    /// Snapshot only the filled K and V positions as raw byte vectors.
    /// Copies [n_heads, len, head_dim] instead of [n_heads, max_seq, head_dim].
    /// For len=285, max_seq=5300: copies only 5.4% of the data.
    pub fn snapshot(&self) -> (Vec<u8>, Vec<u8>) {
        let filled_per_head = self.len * self.head_dim * std::mem::size_of::<f32>();
        let full_stride = self.max_seq * self.head_dim * std::mem::size_of::<f32>();
        let total_filled = self.n_heads * filled_per_head;
        let mut k_data = vec![0u8; total_filled];
        let mut v_data = vec![0u8; total_filled];
        unsafe {
            let k_src = self.k_buf.contents() as *const u8;
            let v_src = self.v_buf.contents() as *const u8;
            for h in 0..self.n_heads {
                let src_offset = h * full_stride;
                let dst_offset = h * filled_per_head;
                std::ptr::copy_nonoverlapping(
                    k_src.add(src_offset),
                    k_data.as_mut_ptr().add(dst_offset),
                    filled_per_head,
                );
                std::ptr::copy_nonoverlapping(
                    v_src.add(src_offset),
                    v_data.as_mut_ptr().add(dst_offset),
                    filled_per_head,
                );
            }
        }
        (k_data, v_data)
    }

    /// Restore K and V buffer contents from a compact snapshot (only filled positions).
    /// Snapshot stores [n_heads, len, head_dim]; this scatters back into [n_heads, max_seq, head_dim].
    pub fn restore(&mut self, k_data: &[u8], v_data: &[u8], len: usize) {
        let filled_per_head = len * self.head_dim * std::mem::size_of::<f32>();
        let full_stride = self.max_seq * self.head_dim * std::mem::size_of::<f32>();
        let expected = self.n_heads * filled_per_head;
        assert_eq!(k_data.len(), expected, "k_data length mismatch");
        assert_eq!(v_data.len(), expected, "v_data length mismatch");
        unsafe {
            let k_dst = self.k_buf.contents() as *mut u8;
            let v_dst = self.v_buf.contents() as *mut u8;
            for h in 0..self.n_heads {
                let src_offset = h * filled_per_head;
                let dst_offset = h * full_stride;
                std::ptr::copy_nonoverlapping(
                    k_data.as_ptr().add(src_offset),
                    k_dst.add(dst_offset),
                    filled_per_head,
                );
                std::ptr::copy_nonoverlapping(
                    v_data.as_ptr().add(src_offset),
                    v_dst.add(dst_offset),
                    filled_per_head,
                );
            }
        }
        self.len = len;
    }
}

/// Snapshot of all slow transformer KV caches, capturing buffer contents and geometry.
pub struct KvSnapshot {
    /// Raw bytes for each layer's K buffer
    pub k_data: Vec<Vec<u8>>,
    /// Raw bytes for each layer's V buffer
    pub v_data: Vec<Vec<u8>>,
    /// Number of positions filled at snapshot time
    pub len: usize,
    /// Buffer geometry needed for restore
    pub n_heads: usize,
    pub max_seq: usize,
    pub head_dim: usize,
}

/// Snapshot all slow KV caches into a single KvSnapshot.
pub fn snapshot_kv_caches(caches: &[GpuSlowKvCache]) -> KvSnapshot {
    assert!(!caches.is_empty(), "no caches to snapshot");
    let first = &caches[0];
    let len = first.len;
    let n_heads = first.n_heads;
    let max_seq = first.max_seq;
    let head_dim = first.head_dim;

    let mut k_data = Vec::with_capacity(caches.len());
    let mut v_data = Vec::with_capacity(caches.len());
    for cache in caches {
        assert_eq!(cache.len, len, "all caches must have the same fill length");
        let (k, v) = cache.snapshot();
        k_data.push(k);
        v_data.push(v);
    }
    KvSnapshot { k_data, v_data, len, n_heads, max_seq, head_dim }
}

/// Restore all slow KV caches from a KvSnapshot.
/// If snapshot.max_seq == 0 (e.g. loaded from disk cache), the max_seq check is skipped.
pub fn restore_kv_caches(caches: &mut [GpuSlowKvCache], snapshot: &KvSnapshot) {
    assert_eq!(caches.len(), snapshot.k_data.len(), "cache count mismatch");
    for (i, cache) in caches.iter_mut().enumerate() {
        assert_eq!(cache.n_heads, snapshot.n_heads, "n_heads mismatch on layer {}", i);
        if snapshot.max_seq != 0 {
            assert_eq!(cache.max_seq, snapshot.max_seq, "max_seq mismatch on layer {}", i);
        }
        assert_eq!(cache.head_dim, snapshot.head_dim, "head_dim mismatch on layer {}", i);
        cache.restore(&snapshot.k_data[i], &snapshot.v_data[i], snapshot.len);
    }
}

// =====================================================================
// Cached Reference KV State (save/load to disk)
// =====================================================================

pub fn compute_ref_cache_hash(ref_codes_raw: &[i64], prosody_prefix: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for &v in ref_codes_raw { v.hash(&mut hasher); }
    prosody_prefix.hash(&mut hasher);
    hasher.finish()
}

pub fn save_ref_kv_cache(
    path: &Path,
    hash: u64,
    snapshot: &KvSnapshot,
    breath_snapshot: &KvSnapshot,
) -> std::io::Result<()> {
    let mut f = BufWriter::new(fs::File::create(path)?);
    f.write_all(b"FSKV0001")?;
    f.write_all(&hash.to_le_bytes())?;
    f.write_all(&(snapshot.k_data.len() as u32).to_le_bytes())?; // n_layers
    f.write_all(&(snapshot.n_heads as u32).to_le_bytes())?;
    f.write_all(&(snapshot.head_dim as u32).to_le_bytes())?;
    // Normal snapshot
    f.write_all(&(snapshot.len as u32).to_le_bytes())?;
    for layer in 0..snapshot.k_data.len() {
        f.write_all(&snapshot.k_data[layer])?;
        f.write_all(&snapshot.v_data[layer])?;
    }
    // Breath snapshot
    f.write_all(&(breath_snapshot.len as u32).to_le_bytes())?;
    for layer in 0..breath_snapshot.k_data.len() {
        f.write_all(&breath_snapshot.k_data[layer])?;
        f.write_all(&breath_snapshot.v_data[layer])?;
    }
    f.flush()?;
    Ok(())
}

pub fn load_ref_kv_cache(
    path: &Path,
    expected_hash: u64,
) -> Option<(KvSnapshot, KvSnapshot)> {
    let mut f = BufReader::new(fs::File::open(path).ok()?);
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).ok()?;
    if &magic != b"FSKV0001" { return None; }
    let mut buf8 = [0u8; 8];
    f.read_exact(&mut buf8).ok()?;
    let hash = u64::from_le_bytes(buf8);
    if hash != expected_hash { return None; }
    let mut buf4 = [0u8; 4];
    f.read_exact(&mut buf4).ok()?;
    let n_layers = u32::from_le_bytes(buf4) as usize;
    f.read_exact(&mut buf4).ok()?;
    let n_heads = u32::from_le_bytes(buf4) as usize;
    f.read_exact(&mut buf4).ok()?;
    let head_dim = u32::from_le_bytes(buf4) as usize;

    // Read normal snapshot
    f.read_exact(&mut buf4).ok()?;
    let len = u32::from_le_bytes(buf4) as usize;
    let layer_bytes = n_heads * len * head_dim * std::mem::size_of::<f32>();
    let mut k_data = Vec::with_capacity(n_layers);
    let mut v_data = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let mut k = vec![0u8; layer_bytes];
        let mut v = vec![0u8; layer_bytes];
        f.read_exact(&mut k).ok()?;
        f.read_exact(&mut v).ok()?;
        k_data.push(k);
        v_data.push(v);
    }
    let snapshot = KvSnapshot { k_data, v_data, len, n_heads, max_seq: 0, head_dim };

    // Read breath snapshot
    f.read_exact(&mut buf4).ok()?;
    let breath_len = u32::from_le_bytes(buf4) as usize;
    let breath_layer_bytes = n_heads * breath_len * head_dim * std::mem::size_of::<f32>();
    let mut bk_data = Vec::with_capacity(n_layers);
    let mut bv_data = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let mut k = vec![0u8; breath_layer_bytes];
        let mut v = vec![0u8; breath_layer_bytes];
        f.read_exact(&mut k).ok()?;
        f.read_exact(&mut v).ok()?;
        bk_data.push(k);
        bv_data.push(v);
    }
    let breath_snapshot = KvSnapshot { k_data: bk_data, v_data: bv_data, len: breath_len, n_heads, max_seq: 0, head_dim };

    Some((snapshot, breath_snapshot))
}


// =====================================================================
// Slow AR single-step with KV cache (for generation)
// =====================================================================

/// Pre-allocated scratch buffers for slow AR decode step, reused across all 28 layers.
/// Eliminates per-layer buffer allocation overhead.
pub struct SlowDecodeScratch {
    pub x_buf: metal::Buffer,          // [DIM]
    pub freqs_buf: metal::Buffer,      // [HEAD_DIM/2 * 2] -- largest freqs slice
    pub x_norm_buf: metal::Buffer,     // [DIM]
    pub qkv_buf: metal::Buffer,        // [qkv_out_size]
    pub q_normed_buf: metal::Buffer,   // [q_size]
    pub k_normed_buf: metal::Buffer,   // [kv_size]
    pub q_rope_buf: metal::Buffer,     // [q_size]
    pub k_rope_buf: metal::Buffer,     // [kv_size]
    pub attn_out_buf: metal::Buffer,   // [N_HEAD * HEAD_DIM]
    pub proj_buf: metal::Buffer,       // [DIM]
    pub h_buf: metal::Buffer,          // [DIM]
    pub h_norm_buf: metal::Buffer,     // [DIM]
    pub gate_buf: metal::Buffer,       // [INTERMEDIATE_SIZE]
    pub up_buf: metal::Buffer,         // [INTERMEDIATE_SIZE]
    pub gate_up_buf: metal::Buffer,    // [INTERMEDIATE_SIZE]
    pub ffn_out_buf: metal::Buffer,    // [DIM]
    pub output_buf: metal::Buffer,     // [DIM]
}

impl SlowDecodeScratch {
    pub fn new(gpu: &GpuContext) -> Self {
        let qkv_out_size = N_HEAD * HEAD_DIM + 2 * N_LOCAL_HEADS * HEAD_DIM;
        let q_size = N_HEAD * HEAD_DIM;
        let kv_size = N_LOCAL_HEADS * HEAD_DIM;
        SlowDecodeScratch {
            x_buf: gpu.alloc_buffer((DIM * 4) as u64),
            freqs_buf: gpu.alloc_buffer((HEAD_DIM / 2 * 2 * 4) as u64), // [HEAD_DIM/2, 2] f32
            x_norm_buf: gpu.alloc_buffer((DIM * 4) as u64),
            qkv_buf: gpu.alloc_buffer((qkv_out_size * 4) as u64),
            q_normed_buf: gpu.alloc_buffer((q_size * 4) as u64),
            k_normed_buf: gpu.alloc_buffer((kv_size * 4) as u64),
            q_rope_buf: gpu.alloc_buffer((q_size * 4) as u64),
            k_rope_buf: gpu.alloc_buffer((kv_size * 4) as u64),
            attn_out_buf: gpu.alloc_buffer((N_HEAD * HEAD_DIM * 4) as u64),
            proj_buf: gpu.alloc_buffer((DIM * 4) as u64),
            h_buf: gpu.alloc_buffer((DIM * 4) as u64),
            h_norm_buf: gpu.alloc_buffer((DIM * 4) as u64),
            gate_buf: gpu.alloc_buffer((INTERMEDIATE_SIZE * 4) as u64),
            up_buf: gpu.alloc_buffer((INTERMEDIATE_SIZE * 4) as u64),
            gate_up_buf: gpu.alloc_buffer((INTERMEDIATE_SIZE * 4) as u64),
            ffn_out_buf: gpu.alloc_buffer((DIM * 4) as u64),
            output_buf: gpu.alloc_buffer((DIM * 4) as u64),
        }
    }

    /// Write f32 data directly into a pre-allocated buffer via shared memory pointer.
    pub fn write_to_buf(buf: &metal::Buffer, data: &[f32]) {
        let dst = buf.contents() as *mut f32;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
        }
    }
}

pub struct PrefillScratch {
    pub x_buf: metal::Buffer,           // [max_seq, 1024] f32
    pub x_norm_buf: metal::Buffer,      // [max_seq, 1024] f32
    pub qkv_buf: metal::Buffer,         // [max_seq, 4096] f32
    pub q_buf: metal::Buffer,           // [max_seq, 2048] f32
    pub k_buf: metal::Buffer,           // [max_seq, 1024] f32
    pub v_buf: metal::Buffer,           // [max_seq, 1024] f32
    pub attn_out_buf: metal::Buffer,    // [max_seq, 2048] f32 (n_heads * head_dim)
    pub proj_buf: metal::Buffer,        // [max_seq, 1024] f32
    pub h_buf: metal::Buffer,           // [max_seq, 1024] f32
    pub h_norm_buf: metal::Buffer,      // [max_seq, 1024] f32
    pub gate_buf: metal::Buffer,        // [max_seq, 3072] f32
    pub up_buf: metal::Buffer,          // [max_seq, 3072] f32
    pub ffn_out_buf: metal::Buffer,     // [max_seq, 1024] f32
    pub output_buf: metal::Buffer,      // [max_seq, 1024] f32
}

impl PrefillScratch {
    pub fn new(gpu: &GpuContext, max_seq_len: usize) -> Self {
        let alloc = |size: usize| -> metal::Buffer {
            gpu.alloc_buffer((size * 4) as u64)
        };
        PrefillScratch {
            x_buf: alloc(max_seq_len * 1024),
            x_norm_buf: alloc(max_seq_len * 1024),
            qkv_buf: alloc(max_seq_len * 4096),
            q_buf: alloc(max_seq_len * 2048),
            k_buf: alloc(max_seq_len * 1024),
            v_buf: alloc(max_seq_len * 1024),
            attn_out_buf: alloc(max_seq_len * 2048),
            proj_buf: alloc(max_seq_len * 1024),
            h_buf: alloc(max_seq_len * 1024),
            h_norm_buf: alloc(max_seq_len * 1024),
            gate_buf: alloc(max_seq_len * 3072),
            up_buf: alloc(max_seq_len * 3072),
            ffn_out_buf: alloc(max_seq_len * 1024),
            output_buf: alloc(max_seq_len * 1024),
        }
    }
}

/// Run one slow transformer layer for a single token position, using GPU-resident KV cache
/// and pre-allocated scratch buffers.
/// x: [1, DIM] as flat f32 (single token hidden state)
/// Returns: [DIM] (the output hidden state)
///
/// SINGLE GPU sync per layer: all 15 ops fused into one command buffer.
/// scatter_kv kernel writes K/V into the cache on-GPU, eliminating the CPU round-trip.
pub fn run_slow_layer_step_gpu(
    gpu: &GpuContext,
    x: &[f32],           // [DIM]
    gw: &GpuLayerWeights,
    freqs_cis_at_pos: &[f32], // [HEAD_DIM/2, 2]
    kv_cache: &mut GpuSlowKvCache,
    scratch: &SlowDecodeScratch,
    layer_idx: usize,
    decode_step: usize,
) -> Vec<f32> {
    let qkv_out_size = N_HEAD * HEAD_DIM + 2 * N_LOCAL_HEADS * HEAD_DIM; // 4096
    let q_size = N_HEAD * HEAD_DIM;       // 2048
    let kv_size = N_LOCAL_HEADS * HEAD_DIM; // 1024

    let print_timing = decode_step == 0 && (layer_idx == 0 || layer_idx == N_LAYERS - 1);
    let t0 = std::time::Instant::now();

    // Write input data directly into pre-allocated buffers (no new buffer allocation)
    SlowDecodeScratch::write_to_buf(&scratch.x_buf, x);
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf, freqs_cis_at_pos);

    let t1 = std::time::Instant::now();

    let pos = kv_cache.len;
    let kv_len = pos + 1; // after we scatter, there will be kv_len entries
    kv_cache.len = kv_len; // update len now (scatter_kv will fill the data on GPU)

    let gqa_ratio = (N_HEAD / N_LOCAL_HEADS) as u32;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();

    // === SINGLE GPU Sync: All 15 ops in one command buffer ===
    let cmd = gpu.queue.new_command_buffer();
    let t_encode_start = std::time::Instant::now();

    // Op 1: RMSNorm (x -> x_norm)
    gpu.encode_rms_norm(cmd, &scratch.x_buf, &gw.attn_norm_w, &scratch.x_norm_buf, 1, DIM as u32, NORM_EPS);

    // Op 2: QKV matvec (x_norm -> qkv)
    gpu.encode_matvec(cmd, &gw.wqkv, &scratch.x_norm_buf, &scratch.qkv_buf, qkv_out_size as u32, DIM as u32);

    // Op 3: Per-head RMSNorm on Q (qkv[0..q_size] -> q_normed)
    {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&gpu.per_head_rms_norm_pipeline);
        enc.set_buffer(0, Some(&scratch.qkv_buf), 0);
        enc.set_buffer(1, Some(&gw.q_norm_w_gpu), 0);
        enc.set_buffer(2, Some(&scratch.q_normed_buf), 0);
        let head_dim_val = HEAD_DIM as u32;
        let eps_val = NORM_EPS;
        enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(4, std::mem::size_of::<f32>() as u64, &eps_val as *const f32 as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            metal::MTLSize::new(N_HEAD as u64, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
    }

    // Op 4: Per-head RMSNorm on K (qkv[q_size..q_size+kv_size] -> k_normed)
    {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&gpu.per_head_rms_norm_pipeline);
        enc.set_buffer(0, Some(&scratch.qkv_buf), (q_size * 4) as u64);
        enc.set_buffer(1, Some(&gw.k_norm_w_gpu), 0);
        enc.set_buffer(2, Some(&scratch.k_normed_buf), 0);
        let head_dim_val = HEAD_DIM as u32;
        let eps_val = NORM_EPS;
        enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(4, std::mem::size_of::<f32>() as u64, &eps_val as *const f32 as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            metal::MTLSize::new(N_LOCAL_HEADS as u64, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
    }

    // Op 5: Q RoPE (q_normed -> q_rope)
    {
        let half_dim = HEAD_DIM as u32 / 2;
        let total = 1u32 * N_HEAD as u32 * half_dim;
        let seq_len_val: u32 = 1;
        let n_heads_val: u32 = N_HEAD as u32;
        let head_dim_val: u32 = HEAD_DIM as u32;

        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&gpu.rope_pipeline);
        enc.set_buffer(0, Some(&scratch.q_normed_buf), 0);
        enc.set_buffer(1, Some(&scratch.freqs_buf), 0);
        enc.set_buffer(2, Some(&scratch.q_rope_buf), 0);
        enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &seq_len_val as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &n_heads_val as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
        let threads_per_group = std::cmp::min(total as u64, 256);
        let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
    }

    // Op 6: K RoPE (k_normed -> k_rope)
    {
        let half_dim = HEAD_DIM as u32 / 2;
        let total = 1u32 * N_LOCAL_HEADS as u32 * half_dim;
        let seq_len_val: u32 = 1;
        let n_heads_val: u32 = N_LOCAL_HEADS as u32;
        let head_dim_val: u32 = HEAD_DIM as u32;

        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&gpu.rope_pipeline);
        enc.set_buffer(0, Some(&scratch.k_normed_buf), 0);
        enc.set_buffer(1, Some(&scratch.freqs_buf), 0);
        enc.set_buffer(2, Some(&scratch.k_rope_buf), 0);
        enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &seq_len_val as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &n_heads_val as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
        let threads_per_group = std::cmp::min(total as u64, 256);
        let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
    }

    // Op 7: Scatter K/V into KV cache at position `pos`
    // K comes from k_rope_buf, V comes from qkv_buf at offset (q_size+kv_size)*4
    gpu.encode_scatter_kv(
        cmd,
        &scratch.k_rope_buf, 0,
        &scratch.qkv_buf, ((q_size + kv_size) * 4) as u64,
        &kv_cache.k_buf, &kv_cache.v_buf,
        N_LOCAL_HEADS as u32, HEAD_DIM as u32, kv_cache.max_seq as u32, pos as u32,
    );

    // Op 8: Attention (GPU kernel) — uses GPU-resident KV cache directly
    gpu.encode_attention(
        cmd, &scratch.q_rope_buf, &kv_cache.k_buf, &kv_cache.v_buf, &scratch.attn_out_buf,
        N_HEAD as u32, N_LOCAL_HEADS as u32, HEAD_DIM as u32,
        kv_len as u32, kv_cache.max_seq as u32, scale, gqa_ratio,
    );

    // Op 9: wo matvec (attn_out -> proj)
    gpu.encode_matvec(cmd, &gw.wo, &scratch.attn_out_buf, &scratch.proj_buf, DIM as u32, (N_HEAD * HEAD_DIM) as u32);

    // Op 10: Residual add (x + proj -> h)
    gpu.encode_add(cmd, &scratch.x_buf, &scratch.proj_buf, &scratch.h_buf, DIM as u32);

    // Op 11: FFN RMSNorm (h -> h_norm)
    gpu.encode_rms_norm(cmd, &scratch.h_buf, &gw.ffn_norm_w, &scratch.h_norm_buf, 1, DIM as u32, NORM_EPS);

    // Op 12: Gate matvec (h_norm -> gate)
    gpu.encode_matvec(cmd, &gw.w1, &scratch.h_norm_buf, &scratch.gate_buf, INTERMEDIATE_SIZE as u32, DIM as u32);

    // Op 13: Up matvec (h_norm -> up)
    gpu.encode_matvec(cmd, &gw.w3, &scratch.h_norm_buf, &scratch.up_buf, INTERMEDIATE_SIZE as u32, DIM as u32);

    // Op 14: SiLU*mul (gate, up -> gate_up)
    gpu.encode_silu_mul(cmd, &scratch.gate_buf, &scratch.up_buf, &scratch.gate_up_buf, INTERMEDIATE_SIZE as u32);

    // Op 15: Down matvec (gate_up -> ffn_out)
    gpu.encode_matvec(cmd, &gw.w2, &scratch.gate_up_buf, &scratch.ffn_out_buf, DIM as u32, INTERMEDIATE_SIZE as u32);

    // Op 16: Final residual add (h + ffn_out -> output)
    gpu.encode_add(cmd, &scratch.h_buf, &scratch.ffn_out_buf, &scratch.output_buf, DIM as u32);

    let t2 = std::time::Instant::now();

    // Single commit + wait for all 16 ops
    cmd.commit();
    cmd.wait_until_completed();

    let t3 = std::time::Instant::now();

    // Read back final output
    let result = gpu.read_f32(&scratch.output_buf, DIM);

    let t4 = std::time::Instant::now();

    if print_timing {
        println!(
            "  [slow layer {:2}] upload={:.3}ms encode={:.3}ms gpu_wait={:.3}ms readback={:.3}ms total={:.3}ms",
            layer_idx,
            t1.duration_since(t0).as_secs_f64() * 1000.0,
            t2.duration_since(t_encode_start).as_secs_f64() * 1000.0,
            t3.duration_since(t2).as_secs_f64() * 1000.0,
            t4.duration_since(t3).as_secs_f64() * 1000.0,
            t4.duration_since(t0).as_secs_f64() * 1000.0,
        );
    }

    result
}

/// Run ALL 28 slow transformer layers in a SINGLE command buffer.
/// Eliminates 27 GPU syncs per token by encoding all layers before committing.
/// Between layers, a blit copy transfers output_buf -> x_buf.
pub fn run_slow_decode_all_layers_gpu(
    gpu: &GpuContext,
    x: &[f32],
    gpu_layers: &[GpuLayerWeights],
    freqs_cis_at_pos: &[f32],
    kv_caches: &mut [GpuSlowKvCache],
    scratch: &SlowDecodeScratch,
    decode_step: usize,
) -> Vec<f32> {
    run_slow_decode_all_layers_gpu_inner(gpu, x, gpu_layers, freqs_cis_at_pos, kv_caches, scratch, decode_step, None).0
}

/// Inner version that optionally captures draft output after `draft_after_layer` layers.
/// Returns (full_output, Option<draft_output>).
pub fn run_slow_decode_all_layers_gpu_inner(
    gpu: &GpuContext,
    x: &[f32],
    gpu_layers: &[GpuLayerWeights],
    freqs_cis_at_pos: &[f32],
    kv_caches: &mut [GpuSlowKvCache],
    scratch: &SlowDecodeScratch,
    decode_step: usize,
    draft_after_layer: Option<(usize, &metal::Buffer)>, // (last_layer_idx, draft_buf)
) -> (Vec<f32>, Option<Vec<f32>>) {
    let qkv_out_size = N_HEAD * HEAD_DIM + 2 * N_LOCAL_HEADS * HEAD_DIM;
    let q_size = N_HEAD * HEAD_DIM;
    let kv_size = N_LOCAL_HEADS * HEAD_DIM;

    let t0 = std::time::Instant::now();

    // Write initial input and freqs to scratch buffers
    SlowDecodeScratch::write_to_buf(&scratch.x_buf, x);
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf, freqs_cis_at_pos);

    let t1 = std::time::Instant::now();

    let gqa_ratio = (N_HEAD / N_LOCAL_HEADS) as u32;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();

    // === SINGLE command buffer for ALL 28 layers ===
    let cmd = gpu.queue.new_command_buffer();

    for layer_idx in 0..N_LAYERS {
        let gw = &gpu_layers[layer_idx];
        let kv_cache = &mut kv_caches[layer_idx];

        let pos = kv_cache.len;
        let kv_len = pos + 1;
        kv_cache.len = kv_len;

        // Op 1: RMSNorm (x -> x_norm)
        gpu.encode_rms_norm(cmd, &scratch.x_buf, &gw.attn_norm_w, &scratch.x_norm_buf, 1, DIM as u32, NORM_EPS);

        // Op 2: QKV matvec
        gpu.encode_matvec(cmd, &gw.wqkv, &scratch.x_norm_buf, &scratch.qkv_buf, qkv_out_size as u32, DIM as u32);

        // Op 3: Per-head RMSNorm on Q
        {
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&gpu.per_head_rms_norm_pipeline);
            enc.set_buffer(0, Some(&scratch.qkv_buf), 0);
            enc.set_buffer(1, Some(&gw.q_norm_w_gpu), 0);
            enc.set_buffer(2, Some(&scratch.q_normed_buf), 0);
            let head_dim_val = HEAD_DIM as u32;
            let eps_val = NORM_EPS;
            enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
            enc.set_bytes(4, std::mem::size_of::<f32>() as u64, &eps_val as *const f32 as *const std::ffi::c_void);
            enc.dispatch_thread_groups(metal::MTLSize::new(N_HEAD as u64, 1, 1), metal::MTLSize::new(256, 1, 1));
            enc.end_encoding();
        }

        // Op 4: Per-head RMSNorm on K
        {
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&gpu.per_head_rms_norm_pipeline);
            enc.set_buffer(0, Some(&scratch.qkv_buf), (q_size * 4) as u64);
            enc.set_buffer(1, Some(&gw.k_norm_w_gpu), 0);
            enc.set_buffer(2, Some(&scratch.k_normed_buf), 0);
            let head_dim_val = HEAD_DIM as u32;
            let eps_val = NORM_EPS;
            enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
            enc.set_bytes(4, std::mem::size_of::<f32>() as u64, &eps_val as *const f32 as *const std::ffi::c_void);
            enc.dispatch_thread_groups(metal::MTLSize::new(N_LOCAL_HEADS as u64, 1, 1), metal::MTLSize::new(256, 1, 1));
            enc.end_encoding();
        }

        // Op 5: Q RoPE
        {
            let half_dim = HEAD_DIM as u32 / 2;
            let total = 1u32 * N_HEAD as u32 * half_dim;
            let seq_len_val: u32 = 1;
            let n_heads_val: u32 = N_HEAD as u32;
            let head_dim_val: u32 = HEAD_DIM as u32;
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&gpu.rope_pipeline);
            enc.set_buffer(0, Some(&scratch.q_normed_buf), 0);
            enc.set_buffer(1, Some(&scratch.freqs_buf), 0);
            enc.set_buffer(2, Some(&scratch.q_rope_buf), 0);
            enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &seq_len_val as *const u32 as *const std::ffi::c_void);
            enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &n_heads_val as *const u32 as *const std::ffi::c_void);
            enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
            let threads_per_group = std::cmp::min(total as u64, 256);
            let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
            enc.dispatch_thread_groups(metal::MTLSize::new(num_groups, 1, 1), metal::MTLSize::new(threads_per_group, 1, 1));
            enc.end_encoding();
        }

        // Op 6: K RoPE
        {
            let half_dim = HEAD_DIM as u32 / 2;
            let total = 1u32 * N_LOCAL_HEADS as u32 * half_dim;
            let seq_len_val: u32 = 1;
            let n_heads_val: u32 = N_LOCAL_HEADS as u32;
            let head_dim_val: u32 = HEAD_DIM as u32;
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&gpu.rope_pipeline);
            enc.set_buffer(0, Some(&scratch.k_normed_buf), 0);
            enc.set_buffer(1, Some(&scratch.freqs_buf), 0);
            enc.set_buffer(2, Some(&scratch.k_rope_buf), 0);
            enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &seq_len_val as *const u32 as *const std::ffi::c_void);
            enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &n_heads_val as *const u32 as *const std::ffi::c_void);
            enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
            let threads_per_group = std::cmp::min(total as u64, 256);
            let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
            enc.dispatch_thread_groups(metal::MTLSize::new(num_groups, 1, 1), metal::MTLSize::new(threads_per_group, 1, 1));
            enc.end_encoding();
        }

        // Op 7: Scatter K/V into KV cache
        gpu.encode_scatter_kv(
            cmd,
            &scratch.k_rope_buf, 0,
            &scratch.qkv_buf, ((q_size + kv_size) * 4) as u64,
            &kv_cache.k_buf, &kv_cache.v_buf,
            N_LOCAL_HEADS as u32, HEAD_DIM as u32, kv_cache.max_seq as u32, pos as u32,
        );

        // Op 8: Attention
        gpu.encode_attention(
            cmd, &scratch.q_rope_buf, &kv_cache.k_buf, &kv_cache.v_buf, &scratch.attn_out_buf,
            N_HEAD as u32, N_LOCAL_HEADS as u32, HEAD_DIM as u32,
            kv_len as u32, kv_cache.max_seq as u32, scale, gqa_ratio,
        );

        // Op 9: wo matvec
        gpu.encode_matvec(cmd, &gw.wo, &scratch.attn_out_buf, &scratch.proj_buf, DIM as u32, (N_HEAD * HEAD_DIM) as u32);

        // Op 10: Residual add (x + proj -> h)
        gpu.encode_add(cmd, &scratch.x_buf, &scratch.proj_buf, &scratch.h_buf, DIM as u32);

        // Op 11: FFN RMSNorm
        gpu.encode_rms_norm(cmd, &scratch.h_buf, &gw.ffn_norm_w, &scratch.h_norm_buf, 1, DIM as u32, NORM_EPS);

        // Op 12: Gate matvec
        gpu.encode_matvec(cmd, &gw.w1, &scratch.h_norm_buf, &scratch.gate_buf, INTERMEDIATE_SIZE as u32, DIM as u32);

        // Op 13: Up matvec
        gpu.encode_matvec(cmd, &gw.w3, &scratch.h_norm_buf, &scratch.up_buf, INTERMEDIATE_SIZE as u32, DIM as u32);

        // Op 14: SiLU*mul
        gpu.encode_silu_mul(cmd, &scratch.gate_buf, &scratch.up_buf, &scratch.gate_up_buf, INTERMEDIATE_SIZE as u32);

        // Op 15: Down matvec
        gpu.encode_matvec(cmd, &gw.w2, &scratch.gate_up_buf, &scratch.ffn_out_buf, DIM as u32, INTERMEDIATE_SIZE as u32);

        // Op 16: Final residual add (h + ffn_out -> output)
        gpu.encode_add(cmd, &scratch.h_buf, &scratch.ffn_out_buf, &scratch.output_buf, DIM as u32);

        // Between layers: blit copy output_buf -> x_buf for next layer's input
        if layer_idx < N_LAYERS - 1 {
            // Capture draft output after specified layer
            if let Some((draft_layer, draft_buf)) = &draft_after_layer {
                if layer_idx == *draft_layer {
                    let blit = cmd.new_blit_command_encoder();
                    blit.copy_from_buffer(
                        &scratch.output_buf, 0,
                        *draft_buf, 0,
                        (DIM * std::mem::size_of::<f32>()) as u64,
                    );
                    blit.end_encoding();
                }
            }
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_buffer(
                &scratch.output_buf, 0,
                &scratch.x_buf, 0,
                (DIM * std::mem::size_of::<f32>()) as u64,
            );
            blit.end_encoding();
        }
    }

    let t2 = std::time::Instant::now();

    // SINGLE commit + wait for all 28 layers (16 ops each + 27 blit copies)
    cmd.commit();
    cmd.wait_until_completed();

    let t3 = std::time::Instant::now();

    let result = gpu.read_f32(&scratch.output_buf, DIM);
    let draft_result = draft_after_layer.as_ref().map(|(_, draft_buf)| gpu.read_f32(draft_buf, DIM));

    let t4 = std::time::Instant::now();

    if decode_step == 0 {
        println!(
            "  [slow ALL {:2} layers] upload={:.3}ms encode={:.3}ms gpu_wait={:.3}ms readback={:.3}ms total={:.3}ms",
            N_LAYERS,
            t1.duration_since(t0).as_secs_f64() * 1000.0,
            t2.duration_since(t1).as_secs_f64() * 1000.0,
            t3.duration_since(t2).as_secs_f64() * 1000.0,
            t4.duration_since(t3).as_secs_f64() * 1000.0,
            t4.duration_since(t0).as_secs_f64() * 1000.0,
        );
    }

    (result, draft_result)
}

/// Pre-allocated scratch buffers for batched slow AR decode (B=2).
pub struct SlowDecodeScratchBatch2 {
    pub x_buf: metal::Buffer,
    pub x_norm_buf: metal::Buffer,
    pub qkv_buf: metal::Buffer,
    pub proj_buf: metal::Buffer,
    pub h_buf: metal::Buffer,
    pub h_norm_buf: metal::Buffer,
    pub gate_buf: metal::Buffer,
    pub up_buf: metal::Buffer,
    pub gate_up_buf: metal::Buffer,
    pub ffn_out_buf: metal::Buffer,
    pub output_buf: metal::Buffer,
    pub freqs_buf: [metal::Buffer; 2],
    pub q_normed_buf: [metal::Buffer; 2],
    pub k_normed_buf: [metal::Buffer; 2],
    pub q_rope_buf: [metal::Buffer; 2],
    pub k_rope_buf: [metal::Buffer; 2],
    pub attn_out_buf: [metal::Buffer; 2],
}

impl SlowDecodeScratchBatch2 {
    pub fn new(gpu: &GpuContext) -> Self {
        let qkv_out_size = N_HEAD * HEAD_DIM + 2 * N_LOCAL_HEADS * HEAD_DIM;
        let q_size = N_HEAD * HEAD_DIM;
        let kv_size = N_LOCAL_HEADS * HEAD_DIM;
        SlowDecodeScratchBatch2 {
            x_buf: gpu.alloc_buffer((2 * DIM * 4) as u64),
            x_norm_buf: gpu.alloc_buffer((2 * N_HEAD * HEAD_DIM * 4) as u64),
            qkv_buf: gpu.alloc_buffer((2 * qkv_out_size * 4) as u64),
            proj_buf: gpu.alloc_buffer((2 * DIM * 4) as u64),
            h_buf: gpu.alloc_buffer((2 * DIM * 4) as u64),
            h_norm_buf: gpu.alloc_buffer((2 * DIM * 4) as u64),
            gate_buf: gpu.alloc_buffer((2 * INTERMEDIATE_SIZE * 4) as u64),
            up_buf: gpu.alloc_buffer((2 * INTERMEDIATE_SIZE * 4) as u64),
            gate_up_buf: gpu.alloc_buffer((2 * INTERMEDIATE_SIZE * 4) as u64),
            ffn_out_buf: gpu.alloc_buffer((2 * DIM * 4) as u64),
            output_buf: gpu.alloc_buffer((2 * DIM * 4) as u64),
            freqs_buf: [
                gpu.alloc_buffer((HEAD_DIM / 2 * 2 * 4) as u64),
                gpu.alloc_buffer((HEAD_DIM / 2 * 2 * 4) as u64),
            ],
            q_normed_buf: [
                gpu.alloc_buffer((q_size * 4) as u64),
                gpu.alloc_buffer((q_size * 4) as u64),
            ],
            k_normed_buf: [
                gpu.alloc_buffer((kv_size * 4) as u64),
                gpu.alloc_buffer((kv_size * 4) as u64),
            ],
            q_rope_buf: [
                gpu.alloc_buffer((q_size * 4) as u64),
                gpu.alloc_buffer((q_size * 4) as u64),
            ],
            k_rope_buf: [
                gpu.alloc_buffer((kv_size * 4) as u64),
                gpu.alloc_buffer((kv_size * 4) as u64),
            ],
            attn_out_buf: [
                gpu.alloc_buffer((N_HEAD * HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((N_HEAD * HEAD_DIM * 4) as u64),
            ],
        }
    }
}

/// Pre-allocated scratch buffers for batched slow AR decode (B=3).
/// Packed layout for matvec: [elem0, elem1, elem2] contiguous.
/// Per-element buffers for non-batchable ops (RoPE, attention, scatter, QK norm).
pub struct SlowDecodeScratchBatch3 {
    // Packed buffers for batched matvec (3x size)
    pub x_buf: metal::Buffer,          // [3 * DIM]
    pub x_norm_buf: metal::Buffer,     // [3 * DIM]
    pub qkv_buf: metal::Buffer,        // [3 * qkv_out_size]
    pub proj_buf: metal::Buffer,       // [3 * DIM]
    pub h_buf: metal::Buffer,          // [3 * DIM]
    pub h_norm_buf: metal::Buffer,     // [3 * DIM]
    pub gate_buf: metal::Buffer,       // [3 * INTERMEDIATE_SIZE]
    pub up_buf: metal::Buffer,         // [3 * INTERMEDIATE_SIZE]
    pub gate_up_buf: metal::Buffer,    // [3 * INTERMEDIATE_SIZE]
    pub ffn_out_buf: metal::Buffer,    // [3 * DIM]
    pub output_buf: metal::Buffer,     // [3 * DIM]
    // Per-element buffers for non-batchable ops
    pub freqs_buf: [metal::Buffer; 3], // per-element RoPE freqs (supports different positions)
    pub q_normed_buf: [metal::Buffer; 3],
    pub k_normed_buf: [metal::Buffer; 3],
    pub q_rope_buf: [metal::Buffer; 3],
    pub k_rope_buf: [metal::Buffer; 3],
    pub attn_out_buf: [metal::Buffer; 3],
}

impl SlowDecodeScratchBatch3 {
    pub fn new(gpu: &GpuContext) -> Self {
        let qkv_out_size = N_HEAD * HEAD_DIM + 2 * N_LOCAL_HEADS * HEAD_DIM;
        let q_size = N_HEAD * HEAD_DIM;
        let kv_size = N_LOCAL_HEADS * HEAD_DIM;
        SlowDecodeScratchBatch3 {
            x_buf: gpu.alloc_buffer((3 * DIM * 4) as u64),
            x_norm_buf: gpu.alloc_buffer((3 * N_HEAD * HEAD_DIM * 4) as u64), // must fit packed attn outputs (2048 > DIM=1024)
            qkv_buf: gpu.alloc_buffer((3 * qkv_out_size * 4) as u64),
            proj_buf: gpu.alloc_buffer((3 * DIM * 4) as u64),
            h_buf: gpu.alloc_buffer((3 * DIM * 4) as u64),
            h_norm_buf: gpu.alloc_buffer((3 * DIM * 4) as u64),
            gate_buf: gpu.alloc_buffer((3 * INTERMEDIATE_SIZE * 4) as u64),
            up_buf: gpu.alloc_buffer((3 * INTERMEDIATE_SIZE * 4) as u64),
            gate_up_buf: gpu.alloc_buffer((3 * INTERMEDIATE_SIZE * 4) as u64),
            ffn_out_buf: gpu.alloc_buffer((3 * DIM * 4) as u64),
            output_buf: gpu.alloc_buffer((3 * DIM * 4) as u64),
            freqs_buf: [
                gpu.alloc_buffer((HEAD_DIM / 2 * 2 * 4) as u64),
                gpu.alloc_buffer((HEAD_DIM / 2 * 2 * 4) as u64),
                gpu.alloc_buffer((HEAD_DIM / 2 * 2 * 4) as u64),
            ],
            q_normed_buf: [
                gpu.alloc_buffer((q_size * 4) as u64),
                gpu.alloc_buffer((q_size * 4) as u64),
                gpu.alloc_buffer((q_size * 4) as u64),
            ],
            k_normed_buf: [
                gpu.alloc_buffer((kv_size * 4) as u64),
                gpu.alloc_buffer((kv_size * 4) as u64),
                gpu.alloc_buffer((kv_size * 4) as u64),
            ],
            q_rope_buf: [
                gpu.alloc_buffer((q_size * 4) as u64),
                gpu.alloc_buffer((q_size * 4) as u64),
                gpu.alloc_buffer((q_size * 4) as u64),
            ],
            k_rope_buf: [
                gpu.alloc_buffer((kv_size * 4) as u64),
                gpu.alloc_buffer((kv_size * 4) as u64),
                gpu.alloc_buffer((kv_size * 4) as u64),
            ],
            attn_out_buf: [
                gpu.alloc_buffer((N_HEAD * HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((N_HEAD * HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((N_HEAD * HEAD_DIM * 4) as u64),
            ],
        }
    }
}

/// Pre-allocated scratch buffers for batched slow AR decode (B=4).
/// Packed layout for matvec: [elem0, elem1, elem2, elem3] contiguous.
/// Per-element buffers for non-batchable ops (RoPE, attention, scatter, QK norm).
pub struct SlowDecodeScratchBatch4 {
    // Packed buffers for batched matvec (4x size)
    pub x_buf: metal::Buffer,          // [4 * DIM]
    pub x_norm_buf: metal::Buffer,     // [4 * DIM]
    pub qkv_buf: metal::Buffer,        // [4 * qkv_out_size]
    pub proj_buf: metal::Buffer,       // [4 * DIM]
    pub h_buf: metal::Buffer,          // [4 * DIM]
    pub h_norm_buf: metal::Buffer,     // [4 * DIM]
    pub gate_buf: metal::Buffer,       // [4 * INTERMEDIATE_SIZE]
    pub up_buf: metal::Buffer,         // [4 * INTERMEDIATE_SIZE]
    pub gate_up_buf: metal::Buffer,    // [4 * INTERMEDIATE_SIZE]
    pub ffn_out_buf: metal::Buffer,    // [4 * DIM]
    pub output_buf: metal::Buffer,     // [4 * DIM]
    // Per-element buffers for non-batchable ops
    pub freqs_buf: [metal::Buffer; 4], // per-element RoPE freqs (supports different positions)
    pub q_normed_buf: [metal::Buffer; 4],
    pub k_normed_buf: [metal::Buffer; 4],
    pub q_rope_buf: [metal::Buffer; 4],
    pub k_rope_buf: [metal::Buffer; 4],
    pub attn_out_buf: [metal::Buffer; 4],
}

impl SlowDecodeScratchBatch4 {
    pub fn new(gpu: &GpuContext) -> Self {
        let qkv_out_size = N_HEAD * HEAD_DIM + 2 * N_LOCAL_HEADS * HEAD_DIM;
        let q_size = N_HEAD * HEAD_DIM;
        let kv_size = N_LOCAL_HEADS * HEAD_DIM;
        SlowDecodeScratchBatch4 {
            x_buf: gpu.alloc_buffer((4 * DIM * 4) as u64),
            x_norm_buf: gpu.alloc_buffer((4 * N_HEAD * HEAD_DIM * 4) as u64), // must fit packed attn outputs (2048 > DIM=1024)
            qkv_buf: gpu.alloc_buffer((4 * qkv_out_size * 4) as u64),
            proj_buf: gpu.alloc_buffer((4 * DIM * 4) as u64),
            h_buf: gpu.alloc_buffer((4 * DIM * 4) as u64),
            h_norm_buf: gpu.alloc_buffer((4 * DIM * 4) as u64),
            gate_buf: gpu.alloc_buffer((4 * INTERMEDIATE_SIZE * 4) as u64),
            up_buf: gpu.alloc_buffer((4 * INTERMEDIATE_SIZE * 4) as u64),
            gate_up_buf: gpu.alloc_buffer((4 * INTERMEDIATE_SIZE * 4) as u64),
            ffn_out_buf: gpu.alloc_buffer((4 * DIM * 4) as u64),
            output_buf: gpu.alloc_buffer((4 * DIM * 4) as u64),
            freqs_buf: [
                gpu.alloc_buffer((HEAD_DIM / 2 * 2 * 4) as u64),
                gpu.alloc_buffer((HEAD_DIM / 2 * 2 * 4) as u64),
                gpu.alloc_buffer((HEAD_DIM / 2 * 2 * 4) as u64),
                gpu.alloc_buffer((HEAD_DIM / 2 * 2 * 4) as u64),
            ],
            q_normed_buf: [
                gpu.alloc_buffer((q_size * 4) as u64),
                gpu.alloc_buffer((q_size * 4) as u64),
                gpu.alloc_buffer((q_size * 4) as u64),
                gpu.alloc_buffer((q_size * 4) as u64),
            ],
            k_normed_buf: [
                gpu.alloc_buffer((kv_size * 4) as u64),
                gpu.alloc_buffer((kv_size * 4) as u64),
                gpu.alloc_buffer((kv_size * 4) as u64),
                gpu.alloc_buffer((kv_size * 4) as u64),
            ],
            q_rope_buf: [
                gpu.alloc_buffer((q_size * 4) as u64),
                gpu.alloc_buffer((q_size * 4) as u64),
                gpu.alloc_buffer((q_size * 4) as u64),
                gpu.alloc_buffer((q_size * 4) as u64),
            ],
            k_rope_buf: [
                gpu.alloc_buffer((kv_size * 4) as u64),
                gpu.alloc_buffer((kv_size * 4) as u64),
                gpu.alloc_buffer((kv_size * 4) as u64),
                gpu.alloc_buffer((kv_size * 4) as u64),
            ],
            attn_out_buf: [
                gpu.alloc_buffer((N_HEAD * HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((N_HEAD * HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((N_HEAD * HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((N_HEAD * HEAD_DIM * 4) as u64),
            ],
        }
    }
}

/// Run all 28 slow AR layers for 2 batch elements simultaneously.
/// Uses bf16_matvec_batch2 for 5 weight-bound ops per layer.
#[allow(clippy::too_many_arguments)]
pub fn run_slow_decode_all_layers_gpu_batch2(
    gpu: &GpuContext,
    x0: &[f32],
    x1: &[f32],
    gpu_layers: &[GpuLayerWeights],
    freqs_cis_at_pos_0: &[f32],
    freqs_cis_at_pos_1: &[f32],
    kv_caches_0: &mut [GpuSlowKvCache],
    kv_caches_1: &mut [GpuSlowKvCache],
    scratch: &SlowDecodeScratchBatch2,
    decode_step: usize,
) -> (Vec<f32>, Vec<f32>) {
    let qkv_out_size = N_HEAD * HEAD_DIM + 2 * N_LOCAL_HEADS * HEAD_DIM;
    let q_size = N_HEAD * HEAD_DIM;
    let kv_size = N_LOCAL_HEADS * HEAD_DIM;
    let attn_out_size = N_HEAD * HEAD_DIM;

    // Write packed input: [x0, x1] contiguous
    {
        let dst = scratch.x_buf.contents() as *mut f32;
        unsafe {
            std::ptr::copy_nonoverlapping(x0.as_ptr(), dst, DIM);
            std::ptr::copy_nonoverlapping(x1.as_ptr(), dst.add(DIM), DIM);
        }
    }
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf[0], freqs_cis_at_pos_0);
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf[1], freqs_cis_at_pos_1);

    let gqa_ratio = (N_HEAD / N_LOCAL_HEADS) as u32;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();

    let all_kv_caches: [&mut [GpuSlowKvCache]; 2] = unsafe {
        let kv0 = &mut *(kv_caches_0 as *mut [GpuSlowKvCache]);
        let kv1 = &mut *(kv_caches_1 as *mut [GpuSlowKvCache]);
        [kv0, kv1]
    };

    let cmd = gpu.queue.new_command_buffer();

    for layer_idx in 0..N_LAYERS {
        let gw = &gpu_layers[layer_idx];

        let pos: [usize; 2] = [
            all_kv_caches[0][layer_idx].len,
            all_kv_caches[1][layer_idx].len,
        ];
        let kv_len: [usize; 2] = [pos[0] + 1, pos[1] + 1];
        for elem in 0..2 {
            all_kv_caches[elem][layer_idx].len = kv_len[elem];
        }

        // RMSNorm (2 rows)
        gpu.encode_rms_norm(cmd, &scratch.x_buf, &gw.attn_norm_w, &scratch.x_norm_buf, 2, DIM as u32, NORM_EPS);

        // QKV batched matvec
        gpu.encode_matvec_batch2(cmd, &gw.wqkv, &scratch.x_norm_buf, &scratch.qkv_buf, qkv_out_size as u32, DIM as u32);

        // Per-element ops: QK norm, RoPE, scatter, attention
        for elem in 0..2usize {
            let qkv_base_offset = (elem * qkv_out_size * 4) as u64;

            // Per-head RMSNorm on Q
            {
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.per_head_rms_norm_pipeline);
                enc.set_buffer(0, Some(&scratch.qkv_buf), qkv_base_offset);
                enc.set_buffer(1, Some(&gw.q_norm_w_gpu), 0);
                enc.set_buffer(2, Some(&scratch.q_normed_buf[elem]), 0);
                let head_dim_val = HEAD_DIM as u32;
                let eps_val = NORM_EPS;
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<f32>() as u64, &eps_val as *const f32 as *const std::ffi::c_void);
                enc.dispatch_thread_groups(metal::MTLSize::new(N_HEAD as u64, 1, 1), metal::MTLSize::new(256, 1, 1));
                enc.end_encoding();
            }

            // Per-head RMSNorm on K
            {
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.per_head_rms_norm_pipeline);
                enc.set_buffer(0, Some(&scratch.qkv_buf), qkv_base_offset + (q_size * 4) as u64);
                enc.set_buffer(1, Some(&gw.k_norm_w_gpu), 0);
                enc.set_buffer(2, Some(&scratch.k_normed_buf[elem]), 0);
                let head_dim_val = HEAD_DIM as u32;
                let eps_val = NORM_EPS;
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<f32>() as u64, &eps_val as *const f32 as *const std::ffi::c_void);
                enc.dispatch_thread_groups(metal::MTLSize::new(N_LOCAL_HEADS as u64, 1, 1), metal::MTLSize::new(256, 1, 1));
                enc.end_encoding();
            }

            // Q RoPE
            {
                let half_dim = HEAD_DIM as u32 / 2;
                let total = 1u32 * N_HEAD as u32 * half_dim;
                let seq_len_val: u32 = 1;
                let n_heads_val: u32 = N_HEAD as u32;
                let head_dim_val: u32 = HEAD_DIM as u32;
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.rope_pipeline);
                enc.set_buffer(0, Some(&scratch.q_normed_buf[elem]), 0);
                enc.set_buffer(1, Some(&scratch.freqs_buf[elem]), 0);
                enc.set_buffer(2, Some(&scratch.q_rope_buf[elem]), 0);
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &seq_len_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &n_heads_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                let threads_per_group = std::cmp::min(total as u64, 256);
                let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
                enc.dispatch_thread_groups(metal::MTLSize::new(num_groups, 1, 1), metal::MTLSize::new(threads_per_group, 1, 1));
                enc.end_encoding();
            }

            // K RoPE
            {
                let half_dim = HEAD_DIM as u32 / 2;
                let total = 1u32 * N_LOCAL_HEADS as u32 * half_dim;
                let seq_len_val: u32 = 1;
                let n_heads_val: u32 = N_LOCAL_HEADS as u32;
                let head_dim_val: u32 = HEAD_DIM as u32;
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.rope_pipeline);
                enc.set_buffer(0, Some(&scratch.k_normed_buf[elem]), 0);
                enc.set_buffer(1, Some(&scratch.freqs_buf[elem]), 0);
                enc.set_buffer(2, Some(&scratch.k_rope_buf[elem]), 0);
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &seq_len_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &n_heads_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                let threads_per_group = std::cmp::min(total as u64, 256);
                let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
                enc.dispatch_thread_groups(metal::MTLSize::new(num_groups, 1, 1), metal::MTLSize::new(threads_per_group, 1, 1));
                enc.end_encoding();
            }

            // Scatter K/V
            let kv_cache = &all_kv_caches[elem][layer_idx];
            gpu.encode_scatter_kv(
                cmd,
                &scratch.k_rope_buf[elem], 0,
                &scratch.qkv_buf, qkv_base_offset + ((q_size + kv_size) * 4) as u64,
                &kv_cache.k_buf, &kv_cache.v_buf,
                N_LOCAL_HEADS as u32, HEAD_DIM as u32, kv_cache.max_seq as u32, pos[elem] as u32,
            );

            // Attention
            gpu.encode_attention(
                cmd, &scratch.q_rope_buf[elem], &kv_cache.k_buf, &kv_cache.v_buf, &scratch.attn_out_buf[elem],
                N_HEAD as u32, N_LOCAL_HEADS as u32, HEAD_DIM as u32,
                kv_len[elem] as u32, kv_cache.max_seq as u32, scale, gqa_ratio,
            );
        }

        // Blit attention outputs into packed buffer for batched wo matvec
        {
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_buffer(&scratch.attn_out_buf[0], 0, &scratch.x_norm_buf, 0, (attn_out_size * 4) as u64);
            blit.copy_from_buffer(&scratch.attn_out_buf[1], 0, &scratch.x_norm_buf, (attn_out_size * 4) as u64, (attn_out_size * 4) as u64);
            blit.end_encoding();
        }

        // wo batched matvec
        gpu.encode_matvec_batch2(cmd, &gw.wo, &scratch.x_norm_buf, &scratch.proj_buf, DIM as u32, (N_HEAD * HEAD_DIM) as u32);

        // Residual add
        gpu.encode_add(cmd, &scratch.x_buf, &scratch.proj_buf, &scratch.h_buf, (2 * DIM) as u32);

        // FFN RMSNorm (2 rows)
        gpu.encode_rms_norm(cmd, &scratch.h_buf, &gw.ffn_norm_w, &scratch.h_norm_buf, 2, DIM as u32, NORM_EPS);

        // Gate, Up, SiLU*mul, Down
        gpu.encode_matvec_batch2(cmd, &gw.w1, &scratch.h_norm_buf, &scratch.gate_buf, INTERMEDIATE_SIZE as u32, DIM as u32);
        gpu.encode_matvec_batch2(cmd, &gw.w3, &scratch.h_norm_buf, &scratch.up_buf, INTERMEDIATE_SIZE as u32, DIM as u32);
        gpu.encode_silu_mul(cmd, &scratch.gate_buf, &scratch.up_buf, &scratch.gate_up_buf, (2 * INTERMEDIATE_SIZE) as u32);
        gpu.encode_matvec_batch2(cmd, &gw.w2, &scratch.gate_up_buf, &scratch.ffn_out_buf, DIM as u32, INTERMEDIATE_SIZE as u32);

        // Final residual add
        gpu.encode_add(cmd, &scratch.h_buf, &scratch.ffn_out_buf, &scratch.output_buf, (2 * DIM) as u32);

        // Between layers: copy output -> x
        if layer_idx < N_LAYERS - 1 {
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_buffer(&scratch.output_buf, 0, &scratch.x_buf, 0, (2 * DIM * std::mem::size_of::<f32>()) as u64);
            blit.end_encoding();
        }
    }

    cmd.commit();
    cmd.wait_until_completed();

    let packed = gpu.read_f32(&scratch.output_buf, 2 * DIM);
    let output_0 = packed[..DIM].to_vec();
    let output_1 = packed[DIM..].to_vec();

    if decode_step == 0 {
        println!("  [slow ALL {:2} layers BATCH2] completed", N_LAYERS);
    }

    (output_0, output_1)
}

/// Run all 28 slow AR layers for 3 batch elements simultaneously.
/// Uses bf16_matvec_batch3 for 5 weight-bound ops per layer (QKV, wo, gate, up, down).
/// Per-element dispatch for QK norm, RoPE, scatter_kv, and attention.
///
/// x0, x1, x2: [DIM] f32 inputs for each batch element
/// kv_caches_0/1/2: separate KV cache arrays (28 layers each)
/// freqs_cis_at_pos_0/1/2: per-element RoPE frequencies (supports different KV positions)
/// Returns: (output_0, output_1, output_2) each [DIM] f32
#[allow(clippy::too_many_arguments)]
pub fn run_slow_decode_all_layers_gpu_batch3(
    gpu: &GpuContext,
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    gpu_layers: &[GpuLayerWeights],
    freqs_cis_at_pos_0: &[f32],
    freqs_cis_at_pos_1: &[f32],
    freqs_cis_at_pos_2: &[f32],
    kv_caches_0: &mut [GpuSlowKvCache],
    kv_caches_1: &mut [GpuSlowKvCache],
    kv_caches_2: &mut [GpuSlowKvCache],
    scratch: &SlowDecodeScratchBatch3,
    decode_step: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let qkv_out_size = N_HEAD * HEAD_DIM + 2 * N_LOCAL_HEADS * HEAD_DIM;
    let q_size = N_HEAD * HEAD_DIM;
    let kv_size = N_LOCAL_HEADS * HEAD_DIM;
    let attn_out_size = N_HEAD * HEAD_DIM;

    // Write packed input: [x0, x1, x2] contiguous
    {
        let dst = scratch.x_buf.contents() as *mut f32;
        unsafe {
            std::ptr::copy_nonoverlapping(x0.as_ptr(), dst, DIM);
            std::ptr::copy_nonoverlapping(x1.as_ptr(), dst.add(DIM), DIM);
            std::ptr::copy_nonoverlapping(x2.as_ptr(), dst.add(2 * DIM), DIM);
        }
    }
    // Write per-element RoPE frequencies (supports different positions)
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf[0], freqs_cis_at_pos_0);
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf[1], freqs_cis_at_pos_1);
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf[2], freqs_cis_at_pos_2);

    let gqa_ratio = (N_HEAD / N_LOCAL_HEADS) as u32;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();

    let all_kv_caches: [&mut [GpuSlowKvCache]; 3] = unsafe {
        let kv0 = &mut *(kv_caches_0 as *mut [GpuSlowKvCache]);
        let kv1 = &mut *(kv_caches_1 as *mut [GpuSlowKvCache]);
        let kv2 = &mut *(kv_caches_2 as *mut [GpuSlowKvCache]);
        [kv0, kv1, kv2]
    };

    let cmd = gpu.queue.new_command_buffer();

    for layer_idx in 0..N_LAYERS {
        let gw = &gpu_layers[layer_idx];

        // Per-element positions (supports different KV lengths from different text prefill)
        let pos: [usize; 3] = [
            all_kv_caches[0][layer_idx].len,
            all_kv_caches[1][layer_idx].len,
            all_kv_caches[2][layer_idx].len,
        ];
        let kv_len: [usize; 3] = [pos[0] + 1, pos[1] + 1, pos[2] + 1];
        for elem in 0..3 {
            all_kv_caches[elem][layer_idx].len = kv_len[elem];
        }

        // Op 1: RMSNorm (batched as 3 rows)
        gpu.encode_rms_norm(cmd, &scratch.x_buf, &gw.attn_norm_w, &scratch.x_norm_buf, 3, DIM as u32, NORM_EPS);

        // Op 2: QKV batched matvec (reads weights once, produces [qkv0, qkv1, qkv2])
        gpu.encode_matvec_batch3(cmd, &gw.wqkv, &scratch.x_norm_buf, &scratch.qkv_buf, qkv_out_size as u32, DIM as u32);

        // Per-element ops: QK norm, RoPE, scatter, attention
        for elem in 0..3usize {
            let qkv_base_offset = (elem * qkv_out_size * 4) as u64;

            // Op 3: Per-head RMSNorm on Q
            {
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.per_head_rms_norm_pipeline);
                enc.set_buffer(0, Some(&scratch.qkv_buf), qkv_base_offset);
                enc.set_buffer(1, Some(&gw.q_norm_w_gpu), 0);
                enc.set_buffer(2, Some(&scratch.q_normed_buf[elem]), 0);
                let head_dim_val = HEAD_DIM as u32;
                let eps_val = NORM_EPS;
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<f32>() as u64, &eps_val as *const f32 as *const std::ffi::c_void);
                enc.dispatch_thread_groups(metal::MTLSize::new(N_HEAD as u64, 1, 1), metal::MTLSize::new(256, 1, 1));
                enc.end_encoding();
            }

            // Op 4: Per-head RMSNorm on K
            {
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.per_head_rms_norm_pipeline);
                enc.set_buffer(0, Some(&scratch.qkv_buf), qkv_base_offset + (q_size * 4) as u64);
                enc.set_buffer(1, Some(&gw.k_norm_w_gpu), 0);
                enc.set_buffer(2, Some(&scratch.k_normed_buf[elem]), 0);
                let head_dim_val = HEAD_DIM as u32;
                let eps_val = NORM_EPS;
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<f32>() as u64, &eps_val as *const f32 as *const std::ffi::c_void);
                enc.dispatch_thread_groups(metal::MTLSize::new(N_LOCAL_HEADS as u64, 1, 1), metal::MTLSize::new(256, 1, 1));
                enc.end_encoding();
            }

            // Op 5: Q RoPE (per-element freqs for different positions)
            {
                let half_dim = HEAD_DIM as u32 / 2;
                let total = 1u32 * N_HEAD as u32 * half_dim;
                let seq_len_val: u32 = 1;
                let n_heads_val: u32 = N_HEAD as u32;
                let head_dim_val: u32 = HEAD_DIM as u32;
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.rope_pipeline);
                enc.set_buffer(0, Some(&scratch.q_normed_buf[elem]), 0);
                enc.set_buffer(1, Some(&scratch.freqs_buf[elem]), 0);
                enc.set_buffer(2, Some(&scratch.q_rope_buf[elem]), 0);
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &seq_len_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &n_heads_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                let threads_per_group = std::cmp::min(total as u64, 256);
                let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
                enc.dispatch_thread_groups(metal::MTLSize::new(num_groups, 1, 1), metal::MTLSize::new(threads_per_group, 1, 1));
                enc.end_encoding();
            }

            // Op 6: K RoPE (per-element freqs)
            {
                let half_dim = HEAD_DIM as u32 / 2;
                let total = 1u32 * N_LOCAL_HEADS as u32 * half_dim;
                let seq_len_val: u32 = 1;
                let n_heads_val: u32 = N_LOCAL_HEADS as u32;
                let head_dim_val: u32 = HEAD_DIM as u32;
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.rope_pipeline);
                enc.set_buffer(0, Some(&scratch.k_normed_buf[elem]), 0);
                enc.set_buffer(1, Some(&scratch.freqs_buf[elem]), 0);
                enc.set_buffer(2, Some(&scratch.k_rope_buf[elem]), 0);
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &seq_len_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &n_heads_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                let threads_per_group = std::cmp::min(total as u64, 256);
                let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
                enc.dispatch_thread_groups(metal::MTLSize::new(num_groups, 1, 1), metal::MTLSize::new(threads_per_group, 1, 1));
                enc.end_encoding();
            }

            // Op 7: Scatter K/V into per-element KV cache (per-element position)
            let kv_cache = &all_kv_caches[elem][layer_idx];
            gpu.encode_scatter_kv(
                cmd,
                &scratch.k_rope_buf[elem], 0,
                &scratch.qkv_buf, qkv_base_offset + ((q_size + kv_size) * 4) as u64,
                &kv_cache.k_buf, &kv_cache.v_buf,
                N_LOCAL_HEADS as u32, HEAD_DIM as u32, kv_cache.max_seq as u32, pos[elem] as u32,
            );

            // Op 8: Attention (per-element kv_len)
            gpu.encode_attention(
                cmd, &scratch.q_rope_buf[elem], &kv_cache.k_buf, &kv_cache.v_buf, &scratch.attn_out_buf[elem],
                N_HEAD as u32, N_LOCAL_HEADS as u32, HEAD_DIM as u32,
                kv_len[elem] as u32, kv_cache.max_seq as u32, scale, gqa_ratio,
            );
        }

        // Blit-copy attention outputs into packed buffer for batched wo matvec
        {
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_buffer(
                &scratch.attn_out_buf[0], 0,
                &scratch.x_norm_buf, 0,
                (attn_out_size * 4) as u64,
            );
            blit.copy_from_buffer(
                &scratch.attn_out_buf[1], 0,
                &scratch.x_norm_buf, (attn_out_size * 4) as u64,
                (attn_out_size * 4) as u64,
            );
            blit.copy_from_buffer(
                &scratch.attn_out_buf[2], 0,
                &scratch.x_norm_buf, (2 * attn_out_size * 4) as u64,
                (attn_out_size * 4) as u64,
            );
            blit.end_encoding();
        }

        // Op 9: wo batched matvec
        gpu.encode_matvec_batch3(cmd, &gw.wo, &scratch.x_norm_buf, &scratch.proj_buf, DIM as u32, (N_HEAD * HEAD_DIM) as u32);

        // Op 10: Residual add (x + proj -> h), tripled n
        gpu.encode_add(cmd, &scratch.x_buf, &scratch.proj_buf, &scratch.h_buf, (3 * DIM) as u32);

        // Op 11: FFN RMSNorm, 3 rows
        gpu.encode_rms_norm(cmd, &scratch.h_buf, &gw.ffn_norm_w, &scratch.h_norm_buf, 3, DIM as u32, NORM_EPS);

        // Op 12: Gate batched matvec
        gpu.encode_matvec_batch3(cmd, &gw.w1, &scratch.h_norm_buf, &scratch.gate_buf, INTERMEDIATE_SIZE as u32, DIM as u32);

        // Op 13: Up batched matvec
        gpu.encode_matvec_batch3(cmd, &gw.w3, &scratch.h_norm_buf, &scratch.up_buf, INTERMEDIATE_SIZE as u32, DIM as u32);

        // Op 14: SiLU*mul, tripled n
        gpu.encode_silu_mul(cmd, &scratch.gate_buf, &scratch.up_buf, &scratch.gate_up_buf, (3 * INTERMEDIATE_SIZE) as u32);

        // Op 15: Down batched matvec
        gpu.encode_matvec_batch3(cmd, &gw.w2, &scratch.gate_up_buf, &scratch.ffn_out_buf, DIM as u32, INTERMEDIATE_SIZE as u32);

        // Op 16: Final residual add, tripled n
        gpu.encode_add(cmd, &scratch.h_buf, &scratch.ffn_out_buf, &scratch.output_buf, (3 * DIM) as u32);

        // Between layers: blit copy output_buf -> x_buf
        if layer_idx < N_LAYERS - 1 {
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_buffer(
                &scratch.output_buf, 0,
                &scratch.x_buf, 0,
                (3 * DIM * std::mem::size_of::<f32>()) as u64,
            );
            blit.end_encoding();
        }
    }

    cmd.commit();
    cmd.wait_until_completed();

    // Read back all 3 outputs
    let packed = gpu.read_f32(&scratch.output_buf, 3 * DIM);
    let output_0 = packed[..DIM].to_vec();
    let output_1 = packed[DIM..2 * DIM].to_vec();
    let output_2 = packed[2 * DIM..].to_vec();

    if decode_step == 0 {
        println!("  [slow ALL {:2} layers BATCH3] completed", N_LAYERS);
    }

    (output_0, output_1, output_2)
}

/// Run all 28 slow AR layers for 4 batch elements simultaneously.
/// Uses bf16_matvec_batch4 for 5 weight-bound ops per layer.
/// Per-element ops (QK norm, RoPE, scatter, attention) run independently per element.
/// freqs_cis_at_pos_0/1/2/3: per-element RoPE frequencies (supports different KV positions)
/// Returns: (output_0, output_1, output_2, output_3) each [DIM] f32
#[allow(clippy::too_many_arguments)]
pub fn run_slow_decode_all_layers_gpu_batch4(
    gpu: &GpuContext,
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    gpu_layers: &[GpuLayerWeights],
    freqs_cis_at_pos_0: &[f32],
    freqs_cis_at_pos_1: &[f32],
    freqs_cis_at_pos_2: &[f32],
    freqs_cis_at_pos_3: &[f32],
    kv_caches_0: &mut [GpuSlowKvCache],
    kv_caches_1: &mut [GpuSlowKvCache],
    kv_caches_2: &mut [GpuSlowKvCache],
    kv_caches_3: &mut [GpuSlowKvCache],
    scratch: &SlowDecodeScratchBatch4,
    decode_step: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let qkv_out_size = N_HEAD * HEAD_DIM + 2 * N_LOCAL_HEADS * HEAD_DIM;
    let q_size = N_HEAD * HEAD_DIM;
    let kv_size = N_LOCAL_HEADS * HEAD_DIM;
    let attn_out_size = N_HEAD * HEAD_DIM;

    // Write packed input: [x0, x1, x2, x3] contiguous
    {
        let dst = scratch.x_buf.contents() as *mut f32;
        unsafe {
            std::ptr::copy_nonoverlapping(x0.as_ptr(), dst, DIM);
            std::ptr::copy_nonoverlapping(x1.as_ptr(), dst.add(DIM), DIM);
            std::ptr::copy_nonoverlapping(x2.as_ptr(), dst.add(2 * DIM), DIM);
            std::ptr::copy_nonoverlapping(x3.as_ptr(), dst.add(3 * DIM), DIM);
        }
    }
    // Write per-element RoPE frequencies (supports different positions)
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf[0], freqs_cis_at_pos_0);
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf[1], freqs_cis_at_pos_1);
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf[2], freqs_cis_at_pos_2);
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf[3], freqs_cis_at_pos_3);

    let gqa_ratio = (N_HEAD / N_LOCAL_HEADS) as u32;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();

    let all_kv_caches: [&mut [GpuSlowKvCache]; 4] = unsafe {
        let kv0 = &mut *(kv_caches_0 as *mut [GpuSlowKvCache]);
        let kv1 = &mut *(kv_caches_1 as *mut [GpuSlowKvCache]);
        let kv2 = &mut *(kv_caches_2 as *mut [GpuSlowKvCache]);
        let kv3 = &mut *(kv_caches_3 as *mut [GpuSlowKvCache]);
        [kv0, kv1, kv2, kv3]
    };

    let cmd = gpu.queue.new_command_buffer();

    for layer_idx in 0..N_LAYERS {
        let gw = &gpu_layers[layer_idx];

        // Per-element positions (supports different KV lengths from different text prefill)
        let pos: [usize; 4] = [
            all_kv_caches[0][layer_idx].len,
            all_kv_caches[1][layer_idx].len,
            all_kv_caches[2][layer_idx].len,
            all_kv_caches[3][layer_idx].len,
        ];
        let kv_len: [usize; 4] = [pos[0] + 1, pos[1] + 1, pos[2] + 1, pos[3] + 1];
        for elem in 0..4 {
            all_kv_caches[elem][layer_idx].len = kv_len[elem];
        }

        // Op 1: RMSNorm (batched as 4 rows)
        gpu.encode_rms_norm(cmd, &scratch.x_buf, &gw.attn_norm_w, &scratch.x_norm_buf, 4, DIM as u32, NORM_EPS);

        // Op 2: QKV batched matvec (reads weights once, produces [qkv0, qkv1, qkv2, qkv3])
        gpu.encode_matvec_batch4(cmd, &gw.wqkv, &scratch.x_norm_buf, &scratch.qkv_buf, qkv_out_size as u32, DIM as u32);

        // Per-element ops: QK norm, RoPE, scatter, attention
        for elem in 0..4usize {
            let qkv_base_offset = (elem * qkv_out_size * 4) as u64;

            // Op 3: Per-head RMSNorm on Q
            {
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.per_head_rms_norm_pipeline);
                enc.set_buffer(0, Some(&scratch.qkv_buf), qkv_base_offset);
                enc.set_buffer(1, Some(&gw.q_norm_w_gpu), 0);
                enc.set_buffer(2, Some(&scratch.q_normed_buf[elem]), 0);
                let head_dim_val = HEAD_DIM as u32;
                let eps_val = NORM_EPS;
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<f32>() as u64, &eps_val as *const f32 as *const std::ffi::c_void);
                enc.dispatch_thread_groups(metal::MTLSize::new(N_HEAD as u64, 1, 1), metal::MTLSize::new(256, 1, 1));
                enc.end_encoding();
            }

            // Op 4: Per-head RMSNorm on K
            {
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.per_head_rms_norm_pipeline);
                enc.set_buffer(0, Some(&scratch.qkv_buf), qkv_base_offset + (q_size * 4) as u64);
                enc.set_buffer(1, Some(&gw.k_norm_w_gpu), 0);
                enc.set_buffer(2, Some(&scratch.k_normed_buf[elem]), 0);
                let head_dim_val = HEAD_DIM as u32;
                let eps_val = NORM_EPS;
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<f32>() as u64, &eps_val as *const f32 as *const std::ffi::c_void);
                enc.dispatch_thread_groups(metal::MTLSize::new(N_LOCAL_HEADS as u64, 1, 1), metal::MTLSize::new(256, 1, 1));
                enc.end_encoding();
            }

            // Op 5: Q RoPE (per-element freqs for different positions)
            {
                let half_dim = HEAD_DIM as u32 / 2;
                let total = 1u32 * N_HEAD as u32 * half_dim;
                let seq_len_val: u32 = 1;
                let n_heads_val: u32 = N_HEAD as u32;
                let head_dim_val: u32 = HEAD_DIM as u32;
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.rope_pipeline);
                enc.set_buffer(0, Some(&scratch.q_normed_buf[elem]), 0);
                enc.set_buffer(1, Some(&scratch.freqs_buf[elem]), 0);
                enc.set_buffer(2, Some(&scratch.q_rope_buf[elem]), 0);
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &seq_len_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &n_heads_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                let threads_per_group = std::cmp::min(total as u64, 256);
                let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
                enc.dispatch_thread_groups(metal::MTLSize::new(num_groups, 1, 1), metal::MTLSize::new(threads_per_group, 1, 1));
                enc.end_encoding();
            }

            // Op 6: K RoPE (per-element freqs)
            {
                let half_dim = HEAD_DIM as u32 / 2;
                let total = 1u32 * N_LOCAL_HEADS as u32 * half_dim;
                let seq_len_val: u32 = 1;
                let n_heads_val: u32 = N_LOCAL_HEADS as u32;
                let head_dim_val: u32 = HEAD_DIM as u32;
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.rope_pipeline);
                enc.set_buffer(0, Some(&scratch.k_normed_buf[elem]), 0);
                enc.set_buffer(1, Some(&scratch.freqs_buf[elem]), 0);
                enc.set_buffer(2, Some(&scratch.k_rope_buf[elem]), 0);
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &seq_len_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &n_heads_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                let threads_per_group = std::cmp::min(total as u64, 256);
                let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
                enc.dispatch_thread_groups(metal::MTLSize::new(num_groups, 1, 1), metal::MTLSize::new(threads_per_group, 1, 1));
                enc.end_encoding();
            }

            // Op 7: Scatter K/V into per-element KV cache (per-element position)
            let kv_cache = &all_kv_caches[elem][layer_idx];
            gpu.encode_scatter_kv(
                cmd,
                &scratch.k_rope_buf[elem], 0,
                &scratch.qkv_buf, qkv_base_offset + ((q_size + kv_size) * 4) as u64,
                &kv_cache.k_buf, &kv_cache.v_buf,
                N_LOCAL_HEADS as u32, HEAD_DIM as u32, kv_cache.max_seq as u32, pos[elem] as u32,
            );

            // Op 8: Attention (per-element kv_len)
            gpu.encode_attention(
                cmd, &scratch.q_rope_buf[elem], &kv_cache.k_buf, &kv_cache.v_buf, &scratch.attn_out_buf[elem],
                N_HEAD as u32, N_LOCAL_HEADS as u32, HEAD_DIM as u32,
                kv_len[elem] as u32, kv_cache.max_seq as u32, scale, gqa_ratio,
            );
        }

        // Blit-copy attention outputs into packed buffer for batched wo matvec
        {
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_buffer(
                &scratch.attn_out_buf[0], 0,
                &scratch.x_norm_buf, 0,
                (attn_out_size * 4) as u64,
            );
            blit.copy_from_buffer(
                &scratch.attn_out_buf[1], 0,
                &scratch.x_norm_buf, (attn_out_size * 4) as u64,
                (attn_out_size * 4) as u64,
            );
            blit.copy_from_buffer(
                &scratch.attn_out_buf[2], 0,
                &scratch.x_norm_buf, (2 * attn_out_size * 4) as u64,
                (attn_out_size * 4) as u64,
            );
            blit.copy_from_buffer(
                &scratch.attn_out_buf[3], 0,
                &scratch.x_norm_buf, (3 * attn_out_size * 4) as u64,
                (attn_out_size * 4) as u64,
            );
            blit.end_encoding();
        }

        // Op 9: wo batched matvec
        gpu.encode_matvec_batch4(cmd, &gw.wo, &scratch.x_norm_buf, &scratch.proj_buf, DIM as u32, (N_HEAD * HEAD_DIM) as u32);

        // Op 10: Residual add (x + proj -> h), quadrupled n
        gpu.encode_add(cmd, &scratch.x_buf, &scratch.proj_buf, &scratch.h_buf, (4 * DIM) as u32);

        // Op 11: FFN RMSNorm, 4 rows
        gpu.encode_rms_norm(cmd, &scratch.h_buf, &gw.ffn_norm_w, &scratch.h_norm_buf, 4, DIM as u32, NORM_EPS);

        // Op 12: Gate batched matvec
        gpu.encode_matvec_batch4(cmd, &gw.w1, &scratch.h_norm_buf, &scratch.gate_buf, INTERMEDIATE_SIZE as u32, DIM as u32);

        // Op 13: Up batched matvec
        gpu.encode_matvec_batch4(cmd, &gw.w3, &scratch.h_norm_buf, &scratch.up_buf, INTERMEDIATE_SIZE as u32, DIM as u32);

        // Op 14: SiLU*mul, quadrupled n
        gpu.encode_silu_mul(cmd, &scratch.gate_buf, &scratch.up_buf, &scratch.gate_up_buf, (4 * INTERMEDIATE_SIZE) as u32);

        // Op 15: Down batched matvec
        gpu.encode_matvec_batch4(cmd, &gw.w2, &scratch.gate_up_buf, &scratch.ffn_out_buf, DIM as u32, INTERMEDIATE_SIZE as u32);

        // Op 16: Final residual add, quadrupled n
        gpu.encode_add(cmd, &scratch.h_buf, &scratch.ffn_out_buf, &scratch.output_buf, (4 * DIM) as u32);

        // Between layers: blit copy output_buf -> x_buf
        if layer_idx < N_LAYERS - 1 {
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_buffer(
                &scratch.output_buf, 0,
                &scratch.x_buf, 0,
                (4 * DIM * std::mem::size_of::<f32>()) as u64,
            );
            blit.end_encoding();
        }
    }

    cmd.commit();
    cmd.wait_until_completed();

    // Read back all 4 outputs
    let packed = gpu.read_f32(&scratch.output_buf, 4 * DIM);
    let output_0 = packed[..DIM].to_vec();
    let output_1 = packed[DIM..2 * DIM].to_vec();
    let output_2 = packed[2 * DIM..3 * DIM].to_vec();
    let output_3 = packed[3 * DIM..].to_vec();

    if decode_step == 0 {
        println!("  [slow ALL {:2} layers BATCH4] completed", N_LAYERS);
    }

    (output_0, output_1, output_2, output_3)
}

/// Run one slow transformer layer for MULTIPLE tokens during prefill.
/// Uses GPU for RMSNorm/RoPE/SiLU*mul and Accelerate cblas_sgemm for batched GEMM.
/// This replaces per-row matvec loops (244 GPU dispatches per matrix) with single GEMM calls.
pub fn prefill_slow_layer_gpu(
    gpu: &GpuContext,
    x: &Array2<f32>,
    gw: &GpuLayerWeights,
    _freqs_cis: &Array3<f32>,
    freqs_gpu: &metal::Buffer,
    kv_cache: &mut GpuSlowKvCache,
) -> Array2<f32> {
    let seq_len = x.nrows();

    // 1. RMSNorm before attention (GPU, already batched)
    let x_flat = x.as_slice().unwrap();
    let x_buf = gpu.upload_f32(x_flat);
    let norm_out_buf = gpu.alloc_buffer((seq_len * DIM * 4) as u64);
    gpu.gpu_rms_norm(
        &x_buf,
        &gw.attn_norm_w,
        &norm_out_buf,
        seq_len as u32,
        DIM as u32,
        NORM_EPS,
    );
    let x_norm_data = gpu.read_f32(&norm_out_buf, seq_len * DIM);

    // 2. QKV projection via cblas_sgemm (replaces 244 per-row matvec dispatches)
    // qkv[seq_len, qkv_out_size] = x_norm[seq_len, DIM] × wqkv[qkv_out_size, DIM]^T
    let qkv_out_size = N_HEAD * HEAD_DIM + 2 * N_LOCAL_HEADS * HEAD_DIM;
    let mut qkv_flat = vec![0.0f32; seq_len * qkv_out_size];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            seq_len as i32,       // M
            qkv_out_size as i32,  // N
            DIM as i32,           // K
            1.0,                  // alpha
            x_norm_data.as_ptr(), // A = x_norm [seq_len, DIM]
            DIM as i32,           // lda
            gw.wqkv_f32.as_ptr(),// B = wqkv [qkv_out_size, DIM]
            DIM as i32,           // ldb
            0.0,                  // beta
            qkv_flat.as_mut_ptr(),// C = qkv [seq_len, qkv_out_size]
            qkv_out_size as i32,  // ldc
        );
    }

    // 3. Reshape QKV into separate Q, K, V arrays
    let q_size = N_HEAD * HEAD_DIM;
    let kv_size = N_LOCAL_HEADS * HEAD_DIM;

    let mut q_3d = Array3::<f32>::zeros((seq_len, N_HEAD, HEAD_DIM));
    let mut k_3d = Array3::<f32>::zeros((seq_len, N_LOCAL_HEADS, HEAD_DIM));
    let mut v_3d = Array3::<f32>::zeros((seq_len, N_LOCAL_HEADS, HEAD_DIM));

    for s in 0..seq_len {
        let base = s * qkv_out_size;
        for i in 0..q_size {
            let h = i / HEAD_DIM;
            let d = i % HEAD_DIM;
            q_3d[[s, h, d]] = qkv_flat[base + i];
        }
        for i in 0..kv_size {
            let h = i / HEAD_DIM;
            let d = i % HEAD_DIM;
            k_3d[[s, h, d]] = qkv_flat[base + q_size + i];
            v_3d[[s, h, d]] = qkv_flat[base + q_size + kv_size + i];
        }
    }

    // 4. QK norm (CPU, per-head)
    let q_normed = per_head_rms_norm(&q_3d, &Array1::from(gw.q_norm_w.clone()), NORM_EPS);
    let k_normed = per_head_rms_norm(&k_3d, &Array1::from(gw.k_norm_w.clone()), NORM_EPS);

    // 5. RoPE (GPU, already batched)
    let q_flat_vec: Vec<f32> = q_normed.iter().cloned().collect();
    let k_flat_vec: Vec<f32> = k_normed.iter().cloned().collect();

    let q_buf = gpu.upload_f32(&q_flat_vec);
    let k_buf = gpu.upload_f32(&k_flat_vec);
    let q_rope_buf = gpu.alloc_buffer((seq_len * N_HEAD * HEAD_DIM * 4) as u64);
    let k_rope_buf = gpu.alloc_buffer((seq_len * N_LOCAL_HEADS * HEAD_DIM * 4) as u64);

    gpu.gpu_rope(&q_buf, freqs_gpu, &q_rope_buf, seq_len as u32, N_HEAD as u32, HEAD_DIM as u32);
    gpu.gpu_rope(&k_buf, freqs_gpu, &k_rope_buf, seq_len as u32, N_LOCAL_HEADS as u32, HEAD_DIM as u32);

    let q_rope_data = gpu.read_f32(&q_rope_buf, seq_len * N_HEAD * HEAD_DIM);
    let k_rope_data = gpu.read_f32(&k_rope_buf, seq_len * N_LOCAL_HEADS * HEAD_DIM);

    // 6. Store K, V into cache
    let v_flat_vec: Vec<f32> = v_3d.iter().cloned().collect();
    kv_cache.append(&k_rope_data, &v_flat_vec, seq_len);

    // 7. GQA causal attention (CPU)
    let q_rope = Array3::from_shape_vec((seq_len, N_HEAD, HEAD_DIM), q_rope_data).expect("reshape q_rope");
    let k_rope = Array3::from_shape_vec((seq_len, N_LOCAL_HEADS, HEAD_DIM), k_rope_data).expect("reshape k_rope");

    let attn_out = gqa_causal_attention(&q_rope, &k_rope, &v_3d, N_HEAD, N_LOCAL_HEADS, HEAD_DIM);

    // 8. Output projection via cblas_sgemm (replaces 244 per-row matvec dispatches)
    // proj[seq_len, DIM] = attn_out[seq_len, N_HEAD*HEAD_DIM] × wo[DIM, N_HEAD*HEAD_DIM]^T
    let attn_flat = attn_out.as_slice().unwrap();
    let attn_cols = N_HEAD * HEAD_DIM;
    let mut proj_flat = vec![0.0f32; seq_len * DIM];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            seq_len as i32,       // M
            DIM as i32,           // N
            attn_cols as i32,     // K
            1.0,                  // alpha
            attn_flat.as_ptr(),   // A = attn [seq_len, attn_cols]
            attn_cols as i32,     // lda
            gw.wo_f32.as_ptr(),   // B = wo [DIM, attn_cols]
            attn_cols as i32,     // ldb
            0.0,                  // beta
            proj_flat.as_mut_ptr(), // C = proj [seq_len, DIM]
            DIM as i32,           // ldc
        );
    }
    let proj = Array2::from_shape_vec((seq_len, DIM), proj_flat).expect("reshape proj");

    let h = x + &proj;

    // 9. FFN RMSNorm (GPU, already batched)
    let h_flat = h.as_slice().unwrap();
    let h_buf = gpu.upload_f32(h_flat);
    let h_norm_buf = gpu.alloc_buffer((seq_len * DIM * 4) as u64);
    gpu.gpu_rms_norm(&h_buf, &gw.ffn_norm_w, &h_norm_buf, seq_len as u32, DIM as u32, NORM_EPS);
    let h_norm_data = gpu.read_f32(&h_norm_buf, seq_len * DIM);

    // 10. Gate + Up projections via cblas_sgemm (replaces 2 × 244 per-row matvec dispatches)
    // gate[seq_len, INTERMEDIATE_SIZE] = h_norm[seq_len, DIM] × w1[INTERMEDIATE_SIZE, DIM]^T
    // up[seq_len, INTERMEDIATE_SIZE] = h_norm[seq_len, DIM] × w3[INTERMEDIATE_SIZE, DIM]^T
    let mut gate_flat = vec![0.0f32; seq_len * INTERMEDIATE_SIZE];
    let mut up_flat = vec![0.0f32; seq_len * INTERMEDIATE_SIZE];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            seq_len as i32,          // M
            INTERMEDIATE_SIZE as i32,// N
            DIM as i32,              // K
            1.0,                     // alpha
            h_norm_data.as_ptr(),    // A = h_norm [seq_len, DIM]
            DIM as i32,              // lda
            gw.w1_f32.as_ptr(),      // B = w1 [INTERMEDIATE_SIZE, DIM]
            DIM as i32,              // ldb
            0.0,                     // beta
            gate_flat.as_mut_ptr(),  // C = gate [seq_len, INTERMEDIATE_SIZE]
            INTERMEDIATE_SIZE as i32,// ldc
        );
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            seq_len as i32,          // M
            INTERMEDIATE_SIZE as i32,// N
            DIM as i32,              // K
            1.0,                     // alpha
            h_norm_data.as_ptr(),    // A = h_norm [seq_len, DIM]
            DIM as i32,              // lda
            gw.w3_f32.as_ptr(),      // B = w3 [INTERMEDIATE_SIZE, DIM]
            DIM as i32,              // ldb
            0.0,                     // beta
            up_flat.as_mut_ptr(),    // C = up [seq_len, INTERMEDIATE_SIZE]
            INTERMEDIATE_SIZE as i32,// ldc
        );
    }

    // 11. SiLU*mul (GPU, already batched)
    let total_intermediate = (seq_len * INTERMEDIATE_SIZE) as u32;
    let gate_buf = gpu.upload_f32(&gate_flat);
    let up_buf = gpu.upload_f32(&up_flat);
    let gate_up_buf = gpu.alloc_buffer((seq_len * INTERMEDIATE_SIZE * 4) as u64);
    gpu.gpu_silu_mul(&gate_buf, &up_buf, &gate_up_buf, total_intermediate);
    let gate_up_data = gpu.read_f32(&gate_up_buf, seq_len * INTERMEDIATE_SIZE);

    // 12. Down projection via cblas_sgemm (replaces 244 per-row matvec dispatches)
    // ffn_out[seq_len, DIM] = gate_up[seq_len, INTERMEDIATE_SIZE] × w2[DIM, INTERMEDIATE_SIZE]^T
    let mut ffn_out_flat = vec![0.0f32; seq_len * DIM];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            seq_len as i32,            // M
            DIM as i32,                // N
            INTERMEDIATE_SIZE as i32,  // K
            1.0,                       // alpha
            gate_up_data.as_ptr(),     // A = gate_up [seq_len, INTERMEDIATE_SIZE]
            INTERMEDIATE_SIZE as i32,  // lda
            gw.w2_f32.as_ptr(),        // B = w2 [DIM, INTERMEDIATE_SIZE]
            INTERMEDIATE_SIZE as i32,  // ldb
            0.0,                       // beta
            ffn_out_flat.as_mut_ptr(), // C = ffn_out [seq_len, DIM]
            DIM as i32,                // ldc
        );
    }
    let ffn_out = Array2::from_shape_vec((seq_len, DIM), ffn_out_flat).expect("reshape ffn_out");

    &h + &ffn_out
}

/// Prefill a slow transformer layer with an already-populated KV cache.
///
/// Like `prefill_slow_layer_gpu`, but assumes the KV cache already contains
/// `kv_cache.len` entries from a prior prefill (the reference prefix). The new
/// text tokens' K/V are appended, then attention is computed with Q covering
/// only the new tokens while K/V span the full cached range (prefix + text).
///
/// `freqs_gpu` must contain RoPE frequencies for the *new* token positions
/// (i.e., positions kv_cache.len .. kv_cache.len + seq_len, already sliced
/// before calling this function).
pub fn prefill_slow_layer_gpu_with_cache(
    gpu: &GpuContext,
    x: &Array2<f32>,
    gw: &GpuLayerWeights,
    freqs_gpu: &metal::Buffer,
    kv_cache: &mut GpuSlowKvCache,
) -> Array2<f32> {
    let seq_len = x.nrows();
    let q_offset = kv_cache.len; // absolute position of the first new token

    // 1. RMSNorm before attention
    let x_flat = x.as_slice().unwrap();
    let x_buf = gpu.upload_f32(x_flat);
    let norm_out_buf = gpu.alloc_buffer((seq_len * DIM * 4) as u64);
    gpu.gpu_rms_norm(
        &x_buf,
        &gw.attn_norm_w,
        &norm_out_buf,
        seq_len as u32,
        DIM as u32,
        NORM_EPS,
    );
    let x_norm_data = gpu.read_f32(&norm_out_buf, seq_len * DIM);

    // 2. QKV projection via cblas_sgemm
    let qkv_out_size = N_HEAD * HEAD_DIM + 2 * N_LOCAL_HEADS * HEAD_DIM;
    let mut qkv_flat = vec![0.0f32; seq_len * qkv_out_size];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            seq_len as i32,
            qkv_out_size as i32,
            DIM as i32,
            1.0,
            x_norm_data.as_ptr(),
            DIM as i32,
            gw.wqkv_f32.as_ptr(),
            DIM as i32,
            0.0,
            qkv_flat.as_mut_ptr(),
            qkv_out_size as i32,
        );
    }

    // 3. Reshape QKV into separate Q, K, V arrays
    let q_size = N_HEAD * HEAD_DIM;
    let kv_size = N_LOCAL_HEADS * HEAD_DIM;

    let mut q_3d = Array3::<f32>::zeros((seq_len, N_HEAD, HEAD_DIM));
    let mut k_3d = Array3::<f32>::zeros((seq_len, N_LOCAL_HEADS, HEAD_DIM));
    let mut v_3d = Array3::<f32>::zeros((seq_len, N_LOCAL_HEADS, HEAD_DIM));

    for s in 0..seq_len {
        let base = s * qkv_out_size;
        for i in 0..q_size {
            let h = i / HEAD_DIM;
            let d = i % HEAD_DIM;
            q_3d[[s, h, d]] = qkv_flat[base + i];
        }
        for i in 0..kv_size {
            let h = i / HEAD_DIM;
            let d = i % HEAD_DIM;
            k_3d[[s, h, d]] = qkv_flat[base + q_size + i];
            v_3d[[s, h, d]] = qkv_flat[base + q_size + kv_size + i];
        }
    }

    // 4. QK norm (CPU, per-head)
    let q_normed = per_head_rms_norm(&q_3d, &Array1::from(gw.q_norm_w.clone()), NORM_EPS);
    let k_normed = per_head_rms_norm(&k_3d, &Array1::from(gw.k_norm_w.clone()), NORM_EPS);

    // 5. RoPE (GPU) — freqs_gpu is already sliced for the new token positions
    let q_flat_vec: Vec<f32> = q_normed.iter().cloned().collect();
    let k_flat_vec: Vec<f32> = k_normed.iter().cloned().collect();

    let q_buf = gpu.upload_f32(&q_flat_vec);
    let k_buf = gpu.upload_f32(&k_flat_vec);
    let q_rope_buf = gpu.alloc_buffer((seq_len * N_HEAD * HEAD_DIM * 4) as u64);
    let k_rope_buf = gpu.alloc_buffer((seq_len * N_LOCAL_HEADS * HEAD_DIM * 4) as u64);

    gpu.gpu_rope(&q_buf, freqs_gpu, &q_rope_buf, seq_len as u32, N_HEAD as u32, HEAD_DIM as u32);
    gpu.gpu_rope(&k_buf, freqs_gpu, &k_rope_buf, seq_len as u32, N_LOCAL_HEADS as u32, HEAD_DIM as u32);

    let q_rope_data = gpu.read_f32(&q_rope_buf, seq_len * N_HEAD * HEAD_DIM);
    let k_rope_data = gpu.read_f32(&k_rope_buf, seq_len * N_LOCAL_HEADS * HEAD_DIM);

    // 6. Append new K/V to cache (K already has RoPE, V does not need it)
    let v_flat_vec: Vec<f32> = v_3d.iter().cloned().collect();
    kv_cache.append(&k_rope_data, &v_flat_vec, seq_len);

    // 7. Read FULL K/V from cache (prefix + newly appended text)
    let total_kv_len = kv_cache.len;
    let k_ptr = kv_cache.k_buf.contents() as *const f32;
    let v_ptr = kv_cache.v_buf.contents() as *const f32;

    let mut full_k = Array3::<f32>::zeros((total_kv_len, N_LOCAL_HEADS, HEAD_DIM));
    let mut full_v = Array3::<f32>::zeros((total_kv_len, N_LOCAL_HEADS, HEAD_DIM));
    for h in 0..N_LOCAL_HEADS {
        for t in 0..total_kv_len {
            let base = h * kv_cache.max_seq * HEAD_DIM + t * HEAD_DIM;
            for d in 0..HEAD_DIM {
                full_k[[t, h, d]] = unsafe { *k_ptr.add(base + d) };
                full_v[[t, h, d]] = unsafe { *v_ptr.add(base + d) };
            }
        }
    }

    // 8. GQA causal attention with offset
    let q_rope = Array3::from_shape_vec((seq_len, N_HEAD, HEAD_DIM), q_rope_data)
        .expect("reshape q_rope");
    let attn_out = gqa_causal_attention_with_offset(
        &q_rope, &full_k, &full_v, N_HEAD, N_LOCAL_HEADS, HEAD_DIM, q_offset,
    );

    // 9. Output projection via cblas_sgemm
    let attn_flat = attn_out.as_slice().unwrap();
    let attn_cols = N_HEAD * HEAD_DIM;
    let mut proj_flat = vec![0.0f32; seq_len * DIM];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            seq_len as i32,
            DIM as i32,
            attn_cols as i32,
            1.0,
            attn_flat.as_ptr(),
            attn_cols as i32,
            gw.wo_f32.as_ptr(),
            attn_cols as i32,
            0.0,
            proj_flat.as_mut_ptr(),
            DIM as i32,
        );
    }
    let proj = Array2::from_shape_vec((seq_len, DIM), proj_flat).expect("reshape proj");

    let h = x + &proj;

    // 10. FFN RMSNorm
    let h_flat = h.as_slice().unwrap();
    let h_buf = gpu.upload_f32(h_flat);
    let h_norm_buf = gpu.alloc_buffer((seq_len * DIM * 4) as u64);
    gpu.gpu_rms_norm(&h_buf, &gw.ffn_norm_w, &h_norm_buf, seq_len as u32, DIM as u32, NORM_EPS);
    let h_norm_data = gpu.read_f32(&h_norm_buf, seq_len * DIM);

    // 11. Gate + Up projections via cblas_sgemm
    let mut gate_flat = vec![0.0f32; seq_len * INTERMEDIATE_SIZE];
    let mut up_flat = vec![0.0f32; seq_len * INTERMEDIATE_SIZE];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            seq_len as i32,
            INTERMEDIATE_SIZE as i32,
            DIM as i32,
            1.0,
            h_norm_data.as_ptr(),
            DIM as i32,
            gw.w1_f32.as_ptr(),
            DIM as i32,
            0.0,
            gate_flat.as_mut_ptr(),
            INTERMEDIATE_SIZE as i32,
        );
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            seq_len as i32,
            INTERMEDIATE_SIZE as i32,
            DIM as i32,
            1.0,
            h_norm_data.as_ptr(),
            DIM as i32,
            gw.w3_f32.as_ptr(),
            DIM as i32,
            0.0,
            up_flat.as_mut_ptr(),
            INTERMEDIATE_SIZE as i32,
        );
    }

    // 12. SiLU*mul
    let total_intermediate = (seq_len * INTERMEDIATE_SIZE) as u32;
    let gate_buf = gpu.upload_f32(&gate_flat);
    let up_buf = gpu.upload_f32(&up_flat);
    let gate_up_buf = gpu.alloc_buffer((seq_len * INTERMEDIATE_SIZE * 4) as u64);
    gpu.gpu_silu_mul(&gate_buf, &up_buf, &gate_up_buf, total_intermediate);
    let gate_up_data = gpu.read_f32(&gate_up_buf, seq_len * INTERMEDIATE_SIZE);

    // 13. Down projection via cblas_sgemm
    let mut ffn_out_flat = vec![0.0f32; seq_len * DIM];
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            seq_len as i32,
            DIM as i32,
            INTERMEDIATE_SIZE as i32,
            1.0,
            gate_up_data.as_ptr(),
            INTERMEDIATE_SIZE as i32,
            gw.w2_f32.as_ptr(),
            INTERMEDIATE_SIZE as i32,
            0.0,
            ffn_out_flat.as_mut_ptr(),
            DIM as i32,
        );
    }
    let ffn_out = Array2::from_shape_vec((seq_len, DIM), ffn_out_flat).expect("reshape ffn_out");

    &h + &ffn_out
}

/// All-GPU prefill for one slow transformer layer (reference prefix).
/// All data stays on GPU — zero CPU readbacks.  Every operation is encoded
/// into a single command buffer that is committed and waited on at the end.
///
/// input_buf / output_buf are [seq_len, DIM] f32 on GPU.
/// After the call, output_buf contains the layer's output activations.
#[allow(clippy::too_many_arguments)]
pub fn prefill_slow_layer_gpu_metal(
    gpu: &GpuContext,
    input_buf: &metal::Buffer,
    output_buf: &metal::Buffer,
    gw: &GpuLayerWeights,
    scratch: &PrefillScratch,
    kv_cache: &mut GpuSlowKvCache,
    freqs_buf: &metal::Buffer,
    seq_len: u32,
    _layer_idx: usize,
) {
    let n_heads = N_HEAD as u32;
    let n_kv_heads = N_LOCAL_HEADS as u32;
    let head_dim = HEAD_DIM as u32;
    let dim = DIM as u32;
    let intermediate = INTERMEDIATE_SIZE as u32;
    let q_size = (N_HEAD * HEAD_DIM) as u32;         // 2048
    let kv_size = (N_LOCAL_HEADS * HEAD_DIM) as u32;  // 1024
    let max_seq = kv_cache.max_seq as u32;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let cmd = gpu.queue.new_command_buffer();

    // 1. RMSNorm: input[seq_len, 1024] -> x_norm[seq_len, 1024]
    gpu.encode_rms_norm(cmd, input_buf, &gw.attn_norm_w, &scratch.x_norm_buf,
                        seq_len, dim, NORM_EPS);

    // 2. QKV GEMM: x_norm[seq_len, 1024] x wqkv[4096, 1024]^T -> qkv[seq_len, 4096]
    gpu.encode_gemm(cmd, &scratch.x_norm_buf, &gw.wqkv, &scratch.qkv_buf,
                    seq_len, dim, q_size + 2 * kv_size);

    // 3. Slice QKV: qkv[seq_len, 4096] -> q[seq_len, 2048], k[seq_len, 1024], v[seq_len, 1024]
    gpu.encode_slice_qkv(cmd, &scratch.qkv_buf, &scratch.q_buf, &scratch.k_buf, &scratch.v_buf,
                         seq_len, q_size, kv_size);

    // 4. Per-head RMSNorm on Q: treat as (seq_len * n_heads) heads of head_dim
    gpu.encode_per_head_rms_norm(cmd, &scratch.q_buf, &gw.q_norm_w_gpu, &scratch.q_buf,
                                 seq_len * n_heads, head_dim, NORM_EPS);

    // 5. Per-head RMSNorm on K: treat as (seq_len * n_kv_heads) heads of head_dim
    gpu.encode_per_head_rms_norm(cmd, &scratch.k_buf, &gw.k_norm_w_gpu, &scratch.k_buf,
                                 seq_len * n_kv_heads, head_dim, NORM_EPS);

    // 6. RoPE on Q: q[seq_len, 16, 128]
    gpu.encode_rope(cmd, &scratch.q_buf, freqs_buf, &scratch.q_buf,
                    seq_len, n_heads, head_dim);

    // 7. RoPE on K: k[seq_len, 8, 128]
    gpu.encode_rope(cmd, &scratch.k_buf, freqs_buf, &scratch.k_buf,
                    seq_len, n_kv_heads, head_dim);

    // 8. Bulk scatter K/V into cache at position 0
    gpu.encode_bulk_scatter_kv(cmd, &scratch.k_buf, &scratch.v_buf,
                               &kv_cache.k_buf, &kv_cache.v_buf,
                               seq_len, n_kv_heads, head_dim, max_seq, 0);

    // 9. Prefill causal attention (full self-attention, q_offset=0)
    gpu.encode_prefill_attention(cmd, &scratch.q_buf,
                                 &kv_cache.k_buf, &kv_cache.v_buf,
                                 &scratch.attn_out_buf,
                                 seq_len, seq_len, n_heads, n_kv_heads,
                                 head_dim, max_seq, scale, 0);

    // 10. Output projection: attn_out[seq_len, 2048] x wo[1024, 2048]^T -> proj[seq_len, 1024]
    gpu.encode_gemm(cmd, &scratch.attn_out_buf, &gw.wo, &scratch.proj_buf,
                    seq_len, q_size, dim);

    // 11. Residual add: h = input + proj
    gpu.encode_add(cmd, input_buf, &scratch.proj_buf, &scratch.h_buf,
                   seq_len * dim);

    // 12. FFN RMSNorm: h[seq_len, 1024] -> h_norm[seq_len, 1024]
    gpu.encode_rms_norm(cmd, &scratch.h_buf, &gw.ffn_norm_w, &scratch.h_norm_buf,
                        seq_len, dim, NORM_EPS);

    // 13. Gate GEMM: h_norm[seq_len, 1024] x w1[3072, 1024]^T -> gate[seq_len, 3072]
    gpu.encode_gemm(cmd, &scratch.h_norm_buf, &gw.w1, &scratch.gate_buf,
                    seq_len, dim, intermediate);

    // 14. Up GEMM: h_norm[seq_len, 1024] x w3[3072, 1024]^T -> up[seq_len, 3072]
    gpu.encode_gemm(cmd, &scratch.h_norm_buf, &gw.w3, &scratch.up_buf,
                    seq_len, dim, intermediate);

    // 15. SiLU*mul: silu(gate) * up -> gate_buf (reuse gate_buf as output)
    gpu.encode_silu_mul(cmd, &scratch.gate_buf, &scratch.up_buf, &scratch.gate_buf,
                        seq_len * intermediate);

    // 16. Down GEMM: gate[seq_len, 3072] x w2[1024, 3072]^T -> ffn_out[seq_len, 1024]
    gpu.encode_gemm(cmd, &scratch.gate_buf, &gw.w2, &scratch.ffn_out_buf,
                    seq_len, intermediate, dim);

    // 17. Residual add: output = h + ffn_out
    gpu.encode_add(cmd, &scratch.h_buf, &scratch.ffn_out_buf, output_buf,
                   seq_len * dim);

    cmd.commit();
    cmd.wait_until_completed();

    // Update KV cache length
    kv_cache.len = seq_len as usize;
}

/// All-GPU prefill for one slow transformer layer (text tokens, with pre-populated KV cache).
/// The KV cache already contains `kv_cache.len` entries from a prior reference prefill.
/// New text K/V are appended, then attention sees the full prefix + text range.
///
/// `freqs_buf` must contain RoPE frequencies for the *new* token positions only
/// (positions kv_cache.len .. kv_cache.len + seq_len, already sliced before calling).
#[allow(clippy::too_many_arguments)]
pub fn prefill_slow_layer_gpu_with_cache_metal(
    gpu: &GpuContext,
    input_buf: &metal::Buffer,
    output_buf: &metal::Buffer,
    gw: &GpuLayerWeights,
    scratch: &PrefillScratch,
    kv_cache: &mut GpuSlowKvCache,
    freqs_buf: &metal::Buffer,
    seq_len: u32,
    _layer_idx: usize,
) {
    let n_heads = N_HEAD as u32;
    let n_kv_heads = N_LOCAL_HEADS as u32;
    let head_dim = HEAD_DIM as u32;
    let dim = DIM as u32;
    let intermediate = INTERMEDIATE_SIZE as u32;
    let q_size = (N_HEAD * HEAD_DIM) as u32;         // 2048
    let kv_size = (N_LOCAL_HEADS * HEAD_DIM) as u32;  // 1024
    let max_seq = kv_cache.max_seq as u32;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let prefix_len = kv_cache.len as u32;             // already-populated positions
    let total_kv_len = prefix_len + seq_len;          // after appending text tokens

    let cmd = gpu.queue.new_command_buffer();

    // 1. RMSNorm
    gpu.encode_rms_norm(cmd, input_buf, &gw.attn_norm_w, &scratch.x_norm_buf,
                        seq_len, dim, NORM_EPS);

    // 2. QKV GEMM
    gpu.encode_gemm(cmd, &scratch.x_norm_buf, &gw.wqkv, &scratch.qkv_buf,
                    seq_len, dim, q_size + 2 * kv_size);

    // 3. Slice QKV
    gpu.encode_slice_qkv(cmd, &scratch.qkv_buf, &scratch.q_buf, &scratch.k_buf, &scratch.v_buf,
                         seq_len, q_size, kv_size);

    // 4. Per-head RMSNorm on Q
    gpu.encode_per_head_rms_norm(cmd, &scratch.q_buf, &gw.q_norm_w_gpu, &scratch.q_buf,
                                 seq_len * n_heads, head_dim, NORM_EPS);

    // 5. Per-head RMSNorm on K
    gpu.encode_per_head_rms_norm(cmd, &scratch.k_buf, &gw.k_norm_w_gpu, &scratch.k_buf,
                                 seq_len * n_kv_heads, head_dim, NORM_EPS);

    // 6. RoPE on Q
    gpu.encode_rope(cmd, &scratch.q_buf, freqs_buf, &scratch.q_buf,
                    seq_len, n_heads, head_dim);

    // 7. RoPE on K
    gpu.encode_rope(cmd, &scratch.k_buf, freqs_buf, &scratch.k_buf,
                    seq_len, n_kv_heads, head_dim);

    // 8. Bulk scatter K/V into cache at position prefix_len
    gpu.encode_bulk_scatter_kv(cmd, &scratch.k_buf, &scratch.v_buf,
                               &kv_cache.k_buf, &kv_cache.v_buf,
                               seq_len, n_kv_heads, head_dim, max_seq, prefix_len);

    // 9. Prefill causal attention over full range, Q offset = prefix_len
    gpu.encode_prefill_attention(cmd, &scratch.q_buf,
                                 &kv_cache.k_buf, &kv_cache.v_buf,
                                 &scratch.attn_out_buf,
                                 seq_len, total_kv_len, n_heads, n_kv_heads,
                                 head_dim, max_seq, scale, prefix_len);

    // 10. Output projection
    gpu.encode_gemm(cmd, &scratch.attn_out_buf, &gw.wo, &scratch.proj_buf,
                    seq_len, q_size, dim);

    // 11. Residual add: h = input + proj
    gpu.encode_add(cmd, input_buf, &scratch.proj_buf, &scratch.h_buf,
                   seq_len * dim);

    // 12. FFN RMSNorm
    gpu.encode_rms_norm(cmd, &scratch.h_buf, &gw.ffn_norm_w, &scratch.h_norm_buf,
                        seq_len, dim, NORM_EPS);

    // 13. Gate GEMM
    gpu.encode_gemm(cmd, &scratch.h_norm_buf, &gw.w1, &scratch.gate_buf,
                    seq_len, dim, intermediate);

    // 14. Up GEMM
    gpu.encode_gemm(cmd, &scratch.h_norm_buf, &gw.w3, &scratch.up_buf,
                    seq_len, dim, intermediate);

    // 15. SiLU*mul
    gpu.encode_silu_mul(cmd, &scratch.gate_buf, &scratch.up_buf, &scratch.gate_buf,
                        seq_len * intermediate);

    // 16. Down GEMM
    gpu.encode_gemm(cmd, &scratch.gate_buf, &gw.w2, &scratch.ffn_out_buf,
                    seq_len, intermediate, dim);

    // 17. Residual add: output = h + ffn_out
    gpu.encode_add(cmd, &scratch.h_buf, &scratch.ffn_out_buf, output_buf,
                   seq_len * dim);

    cmd.commit();
    cmd.wait_until_completed();

    // Update KV cache length
    kv_cache.len = total_kv_len as usize;
}
