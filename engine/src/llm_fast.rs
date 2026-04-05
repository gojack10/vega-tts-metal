use crate::gpu::*;
use crate::llm_ops::*;
use crate::text::*;

// =====================================================================
// T5 mode: Fast AR (codebook generation) verification
// =====================================================================

// Fast AR config constants
pub const FAST_DIM: usize = 1024;
pub const FAST_N_HEAD: usize = 16;
pub const FAST_N_LOCAL_HEADS: usize = 8;
pub const FAST_HEAD_DIM: usize = 64;
pub const FAST_INTERMEDIATE_SIZE: usize = 3072;
pub const N_FAST_LAYERS: usize = 4;
pub const CODEBOOK_SIZE: usize = 4096;
pub const FAST_LOGIT_SIZE: usize = 1024; // Only first 1024 of 4096 logits are sampled
pub const NUM_CODEBOOKS: usize = 10;
pub const SEMANTIC_BEGIN_ID: i64 = 151658;

/// Write f32 data into a Metal buffer (shared utility for decode scratch).
fn write_to_buf(buf: &metal::Buffer, data: &[f32]) {
    let dst = buf.contents() as *mut f32;
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
    }
}

/// GPU weight buffers for one fast transformer layer.
pub struct GpuFastLayerWeights {
    pub wqkv: metal::Buffer,        // [2048, 1024] bf16
    pub wo: metal::Buffer,          // [1024, 1024] bf16
    pub w1: metal::Buffer,          // [3072, 1024] bf16
    pub w3: metal::Buffer,          // [3072, 1024] bf16
    pub w2: metal::Buffer,          // [1024, 3072] bf16
    pub attn_norm_w: metal::Buffer, // [1024] f32
    pub ffn_norm_w: metal::Buffer,  // [1024] f32
    // No q_norm / k_norm for fast layers (fast_attention_qk_norm=false)
}

/// KV cache for one fast layer: stores K and V for all positions processed so far.
/// Shape: [n_kv_heads, max_seq_len, head_dim] stored as flat f32.
pub struct FastKvCache {
    pub k: Vec<f32>, // [FAST_N_LOCAL_HEADS, NUM_CODEBOOKS, FAST_HEAD_DIM]
    pub v: Vec<f32>, // same
}

impl FastKvCache {
    pub fn new() -> Self {
        let size = FAST_N_LOCAL_HEADS * NUM_CODEBOOKS * FAST_HEAD_DIM;
        FastKvCache {
            k: vec![0.0f32; size],
            v: vec![0.0f32; size],
        }
    }

    #[allow(dead_code)]
    pub fn clear(&mut self) {
        self.k.iter_mut().for_each(|x| *x = 0.0);
        self.v.iter_mut().for_each(|x| *x = 0.0);
    }

    /// Store K/V vectors at the given position.
    /// k_new: [FAST_N_LOCAL_HEADS * FAST_HEAD_DIM]
    /// v_new: [FAST_N_LOCAL_HEADS * FAST_HEAD_DIM]
    pub fn update(&mut self, pos: usize, k_new: &[f32], v_new: &[f32]) {
        for h in 0..FAST_N_LOCAL_HEADS {
            for d in 0..FAST_HEAD_DIM {
                let cache_idx = h * NUM_CODEBOOKS * FAST_HEAD_DIM + pos * FAST_HEAD_DIM + d;
                let new_idx = h * FAST_HEAD_DIM + d;
                self.k[cache_idx] = k_new[new_idx];
                self.v[cache_idx] = v_new[new_idx];
            }
        }
    }
}

/// Pre-allocated scratch buffers for fast AR decode step, reused across all 4 layers.
pub struct FastDecodeScratch {
    pub x_buf: metal::Buffer,           // [FAST_DIM]
    pub freqs_buf: metal::Buffer,       // [FAST_HEAD_DIM/2 * 2] f32
    pub x_norm_buf: metal::Buffer,      // [FAST_DIM]
    pub qkv_buf: metal::Buffer,         // [fast_qkv_size]
    pub q_rope_buf: metal::Buffer,      // [FAST_N_HEAD * FAST_HEAD_DIM]
    pub k_rope_buf: metal::Buffer,      // [FAST_N_LOCAL_HEADS * FAST_HEAD_DIM]
    pub attn_out_buf: metal::Buffer,    // [FAST_N_HEAD * FAST_HEAD_DIM]
    pub proj_buf: metal::Buffer,        // [FAST_DIM]
    pub h_buf: metal::Buffer,           // [FAST_DIM]
    pub h_norm_buf: metal::Buffer,      // [FAST_DIM]
    pub gate_buf: metal::Buffer,        // [FAST_INTERMEDIATE_SIZE]
    pub up_buf: metal::Buffer,          // [FAST_INTERMEDIATE_SIZE]
    pub gate_up_buf: metal::Buffer,     // [FAST_INTERMEDIATE_SIZE]
    pub ffn_out_buf: metal::Buffer,     // [FAST_DIM]
    pub output_buf: metal::Buffer,      // [FAST_DIM]
    pub logits_buf: metal::Buffer,      // [FAST_LOGIT_SIZE] for output projection
}

impl FastDecodeScratch {
    pub fn new(gpu: &GpuContext) -> Self {
        let fast_qkv_size = FAST_N_HEAD * FAST_HEAD_DIM + 2 * FAST_N_LOCAL_HEADS * FAST_HEAD_DIM;
        FastDecodeScratch {
            x_buf: gpu.alloc_buffer((FAST_DIM * 4) as u64),
            freqs_buf: gpu.alloc_buffer((FAST_HEAD_DIM / 2 * 2 * 4) as u64),
            x_norm_buf: gpu.alloc_buffer((FAST_DIM * 4) as u64),
            qkv_buf: gpu.alloc_buffer((fast_qkv_size * 4) as u64),
            q_rope_buf: gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
            k_rope_buf: gpu.alloc_buffer((FAST_N_LOCAL_HEADS * FAST_HEAD_DIM * 4) as u64),
            attn_out_buf: gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
            proj_buf: gpu.alloc_buffer((FAST_DIM * 4) as u64),
            h_buf: gpu.alloc_buffer((FAST_DIM * 4) as u64),
            h_norm_buf: gpu.alloc_buffer((FAST_DIM * 4) as u64),
            gate_buf: gpu.alloc_buffer((FAST_INTERMEDIATE_SIZE * 4) as u64),
            up_buf: gpu.alloc_buffer((FAST_INTERMEDIATE_SIZE * 4) as u64),
            gate_up_buf: gpu.alloc_buffer((FAST_INTERMEDIATE_SIZE * 4) as u64),
            ffn_out_buf: gpu.alloc_buffer((FAST_DIM * 4) as u64),
            output_buf: gpu.alloc_buffer((FAST_DIM * 4) as u64),
            logits_buf: gpu.alloc_buffer((FAST_LOGIT_SIZE * 4) as u64),
        }
    }
}

/// Pre-allocated scratch buffers for batched fast AR decode (B=2).
/// Buffers that feed batched matvec use packed layout: [elem0_data, elem1_data] contiguous.
/// Per-element ops (RoPE, attention, scatter) use separate per-element buffers.
pub struct FastDecodeScratchBatch {
    // Packed input/output for batched matvec: [2*DIM] or [2*INTERMEDIATE]
    pub x_buf: metal::Buffer,               // [2 * FAST_DIM] packed: [x0, x1]
    pub x_norm_buf: metal::Buffer,          // [2 * FAST_DIM] packed
    pub qkv_buf: metal::Buffer,             // [2 * fast_qkv_size] packed
    pub proj_buf: metal::Buffer,            // [2 * FAST_DIM] packed
    pub h_norm_buf: metal::Buffer,          // [2 * FAST_DIM] packed
    pub gate_buf: metal::Buffer,            // [2 * FAST_INTERMEDIATE_SIZE] packed
    pub up_buf: metal::Buffer,              // [2 * FAST_INTERMEDIATE_SIZE] packed
    pub gate_up_buf: metal::Buffer,         // [2 * FAST_INTERMEDIATE_SIZE] packed
    pub ffn_out_buf: metal::Buffer,         // [2 * FAST_DIM] packed
    pub output_buf: metal::Buffer,          // [2 * FAST_DIM] packed
    pub h_buf: metal::Buffer,               // [2 * FAST_DIM] packed
    pub logits_buf: metal::Buffer,          // [2 * FAST_LOGIT_SIZE] packed

    // Per-element buffers for non-batchable ops (RoPE, attention, scatter)
    pub freqs_buf: metal::Buffer,           // [FAST_HEAD_DIM/2 * 2] f32 (shared — same codebook pos)
    pub q_rope_buf: [metal::Buffer; 2],     // per-element Q after RoPE
    pub k_rope_buf: [metal::Buffer; 2],     // per-element K after RoPE
    pub attn_out_buf: [metal::Buffer; 2],   // per-element attention output
}

impl FastDecodeScratchBatch {
    pub fn new(gpu: &GpuContext) -> Self {
        let fast_qkv_size = FAST_N_HEAD * FAST_HEAD_DIM + 2 * FAST_N_LOCAL_HEADS * FAST_HEAD_DIM;
        FastDecodeScratchBatch {
            x_buf: gpu.alloc_buffer((2 * FAST_DIM * 4) as u64),
            x_norm_buf: gpu.alloc_buffer((2 * FAST_DIM * 4) as u64),
            qkv_buf: gpu.alloc_buffer((2 * fast_qkv_size * 4) as u64),
            proj_buf: gpu.alloc_buffer((2 * FAST_DIM * 4) as u64),
            h_norm_buf: gpu.alloc_buffer((2 * FAST_DIM * 4) as u64),
            gate_buf: gpu.alloc_buffer((2 * FAST_INTERMEDIATE_SIZE * 4) as u64),
            up_buf: gpu.alloc_buffer((2 * FAST_INTERMEDIATE_SIZE * 4) as u64),
            gate_up_buf: gpu.alloc_buffer((2 * FAST_INTERMEDIATE_SIZE * 4) as u64),
            ffn_out_buf: gpu.alloc_buffer((2 * FAST_DIM * 4) as u64),
            output_buf: gpu.alloc_buffer((2 * FAST_DIM * 4) as u64),
            h_buf: gpu.alloc_buffer((2 * FAST_DIM * 4) as u64),
            logits_buf: gpu.alloc_buffer((2 * FAST_LOGIT_SIZE * 4) as u64),
            freqs_buf: gpu.alloc_buffer((FAST_HEAD_DIM / 2 * 2 * 4) as u64),
            q_rope_buf: [
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
            ],
            k_rope_buf: [
                gpu.alloc_buffer((FAST_N_LOCAL_HEADS * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_LOCAL_HEADS * FAST_HEAD_DIM * 4) as u64),
            ],
            attn_out_buf: [
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
            ],
        }
    }
}

/// Pre-allocated scratch buffers for batched fast AR decode (B=3).
/// Buffers that feed batched matvec use packed layout: [elem0_data, elem1_data, elem2_data] contiguous.
/// Per-element ops (RoPE, attention, scatter) use separate per-element buffers.
pub struct FastDecodeScratchBatch3 {
    // Packed input/output for batched matvec: [3*DIM] or [3*INTERMEDIATE]
    pub x_buf: metal::Buffer,               // [3 * FAST_DIM] packed: [x0, x1, x2]
    pub x_norm_buf: metal::Buffer,          // [3 * FAST_DIM] packed
    pub qkv_buf: metal::Buffer,             // [3 * fast_qkv_size] packed
    pub proj_buf: metal::Buffer,            // [3 * FAST_DIM] packed
    pub h_norm_buf: metal::Buffer,          // [3 * FAST_DIM] packed
    pub gate_buf: metal::Buffer,            // [3 * FAST_INTERMEDIATE_SIZE] packed
    pub up_buf: metal::Buffer,              // [3 * FAST_INTERMEDIATE_SIZE] packed
    pub gate_up_buf: metal::Buffer,         // [3 * FAST_INTERMEDIATE_SIZE] packed
    pub ffn_out_buf: metal::Buffer,         // [3 * FAST_DIM] packed
    pub output_buf: metal::Buffer,          // [3 * FAST_DIM] packed
    pub h_buf: metal::Buffer,               // [3 * FAST_DIM] packed
    pub logits_buf: metal::Buffer,          // [3 * FAST_LOGIT_SIZE] packed

    // Per-element buffers for non-batchable ops (RoPE, attention, scatter)
    pub freqs_buf: metal::Buffer,           // [FAST_HEAD_DIM/2 * 2] f32 (shared — same codebook pos)
    pub q_rope_buf: [metal::Buffer; 3],     // per-element Q after RoPE
    pub k_rope_buf: [metal::Buffer; 3],     // per-element K after RoPE
    pub attn_out_buf: [metal::Buffer; 3],   // per-element attention output
}

impl FastDecodeScratchBatch3 {
    pub fn new(gpu: &GpuContext) -> Self {
        let fast_qkv_size = FAST_N_HEAD * FAST_HEAD_DIM + 2 * FAST_N_LOCAL_HEADS * FAST_HEAD_DIM;
        FastDecodeScratchBatch3 {
            x_buf: gpu.alloc_buffer((3 * FAST_DIM * 4) as u64),
            x_norm_buf: gpu.alloc_buffer((3 * FAST_DIM * 4) as u64),
            qkv_buf: gpu.alloc_buffer((3 * fast_qkv_size * 4) as u64),
            proj_buf: gpu.alloc_buffer((3 * FAST_DIM * 4) as u64),
            h_norm_buf: gpu.alloc_buffer((3 * FAST_DIM * 4) as u64),
            gate_buf: gpu.alloc_buffer((3 * FAST_INTERMEDIATE_SIZE * 4) as u64),
            up_buf: gpu.alloc_buffer((3 * FAST_INTERMEDIATE_SIZE * 4) as u64),
            gate_up_buf: gpu.alloc_buffer((3 * FAST_INTERMEDIATE_SIZE * 4) as u64),
            ffn_out_buf: gpu.alloc_buffer((3 * FAST_DIM * 4) as u64),
            output_buf: gpu.alloc_buffer((3 * FAST_DIM * 4) as u64),
            h_buf: gpu.alloc_buffer((3 * FAST_DIM * 4) as u64),
            logits_buf: gpu.alloc_buffer((3 * FAST_LOGIT_SIZE * 4) as u64),
            freqs_buf: gpu.alloc_buffer((FAST_HEAD_DIM / 2 * 2 * 4) as u64),
            q_rope_buf: [
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
            ],
            k_rope_buf: [
                gpu.alloc_buffer((FAST_N_LOCAL_HEADS * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_LOCAL_HEADS * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_LOCAL_HEADS * FAST_HEAD_DIM * 4) as u64),
            ],
            attn_out_buf: [
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
            ],
        }
    }
}

/// Pre-allocated scratch buffers for batched fast AR decode (B=4).
/// Buffers that feed batched matvec use packed layout: [elem0_data, elem1_data, elem2_data, elem3_data] contiguous.
/// Per-element ops (RoPE, attention, scatter) use separate per-element buffers.
pub struct FastDecodeScratchBatch4 {
    // Packed input/output for batched matvec: [4*DIM] or [4*INTERMEDIATE]
    pub x_buf: metal::Buffer,               // [4 * FAST_DIM] packed: [x0, x1, x2, x3]
    pub x_norm_buf: metal::Buffer,          // [4 * FAST_DIM] packed
    pub qkv_buf: metal::Buffer,             // [4 * fast_qkv_size] packed
    pub proj_buf: metal::Buffer,            // [4 * FAST_DIM] packed
    pub h_norm_buf: metal::Buffer,          // [4 * FAST_DIM] packed
    pub gate_buf: metal::Buffer,            // [4 * FAST_INTERMEDIATE_SIZE] packed
    pub up_buf: metal::Buffer,              // [4 * FAST_INTERMEDIATE_SIZE] packed
    pub gate_up_buf: metal::Buffer,         // [4 * FAST_INTERMEDIATE_SIZE] packed
    pub ffn_out_buf: metal::Buffer,         // [4 * FAST_DIM] packed
    pub output_buf: metal::Buffer,          // [4 * FAST_DIM] packed
    pub h_buf: metal::Buffer,               // [4 * FAST_DIM] packed
    pub logits_buf: metal::Buffer,          // [4 * FAST_LOGIT_SIZE] packed

    // Per-element buffers for non-batchable ops (RoPE, attention, scatter)
    pub freqs_buf: metal::Buffer,           // [FAST_HEAD_DIM/2 * 2] f32 (shared — same codebook pos)
    pub q_rope_buf: [metal::Buffer; 4],     // per-element Q after RoPE
    pub k_rope_buf: [metal::Buffer; 4],     // per-element K after RoPE
    pub attn_out_buf: [metal::Buffer; 4],   // per-element attention output
}

impl FastDecodeScratchBatch4 {
    pub fn new(gpu: &GpuContext) -> Self {
        let fast_qkv_size = FAST_N_HEAD * FAST_HEAD_DIM + 2 * FAST_N_LOCAL_HEADS * FAST_HEAD_DIM;
        FastDecodeScratchBatch4 {
            x_buf: gpu.alloc_buffer((4 * FAST_DIM * 4) as u64),
            x_norm_buf: gpu.alloc_buffer((4 * FAST_DIM * 4) as u64),
            qkv_buf: gpu.alloc_buffer((4 * fast_qkv_size * 4) as u64),
            proj_buf: gpu.alloc_buffer((4 * FAST_DIM * 4) as u64),
            h_norm_buf: gpu.alloc_buffer((4 * FAST_DIM * 4) as u64),
            gate_buf: gpu.alloc_buffer((4 * FAST_INTERMEDIATE_SIZE * 4) as u64),
            up_buf: gpu.alloc_buffer((4 * FAST_INTERMEDIATE_SIZE * 4) as u64),
            gate_up_buf: gpu.alloc_buffer((4 * FAST_INTERMEDIATE_SIZE * 4) as u64),
            ffn_out_buf: gpu.alloc_buffer((4 * FAST_DIM * 4) as u64),
            output_buf: gpu.alloc_buffer((4 * FAST_DIM * 4) as u64),
            h_buf: gpu.alloc_buffer((4 * FAST_DIM * 4) as u64),
            logits_buf: gpu.alloc_buffer((4 * FAST_LOGIT_SIZE * 4) as u64),
            freqs_buf: gpu.alloc_buffer((FAST_HEAD_DIM / 2 * 2 * 4) as u64),
            q_rope_buf: [
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
            ],
            k_rope_buf: [
                gpu.alloc_buffer((FAST_N_LOCAL_HEADS * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_LOCAL_HEADS * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_LOCAL_HEADS * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_LOCAL_HEADS * FAST_HEAD_DIM * 4) as u64),
            ],
            attn_out_buf: [
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
                gpu.alloc_buffer((FAST_N_HEAD * FAST_HEAD_DIM * 4) as u64),
            ],
        }
    }
}

/// Run one fast transformer layer step with GPU-resident KV cache and pre-allocated scratch.
/// x: [1, FAST_DIM] as flat f32 (single token)
/// Returns: [1, FAST_DIM] as flat f32
///
/// All pre-attention and post-attention ops fused into 2 command buffers.
/// No QK norm for fast layers. Scratch buffers eliminate per-layer allocation.
pub fn run_fast_layer_step_gpu(
    gpu: &GpuContext,
    x: &[f32],           // [FAST_DIM]
    gw: &GpuFastLayerWeights,
    freqs_cis_at_pos: &[f32], // [FAST_HEAD_DIM/2, 2] = [32, 2] = 64 floats
    kv_cache: &mut GpuFastKvCache,
    pos: usize,
    scratch: &FastDecodeScratch,
    layer_idx: usize,
    decode_step: usize,
) -> Vec<f32> {
    let fast_qkv_size = FAST_N_HEAD * FAST_HEAD_DIM + 2 * FAST_N_LOCAL_HEADS * FAST_HEAD_DIM;
    let q_size = FAST_N_HEAD * FAST_HEAD_DIM;
    let kv_size = FAST_N_LOCAL_HEADS * FAST_HEAD_DIM;

    let print_timing = decode_step == 0 && (layer_idx == 0 || layer_idx == N_FAST_LAYERS - 1);
    let t0 = std::time::Instant::now();

    // Write input data directly into pre-allocated buffers
    write_to_buf(&scratch.x_buf, x);
    write_to_buf(&scratch.freqs_buf, freqs_cis_at_pos);

    let t1 = std::time::Instant::now();

    // === GPU Sync #1: Fused pre-attention (RMSNorm + QKV + Q RoPE + K RoPE) ===
    let cmd = gpu.queue.new_command_buffer();
    let t_encode_start = std::time::Instant::now();

    // Op 1: RMSNorm (x -> x_norm)
    gpu.encode_rms_norm(cmd, &scratch.x_buf, &gw.attn_norm_w, &scratch.x_norm_buf, 1, FAST_DIM as u32, NORM_EPS);

    // Op 2: QKV matvec (x_norm -> qkv)
    gpu.encode_matvec(cmd, &gw.wqkv, &scratch.x_norm_buf, &scratch.qkv_buf, fast_qkv_size as u32, FAST_DIM as u32);

    // Op 3: Q RoPE (qkv[0..q_size] -> q_rope)
    {
        let half_dim = FAST_HEAD_DIM as u32 / 2;
        let total = 1u32 * FAST_N_HEAD as u32 * half_dim;
        let seq_len_val: u32 = 1;
        let n_heads_val: u32 = FAST_N_HEAD as u32;
        let head_dim_val: u32 = FAST_HEAD_DIM as u32;

        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&gpu.rope_pipeline);
        enc.set_buffer(0, Some(&scratch.qkv_buf), 0); // Q at offset 0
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

    // Op 4: K RoPE (qkv[q_size..] -> k_rope)
    {
        let half_dim = FAST_HEAD_DIM as u32 / 2;
        let total = 1u32 * FAST_N_LOCAL_HEADS as u32 * half_dim;
        let seq_len_val: u32 = 1;
        let n_heads_val: u32 = FAST_N_LOCAL_HEADS as u32;
        let head_dim_val: u32 = FAST_HEAD_DIM as u32;

        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&gpu.rope_pipeline);
        enc.set_buffer(0, Some(&scratch.qkv_buf), (q_size * 4) as u64); // K after Q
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

    let kv_len = pos + 1;
    let gqa_ratio = (FAST_N_HEAD / FAST_N_LOCAL_HEADS) as u32;
    let scale = 1.0 / (FAST_HEAD_DIM as f32).sqrt();

    // Op 5: Scatter K/V into KV cache at position `pos`
    gpu.encode_scatter_kv(
        cmd,
        &scratch.k_rope_buf, 0,
        &scratch.qkv_buf, ((q_size + kv_size) * 4) as u64,
        &kv_cache.k_buf, &kv_cache.v_buf,
        FAST_N_LOCAL_HEADS as u32, FAST_HEAD_DIM as u32, NUM_CODEBOOKS as u32, pos as u32,
    );

    // Op 6: Attention — uses GPU-resident KV cache directly
    gpu.encode_attention(
        cmd, &scratch.q_rope_buf, &kv_cache.k_buf, &kv_cache.v_buf, &scratch.attn_out_buf,
        FAST_N_HEAD as u32, FAST_N_LOCAL_HEADS as u32, FAST_HEAD_DIM as u32,
        kv_len as u32, NUM_CODEBOOKS as u32, scale, gqa_ratio,
    );

    // Op 7: wo matvec (attn_out -> proj)
    gpu.encode_matvec(cmd, &gw.wo, &scratch.attn_out_buf, &scratch.proj_buf, FAST_DIM as u32, (FAST_N_HEAD * FAST_HEAD_DIM) as u32);

    // Op 8: Residual add (x + proj -> h)
    gpu.encode_add(cmd, &scratch.x_buf, &scratch.proj_buf, &scratch.h_buf, FAST_DIM as u32);

    // Op 9: FFN RMSNorm (h -> h_norm)
    gpu.encode_rms_norm(cmd, &scratch.h_buf, &gw.ffn_norm_w, &scratch.h_norm_buf, 1, FAST_DIM as u32, NORM_EPS);

    // Op 10: Gate matvec (h_norm -> gate)
    gpu.encode_matvec(cmd, &gw.w1, &scratch.h_norm_buf, &scratch.gate_buf, FAST_INTERMEDIATE_SIZE as u32, FAST_DIM as u32);

    // Op 11: Up matvec (h_norm -> up)
    gpu.encode_matvec(cmd, &gw.w3, &scratch.h_norm_buf, &scratch.up_buf, FAST_INTERMEDIATE_SIZE as u32, FAST_DIM as u32);

    // Op 12: SiLU*mul (gate, up -> gate_up)
    gpu.encode_silu_mul(cmd, &scratch.gate_buf, &scratch.up_buf, &scratch.gate_up_buf, FAST_INTERMEDIATE_SIZE as u32);

    // Op 13: Down matvec (gate_up -> ffn_out)
    gpu.encode_matvec(cmd, &gw.w2, &scratch.gate_up_buf, &scratch.ffn_out_buf, FAST_DIM as u32, FAST_INTERMEDIATE_SIZE as u32);

    // Op 14: Final residual add (h + ffn_out -> output)
    gpu.encode_add(cmd, &scratch.h_buf, &scratch.ffn_out_buf, &scratch.output_buf, FAST_DIM as u32);

    let t2 = std::time::Instant::now();

    // Single commit + wait for all 14 ops
    cmd.commit();
    cmd.wait_until_completed();

    let t3 = std::time::Instant::now();

    let result = gpu.read_f32(&scratch.output_buf, FAST_DIM);

    let t4 = std::time::Instant::now();

    if print_timing {
        println!(
            "  [fast layer {:2}] upload={:.3}ms encode={:.3}ms gpu_wait={:.3}ms readback={:.3}ms total={:.3}ms",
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

/// Run all 4 fast layers in a SINGLE command buffer, optionally followed by
/// output projection (rms_norm + matvec for logits).
/// Returns the output hidden state as f32 vec.
/// If `output_w` and `output_norm_w` are provided, also computes logits and returns them via the logits_buf.
pub fn run_fast_decode_all_layers_gpu(
    gpu: &GpuContext,
    x: &[f32],
    fast_gpu_layers: &[GpuFastLayerWeights],
    freqs_cis_at_pos: &[f32],
    kv_caches: &mut [GpuFastKvCache],
    pos: usize,
    scratch: &FastDecodeScratch,
    decode_step: usize,
    // Optional output projection (for codebooks 1-9)
    output_norm_w: Option<&metal::Buffer>,
    output_w: Option<&metal::Buffer>,
    skip_layer: Option<usize>,
) -> Vec<f32> {
    let fast_qkv_size = FAST_N_HEAD * FAST_HEAD_DIM + 2 * FAST_N_LOCAL_HEADS * FAST_HEAD_DIM;
    let q_size = FAST_N_HEAD * FAST_HEAD_DIM;
    let kv_size = FAST_N_LOCAL_HEADS * FAST_HEAD_DIM;

    // Write initial input and freqs
    write_to_buf(&scratch.x_buf, x);
    write_to_buf(&scratch.freqs_buf, freqs_cis_at_pos);

    let gqa_ratio = (FAST_N_HEAD / FAST_N_LOCAL_HEADS) as u32;
    let scale = 1.0 / (FAST_HEAD_DIM as f32).sqrt();

    let cmd = gpu.queue.new_command_buffer();

    for layer_idx in 0..N_FAST_LAYERS {
        if skip_layer == Some(layer_idx) {
            continue;
        }
        let gw = &fast_gpu_layers[layer_idx];
        let kv_cache = &mut kv_caches[layer_idx];
        let kv_len = pos + 1;

        // Op 1: RMSNorm
        gpu.encode_rms_norm(cmd, &scratch.x_buf, &gw.attn_norm_w, &scratch.x_norm_buf, 1, FAST_DIM as u32, NORM_EPS);

        // Op 2: QKV matvec
        gpu.encode_matvec(cmd, &gw.wqkv, &scratch.x_norm_buf, &scratch.qkv_buf, fast_qkv_size as u32, FAST_DIM as u32);

        // Op 3: Q RoPE
        {
            let half_dim = FAST_HEAD_DIM as u32 / 2;
            let total = 1u32 * FAST_N_HEAD as u32 * half_dim;
            let seq_len_val: u32 = 1;
            let n_heads_val: u32 = FAST_N_HEAD as u32;
            let head_dim_val: u32 = FAST_HEAD_DIM as u32;
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&gpu.rope_pipeline);
            enc.set_buffer(0, Some(&scratch.qkv_buf), 0);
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

        // Op 4: K RoPE
        {
            let half_dim = FAST_HEAD_DIM as u32 / 2;
            let total = 1u32 * FAST_N_LOCAL_HEADS as u32 * half_dim;
            let seq_len_val: u32 = 1;
            let n_heads_val: u32 = FAST_N_LOCAL_HEADS as u32;
            let head_dim_val: u32 = FAST_HEAD_DIM as u32;
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&gpu.rope_pipeline);
            enc.set_buffer(0, Some(&scratch.qkv_buf), (q_size * 4) as u64);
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

        // Op 5: Scatter K/V
        gpu.encode_scatter_kv(
            cmd,
            &scratch.k_rope_buf, 0,
            &scratch.qkv_buf, ((q_size + kv_size) * 4) as u64,
            &kv_cache.k_buf, &kv_cache.v_buf,
            FAST_N_LOCAL_HEADS as u32, FAST_HEAD_DIM as u32, NUM_CODEBOOKS as u32, pos as u32,
        );

        // Op 6: Attention
        gpu.encode_attention(
            cmd, &scratch.q_rope_buf, &kv_cache.k_buf, &kv_cache.v_buf, &scratch.attn_out_buf,
            FAST_N_HEAD as u32, FAST_N_LOCAL_HEADS as u32, FAST_HEAD_DIM as u32,
            kv_len as u32, NUM_CODEBOOKS as u32, scale, gqa_ratio,
        );

        // Op 7: wo matvec
        gpu.encode_matvec(cmd, &gw.wo, &scratch.attn_out_buf, &scratch.proj_buf, FAST_DIM as u32, (FAST_N_HEAD * FAST_HEAD_DIM) as u32);

        // Op 8: Residual add
        gpu.encode_add(cmd, &scratch.x_buf, &scratch.proj_buf, &scratch.h_buf, FAST_DIM as u32);

        // Op 9: FFN RMSNorm
        gpu.encode_rms_norm(cmd, &scratch.h_buf, &gw.ffn_norm_w, &scratch.h_norm_buf, 1, FAST_DIM as u32, NORM_EPS);

        // Op 10: Gate matvec
        gpu.encode_matvec(cmd, &gw.w1, &scratch.h_norm_buf, &scratch.gate_buf, FAST_INTERMEDIATE_SIZE as u32, FAST_DIM as u32);

        // Op 11: Up matvec
        gpu.encode_matvec(cmd, &gw.w3, &scratch.h_norm_buf, &scratch.up_buf, FAST_INTERMEDIATE_SIZE as u32, FAST_DIM as u32);

        // Op 12: SiLU*mul
        gpu.encode_silu_mul(cmd, &scratch.gate_buf, &scratch.up_buf, &scratch.gate_up_buf, FAST_INTERMEDIATE_SIZE as u32);

        // Op 13: Down matvec
        gpu.encode_matvec(cmd, &gw.w2, &scratch.gate_up_buf, &scratch.ffn_out_buf, FAST_DIM as u32, FAST_INTERMEDIATE_SIZE as u32);

        // Op 14: Residual add
        gpu.encode_add(cmd, &scratch.h_buf, &scratch.ffn_out_buf, &scratch.output_buf, FAST_DIM as u32);

        // Between layers: blit copy output_buf -> x_buf
        if layer_idx < N_FAST_LAYERS - 1 {
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_buffer(
                &scratch.output_buf, 0,
                &scratch.x_buf, 0,
                (FAST_DIM * std::mem::size_of::<f32>()) as u64,
            );
            blit.end_encoding();
        }
    }

    // Optional: fused output projection (rms_norm + matvec for logits)
    if let (Some(norm_w), Some(out_w)) = (output_norm_w, output_w) {
        // RMSNorm on the final hidden state (output_buf -> h_norm_buf)
        gpu.encode_rms_norm(cmd, &scratch.output_buf, norm_w, &scratch.h_norm_buf, 1, FAST_DIM as u32, NORM_EPS);
        // Output projection matvec (h_norm -> logits)
        gpu.encode_matvec(cmd, out_w, &scratch.h_norm_buf, &scratch.logits_buf, FAST_LOGIT_SIZE as u32, FAST_DIM as u32);
    }

    cmd.commit();
    cmd.wait_until_completed();

    // Read back logits if output projection was done, otherwise read hidden state
    if output_norm_w.is_some() {
        gpu.read_f32(&scratch.logits_buf, FAST_LOGIT_SIZE)
    } else {
        gpu.read_f32(&scratch.output_buf, FAST_DIM)
    }
}

/// Run all 4 fast layers in a SINGLE command buffer for 2 batch elements simultaneously.
/// Each element has independent KV caches but shares layer weights.
/// Uses bf16_matvec_batch2 kernel for weight-bound ops (reads weights once, 2x throughput).
/// Per-element dispatch for RoPE, scatter_kv, and attention (different KV caches).
///
/// x0, x1: [FAST_DIM] f32 inputs for each batch element
/// kv_caches_0, kv_caches_1: separate KV cache arrays (4 layers each)
/// pos: codebook position (same for both elements within same codebook step)
///
/// If output projection is provided, returns packed logits [logits0[FAST_LOGIT_SIZE], logits1[FAST_LOGIT_SIZE]].
/// Otherwise returns packed hidden states [h0[FAST_DIM], h1[FAST_DIM]].
pub fn run_fast_decode_all_layers_gpu_batch2(
    gpu: &GpuContext,
    x0: &[f32],
    x1: &[f32],
    fast_gpu_layers: &[GpuFastLayerWeights],
    freqs_cis_at_pos: &[f32],
    kv_caches_0: &mut [GpuFastKvCache],
    kv_caches_1: &mut [GpuFastKvCache],
    pos: usize,
    scratch: &FastDecodeScratchBatch,
    // Optional output projection (for codebooks 1-9)
    output_norm_w: Option<&metal::Buffer>,
    output_w: Option<&metal::Buffer>,
    skip_layer: Option<usize>,
) -> Vec<f32> {
    let fast_qkv_size = FAST_N_HEAD * FAST_HEAD_DIM + 2 * FAST_N_LOCAL_HEADS * FAST_HEAD_DIM;
    let q_size = FAST_N_HEAD * FAST_HEAD_DIM;
    let kv_size = FAST_N_LOCAL_HEADS * FAST_HEAD_DIM;
    let attn_out_size = FAST_N_HEAD * FAST_HEAD_DIM;

    // Write packed input: [x0, x1] contiguous
    {
        let dst = scratch.x_buf.contents() as *mut f32;
        unsafe {
            std::ptr::copy_nonoverlapping(x0.as_ptr(), dst, FAST_DIM);
            std::ptr::copy_nonoverlapping(x1.as_ptr(), dst.add(FAST_DIM), FAST_DIM);
        }
    }
    write_to_buf(&scratch.freqs_buf, freqs_cis_at_pos);

    let gqa_ratio = (FAST_N_HEAD / FAST_N_LOCAL_HEADS) as u32;
    let scale = 1.0 / (FAST_HEAD_DIM as f32).sqrt();

    let cmd = gpu.queue.new_command_buffer();

    for layer_idx in 0..N_FAST_LAYERS {
        if skip_layer == Some(layer_idx) {
            continue;
        }
        let gw = &fast_gpu_layers[layer_idx];
        let kv_cache_0 = &mut kv_caches_0[layer_idx];
        let kv_cache_1 = &mut kv_caches_1[layer_idx];
        let kv_len = pos + 1;

        // Op 1: RMSNorm (batched as 2 rows)
        // x_buf is [x0[DIM], x1[DIM]], treat as 2 rows of DIM
        gpu.encode_rms_norm(cmd, &scratch.x_buf, &gw.attn_norm_w, &scratch.x_norm_buf, 2, FAST_DIM as u32, NORM_EPS);

        // Op 2: QKV batched matvec (reads weights once, produces [qkv0, qkv1])
        gpu.encode_matvec_batch2(cmd, &gw.wqkv, &scratch.x_norm_buf, &scratch.qkv_buf, fast_qkv_size as u32, FAST_DIM as u32);

        // Op 3-4: Q RoPE and K RoPE — per-element (different source offsets in packed qkv_buf)
        // qkv_buf layout: [qkv0[qkv_size], qkv1[qkv_size]]
        // Element 0: Q at offset 0, K at q_size, V at q_size+kv_size
        // Element 1: Q at qkv_size, K at qkv_size+q_size, V at qkv_size+q_size+kv_size
        for elem in 0..2usize {
            let qkv_base_offset = (elem * fast_qkv_size * 4) as u64;

            // Q RoPE
            {
                let half_dim = FAST_HEAD_DIM as u32 / 2;
                let total = 1u32 * FAST_N_HEAD as u32 * half_dim;
                let seq_len_val: u32 = 1;
                let n_heads_val: u32 = FAST_N_HEAD as u32;
                let head_dim_val: u32 = FAST_HEAD_DIM as u32;
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.rope_pipeline);
                enc.set_buffer(0, Some(&scratch.qkv_buf), qkv_base_offset); // Q at start of this element's QKV
                enc.set_buffer(1, Some(&scratch.freqs_buf), 0);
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
                let half_dim = FAST_HEAD_DIM as u32 / 2;
                let total = 1u32 * FAST_N_LOCAL_HEADS as u32 * half_dim;
                let seq_len_val: u32 = 1;
                let n_heads_val: u32 = FAST_N_LOCAL_HEADS as u32;
                let head_dim_val: u32 = FAST_HEAD_DIM as u32;
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.rope_pipeline);
                enc.set_buffer(0, Some(&scratch.qkv_buf), qkv_base_offset + (q_size * 4) as u64); // K after Q
                enc.set_buffer(1, Some(&scratch.freqs_buf), 0);
                enc.set_buffer(2, Some(&scratch.k_rope_buf[elem]), 0);
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &seq_len_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &n_heads_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                let threads_per_group = std::cmp::min(total as u64, 256);
                let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
                enc.dispatch_thread_groups(metal::MTLSize::new(num_groups, 1, 1), metal::MTLSize::new(threads_per_group, 1, 1));
                enc.end_encoding();
            }

            // Op 5: Scatter K/V into per-element KV cache
            let kv_cache = if elem == 0 { &*kv_cache_0 } else { &*kv_cache_1 };
            gpu.encode_scatter_kv(
                cmd,
                &scratch.k_rope_buf[elem], 0,
                &scratch.qkv_buf, qkv_base_offset + ((q_size + kv_size) * 4) as u64, // V after K
                &kv_cache.k_buf, &kv_cache.v_buf,
                FAST_N_LOCAL_HEADS as u32, FAST_HEAD_DIM as u32, NUM_CODEBOOKS as u32, pos as u32,
            );

            // Op 6: Attention (per-element, different KV caches)
            gpu.encode_attention(
                cmd, &scratch.q_rope_buf[elem], &kv_cache.k_buf, &kv_cache.v_buf, &scratch.attn_out_buf[elem],
                FAST_N_HEAD as u32, FAST_N_LOCAL_HEADS as u32, FAST_HEAD_DIM as u32,
                kv_len as u32, NUM_CODEBOOKS as u32, scale, gqa_ratio,
            );
        }

        // Blit-copy attention outputs into packed buffer for batched wo matvec
        // Pack [attn0, attn1] into proj_buf temporarily? No, we need a packed attn buffer.
        // We'll reuse x_norm_buf as the packed attention input (it's done being read for this layer).
        // x_norm_buf is [2*FAST_DIM] which equals [2*attn_out_size] since FAST_DIM == FAST_N_HEAD * FAST_HEAD_DIM.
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
            blit.end_encoding();
        }

        // Op 7: wo batched matvec (packed attn_out -> packed proj)
        gpu.encode_matvec_batch2(cmd, &gw.wo, &scratch.x_norm_buf, &scratch.proj_buf, FAST_DIM as u32, (FAST_N_HEAD * FAST_HEAD_DIM) as u32);

        // Op 8: Residual add (x + proj -> h), doubled n for packed buffers
        gpu.encode_add(cmd, &scratch.x_buf, &scratch.proj_buf, &scratch.h_buf, (2 * FAST_DIM) as u32);

        // Op 9: FFN RMSNorm (h -> h_norm), 2 rows
        gpu.encode_rms_norm(cmd, &scratch.h_buf, &gw.ffn_norm_w, &scratch.h_norm_buf, 2, FAST_DIM as u32, NORM_EPS);

        // Op 10: Gate batched matvec (h_norm -> gate)
        gpu.encode_matvec_batch2(cmd, &gw.w1, &scratch.h_norm_buf, &scratch.gate_buf, FAST_INTERMEDIATE_SIZE as u32, FAST_DIM as u32);

        // Op 11: Up batched matvec (h_norm -> up)
        gpu.encode_matvec_batch2(cmd, &gw.w3, &scratch.h_norm_buf, &scratch.up_buf, FAST_INTERMEDIATE_SIZE as u32, FAST_DIM as u32);

        // Op 12: SiLU*mul (gate, up -> gate_up), doubled n
        gpu.encode_silu_mul(cmd, &scratch.gate_buf, &scratch.up_buf, &scratch.gate_up_buf, (2 * FAST_INTERMEDIATE_SIZE) as u32);

        // Op 13: Down batched matvec (gate_up -> ffn_out)
        gpu.encode_matvec_batch2(cmd, &gw.w2, &scratch.gate_up_buf, &scratch.ffn_out_buf, FAST_DIM as u32, FAST_INTERMEDIATE_SIZE as u32);

        // Op 14: Final residual add (h + ffn_out -> output), doubled n
        gpu.encode_add(cmd, &scratch.h_buf, &scratch.ffn_out_buf, &scratch.output_buf, (2 * FAST_DIM) as u32);

        // Between layers: blit copy output_buf -> x_buf (packed, both elements)
        if layer_idx < N_FAST_LAYERS - 1 {
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_buffer(
                &scratch.output_buf, 0,
                &scratch.x_buf, 0,
                (2 * FAST_DIM * std::mem::size_of::<f32>()) as u64,
            );
            blit.end_encoding();
        }
    }

    // Optional: fused output projection (rms_norm + batched matvec for logits)
    if let (Some(norm_w), Some(out_w)) = (output_norm_w, output_w) {
        // RMSNorm on final hidden states (2 rows)
        gpu.encode_rms_norm(cmd, &scratch.output_buf, norm_w, &scratch.h_norm_buf, 2, FAST_DIM as u32, NORM_EPS);
        // Output projection batched matvec (h_norm -> logits)
        gpu.encode_matvec_batch2(cmd, out_w, &scratch.h_norm_buf, &scratch.logits_buf, FAST_LOGIT_SIZE as u32, FAST_DIM as u32);
    }

    cmd.commit();
    cmd.wait_until_completed();

    // Read back packed results
    if output_norm_w.is_some() {
        gpu.read_f32(&scratch.logits_buf, 2 * FAST_LOGIT_SIZE)
    } else {
        gpu.read_f32(&scratch.output_buf, 2 * FAST_DIM)
    }
}

/// Run the full fast AR codebook loop for 2 elements simultaneously.
/// Both elements share weights and process the same codebook indices (0..active_codebooks),
/// but have independent KV caches, embeddings, and sampling.
///
/// Returns (codebook_indices_0, codebook_indices_1) — each a Vec<i64> of length active_codebooks.
///
/// Parameters:
/// - last_hidden_0/1: slow AR output hidden states for each element
/// - codebook_0_val_0/1: codebook 0 values from slow AR argmax (NOT from fast AR)
/// - active_codebooks: number of codebooks to generate (typically NUM_CODEBOOKS=10)
/// - fast_freq_slices: pre-computed frequency slices for each codebook position
/// - prev_tokens_2d_0/1: per-codebook token history for repetition penalty (rows 1..=NUM_CODEBOOKS)
/// - temperature, top_k, top_p: sampling parameters
#[allow(clippy::too_many_arguments)]
pub fn generate_codebooks_batch2(
    gpu: &GpuContext,
    last_hidden_0: &[f32],
    last_hidden_1: &[f32],
    codebook_0_val_0: i64,
    codebook_0_val_1: i64,
    fast_gpu_layers: &[GpuFastLayerWeights],
    fast_freq_slices: &[Vec<f32>],
    fast_kv_caches_0: &mut [GpuFastKvCache],
    fast_kv_caches_1: &mut [GpuFastKvCache],
    scratch: &FastDecodeScratchBatch,
    fast_embeddings_2d: &ndarray::Array2<f32>,
    fast_norm_w_buf: &metal::Buffer,
    fast_output_buf: &metal::Buffer,
    active_codebooks: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut rand_chacha::ChaCha8Rng,
    prev_tokens_2d_0: &[Vec<usize>],
    prev_tokens_2d_1: &[Vec<usize>],
    _decode_step: usize,
    skip_layer: Option<usize>,
) -> (Vec<i64>, Vec<i64>) {
    let mut codebook_indices_0: Vec<i64> = Vec::with_capacity(active_codebooks);
    let mut codebook_indices_1: Vec<i64> = Vec::with_capacity(active_codebooks);

    // Reset fast KV caches for both elements
    for cache in fast_kv_caches_0.iter_mut() { cache.reset(); }
    for cache in fast_kv_caches_1.iter_mut() { cache.reset(); }

    // Codebook 0: run 4 fast layers (no output projection needed)
    // Codebook 0 value comes from slow AR argmax, not fast AR inference.
    // We still need to run the forward pass to populate KV caches.
    let _fast_h = run_fast_decode_all_layers_gpu_batch2(
        gpu, last_hidden_0, last_hidden_1,
        fast_gpu_layers, &fast_freq_slices[0],
        fast_kv_caches_0, fast_kv_caches_1,
        0, scratch,
        None, None,
        skip_layer,
    );

    codebook_indices_0.push(codebook_0_val_0);
    codebook_indices_1.push(codebook_0_val_1);

    // Codebooks 1-9: autoregressive generation with batched forward pass
    for codebook_idx in 1..active_codebooks {
        let prev_token_0 = *codebook_indices_0.last().unwrap() as usize;
        let prev_token_1 = *codebook_indices_1.last().unwrap() as usize;
        let emb_0: Vec<f32> = fast_embeddings_2d.row(prev_token_0).to_vec();
        let emb_1: Vec<f32> = fast_embeddings_2d.row(prev_token_1).to_vec();

        // Batched: 4 fast layers + rms_norm + output projection in ONE command buffer for both elements
        let packed_logits = run_fast_decode_all_layers_gpu_batch2(
            gpu, &emb_0, &emb_1,
            fast_gpu_layers, &fast_freq_slices[codebook_idx],
            fast_kv_caches_0, fast_kv_caches_1,
            codebook_idx, scratch,
            Some(fast_norm_w_buf), Some(fast_output_buf),
            skip_layer,
        );

        // Unpack logits: [logits0[FAST_LOGIT_SIZE], logits1[FAST_LOGIT_SIZE]]
        let logits_0 = &packed_logits[..FAST_LOGIT_SIZE];
        let logits_1 = &packed_logits[FAST_LOGIT_SIZE..];

        // Sample independently per element with per-codebook repetition penalty
        let cb_row_0 = &prev_tokens_2d_0[codebook_idx + 1];
        let cb_window_0 = &cb_row_0[cb_row_0.len().saturating_sub(16)..];
        let token_0 = sample_logits(logits_0, temperature, top_k, top_p, rng,
            if cb_window_0.is_empty() { None } else { Some(cb_window_0) });
        codebook_indices_0.push(token_0 as i64);

        let cb_row_1 = &prev_tokens_2d_1[codebook_idx + 1];
        let cb_window_1 = &cb_row_1[cb_row_1.len().saturating_sub(16)..];
        let token_1 = sample_logits(logits_1, temperature, top_k, top_p, rng,
            if cb_window_1.is_empty() { None } else { Some(cb_window_1) });
        codebook_indices_1.push(token_1 as i64);
    }

    // Pad remaining codebooks with 0 for DAC compatibility
    while codebook_indices_0.len() < NUM_CODEBOOKS {
        codebook_indices_0.push(0);
    }
    while codebook_indices_1.len() < NUM_CODEBOOKS {
        codebook_indices_1.push(0);
    }

    (codebook_indices_0, codebook_indices_1)
}

/// Run all 4 fast layers in a SINGLE command buffer for 3 batch elements simultaneously.
/// Each element has independent KV caches but shares layer weights.
/// Uses bf16_matvec_batch3 kernel for weight-bound ops (reads weights once, 3x throughput).
/// Per-element dispatch for RoPE, scatter_kv, and attention (different KV caches).
///
/// x0, x1, x2: [FAST_DIM] f32 inputs for each batch element
/// kv_caches_0/1/2: separate KV cache arrays (4 layers each)
/// pos: codebook position (same for all elements within same codebook step)
///
/// If output projection is provided, returns packed logits [logits0, logits1, logits2] (3*FAST_LOGIT_SIZE).
/// Otherwise returns packed hidden states [h0, h1, h2] (3*FAST_DIM).
#[allow(clippy::too_many_arguments)]
pub fn run_fast_decode_all_layers_gpu_batch3(
    gpu: &GpuContext,
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    fast_gpu_layers: &[GpuFastLayerWeights],
    freqs_cis_at_pos: &[f32],
    kv_caches_0: &mut [GpuFastKvCache],
    kv_caches_1: &mut [GpuFastKvCache],
    kv_caches_2: &mut [GpuFastKvCache],
    pos: usize,
    scratch: &FastDecodeScratchBatch3,
    // Optional output projection (for codebooks 1-9)
    output_norm_w: Option<&metal::Buffer>,
    output_w: Option<&metal::Buffer>,
    skip_layer: Option<usize>,
) -> Vec<f32> {
    let fast_qkv_size = FAST_N_HEAD * FAST_HEAD_DIM + 2 * FAST_N_LOCAL_HEADS * FAST_HEAD_DIM;
    let q_size = FAST_N_HEAD * FAST_HEAD_DIM;
    let kv_size = FAST_N_LOCAL_HEADS * FAST_HEAD_DIM;
    let attn_out_size = FAST_N_HEAD * FAST_HEAD_DIM;

    // Write packed input: [x0, x1, x2] contiguous
    {
        let dst = scratch.x_buf.contents() as *mut f32;
        unsafe {
            std::ptr::copy_nonoverlapping(x0.as_ptr(), dst, FAST_DIM);
            std::ptr::copy_nonoverlapping(x1.as_ptr(), dst.add(FAST_DIM), FAST_DIM);
            std::ptr::copy_nonoverlapping(x2.as_ptr(), dst.add(2 * FAST_DIM), FAST_DIM);
        }
    }
    write_to_buf(&scratch.freqs_buf, freqs_cis_at_pos);

    let gqa_ratio = (FAST_N_HEAD / FAST_N_LOCAL_HEADS) as u32;
    let scale = 1.0 / (FAST_HEAD_DIM as f32).sqrt();

    let cmd = gpu.queue.new_command_buffer();

    let all_kv_caches: [&mut [GpuFastKvCache]; 3] = unsafe {
        // Safe: the three cache arrays are independent (non-overlapping) mutable slices.
        let kv0 = &mut *(kv_caches_0 as *mut [GpuFastKvCache]);
        let kv1 = &mut *(kv_caches_1 as *mut [GpuFastKvCache]);
        let kv2 = &mut *(kv_caches_2 as *mut [GpuFastKvCache]);
        [kv0, kv1, kv2]
    };

    for layer_idx in 0..N_FAST_LAYERS {
        if skip_layer == Some(layer_idx) {
            continue;
        }
        let gw = &fast_gpu_layers[layer_idx];
        let kv_len = pos + 1;

        // Op 1: RMSNorm (batched as 3 rows)
        gpu.encode_rms_norm(cmd, &scratch.x_buf, &gw.attn_norm_w, &scratch.x_norm_buf, 3, FAST_DIM as u32, NORM_EPS);

        // Op 2: QKV batched matvec (reads weights once, produces [qkv0, qkv1, qkv2])
        gpu.encode_matvec_batch3(cmd, &gw.wqkv, &scratch.x_norm_buf, &scratch.qkv_buf, fast_qkv_size as u32, FAST_DIM as u32);

        // Op 3-4: Q RoPE and K RoPE — per-element (different source offsets in packed qkv_buf)
        // qkv_buf layout: [qkv0[qkv_size], qkv1[qkv_size], qkv2[qkv_size]]
        for elem in 0..3usize {
            let qkv_base_offset = (elem * fast_qkv_size * 4) as u64;

            // Q RoPE
            {
                let half_dim = FAST_HEAD_DIM as u32 / 2;
                let total = 1u32 * FAST_N_HEAD as u32 * half_dim;
                let seq_len_val: u32 = 1;
                let n_heads_val: u32 = FAST_N_HEAD as u32;
                let head_dim_val: u32 = FAST_HEAD_DIM as u32;
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.rope_pipeline);
                enc.set_buffer(0, Some(&scratch.qkv_buf), qkv_base_offset);
                enc.set_buffer(1, Some(&scratch.freqs_buf), 0);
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
                let half_dim = FAST_HEAD_DIM as u32 / 2;
                let total = 1u32 * FAST_N_LOCAL_HEADS as u32 * half_dim;
                let seq_len_val: u32 = 1;
                let n_heads_val: u32 = FAST_N_LOCAL_HEADS as u32;
                let head_dim_val: u32 = FAST_HEAD_DIM as u32;
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.rope_pipeline);
                enc.set_buffer(0, Some(&scratch.qkv_buf), qkv_base_offset + (q_size * 4) as u64);
                enc.set_buffer(1, Some(&scratch.freqs_buf), 0);
                enc.set_buffer(2, Some(&scratch.k_rope_buf[elem]), 0);
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &seq_len_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &n_heads_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                let threads_per_group = std::cmp::min(total as u64, 256);
                let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
                enc.dispatch_thread_groups(metal::MTLSize::new(num_groups, 1, 1), metal::MTLSize::new(threads_per_group, 1, 1));
                enc.end_encoding();
            }

            // Op 5: Scatter K/V into per-element KV cache
            let kv_cache = &all_kv_caches[elem][layer_idx];
            gpu.encode_scatter_kv(
                cmd,
                &scratch.k_rope_buf[elem], 0,
                &scratch.qkv_buf, qkv_base_offset + ((q_size + kv_size) * 4) as u64,
                &kv_cache.k_buf, &kv_cache.v_buf,
                FAST_N_LOCAL_HEADS as u32, FAST_HEAD_DIM as u32, NUM_CODEBOOKS as u32, pos as u32,
            );

            // Op 6: Attention (per-element, different KV caches)
            gpu.encode_attention(
                cmd, &scratch.q_rope_buf[elem], &kv_cache.k_buf, &kv_cache.v_buf, &scratch.attn_out_buf[elem],
                FAST_N_HEAD as u32, FAST_N_LOCAL_HEADS as u32, FAST_HEAD_DIM as u32,
                kv_len as u32, NUM_CODEBOOKS as u32, scale, gqa_ratio,
            );
        }

        // Blit-copy attention outputs into packed buffer for batched wo matvec
        // Reuse x_norm_buf as the packed attention input (it's done being read for this layer).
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

        // Op 7: wo batched matvec (packed attn_out -> packed proj)
        gpu.encode_matvec_batch3(cmd, &gw.wo, &scratch.x_norm_buf, &scratch.proj_buf, FAST_DIM as u32, (FAST_N_HEAD * FAST_HEAD_DIM) as u32);

        // Op 8: Residual add (x + proj -> h), tripled n for packed buffers
        gpu.encode_add(cmd, &scratch.x_buf, &scratch.proj_buf, &scratch.h_buf, (3 * FAST_DIM) as u32);

        // Op 9: FFN RMSNorm (h -> h_norm), 3 rows
        gpu.encode_rms_norm(cmd, &scratch.h_buf, &gw.ffn_norm_w, &scratch.h_norm_buf, 3, FAST_DIM as u32, NORM_EPS);

        // Op 10: Gate batched matvec (h_norm -> gate)
        gpu.encode_matvec_batch3(cmd, &gw.w1, &scratch.h_norm_buf, &scratch.gate_buf, FAST_INTERMEDIATE_SIZE as u32, FAST_DIM as u32);

        // Op 11: Up batched matvec (h_norm -> up)
        gpu.encode_matvec_batch3(cmd, &gw.w3, &scratch.h_norm_buf, &scratch.up_buf, FAST_INTERMEDIATE_SIZE as u32, FAST_DIM as u32);

        // Op 12: SiLU*mul (gate, up -> gate_up), tripled n
        gpu.encode_silu_mul(cmd, &scratch.gate_buf, &scratch.up_buf, &scratch.gate_up_buf, (3 * FAST_INTERMEDIATE_SIZE) as u32);

        // Op 13: Down batched matvec (gate_up -> ffn_out)
        gpu.encode_matvec_batch3(cmd, &gw.w2, &scratch.gate_up_buf, &scratch.ffn_out_buf, FAST_DIM as u32, FAST_INTERMEDIATE_SIZE as u32);

        // Op 14: Final residual add (h + ffn_out -> output), tripled n
        gpu.encode_add(cmd, &scratch.h_buf, &scratch.ffn_out_buf, &scratch.output_buf, (3 * FAST_DIM) as u32);

        // Between layers: blit copy output_buf -> x_buf (packed, all 3 elements)
        if layer_idx < N_FAST_LAYERS - 1 {
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_buffer(
                &scratch.output_buf, 0,
                &scratch.x_buf, 0,
                (3 * FAST_DIM * std::mem::size_of::<f32>()) as u64,
            );
            blit.end_encoding();
        }
    }

    // Optional: fused output projection (rms_norm + batched matvec for logits)
    if let (Some(norm_w), Some(out_w)) = (output_norm_w, output_w) {
        // RMSNorm on final hidden states (3 rows)
        gpu.encode_rms_norm(cmd, &scratch.output_buf, norm_w, &scratch.h_norm_buf, 3, FAST_DIM as u32, NORM_EPS);
        // Output projection batched matvec (h_norm -> logits)
        gpu.encode_matvec_batch3(cmd, out_w, &scratch.h_norm_buf, &scratch.logits_buf, FAST_LOGIT_SIZE as u32, FAST_DIM as u32);
    }

    cmd.commit();
    cmd.wait_until_completed();

    // Read back packed results
    if output_norm_w.is_some() {
        gpu.read_f32(&scratch.logits_buf, 3 * FAST_LOGIT_SIZE)
    } else {
        gpu.read_f32(&scratch.output_buf, 3 * FAST_DIM)
    }
}

/// Run the full fast AR codebook loop for 3 elements simultaneously.
/// All three elements share weights and process the same codebook indices (0..active_codebooks),
/// but have independent KV caches, embeddings, and sampling.
///
/// Returns (codebook_indices_0, codebook_indices_1, codebook_indices_2).
#[allow(clippy::too_many_arguments)]
pub fn generate_codebooks_batch3(
    gpu: &GpuContext,
    last_hidden_0: &[f32],
    last_hidden_1: &[f32],
    last_hidden_2: &[f32],
    codebook_0_val_0: i64,
    codebook_0_val_1: i64,
    codebook_0_val_2: i64,
    fast_gpu_layers: &[GpuFastLayerWeights],
    fast_freq_slices: &[Vec<f32>],
    fast_kv_caches_0: &mut [GpuFastKvCache],
    fast_kv_caches_1: &mut [GpuFastKvCache],
    fast_kv_caches_2: &mut [GpuFastKvCache],
    scratch: &FastDecodeScratchBatch3,
    fast_embeddings_2d: &ndarray::Array2<f32>,
    fast_norm_w_buf: &metal::Buffer,
    fast_output_buf: &metal::Buffer,
    active_codebooks: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut rand_chacha::ChaCha8Rng,
    prev_tokens_2d_0: &[Vec<usize>],
    prev_tokens_2d_1: &[Vec<usize>],
    prev_tokens_2d_2: &[Vec<usize>],
    _decode_step: usize,
    skip_layer: Option<usize>,
) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    let mut codebook_indices_0: Vec<i64> = Vec::with_capacity(active_codebooks);
    let mut codebook_indices_1: Vec<i64> = Vec::with_capacity(active_codebooks);
    let mut codebook_indices_2: Vec<i64> = Vec::with_capacity(active_codebooks);

    // Reset fast KV caches for all 3 elements
    for cache in fast_kv_caches_0.iter_mut() { cache.reset(); }
    for cache in fast_kv_caches_1.iter_mut() { cache.reset(); }
    for cache in fast_kv_caches_2.iter_mut() { cache.reset(); }

    // Codebook 0: run 4 fast layers (no output projection needed)
    // Codebook 0 value comes from slow AR argmax, not fast AR inference.
    // We still need to run the forward pass to populate KV caches.
    let _fast_h = run_fast_decode_all_layers_gpu_batch3(
        gpu, last_hidden_0, last_hidden_1, last_hidden_2,
        fast_gpu_layers, &fast_freq_slices[0],
        fast_kv_caches_0, fast_kv_caches_1, fast_kv_caches_2,
        0, scratch,
        None, None,
        skip_layer,
    );

    codebook_indices_0.push(codebook_0_val_0);
    codebook_indices_1.push(codebook_0_val_1);
    codebook_indices_2.push(codebook_0_val_2);

    // Codebooks 1-9: autoregressive generation with batched forward pass
    for codebook_idx in 1..active_codebooks {
        let prev_token_0 = *codebook_indices_0.last().unwrap() as usize;
        let prev_token_1 = *codebook_indices_1.last().unwrap() as usize;
        let prev_token_2 = *codebook_indices_2.last().unwrap() as usize;
        let emb_0: Vec<f32> = fast_embeddings_2d.row(prev_token_0).to_vec();
        let emb_1: Vec<f32> = fast_embeddings_2d.row(prev_token_1).to_vec();
        let emb_2: Vec<f32> = fast_embeddings_2d.row(prev_token_2).to_vec();

        // Batched: 4 fast layers + rms_norm + output projection in ONE command buffer for all 3 elements
        let packed_logits = run_fast_decode_all_layers_gpu_batch3(
            gpu, &emb_0, &emb_1, &emb_2,
            fast_gpu_layers, &fast_freq_slices[codebook_idx],
            fast_kv_caches_0, fast_kv_caches_1, fast_kv_caches_2,
            codebook_idx, scratch,
            Some(fast_norm_w_buf), Some(fast_output_buf),
            skip_layer,
        );

        // Unpack logits: [logits0[FAST_LOGIT_SIZE], logits1[FAST_LOGIT_SIZE], logits2[FAST_LOGIT_SIZE]]
        let logits_0 = &packed_logits[..FAST_LOGIT_SIZE];
        let logits_1 = &packed_logits[FAST_LOGIT_SIZE..2 * FAST_LOGIT_SIZE];
        let logits_2 = &packed_logits[2 * FAST_LOGIT_SIZE..];

        // Sample independently per element with per-codebook repetition penalty
        let cb_row_0 = &prev_tokens_2d_0[codebook_idx + 1];
        let cb_window_0 = &cb_row_0[cb_row_0.len().saturating_sub(16)..];
        let token_0 = sample_logits(logits_0, temperature, top_k, top_p, rng,
            if cb_window_0.is_empty() { None } else { Some(cb_window_0) });
        codebook_indices_0.push(token_0 as i64);

        let cb_row_1 = &prev_tokens_2d_1[codebook_idx + 1];
        let cb_window_1 = &cb_row_1[cb_row_1.len().saturating_sub(16)..];
        let token_1 = sample_logits(logits_1, temperature, top_k, top_p, rng,
            if cb_window_1.is_empty() { None } else { Some(cb_window_1) });
        codebook_indices_1.push(token_1 as i64);

        let cb_row_2 = &prev_tokens_2d_2[codebook_idx + 1];
        let cb_window_2 = &cb_row_2[cb_row_2.len().saturating_sub(16)..];
        let token_2 = sample_logits(logits_2, temperature, top_k, top_p, rng,
            if cb_window_2.is_empty() { None } else { Some(cb_window_2) });
        codebook_indices_2.push(token_2 as i64);
    }

    // Pad remaining codebooks with 0 for DAC compatibility
    while codebook_indices_0.len() < NUM_CODEBOOKS {
        codebook_indices_0.push(0);
    }
    while codebook_indices_1.len() < NUM_CODEBOOKS {
        codebook_indices_1.push(0);
    }
    while codebook_indices_2.len() < NUM_CODEBOOKS {
        codebook_indices_2.push(0);
    }

    (codebook_indices_0, codebook_indices_1, codebook_indices_2)
}

/// Run ALL fast transformer layers for B=4 elements in a single command buffer.
/// x0, x1, x2, x3: [FAST_DIM] f32 inputs for each batch element
/// kv_caches_0/1/2/3: separate KV cache arrays (4 layers each)
/// pos: codebook position (same for all elements within same codebook step)
///
/// If output projection is provided, returns packed logits [logits0, logits1, logits2, logits3] (4*FAST_LOGIT_SIZE).
/// Otherwise returns packed hidden states [h0, h1, h2, h3] (4*FAST_DIM).
#[allow(clippy::too_many_arguments)]
pub fn run_fast_decode_all_layers_gpu_batch4(
    gpu: &GpuContext,
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    fast_gpu_layers: &[GpuFastLayerWeights],
    freqs_cis_at_pos: &[f32],
    kv_caches_0: &mut [GpuFastKvCache],
    kv_caches_1: &mut [GpuFastKvCache],
    kv_caches_2: &mut [GpuFastKvCache],
    kv_caches_3: &mut [GpuFastKvCache],
    pos: usize,
    scratch: &FastDecodeScratchBatch4,
    // Optional output projection (for codebooks 1-9)
    output_norm_w: Option<&metal::Buffer>,
    output_w: Option<&metal::Buffer>,
    skip_layer: Option<usize>,
) -> Vec<f32> {
    let fast_qkv_size = FAST_N_HEAD * FAST_HEAD_DIM + 2 * FAST_N_LOCAL_HEADS * FAST_HEAD_DIM;
    let q_size = FAST_N_HEAD * FAST_HEAD_DIM;
    let kv_size = FAST_N_LOCAL_HEADS * FAST_HEAD_DIM;
    let attn_out_size = FAST_N_HEAD * FAST_HEAD_DIM;

    // Write packed input: [x0, x1, x2, x3] contiguous
    {
        let dst = scratch.x_buf.contents() as *mut f32;
        unsafe {
            std::ptr::copy_nonoverlapping(x0.as_ptr(), dst, FAST_DIM);
            std::ptr::copy_nonoverlapping(x1.as_ptr(), dst.add(FAST_DIM), FAST_DIM);
            std::ptr::copy_nonoverlapping(x2.as_ptr(), dst.add(2 * FAST_DIM), FAST_DIM);
            std::ptr::copy_nonoverlapping(x3.as_ptr(), dst.add(3 * FAST_DIM), FAST_DIM);
        }
    }
    write_to_buf(&scratch.freqs_buf, freqs_cis_at_pos);

    let gqa_ratio = (FAST_N_HEAD / FAST_N_LOCAL_HEADS) as u32;
    let scale = 1.0 / (FAST_HEAD_DIM as f32).sqrt();

    let cmd = gpu.queue.new_command_buffer();

    let all_kv_caches: [&mut [GpuFastKvCache]; 4] = unsafe {
        // Safe: the four cache arrays are independent (non-overlapping) mutable slices.
        let kv0 = &mut *(kv_caches_0 as *mut [GpuFastKvCache]);
        let kv1 = &mut *(kv_caches_1 as *mut [GpuFastKvCache]);
        let kv2 = &mut *(kv_caches_2 as *mut [GpuFastKvCache]);
        let kv3 = &mut *(kv_caches_3 as *mut [GpuFastKvCache]);
        [kv0, kv1, kv2, kv3]
    };

    for layer_idx in 0..N_FAST_LAYERS {
        if skip_layer == Some(layer_idx) {
            continue;
        }
        let gw = &fast_gpu_layers[layer_idx];
        let kv_len = pos + 1;

        // Op 1: RMSNorm (batched as 4 rows)
        gpu.encode_rms_norm(cmd, &scratch.x_buf, &gw.attn_norm_w, &scratch.x_norm_buf, 4, FAST_DIM as u32, NORM_EPS);

        // Op 2: QKV batched matvec (reads weights once, produces [qkv0, qkv1, qkv2, qkv3])
        gpu.encode_matvec_batch4(cmd, &gw.wqkv, &scratch.x_norm_buf, &scratch.qkv_buf, fast_qkv_size as u32, FAST_DIM as u32);

        // Op 3-4: Q RoPE and K RoPE — per-element (different source offsets in packed qkv_buf)
        // qkv_buf layout: [qkv0[qkv_size], qkv1[qkv_size], qkv2[qkv_size], qkv3[qkv_size]]
        for elem in 0..4usize {
            let qkv_base_offset = (elem * fast_qkv_size * 4) as u64;

            // Q RoPE
            {
                let half_dim = FAST_HEAD_DIM as u32 / 2;
                let total = 1u32 * FAST_N_HEAD as u32 * half_dim;
                let seq_len_val: u32 = 1;
                let n_heads_val: u32 = FAST_N_HEAD as u32;
                let head_dim_val: u32 = FAST_HEAD_DIM as u32;
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.rope_pipeline);
                enc.set_buffer(0, Some(&scratch.qkv_buf), qkv_base_offset);
                enc.set_buffer(1, Some(&scratch.freqs_buf), 0);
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
                let half_dim = FAST_HEAD_DIM as u32 / 2;
                let total = 1u32 * FAST_N_LOCAL_HEADS as u32 * half_dim;
                let seq_len_val: u32 = 1;
                let n_heads_val: u32 = FAST_N_LOCAL_HEADS as u32;
                let head_dim_val: u32 = FAST_HEAD_DIM as u32;
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&gpu.rope_pipeline);
                enc.set_buffer(0, Some(&scratch.qkv_buf), qkv_base_offset + (q_size * 4) as u64);
                enc.set_buffer(1, Some(&scratch.freqs_buf), 0);
                enc.set_buffer(2, Some(&scratch.k_rope_buf[elem]), 0);
                enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &seq_len_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &n_heads_val as *const u32 as *const std::ffi::c_void);
                enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &head_dim_val as *const u32 as *const std::ffi::c_void);
                let threads_per_group = std::cmp::min(total as u64, 256);
                let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
                enc.dispatch_thread_groups(metal::MTLSize::new(num_groups, 1, 1), metal::MTLSize::new(threads_per_group, 1, 1));
                enc.end_encoding();
            }

            // Op 5: Scatter K/V into per-element KV cache
            let kv_cache = &all_kv_caches[elem][layer_idx];
            gpu.encode_scatter_kv(
                cmd,
                &scratch.k_rope_buf[elem], 0,
                &scratch.qkv_buf, qkv_base_offset + ((q_size + kv_size) * 4) as u64,
                &kv_cache.k_buf, &kv_cache.v_buf,
                FAST_N_LOCAL_HEADS as u32, FAST_HEAD_DIM as u32, NUM_CODEBOOKS as u32, pos as u32,
            );

            // Op 6: Attention (per-element, different KV caches)
            gpu.encode_attention(
                cmd, &scratch.q_rope_buf[elem], &kv_cache.k_buf, &kv_cache.v_buf, &scratch.attn_out_buf[elem],
                FAST_N_HEAD as u32, FAST_N_LOCAL_HEADS as u32, FAST_HEAD_DIM as u32,
                kv_len as u32, NUM_CODEBOOKS as u32, scale, gqa_ratio,
            );
        }

        // Blit-copy attention outputs into packed buffer for batched wo matvec
        // Reuse x_norm_buf as the packed attention input (it's done being read for this layer).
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

        // Op 7: wo batched matvec (packed attn_out -> packed proj)
        gpu.encode_matvec_batch4(cmd, &gw.wo, &scratch.x_norm_buf, &scratch.proj_buf, FAST_DIM as u32, (FAST_N_HEAD * FAST_HEAD_DIM) as u32);

        // Op 8: Residual add (x + proj -> h), quadrupled n for packed buffers
        gpu.encode_add(cmd, &scratch.x_buf, &scratch.proj_buf, &scratch.h_buf, (4 * FAST_DIM) as u32);

        // Op 9: FFN RMSNorm (h -> h_norm), 4 rows
        gpu.encode_rms_norm(cmd, &scratch.h_buf, &gw.ffn_norm_w, &scratch.h_norm_buf, 4, FAST_DIM as u32, NORM_EPS);

        // Op 10: Gate batched matvec (h_norm -> gate)
        gpu.encode_matvec_batch4(cmd, &gw.w1, &scratch.h_norm_buf, &scratch.gate_buf, FAST_INTERMEDIATE_SIZE as u32, FAST_DIM as u32);

        // Op 11: Up batched matvec (h_norm -> up)
        gpu.encode_matvec_batch4(cmd, &gw.w3, &scratch.h_norm_buf, &scratch.up_buf, FAST_INTERMEDIATE_SIZE as u32, FAST_DIM as u32);

        // Op 12: SiLU*mul (gate, up -> gate_up), quadrupled n
        gpu.encode_silu_mul(cmd, &scratch.gate_buf, &scratch.up_buf, &scratch.gate_up_buf, (4 * FAST_INTERMEDIATE_SIZE) as u32);

        // Op 13: Down batched matvec (gate_up -> ffn_out)
        gpu.encode_matvec_batch4(cmd, &gw.w2, &scratch.gate_up_buf, &scratch.ffn_out_buf, FAST_DIM as u32, FAST_INTERMEDIATE_SIZE as u32);

        // Op 14: Final residual add (h + ffn_out -> output), quadrupled n
        gpu.encode_add(cmd, &scratch.h_buf, &scratch.ffn_out_buf, &scratch.output_buf, (4 * FAST_DIM) as u32);

        // Between layers: blit copy output_buf -> x_buf (packed, all 4 elements)
        if layer_idx < N_FAST_LAYERS - 1 {
            let blit = cmd.new_blit_command_encoder();
            blit.copy_from_buffer(
                &scratch.output_buf, 0,
                &scratch.x_buf, 0,
                (4 * FAST_DIM * std::mem::size_of::<f32>()) as u64,
            );
            blit.end_encoding();
        }
    }

    // Optional: fused output projection (rms_norm + batched matvec for logits)
    if let (Some(norm_w), Some(out_w)) = (output_norm_w, output_w) {
        // RMSNorm on final hidden states (4 rows)
        gpu.encode_rms_norm(cmd, &scratch.output_buf, norm_w, &scratch.h_norm_buf, 4, FAST_DIM as u32, NORM_EPS);
        // Output projection batched matvec (h_norm -> logits)
        gpu.encode_matvec_batch4(cmd, out_w, &scratch.h_norm_buf, &scratch.logits_buf, FAST_LOGIT_SIZE as u32, FAST_DIM as u32);
    }

    cmd.commit();
    cmd.wait_until_completed();

    // Read back packed results
    if output_norm_w.is_some() {
        gpu.read_f32(&scratch.logits_buf, 4 * FAST_LOGIT_SIZE)
    } else {
        gpu.read_f32(&scratch.output_buf, 4 * FAST_DIM)
    }
}

/// Run the full fast AR codebook loop for 4 elements simultaneously.
/// All four elements share weights and process the same codebook indices (0..active_codebooks),
/// but have independent KV caches, embeddings, and sampling.
///
/// Returns (codebook_indices_0, codebook_indices_1, codebook_indices_2, codebook_indices_3).
#[allow(clippy::too_many_arguments)]
pub fn generate_codebooks_batch4(
    gpu: &GpuContext,
    last_hidden_0: &[f32],
    last_hidden_1: &[f32],
    last_hidden_2: &[f32],
    last_hidden_3: &[f32],
    codebook_0_val_0: i64,
    codebook_0_val_1: i64,
    codebook_0_val_2: i64,
    codebook_0_val_3: i64,
    fast_gpu_layers: &[GpuFastLayerWeights],
    fast_freq_slices: &[Vec<f32>],
    fast_kv_caches_0: &mut [GpuFastKvCache],
    fast_kv_caches_1: &mut [GpuFastKvCache],
    fast_kv_caches_2: &mut [GpuFastKvCache],
    fast_kv_caches_3: &mut [GpuFastKvCache],
    scratch: &FastDecodeScratchBatch4,
    fast_embeddings_2d: &ndarray::Array2<f32>,
    fast_norm_w_buf: &metal::Buffer,
    fast_output_buf: &metal::Buffer,
    active_codebooks: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut rand_chacha::ChaCha8Rng,
    prev_tokens_2d_0: &[Vec<usize>],
    prev_tokens_2d_1: &[Vec<usize>],
    prev_tokens_2d_2: &[Vec<usize>],
    prev_tokens_2d_3: &[Vec<usize>],
    _decode_step: usize,
    skip_layer: Option<usize>,
) -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) {
    let mut codebook_indices_0: Vec<i64> = Vec::with_capacity(active_codebooks);
    let mut codebook_indices_1: Vec<i64> = Vec::with_capacity(active_codebooks);
    let mut codebook_indices_2: Vec<i64> = Vec::with_capacity(active_codebooks);
    let mut codebook_indices_3: Vec<i64> = Vec::with_capacity(active_codebooks);

    // Reset fast KV caches for all 4 elements
    for cache in fast_kv_caches_0.iter_mut() { cache.reset(); }
    for cache in fast_kv_caches_1.iter_mut() { cache.reset(); }
    for cache in fast_kv_caches_2.iter_mut() { cache.reset(); }
    for cache in fast_kv_caches_3.iter_mut() { cache.reset(); }

    // Codebook 0: run 4 fast layers (no output projection needed)
    // Codebook 0 value comes from slow AR argmax, not fast AR inference.
    // We still need to run the forward pass to populate KV caches.
    let _fast_h = run_fast_decode_all_layers_gpu_batch4(
        gpu, last_hidden_0, last_hidden_1, last_hidden_2, last_hidden_3,
        fast_gpu_layers, &fast_freq_slices[0],
        fast_kv_caches_0, fast_kv_caches_1, fast_kv_caches_2, fast_kv_caches_3,
        0, scratch,
        None, None,
        skip_layer,
    );

    codebook_indices_0.push(codebook_0_val_0);
    codebook_indices_1.push(codebook_0_val_1);
    codebook_indices_2.push(codebook_0_val_2);
    codebook_indices_3.push(codebook_0_val_3);

    // Codebooks 1-9: autoregressive generation with batched forward pass
    for codebook_idx in 1..active_codebooks {
        let prev_token_0 = *codebook_indices_0.last().unwrap() as usize;
        let prev_token_1 = *codebook_indices_1.last().unwrap() as usize;
        let prev_token_2 = *codebook_indices_2.last().unwrap() as usize;
        let prev_token_3 = *codebook_indices_3.last().unwrap() as usize;
        let emb_0: Vec<f32> = fast_embeddings_2d.row(prev_token_0).to_vec();
        let emb_1: Vec<f32> = fast_embeddings_2d.row(prev_token_1).to_vec();
        let emb_2: Vec<f32> = fast_embeddings_2d.row(prev_token_2).to_vec();
        let emb_3: Vec<f32> = fast_embeddings_2d.row(prev_token_3).to_vec();

        // Batched: 4 fast layers + rms_norm + output projection in ONE command buffer for all 4 elements
        let packed_logits = run_fast_decode_all_layers_gpu_batch4(
            gpu, &emb_0, &emb_1, &emb_2, &emb_3,
            fast_gpu_layers, &fast_freq_slices[codebook_idx],
            fast_kv_caches_0, fast_kv_caches_1, fast_kv_caches_2, fast_kv_caches_3,
            codebook_idx, scratch,
            Some(fast_norm_w_buf), Some(fast_output_buf),
            skip_layer,
        );

        // Unpack logits: [logits0[FAST_LOGIT_SIZE], logits1[FAST_LOGIT_SIZE], logits2[FAST_LOGIT_SIZE], logits3[FAST_LOGIT_SIZE]]
        let logits_0 = &packed_logits[..FAST_LOGIT_SIZE];
        let logits_1 = &packed_logits[FAST_LOGIT_SIZE..2 * FAST_LOGIT_SIZE];
        let logits_2 = &packed_logits[2 * FAST_LOGIT_SIZE..3 * FAST_LOGIT_SIZE];
        let logits_3 = &packed_logits[3 * FAST_LOGIT_SIZE..];

        // Sample independently per element with per-codebook repetition penalty
        let cb_row_0 = &prev_tokens_2d_0[codebook_idx + 1];
        let cb_window_0 = &cb_row_0[cb_row_0.len().saturating_sub(16)..];
        let token_0 = sample_logits(logits_0, temperature, top_k, top_p, rng,
            if cb_window_0.is_empty() { None } else { Some(cb_window_0) });
        codebook_indices_0.push(token_0 as i64);

        let cb_row_1 = &prev_tokens_2d_1[codebook_idx + 1];
        let cb_window_1 = &cb_row_1[cb_row_1.len().saturating_sub(16)..];
        let token_1 = sample_logits(logits_1, temperature, top_k, top_p, rng,
            if cb_window_1.is_empty() { None } else { Some(cb_window_1) });
        codebook_indices_1.push(token_1 as i64);

        let cb_row_2 = &prev_tokens_2d_2[codebook_idx + 1];
        let cb_window_2 = &cb_row_2[cb_row_2.len().saturating_sub(16)..];
        let token_2 = sample_logits(logits_2, temperature, top_k, top_p, rng,
            if cb_window_2.is_empty() { None } else { Some(cb_window_2) });
        codebook_indices_2.push(token_2 as i64);

        let cb_row_3 = &prev_tokens_2d_3[codebook_idx + 1];
        let cb_window_3 = &cb_row_3[cb_row_3.len().saturating_sub(16)..];
        let token_3 = sample_logits(logits_3, temperature, top_k, top_p, rng,
            if cb_window_3.is_empty() { None } else { Some(cb_window_3) });
        codebook_indices_3.push(token_3 as i64);
    }

    // Pad remaining codebooks with 0 for DAC compatibility
    while codebook_indices_0.len() < NUM_CODEBOOKS {
        codebook_indices_0.push(0);
    }
    while codebook_indices_1.len() < NUM_CODEBOOKS {
        codebook_indices_1.push(0);
    }
    while codebook_indices_2.len() < NUM_CODEBOOKS {
        codebook_indices_2.push(0);
    }
    while codebook_indices_3.len() < NUM_CODEBOOKS {
        codebook_indices_3.push(0);
    }

    (codebook_indices_0, codebook_indices_1, codebook_indices_2, codebook_indices_3)
}

/// GPU-resident KV cache for one fast transformer layer.
/// K: [FAST_N_LOCAL_HEADS, NUM_CODEBOOKS, FAST_HEAD_DIM]
/// V: [FAST_N_LOCAL_HEADS, NUM_CODEBOOKS, FAST_HEAD_DIM]
pub struct GpuFastKvCache {
    pub k_buf: metal::Buffer,
    pub v_buf: metal::Buffer,
}

impl GpuFastKvCache {
    pub fn new(gpu: &GpuContext) -> Self {
        let size_bytes = (FAST_N_LOCAL_HEADS * NUM_CODEBOOKS * FAST_HEAD_DIM * std::mem::size_of::<f32>()) as u64;
        let k_buf = gpu.alloc_buffer(size_bytes);
        let v_buf = gpu.alloc_buffer(size_bytes);
        unsafe {
            std::ptr::write_bytes(k_buf.contents() as *mut u8, 0, size_bytes as usize);
            std::ptr::write_bytes(v_buf.contents() as *mut u8, 0, size_bytes as usize);
        }
        GpuFastKvCache { k_buf, v_buf }
    }

    /// Reset KV cache to zeros (reuse allocation instead of re-allocating)
    pub fn reset(&mut self) {
        let size_bytes = FAST_N_LOCAL_HEADS * NUM_CODEBOOKS * FAST_HEAD_DIM * std::mem::size_of::<f32>();
        unsafe {
            std::ptr::write_bytes(self.k_buf.contents() as *mut u8, 0, size_bytes);
            std::ptr::write_bytes(self.v_buf.contents() as *mut u8, 0, size_bytes);
        }
    }

    /// Store K/V vectors at the given position directly into GPU buffers.
    pub fn update(&mut self, pos: usize, k_new: &[f32], v_new: &[f32]) {
        let k_ptr = self.k_buf.contents() as *mut f32;
        let v_ptr = self.v_buf.contents() as *mut f32;
        for h in 0..FAST_N_LOCAL_HEADS {
            let new_base = h * FAST_HEAD_DIM;
            let cache_base = h * NUM_CODEBOOKS * FAST_HEAD_DIM + pos * FAST_HEAD_DIM;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    k_new.as_ptr().add(new_base),
                    k_ptr.add(cache_base),
                    FAST_HEAD_DIM,
                );
                std::ptr::copy_nonoverlapping(
                    v_new.as_ptr().add(new_base),
                    v_ptr.add(cache_base),
                    FAST_HEAD_DIM,
                );
            }
        }
    }
}
