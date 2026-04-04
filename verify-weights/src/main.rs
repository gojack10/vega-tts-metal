use base64::Engine;
use byteorder::{LittleEndian, ReadBytesExt};
use half::{bf16, f16};
use half::slice::HalfFloatSliceExt;
use half::vec::HalfFloatVecExt;
use ndarray::{s, Array1, Array2, Array3};
use ndarray_npy::ReadNpyExt;
use rand::Rng;
use rand::SeedableRng;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::hash::{Hash, Hasher};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write as IoWrite};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::time::Instant;

// --- Apple Accelerate BLAS FFI ---

#[allow(non_camel_case_types)]
type CBLAS_ORDER = i32;
#[allow(non_camel_case_types)]
type CBLAS_TRANSPOSE = i32;

#[allow(dead_code)]
const CBLAS_ROW_MAJOR: CBLAS_ORDER = 101;
#[allow(dead_code)]
const CBLAS_NO_TRANS: CBLAS_TRANSPOSE = 111;
#[allow(dead_code)]
const CBLAS_TRANS: CBLAS_TRANSPOSE = 112;

extern "C" {
    fn cblas_sgemm(
        order: CBLAS_ORDER,
        transa: CBLAS_TRANSPOSE,
        transb: CBLAS_TRANSPOSE,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

// --- Manifest types ---

#[derive(Deserialize, Debug, Clone)]
struct TensorInfo {
    shape: Vec<usize>,
    dtype: String,
    offset: u64,
    size_bytes: u64,
}

// --- Binary format reader ---

struct BinHeader {
    num_tensors: u32,
}

struct BinTensorEntry {
    name: String,
    shape: Vec<u32>,
    dtype: u8,
    offset: u64,
}

fn read_bin_header(r: &mut impl Read) -> BinHeader {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).expect("failed to read magic");
    assert_eq!(&magic, b"FISH", "bad magic: expected FISH");

    let version = r.read_u32::<LittleEndian>().expect("failed to read version");
    assert_eq!(version, 1, "unsupported version: {}", version);

    let num_tensors = r.read_u32::<LittleEndian>().expect("failed to read num_tensors");
    BinHeader { num_tensors }
}

fn read_bin_index(r: &mut impl Read, num_tensors: u32) -> Vec<BinTensorEntry> {
    let mut entries = Vec::with_capacity(num_tensors as usize);
    for _ in 0..num_tensors {
        let name_len = r.read_u32::<LittleEndian>().expect("name_len") as usize;
        let mut name_buf = vec![0u8; name_len];
        r.read_exact(&mut name_buf).expect("name bytes");
        let name = String::from_utf8(name_buf).expect("tensor name not utf8");

        let ndim = r.read_u32::<LittleEndian>().expect("ndim") as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(r.read_u32::<LittleEndian>().expect("shape dim"));
        }

        let dtype = r.read_u8().expect("dtype");
        let offset = r.read_u64::<LittleEndian>().expect("offset");

        entries.push(BinTensorEntry {
            name,
            shape,
            dtype,
            offset,
        });
    }
    entries
}

/// Read f32 data from a .bin file at the given byte offset, return as Vec<f32>.
fn read_f32_tensor(path: &PathBuf, data_offset: u64, num_elements: usize) -> Vec<f32> {
    let file = fs::File::open(path).expect("failed to open bin file for f32 tensor read");
    let mut reader = BufReader::new(file);
    reader
        .seek(SeekFrom::Start(data_offset))
        .expect("seek failed");

    let mut data = vec![0.0f32; num_elements];
    for v in data.iter_mut() {
        *v = reader
            .read_f32::<LittleEndian>()
            .expect("failed to read f32 element");
    }
    data
}

/// Read bf16 data from model.bin at the given byte offset, return as Vec<f32>.
fn read_bf16_tensor(path: &PathBuf, data_offset: u64, num_elements: usize) -> Vec<f32> {
    let file = fs::File::open(path).expect("failed to open model.bin for tensor read");
    let mut reader = BufReader::new(file);
    reader
        .seek(SeekFrom::Start(data_offset))
        .expect("seek failed");

    let mut buf = vec![0u8; num_elements * 2];
    reader
        .read_exact(&mut buf)
        .expect("failed to read tensor data");

    bf16_bytes_to_f32_vec(&buf)
}

/// Convert raw bf16 bytes (2 bytes per element, little-endian) to f32 Vec.
/// Used for creating f32 weight copies for cblas_sgemm during prefill.
/// Parallelized with rayon — each core converts a 256K-element chunk.
fn bf16_bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    let num_elements = bytes.len() / 2;
    let mut result = vec![0.0f32; num_elements];
    const CHUNK_ELEMS: usize = 256 * 1024;
    result
        .par_chunks_mut(CHUNK_ELEMS)
        .enumerate()
        .for_each(|(i, out)| {
            let byte_start = i * CHUNK_ELEMS * 2;
            let in_bytes = &bytes[byte_start..byte_start + out.len() * 2];
            for (j, c) in in_bytes.chunks_exact(2).enumerate() {
                out[j] = bf16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        });
    result
}

/// Read raw bf16 bytes from model.bin at the given byte offset.
/// Returns the raw bytes (2 bytes per element) without converting to f32.
/// This is used for uploading weights directly to Metal GPU buffers.
fn read_raw_bf16_bytes(path: &PathBuf, data_offset: u64, num_elements: usize) -> Vec<u8> {
    let file = fs::File::open(path).expect("failed to open model.bin for raw read");
    let mut reader = BufReader::new(file);
    reader
        .seek(SeekFrom::Start(data_offset))
        .expect("seek failed");

    let mut buf = vec![0u8; num_elements * 2];
    reader
        .read_exact(&mut buf)
        .expect("failed to read raw tensor data");
    buf
}

/// Read a float32 .npy file into a flat Vec<f32>.
fn read_f32_npy(path: &PathBuf) -> Vec<f32> {
    let file = fs::File::open(path)
        .unwrap_or_else(|e| panic!("cannot open {}: {}", path.display(), e));
    let reader = BufReader::new(file);
    // Try reading as different shapes
    let arr: ndarray::ArrayD<f32> = ndarray::ArrayD::<f32>::read_npy(reader)
        .unwrap_or_else(|e| panic!("failed to parse npy {}: {}", path.display(), e));
    arr.into_raw_vec()
}

/// Read a float32 .npy file into Array2<f32> with known shape.
fn read_f32_npy_2d(path: &PathBuf, rows: usize, cols: usize) -> Array2<f32> {
    let data = read_f32_npy(path);
    assert_eq!(
        data.len(),
        rows * cols,
        "npy size {} != expected {}x{}={}",
        data.len(),
        rows,
        cols,
        rows * cols
    );
    Array2::from_shape_vec((rows, cols), data).expect("reshape failed")
}

/// Read an int64 .npy file into a Vec<i64>.
fn read_i64_npy(path: &PathBuf) -> Vec<i64> {
    let file = fs::File::open(path)
        .unwrap_or_else(|e| panic!("cannot open {}: {}", path.display(), e));
    let reader = BufReader::new(file);
    let arr: ndarray::ArrayD<i64> = ndarray::ArrayD::<i64>::read_npy(reader)
        .unwrap_or_else(|e| panic!("failed to parse npy {}: {}", path.display(), e));
    arr.into_raw_vec()
}

// =====================================================================
// T2 operations: all in f32
// =====================================================================

/// RMSNorm: x * rsqrt(mean(x*x, dim=-1) + eps) * weight
/// Matches the custom RMSNorm in llama.py.
/// weight is bf16 in the model but we load it as f32.
fn rms_norm(x: &Array2<f32>, weight: &Array1<f32>, eps: f32) -> Array2<f32> {
    let rows = x.nrows();
    let cols = x.ncols();
    let mut out = Array2::<f32>::zeros((rows, cols));
    for i in 0..rows {
        let row = x.row(i);
        // mean of squares
        let mean_sq: f32 = row.iter().map(|v| v * v).sum::<f32>() / cols as f32;
        let scale = 1.0 / (mean_sq + eps).sqrt();
        for j in 0..cols {
            out[[i, j]] = row[j] * scale * weight[j];
        }
    }
    out
}

/// Per-head RMSNorm for QK norms.
/// x shape: [seq_len, n_heads, head_dim]
/// weight shape: [head_dim] - broadcast across all heads
fn per_head_rms_norm(
    x: &Array3<f32>,
    weight: &Array1<f32>,
    eps: f32,
) -> Array3<f32> {
    let seq_len = x.shape()[0];
    let n_heads = x.shape()[1];
    let head_dim = x.shape()[2];
    let mut out = Array3::<f32>::zeros((seq_len, n_heads, head_dim));
    for s in 0..seq_len {
        for h in 0..n_heads {
            let mut mean_sq: f32 = 0.0;
            for d in 0..head_dim {
                let v = x[[s, h, d]];
                mean_sq += v * v;
            }
            mean_sq /= head_dim as f32;
            let scale = 1.0 / (mean_sq + eps).sqrt();
            for d in 0..head_dim {
                out[[s, h, d]] = x[[s, h, d]] * scale * weight[d];
            }
        }
    }
    out
}

/// Precompute RoPE frequencies, matching llama.py precompute_freqs_cis.
/// Returns [seq_len, head_dim/2, 2] where last dim is [cos, sin].
/// The Python code stores these as bf16, so we replicate that truncation.
fn precompute_freqs_cis(seq_len: usize, head_dim: usize, base: f64) -> Array3<f32> {
    let half_dim = head_dim / 2;
    let mut freqs = Array2::<f32>::zeros((seq_len, half_dim));
    for d in 0..half_dim {
        let freq = 1.0 / base.powf((2 * d) as f64 / head_dim as f64);
        for t in 0..seq_len {
            freqs[[t, d]] = (t as f64 * freq) as f32;
        }
    }
    // Build cos/sin cache, then truncate to bf16 and back to f32
    // (matching Python which returns bf16)
    let mut cache = Array3::<f32>::zeros((seq_len, half_dim, 2));
    for t in 0..seq_len {
        for d in 0..half_dim {
            let angle = freqs[[t, d]];
            let cos_val = bf16::from_f32(angle.cos()).to_f32();
            let sin_val = bf16::from_f32(angle.sin()).to_f32();
            cache[[t, d, 0]] = cos_val;
            cache[[t, d, 1]] = sin_val;
        }
    }
    cache
}

/// Apply rotary positional embeddings.
/// x: [seq_len, n_heads, head_dim]
/// freqs_cis: [seq_len, head_dim/2, 2]
/// Returns: [seq_len, n_heads, head_dim]
fn apply_rotary_emb(
    x: &Array3<f32>,
    freqs_cis: &Array3<f32>,
) -> Array3<f32> {
    let seq_len = x.shape()[0];
    let n_heads = x.shape()[1];
    let head_dim = x.shape()[2];
    let half_dim = head_dim / 2;

    let mut out = Array3::<f32>::zeros((seq_len, n_heads, head_dim));

    for s in 0..seq_len {
        for h in 0..n_heads {
            for d in 0..half_dim {
                let x0 = x[[s, h, 2 * d]];
                let x1 = x[[s, h, 2 * d + 1]];
                let cos = freqs_cis[[s, d, 0]];
                let sin = freqs_cis[[s, d, 1]];
                out[[s, h, 2 * d]] = x0 * cos - x1 * sin;
                out[[s, h, 2 * d + 1]] = x1 * cos + x0 * sin;
            }
        }
    }
    out
}

/// Matrix multiply: [rows, inner] @ [inner, cols] -> [rows, cols]
fn matmul(a: &Array2<f32>, b: &Array2<f32>) -> Array2<f32> {
    a.dot(b)
}

/// Linear layer (no bias): output = input @ weight.T
/// input: [seq_len, in_dim], weight: [out_dim, in_dim]
/// output: [seq_len, out_dim]
fn linear(input: &Array2<f32>, weight: &Array2<f32>) -> Array2<f32> {
    let m = input.shape()[0]; // seq_len
    let k = input.shape()[1]; // in_dim
    let n = weight.shape()[0]; // out_dim
    assert_eq!(weight.shape()[1], k, "linear: dimension mismatch");

    let mut out = Array2::<f32>::zeros((m, n));

    // Use cblas_sgemm directly: C[M,N] = A[M,K] * B^T[K,N] where B is [N,K]
    // This avoids the weight.t().to_owned() allocation.
    let (input_ptr, input_stride) = if let Some(slice) = input.as_slice() {
        (slice.as_ptr(), k as i32)
    } else {
        // Non-contiguous: fall back to ndarray dot
        return matmul(input, &weight.t().to_owned());
    };
    let (weight_ptr, weight_stride) = if let Some(slice) = weight.as_slice() {
        (slice.as_ptr(), k as i32)
    } else {
        return matmul(input, &weight.t().to_owned());
    };

    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,   // A = input [M, K]
            CBLAS_TRANS,      // B = weight [N, K] transposed
            m as i32,
            n as i32,
            k as i32,
            1.0,
            input_ptr,
            input_stride,
            weight_ptr,
            weight_stride,
            0.0,
            out.as_slice_mut().unwrap().as_mut_ptr(),
            n as i32,
        );
    }
    out
}

/// SiLU activation: x * sigmoid(x)
fn silu(x: &Array2<f32>) -> Array2<f32> {
    x.mapv(|v| v * (1.0 / (1.0 + (-v).exp())))
}

/// GQA causal self-attention.
/// q: [seq_len, n_head, head_dim]
/// k: [seq_len, n_kv_head, head_dim]
/// v: [seq_len, n_kv_head, head_dim]
/// Returns: [seq_len, n_head * head_dim]
fn gqa_causal_attention(
    q: &Array3<f32>,
    k: &Array3<f32>,
    v: &Array3<f32>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
) -> Array2<f32> {
    let seq_len = q.shape()[0];
    let gqa_ratio = n_head / n_kv_head;
    let scale = 1.0 / (head_dim as f32).sqrt();

    // Output: [seq_len, n_head * head_dim]
    let mut out = Array2::<f32>::zeros((seq_len, n_head * head_dim));

    for h in 0..n_head {
        let kv_h = h / gqa_ratio; // which KV head this Q head maps to

        // Compute attention scores: [seq_len, seq_len]
        // For each query position, compute dot product with all key positions
        let mut scores = Array2::<f32>::zeros((seq_len, seq_len));
        for qi in 0..seq_len {
            for ki in 0..seq_len {
                if ki > qi {
                    // Causal: future positions get -inf
                    scores[[qi, ki]] = f32::NEG_INFINITY;
                } else {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[[qi, h, d]] * k[[ki, kv_h, d]];
                    }
                    scores[[qi, ki]] = dot * scale;
                }
            }
        }

        // Softmax per query position
        for qi in 0..seq_len {
            let max_score = scores
                .row(qi)
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0f32;
            for ki in 0..seq_len {
                let e = (scores[[qi, ki]] - max_score).exp();
                scores[[qi, ki]] = e;
                sum_exp += e;
            }
            for ki in 0..seq_len {
                scores[[qi, ki]] /= sum_exp;
            }
        }

        // Weighted sum of values
        for qi in 0..seq_len {
            for d in 0..head_dim {
                let mut val = 0.0f32;
                for ki in 0..seq_len {
                    val += scores[[qi, ki]] * v[[ki, kv_h, d]];
                }
                out[[qi, h * head_dim + d]] = val;
            }
        }
    }

    out
}

/// Causal attention with a position offset: Q has fewer rows than K/V.
///
/// Q shape: [q_len, n_head, head_dim]       — only the NEW tokens
/// K shape: [kv_len, n_kv_head, head_dim]   — ALL tokens (cached prefix + new)
/// V shape: [kv_len, n_kv_head, head_dim]   — ALL tokens (cached prefix + new)
///
/// `q_offset` is the absolute position of the first Q token. The causal mask
/// allows query at index `qi` (absolute position `q_offset + qi`) to attend to
/// key at index `ki` only if `ki <= q_offset + qi`.
///
/// Returns [q_len, n_head * head_dim].
fn gqa_causal_attention_with_offset(
    q: &Array3<f32>,
    k: &Array3<f32>,
    v: &Array3<f32>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    q_offset: usize,
) -> Array2<f32> {
    let q_len = q.shape()[0];
    let kv_len = k.shape()[0];
    let gqa_ratio = n_head / n_kv_head;
    let scale = 1.0 / (head_dim as f32).sqrt();

    // Output: [q_len, n_head * head_dim]
    let mut out = Array2::<f32>::zeros((q_len, n_head * head_dim));

    for h in 0..n_head {
        let kv_h = h / gqa_ratio;

        // Compute attention scores: [q_len, kv_len]
        let mut scores = Array2::<f32>::zeros((q_len, kv_len));
        for qi in 0..q_len {
            let abs_pos = q_offset + qi;
            for ki in 0..kv_len {
                if ki > abs_pos {
                    // Causal: future positions get -inf
                    scores[[qi, ki]] = f32::NEG_INFINITY;
                } else {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[[qi, h, d]] * k[[ki, kv_h, d]];
                    }
                    scores[[qi, ki]] = dot * scale;
                }
            }
        }

        // Softmax per query position
        for qi in 0..q_len {
            let max_score = scores
                .row(qi)
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0f32;
            for ki in 0..kv_len {
                let e = (scores[[qi, ki]] - max_score).exp();
                scores[[qi, ki]] = e;
                sum_exp += e;
            }
            for ki in 0..kv_len {
                scores[[qi, ki]] /= sum_exp;
            }
        }

        // Weighted sum of values
        for qi in 0..q_len {
            for d in 0..head_dim {
                let mut val = 0.0f32;
                for ki in 0..kv_len {
                    val += scores[[qi, ki]] * v[[ki, kv_h, d]];
                }
                out[[qi, h * head_dim + d]] = val;
            }
        }
    }

    out
}

/// Windowed causal attention: each query position attends only to the last
/// `window_size` key positions (instead of all previous positions). This turns
/// O(n^2) full attention into O(n * window_size).
///
/// The mask is: position qi can attend to position ki iff ki <= qi AND
/// qi - ki < window_size. Positions outside the window are skipped entirely
/// (not just masked to -inf), so the inner loops are bounded by window_size.
///
/// When window_size >= seq_len this is equivalent to full causal attention.
fn gqa_windowed_causal_attention(
    q: &Array3<f32>,
    k: &Array3<f32>,
    v: &Array3<f32>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    window_size: usize,
) -> Array2<f32> {
    let seq_len = q.shape()[0];
    let gqa_ratio = n_head / n_kv_head;
    let scale = 1.0 / (head_dim as f32).sqrt();

    // Output: [seq_len, n_head * head_dim]
    let mut out = Array2::<f32>::zeros((seq_len, n_head * head_dim));

    for h in 0..n_head {
        let kv_h = h / gqa_ratio;

        for qi in 0..seq_len {
            // Window: attend to positions [ki_start, qi] inclusive
            let ki_start = qi.saturating_sub(window_size - 1);
            let ki_end = qi + 1; // exclusive upper bound
            let win_len = ki_end - ki_start;

            // Compute attention scores only within the window
            let mut scores = vec![0.0f32; win_len];
            for (wi, ki) in (ki_start..ki_end).enumerate() {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[[qi, h, d]] * k[[ki, kv_h, d]];
                }
                scores[wi] = dot * scale;
            }

            // Softmax over the window
            let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0f32;
            for s in scores.iter_mut() {
                let e = (*s - max_score).exp();
                *s = e;
                sum_exp += e;
            }
            for s in scores.iter_mut() {
                *s /= sum_exp;
            }

            // Weighted sum of values within the window
            for d in 0..head_dim {
                let mut val = 0.0f32;
                for (wi, ki) in (ki_start..ki_end).enumerate() {
                    val += scores[wi] * v[[ki, kv_h, d]];
                }
                out[[qi, h * head_dim + d]] = val;
            }
        }
    }

    out
}

// =====================================================================
// Model weight loader
// =====================================================================

struct ModelBin {
    file: std::fs::File,
    data_section_offset: u64,
    manifest: HashMap<String, TensorInfo>,
}

impl ModelBin {
    fn open(export_dir: &PathBuf) -> Self {
        let model_path = export_dir.join("model.bin");
        let model_file = fs::File::open(&model_path).expect("cannot open model.bin");
        let mut reader = BufReader::new(model_file);

        let header = read_bin_header(&mut reader);
        let _index = read_bin_index(&mut reader, header.num_tensors);
        let data_section_offset = reader.stream_position().expect("stream_position");

        let manifest_path = export_dir.join("weights_manifest.json");
        let manifest_text =
            fs::read_to_string(&manifest_path).expect("cannot read weights_manifest.json");
        let manifest: HashMap<String, TensorInfo> =
            serde_json::from_str(&manifest_text).expect("bad manifest json");

        println!(
            "Loaded model.bin: {} tensors, data starts at byte {}",
            manifest.len(),
            data_section_offset,
        );

        // Re-open for pread — single file handle, no per-tensor open/seek/close overhead
        let file = fs::File::open(&model_path).expect("cannot reopen model.bin for pread");

        ModelBin { file, data_section_offset, manifest }
    }

    /// Create a second ModelBin sharing the same manifest but with an independent file handle.
    /// Allows concurrent reads from separate threads without contending on a single fd.
    fn clone_handle(&self) -> Self {
        let file = self.file.try_clone().expect("clone model.bin file handle");
        ModelBin { file, data_section_offset: self.data_section_offset, manifest: self.manifest.clone() }
    }

    /// pread raw bytes from model.bin at the given offset
    fn pread_bytes(&self, offset: u64, len: usize) -> Vec<u8> {
        let mut buf = vec![0u8; len];
        self.file.read_exact_at(&mut buf, offset).expect("pread failed");
        buf
    }

    /// pread a named bf16 tensor into a pre-allocated buffer (no alloc/dealloc overhead)
    fn pread_into(&self, name: &str, buf: &mut [u8]) {
        let info = self.manifest.get(name)
            .unwrap_or_else(|| panic!("tensor '{}' not found in manifest", name));
        let byte_len = info.shape.iter().product::<usize>() * 2;
        assert_eq!(buf.len(), byte_len, "pread_into buffer size mismatch for {}: {} vs {}", name, buf.len(), byte_len);
        let abs_offset = self.data_section_offset + info.offset;
        self.file.read_exact_at(buf, abs_offset).expect("pread_into failed");
    }

    /// Get (absolute_offset, num_elements, shape) for a tensor
    fn tensor_meta(&self, name: &str) -> (u64, usize, Vec<usize>) {
        let info = self.manifest.get(name)
            .unwrap_or_else(|| panic!("tensor '{}' not found in manifest", name));
        let n: usize = info.shape.iter().product();
        (self.data_section_offset + info.offset, n, info.shape.clone())
    }

    /// Slice raw bf16 bytes from a pre-read bulk buffer
    fn slice_raw_bf16<'a>(&self, bulk: &'a [u8], bulk_start: u64, name: &str) -> (&'a [u8], Vec<usize>) {
        let (abs_off, n, shape) = self.tensor_meta(name);
        let rel = (abs_off - bulk_start) as usize;
        let byte_len = n * 2;
        (&bulk[rel..rel + byte_len], shape)
    }

    /// Slice and convert a 1D tensor from a pre-read bulk buffer
    fn slice_1d(&self, bulk: &[u8], bulk_start: u64, name: &str) -> Array1<f32> {
        let (bytes, shape) = self.slice_raw_bf16(bulk, bulk_start, name);
        assert_eq!(shape.len(), 1, "{} is not 1D: {:?}", name, shape);
        Array1::from(bf16_bytes_to_f32_vec(bytes))
    }

    /// Load a 1D tensor as Vec<f32>
    fn load_1d(&self, name: &str) -> Array1<f32> {
        let info = self
            .manifest
            .get(name)
            .unwrap_or_else(|| panic!("tensor '{}' not found in manifest", name));
        assert_eq!(info.shape.len(), 1, "{} is not 1D: {:?}", name, info.shape);
        let n = info.shape[0];
        let abs_offset = self.data_section_offset + info.offset;
        let buf = self.pread_bytes(abs_offset, n * 2);
        Array1::from(bf16_bytes_to_f32_vec(&buf))
    }

    /// Load raw bf16 bytes for a tensor (for GPU upload).
    /// Returns (raw_bytes, shape).
    fn load_raw_bf16(&self, name: &str) -> (Vec<u8>, Vec<usize>) {
        let info = self
            .manifest
            .get(name)
            .unwrap_or_else(|| panic!("tensor '{}' not found in manifest", name));
        let num_elements: usize = info.shape.iter().product();
        let abs_offset = self.data_section_offset + info.offset;
        let buf = self.pread_bytes(abs_offset, num_elements * 2);
        (buf, info.shape.clone())
    }

    /// Load a 2D tensor as Array2<f32>
    fn load_2d(&self, name: &str) -> Array2<f32> {
        let info = self
            .manifest
            .get(name)
            .unwrap_or_else(|| panic!("tensor '{}' not found in manifest", name));
        assert_eq!(info.shape.len(), 2, "{} is not 2D: {:?}", name, info.shape);
        let rows = info.shape[0];
        let cols = info.shape[1];
        let n = rows * cols;
        let abs_offset = self.data_section_offset + info.offset;
        let buf = self.pread_bytes(abs_offset, n * 2);
        Array2::from_shape_vec((rows, cols), bf16_bytes_to_f32_vec(&buf)).expect("reshape failed")
    }
}

// =====================================================================
// Codec binary weight loader (f32 format)
// =====================================================================

struct CodecBin {
    bin_path: PathBuf,
    data_section_offset: u64,
    manifest: HashMap<String, TensorInfo>,
    /// f16 weight cache: stores tensors in half precision to halve memory footprint.
    /// On cache hit, converts f16 -> f32 for BLAS (avoids disk I/O).
    /// Thread-safe via RwLock for pipelined DAC on background threads.
    f16_cache: RwLock<HashMap<String, (Vec<f16>, Vec<usize>)>>,
}

impl CodecBin {
    fn open(export_dir: &PathBuf) -> Self {
        let bin_path = export_dir.join("codec.bin");
        let bin_file = fs::File::open(&bin_path).expect("cannot open codec.bin");
        let mut reader = BufReader::new(bin_file);

        let header = read_bin_header(&mut reader);
        let _index = read_bin_index(&mut reader, header.num_tensors);
        let data_section_offset = reader.stream_position().expect("stream_position");

        let manifest_path = export_dir.join("codec_manifest.json");
        let manifest_text =
            fs::read_to_string(&manifest_path).expect("cannot read codec_manifest.json");
        let manifest: HashMap<String, TensorInfo> =
            serde_json::from_str(&manifest_text).expect("bad manifest json");

        println!(
            "Loaded codec.bin: {} tensors, data starts at byte {}",
            manifest.len(),
            data_section_offset
        );

        CodecBin {
            bin_path,
            data_section_offset,
            manifest,
            f16_cache: RwLock::new(HashMap::new()),
        }
    }

    /// Load a flat tensor as Vec<f32> with arbitrary shape.
    /// Uses the f16 weight cache: first access reads from disk and caches in f16,
    /// subsequent accesses convert cached f16 -> f32 (no I/O).
    /// The f16 storage halves memory footprint and improves CPU cache behavior.
    fn load_flat(&self, name: &str) -> (Vec<f32>, Vec<usize>) {
        // Fast path: check cache (read lock)
        {
            let cache = self.f16_cache.read().unwrap();
            if let Some((f16_data, shape)) = cache.get(name) {
                // Bulk f16 -> f32 conversion (SIMD-optimized in half crate)
                let mut f32_data = vec![0.0f32; f16_data.len()];
                f16_data.convert_to_f32_slice(&mut f32_data);
                return (f32_data, shape.clone());
            }
        }

        // Slow path: read from disk, cache as f16
        let info = self
            .manifest
            .get(name)
            .unwrap_or_else(|| panic!("codec tensor '{}' not found in manifest", name));
        let num_elements: usize = info.shape.iter().product();
        let abs_offset = self.data_section_offset + info.offset;
        let f32_data: Vec<f32> = if info.dtype == "f32" {
            read_f32_tensor(&self.bin_path, abs_offset, num_elements)
        } else if info.dtype == "bf16" {
            read_bf16_tensor(&self.bin_path, abs_offset, num_elements)
        } else {
            panic!("unsupported dtype '{}' for {}", info.dtype, name);
        };

        // Store in cache as f16 (bulk SIMD-optimized conversion)
        let f16_data: Vec<f16> = Vec::from_f32_slice(&f32_data);
        let shape = info.shape.clone();
        {
            let mut cache = self.f16_cache.write().unwrap();
            cache.insert(name.to_string(), (f16_data, shape.clone()));
        }

        (f32_data, shape)
    }

    /// Load a flat tensor directly from disk, bypassing the f16 cache.
    /// Used for paths where f16 precision loss is not acceptable or caching is unwanted.
    #[allow(dead_code)]
    fn load_flat_uncached(&self, name: &str) -> (Vec<f32>, Vec<usize>) {
        let info = self
            .manifest
            .get(name)
            .unwrap_or_else(|| panic!("codec tensor '{}' not found in manifest", name));
        let num_elements: usize = info.shape.iter().product();
        let abs_offset = self.data_section_offset + info.offset;
        let data: Vec<f32> = if info.dtype == "f32" {
            read_f32_tensor(&self.bin_path, abs_offset, num_elements)
        } else if info.dtype == "bf16" {
            read_bf16_tensor(&self.bin_path, abs_offset, num_elements)
        } else {
            panic!("unsupported dtype '{}' for {}", info.dtype, name);
        };
        (data, info.shape.clone())
    }

    /// Load a 1D tensor (or squeeze a tensor whose non-trivial dim is 1D, e.g. [1, C, 1] -> [C])
    fn load_1d(&self, name: &str) -> Vec<f32> {
        let (data, shape) = self.load_flat(name);
        // Allow shapes like [C], [1, C, 1], [C, 1, 1], etc.
        let non_one_dims: Vec<usize> = shape.iter().filter(|&&d| d != 1).cloned().collect();
        if non_one_dims.len() > 1 {
            panic!("{} cannot be squeezed to 1D: {:?}", name, shape);
        }
        data
    }

    /// Load a 2D tensor as flat Vec<f32> with (rows, cols)
    fn load_2d(&self, name: &str) -> (Vec<f32>, usize, usize) {
        let (data, shape) = self.load_flat(name);
        assert_eq!(shape.len(), 2, "{} is not 2D: {:?}", name, shape);
        (data, shape[0], shape[1])
    }

    /// Load a 3D tensor as flat Vec<f32> with (d0, d1, d2)
    fn load_3d(&self, name: &str) -> (Vec<f32>, usize, usize, usize) {
        let (data, shape) = self.load_flat(name);
        assert_eq!(shape.len(), 3, "{} is not 3D: {:?}", name, shape);
        (data, shape[0], shape[1], shape[2])
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.manifest.contains_key(name)
    }

    fn tensor_shape(&self, name: &str) -> Vec<usize> {
        self.manifest
            .get(name)
            .unwrap_or_else(|| panic!("codec tensor '{}' not found", name))
            .shape
            .clone()
    }

    /// Eagerly load all DAC decoder weights into the f16 cache.
    /// Call once at startup to eliminate disk I/O during decode.
    /// Returns (num_tensors_cached, total_f16_bytes).
    fn warmup_dac_cache(&self) -> (usize, usize) {
        let warmup_start = Instant::now();
        let mut names: Vec<String> = Vec::new();

        // Quantizer codebook + out_proj weights
        names.push("quantizer.semantic_quantizer.quantizers.0.codebook.weight".to_string());
        names.push("quantizer.semantic_quantizer.quantizers.0.out_proj.weight".to_string());
        names.push("quantizer.semantic_quantizer.quantizers.0.out_proj.bias".to_string());
        for cb in 0..9 {
            names.push(format!("quantizer.quantizer.quantizers.{}.codebook.weight", cb));
            names.push(format!("quantizer.quantizer.quantizers.{}.out_proj.weight", cb));
            names.push(format!("quantizer.quantizer.quantizers.{}.out_proj.bias", cb));
        }

        // Post-module transformer (8 layers)
        for layer in 0..8 {
            let lp = format!("quantizer.post_module.layers.{}", layer);
            names.push(format!("{}.attention_norm.weight", lp));
            names.push(format!("{}.attention.wqkv.weight", lp));
            names.push(format!("{}.attention.wo.weight", lp));
            names.push(format!("{}.attention_layer_scale.gamma", lp));
            names.push(format!("{}.ffn_norm.weight", lp));
            names.push(format!("{}.feed_forward.w1.weight", lp));
            names.push(format!("{}.feed_forward.w3.weight", lp));
            names.push(format!("{}.feed_forward.w2.weight", lp));
            names.push(format!("{}.ffn_layer_scale.gamma", lp));
        }
        names.push("quantizer.post_module.norm.weight".to_string());

        // Quantizer upsample (2 stages)
        for stage in 0..2 {
            let prefix = format!("quantizer.upsample.{}", stage);
            names.push(format!("{}.0.conv.weight", prefix));
            names.push(format!("{}.0.conv.bias", prefix));
            names.push(format!("{}.1.dwconv.conv.weight", prefix));
            names.push(format!("{}.1.dwconv.conv.bias", prefix));
            names.push(format!("{}.1.norm.weight", prefix));
            names.push(format!("{}.1.norm.bias", prefix));
            names.push(format!("{}.1.pwconv1.weight", prefix));
            names.push(format!("{}.1.pwconv1.bias", prefix));
            names.push(format!("{}.1.pwconv2.weight", prefix));
            names.push(format!("{}.1.pwconv2.bias", prefix));
            names.push(format!("{}.1.gamma", prefix));
        }

        // Decoder: initial conv
        names.push("decoder.model.0.conv.weight".to_string());
        names.push("decoder.model.0.conv.bias".to_string());

        // Decoder blocks (4 blocks, each with snake + conv_transpose + 3 residual units)
        for i in 1..=4 {
            let prefix = format!("decoder.model.{}", i);
            names.push(format!("{}.block.0.alpha", prefix));
            names.push(format!("{}.block.1.conv.weight", prefix));
            names.push(format!("{}.block.1.conv.bias", prefix));
            for ru in 2..=4 {
                names.push(format!("{}.block.{}.block.0.alpha", prefix, ru));
                names.push(format!("{}.block.{}.block.1.conv.weight", prefix, ru));
                names.push(format!("{}.block.{}.block.1.conv.bias", prefix, ru));
                names.push(format!("{}.block.{}.block.2.alpha", prefix, ru));
                names.push(format!("{}.block.{}.block.3.conv.weight", prefix, ru));
                names.push(format!("{}.block.{}.block.3.conv.bias", prefix, ru));
            }
        }

        // Final snake + conv + tanh
        names.push("decoder.model.5.alpha".to_string());
        names.push("decoder.model.6.conv.weight".to_string());
        names.push("decoder.model.6.conv.bias".to_string());

        // Load all weights (populates the f16 cache via load_flat)
        let mut total_f16_bytes: usize = 0;
        let mut count = 0;
        for name in &names {
            if self.manifest.contains_key(name.as_str()) {
                let _ = self.load_flat(name);
                let cache = self.f16_cache.read().unwrap();
                if let Some((data, _)) = cache.get(name.as_str()) {
                    total_f16_bytes += data.len() * 2; // 2 bytes per f16
                }
                count += 1;
            }
        }

        let elapsed = warmup_start.elapsed();
        println!(
            "  DAC f16 weight cache: {} tensors, {:.1} MB f16 ({:.1} MB f32 equivalent), loaded in {:.0}ms",
            count,
            total_f16_bytes as f64 / 1e6,
            total_f16_bytes as f64 * 2.0 / 1e6,
            elapsed.as_secs_f64() * 1000.0,
        );

        (count, total_f16_bytes)
    }
}

/// Pre-cached DAC decoder weights: ALL weights pre-converted to f16 and uploaded as GPU buffers.
/// Created once at startup, reused for every DAC decode call. Eliminates per-call CPU→GPU weight
/// uploads, f32→f16 conversion, and weight extraction overhead (~72 GPU syncs → 1).
struct DacGpuCache {
    /// (transposed_weight_buf, bias_buf) for ConvTranspose1d in decoder blocks 0-3
    ct_buffers: Vec<(metal::Buffer, metal::Buffer)>,

    /// Initial conv (k=7, 1024→1536): weight stored as [7, 1536, 1024] with per-tap access via offset
    initial_conv_weight: metal::Buffer,
    initial_conv_bias: metal::Buffer,

    /// Per decoder block snake alpha (4 blocks)
    block_snake_alpha: Vec<metal::Buffer>,

    /// Per residual unit (4 blocks x 3 RUs = 12), indexed as [block_idx * 3 + ru_idx]
    ru_snake1_alpha: Vec<metal::Buffer>,
    ru_conv1_weight: Vec<metal::Buffer>,   // [7, ch, ch] f16, 7 taps packed contiguously
    ru_conv1_bias: Vec<metal::Buffer>,
    ru_snake2_alpha: Vec<metal::Buffer>,
    ru_conv2_weight: Vec<metal::Buffer>,   // [ch, ch] f16 (k=1)
    ru_conv2_bias: Vec<metal::Buffer>,

    /// Final layers
    final_snake_alpha: metal::Buffer,
    final_conv_weight: metal::Buffer,      // [7, 1, 96] f16, 7 taps packed
    final_conv_bias: metal::Buffer,
}

impl DacGpuCache {
    /// Extract conv1d weight taps: from [out_ch, in_ch, kernel_size] to [kernel_size, out_ch, in_ch]
    /// and upload as a single contiguous f16 GPU buffer.
    fn extract_conv_taps(weight_f32: &[f32], out_ch: usize, in_ch: usize, kernel_size: usize, gpu: &GpuContext) -> metal::Buffer {
        let mut extracted = vec![0.0f32; kernel_size * out_ch * in_ch];
        for k in 0..kernel_size {
            for oc in 0..out_ch {
                for ic in 0..in_ch {
                    extracted[k * out_ch * in_ch + oc * in_ch + ic] =
                        weight_f32[oc * in_ch * kernel_size + ic * kernel_size + k];
                }
            }
        }
        let f16_data: Vec<f16> = Vec::from_f32_slice(&extracted);
        gpu.upload_f16(&f16_data)
    }

    fn new(codec: &CodecBin, gpu: &GpuContext) -> Self {
        let warmup_start = Instant::now();

        // ConvTranspose1d configs: (in_dim, out_dim, kernel_size)
        let ct_blocks: [(usize, usize, usize); 4] = [
            (1536, 768, 16),  // decoder.model.1: stride=8, ks=16
            (768, 384, 16),   // decoder.model.2: stride=8, ks=16
            (384, 192, 8),    // decoder.model.3: stride=4, ks=8
            (192, 96, 4),     // decoder.model.4: stride=2, ks=4
        ];

        // Decoder block configs: (in_dim, out_dim, stride)
        let block_configs: [(usize, usize, usize); 4] = [
            (1536, 768, 8),
            (768, 384, 8),
            (384, 192, 4),
            (192, 96, 2),
        ];

        // === ConvTranspose1d weights (existing logic) ===
        let mut ct_buffers = Vec::with_capacity(4);
        for (i, &(in_dim, out_dim, kernel_size)) in ct_blocks.iter().enumerate() {
            let prefix = format!("decoder.model.{}", i + 1);
            let out_ch_ks = out_dim * kernel_size;
            let in_ch = in_dim;

            let (ct_w, _, _, _) = codec.load_3d(&format!("{}.block.1.conv.weight", prefix));
            let mut ct_w_t = vec![0.0f32; ct_w.len()];
            for r in 0..in_ch {
                for c in 0..out_ch_ks {
                    ct_w_t[c * in_ch + r] = ct_w[r * out_ch_ks + c];
                }
            }
            let ct_w_f16: Vec<f16> = Vec::from_f32_slice(&ct_w_t);
            let w_buf = gpu.upload_f16(&ct_w_f16);

            let ct_b = codec.load_1d(&format!("{}.block.1.conv.bias", prefix));
            let ct_b_f16: Vec<f16> = Vec::from_f32_slice(&ct_b);
            let bias_buf = gpu.upload_f16(&ct_b_f16);

            ct_buffers.push((w_buf, bias_buf));
        }

        // === Initial conv (decoder.model.0): k=7, 1024→1536 ===
        let (init_w_f32, _) = codec.load_flat("decoder.model.0.conv.weight");
        let initial_conv_weight = Self::extract_conv_taps(&init_w_f32, 1536, 1024, 7, gpu);
        let init_b_f32 = codec.load_1d("decoder.model.0.conv.bias");
        let initial_conv_bias = gpu.upload_f16(&Vec::from_f32_slice(&init_b_f32));

        // === Per-block snake alphas ===
        let mut block_snake_alpha = Vec::with_capacity(4);
        for i in 0..4 {
            let alpha_f32 = codec.load_1d(&format!("decoder.model.{}.block.0.alpha", i + 1));
            block_snake_alpha.push(gpu.upload_f16(&Vec::from_f32_slice(&alpha_f32)));
        }

        // === Per residual unit weights (4 blocks x 3 RUs = 12) ===
        let mut ru_snake1_alpha = Vec::with_capacity(12);
        let mut ru_conv1_weight = Vec::with_capacity(12);
        let mut ru_conv1_bias = Vec::with_capacity(12);
        let mut ru_snake2_alpha = Vec::with_capacity(12);
        let mut ru_conv2_weight = Vec::with_capacity(12);
        let mut ru_conv2_bias = Vec::with_capacity(12);

        for (block_idx, &(_in_dim, out_dim, _stride)) in block_configs.iter().enumerate() {
            let ch = out_dim; // RU channels = block output dim
            for ru_idx in 0..3 {
                let ru_prefix = format!("decoder.model.{}.block.{}", block_idx + 1, ru_idx + 2);

                // Snake1 alpha
                let alpha1 = codec.load_1d(&format!("{}.block.0.alpha", ru_prefix));
                ru_snake1_alpha.push(gpu.upload_f16(&Vec::from_f32_slice(&alpha1)));

                // Conv1 (k=7): extract taps [7, ch, ch]
                let (conv1_w_f32, _) = codec.load_flat(&format!("{}.block.1.conv.weight", ru_prefix));
                ru_conv1_weight.push(Self::extract_conv_taps(&conv1_w_f32, ch, ch, 7, gpu));

                let conv1_b = codec.load_1d(&format!("{}.block.1.conv.bias", ru_prefix));
                ru_conv1_bias.push(gpu.upload_f16(&Vec::from_f32_slice(&conv1_b)));

                // Snake2 alpha
                let alpha2 = codec.load_1d(&format!("{}.block.2.alpha", ru_prefix));
                ru_snake2_alpha.push(gpu.upload_f16(&Vec::from_f32_slice(&alpha2)));

                // Conv2 (k=1): weight [ch, ch, 1] -> [ch, ch]
                let (conv2_w_f32, _) = codec.load_flat(&format!("{}.block.3.conv.weight", ru_prefix));
                let conv2_w_f16: Vec<f16> = Vec::from_f32_slice(&conv2_w_f32);
                ru_conv2_weight.push(gpu.upload_f16(&conv2_w_f16));

                let conv2_b = codec.load_1d(&format!("{}.block.3.conv.bias", ru_prefix));
                ru_conv2_bias.push(gpu.upload_f16(&Vec::from_f32_slice(&conv2_b)));
            }
        }

        // === Final: snake alpha + conv (k=7, 96→1) ===
        let final_alpha = codec.load_1d("decoder.model.5.alpha");
        let final_snake_alpha = gpu.upload_f16(&Vec::from_f32_slice(&final_alpha));

        let (final_w_f32, _) = codec.load_flat("decoder.model.6.conv.weight");
        let final_conv_weight = Self::extract_conv_taps(&final_w_f32, 1, 96, 7, gpu);

        let final_b = codec.load_1d("decoder.model.6.conv.bias");
        let final_conv_bias = gpu.upload_f16(&Vec::from_f32_slice(&final_b));

        let elapsed = warmup_start.elapsed();
        println!(
            "  DAC GPU buffer cache: all decoder weights pre-extracted+uploaded in {:.0}ms",
            elapsed.as_secs_f64() * 1000.0
        );

        DacGpuCache {
            ct_buffers,
            initial_conv_weight,
            initial_conv_bias,
            block_snake_alpha,
            ru_snake1_alpha,
            ru_conv1_weight,
            ru_conv1_bias,
            ru_snake2_alpha,
            ru_conv2_weight,
            ru_conv2_bias,
            final_snake_alpha,
            final_conv_weight,
            final_conv_bias,
        }
    }
}

// =====================================================================
// Comparison helpers
// =====================================================================

fn compare_tensors(name: &str, computed: &[f32], reference: &[f32], tolerance: f32) -> bool {
    assert_eq!(
        computed.len(),
        reference.len(),
        "{}: size mismatch {} vs {}",
        name,
        computed.len(),
        reference.len()
    );
    let mut max_diff: f32 = 0.0;
    let mut sum_diff: f32 = 0.0;
    let mut worst_idx = 0usize;
    for i in 0..computed.len() {
        let d = (computed[i] - reference[i]).abs();
        sum_diff += d;
        if d > max_diff {
            max_diff = d;
            worst_idx = i;
        }
    }
    let mean_diff = sum_diff / computed.len() as f32;
    let pass = max_diff < tolerance;

    println!(
        "  {}: max_diff={:.6e} mean_diff={:.6e} tol={:.1e} {}",
        name,
        max_diff,
        mean_diff,
        tolerance,
        if pass { "PASS" } else { "FAIL" }
    );

    if !pass {
        println!(
            "    worst at [{}]: computed={:.6} ref={:.6} diff={:.6e}",
            worst_idx, computed[worst_idx], reference[worst_idx], max_diff
        );
        // Print a few more
        let mut indexed: Vec<(usize, f32)> = computed
            .iter()
            .zip(reference.iter())
            .enumerate()
            .map(|(i, (c, r))| (i, (c - r).abs()))
            .collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        for (idx, val) in indexed.iter().take(5) {
            println!(
                "    [{}] computed={:.6} ref={:.6} diff={:.6e}",
                idx, computed[*idx], reference[*idx], val
            );
        }
    }

    pass
}

// =====================================================================
// T1 mode (original matmul verification)
// =====================================================================

fn run_t1(export_dir: &PathBuf) {
    println!("=== T1: Single matmul verification ===");

    let model_path = export_dir.join("model.bin");
    println!("Reading {}...", model_path.display());

    let model_file = fs::File::open(&model_path).expect("cannot open model.bin");
    let mut reader = BufReader::new(model_file);

    let header = read_bin_header(&mut reader);
    println!("Magic: OK (FISH)");
    println!("Num tensors: {}", header.num_tensors);

    let index = read_bin_index(&mut reader, header.num_tensors);
    let data_section_offset = reader.stream_position().expect("stream_position");
    println!("Data section starts at byte offset: {}", data_section_offset);

    for (i, e) in index.iter().enumerate().take(5) {
        println!(
            "  [{}] {} shape={:?} dtype={} offset={}",
            i, e.name, e.shape, e.dtype, e.offset
        );
    }
    if index.len() > 5 {
        println!("  ... and {} more", index.len() - 5);
    }

    let manifest_path = export_dir.join("weights_manifest.json");
    let manifest_text =
        fs::read_to_string(&manifest_path).expect("cannot read weights_manifest.json");
    let manifest: HashMap<String, TensorInfo> =
        serde_json::from_str(&manifest_text).expect("bad manifest json");
    println!("Manifest: {} entries", manifest.len());

    let weight_name_path = export_dir.join("test_weight_name.txt");
    let weight_name: String = if weight_name_path.exists() {
        let name = fs::read_to_string(&weight_name_path)
            .expect("cannot read test_weight_name.txt")
            .trim()
            .to_string();
        println!("Weight name (from test_weight_name.txt): {}", name);
        name
    } else {
        println!("test_weight_name.txt not found, scanning manifest for layer-0 Q proj...");
        let candidates: Vec<&String> = manifest
            .keys()
            .filter(|k| {
                let kl = k.to_lowercase();
                (kl.contains("layers.0.") || kl.contains("layer.0."))
                    && (kl.contains("wq") || kl.contains("q_proj") || kl.contains("query"))
                    && !kl.contains("bias")
            })
            .collect();
        if candidates.is_empty() {
            eprintln!("ERROR: no layer-0 Q projection weight found in manifest keys:");
            for k in manifest.keys() {
                eprintln!("  {}", k);
            }
            std::process::exit(1);
        }
        let name = candidates[0].clone();
        println!("Auto-detected weight: {}", name);
        name
    };

    let info = manifest.get(&weight_name).unwrap_or_else(|| {
        eprintln!(
            "Weight '{}' not found in manifest. Available keys:",
            weight_name
        );
        for k in manifest.keys() {
            eprintln!("  {}", k);
        }
        std::process::exit(1);
    });
    println!(
        "Weight info: shape={:?} dtype={} offset={} size_bytes={}",
        info.shape, info.dtype, info.offset, info.size_bytes
    );

    let rows = info.shape[0];
    let cols = info.shape[1];
    let num_elements = rows * cols;
    println!(
        "Loading weight matrix [{} x {}] ({} elements)...",
        rows, cols, num_elements
    );

    let abs_offset = data_section_offset + info.offset;
    let weight_f32 = read_bf16_tensor(&model_path, abs_offset, num_elements);
    assert_eq!(weight_f32.len(), num_elements);

    let weight_flat = ndarray::Array1::from(weight_f32);
    let weight: Array2<f32> = weight_flat
        .into_shape((rows, cols))
        .expect("reshape weight failed");

    println!(
        "Weight loaded. Sample [0,0..4]: [{:.6}, {:.6}, {:.6}, {:.6}]",
        weight[[0, 0]],
        weight[[0, 1]],
        weight[[0, 2]],
        weight[[0, 3]]
    );

    let input_path = export_dir.join("test_input.npy");
    println!("Loading {}...", input_path.display());
    let input_f32 = read_f32_npy(&input_path);
    println!("Input shape: [{}]", input_f32.len());

    assert_eq!(
        input_f32.len(),
        cols,
        "Input dim {} does not match weight cols {}",
        input_f32.len(),
        cols
    );

    let input_vec = ndarray::Array1::from(input_f32);

    println!("Computing matmul [{} x {}] @ [{}]...", rows, cols, cols);
    let computed_output = weight.dot(&input_vec);
    assert_eq!(computed_output.len(), rows);

    println!(
        "Computed output sample [0..4]: [{:.6}, {:.6}, {:.6}, {:.6}]",
        computed_output[0], computed_output[1], computed_output[2], computed_output[3]
    );

    let output_path = export_dir.join("test_output.npy");
    println!("Loading {}...", output_path.display());
    let ref_output_f32 = read_f32_npy(&output_path);
    println!("Reference output shape: [{}]", ref_output_f32.len());

    assert_eq!(
        ref_output_f32.len(),
        rows,
        "Reference output dim {} does not match expected {}",
        ref_output_f32.len(),
        rows
    );

    let pass = compare_tensors("T1 matmul", computed_output.as_slice().unwrap(), &ref_output_f32, 1e-3);

    if pass {
        println!("T1 Result: PASS");
    } else {
        println!("T1 Result: FAIL");
        std::process::exit(1);
    }
}

// =====================================================================
// T2 mode (single layer verification)
// =====================================================================

// Model config constants (from config.json)
const DIM: usize = 1024;
const N_HEAD: usize = 16;
const N_LOCAL_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const INTERMEDIATE_SIZE: usize = 3072;
const ROPE_BASE: f64 = 1_000_000.0;
const NORM_EPS: f32 = 1e-6;
const SEQ_LEN: usize = 4;

fn run_t2(export_dir: &PathBuf) {
    println!("=== T2: Single transformer layer verification ===");
    println!("Config: dim={} n_head={} n_kv_head={} head_dim={}", DIM, N_HEAD, N_LOCAL_HEADS, HEAD_DIM);
    println!("        intermediate_size={} rope_base={} norm_eps={}", INTERMEDIATE_SIZE, ROPE_BASE, NORM_EPS);
    println!("        seq_len={}", SEQ_LEN);
    println!();

    // --- Load model weights ---
    let model = ModelBin::open(export_dir);

    println!("Loading layer 0 weights...");
    let attn_norm_w = model.load_1d("layers.0.attention_norm.weight");
    let wqkv = model.load_2d("layers.0.attention.wqkv.weight");
    let q_norm_w = model.load_1d("layers.0.attention.q_norm.weight");
    let k_norm_w = model.load_1d("layers.0.attention.k_norm.weight");
    let wo = model.load_2d("layers.0.attention.wo.weight");
    let ffn_norm_w = model.load_1d("layers.0.ffn_norm.weight");
    let w1 = model.load_2d("layers.0.feed_forward.w1.weight");
    let w3 = model.load_2d("layers.0.feed_forward.w3.weight");
    let w2 = model.load_2d("layers.0.feed_forward.w2.weight");

    println!("  wqkv: [{}, {}]", wqkv.nrows(), wqkv.ncols());
    println!("  wo: [{}, {}]", wo.nrows(), wo.ncols());
    println!("  w1: [{}, {}]", w1.nrows(), w1.ncols());
    println!("  w2: [{}, {}]", w2.nrows(), w2.ncols());
    println!("  w3: [{}, {}]", w3.nrows(), w3.ncols());
    println!();

    // --- Load oracle tensors ---
    let t2_dir = export_dir.join("t2");
    let input = read_f32_npy_2d(&t2_dir.join("t2_input.npy"), SEQ_LEN, DIM);
    let ref_post_attn_norm = read_f32_npy(&t2_dir.join("t2_post_attn_norm.npy"));
    let ref_qkv = read_f32_npy(&t2_dir.join("t2_qkv.npy"));
    let ref_post_attn = read_f32_npy(&t2_dir.join("t2_post_attn.npy"));
    let ref_post_ffn = read_f32_npy(&t2_dir.join("t2_post_ffn.npy"));

    println!("Oracle tensors loaded.");
    println!(
        "  input sample: [{:.6}, {:.6}, {:.6}, {:.6}]",
        input[[0, 0]], input[[0, 1]], input[[0, 2]], input[[0, 3]]
    );
    println!();

    let mut all_pass = true;

    // ========== ATTENTION ==========

    // 1. RMSNorm before attention
    println!("Step 1: attention RMSNorm");
    let x_norm = rms_norm(&input, &attn_norm_w, NORM_EPS);
    println!(
        "  computed sample: [{:.6}, {:.6}, {:.6}, {:.6}]",
        x_norm[[0, 0]], x_norm[[0, 1]], x_norm[[0, 2]], x_norm[[0, 3]]
    );
    all_pass &= compare_tensors(
        "post_attn_norm",
        x_norm.as_slice().unwrap(),
        &ref_post_attn_norm,
        1e-3,
    );

    // 2. Fused QKV projection: output = x_norm @ wqkv.T
    println!("Step 2: QKV projection");
    let qkv = linear(&x_norm, &wqkv);
    println!(
        "  computed sample: [{:.6}, {:.6}, {:.6}, {:.6}]",
        qkv[[0, 0]], qkv[[0, 1]], qkv[[0, 2]], qkv[[0, 3]]
    );
    all_pass &= compare_tensors("qkv", qkv.as_slice().unwrap(), &ref_qkv, 1e-2);

    // 3. Split into Q, K, V
    println!("Step 3: Split Q/K/V");
    let q_size = N_HEAD * HEAD_DIM; // 2048
    let kv_size = N_LOCAL_HEADS * HEAD_DIM; // 1024

    // q: [seq_len, 2048], k: [seq_len, 1024], v: [seq_len, 1024]
    let q_flat = qkv.slice(s![.., 0..q_size]).to_owned();
    let k_flat = qkv.slice(s![.., q_size..q_size + kv_size]).to_owned();
    let v_flat = qkv
        .slice(s![.., q_size + kv_size..q_size + 2 * kv_size])
        .to_owned();

    // Reshape to [seq_len, n_heads, head_dim]
    let q_3d = q_flat
        .into_shape((SEQ_LEN, N_HEAD, HEAD_DIM))
        .expect("reshape q");
    let k_3d = k_flat
        .into_shape((SEQ_LEN, N_LOCAL_HEADS, HEAD_DIM))
        .expect("reshape k");
    let v_3d = v_flat
        .into_shape((SEQ_LEN, N_LOCAL_HEADS, HEAD_DIM))
        .expect("reshape v");

    // 4. QK norm (per-head RMSNorm)
    println!("Step 4: QK norm");
    let q_normed = per_head_rms_norm(&q_3d, &q_norm_w, NORM_EPS);
    let k_normed = per_head_rms_norm(&k_3d, &k_norm_w, NORM_EPS);
    println!(
        "  Q normed sample [0,0,0..4]: [{:.6}, {:.6}, {:.6}, {:.6}]",
        q_normed[[0, 0, 0]],
        q_normed[[0, 0, 1]],
        q_normed[[0, 0, 2]],
        q_normed[[0, 0, 3]]
    );

    // 5. RoPE
    println!("Step 5: RoPE");
    let freqs_cis = precompute_freqs_cis(SEQ_LEN, HEAD_DIM, ROPE_BASE);

    // Debug: compare freqs_cis with oracle
    let ref_freqs_path = t2_dir.join("t2_freqs_cis.npy");
    if ref_freqs_path.exists() {
        let ref_freqs = read_f32_npy(&ref_freqs_path);
        let our_freqs: Vec<f32> = freqs_cis.iter().cloned().collect();
        compare_tensors("freqs_cis", &our_freqs, &ref_freqs, 1e-3);
    }

    let q_rope = apply_rotary_emb(&q_normed, &freqs_cis);
    let k_rope = apply_rotary_emb(&k_normed, &freqs_cis);
    println!(
        "  Q post-rope [0,0,0..4]: [{:.6}, {:.6}, {:.6}, {:.6}]",
        q_rope[[0, 0, 0]],
        q_rope[[0, 0, 1]],
        q_rope[[0, 0, 2]],
        q_rope[[0, 0, 3]]
    );

    // Compare Q rope with oracle
    let ref_q_rope_path = t2_dir.join("t2_q_rope.npy");
    if ref_q_rope_path.exists() {
        let ref_q_rope = read_f32_npy(&ref_q_rope_path);
        let our_q_rope: Vec<f32> = q_rope.iter().cloned().collect();
        compare_tensors("q_rope", &our_q_rope, &ref_q_rope, 1e-2);
    }

    // 6. GQA Causal Attention
    println!("Step 6: GQA causal attention");
    let attn_out = gqa_causal_attention(&q_rope, &k_rope, &v_3d, N_HEAD, N_LOCAL_HEADS, HEAD_DIM);
    // attn_out: [seq_len, n_head * head_dim] = [4, 2048]
    println!(
        "  attn_out sample [0,0..4]: [{:.6}, {:.6}, {:.6}, {:.6}]",
        attn_out[[0, 0]], attn_out[[0, 1]], attn_out[[0, 2]], attn_out[[0, 3]]
    );

    // 7. Output projection: wo @ attn_out
    println!("Step 7: Output projection + residual");
    let proj = linear(&attn_out, &wo); // [seq_len, dim]

    // 8. Residual
    let h = &input + &proj;
    println!(
        "  post_attn sample: [{:.6}, {:.6}, {:.6}, {:.6}]",
        h[[0, 0]], h[[0, 1]], h[[0, 2]], h[[0, 3]]
    );
    all_pass &= compare_tensors("post_attn", h.as_slice().unwrap(), &ref_post_attn, 1e-2);

    // ========== FFN ==========

    // 9. RMSNorm before FFN
    println!("Step 9: FFN RMSNorm");
    let h_norm = rms_norm(&h, &ffn_norm_w, NORM_EPS);

    // 10. SwiGLU: w2(silu(w1(x)) * w3(x))
    println!("Step 10: SwiGLU FFN + residual");
    let gate = silu(&linear(&h_norm, &w1));
    let up = linear(&h_norm, &w3);
    let gate_up = &gate * &up;
    let ffn_out = linear(&gate_up, &w2);

    // 11. Residual
    let out = &h + &ffn_out;
    println!(
        "  post_ffn sample: [{:.6}, {:.6}, {:.6}, {:.6}]",
        out[[0, 0]], out[[0, 1]], out[[0, 2]], out[[0, 3]]
    );
    all_pass &= compare_tensors("post_ffn", out.as_slice().unwrap(), &ref_post_ffn, 1e-2);

    // ========== Final result ==========
    println!();
    if all_pass {
        println!("=== T2 Result: ALL PASS ===");
    } else {
        println!("=== T2 Result: SOME CHECKS FAILED ===");
        std::process::exit(1);
    }
}

// =====================================================================
// T3 mode: full 28-layer forward pass verification
// =====================================================================

const N_LAYERS: usize = 28;
const VOCAB_SIZE: usize = 155776;
const TRIM_OFFSET: usize = 151647; // First token ID in trimmed output vocab (im_end)
const TRIMMED_VOCAB: usize = 4107;  // 155753 - 151647 + 1 = IDs 151647..=155753

/// Layer weights for a single transformer layer
struct LayerWeights {
    attn_norm_w: Array1<f32>,
    wqkv: Array2<f32>,
    q_norm_w: Array1<f32>,
    k_norm_w: Array1<f32>,
    wo: Array2<f32>,
    ffn_norm_w: Array1<f32>,
    w1: Array2<f32>,
    w3: Array2<f32>,
    w2: Array2<f32>,
}

/// Run a single transformer layer (reuses T2 logic).
/// x: [seq_len, dim], returns [seq_len, dim]
fn run_layer(
    x: &Array2<f32>,
    weights: &LayerWeights,
    freqs_cis: &Array3<f32>,
) -> Array2<f32> {
    let seq_len = x.nrows();

    // ========== ATTENTION ==========

    // 1. RMSNorm before attention
    let x_norm = rms_norm(x, &weights.attn_norm_w, NORM_EPS);

    // 2. Fused QKV projection
    let qkv = linear(&x_norm, &weights.wqkv);

    // 3. Split Q, K, V
    let q_size = N_HEAD * HEAD_DIM; // 2048
    let kv_size = N_LOCAL_HEADS * HEAD_DIM; // 1024

    let q_flat = qkv.slice(s![.., 0..q_size]).to_owned();
    let k_flat = qkv.slice(s![.., q_size..q_size + kv_size]).to_owned();
    let v_flat = qkv.slice(s![.., q_size + kv_size..q_size + 2 * kv_size]).to_owned();

    // Reshape to [seq_len, n_heads, head_dim]
    let q_3d = q_flat.into_shape((seq_len, N_HEAD, HEAD_DIM)).expect("reshape q");
    let k_3d = k_flat.into_shape((seq_len, N_LOCAL_HEADS, HEAD_DIM)).expect("reshape k");
    let v_3d = v_flat.into_shape((seq_len, N_LOCAL_HEADS, HEAD_DIM)).expect("reshape v");

    // 4. QK norm
    let q_normed = per_head_rms_norm(&q_3d, &weights.q_norm_w, NORM_EPS);
    let k_normed = per_head_rms_norm(&k_3d, &weights.k_norm_w, NORM_EPS);

    // 5. RoPE
    let q_rope = apply_rotary_emb(&q_normed, freqs_cis);
    let k_rope = apply_rotary_emb(&k_normed, freqs_cis);

    // 6. GQA Causal Attention
    let attn_out = gqa_causal_attention(&q_rope, &k_rope, &v_3d, N_HEAD, N_LOCAL_HEADS, HEAD_DIM);

    // 7. Output projection + residual
    let proj = linear(&attn_out, &weights.wo);
    let h = x + &proj;

    // ========== FFN ==========

    // 8. RMSNorm before FFN
    let h_norm = rms_norm(&h, &weights.ffn_norm_w, NORM_EPS);

    // 9. SwiGLU + residual
    let gate = silu(&linear(&h_norm, &weights.w1));
    let up = linear(&h_norm, &weights.w3);
    let gate_up = &gate * &up;
    let ffn_out = linear(&gate_up, &weights.w2);

    &h + &ffn_out
}

fn run_t3(export_dir: &PathBuf) {
    println!("=== T3: Full 28-layer forward pass verification ===");
    println!(
        "Config: dim={} n_head={} n_kv_head={} head_dim={}",
        DIM, N_HEAD, N_LOCAL_HEADS, HEAD_DIM
    );
    println!(
        "        intermediate_size={} rope_base={} norm_eps={}",
        INTERMEDIATE_SIZE, ROPE_BASE, NORM_EPS
    );
    println!("        n_layers={} vocab_size={}", N_LAYERS, VOCAB_SIZE);
    println!();

    // --- Load model ---
    let model = ModelBin::open(export_dir);

    // --- Load token IDs from oracle ---
    let t3_dir = export_dir.join("t3");
    let token_ids = read_i64_npy(&t3_dir.join("t3_token_ids.npy"));
    let seq_len = token_ids.len();
    println!("Token IDs ({} tokens): {:?}", seq_len, token_ids);

    // --- Load oracle reference data ---
    let ref_post_embedding = read_f32_npy(&t3_dir.join("t3_post_embedding.npy"));
    let ref_post_norm = read_f32_npy(&t3_dir.join("t3_post_norm.npy"));
    let ref_logits = read_f32_npy(&t3_dir.join("t3_logits.npy"));
    let ref_top_tokens = read_i64_npy(&t3_dir.join("t3_top_tokens.npy"));

    // Load optional layer checkpoints
    let ref_post_layer_0 = {
        let p = t3_dir.join("t3_post_layer_0.npy");
        if p.exists() { Some(read_f32_npy(&p)) } else { None }
    };
    let ref_post_layer_13 = {
        let p = t3_dir.join("t3_post_layer_13.npy");
        if p.exists() { Some(read_f32_npy(&p)) } else { None }
    };
    let ref_post_layer_27 = {
        let p = t3_dir.join("t3_post_layer_27.npy");
        if p.exists() { Some(read_f32_npy(&p)) } else { None }
    };

    println!("Oracle data loaded.");
    println!("  ref_post_embedding: {} elements", ref_post_embedding.len());
    println!("  ref_post_norm: {} elements", ref_post_norm.len());
    println!("  ref_logits: {} elements", ref_logits.len());
    println!("  ref_top_tokens: {:?}", ref_top_tokens);
    println!();

    let mut all_pass = true;

    // ========== EMBEDDING ==========
    println!("Step 0: Embedding lookup");
    let embeddings = model.load_2d("embeddings.weight"); // [155776, 1024]
    println!(
        "  embeddings shape: [{}, {}]",
        embeddings.nrows(),
        embeddings.ncols()
    );

    // Build x: [seq_len, 1024] by indexing into embeddings
    let mut x = Array2::<f32>::zeros((seq_len, DIM));
    for (i, &tid) in token_ids.iter().enumerate() {
        let tid = tid as usize;
        assert!(
            tid < embeddings.nrows(),
            "token_id {} out of range (vocab_size={})",
            tid,
            embeddings.nrows()
        );
        for j in 0..DIM {
            x[[i, j]] = embeddings[[tid, j]];
        }
    }
    // Free embeddings to save memory
    drop(embeddings);

    println!(
        "  Post embedding sample: [{:.6}, {:.6}, {:.6}, {:.6}]",
        x[[0, 0]], x[[0, 1]], x[[0, 2]], x[[0, 3]]
    );
    all_pass &= compare_tensors(
        "post_embedding",
        x.as_slice().unwrap(),
        &ref_post_embedding,
        1e-5,
    );

    // ========== PRECOMPUTE ROPE ==========
    let freqs_cis = precompute_freqs_cis(seq_len, HEAD_DIM, ROPE_BASE);

    // ========== 28 TRANSFORMER LAYERS ==========
    println!("\nRunning 28 transformer layers...");

    for layer_idx in 0..N_LAYERS {
        print!("  Layer {}...", layer_idx);

        // Load layer weights
        let prefix = format!("layers.{}.", layer_idx);
        let weights = LayerWeights {
            attn_norm_w: model.load_1d(&format!("{}attention_norm.weight", prefix)),
            wqkv: model.load_2d(&format!("{}attention.wqkv.weight", prefix)),
            q_norm_w: model.load_1d(&format!("{}attention.q_norm.weight", prefix)),
            k_norm_w: model.load_1d(&format!("{}attention.k_norm.weight", prefix)),
            wo: model.load_2d(&format!("{}attention.wo.weight", prefix)),
            ffn_norm_w: model.load_1d(&format!("{}ffn_norm.weight", prefix)),
            w1: model.load_2d(&format!("{}feed_forward.w1.weight", prefix)),
            w3: model.load_2d(&format!("{}feed_forward.w3.weight", prefix)),
            w2: model.load_2d(&format!("{}feed_forward.w2.weight", prefix)),
        };

        x = run_layer(&x, &weights, &freqs_cis);

        println!(
            " sample=[{:.4}, {:.4}, {:.4}, {:.4}]",
            x[[0, 0]], x[[0, 1]], x[[0, 2]], x[[0, 3]]
        );

        // Compare against oracle checkpoints
        match layer_idx {
            0 => {
                if let Some(ref ref_data) = ref_post_layer_0 {
                    // Allow tolerance to grow slightly through layers
                    all_pass &= compare_tensors(
                        "post_layer_0",
                        x.as_slice().unwrap(),
                        ref_data,
                        5e-2,
                    );
                }
            }
            13 => {
                if let Some(ref ref_data) = ref_post_layer_13 {
                    all_pass &= compare_tensors(
                        "post_layer_13",
                        x.as_slice().unwrap(),
                        ref_data,
                        5e-1,
                    );
                }
            }
            27 => {
                if let Some(ref ref_data) = ref_post_layer_27 {
                    all_pass &= compare_tensors(
                        "post_layer_27",
                        x.as_slice().unwrap(),
                        ref_data,
                        5.0,
                    );
                }
            }
            _ => {}
        }
    }

    // ========== FINAL NORM ==========
    println!("\nStep: Final RMSNorm");
    let norm_w = model.load_1d("norm.weight");
    let x_normed = rms_norm(&x, &norm_w, NORM_EPS);
    println!(
        "  Post norm sample: [{:.6}, {:.6}, {:.6}, {:.6}]",
        x_normed[[0, 0]], x_normed[[0, 1]], x_normed[[0, 2]], x_normed[[0, 3]]
    );
    all_pass &= compare_tensors(
        "post_norm",
        x_normed.as_slice().unwrap(),
        &ref_post_norm,
        5.0,
    );

    // ========== OUTPUT PROJECTION ==========
    println!("\nStep: Output projection (logits for last position)");
    let output_w = model.load_2d("output.weight"); // [155776, 1024]
    println!(
        "  output.weight shape: [{}, {}]",
        output_w.nrows(),
        output_w.ncols()
    );

    // Extract last position: x_last = x_normed[seq_len-1, :] -> [1024]
    let x_last = x_normed.row(seq_len - 1).to_owned();

    // logits = output_w @ x_last -> [155776]
    let logits = output_w.dot(&x_last);
    println!(
        "  Logits sample [0..4]: [{:.4}, {:.4}, {:.4}, {:.4}]",
        logits[0], logits[1], logits[2], logits[3]
    );

    // Compare logits
    // Use a looser tolerance for the full logits since errors accumulate across 28 layers
    // The key gate is top-1 token matching
    compare_tensors("logits", logits.as_slice().unwrap(), &ref_logits, 50.0);

    // ========== TOP-K TOKENS ==========
    println!("\nStep: Top-10 token comparison");

    // Find top-10 tokens by logit value
    let mut indexed_logits: Vec<(usize, f32)> =
        logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
    indexed_logits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    let top_k = 10;
    let our_top: Vec<i64> = indexed_logits.iter().take(top_k).map(|(i, _)| *i as i64).collect();

    println!("  Rust top-{top_k}:");
    for (rank, &(idx, val)) in indexed_logits.iter().take(top_k).enumerate() {
        println!("    #{}: token_id={} logit={:.4}", rank + 1, idx, val);
    }

    println!("  Oracle top-{top_k}:");
    for (rank, &tid) in ref_top_tokens.iter().take(top_k).enumerate() {
        let ref_logit = ref_logits[tid as usize];
        println!("    #{}: token_id={} logit={:.4}", rank + 1, tid, ref_logit);
    }

    // Gate: top-1 must match
    let top1_match = our_top[0] == ref_top_tokens[0];
    println!(
        "\n  Top-1 match: Rust={} Oracle={} {}",
        our_top[0],
        ref_top_tokens[0],
        if top1_match { "PASS" } else { "FAIL" }
    );

    // Count how many of oracle's top-10 appear in our top-10
    let mut overlap = 0;
    for &ref_tid in ref_top_tokens.iter().take(top_k) {
        if our_top.contains(&ref_tid) {
            overlap += 1;
        }
    }
    println!(
        "  Top-10 overlap: {}/{} {}",
        overlap,
        top_k,
        if overlap >= 7 { "GOOD" } else { "WEAK" }
    );

    all_pass &= top1_match;

    // ========== FINAL RESULT ==========
    println!();
    if all_pass {
        println!("=== T3 Result: ALL PASS ===");
    } else {
        println!("=== T3 Result: SOME CHECKS FAILED ===");
        std::process::exit(1);
    }
}

// =====================================================================
// T4 mode: Metal GPU-accelerated forward pass verification
// =====================================================================

/// Metal shader source (embedded at compile time)
const METAL_SHADER_SOURCE: &str = include_str!("../shaders/kernels.metal");

/// GPU context holding Metal device, queue, and compiled pipelines
struct GpuContext {
    device: metal::Device,
    queue: metal::CommandQueue,
    matvec_pipeline: metal::ComputePipelineState,
    rms_norm_pipeline: metal::ComputePipelineState,
    silu_mul_pipeline: metal::ComputePipelineState,
    rope_pipeline: metal::ComputePipelineState,
    per_head_rms_norm_pipeline: metal::ComputePipelineState,
    attention_pipeline: metal::ComputePipelineState,
    add_pipeline: metal::ComputePipelineState,
    scatter_kv_pipeline: metal::ComputePipelineState,
    bandwidth_test_pipeline: metal::ComputePipelineState,
    matvec_v2_pipeline: metal::ComputePipelineState,
    matvec_no_smem_pipeline: metal::ComputePipelineState,
    gemm_pipeline: metal::ComputePipelineState,
    prefill_attention_pipeline: metal::ComputePipelineState,
    slice_qkv_pipeline: metal::ComputePipelineState,
    bulk_scatter_kv_pipeline: metal::ComputePipelineState,
    snake_pipeline: metal::ComputePipelineState,
    f32_gemm_pipeline: metal::ComputePipelineState,
    // f16 DAC kernels
    f16_gemm_pipeline: metal::ComputePipelineState,
    f16_snake_pipeline: metal::ComputePipelineState,
    f16_bias_add_pipeline: metal::ComputePipelineState,
    f16_residual_add_pipeline: metal::ComputePipelineState,
    f16_tanh_pipeline: metal::ComputePipelineState,
    f16_gemm_nn_pipeline: metal::ComputePipelineState,
    f16_ct_col2im_pipeline: metal::ComputePipelineState,
    f16_causal_pad_pipeline: metal::ComputePipelineState,
    // Batched matvec (B=2): reads weights once, multiplies by 2 input vectors
    matvec_batch2_pipeline: metal::ComputePipelineState,
    // Batched matvec (B=3): reads weights once, multiplies by 3 input vectors
    matvec_batch3_pipeline: metal::ComputePipelineState,
    // Batched matvec (B=4): reads weights once, multiplies by 4 input vectors
    matvec_batch4_pipeline: metal::ComputePipelineState,
    // Second command queue for concurrent DAC
    dac_queue: metal::CommandQueue,
}

impl GpuContext {
    fn new() -> Self {
        let device = metal::Device::system_default().expect("No Metal device found");
        println!("  Metal device: {}", device.name());
        let queue = device.new_command_queue();

        // Compile shaders
        let opts = metal::CompileOptions::new();
        let library = device
            .new_library_with_source(METAL_SHADER_SOURCE, &opts)
            .expect("Failed to compile Metal shaders");

        let make_pipeline = |name: &str| -> metal::ComputePipelineState {
            let func = library
                .get_function(name, None)
                .unwrap_or_else(|e| panic!("Shader function '{}' not found: {}", name, e));
            let pipeline = device
                .new_compute_pipeline_state_with_function(&func)
                .unwrap_or_else(|e| panic!("Pipeline for '{}' failed: {}", name, e));
            println!(
                "    {} pipeline: max_threads_per_tg={}, thread_exec_width={}",
                name,
                pipeline.max_total_threads_per_threadgroup(),
                pipeline.thread_execution_width()
            );
            pipeline
        };

        let matvec_pipeline = make_pipeline("bf16_matvec_no_smem");
        let rms_norm_pipeline = make_pipeline("rms_norm");
        let silu_mul_pipeline = make_pipeline("silu_mul");
        let rope_pipeline = make_pipeline("rope");
        let per_head_rms_norm_pipeline = make_pipeline("per_head_rms_norm");
        let attention_pipeline = make_pipeline("scaled_dot_product_attention");
        let add_pipeline = make_pipeline("element_wise_add");
        let scatter_kv_pipeline = make_pipeline("scatter_kv");
        let bandwidth_test_pipeline = make_pipeline("bandwidth_test");
        let matvec_v2_pipeline = make_pipeline("bf16_matvec_v2");
        let matvec_no_smem_pipeline = make_pipeline("bf16_matvec_no_smem");
        let gemm_pipeline = make_pipeline("bf16_gemm");
        let prefill_attention_pipeline = make_pipeline("prefill_causal_attention");
        let slice_qkv_pipeline = make_pipeline("slice_qkv");
        let bulk_scatter_kv_pipeline = make_pipeline("bulk_scatter_kv");
        let snake_pipeline = make_pipeline("snake_activation_kernel");
        let f32_gemm_pipeline = make_pipeline("f32_gemm");
        let f16_gemm_pipeline = make_pipeline("f16_gemm");
        let f16_snake_pipeline = make_pipeline("f16_snake_activation");
        let f16_bias_add_pipeline = make_pipeline("f16_bias_add");
        let f16_residual_add_pipeline = make_pipeline("f16_residual_add");
        let f16_tanh_pipeline = make_pipeline("f16_tanh");
        let f16_gemm_nn_pipeline = make_pipeline("f16_gemm_nn");
        let f16_ct_col2im_pipeline = make_pipeline("f16_conv_transpose1d_col2im");
        let f16_causal_pad_pipeline = make_pipeline("f16_causal_pad");
        let matvec_batch2_pipeline = make_pipeline("bf16_matvec_batch2");
        let matvec_batch3_pipeline = make_pipeline("bf16_matvec_batch3");
        let matvec_batch4_pipeline = make_pipeline("bf16_matvec_batch4");
        let dac_queue = device.new_command_queue();

        GpuContext {
            device,
            queue,
            matvec_pipeline,
            rms_norm_pipeline,
            silu_mul_pipeline,
            rope_pipeline,
            per_head_rms_norm_pipeline,
            attention_pipeline,
            add_pipeline,
            scatter_kv_pipeline,
            bandwidth_test_pipeline,
            matvec_v2_pipeline,
            matvec_no_smem_pipeline,
            gemm_pipeline,
            prefill_attention_pipeline,
            slice_qkv_pipeline,
            bulk_scatter_kv_pipeline,
            snake_pipeline,
            f32_gemm_pipeline,
            f16_gemm_pipeline,
            f16_snake_pipeline,
            f16_bias_add_pipeline,
            f16_residual_add_pipeline,
            f16_tanh_pipeline,
            f16_gemm_nn_pipeline,
            f16_ct_col2im_pipeline,
            f16_causal_pad_pipeline,
            matvec_batch2_pipeline,
            matvec_batch3_pipeline,
            matvec_batch4_pipeline,
            dac_queue,
        }
    }

    /// Upload raw bytes to a GPU buffer (shared storage mode).
    fn upload_bytes(&self, data: &[u8]) -> metal::Buffer {
        self.device.new_buffer_with_data(
            data.as_ptr() as *const std::ffi::c_void,
            data.len() as u64,
            metal::MTLResourceOptions::StorageModeShared,
        )
    }

    /// Upload f32 slice to a GPU buffer.
    fn upload_f32(&self, data: &[f32]) -> metal::Buffer {
        let byte_len = (data.len() * std::mem::size_of::<f32>()) as u64;
        self.device.new_buffer_with_data(
            data.as_ptr() as *const std::ffi::c_void,
            byte_len,
            metal::MTLResourceOptions::StorageModeShared,
        )
    }

    /// Allocate an output buffer of given size in bytes.
    fn alloc_buffer(&self, size_bytes: u64) -> metal::Buffer {
        self.device.new_buffer(
            size_bytes,
            metal::MTLResourceOptions::StorageModeShared,
        )
    }

    /// Read f32 data back from a GPU buffer.
    fn read_f32(&self, buffer: &metal::Buffer, count: usize) -> Vec<f32> {
        let ptr = buffer.contents() as *const f32;
        let slice = unsafe { std::slice::from_raw_parts(ptr, count) };
        slice.to_vec()
    }

    /// Upload f16 slice to a GPU buffer.
    fn upload_f16(&self, data: &[f16]) -> metal::Buffer {
        let byte_len = (data.len() * 2) as u64;
        self.device.new_buffer_with_data(
            data.as_ptr() as *const std::ffi::c_void,
            byte_len,
            metal::MTLResourceOptions::StorageModeShared,
        )
    }

    /// Read f16 GPU buffer back as f32 Vec.
    fn read_f16_as_f32(&self, buffer: &metal::Buffer, count: usize) -> Vec<f32> {
        let ptr = buffer.contents() as *const u16;
        let raw = unsafe { std::slice::from_raw_parts(ptr, count) };
        let f16_slice: &[f16] = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f16, count) };
        let mut out = vec![0.0f32; count];
        f16_slice.convert_to_f32_slice(&mut out);
        out
    }

    /// Run bf16 matvec on GPU: W[M,K] @ x[K] -> y[M]
    /// w_buf contains raw bf16 (half) data, x_buf contains f32 data.
    fn gpu_matvec(
        &self,
        w_buf: &metal::Buffer,
        x_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        m: u32,
        k: u32,
    ) {
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.matvec_pipeline);
        enc.set_buffer(0, Some(w_buf), 0);
        enc.set_buffer(1, Some(x_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &m as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &k as *const u32 as *const std::ffi::c_void,
        );

        // Optimized dispatch: 1 SIMD group (32 threads) per output row,
        // 256 threads per threadgroup = 8 rows per threadgroup
        let threads_per_group: u64 = 256;
        let rows_per_group = threads_per_group / 32;
        let num_groups = (m as u64 + rows_per_group - 1) / rows_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }

    /// Run RMSNorm on GPU: y = x * rsqrt(mean(x*x) + eps) * weight
    /// x: [num_rows, N], weight: [N], y: [num_rows, N]
    fn gpu_rms_norm(
        &self,
        x_buf: &metal::Buffer,
        w_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        num_rows: u32,
        n: u32,
        eps: f32,
    ) {
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.rms_norm_pipeline);
        enc.set_buffer(0, Some(x_buf), 0);
        enc.set_buffer(1, Some(w_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &n as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            4,
            std::mem::size_of::<f32>() as u64,
            &eps as *const f32 as *const std::ffi::c_void,
        );

        // One threadgroup per row, 256 threads per group
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_rows as u64, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }

    /// Run SiLU * mul on GPU: y = silu(a) * b
    fn gpu_silu_mul(
        &self,
        a_buf: &metal::Buffer,
        b_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        n: u32,
    ) {
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.silu_mul_pipeline);
        enc.set_buffer(0, Some(a_buf), 0);
        enc.set_buffer(1, Some(b_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &n as *const u32 as *const std::ffi::c_void,
        );

        let threads_per_group = std::cmp::min(n as u64, 256);
        let num_groups = (n as u64 + threads_per_group - 1) / threads_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }

    /// Run RoPE on GPU.
    /// x: [seq_len, n_heads, head_dim], freqs_cis: [seq_len, half_dim, 2]
    fn gpu_rope(
        &self,
        x_buf: &metal::Buffer,
        freqs_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        seq_len: u32,
        n_heads: u32,
        head_dim: u32,
    ) {
        let half_dim = head_dim / 2;
        let total = seq_len * n_heads * half_dim;

        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.rope_pipeline);
        enc.set_buffer(0, Some(x_buf), 0);
        enc.set_buffer(1, Some(freqs_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &seq_len as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &n_heads as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            5,
            std::mem::size_of::<u32>() as u64,
            &head_dim as *const u32 as *const std::ffi::c_void,
        );

        let threads_per_group = std::cmp::min(total as u64, 256);
        let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }

    /// Run a full bf16 matvec and return result as Vec<f32>.
    /// Convenience function: uploads x, dispatches, reads back y.
    /// w_gpu must already be on GPU.
    fn matvec_f32(
        &self,
        w_gpu: &metal::Buffer,
        x: &[f32],
        m: usize,
        k: usize,
    ) -> Vec<f32> {
        let x_buf = self.upload_f32(x);
        let y_buf = self.alloc_buffer((m * 4) as u64);
        self.gpu_matvec(&w_gpu, &x_buf, &y_buf, m as u32, k as u32);
        self.read_f32(&y_buf, m)
    }

    // =================================================================
    // DAC GPU helpers
    // =================================================================

    /// Run snake activation on GPU: y[i] = x[i] + (1/alpha[c]) * sin(alpha[c] * x[i])^2
    /// x: [channels, length] (batch=1), alpha: [channels]
    fn gpu_snake_activation(
        &self,
        x_buf: &metal::Buffer,
        alpha_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        channels: u32,
        length: u32,
    ) {
        let total = channels * length;
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.snake_pipeline);
        enc.set_buffer(0, Some(x_buf), 0);
        enc.set_buffer(1, Some(alpha_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(3, 4, &channels as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(4, 4, &length as *const u32 as *const std::ffi::c_void);

        let threads_per_group: u64 = 256;
        let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }

    /// Run f32 GEMM on GPU: C[M, N] = A[M, K] x B^T[N, K]
    /// Both A and B are f32. Used for DAC decoder convolutions.
    fn gpu_f32_gemm(
        &self,
        a_buf: &metal::Buffer,
        b_buf: &metal::Buffer,
        c_buf: &metal::Buffer,
        m: u32,
        k: u32,
        n: u32,
    ) {
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f32_gemm_pipeline);
        enc.set_buffer(0, Some(a_buf), 0);
        enc.set_buffer(1, Some(b_buf), 0);
        enc.set_buffer(2, Some(c_buf), 0);
        enc.set_bytes(3, 4, &m as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(4, 4, &k as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(5, 4, &n as *const u32 as *const std::ffi::c_void);

        // Dispatch: ceil(N/64) x ceil(M/64) threadgroups, 128 threads per group
        let tg_x = (n as u64 + 63) / 64;
        let tg_y = (m as u64 + 63) / 64;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(tg_x, tg_y, 1),
            metal::MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }

    // =================================================================
    // Fused GPU command buffer encoding helpers
    // =================================================================
    // These encode operations into an existing command buffer without
    // committing, allowing multiple GPU ops per sync point.

    /// Encode a bf16 matvec into an existing command buffer.
    /// W[M,K] (bf16) @ x[K] (f32) -> y[M] (f32)
    fn encode_matvec(
        &self,
        cmd: &metal::CommandBufferRef,
        w_buf: &metal::Buffer,
        x_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        m: u32,
        k: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.matvec_pipeline);
        enc.set_buffer(0, Some(w_buf), 0);
        enc.set_buffer(1, Some(x_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &m as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &k as *const u32 as *const std::ffi::c_void,
        );
        // Optimized dispatch: 1 SIMD group (32 threads) per output row,
        // 256 threads per threadgroup = 8 rows per threadgroup
        let threads_per_group: u64 = 256;
        let rows_per_group = threads_per_group / 32;
        let num_groups = (m as u64 + rows_per_group - 1) / rows_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode batched bf16 matvec (B=2) into an existing command buffer.
    /// W[M,K] (bf16) @ [x0[K], x1[K]] (f32) -> [y0[M], y1[M]] (f32)
    /// x_buf layout: [x0, x1] contiguous (2*K floats)
    /// y_buf layout: [y0, y1] contiguous (2*M floats)
    /// Reads weights once for both outputs — 2x effective throughput.
    fn encode_matvec_batch2(
        &self,
        cmd: &metal::CommandBufferRef,
        w_buf: &metal::Buffer,
        x_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        m: u32,
        k: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.matvec_batch2_pipeline);
        enc.set_buffer(0, Some(w_buf), 0);
        enc.set_buffer(1, Some(x_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &m as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &k as *const u32 as *const std::ffi::c_void,
        );
        // Same dispatch as single matvec: 1 SIMD group (32 threads) per output row
        let threads_per_group: u64 = 256;
        let rows_per_group = threads_per_group / 32;
        let num_groups = (m as u64 + rows_per_group - 1) / rows_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode batched bf16 matvec for B=3 into an existing command buffer.
    /// x_buf layout: [x0, x1, x2] contiguous (3*K floats)
    /// y_buf layout: [y0, y1, y2] contiguous (3*M floats)
    /// Reads weights once for all three outputs — 3x effective throughput.
    fn encode_matvec_batch3(
        &self,
        cmd: &metal::CommandBufferRef,
        w_buf: &metal::Buffer,
        x_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        m: u32,
        k: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.matvec_batch3_pipeline);
        enc.set_buffer(0, Some(w_buf), 0);
        enc.set_buffer(1, Some(x_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &m as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &k as *const u32 as *const std::ffi::c_void,
        );
        // Same dispatch as single matvec: 1 SIMD group (32 threads) per output row
        let threads_per_group: u64 = 256;
        let rows_per_group = threads_per_group / 32;
        let num_groups = (m as u64 + rows_per_group - 1) / rows_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode batched bf16 matvec for B=4 into an existing command buffer.
    /// x_buf layout: [x0, x1, x2, x3] contiguous (4*K floats)
    /// y_buf layout: [y0, y1, y2, y3] contiguous (4*M floats)
    /// Reads weights once for all four outputs — 4x effective throughput.
    fn encode_matvec_batch4(
        &self,
        cmd: &metal::CommandBufferRef,
        w_buf: &metal::Buffer,
        x_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        m: u32,
        k: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.matvec_batch4_pipeline);
        enc.set_buffer(0, Some(w_buf), 0);
        enc.set_buffer(1, Some(x_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &m as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &k as *const u32 as *const std::ffi::c_void,
        );
        // Same dispatch as single matvec: 1 SIMD group (32 threads) per output row
        let threads_per_group: u64 = 256;
        let rows_per_group = threads_per_group / 32;
        let num_groups = (m as u64 + rows_per_group - 1) / rows_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode bf16_matvec_v2 (ushort8 loads) into an existing command buffer.
    fn encode_matvec_v2(
        &self,
        cmd: &metal::CommandBufferRef,
        w_buf: &metal::Buffer,
        x_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        m: u32,
        k: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.matvec_v2_pipeline);
        enc.set_buffer(0, Some(w_buf), 0);
        enc.set_buffer(1, Some(x_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &m as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &k as *const u32 as *const std::ffi::c_void);
        let threads_per_group: u64 = 256;
        let rows_per_group = threads_per_group / 32;
        let num_groups = (m as u64 + rows_per_group - 1) / rows_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode bf16_matvec_no_smem (no shared memory) into an existing command buffer.
    fn encode_matvec_no_smem(
        &self,
        cmd: &metal::CommandBufferRef,
        w_buf: &metal::Buffer,
        x_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        m: u32,
        k: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.matvec_no_smem_pipeline);
        enc.set_buffer(0, Some(w_buf), 0);
        enc.set_buffer(1, Some(x_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(3, std::mem::size_of::<u32>() as u64, &m as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &k as *const u32 as *const std::ffi::c_void);
        let threads_per_group: u64 = 256;
        let rows_per_group = threads_per_group / 32;
        let num_groups = (m as u64 + rows_per_group - 1) / rows_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode RMSNorm into an existing command buffer.
    fn encode_rms_norm(
        &self,
        cmd: &metal::CommandBufferRef,
        x_buf: &metal::Buffer,
        w_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        num_rows: u32,
        n: u32,
        eps: f32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.rms_norm_pipeline);
        enc.set_buffer(0, Some(x_buf), 0);
        enc.set_buffer(1, Some(w_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &n as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            4,
            std::mem::size_of::<f32>() as u64,
            &eps as *const f32 as *const std::ffi::c_void,
        );
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_rows as u64, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode SiLU*mul into an existing command buffer.
    fn encode_silu_mul(
        &self,
        cmd: &metal::CommandBufferRef,
        a_buf: &metal::Buffer,
        b_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        n: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.silu_mul_pipeline);
        enc.set_buffer(0, Some(a_buf), 0);
        enc.set_buffer(1, Some(b_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &n as *const u32 as *const std::ffi::c_void,
        );
        let threads_per_group = std::cmp::min(n as u64, 256);
        let num_groups = (n as u64 + threads_per_group - 1) / threads_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode element-wise add into an existing command buffer.
    /// c[i] = a[i] + b[i] for i in 0..n
    fn encode_add(
        &self,
        cmd: &metal::CommandBufferRef,
        a_buf: &metal::Buffer,
        b_buf: &metal::Buffer,
        c_buf: &metal::Buffer,
        n: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.add_pipeline);
        enc.set_buffer(0, Some(a_buf), 0);
        enc.set_buffer(1, Some(b_buf), 0);
        enc.set_buffer(2, Some(c_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &n as *const u32 as *const std::ffi::c_void,
        );
        let threads_per_group = std::cmp::min(n as u64, 256);
        let num_groups = (n as u64 + threads_per_group - 1) / threads_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode scatter_kv: Copy K/V vectors into KV cache at given position.
    /// src_k: [n_heads * head_dim], src_v: [n_heads * head_dim] (may use buffer offset)
    /// dst_k/dst_v: [n_heads * max_seq * head_dim] (KV cache)
    #[allow(clippy::too_many_arguments)]
    fn encode_scatter_kv(
        &self,
        cmd: &metal::CommandBufferRef,
        src_k_buf: &metal::Buffer,
        src_k_offset: u64,
        src_v_buf: &metal::Buffer,
        src_v_offset: u64,
        dst_k_buf: &metal::Buffer,
        dst_v_buf: &metal::Buffer,
        n_heads: u32,
        head_dim: u32,
        max_seq: u32,
        pos: u32,
    ) {
        let total = n_heads * head_dim;
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.scatter_kv_pipeline);
        enc.set_buffer(0, Some(src_k_buf), src_k_offset);
        enc.set_buffer(1, Some(src_v_buf), src_v_offset);
        enc.set_buffer(2, Some(dst_k_buf), 0);
        enc.set_buffer(3, Some(dst_v_buf), 0);
        enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &n_heads as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &head_dim as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(6, std::mem::size_of::<u32>() as u64, &max_seq as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(7, std::mem::size_of::<u32>() as u64, &pos as *const u32 as *const std::ffi::c_void);
        let threads_per_group = std::cmp::min(total as u64, 256);
        let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode RoPE into an existing command buffer.
    fn encode_rope(
        &self,
        cmd: &metal::CommandBufferRef,
        x_buf: &metal::Buffer,
        freqs_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        seq_len: u32,
        n_heads: u32,
        head_dim: u32,
    ) {
        let half_dim = head_dim / 2;
        let total = seq_len * n_heads * half_dim;
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.rope_pipeline);
        enc.set_buffer(0, Some(x_buf), 0);
        enc.set_buffer(1, Some(freqs_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &seq_len as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &n_heads as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            5,
            std::mem::size_of::<u32>() as u64,
            &head_dim as *const u32 as *const std::ffi::c_void,
        );
        let threads_per_group = std::cmp::min(total as u64, 256);
        let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode per-head RMSNorm into an existing command buffer.
    /// x: [n_heads * head_dim], weight: [head_dim] (shared across heads), y: [n_heads * head_dim]
    fn encode_per_head_rms_norm(
        &self,
        cmd: &metal::CommandBufferRef,
        x_buf: &metal::Buffer,
        w_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        n_heads: u32,
        head_dim: u32,
        eps: f32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.per_head_rms_norm_pipeline);
        enc.set_buffer(0, Some(x_buf), 0);
        enc.set_buffer(1, Some(w_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &head_dim as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            4,
            std::mem::size_of::<f32>() as u64,
            &eps as *const f32 as *const std::ffi::c_void,
        );
        // One threadgroup per head, 256 threads per group
        enc.dispatch_thread_groups(
            metal::MTLSize::new(n_heads as u64, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode scaled dot-product attention into an existing command buffer.
    /// Computes GQA attention: for each query head, dot with K, softmax, weighted sum of V.
    /// q_buf: [n_heads * head_dim], k_cache_buf: [n_kv_heads * max_seq_len * head_dim],
    /// v_cache_buf: same layout, out_buf: [n_heads * head_dim]
    #[allow(clippy::too_many_arguments)]
    fn encode_attention(
        &self,
        cmd: &metal::CommandBufferRef,
        q_buf: &metal::Buffer,
        k_cache_buf: &metal::Buffer,
        v_cache_buf: &metal::Buffer,
        out_buf: &metal::Buffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        seq_len: u32,
        max_seq_len: u32,
        scale: f32,
        gqa_ratio: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.attention_pipeline);
        enc.set_buffer(0, Some(q_buf), 0);
        enc.set_buffer(1, Some(k_cache_buf), 0);
        enc.set_buffer(2, Some(v_cache_buf), 0);
        enc.set_buffer(3, Some(out_buf), 0);
        enc.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &n_heads as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            5,
            std::mem::size_of::<u32>() as u64,
            &n_kv_heads as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            6,
            std::mem::size_of::<u32>() as u64,
            &head_dim as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            7,
            std::mem::size_of::<u32>() as u64,
            &seq_len as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            8,
            std::mem::size_of::<u32>() as u64,
            &max_seq_len as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            9,
            std::mem::size_of::<f32>() as u64,
            &scale as *const f32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            10,
            std::mem::size_of::<u32>() as u64,
            &gqa_ratio as *const u32 as *const std::ffi::c_void,
        );
        // One threadgroup per query head, 256 threads per group
        enc.dispatch_thread_groups(
            metal::MTLSize::new(n_heads as u64, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode bf16_gemm into an existing command buffer.
    /// C[M, N] = A[M, K] × B^T[N, K]
    /// A: f32 activations, B: bf16 weights (ushort), C: f32 output.
    fn encode_gemm(
        &self,
        cmd: &metal::CommandBufferRef,
        a_buf: &metal::Buffer,
        b_buf: &metal::Buffer,
        c_buf: &metal::Buffer,
        m: u32,
        k: u32,
        n: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.gemm_pipeline);
        enc.set_buffer(0, Some(a_buf), 0);
        enc.set_buffer(1, Some(b_buf), 0);
        enc.set_buffer(2, Some(c_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &m as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &k as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            5,
            std::mem::size_of::<u32>() as u64,
            &n as *const u32 as *const std::ffi::c_void,
        );
        // 16×16 tiles: ceil(N/16) × ceil(M/16) threadgroups, 16×16 threads each
        let tile_m: u64 = 16;
        let tile_n: u64 = 16;
        let num_groups_x = (n as u64 + tile_n - 1) / tile_n;
        let num_groups_y = (m as u64 + tile_m - 1) / tile_m;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups_x, num_groups_y, 1),
            metal::MTLSize::new(tile_n, tile_m, 1),
        );
        enc.end_encoding();
    }

    /// Encode prefill_causal_attention into an existing command buffer.
    /// Q:  f32 [q_len, n_heads * head_dim]
    /// K_cache, V_cache: f32 [n_kv_heads, max_seq, head_dim]
    /// out: f32 [q_len, n_heads * head_dim]
    /// q_offset: 0 for full causal, prefix_len for text-with-offset.
    fn encode_prefill_attention(
        &self,
        cmd: &metal::CommandBufferRef,
        q_buf: &metal::Buffer,
        k_cache: &metal::Buffer,
        v_cache: &metal::Buffer,
        out_buf: &metal::Buffer,
        q_len: u32,
        kv_len: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq: u32,
        scale: f32,
        q_offset: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.prefill_attention_pipeline);
        enc.set_buffer(0, Some(q_buf), 0);
        enc.set_buffer(1, Some(k_cache), 0);
        enc.set_buffer(2, Some(v_cache), 0);
        enc.set_buffer(3, Some(out_buf), 0);
        enc.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &q_len as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            5,
            std::mem::size_of::<u32>() as u64,
            &kv_len as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            6,
            std::mem::size_of::<u32>() as u64,
            &n_heads as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            7,
            std::mem::size_of::<u32>() as u64,
            &n_kv_heads as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            8,
            std::mem::size_of::<u32>() as u64,
            &head_dim as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            9,
            std::mem::size_of::<u32>() as u64,
            &max_seq as *const u32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            10,
            std::mem::size_of::<f32>() as u64,
            &scale as *const f32 as *const std::ffi::c_void,
        );
        enc.set_bytes(
            11,
            std::mem::size_of::<u32>() as u64,
            &q_offset as *const u32 as *const std::ffi::c_void,
        );
        // One threadgroup per (query_position, query_head) pair
        let num_groups = q_len as u64 * n_heads as u64;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode slice_qkv: de-interleave [seq_len, q_size+2*kv_size] into separate Q, K, V buffers.
    fn encode_slice_qkv(
        &self,
        cmd: &metal::CommandBufferRef,
        qkv_buf: &metal::Buffer,
        q_out: &metal::Buffer,
        k_out: &metal::Buffer,
        v_out: &metal::Buffer,
        seq_len: u32,
        q_size: u32,
        kv_size: u32,
    ) {
        let total = seq_len * (q_size + 2 * kv_size);
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.slice_qkv_pipeline);
        enc.set_buffer(0, Some(qkv_buf), 0);
        enc.set_buffer(1, Some(q_out), 0);
        enc.set_buffer(2, Some(k_out), 0);
        enc.set_buffer(3, Some(v_out), 0);
        enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &seq_len as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &q_size as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(6, std::mem::size_of::<u32>() as u64, &kv_size as *const u32 as *const std::ffi::c_void);
        let threads_per_group = std::cmp::min(total as u64, 256);
        let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode bulk_scatter_kv: scatter prefill K/V from token-major into head-major KV cache.
    fn encode_bulk_scatter_kv(
        &self,
        cmd: &metal::CommandBufferRef,
        k_src: &metal::Buffer,
        v_src: &metal::Buffer,
        k_cache: &metal::Buffer,
        v_cache: &metal::Buffer,
        seq_len: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq: u32,
        start_pos: u32,
    ) {
        let total = seq_len * n_kv_heads * head_dim;
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.bulk_scatter_kv_pipeline);
        enc.set_buffer(0, Some(k_src), 0);
        enc.set_buffer(1, Some(v_src), 0);
        enc.set_buffer(2, Some(k_cache), 0);
        enc.set_buffer(3, Some(v_cache), 0);
        enc.set_bytes(4, std::mem::size_of::<u32>() as u64, &seq_len as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(5, std::mem::size_of::<u32>() as u64, &n_kv_heads as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(6, std::mem::size_of::<u32>() as u64, &head_dim as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(7, std::mem::size_of::<u32>() as u64, &max_seq as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(8, std::mem::size_of::<u32>() as u64, &start_pos as *const u32 as *const std::ffi::c_void);
        let threads_per_group = std::cmp::min(total as u64, 256);
        let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
    }

    // =================================================================
    // f16 DAC encode helpers (encode into existing command buffer)
    // =================================================================

    /// Encode f16 GEMM: C[M,N] = A[M,K] x B^T[N,K], all half.
    fn encode_f16_gemm(
        &self,
        cmd: &metal::CommandBufferRef,
        a_buf: &metal::Buffer,
        b_buf: &metal::Buffer,
        c_buf: &metal::Buffer,
        m: u32,
        k: u32,
        n: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f16_gemm_pipeline);
        enc.set_buffer(0, Some(a_buf), 0);
        enc.set_buffer(1, Some(b_buf), 0);
        enc.set_buffer(2, Some(c_buf), 0);
        enc.set_bytes(3, 4, &m as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(4, 4, &k as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(5, 4, &n as *const u32 as *const std::ffi::c_void);
        let tg_x = (n as u64 + 63) / 64;
        let tg_y = (m as u64 + 63) / 64;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(tg_x, tg_y, 1),
            metal::MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode f16 snake activation: y = x + sin²(αx)/(α + ε)
    fn encode_f16_snake(
        &self,
        cmd: &metal::CommandBufferRef,
        x_buf: &metal::Buffer,
        alpha_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        channels: u32,
        length: u32,
    ) {
        let total = channels as u64 * length as u64;
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f16_snake_pipeline);
        enc.set_buffer(0, Some(x_buf), 0);
        enc.set_buffer(1, Some(alpha_buf), 0);
        enc.set_buffer(2, Some(y_buf), 0);
        enc.set_bytes(3, 4, &channels as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(4, 4, &length as *const u32 as *const std::ffi::c_void);
        let tpg: u64 = 256;
        enc.dispatch_thread_groups(
            metal::MTLSize::new((total + tpg - 1) / tpg, 1, 1),
            metal::MTLSize::new(tpg, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode f16 bias add: data[ch, len] += bias[ch]
    fn encode_f16_bias_add(
        &self,
        cmd: &metal::CommandBufferRef,
        data_buf: &metal::Buffer,
        bias_buf: &metal::Buffer,
        out_ch: u32,
        length: u32,
    ) {
        let total = out_ch as u64 * length as u64;
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f16_bias_add_pipeline);
        enc.set_buffer(0, Some(data_buf), 0);
        enc.set_buffer(1, Some(bias_buf), 0);
        enc.set_bytes(2, 4, &out_ch as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(3, 4, &length as *const u32 as *const std::ffi::c_void);
        let tpg: u64 = 256;
        enc.dispatch_thread_groups(
            metal::MTLSize::new((total + tpg - 1) / tpg, 1, 1),
            metal::MTLSize::new(tpg, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode f16 residual add: a[i] += b[i]
    fn encode_f16_residual_add(
        &self,
        cmd: &metal::CommandBufferRef,
        a_buf: &metal::Buffer,
        b_buf: &metal::Buffer,
        count: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f16_residual_add_pipeline);
        enc.set_buffer(0, Some(a_buf), 0);
        enc.set_buffer(1, Some(b_buf), 0);
        enc.set_bytes(2, 4, &count as *const u32 as *const std::ffi::c_void);
        let tpg: u64 = 256;
        enc.dispatch_thread_groups(
            metal::MTLSize::new((count as u64 + tpg - 1) / tpg, 1, 1),
            metal::MTLSize::new(tpg, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode f16 tanh: f16 in → f32 out (final audio)
    fn encode_f16_tanh(
        &self,
        cmd: &metal::CommandBufferRef,
        x_buf: &metal::Buffer,
        y_buf: &metal::Buffer,
        count: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f16_tanh_pipeline);
        enc.set_buffer(0, Some(x_buf), 0);
        enc.set_buffer(1, Some(y_buf), 0);
        enc.set_bytes(2, 4, &count as *const u32 as *const std::ffi::c_void);
        let tpg: u64 = 256;
        enc.dispatch_thread_groups(
            metal::MTLSize::new((count as u64 + tpg - 1) / tpg, 1, 1),
            metal::MTLSize::new(tpg, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode f16 GEMM non-transposed: C[M,N] += A[M,K] @ B[K,stride_b]
    /// b_offset is byte offset into b_buf (for shifted padded input).
    fn encode_f16_gemm_nn(
        &self,
        cmd: &metal::CommandBufferRef,
        a_buf: &metal::Buffer,
        b_buf: &metal::Buffer,
        b_offset: u64,
        c_buf: &metal::Buffer,
        m: u32,
        k: u32,
        n: u32,
        stride_b: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f16_gemm_nn_pipeline);
        enc.set_buffer(0, Some(a_buf), 0);
        enc.set_buffer(1, Some(b_buf), b_offset);
        enc.set_buffer(2, Some(c_buf), 0);
        enc.set_bytes(3, 4, &m as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(4, 4, &k as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(5, 4, &n as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(6, 4, &stride_b as *const u32 as *const std::ffi::c_void);
        let tg_x = (n as u64 + 63) / 64;
        let tg_y = (m as u64 + 63) / 64;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(tg_x, tg_y, 1),
            metal::MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode ConvTranspose1d col2im gather: output[out_ch, out_len] from gemm_out[out_ch*ks, in_len]
    fn encode_f16_ct_col2im(
        &self,
        cmd: &metal::CommandBufferRef,
        gemm_out_buf: &metal::Buffer,
        bias_buf: &metal::Buffer,
        output_buf: &metal::Buffer,
        out_ch: u32,
        kernel_size: u32,
        stride: u32,
        in_len: u32,
        out_len: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f16_ct_col2im_pipeline);
        enc.set_buffer(0, Some(gemm_out_buf), 0);
        enc.set_buffer(1, Some(bias_buf), 0);
        enc.set_buffer(2, Some(output_buf), 0);
        enc.set_bytes(3, 4, &out_ch as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(4, 4, &kernel_size as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(5, 4, &stride as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(6, 4, &in_len as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(7, 4, &out_len as *const u32 as *const std::ffi::c_void);
        let tg_size: u64 = 256;
        let tg_x = (out_len as u64 + tg_size - 1) / tg_size;
        let tg_y = out_ch as u64;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(tg_x, tg_y, 1),
            metal::MTLSize::new(tg_size, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode f16 causal padding: copy input [channels, length] into padded output [channels, padded_len].
    /// Output buffer MUST be pre-zeroed. Copies input to position pad_left within each channel.
    fn encode_f16_causal_pad(
        &self,
        cmd: &metal::CommandBufferRef,
        input_buf: &metal::Buffer,
        output_buf: &metal::Buffer,
        channels: u32,
        length: u32,
        padded_len: u32,
        pad_left: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f16_causal_pad_pipeline);
        enc.set_buffer(0, Some(input_buf), 0);
        enc.set_buffer(1, Some(output_buf), 0);
        enc.set_bytes(2, 4, &channels as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(3, 4, &length as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(4, 4, &padded_len as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(5, 4, &pad_left as *const u32 as *const std::ffi::c_void);
        let tg_x = (length as u64 + 255) / 256;
        let tg_y = channels as u64;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(tg_x, tg_y, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        enc.end_encoding();
    }

    /// Encode f16 GEMM non-transposed with A buffer offset: C[M,N] += A[M,K] @ B[K,stride_b]
    /// a_offset and b_offset are byte offsets into their respective buffers.
    fn encode_f16_gemm_nn_a_offset(
        &self,
        cmd: &metal::CommandBufferRef,
        a_buf: &metal::Buffer,
        a_offset: u64,
        b_buf: &metal::Buffer,
        b_offset: u64,
        c_buf: &metal::Buffer,
        m: u32,
        k: u32,
        n: u32,
        stride_b: u32,
    ) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&self.f16_gemm_nn_pipeline);
        enc.set_buffer(0, Some(a_buf), a_offset);
        enc.set_buffer(1, Some(b_buf), b_offset);
        enc.set_buffer(2, Some(c_buf), 0);
        enc.set_bytes(3, 4, &m as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(4, 4, &k as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(5, 4, &n as *const u32 as *const std::ffi::c_void);
        enc.set_bytes(6, 4, &stride_b as *const u32 as *const std::ffi::c_void);
        let tg_x = (n as u64 + 63) / 64;
        let tg_y = (m as u64 + 63) / 64;
        enc.dispatch_thread_groups(
            metal::MTLSize::new(tg_x, tg_y, 1),
            metal::MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
    }

    /// Read raw f16 data from GPU buffer (no conversion). Zero-copy on Apple Silicon shared memory.
    fn read_f16_raw(&self, buffer: &metal::Buffer, count: usize) -> Vec<f16> {
        let ptr = buffer.contents() as *const f16;
        unsafe { std::slice::from_raw_parts(ptr, count) }.to_vec()
    }

    /// Create a new zeroed f16 GPU buffer of given element count.
    fn new_f16_buffer_zeroed(&self, count: usize) -> metal::Buffer {
        let bytes = count * 2;
        let buf = self.device.new_buffer(bytes as u64, metal::MTLResourceOptions::StorageModeShared);
        unsafe { std::ptr::write_bytes(buf.contents() as *mut u8, 0, bytes); }
        buf
    }

    // =================================================================
    // Fused operation blocks
    // =================================================================

    /// Fused pre-attention for slow AR (single token):
    /// RMSNorm -> QKV matvec -> (read QKV to CPU for QK norm) -> 1 GPU sync
    /// Returns (qkv, x_norm is intermediate only)
    fn fused_norm_and_qkv(
        &self,
        x: &[f32],
        attn_norm_w: &metal::Buffer,
        wqkv: &metal::Buffer,
        dim: usize,
        qkv_out_size: usize,
    ) -> Vec<f32> {
        let x_buf = self.upload_f32(x);
        let x_norm_buf = self.alloc_buffer((dim * 4) as u64);
        let qkv_buf = self.alloc_buffer((qkv_out_size * 4) as u64);

        let cmd = self.queue.new_command_buffer();

        // Op 1: RMSNorm (x -> x_norm), stays on GPU
        self.encode_rms_norm(cmd, &x_buf, attn_norm_w, &x_norm_buf, 1, dim as u32, NORM_EPS);

        // Op 2: QKV matvec (x_norm -> qkv), stays on GPU
        self.encode_matvec(cmd, wqkv, &x_norm_buf, &qkv_buf, qkv_out_size as u32, dim as u32);

        // Single commit + wait
        cmd.commit();
        cmd.wait_until_completed();

        // Read back QKV (need on CPU for QK norm splitting)
        self.read_f32(&qkv_buf, qkv_out_size)
    }

    /// Fused RoPE for Q and K (single token):
    /// Q RoPE + K RoPE -> 1 GPU sync
    /// Returns (q_rope, k_rope)
    fn fused_rope_qk(
        &self,
        q: &[f32],
        k: &[f32],
        freqs_cis_at_pos: &[f32],
        n_q_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let q_size = n_q_heads * head_dim;
        let kv_size = n_kv_heads * head_dim;

        let q_buf = self.upload_f32(q);
        let k_buf = self.upload_f32(k);
        let freqs_buf = self.upload_f32(freqs_cis_at_pos);
        let q_rope_buf = self.alloc_buffer((q_size * 4) as u64);
        let k_rope_buf = self.alloc_buffer((kv_size * 4) as u64);

        let cmd = self.queue.new_command_buffer();

        // Op 1: Q RoPE
        self.encode_rope(cmd, &q_buf, &freqs_buf, &q_rope_buf, 1, n_q_heads as u32, head_dim as u32);

        // Op 2: K RoPE
        self.encode_rope(cmd, &k_buf, &freqs_buf, &k_rope_buf, 1, n_kv_heads as u32, head_dim as u32);

        // Single commit + wait
        cmd.commit();
        cmd.wait_until_completed();

        let q_rope = self.read_f32(&q_rope_buf, q_size);
        let k_rope = self.read_f32(&k_rope_buf, kv_size);
        (q_rope, k_rope)
    }

    /// Fused pre-attention for fast AR (no QK norm needed):
    /// RMSNorm -> QKV matvec -> Q RoPE + K RoPE -> 1 GPU sync
    /// Returns (q_rope, k_rope, v)
    fn fused_pre_attention_fast(
        &self,
        x: &[f32],
        attn_norm_w: &metal::Buffer,
        wqkv: &metal::Buffer,
        freqs_cis_at_pos: &[f32],
        dim: usize,
        qkv_out_size: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let q_size = n_q_heads * head_dim;
        let kv_size = n_kv_heads * head_dim;

        // Upload inputs
        let x_buf = self.upload_f32(x);
        let freqs_buf = self.upload_f32(freqs_cis_at_pos);

        // Allocate intermediate buffers (stay on GPU between ops)
        let x_norm_buf = self.alloc_buffer((dim * 4) as u64);
        let qkv_buf = self.alloc_buffer((qkv_out_size * 4) as u64);
        // Q occupies the first q_size floats of qkv, K the next kv_size, V the next kv_size.
        // We need separate buffers for RoPE output since RoPE writes to a different buffer.
        // We also need to feed Q and K portions to RoPE separately.
        // Since the RoPE kernel reads from buffer(0) and writes to buffer(2),
        // and we can't pass an offset into the QKV buffer for the RoPE input,
        // we need to copy Q and K out. But we want to avoid a CPU round trip.
        //
        // Strategy: read back qkv after the fused norm+matvec, then do RoPE in same cmd buffer.
        // Actually, Metal shared buffers are accessible from both CPU and GPU, but
        // we can't read them before the command buffer completes.
        //
        // Better strategy: allocate separate Q, K buffers and use a slice kernel, OR
        // just read qkv after first batch, then upload Q/K for RoPE.
        //
        // Simplest correct approach for single-token: fuse norm+qkv (1 sync),
        // then RoPE for both Q and K (1 sync). That's 2 syncs, down from 5.
        //
        // But we can do better: we can create the Q and K buffers as views into qkv_buf
        // using buffer offsets. The RoPE kernel reads from buffer(0) with an offset.
        // Metal's set_buffer has an offset parameter!

        let q_rope_buf = self.alloc_buffer((q_size * 4) as u64);
        let k_rope_buf = self.alloc_buffer((kv_size * 4) as u64);

        let cmd = self.queue.new_command_buffer();

        // Op 1: RMSNorm (x -> x_norm)
        self.encode_rms_norm(cmd, &x_buf, attn_norm_w, &x_norm_buf, 1, dim as u32, NORM_EPS);

        // Op 2: QKV matvec (x_norm -> qkv)
        self.encode_matvec(cmd, wqkv, &x_norm_buf, &qkv_buf, qkv_out_size as u32, dim as u32);

        // Op 3: Q RoPE (reads from qkv_buf at offset 0)
        {
            let half_dim = head_dim as u32 / 2;
            let total = 1u32 * n_q_heads as u32 * half_dim;
            let seq_len_val: u32 = 1;
            let n_heads_val: u32 = n_q_heads as u32;
            let head_dim_val: u32 = head_dim as u32;

            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.rope_pipeline);
            enc.set_buffer(0, Some(&qkv_buf), 0); // Q starts at byte 0
            enc.set_buffer(1, Some(&freqs_buf), 0);
            enc.set_buffer(2, Some(&q_rope_buf), 0);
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

        // Op 4: K RoPE (reads from qkv_buf at offset q_size * 4 bytes)
        {
            let half_dim = head_dim as u32 / 2;
            let total = 1u32 * n_kv_heads as u32 * half_dim;
            let seq_len_val: u32 = 1;
            let n_heads_val: u32 = n_kv_heads as u32;
            let head_dim_val: u32 = head_dim as u32;

            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.rope_pipeline);
            enc.set_buffer(0, Some(&qkv_buf), (q_size * 4) as u64); // K starts after Q
            enc.set_buffer(1, Some(&freqs_buf), 0);
            enc.set_buffer(2, Some(&k_rope_buf), 0);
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

        // Single commit + wait for ALL 4 ops
        cmd.commit();
        cmd.wait_until_completed();

        // Read back results
        let q_rope = self.read_f32(&q_rope_buf, q_size);
        let k_rope = self.read_f32(&k_rope_buf, kv_size);
        // V is at offset q_size + kv_size in qkv_buf
        let v_ptr = unsafe {
            let base = qkv_buf.contents() as *const f32;
            std::slice::from_raw_parts(base.add(q_size + kv_size), kv_size)
        };
        let v = v_ptr.to_vec();

        (q_rope, k_rope, v)
    }

    /// Fused output projection + FFN block (single token):
    /// wo matvec -> (CPU residual) is tricky to fuse, so we fuse:
    /// wo matvec + FFN RMSNorm + gate matvec + up matvec + SiLU*mul + down matvec
    /// into 1 command buffer when possible.
    ///
    /// Actually, we need the residual (x + proj) before FFN norm, so we split into:
    /// - fused_ffn: RMSNorm + gate + up + silu_mul + down in 1 command buffer
    fn fused_ffn(
        &self,
        h: &[f32],
        ffn_norm_w: &metal::Buffer,
        w1: &metal::Buffer,          // gate
        w3: &metal::Buffer,          // up
        w2: &metal::Buffer,          // down
        dim: usize,
        intermediate_size: usize,
    ) -> Vec<f32> {
        // Upload input
        let h_buf = self.upload_f32(h);

        // Allocate intermediate buffers (all stay on GPU)
        let h_norm_buf = self.alloc_buffer((dim * 4) as u64);
        let gate_buf = self.alloc_buffer((intermediate_size * 4) as u64);
        let up_buf = self.alloc_buffer((intermediate_size * 4) as u64);
        let gate_up_buf = self.alloc_buffer((intermediate_size * 4) as u64);
        let ffn_out_buf = self.alloc_buffer((dim * 4) as u64);

        let cmd = self.queue.new_command_buffer();

        // Op 1: RMSNorm (h -> h_norm)
        self.encode_rms_norm(cmd, &h_buf, ffn_norm_w, &h_norm_buf, 1, dim as u32, NORM_EPS);

        // Op 2: Gate matvec (h_norm -> gate)
        self.encode_matvec(cmd, w1, &h_norm_buf, &gate_buf, intermediate_size as u32, dim as u32);

        // Op 3: Up matvec (h_norm -> up)
        self.encode_matvec(cmd, w3, &h_norm_buf, &up_buf, intermediate_size as u32, dim as u32);

        // Op 4: SiLU*mul (gate, up -> gate_up)
        self.encode_silu_mul(cmd, &gate_buf, &up_buf, &gate_up_buf, intermediate_size as u32);

        // Op 5: Down matvec (gate_up -> ffn_out)
        self.encode_matvec(cmd, w2, &gate_up_buf, &ffn_out_buf, dim as u32, intermediate_size as u32);

        // Single commit + wait for ALL 5 ops
        cmd.commit();
        cmd.wait_until_completed();

        // Read back result
        self.read_f32(&ffn_out_buf, dim)
    }
}

// SAFETY: Metal objects (Device, CommandQueue, ComputePipelineState, Buffer) are
// Obj-C reference-counted objects documented for concurrent use across threads.
// GpuContext is immutable after construction. Two threads can submit to different
// CommandQueues concurrently (Metal serializes within a single queue).
unsafe impl Send for GpuContext {}
unsafe impl Sync for GpuContext {}

/// GPU weight buffers for one transformer layer.
struct GpuLayerWeights {
    wqkv: metal::Buffer,       // [4096, 1024] bf16
    wo: metal::Buffer,         // [1024, 2048] bf16
    w1: metal::Buffer,         // [3072, 1024] bf16
    w3: metal::Buffer,         // [3072, 1024] bf16
    w2: metal::Buffer,         // [1024, 3072] bf16
    attn_norm_w: metal::Buffer, // [1024] f32 (converted from bf16)
    ffn_norm_w: metal::Buffer,  // [1024] f32
    q_norm_w: Vec<f32>,         // [128] - CPU copy for per-head norm
    k_norm_w: Vec<f32>,         // [128] - CPU copy for per-head norm
    q_norm_w_gpu: metal::Buffer, // [128] f32 on GPU for per-head RMSNorm kernel
    k_norm_w_gpu: metal::Buffer, // [128] f32 on GPU for per-head RMSNorm kernel
    // f32 copies of weight matrices for cblas_sgemm during prefill
    wqkv_f32: Vec<f32>,        // [4096, 1024] f32
    wo_f32: Vec<f32>,          // [1024, 2048] f32
    w1_f32: Vec<f32>,          // [3072, 1024] f32
    w3_f32: Vec<f32>,          // [3072, 1024] f32
    w2_f32: Vec<f32>,          // [1024, 3072] f32
}

/// Run a single transformer layer using GPU matvec + GPU RMSNorm + GPU SiLU
/// + GPU RoPE + CPU attention.
/// x: [seq_len, DIM] as flat f32 on CPU.
/// Returns the updated x on CPU.
fn run_layer_gpu(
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

fn run_t4(export_dir: &PathBuf) {
    println!("=== T4: Metal GPU-accelerated forward pass verification ===");
    println!(
        "Config: dim={} n_head={} n_kv_head={} head_dim={}",
        DIM, N_HEAD, N_LOCAL_HEADS, HEAD_DIM
    );
    println!(
        "        intermediate_size={} rope_base={} norm_eps={}",
        INTERMEDIATE_SIZE, ROPE_BASE, NORM_EPS
    );
    println!("        n_layers={} vocab_size={}", N_LAYERS, VOCAB_SIZE);
    println!();

    // ========== INITIALIZE GPU ==========
    println!("Step 0: Initialize Metal GPU");
    let gpu_init_start = Instant::now();
    let gpu = GpuContext::new();
    println!(
        "  GPU initialized in {:.1}ms",
        gpu_init_start.elapsed().as_secs_f64() * 1000.0
    );
    println!();

    // ========== LOAD MODEL AND ORACLE ==========
    let model = ModelBin::open(export_dir);

    let t3_dir = export_dir.join("t3");
    let token_ids = read_i64_npy(&t3_dir.join("t3_token_ids.npy"));
    let seq_len = token_ids.len();
    println!("Token IDs ({} tokens): {:?}", seq_len, token_ids);

    let ref_post_embedding = read_f32_npy(&t3_dir.join("t3_post_embedding.npy"));
    let ref_post_norm = read_f32_npy(&t3_dir.join("t3_post_norm.npy"));
    let ref_logits = read_f32_npy(&t3_dir.join("t3_logits.npy"));
    let ref_top_tokens = read_i64_npy(&t3_dir.join("t3_top_tokens.npy"));

    let ref_post_layer_0 = {
        let p = t3_dir.join("t3_post_layer_0.npy");
        if p.exists() { Some(read_f32_npy(&p)) } else { None }
    };
    let ref_post_layer_13 = {
        let p = t3_dir.join("t3_post_layer_13.npy");
        if p.exists() { Some(read_f32_npy(&p)) } else { None }
    };
    let ref_post_layer_27 = {
        let p = t3_dir.join("t3_post_layer_27.npy");
        if p.exists() { Some(read_f32_npy(&p)) } else { None }
    };

    println!("Oracle data loaded.");
    println!("  ref_top_tokens: {:?}", ref_top_tokens);
    println!();

    let mut all_pass = true;

    // ========== EMBEDDING (CPU - it's just a table lookup) ==========
    println!("Step 1: Embedding lookup");
    let embeddings = model.load_2d("embeddings.weight");

    let mut x = Array2::<f32>::zeros((seq_len, DIM));
    for (i, &tid) in token_ids.iter().enumerate() {
        let tid = tid as usize;
        assert!(tid < embeddings.nrows());
        for j in 0..DIM {
            x[[i, j]] = embeddings[[tid, j]];
        }
    }
    drop(embeddings);

    all_pass &= compare_tensors(
        "post_embedding",
        x.as_slice().unwrap(),
        &ref_post_embedding,
        1e-5,
    );

    // ========== PRECOMPUTE ROPE ==========
    let freqs_cis = precompute_freqs_cis(seq_len, HEAD_DIM, ROPE_BASE);
    let freqs_flat: Vec<f32> = freqs_cis.iter().cloned().collect();
    let freqs_gpu = gpu.upload_f32(&freqs_flat);

    // ========== UPLOAD LAYER WEIGHTS TO GPU ==========
    println!("\nUploading weights to GPU...");
    let upload_start = Instant::now();

    let mut gpu_layers: Vec<GpuLayerWeights> = Vec::with_capacity(N_LAYERS);
    for layer_idx in 0..N_LAYERS {
        let prefix = format!("layers.{}.", layer_idx);

        // Load bf16 weights directly to GPU
        let (wqkv_bytes, _) = model.load_raw_bf16(&format!("{}attention.wqkv.weight", prefix));
        let (wo_bytes, _) = model.load_raw_bf16(&format!("{}attention.wo.weight", prefix));
        let (w1_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w1.weight", prefix));
        let (w3_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w3.weight", prefix));
        let (w2_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w2.weight", prefix));

        // Norm weights need to be f32 for the GPU RMSNorm kernel
        let attn_norm_w = model.load_1d(&format!("{}attention_norm.weight", prefix));
        let ffn_norm_w = model.load_1d(&format!("{}ffn_norm.weight", prefix));
        let q_norm_w = model.load_1d(&format!("{}attention.q_norm.weight", prefix));
        let k_norm_w = model.load_1d(&format!("{}attention.k_norm.weight", prefix));

        gpu_layers.push(GpuLayerWeights {
            wqkv: gpu.upload_bytes(&wqkv_bytes),
            wo: gpu.upload_bytes(&wo_bytes),
            w1: gpu.upload_bytes(&w1_bytes),
            w3: gpu.upload_bytes(&w3_bytes),
            w2: gpu.upload_bytes(&w2_bytes),
            attn_norm_w: gpu.upload_f32(attn_norm_w.as_slice().unwrap()),
            ffn_norm_w: gpu.upload_f32(ffn_norm_w.as_slice().unwrap()),
            q_norm_w: q_norm_w.to_vec(),
            k_norm_w: k_norm_w.to_vec(),
            q_norm_w_gpu: gpu.upload_f32(q_norm_w.as_slice().unwrap()),
            k_norm_w_gpu: gpu.upload_f32(k_norm_w.as_slice().unwrap()),
            wqkv_f32: bf16_bytes_to_f32_vec(&wqkv_bytes),
            wo_f32: bf16_bytes_to_f32_vec(&wo_bytes),
            w1_f32: bf16_bytes_to_f32_vec(&w1_bytes),
            w3_f32: bf16_bytes_to_f32_vec(&w3_bytes),
            w2_f32: bf16_bytes_to_f32_vec(&w2_bytes),
        });

        if layer_idx % 7 == 0 || layer_idx == N_LAYERS - 1 {
            print!("  Layer {} uploaded\n", layer_idx);
        }
    }
    println!(
        "  All {} layers uploaded in {:.1}ms",
        N_LAYERS,
        upload_start.elapsed().as_secs_f64() * 1000.0
    );

    // ========== 28 TRANSFORMER LAYERS (GPU) ==========
    println!("\nRunning 28 transformer layers on GPU...");
    let layers_start = Instant::now();

    for layer_idx in 0..N_LAYERS {
        let layer_start = Instant::now();

        x = run_layer_gpu(&gpu, &x, &gpu_layers[layer_idx], &freqs_cis, &freqs_gpu);

        let layer_ms = layer_start.elapsed().as_secs_f64() * 1000.0;
        println!(
            "  Layer {} ({:.1}ms) sample=[{:.4}, {:.4}, {:.4}, {:.4}]",
            layer_idx,
            layer_ms,
            x[[0, 0]], x[[0, 1]], x[[0, 2]], x[[0, 3]]
        );

        // Compare against oracle checkpoints
        match layer_idx {
            0 => {
                if let Some(ref ref_data) = ref_post_layer_0 {
                    all_pass &= compare_tensors(
                        "post_layer_0",
                        x.as_slice().unwrap(),
                        ref_data,
                        5e-2,
                    );
                }
            }
            13 => {
                if let Some(ref ref_data) = ref_post_layer_13 {
                    all_pass &= compare_tensors(
                        "post_layer_13",
                        x.as_slice().unwrap(),
                        ref_data,
                        5e-1,
                    );
                }
            }
            27 => {
                if let Some(ref ref_data) = ref_post_layer_27 {
                    all_pass &= compare_tensors(
                        "post_layer_27",
                        x.as_slice().unwrap(),
                        ref_data,
                        5.0,
                    );
                }
            }
            _ => {}
        }
    }

    let layers_ms = layers_start.elapsed().as_secs_f64() * 1000.0;
    println!("  28 layers completed in {:.1}ms ({:.1}ms/layer)", layers_ms, layers_ms / 28.0);

    // ========== FINAL NORM (GPU) ==========
    println!("\nStep: Final RMSNorm (GPU)");
    let norm_w = model.load_1d("norm.weight");
    let norm_w_buf = gpu.upload_f32(norm_w.as_slice().unwrap());
    let x_buf = gpu.upload_f32(x.as_slice().unwrap());
    let x_normed_buf = gpu.alloc_buffer((seq_len * DIM * 4) as u64);
    gpu.gpu_rms_norm(
        &x_buf,
        &norm_w_buf,
        &x_normed_buf,
        seq_len as u32,
        DIM as u32,
        NORM_EPS,
    );
    let x_normed_data = gpu.read_f32(&x_normed_buf, seq_len * DIM);
    let x_normed = Array2::from_shape_vec((seq_len, DIM), x_normed_data).expect("reshape normed");

    println!(
        "  Post norm sample: [{:.6}, {:.6}, {:.6}, {:.6}]",
        x_normed[[0, 0]], x_normed[[0, 1]], x_normed[[0, 2]], x_normed[[0, 3]]
    );
    all_pass &= compare_tensors(
        "post_norm",
        x_normed.as_slice().unwrap(),
        &ref_post_norm,
        5.0,
    );

    // ========== OUTPUT PROJECTION (GPU) ==========
    println!("\nStep: Output projection (GPU matvec, logits for last position)");
    let (output_w_bytes, output_w_shape) = model.load_raw_bf16("output.weight");
    let output_w_buf = gpu.upload_bytes(&output_w_bytes);
    let out_m = output_w_shape[0]; // 155776
    let out_k = output_w_shape[1]; // 1024
    println!("  output.weight shape: [{}, {}]", out_m, out_k);

    // Extract last position
    let x_last: Vec<f32> = x_normed.row(seq_len - 1).to_vec();

    let logit_start = Instant::now();
    let logits = gpu.matvec_f32(&output_w_buf, &x_last, out_m, out_k);
    let logit_ms = logit_start.elapsed().as_secs_f64() * 1000.0;
    println!("  Output projection ({} x {} matvec) in {:.1}ms", out_m, out_k, logit_ms);

    println!(
        "  Logits sample [0..4]: [{:.4}, {:.4}, {:.4}, {:.4}]",
        logits[0], logits[1], logits[2], logits[3]
    );

    compare_tensors("logits", &logits, &ref_logits, 50.0);

    // ========== TOP-K TOKENS ==========
    println!("\nStep: Top-10 token comparison");

    let mut indexed_logits: Vec<(usize, f32)> =
        logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
    indexed_logits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    let top_k = 10;
    let our_top: Vec<i64> = indexed_logits.iter().take(top_k).map(|(i, _)| *i as i64).collect();

    println!("  GPU top-{top_k}:");
    for (rank, &(idx, val)) in indexed_logits.iter().take(top_k).enumerate() {
        println!("    #{}: token_id={} logit={:.4}", rank + 1, idx, val);
    }

    println!("  Oracle top-{top_k}:");
    for (rank, &tid) in ref_top_tokens.iter().take(top_k).enumerate() {
        let ref_logit = ref_logits[tid as usize];
        println!("    #{}: token_id={} logit={:.4}", rank + 1, tid, ref_logit);
    }

    let top1_match = our_top[0] == ref_top_tokens[0];
    println!(
        "\n  Top-1 match: GPU={} Oracle={} {}",
        our_top[0],
        ref_top_tokens[0],
        if top1_match { "PASS" } else { "FAIL" }
    );

    let mut overlap = 0;
    for &ref_tid in ref_top_tokens.iter().take(top_k) {
        if our_top.contains(&ref_tid) {
            overlap += 1;
        }
    }
    println!(
        "  Top-10 overlap: {}/{} {}",
        overlap,
        top_k,
        if overlap >= 7 { "GOOD" } else { "WEAK" }
    );

    all_pass &= top1_match;

    // ========== FINAL RESULT ==========
    println!();
    if all_pass {
        println!("=== T4 Result: ALL PASS ===");
    } else {
        println!("=== T4 Result: SOME CHECKS FAILED ===");
        std::process::exit(1);
    }
}

// =====================================================================
// T5 mode: Fast AR (codebook generation) verification
// =====================================================================

// Fast AR config constants
const FAST_DIM: usize = 1024;
const FAST_N_HEAD: usize = 16;
const FAST_N_LOCAL_HEADS: usize = 8;
const FAST_HEAD_DIM: usize = 64;
const FAST_INTERMEDIATE_SIZE: usize = 3072;
const N_FAST_LAYERS: usize = 4;
const CODEBOOK_SIZE: usize = 4096;
const FAST_LOGIT_SIZE: usize = 1024; // Only first 1024 of 4096 logits are sampled
const NUM_CODEBOOKS: usize = 10;
const SEMANTIC_BEGIN_ID: i64 = 151658;

/// GPU weight buffers for one fast transformer layer.
struct GpuFastLayerWeights {
    wqkv: metal::Buffer,        // [2048, 1024] bf16
    wo: metal::Buffer,          // [1024, 1024] bf16
    w1: metal::Buffer,          // [3072, 1024] bf16
    w3: metal::Buffer,          // [3072, 1024] bf16
    w2: metal::Buffer,          // [1024, 3072] bf16
    attn_norm_w: metal::Buffer, // [1024] f32
    ffn_norm_w: metal::Buffer,  // [1024] f32
    // No q_norm / k_norm for fast layers (fast_attention_qk_norm=false)
}

/// KV cache for one fast layer: stores K and V for all positions processed so far.
/// Shape: [n_kv_heads, max_seq_len, head_dim] stored as flat f32.
struct FastKvCache {
    k: Vec<f32>, // [FAST_N_LOCAL_HEADS, NUM_CODEBOOKS, FAST_HEAD_DIM]
    v: Vec<f32>, // same
}

impl FastKvCache {
    fn new() -> Self {
        let size = FAST_N_LOCAL_HEADS * NUM_CODEBOOKS * FAST_HEAD_DIM;
        FastKvCache {
            k: vec![0.0f32; size],
            v: vec![0.0f32; size],
        }
    }

    #[allow(dead_code)]
    fn clear(&mut self) {
        self.k.iter_mut().for_each(|x| *x = 0.0);
        self.v.iter_mut().for_each(|x| *x = 0.0);
    }

    /// Store K/V vectors at the given position.
    /// k_new: [FAST_N_LOCAL_HEADS * FAST_HEAD_DIM]
    /// v_new: [FAST_N_LOCAL_HEADS * FAST_HEAD_DIM]
    fn update(&mut self, pos: usize, k_new: &[f32], v_new: &[f32]) {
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
struct FastDecodeScratch {
    x_buf: metal::Buffer,           // [FAST_DIM]
    freqs_buf: metal::Buffer,       // [FAST_HEAD_DIM/2 * 2] f32
    x_norm_buf: metal::Buffer,      // [FAST_DIM]
    qkv_buf: metal::Buffer,         // [fast_qkv_size]
    q_rope_buf: metal::Buffer,      // [FAST_N_HEAD * FAST_HEAD_DIM]
    k_rope_buf: metal::Buffer,      // [FAST_N_LOCAL_HEADS * FAST_HEAD_DIM]
    attn_out_buf: metal::Buffer,    // [FAST_N_HEAD * FAST_HEAD_DIM]
    proj_buf: metal::Buffer,        // [FAST_DIM]
    h_buf: metal::Buffer,           // [FAST_DIM]
    h_norm_buf: metal::Buffer,      // [FAST_DIM]
    gate_buf: metal::Buffer,        // [FAST_INTERMEDIATE_SIZE]
    up_buf: metal::Buffer,          // [FAST_INTERMEDIATE_SIZE]
    gate_up_buf: metal::Buffer,     // [FAST_INTERMEDIATE_SIZE]
    ffn_out_buf: metal::Buffer,     // [FAST_DIM]
    output_buf: metal::Buffer,      // [FAST_DIM]
    logits_buf: metal::Buffer,      // [FAST_LOGIT_SIZE] for output projection
}

impl FastDecodeScratch {
    fn new(gpu: &GpuContext) -> Self {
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
struct FastDecodeScratchBatch {
    // Packed input/output for batched matvec: [2*DIM] or [2*INTERMEDIATE]
    x_buf: metal::Buffer,               // [2 * FAST_DIM] packed: [x0, x1]
    x_norm_buf: metal::Buffer,          // [2 * FAST_DIM] packed
    qkv_buf: metal::Buffer,             // [2 * fast_qkv_size] packed
    proj_buf: metal::Buffer,            // [2 * FAST_DIM] packed
    h_norm_buf: metal::Buffer,          // [2 * FAST_DIM] packed
    gate_buf: metal::Buffer,            // [2 * FAST_INTERMEDIATE_SIZE] packed
    up_buf: metal::Buffer,              // [2 * FAST_INTERMEDIATE_SIZE] packed
    gate_up_buf: metal::Buffer,         // [2 * FAST_INTERMEDIATE_SIZE] packed
    ffn_out_buf: metal::Buffer,         // [2 * FAST_DIM] packed
    output_buf: metal::Buffer,          // [2 * FAST_DIM] packed
    h_buf: metal::Buffer,               // [2 * FAST_DIM] packed
    logits_buf: metal::Buffer,          // [2 * FAST_LOGIT_SIZE] packed

    // Per-element buffers for non-batchable ops (RoPE, attention, scatter)
    freqs_buf: metal::Buffer,           // [FAST_HEAD_DIM/2 * 2] f32 (shared — same codebook pos)
    q_rope_buf: [metal::Buffer; 2],     // per-element Q after RoPE
    k_rope_buf: [metal::Buffer; 2],     // per-element K after RoPE
    attn_out_buf: [metal::Buffer; 2],   // per-element attention output
}

impl FastDecodeScratchBatch {
    fn new(gpu: &GpuContext) -> Self {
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
struct FastDecodeScratchBatch3 {
    // Packed input/output for batched matvec: [3*DIM] or [3*INTERMEDIATE]
    x_buf: metal::Buffer,               // [3 * FAST_DIM] packed: [x0, x1, x2]
    x_norm_buf: metal::Buffer,          // [3 * FAST_DIM] packed
    qkv_buf: metal::Buffer,             // [3 * fast_qkv_size] packed
    proj_buf: metal::Buffer,            // [3 * FAST_DIM] packed
    h_norm_buf: metal::Buffer,          // [3 * FAST_DIM] packed
    gate_buf: metal::Buffer,            // [3 * FAST_INTERMEDIATE_SIZE] packed
    up_buf: metal::Buffer,              // [3 * FAST_INTERMEDIATE_SIZE] packed
    gate_up_buf: metal::Buffer,         // [3 * FAST_INTERMEDIATE_SIZE] packed
    ffn_out_buf: metal::Buffer,         // [3 * FAST_DIM] packed
    output_buf: metal::Buffer,          // [3 * FAST_DIM] packed
    h_buf: metal::Buffer,               // [3 * FAST_DIM] packed
    logits_buf: metal::Buffer,          // [3 * FAST_LOGIT_SIZE] packed

    // Per-element buffers for non-batchable ops (RoPE, attention, scatter)
    freqs_buf: metal::Buffer,           // [FAST_HEAD_DIM/2 * 2] f32 (shared — same codebook pos)
    q_rope_buf: [metal::Buffer; 3],     // per-element Q after RoPE
    k_rope_buf: [metal::Buffer; 3],     // per-element K after RoPE
    attn_out_buf: [metal::Buffer; 3],   // per-element attention output
}

impl FastDecodeScratchBatch3 {
    fn new(gpu: &GpuContext) -> Self {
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
struct FastDecodeScratchBatch4 {
    // Packed input/output for batched matvec: [4*DIM] or [4*INTERMEDIATE]
    x_buf: metal::Buffer,               // [4 * FAST_DIM] packed: [x0, x1, x2, x3]
    x_norm_buf: metal::Buffer,          // [4 * FAST_DIM] packed
    qkv_buf: metal::Buffer,             // [4 * fast_qkv_size] packed
    proj_buf: metal::Buffer,            // [4 * FAST_DIM] packed
    h_norm_buf: metal::Buffer,          // [4 * FAST_DIM] packed
    gate_buf: metal::Buffer,            // [4 * FAST_INTERMEDIATE_SIZE] packed
    up_buf: metal::Buffer,              // [4 * FAST_INTERMEDIATE_SIZE] packed
    gate_up_buf: metal::Buffer,         // [4 * FAST_INTERMEDIATE_SIZE] packed
    ffn_out_buf: metal::Buffer,         // [4 * FAST_DIM] packed
    output_buf: metal::Buffer,          // [4 * FAST_DIM] packed
    h_buf: metal::Buffer,               // [4 * FAST_DIM] packed
    logits_buf: metal::Buffer,          // [4 * FAST_LOGIT_SIZE] packed

    // Per-element buffers for non-batchable ops (RoPE, attention, scatter)
    freqs_buf: metal::Buffer,           // [FAST_HEAD_DIM/2 * 2] f32 (shared — same codebook pos)
    q_rope_buf: [metal::Buffer; 4],     // per-element Q after RoPE
    k_rope_buf: [metal::Buffer; 4],     // per-element K after RoPE
    attn_out_buf: [metal::Buffer; 4],   // per-element attention output
}

impl FastDecodeScratchBatch4 {
    fn new(gpu: &GpuContext) -> Self {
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
fn run_fast_layer_step_gpu(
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
    SlowDecodeScratch::write_to_buf(&scratch.x_buf, x);
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf, freqs_cis_at_pos);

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
fn run_fast_decode_all_layers_gpu(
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
    SlowDecodeScratch::write_to_buf(&scratch.x_buf, x);
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf, freqs_cis_at_pos);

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
fn run_fast_decode_all_layers_gpu_batch2(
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
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf, freqs_cis_at_pos);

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
fn generate_codebooks_batch2(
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
fn run_fast_decode_all_layers_gpu_batch3(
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
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf, freqs_cis_at_pos);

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
fn generate_codebooks_batch3(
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
fn run_fast_decode_all_layers_gpu_batch4(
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
    SlowDecodeScratch::write_to_buf(&scratch.freqs_buf, freqs_cis_at_pos);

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
fn generate_codebooks_batch4(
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

fn run_t5(export_dir: &PathBuf) {
    println!("=== T5: Fast AR (codebook generation) verification ===");
    println!(
        "Fast AR config: fast_dim={} fast_n_head={} fast_n_kv_head={} fast_head_dim={}",
        FAST_DIM, FAST_N_HEAD, FAST_N_LOCAL_HEADS, FAST_HEAD_DIM
    );
    println!(
        "                fast_intermediate={} n_fast_layers={} codebook_size={} num_codebooks={}",
        FAST_INTERMEDIATE_SIZE, N_FAST_LAYERS, CODEBOOK_SIZE, NUM_CODEBOOKS
    );
    println!("                fast_qk_norm=false");
    println!();

    // ========== INITIALIZE GPU ==========
    println!("Step 0: Initialize Metal GPU");
    let gpu_init_start = Instant::now();
    let gpu = GpuContext::new();
    println!(
        "  GPU initialized in {:.1}ms",
        gpu_init_start.elapsed().as_secs_f64() * 1000.0
    );
    println!();

    // ========== LOAD MODEL ==========
    let model = ModelBin::open(export_dir);

    // ========== LOAD ORACLE DATA ==========
    let t3_dir = export_dir.join("t3");
    let t5_dir = export_dir.join("t5");

    let token_ids = read_i64_npy(&t3_dir.join("t3_token_ids.npy"));
    let seq_len = token_ids.len();
    println!("Token IDs ({} tokens): {:?}", seq_len, token_ids);

    // Load T5 oracle data
    let ref_slow_hidden = read_f32_npy(&t5_dir.join("t5_slow_hidden.npy"));
    let ref_codebook_indices = read_i64_npy(&t5_dir.join("t5_codebook_indices.npy"));
    let ref_slow_argmax = read_i64_npy(&t5_dir.join("t5_slow_argmax.npy"));

    println!("Oracle data loaded.");
    println!("  ref_slow_argmax: {}", ref_slow_argmax[0]);
    println!("  ref_codebook_indices: {:?}", ref_codebook_indices);
    println!();

    let mut all_pass = true;

    // ========== SLOW AR FORWARD PASS (reuse T4 GPU pipeline) ==========
    println!("=== Phase 1: Slow AR forward pass (28 layers, GPU) ===");

    // Embedding
    let embeddings = model.load_2d("embeddings.weight");
    let mut x = Array2::<f32>::zeros((seq_len, DIM));
    for (i, &tid) in token_ids.iter().enumerate() {
        let tid = tid as usize;
        for j in 0..DIM {
            x[[i, j]] = embeddings[[tid, j]];
        }
    }
    drop(embeddings);

    // Upload slow AR layer weights to GPU
    let freqs_cis = precompute_freqs_cis(seq_len, HEAD_DIM, ROPE_BASE);
    let freqs_flat: Vec<f32> = freqs_cis.iter().cloned().collect();
    let freqs_gpu = gpu.upload_f32(&freqs_flat);

    println!("Uploading slow AR weights to GPU...");
    let upload_start = Instant::now();

    let mut gpu_layers: Vec<GpuLayerWeights> = Vec::with_capacity(N_LAYERS);
    for layer_idx in 0..N_LAYERS {
        let prefix = format!("layers.{}.", layer_idx);

        let (wqkv_bytes, _) = model.load_raw_bf16(&format!("{}attention.wqkv.weight", prefix));
        let (wo_bytes, _) = model.load_raw_bf16(&format!("{}attention.wo.weight", prefix));
        let (w1_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w1.weight", prefix));
        let (w3_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w3.weight", prefix));
        let (w2_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w2.weight", prefix));

        let attn_norm_w = model.load_1d(&format!("{}attention_norm.weight", prefix));
        let ffn_norm_w = model.load_1d(&format!("{}ffn_norm.weight", prefix));
        let q_norm_w = model.load_1d(&format!("{}attention.q_norm.weight", prefix));
        let k_norm_w = model.load_1d(&format!("{}attention.k_norm.weight", prefix));

        gpu_layers.push(GpuLayerWeights {
            wqkv: gpu.upload_bytes(&wqkv_bytes),
            wo: gpu.upload_bytes(&wo_bytes),
            w1: gpu.upload_bytes(&w1_bytes),
            w3: gpu.upload_bytes(&w3_bytes),
            w2: gpu.upload_bytes(&w2_bytes),
            attn_norm_w: gpu.upload_f32(attn_norm_w.as_slice().unwrap()),
            ffn_norm_w: gpu.upload_f32(ffn_norm_w.as_slice().unwrap()),
            q_norm_w: q_norm_w.to_vec(),
            k_norm_w: k_norm_w.to_vec(),
            q_norm_w_gpu: gpu.upload_f32(q_norm_w.as_slice().unwrap()),
            k_norm_w_gpu: gpu.upload_f32(k_norm_w.as_slice().unwrap()),
            wqkv_f32: bf16_bytes_to_f32_vec(&wqkv_bytes),
            wo_f32: bf16_bytes_to_f32_vec(&wo_bytes),
            w1_f32: bf16_bytes_to_f32_vec(&w1_bytes),
            w3_f32: bf16_bytes_to_f32_vec(&w3_bytes),
            w2_f32: bf16_bytes_to_f32_vec(&w2_bytes),
        });
    }
    println!(
        "  Slow AR weights uploaded in {:.1}ms",
        upload_start.elapsed().as_secs_f64() * 1000.0
    );

    // Run 28 slow AR layers
    println!("Running 28 slow AR layers...");
    let slow_start = Instant::now();
    for layer_idx in 0..N_LAYERS {
        x = run_layer_gpu(&gpu, &x, &gpu_layers[layer_idx], &freqs_cis, &freqs_gpu);
        if layer_idx % 7 == 0 || layer_idx == N_LAYERS - 1 {
            println!(
                "  Layer {} sample=[{:.4}, {:.4}, {:.4}, {:.4}]",
                layer_idx, x[[0, 0]], x[[0, 1]], x[[0, 2]], x[[0, 3]]
            );
        }
    }
    let slow_ms = slow_start.elapsed().as_secs_f64() * 1000.0;
    println!("  Slow AR completed in {:.1}ms", slow_ms);

    // Extract hidden state at last position (pre-norm, since norm_fastlayer_input=false)
    let slow_hidden: Vec<f32> = x.row(seq_len - 1).to_vec();
    println!(
        "\n  Slow hidden sample: [{:.4}, {:.4}, {:.4}, {:.4}]",
        slow_hidden[0], slow_hidden[1], slow_hidden[2], slow_hidden[3]
    );

    // Compare slow hidden with oracle
    all_pass &= compare_tensors(
        "slow_hidden",
        &slow_hidden,
        &ref_slow_hidden,
        5.0, // accumulated error over 28 layers
    );

    // Compute slow AR logits: final norm + output projection
    let norm_w = model.load_1d("norm.weight");
    let norm_w_buf = gpu.upload_f32(norm_w.as_slice().unwrap());
    let slow_hidden_buf = gpu.upload_f32(&slow_hidden);
    let normed_buf = gpu.alloc_buffer((DIM * 4) as u64);
    gpu.gpu_rms_norm(&slow_hidden_buf, &norm_w_buf, &normed_buf, 1, DIM as u32, NORM_EPS);
    let slow_hidden_normed = gpu.read_f32(&normed_buf, DIM);

    let (output_w_bytes, _) = model.load_raw_bf16("output.weight");
    let output_w_buf = gpu.upload_bytes(&output_w_bytes);
    let slow_logits = gpu.matvec_f32(&output_w_buf, &slow_hidden_normed, VOCAB_SIZE, DIM);

    // Argmax
    let slow_argmax = slow_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as i64;

    println!("  Slow AR argmax: {}", slow_argmax);
    let argmax_match = slow_argmax == ref_slow_argmax[0];
    println!(
        "  Slow argmax match: Rust={} Oracle={} {}",
        slow_argmax,
        ref_slow_argmax[0],
        if argmax_match { "PASS" } else { "FAIL" }
    );
    all_pass &= argmax_match;

    // Free slow AR GPU weights
    drop(gpu_layers);
    drop(output_w_buf);

    // ========== FAST AR ==========
    println!("\n=== Phase 2: Fast AR (10 codebook steps, GPU) ===");

    // Upload fast AR weights
    println!("Uploading fast AR weights to GPU...");
    let fast_upload_start = Instant::now();

    let mut fast_gpu_layers: Vec<GpuFastLayerWeights> = Vec::with_capacity(N_FAST_LAYERS);
    for layer_idx in 0..N_FAST_LAYERS {
        let prefix = format!("fast_layers.{}.", layer_idx);

        let (wqkv_bytes, _) = model.load_raw_bf16(&format!("{}attention.wqkv.weight", prefix));
        let (wo_bytes, _) = model.load_raw_bf16(&format!("{}attention.wo.weight", prefix));
        let (w1_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w1.weight", prefix));
        let (w3_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w3.weight", prefix));
        let (w2_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w2.weight", prefix));

        let attn_norm_w = model.load_1d(&format!("{}attention_norm.weight", prefix));
        let ffn_norm_w = model.load_1d(&format!("{}ffn_norm.weight", prefix));

        fast_gpu_layers.push(GpuFastLayerWeights {
            wqkv: gpu.upload_bytes(&wqkv_bytes),
            wo: gpu.upload_bytes(&wo_bytes),
            w1: gpu.upload_bytes(&w1_bytes),
            w3: gpu.upload_bytes(&w3_bytes),
            w2: gpu.upload_bytes(&w2_bytes),
            attn_norm_w: gpu.upload_f32(attn_norm_w.as_slice().unwrap()),
            ffn_norm_w: gpu.upload_f32(ffn_norm_w.as_slice().unwrap()),
        });
    }

    // Load fast norm and output weights
    let fast_norm_w = model.load_1d("fast_norm.weight");
    let fast_norm_w_buf = gpu.upload_f32(fast_norm_w.as_slice().unwrap());
    let (fast_output_bytes, _) = model.load_raw_bf16("fast_output.weight");
    let fast_output_buf = gpu.upload_bytes(&fast_output_bytes);

    // Load fast_embeddings (keep on CPU for table lookup)
    let fast_embeddings = model.load_2d("fast_embeddings.weight"); // [4096, 1024]

    println!(
        "  Fast AR weights uploaded in {:.1}ms",
        fast_upload_start.elapsed().as_secs_f64() * 1000.0
    );

    // Precompute fast RoPE frequencies
    let fast_freqs_cis = precompute_freqs_cis(NUM_CODEBOOKS, FAST_HEAD_DIM, ROPE_BASE);

    // Initialize KV caches
    let mut kv_caches: Vec<GpuFastKvCache> = (0..N_FAST_LAYERS).map(|_| GpuFastKvCache::new(&gpu)).collect();
    let fast_scratch = FastDecodeScratch::new(&gpu);

    let mut codebook_indices: Vec<i64> = Vec::with_capacity(NUM_CODEBOOKS);

    let fast_start = Instant::now();

    // Step 0: Feed slow hidden state through fast layers at pos=0
    println!("\n  Step 0: Feed slow hidden into fast AR (populate KV cache)");
    let mut h = slow_hidden.clone();

    for layer_idx in 0..N_FAST_LAYERS {
        // Extract freqs_cis at position 0: [1, FAST_HEAD_DIM/2, 2]
        let freq_start = 0; // pos=0
        let freq_slice: Vec<f32> = fast_freqs_cis
            .slice(s![freq_start..freq_start + 1, .., ..])
            .iter()
            .cloned()
            .collect();

        h = run_fast_layer_step_gpu(
            &gpu, &h, &fast_gpu_layers[layer_idx], &freq_slice, &mut kv_caches[layer_idx], 0, &fast_scratch,
            layer_idx, 0,
        );
    }

    // Compare step 0 post-layer state with oracle
    let ref_post_0_path = t5_dir.join("t5_fast_post_layer_0.npy");
    if ref_post_0_path.exists() {
        let ref_post_0 = read_f32_npy(&ref_post_0_path);
        all_pass &= compare_tensors("fast_post_layer_0", &h, &ref_post_0, 1e-1);
    }

    println!(
        "    Post fast layers: sample=[{:.4}, {:.4}, {:.4}, {:.4}]",
        h[0], h[1], h[2], h[3]
    );

    // Codebook 0: from slow AR argmax
    let codebook_0 = std::cmp::max(0, slow_argmax - SEMANTIC_BEGIN_ID);
    codebook_indices.push(codebook_0);
    println!(
        "    Codebook 0 = {} (slow_argmax={} - semantic_begin={})",
        codebook_0, slow_argmax, SEMANTIC_BEGIN_ID
    );

    // Steps 1-9: autoregressive codebook generation
    for codebook_idx in 1..NUM_CODEBOOKS {
        let prev_token = codebook_indices.last().unwrap().clone() as usize;

        // Embed previous codebook token using fast_embeddings[prev_token, :]
        let emb: Vec<f32> = fast_embeddings.row(prev_token).to_vec();

        let mut h = emb;

        // Extract freqs_cis at this position
        let freq_slice: Vec<f32> = fast_freqs_cis
            .slice(s![codebook_idx..codebook_idx + 1, .., ..])
            .iter()
            .cloned()
            .collect();

        for layer_idx in 0..N_FAST_LAYERS {
            h = run_fast_layer_step_gpu(
                &gpu,
                &h,
                &fast_gpu_layers[layer_idx],
                &freq_slice,
                &mut kv_caches[layer_idx],
                codebook_idx,
                &fast_scratch,
                layer_idx, 0,
            );
        }

        // Compare post-layer state with oracle
        let ref_post_path = t5_dir.join(format!("t5_fast_post_layer_{}.npy", codebook_idx));
        if ref_post_path.exists() {
            let ref_post = read_f32_npy(&ref_post_path);
            all_pass &= compare_tensors(
                &format!("fast_post_layer_{}", codebook_idx),
                &h,
                &ref_post,
                1e-1,
            );
        }

        // Final norm + output projection -> logits
        let h_buf = gpu.upload_f32(&h);
        let h_normed_buf = gpu.alloc_buffer((FAST_DIM * 4) as u64);
        gpu.gpu_rms_norm(
            &h_buf,
            &fast_norm_w_buf,
            &h_normed_buf,
            1,
            FAST_DIM as u32,
            NORM_EPS,
        );
        let h_normed = gpu.read_f32(&h_normed_buf, FAST_DIM);

        let logits = gpu.matvec_f32(&fast_output_buf, &h_normed, CODEBOOK_SIZE, FAST_DIM);

        // Compare logits with oracle
        let ref_logits_path = t5_dir.join(format!("t5_fast_logits_{}.npy", codebook_idx));
        if ref_logits_path.exists() {
            let ref_logits = read_f32_npy(&ref_logits_path);
            compare_tensors(
                &format!("fast_logits_{}", codebook_idx),
                &logits,
                &ref_logits,
                1.0,
            );
        }

        // Greedy decode: argmax of first 1024 logits (matching inference.py short_logits)
        let short_logits = &logits[..1024];
        let token = short_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as i64;

        codebook_indices.push(token);

        println!(
            "    Codebook {}: token={} (logit={:.4}) post_sample=[{:.4}, {:.4}, {:.4}, {:.4}]",
            codebook_idx, token, short_logits[token as usize],
            h[0], h[1], h[2], h[3]
        );
    }

    let fast_ms = fast_start.elapsed().as_secs_f64() * 1000.0;
    println!("\n  Fast AR completed in {:.1}ms", fast_ms);

    // ========== COMPARE CODEBOOK INDICES ==========
    println!("\n=== Codebook Index Comparison ===");
    println!("  Rust:   {:?}", codebook_indices);
    println!("  Oracle: {:?}", ref_codebook_indices);

    let mut indices_match = true;
    for i in 0..NUM_CODEBOOKS {
        let match_i = codebook_indices[i] == ref_codebook_indices[i];
        if !match_i {
            println!(
                "  MISMATCH at codebook {}: Rust={} Oracle={}",
                i, codebook_indices[i], ref_codebook_indices[i]
            );
            indices_match = false;
        }
    }

    if indices_match {
        println!("  All {} codebook indices match: PASS", NUM_CODEBOOKS);
    } else {
        println!("  Codebook index mismatch: FAIL");
    }
    all_pass &= indices_match;

    // ========== TIMING SUMMARY ==========
    println!("\n=== Timing Summary ===");
    println!("  Slow AR (28 layers): {:.1}ms", slow_ms);
    println!("  Fast AR (10 steps x 4 layers): {:.1}ms", fast_ms);
    println!("  Fast AR per step: {:.1}ms", fast_ms / NUM_CODEBOOKS as f64);

    // ========== FINAL RESULT ==========
    println!();
    if all_pass {
        println!("=== T5 Result: ALL PASS ===");
    } else {
        println!("=== T5 Result: SOME CHECKS FAILED ===");
        std::process::exit(1);
    }
}

// =====================================================================
// T6: DAC Codec Decoder verification
// =====================================================================

// --- Tensor3D: a simple row-major 3D tensor [d0, d1, d2] ---

#[derive(Clone)]
struct Tensor3D {
    data: Vec<f32>,
    d0: usize,
    d1: usize,
    d2: usize,
}

impl Tensor3D {
    fn zeros(d0: usize, d1: usize, d2: usize) -> Self {
        Tensor3D {
            data: vec![0.0; d0 * d1 * d2],
            d0,
            d1,
            d2,
        }
    }

    #[inline]
    fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        i * self.d1 * self.d2 + j * self.d2 + k
    }

    #[inline]
    fn get(&self, i: usize, j: usize, k: usize) -> f32 {
        self.data[self.idx(i, j, k)]
    }

    #[inline]
    fn set(&mut self, i: usize, j: usize, k: usize, v: f32) {
        let idx = self.idx(i, j, k);
        self.data[idx] = v;
    }

    fn stats(&self) -> (f32, f32, f32) {
        let min = self.data.iter().cloned().fold(f32::INFINITY, f32::min);
        let max = self.data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mean = self.data.iter().sum::<f32>() / self.data.len() as f32;
        (min, max, mean)
    }

    fn from_flat(data: Vec<f32>, d0: usize, d1: usize, d2: usize) -> Self {
        assert_eq!(data.len(), d0 * d1 * d2, "size mismatch");
        Tensor3D { data, d0, d1, d2 }
    }
}

/// Snake activation: x + sin^2(alpha * x) / alpha
/// x: [batch, channels, length], alpha: [channels] (flattened from [1, C, 1])
fn snake_activation(x: &Tensor3D, alpha: &[f32]) -> Tensor3D {
    let mut out = x.clone();
    for b in 0..x.d0 {
        for c in 0..x.d1 {
            let a = alpha[c];
            let inv_a = 1.0 / (a + 1e-9);
            for t in 0..x.d2 {
                let v = x.get(b, c, t);
                let sin_val = (a * v).sin();
                out.set(b, c, t, v + inv_a * sin_val * sin_val);
            }
        }
    }
    out
}

/// GPU-accelerated snake activation. x: [batch=1, channels, length], alpha: [channels]
/// For large tensors uses Metal GPU kernel; for small tensors uses optimized CPU.
fn snake_activation_gpu(x: &Tensor3D, alpha: &[f32], gpu: &GpuContext) -> Tensor3D {
    assert_eq!(x.d0, 1, "GPU snake assumes batch=1");
    let total = x.d1 * x.d2;

    // For small tensors, GPU dispatch overhead dominates. Use CPU.
    // Threshold: ~50K elements. Below this, CPU is faster.
    if total < 50_000 {
        return snake_activation_fast(x, alpha);
    }

    let channels = x.d1 as u32;
    let length = x.d2 as u32;

    // Allocate output buffer and create zero-copy input buffers
    let x_buf = gpu.upload_f32(&x.data);
    let alpha_buf = gpu.upload_f32(alpha);
    let y_buf = gpu.alloc_buffer((total * 4) as u64);

    // Dispatch kernel
    let cmd = gpu.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&gpu.snake_pipeline);
    enc.set_buffer(0, Some(&x_buf), 0);
    enc.set_buffer(1, Some(&alpha_buf), 0);
    enc.set_buffer(2, Some(&y_buf), 0);
    enc.set_bytes(3, 4, &channels as *const u32 as *const std::ffi::c_void);
    enc.set_bytes(4, 4, &length as *const u32 as *const std::ffi::c_void);
    let threads_per_group: u64 = 256;
    let num_groups = (total as u64 + threads_per_group - 1) / threads_per_group;
    enc.dispatch_thread_groups(
        metal::MTLSize::new(num_groups, 1, 1),
        metal::MTLSize::new(threads_per_group, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let result_data = gpu.read_f32(&y_buf, total);
    Tensor3D {
        data: result_data,
        d0: x.d0,
        d1: x.d1,
        d2: x.d2,
    }
}

/// CPU-optimized snake activation: processes data linearly for better cache behavior.
/// x: [batch=1, channels, length], alpha: [channels]
fn snake_activation_fast(x: &Tensor3D, alpha: &[f32]) -> Tensor3D {
    let total = x.data.len();
    let mut out_data = vec![0.0f32; total];
    let length = x.d2;

    // Process linearly: data is laid out as [channels, length]
    // For each channel c, process all length elements contiguously
    // Use rayon par_chunks_mut for parallel per-channel processing when large enough
    if total >= 10_000 {
        out_data.par_chunks_mut(length).enumerate().for_each(|(c, dst)| {
            let a = alpha[c];
            let inv_a = 1.0 / (a + 1e-9);
            let offset = c * length;
            let src = &x.data[offset..offset + length];
            for t in 0..length {
                let v = src[t];
                let s = (a * v).sin();
                dst[t] = v + inv_a * s * s;
            }
        });
    } else {
        for c in 0..x.d1 {
            let a = alpha[c];
            let inv_a = 1.0 / (a + 1e-9);
            let offset = c * length;
            let src = &x.data[offset..offset + length];
            let dst = &mut out_data[offset..offset + length];
            for t in 0..length {
                let v = src[t];
                let s = (a * v).sin();
                dst[t] = v + inv_a * s * s;
            }
        }
    }

    Tensor3D {
        data: out_data,
        d0: x.d0,
        d1: x.d1,
        d2: x.d2,
    }
}

#[allow(dead_code)]
/// GPU-accelerated Conv1d for pointwise (kernel_size=1, groups=1, stride=1, dilation=1).
/// input: [batch=1, in_ch, length], weight: [out_ch, in_ch], bias: [out_ch]
/// output: [batch=1, out_ch, length]
/// This is just a GEMM: output = weight @ input (treating input as [in_ch, length] matrix)
fn conv1d_pointwise_gpu(
    input: &Tensor3D,
    weight: &[f32],
    bias: &[f32],
    out_ch: usize,
    in_ch: usize,
    gpu: &GpuContext,
) -> Tensor3D {
    assert_eq!(input.d0, 1, "GPU conv1d_pointwise assumes batch=1");
    assert_eq!(input.d1, in_ch);
    let length = input.d2;

    // weight: [out_ch, in_ch] row-major
    // input:  [in_ch, length] row-major
    // output = weight[out_ch, in_ch] @ input[in_ch, length] = [out_ch, length]
    //
    // Using f32_gemm which computes C[M,N] = A[M,K] x B^T[N,K]:
    // We want C[out_ch, length] = weight[out_ch, in_ch] @ input[in_ch, length]
    // = weight[out_ch, in_ch] @ (input^T)^T[in_ch, length]
    //
    // Hmm, f32_gemm computes A @ B^T. So if A=weight[out_ch, in_ch] and B=input_T[length, in_ch],
    // then C = A @ B^T = weight[out_ch, in_ch] @ input[in_ch, length] = correct!
    // But input is stored as [in_ch, length] which when viewed as [length, in_ch] via transpose
    // is actually: we need B[N,K] = input transposed = [length, in_ch].
    // input stored row-major as [in_ch, length], so viewed as B^T[N,K]=[length, in_ch]:
    // B[n,k] = input[k * length + n]... that's not right for just reinterpretation.
    //
    // Let's think differently. We want: out[out_ch, length] = weight[out_ch, in_ch] @ inp[in_ch, length]
    // Transpose both sides: out^T[length, out_ch] = inp^T[length, in_ch] @ weight^T[in_ch, out_ch]
    // f32_gemm computes: C[M,N] = A[M,K] @ B^T[N,K]
    // If A = inp^T[length, in_ch], B = weight[out_ch, in_ch], then
    // C[length, out_ch] = inp^T[length, in_ch] @ weight^T[in_ch, out_ch] = out^T -- correct!
    //
    // So: M=length, K=in_ch, N=out_ch
    // A is inp^T (need to transpose input to [length, in_ch])
    // B is weight[out_ch, in_ch] (as-is)

    // Transpose input from [in_ch, length] to [length, in_ch]
    let mut inp_t = vec![0.0f32; in_ch * length];
    for ic in 0..in_ch {
        for t in 0..length {
            inp_t[t * in_ch + ic] = input.data[ic * length + t];
        }
    }

    let a_buf = gpu.upload_f32(&inp_t);
    let b_buf = gpu.upload_f32(weight);
    let c_buf = gpu.alloc_buffer((length * out_ch * 4) as u64);

    gpu.gpu_f32_gemm(&a_buf, &b_buf, &c_buf, length as u32, in_ch as u32, out_ch as u32);

    // Result is C[length, out_ch] = out^T. Need to transpose to [out_ch, length]
    let c_data = gpu.read_f32(&c_buf, length * out_ch);
    let mut out_data = vec![0.0f32; out_ch * length];
    for t in 0..length {
        for oc in 0..out_ch {
            let val = c_data[t * out_ch + oc] + if !bias.is_empty() { bias[oc] } else { 0.0 };
            out_data[oc * length + t] = val;
        }
    }

    Tensor3D {
        data: out_data,
        d0: 1,
        d1: out_ch,
        d2: length,
    }
}

#[allow(dead_code)]
/// GPU-accelerated Conv1d for kernel_size > 1, groups=1, any stride/dilation.
/// Uses CPU im2col + GPU GEMM + CPU bias/transpose.
fn conv1d_gpu(
    input: &Tensor3D,
    weight: &[f32],
    bias: &[f32],
    out_ch: usize,
    in_ch: usize,
    kernel_size: usize,
    stride: usize,
    dilation: usize,
    gpu: &GpuContext,
) -> Tensor3D {
    assert_eq!(input.d0, 1, "GPU conv1d assumes batch=1");
    let in_len = input.d2;
    let effective_ks = (kernel_size - 1) * dilation + 1;
    assert!(in_len >= effective_ks);
    let out_len = (in_len - effective_ks) / stride + 1;
    let col_k = in_ch * kernel_size;

    // im2col: [out_len, col_k]
    let mut col = vec![0.0f32; out_len * col_k];
    for ot in 0..out_len {
        let row_offset = ot * col_k;
        for ic in 0..in_ch {
            let input_ch_offset = ic * in_len;
            let col_ic_offset = row_offset + ic * kernel_size;
            for k in 0..kernel_size {
                let it = ot * stride + k * dilation;
                col[col_ic_offset + k] = input.data[input_ch_offset + it];
            }
        }
    }

    // GEMM: result[out_len, out_ch] = col[out_len, col_k] @ weight^T[col_k, out_ch]
    // f32_gemm: C[M,N] = A[M,K] @ B^T[N,K]
    // A = col[out_len, col_k], B = weight[out_ch, col_k]
    // C[out_len, out_ch] = col @ weight^T -- correct!
    let a_buf = gpu.upload_f32(&col);
    let b_buf = gpu.upload_f32(weight);
    let c_buf = gpu.alloc_buffer((out_len * out_ch * 4) as u64);

    gpu.gpu_f32_gemm(&a_buf, &b_buf, &c_buf, out_len as u32, col_k as u32, out_ch as u32);

    // Transpose C[out_len, out_ch] -> output[out_ch, out_len] and add bias
    let c_data = gpu.read_f32(&c_buf, out_len * out_ch);
    let mut out_data = vec![0.0f32; out_ch * out_len];
    if !bias.is_empty() {
        for ot in 0..out_len {
            let gemm_row = ot * out_ch;
            for oc in 0..out_ch {
                out_data[oc * out_len + ot] = c_data[gemm_row + oc] + bias[oc];
            }
        }
    } else {
        for ot in 0..out_len {
            let gemm_row = ot * out_ch;
            for oc in 0..out_ch {
                out_data[oc * out_len + ot] = c_data[gemm_row + oc];
            }
        }
    }

    Tensor3D {
        data: out_data,
        d0: 1,
        d1: out_ch,
        d2: out_len,
    }
}

#[allow(dead_code)]
/// GPU-accelerated causal_conv1d.
fn causal_conv1d_gpu(
    input: &Tensor3D,
    weight: &[f32],
    bias: &[f32],
    out_ch: usize,
    in_ch_per_group: usize,
    kernel_size: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
    gpu: &GpuContext,
) -> Tensor3D {
    // Only GPU-accelerate groups=1 cases (standard conv, not depthwise)
    if groups != 1 {
        return causal_conv1d(input, weight, bias, out_ch, in_ch_per_group, kernel_size, stride, dilation, groups);
    }

    let effective_ks = (kernel_size - 1) * dilation + 1;
    let padding = effective_ks - stride;

    let length = input.d2;
    let padding_total = padding;
    let n_frames_f = (length as f64 - kernel_size as f64 + padding_total as f64)
        / stride as f64
        + 1.0;
    let ideal_length =
        ((n_frames_f.ceil() as usize) - 1) * stride + (kernel_size - padding_total);
    let extra_padding = if ideal_length > length {
        ideal_length - length
    } else {
        0
    };

    let padded = pad1d_zeros(input, padding, extra_padding);

    if kernel_size == 1 {
        conv1d_pointwise_gpu(&padded, weight, bias, out_ch, in_ch_per_group, gpu)
    } else {
        conv1d_gpu(&padded, weight, bias, out_ch, in_ch_per_group, kernel_size, stride, dilation, gpu)
    }
}

/// Conv1d: standard convolution. No padding applied here.
/// input: [batch, in_ch, length]
/// weight: [out_ch, in_ch_per_group, kernel_size] stored flat
/// bias: [out_ch] or empty
/// groups: number of groups (1 for normal, in_ch for depthwise)
///
/// Uses im2col + Apple Accelerate cblas_sgemm for groups=1 (standard conv),
/// and optimized loops for depthwise conv (groups=channels).
fn conv1d(
    input: &Tensor3D,
    weight: &[f32],
    bias: &[f32],
    out_ch: usize,
    in_ch_per_group: usize,
    kernel_size: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
) -> Tensor3D {
    let batch = input.d0;
    let in_ch = input.d1;
    let in_len = input.d2;

    let effective_ks = (kernel_size - 1) * dilation + 1;
    assert!(
        in_len >= effective_ks,
        "conv1d: input length {} < effective kernel size {}",
        in_len,
        effective_ks
    );
    let out_len = (in_len - effective_ks) / stride + 1;

    let mut output = Tensor3D::zeros(batch, out_ch, out_len);

    let in_ch_per_group_check = in_ch / groups;
    assert_eq!(
        in_ch_per_group, in_ch_per_group_check,
        "in_ch_per_group mismatch"
    );
    let out_ch_per_group = out_ch / groups;

    for b in 0..batch {
        if groups == 1 && kernel_size == 1 {
            // Pointwise conv (kernel_size=1): direct GEMM, no im2col needed.
            // input[b]: [in_ch, in_len], weight: [out_ch, in_ch]
            // output[b]: [out_ch, out_len] = weight @ input[b]
            // weight is [out_ch, in_ch] row-major (kernel_size=1, so stride in weight = in_ch)
            // input[b] is [in_ch, in_len] row-major
            // We want output[out_ch, out_len] = weight[out_ch, in_ch] * input_b[in_ch, out_len]
            let input_offset = b * in_ch * in_len;
            let output_offset = b * out_ch * out_len;
            unsafe {
                cblas_sgemm(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,  // weight: [out_ch, in_ch]
                    CBLAS_NO_TRANS,  // input_b: [in_ch, out_len]
                    out_ch as i32,   // M = out_ch
                    out_len as i32,  // N = out_len
                    in_ch as i32,    // K = in_ch
                    1.0,
                    weight.as_ptr(),
                    in_ch as i32,    // lda = in_ch
                    input.data[input_offset..].as_ptr(),
                    in_len as i32,   // ldb = in_len (stride of input row = full length, but stride=1 so out_len=in_len)
                    0.0,
                    output.data[output_offset..].as_mut_ptr(),
                    out_len as i32,  // ldc = out_len
                );
            }
            // Add bias
            if !bias.is_empty() {
                for oc in 0..out_ch {
                    let bias_val = bias[oc];
                    let row_start = output_offset + oc * out_len;
                    for ot in 0..out_len {
                        output.data[row_start + ot] += bias_val;
                    }
                }
            }
        } else if groups == 1 {
            // Standard conv (groups=1, kernel_size > 1): im2col + GEMM
            // Build im2col matrix: [out_len, in_ch_per_group * kernel_size]
            let col_k = in_ch_per_group * kernel_size;
            let mut col = vec![0.0f32; out_len * col_k];

            let input_offset = b * in_ch * in_len;
            for ot in 0..out_len {
                let row_offset = ot * col_k;
                for ic in 0..in_ch_per_group {
                    let input_ch_offset = input_offset + ic * in_len;
                    let col_ic_offset = row_offset + ic * kernel_size;
                    for k in 0..kernel_size {
                        let it = ot * stride + k * dilation;
                        col[col_ic_offset + k] = input.data[input_ch_offset + it];
                    }
                }
            }

            // GEMM: output_gemm[out_len, out_ch] = col[out_len, col_k] * weight^T[col_k, out_ch]
            // weight is [out_ch, col_k] row-major, so weight^T is accessed via CblasTrans.
            let mut gemm_out = vec![0.0f32; out_len * out_ch];
            unsafe {
                cblas_sgemm(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,   // col: [out_len, col_k]
                    CBLAS_TRANS,      // weight^T: we pass weight [out_ch, col_k] with Trans
                    out_len as i32,   // M = out_len
                    out_ch as i32,    // N = out_ch
                    col_k as i32,     // K = col_k
                    1.0,
                    col.as_ptr(),
                    col_k as i32,     // lda = col_k
                    weight.as_ptr(),
                    col_k as i32,     // ldb = col_k (row stride of weight)
                    0.0,
                    gemm_out.as_mut_ptr(),
                    out_ch as i32,    // ldc = out_ch
                );
            }

            // Transpose gemm_out[out_len, out_ch] -> output[b, out_ch, out_len] and add bias
            let out_b_offset = b * out_ch * out_len;
            if !bias.is_empty() {
                for ot in 0..out_len {
                    let gemm_row = ot * out_ch;
                    for oc in 0..out_ch {
                        output.data[out_b_offset + oc * out_len + ot] =
                            gemm_out[gemm_row + oc] + bias[oc];
                    }
                }
            } else {
                for ot in 0..out_len {
                    let gemm_row = ot * out_ch;
                    for oc in 0..out_ch {
                        output.data[out_b_offset + oc * out_len + ot] = gemm_out[gemm_row + oc];
                    }
                }
            }
        } else if in_ch_per_group == 1 {
            // Depthwise conv (groups=channels, in_ch_per_group=1):
            // Each output channel is independent — dot product of kernel with input patch.
            let input_offset = b * in_ch * in_len;
            let out_b_offset = b * out_ch * out_len;
            for g in 0..groups {
                let oc = g; // out_ch_per_group == 1 for depthwise
                let bias_val = if bias.is_empty() { 0.0 } else { bias[oc] };
                let w_offset = oc * kernel_size; // weight: [out_ch, 1, kernel_size]
                let in_ch_offset = input_offset + g * in_len;
                let out_ch_offset = out_b_offset + oc * out_len;

                if dilation == 1 {
                    // Contiguous kernel — can use tight loop
                    for ot in 0..out_len {
                        let it_start = ot * stride;
                        let mut sum = bias_val;
                        for k in 0..kernel_size {
                            sum += input.data[in_ch_offset + it_start + k]
                                * weight[w_offset + k];
                        }
                        output.data[out_ch_offset + ot] = sum;
                    }
                } else {
                    for ot in 0..out_len {
                        let mut sum = bias_val;
                        for k in 0..kernel_size {
                            let it = ot * stride + k * dilation;
                            sum += input.data[in_ch_offset + it] * weight[w_offset + k];
                        }
                        output.data[out_ch_offset + ot] = sum;
                    }
                }
            }
        } else {
            // General grouped conv (1 < groups < channels): one GEMM per group
            let col_k = in_ch_per_group * kernel_size;

            for g in 0..groups {
                // Build im2col for this group
                let mut col = vec![0.0f32; out_len * col_k];
                let input_offset = b * in_ch * in_len;

                for ot in 0..out_len {
                    let row_offset = ot * col_k;
                    for ic in 0..in_ch_per_group {
                        let global_ic = g * in_ch_per_group + ic;
                        let input_ch_offset = input_offset + global_ic * in_len;
                        let col_ic_offset = row_offset + ic * kernel_size;
                        for k in 0..kernel_size {
                            let it = ot * stride + k * dilation;
                            col[col_ic_offset + k] = input.data[input_ch_offset + it];
                        }
                    }
                }

                // Weight for this group: rows [g*out_ch_per_group .. (g+1)*out_ch_per_group]
                // Each row has col_k elements.
                let w_group_offset = g * out_ch_per_group * col_k;

                let mut gemm_out = vec![0.0f32; out_len * out_ch_per_group];
                unsafe {
                    cblas_sgemm(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        CBLAS_TRANS,
                        out_len as i32,
                        out_ch_per_group as i32,
                        col_k as i32,
                        1.0,
                        col.as_ptr(),
                        col_k as i32,
                        weight[w_group_offset..].as_ptr(),
                        col_k as i32,
                        0.0,
                        gemm_out.as_mut_ptr(),
                        out_ch_per_group as i32,
                    );
                }

                // Transpose and add bias
                let out_b_offset = b * out_ch * out_len;
                for ot in 0..out_len {
                    let gemm_row = ot * out_ch_per_group;
                    for oc in 0..out_ch_per_group {
                        let global_oc = g * out_ch_per_group + oc;
                        let bias_val = if bias.is_empty() { 0.0 } else { bias[global_oc] };
                        output.data[out_b_offset + global_oc * out_len + ot] =
                            gemm_out[gemm_row + oc] + bias_val;
                    }
                }
            }
        }
    }
    output
}

/// ConvTranspose1d: transposed convolution.
/// input: [batch, in_ch, in_len]
/// weight: [in_ch, out_ch_per_group, kernel_size] stored flat
/// bias: [out_ch]
/// stride, dilation, groups
fn conv_transpose1d(
    input: &Tensor3D,
    weight: &[f32],
    bias: &[f32],
    in_ch: usize,
    out_ch: usize,
    kernel_size: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
) -> Tensor3D {
    let batch = input.d0;
    assert_eq!(input.d1, in_ch);
    let in_len = input.d2;

    // Output length for ConvTranspose1d (no padding):
    // out_len = (in_len - 1) * stride + dilation * (kernel_size - 1) + 1
    let out_len = (in_len - 1) * stride + dilation * (kernel_size - 1) + 1;

    let out_ch_per_group = out_ch / groups;
    let in_ch_per_group = in_ch / groups;

    let mut output = Tensor3D::zeros(batch, out_ch, out_len);

    for b in 0..batch {
        if groups == 1 {
            // Optimized path: GEMM + col2im
            // Weight layout: [in_ch, out_ch * kernel_size] row-major
            // GEMM: gemm_out = weight^T @ input_batch
            //   weight^T: [out_ch * kernel_size, in_ch]
            //   input_batch: [in_ch, in_len]
            //   gemm_out: [out_ch * kernel_size, in_len]
            let gemm_m = out_ch * kernel_size;
            let gemm_n = in_len;
            let gemm_k = in_ch;

            let input_offset = b * in_ch * in_len;
            let mut gemm_out = vec![0.0f32; gemm_m * gemm_n];

            unsafe {
                cblas_sgemm(
                    CBLAS_ROW_MAJOR,
                    CBLAS_TRANS,       // weight: [in_ch, out_ch*ks] stored, transposed to [out_ch*ks, in_ch]
                    CBLAS_NO_TRANS,    // input_batch: [in_ch, in_len]
                    gemm_m as i32,    // M = out_ch * kernel_size
                    gemm_n as i32,    // N = in_len
                    gemm_k as i32,    // K = in_ch
                    1.0,
                    weight.as_ptr(),
                    gemm_m as i32,    // lda = out_ch * kernel_size (row stride of weight before transpose)
                    input.data[input_offset..].as_ptr(),
                    in_len as i32,    // ldb = in_len
                    0.0,
                    gemm_out.as_mut_ptr(),
                    gemm_n as i32,    // ldc = in_len
                );
            }

            // col2im: scatter gemm_out into output
            // gemm_out is [out_ch * kernel_size, in_len], viewed as [out_ch, kernel_size, in_len]
            // For each (oc, k, it): output[b, oc, it*stride + k*dilation] += gemm_out[oc*ks+k, it]
            let out_b_offset = b * out_ch * out_len;

            if out_ch * out_len >= 10_000 {
                // Parallel col2im + bias: each output channel is independent
                let out_slice = &mut output.data[out_b_offset..out_b_offset + out_ch * out_len];
                out_slice.par_chunks_mut(out_len).enumerate().for_each(|(oc, out_chunk)| {
                    let gemm_oc_offset = oc * kernel_size * in_len;
                    if dilation == 1 {
                        for k in 0..kernel_size {
                            let gemm_row_offset = gemm_oc_offset + k * in_len;
                            for it in 0..in_len {
                                let ot = it * stride + k;
                                out_chunk[ot] += gemm_out[gemm_row_offset + it];
                            }
                        }
                    } else {
                        for k in 0..kernel_size {
                            let gemm_row_offset = gemm_oc_offset + k * in_len;
                            for it in 0..in_len {
                                let ot = it * stride + k * dilation;
                                out_chunk[ot] += gemm_out[gemm_row_offset + it];
                            }
                        }
                    }
                    // Fuse bias addition into the same parallel pass
                    if !bias.is_empty() {
                        let bias_val = bias[oc];
                        for ot in 0..out_chunk.len() {
                            out_chunk[ot] += bias_val;
                        }
                    }
                });
            } else {
                if dilation == 1 {
                    // Fast path for dilation=1 (all current call sites)
                    for oc in 0..out_ch {
                        let out_ch_offset = out_b_offset + oc * out_len;
                        let gemm_oc_offset = oc * kernel_size * in_len;
                        for k in 0..kernel_size {
                            let gemm_row_offset = gemm_oc_offset + k * in_len;
                            for it in 0..in_len {
                                let ot = it * stride + k;
                                output.data[out_ch_offset + ot] += gemm_out[gemm_row_offset + it];
                            }
                        }
                    }
                } else {
                    for oc in 0..out_ch {
                        let out_ch_offset = out_b_offset + oc * out_len;
                        let gemm_oc_offset = oc * kernel_size * in_len;
                        for k in 0..kernel_size {
                            let gemm_row_offset = gemm_oc_offset + k * in_len;
                            for it in 0..in_len {
                                let ot = it * stride + k * dilation;
                                output.data[out_ch_offset + ot] += gemm_out[gemm_row_offset + it];
                            }
                        }
                    }
                }

                // Add bias
                if !bias.is_empty() {
                    for oc in 0..out_ch {
                        let bias_val = bias[oc];
                        let out_ch_offset = out_b_offset + oc * out_len;
                        for ot in 0..out_len {
                            output.data[out_ch_offset + ot] += bias_val;
                        }
                    }
                }
            }
        } else if in_ch_per_group == 1 && out_ch_per_group == 1 {
            // Depthwise transpose conv (groups=channels): each channel independent
            let input_offset = b * in_ch * in_len;
            let out_b_offset = b * out_ch * out_len;
            for g in 0..groups {
                let ic = g;
                let oc = g;
                let bias_val = if bias.is_empty() { 0.0 } else { bias[oc] };
                let w_offset = ic * kernel_size; // weight: [in_ch, 1, kernel_size]
                let in_ch_offset = input_offset + ic * in_len;
                let out_ch_offset = out_b_offset + oc * out_len;

                // Initialize bias
                for ot in 0..out_len {
                    output.data[out_ch_offset + ot] = bias_val;
                }

                // Scatter
                for it in 0..in_len {
                    let x_val = input.data[in_ch_offset + it];
                    if x_val == 0.0 {
                        continue;
                    }
                    for k in 0..kernel_size {
                        let ot = it * stride + k * dilation;
                        output.data[out_ch_offset + ot] += x_val * weight[w_offset + k];
                    }
                }
            }
        } else {
            // General grouped transpose conv: one GEMM per group
            for g in 0..groups {
                let gemm_m = out_ch_per_group * kernel_size;
                let gemm_n = in_len;
                let gemm_k = in_ch_per_group;

                // Weight for this group: rows [g*in_ch_per_group .. (g+1)*in_ch_per_group]
                // Weight layout: [in_ch, out_ch_per_group, kernel_size]
                // For group g: weight slice starts at g * in_ch_per_group * out_ch_per_group * kernel_size
                let w_group_offset = g * in_ch_per_group * out_ch_per_group * kernel_size;

                // Input for this group: channels [g*in_ch_per_group .. (g+1)*in_ch_per_group]
                let input_group_offset = b * in_ch * in_len + g * in_ch_per_group * in_len;

                let mut gemm_out = vec![0.0f32; gemm_m * gemm_n];

                unsafe {
                    cblas_sgemm(
                        CBLAS_ROW_MAJOR,
                        CBLAS_TRANS,
                        CBLAS_NO_TRANS,
                        gemm_m as i32,
                        gemm_n as i32,
                        gemm_k as i32,
                        1.0,
                        weight[w_group_offset..].as_ptr(),
                        gemm_m as i32,
                        input.data[input_group_offset..].as_ptr(),
                        in_len as i32,
                        0.0,
                        gemm_out.as_mut_ptr(),
                        gemm_n as i32,
                    );
                }

                // col2im scatter for this group
                let out_b_offset = b * out_ch * out_len;
                for oc in 0..out_ch_per_group {
                    let global_oc = g * out_ch_per_group + oc;
                    let out_ch_offset = out_b_offset + global_oc * out_len;
                    let gemm_oc_offset = oc * kernel_size * in_len;
                    for k in 0..kernel_size {
                        let gemm_row_offset = gemm_oc_offset + k * in_len;
                        for it in 0..in_len {
                            let ot = it * stride + k * dilation;
                            output.data[out_ch_offset + ot] += gemm_out[gemm_row_offset + it];
                        }
                    }
                }

                // Add bias for this group
                if !bias.is_empty() {
                    for oc in 0..out_ch_per_group {
                        let global_oc = g * out_ch_per_group + oc;
                        let bias_val = bias[global_oc];
                        let out_ch_offset = out_b_offset + global_oc * out_len;
                        for ot in 0..out_len {
                            output.data[out_ch_offset + ot] += bias_val;
                        }
                    }
                }
            }
        }
    }
    output
}

/// Pad a Tensor3D along the last dimension with zeros on left and right.
fn pad1d_zeros(x: &Tensor3D, pad_left: usize, pad_right: usize) -> Tensor3D {
    let new_len = x.d2 + pad_left + pad_right;
    let mut out = Tensor3D::zeros(x.d0, x.d1, new_len);
    // Fast path: copy each channel's contiguous slice
    for b in 0..x.d0 {
        for c in 0..x.d1 {
            let src_start = (b * x.d1 + c) * x.d2;
            let dst_start = (b * x.d1 + c) * new_len + pad_left;
            out.data[dst_start..dst_start + x.d2]
                .copy_from_slice(&x.data[src_start..src_start + x.d2]);
        }
    }
    out
}

/// Unpad (trim) a Tensor3D along the last dimension.
fn unpad1d(x: &Tensor3D, pad_left: usize, pad_right: usize) -> Tensor3D {
    let new_len = x.d2 - pad_left - pad_right;
    let mut out = Tensor3D::zeros(x.d0, x.d1, new_len);
    // Fast path: copy each channel's contiguous slice
    for b in 0..x.d0 {
        for c in 0..x.d1 {
            let src_start = (b * x.d1 + c) * x.d2 + pad_left;
            let dst_start = (b * x.d1 + c) * new_len;
            out.data[dst_start..dst_start + new_len]
                .copy_from_slice(&x.data[src_start..src_start + new_len]);
        }
    }
    out
}

/// CausalConv1d forward: pad on left, then conv1d.
/// Matches CausalConvNet in modded_dac.py.
fn causal_conv1d(
    input: &Tensor3D,
    weight: &[f32],
    bias: &[f32],
    out_ch: usize,
    in_ch_per_group: usize,
    kernel_size: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
) -> Tensor3D {
    let effective_ks = (kernel_size - 1) * dilation + 1;
    let padding = effective_ks - stride;

    // get_extra_padding_for_conv1d
    let length = input.d2;
    let padding_total = padding;
    let n_frames_f = (length as f64 - kernel_size as f64 + padding_total as f64)
        / stride as f64
        + 1.0;
    let ideal_length =
        ((n_frames_f.ceil() as usize) - 1) * stride + (kernel_size - padding_total);
    let extra_padding = if ideal_length > length {
        ideal_length - length
    } else {
        0
    };

    // Fast path for pointwise (k=1): no padding needed, direct GEMM
    if groups == 1 && kernel_size == 1 && stride == 1 && input.d0 == 1 {
        let in_ch = input.d1;
        let in_len = input.d2;
        // weight: [out_ch, in_ch * 1] = [out_ch, in_ch]
        // output[out_ch, in_len] = weight[out_ch, in_ch] @ input[in_ch, in_len]
        let mut output = Tensor3D::zeros(1, out_ch, in_len);
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,  // weight: [out_ch, in_ch]
                CBLAS_NO_TRANS,  // input: [in_ch, in_len]
                out_ch as i32,   // M = out_ch
                in_len as i32,   // N = in_len
                in_ch as i32,    // K = in_ch
                1.0,
                weight.as_ptr(),
                in_ch as i32,    // lda = in_ch
                input.data.as_ptr(),
                in_len as i32,   // ldb = in_len
                0.0,
                output.data.as_mut_ptr(),
                in_len as i32,   // ldc = in_len
            );
        }
        // Add bias (parallel when large enough)
        if !bias.is_empty() {
            if out_ch * in_len >= 10_000 {
                output.data.par_chunks_mut(in_len).enumerate().for_each(|(oc, chunk)| {
                    let bias_val = bias[oc];
                    for ot in 0..chunk.len() {
                        chunk[ot] += bias_val;
                    }
                });
            } else {
                for oc in 0..out_ch {
                    let bias_val = bias[oc];
                    let row_start = oc * in_len;
                    for ot in 0..in_len {
                        output.data[row_start + ot] += bias_val;
                    }
                }
            }
        }
        return output;
    }

    // Fast path: groups=1, kernel_size>1, batch=1, stride=1
    // Uses kernel-slice decomposition: output = sum_{k} W_k @ input_shifted_k
    // Avoids the huge im2col matrix. Padded input created via fast memcpy.
    if groups == 1 && kernel_size > 1 && input.d0 == 1 && stride == 1 {
        let in_ch = input.d1;
        let in_len = input.d2;
        let pad_left = padding;
        let pad_right = extra_padding;
        let padded_len = in_len + pad_left + pad_right;
        let out_len = (padded_len - effective_ks) / stride + 1;

        // Build padded input via fast channel-wise memcpy
        let mut padded_data = vec![0.0f32; in_ch * padded_len];
        for ic in 0..in_ch {
            let src_start = ic * in_len;
            let dst_start = ic * padded_len + pad_left;
            padded_data[dst_start..dst_start + in_len]
                .copy_from_slice(&input.data[src_start..src_start + in_len]);
        }

        // Extract per-tap weight slices: W_k[out_ch, in_ch]
        let mut w_slices = vec![0.0f32; kernel_size * out_ch * in_ch];
        for k in 0..kernel_size {
            for oc in 0..out_ch {
                for ic in 0..in_ch {
                    w_slices[k * out_ch * in_ch + oc * in_ch + ic] =
                        weight[oc * in_ch * kernel_size + ic * kernel_size + k];
                }
            }
        }

        // Accumulate: output[out_ch, out_len] = sum_{k} W_k @ shifted_input
        let mut output = Tensor3D::zeros(1, out_ch, out_len);

        for k in 0..kernel_size {
            let shift = k * dilation;
            let beta = if k == 0 { 0.0f32 } else { 1.0f32 };
            unsafe {
                cblas_sgemm(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_NO_TRANS,
                    out_ch as i32,
                    out_len as i32,
                    in_ch as i32,
                    1.0,
                    w_slices[k * out_ch * in_ch..].as_ptr(),
                    in_ch as i32,
                    padded_data[shift..].as_ptr(),
                    padded_len as i32,
                    beta,
                    output.data.as_mut_ptr(),
                    out_len as i32,
                );
            }
        }

        // Add bias (parallel when large enough)
        if !bias.is_empty() {
            if out_ch * out_len >= 10_000 {
                output.data.par_chunks_mut(out_len).enumerate().for_each(|(oc, chunk)| {
                    let bias_val = bias[oc];
                    for ot in 0..chunk.len() {
                        chunk[ot] += bias_val;
                    }
                });
            } else {
                for oc in 0..out_ch {
                    let bias_val = bias[oc];
                    let row_start = oc * out_len;
                    for ot in 0..out_len {
                        output.data[row_start + ot] += bias_val;
                    }
                }
            }
        }

        return output;
    }

    let padded = pad1d_zeros(input, padding, extra_padding);

    conv1d(
        &padded,
        weight,
        bias,
        out_ch,
        in_ch_per_group,
        kernel_size,
        stride,
        dilation,
        groups,
    )
}

/// CausalConvTranspose1d forward: transpose conv then unpad.
/// Matches CausalTransConvNet in modded_dac.py:
///   pad = kernel_size - stride
///   padding_right = math.ceil(pad)  # = pad (always integer)
///   padding_left = pad - padding_right  # = 0
fn causal_conv_transpose1d(
    input: &Tensor3D,
    weight: &[f32],
    bias: &[f32],
    in_ch: usize,
    out_ch: usize,
    kernel_size: usize,
    stride: usize,
) -> Tensor3D {
    let x = conv_transpose1d(input, weight, bias, in_ch, out_ch, kernel_size, stride, 1, 1);
    let pad = kernel_size - stride;
    // Python: padding_right = math.ceil(pad) = pad, padding_left = 0
    let padding_right = pad;
    let padding_left = 0;
    unpad1d(&x, padding_left, padding_right)
}

/// Tanh activation applied element-wise.
fn tanh_activation(x: &Tensor3D) -> Tensor3D {
    let mut out = x.clone();
    for v in out.data.iter_mut() {
        *v = v.tanh();
    }
    out
}

/// Add two Tensor3D element-wise (same shape).
fn tensor_add(a: &Tensor3D, b: &Tensor3D) -> Tensor3D {
    assert_eq!(a.data.len(), b.data.len(), "tensor_add: shape mismatch");
    let mut out = a.clone();
    if out.data.len() >= 10_000 {
        out.data.par_iter_mut().zip(b.data.par_iter()).for_each(|(o, &bv)| {
            *o += bv;
        });
    } else {
        for i in 0..out.data.len() {
            out.data[i] += b.data[i];
        }
    }
    out
}

#[allow(dead_code)]
/// Add b into a in-place, consuming a.
fn tensor_add_inplace(mut a: Tensor3D, b: &Tensor3D) -> Tensor3D {
    assert_eq!(a.data.len(), b.data.len(), "tensor_add_inplace: shape mismatch");
    if a.data.len() >= 10_000 {
        a.data.par_iter_mut().zip(b.data.par_iter()).for_each(|(av, &bv)| {
            *av += bv;
        });
    } else {
        for i in 0..a.data.len() {
            a.data[i] += b.data[i];
        }
    }
    a
}

// --- DAC Decoder building blocks ---

/// ResidualUnit: Snake -> Conv(k=7, dilation) -> Snake -> Conv(k=1)
/// then add residual. Uses causal convolutions.
fn residual_unit(
    input: &Tensor3D,
    codec: &CodecBin,
    prefix: &str,
    dim: usize,
    dilation: usize,
) -> Tensor3D {
    // block.0 = Snake1d(dim)
    let alpha0 = codec.load_1d(&format!("{}.block.0.alpha", prefix));
    let x = snake_activation_fast(input, &alpha0);

    // block.1 = CausalWNConv1d(dim, dim, kernel_size=7, dilation=dilation)
    let (w1, _, _, _) = codec.load_3d(&format!("{}.block.1.conv.weight", prefix));
    let b1 = codec.load_1d(&format!("{}.block.1.conv.bias", prefix));
    let x = causal_conv1d(&x, &w1, &b1, dim, dim, 7, 1, dilation, 1);

    // block.2 = Snake1d(dim)
    let alpha2 = codec.load_1d(&format!("{}.block.2.alpha", prefix));
    let x = snake_activation_fast(&x, &alpha2);

    // block.3 = CausalWNConv1d(dim, dim, kernel_size=1)
    let (w3, _, _, _) = codec.load_3d(&format!("{}.block.3.conv.weight", prefix));
    let b3 = codec.load_1d(&format!("{}.block.3.conv.bias", prefix));
    let y = causal_conv1d(&x, &w3, &b3, dim, dim, 1, 1, 1, 1);

    // Residual: trim input if needed
    let pad = input.d2 as isize - y.d2 as isize;
    let residual = if pad > 0 {
        // Causal: trim from the end
        unpad1d(input, 0, pad as usize)
    } else {
        input.clone()
    };

    tensor_add(&residual, &y)
}

/// DecoderBlock: Snake -> ConvTranspose1d -> ResidualUnit x3
fn decoder_block(
    input: &Tensor3D,
    codec: &CodecBin,
    prefix: &str,
    input_dim: usize,
    output_dim: usize,
    stride: usize,
) -> Tensor3D {
    // block.0 = Snake1d(input_dim)
    let alpha = codec.load_1d(&format!("{}.block.0.alpha", prefix));
    let x = snake_activation_fast(input, &alpha);

    // block.1 = CausalWNConvTranspose1d(input_dim, output_dim, kernel_size=2*stride, stride=stride)
    let kernel_size = 2 * stride;
    let (w, _, _, _) = codec.load_3d(&format!("{}.block.1.conv.weight", prefix));
    let b = codec.load_1d(&format!("{}.block.1.conv.bias", prefix));
    let x = causal_conv_transpose1d(&x, &w, &b, input_dim, output_dim, kernel_size, stride);

    // block.2 = ResidualUnit(output_dim, dilation=1)
    let x = residual_unit(&x, codec, &format!("{}.block.2", prefix), output_dim, 1);

    // block.3 = ResidualUnit(output_dim, dilation=3)
    let x = residual_unit(&x, codec, &format!("{}.block.3", prefix), output_dim, 3);

    // block.4 = ResidualUnit(output_dim, dilation=9)
    residual_unit(&x, codec, &format!("{}.block.4", prefix), output_dim, 9)
}

/// GPU-accelerated ResidualUnit.
fn residual_unit_gpu(
    input: &Tensor3D,
    codec: &CodecBin,
    prefix: &str,
    dim: usize,
    dilation: usize,
    gpu: &GpuContext,
) -> Tensor3D {
    let alpha0 = codec.load_1d(&format!("{}.block.0.alpha", prefix));
    let x = snake_activation_gpu(input, &alpha0, gpu);

    let (w1, _, _, _) = codec.load_3d(&format!("{}.block.1.conv.weight", prefix));
    let b1 = codec.load_1d(&format!("{}.block.1.conv.bias", prefix));
    let x = causal_conv1d(&x, &w1, &b1, dim, dim, 7, 1, dilation, 1);

    let alpha2 = codec.load_1d(&format!("{}.block.2.alpha", prefix));
    let x = snake_activation_gpu(&x, &alpha2, gpu);

    let (w3, _, _, _) = codec.load_3d(&format!("{}.block.3.conv.weight", prefix));
    let b3 = codec.load_1d(&format!("{}.block.3.conv.bias", prefix));
    let mut y = causal_conv1d(&x, &w3, &b3, dim, dim, 1, 1, 1, 1);

    // Residual: add input into y in-place
    let pad = input.d2 as isize - y.d2 as isize;
    if pad > 0 {
        for c in 0..y.d1 {
            let y_start = c * y.d2;
            let x_start = c * input.d2;
            for t in 0..y.d2 {
                y.data[y_start + t] += input.data[x_start + t];
            }
        }
    } else {
        for i in 0..y.data.len() {
            y.data[i] += input.data[i];
        }
    }
    y
}

/// GPU-accelerated DecoderBlock.
fn decoder_block_gpu(
    input: &Tensor3D,
    codec: &CodecBin,
    prefix: &str,
    input_dim: usize,
    output_dim: usize,
    stride: usize,
    gpu: &GpuContext,
) -> Tensor3D {
    let alpha = codec.load_1d(&format!("{}.block.0.alpha", prefix));
    let x = snake_activation_gpu(input, &alpha, gpu);

    let kernel_size = 2 * stride;
    let (w, _, _, _) = codec.load_3d(&format!("{}.block.1.conv.weight", prefix));
    let b = codec.load_1d(&format!("{}.block.1.conv.bias", prefix));
    let x = causal_conv_transpose1d(&x, &w, &b, input_dim, output_dim, kernel_size, stride);

    let x = residual_unit_gpu(&x, codec, &format!("{}.block.2", prefix), output_dim, 1, gpu);
    let x = residual_unit_gpu(&x, codec, &format!("{}.block.3", prefix), output_dim, 3, gpu);
    residual_unit_gpu(&x, codec, &format!("{}.block.4", prefix), output_dim, 9, gpu)
}

/// Layer norm (channels last): x is [batch, length, channels]
/// normalized across channels dimension (last dim)
fn layer_norm_1d(x: &[f32], channels: usize, weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() / channels;
    let mut out = vec![0.0f32; x.len()];
    for i in 0..n {
        let start = i * channels;
        let slice = &x[start..start + channels];
        let mean: f32 = slice.iter().sum::<f32>() / channels as f32;
        let var: f32 = slice.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / channels as f32;
        let inv_std = 1.0 / (var + eps).sqrt();
        for c in 0..channels {
            out[start + c] = (slice[c] - mean) * inv_std * weight[c] + bias[c];
        }
    }
    out
}

/// GELU activation (exact)
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + ((2.0f32 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

/// ConvNeXt block for the quantizer upsample path.
/// x: [batch, channels, length]
/// dwconv -> permute -> layernorm -> pwconv1 -> GELU -> pwconv2 -> gamma -> permute -> residual
fn convnext_block(
    input: &Tensor3D,
    codec: &CodecBin,
    prefix: &str,
    dim: usize,
) -> Tensor3D {
    // dwconv: CausalConvNet(dim, dim, kernel_size=7, groups=dim)
    let (dw_w, _, _, _) = codec.load_3d(&format!("{}.dwconv.conv.weight", prefix));
    let dw_b = codec.load_1d(&format!("{}.dwconv.conv.bias", prefix));
    // depthwise: groups=dim, in_ch_per_group=1
    let x = causal_conv1d(input, &dw_w, &dw_b, dim, 1, 7, 1, 1, dim);

    // Permute to (N, L, C) and apply LayerNorm
    // x is [batch, dim, length]
    let batch = x.d0;
    let length = x.d2;
    let norm_w = codec.load_1d(&format!("{}.norm.weight", prefix));
    let norm_b = codec.load_1d(&format!("{}.norm.bias", prefix));

    // Transpose to [batch * length, dim] for layer norm
    let mut transposed = vec![0.0f32; batch * length * dim];
    for b in 0..batch {
        for t in 0..length {
            for c in 0..dim {
                transposed[(b * length + t) * dim + c] = x.get(b, c, t);
            }
        }
    }
    let normed = layer_norm_1d(&transposed, dim, &norm_w, &norm_b, 1e-6);

    // pwconv1: Linear(dim, 4*dim) with bias
    let mlp_dim = 4 * dim;
    let (pw1_w, _, _) = codec.load_2d(&format!("{}.pwconv1.weight", prefix));
    let pw1_b = codec.load_1d(&format!("{}.pwconv1.bias", prefix));
    // Linear: out = input @ weight.T + bias
    // normed is [batch*length, dim], pw1_w is [mlp_dim, dim]
    let bl = batch * length;
    let mut after_pw1 = vec![0.0f32; bl * mlp_dim];
    // GEMM: after_pw1[bl, mlp_dim] = normed[bl, dim] × pw1_w[mlp_dim, dim]^T
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,   // A = normed: [bl, dim]
            CBLAS_TRANS,      // B = pw1_w^T: [mlp_dim, dim] transposed
            bl as i32,        // M = bl
            mlp_dim as i32,   // N = mlp_dim
            dim as i32,       // K = dim
            1.0,
            normed.as_ptr(),
            dim as i32,       // lda = dim
            pw1_w.as_ptr(),
            dim as i32,       // ldb = dim (row stride of pw1_w before transpose)
            0.0,
            after_pw1.as_mut_ptr(),
            mlp_dim as i32,   // ldc = mlp_dim
        );
    }
    // Add bias + GELU (element-wise)
    for i in 0..bl {
        for o in 0..mlp_dim {
            after_pw1[i * mlp_dim + o] = gelu(after_pw1[i * mlp_dim + o] + pw1_b[o]);
        }
    }

    // pwconv2: Linear(4*dim, dim) with bias
    let (pw2_w, _, _) = codec.load_2d(&format!("{}.pwconv2.weight", prefix));
    let pw2_b = codec.load_1d(&format!("{}.pwconv2.bias", prefix));
    let mut after_pw2 = vec![0.0f32; bl * dim];
    // GEMM: after_pw2[bl, dim] = after_pw1[bl, mlp_dim] × pw2_w[dim, mlp_dim]^T
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,   // A = after_pw1: [bl, mlp_dim]
            CBLAS_TRANS,      // B = pw2_w^T: [dim, mlp_dim] transposed
            bl as i32,        // M = bl
            dim as i32,       // N = dim
            mlp_dim as i32,   // K = mlp_dim
            1.0,
            after_pw1.as_ptr(),
            mlp_dim as i32,   // lda = mlp_dim
            pw2_w.as_ptr(),
            mlp_dim as i32,   // ldb = mlp_dim (row stride of pw2_w before transpose)
            0.0,
            after_pw2.as_mut_ptr(),
            dim as i32,       // ldc = dim
        );
    }
    // Add bias
    for i in 0..bl {
        for o in 0..dim {
            after_pw2[i * dim + o] += pw2_b[o];
        }
    }

    // Apply gamma (layer scale)
    let gamma = codec.load_1d(&format!("{}.gamma", prefix));
    for i in 0..bl {
        for c in 0..dim {
            after_pw2[i * dim + c] *= gamma[c];
        }
    }

    // Permute back to [batch, dim, length] and add residual
    let mut out = input.clone();
    for b in 0..batch {
        for t in 0..length {
            for c in 0..dim {
                let val = after_pw2[(b * length + t) * dim + c];
                let cur = out.get(b, c, t);
                out.set(b, c, t, cur + val);
            }
        }
    }
    out
}

/// Quantizer upsample: CausalTransConvNet -> ConvNeXtBlock (x2 stages)
fn quantizer_upsample(
    input: &Tensor3D,
    codec: &CodecBin,
    dim: usize,
) -> Tensor3D {
    // upsample.0: CausalTransConvNet(dim, dim, kernel_size=2, stride=2) + ConvNeXtBlock(dim)
    // upsample.1: CausalTransConvNet(dim, dim, kernel_size=2, stride=2) + ConvNeXtBlock(dim)
    // Note: these are NOT weight-normed (they come from rvq.py CausalTransConvNet, not CausalWNConvTranspose1d)
    // Actually checking the rvq.py code: downsample_factor=[2,2], upsample uses CausalTransConvNet (no weight_norm)
    let mut x = input.clone();
    for stage in 0..2 {
        let prefix = format!("quantizer.upsample.{}", stage);

        // CausalTransConvNet: conv.weight shape is [in_ch, out_ch, kernel_size]
        let (w, _, _, _) = codec.load_3d(&format!("{}.0.conv.weight", prefix));
        let b = codec.load_1d(&format!("{}.0.conv.bias", prefix));
        x = causal_conv_transpose1d(&x, &w, &b, dim, dim, 2, 2);

        // ConvNeXtBlock
        x = convnext_block(&x, codec, &format!("{}.1", prefix), dim);
    }
    x
}

/// Post-module: WindowLimitedTransformer
/// This is a transformer with causal windowed attention.
/// For the quantizer post_module, it has 8 layers, dim=1024, n_head=16, head_dim=64
fn quantizer_post_module_transformer(
    input: &Tensor3D,
    codec: &CodecBin,
    prefix: &str,
    dim: usize,
    n_head: usize,
    n_layers: usize,
) -> Tensor3D {
    let batch = input.d0;
    assert_eq!(batch, 1, "batch must be 1");
    let length = input.d2;
    let head_dim = dim / n_head;

    // Transpose input from [1, dim, length] to [length, dim]
    let mut x = Array2::<f32>::zeros((length, dim));
    for t in 0..length {
        for d in 0..dim {
            x[[t, d]] = input.get(0, d, t);
        }
    }

    // input_proj: Identity (since input_dim == dim == 1024)
    // (confirmed from config: input_dim=1024, dim=1024)

    // Precompute RoPE freqs
    let freqs = precompute_freqs_cis(length.max(1), head_dim, 10000.0);
    // Get freqs for positions 0..length
    let mut pos_freqs = Array3::<f32>::zeros((length, head_dim / 2, 2));
    for t in 0..length {
        for d in 0..head_dim / 2 {
            pos_freqs[[t, d, 0]] = freqs[[t, d, 0]];
            pos_freqs[[t, d, 1]] = freqs[[t, d, 1]];
        }
    }

    // Transformer layers
    for layer_idx in 0..n_layers {
        let lp = format!("{}.layers.{}", prefix, layer_idx);

        // Attention norm
        let attn_norm_w_data = codec.load_1d(&format!("{}.attention_norm.weight", lp));
        let attn_norm_w = Array1::from(attn_norm_w_data);
        let normed = rms_norm(
            &x,
            &attn_norm_w,
            1e-5,
        );

        // QKV projection
        let wqkv_data = codec.load_flat(&format!("{}.attention.wqkv.weight", lp));
        let wqkv = Array2::from_shape_vec(
            (wqkv_data.1[0], wqkv_data.1[1]),
            wqkv_data.0,
        )
        .unwrap();
        let qkv = linear(&normed, &wqkv);
        // Split: all heads same size (n_head == n_local_heads)
        let kv_size = n_head * head_dim;
        // q, k, v each [length, kv_size]
        let q_flat = qkv.slice(s![.., 0..kv_size]).to_owned();
        let k_flat = qkv.slice(s![.., kv_size..2 * kv_size]).to_owned();
        let v_flat = qkv.slice(s![.., 2 * kv_size..3 * kv_size]).to_owned();

        // Reshape to [length, n_head, head_dim]
        let q_3d = Array3::from_shape_vec(
            (length, n_head, head_dim),
            q_flat.into_raw_vec(),
        )
        .unwrap();
        let k_3d = Array3::from_shape_vec(
            (length, n_head, head_dim),
            k_flat.into_raw_vec(),
        )
        .unwrap();
        let v_3d = Array3::from_shape_vec(
            (length, n_head, head_dim),
            v_flat.into_raw_vec(),
        )
        .unwrap();

        // Apply RoPE
        let q_rot = apply_rotary_emb(&q_3d, &pos_freqs);
        let k_rot = apply_rotary_emb(&k_3d, &pos_freqs);

        // GQA windowed causal attention (window_size=128 from DAC config)
        let attn_out = gqa_windowed_causal_attention(&q_rot, &k_rot, &v_3d, n_head, n_head, head_dim, 128);

        // Output projection
        let wo_data = codec.load_flat(&format!("{}.attention.wo.weight", lp));
        let wo = Array2::from_shape_vec(
            (wo_data.1[0], wo_data.1[1]),
            wo_data.0,
        )
        .unwrap();
        let attn_projected = linear(&attn_out, &wo);

        // Attention layer scale + residual (in-place, no clone)
        let attn_ls = codec.load_1d(&format!("{}.attention_layer_scale.gamma", lp));
        for t in 0..length {
            for d in 0..dim {
                x[[t, d]] += attn_projected[[t, d]] * attn_ls[d];
            }
        }

        // FFN
        let ffn_norm_w_data = codec.load_1d(&format!("{}.ffn_norm.weight", lp));
        let ffn_norm_w = Array1::from(ffn_norm_w_data);
        let ffn_normed = rms_norm(&x, &ffn_norm_w, 1e-5);

        let w1_data = codec.load_flat(&format!("{}.feed_forward.w1.weight", lp));
        let w1 = Array2::from_shape_vec((w1_data.1[0], w1_data.1[1]), w1_data.0).unwrap();
        let w3_data = codec.load_flat(&format!("{}.feed_forward.w3.weight", lp));
        let w3 = Array2::from_shape_vec((w3_data.1[0], w3_data.1[1]), w3_data.0).unwrap();
        let w2_data = codec.load_flat(&format!("{}.feed_forward.w2.weight", lp));
        let w2 = Array2::from_shape_vec((w2_data.1[0], w2_data.1[1]), w2_data.0).unwrap();

        let mut h1 = linear(&ffn_normed, &w1);
        let h3 = linear(&ffn_normed, &w3);
        // Fused SiLU(h1) * h3, in-place into h1
        let h1_slice = h1.as_slice_mut().unwrap();
        let h3_slice = h3.as_slice().unwrap();
        for i in 0..h1_slice.len() {
            let v = h1_slice[i];
            h1_slice[i] = v * (1.0 / (1.0 + (-v).exp())) * h3_slice[i];
        }
        let ffn_out = linear(&h1, &w2);

        // FFN layer scale + residual (in-place, no clone)
        let ffn_ls = codec.load_1d(&format!("{}.ffn_layer_scale.gamma", lp));
        for t in 0..length {
            for d in 0..dim {
                x[[t, d]] += ffn_out[[t, d]] * ffn_ls[d];
            }
        }
    }

    // Final RMSNorm
    let final_norm_w_data = codec.load_1d(&format!("{}.norm.weight", prefix));
    let final_norm_w = Array1::from(final_norm_w_data);
    x = rms_norm(&x, &final_norm_w, 1e-5);

    // output_proj: Identity (input_dim == dim)

    // Transpose back to [1, dim, length]
    let mut out = Tensor3D::zeros(1, dim, length);
    for t in 0..length {
        for d in 0..dim {
            out.set(0, d, t, x[[t, d]]);
        }
    }
    out
}

/// Codebook embedding lookup for a single quantizer.
/// indices: [T] (time steps), codebook: [codebook_size, codebook_dim] flat
/// Returns: [1, codebook_dim, T]
fn codebook_lookup(indices: &[i64], codebook: &[f32], codebook_size: usize, codebook_dim: usize) -> Tensor3D {
    let t_len = indices.len();
    let mut out = Tensor3D::zeros(1, codebook_dim, t_len);
    for t in 0..t_len {
        let idx = indices[t] as usize;
        assert!(idx < codebook_size, "codebook index {} >= size {}", idx, codebook_size);
        for d in 0..codebook_dim {
            out.set(0, d, t, codebook[idx * codebook_dim + d]);
        }
    }
    out
}

/// Apply out_proj (Conv1d k=1) to codebook embeddings.
/// input: [1, codebook_dim, T]
/// weight: [out_dim, codebook_dim, 1], bias: [out_dim]
/// Returns: [1, out_dim, T]
fn out_proj_conv1d(input: &Tensor3D, weight: &[f32], bias: &[f32], out_dim: usize, in_dim: usize) -> Tensor3D {
    // Conv1d with kernel_size=1 is just a matrix multiply: out = weight @ input
    // weight: [out_dim, in_dim] row-major
    // input[0]: [in_dim, t_len] row-major
    // output[0]: [out_dim, t_len] row-major
    let t_len = input.d2;
    let mut out = Tensor3D::zeros(1, out_dim, t_len);

    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,  // weight: [out_dim, in_dim]
            CBLAS_NO_TRANS,  // input: [in_dim, t_len]
            out_dim as i32,  // M
            t_len as i32,    // N
            in_dim as i32,   // K
            1.0,
            weight.as_ptr(),
            in_dim as i32,   // lda
            input.data.as_ptr(),
            t_len as i32,    // ldb (input is [1, in_dim, t_len], so row stride = t_len)
            0.0,
            out.data.as_mut_ptr(),
            t_len as i32,    // ldc
        );
    }

    // Add bias
    if !bias.is_empty() {
        for o in 0..out_dim {
            let bias_val = bias[o];
            let row_start = o * t_len;
            for t in 0..t_len {
                out.data[row_start + t] += bias_val;
            }
        }
    }
    out
}

/// Write WAV file (PCM 16-bit, mono, 44100 Hz)
/// Writes to a .tmp file first, then atomically renames to avoid serving partial files.
fn write_wav(path: &PathBuf, samples: &[f32], sample_rate: u32) {
    use std::io::Write;
    let num_samples = samples.len();
    let data_size = num_samples * 2;
    let file_size = 36 + data_size;

    let tmp_path = path.with_extension("wav.tmp");
    let mut f = fs::File::create(&tmp_path).expect("cannot create wav file");
    f.write_all(b"RIFF").unwrap();
    f.write_all(&(file_size as u32).to_le_bytes()).unwrap();
    f.write_all(b"WAVE").unwrap();
    f.write_all(b"fmt ").unwrap();
    f.write_all(&16u32.to_le_bytes()).unwrap();
    f.write_all(&1u16.to_le_bytes()).unwrap(); // PCM
    f.write_all(&1u16.to_le_bytes()).unwrap(); // mono
    f.write_all(&sample_rate.to_le_bytes()).unwrap();
    f.write_all(&(sample_rate * 2).to_le_bytes()).unwrap(); // byte rate
    f.write_all(&2u16.to_le_bytes()).unwrap(); // block align
    f.write_all(&16u16.to_le_bytes()).unwrap(); // bits per sample
    f.write_all(b"data").unwrap();
    f.write_all(&(data_size as u32).to_le_bytes()).unwrap();

    for &s in samples {
        let clamped = s.max(-1.0).min(1.0);
        let i16_val = (clamped * 32767.0) as i16;
        f.write_all(&i16_val.to_le_bytes()).unwrap();
    }
    drop(f);
    fs::rename(&tmp_path, path).expect("cannot rename tmp wav to final path");
}

fn run_t6(export_dir: &PathBuf) {
    println!("=== T6: DAC Codec Decoder Verification ===\n");

    let start_total = Instant::now();

    // Load codec weights
    let codec = CodecBin::open(export_dir);

    // Load reference data
    let t6_dir = export_dir.join("t6");

    // Load input codes [1, 10, T]
    let codes_path = t6_dir.join("t6_codes.npy");
    let codes_raw = read_i64_npy(&codes_path);
    // Determine shape: should be [1, 10, T]
    // Read the npy to get shape info
    let codes_file = fs::File::open(&codes_path).unwrap();
    let codes_nd: ndarray::ArrayD<i64> =
        ndarray::ArrayD::<i64>::read_npy(BufReader::new(codes_file)).unwrap();
    let codes_shape: Vec<usize> = codes_nd.shape().to_vec();
    println!("Input codes shape: {:?}", codes_shape);
    assert_eq!(codes_shape.len(), 3);
    assert_eq!(codes_shape[0], 1);
    let n_codebooks = codes_shape[1];
    let t_len = codes_shape[2];
    println!("  n_codebooks={}, t_len={}", n_codebooks, t_len);

    // Load reference tensors
    let ref_pre_post = read_f32_npy(&t6_dir.join("t6_pre_post_module.npy"));
    let ref_post_post = read_f32_npy(&t6_dir.join("t6_post_post_module.npy"));
    let ref_post_upsample = read_f32_npy(&t6_dir.join("t6_post_quantizer_decode.npy"));
    let ref_post_initial_conv = read_f32_npy(&t6_dir.join("t6_post_decoder_initial_conv.npy"));
    let ref_post_block_0 = read_f32_npy(&t6_dir.join("t6_post_decoder_block_0.npy"));
    let ref_post_block_1 = read_f32_npy(&t6_dir.join("t6_post_decoder_block_1.npy"));
    let ref_post_block_2 = read_f32_npy(&t6_dir.join("t6_post_decoder_block_2.npy"));
    let ref_post_block_3 = read_f32_npy(&t6_dir.join("t6_post_decoder_block_3.npy"));
    let ref_audio = read_f32_npy(&t6_dir.join("t6_audio.npy"));

    println!("\nReference audio: {} samples", ref_audio.len());
    println!();

    // ===================================================================
    // Step 1: Codebook lookup + sum
    // ===================================================================
    println!("--- Step 1: Codebook lookup ---");
    let step1_start = Instant::now();

    // Semantic quantizer: 1 codebook, size=4096, dim=8
    let sem_cb = codec.load_flat("quantizer.semantic_quantizer.quantizers.0.codebook.weight");
    let sem_cb_data = sem_cb.0;
    let sem_codebook_size = 4096usize;
    let codebook_dim = 8usize;
    let out_dim = 1024usize;

    // Get semantic indices for codebook 0
    let sem_indices: Vec<i64> = (0..t_len)
        .map(|t| {
            let idx = codes_raw[0 * n_codebooks * t_len + 0 * t_len + t];
            idx.min((sem_codebook_size - 1) as i64)
        })
        .collect();

    let sem_embed = codebook_lookup(&sem_indices, &sem_cb_data, sem_codebook_size, codebook_dim);

    // Semantic out_proj
    let (sem_out_w, _, _, _) = codec.load_3d("quantizer.semantic_quantizer.quantizers.0.out_proj.weight");
    let sem_out_b = codec.load_1d("quantizer.semantic_quantizer.quantizers.0.out_proj.bias");
    let z_q_semantic = out_proj_conv1d(&sem_embed, &sem_out_w, &sem_out_b, out_dim, codebook_dim);

    // Residual quantizer: 9 codebooks, size=1024, dim=8
    let res_codebook_size = 1024usize;
    let mut z_q_residual = Tensor3D::zeros(1, out_dim, t_len);

    for cb in 0..9 {
        let cb_name = format!("quantizer.quantizer.quantizers.{}.codebook.weight", cb);
        let cb_data = codec.load_flat(&cb_name).0;

        let indices: Vec<i64> = (0..t_len)
            .map(|t| {
                let idx = codes_raw[0 * n_codebooks * t_len + (cb + 1) * t_len + t];
                idx.min((res_codebook_size - 1) as i64)
            })
            .collect();

        let embed = codebook_lookup(&indices, &cb_data, res_codebook_size, codebook_dim);

        let out_w_name = format!("quantizer.quantizer.quantizers.{}.out_proj.weight", cb);
        let out_b_name = format!("quantizer.quantizer.quantizers.{}.out_proj.bias", cb);
        let (out_w, _, _, _) = codec.load_3d(&out_w_name);
        let out_b = codec.load_1d(&out_b_name);
        let z_q_i = out_proj_conv1d(&embed, &out_w, &out_b, out_dim, codebook_dim);

        // Accumulate
        for i in 0..z_q_residual.data.len() {
            z_q_residual.data[i] += z_q_i.data[i];
        }
    }

    // z_q = z_q_semantic + z_q_residual
    let z_q = tensor_add(&z_q_semantic, &z_q_residual);

    println!("  z_q shape: [1, {}, {}]", z_q.d1, z_q.d2);
    let (zmin, zmax, zmean) = z_q.stats();
    println!("  z_q stats: min={:.6}, max={:.6}, mean={:.6}", zmin, zmax, zmean);

    let pass1 = compare_tensors("pre_post_module", &z_q.data, &ref_pre_post, 1e-4);
    println!("  Step 1 time: {:.1}ms", step1_start.elapsed().as_millis());
    println!();

    // ===================================================================
    // Step 2: Post-module transformer
    // ===================================================================
    println!("--- Step 2: Post-module transformer ---");
    let step2_start = Instant::now();

    let z_q = quantizer_post_module_transformer(
        &z_q,
        &codec,
        "quantizer.post_module",
        1024,
        16,
        8,
    );

    let (zmin, zmax, zmean) = z_q.stats();
    println!("  After post_module: [1, {}, {}]", z_q.d1, z_q.d2);
    println!("  stats: min={:.6}, max={:.6}, mean={:.6}", zmin, zmax, zmean);

    let pass2 = compare_tensors("post_post_module", &z_q.data, &ref_post_post, 5e-4);
    println!("  Step 2 time: {:.1}ms", step2_start.elapsed().as_millis());
    println!();

    // ===================================================================
    // Step 3: Quantizer upsample
    // ===================================================================
    println!("--- Step 3: Quantizer upsample ---");
    let step3_start = Instant::now();

    let z_q = quantizer_upsample(&z_q, &codec, 1024);

    let (zmin, zmax, zmean) = z_q.stats();
    println!("  After upsample: [1, {}, {}]", z_q.d1, z_q.d2);
    println!("  stats: min={:.6}, max={:.6}, mean={:.6}", zmin, zmax, zmean);

    let pass3 = compare_tensors("post_quantizer_decode", &z_q.data, &ref_post_upsample, 1e-2);
    println!("  Step 3 time: {:.1}ms", step3_start.elapsed().as_millis());
    println!();

    // ===================================================================
    // Step 4: Decoder
    // ===================================================================
    println!("--- Step 4: Decoder ---");

    // 4a: Initial conv
    println!("  4a: Initial conv (1024 -> 1536, k=7)");
    let step4a_start = Instant::now();
    let (w0, _, _, _) = codec.load_3d("decoder.model.0.conv.weight");
    let b0 = codec.load_1d("decoder.model.0.conv.bias");
    let mut x = causal_conv1d(&z_q, &w0, &b0, 1536, 1024, 7, 1, 1, 1);
    println!("    shape: [1, {}, {}]", x.d1, x.d2);
    let (xmin, xmax, xmean) = x.stats();
    println!("    stats: min={:.6}, max={:.6}, mean={:.6}", xmin, xmax, xmean);
    let pass4a = compare_tensors("post_initial_conv", &x.data, &ref_post_initial_conv, 5e-3);
    println!("    time: {:.1}ms", step4a_start.elapsed().as_millis());

    // Decoder blocks: rates=[8, 8, 4, 2], channels halve each time
    // decoder_dim = 1536
    // Block 0: 1536 -> 768, stride=8
    // Block 1: 768 -> 384, stride=8
    // Block 2: 384 -> 192, stride=4
    // Block 3: 192 -> 96, stride=2

    let mut all_pass = pass1 && pass2 && pass3 && pass4a;

    // Decoder blocks: rates=[8, 8, 4, 2], channels halve each time
    // Block 0: 1536 -> 768, stride=8
    // Block 1: 768 -> 384, stride=8
    // Block 2: 384 -> 192, stride=4
    // Block 3: 192 -> 96, stride=2
    let block_configs: [(usize, usize, usize); 4] = [
        (1536, 768, 8),
        (768, 384, 8),
        (384, 192, 4),
        (192, 96, 2),
    ];
    let ref_blocks = [&ref_post_block_0, &ref_post_block_1, &ref_post_block_2, &ref_post_block_3];

    for (i, (in_dim, out_dim, stride)) in block_configs.iter().enumerate() {
        println!("  4{}: DecoderBlock {} ({} -> {}, stride={})",
            (b'b' + i as u8) as char, i, in_dim, out_dim, stride);
        let block_start = Instant::now();
        x = decoder_block(&x, &codec, &format!("decoder.model.{}", i + 1), *in_dim, *out_dim, *stride);
        let (xmin, xmax, xmean) = x.stats();
        println!("    shape: [1, {}, {}]", x.d1, x.d2);
        println!("    stats: min={:.6}, max={:.6}, mean={:.6}", xmin, xmax, xmean);
        let tol = 1e-1;
        let pass = compare_tensors(
            &format!("post_block_{}", i),
            &x.data,
            ref_blocks[i],
            tol,
        );
        all_pass = all_pass && pass;
        println!("    time: {:.1}ms", block_start.elapsed().as_millis());
    }

    // Final Snake + Conv + Tanh
    println!("  4f: Final Snake + Conv + Tanh");
    let step4f_start = Instant::now();

    // Snake1d(96) = decoder.model.5
    let alpha_final = codec.load_1d("decoder.model.5.alpha");
    x = snake_activation_fast(&x, &alpha_final);

    // Conv1d(96, 1, k=7) = decoder.model.6
    let (wf, _, _, _) = codec.load_3d("decoder.model.6.conv.weight");
    let bf = codec.load_1d("decoder.model.6.conv.bias");
    x = causal_conv1d(&x, &wf, &bf, 1, 96, 7, 1, 1, 1);

    // Tanh
    x = tanh_activation(&x);

    let (xmin, xmax, xmean) = x.stats();
    println!("    shape: [1, {}, {}]", x.d1, x.d2);
    println!("    stats: min={:.6}, max={:.6}, mean={:.6}", xmin, xmax, xmean);
    println!("    time: {:.1}ms", step4f_start.elapsed().as_millis());

    // Compare final audio
    let audio: Vec<f32> = x.data.clone();
    println!("\n--- Final comparison ---");
    println!("  Output audio: {} samples ({:.1} ms @ 44100 Hz)",
        audio.len(), audio.len() as f64 / 44100.0 * 1000.0);
    println!("  Reference audio: {} samples", ref_audio.len());

    // Handle possible length mismatch (should be same)
    let compare_len = audio.len().min(ref_audio.len());
    let pass_audio = compare_tensors(
        "final_audio",
        &audio[..compare_len],
        &ref_audio[..compare_len],
        1e-2, // tight tolerance - accumulated error stays small
    );
    all_pass = all_pass && pass_audio;

    // Save WAV
    let wav_path = t6_dir.join("t6_audio_rust.wav");
    write_wav(&wav_path, &audio, 44100);
    println!("\n  Saved Rust audio to {}", wav_path.display());

    let total_time = start_total.elapsed();
    println!("\n============================================================");
    println!("=== T6 RESULT: {} (total time: {:.1}s) ===",
        if all_pass { "PASS" } else { "FAIL" },
        total_time.as_secs_f64());

    if !all_pass {
        std::process::exit(1);
    }
}

// =====================================================================
// T10.1: DAC Benchmark Harness
// =====================================================================

/// Accumulated timings (in nanoseconds) for each operation category
/// across the entire DAC decode pipeline.
struct DacTimings {
    conv1d_ns: u64,
    conv_transpose1d_ns: u64,
    snake_ns: u64,
    transformer_ns: u64,
    other_ns: u64,
}

impl DacTimings {
    fn new() -> Self {
        DacTimings {
            conv1d_ns: 0,
            conv_transpose1d_ns: 0,
            snake_ns: 0,
            transformer_ns: 0,
            other_ns: 0,
        }
    }

    fn total_ns(&self) -> u64 {
        self.conv1d_ns + self.conv_transpose1d_ns + self.snake_ns + self.transformer_ns + self.other_ns
    }

    fn print_report(&self, n_frames: usize) {
        let total = self.total_ns() as f64;
        let pct = |ns: u64| -> f64 {
            if total > 0.0 { ns as f64 / total * 100.0 } else { 0.0 }
        };
        let secs = |ns: u64| -> f64 { ns as f64 / 1_000_000_000.0 };

        println!();
        println!("DAC Decode Benchmark ({} frames)", n_frames);
        println!("================================");
        println!("Conv1d total:          {:.4}s ({:.1}%)", secs(self.conv1d_ns), pct(self.conv1d_ns));
        println!("ConvTranspose1d total: {:.4}s ({:.1}%)", secs(self.conv_transpose1d_ns), pct(self.conv_transpose1d_ns));
        println!("Snake activation:      {:.4}s ({:.1}%)", secs(self.snake_ns), pct(self.snake_ns));
        println!("Transformer:           {:.4}s ({:.1}%)", secs(self.transformer_ns), pct(self.transformer_ns));
        println!("Other:                 {:.4}s ({:.1}%)", secs(self.other_ns), pct(self.other_ns));
        println!("================================");
        println!("Total DAC decode:      {:.4}s", secs(self.total_ns()));
        let per_frame = if n_frames > 0 { secs(self.total_ns()) / n_frames as f64 } else { 0.0 };
        println!("Per frame:             {:.6}s", per_frame);
    }
}

/// Timed version of residual_unit: accumulates timings into DacTimings.
fn residual_unit_timed(
    input: &Tensor3D,
    codec: &CodecBin,
    prefix: &str,
    dim: usize,
    dilation: usize,
    timings: &mut DacTimings,
    gpu: &GpuContext,
) -> Tensor3D {
    // block.0 = Snake1d(dim)
    let alpha0 = codec.load_1d(&format!("{}.block.0.alpha", prefix));
    let t0 = Instant::now();
    let x = snake_activation_gpu(input, &alpha0, gpu);
    timings.snake_ns += t0.elapsed().as_nanos() as u64;

    // block.1 = CausalWNConv1d(dim, dim, kernel_size=7, dilation=dilation)
    let (w1, _, _, _) = codec.load_3d(&format!("{}.block.1.conv.weight", prefix));
    let b1 = codec.load_1d(&format!("{}.block.1.conv.bias", prefix));
    let t1 = Instant::now();
    let x = causal_conv1d(&x, &w1, &b1, dim, dim, 7, 1, dilation, 1);
    timings.conv1d_ns += t1.elapsed().as_nanos() as u64;

    // block.2 = Snake1d(dim)
    let alpha2 = codec.load_1d(&format!("{}.block.2.alpha", prefix));
    let t2 = Instant::now();
    let x = snake_activation_gpu(&x, &alpha2, gpu);
    timings.snake_ns += t2.elapsed().as_nanos() as u64;

    // block.3 = CausalWNConv1d(dim, dim, kernel_size=1)
    let (w3, _, _, _) = codec.load_3d(&format!("{}.block.3.conv.weight", prefix));
    let b3 = codec.load_1d(&format!("{}.block.3.conv.bias", prefix));
    let t3 = Instant::now();
    let mut y = causal_conv1d(&x, &w3, &b3, dim, dim, 1, 1, 1, 1);
    timings.conv1d_ns += t3.elapsed().as_nanos() as u64;

    // Residual: add input to y in-place (avoids cloning input)
    let t4 = Instant::now();
    let pad = input.d2 as isize - y.d2 as isize;
    if pad > 0 {
        // Need to trim input from the end (causal padding)
        for c in 0..y.d1 {
            let y_start = c * y.d2;
            let x_start = c * input.d2;
            for t in 0..y.d2 {
                y.data[y_start + t] += input.data[x_start + t];
            }
        }
    } else {
        for i in 0..y.data.len() {
            y.data[i] += input.data[i];
        }
    }
    timings.other_ns += t4.elapsed().as_nanos() as u64;

    y
}

/// Timed version of decoder_block: accumulates timings into DacTimings.
fn decoder_block_timed(
    input: &Tensor3D,
    codec: &CodecBin,
    prefix: &str,
    input_dim: usize,
    output_dim: usize,
    stride: usize,
    timings: &mut DacTimings,
    gpu: &GpuContext,
) -> Tensor3D {
    // block.0 = Snake1d(input_dim)
    let alpha = codec.load_1d(&format!("{}.block.0.alpha", prefix));
    let t0 = Instant::now();
    let x = snake_activation_gpu(input, &alpha, gpu);
    timings.snake_ns += t0.elapsed().as_nanos() as u64;

    // block.1 = CausalWNConvTranspose1d
    let kernel_size = 2 * stride;
    let (w, _, _, _) = codec.load_3d(&format!("{}.block.1.conv.weight", prefix));
    let b = codec.load_1d(&format!("{}.block.1.conv.bias", prefix));
    let t1 = Instant::now();
    let x = causal_conv_transpose1d(&x, &w, &b, input_dim, output_dim, kernel_size, stride);
    timings.conv_transpose1d_ns += t1.elapsed().as_nanos() as u64;

    // Residual units
    let x = residual_unit_timed(&x, codec, &format!("{}.block.2", prefix), output_dim, 1, timings, gpu);
    let x = residual_unit_timed(&x, codec, &format!("{}.block.3", prefix), output_dim, 3, timings, gpu);
    residual_unit_timed(&x, codec, &format!("{}.block.4", prefix), output_dim, 9, timings, gpu)
}

/// Timed version of convnext_block: accumulates timings into DacTimings.
fn convnext_block_timed(
    input: &Tensor3D,
    codec: &CodecBin,
    prefix: &str,
    dim: usize,
    timings: &mut DacTimings,
) -> Tensor3D {
    // dwconv: CausalConvNet(dim, dim, kernel_size=7, groups=dim)
    let (dw_w, _, _, _) = codec.load_3d(&format!("{}.dwconv.conv.weight", prefix));
    let dw_b = codec.load_1d(&format!("{}.dwconv.conv.bias", prefix));
    let t0 = Instant::now();
    let x = causal_conv1d(input, &dw_w, &dw_b, dim, 1, 7, 1, 1, dim);
    timings.conv1d_ns += t0.elapsed().as_nanos() as u64;

    // The rest (layer norm, linear layers, gelu, gamma, residual) goes to other
    let t1 = Instant::now();

    let batch = x.d0;
    let length = x.d2;
    let norm_w = codec.load_1d(&format!("{}.norm.weight", prefix));
    let norm_b = codec.load_1d(&format!("{}.norm.bias", prefix));

    let mut transposed = vec![0.0f32; batch * length * dim];
    for b in 0..batch {
        for t in 0..length {
            for c in 0..dim {
                transposed[(b * length + t) * dim + c] = x.get(b, c, t);
            }
        }
    }
    let normed = layer_norm_1d(&transposed, dim, &norm_w, &norm_b, 1e-6);

    let mlp_dim = 4 * dim;
    let (pw1_w, _, _) = codec.load_2d(&format!("{}.pwconv1.weight", prefix));
    let pw1_b = codec.load_1d(&format!("{}.pwconv1.bias", prefix));
    let bl = batch * length;
    let mut after_pw1 = vec![0.0f32; bl * mlp_dim];
    // GEMM: after_pw1[bl, mlp_dim] = normed[bl, dim] × pw1_w[mlp_dim, dim]^T
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,   // A = normed: [bl, dim]
            CBLAS_TRANS,      // B = pw1_w^T: [mlp_dim, dim] transposed
            bl as i32,        // M = bl
            mlp_dim as i32,   // N = mlp_dim
            dim as i32,       // K = dim
            1.0,
            normed.as_ptr(),
            dim as i32,       // lda = dim
            pw1_w.as_ptr(),
            dim as i32,       // ldb = dim (row stride of pw1_w before transpose)
            0.0,
            after_pw1.as_mut_ptr(),
            mlp_dim as i32,   // ldc = mlp_dim
        );
    }
    // Add bias + GELU (element-wise)
    for i in 0..bl {
        for o in 0..mlp_dim {
            after_pw1[i * mlp_dim + o] = gelu(after_pw1[i * mlp_dim + o] + pw1_b[o]);
        }
    }

    let (pw2_w, _, _) = codec.load_2d(&format!("{}.pwconv2.weight", prefix));
    let pw2_b = codec.load_1d(&format!("{}.pwconv2.bias", prefix));
    let mut after_pw2 = vec![0.0f32; bl * dim];
    // GEMM: after_pw2[bl, dim] = after_pw1[bl, mlp_dim] × pw2_w[dim, mlp_dim]^T
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,   // A = after_pw1: [bl, mlp_dim]
            CBLAS_TRANS,      // B = pw2_w^T: [dim, mlp_dim] transposed
            bl as i32,        // M = bl
            dim as i32,       // N = dim
            mlp_dim as i32,   // K = mlp_dim
            1.0,
            after_pw1.as_ptr(),
            mlp_dim as i32,   // lda = mlp_dim
            pw2_w.as_ptr(),
            mlp_dim as i32,   // ldb = mlp_dim (row stride of pw2_w before transpose)
            0.0,
            after_pw2.as_mut_ptr(),
            dim as i32,       // ldc = dim
        );
    }
    // Add bias
    for i in 0..bl {
        for o in 0..dim {
            after_pw2[i * dim + o] += pw2_b[o];
        }
    }

    let gamma = codec.load_1d(&format!("{}.gamma", prefix));
    for i in 0..bl {
        for c in 0..dim {
            after_pw2[i * dim + c] *= gamma[c];
        }
    }

    let mut out = input.clone();
    for b in 0..batch {
        for t in 0..length {
            for c in 0..dim {
                let val = after_pw2[(b * length + t) * dim + c];
                let cur = out.get(b, c, t);
                out.set(b, c, t, cur + val);
            }
        }
    }
    timings.other_ns += t1.elapsed().as_nanos() as u64;

    out
}

/// Timed version of quantizer_upsample.
fn quantizer_upsample_timed(
    input: &Tensor3D,
    codec: &CodecBin,
    dim: usize,
    timings: &mut DacTimings,
) -> Tensor3D {
    let mut x = input.clone();
    for stage in 0..2 {
        let prefix = format!("quantizer.upsample.{}", stage);

        let (w, _, _, _) = codec.load_3d(&format!("{}.0.conv.weight", prefix));
        let b = codec.load_1d(&format!("{}.0.conv.bias", prefix));
        let t0 = Instant::now();
        x = causal_conv_transpose1d(&x, &w, &b, dim, dim, 2, 2);
        timings.conv_transpose1d_ns += t0.elapsed().as_nanos() as u64;

        x = convnext_block_timed(&x, codec, &format!("{}.1", prefix), dim, timings);
    }
    x
}

fn run_bench_bw(export_dir: &PathBuf) {
    println!("=== bench-bw: Memory Bandwidth Probe ===\n");
    println!("Measuring raw device memory bandwidth on this M2.\n");

    let gpu = GpuContext::new();
    let model = ModelBin::open(export_dir);

    // Load one layer's weight buffers (real data, real sizes)
    let prefix = "layers.0.";
    let (wqkv_bytes, _) = model.load_raw_bf16(&format!("{}attention.wqkv.weight", prefix)); // [4096, 1024] = 8.4 MB
    let (wo_bytes, _) = model.load_raw_bf16(&format!("{}attention.wo.weight", prefix));       // [1024, 2048] = 4.2 MB
    let (w1_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w1.weight", prefix));    // [3072, 1024] = 6.3 MB
    let (w3_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w3.weight", prefix));    // [3072, 1024] = 6.3 MB
    let (w2_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w2.weight", prefix));    // [1024, 3072] = 6.3 MB

    let all_weights: Vec<(&str, Vec<u8>, u32, u32)> = vec![
        ("wqkv [4096×1024]", wqkv_bytes, 4096, 1024),
        ("wo   [1024×2048]", wo_bytes, 1024, 2048),
        ("w1   [3072×1024]", w1_bytes, 3072, 1024),
        ("w3   [3072×1024]", w3_bytes, 3072, 1024),
        ("w2   [1024×3072]", w2_bytes, 1024, 3072),
    ];

    let total_bytes: usize = all_weights.iter().map(|(_, b, _, _)| b.len()).sum();
    println!("  Layer 0 total weight bytes: {:.2} MB\n", total_bytes as f64 / 1e6);

    // === Test 1: Raw bandwidth (bandwidth_test kernel) ===
    println!("--- Test 1: Raw Memory Bandwidth (uint4 reads, no compute) ---\n");

    // Concatenate all weights into one big buffer for a bulk read test
    let mut all_bytes_concat: Vec<u8> = Vec::with_capacity(total_bytes);
    for (_, bytes, _, _) in &all_weights {
        all_bytes_concat.extend_from_slice(bytes);
    }
    // Pad to uint4 alignment (16 bytes)
    while all_bytes_concat.len() % 16 != 0 {
        all_bytes_concat.push(0);
    }
    let num_uint4s = (all_bytes_concat.len() / 16) as u32;
    let data_buf = gpu.upload_bytes(&all_bytes_concat);

    let threads_per_group: u64 = 256;
    let num_groups: u64 = 512; // 131072 threads total
    let total_threads = threads_per_group * num_groups;
    let out_buf = gpu.device.new_buffer(
        (total_threads * 4) as u64, // one uint per thread
        metal::MTLResourceOptions::StorageModeShared,
    );

    // Warmup
    for _ in 0..5 {
        let cmd = gpu.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&gpu.bandwidth_test_pipeline);
        enc.set_buffer(0, Some(&data_buf), 0);
        enc.set_buffer(1, Some(&out_buf), 0);
        enc.set_bytes(2, 4, &num_uint4s as *const u32 as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }

    // Timed runs
    let n_iters = 50;
    let t0 = Instant::now();
    for _ in 0..n_iters {
        let cmd = gpu.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&gpu.bandwidth_test_pipeline);
        enc.set_buffer(0, Some(&data_buf), 0);
        enc.set_buffer(1, Some(&out_buf), 0);
        enc.set_bytes(2, 4, &num_uint4s as *const u32 as *const std::ffi::c_void);
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_groups, 1, 1),
            metal::MTLSize::new(threads_per_group, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }
    let raw_elapsed = t0.elapsed().as_secs_f64();
    let raw_per_iter_ms = (raw_elapsed / n_iters as f64) * 1000.0;
    let raw_bw_gbps = (all_bytes_concat.len() as f64 / 1e9) / (raw_elapsed / n_iters as f64);

    println!("  Buffer size: {:.2} MB", all_bytes_concat.len() as f64 / 1e6);
    println!("  {} iterations, {:.3} ms/iter", n_iters, raw_per_iter_ms);
    println!("  Raw bandwidth: {:.1} GB/s\n", raw_bw_gbps);

    // === Test 2: 3-way kernel comparison per matrix ===
    println!("--- Test 2: Kernel Variants Per-Matrix (v1=ushort4+smem, v2=ushort8+smem, v3=ushort4+no_smem) ---\n");

    let x_data: Vec<f32> = vec![1.0f32; 3072]; // max K
    let x_buf = gpu.upload_f32(&x_data);
    let y_buf = gpu.device.new_buffer(
        (4096 * 4) as u64, // max M
        metal::MTLResourceOptions::StorageModeShared,
    );

    // Helper: bench a kernel variant (individual dispatch with commit+wait)
    let bench_individual = |pipeline: &metal::ComputePipelineState, w_buf: &metal::Buffer, m: u32, k: u32| -> f64 {
        // Warmup
        for _ in 0..5 {
            let cmd = gpu.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(pipeline);
            enc.set_buffer(0, Some(w_buf), 0);
            enc.set_buffer(1, Some(&x_buf), 0);
            enc.set_buffer(2, Some(&y_buf), 0);
            enc.set_bytes(3, 4, &m as *const u32 as *const std::ffi::c_void);
            enc.set_bytes(4, 4, &k as *const u32 as *const std::ffi::c_void);
            let tpg: u64 = 256;
            let rpg = tpg / 32;
            let ng = (m as u64 + rpg - 1) / rpg;
            enc.dispatch_thread_groups(metal::MTLSize::new(ng, 1, 1), metal::MTLSize::new(tpg, 1, 1));
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
        }
        let n = 100;
        let t0 = Instant::now();
        for _ in 0..n {
            let cmd = gpu.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(pipeline);
            enc.set_buffer(0, Some(w_buf), 0);
            enc.set_buffer(1, Some(&x_buf), 0);
            enc.set_buffer(2, Some(&y_buf), 0);
            enc.set_bytes(3, 4, &m as *const u32 as *const std::ffi::c_void);
            enc.set_bytes(4, 4, &k as *const u32 as *const std::ffi::c_void);
            let tpg: u64 = 256;
            let rpg = tpg / 32;
            let ng = (m as u64 + rpg - 1) / rpg;
            enc.dispatch_thread_groups(metal::MTLSize::new(ng, 1, 1), metal::MTLSize::new(tpg, 1, 1));
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
        }
        (t0.elapsed().as_secs_f64() / n as f64) * 1e6 // µs per call
    };

    println!("  {:<22} {:>8} {:>8} {:>8}  {:>8}", "Matrix", "v1 (µs)", "v2 (µs)", "v3 (µs)", "floor");
    println!("  {:-<22} {:-<8} {:-<8} {:-<8}  {:-<8}", "", "", "", "", "");

    for (name, bytes, m, k) in &all_weights {
        let w_buf = gpu.upload_bytes(bytes);
        let floor_us = (bytes.len() as f64 / 1e9) / raw_bw_gbps * 1e6;

        let v1_us = bench_individual(&gpu.matvec_pipeline, &w_buf, *m, *k);
        let v2_us = bench_individual(&gpu.matvec_v2_pipeline, &w_buf, *m, *k);
        let v3_us = bench_individual(&gpu.matvec_no_smem_pipeline, &w_buf, *m, *k);

        println!(
            "  {:<22} {:>7.1} {:>7.1} {:>7.1}  {:>7.1}",
            name, v1_us, v2_us, v3_us, floor_us
        );
    }

    // === Test 3: Full layer fused (5 matvecs in one command buffer), all 3 variants ===
    println!("\n--- Test 3: Full Layer Fused (5 matvecs, single cmd buffer) ---\n");

    let weight_bufs: Vec<metal::Buffer> = all_weights.iter().map(|(_, b, _, _)| gpu.upload_bytes(b)).collect();
    let dims: Vec<(u32, u32)> = all_weights.iter().map(|(_, _, m, k)| (*m, *k)).collect();
    let fused_floor_ms = (total_bytes as f64 / 1e9) / raw_bw_gbps * 1000.0;
    let n_fused = 100;

    // v1: original (ushort4 + shared memory)
    for _ in 0..5 {
        let cmd = gpu.queue.new_command_buffer();
        for (i, (m, k)) in dims.iter().enumerate() { gpu.encode_matvec(cmd, &weight_bufs[i], &x_buf, &y_buf, *m, *k); }
        cmd.commit(); cmd.wait_until_completed();
    }
    let t0 = Instant::now();
    for _ in 0..n_fused {
        let cmd = gpu.queue.new_command_buffer();
        for (i, (m, k)) in dims.iter().enumerate() { gpu.encode_matvec(cmd, &weight_bufs[i], &x_buf, &y_buf, *m, *k); }
        cmd.commit(); cmd.wait_until_completed();
    }
    let v1_ms = (t0.elapsed().as_secs_f64() / n_fused as f64) * 1000.0;

    // v2: ushort8 + shared memory
    for _ in 0..5 {
        let cmd = gpu.queue.new_command_buffer();
        for (i, (m, k)) in dims.iter().enumerate() { gpu.encode_matvec_v2(cmd, &weight_bufs[i], &x_buf, &y_buf, *m, *k); }
        cmd.commit(); cmd.wait_until_completed();
    }
    let t0 = Instant::now();
    for _ in 0..n_fused {
        let cmd = gpu.queue.new_command_buffer();
        for (i, (m, k)) in dims.iter().enumerate() { gpu.encode_matvec_v2(cmd, &weight_bufs[i], &x_buf, &y_buf, *m, *k); }
        cmd.commit(); cmd.wait_until_completed();
    }
    let v2_ms = (t0.elapsed().as_secs_f64() / n_fused as f64) * 1000.0;

    // v3: ushort4 + no shared memory
    for _ in 0..5 {
        let cmd = gpu.queue.new_command_buffer();
        for (i, (m, k)) in dims.iter().enumerate() { gpu.encode_matvec_no_smem(cmd, &weight_bufs[i], &x_buf, &y_buf, *m, *k); }
        cmd.commit(); cmd.wait_until_completed();
    }
    let t0 = Instant::now();
    for _ in 0..n_fused {
        let cmd = gpu.queue.new_command_buffer();
        for (i, (m, k)) in dims.iter().enumerate() { gpu.encode_matvec_no_smem(cmd, &weight_bufs[i], &x_buf, &y_buf, *m, *k); }
        cmd.commit(); cmd.wait_until_completed();
    }
    let v3_ms = (t0.elapsed().as_secs_f64() / n_fused as f64) * 1000.0;

    println!("  v1 (ushort4+smem):    {:.3} ms/layer  {:.1} GB/s  {:.2}x from floor", v1_ms, (total_bytes as f64 / 1e9) / (v1_ms / 1000.0), v1_ms / fused_floor_ms);
    println!("  v2 (ushort8+smem):    {:.3} ms/layer  {:.1} GB/s  {:.2}x from floor", v2_ms, (total_bytes as f64 / 1e9) / (v2_ms / 1000.0), v2_ms / fused_floor_ms);
    println!("  v3 (ushort4+no_smem): {:.3} ms/layer  {:.1} GB/s  {:.2}x from floor", v3_ms, (total_bytes as f64 / 1e9) / (v3_ms / 1000.0), v3_ms / fused_floor_ms);
    println!("  Raw BW floor:         {:.3} ms/layer", fused_floor_ms);

    // === Summary ===
    println!("\n--- Summary ---\n");
    println!("  Raw device bandwidth: {:.1} GB/s", raw_bw_gbps);
    let best_ms = v1_ms.min(v2_ms).min(v3_ms);
    let best_name = if best_ms == v1_ms { "v1 (ushort4+smem)" } else if best_ms == v2_ms { "v2 (ushort8+smem)" } else { "v3 (no_smem)" };
    let best_bw = (total_bytes as f64 / 1e9) / (best_ms / 1000.0);
    println!("  Best kernel:          {} at {:.1} GB/s ({:.0}% of raw BW)", best_name, best_bw, (best_bw / raw_bw_gbps) * 100.0);
    println!("  Projected 28-layer:   {:.1} ms (best) vs {:.1} ms (floor)", best_ms * 28.0, fused_floor_ms * 28.0);
    println!("  Current decode:       ~45 ms/tok (slow 17ms + fast 25ms, batched cmd buffers)");
}

fn run_bench_dac(export_dir: &PathBuf) {
    println!("=== bench-dac: DAC Codec Decoder Benchmark ===\n");

    // Initialize GPU for DAC acceleration
    let gpu = GpuContext::new();

    // Load codec weights + warm up f16 cache
    let codec = CodecBin::open(export_dir);
    codec.warmup_dac_cache();

    let n_codebooks = 10usize;
    let t_len = 38usize;

    println!("Benchmark config: {} codebooks x {} frames\n", n_codebooks, t_len);

    let mut timings = DacTimings::new();

    let decode_start = Instant::now();

    // ===================================================================
    // Step 1: Codebook lookup + sum (timed as "other")
    // ===================================================================
    let step1_start = Instant::now();

    let sem_cb = codec.load_flat("quantizer.semantic_quantizer.quantizers.0.codebook.weight");
    let sem_cb_data = sem_cb.0;
    let sem_codebook_size = 4096usize;
    let codebook_dim = 8usize;
    let out_dim = 1024usize;

    // Use zeros for indices (safe: index 0 is always valid)
    let sem_indices: Vec<i64> = vec![0i64; t_len];
    let sem_embed = codebook_lookup(&sem_indices, &sem_cb_data, sem_codebook_size, codebook_dim);

    let (sem_out_w, _, _, _) = codec.load_3d("quantizer.semantic_quantizer.quantizers.0.out_proj.weight");
    let sem_out_b = codec.load_1d("quantizer.semantic_quantizer.quantizers.0.out_proj.bias");
    let z_q_semantic = out_proj_conv1d(&sem_embed, &sem_out_w, &sem_out_b, out_dim, codebook_dim);

    let res_codebook_size = 1024usize;
    let mut z_q_residual = Tensor3D::zeros(1, out_dim, t_len);

    for cb in 0..9 {
        let cb_name = format!("quantizer.quantizer.quantizers.{}.codebook.weight", cb);
        let cb_data = codec.load_flat(&cb_name).0;

        let indices: Vec<i64> = vec![0i64; t_len];
        let embed = codebook_lookup(&indices, &cb_data, res_codebook_size, codebook_dim);

        let out_w_name = format!("quantizer.quantizer.quantizers.{}.out_proj.weight", cb);
        let out_b_name = format!("quantizer.quantizer.quantizers.{}.out_proj.bias", cb);
        let (out_w, _, _, _) = codec.load_3d(&out_w_name);
        let out_b = codec.load_1d(&out_b_name);
        let z_q_i = out_proj_conv1d(&embed, &out_w, &out_b, out_dim, codebook_dim);

        for i in 0..z_q_residual.data.len() {
            z_q_residual.data[i] += z_q_i.data[i];
        }
    }

    let z_q = tensor_add(&z_q_semantic, &z_q_residual);
    timings.other_ns += step1_start.elapsed().as_nanos() as u64;

    println!("  Step 1 (codebook lookup): done, z_q=[1, {}, {}]", z_q.d1, z_q.d2);

    // ===================================================================
    // Step 2: Post-module transformer (timed as "transformer")
    // ===================================================================
    let step2_start = Instant::now();
    let z_q = quantizer_post_module_transformer(
        &z_q,
        &codec,
        "quantizer.post_module",
        1024,
        16,
        8,
    );
    timings.transformer_ns += step2_start.elapsed().as_nanos() as u64;

    println!("  Step 2 (transformer): done, z_q=[1, {}, {}]", z_q.d1, z_q.d2);

    // ===================================================================
    // Pre-probe: GPU f16 GEMM vs CPU cblas_sgemm for transformer-sized matrices
    // ===================================================================
    {
        println!("\n  === Pre-probe: GPU vs CPU GEMM for DAC transformer ===");
        let dim = 1024usize;
        let seq = t_len; // T=38

        // Load w1 weight and get actual shape
        let (w1_f32, w1_shape) = codec.load_flat("quantizer.post_module.layers.0.feed_forward.w1.weight");
        let ffn_dim = w1_shape[0]; // actual FFN dimension from weight shape
        println!("    w1 shape: [{}, {}], ffn_dim={}", w1_shape[0], w1_shape[1], ffn_dim);
        let mut w1_t = vec![0.0f32; dim * ffn_dim];
        for r in 0..ffn_dim {
            for c in 0..dim {
                w1_t[c * ffn_dim + r] = w1_f32[r * dim + c];
            }
        }
        let w1_f16: Vec<f16> = Vec::from_f32_slice(&w1_t);
        let w1_gpu_buf = gpu.upload_f16(&w1_f16);

        // Load wqkv weight [3072, 1024] → transpose to [1024, 3072]
        let (wqkv_f32, _) = codec.load_flat("quantizer.post_module.layers.0.attention.wqkv.weight");
        let qkv_dim = 3 * dim;
        let mut wqkv_t = vec![0.0f32; dim * qkv_dim];
        for r in 0..qkv_dim {
            for c in 0..dim {
                wqkv_t[c * qkv_dim + r] = wqkv_f32[r * dim + c];
            }
        }
        let wqkv_f16: Vec<f16> = Vec::from_f32_slice(&wqkv_t);
        let wqkv_gpu_buf = gpu.upload_f16(&wqkv_f16);

        // Input [dim, seq] as f16 (column-major for gemm_nn: M×N = weight×input)
        let input_f16: Vec<f16> = vec![f16::from_f32(0.5); dim * seq];
        let input_gpu_buf = gpu.upload_f16(&input_f16);
        let out_w1_buf = gpu.new_f16_buffer_zeroed(ffn_dim * seq);
        let out_qkv_buf = gpu.new_f16_buffer_zeroed(qkv_dim * seq);

        // Warm up GPU
        let cmd = gpu.queue.new_command_buffer();
        gpu.encode_f16_gemm_nn(cmd, &w1_gpu_buf, &input_gpu_buf, 0, &out_w1_buf,
                               ffn_dim as u32, dim as u32, seq as u32, seq as u32);
        cmd.commit();
        cmd.wait_until_completed();

        // --- GPU: Time 5 GEMMs × 8 layers (all per-layer transformer GEMMs) ---
        // Per layer: qkv [3072,1024]×[1024,T], wo [1024,1024]×[1024,T], w1 [4096,1024]×[1024,T],
        //            w3 [4096,1024]×[1024,T], w2 [1024,4096]×[4096,T]
        // Approximate with: qkv + 2×w1 (same size as w3) + 2 smaller.
        // For simplicity, time the two representative sizes: qkv and w1.

        let n_iters = 10;

        // Test 1: w1-sized GEMM [4096, 1024] × [1024, T] — individual command buffers
        let gpu_w1_start = Instant::now();
        for _ in 0..n_iters {
            let cmd = gpu.queue.new_command_buffer();
            gpu.encode_f16_gemm_nn(cmd, &w1_gpu_buf, &input_gpu_buf, 0, &out_w1_buf,
                                   ffn_dim as u32, dim as u32, seq as u32, seq as u32);
            cmd.commit();
            cmd.wait_until_completed();
        }
        let gpu_w1_ms = gpu_w1_start.elapsed().as_secs_f64() * 1000.0 / n_iters as f64;

        // Test 2: qkv-sized GEMM [3072, 1024] × [1024, T] — individual command buffers
        let gpu_qkv_start = Instant::now();
        for _ in 0..n_iters {
            let cmd = gpu.queue.new_command_buffer();
            gpu.encode_f16_gemm_nn(cmd, &wqkv_gpu_buf, &input_gpu_buf, 0, &out_qkv_buf,
                                   qkv_dim as u32, dim as u32, seq as u32, seq as u32);
            cmd.commit();
            cmd.wait_until_completed();
        }
        let gpu_qkv_ms = gpu_qkv_start.elapsed().as_secs_f64() * 1000.0 / n_iters as f64;

        // Test 3: All 5 GEMMs batched in ONE command buffer (no per-GEMM sync)
        let wo_f16: Vec<f16> = vec![f16::from_f32(0.1); dim * dim]; // wo [1024, 1024]
        let wo_buf = gpu.upload_f16(&wo_f16);
        let w2_f16: Vec<f16> = vec![f16::from_f32(0.1); ffn_dim * dim]; // w2 [1024, 4096] transposed to [4096, 1024]
        let w2_buf = gpu.upload_f16(&w2_f16);
        let out_wo_buf = gpu.new_f16_buffer_zeroed(dim * seq);
        let out_w3_buf = gpu.new_f16_buffer_zeroed(ffn_dim * seq);
        let ffn_input_buf = gpu.upload_f16(&vec![f16::from_f32(0.5); ffn_dim * seq]);
        let out_w2_buf = gpu.new_f16_buffer_zeroed(dim * seq);

        // Warm up batched
        let cmd = gpu.queue.new_command_buffer();
        gpu.encode_f16_gemm_nn(cmd, &wqkv_gpu_buf, &input_gpu_buf, 0, &out_qkv_buf,
                               qkv_dim as u32, dim as u32, seq as u32, seq as u32);
        gpu.encode_f16_gemm_nn(cmd, &wo_buf, &input_gpu_buf, 0, &out_wo_buf,
                               dim as u32, dim as u32, seq as u32, seq as u32);
        gpu.encode_f16_gemm_nn(cmd, &w1_gpu_buf, &input_gpu_buf, 0, &out_w1_buf,
                               ffn_dim as u32, dim as u32, seq as u32, seq as u32);
        gpu.encode_f16_gemm_nn(cmd, &w1_gpu_buf, &input_gpu_buf, 0, &out_w3_buf,
                               ffn_dim as u32, dim as u32, seq as u32, seq as u32);
        gpu.encode_f16_gemm_nn(cmd, &w2_buf, &ffn_input_buf, 0, &out_w2_buf,
                               dim as u32, ffn_dim as u32, seq as u32, seq as u32);
        cmd.commit();
        cmd.wait_until_completed();

        let gpu_batched_start = Instant::now();
        for _ in 0..n_iters {
            let cmd = gpu.queue.new_command_buffer();
            // 5 GEMMs per layer, simulate 8 layers
            for _ in 0..8 {
                gpu.encode_f16_gemm_nn(cmd, &wqkv_gpu_buf, &input_gpu_buf, 0, &out_qkv_buf,
                                       qkv_dim as u32, dim as u32, seq as u32, seq as u32);
                gpu.encode_f16_gemm_nn(cmd, &wo_buf, &input_gpu_buf, 0, &out_wo_buf,
                                       dim as u32, dim as u32, seq as u32, seq as u32);
                gpu.encode_f16_gemm_nn(cmd, &w1_gpu_buf, &input_gpu_buf, 0, &out_w1_buf,
                                       ffn_dim as u32, dim as u32, seq as u32, seq as u32);
                gpu.encode_f16_gemm_nn(cmd, &w1_gpu_buf, &input_gpu_buf, 0, &out_w3_buf,
                                       ffn_dim as u32, dim as u32, seq as u32, seq as u32);
                gpu.encode_f16_gemm_nn(cmd, &w2_buf, &ffn_input_buf, 0, &out_w2_buf,
                                       dim as u32, ffn_dim as u32, seq as u32, seq as u32);
            }
            cmd.commit();
            cmd.wait_until_completed();
        }
        let gpu_batched_ms = gpu_batched_start.elapsed().as_secs_f64() * 1000.0 / n_iters as f64;

        // CPU comparison: time cblas_sgemm for same w1 size
        let a_f32 = vec![0.5f32; seq * dim]; // [seq, dim]
        let b_f32 = vec![0.1f32; ffn_dim * dim]; // [ffn_dim, dim] (will be transposed)
        let mut c_f32 = vec![0.0f32; seq * ffn_dim]; // [seq, ffn_dim]
        let cpu_w1_start = Instant::now();
        for _ in 0..n_iters {
            unsafe {
                cblas_sgemm(
                    CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS,
                    seq as i32, ffn_dim as i32, dim as i32,
                    1.0, a_f32.as_ptr(), dim as i32,
                    b_f32.as_ptr(), dim as i32,
                    0.0, c_f32.as_mut_ptr(), ffn_dim as i32,
                );
            }
        }
        let cpu_w1_ms = cpu_w1_start.elapsed().as_secs_f64() * 1000.0 / n_iters as f64;

        // CPU: full 8-layer transformer (already timed above)
        let cpu_transformer_ms = timings.transformer_ns as f64 / 1e6;

        println!("    w1 GEMM [4096,1024]×[1024,{}]:", seq);
        println!("      GPU f16 (per-cmd): {:.2}ms", gpu_w1_ms);
        println!("      CPU f32 cblas:     {:.2}ms", cpu_w1_ms);
        println!("      Speedup:           {:.2}x", cpu_w1_ms / gpu_w1_ms);
        println!("    qkv GEMM [3072,1024]×[1024,{}]:", seq);
        println!("      GPU f16 (per-cmd): {:.2}ms", gpu_qkv_ms);
        println!("    8-layer transformer (5 GEMMs each):");
        println!("      GPU f16 (1 cmd):   {:.2}ms", gpu_batched_ms);
        println!("      CPU f32 cblas:     {:.2}ms", cpu_transformer_ms);
        println!("      Speedup:           {:.2}x", cpu_transformer_ms / gpu_batched_ms);
        println!("    Per-chunk savings:   {:.2}ms", cpu_transformer_ms - gpu_batched_ms);
        println!("    21-chunk savings:    {:.1}ms\n", (cpu_transformer_ms - gpu_batched_ms) * 21.0);
    }

    // ===================================================================
    // Step 3: Quantizer upsample (timed per-op inside)
    // ===================================================================
    let z_q = quantizer_upsample_timed(&z_q, &codec, 1024, &mut timings);

    println!("  Step 3 (upsample): done, z_q=[1, {}, {}]", z_q.d1, z_q.d2);

    // ===================================================================
    // Step 4: Decoder
    // ===================================================================

    // 4a: Initial conv
    let (w0, _, _, _) = codec.load_3d("decoder.model.0.conv.weight");
    let b0 = codec.load_1d("decoder.model.0.conv.bias");
    let t4a = Instant::now();
    let mut x = causal_conv1d(&z_q, &w0, &b0, 1536, 1024, 7, 1, 1, 1);
    timings.conv1d_ns += t4a.elapsed().as_nanos() as u64;

    println!("  Step 4a (initial conv): done, x=[1, {}, {}]", x.d1, x.d2);

    // Decoder blocks
    let block_configs: [(usize, usize, usize); 4] = [
        (1536, 768, 8),
        (768, 384, 8),
        (384, 192, 4),
        (192, 96, 2),
    ];

    for (i, (in_dim, out_dim, stride)) in block_configs.iter().enumerate() {
        x = decoder_block_timed(
            &x,
            &codec,
            &format!("decoder.model.{}", i + 1),
            *in_dim,
            *out_dim,
            *stride,
            &mut timings,
            &gpu,
        );
        println!("  Step 4{} (decoder block {}): done, x=[1, {}, {}]",
            (b'b' + i as u8) as char, i, x.d1, x.d2);
    }

    // Final Snake + Conv + Tanh
    let alpha_final = codec.load_1d("decoder.model.5.alpha");
    let tf0 = Instant::now();
    x = snake_activation_gpu(&x, &alpha_final, &gpu);
    timings.snake_ns += tf0.elapsed().as_nanos() as u64;

    let (wf, _, _, _) = codec.load_3d("decoder.model.6.conv.weight");
    let bf = codec.load_1d("decoder.model.6.conv.bias");
    let tf1 = Instant::now();
    x = causal_conv1d(&x, &wf, &bf, 1, 96, 7, 1, 1, 1);
    timings.conv1d_ns += tf1.elapsed().as_nanos() as u64;

    let tf2 = Instant::now();
    x = tanh_activation(&x);
    timings.other_ns += tf2.elapsed().as_nanos() as u64;

    let _total_decode_time = decode_start.elapsed();

    println!("\n  Output: [1, {}, {}] ({} audio samples)", x.d1, x.d2, x.d2);

    timings.print_report(t_len);
}

// =====================================================================
// test-f16-gemm: diagnose f16_gemm_nn correctness
// =====================================================================

fn run_test_f16_gemm(export_dir: &PathBuf) {
    println!("=== test-f16-gemm: f16_gemm_nn Correctness Tests ===\n");

    let gpu = GpuContext::new();
    let mut all_pass = true;

    // =================================================================
    // TEST 1: Basic GEMM  C[4,6] = A[4,8] @ B[8,6]
    // =================================================================
    {
        println!("--- TEST 1: Basic f16_gemm_nn [4,8] @ [8,6] ---");
        let m = 4u32;
        let k = 8u32;
        let n = 6u32;

        // Fill A[i][j] = (i*8+j) * 0.01
        let mut a_f32 = vec![0.0f32; (m * k) as usize];
        for i in 0..m as usize {
            for j in 0..k as usize {
                a_f32[i * k as usize + j] = (i * 8 + j) as f32 * 0.01;
            }
        }
        // Fill B[i][j] = (i*6+j) * 0.01
        let mut b_f32 = vec![0.0f32; (k * n) as usize];
        for i in 0..k as usize {
            for j in 0..n as usize {
                b_f32[i * n as usize + j] = (i * 6 + j) as f32 * 0.01;
            }
        }

        // CPU reference: C_ref = A @ B using f32
        let mut c_ref = vec![0.0f32; (m * n) as usize];
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                m as i32, n as i32, k as i32,
                1.0,
                a_f32.as_ptr(), k as i32,
                b_f32.as_ptr(), n as i32,
                0.0,
                c_ref.as_mut_ptr(), n as i32,
            );
        }

        // GPU: upload as f16, dispatch
        let a_f16: Vec<f16> = Vec::from_f32_slice(&a_f32);
        let b_f16: Vec<f16> = Vec::from_f32_slice(&b_f32);
        let a_buf = gpu.upload_f16(&a_f16);
        let b_buf = gpu.upload_f16(&b_f16);
        let c_buf = gpu.new_f16_buffer_zeroed((m * n) as usize);

        let cmd = gpu.queue.new_command_buffer();
        gpu.encode_f16_gemm_nn(cmd, &a_buf, &b_buf, 0, &c_buf, m, k, n, n);
        cmd.commit();
        cmd.wait_until_completed();

        let c_gpu = gpu.read_f16_as_f32(&c_buf, (m * n) as usize);

        let mut max_err: f32 = 0.0;
        println!("  {:>8} {:>12} {:>12} {:>12}", "idx", "CPU_ref", "GPU_f16", "abs_err");
        for i in 0..m as usize {
            for j in 0..n as usize {
                let idx = i * n as usize + j;
                let err = (c_ref[idx] - c_gpu[idx]).abs();
                if err > max_err { max_err = err; }
                println!("  [{},{}]    {:>11.6} {:>11.6} {:>11.6}", i, j, c_ref[idx], c_gpu[idx], err);
            }
        }
        let pass = max_err < 0.01;
        println!("  max_abs_error = {:.6}  {}", max_err, if pass { "PASS" } else { "FAIL" });
        if !pass { all_pass = false; }
        println!();
    }

    // =================================================================
    // TEST 2: Accumulation mode (two GEMMs summed into same C)
    // =================================================================
    {
        println!("--- TEST 2: Accumulation (C += A1@B + A2@B) ---");
        let m = 4u32;
        let k = 8u32;
        let n = 6u32;

        // A1[i][j] = (i*8+j) * 0.01,  A2[i][j] = (i*8+j) * 0.005 + 0.1
        let mut a1_f32 = vec![0.0f32; (m * k) as usize];
        let mut a2_f32 = vec![0.0f32; (m * k) as usize];
        for i in 0..m as usize {
            for j in 0..k as usize {
                a1_f32[i * k as usize + j] = (i * 8 + j) as f32 * 0.01;
                a2_f32[i * k as usize + j] = (i * 8 + j) as f32 * 0.005 + 0.1;
            }
        }
        // Same B as before
        let mut b_f32 = vec![0.0f32; (k * n) as usize];
        for i in 0..k as usize {
            for j in 0..n as usize {
                b_f32[i * n as usize + j] = (i * 6 + j) as f32 * 0.01;
            }
        }

        // CPU reference: C_ref = A1@B + A2@B
        let mut c_ref1 = vec![0.0f32; (m * n) as usize];
        let mut c_ref2 = vec![0.0f32; (m * n) as usize];
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                m as i32, n as i32, k as i32,
                1.0, a1_f32.as_ptr(), k as i32,
                b_f32.as_ptr(), n as i32,
                0.0, c_ref1.as_mut_ptr(), n as i32,
            );
            cblas_sgemm(
                CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                m as i32, n as i32, k as i32,
                1.0, a2_f32.as_ptr(), k as i32,
                b_f32.as_ptr(), n as i32,
                0.0, c_ref2.as_mut_ptr(), n as i32,
            );
        }
        let c_ref_sum: Vec<f32> = c_ref1.iter().zip(c_ref2.iter()).map(|(a, b)| a + b).collect();

        // GPU: zero C, dispatch A1@B, then A2@B (accumulate)
        let a1_f16: Vec<f16> = Vec::from_f32_slice(&a1_f32);
        let a2_f16: Vec<f16> = Vec::from_f32_slice(&a2_f32);
        let b_f16: Vec<f16> = Vec::from_f32_slice(&b_f32);
        let a1_buf = gpu.upload_f16(&a1_f16);
        let a2_buf = gpu.upload_f16(&a2_f16);
        let b_buf = gpu.upload_f16(&b_f16);
        let c_buf = gpu.new_f16_buffer_zeroed((m * n) as usize);

        let cmd = gpu.queue.new_command_buffer();
        gpu.encode_f16_gemm_nn(cmd, &a1_buf, &b_buf, 0, &c_buf, m, k, n, n);
        gpu.encode_f16_gemm_nn(cmd, &a2_buf, &b_buf, 0, &c_buf, m, k, n, n);
        cmd.commit();
        cmd.wait_until_completed();

        let c_gpu = gpu.read_f16_as_f32(&c_buf, (m * n) as usize);

        let mut max_err: f32 = 0.0;
        println!("  {:>8} {:>12} {:>12} {:>12}", "idx", "CPU_ref", "GPU_f16", "abs_err");
        for i in 0..m as usize {
            for j in 0..n as usize {
                let idx = i * n as usize + j;
                let err = (c_ref_sum[idx] - c_gpu[idx]).abs();
                if err > max_err { max_err = err; }
                println!("  [{},{}]    {:>11.6} {:>11.6} {:>11.6}", i, j, c_ref_sum[idx], c_gpu[idx], err);
            }
        }
        let pass = max_err < 0.02;
        println!("  max_abs_error = {:.6}  {}", max_err, if pass { "PASS" } else { "FAIL" });
        if !pass { all_pass = false; }
        println!();
    }

    // =================================================================
    // TEST 3: Buffer offset (kernel-slice shift) -- stride_b != N
    // =================================================================
    {
        println!("--- TEST 3: Buffer offset (b_offset, stride_b != N) ---");
        let m = 4u32;
        let k = 8u32;
        let n = 6u32;
        let padded_n = 10u32;  // B is [8, 10], we read cols 2..8
        let col_shift = 2u32;

        // A same as test 1
        let mut a_f32 = vec![0.0f32; (m * k) as usize];
        for i in 0..m as usize {
            for j in 0..k as usize {
                a_f32[i * k as usize + j] = (i * 8 + j) as f32 * 0.01;
            }
        }

        // B_padded[8, 10]: fill with distinct values
        let mut b_padded_f32 = vec![0.0f32; (k * padded_n) as usize];
        for i in 0..k as usize {
            for j in 0..padded_n as usize {
                b_padded_f32[i * padded_n as usize + j] = (i * 10 + j) as f32 * 0.01;
            }
        }

        // CPU reference: extract columns col_shift..col_shift+n from each row
        // This is cblas_sgemm with ldb=padded_n, B pointer shifted by col_shift
        let mut c_ref = vec![0.0f32; (m * n) as usize];
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                m as i32, n as i32, k as i32,
                1.0,
                a_f32.as_ptr(), k as i32,
                b_padded_f32.as_ptr().add(col_shift as usize), padded_n as i32,
                0.0,
                c_ref.as_mut_ptr(), n as i32,
            );
        }

        // GPU: upload B_padded, use b_offset = col_shift * 2 bytes, stride_b = padded_n
        let a_f16: Vec<f16> = Vec::from_f32_slice(&a_f32);
        let b_padded_f16: Vec<f16> = Vec::from_f32_slice(&b_padded_f32);
        let a_buf = gpu.upload_f16(&a_f16);
        let b_buf = gpu.upload_f16(&b_padded_f16);
        let c_buf = gpu.new_f16_buffer_zeroed((m * n) as usize);

        let b_offset_bytes = (col_shift * 2) as u64;  // f16 = 2 bytes
        let cmd = gpu.queue.new_command_buffer();
        gpu.encode_f16_gemm_nn(cmd, &a_buf, &b_buf, b_offset_bytes, &c_buf, m, k, n, padded_n);
        cmd.commit();
        cmd.wait_until_completed();

        let c_gpu = gpu.read_f16_as_f32(&c_buf, (m * n) as usize);

        let mut max_err: f32 = 0.0;
        println!("  {:>8} {:>12} {:>12} {:>12}", "idx", "CPU_ref", "GPU_f16", "abs_err");
        for i in 0..m as usize {
            for j in 0..n as usize {
                let idx = i * n as usize + j;
                let err = (c_ref[idx] - c_gpu[idx]).abs();
                if err > max_err { max_err = err; }
                println!("  [{},{}]    {:>11.6} {:>11.6} {:>11.6}", i, j, c_ref[idx], c_gpu[idx], err);
            }
        }
        let pass = max_err < 0.01;
        println!("  max_abs_error = {:.6}  {}", max_err, if pass { "PASS" } else { "FAIL" });
        if !pass { all_pass = false; }
        println!();
    }

    // =================================================================
    // TEST 4: Initial conv from DAC decoder -- GPU f16 vs CPU f32
    //         decoder.model.0.conv: [1024 -> 1536, k=7, stride=1, dilation=1]
    // =================================================================
    {
        println!("--- TEST 4: DAC initial conv1d  [1024->1536, k=7] GPU f16 vs CPU f32 ---");

        let codec = CodecBin::open(export_dir);
        codec.warmup_dac_cache();

        let in_ch = 1024usize;
        let out_ch = 1536usize;
        let kernel_size = 7usize;
        let dilation = 1usize;
        let t_len = 10usize;  // small input for detailed comparison

        // Build a deterministic z_q input [1, 1024, t_len]
        let mut z_q = Tensor3D::zeros(1, in_ch, t_len);
        for c in 0..in_ch {
            for t in 0..t_len {
                // small but varied values to exercise the multiply-accumulate
                z_q.data[c * t_len + t] = ((c as f32 * 0.001) + (t as f32 * 0.01)).sin() * 0.1;
            }
        }

        // ---- CPU reference (f32, cblas) ----
        let (w0, _, _, _) = codec.load_3d("decoder.model.0.conv.weight");
        let b0 = codec.load_1d("decoder.model.0.conv.bias");
        let cpu_out = causal_conv1d(&z_q, &w0, &b0, out_ch, in_ch, kernel_size, 1, dilation, 1);
        let cpu_len = cpu_out.d2;
        println!("  CPU output shape: [1, {}, {}]", cpu_out.d1, cpu_len);

        // ---- GPU f16 path (replicate gpu_conv1d_f16 logic) ----
        let effective_ks = (kernel_size - 1) * dilation + 1;
        let padding = effective_ks - 1;  // stride=1

        let n_frames_f = (t_len as f64 - kernel_size as f64 + padding as f64) / 1.0 + 1.0;
        let ideal_length = ((n_frames_f.ceil() as usize) - 1) * 1 + (kernel_size - padding);
        let extra_padding = if ideal_length > t_len { ideal_length - t_len } else { 0 };

        let pad_left = padding;
        let pad_right = extra_padding;
        let padded_len = t_len + pad_left + pad_right;
        let out_len = (padded_len - effective_ks) / 1 + 1;
        println!("  padding: left={}, right={}, padded_len={}, out_len={}", pad_left, pad_right, padded_len, out_len);
        assert_eq!(out_len, cpu_len, "GPU and CPU output lengths must match");

        // Build padded input (f16)
        let z_q_f16: Vec<f16> = Vec::from_f32_slice(&z_q.data);
        let mut padded_f16 = vec![f16::ZERO; in_ch * padded_len];
        for c in 0..in_ch {
            padded_f16[c * padded_len + pad_left..c * padded_len + pad_left + t_len]
                .copy_from_slice(&z_q_f16[c * t_len..(c + 1) * t_len]);
        }
        let padded_buf = gpu.upload_f16(&padded_f16);

        // Extract per-tap weight slices
        let (weight_f32, _) = codec.load_flat("decoder.model.0.conv.weight");
        let mut w_bufs = Vec::new();
        for kk in 0..kernel_size {
            let mut slice = vec![0.0f32; out_ch * in_ch];
            for oc in 0..out_ch {
                for ic in 0..in_ch {
                    slice[oc * in_ch + ic] = weight_f32[oc * in_ch * kernel_size + ic * kernel_size + kk];
                }
            }
            let slice_f16: Vec<f16> = Vec::from_f32_slice(&slice);
            w_bufs.push(gpu.upload_f16(&slice_f16));
        }

        let c_buf = gpu.new_f16_buffer_zeroed(out_ch * out_len);

        // Dispatch kernel_size GEMMs (accumulating into c_buf)
        let cmd = gpu.queue.new_command_buffer();
        for kk in 0..kernel_size {
            let shift = kk * dilation;
            let b_offset = (shift * 2) as u64;  // f16 = 2 bytes
            gpu.encode_f16_gemm_nn(cmd, &w_bufs[kk], &padded_buf, b_offset, &c_buf,
                                   out_ch as u32, in_ch as u32, out_len as u32, padded_len as u32);
        }

        // Add bias
        let bias_f32 = codec.load_1d("decoder.model.0.conv.bias");
        if !bias_f32.is_empty() {
            let bias_f16: Vec<f16> = Vec::from_f32_slice(&bias_f32);
            let bias_buf = gpu.upload_f16(&bias_f16);
            gpu.encode_f16_bias_add(cmd, &c_buf, &bias_buf, out_ch as u32, out_len as u32);
        }
        cmd.commit();
        cmd.wait_until_completed();

        let gpu_out = gpu.read_f16_as_f32(&c_buf, out_ch * out_len);

        // Compare element-by-element
        let mut max_err: f32 = 0.0;
        let mut sum_err: f64 = 0.0;
        let mut count = 0usize;
        let mut worst_oc = 0usize;
        let mut worst_t = 0usize;

        // Print first few channels in detail
        let detail_channels = 4.min(out_ch);
        let detail_times = out_len.min(10);
        println!("\n  Detailed comparison (first {} channels x {} timesteps):", detail_channels, detail_times);
        println!("  {:>6} {:>4} {:>12} {:>12} {:>12}", "ch", "t", "CPU_f32", "GPU_f16", "abs_err");

        for oc in 0..out_ch {
            for t in 0..out_len {
                let cpu_val = cpu_out.data[oc * out_len + t];
                let gpu_val = gpu_out[oc * out_len + t];
                let err = (cpu_val - gpu_val).abs();
                if err > max_err {
                    max_err = err;
                    worst_oc = oc;
                    worst_t = t;
                }
                sum_err += err as f64;
                count += 1;
                if oc < detail_channels && t < detail_times {
                    println!("  {:>6} {:>4} {:>11.6} {:>11.6} {:>11.6}", oc, t, cpu_val, gpu_val, err);
                }
            }
        }

        let mean_err = sum_err / count as f64;
        println!("\n  Total elements: {}", count);
        println!("  max_abs_error = {:.6}  at channel={}, t={}", max_err, worst_oc, worst_t);
        println!("    CPU[{},{}] = {:.6}", worst_oc, worst_t, cpu_out.data[worst_oc * out_len + worst_t]);
        println!("    GPU[{},{}] = {:.6}", worst_oc, worst_t, gpu_out[worst_oc * out_len + worst_t]);
        println!("  mean_abs_error = {:.6}", mean_err);

        // Histogram of errors
        let mut hist = [0u64; 8]; // <1e-5, <1e-4, <1e-3, <1e-2, <1e-1, <1, <10, >=10
        for oc in 0..out_ch {
            for t in 0..out_len {
                let err = (cpu_out.data[oc * out_len + t] - gpu_out[oc * out_len + t]).abs();
                if err < 1e-5 { hist[0] += 1; }
                else if err < 1e-4 { hist[1] += 1; }
                else if err < 1e-3 { hist[2] += 1; }
                else if err < 1e-2 { hist[3] += 1; }
                else if err < 1e-1 { hist[4] += 1; }
                else if err < 1.0 { hist[5] += 1; }
                else if err < 10.0 { hist[6] += 1; }
                else { hist[7] += 1; }
            }
        }
        println!("\n  Error histogram:");
        println!("    <1e-5: {}", hist[0]);
        println!("    <1e-4: {}", hist[1]);
        println!("    <1e-3: {}", hist[2]);
        println!("    <1e-2: {}", hist[3]);
        println!("    <1e-1: {}", hist[4]);
        println!("    <1.0:  {}", hist[5]);
        println!("    <10:   {}", hist[6]);
        println!("    >=10:  {}", hist[7]);

        // For f16 matmul on 1024 dot products, we expect ~0.5-2.0 max error
        let pass = max_err < 5.0;
        println!("\n  {} (max_err={:.4}, threshold=5.0 for f16 precision over K=1024)",
                 if pass { "PASS" } else { "FAIL" }, max_err);
        if !pass { all_pass = false; }
        println!();
    }

    // =================================================================
    // Summary
    // =================================================================
    if all_pass {
        println!("=== ALL TESTS PASSED ===");
    } else {
        println!("=== SOME TESTS FAILED ===");
        std::process::exit(1);
    }
}

// =====================================================================
// BPE Tokenizer (tiktoken-compatible)
// =====================================================================

struct FishTokenizerRust {
    /// Maps byte sequence -> rank (for BPE merging)
    mergeable_ranks: HashMap<Vec<u8>, usize>,
    /// Maps rank -> byte sequence (inverse of mergeable_ranks, for future decode support)
    #[allow(dead_code)]
    rank_to_bytes: HashMap<usize, Vec<u8>>,
    /// Special token string -> token ID
    special_tokens: HashMap<String, usize>,
    /// The regex pattern for splitting text into words
    pattern: regex::Regex,
    /// Key token IDs
    semantic_begin_id: usize,
    im_end_id: usize,
    interleave_id: usize,
}

impl FishTokenizerRust {
    fn load(checkpoint_dir: &PathBuf) -> Self {
        // Load BPE merges from .tiktoken file
        let tiktoken_path = checkpoint_dir.join("tokenizer.tiktoken");
        let tiktoken_text = fs::read_to_string(&tiktoken_path)
            .unwrap_or_else(|e| panic!("Cannot read {}: {}", tiktoken_path.display(), e));

        let mut mergeable_ranks: HashMap<Vec<u8>, usize> = HashMap::new();
        let mut rank_to_bytes: HashMap<usize, Vec<u8>> = HashMap::new();

        for line in tiktoken_text.lines() {
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() != 2 {
                continue;
            }
            let token_b64 = parts[0];
            let rank: usize = parts[1].parse().expect("bad rank");
            let token_bytes = if token_b64 == "=" {
                // Special case for empty token
                vec![]
            } else {
                base64::engine::general_purpose::STANDARD
                    .decode(token_b64)
                    .expect("bad base64")
            };
            rank_to_bytes.insert(rank, token_bytes.clone());
            mergeable_ranks.insert(token_bytes, rank);
        }

        println!("  Loaded {} BPE merges", mergeable_ranks.len());

        // Load special tokens
        let special_path = checkpoint_dir.join("special_tokens.json");
        let special_text = fs::read_to_string(&special_path)
            .unwrap_or_else(|e| panic!("Cannot read {}: {}", special_path.display(), e));
        let special_tokens: HashMap<String, usize> =
            serde_json::from_str(&special_text).expect("bad special_tokens.json");

        println!("  Loaded {} special tokens", special_tokens.len());

        let semantic_begin_id = *special_tokens
            .get("<|semantic:0|>")
            .expect("missing <|semantic:0|>");
        let im_end_id = *special_tokens
            .get("<|im_end|>")
            .expect("missing <|im_end|>");
        let interleave_id = *special_tokens
            .get("<|interleave|>")
            .expect("missing <|interleave|>");

        println!("  semantic_begin_id={}, im_end_id={}, interleave_id={}",
            semantic_begin_id, im_end_id, interleave_id);

        // Compile the regex pattern (simplified version of FISH_TIKTOKEN_PATTERN)
        // The full pattern uses Unicode properties (\p{P}, \p{L}, \p{N}) which
        // the `regex` crate supports.
        let pattern_str = [
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
            r"\p{P}",
            r"[^\r\n\p{L}\p{N}]?\p{L}+",
            r"\p{N}",
            r" ?[^\s\p{L}\p{N}]+[\r\n]*",
            r"\s*[\r\n]+",
            // Note: \s+(?!\S) doesn't work the same in Rust regex, simplified:
            r"\s+",
        ]
        .join("|");

        let pattern = regex::Regex::new(&pattern_str).expect("bad regex pattern");

        FishTokenizerRust {
            mergeable_ranks,
            rank_to_bytes,
            special_tokens,
            pattern,
            semantic_begin_id,
            im_end_id,
            interleave_id,
        }
    }

    /// Encode text to token IDs using BPE.
    fn encode(&self, text: &str) -> Vec<usize> {
        if text.is_empty() {
            return vec![];
        }

        // Check if the entire text is a special token
        if let Some(&id) = self.special_tokens.get(text) {
            return vec![id];
        }

        let mut result = Vec::new();

        // Split text into words using the regex pattern
        for mat in self.pattern.find_iter(text) {
            let word = mat.as_str();
            let word_bytes = word.as_bytes();

            // Try to find the whole word as a single token first
            if let Some(&rank) = self.mergeable_ranks.get(word_bytes) {
                result.push(rank);
                continue;
            }

            // Otherwise, do BPE encoding
            let encoded = self.bpe_encode(word_bytes);
            result.extend(encoded);
        }

        result
    }

    /// BPE encode a single word (byte sequence) into token IDs.
    fn bpe_encode(&self, piece: &[u8]) -> Vec<usize> {
        if piece.len() == 1 {
            if let Some(&rank) = self.mergeable_ranks.get(piece) {
                return vec![rank];
            }
            // Fallback: unknown single byte
            return vec![];
        }

        // Start with each byte as a separate "part"
        // Each part is represented as a range [start, end) into the original piece
        let mut parts: Vec<(usize, usize)> = (0..piece.len()).map(|i| (i, i + 1)).collect();

        loop {
            if parts.len() == 1 {
                break;
            }

            // Find the pair with the lowest rank
            let mut min_rank = usize::MAX;
            let mut min_idx = usize::MAX;

            for i in 0..parts.len() - 1 {
                let merged = &piece[parts[i].0..parts[i + 1].1];
                if let Some(&rank) = self.mergeable_ranks.get(merged) {
                    if rank < min_rank {
                        min_rank = rank;
                        min_idx = i;
                    }
                }
            }

            if min_idx == usize::MAX {
                break; // No more merges possible
            }

            // Merge the pair at min_idx
            let new_part = (parts[min_idx].0, parts[min_idx + 1].1);
            parts[min_idx] = new_part;
            parts.remove(min_idx + 1);
        }

        // Convert parts to token IDs
        let mut result = Vec::new();
        for (start, end) in &parts {
            let token = &piece[*start..*end];
            if let Some(&rank) = self.mergeable_ranks.get(token) {
                result.push(rank);
            }
            // If not found, skip (shouldn't happen with a complete BPE table)
        }

        result
    }
}

// =====================================================================
// KV Cache for autoregressive generation
// =====================================================================

/// KV cache for one slow transformer layer.
/// Stores K and V for all positions.
/// K: [N_LOCAL_HEADS, max_seq_len, HEAD_DIM]
/// V: [N_LOCAL_HEADS, max_seq_len, HEAD_DIM]
struct SlowKvCache {
    k: Vec<f32>, // flat: [N_LOCAL_HEADS * max_seq * HEAD_DIM]
    v: Vec<f32>,
    max_seq: usize,
    n_heads: usize,
    head_dim: usize,
    len: usize, // current sequence length
}

impl SlowKvCache {
    fn new(n_heads: usize, max_seq: usize, head_dim: usize) -> Self {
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
    fn append(&mut self, k_new: &[f32], v_new: &[f32], n_positions: usize) {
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
    fn get_k(&self, h: usize, pos: usize, d: usize) -> f32 {
        self.k[h * self.max_seq * self.head_dim + pos * self.head_dim + d]
    }

    /// Get V value at [head, pos, dim]
    #[inline]
    fn get_v(&self, h: usize, pos: usize, d: usize) -> f32 {
        self.v[h * self.max_seq * self.head_dim + pos * self.head_dim + d]
    }
}

/// GPU-resident KV cache for one slow transformer layer.
/// Backed by Metal buffers in shared memory (unified memory on Apple Silicon).
/// K: [N_LOCAL_HEADS, max_seq_len, HEAD_DIM]
/// V: [N_LOCAL_HEADS, max_seq_len, HEAD_DIM]
struct GpuSlowKvCache {
    k_buf: metal::Buffer,
    v_buf: metal::Buffer,
    max_seq: usize,
    n_heads: usize,
    head_dim: usize,
    len: usize,
}

impl GpuSlowKvCache {
    fn new(gpu: &GpuContext, n_heads: usize, max_seq: usize, head_dim: usize) -> Self {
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
    fn append(&mut self, k_new: &[f32], v_new: &[f32], n_positions: usize) {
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
    fn snapshot(&self) -> (Vec<u8>, Vec<u8>) {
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
    fn restore(&mut self, k_data: &[u8], v_data: &[u8], len: usize) {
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
struct KvSnapshot {
    /// Raw bytes for each layer's K buffer
    k_data: Vec<Vec<u8>>,
    /// Raw bytes for each layer's V buffer
    v_data: Vec<Vec<u8>>,
    /// Number of positions filled at snapshot time
    len: usize,
    /// Buffer geometry needed for restore
    n_heads: usize,
    max_seq: usize,
    head_dim: usize,
}

/// Snapshot all slow KV caches into a single KvSnapshot.
fn snapshot_kv_caches(caches: &[GpuSlowKvCache]) -> KvSnapshot {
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
fn restore_kv_caches(caches: &mut [GpuSlowKvCache], snapshot: &KvSnapshot) {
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

fn compute_ref_cache_hash(ref_codes_raw: &[i64], prosody_prefix: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for &v in ref_codes_raw { v.hash(&mut hasher); }
    prosody_prefix.hash(&mut hasher);
    hasher.finish()
}

fn save_ref_kv_cache(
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

fn load_ref_kv_cache(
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

/// GPU-resident KV cache for one fast transformer layer.
/// K: [FAST_N_LOCAL_HEADS, NUM_CODEBOOKS, FAST_HEAD_DIM]
/// V: [FAST_N_LOCAL_HEADS, NUM_CODEBOOKS, FAST_HEAD_DIM]
struct GpuFastKvCache {
    k_buf: metal::Buffer,
    v_buf: metal::Buffer,
}

impl GpuFastKvCache {
    fn new(gpu: &GpuContext) -> Self {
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
    fn reset(&mut self) {
        let size_bytes = FAST_N_LOCAL_HEADS * NUM_CODEBOOKS * FAST_HEAD_DIM * std::mem::size_of::<f32>();
        unsafe {
            std::ptr::write_bytes(self.k_buf.contents() as *mut u8, 0, size_bytes);
            std::ptr::write_bytes(self.v_buf.contents() as *mut u8, 0, size_bytes);
        }
    }

    /// Store K/V vectors at the given position directly into GPU buffers.
    fn update(&mut self, pos: usize, k_new: &[f32], v_new: &[f32]) {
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

// =====================================================================
// Slow AR single-step with KV cache (for generation)
// =====================================================================

/// Pre-allocated scratch buffers for slow AR decode step, reused across all 28 layers.
/// Eliminates per-layer buffer allocation overhead.
struct SlowDecodeScratch {
    x_buf: metal::Buffer,          // [DIM]
    freqs_buf: metal::Buffer,      // [HEAD_DIM/2 * 2] -- largest freqs slice
    x_norm_buf: metal::Buffer,     // [DIM]
    qkv_buf: metal::Buffer,        // [qkv_out_size]
    q_normed_buf: metal::Buffer,   // [q_size]
    k_normed_buf: metal::Buffer,   // [kv_size]
    q_rope_buf: metal::Buffer,     // [q_size]
    k_rope_buf: metal::Buffer,     // [kv_size]
    attn_out_buf: metal::Buffer,   // [N_HEAD * HEAD_DIM]
    proj_buf: metal::Buffer,       // [DIM]
    h_buf: metal::Buffer,          // [DIM]
    h_norm_buf: metal::Buffer,     // [DIM]
    gate_buf: metal::Buffer,       // [INTERMEDIATE_SIZE]
    up_buf: metal::Buffer,         // [INTERMEDIATE_SIZE]
    gate_up_buf: metal::Buffer,    // [INTERMEDIATE_SIZE]
    ffn_out_buf: metal::Buffer,    // [DIM]
    output_buf: metal::Buffer,     // [DIM]
}

impl SlowDecodeScratch {
    fn new(gpu: &GpuContext) -> Self {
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
    fn write_to_buf(buf: &metal::Buffer, data: &[f32]) {
        let dst = buf.contents() as *mut f32;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
        }
    }
}

struct PrefillScratch {
    x_buf: metal::Buffer,           // [max_seq, 1024] f32
    x_norm_buf: metal::Buffer,      // [max_seq, 1024] f32
    qkv_buf: metal::Buffer,         // [max_seq, 4096] f32
    q_buf: metal::Buffer,           // [max_seq, 2048] f32
    k_buf: metal::Buffer,           // [max_seq, 1024] f32
    v_buf: metal::Buffer,           // [max_seq, 1024] f32
    attn_out_buf: metal::Buffer,    // [max_seq, 2048] f32 (n_heads * head_dim)
    proj_buf: metal::Buffer,        // [max_seq, 1024] f32
    h_buf: metal::Buffer,           // [max_seq, 1024] f32
    h_norm_buf: metal::Buffer,      // [max_seq, 1024] f32
    gate_buf: metal::Buffer,        // [max_seq, 3072] f32
    up_buf: metal::Buffer,          // [max_seq, 3072] f32
    ffn_out_buf: metal::Buffer,     // [max_seq, 1024] f32
    output_buf: metal::Buffer,      // [max_seq, 1024] f32
}

impl PrefillScratch {
    fn new(gpu: &GpuContext, max_seq_len: usize) -> Self {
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
fn run_slow_layer_step_gpu(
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
fn run_slow_decode_all_layers_gpu(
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
fn run_slow_decode_all_layers_gpu_inner(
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
struct SlowDecodeScratchBatch2 {
    x_buf: metal::Buffer,
    x_norm_buf: metal::Buffer,
    qkv_buf: metal::Buffer,
    proj_buf: metal::Buffer,
    h_buf: metal::Buffer,
    h_norm_buf: metal::Buffer,
    gate_buf: metal::Buffer,
    up_buf: metal::Buffer,
    gate_up_buf: metal::Buffer,
    ffn_out_buf: metal::Buffer,
    output_buf: metal::Buffer,
    freqs_buf: [metal::Buffer; 2],
    q_normed_buf: [metal::Buffer; 2],
    k_normed_buf: [metal::Buffer; 2],
    q_rope_buf: [metal::Buffer; 2],
    k_rope_buf: [metal::Buffer; 2],
    attn_out_buf: [metal::Buffer; 2],
}

impl SlowDecodeScratchBatch2 {
    fn new(gpu: &GpuContext) -> Self {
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
struct SlowDecodeScratchBatch3 {
    // Packed buffers for batched matvec (3x size)
    x_buf: metal::Buffer,          // [3 * DIM]
    x_norm_buf: metal::Buffer,     // [3 * DIM]
    qkv_buf: metal::Buffer,        // [3 * qkv_out_size]
    proj_buf: metal::Buffer,       // [3 * DIM]
    h_buf: metal::Buffer,          // [3 * DIM]
    h_norm_buf: metal::Buffer,     // [3 * DIM]
    gate_buf: metal::Buffer,       // [3 * INTERMEDIATE_SIZE]
    up_buf: metal::Buffer,         // [3 * INTERMEDIATE_SIZE]
    gate_up_buf: metal::Buffer,    // [3 * INTERMEDIATE_SIZE]
    ffn_out_buf: metal::Buffer,    // [3 * DIM]
    output_buf: metal::Buffer,     // [3 * DIM]
    // Per-element buffers for non-batchable ops
    freqs_buf: [metal::Buffer; 3], // per-element RoPE freqs (supports different positions)
    q_normed_buf: [metal::Buffer; 3],
    k_normed_buf: [metal::Buffer; 3],
    q_rope_buf: [metal::Buffer; 3],
    k_rope_buf: [metal::Buffer; 3],
    attn_out_buf: [metal::Buffer; 3],
}

impl SlowDecodeScratchBatch3 {
    fn new(gpu: &GpuContext) -> Self {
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
struct SlowDecodeScratchBatch4 {
    // Packed buffers for batched matvec (4x size)
    x_buf: metal::Buffer,          // [4 * DIM]
    x_norm_buf: metal::Buffer,     // [4 * DIM]
    qkv_buf: metal::Buffer,        // [4 * qkv_out_size]
    proj_buf: metal::Buffer,       // [4 * DIM]
    h_buf: metal::Buffer,          // [4 * DIM]
    h_norm_buf: metal::Buffer,     // [4 * DIM]
    gate_buf: metal::Buffer,       // [4 * INTERMEDIATE_SIZE]
    up_buf: metal::Buffer,         // [4 * INTERMEDIATE_SIZE]
    gate_up_buf: metal::Buffer,    // [4 * INTERMEDIATE_SIZE]
    ffn_out_buf: metal::Buffer,    // [4 * DIM]
    output_buf: metal::Buffer,     // [4 * DIM]
    // Per-element buffers for non-batchable ops
    freqs_buf: [metal::Buffer; 4], // per-element RoPE freqs (supports different positions)
    q_normed_buf: [metal::Buffer; 4],
    k_normed_buf: [metal::Buffer; 4],
    q_rope_buf: [metal::Buffer; 4],
    k_rope_buf: [metal::Buffer; 4],
    attn_out_buf: [metal::Buffer; 4],
}

impl SlowDecodeScratchBatch4 {
    fn new(gpu: &GpuContext) -> Self {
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
fn run_slow_decode_all_layers_gpu_batch2(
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
fn run_slow_decode_all_layers_gpu_batch3(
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
fn run_slow_decode_all_layers_gpu_batch4(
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
fn prefill_slow_layer_gpu(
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
fn prefill_slow_layer_gpu_with_cache(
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
fn prefill_slow_layer_gpu_metal(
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
fn prefill_slow_layer_gpu_with_cache_metal(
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

// =====================================================================
// Sampling functions
// =====================================================================

/// Sample from logits with temperature and top-p.
/// Matches Python logits_to_probs() order: rep_penalty → top-p → temperature → softmax → sample.
fn sample_logits(
    logits: &[f32],
    temperature: f32,
    _top_k: usize,
    top_p: f32,
    rng: &mut rand_chacha::ChaCha8Rng,
    previous_tokens: Option<&[usize]>,
) -> usize {
    let n = logits.len();

    // Step 1: Repetition penalty (same as Python)
    let rep_penalty: f32 = 1.5;
    let mut working = logits.to_vec();
    if let Some(prev) = previous_tokens {
        for &tok in prev {
            if tok < n {
                if working[tok] < 0.0 {
                    working[tok] *= rep_penalty;
                } else {
                    working[tok] /= rep_penalty;
                }
            }
        }
    }

    // Step 2: Top-P filtering on raw logits (BEFORE temperature, matching Python)
    // Sort by logit value descending
    let mut indexed: Vec<(usize, f32)> = working.iter().enumerate().map(|(i, &v)| (i, v)).collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Softmax for cumulative probability calculation
    let max_val = indexed[0].1;
    let mut cum_probs: Vec<f32> = Vec::with_capacity(indexed.len());
    let mut exp_sum = 0.0f32;
    for &(_, v) in &indexed {
        exp_sum += (v - max_val).exp();
    }
    let mut cum = 0.0f32;
    for &(_, v) in &indexed {
        cum += (v - max_val).exp() / exp_sum;
        cum_probs.push(cum);
    }

    // Mask out tokens beyond top_p threshold (keep at least one)
    for i in 0..indexed.len() {
        if i > 0 && cum_probs[i - 1] > top_p {
            working[indexed[i].0] = f32::NEG_INFINITY;
        }
    }

    // Step 3: Temperature scaling (AFTER top-p, matching Python)
    for v in working.iter_mut() {
        if *v > f32::NEG_INFINITY {
            *v /= temperature.max(1e-5);
        }
    }

    // Step 4: Final softmax
    let max_val = working.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = working.iter().map(|&v| (v - max_val).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }

    // Step 5: Sample using Gumbel trick (same as Python's multinomial_sample_one_no_sync)
    let mut best_idx = 0;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            let u: f32 = rng.gen_range(1e-10f32..1.0f32);
            let gumbel = p.ln() - (-u.ln()).ln();
            if gumbel > best_val {
                best_val = gumbel;
                best_idx = i;
            }
        }
    }

    best_idx
}

// =====================================================================
// Generate mode: end-to-end text-to-speech
// =====================================================================

struct GenerateConfig {
    export_dir: PathBuf,
    checkpoint_dir: PathBuf,
    text: String,
    output: PathBuf,
    reference_codes_path: PathBuf,
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    dump_chunks: bool,
    prosody_prefix: String,
    /// If set, run speculative decoding probe: capture draft output after this many layers
    /// and compare argmax against full model. 0 = disabled.
    draft_layers: usize,
    /// Override number of fast AR codebooks to generate (default 10). Lower = faster decode, coarser audio.
    num_codebooks_override: usize,
    /// Path to a cached reference KV state file. If present and valid, skip reference prefill.
    ref_cache: Option<PathBuf>,
    /// If set, skip this layer index in the fast AR transformer (for layer sensitivity testing).
    fast_skip_layer: Option<usize>,
}

/// Split text into sentence chunks for independent generation.
/// Splits at: sentence-ending punctuation (.!?) and paragraph breaks (\n).
fn strip_inline_markdown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        // Bold ** or __
        if i + 1 < chars.len() && ((chars[i] == '*' && chars[i+1] == '*') || (chars[i] == '_' && chars[i+1] == '_')) {
            i += 2;
            continue;
        }
        // Italic * (single, between alphanumeric)
        if chars[i] == '*'
            && (i + 1 < chars.len() && chars[i+1].is_alphanumeric()
                || (i > 0 && chars[i-1].is_alphanumeric()))
        {
            i += 1;
            continue;
        }
        // Underscore between alphanumerics (code identifiers) → space
        if chars[i] == '_' && i > 0 && i + 1 < chars.len()
            && chars[i-1].is_alphanumeric() && chars[i+1].is_alphanumeric()
        {
            out.push(' ');
            i += 1;
            continue;
        }
        // Standalone _ used as markdown italic
        if chars[i] == '_'
            && (i + 1 < chars.len() && chars[i+1].is_alphanumeric()
                || (i > 0 && chars[i-1].is_alphanumeric()))
        {
            i += 1;
            continue;
        }
        // Backtick code spans
        if chars[i] == '`' {
            i += 1;
            continue;
        }
        // Markdown link [text](url) — keep text, drop url
        if chars[i] == '[' {
            if let Some(close_bracket) = chars[i..].iter().position(|&c| c == ']') {
                let abs_close = i + close_bracket;
                if abs_close + 1 < chars.len() && chars[abs_close + 1] == '(' {
                    let link_text: String = chars[i+1..abs_close].iter().collect();
                    out.push_str(&link_text);
                    if let Some(close_paren) = chars[abs_close+1..].iter().position(|&c| c == ')') {
                        i = abs_close + 1 + close_paren + 1;
                    } else {
                        i = abs_close + 2;
                    }
                    continue;
                }
            }
            out.push(chars[i]);
            i += 1;
            continue;
        }
        // Pipe characters (tables) → space
        if chars[i] == '|' {
            out.push(' ');
            i += 1;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn expand_code_for_speech(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        // File extension pattern: dot + 1-4 lowercase letters at word boundary
        // e.g. .js .py .rs .txt .md .json .wav .html .css .ts .tsx .ogg .mp3
        if chars[i] == '.' && i + 1 < chars.len() && chars[i+1].is_ascii_lowercase() {
            let ext_start = i + 1;
            let mut ext_end = ext_start;
            while ext_end < chars.len() && chars[ext_end].is_ascii_lowercase() && ext_end - ext_start < 5 {
                ext_end += 1;
            }
            let ext_len = ext_end - ext_start;
            // Must be at word boundary after extension (space, punct, end)
            let at_boundary = ext_end >= chars.len()
                || !chars[ext_end].is_alphanumeric();
            // Must follow an alphanumeric (part of filename) or be start of line
            let after_alnum = i > 0 && chars[i-1].is_alphanumeric();
            if ext_len >= 1 && ext_len <= 4 && at_boundary && after_alnum {
                let ext: String = chars[ext_start..ext_end].iter().collect();
                out.push_str(" dot ");
                out.push_str(&ext.to_uppercase());
                i = ext_end;
                continue;
            }
        }

        // Forward slash between alphanumerics (file paths) → " slash "
        if chars[i] == '/' && i > 0 && i + 1 < chars.len()
            && chars[i-1].is_alphanumeric() && chars[i+1].is_alphanumeric()
        {
            out.push_str(" slash ");
            i += 1;
            continue;
        }

        // Hyphen between alphanumerics (code identifiers like sift-agent) → space
        if chars[i] == '-' && i > 0 && i + 1 < chars.len()
            && chars[i-1].is_alphanumeric() && chars[i+1].is_alphanumeric()
        {
            out.push(' ');
            i += 1;
            continue;
        }

        out.push(chars[i]);
        i += 1;
    }
    out
}

fn number_to_words(n: u64) -> String {
    if n == 0 {
        return "zero".to_string();
    }
    const ONES: &[&str] = &[
        "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen",
    ];
    const TENS: &[&str] = &[
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];

    fn chunk(n: u64) -> String {
        if n == 0 {
            return String::new();
        }
        if n < 20 {
            return ONES[n as usize].to_string();
        }
        if n < 100 {
            let t = TENS[(n / 10) as usize];
            let r = n % 10;
            if r == 0 { t.to_string() } else { format!("{}-{}", t, ONES[r as usize]) }
        } else {
            let h = ONES[(n / 100) as usize];
            let r = n % 100;
            if r == 0 {
                format!("{} hundred", h)
            } else {
                format!("{} hundred {}", h, chunk(r))
            }
        }
    }

    const SCALES: &[&str] = &["", "thousand", "million", "billion", "trillion"];
    let mut parts: Vec<String> = Vec::new();
    let mut remaining = n;
    let mut scale_idx = 0;
    while remaining > 0 && scale_idx < SCALES.len() {
        let group = remaining % 1000;
        if group > 0 {
            let w = chunk(group);
            if SCALES[scale_idx].is_empty() {
                parts.push(w);
            } else {
                parts.push(format!("{} {}", w, SCALES[scale_idx]));
            }
        }
        remaining /= 1000;
        scale_idx += 1;
    }
    parts.reverse();
    parts.join(" ")
}

fn year_to_words(n: u64) -> String {
    // 2000 → "two thousand", 2001-2009 → "two thousand one", etc.
    if n % 100 == 0 {
        let hi = n / 100;
        return format!("{} hundred", number_to_words(hi));
    }
    if (2000..2010).contains(&n) {
        return number_to_words(n);
    }
    // 2025 → "twenty twenty-five", 1984 → "nineteen eighty-four"
    let hi = n / 100;
    let lo = n % 100;
    format!("{} {}", number_to_words(hi), number_to_words(lo))
}

fn expand_numbers_for_speech(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();
    let mut out = String::with_capacity(text.len() * 2);
    let mut i = 0;

    let is_word_boundary = |idx: usize| -> bool {
        idx >= len || !(chars[idx].is_alphanumeric() || chars[idx] == '_')
    };
    let was_word_boundary = |idx: usize| -> bool {
        idx == 0 || !(chars[idx - 1].is_alphanumeric() || chars[idx - 1] == '_')
    };

    while i < len {
        // --- $NUMBER patterns ---
        if chars[i] == '$' && i + 1 < len && chars[i + 1].is_ascii_digit() && was_word_boundary(i) {
            i += 1; // skip $
            // Parse the number (with optional commas)
            let mut num_str = String::new();
            while i < len && (chars[i].is_ascii_digit() || chars[i] == ',') {
                if chars[i] != ',' {
                    num_str.push(chars[i]);
                }
                i += 1;
            }
            // Check for optional decimal (e.g. $4.5M)
            let mut has_decimal = false;
            let mut decimal_str = String::new();
            if i < len && chars[i] == '.' && i + 1 < len && chars[i + 1].is_ascii_digit() {
                has_decimal = true;
                i += 1; // skip dot
                while i < len && chars[i].is_ascii_digit() {
                    decimal_str.push(chars[i]);
                    i += 1;
                }
            }
            // Check for K/M/B/T suffix
            let suffix_word = if i < len && is_word_boundary(i + 1) {
                match chars[i] {
                    'K' | 'k' => { i += 1; Some("thousand") }
                    'M' | 'm' => { i += 1; Some("million") }
                    'B' | 'b' => { i += 1; Some("billion") }
                    'T' | 't' => { i += 1; Some("trillion") }
                    _ => None,
                }
            } else {
                None
            };

            if let Ok(n) = num_str.parse::<u64>() {
                let words = if has_decimal && suffix_word.is_some() {
                    // "$4.5M" → "four point five million"
                    format!("{} point {} {}", number_to_words(n), number_to_words(decimal_str.parse::<u64>().unwrap_or(0)), suffix_word.unwrap())
                } else if let Some(sw) = suffix_word {
                    format!("{} {}", number_to_words(n), sw)
                } else {
                    number_to_words(n)
                };
                out.push_str(&words);
                out.push_str(" dollars");
            }
            continue;
        }

        // --- Y1, Y2, etc. (year abbreviation) ---
        if chars[i] == 'Y' && i + 1 < len && chars[i + 1].is_ascii_digit() && was_word_boundary(i) {
            let start = i + 1;
            let mut end = start;
            while end < len && chars[end].is_ascii_digit() && end - start < 2 {
                end += 1;
            }
            if end > start && is_word_boundary(end) {
                let num: u64 = chars[start..end].iter().collect::<String>().parse().unwrap_or(0);
                out.push_str("year ");
                out.push_str(&number_to_words(num));
                i = end;
                continue;
            }
        }

        // --- Standalone numbers ---
        if chars[i].is_ascii_digit() && was_word_boundary(i) {
            // Accumulate digits and commas
            let start = i;
            let mut num_str = String::new();
            let mut raw = String::new();
            let mut valid_commas = true;
            while i < len && (chars[i].is_ascii_digit() || chars[i] == ',') {
                raw.push(chars[i]);
                if chars[i] != ',' {
                    num_str.push(chars[i]);
                }
                i += 1;
            }
            // Trailing comma is punctuation, not part of number
            if raw.ends_with(',') {
                i -= 1;
                raw.pop();
                // re-parse without trailing comma
                num_str.clear();
                for c in raw.chars() {
                    if c != ',' { num_str.push(c); }
                }
            }
            // Validate comma grouping (reject "1,00" but accept "1,000")
            if raw.contains(',') {
                let parts: Vec<&str> = raw.split(',').collect();
                for (pi, part) in parts.iter().enumerate() {
                    if pi == 0 {
                        if part.is_empty() || part.len() > 3 { valid_commas = false; }
                    } else if part.len() != 3 {
                        valid_commas = false;
                    }
                }
                if !valid_commas {
                    // Not a grouped number — emit raw text
                    out.push_str(&raw);
                    continue;
                }
            }

            // Check for decimal
            let mut has_decimal = false;
            let mut decimal_str = String::new();
            if i < len && chars[i] == '.' && i + 1 < len && chars[i + 1].is_ascii_digit() {
                has_decimal = true;
                i += 1; // skip dot
                while i < len && chars[i].is_ascii_digit() {
                    decimal_str.push(chars[i]);
                    i += 1;
                }
            }

            // Check for K/M/B/T suffix
            let suffix_word = if i < len && is_word_boundary(i + 1) {
                match chars[i] {
                    'K' | 'k' => { i += 1; Some("thousand") }
                    'M' | 'm' => { i += 1; Some("million") }
                    'B' | 'b' => { i += 1; Some("billion") }
                    'T' | 't' => { i += 1; Some("trillion") }
                    _ => None,
                }
            } else {
                None
            };

            // Check for % suffix
            let has_percent = if suffix_word.is_none() && i < len && chars[i] == '%' {
                i += 1;
                true
            } else {
                false
            };

            if !is_word_boundary(i) {
                // Not a standalone number (e.g. "abc123def") — emit raw
                out.push_str(&chars[start..i].iter().collect::<String>());
                continue;
            }

            if let Ok(n) = num_str.parse::<u64>() {
                let words = if has_decimal && suffix_word.is_some() {
                    format!("{} point {} {}", number_to_words(n), number_to_words(decimal_str.parse::<u64>().unwrap_or(0)), suffix_word.unwrap())
                } else if let Some(sw) = suffix_word {
                    format!("{} {}", number_to_words(n), sw)
                } else if !has_decimal && n >= 1900 && n <= 2099 && num_str.len() == 4 && !raw.contains(',') {
                    // Year-like 4-digit number
                    year_to_words(n)
                } else if has_decimal {
                    // "3.14" → "three point one four"
                    let digit_words: Vec<&str> = decimal_str.chars().map(|c| {
                        match c {
                            '0' => "zero", '1' => "one", '2' => "two", '3' => "three",
                            '4' => "four", '5' => "five", '6' => "six", '7' => "seven",
                            '8' => "eight", '9' => "nine", _ => "",
                        }
                    }).collect();
                    format!("{} point {}", number_to_words(n), digit_words.join(" "))
                } else {
                    number_to_words(n)
                };

                if has_percent {
                    out.push_str(&words);
                    out.push_str(" percent");
                } else {
                    out.push_str(&words);
                }
            } else {
                // Number too large for u64 — emit raw
                out.push_str(&chars[start..i].iter().collect::<String>());
            }
            continue;
        }

        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Sentinel character marking a comma-origin sentence split.
/// split_comma_heavy replaces every 2nd comma with this; chunk_text splits on it
/// and assigns ChunkBoundary::Comma instead of Sentence.
const COMMA_SPLIT_SENTINEL: char = '\x01';

/// In sentences with more than one comma, replace every 2nd comma with the sentinel.
/// e.g. "so, if i say this, then this, then this, all after this."
///    → "so, if i say this\x01 then this, then this\x01 all after this."
fn split_comma_heavy(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut sentence_start = 0;
    let mut i = 0;

    while i <= chars.len() {
        let is_end = if i == chars.len() {
            true
        } else if chars[i] == '!' || chars[i] == '?' {
            true
        } else if chars[i] == '.' {
            // Don't treat decimal points (e.g. "4.6") as sentence boundaries.
            !(i > 0 && i + 1 < chars.len()
              && chars[i - 1].is_ascii_digit() && chars[i + 1].is_ascii_digit())
        } else {
            false
        };

        if is_end {
            let sentence = &chars[sentence_start..i];
            let comma_count = sentence.iter().filter(|&&c| c == ',').count();

            if comma_count > 1 {
                let mut nth = 0;
                for &c in sentence {
                    if c == ',' {
                        if nth % 2 == 1 {
                            result.push(COMMA_SPLIT_SENTINEL);
                        } else {
                            result.push(',');
                        }
                        nth += 1;
                    } else {
                        result.push(c);
                    }
                }
            } else {
                for &c in sentence {
                    result.push(c);
                }
            }

            if i < chars.len() {
                result.push(chars[i]);
            }
            sentence_start = i + 1;
        }
        i += 1;
    }

    result
}

fn sanitize_for_speech(text: &str) -> String {
    let mut result = String::with_capacity(text.len());

    // Process line by line
    for line in text.lines() {
        let trimmed = line.trim();

        // Skip horizontal rules (---, ***, ___)
        if (trimmed.chars().all(|c| c == '-' || c == ' ') && trimmed.matches('-').count() >= 3)
            || (trimmed.chars().all(|c| c == '*' || c == ' ') && trimmed.matches('*').count() >= 3)
            || (trimmed.chars().all(|c| c == '_' || c == ' ') && trimmed.matches('_').count() >= 3)
        {
            continue;
        }

        // Skip code fence lines (``` or ~~~)
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            continue;
        }

        // Strip heading markers and add comma for speech pause
        let processed = if trimmed.starts_with('#') {
            let content = trimmed.trim_start_matches('#').trim();
            if content.is_empty() {
                continue;
            }
            // Strip inline markdown from heading content too
            let clean_heading = strip_inline_markdown(content);
            if clean_heading.ends_with('.') || clean_heading.ends_with('!') || clean_heading.ends_with('?') || clean_heading.ends_with(',') {
                clean_heading
            } else {
                format!("{},", clean_heading)
            }
        } else {
            trimmed.to_string()
        };

        if processed.is_empty() {
            result.push('\n');
            continue;
        }

        // Strip markdown inline formatting
        let out = strip_inline_markdown(&processed);

        // Expand file paths and code identifiers for speech
        let spoken = expand_code_for_speech(&out);

        // Expand numbers, currencies, percentages for speech
        let spoken = expand_numbers_for_speech(&spoken);

        // Final pass: remove non-speech characters.
        // Keep: letters, digits, basic punctuation (.,:;!?'"()-), whitespace, em/en dash
        let cleaned: String = spoken.chars().filter(|&c| {
            c.is_alphanumeric()
                || c.is_whitespace()
                || ".,:;!?'\"()-&".contains(c)
                || c == '\u{2014}' // em dash
                || c == '\u{2013}' // en dash
                || c == '\u{2018}' || c == '\u{2019}' // smart single quotes
                || c == '\u{201C}' || c == '\u{201D}' // smart double quotes
        }).collect();

        // Collapse multiple spaces
        let mut final_line = String::with_capacity(cleaned.len());
        let mut prev_space = false;
        for c in cleaned.chars() {
            if c == ' ' {
                if !prev_space {
                    final_line.push(c);
                }
                prev_space = true;
            } else {
                final_line.push(c);
                prev_space = false;
            }
        }

        let final_trimmed = split_comma_heavy(final_line.trim());
        if !final_trimmed.is_empty() {
            result.push_str(&final_trimmed);
            result.push('\n');
        } else {
            result.push('\n');
        }
    }

    result
}

/// What kind of boundary precedes a chunk — determines inter-chunk silence.
/// Single source of truth for all silence gaps (generate, stream, serve.py).
#[derive(Debug, Clone, Copy, PartialEq)]
enum ChunkBoundary {
    /// First chunk — no preceding silence.
    Start,
    /// Split at comma (via split_comma_heavy). 0.1s silence.
    Comma,
    /// Split at sentence-ending punctuation (.!?). 0.3s silence.
    Sentence,
    /// Split at newline / paragraph break. 0.5s silence.
    Newline,
}

impl ChunkBoundary {
    /// Silence duration in seconds before this chunk.
    fn silence_s(self) -> f64 {
        match self {
            ChunkBoundary::Start => 0.0,
            ChunkBoundary::Comma => 0.1,
            ChunkBoundary::Sentence => 0.3,
            ChunkBoundary::Newline => 0.5,
        }
    }

    fn silence_samples(self, sample_rate: f64) -> usize {
        (self.silence_s() * sample_rate) as usize
    }

    fn tag(self) -> &'static str {
        match self {
            ChunkBoundary::Start => "start",
            ChunkBoundary::Comma => "comma",
            ChunkBoundary::Sentence => "sentence",
            ChunkBoundary::Newline => "newline",
        }
    }
}

fn chunk_text(text: &str) -> Vec<(String, ChunkBoundary)> {
    // Split into paragraphs on newlines first, then split sentences within each paragraph.
    // Newline boundaries are always preserved as chunk boundaries (they produce pauses).
    // Quote-aware: don't split on sentence-ending punctuation inside quoted strings.

    // Track boundary type for each sentence within a paragraph.
    // Sentences produced by split_comma_heavy (period replacing comma) get Comma boundary.
    let mut paragraphs: Vec<Vec<(String, ChunkBoundary)>> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            paragraphs.push(Vec::new());
            continue;
        }

        let mut sentences: Vec<(String, ChunkBoundary)> = Vec::new();
        let mut current = String::new();
        let chars: Vec<char> = trimmed.chars().collect();
        let mut in_quote = false;
        let mut i = 0;
        while i < chars.len() {
            // Sentinel from split_comma_heavy: split here with Comma boundary
            if chars[i] == COMMA_SPLIT_SENTINEL {
                let t = current.trim().to_string();
                if !t.is_empty() {
                    sentences.push((t, ChunkBoundary::Comma));
                }
                current.clear();
                // Consume trailing space after sentinel
                if i + 1 < chars.len() && chars[i + 1] == ' ' {
                    i += 1;
                }
                i += 1;
                continue;
            }

            current.push(chars[i]);

            // Track quote context (double quotes only — single quotes are ambiguous with apostrophes)
            if chars[i] == '"' {
                in_quote = !in_quote;
            }

            // Split on sentence-ending punctuation, but only outside quotes.
            // Allow ." and ?' etc. to close the quote before splitting.
            if (chars[i] == '.' || chars[i] == '!' || chars[i] == '?') && !in_quote {
                let next = if i + 1 < chars.len() { Some(chars[i + 1]) } else { None };
                let should_split = match next {
                    None => true,
                    Some(' ') => true,
                    Some('"') | Some('\'') => true,
                    _ => false,
                };
                if should_split {
                    // Consume trailing closing quote so it stays with this chunk
                    if let Some('"') | Some('\'') = next {
                        i += 1;
                        current.push(chars[i]);
                        in_quote = false; // quote closed
                        // Also consume trailing space after the closing quote
                        if i + 1 < chars.len() && chars[i + 1] == ' ' {
                            i += 1;
                        }
                    } else if let Some(' ') = next {
                        i += 1; // consume trailing space
                    }
                    let t = current.trim().to_string();
                    if !t.is_empty() {
                        sentences.push((t, ChunkBoundary::Sentence));
                    }
                    current.clear();
                }
            }
            i += 1;
        }
        if !current.trim().is_empty() {
            sentences.push((current.trim().to_string(), ChunkBoundary::Sentence));
        }
        paragraphs.push(sentences);
    }

    // Flatten: every sentence is its own chunk.
    // First chunk of each paragraph (except the very first) gets Newline boundary.
    let mut result: Vec<(String, ChunkBoundary)> = Vec::new();
    let mut is_first = true;
    for sentences in &paragraphs {
        let mut is_first_in_para = true;
        for (s, boundary) in sentences {
            if !s.is_empty() {
                let b = if is_first {
                    is_first = false;
                    ChunkBoundary::Start
                } else if is_first_in_para {
                    ChunkBoundary::Newline
                } else {
                    *boundary
                };
                result.push((s.clone(), b));
                is_first_in_para = false;
            }
        }
    }

    result
}

/// GPU f16 DAC decoder. Runs codebook/transformer/upsample on CPU, then
/// decoder blocks on GPU using f16 GEMM kernels. ConvTranspose1d stays on CPU.
/// When use_dac_queue=true, uses gpu.dac_queue for GPU work (concurrent with main decode).
fn dac_decode_gpu_f16(all_codes: &[Vec<i64>], codec: &CodecBin, gpu: &GpuContext, use_dac_queue: bool, dac_cache: &DacGpuCache) -> Vec<f32> {
    let t_len = all_codes.len();
    let queue: &metal::CommandQueueRef = if use_dac_queue { &gpu.dac_queue } else { &gpu.queue };
    let _dac_total_start = Instant::now();

    // ===== Phase 1: CPU (same as dac_decode) =====
    // Build codes array [1, 10, T]
    let mut codes_raw: Vec<i64> = vec![0; NUM_CODEBOOKS * t_len];
    for t in 0..t_len {
        for cb in 0..NUM_CODEBOOKS {
            codes_raw[cb * t_len + t] = all_codes[t][cb];
        }
    }

    // Codebook lookup (same as dac_decode)
    let sem_cb = codec.load_flat("quantizer.semantic_quantizer.quantizers.0.codebook.weight");
    let sem_cb_data = sem_cb.0;
    let sem_codebook_size = 4096usize;
    let codebook_dim = 8usize;
    let out_dim = 1024usize;

    let sem_indices: Vec<i64> = (0..t_len)
        .map(|t| codes_raw[0 * t_len + t].min((sem_codebook_size - 1) as i64))
        .collect();
    let sem_embed = codebook_lookup(&sem_indices, &sem_cb_data, sem_codebook_size, codebook_dim);
    let (sem_out_w, _, _, _) = codec.load_3d("quantizer.semantic_quantizer.quantizers.0.out_proj.weight");
    let sem_out_b = codec.load_1d("quantizer.semantic_quantizer.quantizers.0.out_proj.bias");
    let z_q_semantic = out_proj_conv1d(&sem_embed, &sem_out_w, &sem_out_b, out_dim, codebook_dim);

    let res_codebook_size = 1024usize;
    let mut z_q_residual = Tensor3D::zeros(1, out_dim, t_len);
    for cb in 0..9 {
        let cb_name = format!("quantizer.quantizer.quantizers.{}.codebook.weight", cb);
        let cb_data = codec.load_flat(&cb_name).0;
        let indices: Vec<i64> = (0..t_len)
            .map(|t| codes_raw[(cb + 1) * t_len + t].min((res_codebook_size - 1) as i64))
            .collect();
        let embed = codebook_lookup(&indices, &cb_data, res_codebook_size, codebook_dim);
        let out_w_name = format!("quantizer.quantizer.quantizers.{}.out_proj.weight", cb);
        let out_b_name = format!("quantizer.quantizer.quantizers.{}.out_proj.bias", cb);
        let (out_w, _, _, _) = codec.load_3d(&out_w_name);
        let out_b = codec.load_1d(&out_b_name);
        let z_q_i = out_proj_conv1d(&embed, &out_w, &out_b, out_dim, codebook_dim);
        for i in 0..z_q_residual.data.len() {
            z_q_residual.data[i] += z_q_i.data[i];
        }
    }
    let z_q = tensor_add(&z_q_semantic, &z_q_residual);

    // Post-module transformer (CPU)
    let _phase1a_time = _dac_total_start.elapsed();
    let z_q = quantizer_post_module_transformer(&z_q, &codec, "quantizer.post_module", 1024, 16, 8);
    let _phase1b_time = _dac_total_start.elapsed();
    // Quantizer upsample (CPU)
    let z_q = quantizer_upsample(&z_q, &codec, 1024);
    let _phase1_time = _dac_total_start.elapsed();

    // ===== Phase 2: GPU-Resident Decoder (single command buffer) =====
    // All weights are pre-cached in DacGpuCache. All intermediate buffers are allocated
    // up front. ONE command buffer encodes the entire decoder pipeline. ONE GPU sync at the end.

    // Helper: compute causal conv1d output length (same formula as the old gpu_conv1d_f16 closure)
    let conv1d_out_len = |length: usize, kernel_size: usize, dilation: usize| -> (usize, usize, usize) {
        let effective_ks = (kernel_size - 1) * dilation + 1;
        let padding = effective_ks - 1; // causal: full left padding
        let n_frames_f = (length as f64 - kernel_size as f64 + padding as f64) / 1.0 + 1.0;
        let ideal_length = ((n_frames_f.ceil() as usize) - 1) * 1 + (kernel_size - padding);
        let extra_padding = if ideal_length > length { ideal_length - length } else { 0 };
        let pad_left = padding;
        let padded_len = length + pad_left + extra_padding;
        let out_len = (padded_len - effective_ks) / 1 + 1;
        (pad_left, padded_len, out_len)
    };

    // Convert z_q to f16 and upload
    let z_q_f16: Vec<f16> = Vec::from_f32_slice(&z_q.data);
    let z_q_buf = gpu.upload_f16(&z_q_f16);
    let t_val = z_q.d2; // temporal dimension

    // Create single command buffer for entire decoder
    let cmd = queue.new_command_buffer();

    // --- Initial conv [1024, T] → [1536, T] (k=7, stride=1, dilation=1) ---
    let (init_pad_left, init_padded_len, init_out_len) = conv1d_out_len(t_val, 7, 1);
    let init_padded_buf = gpu.new_f16_buffer_zeroed(1024 * init_padded_len);
    gpu.encode_f16_causal_pad(cmd, &z_q_buf, &init_padded_buf, 1024, t_val as u32, init_padded_len as u32, init_pad_left as u32);
    let init_out_buf = gpu.new_f16_buffer_zeroed(1536 * init_out_len);
    for k in 0..7usize {
        let a_offset = (k * 1536 * 1024 * 2) as u64;
        let b_offset = (k * 2) as u64; // dilation=1
        gpu.encode_f16_gemm_nn_a_offset(cmd, &dac_cache.initial_conv_weight, a_offset,
                                        &init_padded_buf, b_offset, &init_out_buf,
                                        1536, 1024, init_out_len as u32, init_padded_len as u32);
    }
    gpu.encode_f16_bias_add(cmd, &init_out_buf, &dac_cache.initial_conv_bias, 1536, init_out_len as u32);

    let mut cur_buf = init_out_buf;
    let mut cur_ch: usize = 1536;
    let mut cur_len: usize = init_out_len;

    // --- 4 Decoder blocks ---
    let block_configs: [(usize, usize, usize); 4] = [
        (1536, 768, 8),
        (768, 384, 8),
        (384, 192, 4),
        (192, 96, 2),
    ];

    for (block_idx, &(in_dim, out_dim, stride)) in block_configs.iter().enumerate() {
        // Snake activation
        let snake_out = gpu.new_f16_buffer_zeroed(in_dim * cur_len);
        gpu.encode_f16_snake(cmd, &cur_buf, &dac_cache.block_snake_alpha[block_idx],
                             &snake_out, in_dim as u32, cur_len as u32);

        // ConvTranspose1d (GEMM + col2im using pre-cached weights)
        let kernel_size_ct = 2 * stride;
        let out_len_ct = cur_len * stride;
        let out_ch_ks = out_dim * kernel_size_ct;

        let (ref ct_w_buf, ref ct_bias_buf) = dac_cache.ct_buffers[block_idx];
        let gemm_out_buf = gpu.new_f16_buffer_zeroed(out_ch_ks * cur_len);
        let ct_out_buf = gpu.device.new_buffer(
            (out_dim * out_len_ct * 2) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        gpu.encode_f16_gemm_nn(cmd, ct_w_buf, &snake_out, 0, &gemm_out_buf,
                               out_ch_ks as u32, in_dim as u32, cur_len as u32, cur_len as u32);
        gpu.encode_f16_ct_col2im(cmd, &gemm_out_buf, ct_bias_buf, &ct_out_buf,
                                  out_dim as u32, kernel_size_ct as u32,
                                  stride as u32, cur_len as u32, out_len_ct as u32);

        cur_buf = ct_out_buf;
        cur_ch = out_dim;
        cur_len = out_len_ct;

        // 3 residual units (dilations 1, 3, 9)
        for (ru_idx, &dilation) in [1usize, 3, 9].iter().enumerate() {
            let flat_idx = block_idx * 3 + ru_idx;
            let saved_buf = cur_buf.clone(); // Metal buffers are refcounted
            let saved_len = cur_len;

            // Snake1
            let snake1_out = gpu.new_f16_buffer_zeroed(cur_ch * cur_len);
            gpu.encode_f16_snake(cmd, &cur_buf, &dac_cache.ru_snake1_alpha[flat_idx],
                                 &snake1_out, cur_ch as u32, cur_len as u32);

            // Conv1d k=7, dilated — all on GPU, no CPU padding
            let (pad_left, padded_len, out_len) = conv1d_out_len(cur_len, 7, dilation);
            let padded_buf = gpu.new_f16_buffer_zeroed(cur_ch * padded_len);
            gpu.encode_f16_causal_pad(cmd, &snake1_out, &padded_buf,
                                      cur_ch as u32, cur_len as u32, padded_len as u32, pad_left as u32);
            let conv1_out = gpu.new_f16_buffer_zeroed(cur_ch * out_len);
            for k in 0..7usize {
                let a_offset = (k * cur_ch * cur_ch * 2) as u64;
                let b_offset = (k * dilation * 2) as u64;
                gpu.encode_f16_gemm_nn_a_offset(cmd, &dac_cache.ru_conv1_weight[flat_idx], a_offset,
                                                &padded_buf, b_offset, &conv1_out,
                                                cur_ch as u32, cur_ch as u32, out_len as u32, padded_len as u32);
            }
            gpu.encode_f16_bias_add(cmd, &conv1_out, &dac_cache.ru_conv1_bias[flat_idx],
                                    cur_ch as u32, out_len as u32);

            // Snake2
            let snake2_out = gpu.new_f16_buffer_zeroed(cur_ch * out_len);
            gpu.encode_f16_snake(cmd, &conv1_out, &dac_cache.ru_snake2_alpha[flat_idx],
                                 &snake2_out, cur_ch as u32, out_len as u32);

            // Conv1d k=1 (pointwise)
            let conv2_out = gpu.new_f16_buffer_zeroed(cur_ch * out_len);
            gpu.encode_f16_gemm_nn(cmd, &dac_cache.ru_conv2_weight[flat_idx], &snake2_out, 0, &conv2_out,
                                   cur_ch as u32, cur_ch as u32, out_len as u32, out_len as u32);
            gpu.encode_f16_bias_add(cmd, &conv2_out, &dac_cache.ru_conv2_bias[flat_idx],
                                    cur_ch as u32, out_len as u32);

            // Residual add: conv2_out += saved_input
            // For stride=1 conv with causal padding, out_len should equal saved_len.
            // Use min to handle any edge-case mismatch safely.
            let res_len = out_len.min(saved_len);
            gpu.encode_f16_residual_add(cmd, &conv2_out, &saved_buf, (cur_ch * res_len) as u32);

            cur_buf = conv2_out;
            cur_len = out_len;
        }
    }

    // --- Final: Snake → Conv1d(k=7, 96→1) → Tanh ---
    let final_snake_out = gpu.new_f16_buffer_zeroed(cur_ch * cur_len);
    gpu.encode_f16_snake(cmd, &cur_buf, &dac_cache.final_snake_alpha,
                         &final_snake_out, cur_ch as u32, cur_len as u32);

    let (final_pad_left, final_padded_len, final_out_len) = conv1d_out_len(cur_len, 7, 1);
    let final_padded_buf = gpu.new_f16_buffer_zeroed(cur_ch * final_padded_len);
    gpu.encode_f16_causal_pad(cmd, &final_snake_out, &final_padded_buf,
                              cur_ch as u32, cur_len as u32, final_padded_len as u32, final_pad_left as u32);
    let final_conv_out = gpu.new_f16_buffer_zeroed(1 * final_out_len);
    for k in 0..7usize {
        let a_offset = (k * 1 * cur_ch * 2) as u64;
        let b_offset = (k * 2) as u64; // dilation=1
        gpu.encode_f16_gemm_nn_a_offset(cmd, &dac_cache.final_conv_weight, a_offset,
                                        &final_padded_buf, b_offset, &final_conv_out,
                                        1, cur_ch as u32, final_out_len as u32, final_padded_len as u32);
    }
    gpu.encode_f16_bias_add(cmd, &final_conv_out, &dac_cache.final_conv_bias, 1, final_out_len as u32);

    // Tanh: f16 → f32
    let out_f32_buf = gpu.device.new_buffer((final_out_len * 4) as u64, metal::MTLResourceOptions::StorageModeShared);
    gpu.encode_f16_tanh(cmd, &final_conv_out, &out_f32_buf, final_out_len as u32);

    // === Single GPU sync for entire decoder ===
    cmd.commit();
    cmd.wait_until_completed();

    // Read f32 output
    let ptr = out_f32_buf.contents() as *const f32;
    let result = unsafe { std::slice::from_raw_parts(ptr, final_out_len) }.to_vec();

    let _total_time = _dac_total_start.elapsed();
    eprintln!("  DAC[T={}]: codebook={:.1}ms transformer={:.1}ms upsample={:.1}ms decoder={:.1}ms total={:.1}ms",
        t_len,
        _phase1a_time.as_secs_f64() * 1000.0,
        (_phase1b_time - _phase1a_time).as_secs_f64() * 1000.0,
        (_phase1_time - _phase1b_time).as_secs_f64() * 1000.0,
        (_total_time - _phase1_time).as_secs_f64() * 1000.0,
        _total_time.as_secs_f64() * 1000.0,
    );

    result
}

/// DAC decode: convert codebook indices to audio samples (GPU-accelerated version).
/// Used by bench-dac mode; generate/stream modes use dac_decode_cpu for pipelining.
#[allow(dead_code)]
fn dac_decode(all_codes: &[Vec<i64>], codec: &CodecBin, gpu: &GpuContext) -> Vec<f32> {
    let t_len = all_codes.len();

    // Build codes array: [1, 10, T] flattened row-major
    let mut codes_raw: Vec<i64> = vec![0; NUM_CODEBOOKS * t_len];
    for t in 0..t_len {
        for cb in 0..NUM_CODEBOOKS {
            codes_raw[cb * t_len + t] = all_codes[t][cb];
        }
    }

    // Codebook lookup
    let sem_cb = codec.load_flat("quantizer.semantic_quantizer.quantizers.0.codebook.weight");
    let sem_cb_data = sem_cb.0;
    let sem_codebook_size = 4096usize;
    let codebook_dim = 8usize;
    let out_dim = 1024usize;

    let sem_indices: Vec<i64> = (0..t_len)
        .map(|t| codes_raw[0 * t_len + t].min((sem_codebook_size - 1) as i64))
        .collect();
    let sem_embed = codebook_lookup(&sem_indices, &sem_cb_data, sem_codebook_size, codebook_dim);

    let (sem_out_w, _, _, _) = codec.load_3d("quantizer.semantic_quantizer.quantizers.0.out_proj.weight");
    let sem_out_b = codec.load_1d("quantizer.semantic_quantizer.quantizers.0.out_proj.bias");
    let z_q_semantic = out_proj_conv1d(&sem_embed, &sem_out_w, &sem_out_b, out_dim, codebook_dim);

    let res_codebook_size = 1024usize;
    let mut z_q_residual = Tensor3D::zeros(1, out_dim, t_len);
    for cb in 0..9 {
        let cb_name = format!("quantizer.quantizer.quantizers.{}.codebook.weight", cb);
        let cb_data = codec.load_flat(&cb_name).0;
        let indices: Vec<i64> = (0..t_len)
            .map(|t| codes_raw[(cb + 1) * t_len + t].min((res_codebook_size - 1) as i64))
            .collect();
        let embed = codebook_lookup(&indices, &cb_data, res_codebook_size, codebook_dim);
        let out_w_name = format!("quantizer.quantizer.quantizers.{}.out_proj.weight", cb);
        let out_b_name = format!("quantizer.quantizer.quantizers.{}.out_proj.bias", cb);
        let (out_w, _, _, _) = codec.load_3d(&out_w_name);
        let out_b = codec.load_1d(&out_b_name);
        let z_q_i = out_proj_conv1d(&embed, &out_w, &out_b, out_dim, codebook_dim);
        for i in 0..z_q_residual.data.len() {
            z_q_residual.data[i] += z_q_i.data[i];
        }
    }
    let z_q = tensor_add(&z_q_semantic, &z_q_residual);

    // Post-module transformer
    let z_q = quantizer_post_module_transformer(&z_q, &codec, "quantizer.post_module", 1024, 16, 8);

    // Quantizer upsample
    let z_q = quantizer_upsample(&z_q, &codec, 1024);

    // Decoder
    let (w0, _, _, _) = codec.load_3d("decoder.model.0.conv.weight");
    let b0 = codec.load_1d("decoder.model.0.conv.bias");
    let mut dx = causal_conv1d(&z_q, &w0, &b0, 1536, 1024, 7, 1, 1, 1);

    let block_configs: [(usize, usize, usize); 4] = [
        (1536, 768, 8),
        (768, 384, 8),
        (384, 192, 4),
        (192, 96, 2),
    ];
    for (i, (in_dim, out_dim_b, stride)) in block_configs.iter().enumerate() {
        dx = decoder_block_gpu(&dx, &codec, &format!("decoder.model.{}", i + 1), *in_dim, *out_dim_b, *stride, gpu);
    }

    // Final Snake + Conv + Tanh
    let alpha_final = codec.load_1d("decoder.model.5.alpha");
    dx = snake_activation_gpu(&dx, &alpha_final, gpu);
    let (wf, _, _, _) = codec.load_3d("decoder.model.6.conv.weight");
    let bf = codec.load_1d("decoder.model.6.conv.bias");
    dx = causal_conv1d(&dx, &wf, &bf, 1, 96, 7, 1, 1, 1);
    dx = tanh_activation(&dx);

    dx.data
}

// ==================== ScratchPool for DAC buffer reuse ====================
// Reduces ~100+ large heap allocations per DAC decode call to ~10-20 by reusing
// Vec<f32> buffers across sequential operations in the decoder blocks.

struct ScratchPool {
    buffers: Vec<Vec<f32>>,
}

impl ScratchPool {
    fn new() -> Self {
        ScratchPool { buffers: Vec::new() }
    }

    /// Get a zeroed buffer of exactly `size` elements, reusing an existing allocation if possible.
    fn get(&mut self, size: usize) -> Vec<f32> {
        // Find smallest buffer that's large enough
        if let Some(pos) = self.buffers.iter().position(|b| b.len() >= size) {
            let mut buf = self.buffers.swap_remove(pos);
            // If oversized by more than 2x, don't reuse (avoid wasting memory)
            if buf.len() > size * 2 {
                self.buffers.push(buf);
                vec![0.0f32; size]
            } else {
                buf.truncate(size);
                buf.resize(size, 0.0);
                buf.iter_mut().for_each(|x| *x = 0.0);
                buf
            }
        } else {
            vec![0.0f32; size]
        }
    }

    /// Return a buffer to the pool for future reuse.
    fn put(&mut self, buf: Vec<f32>) {
        // Only keep buffers above a minimum size (4KB = 1024 f32s)
        if buf.capacity() >= 1024 {
            self.buffers.push(buf);
        }
    }

    /// Get a zeroed Tensor3D, reusing a buffer from the pool if possible.
    fn get_tensor(&mut self, d0: usize, d1: usize, d2: usize) -> Tensor3D {
        let data = self.get(d0 * d1 * d2);
        Tensor3D { data, d0, d1, d2 }
    }

    /// Return a Tensor3D's data buffer to the pool.
    fn put_tensor(&mut self, t: Tensor3D) {
        self.put(t.data);
    }
}

/// CPU-optimized snake activation with buffer reuse from ScratchPool.
fn snake_activation_fast_pooled(x: &Tensor3D, alpha: &[f32], pool: &mut ScratchPool) -> Tensor3D {
    let total = x.data.len();
    let mut out_data = pool.get(total);
    let length = x.d2;

    for c in 0..x.d1 {
        let a = alpha[c];
        let inv_a = 1.0 / (a + 1e-9);
        let offset = c * length;
        let src = &x.data[offset..offset + length];
        let dst = &mut out_data[offset..offset + length];
        for t in 0..length {
            let v = src[t];
            let s = (a * v).sin();
            dst[t] = v + inv_a * s * s;
        }
    }

    Tensor3D {
        data: out_data,
        d0: x.d0,
        d1: x.d1,
        d2: x.d2,
    }
}

/// CausalConv1d with buffer reuse from ScratchPool.
fn causal_conv1d_pooled(
    input: &Tensor3D,
    weight: &[f32],
    bias: &[f32],
    out_ch: usize,
    in_ch_per_group: usize,
    kernel_size: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
    pool: &mut ScratchPool,
) -> Tensor3D {
    let effective_ks = (kernel_size - 1) * dilation + 1;
    let padding = effective_ks - stride;

    let length = input.d2;
    let padding_total = padding;
    let n_frames_f = (length as f64 - kernel_size as f64 + padding_total as f64)
        / stride as f64
        + 1.0;
    let ideal_length =
        ((n_frames_f.ceil() as usize) - 1) * stride + (kernel_size - padding_total);
    let extra_padding = if ideal_length > length {
        ideal_length - length
    } else {
        0
    };

    // Fast path for pointwise (k=1): no padding needed, direct GEMM
    if groups == 1 && kernel_size == 1 && stride == 1 && input.d0 == 1 {
        let in_ch = input.d1;
        let in_len = input.d2;
        let mut output = pool.get_tensor(1, out_ch, in_len);
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                out_ch as i32,
                in_len as i32,
                in_ch as i32,
                1.0,
                weight.as_ptr(),
                in_ch as i32,
                input.data.as_ptr(),
                in_len as i32,
                0.0,
                output.data.as_mut_ptr(),
                in_len as i32,
            );
        }
        if !bias.is_empty() {
            for oc in 0..out_ch {
                let bias_val = bias[oc];
                let row_start = oc * in_len;
                for ot in 0..in_len {
                    output.data[row_start + ot] += bias_val;
                }
            }
        }
        return output;
    }

    // Fast path: groups=1, kernel_size>1, batch=1, stride=1
    if groups == 1 && kernel_size > 1 && input.d0 == 1 && stride == 1 {
        let in_ch = input.d1;
        let in_len = input.d2;
        let pad_left = padding;
        let pad_right = extra_padding;
        let padded_len = in_len + pad_left + pad_right;
        let out_len = (padded_len - effective_ks) / stride + 1;

        // Build padded input via fast channel-wise memcpy (pooled)
        let mut padded_data = pool.get(in_ch * padded_len);
        for ic in 0..in_ch {
            let src_start = ic * in_len;
            let dst_start = ic * padded_len + pad_left;
            padded_data[dst_start..dst_start + in_len]
                .copy_from_slice(&input.data[src_start..src_start + in_len]);
        }

        // Extract per-tap weight slices (pooled)
        let mut w_slices = pool.get(kernel_size * out_ch * in_ch);
        for k in 0..kernel_size {
            for oc in 0..out_ch {
                for ic in 0..in_ch {
                    w_slices[k * out_ch * in_ch + oc * in_ch + ic] =
                        weight[oc * in_ch * kernel_size + ic * kernel_size + k];
                }
            }
        }

        // Accumulate output (pooled)
        let mut output = pool.get_tensor(1, out_ch, out_len);

        for k in 0..kernel_size {
            let shift = k * dilation;
            let beta = if k == 0 { 0.0f32 } else { 1.0f32 };
            unsafe {
                cblas_sgemm(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_NO_TRANS,
                    out_ch as i32,
                    out_len as i32,
                    in_ch as i32,
                    1.0,
                    w_slices[k * out_ch * in_ch..].as_ptr(),
                    in_ch as i32,
                    padded_data[shift..].as_ptr(),
                    padded_len as i32,
                    beta,
                    output.data.as_mut_ptr(),
                    out_len as i32,
                );
            }
        }

        // Return temp buffers to pool
        pool.put(padded_data);
        pool.put(w_slices);

        // Add bias
        if !bias.is_empty() {
            for oc in 0..out_ch {
                let bias_val = bias[oc];
                let row_start = oc * out_len;
                for ot in 0..out_len {
                    output.data[row_start + ot] += bias_val;
                }
            }
        }

        return output;
    }

    // Fallback: use non-pooled path (rare in DAC decode — only if groups>1 or strided)
    let padded = pad1d_zeros(input, padding, extra_padding);
    conv1d(
        &padded,
        weight,
        bias,
        out_ch,
        in_ch_per_group,
        kernel_size,
        stride,
        dilation,
        groups,
    )
}

/// ConvTranspose1d with buffer reuse from ScratchPool.
/// Only supports dilation=1, groups=1 (all DAC decoder call sites).
fn conv_transpose1d_pooled(
    input: &Tensor3D,
    weight: &[f32],
    bias: &[f32],
    in_ch: usize,
    out_ch: usize,
    kernel_size: usize,
    stride: usize,
    pool: &mut ScratchPool,
) -> Tensor3D {
    let batch = input.d0;
    assert_eq!(input.d1, in_ch);
    let in_len = input.d2;
    let out_len = (in_len - 1) * stride + kernel_size; // dilation=1

    let mut output = pool.get_tensor(batch, out_ch, out_len);

    for b in 0..batch {
        // GEMM: gemm_out = weight^T @ input_batch
        let gemm_m = out_ch * kernel_size;
        let gemm_n = in_len;
        let gemm_k = in_ch;

        let input_offset = b * in_ch * in_len;
        let mut gemm_out = pool.get(gemm_m * gemm_n);

        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_TRANS,
                CBLAS_NO_TRANS,
                gemm_m as i32,
                gemm_n as i32,
                gemm_k as i32,
                1.0,
                weight.as_ptr(),
                gemm_m as i32,
                input.data[input_offset..].as_ptr(),
                in_len as i32,
                0.0,
                gemm_out.as_mut_ptr(),
                gemm_n as i32,
            );
        }

        // col2im: scatter gemm_out into output (dilation=1 fast path)
        let out_b_offset = b * out_ch * out_len;
        for oc in 0..out_ch {
            let out_ch_offset = out_b_offset + oc * out_len;
            let gemm_oc_offset = oc * kernel_size * in_len;
            for k in 0..kernel_size {
                let gemm_row_offset = gemm_oc_offset + k * in_len;
                for it in 0..in_len {
                    let ot = it * stride + k;
                    output.data[out_ch_offset + ot] += gemm_out[gemm_row_offset + it];
                }
            }
        }

        // Add bias
        if !bias.is_empty() {
            for oc in 0..out_ch {
                let bias_val = bias[oc];
                let out_ch_offset = out_b_offset + oc * out_len;
                for ot in 0..out_len {
                    output.data[out_ch_offset + ot] += bias_val;
                }
            }
        }

        pool.put(gemm_out);
    }

    output
}

/// Unpad (trim) a Tensor3D along the last dimension, with buffer reuse.
fn unpad1d_pooled(x: &Tensor3D, pad_left: usize, pad_right: usize, pool: &mut ScratchPool) -> Tensor3D {
    let new_len = x.d2 - pad_left - pad_right;
    let mut out = pool.get_tensor(x.d0, x.d1, new_len);
    for b in 0..x.d0 {
        for c in 0..x.d1 {
            let src_start = (b * x.d1 + c) * x.d2 + pad_left;
            let dst_start = (b * x.d1 + c) * new_len;
            out.data[dst_start..dst_start + new_len]
                .copy_from_slice(&x.data[src_start..src_start + new_len]);
        }
    }
    out
}

/// CausalConvTranspose1d with buffer reuse from ScratchPool.
fn causal_conv_transpose1d_pooled(
    input: &Tensor3D,
    weight: &[f32],
    bias: &[f32],
    in_ch: usize,
    out_ch: usize,
    kernel_size: usize,
    stride: usize,
    pool: &mut ScratchPool,
) -> Tensor3D {
    let x = conv_transpose1d_pooled(input, weight, bias, in_ch, out_ch, kernel_size, stride, pool);
    let pad = kernel_size - stride;
    let padding_right = pad;
    let result = unpad1d_pooled(&x, 0, padding_right, pool);
    pool.put_tensor(x);
    result
}

/// ResidualUnit with buffer reuse from ScratchPool.
fn residual_unit_pooled(
    input: &Tensor3D,
    codec: &CodecBin,
    prefix: &str,
    dim: usize,
    dilation: usize,
    pool: &mut ScratchPool,
) -> Tensor3D {
    // block.0 = Snake1d(dim)
    let alpha0 = codec.load_1d(&format!("{}.block.0.alpha", prefix));
    let x = snake_activation_fast_pooled(input, &alpha0, pool);

    // block.1 = CausalWNConv1d(dim, dim, kernel_size=7, dilation=dilation)
    let (w1, _, _, _) = codec.load_3d(&format!("{}.block.1.conv.weight", prefix));
    let b1 = codec.load_1d(&format!("{}.block.1.conv.bias", prefix));
    let x2 = causal_conv1d_pooled(&x, &w1, &b1, dim, dim, 7, 1, dilation, 1, pool);
    pool.put_tensor(x); // snake output no longer needed

    // block.2 = Snake1d(dim)
    let alpha2 = codec.load_1d(&format!("{}.block.2.alpha", prefix));
    let x3 = snake_activation_fast_pooled(&x2, &alpha2, pool);
    pool.put_tensor(x2); // conv output no longer needed

    // block.3 = CausalWNConv1d(dim, dim, kernel_size=1)
    let (w3, _, _, _) = codec.load_3d(&format!("{}.block.3.conv.weight", prefix));
    let b3 = codec.load_1d(&format!("{}.block.3.conv.bias", prefix));
    let mut y = causal_conv1d_pooled(&x3, &w3, &b3, dim, dim, 1, 1, 1, 1, pool);
    pool.put_tensor(x3); // snake output no longer needed

    // Residual: add input into y in-place (avoids tensor_add allocation)
    let pad = input.d2 as isize - y.d2 as isize;
    if pad > 0 {
        // Causal: only add first y.d2 elements from each channel
        for c in 0..y.d1 {
            let y_start = c * y.d2;
            let x_start = c * input.d2;
            for t in 0..y.d2 {
                y.data[y_start + t] += input.data[x_start + t];
            }
        }
    } else {
        for i in 0..y.data.len() {
            y.data[i] += input.data[i];
        }
    }
    y
}

/// DecoderBlock with buffer reuse from ScratchPool.
fn decoder_block_pooled(
    input: &Tensor3D,
    codec: &CodecBin,
    prefix: &str,
    input_dim: usize,
    output_dim: usize,
    stride: usize,
    pool: &mut ScratchPool,
) -> Tensor3D {
    // block.0 = Snake1d(input_dim)
    let alpha = codec.load_1d(&format!("{}.block.0.alpha", prefix));
    let x = snake_activation_fast_pooled(input, &alpha, pool);

    // block.1 = CausalWNConvTranspose1d
    let kernel_size = 2 * stride;
    let (w, _, _, _) = codec.load_3d(&format!("{}.block.1.conv.weight", prefix));
    let b = codec.load_1d(&format!("{}.block.1.conv.bias", prefix));
    let x2 = causal_conv_transpose1d_pooled(&x, &w, &b, input_dim, output_dim, kernel_size, stride, pool);
    pool.put_tensor(x); // snake output no longer needed

    // block.2 = ResidualUnit(output_dim, dilation=1)
    let x3 = residual_unit_pooled(&x2, codec, &format!("{}.block.2", prefix), output_dim, 1, pool);
    pool.put_tensor(x2); // conv_transpose output no longer needed

    // block.3 = ResidualUnit(output_dim, dilation=3)
    let x4 = residual_unit_pooled(&x3, codec, &format!("{}.block.3", prefix), output_dim, 3, pool);
    pool.put_tensor(x3);

    // block.4 = ResidualUnit(output_dim, dilation=9)
    let x5 = residual_unit_pooled(&x4, codec, &format!("{}.block.4", prefix), output_dim, 9, pool);
    pool.put_tensor(x4);

    x5
}

/// CPU-only DAC decode: identical to dac_decode but uses CPU snake_activation_fast
/// and decoder_block instead of GPU variants. This allows DAC to run on a background
/// thread while the GPU is busy with the next chunk's decode.
/// Uses ScratchPool for buffer reuse to reduce allocation overhead in the decoder blocks.
fn dac_decode_cpu(all_codes: &[Vec<i64>], codec: &CodecBin) -> Vec<f32> {
    let t_len = all_codes.len();

    // Build codes array: [1, 10, T] flattened row-major
    let mut codes_raw: Vec<i64> = vec![0; NUM_CODEBOOKS * t_len];
    for t in 0..t_len {
        for cb in 0..NUM_CODEBOOKS {
            codes_raw[cb * t_len + t] = all_codes[t][cb];
        }
    }

    // Codebook lookup
    let sem_cb = codec.load_flat("quantizer.semantic_quantizer.quantizers.0.codebook.weight");
    let sem_cb_data = sem_cb.0;
    let sem_codebook_size = 4096usize;
    let codebook_dim = 8usize;
    let out_dim = 1024usize;

    let sem_indices: Vec<i64> = (0..t_len)
        .map(|t| codes_raw[0 * t_len + t].min((sem_codebook_size - 1) as i64))
        .collect();
    let sem_embed = codebook_lookup(&sem_indices, &sem_cb_data, sem_codebook_size, codebook_dim);

    let (sem_out_w, _, _, _) = codec.load_3d("quantizer.semantic_quantizer.quantizers.0.out_proj.weight");
    let sem_out_b = codec.load_1d("quantizer.semantic_quantizer.quantizers.0.out_proj.bias");
    let z_q_semantic = out_proj_conv1d(&sem_embed, &sem_out_w, &sem_out_b, out_dim, codebook_dim);

    let res_codebook_size = 1024usize;
    let mut z_q_residual = Tensor3D::zeros(1, out_dim, t_len);
    for cb in 0..9 {
        let cb_name = format!("quantizer.quantizer.quantizers.{}.codebook.weight", cb);
        let cb_data = codec.load_flat(&cb_name).0;
        let indices: Vec<i64> = (0..t_len)
            .map(|t| codes_raw[(cb + 1) * t_len + t].min((res_codebook_size - 1) as i64))
            .collect();
        let embed = codebook_lookup(&indices, &cb_data, res_codebook_size, codebook_dim);
        let out_w_name = format!("quantizer.quantizer.quantizers.{}.out_proj.weight", cb);
        let out_b_name = format!("quantizer.quantizer.quantizers.{}.out_proj.bias", cb);
        let (out_w, _, _, _) = codec.load_3d(&out_w_name);
        let out_b = codec.load_1d(&out_b_name);
        let z_q_i = out_proj_conv1d(&embed, &out_w, &out_b, out_dim, codebook_dim);
        for i in 0..z_q_residual.data.len() {
            z_q_residual.data[i] += z_q_i.data[i];
        }
    }
    let z_q = tensor_add(&z_q_semantic, &z_q_residual);

    // Post-module transformer (CPU-only, no GPU dependency)
    let z_q = quantizer_post_module_transformer(&z_q, &codec, "quantizer.post_module", 1024, 16, 8);

    // Quantizer upsample (CPU-only)
    let z_q = quantizer_upsample(&z_q, &codec, 1024);

    // Decoder (CPU path with ScratchPool for buffer reuse)
    let mut pool = ScratchPool::new();

    let (w0, _, _, _) = codec.load_3d("decoder.model.0.conv.weight");
    let b0 = codec.load_1d("decoder.model.0.conv.bias");
    let mut dx = causal_conv1d_pooled(&z_q, &w0, &b0, 1536, 1024, 7, 1, 1, 1, &mut pool);

    let block_configs: [(usize, usize, usize); 4] = [
        (1536, 768, 8),
        (768, 384, 8),
        (384, 192, 4),
        (192, 96, 2),
    ];
    for (i, (in_dim, out_dim_b, stride)) in block_configs.iter().enumerate() {
        let prev = dx;
        dx = decoder_block_pooled(&prev, &codec, &format!("decoder.model.{}", i + 1), *in_dim, *out_dim_b, *stride, &mut pool);
        pool.put_tensor(prev); // return previous block's output to pool
    }

    // Final Snake (pooled) + Conv (pooled) + Tanh
    let alpha_final = codec.load_1d("decoder.model.5.alpha");
    let snake_out = snake_activation_fast_pooled(&dx, &alpha_final, &mut pool);
    pool.put_tensor(dx);
    let (wf, _, _, _) = codec.load_3d("decoder.model.6.conv.weight");
    let bf = codec.load_1d("decoder.model.6.conv.bias");
    let mut final_conv = causal_conv1d_pooled(&snake_out, &wf, &bf, 1, 96, 7, 1, 1, 1, &mut pool);
    pool.put_tensor(snake_out);
    // Tanh in-place
    for v in final_conv.data.iter_mut() {
        *v = v.tanh();
    }

    final_conv.data
}

fn run_generate(config: &GenerateConfig) {
    println!("=== Generate Mode: End-to-end text-to-speech ===\n");
    if let Some(skip) = config.fast_skip_layer {
        println!("[Area 66] Fast AR layer sensitivity: skipping layer {}", skip);
    }
    let total_start = Instant::now();

    // ========== STEP 1: TOKENIZER ==========
    println!("Step 1: Loading tokenizer...");
    let tokenizer = FishTokenizerRust::load(&config.checkpoint_dir);
    println!("[PHASE] tokenizer {:.0}ms", total_start.elapsed().as_secs_f64() * 1000.0);

    // ========== STEP 2: LOAD REFERENCE CODES ==========
    println!("\nStep 2: Loading reference codes...");
    let ref_file = fs::File::open(&config.reference_codes_path)
        .unwrap_or_else(|e| panic!("Cannot open {}: {}", config.reference_codes_path.display(), e));
    let ref_codes_nd: ndarray::ArrayD<i64> =
        ndarray::ArrayD::<i64>::read_npy(BufReader::new(ref_file))
            .expect("Failed to parse reference codes .npy");
    let ref_shape: Vec<usize> = ref_codes_nd.shape().to_vec();
    println!("  Reference codes shape: {:?}", ref_shape);
    assert_eq!(ref_shape.len(), 2, "Expected 2D reference codes [10, T]");
    assert_eq!(ref_shape[0], NUM_CODEBOOKS, "Expected {} codebooks, got {}", NUM_CODEBOOKS, ref_shape[0]);
    let ref_t_len = ref_shape[1];
    let ref_codes_raw: Vec<i64> = ref_codes_nd.into_raw_vec();
    // Extract reference semantic codes (codebook 0) for leak detection
    let ref_semantic_codes: Vec<i64> = (0..ref_t_len).map(|t| ref_codes_raw[0 * ref_t_len + t]).collect();

    let sanitized_text = sanitize_for_speech(&config.text);
    println!("\nSanitized text ({} chars -> {} chars):\n{}", config.text.len(), sanitized_text.len(), sanitized_text);
    let chunks = chunk_text(&sanitized_text);
    println!("Chunked text: {} chunks [{}]", chunks.len(),
        chunks.iter().map(|(_, b)| b.tag()).collect::<Vec<_>>().join(","));
    for (i, (c, b)) in chunks.iter().enumerate() {
        println!("  [{}] ({}): \"{}\"", i, b.tag(), c);
    }

    println!("[PHASE] ref_codes {:.0}ms", total_start.elapsed().as_secs_f64() * 1000.0);

    // Area 88: Compute ref_prefix_len, global_max_seq, and ref_cache hash early (before GPU/model load)
    // so we can overlap KV allocation and ref_cache file read with model_weights.
    let speaker_tokens = tokenizer.encode("<|speaker:0|>");
    let scale_factor = 1.0 / (NUM_CODEBOOKS as f32 + 1.0).sqrt();
    let ref_text_str = if config.prosody_prefix.is_empty() {
        "After running diagnostics on the Praetor suit, it appears that I can activate optional challenges that, when completed, will assist in upgrading your arsenal at an accelerated pace.".to_string()
    } else {
        format!("{} After running diagnostics on the Praetor suit, it appears that I can activate optional challenges that, when completed, will assist in upgrading your arsenal at an accelerated pace.", config.prosody_prefix)
    };
    let ref_text_tokens = tokenizer.encode(&ref_text_str);
    // ref_prefix_len = 1(interleave) + speaker + ref_text + ref_t_len(semantic codes) + 1(im_end) + speaker
    let ref_prefix_len = 1 + speaker_tokens.len() + ref_text_tokens.len() + ref_t_len + 1 + speaker_tokens.len();
    let max_text_len = chunks.iter()
        .map(|(c, _)| tokenizer.encode(c).len())
        .max()
        .unwrap_or(50)
        .max(50);
    let max_chunk_effective = chunks.iter()
        .map(|(c, _)| ((c.len() as f64 * 4.0).max(50.0) as usize).min(config.max_tokens))
        .max()
        .unwrap_or(200);
    let global_max_seq = ref_prefix_len + max_text_len + max_chunk_effective + 10;
    println!("  KV pre-computed: global_max_seq={} (prefix={} + text={} + effective={} + 10)",
        global_max_seq, ref_prefix_len, max_text_len, max_chunk_effective);

    let ref_cache_hash = compute_ref_cache_hash(&ref_codes_raw, &config.prosody_prefix);
    let cache_path = config.ref_cache.clone().unwrap_or_else(|| {
        let dir = config.reference_codes_path.parent().unwrap_or(std::path::Path::new("."));
        dir.join(format!(".fish_ref_cache_{:016x}.bin", ref_cache_hash))
    });
    // Spawn background thread to read ref_cache file from disk (Area 88: overlaps with model_weights)
    let cache_path_bg = cache_path.clone();
    let ref_cache_thread = std::thread::spawn(move || {
        load_ref_kv_cache(&cache_path_bg, ref_cache_hash)
    });

    // ========== STEP 3: INITIALIZE GPU & LOAD WEIGHTS ==========
    println!("\nStep 3: Initializing GPU and loading weights...");
    let gpu_init_start = Instant::now();
    let gpu = std::sync::Arc::new(GpuContext::new());
    println!("  GPU initialized in {:.1}ms", gpu_init_start.elapsed().as_secs_f64() * 1000.0);
    println!("[PHASE] gpu_init {:.0}ms", total_start.elapsed().as_secs_f64() * 1000.0);

    // Area 88: Allocate KV caches on background thread, overlapping with model weight I/O
    let kv_gpu = std::sync::Arc::clone(&gpu);
    let kv_alloc_thread = std::thread::spawn(move || {
        let kv_start = Instant::now();
        let c0: Vec<GpuSlowKvCache> = (0..N_LAYERS)
            .map(|_| GpuSlowKvCache::new(&kv_gpu, N_LOCAL_HEADS, global_max_seq, HEAD_DIM))
            .collect();
        let c1: Vec<GpuSlowKvCache> = (0..N_LAYERS)
            .map(|_| GpuSlowKvCache::new(&kv_gpu, N_LOCAL_HEADS, global_max_seq, HEAD_DIM))
            .collect();
        let c2: Vec<GpuSlowKvCache> = (0..N_LAYERS)
            .map(|_| GpuSlowKvCache::new(&kv_gpu, N_LOCAL_HEADS, global_max_seq, HEAD_DIM))
            .collect();
        let c3: Vec<GpuSlowKvCache> = (0..N_LAYERS)
            .map(|_| GpuSlowKvCache::new(&kv_gpu, N_LOCAL_HEADS, global_max_seq, HEAD_DIM))
            .collect();
        let freqs = precompute_freqs_cis(global_max_seq, HEAD_DIM, ROPE_BASE);
        println!("  KV caches + freqs allocated in {:.0}ms (background)", kv_start.elapsed().as_secs_f64() * 1000.0);
        (c0, c1, c2, c3, freqs)
    });

    // Area 82: Spawn codec loading immediately after GPU init — runs concurrently with model weight loading
    let codec_export_dir = config.export_dir.clone();
    let codec_gpu = std::sync::Arc::clone(&gpu);
    let codec_thread = std::thread::spawn(move || {
        let codec = std::sync::Arc::new(CodecBin::open(&codec_export_dir));
        // Area 87: Skip warmup_dac_cache() — DacGpuCache::new reads only the ~89 decoder
        // tensors it needs (via load_flat slow path), not all 214.  Quantizer tensors
        // are lazy-loaded on first dac_decode_gpu_f16 call.
        let dac_cache = std::sync::Arc::new(DacGpuCache::new(&codec, &codec_gpu));
        (codec, dac_cache)
    });

    let model = ModelBin::open(&config.export_dir);

    // Area 90: Split embedding load — I/O on main thread, bf16→f32 conversion on background thread
    // overlapping with slow AR I/O. Saves ~80ms by hiding conversion behind SSD reads.
    let emb_io_start = Instant::now();
    let (codebook_bytes, codebook_shape) = model.load_raw_bf16("codebook_embeddings.weight"); // [40960, 1024]
    let (embeddings_bytes, embeddings_shape) = model.load_raw_bf16("embeddings.weight"); // [155776, 1024]
    let emb_io_ms = emb_io_start.elapsed().as_secs_f64() * 1000.0;

    let emb_convert_thread = std::thread::spawn(move || {
        let codebook_f32 = bf16_bytes_to_f32_vec(&codebook_bytes);
        let codebook_2d = Array2::from_shape_vec(
            (codebook_shape[0], codebook_shape[1]), codebook_f32,
        ).expect("reshape codebook_embeddings");
        let embeddings_f32 = bf16_bytes_to_f32_vec(&embeddings_bytes);
        let embeddings_2d = Array2::from_shape_vec(
            (embeddings_shape[0], embeddings_shape[1]), embeddings_f32,
        ).expect("reshape embeddings");
        (codebook_2d, embeddings_2d)
    });

    // Area 93: Bulk-read fast_small (403-520MB) on main thread, sequential after embedding I/O.
    // Reduces SSD contention: thread slices fast tensors from RAM (no SSD), only reads
    // norm+output (304MB at 1401MB) from SSD — 25% less concurrent I/O vs Area 92.
    let fast_bulk_start = Instant::now();
    let mut fast_min_off = u64::MAX;
    let mut fast_max_end = 0u64;
    {
        let fast_tensor_names = {
            let mut names = vec![
                "fast_embeddings.weight".to_string(),
                "fast_norm.weight".to_string(),
                "fast_output.weight".to_string(),
            ];
            for li in 0..N_FAST_LAYERS {
                let p = format!("fast_layers.{}.", li);
                for s in ["attention.wqkv.weight", "attention.wo.weight",
                           "feed_forward.w1.weight", "feed_forward.w3.weight",
                           "feed_forward.w2.weight", "attention_norm.weight", "ffn_norm.weight"] {
                    names.push(format!("{}{}", p, s));
                }
            }
            names
        };
        for name in &fast_tensor_names {
            let (abs_off, n, _) = model.tensor_meta(name);
            fast_min_off = fast_min_off.min(abs_off);
            fast_max_end = fast_max_end.max(abs_off + (n * 2) as u64);
        }
    }
    let fast_bulk_len = (fast_max_end - fast_min_off) as usize;
    let fast_bulk = model.pread_bytes(fast_min_off, fast_bulk_len);
    let fast_bulk_ms = fast_bulk_start.elapsed().as_secs_f64() * 1000.0;
    println!("  Fast bulk read: {:.0}ms ({:.1}MB)", fast_bulk_ms, fast_bulk_len as f64 / 1_048_576.0);

    let fast_model = model.clone_handle();
    let fast_weight_gpu = std::sync::Arc::clone(&gpu);
    let fast_weight_thread = std::thread::spawn(move || {
        let fast_start = Instant::now();

        // Phase 1: Slice fast tensors from pre-read bulk data (RAM only — no SSD)
        let (fast_emb_bytes, fast_emb_shape) = fast_model.slice_raw_bf16(&fast_bulk, fast_min_off, "fast_embeddings.weight");
        let fast_emb_f32 = bf16_bytes_to_f32_vec(fast_emb_bytes);
        let fast_embeddings_2d = Array2::from_shape_vec(
            (fast_emb_shape[0], fast_emb_shape[1]), fast_emb_f32,
        ).expect("reshape fast_embeddings");

        let mut fast_gpu_layers: Vec<GpuFastLayerWeights> = Vec::with_capacity(N_FAST_LAYERS);
        for layer_idx in 0..N_FAST_LAYERS {
            let prefix = format!("fast_layers.{}.", layer_idx);
            let (wqkv_bytes, _) = fast_model.slice_raw_bf16(&fast_bulk, fast_min_off, &format!("{}attention.wqkv.weight", prefix));
            let (wo_bytes, _) = fast_model.slice_raw_bf16(&fast_bulk, fast_min_off, &format!("{}attention.wo.weight", prefix));
            let (w1_bytes, _) = fast_model.slice_raw_bf16(&fast_bulk, fast_min_off, &format!("{}feed_forward.w1.weight", prefix));
            let (w3_bytes, _) = fast_model.slice_raw_bf16(&fast_bulk, fast_min_off, &format!("{}feed_forward.w3.weight", prefix));
            let (w2_bytes, _) = fast_model.slice_raw_bf16(&fast_bulk, fast_min_off, &format!("{}feed_forward.w2.weight", prefix));
            let attn_norm_w = fast_model.slice_1d(&fast_bulk, fast_min_off, &format!("{}attention_norm.weight", prefix));
            let ffn_norm_w = fast_model.slice_1d(&fast_bulk, fast_min_off, &format!("{}ffn_norm.weight", prefix));

            fast_gpu_layers.push(GpuFastLayerWeights {
                wqkv: fast_weight_gpu.upload_bytes(wqkv_bytes),
                wo: fast_weight_gpu.upload_bytes(wo_bytes),
                w1: fast_weight_gpu.upload_bytes(w1_bytes),
                w3: fast_weight_gpu.upload_bytes(w3_bytes),
                w2: fast_weight_gpu.upload_bytes(w2_bytes),
                attn_norm_w: fast_weight_gpu.upload_f32(attn_norm_w.as_slice().unwrap()),
                ffn_norm_w: fast_weight_gpu.upload_f32(ffn_norm_w.as_slice().unwrap()),
            });
        }

        let fast_norm_w = fast_model.slice_1d(&fast_bulk, fast_min_off, "fast_norm.weight");
        let fast_norm_w_buf = fast_weight_gpu.upload_f32(fast_norm_w.as_slice().unwrap());
        let (fast_output_bytes, _) = fast_model.slice_raw_bf16(&fast_bulk, fast_min_off, "fast_output.weight");
        let fast_output_buf = fast_weight_gpu.upload_bytes(fast_output_bytes);

        drop(fast_bulk); // Free ~96MB

        // Phase 2: Read norm+output from SSD (1401-1720MB, non-overlapping with slow AR at 520-1401MB)
        let norm_w = fast_model.load_1d("norm.weight");
        let norm_w_buf = fast_weight_gpu.upload_f32(norm_w.as_slice().unwrap());
        let (output_w_bytes, _) = fast_model.load_raw_bf16("output.weight");
        let row_bytes = DIM * 2;
        let trim_start = TRIM_OFFSET * row_bytes;
        let trim_end = (TRIM_OFFSET + TRIMMED_VOCAB) * row_bytes;
        let output_w_buf = fast_weight_gpu.upload_bytes(&output_w_bytes[trim_start..trim_end]);

        println!("  Fast AR + norm/output loaded in {:.0}ms (bulk-sliced + SSD)",
            fast_start.elapsed().as_secs_f64() * 1000.0);

        (norm_w_buf, output_w_buf, fast_gpu_layers, fast_norm_w_buf, fast_output_buf, fast_embeddings_2d)
    });

    // Upload slow AR layer weights (concurrent with fast_weight_thread and embedding conversion)
    println!("  Embedding I/O: {:.0}ms (conversion in background)", emb_io_ms);
    let upload_start = Instant::now();
    let mut io_ms = 0.0f64;
    let mut upload_ms = 0.0f64;

    // Area 91: Pre-allocated reusable I/O buffers.
    // Each load_raw_bf16 allocates a fresh Vec via mmap (~4-8MB each), incurring kernel
    // syscall overhead for 140 alloc/dealloc cycles. Pre-allocating and reusing buffers
    // keeps data warm in L2 cache for the immediately-following Metal upload.
    let (_, wqkv_n, _) = model.tensor_meta("layers.0.attention.wqkv.weight");
    let (_, wo_n, _) = model.tensor_meta("layers.0.attention.wo.weight");
    let (_, w1_n, _) = model.tensor_meta("layers.0.feed_forward.w1.weight");
    let (_, w3_n, _) = model.tensor_meta("layers.0.feed_forward.w3.weight");
    let (_, w2_n, _) = model.tensor_meta("layers.0.feed_forward.w2.weight");
    let mut wqkv_iobuf = vec![0u8; wqkv_n * 2];
    let mut wo_iobuf = vec![0u8; wo_n * 2];
    let mut w1_iobuf = vec![0u8; w1_n * 2];
    let mut w3_iobuf = vec![0u8; w3_n * 2];
    let mut w2_iobuf = vec![0u8; w2_n * 2];

    let mut gpu_layers: Vec<GpuLayerWeights> = Vec::with_capacity(N_LAYERS);
    for layer_idx in 0..N_LAYERS {
        let prefix = format!("layers.{}.", layer_idx);
        let t0 = Instant::now();

        // Read into pre-allocated buffers (no mmap/munmap per call)
        model.pread_into(&format!("{}attention.wqkv.weight", prefix), &mut wqkv_iobuf);
        model.pread_into(&format!("{}attention.wo.weight", prefix), &mut wo_iobuf);
        model.pread_into(&format!("{}feed_forward.w1.weight", prefix), &mut w1_iobuf);
        model.pread_into(&format!("{}feed_forward.w3.weight", prefix), &mut w3_iobuf);
        model.pread_into(&format!("{}feed_forward.w2.weight", prefix), &mut w2_iobuf);
        let attn_norm_w = model.load_1d(&format!("{}attention_norm.weight", prefix));
        let ffn_norm_w = model.load_1d(&format!("{}ffn_norm.weight", prefix));
        let q_norm_w = model.load_1d(&format!("{}attention.q_norm.weight", prefix));
        let k_norm_w = model.load_1d(&format!("{}attention.k_norm.weight", prefix));
        let t1 = Instant::now();
        io_ms += (t1 - t0).as_secs_f64() * 1000.0;

        let wqkv_gpu = gpu.upload_bytes(&wqkv_iobuf);
        let wo_gpu = gpu.upload_bytes(&wo_iobuf);
        let w1_gpu = gpu.upload_bytes(&w1_iobuf);
        let w3_gpu = gpu.upload_bytes(&w3_iobuf);
        let w2_gpu = gpu.upload_bytes(&w2_iobuf);
        let attn_norm_gpu = gpu.upload_f32(attn_norm_w.as_slice().unwrap());
        let ffn_norm_gpu = gpu.upload_f32(ffn_norm_w.as_slice().unwrap());
        let q_norm_gpu = gpu.upload_f32(q_norm_w.as_slice().unwrap());
        let k_norm_gpu = gpu.upload_f32(k_norm_w.as_slice().unwrap());
        let t2 = Instant::now();
        upload_ms += (t2 - t1).as_secs_f64() * 1000.0;

        // Area 89: Skip bf16→f32 conversion — generate mode uses all-GPU Metal prefill
        gpu_layers.push(GpuLayerWeights {
            wqkv: wqkv_gpu,
            wo: wo_gpu,
            w1: w1_gpu,
            w3: w3_gpu,
            w2: w2_gpu,
            attn_norm_w: attn_norm_gpu,
            ffn_norm_w: ffn_norm_gpu,
            q_norm_w: q_norm_w.to_vec(),
            k_norm_w: k_norm_w.to_vec(),
            q_norm_w_gpu: q_norm_gpu,
            k_norm_w_gpu: k_norm_gpu,
            wqkv_f32: vec![],
            wo_f32: vec![],
            w1_f32: vec![],
            w3_f32: vec![],
            w2_f32: vec![],
        });
    }
    println!("  Slow AR: io={:.0}ms upload={:.0}ms total={:.1}ms",
        io_ms, upload_ms, upload_start.elapsed().as_secs_f64() * 1000.0);

    println!("  Slow AR weight loading: {:.1}ms", gpu_init_start.elapsed().as_secs_f64() * 1000.0);
    println!("[PHASE] model_weights {:.0}ms", total_start.elapsed().as_secs_f64() * 1000.0);

    // Join KV allocation thread (Area 88: ran concurrently with model_weights)
    let (mut slow_kv_caches, mut slow_kv_caches_1, mut slow_kv_caches_2, mut slow_kv_caches_3, freqs_cis) =
        kv_alloc_thread.join().expect("KV alloc thread panicked");

    let phase_detail_start = Instant::now();

    // Pre-allocate scratch buffers (reused across all chunks, layers, and tokens)
    let slow_scratch = SlowDecodeScratch::new(&gpu);
    let fast_scratch = FastDecodeScratch::new(&gpu);
    // Batched scratch buffers for B=2, B=3, and B=4 decode
    let slow_batch2_scratch = SlowDecodeScratchBatch2::new(&gpu);
    let slow_batch3_scratch = SlowDecodeScratchBatch3::new(&gpu);
    let slow_batch4_scratch = SlowDecodeScratchBatch4::new(&gpu);
    let fast_batch2_scratch = FastDecodeScratchBatch::new(&gpu);
    let fast_batch3_scratch = FastDecodeScratchBatch3::new(&gpu);
    let fast_batch4_scratch = FastDecodeScratchBatch4::new(&gpu);
    // Batched logits scratch: pack hidden states, run rms_norm + matvec in one cmd buffer
    // Sized for B=4 (largest batch)
    let logits_h_packed_buf = gpu.alloc_buffer((4 * DIM * std::mem::size_of::<f32>()) as u64);
    let logits_normed_buf = gpu.alloc_buffer((4 * DIM * std::mem::size_of::<f32>()) as u64);
    let logits_packed_buf = gpu.alloc_buffer((4 * TRIMMED_VOCAB * std::mem::size_of::<f32>()) as u64);
    let fast_freqs_cis = precompute_freqs_cis(NUM_CODEBOOKS, FAST_HEAD_DIM, ROPE_BASE);
    // scale_factor and speaker_tokens computed early (Area 88)
    println!("  [detail] scratch+freqs: {:.0}ms", phase_detail_start.elapsed().as_secs_f64() * 1000.0);

    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(config.seed);
    let mut all_audio: Vec<f32> = Vec::new();
    let mut total_tokens = 0usize;
    // Silence gaps between chunks are determined by ChunkBoundary::silence_samples()

    // --dump-chunks: per-chunk statistics accumulator
    // Each entry stores stats that are known at decode time; dac_ms and audio info are filled in
    // when the DAC result is collected.
    struct ChunkStats {
        chunk_idx: usize,
        text: String,
        text_tokens: usize,
        semantic_tokens: usize,
        im_end_step: usize,
        decode_ms: f64,
        prefill_ms: f64,
        semantic_token_ids: Vec<usize>,
        // Filled in when DAC result is collected:
        dac_ms: f64,
        audio_samples: usize,
        audio_duration_s: f64,
    }
    let mut chunk_stats_list: Vec<ChunkStats> = Vec::new();
    let dump_dir = config.output.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."));

    // ========== STEP 4A: REFERENCE PREFIX (once, reused for all chunks) ==========
    println!("\nStep 4A: Building reference prefix...");

    // Build ref_prefix token sequences (ref_text_str and ref_text_tokens computed early in Area 88)
    let mut ref_prefix_row0: Vec<i64> = Vec::new();
    ref_prefix_row0.push(tokenizer.interleave_id as i64);
    for &t in &speaker_tokens { ref_prefix_row0.push(t as i64); }
    for &t in &ref_text_tokens { ref_prefix_row0.push(t as i64); }
    let vq_start = ref_prefix_row0.len();
    for t in 0..ref_t_len {
        ref_prefix_row0.push(ref_codes_raw[0 * ref_t_len + t] + SEMANTIC_BEGIN_ID);
    }
    let vq_end = ref_prefix_row0.len();
    ref_prefix_row0.push(tokenizer.im_end_id as i64);
    for &t in &speaker_tokens { ref_prefix_row0.push(t as i64); }
    assert_eq!(ref_prefix_row0.len(), ref_prefix_len);
    println!("  Reference prefix: {} tokens ({} ref_text + vq range {}..{})", ref_prefix_len, ref_text_tokens.len(), vq_start, vq_end);

    // Multi-codebook version for the reference prefix
    let mut ref_prefix_multi: Vec<Vec<i64>> = vec![vec![0i64; ref_prefix_len]; NUM_CODEBOOKS + 1];
    for t in 0..ref_prefix_len { ref_prefix_multi[0][t] = ref_prefix_row0[t]; }
    for cb in 0..NUM_CODEBOOKS {
        for t_offset in 0..ref_t_len {
            let pos = vq_start + t_offset;
            ref_prefix_multi[cb + 1][pos] = ref_codes_raw[cb * ref_t_len + t_offset];
        }
    }

    // Area 90: Join embedding conversion thread (ran concurrently with slow AR I/O + upload)
    let (codebook_embeddings_2d, embeddings) = emb_convert_thread.join().expect("embedding conversion thread panicked");

    // Compute embeddings for reference prefix (includes codebook embeddings for semantic tokens)
    let mut x_ref = Array2::<f32>::zeros((ref_prefix_len, DIM));
    for t in 0..ref_prefix_len {
        let token_id = ref_prefix_multi[0][t] as usize;
        for d in 0..DIM {
            x_ref[[t, d]] = embeddings[[token_id, d]];
        }
        let is_semantic = token_id >= tokenizer.semantic_begin_id
            && token_id <= (tokenizer.semantic_begin_id + 4095);
        if is_semantic {
            let mut vq_sum = vec![0.0f32; DIM];
            for cb in 0..NUM_CODEBOOKS {
                let cb_token = ref_prefix_multi[cb + 1][t] as usize;
                let emb_row = cb * CODEBOOK_SIZE + cb_token;
                for d in 0..DIM {
                    vq_sum[d] += codebook_embeddings_2d[[emb_row, d]];
                }
            }
            for d in 0..DIM {
                x_ref[[t, d]] = (x_ref[[t, d]] + vq_sum[d]) * scale_factor;
            }
        }
    }

    // KV caches and freqs_cis already allocated early (Area 88)

    // Allocate PrefillScratch (needed even for cache-hit path, used later in text prefill)
    let prefill_scratch = PrefillScratch::new(&gpu, global_max_seq);

    // Area 88: Join ref_cache background read thread (started before model_weights)
    let (kv_snapshot, kv_snapshot_breath, breath_prefix_len_effective) = {
        let cached = ref_cache_thread.join().expect("ref_cache read thread panicked");
        if let Some((snap, breath_snap)) = cached {
            let breath_len = breath_snap.len;
            println!("  Loaded cached KV state from {} ({} + {} positions)", cache_path.display(), snap.len, breath_len);
            (snap, breath_snap, breath_len)
        } else {
            // Cache miss — do prefill and save
            let ref_prefill_start = Instant::now();
            let ref_freqs: Vec<f32> = freqs_cis
                .slice(s![0..ref_prefix_len, .., ..])
                .iter()
                .cloned()
                .collect();
            let ref_freqs_gpu = gpu.upload_f32(&ref_freqs);

            let x_ref_flat = x_ref.as_slice().unwrap();
            let mut x_gpu_a = gpu.upload_f32(x_ref_flat);
            let mut x_gpu_b = gpu.alloc_buffer((ref_prefix_len * DIM * 4) as u64);

            for layer_idx in 0..N_LAYERS {
                prefill_slow_layer_gpu_metal(
                    &gpu,
                    &x_gpu_a,
                    &x_gpu_b,
                    &gpu_layers[layer_idx],
                    &prefill_scratch,
                    &mut slow_kv_caches[layer_idx],
                    &ref_freqs_gpu,
                    ref_prefix_len as u32,
                    layer_idx,
                );
                std::mem::swap(&mut x_gpu_a, &mut x_gpu_b);
            }
            let x_ref_out_flat = gpu.read_f32(&x_gpu_a, ref_prefix_len * DIM);
            let _x_ref_out = Array2::from_shape_vec((ref_prefix_len, DIM), x_ref_out_flat)
                .expect("reshape ref prefill output");
            let ref_prefill_ms = ref_prefill_start.elapsed().as_secs_f64() * 1000.0;
            println!("  Reference prefill (GPU): {:.0}ms ({} tokens, once)", ref_prefill_ms, ref_prefix_len);

            let kv_snapshot = snapshot_kv_caches(&slow_kv_caches);
            println!("  KV snapshot taken ({} layers, {} positions each)", N_LAYERS, ref_prefix_len);

            // Build breath prefix
            let breath_ref_text_str = if config.prosody_prefix.is_empty() {
                "[quick breath] After running diagnostics on the Praetor suit, it appears that I can activate optional challenges that, when completed, will assist in upgrading your arsenal at an accelerated pace.".to_string()
            } else {
                format!("{} [quick breath] After running diagnostics on the Praetor suit, it appears that I can activate optional challenges that, when completed, will assist in upgrading your arsenal at an accelerated pace.", config.prosody_prefix)
            };
            let breath_ref_tokens = tokenizer.encode(&breath_ref_text_str);
            let breath_prefix_row0 = {
                let mut v: Vec<i64> = Vec::new();
                v.push(tokenizer.interleave_id as i64);
                for &t in &speaker_tokens { v.push(t as i64); }
                for &t in &breath_ref_tokens { v.push(t as i64); }
                let vqs = v.len();
                for t in 0..ref_t_len {
                    v.push(ref_codes_raw[0 * ref_t_len + t] + SEMANTIC_BEGIN_ID);
                }
                v.push(tokenizer.im_end_id as i64);
                for &t in &speaker_tokens { v.push(t as i64); }
                (v, vqs)
            };
            let breath_vq_start = breath_prefix_row0.1;
            let breath_prefix_row0 = breath_prefix_row0.0;
            let breath_prefix_len = breath_prefix_row0.len();

            let mut breath_prefix_multi: Vec<Vec<i64>> = vec![vec![0i64; breath_prefix_len]; NUM_CODEBOOKS + 1];
            for t in 0..breath_prefix_len { breath_prefix_multi[0][t] = breath_prefix_row0[t]; }
            for cb in 0..NUM_CODEBOOKS {
                for t_offset in 0..ref_t_len {
                    let pos = breath_vq_start + t_offset;
                    breath_prefix_multi[cb + 1][pos] = ref_codes_raw[cb * ref_t_len + t_offset];
                }
            }

            let mut x_breath = Array2::<f32>::zeros((breath_prefix_len, DIM));
            for t in 0..breath_prefix_len {
                let token_id = breath_prefix_multi[0][t] as usize;
                for d in 0..DIM { x_breath[[t, d]] = embeddings[[token_id, d]]; }
                let is_semantic = token_id >= tokenizer.semantic_begin_id
                    && token_id <= (tokenizer.semantic_begin_id + 4095);
                if is_semantic {
                    let mut vq_sum = vec![0.0f32; DIM];
                    for cb in 0..NUM_CODEBOOKS {
                        let cb_token = breath_prefix_multi[cb + 1][t] as usize;
                        let emb_row = cb * CODEBOOK_SIZE + cb_token;
                        for d in 0..DIM { vq_sum[d] += codebook_embeddings_2d[[emb_row, d]]; }
                    }
                    for d in 0..DIM { x_breath[[t, d]] = (x_breath[[t, d]] + vq_sum[d]) * scale_factor; }
                }
            }

            // Prefill breath prefix through all layers
            for cache in slow_kv_caches.iter_mut() { cache.len = 0; }
            let breath_freqs: Vec<f32> = freqs_cis
                .slice(s![0..breath_prefix_len, .., ..])
                .iter().cloned().collect();
            let breath_freqs_gpu = gpu.upload_f32(&breath_freqs);
            let x_breath_flat = x_breath.as_slice().unwrap();
            let mut x_gpu_a = gpu.upload_f32(x_breath_flat);
            let mut x_gpu_b = gpu.alloc_buffer((breath_prefix_len * DIM * 4) as u64);
            for layer_idx in 0..N_LAYERS {
                prefill_slow_layer_gpu_metal(
                    &gpu, &x_gpu_a, &x_gpu_b, &gpu_layers[layer_idx], &prefill_scratch,
                    &mut slow_kv_caches[layer_idx], &breath_freqs_gpu,
                    breath_prefix_len as u32, layer_idx,
                );
                std::mem::swap(&mut x_gpu_a, &mut x_gpu_b);
            }
            let kv_snapshot_breath = snapshot_kv_caches(&slow_kv_caches);
            let breath_prefix_len_effective = breath_prefix_len;
            println!("  Breath prefix: {} tokens, KV snapshot taken", breath_prefix_len);

            // Save cache to disk
            save_ref_kv_cache(&cache_path, ref_cache_hash, &kv_snapshot, &kv_snapshot_breath)
                .unwrap_or_else(|e| eprintln!("Warning: failed to save ref KV cache: {}", e));
            println!("  Saved KV cache to {}", cache_path.display());

            (kv_snapshot, kv_snapshot_breath, breath_prefix_len_effective)
        }
    };

    let effective_prefix_len = ref_prefix_len;
    println!("[PHASE] ref_cache {:.0}ms", total_start.elapsed().as_secs_f64() * 1000.0);

    // Join codec background thread (Area 80: ran concurrently with ref cache)
    let (codec, dac_cache) = codec_thread.join().expect("codec background thread panicked");
    println!("[PHASE] codec {:.0}ms", total_start.elapsed().as_secs_f64() * 1000.0);

    // Join fast weight loading thread (Area 86: ran concurrently with ref_cache)
    let (norm_w_buf, output_w_buf, fast_gpu_layers, fast_norm_w_buf, fast_output_buf, fast_embeddings_2d) =
        fast_weight_thread.join().expect("fast weight thread panicked");
    println!("[PHASE] ready {:.0}ms", total_start.elapsed().as_secs_f64() * 1000.0);

    // ========== STEP 4B: GENERATE CHUNKS IN BATCHED GROUPS ==========
    // Batched decode: process up to 4 chunks simultaneously using bf16_matvec_batch4.
    // Weight reads are shared across batch elements (~4x effective throughput for weight-bound ops).
    // Concurrent DAC: spawn all per-group DAC jobs without blocking.
    // DAC uses gpu.dac_queue (separate from decode's gpu.queue) — no GPU contention.
    // Old serialization (2.3x regression) was from CPU cblas_sgemm DAC; now GPU f16.
    let mut pending_dacs: Vec<(usize, std::thread::JoinHandle<(Vec<f32>, f64)>)> = Vec::new();

    // Pre-allocate fast KV caches for all 4 batch elements (reused across groups)
    let mut fast_kv_caches_0: Vec<GpuFastKvCache> = (0..N_FAST_LAYERS).map(|_| GpuFastKvCache::new(&gpu)).collect();
    let mut fast_kv_caches_1: Vec<GpuFastKvCache> = (0..N_FAST_LAYERS).map(|_| GpuFastKvCache::new(&gpu)).collect();
    let mut fast_kv_caches_2: Vec<GpuFastKvCache> = (0..N_FAST_LAYERS).map(|_| GpuFastKvCache::new(&gpu)).collect();
    let mut fast_kv_caches_3: Vec<GpuFastKvCache> = (0..N_FAST_LAYERS).map(|_| GpuFastKvCache::new(&gpu)).collect();

    // Pre-compute fast freq slices (same every step, shared across all elements)
    let fast_freq_slices: Vec<Vec<f32>> = (0..NUM_CODEBOOKS)
        .map(|cb| fast_freqs_cis.slice(s![cb..cb + 1, .., ..]).iter().cloned().collect())
        .collect();

    let active_codebooks = if config.num_codebooks_override > 0 {
        config.num_codebooks_override
    } else {
        NUM_CODEBOOKS
    };

    // Smart chunk pairing: sort chunks by estimated token count (descending) so that
    // similar-length chunks are grouped together in groups of 4, minimizing wasted batched
    // decode steps when one element finishes early. Track original indices for correct
    // audio reassembly order.
    let mut sorted_chunk_indices: Vec<usize> = (0..chunks.len()).collect();
    // Skip smart pairing when dump-chunks is active (serve.py streams chunks in order)
    if !config.dump_chunks {
        sorted_chunk_indices.sort_by(|&a, &b| chunks[b].0.len().cmp(&chunks[a].0.len()));
    }
    let sorted_triplets: Vec<Vec<usize>> = sorted_chunk_indices
        .chunks(4)
        .map(|c| c.to_vec())
        .collect();
    println!("  Smart chunk pairing: {} groups from {} chunks (sorted by length, B<=4)",
        sorted_triplets.len(), chunks.len());
    for (i, group) in sorted_triplets.iter().enumerate() {
        let lens: Vec<usize> = group.iter().map(|&ci| chunks[ci].0.len()).collect();
        println!("    Group {}: chunks {:?} (char lens: {:?})", i, group.iter().map(|ci| ci + 1).collect::<Vec<_>>(), lens);
    }

    // Buffer DAC results by original chunk index for correct reassembly order
    let mut chunk_audio_results: Vec<Option<Vec<f32>>> = vec![None; chunks.len()];

    let mut triplet_group_idx = 0usize;
    while triplet_group_idx < sorted_triplets.len() {
        let chunk_indices: Vec<usize> = sorted_triplets[triplet_group_idx].clone();
        let batch_size = chunk_indices.len();
        println!("\n========== Triplet {}: chunks {:?} of {} (B={}) ==========",
            triplet_group_idx, chunk_indices.iter().map(|ci| ci + 1).collect::<Vec<usize>>(), chunks.len(), batch_size);

        // NOTE: All pending DACs run concurrently on dac_queue while decode uses gpu.queue.
        // No collection here or in the element loop — all DACs collected after the main loop.

        // Per-element state arrays (indexed 0..batch_size)
        let mut elem_last_hidden: Vec<Vec<f32>> = Vec::new();
        let mut elem_current_logits: Vec<Vec<f32>> = Vec::new();
        let mut elem_chunk_codes: Vec<Vec<Vec<i64>>> = Vec::new();
        let mut elem_current_pos: Vec<usize> = Vec::new();
        let mut elem_last_semantic: Vec<usize> = Vec::new();
        let mut elem_repeat_count: Vec<usize> = Vec::new();
        let mut elem_prev_tokens_2d: Vec<Vec<Vec<usize>>> = Vec::new();
        let mut elem_finished: Vec<bool> = Vec::new();
        let mut elem_text_len: Vec<usize> = Vec::new();
        let mut elem_effective_max: Vec<usize> = Vec::new();
        let mut elem_min_tokens: Vec<usize> = Vec::new();
        let mut elem_restore_prefill_ms: Vec<f64> = Vec::new();
        let mut elem_dac_spawned: Vec<bool> = vec![false; batch_size];
        const MAX_REPEAT: usize = 20;

        let _triplet_start_time = Instant::now();

        // Phase 1: Setup each element (restore KV, prefill, compute initial logits)
        let all_kv_caches: [&mut Vec<GpuSlowKvCache>; 4] = unsafe {
            [
                &mut *(&mut slow_kv_caches as *mut Vec<GpuSlowKvCache>),
                &mut *(&mut slow_kv_caches_1 as *mut Vec<GpuSlowKvCache>),
                &mut *(&mut slow_kv_caches_2 as *mut Vec<GpuSlowKvCache>),
                &mut *(&mut slow_kv_caches_3 as *mut Vec<GpuSlowKvCache>),
            ]
        };

        for elem in 0..batch_size {
            let chunk_idx = chunk_indices[elem];
            let (chunk_text, _chunk_boundary) = &chunks[chunk_idx];
            println!("\n  --- Setup chunk {}/{}: \"{}\" ---", chunk_idx + 1, chunks.len(), chunk_text);

            let chunk_start = Instant::now();

            // Restore KV caches from snapshot
            let (active_snapshot, active_prefix_len) = if chunk_idx == 0 {
                (&kv_snapshot_breath, breath_prefix_len_effective)
            } else {
                (&kv_snapshot, effective_prefix_len)
            };
            restore_kv_caches(all_kv_caches[elem], active_snapshot);

            // Encode and prefill text tokens
            let text_tokens = tokenizer.encode(chunk_text);
            let text_len = text_tokens.len();
            // Debug: show text token IDs
            println!("  [DEBUG-TOKENS] chunk {}: {} text tokens, ids: {:?}", chunk_idx + 1, text_len, &text_tokens);
            elem_text_len.push(text_len);

            let chunk_max_tokens = (chunk_text.len() as f64 * 4.0).max(50.0) as usize;
            elem_effective_max.push(chunk_max_tokens.min(config.max_tokens));
            // Suppress <im_end> until enough tokens to cover the text (~1.0 tokens/char).
            let min_toks = (chunk_text.len() as f64 * 1.2).max(10.0) as usize;
            elem_min_tokens.push(min_toks);
            let truncated_text: String = if chunk_text.len() > 60 { format!("{}...", &chunk_text[..57]) } else { chunk_text.to_string() };
            println!("  [DIAG] chunk={} chars={} min_tokens={} max_tokens={} text=\"{}\"",
                chunk_idx + 1, chunk_text.len(), min_toks, chunk_max_tokens.min(config.max_tokens), truncated_text);

            let mut x_text = Array2::<f32>::zeros((text_len, DIM));
            for (t, &token_id) in text_tokens.iter().enumerate() {
                for d in 0..DIM {
                    x_text[[t, d]] = embeddings[[token_id as usize, d]];
                }
            }

            let text_freqs: Vec<f32> = freqs_cis
                .slice(s![active_prefix_len..active_prefix_len + text_len, .., ..])
                .iter()
                .cloned()
                .collect();
            let text_freqs_gpu = gpu.upload_f32(&text_freqs);

            let x_text_flat = x_text.as_slice().unwrap();
            let mut xt_gpu_a = gpu.upload_f32(x_text_flat);
            let mut xt_gpu_b = gpu.alloc_buffer((text_len * DIM * 4) as u64);

            for layer_idx in 0..N_LAYERS {
                prefill_slow_layer_gpu_with_cache_metal(
                    &gpu, &xt_gpu_a, &xt_gpu_b,
                    &gpu_layers[layer_idx], &prefill_scratch,
                    &mut all_kv_caches[elem][layer_idx],
                    &text_freqs_gpu, text_len as u32, layer_idx,
                );
                std::mem::swap(&mut xt_gpu_a, &mut xt_gpu_b);
            }
            let x_text_out_flat = gpu.read_f32(&xt_gpu_a, text_len * DIM);
            let x_text = Array2::from_shape_vec((text_len, DIM), x_text_out_flat)
                .expect("reshape text prefill output");

            let prompt_len = active_prefix_len + text_len;

            // Initial logits from last hidden state
            let last_hidden: Vec<f32> = x_text.row(text_len - 1).to_vec();
            let hidden_buf = gpu.upload_f32(&last_hidden);
            let normed_buf = gpu.alloc_buffer((DIM * 4) as u64);
            gpu.gpu_rms_norm(&hidden_buf, &norm_w_buf, &normed_buf, 1, DIM as u32, NORM_EPS);
            let hidden_normed = gpu.read_f32(&normed_buf, DIM);
            let current_logits = gpu.matvec_f32(&output_w_buf, &hidden_normed, TRIMMED_VOCAB, DIM);

            let restore_prefill_ms = chunk_start.elapsed().as_secs_f64() * 1000.0;
            println!("  Restore + text prefill (GPU): {:.0}ms ({} text tokens)", restore_prefill_ms, text_len);

            elem_last_hidden.push(last_hidden);
            elem_current_logits.push(current_logits);
            elem_chunk_codes.push(Vec::new());
            elem_current_pos.push(prompt_len);
            elem_last_semantic.push(0);
            elem_repeat_count.push(0);
            elem_prev_tokens_2d.push(vec![Vec::new(); NUM_CODEBOOKS + 1]);
            elem_finished.push(false);
            elem_restore_prefill_ms.push(restore_prefill_ms);
        }

        // Phase 2: Batched autoregressive decode loop
        // All active elements step together. When one finishes, batch size degrades.
        let gen_start = Instant::now();
        let max_steps = *elem_effective_max.iter().max().unwrap();
        let mut steps_at_b4: usize = 0;
        let mut steps_at_b3: usize = 0;
        let mut steps_at_b2: usize = 0;
        let mut steps_at_b1: usize = 0;

        for step in 0..max_steps {
            // Count active elements
            let active_count = elem_finished.iter().filter(|&&f| !f).count();
            if active_count == 0 { break; }

            // Collect active element indices
            let active_elems: Vec<usize> = (0..batch_size).filter(|&e| !elem_finished[e]).collect();

            // Step 1: Sample semantic token for each active element
            let mut step_semantic_tokens: Vec<usize> = vec![0; batch_size];
            let mut step_is_semantic: Vec<bool> = vec![false; batch_size];
            let mut step_codebook_0: Vec<i64> = vec![0; batch_size];

            for &elem in &active_elems {
                if step >= elem_effective_max[elem] {
                    elem_finished[elem] = true;
                    let chunk_idx = chunk_indices[elem];
                    println!("  [B{}] Chunk {} max tokens cap ({}) reached. Stopping.",
                        elem, chunk_idx + 1, elem_effective_max[elem]);
                    continue;
                }

                let logits = &mut elem_current_logits[elem];
                if step < elem_min_tokens[elem] {
                    logits[tokenizer.im_end_id - TRIM_OFFSET] = f32::NEG_INFINITY;
                }

                let sem_hist = &elem_prev_tokens_2d[elem][0];
                let sem_window_orig: &[usize] = &sem_hist[sem_hist.len().saturating_sub(4)..];
                let sem_window_trimmed: Vec<usize> = sem_window_orig.iter()
                    .map(|&id| id - TRIM_OFFSET)
                    .collect();
                let trimmed_index = sample_logits(
                    logits, config.temperature, config.top_k, config.top_p,
                    &mut rng,
                    if sem_window_trimmed.is_empty() { None } else { Some(&sem_window_trimmed) },
                );
                let semantic_token = trimmed_index + TRIM_OFFSET;
                elem_prev_tokens_2d[elem][0].push(semantic_token);
                step_semantic_tokens[elem] = semantic_token;

                // DEBUG: print every token with repeat indicator
                {
                    let is_repeat = semantic_token == elem_last_semantic[elem] && step > 0;
                    let is_sem = semantic_token >= tokenizer.semantic_begin_id
                        && semantic_token <= tokenizer.semantic_begin_id + 4095;
                    println!("  [B{}] chunk={} step={}: tok={} {}{}",
                        elem, chunk_indices[elem] + 1, step, semantic_token,
                        if is_sem { "SEM" } else { "non-sem" },
                        if is_repeat { " REPEAT" } else { "" });
                }

                if semantic_token == tokenizer.im_end_id {
                    println!("  [B{}] Chunk {} step {}: <im_end>. {} tokens generated.",
                        elem, chunk_indices[elem] + 1, step, elem_chunk_codes[elem].len());
                    elem_finished[elem] = true;
                    continue;
                }

                // Repetition bailout
                if semantic_token == elem_last_semantic[elem] {
                    elem_repeat_count[elem] += 1;
                    if elem_repeat_count[elem] >= MAX_REPEAT {
                        println!("  [B{}] Chunk {} step {}: repetition bailout.",
                            elem, chunk_indices[elem] + 1, step);
                        elem_finished[elem] = true;
                        continue;
                    }
                } else {
                    elem_repeat_count[elem] = 0;
                    elem_last_semantic[elem] = semantic_token;
                }

                let is_semantic = semantic_token >= tokenizer.semantic_begin_id
                    && semantic_token <= tokenizer.semantic_begin_id + 4095;
                step_is_semantic[elem] = is_semantic;
                step_codebook_0[elem] = if is_semantic {
                    (semantic_token - tokenizer.semantic_begin_id) as i64
                } else {
                    0i64
                };
            }

            // Spawn DAC immediately for any newly-finished elements (mid-decode)
            for &elem in &active_elems {
                if elem_finished[elem] && !elem_dac_spawned[elem] && !elem_chunk_codes[elem].is_empty() {
                    let final_codes = elem_chunk_codes[elem].clone();
                    let codec_clone = std::sync::Arc::clone(&codec);
                    let gpu_clone = std::sync::Arc::clone(&gpu);
                    let dac_cache_clone = std::sync::Arc::clone(&dac_cache);
                    let dac_start = Instant::now();
                    let chunk_idx = chunk_indices[elem];
                    println!("  [Pipeline] Early DAC spawn for chunk {} at step {} (mid-decode)...", chunk_idx + 1, step);
                    let dump_dir_clone = dump_dir.clone();
                    let do_dump = config.dump_chunks;
                    let dac_chunk_idx = chunk_idx;
                    let dac_num_steps = elem_chunk_codes[elem].len();
                    let handle = std::thread::spawn(move || {
                        let audio = dac_decode_gpu_f16(&final_codes, &codec_clone, &gpu_clone, true, &dac_cache_clone);
                        let dac_ms = dac_start.elapsed().as_secs_f64() * 1000.0;
                        {
                            let peak_abs = audio.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
                            let trailing_near_zero = audio.iter().rev().take_while(|&&s| s.abs() < 0.001).count();
                            println!("  [DEBUG-DAC] Chunk {} => {} codebook steps -> {} samples ({:.2}s) | peak={:.4} | trailing_silent={} ({:.2}s)",
                                dac_chunk_idx + 1, dac_num_steps, audio.len(),
                                audio.len() as f64 / 44100.0,
                                peak_abs, trailing_near_zero,
                                trailing_near_zero as f64 / 44100.0);
                        }
                        if do_dump {
                            let chunk_wav_path = dump_dir_clone.join(format!("chunk_{:02}.wav", dac_chunk_idx));
                            write_wav(&chunk_wav_path, &audio, 44100);
                            if let Ok(meta) = std::fs::metadata(&chunk_wav_path) {
                                println!("  [dump-chunks] Wrote {} ({} bytes)", chunk_wav_path.display(), meta.len());
                            } else {
                                println!("  [dump-chunks] Wrote {}", chunk_wav_path.display());
                            }
                        }
                        (audio, dac_ms)
                    });
                    pending_dacs.push((chunk_idx, handle));
                    elem_dac_spawned[elem] = true;
                }
            }

            // Recount active after sampling (some may have finished)
            let active_elems: Vec<usize> = (0..batch_size).filter(|&e| !elem_finished[e]).collect();
            let active_count = active_elems.len();
            if active_count == 0 { break; }

            // Step 2: Fast AR codebooks — batched by active count
            let mut step_codebook_indices: Vec<Vec<i64>> = vec![Vec::new(); batch_size];

            match active_count {
                4 => {
                    // B=4 fast AR
                    let (cb0, cb1, cb2, cb3) = generate_codebooks_batch4(
                        &gpu,
                        &elem_last_hidden[active_elems[0]],
                        &elem_last_hidden[active_elems[1]],
                        &elem_last_hidden[active_elems[2]],
                        &elem_last_hidden[active_elems[3]],
                        step_codebook_0[active_elems[0]],
                        step_codebook_0[active_elems[1]],
                        step_codebook_0[active_elems[2]],
                        step_codebook_0[active_elems[3]],
                        &fast_gpu_layers, &fast_freq_slices,
                        &mut fast_kv_caches_0, &mut fast_kv_caches_1, &mut fast_kv_caches_2, &mut fast_kv_caches_3,
                        &fast_batch4_scratch,
                        &fast_embeddings_2d,
                        &fast_norm_w_buf, &fast_output_buf,
                        active_codebooks,
                        config.temperature, config.top_k, config.top_p,
                        &mut rng,
                        &elem_prev_tokens_2d[active_elems[0]],
                        &elem_prev_tokens_2d[active_elems[1]],
                        &elem_prev_tokens_2d[active_elems[2]],
                        &elem_prev_tokens_2d[active_elems[3]],
                        step,
                        config.fast_skip_layer,
                    );
                    step_codebook_indices[active_elems[0]] = cb0;
                    step_codebook_indices[active_elems[1]] = cb1;
                    step_codebook_indices[active_elems[2]] = cb2;
                    step_codebook_indices[active_elems[3]] = cb3;
                }
                3 => {
                    // B=3 fast AR
                    let (cb0, cb1, cb2) = generate_codebooks_batch3(
                        &gpu,
                        &elem_last_hidden[active_elems[0]],
                        &elem_last_hidden[active_elems[1]],
                        &elem_last_hidden[active_elems[2]],
                        step_codebook_0[active_elems[0]],
                        step_codebook_0[active_elems[1]],
                        step_codebook_0[active_elems[2]],
                        &fast_gpu_layers, &fast_freq_slices,
                        &mut fast_kv_caches_0, &mut fast_kv_caches_1, &mut fast_kv_caches_2,
                        &fast_batch3_scratch,
                        &fast_embeddings_2d,
                        &fast_norm_w_buf, &fast_output_buf,
                        active_codebooks,
                        config.temperature, config.top_k, config.top_p,
                        &mut rng,
                        &elem_prev_tokens_2d[active_elems[0]],
                        &elem_prev_tokens_2d[active_elems[1]],
                        &elem_prev_tokens_2d[active_elems[2]],
                        step,
                        config.fast_skip_layer,
                    );
                    step_codebook_indices[active_elems[0]] = cb0;
                    step_codebook_indices[active_elems[1]] = cb1;
                    step_codebook_indices[active_elems[2]] = cb2;
                }
                2 => {
                    // B=2 fast AR
                    let (cb0, cb1) = generate_codebooks_batch2(
                        &gpu,
                        &elem_last_hidden[active_elems[0]],
                        &elem_last_hidden[active_elems[1]],
                        step_codebook_0[active_elems[0]],
                        step_codebook_0[active_elems[1]],
                        &fast_gpu_layers, &fast_freq_slices,
                        &mut fast_kv_caches_0, &mut fast_kv_caches_1,
                        &fast_batch2_scratch,
                        &fast_embeddings_2d,
                        &fast_norm_w_buf, &fast_output_buf,
                        active_codebooks,
                        config.temperature, config.top_k, config.top_p,
                        &mut rng,
                        &elem_prev_tokens_2d[active_elems[0]],
                        &elem_prev_tokens_2d[active_elems[1]],
                        step,
                        config.fast_skip_layer,
                    );
                    step_codebook_indices[active_elems[0]] = cb0;
                    step_codebook_indices[active_elems[1]] = cb1;
                }
                1 => {
                    // B=1 fast AR (single-element, unbatched)
                    let e = active_elems[0];
                    for cache in fast_kv_caches_0.iter_mut() { cache.reset(); }

                    let _fast_h = run_fast_decode_all_layers_gpu(
                        &gpu, &elem_last_hidden[e], &fast_gpu_layers, &fast_freq_slices[0],
                        &mut fast_kv_caches_0, 0, &fast_scratch, step,
                        None, None,
                        config.fast_skip_layer,
                    );
                    let mut codebook_indices: Vec<i64> = vec![step_codebook_0[e]];
                    elem_prev_tokens_2d[e][1].push(step_codebook_0[e] as usize);

                    for codebook_idx in 1..active_codebooks {
                        let prev_token = *codebook_indices.last().unwrap() as usize;
                        let emb: Vec<f32> = fast_embeddings_2d.row(prev_token).to_vec();
                        let fast_logits = run_fast_decode_all_layers_gpu(
                            &gpu, &emb, &fast_gpu_layers, &fast_freq_slices[codebook_idx],
                            &mut fast_kv_caches_0, codebook_idx, &fast_scratch, step,
                            Some(&fast_norm_w_buf), Some(&fast_output_buf),
                            config.fast_skip_layer,
                        );
                        let cb_row = &elem_prev_tokens_2d[e][codebook_idx + 1];
                        let cb_window = &cb_row[cb_row.len().saturating_sub(16)..];
                        let token = sample_logits(&fast_logits, config.temperature, config.top_k, config.top_p, &mut rng,
                            if cb_window.is_empty() { None } else { Some(cb_window) });
                        codebook_indices.push(token as i64);
                        elem_prev_tokens_2d[e][codebook_idx + 1].push(token);
                    }
                    while codebook_indices.len() < NUM_CODEBOOKS {
                        codebook_indices.push(0);
                    }
                    step_codebook_indices[e] = codebook_indices;
                }
                _ => unreachable!(),
            }
            // Step 3: Store codebook results and update prev_tokens_2d for batched elements
            for &elem in &active_elems {
                let cb = &step_codebook_indices[elem];
                if cb.is_empty() { continue; }

                // For batched paths (B=2/B=3), generate_codebooks already handles prev_tokens_2d internally,
                // but we still need to update our local tracking for subsequent steps' rep penalty.
                // Actually, generate_codebooks_batch* uses the prev_tokens_2d slices passed in but does NOT
                // mutate them. We need to update them here.
                if active_count > 1 {
                    elem_prev_tokens_2d[elem][1].push(cb[0] as usize);
                    for codebook_idx in 1..active_codebooks {
                        elem_prev_tokens_2d[elem][codebook_idx + 1].push(cb[codebook_idx] as usize);
                    }
                }

                elem_chunk_codes[elem].push(cb.clone());

                if step < 3 || step % 20 == 0 {
                    let is_sem = step_is_semantic[elem];
                    println!("  [B{}] Step {}: {}semantic={} cb={:?}",
                        elem, step,
                        if is_sem { "" } else { "NON-" },
                        step_semantic_tokens[elem], cb);
                }
            }

            // Step 4: Prepare next slow AR embeddings for each active element
            let mut new_embeddings: Vec<Vec<f32>> = vec![vec![0.0f32; DIM]; batch_size];
            for &elem in &active_elems {
                let semantic_token = step_semantic_tokens[elem];
                let cb = &step_codebook_indices[elem];
                for d in 0..DIM {
                    new_embeddings[elem][d] = embeddings[[semantic_token, d]];
                }
                if step_is_semantic[elem] {
                    for cb_idx in 0..NUM_CODEBOOKS {
                        let cb_token = cb[cb_idx] as usize;
                        let emb_row = cb_idx * CODEBOOK_SIZE + cb_token;
                        for d in 0..DIM {
                            new_embeddings[elem][d] += codebook_embeddings_2d[[emb_row, d]];
                        }
                    }
                    for d in 0..DIM {
                        new_embeddings[elem][d] *= scale_factor;
                    }
                }
            }

            // Step 5: Slow AR — batched by active count
            // Per-element freqs for different KV positions
            let freqs_per_elem: Vec<Vec<f32>> = active_elems.iter().map(|&e| {
                freqs_cis
                    .slice(s![elem_current_pos[e]..elem_current_pos[e] + 1, .., ..])
                    .iter()
                    .cloned()
                    .collect()
            }).collect();

            match active_count {
                4 => { steps_at_b4 += 1;
                    let (h0, h1, h2, h3) = run_slow_decode_all_layers_gpu_batch4(
                        &gpu,
                        &new_embeddings[active_elems[0]],
                        &new_embeddings[active_elems[1]],
                        &new_embeddings[active_elems[2]],
                        &new_embeddings[active_elems[3]],
                        &gpu_layers,
                        &freqs_per_elem[0], &freqs_per_elem[1], &freqs_per_elem[2], &freqs_per_elem[3],
                        &mut slow_kv_caches, &mut slow_kv_caches_1, &mut slow_kv_caches_2, &mut slow_kv_caches_3,
                        &slow_batch4_scratch, step,
                    );
                    elem_last_hidden[active_elems[0]] = h0;
                    elem_last_hidden[active_elems[1]] = h1;
                    elem_last_hidden[active_elems[2]] = h2;
                    elem_last_hidden[active_elems[3]] = h3;
                }
                3 => { steps_at_b3 += 1;
                    // Map active element indices to their correct KV caches.
                    // When batch degrades 4→3, active_elems may be e.g. [1,2,3],
                    // so we must pass the KV caches that match each element.
                    let (kv0, kv1, kv2) = match (active_elems[0], active_elems[1], active_elems[2]) {
                        (0, 1, 2) => (&mut slow_kv_caches, &mut slow_kv_caches_1, &mut slow_kv_caches_2),
                        (0, 1, 3) => (&mut slow_kv_caches, &mut slow_kv_caches_1, &mut slow_kv_caches_3),
                        (0, 2, 3) => (&mut slow_kv_caches, &mut slow_kv_caches_2, &mut slow_kv_caches_3),
                        (1, 2, 3) => (&mut slow_kv_caches_1, &mut slow_kv_caches_2, &mut slow_kv_caches_3),
                        _ => unreachable!("invalid active_elems for B=3: {:?}", active_elems),
                    };
                    let (h0, h1, h2) = run_slow_decode_all_layers_gpu_batch3(
                        &gpu,
                        &new_embeddings[active_elems[0]],
                        &new_embeddings[active_elems[1]],
                        &new_embeddings[active_elems[2]],
                        &gpu_layers,
                        &freqs_per_elem[0], &freqs_per_elem[1], &freqs_per_elem[2],
                        kv0, kv1, kv2,
                        &slow_batch3_scratch, step,
                    );
                    elem_last_hidden[active_elems[0]] = h0;
                    elem_last_hidden[active_elems[1]] = h1;
                    elem_last_hidden[active_elems[2]] = h2;
                }
                2 => { steps_at_b2 += 1;
                    // B=2: sequential single-element decode (batched B=2 was slower due to overhead)
                    for (i, &elem) in active_elems.iter().enumerate() {
                        let kv = match elem {
                            0 => &mut slow_kv_caches,
                            1 => &mut slow_kv_caches_1,
                            2 => &mut slow_kv_caches_2,
                            3 => &mut slow_kv_caches_3,
                            _ => unreachable!(),
                        };
                        elem_last_hidden[elem] = run_slow_decode_all_layers_gpu(
                            &gpu, &new_embeddings[elem], &gpu_layers, &freqs_per_elem[i],
                            kv, &slow_scratch, step,
                        );
                    }
                }
                1 => { steps_at_b1 += 1;
                    let elem = active_elems[0];
                    let kv = match elem {
                        0 => &mut slow_kv_caches,
                        1 => &mut slow_kv_caches_1,
                        2 => &mut slow_kv_caches_2,
                        3 => &mut slow_kv_caches_3,
                        _ => unreachable!(),
                    };
                    elem_last_hidden[elem] = run_slow_decode_all_layers_gpu(
                        &gpu, &new_embeddings[elem], &gpu_layers, &freqs_per_elem[0],
                        kv, &slow_scratch, step,
                    );
                }
                _ => unreachable!(),
            }

            // Step 6: Compute next logits — batched by active count
            match active_count {
                4 => {
                    // Pack 4 hidden states into pre-allocated buffer
                    {
                        let dst = logits_h_packed_buf.contents() as *mut f32;
                        unsafe {
                            let h0 = &elem_last_hidden[active_elems[0]];
                            let h1 = &elem_last_hidden[active_elems[1]];
                            let h2 = &elem_last_hidden[active_elems[2]];
                            let h3 = &elem_last_hidden[active_elems[3]];
                            std::ptr::copy_nonoverlapping(h0.as_ptr(), dst, DIM);
                            std::ptr::copy_nonoverlapping(h1.as_ptr(), dst.add(DIM), DIM);
                            std::ptr::copy_nonoverlapping(h2.as_ptr(), dst.add(2 * DIM), DIM);
                            std::ptr::copy_nonoverlapping(h3.as_ptr(), dst.add(3 * DIM), DIM);
                        }
                    }
                    // Single command buffer: rms_norm(4 rows) + matvec_batch4
                    let cmd = gpu.queue.new_command_buffer();
                    gpu.encode_rms_norm(cmd, &logits_h_packed_buf, &norm_w_buf, &logits_normed_buf, 4, DIM as u32, NORM_EPS);
                    gpu.encode_matvec_batch4(cmd, &output_w_buf, &logits_normed_buf, &logits_packed_buf, TRIMMED_VOCAB as u32, DIM as u32);
                    cmd.commit();
                    cmd.wait_until_completed();
                    // Unpack logits
                    let packed = gpu.read_f32(&logits_packed_buf, 4 * TRIMMED_VOCAB);
                    elem_current_logits[active_elems[0]] = packed[..TRIMMED_VOCAB].to_vec();
                    elem_current_logits[active_elems[1]] = packed[TRIMMED_VOCAB..2 * TRIMMED_VOCAB].to_vec();
                    elem_current_logits[active_elems[2]] = packed[2 * TRIMMED_VOCAB..3 * TRIMMED_VOCAB].to_vec();
                    elem_current_logits[active_elems[3]] = packed[3 * TRIMMED_VOCAB..].to_vec();
                    for &elem in &active_elems {
                        elem_current_pos[elem] += 1;
                    }
                }
                3 => {
                    // Pack 3 hidden states into pre-allocated buffer
                    {
                        let dst = logits_h_packed_buf.contents() as *mut f32;
                        unsafe {
                            let h0 = &elem_last_hidden[active_elems[0]];
                            let h1 = &elem_last_hidden[active_elems[1]];
                            let h2 = &elem_last_hidden[active_elems[2]];
                            std::ptr::copy_nonoverlapping(h0.as_ptr(), dst, DIM);
                            std::ptr::copy_nonoverlapping(h1.as_ptr(), dst.add(DIM), DIM);
                            std::ptr::copy_nonoverlapping(h2.as_ptr(), dst.add(2 * DIM), DIM);
                        }
                    }
                    // Single command buffer: rms_norm(3 rows) + matvec_batch3
                    let cmd = gpu.queue.new_command_buffer();
                    gpu.encode_rms_norm(cmd, &logits_h_packed_buf, &norm_w_buf, &logits_normed_buf, 3, DIM as u32, NORM_EPS);
                    gpu.encode_matvec_batch3(cmd, &output_w_buf, &logits_normed_buf, &logits_packed_buf, TRIMMED_VOCAB as u32, DIM as u32);
                    cmd.commit();
                    cmd.wait_until_completed();
                    // Unpack logits
                    let packed = gpu.read_f32(&logits_packed_buf, 3 * TRIMMED_VOCAB);
                    elem_current_logits[active_elems[0]] = packed[..TRIMMED_VOCAB].to_vec();
                    elem_current_logits[active_elems[1]] = packed[TRIMMED_VOCAB..2 * TRIMMED_VOCAB].to_vec();
                    elem_current_logits[active_elems[2]] = packed[2 * TRIMMED_VOCAB..].to_vec();
                    for &elem in &active_elems {
                        elem_current_pos[elem] += 1;
                    }
                }
                2 => {
                    // Pack 2 hidden states
                    {
                        let dst = logits_h_packed_buf.contents() as *mut f32;
                        unsafe {
                            let h0 = &elem_last_hidden[active_elems[0]];
                            let h1 = &elem_last_hidden[active_elems[1]];
                            std::ptr::copy_nonoverlapping(h0.as_ptr(), dst, DIM);
                            std::ptr::copy_nonoverlapping(h1.as_ptr(), dst.add(DIM), DIM);
                        }
                    }
                    let cmd = gpu.queue.new_command_buffer();
                    gpu.encode_rms_norm(cmd, &logits_h_packed_buf, &norm_w_buf, &logits_normed_buf, 2, DIM as u32, NORM_EPS);
                    gpu.encode_matvec_batch2(cmd, &output_w_buf, &logits_normed_buf, &logits_packed_buf, TRIMMED_VOCAB as u32, DIM as u32);
                    cmd.commit();
                    cmd.wait_until_completed();
                    let packed = gpu.read_f32(&logits_packed_buf, 2 * TRIMMED_VOCAB);
                    elem_current_logits[active_elems[0]] = packed[..TRIMMED_VOCAB].to_vec();
                    elem_current_logits[active_elems[1]] = packed[TRIMMED_VOCAB..].to_vec();
                    for &elem in &active_elems {
                        elem_current_pos[elem] += 1;
                    }
                }
                1 => {
                    let elem = active_elems[0];
                    let h_buf = gpu.upload_f32(&elem_last_hidden[elem]);
                    let normed_buf = gpu.alloc_buffer((DIM * 4) as u64);
                    gpu.gpu_rms_norm(&h_buf, &norm_w_buf, &normed_buf, 1, DIM as u32, NORM_EPS);
                    let h_normed = gpu.read_f32(&normed_buf, DIM);
                    elem_current_logits[elem] = gpu.matvec_f32(&output_w_buf, &h_normed, TRIMMED_VOCAB, DIM);
                    elem_current_pos[elem] += 1;
                }
                _ => unreachable!(),
            }
        }

        let gen_ms = gen_start.elapsed().as_secs_f64() * 1000.0;
        let total_steps = steps_at_b4 + steps_at_b3 + steps_at_b2 + steps_at_b1;
        if total_steps > 0 {
            println!("\n  Batch occupancy: {} steps total — B=4: {} ({:.0}%), B=3: {} ({:.0}%), B=2: {} ({:.0}%), B=1: {} ({:.0}%)",
                total_steps,
                steps_at_b4, 100.0 * steps_at_b4 as f64 / total_steps as f64,
                steps_at_b3, 100.0 * steps_at_b3 as f64 / total_steps as f64,
                steps_at_b2, 100.0 * steps_at_b2 as f64 / total_steps as f64,
                steps_at_b1, 100.0 * steps_at_b1 as f64 / total_steps as f64);
        }

        // Phase 3: Finalize each element and spawn DAC
        for elem in 0..batch_size {
            let chunk_idx = chunk_indices[elem];
            let (chunk_text, _chunk_boundary) = &chunks[chunk_idx];
            let chunk_tokens = elem_chunk_codes[elem].len();
            total_tokens += chunk_tokens;

            let per_elem_gen_ms = gen_ms / batch_size as f64; // approximate per-element cost
            println!("\n  Chunk {}/{}: {} tokens in {:.0}ms total ({:.0}ms effective/tok)",
                chunk_idx + 1, chunks.len(), chunk_tokens, gen_ms,
                if chunk_tokens > 0 { gen_ms / chunk_tokens as f64 } else { 0.0 });

            let semantic_token_ids: Vec<usize> = elem_prev_tokens_2d[elem][0].clone();
            let im_end_step = semantic_token_ids.len();

            // DEBUG: unique vs repeated token summary
            {
                let mut unique_count = 0usize;
                let mut repeat_count = 0usize;
                let mut prev_tok: Option<usize> = None;
                for &tok in &semantic_token_ids {
                    if Some(tok) == prev_tok {
                        repeat_count += 1;
                    } else {
                        unique_count += 1;
                    }
                    prev_tok = Some(tok);
                }
                let distinct: std::collections::HashSet<usize> = semantic_token_ids.iter().copied().collect();
                println!("  [DEBUG] Chunk {} token stats: {} total, {} unique-transitions, {} consecutive-repeats, {} distinct IDs",
                    chunk_idx + 1, semantic_token_ids.len(), unique_count, repeat_count, distinct.len());
            }

            // [DIAG] Completion summary: reason, ratio, cap info
            {
                let reason = if chunk_tokens >= elem_effective_max[elem] {
                    "MAX_CAP"
                } else if semantic_token_ids.last() == Some(&tokenizer.im_end_id) {
                    "im_end"
                } else {
                    "repeat_bail"
                };
                let ratio = if chunk_text.len() > 0 { chunk_tokens as f64 / chunk_text.len() as f64 } else { 0.0 };
                println!("  [DIAG] chunk={} DONE reason={} tokens={} chars={} ratio={:.2} min={} max={}",
                    chunk_idx + 1, reason, chunk_tokens, chunk_text.len(), ratio,
                    elem_min_tokens[elem], elem_effective_max[elem]);
            }

            // [DIAG] Reference leak detection: compare first generated semantic codes against reference
            {
                let gen_semantic_codes: Vec<i64> = semantic_token_ids.iter()
                    .filter(|&&t| t >= tokenizer.semantic_begin_id && t <= tokenizer.semantic_begin_id + 4095)
                    .map(|&t| (t - tokenizer.semantic_begin_id) as i64)
                    .collect();
                let check_len = gen_semantic_codes.len().min(ref_semantic_codes.len()).min(30);
                let mut prefix_match = 0usize;
                for i in 0..check_len {
                    if gen_semantic_codes[i] == ref_semantic_codes[i] {
                        prefix_match += 1;
                    } else {
                        break;
                    }
                }
                // Also count total overlapping codes in first 30
                let ref_set: std::collections::HashSet<i64> = ref_semantic_codes.iter().copied().collect();
                let overlap = gen_semantic_codes.iter().take(30).filter(|c| ref_set.contains(c)).count();
                if prefix_match > 3 || overlap > 15 {
                    println!("  [DIAG] *** REF LEAK WARNING *** chunk={} prefix_match={} overlap_30={}/{}",
                        chunk_idx + 1, prefix_match, overlap, gen_semantic_codes.len().min(30));
                }
                println!("  [DIAG] chunk={} ref_leak_check: prefix_match={} overlap_in_first_30={} gen_semantic_count={}",
                    chunk_idx + 1, prefix_match, overlap, gen_semantic_codes.len());
            }

            if config.dump_chunks {
                chunk_stats_list.push(ChunkStats {
                    chunk_idx,
                    text: chunk_text.clone(),
                    text_tokens: elem_text_len[elem],
                    semantic_tokens: chunk_tokens,
                    im_end_step,
                    decode_ms: per_elem_gen_ms,
                    prefill_ms: elem_restore_prefill_ms[elem],
                    semantic_token_ids,
                    dac_ms: 0.0,
                    audio_samples: 0,
                    audio_duration_s: 0.0,
                });
            }

            if elem_chunk_codes[elem].is_empty() {
                println!("  WARNING: No codes generated for chunk {}!", chunk_idx + 1);
                continue;
            }

            // Skip DAC spawn if already spawned mid-decode (Area 62: per-element early spawning)
            if elem_dac_spawned[elem] {
                continue;
            }

            // Spawn DAC decode on background thread (non-blocking, concurrent with other DACs)
            let final_codes = elem_chunk_codes[elem].clone();
            let codec_clone = std::sync::Arc::clone(&codec);
            let gpu_clone = std::sync::Arc::clone(&gpu);
            let dac_cache_clone = std::sync::Arc::clone(&dac_cache);
            let dac_start = Instant::now();
            println!("  [Pipeline] Spawning background DAC for chunk {}...", chunk_idx + 1);
            let dump_dir_clone = dump_dir.clone();
            let do_dump = config.dump_chunks;
            let dac_chunk_idx = chunk_idx; // capture for debug prints
            let dac_num_steps = elem_chunk_codes[elem].len(); // codebook steps fed to DAC
            let handle = std::thread::spawn(move || {
                let audio = dac_decode_gpu_f16(&final_codes, &codec_clone, &gpu_clone, true, &dac_cache_clone);
                let dac_ms = dac_start.elapsed().as_secs_f64() * 1000.0;

                // DEBUG: DAC output analysis
                {
                    let peak_abs = audio.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
                    let trailing_near_zero = audio.iter().rev().take_while(|&&s| s.abs() < 0.001).count();
                    println!("  [DEBUG-DAC] Chunk {} => {} codebook steps -> {} samples ({:.2}s) | peak={:.4} | trailing_silent={} ({:.2}s)",
                        dac_chunk_idx + 1, dac_num_steps, audio.len(),
                        audio.len() as f64 / 44100.0,
                        peak_abs, trailing_near_zero,
                        trailing_near_zero as f64 / 44100.0);
                }

                if do_dump {
                    let chunk_wav_path = dump_dir_clone.join(format!("chunk_{:02}.wav", dac_chunk_idx));
                    write_wav(&chunk_wav_path, &audio, 44100);
                    // DEBUG: print WAV file size
                    if let Ok(meta) = std::fs::metadata(&chunk_wav_path) {
                        println!("  [dump-chunks] Wrote {} ({} bytes)", chunk_wav_path.display(), meta.len());
                    } else {
                        println!("  [dump-chunks] Wrote {}", chunk_wav_path.display());
                    }
                }
                (audio, dac_ms)
            });
            pending_dacs.push((chunk_idx, handle));
        }

        triplet_group_idx += 1;
    }

    // Collect all pending DAC results
    if !pending_dacs.is_empty() {
        println!("\n  Collecting {} pending DAC results...", pending_dacs.len());
        for (prev_idx, handle) in pending_dacs.drain(..) {
            let (chunk_audio, dac_ms) = handle.join().expect("DAC background thread panicked");
            println!("  [Pipeline] Chunk {} DAC completed: {:.0}ms -> {} samples ({:.1}s)",
                prev_idx + 1, dac_ms, chunk_audio.len(),
                chunk_audio.len() as f64 / 44100.0);
            if config.dump_chunks {
                if let Some(stats) = chunk_stats_list.iter_mut().find(|s| s.chunk_idx == prev_idx) {
                    stats.dac_ms = dac_ms;
                    stats.audio_samples = chunk_audio.len();
                    stats.audio_duration_s = chunk_audio.len() as f64 / 44100.0;
                }
            }
            chunk_audio_results[prev_idx] = Some(chunk_audio);
        }
    }

    // Assemble all_audio in ORIGINAL chunk order (not sorted decode order)
    println!("\n  [DEBUG-ASSEMBLY] Assembling {} chunks into final audio:", chunks.len());
    for ci in 0..chunks.len() {
        if let Some(audio) = chunk_audio_results[ci].take() {
            let (_, boundary) = &chunks[ci];
            let silence_samples = boundary.silence_samples(44100.0);
            let peak_abs = audio.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
            println!("  [DEBUG-ASSEMBLY] Chunk {}: {} samples ({:.2}s), peak={:.4}, gap={}ms ({}), all_audio before={} after={}",
                ci + 1, audio.len(), audio.len() as f64 / 44100.0, peak_abs,
                (boundary.silence_s() * 1000.0) as usize, boundary.tag(),
                all_audio.len(), all_audio.len() + audio.len() + silence_samples);
            if silence_samples > 0 && !all_audio.is_empty() {
                all_audio.extend(std::iter::repeat(0.0f32).take(silence_samples));
            }
            all_audio.extend(&audio);
        } else {
            println!("  [DEBUG-ASSEMBLY] Chunk {}: NONE (no audio produced)", ci + 1);
        }
    }
    println!("  [DEBUG-ASSEMBLY] Final audio: {} samples ({:.2}s)", all_audio.len(), all_audio.len() as f64 / 44100.0);

    // dump-chunks: no separate final DAC collection needed (all collected above)
    if config.dump_chunks {

        // Write chunks.jsonl manifest
        let jsonl_path = dump_dir.join("chunks.jsonl");
        let mut jsonl_file = fs::File::create(&jsonl_path).expect("cannot create chunks.jsonl");
        use std::io::Write as IoWrite;
        for stats in &chunk_stats_list {
            let ms_per_tok = if stats.semantic_tokens > 0 {
                stats.decode_ms / stats.semantic_tokens as f64
            } else {
                0.0
            };
            let json_obj = serde_json::json!({
                "chunk_idx": stats.chunk_idx,
                "text": stats.text,
                "text_tokens": stats.text_tokens,
                "semantic_tokens": stats.semantic_tokens,
                "im_end_step": stats.im_end_step,
                "decode_ms": (stats.decode_ms * 10.0).round() / 10.0,
                "ms_per_tok": (ms_per_tok * 10.0).round() / 10.0,
                "dac_ms": (stats.dac_ms * 10.0).round() / 10.0,
                "audio_samples": stats.audio_samples,
                "audio_duration_s": (stats.audio_duration_s * 100.0).round() / 100.0,
                "prefill_ms": (stats.prefill_ms * 10.0).round() / 10.0,
                "semantic_token_ids": stats.semantic_token_ids,
            });
            writeln!(jsonl_file, "{}", json_obj).expect("failed to write chunks.jsonl line");
        }
        println!("\n  [dump-chunks] Wrote {} ({} entries)", jsonl_path.display(), chunk_stats_list.len());
    }

    // ========== STEP 5: WRITE WAV ==========
    println!("\nStep 5: Writing WAV...");
    write_wav(&config.output, &all_audio, 44100);
    println!("  Saved to {}", config.output.display());

    let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
    println!("\n=== Generation complete in {:.1}s ===", total_ms / 1000.0);
    println!("  {} chunks, {} total tokens", chunks.len(), total_tokens);
    println!("  {} audio samples ({:.1}s)", all_audio.len(), all_audio.len() as f64 / 44100.0);
}

// =====================================================================
// Stream mode: real-time audio playback during generation
// =====================================================================

/// A rodio Source that reads f32 samples from a channel.
/// When the channel is empty, outputs silence. When the sender is dropped and
/// the buffer is drained, signals completion.
struct ChannelSource {
    receiver: std::sync::mpsc::Receiver<Vec<f32>>,
    buffer: Vec<f32>,
    pos: usize,
    done: bool,
}

impl ChannelSource {
    fn new(receiver: std::sync::mpsc::Receiver<Vec<f32>>) -> Self {
        ChannelSource {
            receiver,
            buffer: Vec::new(),
            pos: 0,
            done: false,
        }
    }
}

impl Iterator for ChannelSource {
    type Item = f32;
    fn next(&mut self) -> Option<f32> {
        loop {
            // If we have samples in our current buffer, return next one
            if self.pos < self.buffer.len() {
                let sample = self.buffer[self.pos];
                self.pos += 1;
                return Some(sample);
            }
            // Buffer exhausted, try to get next chunk
            if self.done {
                return None;
            }
            match self.receiver.try_recv() {
                Ok(chunk) => {
                    self.buffer = chunk;
                    self.pos = 0;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    // No data yet — output silence to keep the stream alive
                    return Some(0.0);
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.done = true;
                    return None;
                }
            }
        }
    }
}

impl rodio::Source for ChannelSource {
    fn current_frame_len(&self) -> Option<usize> {
        None
    }
    fn channels(&self) -> u16 {
        1
    }
    fn sample_rate(&self) -> u32 {
        44100
    }
    fn total_duration(&self) -> Option<std::time::Duration> {
        None
    }
}

fn run_stream(config: &GenerateConfig) {
    println!("=== Stream Mode: Real-time text-to-speech with audio playback ===\n");
    if let Some(skip) = config.fast_skip_layer {
        println!("[Area 66] Fast AR layer sensitivity: skipping layer {}", skip);
    }
    let total_start = Instant::now();

    // ========== STEP 1: TOKENIZER ==========
    println!("Step 1: Loading tokenizer...");
    let tokenizer = FishTokenizerRust::load(&config.checkpoint_dir);

    // ========== STEP 2: LOAD REFERENCE CODES ==========
    println!("\nStep 2: Loading reference codes...");
    let ref_file = fs::File::open(&config.reference_codes_path)
        .unwrap_or_else(|e| panic!("Cannot open {}: {}", config.reference_codes_path.display(), e));
    let ref_codes_nd: ndarray::ArrayD<i64> =
        ndarray::ArrayD::<i64>::read_npy(BufReader::new(ref_file))
            .expect("Failed to parse reference codes .npy");
    let ref_shape: Vec<usize> = ref_codes_nd.shape().to_vec();
    println!("  Reference codes shape: {:?}", ref_shape);
    assert_eq!(ref_shape.len(), 2, "Expected 2D reference codes [10, T]");
    assert_eq!(ref_shape[0], NUM_CODEBOOKS, "Expected {} codebooks, got {}", NUM_CODEBOOKS, ref_shape[0]);
    let ref_t_len = ref_shape[1];
    let ref_codes_raw: Vec<i64> = ref_codes_nd.into_raw_vec();
    let ref_semantic_codes: Vec<i64> = (0..ref_t_len).map(|t| ref_codes_raw[0 * ref_t_len + t]).collect();

    // ========== STEP 2.5: SANITIZE + CHUNK TEXT ==========
    let sanitized_text = sanitize_for_speech(&config.text);
    println!("\nSanitized text ({} chars -> {} chars):\n{}", config.text.len(), sanitized_text.len(), sanitized_text);
    let chunks = chunk_text(&sanitized_text);
    println!("Chunked text: {} chunks [{}]", chunks.len(),
        chunks.iter().map(|(_, b)| b.tag()).collect::<Vec<_>>().join(","));
    for (i, (c, b)) in chunks.iter().enumerate() {
        println!("  [{}] ({}): \"{}\"", i, b.tag(), c);
    }

    // ========== STEP 3: INITIALIZE GPU & LOAD WEIGHTS ==========
    println!("\nStep 3: Initializing GPU and loading weights...");
    let gpu_init_start = Instant::now();
    let gpu = std::sync::Arc::new(GpuContext::new());
    println!("  GPU initialized in {:.1}ms", gpu_init_start.elapsed().as_secs_f64() * 1000.0);

    let model = ModelBin::open(&config.export_dir);

    // Load embeddings
    println!("  Loading embeddings...");
    let embeddings = model.load_2d("embeddings.weight");
    let codebook_embeddings_2d = model.load_2d("codebook_embeddings.weight");

    // Upload slow AR layer weights
    println!("  Uploading slow AR weights to GPU...");
    let upload_start = Instant::now();
    let mut gpu_layers: Vec<GpuLayerWeights> = Vec::with_capacity(N_LAYERS);
    for layer_idx in 0..N_LAYERS {
        let prefix = format!("layers.{}.", layer_idx);
        let (wqkv_bytes, _) = model.load_raw_bf16(&format!("{}attention.wqkv.weight", prefix));
        let (wo_bytes, _) = model.load_raw_bf16(&format!("{}attention.wo.weight", prefix));
        let (w1_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w1.weight", prefix));
        let (w3_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w3.weight", prefix));
        let (w2_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w2.weight", prefix));
        let attn_norm_w = model.load_1d(&format!("{}attention_norm.weight", prefix));
        let ffn_norm_w = model.load_1d(&format!("{}ffn_norm.weight", prefix));
        let q_norm_w = model.load_1d(&format!("{}attention.q_norm.weight", prefix));
        let k_norm_w = model.load_1d(&format!("{}attention.k_norm.weight", prefix));

        gpu_layers.push(GpuLayerWeights {
            wqkv: gpu.upload_bytes(&wqkv_bytes),
            wo: gpu.upload_bytes(&wo_bytes),
            w1: gpu.upload_bytes(&w1_bytes),
            w3: gpu.upload_bytes(&w3_bytes),
            w2: gpu.upload_bytes(&w2_bytes),
            attn_norm_w: gpu.upload_f32(attn_norm_w.as_slice().unwrap()),
            ffn_norm_w: gpu.upload_f32(ffn_norm_w.as_slice().unwrap()),
            q_norm_w: q_norm_w.to_vec(),
            k_norm_w: k_norm_w.to_vec(),
            q_norm_w_gpu: gpu.upload_f32(q_norm_w.as_slice().unwrap()),
            k_norm_w_gpu: gpu.upload_f32(k_norm_w.as_slice().unwrap()),
            // Area 89: Skip bf16→f32 — stream mode uses all-GPU Metal prefill
            wqkv_f32: vec![],
            wo_f32: vec![],
            w1_f32: vec![],
            w3_f32: vec![],
            w2_f32: vec![],
        });
    }
    println!("  Slow AR weights uploaded in {:.1}ms", upload_start.elapsed().as_secs_f64() * 1000.0);

    // Load norm + output weights
    let norm_w = model.load_1d("norm.weight");
    let norm_w_buf = gpu.upload_f32(norm_w.as_slice().unwrap());
    let (output_w_bytes, _) = model.load_raw_bf16("output.weight");
    // Trim output weight to only rows TRIM_OFFSET..TRIM_OFFSET+TRIMMED_VOCAB (8.4MB vs 319MB)
    let row_bytes = DIM * 2; // bf16
    let trim_start = TRIM_OFFSET * row_bytes;
    let trim_end = (TRIM_OFFSET + TRIMMED_VOCAB) * row_bytes;
    let output_w_buf = gpu.upload_bytes(&output_w_bytes[trim_start..trim_end]);

    // Load fast AR weights
    println!("  Uploading fast AR weights to GPU...");
    let mut fast_gpu_layers: Vec<GpuFastLayerWeights> = Vec::with_capacity(N_FAST_LAYERS);
    for layer_idx in 0..N_FAST_LAYERS {
        let prefix = format!("fast_layers.{}.", layer_idx);
        let (wqkv_bytes, _) = model.load_raw_bf16(&format!("{}attention.wqkv.weight", prefix));
        let (wo_bytes, _) = model.load_raw_bf16(&format!("{}attention.wo.weight", prefix));
        let (w1_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w1.weight", prefix));
        let (w3_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w3.weight", prefix));
        let (w2_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w2.weight", prefix));
        let attn_norm_w = model.load_1d(&format!("{}attention_norm.weight", prefix));
        let ffn_norm_w = model.load_1d(&format!("{}ffn_norm.weight", prefix));

        fast_gpu_layers.push(GpuFastLayerWeights {
            wqkv: gpu.upload_bytes(&wqkv_bytes),
            wo: gpu.upload_bytes(&wo_bytes),
            w1: gpu.upload_bytes(&w1_bytes),
            w3: gpu.upload_bytes(&w3_bytes),
            w2: gpu.upload_bytes(&w2_bytes),
            attn_norm_w: gpu.upload_f32(attn_norm_w.as_slice().unwrap()),
            ffn_norm_w: gpu.upload_f32(ffn_norm_w.as_slice().unwrap()),
        });
    }

    let fast_norm_w = model.load_1d("fast_norm.weight");
    let fast_norm_w_buf = gpu.upload_f32(fast_norm_w.as_slice().unwrap());
    let (fast_output_bytes, _) = model.load_raw_bf16("fast_output.weight");
    let fast_output_buf = gpu.upload_bytes(&fast_output_bytes);
    let fast_embeddings_2d = model.load_2d("fast_embeddings.weight");

    let total_weight_ms = gpu_init_start.elapsed().as_secs_f64() * 1000.0;
    println!("  Total weight loading: {:.1}ms", total_weight_ms);

    // Pre-allocate scratch buffers
    let slow_scratch = SlowDecodeScratch::new(&gpu);
    let fast_scratch = FastDecodeScratch::new(&gpu);
    let fast_freqs_cis = precompute_freqs_cis(NUM_CODEBOOKS, FAST_HEAD_DIM, ROPE_BASE);
    let scale_factor = 1.0 / (NUM_CODEBOOKS as f32 + 1.0).sqrt();
    let speaker_tokens = tokenizer.encode("<|speaker:0|>");

    // Load codec once for DAC decode (Arc for sharing with background DAC threads)
    let codec = std::sync::Arc::new(CodecBin::open(&config.export_dir));
    codec.warmup_dac_cache();
    let dac_cache = std::sync::Arc::new(DacGpuCache::new(&codec, &gpu));

    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(config.seed);
    let mut all_audio: Vec<f32> = Vec::new();
    let mut total_tokens = 0usize;
    // Silence gaps between chunks determined by ChunkBoundary::silence_samples()

    // ========== STEP 4A: REFERENCE PREFIX ==========
    println!("\nStep 4A: Building reference prefix...");

    // Reference prefix: [interleave] [speaker:0] [ref_text] [ref_audio_codes] [im_end] [speaker:0]
    let ref_text_str = if config.prosody_prefix.is_empty() {
        "After running diagnostics on the Praetor suit, it appears that I can activate optional challenges that, when completed, will assist in upgrading your arsenal at an accelerated pace.".to_string()
    } else {
        format!("{} After running diagnostics on the Praetor suit, it appears that I can activate optional challenges that, when completed, will assist in upgrading your arsenal at an accelerated pace.", config.prosody_prefix)
    };
    let ref_text_tokens = tokenizer.encode(&ref_text_str);
    let mut ref_prefix_row0: Vec<i64> = Vec::new();
    ref_prefix_row0.push(tokenizer.interleave_id as i64);
    for &t in &speaker_tokens { ref_prefix_row0.push(t as i64); }
    for &t in &ref_text_tokens { ref_prefix_row0.push(t as i64); }
    let vq_start = ref_prefix_row0.len();
    for t in 0..ref_t_len {
        ref_prefix_row0.push(ref_codes_raw[0 * ref_t_len + t] + SEMANTIC_BEGIN_ID);
    }
    let vq_end = ref_prefix_row0.len();
    ref_prefix_row0.push(tokenizer.im_end_id as i64);
    for &t in &speaker_tokens { ref_prefix_row0.push(t as i64); }
    let ref_prefix_len = ref_prefix_row0.len();
    println!("  Reference prefix: {} tokens ({} ref_text + vq range {}..{})", ref_prefix_len, ref_text_tokens.len(), vq_start, vq_end);

    let mut ref_prefix_multi: Vec<Vec<i64>> = vec![vec![0i64; ref_prefix_len]; NUM_CODEBOOKS + 1];
    for t in 0..ref_prefix_len { ref_prefix_multi[0][t] = ref_prefix_row0[t]; }
    for cb in 0..NUM_CODEBOOKS {
        for t_offset in 0..ref_t_len {
            let pos = vq_start + t_offset;
            ref_prefix_multi[cb + 1][pos] = ref_codes_raw[cb * ref_t_len + t_offset];
        }
    }

    let mut x_ref = Array2::<f32>::zeros((ref_prefix_len, DIM));
    for t in 0..ref_prefix_len {
        let token_id = ref_prefix_multi[0][t] as usize;
        for d in 0..DIM {
            x_ref[[t, d]] = embeddings[[token_id, d]];
        }
        let is_semantic = token_id >= tokenizer.semantic_begin_id
            && token_id <= (tokenizer.semantic_begin_id + 4095);
        if is_semantic {
            let mut vq_sum = vec![0.0f32; DIM];
            for cb in 0..NUM_CODEBOOKS {
                let cb_token = ref_prefix_multi[cb + 1][t] as usize;
                let emb_row = cb * CODEBOOK_SIZE + cb_token;
                for d in 0..DIM {
                    vq_sum[d] += codebook_embeddings_2d[[emb_row, d]];
                }
            }
            for d in 0..DIM {
                x_ref[[t, d]] = (x_ref[[t, d]] + vq_sum[d]) * scale_factor;
            }
        }
    }

    let max_text_len = 50;
    let global_max_seq = ref_prefix_len + max_text_len + config.max_tokens + 10;
    let freqs_cis = precompute_freqs_cis(global_max_seq, HEAD_DIM, ROPE_BASE);

    let mut slow_kv_caches: Vec<GpuSlowKvCache> = (0..N_LAYERS)
        .map(|_| GpuSlowKvCache::new(&gpu, N_LOCAL_HEADS, global_max_seq, HEAD_DIM))
        .collect();

    // Compute cache hash for invalidation
    let ref_cache_hash = compute_ref_cache_hash(&ref_codes_raw, &config.prosody_prefix);

    // Auto-generate cache path if not specified (default ref-cache)
    let cache_path = config.ref_cache.clone().unwrap_or_else(|| {
        let dir = config.reference_codes_path.parent().unwrap_or(std::path::Path::new("."));
        dir.join(format!(".fish_ref_cache_{:016x}.bin", ref_cache_hash))
    });

    // Allocate PrefillScratch (needed even for cache-hit path, used later in text prefill)
    let prefill_scratch = PrefillScratch::new(&gpu, global_max_seq);

    // Try loading cached KV state, or compute from scratch and save
    let (kv_snapshot, kv_snapshot_breath, breath_prefix_len_effective) = {
        let cache_path = &cache_path;
        if let Some((snap, breath_snap)) = load_ref_kv_cache(cache_path, ref_cache_hash) {
            let breath_len = breath_snap.len;
            println!("  Loaded cached KV state from {} ({} + {} positions)", cache_path.display(), snap.len, breath_len);
            (snap, breath_snap, breath_len)
        } else {
            // Cache miss — do prefill and save
            let ref_prefill_start = Instant::now();
            let ref_freqs: Vec<f32> = freqs_cis
                .slice(s![0..ref_prefix_len, .., ..])
                .iter()
                .cloned()
                .collect();
            let ref_freqs_gpu = gpu.upload_f32(&ref_freqs);

            let x_ref_flat = x_ref.as_slice().unwrap();
            let mut x_gpu_a = gpu.upload_f32(x_ref_flat);
            let mut x_gpu_b = gpu.alloc_buffer((ref_prefix_len * DIM * 4) as u64);

            for layer_idx in 0..N_LAYERS {
                prefill_slow_layer_gpu_metal(
                    &gpu,
                    &x_gpu_a,
                    &x_gpu_b,
                    &gpu_layers[layer_idx],
                    &prefill_scratch,
                    &mut slow_kv_caches[layer_idx],
                    &ref_freqs_gpu,
                    ref_prefix_len as u32,
                    layer_idx,
                );
                std::mem::swap(&mut x_gpu_a, &mut x_gpu_b);
            }
            let x_ref_out_flat = gpu.read_f32(&x_gpu_a, ref_prefix_len * DIM);
            let _x_ref_out = Array2::from_shape_vec((ref_prefix_len, DIM), x_ref_out_flat)
                .expect("reshape ref prefill output");
            let ref_prefill_ms = ref_prefill_start.elapsed().as_secs_f64() * 1000.0;
            println!("  Reference prefill (GPU): {:.0}ms ({} tokens, once)", ref_prefill_ms, ref_prefix_len);

            let kv_snapshot = snapshot_kv_caches(&slow_kv_caches);
            println!("  KV snapshot taken ({} layers, {} positions each)", N_LAYERS, ref_prefix_len);

            // Build breath prefix
            let breath_ref_text_str = if config.prosody_prefix.is_empty() {
                "[quick breath] After running diagnostics on the Praetor suit, it appears that I can activate optional challenges that, when completed, will assist in upgrading your arsenal at an accelerated pace.".to_string()
            } else {
                format!("{} [quick breath] After running diagnostics on the Praetor suit, it appears that I can activate optional challenges that, when completed, will assist in upgrading your arsenal at an accelerated pace.", config.prosody_prefix)
            };
            let breath_ref_tokens = tokenizer.encode(&breath_ref_text_str);
            let mut breath_prefix_row0: Vec<i64> = Vec::new();
            breath_prefix_row0.push(tokenizer.interleave_id as i64);
            for &t in &speaker_tokens { breath_prefix_row0.push(t as i64); }
            for &t in &breath_ref_tokens { breath_prefix_row0.push(t as i64); }
            let breath_vq_start = breath_prefix_row0.len();
            for t in 0..ref_t_len {
                breath_prefix_row0.push(ref_codes_raw[0 * ref_t_len + t] + SEMANTIC_BEGIN_ID);
            }
            breath_prefix_row0.push(tokenizer.im_end_id as i64);
            for &t in &speaker_tokens { breath_prefix_row0.push(t as i64); }
            let breath_prefix_len = breath_prefix_row0.len();

            let mut breath_prefix_multi: Vec<Vec<i64>> = vec![vec![0i64; breath_prefix_len]; NUM_CODEBOOKS + 1];
            for t in 0..breath_prefix_len { breath_prefix_multi[0][t] = breath_prefix_row0[t]; }
            for cb in 0..NUM_CODEBOOKS {
                for t_offset in 0..ref_t_len {
                    let pos = breath_vq_start + t_offset;
                    breath_prefix_multi[cb + 1][pos] = ref_codes_raw[cb * ref_t_len + t_offset];
                }
            }

            let mut x_breath = Array2::<f32>::zeros((breath_prefix_len, DIM));
            for t in 0..breath_prefix_len {
                let token_id = breath_prefix_multi[0][t] as usize;
                for d in 0..DIM { x_breath[[t, d]] = embeddings[[token_id, d]]; }
                let is_semantic = token_id >= tokenizer.semantic_begin_id
                    && token_id <= (tokenizer.semantic_begin_id + 4095);
                if is_semantic {
                    let mut vq_sum = vec![0.0f32; DIM];
                    for cb in 0..NUM_CODEBOOKS {
                        let cb_token = breath_prefix_multi[cb + 1][t] as usize;
                        let emb_row = cb * CODEBOOK_SIZE + cb_token;
                        for d in 0..DIM { vq_sum[d] += codebook_embeddings_2d[[emb_row, d]]; }
                    }
                    for d in 0..DIM { x_breath[[t, d]] = (x_breath[[t, d]] + vq_sum[d]) * scale_factor; }
                }
            }

            for cache in slow_kv_caches.iter_mut() { cache.len = 0; }
            let breath_freqs: Vec<f32> = freqs_cis
                .slice(s![0..breath_prefix_len, .., ..])
                .iter().cloned().collect();
            let breath_freqs_gpu = gpu.upload_f32(&breath_freqs);
            let x_breath_flat = x_breath.as_slice().unwrap();
            let mut x_gpu_a = gpu.upload_f32(x_breath_flat);
            let mut x_gpu_b = gpu.alloc_buffer((breath_prefix_len * DIM * 4) as u64);
            for layer_idx in 0..N_LAYERS {
                prefill_slow_layer_gpu_metal(
                    &gpu, &x_gpu_a, &x_gpu_b, &gpu_layers[layer_idx], &prefill_scratch,
                    &mut slow_kv_caches[layer_idx], &breath_freqs_gpu,
                    breath_prefix_len as u32, layer_idx,
                );
                std::mem::swap(&mut x_gpu_a, &mut x_gpu_b);
            }
            let kv_snapshot_breath = snapshot_kv_caches(&slow_kv_caches);
            let breath_prefix_len_effective = breath_prefix_len;
            println!("  Breath prefix: {} tokens, KV snapshot taken", breath_prefix_len);

            // Save cache to disk
            save_ref_kv_cache(cache_path, ref_cache_hash, &kv_snapshot, &kv_snapshot_breath)
                .unwrap_or_else(|e| eprintln!("Warning: failed to save ref KV cache: {}", e));
            println!("  Saved KV cache to {}", cache_path.display());

            (kv_snapshot, kv_snapshot_breath, breath_prefix_len_effective)
        }
    };

    let effective_prefix_len = ref_prefix_len;

    // ========== SETUP AUDIO PLAYBACK ==========
    println!("\nSetting up audio playback...");
    let (audio_tx, audio_rx) = std::sync::mpsc::channel::<Vec<f32>>();

    // Create the audio output stream and sink on a separate thread.
    // The OutputStream must live on the same thread that created it (platform requirement).
    let playback_handle = std::thread::spawn(move || {
        let (_stream, stream_handle) = rodio::OutputStream::try_default()
            .expect("Failed to open audio output device");
        let sink = rodio::Sink::try_new(&stream_handle)
            .expect("Failed to create audio sink");

        let source = ChannelSource::new(audio_rx);
        sink.append(source);

        // Block until all audio has been played
        sink.sleep_until_end();
    });

    println!("  Audio playback thread started");

    // ========== STEP 4B: GENERATE EACH CHUNK WITH STREAMING (pipelined DAC) ==========
    // Strategy (pipelined):
    //   - Decode chunk N tokens on GPU, then spawn DAC on background CPU thread
    //   - While DAC for chunk N runs, start decoding chunk N+1 on GPU
    //   - When chunk N's DAC completes, send audio to player
    //   - Buffer 1 chunk before starting playback for time-to-first-audio
    //
    // With only 1 chunk: generate it, DAC it, send immediately.
    // With 2+ chunks: DAC(N) overlaps with decode(N+1).

    let mut buffered_audio: Vec<(Vec<f32>, ChunkBoundary)> = Vec::new();
    let mut first_audio_sent = false;
    let mut time_to_first_audio: Option<f64> = None;
    let buffer_ahead = 1;

    // Pending DAC thread from previous chunk (if any).
    // Contains: (chunk_idx, boundary, join_handle producing (audio_samples, dac_ms))
    let mut pending_dac_stream: Option<(usize, ChunkBoundary, std::thread::JoinHandle<(Vec<f32>, f64)>)> = None;

    /// Collect result from a pending DAC background thread for streaming mode.
    /// Appends to all_audio and buffered_audio, and sends to audio_tx as appropriate.
    /// Silence gap is determined by the chunk's ChunkBoundary.
    fn collect_pending_dac_stream(
        pending: &mut Option<(usize, ChunkBoundary, std::thread::JoinHandle<(Vec<f32>, f64)>)>,
        all_audio: &mut Vec<f32>,
        buffered_audio: &mut Vec<(Vec<f32>, ChunkBoundary)>,
        first_audio_sent: &mut bool,
        time_to_first_audio: &mut Option<f64>,
        total_start: &Instant,
        audio_tx: &std::sync::mpsc::Sender<Vec<f32>>,
        buffer_ahead: usize,
        chunks_len: usize,
    ) {
        if let Some((prev_chunk_idx, boundary, handle)) = pending.take() {
            let (chunk_audio, dac_ms) = handle.join().expect("DAC background thread panicked");
            let audio_duration = chunk_audio.len() as f64 / 44100.0;
            let silence_samples = boundary.silence_samples(44100.0);
            println!("  [Pipeline] Chunk {} DAC completed: {:.0}ms -> {} samples ({:.1}s audio), gap={}ms ({})",
                prev_chunk_idx + 1, dac_ms, chunk_audio.len(), audio_duration,
                (boundary.silence_s() * 1000.0) as usize, boundary.tag());

            // Collect for WAV file output
            if silence_samples > 0 && !all_audio.is_empty() {
                all_audio.extend(std::iter::repeat(0.0f32).take(silence_samples));
            }
            all_audio.extend(&chunk_audio);

            // Buffer/stream logic
            buffered_audio.push((chunk_audio, boundary));

            // Once we have buffer_ahead chunks (or this is the last chunk), start sending
            if buffered_audio.len() >= buffer_ahead || prev_chunk_idx == chunks_len - 1 {
                if !*first_audio_sent {
                    let ttfa = total_start.elapsed().as_secs_f64() * 1000.0;
                    *time_to_first_audio = Some(ttfa);
                    println!("\n  >>> TIME TO FIRST AUDIO: {:.0}ms <<<", ttfa);
                    println!("  >>> Sending {} buffered chunk(s) to audio output <<<", buffered_audio.len());

                    for (buf_idx, (buf_chunk, buf_boundary)) in buffered_audio.drain(..).enumerate() {
                        let samples = buf_chunk.len();
                        let buf_silence = buf_boundary.silence_samples(44100.0);
                        if buf_idx > 0 && buf_silence > 0 {
                            let silence = vec![0.0f32; buf_silence];
                            audio_tx.send(silence).expect("audio channel send failed");
                        }
                        audio_tx.send(buf_chunk).expect("audio channel send failed");
                        println!("  >>> Sent buffered chunk {} ({} samples) to player <<<", buf_idx, samples);
                    }
                    *first_audio_sent = true;
                } else {
                    for (buf_chunk, buf_boundary) in buffered_audio.drain(..) {
                        let samples = buf_chunk.len();
                        let buf_silence = buf_boundary.silence_samples(44100.0);
                        if buf_silence > 0 {
                            let silence = vec![0.0f32; buf_silence];
                            audio_tx.send(silence).expect("audio channel send failed");
                        }
                        audio_tx.send(buf_chunk).expect("audio channel send failed");
                        println!("  >>> Sent chunk to player ({} samples) <<<", samples);
                    }
                }
            }
        }
    }

    for (chunk_idx, (chunk_text_str, chunk_boundary)) in chunks.iter().enumerate() {
        println!("\n========== Chunk {}/{}: \"{}\" ==========", chunk_idx + 1, chunks.len(), chunk_text_str);
        let chunk_start = Instant::now();

        // Restore KV caches from snapshot — chunk 0 uses breath prefix
        let (active_snapshot, active_prefix_len) = if chunk_idx == 0 {
            (&kv_snapshot_breath, breath_prefix_len_effective)
        } else {
            (&kv_snapshot, effective_prefix_len)
        };
        restore_kv_caches(&mut slow_kv_caches, active_snapshot);

        // Encode text tokens
        let text_tokens = tokenizer.encode(chunk_text_str);
        let text_len = text_tokens.len();
        println!("  Text tokens: {} tokens", text_len);

        // Compute embeddings for text tokens
        let mut x_text = Array2::<f32>::zeros((text_len, DIM));
        for (t, &token_id) in text_tokens.iter().enumerate() {
            for d in 0..DIM {
                x_text[[t, d]] = embeddings[[token_id as usize, d]];
            }
        }

        let text_freqs: Vec<f32> = freqs_cis
            .slice(s![active_prefix_len..active_prefix_len + text_len, .., ..])
            .iter()
            .cloned()
            .collect();
        let text_freqs_gpu = gpu.upload_f32(&text_freqs);

        // Prefill text tokens
        let text_prefill_start = Instant::now();
        let x_text_flat = x_text.as_slice().unwrap();
        let mut xt_gpu_a = gpu.upload_f32(x_text_flat);
        let mut xt_gpu_b = gpu.alloc_buffer((text_len * DIM * 4) as u64);

        for layer_idx in 0..N_LAYERS {
            prefill_slow_layer_gpu_with_cache_metal(
                &gpu,
                &xt_gpu_a,
                &xt_gpu_b,
                &gpu_layers[layer_idx],
                &prefill_scratch,
                &mut slow_kv_caches[layer_idx],
                &text_freqs_gpu,
                text_len as u32,
                layer_idx,
            );
            std::mem::swap(&mut xt_gpu_a, &mut xt_gpu_b);
        }
        let x_text_out_flat = gpu.read_f32(&xt_gpu_a, text_len * DIM);
        let x_text = Array2::from_shape_vec((text_len, DIM), x_text_out_flat)
            .expect("reshape text prefill output");
        let _text_prefill_ms = text_prefill_start.elapsed().as_secs_f64() * 1000.0;
        let restore_and_prefill_ms = chunk_start.elapsed().as_secs_f64() * 1000.0;
        println!("  Restore + text prefill (GPU): {:.0}ms ({} text tokens)", restore_and_prefill_ms, text_len);

        // Initial logits from last hidden state
        let prompt_len = active_prefix_len + text_len;
        let mut last_hidden: Vec<f32> = x_text.row(text_len - 1).to_vec();
        let hidden_buf = gpu.upload_f32(&last_hidden);
        let normed_buf = gpu.alloc_buffer((DIM * 4) as u64);
        gpu.gpu_rms_norm(&hidden_buf, &norm_w_buf, &normed_buf, 1, DIM as u32, NORM_EPS);
        let hidden_normed = gpu.read_f32(&normed_buf, DIM);
        let mut current_logits = gpu.matvec_f32(&output_w_buf, &hidden_normed, TRIMMED_VOCAB, DIM);

        // Autoregressive generation
        let mut chunk_codes: Vec<Vec<i64>> = Vec::new();
        let mut current_pos = prompt_len;
        let mut last_semantic: usize = 0;
        let mut repeat_count: usize = 0;
        const MAX_REPEAT: usize = 20;
        let min_tokens = (chunk_text_str.len() as f64 * 1.2).max(10.0) as usize;
        let mut prev_tokens_2d: Vec<Vec<usize>> = vec![Vec::new(); NUM_CODEBOOKS + 1];

        let chunk_max_tokens = (chunk_text_str.len() as f64 * 4.0).max(50.0) as usize;
        let effective_max = chunk_max_tokens.min(config.max_tokens);
        {
            let truncated: String = if chunk_text_str.len() > 60 { format!("{}...", &chunk_text_str[..57]) } else { chunk_text_str.to_string() };
            println!("  [DIAG] chunk={} chars={} min_tokens={} max_tokens={} text=\"{}\"",
                chunk_idx + 1, chunk_text_str.len(), min_tokens, effective_max, truncated);
        }

        let gen_start = Instant::now();
        let mut reached_end = false;
        for step in 0..effective_max {
            if step < min_tokens {
                current_logits[tokenizer.im_end_id - TRIM_OFFSET] = f32::NEG_INFINITY;
            }

            let sem_hist = &prev_tokens_2d[0];
            let sem_window_orig: &[usize] = &sem_hist[sem_hist.len().saturating_sub(4)..];
            let sem_window_trimmed: Vec<usize> = sem_window_orig.iter()
                .map(|&id| id - TRIM_OFFSET)
                .collect();
            let trimmed_index = sample_logits(
                &current_logits,
                config.temperature,
                config.top_k,
                config.top_p,
                &mut rng,
                if sem_window_trimmed.is_empty() { None } else { Some(&sem_window_trimmed) },
            );
            let semantic_token = trimmed_index + TRIM_OFFSET;
            prev_tokens_2d[0].push(semantic_token);

            if semantic_token == tokenizer.im_end_id {
                println!("  Step {}: <im_end>. {} tokens generated.", step, step);
                reached_end = true;
                break;
            }

            if semantic_token == last_semantic {
                repeat_count += 1;
                if repeat_count >= MAX_REPEAT {
                    println!("  Step {}: repetition bailout (token {} repeated {}x). Stopping.", step, semantic_token, repeat_count);
                    reached_end = true;
                    break;
                }
            } else {
                repeat_count = 0;
                last_semantic = semantic_token;
            }

            let is_semantic = semantic_token >= tokenizer.semantic_begin_id
                && semantic_token <= tokenizer.semantic_begin_id + 4095;

            // Fast AR: generate 10 codebook indices (runs for both semantic and non-semantic)
            // For non-semantic tokens, codebook_0 is clamped to 0 (matching Python's a[a < 0] = 0)
            let codebook_0 = if is_semantic {
                (semantic_token - tokenizer.semantic_begin_id) as i64
            } else {
                0i64
            };

            let mut codebook_indices: Vec<i64> = Vec::new();
            let mut fast_kv_caches: Vec<GpuFastKvCache> = (0..N_FAST_LAYERS).map(|_| GpuFastKvCache::new(&gpu)).collect();

            let freq_slice_0: Vec<f32> = fast_freqs_cis
                .slice(s![0..1, .., ..])
                .iter()
                .cloned()
                .collect();
            let _fast_h = run_fast_decode_all_layers_gpu(
                &gpu, &last_hidden, &fast_gpu_layers, &freq_slice_0,
                &mut fast_kv_caches, 0, &fast_scratch, step,
                None, None,
                config.fast_skip_layer,
            );

            codebook_indices.push(codebook_0);
            prev_tokens_2d[1].push(codebook_0 as usize);
            for codebook_idx in 1..NUM_CODEBOOKS {
                let prev_token = *codebook_indices.last().unwrap() as usize;
                let emb: Vec<f32> = fast_embeddings_2d.row(prev_token).to_vec();
                let freq_slice: Vec<f32> = fast_freqs_cis
                    .slice(s![codebook_idx..codebook_idx + 1, .., ..])
                    .iter()
                    .cloned()
                    .collect();
                let fast_logits = run_fast_decode_all_layers_gpu(
                    &gpu, &emb, &fast_gpu_layers, &freq_slice,
                    &mut fast_kv_caches, codebook_idx, &fast_scratch, step,
                    Some(&fast_norm_w_buf), Some(&fast_output_buf),
                    config.fast_skip_layer,
                );
                let cb_row = &prev_tokens_2d[codebook_idx + 1];
                let cb_window = &cb_row[cb_row.len().saturating_sub(16)..];
                let token = sample_logits(&fast_logits, config.temperature, config.top_k, config.top_p, &mut rng,
                    if cb_window.is_empty() { None } else { Some(cb_window) });
                codebook_indices.push(token as i64);
                prev_tokens_2d[codebook_idx + 1].push(token);
            }

            chunk_codes.push(codebook_indices.clone());

            if step < 3 || step % 20 == 0 {
                println!("  Step {}: {}semantic={} cb={:?}", step, if is_semantic { "" } else { "NON-" }, semantic_token, codebook_indices);
            }

            // Prepare next slow AR step
            let mut new_embedding = vec![0.0f32; DIM];
            for d in 0..DIM {
                new_embedding[d] = embeddings[[semantic_token, d]];
            }
            // Codebook embeddings + scaling ONLY for semantic tokens (Python zeros these for non-semantic)
            if is_semantic {
                for cb in 0..NUM_CODEBOOKS {
                    let cb_token = codebook_indices[cb] as usize;
                    let emb_row = cb * CODEBOOK_SIZE + cb_token;
                    for d in 0..DIM {
                        new_embedding[d] += codebook_embeddings_2d[[emb_row, d]];
                    }
                }
                for d in 0..DIM {
                    new_embedding[d] *= scale_factor;
                }
            }

            let freqs_at_pos: Vec<f32> = freqs_cis
                .slice(s![current_pos..current_pos + 1, .., ..])
                .iter()
                .cloned()
                .collect();
            last_hidden = run_slow_decode_all_layers_gpu(
                &gpu, &new_embedding, &gpu_layers, &freqs_at_pos,
                &mut slow_kv_caches, &slow_scratch, step,
            );

            let h_buf = gpu.upload_f32(&last_hidden);
            let normed_buf = gpu.alloc_buffer((DIM * 4) as u64);
            gpu.gpu_rms_norm(&h_buf, &norm_w_buf, &normed_buf, 1, DIM as u32, NORM_EPS);
            let h_normed = gpu.read_f32(&normed_buf, DIM);
            current_logits = gpu.matvec_f32(&output_w_buf, &h_normed, TRIMMED_VOCAB, DIM);

            current_pos += 1;
        }
        if !reached_end {
            println!("  Max tokens cap ({}) reached for {} chars. Stopping.", effective_max, chunk_text_str.len());
        }

        let gen_ms = gen_start.elapsed().as_secs_f64() * 1000.0;
        let chunk_tokens = chunk_codes.len();
        total_tokens += chunk_tokens;
        println!("  Decode: {} tokens in {:.0}ms ({:.0}ms/tok)", chunk_tokens, gen_ms,
            if chunk_tokens > 0 { gen_ms / chunk_tokens as f64 } else { 0.0 });

        // [DIAG] Completion summary
        {
            let reason = if !reached_end { "MAX_CAP" } else if prev_tokens_2d[0].last() == Some(&tokenizer.im_end_id) { "im_end" } else { "repeat_bail" };
            let ratio = if chunk_text_str.len() > 0 { chunk_tokens as f64 / chunk_text_str.len() as f64 } else { 0.0 };
            println!("  [DIAG] chunk={} DONE reason={} tokens={} chars={} ratio={:.2} min={} max={}",
                chunk_idx + 1, reason, chunk_tokens, chunk_text_str.len(), ratio, min_tokens, effective_max);
        }
        // [DIAG] Reference leak detection
        {
            let gen_semantic_codes: Vec<i64> = prev_tokens_2d[0].iter()
                .filter(|&&t| t >= tokenizer.semantic_begin_id && t <= tokenizer.semantic_begin_id + 4095)
                .map(|&t| (t - tokenizer.semantic_begin_id) as i64)
                .collect();
            let check_len = gen_semantic_codes.len().min(ref_semantic_codes.len()).min(30);
            let mut prefix_match = 0usize;
            for i in 0..check_len {
                if gen_semantic_codes[i] == ref_semantic_codes[i] {
                    prefix_match += 1;
                } else {
                    break;
                }
            }
            let ref_set: std::collections::HashSet<i64> = ref_semantic_codes.iter().copied().collect();
            let overlap = gen_semantic_codes.iter().take(30).filter(|c| ref_set.contains(c)).count();
            if prefix_match > 3 || overlap > 15 {
                println!("  [DIAG] *** REF LEAK WARNING *** chunk={} prefix_match={} overlap_30={}/{}",
                    chunk_idx + 1, prefix_match, overlap, gen_semantic_codes.len().min(30));
            }
            println!("  [DIAG] chunk={} ref_leak_check: prefix_match={} overlap_in_first_30={} gen_semantic_count={}",
                chunk_idx + 1, prefix_match, overlap, gen_semantic_codes.len());
        }

        if chunk_codes.is_empty() {
            println!("  WARNING: No codes generated for this chunk!");
            continue;
        }

        // Before spawning this chunk's DAC, collect any pending DAC from previous chunk
        collect_pending_dac_stream(
            &mut pending_dac_stream, &mut all_audio, &mut buffered_audio,
            &mut first_audio_sent, &mut time_to_first_audio,
            &total_start, &audio_tx, buffer_ahead, chunks.len(),
        );

        // Spawn DAC decode on background thread (pipelined with next chunk's GPU decode)
        let codec_clone = std::sync::Arc::clone(&codec);
        let gpu_clone = std::sync::Arc::clone(&gpu);
        let dac_cache_clone = std::sync::Arc::clone(&dac_cache);
        let dac_start = Instant::now();
        println!("  [Pipeline] Spawning background DAC for chunk {}...", chunk_idx + 1);
        let handle = std::thread::spawn(move || {
            let audio = dac_decode_gpu_f16(&chunk_codes, &codec_clone, &gpu_clone, true, &dac_cache_clone);
            let dac_ms = dac_start.elapsed().as_secs_f64() * 1000.0;
            (audio, dac_ms)
        });
        pending_dac_stream = Some((chunk_idx, *chunk_boundary, handle));
    }

    // Collect final pending DAC result
    collect_pending_dac_stream(
        &mut pending_dac_stream, &mut all_audio, &mut buffered_audio,
        &mut first_audio_sent, &mut time_to_first_audio,
        &total_start, &audio_tx, buffer_ahead, chunks.len(),
    );

    // Send any remaining buffered audio (shouldn't happen normally, but just in case)
    if !buffered_audio.is_empty() {
        if !first_audio_sent {
            let ttfa = total_start.elapsed().as_secs_f64() * 1000.0;
            time_to_first_audio = Some(ttfa);
            println!("\n  >>> TIME TO FIRST AUDIO: {:.0}ms <<<", ttfa);
        }
        for (buf_idx, (buf_chunk, buf_boundary)) in buffered_audio.drain(..).enumerate() {
            let samples = buf_chunk.len();
            let buf_silence = buf_boundary.silence_samples(44100.0);
            if (first_audio_sent || buf_idx > 0) && buf_silence > 0 {
                let silence = vec![0.0f32; buf_silence];
                audio_tx.send(silence).expect("audio channel send failed");
            }
            audio_tx.send(buf_chunk).expect("audio channel send failed");
            println!("  >>> Sent remaining chunk ({} samples) to player <<<", samples);
        }
    }

    // Drop sender to signal end-of-stream
    println!("\nAll chunks generated. Waiting for audio playback to finish...");
    let generation_done_ms = total_start.elapsed().as_secs_f64() * 1000.0;
    drop(audio_tx);

    // Also write WAV file for verification
    write_wav(&config.output, &all_audio, 44100);
    println!("  WAV saved to {} (for verification)", config.output.display());

    // Wait for playback to complete
    playback_handle.join().expect("audio playback thread panicked");

    let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
    let audio_duration_s = all_audio.len() as f64 / 44100.0;

    println!("\n=== Streaming complete ===");
    println!("  {} chunks, {} total tokens", chunks.len(), total_tokens);
    println!("  {} audio samples ({:.1}s audio)", all_audio.len(), audio_duration_s);
    if let Some(ttfa) = time_to_first_audio {
        println!("  Time to first audio: {:.0}ms ({:.1}s)", ttfa, ttfa / 1000.0);
    }
    println!("  Generation finished at: {:.0}ms ({:.1}s)", generation_done_ms, generation_done_ms / 1000.0);
    println!("  Total wall time (incl. playback): {:.1}s", total_ms / 1000.0);
    println!("  Audio duration: {:.1}s", audio_duration_s);
    if audio_duration_s > 0.0 {
        println!("  Realtime factor (generation): {:.2}x", (generation_done_ms / 1000.0) / audio_duration_s);
    }
}

// =====================================================================
// =====================================================================
// test: attention with offset equivalence
// =====================================================================

fn test_attention_offset_equivalence() {
    use rand::rngs::StdRng;

    let seq_len = 10;
    let n_head = 2;
    let n_kv_head = 2;
    let head_dim = 4;
    let q_offset = 7;
    let q_tail_len = seq_len - q_offset; // 3

    let mut rng = StdRng::seed_from_u64(42);

    // Create random Q, K, V with shape [seq_len, n_head, head_dim]
    let q = Array3::<f32>::from_shape_fn((seq_len, n_head, head_dim), |_| rng.gen::<f32>() - 0.5);
    let k = Array3::<f32>::from_shape_fn((seq_len, n_kv_head, head_dim), |_| rng.gen::<f32>() - 0.5);
    let v = Array3::<f32>::from_shape_fn((seq_len, n_kv_head, head_dim), |_| rng.gen::<f32>() - 0.5);

    // Full attention: [seq_len, n_head * head_dim]
    let full_result = gqa_causal_attention(&q, &k, &v, n_head, n_kv_head, head_dim);

    // Extract Q[q_offset..seq_len] — the last q_tail_len rows
    let q_tail = q.slice(s![q_offset..seq_len, .., ..]).to_owned();

    // Offset attention: Q has only q_tail_len rows, K/V have all seq_len rows
    let offset_result = gqa_causal_attention_with_offset(
        &q_tail, &k, &v, n_head, n_kv_head, head_dim, q_offset,
    );

    // Compare: full_result[q_offset..seq_len, :] should match offset_result
    let full_tail = full_result.slice(s![q_offset..seq_len, ..]);

    let mut max_diff = 0.0f32;
    for qi in 0..q_tail_len {
        for col in 0..(n_head * head_dim) {
            let diff = (full_tail[[qi, col]] - offset_result[[qi, col]]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
    }

    let tolerance = 1e-6;
    if max_diff < tolerance {
        println!(
            "PASS — test_attention_offset_equivalence (max diff: {:.2e}, tol: {:.2e})",
            max_diff, tolerance,
        );
    } else {
        println!(
            "FAIL — test_attention_offset_equivalence (max diff: {:.2e}, tol: {:.2e})",
            max_diff, tolerance,
        );
        println!("  Full result tail (rows {}..{}):", q_offset, seq_len);
        for qi in 0..q_tail_len {
            let row: Vec<f32> = (0..n_head * head_dim)
                .map(|c| full_tail[[qi, c]])
                .collect();
            println!("    row {}: {:?}", qi, row);
        }
        println!("  Offset result:");
        for qi in 0..q_tail_len {
            let row: Vec<f32> = (0..n_head * head_dim)
                .map(|c| offset_result[[qi, c]])
                .collect();
            println!("    row {}: {:?}", qi, row);
        }
        std::process::exit(1);
    }
}

/// Smoketest: verify that split prefill (prefix + text via with_cache) matches
/// a single full prefill over the concatenated tokens.
fn test_prefill_cache(export_dir: &PathBuf) {
    println!("=== test-prefill-cache: split vs full prefill equivalence ===\n");

    let gpu = GpuContext::new();
    let model = ModelBin::open(export_dir);

    // Load embeddings so we can build real hidden states
    println!("Loading embeddings...");
    let embeddings = model.load_2d("embeddings.weight"); // [155776, 1024]

    // Load layer 0 weights (one layer is enough to verify correctness)
    println!("Loading layer 0 weights...");
    let prefix_str = "layers.0.";
    let (wqkv_bytes, _) = model.load_raw_bf16(&format!("{}attention.wqkv.weight", prefix_str));
    let (wo_bytes, _) = model.load_raw_bf16(&format!("{}attention.wo.weight", prefix_str));
    let (w1_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w1.weight", prefix_str));
    let (w3_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w3.weight", prefix_str));
    let (w2_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w2.weight", prefix_str));
    let attn_norm_w = model.load_1d(&format!("{}attention_norm.weight", prefix_str));
    let ffn_norm_w = model.load_1d(&format!("{}ffn_norm.weight", prefix_str));
    let q_norm_w = model.load_1d(&format!("{}attention.q_norm.weight", prefix_str));
    let k_norm_w = model.load_1d(&format!("{}attention.k_norm.weight", prefix_str));

    let gw = GpuLayerWeights {
        wqkv: gpu.upload_bytes(&wqkv_bytes),
        wo: gpu.upload_bytes(&wo_bytes),
        w1: gpu.upload_bytes(&w1_bytes),
        w3: gpu.upload_bytes(&w3_bytes),
        w2: gpu.upload_bytes(&w2_bytes),
        attn_norm_w: gpu.upload_f32(attn_norm_w.as_slice().unwrap()),
        ffn_norm_w: gpu.upload_f32(ffn_norm_w.as_slice().unwrap()),
        q_norm_w: q_norm_w.to_vec(),
        k_norm_w: k_norm_w.to_vec(),
        q_norm_w_gpu: gpu.upload_f32(q_norm_w.as_slice().unwrap()),
        k_norm_w_gpu: gpu.upload_f32(k_norm_w.as_slice().unwrap()),
        wqkv_f32: bf16_bytes_to_f32_vec(&wqkv_bytes),
        wo_f32: bf16_bytes_to_f32_vec(&wo_bytes),
        w1_f32: bf16_bytes_to_f32_vec(&w1_bytes),
        w3_f32: bf16_bytes_to_f32_vec(&w3_bytes),
        w2_f32: bf16_bytes_to_f32_vec(&w2_bytes),
    };

    // Build a small prompt of 30 tokens using real embedding IDs
    // Use tokens 100..130 (arbitrary but valid IDs well within vocab range)
    let prefix_len = 20;
    let text_len = 10;
    let total_len = prefix_len + text_len;
    let token_ids: Vec<usize> = (100..100 + total_len).collect();

    // Build embeddings matrix [total_len, DIM]
    let mut x_full = Array2::<f32>::zeros((total_len, DIM));
    for (t, &tok) in token_ids.iter().enumerate() {
        for d in 0..DIM {
            x_full[[t, d]] = embeddings[[tok, d]];
        }
    }

    let max_seq = total_len + 10;
    let freqs_cis = precompute_freqs_cis(max_seq, HEAD_DIM, ROPE_BASE);

    // === Run A: full prefill of all 30 tokens at once ===
    println!("\nRun A: full prefill ({} tokens)...", total_len);
    let full_freqs: Vec<f32> = freqs_cis
        .slice(s![0..total_len, .., ..])
        .iter()
        .cloned()
        .collect();
    let full_freqs_gpu = gpu.upload_f32(&full_freqs);

    let mut cache_a = GpuSlowKvCache::new(&gpu, N_LOCAL_HEADS, max_seq, HEAD_DIM);
    let result_a = prefill_slow_layer_gpu(
        &gpu,
        &x_full,
        &gw,
        &freqs_cis.slice(s![0..total_len, .., ..]).to_owned(),
        &full_freqs_gpu,
        &mut cache_a,
    );

    // Extract the last text_len rows (the text tokens' output)
    let result_a_text = result_a.slice(s![prefix_len..total_len, ..]).to_owned();

    // === Run B: split prefill — prefix first, then text via with_cache ===
    println!("Run B: split prefill ({} prefix + {} text)...", prefix_len, text_len);

    // B.1: prefill prefix tokens
    let x_prefix = x_full.slice(s![0..prefix_len, ..]).to_owned();
    let prefix_freqs: Vec<f32> = freqs_cis
        .slice(s![0..prefix_len, .., ..])
        .iter()
        .cloned()
        .collect();
    let prefix_freqs_gpu = gpu.upload_f32(&prefix_freqs);

    let mut cache_b = GpuSlowKvCache::new(&gpu, N_LOCAL_HEADS, max_seq, HEAD_DIM);
    let _result_b_prefix = prefill_slow_layer_gpu(
        &gpu,
        &x_prefix,
        &gw,
        &freqs_cis.slice(s![0..prefix_len, .., ..]).to_owned(),
        &prefix_freqs_gpu,
        &mut cache_b,
    );

    assert_eq!(cache_b.len, prefix_len, "cache should have prefix_len entries after prefix prefill");

    // B.2: prefill text tokens using with_cache
    let x_text = x_full.slice(s![prefix_len..total_len, ..]).to_owned();
    let text_freqs: Vec<f32> = freqs_cis
        .slice(s![prefix_len..total_len, .., ..])
        .iter()
        .cloned()
        .collect();
    let text_freqs_gpu = gpu.upload_f32(&text_freqs);

    let result_b_text = prefill_slow_layer_gpu_with_cache(
        &gpu,
        &x_text,
        &gw,
        &text_freqs_gpu,
        &mut cache_b,
    );

    assert_eq!(cache_b.len, total_len, "cache should have total_len entries after text prefill");

    // === Compare ===
    println!("\nComparing outputs for the last {} tokens...", text_len);
    let mut max_diff = 0.0f32;
    let mut max_diff_pos = (0, 0);
    for t in 0..text_len {
        for d in 0..DIM {
            let diff = (result_a_text[[t, d]] - result_b_text[[t, d]]).abs();
            if diff > max_diff {
                max_diff = diff;
                max_diff_pos = (t, d);
            }
        }
    }

    let tolerance = 1e-4;
    if max_diff < tolerance {
        println!(
            "PASS -- max diff: {:.2e} at [{}, {}] (tolerance: {:.2e})",
            max_diff, max_diff_pos.0, max_diff_pos.1, tolerance,
        );
    } else {
        println!(
            "FAIL -- max diff: {:.2e} at [{}, {}] (tolerance: {:.2e})",
            max_diff, max_diff_pos.0, max_diff_pos.1, tolerance,
        );
        // Print a few values around the worst mismatch for debugging
        let t = max_diff_pos.0;
        println!("  Row {} of result_a_text (first 8 dims): {:?}",
            t,
            (0..8.min(DIM)).map(|d| result_a_text[[t, d]]).collect::<Vec<f32>>(),
        );
        println!("  Row {} of result_b_text (first 8 dims): {:?}",
            t,
            (0..8.min(DIM)).map(|d| result_b_text[[t, d]]).collect::<Vec<f32>>(),
        );
        std::process::exit(1);
    }
}

/// Smoketest: verify that KV cache snapshot/restore produces identical results.
///
/// 1. Prefill 20 tokens through layer 0 → snapshot
/// 2. Append 10 tokens → get output A
/// 3. Restore snapshot → cache.len == 20 again
/// 4. Append same 10 tokens → get output B
/// 5. A and B must be identical
fn test_kv_snapshot(export_dir: &PathBuf) {
    println!("=== test-kv-snapshot: snapshot/restore correctness ===\n");

    let gpu = GpuContext::new();
    let model = ModelBin::open(export_dir);

    // Load embeddings
    println!("Loading embeddings...");
    let embeddings = model.load_2d("embeddings.weight");

    // Load layer 0 weights
    println!("Loading layer 0 weights...");
    let prefix_str = "layers.0.";
    let (wqkv_bytes, _) = model.load_raw_bf16(&format!("{}attention.wqkv.weight", prefix_str));
    let (wo_bytes, _) = model.load_raw_bf16(&format!("{}attention.wo.weight", prefix_str));
    let (w1_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w1.weight", prefix_str));
    let (w3_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w3.weight", prefix_str));
    let (w2_bytes, _) = model.load_raw_bf16(&format!("{}feed_forward.w2.weight", prefix_str));
    let attn_norm_w = model.load_1d(&format!("{}attention_norm.weight", prefix_str));
    let ffn_norm_w = model.load_1d(&format!("{}ffn_norm.weight", prefix_str));
    let q_norm_w = model.load_1d(&format!("{}attention.q_norm.weight", prefix_str));
    let k_norm_w = model.load_1d(&format!("{}attention.k_norm.weight", prefix_str));

    let gw = GpuLayerWeights {
        wqkv: gpu.upload_bytes(&wqkv_bytes),
        wo: gpu.upload_bytes(&wo_bytes),
        w1: gpu.upload_bytes(&w1_bytes),
        w3: gpu.upload_bytes(&w3_bytes),
        w2: gpu.upload_bytes(&w2_bytes),
        attn_norm_w: gpu.upload_f32(attn_norm_w.as_slice().unwrap()),
        ffn_norm_w: gpu.upload_f32(ffn_norm_w.as_slice().unwrap()),
        q_norm_w: q_norm_w.to_vec(),
        k_norm_w: k_norm_w.to_vec(),
        q_norm_w_gpu: gpu.upload_f32(q_norm_w.as_slice().unwrap()),
        k_norm_w_gpu: gpu.upload_f32(k_norm_w.as_slice().unwrap()),
        wqkv_f32: bf16_bytes_to_f32_vec(&wqkv_bytes),
        wo_f32: bf16_bytes_to_f32_vec(&wo_bytes),
        w1_f32: bf16_bytes_to_f32_vec(&w1_bytes),
        w3_f32: bf16_bytes_to_f32_vec(&w3_bytes),
        w2_f32: bf16_bytes_to_f32_vec(&w2_bytes),
    };

    let prefix_len = 20;
    let text_len = 10;
    let total_len = prefix_len + text_len;
    let token_ids: Vec<usize> = (100..100 + total_len).collect();

    // Build embeddings matrix [total_len, DIM]
    let mut x_all = Array2::<f32>::zeros((total_len, DIM));
    for (t, &tok) in token_ids.iter().enumerate() {
        for d in 0..DIM {
            x_all[[t, d]] = embeddings[[tok, d]];
        }
    }

    let max_seq = total_len + 10;
    let freqs_cis = precompute_freqs_cis(max_seq, HEAD_DIM, ROPE_BASE);

    // --- Step 1: Prefill prefix (20 tokens) ---
    println!("Step 1: Prefill {} prefix tokens...", prefix_len);
    let x_prefix = x_all.slice(s![0..prefix_len, ..]).to_owned();
    let prefix_freqs_gpu = gpu.upload_f32(
        &freqs_cis.slice(s![0..prefix_len, .., ..]).iter().cloned().collect::<Vec<f32>>(),
    );

    let mut cache = GpuSlowKvCache::new(&gpu, N_LOCAL_HEADS, max_seq, HEAD_DIM);
    let _prefix_out = prefill_slow_layer_gpu(
        &gpu,
        &x_prefix,
        &gw,
        &freqs_cis.slice(s![0..prefix_len, .., ..]).to_owned(),
        &prefix_freqs_gpu,
        &mut cache,
    );
    assert_eq!(cache.len, prefix_len, "cache should have {} entries after prefix prefill", prefix_len);
    println!("  cache.len = {} (correct)", cache.len);

    // --- Step 2: Snapshot ---
    println!("Step 2: Snapshot KV cache...");
    let snapshot = snapshot_kv_caches(std::slice::from_ref(&cache));
    assert_eq!(snapshot.len, prefix_len);
    assert_eq!(snapshot.k_data.len(), 1);
    assert_eq!(snapshot.v_data.len(), 1);
    println!("  snapshot.len = {}, layers = {}", snapshot.len, snapshot.k_data.len());

    // --- Step 3: Append 10 more tokens → output A ---
    println!("Step 3: Append {} text tokens (run A)...", text_len);
    let x_text = x_all.slice(s![prefix_len..total_len, ..]).to_owned();
    let text_freqs_gpu = gpu.upload_f32(
        &freqs_cis.slice(s![prefix_len..total_len, .., ..]).iter().cloned().collect::<Vec<f32>>(),
    );

    let result_a = prefill_slow_layer_gpu_with_cache(
        &gpu,
        &x_text,
        &gw,
        &text_freqs_gpu,
        &mut cache,
    );
    assert_eq!(cache.len, total_len, "cache should have {} entries after text prefill", total_len);
    println!("  cache.len = {} (correct)", cache.len);

    // --- Step 4: Restore from snapshot ---
    println!("Step 4: Restore from snapshot...");
    restore_kv_caches(std::slice::from_mut(&mut cache), &snapshot);
    assert_eq!(cache.len, prefix_len, "after restore, cache.len should be {} but got {}", prefix_len, cache.len);
    println!("  cache.len = {} (correct, restored)", cache.len);

    // --- Step 5: Append same 10 tokens again → output B ---
    println!("Step 5: Append same {} text tokens again (run B)...", text_len);
    let result_b = prefill_slow_layer_gpu_with_cache(
        &gpu,
        &x_text,
        &gw,
        &text_freqs_gpu,
        &mut cache,
    );
    assert_eq!(cache.len, total_len, "cache should have {} entries after second text prefill", total_len);
    println!("  cache.len = {} (correct)", cache.len);

    // --- Step 6: Compare outputs ---
    println!("\nComparing outputs for {} text tokens...", text_len);
    let mut max_diff = 0.0f32;
    let mut max_diff_pos = (0, 0);
    for t in 0..text_len {
        for d in 0..DIM {
            let diff = (result_a[[t, d]] - result_b[[t, d]]).abs();
            if diff > max_diff {
                max_diff = diff;
                max_diff_pos = (t, d);
            }
        }
    }

    let tolerance = 0.0; // Should be bit-identical since it's a memcpy restore
    if max_diff <= tolerance {
        println!(
            "PASS -- max diff: {:.2e} at [{}, {}] (expecting bit-identical: {:.2e})",
            max_diff, max_diff_pos.0, max_diff_pos.1, tolerance,
        );
    } else {
        println!(
            "FAIL -- max diff: {:.2e} at [{}, {}] (expecting bit-identical)",
            max_diff, max_diff_pos.0, max_diff_pos.1,
        );
        let t = max_diff_pos.0;
        println!("  Row {} of result_a (first 8 dims): {:?}",
            t,
            (0..8.min(DIM)).map(|d| result_a[[t, d]]).collect::<Vec<f32>>(),
        );
        println!("  Row {} of result_b (first 8 dims): {:?}",
            t,
            (0..8.min(DIM)).map(|d| result_b[[t, d]]).collect::<Vec<f32>>(),
        );
        std::process::exit(1);
    }
}

// main
// =====================================================================

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut export_dir = PathBuf::from("../export/");
    let mut mode = String::from("t1");
    let mut text = String::from("Hello, my name is VEGA.");
    let mut output = PathBuf::from("output.wav");
    let mut reference_codes = PathBuf::from("../data/vega/reference.npy");
    let mut checkpoint_dir = PathBuf::from("../checkpoints/openaudio-s1-mini");
    let mut max_tokens: usize = 5000;
    let mut temperature: f32 = 0.75;
    let mut top_k: usize = 0;  // unused, Python has no top-k
    let mut top_p: f32 = 0.7;
    let mut seed: u64 = 42;
    let mut dump_chunks: bool = false;
    let mut prosody_prefix: String = "[steady, measured]".to_string();
    let mut draft_layers: usize = 0;
    let mut num_codebooks_override: usize = 0; // 0 = use default (10)
    let mut ref_cache: Option<PathBuf> = None;
    let mut fast_skip_layer: Option<usize> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--export-dir" => {
                i += 1;
                export_dir = PathBuf::from(&args[i]);
            }
            "--mode" => {
                i += 1;
                mode = args[i].clone();
            }
            "--text" => {
                i += 1;
                text = args[i].clone();
            }
            "--output" => {
                i += 1;
                output = PathBuf::from(&args[i]);
            }
            "--reference-codes" => {
                i += 1;
                reference_codes = PathBuf::from(&args[i]);
            }
            "--checkpoint-dir" => {
                i += 1;
                checkpoint_dir = PathBuf::from(&args[i]);
            }
            "--max-tokens" => {
                i += 1;
                max_tokens = args[i].parse().expect("bad --max-tokens");
            }
            "--temperature" => {
                i += 1;
                temperature = args[i].parse().expect("bad --temperature");
            }
            "--top-k" => {
                i += 1;
                top_k = args[i].parse().expect("bad --top-k");
            }
            "--top-p" => {
                i += 1;
                top_p = args[i].parse().expect("bad --top-p");
            }
            "--seed" => {
                i += 1;
                seed = args[i].parse().expect("bad --seed");
            }
            "--dump-chunks" => {
                dump_chunks = true;
            }
            "--prosody-prefix" => {
                i += 1;
                prosody_prefix = args[i].clone();
            }
            "--draft-layers" => {
                i += 1;
                draft_layers = args[i].parse().expect("bad --draft-layers");
            }
            "--num-codebooks" => {
                i += 1;
                num_codebooks_override = args[i].parse().expect("bad --num-codebooks");
            }
            "--ref-cache" => {
                i += 1;
                ref_cache = Some(PathBuf::from(&args[i]));
            }
            "--fast-skip-layer" => {
                i += 1;
                fast_skip_layer = Some(args[i].parse().expect("bad --fast-skip-layer"));
            }
            _ => {
                eprintln!("Unknown arg: {}", args[i]);
                eprintln!("Usage: verify-weights [--export-dir DIR] [--mode t1|t2|t3|t4|t5|t6|bench-dac|generate|stream]");
                eprintln!("       [--text TEXT] [--output FILE] [--reference-codes FILE]");
                eprintln!("       [--checkpoint-dir DIR] [--max-tokens N] [--temperature F]");
                eprintln!("       [--top-k N] [--top-p F] [--seed N] [--dump-chunks]");
                eprintln!("       [--prosody-prefix TEXT] [--ref-cache FILE] [--fast-skip-layer N]");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    println!("Export dir: {}", export_dir.display());
    println!("Mode: {}", mode);
    println!();

    match mode.as_str() {
        "t1" => run_t1(&export_dir),
        "t2" => run_t2(&export_dir),
        "t3" => run_t3(&export_dir),
        "t4" => run_t4(&export_dir),
        "t5" => run_t5(&export_dir),
        "t6" => run_t6(&export_dir),
        "generate" => {
            let config = GenerateConfig {
                export_dir,
                checkpoint_dir,
                text,
                output,
                reference_codes_path: reference_codes,
                max_tokens,
                temperature,
                top_k,
                top_p,
                seed,
                dump_chunks,
                prosody_prefix: prosody_prefix.clone(),
                draft_layers,
                num_codebooks_override,
                ref_cache: ref_cache.clone(),
                fast_skip_layer,
            };
            run_generate(&config);
        }
        "stream" => {
            let config = GenerateConfig {
                export_dir,
                checkpoint_dir,
                text,
                output,
                reference_codes_path: reference_codes,
                max_tokens,
                temperature,
                top_k,
                top_p,
                seed,
                dump_chunks,
                prosody_prefix: prosody_prefix.clone(),
                draft_layers,
                num_codebooks_override,
                ref_cache,
                fast_skip_layer,
            };
            run_stream(&config);
        }
        "bench-bw" => run_bench_bw(&export_dir),
        "bench-dac" => run_bench_dac(&export_dir),
        "test-f16-gemm" => run_test_f16_gemm(&export_dir),
        "test-attn-offset" => test_attention_offset_equivalence(),
        "test-prefill-cache" => test_prefill_cache(&export_dir),
        "test-kv-snapshot" => test_kv_snapshot(&export_dir),
        _ => {
            eprintln!("Unknown mode '{}'. Use t1..t6, bench-dac, test-f16-gemm, test-attn-offset, test-prefill-cache, test-kv-snapshot, generate, or stream.", mode);
            std::process::exit(1);
        }
    }
}
