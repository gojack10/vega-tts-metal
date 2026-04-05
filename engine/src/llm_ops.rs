use half::bf16;
use ndarray::{s, Array1, Array2, Array3};

// --- Apple Accelerate BLAS FFI ---

#[allow(non_camel_case_types)]
pub type CBLAS_ORDER = i32;
#[allow(non_camel_case_types)]
pub type CBLAS_TRANSPOSE = i32;

pub const CBLAS_ROW_MAJOR: CBLAS_ORDER = 101;
pub const CBLAS_NO_TRANS: CBLAS_TRANSPOSE = 111;
pub const CBLAS_TRANS: CBLAS_TRANSPOSE = 112;

extern "C" {
    pub fn cblas_sgemm(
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

// =====================================================================
// Model architecture constants (from config.json)
// =====================================================================

pub const DIM: usize = 1024;
pub const N_HEAD: usize = 16;
pub const N_LOCAL_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const INTERMEDIATE_SIZE: usize = 3072;
pub const ROPE_BASE: f64 = 1_000_000.0;
pub const NORM_EPS: f32 = 1e-6;
pub const N_LAYERS: usize = 28;

// =====================================================================
// T2 operations: all in f32
// =====================================================================

/// RMSNorm: x * rsqrt(mean(x*x, dim=-1) + eps) * weight
/// Matches the custom RMSNorm in llama.py.
/// weight is bf16 in the model but we load it as f32.
pub fn rms_norm(x: &Array2<f32>, weight: &Array1<f32>, eps: f32) -> Array2<f32> {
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
pub fn per_head_rms_norm(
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
pub fn precompute_freqs_cis(seq_len: usize, head_dim: usize, base: f64) -> Array3<f32> {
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
pub fn apply_rotary_emb(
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
pub fn matmul(a: &Array2<f32>, b: &Array2<f32>) -> Array2<f32> {
    a.dot(b)
}

/// Linear layer (no bias): output = input @ weight.T
/// input: [seq_len, in_dim], weight: [out_dim, in_dim]
/// output: [seq_len, out_dim]
pub fn linear(input: &Array2<f32>, weight: &Array2<f32>) -> Array2<f32> {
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
pub fn silu(x: &Array2<f32>) -> Array2<f32> {
    x.mapv(|v| v * (1.0 / (1.0 + (-v).exp())))
}

/// GQA causal self-attention.
/// q: [seq_len, n_head, head_dim]
/// k: [seq_len, n_kv_head, head_dim]
/// v: [seq_len, n_kv_head, head_dim]
/// Returns: [seq_len, n_head * head_dim]
pub fn gqa_causal_attention(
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
pub fn gqa_causal_attention_with_offset(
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
pub fn gqa_windowed_causal_attention(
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
// Comparison helpers
// =====================================================================

pub fn compare_tensors(name: &str, computed: &[f32], reference: &[f32], tolerance: f32) -> bool {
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

/// Layer weights for a single transformer layer
pub struct LayerWeights {
    pub attn_norm_w: Array1<f32>,
    pub wqkv: Array2<f32>,
    pub q_norm_w: Array1<f32>,
    pub k_norm_w: Array1<f32>,
    pub wo: Array2<f32>,
    pub ffn_norm_w: Array1<f32>,
    pub w1: Array2<f32>,
    pub w3: Array2<f32>,
    pub w2: Array2<f32>,
}

/// Run a single transformer layer (reuses T2 logic).
/// x: [seq_len, dim], returns [seq_len, dim]
pub fn run_layer(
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
