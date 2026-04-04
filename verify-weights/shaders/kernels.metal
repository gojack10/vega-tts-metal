#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// =====================================================================
// bf16 -> f32 conversion helper
//
// IMPORTANT: Metal's `half` type is IEEE fp16 (5-bit exponent, 10-bit mantissa).
// bf16 has 8-bit exponent, 7-bit mantissa (same as f32 upper 16 bits).
// They are NOT the same! We store bf16 as ushort and convert manually.
//
// bf16 to f32: shift left by 16 bits to reconstruct f32 bit pattern.
// =====================================================================
inline float bf16_to_f32(ushort bits) {
    // bf16 is the upper 16 bits of an f32
    uint f32_bits = uint(bits) << 16;
    return as_type<float>(f32_bits);
}

// =====================================================================
// bf16_matvec: W[M, K] (bf16 stored as ushort, row-major) @ x[K] (float) -> y[M] (float)
//
// Optimized: one SIMD group (32 threads) per output row.
// - Input vector x cached in threadgroup shared memory
// - Vectorized ushort4 loads for coalesced weight reads
// - simd_sum() for fast cross-lane reduction
//
// Dispatch: threads_per_group = 256, threadgroups = ceil(M / 8)
// (256 threads / 32 SIMD width = 8 rows per threadgroup)
// =====================================================================
kernel void bf16_matvec(
    device const ushort *W [[buffer(0)]],   // [M, K] bf16 weights as ushort
    device const float *x [[buffer(1)]],    // [K] f32 input vector
    device float *y [[buffer(2)]],          // [M] f32 output vector
    constant uint &M [[buffer(3)]],
    constant uint &K [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    // Cache x in threadgroup shared memory (max K = 3072 across all matvecs)
    threadgroup float x_cache[3072];
    for (uint i = tid_in_tg; i < K; i += tg_size) {
        x_cache[i] = x[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each SIMD group (32 threads) handles one output row
    uint rows_per_tg = tg_size / 32;
    uint row = tg_id * rows_per_tg + simd_gid;
    if (row >= M) return;

    device const ushort *w_row = W + (uint64_t)row * K;

    float acc = 0.0f;

    // Each lane processes elements at stride 128 (32 lanes × 4 elements per ushort4).
    // Adjacent lanes read adjacent ushort4 blocks → coalesced memory access.
    uint k = simd_lid * 4;
    for (; k + 3 < K; k += 32 * 4) {
        ushort4 w_bits = *(device const ushort4 *)(w_row + k);
        acc += bf16_to_f32(w_bits.x) * x_cache[k]
             + bf16_to_f32(w_bits.y) * x_cache[k + 1]
             + bf16_to_f32(w_bits.z) * x_cache[k + 2]
             + bf16_to_f32(w_bits.w) * x_cache[k + 3];
    }
    // Handle remainder (K not multiple of 128)
    for (; k < K; k += 32) {
        if (k < K) {
            acc += bf16_to_f32(w_row[k]) * x_cache[k];
        }
    }

    // SIMD-wide reduction: sum across all 32 lanes
    acc = simd_sum(acc);

    // Lane 0 writes the result
    if (simd_lid == 0) {
        y[row] = acc;
    }
}

// =====================================================================
// rms_norm: y[i] = x[i] * rsqrt(mean(x*x) + eps) * weight[i]
//
// Single-threadgroup kernel: one threadgroup computes the norm for one row.
// Pass 1: parallel sum-of-squares reduction in threadgroup memory.
// Pass 2: each thread normalizes its elements.
//
// Dispatched as: threadgroups = num_rows, threads_per_group = 256
// Each threadgroup handles one row of length N.
// =====================================================================
kernel void rms_norm(
    device const float *x [[buffer(0)]],      // [num_rows, N] input
    device const float *weight [[buffer(1)]],  // [N] norm weights (already f32)
    device float *y [[buffer(2)]],             // [num_rows, N] output
    constant uint &N [[buffer(3)]],
    constant float &eps [[buffer(4)]],
    uint group_id [[threadgroup_position_in_grid]],
    uint tid_in_group [[thread_index_in_threadgroup]],
    uint group_size [[threads_per_threadgroup]]
) {
    // Each threadgroup handles one row
    uint row = group_id;
    device const float *x_row = x + (uint64_t)row * N;
    device float *y_row = y + (uint64_t)row * N;

    // Phase 1: compute partial sum of squares
    threadgroup float shared_sum[256];

    float local_sum = 0.0f;
    for (uint i = tid_in_group; i < N; i += group_size) {
        float val = x_row[i];
        local_sum += val * val;
    }
    shared_sum[tid_in_group] = local_sum;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel reduction
    for (uint stride = group_size / 2; stride > 0; stride >>= 1) {
        if (tid_in_group < stride) {
            shared_sum[tid_in_group] += shared_sum[tid_in_group + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Compute scale factor
    float mean_sq = shared_sum[0] / float(N);
    float scale = rsqrt(mean_sq + eps);

    // Phase 2: normalize and write output
    for (uint i = tid_in_group; i < N; i += group_size) {
        y_row[i] = x_row[i] * scale * weight[i];
    }
}

// =====================================================================
// silu_mul: y[i] = silu(a[i]) * b[i]
// silu(x) = x / (1 + exp(-x))
// Element-wise, for SwiGLU gate computation.
// =====================================================================
kernel void silu_mul(
    device const float *a [[buffer(0)]],   // gate input
    device const float *b [[buffer(1)]],   // up input
    device float *y [[buffer(2)]],         // output
    constant uint &N [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= N) return;
    float av = a[tid];
    float sigmoid_a = 1.0f / (1.0f + exp(-av));
    y[tid] = av * sigmoid_a * b[tid];
}

// =====================================================================
// scatter_kv: Copy K and V vectors for a single position into the KV cache.
//
// src_k: [n_heads * head_dim] (flat K vector for this position)
// src_v: [n_heads * head_dim] (flat V vector for this position, may come from qkv buffer at offset)
// dst_k: [n_heads, max_seq, head_dim] (KV cache K buffer)
// dst_v: [n_heads, max_seq, head_dim] (KV cache V buffer)
//
// For each head h, copies head_dim floats from src[h*head_dim..] to
// dst[h * max_seq * head_dim + pos * head_dim..].
//
// Total threads = n_heads * head_dim. Each thread copies one float.
// =====================================================================
kernel void scatter_kv(
    device const float *src_k [[buffer(0)]],   // [n_heads * head_dim]
    device const float *src_v [[buffer(1)]],   // [n_heads * head_dim]
    device float *dst_k [[buffer(2)]],         // [n_heads * max_seq * head_dim]
    device float *dst_v [[buffer(3)]],         // [n_heads * max_seq * head_dim]
    constant uint &n_heads [[buffer(4)]],
    constant uint &head_dim [[buffer(5)]],
    constant uint &max_seq [[buffer(6)]],
    constant uint &pos [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = n_heads * head_dim;
    if (tid >= total) return;

    uint h = tid / head_dim;
    uint d = tid % head_dim;

    uint src_idx = h * head_dim + d;
    uint dst_idx = h * max_seq * head_dim + pos * head_dim + d;

    dst_k[dst_idx] = src_k[src_idx];
    dst_v[dst_idx] = src_v[src_idx];
}

// =====================================================================
// element_wise_add: c[i] = a[i] + b[i]
// Trivial element-wise addition for residual connections.
// =====================================================================
kernel void element_wise_add(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *c [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < n) c[tid] = a[tid] + b[tid];
}

// =====================================================================
// rope: Apply Rotary Position Embeddings
//
// Processes Q or K vectors: [seq_len, n_heads, head_dim]
// freqs_cis: [seq_len, head_dim/2, 2]  (last dim = cos, sin)
//
// Non-interleaved: pairs (x[2d], x[2d+1]) are rotated together.
// Each thread handles one (seq_pos, head, half_dim_pair).
// =====================================================================
kernel void rope(
    device const float *x [[buffer(0)]],          // [seq_len, n_heads, head_dim]
    device const float *freqs_cis [[buffer(1)]],  // [seq_len, half_dim, 2]
    device float *y [[buffer(2)]],                // [seq_len, n_heads, head_dim]
    constant uint &seq_len [[buffer(3)]],
    constant uint &n_heads [[buffer(4)]],
    constant uint &head_dim [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    uint half_dim = head_dim / 2;
    uint total = seq_len * n_heads * half_dim;
    if (tid >= total) return;

    // Decode tid -> (s, h, d)
    uint d = tid % half_dim;
    uint rem = tid / half_dim;
    uint h = rem % n_heads;
    uint s = rem / n_heads;

    // Input indices for the pair
    uint base_idx = s * (n_heads * head_dim) + h * head_dim + 2 * d;
    float x0 = x[base_idx];
    float x1 = x[base_idx + 1];

    // Freq indices: freqs_cis[s, d, 0] and freqs_cis[s, d, 1]
    uint freq_idx = s * (half_dim * 2) + d * 2;
    float cos_val = freqs_cis[freq_idx];
    float sin_val = freqs_cis[freq_idx + 1];

    y[base_idx]     = x0 * cos_val - x1 * sin_val;
    y[base_idx + 1] = x1 * cos_val + x0 * sin_val;
}

// =====================================================================
// per_head_rms_norm: Per-head QK RMSNorm for attention head normalization.
//
// For each head h in [0, n_heads):
//   y[h*head_dim + d] = x[h*head_dim + d] * rsqrt(mean(x_h^2) + eps) * weight[d]
//
// weight is shared across all heads (length = head_dim).
// One threadgroup per head, with parallel reduction for sum-of-squares.
//
// Dispatched as: threadgroups = n_heads, threads_per_group = 256
// =====================================================================
kernel void per_head_rms_norm(
    device const float *x [[buffer(0)]],       // [n_heads * head_dim] input
    device const float *weight [[buffer(1)]],   // [head_dim] norm weights (shared across heads)
    device float *y [[buffer(2)]],              // [n_heads * head_dim] output
    constant uint &head_dim [[buffer(3)]],
    constant float &eps [[buffer(4)]],
    uint group_id [[threadgroup_position_in_grid]],
    uint tid_in_group [[thread_index_in_threadgroup]],
    uint group_size [[threads_per_threadgroup]]
) {
    // Each threadgroup handles one head
    uint head = group_id;
    device const float *x_head = x + (uint64_t)head * head_dim;
    device float *y_head = y + (uint64_t)head * head_dim;

    // Phase 1: compute partial sum of squares
    threadgroup float shared_sum[256];

    float local_sum = 0.0f;
    for (uint i = tid_in_group; i < head_dim; i += group_size) {
        float val = x_head[i];
        local_sum += val * val;
    }
    shared_sum[tid_in_group] = local_sum;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel reduction
    for (uint stride = group_size / 2; stride > 0; stride >>= 1) {
        if (tid_in_group < stride) {
            shared_sum[tid_in_group] += shared_sum[tid_in_group + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Compute scale factor
    float mean_sq = shared_sum[0] / float(head_dim);
    float scale = rsqrt(mean_sq + eps);

    // Phase 2: normalize and write output
    for (uint i = tid_in_group; i < head_dim; i += group_size) {
        y_head[i] = x_head[i] * scale * weight[i];
    }
}

// =====================================================================
// scaled_dot_product_attention: Single-query GQA attention with softmax.
//
// For each query head h in [0, n_heads):
//   kv_h = h / gqa_ratio
//   scores[ki] = dot(Q[h], K[kv_h, ki]) * scale   for ki in [0, seq_len)
//   weights = softmax(scores)
//   output[h] = weights @ V[kv_h]
//
// One threadgroup per query head, 256 threads per group.
// Uses two-pass approach: (1) compute all scores + find max, (2) exp + sum + weighted V.
//
// K/V cache layout: [n_kv_heads, max_seq_len, head_dim]
// Q layout: [n_heads * head_dim]
// Output layout: [n_heads * head_dim]
// =====================================================================
kernel void scaled_dot_product_attention(
    device const float *q [[buffer(0)]],       // [n_heads * head_dim]
    device const float *k_cache [[buffer(1)]], // [n_kv_heads * max_seq_len * head_dim]
    device const float *v_cache [[buffer(2)]], // [n_kv_heads * max_seq_len * head_dim]
    device float *output [[buffer(3)]],        // [n_heads * head_dim]
    constant uint &n_heads [[buffer(4)]],
    constant uint &n_kv_heads [[buffer(5)]],
    constant uint &head_dim [[buffer(6)]],
    constant uint &seq_len [[buffer(7)]],      // current sequence length (not max)
    constant uint &max_seq_len [[buffer(8)]],
    constant float &scale [[buffer(9)]],
    constant uint &gqa_ratio [[buffer(10)]],
    uint group_id [[threadgroup_position_in_grid]],
    uint tid_in_group [[thread_index_in_threadgroup]],
    uint group_size [[threads_per_threadgroup]]
) {
    uint head = group_id;
    uint kv_h = head / gqa_ratio;

    // Pointers for this head
    device const float *q_head = q + (uint64_t)head * head_dim;
    device const float *k_head = k_cache + (uint64_t)kv_h * max_seq_len * head_dim;
    device const float *v_head = v_cache + (uint64_t)kv_h * max_seq_len * head_dim;
    device float *out_head = output + (uint64_t)head * head_dim;

    // Shared memory for scores and reductions.
    // Max seq_len in practice: ~1024 (270 ref prefix + text + max decode tokens).
    // Metal threadgroup memory limit: 32KB. This uses 256*4 + 2048*4 = 9KB.
    threadgroup float shared_reduce[256]; // for parallel reductions
    threadgroup float shared_scores[2048]; // score storage (handles seq_len up to 2048)

    // ---- Pass 1: Compute all dot-product scores and find global max ----
    // Each thread computes scores for a subset of key positions.
    // For each position, all threads cooperate on the dot product reduction.

    // Strategy: each thread handles a stripe of seq positions.
    // For each position, we compute the full dot product using a threadgroup reduction.

    // First approach: Thread-parallel over seq positions.
    // Each thread computes dot product for its assigned positions independently,
    // iterating over head_dim. This avoids cross-thread reduction per position.

    float local_max = -INFINITY;

    // Each thread computes scores for positions: tid, tid+group_size, tid+2*group_size, ...
    for (uint ki = tid_in_group; ki < seq_len; ki += group_size) {
        device const float *k_vec = k_head + (uint64_t)ki * head_dim;
        float dot = 0.0f;
        for (uint d = 0; d < head_dim; d++) {
            dot += q_head[d] * k_vec[d];
        }
        float s = dot * scale;
        shared_scores[ki] = s;
        local_max = max(local_max, s);
    }

    // Find global max across all threads
    shared_reduce[tid_in_group] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = group_size / 2; stride > 0; stride >>= 1) {
        if (tid_in_group < stride) {
            shared_reduce[tid_in_group] = max(shared_reduce[tid_in_group],
                                               shared_reduce[tid_in_group + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float global_max = shared_reduce[0];

    // ---- Pass 2: Compute exp(score - max) and sum ----
    float local_sum = 0.0f;
    for (uint ki = tid_in_group; ki < seq_len; ki += group_size) {
        float e = exp(shared_scores[ki] - global_max);
        shared_scores[ki] = e;
        local_sum += e;
    }

    // Reduce sum across threads
    shared_reduce[tid_in_group] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = group_size / 2; stride > 0; stride >>= 1) {
        if (tid_in_group < stride) {
            shared_reduce[tid_in_group] += shared_reduce[tid_in_group + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum_exp = shared_reduce[0];

    // Normalize scores to get attention weights
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ki = tid_in_group; ki < seq_len; ki += group_size) {
        shared_scores[ki] /= sum_exp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Pass 3: Compute weighted sum of V vectors ----
    // Each thread computes a stripe of output dimensions
    for (uint d = tid_in_group; d < head_dim; d += group_size) {
        float acc = 0.0f;
        for (uint ki = 0; ki < seq_len; ki++) {
            acc += shared_scores[ki] * v_head[(uint64_t)ki * head_dim + d];
        }
        out_head[d] = acc;
    }
}

// =====================================================================
// bandwidth_test: Pure memory bandwidth measurement.
//
// Reads a buffer as uint4 (16 bytes per load) and accumulates to prevent
// dead code elimination. Measures raw device memory throughput.
//
// Dispatch: threads_per_group = 256, threadgroups = ceil(num_uint4s / (256 * 16))
// Each thread processes 16 uint4s per outer loop iteration.
// =====================================================================
kernel void bandwidth_test(
    device const uint4 *data [[buffer(0)]],
    device uint *out [[buffer(1)]],
    constant uint &num_uint4s [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint total_threads [[threads_per_grid]]
) {
    uint4 acc = uint4(0);
    for (uint i = tid; i < num_uint4s; i += total_threads) {
        acc += data[i];
    }
    // Write per-thread result to prevent compiler from optimizing away reads
    out[tid] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}

// =====================================================================
// bf16_matvec_v2: ushort8 variant (2x ushort4 loads per iteration)
//
// Tests if ALU/ILP is limiting by doubling work per loop iteration.
// Stride becomes 32 * 8 = 256 elements per iteration.
// =====================================================================
kernel void bf16_matvec_v2(
    device const ushort *W [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant uint &M [[buffer(3)]],
    constant uint &K [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float x_cache[3072];
    for (uint i = tid_in_tg; i < K; i += tg_size) {
        x_cache[i] = x[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rows_per_tg = tg_size / 32;
    uint row = tg_id * rows_per_tg + simd_gid;
    if (row >= M) return;

    device const ushort *w_row = W + (uint64_t)row * K;

    float acc = 0.0f;

    uint k = simd_lid * 8;
    for (; k + 7 < K; k += 32 * 8) {
        ushort4 w0 = *(device const ushort4 *)(w_row + k);
        ushort4 w1 = *(device const ushort4 *)(w_row + k + 4);
        acc += bf16_to_f32(w0.x) * x_cache[k]
             + bf16_to_f32(w0.y) * x_cache[k + 1]
             + bf16_to_f32(w0.z) * x_cache[k + 2]
             + bf16_to_f32(w0.w) * x_cache[k + 3]
             + bf16_to_f32(w1.x) * x_cache[k + 4]
             + bf16_to_f32(w1.y) * x_cache[k + 5]
             + bf16_to_f32(w1.z) * x_cache[k + 6]
             + bf16_to_f32(w1.w) * x_cache[k + 7];
    }
    for (; k < K; k += 32) {
        if (k < K) {
            acc += bf16_to_f32(w_row[k]) * x_cache[k];
        }
    }

    acc = simd_sum(acc);
    if (simd_lid == 0) {
        y[row] = acc;
    }
}

// =====================================================================
// bf16_matvec_no_smem: No shared memory variant
//
// Reads x directly from device memory (4-12 KB fits L2 cache).
// Vectorized: 2×ushort4 weight loads + 2×float4 x loads per iteration
// = 8 elements per lane per iteration, stride 256.
// All dimensions in this model (1024, 2048, 3072) are multiples of 8,
// so the main loop handles everything; remainder loop is for safety.
// =====================================================================
kernel void bf16_matvec_no_smem(
    device const ushort *W [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant uint &M [[buffer(3)]],
    constant uint &K [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint rows_per_tg = tg_size / 32;
    uint row = tg_id * rows_per_tg + simd_gid;
    if (row >= M) return;

    device const ushort *w_row = W + (uint64_t)row * K;

    float acc = 0.0f;

    // Main loop: 8 elements per lane per iteration
    // 32 lanes × 8 elements = 256 elements per iteration across SIMD group
    uint k = simd_lid * 8;
    for (; k + 7 < K; k += 32 * 8) {
        // Vectorized weight loads: 2 × ushort4 = 8 bf16 weights
        ushort4 w0 = *(device const ushort4 *)(w_row + k);
        ushort4 w1 = *(device const ushort4 *)(w_row + k + 4);
        // Vectorized x loads: 2 × float4 = 8 f32 values
        float4 x0 = *(device const float4 *)(x + k);
        float4 x1 = *(device const float4 *)(x + k + 4);
        // Accumulate dot products
        acc += bf16_to_f32(w0.x) * x0.x
             + bf16_to_f32(w0.y) * x0.y
             + bf16_to_f32(w0.z) * x0.z
             + bf16_to_f32(w0.w) * x0.w
             + bf16_to_f32(w1.x) * x1.x
             + bf16_to_f32(w1.y) * x1.y
             + bf16_to_f32(w1.z) * x1.z
             + bf16_to_f32(w1.w) * x1.w;
    }
    // Remainder: 4 elements
    if (k + 3 < K) {
        ushort4 w_bits = *(device const ushort4 *)(w_row + k);
        float4 xv = *(device const float4 *)(x + k);
        acc += bf16_to_f32(w_bits.x) * xv.x
             + bf16_to_f32(w_bits.y) * xv.y
             + bf16_to_f32(w_bits.z) * xv.z
             + bf16_to_f32(w_bits.w) * xv.w;
        k += 4;
    }
    // Scalar remainder (for dimensions not divisible by 4)
    for (; k < K; k += 32) {
        if (k < K) {
            acc += bf16_to_f32(w_row[k]) * x[k];
        }
    }

    acc = simd_sum(acc);
    if (simd_lid == 0) {
        y[row] = acc;
    }
}

// =====================================================================
// bf16_matvec_batch2: Batched matvec for B=2
//
// Reads W[M, K] weights ONCE, multiplies by TWO input vectors.
// x layout: [x0[K], x1[K]] contiguous (total 2*K floats)
// y layout: [y0[M], y1[M]] contiguous (total 2*M floats)
//
// Key insight: weight reads are 99% of bandwidth. Reading weights once
// for 2 dot products gives ~2x effective throughput.
// =====================================================================
kernel void bf16_matvec_batch2(
    device const ushort *W [[buffer(0)]],   // [M, K] bf16 weights
    device const float *x [[buffer(1)]],    // [2*K] packed: [x0, x1]
    device float *y [[buffer(2)]],          // [2*M] packed: [y0, y1]
    constant uint &M [[buffer(3)]],
    constant uint &K [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint rows_per_tg = tg_size / 32;
    uint row = tg_id * rows_per_tg + simd_gid;
    if (row >= M) return;

    device const ushort *w_row = W + (uint64_t)row * K;
    device const float *x1 = x + K;  // second input vector

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    // Main loop: 8 elements per lane per iteration
    uint k = simd_lid * 8;
    for (; k + 7 < K; k += 32 * 8) {
        // Read weights ONCE
        ushort4 w0 = *(device const ushort4 *)(w_row + k);
        ushort4 w1 = *(device const ushort4 *)(w_row + k + 4);
        float wf0 = bf16_to_f32(w0.x), wf1 = bf16_to_f32(w0.y);
        float wf2 = bf16_to_f32(w0.z), wf3 = bf16_to_f32(w0.w);
        float wf4 = bf16_to_f32(w1.x), wf5 = bf16_to_f32(w1.y);
        float wf6 = bf16_to_f32(w1.z), wf7 = bf16_to_f32(w1.w);

        // Batch element 0
        float4 a0 = *(device const float4 *)(x + k);
        float4 a1 = *(device const float4 *)(x + k + 4);
        acc0 += wf0*a0.x + wf1*a0.y + wf2*a0.z + wf3*a0.w
              + wf4*a1.x + wf5*a1.y + wf6*a1.z + wf7*a1.w;

        // Batch element 1 (same weights, different activations)
        float4 b0 = *(device const float4 *)(x1 + k);
        float4 b1 = *(device const float4 *)(x1 + k + 4);
        acc1 += wf0*b0.x + wf1*b0.y + wf2*b0.z + wf3*b0.w
              + wf4*b1.x + wf5*b1.y + wf6*b1.z + wf7*b1.w;
    }
    // Remainder: 4 elements
    if (k + 3 < K) {
        ushort4 w_bits = *(device const ushort4 *)(w_row + k);
        float wf0 = bf16_to_f32(w_bits.x), wf1 = bf16_to_f32(w_bits.y);
        float wf2 = bf16_to_f32(w_bits.z), wf3 = bf16_to_f32(w_bits.w);
        float4 a = *(device const float4 *)(x + k);
        float4 b = *(device const float4 *)(x1 + k);
        acc0 += wf0*a.x + wf1*a.y + wf2*a.z + wf3*a.w;
        acc1 += wf0*b.x + wf1*b.y + wf2*b.z + wf3*b.w;
        k += 4;
    }
    for (; k < K; k += 32) {
        if (k < K) {
            float w = bf16_to_f32(w_row[k]);
            acc0 += w * x[k];
            acc1 += w * x1[k];
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_lid == 0) {
        y[row] = acc0;
        y[M + row] = acc1;
    }
}

// =====================================================================
// bf16_matvec_batch3: Batched matvec for B=3
//
// Reads W[M, K] weights ONCE, multiplies by THREE input vectors.
// x layout: [x0[K], x1[K], x2[K]] contiguous (total 3*K floats)
// y layout: [y0[M], y1[M], y2[M]] contiguous (total 3*M floats)
//
// Key insight: weight reads are 99% of bandwidth. Reading weights once
// for 3 dot products gives ~3x effective throughput.
// Register pressure: 3 accumulators + 8 weights + 24 x values = 35 regs/lane.
// =====================================================================
kernel void bf16_matvec_batch3(
    device const ushort *W [[buffer(0)]],   // [M, K] bf16 weights
    device const float *x [[buffer(1)]],    // [3*K] packed: [x0, x1, x2]
    device float *y [[buffer(2)]],          // [3*M] packed: [y0, y1, y2]
    constant uint &M [[buffer(3)]],
    constant uint &K [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint rows_per_tg = tg_size / 32;
    uint row = tg_id * rows_per_tg + simd_gid;
    if (row >= M) return;

    device const ushort *w_row = W + (uint64_t)row * K;
    device const float *x1 = x + K;   // second input vector
    device const float *x2 = x + 2*K; // third input vector

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;

    // Main loop: 8 elements per lane per iteration
    uint k = simd_lid * 8;
    for (; k + 7 < K; k += 32 * 8) {
        // Read weights ONCE
        ushort4 w0 = *(device const ushort4 *)(w_row + k);
        ushort4 w1 = *(device const ushort4 *)(w_row + k + 4);
        float wf0 = bf16_to_f32(w0.x), wf1 = bf16_to_f32(w0.y);
        float wf2 = bf16_to_f32(w0.z), wf3 = bf16_to_f32(w0.w);
        float wf4 = bf16_to_f32(w1.x), wf5 = bf16_to_f32(w1.y);
        float wf6 = bf16_to_f32(w1.z), wf7 = bf16_to_f32(w1.w);

        // Batch element 0
        float4 a0 = *(device const float4 *)(x + k);
        float4 a1 = *(device const float4 *)(x + k + 4);
        acc0 += wf0*a0.x + wf1*a0.y + wf2*a0.z + wf3*a0.w
              + wf4*a1.x + wf5*a1.y + wf6*a1.z + wf7*a1.w;

        // Batch element 1 (same weights, different activations)
        float4 b0 = *(device const float4 *)(x1 + k);
        float4 b1 = *(device const float4 *)(x1 + k + 4);
        acc1 += wf0*b0.x + wf1*b0.y + wf2*b0.z + wf3*b0.w
              + wf4*b1.x + wf5*b1.y + wf6*b1.z + wf7*b1.w;

        // Batch element 2 (same weights, different activations)
        float4 c0 = *(device const float4 *)(x2 + k);
        float4 c1 = *(device const float4 *)(x2 + k + 4);
        acc2 += wf0*c0.x + wf1*c0.y + wf2*c0.z + wf3*c0.w
              + wf4*c1.x + wf5*c1.y + wf6*c1.z + wf7*c1.w;
    }
    // Remainder: 4 elements
    if (k + 3 < K) {
        ushort4 w_bits = *(device const ushort4 *)(w_row + k);
        float wf0 = bf16_to_f32(w_bits.x), wf1 = bf16_to_f32(w_bits.y);
        float wf2 = bf16_to_f32(w_bits.z), wf3 = bf16_to_f32(w_bits.w);
        float4 a = *(device const float4 *)(x + k);
        float4 b = *(device const float4 *)(x1 + k);
        float4 c = *(device const float4 *)(x2 + k);
        acc0 += wf0*a.x + wf1*a.y + wf2*a.z + wf3*a.w;
        acc1 += wf0*b.x + wf1*b.y + wf2*b.z + wf3*b.w;
        acc2 += wf0*c.x + wf1*c.y + wf2*c.z + wf3*c.w;
        k += 4;
    }
    for (; k < K; k += 32) {
        if (k < K) {
            float w = bf16_to_f32(w_row[k]);
            acc0 += w * x[k];
            acc1 += w * x1[k];
            acc2 += w * x2[k];
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    if (simd_lid == 0) {
        y[row] = acc0;
        y[M + row] = acc1;
        y[2*M + row] = acc2;
    }
}

// =====================================================================
// bf16_matvec_batch4: Batched matvec for B=4
//
// Reads W[M, K] weights ONCE, multiplies by FOUR input vectors.
// x layout: [x0[K], x1[K], x2[K], x3[K]] contiguous (total 4*K floats)
// y layout: [y0[M], y1[M], y2[M], y3[M]] contiguous (total 4*M floats)
//
// Key insight: weight reads are 99% of bandwidth. Reading weights once
// for 4 dot products gives ~4x effective throughput.
// Register pressure: 4 accumulators + 8 weights + 32 x values = 44 regs/lane.
// =====================================================================
kernel void bf16_matvec_batch4(
    device const ushort *W [[buffer(0)]],   // [M, K] bf16 weights
    device const float *x [[buffer(1)]],    // [4*K] packed: [x0, x1, x2, x3]
    device float *y [[buffer(2)]],          // [4*M] packed: [y0, y1, y2, y3]
    constant uint &M [[buffer(3)]],
    constant uint &K [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint rows_per_tg = tg_size / 32;
    uint row = tg_id * rows_per_tg + simd_gid;
    if (row >= M) return;

    device const ushort *w_row = W + (uint64_t)row * K;
    device const float *x1 = x + K;   // second input vector
    device const float *x2 = x + 2*K; // third input vector
    device const float *x3 = x + 3*K; // fourth input vector

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    // Main loop: 8 elements per lane per iteration
    uint k = simd_lid * 8;
    for (; k + 7 < K; k += 32 * 8) {
        // Read weights ONCE
        ushort4 w0 = *(device const ushort4 *)(w_row + k);
        ushort4 w1 = *(device const ushort4 *)(w_row + k + 4);
        float wf0 = bf16_to_f32(w0.x), wf1 = bf16_to_f32(w0.y);
        float wf2 = bf16_to_f32(w0.z), wf3 = bf16_to_f32(w0.w);
        float wf4 = bf16_to_f32(w1.x), wf5 = bf16_to_f32(w1.y);
        float wf6 = bf16_to_f32(w1.z), wf7 = bf16_to_f32(w1.w);

        // Batch element 0
        float4 a0 = *(device const float4 *)(x + k);
        float4 a1 = *(device const float4 *)(x + k + 4);
        acc0 += wf0*a0.x + wf1*a0.y + wf2*a0.z + wf3*a0.w
              + wf4*a1.x + wf5*a1.y + wf6*a1.z + wf7*a1.w;

        // Batch element 1 (same weights, different activations)
        float4 b0 = *(device const float4 *)(x1 + k);
        float4 b1 = *(device const float4 *)(x1 + k + 4);
        acc1 += wf0*b0.x + wf1*b0.y + wf2*b0.z + wf3*b0.w
              + wf4*b1.x + wf5*b1.y + wf6*b1.z + wf7*b1.w;

        // Batch element 2 (same weights, different activations)
        float4 c0 = *(device const float4 *)(x2 + k);
        float4 c1 = *(device const float4 *)(x2 + k + 4);
        acc2 += wf0*c0.x + wf1*c0.y + wf2*c0.z + wf3*c0.w
              + wf4*c1.x + wf5*c1.y + wf6*c1.z + wf7*c1.w;

        // Batch element 3 (same weights, different activations)
        float4 d0 = *(device const float4 *)(x3 + k);
        float4 d1 = *(device const float4 *)(x3 + k + 4);
        acc3 += wf0*d0.x + wf1*d0.y + wf2*d0.z + wf3*d0.w
              + wf4*d1.x + wf5*d1.y + wf6*d1.z + wf7*d1.w;
    }
    // Remainder: 4 elements
    if (k + 3 < K) {
        ushort4 w_bits = *(device const ushort4 *)(w_row + k);
        float wf0 = bf16_to_f32(w_bits.x), wf1 = bf16_to_f32(w_bits.y);
        float wf2 = bf16_to_f32(w_bits.z), wf3 = bf16_to_f32(w_bits.w);
        float4 a = *(device const float4 *)(x + k);
        float4 b = *(device const float4 *)(x1 + k);
        float4 c = *(device const float4 *)(x2 + k);
        float4 d = *(device const float4 *)(x3 + k);
        acc0 += wf0*a.x + wf1*a.y + wf2*a.z + wf3*a.w;
        acc1 += wf0*b.x + wf1*b.y + wf2*b.z + wf3*b.w;
        acc2 += wf0*c.x + wf1*c.y + wf2*c.z + wf3*c.w;
        acc3 += wf0*d.x + wf1*d.y + wf2*d.z + wf3*d.w;
        k += 4;
    }
    for (; k < K; k += 32) {
        if (k < K) {
            float w = bf16_to_f32(w_row[k]);
            acc0 += w * x[k];
            acc1 += w * x1[k];
            acc2 += w * x2[k];
            acc3 += w * x3[k];
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (simd_lid == 0) {
        y[row] = acc0;
        y[M + row] = acc1;
        y[2*M + row] = acc2;
        y[3*M + row] = acc3;
    }
}

// =====================================================================
// bf16_gemm: C[M, N] = A[M, K] × B^T[N, K]
//
// A: [M, K] f32 activations, row-major
// B: [N, K] bf16 weights as ushort, row-major (transposed: each row is one output channel)
// C: [M, N] f32 output, row-major
//
// Simple tiled GEMM: each threadgroup computes a TILE_M × TILE_N block of C.
// Threadgroup size: 16 × 16 = 256 threads. Each thread computes one output element.
// Inner loop tiles over K in chunks of TILE_K, loading A and B tiles into shared memory.
//
// Dispatch: ceil(M/TILE_M) × ceil(N/TILE_N) threadgroups, 16 × 16 threads per group.
// =====================================================================
kernel void bf16_gemm(
    device const float *A [[buffer(0)]],     // [M, K] f32 activations
    device const ushort *B [[buffer(1)]],    // [N, K] bf16 weights (transposed)
    device float *C [[buffer(2)]],           // [M, N] f32 output
    constant uint &M [[buffer(3)]],
    constant uint &K [[buffer(4)]],
    constant uint &N [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid_in_tg [[thread_position_in_threadgroup]]
) {
    // Tile dimensions
    constexpr uint TILE_M = 16;
    constexpr uint TILE_N = 16;
    constexpr uint TILE_K = 16;

    // Global row/col this thread is responsible for
    uint row = tg_id.y * TILE_M + tid_in_tg.y;
    uint col = tg_id.x * TILE_N + tid_in_tg.x;

    // Shared memory tiles
    threadgroup float As[TILE_M][TILE_K];
    threadgroup float Bs[TILE_N][TILE_K];

    float acc = 0.0f;

    uint num_k_tiles = (K + TILE_K - 1) / TILE_K;

    for (uint kt = 0; kt < num_k_tiles; kt++) {
        uint k_base = kt * TILE_K;

        // Load A tile: As[tid_in_tg.y][tid_in_tg.x] = A[row, k_base + tid_in_tg.x]
        uint a_k = k_base + tid_in_tg.x;
        if (row < M && a_k < K) {
            As[tid_in_tg.y][tid_in_tg.x] = A[(uint64_t)row * K + a_k];
        } else {
            As[tid_in_tg.y][tid_in_tg.x] = 0.0f;
        }

        // Load B tile: Bs[tid_in_tg.y][tid_in_tg.x] = B[col_for_this_thread, k_base + tid_in_tg.x]
        // tid_in_tg.y indexes the N-tile dimension here (which row of B to load)
        uint b_n = tg_id.x * TILE_N + tid_in_tg.y;
        uint b_k = k_base + tid_in_tg.x;
        if (b_n < N && b_k < K) {
            Bs[tid_in_tg.y][tid_in_tg.x] = bf16_to_f32(B[(uint64_t)b_n * K + b_k]);
        } else {
            Bs[tid_in_tg.y][tid_in_tg.x] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Accumulate: dot product of A row and B column in shared memory
        // C[row, col] += sum_k As[tid_in_tg.y][k] * Bs[col_within_tile][k]
        uint k_limit = min(TILE_K, K - k_base);
        for (uint k = 0; k < k_limit; k++) {
            acc += As[tid_in_tg.y][k] * Bs[tid_in_tg.x][k];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write output
    if (row < M && col < N) {
        C[(uint64_t)row * N + col] = acc;
    }
}

// =====================================================================
// prefill_causal_attention: Batched causal attention for prefill.
//
// Computes multi-head attention over all query positions simultaneously,
// with a causal mask allowing query at position qi to attend to key
// positions kj where kj <= q_offset + qi.
//
// Handles GQA (grouped query attention) with n_heads > n_kv_heads.
// Input Q: f32 [q_len, n_heads * head_dim]  (row-major, heads interleaved)
// K_cache:  f32 [n_kv_heads, max_seq, head_dim]
// V_cache:  f32 [n_kv_heads, max_seq, head_dim]
// Output:   f32 [q_len, n_heads * head_dim]
//
// Dispatch: threadgroups = q_len * n_heads, threads_per_tg = 256
// One threadgroup per (query_position, query_head) pair.
// =====================================================================
kernel void prefill_causal_attention(
    device const float *Q [[buffer(0)]],
    device const float *K_cache [[buffer(1)]],
    device const float *V_cache [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint &q_len [[buffer(4)]],
    constant uint &kv_len [[buffer(5)]],
    constant uint &n_heads [[buffer(6)]],
    constant uint &n_kv_heads [[buffer(7)]],
    constant uint &head_dim [[buffer(8)]],
    constant uint &max_seq [[buffer(9)]],
    constant float &scale [[buffer(10)]],
    constant uint &q_offset [[buffer(11)]],
    uint group_id [[threadgroup_position_in_grid]],
    uint tid_in_group [[thread_index_in_threadgroup]],
    uint group_size [[threads_per_threadgroup]]
) {
    uint qi = group_id / n_heads;
    uint head = group_id % n_heads;
    uint gqa_ratio = n_heads / n_kv_heads;
    uint kv_head = head / gqa_ratio;
    uint causal_limit = q_offset + qi;

    // Pointers for this query position and head
    device const float *q_vec = Q + (uint64_t)qi * n_heads * head_dim + (uint64_t)head * head_dim;
    device const float *k_head = K_cache + (uint64_t)kv_head * max_seq * head_dim;
    device const float *v_head = V_cache + (uint64_t)kv_head * max_seq * head_dim;
    device float *out_vec = out + (uint64_t)qi * n_heads * head_dim + (uint64_t)head * head_dim;

    threadgroup float shared_reduce[256];
    threadgroup float shared_scores[2048];

    // ---- Pass 1: Compute dot-product scores and find global max ----
    float local_max = -INFINITY;

    for (uint kj = tid_in_group; kj < kv_len; kj += group_size) {
        if (kj <= causal_limit) {
            device const float *k_vec = k_head + (uint64_t)kj * head_dim;
            float dot = 0.0f;
            for (uint d = 0; d < head_dim; d++) {
                dot += q_vec[d] * k_vec[d];
            }
            float s = dot * scale;
            shared_scores[kj] = s;
            local_max = max(local_max, s);
        } else {
            shared_scores[kj] = -INFINITY;
        }
    }

    // Parallel reduction to find global max
    shared_reduce[tid_in_group] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = group_size / 2; stride > 0; stride >>= 1) {
        if (tid_in_group < stride) {
            shared_reduce[tid_in_group] = max(shared_reduce[tid_in_group],
                                               shared_reduce[tid_in_group + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float global_max = shared_reduce[0];

    // ---- Pass 2: Compute exp(score - max) and sum ----
    float local_sum = 0.0f;
    for (uint kj = tid_in_group; kj < kv_len; kj += group_size) {
        float e = exp(shared_scores[kj] - global_max);
        shared_scores[kj] = e;
        local_sum += e;
    }

    // Parallel reduction to find sum
    shared_reduce[tid_in_group] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = group_size / 2; stride > 0; stride >>= 1) {
        if (tid_in_group < stride) {
            shared_reduce[tid_in_group] += shared_reduce[tid_in_group + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum_exp = shared_reduce[0];

    // Normalize scores to attention weights
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kj = tid_in_group; kj < kv_len; kj += group_size) {
        shared_scores[kj] /= sum_exp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Pass 3: Weighted sum of V vectors ----
    for (uint d = tid_in_group; d < head_dim; d += group_size) {
        float acc = 0.0f;
        for (uint kj = 0; kj < kv_len; kj++) {
            acc += shared_scores[kj] * v_head[(uint64_t)kj * head_dim + d];
        }
        out_vec[d] = acc;
    }
}

// =====================================================================
// slice_qkv: De-interleave concatenated QKV into separate Q, K, V buffers.
// Input:  [seq_len, q_size + 2*kv_size] where each row is [Q_i, K_i, V_i]
// Output: Q [seq_len * q_size], K [seq_len * kv_size], V [seq_len * kv_size]
// Each thread copies one float.
// =====================================================================
kernel void slice_qkv(
    device const float *qkv [[buffer(0)]],
    device float *q_out [[buffer(1)]],
    device float *k_out [[buffer(2)]],
    device float *v_out [[buffer(3)]],
    constant uint &seq_len [[buffer(4)]],
    constant uint &q_size [[buffer(5)]],
    constant uint &kv_size [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    uint row_size = q_size + 2 * kv_size;
    uint total = seq_len * row_size;
    if (tid >= total) return;

    uint row = tid / row_size;
    uint col = tid % row_size;
    float val = qkv[tid];

    if (col < q_size) {
        q_out[row * q_size + col] = val;
    } else if (col < q_size + kv_size) {
        k_out[row * kv_size + (col - q_size)] = val;
    } else {
        v_out[row * kv_size + (col - q_size - kv_size)] = val;
    }
}

// =====================================================================
// bulk_scatter_kv: Scatter prefill K/V from token-major into head-major KV cache.
// Source: [seq_len, n_kv_heads * head_dim]  (token-major)
// Dest:   [n_kv_heads, max_seq, head_dim]   (head-major)
// Writes positions [start_pos .. start_pos + seq_len].
// Each thread copies one float for both K and V.
// =====================================================================
kernel void bulk_scatter_kv(
    device const float *k_src [[buffer(0)]],
    device const float *v_src [[buffer(1)]],
    device float *k_cache [[buffer(2)]],
    device float *v_cache [[buffer(3)]],
    constant uint &seq_len [[buffer(4)]],
    constant uint &n_kv_heads [[buffer(5)]],
    constant uint &head_dim [[buffer(6)]],
    constant uint &max_seq [[buffer(7)]],
    constant uint &start_pos [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = seq_len * n_kv_heads * head_dim;
    if (tid >= total) return;

    uint kv_size = n_kv_heads * head_dim;
    uint token_idx = tid / kv_size;
    uint remainder = tid % kv_size;
    uint head_idx = remainder / head_dim;
    uint dim_idx = remainder % head_dim;

    uint src_idx = token_idx * kv_size + head_idx * head_dim + dim_idx;
    uint dst_idx = head_idx * (max_seq * head_dim) + (start_pos + token_idx) * head_dim + dim_idx;

    k_cache[dst_idx] = k_src[src_idx];
    v_cache[dst_idx] = v_src[src_idx];
}

// =====================================================================
// snake_activation: y[i] = x[i] + (1/alpha[c]) * sin(alpha[c] * x[i])^2
//
// x: [channels, length] (batch=1 assumed, flattened as channels-major)
// alpha: [channels]
// y: [channels, length] output
//
// Total threads = channels * length. Each thread computes one element.
// =====================================================================
kernel void snake_activation_kernel(
    device const float *x [[buffer(0)]],
    device const float *alpha [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant uint &channels [[buffer(3)]],
    constant uint &length [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = channels * length;
    if (tid >= total) return;

    uint c = tid / length;
    float a = alpha[c];
    float inv_a = 1.0f / (a + 1e-9f);
    float v = x[tid];
    float s = sin(a * v);
    y[tid] = v + inv_a * s * s;
}

// =====================================================================
// f32_gemm: C[M, N] = A[M, K] x B^T[N, K]
//
// Both A and B are f32. Same tiling strategy as bf16_gemm but no bf16 conversion.
// Used for DAC decoder convolutions (f32 weights).
//
// Dispatch: ceil(M/64) x ceil(N/64) threadgroups, 128 threads per group.
// =====================================================================
kernel void f32_gemm(
    device const float *A [[buffer(0)]],     // [M, K] f32
    device const float *B [[buffer(1)]],     // [N, K] f32 (transposed: each row is one output)
    device float *C [[buffer(2)]],           // [M, N] f32 output
    constant uint &M [[buffer(3)]],
    constant uint &K [[buffer(4)]],
    constant uint &N [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint thread_idx [[thread_index_in_threadgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]]
) {
    // Tile dimensions
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 16;
    constexpr uint WM = 2;
    constexpr uint WN = 2;
    constexpr uint TM = BM / (8 * WM);  // 4
    constexpr uint TN = BN / (8 * WN);  // 4

    uint tg_row = tg_id.y * BM;
    uint tg_col = tg_id.x * BN;

    uint wm = simd_group_id / WN;
    uint wn = simd_group_id % WN;

    threadgroup half As[BM * BK];
    threadgroup half Bs[BN * BK];

    simdgroup_float8x8 acc[TM][TN];
    for (uint i = 0; i < TM; i++) {
        for (uint j = 0; j < TN; j++) {
            acc[i][j] = simdgroup_float8x8(0);
        }
    }

    uint num_k_tiles = (K + BK - 1) / BK;

    for (uint kt = 0; kt < num_k_tiles; kt++) {
        uint k_base = kt * BK;

        // Load A tile
        {
            constexpr uint BK4 = BK / 4;
            for (uint vec_idx = thread_idx; vec_idx < BM * BK4; vec_idx += 128) {
                uint row = vec_idx / BK4;
                uint col = (vec_idx % BK4) * 4;
                uint global_row = tg_row + row;
                uint global_col = k_base + col;
                uint base = row * BK + col;
                if (global_row < M && global_col + 3 < K) {
                    float4 v = *(device const float4*)(A + (uint64_t)global_row * K + global_col);
                    As[base]     = half(v.x);
                    As[base + 1] = half(v.y);
                    As[base + 2] = half(v.z);
                    As[base + 3] = half(v.w);
                } else {
                    for (uint i = 0; i < 4; i++) {
                        if (global_row < M && global_col + i < K) {
                            As[base + i] = half(A[(uint64_t)global_row * K + global_col + i]);
                        } else {
                            As[base + i] = half(0.0f);
                        }
                    }
                }
            }
        }

        // Load B tile (f32 instead of bf16)
        {
            constexpr uint BK4 = BK / 4;
            for (uint vec_idx = thread_idx; vec_idx < BN * BK4; vec_idx += 128) {
                uint row = vec_idx / BK4;
                uint col = (vec_idx % BK4) * 4;
                uint global_row = tg_col + row;
                uint global_col = k_base + col;
                uint base = row * BK + col;
                if (global_row < N && global_col + 3 < K) {
                    float4 v = *(device const float4*)(B + (uint64_t)global_row * K + global_col);
                    Bs[base]     = half(v.x);
                    Bs[base + 1] = half(v.y);
                    Bs[base + 2] = half(v.z);
                    Bs[base + 3] = half(v.w);
                } else {
                    for (uint i = 0; i < 4; i++) {
                        if (global_row < N && global_col + i < K) {
                            Bs[base + i] = half(B[(uint64_t)global_row * K + global_col + i]);
                        } else {
                            Bs[base + i] = half(0.0f);
                        }
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sm_row_base = wm * (BM / WM);
        uint sm_col_base = wn * (BN / WN);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a_tile[TM];
            for (uint i = 0; i < TM; i++) {
                simdgroup_load(a_tile[i], As + (sm_row_base + i * 8) * BK + kk, BK);
            }
            simdgroup_half8x8 b_tile[TN];
            for (uint j = 0; j < TN; j++) {
                simdgroup_load(b_tile[j], Bs + (sm_col_base + j * 8) * BK + kk, BK, ulong2(0, 0), true);
            }
            for (uint i = 0; i < TM; i++) {
                for (uint j = 0; j < TN; j++) {
                    simdgroup_multiply_accumulate(acc[i][j], a_tile[i], b_tile[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write results
    uint out_row_base = tg_row + wm * (BM / WM);
    uint out_col_base = tg_col + wn * (BN / WN);

    for (uint i = 0; i < TM; i++) {
        for (uint j = 0; j < TN; j++) {
            uint row = out_row_base + i * 8;
            uint col = out_col_base + j * 8;

            if (row + 8 <= M && col + 8 <= N) {
                simdgroup_store(acc[i][j], C + (uint64_t)row * N + col, N);
            } else {
                auto elems = acc[i][j].thread_elements();
                uint lr = simd_lane_id / 4;
                uint lc = (simd_lane_id % 4) * 2;
                uint gr = row + lr;
                uint gc = col + lc;
                if (gr < M && gc < N)       C[(uint64_t)gr * N + gc]       = elems[0];
                if (gr < M && gc + 1 < N)   C[(uint64_t)gr * N + gc + 1]   = elems[1];
            }
        }
    }
}

// =====================================================================
// f16_gemm: C[M, N] = A[M, K] x B^T[N, K]   (all half precision I/O)
//
// Same tiling as f32_gemm but A, B, C are all half (fp16).
// Accumulation in f32 via simdgroup_float8x8.
// Used for GPU-resident DAC decoder convolutions.
//
// Dispatch: ceil(N/64) x ceil(M/64) threadgroups, 128 threads per group.
// =====================================================================
kernel void f16_gemm(
    device const half *A [[buffer(0)]],      // [M, K] f16 activations
    device const half *B [[buffer(1)]],      // [N, K] f16 weights (transposed)
    device half *C [[buffer(2)]],            // [M, N] f16 output
    constant uint &M [[buffer(3)]],
    constant uint &K [[buffer(4)]],
    constant uint &N [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint thread_idx [[thread_index_in_threadgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 16;
    constexpr uint WM = 2;
    constexpr uint WN = 2;
    constexpr uint TM = BM / (8 * WM);  // 4
    constexpr uint TN = BN / (8 * WN);  // 4

    uint tg_row = tg_id.y * BM;
    uint tg_col = tg_id.x * BN;
    uint wm = simd_group_id / WN;
    uint wn = simd_group_id % WN;

    threadgroup half As[BM * BK];
    threadgroup half Bs[BN * BK];

    simdgroup_float8x8 acc[TM][TN];
    for (uint i = 0; i < TM; i++)
        for (uint j = 0; j < TN; j++)
            acc[i][j] = simdgroup_float8x8(0);

    uint num_k_tiles = (K + BK - 1) / BK;

    for (uint kt = 0; kt < num_k_tiles; kt++) {
        uint k_base = kt * BK;

        // Load A tile (f16 input → half shared memory, no conversion)
        {
            constexpr uint BK4 = BK / 4;
            for (uint vec_idx = thread_idx; vec_idx < BM * BK4; vec_idx += 128) {
                uint row = vec_idx / BK4;
                uint col = (vec_idx % BK4) * 4;
                uint global_row = tg_row + row;
                uint global_col = k_base + col;
                uint base = row * BK + col;
                if (global_row < M && global_col + 3 < K) {
                    half4 v = *(device const half4*)(A + (uint64_t)global_row * K + global_col);
                    As[base]     = v.x;
                    As[base + 1] = v.y;
                    As[base + 2] = v.z;
                    As[base + 3] = v.w;
                } else {
                    for (uint i = 0; i < 4; i++) {
                        if (global_row < M && global_col + i < K)
                            As[base + i] = A[(uint64_t)global_row * K + global_col + i];
                        else
                            As[base + i] = half(0.0f);
                    }
                }
            }
        }

        // Load B tile (f16 input → half shared memory, no conversion)
        {
            constexpr uint BK4 = BK / 4;
            for (uint vec_idx = thread_idx; vec_idx < BN * BK4; vec_idx += 128) {
                uint row = vec_idx / BK4;
                uint col = (vec_idx % BK4) * 4;
                uint global_row = tg_col + row;
                uint global_col = k_base + col;
                uint base = row * BK + col;
                if (global_row < N && global_col + 3 < K) {
                    half4 v = *(device const half4*)(B + (uint64_t)global_row * K + global_col);
                    Bs[base]     = v.x;
                    Bs[base + 1] = v.y;
                    Bs[base + 2] = v.z;
                    Bs[base + 3] = v.w;
                } else {
                    for (uint i = 0; i < 4; i++) {
                        if (global_row < N && global_col + i < K)
                            Bs[base + i] = B[(uint64_t)global_row * K + global_col + i];
                        else
                            Bs[base + i] = half(0.0f);
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sm_row_base = wm * (BM / WM);
        uint sm_col_base = wn * (BN / WN);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a_tile[TM];
            for (uint i = 0; i < TM; i++)
                simdgroup_load(a_tile[i], As + (sm_row_base + i * 8) * BK + kk, BK);
            simdgroup_half8x8 b_tile[TN];
            for (uint j = 0; j < TN; j++)
                simdgroup_load(b_tile[j], Bs + (sm_col_base + j * 8) * BK + kk, BK, ulong2(0, 0), true);
            for (uint i = 0; i < TM; i++)
                for (uint j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a_tile[i], b_tile[j], acc[i][j]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write results as f16
    // Use simdgroup_store to shared memory scratch, then copy to global.
    // Avoids thread_elements() lane mapping issues across GPU families.
    uint out_row_base = tg_row + wm * (BM / WM);
    uint out_col_base = tg_col + wn * (BN / WN);

    threadgroup float *tile_scratch_w = (threadgroup float *)As;
    threadgroup float *my_scratch_w = tile_scratch_w + simd_group_id * 64;

    for (uint i = 0; i < TM; i++) {
        for (uint j = 0; j < TN; j++) {
            uint row = out_row_base + i * 8;
            uint col = out_col_base + j * 8;

            if (row + 8 <= M && col + 8 <= N) {
                // Fast path: entire 8x8 tile is within bounds
                // Store float acc to scratch, then convert to half in global
                simdgroup_store(acc[i][j], my_scratch_w, 8);
                uint lr = simd_lane_id / 4;
                uint lc = (simd_lane_id % 4) * 2;
                uint gr = row + lr;
                uint gc = col + lc;
                C[(uint64_t)gr * N + gc]     = half(my_scratch_w[lr * 8 + lc]);
                C[(uint64_t)gr * N + gc + 1] = half(my_scratch_w[lr * 8 + lc + 1]);
            } else {
                // Edge path: bounds check each element
                simdgroup_store(acc[i][j], my_scratch_w, 8);
                uint lr = simd_lane_id / 4;
                uint lc = (simd_lane_id % 4) * 2;
                uint gr = row + lr;
                uint gc = col + lc;
                if (gr < M && gc < N)       C[(uint64_t)gr * N + gc]       = half(my_scratch_w[lr * 8 + lc]);
                if (gr < M && gc + 1 < N)   C[(uint64_t)gr * N + gc + 1]   = half(my_scratch_w[lr * 8 + lc + 1]);
            }
        }
    }
}

// =====================================================================
// f16 helper kernels for GPU-resident DAC decoder
// =====================================================================

// Snake activation: y = x + sin²(αx) / (α + ε)
// f16 I/O, f32 compute for trig accuracy.
kernel void f16_snake_activation(
    device const half *x [[buffer(0)]],
    device const half *alpha [[buffer(1)]],
    device half *y [[buffer(2)]],
    constant uint &channels [[buffer(3)]],
    constant uint &length [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = channels * length;
    if (tid >= total) return;

    uint c = tid / length;
    float a = float(alpha[c]);
    float inv_a = 1.0f / (a + 1e-9f);
    float v = float(x[tid]);
    float s = sin(a * v);
    y[tid] = half(v + inv_a * s * s);
}

// Bias add: data[ch, len] += bias[ch]
kernel void f16_bias_add(
    device half *data [[buffer(0)]],
    device const half *bias [[buffer(1)]],
    constant uint &out_ch [[buffer(2)]],
    constant uint &length [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = out_ch * length;
    if (tid >= total) return;
    uint c = tid / length;
    data[tid] = half(float(data[tid]) + float(bias[c]));
}

// Residual add: a[i] += b[i]
kernel void f16_residual_add(
    device half *a [[buffer(0)]],
    device const half *b [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    a[tid] = half(float(a[tid]) + float(b[tid]));
}

// Tanh with f16 input → f32 output (final audio stage)
kernel void f16_tanh(
    device const half *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    y[tid] = tanh(float(x[tid]));
}

// f16 GEMM non-transposed: C[M,N] += A[M,K] @ B[K,stride_b]
// B rows have stride stride_b (for shifted padded conv input).
// Accumulates into C — zero C buffer before first call in a series.
kernel void f16_gemm_nn(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device half *C [[buffer(2)]],
    constant uint &M [[buffer(3)]],
    constant uint &K [[buffer(4)]],
    constant uint &N [[buffer(5)]],
    constant uint &stride_b [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint thread_idx [[thread_index_in_threadgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 16;
    constexpr uint WM = 2;
    constexpr uint WN = 2;
    constexpr uint TM = BM / (8 * WM);
    constexpr uint TN = BN / (8 * WN);

    uint tg_row = tg_id.y * BM;
    uint tg_col = tg_id.x * BN;
    uint wm = simd_group_id / WN;
    uint wn = simd_group_id % WN;

    threadgroup half As[BM * BK];
    threadgroup half Bs[BK * BN];

    simdgroup_float8x8 acc[TM][TN];
    for (uint i = 0; i < TM; i++)
        for (uint j = 0; j < TN; j++)
            acc[i][j] = simdgroup_float8x8(0);

    uint num_k_tiles = (K + BK - 1) / BK;

    for (uint kt = 0; kt < num_k_tiles; kt++) {
        uint k_base = kt * BK;

        // Load A tile: A[M, K] -> As[BM, BK]
        {
            constexpr uint BK4 = BK / 4;
            for (uint vec_idx = thread_idx; vec_idx < BM * BK4; vec_idx += 128) {
                uint row = vec_idx / BK4;
                uint col = (vec_idx % BK4) * 4;
                uint global_row = tg_row + row;
                uint global_col = k_base + col;
                uint base = row * BK + col;
                if (global_row < M && global_col + 3 < K) {
                    half4 v = *(device const half4*)(A + (uint64_t)global_row * K + global_col);
                    As[base] = v.x; As[base+1] = v.y; As[base+2] = v.z; As[base+3] = v.w;
                } else {
                    for (uint i = 0; i < 4; i++) {
                        if (global_row < M && global_col + i < K)
                            As[base + i] = A[(uint64_t)global_row * K + global_col + i];
                        else
                            As[base + i] = half(0.0f);
                    }
                }
            }
        }

        // Load B tile: B[K, stride_b] -> Bs[BK, BN]
        // B is NON-transposed, rows indexed by K, cols by N, row stride = stride_b
        {
            constexpr uint BN4 = BN / 4;
            for (uint vec_idx = thread_idx; vec_idx < BK * BN4; vec_idx += 128) {
                uint row = vec_idx / BN4;
                uint col = (vec_idx % BN4) * 4;
                uint global_row = k_base + row;
                uint global_col = tg_col + col;
                uint base = row * BN + col;
                if (global_row < K && global_col + 3 < N) {
                    half4 v = *(device const half4*)(B + (uint64_t)global_row * stride_b + global_col);
                    Bs[base] = v.x; Bs[base+1] = v.y; Bs[base+2] = v.z; Bs[base+3] = v.w;
                } else {
                    for (uint i = 0; i < 4; i++) {
                        if (global_row < K && global_col + i < N)
                            Bs[base + i] = B[(uint64_t)global_row * stride_b + global_col + i];
                        else
                            Bs[base + i] = half(0.0f);
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sm_row_base = wm * (BM / WM);
        uint sm_col_base = wn * (BN / WN);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a_tile[TM];
            for (uint i = 0; i < TM; i++)
                simdgroup_load(a_tile[i], As + (sm_row_base + i * 8) * BK + kk, BK);
            simdgroup_half8x8 b_tile[TN];
            for (uint j = 0; j < TN; j++)
                simdgroup_load(b_tile[j], Bs + kk * BN + (sm_col_base + j * 8), BN);
            for (uint i = 0; i < TM; i++)
                for (uint j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a_tile[i], b_tile[j], acc[i][j]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write: accumulate into existing C
    // Use simdgroup_store to threadgroup scratch, then accumulate into global C.
    // This avoids relying on thread_elements() lane mapping which differs across GPU families.
    uint out_row_base = tg_row + wm * (BM / WM);
    uint out_col_base = tg_col + wn * (BN / WN);

    // Reuse As for scratch (BM*BK = 64*16 = 1024 halves >= 4 simdgroups * 64 floats = 256 floats = 1024 bytes)
    threadgroup float *tile_scratch = (threadgroup float *)As;
    // Each simdgroup gets 64 floats (8x8) = 256 bytes
    threadgroup float *my_scratch = tile_scratch + simd_group_id * 64;

    for (uint i = 0; i < TM; i++) {
        for (uint j = 0; j < TN; j++) {
            uint row = out_row_base + i * 8;
            uint col = out_col_base + j * 8;

            // Store 8x8 accumulator to shared memory in row-major order
            simdgroup_store(acc[i][j], my_scratch, 8);

            // Each of 32 lanes reads 2 elements from scratch and accumulates into C
            uint lr = simd_lane_id / 4;
            uint lc = (simd_lane_id % 4) * 2;
            uint gr = row + lr;
            uint gc = col + lc;
            if (gr < M && gc < N)
                C[(uint64_t)gr * N + gc] = half(float(C[(uint64_t)gr * N + gc]) + my_scratch[lr * 8 + lc]);
            if (gr < M && gc + 1 < N)
                C[(uint64_t)gr * N + gc + 1] = half(float(C[(uint64_t)gr * N + gc + 1]) + my_scratch[lr * 8 + lc + 1]);
        }
    }
}

// =============================================================================
// ConvTranspose1d col2im gather kernel (causal, unpadded)
// =============================================================================
// Gather-based col2im for ConvTranspose1d with built-in causal unpadding.
// gemm_out has shape [out_ch * kernel_size, in_len], reshaped as [out_ch, ks, in_len].
// output has shape [out_ch, out_len] where out_len = in_len * stride (after causal unpad).
// For each output position (oc, ot), gathers at most ceil(ks/stride) contributions.
// When ks = 2*stride (all DAC blocks), exactly 2 contributions per interior position.
kernel void f16_conv_transpose1d_col2im(
    device const half *gemm_out [[buffer(0)]],   // [out_ch * ks, in_len]
    device const half *bias [[buffer(1)]],        // [out_ch]
    device half *output [[buffer(2)]],            // [out_ch, out_len]
    constant uint &out_ch [[buffer(3)]],
    constant uint &kernel_size [[buffer(4)]],
    constant uint &stride [[buffer(5)]],
    constant uint &in_len [[buffer(6)]],
    constant uint &out_len [[buffer(7)]],         // in_len * stride
    uint2 tid [[thread_position_in_grid]]
) {
    uint ot = tid.x;  // output time position
    uint oc = tid.y;  // output channel
    if (oc >= out_ch || ot >= out_len) return;

    float sum = float(bias[oc]);

    // Gather from gemm_out: find kernel taps k where (ot - k) % stride == 0
    uint k_start = ot % stride;
    for (uint k = k_start; k < kernel_size; k += stride) {
        if (k > ot) break;  // unsigned-safe: avoid underflow in (ot - k)
        uint it = (ot - k) / stride;
        if (it < in_len) {
            // gemm_out layout: [out_ch, ks, in_len] row-major
            sum += float(gemm_out[(uint64_t)(oc * kernel_size + k) * in_len + it]);
        }
    }

    output[(uint64_t)oc * out_len + ot] = half(sum);
}

// =============================================================================
// f16 causal padding: copy input [channels, length] into padded output [channels, padded_len]
// Output buffer MUST be pre-zeroed. Copies input to position pad_left within each channel.
// =============================================================================
kernel void f16_causal_pad(
    device const half *input [[buffer(0)]],
    device half *output [[buffer(1)]],
    constant uint &channels [[buffer(2)]],
    constant uint &length [[buffer(3)]],
    constant uint &padded_len [[buffer(4)]],
    constant uint &pad_left [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]]
) {
    uint c = tid.y;
    uint t = tid.x;
    if (c >= channels || t >= length) return;
    output[c * padded_len + pad_left + t] = input[c * length + t];
}
