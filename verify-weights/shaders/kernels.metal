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

    // Shared memory for scores (max 1024 seq positions per batch) and reductions
    // We process scores in chunks if seq_len > score buffer size
    // For typical use (seq_len <= 512), we can store all scores at once.
    // Use 256 floats for reduction scratch and the rest for scores.
    threadgroup float shared_reduce[256]; // for parallel reductions
    threadgroup float shared_scores[512]; // score storage (handles seq_len up to 512)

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
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint thread_idx [[thread_index_in_threadgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]]
) {
    // ── Tile dimensions ──
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 16;
    constexpr uint WM = 2;   // SIMD groups along M
    constexpr uint WN = 2;   // SIMD groups along N
    // Each SIMD group computes (BM/8/WM) × (BN/8/WN) = 4×4 grid of 8×8 tiles
    constexpr uint TM = BM / (8 * WM);  // 4
    constexpr uint TN = BN / (8 * WN);  // 4

    // ── Threadgroup base in output matrix ──
    uint tg_row = tg_id.y * BM;   // base M row for this threadgroup
    uint tg_col = tg_id.x * BN;   // base N col for this threadgroup

    // ── SIMD group position in 2×2 grid ──
    uint wm = simd_group_id / WN;   // 0 or 1  (along M)
    uint wn = simd_group_id % WN;   // 0 or 1  (along N)

    // ── Shared memory: As[BM][BK] and Bs[BN][BK] stored as half ──
    threadgroup half As[BM * BK];   // BM rows × BK cols
    threadgroup half Bs[BN * BK];   // BN rows × BK cols

    // ── Accumulators: 4×4 grid of 8×8 float tiles ──
    simdgroup_float8x8 acc[TM][TN];
    for (uint i = 0; i < TM; i++) {
        for (uint j = 0; j < TN; j++) {
            acc[i][j] = simdgroup_float8x8(0);
        }
    }

    // ── Number of K tiles ──
    uint num_k_tiles = (K + BK - 1) / BK;

    // ── Main K-loop ──
    for (uint kt = 0; kt < num_k_tiles; kt++) {
        uint k_base = kt * BK;

        // ── Cooperative vectorized load of A[BM × BK] into shared memory ──
        // float4 loads: 4 elements per load, BK/4=4 vectors per row, BM*BK/4=256 total
        // 128 threads → 2 float4 loads per thread (8 elements each, same count)
        {
            constexpr uint BK4 = BK / 4;  // 4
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
                    // Edge case: load element-by-element with bounds check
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

        // ── Cooperative vectorized load of B[BN × BK] into shared memory ──
        // ushort4 loads: 4 bf16 elements per load, convert bf16 -> f32 -> half
        // 128 threads → 2 ushort4 loads per thread
        {
            constexpr uint BK4 = BK / 4;  // 4
            for (uint vec_idx = thread_idx; vec_idx < BN * BK4; vec_idx += 128) {
                uint row = vec_idx / BK4;
                uint col = (vec_idx % BK4) * 4;
                uint global_row = tg_col + row;
                uint global_col = k_base + col;
                uint base = row * BK + col;
                if (global_row < N && global_col + 3 < K) {
                    ushort4 raw = *(device const ushort4*)(B + (uint64_t)global_row * K + global_col);
                    float f0 = as_type<float>(uint(raw.x) << 16);
                    float f1 = as_type<float>(uint(raw.y) << 16);
                    float f2 = as_type<float>(uint(raw.z) << 16);
                    float f3 = as_type<float>(uint(raw.w) << 16);
                    Bs[base]     = half(f0);
                    Bs[base + 1] = half(f1);
                    Bs[base + 2] = half(f2);
                    Bs[base + 3] = half(f3);
                } else {
                    // Edge case: load element-by-element with bounds check
                    for (uint i = 0; i < 4; i++) {
                        if (global_row < N && global_col + i < K) {
                            ushort raw = B[(uint64_t)global_row * K + global_col + i];
                            float f = as_type<float>(uint(raw) << 16);
                            Bs[base + i] = half(f);
                        } else {
                            Bs[base + i] = half(0.0f);
                        }
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ── SIMD group matrix multiply ──
        // This SIMD group handles rows [wm*32 .. wm*32+31] and cols [wn*32 .. wn*32+31]
        // of the output tile, as a 4×4 grid of 8×8 sub-tiles.
        //
        // For each k-step of 8 within BK (2 steps for BK=16):
        //   Load A sub-tiles from As and B sub-tiles from Bs, multiply-accumulate.
        uint sm_row_base = wm * (BM / WM);  // wm * 32
        uint sm_col_base = wn * (BN / WN);  // wn * 32

        for (uint kk = 0; kk < BK; kk += 8) {
            // Load 4 A operand tiles: rows [sm_row_base + i*8 .. +7], cols [kk..kk+7]
            simdgroup_half8x8 a_tile[TM];
            for (uint i = 0; i < TM; i++) {
                simdgroup_load(a_tile[i], As + (sm_row_base + i * 8) * BK + kk, BK);
            }
            // Load 4 B operand tiles: rows [sm_col_base + j*8 .. +7], cols [kk..kk+7]
            // B is stored as Bs[n][k]. We need C[m,n] = A[m,k] * B[n,k] = A * B^T.
            // Load B transposed so simdgroup_multiply_accumulate computes A * B^T.
            simdgroup_half8x8 b_tile[TN];
            for (uint j = 0; j < TN; j++) {
                simdgroup_load(b_tile[j], Bs + (sm_col_base + j * 8) * BK + kk, BK, ulong2(0, 0), true);
            }

            // Multiply-accumulate: acc[i][j] += a_tile[i] * b_tile[j]
            for (uint i = 0; i < TM; i++) {
                for (uint j = 0; j < TN; j++) {
                    simdgroup_multiply_accumulate(acc[i][j], a_tile[i], b_tile[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ── Write results directly to device memory ──
    // Each SIMD group writes its 4×4 grid of 8×8 tiles directly to C[M, N].
    // Interior tiles use simdgroup_store; edge tiles use per-lane thread_elements().
    // No threadgroup scratch needed — threadgroup memory is just 4KB (As + Bs).

    uint out_row_base = tg_row + wm * (BM / WM);
    uint out_col_base = tg_col + wn * (BN / WN);

    for (uint i = 0; i < TM; i++) {
        for (uint j = 0; j < TN; j++) {
            uint row = out_row_base + i * 8;
            uint col = out_col_base + j * 8;

            if (row + 8 <= M && col + 8 <= N) {
                // Interior tile: direct simdgroup_store to device memory
                simdgroup_store(acc[i][j], C + (uint64_t)row * N + col, N);
            } else {
                // Edge tile: per-lane write via thread_elements() — no barriers,
                // no threadgroup scratch. Each lane in the SIMD group holds 2
                // elements of the 8×8 matrix at positions determined by lane ID.
                // M-series mapping: lane t → row t/4, cols (t%4)*2 and (t%4)*2+1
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
    threadgroup float shared_scores[512];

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
