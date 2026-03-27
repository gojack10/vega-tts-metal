#include <metal_stdlib>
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
// Each thread computes one output row: y[row] = dot(W[row, :], x[:])
// Accumulation in float32 for numerical accuracy.
// =====================================================================
kernel void bf16_matvec(
    device const ushort *W [[buffer(0)]],   // [M, K] bf16 weights as ushort
    device const float *x [[buffer(1)]],    // [K] f32 input vector
    device float *y [[buffer(2)]],          // [M] f32 output vector
    constant uint &M [[buffer(3)]],
    constant uint &K [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= M) return;

    // Pointer to this row of W
    device const ushort *row = W + (uint64_t)tid * K;

    float acc = 0.0f;

    // Process in chunks of 4 for better throughput
    uint k = 0;
    uint K4 = (K / 4) * 4;
    for (; k < K4; k += 4) {
        float w0 = bf16_to_f32(row[k]);
        float w1 = bf16_to_f32(row[k+1]);
        float w2 = bf16_to_f32(row[k+2]);
        float w3 = bf16_to_f32(row[k+3]);
        acc += w0 * x[k] + w1 * x[k+1] + w2 * x[k+2] + w3 * x[k+3];
    }
    // Handle remainder
    for (; k < K; k++) {
        acc += bf16_to_f32(row[k]) * x[k];
    }

    y[tid] = acc;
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
