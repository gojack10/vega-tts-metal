use half::f16;
use half::vec::HalfFloatVecExt;
use ndarray::{s, Array1, Array2, Array3};
use rayon::prelude::*;
use std::time::Instant;

use crate::gpu::*;
use crate::llm_ops::*;
use crate::weights::*;
use crate::llm_fast::NUM_CODEBOOKS;

/// Pre-cached DAC decoder weights: ALL weights pre-converted to f16 and uploaded as GPU buffers.
/// Created once at startup, reused for every DAC decode call. Eliminates per-call CPU→GPU weight
/// uploads, f32→f16 conversion, and weight extraction overhead (~72 GPU syncs → 1).
pub struct DacGpuCache {
    /// (transposed_weight_buf, bias_buf) for ConvTranspose1d in decoder blocks 0-3
    pub ct_buffers: Vec<(metal::Buffer, metal::Buffer)>,

    /// Initial conv (k=7, 1024→1536): weight stored as [7, 1536, 1024] with per-tap access via offset
    pub initial_conv_weight: metal::Buffer,
    pub initial_conv_bias: metal::Buffer,

    /// Per decoder block snake alpha (4 blocks)
    pub block_snake_alpha: Vec<metal::Buffer>,

    /// Per residual unit (4 blocks x 3 RUs = 12), indexed as [block_idx * 3 + ru_idx]
    pub ru_snake1_alpha: Vec<metal::Buffer>,
    pub ru_conv1_weight: Vec<metal::Buffer>,   // [7, ch, ch] f16, 7 taps packed contiguously
    pub ru_conv1_bias: Vec<metal::Buffer>,
    pub ru_snake2_alpha: Vec<metal::Buffer>,
    pub ru_conv2_weight: Vec<metal::Buffer>,   // [ch, ch] f16 (k=1)
    pub ru_conv2_bias: Vec<metal::Buffer>,

    /// Final layers
    pub final_snake_alpha: metal::Buffer,
    pub final_conv_weight: metal::Buffer,      // [7, 1, 96] f16, 7 taps packed
    pub final_conv_bias: metal::Buffer,
}

impl DacGpuCache {
    /// Extract conv1d weight taps: from [out_ch, in_ch, kernel_size] to [kernel_size, out_ch, in_ch]
    /// and upload as a single contiguous f16 GPU buffer.
    pub fn extract_conv_taps(weight_f32: &[f32], out_ch: usize, in_ch: usize, kernel_size: usize, gpu: &GpuContext) -> metal::Buffer {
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

    pub fn new(codec: &CodecBin, gpu: &GpuContext) -> Self {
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
// --- Tensor3D: a simple row-major 3D tensor [d0, d1, d2] ---

#[derive(Clone)]
pub struct Tensor3D {
    pub data: Vec<f32>,
    pub d0: usize,
    pub d1: usize,
    pub d2: usize,
}

impl Tensor3D {
    pub fn zeros(d0: usize, d1: usize, d2: usize) -> Self {
        Tensor3D {
            data: vec![0.0; d0 * d1 * d2],
            d0,
            d1,
            d2,
        }
    }

    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        i * self.d1 * self.d2 + j * self.d2 + k
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize, k: usize) -> f32 {
        self.data[self.idx(i, j, k)]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, k: usize, v: f32) {
        let idx = self.idx(i, j, k);
        self.data[idx] = v;
    }

    pub fn stats(&self) -> (f32, f32, f32) {
        let min = self.data.iter().cloned().fold(f32::INFINITY, f32::min);
        let max = self.data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mean = self.data.iter().sum::<f32>() / self.data.len() as f32;
        (min, max, mean)
    }

    pub fn from_flat(data: Vec<f32>, d0: usize, d1: usize, d2: usize) -> Self {
        assert_eq!(data.len(), d0 * d1 * d2, "size mismatch");
        Tensor3D { data, d0, d1, d2 }
    }
}

/// Snake activation: x + sin^2(alpha * x) / alpha
/// x: [batch, channels, length], alpha: [channels] (flattened from [1, C, 1])
pub fn snake_activation(x: &Tensor3D, alpha: &[f32]) -> Tensor3D {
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
pub fn snake_activation_gpu(x: &Tensor3D, alpha: &[f32], gpu: &GpuContext) -> Tensor3D {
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
pub fn snake_activation_fast(x: &Tensor3D, alpha: &[f32]) -> Tensor3D {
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
pub fn conv1d_pointwise_gpu(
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
pub fn conv1d_gpu(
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
pub fn causal_conv1d_gpu(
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
pub fn conv1d(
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
pub fn conv_transpose1d(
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
pub fn pad1d_zeros(x: &Tensor3D, pad_left: usize, pad_right: usize) -> Tensor3D {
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
pub fn unpad1d(x: &Tensor3D, pad_left: usize, pad_right: usize) -> Tensor3D {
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
pub fn causal_conv1d(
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
pub fn causal_conv_transpose1d(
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
pub fn tanh_activation(x: &Tensor3D) -> Tensor3D {
    let mut out = x.clone();
    for v in out.data.iter_mut() {
        *v = v.tanh();
    }
    out
}

/// Add two Tensor3D element-wise (same shape).
pub fn tensor_add(a: &Tensor3D, b: &Tensor3D) -> Tensor3D {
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
pub fn tensor_add_inplace(mut a: Tensor3D, b: &Tensor3D) -> Tensor3D {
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
pub fn residual_unit(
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
pub fn decoder_block(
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
pub fn residual_unit_gpu(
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
pub fn decoder_block_gpu(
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
pub fn layer_norm_1d(x: &[f32], channels: usize, weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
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
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + ((2.0f32 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

/// ConvNeXt block for the quantizer upsample path.
/// x: [batch, channels, length]
/// dwconv -> permute -> layernorm -> pwconv1 -> GELU -> pwconv2 -> gamma -> permute -> residual
pub fn convnext_block(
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
pub fn quantizer_upsample(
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
pub fn quantizer_post_module_transformer(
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
pub fn codebook_lookup(indices: &[i64], codebook: &[f32], codebook_size: usize, codebook_dim: usize) -> Tensor3D {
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
pub fn out_proj_conv1d(input: &Tensor3D, weight: &[f32], bias: &[f32], out_dim: usize, in_dim: usize) -> Tensor3D {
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
/// Accumulated timings (in nanoseconds) for each operation category
/// across the entire DAC decode pipeline.
pub struct DacTimings {
    pub conv1d_ns: u64,
    pub conv_transpose1d_ns: u64,
    pub snake_ns: u64,
    pub transformer_ns: u64,
    pub other_ns: u64,
}

impl DacTimings {
    pub fn new() -> Self {
        DacTimings {
            conv1d_ns: 0,
            conv_transpose1d_ns: 0,
            snake_ns: 0,
            transformer_ns: 0,
            other_ns: 0,
        }
    }

    pub fn total_ns(&self) -> u64 {
        self.conv1d_ns + self.conv_transpose1d_ns + self.snake_ns + self.transformer_ns + self.other_ns
    }

    pub fn print_report(&self, n_frames: usize) {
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
pub fn residual_unit_timed(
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
pub fn decoder_block_timed(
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
pub fn convnext_block_timed(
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
pub fn quantizer_upsample_timed(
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
/// GPU f16 DAC decoder. Runs codebook/transformer/upsample on CPU, then
/// decoder blocks on GPU using f16 GEMM kernels. ConvTranspose1d stays on CPU.
/// When use_dac_queue=true, uses gpu.dac_queue for GPU work (concurrent with main decode).
pub fn dac_decode_gpu_f16(all_codes: &[Vec<i64>], codec: &CodecBin, gpu: &GpuContext, use_dac_queue: bool, dac_cache: &DacGpuCache) -> Vec<f32> {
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
pub fn dac_decode(all_codes: &[Vec<i64>], codec: &CodecBin, gpu: &GpuContext) -> Vec<f32> {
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

pub struct ScratchPool {
    pub buffers: Vec<Vec<f32>>,
}

impl ScratchPool {
    pub fn new() -> Self {
        ScratchPool { buffers: Vec::new() }
    }

    /// Get a zeroed buffer of exactly `size` elements, reusing an existing allocation if possible.
    pub fn get(&mut self, size: usize) -> Vec<f32> {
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
    pub fn put(&mut self, buf: Vec<f32>) {
        // Only keep buffers above a minimum size (4KB = 1024 f32s)
        if buf.capacity() >= 1024 {
            self.buffers.push(buf);
        }
    }

    /// Get a zeroed Tensor3D, reusing a buffer from the pool if possible.
    pub fn get_tensor(&mut self, d0: usize, d1: usize, d2: usize) -> Tensor3D {
        let data = self.get(d0 * d1 * d2);
        Tensor3D { data, d0, d1, d2 }
    }

    /// Return a Tensor3D's data buffer to the pool.
    pub fn put_tensor(&mut self, t: Tensor3D) {
        self.put(t.data);
    }
}

/// CPU-optimized snake activation with buffer reuse from ScratchPool.
pub fn snake_activation_fast_pooled(x: &Tensor3D, alpha: &[f32], pool: &mut ScratchPool) -> Tensor3D {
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
pub fn causal_conv1d_pooled(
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
pub fn conv_transpose1d_pooled(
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
pub fn unpad1d_pooled(x: &Tensor3D, pad_left: usize, pad_right: usize, pool: &mut ScratchPool) -> Tensor3D {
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
pub fn causal_conv_transpose1d_pooled(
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
pub fn residual_unit_pooled(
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
pub fn decoder_block_pooled(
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
pub fn dac_decode_cpu(all_codes: &[Vec<i64>], codec: &CodecBin) -> Vec<f32> {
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
