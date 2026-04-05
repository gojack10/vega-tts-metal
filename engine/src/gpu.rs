use half::f16;
use half::slice::HalfFloatSliceExt;
use crate::llm_ops::NORM_EPS;

/// Metal shader source (embedded at compile time)
pub const METAL_SHADER_SOURCE: &str = include_str!("../shaders/kernels.metal");

/// GPU context holding Metal device, queue, and compiled pipelines
pub struct GpuContext {
    pub device: metal::Device,
    pub queue: metal::CommandQueue,
    pub matvec_pipeline: metal::ComputePipelineState,
    pub rms_norm_pipeline: metal::ComputePipelineState,
    pub silu_mul_pipeline: metal::ComputePipelineState,
    pub rope_pipeline: metal::ComputePipelineState,
    pub per_head_rms_norm_pipeline: metal::ComputePipelineState,
    pub attention_pipeline: metal::ComputePipelineState,
    pub add_pipeline: metal::ComputePipelineState,
    pub scatter_kv_pipeline: metal::ComputePipelineState,
    pub bandwidth_test_pipeline: metal::ComputePipelineState,
    pub matvec_v2_pipeline: metal::ComputePipelineState,
    pub matvec_no_smem_pipeline: metal::ComputePipelineState,
    pub gemm_pipeline: metal::ComputePipelineState,
    pub prefill_attention_pipeline: metal::ComputePipelineState,
    pub slice_qkv_pipeline: metal::ComputePipelineState,
    pub bulk_scatter_kv_pipeline: metal::ComputePipelineState,
    pub snake_pipeline: metal::ComputePipelineState,
    pub f32_gemm_pipeline: metal::ComputePipelineState,
    // f16 DAC kernels
    pub f16_gemm_pipeline: metal::ComputePipelineState,
    pub f16_snake_pipeline: metal::ComputePipelineState,
    pub f16_bias_add_pipeline: metal::ComputePipelineState,
    pub f16_residual_add_pipeline: metal::ComputePipelineState,
    pub f16_tanh_pipeline: metal::ComputePipelineState,
    pub f16_gemm_nn_pipeline: metal::ComputePipelineState,
    pub f16_ct_col2im_pipeline: metal::ComputePipelineState,
    pub f16_causal_pad_pipeline: metal::ComputePipelineState,
    // Batched matvec (B=2): reads weights once, multiplies by 2 input vectors
    pub matvec_batch2_pipeline: metal::ComputePipelineState,
    // Batched matvec (B=3): reads weights once, multiplies by 3 input vectors
    pub matvec_batch3_pipeline: metal::ComputePipelineState,
    // Batched matvec (B=4): reads weights once, multiplies by 4 input vectors
    pub matvec_batch4_pipeline: metal::ComputePipelineState,
    // Second command queue for concurrent DAC
    pub dac_queue: metal::CommandQueue,
}

impl GpuContext {
    pub fn new() -> Self {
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
    pub fn upload_bytes(&self, data: &[u8]) -> metal::Buffer {
        self.device.new_buffer_with_data(
            data.as_ptr() as *const std::ffi::c_void,
            data.len() as u64,
            metal::MTLResourceOptions::StorageModeShared,
        )
    }

    /// Upload f32 slice to a GPU buffer.
    pub fn upload_f32(&self, data: &[f32]) -> metal::Buffer {
        let byte_len = (data.len() * std::mem::size_of::<f32>()) as u64;
        self.device.new_buffer_with_data(
            data.as_ptr() as *const std::ffi::c_void,
            byte_len,
            metal::MTLResourceOptions::StorageModeShared,
        )
    }

    /// Allocate an output buffer of given size in bytes.
    pub fn alloc_buffer(&self, size_bytes: u64) -> metal::Buffer {
        self.device.new_buffer(
            size_bytes,
            metal::MTLResourceOptions::StorageModeShared,
        )
    }

    /// Read f32 data back from a GPU buffer.
    pub fn read_f32(&self, buffer: &metal::Buffer, count: usize) -> Vec<f32> {
        let ptr = buffer.contents() as *const f32;
        let slice = unsafe { std::slice::from_raw_parts(ptr, count) };
        slice.to_vec()
    }

    /// Upload f16 slice to a GPU buffer.
    pub fn upload_f16(&self, data: &[f16]) -> metal::Buffer {
        let byte_len = (data.len() * 2) as u64;
        self.device.new_buffer_with_data(
            data.as_ptr() as *const std::ffi::c_void,
            byte_len,
            metal::MTLResourceOptions::StorageModeShared,
        )
    }

    /// Read f16 GPU buffer back as f32 Vec.
    pub fn read_f16_as_f32(&self, buffer: &metal::Buffer, count: usize) -> Vec<f32> {
        let ptr = buffer.contents() as *const u16;
        let raw = unsafe { std::slice::from_raw_parts(ptr, count) };
        let f16_slice: &[f16] = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f16, count) };
        let mut out = vec![0.0f32; count];
        f16_slice.convert_to_f32_slice(&mut out);
        out
    }

    /// Run bf16 matvec on GPU: W[M,K] @ x[K] -> y[M]
    /// w_buf contains raw bf16 (half) data, x_buf contains f32 data.
    pub fn gpu_matvec(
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
    pub fn gpu_rms_norm(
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
    pub fn gpu_silu_mul(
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
    pub fn gpu_rope(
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
    pub fn matvec_f32(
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
    pub fn gpu_snake_activation(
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
    pub fn gpu_f32_gemm(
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
    pub fn encode_matvec(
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
    pub fn encode_matvec_batch2(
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
    pub fn encode_matvec_batch3(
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
    pub fn encode_matvec_batch4(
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
    pub fn encode_matvec_v2(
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
    pub fn encode_matvec_no_smem(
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
    pub fn encode_rms_norm(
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
    pub fn encode_silu_mul(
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
    pub fn encode_add(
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
    pub fn encode_scatter_kv(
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
    pub fn encode_rope(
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
    pub fn encode_per_head_rms_norm(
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
    pub fn encode_attention(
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
    pub fn encode_gemm(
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
    pub fn encode_prefill_attention(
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
    pub fn encode_slice_qkv(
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
    pub fn encode_bulk_scatter_kv(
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
    pub fn encode_f16_gemm(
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
    pub fn encode_f16_snake(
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
    pub fn encode_f16_bias_add(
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
    pub fn encode_f16_residual_add(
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
    pub fn encode_f16_tanh(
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
    pub fn encode_f16_gemm_nn(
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
    pub fn encode_f16_ct_col2im(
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
    pub fn encode_f16_causal_pad(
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
    pub fn encode_f16_gemm_nn_a_offset(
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
    pub fn read_f16_raw(&self, buffer: &metal::Buffer, count: usize) -> Vec<f16> {
        let ptr = buffer.contents() as *const f16;
        unsafe { std::slice::from_raw_parts(ptr, count) }.to_vec()
    }

    /// Create a new zeroed f16 GPU buffer of given element count.
    pub fn new_f16_buffer_zeroed(&self, count: usize) -> metal::Buffer {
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
    pub fn fused_norm_and_qkv(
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
    pub fn fused_rope_qk(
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
    pub fn fused_pre_attention_fast(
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
    pub fn fused_ffn(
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
