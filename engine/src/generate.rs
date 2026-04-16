use crate::dac::*;
use crate::gpu::*;
use crate::llm_fast::*;
use crate::llm_ops::*;
use crate::llm_slow::*;
use crate::text::*;
use crate::weights::*;

use half::f16;
use ndarray::{s, Array2};
use ndarray_npy::ReadNpyExt;
use rand::Rng;
use rand::SeedableRng;
use std::fs;
use std::io::BufReader;
use std::path::PathBuf;
use std::time::Instant;

pub fn run_generate(config: &GenerateConfig) {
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
            // Suppress <im_end> only for genuinely premature stops.
            // Natural ratio is ~1.2 tokens/char. Higher floors (e.g. 1.2x) force
            // the model past natural sentence ends, corrupting its internal stopping
            // dynamics — it adapts to suppression and overshoots by 2x.
            // 0.4x only catches true misfires (<1/3 of expected output).
            let min_toks = (chunk_text.len() as f64 * 0.4).max(10.0) as usize;
            elem_min_tokens.push(min_toks);
            let truncated_text: String = if chunk_text.chars().count() > 60 {
                format!("{}...", chunk_text.chars().take(57).collect::<String>())
            } else {
                chunk_text.to_string()
            };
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
                    let im_end_logit = logits[tokenizer.im_end_id - TRIM_OFFSET];
                    if im_end_logit > 0.0 {
                        println!("  [B{}] chunk={} step={}: SUPPRESSED im_end (logit={:.2}, min_tokens={})",
                            elem, chunk_indices[elem] + 1, step, im_end_logit, elem_min_tokens[elem]);
                    }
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
pub struct ChannelSource {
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

pub fn run_stream(config: &GenerateConfig) {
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
        let min_tokens = (chunk_text_str.len() as f64 * 0.4).max(10.0) as usize;
        let mut prev_tokens_2d: Vec<Vec<usize>> = vec![Vec::new(); NUM_CODEBOOKS + 1];

        let chunk_max_tokens = (chunk_text_str.len() as f64 * 4.0).max(50.0) as usize;
        let effective_max = chunk_max_tokens.min(config.max_tokens);
        {
            let truncated: String = if chunk_text_str.chars().count() > 60 {
                format!("{}...", chunk_text_str.chars().take(57).collect::<String>())
            } else {
                chunk_text_str.to_string()
            };
            println!("  [DIAG] chunk={} chars={} min_tokens={} max_tokens={} text=\"{}\"",
                chunk_idx + 1, chunk_text_str.len(), min_tokens, effective_max, truncated);
        }

        let gen_start = Instant::now();
        let mut reached_end = false;
        for step in 0..effective_max {
            if step < min_tokens {
                let im_end_logit = current_logits[tokenizer.im_end_id - TRIM_OFFSET];
                if im_end_logit > 0.0 {
                    println!("  [chunk={}] step={}: SUPPRESSED im_end (logit={:.2}, min_tokens={})",
                        chunk_idx + 1, step, im_end_logit, min_tokens);
                }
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
