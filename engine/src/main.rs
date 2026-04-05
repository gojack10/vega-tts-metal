mod gpu;
mod llm_ops;
mod text;
mod weights;
use gpu::*;
use llm_ops::*;
use text::*;
use weights::*;
mod dac;
use dac::*;
mod llm_fast;
use llm_fast::*;
mod llm_slow;
use llm_slow::*;
mod generate;
use generate::*;

use half::f16;
use half::vec::HalfFloatVecExt;
use ndarray::{s, Array2, Array3};
use ndarray_npy::ReadNpyExt;
use rand::Rng;
use rand::SeedableRng;
use std::collections::HashMap;
use std::fs;
use std::io::{BufReader, Seek};
use std::path::PathBuf;
use std::time::Instant;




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
                eprintln!("Usage: engine [--export-dir DIR] [--mode t1|t2|t3|t4|t5|t6|bench-dac|generate|stream]");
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
