# Fish Speech - Rust/Metal Voice Cloning Engine

## What This Is
Real-time voice cloning engine for openaudio-s1-mini on Apple M2 Air. Generates speech from text with a cloned voice (VEGA). Written in Rust with 13+ custom Metal GPU kernels.

## Source of Truth
The SiftText tree **"Voice Pipeline"** has the full project context. Start at:
- **"Fish Speech s1-mini"** — top-level project node
- **"Next Steps"** — execution plan, current timing, all optimization history
- **"T15 Long-Form TTS Optimization"** — current optimization hub
- **"Area 8: GEMM Kernel Tiling"** — current/next task

Search SiftText with `ideation_search` query "Fish Speech" or "Next Steps" to find nodes.

## Repo Layout
- `verify-weights/src/main.rs` — The entire Rust inference engine (~7000 lines)
- `verify-weights/shaders/kernels.metal` — 13+ Metal compute shaders
- `verify-weights/build.rs` — Links Apple Accelerate framework
- `tools/export_weights.py` — Exports PyTorch model to model.bin
- `tools/export_codec.py` — Exports DAC codec to codec.bin
- `export/` — Exported weight files (model.bin 1.64 GB, codec.bin 704 MB)
- `checkpoints/openaudio-s1-mini/` — Original model weights

## Build and Test
```bash
cd verify-weights

# Build
cargo build --release

# Correctness test (DAC decoder)
./target/release/verify-weights --checkpoint-dir ../checkpoints/openaudio-s1-mini --mode t6

# Full generation (end-to-end timing)
./target/release/verify-weights --checkpoint-dir ../checkpoints/openaudio-s1-mini --mode generate

# DAC benchmark (per-op breakdown)
./target/release/verify-weights --checkpoint-dir ../checkpoints/openaudio-s1-mini --mode bench-dac
```

## Current Performance (2026-03-27)
- **Short-form: 11.0s** for 2.2s audio (was 145s, **13.2x speedup**)
- **Long-form: 302s** for 81s audio (3.75x realtime)
- Prefill: 2.5s (GPU) | Decode: 58ms/tok steady-state | DAC: 1.6s
- Decode is GPU bandwidth-bound (bf16_matvec kernel 88% BW efficient)
- Prefill GEMM is GPU compute-bound (~40x from peak, next optimization target)
- 13+ Metal kernels, GPU-resident KV caches, 1 sync/layer decode

## Critical Rules
- NEVER use current fish-speech HEAD (v2.0.0/S2) inference code with s1-mini — it silently fails
- Metal `half` is fp16, NOT bf16 — shaders read bf16 as ushort, bit-shift to f32
- Fast AR has NO QK norm (slow AR does)
- Fast AR codebook 0 comes from slow AR argmax, NOT fast AR inference
- num_codebooks=10, only first 1024 of 4096 fast logits used for sampling
