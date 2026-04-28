# VEGA TTS — Optimized s1-mini Voice Cloning on Apple Silicon

A high-performance Rust inference engine for real-time voice cloning using the openaudio-s1-mini TTS model on Apple Silicon. Includes 13+ custom Metal GPU compute shaders, generating natural speech faster than realtime on long-form content (0.75x RT, ~1.34x faster than playback) on an M2 Air.

**Platform:** macOS with Apple Silicon (M2+ tested)  
**License:** [Fish Audio Research License](LICENSE)

## Performance

Measured on an Apple M2 Air (commit `8dcce9d`, 2026-04-04):

- **Short-form:** 8.6s for 4.8s audio (1.8x realtime; 2 chunks, 101 tokens)
- **Long-form:** 72.1s for 96.6s audio (**0.75x realtime** — faster than playback; 21 chunks, 2036 tokens)
- **Memory bandwidth:** bf16_matvec kernel at ~99% of raw memory bandwidth in decode
- **Architecture:** B=4 batched decode across chunk groups, batched Metal command buffers (1 GPU sync for 28 slow layers, 1 per fast codebook), GPU-resident KV caches with right-sized allocation, GPU-resident DAC decoder with early per-element spawning, 13+ Metal compute shaders

## Quick Start

### Requirements

- macOS with Apple Silicon (M2 or later)
- Rust toolchain (install via [rustup](https://rustup.rs/))
- Original openaudio-s1-mini checkpoints (~1.6 GB model weights + 704 MB DAC codec)

### Setup

1. **Download model weights:**
   ```bash
   git clone https://huggingface.co/fishaudio/openaudio-s1-mini checkpoints/openaudio-s1-mini
   ```

2. **Export weights to binary format:**
   ```bash
   python tools/export_weights.py
   python tools/export_codec.py
   ```
   This generates `export/model.bin` (1.64 GB) and `export/codec.bin` (704 MB).

3. **Build the Rust engine:**
   ```bash
   cd engine
   cargo build --release
   ```

### Run

```bash
cd engine

# Full TTS pipeline (text → speech)
./target/release/engine --checkpoint-dir ../checkpoints/openaudio-s1-mini --mode generate

# DAC decoder correctness test
./target/release/engine --checkpoint-dir ../checkpoints/openaudio-s1-mini --mode t6

# Per-op benchmark
./target/release/engine --checkpoint-dir ../checkpoints/openaudio-s1-mini --mode bench-dac
```

### HTTP Server

Wrap the Rust binary with a Python HTTP server for TTS streaming:

```bash
python serve.py
```

## Architecture

- **Engine source:** `engine/src/` (dac.rs, generate.rs, gpu.rs, llm_fast.rs, llm_slow.rs, llm_ops.rs, text.rs, weights.rs, main.rs)
- **GPU kernels:** `engine/shaders/kernels.metal` (13+ Metal compute shaders)
- **Framework:** Rust with Apple Accelerate (CPU BLAS) and Metal (GPU)
- **Model:** Dual-autoregressive — a slow AR predicting the primary codebook, a fast AR for the 9 residual codebooks (10 codebooks total; only the first 1024 of 4096 fast logits are used for sampling)

### Key Design Choices

- **GPU-resident KV caches** with right-sized allocation to minimize CPU↔GPU transfers
- **bf16_matvec Metal kernel** hitting ~99% of raw memory bandwidth in decode
- **B=4 batched decode** across grouped chunks for long-form generation
- **Batched Metal command buffers** — 1 GPU sync for all 28 slow layers, 1 per fast codebook
- **GPU-resident DAC decoder** with early per-element spawning during decode
- **Simdgroup GEMM** kernel for prefill

### Known Limitations

- macOS on Apple Silicon only (requires Metal + Accelerate)
- Targets openaudio-s1-mini specifically; not compatible with Fish Audio S2 or later versions

## Acknowledgments

Built on the [openaudio-s1-mini](https://huggingface.co/fishaudio/openaudio-s1-mini) model from [Fish Audio](https://fish.audio). The model weights and this codebase (derived from the upstream [fish-speech](https://github.com/fishaudio/fish-speech) repository) are released under the [Fish Audio Research License](LICENSE).
