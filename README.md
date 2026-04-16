# VEGA TTS — Optimized s1-mini Voice Cloning on Apple Silicon

A high-performance Rust inference engine for real-time voice cloning using the openaudio-s1-mini TTS model on Apple Silicon. Includes 13+ custom Metal GPU compute shaders, achieving ~19x speedup over reference PyTorch while generating natural speech at 2.7x realtime for long-form content.

**Platform:** macOS with Apple Silicon (M2+ tested)  
**License:** [Fish Audio Research License](LICENSE)

## Performance

- **Short-form:** ~7.5s for 1.7s audio (19x speedup from ~145s baseline)
- **Long-form:** ~220s estimated for 81s audio (~2.7x realtime)
- **Prefill:** 710ms (GPU simdgroup GEMM) | **Decode:** 50ms/token steady-state | **DAC:** 1.6s
- **Memory bandwidth:** bf16_matvec kernel at 99% efficiency (53 GB/s of 53.3 GB/s raw)
- **Architecture:** Batched Metal command buffers (1 GPU sync for 28 slow layers, 1 per fast codebook), 14+ GPU kernels, resident KV caches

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

- **GPU-resident KV caches** to minimize CPU↔GPU transfers
- **bf16_matvec Metal kernel** hitting 99% of raw memory bandwidth in decode
- **Batched Metal command buffers** — 1 GPU sync for all 28 slow layers, 1 per fast codebook
- **Simdgroup GEMM** kernel for prefill

### Known Limitations

- macOS on Apple Silicon only (requires Metal + Accelerate)
- Targets openaudio-s1-mini specifically; not compatible with Fish Audio S2 or later versions

## Acknowledgments

Built on the [openaudio-s1-mini](https://huggingface.co/fishaudio/openaudio-s1-mini) model from [Fish Audio](https://fish.audio). The model weights and this codebase (derived from the upstream [fish-speech](https://github.com/fishaudio/fish-speech) repository) are released under the [Fish Audio Research License](LICENSE).
