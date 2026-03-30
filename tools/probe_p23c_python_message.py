#!/usr/bin/env python3
"""
P23c Probe: Python Chunked on Corruption-Triggering Chunks
==========================================================
Runs the specific sanitized chunks that corrupt in Rust (~9s good then degeneration)
through Python's chunked generation. If Python also corrupts → model limitation.
If Python is clean → Rust inference divergence.

Chunks tested: 20, 27, 39 from sanitized message.txt (post-P28).
"""

import sys
import os
import time
import json
import torch
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fish_speech.models.text2semantic.inference import init_model, generate_long
from fish_speech.models.dac.inference import load_model as load_dac_model

CHECKPOINT = "checkpoints/vega-a20"
CODEC_PATH = "checkpoints/openaudio-s1-mini/codec.pth"
DEVICE = "mps"
PRECISION = torch.float32
REFERENCE_TEXT = "After running diagnostics on the Praetor suit, it appears that I can activate optional challenges that, when completed, will assist in upgrading your arsenal at an accelerated pace."

TEMPERATURE = 0.8
TOP_P = 0.8
REPETITION_PENALTY = 1.5

# The exact sanitized chunks that corrupt in Rust (post-P28 sanitize_for_speech)
FAILING_CHUNKS = {
    20: "It should return audio as a streaming response. The content type should be audio slash wav or audio slash mp3 or audio slash ogg depending on your format.",
    27: "The audio button click handler should fetch api slash tts with the message text, receive the audio stream, and play it via the Web Audio API or an HTML audio element.",
    39: "For example, I could look at how the existing SSE streaming works in more detail, or look at the Voice Pipeline tree to see if there is reusable TTS infrastructure there.",
}


def load_reference_codes():
    ref = np.load("data/vega/reference.npy")
    return torch.from_numpy(ref)


def load_dac():
    """Load DAC codec for audio decode."""
    codec_path = os.path.join(CHECKPOINT, "firefly-gan-vq-fsq-8x1024-21hz-generator.pth")
    if not os.path.exists(codec_path):
        # Try export path
        codec_path = "export/codec.bin"
    print(f"  Loading DAC from {codec_path}...")
    # Use the model's built-in DAC
    from fish_speech.models.vqgan.modules.firefly import FireflyArchitecture
    # Actually just use the simple DAC path
    return None  # We'll decode with the model's pipeline


def run_chunk(model, decode_fn, ref_codes, chunk_idx, text):
    """Generate a single chunk and return result."""
    print(f"\n{'='*60}")
    print(f"Chunk {chunk_idx}: \"{text[:80]}...\"")
    print(f"  ({len(text)} chars)")
    print(f"{'='*60}")

    t0 = time.perf_counter()
    result = None

    for response in generate_long(
        model=model,
        device=DEVICE,
        decode_one_token=decode_fn,
        text=text,
        prompt_text=[REFERENCE_TEXT],
        prompt_tokens=[ref_codes],
        num_samples=1,
        max_new_tokens=0,
        top_p=TOP_P,
        temperature=TEMPERATURE,
        repetition_penalty=REPETITION_PENALTY,
    ):
        if response.action == "sample":
            elapsed = time.perf_counter() - t0
            num_tokens = response.codes.shape[1]
            ratio = num_tokens / len(text)

            result = {
                "chunk_idx": chunk_idx,
                "text": text,
                "text_chars": len(text),
                "semantic_tokens": num_tokens,
                "ratio": round(ratio, 2),
                "elapsed_s": round(elapsed, 1),
                "codes": response.codes.cpu().numpy().tolist(),
            }

            status = "OK"
            if ratio > 2.5:
                status = "CORRUPTION? (ratio > 2.5)"
            elif ratio < 0.8:
                status = "CUTOFF? (ratio < 0.8)"

            print(f"  → {num_tokens} tokens | ratio={ratio:.2f} | {elapsed:.1f}s | {status}")

    return result


def main():
    print("P23c Probe: Python Chunked on Corruption-Triggering Chunks")
    print("=" * 60)
    print(f"Testing {len(FAILING_CHUNKS)} chunks that corrupt in Rust")

    print(f"\nLoading model from {CHECKPOINT}...")
    print(f"  Device: {DEVICE}, Precision: {PRECISION}")
    model, decode_fn = init_model(CHECKPOINT, DEVICE, PRECISION)
    print(f"  Model loaded.")

    ref_codes = load_reference_codes()
    print(f"  Reference codes: {ref_codes.shape}")

    results = []
    for chunk_idx, text in sorted(FAILING_CHUNKS.items()):
        result = run_chunk(model, decode_fn, ref_codes, chunk_idx, text)
        if result:
            # Save codes for DAC decode
            np.save(f"p23c_codes_{chunk_idx:02d}.npy", np.array(result["codes"]))
            results.append(result)

    # Free LLM memory before loading DAC
    del model, decode_fn
    import gc; gc.collect()
    if hasattr(torch.mps, 'empty_cache'):
        torch.mps.empty_cache()

    # Decode all codes to WAV via DAC
    print(f"\nLoading DAC codec from {CODEC_PATH}...")
    dac_model = load_dac_model("modded_dac_vq", CODEC_PATH, device=DEVICE)
    print(f"  DAC loaded.")

    for r in results:
        chunk_idx = r["chunk_idx"]
        codes_tensor = torch.tensor(r["codes"], device=DEVICE).long().unsqueeze(0)  # [1, 10, T]
        with torch.no_grad():
            audio = dac_model.from_indices(codes_tensor)
        audio_np = audio[0, 0].float().cpu().numpy()
        wav_path = f"p23c_chunk_{chunk_idx:02d}.wav"
        sf.write(wav_path, audio_np, dac_model.sample_rate)
        print(f"  Saved {wav_path} ({len(audio_np)/dac_model.sample_rate:.1f}s)")

    # Summary
    print(f"\n\n{'='*60}")
    print("P23c SUMMARY")
    print("=" * 60)
    print(f"\n{'Chunk':<8} {'Tokens':<8} {'Ratio':<8} {'Rust Tokens':<12} {'Rust Ratio':<10} {'Verdict'}")
    print("-" * 70)

    rust_data = {20: (486, 3.13), 27: (456, 2.73), 39: (680, 4.0)}

    for r in results:
        idx = r["chunk_idx"]
        rust_tok, rust_ratio = rust_data.get(idx, (0, 0))
        verdict = ""
        if r["ratio"] > 2.5:
            verdict = "BOTH CORRUPT"
        elif rust_ratio > 2.5:
            verdict = "RUST ONLY"
        else:
            verdict = "BOTH OK"
        print(f"{idx:<8} {r['semantic_tokens']:<8} {r['ratio']:<8.2f} {rust_tok:<12} {rust_ratio:<10.2f} {verdict}")

    # Save
    output = {
        "probe": "P23c",
        "description": "Python chunked on corruption-triggering sanitized chunks from message.txt",
        "params": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "repetition_penalty": REPETITION_PENALTY,
            "checkpoint": CHECKPOINT,
            "device": DEVICE,
        },
        "rust_reference": rust_data,
        "python_results": [{k: v for k, v in r.items() if k != "codes"} for r in results],
    }

    with open("probe_p23c_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to probe_p23c_results.json")

    # Upload WAVs
    print("\nUploading WAVs...")
    import subprocess
    for chunk_idx in sorted(FAILING_CHUNKS.keys()):
        wav = f"p23c_chunk_{chunk_idx:02d}.wav"
        if os.path.exists(wav):
            subprocess.run(["uv", "run", "tools/upload.py", wav], check=True)


if __name__ == "__main__":
    main()
