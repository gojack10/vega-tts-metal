#!/usr/bin/env python3
"""
P23 Probe: Python Chunked Generation
=====================================
Tests whether Python also produces cutoffs when generating one sentence at a time
(same chunking strategy as our Rust engine), vs. generating everything in one pass.

If Python also cuts off when chunked → problem is inherent to chunking, not our code.
If Python does NOT cut off when chunked → our Rust inference diverges from Python's.
"""

import sys
import os
import time
import json
import torch
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fish_speech.models.text2semantic.inference import (
    init_model,
    generate_long,
)

CHECKPOINT = "checkpoints/vega-a20"
DEVICE = "mps"  # Apple M2
PRECISION = torch.float32  # MPS doesn't support bf16 well
REFERENCE_TEXT = "After running diagnostics on the Praetor suit, it appears that I can activate optional challenges that, when completed, will assist in upgrading your arsenal at an accelerated pace."

# Same sentences used in the Rust test run
SENTENCES = [
    "The history of artificial intelligence began in the 1950s when Alan Turing proposed his famous test.",
    "Early researchers believed that general intelligence could be achieved within a generation.",
    "They were wildly optimistic about the timeline, though their vision proved remarkably prescient.",
    "The first neural networks were simple perceptrons that could only solve linearly separable problems.",
    "It took decades of research before deep learning finally delivered on the original promise.",
    "Today we stand at the threshold of systems that can reason, create, and communicate in ways that would have astonished those early pioneers.",
    "The rapid pace of progress shows no signs of slowing down.",
    "Each breakthrough seems to accelerate the next, creating a feedback loop of innovation.",
    "Some researchers worry that we may not be prepared for the societal implications.",
    "Others argue that the benefits far outweigh the risks if we proceed thoughtfully.",
    "The debate continues with increasing urgency as capabilities expand.",
]

# Sampling params matching Rust engine
TEMPERATURE = 0.8
TOP_P = 0.8
REPETITION_PENALTY = 1.5


def load_reference_codes():
    """Load VEGA reference audio codes."""
    ref = np.load("data/vega/reference.npy")  # shape (10, 220)
    return torch.from_numpy(ref)


def run_chunked_generation(model, decode_fn, ref_codes, sentences):
    """Generate each sentence independently (same as Rust chunking)."""
    results = []

    for i, sentence in enumerate(sentences):
        print(f"\n{'='*60}")
        print(f"Chunk {i+1}/{len(sentences)}: \"{sentence[:70]}...\"")
        print(f"{'='*60}")

        t0 = time.perf_counter()

        for response in generate_long(
            model=model,
            device=DEVICE,
            decode_one_token=decode_fn,
            text=sentence,
            prompt_text=[REFERENCE_TEXT],
            prompt_tokens=[ref_codes],
            num_samples=1,
            max_new_tokens=0,  # Generate until im_end
            top_p=TOP_P,
            temperature=TEMPERATURE,
            repetition_penalty=REPETITION_PENALTY,
        ):
            if response.action == "sample":
                elapsed = time.perf_counter() - t0
                num_tokens = response.codes.shape[1]
                ratio = num_tokens / len(sentence)

                result = {
                    "chunk_idx": i,
                    "text": sentence,
                    "text_chars": len(sentence),
                    "semantic_tokens": num_tokens,
                    "ratio": round(ratio, 2),
                    "elapsed_s": round(elapsed, 1),
                    "mode": "chunked",
                }
                results.append(result)

                print(f"  → {num_tokens} tokens | ratio={ratio:.2f} | {elapsed:.1f}s")

                # Check for potential cutoff (ratio < 0.8 is suspiciously low)
                if ratio < 0.8:
                    print(f"  ⚠ POTENTIAL CUTOFF (ratio {ratio:.2f} < 0.8)")

    return results


def run_single_pass_generation(model, decode_fn, ref_codes, full_text):
    """Generate all text in one pass (Python's normal mode)."""
    print(f"\n{'='*60}")
    print(f"Single-pass: \"{full_text[:70]}...\"")
    print(f"  ({len(full_text)} chars)")
    print(f"{'='*60}")

    t0 = time.perf_counter()

    for response in generate_long(
        model=model,
        device=DEVICE,
        decode_one_token=decode_fn,
        text=full_text,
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
            ratio = num_tokens / len(full_text)

            result = {
                "text": full_text[:100] + "...",
                "text_chars": len(full_text),
                "semantic_tokens": num_tokens,
                "ratio": round(ratio, 2),
                "elapsed_s": round(elapsed, 1),
                "mode": "single_pass",
            }

            print(f"  → {num_tokens} tokens | ratio={ratio:.2f} | {elapsed:.1f}s")
            return result

    return None


def main():
    print("P23 Probe: Python Chunked vs Single-Pass Generation")
    print("=" * 60)

    # Load model
    print(f"\nLoading model from {CHECKPOINT}...")
    print(f"  Device: {DEVICE}, Precision: {PRECISION}")
    model, decode_fn = init_model(CHECKPOINT, DEVICE, PRECISION)
    print(f"  Model loaded.")

    # Load reference
    ref_codes = load_reference_codes()
    print(f"  Reference codes: {ref_codes.shape}")

    # Run chunked generation (same as Rust)
    print("\n\n### MODE 1: CHUNKED (one sentence at a time) ###")
    chunked_results = run_chunked_generation(model, decode_fn, ref_codes, SENTENCES)

    # Run single-pass generation (Python's normal mode)
    print("\n\n### MODE 2: SINGLE-PASS (all text at once) ###")
    full_text = " ".join(SENTENCES)
    single_pass_result = run_single_pass_generation(model, decode_fn, ref_codes, full_text)

    # Summary
    print("\n\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    total_chunked_tokens = sum(r["semantic_tokens"] for r in chunked_results)
    avg_ratio = sum(r["ratio"] for r in chunked_results) / len(chunked_results)
    low_ratio_chunks = [r for r in chunked_results if r["ratio"] < 0.8]

    print(f"\nChunked: {total_chunked_tokens} total tokens across {len(SENTENCES)} chunks")
    print(f"  Average ratio: {avg_ratio:.2f} tokens/char")
    print(f"  Low-ratio chunks (ratio < 0.8): {len(low_ratio_chunks)}")
    for r in low_ratio_chunks:
        print(f"    Chunk {r['chunk_idx']}: ratio={r['ratio']:.2f} | \"{r['text'][:50]}...\"")

    if single_pass_result:
        print(f"\nSingle-pass: {single_pass_result['semantic_tokens']} tokens for {single_pass_result['text_chars']} chars")
        print(f"  Ratio: {single_pass_result['ratio']:.2f} tokens/char")

    # Save results
    output = {
        "probe": "P23",
        "description": "Python chunked vs single-pass generation",
        "params": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "repetition_penalty": REPETITION_PENALTY,
            "checkpoint": CHECKPOINT,
            "device": DEVICE,
        },
        "chunked_results": chunked_results,
        "single_pass_result": single_pass_result,
        "summary": {
            "total_chunked_tokens": total_chunked_tokens,
            "avg_ratio": round(avg_ratio, 2),
            "low_ratio_count": len(low_ratio_chunks),
        },
    }

    with open("probe_p23_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to probe_p23_results.json")


if __name__ == "__main__":
    main()
