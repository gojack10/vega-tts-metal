#!/usr/bin/env python3
"""
P22 Probe: Byte-exact prompt comparison between Python and Rust token assembly.

Builds the prompt for a specific chunk two ways:
1. Python's way: ContentSequence → encode_for_inference (what generate_long uses)
2. Rust-replica: manual token assembly replicating verify-weights/src/main.rs

Any difference reveals a structural divergence that could cause cutoffs/corruption.
Also dumps individual string encodings to check tokenizer parity.

Uses failing chunks from P23b: chunk 18 (cutoff), chunk 30 (cutoff), chunk 11 (corruption).
"""

import sys
import os
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fish_speech.tokenizer import FishTokenizer
from fish_speech.content_sequence import ContentSequence, TextPart, VQPart

CHECKPOINT = "checkpoints/openaudio-s1-mini"
REFERENCE_TEXT = "After running diagnostics on the Praetor suit, it appears that I can activate optional challenges that, when completed, will assist in upgrading your arsenal at an accelerated pace."
NUM_CODEBOOKS = 10
SEMANTIC_BEGIN_ID = None  # Set after loading tokenizer


def chunk_text_rust(text: str) -> list[str]:
    """Replicate Rust's chunk_text function exactly."""
    sentences = []
    current = ""
    chars = list(text)
    i = 0
    while i < len(chars):
        if chars[i] == '\n':
            trimmed = current.strip()
            if trimmed:
                sentences.append(trimmed)
            current = ""
            i += 1
            continue

        current += chars[i]

        if chars[i] in '.!?' and (
            i + 1 >= len(chars) or chars[i + 1] in ' "\'\n'
        ):
            if i + 1 < len(chars) and chars[i + 1] == ' ':
                i += 1
            trimmed = current.strip()
            if trimmed:
                sentences.append(trimmed)
            current = ""
        i += 1

    if current.strip():
        sentences.append(current.strip())

    # Merge short sentences
    min_chunk_chars = 50
    merged = []
    buf = ""
    for s in sentences:
        if not buf:
            buf = s
        else:
            buf += " " + s
        if len(buf) >= min_chunk_chars:
            merged.append(buf)
            buf = ""

    if buf:
        if merged:
            merged[-1] += " " + buf
        else:
            merged.append(buf)

    return merged


def build_prompt_python(tokenizer, ref_codes_np, chunk_text, num_codebooks=10):
    """Build prompt exactly as Python's generate_long does."""
    ref_codes = torch.from_numpy(ref_codes_np)

    seq = ContentSequence(modality="interleave")
    seq.append(
        [TextPart(text=REFERENCE_TEXT), VQPart(codes=ref_codes)],
        add_end=True,
        speaker=0,
    )
    seq.append(
        [TextPart(text=chunk_text)],
        add_end=False,
        speaker=0,
    )

    values, audio_masks, audio_parts = seq.encode_for_inference(
        tokenizer, num_codebooks=num_codebooks
    )
    return values  # shape: [num_codebooks+1, seq_len]


def build_prompt_rust_replica(tokenizer, ref_codes_np, chunk_text, num_codebooks=10):
    """Replicate Rust's manual prompt assembly using Python tokenizer.

    Mirrors main.rs lines 9268-9295 (ref prefix) + 9385 (text tokens).
    """
    semantic_begin_id = tokenizer.semantic_begin_id
    im_end_id = tokenizer.get_token_id("<|im_end|>")
    interleave_id = tokenizer.get_token_id("<|interleave|>")

    speaker_tokens = tokenizer.encode("<|speaker:0|>")
    ref_text_tokens = tokenizer.encode(REFERENCE_TEXT)
    text_tokens = tokenizer.encode(chunk_text)

    ref_t_len = ref_codes_np.shape[1]

    # Build row 0 (main token sequence) — mirrors Rust exactly
    row0 = []
    row0.append(interleave_id)                           # <|interleave|>
    row0.extend(speaker_tokens)                          # <|speaker:0|>
    row0.extend(ref_text_tokens)                         # reference text
    vq_start = len(row0)
    for t in range(ref_t_len):
        row0.append(int(ref_codes_np[0, t]) + semantic_begin_id)  # semantic tokens
    vq_end = len(row0)
    row0.append(im_end_id)                               # <|im_end|>
    row0.extend(speaker_tokens)                          # <|speaker:0|>
    ref_prefix_len = len(row0)
    row0.extend(text_tokens)                             # chunk text tokens

    total_len = len(row0)

    # Build multi-codebook values — mirrors Rust lines 9287-9294
    values = torch.zeros((num_codebooks + 1, total_len), dtype=torch.int)
    for t in range(total_len):
        values[0, t] = row0[t]
    for cb in range(num_codebooks):
        for t_offset in range(ref_t_len):
            pos = vq_start + t_offset
            values[cb + 1, pos] = int(ref_codes_np[cb, t_offset])

    return values, ref_prefix_len, vq_start, vq_end


def main():
    print("=" * 70)
    print("P22 Probe: Byte-exact prompt comparison (Python vs Rust-replica)")
    print("=" * 70)

    # Load tokenizer
    tokenizer = FishTokenizer.from_pretrained(CHECKPOINT)
    print(f"\nTokenizer loaded from {CHECKPOINT}")
    print(f"  semantic_begin_id = {tokenizer.semantic_begin_id}")
    print(f"  semantic_end_id   = {tokenizer.semantic_end_id}")
    print(f"  im_end_id         = {tokenizer.get_token_id('<|im_end|>')}")
    print(f"  interleave_id     = {tokenizer.get_token_id('<|interleave|>')}")

    # Load reference codes
    ref_codes = np.load("data/vega/reference.npy")  # [10, 220]
    print(f"  Reference codes: {ref_codes.shape}")

    # Chunk message.txt the same way Rust does
    with open("message.txt") as f:
        message_text = f.read()
    chunks = chunk_text_rust(message_text)
    print(f"\nChunked message.txt: {len(chunks)} chunks")
    for i, c in enumerate(chunks):
        marker = " <<<" if i in (11, 18, 23, 26, 30, 38) else ""
        print(f"  [{i:2d}]: \"{c[:80]}...\"{marker}" if len(c) > 80 else f"  [{i:2d}]: \"{c}\"{marker}")

    # ===== Section 1: Individual string tokenization =====
    print("\n" + "=" * 70)
    print("Section 1: Individual string tokenization")
    print("=" * 70)

    test_strings = [
        "<|speaker:0|>",
        "<|im_end|>",
        "<|interleave|>",
        REFERENCE_TEXT,
    ]
    # Add a few failing chunk texts
    for idx in [18, 26, 30]:
        if idx < len(chunks):
            test_strings.append(chunks[idx])

    for s in test_strings:
        tokens = tokenizer.encode(s)
        label = s[:60] + "..." if len(s) > 60 else s
        print(f"\n  \"{label}\"")
        print(f"    → {len(tokens)} tokens: {tokens[:20]}{'...' if len(tokens) > 20 else ''}")

    # ===== Section 2: Full prompt comparison =====
    print("\n" + "=" * 70)
    print("Section 2: Full prompt comparison (Python vs Rust-replica)")
    print("=" * 70)

    # Test on failing chunks from P23b
    test_chunks = [18, 26, 30]  # cutoff reproducers
    for chunk_idx in test_chunks:
        if chunk_idx >= len(chunks):
            print(f"\n  Chunk {chunk_idx}: SKIPPED (only {len(chunks)} chunks)")
            continue

        chunk = chunks[chunk_idx]
        print(f"\n--- Chunk {chunk_idx}: \"{chunk[:80]}{'...' if len(chunk) > 80 else ''}\" ---")

        # Build both ways
        py_values = build_prompt_python(tokenizer, ref_codes, chunk)
        rust_values, ref_prefix_len, vq_start, vq_end = build_prompt_rust_replica(
            tokenizer, ref_codes, chunk
        )

        py_row0 = py_values[0].tolist()
        rust_row0 = rust_values[0].tolist()

        print(f"  Python prompt length:       {len(py_row0)}")
        print(f"  Rust-replica prompt length:  {len(rust_row0)}")

        if len(py_row0) != len(rust_row0):
            print(f"  *** LENGTH MISMATCH: {len(py_row0)} vs {len(rust_row0)} ***")

        # Find first difference
        min_len = min(len(py_row0), len(rust_row0))
        first_diff = None
        diff_count = 0
        for i in range(min_len):
            if py_row0[i] != rust_row0[i]:
                if first_diff is None:
                    first_diff = i
                diff_count += 1

        if first_diff is None and len(py_row0) == len(rust_row0):
            print(f"  ✓ EXACT MATCH (row 0, {len(py_row0)} tokens)")
        else:
            print(f"  ✗ MISMATCH: {diff_count} differences, first at position {first_diff}")
            # Show context around first difference
            start = max(0, first_diff - 3)
            end = min(min_len, first_diff + 4)
            print(f"    Python [{start}:{end}]:      {py_row0[start:end]}")
            print(f"    Rust-replica [{start}:{end}]: {rust_row0[start:end]}")

            # Decode the tokens around the difference
            for label, row in [("Python", py_row0), ("Rust-replica", rust_row0)]:
                tokens_around = row[start:end]
                decoded = []
                for t in tokens_around:
                    try:
                        decoded.append(tokenizer.decode([t]))
                    except Exception:
                        decoded.append(f"<special:{t}>")
                print(f"    {label} decoded: {decoded}")

        # Check other codebook rows
        codebook_match = True
        for cb in range(1, NUM_CODEBOOKS + 1):
            py_cb = py_values[cb].tolist()
            rust_cb = rust_values[cb].tolist()
            if py_cb[:min_len] != rust_cb[:min_len]:
                codebook_match = False
                print(f"  ✗ Codebook {cb} MISMATCH")
                break
        if codebook_match:
            print(f"  ✓ All codebook rows match")

    # ===== Section 3: Dump full prompt for Rust comparison =====
    print("\n" + "=" * 70)
    print("Section 3: Rust-replica prompt dump (for diffing with actual Rust output)")
    print("=" * 70)

    # Dump chunk 30 (clearest cutoff: ratio 1.03)
    target_chunk = 30 if 30 < len(chunks) else 18
    chunk = chunks[target_chunk]
    rust_values, ref_prefix_len, vq_start, vq_end = build_prompt_rust_replica(
        tokenizer, ref_codes, chunk
    )
    row0 = rust_values[0].tolist()

    print(f"\n  Chunk {target_chunk}: \"{chunk}\"")
    print(f"  ref_prefix_len={ref_prefix_len}, vq_start={vq_start}, vq_end={vq_end}")
    print(f"  Total prompt tokens: {len(row0)}")
    print(f"\n  Row 0 tokens (full dump for diff with Rust):")

    # Print in segments for readability
    segments = [
        ("interleave", 0, 1),
        ("speaker:0 (1st)", 1, 1 + len(tokenizer.encode("<|speaker:0|>"))),
        ("ref_text", 1 + len(tokenizer.encode("<|speaker:0|>")), vq_start),
        ("ref_audio_codes", vq_start, vq_end),
        ("im_end", vq_end, vq_end + 1),
        ("speaker:0 (2nd)", vq_end + 1, ref_prefix_len),
        ("chunk_text", ref_prefix_len, len(row0)),
    ]
    for name, start, end in segments:
        tokens = row0[start:end]
        print(f"\n    [{name}] positions {start}-{end} ({end-start} tokens):")
        # Print first and last few tokens
        if len(tokens) <= 20:
            print(f"      {tokens}")
        else:
            print(f"      first 10: {tokens[:10]}")
            print(f"      last  10: {tokens[-10:]}")

    # Save full token dump for diff
    import json
    dump = {
        "chunk_idx": target_chunk,
        "chunk_text": chunk,
        "ref_prefix_len": ref_prefix_len,
        "vq_start": vq_start,
        "vq_end": vq_end,
        "row0": row0,
        "speaker_tokens": tokenizer.encode("<|speaker:0|>"),
        "ref_text_tokens": tokenizer.encode(REFERENCE_TEXT),
        "chunk_text_tokens": tokenizer.encode(chunk),
    }
    with open("probe_p22_python_tokens.json", "w") as f:
        json.dump(dump, f, indent=2)
    print(f"\n  Full token dump saved to probe_p22_python_tokens.json")
    print(f"  (Add --dump-prompt to Rust engine and diff against this)")


if __name__ == "__main__":
    main()
