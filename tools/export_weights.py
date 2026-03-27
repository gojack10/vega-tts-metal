#!/usr/bin/env python3
"""
Export Fish Speech openaudio-s1-mini weights to a packed binary format for Rust/Metal inference.

Binary format (model.bin):
  Header:
    - magic: b"FISH" (4 bytes)
    - version: u32 little-endian (currently 1)
    - num_tensors: u32 little-endian
  Index (repeated num_tensors times):
    - name_len: u32 little-endian
    - name: name_len bytes (utf-8)
    - ndim: u32 little-endian
    - shape: ndim x u32 little-endian
    - dtype: u8 (0=bf16, 1=f32, 2=f16)
    - offset: u64 little-endian (byte offset into data section)
  Data section:
    - tensors packed contiguously, bf16 kept as raw 2-byte elements, no padding

Also produces:
  - weights_manifest.json: name -> {shape, dtype, offset, size_bytes}
  - test_input.npy / test_output.npy: verification vectors for layers.0.attention.wqkv.weight
"""

import argparse
import json
import os
import struct
import sys

import numpy as np
import torch


DTYPE_MAP = {
    torch.bfloat16: 0,
    torch.float32: 1,
    torch.float16: 2,
}

DTYPE_NAMES = {
    torch.bfloat16: "bf16",
    torch.float32: "f32",
    torch.float16: "f16",
}

DTYPE_ITEMSIZE = {
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float16: 2,
}


def main():
    parser = argparse.ArgumentParser(
        description="Export Fish Speech model weights to packed binary format"
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="checkpoints/vega-a20",
        help="Path to checkpoint directory containing model.pth",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="export/",
        help="Output directory for exported files",
    )
    args = parser.parse_args()

    checkpoint_path = args.checkpoint_path
    output_dir = args.output_dir

    model_pth = os.path.join(checkpoint_path, "model.pth")
    if not os.path.isfile(model_pth):
        print(f"ERROR: {model_pth} not found", file=sys.stderr)
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Load state dict
    # -------------------------------------------------------------------------
    print(f"Loading {model_pth} ...")
    state_dict = torch.load(model_pth, map_location="cpu", weights_only=True)

    # Sort keys for deterministic order (natural sort by layer number)
    import re

    def natural_sort_key(s):
        return [
            int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", s)
        ]

    sorted_keys = sorted(state_dict.keys(), key=natural_sort_key)

    # -------------------------------------------------------------------------
    # 2. Print all keys, shapes, dtypes
    # -------------------------------------------------------------------------
    print(f"\n{'='*80}")
    print(f"Weight inventory: {len(sorted_keys)} tensors")
    print(f"{'='*80}")
    total_params = 0
    total_bytes_raw = 0
    for key in sorted_keys:
        tensor = state_dict[key]
        numel = tensor.numel()
        nbytes = numel * DTYPE_ITEMSIZE.get(tensor.dtype, tensor.element_size())
        total_params += numel
        total_bytes_raw += nbytes
        print(
            f"  {key:<60s}  shape={str(list(tensor.shape)):<24s}  "
            f"dtype={DTYPE_NAMES.get(tensor.dtype, str(tensor.dtype)):<6s}  "
            f"size={nbytes / 1024 / 1024:.2f} MB"
        )
    print(f"{'='*80}")
    print(f"Total parameters: {total_params:,}")
    print(f"Total raw size:   {total_bytes_raw / 1024 / 1024:.2f} MB")
    print(f"{'='*80}\n")

    # -------------------------------------------------------------------------
    # 3. Build binary file: header + index + data
    # -------------------------------------------------------------------------
    num_tensors = len(sorted_keys)

    # First pass: compute data offsets and build index in memory
    index_entries = []  # list of (name, tensor, offset)
    current_offset = 0
    for key in sorted_keys:
        tensor = state_dict[key]
        nbytes = tensor.numel() * DTYPE_ITEMSIZE.get(
            tensor.dtype, tensor.element_size()
        )
        index_entries.append((key, tensor, current_offset, nbytes))
        current_offset += nbytes

    data_section_size = current_offset

    # Write binary file
    bin_path = os.path.join(output_dir, "model.bin")
    print(f"Writing {bin_path} ...")

    with open(bin_path, "wb") as f:
        # --- Header ---
        f.write(b"FISH")  # magic (4 bytes)
        f.write(struct.pack("<I", 1))  # version u32
        f.write(struct.pack("<I", num_tensors))  # num_tensors u32

        # --- Index ---
        for name, tensor, offset, nbytes in index_entries:
            name_bytes = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_bytes)))  # name_len u32
            f.write(name_bytes)  # name bytes
            shape = list(tensor.shape)
            f.write(struct.pack("<I", len(shape)))  # ndim u32
            for dim in shape:
                f.write(struct.pack("<I", dim))  # shape[i] u32
            dtype_code = DTYPE_MAP.get(tensor.dtype)
            if dtype_code is None:
                print(
                    f"WARNING: unsupported dtype {tensor.dtype} for {name}, "
                    f"converting to bf16"
                )
                dtype_code = 0
            f.write(struct.pack("<B", dtype_code))  # dtype u8
            f.write(struct.pack("<Q", offset))  # offset u64

        # Record where data section starts (for verification)
        data_section_start = f.tell()

        # --- Data section ---
        for name, tensor, offset, nbytes in index_entries:
            # Get raw bytes from the tensor
            # For bf16: tensor.view(torch.uint16) gives us the raw 2-byte values
            # We use numpy for writing. bf16 is not natively supported in numpy,
            # so we reinterpret the bytes directly.
            t_contig = tensor.contiguous()
            if tensor.dtype == torch.bfloat16:
                # Reinterpret bf16 as uint16 to get raw bytes
                raw = t_contig.view(torch.uint16).numpy()
                f.write(raw.tobytes())
            elif tensor.dtype == torch.float16:
                raw = t_contig.view(torch.uint16).numpy()
                f.write(raw.tobytes())
            elif tensor.dtype == torch.float32:
                raw = t_contig.numpy()
                f.write(raw.tobytes())
            else:
                # Fallback: convert to bf16
                t_contig = t_contig.to(torch.bfloat16).contiguous()
                raw = t_contig.view(torch.uint16).numpy()
                f.write(raw.tobytes())

    file_size = os.path.getsize(bin_path)
    print(f"  Total file size:    {file_size / 1024 / 1024:.2f} MB")
    print(f"  Data section start: byte {data_section_start}")
    print(f"  Data section size:  {data_section_size / 1024 / 1024:.2f} MB")
    print(f"  Index size:         {data_section_start - 12} bytes")
    print()

    # -------------------------------------------------------------------------
    # 4. Write weights_manifest.json
    # -------------------------------------------------------------------------
    manifest = {}
    for name, tensor, offset, nbytes in index_entries:
        manifest[name] = {
            "shape": list(tensor.shape),
            "dtype": DTYPE_NAMES.get(tensor.dtype, str(tensor.dtype)),
            "offset": offset,
            "size_bytes": nbytes,
        }

    manifest_path = os.path.join(output_dir, "weights_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {manifest_path}")

    # -------------------------------------------------------------------------
    # 5. Export test case: layers.0.attention.wqkv.weight matmul
    # -------------------------------------------------------------------------
    test_weight_key = "layers.0.attention.wqkv.weight"
    if test_weight_key not in state_dict:
        print(f"WARNING: {test_weight_key} not found, skipping test case")
    else:
        print(f"\nGenerating test case for {test_weight_key} ...")
        wqkv = state_dict[test_weight_key]  # shape [4096, 1024], bf16
        print(f"  Weight shape: {list(wqkv.shape)}, dtype: {wqkv.dtype}")

        # Generate deterministic random input
        rng = torch.Generator()
        rng.manual_seed(42)
        # Generate in float32 then cast to bf16 for reproducibility
        test_input = torch.randn(1024, generator=rng, dtype=torch.float32).to(
            torch.bfloat16
        )
        print(f"  Input shape:  {list(test_input.shape)}, dtype: {test_input.dtype}")

        # Compute output: y = W @ x  (matrix-vector multiply)
        # wqkv is [4096, 1024], input is [1024] -> output is [4096]
        # Keep in f32 for reference — Rust will also compute in f32 after loading bf16 weights
        test_output = torch.mv(wqkv.float(), test_input.float())
        print(f"  Output shape: {list(test_output.shape)}, dtype: {test_output.dtype}")
        print(
            f"  Output stats: min={test_output.float().min().item():.4f}, "
            f"max={test_output.float().max().item():.4f}, "
            f"mean={test_output.float().mean().item():.4f}"
        )

        # Save test weight name so Rust knows which weight to load
        weight_name_path = os.path.join(output_dir, "test_weight_name.txt")
        with open(weight_name_path, "w") as f:
            f.write(test_weight_key)
        print(f"  Saved {weight_name_path}")

        # Save as .npy (float32 for numpy compatibility)
        input_path = os.path.join(output_dir, "test_input.npy")
        output_path = os.path.join(output_dir, "test_output.npy")
        np.save(input_path, test_input.float().numpy())
        np.save(output_path, test_output.numpy())  # already f32
        print(f"  Saved {input_path} (float32, shape {list(test_input.shape)})")
        print(f"  Saved {output_path} (float32, shape {list(test_output.shape)})")

        # Also save the raw bf16 bytes of the input for exact comparison
        input_bf16_path = os.path.join(output_dir, "test_input_bf16.bin")
        with open(input_bf16_path, "wb") as f:
            f.write(test_input.contiguous().view(torch.uint16).numpy().tobytes())
        print(f"  Saved {input_bf16_path} (raw bf16, {test_input.numel() * 2} bytes)")

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print(f"\n{'='*80}")
    print("Export Summary")
    print(f"{'='*80}")
    print(f"  Total tensors:      {num_tensors}")
    print(f"  Total parameters:   {total_params:,}")
    print(f"  Data section size:  {data_section_size:,} bytes ({data_section_size / 1024 / 1024:.2f} MB)")
    print(f"  Binary file size:   {file_size:,} bytes ({file_size / 1024 / 1024:.2f} MB)")
    print(f"  Output directory:   {os.path.abspath(output_dir)}")
    print(f"{'='*80}")
    print("Done.")


if __name__ == "__main__":
    main()
