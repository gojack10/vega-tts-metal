#!/usr/bin/env python3
"""
Export DAC codec weights to packed binary format for Rust/Metal inference.

This script:
1. Loads codec.pth
2. Prints all keys with shapes and dtypes
3. Denormalizes weight-normed convolutions (original0=weight_g, original1=weight_v)
4. Exports ONLY the quantizer decode path + decoder weights to export/codec.bin
5. Saves export/codec_manifest.json

Weight normalization denormalization:
  weight = weight_g * weight_v / ||weight_v||
  where ||weight_v|| is computed per output channel (dim=0 by default).

Binary format is the same FISH format as export_weights.py (see that file for details).
"""

import argparse
import json
import math
import os
import re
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


def denormalize_weight(weight_g, weight_v):
    """
    Denormalize a weight-normed parameter.
    weight = weight_g * weight_v / ||weight_v||
    where norm is computed along all dims except dim 0 (the output channel dim).

    weight_g shape: [out_channels, 1, 1, ...] (or [out_channels, 1, 1])
    weight_v shape: [out_channels, in_channels, kernel_size, ...]
    """
    # Compute L2 norm of weight_v along all dims except 0
    dims = list(range(1, weight_v.ndim))
    norm = torch.norm(weight_v.float(), dim=dims, keepdim=True)
    # Avoid division by zero
    norm = norm.clamp(min=1e-12)
    weight = weight_g.float() * weight_v.float() / norm
    return weight


def natural_sort_key(s):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", s)
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Export DAC codec weights to packed binary format"
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="checkpoints/openaudio-s1-mini/codec.pth",
        help="Path to codec.pth",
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

    if not os.path.isfile(checkpoint_path):
        print(f"ERROR: {checkpoint_path} not found", file=sys.stderr)
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Load state dict
    # -------------------------------------------------------------------------
    print(f"Loading {checkpoint_path} ...")
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    # Filter: only keep keys with "generator." prefix if present
    if any("generator" in k for k in state_dict):
        state_dict = {
            k.replace("generator.", ""): v
            for k, v in state_dict.items()
            if "generator." in k
        }

    sorted_keys = sorted(state_dict.keys(), key=natural_sort_key)

    # -------------------------------------------------------------------------
    # 2. Print all keys, shapes, dtypes
    # -------------------------------------------------------------------------
    print(f"\n{'='*80}")
    print(f"Codec weight inventory: {len(sorted_keys)} tensors (raw)")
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
            f"  {key:<80s}  shape={str(list(tensor.shape)):<24s}  "
            f"dtype={DTYPE_NAMES.get(tensor.dtype, str(tensor.dtype)):<6s}  "
            f"size={nbytes / 1024 / 1024:.2f} MB"
        )
    print(f"{'='*80}")
    print(f"Total parameters: {total_params:,}")
    print(f"Total raw size:   {total_bytes_raw / 1024 / 1024:.2f} MB")
    print(f"{'='*80}\n")

    # -------------------------------------------------------------------------
    # 3. Denormalize weight-normed convolutions and build export dict
    # -------------------------------------------------------------------------
    # Weight norm stores:
    #   .parametrizations.weight.original0  = weight_g (magnitude)
    #   .parametrizations.weight.original1  = weight_v (direction)
    # OR for non-parametrized:
    #   .weight_g and .weight_v
    #
    # We denormalize and store as .weight

    print("Denormalizing weight-normed convolutions...")

    export_dict = {}

    # Group parametrized weight pairs
    # Pattern: key ends with .parametrizations.weight.original0 or .original1
    param_pattern = re.compile(r"^(.+)\.parametrizations\.weight\.original([01])$")

    # Collect pairs
    param_bases = {}  # base -> {0: tensor, 1: tensor}
    wn_pattern = re.compile(r"^(.+)\.weight_(g|v)$")
    wn_bases = {}  # base -> {'g': tensor, 'v': tensor}

    handled_keys = set()

    for key in sorted_keys:
        m = param_pattern.match(key)
        if m:
            base = m.group(1)
            idx = int(m.group(2))
            if base not in param_bases:
                param_bases[base] = {}
            param_bases[base][idx] = state_dict[key]
            handled_keys.add(key)
            continue

        m2 = wn_pattern.match(key)
        if m2:
            base = m2.group(1)
            gv = m2.group(2)
            if base not in wn_bases:
                wn_bases[base] = {}
            wn_bases[base][gv] = state_dict[key]
            handled_keys.add(key)
            continue

    # Denormalize parametrized weights
    for base in sorted(param_bases.keys(), key=natural_sort_key):
        pair = param_bases[base]
        assert 0 in pair and 1 in pair, f"Incomplete pair for {base}: have keys {list(pair.keys())}"
        weight_g = pair[0]
        weight_v = pair[1]
        weight = denormalize_weight(weight_g, weight_v)
        export_key = base + ".weight"
        export_dict[export_key] = weight.to(torch.float32)
        print(f"  Denormalized: {export_key:<70s}  {list(weight.shape)}")

    # Denormalize weight_g/weight_v pairs
    for base in sorted(wn_bases.keys(), key=natural_sort_key):
        pair = wn_bases[base]
        assert 'g' in pair and 'v' in pair, f"Incomplete pair for {base}: have keys {list(pair.keys())}"
        weight_g = pair['g']
        weight_v = pair['v']
        weight = denormalize_weight(weight_g, weight_v)
        export_key = base + ".weight"
        export_dict[export_key] = weight.to(torch.float32)
        print(f"  Denormalized (wn): {export_key:<66s}  {list(weight.shape)}")

    # Add all non-weight-norm keys
    for key in sorted_keys:
        if key in handled_keys:
            continue
        tensor = state_dict[key]
        # Skip encoder keys (we only need decoder + quantizer for inference)
        if key.startswith("encoder."):
            print(f"  Skipping encoder: {key}")
            continue
        # Skip non-inference buffers
        if "causal_mask" in key:
            print(f"  Skipping buffer: {key}")
            continue
        if "freqs_cis" in key:
            # Keep freqs_cis as it's needed for transformer pos encoding
            pass
        export_dict[key] = tensor

    # -------------------------------------------------------------------------
    # 4. Filter to only decoder + quantizer decode path
    # -------------------------------------------------------------------------
    # For the decode path (from_indices), we need:
    # - quantizer.semantic_quantizer.quantizers.0.codebook.weight  (embedding lookup)
    # - quantizer.semantic_quantizer.quantizers.0.out_proj.*       (project back)
    # - quantizer.quantizer.quantizers.*.codebook.weight           (embedding lookup)
    # - quantizer.quantizer.quantizers.*.out_proj.*                (project back)
    # - quantizer.post_module.*  (WindowLimitedTransformer)
    # - quantizer.upsample.*     (upsample ConvNeXt blocks)
    # - decoder.*                (the main convolutional decoder)
    #
    # We do NOT need: encoder.*, quantizer.downsample.*, quantizer.pre_module.*,
    #                 quantizer.*.in_proj.* (encoder path only)

    final_dict = {}
    skipped = []
    for key in sorted(export_dict.keys(), key=natural_sort_key):
        # Skip encoder
        if key.startswith("encoder."):
            skipped.append(key)
            continue
        # Skip quantizer encode-only paths
        if key.startswith("quantizer.downsample."):
            skipped.append(key)
            continue
        if key.startswith("quantizer.pre_module."):
            skipped.append(key)
            continue
        # Skip in_proj (encode path only)
        if ".in_proj." in key:
            skipped.append(key)
            continue
        final_dict[key] = export_dict[key]

    if skipped:
        print(f"\n  Skipped {len(skipped)} encode-only keys")

    export_keys = sorted(final_dict.keys(), key=natural_sort_key)

    print(f"\n{'='*80}")
    print(f"Export inventory: {len(export_keys)} tensors")
    print(f"{'='*80}")
    total_export_params = 0
    total_export_bytes = 0
    for key in export_keys:
        tensor = final_dict[key]
        numel = tensor.numel()
        nbytes = numel * DTYPE_ITEMSIZE.get(tensor.dtype, tensor.element_size())
        total_export_params += numel
        total_export_bytes += nbytes
        print(
            f"  {key:<80s}  shape={str(list(tensor.shape)):<24s}  "
            f"dtype={DTYPE_NAMES.get(tensor.dtype, str(tensor.dtype)):<6s}  "
            f"size={nbytes / 1024 / 1024:.2f} MB"
        )
    print(f"{'='*80}")
    print(f"Export parameters: {total_export_params:,}")
    print(f"Export raw size:   {total_export_bytes / 1024 / 1024:.2f} MB")
    print(f"{'='*80}\n")

    # -------------------------------------------------------------------------
    # 5. Write binary file
    # -------------------------------------------------------------------------
    num_tensors = len(export_keys)
    index_entries = []
    current_offset = 0
    for key in export_keys:
        tensor = final_dict[key]
        nbytes = tensor.numel() * DTYPE_ITEMSIZE.get(tensor.dtype, tensor.element_size())
        index_entries.append((key, tensor, current_offset, nbytes))
        current_offset += nbytes

    data_section_size = current_offset

    bin_path = os.path.join(output_dir, "codec.bin")
    print(f"Writing {bin_path} ...")

    with open(bin_path, "wb") as f:
        # --- Header ---
        f.write(b"FISH")
        f.write(struct.pack("<I", 1))  # version
        f.write(struct.pack("<I", num_tensors))

        # --- Index ---
        for name, tensor, offset, nbytes in index_entries:
            name_bytes = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            shape = list(tensor.shape)
            f.write(struct.pack("<I", len(shape)))
            for dim in shape:
                f.write(struct.pack("<I", dim))
            dtype_code = DTYPE_MAP.get(tensor.dtype)
            if dtype_code is None:
                print(
                    f"WARNING: unsupported dtype {tensor.dtype} for {name}, "
                    f"converting to f32"
                )
                dtype_code = 1  # f32
            f.write(struct.pack("<B", dtype_code))
            f.write(struct.pack("<Q", offset))

        data_section_start = f.tell()

        # --- Data section ---
        for name, tensor, offset, nbytes in index_entries:
            t_contig = tensor.contiguous()
            if tensor.dtype == torch.bfloat16:
                raw = t_contig.view(torch.uint16).numpy()
                f.write(raw.tobytes())
            elif tensor.dtype == torch.float16:
                raw = t_contig.view(torch.uint16).numpy()
                f.write(raw.tobytes())
            elif tensor.dtype == torch.float32:
                raw = t_contig.numpy()
                f.write(raw.tobytes())
            else:
                t_contig = t_contig.to(torch.float32).contiguous()
                raw = t_contig.numpy()
                f.write(raw.tobytes())

    file_size = os.path.getsize(bin_path)
    print(f"  Total file size:    {file_size / 1024 / 1024:.2f} MB")
    print(f"  Data section start: byte {data_section_start}")
    print(f"  Data section size:  {data_section_size / 1024 / 1024:.2f} MB")
    print()

    # -------------------------------------------------------------------------
    # 6. Write codec_manifest.json
    # -------------------------------------------------------------------------
    manifest = {}
    for name, tensor, offset, nbytes in index_entries:
        manifest[name] = {
            "shape": list(tensor.shape),
            "dtype": DTYPE_NAMES.get(tensor.dtype, str(tensor.dtype)),
            "offset": offset,
            "size_bytes": nbytes,
        }

    manifest_path = os.path.join(output_dir, "codec_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {manifest_path}")

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print(f"\n{'='*80}")
    print("Export Summary")
    print(f"{'='*80}")
    print(f"  Total tensors:      {num_tensors}")
    print(f"  Total parameters:   {total_export_params:,}")
    print(f"  Data section size:  {data_section_size:,} bytes ({data_section_size / 1024 / 1024:.2f} MB)")
    print(f"  Binary file size:   {file_size:,} bytes ({file_size / 1024 / 1024:.2f} MB)")
    print(f"  Output directory:   {os.path.abspath(output_dir)}")
    print(f"{'='*80}")
    print("Done.")


if __name__ == "__main__":
    main()
