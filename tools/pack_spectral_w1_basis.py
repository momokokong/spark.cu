#!/usr/bin/env python3
"""Pack per-layer empirical H_w1 [768, 768] float32 Hessians into a compact binary
file (`SPW1H001`) for spark.cu V9 Spectral Conformal W1 early-exit (`--w1-spectral-hfile`).

Zero external dependencies (Python 3 stdlib only).

Binary format (`SPW1H001`, little-endian):
  - magic[8]              : b"SPW1H001"
  - uint32 num_layers     : N (28 for NemoChonk-95B-A7B)
  - uint32 k_lat          : 768
  - int32  ckpt_layers[N] : checkpoint layer index for each packed slot (sorted ascending)
  - float32 H[N, 768, 768]: exact symmetric FP32 empirical H_w1 per MoE layer (~66.06 MB total)
"""

from __future__ import annotations

import argparse
import ast
import glob
import os
import re
import struct
import sys


MAGIC = b"SPW1H001"


def read_npy_f32_2d(path: str) -> tuple[tuple[int, int], bytes]:
    with open(path, "rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"{path}: invalid npy magic {magic!r}")
        major, minor = struct.unpack("<BB", f.read(2))
        if major == 1:
            hdr_len = struct.unpack("<H", f.read(2))[0]
        elif major in (2, 3):
            hdr_len = struct.unpack("<I", f.read(4))[0]
        else:
            raise ValueError(f"{path}: unsupported npy version {major}.{minor}")
        hdr = ast.literal_eval(f.read(hdr_len).decode("latin1").strip())
        descr = hdr.get("descr")
        shape = hdr.get("shape")
        fortran = hdr.get("fortran_order", False)
        if descr != "<f4":
            raise ValueError(f"{path}: expected dtype '<f4', got {descr!r}")
        if fortran:
            raise ValueError(f"{path}: Fortran-order array unsupported")
        if not (isinstance(shape, tuple) and len(shape) == 2):
            raise ValueError(f"{path}: expected 2D shape, got {shape!r}")
        n_bytes = shape[0] * shape[1] * 4
        raw = f.read(n_bytes)
        if len(raw) != n_bytes:
            raise ValueError(f"{path}: truncated payload ({len(raw)} vs {n_bytes} bytes)")
        return shape, raw


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack layer_*_H_w1.npy into SPW1H001 binary.")
    ap.add_argument(
        "--hessian-dir",
        default=os.path.expanduser("~/nemochonk-lab/v5_moe_hessians"),
        help="Directory containing layer_*_H_w1.npy files",
    )
    ap.add_argument(
        "--out",
        default=os.path.expanduser("~/nemochonk-lab/models/spectral_w1_hw1_v9.bin"),
        help="Output SPW1H001 binary path",
    )
    args = ap.parse_args()

    pattern = os.path.join(args.hessian_dir, "layer_*_H_w1.npy")
    files = glob.glob(pattern)
    if not files:
        print(f"ERROR: no files matched {pattern}", file=sys.stderr)
        return 1

    entries: list[tuple[int, str]] = []
    for p in files:
        m = re.search(r"layer_(\d+)_H_w1\.npy$", os.path.basename(p))
        if not m:
            continue
        entries.append((int(m.group(1)), p))
    entries.sort(key=lambda x: x[0])

    ckpt_layers: list[int] = []
    payloads: list[bytes] = []
    k_lat = 0

    for layer_idx, p in entries:
        shape, raw = read_npy_f32_2d(p)
        if shape[0] != shape[1]:
            raise ValueError(f"{p}: non-square H_w1 shape {shape}")
        if k_lat == 0:
            k_lat = shape[0]
        elif shape[0] != k_lat:
            raise ValueError(f"{p}: shape {shape} != ({k_lat}, {k_lat})")
        ckpt_layers.append(layer_idx)
        payloads.append(raw)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp_out = args.out + ".tmp"
    with open(tmp_out, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", len(ckpt_layers), k_lat))
        f.write(struct.pack(f"<{len(ckpt_layers)}i", *ckpt_layers))
        for raw in payloads:
            f.write(raw)
    os.replace(tmp_out, args.out)

    total_mb = os.path.getsize(args.out) / (1024.0 * 1024.0)
    print(
        f"[pack_spectral_w1_basis] Wrote {args.out}: {len(ckpt_layers)} layers "
        f"(L{ckpt_layers[0]}..L{ckpt_layers[-1]}), K_lat={k_lat}, {total_mb:.2f} MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
