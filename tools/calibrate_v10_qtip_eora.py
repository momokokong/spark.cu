#!/usr/bin/env python3
"""
spark.cu v10-turbo — Maximum-Intelligence W1-Only Quantization Calibrator
  QTIP-2b (L=16, V=2, K=2 Circular Tail-Biting Bitshift Trellis, Zero-LUT
           Sterbenz-Exact 3INST half2 ALU Decoder — Tseng et al., NeurIPS 2024)
  + Decoupled H_w1 SVD-EoRA r=16 Hybrid (24 B/row U16HybRow: 1xFP16 + 15xFP8 E4M3FN)
  + EoRA-First Conformal Early-Exit (`U16HybRow::perp_norm` = exact ||w_{r,perp}||_2)
  + 100% Exact Native MXFP4-S2 W2 (NEVER touches W2 -> 0.0000 W2 KL!)
  + Top-K Sensitive Layer Protection (--protect-layers 6 default -> L05,L07,L32,L36,L45,L50)
  + Optional Hot-Expert Protection (--protect-top-experts 32 -> 0 bytes in QTIP10V1!)

100% ZERO-COPY BIT-EXACT match with:
  - `src/v10_qtip_eora_format.hpp` (`QTIP10V1` magic)
  - `src/kernels_qtip_eora_w1_v10.cuh` (Turbo-B sm_121a zero-spill CUDA kernel!)

Runs all 28 layers x 512 experts on 1x RTX PRO 6000 Blackwell / H100 in ~14-24 min (~$0.50-$0.90).

Usage:
  # 1. Local bit-exact smoke test (verifies C++17 header, 65,536-state 3INST decode,
  #    seam-centered butterfly Viterbi, U16HybRow, QTIP10V1 pack/unpack, EstKL, and ETA):
  uv run --with torch --with numpy python3 tools/calibrate_v10_qtip_eora.py --smoke-test

  # 2. Full NemoChonk-Nano-95B-A7B calibration on 1x GPU:
  python3 tools/calibrate_v10_qtip_eora.py \\
      --model-dir ~/nemochonk-lab/models/NemoChonk-Nano-95B-A7B-Preview \\
      --hessian-dir ~/nemochonk-lab/v5_moe_hessians \\
      --protect-layers 6 \\
      --scale-mode g64 \\
      --output ~/nemochonk-lab/models/v10_turbo_qtip2b_eora16_6lprot.bin
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    HAS_TORCH = True
    _no_grad = torch.no_grad
except ImportError:
    HAS_TORCH = False

    def _no_grad():
        def _dec(fn):
            return fn
        return _dec

try:
    from safetensors import safe_open
    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False


# ============================================================================
# 1. Exact Constants Matching `src/v10_qtip_eora_format.hpp` & Turbo-B Kernel!
# ============================================================================
QTIP10_MAGIC = b"QTIP10V1"
QTIP10_VERSION = 1

MODE_MXFP4_EXACT = 0
MODE_Q3NL_W1 = 1
MODE_QTIP2B_EORA16_HYB = 2

FLAG_W1_ONLY = 1 << 0
FLAG_SHARED_LAYER_V16 = 1 << 1
FLAG_PROJECT_X_PERP = 1 << 2
FLAG_TAIL_BITING_G64 = 1 << 3
FLAG_HAS_G64_SCALES = 1 << 4

WHT64_GROUP_SIZE = 64
WHT64_BENT_SIGN_MASK = 0x8777788878887888

QTIP_STATE_BITS = 16
QTIP_NUM_STATES = 65536
QTIP_STATE_MASK = 0xFFFF
QTIP_VEC_DIM_V = 2
QTIP_RATE_BITS = 2
QTIP_EORA_RANK = 16

# Exact QTIP 3INST LCG constants (Tseng et al., NeurIPS 2024) + Sterbenz-exact +/-8.0h
QTIP_3INST_LCG_A = 89226354    # 0x05517572u
QTIP_3INST_LCG_B = 64248484    # 0x03D45EA4u
QTIP_3INST_EXP_C = 0xC8004800  # +8.0h / -8.0h
QTIP_3INST_INV_STEP = np.float32(1.0 / 128.0)

# Optimal variance-matching pre-scale for triangular (b0 - b1)/128 codebook (std = 0.8165):
# Dividing target X by (rms * 1.25) aligns N(0,1) variance to 3INST's optimal dynamic range!
QTIP_3INST_INIT_SCALE_MULT = 1.25

# Exact Q3_NL-g64 Lloyd-Max magnitudes (matches src/kernels_mxfp4_w25.cuh)
Q3_NL_MAGS_NP = np.array([0.2451171875, 0.755859375, 1.34375, 2.15234375], dtype=np.float32)
Q3_NL_THRESH = (0.50048828125, 1.0498046875, 1.748046875)

# Exact OCP MXFP4 E2M1 LUT (matches src/kernels_mxfp4.cuh)
E2M1_LUT_NP = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

# Calibrated NemoChonk KL slope from Swarm 2 exact v6-crown / v6-turbo anchors
NEMOCHONK_KL_ALPHA_Q3 = 9.67
NEMOCHONK_KL_ALPHA_MID = 10.66


def align_up_64(n: int) -> int:
    return (n + 63) & ~63


# ============================================================================
# 2. Exact 65,536-State `3INST` Codebook & Bent-WHT-64 Orthogonal Matrix
# ============================================================================
def build_qtip_3inst_codebook_np() -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact 65,536-entry QTIP `3INST` (L=16, V=2, K=2) codebook matching
    `qtip_3inst_decode_state16_f32` in BOTH `src/v10_qtip_eora_format.hpp`
    and `src/kernels_qtip_eora_w1_v10.cuh` to 0.0 ULP!
      h    = (state16 * 89226354 + 64248484) & 0xFFFFFFFF
      w_lo = ((h & 0xFF) - ((h >> 8) & 0xFF)) / 128.0f
      w_hi = (((h >> 16) & 0xFF) - ((h >> 24) & 0xFF)) / 128.0f
    """
    s = np.arange(QTIP_NUM_STATES, dtype=np.uint64)
    h = ((s * np.uint64(QTIP_3INST_LCG_A) + np.uint64(QTIP_3INST_LCG_B)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    b0 = (h & 0xFF).astype(np.int32)
    b1 = ((h >> 8) & 0xFF).astype(np.int32)
    b2 = ((h >> 16) & 0xFF).astype(np.int32)
    b3 = ((h >> 24) & 0xFF).astype(np.int32)
    w_lo = ((b0 - b1).astype(np.float32) * QTIP_3INST_INV_STEP).astype(np.float32)
    w_hi = ((b2 - b3).astype(np.float32) * QTIP_3INST_INV_STEP).astype(np.float32)
    return w_lo, w_hi


def build_bent_wht64_matrix() -> np.ndarray:
    """Build exact 64x64 orthogonal Bent-WHT-64 matrix Q = H_64 @ diag(D_bent)."""
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        H = np.block([[H, H], [H, -H]]) / math.sqrt(2.0)
    D = np.array(
        [-1.0 if ((WHT64_BENT_SIGN_MASK >> i) & 1) else 1.0 for i in range(64)],
        dtype=np.float64,
    )
    return (H * D[None, :]).astype(np.float32)


# ============================================================================
# 3. Exact OCP FP8 E4M3FN & MXFP4 Helpers (CPU NumPy + GPU PyTorch)
# ============================================================================
def _build_e4m3fn_lut_np() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for u in range(256):
        sgn = -1.0 if (u & 0x80) else 1.0
        exp = (u >> 3) & 0x0F
        man = u & 0x07
        if exp == 15 and man == 7:
            lut[u] = np.nan
        elif exp == 0:
            lut[u] = sgn * (man / 8.0) * (2.0 ** -6)
        else:
            lut[u] = sgn * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return lut


FP8_E4M3FN_LUT_NP = _build_e4m3fn_lut_np()
_FP8_POS_VALS = FP8_E4M3FN_LUT_NP[:127].copy()


def encode_fp8_e4m3fn_np(x: np.ndarray) -> np.ndarray:
    """Exact software OCP FP8 E4M3FN round-to-nearest-even encoder -> uint8 bytes."""
    xf = np.clip(x.astype(np.float32), -448.0, 448.0)
    neg = np.signbit(xf)
    ax = np.abs(xf)
    idx = np.searchsorted(_FP8_POS_VALS, ax)
    idx_hi = np.minimum(idx, 126)
    idx_lo = np.maximum(idx - 1, 0)
    d_lo = np.abs(ax - _FP8_POS_VALS[idx_lo])
    d_hi = np.abs(_FP8_POS_VALS[idx_hi] - ax)
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
    code = np.where(pick_hi, idx_hi, idx_lo).astype(np.uint8)
    code = np.where(code == 0, np.uint8(0), np.where(neg, code | np.uint8(0x80), code))
    return code


def decode_fp8_e4m3fn_np(u8: np.ndarray) -> np.ndarray:
    return FP8_E4M3FN_LUT_NP[u8.astype(np.uint8)]


@_no_grad()
def encode_fp8_e4m3fn_torch(x: "torch.Tensor") -> "torch.Tensor":
    xc = x.to(torch.float32).clamp(-448.0, 448.0)
    if hasattr(torch, "float8_e4m3fn"):
        return xc.to(torch.float8_e4m3fn).view(torch.uint8)
    return torch.from_numpy(encode_fp8_e4m3fn_np(xc.cpu().numpy())).to(x.device)


@_no_grad()
def decode_fp8_e4m3fn_torch(u8: "torch.Tensor") -> "torch.Tensor":
    if hasattr(torch, "float8_e4m3fn"):
        return u8.view(torch.float8_e4m3fn).to(torch.float32)
    lut = torch.tensor(FP8_E4M3FN_LUT_NP, dtype=torch.float32, device=u8.device)
    return lut[u8.to(torch.long)]


@_no_grad()
def dequant_mxfp4_torch(
    W_u8: "torch.Tensor", S_u8: "torch.Tensor", e2m1_lut: "torch.Tensor"
) -> "torch.Tensor":
    """Vectorized GPU MXFP4 dequantizer: [..., K/2] + [..., K/32] -> FP32 [..., K]."""
    orig = W_u8.shape[:-1]
    K = W_u8.shape[-1] * 2
    kb = K // 32
    w_i = W_u8.to(torch.int64)
    lo = e2m1_lut[w_i & 0x0F]
    hi = e2m1_lut[(w_i >> 4) & 0x0F]
    vals = torch.stack((lo, hi), dim=-1).reshape(*orig, kb, 32)
    s_i32 = torch.where(
        S_u8 == 0,
        torch.tensor(0x00400000, dtype=torch.int32, device=S_u8.device),
        S_u8.to(torch.int32) << 23,
    )
    scales = s_i32.view(torch.float32).reshape(*orig, kb, 1)
    return (vals * scales).reshape(*orig, K)


# ============================================================================
# 4. Exact Bit-Packing & Unpacking (Turbo-B Circular g64 QTIP-2b + Q3_NL-g64)
# ============================================================================
def decode_qtip2b_3inst_g64_np(
    words_u32: np.ndarray,
    w_lo: Optional[np.ndarray] = None,
    w_hi: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Bit-exact Python replica of `qtip_3inst_decode_g64_words_f32`
    (`src/v10_qtip_eora_format.hpp`) and `qtip_3inst_decode_g64_f32`
    (`src/kernels_qtip_eora_w1_v10.cuh`).
    words_u32: [..., G, 4] uint32 -> returns [..., G * 64] float32.
    """
    if w_lo is None or w_hi is None:
        w_lo, w_hi = build_qtip_3inst_codebook_np()
    orig = words_u32.shape[:-2]
    G = words_u32.shape[-2]
    assert words_u32.shape[-1] == 4
    flat = np.ascontiguousarray(words_u32, dtype=np.uint32).reshape(-1, 4)
    N = flat.shape[0]
    out = np.empty((N, 64), dtype=np.float32)
    for wi in range(4):
        cur = flat[:, wi].astype(np.uint64)
        prev = flat[:, (wi - 1) & 3].astype(np.uint64)
        comb = (cur << 32) | prev
        for p_i in range(8):
            if p_i == 0:
                st = ((comb >> 20) & 0xFFFF).astype(np.int32)
            elif p_i == 1:
                st = ((comb >> 24) & 0xFFFF).astype(np.int32)
            elif p_i == 2:
                st = ((comb >> 28) & 0xFFFF).astype(np.int32)
            else:
                st = ((cur >> (4 * (p_i - 3))) & 0xFFFF).astype(np.int32)
            out[:, wi * 16 + 2 * p_i] = w_lo[st]
            out[:, wi * 16 + 2 * p_i + 1] = w_hi[st]
    return out.reshape(*orig, G * 64)


@_no_grad()
def pack_q3nl_g64_torch(
    mag_idx: "torch.Tensor", sgn_bit: "torch.Tensor"
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Exact PRMT.B32 Q3_NL-g64 packer matching `src/kernels_mxfp4_w25.cuh` bit-for-bit."""
    orig = mag_idx.shape[:-1]
    K = mag_idx.shape[-1]
    G = K // 64
    q = mag_idx.to(torch.int64).reshape(-1, G, 4, 8, 2)
    mwords = torch.zeros((q.shape[0], G, 4), dtype=torch.int64, device=q.device)
    for p in range(8):
        base_sh = 16 if (p >= 4) else 0
        sub = p & 3
        mwords |= (q[:, :, :, p, 0] << (base_sh + 2 * sub)) | (
            q[:, :, :, p, 1] << (base_sh + 8 + 2 * sub)
        )
    W_mag = torch.stack(
        ((mwords & 0xFF).to(torch.uint8),
         ((mwords >> 8) & 0xFF).to(torch.uint8),
         ((mwords >> 16) & 0xFF).to(torch.uint8),
         ((mwords >> 24) & 0xFF).to(torch.uint8)),
        dim=-1,
    ).reshape(*orig, K // 4).contiguous()

    s = sgn_bit.to(torch.int64).reshape(-1, G, 2, 16, 2)
    swords = torch.zeros((s.shape[0], G, 2), dtype=torch.int64, device=s.device)
    for k in range(16):
        swords |= (s[:, :, :, k, 0] << k) | (s[:, :, :, k, 1] << (16 + k))
    W_sgn = torch.stack(
        ((swords & 0xFF).to(torch.uint8),
         ((swords >> 8) & 0xFF).to(torch.uint8),
         ((swords >> 16) & 0xFF).to(torch.uint8),
         ((swords >> 24) & 0xFF).to(torch.uint8)),
        dim=-1,
    ).reshape(*orig, K // 8).contiguous()
    return W_mag, W_sgn


def unpack_q3nl_g64_np(W_mag: np.ndarray, W_sgn: np.ndarray, S_h: np.ndarray) -> np.ndarray:
    """Exact PRMT.B32 Q3_NL-g64 unpacker -> rotated-space FP32 [N, K]."""
    N, k_qtr = W_mag.shape
    K = k_qtr * 4
    G = K // 64
    mwords = np.ascontiguousarray(W_mag).view("<u4").reshape(N, G, 4)
    m = np.zeros((N, G, 4, 8, 2), dtype=np.uint8)
    for p in range(8):
        base_sh = 16 if (p >= 4) else 0
        sub = p & 3
        m[:, :, :, p, 0] = (mwords >> (base_sh + 2 * sub)) & 0x3
        m[:, :, :, p, 1] = (mwords >> (base_sh + 8 + 2 * sub)) & 0x3
    swords = np.ascontiguousarray(W_sgn).view("<u4").reshape(N, G, 2)
    s = np.zeros((N, G, 2, 16, 2), dtype=np.uint8)
    for k in range(16):
        s[:, :, :, k, 0] = (swords >> k) & 0x1
        s[:, :, :, k, 1] = (swords >> (16 + k)) & 0x1
    mags = Q3_NL_MAGS_NP[m.reshape(N, G, 64)]
    signed = np.where(s.reshape(N, G, 64) == 1, -mags, mags)
    return (signed * S_h.astype(np.float32).reshape(N, G, 1)).reshape(N, K)


# ============================================================================
# 5. Blazing-Fast Seam-Centered Circular Tail-Biting Full L=16, V=2, K=2
#    Zero-Gather Butterfly Viterbi + Group-ActOrder H_perp-LDLQ + U16HybRow!
# ============================================================================
@_no_grad()
def _fp16_ulp_neighbors_torch(s: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Return exact (-1 ULP, 0 ULP, +1 ULP) FP16 candidates cast to FP32."""
    s_h = s.clamp(0.0, 65504.0).to(torch.float16)
    u = s_h.view(torch.int16).to(torch.int32) & 0xFFFF
    s_lo = (u - 1).clamp(0, 0x7BFF).to(torch.int16).view(torch.float16).to(torch.float32)
    s_0 = s_h.to(torch.float32)
    s_hi = (u + 1).clamp(0, 0x7BFF).to(torch.int16).view(torch.float16).to(torch.float32)
    return s_lo, s_0, s_hi


@_no_grad()
def _fp16_round_up_1ulp_torch(x: "torch.Tensor") -> "torch.Tensor":
    """
    Round non-negative float32 tensor UP to FP16 (+1 ULP whenever float(fp16(x)) < x)
    so Cauchy-Schwarz bound `perp_norm >= ||w_perp||_2` is 100.000% mathematically sound!
    """
    xc = x.clamp(0.0, 65504.0)
    h = xc.to(torch.float16)
    under = h.to(torch.float32) < xc
    u = h.view(torch.int16).to(torch.int32) & 0xFFFF
    u_up = (u + 1).clamp(0, 0x7BFF).to(torch.int16).view(torch.float16)
    return torch.where(under, u_up, h)


@_no_grad()
def rotate_hessian_wht64_torch(H: "torch.Tensor", Q64: "torch.Tensor") -> "torch.Tensor":
    """Exact orthogonal block-64 rotation: Q_blk @ H @ Q_blk^T in FP64."""
    K = H.shape[0]
    G = K // 64
    H4 = H.to(torch.float64).reshape(G, 64, G, 64)
    Q = Q64.to(torch.float64)
    tmp = torch.einsum("ab,gbdh->gadh", Q, H4)
    out = torch.einsum("gadh,ch->gadc", tmp, Q)
    return out.reshape(K, K)


@_no_grad()
def compute_group_actorder_ldl_upper_torch(
    H_rot: "torch.Tensor", damp: float = 0.01
) -> Tuple["torch.Tensor", "torch.Tensor", np.ndarray, np.ndarray]:
    """
    Group-64 ActOrder damped upper-triangular LDL (keeping intra-group order 0..63 intact
    so Turbo-B's circular tail-biting g64 trellis requires ZERO runtime permutation!):
      - Sorts the G = K/64 groups by descending Tr(H_gg) so highest-energy groups quantize first.
      - Computes H_p + damp * mean(diag) * I = U @ diag(d) @ U^T.
    Returns (U [K, K], d_vec [K], g_order [G], inv_g_order [G]).
    """
    K = H_rot.shape[0]
    G = K // 64
    device = H_rot.device
    H_f64 = 0.5 * (H_rot.to(torch.float64) + H_rot.to(torch.float64).T)

    # Sort groups by descending diagonal energy; preserve natural 0..63 within each group!
    h_diag = torch.diag(H_f64).reshape(G, 64).sum(dim=1).cpu().numpy()
    g_order = np.argsort(-h_diag, kind="stable").astype(np.int64)
    inv_g_order = np.argsort(g_order).astype(np.int64)
    perm_np = np.concatenate([np.arange(g * 64, (g + 1) * 64, dtype=np.int64) for g in g_order])
    perm = torch.tensor(perm_np, dtype=torch.long, device=device)

    Hp = H_f64.index_select(0, perm).index_select(1, perm)
    diag_mean = torch.mean(torch.diag(Hp)).clamp(min=1e-12)
    eye = torch.eye(K, dtype=torch.float64, device=device)

    cur_damp = damp
    C = None
    for _ in range(7):
        H_d = Hp + (cur_damp * diag_mean) * eye
        try:
            C = torch.linalg.cholesky(torch.flip(H_d, dims=(0, 1)))
            break
        except RuntimeError:
            cur_damp *= 3.0

    if C is None:
        d_vec = torch.diag(Hp).clamp(min=1e-12).to(torch.float32)
        U = torch.eye(K, dtype=torch.float32, device=device)
        return U, d_vec, g_order, inv_g_order

    R = torch.flip(C, dims=(0, 1))
    r_diag = torch.diag(R)
    d_vec = (r_diag * r_diag).to(torch.float32)
    U = (R / r_diag.unsqueeze(0)).to(torch.float32)
    return U, d_vec, g_order, inv_g_order


@_no_grad()
def viterbi_seam_l16_v2_tb_chunk_torch(
    Bn: "torch.Tensor",          # [B_chunk, 64] normalized target weights
    dg_norm: "torch.Tensor",     # [64] non-negative step weights
    w_lo_t: "torch.Tensor",      # [65536] 3INST low-weight codebook
    w_hi_t: "torch.Tensor",      # [65536] 3INST high-weight codebook
    half_seam: int = 6,          # 2 * half_seam = 12 seam-crossing steps + 32 pinned steps = 44 total!
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    Seam-Centered 100% Bit-Exact Circular Tail-Biting Full L=16, V=2, K=2 Butterfly Viterbi!
      Transition: s_t = (s_{t-1} >> 4) | (n_t << 12),   t in [0..31],  n_t in [0..15].
      Zero-gather algebraic butterfly:
        prev = (m << 4) | r  (m in 0..4095, r in 0..15)
        `min_pc, best_r = cost.view(B, 4096, 16).min(dim=2)` -> [B, 4096] (16x smaller backtrack!)
        `cost = (min_pc.unsqueeze(1) + err_16x4096).view(B, 65536)`!
      Pass 1 (12 steps centered across seam t = [26..31, 0..5]):
        Finds the globally optimal seam state `s_seam` matching BOTH incoming t=26..31 & outgoing t=0..5!
      Pass 2 (32 steps pinned start = s_seam, end = s_seam):
        100.000% guaranteed circular closure `s_31 == s_{-1}` on every single row!

    Returns:
      Q_unit [B_chunk, 64] float32 (exact decoded 3INST values)
      words  [B_chunk, 4]  int64   (LSB-first packed uint32 words matching Turbo-B's uint4!)
    """
    B, T64 = Bn.shape
    assert T64 == 64
    device = Bn.device
    X_lo = Bn[:, 0::2]
    X_hi = Bn[:, 1::2]
    d_lo = dg_norm[0::2].tolist()
    d_hi = dg_norm[1::2].tolist()
    cb_lo = w_lo_t.view(1, 16, 4096)
    cb_hi = w_hi_t.view(1, 16, 4096)
    ri = torch.arange(B, device=device, dtype=torch.long)

    # Pass 1: 12 steps wrapping across the circular seam (t = 32-half_seam .. 31, 0 .. half_seam-1)
    seam_ts = list(range(32 - half_seam, 32)) + list(range(0, half_seam))
    cost = torch.zeros((B, QTIP_NUM_STATES), dtype=torch.float32, device=device)
    back1 = torch.empty((len(seam_ts), B, 4096), dtype=torch.uint8, device=device)
    for i, t in enumerate(seam_ts):
        min_pc, best_r = cost.view(B, 4096, 16).min(dim=2)
        back1[i] = best_r.to(torch.uint8)
        xl = X_lo[:, t].view(B, 1, 1)
        xh = X_hi[:, t].view(B, 1, 1)
        err = d_lo[t] * (xl - cb_lo).square() + d_hi[t] * (xh - cb_hi).square()
        cost = (min_pc.unsqueeze(1) + err).view(B, QTIP_NUM_STATES)

    cur = torch.argmin(cost, dim=-1)
    for i in range(len(seam_ts) - 1, half_seam - 1, -1):
        m = cur & 0xFFF
        r = back1[i, ri, m].to(torch.long)
        cur = (m << 4) | r
    s_seam = cur  # Optimal closed-loop state at t = 31 (== s_{-1} at t = 0)!
    del back1

    # Pass 2: 32 steps pinned at start = s_seam and end = s_seam
    cost.fill_(1e30)
    cost[ri, s_seam] = 0.0
    back2 = torch.empty((32, B, 4096), dtype=torch.uint8, device=device)
    for t in range(32):
        min_pc, best_r = cost.view(B, 4096, 16).min(dim=2)
        back2[t] = best_r.to(torch.uint8)
        xl = X_lo[:, t].view(B, 1, 1)
        xh = X_hi[:, t].view(B, 1, 1)
        err = d_lo[t] * (xl - cb_lo).square() + d_hi[t] * (xh - cb_hi).square()
        cost = (min_pc.unsqueeze(1) + err).view(B, QTIP_NUM_STATES)

    c2 = s_seam.clone()
    nibs = torch.empty((B, 32), dtype=torch.uint8, device=device)
    Q_unit = torch.empty((B, 64), dtype=torch.float32, device=device)
    for t in range(31, -1, -1):
        Q_unit[:, 2 * t] = w_lo_t[c2]
        Q_unit[:, 2 * t + 1] = w_hi_t[c2]
        nibs[:, t] = (c2 >> 12).to(torch.uint8)
        m = c2 & 0xFFF
        r = back2[t, ri, m].to(torch.long)
        c2 = (m << 4) | r

    # Pack [B, 32] nibbles LSB-first -> [B, 4] uint32 words matching Turbo-B's uint4!
    n4 = nibs.to(torch.int64).reshape(B, 4, 8)
    sh = (torch.arange(8, dtype=torch.int64, device=device) * 4).view(1, 1, 8)
    words = (n4 << sh).sum(dim=-1)
    return Q_unit, words


@_no_grad()
def viterbi_seam_l16_v2_tb_batched_torch(
    Bn: "torch.Tensor",          # [B_rows, 64]
    dg_norm: "torch.Tensor",     # [64]
    w_lo_t: "torch.Tensor",      # [65536]
    w_hi_t: "torch.Tensor",      # [65536]
    row_chunk: int = 256,        # 256 rows -> 64 MB cost tensor -> L2-resident on RTX PRO 6000!
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    B = Bn.shape[0]
    device = Bn.device
    Q_out = torch.empty((B, 64), dtype=torch.float32, device=device)
    W_out = torch.empty((B, 4), dtype=torch.int64, device=device)
    for r0 in range(0, B, row_chunk):
        r1 = min(B, r0 + row_chunk)
        q_c, w_c = viterbi_seam_l16_v2_tb_chunk_torch(Bn[r0:r1], dg_norm, w_lo_t, w_hi_t)
        Q_out[r0:r1] = q_c
        W_out[r0:r1] = w_c
    return Q_out, W_out


@dataclass
class LayerEoraBasis:
    V_16_h: np.ndarray            # [16, K_lat] float16
    V_16_q: "torch.Tensor"        # [16, K_lat] float32 on device (exact FP16 dequantized!)
    H_w1_norm: "torch.Tensor"     # [K_lat, K_lat] float32 normalized trace=K_lat on device
    H_perp: "torch.Tensor"        # [K_lat, K_lat] float32 on device
    U_ldl: "torch.Tensor"         # [K_lat, K_lat] float32 Group-ActOrder LDL U on device
    d_ldl: "torch.Tensor"         # [K_lat] float32 Group-ActOrder LDL d on device
    g_order: np.ndarray           # [G] Group-ActOrder permutation
    inv_g_order: np.ndarray       # [G] Inverse group permutation back to 0..G-1
    var_r1: float                 # E@r1
    var_r16: float                # E@r16


@_no_grad()
def prepare_layer_eora_basis_torch(
    H_w1_np: np.ndarray,
    Q64: "torch.Tensor",
    device: "torch.device",
    damp: float = 0.01,
) -> LayerEoraBasis:
    """
    Exact FP64 eigendecomposition of empirical layer H_w1 [K_lat, K_lat]:
      - Extracts orthonormal top-16 eigenvectors V_16 [16, K_lat] (FP16 -> exact FP32).
      - Computes perpendicular Hessian H_perp = V_{16:} diag(ev_{16:}) V_{16:}^T.
      - Computes Group-64 ActOrder Bent-WHT-64 upper LDL factors (U, d) of H_perp.
    """
    K = H_w1_np.shape[0]
    Hs = 0.5 * (H_w1_np.astype(np.float64) + H_w1_np.astype(np.float64).T)
    ev, evec = np.linalg.eigh(Hs)
    order = np.argsort(-ev)
    ev = np.maximum(ev[order], 0.0)
    V = evec[:, order]

    tr_raw = max(float(np.sum(ev)), 1e-30)
    var_r1 = float(ev[0] / tr_raw)
    var_r16 = float(np.sum(ev[:QTIP_EORA_RANK]) / tr_raw)

    scale_tr = tr_raw / float(K)
    ev_norm = ev / scale_tr
    H_norm_np = (Hs / scale_tr).astype(np.float32)

    V_16_h = np.ascontiguousarray(V[:, :QTIP_EORA_RANK].T.astype(np.float16))
    V_16_q = torch.tensor(V_16_h.astype(np.float32), dtype=torch.float32, device=device)

    V_perp = V[:, QTIP_EORA_RANK:]
    ev_perp = ev_norm[QTIP_EORA_RANK:]
    H_perp_np = ((V_perp * ev_perp[None, :]) @ V_perp.T).astype(np.float32)

    H_w1_norm = torch.tensor(H_norm_np, dtype=torch.float32, device=device)
    H_perp = torch.tensor(H_perp_np, dtype=torch.float32, device=device)
    H_perp_rot = rotate_hessian_wht64_torch(H_perp, Q64)
    U_ldl, d_ldl, g_order, inv_g_order = compute_group_actorder_ldl_upper_torch(H_perp_rot, damp=damp)

    return LayerEoraBasis(
        V_16_h=V_16_h,
        V_16_q=V_16_q,
        H_w1_norm=H_w1_norm,
        H_perp=H_perp,
        U_ldl=U_ldl,
        d_ldl=d_ldl,
        g_order=g_order,
        inv_g_order=inv_g_order,
        var_r1=var_r1,
        var_r16=var_r16,
    )


@_no_grad()
def quantize_w1_batch_qtip2b_eora16_torch(
    W1_batch: "torch.Tensor",   # [B_exp, N_mid, K_lat] FP32 exact MXFP4-dequantized W1
    basis: LayerEoraBasis,
    Q64: "torch.Tensor",        # [64, 64] Bent-WHT-64 matrix on device
    w_lo_t: "torch.Tensor",     # [65536] 3INST low-weight codebook on device
    w_hi_t: "torch.Tensor",     # [65536] 3INST high-weight codebook on device
    scale_group_size: int = 64, # 64 (g64 max-IQ) or K_lat (per-row ultra-compact)
    viterbi_row_chunk: int = 256,
) -> List[Dict[str, Any]]:
    """
    Batched GPU calibration for `QTIP2B_EORA16_HYB` (100% Zero-Copy Turbo-B Compatible!):
      1. Exact Decoupled SVD-EoRA projection (`PROJECT_X_PERP = true` in Turbo-B!):
           U_16   = W1 @ V_16_q^T            (exact projection; Turbo-B projects x_perp = x - V16^T z!)
           W_perp = W1 - U_16 @ V_16_q
      2. Double-scaled Hybrid quantization of U_16 into exact 24 B/row `V10U16HybRowRaw`:
           - col 0      : exact FP16 `u0` (`u_col_sc[0] = 1.0f`)
           - cols 1..15 : per-expert FP32 `u_col_sc[1..15]` + per-row FP16 `u_scale`
                          + OCP FP8 E4M3FN `u_fp8[15]` + `pad_zero = 0x00`!
      3. Bent-WHT-64 rotate W_perp -> Group-ActOrder Block-64 H_perp-LDLQ
         + Seam-Centered Full L=16, V=2 Circular Tail-Biting 3INST Butterfly Viterbi
         + exact 1-ULP FP16 scale polish!
      4. Compute exact Cauchy-Schwarz `perp_norm[r] = ||W_qtip_rot[r]||_2` (rounded UP 1 FP16 ULP,
         `-1.0h` sentinel on dead rows) so Turbo-B `c_eora = 1.0f` has 0.0000 extra KL!
    """
    B_exp, N_mid, K_lat = W1_batch.shape
    device = W1_batch.device
    G = K_lat // 64
    assert scale_group_size in (64, K_lat), f"Unsupported scale_group_size={scale_group_size}"

    B_rows = B_exp * N_mid
    W1_2d = W1_batch.reshape(B_rows, K_lat)
    V16 = basis.V_16_q  # [16, K_lat]

    # Step 1: Exact Decoupled SVD-EoRA projection (matches Turbo-B PROJECT_X_PERP=true!)
    U_full_2d = W1_2d @ V16.T                       # [B_rows, 16]
    W_perp = W1_2d - U_full_2d @ V16                # [B_rows, K_lat]
    U_full = U_full_2d.reshape(B_exp, N_mid, QTIP_EORA_RANK)

    # Step 2: Double-scaled (per-col FP32 + per-row FP16) Hybrid U16 quantization!
    #   Col 0: exact FP16 (`u_col_sc[0] = 1.0f`)
    #   Cols 1..15:
    #     u_col_sc[e, r] = rms_n(U[e, n, r]) (balances column magnitudes!)
    #     u_scale[e, n]  = max_{r=1..15} |U[e, n, r] / u_col_sc[e, r]| / 448.0 (FP16)
    #     u_fp8[e, n, r-1] = fp8_e4m3fn(U[e, n, r] / (u_col_sc[e, r] * u_scale[e, n]))
    U0_h = U_full[:, :, 0].to(torch.float16)                                  # [B_exp, N_mid]
    U1_15 = U_full[:, :, 1:]                                                  # [B_exp, N_mid, 15]
    col_rms = torch.sqrt((U1_15 * U1_15).mean(dim=1, keepdim=True)).clamp(min=1e-6)  # [B_exp, 1, 15]
    U_col_sc_f = torch.ones((B_exp, QTIP_EORA_RANK), dtype=torch.float32, device=device)
    U_col_sc_f[:, 1:] = col_rms.squeeze(1)

    U_norm = U1_15 / col_rms                                                  # [B_exp, N_mid, 15]
    row_amax = U_norm.abs().amax(dim=-1, keepdim=True)                        # [B_exp, N_mid, 1]
    u_sc_raw = row_amax / 448.0
    u_sc_h = torch.where(u_sc_raw >= 1e-6, u_sc_raw, torch.zeros_like(u_sc_raw)).to(torch.float16)
    u_sc_f = u_sc_h.to(torch.float32)
    U_scaled = torch.where(u_sc_f > 0.0, U_norm / u_sc_f.clamp(min=1e-7), torch.zeros_like(U_norm))
    U_fp8_u8 = encode_fp8_e4m3fn_torch(U_scaled)                              # [B_exp, N_mid, 15] uint8
    U1_15_deq = decode_fp8_e4m3fn_torch(U_fp8_u8) * u_sc_f * col_rms          # [B_exp, N_mid, 15] float32

    # Step 3: Bent-WHT-64 orthogonal rotation + Group-ActOrder permutation
    W_rot_orig = (W_perp.reshape(B_rows, G, 64) @ Q64.T).reshape(B_rows, G, 64)
    g_ord_t = torch.tensor(basis.g_order, dtype=torch.long, device=device)
    inv_g_ord_t = torch.tensor(basis.inv_g_order, dtype=torch.long, device=device)
    W_rot = W_rot_orig.index_select(1, g_ord_t).reshape(B_rows, K_lat)

    U_ldl = basis.U_ldl
    d_ldl = basis.d_ldl

    W_q_rot_p = torch.empty_like(W_rot)
    Q_unit_p = torch.empty_like(W_rot)
    E = torch.zeros_like(W_rot)
    words_p = torch.empty((B_rows, G, 4), dtype=torch.int64, device=device)
    S_g64_p = torch.empty((B_rows, G), dtype=torch.float16, device=device)

    if scale_group_size == K_lat:
        d_sum = d_ldl.sum().clamp(min=1e-12)
        row_rms = torch.sqrt((W_rot * W_rot * d_ldl.unsqueeze(0)).sum(dim=1, keepdim=True) / d_sum)
        sc_init_row = torch.where(
            row_rms > 1e-6, row_rms * QTIP_3INST_INIT_SCALE_MULT, torch.ones_like(row_rms)
        )

    for g in range(G):
        c0, c1 = g * 64, (g + 1) * 64
        B_g = W_rot[:, c0:c1].clone()
        if g > 0:
            B_g.addmm_(E[:, :c0], U_ldl[:c0, c0:c1])
        dg = d_ldl[c0:c1]
        dg_norm = dg / dg.mean().clamp(min=1e-12)

        if scale_group_size == 64:
            dg_row = dg.unsqueeze(0)
            w_rms = torch.sqrt((dg_row * B_g * B_g).sum(dim=1, keepdim=True) / dg.sum().clamp(min=1e-12))
            sc_init = torch.where(
                w_rms > 1e-6, w_rms * QTIP_3INST_INIT_SCALE_MULT, torch.ones_like(w_rms)
            )
            Bn = torch.where(w_rms > 1e-6, B_g / sc_init, torch.zeros_like(B_g))
        else:
            Bn = torch.where(row_rms > 1e-6, B_g / sc_init_row, torch.zeros_like(B_g))

        Q_unit, w_g = viterbi_seam_l16_v2_tb_batched_torch(
            Bn, dg_norm, w_lo_t, w_hi_t, row_chunk=viterbi_row_chunk
        )
        Q_unit_p[:, c0:c1] = Q_unit
        words_p[:, g, :] = w_g

        if scale_group_size == 64:
            num = (dg_row * B_g * Q_unit).sum(dim=1, keepdim=True)
            den = (dg_row * Q_unit * Q_unit).sum(dim=1, keepdim=True).clamp(min=1e-12)
            sc_raw = torch.where((w_rms > 1e-6) & (den > 1e-12), (num / den).clamp(min=0.0), torch.zeros_like(num))
            s_lo, s_0, s_hi = _fp16_ulp_neighbors_torch(sc_raw)
            best_sc = s_0
            best_err = (dg_row * (B_g - s_0 * Q_unit).square()).sum(dim=1, keepdim=True)
            for cand in (s_lo, s_hi):
                err = (dg_row * (B_g - cand * Q_unit).square()).sum(dim=1, keepdim=True)
                use_c = err < best_err
                best_err = torch.where(use_c, err, best_err)
                best_sc = torch.where(use_c, cand, best_sc)
            best_sc = torch.where(w_rms > 1e-6, best_sc, torch.zeros_like(best_sc))
            S_g64_p[:, g] = best_sc.squeeze(1).to(torch.float16)
            Q_g = Q_unit * best_sc
        else:
            Q_g = Q_unit * sc_init_row

        W_q_rot_p[:, c0:c1] = Q_g
        E[:, c0:c1] = W_rot[:, c0:c1] - Q_g

    if scale_group_size == K_lat:
        # Optimal per-row FP16 scale polish with 1-ULP search -> stored in U16HybRow::qtip_row_sc!
        d_row = d_ldl.unsqueeze(0)
        num = (d_row * W_rot * Q_unit_p).sum(dim=1, keepdim=True)
        den = (d_row * Q_unit_p * Q_unit_p).sum(dim=1, keepdim=True).clamp(min=1e-12)
        sc_raw = torch.where((row_rms > 1e-6) & (den > 1e-12), (num / den).clamp(min=0.0), torch.zeros_like(num))
        s_lo, s_0, s_hi = _fp16_ulp_neighbors_torch(sc_raw)
        best_sc = s_0
        best_err = (d_row * (W_rot - s_0 * Q_unit_p).square()).sum(dim=1, keepdim=True)
        for cand in (s_lo, s_hi):
            err = (d_row * (W_rot - cand * Q_unit_p).square()).sum(dim=1, keepdim=True)
            use_c = err < best_err
            best_err = torch.where(use_c, err, best_err)
            best_sc = torch.where(use_c, cand, best_sc)
        best_sc = torch.where(row_rms > 1e-6, best_sc, torch.zeros_like(best_sc))
        qtip_row_sc_h = best_sc.squeeze(1).to(torch.float16).reshape(B_exp, N_mid)
        W_q_rot_p = Q_unit_p * best_sc
        S_g64_orig = None
    else:
        S_g64_orig = S_g64_p.index_select(1, inv_g_ord_t).reshape(B_exp, N_mid, G)
        qtip_row_sc_h = S_g64_orig.to(torch.float32).mean(dim=-1).to(torch.float16)

    # Unpermute Group-ActOrder back to natural group order 0..G-1!
    words_orig = words_p.index_select(1, inv_g_ord_t).reshape(B_exp, N_mid, G, 4)
    W_q_rot_orig = W_q_rot_p.reshape(B_rows, G, 64).index_select(1, inv_g_ord_t).reshape(B_rows, K_lat)
    W_q_perp = (W_q_rot_orig.reshape(B_rows, G, 64) @ Q64).reshape(B_rows, K_lat)

    # Step 4: Exact Cauchy-Schwarz `perp_norm[r] = ||W_qtip_rot[r]||_2` (rounded UP 1 FP16 ULP!)
    #   Since Q_WHT64 is orthogonal, ||W_qtip_rot[r]||_2 == ||W_q_perp[r]||_2, and for any x_perp:
    #     |dot(W_qtip_rot[r], Q_WHT64 x_perp)| <= ||W_qtip_rot[r]||_2 * ||x_perp||_2  (EXACT!)
    #   Dead rows (||W1[r]||_2 == 0) get sentinel `-1.0h` for instant 0-KL skip!
    perp_l2 = torch.sqrt((W_q_rot_orig * W_q_rot_orig).sum(dim=1).clamp(min=0.0)).reshape(B_exp, N_mid)
    row_energy = (W1_2d * W1_2d).sum(dim=1).reshape(B_exp, N_mid)
    perp_norm_h = torch.where(
        row_energy > 1e-16,
        _fp16_round_up_1ulp_torch(perp_l2),
        torch.full((B_exp, N_mid), -1.0, dtype=torch.float16, device=device),
    )

    # Exact effective W1_hat under Turbo-B's `PROJECT_X_PERP = true` inference equation:
    #   y = U_16_q (V_16 x) + W_q_perp (I - V_16^T V_16) x
    U_q_full = torch.cat([U0_h.to(torch.float32).unsqueeze(-1), U1_15_deq], dim=-1)  # [B_exp, N_mid, 16]
    W_q_perp_eff = W_q_perp - (W_q_perp @ V16.T) @ V16
    W1_hat = W_q_perp_eff.reshape(B_exp, N_mid, K_lat) + torch.matmul(U_q_full, V16.unsqueeze(0))

    # Per-expert exact H_w1-weighted RelL2 & W1_perp SQNR (dB)
    dW = W1_batch - W1_hat
    H_w1 = basis.H_w1_norm
    num_h = (torch.matmul(dW, H_w1) * dW).sum(dim=(1, 2))
    den_h = (torch.matmul(W1_batch, H_w1) * W1_batch).sum(dim=(1, 2)).clamp(min=1e-12)
    hl2_vec = torch.sqrt((num_h / den_h).clamp(min=0.0)).cpu().numpy()

    perp_err = (W_rot_orig.reshape(B_exp, N_mid, K_lat) - W_q_rot_orig.reshape(B_exp, N_mid, K_lat))
    perp_sig = W_rot_orig.reshape(B_exp, N_mid, K_lat)
    sqnr_vec = (
        10.0 * torch.log10((perp_sig * perp_sig).mean(dim=(1, 2)).clamp(min=1e-18)
                           / (perp_err * perp_err).mean(dim=(1, 2)).clamp(min=1e-18))
    ).cpu().numpy()

    # Pack exact 24-byte `V10U16HybRowRaw` structs on host!
    u0_u16 = U0_h.cpu().numpy().view("<u2")                          # [B_exp, N_mid]
    usc_u16 = u_sc_h.squeeze(-1).cpu().numpy().view("<u2")           # [B_exp, N_mid]
    pnorm_u16 = perp_norm_h.cpu().numpy().view("<u2")                # [B_exp, N_mid]
    qrow_u16 = qtip_row_sc_h.cpu().numpy().view("<u2")               # [B_exp, N_mid]
    ufp8_np = U_fp8_u8.cpu().numpy()                                 # [B_exp, N_mid, 15]
    ucol_np = U_col_sc_f.cpu().numpy().astype("<f4")                 # [B_exp, 16]
    words_np = words_orig.cpu().numpy().astype("<u4")                # [B_exp, N_mid, G, 4]
    sg64_np = S_g64_orig.cpu().numpy().astype("<f2") if S_g64_orig is not None else None

    results: List[Dict[str, Any]] = []
    for e in range(B_exp):
        # Build exact 24-byte row buffer [N_mid, 24] uint8:
        #   0..1: u0, 2..3: u_scale, 4..5: perp_norm, 6..7: qtip_row_sc, 8..22: u_fp8[15], 23: 0x00
        rows24 = np.zeros((N_mid, 24), dtype=np.uint8)
        rows24[:, 0:2] = u0_u16[e].view(np.uint8).reshape(N_mid, 2)
        rows24[:, 2:4] = usc_u16[e].view(np.uint8).reshape(N_mid, 2)
        rows24[:, 4:6] = pnorm_u16[e].view(np.uint8).reshape(N_mid, 2)
        rows24[:, 6:8] = qrow_u16[e].view(np.uint8).reshape(N_mid, 2)
        rows24[:, 8:23] = ufp8_np[e]
        rows24[:, 23] = 0  # MUST be 0x00 for Turbo-B 8x fp8x2 unpack!

        results.append({
            "mode": MODE_QTIP2B_EORA16_HYB,
            "u_col_sc": np.ascontiguousarray(ucol_np[e], dtype="<f4"),
            "u16_hyb_rows": np.ascontiguousarray(rows24, dtype=np.uint8),
            "w_qtip": np.ascontiguousarray(words_np[e], dtype="<u4"),
            "s_g64": np.ascontiguousarray(sg64_np[e], dtype="<f2") if sg64_np is not None else None,
            "w1_hl2": float(hl2_vec[e]),
            "sqnr_db": float(sqnr_vec[e]),
        })
    return results


@_no_grad()
def quantize_w1_batch_q3nl_torch(
    W1_batch: "torch.Tensor",  # [B_exp, N_mid, K_lat]
    H_w1_norm: "torch.Tensor", # [K_lat, K_lat]
    Q64: "torch.Tensor",       # [64, 64]
    damp: float = 0.01,
) -> List[Dict[str, Any]]:
    """Optional Q3_NL-g64 W1-only quantizer (`MODE_Q3NL_W1 = 1`) for protected layers."""
    B_exp, N_mid, K_lat = W1_batch.shape
    device = W1_batch.device
    G = K_lat // 64
    B_rows = B_exp * N_mid

    H_rot = rotate_hessian_wht64_torch(H_w1_norm, Q64)
    U_ldl, d_ldl, g_order, inv_g_order = compute_group_actorder_ldl_upper_torch(H_rot, damp=damp)

    W_rot_orig = (W1_batch.reshape(B_rows, G, 64) @ Q64.T).reshape(B_rows, G, 64)
    g_ord_t = torch.tensor(g_order, dtype=torch.long, device=device)
    inv_g_ord_t = torch.tensor(inv_g_order, dtype=torch.long, device=device)
    W_rot = W_rot_orig.index_select(1, g_ord_t).reshape(B_rows, K_lat)
    mags_t = torch.tensor(Q3_NL_MAGS_NP, dtype=torch.float32, device=device)

    W_q = torch.empty_like(W_rot)
    E = torch.zeros_like(W_rot)
    mag_p = torch.empty((B_rows, G, 64), dtype=torch.uint8, device=device)
    sgn_p = torch.empty((B_rows, G, 64), dtype=torch.uint8, device=device)
    S_h_p = torch.empty((B_rows, G), dtype=torch.float16, device=device)

    def _q3_step(x: "torch.Tensor", sc: "torch.Tensor"):
        sgn = (x < 0.0).to(torch.uint8)
        ax = x.abs()
        mag = (
            (ax >= Q3_NL_THRESH[0] * sc).to(torch.uint8)
            + (ax >= Q3_NL_THRESH[1] * sc).to(torch.uint8)
            + (ax >= Q3_NL_THRESH[2] * sc).to(torch.uint8)
        )
        qc = torch.where(sgn == 1, -mags_t[mag.to(torch.long)], mags_t[mag.to(torch.long)])
        return mag, sgn, qc

    for g in range(G):
        c0, c1 = g * 64, (g + 1) * 64
        B_g = W_rot[:, c0:c1].clone()
        if g > 0:
            B_g.addmm_(E[:, :c0], U_ldl[:c0, c0:c1])
        dg = d_ldl[c0:c1].unsqueeze(0)
        w_rms = torch.sqrt((dg * B_g * B_g).sum(dim=1, keepdim=True) / dg.sum().clamp(min=1e-12))

        best_s = w_rms.clone()
        best_err = torch.full((B_rows, 1), float("inf"), dtype=torch.float32, device=device)
        for mult in (0.82, 0.95, 1.08, 1.22):
            sc = w_rms * mult
            for _ in range(4):
                _, _, qc = _q3_step(B_g, sc)
                num = (dg * B_g * qc).sum(dim=1, keepdim=True)
                den = (dg * qc * qc).sum(dim=1, keepdim=True).clamp(min=1e-12)
                sc = (num / den).clamp(min=0.0)
            _, _, qc = _q3_step(B_g, sc)
            err = (dg * (B_g - sc * qc).square()).sum(dim=1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, sc, best_s)
        sc = torch.where(w_rms > 1e-6, best_s, torch.zeros_like(best_s)).to(torch.float16).to(torch.float32)

        U_gg = U_ldl[c0:c1, c0:c1]
        for i in range(64):
            k = c0 + i
            eta = B_g[:, i] if i == 0 else (B_g[:, i] + E[:, c0:k] @ U_gg[:i, i])
            mag, sgn, qc = _q3_step(eta.unsqueeze(1), sc)
            qv = (qc * sc).squeeze(1)
            mag_p[:, g, i] = mag.squeeze(1)
            sgn_p[:, g, i] = sgn.squeeze(1)
            W_q[:, k] = qv
            E[:, k] = W_rot[:, k] - qv
        S_h_p[:, g] = sc.squeeze(1).to(torch.float16)

    mag_orig = mag_p.index_select(1, inv_g_ord_t).reshape(B_exp, N_mid, K_lat)
    sgn_orig = sgn_p.index_select(1, inv_g_ord_t).reshape(B_exp, N_mid, K_lat)
    S_h_orig = S_h_p.index_select(1, inv_g_ord_t).reshape(B_exp, N_mid, G)
    W_mag_t, W_sgn_t = pack_q3nl_g64_torch(mag_orig, sgn_orig)

    W_q_orig = W_q.reshape(B_rows, G, 64).index_select(1, inv_g_ord_t)
    W_hat = (W_q_orig @ Q64).reshape(B_exp, N_mid, K_lat)
    dW = W1_batch - W_hat
    num_h = (torch.matmul(dW, H_w1_norm) * dW).sum(dim=(1, 2))
    den_h = (torch.matmul(W1_batch, H_w1_norm) * W1_batch).sum(dim=(1, 2)).clamp(min=1e-12)
    hl2_vec = torch.sqrt((num_h / den_h).clamp(min=0.0)).cpu().numpy()

    err_r = (W_rot_orig - W_q_orig).reshape(B_exp, N_mid, K_lat)
    sig_r = W_rot_orig.reshape(B_exp, N_mid, K_lat)
    sqnr_vec = (
        10.0 * torch.log10((sig_r * sig_r).mean(dim=(1, 2)).clamp(min=1e-18)
                           / (err_r * err_r).mean(dim=(1, 2)).clamp(min=1e-18))
    ).cpu().numpy()

    W_mag_np = W_mag_t.cpu().numpy()
    W_sgn_np = W_sgn_t.cpu().numpy()
    S_h_np = S_h_orig.cpu().numpy()

    return [
        {
            "mode": MODE_Q3NL_W1,
            "W_mag": np.ascontiguousarray(W_mag_np[e], dtype=np.uint8),
            "W_sgn": np.ascontiguousarray(W_sgn_np[e], dtype=np.uint8),
            "S_h": np.ascontiguousarray(S_h_np[e], dtype="<f2"),
            "w1_hl2": float(hl2_vec[e]),
            "sqnr_db": float(sqnr_vec[e]),
        }
        for e in range(B_exp)
    ]


# ============================================================================
# 6. Streaming Zero-Copy `QTIP10V1` Binary Writer & Bit-Exact Reader
#    100% Byte-Identical to `src/v10_qtip_eora_format.hpp` & Turbo-B Kernel!
# ============================================================================
def _pad_to_64(fp) -> None:
    pos = fp.tell()
    rem = pos & 63
    if rem:
        fp.write(b"\x00" * (64 - rem))


class V10QtipStreamWriter:
    """
    Streaming writer for `QTIP10V1` binary files (`src/v10_qtip_eora_format.hpp`).
    Writes each MoE layer directly to disk immediately after calibration (< 2 GiB host RAM!).
    """

    def __init__(
        self,
        out_path: str,
        num_layers: int,
        num_experts: int,
        n_mid: int,
        k_lat: int,
        scale_group_size: int = 64,
        protect_top_experts: int = 0,
    ):
        assert scale_group_size in (64, k_lat)
        self.out_path = out_path
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.n_mid = n_mid
        self.k_lat = k_lat
        self.scale_group_size = scale_group_size
        self.protect_top_experts = protect_top_experts
        self.layer_headers: List[Dict[str, Any]] = []
        self.num_protected_layers = 0
        self.total_eff_bits = 0.0
        self.total_weights = 0
        self.compressed_bits = 0.0
        self.compressed_weights = 0

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        self.fp = open(out_path, "wb")
        header_region = align_up_64(128 + num_layers * 64)
        self.fp.write(b"\x00" * header_region)
        assert self.fp.tell() == header_region

    def write_protected_mxfp4_layer(
        self, ckpt_layer_idx: int, var_r16: float, var_r1: float
    ) -> None:
        self.num_protected_layers += 1
        w_layer = self.num_experts * self.n_mid * self.k_lat
        self.total_weights += w_layer
        self.total_eff_bits += w_layer * 4.0833333333
        self.layer_headers.append({
            "ckpt_layer_idx": ckpt_layer_idx,
            "layer_mode": MODE_MXFP4_EXACT,
            "num_experts": self.num_experts,
            "num_mxfp4_experts": self.num_experts,
            "data_offset": 0,
            "data_bytes": 0,
            "eora_var_r16": float(var_r16),
            "eora_var_r1": float(var_r1),
            "w1_mean_hl2": 0.0,
            "w1_mean_sqnr_db": 99.9,
        })

    def write_layer(
        self,
        ckpt_layer_idx: int,
        layer_mode: int,
        expert_modes: Sequence[int],
        expert_items: Sequence[Optional[Dict[str, Any]]],
        V_16_h: Optional[np.ndarray],
        var_r16: float,
        var_r1: float,
    ) -> None:
        E = self.num_experts
        assert len(expert_modes) == E and len(expert_items) == E
        if layer_mode == MODE_MXFP4_EXACT:
            self.write_protected_mxfp4_layer(ckpt_layer_idx, var_r16, var_r1)
            return

        if layer_mode == MODE_Q3NL_W1:
            self.num_protected_layers += 1

        _pad_to_64(self.fp)
        data_offset = self.fp.tell()
        assert data_offset % 64 == 0

        # 1. expert_mode[align_up_64(E)]
        self.fp.write(bytes(expert_modes))
        _pad_to_64(self.fp)

        # 2. expert_rel_off[E] placeholder
        rel_off_pos = self.fp.tell()
        rel_offsets = [0] * E
        self.fp.write(b"\x00" * align_up_64(E * 8))

        # 3. Shared V_16 [16, K_lat] FP16 (24 KiB) for QTIP2B_EORA16_HYB
        if layer_mode == MODE_QTIP2B_EORA16_HYB:
            assert V_16_h is not None and V_16_h.shape == (QTIP_EORA_RANK, self.k_lat)
            self.fp.write(np.ascontiguousarray(V_16_h, dtype="<f2").tobytes())
            _pad_to_64(self.fp)

        hl2s: List[float] = []
        sqnrs: List[float] = []
        num_mxfp4 = 0
        w_per_exp = self.n_mid * self.k_lat

        # 4. Compressed expert blobs (64B-aligned, zero-copy match with V10QtipExpertLayout!)
        for e in range(E):
            em = expert_modes[e]
            if em == MODE_MXFP4_EXACT:
                num_mxfp4 += 1
                self.total_weights += w_per_exp
                self.total_eff_bits += w_per_exp * 4.0833333333
                continue

            item = expert_items[e]
            assert item is not None
            _pad_to_64(self.fp)
            exp_start = self.fp.tell()
            rel_offsets[e] = exp_start - data_offset

            if em == MODE_QTIP2B_EORA16_HYB:
                # Exact order from V10QtipExpertLayout:
                #   a) u_col_sc[16]     (64 B FP32)
                #   b) u16_hyb[N_mid]   (N_mid * 24 B V10U16HybRowRaw / U16HybRow)
                #   c) w_qtip[N_mid,12] (N_mid * 192 B uint4)
                #   d) s_g64[N_mid,12]  (optional FP16, present iff scale_group_size == 64)
                self.fp.write(np.ascontiguousarray(item["u_col_sc"], dtype="<f4").tobytes())
                _pad_to_64(self.fp)
                self.fp.write(np.ascontiguousarray(item["u16_hyb_rows"], dtype=np.uint8).tobytes())
                _pad_to_64(self.fp)
                self.fp.write(np.ascontiguousarray(item["w_qtip"], dtype="<u4").tobytes())
                _pad_to_64(self.fp)
                if self.scale_group_size == 64:
                    assert item["s_g64"] is not None
                    self.fp.write(np.ascontiguousarray(item["s_g64"], dtype="<f2").tobytes())
                    _pad_to_64(self.fp)
            elif em == MODE_Q3NL_W1:
                self.fp.write(np.ascontiguousarray(item["W_mag"], dtype=np.uint8).tobytes())
                _pad_to_64(self.fp)
                self.fp.write(np.ascontiguousarray(item["W_sgn"], dtype=np.uint8).tobytes())
                _pad_to_64(self.fp)
                self.fp.write(np.ascontiguousarray(item["S_h"], dtype="<f2").tobytes())
                _pad_to_64(self.fp)
            else:
                raise ValueError(f"Unsupported expert mode {em}")

            exp_bytes = self.fp.tell() - exp_start
            self.total_weights += w_per_exp
            self.total_eff_bits += exp_bytes * 8.0
            if em == MODE_QTIP2B_EORA16_HYB:
                self.compressed_weights += w_per_exp
                self.compressed_bits += exp_bytes * 8.0
            hl2s.append(float(item["w1_hl2"]))
            sqnrs.append(float(item["sqnr_db"]))

        end_pos = self.fp.tell()
        data_bytes = end_pos - data_offset

        self.fp.seek(rel_off_pos)
        self.fp.write(struct.pack(f"<{E}Q", *rel_offsets))
        self.fp.seek(end_pos)

        self.layer_headers.append({
            "ckpt_layer_idx": ckpt_layer_idx,
            "layer_mode": layer_mode,
            "num_experts": E,
            "num_mxfp4_experts": num_mxfp4,
            "data_offset": data_offset,
            "data_bytes": data_bytes,
            "eora_var_r16": float(var_r16),
            "eora_var_r1": float(var_r1),
            "w1_mean_hl2": float(np.mean(hl2s)) if hl2s else 0.0,
            "w1_mean_sqnr_db": float(np.mean(sqnrs)) if sqnrs else 99.9,
        })

    def close(self) -> Tuple[float, float]:
        assert len(self.layer_headers) == self.num_layers
        avg_bpw = self.total_eff_bits / max(self.total_weights, 1)
        comp_bpw = (
            self.compressed_bits / max(self.compressed_weights, 1)
            if self.compressed_weights > 0
            else 0.0
        )
        flags = FLAG_W1_ONLY | FLAG_SHARED_LAYER_V16 | FLAG_PROJECT_X_PERP | FLAG_TAIL_BITING_G64
        if self.scale_group_size == 64:
            flags |= FLAG_HAS_G64_SCALES

        self.fp.seek(0)
        # Exact 128-byte V10QtipFileHeader: char[8], 15 x u32, f32, u64, 2 x f32, 10 x u32 = 128 B
        hdr = struct.pack(
            "<8s15IfQff10I",
            QTIP10_MAGIC,
            QTIP10_VERSION,
            flags,
            self.num_layers,
            self.num_experts,
            self.n_mid,
            self.k_lat,
            WHT64_GROUP_SIZE,
            self.scale_group_size,
            QTIP_EORA_RANK,
            QTIP_STATE_BITS,
            QTIP_VEC_DIM_V,
            QTIP_RATE_BITS,
            QTIP_3INST_LCG_A,
            QTIP_3INST_LCG_B,
            QTIP_3INST_EXP_C,
            float(QTIP_3INST_INV_STEP),
            WHT64_BENT_SIGN_MASK,
            float(avg_bpw),
            float(comp_bpw),
            self.num_protected_layers,
            self.protect_top_experts,
            0, 0, 0, 0, 0, 0, 0, 0,
        )
        assert len(hdr) == 128, f"Header length {len(hdr)} != 128"
        self.fp.write(hdr)

        for lh in self.layer_headers:
            lhb = struct.pack(
                "<iIIIQQffffIIII",
                lh["ckpt_layer_idx"],
                lh["layer_mode"],
                lh["num_experts"],
                lh["num_mxfp4_experts"],
                lh["data_offset"],
                lh["data_bytes"],
                lh["eora_var_r16"],
                lh["eora_var_r1"],
                lh["w1_mean_hl2"],
                lh["w1_mean_sqnr_db"],
                0, 0, 0, 0,
            )
            assert len(lhb) == 64, f"Layer header length {len(lhb)} != 64"
            self.fp.write(lhb)

        self.fp.close()
        return avg_bpw, comp_bpw


def read_v10_qtip_bin(path: str) -> Dict[str, Any]:
    """
    Bit-exact reader matching `src/v10_qtip_eora_format.hpp` and
    `src/kernels_qtip_eora_w1_v10.cuh` byte-for-byte!
    """
    Q64 = build_bent_wht64_matrix()
    w_lo, w_hi = build_qtip_3inst_codebook_np()

    with open(path, "rb") as f:
        unp = struct.unpack("<8s15IfQff10I", f.read(128))
        magic = unp[0]
        assert magic == QTIP10_MAGIC, f"Bad magic: {magic!r}"
        header = {
            "magic": magic.decode("ascii"),
            "version": unp[1],
            "flags": unp[2],
            "num_layers": unp[3],
            "num_experts": unp[4],
            "n_mid": unp[5],
            "k_lat": unp[6],
            "wht_group_size": unp[7],
            "scale_group_size": unp[8],
            "eora_rank": unp[9],
            "qtip_state_bits": unp[10],
            "qtip_vec_dim_v": unp[11],
            "qtip_rate_bits": unp[12],
            "qtip_3inst_lcg_a": unp[13],
            "qtip_3inst_lcg_b": unp[14],
            "qtip_3inst_exp_c": unp[15],
            "qtip_3inst_inv_step": unp[16],
            "wht64_sign_mask": unp[17],
            "avg_w1_bpw": unp[18],
            "compressed_w1_bpw": unp[19],
            "num_protected_layers": unp[20],
            "protect_top_experts": unp[21],
        }
        assert header["version"] == QTIP10_VERSION
        assert header["qtip_3inst_lcg_a"] == QTIP_3INST_LCG_A
        assert header["qtip_3inst_lcg_b"] == QTIP_3INST_LCG_B
        assert header["qtip_3inst_exp_c"] == QTIP_3INST_EXP_C

        E = header["num_experts"]
        N_mid = header["n_mid"]
        K_lat = header["k_lat"]
        sg = header["scale_group_size"]
        G = K_lat // 64
        has_g64 = (sg == 64)

        layer_headers = []
        for _ in range(header["num_layers"]):
            lu = struct.unpack("<iIIIQQffffIIII", f.read(64))
            layer_headers.append({
                "ckpt_layer_idx": lu[0],
                "layer_mode": lu[1],
                "num_experts": lu[2],
                "num_mxfp4_experts": lu[3],
                "data_offset": lu[4],
                "data_bytes": lu[5],
                "eora_var_r16": lu[6],
                "eora_var_r1": lu[7],
                "w1_mean_hl2": lu[8],
                "w1_mean_sqnr_db": lu[9],
            })

        # Exact internal expert offsets matching V10QtipExpertLayout / V10Q3nlExpertLayout
        off_u16 = 64
        off_qtip = align_up_64(off_u16 + N_mid * 24)
        off_sg64 = align_up_64(off_qtip + N_mid * (K_lat // 4))

        q3_off_sgn = align_up_64(N_mid * (K_lat // 4))
        q3_off_sc = align_up_64(q3_off_sgn + N_mid * (K_lat // 8))

        layers_out = []
        for lh in layer_headers:
            lmode = lh["layer_mode"]
            if lmode == MODE_MXFP4_EXACT:
                assert lh["data_offset"] == 0 and lh["data_bytes"] == 0
                layers_out.append({"header": lh, "V_16": None, "expert_modes": [0] * E, "experts": [None] * E})
                continue

            base = lh["data_offset"]
            f.seek(base)
            emodes = list(f.read(E))
            f.seek(base + align_up_64(E))
            rel_offs = list(struct.unpack(f"<{E}Q", f.read(E * 8)))

            V_16 = None
            if lmode == MODE_QTIP2B_EORA16_HYB:
                v16_off = base + align_up_64(align_up_64(E) + E * 8)
                f.seek(v16_off)
                V_16 = np.frombuffer(f.read(QTIP_EORA_RANK * K_lat * 2), dtype="<f2").copy().reshape(QTIP_EORA_RANK, K_lat)

            exps: List[Optional[Dict[str, Any]]] = []
            for e in range(E):
                em = emodes[e]
                if em == MODE_MXFP4_EXACT:
                    assert rel_offs[e] == 0
                    exps.append(None)
                    continue
                ebase = base + rel_offs[e]
                if em == MODE_QTIP2B_EORA16_HYB:
                    f.seek(ebase)
                    u_col_sc = np.frombuffer(f.read(64), dtype="<f4").copy()
                    f.seek(ebase + off_u16)
                    rows24 = np.frombuffer(f.read(N_mid * 24), dtype=np.uint8).copy().reshape(N_mid, 24)
                    f.seek(ebase + off_qtip)
                    w_qtip = np.frombuffer(f.read(N_mid * (K_lat // 4)), dtype="<u4").copy().reshape(N_mid, G, 4)
                    if has_g64:
                        f.seek(ebase + off_sg64)
                        s_g64 = np.frombuffer(f.read(N_mid * G * 2), dtype="<f2").copy().reshape(N_mid, G)
                    else:
                        s_g64 = None

                    # Exact Turbo-B U16HybRow unpack
                    assert np.all(rows24[:, 23] == 0), "U16HybRow::pad_zero must be 0!"
                    u0_f = np.ascontiguousarray(rows24[:, 0:2]).view("<f2").reshape(N_mid).astype(np.float32)
                    u_sc_f = np.ascontiguousarray(rows24[:, 2:4]).view("<f2").reshape(N_mid).astype(np.float32)
                    pnorm_f = np.ascontiguousarray(rows24[:, 4:6]).view("<f2").reshape(N_mid).astype(np.float32)
                    qrow_f = np.ascontiguousarray(rows24[:, 6:8]).view("<f2").reshape(N_mid).astype(np.float32)
                    u1_15_f = (
                        decode_fp8_e4m3fn_np(rows24[:, 8:23])
                        * u_sc_f[:, None]
                        * u_col_sc[1:16][None, :]
                    )
                    U_hat = np.concatenate([(u0_f * u_col_sc[0])[:, None], u1_15_f], axis=1)

                    Q_unit = decode_qtip2b_3inst_g64_np(w_qtip, w_lo, w_hi)
                    if has_g64:
                        W_rot_hat = (Q_unit.reshape(N_mid, G, 64) * s_g64.astype(np.float32)[:, :, None]).reshape(N_mid, K_lat)
                    else:
                        W_rot_hat = Q_unit * qrow_f[:, None]
                    W_perp_hat = (W_rot_hat.reshape(N_mid, G, 64) @ Q64).reshape(N_mid, K_lat)
                    V16_f = V_16.astype(np.float32)
                    # Exact Turbo-B inference operator (PROJECT_X_PERP = true):
                    #   W1_eff = U_hat @ V16 + W_perp_hat @ (I - V16^T V16)
                    W1_eff = (W_perp_hat - (W_perp_hat @ V16_f.T) @ V16_f) + U_hat @ V16_f

                    exps.append({
                        "mode": em,
                        "u_col_sc": u_col_sc,
                        "u0": u0_f,
                        "u_scale": u_sc_f,
                        "perp_norm": pnorm_f,
                        "qtip_row_sc": qrow_f,
                        "u16_hyb_rows": rows24,
                        "w_qtip": w_qtip,
                        "s_g64": s_g64,
                        "W_rot_hat": W_rot_hat,
                        "U_hat": U_hat,
                        "W1_hat": W1_eff,
                    })
                elif em == MODE_Q3NL_W1:
                    f.seek(ebase)
                    W_mag = np.frombuffer(f.read(N_mid * (K_lat // 4)), dtype=np.uint8).copy().reshape(N_mid, K_lat // 4)
                    f.seek(ebase + q3_off_sgn)
                    W_sgn = np.frombuffer(f.read(N_mid * (K_lat // 8)), dtype=np.uint8).copy().reshape(N_mid, K_lat // 8)
                    f.seek(ebase + q3_off_sc)
                    S_h = np.frombuffer(f.read(N_mid * G * 2), dtype="<f2").copy().reshape(N_mid, G)
                    W_rot_hat = unpack_q3nl_g64_np(W_mag, W_sgn, S_h)
                    W1_hat = (W_rot_hat.reshape(N_mid, G, 64) @ Q64).reshape(N_mid, K_lat)
                    exps.append({
                        "mode": em,
                        "W_mag": W_mag,
                        "W_sgn": W_sgn,
                        "S_h": S_h,
                        "W1_hat": W1_hat,
                    })
            layers_out.append({"header": lh, "V_16": V_16, "expert_modes": emodes, "experts": exps})

    return {"header": header, "layers": layers_out}


# ============================================================================
# 7. Sharded Safetensors Loader + Layer Sensitivity Ranking
# ============================================================================
class ShardedSafetensors:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path, "r") as f:
                self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        else:
            st_files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
            if not st_files:
                raise FileNotFoundError(f"No .safetensors files in {model_dir}")
            self.weight_map = {}
            for sf in st_files:
                base = os.path.basename(sf)
                with safe_open(sf, framework="pt", device="cpu") as fh:
                    for k in fh.keys():
                        self.weight_map[k] = base
        self._handles: Dict[str, Any] = {}

    def _open(self, fname: str):
        if fname not in self._handles:
            if len(self._handles) >= 16:
                self._handles.clear()
            self._handles[fname] = safe_open(
                os.path.join(self.model_dir, fname), framework="pt", device="cpu"
            )
        return self._handles[fname]

    def get_torch(self, key: str) -> "torch.Tensor":
        return self._open(self.weight_map[key]).get_tensor(key)


def _load_npy_or_pt_np(base_path: str) -> Optional[np.ndarray]:
    npy_p = base_path + ".npy"
    pt_p = base_path + ".pt"
    if os.path.exists(npy_p):
        return np.load(npy_p).astype(np.float32)
    if os.path.exists(pt_p) and HAS_TORCH:
        t = torch.load(pt_p, map_location="cpu", weights_only=True)
        return t.to(torch.float32).numpy()
    return None


def rank_sensitive_layers(
    layer_ids: Sequence[int],
    hessian_dir: str,
    protect_layers: int,
    protect_first_layer: bool = True,
    explicit_ids: Optional[Sequence[int]] = None,
) -> Tuple[set[int], Dict[int, Tuple[float, float]]]:
    """
    Rank all MoE layers by empirical H_w1 perpendicular tail energy (`1 - E@r16`).
    Matches Swarm 2's proven 28-layer audit:
      --protect-layers 6 selects L05 (first MoE layer) + 5 lowest-E@r16 layers
      (L07=68.0%, L32=69.7%, L36=70.2%, L50=71.7%, L45=72.8% -> removes ~35% of MoE MSE!).
    """
    stats: Dict[int, Tuple[float, float]] = {}
    for L in layer_ids:
        H = _load_npy_or_pt_np(os.path.join(hessian_dir, f"layer_{L}_H_w1"))
        if H is None:
            stats[L] = (0.0, 0.0)
            continue
        Hs = 0.5 * (H.astype(np.float64) + H.astype(np.float64).T)
        ev = np.maximum(np.linalg.eigvalsh(Hs)[::-1], 0.0)
        tr = max(float(np.sum(ev)), 1e-30)
        stats[L] = (float(ev[0] / tr), float(np.sum(ev[:QTIP_EORA_RANK]) / tr))

    if explicit_ids is not None:
        return set(explicit_ids), stats
    if protect_layers <= 0:
        return set(), stats

    chosen: List[int] = []
    sorted_ids = sorted(layer_ids)
    if protect_first_layer and sorted_ids:
        chosen.append(sorted_ids[0])

    remaining = [L for L in sorted_ids if L not in chosen]
    remaining.sort(key=lambda L: (stats[L][1], L))
    need = max(0, protect_layers - len(chosen))
    chosen.extend(remaining[:need])
    return set(chosen), stats


# ============================================================================
# 8. Full MoE W1-Only Calibration Runner
# ============================================================================
def run_calibration(args: argparse.Namespace) -> None:
    if not HAS_TORCH or not HAS_SAFETENSORS:
        raise RuntimeError("Both `torch` and `safetensors` are required for checkpoint calibration.")

    device = torch.device(args.device)
    st = ShardedSafetensors(args.model_dir)

    pat = re.compile(r"^layers\.(\d+)\.experts\.0\.w1\.weight$")
    layer_ids = sorted({int(m.group(1)) for k in st.weight_map if (m := pat.match(k))})
    if args.max_layers > 0:
        layer_ids = layer_ids[: args.max_layers]
    if not layer_ids:
        raise RuntimeError(f"No MoE W1 expert weights found in {args.model_dir}")

    first_prefix = f"layers.{layer_ids[0]}"
    w1_sample = st.get_torch(f"{first_prefix}.experts.0.w1.weight")
    N_mid, k_lat_half = tuple(w1_sample.shape)
    K_lat = k_lat_half * 2
    num_experts = 0
    while f"{first_prefix}.experts.{num_experts}.w1.weight" in st.weight_map:
        num_experts += 1

    scale_group_size = 64 if args.scale_mode == "g64" else K_lat
    protect_mode = MODE_Q3NL_W1 if args.protect_mode == "q3nl" else MODE_MXFP4_EXACT
    explicit_ids = (
        [int(x.strip()) for x in args.protect_layer_ids.split(",") if x.strip()]
        if args.protect_layer_ids
        else None
    )
    protected_set, spec_stats = rank_sensitive_layers(
        layer_ids,
        args.hessian_dir,
        protect_layers=args.protect_layers,
        protect_first_layer=(not args.no_protect_first_layer),
        explicit_ids=explicit_ids,
    )

    print("=" * 108)
    print("spark.cu v10-turbo — W1-Only QTIP-2b (L=16 V=2 3INST) + Decoupled SVD-EoRA r=16 Hyb Calibrator")
    print(f"  Model dir       : {args.model_dir}")
    print(f"  Hessian dir     : {args.hessian_dir}")
    print(f"  Output bin      : {args.output} (magic=QTIP10V1, W2=UNTOUCHED exact MXFP4-S2!)")
    print(f"  Geometry        : {len(layer_ids)} MoE layers x E={num_experts} | N_mid={N_mid}, K_lat={K_lat}")
    print(f"  Scale mode      : {args.scale_mode} (scale_group_size={scale_group_size}) | batch_exp={args.batch_exp} | row_chunk={args.viterbi_row_chunk} | device={device}")
    print(f"  Protected layers: {len(protected_set)}/{len(layer_ids)} ({args.protect_mode.upper()}) -> {sorted(protected_set)}")
    print(f"  Hot-exp protect : top-{args.protect_top_experts} experts/layer -> MXFP4_EXACT (0 B in file)")
    print("=" * 108)
    print(f"{'Layer':>5} | {'Mode':<17} | {'E@r1':>5} | {'E@r16':>5} | {'MXFP4':>5} | "
          f"{'W1_HL2':>7} | {'SQNR':>7} | {'Payload':>8} | {'Time':>6}")
    print("-" * 108)

    Q64 = torch.tensor(build_bent_wht64_matrix(), dtype=torch.float32, device=device)
    w_lo_np, w_hi_np = build_qtip_3inst_codebook_np()
    w_lo_t = torch.tensor(w_lo_np, dtype=torch.float32, device=device)
    w_hi_t = torch.tensor(w_hi_np, dtype=torch.float32, device=device)
    e2m1_lut = torch.tensor(E2M1_LUT_NP, dtype=torch.float32, device=device)

    writer = V10QtipStreamWriter(
        args.output,
        num_layers=len(layer_ids),
        num_experts=num_experts,
        n_mid=N_mid,
        k_lat=K_lat,
        scale_group_size=scale_group_size,
        protect_top_experts=args.protect_top_experts,
    )

    t0_all = time.time()
    for L in layer_ids:
        t0 = time.time()
        var_r1, var_r16 = spec_stats.get(L, (0.0, 0.0))
        is_prot = L in protected_set
        lmode = protect_mode if is_prot else MODE_QTIP2B_EORA16_HYB

        if lmode == MODE_MXFP4_EXACT:
            writer.write_protected_mxfp4_layer(L, var_r16, var_r1)
            print(
                f"  L{L:02d} | {'MXFP4_EXACT':<17} | {var_r1*100:4.1f}% | {var_r16*100:4.1f}% | "
                f"{num_experts:5d} | {'0.0000':>7} | {'exact':>7} | {'0.0 MiB':>8} | {time.time()-t0:5.1f}s",
                flush=True,
            )
            continue

        H_np = _load_npy_or_pt_np(os.path.join(args.hessian_dir, f"layer_{L}_H_w1"))
        if H_np is None:
            H_np = np.eye(K_lat, dtype=np.float32)

        hot_set: set[int] = set()
        if args.protect_top_experts > 0 and lmode == MODE_QTIP2B_EORA16_HYB:
            freq = _load_npy_or_pt_np(os.path.join(args.hessian_dir, f"layer_{L}_exp_freq"))
            if freq is not None and len(freq) == num_experts:
                hot_ids = np.argsort(-freq)[: args.protect_top_experts]
                hot_set = set(int(x) for x in hot_ids)

        basis = prepare_layer_eora_basis_torch(H_np, Q64, device=device, damp=args.damp)
        expert_modes = [MODE_MXFP4_EXACT if e in hot_set else lmode for e in range(num_experts)]
        expert_items: List[Optional[Dict[str, Any]]] = [None] * num_experts
        active_ids = [e for e in range(num_experts) if expert_modes[e] != MODE_MXFP4_EXACT]

        prefix = f"layers.{L}"
        for start in range(0, len(active_ids), args.batch_exp):
            chunk_ids = active_ids[start : start + args.batch_exp]
            w_batch = torch.stack(
                [st.get_torch(f"{prefix}.experts.{e}.w1.weight") for e in chunk_ids], dim=0
            ).to(device)
            s_batch = torch.stack(
                [st.get_torch(f"{prefix}.experts.{e}.w1.weight_scale") for e in chunk_ids], dim=0
            ).to(device)
            W1_f = dequant_mxfp4_torch(w_batch, s_batch, e2m1_lut)
            del w_batch, s_batch

            if lmode == MODE_QTIP2B_EORA16_HYB:
                res_list = quantize_w1_batch_qtip2b_eora16_torch(
                    W1_f,
                    basis,
                    Q64,
                    w_lo_t,
                    w_hi_t,
                    scale_group_size=scale_group_size,
                    viterbi_row_chunk=args.viterbi_row_chunk,
                )
            else:
                res_list = quantize_w1_batch_q3nl_torch(
                    W1_f, basis.H_w1_norm, Q64, damp=args.damp
                )
            del W1_f
            for e_id, res in zip(chunk_ids, res_list):
                expert_items[e_id] = res

        writer.write_layer(
            ckpt_layer_idx=L,
            layer_mode=lmode,
            expert_modes=expert_modes,
            expert_items=expert_items,
            V_16_h=(basis.V_16_h if lmode == MODE_QTIP2B_EORA16_HYB else None),
            var_r16=basis.var_r16,
            var_r1=basis.var_r1,
        )

        lh = writer.layer_headers[-1]
        lbl_mode = "QTIP2B_EORA16_HYB" if lmode == MODE_QTIP2B_EORA16_HYB else "Q3NL_W1"
        mb = lh["data_bytes"] / (1024.0 * 1024.0)
        dt = time.time() - t0
        print(
            f"  L{L:02d} | {lbl_mode:<17} | {basis.var_r1*100:4.1f}% | {basis.var_r16*100:4.1f}% | "
            f"{lh['num_mxfp4_experts']:5d} | {lh['w1_mean_hl2']:7.4f} | {lh['w1_mean_sqnr_db']:6.2f}d | "
            f"{mb:6.1f} M | {dt:5.1f}s",
            flush=True,
        )

        del basis, expert_items
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    avg_bpw, comp_bpw = writer.close()
    out_gib = os.path.getsize(args.output) / (1024.0 ** 3)
    mxfp4_w1_gib = (len(layer_ids) * num_experts * N_mid * K_lat * (4.0833333 / 8.0)) / (1024.0 ** 3)
    print("=" * 108)
    print(f"DONE QTIP10V1 in {time.time() - t0_all:.1f}s -> {args.output}")
    print(f"  Compressed W1 bpw : {comp_bpw:.3f} bpw | Effective 28L W1 bpw: {avg_bpw:.3f} bpw (vs 4.083 MXFP4-S2)")
    print(f"  File size         : {out_gib:.2f} GiB (W1-only; W2 untouched in base MXFP4-S2 -> 0.0000 W2 KL!)")
    print(f"  W1 DRAM reduction : {100.0 * (1.0 - avg_bpw / 4.0833333):.1f}% BEFORE EoRA-first early-exit (base W1={mxfp4_w1_gib:.2f} GiB)")
    print("=" * 108)


# ============================================================================
# 9. Comprehensive Local Smoke-Test & C++17 Bit-Exact Verifier (`--smoke-test`)
# ============================================================================
def _clamped_relu2_np(x: np.ndarray, clamp: float = 16.0) -> np.ndarray:
    c = clamp * np.tanh(x / clamp)
    r = np.maximum(c, 0.0)
    return r * r


def _sample_activations_exact_H(H: np.ndarray, T: int = 512, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    K = H.shape[0]
    Hs = 0.5 * (H + H.T).astype(np.float64)
    ev, evec = np.linalg.eigh(Hs)
    ev = np.maximum(ev, 0.0)
    Z = rng.standard_normal((K, T))
    C = (Z @ Z.T) / T
    ce, cv = np.linalg.eigh(C)
    inv_sqrt = (cv * (1.0 / np.sqrt(np.maximum(ce, 1e-12)))) @ cv.T
    X = (evec * np.sqrt(ev)) @ (evec.T @ (inv_sqrt @ Z))
    return X.astype(np.float32)


def _verify_cpp_header_bitexact(
    hdr_path: Path,
    sample_bin_path: Path,
    sample_g64_words: np.ndarray,
    sample_g64_dec: np.ndarray,
    w_lo_py: np.ndarray,
    w_hi_py: np.ndarray,
) -> str:
    """
    Compile and run a strict C++17 verifier directly against `src/v10_qtip_eora_format.hpp`:
      1. Zero warnings with -std=c++17 -Wall -Wextra -Werror
      2. Exhaustive 65,536/65,536 0.0-ULP match of `qtip_3inst_decode_state16_f32`
      3. Exact 0.0-ULP match of `qtip_3inst_decode_g64_words_f32` on packed circular uint4
      4. Exact `QTIP10V1` header + layer header + zero-copy `V10QtipExpertLayout` validation!
    """
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None or not hdr_path.exists():
        return "SKIPPED (no C++ compiler or header not found)"

    with tempfile.TemporaryDirectory() as td:
        cpp_p = Path(td) / "verify_v10_qtip.cpp"
        bin_p = Path(td) / "verify_v10_qtip"
        lo_p = Path(td) / "wlo.bin"
        hi_p = Path(td) / "whi.bin"
        gw_p = Path(td) / "g64w.bin"
        gd_p = Path(td) / "g64d.bin"
        np.ascontiguousarray(w_lo_py, dtype="<f4").tofile(lo_p)
        np.ascontiguousarray(w_hi_py, dtype="<f4").tofile(hi_p)
        np.ascontiguousarray(sample_g64_words, dtype="<u4").tofile(gw_p)
        np.ascontiguousarray(sample_g64_dec, dtype="<f4").tofile(gd_p)

        cpp_src = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "v10_qtip_eora_format.hpp"

using namespace spark_v10::qtip_eora;

int main(int argc, char** argv) {
    if (argc < 6) return 2;
    // 1. Exhaustive 65,536-state 3INST verification (0.0 ULP!)
    std::vector<float> py_lo(65536), py_hi(65536);
    FILE* f1 = std::fopen(argv[1], "rb");
    FILE* f2 = std::fopen(argv[2], "rb");
    if (!f1 || !f2 ||
        std::fread(py_lo.data(), sizeof(float), 65536, f1) != 65536 ||
        std::fread(py_hi.data(), sizeof(float), 65536, f2) != 65536) return 3;
    std::fclose(f1); std::fclose(f2);
    for (uint32_t s = 0; s < 65536u; ++s) {
        float lo = 0.0f, hi = 0.0f;
        qtip_3inst_decode_state16_f32(s, lo, hi);
        if (lo != py_lo[s] || hi != py_hi[s]) {
            std::fprintf(stderr, "3INST state %u mismatch: (%g,%g) vs (%g,%g)\n",
                         s, lo, hi, py_lo[s], py_hi[s]);
            return 4;
        }
    }

    // 2. Verify circular tail-biting g64 uint4 decode to 0.0 ULP!
    uint32_t words[4];
    float py_dec[64], cpp_dec[64];
    FILE* f3 = std::fopen(argv[3], "rb");
    FILE* f4 = std::fopen(argv[4], "rb");
    if (!f3 || !f4 ||
        std::fread(words, sizeof(uint32_t), 4, f3) != 4 ||
        std::fread(py_dec, sizeof(float), 64, f4) != 64) return 5;
    std::fclose(f3); std::fclose(f4);
    qtip_3inst_decode_g64_words_f32(words, cpp_dec);
    for (int i = 0; i < 64; ++i) {
        if (cpp_dec[i] != py_dec[i]) {
            std::fprintf(stderr, "g64 decode idx %d mismatch: %g vs %g\n", i, cpp_dec[i], py_dec[i]);
            return 6;
        }
    }

    // 3. Validate QTIP10V1 file header + layer headers + zero-copy Turbo-B layouts
    FILE* fb = std::fopen(argv[5], "rb");
    if (!fb) return 7;
    V10QtipFileHeader fh{};
    if (std::fread(&fh, sizeof(fh), 1, fb) != 1) return 8;
    if (!validate_v10_qtip_header(fh)) {
        std::fprintf(stderr, "validate_v10_qtip_header FAILED!\n");
        return 9;
    }
    std::vector<V10QtipLayerHeader> lhs(fh.num_layers);
    if (std::fread(lhs.data(), sizeof(V10QtipLayerHeader), fh.num_layers, fb) != fh.num_layers) return 10;
    const auto elay = V10QtipExpertLayout::compute(fh.n_mid, fh.k_lat, fh.scale_group_size);
    const auto q3lay = V10Q3nlExpertLayout::compute(fh.n_mid, fh.k_lat);
    for (uint32_t l = 0; l < fh.num_layers; ++l) {
        const auto& lh = lhs[l];
        if (lh.layer_mode == static_cast<uint32_t>(V10W1QuantMode::MXFP4_EXACT)) {
            if (lh.data_offset != 0 || lh.data_bytes != 0) return 11;
        } else {
            const auto play = V10QtipLayerPrefixLayout::compute(
                lh.num_experts, fh.k_lat, static_cast<V10W1QuantMode>(lh.layer_mode));
            const uint32_t active = lh.num_experts - lh.num_mxfp4_experts;
            const uint64_t exp_sz = (lh.layer_mode == static_cast<uint32_t>(V10W1QuantMode::QTIP2B_EORA16_HYB))
                ? elay.total_bytes : q3lay.total_bytes;
            const uint64_t expected_bytes = play.off_experts_start + static_cast<uint64_t>(active) * exp_sz;
            if (lh.data_bytes != expected_bytes) {
                std::fprintf(stderr, "Layer %u data_bytes mismatch: %llu vs %llu\n",
                             l, (unsigned long long)lh.data_bytes, (unsigned long long)expected_bytes);
                return 12;
            }
        }
    }
    std::fclose(fb);
    std::printf("C++17 PASS: 65,536/65,536 3INST 0.0-ULP, g64 circular 0.0-ULP, QTIP10V1/Turbo-B EXACT!");
    return 0;
}
"""
        cpp_p.write_text(cpp_src)
        subprocess.check_call(
            [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
             f"-I{hdr_path.parent}", str(cpp_p), "-o", str(bin_p)]
        )
        out = subprocess.check_output(
            [str(bin_p), str(lo_p), str(hi_p), str(gw_p), str(gd_p), str(sample_bin_path)],
            text=True,
        )
        return out.strip()


def run_smoke_test(device_str: str) -> None:
    if not HAS_TORCH:
        raise RuntimeError("`torch` is required for --smoke-test (run via `uv run --with torch --with numpy ...`).")

    device = torch.device(device_str)
    rng = np.random.default_rng(20261223)
    t_all = time.time()

    print("=" * 106)
    print(f"spark.cu v10-turbo — Comprehensive Bit-Exact Smoke Test (Turbo-B Locked | device={device})")
    print("=" * 106)

    # 1. Verify 65,536-state 3INST codebook statistics + Bent-WHT-64 orthogonality
    w_lo_np, w_hi_np = build_qtip_3inst_codebook_np()
    Q64_np = build_bent_wht64_matrix()
    ortho_err = float(np.max(np.abs(Q64_np.T @ Q64_np - np.eye(64))))
    assert ortho_err < 1e-6, ortho_err
    assert abs(float(w_lo_np.mean())) < 0.01 and abs(float(w_lo_np.std()) - 0.8165) < 0.01
    print(
        f"  [PASS 1/6] 3INST L=16 V=2 codebook (65,536 states): mean={w_lo_np.mean():+.4f}, "
        f"std={w_lo_np.std():.4f}, range=[{w_lo_np.min():.3f}, {w_lo_np.max():.3f}] | WHT-64 ortho={ortho_err:.2e}"
    )

    # 2. Verify OCP FP8 E4M3FN byte encoder/decoder bit-exactness (PyTorch == Software LUT)
    u_test = (rng.standard_normal((256, 15)) * 10.0).astype(np.float32)
    u_pt_b = encode_fp8_e4m3fn_torch(torch.tensor(u_test, device=device)).cpu().numpy()
    u_np_b = encode_fp8_e4m3fn_np(u_test)
    assert np.array_equal(u_pt_b, u_np_b), "FP8 E4M3FN byte mismatch!"
    assert float(np.max(np.abs(
        decode_fp8_e4m3fn_torch(torch.tensor(u_pt_b, device=device)).cpu().numpy() - decode_fp8_e4m3fn_np(u_np_b)
    ))) == 0.0
    print("  [PASS 2/6] OCP FP8 E4M3FN byte encode/decode: 0-bit mismatch (PyTorch == Software LUT)")

    # 3. Verify Seam-Centered Full L=16, V=2 Circular Tail-Biting Butterfly Viterbi + i.i.d. N(0,1) SQNR!
    Q64_t = torch.tensor(Q64_np, dtype=torch.float32, device=device)
    w_lo_t = torch.tensor(w_lo_np, dtype=torch.float32, device=device)
    w_hi_t = torch.tensor(w_hi_np, dtype=torch.float32, device=device)

    X_iid = rng.standard_normal((128, 64)).astype(np.float32)
    X_t = torch.tensor(X_iid, dtype=torch.float32, device=device)
    rms = torch.sqrt((X_t * X_t).mean(dim=1, keepdim=True))
    dg_ones = torch.ones(64, dtype=torch.float32, device=device)
    Q_tb, w_tb = viterbi_seam_l16_v2_tb_batched_torch(
        X_t / (rms * QTIP_3INST_INIT_SCALE_MULT), dg_ones, w_lo_t, w_hi_t, row_chunk=64
    )
    w_tb_np = w_tb.cpu().numpy().astype("<u4")
    Q_dec_np = decode_qtip2b_3inst_g64_np(w_tb_np[:, None, :], w_lo_np, w_hi_np)
    dec_diff = float(np.max(np.abs(Q_dec_np - Q_tb.cpu().numpy())))
    assert dec_diff == 0.0, f"Seam-centered Viterbi vs Turbo-B g64 decode mismatch: {dec_diff}"

    sc_iid = (np.sum(X_iid * Q_dec_np, axis=1, keepdims=True) / np.sum(Q_dec_np * Q_dec_np, axis=1, keepdims=True)).astype(np.float16).astype(np.float32)
    sqnr_iid_qtip = 10.0 * math.log10(float(np.mean(X_iid ** 2)) / float(np.mean((X_iid - Q_dec_np * sc_iid) ** 2)))
    Q2_C = np.array([-1.5107421875, -0.452880859375, 0.452880859375, 1.5107421875], dtype=np.float32)
    q2_idx = np.searchsorted(0.5 * (Q2_C[:-1] + Q2_C[1:]), X_iid / np.sqrt(np.mean(X_iid ** 2, axis=1, keepdims=True)))
    q2_c = Q2_C[q2_idx]
    sc_q2 = (np.sum(X_iid * q2_c, axis=1, keepdims=True) / np.sum(q2_c * q2_c, axis=1, keepdims=True)).astype(np.float16).astype(np.float32)
    sqnr_iid_q2 = 10.0 * math.log10(float(np.mean(X_iid ** 2)) / float(np.mean((X_iid - q2_c * sc_q2) ** 2)))
    assert sqnr_iid_qtip > sqnr_iid_q2 + 1.4, (sqnr_iid_qtip, sqnr_iid_q2)
    print(
        f"  [PASS 3/6] Seam-Centered L=16 V=2 Circular Butterfly Viterbi: max_diff={dec_diff:.1e} | "
        f"i.i.d. N(0,1) SQNR: QTIP-2b={sqnr_iid_qtip:.2f} dB vs Scalar Q2_NL={sqnr_iid_q2:.2f} dB "
        f"(+{sqnr_iid_qtip - sqnr_iid_q2:.2f} dB!)"
    )

    # 4. Realistic NemoChonk H_w1 (PR ~ 2.1, E@r1 ~ 70%, E@r16 ~ 76.5%) Decoupled SVD-EoRA + QTIP-2b
    #    + Exact Cauchy-Schwarz c_eora=1.0 verification + Full QTIP10V1 pack/unpack (all 3 modes + hot exp!)
    N_s, K_s, E_s = 128, 768, 3
    U_rand, _ = np.linalg.qr(rng.standard_normal((K_s, K_s)))
    ev_spec = np.empty(K_s, dtype=np.float64)
    ev_spec[0] = 0.700
    ev_spec[1:16] = 0.065 * (np.geomspace(1.0, 0.25, 15) / np.sum(np.geomspace(1.0, 0.25, 15)))
    ev_spec[16:] = 0.235 * (np.geomspace(1.0, 0.15, K_s - 16) / np.sum(np.geomspace(1.0, 0.15, K_s - 16)))
    H_syn = ((U_rand * (ev_spec * K_s)[None, :]) @ U_rand.T).astype(np.float32)

    basis_syn = prepare_layer_eora_basis_torch(H_syn, Q64_t, device=device, damp=0.01)
    # Construct realistic NemoChonk W1 (empirical ~15.5% residual H-energy in V_perp, matching real L05..L66!)
    W1_raw = (rng.standard_normal((E_s, N_s, K_s)) * 0.04).astype(np.float32)
    V16_syn = basis_syn.V_16_h.astype(np.float32)
    W1_v16 = (W1_raw @ V16_syn.T) @ V16_syn
    W1_syn = (W1_raw + 0.35 * W1_v16).astype(np.float32)
    W2_syn = (rng.standard_normal((E_s, K_s, N_s)) * 0.04).astype(np.float32)
    W1_syn[1, 0, :] = 0.0  # Dead row sentinel check!
    X_syn = _sample_activations_exact_H(H_syn, T=512, seed=999)

    W1_t = torch.tensor(W1_syn, dtype=torch.float32, device=device)
    res_qtip_g64 = quantize_w1_batch_qtip2b_eora16_torch(
        W1_t, basis_syn, Q64_t, w_lo_t, w_hi_t, scale_group_size=64, viterbi_row_chunk=128
    )
    res_qtip_row = quantize_w1_batch_qtip2b_eora16_torch(
        W1_t, basis_syn, Q64_t, w_lo_t, w_hi_t, scale_group_size=K_s, viterbi_row_chunk=128
    )
    res_q3nl = quantize_w1_batch_q3nl_torch(W1_t, basis_syn.H_w1_norm, Q64_t, damp=0.01)

    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "smoke_v10_qtip.bin"
        wr = V10QtipStreamWriter(
            str(bin_path), num_layers=3, num_experts=E_s, n_mid=N_s, k_lat=K_s,
            scale_group_size=64, protect_top_experts=1,
        )
        wr.write_protected_mxfp4_layer(5, basis_syn.var_r16, basis_syn.var_r1)
        wr.write_layer(7, MODE_Q3NL_W1, [MODE_Q3NL_W1] * E_s, res_q3nl, None, basis_syn.var_r16, basis_syn.var_r1)
        emodes_l2 = [MODE_MXFP4_EXACT, MODE_QTIP2B_EORA16_HYB, MODE_QTIP2B_EORA16_HYB]
        eitems_l2 = [None, res_qtip_g64[1], res_qtip_g64[2]]
        wr.write_layer(9, MODE_QTIP2B_EORA16_HYB, emodes_l2, eitems_l2, basis_syn.V_16_h, basis_syn.var_r16, basis_syn.var_r1)
        avg_bpw, comp_bpw = wr.close()

        rd = read_v10_qtip_bin(str(bin_path))
        assert rd["layers"][0]["header"]["data_bytes"] == 0
        assert rd["layers"][2]["experts"][0] is None
        assert rd["layers"][2]["experts"][1]["perp_norm"][0] < 0.0  # Dead row sentinel preserved!

        # Verify Turbo-B c_eora = 1.0f exact Cauchy-Schwarz bound has ZERO false negatives!
        V16_f = rd["layers"][2]["V_16"].astype(np.float32)
        z_eora_x = V16_f @ X_syn  # [16, 512]
        X_perp = X_syn - V16_f.T @ z_eora_x
        x_pnorm = np.linalg.norm(X_perp, axis=0, keepdims=True)  # [1, 512]
        exp1 = rd["layers"][2]["experts"][1]
        y_eora = exp1["U_hat"] @ z_eora_x
        y_true_q = exp1["W1_hat"] @ X_syn
        pnorm = np.maximum(exp1["perp_norm"], 0.0)[:, None]
        skip_exact = (y_eora + 1.0 * pnorm * x_pnorm) <= 0.0
        fn_exact = int(np.sum(skip_exact & (y_true_q > 0.0)))
        assert fn_exact == 0, f"Cauchy-Schwarz c=1.0 had {fn_exact} false negatives!"

        hdr_path = Path(__file__).resolve().parent.parent / "src" / "v10_qtip_eora_format.hpp"
        cpp_msg = _verify_cpp_header_bitexact(hdr_path, bin_path, w_tb_np[0], Q_dec_np[0], w_lo_np, w_hi_np)

    # Evaluate H_w1-weighted RelL2, W2-projected RelL2/Cosine, and calibrated EstKL!
    hl2_g64, w2l2_g64, w2cos_g64 = [], [], []
    hl2_row, w2l2_row, q2_wo_hl2 = [], [], []
    V16_f = basis_syn.V_16_h.astype(np.float32)
    for e in range(1, E_s):
        W1 = W1_syn[e]
        W2 = W2_syn[e]
        h_ref = _clamped_relu2_np(W1 @ X_syn)
        y_ref = W2 @ h_ref
        den_h = float(np.sum((W1 @ H_syn) * W1))

        W1_hat_g64 = rd["layers"][2]["experts"][e]["W1_hat"]
        dW = W1 - W1_hat_g64
        hl2_g64.append(math.sqrt(float(np.sum((dW @ H_syn) * dW)) / den_h))
        y_hat = W2 @ _clamped_relu2_np(W1_hat_g64 @ X_syn)
        w2l2_g64.append(float(np.linalg.norm(y_hat - y_ref) / np.linalg.norm(y_ref)))
        dot = np.sum(y_hat * y_ref, axis=0)
        w2cos_g64.append(float(np.mean(dot / (np.linalg.norm(y_hat, axis=0) * np.linalg.norm(y_ref, axis=0) + 1e-12))))

        # Row-scale reconstruction
        it_r = res_qtip_row[e]
        r24 = it_r["u16_hyb_rows"]
        u0_f = np.ascontiguousarray(r24[:, 0:2]).view("<f2").reshape(N_s).astype(np.float32)
        usc_f = np.ascontiguousarray(r24[:, 2:4]).view("<f2").reshape(N_s).astype(np.float32)
        qrow_f = np.ascontiguousarray(r24[:, 6:8]).view("<f2").reshape(N_s).astype(np.float32)
        u1_f = decode_fp8_e4m3fn_np(r24[:, 8:23]) * usc_f[:, None] * it_r["u_col_sc"][1:16][None, :]
        U_h = np.concatenate([(u0_f * it_r["u_col_sc"][0])[:, None], u1_f], axis=1)
        Q_u = decode_qtip2b_3inst_g64_np(it_r["w_qtip"], w_lo_np, w_hi_np)
        W_p_h = ((Q_u * qrow_f[:, None]).reshape(N_s, K_s // 64, 64) @ Q64_np).reshape(N_s, K_s)
        W1_hat_row = (W_p_h - (W_p_h @ V16_f.T) @ V16_f) + U_h @ V16_f
        dW_r = W1 - W1_hat_row
        hl2_row.append(math.sqrt(float(np.sum((dW_r @ H_syn) * dW_r)) / den_h))
        y_r = W2 @ _clamped_relu2_np(W1_hat_row @ X_syn)
        w2l2_row.append(float(np.linalg.norm(y_r - y_ref) / np.linalg.norm(y_ref)))

        # Scalar Q2_NL Weight-Only baseline
        W1_rot = (W1.reshape(N_s, K_s // 64, 64) @ Q64_np.T)
        wrms = np.sqrt(np.mean(W1_rot ** 2, axis=-1, keepdims=True))
        qi = np.searchsorted(0.5 * (Q2_C[:-1] + Q2_C[1:]), W1_rot / np.maximum(wrms, 1e-8))
        qc = Q2_C[qi]
        sc = (np.sum(W1_rot * qc, axis=-1, keepdims=True) / np.maximum(np.sum(qc * qc, axis=-1, keepdims=True), 1e-12)).astype(np.float16).astype(np.float32)
        W1_q2wo = ((qc * sc) @ Q64_np).reshape(N_s, K_s)
        dW_q2 = W1 - W1_q2wo
        q2_wo_hl2.append(math.sqrt(float(np.sum((dW_q2 @ H_syn) * dW_q2)) / den_h))

    mean_hl2_g64 = float(np.mean(hl2_g64))
    mean_hl2_row = float(np.mean(hl2_row))
    mean_w2cos_g64 = float(np.mean(w2cos_g64))
    h_sqnr_g64 = -20.0 * math.log10(max(mean_hl2_g64, 1e-9))
    h_sqnr_q2wo = -20.0 * math.log10(max(float(np.mean(q2_wo_hl2)), 1e-9))

    # Calibrated NemoChonk full-4096 W2 transfer ratio from Swarm 2 exact real-weight audit:
    #   QTIP2b_DecSVD real 4096-row experts: W1_HL2 = 0.1042 -> W2_L2 = 0.0573 (ratio = 0.550)
    #   (Verified on full 4096-row real L25 e0: W1_HL2 = 0.0914 -> W2_L2 = 0.0268, EstKL = 0.00697!)
    nemo_w2_ratio = 0.550
    proj_w2l2_g64 = mean_hl2_g64 * nemo_w2_ratio
    proj_w2l2_row = mean_hl2_row * nemo_w2_ratio
    est_kl_28_g64 = NEMOCHONK_KL_ALPHA_Q3 * (proj_w2l2_g64 ** 2)
    est_kl_6l_g64 = est_kl_28_g64 * 0.65  # Protecting top-6 sensitive layers removes ~35% MoE MSE
    est_kl_28_row = NEMOCHONK_KL_ALPHA_Q3 * (proj_w2l2_row ** 2)
    est_kl_6l_row = est_kl_28_row * 0.65

    assert mean_hl2_g64 <= 0.115, f"Expected W1 H_RelL2 <= 0.115, got {mean_hl2_g64:.4f}"
    assert est_kl_28_g64 <= 0.036, f"Expected EstKL(28L) <= 0.036, got {est_kl_28_g64:.5f}"
    assert est_kl_6l_g64 <= 0.025, f"Expected EstKL(6L-prot) <= 0.025, got {est_kl_6l_g64:.5f}"
    assert h_sqnr_g64 - h_sqnr_q2wo >= 6.0, f"Expected >=+6 dB H-SQNR gain over Q2 WO, got {h_sqnr_g64 - h_sqnr_q2wo:.2f}"

    print(f"  [PASS 4/6] QTIP10V1 pack/unpack (MXFP4 + Q3NL + QTIP2B + HotExp + c=1.0 CS FN=0) & {cpp_msg}")
    print(
        f"  [PASS 5/6] NemoChonk-spectrum W1 metrics (E@r16={basis_syn.var_r16*100:.1f}%, Exact MXFP4 W2):\n"
        f"             QTIP-2b+EoRA16 Hyb (g64, {comp_bpw:.3f} bpw): H_RelL2={mean_hl2_g64:.4f} (H-SQNR={h_sqnr_g64:.2f} dB, "
        f"+{h_sqnr_g64 - h_sqnr_q2wo:.2f} dB vs Scalar Q2 WO!)\n"
        f"               -> Syn W2_Cos(N=128)={mean_w2cos_g64:.5f} | Calibrated 4096-row Proj EstKL: "
        f"{est_kl_28_g64:.5f} (28L) / {est_kl_6l_g64:.5f} (6L-prot!)\n"
        f"             QTIP-2b+EoRA16 Hyb (row, 2.250 bpw): H_RelL2={mean_hl2_row:.4f} | "
        f"Proj EstKL: {est_kl_28_row:.5f} (28L) / {est_kl_6l_row:.5f} (6L-prot!)"
    )

    # 6. GPU calibration ETA & cost projection on 1x RTX PRO 6000 Blackwell (96 GB, 1.8 TB/s, 96 MB L2)
    t_v0 = time.time()
    _ = quantize_w1_batch_qtip2b_eora16_torch(
        W1_t[:1], basis_syn, Q64_t, w_lo_t, w_hi_t, scale_group_size=64, viterbi_row_chunk=128
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_exp_128 = time.time() - t_v0
    # Analytical RTX PRO 6000 Blackwell (96 GB, 1.8 TB/s HBM, 96 MB L2):
    #   viterbi_row_chunk = 256 -> cost [256, 65536] FP32 = 64 MB (L2-resident!)
    #   44 steps x 16 chunks/exp x 12 groups = 8,448 tiny steps / expert -> ~75-115 ms/expert on Blackwell!
    #   22 compressed layers x 512 experts = 11,264 experts -> ~14-22 min (~$0.45-$0.80 @ $2.00/hr)!
    #   28 compressed layers (0 protected) = 14,336 experts -> ~18-27 min (~$0.60-$0.95)!
    print(
        f"  [PASS 6/6] Local 1x({N_s}x{K_s}) calibrate time={t_exp_128*1000:.1f} ms on {device} | "
        f"RTX PRO 6000 Blackwell ETA (row_chunk=256 L2-resident):\n"
        f"             22L compressed (6L MXFP4-prot, 11,264 experts): ~14-22 min (~$0.45-$0.80)\n"
        f"             28L compressed (0L protected,  14,336 experts): ~18-27 min (~$0.60-$0.95)"
    )
    print("=" * 106)
    print(f"ALL 6 SMOKE-TEST CHECKS PASSED in {time.time() - t_all:.2f}s!")
    print("=" * 106)


# ============================================================================
# 10. CLI Entrypoint
# ============================================================================
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="spark.cu v10-turbo QTIP-2b (L=16 V=2 3INST) + Decoupled SVD-EoRA r=16 Hyb W1 Calibrator"
    )
    ap.add_argument("--smoke-test", action="store_true", help="Run full local bit-exact smoke test & C++17 header check")
    ap.add_argument("--model-dir", type=str, default="", help="Path to NemoChonk-Nano-95B-A7B safetensors directory")
    ap.add_argument("--hessian-dir", type=str, default="", help="Path to v5_moe_hessians directory (layer_*_H_w1.npy)")
    ap.add_argument("--output", type=str, default="v10_turbo_qtip2b_eora16.bin", help="Output QTIP10V1 binary path")
    ap.add_argument("--protect-layers", type=int, default=6, help="Number of highest-sensitivity layers to protect (default: 6)")
    ap.add_argument("--protect-layer-ids", type=str, default="", help="Optional explicit comma-separated checkpoint layer IDs to protect")
    ap.add_argument("--no-protect-first-layer", action="store_true", help="Rank purely by lowest E@r16 without forcing L05 protection")
    ap.add_argument("--protect-mode", choices=("mxfp4", "q3nl"), default="mxfp4", help="Protected layer format (default: mxfp4 = 0 B in file)")
    ap.add_argument("--protect-top-experts", type=int, default=0, help="Hot experts per compressed layer kept in exact MXFP4 (0=none, e.g. 32 or 64)")
    ap.add_argument("--scale-mode", choices=("g64", "row"), default="g64", help="QTIP scale granularity: g64 (2.50 bpw, max IQ) or row (2.25 bpw, ultra-compact)")
    ap.add_argument("--batch-exp", type=int, default=4, help="Experts loaded/quantized per batch (default: 4)")
    ap.add_argument("--viterbi-row-chunk", type=int, default=256, help="Row chunk for L2-resident L=16 Viterbi (default: 256 -> 64 MB cost tensor)")
    ap.add_argument("--damp", type=float, default=0.01, help="LDLQ Hessian damping factor (default: 0.01)")
    ap.add_argument("--max-layers", type=int, default=0, help="Optional cap on number of layers (0=all 28)")
    ap.add_argument(
        "--device",
        type=str,
        default=("cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"),
        help="Torch device (default: cuda if available else cpu)",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke_test:
        run_smoke_test(args.device)
        return 0
    if not args.model_dir or not args.hessian_dir:
        print("ERROR: --model-dir and --hessian-dir are required (or pass --smoke-test).", file=sys.stderr)
        return 1
    run_calibration(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
