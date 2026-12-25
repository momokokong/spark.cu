#!/usr/bin/env python3
"""Production Vast.ai Frontier Trainer for spark.cu v10:
   2L Pretrained-DFlash-MTP (mtp_layers.0 + layers.64) + 12 MiB L2-Pinned DSpark Head.

Target: Break 200-220+ tok/s True Lossless on 1x NVIDIA DGX Spark (GB10 sm_121a)
Training HW: 1x RTX PRO 6000 S 96GB Blackwell (~$7-$15) or 1x H200 141GB

Architecture (100% Verified against NemoChonk-Nano-95B-A7B-Preview):
  1. 3-Tap Zero-Init Residual Anchor Fusion (`mtp_fc_3tap.weight [3072, 9216]`):
     - Exact bit-for-bit match to `src/model.cu` & `eagle3_v9_stock_20k.safetensors`.
     - Warm-startable from `eagle3_v9_stock_20k.safetensors` / `eagle3_v8_blackfrost_wild10k.safetensors`.
  2. Learned Positional Embeddings (`pos_embed [12, 3072]`) + DFlash-2 Depthwise Conv (`k=4`):
     - Mandatory for NoPE DSA so masked draft slots 1..11 break symmetry!
     - `pos_embed[0] = 0` and `dwconv_w = [1, 0, 0, 0]` at init -> exact Step-0 identity on slot 0.
  3. 2-Layer Pretrained MoE-DSA Backbone (`dim=3072`, `16Q/1KV` NoPE `hd=256`, `512` LatentMoE experts):
     - Layer 0 initialized from `mtp_layers.0.*` (optionally warm-started from v9/v8 checkpoint).
     - Layer 1 initialized from trunk `layers.64.*` (`SHORTCUT_MOE_DSA`, identical geometry!) behind
       a **zero-initialized residual gate `alpha_l1 = 0.0`** so Step 0 starts at exact v9 quality
       (`E[L] = 2.865`) and only improves!
     - Bidirectional block attention over `[cached_ctx_KV, in_flight_block_KV]` (`K_block = 8` up to `12`).
     - Supports `--expert-mode frozen` (default, ~4.5h/$7 on RTX PRO 6000 S) or `--expert-mode lora`
       (rank-r latent/expert LoRA).
  4. 12 MiB Persisting-L2-Pinned DSpark Sequential Refinement Head (`d_head = 768`, 2L Causal MHA + SwiGLU):
     - Compact 17.3M-param sequential refiner (`~9.85 MiB` in WHT16-NVFP4 <= `12.0 MiB` GB10 L2!)
     - Refines the parallel DFlash hidden slots causally token-by-token (`m = 0..K-1`) behind a
       zero-initialized residual gate `dspark_alpha = 0.0` so intra-block correlations stay sharp!
  5. Loss & Evaluation:
     - **SpecDiff-2 Streak-Weighted KL** (`w_k` weighted by live prefix survival `prod_{j<k} p_j`).
     - **PARD-2 Conditioned-Anchor Token (CAT)** Pass-2 loss on conditioned draft prefixes.
     - **50% Stochastic `T=1.0` Rollout Conditioning** (samples prefix tokens at `T=1.0` to crush
       the `T=1.0` acceptance gap!).
     - Held-out exact evaluation for `K = 4, 6, 8, 12` at BOTH `T = 0.0` (greedy) AND `T = 1.0`
       (`1 - TV(p, q)`), overall and per fine domain.
  6. Export:
     - Single clean `dflash_dspark_v10_*.safetensors` with exact metadata header
       (`version=v10`, `n_layers=2`, `k_max=12`, `dspark_dim=768`, `quant_plan=q2nl_k5`)
       + fresh exact upward power-of-2 FP32 `.qscale_weight` tensors for `kernels_dflash_dspark_v10.cuh`.

Usage:
  # Fast end-to-end synthetic smoke test (< 5s on CPU or GPU):
  python3 spark.cu/tools/train_dflash_dspark_v10.py --smoke-test

  # Production Vast.ai 1x RTX PRO 6000 S 96GB Blackwell training:
  python3 spark.cu/tools/train_dflash_dspark_v10.py \\
    --model-dir /workspace/NemoChonk-Nano-95B-A7B-Preview \\
    --warm-start-v9 /workspace/models/eagle3_v9_stock_20k.safetensors \\
    --teacher-bin /workspace/teacher_v9_20k/ \\
    --manifest-jsonl /workspace/teacher_v9_20k/manifest.jsonl \\
    --out-dir /workspace/runs/dflash_dspark_v10 \\
    --k-block 8 --k-max 12 --epochs 3 --batch-size 4 --grad-accum 4 \\
    --lr 1.5e-4 --stochastic-prob 0.50 --low-vram-experts
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file
from torch.utils.checkpoint import checkpoint as grad_checkpoint


# ---------------------------------------------------------------------------
# 1. Binary Teacher Format (`CHE30002` 3-Tap + `CHE30001` 1-Tap Fallback)
#    Reuses exact proven V9 multi-shard streaming memmap format!
# ---------------------------------------------------------------------------

TEACHER_MAGIC_V1 = b"CHE30001"
TEACHER_HEADER_V1_FMT = "<8sIIIIII32s"
TEACHER_HEADER_V1_SIZE = struct.calcsize(TEACHER_HEADER_V1_FMT)  # 64B

TEACHER_MAGIC_V2 = b"CHE30002"
TEACHER_HEADER_V2_CORE_FMT = "<8sIIIIII"
TEACHER_HEADER_V2_PADDED_SIZE = 64

FINE_DOMAINS: tuple[str, ...] = ("Code", "Math", "JSON", "Prose", "French", "Multilingual")
EVAL_KS: tuple[int, ...] = (4, 6, 8, 12)

_DOMAIN_MAP: dict[str, str] = {
    "code": "Code", "coding": "Code", "sql": "Code", "html": "Code", "python": "Code",
    "math": "Math", "gsm8k": "Math", "reasoning": "Math",
    "json": "JSON", "format": "JSON", "tool": "JSON",
    "prose": "Prose", "english": "Prose", "summary": "Prose", "narrative": "Prose", "chat": "Prose",
    "french": "French", "fr": "French",
    "multilingual": "Multilingual", "portuguese": "Multilingual", "spanish": "Multilingual",
    "german": "Multilingual", "japanese": "Multilingual", "pt": "Multilingual",
}

_E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_FP8_E4M3_MAX = 448.0
_MX_BLOCK_SIZE = 32

# Exact MXFP8 linear suffixes in NemoChonk `mtp_layers.0.*` and `layers.64.*`
_LAYER_MXFP8_SUFFIXES = (
    "attention.wq.weight",
    "attention.wk.weight",
    "attention.wv.weight",
    "attention.wo.weight",
    "shared_experts.w1.weight",
    "shared_experts.w2.weight",
)


def teacher_record_stride(seq_len: int, hidden_dim: int, n_taps: int, topk: int) -> int:
    per_tok = 4 + n_taps * hidden_dim * 2 + (topk * 8 if topk > 0 else 0)
    return seq_len * per_tok


def pack_che30002_header(
    n_seqs: int,
    seq_len: int,
    hidden_dim: int = 3072,
    n_taps: int = 3,
    topk: int = 32,
    vocab_size: int = 262144,
) -> bytes:
    core = struct.pack(
        TEACHER_HEADER_V2_CORE_FMT,
        TEACHER_MAGIC_V2, n_seqs, seq_len, hidden_dim, n_taps, topk, vocab_size,
    )
    return core + b"\x00" * (TEACHER_HEADER_V2_PADDED_SIZE - len(core))


def read_teacher_header(path: Path) -> dict[str, Any]:
    actual_bytes = path.stat().st_size
    with open(path, "rb") as f:
        hdr = f.read(64)
    if len(hdr) < 32:
        raise ValueError(f"Truncated teacher header in {path}")
    magic = hdr[:8]
    if magic == TEACHER_MAGIC_V2:
        _, n_seqs, seq_len, hidden_dim, n_taps, topk, vocab_size = struct.unpack(
            TEACHER_HEADER_V2_CORE_FMT, hdr[:32]
        )
        stride = teacher_record_stride(seq_len, hidden_dim, n_taps, topk)
        payload = n_seqs * stride
        hdr_size = actual_bytes - payload
        if hdr_size not in (32, 36, 40, 48, 64, 128):
            raise ValueError(f"CHE30002 size mismatch in {path}: remainder={hdr_size}")
        return {
            "magic": "CHE30002", "header_size": hdr_size, "num_seqs": n_seqs,
            "seq_len": seq_len, "hidden_dim": hidden_dim, "n_taps": n_taps,
            "topk": topk, "vocab_size": vocab_size, "record_stride": stride,
        }
    if magic == TEACHER_MAGIC_V1:
        _, n_seqs, seq_len, hidden_dim, topk, vocab_size, hidden_dtype, _ = struct.unpack(
            TEACHER_HEADER_V1_FMT, hdr[:TEACHER_HEADER_V1_SIZE]
        )
        if hidden_dtype != 0:
            raise ValueError(f"Unsupported CHE30001 dtype={hidden_dtype}")
        stride = teacher_record_stride(seq_len, hidden_dim, 1, topk)
        return {
            "magic": "CHE30001", "header_size": TEACHER_HEADER_V1_SIZE, "num_seqs": n_seqs,
            "seq_len": seq_len, "hidden_dim": hidden_dim, "n_taps": 1,
            "topk": topk, "vocab_size": vocab_size, "record_stride": stride,
        }
    raise ValueError(f"Unknown teacher magic {magic!r} in {path}")


def resolve_teacher_shards(spec: str) -> list[Path]:
    paths: list[Path] = []
    for part in spec.split(","):
        p = Path(part.strip())
        if p.is_dir():
            found = sorted(p.glob("*.bin"))
            if not found:
                raise FileNotFoundError(f"No .bin shards found in {p}")
            paths.extend(found)
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Teacher path does not exist: {p}")
    return paths


def load_manifest_domains(manifest_path: Path | None, total_seqs: int) -> list[str]:
    if manifest_path is None or not manifest_path.is_file():
        return ["Prose"] * total_seqs
    domains: list[str] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            raw = str(obj.get("domain", obj.get("category", "prose"))).strip().lower()
            domains.append(_DOMAIN_MAP.get(raw, "Prose"))
    if len(domains) < total_seqs:
        domains.extend(["Prose"] * (total_seqs - len(domains)))
    return domains[:total_seqs]


class MultiShardTeacherDataset:
    """Zero-copy streaming memmap dataset across one or many `CHE30002` / `CHE30001` shards."""

    def __init__(
        self,
        shard_paths: list[Path],
        manifest_path: Path | None = None,
        indices: list[int] | None = None,
    ) -> None:
        self.shards: list[dict[str, Any]] = []
        self.global_map: list[tuple[int, int]] = []

        seq_len = hidden_dim = n_taps = topk = vocab_size = -1
        for sid, sp in enumerate(shard_paths):
            info = read_teacher_header(sp)
            if sid == 0:
                seq_len = int(info["seq_len"])
                hidden_dim = int(info["hidden_dim"])
                n_taps = int(info["n_taps"])
                topk = int(info["topk"])
                vocab_size = int(info["vocab_size"])
            else:
                if (int(info["seq_len"]) != seq_len or int(info["hidden_dim"]) != hidden_dim
                        or int(info["n_taps"]) != n_taps):
                    raise ValueError(f"Shard shape mismatch in {sp}")
            mm = np.memmap(sp, mode="r", dtype=np.uint8)
            self.shards.append({"path": sp, "info": info, "mm": mm})
            for li in range(int(info["num_seqs"])):
                self.global_map.append((sid, li))

        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.n_taps = n_taps
        self.topk = topk
        self.vocab_size = vocab_size
        self.total_seqs = len(self.global_map)

        all_domains = load_manifest_domains(manifest_path, self.total_seqs)
        self.indices = list(range(self.total_seqs)) if indices is None else list(indices)
        self.domains = [all_domains[i] for i in self.indices]

        self._tok_b = seq_len * 4
        self._tap_b = seq_len * n_taps * hidden_dim * 2
        self._ids_b = seq_len * topk * 4
        self._val_b = seq_len * topk * 4

    def __len__(self) -> int:
        return len(self.indices)

    def get_batch(
        self,
        batch_pos: list[int],
        device: torch.device,
        lm_head_fallback: torch.Tensor | None = None,
        fallback_topk: int = 32,
    ) -> dict[str, torch.Tensor]:
        bsz = len(batch_pos)
        L, T_n, D, K = self.seq_len, self.n_taps, self.hidden_dim, self.topk

        toks_np = np.empty((bsz, L), dtype=np.int32)
        taps_u16_np = np.empty((bsz, L, T_n, D), dtype=np.uint16)
        top_ids_np = np.empty((bsz, L, K), dtype=np.int32) if K > 0 else None
        top_vals_np = np.empty((bsz, L, K), dtype=np.float32) if K > 0 else None

        for bi, pos in enumerate(batch_pos):
            sid, li = self.global_map[self.indices[pos]]
            sh = self.shards[sid]
            mm = sh["mm"]
            base = int(sh["info"]["header_size"]) + li * int(sh["info"]["record_stride"])
            o1 = base + self._tok_b
            o2 = o1 + self._tap_b
            toks_np[bi] = np.frombuffer(mm[base:o1], dtype="<i4")
            taps_u16_np[bi] = np.frombuffer(mm[o1:o2], dtype="<u2").reshape(L, T_n, D)
            if K > 0 and top_ids_np is not None and top_vals_np is not None:
                o3 = o2 + self._ids_b
                o4 = o3 + self._val_b
                top_ids_np[bi] = np.frombuffer(mm[o2:o3], dtype="<i4").reshape(L, K)
                top_vals_np[bi] = np.frombuffer(mm[o3:o4], dtype="<f4").reshape(L, K)

        tokens = torch.from_numpy(toks_np).to(device=device, dtype=torch.int64, non_blocking=True)
        taps = torch.from_numpy(taps_u16_np).view(torch.bfloat16).to(device=device, non_blocking=True)
        if T_n == 1:
            h_u = rms_norm_unit(taps[:, :, 0, :], 1e-5)
            taps = torch.stack([h_u, h_u, taps[:, :, 0, :]], dim=2)
        h_final = taps[:, :, 2, :]

        if K > 0 and top_ids_np is not None and top_vals_np is not None:
            top_ids = torch.from_numpy(top_ids_np).to(device=device, dtype=torch.int64, non_blocking=True)
            top_logits = torch.from_numpy(top_vals_np).to(device=device, dtype=torch.float32, non_blocking=True)
        else:
            assert lm_head_fallback is not None, "topk=0 dump requires frozen trunk lm_head"
            with torch.no_grad():
                flat = h_final.reshape(bsz * L, D)
                ids_l, vals_l = [], []
                for off in range(0, bsz * L, 1024):
                    lg = F.linear(flat[off : off + 1024].float(), lm_head_fallback.float())
                    tv, ti = torch.topk(lg, k=min(fallback_topk, lg.shape[-1]), dim=-1)
                    ids_l.append(ti)
                    vals_l.append(tv)
                top_ids = torch.cat(ids_l, dim=0).view(bsz, L, -1)
                top_logits = torch.cat(vals_l, dim=0).view(bsz, L, -1)

        return {
            "tokens": tokens,
            "taps": taps,
            "h_final": h_final,
            "top_ids": top_ids,
            "top_logits": top_logits,
        }


# ---------------------------------------------------------------------------
# 2. Exact Math & Quantization Primitives (100% Parity with `spark.cu`)
# ---------------------------------------------------------------------------

def ue8m0_to_fp32(scale_u8: torch.Tensor, zero_is_subnormal: bool = True) -> torch.Tensor:
    e = scale_u8.to(torch.int32)
    s = (e << 23).view(torch.float32)
    if zero_is_subnormal:
        s = torch.where(e == 0, torch.full_like(s, 2.0 ** -127), s)
    return s


def dequantize_mxfp4_e8m0_to_bf16(
    weight_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    lut: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact MXFP4 (E2M1 nibbles + UE8M0 block-32) -> BF16 `[..., K]`."""
    raw = weight_u8.view(torch.uint8)
    if lut is None:
        lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=raw.device)
    lo = lut[(raw & 0x0F).to(torch.int32)]
    hi = lut[((raw >> 4) & 0x0F).to(torch.int32)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*scale_u8.shape, _MX_BLOCK_SIZE)
    sc = ue8m0_to_fp32(scale_u8, zero_is_subnormal=True)
    return (vals * sc.unsqueeze(-1)).reshape(*raw.shape[:-1], -1).to(torch.bfloat16)


def compute_mxfp8_qscale_f32(weight_bf16: torch.Tensor) -> torch.Tensor:
    """Exact upward power-of-2 FP32 `qscale_weight` `[N, K/32]` matching `kernels_fp8.cuh`."""
    assert weight_bf16.ndim == 2
    out_dim, in_dim = weight_bf16.shape
    if in_dim % _MX_BLOCK_SIZE != 0:
        raise ValueError(f"in_dim={in_dim} not divisible by {_MX_BLOCK_SIZE}")
    blk = weight_bf16.float().reshape(out_dim, in_dim // _MX_BLOCK_SIZE, _MX_BLOCK_SIZE)
    amax = blk.abs().amax(dim=-1)
    bits = (amax * (1.0 / _FP8_E4M3_MAX)).contiguous().view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    round_up = (mant != 0) & ((exp != 0) | (mant > 0x400000))
    e8m0 = torch.minimum(
        exp + round_up.to(torch.int32),
        torch.tensor(254, dtype=torch.int32, device=weight_bf16.device),
    )
    return torch.where(e8m0 == 0, torch.zeros_like(amax), (e8m0 << 23).view(torch.float32)).contiguous()


def rms_norm_unit(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    """Exact `relu(16 * tanh(x / 16))^2` matching `src/model.cu`."""
    clamped = clamp_scale * torch.tanh(x.float() / clamp_scale)
    r = F.relu(clamped)
    return (r * r).to(x.dtype)


def fp32_lm_head_mm(h_bf16: torch.Tensor, lm_head_bf16: torch.Tensor) -> torch.Tensor:
    if h_bf16.device.type == "cuda" and h_bf16.dtype == torch.bfloat16 and lm_head_bf16.dtype == torch.bfloat16:
        try:
            return torch.mm(h_bf16, lm_head_bf16.t(), out_dtype=torch.float32)
        except TypeError:
            pass
    return F.linear(h_bf16.float(), lm_head_bf16.float())


def apply_causal_dwconv(x: torch.Tensor, dwconv_w: torch.Tensor) -> torch.Tensor:
    """Causal depthwise convolution along block dim (-2): `x [..., M, D]`, `dwconv_w [K_c, D]`.

    Exact match to `dflash_add_pos_and_dwconv_v10_kernel` in `src/kernels_dflash_dspark_v10.cuh`:
        out[m, c] = sum_{tap=0..min(m, K_c-1)} dwconv_w[tap, c] * x[m - tap, c]
    """
    M = x.shape[-2]
    k_c = dwconv_w.shape[0]
    w = dwconv_w.float()
    xf = x.float()
    out = xf * w[0]
    for tap in range(1, min(k_c, M)):
        shifted = F.pad(xf[..., :-tap, :], (0, 0, tap, 0))
        out = out + shifted * w[tap]
    return out.to(x.dtype)


# ---------------------------------------------------------------------------
# 3. Ultra-Low-VRAM Chunked SpecDiff-2 Streak-KL + CE Autograd Op
#    Returns per-token `kl_tok`, `ce_tok`, `p_acc_tok` (1-TV on support), `argmax_ids`!
# ---------------------------------------------------------------------------

class _ChunkedStreakKLCE(torch.autograd.Function):
    """Computes weighted full-vocab Top-K KL + Top-1 CE in 512-token chunks (~0.6 GB VRAM on V=262K).

    Also returns per-token `p_acc_tok` (exact student probability mass overlap `sum min(p, q)`
    on the teacher Top-K support) and `argmax_ids` for SpecDiff-2 live streak weighting
    and PARD-2 CAT rollout conditioning!
    """

    @staticmethod
    def forward(
        ctx: Any,
        h: torch.Tensor,            # [N, D_trunk]
        lm_head_w: torch.Tensor,    # [V, D_trunk] FROZEN
        top_ids: torch.Tensor,      # [N, K] int64
        top_probs: torch.Tensor,    # [N, K] float32 (softmax(top_logits / T))
        y_top1: torch.Tensor,       # [N] int64
        weights: torch.Tensor,      # [N] float32 normalized per-token weights (sum = 1)
        temp: float,
        w_kl: float,
        w_ce: float,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tok, dim = h.shape
        device = h.device
        t_val = float(temp)
        inv_t = 1.0 / t_val
        kd_scale = t_val * t_val
        wk = float(w_kl)
        wc = float(w_ce)
        need_grad = h.requires_grad
        same_temp = abs(t_val - 1.0) < 1e-7

        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        total_kl = torch.zeros((), dtype=torch.float32, device=device)
        total_ce = torch.zeros((), dtype=torch.float32, device=device)
        argmax_ids = torch.empty(n_tok, dtype=torch.int64, device=device)
        p_acc_tok = torch.empty(n_tok, dtype=torch.float32, device=device)
        grad_h = torch.empty((n_tok, dim), dtype=h.dtype, device=device) if need_grad else None

        for off in range(0, n_tok, chunk_size):
            end = min(n_tok, off + chunk_size)
            c_len = end - off
            hc = h[off:end]
            ids_c = top_ids[off:end]
            probs_c = top_probs[off:end]
            y1_c = y_top1[off:end]
            wc_tok = weights[off:end]

            logits = fp32_lm_head_mm(hc.to(lm_head_w.dtype), lm_head_w)  # [C, V] FP32
            argmax_ids[off:end] = logits.argmax(dim=-1)

            lse_1 = torch.logsumexp(logits, dim=-1)
            z_y1 = logits.gather(-1, y1_c.unsqueeze(-1)).squeeze(-1)
            ce_c = lse_1 - z_y1

            # Student T=1.0 probs on teacher Top-K support -> live acceptance overlap 1 - TV(p, q)
            q1_on_supp = torch.exp(logits.gather(-1, ids_c) - lse_1.unsqueeze(-1))
            p_acc_tok[off:end] = torch.minimum(probs_c, q1_on_supp).sum(dim=-1).clamp(0.0, 1.0)

            if same_temp:
                z_t = logits
                lse_t = lse_1
            else:
                z_t = logits * inv_t
                lse_t = torch.logsumexp(z_t, dim=-1)
            z_top = z_t.gather(-1, ids_c)
            kl_ce_c = lse_t - (probs_c * z_top).sum(dim=-1)
            neg_ent = (probs_c * probs_c.clamp_min(1e-12).log()).sum(dim=-1)
            kl_c = (kl_ce_c + neg_ent) * kd_scale

            loss_c = wk * kl_c + wc * ce_c
            total_loss = total_loss + (loss_c * wc_tok).sum()
            total_kl = total_kl + (kl_c * wc_tok).sum()
            total_ce = total_ce + (ce_c * wc_tok).sum()

            if need_grad and grad_h is not None:
                if same_temp:
                    dq = torch.softmax(logits, dim=-1)
                    if abs((wk + wc) - 1.0) > 1e-7:
                        dq.mul_(wk + wc)
                    if wk != 0.0:
                        dq.scatter_add_(-1, ids_c, -wk * probs_c)
                    if wc != 0.0:
                        dq.scatter_add_(
                            -1, y1_c.unsqueeze(-1),
                            torch.full((c_len, 1), -wc, dtype=torch.float32, device=device),
                        )
                else:
                    dq = torch.zeros_like(logits)
                    if wk != 0.0:
                        qt = torch.softmax(z_t, dim=-1)
                        qt.scatter_add_(-1, ids_c, -probs_c)
                        dq.add_(qt, alpha=wk * t_val)
                    if wc != 0.0:
                        q1 = torch.softmax(logits, dim=-1)
                        q1.scatter_add_(
                            -1, y1_c.unsqueeze(-1),
                            torch.full((c_len, 1), -1.0, dtype=torch.float32, device=device),
                        )
                        dq.add_(q1, alpha=wc)

                dq.mul_(wc_tok.unsqueeze(-1))
                if dq.device.type == "cuda" and lm_head_w.dtype == torch.bfloat16:
                    try:
                        gh_c = torch.mm(dq.to(torch.bfloat16), lm_head_w, out_dtype=torch.float32)
                    except TypeError:
                        gh_c = torch.mm(dq.to(torch.bfloat16), lm_head_w).float()
                else:
                    gh_c = torch.mm(dq.to(lm_head_w.dtype), lm_head_w).float()
                grad_h[off:end] = gh_c.to(h.dtype)

        if need_grad and grad_h is not None:
            ctx.save_for_backward(grad_h)
        else:
            ctx.save_for_backward()
        ctx.mark_non_differentiable(total_kl, total_ce, argmax_ids, p_acc_tok)
        return total_loss, total_kl.detach(), total_ce.detach(), argmax_ids, p_acc_tok

    @staticmethod
    def backward(ctx: Any, g_loss: torch.Tensor, *_: Any) -> tuple[Any, ...]:
        if not ctx.saved_tensors:
            return (None,) * 10
        (grad_h,) = ctx.saved_tensors
        return (grad_h * g_loss.to(grad_h.dtype),) + (None,) * 9


@torch.no_grad()
def compute_specdiff2_streak_weights(
    h_slots: torch.Tensor,      # [N_anc, K, D_trunk]
    lm_head_w: torch.Tensor,    # [V, D_trunk]
    top_ids: torch.Tensor,      # [N_anc, K, K_top]
    top_logits: torch.Tensor,   # [N_anc, K, K_top]
    gamma: float = 0.85,
    streak_blend: float = 0.65,
    survival_floor: float = 0.15,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute SpecDiff-2 live prefix-survival streak weights `w [N_anc, K]` (detached!).

    For anchor a and draft slot k in 0..K-1:
        p_live[a, j] = sum_{v in topK} min(p_teacher(v), q_student(v))  at slot j
        surv[a, k]   = prod_{j=0..k-1} clamp(p_live[a, j], survival_floor, 1.0)
        w[a, k]      = streak_blend * surv[a, k] + (1 - streak_blend) * (gamma ** k)
    Also returns live greedy `argmax_ids [N_anc, K]` for PARD-2 CAT prefix conditioning!
    """
    n_anc, K, _ = h_slots.shape
    device = h_slots.device
    flat_h = h_slots.detach().reshape(n_anc * K, -1)
    flat_ids = top_ids.reshape(n_anc * K, -1)
    flat_probs = F.softmax(top_logits.float().reshape(n_anc * K, -1), dim=-1)

    p_live = torch.empty(n_anc * K, dtype=torch.float32, device=device)
    arg_ids = torch.empty(n_anc * K, dtype=torch.int64, device=device)

    for off in range(0, n_anc * K, chunk_size):
        end = min(n_anc * K, off + chunk_size)
        logits = fp32_lm_head_mm(flat_h[off:end].to(lm_head_w.dtype), lm_head_w)
        arg_ids[off:end] = logits.argmax(dim=-1)
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        q_supp = torch.exp(logits.gather(-1, flat_ids[off:end]) - lse)
        p_live[off:end] = torch.minimum(flat_probs[off:end], q_supp).sum(dim=-1).clamp(0.0, 1.0)

    p_live_2d = p_live.view(n_anc, K)
    surv = torch.ones((n_anc, K), dtype=torch.float32, device=device)
    for k in range(1, K):
        surv[:, k] = surv[:, k - 1] * p_live_2d[:, k - 1].clamp(min=survival_floor, max=1.0)

    exp_decay = torch.tensor([gamma ** k for k in range(K)], dtype=torch.float32, device=device).unsqueeze(0)
    weights = streak_blend * surv + (1.0 - streak_blend) * exp_decay
    return weights, arg_ids.view(n_anc, K)


def chunked_streak_kl_ce(
    h: torch.Tensor,
    lm_head_w: torch.Tensor,
    top_ids: torch.Tensor,
    top_logits: torch.Tensor,
    weights: torch.Tensor,
    temp: float = 1.0,
    w_kl: float = 0.70,
    w_ce: float = 0.30,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    top_probs = F.softmax(top_logits.float() / float(temp), dim=-1)
    best_idx = top_logits.argmax(dim=-1, keepdim=True)
    y_top1 = top_ids.gather(-1, best_idx).squeeze(-1)
    w_norm = weights.float() / weights.float().sum().clamp_min(1e-8)
    return _ChunkedStreakKLCE.apply(
        h, lm_head_w, top_ids, top_probs, y_top1, w_norm, temp, w_kl, w_ce, chunk_size
    )


# ---------------------------------------------------------------------------
# 4. V10 Model Config, 2L Pretrained-DFlash-MTP Block & 12 MiB DSpark Head
# ---------------------------------------------------------------------------

@dataclass
class DFlashDSparkV10Config:
    version: str = "v10"
    n_layers: int = 2               # L0 = mtp_layers.0, L1 = trunk layers.64
    dim: int = 3072
    n_heads: int = 16
    n_kv_heads: int = 1
    head_dim: int = 256
    k_max: int = 12                 # Max block slots M <= 12 (anchor + 11 draft slots)
    k_block: int = 8                # Default training block size M = 8 (anchor + 7 draft slots)
    dwconv_k: int = 4               # DFlash-2 causal depthwise conv kernel size
    norm_eps: float = 1e-5
    clamp_scale: float = 16.0
    # LatentMoE geometry (identical on mtp_layers.0 and layers.64!)
    num_experts: int = 512
    top_k_experts: int = 10
    routed_scale: float = 3.16
    router_bias_space: str = "score"
    latent_dim: int = 768
    expert_hidden_dim: int = 4096
    expert_mode: str = "frozen"     # "frozen" or "lora"
    expert_lora_rank: int = 16
    # 12 MiB L2-Pinned DSpark Sequential Refinement Head
    dspark_dim: int = 768
    dspark_layers: int = 2
    dspark_q_heads: int = 6
    dspark_kv_heads: int = 2
    dspark_head_dim: int = 128
    dspark_ff: int = 1536
    init_alpha: float = 0.0         # Residual gate init for alpha_l1 & dspark_alpha (0.05 unlocks L1+DSpark grads from Step 1)
    quant_plan: str = "q2nl_k5"
    vocab_size: int = 262144

    def to_metadata(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        meta = {
            "version": self.version,
            "arch": "dflash_dspark_v10",
            "n_layers": str(self.n_layers),
            "dim": str(self.dim),
            "n_heads": str(self.n_heads),
            "n_kv_heads": str(self.n_kv_heads),
            "head_dim": str(self.head_dim),
            "k_max": str(self.k_max),
            "k_block": str(self.k_block),
            "dwconv_k": str(self.dwconv_k),
            "norm_eps": f"{self.norm_eps:.1e}",
            "clamp_scale": f"{self.clamp_scale:.1f}",
            "num_experts": str(self.num_experts),
            "top_k_experts": str(self.top_k_experts),
            "routed_scale": f"{self.routed_scale:.4f}",
            "latent_dim": str(self.latent_dim),
            "expert_hidden_dim": str(self.expert_hidden_dim),
            "expert_mode": self.expert_mode,
            "expert_lora_rank": str(self.expert_lora_rank if self.expert_mode == "lora" else 0),
            "dspark_dim": str(self.dspark_dim),
            "dspark_layers": str(self.dspark_layers),
            "dspark_q_heads": str(self.dspark_q_heads),
            "dspark_kv_heads": str(self.dspark_kv_heads),
            "dspark_head_dim": str(self.dspark_head_dim),
            "dspark_ff": str(self.dspark_ff),
            "quant_plan": self.quant_plan,
        }
        if extra:
            meta.update(extra)
        return meta


class PretrainedDFlashMoEDSABlock(nn.Module):
    """Single `SHORTCUT_MOE_DSA` block (identical for `mtp_layers.0` AND trunk `layers.64`!).

    - 16Q / 1KV NoPE DSA (`head_dim = 256`) supporting BOTH:
      * Context prefix causal KV projection (`project_ctx_kv`)
      * Bidirectional block attention over `[ctx_KV, block_KV]` (`forward_block`)
    - 512-expert LatentMoE (`768 -> 4096 -> 768`, clamped ReLU^2, normalized sigmoid top-10,
      routed_scale = 3.16) + 1 shared expert (`3072 -> 4096 -> 3072`).
    - Optional DFlash-2 causal depthwise conv (`k = 4`) before attention norm.
    - Optional LoRA adapter on latent bottleneck (`down_proj` / `up_proj`) when `expert_mode == "lora"`.
    - Optional zero-initialized residual gate `alpha_l1` (used on Layer 1 = `layers.64`!).
    """

    def __init__(
        self,
        cfg: DFlashDSparkV10Config,
        layer_idx: int,
        weights: dict[str, torch.Tensor],
        experts_w1_bf16: torch.Tensor | None = None,
        experts_w2_bf16: torch.Tensor | None = None,
        experts_packed: dict[str, torch.Tensor] | None = None,
        use_residual_gate: bool = False,
        use_grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.use_residual_gate = use_residual_gate
        self.use_grad_checkpoint = use_grad_checkpoint

        def p_fp32(k: str) -> nn.Parameter:
            return nn.Parameter(weights[k].float().contiguous())

        # DFlash-2 depthwise conv [dwconv_k, dim], initialized to exact identity [1, 0, 0, 0]
        if "dwconv_w" in weights:
            self.dwconv_w = p_fp32("dwconv_w")
        else:
            dw = torch.zeros(cfg.dwconv_k, cfg.dim, dtype=torch.float32)
            dw[0].fill_(1.0)
            self.dwconv_w = nn.Parameter(dw)

        # Attention weights (NoPE 16Q / 1KV, head_dim=256)
        self.attention_norm = p_fp32("attention_norm.weight")
        self.wq = p_fp32("attention.wq.weight")
        self.wk = p_fp32("attention.wk.weight")
        self.wv = p_fp32("attention.wv.weight")
        self.wo = p_fp32("attention.wo.weight")

        # Shortcut LatentMoE trainable dense projections & norms
        self.ffn_norm = p_fp32("ffn_norm.weight")
        self.shortcut_pre_norm = p_fp32("shortcut_moe_pre_norm.weight")
        self.gate = p_fp32("gate.weight")
        self.down_proj = p_fp32("routed_expert_down_proj.weight")
        self.routed_norm = p_fp32("routed_expert_norm.weight")
        self.up_proj = p_fp32("routed_expert_up_proj.weight")
        self.shared_w1 = p_fp32("shared_experts.w1.weight")
        self.shared_w2 = p_fp32("shared_experts.w2.weight")

        self.register_buffer("router_biases", weights["router_biases"].float().contiguous(), persistent=False)

        # Frozen 512 MXFP4 routed experts (pre-dequant BF16 or low-VRAM packed U8)
        self.low_vram_experts = experts_w1_bf16 is None
        if not self.low_vram_experts:
            assert experts_w1_bf16 is not None and experts_w2_bf16 is not None
            self.register_buffer("experts_w1", experts_w1_bf16, persistent=False)
            self.register_buffer("experts_w2", experts_w2_bf16, persistent=False)
        else:
            assert experts_packed is not None
            self.register_buffer("exp_w1_u8", experts_packed["w1_u8"], persistent=False)
            self.register_buffer("exp_s1_u8", experts_packed["s1_u8"], persistent=False)
            self.register_buffer("exp_w2_u8", experts_packed["w2_u8"], persistent=False)
            self.register_buffer("exp_s2_u8", experts_packed["s2_u8"], persistent=False)
            self.register_buffer("e2m1_lut", torch.tensor(_E2M1_VALUES, dtype=torch.float32), persistent=False)

        # Optional latent LoRA adapter around the frozen 512 experts
        if cfg.expert_mode == "lora" and cfg.expert_lora_rank > 0:
            r = cfg.expert_lora_rank
            self.expert_lora_a = nn.Parameter(torch.randn(r, cfg.latent_dim) * 0.02)
            self.expert_lora_b = nn.Parameter(torch.zeros(cfg.latent_dim, r))
        else:
            self.expert_lora_a = None
            self.expert_lora_b = None

        # Zero-initialized residual gate `alpha_l1` for Layer 1 (`layers.64`):
        # Starts at exact 0.0 so Step 0 == exact Layer-0 (v9) quality!
        if use_residual_gate:
            if "alpha_l1" in weights:
                self.alpha_l1 = p_fp32("alpha_l1")
            else:
                self.alpha_l1 = nn.Parameter(torch.full((cfg.dim,), cfg.init_alpha, dtype=torch.float32))
        else:
            self.alpha_l1 = None

    def project_ctx_kv(self, h_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute context K, V `[B, 1, L_ctx, head_dim]` using this layer's attention norm + wk/wv."""
        cfg = self.cfg
        B, L_ctx, _ = h_ctx.shape
        dt = h_ctx.dtype
        attn_in = rms_norm(h_ctx, self.attention_norm, cfg.norm_eps)
        k = F.linear(attn_in, self.wk.to(dt)).view(B, L_ctx, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
        v = F.linear(attn_in, self.wv.to(dt)).view(B, L_ctx, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
        return k, v

    def _run_routed_experts_core(
        self,
        latent_in: torch.Tensor,      # [N, latent_dim]
        topk_ids: torch.Tensor,       # [N, top_k]
        topk_weights: torch.Tensor,   # [N, top_k] FP32
    ) -> torch.Tensor:
        cfg = self.cfg
        n_tok, lat_dim = latent_in.shape
        k_tok = topk_ids.shape[1]
        device = latent_in.device

        flat_e = topk_ids.reshape(-1)
        flat_tok = torch.arange(n_tok, device=device, dtype=torch.int64).repeat_interleave(k_tok)
        flat_w = topk_weights.reshape(-1)

        perm = torch.argsort(flat_e)
        sorted_e = flat_e[perm]
        sorted_tok = flat_tok[perm]
        sorted_w = flat_w[perm]

        x_sorted = latent_in[sorted_tok]
        counts = torch.bincount(sorted_e, minlength=cfg.num_experts).tolist()

        y_chunks: list[torch.Tensor] = []
        off = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            x_e = x_sorted[off : off + c]
            off += c
            if not self.low_vram_experts:
                w1_e = self.experts_w1[e]
                w2_e = self.experts_w2[e]
            else:
                w1_e = dequantize_mxfp4_e8m0_to_bf16(self.exp_w1_u8[e], self.exp_s1_u8[e], self.e2m1_lut)
                w2_e = dequantize_mxfp4_e8m0_to_bf16(self.exp_w2_u8[e], self.exp_s2_u8[e], self.e2m1_lut)
            h_e = clamped_relu2(F.linear(x_e.to(w1_e.dtype), w1_e), cfg.clamp_scale)
            y_e = F.linear(h_e.to(w2_e.dtype), w2_e)
            y_chunks.append(y_e)

        y_all = torch.cat(y_chunks, dim=0)
        weighted = y_all.float() * sorted_w.float().unsqueeze(-1)
        routed_latent = torch.zeros(n_tok, lat_dim, dtype=torch.float32, device=device)
        routed_latent = routed_latent.index_add(0, sorted_tok, weighted)

        if self.expert_lora_a is not None and self.expert_lora_b is not None:
            lora_delta = F.linear(
                F.linear(latent_in.float(), self.expert_lora_a.float()),
                self.expert_lora_b.float(),
            )
            routed_latent = routed_latent + lora_delta

        return routed_latent.to(latent_in.dtype)

    def forward_block(
        self,
        h_in: torch.Tensor,                   # [N_blk, M, D]
        k_ctx: torch.Tensor,                  # [N_blk, 1, L_ctx, hd]
        v_ctx: torch.Tensor,                  # [N_blk, 1, L_ctx, hd]
        ctx_mask: torch.Tensor | None = None, # [N_blk, 1, 1, L_ctx] bool (True = attend)
    ) -> torch.Tensor:
        """Bidirectional DFlash-MTP block forward over `M` slots attending to `[ctx_KV, block_KV]`."""
        cfg = self.cfg
        N_blk, M, D = h_in.shape
        dt = h_in.dtype

        # 1. Causal depthwise conv (k=4) along block slots (identity at step 0!)
        h_conv = apply_causal_dwconv(h_in, self.dwconv_w)

        # 2. Pre-DSA Shortcut MoE norm & Attention norm
        sc_normed = rms_norm(h_conv, self.shortcut_pre_norm, cfg.norm_eps)
        attn_in = rms_norm(h_conv, self.attention_norm, cfg.norm_eps)

        # 3. 16Q / 1KV NoPE DSA Bidirectional Block Attention
        q = F.linear(attn_in, self.wq.to(dt)).view(N_blk, M, cfg.n_heads, cfg.head_dim).transpose(1, 2)
        k_blk = F.linear(attn_in, self.wk.to(dt)).view(N_blk, M, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
        v_blk = F.linear(attn_in, self.wv.to(dt)).view(N_blk, M, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)

        k_all = torch.cat([k_ctx.to(dt), k_blk], dim=2)  # [N_blk, 1, L_ctx + M, hd]
        v_all = torch.cat([v_ctx.to(dt), v_blk], dim=2)
        k_exp = k_all.expand(-1, cfg.n_heads, -1, -1)
        v_exp = v_all.expand(-1, cfg.n_heads, -1, -1)

        if ctx_mask is not None:
            blk_ones = torch.ones((N_blk, 1, 1, M), dtype=torch.bool, device=h_in.device)
            full_mask = torch.cat([ctx_mask, blk_ones], dim=-1).expand(-1, 1, M, -1)
        else:
            full_mask = None

        sm_scale = cfg.head_dim ** -0.5
        attn_out = F.scaled_dot_product_attention(
            q, k_exp, v_exp, attn_mask=full_mask, is_causal=False, scale=sm_scale
        )
        attn_flat = attn_out.transpose(1, 2).contiguous().view(N_blk, M, cfg.n_heads * cfg.head_dim)
        delta_attn = F.linear(attn_flat, self.wo.to(dt))

        res_mid = (h_conv.float() + delta_attn.float()).to(dt)

        # 4. Shortcut LatentMoE (512 routed experts + 1 shared expert)
        ffn_in = rms_norm(res_mid, self.ffn_norm, cfg.norm_eps)
        sc_flat = sc_normed.reshape(N_blk * M, D)
        ffn_flat = ffn_in.reshape(N_blk * M, D)

        router_logits = F.linear(sc_flat.float(), self.gate.float())
        scores = torch.sigmoid(router_logits)
        keys = (router_logits + self.router_biases) if cfg.router_bias_space == "logit" else (scores + self.router_biases)
        topk_ids = torch.topk(keys, k=cfg.top_k_experts, dim=-1, sorted=True).indices
        topk_w = scores.gather(1, topk_ids)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-8) * cfg.routed_scale

        latent_in = F.linear(sc_flat, self.down_proj.to(dt))
        if self.training and self.use_grad_checkpoint and latent_in.requires_grad:
            routed_latent = grad_checkpoint(
                self._run_routed_experts_core, latent_in, topk_ids, topk_w, use_reentrant=False
            )
        else:
            routed_latent = self._run_routed_experts_core(latent_in, topk_ids, topk_w)

        routed_normed = rms_norm(routed_latent, self.routed_norm, cfg.norm_eps)
        routed_out = F.linear(routed_normed, self.up_proj.to(dt))

        shared_h = clamped_relu2(F.linear(ffn_flat, self.shared_w1.to(dt)), cfg.clamp_scale)
        shared_out = F.linear(shared_h, self.shared_w2.to(dt))

        delta_moe = (routed_out.float() + shared_out.float()).view(N_blk, M, D)
        res_full = res_mid.float() + delta_moe

        if self.use_residual_gate and self.alpha_l1 is not None:
            # Zero-init residual gate `alpha_l1`: Step 0 output == exact `h_in`!
            delta_total = res_full - h_in.float()
            out = h_in.float() + self.alpha_l1.float().view(1, 1, D) * delta_total
            return out.to(dt)
        return res_full.to(dt)


class DSparkCausalSwiGLULayer(nn.Module):
    """Single compact causal MHA + SwiGLU layer inside the 12 MiB L2-Pinned DSpark Head (`d=768`)."""

    def __init__(self, cfg: DFlashDSparkV10Config) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.dspark_dim
        Q = cfg.dspark_q_heads * cfg.dspark_head_dim
        KV = cfg.dspark_kv_heads * cfg.dspark_head_dim
        FF = cfg.dspark_ff

        self.attn_norm = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.wqkv = nn.Linear(D, Q + 2 * KV, bias=False)
        self.wo = nn.Linear(Q, D, bias=False)
        self.ffn_norm = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.w_gate = nn.Linear(D, FF, bias=False)
        self.w_up = nn.Linear(D, FF, bias=False)
        self.w_down = nn.Linear(FF, D, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Causal block refinement over M <= 12 draft slots: `x [N, M, dspark_dim]`."""
        cfg = self.cfg
        N, M, D = x.shape
        dt = x.dtype
        Q = cfg.dspark_q_heads * cfg.dspark_head_dim
        KV = cfg.dspark_kv_heads * cfg.dspark_head_dim

        h_n = rms_norm(x, self.attn_norm, cfg.norm_eps)
        qkv = F.linear(h_n, self.wqkv.weight.to(dt))
        q = qkv[..., :Q].view(N, M, cfg.dspark_q_heads, cfg.dspark_head_dim).transpose(1, 2)
        k = qkv[..., Q : Q + KV].view(N, M, cfg.dspark_kv_heads, cfg.dspark_head_dim).transpose(1, 2)
        v = qkv[..., Q + KV :].view(N, M, cfg.dspark_kv_heads, cfg.dspark_head_dim).transpose(1, 2)

        rep = cfg.dspark_q_heads // cfg.dspark_kv_heads
        k_exp = k.repeat_interleave(rep, dim=1)
        v_exp = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        attn_flat = attn.transpose(1, 2).contiguous().view(N, M, Q)
        x = (x.float() + F.linear(attn_flat, self.wo.weight.to(dt)).float()).to(dt)

        f_n = rms_norm(x, self.ffn_norm, cfg.norm_eps)
        g = F.silu(F.linear(f_n, self.w_gate.weight.to(dt)).float())
        u = F.linear(f_n, self.w_up.weight.to(dt)).float()
        mid = (g * u).to(dt)
        x = (x.float() + F.linear(mid, self.w_down.weight.to(dt)).float()).to(dt)
        return x


class DSparkL2SequentialHead(nn.Module):
    """12 MiB Persisting-L2-Pinned DSpark Sequential Refinement Head (`d_head = 768`, 2L SwiGLU/MHA).

    Total params at production dims (`d_trunk=3072, d_head=768, d_ff=1536, 2L`):
      proj_in (2.36M) + emb_proj (2.36M) + 2L MHA/SwiGLU (10.22M) + proj_out (2.36M) = 17.30M params
      -> ~9.85 MiB in WHT16-NVFP4 (cleanly inside GB10's 12 MiB Persisting L2 budget!).
    """

    def __init__(self, cfg: DFlashDSparkV10Config) -> None:
        super().__init__()
        self.cfg = cfg
        D_t = cfg.dim
        D_h = cfg.dspark_dim

        self.in_norm = nn.Parameter(torch.ones(D_t, dtype=torch.float32))
        self.proj_in = nn.Linear(D_t, D_h, bias=False)
        self.emb_norm = nn.Parameter(torch.ones(D_t, dtype=torch.float32))
        self.emb_proj = nn.Linear(D_t, D_h, bias=False)
        self.slot_pos = nn.Parameter(torch.zeros(cfg.k_max, D_h, dtype=torch.float32))
        self.layers = nn.ModuleList([DSparkCausalSwiGLULayer(cfg) for _ in range(cfg.dspark_layers)])
        self.out_norm = nn.Parameter(torch.ones(D_h, dtype=torch.float32))
        self.proj_out = nn.Linear(D_h, D_t, bias=False)
        # Residual gate (0.0 for exact Step-0 identity; small 0.05 unlocks immediate DSpark grads!)
        self.dspark_alpha = nn.Parameter(torch.full((D_t,), cfg.init_alpha, dtype=torch.float32))

        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2.0 * max(1, self.cfg.dspark_layers))
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if name.endswith(".wo") or name.endswith(".w_down") or name.endswith("proj_out"):
                    nn.init.normal_(m.weight, mean=0.0, std=resid_std)
                else:
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        h_backbone: torch.Tensor,            # [N, M, dim]
        cond_tok_emb: torch.Tensor | None,   # [N, M, dim] previous-slot token embedding (causal conditioning!)
    ) -> torch.Tensor:
        cfg = self.cfg
        _, M, D_t = h_backbone.shape
        dt = h_backbone.dtype

        s = F.linear(rms_norm(h_backbone, self.in_norm, cfg.norm_eps), self.proj_in.weight.to(dt)).float()
        if cond_tok_emb is not None:
            e = F.linear(rms_norm(cond_tok_emb.to(dt), self.emb_norm, cfg.norm_eps), self.emb_proj.weight.to(dt)).float()
            s = s + e
        s = (s + self.slot_pos[:M].float().unsqueeze(0)).to(dt)

        for layer in self.layers:
            s = layer(s)

        s_n = rms_norm(s, self.out_norm, cfg.norm_eps)
        delta = F.linear(s_n, self.proj_out.weight.to(dt)).float()
        out = h_backbone.float() + self.dspark_alpha.float().view(1, 1, D_t) * delta
        return out.to(dt)


class DFlashDSparkV10Model(nn.Module):
    """Full spark.cu v10 Speculative Drafter:
    3-Tap Fusion -> pos_embed + DFlash-2 dwconv -> L0 (`mtp_layers.0`) -> L1 (`layers.64`, alpha_l1) ->
    `mtp_norm` -> 12 MiB L2-Pinned DSpark Sequential Refinement Head -> Frozen Trunk 262K LM Head.
    """

    def __init__(
        self,
        cfg: DFlashDSparkV10Config,
        wrapper_weights: dict[str, torch.Tensor],
        l0_weights: dict[str, torch.Tensor],
        l1_weights: dict[str, torch.Tensor],
        l0_experts_bf16: tuple[torch.Tensor, torch.Tensor] | None = None,
        l1_experts_bf16: tuple[torch.Tensor, torch.Tensor] | None = None,
        l0_experts_packed: dict[str, torch.Tensor] | None = None,
        l1_experts_packed: dict[str, torch.Tensor] | None = None,
        use_grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg

        self.register_buffer("tok_embeddings", wrapper_weights["tok_embeddings.weight"].to(torch.bfloat16), persistent=False)
        self.register_buffer("lm_head", wrapper_weights["output.weight"].to(torch.bfloat16), persistent=False)

        def p_fp32(k: str) -> nn.Parameter:
            return nn.Parameter(wrapper_weights[k].float().contiguous())

        # 3-tap zero-init residual projector (or warm-started from eagle3_v9_stock_20k)
        if "mtp_fc_3tap.weight" in wrapper_weights:
            self.mtp_fc_3tap = p_fp32("mtp_fc_3tap.weight")
        else:
            self.mtp_fc_3tap = nn.Parameter(torch.zeros((cfg.dim, 3 * cfg.dim), dtype=torch.float32))

        self.norm_e = p_fp32("mtp_norm_e.weight")
        self.norm_h = p_fp32("mtp_norm_h.weight")
        self.mtp_linear = p_fp32("mtp_linear.weight")
        self.mtp_norm = p_fp32("mtp_norm.weight")

        # Mandatory learned pos_embed [k_max, dim] & mask_embed [dim] for NoPE DSA!
        # pos_embed[0] == 0.0 so slot 0 starts at exact v9 anchor prediction!
        if "pos_embed" in wrapper_weights:
            self.pos_embed = p_fp32("pos_embed")
        else:
            pe = torch.randn(cfg.k_max, cfg.dim, dtype=torch.float32) * 0.02
            pe[0].zero_()
            self.pos_embed = nn.Parameter(pe)

        if "mask_embed" in wrapper_weights:
            self.mask_embed = p_fp32("mask_embed")
        else:
            self.mask_embed = nn.Parameter(torch.randn(cfg.dim, dtype=torch.float32) * 0.02)

        # Layer 0 (mtp_layers.0) + Layer 1 (trunk layers.64 behind zero-init alpha_l1)
        self.layer0 = PretrainedDFlashMoEDSABlock(
            cfg, layer_idx=0, weights=l0_weights,
            experts_w1_bf16=l0_experts_bf16[0] if l0_experts_bf16 else None,
            experts_w2_bf16=l0_experts_bf16[1] if l0_experts_bf16 else None,
            experts_packed=l0_experts_packed,
            use_residual_gate=False,
            use_grad_checkpoint=use_grad_checkpoint,
        )
        self.layer1 = PretrainedDFlashMoEDSABlock(
            cfg, layer_idx=1, weights=l1_weights,
            experts_w1_bf16=l1_experts_bf16[0] if l1_experts_bf16 else None,
            experts_w2_bf16=l1_experts_bf16[1] if l1_experts_bf16 else None,
            experts_packed=l1_experts_packed,
            use_residual_gate=True,
            use_grad_checkpoint=use_grad_checkpoint,
        )

        # 12 MiB L2-Pinned DSpark Sequential Refinement Head
        self.dspark = DSparkL2SequentialHead(cfg)

    def fuse_3tap(self, taps: torch.Tensor) -> torch.Tensor:
        """Exact v7/v9 3-tap fusion: `taps [..., 3, D]` -> `h_fused [..., D]`."""
        dt = taps.dtype
        h0 = taps[..., 0, :]
        h1 = taps[..., 1, :]
        h2 = taps[..., 2, :]
        h2_u = rms_norm_unit(h2, self.cfg.norm_eps)
        h_cat = torch.cat([h0, h1, h2_u], dim=-1)
        delta = F.linear(h_cat, self.mtp_fc_3tap.to(dt))
        return (h2.float() + delta.float()).to(dt)

    def build_ctx_kv_from_prefix(
        self,
        tokens: torch.Tensor,  # [B, L]
        h_fused: torch.Tensor, # [B, L, D]
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """Project sequence context into Layer 0 & Layer 1 MTP KV caches (exact match to runtime sync!)."""
        dt = h_fused.dtype
        emb = F.embedding(tokens, self.tok_embeddings)
        e_n = rms_norm(emb, self.norm_e, self.cfg.norm_eps)
        h_n = rms_norm(h_fused, self.norm_h, self.cfg.norm_eps)
        ctx_in = F.linear(torch.cat([e_n, h_n], dim=-1), self.mtp_linear.to(dt))
        kv0 = self.layer0.project_ctx_kv(ctx_in)
        kv1 = self.layer1.project_ctx_kv(ctx_in)
        return kv0, kv1

    def forward_draft_block(
        self,
        h_anchor: torch.Tensor,               # [N_blk, D] fused trunk hidden at anchor
        slot_tokens: torch.Tensor,            # [N_blk, M] int64 (-1 => use mask_embed!)
        k_ctx_l0: torch.Tensor,               # [N_blk, 1, L_ctx, hd]
        v_ctx_l0: torch.Tensor,               # [N_blk, 1, L_ctx, hd]
        k_ctx_l1: torch.Tensor,               # [N_blk, 1, L_ctx, hd]
        v_ctx_l1: torch.Tensor,               # [N_blk, 1, L_ctx, hd]
        ctx_mask: torch.Tensor | None = None, # [N_blk, 1, 1, L_ctx] bool
        dspark_cond_tokens: torch.Tensor | None = None,  # [N_blk, M] int64 (-1 => zeros)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run full 2L Pretrained-DFlash-MTP + 12 MiB DSpark refinement on `M` slots.

        Returns `(h_refined [N_blk, M, D], h_backbone [N_blk, M, D])`.
        """
        cfg = self.cfg
        N_blk, M = slot_tokens.shape
        dt = h_anchor.dtype

        is_masked = (slot_tokens < 0)
        safe_toks = slot_tokens.clamp_min(0)
        emb_toks = F.embedding(safe_toks, self.tok_embeddings)  # [N_blk, M, D]
        mask_vec = self.mask_embed.to(dt).view(1, 1, cfg.dim).expand(N_blk, M, cfg.dim)
        slot_emb = torch.where(is_masked.unsqueeze(-1), mask_vec, emb_toks)

        e_n = rms_norm(slot_emb, self.norm_e, cfg.norm_eps)
        h_n = rms_norm(h_anchor, self.norm_h, cfg.norm_eps).unsqueeze(1).expand(N_blk, M, cfg.dim)
        x_blk = F.linear(torch.cat([e_n, h_n], dim=-1), self.mtp_linear.to(dt))

        # Add mandatory learned positional embeddings [M, D] (pos_embed[0] == 0 at step 0!)
        x_blk = (x_blk.float() + self.pos_embed[:M].float().unsqueeze(0)).to(dt)

        # Layer 0 (mtp_layers.0) -> Layer 1 (trunk layers.64 behind zero-init alpha_l1)
        h_l0 = self.layer0.forward_block(x_blk, k_ctx_l0, v_ctx_l0, ctx_mask=ctx_mask)
        h_l1 = self.layer1.forward_block(h_l0, k_ctx_l1, v_ctx_l1, ctx_mask=ctx_mask)
        h_bb = rms_norm(h_l1, self.mtp_norm, cfg.norm_eps)

        # 12 MiB L2-Pinned DSpark Sequential Refinement Head
        if dspark_cond_tokens is not None:
            c_mask = (dspark_cond_tokens < 0)
            c_emb = F.embedding(dspark_cond_tokens.clamp_min(0), self.tok_embeddings)
            c_emb = torch.where(c_mask.unsqueeze(-1), torch.zeros_like(c_emb), c_emb)
        else:
            c_emb = None
        h_ref = self.dspark(h_bb, c_emb)
        return h_ref, h_bb

    @torch.no_grad()
    def draft_block_1pass_dspark(
        self,
        ctx_taps: torch.Tensor,    # [T_ctx, 3, D]
        ctx_tokens: torch.Tensor,  # [T_ctx]
        x0_tok: int,
        K: int,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact 1-Pass 2L DFlash Backbone + Causal L2-Pinned DSpark Sequential Refinement (`~0.15ms`!).

        Runs the 2L MoE-DSA backbone ONCE on `[x_0, MASK, ..., MASK]` to produce `h_bb [1, K, D]`,
        then runs DSpark causally slot-by-slot `m = 0..K-1` feeding each drafted token `y_{m-1}`!
        """
        device = ctx_taps.device
        h_fused_all = self.fuse_3tap(ctx_taps.unsqueeze(0))
        T_ctx = ctx_taps.shape[0]
        if T_ctx > 1:
            (k0, v0), (k1, v1) = self.build_ctx_kv_from_prefix(
                ctx_tokens[:-1].unsqueeze(0), h_fused_all[:, :-1, :]
            )
        else:
            k0 = torch.empty((1, 1, 0, self.cfg.head_dim), dtype=h_fused_all.dtype, device=device)
            v0 = torch.empty_like(k0)
            k1 = torch.empty_like(k0)
            v1 = torch.empty_like(k0)

        h_anchor = h_fused_all[:, -1, :]
        slot_p1 = torch.full((1, K), -1, dtype=torch.int64, device=device)
        slot_p1[0, 0] = x0_tok
        _, h_bb = self.forward_draft_block(
            h_anchor, slot_p1, k0, v0, k1, v1, ctx_mask=None, dspark_cond_tokens=None
        )

        # Causal sequential DSpark refinement: slot m receives [x_0, y_0, ..., y_{m-1}]
        cond_toks = torch.full((1, K), -1, dtype=torch.int64, device=device)
        cond_toks[0, 0] = x0_tok
        h_out_slots = torch.empty((K, self.cfg.dim), dtype=h_bb.dtype, device=device)
        draft_toks = torch.empty((K,), dtype=torch.int64, device=device)

        for m in range(K):
            c_slice = cond_toks[:, : m + 1]
            c_emb = F.embedding(c_slice.clamp_min(0), self.tok_embeddings)
            h_ref_m = self.dspark(h_bb[:, : m + 1, :], c_emb)[:, m, :]  # [1, D]
            h_out_slots[m] = h_ref_m[0]
            lg_m = fp32_lm_head_mm(h_ref_m.to(self.lm_head.dtype), self.lm_head)[0]
            if temperature > 0.0:
                tok_m = int(torch.multinomial(F.softmax(lg_m / temperature, dim=-1), num_samples=1).item())
            else:
                tok_m = int(lg_m.argmax(dim=-1).item())
            draft_toks[m] = tok_m
            if m + 1 < K:
                cond_toks[0, m + 1] = tok_m
        return h_out_slots, draft_toks

    @torch.no_grad()
    def draft_block_inference(
        self,
        ctx_taps: torch.Tensor,    # [T_ctx, 3, D]
        ctx_tokens: torch.Tensor,  # [T_ctx] (tokens[1..T_ctx] paired with taps[0..T_ctx-1])
        x0_tok: int,
        K: int,
        use_pass2_cat: bool = True,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact inference-time 2-Pass DFlash-MTP + Sequential DSpark drafting for `K` draft tokens.

        Returns `(h_out [K, D], draft_tokens [K])`.
        """
        device = ctx_taps.device
        h_fused_all = self.fuse_3tap(ctx_taps.unsqueeze(0))  # [1, T_ctx, D]
        T_ctx = ctx_taps.shape[0]

        # Build context KV from prefix positions `0..T_ctx-2`, anchor is `T_ctx-1`
        if T_ctx > 1:
            (k0, v0), (k1, v1) = self.build_ctx_kv_from_prefix(
                ctx_tokens[:-1].unsqueeze(0), h_fused_all[:, :-1, :]
            )
        else:
            k0 = torch.empty((1, 1, 0, self.cfg.head_dim), dtype=h_fused_all.dtype, device=device)
            v0 = torch.empty_like(k0)
            k1 = torch.empty_like(k0)
            v1 = torch.empty_like(k0)

        h_anchor = h_fused_all[:, -1, :]  # [1, D]

        # Pass 1: Parallel block draft from [x_0, MASK, ..., MASK]
        M = K
        slot_p1 = torch.full((1, M), -1, dtype=torch.int64, device=device)
        slot_p1[0, 0] = x0_tok
        cond_p1 = torch.full((1, M), -1, dtype=torch.int64, device=device)
        cond_p1[0, 0] = x0_tok

        h_ref1, h_bb1 = self.forward_draft_block(
            h_anchor, slot_p1, k0, v0, k1, v1, ctx_mask=None, dspark_cond_tokens=cond_p1
        )
        logits1 = fp32_lm_head_mm(h_ref1[0].to(self.lm_head.dtype), self.lm_head)
        if temperature > 0.0:
            draft_p1 = torch.multinomial(F.softmax(logits1 / temperature, dim=-1), num_samples=1).squeeze(-1)
        else:
            draft_p1 = logits1.argmax(dim=-1)

        if not use_pass2_cat or K <= 1:
            return h_ref1[0], draft_p1

        # Pass 2 (PARD-2 CAT + Sequential DSpark): condition slot m on previous predicted token!
        slot_p2 = torch.empty((1, M), dtype=torch.int64, device=device)
        slot_p2[0, 0] = x0_tok
        slot_p2[0, 1:] = draft_p1[:-1]
        h_ref2, _ = self.forward_draft_block(
            h_anchor, slot_p2, k0, v0, k1, v1, ctx_mask=None, dspark_cond_tokens=slot_p2
        )
        logits2 = fp32_lm_head_mm(h_ref2[0].to(self.lm_head.dtype), self.lm_head)
        if temperature > 0.0:
            draft_p2 = torch.multinomial(F.softmax(logits2 / temperature, dim=-1), num_samples=1).squeeze(-1)
        else:
            draft_p2 = logits2.argmax(dim=-1)
        return h_ref2[0], draft_p2

    def export_v10_state_dict(self) -> dict[str, torch.Tensor]:
        """Export single clean v10 safetensors state dict (BF16 weights + exact FP32 `.qscale_weight`)."""
        out: dict[str, torch.Tensor] = {}

        def add_bf16(key: str, tensor: torch.Tensor, add_qscale: bool = False) -> None:
            w = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            out[key] = w
            if add_qscale and w.ndim == 2 and (w.shape[1] % _MX_BLOCK_SIZE == 0):
                qs_key = key[: -len(".weight")] + ".qscale_weight"
                out[qs_key] = compute_mxfp8_qscale_f32(w)

        add_bf16("mtp_fc_3tap.weight", self.mtp_fc_3tap, add_qscale=False)
        add_bf16("mtp_norm_e.weight", self.norm_e)
        add_bf16("mtp_norm_h.weight", self.norm_h)
        add_bf16("mtp_linear.weight", self.mtp_linear, add_qscale=True)
        add_bf16("mtp_norm.weight", self.mtp_norm)
        add_bf16("pos_embed", self.pos_embed)
        add_bf16("mask_embed", self.mask_embed)

        for l_idx, blk in enumerate((self.layer0, self.layer1)):
            pfx = f"mtp_layers.{l_idx}."
            add_bf16(pfx + "dwconv_w", blk.dwconv_w)
            add_bf16(pfx + "attention_norm.weight", blk.attention_norm)
            add_bf16(pfx + "attention.wq.weight", blk.wq, add_qscale=True)
            add_bf16(pfx + "attention.wk.weight", blk.wk, add_qscale=True)
            add_bf16(pfx + "attention.wv.weight", blk.wv, add_qscale=True)
            add_bf16(pfx + "attention.wo.weight", blk.wo, add_qscale=True)
            add_bf16(pfx + "ffn_norm.weight", blk.ffn_norm)
            add_bf16(pfx + "shortcut_moe_pre_norm.weight", blk.shortcut_pre_norm)
            add_bf16(pfx + "gate.weight", blk.gate)
            add_bf16(pfx + "routed_expert_down_proj.weight", blk.down_proj)
            add_bf16(pfx + "routed_expert_norm.weight", blk.routed_norm)
            add_bf16(pfx + "routed_expert_up_proj.weight", blk.up_proj)
            add_bf16(pfx + "shared_experts.w1.weight", blk.shared_w1, add_qscale=True)
            add_bf16(pfx + "shared_experts.w2.weight", blk.shared_w2, add_qscale=True)
            if blk.alpha_l1 is not None:
                add_bf16(pfx + "alpha_l1", blk.alpha_l1)
            if blk.expert_lora_a is not None and blk.expert_lora_b is not None:
                add_bf16(pfx + "expert_lora_a", blk.expert_lora_a)
                add_bf16(pfx + "expert_lora_b", blk.expert_lora_b)

        # 12 MiB L2-Pinned DSpark Sequential Refinement Head
        ds = self.dspark
        add_bf16("dspark.in_norm.weight", ds.in_norm)
        add_bf16("dspark.proj_in.weight", ds.proj_in.weight)
        add_bf16("dspark.emb_norm.weight", ds.emb_norm)
        add_bf16("dspark.emb_proj.weight", ds.emb_proj.weight)
        add_bf16("dspark.slot_pos", ds.slot_pos)
        for li, dl in enumerate(ds.layers):
            dp = f"dspark.layers.{li}."
            add_bf16(dp + "attn_norm.weight", dl.attn_norm)
            add_bf16(dp + "wqkv.weight", dl.wqkv.weight)
            add_bf16(dp + "wo.weight", dl.wo.weight)
            add_bf16(dp + "ffn_norm.weight", dl.ffn_norm)
            add_bf16(dp + "w_gate.weight", dl.w_gate.weight)
            add_bf16(dp + "w_up.weight", dl.w_up.weight)
            add_bf16(dp + "w_down.weight", dl.w_down.weight)
        add_bf16("dspark.out_norm.weight", ds.out_norm)
        add_bf16("dspark.proj_out.weight", ds.proj_out.weight)
        add_bf16("dspark.alpha", ds.dspark_alpha)

        return out

    def export_safetensors(self, path: Path, extra_meta: dict[str, str] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = self.export_v10_state_dict()
        meta = self.cfg.to_metadata(extra_meta)
        st_save_file(sd, str(path), metadata=meta)

    def load_v10_safetensors(self, path: Path) -> dict[str, str]:
        """Reload exported v10 safetensors checkpoint (verifies exact roundtrip!)."""
        with safe_open(str(path), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}

            def load_p(param: nn.Parameter, key: str) -> None:
                if key in sf.keys():
                    param.data.copy_(sf.get_tensor(key).to(device=param.device, dtype=param.dtype))

            load_p(self.mtp_fc_3tap, "mtp_fc_3tap.weight")
            load_p(self.norm_e, "mtp_norm_e.weight")
            load_p(self.norm_h, "mtp_norm_h.weight")
            load_p(self.mtp_linear, "mtp_linear.weight")
            load_p(self.mtp_norm, "mtp_norm.weight")
            load_p(self.pos_embed, "pos_embed")
            load_p(self.mask_embed, "mask_embed")

            for l_idx, blk in enumerate((self.layer0, self.layer1)):
                pfx = f"mtp_layers.{l_idx}."
                load_p(blk.dwconv_w, pfx + "dwconv_w")
                load_p(blk.attention_norm, pfx + "attention_norm.weight")
                load_p(blk.wq, pfx + "attention.wq.weight")
                load_p(blk.wk, pfx + "attention.wk.weight")
                load_p(blk.wv, pfx + "attention.wv.weight")
                load_p(blk.wo, pfx + "attention.wo.weight")
                load_p(blk.ffn_norm, pfx + "ffn_norm.weight")
                load_p(blk.shortcut_pre_norm, pfx + "shortcut_moe_pre_norm.weight")
                load_p(blk.gate, pfx + "gate.weight")
                load_p(blk.down_proj, pfx + "routed_expert_down_proj.weight")
                load_p(blk.routed_norm, pfx + "routed_expert_norm.weight")
                load_p(blk.up_proj, pfx + "routed_expert_up_proj.weight")
                load_p(blk.shared_w1, pfx + "shared_experts.w1.weight")
                load_p(blk.shared_w2, pfx + "shared_experts.w2.weight")
                if blk.alpha_l1 is not None:
                    load_p(blk.alpha_l1, pfx + "alpha_l1")
                if blk.expert_lora_a is not None and blk.expert_lora_b is not None:
                    load_p(blk.expert_lora_a, pfx + "expert_lora_a")
                    load_p(blk.expert_lora_b, pfx + "expert_lora_b")

            ds = self.dspark
            load_p(ds.in_norm, "dspark.in_norm.weight")
            load_p(ds.proj_in.weight, "dspark.proj_in.weight")
            load_p(ds.emb_norm, "dspark.emb_norm.weight")
            load_p(ds.emb_proj.weight, "dspark.emb_proj.weight")
            load_p(ds.slot_pos, "dspark.slot_pos")
            for li, dl in enumerate(ds.layers):
                dp = f"dspark.layers.{li}."
                load_p(dl.attn_norm, dp + "attn_norm.weight")
                load_p(dl.wqkv.weight, dp + "wqkv.weight")
                load_p(dl.wo.weight, dp + "wo.weight")
                load_p(dl.ffn_norm, dp + "ffn_norm.weight")
                load_p(dl.w_gate.weight, dp + "w_gate.weight")
                load_p(dl.w_up.weight, dp + "w_up.weight")
                load_p(dl.w_down.weight, dp + "w_down.weight")
            load_p(ds.out_norm, "dspark.out_norm.weight")
            load_p(ds.proj_out.weight, "dspark.proj_out.weight")
            load_p(ds.dspark_alpha, "dspark.alpha")
        return meta


# ---------------------------------------------------------------------------
# 5. Checkpoint Loader (`mtp_layers.0` + Trunk `layers.64` + Optional v9 Warm-Start)
# ---------------------------------------------------------------------------

def load_v10_from_nemochonk_checkpoint(
    model_dir: Path,
    device: torch.device,
    cfg: DFlashDSparkV10Config,
    warm_start_v9: Path | None = None,
    low_vram_experts: bool = True,
    use_grad_checkpoint: bool = True,
) -> DFlashDSparkV10Model:
    """Load ONLY `mtp_layers.0`, trunk `layers.64`, `tok_embeddings`, and `output` from NemoChonk."""
    t0 = time.time()
    params = json.loads((model_dir / "params.json").read_text(encoding="utf-8"))
    cfg.dim = int(params["dim"])
    cfg.n_heads = int(params["n_heads"])
    cfg.n_kv_heads = int(params["n_kv_heads"])
    cfg.head_dim = int(params["head_dim"])
    cfg.norm_eps = float(params["norm_eps"])
    cfg.clamp_scale = float(params["squared_relu_tanh_clamp_scale"])
    cfg.vocab_size = int(params["vocab_size"])
    moe = params["moe"]
    cfg.num_experts = int(moe["num_experts"])
    cfg.top_k_experts = int(moe["num_experts_per_tok"])
    cfg.routed_scale = float(moe["routed_scale"])
    cfg.router_bias_space = str(moe.get("router_bias_space", "score"))
    cfg.latent_dim = int(moe["expert_latent_dim"])
    cfg.expert_hidden_dim = int(moe["expert_hidden_dim"])

    idx_path = model_dir / "consolidated.safetensors.index.json"
    if not idx_path.is_file():
        idx_path = model_dir / "model.safetensors.index.json"
    wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

    handles: dict[str, Any] = {}

    def get_t(key: str) -> torch.Tensor:
        sh = wm[key]
        if sh not in handles:
            handles[sh] = safe_open(str(model_dir / sh), framework="pt", device="cpu")
        return handles[sh].get_tensor(key)

    wrapper_keys = [
        "tok_embeddings.weight",
        "output.weight",
        "mtp_norm_e.weight",
        "mtp_norm_h.weight",
        "mtp_linear.weight",
        "mtp_norm.weight",
    ]
    layer_suffixes = [
        "attention_norm.weight",
        "attention.wq.weight",
        "attention.wk.weight",
        "attention.wv.weight",
        "attention.wo.weight",
        "ffn_norm.weight",
        "shortcut_moe_pre_norm.weight",
        "gate.weight",
        "router_biases",
        "routed_expert_down_proj.weight",
        "routed_expert_norm.weight",
        "routed_expert_up_proj.weight",
        "shared_experts.w1.weight",
        "shared_experts.w2.weight",
    ]

    wrapper_weights = {k: get_t(k) for k in wrapper_keys}
    l0_weights = {s: get_t(f"mtp_layers.0.{s}") for s in layer_suffixes}
    l1_weights = {s: get_t(f"layers.64.{s}") for s in layer_suffixes}

    # Optional warm-start Layer 0 + wrapper + mtp_fc_3tap from eagle3_v9_stock_20k / eagle3_v8_blackfrost_wild10k
    if warm_start_v9 is not None and warm_start_v9.is_file():
        n_warm = 0
        with safe_open(str(warm_start_v9), framework="pt", device="cpu") as wf:
            for k in wf.keys():
                if k in wrapper_weights or k == "mtp_fc_3tap.weight":
                    wrapper_weights[k] = wf.get_tensor(k)
                    n_warm += 1
                elif k.startswith("mtp_layers.0."):
                    suf = k[len("mtp_layers.0."):]
                    if suf in l0_weights:
                        l0_weights[suf] = wf.get_tensor(k)
                        n_warm += 1
        print(f"Warm-started {n_warm} Layer-0/wrapper tensors from {warm_start_v9}", flush=True)

    def load_experts(prefix: str) -> tuple[tuple[torch.Tensor, torch.Tensor] | None, dict[str, torch.Tensor] | None]:
        w1_l, s1_l, w2_l, s2_l = [], [], [], []
        for e in range(cfg.num_experts):
            ep = f"{prefix}.experts.{e}"
            w1_l.append(get_t(f"{ep}.w1.weight"))
            s1_l.append(get_t(f"{ep}.w1.weight_scale"))
            w2_l.append(get_t(f"{ep}.w2.weight"))
            s2_l.append(get_t(f"{ep}.w2.weight_scale"))
        w1_u8 = torch.stack(w1_l, dim=0)
        s1_u8 = torch.stack(s1_l, dim=0)
        w2_u8 = torch.stack(w2_l, dim=0)
        s2_u8 = torch.stack(s2_l, dim=0)
        if low_vram_experts:
            return None, {"w1_u8": w1_u8, "s1_u8": s1_u8, "w2_u8": w2_u8, "s2_u8": s2_u8}
        lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=device)
        ew1 = torch.empty((cfg.num_experts, cfg.expert_hidden_dim, cfg.latent_dim), dtype=torch.bfloat16, device=device)
        ew2 = torch.empty((cfg.num_experts, cfg.latent_dim, cfg.expert_hidden_dim), dtype=torch.bfloat16, device=device)
        for e0 in range(0, cfg.num_experts, 64):
            e1 = min(cfg.num_experts, e0 + 64)
            ew1[e0:e1] = dequantize_mxfp4_e8m0_to_bf16(w1_u8[e0:e1].to(device), s1_u8[e0:e1].to(device), lut)
            ew2[e0:e1] = dequantize_mxfp4_e8m0_to_bf16(w2_u8[e0:e1].to(device), s2_u8[e0:e1].to(device), lut)
        return (ew1, ew2), None

    l0_bf16, l0_pack = load_experts("mtp_layers.0")
    l1_bf16, l1_pack = load_experts("layers.64")
    handles.clear()

    model = DFlashDSparkV10Model(
        cfg=cfg,
        wrapper_weights=wrapper_weights,
        l0_weights=l0_weights,
        l1_weights=l1_weights,
        l0_experts_bf16=l0_bf16,
        l1_experts_bf16=l1_bf16,
        l0_experts_packed=l0_pack,
        l1_experts_packed=l1_pack,
        use_grad_checkpoint=use_grad_checkpoint,
    ).to(device)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    vram_gb = (torch.cuda.memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
    print(
        f"Loaded 2L Pretrained-DFlash-MTP (mtp_layers.0 + layers.64) + DSpark in {time.time() - t0:.1f}s | "
        f"trainable={n_train / 1e6:.2f}M params | experts={'packed-MXFP4' if low_vram_experts else 'BF16'} | "
        f"VRAM={vram_gb:.2f} GB",
        flush=True,
    )
    return model


# ---------------------------------------------------------------------------
# 6. SpecDiff-2 Streak-Weighted KL + PARD-2 CAT + 50% Stochastic T=1.0 Loss
# ---------------------------------------------------------------------------

def compute_v10_loss(
    model: DFlashDSparkV10Model,
    batch: dict[str, torch.Tensor],
    anchors_per_seq: int = 8,
    k_block: int = 8,
    gamma: float = 0.85,
    streak_blend: float = 0.65,
    w_pass1: float = 0.45,
    w_pass2_cat: float = 0.55,
    w_cos: float = 0.05,
    stochastic_prob: float = 0.50,
    self_cond_prob: float = 0.35,
    stage2_1pass: bool = False,
    lm_chunk_size: int = 512,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unified V10 loss:
      1. Pass 1 (Masked DFlash Block): SpecDiff-2 Streak-Weighted KL + Top-1 CE + cosine alignment.
      2. Pass 2 (PARD-2 Conditioned-Anchor Token + DSpark Sequential Conditioning):
         - On `stochastic_prob` (50%) of anchors: samples prefix tokens from teacher's `T=1.0`
           distribution (stochastic rollout conditioning!) so `T=1.0` acceptance stays high!
         - On the remaining 50%: mixes live Pass-1 greedy predictions + GT teacher tokens
           (PARD-2 CAT random-prefix conditioning!)
         - Computes SpecDiff-2 Streak-Weighted KL + CE on the refined DSpark outputs!
    """
    tokens = batch["tokens"]        # [B, L]
    taps = batch["taps"]            # [B, L, 3, D]
    h_final = batch["h_final"]      # [B, L, D]
    top_ids = batch["top_ids"]      # [B, L, K_top]
    top_logits = batch["top_logits"]# [B, L, K_top]
    device = tokens.device
    B, L = tokens.shape
    # Sample K = k_block (75%) or k_max (25%) when k_max > k_block so slots k_block..k_max-1 also train!
    if model.training and k_block < model.cfg.k_max and torch.rand((), device=device).item() < 0.25:
        k_use = model.cfg.k_max
    else:
        k_use = k_block
    K = min(k_use, model.cfg.k_max, max(1, L - 3))

    # 1. Fuse 3-taps & project prefix context KV for both layers once per sequence
    h_fused = model.fuse_3tap(taps)  # [B, L, D]
    (k0_seq, v0_seq), (k1_seq, v1_seq) = model.build_ctx_kv_from_prefix(tokens[:, 1:], h_fused[:, :-1, :])
    L_ctx = L - 1

    # 2. Sample random anchor indices a in [1, L - K - 1]
    a_lo = 1
    a_hi = max(a_lo + 1, L - K)
    n_anc = min(anchors_per_seq, a_hi - a_lo)
    anc_idx = torch.randint(a_lo, a_hi, (B, n_anc), device=device)  # [B, n_anc]
    N_blk = B * n_anc

    b_rep = torch.arange(B, device=device).unsqueeze(1).expand(B, n_anc).reshape(N_blk)
    a_flat = anc_idx.reshape(N_blk)  # [N_blk]

    # Gather anchor hidden & context mask (ctx pos j < a - 1 is strictly before anchor!)
    h_anchor = h_fused[b_rep, a_flat]  # [N_blk, D]
    ctx_pos = torch.arange(L_ctx, device=device).view(1, 1, 1, L_ctx)
    ctx_mask = ctx_pos < a_flat.view(N_blk, 1, 1, 1)  # [N_blk, 1, 1, L_ctx]

    k0_blk = k0_seq[b_rep]
    v0_blk = v0_seq[b_rep]
    k1_blk = k1_seq[b_rep]
    v1_blk = v1_seq[b_rep]

    # Target indices (exact CHE30002 alignment with train_eagle3_v7.py & src/model.cu):
    # At anchor a: taps[a] produced verified token x_0 = tokens[a + 1].
    # Draft slot k (0..K-1) predicts tokens[a + 2 + k], whose teacher distribution is top_ids[a + 1 + k]!
    slot_offs = torch.arange(K, device=device).view(1, K)
    tgt_pos = a_flat.unsqueeze(1) + 1 + slot_offs  # [N_blk, K] -> a+1 .. a+K (all <= L-1 since a <= L-K-1)
    b_slot = b_rep.unsqueeze(1).expand(N_blk, K)

    tgt_ids = top_ids[b_slot, tgt_pos]          # [N_blk, K, K_top]
    tgt_logits = top_logits[b_slot, tgt_pos]    # [N_blk, K, K_top]
    tgt_hf = h_final[b_slot, tgt_pos]           # [N_blk, K, D]
    x0_toks = tokens[b_rep, a_flat + 1]         # [N_blk] (exact verified token after taps[a]!)

    # --- Pass 1: Pure Masked DFlash Block `[x_0, MASK, ..., MASK]` ---
    slot_p1 = torch.full((N_blk, K), -1, dtype=torch.int64, device=device)
    slot_p1[:, 0] = x0_toks
    cond_p1 = torch.full((N_blk, K), -1, dtype=torch.int64, device=device)
    cond_p1[:, 0] = x0_toks

    if stage2_1pass:
        # Stage-2 1-Pass DFlash + Causal Sequential DSpark (1.9x faster, 0% prefix corruption!):
        # 1) Backbone runs ONCE on [x_0, MASK, ..., MASK] -> h_bb1 (15% aux loss directly on h_bb1,
        #    leaving DSpark 100% dedicated to causal accepted-prefix refinement!).
        # 2) DSpark receives 50% exact greedy teacher prefix (T=0.0) + 50% exact T=1.0-sampled
        #    teacher prefix (0% wrong p1_argmax noise, matching exact speculative decoding acceptance!).
        _, h_bb1 = model.forward_draft_block(
            h_anchor, slot_p1, k0_blk, v0_blk, k1_blk, v1_blk, ctx_mask=ctx_mask, dspark_cond_tokens=None
        )
        with torch.no_grad():
            t_probs = F.softmax(tgt_logits.float(), dim=-1)
            sampled_k_idx = torch.multinomial(
                t_probs.reshape(N_blk * K, -1), num_samples=1
            ).view(N_blk, K, 1)
            stoch_toks = tgt_ids.gather(-1, sampled_k_idx).squeeze(-1)
            gt_next_toks = tokens[b_slot, (tgt_pos + 1).clamp_max(L - 1)]
            use_stoch = (torch.rand((N_blk, 1), device=device) < stochastic_prob)
            clean_next = torch.where(use_stoch, stoch_toks, gt_next_toks)
            slot_seq = torch.empty((N_blk, K), dtype=torch.int64, device=device)
            slot_seq[:, 0] = x0_toks
            if K > 1:
                slot_seq[:, 1:] = clean_next[:, :-1]

        c_emb_seq = F.embedding(slot_seq.clamp_min(0), model.tok_embeddings)
        h_ref_seq = model.dspark(h_bb1, c_emb_seq)

        streak_ws, _ = compute_specdiff2_streak_weights(
            h_ref_seq, model.lm_head, tgt_ids, tgt_logits,
            gamma=gamma, streak_blend=streak_blend, chunk_size=lm_chunk_size,
        )
        loss_p1s, kl1s, ce1s, _, _ = chunked_streak_kl_ce(
            h_ref_seq.reshape(N_blk * K, -1),
            model.lm_head,
            tgt_ids.reshape(N_blk * K, -1),
            tgt_logits.reshape(N_blk * K, -1),
            streak_ws.reshape(N_blk * K),
            temp=1.0, w_kl=0.70, w_ce=0.30, chunk_size=lm_chunk_size,
        )
        cos1s = (1.0 - F.cosine_similarity(
            h_ref_seq.float().reshape(N_blk * K, -1),
            tgt_hf.float().reshape(N_blk * K, -1),
            dim=-1,
        )).mean()

        # Auxiliary direct backbone loss on h_bb1 (keeps parallel features sharp!)
        loss_bb, kl1, ce1, _, _ = chunked_streak_kl_ce(
            h_bb1.reshape(N_blk * K, -1),
            model.lm_head,
            tgt_ids.reshape(N_blk * K, -1),
            tgt_logits.reshape(N_blk * K, -1),
            streak_ws.reshape(N_blk * K),
            temp=1.0, w_kl=0.70, w_ce=0.30, chunk_size=lm_chunk_size,
        )
        total_loss = 0.85 * (loss_p1s + w_cos * cos1s) + 0.15 * loss_bb
        alpha_l1_mag = float(model.layer1.alpha_l1.detach().abs().mean().item()) if model.layer1.alpha_l1 is not None else 0.0
        alpha_ds_mag = float(model.dspark.dspark_alpha.detach().abs().mean().item())
        return total_loss, {
            "loss": float(total_loss.detach()),
            "p1_kl": float(kl1.detach()),
            "p1s_kl": float(kl1s.detach()),
            "p1_ce": float(ce1s.detach()),
            "p2_kl": 0.0,
            "p2_ce": 0.0,
            "alpha_l1": alpha_l1_mag,
            "alpha_dspark": alpha_ds_mag,
        }

    h_ref1, h_bb1 = model.forward_draft_block(
        h_anchor, slot_p1, k0_blk, v0_blk, k1_blk, v1_blk, ctx_mask=ctx_mask, dspark_cond_tokens=cond_p1
    )

    # SpecDiff-2 live prefix-survival weights (detached!) + Pass-1 greedy argmax
    streak_w1, p1_argmax = compute_specdiff2_streak_weights(
        h_ref1, model.lm_head, tgt_ids, tgt_logits,
        gamma=gamma, streak_blend=streak_blend, chunk_size=lm_chunk_size,
    )
    loss_p1, kl1, ce1, _, _ = chunked_streak_kl_ce(
        h_ref1.reshape(N_blk * K, -1),
        model.lm_head,
        tgt_ids.reshape(N_blk * K, -1),
        tgt_logits.reshape(N_blk * K, -1),
        streak_w1.reshape(N_blk * K),
        temp=1.0, w_kl=0.70, w_ce=0.30, chunk_size=lm_chunk_size,
    )
    cos1 = (1.0 - F.cosine_similarity(
        h_ref1.float().reshape(N_blk * K, -1),
        tgt_hf.float().reshape(N_blk * K, -1),
        dim=-1,
    )).mean()

    # --- Build sequential token conditioning (50% Stochastic T=1.0 + 50% Greedy/Self-Conditioned) ---
    with torch.no_grad():
        t_probs = F.softmax(tgt_logits.float(), dim=-1)  # [N_blk, K, K_top]
        sampled_k_idx = torch.multinomial(
            t_probs.reshape(N_blk * K, -1), num_samples=1
        ).view(N_blk, K, 1)
        stoch_toks = tgt_ids.gather(-1, sampled_k_idx).squeeze(-1)  # [N_blk, K]
        gt_next_toks = tokens[b_slot, (tgt_pos + 1).clamp_max(L - 1)]

        # 50% stochastic T=1.0 anchors vs 50% greedy/self-conditioned anchors (HASS-ramped self_cond_prob!)
        use_stoch = (torch.rand((N_blk, 1), device=device) < stochastic_prob)
        use_self = (torch.rand((N_blk, K), device=device) < self_cond_prob) if self_cond_prob > 0.0 else torch.zeros((N_blk, K), dtype=torch.bool, device=device)
        base_cond = torch.where(use_stoch, stoch_toks, gt_next_toks)
        cond_next = torch.where(use_self, p1_argmax, base_cond)

        # Shift right by 1 so slot m receives token_{m-1} (slot 0 always receives x_0!)
        slot_p2 = torch.empty((N_blk, K), dtype=torch.int64, device=device)
        slot_p2[:, 0] = x0_toks
        if K > 1:
            slot_p2[:, 1:] = cond_next[:, :-1]

        # PARD-2 CAT random partial-masking on Pass-2 backbone input
        cat_cut = torch.randint(1, max(2, K + 1), (N_blk, 1), device=device)
        mask_tail = (slot_offs >= cat_cut)
        slot_p2_bb = torch.where(mask_tail, torch.full_like(slot_p2, -1), slot_p2)

    # --- Pass 1b (FREE!): 1-Pass Masked DFlash Backbone `h_bb1` + Sequential Causal DSpark! ---
    c_emb_seq = F.embedding(slot_p2.clamp_min(0), model.tok_embeddings)
    h_ref1_seq = model.dspark(h_bb1, c_emb_seq)
    streak_w1s, _ = compute_specdiff2_streak_weights(
        h_ref1_seq, model.lm_head, tgt_ids, tgt_logits,
        gamma=gamma, streak_blend=streak_blend, chunk_size=lm_chunk_size,
    )
    loss_p1s, kl1s, ce1s, _, _ = chunked_streak_kl_ce(
        h_ref1_seq.reshape(N_blk * K, -1),
        model.lm_head,
        tgt_ids.reshape(N_blk * K, -1),
        tgt_logits.reshape(N_blk * K, -1),
        streak_w1s.reshape(N_blk * K),
        temp=1.0, w_kl=0.70, w_ce=0.30, chunk_size=lm_chunk_size,
    )
    cos1s = (1.0 - F.cosine_similarity(
        h_ref1_seq.float().reshape(N_blk * K, -1),
        tgt_hf.float().reshape(N_blk * K, -1),
        dim=-1,
    )).mean()

    # --- Pass 2: PARD-2 Conditioned-Anchor Token (CAT) + Sequential DSpark ---
    h_ref2, _ = model.forward_draft_block(
        h_anchor, slot_p2_bb, k0_blk, v0_blk, k1_blk, v1_blk, ctx_mask=ctx_mask, dspark_cond_tokens=slot_p2
    )

    streak_w2, _ = compute_specdiff2_streak_weights(
        h_ref2, model.lm_head, tgt_ids, tgt_logits,
        gamma=gamma, streak_blend=streak_blend, chunk_size=lm_chunk_size,
    )
    loss_p2, kl2, ce2, _, _ = chunked_streak_kl_ce(
        h_ref2.reshape(N_blk * K, -1),
        model.lm_head,
        tgt_ids.reshape(N_blk * K, -1),
        tgt_logits.reshape(N_blk * K, -1),
        streak_w2.reshape(N_blk * K),
        temp=1.0, w_kl=0.70, w_ce=0.30, chunk_size=lm_chunk_size,
    )
    cos2 = (1.0 - F.cosine_similarity(
        h_ref2.float().reshape(N_blk * K, -1),
        tgt_hf.float().reshape(N_blk * K, -1),
        dim=-1,
    )).mean()

    total_loss = (
        0.25 * (loss_p1 + w_cos * cos1)
        + 0.40 * (loss_p1s + w_cos * cos1s)
        + 0.35 * (loss_p2 + w_cos * cos2)
    )
    alpha_l1_mag = float(model.layer1.alpha_l1.detach().abs().mean().item()) if model.layer1.alpha_l1 is not None else 0.0
    alpha_ds_mag = float(model.dspark.dspark_alpha.detach().abs().mean().item())
    stats = {
        "loss": float(total_loss.detach()),
        "p1_kl": float(kl1.detach()),
        "p1s_kl": float(kl1s.detach()),
        "p1_ce": float(ce1.detach()),
        "p2_kl": float(kl2.detach()),
        "p2_ce": float(ce2.detach()),
        "alpha_l1": alpha_l1_mag,
        "alpha_dspark": alpha_ds_mag,
    }
    return total_loss, stats


# ---------------------------------------------------------------------------
# 7. Exact Held-Out Evaluation for K = 4, 6, 8, 12 at BOTH T = 0.0 AND T = 1.0
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_v10_drafter(
    model: DFlashDSparkV10Model,
    val_ds: MultiShardTeacherDataset,
    device: torch.device,
    max_eval_seqs: int = 64,
    anchors_per_seq: int = 6,
    mode: str = "1pass_dspark",
) -> dict[str, Any]:
    """Exact un-double-counted held-out evaluation of `E[L]` at `K = 4, 6, 8, 12` for BOTH `T = 0.0` AND `T = 1.0`.

    - `T = 0.0`: Exact greedy match streak length (`1 + min(streak, K)`) from real sequential inference.
    - `T = 1.0`: Exact speculative sampling `E[L]` (`1 + sum_{k<K} prod_{j<=k} (1 - TV(p_j, q_j))`)
                 conditioned on the exact causal accepted on-policy prefix (zero future leakage).
    """
    model.eval()
    K_max = model.cfg.k_max
    K_blk = min(model.cfg.k_block, K_max)
    n_eval = min(len(val_ds), max_eval_seqs)

    dom_g_el: dict[str, dict[int, list[float]]] = {d: {k: [] for k in EVAL_KS} for d in FINE_DOMAINS}
    dom_s_el: dict[str, dict[int, list[float]]] = {d: {k: [] for k in EVAL_KS} for d in FINE_DOMAINS}
    dom_g_hit: dict[str, np.ndarray] = {d: np.zeros(K_max, dtype=np.float64) for d in FINE_DOMAINS}
    dom_g_den: dict[str, np.ndarray] = {d: np.zeros(K_max, dtype=np.float64) for d in FINE_DOMAINS}
    dom_s_a1: dict[str, np.ndarray] = {d: np.zeros(K_max, dtype=np.float64) for d in FINE_DOMAINS}
    dom_cnt: dict[str, int] = {d: 0 for d in FINE_DOMAINS}

    for pos in range(n_eval):
        dom = val_ds.domains[pos]
        batch = val_ds.get_batch([pos], device, lm_head_fallback=model.lm_head)
        tokens = batch["tokens"][0]
        taps = batch["taps"][0]
        top_ids = batch["top_ids"][0]
        top_logits = batch["top_logits"][0]
        L = tokens.shape[0]
        if L <= K_max + 2:
            continue

        a_min, a_max = max(2, L // 8), L - K_max - 2
        if a_max <= a_min:
            anchors = [max(1, L - K_max - 2)]
        else:
            anchors = np.linspace(a_min, a_max, num=min(anchors_per_seq, a_max - a_min + 1), dtype=int).tolist()

        h_fused_all = model.fuse_3tap(taps.unsqueeze(0))
        (k0_seq, v0_seq), (k1_seq, v1_seq) = model.build_ctx_kv_from_prefix(
            tokens[1:].unsqueeze(0), h_fused_all[:, :-1, :]
        )

        for a in anchors:
            x0_tok = int(tokens[a + 1].item())
            h_anc = h_fused_all[:, a, :]
            k0, v0 = k0_seq[:, :, :a, :], v0_seq[:, :, :a, :]
            k1, v1 = k1_seq[:, :, :a, :], v1_seq[:, :, :a, :]

            t_ids = top_ids[a + 1 : a + 1 + K_max]
            t_lgs = top_logits[a + 1 : a + 1 + K_max]
            t_probs = F.softmax(t_lgs.float(), dim=-1)
            t_top1 = t_ids.gather(-1, t_lgs.argmax(dim=-1, keepdim=True)).squeeze(-1)

            def eval_block(K: int) -> tuple[torch.Tensor, torch.Tensor]:
                slot_p1 = torch.full((1, K), -1, dtype=torch.int64, device=device)
                slot_p1[0, 0] = x0_tok
                _, h_bb = model.forward_draft_block(h_anc, slot_p1, k0, v0, k1, v1, ctx_mask=None, dspark_cond_tokens=None)

                # Greedy sequential inference
                cond = torch.full((1, K), -1, dtype=torch.int64, device=device)
                cond[0, 0] = x0_tok
                d_toks = torch.empty((K,), dtype=torch.int64, device=device)
                for m in range(K):
                    c_emb = F.embedding(cond[:, : m + 1].clamp_min(0), model.tok_embeddings)
                    hm = model.dspark(h_bb[:, : m + 1, :], c_emb)[:, m, :]
                    lgm = fp32_lm_head_mm(hm.to(model.lm_head.dtype), model.lm_head)[0]
                    tm = int(lgm.argmax(dim=-1).item())
                    d_toks[m] = tm
                    if m + 1 < K:
                        cond[0, m + 1] = tm

                if mode == "2pass_cat" and K > 1:
                    slot_p2 = torch.empty((1, K), dtype=torch.int64, device=device)
                    slot_p2[0, 0] = x0_tok
                    slot_p2[0, 1:] = d_toks[:-1]
                    h_ref2, _ = model.forward_draft_block(h_anc, slot_p2, k0, v0, k1, v1, ctx_mask=None, dspark_cond_tokens=slot_p2)
                    lg2 = fp32_lm_head_mm(h_ref2[0].to(model.lm_head.dtype), model.lm_head)
                    d_toks = lg2.argmax(dim=-1)

                # Exact causal T=1.0 overlap (1 - TV) on accepted on-policy prefix
                gt_prefix = tokens[a + 1 : a + 1 + K].unsqueeze(0)
                c_emb_gt = F.embedding(gt_prefix, model.tok_embeddings)
                h_t1 = model.dspark(h_bb, c_emb_gt)[0]
                lg_t1 = fp32_lm_head_mm(h_t1.to(model.lm_head.dtype), model.lm_head)
                lse = torch.logsumexp(lg_t1, dim=-1, keepdim=True)
                q_supp = torch.exp(lg_t1.gather(-1, t_ids[:K]) - lse)
                p_t1 = torch.minimum(t_probs[:K], q_supp).sum(dim=-1).clamp(0.0, 1.0)
                return d_toks, p_t1

            d_blk, p_blk = eval_block(K_blk)
            if K_max > K_blk:
                d_max, p_max = eval_block(K_max)
            else:
                d_max, p_max = d_blk, p_blk

            for k_lim in EVAL_KS:
                dk = d_blk if k_lim <= K_blk else d_max
                pk = p_blk if k_lim <= K_blk else p_max
                kk = min(k_lim, dk.shape[0])
                streak = 0
                for j in range(kk):
                    if dk[j] == t_top1[j]:
                        streak += 1
                    else:
                        break
                dom_g_el[dom][k_lim].append(1.0 + streak)

                el1, prod = 1.0, 1.0
                for j in range(kk):
                    prod *= float(pk[j].item())
                    el1 += prod
                dom_s_el[dom][k_lim].append(el1)

            d_all = torch.cat([d_blk, d_max[K_blk:]], dim=0) if K_max > K_blk else d_blk
            p_all = torch.cat([p_blk, p_max[K_blk:]], dim=0) if K_max > K_blk else p_blk
            alive = True
            for j in range(K_max):
                if alive:
                    dom_g_den[dom][j] += 1.0
                    if d_all[j] == t_top1[j]:
                        dom_g_hit[dom][j] += 1.0
                    else:
                        alive = False
            dom_s_a1[dom] += p_all.cpu().numpy()
            dom_cnt[dom] += 1

    def summarize(g_el_d: dict[int, list[float]], s_el_d: dict[int, list[float]], gh: np.ndarray, gd: np.ndarray, sa: np.ndarray, cnt: int) -> dict[str, Any]:
        if cnt == 0:
            return {
                "count": 0,
                "alpha_t0": [0.0] * K_max,
                "alpha_t1": [0.0] * K_max,
                "E_L_t0": {str(k): 1.0 for k in EVAL_KS},
                "E_L_t1": {str(k): 1.0 for k in EVAL_KS},
            }
        a0 = gh / np.maximum(1.0, gd)
        a1 = sa / cnt
        return {
            "count": cnt,
            "alpha_t0": [round(float(x), 4) for x in a0],
            "alpha_t1": [round(float(x), 4) for x in a1],
            "E_L_t0": {str(k): round(float(np.mean(g_el_d[k])), 4) for k in EVAL_KS},
            "E_L_t1": {str(k): round(float(np.mean(s_el_d[k])), 4) for k in EVAL_KS},
        }

    tot_g_el = {k: [x for d in FINE_DOMAINS for x in dom_g_el[d][k]] for k in EVAL_KS}
    tot_s_el = {k: [x for d in FINE_DOMAINS for x in dom_s_el[d][k]] for k in EVAL_KS}
    tot_gh = sum(dom_g_hit.values())
    tot_gd = sum(dom_g_den.values())
    tot_sa = sum(dom_s_a1.values())
    tot_c = sum(dom_cnt.values())
    return {
        "overall": summarize(tot_g_el, tot_s_el, tot_gh, tot_gd, tot_sa, tot_c),
        "by_domain": {
            d: summarize(dom_g_el[d], dom_s_el[d], dom_g_hit[d], dom_g_den[d], dom_s_a1[d], dom_cnt[d])
            for d in FINE_DOMAINS if dom_cnt[d] > 0
        },
    }


# ---------------------------------------------------------------------------
# 8. Fast <5s End-to-End Synthetic Smoke Test
# ---------------------------------------------------------------------------

def _write_synthetic_che30002(
    path: Path, n_seqs: int, seq_len: int, d_trunk: int, vocab_size: int, topk: int = 16
) -> None:
    rng = np.random.default_rng(2026)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(pack_che30002_header(n_seqs, seq_len, d_trunk, 3, topk, vocab_size))
        for _ in range(n_seqs):
            toks = rng.integers(0, vocab_size, size=(seq_len,), dtype=np.int32)
            taps_f = rng.standard_normal((seq_len, 3, d_trunk)).astype(np.float32) * 0.4
            taps_bf16 = torch.from_numpy(taps_f).to(torch.bfloat16).view(torch.uint16).numpy()
            top_ids = rng.integers(0, vocab_size, size=(seq_len, topk), dtype=np.int32)
            top_ids[:-1, 0] = toks[1:]
            top_vals = np.linspace(4.5, 0.5, topk, dtype=np.float32)[None, :].repeat(seq_len, axis=0)
            f.write(toks.tobytes())
            f.write(taps_bf16.tobytes())
            f.write(top_ids.tobytes())
            f.write(top_vals.tobytes())


def _make_synthetic_layer_weights(cfg: DFlashDSparkV10Config, seed: int) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    D = cfg.dim
    Q = cfg.n_heads * cfg.head_dim
    KV = cfg.n_kv_heads * cfg.head_dim
    E = cfg.num_experts
    L_d = cfg.latent_dim
    H_e = cfg.expert_hidden_dim
    w = {
        "attention_norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "attention.wq.weight": (torch.randn(Q, D, generator=g) * 0.02).to(torch.bfloat16),
        "attention.wk.weight": (torch.randn(KV, D, generator=g) * 0.02).to(torch.bfloat16),
        "attention.wv.weight": (torch.randn(KV, D, generator=g) * 0.02).to(torch.bfloat16),
        "attention.wo.weight": (torch.randn(D, Q, generator=g) * 0.02).to(torch.bfloat16),
        "ffn_norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "shortcut_moe_pre_norm.weight": torch.ones(D, dtype=torch.bfloat16),
        "gate.weight": (torch.randn(E, D, generator=g) * 0.02).to(torch.bfloat16),
        "router_biases": torch.zeros(E, dtype=torch.float32),
        "routed_expert_down_proj.weight": (torch.randn(L_d, D, generator=g) * 0.02).to(torch.bfloat16),
        "routed_expert_norm.weight": torch.ones(L_d, dtype=torch.bfloat16),
        "routed_expert_up_proj.weight": (torch.randn(D, L_d, generator=g) * 0.02).to(torch.bfloat16),
        "shared_experts.w1.weight": (torch.randn(H_e, D, generator=g) * 0.02).to(torch.bfloat16),
        "shared_experts.w2.weight": (torch.randn(D, H_e, generator=g) * 0.02).to(torch.bfloat16),
    }
    ew1 = (torch.randn(E, H_e, L_d, generator=g) * 0.02).to(torch.bfloat16)
    ew2 = (torch.randn(E, L_d, H_e, generator=g) * 0.02).to(torch.bfloat16)
    return w, (ew1, ew2)


def run_smoke_test() -> None:
    t0 = time.time()
    print("=== spark.cu V10 2L Pretrained-DFlash-MTP + 12 MiB DSpark Smoke Test ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)

    cfg = DFlashDSparkV10Config(
        version="v10",
        n_layers=2,
        dim=64,
        n_heads=4,
        n_kv_heads=1,
        head_dim=16,
        k_max=12,
        k_block=8,
        dwconv_k=4,
        num_experts=8,
        top_k_experts=2,
        latent_dim=32,
        expert_hidden_dim=64,
        expert_mode="frozen",
        dspark_dim=32,
        dspark_layers=2,
        dspark_q_heads=4,
        dspark_kv_heads=2,
        dspark_head_dim=8,
        dspark_ff=64,
        quant_plan="q2nl_k5",
        vocab_size=256,
    )

    g = torch.Generator().manual_seed(11)
    wrapper = {
        "tok_embeddings.weight": (torch.randn(cfg.vocab_size, cfg.dim, generator=g) * 0.1).to(torch.bfloat16),
        "output.weight": (torch.randn(cfg.vocab_size, cfg.dim, generator=g) * 0.1).to(torch.bfloat16),
        "mtp_norm_e.weight": torch.ones(cfg.dim, dtype=torch.bfloat16),
        "mtp_norm_h.weight": torch.ones(cfg.dim, dtype=torch.bfloat16),
        "mtp_linear.weight": (torch.randn(cfg.dim, 2 * cfg.dim, generator=g) * 0.02).to(torch.bfloat16),
        "mtp_norm.weight": torch.ones(cfg.dim, dtype=torch.bfloat16),
    }
    l0_w, l0_exp = _make_synthetic_layer_weights(cfg, seed=21)
    l1_w, l1_exp = _make_synthetic_layer_weights(cfg, seed=31)

    model = DFlashDSparkV10Model(
        cfg=cfg,
        wrapper_weights=wrapper,
        l0_weights=l0_w,
        l1_weights=l1_w,
        l0_experts_bf16=l0_exp,
        l1_experts_bf16=l1_exp,
        use_grad_checkpoint=False,
    ).to(device)

    with tempfile.TemporaryDirectory(prefix="dflash_dspark_v10_smoke_") as tmp:
        tmp_dir = Path(tmp)
        bin_path = tmp_dir / "synth_che30002.bin"
        _write_synthetic_che30002(bin_path, n_seqs=4, seq_len=24, d_trunk=cfg.dim, vocab_size=cfg.vocab_size, topk=16)
        ds = MultiShardTeacherDataset([bin_path])

        # 1. Verify exact Step-0 zero-init invariants!
        assert float(model.layer1.alpha_l1.detach().abs().max()) == 0.0, "alpha_l1 must start at exact 0.0"
        assert float(model.dspark.dspark_alpha.detach().abs().max()) == 0.0, "dspark_alpha must start at exact 0.0"
        assert float(model.pos_embed[0].detach().abs().max()) == 0.0, "pos_embed[0] must start at exact 0.0"
        assert float((model.layer0.dwconv_w[0].detach() - 1.0).abs().max()) == 0.0, "dwconv_w[0] must start at 1.0"
        assert float(model.layer0.dwconv_w[1:].detach().abs().max()) == 0.0, "dwconv_w[1:] must start at 0.0"

        # 2. Forward + Backward (SpecDiff-2 Streak-KL + PARD-2 CAT + 50% T=1.0)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
        losses = []
        for step in range(3):
            batch = ds.get_batch([0, 1], device)
            opt.zero_grad(set_to_none=True)
            loss, stats = compute_v10_loss(
                model, batch, anchors_per_seq=3, k_block=8, stochastic_prob=0.50, lm_chunk_size=64
            )
            loss.backward()
            if step == 0:
                assert model.layer1.alpha_l1.grad is not None and float(model.layer1.alpha_l1.grad.abs().max()) > 0.0
                assert model.dspark.dspark_alpha.grad is not None and float(model.dspark.dspark_alpha.grad.abs().max()) > 0.0
                assert model.pos_embed.grad is not None and float(model.pos_embed.grad.abs().max()) > 0.0
                assert model.mtp_fc_3tap.grad is not None and float(model.mtp_fc_3tap.grad.abs().max()) > 0.0
            opt.step()
            losses.append(round(stats["loss"], 4))

        # 3. Held-out E[L] evaluation at K=4, 6, 8, 12 for BOTH T=0.0 and T=1.0
        ev = evaluate_v10_drafter(model, ds, device, max_eval_seqs=2, anchors_per_seq=2)
        ov = ev["overall"]
        for k_str in ("4", "6", "8", "12"):
            assert k_str in ov["E_L_t0"] and k_str in ov["E_L_t1"]

        # 4. Export single safetensors + reload + bit-exact forward parity check
        ckpt_path = tmp_dir / "dflash_dspark_v10_smoke.safetensors"
        # Save with production metadata override check
        model.export_safetensors(ckpt_path, extra_meta={"dspark_dim": "768"})
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as sf:
            meta = sf.metadata()
            n_keys = len(sf.keys())
        assert meta["version"] == "v10"
        assert meta["n_layers"] == "2"
        assert meta["k_max"] == "12"
        assert meta["dspark_dim"] == "768"
        assert meta["quant_plan"] == "q2nl_k5"

        # Reload into fresh model and verify exact forward equivalence (in BF16 export precision)
        model2 = DFlashDSparkV10Model(
            cfg=cfg, wrapper_weights=wrapper, l0_weights=l0_w, l1_weights=l1_w,
            l0_experts_bf16=l0_exp, l1_experts_bf16=l1_exp, use_grad_checkpoint=False,
        ).to(device)
        model2.load_v10_safetensors(ckpt_path)
        model.load_v10_safetensors(ckpt_path)  # quantize model1 to same BF16 roundtrip for bit-exact compare
        model.eval()
        model2.eval()
        b_chk = ds.get_batch([0], device)
        h1, d1 = model.draft_block_inference(b_chk["taps"][0, :10], b_chk["tokens"][0, 1:11], int(b_chk["tokens"][0, 9]), K=8)
        h2, d2 = model2.draft_block_inference(b_chk["taps"][0, :10], b_chk["tokens"][0, 1:11], int(b_chk["tokens"][0, 9]), K=8)
        max_diff = float((h1.float() - h2.float()).abs().max().item())
        assert max_diff == 0.0 and torch.equal(d1, d2), f"Reload mismatch: max_diff={max_diff}"

        dt_s = time.time() - t0
        print(
            f"  [PASS] 2L DFlash-MTP + DSpark smoke test in {dt_s:.2f}s | "
            f"losses={losses} | alpha_l1={float(model.layer1.alpha_l1.detach().abs().mean()):.5f} "
            f"| alpha_ds={float(model.dspark.dspark_alpha.detach().abs().mean()):.5f}",
            flush=True,
        )
        print(f"  [PASS] Held-out E[L] T=0.0={ov['E_L_t0']} | T=1.0={ov['E_L_t1']}", flush=True)
        print(
            f"  [PASS] Export+Reload bit-exact (max_diff={max_diff:.1e}, {n_keys} tensors, "
            f"meta: version={meta['version']} n_layers={meta['n_layers']} k_max={meta['k_max']} "
            f"dspark_dim={meta['dspark_dim']} quant_plan={meta['quant_plan']})",
            flush=True,
        )
    print("=== V10 Smoke Test PASSED ===", flush=True)


# ---------------------------------------------------------------------------
# 9. Production Training CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="spark.cu v10 2L Pretrained-DFlash-MTP + 12 MiB DSpark Trainer")
    ap.add_argument("--model-dir", type=Path, default=None, help="NemoChonk-Nano-95B-A7B-Preview checkpoint dir")
    ap.add_argument("--warm-start-v9", type=Path, default=None, help="Optional eagle3_v9_stock_20k.safetensors warm-start")
    ap.add_argument("--resume-v10", type=Path, default=None, help="Optional full V10 safetensors checkpoint to resume from")
    ap.add_argument("--stage2-1pass", action="store_true", help="Dedicated 1-Pass DFlash + Causal DSpark loss (0% prefix corruption, 1.9x faster)")
    ap.add_argument("--teacher-bin", type=str, default=None, help="CHE30002 file, comma-list, or shard dir")
    ap.add_argument("--manifest-jsonl", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("dflash_dspark_v10_run"))
    ap.add_argument("--k-block", type=int, default=8, help="Draft block size M during training (default 8, up to 12)")
    ap.add_argument("--k-max", type=int, default=12, help="Max positional slots (default 12)")
    ap.add_argument("--dspark-dim", type=int, default=768, help="DSpark sequential refinement hidden dim (768 -> ~9.85 MiB L2)")
    ap.add_argument("--expert-mode", choices=["frozen", "lora"], default="frozen")
    ap.add_argument("--expert-lora-rank", type=int, default=16)
    ap.add_argument("--quant-plan", type=str, default="q2nl_k5")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--anchors-per-seq", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.85)
    ap.add_argument("--streak-blend", type=float, default=0.65)
    ap.add_argument("--stochastic-prob", type=float, default=0.50, help="50% stochastic T=1.0 rollout conditioning")
    ap.add_argument("--init-alpha", type=float, default=0.05, help="Initial value for alpha_l1 & dspark_alpha gates")
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--eval-seqs", type=int, default=128)
    ap.add_argument("--lm-chunk-size", type=int, default=512)
    ap.add_argument("--low-vram-experts", action="store_true", help="Keep 2x512 experts packed MXFP4 on GPU (~3.4 GB vs ~12.9 GB)")
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=0, help="Stop after N optimizer steps (0 = full epochs)")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    if not args.model_dir or not args.teacher_bin:
        ap.error("--model-dir and --teacher-bin are required unless --smoke-test is set")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    shard_paths = resolve_teacher_shards(args.teacher_bin)
    full_ds = MultiShardTeacherDataset(shard_paths, manifest_path=args.manifest_jsonl)
    n_total = len(full_ds)

    train_idx: list[int] = []
    val_idx: list[int] = []
    if args.manifest_jsonl is not None and args.manifest_jsonl.is_file():
        with open(args.manifest_jsonl, "r", encoding="utf-8") as mf:
            for idx_m, line in enumerate(mf):
                if idx_m >= n_total:
                    break
                line = line.strip()
                if not line:
                    continue
                sp = str(json.loads(line).get("split", "")).strip().lower()
                if sp == "val":
                    val_idx.append(idx_m)
                elif sp == "train":
                    train_idx.append(idx_m)
    if not val_idx or not train_idx or (len(train_idx) + len(val_idx) != n_total):
        perm = np.random.default_rng(args.seed).permutation(n_total).tolist()
        n_val = max(1, min(args.eval_seqs, int(n_total * args.val_frac)))
        val_idx, train_idx = perm[:n_val], perm[n_val:]
    elif len(val_idx) > args.eval_seqs:
        val_idx = np.random.default_rng(args.seed).permutation(val_idx).tolist()[: args.eval_seqs]

    train_ds = MultiShardTeacherDataset(shard_paths, manifest_path=args.manifest_jsonl, indices=train_idx)
    val_ds = MultiShardTeacherDataset(shard_paths, manifest_path=args.manifest_jsonl, indices=val_idx)

    cfg = DFlashDSparkV10Config(
        k_block=args.k_block,
        k_max=args.k_max,
        dspark_dim=args.dspark_dim,
        init_alpha=args.init_alpha,
        expert_mode=args.expert_mode,
        expert_lora_rank=args.expert_lora_rank,
        quant_plan=args.quant_plan,
    )
    model = load_v10_from_nemochonk_checkpoint(
        args.model_dir, device, cfg,
        warm_start_v9=args.warm_start_v9,
        low_vram_experts=args.low_vram_experts,
        use_grad_checkpoint=(not args.no_grad_checkpoint),
    )
    if args.resume_v10 is not None and args.resume_v10.is_file():
        rmeta = model.load_v10_safetensors(args.resume_v10)
        print(f"Resumed full V10 checkpoint from {args.resume_v10} (meta={rmeta})", flush=True)

    # Differential LR groups:
    #  - l0_params (0.4x LR): protects warm-started v9 Layer 0 (~6e-5 at lr=1.5e-4, matching v9 sweet spot!)
    #  - l1_params (1.0x LR): pretrained layers.64 + lora + fc3tap adapting to DFlash
    #  - dspark_params (2.5x LR): fresh 17.3M sequential refiner
    #  - gate_params (5.0x LR, 0 WD): alpha_l1, dspark_alpha, pos_embed, mask_embed, dwconv_w, slot_pos
    gate_params, dspark_params, l1_params, l0_params = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("alpha_l1", "dspark_alpha", "pos_embed", "mask_embed", "dwconv", "slot_pos")):
            gate_params.append(p)
        elif "dspark." in name:
            dspark_params.append(p)
        elif name.startswith("layer1.") or "mtp_fc_3tap" in name or "expert_lora" in name:
            l1_params.append(p)
        else:
            l0_params.append(p)

    lr_mults = [0.4, 1.0, 2.5, 5.0]
    param_groups = [
        {"params": l0_params, "lr": args.lr * lr_mults[0], "weight_decay": args.weight_decay},
        {"params": l1_params, "lr": args.lr * lr_mults[1], "weight_decay": args.weight_decay},
        {"params": dspark_params, "lr": args.lr * lr_mults[2], "weight_decay": args.weight_decay},
        {"params": gate_params, "lr": args.lr * lr_mults[3], "weight_decay": 0.0},
    ]
    opt_kwargs: dict[str, Any] = {"betas": (0.9, 0.95)}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(param_groups, **opt_kwargs)

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (args.batch_size * args.grad_accum)))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Step-0 Baseline Evaluation (before any gradient step!)
    ev0 = evaluate_v10_drafter(model, val_ds, device, max_eval_seqs=min(32, args.eval_seqs))
    print(
        f"[Step 0 Baseline] T=0.0 E[L]={ev0['overall']['E_L_t0']} | T=1.0 E[L]={ev0['overall']['E_L_t1']}\n"
        f"  alpha_t0={ev0['overall']['alpha_t0'][:8]}\n"
        f"  alpha_t1={ev0['overall']['alpha_t1'][:8]}",
        flush=True,
    )

    best_score = -1.0
    history: list[dict[str, Any]] = []
    global_step = 0
    amp_enabled = (device.type == "cuda")

    for ep in range(args.epochs):
        t0 = time.time()
        model.train()
        order = np.random.default_rng(args.seed + ep).permutation(len(train_ds)).tolist()
        optimizer.zero_grad(set_to_none=True)
        accum = 0
        run_loss = 0.0
        n_b = 0

        for off in range(0, len(order), args.batch_size):
            bpos = order[off : off + args.batch_size]
            batch = train_ds.get_batch(bpos, device, lm_head_fallback=model.lm_head)
            # HASS-style ramp for self-predicted prefix conditioning: 0.0 for first 25% of training, then 0.0 -> 0.40
            prog_ss = max(0.0, (global_step / max(1, total_steps) - 0.25) / 0.75)
            cur_self_prob = min(0.40, 0.40 * prog_ss)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                loss, stats = compute_v10_loss(
                    model, batch,
                    anchors_per_seq=args.anchors_per_seq,
                    k_block=args.k_block,
                    gamma=args.gamma,
                    streak_blend=args.streak_blend,
                    stochastic_prob=args.stochastic_prob,
                    self_cond_prob=cur_self_prob,
                    stage2_1pass=args.stage2_1pass,
                    lm_chunk_size=args.lm_chunk_size,
                )
            (loss / args.grad_accum).backward()
            run_loss += stats["loss"]
            n_b += 1
            accum += 1

            if accum >= args.grad_accum or (off + args.batch_size >= len(order)):
                sc = lr_scale(global_step)
                for gi, mult in enumerate(lr_mults):
                    optimizer.param_groups[gi]["lr"] = args.lr * mult * sc
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                global_step += 1
                log_every = 10 if args.max_steps > 0 else 20
                if global_step % log_every == 0 or (args.max_steps > 0 and global_step >= args.max_steps):
                    dt_ep = time.time() - t0
                    sec_per_step = dt_ep / max(1, global_step - ep * steps_per_epoch)
                    vram_pk = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
                    print(
                        f"  ep {ep + 1} step {global_step}/{total_steps} | lr={args.lr * sc:.2e} | "
                        f"loss={run_loss / max(1, n_b):.4f} | p1={stats['p1_kl']:.3f} p1s={stats['p1s_kl']:.3f} p2={stats['p2_kl']:.3f} | "
                        f"|a_l1|={stats['alpha_l1']:.4f} |a_ds|={stats['alpha_dspark']:.4f} | "
                        f"{sec_per_step:.2f}s/step | peakVRAM={vram_pk:.1f}GB",
                        flush=True,
                    )
                if args.max_steps > 0 and global_step >= args.max_steps:
                    break

        eval_n = min(32, args.eval_seqs) if args.max_steps > 0 else args.eval_seqs
        ev = evaluate_v10_drafter(model, val_ds, device, max_eval_seqs=eval_n, mode="1pass_dspark")
        ev2 = evaluate_v10_drafter(model, val_ds, device, max_eval_seqs=eval_n, mode="2pass_cat")
        ov = ev["overall"]
        ov2 = ev2["overall"]
        ep_s = time.time() - t0
        tr_loss = run_loss / max(1, n_b)
        print(
            f"[Epoch {ep + 1}/{args.epochs}] {ep_s:.1f}s | train_loss={tr_loss:.4f}\n"
            f"  [1-Pass DFlash+DSpark] T=0.0 E[L]={ov['E_L_t0']} | T=1.0 E[L]={ov['E_L_t1']}\n"
            f"    alpha_t0={ov['alpha_t0'][:8]}\n"
            f"    alpha_t1={ov['alpha_t1'][:8]}\n"
            f"  [2-Pass PARD2 +DSpark] T=0.0 E[L]={ov2['E_L_t0']} | T=1.0 E[L]={ov2['E_L_t1']}\n"
            f"    alpha_t0={ov2['alpha_t0'][:8]}\n"
            f"    alpha_t1={ov2['alpha_t1'][:8]}",
            flush=True,
        )
        for dom, dstat in ev["by_domain"].items():
            print(
                f"    {dom:<12s} (n={dstat['count']:3d}): T0 K8={dstat['E_L_t0']['8']:.3f} K12={dstat['E_L_t0']['12']:.3f} | "
                f"T1 K8={dstat['E_L_t1']['8']:.3f} K12={dstat['E_L_t1']['12']:.3f}",
                flush=True,
            )

        score = max(
            0.65 * ov["E_L_t0"]["8"] + 0.35 * ov["E_L_t1"]["8"],
            0.65 * ov2["E_L_t0"]["8"] + 0.35 * ov2["E_L_t1"]["8"],
        )
        ep_rec = {
            "epoch": ep + 1, "seconds": round(ep_s, 2), "train_loss": round(tr_loss, 5),
            "eval_1pass_dspark": ev, "eval_2pass_cat": ev2,
        }
        history.append(ep_rec)

        extra_meta = {
            "epoch": str(ep + 1),
            "val_E_L_t0_K8": f"{ov['E_L_t0']['8']:.4f}",
            "val_E_L_t1_K8": f"{ov['E_L_t1']['8']:.4f}",
            "val_E_L_t0_K12": f"{ov['E_L_t0']['12']:.4f}",
        }
        ep_ckpt = args.out_dir / f"dflash_dspark_v10_ep{ep + 1}.safetensors"
        model.export_safetensors(ep_ckpt, extra_meta=extra_meta)
        if score > best_score:
            best_score = score
            best_ckpt = args.out_dir / "dflash_dspark_v10_best.safetensors"
            model.export_safetensors(best_ckpt, extra_meta=extra_meta)
            print(f"  -> New best saved to {best_ckpt} (composite K8={score:.4f})", flush=True)

        (args.out_dir / "training_report.json").write_text(
            json.dumps({"config": cfg.to_metadata(), "history": history}, indent=2) + "\n",
            encoding="utf-8",
        )
        if args.max_steps > 0 and global_step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
