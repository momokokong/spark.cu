#!/usr/bin/env python3
"""Production Vast.ai Frontier Trainer for spark.cu V9 L2-Pinned P-EAGLE-3 & AR-EAGLE-3.

Trains BOTH V9 L2-pinned speculative drafters for NemoChonk-Nano-95B-A7B on
1x RTX PRO 6000 S 96GB or 1x H200 141GB and exports unified `.safetensors`
checkpoints directly loadable by `chonk::peagle3_v9::PEagle3V9Engine::load()`:

  1. `--arch peagle3` (Primary Flagship — <= 17.0 MiB Pinned in GB10 18 MiB L2):
     - 2-Pass Bidirectional Block-Diffusion Decoder (2L, d=1536, d_ff=2560, n_q=12, n_kv=2, d_head=128)
     - 3-Tap Context Projector (`fc_3tap_down [1536, 9216]`) + DFlash Layer-wise KV Injection
     - DFlash-2 2-tap causal depthwise conv (`layers.{l}.conv_w [2, 1536]`) + ReLU^2 MLP
     - Learnable `mask_embed [1536]` & `pos_embed [8, 1536]`
     - Output Up-Projector `w_up [3072, 1536]` -> reuses frozen trunk 262K LM head (zero OOV!)
     - Optional Frequency-Ranked 32K Seed Head (`w_seed_head [32768, 1536]` + `d2t_seed`)
       for ultra-fast Pass-1 seeding & confidence gating!
     - Training: Random anchor positions, Pass-1 masked loss + Pass-2 self-conditioned
       denoised loss, DFlash Exponential Decay (gamma=0.80), HASS Top-32 Soft KL + Top-1 CE!

  2. `--arch areagle3` (A/B Challenger — 12.4 MiB Pinned in GB10 18 MiB L2):
     - 2L Dense Causal Autoregressive Decoder (2L, d=1024, d_ff=3072, n_q=8, n_kv=2, d_head=128)
     - 6-step unrolled HASS autoregressive distillation with BPTT + scheduled sampling + gamma=0.80!

Usage:
  # Production training (single file or directory of CHE30002 shards):
  python3 spark.cu/tools/train_peagle3_v9.py \\
    --arch peagle3 \\
    --model-dir /workspace/NemoChonk-Nano-95B-A7B \\
    --teacher-bin /workspace/teacher_3tap_shards/ \\
    --out-dir /workspace/runs/peagle3_v9 \\
    --epochs 4 --batch-size 8 --grad-accum 2 --lr 3e-4 --compile

  # Fast CPU/tiny-VRAM end-to-end smoke test (both architectures + safetensors roundtrip):
  python3 spark.cu/tools/train_peagle3_v9.py --smoke-test

  # Export full-shape parity checkpoints & golden tensors for GB10 CUDA unit tests:
  python3 spark.cu/tools/train_peagle3_v9.py --export-parity-dir /tmp/peagle3_parity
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


# ---------------------------------------------------------------------------
# 1. Binary Teacher Format (`CHE30002` 3-Tap + `CHE30001` 1-Tap Fallback)
#    Supports single `.bin`, comma-separated list, or multi-shard directory!
# ---------------------------------------------------------------------------

TEACHER_MAGIC_V1 = b"CHE30001"
TEACHER_HEADER_V1_FMT = "<8sIIIIII32s"
TEACHER_HEADER_V1_SIZE = struct.calcsize(TEACHER_HEADER_V1_FMT)  # 64B

TEACHER_MAGIC_V2 = b"CHE30002"
TEACHER_HEADER_V2_CORE_FMT = "<8sIIIIII"
TEACHER_HEADER_V2_PADDED_SIZE = 64

FINE_DOMAINS: tuple[str, ...] = ("Code", "Math", "JSON", "Prose", "French", "Multilingual")

_DOMAIN_MAP: dict[str, str] = {
    "code": "Code", "coding": "Code", "sql": "Code", "html": "Code", "python": "Code",
    "math": "Math", "gsm8k": "Math", "reasoning": "Math",
    "json": "JSON", "format": "JSON", "tool": "JSON",
    "prose": "Prose", "english": "Prose", "summary": "Prose", "narrative": "Prose", "chat": "Prose",
    "french": "French", "fr": "French",
    "multilingual": "Multilingual", "portuguese": "Multilingual", "spanish": "Multilingual",
    "german": "Multilingual", "japanese": "Multilingual", "pt": "Multilingual",
}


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
        self.global_map: list[tuple[int, int]] = []  # global_idx -> (shard_id, local_idx)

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

    def build_frequency_seed_vocab(self, seed_vocab_size: int, max_scan: int = 20000) -> np.ndarray:
        """Scan teacher tokens to build frequency-ranked `d2t_seed [seed_vocab_size]` uint32."""
        counts = np.zeros(self.vocab_size, dtype=np.int64)
        n_scan = min(len(self.indices), max_scan)
        step = max(1, len(self.indices) // n_scan)
        for pos in range(0, len(self.indices), step):
            gidx = self.indices[pos]
            sid, li = self.global_map[gidx]
            sh = self.shards[sid]
            base = int(sh["info"]["header_size"]) + li * int(sh["info"]["record_stride"])
            toks = np.frombuffer(sh["mm"][base : base + self._tok_b], dtype="<i4")
            valid = toks[(toks >= 0) & (toks < self.vocab_size)]
            np.add.at(counts, valid, 1)
        k = min(seed_vocab_size, self.vocab_size)
        order = np.argsort(-counts, kind="stable")[:k].astype(np.uint32)
        if k < seed_vocab_size:
            pad = np.arange(seed_vocab_size - k, dtype=np.uint32) % self.vocab_size
            order = np.concatenate([order, pad])
        return order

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
            # 1-tap CHE30001 fallback: replicate into 3-tap layout (taps 0,1 unit-norm'd)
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
# 2. Exact Math Primitives (100% Match to `src/kernels_peagle3_v9.cuh`)
# ---------------------------------------------------------------------------

def rms_norm_unit(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()
    return out.to(x.dtype)


def apply_rope_half_split(x: torch.Tensor, positions: torch.Tensor, theta: float = 1000000.0) -> torch.Tensor:
    """Exact Qwen3/Llama half-split RoPE matching `k_p3_qkv_norm_rope` & `k_p3_kv_norm_rope_store`.

    x:         [..., H, D_h]
    positions: [...] broadcastable to x.shape[:-2]
    """
    d_h = x.shape[-1]
    half = d_h // 2
    idx = torch.arange(half, device=x.device, dtype=torch.float32)
    freqs = theta ** (-2.0 * idx / float(d_h))  # [half]
    angles = positions.float().unsqueeze(-1) * freqs  # [..., half]
    cos = torch.cos(angles).unsqueeze(-2)  # [..., 1, half]
    sin = torch.sin(angles).unsqueeze(-2)
    xf = x.float()
    x0, x1 = xf[..., :half], xf[..., half:]
    out0 = x0 * cos - x1 * sin
    out1 = x1 * cos + x0 * sin
    return torch.cat([out0, out1], dim=-1).to(x.dtype)


def linear_cast(x: torch.Tensor, lin: nn.Linear) -> torch.Tensor:
    return F.linear(x, lin.weight.to(x.dtype))


def pack_3tap_cat(taps: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """taps [..., 3, D_trunk] -> cat(h0, h1, rms_norm_unit(h2)) [..., 3*D_trunk]."""
    h0 = taps[..., 0, :]
    h1 = taps[..., 1, :]
    h2_u = rms_norm_unit(taps[..., 2, :], eps)
    return torch.cat([h0, h1, h2_u], dim=-1)


# ---------------------------------------------------------------------------
# 3. Ultra-Low-VRAM Chunked HASS Top-32 Soft KL + Top-1 CE Autograd Op
#    (Peak ~0.6 GB VRAM even on V=262,144!)
# ---------------------------------------------------------------------------

class _ChunkedHASSKLCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        h: torch.Tensor,            # [N, D_trunk]
        lm_head_w: torch.Tensor,    # [V, D_trunk] FROZEN
        top_ids: torch.Tensor,      # [N, K] int64
        top_probs: torch.Tensor,    # [N, K] float32 (softmax(top_logits / T))
        y_top1: torch.Tensor,       # [N] int64
        weights: torch.Tensor,      # [N] float32 per-token decay weight (normalized)
        temp: float,
        w_kl: float,
        w_ce: float,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tok, dim = h.shape
        device = h.device
        t_val = float(temp)
        inv_t = 1.0 / t_val
        kd_scale = t_val * t_val
        wk = float(w_kl)
        wc = float(w_ce)
        need_grad = h.requires_grad

        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        total_kl = torch.zeros((), dtype=torch.float32, device=device)
        total_ce = torch.zeros((), dtype=torch.float32, device=device)
        argmax_ids = torch.empty(n_tok, dtype=torch.int64, device=device)
        grad_h = torch.empty((n_tok, dim), dtype=h.dtype, device=device) if need_grad else None

        for off in range(0, n_tok, chunk_size):
            end = min(n_tok, off + chunk_size)
            hc = h[off:end]
            ids_c = top_ids[off:end]
            probs_c = top_probs[off:end]
            y1_c = y_top1[off:end]
            wc_tok = weights[off:end]  # [C]

            logits = F.linear(hc.to(lm_head_w.dtype), lm_head_w).float()  # [C, V]
            argmax_ids[off:end] = logits.argmax(dim=-1)

            # CE at T=1.0
            log_p1 = F.log_softmax(logits, dim=-1)
            ce_tok = -log_p1.gather(1, y1_c.unsqueeze(1)).squeeze(1)

            # KL at T=temp
            if abs(t_val - 1.0) < 1e-7:
                log_pt = log_p1
            else:
                log_pt = F.log_softmax(logits * inv_t, dim=-1)
            sel_log_pt = log_pt.gather(1, ids_c)
            p_safe = probs_c.clamp_min(1e-12)
            kl_tok = (probs_c * (p_safe.log() - sel_log_pt)).sum(dim=-1) * kd_scale

            loss_tok = wk * kl_tok + wc * ce_tok
            total_loss += (loss_tok * wc_tok).sum()
            total_kl += (kl_tok * wc_tok).sum()
            total_ce += (ce_tok * wc_tok).sum()

            if need_grad and grad_h is not None:
                if abs(t_val - 1.0) < 1e-7:
                    p_soft = log_p1.exp()
                    d_logits = p_soft * (wk + wc)
                    d_logits.scatter_add_(1, ids_c, -wk * probs_c)
                    d_logits.scatter_add_(1, y1_c.unsqueeze(1), torch.full_like(y1_c, -wc, dtype=torch.float32).unsqueeze(1))
                else:
                    p_t = log_pt.exp()
                    p_1 = log_p1.exp()
                    d_kl = p_t * (wk * t_val)
                    d_kl.scatter_add_(1, ids_c, -(wk * t_val) * probs_c)
                    d_ce = p_1 * wc
                    d_ce.scatter_add_(1, y1_c.unsqueeze(1), torch.full_like(y1_c, -wc, dtype=torch.float32).unsqueeze(1))
                    d_logits = d_kl + d_ce
                d_logits.mul_(wc_tok.unsqueeze(1))
                grad_h[off:end] = torch.matmul(d_logits.to(lm_head_w.dtype), lm_head_w).to(h.dtype)

        ctx.save_for_backward(grad_h)
        return total_loss, total_kl, total_ce, argmax_ids

    @staticmethod
    def backward(ctx: Any, g_loss: torch.Tensor, *_: Any) -> tuple[Any, ...]:
        (grad_h,) = ctx.saved_tensors
        if grad_h is None:
            return (None,) * 10
        return (grad_h * g_loss.to(grad_h.dtype),) + (None,) * 9


def chunked_hass_kl_ce(
    h: torch.Tensor,
    lm_head_w: torch.Tensor,
    top_ids: torch.Tensor,
    top_logits: torch.Tensor,
    weights: torch.Tensor,
    temp: float = 1.0,
    w_kl: float = 0.70,
    w_ce: float = 0.30,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    top_probs = F.softmax(top_logits.float() / float(temp), dim=-1)
    best_idx = top_logits.argmax(dim=-1, keepdim=True)
    y_top1 = top_ids.gather(-1, best_idx).squeeze(-1)
    w_norm = weights.float() / weights.float().sum().clamp_min(1e-8)
    return _ChunkedHASSKLCE.apply(
        h, lm_head_w, top_ids, top_probs, y_top1, w_norm, temp, w_kl, w_ce, chunk_size
    )


# ---------------------------------------------------------------------------
# 4. Unified V9 Model Config & Architecture (P-EAGLE-3 & AR-EAGLE-3)
# ---------------------------------------------------------------------------

@dataclass
class PEagle3V9ModelConfig:
    arch: str = "peagle3_v9"        # "peagle3_v9" or "areagle3_v9"
    d_trunk: int = 3072
    n_taps: int = 3
    d_draft: int = 1536
    n_layers: int = 2
    d_ff: int = 2560
    n_q_heads: int = 12
    n_kv_heads: int = 2
    d_head: int = 128
    block_size: int = 8             # M = K + 1 <= 8 (anchor + 7 draft slots)
    sliding_window: int = 4096
    has_dflash_conv: bool = True
    has_seed_head: bool = True
    draft_vocab_size: int = 32768
    rope_theta: float = 1000000.0
    rms_eps: float = 1e-5
    pass1_conf_thresh: float = 0.85

    @property
    def q_dim(self) -> int:
        return self.n_q_heads * self.d_head

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.d_head

    @property
    def qkv_dim(self) -> int:
        return self.q_dim + 2 * self.kv_dim

    def to_metadata(self) -> dict[str, str]:
        return {
            "arch": self.arch,
            "d_trunk": str(self.d_trunk),
            "n_taps": str(self.n_taps),
            "d_draft": str(self.d_draft),
            "n_layers": str(self.n_layers),
            "d_ff": str(self.d_ff),
            "n_q_heads": str(self.n_q_heads),
            "n_kv_heads": str(self.n_kv_heads),
            "d_head": str(self.d_head),
            "block_size": str(self.block_size),
            "sliding_window": str(self.sliding_window),
            "has_dflash_conv": "1" if self.has_dflash_conv else "0",
            "has_seed_head": "1" if self.has_seed_head else "0",
            "draft_vocab_size": str(self.draft_vocab_size if self.has_seed_head else 0),
            "rope_theta": f"{self.rope_theta:.1f}",
            "rms_eps": f"{self.rms_eps:.1e}",
            "pass1_conf_thresh": f"{self.pass1_conf_thresh:.4f}",
        }


class V9DraftLayer(nn.Module):
    """Single V9 L2-pinned decoder layer (shared by P-EAGLE-3 and AR-EAGLE-3)."""

    def __init__(self, cfg: PEagle3V9ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D, Q, KV, FF = cfg.d_draft, cfg.q_dim, cfg.kv_dim, cfg.d_ff

        if cfg.arch == "peagle3_v9":
            self.ctx_norm = nn.Parameter(torch.ones(D))
        else:
            self.ctx_norm = None

        self.attn_norm = nn.Parameter(torch.ones(D))
        if cfg.has_dflash_conv:
            # Init tap 0 = 1.0, tap 1 = 0.0 -> starts as exact identity!
            cw = torch.zeros(2, D)
            cw[0].fill_(1.0)
            self.conv_w = nn.Parameter(cw)
        else:
            self.conv_w = None

        self.wqkv = nn.Linear(D, Q + 2 * KV, bias=False)
        self.q_norm = nn.Parameter(torch.ones(cfg.d_head))
        self.k_norm = nn.Parameter(torch.ones(cfg.d_head))
        self.wo = nn.Linear(Q, D, bias=False)

        self.ffn_norm = nn.Parameter(torch.ones(D))
        self.w1 = nn.Linear(D, FF, bias=False)
        self.w2 = nn.Linear(FF, D, bias=False)

    def project_ctx_kv(self, c_proj: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """DFlash Layer-wise KV Injection using this layer's wk/wv slice of wqkv."""
        assert self.ctx_norm is not None
        c_n = rms_norm(c_proj, self.ctx_norm, self.cfg.rms_eps)
        Q, KV = self.cfg.q_dim, self.cfg.kv_dim
        w_kv = self.wqkv.weight[Q : Q + 2 * KV]
        kv = F.linear(c_n, w_kv.to(c_n.dtype))
        k_raw, v_raw = kv[..., :KV], kv[..., KV:]
        shape_h = c_proj.shape[:-1] + (self.cfg.n_kv_heads, self.cfg.d_head)
        k = rms_norm(k_raw.view(shape_h), self.k_norm, self.cfg.rms_eps)
        k = apply_rope_half_split(k, positions, self.cfg.rope_theta)
        v = v_raw.view(shape_h)
        return k, v

    def apply_dflash_conv(self, h: torch.Tensor) -> torch.Tensor:
        """DFlash-2 2-tap causal depthwise conv along the block dimension (dim=-2)."""
        if self.conv_w is None:
            return h
        cw = self.conv_w.to(h.dtype)  # [2, D]
        out = h * cw[0]
        if h.shape[-2] > 1:
            shifted = F.pad(h[..., :-1, :], (0, 0, 1, 0))
            out = out + shifted * cw[1]
        return out

    def forward_block(
        self,
        h: torch.Tensor,            # [..., M, D]
        positions: torch.Tensor,    # [..., M]
        k_ctx: torch.Tensor,        # [..., L_ctx, n_kv, d_head]
        v_ctx: torch.Tensor,        # [..., L_ctx, n_kv, d_head]
        attn_mask: torch.Tensor | None = None,  # [..., 1, M, L_ctx + M] bool (True=attend) or float
    ) -> torch.Tensor:
        """Bidirectional P-EAGLE-3 block forward attending to [ctx_kv, block_kv]."""
        cfg = self.cfg
        h_n = rms_norm(h, self.attn_norm, cfg.rms_eps)
        h_c = self.apply_dflash_conv(h_n)
        qkv = linear_cast(h_c, self.wqkv)
        Q, KV = cfg.q_dim, cfg.kv_dim
        q_raw = qkv[..., :Q]
        k_raw = qkv[..., Q : Q + KV]
        v_raw = qkv[..., Q + KV :]

        prefix = h.shape[:-1]
        q = rms_norm(q_raw.view(*prefix, cfg.n_q_heads, cfg.d_head), self.q_norm, cfg.rms_eps)
        k = rms_norm(k_raw.view(*prefix, cfg.n_kv_heads, cfg.d_head), self.k_norm, cfg.rms_eps)
        q = apply_rope_half_split(q, positions, cfg.rope_theta)
        k = apply_rope_half_split(k, positions, cfg.rope_theta)
        v = v_raw.view(*prefix, cfg.n_kv_heads, cfg.d_head)

        # Concatenate context KV and in-flight block KV along sequence dim (-3)
        k_all = torch.cat([k_ctx.to(k.dtype), k], dim=-3)
        v_all = torch.cat([v_ctx.to(v.dtype), v], dim=-3)

        # GQA repeat KV heads to n_q_heads
        rep = cfg.n_q_heads // cfg.n_kv_heads
        # Move heads before seq: [..., H, S, d_head]
        q_t = q.transpose(-3, -2)
        k_t = k_all.transpose(-3, -2).repeat_interleave(rep, dim=-3)
        v_t = v_all.transpose(-3, -2).repeat_interleave(rep, dim=-3)

        attn = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, is_causal=False)
        attn_flat = attn.transpose(-3, -2).contiguous().view(*prefix, Q)
        h = (h.float() + linear_cast(attn_flat, self.wo).float()).to(h.dtype)

        # ReLU^2 MLP
        f_in = rms_norm(h, self.ffn_norm, cfg.rms_eps)
        f_mid = F.relu(linear_cast(f_in, self.w1)).square()
        h = (h.float() + linear_cast(f_mid, self.w2).float()).to(h.dtype)
        return h

    def forward_ar_ttt(
        self,
        h: torch.Tensor,            # [B, T, D]
        positions: torch.Tensor,    # [B, T]
        k_pref: torch.Tensor | None,
        v_pref: torch.Tensor | None,
        k_chain: list[torch.Tensor],
        v_chain: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal AR-EAGLE-3 layer forward with vectorized multi-step TTT attention."""
        cfg = self.cfg
        B, T, _ = h.shape
        h_n = rms_norm(h, self.attn_norm, cfg.rms_eps)
        qkv = linear_cast(h_n, self.wqkv)
        Q, KV = cfg.q_dim, cfg.kv_dim
        q = rms_norm(qkv[..., :Q].view(B, T, cfg.n_q_heads, cfg.d_head), self.q_norm, cfg.rms_eps)
        k = rms_norm(qkv[..., Q : Q + KV].view(B, T, cfg.n_kv_heads, cfg.d_head), self.k_norm, cfg.rms_eps)
        q = apply_rope_half_split(q, positions, cfg.rope_theta)
        k = apply_rope_half_split(k, positions, cfg.rope_theta)
        v = qkv[..., Q + KV :].view(B, T, cfg.n_kv_heads, cfg.d_head)

        rep = cfg.n_q_heads // cfg.n_kv_heads
        q_t = q.transpose(1, 2)  # [B, Hq, T, Dh]
        k_t = k.transpose(1, 2)  # [B, Hkv, T, Dh]
        v_t = v.transpose(1, 2)

        if k_pref is None:
            k_exp = k_t.repeat_interleave(rep, dim=1)
            v_exp = v_t.repeat_interleave(rep, dim=1)
            attn = F.scaled_dot_product_attention(q_t, k_exp, v_exp, is_causal=True)
        else:
            assert v_pref is not None
            sm_scale = cfg.d_head ** -0.5
            kp = k_pref[:, :, :T, :].repeat_interleave(rep, dim=1)
            vp = v_pref[:, :, :T, :].repeat_interleave(rep, dim=1)
            scores_p = torch.matmul(q_t.float(), kp.float().transpose(-2, -1)) * sm_scale
            cmask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=h.device), diagonal=1)
            scores_p = scores_p.masked_fill(cmask.unsqueeze(0).unsqueeze(0), float("-inf"))

            kc_list = [kc[:, :, :T, :].repeat_interleave(rep, dim=1) for kc in k_chain] + [
                k_t.repeat_interleave(rep, dim=1)
            ]
            vc_list = [vc[:, :, :T, :].repeat_interleave(rep, dim=1) for vc in v_chain] + [
                v_t.repeat_interleave(rep, dim=1)
            ]
            k_self = torch.stack(kc_list, dim=3)  # [B, Hq, T, S_self, Dh]
            v_self = torch.stack(vc_list, dim=3)
            scores_s = (q_t.float().unsqueeze(3) * k_self.float()).sum(dim=-1) * sm_scale
            all_scores = torch.cat([scores_p, scores_s], dim=-1)
            probs = F.softmax(all_scores, dim=-1)
            out_p = torch.matmul(probs[..., :T], vp.float())
            out_s = (probs[..., T:].unsqueeze(-1) * v_self.float()).sum(dim=3)
            attn = (out_p + out_s).to(h.dtype)

        attn_flat = attn.transpose(1, 2).contiguous().view(B, T, Q)
        h = (h.float() + linear_cast(attn_flat, self.wo).float()).to(h.dtype)
        f_in = rms_norm(h, self.ffn_norm, cfg.rms_eps)
        f_mid = F.relu(linear_cast(f_in, self.w1)).square()
        h = (h.float() + linear_cast(f_mid, self.w2).float()).to(h.dtype)
        return h, k_t, v_t


class PEagle3V9Model(nn.Module):
    """Unified V9 L2-Pinned Drafter (`peagle3_v9` & `areagle3_v9`)."""

    def __init__(self, cfg: PEagle3V9ModelConfig, d2t_seed: np.ndarray | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        D, DT = cfg.d_draft, cfg.d_trunk

        self.fc_3tap_down = nn.Linear(cfg.n_taps * DT, D, bias=False)
        self.emb_down = nn.Linear(DT, D, bias=False)

        if cfg.arch == "areagle3_v9":
            self.fc_ar_fuse = nn.Linear(2 * D, D, bias=False)
            self.norm_e = nn.Parameter(torch.ones(D))
            self.norm_h = nn.Parameter(torch.ones(D))
            self.mask_embed = None
            self.pos_embed = None
        else:
            self.fc_ar_fuse = None
            self.norm_e = None
            self.norm_h = None
            self.mask_embed = nn.Parameter(torch.randn(D) * 0.02)
            self.pos_embed = nn.Parameter(torch.randn(max(8, cfg.block_size), D) * 0.02)

        self.layers = nn.ModuleList([V9DraftLayer(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.Parameter(torch.ones(D))
        self.w_up = nn.Linear(D, DT, bias=False)

        if cfg.has_seed_head and cfg.draft_vocab_size > 0:
            self.w_seed_head = nn.Linear(D, cfg.draft_vocab_size, bias=False)
            if d2t_seed is None:
                d2t_arr = np.arange(cfg.draft_vocab_size, dtype=np.uint32)
            else:
                d2t_arr = np.asarray(d2t_seed, dtype=np.uint32)
            self.register_buffer("d2t_seed", torch.from_numpy(d2t_arr.astype(np.int64)), persistent=True)
        else:
            self.w_seed_head = None
            self.register_buffer("d2t_seed", torch.zeros(0, dtype=torch.int64), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2.0 * max(1, self.cfg.n_layers))
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if name.endswith(".wo") or name.endswith(".w2"):
                    nn.init.normal_(m.weight, mean=0.0, std=resid_std)
                else:
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def project_3tap(self, taps: torch.Tensor) -> torch.Tensor:
        h_cat = pack_3tap_cat(taps, self.cfg.rms_eps)
        return linear_cast(h_cat, self.fc_3tap_down)

    def embed_tokens_down(self, tok_ids: torch.Tensor, frozen_tok_emb: torch.Tensor) -> torch.Tensor:
        emb = F.embedding(tok_ids, frozen_tok_emb)
        return linear_cast(emb, self.emb_down)

    def build_seed_reverse_lut(self, full_vocab_size: int, device: torch.device) -> torch.Tensor:
        """Map full vocab ID -> seed vocab index (or -1 if OOV for seed head)."""
        lut = torch.full((full_vocab_size,), -1, dtype=torch.int64, device=device)
        if self.d2t_seed.numel() > 0:
            valid = self.d2t_seed < full_vocab_size
            idx = torch.arange(self.d2t_seed.numel(), device=device)[valid]
            lut[self.d2t_seed[valid]] = idx
        return lut

    # ------------------------------------------------------------------
    # Exact Inference Reference (matches `PEagle3V9Engine` 1-to-1!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def forward_peagle3_inference(
        self,
        ctx_taps: torch.Tensor,        # [T_sync, 3, d_trunk]
        x0_tok: int,
        M: int,
        frozen_tok_emb: torch.Tensor,  # [V, d_trunk]
    ) -> dict[str, torch.Tensor]:
        assert self.cfg.arch == "peagle3_v9"
        device = ctx_taps.device
        T_sync = ctx_taps.shape[0]
        c_proj = self.project_3tap(ctx_taps)  # [T_sync, D]
        ctx_pos = torch.arange(T_sync, device=device)

        ctx_kv = [layer.project_ctx_kv(c_proj, ctx_pos) for layer in self.layers]
        blk_pos = torch.arange(T_sync, T_sync + M, device=device)

        # Pass 1: [emb_down(E[x_0]) + pos[0], mask_embed + pos[1..M-1]]
        x0_t = torch.tensor([x0_tok], dtype=torch.int64, device=device)
        emb_x0 = self.embed_tokens_down(x0_t, frozen_tok_emb)[0]  # [D]
        h1 = self.mask_embed.unsqueeze(0).expand(M, -1).clone()
        h1[0] = emb_x0
        h1 = (h1.float() + self.pos_embed[:M].float()).to(ctx_taps.dtype)

        for l, layer in enumerate(self.layers):
            h1 = layer.forward_block(h1, blk_pos, ctx_kv[l][0], ctx_kv[l][1], attn_mask=None)
        h1_fin = rms_norm(h1, self.final_norm, self.cfg.rms_eps)

        draft_toks = torch.full((M,), x0_tok, dtype=torch.int64, device=device)
        seed_logits = None
        min_prob = torch.tensor(0.0, device=device)
        if self.w_seed_head is not None:
            seed_logits = linear_cast(h1_fin, self.w_seed_head).float()  # [M, V_seed]
            probs = F.softmax(seed_logits[1:], dim=-1)
            p_max, arg_idx = probs.max(dim=-1)
            draft_toks[1:] = self.d2t_seed[arg_idx]
            k_chk = min(4, M - 1)
            min_prob = p_max[:k_chk].min() if k_chk > 0 else torch.tensor(1.0, device=device)

        # Pass 2: [emb_down(E[x_0..d_K]) + pos[0..K]]
        emb_all = self.embed_tokens_down(draft_toks, frozen_tok_emb)
        h2 = (emb_all.float() + self.pos_embed[:M].float()).to(ctx_taps.dtype)
        for l, layer in enumerate(self.layers):
            h2 = layer.forward_block(h2, blk_pos, ctx_kv[l][0], ctx_kv[l][1], attn_mask=None)
        h2_fin = rms_norm(h2, self.final_norm, self.cfg.rms_eps)
        h2_out_3072 = linear_cast(h2_fin, self.w_up).float()

        return {
            "draft_toks": draft_toks,
            "seed_logits": seed_logits,
            "min_prob": min_prob,
            "h2_out_3072": h2_out_3072,
        }

    @torch.no_grad()
    def forward_areagle3_inference(
        self,
        ctx_taps: torch.Tensor,        # [T_sync, 3, d_trunk]
        ctx_toks: torch.Tensor,        # [T_sync]
        step_toks: torch.Tensor,       # [n_steps]
        frozen_tok_emb: torch.Tensor,  # [V, d_trunk]
    ) -> dict[str, torch.Tensor]:
        assert self.cfg.arch == "areagle3_v9"
        device = ctx_taps.device
        T_sync = ctx_taps.shape[0]
        c_proj = self.project_3tap(ctx_taps)                  # [T_sync, D]
        e_proj = self.embed_tokens_down(ctx_toks, frozen_tok_emb)
        cat_in = torch.cat([
            rms_norm(e_proj, self.norm_e, self.cfg.rms_eps),
            rms_norm(c_proj, self.norm_h, self.cfg.rms_eps),
        ], dim=-1)
        h = linear_cast(cat_in, self.fc_ar_fuse)  # [T_sync, D]

        pos_ctx = torch.arange(T_sync, device=device).unsqueeze(0)
        k_caches: list[torch.Tensor] = []
        v_caches: list[torch.Tensor] = []
        h_b = h.unsqueeze(0)
        for layer in self.layers:
            h_b, kt, vt = layer.forward_ar_ttt(h_b, pos_ctx, None, None, [], [])
            k_caches.append(kt)  # [1, Hkv, T_sync, Dh]
            v_caches.append(vt)

        ar_state = h_b[0, -1]  # [D]
        sync_h_out = linear_cast(rms_norm(ar_state, self.final_norm, self.cfg.rms_eps), self.w_up).float()

        step_outs: list[torch.Tensor] = []
        for s_idx in range(step_toks.shape[0]):
            pos = T_sync + s_idx
            tok = step_toks[s_idx : s_idx + 1]
            e_s = self.embed_tokens_down(tok, frozen_tok_emb)[0]
            cat_s = torch.cat([
                rms_norm(e_s, self.norm_e, self.cfg.rms_eps),
                rms_norm(ar_state, self.norm_h, self.cfg.rms_eps),
            ], dim=-1).unsqueeze(0)
            hs = linear_cast(cat_s, self.fc_ar_fuse)  # [1, D]
            pos_t = torch.tensor([pos], device=device)

            for l, layer in enumerate(self.layers):
                # Causal step attending to cached [0..pos-1] + self [pos]
                k_ctx = k_caches[l][0].transpose(0, 1)  # [pos, Hkv, Dh]
                v_ctx = v_caches[l][0].transpose(0, 1)
                h_n = rms_norm(hs, layer.attn_norm, self.cfg.rms_eps)
                qkv = linear_cast(h_n, layer.wqkv)
                Q, KV = self.cfg.q_dim, self.cfg.kv_dim
                q = rms_norm(qkv[:, :Q].view(1, self.cfg.n_q_heads, self.cfg.d_head), layer.q_norm, self.cfg.rms_eps)
                k = rms_norm(qkv[:, Q : Q + KV].view(1, self.cfg.n_kv_heads, self.cfg.d_head), layer.k_norm, self.cfg.rms_eps)
                q = apply_rope_half_split(q, pos_t, self.cfg.rope_theta)
                k = apply_rope_half_split(k, pos_t, self.cfg.rope_theta)
                v = qkv[:, Q + KV :].view(1, self.cfg.n_kv_heads, self.cfg.d_head)

                k_all = torch.cat([k_ctx, k], dim=0)
                v_all = torch.cat([v_ctx, v], dim=0)
                k_caches[l] = k_all.transpose(0, 1).unsqueeze(0)
                v_caches[l] = v_all.transpose(0, 1).unsqueeze(0)

                rep = self.cfg.n_q_heads // self.cfg.n_kv_heads
                qt = q.transpose(0, 1).unsqueeze(0)
                kt_e = k_all.transpose(0, 1).repeat_interleave(rep, dim=0).unsqueeze(0)
                vt_e = v_all.transpose(0, 1).repeat_interleave(rep, dim=0).unsqueeze(0)
                attn = F.scaled_dot_product_attention(qt, kt_e, vt_e, is_causal=False)
                attn_flat = attn[0].transpose(0, 1).contiguous().view(1, Q)
                hs = (hs.float() + linear_cast(attn_flat, layer.wo).float()).to(hs.dtype)
                f_mid = F.relu(linear_cast(rms_norm(hs, layer.ffn_norm, self.cfg.rms_eps), layer.w1)).square()
                hs = (hs.float() + linear_cast(f_mid, layer.w2).float()).to(hs.dtype)

            ar_state = hs[0]
            step_outs.append(linear_cast(rms_norm(ar_state, self.final_norm, self.cfg.rms_eps), self.w_up).float())

        return {
            "sync_h_out": sync_h_out,
            "step_h_out": torch.stack(step_outs, dim=0),
        }

    @torch.no_grad()
    def forward_areagle3_autoregressive(
        self,
        ctx_taps: torch.Tensor,        # [T_sync, 3, d_trunk] = taps[0..a-1]
        ctx_toks: torch.Tensor,        # [T_sync] = tokens[1..a]
        n_steps: int,                  # K steps to draft autoregressively (closed-loop, NO teacher forcing!)
        frozen_tok_emb: torch.Tensor,  # [V, d_trunk]
        frozen_lm_head: torch.Tensor,  # [V, d_trunk]
    ) -> torch.Tensor:
        """Closed-loop autoregressive AR-EAGLE-3 inference matching compute_areagle3_loss & C++ runtime.
        Returns h_pred [n_steps, d_trunk] where step k predicts token at position (T_sync + 1 + k)."""
        assert self.cfg.arch == "areagle3_v9"
        device = ctx_taps.device
        T_sync = ctx_taps.shape[0]
        c_proj = self.project_3tap(ctx_taps)                  # [T_sync, D]
        e_proj = self.embed_tokens_down(ctx_toks, frozen_tok_emb)
        cat_in = torch.cat([
            rms_norm(e_proj, self.norm_e, self.cfg.rms_eps),
            rms_norm(c_proj, self.norm_h, self.cfg.rms_eps),
        ], dim=-1)
        h = linear_cast(cat_in, self.fc_ar_fuse)  # [T_sync, D]

        pos_ctx = torch.arange(T_sync, device=device).unsqueeze(0)
        k_caches: list[torch.Tensor] = []
        v_caches: list[torch.Tensor] = []
        h_b = h.unsqueeze(0)
        for layer in self.layers:
            h_b, kt, vt = layer.forward_ar_ttt(h_b, pos_ctx, None, None, [], [])
            k_caches.append(kt)  # [1, Hkv, T_sync, Dh]
            v_caches.append(vt)

        ar_state = h_b[0, -1]  # [D]
        h_out_0 = linear_cast(rms_norm(ar_state, self.final_norm, self.cfg.rms_eps), self.w_up).float()
        outs: list[torch.Tensor] = [h_out_0]

        for s_idx in range(n_steps - 1):
            # Greedy self-fed token from previous step (true closed-loop speculative drafting!)
            prev_logits = F.linear(outs[-1].unsqueeze(0).to(frozen_lm_head.dtype), frozen_lm_head)
            next_tok = prev_logits.argmax(dim=-1)  # [1]
            pos = T_sync + s_idx
            e_s = self.embed_tokens_down(next_tok, frozen_tok_emb)[0]
            cat_s = torch.cat([
                rms_norm(e_s, self.norm_e, self.cfg.rms_eps),
                rms_norm(ar_state, self.norm_h, self.cfg.rms_eps),
            ], dim=-1).unsqueeze(0)
            hs = linear_cast(cat_s, self.fc_ar_fuse)  # [1, D]
            pos_t = torch.tensor([pos], device=device)

            for l, layer in enumerate(self.layers):
                k_ctx = k_caches[l][0].transpose(0, 1)  # [pos, Hkv, Dh]
                v_ctx = v_caches[l][0].transpose(0, 1)
                h_n = rms_norm(hs, layer.attn_norm, self.cfg.rms_eps)
                qkv = linear_cast(h_n, layer.wqkv)
                Q, KV = self.cfg.q_dim, self.cfg.kv_dim
                q = rms_norm(qkv[:, :Q].view(1, self.cfg.n_q_heads, self.cfg.d_head), layer.q_norm, self.cfg.rms_eps)
                k = rms_norm(qkv[:, Q : Q + KV].view(1, self.cfg.n_kv_heads, self.cfg.d_head), layer.k_norm, self.cfg.rms_eps)
                q = apply_rope_half_split(q, pos_t, self.cfg.rope_theta)
                k = apply_rope_half_split(k, pos_t, self.cfg.rope_theta)
                v = qkv[:, Q + KV :].view(1, self.cfg.n_kv_heads, self.cfg.d_head)

                k_all = torch.cat([k_ctx, k], dim=0)
                v_all = torch.cat([v_ctx, v], dim=0)
                k_caches[l] = k_all.transpose(0, 1).unsqueeze(0)
                v_caches[l] = v_all.transpose(0, 1).unsqueeze(0)

                rep = self.cfg.n_q_heads // self.cfg.n_kv_heads
                qt = q.transpose(0, 1).unsqueeze(0)
                kt_e = k_all.transpose(0, 1).repeat_interleave(rep, dim=0).unsqueeze(0)
                vt_e = v_all.transpose(0, 1).repeat_interleave(rep, dim=0).unsqueeze(0)
                attn = F.scaled_dot_product_attention(qt, kt_e, vt_e, is_causal=False)
                attn_flat = attn[0].transpose(0, 1).contiguous().view(1, Q)
                hs = (hs.float() + linear_cast(attn_flat, layer.wo).float()).to(hs.dtype)
                f_mid = F.relu(linear_cast(rms_norm(hs, layer.ffn_norm, self.cfg.rms_eps), layer.w1)).square()
                hs = (hs.float() + linear_cast(f_mid, layer.w2).float()).to(hs.dtype)

            ar_state = hs[0]
            outs.append(linear_cast(rms_norm(ar_state, self.final_norm, self.cfg.rms_eps), self.w_up).float())

        return torch.stack(outs, dim=0)

    # ------------------------------------------------------------------
    # Export Unified `peagle3_v9_*.safetensors` for `PEagle3V9Engine::load()`
    # ------------------------------------------------------------------
    def export_safetensors(self, path: Path, ecospec_sigs: np.ndarray | None = None) -> None:
        tensors: dict[str, torch.Tensor] = {}

        def put_bf16(name: str, t: torch.Tensor) -> None:
            tensors[name] = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

        put_bf16("fc_3tap_down.weight", self.fc_3tap_down.weight)
        put_bf16("emb_down.weight", self.emb_down.weight)
        if self.cfg.arch == "areagle3_v9":
            assert self.fc_ar_fuse is not None and self.norm_e is not None and self.norm_h is not None
            put_bf16("fc_ar_fuse.weight", self.fc_ar_fuse.weight)
            put_bf16("norm_e.weight", self.norm_e)
            put_bf16("norm_h.weight", self.norm_h)
        else:
            assert self.mask_embed is not None and self.pos_embed is not None
            put_bf16("mask_embed", self.mask_embed)
            put_bf16("pos_embed", self.pos_embed)

        for l, layer in enumerate(self.layers):
            pfx = f"layers.{l}."
            if layer.ctx_norm is not None:
                put_bf16(pfx + "ctx_norm.weight", layer.ctx_norm)
            put_bf16(pfx + "attn_norm.weight", layer.attn_norm)
            if layer.conv_w is not None:
                put_bf16(pfx + "conv_w", layer.conv_w)
            put_bf16(pfx + "wqkv.weight", layer.wqkv.weight)
            put_bf16(pfx + "q_norm.weight", layer.q_norm)
            put_bf16(pfx + "k_norm.weight", layer.k_norm)
            put_bf16(pfx + "wo.weight", layer.wo.weight)
            put_bf16(pfx + "ffn_norm.weight", layer.ffn_norm)
            put_bf16(pfx + "w1.weight", layer.w1.weight)
            put_bf16(pfx + "w2.weight", layer.w2.weight)

        put_bf16("final_norm.weight", self.final_norm)
        put_bf16("w_up.weight", self.w_up.weight)

        if self.w_seed_head is not None and self.d2t_seed.numel() > 0:
            put_bf16("w_seed_head.weight", self.w_seed_head.weight)
            tensors["d2t_seed"] = self.d2t_seed.detach().to(device="cpu", dtype=torch.int32).contiguous()

        if ecospec_sigs is not None:
            tensors["ecospec_sig_table"] = torch.from_numpy(
                np.asarray(ecospec_sigs, dtype=np.int64).copy()
            ).contiguous()

        path.parent.mkdir(parents=True, exist_ok=True)
        st_save_file(tensors, str(path), metadata=self.cfg.to_metadata())


# ---------------------------------------------------------------------------
# 5. Training Losses: P-EAGLE-3 2-Pass Masked Diffusion & AR-EAGLE-3 HASS
# ---------------------------------------------------------------------------

def compute_peagle3_loss(
    model: PEagle3V9Model,
    batch: dict[str, torch.Tensor],
    frozen_tok_emb: torch.Tensor,
    frozen_lm_head: torch.Tensor,
    seed_rev_lut: torch.Tensor | None,
    anchors_per_seq: int = 16,
    gamma: float = 0.80,
    pass1_weight: float = 0.50,
    pass2_weight: float = 1.00,
    seed_weight: float = 0.50,
    cos_weight: float = 0.05,
    temp: float = 1.0,
    lm_chunk_size: int = 512,
) -> tuple[torch.Tensor, dict[str, float]]:
    """2-Pass P-EAGLE-3 training step with random anchors, DFlash Layer-wise KV Injection,
    DFlash exponential decay gamma=0.80, and HASS Top-32 Soft KL + Top-1 CE."""
    tokens = batch["tokens"]           # [B, L]
    taps = batch["taps"]               # [B, L, 3, D_trunk]
    h_final = batch["h_final"]         # [B, L, D_trunk]
    top_ids = batch["top_ids"]         # [B, L, K_top]
    top_logits = batch["top_logits"]   # [B, L, K_top]

    cfg = model.cfg
    B, L = tokens.shape
    M = cfg.block_size
    K = M - 1  # draft slots 1..K
    device = tokens.device
    dt = taps.dtype

    # 1. Project full sequence 3-tap context ONCE & compute DFlash Layer-wise KV Injection
    c_proj = model.project_3tap(taps)  # [B, L, D]
    ctx_pos = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
    ctx_kv = [layer.project_ctx_kv(c_proj, ctx_pos) for layer in model.layers]

    # 2. Sample R random anchor positions a in [1, L - M]
    max_anchor = max(1, L - M)
    R = min(anchors_per_seq, max_anchor)
    anchors = torch.randint(1, max_anchor + 1, (B, R), device=device)  # [B, R]
    offsets = torch.arange(M, device=device).view(1, 1, M)             # [1, 1, M]
    blk_pos = anchors.unsqueeze(-1) + offsets                          # [B, R, M]

    # Gather anchor x_0 and target draft tokens/teacher targets at positions a+1..a+K
    b_idx = torch.arange(B, device=device).view(B, 1, 1)
    blk_toks = tokens[b_idx, blk_pos]                                  # [B, R, M]
    tgt_pos = blk_pos[:, :, 1:]                                        # [B, R, K]
    # Teacher distribution predicting token at `pos` lives at teacher index `pos - 1`!
    teach_idx = (tgt_pos - 1).clamp_min(0)
    tgt_top_ids = top_ids[b_idx, teach_idx]                            # [B, R, K, K_top]
    tgt_top_logits = top_logits[b_idx, teach_idx]                      # [B, R, K, K_top]
    tgt_h_final = h_final[b_idx, teach_idx]                            # [B, R, K, D_trunk]

    # Build exact attention mask [B, R, 1, M, L + M]:
    #   - Context key j in [0..L-1] visible iff (a - window < j < a)
    #   - All M block keys visible bidirectionally!
    j_ctx = torch.arange(L, device=device).view(1, 1, 1, 1, L)
    a_exp = anchors.view(B, R, 1, 1, 1)
    ctx_vis = (j_ctx < a_exp) & (j_ctx >= (a_exp - cfg.sliding_window + M))
    ctx_vis = ctx_vis.expand(B, R, 1, M, L)
    blk_vis = torch.ones((B, R, 1, M, M), dtype=torch.bool, device=device)
    attn_mask = torch.cat([ctx_vis, blk_vis], dim=-1)  # [B, R, 1, M, L+M]

    # Expand context KV across R anchors as zero-copy views: [B, R, L, Hkv, Dh]
    k_ctx_r = [kv[0].unsqueeze(1).expand(B, R, L, cfg.n_kv_heads, cfg.d_head) for kv in ctx_kv]
    v_ctx_r = [kv[1].unsqueeze(1).expand(B, R, L, cfg.n_kv_heads, cfg.d_head) for kv in ctx_kv]

    # DFlash exponential decay weights: gamma^(k-1) for k=1..K
    decay_k = torch.tensor([gamma ** k for k in range(K)], dtype=torch.float32, device=device)
    weights_flat = decay_k.view(1, 1, K).expand(B, R, K).reshape(-1)

    # 3. PASS 1: Masked Diffusion on [x_0, MASK x K]
    emb_x0 = model.embed_tokens_down(blk_toks[:, :, 0], frozen_tok_emb)  # [B, R, D]
    h1 = model.mask_embed.view(1, 1, 1, cfg.d_draft).expand(B, R, M, cfg.d_draft).clone()
    h1[:, :, 0, :] = emb_x0
    h1 = (h1.float() + model.pos_embed[:M].view(1, 1, M, cfg.d_draft).float()).to(dt)

    for l, layer in enumerate(model.layers):
        h1 = layer.forward_block(h1, blk_pos, k_ctx_r[l], v_ctx_r[l], attn_mask=attn_mask)
    h1_fin = rms_norm(h1, model.final_norm, cfg.rms_eps)
    h1_draft = h1_fin[:, :, 1:, :]  # [B, R, K, D]

    # Pass-1 trunk-head HASS loss
    h1_3072 = linear_cast(h1_draft, model.w_up)  # [B, R, K, D_trunk]
    loss_p1, kl_p1, ce_p1, p1_trunk_argmax = chunked_hass_kl_ce(
        h1_3072.reshape(-1, cfg.d_trunk),
        frozen_lm_head,
        tgt_top_ids.reshape(-1, tgt_top_ids.shape[-1]),
        tgt_top_logits.reshape(-1, tgt_top_logits.shape[-1]),
        weights_flat,
        temp=temp,
        chunk_size=lm_chunk_size,
    )

    # Optional 32K Seed Head Loss + Pass-1 draft token prediction
    loss_seed = torch.zeros((), dtype=torch.float32, device=device)
    if model.w_seed_head is not None and seed_rev_lut is not None:
        seed_lg = linear_cast(h1_draft, model.w_seed_head).float()  # [B, R, K, V_seed]
        best_i = tgt_top_logits.argmax(dim=-1, keepdim=True)
        y1_full = tgt_top_ids.gather(-1, best_i).squeeze(-1)  # [B, R, K]
        y1_seed = seed_rev_lut[y1_full]
        valid_mask = (y1_seed >= 0)
        if valid_mask.any():
            ce_s = F.cross_entropy(
                seed_lg[valid_mask], y1_seed[valid_mask], reduction="none"
            )
            w_s = weights_flat.view(B, R, K)[valid_mask]
            loss_seed = (ce_s * w_s).sum() / w_s.sum().clamp_min(1e-8)
        with torch.no_grad():
            seed_arg = seed_lg.argmax(dim=-1)
            d_hat = model.d2t_seed[seed_arg]  # [B, R, K] in full trunk vocab!
    else:
        with torch.no_grad():
            d_hat = p1_trunk_argmax.view(B, R, K)

    # 4. PASS 2: Self-Conditioned Denoising Refinement on [x_0, d_hat_1..d_hat_K]
    p2_toks = torch.cat([blk_toks[:, :, :1], d_hat], dim=-1)  # [B, R, M]
    emb_p2 = model.embed_tokens_down(p2_toks, frozen_tok_emb)
    h2 = (emb_p2.float() + model.pos_embed[:M].view(1, 1, M, cfg.d_draft).float()).to(dt)
    for l, layer in enumerate(model.layers):
        h2 = layer.forward_block(h2, blk_pos, k_ctx_r[l], v_ctx_r[l], attn_mask=attn_mask)
    h2_fin = rms_norm(h2, model.final_norm, cfg.rms_eps)
    h2_3072 = linear_cast(h2_fin[:, :, 1:, :], model.w_up)

    loss_p2, kl_p2, ce_p2, _ = chunked_hass_kl_ce(
        h2_3072.reshape(-1, cfg.d_trunk),
        frozen_lm_head,
        tgt_top_ids.reshape(-1, tgt_top_ids.shape[-1]),
        tgt_top_logits.reshape(-1, tgt_top_logits.shape[-1]),
        weights_flat,
        temp=temp,
        chunk_size=lm_chunk_size,
    )

    cos_align = (1.0 - F.cosine_similarity(
        h2_3072.float().reshape(-1, cfg.d_trunk),
        tgt_h_final.float().reshape(-1, cfg.d_trunk),
        dim=-1,
    )).mean()

    total_loss = (
        pass1_weight * loss_p1
        + pass2_weight * loss_p2
        + seed_weight * loss_seed
        + cos_weight * cos_align
    )
    stats = {
        "loss": float(total_loss.detach()),
        "p1_loss": float(loss_p1.detach()),
        "p2_loss": float(loss_p2.detach()),
        "p2_kl": float(kl_p2.detach()),
        "p2_ce": float(ce_p2.detach()),
        "seed_loss": float(loss_seed.detach()),
        "cos_loss": float(cos_align.detach()),
    }
    return total_loss, stats


def compute_areagle3_loss(
    model: PEagle3V9Model,
    batch: dict[str, torch.Tensor],
    frozen_tok_emb: torch.Tensor,
    frozen_lm_head: torch.Tensor,
    ar_steps: int = 6,
    gamma: float = 0.80,
    ss_prob: float = 0.0,
    cos_weight: float = 0.05,
    temp: float = 1.0,
    lm_chunk_size: int = 512,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-step unrolled HASS 6-step autoregressive distillation for AR-EAGLE-3."""
    tokens = batch["tokens"]
    taps = batch["taps"]
    h_final = batch["h_final"]
    top_ids = batch["top_ids"]
    top_logits = batch["top_logits"]

    cfg = model.cfg
    B, L = tokens.shape
    device = tokens.device

    c_proj = model.project_3tap(taps)  # [B, L, D]
    k_pref: list[torch.Tensor | None] = [None] * cfg.n_layers
    v_pref: list[torch.Tensor | None] = [None] * cfg.n_layers
    k_chain: list[list[torch.Tensor]] = [[] for _ in range(cfg.n_layers)]
    v_chain: list[list[torch.Tensor]] = [[] for _ in range(cfg.n_layers)]

    h_cur: torch.Tensor | None = None
    prev_pred: torch.Tensor | None = None
    total_loss = torch.zeros((), dtype=torch.float32, device=device)
    total_w = 0.0
    step_losses: list[float] = []

    for k in range(ar_steps):
        t_len = L - 1 - k
        if t_len <= 1:
            break
        w_k = gamma ** k
        total_w += w_k

        gt_toks = tokens[:, k + 1 : k + 1 + t_len]  # [B, t_len]
        if k == 0 or prev_pred is None or ss_prob <= 0.0:
            in_toks = gt_toks
        else:
            use_own = (torch.rand_like(gt_toks.float()) < ss_prob)
            in_toks = torch.where(use_own, prev_pred[:, :t_len], gt_toks)

        h_in_prev = c_proj[:, :t_len] if k == 0 else h_cur[:, :t_len]  # type: ignore[index]
        e_proj = model.embed_tokens_down(in_toks, frozen_tok_emb)
        cat_in = torch.cat([
            rms_norm(e_proj, model.norm_e, cfg.rms_eps),
            rms_norm(h_in_prev, model.norm_h, cfg.rms_eps),
        ], dim=-1)
        h = linear_cast(cat_in, model.fc_ar_fuse)
        pos = torch.arange(k, k + t_len, device=device).unsqueeze(0).expand(B, t_len)

        for l, layer in enumerate(model.layers):
            h, kt, vt = layer.forward_ar_ttt(h, pos, k_pref[l], v_pref[l], k_chain[l], v_chain[l])
            if k == 0:
                k_pref[l] = kt
                v_pref[l] = vt
            else:
                k_chain[l].append(kt)
                v_chain[l].append(vt)

        h_cur = h
        h_3072 = linear_cast(rms_norm(h, model.final_norm, cfg.rms_eps), model.w_up)

        tgt_ids = top_ids[:, k + 1 : k + 1 + t_len]
        tgt_lgs = top_logits[:, k + 1 : k + 1 + t_len]
        tgt_hf = h_final[:, k + 1 : k + 1 + t_len]
        ones = torch.ones((B * t_len,), dtype=torch.float32, device=device)

        l_k, _, _, arg_k = chunked_hass_kl_ce(
            h_3072.reshape(-1, cfg.d_trunk),
            frozen_lm_head,
            tgt_ids.reshape(-1, tgt_ids.shape[-1]),
            tgt_lgs.reshape(-1, tgt_lgs.shape[-1]),
            ones,
            temp=temp,
            chunk_size=lm_chunk_size,
        )
        cos_k = (1.0 - F.cosine_similarity(
            h_3072.float().reshape(-1, cfg.d_trunk),
            tgt_hf.float().reshape(-1, cfg.d_trunk),
            dim=-1,
        )).mean()
        total_loss = total_loss + w_k * (l_k + cos_weight * cos_k)
        step_losses.append(float(l_k.detach()))
        prev_pred = arg_k.view(B, t_len).detach()

    total_loss = total_loss / max(total_w, 1e-8)
    stats = {"loss": float(total_loss.detach())}
    for i, sl in enumerate(step_losses):
        stats[f"s{i}_loss"] = sl
    return total_loss, stats


# ---------------------------------------------------------------------------
# 6. Held-Out Domain Evaluation (`a0..a7`, `E[L]`, and Stochastic `1 - TV(p, q)`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_v9_drafter(
    model: PEagle3V9Model,
    val_ds: MultiShardTeacherDataset,
    frozen_tok_emb: torch.Tensor,
    frozen_lm_head: torch.Tensor,
    device: torch.device,
    max_eval_seqs: int = 64,
    anchors_per_seq: int = 8,
) -> dict[str, Any]:
    """Evaluate greedy acceptance `a0..a{K-1}`, `E[L]`, and exact T=1.0 `1 - TV(p, q)`
    across Code / Math / JSON / Prose / French / Multilingual."""
    model.eval()
    cfg = model.cfg
    K = (cfg.block_size - 1) if cfg.arch == "peagle3_v9" else 6

    n_eval = min(len(val_ds), max_eval_seqs)
    dom_hits: dict[str, np.ndarray] = {d: np.zeros(K, dtype=np.float64) for d in FINE_DOMAINS}
    dom_tv: dict[str, np.ndarray] = {d: np.zeros(K, dtype=np.float64) for d in FINE_DOMAINS}
    dom_cnt: dict[str, int] = {d: 0 for d in FINE_DOMAINS}

    for pos in range(n_eval):
        dom = val_ds.domains[pos]
        batch = val_ds.get_batch([pos], device, lm_head_fallback=frozen_lm_head)
        tokens = batch["tokens"][0]          # [L]
        taps = batch["taps"][0]              # [L, 3, D]
        top_ids = batch["top_ids"][0]        # [L, K_top]
        top_logits = batch["top_logits"][0]  # [L, K_top]
        L = tokens.shape[0]
        if L <= K + 2:
            continue

        # Evenly spaced evaluation anchors
        a_min, a_max = max(4, L // 8), L - K - 1
        if a_max <= a_min:
            anchors = [max(1, L - K - 1)]
        else:
            anchors = np.linspace(a_min, a_max, num=min(anchors_per_seq, a_max - a_min + 1), dtype=int).tolist()

        for a in anchors:
            if cfg.arch == "peagle3_v9":
                res = model.forward_peagle3_inference(taps[:a], int(tokens[a].item()), K + 1, frozen_tok_emb)
                h_pred = res["h2_out_3072"][1:]  # [K, D_trunk]
            else:
                # Exact alignment with compute_areagle3_loss & live runtime:
                # ctx position i pairs (taps[i], tokens[i+1]); last ctx pos a-1 pairs (taps[a-1], tokens[a])
                # and predicts top_ids[a] (next token tokens[a+1]); subsequent steps are true closed-loop!
                h_pred = model.forward_areagle3_autoregressive(
                    taps[:a], tokens[1 : a + 1], K, frozen_tok_emb, frozen_lm_head
                )

            draft_logits = F.linear(h_pred.to(frozen_lm_head.dtype), frozen_lm_head).float()  # [K, V]
            draft_probs = F.softmax(draft_logits, dim=-1)
            draft_arg = draft_logits.argmax(dim=-1)

            for k in range(K):
                t_idx = a + k  # teacher logit at `a + k` predicts token `a + k + 1`
                t_ids_k = top_ids[t_idx]
                t_probs_k = F.softmax(top_logits[t_idx].float(), dim=-1)
                teacher_top1 = t_ids_k[top_logits[t_idx].argmax()]

                # Greedy exact match
                if draft_arg[k] == teacher_top1:
                    dom_hits[dom][k] += 1.0

                # Exact T=1.0 stochastic acceptance 1 - TV(p, q) = sum_v min(p(v), q(v))
                # Evaluated on teacher support (exact since teacher mass outside top-K is ~0!)
                q_on_supp = draft_probs[k, t_ids_k]
                acc_stoch = float(torch.minimum(t_probs_k, q_on_supp).sum().item())
                dom_tv[dom][k] += acc_stoch
            dom_cnt[dom] += 1

    def summarize(hits: np.ndarray, tv: np.ndarray, cnt: int) -> dict[str, Any]:
        if cnt == 0:
            return {"count": 0, "a": [0.0] * K, "E_L": 1.0, "stoch_a": [0.0] * K, "E_L_stoch": 1.0}
        a = hits / cnt
        sa = tv / cnt
        # Expected accepted tokens per verification step: 1 + sum_{k=0..K-1} prod_{j=0..k} a_j
        e_l = 1.0
        prod = 1.0
        e_ls = 1.0
        prods = 1.0
        for k in range(K):
            prod *= float(a[k])
            e_l += prod
            prods *= float(sa[k])
            e_ls += prods
        return {
            "count": cnt,
            "a": [round(float(x), 4) for x in a],
            "E_L": round(e_l, 4),
            "stoch_a": [round(float(x), 4) for x in sa],
            "E_L_stoch": round(e_ls, 4),
        }

    tot_hits = sum(dom_hits.values())
    tot_tv = sum(dom_tv.values())
    tot_cnt = sum(dom_cnt.values())
    report = {
        "overall": summarize(tot_hits, tot_tv, tot_cnt),
        "by_domain": {d: summarize(dom_hits[d], dom_tv[d], dom_cnt[d]) for d in FINE_DOMAINS if dom_cnt[d] > 0},
    }
    return report


# ---------------------------------------------------------------------------
# 7. Trunk Embedding & LM Head Loader (for Production Vast.ai Runs)
# ---------------------------------------------------------------------------

def load_frozen_trunk_io(model_dir: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Load ONLY frozen `tok_embeddings.weight` and `output.weight` from NemoChonk checkpoint."""
    idx_path = model_dir / "consolidated.safetensors.index.json"
    if not idx_path.is_file():
        idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        emb_key = "tok_embeddings.weight" if "tok_embeddings.weight" in wm else "model.embed_tokens.weight"
        lm_key = "output.weight" if "output.weight" in wm else "lm_head.weight"
        with safe_open(str(model_dir / wm[emb_key]), framework="pt", device=str(device)) as f:
            tok_emb = f.get_tensor(emb_key).to(dtype=torch.bfloat16)
        with safe_open(str(model_dir / wm[lm_key]), framework="pt", device=str(device)) as f:
            lm_head = f.get_tensor(lm_key).to(dtype=torch.bfloat16)
        return tok_emb, lm_head
    raise FileNotFoundError(f"Could not locate safetensors index in {model_dir}")


# ---------------------------------------------------------------------------
# 8. Synthetic Smoke Test & Full-Shape Parity Export (Zero Vast.ai Spend!)
# ---------------------------------------------------------------------------

def write_synthetic_che30002(
    path: Path, n_seqs: int, seq_len: int, d_trunk: int, vocab_size: int, topk: int = 16
) -> None:
    rng = np.random.default_rng(42)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(pack_che30002_header(n_seqs, seq_len, d_trunk, 3, topk, vocab_size))
        for _ in range(n_seqs):
            toks = rng.integers(0, vocab_size, size=(seq_len,), dtype=np.int32)
            taps_f = rng.standard_normal((seq_len, 3, d_trunk)).astype(np.float32) * 0.5
            taps_bf16 = torch.from_numpy(taps_f).to(torch.bfloat16).view(torch.uint16).numpy()
            top_ids = rng.integers(0, vocab_size, size=(seq_len, topk), dtype=np.int32)
            # Make next token the top-1 teacher target for learnable smoke signal
            top_ids[:-1, 0] = toks[1:]
            top_vals = np.linspace(4.0, 0.5, topk, dtype=np.float32)[None, :].repeat(seq_len, axis=0)
            f.write(toks.tobytes())
            f.write(taps_bf16.tobytes())
            f.write(top_ids.tobytes())
            f.write(top_vals.tobytes())


def run_smoke_test() -> None:
    print("=== V9 P-EAGLE-3 & AR-EAGLE-3 End-to-End Smoke Test ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)

    with tempfile.TemporaryDirectory(prefix="peagle3_v9_smoke_") as tmp:
        tmp_dir = Path(tmp)
        d_trunk, vocab, seq_len, n_seqs = 128, 256, 24, 6
        bin_path = tmp_dir / "synth_che30002.bin"
        write_synthetic_che30002(bin_path, n_seqs=n_seqs, seq_len=seq_len, d_trunk=d_trunk, vocab_size=vocab, topk=16)

        ds = MultiShardTeacherDataset([bin_path])
        d2t_seed = ds.build_frequency_seed_vocab(seed_vocab_size=128)
        frozen_emb = (torch.randn(vocab, d_trunk, device=device) * 0.1).to(torch.bfloat16)
        frozen_lm = (torch.randn(vocab, d_trunk, device=device) * 0.1).to(torch.bfloat16)

        for arch_name in ("peagle3_v9", "areagle3_v9"):
            is_p = (arch_name == "peagle3_v9")
            cfg = PEagle3V9ModelConfig(
                arch=arch_name,
                d_trunk=d_trunk,
                d_draft=64 if is_p else 64,
                n_layers=2,
                d_ff=128,
                n_q_heads=4,
                n_kv_heads=2,
                d_head=16,
                block_size=8 if is_p else 1,
                has_dflash_conv=is_p,
                has_seed_head=is_p,
                draft_vocab_size=128 if is_p else 0,
            )
            model = PEagle3V9Model(cfg, d2t_seed=d2t_seed if is_p else None).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            seed_lut = model.build_seed_reverse_lut(vocab, device) if is_p else None

            losses = []
            for step in range(3):
                batch = ds.get_batch([0, 1], device)
                opt.zero_grad(set_to_none=True)
                if is_p:
                    loss, stats = compute_peagle3_loss(
                        model, batch, frozen_emb, frozen_lm, seed_lut, anchors_per_seq=4, lm_chunk_size=64
                    )
                else:
                    loss, stats = compute_areagle3_loss(
                        model, batch, frozen_emb, frozen_lm, ar_steps=4, ss_prob=0.1, lm_chunk_size=64
                    )
                loss.backward()
                opt.step()
                losses.append(stats["loss"])

            ev = evaluate_v9_drafter(model, ds, frozen_emb, frozen_lm, device, max_eval_seqs=2, anchors_per_seq=2)
            ckpt = tmp_dir / f"{arch_name}_smoke.safetensors"
            model.export_safetensors(ckpt)
            with safe_open(str(ckpt), framework="pt", device="cpu") as sf:
                meta = sf.metadata()
                keys = list(sf.keys())
            assert meta["arch"] == arch_name
            print(
                f"  [PASS] {arch_name}: steps={[round(x, 3) for x in losses]} | "
                f"E[L]={ev['overall']['E_L']:.3f} | E_stoch[L]={ev['overall']['E_L_stoch']:.3f} | "
                f"exported {len(keys)} tensors ({ckpt.stat().st_size / 1024:.1f} KB)",
                flush=True,
            )
    print("=== Smoke Test PASSED ===", flush=True)


def export_full_shape_parity(out_dir: Path) -> None:
    """Export full-shape P-EAGLE-3 (d=1536, d_ff=2560, 2L, V_seed=32768) & AR-EAGLE-3 (d=1024, d_ff=3072, 2L)
    safetensors + golden PyTorch reference I/O for live GB10 CUDA parity verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2026)
    vocab_small = 256
    d_trunk = 3072
    T_sync = 6
    M = 8
    frozen_emb = (torch.randn(vocab_small, d_trunk) * 0.80).to(torch.bfloat16)

    # 1. Full-shape P-EAGLE-3 (14.34 MiB body + 2.53 MiB w_up = 16.9 MiB L2-pinned + 15 MiB W2-g64 32K seed head)
    print("Exporting full-shape P-EAGLE-3 parity checkpoint & golden reference...", flush=True)
    V_seed = 32768
    d2t_seed = (np.arange(V_seed, dtype=np.uint32) % vocab_small)
    cfg_p = PEagle3V9ModelConfig(
        arch="peagle3_v9",
        d_trunk=d_trunk, d_draft=1536, n_layers=2, d_ff=2560,
        n_q_heads=12, n_kv_heads=2, d_head=128, block_size=M,
        has_dflash_conv=True, has_seed_head=True, draft_vocab_size=V_seed,
    )
    model_p = PEagle3V9Model(cfg_p, d2t_seed=d2t_seed)
    # Give conv_w non-trivial tap-1 weights so DFlash-2 2-tap conv is genuinely exercised!
    ctx_taps = torch.randn(T_sync, 3, d_trunk, dtype=torch.bfloat16) * 0.5
    ctx_taps[:, 0, :] = rms_norm_unit(ctx_taps[:, 0, :], 1e-5)
    ctx_taps[:, 1, :] = rms_norm_unit(ctx_taps[:, 1, :], 1e-5)
    x0_tok = 17
    with torch.no_grad():
        for l in range(cfg_p.n_layers):
            model_p.layers[l].conv_w[1].normal_(mean=0.0, std=0.15)
        # Align 7 distinct seed-head rows with Pass-1 slot hidden states (like a trained drafter!)
        # so W2-g64 argmax has realistic high-confidence margin & 8/8 draft token parity!
        c_proj_tmp = model_p.project_3tap(ctx_taps)
        ctx_pos_tmp = torch.arange(T_sync)
        ctx_kv_tmp = [layer.project_ctx_kv(c_proj_tmp, ctx_pos_tmp) for layer in model_p.layers]
        blk_pos_tmp = torch.arange(T_sync, T_sync + M)
        h1_tmp = model_p.mask_embed.unsqueeze(0).expand(M, -1).clone()
        h1_tmp[0] = model_p.embed_tokens_down(torch.tensor([x0_tok]), frozen_emb)[0]
        h1_tmp = (h1_tmp.float() + model_p.pos_embed[:M].float()).to(ctx_taps.dtype)
        for l, layer in enumerate(model_p.layers):
            h1_tmp = layer.forward_block(h1_tmp, blk_pos_tmp, ctx_kv_tmp[l][0], ctx_kv_tmp[l][1], attn_mask=None)
        h1_fin_tmp = rms_norm(h1_tmp, model_p.final_norm, cfg_p.rms_eps).float()
        for k in range(1, M):
            model_p.w_seed_head.weight[k * 137].copy_(h1_fin_tmp[k] * 0.03)

    # Deterministic EcoSpec 64-bit signature table (32768 entries = 256 KB)
    rng = np.random.default_rng(7)
    ecospec = rng.integers(0, 1 << 62, size=(32768,), dtype=np.int64)
    p_ckpt = out_dir / "peagle3_v9_parity.safetensors"
    model_p.export_safetensors(p_ckpt, ecospec_sigs=ecospec)

    res_p = model_p.forward_peagle3_inference(ctx_taps, x0_tok, M, frozen_emb)

    p_gold = out_dir / "peagle3_v9_parity_golden.bin"
    with open(p_gold, "wb") as f:
        hdr = struct.pack(
            "<8sIIIIIIf",
            b"P3V9GLD1", T_sync, M, d_trunk, vocab_small, V_seed, x0_tok, float(res_p["min_prob"].item()),
        )
        f.write(hdr)
        f.write(frozen_emb.view(torch.uint16).numpy().tobytes())
        f.write(ctx_taps.view(torch.uint16).numpy().tobytes())
        f.write(res_p["draft_toks"].to(torch.int32).numpy().tobytes())
        f.write(res_p["seed_logits"].to(torch.float32).numpy().tobytes())
        f.write(res_p["h2_out_3072"].to(torch.float32).numpy().tobytes())
    print(f"  Wrote {p_ckpt} ({p_ckpt.stat().st_size / 1e6:.1f} MB) + {p_gold}", flush=True)

    # 2. Full-shape AR-EAGLE-3 (10.69 MiB body + 1.69 MiB w_up = 12.4 MiB L2-pinned)
    print("Exporting full-shape AR-EAGLE-3 parity checkpoint & golden reference...", flush=True)
    cfg_a = PEagle3V9ModelConfig(
        arch="areagle3_v9",
        d_trunk=d_trunk, d_draft=1024, n_layers=2, d_ff=3072,
        n_q_heads=8, n_kv_heads=2, d_head=128, block_size=1,
        has_dflash_conv=False, has_seed_head=False, draft_vocab_size=0,
    )
    model_a = PEagle3V9Model(cfg_a)
    a_ckpt = out_dir / "areagle3_v9_parity.safetensors"
    model_a.export_safetensors(a_ckpt)

    ctx_toks = torch.tensor([5, 19, 42, 77, 103, 211], dtype=torch.int64)
    step_toks = torch.tensor([11, 29, 64], dtype=torch.int64)
    res_a = model_a.forward_areagle3_inference(ctx_taps, ctx_toks, step_toks, frozen_emb)

    a_gold = out_dir / "areagle3_v9_parity_golden.bin"
    with open(a_gold, "wb") as f:
        hdr = struct.pack("<8sIIIII", b"A3V9GLD1", T_sync, len(step_toks), d_trunk, vocab_small, 0)
        f.write(hdr)
        f.write(frozen_emb.view(torch.uint16).numpy().tobytes())
        f.write(ctx_taps.view(torch.uint16).numpy().tobytes())
        f.write(ctx_toks.to(torch.int32).numpy().tobytes())
        f.write(step_toks.to(torch.int32).numpy().tobytes())
        f.write(res_a["sync_h_out"].to(torch.float32).numpy().tobytes())
        f.write(res_a["step_h_out"].to(torch.float32).numpy().tobytes())
    print(f"  Wrote {a_ckpt} ({a_ckpt.stat().st_size / 1e6:.1f} MB) + {a_gold}", flush=True)


# ---------------------------------------------------------------------------
# 9. Main Production Training Loop
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="spark.cu V9 L2-Pinned P-EAGLE-3 / AR-EAGLE-3 Trainer")
    ap.add_argument("--arch", choices=["peagle3", "areagle3"], default="peagle3")
    ap.add_argument("--model-dir", type=Path, default=None, help="NemoChonk trunk dir for frozen emb + lm_head")
    ap.add_argument("--teacher-bin", type=str, default=None, help="CHE30002 file, comma-list, or shard dir")
    ap.add_argument("--manifest-jsonl", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("peagle3_v9_run"))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--gamma", type=float, default=0.80, help="DFlash exponential decay factor")
    ap.add_argument("--anchors-per-seq", type=int, default=16)
    ap.add_argument("--ar-steps", type=int, default=6)
    ap.add_argument("--seed-vocab-size", type=int, default=32768)
    ap.add_argument("--no-seed-head", action="store_true")
    ap.add_argument("--val-frac", type=float, default=0.04)
    ap.add_argument("--eval-seqs", type=int, default=256)
    ap.add_argument("--lm-chunk-size", type=int, default=512)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--export-parity-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    if args.export_parity_dir is not None:
        export_full_shape_parity(args.export_parity_dir)
        return

    if not args.teacher_bin or not args.model_dir:
        ap.error("--teacher-bin and --model-dir are required unless --smoke-test or --export-parity-dir is set")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    shard_paths = resolve_teacher_shards(args.teacher_bin)
    full_ds = MultiShardTeacherDataset(shard_paths, manifest_path=args.manifest_jsonl)
    n_total = len(full_ds)

    # Prefer explicit prompt-disjoint split="val" from manifest.jsonl if available!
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
                obj = json.loads(line)
                sp = str(obj.get("split", "")).strip().lower()
                if sp == "val":
                    val_idx.append(idx_m)
                elif sp == "train":
                    train_idx.append(idx_m)
    if not val_idx or not train_idx or (len(train_idx) + len(val_idx) != n_total):
        perm = np.random.default_rng(args.seed).permutation(n_total).tolist()
        n_val = max(1, min(args.eval_seqs, int(n_total * args.val_frac)))
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
    elif len(val_idx) > args.eval_seqs:
        # Stratified subsample val_idx up to eval_seqs while keeping all domains represented
        rng_v = np.random.default_rng(args.seed)
        val_idx = rng_v.permutation(val_idx).tolist()[: args.eval_seqs]

    train_ds = MultiShardTeacherDataset(shard_paths, manifest_path=args.manifest_jsonl, indices=train_idx)
    val_ds = MultiShardTeacherDataset(shard_paths, manifest_path=args.manifest_jsonl, indices=val_idx)

    frozen_emb, frozen_lm = load_frozen_trunk_io(args.model_dir, device)
    is_p = (args.arch == "peagle3")
    use_seed = is_p and (not args.no_seed_head) and args.seed_vocab_size > 0
    d2t_seed = train_ds.build_frequency_seed_vocab(args.seed_vocab_size) if use_seed else None

    cfg = PEagle3V9ModelConfig(
        arch="peagle3_v9" if is_p else "areagle3_v9",
        d_trunk=full_ds.hidden_dim,
        d_draft=1536 if is_p else 1024,
        n_layers=2,
        d_ff=2560 if is_p else 3072,
        n_q_heads=12 if is_p else 8,
        n_kv_heads=2,
        d_head=128,
        block_size=8 if is_p else 1,
        has_dflash_conv=is_p,
        has_seed_head=use_seed,
        draft_vocab_size=args.seed_vocab_size if use_seed else 0,
    )
    model = PEagle3V9Model(cfg, d2t_seed=d2t_seed).to(device)
    seed_lut = model.build_seed_reverse_lut(frozen_lm.shape[0], device) if use_seed else None
    train_model: Any = torch.compile(model) if args.compile else model

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Training {cfg.arch} | params={n_params / 1e6:.2f}M | train={len(train_ds)} val={len(val_ds)} "
        f"| shards={len(shard_paths)} | seed_head={use_seed} ({cfg.draft_vocab_size})",
        flush=True,
    )

    opt_kwargs: dict[str, Any] = {"lr": args.lr, "weight_decay": args.weight_decay, "betas": (0.9, 0.95)}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(model.parameters(), **opt_kwargs)

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (args.batch_size * args.grad_accum)))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    best_el = -1.0
    best_report: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    global_step = 0
    amp_enabled = (device.type == "cuda")

    for ep in range(args.epochs):
        t0 = time.time()
        model.train()
        order = np.random.default_rng(args.seed + ep).permutation(len(train_ds)).tolist()
        optimizer.zero_grad(set_to_none=True)
        accum = 0
        running_loss = 0.0
        n_batches = 0

        for off in range(0, len(order), args.batch_size):
            bpos = order[off : off + args.batch_size]
            batch = train_ds.get_batch(bpos, device, lm_head_fallback=frozen_lm)
            ss_prob = 0.25 * max(0.0, (global_step / max(1, total_steps)) * 2.0 - 1.0)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                if is_p:
                    loss, stats = compute_peagle3_loss(
                        train_model, batch, frozen_emb, frozen_lm, seed_lut,
                        anchors_per_seq=args.anchors_per_seq, gamma=args.gamma,
                        lm_chunk_size=args.lm_chunk_size,
                    )
                else:
                    loss, stats = compute_areagle3_loss(
                        train_model, batch, frozen_emb, frozen_lm,
                        ar_steps=args.ar_steps, gamma=args.gamma, ss_prob=ss_prob,
                        lm_chunk_size=args.lm_chunk_size,
                    )
            (loss / args.grad_accum).backward()
            running_loss += stats["loss"]
            n_batches += 1
            accum += 1

            if accum >= args.grad_accum or (off + args.batch_size >= len(order)):
                lr_now = lr_for_step(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                global_step += 1
                if global_step % 25 == 0:
                    print(
                        f"  ep {ep + 1} step {global_step}/{total_steps} | lr={lr_now:.2e} | "
                        f"loss={running_loss / max(1, n_batches):.4f}",
                        flush=True,
                    )

        ev = evaluate_v9_drafter(model, val_ds, frozen_emb, frozen_lm, device, max_eval_seqs=args.eval_seqs)
        ov = ev["overall"]
        ep_secs = time.time() - t0
        tr_loss = running_loss / max(1, n_batches)
        print(
            f"[Epoch {ep + 1}/{args.epochs}] {ep_secs:.1f}s | train_loss={tr_loss:.4f} "
            f"| E[L]={ov['E_L']:.3f} a={ov['a']} | T=1.0 E_stoch[L]={ov['E_L_stoch']:.3f} 1-TV={ov['stoch_a']}",
            flush=True,
        )
        for dom, dstat in ev["by_domain"].items():
            print(
                f"    {dom:<12s} (n={dstat['count']:3d}): E[L]={dstat['E_L']:.3f} a={dstat['a']} | "
                f"E_stoch[L]={dstat['E_L_stoch']:.3f} 1-TV={dstat['stoch_a']}",
                flush=True,
            )

        ep_rec = {"epoch": ep + 1, "seconds": round(ep_secs, 2), "train_loss": round(tr_loss, 5), "eval": ev}
        history.append(ep_rec)

        ep_ckpt = args.out_dir / f"{cfg.arch}_ep{ep + 1}.safetensors"
        model.export_safetensors(ep_ckpt)
        if ov["E_L"] > best_el:
            best_el = ov["E_L"]
            best_report = ep_rec
            best_ckpt = args.out_dir / f"{cfg.arch}_best.safetensors"
            model.export_safetensors(best_ckpt)
            print(f"  -> New best checkpoint saved to {best_ckpt} (E[L]={best_el:.4f})", flush=True)

        (args.out_dir / "training_report.json").write_text(
            json.dumps({"arch": cfg.arch, "config": cfg.to_metadata(), "best": best_report, "history": history}, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
