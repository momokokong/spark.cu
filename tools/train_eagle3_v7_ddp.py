#!/usr/bin/env python3
"""2-Node PyTorch DDP Trainer for spark.cu v7 3-Tap EAGLE-3 + HASS (zh-TW + OpenClaw).

Uses explicit `dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)` across all
trainable parameters after gradient accumulation so `grad_checkpoint` and
custom `_ChunkedLMHeadSharpKLCE` autograd work cleanly with zero DDP hook hangs.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from train_eagle3_v7 import (  # noqa: E402
    Eagle3V7TeacherDataset,
    _extract_top1_ids,
    chunked_lm_head_sharp_kl_ce,
    compute_eagle3_v7_hass_loss,
    load_mtp_v7_from_checkpoint,
    read_teacher_v7_header,
    save_eagle3_v7_safetensors,
)

EVAL_GROUPS_OC: tuple[str, ...] = (
    "zh-TW",
    "ToolCall",
    "Code",
    "JSON/Math",
    "English",
    "French/Multilingual",
)


def load_split_and_domains_oc(
    manifest_jsonl: Path,
    num_seqs: int,
) -> tuple[list[int], list[int], list[str], list[str]]:
    rows = [json.loads(l) for l in manifest_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[:num_seqs]
    train_idx = [i for i, r in enumerate(rows) if str(r.get("split", "train")) != "val"]
    val_idx = [i for i, r in enumerate(rows) if str(r.get("split", "train")) == "val"]
    eval_groups = [str(r.get("eval_group", "zh-TW")) for r in rows]
    fine_groups = [str(r.get("fine_group", r.get("domain", "zh_tw"))) for r in rows]
    return train_idx, val_idx, eval_groups, fine_groups


@torch.no_grad()
def evaluate_mtp_oc(
    model: nn.Module,
    val_ds: Eagle3V7TeacherDataset,
    device: torch.device,
    eval_k: int = 5,
    batch_size: int = 4,
    lm_chunk_size: int = 512,
    min_anchor_pos: int = 32,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()

    def _bucket() -> dict[str, Any]:
        return {
            "count": np.zeros(eval_k, dtype=np.int64),
            "top1": np.zeros(eval_k, dtype=np.int64),
            "joint": np.zeros(eval_k, dtype=np.int64),
        }

    stats: dict[str, dict[str, Any]] = {g: _bucket() for g in list(EVAL_GROUPS_OC) + ["OVERALL"]}
    n_val = len(val_ds)
    for start in range(0, n_val, batch_size):
        b_pos = list(range(start, min(n_val, start + batch_size)))
        b_eg = [val_ds.eval_groups[p] for p in b_pos]
        batch = val_ds.get_batch(b_pos, device, lm_head_for_topk0=model.lm_head)
        tokens, taps, h_final = batch["tokens"], batch["taps"], batch["h_final"]
        top_ids, top_logits = batch["top_ids"], batch["top_logits"]
        bsz, seq_len = tokens.shape
        max_anchor = seq_len - 1 - eval_k
        a0 = min(min_anchor_pos, max(0, max_anchor - 1))
        n_a = max_anchor - a0
        k0 = v0 = h_prev = None
        k_chain: list[torch.Tensor] = []
        v_chain: list[torch.Tensor] = []
        joint_ok = torch.ones((bsz, n_a), dtype=torch.bool, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for k in range(eval_k):
                t_k = seq_len - 1 - k
                tok_in = tokens[:, 1 + k : 1 + k + t_k]
                h_in = (
                    model.fuse_3tap(taps[:, :t_k, :, :])
                    if (k == 0 and model.use_3tap and taps.shape[2] == 3)
                    else (h_final[:, :t_k, :] if k == 0 else h_prev[:, :t_k, :])
                )
                h_out, k_cur, v_cur, _ = model.forward_one_step(tok_in, h_in, k0, v0, k_chain, v_chain)
                if k == 0:
                    k0, v0 = k_cur, v_cur
                else:
                    k_chain.append(k_cur)
                    v_chain.append(v_cur)
                h_prev = h_out
                h_sl = h_out[:, a0:max_anchor, :]
                tgt_ids_sl = top_ids[:, a0 + 1 + k : max_anchor + 1 + k, :]
                tgt_lg_sl = top_logits[:, a0 + 1 + k : max_anchor + 1 + k, :]
                tgt_probs_sl = F.softmax(tgt_lg_sl, dim=-1)
                tgt_y1_sl = _extract_top1_ids(tgt_ids_sl, tgt_lg_sl)
                _, _, _, argmax_flat = chunked_lm_head_sharp_kl_ce(
                    h_sl.reshape(bsz * n_a, model.dim),
                    model.lm_head,
                    tgt_ids_sl.reshape(bsz * n_a, -1),
                    tgt_probs_sl.reshape(bsz * n_a, -1),
                    tgt_y1_sl.reshape(bsz * n_a),
                    1.0,
                    0.70,
                    0.30,
                    lm_chunk_size,
                )
                hit = argmax_flat.view(bsz, n_a) == tgt_y1_sl
                joint_ok = joint_ok & hit
                for bi in range(bsz):
                    t1_n = int(hit[bi].sum().item())
                    jn_n = int(joint_ok[bi].sum().item())
                    eg = b_eg[bi]
                    for bname in (eg, "OVERALL") if eg in stats else ("OVERALL",):
                        stats[bname]["count"][k] += n_a
                        stats[bname]["top1"][k] += t1_n
                        stats[bname]["joint"][k] += jn_n

    groups: dict[str, Any] = {}
    for g, st in stats.items():
        if st["count"][0] == 0:
            continue
        alpha = (st["top1"] / np.maximum(1, st["count"])).tolist()
        joint = (st["joint"] / np.maximum(1, st["count"])).tolist()
        el_emp = {f"K{kk}": round(1.0 + float(sum(joint[:kk])), 4) for kk in (3, 4, 5) if kk <= eval_k}
        groups[g] = {"n_anchors": int(st["count"][0]), "alpha": [round(x, 4) for x in alpha], "E_L_emp": el_emp}
    if was_training:
        model.train()
    return {"groups": groups}


def print_eval_oc(label: str, ev: dict[str, Any]) -> None:
    print(f"\n=== {label} ===", flush=True)
    hdr = f"{'Domain':20s} | {'a0':>6s} {'a1':>6s} {'a2':>6s} {'a3':>6s} {'a4':>6s} | {'E[L]@K3':>7s} {'E[L]@K4':>7s} {'E[L]@K5':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for g in list(EVAL_GROUPS_OC) + ["OVERALL"]:
        if g not in ev["groups"]:
            continue
        s = ev["groups"][g]
        cols = " ".join(f"{s['alpha'][i]*100:5.1f}%" for i in range(min(5, len(s["alpha"]))))
        el = s["E_L_emp"]
        print(f"{g:20s} | {cols} | {el.get('K3',0):7.3f} {el.get('K4',0):7.3f} {el.get('K5',0):7.3f}", flush=True)


def _select_score(ev: dict[str, Any]) -> float:
    el = ev["groups"]["OVERALL"]["E_L_emp"]
    return 0.5 * (float(el.get("K3", 0.0)) + float(el.get("K4", 0.0)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--master-addr", type=str, required=True)
    ap.add_argument("--master-port", type=int, default=29510)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--teacher-bin", type=Path, default=None)
    ap.add_argument("--manifest-jsonl", type=Path, default=None)
    ap.add_argument("--init-patch", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("eagle3_zhtw_oc_runs"))
    ap.add_argument("--export-name", type=str, default="eagle3_v7_heretic_zhtw_oc.safetensors")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--fc3tap-lr-mult", type=float, default=1.5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--kl-weight", type=float, default=0.70)
    ap.add_argument("--ce-weight", type=float, default=0.30)
    ap.add_argument("--cos-weight", type=float, default=0.05)
    ap.add_argument("--ss-prob", type=float, default=0.25)
    ap.add_argument("--ss-start-frac", type=float, default=0.40)
    ap.add_argument("--step-weights", type=str, default="1.0,0.90,0.85,0.75,0.65")
    ap.add_argument("--lm-chunk-size", type=int, default=512)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--max-steps", type=int, default=0, help="Optional cap for micro-benchmarking steps")
    args = ap.parse_args()

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    init_method = f"tcp://{args.master_addr}:{args.master_port}"
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=args.rank,
        world_size=args.world_size,
        timeout=datetime.timedelta(minutes=30),
    )
    is_main = args.rank == 0

    if args.smoke_test:
        x = torch.full((4096,), float(args.rank + 1), device=device, dtype=torch.float32)
        t0 = time.perf_counter()
        dist.all_reduce(x, op=dist.ReduceOp.AVG)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        expected = (args.world_size + 1) / 2.0
        ok = torch.allclose(x, torch.full_like(x, expected))
        print(f"[Smoke rank={args.rank}] all_reduce AVG={x[0].item():.4f} expected={expected:.4f} ok={ok} ({dt:.2f} ms)", flush=True)
        dist.destroy_process_group()
        assert ok
        return

    assert args.model_dir and args.teacher_bin and args.manifest_jsonl
    torch.manual_seed(args.seed + args.rank)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed + args.rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t_info = read_teacher_v7_header(args.teacher_bin)
    num_seqs = int(t_info["num_seqs"])
    train_idx, val_idx, eval_groups, fine_groups = load_split_and_domains_oc(args.manifest_jsonl, num_seqs)
    train_ds = Eagle3V7TeacherDataset(args.teacher_bin, train_idx, eval_groups, fine_groups)
    val_ds = Eagle3V7TeacherDataset(args.teacher_bin, val_idx, eval_groups, fine_groups)

    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[DDP] world={args.world_size} | teacher={args.teacher_bin} ({num_seqs} seqs x {t_info['seq_len']}) | "
            f"train={len(train_ds)} val={len(val_ds)} | bs={args.batch_size} x accum={args.grad_accum} x world={args.world_size} "
            f"= {args.batch_size * args.grad_accum * args.world_size} seqs/step",
            flush=True,
        )

    model = load_mtp_v7_from_checkpoint(
        model_dir=args.model_dir,
        device=device,
        use_3tap=True,
        init_patch=args.init_patch,
        low_vram_experts=False,
        train_indexer_aux=False,
        use_grad_checkpoint=True,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    with torch.no_grad():
        for p in trainable_params:
            dist.broadcast(p.data, src=0)
    dist.barrier()

    step_weights = [float(x) for x in args.step_weights.split(",") if x.strip()]
    best_score = -1.0
    baseline_eval = None
    if is_main and args.max_steps == 0:
        t_ev = time.time()
        baseline_eval = evaluate_mtp_oc(model, val_ds, device, eval_k=5, batch_size=args.eval_batch_size, lm_chunk_size=args.lm_chunk_size)
        print_eval_oc(f"BEFORE (Step 0 — Warm-Start {args.init_patch.name if args.init_patch else 'Stock'}, {time.time()-t_ev:.1f}s)", baseline_eval)
        best_score = _select_score(baseline_eval)
    dist.barrier()

    fc3_p, dec_p, nod_p = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "mtp_fc_3tap":
            fc3_p.append(p)
        elif p.ndim >= 2:
            dec_p.append(p)
        else:
            nod_p.append(p)
    pgs = []
    if fc3_p:
        pgs.append({"params": fc3_p, "lr": args.lr * args.fc3tap_lr_mult, "lr_mult": args.fc3tap_lr_mult, "weight_decay": args.weight_decay})
    pgs.append({"params": dec_p, "lr": args.lr, "lr_mult": 1.0, "weight_decay": args.weight_decay})
    pgs.append({"params": nod_p, "lr": args.lr, "lr_mult": 1.0, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(pgs, betas=(0.9, 0.95), eps=1e-8, fused=True)

    global_step_seqs = args.world_size * args.batch_size * args.grad_accum
    padded_len = int(math.ceil(len(train_ds) / global_step_seqs)) * global_step_seqs
    steps_per_epoch = padded_len // global_step_seqs
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def get_ss(step: int) -> float:
        start = int(total_steps * args.ss_start_frac)
        if step < start or args.ss_prob <= 0.0:
            return 0.0
        return args.ss_prob * min(1.0, float(step - start) / float(max(1, total_steps - start)))

    best_path = args.out_dir / args.export_name
    history: list[dict[str, Any]] = []
    opt_step = 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.default_rng(args.seed + epoch).permutation(len(train_ds)).tolist()
        if len(order) < padded_len:
            order.extend(order[: padded_len - len(order)])
        my_order = order[args.rank :: args.world_size]
        assert len(my_order) == steps_per_epoch * args.batch_size * args.grad_accum

        ep_t0 = time.time()
        run_m: dict[str, float] = {}
        run_n = 0
        optimizer.zero_grad(set_to_none=True)

        for st_i in range(steps_per_epoch):
            cur_ss = get_ss(opt_step)
            for acc_i in range(args.grad_accum):
                off = (st_i * args.grad_accum + acc_i) * args.batch_size
                b_pos = my_order[off : off + args.batch_size]
                batch = train_ds.get_batch(b_pos, device, lm_head_for_topk0=model.lm_head)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, m = compute_eagle3_v7_hass_loss(
                        model=model,
                        batch=batch,
                        step_weights=step_weights,
                        temp=args.temp,
                        kl_weight=args.kl_weight,
                        ce_weight=args.ce_weight,
                        cos_weight=args.cos_weight,
                        ss_prob=cur_ss,
                        detach_h=False,
                        lm_chunk_size=args.lm_chunk_size,
                    )
                (loss / float(args.grad_accum)).backward()
                for km, vm in m.items():
                    run_m[km] = run_m.get(km, 0.0) + vm
                run_n += 1

            # Sync gradients cleanly across both nodes
            for p in trainable_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p.data)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

            lr_now = get_lr(opt_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now * float(pg.get("lr_mult", 1.0))
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            if is_main and (opt_step % args.log_every == 0 or opt_step == 1 or opt_step == 2 or st_i + 1 == steps_per_epoch):
                avg_m = {km: vm / max(1, run_n) for km, vm in run_m.items()}
                accs = " ".join(f"a{i}={avg_m.get(f'acc_a{i}',0)*100:4.1f}%" for i in range(len(step_weights)))
                vram_peak = torch.cuda.max_memory_allocated(device) / 1e9
                dt_ep = time.time() - ep_t0
                step_s = dt_ep / max(1, st_i + 1)
                eta_m = (total_steps - opt_step) * step_s / 60.0
                print(
                    f"  [Ep {epoch}/{args.epochs} | step {opt_step:4d}/{total_steps}] loss={avg_m['loss']:.4f} | {accs} | "
                    f"gn={gnorm:.2f} lr={lr_now:.2e} ss={cur_ss:.3f} | {step_s:.2f}s/step peak={vram_peak:.1f}GB ETA={eta_m:.1f}m",
                    flush=True,
                )
                run_m.clear()
                run_n = 0

            if args.max_steps > 0 and opt_step >= args.max_steps:
                break

        if args.max_steps > 0 and opt_step >= args.max_steps:
            break

        dist.barrier()
        if is_main:
            t_ev = time.time()
            ev = evaluate_mtp_oc(model, val_ds, device, eval_k=5, batch_size=args.eval_batch_size, lm_chunk_size=args.lm_chunk_size)
            print_eval_oc(f"AFTER EPOCH {epoch}/{args.epochs} ({time.time()-t_ev:.1f}s)", ev)
            score = _select_score(ev)
            ov = ev["groups"]["OVERALL"]["E_L_emp"]
            history.append({"epoch": epoch, "opt_step": opt_step, "select_score": round(score, 4), "eval": ev})
            if score > best_score or not best_path.is_file():
                best_score = max(best_score, score)
                save_eagle3_v7_safetensors(
                    model,
                    best_path,
                    metadata={
                        "method": "eagle3_v7_3tap_hass_zhtw_openclaw_ddp",
                        "version": "v7",
                        "base_model": str(args.model_dir.name),
                        "epoch": str(epoch),
                        "val_E_L_K3": f"{ov.get('K3', 0):.4f}",
                        "val_E_L_K4": f"{ov.get('K4', 0):.4f}",
                        "val_E_L_K5": f"{ov.get('K5', 0):.4f}",
                    },
                )
            # Also save latest epoch checkpoint for safety
            save_eagle3_v7_safetensors(
                model,
                args.out_dir / f"{best_path.stem}_ep{epoch}.safetensors",
                metadata={"epoch": str(epoch), "val_E_L_K3": f"{ov.get('K3', 0):.4f}"},
            )
        dist.barrier()

    if is_main and args.max_steps == 0:
        report = {
            "elapsed_s": round(time.time() - t_start, 1),
            "total_steps": opt_step,
            "baseline": baseline_eval,
            "history": history,
            "best_score": round(best_score, 4),
            "best_path": str(best_path),
        }
        (args.out_dir / "ddp_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[DDP DONE] elapsed={report['elapsed_s']/60:.1f}m best_score={best_score:.4f} -> {best_path}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
