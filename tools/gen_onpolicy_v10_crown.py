#!/usr/bin/env python3
"""100K-150K Scaled, Long-Context, High-Diversity On-Policy Rollout Generator for EAGLE-3 v10 Crown.

Designed for 2x RTX PRO 6000 (96GB Blackwell) or 1x H200 (141GB) running parallel `spark-cu`
C32/C48 continuous-batching servers (`--base-urls http://127.0.0.1:8091/v1,http://127.0.0.1:8092/v1`).

5-Pillar Domain Mix (matching Tech2Wild + real agentic/coding/reasoning + multilingual,
ZERO overlap with held-out benchmarks):
  - 25% Coding & Algorithms (`code`): Python/C++/Rust/JS/TS, diffs, tool calls, SQL
  - 20% Math & Formal Reasoning (`math` 12% + `reasoning` 8%): `[THINK]` traces + step-by-step derivations
  - 20% Structured JSON / HTML / SQL / Markdown (`json`): tool schemas, API payloads, structured output
  - 20% General Prose / Technical Writing / Summarization / Q&A (`prose`)
  - 15% Multilingual (`french` 4.5%, `multilingual` 7.5%: PT/ES/DE/JA) + Long-Context 512-1024 continuation (3%)

Temperature Mix:
  - 75% Greedy (`temp=0.0`)
  - 25% Stochastic (`temp=0.7` / `0.85` / `1.0`, `top_p=0.95`) so BOTH T=0.0 AND T=1.0 acceptance jump!

Outputs:
  - `tokens_v10_crown_train_s{0..S-1}.bin` (`CHTK0001`, sharded for parallel multi-GPU `--dump-teacher-3tap`)
  - `tokens_v10_crown_val.bin` (`CHTK0001`, exact 360-seq stratified held-out validation set)
  - `tokens_v10_crown_train.manifest.jsonl` + `tokens_v10_crown_val.manifest.jsonl`
"""
from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import os
import random
import struct
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from gen_onpolicy_v7 import (  # noqa: E402
    RolloutTask,
    TekkenV15Tokenizer,
    _call_chat_completion,
    encode_v15_rollout,
)

CHTK_MAGIC = b"CHTK0001"
CHTK_HEADER_FMT = "<8sIIIIQ"
assert struct.calcsize(CHTK_HEADER_FMT) == 32

BANNED_EVAL_SUBSTRINGS = (
    "merge_intervals",
    "Ana is twice as old as Ben",
    "Spark Bench",
    "talking fox",
    "Marta Ruiz",
    "suspension bridges",
    "oceanic currents",
    "Tech2Wild",
    "HumanEval",
)

FINE_VAL_DOMAINS: tuple[str, ...] = ("code", "math", "json", "prose", "reasoning", "multilingual")


def _clean_prompt(text: str, min_chars: int = 25, max_chars: int = 1800) -> str | None:
    if not isinstance(text, str):
        return None
    s = text.strip()
    if len(s) < min_chars or len(s) > max_chars:
        return None
    for bad in BANNED_EVAL_SUBSTRINGS:
        if bad in s:
            return None
    return s


def _safe_stream(repo: str, **kwargs: Any):
    from datasets import load_dataset
    try:
        return load_dataset(repo, streaming=True, **kwargs)
    except Exception as e:
        print(f"  [WARN] Could not stream {repo} ({kwargs}): {e}", flush=True)
        return None


def _write_chtk0001(path: Path, seqs: list[list[int]], seq_len: int, vocab_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(seqs, dtype=np.int32)
    assert arr.ndim == 2 and arr.shape[1] == seq_len, f"Expected [N, {seq_len}], got {arr.shape}"
    tmp = path.with_suffix(".bin.tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack(CHTK_HEADER_FMT, CHTK_MAGIC, arr.shape[0], seq_len, vocab_size, 0, 0))
        f.write(np.ascontiguousarray(arr, dtype="<i4").tobytes())
    tmp.replace(path)


def build_v10_crown_tasks(
    num_seqs: int = 100000,
    val_seqs: int = 360,
    seed: int = 20261224,
) -> list[RolloutTask]:
    """Stream 100K-150K unique real-world prompts across all 5 v10 Crown domain pillars."""
    rng = random.Random(seed)
    seen: set[str] = set()

    # Exact 5-pillar allocation:
    #   25% code (20% Magicoder/Evol-Code/diffs/tool-calls + 5% SQL)
    #   20% math+reasoning (12% math + 8% formal reasoning with [THINK])
    #   20% json/html/sql/markdown formatting
    #   20% prose/technical writing/summarization/Q&A
    #   15% multilingual (4.5% french + 7.5% pt/es/de/ja) + 3.0% long-context continuation
    n_code_main = int(round(num_seqs * 0.21))
    n_sql = int(round(num_seqs * 0.04))
    n_math = int(round(num_seqs * 0.12))
    n_reasoning = int(round(num_seqs * 0.08))
    n_json = int(round(num_seqs * 0.20))
    n_prose = int(round(num_seqs * 0.20))
    n_french = int(round(num_seqs * 0.045))
    n_multi = int(round(num_seqs * 0.075))
    n_longctx = max(0, num_seqs - (n_code_main + n_sql + n_math + n_reasoning + n_json + n_prose + n_french + n_multi))

    # Each item: (domain, eval_group, fine_group, language, prompt, is_longctx)
    raw_items: list[tuple[str, str, str, str, str, bool]] = []

    def add_item(
        domain: str, eval_group: str, fine_group: str, lang: str, p: str | None, is_longctx: bool = False
    ) -> bool:
        if p is None:
            return False
        key = p[:220].lower()
        if key in seen:
            return False
        seen.add(key)
        raw_items.append((domain, eval_group, fine_group, lang, p, is_longctx))
        return True

    # ------------------------------------------------------------------
    # 1. Coding & Algorithms (25%: Magicoder + Evol-Code + SQL + diffs)
    # ------------------------------------------------------------------
    print(f"[v10Crown] 1/5 Streaming {n_code_main:,} Coding + {n_sql:,} SQL prompts...", flush=True)
    got_code = 0
    code_diff_wrappers = [
        "{q}\n\nProvide clean, production-ready code with type annotations, edge-case handling, and complexity analysis.",
        "Review and implement a solution for the following engineering task, showing a unified git diff or modular functions plus unit tests:\n\n{q}",
        "{q}",
    ]
    for repo, col in (
        ("ise-uiuc/Magicoder-Evol-Instruct-110K", "instruction"),
        ("nickrosh/Evol-Instruct-Code-80k-v1", "instruction"),
        ("TokenBender/code_instructions_122k_alpaca_style", "instruction"),
    ):
        if got_code >= n_code_main:
            break
        ds = _safe_stream(repo, split="train")
        if ds is None:
            continue
        for idx, row in enumerate(ds):
            if got_code >= n_code_main:
                break
            raw_p = str(row.get(col, "")).strip()
            inp = str(row.get("input", "")).strip()
            if inp:
                raw_p = f"{raw_p}\n\nInput:\n{inp}"
            if idx % 7 == 0:
                raw_p = code_diff_wrappers[got_code % len(code_diff_wrappers)].format(q=raw_p)
            p = _clean_prompt(raw_p, max_chars=1600)
            if add_item("code", "Code", "code", "en", p):
                got_code += 1
    print(f"  -> collected {got_code:,}/{n_code_main:,} Coding", flush=True)

    got_sql = 0
    ds = _safe_stream("b-mc2/sql-create-context", split="train")
    if ds is not None:
        for row in ds:
            if got_sql >= n_sql:
                break
            q = str(row.get("question", "")).strip()
            ctx = str(row.get("context", "")).strip()
            if not q or not ctx:
                continue
            p = _clean_prompt(
                f"Given the SQL table schema:\n```sql\n{ctx}\n```\n"
                f"Write an optimized SQL query to answer: {q}\n"
                f"Explain the join/aggregation plan, index recommendations, and edge cases."
            )
            if add_item("code", "Code", "code", "en", p):
                got_sql += 1
    print(f"  -> collected {got_sql:,}/{n_sql:,} SQL", flush=True)

    # ------------------------------------------------------------------
    # 2. Math (12%) & Formal Reasoning (8%) with [THINK] traces
    # ------------------------------------------------------------------
    print(f"[v10Crown] 2/5 Streaming {n_math:,} Math + {n_reasoning:,} Formal Reasoning prompts...", flush=True)
    got_math = 0
    for repo, col in (
        ("meta-math/MetaMathQA", "query"),
        ("AI-MO/NuminaMath-CoT", "problem"),
    ):
        if got_math >= n_math:
            break
        ds = _safe_stream(repo, split="train")
        if ds is None:
            continue
        for idx, row in enumerate(ds):
            if got_math >= n_math:
                break
            if repo.endswith("MetaMathQA") and idx % 3 != 0:
                continue
            p = _clean_prompt(str(row.get(col, "")), max_chars=1500)
            if add_item("math", "JSON/Math", "math", "en", p):
                got_math += 1
    print(f"  -> collected {got_math:,}/{n_math:,} Math", flush=True)

    got_reas = 0
    for repo, col in (
        ("AI-MO/NuminaMath-CoT", "problem"),
        ("meta-math/MetaMathQA", "query"),
    ):
        if got_reas >= n_reasoning:
            break
        ds = _safe_stream(repo, split="train")
        if ds is None:
            continue
        for idx, row in enumerate(ds):
            if got_reas >= n_reasoning:
                break
            if idx < 15000:
                continue
            base_q = _clean_prompt(str(row.get(col, "")), max_chars=1200)
            if not base_q:
                continue
            p = _clean_prompt(
                f"Solve the following problem carefully step by step, verifying intermediate results before giving the final answer:\n\n{base_q}",
                max_chars=1600,
            )
            if add_item("reasoning", "English", "reasoning", "en", p):
                got_reas += 1
    print(f"  -> collected {got_reas:,}/{n_reasoning:,} Reasoning", flush=True)

    # ------------------------------------------------------------------
    # 3. Structured JSON / HTML / SQL / Markdown (20%)
    # ------------------------------------------------------------------
    print(f"[v10Crown] 3/5 Streaming {n_json:,} JSON / HTML / Markdown / Tool-Calling prompts...", flush=True)
    got_json = 0

    # 3a: glaive-function-calling-v2 (up to 45% of JSON bucket)
    ds = _safe_stream("glaiveai/glaive-function-calling-v2", split="train")
    if ds is not None:
        cap_glaive = int(n_json * 0.45)
        for row in ds:
            if got_json >= cap_glaive:
                break
            sys_txt = str(row.get("system", "")).strip()
            chat_txt = str(row.get("chat", "")).strip()
            if "USER:" not in chat_txt:
                continue
            user_part = chat_txt.split("USER:", 1)[1].split("ASSISTANT:", 1)[0].strip()
            if not user_part or len(user_part) < 12:
                continue
            if "{" in sys_txt and "}" in sys_txt:
                schema_snip = sys_txt[sys_txt.find("{") : sys_txt.rfind("}") + 1][:750]
                p = _clean_prompt(
                    f"You have access to the following function schema:\n```json\n{schema_snip}\n```\n"
                    f"User request: {user_part}\n"
                    f"Respond with a valid JSON object containing the exact tool call (`name` and `arguments`) and a brief JSON rationale.",
                    max_chars=1600,
                )
            else:
                p = _clean_prompt(
                    f"Return a strictly valid JSON object (no prose outside JSON) answering:\n{user_part}",
                    max_chars=1400,
                )
            if add_item("json", "JSON/Math", "json", "en", p):
                got_json += 1
    print(f"  -> after glaive-fc-v2: {got_json:,}/{n_json:,} JSON", flush=True)

    # 3b: NousResearch/hermes-function-calling-v1 (wrapped against streaming parse errors)
    if got_json < int(n_json * 0.65):
        for cfg_name in ("func_calling_singleturn", "glaive_func_calling"):
            if got_json >= int(n_json * 0.65):
                break
            ds = _safe_stream("NousResearch/hermes-function-calling-v1", name=cfg_name, split="train")
            if ds is None:
                continue
            try:
                for row in ds:
                    if got_json >= int(n_json * 0.65):
                        break
                    convs = row.get("conversations", [])
                    sys_m, usr_m = "", ""
                    for m in convs:
                        frm = str(m.get("from", "")).lower()
                        val = str(m.get("value", "")).strip()
                        if frm == "system" and not sys_m:
                            sys_m = val[:650]
                        elif frm == "human" and not usr_m:
                            usr_m = val[:650]
                    if not usr_m:
                        continue
                    p = _clean_prompt(
                        (f"Schema/Instructions:\n{sys_m}\n\nRequest:\n{usr_m}\nRespond with valid JSON."
                         if sys_m else f"{usr_m}\nRespond strictly in valid JSON."),
                        max_chars=1600,
                    )
                    if add_item("json", "JSON/Math", "json", "en", p):
                        got_json += 1
            except Exception as e:
                print(f"  [WARN] Stream interrupted for hermes-fc ({cfg_name}): {e}", flush=True)
    print(f"  -> after hermes-fc: {got_json:,}/{n_json:,} JSON", flush=True)

    # 3c: Structured JSON / HTML / Markdown / SQL format wrappers on real ultrachat prompts
    if got_json < n_json:
        fmt_wrappers = [
            "Extract structured key facts, entities, and a detailed action plan as a strictly valid JSON object with keys `summary`, `entities`, `tags`, `risks`, and `action_items` for:\n\n{q}",
            "Design a realistic JSON API payload and JSON Schema (draft 2020-12) to fulfill the following task. Output valid JSON with `schema` and `example_payload` keys:\n\n{q}",
            "Analyze the following prompt and return a valid JSON agentic tool-execution plan with keys `intent`, `parameters`, `steps` (array of `{{\"tool\", \"args\", \"expected_output\"}}`), and `confidence`:\n\n{q}",
            "Create a clean, semantic HTML5 component (with inline Tailwind-style classes or clean CSS in a `<style>` tag) presenting the answer to:\n\n{q}",
            "Produce a well-structured Markdown technical specification (using headings, comparison tables, fenced YAML/JSON config block, and bullet checklist) for:\n\n{q}",
        ]
        ds = _safe_stream("HuggingFaceH4/ultrachat_200k", split="train_sft")
        if ds is not None:
            for idx, row in enumerate(ds):
                if idx < 45000:
                    continue
                if got_json >= n_json:
                    break
                base_q = _clean_prompt(row.get("prompt", ""), max_chars=750)
                if not base_q:
                    continue
                p = _clean_prompt(fmt_wrappers[got_json % len(fmt_wrappers)].format(q=base_q), max_chars=1500)
                if add_item("json", "JSON/Math", "json", "en", p):
                    got_json += 1
    print(f"  -> collected {got_json:,}/{n_json:,} JSON/Structured", flush=True)

    # ------------------------------------------------------------------
    # 4. General Prose / Technical Writing / Summarization / Q&A (20%)
    # ------------------------------------------------------------------
    print(f"[v10Crown] 4/5 Streaming {n_prose:,} Prose / Technical Writing prompts...", flush=True)
    got_prose = 0
    ds = _safe_stream("HuggingFaceH4/ultrachat_200k", split="train_sft")
    if ds is not None:
        for idx, row in enumerate(ds):
            if got_prose >= n_prose:
                break
            if idx >= 45000 and idx < 90000:
                continue  # reserved for structured wrappers above
            p = _clean_prompt(row.get("prompt", ""), max_chars=1500)
            if add_item("prose", "English", "prose", "en", p):
                got_prose += 1
    print(f"  -> collected {got_prose:,}/{n_prose:,} Prose", flush=True)

    # ------------------------------------------------------------------
    # 5. Multilingual (12%: FR/PT/ES/DE/JA) + Long-Context Continuation (3%)
    # ------------------------------------------------------------------
    print(
        f"[v10Crown] 5/5 Streaming {n_french:,} French + {n_multi:,} Multilingual (PT/ES/DE/JA) "
        f"+ {n_longctx:,} Long-Context prompts...",
        flush=True,
    )
    got_fr = 0
    multi_targets = {
        "pt": int(round(n_multi * 0.25)),
        "es": int(round(n_multi * 0.28)),
        "de": int(round(n_multi * 0.25)),
        "ja": max(1, n_multi - (
            int(round(n_multi * 0.25)) + int(round(n_multi * 0.28)) + int(round(n_multi * 0.25))
        )),
    }
    multi_counts = {k: 0 for k in multi_targets}

    def norm_lang(raw_l: str) -> str | None:
        s = raw_l.strip().lower()
        if s in ("fr", "fra", "french", "fr-fr"):
            return "fr"
        if s in ("pt", "pt-br", "pt-pt", "por", "portuguese"):
            return "pt"
        if s in ("es", "spa", "spanish", "es-es"):
            return "es"
        if s in ("de", "deu", "german", "de-de"):
            return "de"
        if s in ("ja", "jpn", "japanese"):
            return "ja"
        return None

    def try_add_lang(lang_code: str | None, text: str) -> bool:
        nonlocal got_fr
        if lang_code is None:
            return False
        if lang_code == "fr":
            if got_fr >= n_french:
                return False
            if add_item("french", "French/Multilingual", "french", "fr", _clean_prompt(text)):
                got_fr += 1
                return True
            return False
        if lang_code in multi_targets:
            if multi_counts[lang_code] >= multi_targets[lang_code]:
                return False
            if add_item("multilingual", "French/Multilingual", "multilingual", lang_code, _clean_prompt(text)):
                multi_counts[lang_code] += 1
                return True
        return False

    for repo in ("OpenAssistant/oasst2", "OpenAssistant/oasst1"):
        if got_fr >= n_french and sum(multi_counts.values()) >= n_multi:
            break
        ds = _safe_stream(repo, split="train")
        if ds is None:
            continue
        for row in ds:
            if got_fr >= n_french and sum(multi_counts.values()) >= n_multi:
                break
            if row.get("role") != "prompter":
                continue
            try_add_lang(norm_lang(str(row.get("lang", ""))), str(row.get("text", "")))

    if got_fr < n_french or sum(multi_counts.values()) < n_multi:
        ds = _safe_stream("CohereForAI/aya_dataset", split="train")
        if ds is not None:
            for row in ds:
                if got_fr >= n_french and sum(multi_counts.values()) >= n_multi:
                    break
                try_add_lang(norm_lang(str(row.get("language_code", row.get("language", "")))), str(row.get("inputs", "")))

    if got_fr < n_french:
        for repo, col in (
            ("bofenghuang/vigogne-instruction-following-v1.0", "instruction"),
            ("jpacifico/French-Alpaca-dataset-Instruct-35K", "instruction"),
            ("angeluriot/french_instruct", "prompt"),
        ):
            if got_fr >= n_french:
                break
            ds = _safe_stream(repo, split="train")
            if ds is None:
                continue
            for row in ds:
                if got_fr >= n_french:
                    break
                txt = str(row.get(col, row.get("instruction", row.get("prompt", ""))))
                inp = str(row.get("input", "")).strip()
                if inp:
                    txt = f"{txt}\n\n{inp}"
                try_add_lang("fr", txt)

    if got_fr < n_french or sum(multi_counts.values()) < n_multi:
        lang_instr = {
            "fr": "Réponds uniquement en français soigné (avec accents é, è, ê, ç, à, ù, œ). Donne une explication structurée et détaillée pour :\n\n",
            "pt": "Responda exclusivamente em português natural e claro (com acentos e cedilha). Explique detalhadamente com exemplos concretos:\n\n",
            "es": "Responde únicamente en español claro y natural (con acentos y ñ). Explica paso a paso con ejemplos:\n\n",
            "de": "Antworte ausschließlich auf präzisem Deutsch (mit Umlauten ä, ö, ü, ß). Erkläre ausführlich mit Beispielen:\n\n",
            "ja": "自然な日本語のみで詳しく構造化して回答してください。具体例も含めて説明してください：\n\n",
        }
        ds = _safe_stream("HuggingFaceH4/ultrachat_200k", split="train_sft")
        if ds is not None:
            for idx, row in enumerate(ds):
                if idx < 110000:
                    continue
                if got_fr >= n_french and sum(multi_counts.values()) >= n_multi:
                    break
                base_q = _clean_prompt(row.get("prompt", ""), max_chars=700)
                if not base_q:
                    continue
                if got_fr < n_french:
                    try_add_lang("fr", lang_instr["fr"] + base_q)
                else:
                    for lc, tgt in multi_targets.items():
                        if multi_counts[lc] < tgt:
                            try_add_lang(lc, lang_instr[lc] + base_q)
                            break
    print(f"  -> collected fr={got_fr:,}/{n_french:,}, multi={multi_counts}", flush=True)

    # 5b: Long-Context Continuation prompts (multi-paragraph context + deep continuation)
    got_lctx = 0
    if n_longctx > 0:
        ds = _safe_stream("HuggingFaceH4/ultrachat_200k", split="train_sft")
        if ds is not None:
            for idx, row in enumerate(ds):
                if idx < 145000:
                    continue
                if got_lctx >= n_longctx:
                    break
                msgs = row.get("messages", [])
                if not isinstance(msgs, list) or len(msgs) < 2:
                    continue
                u0 = str(msgs[0].get("content", "")).strip()
                a0 = str(msgs[1].get("content", "")).strip()
                if len(u0) < 30 or len(a0) < 400:
                    continue
                ctx_snip = a0[:1400]
                p = _clean_prompt(
                    f"Previous topic: {u0[:300]}\n\n"
                    f"Existing draft excerpt:\n{ctx_snip}\n\n"
                    f"Continue this document seamlessly from where it leaves off, adding concrete technical depth, "
                    f"worked examples, edge cases, and a structured concluding checklist.",
                    max_chars=2200,
                )
                if add_item("prose", "English", "prose", "en", p, is_longctx=True):
                    got_lctx += 1
    print(f"  -> collected {got_lctx:,}/{n_longctx:,} Long-Context continuations", flush=True)

    # Backfill if slightly short
    if len(raw_items) < num_seqs:
        need = num_seqs - len(raw_items)
        print(f"[v10Crown] Backfilling {need:,} prompts from ultrachat_200k...", flush=True)
        ds = _safe_stream("HuggingFaceH4/ultrachat_200k", split="train_sft")
        if ds is not None:
            for idx, row in enumerate(ds):
                if idx < 170000:
                    continue
                if add_item("prose", "English", "prose", "en", _clean_prompt(row.get("prompt", ""))):
                    if len(raw_items) >= num_seqs:
                        break

    rng.shuffle(raw_items)
    raw_items = raw_items[:num_seqs]

    # Exact stratified held-out validation split (`val_seqs`, default 360 = 60 per fine domain:
    # code, math, json, prose, reasoning, french+multilingual) — ZERO prompt overlap with train!
    val_per_bucket = max(1, val_seqs // 6)
    bucket_indices: dict[str, list[int]] = {k: [] for k in FINE_VAL_DOMAINS}
    for i, item in enumerate(raw_items):
        fg = item[2]
        bkey = "multilingual" if fg in ("french", "multilingual") else fg
        if bkey in bucket_indices:
            bucket_indices[bkey].append(i)

    val_set: set[int] = set()
    for bkey in FINE_VAL_DOMAINS:
        idxs = bucket_indices[bkey]
        # For multilingual val bucket, balance 50% french + 50% pt/es/de/ja
        if bkey == "multilingual":
            fr_idxs = [i for i in idxs if raw_items[i][2] == "french"]
            ot_idxs = [i for i in idxs if raw_items[i][2] != "french"]
            half = val_per_bucket // 2
            chosen = fr_idxs[:half] + ot_idxs[: (val_per_bucket - min(half, len(fr_idxs)))]
            if len(chosen) < val_per_bucket:
                rem = [i for i in idxs if i not in set(chosen)]
                chosen.extend(rem[: val_per_bucket - len(chosen)])
        else:
            chosen = idxs[:val_per_bucket]
        val_set.update(chosen)

    # Build RolloutTask list with 75% greedy (T=0.0) + 25% stochastic (T=0.7/0.85/1.0)
    # and reasoning_effort mix (100% low/medium for reasoning, 60% low for math/code, 35% low elsewhere)
    tasks: list[RolloutTask] = []
    for tid, (domain, eval_group, fine_group, lang, prompt, _is_lctx) in enumerate(raw_items):
        split = "val" if tid in val_set else "train"
        if domain == "reasoning":
            effort = "low"
        elif domain in ("math", "code"):
            effort = "low" if (tid % 10) < 6 else "none"
        else:
            effort = "low" if (tid % 10) < 3 else "none"

        # Held-out val uses exact greedy temp=0.0 for deterministic apples-to-apples evaluation;
        # train uses 75% greedy (0.0) + 25% stochastic (0.7 / 0.85 / 1.0)!
        if split == "val":
            temp = 0.0
        else:
            r20 = tid % 20
            if r20 < 15:
                temp = 0.0
            elif r20 < 17:
                temp = 0.7
            elif r20 < 19:
                temp = 0.85
            else:
                temp = 1.0

        tasks.append(
            RolloutTask(
                task_id=tid,
                domain=domain,
                eval_group=eval_group,
                fine_group=fine_group,
                language=lang,
                split=split,
                reasoning_effort=effort,
                temperature=temp,
                prompt=prompt,
            )
        )

    n_tr = sum(t.split == "train" for t in tasks)
    n_va = sum(t.split == "val" for t in tasks)
    n_stoch = sum(t.split == "train" and t.temperature > 0.0 for t in tasks)
    dom_counts: dict[str, int] = {}
    for t in tasks:
        dom_counts[t.fine_group] = dom_counts.get(t.fine_group, 0) + 1
    print(
        f"[v10Crown] Built {len(tasks):,} unique prompts | train={n_tr:,} (stoch={100.0 * n_stoch / max(1, n_tr):.1f}%) "
        f"| val={n_va:,} | fine_domains={dict(sorted(dom_counts.items()))}",
        flush=True,
    )
    return tasks


def run_multi_server_rollouts(
    tasks: list[RolloutTask],
    cache_jsonl: Path,
    base_urls: list[str],
    model: str,
    api_key: str,
    max_tokens: int,
    concurrency: int,
    timeout: float,
    retries: int,
    resume: bool,
    log_every: int,
) -> dict[int, dict[str, Any]]:
    """Run crash-safe parallel rollouts load-balanced across 1+ `spark-cu` HTTP servers."""
    cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[int, dict[str, Any]] = {}

    if resume and cache_jsonl.is_file():
        with open(cache_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    tid = int(rec["task_id"])
                    if rec.get("content") or rec.get("reasoning_content"):
                        completed[tid] = rec
                except Exception:
                    continue
        if completed:
            print(f"[Resume] Loaded {len(completed):,}/{len(tasks):,} completed rollouts from {cache_jsonl}", flush=True)
    elif cache_jsonl.is_file() and not resume:
        cache_jsonl.unlink()

    pending = [t for t in tasks if t.task_id not in completed]
    if not pending:
        print(f"[Live] All {len(tasks):,} rollouts already completed!", flush=True)
        return completed

    # Interleave domains + val first so early telemetry reflects full mix
    pending_sorted = sorted(pending, key=lambda t: (0 if t.split == "val" else 1, t.task_id % 128, t.domain, t.task_id))
    url_cycle = itertools.count()

    print(
        f"[Live] Starting {len(pending_sorted):,} on-policy rollouts across {len(base_urls)} server(s) "
        f"{base_urls} | C={concurrency} | max_tokens={max_tokens}...",
        flush=True,
    )

    def dispatch_one(task: RolloutTask) -> dict[str, Any]:
        idx = next(url_cycle)
        primary_url = base_urls[idx % len(base_urls)]
        # Long prompts get slightly higher completion cap for 512-768+ token coverage
        eff_max_tok = max_tokens if len(task.prompt) < 1200 else int(max_tokens * 1.25)
        try:
            return _call_chat_completion(primary_url, model, api_key, task, eff_max_tok, timeout, retries)
        except Exception:
            if len(base_urls) > 1:
                alt_url = base_urls[(idx + 1) % len(base_urls)]
                return _call_chat_completion(alt_url, model, api_key, task, eff_max_tok, timeout, max(1, retries - 1))
            raise

    write_lock = threading.Lock()
    t_start = time.perf_counter()
    done_now = 0
    failed_now = 0
    compl_tok_sum = 0
    think_cnt = 0
    stoch_cnt = 0

    with open(cache_jsonl, "a", encoding="utf-8", buffering=1024 * 1024) as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            # Bounded in-flight queue so 100K futures don't bloat Python RAM
            in_flight: dict[concurrent.futures.Future, RolloutTask] = {}
            task_iter = iter(pending_sorted)
            max_queued = concurrency * 4

            def refill() -> None:
                while len(in_flight) < max_queued:
                    try:
                        t = next(task_iter)
                    except StopIteration:
                        break
                    in_flight[pool.submit(dispatch_one, t)] = t

            refill()
            while in_flight:
                done_set, _ = concurrent.futures.wait(
                    in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done_set:
                    t = in_flight.pop(fut)
                    try:
                        rec = fut.result()
                        with write_lock:
                            completed[t.task_id] = rec
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            done_now += 1
                            ctok = int(rec.get("completion_tokens_srv", 0))
                            if ctok <= 0:
                                ctok = max(1, (len(rec.get("content", "")) + len(rec.get("reasoning_content", ""))) // 4)
                            compl_tok_sum += ctok
                            if rec.get("reasoning_content"):
                                think_cnt += 1
                            if float(rec.get("temperature", 0.0)) > 0.0:
                                stoch_cnt += 1
                            if done_now % log_every == 0 or done_now == len(pending_sorted):
                                fout.flush()
                                dt = max(1e-6, time.perf_counter() - t_start)
                                agg_tps = compl_tok_sum / dt
                                avg_ctok = compl_tok_sum / max(1, done_now)
                                rem = len(pending_sorted) - done_now - failed_now
                                eta_m = rem * (dt / max(1, done_now)) / 60.0
                                print(
                                    f"  [{len(completed):6d}/{len(tasks)}] "
                                    f"agg={agg_tps:7.1f} tok/s | avg_compl={avg_ctok:5.1f}t | "
                                    f"think={100.0 * think_cnt / max(1, done_now):4.1f}% | "
                                    f"stoch={100.0 * stoch_cnt / max(1, done_now):4.1f}% | "
                                    f"elapsed={dt / 60:5.1f}m | ETA={eta_m:5.1f}m",
                                    flush=True,
                                )
                    except Exception as e:
                        with write_lock:
                            failed_now += 1
                            if failed_now <= 25 or failed_now % 50 == 0:
                                print(f"  [WARN] fail #{failed_now}: {e}", file=sys.stderr, flush=True)
                refill()
            fout.flush()

    if failed_now > 0:
        print(
            f"[WARN] {failed_now:,} rollouts failed (completed={len(completed):,}/{len(tasks):,}).",
            file=sys.stderr,
            flush=True,
        )
    return completed


def build_sharded_tokens_and_manifests(
    records: list[dict[str, Any]],
    tok: TekkenV15Tokenizer,
    seq_len: int,
    out_dir: Path,
    num_shards: int = 2,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Tokenize Tekken v15 transcripts, pack domain-pure exact `seq_len`, and write sharded CHTK0001 files."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        domain = str(rec["domain"])
        split = str(rec.get("split", "train"))
        effort = str(rec.get("reasoning_effort", "none"))
        content = str(rec.get("content", ""))
        reasoning = str(rec.get("reasoning_content", ""))
        prompt = str(rec.get("prompt", ""))
        if not content and not reasoning:
            continue
        ids, prompt_len = encode_v15_rollout(tok, prompt, content, reasoning, effort)
        if len(ids) < 32:
            continue
        item = {
            "task_id": int(rec.get("task_id", -1)),
            "domain": domain,
            "eval_group": str(rec.get("eval_group", "English")),
            "fine_group": str(rec.get("fine_group", domain)),
            "language": str(rec.get("language", "en")),
            "split": split,
            "reasoning_effort": effort,
            "temperature": float(rec.get("temperature", 0.0)),
            "has_think": bool(reasoning),
            "prompt_len": int(prompt_len),
            "raw_tokens": int(len(ids)),
            "ids": ids,
        }
        buckets.setdefault((split, domain), []).append(item)

    def pack_domain(items: list[dict[str, Any]]) -> list[tuple[list[int], dict[str, Any]]]:
        if not items:
            return []
        out_seqs: list[tuple[list[int], dict[str, Any]]] = []
        n_items = len(items)
        cursor = 0
        for i in range(n_items):
            primary = items[i]
            buf = list(primary["ids"])
            packed_ids = [primary["task_id"]]
            has_think = primary["has_think"]
            # If rollout is long (> seq_len + 128), sample either prefix or continuation window
            # so long-context positions (512..1024) are represented while keeping exact seq_len!
            if len(buf) > seq_len + 128 and (i % 4 == 0):
                start_off = min(len(buf) - seq_len, max(0, primary["prompt_len"] // 2))
                seq = buf[start_off : start_off + seq_len]
            else:
                while len(buf) < seq_len:
                    nxt = items[cursor % n_items]
                    cursor += 1
                    buf.extend(nxt["ids"])
                    packed_ids.append(nxt["task_id"])
                    has_think = has_think or nxt["has_think"]
                seq = buf[:seq_len]
            meta = {
                "split": primary["split"],
                "domain": primary["domain"],
                "eval_group": primary["eval_group"],
                "fine_group": primary["fine_group"],
                "language": primary["language"],
                "reasoning_effort": primary["reasoning_effort"],
                "temperature": primary["temperature"],
                "has_think": bool(has_think),
                "prompt_len": int(min(primary["prompt_len"], seq_len)),
                "raw_tokens": int(primary["raw_tokens"]),
                "source_task_ids": packed_ids,
            }
            out_seqs.append((seq, meta))
        return out_seqs

    train_pairs: list[tuple[list[int], dict[str, Any]]] = []
    val_pairs: list[tuple[list[int], dict[str, Any]]] = []
    for (split, _dom), items in sorted(buckets.items()):
        packed = pack_domain(items)
        if split == "val":
            val_pairs.extend(packed)
        else:
            train_pairs.extend(packed)

    rng = random.Random(seed)
    rng.shuffle(train_pairs)

    if not train_pairs or not val_pairs:
        raise RuntimeError(f"Empty split after packing: train={len(train_pairs)}, val={len(val_pairs)}")

    # Write dedicated val360 binary + manifest
    val_bin = out_dir / "tokens_v10_crown_val.bin"
    val_manifest = out_dir / "tokens_v10_crown_val.manifest.jsonl"
    _write_chtk0001(val_bin, [p[0] for p in val_pairs], seq_len, tok.vocab_size)
    with open(val_manifest, "w", encoding="utf-8") as f:
        for i, (_, m) in enumerate(val_pairs):
            f.write(json.dumps({"seq_idx": i, **m}, ensure_ascii=False) + "\n")

    # Write sharded train binaries (so N GPUs run `--dump-teacher-3tap` in parallel!) + unified train manifest
    num_shards = max(1, int(num_shards))
    shard_paths: list[str] = []
    n_tr = len(train_pairs)
    shard_size = (n_tr + num_shards - 1) // num_shards
    for s_idx in range(num_shards):
        lo = s_idx * shard_size
        hi = min(n_tr, lo + shard_size)
        if lo >= hi:
            continue
        sp = out_dir / f"tokens_v10_crown_train_s{s_idx}.bin"
        _write_chtk0001(sp, [p[0] for p in train_pairs[lo:hi]], seq_len, tok.vocab_size)
        shard_paths.append(str(sp))

    train_manifest = out_dir / "tokens_v10_crown_train.manifest.jsonl"
    with open(train_manifest, "w", encoding="utf-8") as f:
        for i, (_, m) in enumerate(train_pairs):
            f.write(json.dumps({"seq_idx": i, **m}, ensure_ascii=False) + "\n")

    summary = {
        "seq_len": seq_len,
        "vocab_size": tok.vocab_size,
        "train_seqs": len(train_pairs),
        "val_seqs": len(val_pairs),
        "total_tokens": (len(train_pairs) + len(val_pairs)) * seq_len,
        "train_shards": shard_paths,
        "val_bin": str(val_bin),
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "dataset_summary_v10_crown.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Packed] train={len(train_pairs):,} seqs ({num_shards} shards) | val={len(val_pairs):,} seqs | "
        f"seq_len={seq_len} | total={summary['total_tokens'] / 1e6:.2f}M tokens | {summary['elapsed_s']:.1f}s",
        flush=True,
    )
    return summary


def cmd_self_test() -> None:
    import tempfile
    from gen_onpolicy_v7 import _MockTekkenTokenizer

    print("Running gen_onpolicy_v10_crown.py self-test...")
    tok = _MockTekkenTokenizer()
    recs: list[dict[str, Any]] = []
    domains = [
        ("code", "Code", "code", "en"),
        ("math", "JSON/Math", "math", "en"),
        ("json", "JSON/Math", "json", "en"),
        ("prose", "English", "prose", "en"),
        ("reasoning", "English", "reasoning", "en"),
        ("french", "French/Multilingual", "french", "fr"),
        ("multilingual", "French/Multilingual", "multilingual", "pt"),
    ]
    for tid in range(140):
        dom, eg, fg, lg = domains[tid % len(domains)]
        split = "val" if tid < 28 else "train"
        recs.append({
            "task_id": tid,
            "domain": dom,
            "eval_group": eg,
            "fine_group": fg,
            "language": lg,
            "split": split,
            "reasoning_effort": "low" if dom in ("math", "reasoning") else "none",
            "temperature": 0.0 if (split == "val" or tid % 4 != 0) else 0.85,
            "prompt": f"Solve task #{tid} in domain {dom}: " + ("word " * 25),
            "reasoning_content": ("step by step reasoning " * 15) if dom in ("math", "reasoning") else "",
            "content": f"Detailed response for task #{tid}: " + ("solution token " * 90),
        })

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        summary = build_sharded_tokens_and_manifests(recs, tok, seq_len=128, out_dir=out, num_shards=2)
        assert summary["train_seqs"] == 112 and summary["val_seqs"] == 28
        assert len(summary["train_shards"]) == 2
        for sp in summary["train_shards"] + [summary["val_bin"]]:
            raw = Path(sp).read_bytes()
            magic, n_s, sl, vs, _, _ = struct.unpack(CHTK_HEADER_FMT, raw[:32])
            assert magic == CHTK_MAGIC and sl == 128 and vs == tok.vocab_size
            assert len(raw) == 32 + n_s * sl * 4
    print("  [PASS] Sharded CHTK0001 + val360 + manifest generation verified!")
    print("ALL SELF-TESTS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="EAGLE-3 v10 Crown Scaled On-Policy Rollout Generator")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument(
        "--base-urls",
        type=str,
        default="http://127.0.0.1:8091/v1",
        help="Comma-separated OpenAI-compatible spark-cu server URLs (e.g. GPU0 + GPU1)",
    )
    ap.add_argument("--model", type=str, default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--api-key", type=str, default=os.environ.get("SPARK_API_KEY", ""))
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=448)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pack-only", action="store_true", help="Skip live rollouts and pack existing cache JSONL")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--tekken-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/v10_crown_data"))
    ap.add_argument("--num-seqs", type=int, default=100000)
    ap.add_argument("--val-seqs", type=int, default=360)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    if args.self_test:
        cmd_self_test()
        return
    if args.tekken_json is None:
        ap.error("--tekken-json is required (unless --self-test)")

    tok = TekkenV15Tokenizer(args.tekken_json)
    print(f"Loaded Tekken v15 tokenizer ({tok.vocab_size:,} vocab, backend={tok.backend})", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks_cache = args.out_dir / f"tasks_v10_crown_{args.num_seqs}.jsonl"
    if (args.resume or args.pack_only) and tasks_cache.is_file():
        tasks = []
        with open(tasks_cache, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    tasks.append(RolloutTask(**json.loads(line)))
        print(f"[Resume] Loaded {len(tasks):,} cached tasks from {tasks_cache}", flush=True)
    else:
        tasks = build_v10_crown_tasks(num_seqs=args.num_seqs, val_seqs=args.val_seqs, seed=args.seed)
        with open(tasks_cache, "w", encoding="utf-8") as f:
            for t in tasks:
                f.write(json.dumps(asdict(t), ensure_ascii=False) + "\n")
        print(f"[Cache] Saved {len(tasks):,} tasks to {tasks_cache}", flush=True)

    cache_jsonl = args.out_dir / "rollouts_v10_crown.jsonl"
    base_urls = [u.strip() for u in args.base_urls.split(",") if u.strip()]

    if args.pack_only:
        completed: dict[int, dict[str, Any]] = {}
        with open(cache_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    completed[int(rec["task_id"])] = rec
        print(f"[PackOnly] Loaded {len(completed):,} rollouts from {cache_jsonl}", flush=True)
    else:
        completed = run_multi_server_rollouts(
            tasks=tasks,
            cache_jsonl=cache_jsonl,
            base_urls=base_urls,
            model=args.model,
            api_key=args.api_key,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            timeout=args.timeout,
            retries=args.retries,
            resume=args.resume,
            log_every=args.log_every,
        )

    records = [completed[t.task_id] for t in tasks if t.task_id in completed]
    build_sharded_tokens_and_manifests(
        records=records,
        tok=tok,
        seq_len=args.seq_len,
        out_dir=args.out_dir,
        num_shards=args.num_shards,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
