#!/usr/bin/env python3
"""20,000-Prompt Real-World Wild On-Policy Rollout Generator for spark.cu V9 P-EAGLE-3 & AR-EAGLE-3.

Streams 20,000 unique real human prompts across 6 balanced domains:
  - code         (~30% = 6,000): ise-uiuc/Magicoder-Evol-Instruct-110K + b-mc2/sql-create-context
  - math         (~20% = 4,000): meta-math/MetaMathQA (GSM8K/MATH/STEM step-by-step)
  - json         (~15% = 3,000): NousResearch/hermes-function-calling-v1 + Salesforce/xlam-function-calling-60k + structured JSON extraction fallback
  - prose        (~20% = 4,000): HuggingFaceH4/ultrachat_200k
  - french       (~7.5% = 1,500): OpenAssistant/oasst2 + oasst1 + CohereForAI/aya_dataset (fr)
  - multilingual (~7.5% = 1,500): OpenAssistant/oasst2 + oasst1 + CohereForAI/aya_dataset (pt, es, de, ja, zh)

Outputs `tokens_v9.bin` (`CHTK0001`) + `manifest.jsonl` (exact domain tags: code/math/json/prose/french/multilingual).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from gen_onpolicy_v7 import (
    RolloutTask,
    TekkenV15Tokenizer,
    build_tokens_and_manifest,
    run_live_rollouts,
)

BANNED_EVAL_SUBSTRINGS = (
    "merge_intervals",
    "Ana is twice as old as Ben",
    "Spark Bench",
    "talking fox",
    "Marta Ruiz",
    "suspension bridges",
    "oceanic currents",
)


def _clean_prompt(text: str, max_chars: int = 1200) -> str | None:
    if not isinstance(text, str):
        return None
    s = text.strip()
    if len(s) < 25 or len(s) > max_chars:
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


def build_wild_20k_tasks(
    num_seqs: int = 20000,
    val_ratio: float = 0.03,
    seed: int = 20261222,
) -> list[RolloutTask]:
    rng = random.Random(seed)
    seen: set[str] = set()

    n_code_main = int(round(num_seqs * 0.25))   # 5,000 Magicoder (Py/C++/Rust/TS/Shell/HTML)
    n_sql = int(round(num_seqs * 0.05))         # 1,000 SQL
    n_math = int(round(num_seqs * 0.20))        # 4,000 Math & Reasoning
    n_json = int(round(num_seqs * 0.15))        # 3,000 JSON / Tool Calling / Function Schemas
    n_prose = int(round(num_seqs * 0.20))       # 4,000 General Prose / Q&A / Summary
    n_french = int(round(num_seqs * 0.075))     # 1,500 French (é è ç à ù œ)
    n_multi = num_seqs - (n_code_main + n_sql + n_math + n_json + n_prose + n_french)  # 1,500 PT/ES/DE/JA/ZH

    raw_items: list[tuple[str, str, str, str, str]] = []
    # (domain, eval_group, fine_group, language, prompt)

    def add_item(domain: str, eval_group: str, fine_group: str, lang: str, p: str | None) -> bool:
        if p is None:
            return False
        key = p[:200].lower()
        if key in seen:
            return False
        seen.add(key)
        raw_items.append((domain, eval_group, fine_group, lang, p))
        return True

    # 1. Coding (5,000 Magicoder + 1,000 SQL -> domain="code")
    print(f"[Wild20K] 1/6 Streaming {n_code_main} Coding prompts (Magicoder-Evol-Instruct-110K)...", flush=True)
    got = 0
    ds = _safe_stream("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train")
    if ds is not None:
        for idx, row in enumerate(ds):
            if idx % 2 != 0:
                continue
            p = _clean_prompt(row.get("instruction", ""), max_chars=1400)
            if add_item("code", "Code", "code", "en", p):
                got += 1
                if got >= n_code_main:
                    break
    print(f"  -> collected {got}/{n_code_main} Coding", flush=True)

    print(f"[Wild20K] 1b/6 Streaming {n_sql} SQL prompts (b-mc2/sql-create-context)...", flush=True)
    got_sql = 0
    ds = _safe_stream("b-mc2/sql-create-context", split="train")
    if ds is not None:
        for idx, row in enumerate(ds):
            if idx % 3 != 0:
                continue
            q = str(row.get("question", "")).strip()
            ctx = str(row.get("context", "")).strip()
            if not q or not ctx:
                continue
            p = _clean_prompt(
                f"Given the SQL table schema:\n```sql\n{ctx}\n```\n"
                f"Write an optimized SQL query to answer: {q}\n"
                f"Briefly explain the query logic and edge cases."
            )
            if add_item("code", "Code", "code", "en", p):
                got_sql += 1
                if got_sql >= n_sql:
                    break
    print(f"  -> collected {got_sql}/{n_sql} SQL", flush=True)

    # 2. Math & Reasoning (4,000 MetaMathQA -> domain="math")
    print(f"[Wild20K] 2/6 Streaming {n_math} Math prompts (meta-math/MetaMathQA)...", flush=True)
    got = 0
    ds = _safe_stream("meta-math/MetaMathQA", split="train")
    if ds is not None:
        for idx, row in enumerate(ds):
            if idx % 5 != 0:
                continue
            p = _clean_prompt(row.get("query", ""))
            if add_item("math", "JSON/Math", "math", "en", p):
                got += 1
                if got >= n_math:
                    break
    print(f"  -> collected {got}/{n_math} Math", flush=True)

    # 3. Structured JSON / Tool Calling / Function Schemas (3,000 -> domain="json")
    print(f"[Wild20K] 3/6 Streaming {n_json} JSON / Tool-Calling prompts...", flush=True)
    got_json = 0

    # Source 3a: glaiveai/glaive-function-calling-v2
    ds = _safe_stream("glaiveai/glaive-function-calling-v2", split="train")
    if ds is not None:
        for idx, row in enumerate(ds):
            if got_json >= int(n_json * 0.65):
                break
            sys_txt = str(row.get("system", "")).strip()
            chat_txt = str(row.get("chat", "")).strip()
            if "USER:" not in chat_txt:
                continue
            user_part = chat_txt.split("USER:", 1)[1].split("ASSISTANT:", 1)[0].strip()
            if not user_part or len(user_part) < 12:
                continue
            if "{" in sys_txt and "}" in sys_txt:
                schema_snip = sys_txt[sys_txt.find("{") : sys_txt.rfind("}") + 1][:700]
                p = _clean_prompt(
                    f"You have access to the following function schema:\n```json\n{schema_snip}\n```\n"
                    f"User request: {user_part}\n"
                    f"Respond with a valid JSON object containing the exact tool call (`name` and `arguments`) or a concise JSON answer.",
                    max_chars=1400,
                )
            else:
                p = _clean_prompt(
                    f"Return a strictly valid JSON object (no markdown prose outside JSON) answering:\n{user_part}",
                    max_chars=1200,
                )
            if add_item("json", "JSON/Math", "json", "en", p):
                got_json += 1
    print(f"  -> after glaive-fc-v2: {got_json}/{n_json} JSON", flush=True)

    # Source 3b: NousResearch/hermes-function-calling-v1 (func_calling_singleturn / json_mode)
    if got_json < n_json:
        for cfg_name in ("json_mode_singleturn", "func_calling_singleturn"):
            if got_json >= n_json:
                break
            ds = _safe_stream("NousResearch/hermes-function-calling-v1", name=cfg_name, split="train")
            if ds is None:
                continue
            for row in ds:
                if got_json >= n_json:
                    break
                convs = row.get("conversations", [])
                sys_m, usr_m = "", ""
                for m in convs:
                    frm = str(m.get("from", "")).lower()
                    val = str(m.get("value", "")).strip()
                    if frm == "system" and not sys_m:
                        sys_m = val[:600]
                    elif frm == "human" and not usr_m:
                        usr_m = val[:600]
                if not usr_m:
                    continue
                p = _clean_prompt(
                    (f"Schema/Instructions:\n{sys_m}\n\nRequest:\n{usr_m}\nRespond with valid JSON."
                     if sys_m else f"{usr_m}\nRespond strictly in valid JSON."),
                    max_chars=1400,
                )
                if add_item("json", "JSON/Math", "json", "en", p):
                    got_json += 1
    print(f"  -> after hermes-fc: {got_json}/{n_json} JSON", flush=True)

    # Source 3c: Fallback structured JSON prompts derived from real ultrachat prompts if still short
    if got_json < n_json:
        json_wrappers = [
            "Extract structured key facts, entities, and a 3-bullet action plan as a strictly valid JSON object with keys `summary`, `entities`, `tags`, and `action_items` for the following request:\n\n{q}",
            "Design a realistic JSON API payload and OpenAPI-style JSON schema to fulfill the following task. Output valid JSON with `schema` and `example_payload` keys:\n\n{q}",
            "Analyze the following prompt and return a valid JSON tool-execution plan with keys `intent`, `parameters`, `steps` (array of objects with `tool`, `args`, `expected_output`), and `confidence`:\n\n{q}",
        ]
        ds = _safe_stream("HuggingFaceH4/ultrachat_200k", split="train_sft")
        if ds is not None:
            for idx, row in enumerate(ds):
                if idx < 40000:
                    continue
                if got_json >= n_json:
                    break
                base_q = _clean_prompt(row.get("prompt", ""), max_chars=700)
                if not base_q:
                    continue
                p = _clean_prompt(json_wrappers[got_json % len(json_wrappers)].format(q=base_q), max_chars=1200)
                if add_item("json", "JSON/Math", "json", "en", p):
                    got_json += 1
    print(f"  -> collected {got_json}/{n_json} JSON", flush=True)

    # 4. General Prose, Summarization, Q&A, Creative (4,000 ultrachat_200k -> domain="prose")
    print(f"[Wild20K] 4/6 Streaming {n_prose} Prose prompts (HuggingFaceH4/ultrachat_200k)...", flush=True)
    got = 0
    ds = _safe_stream("HuggingFaceH4/ultrachat_200k", split="train_sft")
    if ds is not None:
        for idx, row in enumerate(ds):
            if idx % 3 != 0:
                continue
            p = _clean_prompt(row.get("prompt", ""))
            if add_item("prose", "English", "prose", "en", p):
                got += 1
                if got >= n_prose:
                    break
    print(f"  -> collected {got}/{n_prose} Prose", flush=True)

    # 5 & 6. French (1,500 -> domain="french") & Multilingual (1,500 -> domain="multilingual": pt, es, de, ja, zh)
    print(f"[Wild20K] 5-6/6 Streaming {n_french} French + {n_multi} Multilingual prompts...", flush=True)
    got_fr = 0
    multi_targets = {
        "es": int(round(n_multi * 0.28)),
        "pt": int(round(n_multi * 0.22)),
        "de": int(round(n_multi * 0.22)),
        "ja": int(round(n_multi * 0.14)),
        "zh": max(1, n_multi - (
            int(round(n_multi * 0.28))
            + int(round(n_multi * 0.22))
            + int(round(n_multi * 0.22))
            + int(round(n_multi * 0.14))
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
        if s in ("zh", "zho", "chinese", "zh-cn", "zh-tw"):
            return "zh"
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

    # Source 5a: OpenAssistant/oasst2 + OpenAssistant/oasst1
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
            lc = norm_lang(str(row.get("lang", "")))
            try_add_lang(lc, str(row.get("text", "")))
    print(f"  -> after oasst2+oasst1: fr={got_fr}/{n_french}, multi={multi_counts}", flush=True)

    # Source 5b: CohereForAI/aya_dataset (real human-written prompts in fr, pt, es, de, ja, zh!)
    if got_fr < n_french or sum(multi_counts.values()) < n_multi:
        ds = _safe_stream("CohereForAI/aya_dataset", split="train")
        if ds is not None:
            for row in ds:
                if got_fr >= n_french and sum(multi_counts.values()) >= n_multi:
                    break
                lc = norm_lang(str(row.get("language_code", row.get("language", ""))))
                try_add_lang(lc, str(row.get("inputs", "")))
    print(f"  -> after aya_dataset: fr={got_fr}/{n_french}, multi={multi_counts}", flush=True)

    # Source 5c: Real French instruction datasets (bofenghuang/vigogne-instruction-following-v1.0 or BAAI/Infinity-Instruct or multilingual prompts)
    if got_fr < n_french:
        for repo, col in (
            ("bofenghuang/vigogne-instruction-following-v1.0", "instruction"),
            ("angeluriot/french_instruct", "prompt"),
            ("jpacifico/French-Alpaca-dataset-Instruct-35K", "instruction"),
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
    print(f"  -> after French instruct: fr={got_fr}/{n_french}", flush=True)

    # Source 5d: If any multilingual lang or French is still short, use real multilingual prompts from CohereLabs/aya_collection_language_split or natural translation/response instructions
    if got_fr < n_french or sum(multi_counts.values()) < n_multi:
        lang_instr = {
            "fr": "Réponds uniquement en français soigné (avec accents é, è, ê, ç, à, ù, œ). Explique en détail et donne des exemples concrets pour la question suivante :\n\n",
            "es": "Responde únicamente en español claro y natural (con acentos y ñ). Explica con detalle la siguiente cuestión:\n\n",
            "pt": "Responda apenas em português natural (com acentos e cedilha). Explique detalhadamente o seguinte tópico:\n\n",
            "de": "Antworte ausschließlich auf präzisem Deutsch (mit Umlauten ä, ö, ü, ß). Erkläre ausführlich:\n\n",
            "ja": "自然な日本語のみで詳しく回答してください。具体例も含めて説明してください：\n\n",
            "zh": "请仅用自然流畅的中文详细回答以下问题，并给出具体例子：\n\n",
        }
        ds = _safe_stream("HuggingFaceH4/ultrachat_200k", split="train_sft")
        if ds is not None:
            for idx, row in enumerate(ds):
                if idx < 70000:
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
    print(f"  -> FINAL fr={got_fr}/{n_french}, multi={multi_counts} (sum={sum(multi_counts.values())}/{n_multi})", flush=True)

    # Backfill if total slightly short
    if len(raw_items) < num_seqs:
        need = num_seqs - len(raw_items)
        print(f"[Wild20K] Backfilling {need} prose prompts from ultrachat_200k...", flush=True)
        ds = _safe_stream("HuggingFaceH4/ultrachat_200k", split="train_sft")
        if ds is not None:
            for idx, row in enumerate(ds):
                if idx < 110000:
                    continue
                if add_item("prose", "English", "prose", "en", _clean_prompt(row.get("prompt", ""))):
                    if len(raw_items) >= num_seqs:
                        break

    rng.shuffle(raw_items)
    raw_items = raw_items[:num_seqs]

    # Stratified train/val split by domain (ZERO prompt overlap across all 6 domains!)
    by_dom: dict[str, list[int]] = {}
    for i, item in enumerate(raw_items):
        by_dom.setdefault(item[0], []).append(i)

    val_set: set[int] = set()
    for d, idxs in by_dom.items():
        n_val_d = max(16, int(round(len(idxs) * val_ratio)))
        for idx in idxs[:n_val_d]:
            val_set.add(idx)

    tasks: list[RolloutTask] = []
    for tid, (domain, eval_group, fine_group, lang, prompt) in enumerate(raw_items):
        split = "val" if tid in val_set else "train"
        # 60% reasoning_effort="low", 40% "none"; 65% temp=0.0, 35% temp=0.7
        effort = "low" if (tid % 10) < 6 else "none"
        temp = 0.0 if (tid % 20) < 13 else 0.7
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

    dom_counts = {d: len(v) for d, v in sorted(by_dom.items())}
    print(
        f"[Wild20K] Built {len(tasks):,} unique prompts | train={sum(t.split=='train' for t in tasks):,} "
        f"| val={sum(t.split=='val' for t in tasks):,} | domains={dom_counts}",
        flush=True,
    )
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description="20K Wild On-Policy Rollout Generator for spark.cu V9")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8091/v1")
    ap.add_argument("--model", type=str, default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--api-key", type=str, default=os.environ.get("SPARK_API_KEY", ""))
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--tekken-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/v9_stock_20k_data"))
    ap.add_argument("--num-seqs", type=int, default=20000)
    ap.add_argument("--seq-len", type=int, default=384)
    ap.add_argument("--val-ratio", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    tok = TekkenV15Tokenizer(args.tekken_json)
    print(f"Loaded Tekken v15 tokenizer ({tok.vocab_size:,} vocab, backend={tok.backend})", flush=True)

    # Cache tasks JSONL so --resume skips re-streaming HuggingFace datasets!
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks_cache = args.out_dir / "tasks_20k.jsonl"
    if args.resume and tasks_cache.is_file():
        tasks = []
        with open(tasks_cache, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    tasks.append(RolloutTask(**json.loads(line)))
        print(f"[Resume] Loaded {len(tasks):,} cached tasks from {tasks_cache}", flush=True)
    else:
        tasks = build_wild_20k_tasks(num_seqs=args.num_seqs, val_ratio=args.val_ratio, seed=args.seed)
        with open(tasks_cache, "w", encoding="utf-8") as f:
            for t in tasks:
                f.write(json.dumps(t.__dict__, ensure_ascii=False) + "\n")
        print(f"[Cache] Saved {len(tasks):,} tasks to {tasks_cache}", flush=True)

    cache_jsonl = args.out_dir / "rollouts_v9_20k.jsonl"
    completed = run_live_rollouts(
        tasks=tasks,
        cache_jsonl=cache_jsonl,
        base_url=args.base_url,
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
    build_tokens_and_manifest(
        records=records,
        tok=tok,
        num_seqs=args.num_seqs,
        seq_len=args.seq_len,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    # Symlink manifest.jsonl -> tokens_v7.manifest.jsonl for convenience
    m_src = args.out_dir / "tokens_v7.manifest.jsonl"
    m_dst = args.out_dir / "manifest.jsonl"
    if m_src.is_file() and not m_dst.exists():
        m_dst.symlink_to(m_src.name)


if __name__ == "__main__":
    main()
