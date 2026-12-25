#!/usr/bin/env python3
"""Dual-Node On-Policy Rollout Generator: Heretic + zh-TW + OpenClaw Tool Calling.

Generates 3,200 diverse on-policy rollouts (1.64M tokens at seq_len=512) with
ZERO external pip dependencies beyond stdlib + numpy, pulling optional real HF
prompts via the HuggingFace Datasets Server HTTP API (10s timeout) and backing
up with rich combinatorial Taiwan Traditional Chinese, OpenClaw Emoji, and real
tool-calling prompt generators.

Domain Mix (default 3,200 seqs, 5% stratified held-out validation = 160 seqs):
  - zh_tw         (35% = 1,120, eval_group="zh-TW")
  - tool_calling  (20% =   640, eval_group="ToolCall", 50% zh-TW / 50% EN)
  - code_sql_json (20% =   640, eval_group="Code" / "JSON/Math")
  - en_prose_math (15% =   480, eval_group="English" / "JSON/Math")
  - multilingual  (10% =   320, eval_group="French/Multilingual")

Sampling & Reasoning Mix:
  - 65% reasoning_effort="low" / 35% "none"
  - 50% temperature=0.0 / 50% OpenClaw exact (temperature=1.0, top_p=1.0, min_p=0.005)

Encodes exact Mistral Tekken v15 chat transcripts matching `src/tekken.cpp`:
  <s> [SYSTEM_PROMPT]...[/SYSTEM_PROMPT] [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]
  [MODEL_SETTINGS]...[/MODEL_SETTINGS] [INST]...[/INST]
  [THINK]...[/THINK] content [TOOL_CALLS]name[CALL_ID]id[ARGS]{...} </s>
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from extract_eagle3_data import (  # noqa: E402
    TOK_AVAIL_TOOLS,
    TOK_BOS,
    TOK_EAVAIL_TOOLS,
    TOK_EINST,
    TOK_EOS,
    TOK_INST,
    TOK_TOOL_CALLS,
    TekkenV15Tokenizer,
    read_tokens_bin,
    write_tokens_bin,
)
from gen_onpolicy_v7 import _PROMPT_BUILDERS  # noqa: E402

# Tekken v15 special token IDs (verified in src/tekken.hpp:13-41)
TOK_SYSTEM_PROMPT = 17
TOK_ESYSTEM_PROMPT = 18
TOK_ARGS = 32
TOK_CALL_ID = 33
TOK_THINK = 34
TOK_ETHINK = 35
TOK_MODEL_SETTINGS = 36
TOK_EMODEL_SETTINGS = 37

BANNED_EVAL_SUBSTRINGS = (
    "merge_intervals",
    "Ana is twice as old as Ben",
    "Spark Bench",
    "talking fox",
    "Marta Ruiz",
    "suspension bridges",
    "oceanic currents",
    "DGX Spark 服務升級前的檢查清單",
    "lock-free single-producer single-consumer ring buffer",
    "MXFP4-S2 與 NVFP4 的頻寬差異",
    "多模態圖片 OCR 擴充",
    "支援 TTL 與最大容量 LRU 的執行緒安全 Python",
    "メモリ帯域幅が推論速度のボトルネックになる理由",
)

EVAL_GROUPS_OC: tuple[str, ...] = (
    "zh-TW",
    "ToolCall",
    "Code",
    "JSON/Math",
    "English",
    "French/Multilingual",
)

TOOL_POOL: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_host_status",
            "description": "Query host CPU, unified memory, GPU load, and root disk usage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "host": {"type": "string", "description": "Target hostname or alias"},
                    "include_services": {"type": "boolean", "description": "Include systemd user service state"},
                },
                "required": ["host"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a shell command safely in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string", "description": "Shell command to execute"},
                    "cwd": {"type": "string", "description": "Working directory"},
                    "timeout_sec": {"type": "integer", "description": "Command timeout in seconds"},
                },
                "required": ["cmd"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file slice by line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute or workspace-relative file path"},
                    "start_line": {"type": "integer", "description": "1-based start line"},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for recent technical docs, releases, or issues.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Concise search query"},
                    "max_results": {"type": "integer", "description": "Maximum results to return"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_task",
            "description": "Create a one-shot timer or recurring cron job.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Human-readable task name"},
                    "cron": {"type": "string", "description": "5-field cron expression"},
                    "prompt": {"type": "string", "description": "Action instruction to execute"},
                },
                "required": ["name", "cron", "prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_db",
            "description": "Run a read-only SQL query against the analytics SQLite/Postgres DB.",
            "parameters": {
                "type": "object",
                "properties": {
                    "database": {"type": "string", "description": "Database identifier"},
                    "sql": {"type": "string", "description": "SELECT query"},
                    "limit": {"type": "integer", "description": "Row cap"},
                },
                "required": ["database", "sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_status",
            "description": "Inspect branch, dirty files, and recent commits in a repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_path": {"type": "string", "description": "Repository path"},
                    "show_diff_stat": {"type": "boolean", "description": "Include git diff --stat"},
                },
                "required": ["repo_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "docker_ps",
            "description": "List running containers with image tags, ports, and health.",
            "parameters": {
                "type": "object",
                "properties": {
                    "all": {"type": "boolean", "description": "Include exited containers"},
                    "filter_name": {"type": "string", "description": "Substring filter"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_calendar",
            "description": "List upcoming calendar events within a date window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "ISO date YYYY-MM-DD"},
                    "end_date": {"type": "string", "description": "ISO date YYYY-MM-DD"},
                    "calendar": {"type": "string", "description": "Calendar name"},
                },
                "required": ["start_date", "end_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_alert",
            "description": "Send a structured notification message to an operations channel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string", "description": "Target channel such as ops or digest"},
                    "severity": {"type": "string", "enum": ["info", "warning", "critical"]},
                    "message": {"type": "string", "description": "Alert body text"},
                },
                "required": ["channel", "severity", "message"],
            },
        },
    },
]

ZH_SYSTEM_PROMPTS = [
    "你是 OpenClaw 助理 🦞（台灣 🇹🇼 繁體中文）。狀態標示：✅ 正常、⚠️ 警告、🔥 高負載、🔧 修復。請用 → 標示流程，回答務實精準。",
    "請一律使用自然流暢的台灣繁體中文回答，技術名詞保留英文原名，條理清晰。",
    "你是資深系統與 AI 推論工程師，請以台灣繁體中文進行嚴謹分析並附上具體範例。",
    "你是個人工作助理 🦞，善於整理重點、列出可執行清單（✅ / ⚠️ / 📌）與風險提醒。",
]


def _serialize_tools_json_exact(tools: list[dict[str, Any]]) -> str:
    """Match `chonk::serialize_tools_json` in `src/tekken.cpp:1195-1220` bit-for-bit."""
    if not tools:
        return ""
    parts: list[str] = []
    for t in tools:
        fn = t["function"]
        name_s = json.dumps(fn["name"], ensure_ascii=False)
        inner = f'"name": {name_s}'
        desc = fn.get("description", "")
        if desc:
            inner += f', "description": {json.dumps(desc, ensure_ascii=False)}'
        params = fn.get("parameters") or {}
        inner += f', "parameters": {json.dumps(params, ensure_ascii=False, separators=(", ", ": "))}'
        parts.append(f'{{"type": "function", "function": {{{inner}}}}}')
    return "[" + ", ".join(parts) + "]"


def _is_clean_prompt(text: str) -> bool:
    for bad in BANNED_EVAL_SUBSTRINGS:
        if bad in text:
            return False
    return True


def _try_fetch_hf_prompts(dataset: str, config: str, split: str, field_name: str, limit: int, lang_filter: str | None = None) -> list[str]:
    """Optional best-effort fetch from HuggingFace Datasets Server API (zero pip deps, 10s timeout)."""
    out: list[str] = []
    offset = 0
    page = 100
    t_deadline = time.time() + 18.0
    while len(out) < limit and time.time() < t_deadline and offset < 500:
        qs = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": page})
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "spark-cu-eagle3/1.0"})
            with urllib.request.urlopen(req, timeout=8) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
            rows = data.get("rows") or []
            if not rows:
                break
            for item in rows:
                row = item.get("row") or {}
                if lang_filter and str(row.get("lang", "")) != lang_filter:
                    continue
                if dataset.endswith("oasst2") and row.get("role") != "prompter":
                    continue
                val = str(row.get(field_name, "")).strip()
                if 20 <= len(val) <= 900 and _is_clean_prompt(val):
                    out.append(val)
                    if len(out) >= limit:
                        break
            offset += page
        except Exception:
            break
    return out


# ---------------------------------------------------------------------------
# Combinatorial Taiwan Traditional Chinese & OpenClaw Tool-Calling Generators
# ---------------------------------------------------------------------------

def _prompt_zh_tw(idx: int, rng: random.Random) -> tuple[str, str]:
    sys_p = ZH_SYSTEM_PROMPTS[idx % len(ZH_SYSTEM_PROMPTS)]
    cat = idx % 7

    if cat == 0:  # Systems / Linux / CUDA / AI inference architecture
        topics = [
            "Linux systemd user service 的 RestartSec、WatchdogSec 與 OOMScoreAdjust 設計",
            "CUDA Stream 與 Event 在異步複製與核函數重疊上的常見死鎖與排查",
            "Unified Memory（統一記憶體）下 GPU Page Fault、Prefetch 與早期 OOM 的互動",
            "LLM 推論中 Prefill 與 Decode 階段對 Tensor Core 與記憶體頻寬的需求差異",
            "NVMe SSD 寫入放大（Write Amplification）對高頻 JSONL 日誌與 KV 快取落地影響",
            "TCP Keepalive、SSE 心跳（heartbeat）與反向代理逾時切斷連線的調校方法",
            "Quantization（量化）時 Group Size 16/32/64 與 per-tensor scale 對長尾異常值的影響",
            "RoCE v2 與一般 Ethernet TCP 在雙機梯度 All-Reduce 同步時延遲與穩定度取捨",
            "ARM64 與 x86_64 混用編譯容器與 CUDA wheel 常見相容性問題",
            "OpenAI 相容 SSE 串流中 tool_calls 分片重組與斷線重試的冪等性設計",
            "Prometheus Histogram 與 Summary 指標在高併發 API 延遲監控的選用策略",
            "mmap 讀取數十 GB Safetensors 權重時的 Page Cache 回收與 POSIX_FADV_DONTNEED",
            "BPE Tokenizer 對中英文混雜、Emoji 與全形標點的切詞膨脹效應與優化",
            "多租戶推論排程器中 Prefix Caching 的 LRU 淘汰與公平佇列策略",
            "FP8 E4M3 與 BF16 在注意力分數累積及殘差連接時的數值溢位防範",
        ]
        angles = [
            "請拆解核心原理、3 個常見踩雷點，以及對應的工程驗證指令或數據指標。",
            "請用「問題 → 根因 → 具體解法 → 驗證方式」四段格式整理，並加上簡短檢查清單（✅ / ⚠️）。",
            "請比較兩種實作路線的效能與維運成本，給出在資源受限單機上的優先建議。",
            "請從效能調校與穩定度防護兩個視角說明，列出可以直接套用的設計原則。",
        ]
        scale = rng.choice(["2 路併發", "8 路併發", "長上下文 64K", "128K 長對話", "24 小時常駐", "高頻批次"])
        return sys_p, f"在 {scale} 的部署情境下，請說明「{topics[idx % len(topics)]}」。{angles[rng.randrange(len(angles))]}"

    if cat == 1:  # Software debugging & incident response
        bugs = [
            ("Python asyncio 協程偶發卡死，CPU 使用率為 0%", "urllib 同步請求誤放進 event loop"),
            ("C++17 多執行緒程式在高併發下隨機出現 double free", "指標擁有權與 teardown 順序競態"),
            ("systemd 服務重啟時一直失敗，報錯 Address already in use", "子行程未隨父行程 SIGTERM 結束"),
            ("PostgreSQL 查詢原本 12 ms，資料量破千萬後突然暴增到 4.8 秒", "複合索引欄位順序與統計資訊過期"),
            ("Bash 腳本執行 pkill -f 竟然把自己整支腳本殺掉了", "cmdline 自匹配陷阱"),
            ("Docker 容器跑 GPU 訓練數小時後突發 SIGKILL (exit 137)", "cgroup 記憶體上限與 DataLoader 快取膨脹"),
            ("串流 HTTP API 的 TTFT 突然拉長到 6 秒，但 GPU 利用率偏低", "長提示詞前綴未命中快取且排程頭阻塞"),
            ("safetensors 權重載入時偶發 NaN logits 輸出", "BF16 中間層殘差溢位與 scale 對齊誤差"),
            ("前端渲染 Markdown 表格在收到串流 JSON 時畫面閃爍與格式錯位", "未緩衝完整行即重繪與跳脫字元截斷"),
            ("定時排程 crontab 在跨時區日光節約時間切換時漏跑或重複執行", "未固定時區或缺少鎖檔保護"),
        ]
        sym, hint = bugs[idx % len(bugs)]
        env = rng.choice(["Ubuntu 24.04 ARM64", "Linux 6.x + Python 3.12", "CUDA 13 單機環境", "容器化微服務"])
        return sys_p, f"【故障排查｜{env}】現象：{sym}（初步懷疑：{hint}）。請列出分層診斷步驟、關鍵觀測指令、最小修復方案，以及如何避免下次復發（請搭配 🔧 與 ⚠️ 標記重點）。"

    if cat == 2:  # OpenClaw checklists, planning, and structured ops reports
        tasks = [
            "規劃每週日凌晨資料庫備份與還原演練流程",
            "撰寫新版模型權重灰階上線與一鍵回滾操作手冊",
            "整理雙機 GPU 叢集在夜間執行離線訓練前的資源確認清單",
            "設計個人自動化助理的每日早報摘要格式與告警門檻",
            "規劃開發環境從單體腳本遷移至 systemd + JSON 日誌的步驟",
            "整理開源程式碼庫發布至 GitHub 前的資安去敏審查項目",
            "制定家用 NAS 與雲端異地備份的 3-2-1 驗證計畫",
            "建立 API 延遲異常時的三層應變 SOP（觀察 → 降級 → 修復）",
            "整理專案重構前該補齊的單元測試與整合測試邊界條件",
            "規劃團隊本季 AI 工具導入的風險控管與效益追蹤指標",
        ]
        t = tasks[idx % len(tasks)]
        tone = rng.choice(["精簡條列、直接可執行", "含優先級（P0/P1/P2）與預估耗時", "含成功標準與失敗回滾條件"])
        return sys_p, f"請幫我「{t}」，要求：{tone}。狀態請用 ✅ 正常、⚠️ 注意、🔥 高風險、→ 流程箭頭標示。"

    if cat == 3:  # Code explanation, refactoring, and review in zh-TW
        langs = ["Python", "TypeScript", "Go", "Rust", "C++17", "SQL", "Bash"]
        tasks = [
            "撰寫一個支援指數退避與抖動（jitter）的重試裝飾器，避免重試風暴",
            "實作一個串流讀取大型 JSONL 檔案並依欄位分群統計的記憶體友善工具",
            "設計一個以 Token Bucket 限制每分鐘 API 請求數的輕量級限流器",
            "實作一段安全的檔案原子寫入（寫入暫存檔 → fsync → rename）工具函式",
            "寫一段可解析 ISO 8601 時間區間並合併重疊時段的函式，附邊界測試",
            "建立一個簡易的 CLI 進度列與 ETA 估算器，支援中斷後從 checkpoint 續跑",
            "實作一個將巢狀字典攤平並對敏感欄位（token/key/password）自動遮蔽的紀錄過濾器",
            "寫一個支援多執行緒工作佇列與優雅關閉（graceful shutdown）的任務派發器",
            "設計一個偵測設定檔變更並在驗證格式合法後熱重載的監視函式",
            "實作一個計算滑動視窗 P50 / P95 / P99 延遲的統計類別",
        ]
        lang = langs[rng.randrange(len(langs))]
        tk = tasks[idx % len(tasks)]
        return sys_p, f"請使用 {lang} {tk}。先用台灣繁體中文簡短說明設計重點與時間／空間複雜度，再附上乾淨可執行的程式碼與 3 個測試案例。"

    if cat == 4:  # Math, capacity planning, and logical reasoning in zh-TW
        k = idx % 5
        if k == 0:
            ram = rng.choice([64, 96, 128, 192])
            bw = rng.choice([256, 273, 400, 800, 1200])
            active_gb = rng.uniform(3.2, 24.5)
            eff = rng.choice([0.72, 0.78, 0.82, 0.85])
            return sys_p, f"某台主機具 {ram} GB 記憶體與 {bw} GB/s 峰值頻寬，每次 decode token 需讀取約 {active_gb:.1f} GB 權重，若實際頻寬利用率為 {int(eff*100)}%，請一步步估算單路理論上限 tok/s，並計算若透過 4-bit 壓縮讓讀取量下降 18% 且投機解碼平均每輪接受 2.1 tokens（驗算額外讀取開銷 12%）後的預期速度。"
        if k == 1:
            n_req = rng.randint(150, 1200)
            avg_in = rng.randint(600, 3500)
            avg_out = rng.randint(250, 900)
            days = rng.choice([7, 14, 30])
            return sys_p, f"一個助理服務每天平均處理 {n_req} 筆對話，每筆輸入平均 {avg_in} tokens、輸出平均 {avg_out} tokens。請計算 {days} 天的總 token 用量，並分析若開啟前綴快取命中率 65%（僅影響輸入端）與輸出端壓縮 15%，分別能節省多少計算量與成本。"
        if k == 2:
            seq_k = rng.choice([32, 64, 128, 256])
            layers = rng.choice([8, 16, 32, 40])
            kv_dim = rng.choice([256, 512, 1024])
            return sys_p, f"假設一個混合架構模型只有 {layers} 層需要全序列 KV 快取，每 token 的 K+V 總維度為 {kv_dim}，若分別使用 BF16（2 bytes）與 FP8（1 byte）存放單一 {seq_k}K 上下文，請算出各佔用多少 GiB，以及在預留 32 GiB 系統緩衝下最多可並存幾條請求。"
        if k == 3:
            disk = rng.choice([512, 916, 1000, 2000])
            used = rng.randint(280, min(disk - 150, 650))
            data_gb = rng.uniform(12.5, 48.0)
            epochs = rng.choice([2, 3, 4])
            return sys_p, f"伺服器硬碟總容量 {disk} GB，已使用 {used} GB。若需下載一份 59 GB 模型權重、產生 {data_gb:.1f} GB 中間特徵檔（含 1.5× 合併暫存空間），最後保留 200 MB 成品並刪掉暫存檔，請算出峰值空間需求、執行期間剩餘空間是否低於 15% 安全水位，以及訓練 {epochs} 個 epoch 時建議的 checkpoint 保存策略。"
        return sys_p, f"有三支背景服務 A、B、C 分別每 {rng.randint(3,7)}、{rng.randint(8,14)}、{rng.randint(15,24)} 分鐘執行一次健康檢查。請以邏輯推導若三者需避開凌晨 02:00–02:10 的重啟窗口，並避免同時啟動導致瞬間 I/O 尖峰，該如何設計錯峰排程與鎖機制？"

    if cat == 5:  # Summarization / rewriting / executive communication in zh-TW
        domains = [
            "智慧家電韌體 OTA 升級紀錄與使用者回報異常",
            "開源資料庫 16 → 17 升級後之查詢效能與相容性實測摘要",
            "咖啡烘焙店導入自動化排程與庫存警示系統的階段成果",
            "台北至高雄高鐵沿線物聯網感測器電池續航測試觀察",
            "本地語言模型於隱私敏感法務文件審閱中的準確率評估",
            "雲端伺服器帳單暴增原因分析與未來三個月縮減計畫",
            "雙人遠端開發團隊的程式碼審查標準與發布節奏調整",
            "家用太陽能儲能系統在陰雨連綿兩週後的放電策略檢討",
        ]
        fmt = rng.choice(["主管一頁式摘要（結論先行＋3 個關鍵數字＋行動建議）", "客戶友善說明信（語氣誠懇、避免艱澀術語）", "工程團隊週報（已完成／進行中／阻塞與風險）"])
        return sys_p, f"請以虛構但貼近實務的情境，針對「{domains[idx % len(domains)]}」撰寫一份{fmt}，全文使用道地台灣繁體中文（如：記憶體、資訊、網路、伺服器、資料夾、程式碼）。"

    # cat == 6: Creative, travel, everyday life, product & Taiwan cultural context
    everyday = [
        "規劃週末兩天一夜台南美食與散步慢旅，避開正午烈日並含雨天備案",
        "推薦台北適合遠端寫程式且插座充足、不吵雜的咖啡廳挑選標準與點餐建議",
        "比較機械式鍵盤紅軸、茶軸與靜音軸在長時間寫程式與深夜居家的手感差異",
        "寫一篇約 400 字的短篇隨筆，描寫颱風夜聽見窗外雨聲同時看著終端機訓練進度的平靜感",
        "為新手整理家庭手沖咖啡的入門器材清單（預算新台幣 3,000 元內）與沖煮水溫比例",
        "解釋給完全沒學過程式的長輩聽：為什麼「把模型壓縮變小」有時不會讓回答變笨太多",
        "比較租用雲端 GPU 與自購高記憶體迷你主機在家常駐 AI 助理的兩年總成本與體驗差異",
        "整理裝修書房時的網路佈線（Cat6A/光纖）、散熱對流與 UPS 不斷電系統規劃要點",
    ]
    extra = rng.choice(["語氣親切實用。", "請分段落並加小標題方便閱讀。", "最後附上一張 3 行簡短比較表或重點整理。"])
    return sys_p, f"{everyday[idx % len(everyday)]}。{extra}"


def _prompt_tool_calling(idx: int, rng: random.Random) -> tuple[str, str, list[dict[str, Any]]]:
    is_zh = (idx % 2 == 0)
    k_tools = rng.randint(2, 5)
    tools = rng.sample(TOOL_POOL, k=k_tools)
    tool_names = [t["function"]["name"] for t in tools]
    chosen_name = rng.choice(tool_names)
    # 25% of prompts intentionally ask NOT to call a tool so model learns mixed behavior
    no_call = (idx % 4 == 3)

    if is_zh:
        sys_p = "你是 OpenClaw 助理 🦞（台灣 🇹🇼 繁體中文）。若需即時資料或操作主機，請呼叫合適的工具；若僅需說明或使用者要求先不呼叫工具，請直接以繁體中文簡潔回覆。"
        if no_call:
            return sys_p, f"先不要呼叫任何工具，請簡短說明什麼情境下適合使用 `{chosen_name}`，以及呼叫前應先確認哪些參數或安全風險。", tools
        templates = {
            "get_host_status": lambda: f"請幫我查一下主機 `{rng.choice(['dgx-node-1', 'dgx-node-2', 'nas-home', 'prod-web-01'])}` 目前的記憶體、GPU 與系統服務狀態。",
            "run_command": lambda: f"請在 `{rng.choice(['/workspace/app', '/home/user/project', '/var/log/nginx'])}` 執行指令確認 `{rng.choice(['df -h /', 'git log -n 5 --oneline', 'ls -la dist/', 'nvidia-smi'])}`。",
            "read_file": lambda: f"請幫我讀取 `{rng.choice(['config/settings.yaml', 'src/server.py', 'docs/deploy.md', 'Makefile'])}` 的第 {rng.randint(1,40)} 到 {rng.randint(60,140)} 行。",
            "search_web": lambda: f"幫我搜尋最新「{rng.choice(['CUDA 13.1 release notes', 'PyTorch 2.11 GB10 sm_121', 'llama.cpp speculative decoding benchmarks', 'OpenAI streaming tool_calls spec'])}」的官方資訊。",
            "schedule_task": lambda: f"請幫我建立一個排程任務「{rng.choice(['每日磁碟清理檢查', '早晨系統健康摘要', '每週套件漏洞掃描', '夜間備份核對'])}」，時間為每天 {rng.randint(6,22):02d}:00（cron），提醒執行狀態檢查。",
            "query_db": lambda: f"請查詢 `{rng.choice(['ops_metrics', 'orders_db', 'agent_logs'])}` 資料庫中最近 {rng.choice([24, 48, 72])} 小時的錯誤紀錄，最多回傳 {rng.choice([10, 20, 50])} 筆。",
            "git_status": lambda: f"請確認倉庫 `{rng.choice(['/workspace/spark-cu', '/workspace/openclaw', '/workspace/web-ui'])}` 目前分支、未提交修改與 diff 統計。",
            "docker_ps": lambda: f"請列出包含 `{rng.choice(['vllm', 'postgres', 'redis', 'caddy'])}` 的所有容器狀態（含已停止的）。",
            "check_calendar": lambda: f"幫我查詢 `{rng.choice(['work', 'personal', 'team'])}` 行事曆從 `2026-12-22` 到 `2026-12-{rng.randint(24,31)}` 的所有行程。",
            "send_alert": lambda: f"請發送一則 `{rng.choice(['warning', 'info', 'critical'])}` 等級告警到 `{rng.choice(['ops', 'digest', 'deploy'])}` 頻道，內容是：磁碟剩餘空間低於 {rng.choice([12, 15, 18])}%，請儘快檢視。",
        }
        return sys_p, templates[chosen_name](), tools
    else:
        sys_p = "You are a concise DevOps and coding assistant. Call the appropriate tool when action or live data is needed; otherwise answer directly."
        if no_call:
            return sys_p, f"Do not call any tool yet. Briefly explain when `{chosen_name}` should be used and what edge cases to validate first.", tools
        templates_en = {
            "get_host_status": lambda: f"Check CPU, memory, and systemd service health on `{rng.choice(['spark-node-1', 'worker-2', 'db-replica-01'])}`.",
            "run_command": lambda: f"Run `{rng.choice(['pytest -q tests/', 'free -h', 'ss -tlnp', 'du -sh *'])}` inside `{rng.choice(['/srv/app', '/repo', '/tmp/build'])}`.",
            "read_file": lambda: f"Read lines {rng.randint(1,50)} through {rng.randint(80,180)} of `{rng.choice(['src/main.cpp', 'scripts/launch.sh', 'pyproject.toml', 'README.md'])}`.",
            "search_web": lambda: f"Search the web for `{rng.choice(['Blackwell sm_121a NVFP4 matmul performance', 'NCCL RoCEv2 GID table changes', 'Tekken tokenizer special tokens', 'Python 3.12 asyncio TaskGroup cancellation'])}`.",
            "schedule_task": lambda: f"Schedule a recurring cron job named `{rng.choice(['nightly_backup_check', 'morning_health_digest', 'weekly_cert_audit'])}` at `{rng.randint(0,59)} {rng.randint(1,9)} * * *`.",
            "query_db": lambda: f"Query database `{rng.choice(['telemetry', 'billing', 'events'])}` for the top {rng.choice([5, 15, 25])} slowest endpoints from yesterday.",
            "git_status": lambda: f"Inspect git status and diff summary for `{rng.choice(['/src/engine', '/src/gateway', '/src/dashboard'])}`.",
            "docker_ps": lambda: f"List all Docker containers matching `{rng.choice(['api', 'worker', 'prom', 'grafana'])}` including exited ones.",
            "check_calendar": lambda: f"Check events on calendar `{rng.choice(['engineering', 'oncall', 'personal'])}` between `2026-12-22` and `2026-12-{rng.randint(25,31)}`.",
            "send_alert": lambda: f"Send a `{rng.choice(['info', 'warning', 'critical'])}` alert to `{rng.choice(['ops-alerts', 'releases', 'general'])}` saying deployment verification completed with latency spike on shard {rng.randint(1,8)}.",
        }
        return sys_p, templates_en[chosen_name](), tools


@dataclass
class OCTask:
    task_id: int
    domain: str
    eval_group: str
    fine_group: str
    language: str
    split: str
    reasoning_effort: str
    temperature: float
    top_p: float
    min_p: float
    system_prompt: str
    prompt: str
    tools: list[dict[str, Any]] = field(default_factory=list)


def allocate_counts_oc(num_seqs: int) -> dict[str, int]:
    specs = [
        ("zh_tw", 0.35),
        ("tool_calling", 0.20),
        ("coding", 0.08),
        ("sql", 0.04),
        ("json", 0.04),
        ("html", 0.02),
        ("format", 0.02),
        ("prose", 0.04),
        ("math", 0.04),
        ("reasoning", 0.03),
        ("summary", 0.02),
        ("narrative", 0.02),
        ("japanese", 0.03),
        ("french", 0.03),
        ("portuguese", 0.015),
        ("spanish", 0.015),
        ("german", 0.01),
    ]
    raw = [(k, w * num_seqs) for k, w in specs]
    floors = {k: int(math.floor(v)) for k, v in raw}
    rem = num_seqs - sum(floors.values())
    for k, _ in sorted(raw, key=lambda kv: kv[1] - math.floor(kv[1]), reverse=True)[:rem]:
        floors[k] += 1
    return floors


def _domain_groups(domain: str) -> tuple[str, str, str]:
    if domain == "zh_tw":
        return "zh-TW", "zh_tw", "zh-TW"
    if domain == "tool_calling":
        return "ToolCall", "tool_calling", "mixed"
    if domain in ("coding", "sql", "html"):
        return "Code", "code", "en"
    if domain in ("math", "json", "format"):
        return "JSON/Math", ("math" if domain == "math" else "json"), "en"
    if domain in ("prose", "reasoning", "summary", "narrative"):
        return "English", "prose", "en"
    if domain == "french":
        return "French/Multilingual", "french", "fr"
    return "French/Multilingual", "multilingual", domain[:2]


def build_oc_tasks(num_seqs: int = 3200, val_ratio: float = 0.05, seed: int = 20261222, fetch_hf: bool = True) -> list[OCTask]:
    rng = random.Random(seed)
    counts = allocate_counts_oc(num_seqs)

    hf_pools: dict[str, list[str]] = {}
    if fetch_hf:
        print("[HF-API] Optional lightweight prompt fetch (10s timeout)...", flush=True)
        hf_pools["zh_tw"] = _try_fetch_hf_prompts("OpenAssistant/oasst2", "default", "train", "text", 200, lang_filter="zh")
        hf_pools["coding"] = _try_fetch_hf_prompts("ise-uiuc/Magicoder-Evol-Instruct-110K", "default", "train", "instruction", 120)
        hf_pools["math"] = _try_fetch_hf_prompts("meta-math/MetaMathQA", "default", "train", "query", 80)
        print(f"[HF-API] Fetched optional real prompts: { {k: len(v) for k, v in hf_pools.items()} }", flush=True)

    # 20-slot stratified schedule: 65% low / 35% none, 50% t=0.0 / 50% OpenClaw (t=1.0, top_p=1.0, min_p=0.005)
    strat: list[tuple[str, float, float, float]] = []
    for i in range(20):
        effort = "low" if i < 13 else "none"
        if i % 2 == 0:
            strat.append((effort, 0.0, 1.0, 0.0))
        else:
            strat.append((effort, 1.0, 1.0, 0.005))

    tasks: list[OCTask] = []
    tid = 0
    for domain, n_dom in counts.items():
        if n_dom <= 0:
            continue
        eg, fg, lang = _domain_groups(domain)
        n_val = max(1 if n_dom >= 8 else 0, int(round(n_dom * val_ratio)))
        if n_dom >= 30:
            n_val = max(2, n_val)
        n_val = min(n_val, max(0, n_dom - 1))
        n_train = n_dom - n_val

        items: list[tuple[str, str, list[dict[str, Any]]]] = []
        seen: set[str] = set()

        # Seed with optional HF real prompts first
        for p in hf_pools.get(domain, []):
            if len(items) >= n_dom:
                break
            sp = ZH_SYSTEM_PROMPTS[0] if domain == "zh_tw" else ""
            if p not in seen:
                seen.add(p)
                items.append((sp, p, []))

        attempt = 0
        while len(items) < n_dom:
            if domain == "zh_tw":
                sp, p = _prompt_zh_tw(attempt, rng)
                tools: list[dict[str, Any]] = []
            elif domain == "tool_calling":
                sp, p, tools = _prompt_tool_calling(attempt, rng)
            else:
                sp = ""
                p = _PROMPT_BUILDERS[domain](attempt, rng)
                tools = []
            attempt += 1
            if not _is_clean_prompt(p):
                continue
            key = p[:220]
            if key in seen and attempt < n_dom * 8:
                continue
            if key in seen:
                p = f"[#{len(items) + 1}] {p}"
                key = p[:220]
            seen.add(key)
            items.append((sp, p, tools))

        rng.shuffle(items)
        for i, (sp, p, tools) in enumerate(items):
            split = "val" if i >= n_train else "train"
            effort, temp, top_p, min_p = strat[i % len(strat)]
            if domain == "tool_calling":
                lang = "zh-TW" if any("\u4e00" <= ch <= "\u9fff" for ch in p) else "en"
            tasks.append(
                OCTask(
                    task_id=tid,
                    domain=domain,
                    eval_group=eg,
                    fine_group=fg,
                    language=lang,
                    split=split,
                    reasoning_effort=effort,
                    temperature=temp,
                    top_p=top_p,
                    min_p=min_p,
                    system_prompt=sp,
                    prompt=p,
                    tools=tools,
                )
            )
            tid += 1

    print(
        f"[Tasks] Built {len(tasks)} tasks (train={sum(t.split=='train' for t in tasks)}, "
        f"val={sum(t.split=='val' for t in tasks)}) | counts={counts}",
        flush=True,
    )
    return tasks


def encode_v15_oc_rollout(
    tok: TekkenV15Tokenizer,
    system_prompt: str,
    tools: list[dict[str, Any]],
    user_prompt: str,
    assistant_content: str,
    reasoning_content: str,
    tool_calls: list[dict[str, Any]],
    reasoning_effort: str,
) -> tuple[list[int], int]:
    """Bit-exact Mistral Tekken v15 encoding matching `src/tekken.cpp:2174-2332`."""
    sp = tok.special_str_to_id
    bos = sp.get("<s>", TOK_BOS)
    eos = sp.get("</s>", TOK_EOS)
    sys_s = sp.get("[SYSTEM_PROMPT]", TOK_SYSTEM_PROMPT)
    sys_e = sp.get("[/SYSTEM_PROMPT]", TOK_ESYSTEM_PROMPT)
    at_s = sp.get("[AVAILABLE_TOOLS]", TOK_AVAIL_TOOLS)
    at_e = sp.get("[/AVAILABLE_TOOLS]", TOK_EAVAIL_TOOLS)
    ms_s = sp.get("[MODEL_SETTINGS]", TOK_MODEL_SETTINGS)
    ms_e = sp.get("[/MODEL_SETTINGS]", TOK_EMODEL_SETTINGS)
    inst = sp.get("[INST]", TOK_INST)
    inst_e = sp.get("[/INST]", TOK_EINST)
    think = sp.get("[THINK]", TOK_THINK)
    think_e = sp.get("[/THINK]", TOK_ETHINK)
    tc_tok = sp.get("[TOOL_CALLS]", TOK_TOOL_CALLS)
    cid_tok = sp.get("[CALL_ID]", TOK_CALL_ID)
    args_tok = sp.get("[ARGS]", TOK_ARGS)

    ids: list[int] = [bos]
    if system_prompt:
        ids.append(sys_s)
        ids.extend(tok.encode(system_prompt))
        ids.append(sys_e)
    if tools:
        ids.append(at_s)
        ids.extend(tok.encode(_serialize_tools_json_exact(tools)))
        ids.append(at_e)
    norm_effort = reasoning_effort.strip().lower()
    if norm_effort in ("low", "high", "max"):
        ids.append(ms_s)
        ids.extend(tok.encode(f'{{"reasoning_effort": "{norm_effort}"}}'))
        ids.append(ms_e)

    ids.append(inst)
    ids.extend(tok.encode(user_prompt))
    ids.append(inst_e)
    prompt_len = len(ids)

    if reasoning_content:
        ids.append(think)
        ids.extend(tok.encode(reasoning_content))
        ids.append(think_e)
    if assistant_content:
        ids.extend(tok.encode(assistant_content))
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = str(fn.get("name", ""))
        args_str = str(fn.get("arguments", "{}")) or "{}"
        tc_id = str(tc.get("id", ""))
        ids.append(tc_tok)
        ids.extend(tok.encode(name))
        if tc_id:
            ids.append(cid_tok)
            ids.extend(tok.encode(tc_id))
        ids.append(args_tok)
        ids.extend(tok.encode(args_str))
    ids.append(eos)
    return ids, prompt_len


def _parse_endpoints(spec: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "|" in part:
            url, conc = part.rsplit("|", 1)
            out.append((url.strip(), max(1, int(conc))))
        else:
            out.append((part, 6))
    if not out:
        raise ValueError("No valid endpoints provided")
    return out


def _call_one(base_url: str, model: str, task: OCTask, max_tokens: int, timeout: float) -> dict[str, Any]:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    msgs: list[dict[str, Any]] = []
    if task.system_prompt:
        msgs.append({"role": "system", "content": task.system_prompt})
    msgs.append({"role": "user", "content": task.prompt})
    payload: dict[str, Any] = {
        "model": model,
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": task.temperature,
        "top_p": task.top_p,
        "reasoning_effort": task.reasoning_effort,
        "stream": False,
    }
    if task.min_p > 0.0:
        payload["min_p"] = task.min_p
    if task.tools:
        payload["tools"] = task.tools
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json", "Accept": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    elapsed = time.perf_counter() - t0
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices from {base_url}")
    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    tool_calls = msg.get("tool_calls") or []
    if not content and not reasoning and not tool_calls:
        raise RuntimeError(f"Empty message payload from {base_url}")
    usage = data.get("usage") or {}
    return {
        **asdict(task),
        "content": content,
        "reasoning_content": reasoning,
        "tool_calls": tool_calls,
        "finish_reason": choices[0].get("finish_reason") or "unknown",
        "prompt_tokens_srv": int(usage.get("prompt_tokens", 0)),
        "completion_tokens_srv": int(usage.get("completion_tokens", 0)),
        "endpoint": base_url,
        "latency_s": round(elapsed, 3),
    }


def run_dual_rollouts(
    tasks: list[OCTask],
    endpoints: list[tuple[str, int]],
    model: str,
    cache_jsonl: Path,
    max_tokens: int,
    timeout: float,
    retries: int,
    resume: bool,
    log_every: int,
) -> dict[int, dict[str, Any]]:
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
                    if rec.get("content") or rec.get("reasoning_content") or rec.get("tool_calls"):
                        completed[tid] = rec
                except Exception:
                    continue
        if completed:
            print(f"[Resume] Loaded {len(completed):,}/{len(tasks):,} rollouts from {cache_jsonl}", flush=True)
    elif cache_jsonl.is_file() and not resume:
        cache_jsonl.unlink()

    pending = [t for t in tasks if t.task_id not in completed]
    pending.sort(key=lambda t: (t.task_id % 64, t.domain, t.task_id))
    if not pending:
        print(f"[Dual] All {len(tasks):,} rollouts already cached!", flush=True)
        return completed

    q: queue.Queue[tuple[OCTask, int]] = queue.Queue()
    for t in pending:
        q.put((t, 0))

    lock = threading.Lock()
    stop_flag = threading.Event()
    t_start = time.perf_counter()
    stats = {"done": 0, "fail": 0, "ctok": 0, "tc": 0, "think": 0, "by_ep": {u: 0 for u, _ in endpoints}}
    fout = open(cache_jsonl, "a", encoding="utf-8")

    def worker(ep_url: str) -> None:
        while not stop_flag.is_set():
            try:
                task, tries = q.get(timeout=1.0)
            except queue.Empty:
                if stats["done"] + stats["fail"] >= len(pending):
                    return
                continue
            try:
                rec = _call_one(ep_url, model, task, max_tokens, timeout)
                with lock:
                    completed[task.task_id] = rec
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    stats["done"] += 1
                    stats["by_ep"][ep_url] += 1
                    ct = int(rec.get("completion_tokens_srv", 0))
                    if ct <= 0:
                        ct = max(1, (len(rec["content"]) + len(rec["reasoning_content"])) // 3)
                    stats["ctok"] += ct
                    if rec.get("tool_calls"):
                        stats["tc"] += 1
                    if rec.get("reasoning_content"):
                        stats["think"] += 1
                    if stats["done"] % log_every == 0 or (stats["done"] + stats["fail"]) == len(pending):
                        dt = max(1e-6, time.perf_counter() - t_start)
                        tps = stats["ctok"] / dt
                        rem = len(pending) - stats["done"] - stats["fail"]
                        eta_m = rem * (dt / max(1, stats["done"])) / 60.0
                        ep_s = " ".join(f"{u.split('//')[-1].split('/')[0]}={c}" for u, c in stats["by_ep"].items())
                        print(
                            f"  [{len(completed):4d}/{len(tasks)}] agg={tps:6.1f} tok/s | "
                            f"think={100*stats['think']/max(1,stats['done']):4.1f}% tc={stats['tc']} | "
                            f"{ep_s} | elapsed={dt/60:4.1f}m ETA={eta_m:4.1f}m",
                            flush=True,
                        )
            except Exception as e:
                if tries < retries:
                    time.sleep(min(10.0, 1.5 ** tries))
                    q.put((task, tries + 1))
                else:
                    with lock:
                        stats["fail"] += 1
                        print(f"  [WARN] task={task.task_id} ({task.domain}) failed on {ep_url}: {e}", file=sys.stderr, flush=True)
            finally:
                q.task_done()

    threads: list[threading.Thread] = []
    print(f"[Dual] Starting {len(pending)} rollouts across endpoints={endpoints}", flush=True)
    for ep_url, conc in endpoints:
        for _ in range(conc):
            th = threading.Thread(target=worker, args=(ep_url,), daemon=True)
            th.start()
            threads.append(th)

    try:
        while stats["done"] + stats["fail"] < len(pending):
            time.sleep(2.0)
    finally:
        stop_flag.set()
        for th in threads:
            th.join(timeout=5.0)
        fout.close()

    if stats["fail"] > 0:
        print(f"[WARN] {stats['fail']} tasks failed; completed={len(completed)}/{len(tasks)}", file=sys.stderr, flush=True)
    return completed


def build_oc_dataset(
    records: list[dict[str, Any]],
    tok: TekkenV15Tokenizer,
    num_seqs: int,
    seq_len: int,
    out_dir: Path,
    seed: int = 20261222,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        content = str(rec.get("content", ""))
        reasoning = str(rec.get("reasoning_content", ""))
        tcs = rec.get("tool_calls") or []
        if not content and not reasoning and not tcs:
            continue
        ids, prompt_len = encode_v15_oc_rollout(
            tok=tok,
            system_prompt=str(rec.get("system_prompt", "")),
            tools=rec.get("tools") or [],
            user_prompt=str(rec.get("prompt", "")),
            assistant_content=content,
            reasoning_content=reasoning,
            tool_calls=tcs,
            reasoning_effort=str(rec.get("reasoning_effort", "none")),
        )
        if len(ids) < 20:
            continue
        domain = str(rec["domain"])
        split = str(rec.get("split", "train"))
        buckets.setdefault((split, domain), []).append(
            {
                "task_id": int(rec.get("task_id", -1)),
                "domain": domain,
                "eval_group": str(rec.get("eval_group", "zh-TW")),
                "fine_group": str(rec.get("fine_group", domain)),
                "language": str(rec.get("language", "zh-TW")),
                "split": split,
                "reasoning_effort": str(rec.get("reasoning_effort", "none")),
                "temperature": float(rec.get("temperature", 0.0)),
                "has_think": bool(reasoning),
                "has_tool_call": bool(tcs),
                "prompt_len": int(prompt_len),
                "raw_tokens": int(len(ids)),
                "ids": ids,
            }
        )

    def pack_bucket(items: list[dict[str, Any]], target_n: int) -> list[tuple[list[int], dict[str, Any]]]:
        if not items or target_n <= 0:
            return []
        out_seqs: list[tuple[list[int], dict[str, Any]]] = []
        cursor = 0
        for _ in range(target_n):
            primary = items[cursor % len(items)]
            cursor += 1
            buf = list(primary["ids"])
            packed = [primary["task_id"]]
            has_think = primary["has_think"]
            has_tc = primary["has_tool_call"]
            while len(buf) < seq_len:
                nxt = items[cursor % len(items)]
                cursor += 1
                buf.extend(nxt["ids"])
                packed.append(nxt["task_id"])
                has_think = has_think or nxt["has_think"]
                has_tc = has_tc or nxt["has_tool_call"]
            out_seqs.append(
                (
                    buf[:seq_len],
                    {
                        "split": primary["split"],
                        "domain": primary["domain"],
                        "eval_group": primary["eval_group"],
                        "fine_group": primary["fine_group"],
                        "language": primary["language"],
                        "reasoning_effort": primary["reasoning_effort"],
                        "temperature": primary["temperature"],
                        "has_think": bool(has_think),
                        "has_tool_call": bool(has_tc),
                        "prompt_len": int(min(primary["prompt_len"], seq_len)),
                        "raw_tokens": int(primary["raw_tokens"]),
                        "source_task_ids": packed,
                    },
                )
            )
        return out_seqs

    train_pairs: list[tuple[list[int], dict[str, Any]]] = []
    val_pairs: list[tuple[list[int], dict[str, Any]]] = []
    present = sorted({d for (_, d) in buckets})
    total_avail = sum(len(v) for v in buckets.values())
    scale = float(num_seqs) / float(max(1, total_avail))
    for d in present:
        ti = buckets.get(("train", d), [])
        vi = buckets.get(("val", d), [])
        if abs(total_avail - num_seqs) <= max(16, int(0.05 * num_seqs)):
            nt, nv = len(ti), len(vi)
        else:
            nd = max(1, int(round((len(ti) + len(vi)) * scale)))
            nv = min(len(vi), max(1, int(round(nd * len(vi) / max(1, len(ti) + len(vi)))))) if vi else 0
            nv = min(nv, max(0, nd - 1)) if ti else nd
            nt = max(0, nd - nv)
        train_pairs.extend(pack_bucket(ti, nt))
        val_pairs.extend(pack_bucket(vi, nv))

    rng = random.Random(seed)
    rng.shuffle(train_pairs)
    all_pairs = train_pairs + val_pairs
    arr = np.asarray([p[0] for p in all_pairs], dtype=np.int32)
    write_tokens_bin(out_dir / "tokens_v7.bin", arr, vocab_size=tok.vocab_size)

    manifest_rows = []
    with open(out_dir / "tokens_v7.manifest.jsonl", "w", encoding="utf-8") as mf:
        for idx, (_, m) in enumerate(all_pairs):
            row = {"seq_idx": idx, **m}
            manifest_rows.append(row)
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")

    eval_groups = [r["eval_group"] for r in manifest_rows]
    meta = {
        "format": "CHTK0001",
        "version": "v7-zhtw-openclaw-dual",
        "num_seqs": len(all_pairs),
        "seq_len": seq_len,
        "total_tokens": int(arr.size),
        "vocab_size": int(tok.vocab_size),
        "num_train_seqs": len(train_pairs),
        "num_val_seqs": len(val_pairs),
        "train_indices": list(range(len(train_pairs))),
        "val_indices": list(range(len(train_pairs), len(all_pairs))),
        "eval_groups": eval_groups,
        "eval_group_counts": {g: eval_groups.count(g) for g in EVAL_GROUPS_OC},
        "think_pct": round(100.0 * sum(1 for r in manifest_rows if r["has_think"]) / max(1, len(manifest_rows)), 2),
        "tool_call_seqs": sum(1 for r in manifest_rows if r["has_tool_call"]),
        "temp0_pct": round(100.0 * sum(1 for r in manifest_rows if r["temperature"] == 0.0) / max(1, len(manifest_rows)), 2),
    }
    (out_dir / "tokens_v7.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] Dataset written to {out_dir}: {json.dumps(meta['eval_group_counts'])} | think={meta['think_pct']}% tc_seqs={meta['tool_call_seqs']}", flush=True)
    return meta


def cmd_self_test(tekken_json: Path) -> None:
    import tempfile

    tok = TekkenV15Tokenizer(tekken_json)
    tasks = build_oc_tasks(num_seqs=200, val_ratio=0.05, seed=42, fetch_hf=False)
    assert len(tasks) == 200
    for t in tasks:
        assert _is_clean_prompt(t.prompt), f"Contaminated prompt: {t.prompt}"
    ids, plen = encode_v15_oc_rollout(
        tok=tok,
        system_prompt=ZH_SYSTEM_PROMPTS[0],
        tools=TOOL_POOL[:2],
        user_prompt="請查 dgx-node-1 狀態 🦞✅",
        assistant_content="",
        reasoning_content="使用者要求查詢主機狀態，呼叫 get_host_status。",
        tool_calls=[{"id": "abc123XYZ", "type": "function", "function": {"name": "get_host_status", "arguments": '{"host": "dgx-node-1"}'}}],
        reasoning_effort="low",
    )
    assert ids[0] == 1 and ids[-1] == 2
    for must in (17, 18, 5, 6, 36, 37, 3, 4, 34, 35, 9, 33, 32):
        assert must in ids, f"Missing special token {must} in {ids[:40]}...{ids[-40:]}"
    assert ids[plen - 1] == 4 and ids[plen] == 34

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        recs = [
            {
                **asdict(t),
                "reasoning_content": "分析問題步驟 ✅" * 4 if t.reasoning_effort == "low" else "",
                "content": ("台灣繁體中文測試回答內容 → 正常。" if t.domain in ("zh_tw", "tool_calling") else "Technical response text. ") * 25,
                "tool_calls": [{"id": "Ab12Cd34E", "type": "function", "function": {"name": "get_host_status", "arguments": '{"host": "demo"}'}}] if t.domain == "tool_calling" and t.task_id % 2 == 0 else [],
            }
            for t in tasks[:40]
        ]
        build_oc_dataset(recs, tok, num_seqs=40, seq_len=128, out_dir=out, seed=7)
        arr, hdr = read_tokens_bin(out / "tokens_v7.bin")
        assert arr.shape == (40, 128) and hdr["num_seqs"] == 40
    print("ALL gen_onpolicy_zhtw_oc.py SELF-TESTS PASSED!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tekken-json", type=Path, required=True)
    ap.add_argument("--endpoints", type=str, default="http://127.0.0.1:8888/v1|6")
    ap.add_argument("--model", type=str, default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--out-dir", type=Path, default=Path("eagle3_zhtw_oc_data"))
    ap.add_argument("--num-seqs", type=int, default=3200)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=560)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-hf-fetch", action="store_true")
    ap.add_argument("--offline-from-jsonl", type=Path, default=None)
    ap.add_argument("--log-every", type=int, default=24)
    args = ap.parse_args()

    if args.self_test:
        cmd_self_test(args.tekken_json)
        return

    tok = TekkenV15Tokenizer(args.tekken_json)
    print(f"Loaded Tekken v15 ({tok.vocab_size:,} vocab, backend={tok.backend})", flush=True)

    if args.offline_from_jsonl is not None:
        records = [json.loads(l) for l in args.offline_from_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        tasks = build_oc_tasks(args.num_seqs, args.val_ratio, args.seed, fetch_hf=not args.no_hf_fetch)
        eps = _parse_endpoints(args.endpoints)
        completed = run_dual_rollouts(
            tasks=tasks,
            endpoints=eps,
            model=args.model,
            cache_jsonl=args.out_dir / "rollouts_v7.jsonl",
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            retries=args.retries,
            resume=args.resume,
            log_every=args.log_every,
        )
        records = [completed[t.task_id] for t in tasks if t.task_id in completed]

    build_oc_dataset(records, tok, args.num_seqs, args.seq_len, args.out_dir, args.seed)


if __name__ == "__main__":
    main()
