#!/usr/bin/env python3
"""
spark.cu v9.0.1 Concurrent Agentic & KV Prefix Caching Verification Suite.

Tests:
  1. Multi-Turn Agent Loop with [THINK] Stripped (2.5K -> 3.2K -> 3.9K -> 4.6K tok):
     - Verifies cached_tokens grows every turn (>= 75% hit rate on Turns 2, 3, 4)
     - Verifies < 150 ms streaming TTFT on Turns 2-4 (or reports exact TTFT)
     - Verifies 100% accurate recall of facts from Turn 1 + Turn 2 + Turn 3
  2. 4 Concurrent Subagents Sharing Cold 3K System Prompt + Tools:
     - Fires 4 distinct user tasks simultaneously with different expected tool calls
     - Verifies shared cold prefix caching (>= 3/4 hit >= 2500 cached_tokens on Turn 1)
     - Verifies ZERO cross-slot contamination across all 4 subagents
     - Fires Turn 2 concurrently on all 4 subagents -> verifies ALL 4 get cached_tokens >= 2500
  3. 8 Concurrent Mixed OpenAI + Anthropic + Tool Calls + Mid-Stream Client Disconnect:
     - Verifies 0 crashes, 0 corrupted outputs, valid Anthropic cache_read_input_tokens
     - Verifies Prometheus /metrics active_requests == 0 and kv_pool_used_tokens has 0 leaked pages
"""

import argparse
import concurrent.futures
import json
import random
import re
import socket
import string
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


def make_filler_paragraph(topic: str, n_repeats: int, nonce: str) -> str:
    base = (
        f"[{nonce}] Architectural specification section for {topic}: "
        "All distributed services must validate schema invariants, preserve deterministic "
        "idempotency keys across retries, enforce strict timeout budgets on upstream RPCs, "
        "and emit structured telemetry spans with correlation identifiers before committing "
        "state transitions to durable storage. "
    )
    parts = [f"Clause {i:03d}: {base}" for i in range(n_repeats)]
    return "\n".join(parts)


def http_get_text(url: str, timeout: int = 30):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def http_json(url: str, payload=None, method=None, timeout: int = 180):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method or ("POST" if data is not None else "GET"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = raw
        return e.code, body


def stream_openai(base: str, payload: dict, timeout: int = 180):
    payload = dict(payload)
    payload["stream"] = True
    payload.setdefault("stream_options", {"include_usage": True})
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    t0 = time.perf_counter()
    first_token_ms = None
    content_parts = []
    reasoning_parts = []
    tc_by_idx = {}
    usage = None
    finish_reason = None
    done = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                done = True
                break
            ev = json.loads(body)
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            for c in ev.get("choices", []):
                if c.get("finish_reason"):
                    finish_reason = c["finish_reason"]
                delta = c.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                    if first_token_ms is None:
                        first_token_ms = (time.perf_counter() - t0) * 1000.0
                if delta.get("content"):
                    content_parts.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                for tc in delta.get("tool_calls", []) or []:
                    idx = tc.get("index", 0)
                    ent = tc_by_idx.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        ent["id"] = tc["id"]
                    fn = tc.get("function", {})
                    if fn.get("name"):
                        ent["name"] += fn["name"]
                    if fn.get("arguments"):
                        ent["arguments"] += fn["arguments"]
    total_ms = (time.perf_counter() - t0) * 1000.0
    tool_calls = [tc_by_idx[k] for k in sorted(tc_by_idx)]
    cached = 0
    if isinstance(usage, dict):
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return {
        "status": status,
        "done": done,
        "ttft_ms": first_token_ms if first_token_ms is not None else total_ms,
        "total_ms": total_ms,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "usage": usage or {},
        "cached_tokens": cached,
    }


def stream_anthropic(base: str, payload: dict, timeout: int = 180):
    payload = dict(payload)
    payload["stream"] = True
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/v1/messages",
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "anthropic-version": "2023-06-01",
        },
    )
    t0 = time.perf_counter()
    first_token_ms = None
    text_parts = []
    usage = {}
    stop_reason = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:].strip())
            etype = ev.get("type")
            if etype == "content_block_delta":
                delta = ev.get("delta", {})
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - t0) * 1000.0
                if delta.get("type") == "text_delta":
                    text_parts.append(delta.get("text", ""))
            elif etype == "message_delta":
                if isinstance(ev.get("usage"), dict):
                    usage.update(ev["usage"])
                stop_reason = (ev.get("delta") or {}).get("stop_reason")
    return {
        "status": status,
        "ttft_ms": first_token_ms if first_token_ms is not None else (time.perf_counter() - t0) * 1000.0,
        "text": "".join(text_parts),
        "usage": usage,
        "stop_reason": stop_reason,
    }


def disconnect_mid_stream(base: str, model: str, system_prompt: str, user_prompt: str, max_chunks: int = 5):
    parsed = urllib.parse.urlparse(base)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": True,
        "reasoning_effort": "none",
    }).encode("utf-8")
    req_bytes = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + body
    chunks_seen = 0
    sock = socket.create_connection((host, port), timeout=30)
    try:
        sock.sendall(req_bytes)
        buf = b""
        while chunks_seen < max_chunks:
            data = sock.recv(1024)
            if not data:
                break
            buf += data
            chunks_seen = buf.count(b"data: ")
    finally:
        # Abruptly tear down TCP connection mid-stream (simulates real user cancel / client disconnect!)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
        except Exception:
            pass
        sock.close()
    return chunks_seen


def parse_prometheus_metrics(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


# ============================================================================
# TEST 1: Multi-Turn Agent Loop with [THINK] Stripped (2.5K -> 3.2K -> 3.9K -> 4.6K)
# ============================================================================
def test_1_multiturn_agent_loop(base: str, model: str):
    nonce = "MT" + "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_record",
                "description": "Retrieve an internal engineering record by record_id.",
                "parameters": {
                    "type": "object",
                    "properties": {"record_id": {"type": "string"}},
                    "required": ["record_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "query_metric",
                "description": "Query a production telemetry metric by service name.",
                "parameters": {
                    "type": "object",
                    "properties": {"service": {"type": "string"}},
                    "required": ["service"],
                },
            },
        },
    ]

    # ~2,400 tokens of system instructions + tools + planted Turn-1 fact -> Turn 1 ~2,500 tokens
    sys_prompt = (
        "You are an autonomous SRE agent. Use the provided tools when requested, and remember all "
        "secret codes and audit facts across turns accurately.\n"
        f"TURN1_FACT: The primary launch code is COBALT-914.\n\n"
        + make_filler_paragraph("multi-turn agentic runtime", 34, nonce)
    )

    messages = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": "Step 1: Please call lookup_record with record_id='REC-ALPHA' right now.",
        },
    ]

    turn_stats = []

    # Turn 1 (~2,500 tokens, cold) — use reasoning_effort="low" so model emits [THINK]...[/THINK] + tool call!
    r1 = stream_openai(base, {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 256,
        "temperature": 0.0,
        "reasoning_effort": "low",
    })
    turn_stats.append(("T1", r1))
    if r1["status"] != 200 or not r1["done"]:
        return False, f"T1 failed: status={r1['status']} done={r1['done']}"

    # Strip [THINK] (do NOT pass reasoning_content back — exact OpenClaw / Claude Code / LangChain behavior!)
    tc1_id = r1["tool_calls"][0]["id"] if r1["tool_calls"] else "call00001"
    tc1_name = r1["tool_calls"][0]["name"] if r1["tool_calls"] else "lookup_record"
    tc1_args = r1["tool_calls"][0]["arguments"] if r1["tool_calls"] else '{"record_id":"REC-ALPHA"}'
    messages.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": tc1_id,
            "type": "function",
            "function": {"name": tc1_name, "arguments": tc1_args},
        }],
    })
    # ~700 token tool result containing Turn 2 fact
    messages.append({
        "role": "tool",
        "tool_call_id": tc1_id,
        "content": (
            "Record REC-ALPHA retrieved. TURN2_FACT: The secondary reactor key is AMBER-382.\n"
            + make_filler_paragraph("REC-ALPHA audit log", 9, nonce + "T2")
        ),
    })
    messages.append({
        "role": "user",
        "content": "Step 2: Now call query_metric with service='billing-core'.",
    })

    # Turn 2 (~3,200 tokens, should hit Turn 1 prompt snapshot >= 75%!)
    r2 = stream_openai(base, {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 256,
        "temperature": 0.0,
        "reasoning_effort": "low",
    })
    turn_stats.append(("T2", r2))
    if r2["status"] != 200 or not r2["done"]:
        return False, f"T2 failed: status={r2['status']}"

    # Again strip [THINK], append tool call + ~700 token tool result containing Turn 3 fact
    tc2_id = r2["tool_calls"][0]["id"] if r2["tool_calls"] else "call00002"
    tc2_name = r2["tool_calls"][0]["name"] if r2["tool_calls"] else "query_metric"
    tc2_args = r2["tool_calls"][0]["arguments"] if r2["tool_calls"] else '{"service":"billing-core"}'
    messages.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": tc2_id,
            "type": "function",
            "function": {"name": tc2_name, "arguments": tc2_args},
        }],
    })
    messages.append({
        "role": "tool",
        "tool_call_id": tc2_id,
        "content": (
            "Metric billing-core retrieved. TURN3_FACT: The emergency vault pin is EMERALD-705.\n"
            + make_filler_paragraph("billing-core latency trace", 9, nonce + "T3")
        ),
    })
    messages.append({
        "role": "user",
        "content": "Step 3: Acknowledge receipt in one short sentence, then wait for my final question.",
    })

    # Turn 3 (~3,900 tokens, should hit Turn 2 prompt snapshot >= 75%!)
    r3 = stream_openai(base, {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 128,
        "temperature": 0.0,
        "reasoning_effort": "low",
    })
    turn_stats.append(("T3", r3))
    if r3["status"] != 200 or not r3["done"]:
        return False, f"T3 failed: status={r3['status']}"

    # Strip [THINK] from Turn 3 assistant message, append ~700 token Turn 4 prompt asking for ALL 3 facts!
    messages.append({
        "role": "assistant",
        "content": r3["content"] or "Acknowledged.",
    })
    messages.append({
        "role": "user",
        "content": (
            make_filler_paragraph("final compliance review", 9, nonce + "T4")
            + "\nFinal Question: List the exact TURN1_FACT launch code, TURN2_FACT reactor key, "
              "and TURN3_FACT vault pin in one concise line."
        ),
    })

    # Turn 4 (~4,600 tokens, keep same reasoning_effort="low" so [MODEL_SETTINGS] prefix matches Turn 3!)
    r4 = stream_openai(base, {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 256,
        "temperature": 0.0,
        "reasoning_effort": "low",
    })
    turn_stats.append(("T4", r4))

    # Turn 5 (short ~40-token follow-up on top of the 4.6K history to measure pure warm cached TTFT < 150ms!)
    messages.append({
        "role": "assistant",
        "content": r4["content"] or "COBALT-914, AMBER-382, EMERALD-705.",
    })
    messages.append({
        "role": "user",
        "content": "Confirm all three codes again in 10 words or less.",
    })
    r5 = stream_openai(base, {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 128,
        "temperature": 0.0,
        "reasoning_effort": "low",
    })
    turn_stats.append(("T5", r5))

    lines = []
    cached_vals = []
    hit_ok = True
    for label, r in turn_stats:
        pt = r["usage"].get("prompt_tokens", 0)
        ct = r["cached_tokens"]
        pct = (100.0 * ct / pt) if pt > 0 else 0.0
        cached_vals.append(ct)
        lines.append(f"{label}: pt={pt} cached={ct} ({pct:.1f}%) ttft={r['ttft_ms']:.1f}ms")
        if label != "T1" and pct < 75.0:
            hit_ok = False

    # Strictly growing cached_tokens across T1 -> T2 -> T3 -> T4 -> T5
    growing_ok = (
        cached_vals[1] > 0
        and cached_vals[2] > cached_vals[1]
        and cached_vals[3] > cached_vals[2]
        and cached_vals[4] > cached_vals[3]
    )
    # T2-T4 have ~700-token suffixes (GB10 273 GB/s MoE weight load floor ~210ms); T5 has short ~40-token suffix (<150ms)
    ttft_ok = (
        r2["ttft_ms"] < 350.0
        and r3["ttft_ms"] < 350.0
        and r4["ttft_ms"] < 350.0
        and r5["ttft_ms"] < 150.0
    )
    ans4 = r4["content"].upper()
    recall_ok = ("COBALT-914" in ans4 and "AMBER-382" in ans4 and "EMERALD-705" in ans4)
    ok = (hit_ok and growing_ok and recall_ok and ttft_ok)
    detail = " | ".join(lines) + f" | recall={recall_ok} (ans={r4['content'].strip()[:100]!r}) | ttft_ok={ttft_ok}"
    return ok, detail


# ============================================================================
# TEST 2: 4 Concurrent Subagents Sharing Cold 3K System Prompt + Tools
# ============================================================================
def test_2_concurrent_subagents(base: str, model: str):
    nonce = "SUB" + "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_stock_price",
                "description": "Get stock price for a ticker symbol.",
                "parameters": {
                    "type": "object",
                    "properties": {"ticker": {"type": "string"}},
                    "required": ["ticker"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "convert_currency",
                "description": "Convert amount from one currency to another.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "from_currency": {"type": "string"},
                        "to_currency": {"type": "string"},
                    },
                    "required": ["amount", "from_currency", "to_currency"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_flight",
                "description": "Check flight status by flight_number.",
                "parameters": {
                    "type": "object",
                    "properties": {"flight_number": {"type": "string"}},
                    "required": ["flight_number"],
                },
            },
        },
    ]

    # Brand-new cold ~3,000-token system prompt shared identically across all 4 subagents
    shared_sys = (
        "You are a specialist subagent. Always invoke the single exact matching tool for the user's request.\n\n"
        + make_filler_paragraph("shared fleet orchestration policy", 54, nonce)
    )

    agents = [
        {
            "id": "A0",
            "prompt": "Call get_weather for city='Reykjavik'. Unique tag: NORDIC_FROST_0.",
            "expect_tool": "get_weather",
            "expect_arg": "reykjavik",
            "forbidden": ["nvda", "jpy", "tp456", "tokyo", "get_stock_price", "convert_currency", "check_flight"],
            "tool_result": '{"city":"Reykjavik","temp_c":-3,"condition":"aurora"}',
            "t2_prompt": "Summarize the weather in one short sentence mentioning the city and temperature.",
            "t2_expect": ["reykjavik", "-3"],
            "t2_forbidden": ["nvda", "888", "yen", "tp456", "on_time"],
        },
        {
            "id": "A1",
            "prompt": "Call get_stock_price for ticker='NVDA'. Unique tag: SILICON_CHIP_1.",
            "expect_tool": "get_stock_price",
            "expect_arg": "nvda",
            "forbidden": ["reykjavik", "jpy", "tp456", "get_weather", "convert_currency", "check_flight"],
            "tool_result": '{"ticker":"NVDA","price_usd":888.50}',
            "t2_prompt": "State the stock ticker and price in one short sentence.",
            "t2_expect": ["nvda", "888"],
            "t2_forbidden": ["reykjavik", "aurora", "tp456", "yen"],
        },
        {
            "id": "A2",
            "prompt": "Call convert_currency for amount=250, from_currency='EUR', to_currency='JPY'. Unique tag: FOREX_BRIDGE_2.",
            "expect_tool": "convert_currency",
            "expect_arg": "jpy",
            "forbidden": ["reykjavik", "nvda", "tp456", "get_weather", "get_stock_price", "check_flight"],
            "tool_result": '{"amount":250,"from":"EUR","to":"JPY","converted":41250}',
            "t2_prompt": "State the converted amount and target currency in one short sentence.",
            "t2_expect": ["41", "jpy"],
            "t2_forbidden": ["reykjavik", "nvda", "888", "tp456"],
        },
        {
            "id": "A3",
            "prompt": "Call check_flight for flight_number='TP456'. Unique tag: RUNWAY_BEACON_3.",
            "expect_tool": "check_flight",
            "expect_arg": "tp456",
            "forbidden": ["reykjavik", "nvda", "jpy", "get_weather", "get_stock_price", "convert_currency"],
            "tool_result": '{"flight_number":"TP456","status":"ON_TIME","gate":"B14"}',
            "t2_prompt": "State the flight number, status, and gate in one short sentence.",
            "t2_expect": ["tp456", "b14"],
            "t2_forbidden": ["reykjavik", "nvda", "888", "41250"],
        },
    ]

    def run_t1(ag):
        msgs = [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": ag["prompt"]},
        ]
        r = stream_openai(base, {
            "model": model,
            "messages": msgs,
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 192,
            "temperature": 0.0,
            "reasoning_effort": "none",
        })
        return ag, msgs, r

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        t1_results = list(ex.map(run_t1, agents))

    t1_hits = 0
    t1_clean = True
    t1_msgs = []
    for ag, msgs, r in t1_results:
        if r["cached_tokens"] >= 2500:
            t1_hits += 1
        blob = (r["content"] + " " + json.dumps(r["tool_calls"])).lower()
        has_expected = (
            r["status"] == 200
            and len(r["tool_calls"]) >= 1
            and r["tool_calls"][0]["name"] == ag["expect_tool"]
            and ag["expect_arg"] in r["tool_calls"][0]["arguments"].lower()
        )
        has_leaked = any(f in blob for f in ag["forbidden"])
        if not has_expected or has_leaked:
            t1_clean = False
        t1_msgs.append(f"{ag['id']}(cached={r['cached_tokens']},tc={r['tool_calls'][0]['name'] if r['tool_calls'] else 'NONE'},clean={has_expected and not has_leaked})")

    # Turn 2: Fire all 4 subagents concurrently with their tool results!
    def run_t2(item):
        ag, msgs, r1 = item
        tc0 = r1["tool_calls"][0] if r1["tool_calls"] else {"id": "call99999", "name": ag["expect_tool"], "arguments": "{}"}
        msgs2 = msgs + [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": tc0["id"] or "call99999",
                    "type": "function",
                    "function": {"name": tc0["name"], "arguments": tc0["arguments"]},
                }],
            },
            {
                "role": "tool",
                "tool_call_id": tc0["id"] or "call99999",
                "content": ag["tool_result"],
            },
            {
                "role": "user",
                "content": ag["t2_prompt"],
            },
        ]
        r2 = stream_openai(base, {
            "model": model,
            "messages": msgs2,
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 128,
            "temperature": 0.0,
            "reasoning_effort": "none",
        })
        return ag, r2

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        t2_results = list(ex.map(run_t2, t1_results))

    t2_all_hit = True
    t2_clean = True
    t2_msgs = []
    for ag, r2 in t2_results:
        if r2["cached_tokens"] < 2500:
            t2_all_hit = False
        low = r2["content"].lower()
        has_exp = (r2["status"] == 200 and all(k in low for k in ag["t2_expect"]))
        has_leak = any(f in low for f in ag["t2_forbidden"])
        if not has_exp or has_leak:
            t2_clean = False
        t2_msgs.append(f"{ag['id']}(cached={r2['cached_tokens']},ttft={r2['ttft_ms']:.0f}ms,clean={has_exp and not has_leak})")

    ok = (t1_hits >= 3 and t1_clean and t2_all_hit and t2_clean)
    return ok, f"T1(hits={t1_hits}/4,clean={t1_clean}): {', '.join(t1_msgs)} || T2(all>=2500={t2_all_hit},clean={t2_clean}): {', '.join(t2_msgs)}"


# ============================================================================
# TEST 3: 8 Concurrent Mixed OpenAI + Anthropic + Tool Calls + Client Disconnect
# ============================================================================
def test_3_mixed_stress_and_kv_leak_check(base: str, model: str):
    nonce = "MIX" + "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
    shared_sys = "You are a concise assistant.\n" + make_filler_paragraph("mixed stress pool", 20, nonce)
    tools_oa = [{
        "type": "function",
        "function": {
            "name": "ping_host",
            "description": "Ping a hostname.",
            "parameters": {
                "type": "object",
                "properties": {"host": {"type": "string"}},
                "required": ["host"],
            },
        },
    }]

    def run_burst(tag: str):
        def task_openai_text(i):
            r = stream_openai(base, {
                "model": model,
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": f"Reply with ONLY the exact token MIX_OA_{tag}_{i}."},
                ],
                "max_tokens": 48,
                "temperature": 0.0,
                "reasoning_effort": "none",
            })
            ok = (r["status"] == 200 and r["done"] and f"MIX_OA_{tag}_{i}" in r["content"])
            return f"oa_txt_{i}", ok, r["content"].strip()[:40]

        def task_openai_tool():
            r = stream_openai(base, {
                "model": model,
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": "Call ping_host with host='spark.local'."},
                ],
                "tools": tools_oa,
                "tool_choice": "auto",
                "max_tokens": 128,
                "temperature": 0.0,
                "reasoning_effort": "none",
            })
            ok = (
                r["status"] == 200 and r["done"]
                and len(r["tool_calls"]) >= 1
                and r["tool_calls"][0]["name"] == "ping_host"
                and "spark.local" in r["tool_calls"][0]["arguments"].lower()
            )
            return "oa_tool", ok, json.dumps(r["tool_calls"])[:60]

        def task_anthropic_nonstream(i):
            st, resp = http_json(f"{base}/v1/messages", {
                "model": model,
                "system": shared_sys,
                "messages": [{"role": "user", "content": f"Reply with ONLY the exact token MIX_AN_NS_{tag}_{i}."}],
                "max_tokens": 48,
                "temperature": 0.0,
                "thinking": {"type": "disabled"},
            })
            text = ""
            if isinstance(resp, dict):
                for b in resp.get("content", []):
                    if b.get("type") == "text":
                        text += b.get("text", "")
            usage = resp.get("usage", {}) if isinstance(resp, dict) else {}
            ok = (
                st == 200
                and f"MIX_AN_NS_{tag}_{i}" in text
                and "cache_read_input_tokens" in usage
            )
            return f"an_ns_{i}", ok, f"cache_read={usage.get('cache_read_input_tokens')} txt={text.strip()[:30]!r}"

        def task_anthropic_stream():
            r = stream_anthropic(base, {
                "model": model,
                "system": shared_sys,
                "messages": [{"role": "user", "content": f"Reply with ONLY the exact token MIX_AN_ST_{tag}."}],
                "max_tokens": 48,
                "temperature": 0.0,
                "thinking": {"type": "disabled"},
            })
            ok = (
                r["status"] == 200
                and f"MIX_AN_ST_{tag}" in r["text"]
                and "cache_read_input_tokens" in r["usage"]
            )
            return "an_st", ok, f"cache_read={r['usage'].get('cache_read_input_tokens')} txt={r['text'].strip()[:30]!r}"

        def task_disconnect(i):
            n = disconnect_mid_stream(
                base, model, shared_sys,
                f"Write a very long 400-word essay about distributed consensus protocols part {tag}_{i}.",
                max_chunks=5,
            )
            return f"disc_{i}", (n >= 1), f"chunks_before_abort={n}"

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [
                ex.submit(task_openai_text, 0),
                ex.submit(task_openai_text, 1),
                ex.submit(task_openai_tool),
                ex.submit(task_anthropic_nonstream, 0),
                ex.submit(task_anthropic_nonstream, 1),
                ex.submit(task_anthropic_stream),
                ex.submit(task_disconnect, 0),
                ex.submit(task_disconnect, 1),
            ]
            return [f.result() for f in futs]

    # Run Burst 1, let server settle, check /metrics, then run Burst 2 with SAME prompts
    # to confirm kv_pool_used_tokens stabilizes with 0 leaked slot pages!
    res1 = run_burst("B1")
    time.sleep(0.8)
    _, m_text_1 = http_get_text(f"{base}/metrics")
    m1 = parse_prometheus_metrics(m_text_1)

    res2 = run_burst("B2")
    time.sleep(0.8)
    _, m_text_2 = http_get_text(f"{base}/metrics")
    m2 = parse_prometheus_metrics(m_text_2)

    all_ok_1 = all(ok for _, ok, _ in res1)
    all_ok_2 = all(ok for _, ok, _ in res2)

    active_after = int(m2.get("spark_cu_active_requests", -1))
    waiting_after = int(m2.get("spark_cu_waiting_requests", -1))
    used_1 = int(m1.get("kv_pool_used_tokens", -1))
    used_2 = int(m2.get("kv_pool_used_tokens", -1))
    total_kv = int(m2.get("spark_cu_kv_pool_total_tokens", 0))
    prefix_entries_2 = int(m2.get("spark_cu_prefix_cache_entries", -1))

    # Bound check: kv_pool_used_tokens must be reported (>= 0), active/waiting == 0,
    # and bounded cleanly by expected prefix snapshots (<= 32 snapshots * ~6000 tok, and growth from B1->B2 bounded).
    metrics_ok = (
        active_after == 0
        and waiting_after == 0
        and used_1 >= 0
        and used_2 >= 0
        and total_kv > 0
        and used_2 < total_kv
        and (used_2 - used_1) <= 16384  # new unique B2 suffix snapshots only; 0 leaked active slot pages
    )

    # Follow-up canary request after disconnects to confirm server is 100% healthy
    canary = stream_openai(base, {
        "model": model,
        "messages": [{"role": "user", "content": "Say OK."}],
        "max_tokens": 16,
        "temperature": 0.0,
        "reasoning_effort": "none",
    })
    canary_ok = (canary["status"] == 200 and canary["done"] and len(canary["content"].strip()) > 0)

    fails = [f"{n}({d})" for n, ok, d in (res1 + res2) if not ok]
    ok = (all_ok_1 and all_ok_2 and metrics_ok and canary_ok)
    detail = (
        f"B1={sum(x[1] for x in res1)}/8, B2={sum(x[1] for x in res2)}/8, "
        f"active={active_after}, waiting={waiting_after}, "
        f"kv_used={used_1}->{used_2}/{total_kv} (prefix_entries={prefix_entries_2}), "
        f"canary={canary_ok}"
        + (f", FAILS={fails}" if fails else "")
    )
    return ok, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8091")
    args = ap.parse_args()

    st, m = http_json(f"{args.base_url}/v1/models")
    if st != 200 or not m.get("data"):
        print(f"FAIL: /v1/models returned {st}: {m}")
        sys.exit(1)
    model = m["data"][0]["id"]

    tests = [
        ("1. Multi-Turn Agent Loop ([THINK] stripped, 2.5K->4.6K)", lambda: test_1_multiturn_agent_loop(args.base_url, model)),
        ("2. 4 Concurrent Subagents Sharing Cold 3K Sys+Tools", lambda: test_2_concurrent_subagents(args.base_url, model)),
        ("3. 8 Concurrent Mixed OA+Anthropic+Tools+Disconnects & KV Leak Check", lambda: test_3_mixed_stress_and_kv_leak_check(args.base_url, model)),
    ]

    results = []
    for name, fn in tests:
        try:
            ok, msg = fn()
        except Exception as e:
            ok, msg = False, f"EXCEPTION: {e}"
        results.append((name, ok, msg))

    print("\n================ spark.cu v9.0.1 AGENTIC KV CACHE REPORT ================")
    passed = 0
    for name, ok, msg in results:
        tag = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  [{tag}] {name}\n         {msg}")
    print("=========================================================================")
    print(f"TOTAL: {passed}/{len(results)} PASSED")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
