#!/usr/bin/env python3
"""
spark.cu v2 Live Production Parity & Feature Verification Suite.
Tests:
  1. /health & /v1/models
  2. OpenClaw stream_options.include_usage (final choices:[] usage chunk)
  3. OpenAI/vLLM + Anthropic HTTP 400 context-overflow wording
  4. Native Tekken v15 [TOOL_CALLS] streaming + multi-turn role:tool round-trip
  5. Think-Guard thinking_budget soft-landing ([/THINK] close + answer)
  6. Native CUDA 13 Pixtral Vision QA (OpenAI image_url base64 PNG)
  7. Long-Context Paged FP8 KV Needle-in-a-Haystack (32K tokens)
"""

import argparse
import base64
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib


def http_json(url, payload=None, method=None, timeout=180):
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


def stream_sse(url, payload, timeout=180):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    events = []
    done = False
    t0 = time.perf_counter()
    first_chunk_ms = None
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
            if first_chunk_ms is None:
                first_chunk_ms = (time.perf_counter() - t0) * 1000.0
            events.append(json.loads(body))
    total_ms = (time.perf_counter() - t0) * 1000.0
    return status, events, done, first_chunk_ms, total_ms


def make_rgb_png(width, height, pixel_fn):
    """Pure-Python PNG encoder (no Pillow dependency)."""
    def chunk(ctype, data):
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    rows = []
    for y in range(height):
        row = bytearray([0])  # filter type 0
        for x in range(width):
            r, g, b = pixel_fn(x, y, width, height)
            row.extend((r, g, b))
        rows.append(bytes(row))
    raw = b"".join(rows)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )


def test_health_models(base):
    st, h = http_json(f"{base}/health")
    st2, m = http_json(f"{base}/v1/models")
    ok = (st == 200 and st2 == 200 and len(m.get("data", [])) >= 1)
    model_id = m["data"][0]["id"] if ok else "unknown"
    return ok, f"health={st}, models={model_id}", model_id


def test_stream_include_usage(base, model):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Say hello in exactly 5 words."}],
        "max_tokens": 64,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "none",
    }
    st, events, done, ttft_ms, total_ms = stream_sse(f"{base}/v1/chat/completions", payload)
    usage_chunks = [e for e in events if e.get("choices") == [] and isinstance(e.get("usage"), dict)]
    content = "".join(
        (c.get("delta", {}).get("content") or "")
        for e in events for c in e.get("choices", [])
    )
    ok = (
        st == 200
        and done
        and len(usage_chunks) >= 1
        and usage_chunks[-1]["usage"].get("prompt_tokens", 0) > 0
        and usage_chunks[-1]["usage"].get("completion_tokens", 0) > 0
        and usage_chunks[-1]["usage"].get("total_tokens", 0)
            == usage_chunks[-1]["usage"]["prompt_tokens"] + usage_chunks[-1]["usage"]["completion_tokens"]
    )
    return ok, f"done={done}, usage_chunks={len(usage_chunks)}, usage={usage_chunks[-1]['usage'] if usage_chunks else None}, text={content.strip()[:60]!r}"


def test_context_overflow_400(base, model):
    # OpenAI /v1/chat/completions
    st1, body1 = http_json(f"{base}/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 9999999,
    })
    msg1 = json.dumps(body1).lower()
    ok1 = (st1 == 400 and ("context" in msg1 or "exceed" in msg1 or "maximum" in msg1))

    # Query the server's configured context length so this test works for any
    # --max-seq (65K default, 512K/1M long-context runs, etc.).
    max_model_len = 65536
    stm, meta = http_json(f"{base}/v1/models")
    if stm == 200 and isinstance(meta, dict) and meta.get("data"):
        try:
            max_model_len = int(meta["data"][0].get("max_model_len", max_model_len))
        except (TypeError, ValueError):
            pass

    # Anthropic /v1/messages (prompt > max_model_len -> HTTP 400 "prompt is too long")
    reps = max(70000, max_model_len + 2048)
    st2, body2 = http_json(f"{base}/v1/messages", {
        "model": model,
        "messages": [{"role": "user", "content": "word " * reps}],
        "max_tokens": 16,
    })
    msg2 = json.dumps(body2).lower()
    ok2 = (st2 == 400 and ("too long" in msg2 or "context" in msg2 or "maximum" in msg2))
    return (ok1 and ok2), f"max_model_len={max_model_len}, openai=({st1}, {msg1[:85]}), anthropic=({st2}, {msg2[:85]})"


def test_tool_calls_streaming(base, model):
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                },
                "required": ["city"],
            },
        },
    }]
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "What is the weather in Lisbon right now? Use the get_weather tool."}],
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "low",
    }
    st, events, done, _, _ = stream_sse(f"{base}/v1/chat/completions", payload)
    tc_by_idx = {}
    finish_reason = None
    for e in events:
        for c in e.get("choices", []):
            if c.get("finish_reason"):
                finish_reason = c["finish_reason"]
            for tc in c.get("delta", {}).get("tool_calls", []) or []:
                idx = tc.get("index", 0)
                ent = tc_by_idx.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if tc.get("id"):
                    ent["id"] = tc["id"]
                fn = tc.get("function", {})
                if fn.get("name"):
                    ent["name"] += fn["name"]
                if fn.get("arguments"):
                    ent["arguments"] += fn["arguments"]

    tc_list = [tc_by_idx[k] for k in sorted(tc_by_idx)]
    ok_t1 = (
        st == 200
        and done
        and finish_reason == "tool_calls"
        and len(tc_list) >= 1
        and tc_list[0]["name"] == "get_weather"
        and "lisbon" in tc_list[0]["arguments"].lower()
    )
    if not ok_t1:
        return False, f"Turn1 FAILED: st={st}, finish={finish_reason}, tool_calls={tc_list}"

    # Turn 2: feed tool result back
    tc0 = tc_list[0]
    st2, resp2 = http_json(f"{base}/v1/chat/completions", {
        "model": model,
        "messages": [
            {"role": "user", "content": "What is the weather in Lisbon right now? Use the get_weather tool."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": tc0["id"] or "call_1",
                    "type": "function",
                    "function": {"name": tc0["name"], "arguments": tc0["arguments"]},
                }],
            },
            {
                "role": "tool",
                "tool_call_id": tc0["id"] or "call_1",
                "content": json.dumps({"city": "Lisbon", "temp_c": 22, "condition": "sunny"}),
            },
        ],
        "tools": tools,
        "max_tokens": 256,
        "temperature": 0.0,
        "reasoning_effort": "none",
    })
    ans2 = (resp2.get("choices", [{}])[0].get("message", {}).get("content") or "") if isinstance(resp2, dict) else ""
    ok_t2 = (st2 == 200 and ("22" in ans2 or "sunny" in ans2.lower()))
    return (ok_t1 and ok_t2), f"T1={tc0['name']}({tc0['arguments']}) finish={finish_reason} | T2={ans2.strip()[:90]!r}"


def test_think_guard(base, model):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Prove step by step whether 9973 is prime and explain your reasoning carefully."}],
        "max_tokens": 512,
        "thinking_budget": 192,
        "temperature": 0.0,
        "reasoning_effort": "high",
    }
    st, resp = http_json(f"{base}/v1/chat/completions", payload)
    if st != 200:
        return False, f"HTTP {st}: {resp}"
    msg = resp["choices"][0]["message"]
    reasoning = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    usage = resp.get("usage", {})
    # With thinking_budget=192, think guard should close thinking cleanly and produce non-empty final answer!
    ok = (len(reasoning) > 20 and len(content.strip()) > 10)
    return ok, f"reasoning_chars={len(reasoning)}, content_chars={len(content)}, comp_toks={usage.get('completion_tokens')}, content={content.strip()[:80]!r}"


def test_pixtral_vision_qa(base, model):
    # Create a crisp 224x224 image: bright RED circle centered on a solid BLUE background
    def pixel_fn(x, y, w, h):
        dx = x - w / 2.0
        dy = y - h / 2.0
        if dx * dx + dy * dy <= (w * 0.30) ** 2:
            return (245, 20, 20)  # bright red
        return (20, 60, 235)      # bright blue

    png_bytes = make_rgb_png(224, 224, pixel_fn)
    b64 = base64.b64encode(png_bytes).decode("ascii")
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "What shape and colors do you see in this image? Answer in one short sentence."},
            ],
        }],
        "max_tokens": 256,
        "temperature": 0.0,
        "reasoning_effort": "low",
    }
    t0 = time.perf_counter()
    st, resp = http_json(f"{base}/v1/chat/completions", payload)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if st != 200:
        return False, f"HTTP {st}: {resp}"
    msg = resp["choices"][0]["message"]
    ans = (msg.get("content") or "").strip()
    low = ans.lower()
    ok = ("red" in low and "blue" in low and ("circle" in low or "dot" in low or "disc" in low or "round" in low))
    return ok, f"{dt_ms:.0f} ms | prompt_toks={resp.get('usage',{}).get('prompt_tokens')} | answer={ans[:140]!r}"


def test_long_context_needle(base, model, target_tokens=32768):
    # Build ~target_tokens haystack (~15 tokens per filler sentence)
    filler = (
        "In the municipal archive of Valoria, routine ledger inspections confirmed that "
        "seasonal grain shipments, harbor maintenance schedules, and bridge toll receipts "
        "remained balanced throughout the autumn quarter without administrative exceptions. "
    )
    # ~32 tokens per filler sentence -> ~target_tokens / 32 sentences
    n_sent = max(100, target_tokens // 34)
    half = n_sent // 2
    needle = " IMPORTANT ARCHIVE OVERRIDE: The secret verification code for Project Hyperion is ZEBRA-7492-QUARTZ. Remember this exact code. "
    haystack = (filler * half) + needle + (filler * (n_sent - half))
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": f"{haystack}\n\nQuestion: What is the exact secret verification code for Project Hyperion mentioned in the archive above? Output ONLY the code.",
        }],
        "max_tokens": 128,
        "temperature": 0.0,
        "reasoning_effort": "none",
    }
    t0 = time.perf_counter()
    st, resp = http_json(f"{base}/v1/chat/completions", payload, timeout=300)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if st != 200:
        return False, f"HTTP {st}: {resp}"
    msg = resp["choices"][0]["message"]
    ans = (msg.get("content") or "").strip()
    ptoks = resp.get("usage", {}).get("prompt_tokens", 0)
    ok = ("ZEBRA-7492-QUARTZ" in ans)
    tps = ptoks / (dt_ms / 1000.0) if dt_ms > 0 else 0.0
    return ok, f"prompt_toks={ptoks}, wall={dt_ms:.0f} ms (~{tps:.0f} tok/s), answer={ans[:80]!r}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8091")
    ap.add_argument("--needle-tokens", type=int, default=32768)
    ap.add_argument("--skip-needle", action="store_true")
    args = ap.parse_args()

    ok0, msg0, model = test_health_models(args.base_url)
    results = [("1. Health & /v1/models", ok0, msg0)]
    if not ok0:
        print(f"FAIL 1. Health & /v1/models: {msg0}")
        sys.exit(1)

    tests = [
        ("2. OpenClaw stream_options.include_usage", lambda: test_stream_include_usage(args.base_url, model)),
        ("3. OpenAI/vLLM + Anthropic HTTP 400 Overflow", lambda: test_context_overflow_400(args.base_url, model)),
        ("4. Native [TOOL_CALLS] Stream + Round-Trip", lambda: test_tool_calls_streaming(args.base_url, model)),
        ("5. Think-Guard thinking_budget Soft-Landing", lambda: test_think_guard(args.base_url, model)),
        ("6. Native CUDA 13 Pixtral Vision QA", lambda: test_pixtral_vision_qa(args.base_url, model)),
    ]
    if not args.skip_needle:
        tests.append((f"7. Long-Context Paged KV Needle ({args.needle_tokens} tok)",
                      lambda: test_long_context_needle(args.base_url, model, args.needle_tokens)))

    for name, fn in tests:
        try:
            ok, msg = fn()
        except Exception as e:
            ok, msg = False, f"EXCEPTION: {e}"
        results.append((name, ok, msg))

    print("\n================ spark.cu v2 PRODUCTION PARITY REPORT ================")
    passed = 0
    for name, ok, msg in results:
        tag = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  [{tag}] {name}: {msg}")
    print(f"=========================================================================")
    print(f"TOTAL: {passed}/{len(results)} PASSED")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
