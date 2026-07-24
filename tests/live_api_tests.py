#!/usr/bin/env python3
"""Live HTTP gates for the Responses and Anthropic Messages adapters.

`tests/serve_tests.py` covers these adapters at the function level with no GPU.
This file drives the real server over real HTTP/SSE, which is the only way to
exercise the pieces that only exist on the wire: SSE framing and event order,
`previous_response_id` chaining across two requests, tool-call -> tool-result
replay, client disconnect mid-stream, and guided JSON under speculative
decoding.

    # against a server you already started
    /home/muks/torch/bin/python tests/live_api_tests.py --base-url http://127.0.0.1:8080

    # or let the test start and stop one (small model, one card)
    /home/muks/torch/bin/python tests/live_api_tests.py \
        --spawn --model Qwen/Qwen3.5-0.8B --gpus 1

Every response is written to --fixtures (default tests/fixtures/live) so the
wire shapes can be replayed by GPU-free regressions.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

checks = 0
failures = 0
FIXTURES: Path | None = None


def check(condition, message):
    global checks, failures
    checks += 1
    if condition:
        print(f"  ok   {message}")
    else:
        failures += 1
        print(f"  FAIL {message}")
    return bool(condition)


def record(name: str, payload):
    if FIXTURES is None:
        return
    FIXTURES.mkdir(parents=True, exist_ok=True)
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2)
    (FIXTURES / name).write_text(text + "\n")


def sse_events(text: str) -> list[dict]:
    """Parse an SSE body into [{event, data}]. Both adapters send a named
    `event:` line and one JSON `data:` line per frame."""
    out = []
    for block in text.split("\n\n"):
        name, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:].strip()
            elif line.startswith("data: "):
                data = line[6:].strip()
        if data and data != "[DONE]":
            try:
                out.append({"event": name, "data": json.loads(data)})
            except json.JSONDecodeError:
                pass
        elif data == "[DONE]":
            out.append({"event": name, "data": "[DONE]"})
    return out


# Qwen3.5/3.6 are reasoning models: left to themselves they open <think> and
# can spend an entire small budget inside it, so a check that asserts *visible*
# text or JSON must either disable thinking or fund it. These tests disable it,
# because the point is the adapter's framing, not the model's deliberation --
# anthropic_reasoning() covers the thinking path on purpose.
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}

WEATHER_TOOL_OAI = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the current temperature for a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
}
WEATHER_TOOL_ANTHROPIC = {
    "name": "get_weather",
    "description": "Get the current temperature for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


# ---------------------------------------------------------------- Responses --
def responses_nonstream(c: httpx.Client, model: str):
    print("[responses] non-streaming")
    r = c.post("/v1/responses", json={
        "model": model, "input": "Say the single word: ping.",
        "max_output_tokens": 64, "temperature": 0, **NO_THINK})
    check(r.status_code == 200, f"HTTP 200 (got {r.status_code}: {r.text[:200]})")
    if r.status_code != 200:
        return None
    body = r.json()
    record("responses_nonstream.json", body)
    check(body.get("object") == "response", "object == response")
    check(body.get("id", "").startswith("resp_"), "id is resp_*")
    check(body.get("status") in ("completed", "incomplete"),
          f"terminal status (got {body.get('status')})")
    check(isinstance(body.get("output"), list) and body["output"],
          "output list is non-empty")
    kinds = [i.get("type") for i in body.get("output") or []]
    check("message" in kinds, f"a message item is present (items={kinds})")
    msg = next((i for i in body["output"] if i.get("type") == "message"), {})
    text = "".join(p.get("text", "") for p in msg.get("content") or [])
    check(bool(text.strip()), "assistant text is non-empty")
    u = body.get("usage") or {}
    check(u.get("input_tokens", 0) > 0 and u.get("output_tokens", 0) > 0,
          f"usage counts both sides ({u.get('input_tokens')}/{u.get('output_tokens')})")
    check(u.get("total_tokens") == u.get("input_tokens", 0) + u.get("output_tokens", 0),
          "usage total == input + output")
    return body


def responses_stream(c: httpx.Client, model: str):
    print("[responses] streaming")
    payload = {"model": model, "input": "Count: one two three.",
               "max_output_tokens": 64, "temperature": 0, "stream": True,
               **NO_THINK}
    with c.stream("POST", "/v1/responses", json=payload) as r:
        check(r.status_code == 200, f"HTTP 200 (got {r.status_code})")
        check(r.headers.get("content-type", "").startswith("text/event-stream"),
              "content-type is text/event-stream")
        raw = "".join(r.iter_text())
    record("responses_stream.sse", raw)
    evs = sse_events(raw)
    names = [e["event"] for e in evs]
    check(names[:2] == ["response.created", "response.in_progress"],
          f"opens created -> in_progress (got {names[:2]})")
    check(names[-1] in ("response.completed", "response.incomplete"),
          f"ends on a terminal response event (got {names[-1]})")
    check("response.output_text.delta" in names, "emits output_text deltas")
    check("response.output_item.done" in names, "closes its output item")
    seqs = [e["data"].get("sequence_number") for e in evs
            if isinstance(e["data"], dict) and "sequence_number" in e["data"]]
    check(seqs == list(range(1, len(seqs) + 1)),
          "sequence_number is 1..N with no gaps")
    deltas = "".join(e["data"]["delta"] for e in evs
                     if e["event"] == "response.output_text.delta")
    done = next((e["data"]["text"] for e in evs
                 if e["event"] == "response.output_text.done"), None)
    check(done is not None and deltas == done,
          "concatenated deltas == output_text.done text")
    final = evs[-1]["data"].get("response", {})
    fmsg = next((i for i in final.get("output") or []
                 if i.get("type") == "message"), {})
    ftext = "".join(p.get("text", "") for p in fmsg.get("content") or [])
    check(ftext == deltas, "final envelope text == streamed text")
    return evs


def responses_tools_and_chain(c: httpx.Client, model: str):
    """Forced tool call, then the tool result replayed through
    previous_response_id so the model produces a second assistant turn."""
    print("[responses] forced tool call + previous_response_id chaining")
    r = c.post("/v1/responses", json={
        "model": model, "input": "What is the weather in Paris?",
        "tools": [WEATHER_TOOL_OAI],
        "tool_choice": {"type": "function", "name": "get_weather"},
        "max_output_tokens": 96, "temperature": 0})
    check(r.status_code == 200, f"HTTP 200 (got {r.status_code}: {r.text[:200]})")
    if r.status_code != 200:
        return
    first = r.json()
    record("responses_tool_call.json", first)
    calls = [i for i in first.get("output") or [] if i.get("type") == "function_call"]
    if not check(bool(calls), "a function_call item came back"):
        return
    call = calls[0]
    check(call.get("name") == "get_weather",
          f"forced name honored (got {call.get('name')})")
    check(call.get("call_id", "").startswith("call_"), "call_id is call_*")
    try:
        args = json.loads(call.get("arguments") or "")
        ok_args = isinstance(args, dict)
    except json.JSONDecodeError:
        ok_args = False
    check(ok_args, f"arguments parse as a JSON object ({call.get('arguments')!r})")

    rid = first["id"]
    r2 = c.post("/v1/responses", json={
        "model": model, "previous_response_id": rid,
        "input": [{"type": "function_call_output", "call_id": call["call_id"],
                   "output": "18 degrees Celsius and clear."}],
        "tools": [WEATHER_TOOL_OAI],
        "max_output_tokens": 96, "temperature": 0})
    check(r2.status_code == 200,
          f"chained HTTP 200 (got {r2.status_code}: {r2.text[:200]})")
    if r2.status_code != 200:
        return
    second = r2.json()
    record("responses_tool_chain.json", second)
    msg = next((i for i in second.get("output") or []
                if i.get("type") == "message"), {})
    text = "".join(p.get("text", "") for p in msg.get("content") or [])
    check(bool(text.strip()), "second turn produced assistant text")
    check(second["id"] != rid, "chained response has a fresh id")
    check(second.get("usage", {}).get("input_tokens", 0)
          > first.get("usage", {}).get("input_tokens", 0),
          "chained prompt is longer than the first (history was replayed)")

    r3 = c.post("/v1/responses", json={
        "model": model, "previous_response_id": "resp_does_not_exist",
        "input": "hello", "max_output_tokens": 8})
    check(r3.status_code == 404,
          f"unknown previous_response_id is 404 (got {r3.status_code})")


def responses_guided_json(c: httpx.Client, model: str):
    print("[responses] guided JSON schema")
    schema = {"type": "object",
              "properties": {"ok": {"type": "boolean"}},
              "required": ["ok"], "additionalProperties": False}
    r = c.post("/v1/responses", json={
        "model": model,
        "input": "Reply with JSON only: is 2+2 equal to 4?",
        "text": {"format": {"type": "json_schema", "name": "answer",
                            "schema": schema, "strict": True}},
        "max_output_tokens": 64, "temperature": 0, **NO_THINK})
    check(r.status_code == 200, f"HTTP 200 (got {r.status_code}: {r.text[:200]})")
    if r.status_code != 200:
        return
    body = r.json()
    record("responses_guided_json.json", body)
    msg = next((i for i in body.get("output") or []
                if i.get("type") == "message"), {})
    text = "".join(p.get("text", "") for p in msg.get("content") or [])
    try:
        obj = json.loads(text)
        parsed = True
    except json.JSONDecodeError:
        obj, parsed = None, False
    if check(parsed, f"output parses as JSON ({text[:120]!r})"):
        check(isinstance(obj, dict) and isinstance(obj.get("ok"), bool),
              f"matches the schema ({obj})")


def responses_disconnect(c: httpx.Client, model: str):
    """Drop the connection mid-stream, then prove the engine still serves."""
    print("[responses] client disconnect mid-stream")
    payload = {"model": model,
               "input": "Write a long paragraph about deterministic reductions.",
               "max_output_tokens": 256, "temperature": 0, "stream": True}
    got = 0
    try:
        with c.stream("POST", "/v1/responses", json=payload) as r:
            for _ in r.iter_lines():
                got += 1
                if got > 6:
                    break  # leaves the response body unread -> disconnect
    except Exception as exc:  # a torn connection is an acceptable outcome
        print(f"  note: stream teardown raised {type(exc).__name__}: {exc}")
    check(got > 0, "server started streaming before the disconnect")
    time.sleep(0.5)
    r2 = c.post("/v1/responses", json={
        "model": model, "input": "Say: recovered.",
        "max_output_tokens": 24, "temperature": 0})
    check(r2.status_code == 200,
          f"next request after a disconnect succeeds (got {r2.status_code})")
    h = c.get("/health")
    check(h.status_code == 200 and h.json().get("status") == "ok",
          "health is still ok after cancellation")


# ------------------------------------------------------- Anthropic Messages --
def anthropic_nonstream(c: httpx.Client, model: str):
    print("[anthropic] non-streaming")
    r = c.post("/v1/messages", json={
        "model": model, "max_tokens": 64, "temperature": 0, **NO_THINK,
        "messages": [{"role": "user", "content": "Say the single word: ping."}]})
    check(r.status_code == 200, f"HTTP 200 (got {r.status_code}: {r.text[:200]})")
    if r.status_code != 200:
        return
    body = r.json()
    record("anthropic_nonstream.json", body)
    check(body.get("type") == "message" and body.get("role") == "assistant",
          "type/role are message/assistant")
    check(isinstance(body.get("content"), list) and body["content"],
          "content blocks are present")
    kinds = [b.get("type") for b in body.get("content") or []]
    check("text" in kinds, f"a text block is present (blocks={kinds})")
    check(body.get("stop_reason") in ("end_turn", "max_tokens", "stop_sequence",
                                      "tool_use"),
          f"stop_reason is a protocol value (got {body.get('stop_reason')})")
    u = body.get("usage") or {}
    check(u.get("input_tokens", 0) > 0 and u.get("output_tokens", 0) > 0,
          f"usage counts both sides ({u.get('input_tokens')}/{u.get('output_tokens')})")


def anthropic_stream(c: httpx.Client, model: str):
    print("[anthropic] streaming")
    payload = {"model": model, "max_tokens": 64, "temperature": 0, "stream": True,
               **NO_THINK,
               "messages": [{"role": "user", "content": "Count: one two three."}]}
    with c.stream("POST", "/v1/messages", json=payload) as r:
        check(r.status_code == 200, f"HTTP 200 (got {r.status_code})")
        check(r.headers.get("content-type", "").startswith("text/event-stream"),
              "content-type is text/event-stream")
        raw = "".join(r.iter_text())
    record("anthropic_stream.sse", raw)
    evs = sse_events(raw)
    names = [e["event"] for e in evs]
    check(names and names[0] == "message_start",
          f"opens with message_start (got {names[:1]})")
    check(names and names[-1] == "message_stop",
          f"ends with message_stop (got {names[-1:]})")
    check(names.count("message_delta") == 1, "exactly one message_delta")
    starts = names.count("content_block_start")
    stops = names.count("content_block_stop")
    check(starts == stops and starts >= 1,
          f"content blocks are balanced ({starts} start / {stops} stop)")
    check("content_block_delta" in names, "emits content_block_delta")
    md = next((e["data"] for e in evs if e["event"] == "message_delta"), {})
    check((md.get("delta") or {}).get("stop_reason") is not None,
          "message_delta carries stop_reason")
    check((md.get("usage") or {}).get("output_tokens", 0) > 0,
          "message_delta carries output_tokens")
    text = "".join(e["data"]["delta"]["text"] for e in evs
                   if e["event"] == "content_block_delta"
                   and e["data"]["delta"].get("type") == "text_delta")
    check(bool(text.strip()), "streamed text is non-empty")
    # indices must be contiguous from 0 in open order
    idx = [e["data"]["index"] for e in evs if e["event"] == "content_block_start"]
    check(idx == list(range(len(idx))), f"block indices are 0..N-1 (got {idx})")


def anthropic_tool_replay(c: httpx.Client, model: str):
    print("[anthropic] tool_use -> tool_result replay")
    r = c.post("/v1/messages", json={
        "model": model, "max_tokens": 96, "temperature": 0,
        "tools": [WEATHER_TOOL_ANTHROPIC],
        "tool_choice": {"type": "tool", "name": "get_weather"},
        "messages": [{"role": "user", "content": "What is the weather in Paris?"}]})
    check(r.status_code == 200, f"HTTP 200 (got {r.status_code}: {r.text[:200]})")
    if r.status_code != 200:
        return
    first = r.json()
    record("anthropic_tool_use.json", first)
    uses = [b for b in first.get("content") or [] if b.get("type") == "tool_use"]
    if not check(bool(uses), "a tool_use block came back"):
        return
    use = uses[0]
    check(use.get("name") == "get_weather",
          f"forced tool name honored (got {use.get('name')})")
    check(isinstance(use.get("input"), dict), "tool_use input is a JSON object")
    check(first.get("stop_reason") == "tool_use",
          f"stop_reason is tool_use (got {first.get('stop_reason')})")

    r2 = c.post("/v1/messages", json={
        "model": model, "max_tokens": 96, "temperature": 0,
        "tools": [WEATHER_TOOL_ANTHROPIC],
        "messages": [
            {"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": first["content"]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": use["id"],
                 "content": "18 degrees Celsius and clear."}]},
        ]})
    check(r2.status_code == 200,
          f"replay HTTP 200 (got {r2.status_code}: {r2.text[:200]})")
    if r2.status_code != 200:
        return
    second = r2.json()
    record("anthropic_tool_result.json", second)
    text = "".join(b.get("text", "") for b in second.get("content") or []
                   if b.get("type") == "text")
    check(bool(text.strip()), "second turn produced assistant text")
    check(second.get("usage", {}).get("input_tokens", 0)
          > first.get("usage", {}).get("input_tokens", 0),
          "replayed prompt is longer than the first")


def anthropic_count_tokens(c: httpx.Client, model: str):
    print("[anthropic] count_tokens")
    body = {"model": model,
            "messages": [{"role": "user", "content": "Hello there, tokenizer."}]}
    r = c.post("/v1/messages/count_tokens", json=body)
    check(r.status_code == 200, f"HTTP 200 (got {r.status_code})")
    if r.status_code != 200:
        return
    got = r.json()
    record("anthropic_count_tokens.json", got)
    n = got.get("input_tokens")
    check(isinstance(n, int) and n > 0, f"input_tokens is a positive int ({n})")
    long_body = dict(body, messages=[{"role": "user",
                                      "content": "Hello there, tokenizer. " * 20}])
    r2 = c.post("/v1/messages/count_tokens", json=long_body)
    check(r2.status_code == 200 and r2.json().get("input_tokens", 0) > n,
          "a longer message counts more tokens")


def anthropic_reasoning(c: httpx.Client, model: str):
    """Qwen emits <think> blocks; the adapter must surface them as `thinking`
    content rather than leaking the raw tags into the text block."""
    print("[anthropic] reasoning separation")
    r = c.post("/v1/messages", json={
        "model": model, "max_tokens": 256, "temperature": 0,
        "messages": [{"role": "user",
                      "content": "Think step by step, then answer: what is 17 + 25?"}]})
    if not check(r.status_code == 200, f"HTTP 200 (got {r.status_code})"):
        return
    body = r.json()
    record("anthropic_reasoning.json", body)
    texts = [b.get("text", "") for b in body.get("content") or []
             if b.get("type") == "text"]
    thinks = [b for b in body.get("content") or [] if b.get("type") == "thinking"]
    check(all("<think>" not in t and "</think>" not in t for t in texts),
          "no raw <think> tags leak into text blocks")
    if thinks:
        check(all("thinking" in b and "signature" in b for b in thinks),
              "thinking blocks carry thinking+signature keys")
    else:
        print("  note: model produced no reasoning block for this prompt")


# --------------------------------------------------------------------- main --
def wait_for_health(base_url: str, timeout_s: float, proc=None) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            print(f"server exited early with code {proc.returncode}")
            return False
        try:
            r = httpx.get(base_url + "/health", timeout=5)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def main():
    global FIXTURES
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--q8", action="store_true")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--spawn", action="store_true",
                    help="start (and stop) a server for the run")
    ap.add_argument("--startup-timeout", type=float, default=900)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--fixtures", default=str(ROOT / "tests" / "fixtures" / "live"))
    ap.add_argument("--no-fixtures", action="store_true")
    args = ap.parse_args()
    FIXTURES = None if args.no_fixtures else Path(args.fixtures)

    proc = None
    if args.spawn:
        port = int(args.base_url.rsplit(":", 1)[1].rstrip("/"))
        cmd = [sys.executable, "-m", "serve.server", "--model", args.model,
               "--gpus", str(args.gpus), "--port", str(port),
               "--max-seq", str(args.max_seq)]
        if args.q8:
            cmd.append("--q8")
        if args.mtp:
            cmd.append("--mtp")
        print("spawning:", " ".join(cmd))
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL,
                                stderr=subprocess.STDOUT,
                                start_new_session=True)
    try:
        if not wait_for_health(args.base_url, args.startup_timeout, proc):
            print(f"no healthy server at {args.base_url}")
            return 2
        print(f"server is healthy at {args.base_url}\n")
        with httpx.Client(base_url=args.base_url, timeout=args.timeout) as c:
            model = args.model
            responses_nonstream(c, model)
            responses_stream(c, model)
            responses_tools_and_chain(c, model)
            responses_guided_json(c, model)
            responses_disconnect(c, model)
            anthropic_nonstream(c, model)
            anthropic_stream(c, model)
            anthropic_tool_replay(c, model)
            anthropic_count_tokens(c, model)
            anthropic_reasoning(c, model)
    finally:
        if proc is not None and proc.poll() is None:
            # SIGTERM, never SIGKILL: a hard-killed 2-GPU process wedges the
            # next Level-Zero context creation on this box.
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                print("server did not exit within 120s of SIGTERM")

    print(f"\n{checks - failures}/{checks} live API checks passed")
    if FIXTURES is not None:
        print(f"wire fixtures in {FIXTURES}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
