"""OpenAI Responses API (/v1/responses) adapter over the OpenAI-chat core.

Codex-style clients speak an item model instead of chat messages: `input` is a
string or a list of items (message / function_call / function_call_output /
reasoning), tools are FLAT ({"type":"function","name",...} — not nested under
"function"), and streaming uses typed response.* events. This module converts
items to the chat shape the Qwen template consumes, and frames the shared
_chat_stream_events deltas as the Responses event sequence (response.created ->
output_item.added -> output_text.delta / function_call_arguments.delta ->
output_item.done -> response.completed; no data:[DONE] sentinel).

Statefulness: the server keeps a small in-memory map of response id -> item
list so `previous_response_id` chaining works (single-process, capped; ids do
not survive a restart). item_reference items are dropped; reasoning items are
carried so `preserve_thinking` can re-render prior thinking."""
from __future__ import annotations

import json

from .thinking import split_thinking
from .tool_call import parse_tool_calls, strip_tool_calls


def normalize_input(body: dict) -> list:
    """`input` (string or item list) -> plain item list. Bare {role, content}
    dicts (Codex shorthand) become message items; unknown item types drop."""
    inp = body.get("input")
    if inp is None:
        return []
    if isinstance(inp, str):
        return [{"type": "message", "role": "user", "content": inp}]
    out = []
    for it in inp:
        if not isinstance(it, dict):
            continue
        t = it.get("type")
        if t is None and it.get("role"):
            out.append({"type": "message", **it})
        elif t in ("message", "function_call", "function_call_output", "reasoning"):
            out.append(it)
    return out


def _part_text(parts) -> str:
    return "\n".join(p.get("text") or "" for p in parts or []
                     if isinstance(p, dict) and
                     p.get("type") in ("input_text", "output_text", "text", "summary_text"))


def items_to_chat(items: list) -> list:
    """Responses items -> OpenAI chat messages (media as image_url parts so
    extract_media handles them; role "developer" -> "system").

    A `reasoning` item describes the assistant turn that FOLLOWS it, so it is
    held and attached as `reasoning_content` to the next assistant message —
    which is what the template re-renders under `preserve_thinking`."""
    msgs = []
    pending_reason = None

    def _attach(m):
        nonlocal pending_reason
        if pending_reason:
            m["reasoning_content"] = pending_reason
            pending_reason = None
        return m

    for it in items:
        t = it.get("type")
        if t == "message":
            role = "system" if it.get("role") == "developer" else it.get("role")
            c = it.get("content")
            if isinstance(c, str):
                msgs.append({"role": role, "content": c})
                continue
            parts = []
            for p in c or []:
                pt = p.get("type")
                if pt in ("input_text", "output_text", "text", "summary_text"):
                    parts.append({"type": "text", "text": p.get("text") or ""})
                elif pt == "input_image":
                    u = p.get("image_url")
                    u = u.get("url") if isinstance(u, dict) else u
                    if u:
                        parts.append({"type": "image_url", "image_url": {"url": u}})
                elif pt == "input_video":
                    u = p.get("video_url")
                    u = u.get("url") if isinstance(u, dict) else u
                    if u:
                        parts.append({"type": "video_url",
                                      "video_url": {"url": u}})
            if parts:
                m = {"role": role, "content":
                     parts if any(p["type"] != "text" for p in parts)
                     else "\n".join(p["text"] for p in parts)}
                msgs.append(_attach(m) if role == "assistant" else m)
        elif t == "reasoning":
            pending_reason = (_part_text(it.get("content"))
                              or _part_text(it.get("summary")) or None)
        elif t == "function_call":
            msgs.append(_attach({"role": "assistant", "content": None, "tool_calls": [
                {"id": it.get("call_id") or it.get("id") or "call_0", "type": "function",
                 "function": {"name": it.get("name"),
                              "arguments": it.get("arguments") or "{}"}}]}))
        elif t == "function_call_output":
            o = it.get("output")
            msgs.append({"role": "tool", "tool_call_id": it.get("call_id"),
                         "content": o if isinstance(o, str) else _part_text(o)})
    return msgs


def convert_tools(tools):
    """Flat Responses tool specs -> nested chat shape; hosted tool types
    (web_search, ...) can't be executed here and are dropped."""
    out = []
    for t in tools or []:
        if t.get("type") != "function":
            continue
        f = t.get("function") or t  # tolerate an already-nested spec
        if f.get("name"):
            out.append({"type": "function",
                        "function": {"name": f["name"], "description": f.get("description") or "",
                                     "parameters": f.get("parameters") or {}}})
    return out or None


def convert_tool_choice(tc):
    if isinstance(tc, dict):
        if tc.get("type") == "function":
            name = tc.get("name") or (tc.get("function") or {}).get("name")
            return {"type": "function", "function": {"name": name}}
        return None  # hosted-tool choices have no equivalent
    return tc  # "auto" / "none" / "required" / None


def _response_format(body: dict):
    """text.format -> the chat response_format make_grammar/_inject consume."""
    fmt = (body.get("text") or {}).get("format") or {}
    t = fmt.get("type")
    if t == "json_object":
        return {"type": "json_object"}
    if t == "json_schema":
        return {"type": "json_schema",
                "json_schema": {"name": fmt.get("name"), "schema": fmt.get("schema") or {}}}
    return None


def chat_body(body: dict, tools, tool_choice) -> dict:
    out = {k: body[k] for k in ("temperature", "top_p", "seed") if body.get(k) is not None}
    if body.get("max_output_tokens"):
        out["max_tokens"] = body["max_output_tokens"]
    rf = _response_format(body)
    if rf:
        out["response_format"] = rf
    if tools:
        out["tools"] = tools
    if tool_choice is not None:
        out["tool_choice"] = tool_choice
    if body.get("stream"):
        out["stream"] = True
    return out


def _usage(u: dict) -> dict:
    reused = u.get("prompt_tokens_reused") or 0
    out = {"input_tokens": u.get("prompt_tokens", 0),
           # our prefix cache: reused tokens were read, the rest were written
           "input_tokens_details": {"cached_tokens": reused,
                                    "cache_write_tokens":
                                        max(0, u.get("prompt_tokens", 0) - reused)},
           "output_tokens": u.get("completion_tokens", 0),
           "output_tokens_details": {"reasoning_tokens": 0},
           "total_tokens": u.get("total_tokens", 0)}
    for k in ("ttft_s", "prefill_tok_s", "decode_tok_s", "spec_accept_rate"):  # oracle extras; SDKs ignore
        if u.get(k) is not None:
            out[k] = u[k]
    return out


def _envelope(rid, created, model, body, output, usage, status, incomplete=None) -> dict:
    """Response object with the fields openai-python's Response model requires."""
    return {"id": rid, "object": "response", "created_at": created, "status": status,
            "incomplete_details": incomplete, "error": None, "model": model,
            "output": output, "usage": usage,
            "instructions": body.get("instructions"),
            "metadata": body.get("metadata") or {},
            "parallel_tool_calls": body.get("parallel_tool_calls", True),
            "previous_response_id": body.get("previous_response_id"),
            "temperature": body.get("temperature"), "top_p": body.get("top_p"),
            "max_output_tokens": body.get("max_output_tokens"),
            "tool_choice": body.get("tool_choice") or "auto",
            "tools": body.get("tools") or [],
            "text": body.get("text") or {"format": {"type": "text"}}}


def _reasoning_item(rid: str, text: str) -> dict:
    return {"type": "reasoning", "id": "rs_" + rid.split("_", 1)[1], "summary": [],
            "content": [{"type": "reasoning_text", "text": text}]}


def _output_items(rid: str, shown: str, calls: list, reasoning: str = "") -> list:
    """reasoning + message + function_call output items. Item ids derive from
    rid/call ids so the streamed output_item events and the envelope agree."""
    out = []
    if reasoning:
        out.append(_reasoning_item(rid, reasoning))
    if shown:
        out.append({"type": "message", "id": "msg_" + rid.split("_", 1)[1],
                    "status": "completed", "role": "assistant",
                    "content": [{"type": "output_text", "text": shown, "annotations": []}]})
    for c in calls:
        out.append({"type": "function_call", "id": "fc_" + c["id"][5:], "call_id": c["id"],
                    "name": c["function"]["name"], "arguments": c["function"]["arguments"],
                    "status": "completed"})
    return out


def make_response(rid, created, model, body, done, parse_tools, thinking_open=False):
    """Non-streaming response. Returns (envelope, output_items); output items
    are also what the chaining store appends (they round-trip as input items)."""
    reasoning, text = split_thinking(done.get("text") or "", thinking_open)
    calls = parse_tool_calls(text) if parse_tools else []
    shown = strip_tool_calls(text) if calls else text
    output = _output_items(rid, shown, calls, reasoning)
    incomplete = done.get("finish_reason") == "length"
    usage = _usage(done.get("usage") or {})
    env = _envelope(rid, created, model, body, output, usage,
                    "incomplete" if incomplete else "completed",
                    {"reason": "max_output_tokens"} if incomplete else None)
    return env, output


class SSE:
    """Frame _chat_stream_events output as Responses streaming events.

    Accumulates the streamed text/calls itself so the items in output_item.*
    events and the response.completed envelope are byte-identical (re-parsing
    in end() would mint fresh call ids)."""

    def __init__(self, rid, created, model, body, on_done=None):
        self.rid, self.created, self.model, self.body = rid, created, model, body
        self.on_done = on_done   # (envelope, output_items) -> None; feeds the chain store
        self.seq = 0
        self.out_idx = 0
        self.text_open = False
        self.think_open = False
        self.text: list[str] = []
        self.reason: list[str] = []
        self.items: list[dict] = []
        self.fin = "stop"
        self.msg_id = "msg_" + rid.split("_", 1)[1]
        self.rs_id = "rs_" + rid.split("_", 1)[1]

    def _ev(self, typ: str, data: dict) -> str:
        self.seq += 1
        return (f"event: {typ}\n"
                f"data: {json.dumps({'type': typ, 'sequence_number': self.seq, **data})}\n\n")

    def start(self):
        env = _envelope(self.rid, self.created, self.model, self.body, [], None, "in_progress")
        yield self._ev("response.created", {"response": env})
        yield self._ev("response.in_progress", {"response": env})

    def _close_text(self):
        if self.text_open:
            t = "".join(self.text)
            item = {"type": "message", "id": self.msg_id, "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": t, "annotations": []}]}
            yield self._ev("response.output_text.done",
                           {"item_id": self.msg_id, "output_index": self.out_idx,
                            "content_index": 0, "text": t, "logprobs": []})
            yield self._ev("response.content_part.done",
                           {"item_id": self.msg_id, "output_index": self.out_idx,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": t, "annotations": []}})
            yield self._ev("response.output_item.done",
                           {"output_index": self.out_idx, "item": item})
            self.items.append(item)
            self.out_idx += 1
            self.text_open = False

    def _close_think(self):
        if self.think_open:
            t = "".join(self.reason)
            item = _reasoning_item(self.rid, t)
            yield self._ev("response.reasoning_text.done",
                           {"item_id": self.rs_id, "output_index": self.out_idx,
                            "content_index": 0, "text": t})
            yield self._ev("response.output_item.done",
                           {"output_index": self.out_idx, "item": item})
            self.items.append(item)
            self.out_idx += 1
            self.think_open = False

    def delta(self, val: dict):
        val.pop("_logprobs", None)  # chat-only wire detail
        r = val.get("reasoning")
        if r:
            if not self.think_open:
                yield self._ev("response.output_item.added",
                               {"output_index": self.out_idx,
                                "item": {"type": "reasoning", "id": self.rs_id,
                                         "summary": [], "content": []}})
                self.think_open = True
            self.reason.append(r)
            yield self._ev("response.reasoning_text.delta",
                           {"item_id": self.rs_id, "output_index": self.out_idx,
                            "content_index": 0, "delta": r})
        c = val.get("content")
        if c:
            yield from self._close_think()
            if not self.text_open:
                yield self._ev("response.output_item.added",
                               {"output_index": self.out_idx,
                                "item": {"type": "message", "id": self.msg_id,
                                         "status": "in_progress", "role": "assistant",
                                         "content": []}})
                yield self._ev("response.content_part.added",
                               {"item_id": self.msg_id, "output_index": self.out_idx,
                                "content_index": 0,
                                "part": {"type": "output_text", "text": "", "annotations": []}})
                self.text_open = True
            self.text.append(c)
            yield self._ev("response.output_text.delta",
                           {"item_id": self.msg_id, "output_index": self.out_idx,
                            "content_index": 0, "delta": c, "logprobs": []})
        for call in val.get("tool_calls") or []:
            yield from self._close_think()
            yield from self._close_text()
            f = call["function"]
            fid = "fc_" + call["id"][5:]
            item = {"type": "function_call", "id": fid, "call_id": call["id"],
                    "name": f["name"], "arguments": f["arguments"], "status": "completed"}
            yield self._ev("response.output_item.added",
                           {"output_index": self.out_idx,
                            "item": {**item, "arguments": "", "status": "in_progress"}})
            yield self._ev("response.function_call_arguments.delta",
                           {"item_id": fid, "output_index": self.out_idx,
                            "delta": f["arguments"]})
            yield self._ev("response.function_call_arguments.done",
                           {"item_id": fid, "output_index": self.out_idx,
                            "name": f["name"], "arguments": f["arguments"]})
            yield self._ev("response.output_item.done",
                           {"output_index": self.out_idx, "item": item})
            self.items.append(item)
            self.out_idx += 1

    def finish(self, reason: str):
        self.fin = reason
        return ()

    def end(self, done):
        yield from self._close_think()
        yield from self._close_text()
        incomplete = self.fin == "length"
        env = _envelope(self.rid, self.created, self.model, self.body, self.items,
                        _usage((done or {}).get("usage") or {}),
                        "incomplete" if incomplete else "completed",
                        {"reason": "max_output_tokens"} if incomplete else None)
        if self.on_done:
            self.on_done(env, self.items)
        yield self._ev("response.incomplete" if incomplete else "response.completed",
                       {"response": env})

    def tail(self):
        return ()

    def error(self, msg: str):
        """Mid-stream failure: emit `error`, then a response.failed envelope so
        a client tracking response state sees it reach a terminal status."""
        yield self._ev("error", {"code": "server_error", "message": msg, "param": None})
        env = _envelope(self.rid, self.created, self.model, self.body, self.items,
                        None, "failed")
        env["error"] = {"code": "server_error", "message": msg}
        yield self._ev("response.failed", {"response": env})
