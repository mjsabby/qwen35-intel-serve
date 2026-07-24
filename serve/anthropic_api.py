"""Anthropic Messages API (/v1/messages) adapter over the OpenAI-chat core.

Claude-style clients (Anthropic SDKs, Claude Code via ANTHROPIC_BASE_URL, agent
frontends in "Anthropic Messages" mode) speak this protocol. The adapter is pure
translation, no generation logic of its own: Anthropic messages/tools/tool_choice
become the OpenAI chat shape the Qwen template consumes verbatim, and the
engine's text + parsed Qwen tool-call markup become Anthropic
content blocks (text / tool_use) with the matching stop_reason. Streaming
re-frames the shared _chat_stream_events deltas as Anthropic's typed SSE events
(message_start / content_block_* / message_delta / message_stop).

Fidelity notes: tool_result image blocks are flattened to text (the tool role
carries text only); a stop_sequences hit reports stop_reason "end_turn" (the
generate loop does not distinguish stop-string from EOS)."""
from __future__ import annotations

import json

from .thinking import split_thinking
from .tool_call import parse_tool_calls, strip_tool_calls

_STOP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}
# server tools (web_search_*, bash_*, ...) can't be executed here; only custom
# function-shaped tools are rendered
_CUSTOM_TOOL_TYPES = (None, "custom", "tool", "function")


def _flat_text(content) -> str:
    """system/tool_result content: a string, or a list of blocks -> text only."""
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text") or "" for b in content or []
                     if isinstance(b, dict) and b.get("type") == "text")


def _image_part(block) -> dict:
    """Anthropic image block -> the OpenAI image_url part extract_media eats."""
    src = block.get("source") or {}
    if src.get("type") == "base64":
        url = f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
    else:
        url = src.get("url", "")
    return {"type": "image_url", "image_url": {"url": url}}


def to_chat(body: dict):
    """(messages, tools, tool_choice) in OpenAI chat shape.

    tool_use blocks fold into the assistant message's tool_calls; each
    tool_result becomes its own role:"tool" message (emitted before any sibling
    text/image blocks, which stay a user turn). thinking blocks are dropped."""
    msgs = []
    if body.get("system"):
        msgs.append({"role": "system", "content": _flat_text(body["system"])})
    for m in body.get("messages") or []:
        role, c = m.get("role"), m.get("content")
        if isinstance(c, str):
            msgs.append({"role": role, "content": c})
            continue
        if role == "assistant":
            texts, calls, thoughts = [], [], []
            for b in c or []:
                t = b.get("type")
                if t == "text":
                    texts.append(b.get("text") or "")
                elif t == "thinking":
                    thoughts.append(b.get("thinking") or "")
                elif t == "tool_use":
                    calls.append({"id": b.get("id") or "call_0", "type": "function",
                                  "function": {"name": b.get("name"),
                                               "arguments": json.dumps(b.get("input") or {})}})
            out = {"role": "assistant", "content": "\n".join(texts) or None}
            if calls:
                out["tool_calls"] = calls
            if thoughts:  # what the template re-renders under preserve_thinking
                out["reasoning_content"] = "\n".join(t for t in thoughts if t)
            if out["content"] is not None or calls:
                msgs.append(out)
        else:
            parts, tool_msgs = [], []
            for b in c or []:
                t = b.get("type")
                if t == "tool_result":
                    txt = _flat_text(b.get("content"))
                    tool_msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id"),
                                      "content": ("Error: " + txt) if b.get("is_error") else txt})
                elif t == "text":
                    parts.append({"type": "text", "text": b.get("text") or ""})
                elif t == "image":
                    parts.append(_image_part(b))
            msgs.extend(tool_msgs)
            if parts:
                msgs.append({"role": role, "content":
                             parts if any(p["type"] != "text" for p in parts)
                             else "\n".join(p["text"] for p in parts)})
    tools = [{"type": "function",
              "function": {"name": t.get("name"), "description": t.get("description") or "",
                           "parameters": t.get("input_schema") or {}}}
             for t in body.get("tools") or []
             if t.get("name") and t.get("type") in _CUSTOM_TOOL_TYPES]
    tc = body.get("tool_choice") or {}
    typ = tc.get("type") if isinstance(tc, dict) else tc
    if typ == "any":
        choice = "required"
    elif typ == "none":
        choice = "none"
    elif typ == "tool":
        choice = {"type": "function", "function": {"name": tc.get("name")}}
    else:  # "auto" / absent
        choice = "auto" if tools else None
    return msgs, (tools or None), choice


def chat_body(body: dict, tools, tool_choice) -> dict:
    """OpenAI-chat request dict so _gen_params can be reused unchanged: the
    sampling knobs share names across the two APIs; stop_sequences -> stop."""
    out = {k: body[k] for k in ("temperature", "top_p", "top_k", "max_tokens", "seed")
           if body.get(k) is not None}
    if body.get("stop_sequences"):
        out["stop"] = body["stop_sequences"]
    if tools:
        out["tools"] = tools
    if tool_choice is not None:
        out["tool_choice"] = tool_choice
    if body.get("stream"):
        out["stream"] = True
    return out


def make_response(rid: str, model: str, done: dict, parse_tools: bool,
                  thinking_open: bool = False) -> dict:
    """Non-streaming Messages response: thinking/text/tool_use blocks."""
    reasoning, text = split_thinking(done.get("text") or "", thinking_open)
    calls = parse_tool_calls(text) if parse_tools else []
    shown = strip_tool_calls(text) if calls else text
    content = [{"type": "thinking", "thinking": reasoning, "signature": ""}] if reasoning else []
    if shown:
        content.append({"type": "text", "text": shown})
    for c in calls:
        content.append({"type": "tool_use", "id": c["id"], "name": c["function"]["name"],
                        "input": json.loads(c["function"]["arguments"])})
    u = done.get("usage") or {}
    usage = {"input_tokens": u.get("prompt_tokens", 0),
             "output_tokens": u.get("completion_tokens", 0)}
    if u.get("prompt_tokens_reused"):
        usage["cache_read_input_tokens"] = u["prompt_tokens_reused"]
    for k in ("ttft_s", "prefill_tok_s", "decode_tok_s", "spec_accept_rate"):  # oracle extras; SDKs ignore
        if u.get(k) is not None:
            usage[k] = u[k]
    return {"id": rid, "type": "message", "role": "assistant", "model": model,
            "content": content,
            "stop_reason": "tool_use" if calls else _STOP.get(done.get("finish_reason"), "end_turn"),
            "stop_sequence": None, "usage": usage}


def error(msg: str, typ: str = "invalid_request_error") -> dict:
    return {"type": "error", "error": {"type": typ, "message": msg}}


class SSE:
    """Frame _chat_stream_events output as Anthropic streaming events.

    Content-block indices follow the final content list: one lazily-opened text
    block, then one tool_use block per parsed call (its input arrives as a
    single input_json_delta — legal per protocol, partial_json chunks join)."""

    def __init__(self, rid: str, model: str, input_tokens: int):
        self.rid, self.model, self.it = rid, model, input_tokens
        self.i = 0               # next content-block index
        self.text_open = False
        self.think_open = False
        self.stop = "end_turn"

    @staticmethod
    def _ev(typ: str, data: dict) -> str:
        return f"event: {typ}\ndata: {json.dumps({'type': typ, **data})}\n\n"

    def start(self):
        yield self._ev("message_start", {"message": {
            "id": self.rid, "type": "message", "role": "assistant", "model": self.model,
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": self.it, "output_tokens": 0}}})

    def _close_text(self):
        if self.text_open:
            yield self._ev("content_block_stop", {"index": self.i})
            self.i += 1
            self.text_open = False

    def _close_think(self):
        if self.think_open:
            # a signature_delta always precedes the stop on real thinking blocks
            yield self._ev("content_block_delta",
                           {"index": self.i,
                            "delta": {"type": "signature_delta", "signature": ""}})
            yield self._ev("content_block_stop", {"index": self.i})
            self.i += 1
            self.think_open = False

    def delta(self, val: dict):
        val.pop("_logprobs", None)  # chat-only wire detail
        if val.get("reasoning"):
            if not self.think_open:
                yield self._ev("content_block_start",
                               {"index": self.i, "content_block":
                                {"type": "thinking", "thinking": "", "signature": ""}})
                self.think_open = True
            yield self._ev("content_block_delta",
                           {"index": self.i,
                            "delta": {"type": "thinking_delta", "thinking": val["reasoning"]}})
        if val.get("content"):
            yield from self._close_think()
            if not self.text_open:
                yield self._ev("content_block_start",
                               {"index": self.i, "content_block": {"type": "text", "text": ""}})
                self.text_open = True
            yield self._ev("content_block_delta",
                           {"index": self.i,
                            "delta": {"type": "text_delta", "text": val["content"]}})
        for c in val.get("tool_calls") or []:
            yield from self._close_think()
            yield from self._close_text()
            f = c["function"]
            yield self._ev("content_block_start",
                           {"index": self.i, "content_block":
                            {"type": "tool_use", "id": c["id"], "name": f["name"], "input": {}}})
            yield self._ev("content_block_delta",
                           {"index": self.i,
                            "delta": {"type": "input_json_delta", "partial_json": f["arguments"]}})
            yield self._ev("content_block_stop", {"index": self.i})
            self.i += 1

    def finish(self, reason: str):
        self.stop = _STOP.get(reason, "end_turn")
        return ()

    def end(self, done):
        yield from self._close_think()
        yield from self._close_text()
        out = (done.get("usage") or {}).get("completion_tokens", 0) if done else 0
        yield self._ev("message_delta", {"delta": {"stop_reason": self.stop,
                                                   "stop_sequence": None},
                                         "usage": {"output_tokens": out}})
        yield self._ev("message_stop", {})

    def tail(self):
        return ()

    def error(self, msg: str):
        """Mid-stream failure: Anthropic has a first-class error event, so a
        client sees a typed error rather than a truncated message."""
        yield self._ev("error", {"error": {"type": "api_error", "message": msg}})
