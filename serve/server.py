"""Multi-protocol HTTP server (FastAPI + SSE).

  python -m serve.server --model Qwen/Qwen3.6-27B --q8 --port 8080

Endpoints — three protocols over one engine/template/tool-call core:
  OpenAI chat:  POST /v1/chat/completions, POST /v1/completions
  Responses:    POST /v1/responses            (Codex-style item model + chaining)
  Anthropic:    POST /v1/messages, POST /v1/messages/count_tokens
  plus GET /v1/models, GET /health, GET /metrics.
Single-user engine: generations serialize under one lock. CORS is enabled
(--cors-origins) so browser UIs can call it directly. Tools stream as
delta.tool_calls / input_json_delta / function_call_arguments.delta per
protocol; response_format json_object AND json_schema are supported
(constrained to valid JSON + the schema injected into the prompt).
Tool-call NAMES are grammar-forced to the declared tool set on plain AND
speculative paths (serve/tool_grammar.py; host-side mask, no device support;
--no-tool-name-forcing to disable).
Thinking depth is read from whichever spelling the client's SDK uses —
reasoning_effort, reasoning.effort, or Anthropic's thinking budget — and
forwarded to the template (Qwen3.8+); see request_reasoning.
--trace-dir (or ORACLE_TRACE_DIR) dumps per-request debug traces — client
body, rendered prompt, raw output, SSE frames — see serve/trace.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from . import anthropic_api, responses_api, thinking
from .chatlib import eos_ids, load_tokenizer, render
from .chat import apply_gpu_pin, build_args, make_engine, resolve_max_seq
from .engine import Engine
from .generate import GenParams, stream_generate
from .grammar import JsonGrammar, PieceTable, SchemaGrammar
from .sampler import SampleParams
from .tool_call import OPEN, parse_tool_calls, strip_tool_calls
from .tool_grammar import ToolNameTable
from .trace import Tracer

_lock = threading.Lock()


def _gen_params(body: dict, model: str, defaults: argparse.Namespace) -> GenParams:
    sp = SampleParams(
        temperature=float(body.get("temperature", defaults.temperature)),
        top_k=int(body.get("top_k", defaults.top_k)),
        top_p=float(body.get("top_p", defaults.top_p)),
        min_p=float(body.get("min_p", defaults.min_p)),
        repeat_penalty=float(body.get("repeat_penalty", defaults.repeat_penalty)),
        frequency_penalty=float(body.get("frequency_penalty", 0.0)),
        presence_penalty=float(body.get("presence_penalty", 0.0)),
        repeat_last_n=int(body.get("repeat_last_n", 64)),
        seed=body.get("seed"),
        logit_bias={int(k): float(v) for k, v in (body.get("logit_bias") or {}).items()},
        top_logprobs=int(body.get("top_logprobs") or 0) if body.get("logprobs") else 0,
    )
    stop = body.get("stop")
    stops = [stop] if isinstance(stop, str) else list(stop or [])
    mt = body.get("max_tokens") or body.get("max_completion_tokens") or 1024
    return GenParams(sampling=sp, max_tokens=int(mt), stop_ids=eos_ids(model),
                     stop_strings=stops)


def _wants_json(body: dict) -> bool:
    return (body.get("response_format") or {}).get("type") in ("json_object", "json_schema")


def _append_user_instruction(messages: list, instr: str) -> list:
    """Append `instr` to the last user turn (a new '\\n\\n'-joined text part for
    array content, else concatenated onto the string). Returns a NEW message list;
    the input is not mutated. If there is no user turn, appends one."""
    out = [dict(m) for m in messages]
    for m in reversed(out):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                m["content"] = c + [{"type": "text", "text": "\n\n" + instr}]
            else:
                m["content"] = (str(c) if c else "") + "\n\n" + instr
            return out
    out.append({"role": "user", "content": instr})
    return out


def _inject_json_schema(messages: list, body: dict) -> list:
    """For response_format json_schema, append the schema to the last user turn
    so the model targets it (generation is separately constrained to valid JSON)."""
    rf = body.get("response_format") or {}
    if rf.get("type") != "json_schema":
        return messages
    js = rf.get("json_schema") or {}
    schema = js.get("schema") or js.get("json_schema") or {}
    name = js.get("name")
    instr = ("Respond with a single JSON object" + (f" named '{name}'" if name else "") +
             " that strictly conforms to this JSON Schema:\n" + json.dumps(schema) +
             "\nOutput ONLY the JSON object — no prose, no markdown fences.")
    return _append_user_instruction(messages, instr)


class ToolShapeError(ValueError):
    """A request's tool_calls/tools can't be rendered (reported as 400)."""


def context_overflow(n_prompt: int, max_seq: int | None) -> str | None:
    """Message when a rendered prompt cannot fit, else None.

    Checked BEFORE the response starts. Once streaming has begun the status
    line is already sent, so an engine-level overflow surfaces as a broken
    stream plus an ASGI traceback instead of an error the client can read —
    and agent harnesses (Claude Code, SillyTavern) grow a conversation until
    exactly that happens. `>=` not `>`: a prompt filling the cache leaves no
    room to decode, which is an empty reply rather than a useful one."""
    if not max_seq or n_prompt < max_seq:
        return None
    return (f"prompt is {n_prompt} tokens but this server was started with "
            f"--max-seq {max_seq}, leaving no room to generate. Restart with a "
            f"larger --max-seq (up to the model's context limit) or send a "
            f"shorter conversation.")


def normalize_tool_calls(messages: list) -> list:
    """Deserialize `tool_calls[].function.arguments` from a JSON string to a dict.

    OpenAI (and our own tool-call parser and protocol adapters) transports
    arguments as a JSON *string*. Qwen's template iterates a mapping to emit
    one ``<parameter=name>`` element per argument, so the wire string must be
    deserialized at this boundary.

    Fixing it here rather than forking the template keeps `render()`
    byte-exact with transformers: the template's demand is correct, the string
    is our side's wire encoding, so the boundary is where it gets undone.
    Returns a NEW list; the input is not mutated."""
    out = []
    for m in messages:
        calls = m.get("tool_calls") if isinstance(m, dict) else None
        if not calls:
            out.append(m)
            continue
        new_calls = []
        for c in calls:
            fn = (c or {}).get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                text = args.strip()
                try:
                    args = json.loads(text) if text else {}
                except ValueError as e:
                    raise ToolShapeError(
                        f"tool_calls[].function.arguments for '{fn.get('name')}' is not "
                        f"valid JSON ({e}); send a JSON object or an object literal") from e
            if args is None:
                args = {}
            if not isinstance(args, dict):
                raise ToolShapeError(
                    f"tool_calls[].function.arguments for '{fn.get('name')}' must be a "
                    f"JSON object, got {type(args).__name__}")
            new_calls.append({**c, "function": {**fn, "arguments": args}})
        out.append({**m, "tool_calls": new_calls})
    return out


_JSON_TYPE = {str: "string", bool: "boolean", int: "integer",
              float: "number", list: "array", dict: "object"}


def _infer_type(schema: dict) -> str:
    """A concrete JSON-Schema type for a property that declares none."""
    for key in ("anyOf", "oneOf", "allOf"):
        for branch in schema.get(key) or []:
            if isinstance(branch, dict) and branch.get("type") not in (None, "null"):
                t = branch["type"]
                return t[0] if isinstance(t, list) else t
    for key in ("enum", "const"):
        vals = schema.get(key)
        for v in (vals if isinstance(vals, list) else [vals]):
            if v is not None:
                return _JSON_TYPE.get(type(v), "string")
    if isinstance(schema.get("properties"), dict):
        return "object"
    if schema.get("items") is not None:
        return "array"
    return "string"


def _fix_properties(props: dict) -> dict:
    out = {}
    for name, s in (props or {}).items():
        if not isinstance(s, dict):
            out[name] = s
            continue
        s = dict(s)
        t = s.get("type")
        if isinstance(t, list):  # ["string","null"] union -> the non-null member
            t = next((x for x in t if x != "null"), None)
            s["type"] = t
            s.setdefault("nullable", True)
        if not t:
            s["type"] = _infer_type(s)
        if isinstance(s.get("properties"), dict):
            s["properties"] = _fix_properties(s["properties"])
        items = s.get("items")
        if isinstance(items, dict) and isinstance(items.get("properties"), dict):
            s["items"] = {**items, "properties": _fix_properties(items["properties"])}
        out[name] = s
    return out


def sanitize_tools(tools):
    """Give underspecified JSON-Schema nodes a concrete type.

    Qwen serializes the tool schema as JSON, so malformed schemas do not break
    template syntax. Supplying inferred types still materially improves small
    models' parameter selection for common ``anyOf``/enum/bare-properties
    schemas. The transformation is non-mutating.
    """
    if not tools:
        return tools
    out = []
    for t in tools:
        fn = (t or {}).get("function")
        params = fn.get("parameters") if isinstance(fn, dict) else None
        if not isinstance(params, dict):
            out.append(t)
            continue
        params = dict(params)
        if isinstance(params.get("properties"), dict):
            params["properties"] = _fix_properties(params["properties"])
        if not params.get("type"):
            params["type"] = "object"
        out.append({**t, "function": {**fn, "parameters": params}})
    return out


#: Thinking is ON by default: it materially helps coding/agentic work, and
#: `preserve_thinking` is what stops multi-step tool arguments degrading across
#: turns. Reasoning never reaches `content` — it is split out into each
#: protocol's reasoning field — so a chat/RP client that ignores that field
#: sees exactly what it saw before, just after a slower first token. Turn the
#: pair off per request with `chat_template_kwargs`, or server-wide with
#: --no-thinking.
THINKING_DEFAULTS = {"enable_thinking": True, "preserve_thinking": True}

#: Qwen3.8 added `reasoning_effort` to the chat template. It selects an
#: injected instruction block and nothing else — no sampling or engine support
#: is involved, so the whole cost is prompt tokens. Templates that predate the
#: field (Qwen3.5/Qwen3.6) ignore the kwarg and render identically, so it is
#: safe to forward across the whole checkpoint matrix.
REASONING_EFFORTS = ("xhigh", "medium", "low")
#: Stock OpenAI clients only know low/medium/high, newer ones also
#: minimal/none, and `high` is NOT one of Qwen's levels. Map that enum onto
#: Qwen's ladder so an unmodified SDK — or a Copilot/Azure front end reusing
#: it — does not eat a 400 for saying the ordinary thing.
REASONING_ALIASES = {"high": "xhigh", "minimal": "low", "none": "low"}


def normalize_reasoning_effort(value):
    """Qwen's levels plus the OpenAI enum; None means "client said nothing"."""
    if value is None:
        return None
    v = REASONING_ALIASES.get(str(value).strip().lower(), str(value).strip().lower())
    if v not in REASONING_EFFORTS:
        raise ValueError(
            f"unsupported reasoning_effort {value!r} — expected one of "
            f"{', '.join(REASONING_EFFORTS)} (or the OpenAI aliases "
            f"{', '.join(sorted(REASONING_ALIASES))})")
    return v


def _effort_arg(value):
    """--reasoning-effort accepts exactly what the wire does, same message."""
    try:
        return normalize_reasoning_effort(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def request_reasoning(body: dict) -> dict:
    """Reasoning controls out of whichever protocol the client happens to speak.

      OpenAI chat completions   reasoning_effort: "low"
      OpenAI Responses          reasoning: {"effort": "low"}
      Anthropic Messages        thinking: {"type": "enabled",
                                           "budget_tokens": 8192}

    All three land on the same template kwarg. Anthropic has no effort ladder,
    so its token budget is bucketed onto ours; `type: "disabled"` is the only
    way an Anthropic client can ask for no thinking at all, so it maps to the
    `--no-thinking` pair rather than to a level.
    """
    out: dict = {}
    effort = body.get("reasoning_effort")
    reasoning = body.get("reasoning")
    if effort is None and isinstance(reasoning, dict):
        effort = reasoning.get("effort")
    thinking_req = body.get("thinking")
    if isinstance(thinking_req, dict):
        if thinking_req.get("type") == "disabled":
            out["enable_thinking"] = False
            out["preserve_thinking"] = False
        elif effort is None:
            budget = thinking_req.get("budget_tokens")
            if isinstance(budget, int):
                out["enable_thinking"] = True
                effort = ("low" if budget < 4096 else
                          "medium" if budget < 16384 else "xhigh")
    effort = normalize_reasoning_effort(effort)
    if effort is not None:
        out["reasoning_effort"] = effort
    return out


def template_kwargs(body: dict, defaults) -> dict:
    """`chat_template_kwargs` (the vLLM/SGLang convention) merged over the
    server defaults. The Qwen template accepts `enable_thinking` /
    `preserve_thinking` / `reasoning_effort`, so switching them on needs
    forwarding, not a fork. Each protocol's native reasoning field is read too
    (see `request_reasoning`); an explicit `chat_template_kwargs` still wins,
    since it names the template contract directly."""
    kw = dict(THINKING_DEFAULTS)
    kw.update(getattr(defaults, "chat_template_kwargs", None) or {})
    kw.update(request_reasoning(body))
    req = body.get("chat_template_kwargs")
    if isinstance(req, dict):
        kw.update(req)
    return kw


def resolve_tool_choice(tools, tool_choice):
    """Map OpenAI `tool_choice` to (render_tools, parse_tools, instruction,
    force_name, require).

      None / "auto"           -> render + parse, no instruction (model decides)
      "none"                  -> render nothing, parse nothing (plain text)
      "required"              -> render + parse + "must call one" + require
      {type:function,func:{name}} / "<name>"
                              -> render + parse + "must call <name>" + force_name + require

    `force_name` names the single tool a forced choice demands (the FSM makes
    ``<function=<that name>>`` the only emittable call); `require` marks that a call
    MUST happen (required OR forced) — the FSM's preamble then reasons, then
    clamps the tool-call opener, so both are grammar-enforced at the token
    level rather than best-effort prompt strings. The instruction is kept as a
    complement (and the sole mechanism when forcing is opt-ed out)."""
    if not tools:
        return None, False, None, None, False
    if tool_choice in (None, "auto"):
        return tools, True, None, None, False
    if tool_choice == "none":
        return None, False, None, None, False
    if tool_choice == "required":
        return tools, True, ("You must call one of the provided functions. "
                             "Respond ONLY with the tool call, no prose."), None, True
    name = None
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        name = (tool_choice.get("function") or {}).get("name")
    elif isinstance(tool_choice, str):
        name = tool_choice
    if name:
        return tools, True, (f"You must call the function `{name}`. "
                             "Respond ONLY with that tool call, no prose."), name, True
    return tools, True, None, None, False


def _chat_stream_events(gen, tools, thinking_open=False):
    """Turn the generate-loop events into OpenAI streaming deltas.

    Yields ("delta", dict), then ("finish", reason), then ("done", done_ev).
    Without tools: content streams token-by-token. With tools: content still
    streams, but the tool-call region (from ``<tool_call>``) is buffered and
    re-emitted as delta.tool_calls (OpenAI shape) so streaming clients see
    structured calls, not raw markup. Reasoning (the ``<think>`` region) is
    split off first and emitted as {"reasoning": text} deltas,
    which each protocol's framer maps to its own field — so the tool machinery
    below only ever sees post-thinking content."""
    gen = _reasoning_deltas(gen, thinking_open)
    done = None
    if tools:
        full, emitted, in_tool = "", 0, False
        for ev in gen:
            if ev["type"] == "reasoning":
                yield "delta", {"reasoning": ev["text"]}
            elif ev["type"] == "piece":
                full += ev["text"]
                if in_tool:
                    continue
                idx = full.find(OPEN)
                if idx < 0:
                    safe = len(full) - len(OPEN) + 1  # hold back a partial opener
                    if safe > emitted:
                        yield "delta", {"content": full[emitted:safe]}
                        emitted = safe
                else:
                    if idx > emitted:
                        yield "delta", {"content": full[emitted:idx]}
                    emitted, in_tool = idx, True
            elif ev["type"] == "done":
                done = ev
        calls = parse_tool_calls(full)
        if calls:
            for i, call in enumerate(calls):
                yield "delta", {"tool_calls": [{
                    "index": i, "id": call["id"], "type": "function",
                    "function": {"name": call["function"]["name"],
                                 "arguments": call["function"]["arguments"]}}]}
            yield "finish", "tool_calls"
        else:  # no tool call materialized — flush whatever was held back
            if len(full) > emitted:
                yield "delta", {"content": full[emitted:]}
            yield "finish", done["finish_reason"] if done else "stop"
    else:
        for ev in gen:
            if ev["type"] == "reasoning":
                yield "delta", {"reasoning": ev["text"]}
            elif ev["type"] == "piece":
                d = {"content": ev["text"]}
                if "logprobs" in ev:  # raw list[TokenLogprobs]; server converts
                    d["_logprobs"] = ev["logprobs"]
                yield "delta", d
            else:
                done = ev
                yield "finish", ev["finish_reason"]
    yield "done", done


def _reasoning_deltas(gen, thinking_open):
    """Adapt thinking.split_stream back to generate-loop event shape, turning
    reasoning into a sentinel piece the caller re-emits as a reasoning delta.
    Kept separate so `_chat_stream_events`'s tool logic stays untouched."""
    for kind, val in thinking.split_stream(gen, thinking_open):
        if kind == "reason":
            yield {"type": "reasoning", "text": val}
        else:
            yield val


def extract_media(messages, cache):
    """Decode OpenAI media parts and emit Qwen chat-template placeholders.

    ``image_url`` and ``video_url`` may be data URLs or HTTP(S) URLs. Repeated
    bytes hit the content cache. Audio gets an immediate capability error:
    Qwen3.5/3.6 expose image/video towers, not an audio tower.
    """
    import base64
    import urllib.parse
    import urllib.request
    from . import media as md

    limit = 64 * 1024 * 1024

    def read_url(url):
        if not isinstance(url, str) or not url:
            raise ValueError("media URL is missing")
        if url.startswith("data:"):
            try:
                payload = base64.b64decode(
                    url.split(",", 1)[1], validate=True)
            except (IndexError, ValueError) as e:
                raise ValueError("invalid base64 media data URL") from e
        else:
            scheme = urllib.parse.urlparse(url).scheme.lower()
            if scheme not in ("http", "https"):
                raise ValueError("media URL must use data:, http:, or https:")
            with urllib.request.urlopen(url, timeout=10) as response:
                payload = response.read(limit + 1)
        if len(payload) > limit:
            raise ValueError("encoded media exceeds the 64 MiB request limit")
        return payload

    images, videos, audios = [], [], []
    out_msgs = []
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            out_msgs.append(m)
            continue
        parts = []
        for part in c:
            if not isinstance(part, dict):
                parts.append(part)
                continue
            typ = part.get("type")
            if typ == "image_url":
                url = part["image_url"]["url"]
                data = read_url(url)
                key = "img:" + cache.key(data)
                px = cache.get(key)
                if px is None:
                    px = md.load_image(data); cache.put(key, px)
                images.append(px)
                parts.append({"type": "image"})
            elif typ in ("video_url", "input_video"):
                src = part.get("video_url") or part.get("input_video") or {}
                url = src.get("url") if isinstance(src, dict) else src
                if not url and isinstance(src, dict) and src.get("data"):
                    mime = src.get("media_type") or "video/mp4"
                    url = f"data:{mime};base64,{src['data']}"
                data = read_url(url)
                key = "vid:" + cache.key(data)
                video = cache.get(key)
                if video is None:
                    video = md.load_video(data)
                    cache.put(key, video)
                videos.append(video)
                parts.append({"type": "video"})
            elif typ == "input_audio":
                raise ValueError(
                    "Qwen3.5/3.6 supports image and video input, not audio")
            else:
                parts.append(part)
        out_msgs.append({**m, "content": parts})
    return out_msgs, images, videos, audios


class _GateMiddleware:
    """Pure-ASGI auth + drain gate on /v1/*. Kept ASGI-level (not BaseHTTPMiddleware)
    so it passes streaming responses through untouched — buffering there would break
    SSE and request.is_disconnected() (cancel-on-disconnect)."""

    def __init__(self, app, api_keys, state):
        self.app = app
        self.api_keys = api_keys
        self.state = state

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http" and scope.get("method") != "OPTIONS" \
                and scope.get("path", "").startswith("/v1/"):
            if getattr(self.state, "draining", False):
                return await self._reject(send, 503, "server is draining")
            if self.api_keys:
                hdrs = dict(scope.get("headers") or [])
                auth = hdrs.get(b"authorization", b"").decode()
                tok = auth[7:].strip() if auth[:7].lower() == "bearer " else ""
                # Anthropic SDKs send x-api-key, not Authorization: Bearer
                tok = tok or hdrs.get(b"x-api-key", b"").decode().strip()
                if tok not in self.api_keys:
                    return await self._reject(send, 401, "invalid API key")
        await self.app(scope, receive, send)

    @staticmethod
    async def _reject(send, code, msg):
        body = json.dumps({"error": {"message": msg, "type": "invalid_request_error"}}).encode()
        await send({"type": "http.response.start", "status": code,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


class _Metrics:
    """Process-wide serving counters, rendered in Prometheus text format."""

    def __init__(self):
        self.requests = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.spec_accepted = 0
        self.spec_drafted = 0
        self.last_ttft = 0.0
        self.last_prefill_tok_s = 0.0
        self.last_tok_s = 0.0
        self.last_accept_rate = 0.0
        self.in_flight = 0

    def record(self, done):
        u = done.get("usage") or {}
        self.requests += 1
        self.prompt_tokens += int(u.get("prompt_tokens") or 0)
        self.completion_tokens += int(u.get("completion_tokens") or 0)
        if u.get("ttft_s") is not None:
            self.last_ttft = u["ttft_s"]
        if u.get("prefill_tok_s") is not None:
            self.last_prefill_tok_s = u["prefill_tok_s"]
        if u.get("decode_tok_s") is not None:
            self.last_tok_s = u["decode_tok_s"]
        if u.get("spec_drafted"):
            self.spec_accepted += int(u.get("spec_accepted") or 0)
            self.spec_drafted += int(u["spec_drafted"])
            self.last_accept_rate = u.get("spec_accept_rate") or 0.0
        if u.get("ttft_s") is not None:  # per-generation stat line (chat.py style)
            accept = (f", accept {u['spec_accept_rate']}"
                      if u.get("spec_accept_rate") is not None else "")
            prefill = (f"{u['prefill_tok_s']} prefill tok/s, "
                       if u.get("prefill_tok_s") is not None else "")
            decode = (f"{u['decode_tok_s']} tok/s"
                      if u.get("decode_tok_s") is not None else "decode n/a")
            print(f"[ttft {u['ttft_s']}s, {prefill}{decode}, "
                  f"{u.get('completion_tokens', 0)} tok, reused "
                  f"{u.get('prompt_tokens_reused', 0)}/{u.get('prompt_tokens', 0)} "
                  f"prompt{accept}]", file=sys.stderr)

    def prometheus(self) -> str:
        m = [
            ("oracle_requests_total", "counter", self.requests, "Completions served"),
            ("oracle_prompt_tokens_total", "counter", self.prompt_tokens, "Prompt tokens"),
            ("oracle_completion_tokens_total", "counter", self.completion_tokens,
             "Generated tokens"),
            ("oracle_inflight_requests", "gauge", self.in_flight, "In-flight generations"),
            ("oracle_last_ttft_seconds", "gauge", self.last_ttft, "Last time-to-first-token"),
            ("oracle_last_prefill_tokens_per_second", "gauge", self.last_prefill_tok_s,
             "Last prefill throughput (new prompt tokens / time-to-first-token)"),
            ("oracle_last_decode_tokens_per_second", "gauge", self.last_tok_s,
             "Last decode throughput"),
            ("oracle_spec_drafted_tokens_total", "counter", self.spec_drafted,
             "Draft tokens proposed (speculative decoding)"),
            ("oracle_spec_accepted_tokens_total", "counter", self.spec_accepted,
             "Draft tokens accepted (speculative decoding)"),
            ("oracle_last_spec_accept_rate", "gauge", self.last_accept_rate,
             "Last generation's draft acceptance rate"),
        ]
        out = []
        for name, typ, val, help_ in m:
            out += [f"# HELP {name} {help_}", f"# TYPE {name} {typ}", f"{name} {val}"]
        return "\n".join(out) + "\n"


def _usage_with_extras(base, usages):
    """Overlay the oracle usage extras onto an aggregated OpenAI usage dict:
    ttft/decode rate/reuse from the first generation, speculative draft counts
    summed across generations (n>1) with the rate recomputed."""
    if not usages:
        return base
    u0 = usages[0]
    for key in ("prompt_tokens_reused", "ttft_s", "prefill_tok_s", "decode_tok_s"):
        if u0.get(key) is not None:
            base[key] = u0[key]
    drafted = sum(int(u.get("spec_drafted") or 0) for u in usages)
    if drafted:
        accepted = sum(int(u.get("spec_accepted") or 0) for u in usages)
        base["spec_drafted"] = drafted
        base["spec_accepted"] = accepted
        base["spec_accept_rate"] = round(accepted / drafted, 4)
        base["spec_rounds"] = sum(int(u.get("spec_rounds") or 0) for u in usages)
    return base


def create_app(engine: Engine, tokenizer, model_id: str, defaults,
               spec=None, draft_k: int = 6, classic=None, draft_nd: int = 4) -> FastAPI:
    """`spec`: optional serve.spec.SpecEngine (MTP draft, draft_k tokens/round).
    `classic`: optional serve.classic_spec.ClassicSpec (independent draft model,
    draft_nd/round). When either is set, text generation runs that speculative
    path. response_format (grammar) and forced tool names are honored there —
    their masks are host-side, so speculation preserves them; only MEDIA is
    rejected (the speculative models are the only ones resident, and there is
    no speculative media-prefill path)."""
    from .media import EmbedCache

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        yield
        # Stop admitting new /v1 work; uvicorn waits for in-flight responses.
        _app.state.draining = True

    app = FastAPI(lifespan=_lifespan)
    metrics = _Metrics()
    app.state.metrics = metrics
    app.state.draining = False
    tracer = Tracer(getattr(defaults, "trace_dir", None))
    api_keys = {k.strip() for k in (getattr(defaults, "api_key", "") or "").split(",") if k.strip()}

    # Auth + drain gate on /v1/* (OPTIONS/health/metrics stay open). Added BEFORE
    # CORS so CORS ends up OUTERMOST (Starlette wraps last-added first) and its
    # headers ride on 401/503 responses too — browsers can then read the error.
    app.add_middleware(_GateMiddleware, api_keys=api_keys, state=app.state)
    # CORS so browser-based UIs can call the API directly. Wildcard origins
    # forbid credentialed requests (API keys ride in the Authorization header,
    # not cookies), so allow_credentials stays off for "*".
    origins = getattr(defaults, "cors_origins", "*") or "*"
    wildcard = origins.strip() == "*"
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if wildcard else [o.strip() for o in origins.split(",")],
        allow_credentials=not wildcard,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # Engine / SpecEngine / ClassicSpec all carry .max_seq (the KV capacity).
    ctx_max = getattr(engine, "max_seq", None)
    _pieces: list[PieceTable | None] = [None]  # lazy, shared per process
    _mcache = EmbedCache(capacity=16)

    # Grammar-forced tool-call NAMES: once the model opens <tool_call> markup,
    # the name after <function= can only spell a declared tool. An invented
    # name becomes unsamplable instead of a parse-then-client-reject round
    # trip. Parameter markup and values stay free-form. Works on
    # the plain AND speculative paths: every committed-token decision there is
    # host-side (the C ABI only returns logit rows), so the mask threads through
    # the same numpy sampler in stream_generate / spec_stream / classic_spec_stream
    # with no device support. It is a name FSM, NOT a C-ABI grammar, so unlike
    # response_format it is not rejected under --draft-*.
    _tool_names: list[ToolNameTable | None] = [None]  # lazy, shared per process
    force_tool_names = not getattr(defaults, "no_tool_name_forcing", False)
    # Two independent levers. Name forcing (above) is LATENT + safe: it never
    # makes the model do anything, it only forbids an UNDECLARED name once the
    # model has itself opened a call. The MANDATE (the require/forced preamble)
    # is active: it compels a call to happen and clamps token positions around
    # thinking — higher value for `tool_choice:"required"`, higher risk. Keep
    # the mandate but let an operator drop to name-forcing-only.
    mandate_ok = not getattr(defaults, "no_tool_call_mandate", False)

    def make_tool_grammar(render_tools, force_name=None, require=False,
                          thinking_open=False, tkw=None):
        """Fresh per-generation name FSM, or None (no tools / opt-out). With
        `force_name` set (a forced tool_choice) the FSM admits only that one
        name; with `require` (required/forced) it also compels a call via the
        reason-then-clamp preamble (`thinking_open`/`enable_thinking` tell it
        where reasoning is) — unless --no-tool-call-mandate drops that, leaving
        the latent name (and forced-name) constraint only."""
        if not force_tool_names or not render_tools:
            return None
        if _tool_names[0] is None:
            _tool_names[0] = ToolNameTable(tokenizer, engine.vocab)
        return _tool_names[0].grammar(
            render_tools, force_name=force_name, require=require and mandate_ok,
            thinking_open=thinking_open,
            thinking_enabled=bool((tkw or {}).get("enable_thinking", True)))

    def make_grammar(body: dict):
        rf = body.get("response_format") or {}
        typ = rf.get("type")
        if typ not in ("json_object", "json_schema"):
            return None
        if _pieces[0] is None:
            _pieces[0] = PieceTable(engine._L, tokenizer, engine.vocab,
                                    eos_ids(engine.model))
        if typ == "json_schema":
            # grammar-level schema enforcement (compiled + masked in C++)
            js = rf.get("json_schema") or {}
            schema = js.get("schema") or js.get("json_schema") or {}
            return SchemaGrammar(_pieces[0], schema)
        return JsonGrammar(_pieces[0], object_only=True)

    class _ChatSSE:
        """OpenAI chat.completion.chunk framing for _stream (the other two
        protocols frame with anthropic_api.SSE / responses_api.SSE)."""

        def __init__(self, rid, created, include_usage):
            self.rid, self.created, self.iu = rid, created, include_usage

        def _chunk(self, delta, finish=None, logprobs=None):
            choice = {"index": 0, "delta": delta, "finish_reason": finish}
            if logprobs is not None:
                choice["logprobs"] = logprobs
            c = {"id": self.rid, "object": "chat.completion.chunk", "created": self.created,
                 "model": model_id, "choices": [choice]}
            return f"data: {json.dumps(c)}\n\n"

        def start(self):
            yield self._chunk({"role": "assistant", "content": ""})

        def delta(self, val):
            raw = val.pop("_logprobs", None)  # raw list[TokenLogprobs]
            lp = {"content": _lp_content(raw)} if raw else None
            if "reasoning" in val:  # the field vLLM/SGLang/DeepSeek clients read
                val = {"reasoning_content": val["reasoning"]}
            yield self._chunk(val, logprobs=lp)

        def finish(self, reason):
            yield self._chunk({}, reason)

        def end(self, done):
            if done and self.iu:
                u = {"id": self.rid, "object": "chat.completion.chunk",
                     "created": self.created, "model": model_id, "choices": [],
                     "usage": done["usage"]}
                yield f"data: {json.dumps(u)}\n\n"

        def tail(self):
            yield "data: [DONE]\n\n"

        def error(self, msg):
            yield ("data: " + json.dumps(
                {"error": {"message": msg, "type": "server_error"}}) + "\n\n")

    async def _stream(gen, tools, request, tr, thinking_open=False):
        """Shared SSE pump for all three protocols; `tr` frames the events.
        The forward is blocking + not re-entrant: hold the lock and pull one
        event at a time off a threadpool thread, so the event loop stays free
        to answer request.is_disconnected(). A dropped client stops generation
        (closing the generator raises GeneratorExit into the decode loop and
        frees the GPU) instead of decoding to max_tokens for nobody."""
        from starlette.concurrency import run_in_threadpool

        for s in tr.start():
            yield s
        await run_in_threadpool(_lock.acquire)
        metrics.in_flight += 1
        events = _chat_stream_events(gen, tools, thinking_open)
        _SENTINEL = object()
        done = None
        try:
            while True:
                if request is not None and await request.is_disconnected():
                    break
                item = await run_in_threadpool(next, events, _SENTINEL)
                if item is _SENTINEL:
                    break
                kind, val = item
                if kind == "delta":
                    for s in tr.delta(val):
                        yield s
                elif kind == "finish":
                    for s in tr.finish(val):
                        yield s
                else:  # "done"
                    done = val
            if done:
                metrics.record(done)
            for s in tr.end(done):
                yield s
        except Exception as e:
            # The status line went out with tr.start(), so the request can no
            # longer be failed with a code — a raised exception here becomes an
            # ASGI traceback and a truncated body the client cannot interpret.
            # Report it in the protocol's own error frame and close the stream.
            # Engine faults that reach this point (VRAM exhaustion, a rejected
            # cache op) are per-request, not fatal to the process.
            print(f"[stream error] {type(e).__name__}: {e}", file=sys.stderr)
            for s in tr.error(f"{type(e).__name__}: {e}"):
                yield s
        finally:
            metrics.in_flight -= 1
            events.close()  # propagates GeneratorExit into stream_generate
            gen.close()
            _lock.release()
        for s in tr.tail():
            yield s

    class SpecUnsupported(Exception):
        """Media this serving configuration cannot accept: speculative
        decoding (--mtp / --draft-model), or no vision tower loaded."""

    def _make_gen(ids, gp, grammar=None, images=None, videos=None,
                  audios=None, tool_grammar=None):
        """Route to a speculative path (in-checkpoint MTP or classic
        --draft-model) or the plain decode engine. All yield stream_generate-
        shaped events. `grammar` is the C-ABI response_format constraint,
        `tool_grammar` the host-side tool-name FSM; both are mask/accept
        constraints and both work on the speculative paths — every committed
        token there is host-sampled, so the mask threads through the same
        sampler with no device support. Media stays plain-only (the speculative
        models are the only ones resident; there is no media prefill path)."""
        if spec is not None or classic is not None:
            if images or videos or audios:
                raise SpecUnsupported(
                    "media is not supported with speculative decoding "
                    "(--mtp / --draft-model)")
            g = grammar or tool_grammar  # response_format PDA or the tool-name FSM
            if classic is not None:
                from .classic_spec import classic_spec_stream
                return classic_spec_stream(classic, tokenizer, ids, gp, draft_nd, grammar=g)
            from .spec import spec_stream
            return spec_stream(spec, tokenizer, ids, gp, draft_k, grammar=g)
        # Refuse here, before the generator starts: a stream that has already
        # sent its headers cannot turn into a 400.
        if (images or videos) and getattr(engine, "max_vision_patches", 1) <= 0:
            raise SpecUnsupported(
                "image/video input is unavailable: "
                + ("the vision tower is not loaded (server started with --no-vision)"
                   if not getattr(engine, "vision", True)
                   else "this checkpoint has no vision tower"))
        return stream_generate(engine, tokenizer, ids, gp, grammar=grammar or tool_grammar,
                               images=images or None, videos=videos or None,
                               audios=audios or None)

    def _gen_once(ids, gp, grammar=None, images=None, videos=None,
                  audios=None, tool_grammar=None):
        """Run one full generation to its done event, under the forward lock."""
        with _lock:
            metrics.in_flight += 1
            done = None
            try:
                for ev in _make_gen(ids, gp, grammar, images, videos,
                                    audios, tool_grammar):
                    if ev["type"] == "done":
                        done = ev
            finally:
                metrics.in_flight -= 1
            if done:
                metrics.record(done)
            return done

    def _seeded(gp, i):
        """Per-choice GenParams: offset a fixed seed by i (None stays random)."""
        if i == 0:
            return gp
        import dataclasses
        seed = gp.sampling.seed
        sp = dataclasses.replace(gp.sampling, seed=(seed + i) if seed is not None else None)
        return dataclasses.replace(gp, sampling=sp)

    def _encode_prompt(text):
        ids = tokenizer(text)["input_ids"]
        ids = (list(ids[0].ids) if ids and not isinstance(ids[0], int) else list(ids))
        if not ids or ids[0] != tokenizer.bos_token_id:
            ids = [tokenizer.bos_token_id] + ids
        return ids

    def completion_logprobs_block(done):
        """Legacy /v1/completions logprobs shape (tokens/token_logprobs/
        top_logprobs/text_offset), offsets relative to the completion text."""
        lps = done.get("logprobs")
        if not lps:
            return None
        tokens, tlp, top, offsets, off = [], [], [], [], 0
        for lp in lps:
            if lp is None:
                continue
            t = tokenizer.decode([lp.token_id])
            tokens.append(t)
            tlp.append(lp.logprob)
            top.append({tokenizer.decode([i]): v for i, v in lp.top})
            offsets.append(off)
            off += len(t)
        return {"tokens": tokens, "token_logprobs": tlp, "top_logprobs": top,
                "text_offset": offsets}

    def _lp_content(lps):
        content = []
        for lp in lps or []:
            if lp is None:
                continue
            content.append({
                "token": tokenizer.decode([lp.token_id]),
                "logprob": lp.logprob,
                "top_logprobs": [{"token": tokenizer.decode([i]), "logprob": v}
                                 for i, v in lp.top],
            })
        return content

    def logprobs_block(done):
        if not done.get("logprobs"):
            return None
        return {"content": _lp_content(done["logprobs"])}

    @app.get("/health")
    def health():
        return {"status": "draining" if app.state.draining else "ok", "model": model_id}

    @app.get("/metrics")
    def metrics_endpoint():
        from fastapi.responses import PlainTextResponse
        return PlainTextResponse(metrics.prometheus())

    @app.get("/v1/models")
    def models():
        return {"object": "list",
                "data": [{"id": model_id, "object": "model", "owned_by": "oracle"}]}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        t = tracer.begin("chat", body, req.headers)
        gp = _gen_params(body, engine.model, defaults)
        render_tools, parse_tools, tc_instr, force_name, require = resolve_tool_choice(
            body.get("tools"), body.get("tool_choice"))
        try:
            msgs, images, videos, audios = extract_media(
                body["messages"], _mcache)
            msgs = normalize_tool_calls(msgs)  # JSON-string arguments -> dict
            msgs = _inject_json_schema(msgs, body)  # no-op unless response_format=json_schema
            if tc_instr:
                msgs = _append_user_instruction(msgs, tc_instr)
            # The Qwen template consumes the normalized OpenAI shape directly.
            tls, tkw = sanitize_tools(render_tools), template_kwargs(body, defaults)
            ids = render(tokenizer, msgs, add_generation_prompt=True, tools=tls, **tkw)
            t.rendered(tokenizer, msgs, tls, tkw, ids)
            t_open = thinking.prompt_opens_thinking(tokenizer, ids)
        except ToolShapeError as e:
            t.error(str(e), 400)
            return JSONResponse({"error": {"message": str(e),
                                           "type": "invalid_request_error"}}, 400)
        except Exception as e:
            t.error(f"template render failed: {e}", 400)
            return JSONResponse({"error": {"message": f"template render failed: {e}"}}, 400)
        over = context_overflow(len(ids), ctx_max)
        if over:
            t.error(over, 400)
            return JSONResponse({"error": {"message": over, "type": "invalid_request_error",
                                           "code": "context_length_exceeded"}}, 400)
        rid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        try:
            if body.get("stream"):  # streaming is single-choice (n ignored)
                gen = _make_gen(ids, gp, make_grammar(body), images, videos,
                                audios,
                                tool_grammar=make_tool_grammar(render_tools, force_name, require, t_open, tkw))
                include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
                stream_tools = body.get("tools") if parse_tools else None
                return StreamingResponse(
                    _stream(gen, stream_tools, req,
                            t.framer(_ChatSSE(rid, created, include_usage)),
                            thinking_open=t_open),
                    media_type="text/event-stream")
        except SpecUnsupported as e:
            t.error(str(e), 400)
            return JSONResponse({"error": {"message": str(e)}}, 400)
        from starlette.concurrency import run_in_threadpool

        n = max(1, int(body.get("n") or 1))
        choices, usages, comp_tokens, prompt_tokens = [], [], 0, 0
        for i in range(n):  # single-user engine: choices generate sequentially
            # fresh (stateful) grammar + tool-name FSM per choice
            grammar = make_grammar(body)
            tgram = make_tool_grammar(render_tools, force_name, require, t_open, tkw)
            try:
                done = await run_in_threadpool(_gen_once, ids, _seeded(gp, i), grammar,
                                               images, videos, audios, tgram)
            except SpecUnsupported as e:
                t.error(str(e), 400)
                return JSONResponse({"error": {"message": str(e)}}, 400)
            t.done(done)
            reasoning, text = thinking.split_thinking(done["text"], t_open)
            message = {"role": "assistant", "content": text}
            if reasoning:  # never leaks into content; echo it back for preserve_thinking
                message["reasoning_content"] = reasoning
            finish = done["finish_reason"]
            if parse_tools:
                calls = parse_tool_calls(text)
                if calls:
                    message["tool_calls"] = calls
                    message["content"] = strip_tool_calls(text) or None
                    finish = "tool_calls"
            choices.append({"index": i, "message": message, "finish_reason": finish,
                            "logprobs": logprobs_block(done)})
            comp_tokens += done["usage"]["completion_tokens"]
            prompt_tokens = done["usage"]["prompt_tokens"]
            usages.append(done["usage"])
        resp = {"id": rid, "object": "chat.completion", "created": created,
                "model": model_id, "choices": choices,
                "usage": _usage_with_extras(
                    {"prompt_tokens": prompt_tokens, "completion_tokens": comp_tokens,
                     "total_tokens": prompt_tokens + comp_tokens}, usages)}
        t.response(resp)
        return resp

    @app.post("/v1/completions")
    async def completions(req: Request):
        body = await req.json()
        gp = _gen_params(body, engine.model, defaults)
        lp = body.get("logprobs")  # legacy completions: an int top-N (not a bool)
        if isinstance(lp, int) and lp > 0:
            import dataclasses
            gp = dataclasses.replace(
                gp, sampling=dataclasses.replace(gp.sampling, top_logprobs=lp))
        prompt = body.get("prompt", "")
        prompts = prompt if isinstance(prompt, list) else [prompt]  # array prompt -> N
        n = max(1, int(body.get("n") or 1))
        rid = "cmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        from starlette.concurrency import run_in_threadpool

        choices, usages, comp_tokens, prompt_tokens, idx = [], [], 0, 0, 0
        for prompt_str in prompts:  # single-user engine: sequential
            ids = _encode_prompt(prompt_str)
            over = context_overflow(len(ids), ctx_max)
            if over:
                return JSONResponse({"error": {"message": over,
                                               "type": "invalid_request_error",
                                               "code": "context_length_exceeded"}}, 400)
            for i in range(n):
                done = await run_in_threadpool(_gen_once, ids, _seeded(gp, i))
                text = (prompt_str if body.get("echo") else "") + done["text"]
                choices.append({"index": idx, "text": text,
                                "finish_reason": done["finish_reason"],
                                "logprobs": completion_logprobs_block(done)})
                comp_tokens += done["usage"]["completion_tokens"]
                if i == 0:  # count each distinct prompt once
                    prompt_tokens += done["usage"]["prompt_tokens"]
                usages.append(done["usage"])
                idx += 1
        return {"id": rid, "object": "text_completion", "created": created,
                "model": model_id, "choices": choices,
                "usage": _usage_with_extras(
                    {"prompt_tokens": prompt_tokens, "completion_tokens": comp_tokens,
                     "total_tokens": prompt_tokens + comp_tokens}, usages)}

    # ---- Anthropic Messages (/v1/messages): Claude SDKs, Claude Code, agent
    # frontends in "Anthropic Messages" mode. Pure adapter over the chat core. ----

    @app.post("/v1/messages")
    async def anthropic_messages(req: Request):
        from starlette.concurrency import run_in_threadpool

        body = await req.json()
        t = tracer.begin("messages", body, req.headers)
        try:
            msgs, atools, achoice = anthropic_api.to_chat(body)
        except Exception as e:
            t.error(f"malformed request: {e}", 400)
            return JSONResponse(anthropic_api.error(f"malformed request: {e}"), 400)
        cbody = anthropic_api.chat_body(body, atools, achoice)
        gp = _gen_params(cbody, engine.model, defaults)
        render_tools, parse_tools, tc_instr, force_name, require = resolve_tool_choice(
            cbody.get("tools"), cbody.get("tool_choice"))
        try:
            msgs, images, videos, audios = extract_media(msgs, _mcache)
            msgs = normalize_tool_calls(msgs)
            if tc_instr:
                msgs = _append_user_instruction(msgs, tc_instr)
            tls, tkw = sanitize_tools(render_tools), template_kwargs(body, defaults)
            ids = render(tokenizer, msgs, add_generation_prompt=True, tools=tls, **tkw)
            t.rendered(tokenizer, msgs, tls, tkw, ids)
            t_open = thinking.prompt_opens_thinking(tokenizer, ids)
        except ToolShapeError as e:
            t.error(str(e), 400)
            return JSONResponse(anthropic_api.error(str(e)), 400)
        except Exception as e:
            t.error(f"template render failed: {e}", 400)
            return JSONResponse(anthropic_api.error(f"template render failed: {e}"), 400)
        over = context_overflow(len(ids), ctx_max)
        if over:
            t.error(over, 400)
            return JSONResponse(anthropic_api.error(over), 400)
        rid = "msg_" + uuid.uuid4().hex[:24]
        stream_tools = cbody.get("tools") if parse_tools else None
        try:
            if body.get("stream"):
                gen = _make_gen(ids, gp, None, images, videos, audios,
                                tool_grammar=make_tool_grammar(render_tools, force_name, require, t_open, tkw))
                tr = anthropic_api.SSE(rid, model_id, len(ids))
                return StreamingResponse(
                    _stream(gen, stream_tools, req, t.framer(tr), thinking_open=t_open),
                    media_type="text/event-stream")
            done = await run_in_threadpool(_gen_once, ids, gp, None, images,
                                           videos, audios,
                                           make_tool_grammar(render_tools, force_name, require, t_open, tkw))
        except SpecUnsupported as e:
            t.error(str(e), 400)
            return JSONResponse(anthropic_api.error(str(e)), 400)
        t.done(done)
        resp = anthropic_api.make_response(rid, model_id, done, parse_tools, t_open)
        t.response(resp)
        return resp

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(req: Request):
        body = await req.json()
        t = tracer.begin("count_tokens", body, req.headers)
        try:
            msgs, atools, _ = anthropic_api.to_chat(body)
            msgs, _, _, _ = extract_media(msgs, _mcache)
            msgs = normalize_tool_calls(msgs)
            tls, tkw = sanitize_tools(atools), template_kwargs(body, defaults)
            ids = render(tokenizer, msgs, add_generation_prompt=True, tools=tls, **tkw)
            t.rendered(tokenizer, msgs, tls, tkw, ids)
        except Exception as e:
            t.error(f"count_tokens failed: {e}", 400)
            return JSONResponse(anthropic_api.error(f"count_tokens failed: {e}"), 400)
        resp = {"input_tokens": len(ids)}
        t.response(resp)
        return resp

    # ---- OpenAI Responses (/v1/responses): Codex-style clients. The store maps
    # response id -> item list so previous_response_id chaining works (in-memory,
    # single-process, capped — ids do not survive a restart). ----
    _resp_store: OrderedDict[str, list] = OrderedDict()

    @app.post("/v1/responses")
    async def responses(req: Request):
        from starlette.concurrency import run_in_threadpool

        body = await req.json()
        t = tracer.begin("responses", body, req.headers)
        prev = body.get("previous_response_id")
        if prev is not None and prev not in _resp_store:
            t.error(f"previous response '{prev}' not found", 404)
            return JSONResponse({"error": {"message": f"previous response '{prev}' not found",
                                           "type": "invalid_request_error"}}, 404)
        items = list(_resp_store.get(prev) or []) + responses_api.normalize_input(body)
        rtools = responses_api.convert_tools(body.get("tools"))
        rchoice = responses_api.convert_tool_choice(body.get("tool_choice"))
        cbody = responses_api.chat_body(body, rtools, rchoice)
        gp = _gen_params(cbody, engine.model, defaults)
        render_tools, parse_tools, tc_instr, force_name, require = resolve_tool_choice(
            cbody.get("tools"), cbody.get("tool_choice"))
        try:
            msgs = responses_api.items_to_chat(items)
            if body.get("instructions"):
                msgs = [{"role": "system", "content": body["instructions"]}] + msgs
            msgs, images, videos, audios = extract_media(msgs, _mcache)
            msgs = normalize_tool_calls(msgs)
            msgs = _inject_json_schema(msgs, cbody)
            if tc_instr:
                msgs = _append_user_instruction(msgs, tc_instr)
            tls, tkw = sanitize_tools(render_tools), template_kwargs(body, defaults)
            ids = render(tokenizer, msgs, add_generation_prompt=True, tools=tls, **tkw)
            t.rendered(tokenizer, msgs, tls, tkw, ids)
            t_open = thinking.prompt_opens_thinking(tokenizer, ids)
        except ToolShapeError as e:
            t.error(str(e), 400)
            return JSONResponse({"error": {"message": str(e),
                                           "type": "invalid_request_error"}}, 400)
        except Exception as e:
            t.error(f"template render failed: {e}", 400)
            return JSONResponse({"error": {"message": f"template render failed: {e}"}}, 400)
        over = context_overflow(len(ids), ctx_max)
        if over:
            t.error(over, 400)
            return JSONResponse({"error": {"message": over, "type": "invalid_request_error",
                                           "code": "context_length_exceeded"}}, 400)
        rid = "resp_" + uuid.uuid4().hex[:24]
        created = int(time.time())

        def _store(env, output):
            if body.get("store") is False:
                return
            _resp_store[rid] = items + output
            while len(_resp_store) > 64:  # bound the chain history
                _resp_store.popitem(last=False)

        stream_tools = cbody.get("tools") if parse_tools else None
        try:
            if body.get("stream"):
                gen = _make_gen(ids, gp, make_grammar(cbody), images, videos,
                                audios,
                                tool_grammar=make_tool_grammar(render_tools, force_name, require, t_open, tkw))
                tr = responses_api.SSE(rid, created, model_id, body, on_done=_store)
                return StreamingResponse(
                    _stream(gen, stream_tools, req, t.framer(tr), thinking_open=t_open),
                    media_type="text/event-stream")
            done = await run_in_threadpool(_gen_once, ids, gp, make_grammar(cbody),
                                           images, videos, audios,
                                           make_tool_grammar(render_tools, force_name, require, t_open, tkw))
        except SpecUnsupported as e:
            t.error(str(e), 400)
            return JSONResponse({"error": {"message": str(e)}}, 400)
        t.done(done)
        env, output = responses_api.make_response(rid, created, model_id, body, done,
                                                  parse_tools, t_open)
        _store(env, output)
        t.response(env)
        return env

    return app


def _check_latest_model(model: str) -> None:
    """Startup check that the local snapshot about to be served IS the latest
    revision of the model on the HuggingFace Hub. Best-effort and non-fatal:
    offline / gated / local-path models print a note and the server starts
    anyway — we always serve the local snapshot, this only says whether a
    newer one exists."""
    import os
    from pathlib import Path
    from .chatlib import is_gguf, resolve_dir
    if is_gguf(model) or os.path.isdir(model):
        print(f"[version check: {model} is a local path, skipped]")
        return
    try:
        local = Path(resolve_dir(model)).name  # snapshots/<commit sha>
        import urllib.request
        req = urllib.request.Request(f"https://huggingface.co/api/models/{model}",
                                     headers={"User-Agent": "qwen-intel-serve"})
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            req.add_header("Authorization", f"Bearer {hf_token}")
        with urllib.request.urlopen(req, timeout=5) as r:
            latest = json.load(r).get("sha")
        if not latest:
            print(f"[version check: Hub gave no revision sha for {model}]")
        elif latest == local:
            print(f"[serving {model} @ {local[:12]} — latest Hub revision]")
        else:
            print(f"[WARNING: {model} local snapshot {local[:12]} != latest Hub "
                  f"revision {latest[:12]}; serving the LOCAL one — "
                  f"`hf download {model}` to update]")
    except Exception as e:  # no network, gated repo, ... — never block startup
        print(f"[version check unavailable for {model}: {e}]")


def main():
    ap = argparse.ArgumentParser()
    build_args(ap)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--cors-origins", default="*",
                    help="comma-separated allowed origins for browser UIs (default: * = any)")
    ap.add_argument("--mtp", action="store_true",
                    help="use the checkpoint's in-model MTP head for speculative "
                         "decoding (response_format and forced tool names remain "
                         "supported; media is unsupported in this mode)")
    ap.add_argument("--mtp-exact", action="store_true",
                    help="verify with the tiled hand-written matmuls instead of oneDNN "
                         "(the default oneDNN verify already reproduces plain decoding "
                         "bitwise)")
    ap.add_argument("--draft-assistant", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--draft-k", type=int, default=6, help="drafts per spec round")
    ap.add_argument("--draft-model", default=None,
                    help="independent small draft model -> classic speculative decoding "
                         "(must share the target's vocab; both must fit VRAM)")
    ap.add_argument("--draft-nd", type=int, default=4, help="drafts per classic-spec round")
    ap.add_argument("--api-key", default=None,
                    help="require Authorization: Bearer <key> on /v1/* (comma-separated for many)")
    ap.add_argument("--chat-template-kwargs", default=None, metavar="JSON",
                    help='default kwargs for the chat template, e.g. \'{"enable_thinking": '
                         'false}\'. Per-request `chat_template_kwargs` overrides these. '
                         "This server defaults thinking ON (reasoning is split out of "
                         "content into each protocol's reasoning field).")
    ap.add_argument("--no-thinking", action="store_true",
                    help="serve with thinking off (faster first token, no reasoning field) — "
                         "handy for chat/RP frontends that do not surface reasoning")
    ap.add_argument("--reasoning-effort", default=None, type=_effort_arg,
                    metavar="{" + ",".join(REASONING_EFFORTS) + "}",
                    help="default thinking depth on checkpoints whose template supports it "
                         "(Qwen3.8+; older templates ignore it). Clients override per "
                         "request with reasoning_effort, reasoning.effort, "
                         "thinking.budget_tokens, or chat_template_kwargs")
    ap.add_argument("--no-warmup", action="store_true",
                    help="skip the startup dummy decode (first request will be slow)")
    ap.add_argument(
        "--lazy-allocations", action="store_true",
        help="advanced/unsafe: skip startup scratch preallocation. The default "
             "prewarms the widest prefill and deepest decode before serving.")
    ap.add_argument(
        "--seal-allocs", type=int, default=None, choices=[0, 1, 2],
        help="post-load GPU allocation policy: 0=off, 1=log with backtrace, "
             "2=abort. Default: 2 after the normal prewarm, or 0 with "
             "--lazy-allocations.")
    ap.add_argument("--no-version-check", action="store_true",
                    help="skip the startup check that the local snapshot is the latest "
                         "Hub revision of the model")
    ap.add_argument("--no-tool-name-forcing", action="store_true",
                    help="do not grammar-force tool-call names to the declared tool set. "
                         "By default, once the model opens <tool_call> markup only "
                         "`<function=declared_tool>` is sampleable, so an invented "
                         "function name cannot be emitted. "
                         "Applies on the plain AND speculative paths (the mask is host-side)")
    ap.add_argument("--no-tool-call-mandate", action="store_true",
                    help="keep tool-NAME forcing but drop the require/forced preamble that "
                         "COMPELS a call to happen (reasons, then clamps <tool_call> when "
                         "thinking closes). With this, tool_choice required/forced fall back "
                         "to the prompt instruction for the mandate, while names (and a "
                         "forced tool's name) stay grammar-enforced. Name forcing is latent "
                         "and safe; the mandate is active — use this to keep only the former")
    ap.add_argument("--trace-dir", default=os.environ.get("ORACLE_TRACE_DIR"),
                    help="dump per-request debug traces here, one directory per request: "
                         "request.json / chat.json / prompt.txt (the rendered template) / "
                         "output.txt (raw generation) / sse.log / meta.json — for debugging "
                         "agent clients (e.g. Claude Code via ANTHROPIC_BASE_URL) against "
                         "the template/tool-call pipeline. Also via ORACLE_TRACE_DIR")
    a = ap.parse_args()
    if a.mtp and a.draft_model:
        ap.error("--mtp and --draft-model are mutually exclusive")
    a.chat_template_kwargs = json.loads(a.chat_template_kwargs or "{}")
    if a.no_thinking:  # explicit flag beats the server default, request still wins
        a.chat_template_kwargs = {**a.chat_template_kwargs,
                                  "enable_thinking": False, "preserve_thinking": False}
    if a.reasoning_effort:  # an explicit --chat-template-kwargs entry still wins
        a.chat_template_kwargs = {"reasoning_effort": a.reasoning_effort,
                                  **a.chat_template_kwargs}
    resolve_max_seq(a)
    apply_gpu_pin(a)
    if not a.no_version_check:
        _check_latest_model(a.model)
        if a.draft_model:
            _check_latest_model(a.draft_model)
    tok = load_tokenizer(a.model)
    import uvicorn
    seal_mode = (a.seal_allocs if a.seal_allocs is not None
                 else (0 if a.lazy_allocations else 2))
    prewarm = not a.lazy_allocations
    if a.draft_model:
        from .classic_spec import ClassicSpec
        cs = ClassicSpec(a.model, a.draft_model, gpus=a.gpus, max_seq=a.max_seq,
                         chunk=a.chunk, q8=a.q8, verbose=a.verbose,
                         prewarm=prewarm, seal_allocations=seal_mode)
        app = create_app(cs, tok, a.model, a, classic=cs, draft_nd=a.draft_nd)
        eng_for_warmup = cs.target
    elif a.mtp or a.draft_assistant:
        from .spec import SpecEngine
        spec = SpecEngine(
            a.model, a.draft_assistant, gpus=a.gpus, max_seq=a.max_seq,
            chunk=a.chunk, q8=a.q8, fast_verify=not a.mtp_exact,
            verbose=a.verbose, prewarm=prewarm,
            seal_allocations=seal_mode)
        app = create_app(spec, tok, a.model, a, spec=spec, draft_k=a.draft_k)
        eng_for_warmup = spec
    else:
        eng_for_warmup = make_engine(a)
        app = create_app(eng_for_warmup, tok, a.model, a)
    _report_headroom(eng_for_warmup, a)
    print(
        "[allocation mode: "
        + ("lazy" if not prewarm else "prewarmed")
        + f"; seal={seal_mode}"
        + ("" if seal_mode == 0 else
           f" ({'log' if seal_mode == 1 else 'ABORT'} on growth)")
        + "]")
    if not a.no_warmup:
        _warmup(
            eng_for_warmup, tok,
            spec=bool(a.mtp or a.draft_assistant is not None))
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


def _report_headroom(eng, a) -> None:
    """Print VRAM left per device after load, and flag a tight one.

    The KV cache scales with --max-seq and the per-chunk scratch with --chunk,
    so whether a configuration fits is a property of the flags, not the model.
    Printing the measured remainder turns 'try a number and see if a request
    dies' into something the operator can actually read off."""
    try:
        free = eng.free_mem()
    except Exception:
        return  # older lib without oracle_free_mem — not worth failing over
    G = 1024 ** 3
    print("[vram free after load: "
          + ", ".join(f"dev{d} {b / G:.1f} GiB" for d, b in enumerate(free)) + "]")
    if getattr(a, "lazy_allocations", False):
        if free and min(free) < 1 * G:
            print(f"[WARNING: only {min(free) / G:.1f} GiB free on the tightest device — a long "
                  f"prefill may still exhaust it. Lower --max-seq ({a.max_seq}) or "
                  f"--chunk ({a.chunk}), or add --q8.]", file=sys.stderr)
    elif free and min(free) < G // 4:
        # Prewarmed and sealed: every engine buffer already exists, so what is
        # left only has to cover the driver's own growth (kernel builds; about
        # 60 MiB over a long 188K session).
        print(f"[WARNING: only {min(free) / G:.2f} GiB free on the tightest device after "
              f"prewarm; the engine is sealed, but the driver still needs some headroom. "
              f"Lower --max-seq ({a.max_seq}) if requests start failing.]", file=sys.stderr)


def _warmup(eng, tok, spec: bool):
    """One tiny decode so the first real request isn't slow (kernel JIT, allocs)."""
    import time as _t
    from .generate import GenParams, stream_generate
    from .sampler import SampleParams
    ids = [getattr(tok, "bos_token_id", None) or 2]
    gp = GenParams(sampling=SampleParams(temperature=0.0), max_tokens=1,
                   stop_ids=set(), stop_strings=[])
    t0 = _t.perf_counter()
    try:
        if spec:
            from .spec import spec_stream
            for _ in spec_stream(eng, tok, ids, gp, 4):
                pass
        else:
            for _ in stream_generate(eng, tok, ids, gp):
                pass
        print(f"[warmup: {_t.perf_counter() - t0:.2f}s]")
    except Exception as e:  # best-effort; never block startup
        print(f"[warmup skipped: {e}]")


if __name__ == "__main__":
    main()
