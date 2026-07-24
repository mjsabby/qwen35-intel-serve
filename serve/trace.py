"""Per-request debug dumps for the HTTP server (--trace-dir / ORACLE_TRACE_DIR).

Debugging an agent frontend (Claude Code over ANTHROPIC_BASE_URL, Codex, a
browser UI) against this server is three questions: what did the client send,
what did the chat template turn that into, and what did the model actually
say before the protocol adapter dressed it up. None of these are visible from
the client, and only status codes reach uvicorn's log. With --trace-dir set,
every generation request gets one directory (chronological, one per request):

  request.json   the body verbatim as parsed (replay: curl -d @request.json)
  meta.json      endpoint, headers (auth redacted), token counts, finish
                 reasons, usage, timing, error — rewritten at each stage, so
                 it reflects however far the request got
  chat.json      what the chat template consumed: OpenAI-shape messages /
                 tools / chat_template_kwargs, after protocol translation
                 and normalization (the adapter-fidelity checkpoint)
  prompt.txt     tokenizer.decode of the rendered template — the exact text
                 the model sees; chat-template bugs are visible here
  output.txt     raw generated text, thinking + <tool_call> markup intact
                 (output.N.txt per extra choice when n>1)
  sse.log        every SSE frame exactly as the client received it
  response.json  the final JSON body (non-streaming requests)

Files appear incrementally as the request progresses, so a hung stream or a
vanished client still leaves the story on disk. Tracing must never take a
request down with it: every hook is guarded, a failure prints one stderr
note and the request continues untraced.
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

_REDACT = ("authorization", "x-api-key", "cookie", "proxy-authorization")


def _dumps(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)


def _safe(fn):
    """Tracing is best-effort by contract: any failure is one stderr line."""
    def wrap(self, *a, **kw):
        try:
            return fn(self, *a, **kw)
        except Exception as e:
            print(f"[trace: {fn.__name__} failed: {e}]", file=sys.stderr)
    return wrap


class Tracer:
    """Per-request Trace factory; hands out the shared no-op when disabled."""

    def __init__(self, root: str | None):
        self.root = Path(root).expanduser() if root else None
        self._seq = itertools.count(1)
        # one stamp per server start: directories sort chronologically and
        # never collide with an earlier run tracing into the same --trace-dir
        self._stamp = time.strftime("%Y%m%d-%H%M%S")
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            print(f"[trace: per-request dumps under {self.root}]", file=sys.stderr)

    def begin(self, endpoint: str, body, headers=None):
        if self.root is None:
            return NULL
        d = self.root / f"{self._stamp}-{next(self._seq):04d}-{endpoint}"
        return Trace(d, endpoint, body, headers)


class Trace:
    """One request's dump directory. All hooks are no-throw."""

    def __init__(self, d: Path, endpoint: str, body, headers):
        self.dir = d
        self.t0 = time.time()
        self.n_out = 0  # choices dumped (n>1 -> output.txt, output.2.txt, ...)
        self.meta = {"endpoint": endpoint,
                     "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "stream": bool(isinstance(body, dict) and body.get("stream"))}
        self._begin(body, headers)

    @_safe
    def _begin(self, body, headers):
        if headers is not None:
            self.meta["headers"] = {k: ("<redacted>" if k.lower() in _REDACT else v)
                                    for k, v in headers.items()}
        self._write("request.json", _dumps(body))
        self._flush()

    # ---- hooks, in request-lifecycle order ----

    @_safe
    def rendered(self, tokenizer, msgs, tools, kwargs, ids):
        """The chat-template transaction: inputs (chat.json) and the exact
        prompt the model will consume (prompt.txt)."""
        self._write("chat.json", _dumps({"messages": msgs, "tools": tools,
                                         "chat_template_kwargs": kwargs}))
        self._write("prompt.txt", tokenizer.decode(ids))
        self.meta["prompt_tokens"] = len(ids)
        self._flush()

    @_safe
    def sse(self, frame: str):
        self._write("sse.log", frame, mode="a")

    @_safe
    def finish(self, reason):
        # protocol-level reason ("tool_calls") vs the engine's ("stop") in done
        self.meta["protocol_finish"] = reason
        self._flush()

    @_safe
    def done(self, done):
        """The raw generation result, before any protocol parsing."""
        if not done:  # stream broke off before its done event (disconnect)
            self.meta["aborted"] = True
            self._flush()
            return
        self.n_out += 1
        name = "output.txt" if self.n_out == 1 else f"output.{self.n_out}.txt"
        self._write(name, done.get("text") or "")
        self.meta["finish_reason"] = done.get("finish_reason")
        self.meta["usage"] = done.get("usage")
        self._flush()

    @_safe
    def response(self, obj):
        self._write("response.json", _dumps(obj))
        self._flush()

    @_safe
    def error(self, msg, status=None):
        self.meta["error"] = str(msg)
        if status is not None:
            self.meta["status"] = status
        self._flush()

    def framer(self, tr):
        """Wrap a protocol SSE framer so streams trace with no _stream changes."""
        return _TeeFramer(tr, self)

    # ---- plumbing ----

    def _write(self, name: str, text: str, mode: str = "w"):
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / name, mode, encoding="utf-8") as f:
            f.write(text)

    def _flush(self):
        self.meta["dur_s"] = round(time.time() - self.t0, 3)
        self._write("meta.json", _dumps(self.meta))


class _TeeFramer:
    """Delegates the framer interface (start/delta/finish/end/tail/error),
    teeing every frame into sse.log and the done event into output.txt."""

    def __init__(self, tr, trace: Trace):
        self._tr, self._t = tr, trace

    def _tee(self, frames):
        for s in frames:
            self._t.sse(s)
            yield s

    def start(self):
        return self._tee(self._tr.start())

    def delta(self, val):
        return self._tee(self._tr.delta(val))

    def finish(self, reason):
        self._t.finish(reason)
        return self._tee(self._tr.finish(reason))

    def end(self, done):
        self._t.done(done)
        return self._tee(self._tr.end(done))

    def tail(self):
        return self._tee(self._tr.tail())

    def error(self, msg):
        self._t.error(msg)
        return self._tee(self._tr.error(msg))


class _NullTrace:
    """--trace-dir unset: every hook a no-op, framer passes through untouched."""

    def rendered(self, *a, **kw):
        pass

    def sse(self, *a, **kw):
        pass

    def finish(self, *a, **kw):
        pass

    def done(self, *a, **kw):
        pass

    def response(self, *a, **kw):
        pass

    def error(self, *a, **kw):
        pass

    def framer(self, tr):
        return tr


NULL = _NullTrace()
