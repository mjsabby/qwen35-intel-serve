"""Split Qwen's ``<think>...</think>`` reasoning from visible content."""
from __future__ import annotations

OPEN, CLOSE = "<think>", "</think>"


def prompt_opens_thinking(tokenizer, ids: list[int]) -> bool:
    """Whether the rendered generation prompt ends inside ``<think>``."""
    if not ids:
        return False
    tail = tokenizer.decode(ids[-8:])
    return OPEN in tail and tail.rfind(OPEN) > tail.rfind(CLOSE)


def _partial_len(buf: str, marker: str) -> int:
    n = min(len(buf), len(marker) - 1)
    while n:
        if buf.endswith(marker[:n]):
            return n
        n -= 1
    return 0


class ThinkingSplitter:
    """Incremental reasoning/content splitter with partial-marker holdback."""

    def __init__(self, open_: bool = False):
        self.state = "open" if open_ else "content"
        self.buf = ""

    def feed(self, text: str) -> tuple[str, str]:
        self.buf += text
        reasoning, content = "", ""
        while True:
            marker = CLOSE if self.state == "open" else OPEN
            at = self.buf.find(marker)
            if at >= 0:
                if self.state == "open":
                    reasoning += self.buf[:at]
                    self.state = "content"
                else:
                    content += self.buf[:at]
                    self.state = "open"
                self.buf = self.buf[at + len(marker):]
                continue
            hold = _partial_len(self.buf, marker)
            ready = self.buf[:len(self.buf) - hold] if hold else self.buf
            self.buf = self.buf[len(self.buf) - hold:] if hold else ""
            if self.state == "open":
                reasoning += ready
            else:
                content += ready
            return reasoning, content

    def flush(self) -> tuple[str, str]:
        rest, self.buf = self.buf, ""
        return (rest, "") if self.state == "open" else ("", rest)


def split_thinking(text: str, open_: bool = False) -> tuple[str, str]:
    splitter = ThinkingSplitter(open_)
    r1, c1 = splitter.feed(text)
    r2, c2 = splitter.flush()
    return (r1 + r2).strip(), (c1 + c2).strip()


def split_stream(gen, open_: bool = False):
    splitter = ThinkingSplitter(open_)
    for event in gen:
        if event["type"] != "piece":
            reasoning, content = splitter.flush()
            if reasoning:
                yield "reason", reasoning
            if content:
                yield "piece", {"type": "piece", "text": content}
            yield "done", event
            return
        reasoning, content = splitter.feed(event["text"])
        if reasoning:
            yield "reason", reasoning
        if content:
            out = {"type": "piece", "text": content}
            if "logprobs" in event:
                out["logprobs"] = event["logprobs"]
            yield "piece", out
    reasoning, content = splitter.flush()
    if reasoning:
        yield "reason", reasoning
    if content:
        yield "piece", {"type": "piece", "text": content}
