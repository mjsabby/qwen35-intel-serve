"""Model-agnostic generation loop: ensure(prompt) -> [grammar mask] ->
sample -> stop checks -> incremental detok -> streamed events.

Yields dict events:
  {"type": "piece", "text": str}
  {"type": "done", "finish_reason": "stop"|"length", "text": str,
   "out_ids": [int], "usage": {...}, "logprobs": [TokenLogprobs]|None}
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .detok import IncrementalDetok, StopStrings
from .sampler import SampleParams, Sampler


@dataclass
class GenParams:
    sampling: SampleParams = field(default_factory=SampleParams)
    max_tokens: int = 1024
    stop_ids: set[int] = field(default_factory=set)
    stop_strings: list[str] = field(default_factory=list)


def stream_generate(engine, tokenizer, prompt_ids: list[int], gp: GenParams,
                    grammar=None, images=None, videos=None, audios=None):
    """grammar: optional object with .mask(vocab)->bool[np] and .accept(id).
    images/videos: decoded media for a multimodal prompt (the prompt_ids carry
    Qwen image/video-pad placeholders) — routes prefill through the fresh-cache
    vision path. Audio is passed through only to produce Qwen's explicit
    unsupported-capability error."""
    sampler = Sampler(gp.sampling)
    detok = IncrementalDetok(tokenizer)
    stops = StopStrings(gp.stop_strings)
    t0 = time.perf_counter()
    if images or videos or audios:
        logits = engine.prefill_media(prompt_ids, images, videos, audios)
        reused = 0
    else:
        reused = 0
        for a, b in zip(engine.tokens, prompt_ids):
            if a != b:
                break
            reused += 1
        logits = engine.ensure(prompt_ids)
    t_first = time.perf_counter()

    out_ids: list[int] = []
    pieces: list[str] = []
    all_logprobs = [] if gp.sampling.top_logprobs > 0 else None
    lp_buf: list = []  # per-token logprobs since the last emitted piece
    finish = "length"
    # Media expansion inserts image patches and video timestamps/frame blocks;
    # repetition penalties and usage must see the materialized sequence.
    materialized_prompt = list(engine.tokens)
    recent = list(materialized_prompt)

    for _ in range(gp.max_tokens):
        if len(engine.tokens) >= engine.max_seq:
            break
        mask = grammar.mask(engine.vocab) if grammar is not None else None
        tid, lp = sampler.sample(logits, recent, mask=mask)
        if tid in gp.stop_ids:
            finish = "stop"
            break
        out_ids.append(tid)
        recent.append(tid)
        if all_logprobs is not None:
            all_logprobs.append(lp)
            lp_buf.append(lp)
        if grammar is not None:
            grammar.accept(tid)
        emit, hit = stops.feed(detok.put(tid))
        if emit:
            pieces.append(emit)
            ev = {"type": "piece", "text": emit}
            if all_logprobs is not None:
                ev["logprobs"], lp_buf = lp_buf, []
            yield ev
        if hit:
            finish = "stop"
            break
        logits = engine.step(tid)

    tail, _ = (stops.feed(detok.flush()) if finish != "stop" else ("", False))
    tail += stops.flush() if finish != "stop" else ""
    if tail:
        pieces.append(tail)
        ev = {"type": "piece", "text": tail}
        if all_logprobs is not None and lp_buf:
            ev["logprobs"], lp_buf = lp_buf, []
        yield ev

    t_end = time.perf_counter()
    n_out = len(out_ids)
    n_prompt = len(materialized_prompt)
    n_prefill = n_prompt - reused
    usage = {
        "prompt_tokens": n_prompt,
        "completion_tokens": n_out,
        "total_tokens": n_prompt + n_out,
        "prompt_tokens_reused": reused,
        "ttft_s": round(t_first - t0, 4),
        "prefill_tok_s": round(n_prefill / (t_first - t0), 2) if n_prefill > 0 and t_first > t0 else None,
        "decode_tok_s": round((n_out - 1) / (t_end - t_first), 2) if n_out > 1 and t_end > t_first else None,
    }
    yield {"type": "done", "finish_reason": finish, "text": "".join(pieces),
           "out_ids": out_ids, "usage": usage, "logprobs": all_logprobs}
