"""Classic draft-model speculative decoding: an independent SMALL model drafts
for a BIG target (distinct from the MTP head in spec.py). Both are full Engines
sharing the vocab/tokenizer; the draft self-decodes nd tokens, the target
batch-verifies them in ONE forward, and target-sampling acceptance keeps the
matching prefix (temp 0 -> byte-exact greedy of the target).

VRAM: two full models must fit the 2x32.5 GB budget (e.g. 12B target + E2B draft;
31B + E2B does not). Both models' KV caches stay synchronized to prompt+committed,
so they roll back to the same length. Cross-turn prefix reuse comes free via
Engine.ensure on both.
"""
from __future__ import annotations

import time

import numpy as np

from .engine import Engine


class ClassicSpec:
    def __init__(self, target_model: str, draft_model: str, gpus: int = 2,
                 max_seq: int = 65536, chunk: int = 1024, q8: bool = False,
                 verbose: bool = False, prewarm: bool = True,
                 seal_allocations: bool | int = True):
        self.target = Engine(target_model, gpus=gpus, max_seq=max_seq, chunk=chunk, q8=q8,
                             flash_prefill=True, verbose=verbose,
                             prewarm=prewarm,
                             seal_allocations=seal_allocations)
        self.draft = Engine(draft_model, gpus=gpus, max_seq=max_seq, chunk=chunk, q8=q8,
                            flash_prefill=True, verbose=verbose,
                            prewarm=prewarm,
                            seal_allocations=seal_allocations)
        if self.target.vocab != self.draft.vocab:
            raise ValueError(f"vocab mismatch: target {self.target.vocab} vs draft "
                             f"{self.draft.vocab} (draft must share the target's tokenizer)")
        self.model = target_model
        self.vocab = self.target.vocab
        self.max_seq = max_seq
        self._L = self.target._L  # lib handle for the piece table (response_format grammar)

    def close(self):
        for e in (getattr(self, "target", None), getattr(self, "draft", None)):
            if e is not None:
                e.close()

    def __del__(self):
        self.close()


def classic_spec_stream(cs: ClassicSpec, tokenizer, prompt_ids: list[int], gp, nd: int = 4,
                        grammar=None):
    """Yields the same events as serve.generate.stream_generate. `nd` = drafts/round.

    `grammar` (optional): a host-side mask/accept constraint (the forced
    tool-call-name FSM). Both the draft argmax and the target sample run
    host-side here, so the mask applies to both with no device support: the
    target is always masked (which alone makes the output obey the grammar —
    an illegal draft cannot match a masked target), and the draft too when the
    grammar is snapshot-able (rolled back around the speculative chain), for a
    higher accept rate in the forced region. temp 0 stays bit-exact to plain
    masked greedy of the target."""
    from .detok import IncrementalDetok, StopStrings
    from .sampler import Sampler

    sampler = Sampler(gp.sampling)

    def gmask():
        return grammar.mask(cs.vocab) if grammar is not None else None

    can_snap = grammar is not None and hasattr(grammar, "snapshot")
    detok = IncrementalDetok(tokenizer)
    stops = StopStrings(gp.stop_strings)
    stop_ids, max_tokens = gp.stop_ids, gp.max_tokens

    t0 = time.perf_counter()
    tlog = cs.target.ensure(prompt_ids)   # target prefill (reuses LCP), last-pos logits
    cs.draft.ensure(prompt_ids)           # draft prefill (its own cache)
    t_first = time.perf_counter()

    recent = list(prompt_ids)
    out_ids: list[int] = []
    pieces: list[str] = []
    all_logprobs = [] if gp.sampling.top_logprobs > 0 else None
    lp_buf: list = []
    finish = "length"

    pending, pending_lp = sampler.sample(tlog, recent, mask=gmask())  # first target token

    def emit(tid, lp):
        nonlocal finish
        if tid in stop_ids:
            finish = "stop"
            return True, None
        out_ids.append(tid)
        recent.append(tid)
        if grammar is not None:  # committing a token advances the FSM
            grammar.accept(tid)
        if all_logprobs is not None and lp is not None:
            all_logprobs.append(lp)
            lp_buf.append(lp)
        piece, hit = stops.feed(detok.put(tid))
        if hit:
            finish = "stop"
        return hit, piece

    def piece_ev(piece):
        nonlocal lp_buf
        ev = {"type": "piece", "text": piece}
        if all_logprobs is not None:
            ev["logprobs"], lp_buf = lp_buf, []
        return ev

    done = False
    accepted_total = drafted_total = rounds = 0
    while len(out_ids) < max_tokens and not done:
        stop, piece = emit(pending, pending_lp)  # committed[0]
        if piece:
            pieces.append(piece)
            yield piece_ev(piece)
        if stop or len(out_ids) >= max_tokens:
            break

        # draft nd tokens: the draft consumes `pending` then self-decodes greedily
        # (masked argmax in the forced region; the FSM is walked speculatively
        # then restored to the committed state for the accept pass below)
        L = len(cs.target.tokens)              # == len(cs.draft.tokens) (synchronized)
        snap = grammar.snapshot() if can_snap else None
        dl = cs.draft.step(pending)
        drafts = []
        for _ in range(nd):
            dm = gmask() if can_snap else None
            d = int(np.argmax(np.where(dm, dl, -np.inf))) if dm is not None else int(np.argmax(dl))
            drafts.append(d)
            if can_snap:
                grammar.accept(d)
            dl = cs.draft.step(d)
        if can_snap:
            grammar.restore(snap)

        # target verifies [pending, drafts...] in one forward -> per-position rows
        rows = cs.target.forward_all([pending] + drafts)  # [nd+1, vocab]

        rounds += 1
        drafted_total += len(drafts)
        accepted = 0
        t, t_lp = sampler.sample(rows[0], recent, mask=gmask())
        while accepted < nd and drafts[accepted] == t:
            stop, piece = emit(drafts[accepted], t_lp)
            if piece:
                pieces.append(piece)
                yield piece_ev(piece)
            if stop:
                done = True
                break
            accepted += 1
            if len(out_ids) >= max_tokens:
                done = True
                break
            t, t_lp = sampler.sample(rows[accepted], recent, mask=gmask())

        # keep pending + accepted drafts (1+accepted); roll BOTH caches back in sync
        cs.target.set_cache_len(L + 1 + accepted)
        cs.draft.set_cache_len(L + 1 + accepted)
        accepted_total += accepted
        pending, pending_lp = int(t), t_lp

    tail = ""
    if finish != "stop":
        p, _ = stops.feed(detok.flush())
        tail = p + stops.flush()
    if tail:
        pieces.append(tail)
        yield piece_ev(tail)

    t_end = time.perf_counter()
    n_out = len(out_ids)
    yield {"type": "done", "finish_reason": finish, "text": "".join(pieces),
           "out_ids": out_ids, "logprobs": all_logprobs,
           "usage": {
               "prompt_tokens": len(prompt_ids), "completion_tokens": n_out,
               "total_tokens": len(prompt_ids) + n_out, "prompt_tokens_reused": 0,
               "ttft_s": round(t_first - t0, 4),
               "prefill_tok_s": round(len(prompt_ids) / (t_first - t0), 2)
               if prompt_ids and t_first > t0 else None,
               "decode_tok_s": round((n_out - 1) / (t_end - t_first), 2)
               if n_out > 1 and t_end > t_first else None,
               "spec_drafted": drafted_total, "spec_accepted": accepted_total,
               "spec_accept_rate": round(accepted_total / drafted_total, 4)
               if drafted_total else None,
               "spec_rounds": rounds}}
