"""Qwen3.5/3.6 in-checkpoint MTP decoding over libqwen-intel-serve.so.

SpecEngine.prefill(ids) -> next-token logits; SpecEngine.round(k) ->
(committed_tokens, n_accepted). The draft is the checkpoint's ``mtp.*``
decoder layer/head, with its own KV cache and Qwen target-hidden pairing. The
target verifies a block with the fast oneDNN prefill tier by default, which
reproduces sequential T=1 decode row by row (row-invariant GEMMs, the decode
attention kernel per row) -- bitwise where T=1 projections also run on oneDNN
(hidden >= 4096); ``fast_verify=False`` selects tiled matmuls instead. Partial
rejection rewinds only the recurrent DeltaNet state and replays it over the
accepted rows, so the committed cache matches what the verify computed for
them -- for plain greedy on 9B/27B, exactly plain decoding.

The optional ``assistant_model`` argument is a hidden compatibility field;
production MTP comes from the base checkpoint itself.
"""
from __future__ import annotations

import ctypes

import numpy as np

from .engine import _find_lib, open_error


class SpecEngine:
    def __init__(self, base_model: str, assistant_model: str | None = None, gpus: int = 2,
                 max_seq: int = 65536, chunk: int = 1024, q8: bool = False,
                 fast_verify: bool = True, verbose: bool = False,
                 lib: str | None = None, prewarm: bool = True,
                 seal_allocations: bool | int = True, vision: bool = False):
        # vision defaults off: media is rejected with speculative decoding, so
        # the tower would only cost ~1.2 GiB of device 0 that the caches can use.
        L = ctypes.CDLL(_find_lib(lib))
        L.oracle_last_error.restype = ctypes.c_char_p
        L.oracle_spec_open.restype = ctypes.c_void_p
        L.oracle_spec_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
                                       ctypes.c_int64, ctypes.c_int64] + [ctypes.c_int] * 4
        L.oracle_spec_close.argtypes = [ctypes.c_void_p]
        L.oracle_spec_vocab.restype = ctypes.c_int64
        L.oracle_spec_vocab.argtypes = [ctypes.c_void_p]
        L.oracle_spec_prefill.restype = ctypes.c_int64
        L.oracle_spec_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
                                          ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
        L.oracle_spec_reprefill.restype = ctypes.c_int64
        L.oracle_spec_reprefill.argtypes = [ctypes.c_void_p, ctypes.c_int64,
                                            ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
                                            ctypes.POINTER(ctypes.c_float)]
        L.oracle_spec_round.restype = ctypes.c_int
        L.oracle_spec_round.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int),
                                        ctypes.POINTER(ctypes.c_float)]
        # sampling-preserving accept (caller owns the sampler)
        L.oracle_spec_set_pending.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        L.oracle_spec_draft.restype = ctypes.c_int
        L.oracle_spec_draft.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)]
        L.oracle_spec_draft_greedy.restype = ctypes.c_int
        L.oracle_spec_draft_greedy.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                               ctypes.POINTER(ctypes.c_int32),
                                               ctypes.POINTER(ctypes.c_int32)]
        # step-wise draft (Leviathan rejection sampling: caller samples the chain)
        L.oracle_spec_has_draft_logits.restype = ctypes.c_int
        L.oracle_spec_has_draft_logits.argtypes = [ctypes.c_void_p]
        L.oracle_spec_draft_step.restype = ctypes.c_int
        L.oracle_spec_draft_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32,
                                             ctypes.POINTER(ctypes.c_float)]
        L.oracle_spec_verify.restype = ctypes.c_int
        L.oracle_spec_verify.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
                                         ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        L.oracle_spec_commit.restype = ctypes.c_int
        L.oracle_spec_commit.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32]
        L.oracle_spec_pending.restype = ctypes.c_int32
        L.oracle_spec_pending.argtypes = [ctypes.c_void_p]
        L.oracle_spec_rollback_limit.restype = ctypes.c_int64
        L.oracle_spec_rollback_limit.argtypes = [ctypes.c_void_p]
        L.oracle_spec_free_mem.restype = ctypes.c_int64
        L.oracle_spec_free_mem.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.oracle_spec_seal_allocs.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._L = L
        self._q8 = bool(q8)
        self.base_model = base_model
        self.model = base_model  # uniform with Engine.model (server helpers read .model)
        self._h = L.oracle_spec_open(
            base_model.encode(), assistant_model.encode() if assistant_model else b"",
            gpus, max_seq, chunk, int(q8), int(fast_verify), int(verbose), int(vision))
        if not self._h:
            raise RuntimeError(open_error(L.oracle_last_error().decode(), max_seq))
        self.vocab = L.oracle_spec_vocab(self._h)
        self.gpus = gpus
        self.max_seq = max_seq  # uniform with Engine.max_seq (prompt-length guard)
        self._logits = np.empty(self.vocab, dtype=np.float32)
        self._k_cap = 32
        self._committed = (ctypes.c_int32 * (self._k_cap + 1))()
        self._nc = ctypes.c_int()
        self._drafts = (ctypes.c_int32 * self._k_cap)()
        self._best = (ctypes.c_int32 * (self._k_cap + 1))()
        self._rows = np.empty((self._k_cap + 1, self.vocab), dtype=np.float32)
        self._drow = np.empty(self.vocab, dtype=np.float32)  # one draft-logits row
        # Step-wise draft support: the E-series masked-embedder head never
        # materializes full draft logits, so Leviathan falls back there.
        self.has_draft_logits = bool(L.oracle_spec_has_draft_logits(self._h))
        # ids currently materialized in the base cache, or None if unknown (force a
        # full re-prefill). Ring caches bound how far back a reuse may roll (the
        # plain engine's constraint); prefill() guards with _rollback_limit.
        # spec_stream sets this on clean completion / None on interrupt.
        self.tokens: list[int] | None = None
        self.reused = 0
        self._rollback_limit = int(L.oracle_spec_rollback_limit(self._h))
        if prewarm:
            self.prewarm_scratch()
        if seal_allocations:
            mode = 2 if seal_allocations is True else int(seal_allocations)
            self.seal_allocs(mode)

    def prewarm_scratch(self) -> None:
        """Grow the spec base's forward scratch to worst case (covers the verify
        attention, which runs the base forward)."""
        self._L.oracle_spec_prewarm_scratch.restype = ctypes.c_int
        self._L.oracle_spec_prewarm_scratch.argtypes = [ctypes.c_void_p]
        if self._L.oracle_spec_prewarm_scratch(self._h) != 0:
            raise RuntimeError(self._L.oracle_last_error().decode())

    def seal_allocs(self, mode: int = 1) -> None:
        """Arm the same post-load device-allocation seal as the plain engine."""
        self._L.oracle_spec_seal_allocs(self._h, int(mode))

    def free_mem(self) -> list[int]:
        """VRAM left per device after load (see Engine.free_mem)."""
        return [int(self._L.oracle_spec_free_mem(self._h, d)) for d in range(self.gpus)]

    def close(self):
        if getattr(self, "_h", None):
            self._L.oracle_spec_close(self._h)
            self._h = None

    def __del__(self):
        self.close()

    def invalidate(self) -> None:
        """Mark the base cache state unknown -> next prefill re-prefills in full."""
        self.tokens = None

    def prefill(self, ids: list[int]) -> np.ndarray:
        """Prefill `ids`, reusing the longest common prefix with the cache when
        the state is known and the rollback stays within the sliding ring
        (mirrors Engine.ensure; farther back -> full re-prefill). Returns
        first-token logits and leaves the cache holding exactly `ids`.

        `self.tokens` tracks a PREFIX of what the cache holds, not necessarily
        all of it: a generation that is cancelled mid-flight (client disconnect
        -> GeneratorExit) or that commits a stop token leaves the real head
        further along than we recorded. Reuse stays correct either way, but the
        rollback distance we compute from it is then an under-estimate, and the
        base's ring guard rejects the reprefill. base_reprefill_for_draft checks
        that precondition before touching the cache and throws, so the
        documented remedy — retry as a full prefill — is safe here."""
        try:
            return self._prefill(ids, reuse=True)
        except RuntimeError as e:
            if "rollback" not in str(e):
                raise
            self.tokens = None
            return self._prefill(ids, reuse=False)

    def _prefill(self, ids: list[int], reuse: bool) -> np.ndarray:
        ids = list(ids)
        if not ids:
            raise ValueError("empty prompt")
        if len(ids) > self.max_seq:  # mirrors Engine.ensure — a clear Python
            raise ValueError(       # error beats the C++ "gpu forward: exceeds max_seq"
                f"prompt of {len(ids)} exceeds max_seq {self.max_seq}")
        out = self._logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        common = 0
        if self.tokens and reuse:
            for a, b in zip(self.tokens, ids):
                if a != b:
                    break
                common += 1
            if common == len(ids):  # identical prompt: re-forward the last token
                common -= 1
            # Ring guard: rolling back past the ring would attend evicted keys.
            if len(self.tokens) - common > self._rollback_limit:
                common = 0
        # Compute the FINAL prompt position via the T==1 path in every case — the
        # prefill kernels differ from decode (q8 M-dependent; bf16 flash-prefill
        # DPAS vs GEMV). Matches Engine.ensure so plain == spec parity holds and
        # warm reuse == cold prefill (see gpu-q8-tier). No-op where prefill==decode.
        split_last = (len(ids) - max(common, 0)) > 1
        if common <= 0:
            head = ids[:-1] if split_last else ids
            arr = (ctypes.c_int32 * len(head))(*head)
            r = self._L.oracle_spec_prefill(self._h, arr, len(head), out)
            self.reused = 0
        else:
            tail = ids[common:]
            body = tail[:-1] if split_last else tail
            arr = (ctypes.c_int32 * len(body))(*body)
            r = self._L.oracle_spec_reprefill(self._h, common, arr, len(body), out)
            self.reused = common
        if split_last and r >= 0:  # append the final token via the T==1 kernel
            last = (ctypes.c_int32 * 1)(ids[-1])
            r = self._L.oracle_spec_reprefill(self._h, len(ids) - 1, last, 1, out)
        if r < 0:
            raise RuntimeError(f"spec_prefill: {self._L.oracle_last_error().decode()}")
        self.tokens = ids  # provisional (prompt); generation extends / invalidates
        return self._logits

    def round(self, k: int) -> tuple[list[int], int]:
        """One greedy round (device-side argmax throughout): returns the
        committed tokens (pending lead + accepted drafts) and n_accepted."""
        if k > self._k_cap:
            raise ValueError(f"k={k} exceeds cap {self._k_cap}")
        acc = self._L.oracle_spec_round(self._h, int(k), self._committed,
                                        ctypes.byref(self._nc), None)
        if acc < 0:
            raise RuntimeError(f"spec_round: {self._L.oracle_last_error().decode()}")
        n = self._nc.value
        return [self._committed[i] for i in range(n)], acc

    # ---- sampling-preserving accept: caller runs the accept rule (see spec_stream) ----
    def set_pending(self, token: int) -> None:
        self._L.oracle_spec_set_pending(self._h, int(token))

    def draft(self, k: int):
        """Draft k tokens + verify. Returns (drafts[k], rows[(k+1), vocab]) where
        row j is the target distribution AFTER block[j] (block = [pending]+drafts).
        rows is a view into a reused buffer — consume before the next draft()."""
        if k > self._k_cap:
            raise ValueError(f"k={k} exceeds cap {self._k_cap}")
        r = self._L.oracle_spec_draft(self._h, int(k), self._drafts,
                                      self._rows.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if r < 0:
            raise RuntimeError(f"spec_draft: {self._L.oracle_last_error().decode()}")
        return [self._drafts[i] for i in range(k)], self._rows[:k + 1]

    def draft_greedy(self, k: int) -> tuple[list[int], list[int]]:
        """draft() for plain greedy decoding: (drafts[k], best[k+1]) where
        best[j] is the target's greedy token after block[j], argmax'd on the
        device -- the same ids argmax(rows[j]) gives, with no logits moved."""
        if k > self._k_cap:
            raise ValueError(f"k={k} exceeds cap {self._k_cap}")
        if self._L.oracle_spec_draft_greedy(self._h, int(k), self._drafts, self._best) < 0:
            raise RuntimeError(f"spec_draft: {self._L.oracle_last_error().decode()}")
        return [self._drafts[i] for i in range(k)], [self._best[i] for i in range(k + 1)]

    def draft_step(self, i: int, tok: int) -> np.ndarray:
        """Advance the draft chain by `tok` (i==0: the pending lead) and return
        the assistant's next-token logits. The caller samples the chain
        (Leviathan) instead of the C++ argmax. Returns a view into a reused
        buffer — consume before the next call."""
        r = self._L.oracle_spec_draft_step(self._h, int(i), int(tok),
                                           self._drow.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if r < 0:
            raise RuntimeError(f"spec_draft_step: {self._L.oracle_last_error().decode()}")
        return self._drow

    def verify(self, drafts: list[int]) -> np.ndarray:
        """Verify caller-chosen drafts ([pending]+drafts, one base forward).
        Returns the (k+1, vocab) target rows like draft() — a reused view."""
        k = len(drafts)
        if k > self._k_cap:
            raise ValueError(f"k={k} exceeds cap {self._k_cap}")
        arr = (ctypes.c_int32 * k)(*drafts)
        r = self._L.oracle_spec_verify(self._h, arr, k,
                                       self._rows.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if r < 0:
            raise RuntimeError(f"spec_verify: {self._L.oracle_last_error().decode()}")
        return self._rows[:k + 1]

    def commit(self, accepted: int, next_pending: int) -> None:
        if self._L.oracle_spec_commit(self._h, int(accepted), int(next_pending)) < 0:
            raise RuntimeError(f"spec_commit: {self._L.oracle_last_error().decode()}")


def leviathan_accept(sampler, p_cand, p_probs, q_cand, q_probs, x: int) -> tuple[bool, int]:
    """One Leviathan (speculative rejection-sampling) step. The draft proposed
    x by sampling its distribution q; the target's distribution is p (both are
    dist() results — the SAME filter pipeline). Accept x with probability
    min(1, p(x)/q(x)); on reject, resample from the normalized residual
    max(p - q, 0) — the classic construction whose output is distributed
    exactly as a direct sample of p, for ANY proposal q (verified by the
    distribution-preservation gate in serve_tests). Expected acceptance is
    1 - TV(p, q), strictly above the sample-and-match rule's hit rate.

    Consumes sampler.rng draws (one uniform; one choice on reject) — seeded
    runs stay reproducible. Returns (accepted, token): token == x when
    accepted, else the residual resample (always within p's support)."""
    ip = np.nonzero(p_cand == x)[0]
    px = float(p_probs[ip[0]]) if ip.size else 0.0
    qx = float(q_probs[np.nonzero(q_cand == x)[0][0]])  # > 0: x was sampled from q
    u = float(sampler.rng.random())
    if px > 0.0 and u * qx < px:  # u < min(1, px/qx), division-free
        return True, x
    qmap = {int(c): float(v) for c, v in zip(q_cand, q_probs)}
    r = np.array([max(0.0, float(pv) - qmap.get(int(c), 0.0))
                  for c, pv in zip(p_cand, p_probs)], dtype=np.float64)
    s = float(r.sum())
    if s <= 0.0:  # p <= q everywhere on support => p == q; residual degenerates to p
        r = np.asarray(p_probs, dtype=np.float64)
        s = float(r.sum())
    t = int(p_cand[int(sampler.rng.choice(p_cand.size, p=r / s))])
    return False, t


def spec_stream(spec: SpecEngine, tokenizer, prompt_ids: list[int], gp, k: int = 4,
                draft_temp_scale: float | None = None, grammar=None):
    """Distribution-preserving speculative generation, yielding the same events as
    serve.generate.stream_generate ({"type":"piece"} / {"type":"done"}).

    Accept rule: LEVIATHAN rejection sampling when the assistant can export
    draft logits (dense heads; temperature > 0, no top_logprobs) — the draft
    chain is SAMPLED from its own filtered distribution q (same pipeline as the
    target's p), each drafted x is accepted with prob min(1, p(x)/q(x)), and a
    reject resamples the residual max(p-q, 0). Distribution-preserving for any
    q with expected acceptance 1 - TV(p, q) — strictly above the older
    sample-and-match rule, which needed the target SAMPLE to land exactly on
    the draft token. Fallbacks keep the older rule (sample each target row,
    keep the matching draft prefix): temperature 0 (reduces to byte-exact
    greedy == plain decode), top_logprobs requests, and masked-embedder
    (E-series) assistants.

    `grammar` (optional): a host-side mask/accept constraint — currently the
    forced tool-call-name FSM (serve.tool_grammar.ToolNameGrammar). ALL token
    decisions on this path are host-side (the C ABI only returns logit rows),
    so the mask needs no device support: it is applied to the target
    distribution in every path (which alone makes the OUTPUT obey it — an
    illegal draft can never match a masked target/accept), and to the draft
    distribution too when the grammar is snapshot-able (higher acceptance in
    the forced region). The FSM advances over committed tokens via accept();
    the speculative draft chain is snapshot()/restore()d around, so a rejected
    draft rolls the FSM back. C-ABI grammars (response_format JSON/schema) are
    rejected upstream (SpecUnsupported), not here."""
    import time

    from .detok import IncrementalDetok, StopStrings
    from .sampler import Sampler

    sampler = Sampler(gp.sampling)

    def gmask():
        return grammar.mask(spec.vocab) if grammar is not None else None

    # draft-side masking needs to advance the FSM speculatively then roll back;
    # only a snapshot-able grammar can. Without it, only the target/accept side
    # is masked (still correct — illegal drafts cannot match — just lower accept).
    can_snap = grammar is not None and hasattr(grammar, "snapshot")
    detok = IncrementalDetok(tokenizer)
    # Leviathan proposal sharpening: the draft chain may sample from a
    # temperature-scaled q — correctness holds for ANY proposal (the accept
    # ratio and residual use q's true values); the scale only tunes WHERE the
    # chain walks (1.0 = the target's filters; ->0 = the argmax chain).
    dsampler = sampler
    if draft_temp_scale is not None and draft_temp_scale != 1.0:
        from dataclasses import replace as _dc_replace

        dsampler = Sampler(_dc_replace(gp.sampling,
                                       temperature=gp.sampling.temperature * draft_temp_scale))
    stops = StopStrings(gp.stop_strings)
    stop_ids = gp.stop_ids
    max_tokens = gp.max_tokens

    t0 = time.perf_counter()
    logits = spec.prefill(prompt_ids)
    t_first = time.perf_counter()

    recent = list(prompt_ids)
    out_ids: list[int] = []
    pieces: list[str] = []
    all_logprobs = [] if gp.sampling.top_logprobs > 0 else None
    lp_buf: list = []  # per-token logprobs since the last emitted piece
    finish = "length"

    pending, pending_lp = sampler.sample(logits, recent, mask=gmask())  # first token
    spec.set_pending(pending)

    def emit(tid, lp):
        """Append tid (+ its logprob), buffer its piece; return (stop, piece).
        Committing a token advances the grammar FSM (accept) — this is the one
        choke point for committed tokens, so masks at later positions follow."""
        nonlocal finish
        if tid in stop_ids:
            finish = "stop"
            return True, None
        out_ids.append(tid)
        recent.append(tid)
        if grammar is not None:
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

    use_lev = (getattr(spec, "has_draft_logits", False) and gp.sampling.temperature > 0
               and gp.sampling.top_logprobs == 0)
    device_greedy = grammar is None and sampler.plain_greedy
    done = False
    accepted_total = drafted_total = rounds = 0
    while len(out_ids) < max_tokens and not done:
        stop, piece = emit(pending, pending_lp)  # committed[0] for this round
        if piece:
            pieces.append(piece)
            yield piece_ev(piece)
        if stop:
            break
        if len(out_ids) >= max_tokens:
            break

        if use_lev:
            # Sample the draft chain from its own filtered distributions; the
            # rep-penalty context mirrors the accept phase (recent + accepted
            # prefix), so q_i and p_i see identical filters.
            drafts: list[int] = []
            qdists = []
            rec_d = list(recent)
            tok = pending
            # snapshot the FSM, walk it through the draft chain to mask each
            # q_i, then restore to the committed state for the accept pass.
            snap = grammar.snapshot() if can_snap else None
            for i in range(k):
                dm = gmask() if can_snap else None
                q_cand, q_probs = dsampler.dist(spec.draft_step(i, tok), rec_d, mask=dm)
                tok = dsampler.pick(q_cand, q_probs)
                drafts.append(tok)
                qdists.append((q_cand.copy(), q_probs.copy()))
                rec_d.append(tok)
                if can_snap:
                    grammar.accept(tok)
            if can_snap:
                grammar.restore(snap)
            rows = spec.verify(drafts)
            rounds += 1
            drafted_total += k
            accepted = 0
            t = None
            while accepted < k:
                x = drafts[accepted]
                # gmask() here reads the FSM at the same state the draft saw at
                # position `accepted` (emit() advanced it in lockstep below), so
                # p and q share support and the residual max(p-q,0) is valid.
                p_cand, p_probs = sampler.dist(rows[accepted], recent, mask=gmask())
                ok, tok = leviathan_accept(sampler, p_cand, p_probs,
                                           qdists[accepted][0], qdists[accepted][1], x)
                if not ok:
                    t = tok  # residual correction leads the next round
                    break
                stop, piece = emit(x, None)
                if piece:
                    pieces.append(piece)
                    yield piece_ev(piece)
                if stop:  # stop token/string: do NOT count it as accepted
                    done = True
                    break
                accepted += 1
                if len(out_ids) >= max_tokens:
                    done = True
                    break
            if t is None:  # all accepted (bonus, row k) or done (pending unused)
                t, _ = sampler.sample(rows[accepted], recent, mask=gmask())
            spec.commit(accepted, int(t))
            accepted_total += accepted
            pending, pending_lp = int(t), None
        else:
            # Fallback: the C++/argmax drafts are unmasked, but the target is
            # host-sampled UNDER the mask, so an illegal draft can never equal
            # it and is always rejected -> the committed output still obeys the
            # grammar (temp 0 stays bit-exact to plain masked greedy). Plain
            # greedy needs only each target row's argmax, so it is taken on the
            # device and no logit rows cross PCIe.
            if device_greedy:
                drafts, best = spec.draft_greedy(k)
            else:
                drafts, rows = spec.draft(k)

            def target(j):
                if device_greedy:
                    return best[j], None
                return sampler.sample(rows[j], recent, mask=gmask())
            rounds += 1
            drafted_total += len(drafts)
            accepted = 0
            t, t_lp = target(0)  # target after pending (row 0)
            while accepted < k and drafts[accepted] == t:
                stop, piece = emit(drafts[accepted], t_lp)
                if piece:
                    pieces.append(piece)
                    yield piece_ev(piece)
                if stop:  # stop token/string: do NOT count it as accepted
                    done = True
                    break
                accepted += 1
                if len(out_ids) >= max_tokens:
                    done = True
                    break
                t, t_lp = target(accepted)  # next target (bonus at accepted==k)
            spec.commit(accepted, int(t))  # t = correction (mismatch) or bonus (all accepted)
            accepted_total += accepted
            pending, pending_lp = int(t), t_lp
        # Keep the cache-prefix record current as we go. A client disconnect
        # raises GeneratorExit at one of the yields above and this function
        # never reaches its tail, so recording only at the end would leave
        # `tokens` at the bare prompt while the cache head sat a whole
        # generation further on — and the next request's rollback guard would
        # under-measure by exactly that much (see SpecEngine.prefill).
        spec.tokens = list(prompt_ids) + out_ids

    tail = ""
    if finish != "stop":
        p, _ = stops.feed(detok.flush())
        tail = p + stops.flush()
    if tail:
        pieces.append(tail)
        yield piece_ev(tail)

    t_end = time.perf_counter()
    n_out = len(out_ids)
    # Clean completion: record the full conversation so the next request reuses
    # it. Interrupted runs are covered by the per-round update in the loop; a
    # committed stop token can still leave the real head a token or two beyond
    # this, which is a valid cache prefix and well inside the ring — and
    # SpecEngine.prefill retries as a full prefill if it ever is not.
    spec.tokens = list(prompt_ids) + out_ids
    usage = {
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": n_out,
        "total_tokens": len(prompt_ids) + n_out,
        "prompt_tokens_reused": getattr(spec, "reused", 0),
        "ttft_s": round(t_first - t0, 4),
        "prefill_tok_s": round((len(prompt_ids) - getattr(spec, "reused", 0)) / (t_first - t0), 2)
        if len(prompt_ids) > getattr(spec, "reused", 0) and t_first > t0 else None,
        "decode_tok_s": round((n_out - 1) / (t_end - t_first), 2)
        if n_out > 1 and t_end > t_first else None,
        "spec_drafted": drafted_total,
        "spec_accepted": accepted_total,
        "spec_accept_rate": round(accepted_total / drafted_total, 4)
        if drafted_total else None,
        "spec_rounds": rounds,
    }
    yield {"type": "done", "finish_reason": finish, "text": "".join(pieces),
           "out_ids": out_ids, "usage": usage, "logprobs": all_logprobs}


def spec_greedy(spec: SpecEngine, prompt_ids: list[int], max_tokens: int, k: int,
                stop_ids: set[int]):
    """Greedy speculative generation. Yields committed token ids; returns
    (out_ids, accept_rate, rounds). Bit-identical to plain greedy decode."""
    spec.prefill(prompt_ids)
    out, accepted_total, drafted_total, rounds = [], 0, 0, 0
    while len(out) < max_tokens:
        committed, acc = spec.round(k)
        rounds += 1
        accepted_total += acc
        drafted_total += k
        stop = False
        for t in committed:
            if len(out) >= max_tokens or t in stop_ids:  # exclude stop token (matches plain)
                stop = True
                break
            out.append(t)
        if stop:
            break
    spec.tokens = list(prompt_ids) + out  # prefix of the cache -> safe to reuse
    rate = accepted_total / drafted_total if drafted_total else 0.0
    return out, rate, rounds
