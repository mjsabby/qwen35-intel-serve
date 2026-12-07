#!/usr/bin/env python3
"""Speculative-decoding exactness and throughput gate (in-checkpoint MTP).

Greedy MTP must emit exactly the tokens plain T=1 decoding emits: a verify
block reproduces sequential decode row by row (row-invariant oneDNN GEMMs,
the decode attention kernel per row), and a partial rejection rewinds only
the DeltaNet state over the accepted rows. This checks that end to end on real
chat prompts against a T=1 reference computed on the same loaded engine:

  rows    one verify block's logits == the T=1 logits, bitwise, and the first
          T=1 step after a partial-rejection rollback == the reference step;
          a round abandoned before its commit (client disconnect) leaves the
          next turn's logits bitwise unchanged
  stream  spec_stream tokens (the server/bench path; device-side argmax)
  round   SpecEngine.round tokens (oracle_spec_round)
  host    spec_stream with logit rows sampled on the host (a zero logit bias
          forces that path without changing any logit)

and reports decode tok/s for each draft length. Allocation sealing (mode 2)
stays armed throughout, so a buffer that grows at request time aborts.

    ./tools/spec_exact.sh --model Qwen/Qwen3.8-27B --tokens 144 --draft-k 4,8
    ./tools/spec_exact.sh --model Qwen/Qwen3.8-27B --depth 97000 --max-seq 98304
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from serve.chatlib import load_tokenizer, render
from serve.generate import GenParams
from serve.sampler import SampleParams
from serve.spec import SpecEngine, spec_stream

MODULE = '''import json, os, time

class Cache:
    def __init__(self, path, ttl=300):
        self.path = path
        self.ttl = ttl
        self.data = {}
        if os.path.exists(path):
            with open(path) as f:
                self.data = json.load(f)

    def get(self, key, default=None):
        item = self.data.get(key)
        if item is None:
            return default
        value, stamp = item
        if time.time() - stamp > self.ttl:
            del self.data[key]
            return default
        return value

    def put(self, key, value):
        self.data[key] = (value, time.time())

    def flush(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f)
        os.replace(tmp, self.path)
'''

# (thinking, text): code and reasoning accept well, code edits best, prose
# worst -- together they cover the acceptance range MTP sees in serving.
PROMPTS = {
    "code": (True,
             "Write a Python function `parse_duration(s: str) -> float` that "
             "parses ISO-8601 durations such as 'PT1H30M', 'P2DT3.5S' and "
             "'P1W' into seconds. Raise ValueError on malformed input. Include "
             "type hints, a docstring and five pytest unit tests."),
    "reasoning": (True,
                  "A tank has two inlet pipes and one drain. Pipe A alone "
                  "fills it in 6 hours, pipe B alone in 9 hours, and the drain "
                  "alone empties a full tank in 12 hours. All three are opened "
                  "on an empty tank, but after 2 hours pipe A is closed. How "
                  "long in total until the tank is full? Show the reasoning "
                  "step by step."),
    "code_edit": (False,
                  "Add precise type hints and a one-line docstring to every "
                  "method and function in this module. Change nothing else "
                  "and output the complete updated file.\n\n```python\n"
                  + MODULE + "```"),
    "prose": (False,
              "Explain how TCP congestion control works, covering slow start, "
              "congestion avoidance and fast recovery, in three concise "
              "paragraphs for a senior engineer."),
}


def filler(tokenizer, n: int) -> str:
    """About n tokens of distinct log lines to push a prompt deep."""
    line = ("Entry {i}: cycle {i} logged coolant flow, {j} intake sensors at "
            "nominal pressure, supervisor sign-off, no escalations. ")
    per = max(1, len(tokenizer(line.format(i=1000, j=3),
                               add_special_tokens=False)["input_ids"]))
    return "".join(line.format(i=i, j=i % 7 + 1) for i in range(n // per))


def first_diff(a: list[int], b: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


class Gate:
    def __init__(self, spec: SpecEngine):
        self.spec = spec
        self.L = spec._L
        self.out = spec._logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def append(self, token: int) -> np.ndarray:
        """One canonical T=1 step on the spec engine (same kernels as plain
        decoding); returns the logits after it."""
        arr = (ctypes.c_int32 * 1)(int(token))
        if self.L.oracle_spec_reprefill(self.spec._h, len(self.spec.tokens),
                                        arr, 1, self.out) < 0:
            raise RuntimeError(self.L.oracle_last_error().decode())
        self.spec.tokens.append(int(token))
        return self.spec._logits

    def reference(self, ids: list[int], n: int, keep: int):
        """Plain greedy T=1 tokens and the first `keep` rows of logits after
        each of them (row j follows ids + ref[:j+1])."""
        self.spec.tokens = None
        logits = self.spec.prefill(ids)
        self.spec.tokens = list(ids)
        ref, rows = [], []
        t0 = time.perf_counter()
        for i in range(n):
            ref.append(int(np.argmax(logits)))
            logits = self.append(ref[-1])
            if i < keep:
                rows.append(logits.copy())
        return ref, rows, (n - 1) / (time.perf_counter() - t0)

    def rows(self, ids: list[int], ref: list[int], t1: list[np.ndarray],
             k: int) -> tuple[bool, bool]:
        """Verify ref[0..k] as one block: are its rows the T=1 rows? Then keep
        3 rows (a partial rejection) and take one T=1 step: is it the T=1
        reference step?"""
        self.spec.tokens = None
        self.spec.prefill(ids)
        self.spec.set_pending(ref[0])
        block = self.spec.verify(ref[1:k + 1])
        rows_ok = all(np.array_equal(block[j], t1[j]) for j in range(k + 1))
        self.spec.commit(2, ref[3])
        self.spec.tokens = list(ids) + ref[:3]
        after = self.append(ref[3])
        return rows_ok, bool(np.array_equal(after, t1[3]))

    def abandoned(self, ids: list[int], ref: list[int], k: int) -> bool:
        """A round cut off before its commit (the client disconnected
        mid-stream) must leave no trace: the next turn, extending the
        committed history, gets bitwise the logits it gets without it --
        after an uncommitted verify and after a half-drafted chain."""
        follow = list(ids) + ref[:3]
        self.spec.tokens = None
        self.spec.prefill(ids)
        clean = self.spec.prefill(follow).copy()
        ok = True
        for cut in ("verify", "chain"):
            self.spec.tokens = None
            self.spec.prefill(ids)
            self.spec.set_pending(ref[0])
            if cut == "verify":
                self.spec.draft_greedy(k)
            else:
                self.spec.draft_step(0, ref[0])
                self.spec.draft_step(1, ref[1])
            ok &= bool(np.array_equal(self.spec.prefill(follow), clean))
        return ok

    def stream(self, tokenizer, ids, n, k, sampling):
        self.spec.tokens = None
        gp = GenParams(sampling=sampling, max_tokens=n, stop_ids=set(),
                       stop_strings=[])
        done = None
        for event in spec_stream(self.spec, tokenizer, ids, gp, k):
            if event["type"] == "done":
                done = event
        usage = done["usage"]
        return done["out_ids"], usage["decode_tok_s"], usage["spec_accept_rate"]

    def round(self, ids, n, k):
        self.spec.tokens = None
        self.spec.prefill(ids)
        out, accepted, rounds = [], 0, 0
        t0 = time.perf_counter()
        while len(out) < n:
            committed, acc = self.spec.round(k)
            out.extend(committed)
            accepted += acc
            rounds += 1
        rate = (len(out) - 1) / (time.perf_counter() - t0)
        self.spec.tokens = None
        return out[:n], rate, accepted / (rounds * k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    ap.add_argument("--q8", action="store_true")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--tokens", type=int, default=144)
    ap.add_argument("--draft-k", default="4,8")
    ap.add_argument("--prompts", default=",".join(PROMPTS))
    ap.add_argument("--depth", type=int, default=0,
                    help="prepend ~this many filler tokens to every prompt")
    ap.add_argument("--paths", default="rows,stream,round,host")
    ap.add_argument("--mtp-exact", action="store_true",
                    help="tiled-matmul verify (fast_verify=False); not expected to "
                         "match oneDNN plain decoding bitwise")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    ks = [int(x) for x in args.draft_k.split(",") if x]
    paths = set(args.paths.split(","))
    names = [x for x in args.prompts.split(",") if x]

    tokenizer = load_tokenizer(args.model)
    pad = filler(tokenizer, args.depth) if args.depth else ""
    prompts = {}
    for name in names:
        think, text = PROMPTS[name]
        content = (pad + "\n\n" + text) if pad else text
        prompts[name] = render(tokenizer, [{"role": "user", "content": content}],
                               add_generation_prompt=True,
                               enable_thinking=think, preserve_thinking=True)
    longest = max(len(ids) for ids in prompts.values())
    if longest + args.tokens + max(ks) + 2 > args.max_seq:
        ap.error(f"--max-seq {args.max_seq} too small for {longest}-token prompts")

    t0 = time.perf_counter()
    spec = SpecEngine(args.model, gpus=args.gpus, max_seq=args.max_seq,
                      chunk=args.chunk, q8=args.q8, fast_verify=not args.mtp_exact,
                      prewarm=True, seal_allocations=2)
    print(f"load {time.perf_counter() - t0:.1f}s, free VRAM "
          + ", ".join(f"{x / 1024**3:.2f} GiB" for x in spec.free_mem()),
          flush=True)
    gate = Gate(spec)
    greedy = SampleParams(temperature=0)
    host = SampleParams(temperature=0, logit_bias={0: 0.0})
    results, failures = {}, 0
    try:
        for name, ids in prompts.items():
            ref, t1, plain = gate.reference(ids, args.tokens, max(ks) + 1)
            row = {"prompt_tokens": len(ids), "plain_tok_s": round(plain, 2),
                   "k": {}}
            print(f"{name:10s} prompt {len(ids):6d} tok | plain T=1 "
                  f"{plain:6.2f} tok/s", flush=True)
            for k in ks:
                res = {}
                if "rows" in paths:
                    rows_ok, after_ok = gate.rows(ids, ref, t1, k)
                    try:
                        abandon_ok = gate.abandoned(ids, ref, k)
                    except RuntimeError as e:
                        print(f"  abandoned round: {e}", flush=True)
                        abandon_ok = False
                    res["rows_bitwise"] = rows_ok
                    res["rollback_bitwise"] = after_ok
                    res["abandoned_round_clean"] = abandon_ok
                    failures += (not rows_ok) + (not after_ok) + (not abandon_ok)
                line = []
                for path in ("stream", "round", "host"):
                    if path not in paths:
                        continue
                    if path == "round":
                        out, rate, acc = gate.round(ids, args.tokens, k)
                    else:
                        out, rate, acc = gate.stream(
                            tokenizer, ids, args.tokens, k,
                            greedy if path == "stream" else host)
                    same = first_diff(out, ref)
                    failures += same < args.tokens
                    res[path] = {"tok_s": round(rate, 2),
                                 "accept": round(acc, 3), "exact": same}
                    line.append(f"{path} {rate:6.2f} tok/s acc {acc:.2f} "
                                f"exact {same}/{args.tokens}")
                rows_txt = (f"rows {'ok' if res['rows_bitwise'] else 'DIFF'} "
                            f"rollback {'ok' if res['rollback_bitwise'] else 'DIFF'} "
                            f"abandon {'ok' if res['abandoned_round_clean'] else 'DIFF'} | "
                            if "rows" in paths else "")
                print(f"  k={k:2d} {rows_txt}" + " | ".join(line), flush=True)
                row["k"][str(k)] = res
            results[name] = row
    finally:
        spec.close()
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(
            {"model": args.model, "depth": args.depth, "tokens": args.tokens,
             "results": results}, indent=2) + "\n")
    print("PASS" if not failures else f"FAIL: {failures} mismatches")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
