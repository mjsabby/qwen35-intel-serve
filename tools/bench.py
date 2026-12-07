#!/usr/bin/env python3
"""Reproducible batch-1 Qwen serving benchmark.

This measures the same split-final-token prefill and host sampling path used
by the server. It intentionally does not discover or inspect other runtimes;
optional llama.cpp numbers can be supplied explicitly to print ratios.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from serve.chatlib import load_tokenizer, render
from serve.engine import Engine


def median(values):
    present = [value for value in values if value is not None]
    return float(statistics.median(present)) if present else None


def prompt_ids(tokenizer, length: int) -> list[int]:
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is None:
        bos = getattr(tokenizer, "eos_token_id", None) or 0
    filler = tokenizer(" benchmark", add_special_tokens=False)["input_ids"]
    filler = int(filler[0] if filler else bos)
    return [int(bos)] + [filler] * max(0, length - 1)


def plain_once(engine, ids, decode):
    engine.reset()
    t0 = time.perf_counter()
    logits = engine.ensure(ids)
    t1 = time.perf_counter()
    pending = int(np.argmax(logits))
    t2 = time.perf_counter()
    for _ in range(decode):
        logits = engine.step(pending)
        pending = int(np.argmax(logits))
    t3 = time.perf_counter()
    return {
        "prefill_s": t1 - t0,
        "prefill_tok_s": len(ids) / (t1 - t0),
        "decode_s": t3 - t2,
        "decode_tok_s": decode / (t3 - t2) if decode else None,
    }


def run_plain(args, cases, max_seq):
    with Engine(
        args.model, gpus=args.gpus, max_seq=max_seq, chunk=args.chunk,
        q8=args.q8, flash_prefill=not args.no_flash_prefill,
        prewarm=True, seal_allocations=True, verbose=args.verbose,
        vision=not args.no_vision,
    ) as engine:
        result = {
            "mode": "plain",
            "free_vram_bytes": engine.free_mem(),
            "prompts": {},
        }
        for length, ids in cases:
            for _ in range(args.warmup):
                plain_once(engine, ids, min(args.decode, 4))
            rows = [plain_once(engine, ids, args.decode)
                    for _ in range(args.repeats)]
            result["prompts"][str(length)] = {
                "prefill_tok_s": median([r["prefill_tok_s"] for r in rows]),
                "decode_tok_s": median([r["decode_tok_s"] for r in rows])
                if args.decode else None,
                "prefill_s": median([r["prefill_s"] for r in rows]),
                "decode_s": median([r["decode_s"] for r in rows]),
                "samples": rows,
            }
        return result


def run_mtp(args, tokenizer, cases, max_seq):
    from serve.generate import GenParams
    from serve.sampler import SampleParams
    from serve.spec import SpecEngine, spec_stream

    spec = SpecEngine(
        args.model, gpus=args.gpus, max_seq=max_seq, chunk=args.chunk,
        q8=args.q8, fast_verify=not args.mtp_exact, prewarm=True,
        seal_allocations=True, verbose=args.verbose,
    )
    try:
        result = {
            "mode": "mtp-exact" if args.mtp_exact else "mtp-fast",
            "draft_k": args.draft_k,
            "free_vram_bytes": spec.free_mem(),
            "prompts": {},
        }
        gp = GenParams(
            sampling=SampleParams(temperature=0),
            max_tokens=args.decode, stop_ids=set(), stop_strings=[])
        for length, ids in cases:

            def once(n):
                spec.tokens = None
                run_gp = GenParams(
                    sampling=gp.sampling, max_tokens=n,
                    stop_ids=set(), stop_strings=[])
                done = None
                for event in spec_stream(
                        spec, tokenizer, ids, run_gp, args.draft_k):
                    if event["type"] == "done":
                        done = event
                return done["usage"]

            for _ in range(args.warmup):
                once(min(args.decode, 4))
            rows = [once(args.decode) for _ in range(args.repeats)]
            result["prompts"][str(length)] = {
                "prefill_tok_s": median(
                    [r["prefill_tok_s"] for r in rows]),
                "decode_tok_s": median(
                    [r["decode_tok_s"] for r in rows]),
                "accept_rate": median(
                    [r["spec_accept_rate"] for r in rows]),
                "samples": rows,
            }
        return result
    finally:
        spec.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    parser.add_argument("--q8", action="store_true")
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--max-seq", type=int, default=None)
    parser.add_argument("--prompt-tokens", default="16,128,1024")
    parser.add_argument("--prompt", default=None,
                        help="benchmark one real chat-templated user prompt")
    parser.add_argument("--system", default=None)
    parser.add_argument("--decode", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--mtp-exact", action="store_true")
    parser.add_argument("--draft-k", type=int, default=6)
    parser.add_argument("--no-flash-prefill", action="store_true")
    parser.add_argument("--no-vision", action="store_true",
                        help="plain engine without the vision tower")
    parser.add_argument("--llama-pp", type=float, default=None,
                        help="optional externally measured llama.cpp pp t/s")
    parser.add_argument("--llama-tg", type=float, default=None,
                        help="optional externally measured llama.cpp tg t/s")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    lengths = sorted({int(x) for x in args.prompt_tokens.split(",") if x})
    if not lengths or min(lengths) < 1:
        parser.error("--prompt-tokens must contain positive integers")
    if args.decode < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("decode/repeats must be positive and warmup nonnegative")

    max_seq = args.max_seq or max(4096, max(lengths) + args.decode + 16)
    tokenizer = load_tokenizer(args.model)
    if args.prompt is not None:
        messages = ([{"role": "system", "content": args.system}]
                    if args.system else [])
        messages.append({"role": "user", "content": args.prompt})
        ids = render(tokenizer, messages, add_generation_prompt=True,
                     enable_thinking=True, preserve_thinking=True)
        cases = [(len(ids), ids)]
        if len(ids) + args.decode > max_seq:
            max_seq = len(ids) + args.decode + 16
    else:
        cases = [(length, prompt_ids(tokenizer, length))
                 for length in lengths]
    result = {
        "model": args.model,
        "gpus": args.gpus,
        "q8": args.q8,
        "chunk": args.chunk,
        "max_seq": max_seq,
        "repeats": args.repeats,
        "decode_tokens": args.decode,
    }
    result["benchmark"] = (
        run_mtp(args, tokenizer, cases, max_seq)
        if args.mtp else run_plain(args, cases, max_seq))

    for length, row in result["benchmark"]["prompts"].items():
        pp, tg = row["prefill_tok_s"], row["decode_tok_s"]
        comparison = ""
        if args.llama_pp:
            comparison += f", {pp / args.llama_pp:.2f}x llama pp"
        if args.llama_tg and tg is not None:
            comparison += f", {tg / args.llama_tg:.2f}x llama tg"
        accept = (f", accept={row['accept_rate']:.3f}"
                  if row.get("accept_rate") is not None else "")
        tg_text = f"{tg:.2f}" if tg is not None else "n/a"
        print(f"T={length}: pp={pp:.2f} tok/s, tg={tg_text} tok/s"
              f"{accept}{comparison}")
    print("free VRAM:",
          ", ".join(f"{x / 1024**3:.2f} GiB"
                    for x in result["benchmark"]["free_vram_bytes"]))
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
