#!/usr/bin/env python3
"""Real long-context ingestion, depth curves, and a retrieval probe.

The startup prewarm proves a context *allocates* and that the deepest-position
kernels are reachable; it deliberately sets cache depth without ingesting a
prompt. This drives the opposite case: it feeds an actual multi-chunk prompt
through the same path serving uses, times every chunk, measures decode at
several real depths, and then asks the model to retrieve facts planted at known
positions. Allocation sealing stays armed throughout, so any buffer that still
grows at request time aborts the run rather than hiding.

    ./tools/longctx.sh --model Qwen/Qwen3.6-27B --gpus 2 --target 98304
    ./tools/longctx.sh --model Qwen/Qwen3.6-35B-A3B --gpus 2 --q8 --target 262144

Decode bursts append their own tokens to the cache, which is why the reported
needle positions are measured rather than planned. That is deliberate: it keeps
the probe on the real serving path instead of adding a rollback that production
never performs.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from serve.chatlib import load_tokenizer
from serve.engine import Engine

# Distinct, unambiguous facts. Retrieval asks for one by name, so the answer
# cannot be produced from the filler.
CITIES = ["Amsterdam", "Bergen", "Cairo", "Dakar", "Edinburgh", "Faro",
          "Genoa", "Helsinki", "Izmir", "Jakarta", "Kyoto", "Lisbon"]


def filler_paragraph(i: int) -> str:
    return (f"Section {i}. The maintenance log for cycle {i} records routine "
            f"telemetry: coolant flow held steady, the {i % 7 + 1} intake "
            f"sensors reported nominal pressure, and the shift supervisor "
            f"signed off without incident. No anomalies were escalated during "
            f"cycle {i}, and the next inspection remains scheduled as planned. ")


def needle_sentence(city: str, code: int) -> str:
    return f"IMPORTANT: the storage passcode for {city} is {code}. "


def chat_frame(tokenizer, question: str) -> tuple[str, str]:
    """The serving chat template split around the ingested context: head +
    context + tail renders one non-thinking user turn carrying the whole
    context plus `question`, with the assistant turn opened. Reasoning
    checkpoints (Qwen3.8) asked as a raw completion often open a think block
    first, which turns retrieval into a near-tie on the first token."""
    mark = "\x00CONTEXT\x00"
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": mark + question}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    head, tail = text.split(mark)
    return head, tail


def build_stream(tokenizer, target: int, n_needles: int, seed: int):
    """Token ids plus the needles, laid out so the needles land at roughly even
    fractions of the target depth."""
    rng = random.Random(seed)
    picks = rng.sample(CITIES, n_needles)
    codes = [rng.randrange(100000, 999999) for _ in picks]
    want = [int(target * (k + 1) / (n_needles + 1)) for k in range(n_needles)]

    ids: list[int] = []
    needles: list[dict] = []
    para = 0
    while len(ids) < target:
        if len(needles) < n_needles and len(ids) >= want[len(needles)]:
            k = len(needles)
            text = needle_sentence(picks[k], codes[k])
            at = len(ids)
            ids += tokenizer(text, add_special_tokens=False)["input_ids"]
            needles.append({"city": picks[k], "code": codes[k], "planned_at": at})
        else:
            ids += tokenizer(filler_paragraph(para),
                             add_special_tokens=False)["input_ids"]
            para += 1
    return [int(i) for i in ids[:target]], needles, picks, codes


def decode_burst(engine, tokenizer, n: int):
    """n greedy steps continuing from the cache as it stands; returns
    (tok/s, text). Seeds from the logits the last forward already produced, so
    the burst adds exactly n positions and no extra prefill."""
    out = []
    t0 = time.perf_counter()
    pending = int(np.argmax(engine._logits))
    for _ in range(n):
        logits = engine.step(pending)
        pending = int(np.argmax(logits))
        out.append(pending)
    dt = time.perf_counter() - t0
    return n / dt, tokenizer.decode(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    ap.add_argument("--q8", action="store_true")
    ap.add_argument("--no-vision", action="store_true",
                    help="text-only engine (no vision tower: more room for context)")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--max-seq", type=int, default=None)
    ap.add_argument("--target", type=int, required=True,
                    help="prompt tokens to actually ingest")
    ap.add_argument("--needles", type=int, default=4)
    ap.add_argument("--decode-at", default="",
                    help="comma-separated depths to time a decode burst at")
    ap.add_argument("--decode-tokens", type=int, default=16)
    ap.add_argument("--answer-tokens", type=int, default=48)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--raw-prompt", action="store_true",
                    help="ask the questions as a raw completion ('Answer:') "
                         "instead of inside a non-thinking chat turn")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    probes = sorted({int(x) for x in args.decode_at.split(",") if x.strip()})
    tokenizer = load_tokenizer(args.model)
    ids, needles, picks, codes = build_stream(
        tokenizer, args.target, args.needles, args.seed)
    if not args.raw_prompt:
        head = tokenizer(chat_frame(tokenizer, "")[0],
                         add_special_tokens=False)["input_ids"]
        ids = [int(i) for i in head] + ids
        for nd in needles:
            nd["planned_at"] += len(head)
    # room for the ingest, every decode burst, the question and the answer
    headroom = (len(probes) * args.decode_tokens + args.answer_tokens + 512)
    max_seq = args.max_seq or (args.target + headroom)
    print(f"model={args.model} gpus={args.gpus} q8={args.q8} "
          f"chunk={args.chunk} target={args.target} max_seq={max_seq}")

    result = {"model": args.model, "gpus": args.gpus, "q8": args.q8,
              "chunk": args.chunk, "target": args.target, "max_seq": max_seq,
              "chunks": [], "decode": [], "needles": []}

    t_load = time.perf_counter()
    with Engine(args.model, gpus=args.gpus, max_seq=max_seq, chunk=args.chunk,
                q8=args.q8, prewarm=True, seal_allocations=True,
                verbose=args.verbose, vision=not args.no_vision) as engine:
        result["load_s"] = time.perf_counter() - t_load
        result["free_vram_after_prewarm"] = engine.free_mem()
        print(f"loaded in {result['load_s']:.1f}s; free VRAM "
              + ", ".join(f"{b / 1024**3:.2f} GiB"
                          for b in result['free_vram_after_prewarm']))

        engine.reset()
        at, next_probe, t_all = 0, 0, time.perf_counter()
        while at < len(ids):
            n = min(args.chunk, len(ids) - at)
            t0 = time.perf_counter()
            engine._forward(ids[at:at + n])
            dt = time.perf_counter() - t0
            result["chunks"].append({"depth": at, "tokens": n,
                                     "s": dt, "tok_s": n / dt})
            at += n
            depth_now = len(engine.tokens)
            if at % (args.chunk * 16) == 0 or at == len(ids):
                done = time.perf_counter() - t_all
                print(f"  ingested {at}/{len(ids)} tokens "
                      f"(cache {depth_now}) — {at / done:.1f} tok/s overall, "
                      f"last chunk {n / dt:.1f} tok/s")
            while next_probe < len(probes) and depth_now >= probes[next_probe]:
                rate, _ = decode_burst(engine, tokenizer, args.decode_tokens)
                result["decode"].append({"depth": depth_now, "tok_s": rate})
                print(f"  decode at depth {depth_now}: {rate:.2f} tok/s")
                next_probe += 1
        result["ingest_s"] = time.perf_counter() - t_all
        result["ingest_tok_s"] = len(ids) / result["ingest_s"]
        result["depth_after_ingest"] = len(engine.tokens)
        print(f"ingest: {len(ids)} tokens in {result['ingest_s']:.1f}s "
              f"= {result['ingest_tok_s']:.1f} tok/s "
              f"(cache depth {result['depth_after_ingest']})")

        rates = [c["tok_s"] for c in result["chunks"]]
        half = len(rates) // 2 or 1
        result["chunk_tok_s_first_half"] = statistics.median(rates[:half])
        result["chunk_tok_s_last_half"] = statistics.median(rates[half:])
        print(f"per-chunk prefill: {result['chunk_tok_s_first_half']:.1f} tok/s "
              f"(first half) -> {result['chunk_tok_s_last_half']:.1f} tok/s "
              f"(second half)")

        # Deep decode after the whole prompt is resident.
        rate, _ = decode_burst(engine, tokenizer, args.decode_tokens)
        result["decode"].append({"depth": len(engine.tokens), "tok_s": rate})
        print(f"decode at final depth {len(engine.tokens)}: {rate:.2f} tok/s")

        # Retrieval. Each question is asked from the full ingested context. A
        # Gated DeltaNet cache cannot roll back to an arbitrary position, so
        # every question after the first resets and re-prefills the shared
        # prompt -- exactly what a serving follow-up that diverges inside the
        # cache costs today.
        base = list(engine.tokens)
        for k, nd in enumerate(needles):
            q = (f"\n\nQuestion: exactly what is the storage passcode for "
                 f"{nd['city']}? Answer with the number only.")
            q = q + "\nAnswer:" if args.raw_prompt else chat_frame(tokenizer, q)[1]
            qids = [int(i) for i in
                    tokenizer(q, add_special_tokens=False)["input_ids"]]
            t0 = time.perf_counter()
            logits = engine.ensure(base + qids)
            pending = int(np.argmax(logits))
            got = [pending]
            for _ in range(args.answer_tokens - 1):
                logits = engine.step(pending)
                pending = int(np.argmax(logits))
                got.append(pending)
            text = tokenizer.decode(got)
            hit = str(nd["code"]) in text
            row = {"city": nd["city"], "code": nd["code"],
                   "planned_at": nd["planned_at"], "hit": hit,
                   "answer": text.strip()[:120],
                   "s": time.perf_counter() - t0}
            result["needles"].append(row)
            print(f"  needle {k + 1}/{len(needles)} [{nd['city']} @~"
                  f"{nd['planned_at']}]: {'HIT ' if hit else 'MISS'} "
                  f"-> {row['answer']!r}")

        result["free_vram_end"] = engine.free_mem()
        result["needle_hits"] = sum(1 for n in result["needles"] if n["hit"])
        print(f"retrieval: {result['needle_hits']}/{len(result['needles'])} "
              f"needles recovered")
        print("free VRAM at end: "
              + ", ".join(f"{b / 1024**3:.2f} GiB"
                          for b in result["free_vram_end"]))
        print("allocation seal held for the whole run (mode 2 aborts on any "
              "post-prewarm device allocation)")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2) + "\n")
    return 0 if result["needle_hits"] == len(result["needles"]) else 1


if __name__ == "__main__":
    sys.exit(main())
