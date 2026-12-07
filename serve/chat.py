"""Streaming Qwen3.5/Qwen3.6 chat over the Intel GPU engine."""
from __future__ import annotations

import argparse
import os
import sys

from .chatlib import eos_ids, load_tokenizer, render
from .engine import Engine
from .generate import GenParams, stream_generate
from .sampler import SampleParams


def build_args(ap: argparse.ArgumentParser):
    ap.add_argument("--model", required=True,
                    help="Qwen Hugging Face repo or local safetensors directory")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--pin-gpu", default=None, metavar="IDX[,IDX]",
                    help="pin to specific card(s) by Level-Zero index, e.g. 0, 1, or 0,1 "
                         "(sets ONEAPI_DEVICE_SELECTOR; overrides --gpus with the pin count)")
    ap.add_argument("--q8", action="store_true")
    ap.add_argument("--no-flash-prefill", action="store_true")
    ap.add_argument("--no-vision", action="store_true",
                    help="text-only: do not load the vision tower (frees ~1.2 GiB on "
                         "card 0 for context; image/video requests are rejected)")
    # auto_max_seq uses checkpoint shape, weight tier, GPU count, chunk
    # scratch and MTP cache slope; agent clients often need far more than 16K.
    ap.add_argument("--max-seq", type=int, default=None,
                    help="KV cache length (auto-sized for model/tier when omitted)")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--system", default=None)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--repeat-penalty", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--verbose", action="store_true")


def resolve_max_seq(a) -> None:
    """Fill in --max-seq when the user did not pick one."""
    if getattr(a, "max_seq", None):
        return
    from .chatlib import auto_max_seq
    spec = bool(getattr(a, "mtp", False) or
                getattr(a, "draft_assistant", None) or
                getattr(a, "draft_model", None))
    # Speculative engines never load the vision tower (media is plain-only).
    vision = not (spec or getattr(a, "no_vision", False))
    a.max_seq = auto_max_seq(
        a.model, chunk=getattr(a, "chunk", 1024), spec=spec,
        q8=bool(getattr(a, "q8", False)),
        gpus=int(getattr(a, "gpus", 2)), vision=vision)
    print(f"[--max-seq {a.max_seq} (auto{'; speculative' if spec else ''}"
          f"{'' if vision else '; text-only'}) — pass --max-seq to override]")


def apply_gpu_pin(a):
    """Restrict SYCL to the chosen Level-Zero card(s). Must run before any
    Engine is constructed: the selector is read when the runtime enumerates
    devices, and the backend's device 0..N-1 become exactly the pinned cards."""
    if not getattr(a, "pin_gpu", None):
        return
    idx = [s.strip() for s in str(a.pin_gpu).split(",") if s.strip()]
    if not all(s.isdigit() for s in idx):
        raise SystemExit(f"--pin-gpu wants comma-separated card indices, got {a.pin_gpu!r}")
    os.environ["ONEAPI_DEVICE_SELECTOR"] = "level_zero:" + ",".join(idx)
    a.gpus = len(idx)
    print(f"[pinned to GPU {','.join(idx)} -> --gpus {a.gpus}]")


def make_engine(a) -> Engine:
    lazy = bool(getattr(a, "lazy_allocations", False))
    seal = getattr(a, "seal_allocs", None)
    if seal is None:
        seal = 0 if lazy else 2
    return Engine(a.model, gpus=a.gpus, max_seq=a.max_seq, chunk=a.chunk, q8=a.q8,
                  flash_prefill=not a.no_flash_prefill, verbose=a.verbose,
                  prewarm=not lazy, seal_allocations=seal,
                  vision=not getattr(a, "no_vision", False))


def make_gen_params(a, model: str) -> GenParams:
    sp = SampleParams(temperature=0.0 if a.greedy else a.temperature, top_k=a.top_k,
                      top_p=a.top_p, min_p=a.min_p, repeat_penalty=a.repeat_penalty,
                      seed=a.seed)
    return GenParams(sampling=sp, max_tokens=a.max_tokens, stop_ids=eos_ids(model))


def main():
    ap = argparse.ArgumentParser()
    build_args(ap)
    ap.add_argument("--prompt", default=None, help="one-shot user message, then exit")
    ap.add_argument("--image", default=None, help="image file (png/jpg) for a one-shot --prompt")
    ap.add_argument("--video", default=None,
                    help="video file for a one-shot --prompt (FFmpeg decoded)")
    ap.add_argument("--mtp", action="store_true",
                    help="use the checkpoint's in-model MTP head for speculative decoding")
    ap.add_argument("--mtp-exact", action="store_true",
                    help="verify with the tiled hand-written matmuls instead of oneDNN "
                         "(the default oneDNN verify already reproduces plain decoding bitwise)")
    ap.add_argument("--draft-assistant", default=None,
                    help=argparse.SUPPRESS)
    ap.add_argument("--draft-k", type=int, default=6)
    ap.add_argument("--draft-model", default=None,
                    help="independent small draft model -> classic speculative decode "
                         "(shares the target vocab; distribution-preserving)")
    ap.add_argument("--draft-nd", type=int, default=4)
    a = ap.parse_args()
    if a.image and a.video:
        ap.error("--image and --video are mutually exclusive")
    if (a.mtp and a.draft_model):
        ap.error("--mtp and --draft-model are mutually exclusive")
    if (a.image or a.video) and (
            a.mtp or a.draft_assistant or a.draft_model):
        ap.error("image/video prefill is not supported with speculative decoding")
    resolve_max_seq(a)
    apply_gpu_pin(a)

    tok = load_tokenizer(a.model)
    if a.draft_model:
        from .classic_spec import ClassicSpec, classic_spec_stream
        cs = ClassicSpec(a.model, a.draft_model, gpus=a.gpus, max_seq=a.max_seq,
                         chunk=a.chunk, q8=a.q8, verbose=a.verbose)
        gp = make_gen_params(a, a.model)
        messages = [{"role": "system", "content": a.system}] if a.system else []

        def classic_turn(user_text: str):
            messages.append({"role": "user", "content": user_text})
            ids = render(tok, messages, add_generation_prompt=True)
            text, usage = "", None
            for ev in classic_spec_stream(cs, tok, ids, gp, a.draft_nd):
                if ev["type"] == "piece":
                    sys.stdout.write(ev["text"]); sys.stdout.flush(); text += ev["text"]
                elif ev["type"] == "done":
                    text, usage = ev["text"], ev["usage"]
            sys.stdout.write("\n")
            messages.append({"role": "assistant", "content": text})
            if usage:
                print(f"[ttft {usage['ttft_s']}s, {usage['prefill_tok_s']} prefill tok/s, "
                      f"{usage['decode_tok_s']} tok/s, "
                      f"{usage['completion_tokens']} tok, accept {usage['spec_accept_rate']}, "
                      f"{usage['spec_rounds']} rounds]", file=sys.stderr)

        if a.prompt is not None:
            classic_turn(a.prompt)
            return
        print(f"[{a.model} + classic draft {a.draft_model} | /exit to quit]", file=sys.stderr)
        while True:
            try:
                line = input("you> ")
            except (EOFError, KeyboardInterrupt):
                break
            if line.strip() in ("/exit", "/quit"):
                break
            if line.strip():
                classic_turn(line)
        return
    if a.mtp or a.draft_assistant:
        from .spec import SpecEngine, spec_greedy
        se = SpecEngine(
            a.model, a.draft_assistant, gpus=a.gpus, max_seq=a.max_seq,
            chunk=a.chunk, q8=a.q8, fast_verify=not a.mtp_exact,
            verbose=a.verbose)
        eos = eos_ids(a.model)

        def draft_turn(user_text: str):
            messages.append({"role": "user", "content": user_text})
            ids = render(tok, messages, add_generation_prompt=True)
            import time
            t0 = time.perf_counter()
            out, rate, rounds = spec_greedy(se, ids, a.max_tokens, a.draft_k, eos)
            dt = time.perf_counter() - t0
            text = tok.decode(out, skip_special_tokens=True)
            print(text)
            messages.append({"role": "assistant", "content": text})
            print(f"[spec k={a.draft_k}: {len(out)/dt:.1f} tok/s, accept {rate:.2f}, "
                  f"{rounds} rounds, {len(out)} tok]", file=sys.stderr)

        messages = [{"role": "system", "content": a.system}] if a.system else []
        if a.prompt is not None:
            draft_turn(a.prompt)
            return
        print(f"[{a.model} + MTP draft | /exit to quit]", file=sys.stderr)
        while True:
            try:
                line = input("you> ")
            except (EOFError, KeyboardInterrupt):
                break
            if line.strip() in ("/exit", "/quit"):
                break
            if line.strip():
                draft_turn(line)
        return
    eng = make_engine(a)
    gp = make_gen_params(a, a.model)
    messages = []
    if a.system:
        messages.append({"role": "system", "content": a.system})

    def turn(user_text: str):
        messages.append({"role": "user", "content": user_text})
        ids = render(tok, messages, add_generation_prompt=True)
        usage = None
        text = ""
        for ev in stream_generate(eng, tok, ids, gp):
            if ev["type"] == "piece":
                sys.stdout.write(ev["text"])
                sys.stdout.flush()
            else:
                usage, text = ev["usage"], ev["text"]
        sys.stdout.write("\n")
        messages.append({"role": "assistant", "content": text})
        if usage:
            print(f"[ttft {usage['ttft_s']}s, {usage['prefill_tok_s']} prefill tok/s, "
                  f"{usage['decode_tok_s']} tok/s, "
                  f"{usage['completion_tokens']} tok, reused {usage['prompt_tokens_reused']}"
                  f"/{usage['prompt_tokens']} prompt]", file=sys.stderr)

    if a.image is not None or a.video is not None:
        from . import media as md
        path = a.image or a.video
        with open(path, "rb") as f:
            data = f.read()
        imgs = [md.load_image(data)] if a.image else None
        videos = [md.load_video(data)] if a.video else None
        content = []
        if a.image:
            content.append({"type": "image"})
        else:
            content.append({"type": "video"})
        content.append({"type": "text", "text": a.prompt or "Describe this."})
        ids = render(tok, messages + [{"role": "user", "content": content}])
        for ev in stream_generate(
                eng, tok, ids, gp, images=imgs, videos=videos):
            if ev["type"] == "piece":
                sys.stdout.write(ev["text"]); sys.stdout.flush()
            elif ev["type"] == "done":
                u = ev["usage"]
                sys.stdout.write("\n")
                print(f"[ttft {u['ttft_s']}s, {u['prefill_tok_s']} prefill tok/s, "
                      f"{u['decode_tok_s']} tok/s, {u['completion_tokens']} tok]",
                      file=sys.stderr)
        return

    if a.prompt is not None:
        turn(a.prompt)
        return

    print(f"[{a.model} | gpus={a.gpus}{' q8' if a.q8 else ''} | /exit to quit]",
          file=sys.stderr)
    while True:
        try:
            line = input("you> ")
        except (EOFError, KeyboardInterrupt):
            break
        if line.strip() in ("/exit", "/quit"):
            break
        if not line.strip():
            continue
        turn(line)


if __name__ == "__main__":
    main()
