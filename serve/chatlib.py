"""Tokenizer + chat-template helpers. The template IS the model's own
tokenizer.chat_template rendered by HF/Jinja2 — byte-exact with the
transformers deployment by construction."""
from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path


def is_gguf(model: str) -> bool:
    return model.endswith(".gguf")


def _snapshot_rank(d: Path) -> tuple[bool, bool, bool]:
    """How usable a snapshot is, most significant first. A cache can hold
    several partial revisions of one model and none of them is guaranteed to be
    the one `refs/main` names: 12B has a revision with weights+config but no
    generation_config.json (so eos_token_id loses <end_of_turn>), and 26B has
    one with weights+tokenizer but no config.json at all (every loader rejects
    it outright). Rank, then take the best."""
    weights = (bool(list(d.glob("*.safetensors")))
               or (d / "model.safetensors.index.json").exists())
    return (weights and (d / "config.json").exists(),
            (d / "generation_config.json").exists(),
            weights)


def resolve_dir(model: str) -> str:
    """Local HF snapshot dir for `org/name`, or the path itself."""
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download
    d = Path(snapshot_download(model, local_files_only=True))
    best = d  # refs/main wins ties
    for s in sorted(d.parent.iterdir()):
        if s.is_dir() and _snapshot_rank(s) > _snapshot_rank(best):
            best = s
    return str(best)


def load_tokenizer(model: str):
    if is_gguf(model):
        raise ValueError(
            "this Qwen runtime loads Hugging Face safetensors directly; "
            "GGUF checkpoints are not supported")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(resolve_dir(model), local_files_only=True)


def eos_ids(model: str) -> set[int]:
    if is_gguf(model):
        raise ValueError("GGUF checkpoints are not supported")
    d = Path(resolve_dir(model))
    out: set[int] = set()
    # generation_config.json is authoritative when present; config.json
    # covers older snapshots. Some Qwen3.5 small-model snapshots ship neither
    # field even though their tokenizer declares <|im_end|> as EOS.
    for name in ("generation_config.json", "config.json"):
        p = d / name
        if p.exists():
            e = json.load(open(p)).get("eos_token_id")
            if isinstance(e, list):
                out.update(int(x) for x in e)
            elif e is not None:
                out.add(int(e))

    # Resolve tokenizer-declared EOS without constructing another tokenizer
    # on every HTTP request. Qwen's larger generation configs stop on both
    # <|im_end|> and <|endoftext|>; mirror that policy for the small snapshots
    # whose generation_config.json is absent.
    tc = d / "tokenizer_config.json"
    if tc.exists():
        cfg = json.load(open(tc))
        names = {"<|im_end|>", "<|endoftext|>"}
        eos = cfg.get("eos_token")
        if isinstance(eos, str):
            names.add(eos)
        elif isinstance(eos, dict) and isinstance(eos.get("content"), str):
            names.add(eos["content"])
        for token_id, entry in (cfg.get("added_tokens_decoder") or {}).items():
            content = entry.get("content") if isinstance(entry, dict) else entry
            if content in names:
                out.add(int(token_id))
    return out or {1}


_MAX_SEQ_FLOOR = 16384
_CONTEXT_QUANTUM = 16384
_B70_PLANNING_BYTES = int(30.0 * 1024 ** 3)
# BF16 plans from a per-card model calibrated on 27B (sealed prewarm, chunk
# 1024, 2026-12-07): device memory minus a reserve left free on the tightest
# card, planned in 8K steps.
_B70_DEVICE_BYTES = int(31.89 * 1024 ** 3)
_PLAN_RESERVE_BYTES = int(0.5 * 1024 ** 3)
_BF16_QUANTUM = 8192
# Decode rows one batched verify-attention launch carries (SyclBackend
# attn_rows_cap_): its attention partials scale with context.
_VERIFY_ROWS = 8


def _weight_bytes(d: Path) -> int:
    """BF16 checkpoint bytes, used as a conservative residency proxy."""
    return sum(f.stat().st_size for f in d.glob("*.safetensors"))


def _weight_groups(d: Path) -> dict[str, int]:
    """Checkpoint tensor bytes by residency, from the safetensors headers:
    ``text`` is sharded across the cards, ``vision`` lives on device 0 only,
    and ``mtp`` is sharded but loaded only with MTP."""
    out = {"text": 0, "vision": 0, "mtp": 0}
    for f in d.glob("*.safetensors"):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        for name, t in header.items():
            if name == "__metadata__":
                continue
            size = int(t["data_offsets"][1]) - int(t["data_offsets"][0])
            group = ("vision" if name.startswith("model.visual.")
                     else "mtp" if name.startswith("mtp.") else "text")
            out[group] += size
    return out


def kv_bytes_per_token(cfg: dict, gpus: int = 2,
                       spec: bool = False) -> int | None:
    """Exact per-card cache slope for this runtime's Qwen text path.

    Gated DeltaNet layers keep constant-size recurrent state. Only each
    ``full_attention_interval`` layer stores BF16 K and V; MTP adds one more
    full-attention cache when enabled.
    """
    t = cfg.get("text_config", cfg)
    n, kvh, hd = (t.get("num_hidden_layers"), t.get("num_key_value_heads"),
                  t.get("head_dim"))
    interval = t.get("full_attention_interval")
    if not (n and kvh and hd and interval and gpus > 0) or kvh % gpus:
        return None
    full_layers = (int(n) + int(interval) - 1) // int(interval)
    if spec:
        full_layers += 1
    return full_layers * (int(kvh) // gpus) * int(hd) * 2 * 2


def auto_max_seq(model: str, chunk: int = 1024, spec: bool = False,
                 q8: bool = False, gpus: int = 2, vision: bool = True) -> int:
    """Plan the largest conservative B70 context before device allocation.

    The KV slope is exact. BF16 plans each card from the checkpoint's own
    tensor groups -- text weights split across the cards, the vision tower and
    its patch scratch on device 0 (only when ``vision``), the MTP layer (only
    with ``spec``) -- plus chunk scratch and fixed overheads calibrated on 27B,
    leaves a 0.5 GiB reserve on the tightest card, and rounds down to 8K. Q8
    keeps its earlier, more conservative calibration. Either way the result is
    capped by the checkpoint's advertised window, and ``Engine.free_mem()``
    remains the authoritative post-load measurement.
    """
    try:
        d = Path(resolve_dir(model))
        cfg = json.load(open(d / "config.json"))
    except Exception:
        return _MAX_SEQ_FLOOR
    t = cfg.get("text_config", cfg)
    slope = kv_bytes_per_token(cfg, gpus=gpus, spec=spec)
    if not slope:
        return _MAX_SEQ_FLOOR
    cap = t.get("max_position_embeddings")
    if not q8:
        planned = _plan_bf16(d, t, slope, chunk=chunk, spec=spec, gpus=gpus,
                             vision=vision)
        return min(planned, int(cap)) if cap else planned

    weights = _weight_bytes(d)
    resident = weights * 0.53125
    per_card = resident / max(1, gpus)
    # Vision is resident on card 0. Chunk-wide activations and oneDNN working
    # sets also skew there; these calibrated allowances keep auto mode away
    # from "loads successfully, then OOMs during prefill".
    per_card += 0.75 * 1024 ** 3
    per_card += max(1, chunk) * int(t.get("hidden_size", 0)) * 64
    if spec:
        layers = max(1, int(t.get("num_hidden_layers", 1)))
        per_card += resident / (layers * max(1, gpus))

    available = max(0, _B70_PLANNING_BYTES - int(per_card))
    planned = (available // slope // _CONTEXT_QUANTUM) * _CONTEXT_QUANTUM
    planned = max(_MAX_SEQ_FLOOR, int(planned))
    return min(planned, int(cap)) if cap else planned


def _gdn_chunk_bytes(t: dict, gpus: int, chunk: int) -> int:
    """Chunked Gated DeltaNet prefill scratch per card: the backend's
    per-piece buffers (pieces of at most 512 rows, 32-row chunks, hi/lo
    bf16 operands) plus the call's bf16 q and k."""
    gpus = max(1, gpus)
    nvh = int(t.get("linear_num_value_heads", 0)) // gpus
    nkh = int(t.get("linear_num_key_heads", 0)) // gpus
    if (not nvh or int(t.get("linear_key_head_dim", 0)) != 128
            or int(t.get("linear_value_head_dim", 0)) != 128):
        return 0
    rows = min(512, max(32, chunk) // 32 * 32)
    nc = rows // 32
    per_head = rows * 4 + nc * (2 * 32 * 32 * 2 + 2 * 32 * 128 * 2 + 32 * 128 * 4
                                + 2 * 128 * 32 * 2 + 2 * 128 * 128 * 2
                                + 2 * 32 * 128 * 2)
    return nvh * per_head + 2 * max(1, chunk) * nkh * 128 * 2


def _plan_bf16(d: Path, t: dict, slope: int, chunk: int, spec: bool,
               gpus: int, vision: bool) -> int:
    """BF16 context plan for the tightest card. Calibration (27B, two cards,
    chunk 1024, sealed prewarm at 98,304): text-only static 25.51 GiB/card =
    text/2 + chunk scratch + 0.15 GiB; vision adds its weights + 0.38 GiB of
    4096-patch scratch on device 0; MTP adds its weights/2 + 0.22 GiB
    (snapshots, verify capture, logits rows); the chunked Gated DeltaNet
    prefill adds its scratch (~52 MiB/card on 27B). Per token: the KV slope
    plus the f32 RoPE table row and the decode score scratch; MTP adds the
    batched verify rows' attention partials (one per 2048 keys deep, so 1024
    covers the shallower splits' fixed count)."""
    G = 1024 ** 3
    gpus = max(1, gpus)
    groups = _weight_groups(d)
    hidden = int(t.get("hidden_size", 0))
    static = groups["text"] / gpus + max(1, chunk) * hidden * 64 + 0.15 * G
    static += _gdn_chunk_bytes(t, gpus, chunk)
    if spec:
        static += groups["mtp"] / gpus + 0.22 * G
    card0 = static
    if vision and groups["vision"]:
        patches = int(os.environ.get("ORACLE_MAX_VISION_PATCHES", "4096") or 4096)
        card0 += groups["vision"] + 0.38 * G * max(1, patches) / 4096
    rp = t.get("rope_parameters") or {}
    rotary = int(int(t.get("head_dim", 0)) *
                 float(rp.get("partial_rotary_factor",
                              t.get("partial_rotary_factor", 1.0))))
    heads = int(t.get("num_attention_heads", 0)) // gpus
    per_token = slope + rotary * 4 + heads * 8
    if spec:
        hd = int(t.get("head_dim", 0))
        per_token += math.ceil(heads * _VERIFY_ROWS * (hd + 2) * 4 / 1024)
    available = _B70_DEVICE_BYTES - _PLAN_RESERVE_BYTES - int(max(static, card0))
    planned = (max(0, available) // per_token // _BF16_QUANTUM) * _BF16_QUANTUM
    return max(_MAX_SEQ_FLOOR, int(planned))


def render(tokenizer, messages: list[dict], add_generation_prompt: bool = True,
           tools: list | None = None, **kw) -> list[int]:
    enc = tokenizer.apply_chat_template(
        messages, add_generation_prompt=add_generation_prompt,
        tools=tools if tools else None, **kw)
    # transformers may return list[int] or a BatchEncoding/list[Encoding]
    if enc and not isinstance(enc[0], int):
        return list(enc[0].ids)
    return list(enc)
