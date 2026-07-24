"""Tokenizer + chat-template helpers. The template IS the model's own
tokenizer.chat_template rendered by HF/Jinja2 — byte-exact with the
transformers deployment by construction."""
from __future__ import annotations

import json
import os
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


def _weight_bytes(d: Path) -> int:
    """BF16 checkpoint bytes, used as a conservative residency proxy."""
    return sum(f.stat().st_size for f in d.glob("*.safetensors"))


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
                 q8: bool = False, gpus: int = 2) -> int:
    """Plan the largest conservative B70 context before device allocation.

    The slope is exact; static residency is estimated from checkpoint bytes,
    tensor-parallel width, the Q8_0 storage ratio, measured vision/card skew,
    and chunk scratch. The result is rounded down in 16K steps and capped by
    the checkpoint's advertised 262K window. ``Engine.free_mem()`` remains the
    authoritative post-load measurement.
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

    weights = _weight_bytes(d)
    resident = weights * (0.53125 if q8 else 1.0)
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
    cap = t.get("max_position_embeddings")
    return min(planned, int(cap)) if cap else planned


def render(tokenizer, messages: list[dict], add_generation_prompt: bool = True,
           tools: list | None = None, **kw) -> list[int]:
    enc = tokenizer.apply_chat_template(
        messages, add_generation_prompt=add_generation_prompt,
        tools=tools if tools else None, **kw)
    # transformers may return list[int] or a BatchEncoding/list[Encoding]
    if enc and not isinstance(enc[0], int):
        return list(enc[0].ids)
    return list(enc)
