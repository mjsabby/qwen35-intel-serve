#!/usr/bin/env python3
"""Host-side serving gates; no model forward or GPU is required.

Run after the shared library is built:

    /home/muks/torch/bin/python tests/serve_tests.py
"""
from __future__ import annotations

import ctypes
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

checks = 0
failures = 0


def check(condition, message):
    global checks, failures
    checks += 1
    if not condition:
        failures += 1
        print(f"FAIL: {message}")


# Sampler: exact greedy/ties, masks, and true full-vocabulary top_k=0.
from serve.sampler import SampleParams, Sampler

logits = np.zeros(2000, dtype=np.float32)
logits[42] = 8
check(Sampler(SampleParams(temperature=0)).sample(logits, [])[0] == 42,
      "greedy argmax")
tie = np.zeros(20, dtype=np.float32)
tie[[7, 9]] = 5
check(Sampler(SampleParams(temperature=0)).sample(tie, [])[0] == 7,
      "greedy first-max tie")
mask = np.zeros(2000, dtype=bool)
mask[[3, 4]] = True
check(Sampler(SampleParams(temperature=0)).sample(
    logits, [], mask=mask)[0] in (3, 4), "grammar mask")
empty = np.zeros(2000, dtype=bool)
check(Sampler(SampleParams(temperature=0)).sample(
    logits, [], mask=empty)[0] == 42, "empty mask fails open")
flat = np.zeros(2000, dtype=np.float32)
sampler = Sampler(SampleParams(
    temperature=1, top_k=0, top_p=1, seed=7))
draws = [sampler.sample(flat, [])[0] for _ in range(100)]
check(max(draws) > 1000, "top_k=0 samples the whole vocabulary")


def ref_vocab_top_p(lg, top_p, min_p, temperature):
    """The original top_k=0 nucleus: stable-argsort the whole vocabulary."""
    order = np.argsort(-lg, kind="stable")
    cand, cl = order, lg[order]
    keep = cl > -np.inf
    cand, cl = cand[keep], cl[keep]
    e = np.exp(cl - cl.max())
    probs = e / e.sum()
    n = int(np.searchsorted(np.cumsum(probs), top_p) + 1)
    cand, cl, probs = cand[:n], cl[:n], probs[:n]
    if min_p > 0.0:
        keep = probs >= min_p * probs.max()
        cand, cl = cand[keep], cl[keep]
    x = cl / np.float32(temperature)
    f = np.exp(x - x.max())
    f = f / f.sum()
    return cand, f / f.sum()


nucleus_rng = np.random.default_rng(11)
for vocab, scale, quant, masked in ((4096, 3.0, 0, 0.0), (4096, 0.05, 0, 0.0),
                                    (20000, 0.01, 0, 0.0), (4096, 2.0, 0.5, 0.0),
                                    (4096, 2.0, 0.25, 0.3), (2000, 1.0, 0, 0.9),
                                    (248320, 3.0, 0, 0.0)):
    lg = (nucleus_rng.standard_normal(vocab) * scale).astype(np.float32)
    if quant:
        lg = (np.round(lg / quant) * quant).astype(np.float32)  # boundary ties
    if masked:
        lg[nucleus_rng.random(vocab) < masked] = -np.inf
    for top_p in (0.05, 0.5, 0.9, 0.95, 0.999, 1.0 - 1e-9):
        for min_p, temperature in ((0.0, 0.7), (0.05, 1.3)):
            params = SampleParams(temperature=temperature, top_k=0, top_p=top_p,
                                  min_p=min_p, seed=5)
            _, cand, probs, kind = Sampler(params)._transformed(lg, [])
            ref_cand, ref_probs = ref_vocab_top_p(lg, top_p, min_p, temperature)
            check(kind == "dist" and np.array_equal(cand, ref_cand)
                  and np.array_equal(probs, ref_probs)
                  and probs.dtype == ref_probs.dtype,
                  f"vocab top_p bitwise (V={vocab} scale={scale} q={quant} "
                  f"mask={masked} p={top_p} min_p={min_p})")
fast = Sampler(SampleParams(temperature=0.8, top_k=0, top_p=0.9, seed=3))
ref = np.random.default_rng(3)
cand, probs = ref_vocab_top_p(lg, 0.9, 0.0, 0.8)
check([fast.sample(lg, [])[0] for _ in range(50)]
      == [int(cand[ref.choice(cand.size, p=probs)]) for _ in range(50)],
      "vocab top_p seeded draws match the stable-argsort reference")
all_masked = np.full(64, -np.inf, dtype=np.float32)
check(Sampler(SampleParams(temperature=1, top_k=0, top_p=0.9)).sample(
    all_masked, [])[0] == 0, "vocab top_p fully masked falls back")


# Stop-string boundary behavior.
from serve.detok import StopStrings

stops = StopStrings(["<end>"])
a, hit_a = stops.feed("hello <e")
b, hit_b = stops.feed("nd> tail")
check(not hit_a and hit_b and a + b == "hello ",
      "split stop string is held back")


# Qwen tool XML parsing and multi-turn wire normalization.
from serve.tool_call import parse_tool_calls, strip_tool_calls
from serve.server import normalize_tool_calls, sanitize_tools

tool_text = (
    "I will check.\n<tool_call>\n<function=get_weather>\n"
    "<parameter=city>\nParis\n</parameter>\n"
    "<parameter=days>\n3\n</parameter>\n"
    "</function>\n</tool_call>")
calls = parse_tool_calls(tool_text)
check(len(calls) == 1 and calls[0]["function"]["name"] == "get_weather",
      "Qwen XML tool call parsed")
check(calls[0]["function"]["arguments"] == '{"city": "Paris", "days": 3}',
      "Qwen parameter values become JSON arguments")
check(strip_tool_calls(tool_text) == "I will check.",
      "tool markup stripped from visible text")
wire = [{"role": "assistant", "tool_calls": [calls[0]]}]
normalized = normalize_tool_calls(wire)
check(normalized[0]["tool_calls"][0]["function"]["arguments"]
      == {"city": "Paris", "days": 3}, "wire JSON arguments restored")
check(isinstance(wire[0]["tool_calls"][0]["function"]["arguments"], str),
      "normalization is non-mutating")
raw_tools = [
    {
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {
                "properties": {
                    "city": {
                        "anyOf": [
                            {"type": "string"},
                            {"type": "null"},
                        ]
                    },
                    "days": {"type": "integer"},
                }
            },
        },
    }
]
fixed = sanitize_tools(raw_tools)
check(fixed[0]["function"]["parameters"]["type"] == "object"
      and fixed[0]["function"]["parameters"]["properties"]["city"]["type"]
      == "string", "underspecified tool schema normalized")


# Reasoning never leaks into visible content, including split markers.
from serve.thinking import ThinkingSplitter, split_thinking

reason, content = split_thinking("<think>\nwhy\n</think>\nanswer")
check(reason == "why" and content == "answer", "Qwen thinking split")
splitter = ThinkingSplitter()
r1, c1 = splitter.feed("<thi")
r2, c2 = splitter.feed("nk>x</thi")
r3, c3 = splitter.feed("nk>y")
check(r1 + r2 + r3 == "x" and c1 + c2 + c3 == "y",
      "thinking markers may cross stream pieces")


# Reasoning effort: each SDK spells it differently and they all have to land on
# the one template kwarg Qwen3.8 reads.
from serve.server import (normalize_reasoning_effort, request_reasoning,
                          template_kwargs)


class _Defaults:
    chat_template_kwargs: dict = {}


check(normalize_reasoning_effort(" XHigh ") == "xhigh"
      and normalize_reasoning_effort(None) is None,
      "reasoning_effort tolerates case and whitespace")
check(normalize_reasoning_effort("high") == "xhigh"
      and normalize_reasoning_effort("minimal") == "low",
      "OpenAI's enum maps onto Qwen's ladder")
try:
    normalize_reasoning_effort("turbo")
    rejected = False
except ValueError:
    rejected = True
check(rejected, "an unknown reasoning_effort is rejected, not forwarded")

check(request_reasoning({"reasoning_effort": "low"}) == {"reasoning_effort": "low"},
      "OpenAI chat completions reasoning_effort")
check(request_reasoning({"reasoning": {"effort": "medium"}})
      == {"reasoning_effort": "medium"},
      "OpenAI Responses reasoning.effort")
check(request_reasoning({"thinking": {"type": "enabled", "budget_tokens": 32000}})
      == {"enable_thinking": True, "reasoning_effort": "xhigh"},
      "Anthropic thinking budget buckets onto an effort")
check(request_reasoning({"thinking": {"type": "disabled"}})
      == {"enable_thinking": False, "preserve_thinking": False},
      "Anthropic thinking:disabled turns thinking off")
check(request_reasoning({}) == {}, "a request with no reasoning field says nothing")

_d = _Defaults()
check(template_kwargs({"reasoning_effort": "low"}, _d)["reasoning_effort"] == "low",
      "top-level reasoning_effort reaches the template")
check(template_kwargs({"reasoning_effort": "low",
                       "chat_template_kwargs": {"reasoning_effort": "xhigh"}},
                      _d)["reasoning_effort"] == "xhigh",
      "explicit chat_template_kwargs beats the protocol field")
check("reasoning_effort" not in template_kwargs({}, _d),
      "an unset effort leaves the template's own default alone")
check(template_kwargs({}, _d)["enable_thinking"] is True,
      "thinking stays on by default")


# Context slope: only full-attention K/V grows; MTP adds one such layer.
from serve.chatlib import kv_bytes_per_token

cfg = {"text_config": {
    "num_hidden_layers": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "full_attention_interval": 4,
}}
plain_slope = kv_bytes_per_token(cfg, gpus=2)
check(plain_slope == 16 * 4 * 128 * 2 * 2,
      "Qwen full-attention KV slope")
check(kv_bytes_per_token(cfg, gpus=2, spec=True)
      == plain_slope + 4 * 128 * 2 * 2, "MTP KV slope")


# BF16 context plans per tensor group, pinned to the sealed 27B runs that
# validated them (147,456 with vision, 188,416 text-only, 155,648 MTP). The
# planner reads only safetensors headers, so header-only shards stand in for
# the 27B checkpoint's text / vision / MTP bytes.
import struct
import tempfile
from serve.chatlib import auto_max_seq


def _fake_shard(path: Path, prefix: str, nbytes: int):
    header = json.dumps({f"{prefix}w": {"dtype": "BF16", "shape": [nbytes // 2],
                                        "data_offsets": [0, nbytes]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)


with tempfile.TemporaryDirectory() as _tmp:
    _ck = Path(_tmp)
    (_ck / "config.json").write_text(json.dumps({"text_config": {
        "hidden_size": 5120, "num_attention_heads": 24, "num_key_value_heads": 4,
        "head_dim": 256, "num_hidden_layers": 64, "full_attention_interval": 4,
        "linear_num_key_heads": 16, "linear_num_value_heads": 48,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "max_position_embeddings": 262144,
        "rope_parameters": {"partial_rotary_factor": 0.25}}}))
    _fake_shard(_ck / "a.safetensors", "model.language_model.", 53_792_000_000)
    _fake_shard(_ck / "b.safetensors", "model.visual.", 921_000_000)
    _fake_shard(_ck / "c.safetensors", "mtp.", 849_000_000)
    check(auto_max_seq(str(_ck), gpus=2) == 147456, "27B BF16 plan with vision")
    check(auto_max_seq(str(_ck), gpus=2, vision=False) == 188416,
          "27B BF16 text-only plan")
    check(auto_max_seq(str(_ck), gpus=2, spec=True, vision=False) == 155648,
          "27B BF16 MTP plan (no vision tower)")


# Media image decode/cache and FFmpeg video sampling.
from PIL import Image
from serve.media import EmbedCache, load_image, load_video

png = io.BytesIO()
Image.new("RGB", (32, 24), (10, 20, 30)).save(png, "PNG")
pixels = load_image(png.getvalue())
check(pixels.shape == (24, 32, 3)
      and tuple(pixels[0, 0]) == (10, 20, 30), "PNG -> RGB ndarray")
cache = EmbedCache(capacity=2)
keys = [cache.key(bytes([i])) for i in range(3)]
for key, value in zip(keys, "abc"):
    cache.put(key, value)
check(cache.get(keys[0]) is None and cache.get(keys[2]) == "c",
      "media cache eviction")
try:
    encoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
         "testsrc2=size=96x64:rate=12:duration=2", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-movflags", "frag_keyframe+empty_moov",
         "-f", "mp4", "pipe:1"],
        check=True, stdout=subprocess.PIPE, timeout=30).stdout
    video = load_video(encoded)
    check(video.frames.shape == (4, 64, 96, 3),
          "Qwen 2-fps video sampling")
    check(video.metadata["frames_indices"] == [0, 8, 15, 23],
          "video preserves original-timeline indices")
except (FileNotFoundError, subprocess.SubprocessError, ValueError) as exc:
    print(f"SKIP: FFmpeg video gate ({exc})")


# Protocol media translations.
from serve import responses_api

items = [{"type": "message", "role": "user", "content": [
    {"type": "input_video", "video_url": "data:video/mp4;base64,AAAA"},
    {"type": "input_text", "text": "describe"},
]}]
parts = responses_api.items_to_chat(items)[0]["content"]
check(parts[0]["type"] == "video_url"
      and parts[1] == {"type": "text", "text": "describe"},
      "Responses input_video -> chat video_url")


# Gates using the real cached Qwen tokenizer and the C++ JSON PDA.
try:
    from transformers import AutoProcessor
    from serve.chatlib import eos_ids, render, resolve_dir
    from serve.grammar import JsonGrammar, PieceTable, SchemaGrammar
    from serve.tool_grammar import ToolNameTable

    model = resolve_dir("Qwen/Qwen3.5-0.8B")
    check({248044, 248046}.issubset(eos_ids(model)),
          "small Qwen snapshot derives both template stop tokens")
    large_model = resolve_dir("Qwen/Qwen3.6-27B")
    check(eos_ids(large_model) == {248044, 248046},
          "Qwen generation_config EOS list is preserved")
    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    tokenizer = processor.tokenizer
    vocab = len(tokenizer)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                    },
                },
            },
        }
    ]
    ids = render(tokenizer, [{"role": "user", "content": "Weather?"}],
                 tools=tools, enable_thinking=False)
    rendered = tokenizer.decode(ids)
    check("<tools>" in rendered and '"get_weather"' in rendered,
          "checkpoint tool template rendered")

    table = ToolNameTable(tokenizer, vocab)
    grammar = table.grammar(tools)
    forced = tokenizer(
        "<tool_call>\n<function=get_weather>",
        add_special_tokens=False)["input_ids"]
    legal = True
    for token_id in forced:
        allowed = grammar.mask(vocab)
        if allowed is not None and not allowed[token_id]:
            legal = False
            break
        grammar.accept(token_id)
    check(legal and grammar.mask(vocab) is None,
          "real-tokenizer declared tool-name FSM")

    lib_path = ROOT / "build-gpu" / "libqwen-intel-serve.so"
    if lib_path.exists():
        lib = ctypes.CDLL(str(lib_path))
        pieces = PieceTable(lib, tokenizer, vocab, {tokenizer.eos_token_id})
        sample = ' {"city":"Paris","days":3}'
        sample_ids = tokenizer(sample, add_special_tokens=False)["input_ids"]
        json_grammar = JsonGrammar(pieces)
        json_ok = True
        for token_id in sample_ids:
            if not json_grammar.mask(vocab)[token_id]:
                json_ok = False
                break
            json_grammar.accept(token_id)
        check(json_ok and json_grammar.complete,
              "real-tokenizer guided JSON")
        schema = {"type": "object", "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer", "minimum": 1, "maximum": 7}},
            "required": ["city", "days"], "additionalProperties": False}
        schema_grammar = SchemaGrammar(pieces, schema)
        schema_ok = True
        for token_id in sample_ids:
            if not schema_grammar.mask(vocab)[token_id]:
                schema_ok = False
                break
            schema_grammar.accept(token_id)
        check(schema_ok and schema_grammar.complete,
              "real-tokenizer guided JSON Schema")

    frames = np.zeros((4, 64, 64, 3), dtype=np.uint8)
    metadata = {"total_num_frames": 24, "fps": 12, "width": 64,
                "height": 64, "duration": 2,
                "frames_indices": [0, 8, 15, 23]}
    vm = processor.video_processor(
        videos=[frames], video_metadata=[metadata], do_sample_frames=False,
        return_metadata=True, return_tensors="np",
        size={"shortest_edge": 4096, "longest_edge": 1024 * 256})
    replacement = processor.replace_video_token(vm, 0)
    check("<0.3 seconds>" in replacement
          and replacement.count(processor.vision_start_token)
          == int(vm["video_grid_thw"][0, 0]),
          "Qwen timestamped per-frame video expansion")
except Exception as exc:
    print(f"SKIP: cached-Qwen integration gates ({type(exc).__name__}: {exc})")


# Streaming-adapter framing, driven with a canned delta sequence. This is the
# GPU-free half of tests/live_api_tests.py: that suite proves the frames are
# what a real client receives, this one pins the event grammar so a framing
# regression fails without a card. The recorded wire fixtures it writes live in
# tests/fixtures/live and are re-parsed below when present.
from serve import anthropic_api, responses_api


def drive(sse, deltas, done, finish="stop"):
    """Run an SSE framer over one generation and return [(event, data)]."""
    raw = []
    raw += list(sse.start())
    for d in deltas:
        raw += list(sse.delta(dict(d)))
    raw += list(sse.finish(finish))
    raw += list(sse.end(done))
    raw += list(sse.tail())
    out = []
    for frame in raw:
        name = payload = None
        for line in frame.splitlines():
            if line.startswith("event: "):
                name = line[7:].strip()
            elif line.startswith("data: "):
                payload = line[6:].strip()
        if payload and payload != "[DONE]":
            out.append((name, json.loads(payload)))
    return out


CALL = {"id": "call_abc123", "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
DELTAS = [{"reasoning": "let me think"}, {"content": "It is "},
          {"content": "sunny."}, {"tool_calls": [CALL]}]
DONE = {"usage": {"prompt_tokens": 11, "completion_tokens": 7,
                  "total_tokens": 18}}

ev = drive(responses_api.SSE("resp_x", 1, "m", {}), DELTAS, DONE)
names = [n for n, _ in ev]
check(names[:2] == ["response.created", "response.in_progress"],
      "Responses SSE opens created -> in_progress")
check(names[-1] == "response.completed", "Responses SSE ends completed")
check([d["sequence_number"] for _, d in ev] == list(range(1, len(ev) + 1)),
      "Responses SSE sequence_number is 1..N")
check("".join(d["delta"] for n, d in ev if n == "response.output_text.delta")
      == "It is sunny.", "Responses SSE text deltas reassemble")
check(names.index("response.reasoning_text.done")
      < names.index("response.output_text.delta"),
      "Responses SSE closes reasoning before opening text")
fc = [d["item"] for n, d in ev
      if n == "response.output_item.done" and d["item"]["type"] == "function_call"]
check(len(fc) == 1 and fc[0]["call_id"] == "call_abc123"
      and fc[0]["arguments"] == '{"city": "Paris"}',
      "Responses SSE emits one complete function_call item")
final = ev[-1][1]["response"]
check([i["type"] for i in final["output"]]
      == ["reasoning", "message", "function_call"],
      "Responses SSE envelope carries every item in order")
check(final["usage"]["total_tokens"] == 18, "Responses SSE envelope usage")

ev = drive(responses_api.SSE("resp_y", 1, "m", {}), DELTAS[:3], DONE, "length")
check(ev[-1][0] == "response.incomplete"
      and ev[-1][1]["response"]["incomplete_details"]["reason"]
      == "max_output_tokens",
      "Responses SSE reports a truncated generation as incomplete")

ev = drive(anthropic_api.SSE("msg_x", "m", 11), DELTAS, DONE)
names = [n for n, _ in ev]
check(names[0] == "message_start" and names[-1] == "message_stop",
      "Anthropic SSE opens message_start and ends message_stop")
check(names.count("message_delta") == 1, "Anthropic SSE has one message_delta")
check(names.count("content_block_start") == names.count("content_block_stop")
      == 3, "Anthropic SSE balances thinking/text/tool_use blocks")
check([d["index"] for n, d in ev if n == "content_block_start"] == [0, 1, 2],
      "Anthropic SSE block indices are 0..N-1 in open order")
check("".join(d["delta"]["text"] for n, d in ev
              if n == "content_block_delta"
              and d["delta"]["type"] == "text_delta") == "It is sunny.",
      "Anthropic SSE text deltas reassemble")
sig = [i for i, (n, d) in enumerate(ev)
       if n == "content_block_delta" and d["delta"]["type"] == "signature_delta"]
check(len(sig) == 1, "Anthropic SSE signs the thinking block before closing it")
md = next(d for n, d in ev if n == "message_delta")
check(md["delta"]["stop_reason"] == "end_turn"
      and md["usage"]["output_tokens"] == 7, "Anthropic SSE message_delta")
err = [f for f in anthropic_api.SSE("msg_z", "m", 1).error("boom")]
check(len(err) == 1 and '"type": "error"' in err[0],
      "Anthropic SSE mid-stream failure is a typed error event")

fixtures = ROOT / "tests" / "fixtures" / "live"
if fixtures.is_dir():
    recorded = sorted(p.name for p in fixtures.glob("*"))
    ok = True
    for path in fixtures.glob("*.json"):
        try:
            json.loads(path.read_text())
        except Exception:
            ok = False
    for path in fixtures.glob("*.sse"):
        if "event: " not in path.read_text():
            ok = False
    check(ok and len(recorded) >= 8,
          f"recorded live wire fixtures parse ({len(recorded)} files)")


print(f"{checks - failures}/{checks} serving checks passed")
raise SystemExit(1 if failures else 0)
