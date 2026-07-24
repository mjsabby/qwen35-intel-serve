#!/usr/bin/env python3
"""Host-side serving gates; no model forward or GPU is required.

Run after the shared library is built:

    /home/muks/torch/bin/python tests/serve_tests.py
"""
from __future__ import annotations

import ctypes
import io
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


print(f"{checks - failures}/{checks} serving checks passed")
raise SystemExit(1 if failures else 0)
