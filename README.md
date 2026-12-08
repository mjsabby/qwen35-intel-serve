# qwen-intel-serve

A batch-1, low-latency Qwen3.5/Qwen3.6 inference and serving stack for
**one or two Intel Arc Pro B70 GPUs**. The C++ engine loads Hugging Face
safetensors directly, runs the hybrid full-attention/Gated DeltaNet text
backbone in BF16 or Q8_0, tensor-parallels it across two cards, and executes
the checkpoint's vision tower and MTP draft layer. A Python frontend adds
chat templating, sampling, streaming, constrained JSON, tool calls, image and
video input, and OpenAI/Anthropic-compatible HTTP APIs.

The repository also retains the original deterministic float64 CPU oracle.
It is the correctness reference used to referee the production kernels, not
the serving path.

## What is implemented

- Qwen3.5 dense and Qwen3.5-MoE checkpoint layouts used by Qwen3.5 and
  Qwen3.6: tested with 0.8B, 2B, 9B, 27B, and 35B-A3B.
- BF16 weights/activations with fixed reductions, plus a deterministic Q8_0
  weight tier with activation-quantized MMVQ decode.
- True one- or two-GPU tensor parallelism: vocab, heads, dense FFNs, experts,
  KV caches, and the MTP layer are sharded. Cross-card reductions use
  deterministic device-to-device copies and local reductions.
- oneDNN/XMX prefill (with fused oneDNN Graph SDPA prefill attention) and
  speculative verification where it wins; custom SYCL
  GEMV, attention, Gated DeltaNet, MoE, and Q8 kernels for the latency-bound
  paths where it does not.
- Full-attention KV caches plus constant-size recurrent Gated DeltaNet state.
  A conservative planner chooses a context from checkpoint size, cache slope,
  quantization, GPU count, chunk scratch, and MTP overhead.
- Startup allocation of weights, caches, model scratch, oneDNN workspaces,
  attention depth surfaces, and prompt-dependent Q8 MoE workspaces. Serving
  defaults to aborting if a device allocation is attempted after prewarm.
- Qwen vision: patch embedding, learned position interpolation, 2-D RoPE,
  block-local vision attention, merger, image/video embedding injection, and
  text 3-D M-RoPE. Video preprocessing follows Qwen's frame sampling and
  timestamp expansion.
- In-checkpoint MTP speculative decoding with a separate draft KV cache,
  batched target verification that reproduces plain decoding bitwise on
  9B/27B, device-side greedy argmax, and a recurrent-state-only rollback on
  partial rejection.
- OpenAI Chat Completions, legacy Completions, Responses, and Anthropic
  Messages APIs with SSE streaming, cancellation, authentication, CORS,
  metrics, and request tracing.
- Sampling over the full vocabulary: temperature, top-k, top-p, min-p,
  repetition/frequency/presence penalties, seed, logit bias, logprobs, and
  stop strings.
- Grammar-masked `json_object` and JSON Schema responses. Tool calls use
  Qwen's native XML format internally and are translated to each wire
  protocol; declared tool names and required/forced choices can be enforced
  at sampling time.

GGUF loading is intentionally not part of this runtime. Give it a local
Hugging Face snapshot or a repo id already present in the local Hugging Face
cache.

## Hardware and model matrix

The production path is built for Battlemage `bmg-g31` and tested with two
31.9-GiB Arc Pro B70 cards under oneAPI 2026.0.

| checkpoint | practical tier | cards | auto context |
|---|---:|---:|---:|
| Qwen3.5-0.8B | BF16 or Q8 | 1 | 262,144 |
| Qwen3.5-2B | BF16 or Q8 | 1 | 262,144 |
| Qwen3.5-9B | BF16 or Q8 | 1–2 | 262,144 |
| Qwen3.6-27B | BF16 | 2 | 147,456 plain / 188,416 text-only / 155,648 MTP |
| Qwen3.6-27B | Q8 | 1 | 16,384 |
| Qwen3.6-27B | Q8 | 2 | 262,144 |
| Qwen3.6-35B-A3B | Q8 | 2 | 262,144 |

Those are conservative allocation plans. BF16 plans each card from the
checkpoint's text, vision and MTP tensor groups and keeps a 0.5 GiB reserve on
the tightest card (8K steps); Q8 keeps 16K steps. `--no-vision` serves text only
and gives the vision tower's ~1.2 GiB on card 0 to the context, and MTP never
loads the tower (media is not served with speculative decoding). Pass
`--max-seq` to select another value up to the checkpoint's advertised
262,144-token window. BF16 35B-A3B is larger than the usable dual-B70 budget;
Q8 is the intended configuration. The server prints measured free VRAM after
load and prewarm. The 27B BF16 plans are validated on Qwen3.8-27B by sealed
real ingests with retrieval: 188,416 text-only and 147,456 with vision both
recover 4/4 planted facts, and MTP at 155,648 stays bitwise equal to plain
greedy decoding on a 147K-token prompt. Deepest-position prewarm has also been
run at 16,384 for one-card 27B Q8 and the full 262,144 for 35B-A3B Q8, plain
and MTP.

## Build

Dependencies are Intel oneAPI 2026, oneDNN, CMake, a C++20 compiler, and a
Python environment containing NumPy, Transformers, FastAPI/Uvicorn, Pillow,
and the Hugging Face client. FFmpeg/FFprobe are required for video.

```bash
source /opt/intel/oneapi/setvars.sh

cmake -B build-gpu \
  -DQWEN_GPU=ON \
  -DQWEN_GPU_DNNL=ON \
  -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-gpu --target qwen-gpu qwen-intel-serve -j
```

`./build.sh` builds the CPU oracle/tests and the GPU targets. Use
`./build.sh --cpu-only` when oneAPI is unavailable. The GPU build is AOT
compiled for B70 and the CPU oracle remains in a compiler-isolated `build/`
tree.

## Quick start

The examples use `/home/muks/torch/bin/python`; set `QWEN_PYTHON` or use
another environment if desired.

```bash
source /opt/intel/oneapi/setvars.sh

# One-card small-model chat.
/home/muks/torch/bin/python -m serve.chat \
  --model Qwen/Qwen3.5-2B --gpus 1

# Dual-B70 27B BF16 server; context is planned automatically.
/home/muks/torch/bin/python -m serve.server \
  --model Qwen/Qwen3.6-27B --gpus 2 --port 8080

# Same, text-only: no vision tower, largest BF16 context (188,416 on 27B).
/home/muks/torch/bin/python -m serve.server \
  --model Qwen/Qwen3.6-27B --gpus 2 --no-vision --port 8080

# One-B70 27B mode (Q8, conservative 16K auto context).
/home/muks/torch/bin/python -m serve.server \
  --model Qwen/Qwen3.6-27B --gpus 1 --q8 --port 8080

# Dual-B70 flagship MoE configuration.
/home/muks/torch/bin/python -m serve.server \
  --model Qwen/Qwen3.6-35B-A3B --gpus 2 --q8 --port 8080
```

Use `--pin-gpu 0`, `--pin-gpu 1`, or `--pin-gpu 0,1` to set the Level-Zero
device selection and card count together. `--no-flash-prefill` disables the
oneDNN/flash prefill tier for correctness experiments. Production should
leave it enabled.

By default each engine prewarms its widest prefill and deepest decode, then
arms allocation seal mode 2. This makes memory failure a startup event
instead of a mid-request event. `--lazy-allocations` disables that policy for
debugging; `--seal-allocs 0|1|2` overrides the post-load action.

## In-checkpoint MTP

No assistant checkpoint is needed: both Qwen3.6 checkpoints contain an
`mtp.*` decoder layer and head.

```bash
/home/muks/torch/bin/python -m serve.server \
  --model Qwen/Qwen3.6-27B --gpus 2 \
  --mtp --port 8080
```

Each round drafts `--draft-k` tokens (default 6) with the MTP head and
verifies them in one target forward. Verification reproduces plain T=1
decoding bit for bit -- its oneDNN GEMMs are row-invariant and each row's
attention repeats the decode kernel's arithmetic, batched so the rows share
one pass over the K/V cache -- on checkpoints whose
decode projections also run on oneDNN (hidden size >= 4096: 9B, 27B); the
0.8B/2B decode keeps faster hand-written GEMVs, so there verification agrees
within the oneDNN tier's band instead. A partial rejection rewinds only the
Gated DeltaNet state, replaying conv + scan over the accepted rows instead
of re-running the backbone, and a round cut off by a client disconnect is
discarded before the next request reuses the cache. On 27B greedy MTP output
is therefore identical to plain greedy output (`tools/spec_exact.sh` gates
this token by token and logit by logit); sampling uses target-model
acceptance/rejection. Plain greedy requests never download logit rows: the
draft and verify argmaxes run on the device.

Measured on 27B BF16, 2 cards, real chat prompts, 144 generated tokens,
against 18.8 tok/s for T=1 decoding on the same engine (19.2 tok/s plain):
code 55.5, reasoning 55.3, code edit 68.1, prose 35.2 tok/s at k=6; at a
91.5K-token context 56.4 vs 16.8 tok/s (k=6; 50.2 at k=4), and at a
147K-token context 54.0 vs 16.1 tok/s (k=6). The
gain is workload-dependent: low-acceptance text gains least. `--mtp-exact`
verifies with the tiled hand-written matmuls instead of oneDNN; it is much
slower and, unlike the default, not bitwise equal to plain decoding, so it
only serves A/B work. Image and
video input currently use the plain engine. For 27B, use BF16+MTP for
throughput at BF16 quality, and Q8+MTP for the most tokens per second: on a
code prompt it runs 74–82 tok/s at k = 3–6 against 31 tok/s plain Q8, and it
is bitwise equal to plain Q8 greedy. Use Q8 without MTP when maximum context
or a one-card deployment matters.

## Image and video

The CLI accepts one local image or video:

```bash
/home/muks/torch/bin/python -m serve.chat \
  --model Qwen/Qwen3.5-2B --gpus 1 \
  --prompt "Describe this." --image photo.jpg

/home/muks/torch/bin/python -m serve.chat \
  --model Qwen/Qwen3.6-27B --gpus 2 --q8 \
  --prompt "Summarize the events." --video clip.mp4
```

HTTP requests may interleave text, `image_url`, and `video_url` content
parts. URLs may be `data:`, HTTP, or HTTPS; encoded media is capped at
64 MiB. Video is uniformly sampled at 2 fps, bounded to 4–768 frames and a
512-MiB decoded-frame budget, then expanded into timestamped per-frame vision
blocks exactly as the Qwen processor expects. The decoded-media cache holds
16 content-addressed entries.

The vision tower reserves 4096 input patches by default. Set
`ORACLE_MAX_VISION_PATCHES` before startup to a value from 256 through 32768
that is divisible by the checkpoint's merge unit. Larger values consume more
upfront VRAM. Qwen3.5/Qwen3.6 has no audio tower; `input_audio` is rejected
with a capability error.

## HTTP APIs

One server exposes:

- `POST /v1/chat/completions`
- `POST /v1/completions`
- `POST /v1/responses`
- `POST /v1/messages`
- `POST /v1/messages/count_tokens`
- `GET /v1/models`, `/health`, and `/metrics`

Streaming is SSE on all three chat protocols. `--api-key` enables Bearer and
`x-api-key` authentication, `--cors-origins` controls browser access, and
`--trace-dir DIR` (or `ORACLE_TRACE_DIR`) records the request, normalized
chat, exact rendered prompt, raw model output, SSE frames, and usage/error
metadata. See [Serving](docs/serving.md) for request examples and protocol
details.

## Benchmarks

`tools/bench.sh` exercises the same split-final-token prefill, logits
download, host sampling, and decode path as serving:

```bash
./tools/bench.sh \
  --model Qwen/Qwen3.6-27B --gpus 2 \
  --prompt "Explain deterministic reductions." \
  --decode 32 --repeats 3

./tools/bench.sh \
  --model Qwen/Qwen3.6-35B-A3B --gpus 2 --q8 \
  --prompt-tokens 16,128,1024 --decode 32
```

Measured on 2× B70, oneDNN enabled, strict allocation sealing:

| model/mode | prompt | prefill | decode | acceptance | free VRAM |
|---|---:|---:|---:|---:|---:|
| 27B BF16 plain | synthetic T=512 | 1906.8 tok/s | **19.56 tok/s** | — | 4.99 / 6.22 GiB |
| 27B BF16 plain | synthetic T=2048 | 2740.5 tok/s | **19.55 tok/s** | — | 4.99 / 6.22 GiB |
| 27B BF16 plain | synthetic T=65,536 | 2418.5 tok/s | **17.50 tok/s** | — | 3.09 / 4.32 GiB |
| 27B Q8 plain | synthetic T=512 | 1050.0 tok/s | 26.9 tok/s | — | 16.48 / 17.71 GiB |
| 27B Q8 plain | synthetic T=2048 | 1459.6 tok/s | 29.8 tok/s | — | 16.48 / 17.71 GiB |
| 9B BF16, 1 GPU | synthetic T=128 | 717.2 tok/s | 30.2 tok/s | — | 13.45 GiB |
| 27B Q8 plain, 1 GPU | real chat, T=18 | 31.4 tok/s | 17.5 tok/s | — | 2.77 GiB |
| 27B BF16 plain | real chat, T=32 | 187.2 tok/s | 17.0 tok/s | — | 4.95 / 6.18 GiB |
| 27B BF16 MTP k=4 | synthetic T=512 | 1551.2 tok/s | 48.1 tok/s | 89.3% | 4.40 / 5.63 GiB |
| 27B Q8 plain | real chat, T=57 | 203.1 tok/s | 31.2 tok/s | — | 16.54 / 17.76 GiB |
| 27B Q8 MTP k=4 | same | 198.5 tok/s | 56.9 tok/s | 45.6% | 17.33 / 17.33 GiB |
| 35B-A3B Q8 plain | real chat, T=23 | 221.1 tok/s | 77.0 tok/s | — | 13.15 / 14.33 GiB |
| 35B-A3B Q8 MTP k=4 | same | 213.1 tok/s | 73.0 tok/s | 75.0% | 12.69 / 13.87 GiB |

These are batch-1 serving numbers, not isolated kernel timings. Prompt
content and length affect both attention cost and MTP acceptance; the short
real-chat rows are dominated by fixed per-request cost and are not comparable
to the pp512/pp2048 rows. The BF16 MTP and 35B-A3B rows predate the Gated
DeltaNet scan rewrite and understate current prefill; the 27B Q8 real-chat
rows are re-measured with the multi-row Q8 verify kernel. The first three rows
are re-measured on the current engine:
- fused SDPA prefill attention;
- the hoisted Gated DeltaNet gates;
- the fused XMX decode attention (64K decode 17.51 tok/s against 16.96 for the
  previous ESIMD kernels in the same session);
- two-card prefill run as two microbatches that hide the cross-card exchange;
- the chunked (WY) Gated DeltaNet prefill.

Microbatching raised those rows from 1780 / 2121 / 1905 to 1856 / 2609 / 2308
tok/s, and the chunked Gated DeltaNet prefill to 1907 / 2741 / 2419; neither
touches decode. A sealed 98,304-token real ingest takes 47.5 s, against 49.2 s
with the sequential Gated DeltaNet scan in the same session, 58.1 s before
microbatching and 107.7 s before the fused SDPA tier
([VERIFICATION.md](VERIFICATION.md)).

[docs/comparison-2026-12-08.md](docs/comparison-2026-12-08.md) is the latest
four-engine run (llama.cpp at HEAD with tensor split and MTP, irun, this repo);
it supersedes the llama.cpp ratios below.

[docs/comparison.md](docs/comparison.md) is the head-to-head against the two
other B70 Qwen engines on this box and against llama.cpp's SYCL backend, all
on identical token streams. Short version for 27B on two cards: this engine is
ahead of llama.cpp in every prefill/decode quadrant — 2.1x on BF16 prefill
since the microbatched and chunked Gated DeltaNet prefill (1.46–1.73x in the
head-to-head session), 2.3x on Q8 prefill, and 1.7–2.2x on decode. The dense BF16 port now
also leads `irun` at every tested model/depth point: 27B reaches **19.57 vs
19.1 tok/s at 512**, **19.56 vs 18.9 at 2K**, and **17.51 vs 15.70 at 64K**.
The full 0.8B/2B/9B/27B matrix is in
[docs/comparison.md](docs/comparison.md). Optional `--llama-pp`/`--llama-tg`
values print ratios without discovering another runtime; the CPU baseline is in
[notes/llamacpp_setup.md](notes/llamacpp_setup.md).

Long-context ingestion, depth curves, and retrieval are a separate harness:

```bash
./tools/longctx.sh --model Qwen/Qwen3.6-27B --gpus 2 --target 96000 \
  --needles 4 --decode-at 8192,32768,65536
```

## Correctness and internals

- [GPU engine and memory model](docs/gpu.md)
- [Serving protocols, tools, JSON, and media](docs/serving.md)
- [Float64 CPU oracle](docs/oracle.md)
- [B70 cross-implementation comparison](docs/comparison.md)
- [Remaining work and next-session handoff](docs/remaining-work.md)
- [Qwen architecture contract](ARCHITECTURE.md)
- [Verification methodology and measured gates](VERIFICATION.md)

Run the local regression suite with:

```bash
ctest --test-dir build --output-on-failure
/home/muks/torch/bin/python tests/serve_tests.py       # no GPU needed
```

The wire-level adapter gates need a card. They start and stop their own
server, and write the recorded frames to `tests/fixtures/live`:

```bash
/home/muks/torch/bin/python tests/live_api_tests.py \
  --spawn --model Qwen/Qwen3.5-0.8B --gpus 1
```

The runtime is single-stream and batch 1 by design. Requests to one loaded
engine serialize; run separate pinned processes for independent concurrent
models.
