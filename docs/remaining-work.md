# Remaining work and next-session handoff

This document is the continuation point after the first complete
`qwen-intel-serve` production pass. The current implementation is usable for
batch-1 evaluation on one or two Arc Pro B70 cards; the work below is about
proving the remaining production claims, extending coverage, and tuning
paths that are correct but not yet optimal.

## Scope constraint

The user explicitly required: **do not inspect any other repository**.
During this pass, the only external repository consulted was the permitted
reference:

```text
/home/muks/code/gemma-f64-oracle
```

Continue to work from this repository and that reference only. In particular,
do not inspect or run a llama.cpp checkout unless the user explicitly changes
the constraint. `notes/llamacpp_setup.md` is evidence already inside this
repository and is safe to use. `tools/bench.sh` accepts externally supplied
`--llama-pp`/`--llama-tg` numbers without discovering another installation.

## Current environment

- Workspace: `/home/muks/qwen-intel-serve`
- Hardware: 2× Intel Arc Pro B70, 31.9 GiB each
- Toolchain: oneAPI 2026.0, Level-Zero, oneDNN 2026.0
- Python: `/home/muks/torch/bin/python`
- GPU build:

  ```bash
  source /opt/intel/oneapi/setvars.sh
  cmake -B build-gpu -DQWEN_GPU=ON -DQWEN_GPU_DNNL=ON \
    -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release
  cmake --build build-gpu --target qwen-gpu qwen-intel-serve -j1
  ```

Use target-specific `-j1` when rebuilding the GPU binaries if the oneAPI
compiler crashes during a large parallel build. The current shared library
is linked to `libdnnl.so.3` and was compiled with
`ORACLE_GPU_DNNL=1`.

Cached checkpoints used in verification:

```text
Qwen3.5-0.8B:
/home/muks/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17

Qwen3.5-2B:
/home/muks/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc

Qwen3.5-9B:
/home/muks/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a

Qwen3.6-27B:
/home/muks/.cache/huggingface/hub/models--Qwen--Qwen3.6-27B/snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9

Qwen3.6-35B-A3B:
/home/muks/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/995ad96eacd98c81ed38be0c5b274b04031597b0
```

## Verified baseline

The following are passing now:

- dense and MoE text in BF16 and Q8_0;
- one- and two-GPU tensor parallelism;
- oneDNN/XMX prefill and fast speculative verification;
- full attention plus recurrent Gated DeltaNet state;
- packed/split experts, grouped MoE prefill, singleton fusion, and shared
  expert;
- in-checkpoint MTP with target verification and recurrent-state
  rollback/replay;
- image, video, mixed image+video prompts, vision 2-D RoPE, and text 3-D
  M-RoPE;
- OpenAI Chat/Completions/Responses and Anthropic adapters;
- sampling, stop strings, reasoning separation, guided JSON/JSON Schema, and
  required/forced tool names;
- startup preallocation followed by allocation seal mode 2.

Deepest-position sealed prewarm passes at:

| configuration | allocated context | free VRAM after prewarm |
|---|---:|---:|
| 27B Q8, 1 GPU | 16,384 | 1.95 GiB |
| 27B BF16, 2 GPU | 98,304 | 1.88 / 3.11 GiB |
| 27B BF16 MTP, 2 GPU | 81,920 | 1.71 / 2.94 GiB |
| 35B-A3B Q8, 2 GPU | 262,144 | 10.45 / 11.63 GiB |
| 35B-A3B Q8 MTP, 2 GPU | 262,144 | 9.74 / 10.93 GiB |

Important distinction: these runs allocate the full caches and execute the
deepest-position attention path, but prewarm deliberately sets cache depth
without ingesting a real full-length prompt. They prove memory fit and kernel
reachability, not long-context semantic quality or full-prefill wall time.

Measured short-context serving baselines:

| model/mode | prefill | decode | acceptance |
|---|---:|---:|---:|
| 9B BF16, 1 GPU, T=128 | 717.2 tok/s | 30.2 tok/s | — |
| 27B Q8, 1 GPU, T=18 | 31.4 tok/s | 17.5 tok/s | — |
| 27B BF16, 2 GPU, real T=32 | 187.2 tok/s | 17.0 tok/s | — |
| 27B BF16 MTP k=4 | 183.1 tok/s | 44.7 tok/s | 89.3% |
| 27B Q8, 2 GPU, T=23 | 74.6 tok/s | 28.5 tok/s | — |
| 27B Q8 MTP k=4 | 72.9 tok/s | 20.9 tok/s | 75.0% |
| 35B-A3B Q8, 2 GPU, T=23 | 221.1 tok/s | 77.0 tok/s | — |
| 35B-A3B Q8 MTP k=4 | 213.1 tok/s | 73.0 tok/s | 75.0% |

The length-matched 27B BF16 T=91 row is 312.4 prefill / 16.9 decode tok/s.
Against the CPU llama.cpp numbers already recorded in this repository
(70.52/1.20), that is 4.43×/14.09×. This is explicitly GPU versus CPU; there
is no measured llama.cpp SYCL comparison yet.

Current recommended modes:

- 27B throughput: BF16 + MTP, two cards.
- 27B maximum context: Q8 plain, two cards.
- 27B one-card: Q8 plain, conservative 16K context.
- 35B-A3B: Q8 plain, two cards. MTP currently regresses this workload.

## Priority 0: proof still required

### 1. Real long-context ingestion and quality

Run actual chunked prefills rather than only the depth prewarm:

- 27B BF16 near 98K;
- 27B BF16 MTP near 81K;
- 27B Q8 one-card near 16K;
- 27B Q8 two-card near 262K;
- 35B-A3B Q8 near 262K.

Add benchmark support for:

- elapsed time and effective prompt throughput per chunk;
- decode rate at several real depths;
- allocation-seal survival throughout the ingest;
- a deterministic needle/retrieval probe at multiple locations;
- output comparison between one-shot and chunked ingestion where both fit.

Do not describe 262K as fully production-proven until at least the 35B Q8
full ingest and a retrieval check complete. Expect this to be a long-running
GPU test; keep user-visible progress updates active.

### 2. B70-to-B70 llama.cpp comparison

The user's desired end state includes beating llama.cpp. The current evidence
only compares B70 execution with the CPU baseline already stored here.

Because of the repository constraint, the next session must either:

1. ask the user for independently measured llama.cpp SYCL pp/tg numbers and
   feed them to:

   ```bash
   ./tools/bench.sh ... --llama-pp VALUE --llama-tg VALUE
   ```

2. or obtain explicit permission before accessing a llama.cpp checkout.

Match model, quantization, token count, prompt IDs, context depth, GPU count,
and decode length. Record raw commands and medians; do not compare mismatched
prompt lengths as if they were equivalent.

### 3. Live Responses and Anthropic agent loops

Live HTTP validation currently covers:

- `/health`;
- ordinary Chat Completions with clean Qwen EOS handling;
- strict JSON Schema (`{"ok": true}`);
- `tool_choice:"required"` translated to an OpenAI `tool_calls` item.

The Responses and Anthropic adapters pass host tests but need complete live
round trips:

- streaming and non-streaming framing;
- tool call, tool result replay, and second assistant turn;
- Responses `previous_response_id`;
- Anthropic `tool_use`/`tool_result`;
- reasoning fields;
- disconnect cancellation;
- guided JSON under MTP.

Prefer SDK-driven tests plus captured wire fixtures so regressions can enter
`tests/serve_tests.py` without requiring a GPU for every run.

### 4. Soak and failure testing

Run repeated mixed workloads for several hours with seal mode 2:

- short and long text;
- alternating image/video and text;
- grammar and tool calls;
- prefix reuse and forced resets;
- MTP accept/reject churn;
- client disconnects;
- malformed/oversized media;
- context overflow before and during streaming.

Track VRAM, host RSS, file descriptors, response latency, and whether caches
return to their expected state after cancellation.

## Priority 1: performance

### Q8 prefill

27B Q8 prefill (74.6 tok/s on the short real prompt) is much slower than BF16
because the current large-T path dequantizes matrices to BF16 scratch before
oneDNN. Profile:

- dequantization traffic;
- repeated dequantization of unchanged matrices across chunks;
- whether a bounded persistent/repacked Q8 oneDNN representation is viable;
- direct int8/XMX with checkpoint per-32 scales without degrading output.

Preserve startup allocation and deterministic reductions. The existing
`ORACLE_Q8_XMX` experiment is intentionally not default: it was no faster on
the tested shape and reduced MTP acceptance.

### MTP regressions

Q8 MTP is slower than Q8 plain on 27B, and 35B-A3B MTP is slower than plain.
Profile draft, target verification, vocabulary head, and rollback separately.
Sweep `draft_k` over a corpus of real prompts rather than filler tokens.

Likely policy after measurement:

- retain 27B BF16 MTP as the throughput default;
- leave 27B Q8 and 35B-A3B Q8 plain by default unless per-round cost falls;
- select MTP based on measured acceptance/cost, not model capability alone.

### Depth-sensitive attention

Measure decode at 4K, 16K, 64K, 98K, and 262K where each model fits. Tune the
bounded fused-attention slab and flash-decode variants from those results.
Do not weaken deterministic behavior or allow post-seal growth.

## Priority 1: feature extensions

- Media plus MTP: the current server rejects image/video with speculative
  decoding. Correct support requires draft state to start from the same
  materialized multimodal prefix and preserve its 3-D positions.
- Broader JSON Schema: current strict grammar covers the documented local
  subset. Add `$ref`/`$defs`, `anyOf`/`oneOf`, numeric bounds, string length
  and patterns, array maxima/uniqueness, then extend C++ and token-level
  tests together.
- Continuous batching/concurrency: the engine is intentionally batch 1 and
  the server serializes requests. This is a new scheduling/memory project,
  not a small frontend change.
- Audio is not a backlog item for these checkpoints: Qwen3.5/Qwen3.6 has no
  audio tower. Keep the explicit capability error.

## Priority 2: cleanup and release engineering

- Replace deprecated FastAPI `@app.on_event("shutdown")` with a lifespan
  handler.
- Decide whether to rename legacy `oracle_*` Prometheus metrics and
  `ORACLE_*` environment variables. Preserve aliases if external dashboards
  already consume them.
- Remove unused compatibility surfaces after confirming no local callers:
  `serve/gguf_meta.py`, inherited mmproj arguments, and the unused private
  `moe_gemv_all_q8` kernel.
- Add an installable Python package or launcher that checks oneAPI, shared
  library, FFmpeg, and model-cache prerequisites.
- Add systemd/container examples, reverse-proxy/TLS guidance, log rotation,
  and production authentication notes.
- Add CI for CPU tests, serving tests, formatting, and an optional B70 runner.
- Capture benchmark results as JSON artifacts with checkpoint revision,
  driver/toolchain versions, environment toggles, and commit ID.

## Invariants to preserve

Several correctness bugs were already found and fixed. Keep these invariants:

1. A prompt's final token always runs through the canonical T=1 decode kernel.
   `Engine.ensure`, `SpecEngine.prefill`, `qwen-gpu generate`, and benchmark
   code must remain consistent.
2. Serving defaults to prewarm followed by allocation seal mode 2. Do not
   hide a missing reservation by disabling the seal.
3. Q8 activation scratch must cover prompt-dependent MoE singleton fan-out,
   not only the all-zero warmup's repeated experts.
4. Two-card reductions use deterministic device-to-device staging and local
   fixed-order reduction; do not introduce peer atomics or unordered sums.
5. MTP partial rejection restores recurrent state and replays committed rows.
6. Media token accounting uses the expanded/materialized image/video prompt,
   including Qwen video timestamps and per-frame grids.
7. Small Qwen snapshots without `generation_config.json` derive both
   `<|im_end|>` and `<|endoftext|>` stop IDs from tokenizer metadata.
8. `top_k=0` means the full vocabulary; do not restore the inherited hidden
   512-token cap.

## Key files

- GPU model orchestration: `src/gpu/gpu_model.cpp`
- SYCL/oneDNN backend: `src/gpu/sycl_backend.cpp`
- vision tower: `src/gpu/vision_model.cpp`
- C ABI and MTP transaction state: `src/gpu/c_api.cpp`
- plain Python engine: `serve/engine.py`
- MTP frontend: `serve/spec.py`
- HTTP server and protocol core: `serve/server.py`
- video/image decoding: `serve/media.py`
- sampling: `serve/sampler.py`
- tool-name FSM: `serve/tool_grammar.py`
- JSON grammars: `src/json_grammar.h`, `src/json_schema.h`
- benchmark harness: `tools/bench.py`
- host serving gates: `tests/serve_tests.py`
- full operator guide: `README.md`
- verification record: `VERIFICATION.md`

## Final checks before continuing

At this handoff the following pass:

```text
ctest --test-dir build --output-on-failure
  2/2 passed

/home/muks/torch/bin/python tests/serve_tests.py
  28/28 passed

/home/muks/torch/bin/python -m compileall -q serve py tools tests/serve_tests.py
  passed

git diff --check
  passed
```

Re-run these after each logical slice. GPU changes should also rebuild both
`qwen-gpu` and `qwen-intel-serve`, then run at least the 0.8B sealed smoke
test before loading a flagship checkpoint.
