# Remaining work and next-session handoff

This document is the continuation point after the first complete
`qwen-intel-serve` production pass. The current implementation is usable for
batch-1 evaluation on one or two Arc Pro B70 cards; the work below is about
proving the remaining production claims, extending coverage, and tuning
paths that are correct but not yet optimal.

## Scope constraint

The original pass was told **not to inspect any other repository** and used
only `/home/muks/code/gemma-f64-oracle`. That constraint was lifted for the
second pass: the user asked for a head-to-head against `/home/muks/code/irun`
and `/home/muks/qwen35-f64-oracle`, both of which were built and run here.
The result is [docs/comparison.md](comparison.md).

Still not inspected or run: a llama.cpp checkout. The llama.cpp figures quoted
in the comparison come from evidence already on this box
(`notes/llamacpp_setup.md` for CPU, `/home/muks/Running-Qwen3.6-MTP-27B-on-two-B70s.md`
for the SYCL B70 runbook). `tools/bench.sh` still accepts externally supplied
`--llama-pp`/`--llama-tg` numbers without discovering another installation.
Re-running llama.cpp SYCL on the exact same token stream is the one remaining
gap in that comparison.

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

### 1. Real long-context ingestion and quality — tooling done, coverage partial

`tools/longctx.sh` now does this: it feeds a real multi-chunk prompt through
the serving path, times every chunk, measures decode at several real depths,
plants needles at known fractions of the target and retrieves them, and keeps
allocation seal mode 2 armed throughout.

```bash
./tools/longctx.sh --model Qwen/Qwen3.6-27B --gpus 2 --target 96000 \
  --needles 4 --decode-at 8192,32768,65536 --json-out out.json
```

**The first real run found a production bug.** The attention tiers size their
score/probability surfaces from the query block times the context length and
fit them exactly, so an *intermediate* depth reallocates — and prewarm never
reaches one, because it executes only the widest chunk at max depth (which
routes to the streaming flash tier) and one token at max depth (which routes
to split-decode). A sealed server therefore aborted partway through a 96K
ingest, on the short-prefill-against-a-deep-cache shape that prefix reuse
produces on every follow-up turn of a long conversation. Fixed by
`Backend::reserve_attn_scratch`, called from `GpuModel::prewarm_scratch`,
which takes those surfaces to their bounded ceilings before sealing. This is
the strongest argument yet for keeping seal mode 2 on by default.

**27B BF16, two cards, 96,000 real tokens — passes.** 146.8 s end to end
(654 tok/s averaged over the whole ingest), 4/4 needles recovered from ~19K,
~38K, ~58K and ~77K, seal mode 2 armed throughout, 1.62 / 2.85 GiB free at the
end. The depth curves are the useful part:

| depth | per-chunk prefill | decode |
|---:|---:|---:|
| ~8K | 922 tok/s | 16.75 tok/s |
| ~33K | 757 tok/s | 15.72 tok/s |
| ~66K | 572 tok/s | 13.45 tok/s |
| ~96K | 462 tok/s | 11.33 tok/s |

Both fall by roughly a third from 8K to 96K, which is the full-attention
O(N²) term arriving — the Gated DeltaNet state is O(1) in depth, so this is
attention, not the scan. That is the measurement the "depth-sensitive
attention" item below was waiting on.

Still to run: 27B BF16 MTP near 81K, 27B Q8 one-card near 16K, 27B Q8 two-card
near 262K, and 35B-A3B Q8 near 262K. Do not describe 262K as fully
production-proven until at least the 35B Q8 full ingest and its retrieval
check complete. Output comparison between chunk sizes is also not implemented
yet (`--chunk` is a construction parameter, so it needs two engine instances).

### 2. B70-to-B70 comparison — done

[docs/comparison.md](comparison.md) records the head-to-head against
`/home/muks/code/irun`, `/home/muks/qwen35-f64-oracle`, and llama.cpp's SYCL
backend, all on identical token streams, with raw commands. llama.cpp was
rebuilt here with the runbook's own flags and driven through `llama-server`'s
`/completion`, which accepts a token-id array, so no tokenizer sits between
the engines.

This engine leads three of the four prefill/decode quadrants: Q8 prefill
(743/920 vs 459/619), Q8 decode (26.6/29.2 vs 13.8/13.5) and BF16 decode
against llama.cpp (16.4/17.4 vs 9.9/9.8). It does **not** lead BF16 prefill at
the wider batch — llama.cpp does pp2048 at 1305 tok/s against our 1064, and
its lead grows with batch size. `irun` still leads BF16 decode outright.

Two build facts worth carrying forward: this llama.cpp revision refuses
`-sm tensor` without flash attention, and with it a 27B BF16 prefill did not
finish in 20 minutes on this box, so the runbook's tensor-split numbers are
not currently reproducible. Everything measured is `-sm layer`.

### 3. Live Responses and Anthropic agent loops — done

`tests/live_api_tests.py` drives a real server over HTTP/SSE and passes 65/65:
Responses and Anthropic streaming and non-streaming framing, event ordering
and sequence numbering, tool call plus tool-result replay and a second
assistant turn, `previous_response_id` chaining (and its 404), Anthropic
`tool_use`/`tool_result`, `count_tokens`, reasoning separation, guided JSON
Schema, and client disconnect mid-stream followed by a clean next request.

It records wire fixtures to `tests/fixtures/live`, and `tests/serve_tests.py`
gained 18 GPU-free framing gates that drive both SSE framers over a canned
delta sequence and assert the event grammar (28/28 -> 46/46).

The same suite passes 65/65 again with `--mtp`, which covers guided JSON and
every tool path under speculative decoding. Not yet covered: running it
against a 27B rather than the 0.8B bring-up model.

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

### Prefill — the Gated DeltaNet scan was the whole story (fixed)

Phase attribution (`ORACLE_GPU_PROBE`, added this pass) put the recurrent scan
at **81% of 27B BF16 pp2048** — everything else, including both matmul classes
and the cross-card reduction, shared the remaining fifth. Rewriting it
(SLM-resident head state plus cooperating lanes per output column) took BF16
pp2048 from 454 to 1064 tok/s and pp512 from 409 to 971. See
[docs/comparison.md](comparison.md) for the tier sweep, the oracle scores, and
the determinism argument.

It is not enough to take BF16 prefill, though: llama.cpp does the same shape
at 1305 tok/s (measured, same token stream) against our 1064, and its margin
widens with batch. Its BF16 path is a straight oneDNN/XMX GEMM over unpacked
weights with no scan to amortize; ours pays for 48 recurrent layers. Closing
that needs the chunked delta rule below, not more tuning of the sequential
scan. Q8 prefill is the reverse — we are 1.5-1.6x ahead there, because
llama.cpp's quantized prefill runs its own MMQ/dequant kernels.

Next levers on that kernel, in order of expected value:

- the two state passes per token are still separate read-modify-writes; fusing
  them needs the `decay` multiply folded into pass 2, which changes rounding;
- `LPD=8` was only 3% faster than `LPD=4`, so the scan is no longer
  latency-starved — the next real step is a chunked (matrix-form) delta rule,
  which is a different algorithm and a full correctness campaign;
- re-run the attribution after any of the above: the ranking has changed and
  MLP and the cross-card reduction are now the next two costs.

### Q8 prefill

Q8 pp512 (743 tok/s) still trails BF16 (971) and llama.cpp's Q8 pp512 (818),
because the large-T path dequantizes each matrix to BF16 scratch before
oneDNN. That gap was hidden while the scan dominated; it is now the visible
one. Profile:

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

`tools/longctx.sh --decode-at` measures this now. The 27B BF16 two-card curve
is above: decode 16.75 -> 11.33 tok/s and per-chunk prefill 922 -> 462 tok/s
between 8K and 96K. Tune the bounded fused-attention slab
(`ORACLE_FUSED_SLAB`) and the flash-decode variants (`ORACLE_GPU_FLASH_DECODE`)
against that curve, and re-measure at 262K on the configurations that reach
it. Do not weaken deterministic behavior or allow post-seal growth.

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

Done this pass:

- FastAPI `@app.on_event("shutdown")` replaced with a lifespan handler.
- Dead compatibility surfaces removed after confirming no local callers:
  `serve/gguf_meta.py`, the `mmproj`/`mmproj_place` parameters and the
  `oracle_mmproj_load`/`oracle_mmproj_free`/`oracle_forward_media` exports
  (Qwen's tower is in the checkpoint and reaches the GPU through
  `oracle_forward_vision`), and the unused private `moe_gemv_all_q8` kernel.
  `oracle_open` lost two parameters, so the shared library and `serve/engine.py`
  must be rebuilt together.

Still open:

- Decide whether to rename legacy `oracle_*` Prometheus metrics and
  `ORACLE_*` environment variables. Preserve aliases if external dashboards
  already consume them.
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
