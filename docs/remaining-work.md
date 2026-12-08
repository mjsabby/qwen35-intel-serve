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

llama.cpp was then also built and run here, at `/home/muks/llama.cpp`
@`571d0d540`, to close the last gap in that comparison — and reading its SYCL
Gated DeltaNet kernel is what produced the column-parallel scan. `tools/bench.sh`
still accepts externally supplied `--llama-pp`/`--llama-tg` numbers without
discovering another installation, and `tools/llamacpp_bench.py` drives the
llama.cpp side explicitly.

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
- fused prefill attention (one oneDNN Graph SDPA partition per chunk; a
  sealed 27B 98K ingest runs 1.72x faster than on the GEMM tier);
- full attention plus recurrent Gated DeltaNet state;
- packed/split experts, grouped MoE prefill, singleton fusion, and shared
  expert;
- in-checkpoint MTP whose greedy output is bitwise identical to plain
  decoding on 9B/27B (verification repeats the T=1 decode arithmetic for
  every row, batched over one K/V pass; partial rejection replays only the
  recurrent state);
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
| 27B BF16 MTP, 2 GPU (real 91,557-token ingest + MTP decode) | 98,304 | 0.89 / 2.12 GiB |
| 27B BF16, 2 GPU (fused prefill attention, real 98,307-token ingest) | 98,912 | 2.00 / 3.23 GiB |
| 27B BF16, 2 GPU, auto plan (real 146,853-token ingest, 4/4 needles) | 147,456 | 0.60 / 1.83 GiB |
| 27B BF16 text-only (`--no-vision`), 2 GPU, auto plan (real 187,803-token ingest, 4/4 needles) | 188,416 | 0.57 / 0.57 GiB |
| 27B BF16 MTP, 2 GPU, auto plan (147,360-token prompt, MTP bitwise == plain) | 155,648 | 0.68 / 0.68 GiB |
| same, batched verify attention (8-row scratch reserved) | 155,648 | 0.62 / 0.62 GiB |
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
| 27B Q8, 2 GPU, real T=57 (2026-12-08) | 203.1 tok/s | 31.2 tok/s | — |
| 27B Q8 MTP k=4, same prompt | 198.5 tok/s | 56.9 tok/s | 45.6% |
| 35B-A3B Q8, 2 GPU, T=23 | 221.1 tok/s | 77.0 tok/s | — |
| 35B-A3B Q8 MTP k=4 | 213.1 tok/s | 73.0 tok/s | 75.0% |

Most of those short real-chat rows predate the Gated DeltaNet scan rewrites
and are dominated by fixed per-request cost; they are kept only because the
BF16 MTP and 35B-A3B configurations have not been re-measured since. The 27B
Q8 rows are current. The batch-shaped numbers that are current, and the
measured llama.cpp SYCL comparison, are in [docs/comparison.md](comparison.md)
and [docs/comparison-2026-12-08.md](comparison-2026-12-08.md).

Current recommended modes:

- 27B throughput at BF16 quality: BF16 + MTP, two cards (auto context 155,648).
- 27B fastest: Q8 + MTP, two cards (74–82 tok/s on code at k = 3–6).
- 27B maximum context at BF16 quality: BF16 `--no-vision`, two cards (auto
  188,416); with vision, 147,456.
- 27B maximum context overall: Q8 plain, two cards (262,144).
- 27B one-card: Q8 plain, conservative 16K context.
- 35B-A3B: Q8 plain, two cards. MTP regressed this workload before the
  multi-row Q8 verify kernel and has not been re-measured since.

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

**27B BF16, two cards, 98,304 real tokens — passes.** The final-policy run
ingests the prompt in 107.2 s (916.7 tok/s average), recovers 4/4 needles from ~19K,
~39K, ~59K and ~79K, keeps seal mode 2 armed throughout, and leaves
1.60 / 2.83 GiB free. The first/second-half chunk rates are
1376.3 / 735.5 tok/s. Decode is 18.74/18.22/17.36 tok/s at 8K/32K/64K
and 16.43 tok/s at final depth 98,368.

**With fused prefill attention (oneDNN Graph SDPA, 2026-12-07)** the same gate
ingests in **62.5 s (1573.2 tok/s)** against 107.7 s for the GEMM tier in the
same session: per-chunk rates 1814.9 → 1496.5 tok/s (first → second half)
instead of 1371.6 → 729.1, the ~97K-deep chunk at 1394 instead of 559 tok/s.
Decode is unchanged (18.24/17.39/16.43 tok/s at 32K/64K/98K), retrieval is
4/4, the seal held, and 2.00 / 3.23 GiB stay free. Retrieval is now asked
inside a non-thinking chat turn; `--raw-prompt` restores the old completion,
which on Qwen3.8 is a near-tie between answering and opening a think block
(see [VERIFICATION.md](../VERIFICATION.md)).

For context, this was the depth curve before the Qwen-specific ESIMD decode
path landed:

| depth | per-chunk prefill | decode |
|---:|---:|---:|
| ~8K | 1567 tok/s | 17.03 tok/s |
| ~33K | 1137 tok/s | 15.71 tok/s |
| ~66K | 763 tok/s | 13.45 tok/s |
| ~96K | 562 tok/s | 11.28 tok/s |

Prefill still exposes the full-attention O(N²) term — the Gated DeltaNet state
is O(1) in depth — but the old decode slope was primarily an inefficient
attention kernel, not an unavoidable limit. The new path raises final-depth
decode from the old 11.28 tok/s near 96K to 16.43 tok/s at 98K. The same was
true of the prefill slope: the fused SDPA tier halves the second-half chunk
cost of a 98K ingest (729 → 1497 tok/s).

**Planned contexts at the new auto plan (2026-12-07).** Text-only
(`--no-vision`) at 188,416 ingests 187,803 real tokens in 137.3 s (1367.9
tok/s; per-chunk 1641.0 -> 1201.2 tok/s), decodes 17.29 / 15.53 / 14.40 tok/s
at 65K / 131K / 188K, recovers 4/4 needles from ~38K-150K, and keeps the seal;
with vision at 147,456 the same gate ingests 146,853 tokens in 99.8 s and also
recovers 4/4. Free memory after prewarm is 0.57 / 0.57 and 0.60 / 1.83 GiB, as
the planner's reserve predicts; over each run it fell by ~60 MiB with the seal
held, i.e. driver-side growth (most likely the compiled prefill-attention
partitions, one per new context length), which the 0.5 GiB reserve covers.
With microbatched two-card prefill and the XMX decode kernel, the 188,416
text-only gate ingests in 116.8 s (per-chunk 2,056 → 1,371 tok/s), decodes at
15.96 tok/s at 188K, recovers 4/4 and leaves 0.59 GiB free after prewarm. The
chunked Gated DeltaNet prefill takes it to 112.2 s (2,150 → 1,416 tok/s per
chunk), 4/4, with 0.54 GiB free after prewarm (its ~52 MiB of scratch, which
the planner now counts without moving the plan).
MTP at 155,648 keeps greedy MTP bitwise equal to plain decoding on a
147,360-token prompt (25.64 vs 14.65 tok/s, acceptance 0.74). Retrieval asks
each needle after a reset and a full re-prefill: a Gated DeltaNet cache cannot
roll back to an arbitrary position, so a prompt that diverges inside the
cached tokens re-ingests everything (see "GDN-aware prefix reuse" below).

Still to run: 27B Q8 one-card near 16K, 27B Q8 two-card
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

This engine leads llama.cpp in all four prefill/decode quadrants: BF16 prefill
(1562/1880 vs 910/1305), Q8 prefill (1046/1438 vs 459/619), BF16 decode
(16.6/17.5 vs 9.9/9.8) and Q8 decode (26.8/29.6 vs 13.8/13.5). After the
dense decode port, this engine also leads `irun` at every tested
0.8B/2B/9B/27B depth. On 27B the final results are 19.20 vs 19.1 at 512,
19.17 vs 18.9 at 2K, and 17.33 vs 15.70 tok/s at 64K.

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

### Prefill — the Gated DeltaNet scan was the whole story (fixed, twice)

Phase attribution (`ORACLE_GPU_PROBE`, added this pass) put the recurrent scan
at **81% of 27B BF16 pp2048**. Two rewrites took it to 24%, and BF16 pp2048
from 454 to **1880 tok/s** — past llama.cpp's measured 1305 on the same token
stream. [docs/comparison.md](comparison.md) has the tier sweep, the oracle
scores and the determinism argument.

The second rewrite is the one that mattered, and the idea came from reading
llama.cpp's own SYCL GDN kernel. Both engines run a *sequential* scan there —
llama.cpp's has a `TODO: Add chunked kernel for even faster pre-fill` right
above its launch — so the chunked delta rule was never the reason they were
faster. The reason was the decomposition: they do not fuse the output RMSNorm
into the scan, so a subgroup can own a single state column and hold it in
registers, and their grid is `H x n_seqs x S_v/4` groups instead of one per
head. Porting that shape took our launch from 24 work-groups to 768.

The chunked (matrix-form) delta rule is therefore still unexplored by anyone
here, and is the next big step if prefill needs more: it replaces the scan
with GEMMs the DPAS engines can eat, at the cost of a different algorithm and
a full correctness campaign.

**Update (2026-12-08): the chunked form is implemented** and is the default
for prefill calls of at least 64 rows (`gdn_chunk_prep` / `_state` / `_out`,
[docs/gpu.md](gpu.md)). Its state comes within 4–5e-6 of an f64 scan, against
1.5–2.4e-6 for the sequential f32 scan. Inside a real 27B prefill a 1024-row
layer call costs 0.97 ms against 1.58 ms; pp2048 is +5% and a sealed 98K ingest
+3.5%. The sequential state kernel is latency-bound (~13.5 µs per 32-row
chunk for under 1 µs of DPAS work), and that is the next lever
([OPTIMIZATIONS_PLAN.md](../OPTIMIZATIONS_PLAN.md), 4.2).

Cheaper levers on the current kernel:

- the two state passes per token are still separate read-modify-writes; fusing
  them needs the `decay` multiply folded into pass 2, which changes rounding;
- `kGdnCols` (subgroups per work-group) is fixed at 4, copied from llama.cpp's
  `num_warps`; it has not been swept on this hardware;
- `gdn_prep_qk` and `gdn_out_norm` are two extra launches per GDN layer, which
  is ~96 extra launches per decoded token. Decode did not regress (it
  improved), but folding the gates into the prep kernel would cut it further.

**The ranking has completely changed** — re-profile before optimizing
anything here. At the new default, 27B BF16 T=2048 (baseline 1.128 s):

| phase | share |
|---|---:|
| dense MLP | 41.5% |
| cross-card reduction | 30.7% |
| Gated DeltaNet scan | 24.3% |
| GDN projections | 12.8% |

Re-profiled at 964 ms per pp2048 (after the fused SDPA and the GDN gate
hoist), the MLP was 46%, the reduction 32%, the scan 20% and the GDN
projections 16%. Every prefill GEMM already runs at 108–141 TF/s per card
([OPTIMIZATIONS_PLAN.md](../OPTIMIZATIONS_PLAN.md), 6.2). Microbatching has
since hidden most of the reduction (pp2048 965 → 789 ms), which left the
Gated DeltaNet scan as the largest piece that is not a matmul; the chunked
form now runs it (pp2048 787 → 750 ms).

### Cross-card reduction — partly done, the interesting part is open

**Update (2026-12-08): the exchange now overlaps compute.** Two-card chunks
of at least 256 rows run as two row microbatches. Each half's f32 pull runs on
a per-card copy queue while the compute queues run the other half
([docs/gpu.md](gpu.md), "Parallel layout"). In one session, 27B pp2048 went
from 2,122 to 2,595 tok/s and a sealed 188K ingest from 129.6 to 113.3 s.
Past 4K depth an attention layer runs one attention core over both halves,
because a 512-row SDPA launch costs a third more per row than a 1024-row one.
The byte-saving exchanges below are orthogonal: they shrink what is being
hidden. They still run whole chunks. Pairing `scatter` with the split exchange
is the next step if prefill needs more, but first `scatter` owes the stress
run described below.

**Update (2026-12-07).** The deterministic scatter hang is root-caused and
fixed, and both byte-saving exchanges work, but neither is the default yet:

- The trigger was the all-gather: it pulled each card's reduced half straight
  out of the peer's *output* buffer while that card's own gather copy was
  writing the other half of the same buffer, so one allocation was read by one
  card and written by the other at the same time (GuC job timeout, GT reset;
  every 27B pp2048 and 0.8B at `--chunk 5120`). The reduced half now goes to a
  separate send region of `comm_`, and the bf16 exchange gets its own send
  buffer (`comm_tx_`) for the same reason. Both repros pass; scatter stays
  bitwise identical to the full-width exchange.
- `ORACLE_GPU_ALLREDUCE=scatter` (now size-selected: reduce-scatter for
  collectives of at least 1 MiB, the full-width exchange for decode):
  27B pp512/pp2048 1648 -> 1741 / 1984 -> 2137 tok/s (+5.6% / +7.7%). One 27B
  run in this mode still hit a GT reset whose first timed-out job was the
  kernel driver's own (`guc_id=0`, "not started"); not reproduced on 0.8B, so
  it stays opt-in until a 50-iteration stress gate passes. Next lead: copy
  offload disabled (`UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1`), to see whether
  the driver's copy-engine work is what starves.
- `ORACLE_GPU_ALLREDUCE=bf16`: 1817 / 2241 tok/s (+10.3% / +13.0%), but on
  0.8B two cards against the f64 oracle max |d| 0.503 vs 0.343 (mean +3.9%),
  so it is a quality trade, opt-in only.
- `tools/repro_scatter_stall.cpp` no longer stalls at all on the current V2
  adapter; its lazy-flush deadlock was never the engine's trigger.

The history below is kept as found.

The reduce and the round are now one kernel (`Backend::allreduce_round_pair`),
which is bitwise identical to the old two-call form and worth +2.3% on BF16
pp2048. But that saved *device memory* traffic, and the cost is the *link*:
`ORACLE_GPU_PROBE_LOCAL_REDUCE` prices the cross-device legs at 0.268 s of the
0.338 s the reduction takes, so **79% of it is bytes on the wire**.

Two ways to send fewer bytes are implemented and both hang at 27B scale after
validating cleanly on Qwen3.5-0.8B at W=2:

- `ORACLE_GPU_ALLREDUCE=scatter` — reduce-scatter plus a bf16 all-gather, 3n
  bytes per direction instead of 4n, **bitwise identical**;
- `ORACLE_GPU_ALLREDUCE=bf16` — exchange bf16 partials, 2n bytes per
  direction, oracle-equivalent (mean 0.0221 / max 0.2678 vs the default's
  0.0235 / 0.1947, argmax 19/20 either way).

Both spin rather than block, and both perturb the cross-queue exchange that
the default keeps to a single event pair. Find out why that pattern degrades
and roughly 10-20% of prefill is available. A third variant, dropping the staging copy so the kernel reads the peer
partial directly, was the fastest thing measured (0.751 ms against 0.997 for
pull-then-add, and bitwise identical) — **and it is impossible.** It has been
removed rather than left behind a flag, because selecting it can take a GPU
out of the machine.

The root cause is now known and it is not a synchronization bug. One-way peer
reads from a kernel are correct and fast at every size tried, 64 KiB through
512 MiB. But an all-reduce needs BOTH cards reading each other at the same
time, and a standalone reproducer — two barriers, two kernels, no shared
mutable state, nothing left to order — raises `DEVICE_LOST` at **0.16 MiB**.
The bisect that led there is worth keeping: the peer variant completed a 27B
run at `--chunk 128` (many small collectives) and hung at `--chunk 1024` (one
large one), which ruled out queue depth and pointed at transfer size, and from
there at concurrency. It also explains why `irun` gets away with the same
formulation: at `T = 1` its peer-reading kernels are too small and quick to
genuinely overlap.

So the repository's long-standing rule against dereferencing peer pointers is
**correct**, and an earlier commit in this series that retracted it as stale
was wrong — the symptoms that rule recorded describe the one-way case, which
is fine, but the conclusion it drew was right.

That leaves **reduce-scatter**, `ORACLE_GPU_ALLREDUCE=scatter`: bitwise
identical, 3n bytes per direction instead of 4n, half the device-memory
traffic, worth ~25% of a collective that is 30% of prefill. It stalls, and the
investigation got most of the way to why.

First, a methodology warning that cost real time here. The original evidence
that scatter stalls was **contaminated**: leftover benchmark processes from
killed background jobs were still holding the cards, and a second process then
fails at model open with `DEVICE_LOST`, which looks exactly like a hang. The
giveaway was in the log all along -- in the job that "proved" scatter hangs,
the *default* configuration and `skip_reduce` produced no output either. Always
confirm `ps -eo pid,cmd | grep bench.py` is empty before trusting a stall, and
never run a GPU benchmark with `2>/dev/null`.

Re-verified on a clean machine, the stall is real: 27B pp2048 does not finish,
and so does 0.8B once `--chunk 5120` gives it the same `n`. So it tracks
transfer size, not layer count.

`tools/repro_scatter_stall.cpp` reduces it to ~90 lines with no model and no
oneDNN, and the result is sharp: **one iteration deadlocks, eight complete**,
at either size. Later submissions unblock earlier ones, which is the signature
of a lazy command-list flush -- a cross-queue barrier waiting on a peer event
that has not been submitted to the device. Each of these makes the 1-rep case
pass: `SYCL_PI_LEVEL_ZERO_BATCH_SIZE=1`, `SYCL_UR_LEVEL_ZERO_BATCH_SIZE=1`,
`UR_L0_USE_IMMEDIATE_COMMANDLISTS=1`.

**None of them fixes the real model** -- 27B pp2048 with scatter still stalls
under `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` (the default path is unaffected by
that setting: 1901.6 / 18.03 against 1907.4 / 18.4, within noise). So the
engine has at least one further contributor the reproducer does not model. The
prime suspect is that the two queues are *also* wrapped as oneDNN streams via
`dnnl::sycl_interop::make_stream`, and oneDNN submits into them between
collectives; the reproducer has no oneDNN in it. Adding a oneDNN matmul on the
same queues between iterations is the next step, and it is a cheap one.

Separately, the same benchmark exposed an unclaimed win nothing to do with
peers: a **local** elementwise add runs 393.8 GB/s scalar and 827.7 GB/s with
float4. Every elementwise kernel in `sycl_backend.cpp` is a scalar
`parallel_for(range(n))`, so roughly 2x is available across all of them —
`round_to_bf16`, `add_bf16`, `swiglu`, the reduce body, and the rest.

### Decode

The irun gap is closed. Final 27B BF16 decode is **19.20 vs 19.1 tok/s at
512**, **19.17 vs 18.9 at 2K**, and **17.33 vs 15.70 at 64K**. The complete
dense matrix is in [comparison](comparison.md); every tested model/depth now
favors this engine.

The attention win comes from exact Qwen GQA4/GQA6 ESIMD kernels at
`H=256`: every query head in a KV group shares one K/V pass, softmax uses
deterministic tile-local partials, and V uses 16x16 two-dimensional BF16
loads. GQA4 uses 512/1024/2048-key PV chunks as depth grows; GQA6 keeps 1024.
`ORACLE_GPU_NO_QWEN_ESIMD=1` is the fallback control. The direct
`qwen-esimd-test` f64 gate covers GQA4/GQA6 at the 97-key activation
boundary and every production PV template with maximum output error 5.33e-8.
These shapes now run on the fused XMX kernel (docs/gpu.md), which reaches
19.57 / 19.56 / 17.51 tok/s at 512 / 2K / 64K and 16.01 at 188K;
`ORACLE_QWEN_XMX=0` restores the ESIMD kernels.

The remaining shallow win came from matching oneDNN to the projection shape.
At H=4096/5120, Q|gate and MLP gate|up issue as contiguous oneDNN matmuls,
while GDN beta/alpha use two oneDNN calls. H=1024/2048 keep the hand
split-GEMV, which is 1–2% faster there. This raises 9B to 57.84/57.72 tok/s
at 512/2K and 27B to 19.20/19.17.

The base `T == 1` oneDNN route contributed +4.0% on 27B and is now the
default, oracle-refereed, with MTP acceptance unchanged. The final
split-destination routing above supplied the rest of the shallow-depth win.

Both engines were instrumented block by block (a profiler was ported into
irun's `tp_card_worker`; see [comparison](comparison.md)). That profile led to
the split-destination audit above. The historical roofline and fused-QKV
experiments remain useful evidence, but they are no longer an open irun gap.

- ~~fuse `gdn_qkv` + `gdn_z` into one matmul~~ — **done**, and it behaved
  exactly as the benchmark predicted. The two weights are now one
  `[Cl + Vdl, H]` matrix; at `T == 1` they issue as a single GEMV into one
  contiguous destination row, and prefill takes them as two row-offset views
  (at `T > 1` the fused output rows would interleave). GDN projections
  12.01 -> 11.63 ms (78% -> 80.5% of roofline), BF16 decode 18.31 -> 18.42
  tok/s, **+0.6%** end to end. The block moved 3.2% where the isolated
  benchmark said 5% for the qkv+z pair alone — consistent, since that pair is
  73% of the block's bytes and the `out` projection did not change.

  Everything else on this axis has been measured and ruled out. On the real
  decode shapes, cold weights, one card:

  | | ms | % of 594 GB/s roofline |
  |---|---:|---:|
  | oneDNN GEMV in isolation, 48 cold matmuls | 4.414 | 96.0% |
  | two separate matmuls (qkv + z) | 7.161 | 94.7% |
  | **one fused matmul [5120 -> 8192]** | **6.919** | **98.0%** |
  | two separate, other kernels interleaved | 7.540 | 89.9% |
  | **one fused, other kernels interleaved** | **7.143** | **94.9%** |

  So the primitive itself is already at 96-98% and has nothing left in it.
  What costs is (a) splitting one weight stream into two calls, -3.4pp, and
  (b) putting other kernels between matmuls, -5pp. Fusing recovers about 5%
  of this block, worth roughly 0.7-1% end to end.

  Also ruled out by direct measurement, do not re-investigate: the destination
  dtype (`f32` vs `bf16`) makes no difference; `tag::ab` versus explicit
  strides makes no difference; and per-call `dnnl::memory` construction plus
  the `std::map<std::vector<int64_t>>` lookup costs nothing measurable
  (3.70 us/call either way, identical to rebinding a cached memory object with
  `set_data_handle`).

  One caution for anyone re-running these: fill weight buffers with
  incompressible data. A zero-filled 52 MiB matrix measured 1636 GB/s, which
  is 2.75x the card's actual bandwidth -- the memory system compresses it and
  the benchmark then measures compression.

- the `out` projection is unavoidably separated from the other three by the
  scan, so it pays the -5pp interleaving penalty no matter what; the only way
  to avoid that is to overlap it with something, which batch-1 has none of;
- per-launch overhead: the column-parallel scan added two launches per GDN
  layer, roughly 96 more per decoded token. Folding the gates into
  `gdn_prep_qk` would give them back;
- the vocabulary head is not separately priced — there is no `skip_head` probe.

Settled and not worth revisiting: the column-parallel scan wins at decode too
(1.09 ms against irun's 3.96 ms, and their bucket also carries the conv), and
irun's scalar peer read costs it ~0.3% of a decoded token, not the 7% the raw
bandwidth number suggests — at `T = 1` each collective moves only `E` floats.

### Q8 prefill

Q8 pp512/pp2048 (1046/1438 tok/s) is 2.3x llama.cpp's Q8 but still trails our
own BF16 (1562/1880), because the large-T path dequantizes each matrix to BF16
scratch before oneDNN. Profile:

- dequantization traffic;
- repeated dequantization of unchanged matrices across chunks;
- whether a bounded persistent/repacked Q8 oneDNN representation is viable;
- direct int8/XMX with checkpoint per-32 scales without degrading output.

Preserve startup allocation and deterministic reductions. The existing
`ORACLE_Q8_XMX` experiment is intentionally not default: it was no faster on
the tested shape and reduced MTP acceptance.

### MTP regressions

Resolved for 27B BF16 (2026-12-07). Stock MTP paid a whole-backbone T=1
replay for every partially rejected round and verified attention on the
GEMM tier, which also made greedy MTP diverge from plain decoding. Partial
rejection now replays only conv + scan from inputs the verify block captured
(~1.5 ms), verify attention repeats the decode kernel's arithmetic per row
(bitwise T=1), and greedy argmaxes run on the device. Measured with
`tools/spec_exact.sh` (real prompts, 144 tokens, every token identical to
plain greedy):

| 27B, 2 GPU | T=1 | k=2 | k=4 | k=6 | k=8 |
|---|---:|---:|---:|---:|---:|
| BF16 code | 18.8 | 43.8 | 51.1 | 55.5 | 57.3 |
| BF16 reasoning | 18.8 | 41.3 | 51.0 | 55.3 | 53.4 |
| BF16 code edit | 18.7 | 45.5 | 62.3 | 68.1 | 69.4 |
| BF16 prose | 18.9 | 35.7 | 36.5 | 35.2 | 31.8 |
| Q8 code (before the multi-row verify kernel) | 29.8 | 32.7 | 27.5 | 24.3 | |
| Q8 code edit (before) | 29.8 | 36.6 | 36.9 | 33.4 | |
| Q8 prose (before) | 30.1 | 28.3 | 23.3 | 18.3 | |
| **Q8 code (2026-12-08)** | **30.9** | **68.0** | **83.8** | **97.4** | **95.6** |
| **Q8 reasoning** | **30.9** | **62.7** | **75.1** | **79.1** | **76.0** |
| **Q8 code edit** | **30.8** | **69.2** | **94.4** | **100.5** | **99.0** |
| **Q8 prose** | **30.7** | **53.8** | **54.3** | **51.0** | **44.6** |

The default `--draft-k` is now 6 (best mean on that corpus). Q8 MTP used to
help only high-acceptance text, because its small-T verify GEMVs grew with T,
unlike the flat BF16 oneDNN GEMMs. Two fixes landed on 2026-12-08:
- Verify blocks of 2–16 rows now run a weight-stationary MMVQ kernel that is
  bitwise the T=1 kernel per row.
- Every int8 block dot now compiles to the hardware DP4A instruction.

A 5-row verify now costs about one T=1 step on the large projections, and the
bold rows are every one bitwise equal to plain greedy (docs/gpu.md, "Q8_0").
Remaining levers: cheaper per-row verify attention (below), a cheaper draft
head, and an adaptive draft length. 35B-A3B MTP has not been re-measured
(the snapshot on this box is the unsupported `qwen4_moe` architecture).

The table predates the fused prefill attention. With it, the code prompt's
greedy continuation changes at an exact logit tie (generated token 88), and
MTP on the new text runs 45.1 / 45.7 tok/s at k=4/8 (acceptance 0.57 / 0.39);
the other three prompts reproduce their rows within 3%, and every token is
still bitwise equal to plain greedy.

Deep contexts (27B BF16, code prompt, 96 tokens, every token bitwise equal to
plain greedy). The verify-attention paths are the per-row loop
(`ORACLE_GPU_ATTN_ROWS=1`), the batched two-phase ESIMD kernels
(`ORACLE_QWEN_XMX=0`), and the fused XMX kernel, which is the default. At
91.5K the batched-ESIMD and XMX rows are back-to-back runs of one build; the
other rows come from the 7.1 and Phase 5 runs on the same machine.

| context | verify attention | plain T=1 | k=4 | k=6 | k=8 |
|---|---|---:|---:|---:|---:|
| 91,557 tokens (98,304 allocated) | ESIMD, per-row loop | 16.1 | 34.0 | 33.1 | 32.9 |
| | ESIMD, batched | 16.0 | 38.7 | 39.5 | 39.1 |
| | **XMX** | **16.8** | **50.2** | **56.4** | **55.9** |
| 147,360 tokens (155,648, sealed) | ESIMD, per-row loop (Phase 5) | 14.7 | 25.6 | | |
| | ESIMD, batched | 14.7 | 30.8 | 33.5 | 29.1 |
| | **XMX** | **16.1** | **49.4** | **54.0** | **50.8** |

At 91.5K the ESIMD runs accept 0.74 / 0.62 / 0.57 of the drafts at k=4/6/8.
The XMX run's plain greedy continuation differs, because T=1 numerics changed
once, and it accepts 0.78 / 0.67 / 0.57. The equal-acceptance comparison is
k=8: 39.1 → 55.9 tok/s (+43%).

The batched ESIMD kernels read each K/V tile once per block but repeat the
exact per-row instruction stream. The XMX kernel makes extra rows nearly
free: eight rows cost 0.52 ms per layer and card at 91.5K, against 2.73 ms
batched, 3.98 ms in the loop, and a 0.31 ms DRAM floor (docs/gpu.md).

Policy:

- retain 27B BF16 MTP as the throughput default at BF16 quality;
- 27B Q8 + MTP is now the fastest mode (74–82 tok/s on a code prompt at
  k = 3–6, against 31 plain), at Q8 accuracy;
- leave 35B-A3B Q8 plain by default until its MTP is re-measured;
- select MTP based on measured acceptance/cost, not model capability alone.

### Depth-sensitive attention

`tools/longctx.sh --decode-at` measures this now. Decode attention on the
Qwen shapes is the fused XMX kernel (docs/gpu.md). On a sealed 188,416
text-only ingest it decodes at 19.20 / 18.48 / 17.62 / 17.38 / 16.92 /
16.01 tok/s at 8K / 32K / 64K / 98K / 131K / 188K. The two-phase ESIMD
kernels measure 18.77 / 18.07 / 17.37 / 16.30 / 15.62 / 14.43 in the same
session. Retrieval is 4/4 and there is no post-seal allocation.

Prefill attention at depth is the fused SDPA tier (98K ingest 107.7 → 62.5 s).
Two-card chunks then run as microbatches that hide the cross-card exchange,
with one attention core per chunk past 4K depth (188K ingest 129.6 → 113.3 s
in one session).
Verify blocks share the decode kernel and run as extra DPAS rows, so deep
speculative decode no longer pays per-row attention.

The next work is to measure the configurations that reach 262K. Do not weaken
deterministic behavior or allow post-seal growth.

## Priority 1: feature extensions

- GDN-aware prefix reuse: a Gated DeltaNet cache can only roll back to a
  position whose recurrent state was saved, so today a follow-up prompt that
  diverges anywhere inside the cached tokens (a client editing history, a
  template dropping old reasoning) resets and re-prefills the whole context:
  ~137 s at 188K. Snapshotting the conv/recurrent state (73.4 MiB per card on
  27B, one copy per saved position) at each prompt boundary would let such a
  turn roll back to the last boundary it shares and re-prefill only the tail.
  The plain engine no longer allocates the MTP-only snapshot buffers, so this
  needs its own reservation (and planner term).
- Media plus MTP: the current server rejects image/video with speculative
  decoding. Correct support requires draft state to start from the same
  materialized multimodal prefix and preserve its 3-D positions. (MTP engines
  now skip the vision tower entirely; this would need it back.)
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
- `oracle_open` and `oracle_spec_open` gained a trailing `vision` argument
  (2026-12-07; `--no-vision`, and MTP opens without the tower), the same
  rebuild-together rule.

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
5. MTP verification must reproduce plain T=1 decoding row by row (verify
   attention runs the decode kernel per row; GEMMs stay row-invariant -- this
   is bitwise where T=1 projections also run on oneDNN, hidden >= 4096), and
   partial rejection rewinds only the DeltaNet state, replaying conv + scan
   over the committed rows from the verify block's captured inputs. A round
   abandoned before commit is rewound before the cache is reused.
   `tools/spec_exact.sh` gates greedy MTP == plain greedy, bitwise.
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
