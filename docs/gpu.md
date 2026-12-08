# GPU engine

The production engine is a separate implementation from the float64 CPU
oracle. `src/gpu/gpu_model.cpp` owns Qwen orchestration,
`src/gpu/vision_model.cpp` owns the vision tower, and
`src/gpu/sycl_backend.cpp` provides the SYCL/Level-Zero kernels and oneDNN
dispatch. `src/gpu/c_api.cpp` is the stable C ABI used by Python.

## Target

- Intel Arc Pro B70 (`bmg-g31`), one or two devices.
- oneAPI 2026.0, Level-Zero, AOT `spir64_gen`.
- oneDNN enabled by default for prefill-sized BF16 GEMMs, attention, and fast
  speculative verification.
- Batch 1, one in-flight generation per model.

The implementation deliberately supports exactly one or two cards. Extending
it past two would require a different collective topology and a new
determinism audit.

## Parallel layout

Weights and persistent state are allocated once at model construction.

| component | split |
|---|---|
| embedding and LM head | contiguous vocabulary rows |
| full attention | query and KV heads |
| Gated DeltaNet | key/value heads and projection rows |
| dense MLP | gate/up output columns; down input columns |
| MoE experts | contiguous expert ranges |
| shared expert | intermediate dimension |
| full-attention KV | KV heads |
| MTP decoder | same split as a normal text layer |
| vision tower | device 0 |

Each card produces a fixed-order F32 partial for row-parallel outputs. With
two cards, the backend pulls the peer partial through device-to-device copy
into local memory and performs the same local add/round sequence on both
cards. Kernels do not use cross-device atomics or unordered reductions.

Those pulls are about a third of a two-card prefill chunk when the cards
simply wait for them, because PCIe moves a 1024-row f32 partial in about a
millisecond, 128 times per chunk. Prefill chunks of at least 256 rows
therefore run as two row microbatches through every layer: A = the first half
of the rows, rounded up, and B = the rest. Each half's pull goes on a per-card
copy queue (`Backend::allreduce_round_begin`) and transfers while the compute
queues run the other half. `allreduce_round_end` then makes both compute
queues wait for both pulls and applies the whole-chunk exchange's fused add
and bf16 round to that half. Per layer the order is A mixer, B mixer, A MLP,
B MLP, with the residual adds in between. On each card's in-order compute
queue the KV cache, the conv window and the DeltaNet state see A's rows before
B's, as they would in one chunk.

The attention core is the exception. A 512-row SDPA launch costs about a third
more per row than a 1024-row one: 31–34% on the 27B per-card shapes from 16K
to 188K deep, while 1024-row halves of a 2048-row chunk cost the same as the
whole. So from 4,096 tokens of depth (`ORACLE_GPU_MICROBATCH_ATTN_DEPTH`) a
full-attention layer runs its projections per half, then one attention core
over the whole chunk, then the gate and out-projection per half. Below that
depth the split core is about 1% faster, because each half's core hides the
other half's exchange. The SDPA core is row-invariant, so both schedules give
bitwise-identical output.

The microbatched forward runs its GEMMs at half the row count, so it differs
from whole-chunk prefill only by rounding, like any change of chunk size.
Against the f64 oracle (0.8B, two cards, 384 positions) it scores mean |d|
0.02427 / max 0.345 / argmax 378 of 384, against 0.02416 / 0.343 / 379 for
whole chunks. Verify blocks never split, so MTP stays bitwise. On 27B, in one
session, pp2048 goes from 2,122 to 2,595 tok/s and a sealed 188K ingest from
129.6 to 113.3 s. `ORACLE_GPU_MICROBATCH=0` is the A/B control. The opt-in
`scatter`/`bf16` exchanges keep whole chunks.

The two cards share **one** `sycl::context`, with peer access enabled on both
directions *before* the context is created — that order matters, because the
Level-Zero V2 adapter establishes cross-device mappings at context creation and
enabling access afterwards leaves peer reads silently broken. A byte-verified
cross-copy self-check runs at startup.

**One-way** peer reads from a kernel are legal and fast: verified correct from
64 KiB to 512 MiB with no device loss, and bandwidth depends entirely on access
width, not on peer-ness. On a 20 MiB partial with a fused add and bf16 round:

| | time | link rate |
|---|---:|---:|
| scalar peer read, 4 B per work-item | 2.098 ms | 10.0 GB/s |
| **float4 peer read, 16 B per work-item** | **0.751 ms** | **27.9 GB/s** |
| copy-engine pull alone | 0.751 ms | 27.9 GB/s |
| copy-engine pull + scalar local add (shipped) | 0.997 ms | 21.0 GB/s |

**Simultaneous bidirectional peer reads, however, take the device out.** An
all-reduce needs exactly that — each card reading the other's partial at the
same time — and a standalone reproducer of just two barriers and two kernels,
with no shared mutable state, raises `DEVICE_LOST` at **0.16 MiB**. It is not a
missing synchronization; there is nothing left to synchronize. The copy-engine
pull is therefore not a workaround for a stale driver bug, it is the only shape
that works, and the long-standing rule in this repository against dereferencing
peer pointers is correct — the symptoms it recorded (silent zeros around
400 KB, device loss at 256 MB) describe the one-way case, which is actually
fine.

The same measurements expose a separate, unclaimed win with nothing to do with
peers: a local elementwise add runs at 393.8 GB/s scalar against 827.7 GB/s
with float4, so **every scalar `parallel_for` elementwise kernel in this
backend is leaving about 2x on the table** — though elementwise is a small
enough share of the model that this is worth roughly 1% end to end.

## Execution tiers

Decode is dominated by weights and launch latency, so it uses specialized
BF16 GEMV or Q8 MMVQ kernels, fused split projections, fused attention, and
batched expert GEMV. Prefill reuses weights over token tiles and dispatches
eligible work to oneDNN/XMX. MoE prefill groups selected rows by expert;
singleton experts share one batched kernel rather than rereading each expert
matrix separately.

### Prefill attention

Every prefill chunk (`T > 1`) of a full-attention layer runs one fused
oneDNN Graph SDPA partition — oneDNN's `micro_sdpa` flash kernel: QKᵀ, the
causal mask, softmax and PV in one launch, with no score table in memory.
GQA is expressed in five dimensions so the existing buffers map with zero
copies (`[1, kh, G, T, H]` over the `[T, n, H]` queries and output,
`[1, kh, 1, L, H]` over the `[S, kh, H]` cache), and the chunk's causal bound
`row + L − T ≥ col` is built from `GenIndex` ops with `L` and `T` passed as
runtime scalars, so one partition serves a chunk at any depth. Compiled
partitions are cached per shape (an LRU): a new shape compiles in under a
millisecond once its kernel variant exists, and a new variant JITs once per
machine (about 0.3 s; the driver keeps it in its on-disk cache). The
partition allocates no device memory; its allocator hook aborts under seal
mode 2 if a future oneDNN starts to.

On 27B at two cards a 1024-token chunk at depth 97K takes 15.5 ms per layer
instead of 70 ms, and a sealed 98,304-token ingest drops from 107.5 s to
62.9 s. Against an f64 attention reference its output error is equal to or
lower than the GEMM tier's, and it is deterministic run to run.

The previous tier, `gemm_attention` (per-head oneDNN QKᵀ into an f32 score
table, a softmax kernel, bf16 probabilities, PV), remains the fallback and the
A/B control (`ORACLE_GPU_NO_SDPA=1`). Because the fused tier needs no
scratch, prewarm no longer reserves the GEMM tier's score/probability
surfaces (192 MiB per card), and the decode tiers' global score scratch is
sized to `heads × max_seq` rather than the 256-MiB ceiling of the non-flash
prefill path: together 0.40 GiB more free memory per card at 98K. If the
partition cannot be built at prewarm, the backend reserves for the GEMM tier
as before.

Speculative verify blocks and MTP commits do not use this tier: each row is an
ordinary decode query, computed with the `T == 1` decode kernel's exact
arithmetic, which is what keeps greedy MTP bitwise equal to plain decoding.

### Decode attention: fused XMX kernel

Decode attention on the dense Qwen per-card shapes (GQA4 and GQA6, `H=256`,
linear BF16 cache) runs on one fused kernel, `esimd::qwen_xmx_attn`, for
`T == 1` and for verify rows alike. A work-group of eight threads takes one
KV head, one split of keys and up to 32 query rows (the block's rows times
the G query heads of that KV head). For each 128-key tile it:

1. computes Q·Kᵀ on DPAS, loading K with transposed 2-D block loads, which
   already produce the VNNI operand layout;
2. updates a per-row online softmax, with each row owned by one thread and
   reduced in a fixed order;
3. computes P·V on DPAS, with each f32 probability split into three bf16
   terms so the products keep f32 precision.

Splits are 512 keys below 32K, 1024 below 64K and 2048 beyond. The existing
stable-softmax combine merges them.

A verify block's rows are just more rows of the DPAS operand, and no part of
a row's arithmetic depends on the rows beside it. Each row is therefore
bitwise its own `T == 1` result, which is what keeps greedy MTP equal to
plain decoding.
- **Batching.** `attention_rows` launches up to eight rows at once and never
  mixes split sizes in one launch.
- **Rows outside the tier** take the single-row dispatch.
- **Controls.** `ORACLE_GPU_ATTN_ROWS=1` forces the per-row loop.
  `ORACLE_QWEN_XMX=0` restores the previous two-phase ESIMD score/PV kernels,
  including their multi-row forms.

Prewarm reserves only the partials, sized exactly to their bound. Because
the split grows with depth, the bound falls just below a split change rather
than at `max_seq`, where prewarm's own decode runs. Before this, a sealed
plain 9B at `--max-seq 65536` aborted on its first decode near 32K tokens.

Attention kernels on one 27B card (12 query heads, 2 KV heads), measured with
`tools/attn_rows_bench.cpp`:

| keys | rows | ESIMD, per-row loop | ESIMD, batched | XMX |
|---:|---:|---:|---:|---:|
| 91.5K | 1 | 0.498 ms | — | **0.322 ms** |
| 91.5K | 5 | 2.475 ms | 1.788 ms | **0.408 ms** |
| 91.5K | 8 | 3.975 ms | 2.732 ms | **0.520 ms** |
| 147K | 1 | 0.792 ms | — | **0.516 ms** |
| 147K | 5 | 3.978 ms | 2.863 ms | **0.657 ms** |
| 147K | 8 | 6.413 ms | 4.406 ms | **0.852 ms** |

Reading K and V once at 608 GB/s takes 0.308 ms at 91.5K and 0.496 ms at
147K, so `T == 1` runs at 95% of the DRAM floor. The ESIMD kernels repeat
their per-key reductions and probability re-reads for every row; the DPAS
form makes extra rows nearly free.

Against a direct f64 attention, the output error is at most 3.8e-7 (gate
2e-5). That is equal to or below the ESIMD kernels' error on the same inputs.

### Gated DeltaNet scan

Three of every four layers are linear-attention layers, so the recurrent scan
runs three times as often as full attention and was the single largest prefill
cost on this architecture — 81% of 27B BF16 pp2048 before the work below.
There are three tiers, selected by `ORACLE_GPU_GDN_TIER`:

| tier | shape | work-groups on a 27B at W=2 |
|---:|---|---:|
| 0 | device-memory reference, one work-group per value head | 24 |
| 1 | `gdn_scan_slm<LPD>`: head state in SLM, `LPD` lanes per output column | 24 |
| **2** | **`gdn_scan_cols`: one subgroup per state column, state in registers** | **768** |

Tier 2 is the default. Tiers 0 and 1 are capped at one work-group per value
head by the *fused output RMSNorm*, which reduces over all `dv` columns and so
forces every column into the same group. Tier 2 splits that norm into its own
kernel and the cap disappears: a subgroup owns one column, holds it in
`dk/32` registers per lane, reduces with subgroup shuffles instead of SLM
trees, and never moves the state during the token loop. The scan runs as three
kernels — `gdn_prep_qk`, `gdn_scan_cols`, `gdn_out_norm` — in the order the
fused kernel ran the same stages. It stores the state column-major, so a tier
must stay fixed for a model's lifetime. The per-token gates (β and the decay)
depend only on the token and value head, so `gdn_prep_qk` computes them once
per (token, head) instead of in every lane of every column of the scan: same
expressions, bitwise identical output, +6.6% on 27B pp2048.

**Chunked prefill.** Inside tier 2, calls of at least 64 rows
(`ORACLE_GPU_GDN_CHUNK_MIN`) run their whole 32-row chunks in the chunked
(WY / UT-transform) form of the delta rule instead of token by token. Per
value head and chunk, the chunk's tokens become small matrix products for the
DPAS engines: the in-chunk triangular system, the pseudo-values, and the
masked q·k products. Only the chunk-to-chunk state update stays sequential.
There are three kernels: `gdn_chunk_prep` (parallel over head × chunk),
`gdn_chunk_state` (sequential over chunks, parallel over head × 32 state
columns) and `gdn_chunk_out` (parallel). q, k and v enter the products as
their exact bf16 values. Every derived operand travels as a bf16 hi + lo pair
through three DPAS passes, which keeps the arithmetic at f32 class:

| | state vs f64 (rel. RMS) | bf16 output vs f64 |
|---|---:|---:|
| sequential (f32) | 1.5–2.4e-6 | 2.86e-3 |
| chunked | 4.1–4.9e-6 | 2.86e-3 |

These come from `qwen-gdn-test` on 27B, 9B and 0.8B head shapes. The output
error is the bf16 rounding in both cases. A single bf16 pass would drift the
state by about 3e-3, and decode would inherit that.

The state stays in tier 2's column-major layout. The `T mod 32` tail rows,
decode and verify blocks continue from it on the sequential scan, so MTP
verify rows stay bitwise equal to `T = 1` decode. Inside a real 27B prefill, a
1024-row layer call costs 0.97 ms chunked against 1.58 ms sequential:

| model | pp2048 change |
|---|---:|
| 27B, two cards | +5% (2,603 → 2,732 tok/s) |
| 9B, one card | +5.7% |
| 0.8B, one card | +8% |
| 9B, two cards | neutral (−0.4%) |

The scratch is about 54 MiB per card on 27B (pieces of at most 512 rows).
The planner counts it without moving any plan. `ORACLE_GPU_GDN_CHUNK=0` is
the control.

Every reduction order in every tier is fixed by the head geometry and the tier
parameters, never by the token count, so **each sequential scan kernel is
chunk-invariant**: `T` tokens in one call equals one token `T` times, bitwise.
The chunked path keeps that only for splits at multiples of 32 rows (a split
changes where the f32 state is parked between chunks, not how a chunk is
computed); `ORACLE_GPU_GDN_CHUNK=0` restores full invariance. It is a
per-kernel property, not a whole-model one — the matmul tiers *do*
dispatch on `T`, which is why the engine routes a prompt's final token through
the `T == 1` decode kernel. Running with `--no-flash-prefill` and
`ORACLE_GPU_GDN_CHUNK=0` removes that dispatch and makes the whole forward
chunk-invariant, which is how the scan's own invariance is checked.

Tiers 1 (at `LPD > 1`) and 2 sum each `j` range as interleaved partials joined
by a fixed tree, so they are deterministic but not bit-identical to tier 0;
they are refereed against the float64 oracle instead
(`py/diff_gpu_oracle.py`). See [the cross-implementation
comparison](comparison.md) for the sweep and the gates.

The hybrid stack stores K/V only for every fourth full-attention layer.
Gated DeltaNet layers retain convolution history and recurrent matrix state,
whose size does not grow with context. MTP adds one full-attention draft
cache. `serve.chatlib.kv_bytes_per_token` derives the exact cache slope from
the checkpoint:

```text
full_layers × local_kv_heads × head_dim × (K+V) × sizeof(bf16)
```

The auto planner then plans each card separately. For BF16 it reads the
checkpoint's own tensor groups from the safetensors headers -- text weights
split across the cards, the vision tower plus its 4096-patch scratch on device
0 (only when vision is loaded), the MTP layer (only with MTP) -- adds chunk
scratch and fixed overheads calibrated on 27B, keeps a 0.5 GiB reserve on the
tightest card, and rounds down to 8K. On 27B BF16 at two cards that is
147,456 tokens with vision, 188,416 text-only (`--no-vision`), and 155,648
with MTP, which never loads the vision tower because media is not served with
speculative decoding. Q8 keeps its earlier, more conservative calibration. The
result is a startup allocation target; the server also prints actual free
VRAM.

## Static allocation

`Engine` and `SpecEngine` use this startup sequence by default:

1. reserves backend Q8 activation scratch from model dimensions, including
   the worst prompt-dependent set of local singleton MoE experts;
2. executes a maximum-width chunk at maximum cache depth to materialize
   oneDNN, attention, dequantization, and prefill workspaces;
3. executes a one-token decode at maximum depth;
4. resets text, recurrent, and MTP state;
5. arm allocation seal mode 2 after prewarm returns.

Any later call to the engine's device allocator aborts and prints a
backtrace. This is intentionally strict: a model/context either fits during
startup or does not fail halfway through an agent turn. The server's
`--lazy-allocations` escape hatch is for diagnosis and unusually tight
experiments.

Host Python objects, tokenizer work, decoded media, and request bookkeeping
are not GPU allocations and are outside this seal.

## Q8_0

Q8 mode quantizes each BF16 checkpoint matrix at load, row-wise in 32-element
blocks, retaining signed int8 values and FP16 scales. It is a separate
accuracy tier from BF16. Decode quantizes the activation once per 32-element
block and uses int8 dot products (MMVQ); prefill normally dequantizes a
weight matrix to a reusable BF16 scratch surface and runs the XMX path.

Speculative verify blocks and MTP commits (2–16 rows) run
`q8_gemv_rows`, a weight-stationary MMVQ kernel. One subgroup per output
streams the weight row once and applies each 32-block to every row's
quantized activations. Per row, the lane's block order, the exact integer
block dot, the f32 FMA chain and the subgroup sum are the T = 1 kernel's, so
every verify row is bitwise the T = 1 result and greedy Q8 MTP equals plain
Q8 greedy. Before this, small batches took the per-(row, output) GEMV, which
reads the weights once per row, and 8 or more rows took the whole-weight
dequant. Q8 MTP then barely beat plain decode; on a code prompt it now runs
74–82 tok/s at k = 3–6, against 31 tok/s plain.

Every int8 block dot is spelled as a reinterpret of the packed word as four
`int8` lanes, widened and multiply-added (`dot4_i8`). That is the form IGC
lowers to the hardware DP4A instruction. The shift-and-mask and
`sycl::ext::oneapi::dot_acc` spellings compile to emulated byte arithmetic,
4.5× slower on B70. Integer sums are exact, so the change of spelling changed
no result. With it, a 5-row verify on the 27B MLP projections costs 0.97–1.15×
a T = 1 step, where the emulated dots cost 1.48–1.85×.

The engine does not accept a GGUF file. Quantization is deterministic and
happens while loading the original safetensors, so model metadata, vision,
and MTP remain in one checkpoint.

## Vision and video

The vision path implements the checkpoint tower directly:

- spatial/temporal patch projection;
- learned positional interpolation;
- 2-D rotary positions;
- block-local causal structure for video frames;
- transformer blocks and spatial merger;
- replacement of image/video placeholder rows in text embeddings;
- 3-D text M-RoPE positions.

Video frames are represented as separate vision grids with timestamp text
between frames, matching the checkpoint processor. Image and video blocks
may be interleaved in one prompt. The default upfront capacity is 4096 raw
vision patches and can be changed with `ORACLE_MAX_VISION_PATCHES`.

## Useful controls

| control | purpose |
|---|---|
| `--gpus 1|2` | tensor-parallel width |
| `--pin-gpu IDX[,IDX]` | Level-Zero device selection |
| `--q8` | Q8_0 weight tier |
| `--max-seq N` | allocated context |
| `--chunk N` | maximum prefill chunk |
| `--no-flash-prefill` | disable oneDNN/flash prefill tier |
| `--no-vision` | text-only: skip the vision tower (~1.2 GiB more context on device 0; media is refused) |
| `--lazy-allocations` | skip serving prewarm |
| `--seal-allocs 0|1|2` | off, log, or abort on later GPU allocation |
| `ORACLE_MAX_VISION_PATCHES=N` | upfront vision capacity |
| `ORACLE_GPU_NO_DNNL=1` | diagnostic oneDNN A/B |
| `ORACLE_GPU_NO_SDPA=1` | diagnostic: prefill attention on the GEMM tier instead of fused SDPA |
| `ORACLE_GPU_ATTN_ROWS=1..8` | rows per batched verify-attention launch (default 8); `1` is the per-row A/B control |
| `ORACLE_QWEN_XMX=0` | diagnostic: Qwen decode attention on the previous two-phase ESIMD kernels instead of the fused XMX kernel |
| `ORACLE_GPU_ALLREDUCE=scatter\|bf16` | experimental cross-card exchanges (see docs/remaining-work.md); default `full` |
| `ORACLE_GPU_MICROBATCH=0` | diagnostic: two-card prefill chunks run whole instead of as two overlapped row microbatches |
| `ORACLE_GPU_MICROBATCH_MIN=N` | smallest two-card prefill chunk, in rows, that is split into microbatches (default 256) |
| `ORACLE_GPU_MICROBATCH_ATTN_DEPTH=N` | cache depth from which a microbatched chunk runs one attention core over both halves (default 4096) |
| `ORACLE_GPU_GDN_CHUNK=0` | diagnostic: Gated DeltaNet prefill on the sequential column scan instead of the chunked (WY) path |
| `ORACLE_GPU_GDN_CHUNK_MIN=N` | smallest Gated DeltaNet call, in rows, that runs chunked (default 64) |
| `ORACLE_GPU_MMVQ=0|1` | diagnostic Q8 decode variant pin |

The additional `ORACLE_GPU_*` variables in the backend are forensic tuning
switches. They are not stable serving API and should stay unset in production.

## Benchmarking

Use `tools/bench.sh`; it loads through the shared library and measures the
same prefix handling, final-token decode kernel, logits transfer, and host
sampling used by the server. Median per-case timing, acceptance, and
post-prewarm VRAM are emitted. Example:

```bash
./tools/bench.sh \
  --model Qwen/Qwen3.6-35B-A3B --gpus 2 --q8 \
  --prompt-tokens 16,128,1024 --decode 64 --repeats 3
```

For comparisons, pass independently collected numbers through
`--llama-pp`/`--llama-tg`. The harness never searches another installation.
