# Verification

## Production GPU and serving gates

The sections below preserve the original float64-oracle verification record.
The production SYCL path adds a second set of gates against that oracle,
the deterministic low-precision twin, and stock Hugging Face processing:

- dense and MoE tiny checkpoints exercise BF16/Q8, one/two-card reductions,
  full attention, Gated DeltaNet, expert selection/combine, and MTP;
- Qwen3.5-0.8B exercises real-checkpoint target and draft logits;
- Qwen3.6-27B exercises two-card BF16 text, fast/exact target verification,
  rollback/replay, and plain-vs-MTP greedy parity;
- Qwen3.6-35B-A3B exercises two-card Q8 packed experts, grouped prefill,
  singleton fusion, shared expert, MTP, and strict post-prewarm allocation
  sealing;
- the host suite exercises sampling, stop boundaries, Qwen tool XML,
  tool-schema normalization/name forcing, thinking separation, context
  slopes, image/video decoding, Responses video translation, the real Qwen
  tokenizer/template, and the C++ JSON/JSON-Schema grammars.

A live sealed-server smoke test on Qwen3.5-0.8B covers the HTTP boundary:
`/health` succeeds; an ordinary Chat Completions request returns `OK` and
stops on `<|im_end|>` without leaking special tokens; a strict schema request
returns `{"ok": true}`; and `tool_choice:"required"` emits an OpenAI
`tool_calls` item for the sole declared `echo` function with
`{"text":"hello"}` and `finish_reason:"tool_calls"`. The small checkpoints'
missing `generation_config.json` exposed an EOS-metadata gap during this
test; stop IDs now also derive from Qwen's tokenizer configuration and are
regression-tested alongside the list-valued 27B metadata.

`tests/live_api_tests.py` extends that boundary to the Responses and
Anthropic adapters over real HTTP/SSE and passes 65/65 on Qwen3.5-0.8B:
streaming and non-streaming framing on both, event ordering and gap-free
sequence numbering, deltas that reassemble to the terminal envelope's text,
forced tool call plus tool-result replay and a second assistant turn,
`previous_response_id` chaining and its 404, Anthropic `tool_use`/
`tool_result`, `count_tokens` monotonicity, reasoning separation with no raw
`<think>` leakage, guided JSON Schema, and a client disconnect mid-stream
followed by a clean next request and a healthy server. It records the frames
to `tests/fixtures/live`. The same 65 checks pass again with `--mtp`, so the
guided-JSON and tool paths are gated under speculative decoding as well.
`tests/serve_tests.py` (28 → 46 checks) drives both SSE framers over a canned
delta sequence with no GPU, pinning the event grammar of each adapter.

Multimodal comparisons use the checkpoint's Hugging Face processor as the
input contract. On a synthetic video, the materialized prompt and grid
expansion were exact; both paths selected token 760 (`The`), top-10 overlap
was 9/10, and final-logit mean/max absolute error was 0.08178/0.53125. On an
interleaved video+image prompt (44 text, 64 image, 12 video rows), top-1 again
matched at 760, top-10 overlap was 10/10, and mean/max error was
0.11438/0.60156. Those values are in the expected BF16 cross-implementation
band.

The allocation seal is part of the production gate, not merely a debugging
switch. The 35B-A3B Q8 real-chat benchmark completes in both plain and MTP
mode with seal mode 2 armed. A discovered 128-KiB prompt-dependent MMVQ
singleton-expert growth was fixed by dimensioning the shared activation
quantization workspace from the maximum local expert fan-out before the
seal. Deepest-position sealed prewarms pass at 98,304 tokens for 27B BF16,
81,920 with its MTP cache, 16,384 for one-card 27B Q8, and 262,144 for
35B-A3B Q8 with and without MTP. Current measured serving results are
maintained in the top-level [README](README.md).

The seal earned its keep a second time. Deepest-position prewarm is not the
worst case for the attention tiers: they size their score/probability
surfaces from the query block times the context length and fit them exactly,
so an *intermediate* depth still reallocates. A real chunked ingest — which
`tools/longctx.sh` now performs — aborted a sealed run partway through, on the
short-prefill-against-a-deep-cache shape that prefix reuse produces on every
follow-up turn of a long conversation. `Backend::reserve_attn_scratch` now
takes those surfaces to their bounded ceilings before sealing. With that in
place, the final-policy 27B BF16 run on two cards ingests 98,304 real tokens
in 107.2 s (916.7 tok/s average) with the seal armed and recovers 4/4 planted
needles from ~19K, ~39K, ~59K and ~79K. The first/second-half chunk rates are
1376.3 / 735.5 tok/s; decode is 18.74/18.22/17.36 tok/s at
8K/32K/64K and 16.43 tok/s at final depth 98,368. It leaves
1.60 / 2.83 GiB free. This run qualifies the final exact-GQA6 ESIMD and
oneDNN projection policy together.

Prefill attention then moved to one fused oneDNN Graph SDPA partition per
chunk ([docs/gpu.md](docs/gpu.md), "Prefill attention"), gated at three
levels against the GEMM tier it replaces (`ORACLE_GPU_NO_SDPA=1`):

| gate | fused SDPA | GEMM tier |
|---|---:|---:|
| component, f64 attention reference, 27B per-card geometry (12 Q / 2 KV heads, H=256), flat/peaky/spiky scores, depth 0–16K: max abs error over 7 cases | 7.9e-3 | 1.4e-2 |
| same: lower mean / lower max error, of 7 cases | 7 / 6 | 0 / 1 |
| 0.8B all-position logits vs the f64 oracle, 384 real tokens, chunk 64 / 1024: mean abs | 0.02395 / 0.02382 | 0.02379 / 0.02375 |
| same: argmax agreement, chunk 64 / 1024 | 377 / 377 of 384 | 377 / 378 of 384 |
| rerun vs rerun (component and 0.8B) | bitwise identical | bitwise identical |
| 27B two cards, sealed 98,307-token ingest | **62.5 s (1573.2 tok/s)** | 107.7 s (912.6 tok/s) |
| same: per-chunk rate, first half → second half | 1814.9 → 1496.5 tok/s | 1371.6 → 729.1 tok/s |
| same: needles recovered | 4/4 | 4/4 |
| same: decode at 32K / 64K / 98K | 18.24 / 17.39 / 16.43 tok/s | 18.09 / 17.23 / 16.30 tok/s |
| same: free VRAM after prewarm | 2.00 / 3.23 GiB | 1.84 / 3.07 GiB |

The 7.9e-3 maximum is half a bf16 ulp at the outputs' 2–4 magnitude, i.e.
output rounding; the component GEMM-tier column replays that tier's
quantization points (f32 scores, bf16 probabilities, one bf16 output round)
on the host. The 98K rows ran back to back in one session. Retrieval is
now asked inside a non-thinking chat turn (`tools/longctx.py`; `--raw-prompt`
keeps the old completion): Qwen3.8 asked as a raw completion often opens a
think block before answering, which made the old 48-token probe a near-tie on
its first token -- the same GEMM-tier build scored 1/4 that way while the
fused tier scored 4/4, and both score 4/4 in the chat frame.

The Gated DeltaNet gates (β and the decay) moved from every lane of the
column-parallel scan into the prep kernel, once per (token, value head). Same
expressions, so the gate is bitwise identity against a baseline worktree
build: 9B all-position logits at one and two cards (two value heads per key
head) and 27B final logits after a 2048-token prefill (three per key head) are
byte-identical. Same-session 27B: pp512 1661.4 -> 1781.1, pp2048 1991.4 ->
2123.2 tok/s, decode unchanged.

Two-card prefill then overlapped the cross-card exchange with compute by
running each chunk of at least 256 rows as two row microbatches
([docs/gpu.md](docs/gpu.md), "Parallel layout"). Half-height GEMMs round
differently, so the gate is the f64 oracle plus bitwise checks of everything
that must not move:

| gate | result |
|---|---|
| 0.8B all-position logits vs the f64 oracle, two cards, 384 real tokens: mean / max abs, argmax | microbatched 0.02427 / 0.345, 378 of 384; whole chunks 0.02416 / 0.343, 379 of 384 |
| 27B final logits after a 2048-token prefill, microbatched vs whole | max abs 0.30, same argmax |
| whole attention core (from 4K depth) vs per-half cores | bitwise identical (the SDPA core is row-invariant) |
| reruns; `ORACLE_GPU_ALLREDUCE=scatter` and `=bf16` (which keep whole chunks) | bitwise identical to before |
| one-row halves (`ORACLE_GPU_MICROBATCH_MIN=2`, 9B, 2- and 3-token prompts) | max abs 0.094 / 0.125 vs whole, same argmax |
| 27B pp2048 × 50 | 2,608.6 tok/s, no hang, no xe/GuC reset in the kernel log |
| `tools/spec_exact.sh` 27B, 4 prompts × k = 4, 8 | 144/144 bitwise, rows / rollback / abandon ok |
| same on a 91,557-token prompt, k = 4 / 6 / 8 | 96/96 bitwise, 47.98 / 55.60 / 56.10 tok/s |
| same on a 147,360-token prompt at the sealed 155,648 MTP plan | 96/96 bitwise, 49.38 / 53.90 / 50.72 tok/s (plain 16.08), 0.66 GiB free after prewarm |
| live API, 0.8B on two cards, plain and `--mtp`; `tests/serve_tests.py` | 65/65 and 65/65; 141/141 |
| sealed 188,416 text-only, 187,803-token ingest, same session, microbatching off → on | 129.6 → 113.3 s; per-chunk 1,720 → 2,059 (first half), 1,258 → 1,387 tok/s (second half) |
| sealed 98,304, 98,003-token ingest + 4 needles, same session, off → on | 58.1 → 49.6 s (1,686 → 1,975 tok/s), 4/4 both; decode at 98K 16.95 / 17.35 tok/s |
| 27B pp512 / pp1024 / pp2048, same session, off → on | 1,786 / 2,017 / 2,122 → 1,860 / 2,449 / 2,595 tok/s |

A first version also split the attention core and was 1.6–3.6% slower per
chunk past ~120K. A probe of the SDPA partition on the 27B per-card shapes
explained it: a 512-row launch costs 31–34% more per row than a 1024-row
launch at every depth from 16K to 188K, while 1024-row halves of a 2048-row
chunk cost the same as one launch. From 4,096 tokens of depth the attention
layer therefore runs one core over both halves.

Gated DeltaNet prefill then moved to the chunked (WY) form of the delta rule
for calls of at least 64 rows ([docs/gpu.md](docs/gpu.md), "Gated DeltaNet
scan"). It changes arithmetic, so its gates are an f64 reference at the kernel
and at the logits, plus bitwise checks of what must not move.
`qwen-gdn-test` drives the engine's `gdn_recurrent` against an f64 host scan.
The host repeats the engine's bf16 q/k normalization bit for bit, and the
gates are exact f64 math. It also checks reruns, and one call against the same
rows in two calls:

| gate | sequential scan (`ORACLE_GPU_GDN_CHUNK=0`) | chunked |
|---|---:|---:|
| state vs f64, rel. RMS: 27B/card T=1024 / T=300 (tail) / 9B T=512 | 1.49e-6 / 1.96e-6 / 2.44e-6 | 4.53e-6 / 4.12e-6 / 4.92e-6 |
| bf16 output vs f64, rel. RMS (rounding) | 2.86e-3 | 2.86e-3 |
| rerun; same rows as 512 + 512, 128 + 172, 256 + 256 calls | bitwise | bitwise |
| 0.8B all-position logits vs the f64 oracle, two cards, 384 tokens: mean abs, argmax | 0.024267, 378/384 | 0.024258, 378/384 |
| same, one card | 0.023821, 377/384 | 0.024276, 377/384 |
| same, two cards, 300 tokens (tail rows) | 0.024074, 294/300 | 0.023962, 297/300 |

The chunked max |d| on 0.8B is 0.457 against 0.345. The worst positions are
the same handful of sensitive ones in every variant, and per position the
chunked path is worse by > 0.05 at 17 positions and better at 15, with no
pattern by offset within a chunk: rounding noise, not drift.

End to end on 27B (two cards):

| gate | result |
|---|---|
| `tools/spec_exact.sh`, 4 prompts × k = 4, 8 | 144/144 bitwise |
| pp2048 × 50 | 2,739 tok/s, no hang, no xe/GuC reset |
| sealed 98,304, 98,003-token ingest + 4 needles, same session, sequential → chunked | 49.2 → 47.5 s, 4/4 both |
| pp512 / pp1024 / pp2048, same session, sequential → chunked | 1,853 / 2,450 / 2,603 → 1,905 / 2,558 / 2,732 tok/s |
| prep race fix (work-group barrier) | bitwise identical: 27B logits after 2,050 tokens, 0.8B all positions |
| sealed 188,416 text-only, 187,803-token ingest + 4 needles | 112.2 s, 4/4, decode 16.05 tok/s at 188K, 0.54 GiB free after prewarm |
| `tools/spec_exact.sh` on a 91,557-token prompt, k = 4 / 6 / 8 | 96/96 bitwise, 47.89 / 56.47 / 56.05 tok/s |
| same on a 147,360-token prompt at the sealed 155,648 MTP plan | 96/96 bitwise, 51.33 / 56.59 / 47.90 tok/s (plain 16.01), 0.61 GiB free after prewarm |
| live API, 0.8B on two cards, plain and `--mtp`; `tests/serve_tests.py` | 65/65 and 65/65; 141/141 |

Q8 speculative verify then moved to a weight-stationary MMVQ kernel whose
int8 dots compile to hardware DP4A ([docs/gpu.md](docs/gpu.md), "Q8_0"). Each
verify row repeats the T = 1 MMVQ kernel's arithmetic, so the gate is bitwise
identity with plain decoding:

| gate | result |
|---|---|
| `tools/spec_exact.sh --q8`, 27B, 4 prompts × k = 2 / 4 / 6 / 8 | 144/144 bitwise on every path; rows / rollback / abandon ok. At k = 8 the block is 9 rows, which used to take the non-bitwise whole-weight dequant |
| same on 9B and on 0.8B (hidden 1024), k = 2 / 4 / 8 | PASS |
| DP4A spelling (`dot4_i8`) vs the previous shift-and-mask T = 1 kernel | all 48 (prompt, k, path) acceptance rates and exact counts identical across the two builds |
| live API, 0.8B Q8 on two cards, plain and `--mtp` | 65/65 and 65/65 |
| `tools/compare4.py ours --q8` (code prompt, 192 tokens), before → after, k = 2 / 3 / 4 / 6 | 36.1 / 34.4 / 33.6 / 29.1 → 65.6 / 74.1 / 81.5 / 82.3 tok/s; acceptance identical; plain pp and decode unchanged |
| 9B Q8, two cards, code / code edit, k = 4 | 187 / 211 tok/s against 87 plain |

The BF16 context plans are validated at the planned sizes, sealed, on
Qwen3.8-27B at two cards:

| plan | gate | free after prewarm | result |
|---|---|---:|---|
| 188,416 text-only (`--no-vision`) | real 187,803-token ingest + 4 needles | 0.57 / 0.57 GiB | 137.3 s ingest, 4/4, decode 14.40 tok/s at 188K |
| 188,416 text-only, microbatched prefill + XMX decode | same | 0.59 / 0.59 GiB | 116.8 s ingest, 4/4, decode 15.96 tok/s at 188K |
| 188,416 text-only, + chunked Gated DeltaNet prefill | same | 0.54 / 0.54 GiB | 112.2 s ingest, 4/4, decode 16.05 tok/s at 188K |
| 147,456 with vision | real 146,853-token ingest + 4 needles | 0.60 / 1.83 GiB | 99.8 s ingest, 4/4, decode 15.03 tok/s at 147K |
| 155,648 MTP (no vision tower) | `tools/spec_exact.sh` on a 147,360-token prompt | 0.68 / 0.68 GiB | rows / rollback / abandon ok, 96/96 bitwise, 25.64 vs 14.65 tok/s |
| 155,648 MTP, batched verify attention | same, k = 4 / 6 / 8 | 0.62 / 0.62 GiB | rows / rollback / abandon ok, 96/96 bitwise at each k, 30.79 / 33.54 / 29.12 vs 14.66 tok/s |
| 155,648 MTP, fused XMX decode attention | same, k = 4 / 6 / 8 | 0.67 / 0.67 GiB | rows / rollback / abandon ok, 96/96 bitwise at each k, 49.40 / 53.95 / 50.76 vs 16.06 tok/s |

Batched verify attention (`attention_rows`) gives every verify or MTP-commit
row the single-row decode kernels' arithmetic and changes only which rows
share a launch, so its gate is bitwise identity, not a tolerance:

- `qwen-esimd-test`: the multi-row scores, PV and combine phases against the
  single-row kernels at `M = M0 + r` -- GQA4 and GQA6, 1 to 9 rows, PV chunks
  512/1024/2048, 2 and 4 lanes, depths up to 33,000 -- 0 differing floats in
  8/8 cases; the f64 component oracle cases still pass.
- `tools/spec_exact.sh`: 27B (GQA6) 4 prompts × k = 4, 8 × stream / round /
  host, 144/144 each; 9B (GQA4) the same; 9B on a 32,742-token prompt so every
  stream crosses the 32,768-key PV chunk change (k = 4, 6, 8, 96/96); 27B at
  91,557 and 147,360 tokens (k = 4, 6, 8). Verify rows, rollback and
  abandoned rounds are bitwise equal to T = 1 throughout, allocation seal mode
  2 armed.
- Live API suite with `--mtp` (0.8B): 65/65.

The same reservation fixed a sealed-decode abort on plain GQA4 engines
(0.8B/2B/9B): their PV chunk grows with depth, so the most partials are needed
just below 32K and 64K keys, while prewarm sized them from its one decode at
`max_seq`. A plain sealed 9B at `--max-seq 65536` aborted at its first decode
after a 32,000-token prompt (on the GEMM prefill tier too, so not an SDPA
regression). Prewarm now reserves the tier's bound, and that run decodes at
54.5 tok/s; a 65,000-token prompt at `--max-seq 98304` decodes at 51.2 tok/s.
Plain 27B (GQA6, constant chunk) at the 188,416 text-only plan: pp512 / pp2048
1776 / 2110 tok/s, decode 19.0 / 19.2 tok/s, 0.57 / 0.57 GiB free, unchanged.

### Fused XMX decode attention

The fused XMX kernel replaces the two-phase ESIMD kernels for Qwen decode
attention, at `T == 1` and for verify rows. Plain decoding's numerics change
once. The kernel is qualified the way the ESIMD tier was, against a direct
f64 attention, and MTP keeps its bitwise gate.

- **f64 component oracle** (`qwen-esimd-test`): BF16 Q/K/V for GQA4 and GQA6
  at every split size (512/1024/2048), with near-uniform and peaked attention
  and partial last tiles. Maximum output error is 1.0e-8 to 3.8e-7 against a
  2e-5 gate. On identical inputs the ESIMD kernels measure 1.1e-8 to 7.7e-7.
  The f32 probabilities enter P·V as three bf16 terms; with two terms the
  error was 4–10× the ESIMD tier's on near-uniform attention.
- **Rows vs `T == 1`** (`qwen-esimd-test`): blocks of 2 to 8 rows, with one
  and two row groups and ragged split edges. Every row's partials are
  bitwise equal to its own `T == 1` launch (0 differing partials, 6/6).
- **`tools/spec_exact.sh`**, all bitwise:
  - 27B and 9B shallow: 4 prompts × k = 4, 8 × stream / round / host,
    144/144 each.
  - 9B across the 32,768-key split change: k = 4, 6, 8.
  - 27B at 91,557 and 147,360 tokens.
- **Real 187,803-token ingest** at the sealed 188,416 text-only plan: 4/4
  needles, seal held, 0.57 / 0.57 GiB free after prewarm (unchanged).
- **Live API suite** (0.8B), plain and with `--mtp`: 65/65 each.

Plain decode at depth on that run, against `ORACLE_QWEN_XMX=0` in the same
session:

| depth | 8K | 32K | 64K | 98K | 131K | 188K |
|---|---:|---:|---:|---:|---:|---:|
| ESIMD | 18.77 | 18.07 | 17.37 | 16.30 | 15.62 | 14.43 |
| XMX | **19.20** | **18.48** | **17.62** | **17.38** | **16.92** | **16.01** |

Free memory fell ~60 MiB over each long run with the seal held (driver-side,
most likely compiled attention partitions); the 0.5 GiB planning reserve
covers it. `--no-vision` leaves text logits bitwise unchanged, refuses media
with HTTP 400 before a stream starts, and passes the live API suite; so does
MTP without the tower (65/65 each on 0.8B).

At depth 2048, the new path and the previous production decode path select
the same token; mean/p99/max absolute logit differences are
0.0109/0.0391/0.125. Two independent runs of the new path are bitwise
identical. Allocation seal mode 2 held throughout both the 64K performance
run and the 98K real-ingest/retrieval gate.

The dense decode port adds a direct component oracle rather than treating the
previous production kernel as truth. `qwen-esimd-test` feeds BF16 Q/K/V into
the production score and PV kernels, combines their stable-softmax partials,
and compares with an f64 attention implementation:

| geometry | depths | maximum output error |
|---|---|---:|
| GQA4, H=256 | 97, 512, 2,048, 2,113, 4,097 | 4.34e-8 |
| GQA6, H=256 | 97, 512, 2,048 | 5.33e-8 |

The model-level gates use the serving-final-token decode path with prewarm and
allocation seal mode 2. For 0.8B, old-vs-new GQA4 logits keep the same argmax
and top-20 set (mean/p99/max absolute difference
0.03395/0.10156/0.1875). For 9B, the complete legacy-to-final change also
keeps the same argmax and top-20 set (0.01686/0.0625/0.09375). Independent
optimized 9B and 27B runs are bitwise repeatable, and the final no-environment
defaults match those repeated outputs byte-for-byte. The oneDNN projection
policy is width-gated: H=4096/5120 use it; H=1024/2048 retain the faster hand
split-GEMV.

### Gated DeltaNet scan tiers

The recurrent scan has three tiers (`ORACLE_GPU_GDN_TIER`): 0 the
device-memory reference, 1 the SLM-resident scan with `LPD` cooperating lanes
per output column, 2 (default) the column-parallel scan — one subgroup per
state column, state in registers, output norm split into its own kernel.

Every reduction order in every tier is fixed by the head geometry and the tier
parameters, never by the token count, so **each scan kernel is
chunk-invariant**: `T` tokens in one call equals one token `T` times, bitwise.
This is a per-kernel property. The *model* is not chunk-invariant and never
was — the matmul tiers dispatch on `T`, which is precisely why the engine
routes a prompt's final token through the `T == 1` decode kernel. Measured
directly: with `flash_prefill=False`, which removes that dispatch, a 25-token
prompt fed as one call, as 25 single-token calls, and as ragged 3/4/1/5/rest
chunks produced **bitwise identical** final logits on all three tiers; with the
DPAS tier armed all three differ by the same ~0.13 max, tier 0 included.

Gates, on Qwen3.5-0.8B unless noted:

| gate | result |
|---|---|
| tier 1 `LPD=1` vs the tier-0 reference, all-positions logits | **bitwise identical** |
| every tier, chunk-invariance with the DPAS matmul tier off | **bitwise identical** (1 call vs 25 calls vs ragged) |
| tier 2 (default) rerun vs rerun | **bitwise identical** |
| tier 1 `LPD=4` rerun vs rerun | **bitwise identical** |
| tier 2 one card vs two cards, 64 greedy tokens | 63/64 |
| tier 1 `LPD=4` one card vs two cards, 64 greedy tokens | 64/64 |
| tier 2 vs reference, 64 greedy tokens | 63/64 (one near-tie flips) |
| tier 1 `LPD=4` vs reference, 64 greedy tokens | 63/64 (same near-tie) |
| every tier vs the f64 oracle | mean abs 0.021–0.022, argmax 19/20 for all; max abs *falls* from 0.318 (reference) to 0.206 (tier 1 LPD=4) and 0.205 (tier 2) |
| 27B BF16 two-card pp2048 | 450 (tier 0) → 1049 (tier 1) → **1818** (tier 2) tok/s |

The greedy differences are all the same near-tie at ~0.1 logit margin, which
the reordered summations resolve differently. They are not a quality
regression: against the f64 oracle the reordered tiers are at least as close
to the truth as the reference, and argmax agreement with it is 19/20 for every
tier including tier 0.

`LPD > 1` is deterministic but not bit-identical to the reference, the same
contract `--flash-prefill` and the oneDNN tier already ship under.
`ORACLE_GPU_GDN_LPD=1` keeps the reference bits and 1.63x of the speedup;
`=0` pins the reference kernel itself. `py/diff_gpu_oracle.py` scores a GPU
`.npy` dump against an oracle dump directly. Details and the full sweep are
in [docs/comparison.md](docs/comparison.md).

The oracle's correctness claim is: **it computes exactly the model function
that transformers 5.13.0 defines for `qwen3_5` / `qwen3_5_moe`, at f64
precision** — where "exactly" means agreement with HF's own code at the f64
accumulation-order floor (the irreducible noise from summing the same terms in
a different fixed order), and for `--dtype bf16|f16`, **bitwise** agreement
with a rounding-instrumented HF reference.

## Methodology

Three reference configurations of `py/ref_forward.py`, all executing HF's own
modules (formulas and op order are HF's; only precision handling is patched):

1. **patched HF-f64** (`--pure`): stock HF with its hard-coded f32 casts
   lifted to f64. Sites for this architecture: RMSNorm internals (both the
   `(1+w)` kind and the gated kind incl. its `silu(gate.to(f32))`), RoPE
   tables/trig, the eager attention softmax, the gated-DeltaNet scan
   (`torch_chunk_gated_delta_rule`'s `.to(float32)` on q/k/v/β/g), the
   `A_log.float()`/`a.float()` casts in the decay computation, and the MoE
   router's `softmax(dtype=torch.float)`. This is a **precision-only** patch —
   the correctness gate.
2. **stock HF-f64** (no flags): unpatched — measures the quirk gap those f32
   casts introduce.
3. **instrumented HF-lp** (`--pure --dtype bf16|f16`): the model runs in f64
   with explicit rounding to the storage dtype inserted at exactly the tensor
   materialization points of a stock low-precision run (f32-forced regions
   round each op to f32), mirroring `src/qwen35.hpp`'s `--dtype` hooks op for
   op. The bitwise gate for the oracle's low-precision modes.

Tiny checkpoints (`py/make_tiny.py`, saved through transformers itself so the
on-disk layout matches the real ones, incl. the appended `mtp.*` tensors)
exercise every feature at miniature scale; the real checkpoints are then
verified with `--load full` (0.8B) / `--load streamed` (27B, 35B — skeleton on
meta, weights materialized layer-by-layer in f64).

All comparisons: `py/diff_logits.py` (max/mean abs, rel, per-position argmax,
top-20 overlap, per-layer hidden divergence tables via `--dump-hidden` on both
sides) and `cmp` for the bitwise gates.

## Pure-f64 correctness gate (oracle vs patched HF-f64)

Prompt: 91-token chat-templated prompt (89 for the 35B's tokenizer); tiny runs
use 70 random ids (crossing the 64-position delta-rule chunk boundary).
Numbers are for the current (8-lane fma) reduction order; the retired
4-accumulator order measured the same floor (e.g. 0.8B 2.50e-13, 27B
6.70e-13) — the gate is insensitive to which fixed order is used, as it
should be.

| checkpoint | logits max abs | mean abs | argmax | top-20 |
|---|---|---|---|---|
| tiny dense (8L, tied) | 1.00e-14 | 9.1e-16 | 70/70 | 100% |
| tiny untied | 6.99e-15 | 7.1e-16 | 70/70 | 100% |
| tiny MoE (8 experts, top-2) | 1.93e-14 | 1.1e-15 | 70/70 | 100% |
| **Qwen3.5-0.8B** (T=91) | 2.14e-13 | 1.1e-14 | 91/91 | 100% |
| **Qwen3.6-27B** (T=91) | 5.48e-13 | 1.4e-14 | 91/91 | 100% |
| **Qwen3.6-35B-A3B** (T=89) | 5.93e-13 | 8.4e-15 | 89/89 | 100% |

Per-layer divergence grows smoothly (e.g. 0.8B: bitwise-exact embedding →
4e-15 at layer 1 → 3e-14 at layer 23) — the signature of pure
accumulation-order noise, no broken op. On the 35B, all 256-expert top-8
routing decisions agree at every position of every one of the 40 MoE layers
(a single flipped expert would blow the table up by ~10 orders).

Cross-check: `--gdn recurrent` (the sequential delta rule, algebraically
identical to HF's chunked form) agrees with the chunked oracle to 6.3e-15 on
the tiny model — two independent formulations of the scan landing on the same
function.

Determinism: `--threads 1` vs `--threads 32` produce byte-identical
`logits.bin` (and the binary imports no libm symbols; `make fmath-test`
measures the FDLIBM ports at ≤1 ulp vs glibc for exp/log/log1p/sin/cos, ≤3
ulp tanh).

Kernel-path equivalence: the AVX-512 execution of the 8-lane fma reduction
order (`_mm512_fmadd_pd`) and its scalar execution (`std::fma`, forced with
`--kernels scalar`) produce **byte-identical** logits, hidden dumps and MTP
dumps — SIMD lanes are parallel IEEE scalar ops, so the documented order, not
the ISA, defines the bits. An earlier build of the retired 4-accumulator
order showed the same property between `-march=native` (AVX-512) and
`-march=x86-64` (SSE2) compilations.

Performance (Ryzen 9 9950X, 32 threads, T≈90 forward, warm page cache),
cumulative over the perf work — every step verified byte-identical to the
previous dumps before landing:

| step | 0.8B | 27B | 35B-A3B |
|---|---|---|---|
| scalar 4-accumulator baseline | 1.68 s | 34.2 s | 98.2 s |
| 8-lane fma dot (AVX-512) | 0.47 s | 20.3 s | 85.5 s |
| + AVX-512 bf16→f64 conversion | 0.46 s | 20.7 s | 3.7 s |
| + 4×2 register-tiled gemm | 0.33 s | 8.7 s | (25 s)* |
| + MoE parallel-across-experts | 0.36 s | 8.9 s | 2.2 s |
| + shape-dispatched 5×5 / 8×3 tiles | **0.29 s** | **5.9 s** | **1.6–2.4 s** |

The profile trail (perf, cycles): the 27B was 82% in the gemm dot (2 loads
per fma = load-port-bound; fixed by the 4×2 tile sharing w/x vector loads —
0.75 loads/fma and 4× less activation traffic). The 35B was conversion-bound
(each hit expert converts ~3.15 M weights to serve ~3 tokens; fixed by the
exact vectorized `st::to_f64`), then (*) bimodally throttled by ~29 k tiny
OpenMP regions per forward hitting the GOMP futex-sleep path — fixed by
parallelizing across hit experts with fully serial inner gemms and a serial
ascending-expert accumulation, preserving `index_add_` order bit for bit.

Round 2 (perf stat: IPC 0.59 with 239 G L1-dcache misses — every tile load
missed L1): a shape sweep of the register tile
((4,2)/(8,2)/(10,2)/(8,3)/(6,4)/(4,5)/(4,6)/(5,5), all bitwise-identical by
construction) landed on 5×5 for prefill-sized T (25+5+1 zmm registers,
exactly full) and 8×3 for the tiny-T MoE expert gemms, dispatched by T at
run time; plus persistent thread-local weight scratch (no per-region
alloc/memset) and `madvise(MADV_HUGEPAGE|MADV_WILLNEED)` on the weight
mmaps. L1-dcache misses fell 43 % (239 G → 135 G), dTLB misses 34 %.
Cross-model page-cache pressure note: 52 GB (27B) + 70 GB (35B) exceed the
89 GB of RAM, so the first run after switching models refaults the page
cache and reads 1–2 s slower than the steady state.

## MTP draft head (oracle vs the hand-built HF-f64 reference)

transformers has no MTP module; the reference (in `ref_forward.py --mtp`)
builds the head from the checkpoint's `mtp.*` tensors out of HF's own
(patched) classes and follows llama.cpp's draft-mtp pairing (see
ARCHITECTURE.md). Gates compare per-step draft logits and the greedy token
sequence jointly:

| checkpoint | draft logits max abs | draft tokens (8 greedy steps) |
|---|---|---|
| tiny dense | 2.83e-15 | identical (6 steps) |
| tiny MoE | 2.11e-15 | identical (6 steps) |
| tiny untied | 3.50e-15 | identical (6 steps) |
| **Qwen3.5-0.8B** | 1.13e-13 | identical |
| **Qwen3.6-27B** | 1.35e-13 | identical |
| **Qwen3.6-35B-A3B** | 7.11e-14 | identical |

## The stock-HF-f64 quirk gap (why "pure" is the contract)

vs stock unpatched HF-f64 (its f32 casts in place):

| pair | logits max abs | argmax |
|---|---|---|
| tiny: stock-f64 vs pure oracle | 4.26e-06 | 70/70 |
| tiny: stock-f64 vs `--hf-f32-compat` oracle | 4.84e-06 | 70/70 |
| 0.8B: stock-f64 vs pure oracle | 1.28e-05 | 91/91 |

The gap is dominated by the f32 delta-rule scan (48 of 64 layers on the 27B
run through it). The measured caveat from the gemma oracle carries over
verbatim: `--hf-f32-compat` does **not** land closer to stock than the pure
oracle does, because "stock f32 numerics" is a noise cloud set by torch's
SLEEF ulps and vectorized f32 reduction orders that no independent
implementation reproduces bit-for-bit. Pure f64 remains the default and the
verified contract.

## Low-precision (`--dtype`) bitwise gate

Oracle `--dtype` vs the instrumented HF reference (`--pure --dtype …`),
compared with `cmp` (zero differing bytes required):

| configuration | logits | hidden dumps |
|---|---|---|
| tiny dense, bf16 eager | **bitwise** | **bitwise** (all 9) |
| tiny dense, f16 eager | **bitwise** | — |
| tiny dense, bf16 `--attn flash` | **bitwise** | — |
| tiny MoE, bf16 eager | **bitwise** | — |
| **Qwen3.5-0.8B**, bf16 eager (T=91) | **bitwise** | — |

Both sides compute exact f64 between materialization points, so the only
divergence channel is f64 reduction-order noise crossing a storage-grid
rounding boundary — measured zero occurrences above.

Gap to **stock torch bf16** (`from_pretrained(dtype=bfloat16)`, eager) — the
floor separating any two correct bf16 implementations (`py/diff_lp.py`):

| checkpoint | differing logits | mean ulp (differing) | argmax |
|---|---|---|---|
| tiny dense | 26.6M/35.8M el. 74% | 141 | 67/70 |
| **Qwen3.5-0.8B** | 85% | 125 | 90/91 (one 18.625-vs-18.5 near-tie) |

The bf16 disagreement is much larger than on pure-attention families (gemma:
a few ulp) because stock's f32 delta-rule scan accumulates in torch's
vectorized f32 orders across 3/4 of the layers — exactly the noise the
canonical `--dtype` semantics exist to replace with a platform-independent
definition.

## Reference point: llama.cpp CPU (measured on the same machine)

CPU-only llama.cpp (master @ 1d1d9a9ed, build 9968, GGML_NATIVE: AVX512 +
VNNI + BF16 + REPACK), Qwen3.6-27B, pp91/tg32, r=3, warm page cache, best
thread count (16 — SMT never helps it); full tables and repro commands in
`notes/llamacpp_setup.md`:

| engine | compute | prefill 91 tok | decode | effective compute |
|---|---|---|---|---|
| oracle (f64, bitwise) | f64 fma | 15.0–15.4 tok/s (5.9–6.1 s) | n/a (prefill referee) | ~0.82 TFLOP/s ≈ 37 % of f64 peak |
| llama.cpp BF16 GGUF | bf16 dot (vdpbf16ps) | 70.5 tok/s | 1.20 tok/s | ~3.75 TFLOP/s ≈ 43 % of bf16 peak |
| llama.cpp Q8_K_XL | int8 VNNI | 43.4 tok/s | 1.85 tok/s | — |

Reading: llama.cpp's 4.6× prefill advantage over the oracle decomposes as
≈ 4× from arithmetic precision (Zen 5: 32 f64 FLOP/cycle/core vs ~128
bf16-dot FLOP/cycle/core) × ≈ 1.15× kernel efficiency (43 % vs 37 % of the
respective peaks) — i.e. the f64 referee kernels are in the same efficiency
league as llama.cpp's hand-tuned ones, and the entire remaining gap is the
precision the oracle exists to provide. Q8 prefill is *slower* than bf16
(dequant overhead vs native bf16 GEMM) but wins decode, which is pure
weight-bandwidth (1.20 t/s × 51 GiB ≈ 61 GB/s ≈ DRAM). The oracle at 16
threads ≈ 32 threads (6.08 vs 6.19 s).

The instruction-level profile of the oracle's remaining headroom (bound by
L1 demand fills from L2; 54 % of FMA-port peak inside the gemm; ranked
bitwise-safe next steps: i-panel blocking with parked accumulators, gate+up
fusion, software prefetch) is in `notes/profile_analysis.md`. Of these,
i-panel blocking landed (bitwise-invariant, measured ~6 % — muted by
page-cache contention once three large models shared the 89 GB of RAM).

## `--exec bf16`: the in-repo candidate engine

`--exec bf16` is a fast bf16 execution engine (weights read as raw bf16 bits
from the mmap, `vdpbf16ps` GEMMs with f32 accumulation, f32
norms/softmax/scan, activations rounded on the bf16 grid at the contract's
materialization points, flash-attention semantics) — the CPU precursor of a
GPU port and the first CANDIDATE refereed by this repo's own oracle. It is
deterministic on a given machine (fixed orders, thread-count independent;
repeat runs bitwise-identical) but makes no cross-ISA claim.

Measured against the oracle's `--dtype bf16 --attn flash` contract
(`py/diff_lp.py`), plus stock torch bf16 for reference class:

| pair (Qwen3.6-27B, T=91) | mean ulp (differing) | argmax |
|---|---|---|
| exec-bf16 vs contract | 106 | **91/91** |
| stock torch bf16 vs contract (0.8B) | 125 | 90/91 |

Speed: 27B prefill **1.37 s = 66.4 tok/s** — 4.3× the f64 referee and
**~90 % of llama.cpp's hand-tuned bf16 path** (70.5 tok/s). The chase was
profile-driven and entirely orchestration-side: the first cut (1.67 s)
showed 91 % OpenMP region churn on small models and 25 % on the 27B; fusing
the materialization rounding into the GEMM writes, emitting packed bf16 from
the norm/gate passes, running tiny GEMMs serial, hoisting per-layer buffer
allocations, and merging the same-input GEMM groups (q|k|v, gate|up,
in_qkv|z|b|a) into single parallel regions over a concatenated row-block
space (`gemm_b_multi`) took spin from 25 % to ~12 % — every step verified
value-preserving by `cmp`. A bf16 tile-shape sweep (6×4/8×3/4×6/4×7/3×8)
confirmed 5×5 (tied with 4×6). A function-level comparison against
llama.cpp's own profile (`notes/profile_comparison.md`) then reclaimed the
two categories where this engine was structurally heavier: the f32
transcendentals moved from the exactly-rounded f64 fmath cores to a
Cephes-style degree-6 poly (16-wide `vscalefps` form + same-sequence scalar
tail; referee paths unchanged — the scan's exp is a defaulted template
functor), vectorizing silu/sigmoid/softmax and the delta-rule decay exps.
1.41→1.37 s; the contract gap ticked DOWN on the 27B (106.3→105.4 mean ulp,
argmax 91/91 — the poly's ≤2 f32 ulp vanish under bf16 rounding; the 0.8B
reads 140 ulp / 86 of 91 argmax on its tighter logit margins, still inside
the correct-bf16 class). Software w-prefetch was measured ~50 % SLOWER
(saturated load ports) and reverted. The GEMM kernel itself runs at ≈4.7 TFLOP/s —
above llama.cpp's overall effective rate; the residual ~12 % barrier spin is
the remaining gap, and collapsing each layer to one parallel region is the
identified (not yet taken) next step. Small models are the wrong proxy for
this path — at 0.8B scale it is orchestration-bound (91 % spin), so kernel
conclusions only transfer from 27B-scale or shape-exact microbenches. Dense
text path only for now (MoE/MTP execution: future work).

## Scope and caveats

- Batch 1, prefill logits, text path. Vision tower not implemented (ignored
  exactly as `Qwen3_5ForCausalLM` ignores it). Audio: n/a for this family.
- The MTP contract follows llama.cpp's draft-mtp (the production consumer);
  there is no HF ground truth to defer to. The h_{−1} = zero-vector pairing
  for prompt position 0 matches llama.cpp's `pending_h` initialization.
- `--hf-f32-compat` replicates cast *placement*, not stock's f32 bit
  patterns (see the quirk-gap section).
- The instrumented-lp gate on the 27B/35B was not run (the streamed
  instrumented reference at 27B scale is hours of torch-f64 time); the 0.8B
  gate plus the tiny family covers every code path the larger checkpoints
  execute (the 27B/35B differ only in shapes).
