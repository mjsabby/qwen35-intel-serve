# B70 cross-implementation comparison

Three private engines on this box run Qwen3.6-27B on the same pair of Arc Pro
B70 cards, plus llama.cpp's SYCL backend. This is the measured comparison the
handoff asked for, run on identical token streams rather than reconciled from
each project's own README. A later dense-model decode pass also covers
Qwen3.5-0.8B, 2B, and 9B against `irun`.

## What was compared

| implementation | path | weights | notes |
|---|---|---|---|
| `qwen-intel-serve` (this repo) | `/home/muks/qwen-intel-serve` | safetensors BF16 / Q8_0 | Python serving frontend, MTP, vision |
| `qwen35-f64-oracle` | `/home/muks/qwen35-f64-oracle` | safetensors BF16 / Q8_0 | sibling branch off the same CPU oracle; `--fast-prefill` |
| `irun` | `/home/muks/code/irun` | BF16 GGUF | no Python, Qwen + Gemma4, OpenAI API |
| llama.cpp SYCL | `/home/muks/llama.cpp` @ `571d0d540` | Q8_K_XL / BF16 GGUF | built here with the runbook's flags; driven over the same token ids |

## Method

Every engine received the *same* prompt token ids: `[bos] + [" benchmark"] *
(T-1)`, i.e. `248046` followed by `27502` repeated, at T = 512 and T = 2048.
Batch 1, greedy, two cards, no MTP, decode length 32 (ours), 32-33 (others).
Prefill throughput is T / prefill seconds; decode is generated tokens /
decode seconds, measured after that prompt is resident, so both sides are
timed at the same context depth.

```bash
# this repo
./tools/bench.sh --model Qwen/Qwen3.6-27B --gpus 2 [--q8] \
  --prompt-tokens 512,2048 --decode 32 --repeats 3

# sibling branch
./build-gpu/qwen-gpu --model Qwen/Qwen3.6-27B --ids ids_2048.txt \
  --out /tmp/o --gpus 2 --steps 33 --fast-prefill [--q8]

# irun
./build/irun-chat <Qwen3.6-27B-BF16.gguf> build/ops.bin.bin \
  --ids-file ids_2048.txt -n 33 -W 2 --greedy --ctx 4096

# llama.cpp SYCL — /completion takes `prompt` as a token-id ARRAY, so it sees
# byte-for-byte the same ids as the other three, with no tokenizer in the way
./build-sycl-bench/bin/llama-server -m Qwen3.6-27B-BF16.gguf -ngl 99 \
  -c 4096 -np 1 -sm layer -fa off -ub 512 --port 8099
curl -s localhost:8099/completion -d '{"prompt":[248046,27502,...],
  "n_predict":32,"temperature":0,"cache_prompt":false}' | jq .timings
```

llama.cpp was built here with the runbook's own flags — `GGML_SYCL_F16=ON`,
`GGML_SYCL_DEVICE_ARCH=bmg` (AOT), `GGML_NATIVE=ON`, icx/icpx, Release — and
its reported `prompt_per_second` / `predicted_per_second` are used directly.
KV stays unquantized to match this engine's BF16 cache. Two things about that
build are worth recording:

- **`-sm tensor` is no longer usable here.** This revision rejects it without
  flash attention (`SPLIT_MODE_TENSOR requires flash_attn to be enabled`), and
  with `-fa on` a 27B BF16 512-token prefill did not finish in 20 minutes,
  spinning one CPU core with both GPUs idle. Everything below is `-sm layer`,
  which is llama.cpp's own general recommendation.
- **`-fa off` is the better prefill setting** (BF16 pp2048 1305 vs 1039), as
  the runbook predicted, but flash attention made no measurable difference to
  decode here (9.94 vs 9.91) — the runbook's "+55% tg" came from tensor split,
  which is exactly what is unavailable.

These numbers supersede the `llama-bench` figures quoted in
`/home/muks/Running-Qwen3.6-MTP-27B-on-two-B70s.md` (Q8 pp512 817.8 / tg 13.30,
BF16 pp512 850.7 / tg 9.58). BF16 lands close to the old figure; Q8 prefill
measures much lower on this revision. Different llama.cpp build, different
harness, so treat the runbook values as historical.

## Dense BF16 decode against irun

This is the final production-default result after porting the useful parts of
irun's decode strategy. All rows are batch 1, BF16, two B70s, no MTP, the same
prompt token IDs, and 64 generated tokens. Shallow rows are five-run medians;
64K rows are three-run medians.

| model | depth | this repo before | this repo final | irun | final vs irun |
|---|---:|---:|---:|---:|---:|
| 0.8B | 512 | 198.12 | **279.10** | 252.9 | **+10.4%** |
| 0.8B | 2,048 | 275.19 | **276.97** | 250.0 | **+10.8%** |
| 0.8B | 65,536 | 175.12 | **225.64** | 206.5 | **+9.3%** |
| 2B | 512 | 138.93 | **174.41** | 164.0 | **+6.3%** |
| 2B | 2,048 | 172.75 | **173.82** | 162.0 | **+7.3%** |
| 2B | 65,536 | 128.02 | **151.96** | 142.9 | **+6.3%** |
| 9B | 512 | 50.20 | **57.84** | 56.2 | **+2.9%** |
| 9B | 2,048 | 55.25 | **57.72** | 56.0 | **+3.1%** |
| 9B | 65,536 | 43.50 | **51.28** | 47.6 | **+7.7%** |
| 27B | 512 | 17.33 | **19.20** | 19.1 | **+0.5%** |
| 27B | 2,048 | 18.46 | **19.17** | 18.9 | **+1.4%** |
| 27B | 65,536 | 16.54 | **17.33** | 15.7 | **+10.4%** |

Two changes account for the result:

- the Qwen ESIMD attention path now handles exact per-card GQA4 as well as
  GQA6, engages at 96 keys, and uses a depth-sensitive PV split schedule;
- at hidden widths 4096 and above, Q|gate and MLP gate|up use contiguous
  oneDNN matmuls, while GDN beta/alpha use two oneDNN matmuls. H=1024/2048
  retain the hand split-GEMV because it is 1–2% faster there.

Decode attention has since moved to a fused XMX kernel (docs/gpu.md).
Re-measured on 27B with `tools/bench.sh`, it decodes at 19.57 / 19.56 /
17.51 tok/s at 512 / 2,048 / 65,536. The 0.8B–9B rows have not been re-run.
Two-card prefill has since been microbatched to hide the cross-card exchange,
and Gated DeltaNet prefill runs chunked (docs/gpu.md). 27B BF16 now prefills at
1906.8 / 2740.5 / 2418.5 tok/s at 512 / 2,048 / 65,536, so the BF16 prefill
ratios against llama.cpp below are now 2.09x / 2.10x.

## Qwen3.6-27B, 2 GPUs, batch 1

Prefill (prompt tok/s):

| engine | BF16 pp512 | BF16 pp2048 | Q8 pp512 | Q8 pp2048 |
|---|---:|---:|---:|---:|
| this repo, tier 0 (original scan) | 408.5 | 454.2 | 366.6 | 424.0 |
| this repo, tier 1 (SLM scan) | 970.6 | 1064.0 | 743.1 | 920.3 |
| **this repo, current default** | **1590.4** | **1913.1** | **1050.0** | **1459.6** |
| qwen35-f64-oracle | 757.9 | 852.5 | 609.3 | 774.4 |
| irun | 497.3 | 520.1 | n/a (BF16 only) | n/a |
| llama.cpp SYCL | 910.4 | 1305.2 | 459.1 | 619.3 |

Decode (generated tok/s at that depth):

| engine | BF16 @512 | BF16 @2048 | Q8 @512 | Q8 @2048 |
|---|---:|---:|---:|---:|
| this repo, tier 0 | 15.95 | 16.86 | 25.21 | 27.57 |
| **this repo, current default** | **19.20** | **19.17** | **26.91** | **29.83** |
| qwen35-f64-oracle | 14.1 | 12.0 | 21.4 | 16.8 |
| irun | 19.1 | 18.9 | n/a | n/a |
| llama.cpp SYCL | 9.94 | 9.81 | 13.77 | 13.51 |

Against llama.cpp on the same token stream, this engine is ahead in all four
prefill/decode quadrants:

| | BF16 pp512 | BF16 pp2048 | BF16 tg | Q8 pp512 | Q8 pp2048 | Q8 tg |
|---|---:|---:|---:|---:|---:|---:|
| ratio vs llama.cpp | 1.73x | 1.46x | 1.74-1.87x | 2.29x | 2.36x | 1.95-2.21x |

- **Q8 is a rout in both directions.** llama.cpp's quantized prefill runs its
  MMQ/dequant kernels; this engine dequantizes to a BF16 scratch and keeps
  most of the BF16 GEMM speed, so Q8 prefill is 2.3x theirs while Q8 decode is
  ~2.1x.
- **BF16 prefill flipped.** It was llama.cpp's by 1305 to 1064 before the
  column-parallel scan; it is now ours by 1924 to 1305. Their BF16 GEMM is
  still excellent — the difference is that their recurrent scan and ours were
  both the bottleneck, and ours is now 4x faster than it was.
- **This repo now leads irun at every measured dense-model depth.** On 27B the
  shallow margin is small (19.20 vs 19.1 at 512), while at 64K it is 17.33 vs
  15.70. irun remains far behind on prefill: its Qwen prefill loops the decode
  kernels per token, so it barely scales from 512 to 2048 (497 -> 520).
- Decode moved a little too (Q8 27.6 -> 29.6 at depth 2048): the scan is on
  the decode path as well, at T=1, where the column tier turns one 24-group
  launch into a 768-group one.

## Qwen3.6-27B BF16 decode at 64K

The long-context comparison uses the same two B70s, batch 1, no MTP, the
exact 65,536-token stream `[248046] + [27502] * 65535`, and 64 decoded
tokens on both engines:

| implementation | decode tok/s | latency | relative to `irun` |
|---|---:|---:|---:|
| `irun` | 15.70 | 63.69 ms/token | 1.000x |
| this repo, previous grouped-GQA kernel | 13.77 | 72.62 ms/token | 0.877x |
| this repo, first GQA6 default | 16.54 | 60.46 ms/token | 1.053x |
| this repo, ESIMD default | 17.33 | 57.70 ms/token | 1.104x |
| this repo, fused XMX decode attention (current default) | **17.51** | **57.11 ms/token** | **1.115x** |

The previous kernel was 12.3% behind `irun`. The ESIMD default moved this
engine 10.4% ahead and improved its original result by 25.9%. The fused XMX
decode attention (docs/gpu.md) is the current default; in a same-session run
the ESIMD kernels measured 16.96 tok/s. The XMX kernel's gain grows with
depth: +11% at 188K.

The attention path supports the dense Qwen per-card `G=4` and `G=6`,
`H=256` geometries. All query heads in a KV group share one K/V pass,
softmax uses deterministic tile-local partials, and V uses ESIMD 16x16
two-dimensional BF16 loads. Other shapes fall back to the grouped-GQA
kernel; `ORACLE_GPU_NO_QWEN_ESIMD=1` forces that fallback. The fused XMX
kernel now serves the same shapes; `ORACLE_QWEN_XMX=0` selects the ESIMD
kernels described here.

The correctness and production gates passed:

- `qwen-esimd-test` compares GQA4/GQA6 at the 97-key activation boundary
  and through every production PV template directly with an f64 attention
  reference; maximum output error is 5.33e-8;
- final 9B and 27B no-environment outputs match independent optimized reruns
  bit-for-bit under allocation seal mode 2;
- GQA4 old/new full-model probes keep the same argmax and top-20 set;
- a real 98,304-token sealed ingest recovers all four planted facts, finishes
  at 16.43 decode tok/s, and leaves 1.60 / 2.83 GiB free.

Reproduce the production-default 64K result with:

```bash
./tools/bench.sh --model Qwen/Qwen3.6-27B --gpus 2 \
  --prompt-tokens 65536 --decode 64 --warmup 0 --repeats 1 \
  --max-seq 65728 --json-out /tmp/qwen64.json
```

## Where our prefill time went

Attribution by subtraction, `ORACLE_GPU_PROBE=<phase>` (the probe skips a
phase and leaves its outputs stale, so the run's logits are garbage and only
the timing is meaningful). 27B BF16, two cards, T=2048, baseline 4.531 s:

| phase skipped | pp tok/s | time attributed | share |
|---|---:|---:|---:|
| Gated DeltaNet scan | 2414.7 | 3.683 s | **81.3%** |
| dense MLP | 498.9 | 0.426 s | 9.4% |
| cross-card reduction | 497.7 | 0.417 s | 9.2% |
| GDN projections | 470.8 | 0.181 s | 4.0% |
| GDN conv1d + silu | 461.4 | 0.093 s | 2.1% |
| attention projections | 459.9 | 0.078 s | 1.7% |
| attention core | 458.1 | 0.061 s | 1.3% |

(The shares exceed 100% because removing one phase also removes overlap it
had with the rest; the ranking is what the probe is for.)

One phase owned four fifths of prefill. The 27B has 48 linear-attention
layers against 16 full-attention ones, so the recurrent scan runs three times
as often as attention does, and the old kernel gave it one work-group per
value head — 24 work-groups of 128 useful lanes for 20 Xe cores — walking a
128x128 f32 state in device memory twice per token as a dependent fma chain.

After both rewrites the ranking is completely different (same probe, 27B
BF16, T=2048, baseline now 1.128 s):

| phase skipped | pp tok/s | time attributed | share |
|---|---:|---:|---:|
| dense MLP | 2891.4 | 0.406 s | **36.4%** |
| cross-card reduction | 2638.6 | 0.338 s | 30.3% |
| Gated DeltaNet scan | 2429.7 | 0.271 s | 24.3% |

The scan went 1.111 s -> 0.271 s (4.1x) and is no longer the top cost. What
is left is mostly real work: the FFN GEMMs and the two-card reduction.

The reduction was the next target and only partly yielded. Fusing the round
into the reduce (one kernel that pulls the peer partials and writes bf16
straight out, instead of writing an f32 sum and reading it back) is bitwise
identical and worth **+2.3%** on pp2048 — but it cuts device-memory traffic,
and the reduction's cost is the *link*. `ORACLE_GPU_PROBE_LOCAL_REDUCE`, which
replaces the cross-device legs with a local add, prices those legs at 0.268 s
of the 0.338 s: **79% of the reduction is bytes on the wire.**

Two ways to move fewer bytes were built and both are dead ends for now:

| variant | link traffic | status |
|---|---|---|
| reduce-scatter + bf16 all-gather (`=scatter`) | 3n vs 4n | **bitwise identical**, hangs at 27B scale |
| bf16 partial exchange (`=bf16`) | 2n vs 4n | oracle-equivalent, hangs at 27B scale |

Both were validated end to end on Qwen3.5-0.8B at W=2 — the scatter form
produces byte-identical logits, and the bf16 form scores mean 0.0221 / max
0.2678 against the f64 oracle versus the default's 0.0235 / 0.1947, argmax
19/20 either way. Both then failed to finish a 27B pp2048 run that the default
completes in about a minute, spinning rather than blocking. The common factor
is that each perturbs the cross-queue exchange the default keeps down to a
single pair of events. Understanding that is the prerequisite for the ~10-20%
of prefill still sitting in the interconnect.

## The fix, in two rounds

**Round 1 — `gdn_scan_slm<LPD>` (tier 1).** Stage the head's whole `[dk, dv]`
state into SLM once per call and write it back once, and let `LPD` lanes
cooperate on each output column so the dependent chain is `dk/LPD` long. Sweep
on 27B BF16 pp2048, `ORACLE_GPU_GDN_LPD`:

| LPD | pp2048 tok/s | vs reference | vs f64 oracle (mean/max abs, 0.8B T=20) | top-5 |
|---|---:|---:|---|---:|
| 0 — device-memory reference | 450.2 | 1.00x | 0.0213 / 0.3182 | 97% |
| 1 — SLM, reference order | 731.6 | 1.63x | 0.0213 / 0.3182 (**bitwise identical**) | 97% |
| 2 | 909.1 | 2.02x | 0.0224 / 0.2645 | 100% |
| 4 | 1048.7 | 2.33x | 0.0218 / 0.2058 | 100% |
| 8 | 1083.4 | 2.41x | 0.0222 / 0.1951 | 99% |

That plateaued around 2.4x, and the reason it plateaued is structural: **the
fused output RMSNorm reduces over all `dv` columns**, so every column has to
live in the same work-group, and the card is stuck at `nvh` work-groups — 24
on a 27B at W=2 — however well the lanes inside them cooperate.

**Round 2 — `gdn_scan_cols` (tier 2, the default).** Reading llama.cpp's own
SYCL GDN kernel made the shape obvious: it does not fuse the norm, so it can
give **one subgroup to one state column**, hold the column in registers, and
reduce with subgroup shuffles. Its launch is `H x n_seqs x S_v/4` groups of
4 warps. Ported that decomposition:

1. `gdn_prep_qk` — q/k l2 normalization, per `(t, k-head)`;
2. `gdn_scan_cols` — one subgroup per `(v-head, column)`, the column held in
   `dk/32` registers per lane, both per-token dot products as subgroup
   shuffle trees, state read once at entry and written once at exit;
3. `gdn_out_norm` — the RMSNorm, norm weight and z gate, per `(t, v-head)`.

Work-groups on that same 27B: **24 -> 768**. Result on 27B BF16 two cards:

| tier | pp512 | pp2048 | vs f64 oracle (mean/max abs) | argmax |
|---|---:|---:|---|---:|
| 0 — reference | 408.5 | 454.2 | 0.0213 / 0.3182 | 19/20 |
| 1 — SLM, LPD=4 | 970.6 | 1064.0 | 0.0218 / 0.2058 | 19/20 |
| **2 — column-parallel** | **1562.3** | **1880.3** | 0.0221 / 0.2053 | 19/20 |

The scan itself went from 1.111 s to 0.275 s of the pp2048 forward. Tier 0
stays reachable as the reference, tier 1 as the bitwise-identical-at-LPD=1
option; the column tier stores the state column-major, so a tier must stay
fixed for a model's lifetime.

### Why the reordering is safe

Splitting the `j` sum into `LPD` interleaved partials joined by a fixed binary
tree changes the summation order, so tiers above 1 are not bitwise equal to
the old build. Three properties do hold, and they are the ones the engine
depends on:

- **Determinism.** Every reduction order is fixed by the head geometry and the
  tier parameters alone — never by `T`, the token, the device count, or the
  launch. Rerun-vs-rerun is bitwise identical.
- **Chunk invariance of the scan.** Because nothing in the lane mapping
  depends on `T`, feeding a scan kernel `T` tokens equals feeding it one token
  `T` times, bitwise. This is a property of the *kernel*, not of the model:
  the matmul tiers do dispatch on `T`, which is exactly why the engine routes
  a prompt's final token through the `T == 1` decode kernel. Measured with
  `flash_prefill=False` (which removes that dispatch), a 25-token prompt fed
  as 1 call, as 25 calls, and as ragged 3/4/1/5/rest chunks gives bitwise
  identical logits on all three tiers; with the DPAS tier armed all three
  differ by the same ~0.13, tier 0 included.
- **Accuracy.** Against the float64 CPU oracle the cooperative tiers are not
  worse — they are slightly *better* on max abs error, which is the expected
  result of replacing a 128-long serial fma chain with blocked partials.
  argmax agreement is 19/20 for every tier including the reference; the single
  disagreement is a near-tie shared by all of them.

What the reordering does *not* preserve is the old build's token stream. On
Qwen3.5-0.8B, 64 greedy steps from the same prompt:

| comparison | identical tokens |
|---|---:|
| tier 1 at `LPD=1` vs tier 0 (reference) | 64/64 (bitwise logits) |
| tier 1 at `LPD=4` vs tier 0 | 63/64 |
| tier 2 (default) vs tier 0 | 63/64 |
| tier 2, rerun vs rerun | 64/64 (bitwise logits) |
| tier 1 at `LPD=4`, one card vs two cards | 64/64 |
| tier 2, one card vs two cards | 63/64 |

Every difference is the *same* near-tie (margin ~0.1 logit) resolved
differently by different summation orders, not a quality regression — the f64
oracle scores both reordered tiers at least as close to the truth as tier 0,
and argmax agreement with the oracle is 19/20 for all of them including tier
0 itself. This is the contract the repo already ships under for
`--flash-prefill` and the oneDNN tier: deterministic and oracle-refereed, not
bit-identical to the hand kernels. `ORACLE_GPU_GDN_LPD=1` selects the SLM tier
in the reference order, which keeps 1.63x of the speedup with the reference
bits and was verified byte-for-byte against tier 0 — that gate pins the SLM
rewrite (staging plus loop restructure) independently of the reordering
question, and the column tier is then gated against the oracle rather than
against those bits.

## irun, layer by layer

This section records the pre-port profile that explained irun's former
shallow-decode lead. irun's Qwen path had no profiler (`IRUN_PROF` only
instrumented its Gemma forward), so one was added to its real TP decode path
and compared with `GpuModel::forward_core`.

**Launch counts per decode layer are not the difference — we already use
fewer.** Their GDN layer is norm, cvt, qkv matmul, z matmul, cvt, beta matmul,
alpha matmul, cvt, one fused `gpu_gdn` (conv + gates + scan), gated rms norm,
cvt, out matmul. Ours fuses beta+alpha into one split matmul and carries bf16
activations throughout, so it has no `cvt` steps: norm, qkv, z, split(beta,
alpha), conv, prep_qk, scan, out_norm, out matmul.

**The two engines disagree about how to move partials between cards, and the
disagreement is fundamental:**

| | this repo | irun |
|---|---|---|
| exchange | copy-engine D2D pull into local scratch | kernels dereference the **peer's** pointer directly |
| host syncs per collective | 0 (cross-queue events) | 2 (`gpu_sync` on both cards, before and after) |
| residual add | separate `add_bf16` | fused into the reduce |

irun's `tp_allreduce_add` does `gpu_add(g, r, x[r], x[r], o[c])` with `o[c]`
owned by the other card, skipping the staging copy entirely. This engine can do
that too — one spanning context, peer access enabled ahead of context creation,
re-verified correct from 64 KiB to 512 MiB.

Two things about that. First, **irun's version of it is the slow version**:
their `add` kernel is `y[i] = a[i] + b[i]`, one float per work-item, and a
4-byte-per-work-item peer read gets 10.0 GB/s where the copy engine gets 27.9.
A float4 peer read gets the full 27.9 — access width, not peer-ness. Their
whole allreduce is still only 1.89 ms/token, because at `T = 1` each collective
moves just `E` floats, so this costs them ~0.3% and is not where their decode
lead comes from.

Second, and more important: **this engine cannot adopt their approach at all.**
One-way peer reads are fine, but an all-reduce needs both cards reading each
other simultaneously, and that raises `DEVICE_LOST` at 0.16 MiB — reproduced
standalone with two barriers and two kernels and no shared state. irun gets
away with it because at `T = 1` its two peer-reading kernels are small and fast
enough not to genuinely overlap; the same formulation dies the moment the
transfers are large enough to run concurrently, which is exactly what prefill
needs. See [docs/gpu.md](gpu.md).

### Block-by-block, both engines instrumented

irun's Qwen path had no profiler (`IRUN_PROF` only instruments its Gemma
forward), so one was ported to `tp_card_worker`, its real decode path — card 0
only, `gpu_sync` at each block boundary, same shape as their WI-7a profiler.
Both engines, 27B BF16 two cards, 64 decode steps, per token:

| block | ours | irun |
|---|---:|---:|
| FFN / dense MLP | 31.96 ms | 30.56 ms |
| GDN projections | 12.01 ms ¹ | 8.26 ms ¹ |
| GDN conv + scan + norm | **1.09 ms** ² | 3.96 ms |
| full attention | 1.63 ms ³ | 4.52 ms ³ |
| rms norms + converts | — | 2.22 ms |
| allreduce (x2/layer) | free at T=1 | 1.89 ms |
| **total** | **54.85 ms** | 51.39 ms serialized / 53.8 actual |

¹ **the buckets do not align**: ours includes the GDN *output* projection,
irun's does not (theirs falls in the conv+scan bucket). The raw 12.01 vs 8.26
is therefore not a like-for-like gap.
² ours is prep+scan+norm with conv excluded; irun's includes conv.
³ ours is the score/softmax/PV core only; irun's is the whole block including
Q/K/V/O projections.

Normalizing the two comparable buckets to the 594 GB/s weight roofline removes
the bucket mismatch:

| bucket | measured | roofline | efficiency |
|---|---:|---:|---:|
| ours, MLP | 31.96 ms | 28.81 ms | 90% |
| irun, FFN | 30.56 ms | 28.81 ms | **94%** |
| ours, GDN projections (incl. out) | 12.01 ms | 9.36 ms | 78% |
| irun, GDN projections (excl. out) | 8.26 ms | 6.82 ms | **83%** |

The profile initially looked diffuse, but the call-site audit exposed one
structural difference: split-destination Q|gate, beta|alpha, and gate|up
projections bypassed oneDNN in this repo. Width-gated oneDNN routing plus the
exact GQA4 port closes that gap. Two other conclusions still hold:

- **the column-parallel scan wins at decode too** — 1.09 ms against 3.96 ms,
  and irun's bucket is the one that also carries the conv;
- **irun's scalar peer read costs it almost nothing here.** Their whole
  allreduce is 1.89 ms/token (3.7%), which matches the arithmetic: at decode
  each collective moves only `E` = 5120 floats, so 10.0 GB/s versus 27.9 is
  worth ~0.3% of a token. It is a prefill-sized problem, and their prefill is
  3.6x behind ours for an unrelated reason.

**Where our decode time went** before that instrumentation existed (27B BF16
two cards, 56.7 ms/token), against the same roofline:

| phase | measured | roofline | efficiency |
|---|---:|---:|---:|
| dense MLP | 29.8 ms | 28.8 ms | **97%** |
| everything else | 26.9 ms | 14.1 ms | 52% |
| — of which GDN projections | 13.8 ms | 9.4 ms | 68% |

The MLP GEMV is essentially perfect. The decode gap is entirely in the
non-MLP half — the GDN and attention projections, the vocabulary head, and
per-launch overhead — where we run at about half the bandwidth the weights
alone would justify.

**That is where irun's former lead was.** The first step was
`ORACLE_GPU_DNNL_DECODE`, written to A/B the hand-written `T == 1` GEMV
against oneDNN precisely because irun uses oneDNN for its matmuls. It was
worth **+4.0%** on 27B BF16 two-card decode (17.55 -> 18.26 tok/s) and is now
the base default; `ORACLE_GPU_NO_DNNL_DECODE=1` restores the hand kernel.
Q8 decode is untouched — it runs MMVQ, not this path.

The remaining call-site audit found fused weights whose split destinations
still sent them around oneDNN. At H=4096/5120, Q|gate and MLP gate|up now
write contiguous scratch through oneDNN, while GDN beta/alpha use two oneDNN
calls. The smaller H=1024/2048 models retain the hand split-GEMV because it is
1–2% faster end to end. `ORACLE_GPU_NO_CONTIGUOUS_DECODE_MM=1` disables the
contiguous route; `ORACLE_GPU_DNNL_SPLIT_MASK` (Q|gate=1, beta/alpha=2,
gate/up=4) retains the measured split variants as forensic controls.

oneDNN is not bitwise equal to the hand GEMV (DPAS accumulates in its own
order), so it is refereed against the f64 oracle, where it lands slightly
*ahead* of the kernel it replaces: at the final decode position of the 0.8B
probe, mean |d| 0.0230 against 0.0238 and max |d| 0.158 against 0.163, same
argmax, and bitwise stable run to run. MTP is unaffected — acceptance stays
at 0.893 on the 27B with the lever either way, and MTP decode moves
47.8 -> 48.1 tok/s.

The final 27B result is **19.20 vs 19.1 tok/s at 512**, **19.17 vs 18.9 at
2K**, and **17.33 vs 15.70 at 64K**.

## Reproducing

```bash
# phase attribution
ORACLE_GPU_PROBE=skip_gdn_scan ./tools/bench.sh \
  --model Qwen/Qwen3.6-27B --gpus 2 --prompt-tokens 2048 --decode 8 --repeats 2

# scan tiers: 0 reference, 1 SLM, 2 column-parallel (default)
for t in 0 1 2; do ORACLE_GPU_GDN_TIER=$t ./tools/bench.sh \
  --model Qwen/Qwen3.6-27B --gpus 2 --prompt-tokens 512,2048 --decode 32 --repeats 3; done

# the SLM tier's lanes-per-column sweep (pinning LPD selects tier 1)
for lpd in 1 2 4 8; do ORACLE_GPU_GDN_LPD=$lpd ./tools/bench.sh \
  --model Qwen/Qwen3.6-27B --gpus 2 --prompt-tokens 2048 --decode 16 --repeats 2; done

# LPD=1 == the reference kernel, bitwise
for lpd in 0 1; do ORACLE_GPU_GDN_LPD=$lpd ./build-gpu/qwen-gpu logits \
  --model Qwen/Qwen3.5-0.8B --tokens "$IDS" --gpus 1 --all-positions --out lpd$lpd.npy; done
cmp lpd0.npy lpd1.npy

# chunk-invariance of the scan (needs the T-dispatching matmul tier off)
#   Engine(..., flash_prefill=False): 1 call vs T calls vs ragged chunks

# any tier against the float64 oracle
./build/qwen35-oracle --model Qwen/Qwen3.5-0.8B --ids "$IDS" --out oracle_dir
python py/diff_gpu_oracle.py lpd4.npy oracle_dir

# llama.cpp SYCL over the same ids (starts and stops its own server)
python tools/llamacpp_bench.py layer
```

`tools/llamacpp_bench.py` holds the llama.cpp side: it starts `llama-server`
per configuration, POSTs the token-id arrays from `ids_512.txt`/`ids_2048.txt`
to `/completion`, takes the median of repeated runs with `cache_prompt` off,
and always shuts the server down with SIGTERM (a hard-killed two-GPU process
wedges the next Level-Zero context on this box). Point `BIN` at your own
build.
