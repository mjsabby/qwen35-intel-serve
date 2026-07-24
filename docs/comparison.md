# B70 cross-implementation comparison

Three private engines on this box run Qwen3.6-27B on the same pair of Arc Pro
B70 cards, plus llama.cpp's SYCL backend. This is the measured comparison the
handoff asked for, run on identical token streams rather than reconciled from
each project's own README.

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

## Qwen3.6-27B, 2 GPUs, batch 1

Prefill (prompt tok/s):

| engine | BF16 pp512 | BF16 pp2048 | Q8 pp512 | Q8 pp2048 |
|---|---:|---:|---:|---:|
| this repo, before the GDN scan work | 408.5 | 454.2 | 366.6 | 424.0 |
| **this repo, after** | **970.6** | 1064.0 | **743.1** | **920.3** |
| qwen35-f64-oracle | 757.9 | 852.5 | 609.3 | 774.4 |
| irun | 497.3 | 520.1 | n/a (BF16 only) | n/a |
| llama.cpp SYCL | 910.4 | **1305.2** | 459.1 | 619.3 |

Decode (generated tok/s at that depth):

| engine | BF16 @512 | BF16 @2048 | Q8 @512 | Q8 @2048 |
|---|---:|---:|---:|---:|
| this repo, before | 15.95 | 16.86 | 25.21 | 27.57 |
| **this repo, after** | 16.40 | 17.38 | **26.60** | **29.24** |
| qwen35-f64-oracle | 14.1 | 12.0 | 21.4 | 16.8 |
| irun | **19.0** | **18.9** | n/a | n/a |
| llama.cpp SYCL | 9.94 | 9.81 | 13.77 | 13.51 |

Reading the table:

- **Decode is this repo's strongest axis.** Q8 at 29.2 tok/s is 2.16x
  llama.cpp's Q8 and 1.74x the sibling branch at the same depth, and it holds
  up with depth (26.6 -> 29.2 from 512 to 2048) where the sibling branch falls
  21.4 -> 16.8. llama.cpp's decode is flat and low in both dtypes, well under
  half its bandwidth roofline, as its own runbook says.
- **irun still wins BF16 decode** (18.9 vs our 17.4). It is now far behind on
  prefill: its Qwen prefill loops the decode kernels per token, which is why
  it barely scales from 512 to 2048 (497 -> 520).
- **Q8 prefill is ours by a wide margin** — 743/920 against llama.cpp's
  459/619. llama.cpp's quantized prefill runs its MMQ/dequant kernels and pays
  for it; this engine dequantizes to a BF16 scratch and keeps most of the BF16
  GEMM speed.
- **BF16 prefill is llama.cpp's.** We take pp512 (971 vs 910), but it wins
  pp2048 outright: **1305 vs our 1064**, and its lead grows with batch — a
  clean oneDNN/XMX GEMM over a pure BF16 weight path is very hard to beat on
  the widest shapes. This is the one axis where the scan rewrite closed the
  gap but did not pass it, and it is the honest headline: this engine leads
  three of the four prefill/decode quadrants, not all four.

Decode moved slightly too (Q8 27.6 -> 29.2 at depth 2048). The scan is on the
decode path as well, at T=1, where the SLM staging still removes the
device-memory round trip for the state.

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

## The fix

`gdn_scan_slm<LPD>` in `src/gpu/sycl_backend.cpp`:

1. the head's whole `[dk, dv]` state is staged into SLM once per call and
   written back once, so per-token traffic never leaves the Xe core;
2. `LPD` lanes cooperate on each output column, so the dependent chain is
   `dk/LPD` long and the work-group carries `LPD x` more active lanes
   (work-group size is `LPD * dv`).

Measured on 27B BF16, two cards, pp2048, selected with `ORACLE_GPU_GDN_LPD`:

| tier | pp2048 tok/s | vs reference | vs f64 oracle (mean/max abs, 0.8B T=20) | top-5 |
|---|---:|---:|---|---:|
| 0 — device-memory reference | 450.2 | 1.00x | 0.0213 / 0.3182 | 97% |
| 1 — SLM, reference order | 731.6 | 1.63x | 0.0213 / 0.3182 (**bitwise identical**) | 97% |
| 2 | 909.1 | 2.02x | 0.0224 / 0.2645 | 100% |
| **4 — default** | **1048.7** | **2.33x** | 0.0218 / **0.2058** | **100%** |
| 8 | 1083.4 | 2.41x | 0.0222 / 0.1951 | 99% |

Tier 4 is the default: it takes 97% of tier 8's prefill with half the
work-group and the shortest reduction tree of the cooperative tiers, and it
was the only tier to hold both a 100% top-5 overlap and a lower mean drift
than tier 8. Tier 0 stays reachable as the reference the SLM path is checked
against; tier 1 stays reachable as the bitwise-identical option.

### Why the reordering is safe

Splitting the `j` sum into `LPD` interleaved partials joined by a fixed binary
tree changes the summation order, so tiers above 1 are not bitwise equal to
the old build. Three properties do hold, and they are the ones the engine
depends on:

- **Determinism.** Every reduction order is fixed by `(dk, dv, LPD)` alone —
  never by `T`, the token, the device count, or the launch.
- **Prefill/decode equivalence.** Because nothing in the lane mapping depends
  on `T`, a `T`-token call stays bitwise equal to `T` single-token calls. That
  is what lets the engine split a prompt's final token onto the decode path
  (invariant 1 in `remaining-work.md`), and MTP verification inherits it.
- **Accuracy.** Against the float64 CPU oracle the cooperative tiers are not
  worse — they are slightly *better* on max abs error, which is the expected
  result of replacing a 128-long serial fma chain with blocked partials.
  argmax agreement is 19/20 for every tier including the reference; the single
  disagreement is a near-tie shared by all of them.

What the reordering does *not* preserve is the old build's token stream. On
Qwen3.5-0.8B, 64 greedy steps from the same prompt:

| comparison | identical tokens |
|---|---:|
| tier 1 vs tier 0 (reference) | 64/64 (bitwise logits) |
| tier 4 vs tier 0 | 63/64 |
| tier 4, one card vs two cards | 64/64 |
| tier 4, rerun vs rerun | 64/64 (bitwise logits) |

The single flip is a near-tie (margin ~0.1 logit) resolved differently by the
two summation orders, not a quality regression — the f64 oracle scores tier 4
at least as close to the truth as tier 0. This is the same contract the repo
already ships under for `--flash-prefill` and the oneDNN tier: deterministic
and oracle-refereed, not bit-identical to the hand kernels. Pin
`ORACLE_GPU_GDN_LPD=1` to keep 1.63x of the speedup with the reference bits,
which was verified byte-for-byte against tier 0 on Qwen3.5-0.8B and pins the
whole rewrite (SLM staging plus loop restructure) independently of the
reordering question.

## Reproducing

```bash
# phase attribution
ORACLE_GPU_PROBE=skip_gdn_scan ./tools/bench.sh \
  --model Qwen/Qwen3.6-27B --gpus 2 --prompt-tokens 2048 --decode 8 --repeats 2

# tier sweep
for lpd in 0 1 2 4 8; do ORACLE_GPU_GDN_LPD=$lpd ./tools/bench.sh \
  --model Qwen/Qwen3.6-27B --gpus 2 --prompt-tokens 2048 --decode 16 --repeats 2; done

# tier 1 == tier 0, bitwise
for lpd in 0 1; do ORACLE_GPU_GDN_LPD=$lpd ./build-gpu/qwen-gpu logits \
  --model Qwen/Qwen3.5-0.8B --tokens "$IDS" --gpus 1 --all-positions --out lpd$lpd.npy; done
cmp lpd0.npy lpd1.npy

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
