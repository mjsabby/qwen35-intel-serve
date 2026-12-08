# Four-engine comparison, 2026-12-08 (27B, BF16 and Q8)

Informational snapshot for whoever works on this next. It supersedes the
llama.cpp ratios in [comparison.md](comparison.md) and the README, which were
measured against llama.cpp `571d0d540` (July) in layer split without MTP.

## Setup

- Model: `Qwen/Qwen3.8-27B`, two Arc Pro B70, batch 1, greedy, nothing else on
  the cards, engines run one after another.
- This repo: `095cf9c` (overlapped prefill and chunked Gated DeltaNet landed),
  chunk 1024, `--max-seq 16384`, sealed.
- llama.cpp: `aa16847d7` (HEAD on the day), SYCL, AOT `bmg`, `GGML_SYCL_F16=ON`,
  `llama-server -ngl 99 -np 1 -ub 512`, F16 KV, timings from `/completion`.
- irun: `afc0e16`, `irun-chat -W 2 --greedy`.
- Token streams: `[248046] + [27502] * (T - 1)` for prefill/decode (64 decoded
  tokens); one chat-rendered code prompt (43 ids, thinking off) for MTP (192
  tokens). Every engine received the same ids.
- GGUFs, converted from the safetensors checkpoint into
  `/home/muks/models/qwen3.8-27b/`: `Qwen3.8-27B-BF16.gguf` and
  `Qwen3.8-27B-Q8_0.gguf` (HEAD converter, merged projections, pure Q8_0) and
  `Qwen3.8-27B-BF16-legacy.gguf` (June converter, unmerged tensors, for irun).

## Results

Prefill (prompt tok/s) and plain decode (tok/s at that depth):

| engine | pp512 | pp2048 | pp8192 | tg@512 | tg@2048 | tg@8192 |
|---|---:|---:|---:|---:|---:|---:|
| this repo, BF16 | 1,910 | 2,745 | 2,836 | 19.57 | 19.57 | 19.45 |
| irun, BF16 | 507 | 509 | 428 | 18.90 | 19.00 | 18.60 |
| llama.cpp BF16, `-sm tensor -fa on` | 1,409 | 1,705 | 1,736 | 17.23 | 17.20 | 17.02 |
| llama.cpp BF16, `-sm layer -fa off` | 1,158 | 1,737 | 2,226 | 10.15 | 10.00 | 9.51 |
| llama.cpp BF16, `-sm layer -fa on` | 1,182 | 1,452 | 1,496 | 10.21 | 10.17 | 10.08 |
| this repo, Q8 | 879 | 1,445 | 1,451 | 31.09 | 31.11 | 30.82 |
| llama.cpp Q8, `-sm tensor -fa on` | 1,186 | 1,340 | 1,358 | 31.25 | 31.08 | 30.50 |
| llama.cpp Q8, `-sm layer -fa off` | 943 | 1,299 | 1,642 | 19.16 | 18.67 | 17.03 |
| llama.cpp Q8, `-sm layer -fa on` | 950 | 1,057 | 1,071 | 19.35 | 19.25 | 18.91 |

MTP, code prompt (llama.cpp: `-sm tensor -fit off -fa on --spec-type draft-mtp
--spec-draft-n-max 3`):

| engine | tok/s | acceptance |
|---|---:|---:|
| this repo BF16, k=2 / 3 / 4 / 6 | 45.7 / 52.1 / 59.7 / 61.8 | 0.89 / 0.78 / 0.77 / 0.61 |
| llama.cpp BF16 | 44.7 | 0.76 |
| this repo Q8, k=2 / 3 / 4 / 6 | 36.2 / 34.5 / 33.6 / 29.1 | 0.89 / 0.78 / 0.74 / 0.61 |
| llama.cpp Q8 | 73.2 | 0.78 |

## Reading

- BF16: this repo is first on every row. Prefill 1.27-1.63x llama.cpp's best
  configuration per length, 3.8-6.6x irun; plain decode 1.14x llama.cpp tensor
  split, ~3% over irun; MTP 1.17x llama.cpp at k=3, 1.38x at k=6.
- Q8 plain decode is a tie with llama.cpp tensor split. Q8 prefill is mixed:
  ours wins at 2K (+8%), llama.cpp at 512 (+35%, tensor) and 8K (+13%, layer
  split pipelining across ubatches).
- **Q8 with MTP is the gap: llama.cpp 73.2 vs our best 36.2 tok/s (2.0x).** Our
  Q8 MTP barely beats our own plain Q8 decode, because verify blocks do not
  share one weight pass: `matmul_q8` in `src/gpu/sycl_backend.cpp` sends 2-7
  rows to the per-token GEMV and 8+ rows through a whole-weight dequant to
  BF16 scratch. llama.cpp runs 2-80 columns on an int8 DPAS kernel over the
  quantised weight. A weight-stationary small-row Q8 kernel is the fix.
- llama.cpp `-sm tensor` works again on this box at HEAD (it hung at
  `571d0d540`), which is most of why its decode nearly doubled. Its all-reduce
  bounces through pinned host memory; its Gated DeltaNet scan is still
  sequential.
- irun's Qwen prefill still loops decode kernels per token.

**Update (same day).** The Q8 MTP gap is closed (OPTIMIZATIONS_PLAN 7.1c).
Verify blocks now run a weight-stationary MMVQ kernel, bitwise the T=1 kernel
per row, and every int8 dot compiles to hardware DP4A. `tools/compare4.py ours
--q8` on the same code prompt measures 65.6 / 74.1 / 81.5 / 82.3 tok/s at
k = 2 / 3 / 4 / 6, against 73.2 for llama.cpp. Acceptance is unchanged, and so
are plain Q8 prefill and decode.

## Not measured

- IAIS (`/home/muks/intel-arc-inference-server`, 1.5.4) was not run: it serves
  the 27B only from an int4 (W4A16) checkpoint, no BF16 or Q8, and needs
  compute runtime 26.40 (this box: 26.22.38646.4) and g++-16. Its published
  int4 figures, on a PCIe 3.0 box with its own prompts: 53.95 tok/s plain on
  two cards (33.49 on one), 138 (MTP) / 178 (DFlash drafter) tok/s on code,
  ~3,000 tok/s prefill at 4K.
- MTP is one prompt; treat those ratios as indicative. No sampled (temperature
  > 0) runs, no long-context rows, no Q8_K_XL file (the Q8 GGUF is pure Q8_0).
- llama.cpp ran `-ub 512`; this repo its default 1024-row chunk.

## Reproducing

```bash
tools/compare4.py ours            # this repo BF16: plain + MTP k=2,3,4,6
tools/compare4.py ours --q8
tools/compare4.py irun
tools/compare4.py llama           # layer/tensor, FA on/off, tensor + MTP
tools/compare4.py llama --q8
tools/compare4.py report
```

Results accumulate in `/tmp/compare4/results.json` (`COMPARE4_DIR`), with one
log per run beside it. Paths to the GGUFs, llama.cpp binaries and irun are
`COMPARE4_*` environment variables at the top of the script. It refuses to
start while another GPU job is running, and stops `llama-server` with SIGTERM
only. The llama.cpp binaries must be rebuilt together (`cmake --build
build-sycl-bench --target llama-server llama-bench`): a server left from an
older build links against mismatched libraries.
