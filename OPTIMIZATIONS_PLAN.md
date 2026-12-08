# `qwen-intel-serve` Optimization Plan & Validation Tracker

> **Target platform:** 2× Intel Arc Pro B70 (`bmg-g31`, 32 Xe2 cores / 256 XVEs, 31.89 GiB GDDR6 each, PCIe 5.0 x8 each) + AMD Ryzen 9 9950X (16C/32T AVX-512 BF16, 89 GiB DDR5), oneAPI 2026.0 / oneDNN 3.11.2 / UR Level-Zero V2.  
> **Primary flagship workload:** `Qwen/Qwen3.8-27B` **BF16** (64L: 48 GDN + 16 full attn, `H=5120`, `I=17408`, `Q=24`, `KV=4`, `hd=256`, `GDN kh=16/vh=48/d=128`, `vocab=248320`, in-checkpoint MTP) with **maximum context preserved & expanded (98K → 188K–262K)**.  
> **Baseline commit:** `06e3fe1` (`main`).

---

## 1. Executive Summary & Measured Baseline

### Hardware Roofline: Dual Arc Pro B70 vs Dual RTX 5090 (Raw & Handicapped)

`Qwen/Qwen3.8-27B` BF16 requires **48.71 GFLOP/token** (text GEMMs) and streams **51.25 GB/token** of active weights in decode.

| Metric | 2× Arc Pro B70 (Measured) | 2× RTX 5090 (Spec) | B70 / 5090 |
|---|---:|---:|---:|
| **BF16 Compute (FP32 accum)** | **304 TF/s sustained** (230W PL2) / **336 TF/s burst** | 419 TF/s | **0.73–0.80×** |
| **INT8 XMX (`s8×s8→bf16`)** | **602–632 TF/s** (`708 TOPS` raw ESIMD DPAS) | 838 TOPS | **0.75×** |
| **VRAM Bandwidth (cold GEMV)** | **1,176 GB/s** (`587.6 GB/s`/card) | 3,584 GB/s | **0.33× (3.05× handicap)** |
| **PCIe Interconnect (AM5)** | **24.8–27.9 GB/s/dir** (PCIe 5.0 x8) | 31.5 (x8) / 63 (x16) | **0.79× (desktop x8)** |
| **VRAM Capacity** | **63.78 GiB** | 64.0 GiB | **1.00×** |
| **Plain BF16 Decode Ceiling** | **22.95 tok/s** (22.06 measured zero-glue cap) | 69.9 tok/s (~58.5 @ 84% eff) | **Already 19.2 = 83.7% eff** |
| **BF16 Prefill Ceiling (`T=2K`)** | **~6,240–6,900 tok/s** (~4,900 realistic floor) | ~8,600 tok/s | **Currently 1,926 = ~31% eff** |

**Core conclusions from the 5-agent audit (`Opus 5.5`, `GPT 6.2 Astra`, `Fable 5.2`, `MAI Code 2`, `Gemini 4 Neon`):**

1. **Plain T=1 BF16 decode (`19.2 tok/s`) is already at handicapped dual-5090 parity** (83.7% of physical bandwidth). Published 150–260 tok/s 2×5090 runs use W4/NVFP4 + FP8 KV + MTP, not plain BF16.
2. **Speculative decode (`MTP`) has an immediate 3×–3.7× bit-exact win:** B70 GEMM latency is flat from **`T=1` to `T=32`** (`0.304 → 0.311 ms`, +2.3% for 32× tokens). Stock MTP throws this away on full T=1 rejection replays (`40.6 ms/round`), scalar C++ argmax (`0.66 ms/row`), and falling back to slow `gemm_attention` for `T≥2`. A scratch prototype already hit **55–71 tok/s bit-exact** on real coding/reasoning/edit prompts.
3. **Prefill (`1,926 tok/s` @ 2K; `932 tok/s` avg @ 98K) is at ~31% of compute roofline** because of four specific bottlenecks:
   - **Full-attention core** (`gemm_attention`): serial 12-head loop + materialized F32 score tables → collapses 97K chunk prefill to `553 tok/s` and pins ~768 MiB/card. **5D-GQA oneDNN Graph SDPA** is **4.8×–5.5× faster** and frees that VRAM.
   - **Cross-card all-reduce (`298.5 ms` = 27.4% of pp2048)**: synchronous F32 (`4 B/el`) pulls stall compute. Using **disjoint USM buffers + dedicated BCS copy queues (ordinal 1)** eliminates the L0 deadlock and achieves **97.8%–99.9% overlap** with XMX GEMMs (**1,948 → 2,264 tok/s** already verified live on 27B).
   - **Sequential GDN scan (`275.7 ms` = 25.3% of pp2048)**: `gdn_scan_cols` is token-sequential SIMT. **Chunked WY matrix-form GDN** hits **3.2×** right now (exact split-BF16 error `5.4e-6`) and projects **6×–8×** with block-16/XMX triangular inverse.
   - **oneDNN `set_deterministic(true)` on `f32`-dst GEMMs + unfused projections/elementwise**: costs **−26.5%** on plain `tag::ba` f32-dst GEMMs (`113 vs 146 TF/s`), recovered via `bf16` dst or `format_tag::any` prepack (+0.2% VRAM).
4. **Max context (`98K` auto) can reach `188K–210K` in pure BF16 and full `262,144` with BF16 weights:**
   - Stock already prewarms sealed at **`147,456`**.
   - The exact **`1.23 GiB` GPU-0 skew** is unsharded Vision (`0.854 GiB` weights + `0.357 GiB` 4096-patch scratch + `10 MiB` features). Text-only mode balances at `6.17 / 6.17 GiB` and already fits **`188,416` sealed**.
   - Pure BF16 KV at 262K needs `8.0 GiB/card` (exceeds ~6.1 GiB available after 25.05 GiB weights), so reaching **262,144** while keeping BF16 model quality requires either **FP8/Q8_0 KV cache** (`4.0–4.25 GiB/card`) OR **`BF12` 12-bit contiguous-exponent weights** (`−6.75 GiB/card` + `1.24×` decode).

### Baseline Attribution Snapshot (`Qwen/Qwen3.8-27B` BF16, 2× B70)

| Prefill Phase (`T=2048`, `chunk=1024`, ~1,052–1,091 ms) | Time | Share |
|---|---:|---:|
| MLP compute (excl. its all-reduce) | 325.1 ms | 29.8% |
| Cross-card all-reduce (128×: 146.1 attn/GDN + 152.4 MLP) | 298.5 ms | 27.4% |
| GDN scan (`prep + scan + out_norm`, 48L) | 275.7 ms | 25.3% |
| GDN + Attn projections | 192.1 ms | 17.6% |
| Full-attention core (16L; grows to **1,521 ms** per 2K chunk @ 64K!) | 53.7 ms | 4.9% |
| Final T=1 decode step (`ensure()` split-final-token) | 52.1 ms | 4.8% |
| GDN conv1d + silu | 25.5 ms | 2.3% |

| Plain Decode Phase (`T=1`, depth 512, 52.1 ms = 19.2 tok/s) | Time | Weight Roofline |
|---|---:|---:|
| MLP `gate\|up` + `down` GEMVs | 29.77 ms | 29.13 ms |
| GDN projections (`qkv\|z`, `β`, `α`, `out`) | 10.70 ms | 9.46 ms |
| Attn projections + norms/RoPE/cache/gate | 3.64 ms | 2.86 ms |
| Vocabulary LM head | 2.15 ms | 2.16 ms |
| RMSNorm + residual add | 1.89 ms | — |
| Cross-card all-reduce (128×) | 1.77 ms | — |
| Attention core (16L @ 512; grows to 10.25 ms @ 97K) | 1.26 ms | — |
| GDN scan + conv | 1.03 ms | — |
| SwiGLU, embed, logits D2H (0.11), Python (0.03) | 0.51 ms | — |

---

## 2. Verification Protocol & Status Legend

**Legend:**
- `[ ]` Planned — not started
- `[~]` In Progress — implemented / partially verified
- `[x]` **Validated & Landed** — passed correctness, seal, and benchmark gates (record measured delta inline)
- `[!]` **Invalidated / Rejected** — failed accuracy, stability, or speedup gate (record why inline)

**Mandatory gates for every landed GPU slice:**
1. **Build:** `source /opt/intel/oneapi/setvars.sh && cmake --build build-gpu --target qwen-gpu qwen-intel-serve -j1`
2. **CPU & host regression:** `ctest --test-dir build --output-on-failure && /home/muks/torch/bin/python tests/serve_tests.py`
3. **Strict allocation seal mode 2:** Prewarm + inference must pass with `--seal-allocs 2` (zero post-prewarm device allocations).
4. **Correctness:** Either bitwise-identical logits/tokens OR refereed against the float64 CPU oracle (`py/diff_gpu_oracle.py` on `0.8B`) plus 27B greedy token agreement & long-context needle retrieval (`tools/longctx.sh`).
5. **Determinism:** Rerun-vs-rerun bitwise identical.
6. **Clean GPU discipline:** Serialize GPU jobs, never `kill -9` a 2-GPU process, confirm no leftover `qwen-gpu`/`bench.py` processes before benchmarking.

---

## 3. Master Optimization Checklist

### Phase 1 — Speculative Decode (MTP) & Host Sampler Fixes *(Highest Immediate ROI: 19.2 → 55–71 tok/s bit-exact)*

- [x] **1.1 Fix `top_k=0, top_p<1` host sampler bottleneck (15.8 ms → <0.5 ms)**
  - **Target:** `serve/sampler.py:93-95`
  - **Change:** Avoid full 248,320-element stable argsort on CPU when `top_k=0` and `top_p<1` (use threshold / partial partition / device-side top-k candidate pre-filter).
  - **Gate:** Unit tests in `tests/serve_tests.py` + identical sampling distribution on fixed seeds.
  - **Result:** ✅ **16.7 → 0.62 ms/token (27×) on LLM-shaped logits, bitwise identical.** `_vocab_nucleus` SIMD-sorts only the *values* (0.4 ms), so the softmax normalizer is summed in the same descending order and every probability and the top-p cut are bit-identical; ids are recovered for just the kept prefix via one packed 64-bit `(value desc, id asc)` key sort (10× faster than a stable argsort, signed-zero ties preserved). 86 new checks in `tests/serve_tests.py` compare candidates, probabilities and seeded draws bitwise against the old full stable argsort (ties, masks, 20K-wide nuclei, the never-reaches-top_p fallback). A nucleus that is genuinely the whole vocabulary still costs ~17 ms (inherent).

- [x] **1.2 Pre-allocate `top2_f32` / add dedicated device-side argmax for draft & verify rows**
  - **Target:** `src/gpu/sycl_backend.cpp:8504`, `src/gpu/gpu_model.cpp:2196-2206`, `src/gpu/c_api.cpp:62,725`
  - **Change:** Replace scalar unvectorized C++ `argmax_row` (`662 µs/row`) and unnecessary full 1 MiB/row D2H copies with a pre-allocated (seal-safe!) 2-stage device argmax (`13–22 µs/row`, `44 µs` for 5 rows) for greedy MTP draft + verify; also SIMD-vectorize fallback host `argmax_row` for sampled paths.
  - **Expected:** **+10–13% MTP tok/s** (`0.24 ms/tok` plain), zero post-seal allocs.
  - **Result:** ✅ New `Backend::argmax_rows_f32`: one work-group per row reduces packed `(order-preserving value bits, ~index)` u64 keys with an unsigned max — order-independent (deterministic), first-max ties, NaN never wins, no atomics, no partials buffer; keys live in a buffer reserved at load (seal-safe). Every MTP draft step and every greedy verify row (`oracle_spec_draft_greedy`, `oracle_spec_round`, and `spec_stream` whenever the sampler is plain greedy with no grammar) now moves 8 B/row instead of 0.5 MiB/row. Host `argmax_row` vectorized (two `omp simd` passes). The 33-row × 248K host `work_logits` buffer is gone. Measured gain over the logit-row path is only **+1%** (e.g. 57.30 vs 56.58 tok/s) because drafts already take the device argmax on both paths; the prototype's +10–13% was relative to host-argmax drafts.

- [x] **1.3 Scan-only GDN rollback (`rs_replay`) in MTP instead of full T=1 replay**
  - **Target:** `src/gpu/c_api.cpp:136-152`, `src/gpu/gpu_model.h`, `src/gpu/gpu_model.cpp:1036-1080,1511-1821`
  - **Change:** During verify (`T=k+1`), capture per-layer GDN conv/scan inputs (`~21.6 MiB/card` preallocated in MTP mode). On partial rejection, restore the GDN snapshot and re-run only conv-shift + `gdn_scan_cols` over the committed prefix (**`1.45 ms`** vs **`52–270 ms`** full T=1 replay).
  - **Expected:** **+58% (k=4) to +95% (k=8)** on coding/reasoning/code-edit; eliminates the k≥5 and low-acceptance prose cliffs.
  - **Result:** ✅ Verify blocks write their pre-conv q|k|v, β and α rows straight into per-layer capture buffers (**15.6 MiB/card** on 27B, no extra copies); `GpuModel::rollback_verify(keep)` restores the snapshot and replays conv + scan over the kept rows. `forward_verify_sequential_f32` (the T=1 replay) is deleted. The post-rollback T=1 step is **bitwise equal** to the plain-decode reference on all 4 prompts (`tools/spec_exact.sh` "rollback ok"). Stock → now, real prompts: code 29.8 → **55.5**, reasoning 24.7 → **55.3**, code-edit 40.2 → **68.1**, prose 15.2 → **35.2** tok/s (k=6 vs stock k=4).

- [x] **1.4 Route verify-sized attention (`T=2..17`) through the exact ESIMD decode kernel (per-row loop first)**
  - **Target:** `src/gpu/sycl_backend.cpp:4473-4493`, `src/gpu/esimd_attn.cpp`
  - **Change:** Stop falling back to `gemm_attention` for small verify batches `T≤17`. Per-row ESIMD decode makes verify **bitwise identical to sequential T=1** (fixes stock MTP greedy divergence at token 33/80!) and cuts 97K verify `T=5` from **`174.3 → 101.8 ms`** (97K MTP `24.1 → 39.6 tok/s`).
  - **Gate:** 144/144 bitwise token match vs plain T=1 greedy on coding/reasoning/code-edit/prose at `k=4, 8`; sealed 98K MTP pass.
  - **Result:** ✅ `GpuModel::attention_decode_rows` runs every verify row (and the MTP commit's rows) through the T=1 decode kernel. **Gate passed:** 4 prompts × k∈{4,8} × 3 entry points (`spec_stream` device argmax, `SpecEngine.round`, host-sampled logit rows) = **144/144 tokens identical** to plain T=1 greedy, every verify row's logits **bitwise** equal to the T=1 logits, seal mode 2 armed; k-sweep 2..10 also 144/144 everywhere. **Sealed 98,304-context MTP** (0.89 / 2.12 GiB free) on a real **91,557-token** prompt: rows/rollback bitwise, 96/96 exact, **32.0 tok/s vs 16.0 plain** (stock: 24.1 at 100% synthetic acceptance).

- [x] **1.5 Audit & bound `dnnl_mm` primitive cache growth on dynamic `S` in attention**
  - **Target:** `src/gpu/sycl_backend.cpp:1301,1482,1563`
  - **Change:** Verify whether `gemm_attention` keys oneDNN primitives by unbounded growing context length `S`, leaking host/device memory over long sessions; eliminate via Phase 2 SDPA or bounded bucketed keys.
  - **Result:** ✅ **Confirmed leak:** both `gemm_attention` GEMMs keyed `dnnl_prims_` by `L = S0 + T` and nothing was ever evicted — measured **~40 KiB host RSS per primitive**, 2 per card per new depth (stock MTP: 4 per round ⇒ ~160 KiB/round; prefill remainder chunk sizes grow it too). Creation is cheap (**0.14–0.52 ms/pair**, first exec = warm exec, no lazy JIT). Fix: `dnnl_prims_` is now an **LRU capped at 1024** (~40 MiB); eviction first drains the owning card's queue so no queued kernel outlives its primitive; `ORACLE_GPU_DNNL_PRIM_CAP` overrides. Validated with cap 3 (evicting on every new depth): 700×248K all-position logits and 24 greedy decode steps **bitwise identical** to the uncapped cache on 2 cards. Verify/commit no longer create per-depth shapes at all (1.4).

- [x] **1.6 Retune default `--draft-k` (`4 → 6–8`) & benchmark MTP across real corpus + 35B-A3B / Q8**
  - **Target:** `serve/server.py`, `serve/spec.py`, `tools/bench.py`
  - **Change:** After 1.2–1.4 land, sweep `k=2..10` on coding, reasoning, code-edit, prose, and 98K context; verify whether 27B Q8 / 35B-A3B MTP also turn positive once replay overhead is gone.
  - **Expected:** **55–71 tok/s bit-exact** on shallow 27B BF16; **30–40 tok/s** at 97K.
  - **Result:** ✅ **Default `--draft-k` 4 → 6** (server, chat CLI, bench). 27B BF16 k-sweep (tok/s, 144 tokens, all bit-exact):

    | k | code | reasoning | code_edit | prose | mean |
    |---:|---:|---:|---:|---:|---:|
    | 2 | 43.8 | 41.3 | 45.5 | 35.7 | 41.6 |
    | 3 | 48.4 | 49.5 | 54.6 | **37.5** | 47.5 |
    | 4 | 51.1 | 51.0 | 62.3 | 36.5 | 50.2 |
    | **6** | 55.5 | **55.3** | 68.1 | 35.2 | **53.5** |
    | 8 | **57.3** | 53.4 | **69.4** | 31.8 | 53.0 |
    | 10 | 52.1 | 48.6 | 66.0 | 29.1 | 49.0 |

    Deep: **32.0 tok/s at 91.5K** (k=4, real acceptance 0.74; plain 16.0). **27B Q8 MTP now positive on high-acceptance text** (stock −27%): code 29.8 → 32.7 (k=2), code-edit 29.8 → 36.9 (k=4), prose −6% at best — its T<8 q8 GEMV cost grows with T, so Q8 stays plain by default (next lever: multi-row q8 verify GEMV). **35B-A3B: not measurable here** — the cached snapshot is `Qwen4-35B-A3B` (`qwen4_moe`, tiktoken tokenizer), which `src/config.cpp` does not load. Adaptive k would add ~2–6% (prose best at k=3, code-edit at k=8). `--mtp-exact` help text corrected: the default oneDNN verify is the bitwise one now.

- [x] **1.7 (found in review) Abandoned speculative round wedged follow-up turns** *(pre-existing, same transaction code)*
  - **Problem:** `spec_stream` yields tokens between verify and commit. A client disconnect there left the verify block in the caches; the next turn appended at the stale head and failed `"MTP prefill is not aligned with the backbone cache"` — permanently for that conversation (the error text bypasses the full-prefill retry). Reproduced on 0.8B.
  - **Fix:** `oracle_spec_reprefill` rewinds an uncommitted verify (`restore_snapshot`), `restore_snapshot` also drops speculative MTP rows, and `forward_logits_f32` discards a half-drafted chain — cheap (snapshot copy), no re-prefill.
  - **Result:** ✅ `tools/spec_exact.sh` "abandon" check: after an uncommitted verify **and** after a half-drafted Leviathan chain, the next turn's logits are **bitwise** those of a clean run (0.8B, 9B and 27B).
  - **Scope note on 1.4:** verify is bitwise vs T=1 decode where T=1 projections also run on oneDNN (hidden ≥ 4096 — verified on 27B and **9B**: rows/rollback/abandon bitwise, 96/96 exact; 9B MTP code 55 → 155 tok/s at k=6). 0.8B/2B keep their faster hand split-GEMV decode, so their verify rows agree only within the oneDNN band (stock MTP was not bitwise there either). Follow-up if wanted: route those projections through the hand tiled kernels in verify.

---

### Phase 2 — Long-Context Prefill & Free VRAM (`5D-GQA oneDNN Graph SDPA`) *(4.8×–5.5× Attention + −768 MiB/card)*

- [x] **2.1 Implement 5D-GQA oneDNN Graph FlashAttention-2 (`micro_sdpa`) for prefill**
  - **Target:** `src/gpu/sycl_backend.cpp:1372-1571`, `CMakeLists.txt` (link `dnnl_graph` / verify symbols in `libdnnl.so.3`)
  - **Change:** Map existing zero-copy `[T, 12, 256]` Q and `[S, 2, 256]` K/V buffers as 5D-GQA `[1, 2, 6, T, 256] × [1, 2, 1, S, 256]` into a single compiled oneDNN Graph SDPA partition. For chunked prefill at depth `S0 > 0`, split into unmasked prefix `[0, S0)` + causal suffix `[S0, S0+T)` with `SoftMax keep_stats=true` and fuse outputs in one small online-LSE merge kernel.
  - **Expected:**
    - `T=1024 @ S=1K`: `0.72 → 0.13 ms/L` (**5.5×**)
    - `T=1024 @ S=98K`: `70.1 → 13.6 ms/L` (**5.15×**)
    - `T=2048 @ S=64K` (16L): **`1,521 → 319 ms`** (**4.77×**, saves 1.20 s/chunk!)
    - 98K full ingest: `105 s → ~59 s` (`932 → ~1,670 tok/s`) from SDPA alone.
  - **Gate:** Max diff ≤ `2e-3` (1 BF16 ULP) vs f64 oracle; 4/4 needles recovered on 98K `tools/longctx.sh` under seal mode 2.
  - **Result:** ✅ `SyclBackend::graph_sdpa` runs every causal prefill chunk as one fused partition. The prefix/suffix split + LSE merge proved **unnecessary**: a bottom-right causal mask (`row + L − T ≥ col`, `GenIndex` ops with `L`/`T` as runtime host scalars) serves a chunk at any depth in one kernel. `libdnnl.so.3` already exports the graph API (no CMake change). Compiled partitions live in an LRU (1024, ~72 KiB host each); a new `(T, L)` compiles in 0.3–4 ms, a new kernel variant JITs once per machine (~0.3 s, then the driver's disk cache). **Zero allocator calls** at compile/execute (the graph allocator aborts under seal mode 2 if that ever changes); if the partition can't be built, `gemm_attention` remains (`ORACLE_GPU_NO_SDPA=1` is the A/B control). **Gates passed:**
    - Component vs f64 (27B per-card geometry, flat/peaky/spiky scores, depth 0–16K): max error **7.9e-3** (½ bf16 ulp at \|out\| 2–4 — the plan's absolute `2e-3` is below output rounding at that magnitude) vs **1.4e-2** for a host replay of the GEMM tier's quantization points; mean error lower in 7/7 cases, max in 6/7; rerun bitwise.
    - 0.8B all-position logits vs the f64 oracle (384 real tokens): mean \|d\| 0.02395 / 0.02382 at chunk 64 / 1024 vs 0.02379 / 0.02375 (GEMM tier), argmax 377/384 for both at chunk 64; reruns and the LRU-eviction path bitwise.
    - 27B, two cards, **sealed 98,307-token ingest: 107.7 s → 62.5 s (912.6 → 1,573.2 tok/s, 1.72×)** in one session; second-half chunks 729 → 1,497 tok/s (2.05×), the ~97K-deep chunk 559 → 1,394 tok/s (2.49×); **4/4 needles on both paths**; decode unchanged (16.30 vs 16.43 tok/s at 98K).
    - Standalone `T=1024 @ L=98K`: 15.5 ms/layer (79 TF/s useful) vs 70 ms; pp512/2048/8192 at max-seq 16K: **+1.5% / +2.7% / +5.1%** (attention is ~5% of a shallow prefill); README rows: pp512 1,605 → 1,648, pp2048 1,919 → 1,984, **pp65,536 1,183 → 1,809 tok/s (+53%)**, free at 64K +0.41 GiB/card.
    - MTP gate still PASSES bitwise (4 prompts × k∈{4,8} × 3 paths, 144/144); live API suite 65/65 on 27B MTP. The code prompt's greedy text now changes at an exact logit tie (generated token 88), so its MTP rate on the new text is 45.1 / 45.7 tok/s at k=4/8; the other prompts reproduce Phase 1 within 3%.
    - The retrieval probe itself needed a fix: Qwen3.8 asked as a raw completion often opens a think block, a near-tie that scored the GEMM tier 1/4 vs 4/4; `tools/longctx.py` now asks inside a non-thinking chat turn (`--raw-prompt` keeps the old form), where both score 4/4 with identical answers.

- [x] **2.2 Reclaim `gemm_attention` scratch reservations (`gsc_`, `gpr_`, `scores_scratch_`)**
  - **Target:** `src/gpu/sycl_backend.cpp:1459,6805-6831,8730-8792`
  - **Change:** Once 5D-GQA Graph SDPA handles prefill and ESIMD handles decode/verify, drop the `128 + 64 + 256 = 448 MiB` (up to `768 MiB`) per-card pre-reserved score/prob surfaces on Qwen paths (keep lazy fallback only if `--no-flash-prefill`).
  - **Expected:** **+448–768 MiB/card VRAM freed** (+14K–24K BF16 context tokens!).
  - **Result:** ✅ `reserve_attn_scratch` builds the widest SDPA partition at prewarm; when it builds, `gsc_`/`gpr_` (192 MiB/card) are not reserved, and a sealed backend falls back to the allocation-free streaming kernel (not `gemm_attention`) for any shape SDPA can't build. With the fast-prefill tier on, no `T > 1` chunk reaches `attn_core`'s global scores, so `scores_scratch_` is sized for the decode tiers (`heads × max_seq` f32: 8 MiB at 98K) instead of the 256-MiB ceiling; `--no-flash-prefill` keeps the old reservation. **Measured +0.40 GiB free per card at 98K** (1.60 / 2.83 → 2.00 / 3.23 GiB, ≈ +13K BF16 KV tokens); the same-session `ORACLE_GPU_NO_SDPA=1` run keeps the scores cut (1.84 / 3.07).

---

### Phase 3 — Dual-B70 Interconnect & Compute-Copy Overlap *(−147 ms to −280 ms on pp2048)*

- [~] **3.1 Fix `ORACLE_GPU_ALLREDUCE=bf16` selector bug & switch collectives to 4 strictly disjoint USM allocations + dedicated BCS copy queues (ordinal 1)**
  - **Target:** `src/gpu/sycl_backend.cpp:4846-4993`
  - **Change:**
    - Wire `bf16` selector at `:4923-4933`.
    - Create dedicated Level-Zero BCS copy-only command lists/queues (ordinal 1, index 0) per card, separate from the CCS compute/oneDNN queues.
    - Replace overlapping same-USM bidirectional P2P copies with 4 strictly disjoint USM allocations (`src0/1`, `rcv0/1`) and clean producer/copy fencing (never dual host-thread queue drains).
    - Keep stock low-latency path for `T=1` decode (`9.9 µs` warm); route prefill `T>1` through BCS.
  - **Expected:** Deadlock-free **exact F32 reduce-scatter + BF16 all-gather** (`1,051 → 987 ms`, bitwise stock) AND **BF16 partial exchange** (`1,051 → 927–939 ms`, 64/64 argmax match).
  - **Gate:** Stress test ≥50 consecutive 27B pp2048 iterations + `tools/longctx.sh` with zero hangs/resets; f64 oracle check on BF16 mode.
  - **Result:** 🟡 **Partly validated; both modes stay opt-in (default unchanged).**
    - **Root cause of the deterministic scatter hang found and fixed:** the all-gather pulled each card's reduced half straight out of the peer's *output* buffer while that card's own gather copy wrote the other half of the same buffer — one allocation read by one card and written by the other at once. It hung every 27B pp2048 and 0.8B at `--chunk 5120` (GuC job timeout → GT reset). The reduced half now goes to a separate send region of `comm_`; both repros pass and the result is **bitwise identical** to the full-width exchange (0.8B W=2 all-position logits).
    - The old standalone reproducer (`tools/repro_scatter_stall.cpp`, lazy command-list flush) **no longer stalls at all** on the current V2 adapter — it was never the engine's trigger.
    - **Measured 27B:** scatter pp512/pp2048 **1,648 → 1,741 / 1,984 → 2,137 tok/s (+5.6% / +7.7%)**; it is opt-in because one 27B run in size-selected mode (scatter ≥ 1 MiB, full-width decode) still hit a **GT reset** whose first timed-out job was the kernel driver's own (`guc_id=0`, "not started") — unexplained, not reproducible on 0.8B (6000-token scatter prefill + 400 decodes).
    - **`bf16` wired** (send buffer separate from receive, same fix): pp512/pp2048 **1,817 / 2,241 tok/s (+10.3% / +13.0%)**, hang-free in its runs, but against the f64 oracle (0.8B W=2) max \|d\| **0.503 vs 0.343** and mean +3.9% → opt-in only (BF16 quality is the contract).
    - **Not done:** dedicated BCS copy queues; the ≥50-iteration stress gate (stopped after the reset). Next lead: rerun with copy offload disabled (`UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1`) to test whether the driver's copy-engine jobs are what starve.

- [x] **3.2 Implement 2-Tile / 2-Microbatch Async TP Overlap (BCS P2P copy concurrent with CCS XMX GEMM)**
  - **Target:** `src/gpu/gpu_model.cpp:1665-1667,1741-1749,1808-1812`, `src/gpu/sycl_backend.cpp`
  - **Change:** Split row-parallel output projections (and optionally full `T=2048` into 2×`T=1024` microbatches so activations fit inside B70's measured `24 MiB @ 3,597 GB/s` L2 cache!) into disjoint halves A/B: while BCS pulls tile A over PCIe, CCS executes tile B's oneDNN GEMM (97.8%–99.9% overlap proven!). Support both bitwise-exact F32 and direct-BF16 GEMM dst modes.
  - **Expected:** Live 27B pp2048 **`1,051 → ~905 ms` (row-tile overlap, already verified)** and up to **`~770–800 ms` (−250–280 ms)** with full 2-microbatch pipelining. Decode untouched (`52.1 ms`).
  - **Gate:** Bitwise parity between overlapped and serial tiled schedules; f64 oracle check if BF16 dst enabled.
  - **Result:** ✅ **Validated. 27B pp2048 2,122 → 2,595 tok/s (965 → 789 ms, −176 ms, +22%); sealed ingests 98K 58.1 → 49.6 s (+17%) and 188K 129.6 → 113.3 s (+14%); same-session A/Bs. Decode and MTP unchanged and bitwise.**
    - **What shipped.**
      - Two-card prefill chunks of ≥ 256 rows run as two row microbatches through every layer.
      - `allreduce_round_begin`/`end` split the full-width f32 exchange. Each half's pull runs on a per-card copy queue while the compute queues run the other half; `end` applies the same fused add and bf16 round.
      - Per layer the order is A mixer, B mixer, A MLP, B MLP. The layer body became row-range `mixer_rows`/`mlp_rows` over row-offset scratch views.
      - Verify blocks, MoE, probes and the opt-in `scatter`/`bf16` exchanges keep whole chunks. `ORACLE_GPU_MICROBATCH=0` is the control.
    - **27B, same session** (`--no-vision`, tok/s; 188K is a sealed 187,803-token ingest without needles):

      | | microbatch off | split attention core | whole attention core |
      |---|---:|---:|---:|
      | pp512 | 1,786 | 1,860 | 1,842 |
      | pp1024 | 2,017 | 2,449 | 2,427 |
      | pp2048 | 2,122 | **2,595** | 2,579 |
      | 188K ingest | 129.6 s | 125.6 s | **113.3 s** |
      | 188K per-chunk, first → second half | 1,720 → 1,258 | 1,891 → 1,224 | 2,059 → 1,387 |

    - **The attention core runs whole from 4K depth.** Splitting everything first regressed chunks past ~120K (−1.6% to −3.6% per chunk). The SDPA probe showed why: a 512-row launch costs **31–34% more per row** than a 1024-row launch at every depth from 16K to 188K, while 1024-row halves of a 2048-row chunk cost the same as the whole (±1%). So from `ORACLE_GPU_MICROBATCH_ATTN_DEPTH` (4096) an attention layer runs per-half projections, one core over the whole chunk, then per-half gate and out-projection. Below 4K the split core is ~1% faster. The SDPA core is row-invariant, so the two schedules are bitwise identical.
    - **Numerics.** Half-height GEMMs round differently, like any change of chunk size, so the result is not bitwise against whole-chunk prefill: 27B final logits max |d| 0.30, same argmax. Against the f64 oracle (0.8B, two cards, 384 positions) microbatched prefill scores mean 0.02427 / max 0.345 / argmax 378, and whole chunks 0.02416 / 0.343 / 379.
    - **Gates passed:**
      - 50× pp2048 stress at 2,608.6 tok/s: no hang and no xe/GuC reset (kernel log read with `sudo dmesg`).
      - Sealed 98K and 188K ingests: 4/4 needles each.
      - `spec_exact` bitwise: shallow, 91.5K and 147K deep.
      - `scatter` and `bf16` outputs bitwise unchanged; reruns bitwise.
    - **Review fixes before landing:**
      - Prewarm sizes whole chunks taller than a half (non-default `--chunk` or threshold).
      - Grow-only scratch drains the queue before freeing.
      - A one-row half no longer takes the fused decode q|gate path.
      - `begin` refuses to reallocate the staging buffer under an in-flight pull.
    - **Versus the estimate.** It recovered −176 ms of the projected −250–280 ms. Not all of the exchange hides: at half height the GEMMs are a little slower, and the attention layers' staged core leaves part of two pulls exposed.

---

### Phase 4 — Chunked Matrix-Form (WY) Gated DeltaNet Prefill *(3.2×–7× GDN Prefill: 276 ms → 35–85 ms)*

- [~] **4.1 Quick win on sequential `gdn_scan_cols`: hoist gate math + `SG=16, CPW=8`**
  - **Target:** `src/gpu/sycl_backend.cpp:5813-5942`
  - **Change:** Hoist `beta`/`decay` `exp`/`softplus` transcendentals out of the 4096-lane inner loop into `gdn_prep_qk` (or per-head buffer) and run SIMD16 (`CPW=8`) under auto-large-GRF.
  - **Expected:** **−25% sequential scan** (`202 → 151 ms` @ T=2K; T=1 decode `−22%` per scan). Useful both immediately and as the `T<32` / decode kernel.
  - **Gate:** f64 oracle check on 0.8B; chunk-invariance test; rerun determinism.
  - **Result:** 🟡 **Hoist landed, SG=16 not yet.** `gdn_prep_qk` (already launched, so no extra launch per layer) now writes `[β | decay]` per (token, value head) into a small staging buffer and the scan loads them, instead of evaluating sigmoid + softplus + 3 exp in every lane of every column. Same expressions → **bitwise identical**: 9B all-position logits at 1 and 2 cards (2 value heads per key head) and 27B final logits after a 2048-token prefill (3 per key head) vs a baseline worktree build. **Same-session 27B A/B: pp512 1,661 → 1,781 (+7.2%), pp2048 1,991 → 2,123 tok/s (+6.6%)**; decode unchanged (19.22). The SG=16/CPW=8 variant changes the reduction order (not bitwise) and is still to be measured.

- [~] **4.2 Implement Chunked WY-Form Gated DeltaNet Prefill (`C=32` split-BF16 or `C=64` XMX)**
  - **Target:** `src/gpu/sycl_backend.cpp`, `src/gpu/gpu_model.cpp` (pre-allocated ~64–100 MiB scratch)
  - **Change:** Port the chunkwise WY matrix-form delta rule (modeled on `llama.cpp` CUDA `gated-delta-net-mma.cu` / `vllm` FLA + Opus/Neon B70 prototypes):
    - Use **3-term hi/lo split-BF16 XMX** (Opus: `5.4e-6` output / `6.0e-6` state error vs f64 — avoids plain BF16's `3.3e-3` state drift into decode!) OR fp32-accumulated XMX with block-16 triangular inverse.
    - Fuse conv + L2-norm + gate prep where clean; keep persistent inter-chunk recurrence kernel to avoid 18 µs/launch oneDNN overhead.
    - Preserve `ORACLE_GPU_GDN_TIER` selector so tier 2 stays available for A/B & correctness refereeing.
  - **Expected:** 48L GDN prefill @ T=2048: **`276 ms → ~75–85 ms` (v1, 3.25×)** → **`~35–45 ms` (v2 w/ block-16 inv, ~6–7×)**.
  - **Gate:** Max state & output error ≤ `1e-5` vs f64 reference; 0.8B oracle diff; 27B 98K retrieval pass under seal mode 2.
  - **Result:** 🟡 **v1 validated and on by default: 1.6× on the GDN kernels in-engine, 27B pp2048 +5.0%, sealed 98K ingest +3.5%. Short of the estimate, because the baseline scan was cheaper than measured in isolation. v2 levers are open.**
    - **What shipped.** Calls of ≥ 64 rows run their whole 32-row chunks through three kernels, ported from the Opus prototype with C=32 and 3-pass split-BF16:
      - `gdn_chunk_prep` (parallel): gates, the triangular inverse, W, U, P, Kt;
      - `gdn_chunk_state` (sequential over chunks): Δ and the state;
      - `gdn_chunk_out` (parallel): the outputs.
      - The state stays in the column tier's column-major layout, so the `T mod 32` tail, decode and verify continue on the sequential scan, and MTP stays bitwise.
      - Calls run in pieces of ≤ 512 rows. Scratch is ~54 MiB/card on 27B; the planner now counts it and no plan moves (188,416 / 147,456 / 155,648).
      - `ORACLE_GPU_GDN_CHUNK=0` is the control.
    - **Accuracy** (`qwen-gdn-test`: engine kernels vs an f64 scan on 27B / 9B / 0.8B head shapes):
      - state rel-RMS **4.1–4.9e-6**, against 1.5–2.4e-6 for the sequential f32 scan;
      - the bf16 output is indistinguishable (2.86e-3 both, which is rounding);
      - reruns are bitwise identical, and so is splitting a call at any 32-row multiple.
      - 0.8B all-position logits vs the f64 oracle are on par: mean 0.024258 vs 0.024267 sequential, argmax 378/384 both. Max |d| is 0.457 vs 0.345, but per-position errors are symmetric (17 positions worse / 15 better by > 0.05) with no chunk-offset pattern. On a 300-token prompt that exercises the tail, argmax is 297/300 vs 294.
    - **Speed** (same session, interleaved):

      | | sequential | chunked | change |
      |---|---:|---:|---:|
      | 27B two cards, pp512 / pp1024 / pp2048 | 1,853 / 2,450 / 2,603 | 1,905 / 2,558 / 2,732 | +2.8% / +4.4% / +5.0% |
      | 27B whole chunks (microbatching off), pp2048 | 2,109–2,120 | 2,249–2,259 | +6.6% |
      | 27B sealed 98K ingest, 4/4 needles both | 49.2 s | 47.5 s | +3.5% |
      | 9B one card, pp2048 | 5,392 | 5,698 | +5.7% |
      | 0.8B one card, pp2048 | 25,669 | 27,760 | +8.1% |
      | 9B two cards, pp2048 | 8,115 | 8,078 | −0.45% (neutral) |

      pp64–pp256 are unchanged and decode is unaffected.
    - **Why it is short of the estimate.** Device-side profiling tags inside a real 27B prefill put a 1024-row layer call at **1.58 ms sequential and 0.97 ms chunked** (prep 0.33, state 0.43, output 0.21). The prototype measured the sequential scan at 1.9–2.3 ms in isolation, so the true baseline was cheaper; the chunked kernels run ~12% slower in the power-limited engine than alone. Compile flags are not the cause: the prototype built with the engine's `-ffp-model=precise -ffp-contract=off` times the same.
    - **v2 levers, not done:**
      - `gdn_chunk_state` is latency-bound: ~13.5 µs per 32-row chunk for under 1 µs of DPAS work, on 96 work-groups, and only half its subgroups work on Δ. Prefetching the next chunk's W/Kt/U and splitting Δ's reduction across all subgroups target ~0.43 → ~0.25 ms.
      - In `gdn_chunk_prep`, a block-16 DPAS triangular inverse replaces the 32-lane forward substitution.
      - Together they are worth an estimated −30 to −45 ms per pp2048.
    - **Review fix:** a latent cross-subgroup race in `gdn_chunk_prep` (decays read before a work-group barrier, inherited from the prototype) is fixed. The fixed build is bitwise identical (27B logits after 2,050 tokens, 0.8B all-position logits).

---

### Phase 5 — Max Context Expansion: Crown Jewel (`98K → 188K–210K` Pure BF16 → `262,144` Full Window)

- [x] **5.1 Add `--no-vision` / text-only engine mode (+1.22 GiB on GPU 0 → 188K+ pure BF16)**
  - **Target:** `src/gpu/gpu_model.cpp:293-296,975-981`, `src/gpu/vision_model.cpp:80-148`, `serve/engine.py:46-116`, `serve/server.py`
  - **Change:** Add an explicit `load_vision=False` / `--no-vision` toggle (and/or lazy/host-offloaded vision weights) so text-only deployments do not load 0.854 GiB vision weights + 0.357 GiB patch scratch + 10 MiB feature buffer onto card 0. Reject media cleanly with capability error when disabled.
  - **Expected:** Balances GPU 0/1 perfectly (`6.17 / 6.17 GiB` @ 4K) and immediately raises sealed pure-BF16 max context from **`147,456 → 188,416` tokens** (+40K tokens!).
  - **Gate:** Sealed prewarm + `tools/longctx.sh` retrieval test at ≥180K tokens.
  - **Result:** ✅ `GpuModel(..., load_vision)` + a trailing `vision` argument on `oracle_open`/`oracle_spec_open`; `--no-vision` on server/chat/bench/longctx/`qwen-gpu`. **MTP engines never load the tower** (media is refused with speculative decoding anyway), a free +1.24 GiB on card 0 for MTP serving. Measured at 98,304: free **2.11 / 3.34 → 3.35 / 3.35 GiB** (the tower costs exactly 1.24 GiB on card 0); text logits bitwise unchanged. **Gate passed at 188,416 (auto plan): sealed real ingest of 187,803 tokens in 137.3 s (1,368 tok/s), 4/4 needles (~38K–150K), decode 14.40 tok/s at 188K, 0.57 / 0.57 GiB free.** Media now gets a clean HTTP 400 ("vision tower is not loaded (--no-vision)"), streaming or not, checked before the generator starts.

- [x] **5.2 Reclaim wasted static VRAM & fix `auto_max_seq` planner**
  - **Target:** `src/gpu/gpu_model.h:183`, `src/gpu/gpu_model.cpp:833-1000`, `serve/chatlib.py:90-153`
  - **Change:**
    - Delete dead `red2_f32` (`20 MiB/card`, allocated at `gpu_model.cpp:922`, never referenced).
    - Allocate GDN snapshot buffers (`73.4 MiB/card`) **only** when MTP/rollback is enabled.
    - Store RoPE tables in BF16 or compute on-the-fly (`~32 MiB/card` at 262K).
    - Update `serve/chatlib.py` `auto_max_seq` to account for `--no-vision`, SDPA scratch savings, and KV precision instead of hardcoded 0.75 GiB skew / 320 MiB chunk fudge factors.
  - **Expected:** Combined with Phase 2.2 SDPA scratch reclamation, reaches **`~205K–210K` pure BF16** (text-only) or **`~165K–170K`** with vision!
  - **Result:** ✅ `red2_f32` deleted; GDN snapshots MTP-only (plain serving never rolls back part of a prompt — a diverging prefix re-prefills); together +0.09 GiB/card. RoPE-in-BF16 deferred (~1K tokens). **Planner rewritten for BF16**: reads the checkpoint's text / vision / MTP tensor bytes from the safetensors headers, plans each card (vision + patch scratch on card 0 only when loaded, MTP only with MTP), calibrated on 27B (static = text/2 + chunk scratch + 0.15 GiB; vision +0.38 GiB scratch; MTP +0.22 GiB), 0.5 GiB reserve, 8K steps; Q8 keeps its old calibration. **27B BF16 auto contexts: 98,304 → 147,456 (vision), → 188,416 (text-only), MTP 81,920 → 155,648** — every one validated sealed: vision 146,853-token real ingest 4/4 needles (0.60 / 1.83 GiB free), text-only as in 5.1, MTP bitwise == plain greedy on a 147,360-token prompt (25.6 vs 14.7 tok/s, 0.68 / 0.68 GiB free). Over a long run ~60 MiB of free memory goes to the driver with the seal held (compiled attention partitions), inside the reserve. The serve tests pin the three plans. *(Plan's 205K–210K estimate assumed more reclaimable memory than exists; 188,416 is the measured text-only ceiling with a 0.5 GiB reserve.)*

- [ ] **5.3 Implement KV-cache-only quantization (`--kv-cache fp8` / `q8_0`) while keeping 100% BF16 weights**
  - **Target:** `src/gpu/gpu_model.cpp:833-877`, `src/gpu/esimd_attn.cpp`, `src/gpu/sycl_backend.cpp`
  - **Change:** Quantize ONLY the 16 full-attention layers' K/V cache (per-head or per-block FP8 E4M3 = `16,384 B/tok/card` or Q8_0 = `17,408 B/tok/card` vs `32,768 B/tok/card` BF16). Keep all model weights, GDN states, and GEMMs 100% BF16/F32. Update ESIMD decode & SDPA prefill paths to read quantized KV (which also cuts 98K–262K decode KV bandwidth in half!).
  - **Expected:** Shrinks 262,144 KV from **`8.0 → 4.0 GiB/card`**, unlocking the **full 262,144 native context window on 2× B70 WITH vision AND MTP** (and boosting deep-context decode speed!).
  - **Gate:** Perplexity / logit drift vs BF16 KV on 0.8B & 27B; full **262,144-token** sealed ingest + 4/4 needle retrieval via `tools/longctx.sh`.
  - **Result:** _TBD_

---

### Phase 6 — Compiler, oneDNN, Vectorization & Plain Decode Polish *(+10–20% Prefill & Plain Decode 19.2 → 20.0–20.6 tok/s)*

- [ ] **6.1 Fix IGC AOT flags & `volatile double` scratch spills**
  - **Target:** `CMakeLists.txt:57-63`, `src/gpu/sycl_backend.cpp:95-106`
  - **Change:**
    - Add `-options -ze-intel-enable-auto-large-GRF-mode` to `GPU_AOT_LINK` (eliminates `fused_attention`'s 1,216 B spill and WY-GDN spills with zero occupancy regression on `gdn_scan_cols`).
    - Remove conflicting `-ffp-model=precise` alongside `-ffp-contract=off`.
    - Replace `volatile double` barriers in `cr_div_f32`/`cr_rn_f32` (causing 256–512 B/thread GDDR6 private-stack allocations in 9 kernels) with register-only IEEE rounding intrinsics / `fma` control verified against `fmath-test`.
  - **Gate:** Inspect ZEBin `.ze_info` (verify zero unexpected spills/private_size), pass `fmath-test` + f64 oracle.
  - **Result:** _TBD_

- [!] **6.2 Recover oneDNN `det=1` f32-dst penalty (`−26.5%`) & enable SwiGLU post-op fusion**
  - **Target:** `src/gpu/sycl_backend.cpp:1294-1335`, `src/gpu/gpu_model.cpp`
  - **Change:**
    - Use `bf16` dst where downstream consumes BF16 (`145.7 vs 113.4 TF/s`, `+28.5%` with `det=1` intact) and/or pre-pack BF16 weights with `format_tag::any` (`149.0 TF/s`, `+31.3%` with `det=1` intact, only `+0.2%` VRAM!). Verify T=1 GEMV speed isn't hurt by `format_tag::any` (benchmark both T=1 and T=1024!).
    - Fuse `eltwise_swish + binary_mul` (SwiGLU) as a oneDNN post-op on MLP up/gate prefill (`1.311 ms` fused vs `1.398 ms` bare GEMM + eliminates 64L `swiglu` launch = `−17 ms` & `6.8 GB` DRAM traffic).
  - **Gate:** Verify T=1 decode does not regress; rerun determinism + f64 oracle check.
  - **Result:** ❌ **Invalidated by measurement: ≤~3% of pp2048 available, not worth the risk.**
    - **Where prefill goes now.** Attribution by subtraction (`ORACLE_GPU_PROBE`, 27B pp2048, 964 ms, cards overlap so shares sum past 100%):
      - dense MLP 446 ms (46%);
      - cross-card reduction **309 ms (32%)**;
      - GDN scan 197 ms (20%);
      - GDN projections 159 ms (16%);
      - attention projections 58 ms (6%);
      - GDN conv 53 ms (6%);
      - attention core 16 ms (2%).
    - **The matmuls are already near peak.** In-engine, every prefill GEMM runs at **108–141 TF/s per card** (`ONEDNN_VERBOSE=profile_exec`; MLP gate/up 140, down f32 137, GDN qkv/z 108–113), against a ~150 TF/s power-limited sustained peak. The "f32-dst penalty" does not appear: the down projection with f32 dst runs at 137 TF/s. The MLP's 446 ms is ~265 ms of GEMMs; the rest is cross-card waiting.
    - **Fused T>1 projections** (engine descriptors, random weights, same-window A/B): GDN qkv|z −0.10 to −0.12 ms per layer-chunk (~−11 ms per pp2048), MLP gate|up −0.01 to −0.04 ms (~−3 ms); batched gate|up is no better. The fusions need row strides threaded through the conv and all three scan tiers.
    - **Pre-packed weights** (`format_tag::any`, alternating A/B, M=1024): GDN qkv +13.9%, z +8.5%, attention k/v +54% (tiny GEMMs), MLP gate +2.8%, down +2.9%, out-projections +1%, so ~−18 ms per pp2048. At M=1 and M=9 (decode, verify) it is neutral except the f32-dst projections, which get *slower* (MLP down −8.7%, GDN out −3 to −5%); packing only the non-regressing shapes leaves ~1.6% and needs MTP row-invariance re-proven on the new layout.
    - **Next.** The cross-card reduction is the prefill lever (3.2), then the GDN scan (4.2).

- [ ] **6.3 Fuse small projections for prefill & decode (`β|α` into `qkv|z`, `k,v` into `q|gate`)**
  - **Target:** `src/gpu/gpu_model.cpp`, weight loader in `src/gpu/gpu_model.cpp`
  - **Change:** Pack `q|gate|k|v` (`N=7168`) and `qkv|z|β|α` into contiguous weight tensors at load time so both prefill (one GEMM instead of 4; `0.565 vs 0.718 ms`, saves ~19 ms/2K) and T=1 decode (eliminates ~8.5 µs per tiny `β`/`α`/`k`/`v` GEMV, saves **~1.0 ms/tok**) execute in single calls.
  - **Expected:** **−19 ms** on pp2048, **−1.0 ms/tok** on plain T=1 decode (`19.2 → ~19.6 tok/s`).
  - **Result:** _TBD_

- [ ] **6.4 Vectorize elementwise & norm kernels (`float4`/`bfloat16x8`, SIMD16) + fuse decode glue**
  - **Target:** `src/gpu/sycl_backend.cpp:1854-1890` and elementwise kernels
  - **Change:**
    - Vectorize `add_bf16`, `round_to_bf16`, `swiglu`, `rmsnorm` (`uint4` + SIMD16 `sg_reduce`), and `gdn_out_norm` (1 SIMD16 sg/row, zero SLM/barriers) → `~400 → ~540 GB/s` (**−37 ms** @ pp2048).
    - Fuse T=1 decode `reduce + round + residual + RMSNorm` into 2 subgroup kernels (**−0.52 ms/tok** measured), fuse GDN conv+shift (`~−0.2 ms/tok`), and fuse attn q/k-norm+RoPE+scale+cache write (`~−0.2 ms/tok`).
  - **Expected:** Plain T=1 decode reaches **~20.0–20.4 tok/s** (`52.1 → ~49–50 ms/tok`); pp2048 saves another **~37 ms**.
  - **Gate:** Re-referee RMSNorm summation order against f64 oracle (`py/diff_gpu_oracle.py`).
  - **Result:** _TBD_

---

### Phase 7 — Advanced & Out-of-the-Box Breakthroughs *(Pushing Past Dual-5090 Plain BF16)*

- [x] **7.1 Multi-query ESIMD decode-attention kernel (`T=2..17` queries sharing 1 K/V pass)**
  - **Target:** `src/gpu/esimd_attn.cpp`
  - **Change:** Generalize the exact Qwen GQA4/GQA6 ESIMD decode kernel so all `T` verify rows (and `mtp_commit_rows`) share **one** K/V scan per KV head instead of looping per row.
  - **Expected:** Cuts 97K verify `T=5..9` from **`101.8–142.7 ms → ~65–70 ms`** and MTP commit `8.9 → ~2.5 ms` → **54–68 tok/s speculative decode even at 98K context!**
  - **Result:** ✅ **Target reached with 7.1b; this step alone got ~⅓ of the gain.** `Backend::attention_rows` batches up to 8 decode rows per launch through new `qwen_gqa_scores_rows` / `qwen_gqa_pv_rows` kernels plus a per-(row, head) combine. These remain the `ORACLE_QWEN_XMX=0` fallback. Each work-group runs the single-row kernels' exact per-row arithmetic for every row in turn, so each K/V tile comes from DRAM once per block. Launches never mix split sizes; `ORACLE_GPU_ATTN_ROWS=1` is the per-row A/B control.
    - **Gates (all bitwise):** `qwen-esimd-test` 8/8 multi-row cases with 0 differing floats (GQA4/6, 1–9 rows, all chunk/lane templates). `spec_exact`: 27B and 9B shallow (4 prompts × k=4,8 × 3 entry points, 144/144); 9B on a 32,742-token prompt crossing the 32,768 chunk switch (k=4,6,8); 27B at 91,557 and 147,360 tokens (k=4,6,8). Live API `--mtp` 65/65.
    - **27B speculative decode, same build, per-row → batched:** at 91,557 tokens k=4 **34.0 → 39.1**, k=6 **33.1 → 39.6**, k=8 **32.9 → 39.1 tok/s** (+15–19%; plain 16.1). At 147,360 tokens (sealed 155,648) k=4 **25.6 → 30.8** (+20%), k=6 **33.5 tok/s** (plain 14.7).
    - **Memory:** the 8-row scratch is reserved exactly at prewarm, only with MTP: 0.68 → 0.62 GiB free per card at 155,648. The planner now counts it per token, and the MTP plan stays **155,648**.
    - **Seal fix (pre-existing, found in review):** plain GQA4 engines (0.8B/2B/9B) need the most decode partials just below the 32K/64K PV-chunk switches, not at `max_seq`. A sealed plain 9B at `--max-seq 65536` aborted at its first decode after a 32,000-token prompt. Prewarm now reserves the tier's bound: 9B decodes at 32K and 65K without aborting, and plain 27B is unchanged (pp2048 2,110, decode 19.2 tok/s, 0.57/0.57 GiB at 188,416).
    - **Kernel microbench** (`tools/attn_rows_bench.cpp`, 27B card, 91.5K keys): 8 rows **4.00 → 2.76 ms** (1.45×); 5 rows 2.51 → 1.81 ms. **Finding:** K/V traffic is no longer the limit. Each phase still costs ~0.17 ms *per row* (scores: per-key horizontal reductions; PV: probabilities re-read once per 16-dim slice) against a ~0.15 ms DRAM floor for the whole block. The plan's 65–70 ms verify needs **7.1b**.

- [x] **7.1b XMX (DPAS) exact decode attention shared by `T=1` and verify rows**
  - **Target:** `src/gpu/esimd_attn.cpp`, `src/gpu/sycl_backend.cpp`
  - **Change:** Q·Kᵀ and P·V as DPAS tiles. Query rows (G=6 padded to 8 for T=1; R·G for verify) form the M dimension, so each row's accumulation order is independent of how many rows share the launch. That keeps MTP bitwise while T=1 changes once; re-qualify it against the f64 component oracle. K loads transposed into VNNI B tiles. P·V uses bf16 hi+lo probability splits if bf16-rounded probabilities miss the oracle band.
  - **Expected:** verify attention near the K/V DRAM floor (~0.3–0.5 ms per layer and card at 91.5K for 8 rows, vs 2.76 ms) → **~50–57 tok/s at 91.5K** (k=4–8), and plain decode at depth +4–7% (attention 0.50 → ~0.33 ms per layer at 91.5K).
  - **Result:** ✅ **Landed as the default Qwen decode attention (T=1 and verify), MTP bitwise, deep speculative decode +30–43%.**
    - **Kernel.** `esimd::qwen_xmx_attn`: one fused kernel per (KV head, key split, ≤32 query rows) with eight threads. Per 128-key tile it does Q·Kᵀ on DPAS (transposed 2-D K loads give the VNNI operand), a per-row online softmax (one thread per row, fixed reductions), and P·V on DPAS. Each f32 probability enters P·V as **three** bf16 terms; two terms were 4–10× the ESIMD tier's error on near-uniform attention.
    - **Schedule and fallback.** Splits are 512/1024/2048 keys below 32K/64K/beyond (swept 2K–188K, both geometries). Partials use the existing combine. Above 32 query rows the block runs as row groups, adjacent in the launch so the groups share K/V through L2. `ORACLE_QWEN_XMX=0` restores the ESIMD kernels.
    - **Kernel bench** (27B card, `tools/attn_rows_bench.cpp`), ESIMD → XMX:
      - 91.5K: T=1 **0.498 → 0.322 ms** (95% of the 0.308 ms DRAM floor), 5 rows **1.79 → 0.41 ms**, 8 rows **2.73 → 0.52 ms**.
      - 147K: T=1 **0.792 → 0.516 ms**, 8 rows **4.41 → 0.85 ms**.
    - **Accuracy.** Against the f64 component oracle the output error is 1.0e-8 to 3.8e-7 (gate 2e-5), on par with or below the ESIMD kernels on the same inputs (1.1e-8 to 7.7e-7). Rows vs T=1 are bitwise in 6/6 cases.
    - **Model-level gates.** `spec_exact` passes bitwise:
      - 27B and 9B shallow;
      - 9B across the 32K split change;
      - 27B at 91,557 and 147,360 tokens.

      A sealed 188K real ingest recovers 4/4 needles, with free VRAM unchanged.
    - **27B speculative decode, same session** (ESIMD batched → XMX, 91,557 tokens): k=4 **38.7 → 50.2**, k=6 **39.5 → 56.4**, k=8 **39.1 → 55.9 tok/s**. Plain decode 16.0 → 16.8. k=8 is the equal-acceptance comparison (0.57 both), +43%. The XMX run's greedy text differs once, and it accepts more at k=4/6 (0.78/0.67 vs 0.74/0.62). At 147,360 tokens (sealed 155,648), batched ESIMD → XMX: k=4 **30.8 → 49.4**, k=6 **33.5 → 54.0**, k=8 **29.1 → 50.8 tok/s**; plain **14.7 → 16.1**; free VRAM after prewarm 0.62 → 0.67 GiB per card. MTP is now **3.4× plain decode at a 147K context**.
    - **Plain decode at depth** (sealed 188,416, same session, ESIMD → XMX): 8K 18.77 → **19.20**, 64K 17.37 → **17.62**, 98K 16.30 → **17.38**, 131K 15.62 → **16.92**, 188K 14.43 → **16.01 tok/s** (+11%).
    - **Memory.** Only partials are reserved (no per-row probabilities), so free VRAM is +0.04 GiB per card at 98K MTP. The planner's MTP term shrinks accordingly; the 27B MTP plan stays 155,648.

- [x] **7.1c Q8 speculative verify: weight-stationary MMVQ rows on hardware DP4A** *(added 2026-12-08 from [docs/comparison-2026-12-08.md](docs/comparison-2026-12-08.md))*
  - **Why.** The four-engine comparison found Q8 + MTP 2× behind llama.cpp (36.2 vs 73.2 tok/s on a code prompt): our Q8 MTP barely beat plain Q8 decode, and got slower with k.
    - Q8 runs MMVQ by default, so a 2–7-row verify block took the per-(row, output) GEMV, reading the weights once per row.
    - 8–16 rows dequantized whole weight matrices to BF16 scratch, which was both slow and not bitwise.
  - **Change.**
    - `q8_gemv_rows`: one subgroup per output streams the weight row once and applies each int8 32-block to all 2–16 rows. Per row it keeps the T = 1 kernel's lane block order, exact integer dot, f32 FMA chain and subgroup sum, so every row is bitwise the T = 1 result.
    - `dot4_i8` spells every int8 dot as `vec<int>.as<vec<int8,4>>().convert<int>()`, the form IGC lowers to hardware DP4A; it is used by the T = 1 GEMV, the verify kernel and the MoE expert GEMV. A probe measured 4,766 G dots/s, against 892 for the old shift-and-mask spelling and 1,056 for `dot_acc`. Integer, so bitwise-neutral.
    - Prewarm reserves Q8 activation quantization for 16 rows.
  - **Result:** ✅ **Q8 MTP (code prompt, 192 tokens, `tools/compare4.py ours --q8`) k = 2 / 3 / 4 / 6: 36.1 / 34.4 / 33.6 / 29.1 → 65.6 / 74.1 / 81.5 / 82.3 tok/s: k = 3–6 run at 1.01–1.12× llama.cpp's 73.2, and k = 2 at 0.90×. Acceptance identical, and plain pp / decode / VRAM unchanged.**
    - **Microbenchmark** (27B per card), cost of 5 / 9 verify rows relative to T = 1: gate|up 1.48× / 2.31× → **0.97× / 1.15×**; down 1.85× / 2.92× → **1.15× / 1.44×**.
    - **Gates:**
      - `spec_exact --q8` bitwise on 27B (k = 2 / 4 / 6 / 8, every prompt and path), 9B and 0.8B.
      - All 48 acceptance / exact fingerprints are identical across the DP4A respelling.
      - Live API Q8, plain and MTP, 65/65 each.
    - **`spec_exact --q8` 27B, k = 6:** code 97.4, code edit 100.5, reasoning 79.1, prose 51.0 tok/s, against 30.8 plain.
    - **Not exercised:** a real MoE checkpoint. The cached 35B-A3B is the unsupported `qwen4_moe`, so the MoE expert GEMV's respelling is covered only by exactness of integer arithmetic.

- [ ] **7.2 Frequency-ranked, context-augmented shortlist draft LM head (`~32K` rows)**
  - **Target:** `src/gpu/gpu_model.cpp`, `serve/spec.py`
  - **Change:** Build a frequency-ranked top-32K vocabulary subset (augmented with prompt tokens) for the MTP draft step only (`+168 MiB/card`, verify still uses full 248K head so output remains **100% lossless**). *(Do NOT use raw ID prefix `<65536` — already measured at −14% acceptance.)*
  - **Expected:** Cuts draft step `3.3 → ~1.4 ms` → **+15–25% MTP throughput** (`~80–90 tok/s` shallow code; `~64–68 tok/s` at 98K).
  - **Result:** _TBD_

- [ ] **7.3 Ryzen 9 9950X Prompt-Lookup (N-gram / Suffix) + Tree-MTP (`T=16–32` plateau)**
  - **Target:** `serve/spec.py`, `src/gpu/gpu_model.cpp`
  - **Change:**
    - Host-only 4-gram/suffix-tree matcher on 9950X (measured `0.53 ms` build / `5 ns` lookup on 98K tokens) proposes free drafts ahead of MTP (**+8–14%** on code-edit, huge on copy/refactor workloads).
    - Tree/comb verification (`T=16–32` nodes filling B70's +2.3% flat GEMM plateau) with tree-aware attention mask, RoPE, conv, and GDN scan; optional sliding 4K–8K MTP KV cache (`~128 MiB`) to keep MTP tiny at 262K.
  - **Expected:** **80–100+ tok/s lossless BF16 decode** on code/edit/agentic workloads.
  - **Result:** _TBD_

- [ ] **7.4 Experiment: `BF12` (12-bit Contiguous-Exponent BF16) Weight Storage & Custom GEMV**
  - **Target:** Experimental weight tier (`--bf12`), `src/gpu/sycl_backend.cpp`
  - **Change:** Real `Qwen3.8-27B` BF16 exponents have only `2.55 bits` of entropy. Pack weights on load as `1 B` sign+mantissa + `0.5 B` 4-bit exponent offset (`e4 = exp - (E_max - 14)`, 5 ALU ops, zero LUT/Huffman; measured **99.89–99.96% bit-exact**, `relL2 = 5.4e-6..2.7e-5`).
  - **Expected:** Measured **`1.24×` faster cold GEMV than oneDNN BF16** (`0.243 vs 0.301 ms` → `734 GB/s` effective → **~24 tok/s plain decode**) AND frees **`6.75 GiB/card`** (fits **full 262,144 pure-BF16 KV + vision + MTP** without quantizing KV!).
  - **Gate:** Full f64 oracle + 27B perplexity/MMLU/needle check; measure prefill dequant-to-XMX overhead so prefill does not regress.
  - **Result:** _TBD_

- [ ] **7.5 Experiment: On-the-Fly BF16→INT8 (`s8×s8→bf16`) XMX Prefill Tier (`T≥2048`)**
  - **Target:** Experimental prefill tier (`ORACLE_GPU_PREFILL_INT8=1`), `src/gpu/sycl_backend.cpp`
  - **Change:** Keep BF16 weights on disk/VRAM (zero permanent VRAM cost); dynamically quantize activations (`0.053 ms`) and weights (`0.254 ms`, amortized across 2×2048 chunks) into scratch and run oneDNN `s8×s8→bf16` at **`301–316 TF/s`/card (`~625 TF/s` dual-card)**!
  - **Expected:** **1.4×–1.9× faster prefill GEMMs** (`pp2048` into the **5,500–7,000 tok/s** range, rivaling dual RTX 5090!).
  - **Gate:** Strict quality gate — measure exact logit diff, perplexity, MTP acceptance, and 98K needle accuracy on real `Qwen3.8-27B` activations (prototype measured `0.9990–0.9994` cosine sim on shard-1 with 1% 8× outliers; must confirm multi-layer accumulation across 64 layers!).
  - **Result:** _TBD_

- [ ] **7.6 Experiment: Zero-Copy PCIe 5.0 DDR5 KV Spill (Ryzen 9950X 89 GiB RAM)**
  - **Target:** Optional ultra-long-context / multi-session KV tier
  - **Change:** Leverage measured **`28.69 GB/s`/card (`57.4 GB/s` dual-card)** direct GPU-kernel reads from pinned Host USM (`float4`) to spill cold KV pages beyond VRAM capacity without blocking H2D copies.
  - **Result:** _TBD_

---

## 4. Already Invalidated / Dead Ends *(Do Not Re-Investigate)*

Recorded from direct B70 benchmarks during this investigation so future sessions skip them:

- [!] **Simultaneous bidirectional peer-pointer kernel reads** — Confirmed hardware/driver `DEVICE_LOST` at `≥0.16 MiB` (standalone reproducer; one-way peer reads work, bidirectional does not).
- [!] **Dual host-thread queue drains for `scatter` all-reduce** — Triggered GuC timeout + GT0 GPU reset (`DEVICE_LOST` on `08:00.0`). Use single-thread producer/BCS copy fencing instead.
- [!] **SYCL Command Graph (`command_graph`) replay for T=1 decode** — Works on B70, but saves only **`0.19 ms/tok` (0.4%)** because host submission (`8.5 ms`) is already 100% hidden inside the `52 ms` token and trivial kernels cost only `1.29 µs`. Legacy L0 adapter graph replay is slower.
- [!] **Padding decode 10/20 KiB P2P copies to 64 KiB** — The 4.7–5.9 ms anomaly was cold first-touch allocation/init only; warm steady-state 10/20 KiB pulls are **`8.5–9.9 µs`**.
- [!] **Blanket `-ze-opt-large-register-file`** — Regresses `gdn_scan_cols` by **−48%** (`4.206 → 6.221 ms`) by halving threads/XVE (`8→4`). Use **`-ze-intel-enable-auto-large-GRF-mode`** instead.
- [!] **FP8 (`f8_e4m3`/`f8_e5m2`) compute GEMMs on Xe2** — Software-emulated on B70 (`73.9 / 87.8 TF/s`, ~2× slower than BF16). *(Weight-only `bf16×f8` works at full BF16 XMX speed and 1.93× decode BW, and FP8 KV cache works.)*
- [!] **oneDNN `accum_mode::f16` / `relaxed`** — `f16` falls back to `ocl:ref:any` (`0.14 TF/s`); `relaxed`/`any` gave zero speedup (`134.8 TF/s`).
- [!] **Pipeline Parallelism (`PP=2`, 32L/32L split)** — Measured live on 27B: best microbatch (`512`) saved only 71 ms on pp2048 (`981 ms`) while crippling decode from **`52.1 → 95.4 ms/tok`** (`10.5 tok/s`).
- [!] **Replicating full-attention layers across both cards** — Measured live on 27B: regressed BOTH prefill (`1,051 → 1,101 ms`) and decode (`52.1 → 55.2 ms`).
- [!] **Fusing MLP `gate` + `up` into one wide GEMM at prefill `T=2048`** — Measured slower (`2.646 ms` vs `2 × 1.252 = 2.504 ms`). Keep separate (and fuse SwiGLU post-op instead).
- [!] **Separate 0.8B draft model (`classic_spec.py`) at 98K context** — Needs ~2.9 GiB (won't fit alongside 27B at 98K) and its T=1 step (`3.57 ms`) is slower than the in-checkpoint MTP step (`3.31 ms`).
- [!] **Naive low-ID prefix (`<65,536`) shortlist draft head** — Token ID is not frequency-ranked; acceptance dropped `−14%` (net `−3%` to `−5%` slower). Must use a true frequency-ranked shortlist.
- [!] **Plain BF16 (non-split) WY-GDN recurrence** — Introduces `3.3e-3` state error that propagates into decode. Use 3-term hi/lo split-BF16 (`5.4e-6`) or FP32-accumulated recurrence.

---

## 5. Target Milestone Scorecard (`Qwen/Qwen3.8-27B` BF16, 2× Arc Pro B70)

Update **Actual** as phases are checked off:

| Metric | Baseline (`06e3fe1`) | Pure-BF16 Target (Phases 1–6) | Stretch Target (+Phase 7) | Actual (Validated) |
|---|---:|---:|---:|---:|
| **Prefill `T=2048`** | `1,926 tok/s` (`1.06 s`) | **`3,800–4,400 tok/s`** | **`5,500–7,000 tok/s`** (INT8 XMX) | `2,741 tok/s` (Ph 3.2 microbatched prefill hides the cross-card exchange, same-session whole-chunk control `2,122`; Ph 4.2 chunked GDN, same-session sequential-scan control `2,603`; Ph 2 SDPA + Ph 4.1 gate hoist before them). `T=65,536`: `1,183 → 1,809` (Ph 2) `→ 2,308` (Ph 3.2) `→ 2,419 tok/s` (Ph 4.2). Opt-in byte-saving exchanges (`scatter`, `bf16`) were measured before Ph 4.1 and now run whole chunks |
| **Prefill `98K` real ingest** | `932 tok/s` (`105 s`) | **`2,500–2,900 tok/s`** (`34–39 s`) | **`3,500+ tok/s`** (`<28 s`) | **`2,063 tok/s` (`47.5 s`), sealed, 4/4 needles (Ph 2 + 3.2 + 4.2; same session: sequential GDN `49.2 s`, whole-chunk `58.1 s`). `188K` text-only: `112.2 s` with 4/4 needles (whole-chunk `129.6 s`)** |
| **Plain `T=1` decode (`512`/`2K`)** | `19.2 tok/s` (`52.1 ms`) | **`20.0–20.6 tok/s`** | **`~24 tok/s`** (`BF12`) | `19.57 / 19.56 tok/s` (7.1b XMX decode attention); at depth `17.51` @ 64K, `17.38` @ 98K, `16.01` @ 188K (ESIMD: `16.96` / `16.30` / `14.43`) |
| **Speculative decode (code/edit, shallow)** | `33–40 tok/s` (divergent) | **`55–71 tok/s` (bit-exact)** | **`80–100+ tok/s`** (shortlist+tree) | **`55.5` code / `55.3` reasoning / `68.1` edit / `35.2` prose, bit-exact (k=6, Ph 1)** |
| **Speculative decode (`98K` context)** | `24.1 tok/s` (synth) | **`35–40 tok/s`** (Ph 1) | **`55–68 tok/s`** (7.1+7.2) | **`56.4 tok/s` @ 91.5K real prompt (k=6; `50.2` k=4, `55.9` k=8), bit-exact (Ph 1 + 7.1b XMX decode attention); `54.0 tok/s` @ 147K sealed 155,648 (3.4× plain)** |
| **Max Context (2× 32 GiB, sealed)** | `98K` auto (`147K` max) | **`188K–210K` pure BF16** | **`262,144`** (FP8 KV or `BF12`) | **auto `188,416` text-only / `147,456` with vision / `155,648` MTP — all pure BF16, sealed real-ingest validated (Ph 2.2 + 5.1 + 5.2)** |
