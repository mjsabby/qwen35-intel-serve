# qwen35-f64-oracle

A self-contained C++ float64 CPU reference implementation ("oracle") of the
**Qwen3.5 / Qwen3.6 family** (`model_type: qwen3_5` / `qwen3_5_moe`, text
path), for refereeing other implementations by logit diffing — GPU ports,
faster CPU kernels, quantized runtimes.

Verified checkpoints: **Qwen3.5-0.8B** (dense, tied head), **Qwen3.6-27B**
(dense, untied), **Qwen3.6-35B-A3B** (MoE: 256 experts, top-8, shared expert).
Feature coverage: the hybrid 3:1 linear/full layer stack, **gated DeltaNet
linear attention** (causal conv4 + silu, l2-normed q/k, chunked delta rule,
per-head gated RMSNorm), full attention with per-head **sigmoid output gate**,
partial (0.25) interleaved-M-RoPE, zero-centered `(1+w)` RMSNorms, MoE routing
with sigmoid-gated shared expert, and the in-checkpoint **MTP ("NextN") draft
head** (`--mtp`, llama.cpp draft-mtp semantics — transformers ships none).
Preprocessing (tokenizer) stays in canonical HF tooling; the oracle consumes
token ids.

- **Pure IEEE f64 end to end.** BF16/F32 checkpoint weights are converted
  exactly (both ⊂ f64); every intermediate — norms, RoPE tables, attention
  softmax, the DeltaNet scan, activations — is computed in f64.
- **Bitwise deterministic, AVX-512-accelerated, libm-free.** The binary
  imports no math-library functions (`nm -D` shows none):
  `exp/log/log1p/pow/sin/cos/tanh` are fixed-constant FDLIBM-derived
  implementations in `src/fmath.hpp` built from exactly-rounded IEEE ops only
  (+,−,×,÷, hardware sqrt/fma), ≤1 ulp for exp/log/log1p/sin/cos (measured
  against glibc; `make fmath-test`). GEMM-class reductions (linear layers,
  attention scores, delta-rule matmuls) use a fixed **8-lane fma-blocked
  order** (`src/simd.hpp`) executed either with AVX-512 `vfmaddpd` or with
  scalar `std::fma` — the *same* abstract IEEE op sequence, so both paths are
  bitwise identical (`--kernels scalar` proves it); norm/softmax reductions
  keep their sequential order. Every reduction order is independent of thread
  count and ISA; compiled with `-ffp-contract=off`, no fast-math. Same inputs
  ⇒ same bits on **any** IEEE-754 platform, with or without AVX-512,
  independent of glibc/SLEEF versions.
- **No dependencies.** Local HuggingFace cache resolver, safetensors mmap
  reader and JSON parser are built in (~2 kLOC total). Weights stay mmapped in
  bf16 with exact AVX-512 bf16→f64 conversion on the fly; ~52 GB of page
  cache is enough for the 27B — no 210 GB f64 materialization. Warm-cache
  forward at T≈90 on a Ryzen 9 9950X: 0.29 s (0.8B), 5.9 s (27B), ~2 s
  (35B-A3B).
- **Verified against HF transformers** op for op — see `VERIFICATION.md` for
  the methodology and measured numbers, and `ARCHITECTURE.md` for the
  line-referenced spec of everything the model computes.

## Build

```sh
make          # g++ -std=c++20 -O3 -march=native -ffp-contract=off -fopenmp
```

## Run

```sh
# token ids in → logits out (f64 [T, V] row-major in logits.bin)
./qwen35-oracle --model Qwen/Qwen3.6-27B --ids 248045,846,198 --out out/run1

# resolve ids from a file; dump per-layer hidden states; pin threads
./qwen35-oracle --model Qwen/Qwen3.6-27B --ids out/ids.txt \
    --out out/run2 --dump-hidden --threads 32

# MTP drafting oracle: backbone prefill + N greedy draft steps via the
# in-checkpoint mtp.* head. Writes out/run3/mtp/{logits.bin [N,V], meta.json
# with draft_tokens} alongside the usual backbone dumps.
./qwen35-oracle --model Qwen/Qwen3.6-27B --ids out/ids.txt --out out/run3 \
    --mtp --draft 8

# BF16 execution semantics (the referee target for GPU/accelerator ports,
# which are bf16/f16-native): storage-dtype values at every point stock HF
# materializes a tensor, exact f64 arithmetic in between — verified BITWISE
# against a rounding-instrumented HF reference (logits and every hidden state,
# zero differing bytes). --attn flash skips the eager materialization of
# attention scores/probs (fused-kernel semantics). --dtype f16 uses the same
# machinery.
./qwen35-oracle --model Qwen/Qwen3.6-27B --ids out/ids.txt \
    --out out/run4 --dtype bf16

# cross-check: the sequential recurrent delta rule instead of HF's chunked
# form (algebraically identical; agrees at the f64 accumulation-order floor)
./qwen35-oracle --model Qwen/Qwen3.5-0.8B --ids out/ids.txt \
    --out out/run5 --gdn recurrent

# FAST bf16 engine (vdpbf16ps, f32 accumulate) — NOT the referee: a CANDIDATE
# implementation with the numerics class of a bf16 GPU port, judged against
# the oracle's own --dtype bf16 --attn flash contract via py/diff_lp.py.
# 27B prefill: 1.37 s (66.4 tok/s), mean 105 ulp vs the contract, argmax 91/91,
# bitwise-repeatable on a given machine. Dense checkpoints only (no MoE/MTP yet).
./qwen35-oracle --model Qwen/Qwen3.6-27B --ids out/ids.txt \
    --out out/run6 --exec bf16
```

`--model` accepts a snapshot directory or a repo id resolved through the local
HF cache (`$HF_HUB_CACHE` / `$HF_HOME/hub` / `~/.cache/huggingface/hub`,
`refs/<revision>` → `snapshots/<commit>`; `--revision` selects a branch or a
40-hex commit). The oracle never touches the network.

Tokenization is done once, outside the oracle (ids are the interface —
exactly what you want when refereeing):

```sh
/home/muks/torch/bin/python py/encode_prompt.py --model Qwen/Qwen3.6-27B \
    --prompt "Why is the sky blue?" --chat --out out/ids.txt
```

## Dump format

Each run writes into `--out`:

| file | contents |
|---|---|
| `logits.bin` | f64 `[T, vocab]` row-major |
| `meta.json` | ids, shapes, model path, mode |
| `hidden_XX.bin` | (with `--dump-hidden`) f64 `[T, hidden]`: `00` = embedding, `i+1` = output of decoder layer `i` (i < L−1), `L` = final-norm output — the same indexing HF's `output_hidden_states=True` produces, so layers align 1:1 |
| `mtp/logits.bin` | (with `--mtp`) f64 `[n_draft, vocab]` per-step draft logits + `mtp/meta.json` with `draft_tokens` |

## Refereeing another implementation

1. Encode the prompt once with `encode_prompt.py`; feed the same ids to both.
2. Have the candidate dump logits in the same trivial format (f64 `[T,V]` + meta).
3. `python py/diff_logits.py out/oracle out/candidate` → max/mean abs diff,
   relative diff, per-position argmax agreement, top-k overlap; with hidden
   dumps on both sides it also prints the per-layer divergence table, which
   localizes the first broken layer immediately.

Python tooling (uses the `/home/muks/torch` env):

| script | purpose |
|---|---|
| `py/ref_forward.py` | HF-transformers f64 forward: `--load full` (tiny/0.8B) or `--load streamed` (27B/35B, weights materialized layer-by-layer); `--pure` lifts HF's hard-coded f32 casts to f64; `--dtype bf16\|f16` runs stock torch in that dtype, or (with `--pure`) the rounding-instrumented reference the oracle's `--dtype` is gated against; `--mtp` runs the draft-head reference |
| `py/make_tiny.py` | tiny random qwen3_5 / qwen3_5_moe checkpoint (incl. mtp.* tensors) |
| `py/diff_logits.py` | compare two dump dirs |
| `py/diff_lp.py` | compare two low-precision dump dirs: ulp distances in the storage grid, argmax agreement |
| `py/encode_prompt.py` | prompt → token ids (chat template optional) |

## Numerics policy (what "oracle" means here)

Stock HF transformers, even when executed in f64, rounds several things
through float32 (hard-coded casts): RMSNorm internals, RoPE tables/trig, the
eager attention softmax, the **entire gated-DeltaNet scan**
(`torch_chunk_gated_delta_rule` casts q/k/v/β/g to f32), the `A_log`/`a`
casts in the decay computation, and the MoE router softmax. The oracle
deliberately computes all of these in f64 — it defines the model function at
maximum precision. Consequences:

- vs **patched HF-f64** (the casts lifted, everything else HF's own code):
  agreement at the f64 accumulation-order floor — this is the correctness
  gate (measured: ~1e-14 tiny, ~2.5e-13 on the 0.8B, ~5e-13 on the 35B).
- vs **stock HF-f64**: a measured ~4e-6-level gap fully attributable to those
  f32 quirks (dominated by the f32 DeltaNet scan).
- bf16/f16 production implementations sit orders of magnitude above both.

`--hf-f32-compat` additionally replicates stock HF's f32 sites (same cast
placement; the scan run in f32 arithmetic). Measured caveat, worth knowing
before reaching for it: it does **not** land closer to stock HF-f64 than the
pure oracle does — "stock f32 numerics" is a noise cloud set by torch's SLEEF
ulps and vectorized f32 reduction orders, which no independent implementation
reproduces bit-for-bit. Pure f64 remains the default and the verified
contract.

`--dtype bf16|f16` executes canonical low-precision storage semantics (see
ARCHITECTURE.md "Low-precision execution modes"): rounded exactly where a
stock `from_pretrained(dtype=bfloat16)` run materializes tensors, exact f64
arithmetic between those points (f32-forced regions round each op to f32).
Verified **bitwise** (logits and every per-layer hidden state, zero differing
bytes) against a rounding-instrumented HF reference on the tiny family and
Qwen3.5-0.8B; the measured gap to *stock* torch bf16 is the f32-scan /
accumulation floor that separates any two correct bf16 implementations
(VERIFICATION.md has the tables). Determinism and the libm-free property
carry over unchanged.

Scope: batch 1, prefill logits (+ greedy MTP drafting via `--mtp`); text path
(the vision tower is not implemented — `model.visual.*` is ignored exactly as
`Qwen3_5ForCausalLM` ignores it). Everything is implemented per the installed
transformers 5.13.0 source, in f64 (default), bf16 or f16 execution
semantics; the MTP head follows llama.cpp's draft-mtp (the production
consumer of the `mtp.*` tensors).
