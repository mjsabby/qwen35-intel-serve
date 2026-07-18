# exec-bf16 vs llama.cpp bf16 — function-level exclusive-time comparison

Qwen3.6-27B, pp91, same machine (9950X). llama.cpp: build-cpu @ 1d1d9a9ed,
t=16, 71.1 t/s under perf. Ours: --exec bf16, ~1.42 s ≈ 64 t/s. Flat
(exclusive) perf profiles, grouped by category:

| category | llama.cpp | qwen35-oracle --exec bf16 |
|---|---|---|
| bf16 GEMM kernel | 69.4% — tinyBLAS `gemm_bloc<4,6>` 52.6% + `<4,5>` 16.8% | 68.2% — `bdot_tile<5,5>` |
| OpenMP barrier/spin | ~11% (libgomp 8.8% + kernel 2.2%) | ~12% (libgomp 9.1% + 2.7%) |
| DeltaNet scan | 2.3% (`ggml_compute_forward_gated_delta_net`) | 3.3% (`gdn_head_chunked<float>`) |
| activation conversion | 2.2% (`ggml_cpu_fp32_to_bf16`) | ~1% (packs fused into norm/gate loops) |
| small-matmul vec_dot | 3.5% (`ggml_vec_dot_bf16`) | 3.1% (`gemm_b_multi` wrapper) |
| norms/swiglu/rope/misc | ~4% (incl. fused `rms_norm_mul`) | ~5% (incl. fmath::exp 1.7%) |

The profiles are near-isomorphic. Within the same ~68-69% GEMM share, their
kernel retires ~9% more FLOP/s (≈5.2 vs ≈4.75 TF/s) — the whole remaining
throughput gap lives INSIDE the inner loop, not in call structure.

## Hypothesis ledger (each tested)

- **REPACK=1**: does not apply — `ggml-cpu/repack.cpp` repacks
  F32-activation quantized types (Q4_0/Q8_0/K-quants/IQ4_NL/MXFP4) only; no
  bf16 path. Their BF16 mul_mat reads plain row-major weights like ours.
- **SMT**: our exec-bf16 measured t=16 1.42 s / t=32 1.45 s (wash; t=24
  worse). llama-bench also flat-or-worse at t=32. Not the gap.
- **(Pre)allocation**: already addressed on our side (hoisted per-layer
  buffers, thread-local scratch, fused packs); llama.cpp pays a comparable
  2.2% in `fp32_to_bf16`. Not the gap.
- **Barrier/orchestration**: 11% vs 12% — parity after our gemm_b_multi
  round. The next structural step on our side (one parallel region per
  layer) would chase the last ~1-2 points, not 9.
- **Software prefetch** (w rows, +512B, T0): measured **~50% SLOWER**
  (2.2 s vs 1.44 s, same-regime A/B) — the 5×5 loop's load ports are already
  saturated; extra prefetch µops serialize the loop. Reverted.
- **Tile shape**: swept 6×4/8×3/4×6/4×7/3×8 — 5×5 best (4×6 statistically
  tied). Amusingly, tinyBLAS itself uses 4×6 + 4×5 (dual column sizes cover
  n=91 without a remainder path; our single-column remainder costs ~1%).

## Conclusion

The residual ~9% is inner-loop code generation quality in the same
(vdpbf16ps, ~4-6-column register tile) design space — retirement-level
tuning, not architecture. Candidate micro-steps if parity ever matters:
dual-column-size tiling (6+5) to erase the remainder, k-unroll×2 scheduling,
asm-level tuning against tinyBLAS's generated loop. Measurement hygiene
note: 51 GB GGUF + 52 GB HF weights cannot both stay in 89 GB of RAM — any
cross-engine A/B must re-converge the page cache first (refault transients
of 5-11 s were observed).
