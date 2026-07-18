# llama.cpp CPU benchmark setup — Qwen3.6-27B (vs f64 oracle)

Date: 2026-07-18. Host: AMD Ryzen 9 9950X (16C/32T, Zen5 AVX-512 + avx512_bf16), 89GB RAM.

## Build
- Repo: /home/muks/llama.cpp (fork w/ qwen35 + MTP), master @ 1d1d9a9ed, build 9968, GCC 15.2.0
- Build dir: /home/muks/llama.cpp/build-cpu (existing build/ and build-sycl*/ untouched)
- Configure: `cmake -B /home/muks/llama.cpp/build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_SYCL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_OPENCL=OFF /home/muks/llama.cpp`
- Build: `cmake --build /home/muks/llama.cpp/build-cpu --target llama-bench llama-cli llama-completion -j 32`
- system_info: `n_threads = 32/32 | CPU : SSE3=1 SSSE3=1 AVX=1 AVX_VNNI=1 AVX2=1 F16C=1 FMA=1 BMI2=1 AVX512=1 AVX512_VBMI=1 AVX512_VNNI=1 AVX512_BF16=1 LLAMAFILE=1 OPENMP=1 REPACK=1`

## Models (all arch=qwen35, 866 tensors, 64 layers + blk.64 nextn/MTP head; no conversion needed — GGUFs already on disk)
- /home/muks/models/qwen3.6-mtp/Qwen3.6-27B-BF16.gguf        — BF16 (ftype 32), 54,657,733,600 B (50.89 GiB) — precision-matched
- /home/muks/models/qwen3.6-mtp/Qwen3.6-27B-UD-Q8_K_XL.gguf  — Q8_K_XL (ftype 7, shows as Q8_0), 35,776,484,480 B (33.31 GiB) — practical
- /home/muks/models/Qwen3.5-2B-BF16.gguf                     — sanity model, 3,897,388,192 B (3.62 GiB)

## Smoke test (llama-completion; new llama-cli is an interactive UI — old --no-cnv flag is now -no-cnv, and single-shot use needs llama-completion or -st)
`build-cpu/bin/llama-completion -m <gguf> -p "Why is the sky blue?" -n 8 -t 32` -> all three models emit coherent "The sky appears blue"

## llama-bench results (pp91 = oracle's 91-token prefill; -r 3; page cache pre-warmed with `cat <gguf> >/dev/null` in same lock)
| model                          |       size |     params | backend | threads |  test |            t/s |
| ------------------------------ | ---------: | ---------: | ------- | ------: | ----: | -------------: |
| qwen35 2B BF16                 |   3.62 GiB |     1.94 B | CPU     |      16 |  pp91 |  804.26 ± 1.95 |
| qwen35 2B BF16                 |   3.62 GiB |     1.94 B | CPU     |      16 |  tg32 |   15.87 ± 0.04 |
| qwen35 2B BF16                 |   3.62 GiB |     1.94 B | CPU     |      32 |  pp91 | 709.62 ± 54.20 |
| qwen35 2B BF16                 |   3.62 GiB |     1.94 B | CPU     |      32 |  tg32 |   14.74 ± 0.24 |
| qwen35 27B Q8_0                |  33.31 GiB |    27.32 B | CPU     |      16 |  pp91 |   43.39 ± 0.10 |
| qwen35 27B Q8_0                |  33.31 GiB |    27.32 B | CPU     |      16 |  tg32 |    1.85 ± 0.00 |
| qwen35 27B Q8_0                |  33.31 GiB |    27.32 B | CPU     |      32 |  pp91 |   41.15 ± 1.08 |
| qwen35 27B Q8_0                |  33.31 GiB |    27.32 B | CPU     |      32 |  tg32 |    1.71 ± 0.03 |
| qwen35 27B BF16                |  50.89 GiB |    27.32 B | CPU     |      16 |  pp91 |   70.52 ± 0.13 |
| qwen35 27B BF16                |  50.89 GiB |    27.32 B | CPU     |      16 |  tg32 |    1.20 ± 0.00 |
| qwen35 27B BF16                |  50.89 GiB |    27.32 B | CPU     |      32 |  pp91 |   70.60 ± 3.41 |
| qwen35 27B BF16                |  50.89 GiB |    27.32 B | CPU     |      32 |  tg32 |    1.10 ± 0.01 |

build: 1d1d9a9ed (9968)

## Reproduce
```
cat <gguf> >/dev/null   # warm page cache
/home/muks/llama.cpp/build-cpu/bin/llama-bench -m <gguf> -p 91 -n 32 -t 16,32 -r 3
```

## Notes
- Best thread count is 16 (physical cores) for every test; SMT (t=32) is neutral-to-slightly-worse.
- Prefill: BF16 (70.5 t/s) beats Q8 (43.4 t/s) — avx512_bf16 GEMM outruns the Q8 dequant path; decode is
  bandwidth-bound so smaller Q8 wins (1.85 vs 1.20 t/s).
- Oracle comparison (warm 91-tok prefill 5.9 s = 15.4 t/s): llama.cpp BF16 pp91 = 70.5 t/s (4.6x oracle);
  Q8 pp91 = 43.4 t/s (2.8x). Decode has no oracle counterpart measured here.
