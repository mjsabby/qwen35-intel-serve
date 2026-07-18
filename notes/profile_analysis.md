# Qwen3.6-27B f64 oracle — profile analysis (9950X, warm forward ~6.15-6.33 s under perf, ~4.8e12 FLOP ≈ 830 GF/s avg)

## Symbol breakdown (perf record -F300 -g fp, 57395 samples, self%)
| symbol | self% |
|---|---|
| qwen35::gemm_rows<5,5> (dot8_tile_avx512<5,5> fully inlined) | 72.96 |
| libgomp (barrier/spin, DSO total; top PCs 10.09+5.28) | 15.87 |
| st::to_f64 (bf16->f64 row conversion; inside gemm regions) | 5.64 |
| gdn_head_chunked<double> | 1.18 |
| __memset_avx512 0.86 / fmath::exp 0.40 / gdn+rmsnorm omp 0.46 | 1.72 |
| [unknown]≈kernel 2.16 / libc 1.00 (memset overlap) | ~2.6 |

## Hottest instructions in the 38-instr inner loop (94.2% of kernel; % of kernel)
x = 5 token streams (zmm5/4/3/2/0), w = 5 wbuf rows reloaded via zmm1
```
3.94 vmovupd zmm3,[rsi+rax]   x[2] load     3.05 vfmadd231pd zmm8,zmm1,zmm4
3.57 vmovupd zmm5,[rax]       x[0] load     2.98 cmp [rbp-0x7f8],rax  <- spilled loop bound
3.40 vfmadd231pd zmm28,zmm1,zmm5            2.94 vmovupd zmm0,[r14+rax]  x[4] load
3.10 vfmadd231pd zmm29,zmm1,zmm3            2.93 vfmadd231pd zmm27,zmm1,zmm4
3.10 vfmadd231pd zmm7,zmm1,zmm3             2.90 vfmadd231pd zmm21,zmm1,zmm5
3.10 vmovupd zmm4,[rdi+rax]   x[1] load     2.89 vfmadd231pd zmm14,zmm1,zmm2
```
Class sums: 25 FMAs 61.0% | 5 x-loads 16.4% | 5 w-loads 11.0% | add/cmp-mem/jne 5.9%.
Per-instr: x-load 3.28 > FMA 2.44 > w-load 2.20 — uniform smear = saturated backend, no single stall point.

## Counters (whole warm run; run C ratios only — its wall was disturbed by outside load)
| counter | value | derived |
|---|---|---|
| cycles / instructions | 860.8e9 / 550.7e9 | IPC 0.64/thread (~1.28/core, SMT2); ex_ret_ops 547.9e9 ~ 1 op/instr |
| de_no_dispatch_per_slot.backend_stalls | 4.37e12 | 63.4% of 8-wide dispatch slots backend-stalled |
| stalled-cycles-frontend | 19.1e9 | 2.2% — frontend irrelevant |
| L1-dcache-loads / misses | 335.5e9 / 133.8e9 | 39.9% miss; = predicted 10 lines/iter x 12.25e9 iters |
| ls_any_fills_from_sys L2 / L3ccx / DRAM | 119.7e9 / 15.1e9 / 0.50e9 | 88.6% / 11.2% / 0.4% of L1 fills |
| ls_dmnd_fills_from_sys L2 / L3 / DRAM | 91.9e9 / 10.2e9 / 0.33e9 | L1 HW prefetch covers only ~23% of fills |
| dTLB-loads / misses | 2.31e9 / 242.7e6 | ~0.5% of cycles in walks (4K pages) — minor |

## (a) What binds the kernel
L1 demand-fill from L2. All 10 loads/iter touch a fresh 64B line: w rows sit in L2 (wbuf 200-680 KB > 48 KB L1d)
and the x panel (3.7-12.7 MB > 1 MB L2) is successfully staged into L2 by the L2 HW prefetcher — hence 89% of
fills source from L2, only 11% L3, 0.4% DRAM: NOT L3/DRAM-bound, NOT conversion-DRAM-bound. Not FMA-bound either:
gemm-local ~1.06 TF/s = ~54% of the 1.97 TF/s FMA-port peak at the measured 3.85 GHz core clock. Zero-stall pacing
needs 20 fills/25 core-cyc = ~51 B/cyc L2->L1 per core (plus wbuf stores + L3->L2 prefetch on the same interface),
near the 64 B/cyc limit; 77% of fills are demand misses (20 streams/core swamp the L1 prefetcher), so ~14-cyc L2
latency is exposed on 10 loads/iter -> 63% backend-stall slots, kernel runs at ~55% of FMA pace.

## (b) Amdahl budget (share of CPU samples)
gemm region = gemm_rows 73.0% + to_f64 5.6% = 78.6%. NOT gemm ~21.4%: libgomp fork/barrier spin 15.9%,
gdn_head_chunked+gdn/rmsnorm/exp ~2.4%, memset 0.9%, kernel+misc ~2.2%. Infinite-gemm cap = 1/0.214 ~ 4.7x;
a 1.5x gemm gives overall ~1/(0.786/1.5 + 0.214) ~ 1.36x (5.9 s -> ~4.3 s).

## (c) Ranked next optimizations (bitwise contract: per-element 8-lane fma chain order fixed; only load
## scheduling/blocking may change)
1. i-panel blocking, w panel L1-resident: split k into panels of 512 (5x512x8 = 20 KB/thread; 40 KB/core with SMT2
   < 48 KB L1d). Outer: panels ascending; inner: all ~19 token groups; park each group's 25 zmm accumulators in a
   [groups][25] f64x8 buffer (19x1.6 KB = 30 KB, L2/L1) across panels. w loads become L1 hits after group 0 ->
   demand L2 fills/iter drop 10->5 (~-45e9 fills). Est. kernel 1.4-1.6x, overall ~1.3-1.4x (5.9 -> ~4.2-4.5 s).
   SAFE: an accumulator store/reload is exact; each lane still accumulates strictly ascending i; tail unchanged.
2. Fuse gate+up (and other shared-X pairs, e.g. qkvz): one parallel region; same thread does gate-ob then up-ob
   per i-panel while the 20 KB x slice is L1/L2-warm -> halves x fill traffic for ~50% of linear-layer FLOPs and
   halves MLP region count, trimming the 15.9% libgomp spin. Est. overall 1.10-1.20x. SAFE: outputs independent,
   each element keeps its own dot8 chain; only region structure changes.
3. SW prefetch + loop hygiene: L1 prefetch covers only ~23%, so _mm_prefetch(T0) the x (and pre-#1 also w) streams
   ~2-4 lines ahead inside the tile loop; hoist the spilled loop bound (cmp [rbp-0x7f8],rax = 3.0% of kernel) into
   a register. Est. 5-15% kernel alone, smaller after #1. SAFE: prefetch/addressing has no architectural effect.
Minor: THP/2M pages for mmap+wbuf (~0.5% dTLB), try OMP_WAIT_POLICY=passive or 16 threads (spin steals sibling
issue slots) — measure; none change arithmetic.
