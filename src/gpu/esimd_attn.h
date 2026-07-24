// ESIMD (Explicit SIMD) attention kernels — a separate TU from sycl_backend
// so the ESIMD and regular-SYCL kernels never share a device module (which
// miscompiles ESIMD). Built with -fsycl-device-code-split=per_kernel. These
// are the within-band flash-DECODE tier's fast path (variant 6): wide
// block-loads + register-resident simd reductions to beat both our subgroup
// SYCL kernel and irun's OpenCL lane kernel on the B70.
#pragma once
#include <cstdint>
#include <sycl/sycl.hpp>

namespace oracle
{
namespace gpu
{
namespace esimd
{

// Smoke test: out[i] = a[i] + b[i] over n floats (n a multiple of 16), proving
// ESIMD compiles + runs in our AOT bmg-g31 build alongside the SYCL kernels.
void vadd(sycl::queue &q, const float *a, const float *b, float *out, int64_t n);

// Params for the ESIMD flash-decode score pass (variant 6). Mirrors the SYCL
// v5 Phase A: for each (query head hd, key j in [0,M)), score = q_hd . K[row]
// where row = ring ? (lo+j)%ring : (lo+j); written to Sg[hd*M + j]. k=v layers
// rebuild K = rope(rmsnorm(src)); plain layers read K directly. Bf16 in, f32
// scores out. Q/K are const void* (bf16); rope/rn/kscale f32.
struct FlashScoreParams
{
    const void *q;       // [n, H] bf16
    const void *K;       // [rows, kh, H] bf16 (plain layers); null for k=v
    const void *src;     // [rows, kh, H] bf16 k_proj source (k=v layers); null otherwise
    const float *rn;     // [rows, kh] per-key rms recip (k=v)
    const float *kscale; // [H] k_norm scale (k=v)
    const float *rope;   // [rows, 2, rotated] sin,cos (k=v)
    float *Sg;           // [n, M] f32 scores out
    int64_t M, lo, ring;
    int n, G, kh, H, rotated;
};

// ESIMD score pass: writes Sg[hd*M+j] for all hd<n, j<M. One work-item per
// (hd, key), dim-vectorized dot via block loads. Within twin band vs the SYCL
// path (different f32 sum order), not bit-exact.
void flash_scores(sycl::queue &q, const FlashScoreParams &p);

// Params for the ESIMD PV pass. probs = Sg (already exp'd against the per-head
// global max) [n, M]. For each split, per HD dim d, acc = sum_key probs[key] *
// V[key][d]; written to the partial P[(hd*nsplit+s)*stride + d]. k=v layers
// rebuild V = bf16(src*rn) (no rope, no scale); plain layers read V.
struct FlashPVParams
{
    const float *probs; // [n, M] exp'd scores
    const void *V;      // [rows, kh, H] bf16 (plain); null for k=v
    const void *src;    // [rows, kh, H] bf16 (k=v); null otherwise
    const float *rn;    // [rows, kh]
    float *P;           // partials [n, nsplit, stride]
    int64_t M, lo, ring, stride, chunk;
    int n, G, kh, H, nsplit;
};

// ESIMD PV: one work-item per (hd, split, d-tile of VL dims). Loops the split's
// keys, block-loads V (or rebuilds from src), FMAs the probs. Writes acc into
// the partial's acc[d]. Within band (matches the SYCL PV order per (hd,d)).
void flash_pv(sycl::queue &q, const FlashPVParams &p);

} // namespace esimd
} // namespace gpu
} // namespace oracle
