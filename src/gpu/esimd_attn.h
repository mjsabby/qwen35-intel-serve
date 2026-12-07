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

// Qwen dense full-attention decode fast path. The supported per-card shapes are
// exact GQA4/GQA6 with H=256 and plain linear BF16 K/V caches. Four ESIMD
// work-items split the head dimension, share each K read across the whole GQA
// group, reduce a 64-key tile through SLM, and store tile-local exp scores plus
// the tile max. The PV launch consumes a configurable number of 64-key tiles
// per partial and loads V as 16x16 2D cache blocks, again one pass shared by
// the whole group. The regular-SYCL backend combines stable-softmax partials.
struct QwenGqaScoreParams
{
    const void *q;    // [kh*G, 256] bf16, already scaled
    const void *K;    // [M, kh, 256] bf16
    float *probs;     // [kh*G, M] f32, exp(score - tile_max)
    float *tile_max;  // [kh*G, ceil(M/64)] f32
    int64_t M;
    int G, kh;
};

void qwen_gqa_scores(sycl::queue &q, const QwenGqaScoreParams &p);

struct QwenGqaPVParams
{
    const float *probs;     // [kh*G, M] tile-local probabilities
    const float *tile_max;  // [kh*G, ceil(M/64)]
    const void *V;          // [M, kh, 256] bf16
    float *partials;        // [kh*G, nsplit, stride]
    int64_t M;
    int64_t stride;
    int G, kh;
    int nsplit;
    int tiles_per_split;    // 64-key tiles in one stable-softmax partial
    int local_lanes;        // work-items sharing each 64-key PV tile
};

void qwen_gqa_pv(sycl::queue &q, const QwenGqaPVParams &p);

// A block of decode queries sharing one cache: row r is an ordinary decode
// query against the first M0 + r keys (speculative verify rows, MTP commit
// rows). Each work-group runs the single-row kernels' exact per-row
// arithmetic for every row in turn, so a row's probabilities, tile maxima and
// partials are bitwise the single-row kernels' at M = M0 + r -- only the K/V
// tile, read once from DRAM, is reused from cache by the following rows.
// Layouts use the block's widest row as the pitch:
//   q        [rows][kh*G][256] bf16
//   probs    [rows][kh*G][M0 + rows - 1] f32
//   tile_max [rows][kh*G][ceil((M0 + rows - 1) / 64)] f32
//   partials [rows][kh*G][nsplit of the widest row][stride] f32
// Every row must use the same PV chunk (tiles_per_split).
struct QwenGqaRowsParams
{
    const void *q;
    const void *K;          // [M0 + rows - 1, kh, 256] bf16
    const void *V;          // [M0 + rows - 1, kh, 256] bf16
    float *probs;
    float *tile_max;
    float *partials;
    int64_t M0;
    int rows;
    int64_t stride;
    int G, kh;
    int tiles_per_split;
    int local_lanes;
};

void qwen_gqa_scores_rows(sycl::queue &q, const QwenGqaRowsParams &p);
void qwen_gqa_pv_rows(sycl::queue &q, const QwenGqaRowsParams &p);

// Fused XMX (DPAS) form of the same tier, for T = 1 and for blocks of
// decode rows alike. One work-group of eight threads per (KV head, split of
// `split` keys, group of up to 32 query rows), where the rows are the block's
// rows x the G query heads of that KV head. Per 128-key tile: Q.K^T on DPAS,
// a per-row online softmax (each row owned by one thread, fixed reductions),
// then P.V on DPAS with each f32 probability split into three bf16 terms, so
// the products keep f32 precision. A row's arithmetic never depends on which
// other rows share the launch: row r is bitwise the T = 1 result at
// M = M0 + r with the same split. Partials match the PV kernels' layout and
// combine: acc[256] unnormalized, then the split max and denominator.
//   q        [rows][kh*G][256] bf16
//   partials [rows][kh*G][nsplit of the widest row][258] f32
struct QwenXmxParams
{
    const void *q;
    const void *K;          // [M0 + rows - 1, kh, 256] bf16
    const void *V;          // [M0 + rows - 1, kh, 256] bf16
    float *partials;
    int64_t M0;             // row r attends keys [0, M0 + r)
    int rows;
    int G, kh;
    int split;              // keys per partial, a multiple of 128
};

void qwen_xmx_attn(sycl::queue &q, const QwenXmxParams &p);

} // namespace esimd
} // namespace gpu
} // namespace oracle
