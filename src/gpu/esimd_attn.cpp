// ESIMD attention kernels. See esimd_attn.h.
//
// clang-format off
// ORDER IS LOAD-BEARING (per Intel/irun): <sycl/sycl.hpp> MUST precede the
// ESIMD headers, or the ESIMD kernel is silently miscompiled (NaN/segfault at
// run time, no build error). Do NOT let an include-sorter reorder this block.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
// clang-format on
#include "gpu/esimd_attn.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

using namespace sycl::ext::intel::esimd;

namespace oracle
{
namespace gpu
{
namespace esimd
{

void vadd(sycl::queue &q, const float *a, const float *b, float *out, int64_t n)
{
    constexpr int VL = 16;
    const int64_t groups = n / VL; // caller pads n to a multiple of VL
    q.parallel_for(sycl::range<1>(groups), [=](sycl::id<1> i) SYCL_ESIMD_KERNEL {
        const int64_t off = static_cast<int64_t>(i[0]) * VL;
        simd<float, VL> va, vb;
        va.copy_from(a + off);
        vb.copy_from(b + off);
        simd<float, VL> vc = va + vb;
        vc.copy_to(out + off);
    });
}

using bf16 = sycl::ext::oneapi::bfloat16;

void flash_scores(sycl::queue &q, const FlashScoreParams &p)
{
    constexpr int VL = 32; // dim chunk
    const int n = p.n, G = p.G, kh = p.kh, H = p.H, rotated = p.rotated;
    const int half = H / 2;
    const int64_t M = p.M, lo = p.lo, ring = p.ring;
    const bf16 *Q = static_cast<const bf16 *>(p.q);
    const bf16 *K = static_cast<const bf16 *>(p.K);
    const bf16 *SRC = static_cast<const bf16 *>(p.src);
    const float *RN = p.rn;
    const float *KSC = p.kscale;
    const float *ROPE = p.rope;
    float *Sg = p.Sg;
    const bool kv_src = SRC != nullptr;
    constexpr int TK = 16; // keys per work-item — cuts WI count (helps deep) and
                           // pipelines K loads across keys; Q chunks stay in GRF.
    const int64_t ktiles = (M + TK - 1) / TK;
    // One work-item per (query head hd, key-tile). Q loaded once into GRF (kept
    // across the tile's TK keys); per key a dim-vectorized dot via block loads.
    q.parallel_for(
        sycl::range<1>(static_cast<size_t>(n) * static_cast<size_t>(ktiles)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int64_t gid = static_cast<int64_t>(id[0]);
            const int hd = static_cast<int>(gid / ktiles);
            const int64_t t0 = (gid % ktiles) * TK;
            const int khh = hd / G;
            const bf16 *qbase = Q + static_cast<int64_t>(hd) * H;
            float *sh = Sg + static_cast<int64_t>(hd) * M;
            // stage Q (bf16->f32) once into GRF: H/VL chunks
            simd<float, VL> qL[16], qH[16]; // H<=512, VL=32 -> <=8 (kv split uses lo/hi halves)
            const int nc = H / VL;
            if (!kv_src)
            {
                for (int c = 0; c < nc; ++c)
                {
                    simd<bf16, VL> t;
                    t.copy_from(qbase + c * VL);
                    qL[c] = t;
                }
            }
            else
            {
                const int nch = half / VL;
                for (int c = 0; c < nch; ++c)
                {
                    simd<bf16, VL> a, b;
                    a.copy_from(qbase + c * VL);
                    b.copy_from(qbase + half + c * VL);
                    qL[c] = a;
                    qH[c] = b;
                }
            }
            for (int kk = 0; kk < TK; ++kk)
            {
                const int64_t key = t0 + kk;
                if (key >= M)
                {
                    break;
                }
                const int64_t row = ring ? (lo + key) % ring : (lo + key);
                simd<float, VL> acc = 0.0f;
                if (!kv_src)
                {
                    const bf16 *kbase = K + (row * kh + khh) * H;
                    for (int c = 0; c < nc; ++c)
                    {
                        simd<bf16, VL> kb;
                        kb.copy_from(kbase + c * VL);
                        acc += qL[c] * simd<float, VL>(kb);
                    }
                }
                else
                {
                    const bf16 *sbase = SRC + (row * kh + khh) * H;
                    const float rnv = RN[row * kh + khh];
                    const float *ropej = ROPE + row * 2 * rotated;
                    const int nch = half / VL;
                    for (int c = 0; c < nch; ++c)
                    {
                        const int d = c * VL;
                        simd<bf16, VL> slo, shi;
                        slo.copy_from(sbase + d);
                        shi.copy_from(sbase + d + half);
                        simd<float, VL> ksc_lo, ksc_hi;
                        ksc_lo.copy_from(KSC + d);
                        ksc_hi.copy_from(KSC + d + half);
                        simd<float, VL> kn_lo = simd<float, VL>(simd<bf16, VL>(simd<float, VL>(slo) * rnv * ksc_lo));
                        simd<float, VL> kn_hi = simd<float, VL>(simd<bf16, VL>(simd<float, VL>(shi) * rnv * ksc_hi));
                        simd<float, VL> Klo, Khi;
                        if (d + VL <= rotated)
                        {
                            simd<float, VL> sn, cs;
                            sn.copy_from(ropej + d);
                            cs.copy_from(ropej + rotated + d);
                            Klo = simd<float, VL>(simd<bf16, VL>(kn_lo * cs - kn_hi * sn));
                            Khi = simd<float, VL>(simd<bf16, VL>(kn_hi * cs + kn_lo * sn));
                        }
                        else
                        {
                            Klo = kn_lo;
                            Khi = kn_hi;
                        }
                        acc += qL[c] * Klo + qH[c] * Khi;
                    }
                }
                sh[key] = reduce<float>(acc, std::plus<>());
            }
        });
}

void flash_pv(sycl::queue &q, const FlashPVParams &p)
{
    constexpr int VL = 32; // dim tile
    const int n = p.n, G = p.G, kh = p.kh, H = p.H, nsplit = p.nsplit;
    const int64_t M = p.M, lo = p.lo, ring = p.ring, stride = p.stride, chunk = p.chunk;
    const float *PR = p.probs;
    const bf16 *V = static_cast<const bf16 *>(p.V);
    const bf16 *SRC = static_cast<const bf16 *>(p.src);
    const float *RN = p.rn;
    float *P = p.P;
    const bool kv_src = SRC != nullptr;
    const int dtiles = H / VL;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(n) * nsplit * dtiles), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
        const int64_t gid = static_cast<int64_t>(id[0]);
        const int dtile = static_cast<int>(gid % dtiles);
        const int s = static_cast<int>((gid / dtiles) % nsplit);
        const int hd = static_cast<int>(gid / (static_cast<int64_t>(dtiles) * nsplit));
        const int d0 = dtile * VL;
        const int khh = hd / G;
        const int64_t k0 = static_cast<int64_t>(s) * chunk;
        const int64_t k1 = k0 + chunk < M ? k0 + chunk : M;
        const float *pr = PR + static_cast<int64_t>(hd) * M;
        simd<float, VL> acc = 0.0f;
        for (int64_t key = k0; key < k1; ++key)
        {
            const int64_t row = ring ? (lo + key) % ring : (lo + key);
            const float pv = pr[key]; // prob scalar (broadcast)
            simd<float, VL> Vd;
            if (kv_src)
            {
                simd<bf16, VL> sc;
                sc.copy_from(SRC + (row * kh + khh) * H + d0);
                const float rnv = RN[row * kh + khh];
                Vd = simd<float, VL>(simd<bf16, VL>(simd<float, VL>(sc) * rnv)); // bf16(src*rn)
            }
            else
            {
                simd<bf16, VL> vb;
                vb.copy_from(V + (row * kh + khh) * H + d0);
                Vd = simd<float, VL>(vb);
            }
            acc += Vd * pv;
        }
        float *out = P + (static_cast<int64_t>(hd) * nsplit + s) * stride + d0;
        acc.copy_to(out);
    });
}

namespace
{

template <int G, int QG>
void qwen_gqa_scores_group(sycl::queue &q, const QwenGqaScoreParams &p, int qoff)
{
    constexpr int H = 256;
    constexpr int DK = 64;
    constexpr int TK = 64;
    constexpr int SLM_FLOATS = 4 * QG * TK;
    const int64_t M = p.M;
    const int64_t ktiles = (M + TK - 1) / TK;
    const int kh = p.kh;
    const bf16 *Q = static_cast<const bf16 *>(p.q);
    const bf16 *K = static_cast<const bf16 *>(p.K);
    float *PR = p.probs;
    float *TM = p.tile_max;

    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(kh) * static_cast<size_t>(ktiles) * 4),
                          sycl::range<1>(4)),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            slm_init<SLM_FLOATS * sizeof(float)>();
            const int lid = static_cast<int>(item.get_local_id(0));
            const int64_t group = static_cast<int64_t>(item.get_group(0));
            const int khh = static_cast<int>(group / ktiles);
            const int64_t tile = group % ktiles;
            const int64_t key0 = tile * TK;
            const int d0 = lid * DK;

            simd<float, DK> qv[QG];
            simd<float, TK> partial[QG];
#pragma unroll
            for (int g = 0; g < QG; ++g)
            {
                const bf16 *qsrc = Q + static_cast<int64_t>(khh * G + qoff + g) * H + d0;
                simd<bf16, DK / 2> qb0, qb1;
                qb0.copy_from(qsrc);
                qb1.copy_from(qsrc + DK / 2);
                qv[g].template select<DK / 2, 1>(0) = qb0;
                qv[g].template select<DK / 2, 1>(DK / 2) = qb1;
                partial[g] = 0.0f;
            }

#pragma unroll
            for (int kk = 0; kk < TK; ++kk)
            {
                const int64_t key = key0 + kk;
                if (key < M)
                {
                    const bf16 *ksrc = K + (key * kh + khh) * H + d0;
                    simd<bf16, DK / 2> kb0, kb1;
                    kb0.copy_from(ksrc);
                    kb1.copy_from(ksrc + DK / 2);
                    simd<float, DK> kf;
                    kf.template select<DK / 2, 1>(0) = kb0;
                    kf.template select<DK / 2, 1>(DK / 2) = kb1;
#pragma unroll
                    for (int g = 0; g < QG; ++g)
                    {
                        const simd<float, DK> prod = qv[g] * kf;
                        partial[g][kk] = reduce<float>(prod, std::plus<>());
                    }
                }
            }

#pragma unroll
            for (int g = 0; g < QG; ++g)
            {
                const uint32_t off = static_cast<uint32_t>((lid * QG + g) * TK * sizeof(float));
                slm_block_store<float, TK>(off, partial[g]);
            }
            barrier();

            // The dimension-split work-item id becomes a query-head writer after
            // the barrier. QG may exceed the four dimension partitions (GQA6),
            // so a writer can own a second head at lid+4.
#pragma unroll
            for (int gout = lid; gout < QG; gout += 4)
            {
                simd<float, TK> scores =
                    slm_block_load<float, TK>(static_cast<uint32_t>(gout * TK * sizeof(float)));
#pragma unroll
                for (int part = 1; part < 4; ++part)
                {
                    const uint32_t off = static_cast<uint32_t>((part * QG + gout) * TK * sizeof(float));
                    scores += slm_block_load<float, TK>(off);
                }
                if (key0 + TK > M)
                {
#pragma unroll
                    for (int kk = 0; kk < TK; ++kk)
                    {
                        if (key0 + kk >= M)
                        {
                            scores[kk] = -3.4e38f;
                        }
                    }
                }
                float mx = scores[0];
#pragma unroll
                for (int kk = 1; kk < TK; ++kk)
                {
                    mx = scores[kk] > mx ? scores[kk] : mx;
                }
                const simd<float, TK> probs = exp(scores - mx);
                const int hd = khh * G + qoff + gout;
                float *dst = PR + static_cast<int64_t>(hd) * M + key0;
                if (key0 + TK <= M)
                {
                    probs.copy_to(dst);
                }
                else
                {
#pragma unroll
                    for (int kk = 0; kk < TK; ++kk)
                    {
                        if (key0 + kk < M)
                        {
                            dst[kk] = probs[kk];
                        }
                    }
                }
                TM[static_cast<int64_t>(hd) * ktiles + tile] = mx;
            }
        });
}

template <int G, int QG, int TILES_PER_SPLIT, int LANES>
void qwen_gqa_pv_group(sycl::queue &q, const QwenGqaPVParams &p, int qoff)
{
    constexpr int H = 256;
    constexpr int DV = 16;
    constexpr int D_TILES = H / DV;
    constexpr int TILE_KEYS = 64;
    constexpr int KEYS_PER_LANE = TILE_KEYS / LANES;
    constexpr int OUT_SLM_FLOATS = QG * LANES * DV;
    constexpr int DEN_SLM_FLOATS = QG * LANES;
    constexpr int SLM_FLOATS = OUT_SLM_FLOATS + DEN_SLM_FLOATS;
    const int64_t M = p.M;
    const int64_t stride = p.stride;
    const int64_t ktiles = (M + TILE_KEYS - 1) / TILE_KEYS;
    const int kh = p.kh;
    const int nsplit = p.nsplit;
    const float *PR = p.probs;
    const float *TM = p.tile_max;
    const bf16 *V = static_cast<const bf16 *>(p.V);
    float *P = p.partials;
    const int64_t groups = static_cast<int64_t>(kh) * nsplit * D_TILES;

    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(groups) * LANES), sycl::range<1>(LANES)),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            slm_init<SLM_FLOATS * sizeof(float)>();
            const int lid = static_cast<int>(item.get_local_id(0));
            const int64_t group = static_cast<int64_t>(item.get_group(0));
            const int dtile = static_cast<int>(group % D_TILES);
            const int s = static_cast<int>((group / D_TILES) % nsplit);
            const int khh = static_cast<int>(group / (static_cast<int64_t>(D_TILES) * nsplit));
            const int d0 = dtile * DV;
            const int64_t first_tile = static_cast<int64_t>(s) * TILES_PER_SPLIT;
            const int64_t last_tile =
                first_tile + TILES_PER_SPLIT < ktiles ? first_tile + TILES_PER_SPLIT : ktiles;

            float split_max[QG];
#pragma unroll
            for (int g = 0; g < QG; ++g)
            {
                const int hd = khh * G + qoff + g;
                float mx = -3.4e38f;
#pragma unroll
                for (int tt = 0; tt < TILES_PER_SPLIT; ++tt)
                {
                    const int64_t tile = first_tile + tt;
                    if (tile < last_tile)
                    {
                        const float x = TM[static_cast<int64_t>(hd) * ktiles + tile];
                        mx = x > mx ? x : mx;
                    }
                }
                split_max[g] = mx;
            }

            simd<float, DV> acc[QG];
            simd<float, KEYS_PER_LANE> denom_lanes[QG];
#pragma unroll
            for (int g = 0; g < QG; ++g)
            {
                acc[g] = 0.0f;
                denom_lanes[g] = 0.0f;
            }

#pragma unroll
            for (int tt = 0; tt < TILES_PER_SPLIT; ++tt)
            {
                const int64_t tile = first_tile + tt;
                if (tile < last_tile)
                {
                    const int64_t key0 = tile * TILE_KEYS + lid * KEYS_PER_LANE;
                    simd<float, KEYS_PER_LANE> probs[QG];
#pragma unroll
                    for (int g = 0; g < QG; ++g)
                    {
                        const int hd = khh * G + qoff + g;
                        probs[g] = 0.0f;
                        const float *src = PR + static_cast<int64_t>(hd) * M + key0;
                        if (key0 + KEYS_PER_LANE <= M)
                        {
                            probs[g].copy_from(src);
                        }
                        else
                        {
#pragma unroll
                            for (int kk = 0; kk < KEYS_PER_LANE; ++kk)
                            {
                                if (key0 + kk < M)
                                {
                                    probs[g][kk] = src[kk];
                                }
                            }
                        }
                        const float compensation =
                            exp(TM[static_cast<int64_t>(hd) * ktiles + tile] - split_max[g]);
                        probs[g] *= compensation;
                        denom_lanes[g] += probs[g];
                    }

                    if (key0 + KEYS_PER_LANE <= M)
                    {
                        constexpr int ROWS_PER_LOAD = 16;
                        constexpr int LOADS = KEYS_PER_LANE / ROWS_PER_LOAD;
                        const unsigned width = static_cast<unsigned>(kh * H * sizeof(bf16) - 1);
                        const unsigned height = static_cast<unsigned>(M - 1);
                        const int x = khh * H + d0;
#pragma unroll
                        for (int block = 0; block < LOADS; ++block)
                        {
                            simd<bf16, ROWS_PER_LOAD * DV> vb =
                                sycl::ext::intel::experimental::esimd::lsc_load_2d<
                                    bf16, DV, ROWS_PER_LOAD, 1, false, false,
                                    sycl::ext::intel::experimental::esimd::cache_hint::cached,
                                    sycl::ext::intel::experimental::esimd::cache_hint::cached>(
                                    V, width, height, width, x,
                                    static_cast<int>(key0 + block * ROWS_PER_LOAD));
#pragma unroll
                            for (int row = 0; row < ROWS_PER_LOAD; ++row)
                            {
                                const int kk = block * ROWS_PER_LOAD + row;
                                const simd<float, DV> vf =
                                    vb.template select<DV, 1>(row * DV);
#pragma unroll
                                for (int g = 0; g < QG; ++g)
                                {
                                    const float prob = probs[g][kk];
                                    acc[g] += vf * prob;
                                }
                            }
                        }
                    }
                    else
                    {
#pragma unroll
                        for (int kk = 0; kk < KEYS_PER_LANE; ++kk)
                        {
                            const int64_t key = key0 + kk;
                            if (key < M)
                            {
                                simd<bf16, DV> vb;
                                vb.copy_from(V + (key * kh + khh) * H + d0);
                                const simd<float, DV> vf = vb;
#pragma unroll
                                for (int g = 0; g < QG; ++g)
                                {
                                    const float prob = probs[g][kk];
                                    acc[g] += vf * prob;
                                }
                            }
                        }
                    }
                }
            }

#pragma unroll
            for (int g = 0; g < QG; ++g)
            {
                const uint32_t out_off = static_cast<uint32_t>((g * LANES + lid) * DV * sizeof(float));
                slm_block_store<float, DV>(out_off, acc[g]);
                const float den = reduce<float>(denom_lanes[g], std::plus<>());
                simd<float, 1> den_v = den;
                const uint32_t den_off =
                    static_cast<uint32_t>((OUT_SLM_FLOATS + g * LANES + lid) * sizeof(float));
                slm_block_store<float, 1>(den_off, den_v);
            }
            barrier();

            if (lid == 0)
            {
#pragma unroll
                for (int g = 0; g < QG; ++g)
                {
                    simd<float, DV> out = 0.0f;
#pragma unroll
                    for (int lane = 0; lane < LANES; ++lane)
                    {
                        out += slm_block_load<float, DV>(
                            static_cast<uint32_t>((g * LANES + lane) * DV * sizeof(float)));
                    }
                    const int hd = khh * G + qoff + g;
                    float *dst = P + (static_cast<int64_t>(hd) * nsplit + s) * stride;
                    out.copy_to(dst + d0);
                    if (dtile == 0)
                    {
                        float den = 0.0f;
#pragma unroll
                        for (int lane = 0; lane < LANES; ++lane)
                        {
                            const simd<float, 1> lane_den = slm_block_load<float, 1>(
                                static_cast<uint32_t>((OUT_SLM_FLOATS + g * LANES + lane) * sizeof(float)));
                            den += lane_den[0];
                        }
                        dst[H] = split_max[g];
                        dst[H + 1] = den;
                    }
                }
            }
        });
}

template <int G>
void qwen_gqa_pv_exact(sycl::queue &q, const QwenGqaPVParams &p)
{
    if (p.tiles_per_split == 8 && p.local_lanes == 4)
    {
        qwen_gqa_pv_group<G, G, 8, 4>(q, p, 0);
    }
    else if (p.tiles_per_split == 8)
    {
        qwen_gqa_pv_group<G, G, 8, 2>(q, p, 0);
    }
    else if (p.tiles_per_split == 32 && p.local_lanes == 4)
    {
        qwen_gqa_pv_group<G, G, 32, 4>(q, p, 0);
    }
    else if (p.tiles_per_split == 32)
    {
        qwen_gqa_pv_group<G, G, 32, 2>(q, p, 0);
    }
    else if (p.local_lanes == 4)
    {
        qwen_gqa_pv_group<G, G, 16, 4>(q, p, 0);
    }
    else
    {
        qwen_gqa_pv_group<G, G, 16, 2>(q, p, 0);
    }
}

// Multi-row forms of the two kernels above. The per-row bodies are the
// single-row kernels' code with M = M0 + r; only the row offsets, the widest
// row's pitches and a barrier between rows (the next row rewrites SLM) are
// new. Skips are uniform across a work-group (they depend on the tile or
// split and the row only), so every work-item reaches the same barriers.
template <int G>
void qwen_gqa_scores_rows_group(sycl::queue &q, const QwenGqaRowsParams &p)
{
    constexpr int QG = G;
    constexpr int H = 256;
    constexpr int DK = 64;
    constexpr int TK = 64;
    constexpr int SLM_FLOATS = 4 * QG * TK;
    const int64_t M0 = p.M0;
    const int rows = p.rows;
    const int64_t m_max = M0 + rows - 1;
    const int64_t kt_max = (m_max + TK - 1) / TK;
    const int kh = p.kh;
    const int64_t n = static_cast<int64_t>(kh) * G;
    const bf16 *Q = static_cast<const bf16 *>(p.q);
    const bf16 *K = static_cast<const bf16 *>(p.K);
    float *PR = p.probs;
    float *TM = p.tile_max;

    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(kh) * static_cast<size_t>(kt_max) * 4),
                          sycl::range<1>(4)),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            slm_init<SLM_FLOATS * sizeof(float)>();
            const int lid = static_cast<int>(item.get_local_id(0));
            const int64_t group = static_cast<int64_t>(item.get_group(0));
            const int khh = static_cast<int>(group / kt_max);
            const int64_t tile = group % kt_max;
            const int64_t key0 = tile * TK;
            const int d0 = lid * DK;

            for (int r = 0; r < rows; ++r)
            {
                const int64_t M = M0 + r;
                if (key0 >= M)
                {
                    continue;
                }
                const bf16 *Qr = Q + r * n * H;
                float *PRr = PR + r * n * m_max;
                float *TMr = TM + r * n * kt_max;

                simd<float, DK> qv[QG];
                simd<float, TK> partial[QG];
#pragma unroll
                for (int g = 0; g < QG; ++g)
                {
                    const bf16 *qsrc = Qr + static_cast<int64_t>(khh * G + g) * H + d0;
                    simd<bf16, DK / 2> qb0, qb1;
                    qb0.copy_from(qsrc);
                    qb1.copy_from(qsrc + DK / 2);
                    qv[g].template select<DK / 2, 1>(0) = qb0;
                    qv[g].template select<DK / 2, 1>(DK / 2) = qb1;
                    partial[g] = 0.0f;
                }

#pragma unroll
                for (int kk = 0; kk < TK; ++kk)
                {
                    const int64_t key = key0 + kk;
                    if (key < M)
                    {
                        const bf16 *ksrc = K + (key * kh + khh) * H + d0;
                        simd<bf16, DK / 2> kb0, kb1;
                        kb0.copy_from(ksrc);
                        kb1.copy_from(ksrc + DK / 2);
                        simd<float, DK> kf;
                        kf.template select<DK / 2, 1>(0) = kb0;
                        kf.template select<DK / 2, 1>(DK / 2) = kb1;
#pragma unroll
                        for (int g = 0; g < QG; ++g)
                        {
                            const simd<float, DK> prod = qv[g] * kf;
                            partial[g][kk] = reduce<float>(prod, std::plus<>());
                        }
                    }
                }

#pragma unroll
                for (int g = 0; g < QG; ++g)
                {
                    const uint32_t off = static_cast<uint32_t>((lid * QG + g) * TK * sizeof(float));
                    slm_block_store<float, TK>(off, partial[g]);
                }
                barrier();

#pragma unroll
                for (int gout = lid; gout < QG; gout += 4)
                {
                    simd<float, TK> scores =
                        slm_block_load<float, TK>(static_cast<uint32_t>(gout * TK * sizeof(float)));
#pragma unroll
                    for (int part = 1; part < 4; ++part)
                    {
                        const uint32_t off = static_cast<uint32_t>((part * QG + gout) * TK * sizeof(float));
                        scores += slm_block_load<float, TK>(off);
                    }
                    if (key0 + TK > M)
                    {
#pragma unroll
                        for (int kk = 0; kk < TK; ++kk)
                        {
                            if (key0 + kk >= M)
                            {
                                scores[kk] = -3.4e38f;
                            }
                        }
                    }
                    float mx = scores[0];
#pragma unroll
                    for (int kk = 1; kk < TK; ++kk)
                    {
                        mx = scores[kk] > mx ? scores[kk] : mx;
                    }
                    const simd<float, TK> probs = exp(scores - mx);
                    const int hd = khh * G + gout;
                    float *dst = PRr + static_cast<int64_t>(hd) * m_max + key0;
                    if (key0 + TK <= M)
                    {
                        probs.copy_to(dst);
                    }
                    else
                    {
#pragma unroll
                        for (int kk = 0; kk < TK; ++kk)
                        {
                            if (key0 + kk < M)
                            {
                                dst[kk] = probs[kk];
                            }
                        }
                    }
                    TMr[static_cast<int64_t>(hd) * kt_max + tile] = mx;
                }
                barrier();
            }
        });
}

template <int G, int TILES_PER_SPLIT, int LANES>
void qwen_gqa_pv_rows_group(sycl::queue &q, const QwenGqaRowsParams &p)
{
    constexpr int QG = G;
    constexpr int H = 256;
    constexpr int DV = 16;
    constexpr int D_TILES = H / DV;
    constexpr int TILE_KEYS = 64;
    constexpr int KEYS_PER_LANE = TILE_KEYS / LANES;
    constexpr int OUT_SLM_FLOATS = QG * LANES * DV;
    constexpr int DEN_SLM_FLOATS = QG * LANES;
    constexpr int SLM_FLOATS = OUT_SLM_FLOATS + DEN_SLM_FLOATS;
    const int64_t M0 = p.M0;
    const int rows = p.rows;
    const int64_t m_max = M0 + rows - 1;
    const int64_t kt_max = (m_max + TILE_KEYS - 1) / TILE_KEYS;
    const int ns_max = static_cast<int>((kt_max + TILES_PER_SPLIT - 1) / TILES_PER_SPLIT);
    const int64_t stride = p.stride;
    const int kh = p.kh;
    const int64_t n = static_cast<int64_t>(kh) * G;
    const float *PR = p.probs;
    const float *TM = p.tile_max;
    const bf16 *V = static_cast<const bf16 *>(p.V);
    float *P = p.partials;
    const int64_t groups = static_cast<int64_t>(kh) * ns_max * D_TILES;

    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(groups) * LANES), sycl::range<1>(LANES)),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            slm_init<SLM_FLOATS * sizeof(float)>();
            const int lid = static_cast<int>(item.get_local_id(0));
            const int64_t group = static_cast<int64_t>(item.get_group(0));
            const int dtile = static_cast<int>(group % D_TILES);
            const int s = static_cast<int>((group / D_TILES) % ns_max);
            const int khh = static_cast<int>(group / (static_cast<int64_t>(D_TILES) * ns_max));
            const int d0 = dtile * DV;

            for (int r = 0; r < rows; ++r)
            {
                const int64_t M = M0 + r;
                const int64_t ktiles = (M + TILE_KEYS - 1) / TILE_KEYS;
                const int nsplit = static_cast<int>((ktiles + TILES_PER_SPLIT - 1) / TILES_PER_SPLIT);
                if (s >= nsplit)
                {
                    continue;
                }
                const float *PRr = PR + r * n * m_max;
                const float *TMr = TM + r * n * kt_max;
                float *Pr = P + r * n * ns_max * stride;
                const int64_t first_tile = static_cast<int64_t>(s) * TILES_PER_SPLIT;
                const int64_t last_tile =
                    first_tile + TILES_PER_SPLIT < ktiles ? first_tile + TILES_PER_SPLIT : ktiles;

                float split_max[QG];
#pragma unroll
                for (int g = 0; g < QG; ++g)
                {
                    const int hd = khh * G + g;
                    float mx = -3.4e38f;
#pragma unroll
                    for (int tt = 0; tt < TILES_PER_SPLIT; ++tt)
                    {
                        const int64_t tile = first_tile + tt;
                        if (tile < last_tile)
                        {
                            const float x = TMr[static_cast<int64_t>(hd) * kt_max + tile];
                            mx = x > mx ? x : mx;
                        }
                    }
                    split_max[g] = mx;
                }

                simd<float, DV> acc[QG];
                simd<float, KEYS_PER_LANE> denom_lanes[QG];
#pragma unroll
                for (int g = 0; g < QG; ++g)
                {
                    acc[g] = 0.0f;
                    denom_lanes[g] = 0.0f;
                }

#pragma unroll
                for (int tt = 0; tt < TILES_PER_SPLIT; ++tt)
                {
                    const int64_t tile = first_tile + tt;
                    if (tile < last_tile)
                    {
                        const int64_t key0 = tile * TILE_KEYS + lid * KEYS_PER_LANE;
                        simd<float, KEYS_PER_LANE> probs[QG];
#pragma unroll
                        for (int g = 0; g < QG; ++g)
                        {
                            const int hd = khh * G + g;
                            probs[g] = 0.0f;
                            const float *src = PRr + static_cast<int64_t>(hd) * m_max + key0;
                            if (key0 + KEYS_PER_LANE <= M)
                            {
                                probs[g].copy_from(src);
                            }
                            else
                            {
#pragma unroll
                                for (int kk = 0; kk < KEYS_PER_LANE; ++kk)
                                {
                                    if (key0 + kk < M)
                                    {
                                        probs[g][kk] = src[kk];
                                    }
                                }
                            }
                            const float compensation =
                                exp(TMr[static_cast<int64_t>(hd) * kt_max + tile] - split_max[g]);
                            probs[g] *= compensation;
                            denom_lanes[g] += probs[g];
                        }

                        if (key0 + KEYS_PER_LANE <= M)
                        {
                            constexpr int ROWS_PER_LOAD = 16;
                            constexpr int LOADS = KEYS_PER_LANE / ROWS_PER_LOAD;
                            const unsigned width = static_cast<unsigned>(kh * H * sizeof(bf16) - 1);
                            const unsigned height = static_cast<unsigned>(M - 1);
                            const int x = khh * H + d0;
#pragma unroll
                            for (int block = 0; block < LOADS; ++block)
                            {
                                simd<bf16, ROWS_PER_LOAD * DV> vb =
                                    sycl::ext::intel::experimental::esimd::lsc_load_2d<
                                        bf16, DV, ROWS_PER_LOAD, 1, false, false,
                                        sycl::ext::intel::experimental::esimd::cache_hint::cached,
                                        sycl::ext::intel::experimental::esimd::cache_hint::cached>(
                                        V, width, height, width, x,
                                        static_cast<int>(key0 + block * ROWS_PER_LOAD));
#pragma unroll
                                for (int row = 0; row < ROWS_PER_LOAD; ++row)
                                {
                                    const int kk = block * ROWS_PER_LOAD + row;
                                    const simd<float, DV> vf =
                                        vb.template select<DV, 1>(row * DV);
#pragma unroll
                                    for (int g = 0; g < QG; ++g)
                                    {
                                        const float prob = probs[g][kk];
                                        acc[g] += vf * prob;
                                    }
                                }
                            }
                        }
                        else
                        {
#pragma unroll
                            for (int kk = 0; kk < KEYS_PER_LANE; ++kk)
                            {
                                const int64_t key = key0 + kk;
                                if (key < M)
                                {
                                    simd<bf16, DV> vb;
                                    vb.copy_from(V + (key * kh + khh) * H + d0);
                                    const simd<float, DV> vf = vb;
#pragma unroll
                                    for (int g = 0; g < QG; ++g)
                                    {
                                        const float prob = probs[g][kk];
                                        acc[g] += vf * prob;
                                    }
                                }
                            }
                        }
                    }
                }

#pragma unroll
                for (int g = 0; g < QG; ++g)
                {
                    const uint32_t out_off = static_cast<uint32_t>((g * LANES + lid) * DV * sizeof(float));
                    slm_block_store<float, DV>(out_off, acc[g]);
                    const float den = reduce<float>(denom_lanes[g], std::plus<>());
                    simd<float, 1> den_v = den;
                    const uint32_t den_off =
                        static_cast<uint32_t>((OUT_SLM_FLOATS + g * LANES + lid) * sizeof(float));
                    slm_block_store<float, 1>(den_off, den_v);
                }
                barrier();

                if (lid == 0)
                {
#pragma unroll
                    for (int g = 0; g < QG; ++g)
                    {
                        simd<float, DV> out = 0.0f;
#pragma unroll
                        for (int lane = 0; lane < LANES; ++lane)
                        {
                            out += slm_block_load<float, DV>(
                                static_cast<uint32_t>((g * LANES + lane) * DV * sizeof(float)));
                        }
                        const int hd = khh * G + g;
                        float *dst = Pr + (static_cast<int64_t>(hd) * ns_max + s) * stride;
                        out.copy_to(dst + d0);
                        if (dtile == 0)
                        {
                            float den = 0.0f;
#pragma unroll
                            for (int lane = 0; lane < LANES; ++lane)
                            {
                                const simd<float, 1> lane_den = slm_block_load<float, 1>(
                                    static_cast<uint32_t>((OUT_SLM_FLOATS + g * LANES + lane) * sizeof(float)));
                                den += lane_den[0];
                            }
                            dst[H] = split_max[g];
                            dst[H + 1] = den;
                        }
                    }
                }
                barrier();
            }
        });
}

template <int G>
void qwen_gqa_pv_rows_exact(sycl::queue &q, const QwenGqaRowsParams &p)
{
    if (p.tiles_per_split == 8 && p.local_lanes == 4)
    {
        qwen_gqa_pv_rows_group<G, 8, 4>(q, p);
    }
    else if (p.tiles_per_split == 8)
    {
        qwen_gqa_pv_rows_group<G, 8, 2>(q, p);
    }
    else if (p.tiles_per_split == 32 && p.local_lanes == 4)
    {
        qwen_gqa_pv_rows_group<G, 32, 4>(q, p);
    }
    else if (p.tiles_per_split == 32)
    {
        qwen_gqa_pv_rows_group<G, 32, 2>(q, p);
    }
    else if (p.local_lanes == 4)
    {
        qwen_gqa_pv_rows_group<G, 16, 4>(q, p);
    }
    else
    {
        qwen_gqa_pv_rows_group<G, 16, 2>(q, p);
    }
}

} // namespace

void qwen_gqa_scores(sycl::queue &q, const QwenGqaScoreParams &p)
{
    if (p.G == 4)
    {
        qwen_gqa_scores_group<4, 4>(q, p, 0);
    }
    else if (p.G == 6)
    {
        qwen_gqa_scores_group<6, 6>(q, p, 0);
    }
    else
    {
        throw std::invalid_argument("qwen_gqa_scores supports only exact GQA4/GQA6");
    }
}

void qwen_gqa_pv(sycl::queue &q, const QwenGqaPVParams &p)
{
    if (p.G == 4)
    {
        qwen_gqa_pv_exact<4>(q, p);
    }
    else if (p.G == 6)
    {
        qwen_gqa_pv_exact<6>(q, p);
    }
    else
    {
        throw std::invalid_argument("qwen_gqa_pv supports only exact GQA4/GQA6");
    }
}

void qwen_gqa_scores_rows(sycl::queue &q, const QwenGqaRowsParams &p)
{
    if (p.rows < 1)
    {
        return;
    }
    if (p.G == 4)
    {
        qwen_gqa_scores_rows_group<4>(q, p);
    }
    else if (p.G == 6)
    {
        qwen_gqa_scores_rows_group<6>(q, p);
    }
    else
    {
        throw std::invalid_argument("qwen_gqa_scores_rows supports only exact GQA4/GQA6");
    }
}

void qwen_gqa_pv_rows(sycl::queue &q, const QwenGqaRowsParams &p)
{
    if (p.rows < 1)
    {
        return;
    }
    if (p.G == 4)
    {
        qwen_gqa_pv_rows_exact<4>(q, p);
    }
    else if (p.G == 6)
    {
        qwen_gqa_pv_rows_exact<6>(q, p);
    }
    else
    {
        throw std::invalid_argument("qwen_gqa_pv_rows supports only exact GQA4/GQA6");
    }
}

// Fused XMX decode attention (see esimd_attn.h). RB is the number of 8-row
// DPAS blocks one work-group holds (rows x G query heads of a KV head, padded
// to 8); larger blocks run as several row groups, adjacent in the launch so
// the groups of one split share its K/V tiles through L2.
template <int G, int RB>
void qwen_xmx_group(sycl::queue &q, const QwenXmxParams &p)
{
    constexpr int H = 256;
    constexpr int NT = 8;       // threads per work-group
    constexpr int BK = 128;     // keys per tile: 16 per thread for Q.K^T
    constexpr int KS = H / 16;  // DPAS k-steps over the head dimension
    constexpr int PK = BK / 16; // DPAS k-steps over a tile's keys
    constexpr int MP = RB * 8;
    // SLM: Q in DPAS A-operand blocks, the tile's f32 scores [MP][BK], the
    // probabilities' three bf16 terms in A-operand blocks, per-row rescales.
    constexpr uint32_t OFF_Q = 0;
    constexpr uint32_t OFF_S = OFF_Q + MP * H * 2;
    constexpr uint32_t OFF_PH = OFF_S + MP * BK * 4;
    constexpr uint32_t OFF_PM = OFF_PH + MP * BK * 2;
    constexpr uint32_t OFF_PL = OFF_PM + MP * BK * 2;
    constexpr uint32_t OFF_A = OFF_PL + MP * BK * 2;
    constexpr uint32_t SLM = OFF_A + MP * 4;
    const int64_t M0 = p.M0;
    const int kh = p.kh;
    const int C = p.split;
    const int64_t m_max = M0 + p.rows - 1;
    const int ns = static_cast<int>((m_max + C - 1) / C);
    const int64_t n = static_cast<int64_t>(kh) * G;
    const int live = p.rows * G;
    const int groups = (live + MP - 1) / MP;
    const bf16 *Q = static_cast<const bf16 *>(p.q);
    const bf16 *K = static_cast<const bf16 *>(p.K);
    const bf16 *V = static_cast<const bf16 *>(p.V);
    float *P = p.partials;
    // Rows past m_max read as zeros; a row's keys past its own end are masked
    // by index, so they never reach its softmax or its P.V products.
    const unsigned surf_w = static_cast<unsigned>(kh * H * 2 - 1);
    const unsigned surf_h = static_cast<unsigned>(m_max - 1);
    constexpr int64_t stride = H + 2;

    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(groups) * kh * ns * NT), sycl::range<1>(NT)),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            slm_init<SLM>();
            constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
            const int t = static_cast<int>(item.get_local_id(0));
            const int wg = static_cast<int>(item.get_group(0));
            const int grp = wg % groups;
            const int khh = wg / (groups * ns);
            const int s = (wg / groups) % ns;
            const int mbase = grp * MP;
            const int64_t k_begin = static_cast<int64_t>(s) * C;
            const int64_t k_end = k_begin + C < m_max ? k_begin + C : m_max;

#pragma unroll
            for (int j = 0; j < RB; ++j)
            {
                const int m = t + j * NT;
                simd<bf16, H> qrow;
                if (mbase + m < live)
                {
                    const int r = (mbase + m) / G, g = (mbase + m) % G;
                    qrow.copy_from(Q + (static_cast<int64_t>(r) * n + khh * G + g) * H);
                }
                else
                {
                    qrow = simd<float, H>(0.0f);
                }
                const int rb = m / 8, i = m % 8;
#pragma unroll
                for (int ks = 0; ks < KS; ++ks)
                {
                    simd<bf16, 16> piece = qrow.template select<16, 1>(ks * 16);
                    slm_block_store<bf16, 16>(OFF_Q + ((rb * KS + ks) * 8 + i) * 32, piece);
                }
            }
            barrier();

            float m_run[RB];
            float l_run[RB];
            simd<float, 128> acc[RB][2];
#pragma unroll
            for (int j = 0; j < RB; ++j)
            {
                m_run[j] = NEG_INF;
                l_run[j] = 0.0f;
                acc[j][0] = 0.0f;
                acc[j][1] = 0.0f;
            }

            for (int64_t kb = k_begin; kb < k_end; kb += BK)
            {
                // Scores for this thread's 16 keys, all rows. The transposed
                // 32-bit 2D load of K is the VNNI B operand directly.
                simd<float, 128> sc[RB];
#pragma unroll
                for (int rb = 0; rb < RB; ++rb)
                {
                    sc[rb] = 0.0f;
                }
#pragma unroll
                for (int ks = 0; ks < KS; ++ks)
                {
                    simd<uint32_t, 128> k32 =
                        sycl::ext::intel::experimental::esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                            reinterpret_cast<const uint32_t *>(K), surf_w, surf_h, surf_w, (khh * H + ks * 16) / 2,
                            static_cast<int>(kb + 16 * t));
                    simd<bf16, 256> bk = k32.template bit_cast_view<bf16>();
#pragma unroll
                    for (int rb = 0; rb < RB; ++rb)
                    {
                        simd<bf16, 128> a = slm_block_load<bf16, 128>(OFF_Q + (rb * KS + ks) * 256);
                        sc[rb] = xmx::dpas<8, 8, float, float, bf16, bf16>(sc[rb], bk, a);
                    }
                }
#pragma unroll
                for (int rb = 0; rb < RB; ++rb)
                {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        simd<float, 16> row = sc[rb].template select<16, 1>(i * 16);
                        slm_block_store<float, 16>(OFF_S + ((rb * 8 + i) * BK + 16 * t) * 4, row);
                    }
                }
                barrier();

                // Online softmax, one thread per row.
#pragma unroll
                for (int j = 0; j < RB; ++j)
                {
                    const int m = t + j * NT;
                    const int64_t row_end = mbase + m < live ? M0 + (mbase + m) / G : 0;
                    const int64_t lim = (row_end < k_end ? row_end : k_end) - kb;
                    const int nvalid = lim <= 0 ? 0 : (lim >= BK ? BK : static_cast<int>(lim));
                    simd<float, BK> srow = slm_block_load<float, BK>(OFF_S + m * BK * 4);
                    simd<int, BK> idx(0, 1);
                    srow.merge(simd<float, BK>(NEG_INF), idx >= nvalid);
                    float alpha = 1.0f;
                    simd<float, BK> pr = 0.0f;
                    if (nvalid > 0)
                    {
                        const float tile_max = hmax<float>(srow);
                        const float m_new = m_run[j] > tile_max ? m_run[j] : tile_max;
                        simd<float, 1> shift = m_run[j] - m_new;
                        alpha = exp(shift)[0];
                        pr = exp(srow - m_new);
                        l_run[j] = l_run[j] * alpha + reduce<float>(pr, std::plus<>());
                        m_run[j] = m_new;
                    }
                    simd<bf16, BK> ph = pr;
                    const simd<float, BK> r1 = pr - simd<float, BK>(ph);
                    simd<bf16, BK> pm = r1;
                    simd<bf16, BK> pl = r1 - simd<float, BK>(pm);
                    const int rb = m / 8, i = m % 8;
#pragma unroll
                    for (int kstep = 0; kstep < PK; ++kstep)
                    {
                        const uint32_t off = ((rb * PK + kstep) * 8 + i) * 32;
                        simd<bf16, 16> hpart = ph.template select<16, 1>(kstep * 16);
                        simd<bf16, 16> mpart = pm.template select<16, 1>(kstep * 16);
                        simd<bf16, 16> lpart = pl.template select<16, 1>(kstep * 16);
                        slm_block_store<bf16, 16>(OFF_PH + off, hpart);
                        slm_block_store<bf16, 16>(OFF_PM + off, mpart);
                        slm_block_store<bf16, 16>(OFF_PL + off, lpart);
                    }
                    slm_scalar_store<float>(OFF_A + m * 4, alpha);
                }
                barrier();

                // P.V for this thread's 32 output dims, all rows.
#pragma unroll
                for (int rb = 0; rb < RB; ++rb)
                {
                    simd<float, 8> a8 = slm_block_load<float, 8>(OFF_A + rb * 32);
                    simd<float, 128> rescale = a8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                    acc[rb][0] *= rescale;
                    acc[rb][1] *= rescale;
                }
#pragma unroll
                for (int kstep = 0; kstep < PK; ++kstep)
                {
#pragma unroll
                    for (int nb = 0; nb < 2; ++nb)
                    {
                        simd<bf16, 256> bv =
                            sycl::ext::intel::experimental::esimd::lsc_load_2d<bf16, 16, 16, 1, false, true>(
                                V, surf_w, surf_h, surf_w, khh * H + 32 * t + 16 * nb,
                                static_cast<int>(kb + 16 * kstep));
#pragma unroll
                        for (int rb = 0; rb < RB; ++rb)
                        {
                            const uint32_t off = (rb * PK + kstep) * 256;
                            simd<bf16, 128> ah = slm_block_load<bf16, 128>(OFF_PH + off);
                            simd<bf16, 128> am = slm_block_load<bf16, 128>(OFF_PM + off);
                            simd<bf16, 128> al = slm_block_load<bf16, 128>(OFF_PL + off);
                            acc[rb][nb] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[rb][nb], bv, ah);
                            acc[rb][nb] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[rb][nb], bv, am);
                            acc[rb][nb] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[rb][nb], bv, al);
                        }
                    }
                }
                barrier();
            }

#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
            {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const int m = mbase + rb * 8 + i;
                    if (m < live && k_begin < M0 + m / G)
                    {
                        const int r = m / G, g = m % G;
                        float *dst = P + ((static_cast<int64_t>(r) * n + khh * G + g) * ns + s) * stride;
                        simd<float, 16> v0 = acc[rb][0].template select<16, 1>(i * 16);
                        simd<float, 16> v1 = acc[rb][1].template select<16, 1>(i * 16);
                        v0.copy_to(dst + 32 * t);
                        v1.copy_to(dst + 32 * t + 16);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < RB; ++j)
            {
                const int m = mbase + t + j * NT;
                if (m < live && k_begin < M0 + m / G)
                {
                    const int r = m / G, g = m % G;
                    float *dst = P + ((static_cast<int64_t>(r) * n + khh * G + g) * ns + s) * stride;
                    dst[H] = m_run[j];
                    dst[H + 1] = l_run[j];
                }
            }
        });
}

template <int G>
void qwen_xmx_exact(sycl::queue &q, const QwenXmxParams &p)
{
    // Up to 32 rows per work-group: past that, the SLM a group needs halves
    // the groups resident per Xe-core, which costs more than re-reading K/V
    // from L2 for a second row group.
    const int live = p.rows * G;
    switch ((std::min(live, 32) + 7) / 8)
    {
    case 1:
        qwen_xmx_group<G, 1>(q, p);
        break;
    case 2:
        qwen_xmx_group<G, 2>(q, p);
        break;
    case 3:
        qwen_xmx_group<G, 3>(q, p);
        break;
    default:
        qwen_xmx_group<G, 4>(q, p);
        break;
    }
}

void qwen_xmx_attn(sycl::queue &q, const QwenXmxParams &p)
{
    if (p.rows < 1)
    {
        return;
    }
    if (p.split < 128 || p.split % 128 != 0)
    {
        throw std::invalid_argument("qwen_xmx_attn: split must be a multiple of 128 keys");
    }
    if (p.G == 4)
    {
        qwen_xmx_exact<4>(q, p);
    }
    else if (p.G == 6)
    {
        qwen_xmx_exact<6>(q, p);
    }
    else
    {
        throw std::invalid_argument("qwen_xmx_attn supports only exact GQA4/GQA6");
    }
}

} // namespace esimd
} // namespace gpu
} // namespace oracle
