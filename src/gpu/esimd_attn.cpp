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

} // namespace esimd
} // namespace gpu
} // namespace oracle
