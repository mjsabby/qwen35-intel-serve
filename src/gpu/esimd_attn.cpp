// ESIMD attention kernels. See esimd_attn.h.
//
// clang-format off
// ORDER IS LOAD-BEARING (per Intel/irun): <sycl/sycl.hpp> MUST precede the
// ESIMD headers, or the ESIMD kernel is silently miscompiled (NaN/segfault at
// run time, no build error). Do NOT let an include-sorter reorder this block.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
// clang-format on
#include "gpu/esimd_attn.h"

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

} // namespace esimd
} // namespace gpu
} // namespace oracle
