// The GEMM-class reduction order of the oracle, and its two executions.
//
// dot8(a, b, n) = 8 interleaved accumulator lanes, each accumulating with the
// IEEE-754 fused multiply-add (lane l takes elements i ≡ l mod 8):
//     lane_l = fma(a[i], b[i], lane_l)      for i = l, l+8, l+16, …
// combined in the fixed tree
//     ((l0+l1) + (l2+l3)) + ((l4+l5) + (l6+l7))
// plus a sequential fma tail for n mod 8 leftovers.
//
// The AVX-512 path (_mm512_fmadd_pd) and the scalar path (std::fma) execute
// the SAME abstract operation sequence — fma and add are exactly specified by
// IEEE 754, so the two paths are bitwise identical on any platform; the ISA
// only affects speed. Explicit fma here does not conflict with
// -ffp-contract=off, which only stops the COMPILER from fusing plain a*b+c
// expressions on its own.
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace simd
{

    // set once at startup (--kernels scalar); read-only afterwards
    inline bool &force_scalar()
    {
        static bool v = false;
        return v;
    }

    inline bool avx512_compiled()
    {
#if defined(__AVX512F__)
        return true;
#else
        return false;
#endif
    }

    inline double dot8_scalar(const double *a, const double *b, int64_t n)
    {
        double l0 = 0, l1 = 0, l2 = 0, l3 = 0, l4 = 0, l5 = 0, l6 = 0, l7 = 0;
        int64_t i = 0;
        for (; i + 8 <= n; i += 8)
        {
            l0 = std::fma(a[i + 0], b[i + 0], l0);
            l1 = std::fma(a[i + 1], b[i + 1], l1);
            l2 = std::fma(a[i + 2], b[i + 2], l2);
            l3 = std::fma(a[i + 3], b[i + 3], l3);
            l4 = std::fma(a[i + 4], b[i + 4], l4);
            l5 = std::fma(a[i + 5], b[i + 5], l5);
            l6 = std::fma(a[i + 6], b[i + 6], l6);
            l7 = std::fma(a[i + 7], b[i + 7], l7);
        }
        double tail = 0;
        for (; i < n; ++i)
            tail = std::fma(a[i], b[i], tail);
        return (((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))) + tail;
    }

#if defined(__AVX512F__)
    inline double dot8_avx512(const double *a, const double *b, int64_t n)
    {
        __m512d acc = _mm512_setzero_pd();
        int64_t i = 0;
        for (; i + 8 <= n; i += 8)
            acc = _mm512_fmadd_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(b + i), acc);
        alignas(64) double l[8];
        _mm512_store_pd(l, acc);
        double tail = 0;
        for (; i < n; ++i)
            tail = std::fma(a[i], b[i], tail);
        return (((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))) + tail;
    }
#endif

    inline double dot8(const double *a, const double *b, int64_t n)
    {
#if defined(__AVX512F__)
        if (!force_scalar())
            return dot8_avx512(a, b, n);
#endif
        return dot8_scalar(a, b, n);
    }

#if defined(__AVX512F__)
    // 4-row x 2-column register tile of dot8s: out[r*2 + c] = dot8(w_r, x_c, n).
    // Every output element keeps its own 8-lane fma chain in exactly dot8's
    // order — the tile only SHARES the w/x vector loads across elements
    // (12 fmas per 6 loads instead of 1 per 2, and x streams once per 4 rows),
    // so the results are bitwise identical to eight separate dot8 calls.
    inline void dot8_tile42_avx512(const double *const w[4], const double *x0,
                                   const double *x1, int64_t n, double out[8])
    {
        __m512d a00 = _mm512_setzero_pd(), a01 = _mm512_setzero_pd();
        __m512d a10 = _mm512_setzero_pd(), a11 = _mm512_setzero_pd();
        __m512d a20 = _mm512_setzero_pd(), a21 = _mm512_setzero_pd();
        __m512d a30 = _mm512_setzero_pd(), a31 = _mm512_setzero_pd();
        int64_t i = 0;
        for (; i + 8 <= n; i += 8)
        {
            const __m512d xv0 = _mm512_loadu_pd(x0 + i);
            const __m512d xv1 = _mm512_loadu_pd(x1 + i);
            __m512d wv = _mm512_loadu_pd(w[0] + i);
            a00 = _mm512_fmadd_pd(wv, xv0, a00);
            a01 = _mm512_fmadd_pd(wv, xv1, a01);
            wv = _mm512_loadu_pd(w[1] + i);
            a10 = _mm512_fmadd_pd(wv, xv0, a10);
            a11 = _mm512_fmadd_pd(wv, xv1, a11);
            wv = _mm512_loadu_pd(w[2] + i);
            a20 = _mm512_fmadd_pd(wv, xv0, a20);
            a21 = _mm512_fmadd_pd(wv, xv1, a21);
            wv = _mm512_loadu_pd(w[3] + i);
            a30 = _mm512_fmadd_pd(wv, xv0, a30);
            a31 = _mm512_fmadd_pd(wv, xv1, a31);
        }
        auto hsum = [](__m512d v)
        {
            alignas(64) double l[8];
            _mm512_store_pd(l, v);
            return (((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7])));
        };
        const __m512d accs[8] = {a00, a01, a10, a11, a20, a21, a30, a31};
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 2; ++c)
            {
                double tail = 0;
                const double *x = c ? x1 : x0;
                for (int64_t j = i; j < n; ++j)
                    tail = std::fma(w[r][j], x[j], tail);
                out[r * 2 + c] = hsum(accs[size_t(r * 2 + c)]) + tail;
            }
    }
#endif

} // namespace simd
