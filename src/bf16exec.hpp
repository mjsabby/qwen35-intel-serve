// --exec bf16: a fast bf16 EXECUTION ENGINE for the qwen3_5 dense text path —
// the CPU precursor of a GPU (bf16-native) port, and the first candidate
// implementation refereed by this repo's own oracle.
//
// Numerics class (deliberately the same as a bf16 GPU engine):
//   * weights are the checkpoint's bf16 bits, read straight from the mmap
//     (no f64 conversion); non-GEMM parameters round to bf16 exactly as
//     from_pretrained(dtype=bfloat16) would
//   * activations live on the bf16 grid, rounded at the same materialization
//     points as the oracle's --dtype bf16 --attn flash contract
//   * GEMMs run as vdpbf16ps (AVX512-BF16): bf16 pair-products accumulated in
//     f32, fixed 16-lane + pair order per output element
//   * everything between materializations (norms, softmax, silu/sigmoid/
//     softplus, rope, the delta-rule scan) computes in f32
//
// This path is NOT the referee: it is deterministic on a given machine (fixed
// reduction orders, thread-count independent) but makes no cross-ISA bitwise
// claim. Its correctness metric is closeness to the oracle's
// --dtype bf16 --attn flash contract (py/diff_lp.py: ulp distances on the
// bf16 grid, argmax agreement) — exactly how a GPU port will be judged.
#pragma once

#include "qwen35.hpp"

namespace qwen35bf16
{

    inline float bf16f(uint16_t v)
    {
        uint32_t b = uint32_t(v) << 16;
        float f;
        std::memcpy(&f, &b, 4);
        return f;
    }
    inline uint16_t f32_to_bf16(float f)
    { // RNE; values here are normally already on the bf16 grid (exact)
        uint32_t u;
        std::memcpy(&u, &f, 4);
        if ((u & 0x7fffffffu) > 0x7f800000u)
            return uint16_t((u >> 16) | 0x0040); // quiet NaN
        return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    inline float rndb(float x) { return bf16f(f32_to_bf16(x)); } // round to bf16 grid

    inline const uint16_t *wbits(const st::Tensor &t, int64_t elem_off)
    {
        if (t.dtype != st::DType::BF16)
            throw std::runtime_error(t.name + ": --exec bf16 needs bf16 gemm weights");
        return reinterpret_cast<const uint16_t *>(t.data) + elem_off;
    }

    // f32 exp for the CANDIDATE engine: Cephes-style degree-6 polynomial with
    // scalef-based 2^n reconstruction (~2 f32 ulp) — the referee paths keep
    // their exactly-rounded f64 cores; this engine trades those last ulps for
    // ~4x on every silu/sigmoid/softmax/decay call (they were 1.7% of the
    // forward through fmath::exp). Scalar and 16-wide forms execute the same
    // op sequence per lane (fmaf), so results are lane-position independent.
    inline float exp_poly1(float x)
    {
        // clamp keeps |n| <= 126 so 2^n is a normal float constructed from
        // exponent bits (no libm ldexpf); the magic-number add is RNE rounding
        x = std::min(87.33f, std::max(-87.33f, x));
        const float n = (std::fmaf(x, 1.44269504089f, 12582912.0f)) - 12582912.0f;
        float r = std::fmaf(n, -0.693359375f, x);
        r = std::fmaf(n, 2.12194440e-4f, r);
        float p = 1.9875691500e-4f;
        p = std::fmaf(p, r, 1.3981999507e-3f);
        p = std::fmaf(p, r, 8.3334519073e-3f);
        p = std::fmaf(p, r, 4.1665795894e-2f);
        p = std::fmaf(p, r, 1.6666665459e-1f);
        p = std::fmaf(p, r, 5.0000001201e-1f);
        p = std::fmaf(p * r, r, r) + 1.0f;
        const uint32_t sb = uint32_t(int32_t(n) + 127) << 23;
        float scale;
        std::memcpy(&scale, &sb, 4);
        return p * scale;
    }
#if defined(__AVX512F__)
    inline __m512 exp_poly16(__m512 x)
    {
        x = _mm512_min_ps(_mm512_set1_ps(87.33f),
                          _mm512_max_ps(_mm512_set1_ps(-87.33f), x));
        const __m512 mg = _mm512_set1_ps(12582912.0f);
        const __m512 n = _mm512_sub_ps(
            _mm512_fmadd_ps(x, _mm512_set1_ps(1.44269504089f), mg), mg);
        __m512 r = _mm512_fmadd_ps(n, _mm512_set1_ps(-0.693359375f), x);
        r = _mm512_fmadd_ps(n, _mm512_set1_ps(2.12194440e-4f), r);
        __m512 p = _mm512_set1_ps(1.9875691500e-4f);
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
        p = _mm512_add_ps(_mm512_fmadd_ps(_mm512_mul_ps(p, r), r, r),
                          _mm512_set1_ps(1.0f));
        return _mm512_scalef_ps(p, n);
    }
#endif

    inline float expf32(float x) { return exp_poly1(x); }
    inline float siluf(float x) { return x / (1.0f + exp_poly1(-x)); }
    inline float sigmoidf(float x) { return 1.0f / (1.0f + exp_poly1(-x)); }
    inline float softplusf(float x)
    { // torch threshold semantics; log1p core stays exact (rare, tiny counts)
        return x > 20.0f ? x : float(fmath::log1p(double(exp_poly1(x))));
    }

    // in-place batched forms (16-wide + same-sequence scalar tail)
    inline void vexp(float *x, int64_t n)
    {
        int64_t i = 0;
#if defined(__AVX512F__)
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(x + i, exp_poly16(_mm512_loadu_ps(x + i)));
#endif
        for (; i < n; ++i)
            x[i] = exp_poly1(x[i]);
    }
    inline void vsilu(const float *x, float *y, int64_t n)
    {
        int64_t i = 0;
#if defined(__AVX512F__)
        const __m512 one = _mm512_set1_ps(1.0f);
        for (; i + 16 <= n; i += 16)
        {
            const __m512 v = _mm512_loadu_ps(x + i);
            const __m512 e = exp_poly16(_mm512_sub_ps(_mm512_setzero_ps(), v));
            _mm512_storeu_ps(y + i, _mm512_div_ps(v, _mm512_add_ps(one, e)));
        }
#endif
        for (; i < n; ++i)
            y[i] = x[i] / (1.0f + exp_poly1(-x[i]));
    }
    inline void vsigmoid(const float *x, float *y, int64_t n)
    {
        int64_t i = 0;
#if defined(__AVX512F__)
        const __m512 one = _mm512_set1_ps(1.0f);
        for (; i + 16 <= n; i += 16)
        {
            const __m512 e =
                exp_poly16(_mm512_sub_ps(_mm512_setzero_ps(), _mm512_loadu_ps(x + i)));
            _mm512_storeu_ps(y + i, _mm512_div_ps(one, _mm512_add_ps(one, e)));
        }
#endif
        for (; i < n; ++i)
            y[i] = 1.0f / (1.0f + exp_poly1(-x[i]));
    }

#if defined(__AVX512BF16__)
    // fused a[i] = rndb(a[i] + b[i]) via VCVTNEPS2BF16 (RNE; input denormals
    // flush to zero — activations never reach f32-denormal range here)
    inline void vadd_rndb(float *a, const float *b, int64_t n)
    {
        int64_t i = 0;
        for (; i + 16 <= n; i += 16)
        {
            const __m512 sum =
                _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
            const __m256i bb = (__m256i)_mm512_cvtneps_pbh(sum);
            _mm512_storeu_ps(
                a + i, _mm512_castsi512_ps(
                           _mm512_slli_epi32(_mm512_cvtepu16_epi32(bb), 16)));
        }
        for (; i < n; ++i)
            a[i] = rndb(a[i] + b[i]);
    }
    // xb[i] = bf16( rndb(g[i]) * u[i] ) — the MLP act materialization chain
    inline void vmulpack(const float *g, const float *u, uint16_t *xb, int64_t n)
    {
        int64_t i = 0;
        for (; i + 16 <= n; i += 16)
        {
            const __m256i gb = (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(g + i));
            const __m512 gr = _mm512_castsi512_ps(
                _mm512_slli_epi32(_mm512_cvtepu16_epi32(gb), 16));
            const __m512 pr = _mm512_mul_ps(gr, _mm512_loadu_ps(u + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(xb + i),
                                (__m256i)_mm512_cvtneps_pbh(pr));
        }
        for (; i < n; ++i)
            xb[i] = f32_to_bf16(rndb(g[i]) * u[i]);
    }
#else
    inline void vadd_rndb(float *a, const float *b, int64_t n)
    {
        for (int64_t i = 0; i < n; ++i)
            a[i] = rndb(a[i] + b[i]);
    }
    inline void vmulpack(const float *g, const float *u, uint16_t *xb, int64_t n)
    {
        for (int64_t i = 0; i < n; ++i)
            xb[i] = f32_to_bf16(rndb(g[i]) * u[i]);
    }
#endif

    // ---------------------------------------------------------------- bf16 gemm

    // one dot: sum over pairs, f32 accumulate — the engine's reduction order:
    // 16 f32 lanes, lane j accumulating bf16 pairs (2j, 2j+1) of each 32-element
    // step via vdpbf16ps, combined in a fixed tree; f32 fma tail for n % 32.
#if defined(__AVX512BF16__)
    inline float bdot(const uint16_t *w, const uint16_t *x, int64_t n)
    {
        __m512 acc = _mm512_setzero_ps();
        int64_t i = 0;
        for (; i + 32 <= n; i += 32)
            acc = _mm512_dpbf16_ps(
                acc, (__m512bh)_mm512_loadu_si512(w + i),
                (__m512bh)_mm512_loadu_si512(x + i));
        alignas(64) float l[16];
        _mm512_store_ps(l, acc);
        float s = (((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))) +
                  (((l[8] + l[9]) + (l[10] + l[11])) + ((l[12] + l[13]) + (l[14] + l[15])));
        float tail = 0;
        for (; i < n; ++i)
            tail = std::fmaf(bf16f(w[i]), bf16f(x[i]), tail);
        return s + tail;
    }
#else
    inline float bdot(const uint16_t *w, const uint16_t *x, int64_t n)
    { // portable fallback (plain f32 fma chain; not bit-matched to the hw path)
        float acc = 0;
        for (int64_t i = 0; i < n; ++i)
            acc = std::fmaf(bf16f(w[i]), bf16f(x[i]), acc);
        return acc;
    }
#endif

#if defined(__AVX512BF16__)
    // R x C register tile sharing w/x vector loads (structure mirrors the f64
    // dot8 tile); out[r*C + c] = bdot(w_r, x_c, n)
    template <int R, int C>
    inline void bdot_tile(const uint16_t *const w[], const uint16_t *const x[], int64_t n,
                          float *out)
    {
        __m512 acc[R][C];
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c)
                acc[r][c] = _mm512_setzero_ps();
        int64_t i = 0;
        for (; i + 32 <= n; i += 32)
        {
            __m512bh xv[C];
            for (int c = 0; c < C; ++c)
                xv[c] = (__m512bh)_mm512_loadu_si512(x[c] + i);
            for (int r = 0; r < R; ++r)
            {
                const __m512bh wv = (__m512bh)_mm512_loadu_si512(w[r] + i);
                for (int c = 0; c < C; ++c)
                    acc[r][c] = _mm512_dpbf16_ps(acc[r][c], wv, xv[c]);
            }
        }
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c)
            {
                alignas(64) float l[16];
                _mm512_store_ps(l, acc[r][c]);
                float s =
                    (((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))) +
                    (((l[8] + l[9]) + (l[10] + l[11])) + ((l[12] + l[13]) + (l[14] + l[15])));
                float tail = 0;
                for (int64_t j = i; j < n; ++j)
                    tail = std::fmaf(bf16f(w[r][j]), bf16f(x[c][j]), tail);
                out[r * C + c] = s + tail;
            }
    }
#endif

    // Y_f32[t, o] = rndb( sum_i W_bf16[o, i] * X_bf16[t, i] ); weights straight
    // from the checkpoint mmap; the output rounding IS the materialization
    // point, fused into the write (no separate rounding pass/region).
    inline void gemm_b(const st::Tensor &W, int64_t base, const uint16_t *X, float *Y,
                       int64_t T, int64_t in, int64_t out)
    {
        constexpr int R = 5, C = 5;
        // tiny gemms (the nvh-row b/a projections) run serial — a parallel
        // region would be pure barrier overhead
#pragma omp parallel for schedule(static) if (out * T * in > (1 << 22))
        for (int64_t ob = 0; ob < (out + R - 1) / R; ++ob)
        {
            const int64_t o0 = ob * R, nr = std::min<int64_t>(R, out - o0);
            const uint16_t *wr[R];
            for (int64_t r = 0; r < nr; ++r)
                wr[r] = wbits(W, base + (o0 + r) * in);
            int64_t t = 0;
#if defined(__AVX512BF16__)
            if (nr == R)
            {
                const uint16_t *xc[C];
                float tile[R * C];
                for (; t + C <= T; t += C)
                {
                    for (int64_t c = 0; c < C; ++c)
                        xc[c] = X + (t + c) * in;
                    bdot_tile<R, C>(wr, xc, in, tile);
                    for (int64_t r = 0; r < R; ++r)
                        for (int64_t c = 0; c < C; ++c)
                            Y[(t + c) * out + o0 + r] = rndb(tile[r * C + c]);
                }
            }
#endif
            for (; t < T; ++t)
                for (int64_t r = 0; r < nr; ++r)
                    Y[t * out + o0 + r] = rndb(bdot(wr[r], X + t * in, in));
        }
    }

    // several gemms sharing the same X (q|k|v, gate|up, in_qkv|z|b|a), executed
    // in ONE parallel region over the concatenated row-block space — same
    // per-element results as separate gemm_b calls, ~4x fewer region barriers
    // per layer and better load balance
    struct GemmJob
    {
        const st::Tensor *W;
        int64_t base;
        float *Y;
        int64_t out;
    };

    inline void gemm_b_multi(const GemmJob *jobs, int nj, const uint16_t *X, int64_t T,
                             int64_t in)
    {
        constexpr int R = 5, C = 5;
        int64_t nb[8], pre[9];
        pre[0] = 0;
        for (int j = 0; j < nj; ++j)
        {
            nb[j] = (jobs[j].out + R - 1) / R;
            pre[j + 1] = pre[j] + nb[j];
        }
        const int64_t total = pre[nj];
#pragma omp parallel for schedule(static)
        for (int64_t b = 0; b < total; ++b)
        {
            int j = 0;
            while (b >= pre[j + 1])
                ++j;
            const GemmJob &g = jobs[j];
            const int64_t ob = b - pre[j];
            const int64_t o0 = ob * R, nr = std::min<int64_t>(R, g.out - o0);
            const uint16_t *wr[R];
            for (int64_t r = 0; r < nr; ++r)
                wr[r] = wbits(*g.W, g.base + (o0 + r) * in);
            int64_t t = 0;
#if defined(__AVX512BF16__)
            if (nr == R)
            {
                const uint16_t *xc[C];
                float tile[R * C];
                for (; t + C <= T; t += C)
                {
                    for (int64_t c = 0; c < C; ++c)
                        xc[c] = X + (t + c) * in;
                    bdot_tile<R, C>(wr, xc, in, tile);
                    for (int64_t r = 0; r < R; ++r)
                        for (int64_t c = 0; c < C; ++c)
                            g.Y[(t + c) * g.out + o0 + r] = rndb(tile[r * C + c]);
                }
            }
#endif
            for (; t < T; ++t)
                for (int64_t r = 0; r < nr; ++r)
                    g.Y[t * g.out + o0 + r] = rndb(bdot(wr[r], X + t * in, in));
        }
    }

    // ---------------------------------------------------------------- f32 helpers

    inline void pack_bf16(const float *x, int64_t n, uint16_t *dst)
    { // values are already on the bf16 grid — exact narrowing
#pragma omp parallel for schedule(static) if (n > (1 << 18))
        for (int64_t i = 0; i < n; ++i)
            dst[i] = f32_to_bf16(x[i]);
    }

    // load a small parameter vector, rounded to bf16 (the from_pretrained cast)
    inline void load_par(const st::Tensor &t, int64_t base, int64_t n, float *dst)
    {
        std::vector<double> tmp(static_cast<size_t>(n));
        qwen35::load_vec(t, base, n, tmp.data(), prec::Dtype::BF16);
        for (int64_t i = 0; i < n; ++i)
            dst[i] = float(tmp[size_t(i)]);
    }

    // zero-centered RMSNorm, f32 internals, bf16-rounded output; optionally
    // emits the packed bf16 bits in the same pass (fused pack for the next gemm)
    inline void rms1p_rows(const float *X, const float *w, float eps, float *Y,
                           int64_t rows, int64_t dim, uint16_t *packed = nullptr)
    {
#pragma omp parallel for schedule(static) if (rows > 8)
        for (int64_t r = 0; r < rows; ++r)
        {
            const float *x = X + r * dim;
            float *y = Y + r * dim;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            int64_t i = 0;
            for (; i + 4 <= dim; i += 4)
            {
                a0 += x[i] * x[i];
                a1 += x[i + 1] * x[i + 1];
                a2 += x[i + 2] * x[i + 2];
                a3 += x[i + 3] * x[i + 3];
            }
            float tail = 0;
            for (; i < dim; ++i)
                tail += x[i] * x[i];
            const float ms = (((a0 + a1) + (a2 + a3)) + tail) / float(dim) + eps;
            const float r5 = 1.0f / std::sqrt(ms);
            for (i = 0; i < dim; ++i)
            {
                const uint16_t b = f32_to_bf16((x[i] * r5) * (1.0f + w[i]));
                y[i] = bf16f(b);
                if (packed)
                    packed[r * dim + i] = b;
            }
        }
    }

    inline void l2norm_f32(float *x, int64_t dim)
    {
        float acc = 0;
        for (int64_t i = 0; i < dim; ++i)
            acc += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(acc + 1e-6f);
        for (int64_t i = 0; i < dim; ++i)
            x[i] = x[i] * inv;
    }

    // ---------------------------------------------------------------- forward

    inline std::vector<double> forward(const qwen35::Config &c, qwen35::Weights &w,
                                       const std::vector<int64_t> &ids,
                                       qwen35::ForwardHooks *hooks = nullptr)
    {
        using qwen35::RopeTable;
        if (c.moe())
            throw std::runtime_error("--exec bf16: MoE checkpoints not supported yet");
        const int64_t T = int64_t(ids.size()), H = c.hidden_size, V = c.vocab_size;
        const int64_t L = c.num_hidden_layers, D = c.head_dim;
        const int64_t nq = c.num_attention_heads, nkv = c.num_key_value_heads;
        const int64_t groups = nq / nkv, I = c.intermediate_size;
        const int64_t Kd = c.gdn_key_dim(), Vd = c.gdn_value_dim(), Cd = c.gdn_conv_dim();
        const int64_t nkh = c.linear_num_key_heads, nvh = c.linear_num_value_heads;
        const int64_t dk = c.linear_key_head_dim, dv = c.linear_value_head_dim;
        const int64_t rep = nvh / nkh;
        for (int64_t id : ids)
            if (id < 0 || id >= V)
                throw std::runtime_error("token id out of range");

        // f32 rope tables on the stock f32 grid (compat chain of the oracle)
        RopeTable rt64 = qwen35::build_rope_table(c, T, /*f32_compat=*/true);
        const int64_t half = rt64.rot / 2;
        std::vector<float> rc(rt64.cos.size()), rs(rt64.sin.size());
        for (size_t i = 0; i < rc.size(); ++i)
        {
            rc[i] = float(rt64.cos[i]);
            rs[i] = float(rt64.sin[i]);
        }

        // hidden stream: f32 values on the bf16 grid
        std::vector<float> h(size_t(T * H));
        for (int64_t t = 0; t < T; ++t)
        {
            const uint16_t *e = wbits(*w.embed, ids[size_t(t)] * H);
            for (int64_t j = 0; j < H; ++j)
                h[size_t(t * H + j)] = bf16f(e[j]);
        }
        auto emit = [&](int64_t idx)
        {
            if (!hooks)
                return;
            std::vector<double> tmp(h.begin(), h.end());
            hooks->on_hidden(idx, tmp.data(), H);
        };
        emit(0);

        std::vector<float> xn(size_t(T * H)), mix(size_t(T * H)), m(size_t(T * H));
        std::vector<uint16_t> xb(size_t(T * std::max({H, I, nq * D, Vd})));
        std::vector<float> lnw(static_cast<size_t>(H)), nw(static_cast<size_t>(D));
        std::vector<float> QG(size_t(T * nq * 2 * D)), K(size_t(T * nkv * D)),
            Vv(size_t(T * nkv * D)), O(size_t(T * nq * D));
        std::vector<float> G(size_t(T * I)), U(size_t(T * I));
        std::vector<float> qkv(size_t(T * Cd)), z(size_t(T * Vd)), bb(size_t(T * nvh)),
            aa(size_t(T * nvh)), core(size_t(T * nvh * dv));
        std::vector<float> Q(size_t(T * nq * D)), Gt(size_t(T * nq * D));
        std::vector<float> conv(size_t(T * Cd)), cw(size_t(Cd * c.linear_conv_kernel_dim));
        std::vector<float> q(size_t(T * nkh * dk)), k(size_t(T * nkh * dk)),
            v(size_t(T * nvh * dv)), beta(size_t(T * nvh)), g(size_t(T * nvh));

        auto rope1 = [&](float *x, int64_t t)
        { // f32 rope on the first `rot` dims, one bf16 rounding per element
            const float *co = &rc[size_t(t * half)], *si = &rs[size_t(t * half)];
            for (int64_t j = 0; j < half; ++j)
            {
                const float lo = x[j], hi = x[j + half];
                x[j] = rndb(lo * co[j] - hi * si[j]);
                x[j + half] = rndb(hi * co[j] + lo * si[j]);
            }
        };

        for (int64_t li = 0; li < L; ++li)
        {
            const qwen35::LayerWeights &lw = w.layers[size_t(li)];
            load_par(*lw.input_ln, 0, H, lnw.data());
            rms1p_rows(h.data(), lnw.data(), float(c.rms_norm_eps), xn.data(), T, H,
                       xb.data());

            if (c.layer_is_linear(li))
            { // ---- gated DeltaNet, f32 scan
                const GemmJob gj[4] = {{lw.in_qkv, 0, qkv.data(), Cd},
                                       {lw.in_z, 0, z.data(), Vd},
                                       {lw.in_b, 0, bb.data(), nvh},
                                       {lw.in_a, 0, aa.data(), nvh}};
                gemm_b_multi(gj, 4, xb.data(), T, H);
                // conv (bf16-rounded output) + silu
                load_par(*lw.conv_w, 0, Cd * c.linear_conv_kernel_dim, cw.data());
                const int64_t Kk = c.linear_conv_kernel_dim;
#pragma omp parallel for schedule(static)
                for (int64_t ch = 0; ch < Cd; ++ch)
                {
                    const float *wc = &cw[size_t(ch * Kk)];
                    for (int64_t t = 0; t < T; ++t)
                    {
                        float acc = 0;
                        for (int64_t j = 0; j < Kk; ++j)
                        {
                            const int64_t src = t - (Kk - 1) + j;
                            if (src >= 0)
                                acc += wc[j] * qkv[size_t(src * Cd + ch)];
                        }
                        conv[size_t(t * Cd + ch)] = rndb(siluf(rndb(acc)));
                    }
                }
                // split, l2norm, decay params, per-head f32 scan
                const float qscale = 1.0f / std::sqrt(float(dk));
#pragma omp parallel for schedule(static) collapse(2)
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t hh = 0; hh < nkh; ++hh)
                    {
                        float *qp = &q[size_t((t * nkh + hh) * dk)];
                        float *kp = &k[size_t((t * nkh + hh) * dk)];
                        std::memcpy(qp, &conv[size_t(t * Cd + hh * dk)], size_t(dk) * 4);
                        std::memcpy(kp, &conv[size_t(t * Cd + Kd + hh * dk)], size_t(dk) * 4);
                        l2norm_f32(qp, dk);
                        l2norm_f32(kp, dk);
                        for (int64_t d = 0; d < dk; ++d)
                            qp[d] *= qscale;
                    }
#pragma omp parallel for schedule(static)
                for (int64_t t = 0; t < T; ++t)
                    std::memcpy(&v[size_t(t * nvh * dv)], &conv[size_t(t * Cd + 2 * Kd)],
                                size_t(Vd) * 4);
                std::vector<float> Alog(static_cast<size_t>(nvh)), dtb(static_cast<size_t>(nvh));
                load_par(*lw.A_log, 0, nvh, Alog.data());
                load_par(*lw.dt_bias, 0, nvh, dtb.data());
                for (int64_t j = 0; j < T * nvh; ++j)
                {
                    const int64_t hh = j % nvh;
                    beta[size_t(j)] = sigmoidf(bb[size_t(j)]);
                    g[size_t(j)] = -expf32(Alog[size_t(hh)]) *
                                   softplusf(aa[size_t(j)] + dtb[size_t(hh)]);
                }
#pragma omp parallel for schedule(static)
                for (int64_t hv = 0; hv < nvh; ++hv)
                {
                    const int64_t hk = hv / rep;
                    std::vector<float> qh(size_t(T * dk)), kh(size_t(T * dk)),
                        vh(size_t(T * dv)), gh(static_cast<size_t>(T)),
                        bh(static_cast<size_t>(T)), oh(size_t(T * dv));
                    for (int64_t t = 0; t < T; ++t)
                    {
                        std::memcpy(&qh[size_t(t * dk)], &q[size_t((t * nkh + hk) * dk)],
                                    size_t(dk) * 4);
                        std::memcpy(&kh[size_t(t * dk)], &k[size_t((t * nkh + hk) * dk)],
                                    size_t(dk) * 4);
                        std::memcpy(&vh[size_t(t * dv)], &v[size_t((t * nvh + hv) * dv)],
                                    size_t(dv) * 4);
                        gh[size_t(t)] = g[size_t(t * nvh + hv)];
                        bh[size_t(t)] = beta[size_t(t * nvh + hv)];
                    }
                    auto id = [](float x)
                    { return x; };
                    struct PolyExp
                    {
                        double operator()(double v) const
                        {
                            return double(exp_poly1(float(v)));
                        }
                    };
                    qwen35::gdn_head_chunked<float, decltype(id), PolyExp>(
                        qh.data(), kh.data(), vh.data(), gh.data(), bh.data(), T, dk, dv,
                        oh.data(), id);
                    for (int64_t t = 0; t < T; ++t)
                        std::memcpy(&core[size_t((t * nvh + hv) * dv)], &oh[size_t(t * dv)],
                                    size_t(dv) * 4);
                }
                // gated norm (f32) + out_proj
                std::vector<float> gnw(static_cast<size_t>(dv));
                load_par(*lw.gdn_norm, 0, dv, gnw.data());
#pragma omp parallel for schedule(static)
                for (int64_t r = 0; r < T * nvh; ++r)
                {
                    float *x = &core[size_t(r * dv)];
                    const float *zz = &z[size_t(r * dv)];
                    float zs[512];
                    vsilu(zz, zs, dv);
                    float ss = 0;
                    for (int64_t i = 0; i < dv; ++i)
                        ss += x[i] * x[i];
                    const float r5 = 1.0f / std::sqrt(ss / float(dv) + float(c.rms_norm_eps));
                    for (int64_t i = 0; i < dv; ++i)
                        xb[size_t(r * dv + i)] =
                            f32_to_bf16((gnw[size_t(i)] * (x[i] * r5)) * zs[i]);
                }
                gemm_b(*lw.gdn_out, 0, xb.data(), mix.data(), T, Vd, H);
            }
            else
            { // ---- full attention (flash semantics: no S/P materialization)
                const GemmJob gj[3] = {{lw.q_proj, 0, QG.data(), nq * 2 * D},
                                       {lw.k_proj, 0, K.data(), nkv * D},
                                       {lw.v_proj, 0, Vv.data(), nkv * D}};
                gemm_b_multi(gj, 3, xb.data(), T, H);
                load_par(*lw.q_norm, 0, D, nw.data());
#pragma omp parallel for schedule(static) collapse(2)
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t hh2 = 0; hh2 < nq; ++hh2)
                    {
                        std::memcpy(&Q[size_t((t * nq + hh2) * D)],
                                    &QG[size_t(t * nq * 2 * D + hh2 * 2 * D)], size_t(D) * 4);
                        std::memcpy(&Gt[size_t((t * nq + hh2) * D)],
                                    &QG[size_t(t * nq * 2 * D + hh2 * 2 * D + D)],
                                    size_t(D) * 4);
                    }
                rms1p_rows(Q.data(), nw.data(), float(c.rms_norm_eps), Q.data(), T * nq, D);
                load_par(*lw.k_norm, 0, D, nw.data());
                rms1p_rows(K.data(), nw.data(), float(c.rms_norm_eps), K.data(), T * nkv, D);
#pragma omp parallel for schedule(static) collapse(2)
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t hh2 = 0; hh2 < nq; ++hh2)
                        rope1(&Q[size_t((t * nq + hh2) * D)], t);
#pragma omp parallel for schedule(static) collapse(2)
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t g2 = 0; g2 < nkv; ++g2)
                        rope1(&K[size_t((t * nkv + g2) * D)], t);
                const float scaling = 1.0f / std::sqrt(float(D));
#pragma omp parallel for schedule(static) collapse(2)
                for (int64_t hh2 = 0; hh2 < nq; ++hh2)
                    for (int64_t tq = 0; tq < T; ++tq)
                    {
                        const int64_t g2 = hh2 / groups;
                        const float *qp = &Q[size_t((tq * nq + hh2) * D)];
                        static thread_local std::vector<float> sc;
                        if (int64_t(sc.size()) < T)
                            sc.resize(static_cast<size_t>(T));
                        float mx = -HUGE_VALF;
                        for (int64_t tk = 0; tk <= tq; ++tk)
                        {
                            const float *kp = &K[size_t((tk * nkv + g2) * D)];
                            float a = 0;
                            for (int64_t d = 0; d < D; ++d)
                                a = std::fmaf(qp[d], kp[d], a);
                            a *= scaling;
                            sc[size_t(tk)] = a;
                            mx = std::max(mx, a);
                        }
                        for (int64_t tk = 0; tk <= tq; ++tk)
                            sc[size_t(tk)] -= mx;
                        vexp(sc.data(), tq + 1);
                        float sum = 0;
                        for (int64_t tk = 0; tk <= tq; ++tk)
                            sum += sc[size_t(tk)];
                        float *o = &O[size_t((tq * nq + hh2) * D)];
                        for (int64_t d = 0; d < D; ++d)
                            o[d] = 0;
                        for (int64_t tk = 0; tk <= tq; ++tk)
                        {
                            const float p = sc[size_t(tk)] / sum;
                            const float *vp = &Vv[size_t((tk * nkv + g2) * D)];
                            for (int64_t d = 0; d < D; ++d)
                                o[d] = std::fmaf(p, vp[d], o[d]);
                        }
                        const float *gt = &Gt[size_t((tq * nq + hh2) * D)];
                        uint16_t *ob = &xb[size_t((tq * nq + hh2) * D)];
                        float sg[512];
                        vsigmoid(gt, sg, D);
                        for (int64_t d = 0; d < D; ++d)
                            ob[d] = f32_to_bf16(rndb(o[d]) * rndb(sg[d]));
                    }
                gemm_b(*lw.o_proj, 0, xb.data(), mix.data(), T, nq * D, H);
            }
            vadd_rndb(h.data(), mix.data(), T * H);

            // ---- MLP
            load_par(*lw.post_attn_ln, 0, H, lnw.data());
            rms1p_rows(h.data(), lnw.data(), float(c.rms_norm_eps), xn.data(), T, H,
                       xb.data());
            const GemmJob gj[2] = {{lw.gate, 0, G.data(), I}, {lw.up, 0, U.data(), I}};
            gemm_b_multi(gj, 2, xb.data(), T, H);
#pragma omp parallel for schedule(static)
            for (int64_t j0 = 0; j0 < T * I; j0 += 8192)
            { // gemm outputs are already bf16-valued; act + product materialize
                const int64_t j1 = std::min<int64_t>(T * I, j0 + 8192);
                vsilu(&G[size_t(j0)], &G[size_t(j0)], j1 - j0);
                vmulpack(&G[size_t(j0)], &U[size_t(j0)], &xb[size_t(j0)], j1 - j0);
            }
            gemm_b(*lw.down, 0, xb.data(), m.data(), T, I, H);
            vadd_rndb(h.data(), m.data(), T * H);
            if (li < L - 1)
                emit(li + 1);
        }

        std::vector<float> fnw(static_cast<size_t>(H));
        load_par(*w.final_norm, 0, H, fnw.data());
        rms1p_rows(h.data(), fnw.data(), float(c.rms_norm_eps), h.data(), T, H,
                   xb.data());
        emit(L);
        std::vector<float> lg(size_t(T * V));
        gemm_b(w.lm_head ? *w.lm_head : *w.embed, 0, xb.data(), lg.data(), T, H, V);
        return std::vector<double>(lg.begin(), lg.end());
    }

} // namespace qwen35bf16
