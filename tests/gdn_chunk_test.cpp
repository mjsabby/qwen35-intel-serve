// Gated DeltaNet prefill component test: the engine's gdn_recurrent (on the
// path the environment selects; ORACLE_GPU_GDN_CHUNK=0 pins the sequential
// column scan) against an f64 host scan of the same delta rule, on the 27B
// per-card, 9B and 0.8B head geometries. The host repeats the engine's bf16
// q/k normalization bit for bit, so the comparison isolates the scan; the
// gates are exact f64 math, so each path is charged for its own f32 gate
// rounding. Also checks that one call equals the same rows in two calls and
// that reruns are bitwise identical.
//
// Not a default ctest: it needs an Intel GPU.
#include "gpu/backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include <sycl/sycl.hpp>

namespace
{

using bf16 = sycl::ext::oneapi::bfloat16;
using oracle::gpu::Backend;
using oracle::gpu::Buf;
using oracle::gpu::view;

constexpr int kDk = 128;
constexpr int kDv = 128;
constexpr float kEps = 1e-6f;

float bf(float x)
{
    return static_cast<float>(bf16(x));
}

struct Inputs
{
    int nkh = 0, nvh = 0;
    int64_t T = 0;
    std::vector<bf16> qkv, z, b, a;
    std::vector<float> A_log, dt_bias, norm, state0; // state column-major [vh][d][j]
};

Inputs make_inputs(int nkh, int nvh, int64_t T, uint64_t seed)
{
    Inputs in;
    in.nkh = nkh;
    in.nvh = nvh;
    in.T = T;
    const int64_t Cl = 2LL * nkh * kDk + static_cast<int64_t>(nvh) * kDv;
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    in.qkv.resize(static_cast<size_t>(T * Cl));
    for (auto &v : in.qkv)
    {
        const float x = 1.5f * nd(rng);
        v = bf16(x / (1.0f + std::exp(-x))); // silu-shaped, like the conv output
    }
    in.z.resize(static_cast<size_t>(T * nvh * kDv));
    for (auto &v : in.z)
    {
        v = bf16(nd(rng));
    }
    in.b.resize(static_cast<size_t>(T * nvh));
    in.a.resize(static_cast<size_t>(T * nvh));
    for (auto &v : in.b)
    {
        v = bf16(nd(rng));
    }
    for (auto &v : in.a)
    {
        v = bf16(nd(rng));
    }
    // Mamba-style initialization: A in [1, 16], dt in [1e-3, 1e-1], so per
    // token decays of ~0.85-0.999 -- long memories, the hard case for error
    // accumulation.
    in.A_log.resize(nvh);
    in.dt_bias.resize(nvh);
    for (int h = 0; h < nvh; ++h)
    {
        in.A_log[h] = std::log(1.0f + 15.0f * ud(rng));
        const float dt = std::exp(std::log(1e-3f) + ud(rng) * (std::log(1e-1f) - std::log(1e-3f)));
        in.dt_bias[h] = dt + std::log(-std::expm1(-dt));
    }
    in.norm.resize(kDv);
    for (auto &v : in.norm)
    {
        v = 1.0f + 0.1f * nd(rng);
    }
    in.state0.resize(static_cast<size_t>(nvh) * kDk * kDv);
    for (auto &v : in.state0)
    {
        v = 0.1f * nd(rng);
    }
    return in;
}

// gdn_prep_qk's normalization, in the same f32 operations and order.
void l2norm_bf16(const bf16 *x, float *out)
{
    float red[kDk];
    for (int d = 0; d < kDk; ++d)
    {
        const float v = static_cast<float>(x[d]);
        red[d] = bf(v * v);
    }
    for (int off = kDk / 2; off > 0; off >>= 1)
    {
        for (int d = 0; d < off; ++d)
        {
            red[d] += red[d + off];
        }
    }
    const float sum = bf(red[0]);
    const float eps = bf(sum + 1.0e-6f);
    const float rn = bf(1.0f / std::sqrt(eps));
    for (int d = 0; d < kDk; ++d)
    {
        out[d] = bf(static_cast<float>(x[d]) * rn);
    }
}

// f64 scan from rows [0, T); returns raw outputs [T][nvh][dv] and the state.
void reference(const Inputs &in, std::vector<double> &raw, std::vector<double> &state)
{
    const int nkh = in.nkh, nvh = in.nvh;
    const int64_t T = in.T;
    const int64_t Kd = static_cast<int64_t>(nkh) * kDk;
    const int64_t Cl = 2 * Kd + static_cast<int64_t>(nvh) * kDv;
    const int repeat = nvh / nkh;
    const double qscale = 1.0 / std::sqrt(static_cast<double>(kDk));
    std::vector<float> qh(static_cast<size_t>(T * Kd)), kh(static_cast<size_t>(T * Kd));
    for (int64_t t = 0; t < T; ++t)
    {
        for (int h = 0; h < nkh; ++h)
        {
            l2norm_bf16(&in.qkv[t * Cl + h * kDk], &qh[(t * nkh + h) * kDk]);
            l2norm_bf16(&in.qkv[t * Cl + Kd + h * kDk], &kh[(t * nkh + h) * kDk]);
        }
    }
    raw.assign(static_cast<size_t>(T * nvh * kDv), 0.0);
    state.assign(in.state0.size(), 0.0);
    for (int vh = 0; vh < nvh; ++vh)
    {
        const int k = vh / repeat;
        std::vector<double> S(static_cast<size_t>(kDk) * kDv); // [j][d]
        for (int d = 0; d < kDv; ++d)
        {
            for (int j = 0; j < kDk; ++j)
            {
                S[j * kDv + d] = in.state0[(static_cast<size_t>(vh) * kDv + d) * kDk + j];
            }
        }
        const double A = std::exp(static_cast<double>(in.A_log[vh]));
        std::vector<double> pred(kDv), o(kDv);
        for (int64_t t = 0; t < T; ++t)
        {
            const float *kk = &kh[(t * nkh + k) * kDk];
            const float *qq = &qh[(t * nkh + k) * kDk];
            const double bv = static_cast<float>(in.b[t * nvh + vh]);
            const double beta = bf(static_cast<float>(1.0 / (1.0 + std::exp(-bv))));
            const double av = static_cast<double>(static_cast<float>(in.a[t * nvh + vh])) + in.dt_bias[vh];
            const double sp = av > 20.0 ? av : std::log1p(std::exp(av));
            const double decay = std::exp(-A * sp);
            std::fill(pred.begin(), pred.end(), 0.0);
            for (int j = 0; j < kDk; ++j)
            {
                for (int d = 0; d < kDv; ++d)
                {
                    S[j * kDv + d] *= decay;
                    pred[d] += kk[j] * S[j * kDv + d];
                }
            }
            for (int d = 0; d < kDv; ++d)
            {
                const double v = static_cast<float>(in.qkv[t * Cl + 2 * Kd + vh * kDv + d]);
                pred[d] = (v - pred[d]) * beta;
            }
            std::fill(o.begin(), o.end(), 0.0);
            for (int j = 0; j < kDk; ++j)
            {
                for (int d = 0; d < kDv; ++d)
                {
                    S[j * kDv + d] += kk[j] * pred[d];
                    o[d] += qq[j] * qscale * S[j * kDv + d];
                }
            }
            for (int d = 0; d < kDv; ++d)
            {
                raw[(t * nvh + vh) * kDv + d] = o[d];
            }
        }
        for (int d = 0; d < kDv; ++d)
        {
            for (int j = 0; j < kDk; ++j)
            {
                state[(static_cast<size_t>(vh) * kDv + d) * kDk + j] = S[j * kDv + d];
            }
        }
    }
}

// The output norm and z gate in f64 (no intermediate rounding).
std::vector<double> gated_norm(const Inputs &in, const std::vector<double> &raw)
{
    std::vector<double> out(raw.size());
    const int64_t rows = in.T * in.nvh;
    for (int64_t r = 0; r < rows; ++r)
    {
        double ss = 0.0;
        for (int d = 0; d < kDv; ++d)
        {
            const double o = bf(static_cast<float>(raw[r * kDv + d]));
            ss += o * o;
        }
        const double rn = 1.0 / std::sqrt(ss / kDv + kEps);
        for (int d = 0; d < kDv; ++d)
        {
            const double o = bf(static_cast<float>(raw[r * kDv + d]));
            const double z = static_cast<float>(in.z[r * kDv + d]);
            out[r * kDv + d] = o * rn * in.norm[d] * (z / (1.0 + std::exp(-z)));
        }
    }
    return out;
}

struct Device
{
    Backend &be;
    Buf qkv, z, b, a, A_log, dt, norm, state, out;
};

Device upload(Backend &be, const Inputs &in)
{
    Device g{be, {}, {}, {}, {}, {}, {}, {}, {}, {}};
    auto put = [&](Buf &dst, const void *src, int64_t bytes) {
        dst = be.alloc(0, bytes);
        be.upload(dst, src, bytes);
    };
    put(g.qkv, in.qkv.data(), static_cast<int64_t>(in.qkv.size()) * 2);
    put(g.z, in.z.data(), static_cast<int64_t>(in.z.size()) * 2);
    put(g.b, in.b.data(), static_cast<int64_t>(in.b.size()) * 2);
    put(g.a, in.a.data(), static_cast<int64_t>(in.a.size()) * 2);
    put(g.A_log, in.A_log.data(), static_cast<int64_t>(in.A_log.size()) * 4);
    put(g.dt, in.dt_bias.data(), static_cast<int64_t>(in.dt_bias.size()) * 4);
    put(g.norm, in.norm.data(), static_cast<int64_t>(in.norm.size()) * 4);
    put(g.state, in.state0.data(), static_cast<int64_t>(in.state0.size()) * 4);
    g.out = be.alloc(0, in.T * in.nvh * kDv * 2);
    return g;
}

// Runs rows [r0, r0 + n) of the uploaded inputs, continuing the device state.
void run_rows(Device &g, const Inputs &in, int64_t r0, int64_t n)
{
    const int64_t Cl = 2LL * in.nkh * kDk + static_cast<int64_t>(in.nvh) * kDv;
    const int64_t Vd = static_cast<int64_t>(in.nvh) * kDv;
    g.be.gdn_recurrent(0, view(g.qkv, r0 * Cl * 2), view(g.z, r0 * Vd * 2), view(g.b, r0 * in.nvh * 2),
                       view(g.a, r0 * in.nvh * 2), g.A_log, g.dt, g.norm, g.state, view(g.out, r0 * Vd * 2), n,
                       in.nkh, in.nvh, kDk, kDv, kEps);
}

template <typename T>
std::vector<T> fetch(Backend &be, const Buf &b, size_t count)
{
    std::vector<T> h(count);
    be.download(b, h.data(), static_cast<int64_t>(count * sizeof(T)));
    return h;
}

double rel_rms(const std::vector<double> &ref, const std::vector<double> &got)
{
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i)
    {
        const double e = got[i] - ref[i];
        se += e * e;
        sr += ref[i] * ref[i];
    }
    return std::sqrt(se / sr);
}

bool run_case(Backend &be, const char *name, int nkh, int nvh, int64_t T, uint64_t seed)
{
    const Inputs in = make_inputs(nkh, nvh, T, seed);
    std::vector<double> raw_ref, state_ref;
    reference(in, raw_ref, state_ref);
    const std::vector<double> out_ref = gated_norm(in, raw_ref);

    Device g = upload(be, in);
    run_rows(g, in, 0, T);
    const auto st = fetch<float>(be, g.state, in.state0.size());
    const auto ob = fetch<bf16>(be, g.out, static_cast<size_t>(T * nvh * kDv));
    std::vector<double> st_d(st.begin(), st.end()), out_d(ob.size());
    for (size_t i = 0; i < ob.size(); ++i)
    {
        out_d[i] = static_cast<float>(ob[i]);
    }
    const double es = rel_rms(state_ref, st_d);
    const double eo = rel_rms(out_ref, out_d);
    // The sequential f32 scan lands near 4e-6 on the state; the chunked
    // split-bf16 path near 6e-6. The output is bf16, so ~2e-3 is rounding.
    const bool ok = es < 3e-5 && eo < 1e-2;
    std::printf("%-10s T=%5lld nkh=%2d nvh=%2d  state rel-RMS %.3e  output rel-RMS %.3e  %s\n", name,
                static_cast<long long>(T), nkh, nvh, es, eo, ok ? "ok" : "FAIL");

    bool same = true;
    if (T >= 2)
    {
        // The same rows in two calls: split at a 32-row multiple (both calls
        // chunked, or both sequential) only moves where the f32 state is
        // parked between chunks, so it must be bitwise identical.
        const int64_t h = T >= 128 ? T / 64 * 32 : T / 2;
        Device g2 = upload(be, in);
        run_rows(g2, in, 0, h);
        run_rows(g2, in, h, T - h);
        const auto st2 = fetch<float>(be, g2.state, in.state0.size());
        const auto ob2 = fetch<bf16>(be, g2.out, ob.size());
        // and a rerun of the single call
        Device g3 = upload(be, in);
        run_rows(g3, in, 0, T);
        const auto st3 = fetch<float>(be, g3.state, in.state0.size());
        const auto ob3 = fetch<bf16>(be, g3.out, ob.size());
        const bool rerun = std::memcmp(st3.data(), st.data(), st.size() * 4) == 0 &&
                           std::memcmp(ob3.data(), ob.data(), ob.size() * 2) == 0;
        const bool split = std::memcmp(st2.data(), st.data(), st.size() * 4) == 0 &&
                           std::memcmp(ob2.data(), ob.data(), ob.size() * 2) == 0;
        same = rerun && split;
        std::printf("%-10s           rerun %s, two calls (%lld + %lld) %s  %s\n", "", rerun ? "bitwise" : "DIFFERS",
                    static_cast<long long>(h), static_cast<long long>(T - h), split ? "bitwise" : "DIFFER",
                    same ? "ok" : "FAIL");
    }
    return ok && same;
}

} // namespace

int main(int argc, char **argv)
{
    const char *mode = std::getenv("ORACLE_GPU_GDN_CHUNK");
    auto be = Backend::create(1, false);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
    {
        // ms per gdn_recurrent call on the 27B per-card geometry (two cards)
        // and the 9B single-card one, back to back on one queue.
        std::printf("gdn_recurrent timing (ORACLE_GPU_GDN_CHUNK=%s)\n", mode ? mode : "default");
        struct Shape
        {
            const char *name;
            int nkh, nvh;
        };
        for (const Shape &s : {Shape{"27B/card", 8, 24}, Shape{"9B", 16, 32}})
        {
            for (int64_t T : {128, 256, 512, 1024})
            {
                const Inputs in = make_inputs(s.nkh, s.nvh, T, 7);
                Device g = upload(*be, in);
                for (int i = 0; i < 3; ++i)
                {
                    run_rows(g, in, 0, T);
                }
                be->sync(0);
                const int reps = 20;
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i)
                {
                    run_rows(g, in, 0, T);
                }
                be->sync(0);
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
                std::printf("%-10s T=%5lld  %.3f ms/call  %.2f us/row\n", s.name, static_cast<long long>(T), ms,
                            1000.0 * ms / static_cast<double>(T));
            }
        }
        return 0;
    }
    std::printf("gdn_recurrent vs f64 (ORACLE_GPU_GDN_CHUNK=%s)\n", mode ? mode : "default");
    bool ok = true;
    ok &= run_case(*be, "27B/card", 8, 24, 1024, 1);
    ok &= run_case(*be, "27B/card", 8, 24, 300, 2);
    ok &= run_case(*be, "9B", 16, 32, 512, 3);
    ok &= run_case(*be, "0.8B", 16, 16, 37, 4);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
