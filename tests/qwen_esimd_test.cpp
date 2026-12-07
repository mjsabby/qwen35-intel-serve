#include "gpu/esimd_attn.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <sycl/sycl.hpp>

namespace
{

using bf16 = sycl::ext::oneapi::bfloat16;

float random_signed(uint32_t &state)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state & 0x00ffffffu) /
               static_cast<float>(0x00800000u) -
           1.0f;
}

template <typename T>
T *device_alloc(sycl::queue &q, size_t count)
{
    T *p = sycl::malloc_device<T>(count, q);
    if (!p)
    {
        throw std::runtime_error("SYCL device allocation failed");
    }
    return p;
}

bool run_case(sycl::queue &q, int G, int64_t M, int pv_chunk)
{
    constexpr int H = 256;
    constexpr int kh = 2;
    constexpr int score_tile = 64;
    constexpr int stride = H + 2;
    const int n = kh * G;
    const int64_t ktiles = (M + score_tile - 1) / score_tile;
    const int nsplit = static_cast<int>((M + pv_chunk - 1) / pv_chunk);

    std::vector<bf16> hq(static_cast<size_t>(n) * H);
    std::vector<bf16> hk(static_cast<size_t>(M) * kh * H);
    std::vector<bf16> hv(static_cast<size_t>(M) * kh * H);
    uint32_t rng = 0x9e3779b9u ^ static_cast<uint32_t>(G * 65537 + M);
    for (bf16 &x : hq)
    {
        // Production Q has already absorbed 1/sqrt(256).
        x = bf16(random_signed(rng) * 0.0625f);
    }
    for (bf16 &x : hk)
    {
        x = bf16(random_signed(rng));
    }
    for (bf16 &x : hv)
    {
        x = bf16(random_signed(rng));
    }

    bf16 *dq = device_alloc<bf16>(q, hq.size());
    bf16 *dk = device_alloc<bf16>(q, hk.size());
    bf16 *dv = device_alloc<bf16>(q, hv.size());
    float *dprobs =
        device_alloc<float>(q, static_cast<size_t>(n) * M);
    float *dtile_max =
        device_alloc<float>(q, static_cast<size_t>(n) * ktiles);
    float *dpartials = device_alloc<float>(
        q, static_cast<size_t>(n) * nsplit * stride);

    q.memcpy(dq, hq.data(), hq.size() * sizeof(bf16));
    q.memcpy(dk, hk.data(), hk.size() * sizeof(bf16));
    q.memcpy(dv, hv.data(), hv.size() * sizeof(bf16));

    oracle::gpu::esimd::QwenGqaScoreParams sp{};
    sp.q = dq;
    sp.K = dk;
    sp.probs = dprobs;
    sp.tile_max = dtile_max;
    sp.M = M;
    sp.G = G;
    sp.kh = kh;
    oracle::gpu::esimd::qwen_gqa_scores(q, sp);

    oracle::gpu::esimd::QwenGqaPVParams vp{};
    vp.probs = dprobs;
    vp.tile_max = dtile_max;
    vp.V = dv;
    vp.partials = dpartials;
    vp.M = M;
    vp.stride = stride;
    vp.G = G;
    vp.kh = kh;
    vp.nsplit = nsplit;
    vp.tiles_per_split = pv_chunk / score_tile;
    vp.local_lanes = 2;
    oracle::gpu::esimd::qwen_gqa_pv(q, vp);

    std::vector<float> probs(static_cast<size_t>(n) * M);
    std::vector<float> tile_max(static_cast<size_t>(n) * ktiles);
    std::vector<float> partials(
        static_cast<size_t>(n) * nsplit * stride);
    q.memcpy(probs.data(), dprobs, probs.size() * sizeof(float));
    q.memcpy(tile_max.data(), dtile_max,
             tile_max.size() * sizeof(float));
    q.memcpy(partials.data(), dpartials,
             partials.size() * sizeof(float));
    q.wait_and_throw();

    sycl::free(dq, q);
    sycl::free(dk, q);
    sycl::free(dv, q);
    sycl::free(dprobs, q);
    sycl::free(dtile_max, q);
    sycl::free(dpartials, q);

    double max_score_error = 0.0;
    double max_prob_error = 0.0;
    double output_abs_sum = 0.0;
    double output_abs_max = 0.0;
    int64_t output_count = 0;
    std::vector<double> scores(static_cast<size_t>(M));
    std::vector<double> reference(H);

    for (int hd = 0; hd < n; ++hd)
    {
        const int kvh = hd / G;
        for (int64_t key = 0; key < M; ++key)
        {
            double score = 0.0;
            for (int d = 0; d < H; ++d)
            {
                score +=
                    static_cast<double>(
                        static_cast<float>(hq[static_cast<size_t>(hd) * H + d])) *
                    static_cast<double>(static_cast<float>(
                        hk[(static_cast<size_t>(key) * kh + kvh) * H + d]));
            }
            scores[static_cast<size_t>(key)] = score;
        }

        double global_max =
            *std::max_element(scores.begin(), scores.end());
        double denominator = 0.0;
        std::fill(reference.begin(), reference.end(), 0.0);
        for (int64_t key = 0; key < M; ++key)
        {
            const double p =
                std::exp(scores[static_cast<size_t>(key)] - global_max);
            denominator += p;
            for (int d = 0; d < H; ++d)
            {
                reference[static_cast<size_t>(d)] +=
                    p * static_cast<double>(static_cast<float>(
                            hv[(static_cast<size_t>(key) * kh + kvh) * H + d]));
            }
        }
        for (double &x : reference)
        {
            x /= denominator;
        }

        for (int64_t tile = 0; tile < ktiles; ++tile)
        {
            const int64_t key0 = tile * score_tile;
            const int64_t key1 = std::min<int64_t>(M, key0 + score_tile);
            double ref_max = scores[static_cast<size_t>(key0)];
            for (int64_t key = key0 + 1; key < key1; ++key)
            {
                ref_max =
                    std::max(ref_max, scores[static_cast<size_t>(key)]);
            }
            const double got_max =
                tile_max[static_cast<size_t>(hd) * ktiles + tile];
            max_score_error =
                std::max(max_score_error, std::abs(got_max - ref_max));
            for (int64_t key = key0; key < key1; ++key)
            {
                const double ref_prob =
                    std::exp(scores[static_cast<size_t>(key)] - ref_max);
                const double got_prob =
                    probs[static_cast<size_t>(hd) * M + key];
                max_prob_error =
                    std::max(max_prob_error, std::abs(got_prob - ref_prob));
            }
        }

        double partial_max = -1.0e300;
        for (int split = 0; split < nsplit; ++split)
        {
            const size_t base =
                (static_cast<size_t>(hd) * nsplit + split) * stride;
            partial_max =
                std::max(partial_max,
                         static_cast<double>(partials[base + H]));
        }
        double partial_den = 0.0;
        std::vector<double> got(H, 0.0);
        for (int split = 0; split < nsplit; ++split)
        {
            const size_t base =
                (static_cast<size_t>(hd) * nsplit + split) * stride;
            const double weight =
                std::exp(static_cast<double>(partials[base + H]) -
                         partial_max);
            partial_den += weight * partials[base + H + 1];
            for (int d = 0; d < H; ++d)
            {
                got[static_cast<size_t>(d)] +=
                    weight * partials[base + d];
            }
        }
        for (int d = 0; d < H; ++d)
        {
            got[static_cast<size_t>(d)] /= partial_den;
            const double error =
                std::abs(got[static_cast<size_t>(d)] -
                         reference[static_cast<size_t>(d)]);
            output_abs_sum += error;
            output_abs_max = std::max(output_abs_max, error);
            ++output_count;
        }
    }

    const double output_abs_mean =
        output_abs_sum / static_cast<double>(output_count);
    const bool ok = max_score_error < 2.0e-5 &&
                    max_prob_error < 2.0e-5 &&
                    output_abs_max < 2.0e-5;
    std::printf(
        "G=%d M=%lld chunk=%d: score_max=%.3e prob_max=%.3e "
        "out_mean=%.3e out_max=%.3e %s\n",
        G, static_cast<long long>(M), pv_chunk, max_score_error,
        max_prob_error, output_abs_mean, output_abs_max,
        ok ? "PASS" : "FAIL");
    return ok;
}

// The multi-row kernels must reproduce the single-row kernels bit for bit at
// every row's own length M0 + r: probabilities, tile maxima and partials.
bool run_rows_case(sycl::queue &q, int G, int64_t M0, int rows, int pv_chunk,
                   int lanes)
{
    constexpr int H = 256;
    constexpr int kh = 2;
    constexpr int tile_keys = 64;
    constexpr int stride = H + 2;
    const int n = kh * G;
    const int64_t m_max = M0 + rows - 1;
    const int64_t kt_max = (m_max + tile_keys - 1) / tile_keys;
    const int ns_max = static_cast<int>((m_max + pv_chunk - 1) / pv_chunk);

    std::vector<bf16> hq(static_cast<size_t>(rows) * n * H);
    std::vector<bf16> hk(static_cast<size_t>(m_max) * kh * H);
    std::vector<bf16> hv(static_cast<size_t>(m_max) * kh * H);
    uint32_t rng = 0x85ebca6bu ^ static_cast<uint32_t>(G * 7919 + M0 * 31 + rows);
    for (bf16 &x : hq)
    {
        x = bf16(random_signed(rng) * 0.0625f);
    }
    for (bf16 &x : hk)
    {
        x = bf16(random_signed(rng));
    }
    for (bf16 &x : hv)
    {
        x = bf16(random_signed(rng));
    }
    bf16 *dq = device_alloc<bf16>(q, hq.size());
    bf16 *dk = device_alloc<bf16>(q, hk.size());
    bf16 *dv = device_alloc<bf16>(q, hv.size());
    q.memcpy(dq, hq.data(), hq.size() * sizeof(bf16));
    q.memcpy(dk, hk.data(), hk.size() * sizeof(bf16));
    q.memcpy(dv, hv.data(), hv.size() * sizeof(bf16));

    const size_t probs_n = static_cast<size_t>(rows) * n * m_max;
    const size_t tm_n = static_cast<size_t>(rows) * n * kt_max;
    const size_t part_n = static_cast<size_t>(rows) * n * ns_max * stride;
    float *rp = device_alloc<float>(q, probs_n);
    float *rt = device_alloc<float>(q, tm_n);
    float *rpart = device_alloc<float>(q, part_n);
    oracle::gpu::esimd::QwenGqaRowsParams p{};
    p.q = dq;
    p.K = dk;
    p.V = dv;
    p.probs = rp;
    p.tile_max = rt;
    p.partials = rpart;
    p.M0 = M0;
    p.rows = rows;
    p.stride = stride;
    p.G = G;
    p.kh = kh;
    p.tiles_per_split = pv_chunk / tile_keys;
    p.local_lanes = lanes;
    oracle::gpu::esimd::qwen_gqa_scores_rows(q, p);
    oracle::gpu::esimd::qwen_gqa_pv_rows(q, p);
    std::vector<float> got_p(probs_n), got_t(tm_n), got_part(part_n);
    q.memcpy(got_p.data(), rp, probs_n * sizeof(float));
    q.memcpy(got_t.data(), rt, tm_n * sizeof(float));
    q.memcpy(got_part.data(), rpart, part_n * sizeof(float));
    q.wait_and_throw();

    int64_t mismatches = 0;
    for (int r = 0; r < rows; ++r)
    {
        const int64_t M = M0 + r;
        const int64_t ktiles = (M + tile_keys - 1) / tile_keys;
        const int nsplit = static_cast<int>((M + pv_chunk - 1) / pv_chunk);
        float *sp_probs = device_alloc<float>(q, static_cast<size_t>(n) * M);
        float *sp_tm = device_alloc<float>(q, static_cast<size_t>(n) * ktiles);
        float *sp_part = device_alloc<float>(q, static_cast<size_t>(n) * nsplit * stride);
        oracle::gpu::esimd::QwenGqaScoreParams sp{};
        sp.q = dq + static_cast<size_t>(r) * n * H;
        sp.K = dk;
        sp.probs = sp_probs;
        sp.tile_max = sp_tm;
        sp.M = M;
        sp.G = G;
        sp.kh = kh;
        oracle::gpu::esimd::qwen_gqa_scores(q, sp);
        oracle::gpu::esimd::QwenGqaPVParams vp{};
        vp.probs = sp_probs;
        vp.tile_max = sp_tm;
        vp.V = dv;
        vp.partials = sp_part;
        vp.M = M;
        vp.stride = stride;
        vp.G = G;
        vp.kh = kh;
        vp.nsplit = nsplit;
        vp.tiles_per_split = pv_chunk / tile_keys;
        vp.local_lanes = lanes;
        oracle::gpu::esimd::qwen_gqa_pv(q, vp);
        std::vector<float> want_p(static_cast<size_t>(n) * M), want_t(static_cast<size_t>(n) * ktiles),
            want_part(static_cast<size_t>(n) * nsplit * stride);
        q.memcpy(want_p.data(), sp_probs, want_p.size() * sizeof(float));
        q.memcpy(want_t.data(), sp_tm, want_t.size() * sizeof(float));
        q.memcpy(want_part.data(), sp_part, want_part.size() * sizeof(float));
        q.wait_and_throw();
        sycl::free(sp_probs, q);
        sycl::free(sp_tm, q);
        sycl::free(sp_part, q);
        auto same = [](float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; };
        for (int hd = 0; hd < n; ++hd)
        {
            for (int64_t key = 0; key < M; ++key)
            {
                mismatches += !same(got_p[(static_cast<size_t>(r) * n + hd) * m_max + key],
                                    want_p[static_cast<size_t>(hd) * M + key]);
            }
            for (int64_t t = 0; t < ktiles; ++t)
            {
                mismatches += !same(got_t[(static_cast<size_t>(r) * n + hd) * kt_max + t],
                                    want_t[static_cast<size_t>(hd) * ktiles + t]);
            }
            for (int s = 0; s < nsplit; ++s)
            {
                for (int e = 0; e < stride; ++e)
                {
                    mismatches += !same(
                        got_part[((static_cast<size_t>(r) * n + hd) * ns_max + s) * stride + e],
                        want_part[(static_cast<size_t>(hd) * nsplit + s) * stride + e]);
                }
            }
        }
    }
    sycl::free(dq, q);
    sycl::free(dk, q);
    sycl::free(dv, q);
    sycl::free(rp, q);
    sycl::free(rt, q);
    sycl::free(rpart, q);
    std::printf("rows G=%d M0=%lld rows=%d chunk=%d lanes=%d: %lld mismatching floats %s\n", G,
                static_cast<long long>(M0), rows, pv_chunk, lanes, static_cast<long long>(mismatches),
                mismatches == 0 ? "PASS" : "FAIL");
    return mismatches == 0;
}

// Random Q (pre-scaled by qscale), K and V for `rows` decode rows at M0.
struct XmxInputs
{
    std::vector<bf16> q, k, v;
};

XmxInputs xmx_inputs(int G, int64_t M0, int rows, float qscale, uint32_t seed)
{
    constexpr int H = 256;
    constexpr int kh = 2;
    const int64_t m_max = M0 + rows - 1;
    XmxInputs in;
    in.q.resize(static_cast<size_t>(rows) * kh * G * H);
    in.k.resize(static_cast<size_t>(m_max) * kh * H);
    in.v.resize(in.k.size());
    uint32_t rng = seed;
    for (bf16 &x : in.q)
    {
        x = bf16(random_signed(rng) * qscale);
    }
    for (bf16 &x : in.k)
    {
        x = bf16(random_signed(rng));
    }
    for (bf16 &x : in.v)
    {
        x = bf16(random_signed(rng));
    }
    return in;
}

// Partials [rows][kh*G][nsplit of the widest row][258] from qwen_xmx_attn.
std::vector<float> run_xmx(sycl::queue &q, const XmxInputs &in, int G, int64_t M0, int rows, int split, int row0)
{
    constexpr int H = 256;
    constexpr int kh = 2;
    const int n = kh * G;
    const int64_t m_max = M0 + rows - 1;
    const int ns = static_cast<int>((m_max + split - 1) / split);
    bf16 *dq = device_alloc<bf16>(q, static_cast<size_t>(rows) * n * H);
    bf16 *dk = device_alloc<bf16>(q, in.k.size());
    bf16 *dv = device_alloc<bf16>(q, in.v.size());
    float *dp = device_alloc<float>(q, static_cast<size_t>(rows) * n * ns * (H + 2));
    q.memcpy(dq, in.q.data() + static_cast<size_t>(row0) * n * H, static_cast<size_t>(rows) * n * H * sizeof(bf16));
    q.memcpy(dk, in.k.data(), in.k.size() * sizeof(bf16));
    q.memcpy(dv, in.v.data(), in.v.size() * sizeof(bf16));
    q.memset(dp, 0, static_cast<size_t>(rows) * n * ns * (H + 2) * sizeof(float));
    oracle::gpu::esimd::QwenXmxParams p{};
    p.q = dq;
    p.K = dk;
    p.V = dv;
    p.partials = dp;
    p.M0 = M0;
    p.rows = rows;
    p.G = G;
    p.kh = kh;
    p.split = split;
    oracle::gpu::esimd::qwen_xmx_attn(q, p);
    std::vector<float> out(static_cast<size_t>(rows) * n * ns * (H + 2));
    q.memcpy(out.data(), dp, out.size() * sizeof(float));
    q.wait_and_throw();
    sycl::free(dq, q);
    sycl::free(dk, q);
    sycl::free(dv, q);
    sycl::free(dp, q);
    return out;
}

// The fused XMX kernel against the direct f64 attention (combined in f64):
// the same output bound as the ESIMD tier's component oracle.
bool run_xmx_case(sycl::queue &q, int G, int64_t M, int split, float qscale)
{
    constexpr int H = 256;
    constexpr int kh = 2;
    const int n = kh * G;
    const int ns = static_cast<int>((M + split - 1) / split);
    const XmxInputs in = xmx_inputs(G, M, 1, qscale, 0x27d4eb2du ^ static_cast<uint32_t>(G * 131 + M));
    const std::vector<float> part = run_xmx(q, in, G, M, 1, split, 0);
    double err_max = 0.0, err_sum = 0.0;
    std::vector<double> scores(static_cast<size_t>(M));
    for (int hd = 0; hd < n; ++hd)
    {
        const int kvh = hd / G;
        double mx = -1.0e300;
        for (int64_t key = 0; key < M; ++key)
        {
            double a = 0.0;
            for (int d = 0; d < H; ++d)
            {
                a += static_cast<double>(static_cast<float>(in.q[static_cast<size_t>(hd) * H + d])) *
                     static_cast<double>(static_cast<float>(in.k[(static_cast<size_t>(key) * kh + kvh) * H + d]));
            }
            scores[static_cast<size_t>(key)] = a;
            mx = std::max(mx, a);
        }
        std::vector<double> ref(H, 0.0);
        double den = 0.0;
        for (int64_t key = 0; key < M; ++key)
        {
            const double w = std::exp(scores[static_cast<size_t>(key)] - mx);
            den += w;
            for (int d = 0; d < H; ++d)
            {
                ref[static_cast<size_t>(d)] +=
                    w * static_cast<double>(static_cast<float>(in.v[(static_cast<size_t>(key) * kh + kvh) * H + d]));
            }
        }
        const float *base = &part[static_cast<size_t>(hd) * ns * (H + 2)];
        double gm = -1.0e300;
        for (int s = 0; s < ns; ++s)
        {
            gm = std::max(gm, static_cast<double>(base[s * (H + 2) + H]));
        }
        std::vector<double> got(H, 0.0);
        double gden = 0.0;
        for (int s = 0; s < ns; ++s)
        {
            const double w = std::exp(static_cast<double>(base[s * (H + 2) + H]) - gm);
            gden += w * base[s * (H + 2) + H + 1];
            for (int d = 0; d < H; ++d)
            {
                got[static_cast<size_t>(d)] += w * base[s * (H + 2) + d];
            }
        }
        for (int d = 0; d < H; ++d)
        {
            const double e = std::abs(got[static_cast<size_t>(d)] / gden - ref[static_cast<size_t>(d)] / den);
            err_max = std::max(err_max, e);
            err_sum += e;
        }
    }
    const bool ok = err_max < 2.0e-5;
    std::printf("xmx G=%d M=%lld split=%d qscale=%.4f: out_mean=%.3e out_max=%.3e %s\n", G,
                static_cast<long long>(M), split, qscale, err_sum / (static_cast<double>(n) * H), err_max,
                ok ? "PASS" : "FAIL");
    return ok;
}

// A block of rows must give every row the partials it gets alone (T = 1 at
// M0 + r), bit for bit: the guarantee that keeps speculative verify exact.
bool run_xmx_rows_case(sycl::queue &q, int G, int64_t M0, int rows, int split)
{
    constexpr int H = 256;
    const int n = 2 * G;
    const int64_t m_max = M0 + rows - 1;
    const int ns_max = static_cast<int>((m_max + split - 1) / split);
    const XmxInputs in = xmx_inputs(G, M0, rows, 0.5f, 0x165667b1u ^ static_cast<uint32_t>(G * 977 + M0 * 7 + rows));
    const std::vector<float> block = run_xmx(q, in, G, M0, rows, split, 0);
    int64_t mismatches = 0;
    for (int r = 0; r < rows; ++r)
    {
        const int64_t M = M0 + r;
        const int nsplit = static_cast<int>((M + split - 1) / split);
        const std::vector<float> alone = run_xmx(q, in, G, M, 1, split, r);
        for (int hd = 0; hd < n; ++hd)
        {
            for (int s = 0; s < nsplit; ++s)
            {
                mismatches += std::memcmp(&block[((static_cast<size_t>(r) * n + hd) * ns_max + s) * (H + 2)],
                                          &alone[(static_cast<size_t>(hd) * nsplit + s) * (H + 2)],
                                          (H + 2) * sizeof(float)) != 0;
            }
        }
    }
    std::printf("xmx rows G=%d M0=%lld rows=%d split=%d: %lld differing partials %s\n", G,
                static_cast<long long>(M0), rows, split, static_cast<long long>(mismatches),
                mismatches == 0 ? "PASS" : "FAIL");
    return mismatches == 0;
}

} // namespace

int main()
{
    try
    {
        sycl::queue q(sycl::gpu_selector_v,
                      sycl::property::queue::in_order{});
        std::printf("device: %s\n",
                    q.get_device()
                        .get_info<sycl::info::device::name>()
                        .c_str());
        bool ok = true;
        ok = run_case(q, 4, 97, 512) && ok;
        ok = run_case(q, 4, 512, 512) && ok;
        ok = run_case(q, 4, 2048, 512) && ok;
        ok = run_case(q, 4, 2113, 1024) && ok;
        ok = run_case(q, 4, 4097, 2048) && ok;
        ok = run_case(q, 6, 97, 1024) && ok;
        ok = run_case(q, 6, 512, 1024) && ok;
        ok = run_case(q, 6, 2048, 1024) && ok;
        // Multi-row blocks: rows straddling a 64-key tile edge and a PV split
        // edge, both GQA shapes, every PV chunk, both lane counts.
        ok = run_rows_case(q, 4, 97, 1, 512, 2) && ok;
        ok = run_rows_case(q, 4, 126, 5, 512, 2) && ok;
        ok = run_rows_case(q, 4, 1021, 8, 512, 4) && ok;
        ok = run_rows_case(q, 4, 2045, 8, 1024, 2) && ok;
        ok = run_rows_case(q, 4, 4093, 9, 2048, 4) && ok;
        ok = run_rows_case(q, 6, 190, 7, 1024, 2) && ok;
        ok = run_rows_case(q, 6, 2046, 8, 1024, 4) && ok;
        ok = run_rows_case(q, 6, 33000, 8, 1024, 2) && ok;
        // Fused XMX kernel: the f64 oracle at every split size, near-uniform
        // and peaked attention, partial last tiles; then blocks of rows
        // (one and two row groups, ragged split edges) against single rows.
        ok = run_xmx_case(q, 4, 97, 512, 0.0625f) && ok;
        ok = run_xmx_case(q, 4, 2113, 512, 0.0625f) && ok;
        ok = run_xmx_case(q, 4, 4097, 2048, 0.5f) && ok;
        ok = run_xmx_case(q, 6, 97, 512, 0.0625f) && ok;
        ok = run_xmx_case(q, 6, 2048, 1024, 0.0625f) && ok;
        ok = run_xmx_case(q, 6, 9000, 1024, 0.5f) && ok;
        ok = run_xmx_case(q, 6, 9001, 2048, 0.0625f) && ok;
        ok = run_xmx_rows_case(q, 4, 126, 5, 512) && ok;
        ok = run_xmx_rows_case(q, 4, 1020, 8, 512) && ok;
        ok = run_xmx_rows_case(q, 6, 97, 2, 512) && ok;
        ok = run_xmx_rows_case(q, 6, 2047, 5, 1024) && ok;
        ok = run_xmx_rows_case(q, 6, 9000, 7, 2048) && ok;
        ok = run_xmx_rows_case(q, 6, 33000, 8, 1024) && ok;
        return ok ? 0 : 1;
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "qwen-esimd-test: %s\n", e.what());
        return 1;
    }
}
