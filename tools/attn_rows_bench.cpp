// Exact Qwen ESIMD decode attention for a block of verify rows at depth: T
// single-row launches (the per-row loop) against one multi-row launch per
// phase (Backend::attention_rows). Times the score and PV phases separately
// and together; the combine is ~1% of the traffic and is left out.
//
// Build:  source /opt/intel/oneapi/setvars.sh
//         icpx -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen \
//           "-device bmg-g31" -ffp-model=precise -ffp-contract=off -O3 -Isrc \
//           tools/attn_rows_bench.cpp src/gpu/esimd_attn.cpp -o /tmp/attn_rows_bench
// Run:    ONEAPI_DEVICE_SELECTOR=level_zero:0 /tmp/attn_rows_bench [M0] [G] [chunk]
//
// Defaults are one 27B card at a 91.5K-token context: kh=2, G=6, H=256,
// 1024-key PV partials. "DRAM floor" is one pass over K (scores), V (PV) or
// both at the device's nominal 608 GB/s.
#include "gpu/esimd_attn.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

#include <sycl/sycl.hpp>

using namespace oracle::gpu;
using bf16 = sycl::ext::oneapi::bfloat16;

int main(int argc, char **argv)
{
    const int64_t M0 = argc > 1 ? std::atoll(argv[1]) : 91558;
    const int G = argc > 2 ? std::atoi(argv[2]) : 6;
    const int chunk = argc > 3 ? std::atoi(argv[3]) : 1024;
    const int kh = 2, H = 256, n = kh * G, lanes = 2, iters = 20, max_rows = 8;
    const int64_t m_max = M0 + max_rows - 1;
    const int64_t kt = (m_max + 63) / 64, ns = (m_max + chunk - 1) / chunk, stride = H + 2;
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};

    bf16 *K = sycl::malloc_device<bf16>(m_max * kh * H, q);
    bf16 *V = sycl::malloc_device<bf16>(m_max * kh * H, q);
    bf16 *Q = sycl::malloc_device<bf16>(int64_t{max_rows} * n * H, q);
    float *probs = sycl::malloc_device<float>(int64_t{max_rows} * n * m_max, q);
    float *part = sycl::malloc_device<float>(int64_t{max_rows} * n * (ns * stride + kt), q);
    q.parallel_for(sycl::range<1>(m_max * kh * H), [=](sycl::id<1> i) {
         K[i] = bf16(float((i * 2654435761u) % 1000) * 1e-3f - 0.5f);
         V[i] = bf16(float((i * 40503u) % 1000) * 1e-3f - 0.5f);
     }).wait();
    q.parallel_for(sycl::range<1>(int64_t{max_rows} * n * H), [=](sycl::id<1> i) {
         Q[i] = bf16(float((i * 97u) % 1000) * 1e-4f);
     }).wait();

    int phases = 3; // bit 0: scores, bit 1: PV
    auto single = [&](int r) {
        const int64_t M = M0 + r;
        float *tile_max = part + n * ns * stride;
        if (phases & 1)
        {
            esimd::qwen_gqa_scores(q, {Q + int64_t{r} * n * H, K, probs, tile_max, M, G, kh});
        }
        if (phases & 2)
        {
            esimd::qwen_gqa_pv(q, {probs, tile_max, V, part, M, stride, G, kh,
                                   static_cast<int>((M + chunk - 1) / chunk), chunk / 64, lanes});
        }
    };
    auto batched = [&](int rows) {
        esimd::QwenGqaRowsParams p{};
        p.q = Q;
        p.K = K;
        p.V = V;
        p.probs = probs;
        p.partials = part;
        p.tile_max = part + int64_t{rows} * n * ((M0 + rows - 1 + chunk - 1) / chunk) * stride;
        p.M0 = M0;
        p.rows = rows;
        p.stride = stride;
        p.G = G;
        p.kh = kh;
        p.tiles_per_split = chunk / 64;
        p.local_lanes = lanes;
        if (phases & 1)
        {
            esimd::qwen_gqa_scores_rows(q, p);
        }
        if (phases & 2)
        {
            esimd::qwen_gqa_pv_rows(q, p);
        }
    };
    auto ms = [&](auto &&fn) {
        fn();
        q.wait();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i)
        {
            fn();
        }
        q.wait();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    };

    const double pass_mb = double(M0) * kh * H * 2 / 1e6; // K or V, one pass
    std::printf("M0=%lld G=%d kh=%d chunk=%d: K or V %.1f MB per pass\n", static_cast<long long>(M0), G, kh, chunk,
                pass_mb);
    for (const int ph : {1, 2, 3})
    {
        phases = ph;
        const double floor_ms = pass_mb * (ph == 3 ? 2 : 1) / 608e3 * 1e3;
        std::printf("%s (DRAM floor %.3f ms)\n", ph == 1 ? "scores" : ph == 2 ? "PV" : "scores + PV", floor_ms);
        for (const int rows : {1, 2, 5, 8})
        {
            const double loop = ms([&] {
                for (int r = 0; r < rows; ++r)
                {
                    single(r);
                }
            });
            const double block = rows == 1 ? loop : ms([&] { batched(rows); });
            std::printf("  rows=%d  per-row loop %.3f ms  batched %.3f ms  (%.2fx, %.3f ms/row)\n", rows, loop, block,
                        loop / block, block / rows);
        }
    }
    return 0;
}
