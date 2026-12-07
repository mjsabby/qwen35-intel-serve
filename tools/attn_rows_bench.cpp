// Exact Qwen decode attention for a block of verify rows at depth: the
// two-phase ESIMD kernels as a per-row loop and as one multi-row launch
// (Backend::attention_rows before the XMX kernel), against the fused XMX
// kernel (esimd::qwen_xmx_attn) that now serves T = 1 and verify rows. Times
// the attention kernels only; the combine is ~1% of the traffic.
//
// Build:  source /opt/intel/oneapi/setvars.sh
//         icpx -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen \
//           "-device bmg-g31" -ffp-model=precise -ffp-contract=off -O3 -Isrc \
//           tools/attn_rows_bench.cpp src/gpu/esimd_attn.cpp -o /tmp/attn_rows_bench
// Run:    ONEAPI_DEVICE_SELECTOR=level_zero:0 /tmp/attn_rows_bench [M0] [G] [xmx_split]
//
// Defaults are one 27B card at a 91.5K-token context: kh=2, G=6, H=256. The
// ESIMD PV chunk and the XMX split follow the backend's schedules unless
// xmx_split is given. "DRAM floor" is one pass over K and V at the device's
// nominal 608 GB/s.
#include "gpu/esimd_attn.h"

#include <algorithm>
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
    const int chunk = G == 4 ? (M0 < 32768 ? 512 : (M0 < 65536 ? 1024 : 2048)) : 1024;
    const int split = argc > 3 ? std::atoi(argv[3]) : (M0 < 32768 ? 512 : (M0 < 65536 ? 1024 : 2048));
    const int kh = 2, H = 256, n = kh * G, lanes = 2, iters = 20, max_rows = 8;
    const int64_t m_max = M0 + max_rows - 1;
    const int64_t kt = (m_max + 63) / 64, stride = H + 2;
    const int64_t ns = (m_max + std::min(chunk, split) - 1) / std::min(chunk, split);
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

    auto esimd_row = [&](int r) {
        const int64_t M = M0 + r;
        float *tile_max = part + n * ns * stride;
        esimd::qwen_gqa_scores(q, {Q + int64_t{r} * n * H, K, probs, tile_max, M, G, kh});
        esimd::qwen_gqa_pv(q, {probs, tile_max, V, part, M, stride, G, kh, static_cast<int>((M + chunk - 1) / chunk),
                               chunk / 64, lanes});
    };
    auto esimd_rows = [&](int rows) {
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
        esimd::qwen_gqa_scores_rows(q, p);
        esimd::qwen_gqa_pv_rows(q, p);
    };
    auto xmx = [&](int rows) { esimd::qwen_xmx_attn(q, {Q, K, V, part, M0, rows, G, kh, split}); };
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

    std::printf("M0=%lld G=%d kh=%d: ESIMD chunk %d, XMX split %d, K+V DRAM floor %.3f ms\n",
                static_cast<long long>(M0), G, kh, chunk, split, double(M0) * kh * H * 4 / 608e6);
    for (const int rows : {1, 2, 5, 7, 8})
    {
        const double loop = ms([&] {
            for (int r = 0; r < rows; ++r)
            {
                esimd_row(r);
            }
        });
        const double block = rows == 1 ? loop : ms([&] { esimd_rows(rows); });
        const double fused = ms([&] { xmx(rows); });
        std::printf("  rows=%d  ESIMD per-row loop %.3f ms  ESIMD batched %.3f ms  XMX %.3f ms (%.3f ms/row)\n", rows,
                    loop, block, fused, fused / rows);
    }
    return 0;
}
