// Minimal standalone reproducer for the reduce-scatter all-reduce stall.
//
// Build:  icpx -fsycl -O2 tools/repro_scatter_stall.cpp -o /tmp/repro
// Run:    /tmp/repro [n_elements] [reps]
//
// UPDATE (2026-12-07). On the current stack (UR Level-Zero V2 adapter) this
// file no longer stalls at any size or rep count, and the engine's stall had
// a different, deterministic trigger it never modeled: the gather pulled each
// card's reduced half straight out of the peer's OUTPUT buffer while that
// card's own gather copy was writing the other half of the same buffer -- one
// allocation read by one card and written by the other at the same time. That
// hung every 27B pp2048 (and 0.8B at --chunk 5120) with a GuC job timeout and
// GT reset. The engine now stages the reduced half in a separate send region,
// which fixed both repros, but one later 27B run still hit a GT reset, so
// ORACLE_GPU_ALLREDUCE=scatter stays opt-in; see
// SyclBackend::allreduce_round_pair. The history below is kept as found.
//
// Reproduces the full sequence ORACLE_GPU_ALLREDUCE=scatter performed: an f32
// scatter pull, a fused add+round kernel, then a bf16 gather pull, both
// directions, repeated. No model, no oneDNN, ~90 lines.
//
// What it showed (2x Arc Pro B70, oneAPI 2026.0, driver 1.15.38646):
//
//   n=1048576  1 rep  : STALLS      n=1048576  8 reps : ok
//   n=5242880  1 rep  : STALLS      n=5242880  8 reps : ok
//
// ONE iteration deadlocks and EIGHT complete, at either size. Work submitted
// later is what unblocks work submitted earlier, which is the signature of a
// lazy command-list flush: a cross-queue barrier waits on a peer event that
// has not been submitted to the device yet. Consistent with that, each of
// these makes the 1-rep case pass:
//
//   SYCL_PI_LEVEL_ZERO_BATCH_SIZE=1
//   SYCL_UR_LEVEL_ZERO_BATCH_SIZE=1
//   UR_L0_USE_IMMEDIATE_COMMANDLISTS=1
//
// CAVEAT, and the open thread: none of those fixes the real model. A 27B
// pp2048 run with ORACLE_GPU_ALLREDUCE=scatter still stalls under
// UR_L0_USE_IMMEDIATE_COMMANDLISTS=1, so the engine has at least one further
// contributor this reproducer does not model -- the prime suspect being that
// the engine's two queues are also wrapped as oneDNN streams
// (dnnl::sycl_interop::make_stream) and oneDNN submits into them between
// collectives. Extending this file with a oneDNN matmul on the same queues
// between iterations is the next step.
#include <sycl/sycl.hpp>
#include <cstdio>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
using bf16 = sycl::ext::oneapi::bfloat16;
int main(int argc, char **argv) {
    const long long n = argc > 1 ? atoll(argv[1]) : 5242880;
    const int reps   = argc > 2 ? atoi(argv[2])  : 8;
    auto all = sycl::device::get_devices(sycl::info::device_type::gpu);
    std::vector<sycl::device> devs(all.begin(), all.begin()+2);
    devs[0].ext_oneapi_enable_peer_access(devs[1]);
    devs[1].ext_oneapi_enable_peer_access(devs[0]);
    sycl::context ctx(devs);
    sycl::queue q0(ctx, devs[0], sycl::property::queue::in_order());
    sycl::queue q1(ctx, devs[1], sycl::property::queue::in_order());
    const long long half = n/2, rest = n - half;
    float *S0 = sycl::malloc_device<float>(n, devs[0], ctx);
    float *S1 = sycl::malloc_device<float>(n, devs[1], ctx);
    float *C0 = sycl::malloc_device<float>(rest > half ? rest : half, devs[0], ctx);
    float *C1 = sycl::malloc_device<float>(rest > half ? rest : half, devs[1], ctx);
    bf16  *D0 = sycl::malloc_device<bf16>(n, devs[0], ctx);
    bf16  *D1 = sycl::malloc_device<bf16>(n, devs[1], ctx);
    q0.memset(S0,0,n*4).wait(); q1.memset(S1,0,n*4).wait();
    printf("n=%lld (%.1f MiB f32), %d reps : ", n, n*4/1048576.0, reps); fflush(stdout);
    std::atomic<bool> done{false};
    std::thread wd([&]{ for (int i=0;i<40 && !done.load(); ++i)
            std::this_thread::sleep_for(std::chrono::seconds(1));
        if (!done.load()) { printf("STALLED (>40 s)\n"); fflush(stdout); std::_Exit(3); } });
    for (int r = 0; r < reps; ++r) {
        auto b0 = q0.ext_oneapi_submit_barrier();
        auto b1 = q1.ext_oneapi_submit_barrier();
        auto c0 = q0.submit([&](sycl::handler &h){ h.depends_on(b1); h.memcpy(C0, S1, half*4); });
        auto c1 = q1.submit([&](sycl::handler &h){ h.depends_on(b0); h.memcpy(C1, S0+half, rest*4); });
        q0.ext_oneapi_submit_barrier({c1});
        q1.ext_oneapi_submit_barrier({c0});
        q0.parallel_for(sycl::range<1>(half), [=](sycl::id<1> i){ D0[i[0]] = bf16(S0[i[0]] + C0[i[0]]); });
        q1.parallel_for(sycl::range<1>(rest), [=](sycl::id<1> i){
            const long long j = half + (long long)i[0]; D1[j] = bf16(C1[i[0]] + S1[j]); });
        auto e0 = q0.ext_oneapi_submit_barrier();
        auto e1 = q1.ext_oneapi_submit_barrier();
        auto g0 = q0.submit([&](sycl::handler &h){ h.depends_on(e1); h.memcpy(D0+half, D1+half, rest*2); });
        auto g1 = q1.submit([&](sycl::handler &h){ h.depends_on(e0); h.memcpy(D1, D0, half*2); });
        q0.ext_oneapi_submit_barrier({g1});
        q1.ext_oneapi_submit_barrier({g0});
    }
    q0.wait(); q1.wait();
    done = true; wd.join();
    printf("ok\n");
    return 0;
}
