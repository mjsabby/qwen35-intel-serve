// Intel SYCL (Level-Zero) implementation of the GPU backend for the two
// Arc Pro B70 cards. AOT-compiled for bmg-g31. See docs/gpu.md.
//
// Determinism rules: in-order queues; every reduction is a fixed-shape
// subgroup shuffle tree or a fixed SLM halving tree; no atomics anywhere
// (cross-device atomics are unsupported on this platform regardless).
#include "backend.h"
#include "gpu/esimd_attn.h"

// clang-format off
// ORDER IS LOAD-BEARING: <sycl/sycl.hpp> MUST precede the oneAPI extension
// headers, or kernels using them are silently miscompiled (no build error).
// Do NOT let an include-sorter reorder this block.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
// clang-format on

#if ORACLE_GPU_DNNL
// clang-format off
// dnnl_sycl.hpp requires dnnl.hpp first; keep this pair in dependency order.
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <oneapi/dnnl/dnnl_graph.hpp>
#include <oneapi/dnnl/dnnl_graph_sycl.hpp>
// clang-format on
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <execinfo.h> // backtrace() for the post-load allocation seal
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>

namespace oracle
{
namespace gpu
{

namespace
{

using bf16 = sycl::ext::oneapi::bfloat16;

#if ORACLE_GPU_DNNL
// oneDNN Graph allocator hooks are plain C callbacks without user data, so the
// seal mode they enforce is process-wide (SyclBackend::seal_allocs sets it).
// The SDPA partition makes no allocator calls at compile or execute
// (measured); these exist so a oneDNN that starts allocating fails loudly
// under the seal instead of growing device memory behind the engine's back.
std::atomic<int> g_graph_seal{0};

void *graph_alloc(size_t size, size_t /*alignment*/, const void *dev, const void *ctx)
{
    const int mode = g_graph_seal.load();
    if (mode != 0)
    {
        std::fprintf(stderr, "[seal] POST-LOAD oneDNN Graph alloc: %zu B\n", size);
        if (mode == 2)
        {
            std::fprintf(stderr, "[seal] ABORT: allocation after load-seal (mode 2)\n");
            std::abort();
        }
    }
    return sycl::malloc_device(size, *static_cast<const sycl::device *>(dev),
                               *static_cast<const sycl::context *>(ctx));
}

void graph_free(void *p, const void * /*dev*/, const void *ctx, void *event)
{
    if (event != nullptr)
    {
        static_cast<sycl::event *>(event)->wait();
    }
    sycl::free(p, *static_cast<const sycl::context *>(ctx));
}
#endif

constexpr int kWG = 256; // work-group size (8 subgroups of 32)
constexpr int kSG = 32;  // subgroup size used for dot reductions

// Gated DeltaNet SLM scan limits. The B70 reports 128 KiB of local memory per
// Xe core and a 1024-thread work-group ceiling; the state cap is set below the
// full 128 KiB so the scan's small buffers (q/k/out rows plus the reduction
// scratch) still fit alongside a 128x128 f32 head state.
constexpr int64_t kGdnSlmBytes = 96 * 1024;
constexpr int64_t kGdnMaxWg = 1024;
// Columns (subgroups) per work-group in the column-parallel scan. 4 matches
// the shape that fills a B70 Xe core without shrinking the grid.
constexpr int kGdnCols = 4;
// Attention scores: max_keys f32 per work-group. Above this many they no longer
// fit the 128KB SLM (32760 leaves room for red[]), so they move to a global-mem
// scratch. That scratch is T*n*max_keys f32 — fine for a decode step, capped so
// a long prefill chunk is rejected toward --flash-prefill instead.
constexpr int64_t kScoreSlmCap = 32000;
constexpr int64_t kScoreGmemLimit = 256LL << 20; // 256 MB
// Query-blocked flash prefill (attn_flash_qb): a work-group processes kFlashBQ
// query rows so each key's K/V is read+recomputed once and reused across them.
// SLM = (2*BQ*H + BQ*TILEk + 3*BQ) f32; at BQ=8,H=512,TILEk=64 that's ~34 KB.
constexpr int kFlashBQ = 8;      // query rows per work-group (>1 => K/V reuse)
constexpr int kFlashTileK = 256; // keys per streamed tile (fewer tiles => fewer barriers)

inline const bf16 *as_bf16(const Buf &b)
{
    return static_cast<const bf16 *>(b.p);
}
inline bf16 *as_bf16m(const Buf &b)
{
    return static_cast<bf16 *>(b.p);
}
inline const float *as_f32(const Buf &b)
{
    return static_cast<const float *>(b.p);
}
inline float *as_f32m(const Buf &b)
{
    return static_cast<float *>(b.p);
}

// Fixed-order subgroup sum (shuffle-down tree; deterministic).
template <typename T> inline T sg_sum(sycl::sub_group sg, T v)
{
    for (int off = kSG / 2; off > 0; off >>= 1)
    {
        v += sycl::shift_group_left(sg, v, off);
    }
    return sycl::group_broadcast(sg, v, 0);
}

// c + the dot product of a's and b's four signed bytes. Integer, so exact in
// any form; this is the form IGC lowers to the hardware DP4A instruction (the
// shift/mask and sycl::ext::oneapi::dot_acc spellings are emulated, 4.5x
// slower on B70).
inline int32_t dot4_i8(int32_t a, int32_t b, int32_t c)
{
    const auto va = sycl::vec<int32_t, 1>(a).template as<sycl::vec<int8_t, 4>>().template convert<int32_t>();
    const auto vb = sycl::vec<int32_t, 1>(b).template as<sycl::vec<int8_t, 4>>().template convert<int32_t>();
    return c + va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
}

// argmax_rows_f32 key: the value's order-preserving bits above the
// complemented index, so the unsigned maximum is the largest value at its
// LOWEST index. Max is order-independent, so any reduction tree gives the
// same key. -0.0 folds into +0.0 (they compare equal); NaN sorts below all.
inline uint64_t argmax_key(float v, int64_t i)
{
    const uint32_t b = sycl::bit_cast<uint32_t>(v + 0.0f);
    const uint32_t order = v != v ? 0u : (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return (static_cast<uint64_t>(order) << 32) | static_cast<uint32_t>(~static_cast<uint32_t>(i));
}

// gelu tanh approximation, f32 — same formula as the twin's gelu_tanh_f32.
inline float gelu_f32(float x)
{
    const float c = 0.7978845608028654f; // sqrt(2/pi)
    return 0.5f * x * (1.0f + sycl::tanh(c * (x + 0.044715f * x * x * x)));
}

// Correctly-rounded f32 divide and reciprocal-sqrt via f64 (Figueroa: safe
// since 53 >= 2*24+2, given CR f64 ops — gated by the crf64 sweep). The
// device's native f32 divide/rsqrt are ~1-ulp approximate AND their lowering
// varies across kernels (docs/gpu.md "Fused MoE decode") — twin-policy
// kernels absorb that at their bf16 rounds, but the norm reciprocal feeds
// MULTIPLE kernels that must agree bit-for-bit (rmsnorm vs rms_scale vs the
// fused tails), so it must be uniquely defined. The volatiles block LLVM's
// legal fpext/fptrunc strength-reductions, which would reinstate the
// approximate ops (they assume CR hardware).
inline float cr_div_f32(float a, float b)
{
    volatile double q = static_cast<double>(a) / static_cast<double>(b);
    return static_cast<float>(q);
}
// rn = fl32(1.0f / fl32(sqrt(x))) — the twin's two-op host sequence.
inline float cr_rn_f32(float x)
{
    volatile double sq = sycl::sqrt(static_cast<double>(x));
    const float s32 = static_cast<float>(sq);
    volatile double q = 1.0 / static_cast<double>(s32);
    return static_cast<float>(q);
}

// glibc expf (sysdeps/ieee754/flt-32/e_expf.c + e_exp2f_data.c, the 2.27+
// Szabolcs Nagy algorithm; constants verbatim from glibc 2.43) ported to
// device f64 so moe_select's softmax uses the SAME exp as the CPU
// twin/oracle host selection (std::exp(float) -> libm expf). MoE expert
// choice is model structure: sycl::exp's ULP deltas swapped boundary experts
// and pushed 26B GT out of band (mean|Δ| 1.06 vs the twin's 0.26 from f64,
// 2026-07-13) — so the device selection must be BIT-identical to libm, which
// the expf-sweep unit gate enforces. Two variants because the box's libm
// (hwcaps build) may or may not contract the polynomial to fma; the gate
// asserts the default variant matches and the env lever flips it if a libm
// update ever changes contraction.
constexpr uint64_t kExpfTab[32] = {0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
                                   0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
                                   0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
                                   0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
                                   0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
                                   0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
                                   0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
                                   0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540};
constexpr double kExpfInvLn2N = 0x1.71547652b82fep+0 * 32; // invln2_scaled
constexpr double kExpfShift = 0x1.8p+52;
constexpr double kExpfC0 = 0x1.c6af84b912394p-5 / (32.0 * 32.0 * 32.0); // poly_scaled
constexpr double kExpfC1 = 0x1.ebfce50fac4f3p-3 / (32.0 * 32.0);
constexpr double kExpfC2 = 0x1.62e42ff0c52d6p-1 / 32.0;

template <bool kFma> inline float expf_glibc(float x)
{
    const uint32_t abstop = (sycl::bit_cast<uint32_t>(x) >> 20) & 0x7ff;
    if (abstop >= 0x42b)
    { // top12(88.0f): |x| >= 88 or nan
        if (sycl::bit_cast<uint32_t>(x) == 0xff800000u)
        {
            return 0.0f; // -inf
        }
        if (abstop >= 0x7f8)
        {
            return x + x; // inf/nan
        }
        if (x > 0x1.62e42ep6f)
        {
            return sycl::bit_cast<float>(0x7f800000u); // oflow
        }
        if (x < -0x1.9fe368p6f)
        {
            return 0.0f; // uflow
        }
    }
    const double xd = static_cast<double>(x);
    double z = kExpfInvLn2N * xd;
    // glibc's shift trick: kd = (z + Shift) - Shift rounds z to the nearest
    // integer k. The DEVICE compiler folds that fp identity to kd = z (measured:
    // r came back exactly 0 while kd printed 46 — the fold happens in the value
    // chain feeding r), so extract k from the shifted double's INTEGER mantissa
    // bits instead: low 52 bits hold 2^51 + k, and an int->fp convert cannot be
    // folded into the identity. Bit-identical to glibc's kd for |k| < 150*N.
    const uint64_t ki = sycl::bit_cast<uint64_t>(z + kExpfShift);
    const int64_t k = static_cast<int64_t>((ki & 0xfffffffffffffULL) - 0x8000000000000LL);
    const double r = z - static_cast<double>(k);
    uint64_t t = kExpfTab[ki % 32];
    t += ki << (52 - 5);
    const double s = sycl::bit_cast<double>(t);
    const double r2 = r * r;
    double y;
    if constexpr (kFma)
    { // hwcaps libm built with fp-contract
        z = sycl::fma(kExpfC0, r, kExpfC1);
        y = sycl::fma(kExpfC2, r, 1.0);
        y = sycl::fma(z, r2, y);
    }
    else
    { // plain mul/add, no contraction
        z = kExpfC0 * r + kExpfC1;
        y = kExpfC2 * r + 1.0;
        y = z * r2 + y;
    }
    y = y * s;
    return static_cast<float>(y);
}

// k=v cache-sharing: global k_eq_v layers store the bf16 k_proj source + its
// per-key rn (=1/sqrt(mean(src^2)+eps)) instead of separate K and V. When
// `src` is non-null, attn_core rebuilds K/V from them per element instead of
// reading K/V caches. rn/rope are per key (position); kscale is the k_norm
// weight [H]; rope table is [pos,2,rotated] (sin then cos). All steps mirror
// rmsnorm + rope exactly, so the result is bit-identical to the stored K/V.
struct KVRecompute
{
    const bf16 *src = nullptr;     // [S, kh, H] k_proj output (== V/K pre-norm source)
    const float *rn = nullptr;     // [S, kh]
    const float *kscale = nullptr; // [H] k_norm scale
    const float *rope = nullptr;   // [max_pos, 2, rotated] sin,cos
    int rotated = 0;
};
// Rebuild K[key][d] from the source: Knorm[x]=bf16(f32(src[x])*rn*kscale[x]),
// then partial rope on pairs (x,x+half) for x<rotated (matches rope()).
inline float recompute_k(const bf16 *srcrow, float rn, const float *kscale, const float *ropej, int rotated, int half,
                         int d)
{
    auto knorm = [&](int x) { return static_cast<float>(bf16(static_cast<float>(srcrow[x]) * rn * kscale[x])); };
    if (d < rotated)
    {
        const float s = ropej[d], c = ropej[rotated + d];
        return static_cast<float>(bf16(knorm(d) * c - knorm(d + half) * s));
    }
    if (d >= half && (d - half) < rotated)
    {
        const int dd = d - half;
        const float s = ropej[dd], c = ropej[rotated + dd];
        return static_cast<float>(bf16(knorm(d) * c + knorm(dd) * s));
    }
    return knorm(d); // not rotated
}

// One attention work-group (query t, head hd = group_id split by n). `sc` is
// this group's scores buffer (max_keys floats) — SLM for small S, a global-mem
// slice for large S; `red` is the group's cross-subgroup scratch (SLM, nsg).
// The result is bit-identical wherever `sc` lives: the reduction order (subgroup
// trees + fixed cross-subgroup loops via red[]) never depends on the address
// space. Keep this the SOLE attention body so the two dispatch paths can't drift.
// TIMING PROBE plumbing (forensic only — outputs WRONG when a flag is set):
// prices attn_core's phases at depth. no_score fills sc with deterministic
// garbage instead of the K dots; no_pv writes zeros instead of the per-d
// serial PV chains. Both uniform branches, dead when the flags are false.
struct AttnProbe
{
    bool no_score = false;
    bool no_pv = false;
};

inline void attn_core(sycl::nd_item<1> it, sycl::sub_group sg, float *sc, float *red, const bf16 *Q, const bf16 *K,
                      const bf16 *V, bf16 *Out, int n, int G, int kh, int H, int64_t S0, int64_t window, int64_t ring,
                      const KVRecompute kv, const AttnProbe pr = {})
{
    const int64_t tn = it.get_group(0);
    const int64_t t = tn / n;
    const int hd = static_cast<int>(tn % n);
    const int tid = static_cast<int>(it.get_local_id(0));
    const int sgid = static_cast<int>(sg.get_group_id()[0]);
    const int nsg = kWG / kSG;
    const int64_t p = S0 + t;
    const int64_t lo = (window > 0) ? sycl::max(static_cast<int64_t>(0), p - window + 1) : static_cast<int64_t>(0);
    const int64_t M = p - lo + 1;
    const int khh = hd / G; // KV head this query head maps to
    const int half = H / 2;
    const bf16 *qrow = Q + (t * n + hd) * H;
    const bf16 *kbase = kv.src ? nullptr : K + khh * H;
    const bf16 *vbase = kv.src ? nullptr : V + khh * H;
    if (pr.no_score)
    { // TIMING PROBE: deterministic garbage scores, no K reads
        for (int64_t j = tid; j < M; j += kWG)
        {
            sc[j] = static_cast<float>(j % 7) * 0.1f;
        }
    }
    else
    {
        for (int64_t j = sgid; j < M; j += nsg)
        {
            const int64_t krow_i = ring ? (lo + j) % ring : (lo + j);
            float acc = 0.0f;
            if (kv.src)
            { // rebuild K[j] = rope(bf16(src*rn*kscale)) per element
                const bf16 *srcrow = kv.src + krow_i * kh * H + khh * H;
                const float rn = kv.rn[krow_i * kh + khh];
                const float *ropej = kv.rope + krow_i * 2 * kv.rotated;
                for (int d = static_cast<int>(sg.get_local_id()[0]); d < H; d += kSG)
                {
                    acc = sycl::fma(static_cast<float>(qrow[d]),
                                    recompute_k(srcrow, rn, kv.kscale, ropej, kv.rotated, half, d), acc);
                }
            }
            else
            {
                const bf16 *krow = kbase + krow_i * kh * H;
                for (int d = static_cast<int>(sg.get_local_id()[0]); d < H; d += kSG)
                {
                    acc = sycl::fma(static_cast<float>(qrow[d]), static_cast<float>(krow[d]), acc);
                }
            }
            acc = sg_sum(sg, acc);
            if (sg.get_local_id()[0] == 0)
            {
                sc[j] = acc; // NO attention scaling (gemma-4)
            }
        }
    }
    it.barrier(sycl::access::fence_space::local_space);
    float m = -3.4e38f;
    for (int64_t j = tid; j < M; j += kWG)
    {
        m = sycl::fmax(m, sc[j]);
    }
    for (int off = kSG / 2; off > 0; off >>= 1)
    {
        m = sycl::fmax(m, sycl::shift_group_left(sg, m, off));
    }
    m = sycl::group_broadcast(sg, m, 0);
    if (sg.get_local_id()[0] == 0)
    {
        red[sgid] = m;
    }
    it.barrier(sycl::access::fence_space::local_space);
    if (tid == 0)
    {
        float mm = red[0];
        for (int i2 = 1; i2 < nsg; ++i2)
        {
            mm = sycl::fmax(mm, red[i2]);
        }
        red[0] = mm;
    }
    it.barrier(sycl::access::fence_space::local_space);
    m = red[0];
    it.barrier(sycl::access::fence_space::local_space);
    float ss = 0.0f;
    for (int64_t j = tid; j < M; j += kWG)
    {
        const float e = sycl::exp(sc[j] - m);
        sc[j] = e;
        ss += e;
    }
    ss = sg_sum(sg, ss);
    if (sg.get_local_id()[0] == 0)
    {
        red[sgid] = ss;
    }
    it.barrier(sycl::access::fence_space::local_space);
    if (tid == 0)
    {
        float s2 = 0.0f;
        for (int i2 = 0; i2 < nsg; ++i2)
        {
            s2 += red[i2]; // fixed order
        }
        red[0] = s2;
    }
    it.barrier(sycl::access::fence_space::local_space);
    const float denom = red[0];
    it.barrier(sycl::access::fence_space::local_space);
    for (int64_t j = tid; j < M; j += kWG)
    {
        sc[j] = static_cast<float>(bf16(sc[j] / denom));
    }
    it.barrier(sycl::access::fence_space::local_space);
    bf16 *orow = Out + (t * n + hd) * H;
    if (pr.no_pv)
    { // TIMING PROBE: skip the per-d serial PV chains, no V reads
        for (int d = tid; d < H; d += kWG)
        {
            orow[d] = bf16(0.0f);
        }
        return;
    }
    for (int d = tid; d < H; d += kWG)
    {
        float acc = 0.0f;
        for (int64_t j = 0; j < M; ++j)
        {
            const int64_t vrow_i = ring ? (lo + j) % ring : (lo + j);
            float Vd;
            if (kv.src)
            { // V[j] = bf16(src*rn) (v_norm has no scale, no rope)
                Vd = static_cast<float>(
                    bf16(static_cast<float>(kv.src[vrow_i * kh * H + khh * H + d]) * kv.rn[vrow_i * kh + khh]));
            }
            else
            {
                Vd = static_cast<float>(vbase[vrow_i * kh * H + d]);
            }
            acc = sycl::fma(sc[j], Vd, acc);
        }
        orow[d] = bf16(acc);
    }
}

// Streaming (online-softmax) GLOBAL attention (window==0) for prefill chunks
// whose S exceeds the SLM score cap: scores never materialize past a TILE, so
// any S fits with bounded memory. NOT bit-identical to attn_core — the running
// max/sum rescaling reorders the softmax and skips the per-prob bf16 rounding —
// so this is a within-twin-band tier gated behind --flash-prefill. Per element
// K/V are read from the cache or rebuilt from source+rn (k=v), same as attn_core.
// SLM: ts[TILE] tile scores, acc[H] output accumulator, red[nsg] reductions.
inline void attn_flash(sycl::nd_item<1> it, sycl::sub_group sg, float *ts, float *acc, float *red, const bf16 *Q,
                       const bf16 *K, const bf16 *V, bf16 *Out, int n, int G, int kh, int H, int64_t S0,
                       const KVRecompute kv, int TILE)
{
    const int64_t tn = it.get_group(0);
    const int64_t t = tn / n;
    const int hd = static_cast<int>(tn % n);
    const int tid = static_cast<int>(it.get_local_id(0));
    const int sgid = static_cast<int>(sg.get_group_id()[0]);
    const int nsg = kWG / kSG;
    const int lane = static_cast<int>(sg.get_local_id()[0]);
    const int64_t M = S0 + t + 1; // global: query at S0+t attends keys [0, S0+t]
    const int khh = hd / G;
    const int half = H / 2;
    const bf16 *qrow = Q + (t * n + hd) * H;
    const bf16 *kbase = kv.src ? nullptr : K + khh * H;
    const bf16 *vbase = kv.src ? nullptr : V + khh * H;
    for (int d = tid; d < H; d += kWG)
    {
        acc[d] = 0.0f;
    }
    float m = -3.4e38f, l = 0.0f; // running max, running denom (replicated per thread)
    it.barrier(sycl::access::fence_space::local_space);
    for (int64_t base = 0; base < M; base += TILE)
    {
        const int64_t tl = sycl::min(static_cast<int64_t>(TILE), M - base);
        // 1) tile scores ts[0..tl) = q . K[base+jj]
        for (int64_t jj = sgid; jj < tl; jj += nsg)
        {
            const int64_t key = base + jj;
            float dot = 0.0f;
            if (kv.src)
            {
                const bf16 *srcrow = kv.src + key * kh * H + khh * H;
                const float rn = kv.rn[key * kh + khh];
                const float *ropej = kv.rope + key * 2 * kv.rotated;
                for (int d = lane; d < H; d += kSG)
                {
                    dot = sycl::fma(static_cast<float>(qrow[d]),
                                    recompute_k(srcrow, rn, kv.kscale, ropej, kv.rotated, half, d), dot);
                }
            }
            else
            {
                const bf16 *krow = kbase + key * kh * H;
                for (int d = lane; d < H; d += kSG)
                {
                    dot = sycl::fma(static_cast<float>(qrow[d]), static_cast<float>(krow[d]), dot);
                }
            }
            dot = sg_sum(sg, dot);
            if (lane == 0)
            {
                ts[jj] = dot;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        // 2) tile max -> running m_new
        float tmax = -3.4e38f;
        for (int64_t jj = tid; jj < tl; jj += kWG)
        {
            tmax = sycl::fmax(tmax, ts[jj]);
        }
        for (int off = kSG / 2; off > 0; off >>= 1)
        {
            tmax = sycl::fmax(tmax, sycl::shift_group_left(sg, tmax, off));
        }
        if (lane == 0)
        {
            red[sgid] = tmax;
        }
        it.barrier(sycl::access::fence_space::local_space);
        float mt = red[0];
        for (int i2 = 1; i2 < nsg; ++i2)
        {
            mt = sycl::fmax(mt, red[i2]);
        }
        const float m_new = sycl::fmax(m, mt);
        const float corr = sycl::exp(m - m_new); // rescale prior stats to the new max
        // 3) ts[jj] <- exp(ts[jj]-m_new); tile sum
        float tsum = 0.0f;
        for (int64_t jj = tid; jj < tl; jj += kWG)
        {
            const float e = sycl::exp(ts[jj] - m_new);
            ts[jj] = e;
            tsum += e;
        }
        tsum = sg_sum(sg, tsum);
        if (lane == 0)
        {
            red[sgid] = tsum;
        }
        it.barrier(sycl::access::fence_space::local_space);
        float s2 = 0.0f;
        for (int i2 = 0; i2 < nsg; ++i2)
        {
            s2 += red[i2];
        }
        l = l * corr + s2;
        // 4) acc[d] <- acc[d]*corr + sum_jj ts[jj]*V[base+jj][d]
        for (int d = tid; d < H; d += kWG)
        {
            float a = acc[d] * corr;
            if (kv.src)
            {
                for (int64_t jj = 0; jj < tl; ++jj)
                {
                    const int64_t key = base + jj;
                    const float Vd = static_cast<float>(
                        bf16(static_cast<float>(kv.src[key * kh * H + khh * H + d]) * kv.rn[key * kh + khh]));
                    a = sycl::fma(ts[jj], Vd, a);
                }
            }
            else
            {
                for (int64_t jj = 0; jj < tl; ++jj)
                {
                    a = sycl::fma(ts[jj], static_cast<float>(vbase[(base + jj) * kh * H + d]), a);
                }
            }
            acc[d] = a;
        }
        m = m_new;
        it.barrier(sycl::access::fence_space::local_space);
    }
    bf16 *orow = Out + (t * n + hd) * H;
    for (int d = tid; d < H; d += kWG)
    {
        orow[d] = bf16(acc[d] / l);
    }
}

// Query-blocked streaming global attention (FlashAttention-2 style). One
// work-group handles a BLOCK of BQ query rows for ONE head, so each key's K row
// (recomputed from source for k=v) is loaded into registers ONCE and reused
// across all BQ queries, and each V element is recomputed once and accumulated
// into all BQ outputs — ~BQ x less K/V read+recompute traffic than attn_flash,
// which maps one query per work-group. Same within-twin-band tier (online
// softmax, not bit-exact). Causal within the block: query (q0+i) attends keys
// [0, S0+q0+i]; keys past a query's position are masked to -inf (=> 0 post-exp).
// SLM: Qs[BQ*H] query rows, acc[BQ*H] accumulators, sc[BQ*TILEk] tile scores,
// st[3*BQ] per-query (m,l,corr). Global head_dim H<=512 (kreg holds H/kSG dims).
inline void attn_flash_qb(sycl::nd_item<1> it, sycl::sub_group sg, float *Qs, float *acc, float *sc, float *st,
                          const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int64_t T, int n, int G, int kh,
                          int H, int64_t S0, const KVRecompute kv, int BQ, int TILEk)
{
    const int64_t tn = it.get_group(0);
    const int64_t qb = tn / n;
    const int hd = static_cast<int>(tn % n);
    const int tid = static_cast<int>(it.get_local_id(0));
    const int sgid = static_cast<int>(sg.get_group_id()[0]);
    const int nsg = kWG / kSG;
    const int lane = static_cast<int>(sg.get_local_id()[0]);
    const int64_t q0 = qb * BQ;
    const int bq = static_cast<int>(sycl::min(static_cast<int64_t>(BQ), T - q0)); // rows this block
    const int khh = hd / G;
    const int half = H / 2;
    const int64_t P0 = S0 + q0;   // global position of the block's first query
    const int64_t Mmax = P0 + bq; // keys [0, Mmax): last query attends up to P0+bq-1
    float *mrun = st;             // [BQ] running max
    float *lrun = st + BQ;        // [BQ] running denom
    float *corr = st + 2 * BQ;    // [BQ] this-tile rescale
    for (int idx = tid; idx < bq * H; idx += kWG)
    {
        Qs[idx] = static_cast<float>(Q[((q0 + idx / H) * n + hd) * H + idx % H]);
        acc[idx] = 0.0f;
    }
    for (int i = tid; i < bq; i += kWG)
    {
        mrun[i] = -3.4e38f;
        lrun[i] = 0.0f;
    }
    it.barrier(sycl::access::fence_space::local_space);

    for (int64_t base = 0; base < Mmax; base += TILEk)
    {
        const int tl = static_cast<int>(sycl::min(static_cast<int64_t>(TILEk), Mmax - base));
        // 1) sc[i][jj] = Qs[i] . K[base+jj]; K row recomputed once, reused across BQ queries
        for (int jj = sgid; jj < tl; jj += nsg)
        { // subgroups over keys
            const int64_t key = base + jj;
            float kreg[16]; // this lane's K dims (H/kSG <= 16)
            int nk = 0;
            if (kv.src)
            {
                const bf16 *srcrow = kv.src + key * kh * H + khh * H;
                const float rn = kv.rn[key * kh + khh];
                const float *ropej = kv.rope + key * 2 * kv.rotated;
                for (int d = lane; d < H; d += kSG)
                {
                    kreg[nk++] = recompute_k(srcrow, rn, kv.kscale, ropej, kv.rotated, half, d);
                }
            }
            else
            {
                const bf16 *krow = K + khh * H + key * kh * H;
                for (int d = lane; d < H; d += kSG)
                {
                    kreg[nk++] = static_cast<float>(krow[d]);
                }
            }
            for (int i = 0; i < bq; ++i)
            {
                float partial = 0.0f;
                int k2 = 0;
                for (int d = lane; d < H; d += kSG)
                {
                    partial = sycl::fma(Qs[i * H + d], kreg[k2++], partial);
                }
                const float dot = sg_sum(sg, partial);
                if (lane == 0)
                {
                    sc[i * TILEk + jj] = (key <= P0 + i) ? dot : -3.4e38f; // causal
                }
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        // 2) per-query online-softmax bookkeeping (one thread per query; bq is small)
        for (int i = tid; i < bq; i += kWG)
        {
            float tmax = -3.4e38f;
            for (int jj = 0; jj < tl; ++jj)
            {
                tmax = sycl::fmax(tmax, sc[i * TILEk + jj]);
            }
            const float m_new = sycl::fmax(mrun[i], tmax);
            const float c = sycl::exp(mrun[i] - m_new);
            float tsum = 0.0f;
            for (int jj = 0; jj < tl; ++jj)
            {
                const float e = sycl::exp(sc[i * TILEk + jj] - m_new);
                sc[i * TILEk + jj] = e;
                tsum += e;
            }
            corr[i] = c;
            lrun[i] = lrun[i] * c + tsum;
            mrun[i] = m_new;
        }
        it.barrier(sycl::access::fence_space::local_space);
        // 3) acc[i][d] = acc[i][d]*corr[i] + sum_jj sc[i][jj]*V[base+jj][d]; V reused across queries.
        // Accumulate the tile in registers (areg[bq]); touch SLM acc twice/tile, not bq x per key.
        for (int d = tid; d < H; d += kWG)
        {
            float areg[kFlashBQ];
            for (int i = 0; i < bq; ++i)
            {
                areg[i] = acc[i * H + d] * corr[i];
            }
            for (int jj = 0; jj < tl; ++jj)
            {
                const int64_t key = base + jj;
                float Vd;
                if (kv.src)
                {
                    Vd = static_cast<float>(
                        bf16(static_cast<float>(kv.src[key * kh * H + khh * H + d]) * kv.rn[key * kh + khh]));
                }
                else
                {
                    Vd = static_cast<float>(V[khh * H + key * kh * H + d]);
                }
                for (int i = 0; i < bq; ++i)
                {
                    areg[i] = sycl::fma(sc[i * TILEk + jj], Vd, areg[i]);
                }
            }
            for (int i = 0; i < bq; ++i)
            {
                acc[i * H + d] = areg[i];
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
    }
    for (int idx = tid; idx < bq * H; idx += kWG)
    {
        Out[((q0 + idx / H) * n + hd) * H + idx % H] = bf16(acc[idx] / lrun[idx / H]);
    }
}

// ---------------------------------------------------------------------------
// Fused XMX flash attention for k=v GLOBAL layers, prefill/verify (T > 1).
// Replaces gemm_attention on that path: instead of materializing full-context
// K'/V' (kmat_/vmat_, S*khH each) plus [Tq,S] score/prob matrices (gsc_/gpr_),
// the host loops over bounded KEY SLABS (ORACLE_FUSED_SLAB keys, L2-resident):
//   derive slab:  K' rows [kk][key][H] and V'^T [kk][H][key] rebuilt from the
//                 k=v source once per (layer, slab) — same per-element bf16
//                 rounds as recompute_k, so the values are bitwise the rows
//                 attn_core rebuilds; V' transposed so both GEMMs read the slab
//                 as col-major B fragments.
//   this kernel:  one work-group = kFusedBM query rows (r = t*G + g, so a KV
//                 head's whole GQA group rides each slab read) x one KV head.
//                 Per 128-key midtile: 8 subgroups each own a 16-key group
//                 and run the full H/16-mad QK DPAS chain (Q from SLM, K'
//                 col-major from the slab, f32 accumulate) -> scores to SLM ->
//                 online
//                 softmax (running m/l REGISTER-resident in the owning
//                 subgroup, sycl::exp, probs rounded to bf16 like the gemm
//                 tier's gpr_) -> PV DPAS (probs A from SLM, V'^T col-major B
//                 from the slab) accumulated into PERSISTENT jm accumulator
//                 fragments: each subgroup owns a 64-dim d-slice of the [BM,H]
//                 output, so O never touches SLM. The online rescale is the
//                 rare case — corr != 1 only when a tile moves the running max
//                 (a handful of midtiles per row) — and x*1.0f is an exact
//                 identity, so when every row's corr == 1.0f the rescale is
//                 SKIPPED bitwise-identically; otherwise the fragments spill
//                 through a 1 KB SLM patch, scale by corr[row], and reload.
//                 Running (O, m, l) persists across slabs in a chunk-scaled
//                 global state row; an epilogue divides by l.
// Same within-twin-band tier as the other flash kernels (online softmax
// reorders the max/sum; DPAS orders the dot sums) with the SAME per-element
// products, and deterministic: fixed shuffle trees, midtile/slab boundaries at
// absolute key positions, and each row's math independent of its block peers —
// so a row's output does not depend on chunk packing (T) or context growth.
// SLM: Qs bf16[BM*H] + scores f32[BM*MT] (reused as the spill/state patches)
// + probs bf16[BM*MT] + corr/flags f32[BM+8] — ~28.1 KB at H=512, FOUR
// work-groups per Xe-core; the persistent fragments put each subgroup at
// ~6-7 KB of GRF (large-GRF mode).
constexpr int kFusedBM = 16;                // query rows per work-group (one M=16 fragment)
constexpr int kFusedMT = 128;               // keys per midtile (8 subgroups x N=16)
constexpr int kFusedWG = 128;               // 8 subgroups of 16 (XMX requires sg-16)
constexpr int kFusedH = 512;                // k=v global head_dim (dispatch guards on it)
constexpr int kFusedDPS = kFusedH / 16 / 8; // persistent O d-groups per subgroup

// TIMING PROBES (forensic only, outputs WRONG when set): ORACLE_FUSED_PROBE
// bitmask prices the kernel's phases — 1 skips the QK mads, 2 the softmax,
// 4 the PV mads, 8 replaces the softmax exp with a mul (prices exp alone).
// Uniform branches, dead when 0.
inline void attn_fused_xmx(sycl::nd_item<1> it, sycl::sub_group sg, bf16 *Qs, float *scb, bf16 *Pb, float *st,
                           const bf16 *Q, const bf16 *Kd, const bf16 *Vt, float *state, int64_t T, int n, int G,
                           int64_t S0, int64_t k0, int64_t k1, int64_t slab, int64_t wgpk, int probe)
{
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int BM = kFusedBM, MT = kFusedMT, H = kFusedH, DPS = kFusedDPS;
    const int64_t wg = it.get_group(0);
    const int kk = static_cast<int>(wg / wgpk); // KV head
    const int64_t r0 = (wg % wgpk) * BM;        // first row; row r = t*G + g
    const int64_t R = T * static_cast<int64_t>(G);
    const int tid = static_cast<int>(it.get_local_id(0));
    const int sgid = static_cast<int>(sg.get_group_id()[0]);
    const int lane = static_cast<int>(sg.get_local_id()[0]);
    // Causal bound of the block's LAST row: keys past it are dead for every
    // row of the block, so once k0 passes it the state is final.
    const int64_t rlast = sycl::min(r0 + BM - 1, R - 1);
    const int64_t pmax = S0 + rlast / G;
    if (k0 > pmax)
    {
        return;
    }
    const int64_t kend = sycl::min(k1, pmax + 1);
    float *corr = st;    // [BM] per-row rescale, written by the softmax
    float *fl = st + BM; // [8] per-subgroup all-corr-ones flags
    // state row index of block row i (t*n + hd), or -1 past R.
    auto srow = [&](int i) -> int64_t {
        const int64_t r = r0 + i;
        return (r < R) ? (r / G) * n + static_cast<int64_t>(kk) * G + (r % G) : static_cast<int64_t>(-1);
    };
    // Stage Q rows (bf16; dead tail rows zero) + init the probe-safe flags.
    for (int idx = tid; idx < BM * H; idx += kFusedWG)
    {
        const int i = idx / H, d = idx % H;
        const int64_t row = srow(i);
        Qs[idx] = (row >= 0) ? Q[row * H + d] : bf16(0.0f);
    }
    if (tid < BM)
    {
        corr[tid] = 1.0f;
    }
    if (tid < 8)
    {
        fl[tid] = 1.0f;
    }
    // Per-subgroup persistent state: O fragments for d-columns
    // [(sgid*DPS+i)*16, +16) x all BM rows, and the softmax rows' running m/l
    // (rows sgid*2 and sgid*2+1) replicated across lanes.
    jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 16, 16> oc[DPS];
    float mreg[2], lreg[2];
    float *patch = scb + sgid * 256; // [16x16] f32 spill/state staging (scores are dead then)
    if (k0 == 0)
    {
#pragma unroll
        for (int i = 0; i < DPS; ++i)
        {
            jm::joint_matrix_fill(sg, oc[i], 0.0f);
        }
        mreg[0] = mreg[1] = -3.4e38f;
        lreg[0] = lreg[1] = 0.0f;
    }
    else
    {
#pragma unroll
        for (int i = 0; i < DPS; ++i)
        {
            const int dg = sgid * DPS + i;
            for (int e = lane; e < 256; e += 16)
            {
                const int64_t row = srow(e / 16);
                patch[e] = (row >= 0) ? state[row * (H + 2) + dg * 16 + e % 16] : 0.0f;
            }
            sycl::group_barrier(sg);
            jm::joint_matrix_load(sg, oc[i], sycl::local_ptr<const float>(patch), 16, jm::layout::row_major);
            sycl::group_barrier(sg);
        }
        for (int rr = 0; rr < 2; ++rr)
        {
            const int64_t row = srow(sgid * 2 + rr);
            mreg[rr] = (row >= 0) ? state[row * (H + 2) + H] : -3.4e38f;
            lreg[rr] = (row >= 0) ? state[row * (H + 2) + H + 1] : 0.0f;
        }
    }
    it.barrier(sycl::access::fence_space::local_space);

    const bf16 *Kh = Kd + static_cast<int64_t>(kk) * slab * H; // K' rows [key][d]
    const bf16 *Vh = Vt + static_cast<int64_t>(kk) * H * slab; // V'^T [d][key]
    for (int64_t mt0 = k0; mt0 < kend; mt0 += MT)
    {
        // 1) QK: subgroup sgid owns keys [mt0+sgid*16, +16) — one M=16 x N=16
        //    f32 fragment over the full H/16-mad chain. B is the K' slab read
        //    col-major (= K'^T), so no repack of the derive output.
        if (!(probe & 1))
        {
            jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 16, 16, jm::layout::row_major> ma;
            jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 16, jm::layout::col_major> mb;
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 16, 16> mc;
            jm::joint_matrix_fill(sg, mc, 0.0f);
            const int64_t jb = (mt0 - k0) + sgid * 16; // slab-local first key
#pragma unroll
            for (int dg = 0; dg < H / 16; ++dg)
            {
                jm::joint_matrix_load(sg, ma, sycl::local_ptr<const bf16>(Qs + dg * 16), H);
                jm::joint_matrix_load(sg, mb, sycl::global_ptr<const bf16>(Kh + jb * H + dg * 16), H);
                jm::joint_matrix_mad(sg, mc, ma, mb, mc);
            }
            jm::joint_matrix_store(sg, mc, sycl::local_ptr<float>(scb + sgid * 16), MT, jm::layout::row_major);
        }
        it.barrier(sycl::access::fence_space::local_space);
        // 2) causal mask + online softmax: subgroup sgid owns rows 2*sgid and
        //    2*sgid+1 (register m/l); lanes stride the midtile columns (fixed
        //    shuffle trees). corr goes to SLM (the PV rescale needs every row);
        //    fl[sgid] records whether both rows kept corr == 1.0f exactly.
        if (!(probe & 2))
        {
            bool ones = true;
            for (int rr = 0; rr < 2; ++rr)
            {
                const int i = sgid * 2 + rr;
                const int64_t r = r0 + i;
                const int64_t p = (r < R) ? S0 + r / G : static_cast<int64_t>(-1);
                if (p < mt0)
                { // row already done (or dead): state untouched, zero this tile's probs
                    if (lane == 0)
                    {
                        corr[i] = 1.0f;
                    }
                    for (int j = lane; j < MT; j += 16)
                    {
                        Pb[i * MT + j] = bf16(0.0f);
                    }
                    continue;
                }
                const int jmax = static_cast<int>(sycl::min(static_cast<int64_t>(MT), sycl::min(kend, p + 1) - mt0));
                // Cache this lane's scores in registers during the max pass so
                // the exp pass never re-reads SLM; xor-butterflies leave every
                // lane holding the full reduction (no broadcast round-trips).
                float sreg[kFusedMT / 16];
                float tmax = -3.4e38f;
#pragma unroll
                for (int jj = 0; jj < MT / 16; ++jj)
                {
                    const int j = jj * 16 + lane;
                    const float v = (j < jmax) ? scb[i * MT + j] : -3.4e38f;
                    sreg[jj] = v;
                    tmax = sycl::fmax(tmax, v);
                }
                for (int off = 8; off > 0; off >>= 1)
                {
                    tmax = sycl::fmax(tmax, sycl::permute_group_by_xor(sg, tmax, off));
                }
                const float m_new = sycl::fmax(mreg[rr], tmax);
                float tsum = 0.0f;
#pragma unroll
                for (int jj = 0; jj < MT / 16; ++jj)
                {
                    const int j = jj * 16 + lane;
                    if (j < jmax)
                    { // probe&8: price the exp alone (outputs WRONG)
                        const float x = sreg[jj] - m_new;
                        const float e = (probe & 8) ? x * 0.5f + 1.0f : sycl::exp(x);
                        Pb[i * MT + j] = bf16(e);
                        tsum += e;
                    }
                    else
                    {
                        Pb[i * MT + j] = bf16(0.0f);
                    }
                }
                for (int off = 8; off > 0; off >>= 1)
                {
                    tsum += sycl::permute_group_by_xor(sg, tsum, off);
                }
                // exp(0) == 1 exactly, so the stable-max case skips the call.
                const float c = (m_new == mreg[rr]) ? 1.0f : sycl::exp(mreg[rr] - m_new);
                if (lane == 0)
                {
                    corr[i] = c;
                }
                lreg[rr] = lreg[rr] * c + tsum;
                mreg[rr] = m_new;
                ones = ones && (c == 1.0f);
            }
            if (lane == 0)
            {
                fl[sgid] = ones ? 1.0f : 0.0f;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        // 3) PV into the persistent fragments. Rescale first ONLY if some row
        //    moved its max this midtile (x*1.0f is exact, so skipping when all
        //    corr == 1 is bitwise-identical); the rare rescale spills each
        //    fragment through the subgroup's patch. Then probs A (SLM) x V'^T
        //    col-major B (slab) accumulate straight into the fragments.
        if (!(probe & 4))
        {
            const bool allone = fl[0] + fl[1] + fl[2] + fl[3] + fl[4] + fl[5] + fl[6] + fl[7] == 8.0f;
            if (!allone)
            {
#pragma unroll
                for (int i = 0; i < DPS; ++i)
                {
                    jm::joint_matrix_store(sg, oc[i], sycl::local_ptr<float>(patch), 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    for (int e = lane; e < 256; e += 16)
                    {
                        patch[e] *= corr[e / 16];
                    }
                    sycl::group_barrier(sg);
                    jm::joint_matrix_load(sg, oc[i], sycl::local_ptr<const float>(patch), 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
                }
            }
#pragma unroll
            for (int i = 0; i < DPS; ++i)
            {
                const int dg = sgid * DPS + i;
                jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 16, 16, jm::layout::row_major> pa;
                jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 16, jm::layout::col_major> vb;
#pragma unroll
                for (int kg = 0; kg < MT / 16; ++kg)
                {
                    jm::joint_matrix_load(sg, pa, sycl::local_ptr<const bf16>(Pb + kg * 16), MT);
                    jm::joint_matrix_load(
                        sg, vb,
                        sycl::global_ptr<const bf16>(Vh + static_cast<int64_t>(dg) * 16 * slab + (mt0 - k0) + kg * 16),
                        slab);
                    jm::joint_matrix_mad(sg, oc[i], pa, vb, oc[i]);
                }
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
    }
    // Store the running state back (valid rows only) through the patch.
#pragma unroll
    for (int i = 0; i < DPS; ++i)
    {
        const int dg = sgid * DPS + i;
        jm::joint_matrix_store(sg, oc[i], sycl::local_ptr<float>(patch), 16, jm::layout::row_major);
        sycl::group_barrier(sg);
        for (int e = lane; e < 256; e += 16)
        {
            const int64_t row = srow(e / 16);
            if (row >= 0)
            {
                state[row * (H + 2) + dg * 16 + e % 16] = patch[e];
            }
        }
        sycl::group_barrier(sg);
    }
    if (lane < 2)
    {
        const int64_t row = srow(sgid * 2 + lane);
        if (row >= 0)
        {
            state[row * (H + 2) + H] = mreg[lane];
            state[row * (H + 2) + H + 1] = lreg[lane];
        }
    }
}

class SyclBackend final : public Backend
{
  public:
    SyclBackend(int gpu_count, bool verbose)
    {
        std::vector<sycl::device> found;
        for (auto &p : sycl::platform::get_platforms())
        {
            if (p.get_backend() != sycl::backend::ext_oneapi_level_zero)
            {
                continue;
            }
            for (auto &d : p.get_devices())
            {
                if (d.is_gpu())
                {
                    found.push_back(d);
                }
            }
        }
        if (gpu_count < 1 || gpu_count > 2)
        {
            throw std::runtime_error("gpu_count must be 1 or 2 (tested configs)"); // GPUGPU
        }
        if (static_cast<int>(found.size()) < gpu_count)
        {
            throw std::runtime_error("need " + std::to_string(gpu_count) + " level-zero GPUs, found " +
                                     std::to_string(found.size()));
        }
        devs_.assign(found.begin(), found.begin() + gpu_count);

        // Peer access must be enabled BEFORE the spanning context is created:
        // the Level-Zero V2 adapter establishes cross-device mappings at context
        // creation (verified empirically — enabling after yields silently broken
        // peer reads/copies, not an error).
        if (gpu_count == 2)
        {
            if (!devs_[0].ext_oneapi_can_access_peer(devs_[1], sycl::ext::oneapi::peer_access::access_supported) ||
                !devs_[1].ext_oneapi_can_access_peer(devs_[0], sycl::ext::oneapi::peer_access::access_supported))
            {
                throw std::runtime_error("peer access unsupported between GPUs 0/1 — refusing host-staged fallback");
            }
            devs_[0].ext_oneapi_enable_peer_access(devs_[1]);
            devs_[1].ext_oneapi_enable_peer_access(devs_[0]);
        }

        // One context spanning all selected devices — required for peer USM.
        // GPUGPU: >2 devices assumes every pair shares this context/driver and
        // can enable peer access; PCIe switch topologies may not.
        ctx_ = sycl::context(devs_);
        for (auto &d : devs_)
        {
            qs_.emplace_back(ctx_, d, sycl::property::queue::in_order());
        }
        if (gpu_count == 2)
        {
            self_check_peer();
        }

        expf_nofma_ = std::getenv("ORACLE_GPU_EXPF_NOFMA") != nullptr;
        // GDN scan tier. 2 (default) is the column-parallel scan: one subgroup
        // per state column, state in registers, output norm in its own kernel.
        // 1 is the SLM scan (one work-group per value head), whose lanes per
        // output column ORACLE_GPU_GDN_LPD selects. 0 pins the device-memory
        // reference the SLM tier at LPD=1 is bitwise-checked against.
        if (const char *tier = std::getenv("ORACLE_GPU_GDN_TIER"))
        {
            const int v = std::atoi(tier);
            if (v >= 0 && v <= 2)
            {
                gdn_tier_ = v;
            }
        }
        if (const char *lpd = std::getenv("ORACLE_GPU_GDN_LPD"))
        {
            const int v = std::atoi(lpd);
            if (v == 0 || v == 1 || v == 2 || v == 4 || v == 8)
            {
                gdn_lpd_ = v;
                gdn_tier_ = v == 0 ? 0 : 1;  // pinning LPD selects the SLM tier
            }
        }
#if ORACLE_GPU_DNNL
        dnnl_on_ = std::getenv("ORACLE_GPU_NO_DNNL") == nullptr;
        dnnl_attn_off_ = std::getenv("ORACLE_GPU_NO_DNNL_ATTN") != nullptr;
        dnnl_decode_ = std::getenv("ORACLE_GPU_NO_DNNL_DECODE") == nullptr;
        if (const char *cap = std::getenv("ORACLE_GPU_GEMM_SCORE_CAP"))
        {
            gemm_cap_ = std::max<int64_t>(4096, std::atoll(cap)); // test lever
        }
        if (dnnl_on_)
        {
            for (size_t i = 0; i < devs_.size(); ++i)
            {
                dnnl_eng_.push_back(dnnl::sycl_interop::make_engine(devs_[i], ctx_));
                dnnl_strm_.push_back(dnnl::sycl_interop::make_stream(dnnl_eng_.back(), qs_[i]));
            }
            // Fused prefill attention (oneDNN Graph SDPA) gets its own engines
            // so its allocator can enforce the seal; its streams wrap the same
            // in-order queues, so it stays ordered against everything else.
            sdpa_on_ = !dnnl_attn_off_ && std::getenv("ORACLE_GPU_NO_SDPA") == nullptr;
            if (sdpa_on_)
            {
                sdpa_alloc_.emplace(dnnl::graph::sycl_interop::make_allocator(graph_alloc, graph_free));
                for (size_t i = 0; i < devs_.size(); ++i)
                {
                    sdpa_eng_.push_back(
                        dnnl::graph::sycl_interop::make_engine_with_allocator(devs_[i], ctx_, *sdpa_alloc_));
                    sdpa_strm_.push_back(dnnl::sycl_interop::make_stream(sdpa_eng_.back(), qs_[i]));
                }
            }
        }
#endif

        if (verbose)
        {
            for (size_t i = 0; i < devs_.size(); ++i)
            {
                std::fprintf(stderr, "[gpu] dev%zu: %s, %.1f GiB\n", i,
                             devs_[i].get_info<sycl::info::device::name>().c_str(),
                             devs_[i].get_info<sycl::info::device::global_mem_size>() / 1073741824.0);
            }
        }
    }

    ~SyclBackend() override
    {
        for (auto &q : qs_)
        {
            q.wait();
        }
    }

    int gpus() const override
    {
        return static_cast<int>(devs_.size());
    }
    std::string device_name(int dev) const override
    {
        return devs_[dev].get_info<sycl::info::device::name>();
    }
    int64_t free_mem(int dev) const override
    {
        return devs_[dev].get_info<sycl::ext::intel::info::device::free_memory>();
    }

    Buf alloc(int dev, int64_t bytes) override
    {
        if (sealed_)
        {
            report_post_load_alloc(dev, bytes);
        }
        void *p = sycl::malloc_device(static_cast<size_t>(bytes), devs_[dev], ctx_);
        if (!p)
        {
            throw std::runtime_error("gpu alloc failed (" + std::to_string(bytes) + " B on dev " + std::to_string(dev) +
                                     ")");
        }
        return Buf{p, dev, bytes};
    }

    // "Seal after load": every allocation the engine makes AFTER this is called
    // should have been reserved up front (the engine serves one request at a
    // time). Arm it after construction+warmup, run a representative workload,
    // and each hit names a buffer that grows at request time -- the worklist for
    // making the footprint fully static. mode 1 = log + continue (enumerate all
    // in one run), mode 2 = abort on first (the strict "crash and fix" loop).
    void seal_allocs(int mode) override
    {
        sealed_ = mode;
        post_load_bytes_ = 0;
        post_load_hits_ = 0;
#if ORACLE_GPU_DNNL
        g_graph_seal.store(mode);
#endif
    }

    void report_post_load_alloc(int dev, int64_t bytes)
    {
        post_load_hits_++;
        post_load_bytes_ += bytes;
        void *bt[24];
        const int n = backtrace(bt, 24);
        char **sym = backtrace_symbols(bt, n);
        std::fprintf(stderr,
                     "[seal] POST-LOAD alloc #%lld: %lld B (%.2f MiB) dev%d "
                     "(cumulative %.1f MiB)\n",
                     static_cast<long long>(post_load_hits_), static_cast<long long>(bytes), bytes / 1048576.0, dev,
                     post_load_bytes_ / 1048576.0);
        // Frames 2..6 skip alloc()/report; enough to name the owning ensure_*.
        for (int i = 2; sym && i < std::min(n, 7); ++i)
        {
            std::fprintf(stderr, "[seal]     %s\n", sym[i]);
        }
        std::free(sym);
        if (sealed_ == 2)
        {
            std::fprintf(stderr, "[seal] ABORT: allocation after load-seal (mode 2)\n");
            std::abort();
        }
    }
    Buf alloc_host(int64_t bytes) override
    {
        void *p = sycl::malloc_host(static_cast<size_t>(bytes), ctx_);
        if (!p)
        {
            throw std::runtime_error("gpu host-USM alloc failed (" + std::to_string(bytes) + " B)");
        }
        return Buf{p, -1, bytes};
    }
    void release(Buf &b) override
    {
        if (b.p)
        {
            sycl::free(b.p, ctx_);
        }
        b = Buf{};
    }

    void zero(int dev, const Buf &b, int64_t bytes) override
    {
        if (bytes < 0 || bytes > b.bytes)
        {
            throw std::runtime_error("gpu zero: range exceeds buffer");
        }
        qs_[dev].memset(b.p, 0, static_cast<size_t>(bytes));
    }

    void upload(const Buf &dst, const void *src, int64_t n) override
    {
        qs_[dst.dev < 0 ? 0 : dst.dev].memcpy(dst.p, src, static_cast<size_t>(n)).wait();
    }
    void download(const Buf &src, void *dst, int64_t n) override
    {
        qs_[src.dev < 0 ? 0 : src.dev].memcpy(dst, src.p, static_cast<size_t>(n)).wait();
    }
    void copy_d2d(const Buf &src, const Buf &dst, int64_t n) override
    {
        // Peer or same-device (host-USM legs route via the destination's queue,
        // or q0 when the destination itself is host USM).
        qs_[dst.dev < 0 ? (src.dev < 0 ? 0 : src.dev) : dst.dev].memcpy(dst.p, src.p, static_cast<size_t>(n));
    }

    void kv_interleave(int dev, const Buf &full, const Buf &a, const Buf &b, int64_t S, int64_t Kl, int64_t H) override
    {
        bf16 *F = as_bf16m(full);
        const bf16 *A = as_bf16(a);
        const bf16 *B = as_bf16(b);
        const int64_t KlH = Kl * H; // half-row (one device's heads)
        const int64_t KH = 2 * KlH; // full row (both devices' heads)
        qs_[dev].parallel_for(sycl::range<1>(static_cast<size_t>(S * KlH)), [=](sycl::id<1> gid) {
            const int64_t i = static_cast<int64_t>(gid[0]);
            const int64_t s = i / KlH;  // position
            const int64_t r = i % KlH;  // offset within a half-row
            F[s * KH + r] = A[i];       // heads [0, Kl)
            F[s * KH + KlH + r] = B[i]; // heads [Kl, 2*Kl)
        });
    }

    void set_flash_prefill(bool on) override
    {
        flash_prefill_ = on;
        // --flash-prefill also arms within-band flash DECODE at depth unless the
        // env pins a variant. ORACLE_GPU_FLASH_DECODE = 0|1|2|3|4|5:
        //   1 online split-K, 2 two-pass (global max, 2x K rebuild),
        //   3 lane-per-position (uncoalesced on B70 — dominated),
        //   4 single-rebuild + per-split max (fast but flips knife-edge tokens),
        //   5 single-rebuild + GLOBAL max (v4 speed + v2 accuracy),
        //   8 v5 + GQA grouping (one WG per KV head, K/V read once for all G query
        //     heads) — BITWISE IDENTICAL to v5, strictly faster where G>=2 —
        //     DEFAULT (E-series flip to 6/ESIMD in set_esimd_attn).
        // v8 @12K depth: 12B 1gpu 16.3->17.3, 12B 2gpu 26.6->31.3, 31B 2gpu
        // 12.1->13.8. See docs §"Within-band flash-DECODE tier".
        const char *e = std::getenv("ORACLE_GPU_FLASH_DECODE");
        flash_decode_ = e ? std::atoi(e) : (on ? 8 : 0);
    }
    void set_gemv_block(bool on) override
    {
        const char *e = std::getenv("ORACLE_GPU_GEMV_BLOCK");
        gemv_block_ = e ? (e[0] != '0') : on; // env forces; else model's choice
    }
    void set_esimd_attn(bool on) override
    {
        esimd_attn_ = on;
        // E-series default to the ESIMD variant when the flash tier is armed and
        // the env hasn't pinned a variant. ORACLE_GPU_FLASH_DECODE overrides.
        if (on && (flash_decode_ == 5 || flash_decode_ == 8) && std::getenv("ORACLE_GPU_FLASH_DECODE") == nullptr)
        {
            flash_decode_ = 6;
        }
    }

    void sync(int dev) override
    {
        qs_[dev].wait();
    }
    void sync_all() override
    {
        for (auto &q : qs_)
        {
            q.wait();
        }
        for (auto &q : cq_)
        {
            q.wait();
        }
    }

    // ---- kernels ----

#if ORACLE_GPU_DNNL
    // Generic strided GEMM on the XMX/DPAS engines: C[M,N] = A[M,Kd] @ B[Kd,N].
    // A/B bf16, C raw f32 accumulation or one RNE bf16 round after it — the
    // same rounding policy as the hand kernels; only the summation ORDER
    // differs, which is the flash tier's licence. A and C are row-major with a
    // leading stride; B takes both strides, so a row-major [O,D] weight or a
    // [S,kh,H] cache slice passes as a view with NO reorder (irun measured the
    // transposed-weight mapping at ~146 TFLOPs on the B70, so a blocked-layout
    // copy isn't worth the VRAM). Primitives are cached by shape+strides and
    // all carry the deterministic attr (no atomic split-k reductions): the tier
    // stays run-to-run and thread-count deterministic.
    void dnnl_mm(int dev, int64_t M, int64_t Kd, int64_t N, const void *A, int64_t lda, const void *B, int64_t bs0,
                 int64_t bs1, void *C, int64_t ldc, bool c_f32)
    {
        using dt = dnnl::memory::data_type;
        const dnnl::memory::desc a_md({M, Kd}, dt::bf16, dnnl::memory::dims{lda, 1});
        const dnnl::memory::desc b_md({Kd, N}, dt::bf16, dnnl::memory::dims{bs0, bs1});
        const dnnl::memory::desc c_md({M, N}, c_f32 ? dt::f32 : dt::bf16, dnnl::memory::dims{ldc, 1});
        const std::vector<int64_t> key{dev, M, Kd, N, lda, bs0, bs1, ldc, c_f32 ? 1 : 0};
        dnnl::matmul &prim = dnnl_prim(dev, key, [&] {
            dnnl::primitive_attr attr;
            attr.set_deterministic(true); // no atomic reductions: run-to-run bitwise
            return dnnl::matmul(
                dnnl::matmul::primitive_desc(dnnl_eng_[static_cast<size_t>(dev)], a_md, b_md, c_md, attr));
        });
        dnnl::memory a_m(a_md, dnnl_eng_[static_cast<size_t>(dev)], const_cast<void *>(A));
        dnnl::memory b_m(b_md, dnnl_eng_[static_cast<size_t>(dev)], const_cast<void *>(B));
        dnnl::memory c_m(c_md, dnnl_eng_[static_cast<size_t>(dev)], C);
        prim.execute(dnnl_strm_[static_cast<size_t>(dev)],
                     {{DNNL_ARG_SRC, a_m}, {DNNL_ARG_WEIGHTS, b_m}, {DNNL_ARG_DST, c_m}});
    }

    // Primitive for `key` from the shape cache, built by make() on a miss.
    // Attention GEMMs key on the live context length and prefill remainders on
    // their chunk size, so the shapes are open-ended: the cache is an LRU of
    // 1024 entries (~40 KiB of host memory each; a rebuild costs ~0.2 ms --
    // measured). Evicting first drains the owning device's queue so no queued
    // kernel outlives its primitive. ORACLE_GPU_DNNL_PRIM_CAP overrides the
    // capacity (a tiny cap exercises eviction).
    template <typename Make> dnnl::matmul &dnnl_prim(int dev, const std::vector<int64_t> &key, Make &&make)
    {
        static const size_t cap = [] {
            const char *e = std::getenv("ORACLE_GPU_DNNL_PRIM_CAP");
            return e ? std::max<size_t>(1, std::strtoull(e, nullptr, 10)) : size_t{1024};
        }();
        auto it = dnnl_prims_.find(key);
        if (it != dnnl_prims_.end())
        {
            dnnl_lru_.splice(dnnl_lru_.begin(), dnnl_lru_, it->second.lru);
            return it->second.prim;
        }
        dnnl::matmul prim = make();
        if (dnnl_prims_.size() >= cap)
        {
            auto old = dnnl_prims_.find(dnnl_lru_.back());
            qs_[static_cast<size_t>(old->second.dev)].wait();
            dnnl_prims_.erase(old);
            dnnl_lru_.pop_back();
        }
        dnnl_lru_.push_front(key);
        return dnnl_prims_.emplace(key, DnnlPrim{std::move(prim), dnnl_lru_.begin(), dev}).first->second.prim;
    }

    // True int8/XMX weight-decompression matmul: y[M,N] = x_bf16[M,Kd] @
    // dequant(w_s8[N,Kd], scales)^T. oneDNN dequantizes the int8 weight with the
    // per-32-group f16 scales INSIDE the primitive (no scratch — reads the int8
    // weight once) and runs it on the matrix engines. This is the q8 analogue of
    // dnnl_mm; the weight [N=O, Kd=D] int8 passes as a [Kd, N] view (strides
    // {1, D}) and the scales d[O, D/32] as a [Kd/32, N] view (strides {1, D/32}).
    void dnnl_mm_q8(int dev, int64_t M, int64_t Kd, int64_t N, const void *A, const void *Wq8, const void *Wscale,
                    void *C, int64_t ldc, bool c_f32)
    {
        using dt = dnnl::memory::data_type;
        const dnnl::memory::desc a_md({M, Kd}, dt::bf16, dnnl::memory::dims{Kd, 1});
        const dnnl::memory::desc b_md({Kd, N}, dt::s8, dnnl::memory::dims{1, Kd});
        const dnnl::memory::desc c_md({M, N}, c_f32 ? dt::f32 : dt::bf16, dnnl::memory::dims{ldc, 1});
        const dnnl::memory::desc s_md({Kd / 32, N}, dt::f16, dnnl::memory::dims{1, Kd / 32});
        const std::vector<int64_t> key{-dev - 1, M, Kd, N, ldc, c_f32 ? 1 : 0};
        dnnl::matmul &prim = dnnl_prim(dev, key, [&] {
            dnnl::primitive_attr attr;
            // weight scales vary per (Kd-group-of-32, N): mask over both weight dims,
            // group size 32 on Kd (dim 0), 1 on N (dim 1). (No set_deterministic —
            // it blocks the systolic int8-decompression path.)
            attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), {32, 1}, dt::f16);
            return dnnl::matmul(
                dnnl::matmul::primitive_desc(dnnl_eng_[static_cast<size_t>(dev)], a_md, b_md, c_md, attr));
        });
        dnnl::memory a_m(a_md, dnnl_eng_[static_cast<size_t>(dev)], const_cast<void *>(A));
        dnnl::memory b_m(b_md, dnnl_eng_[static_cast<size_t>(dev)], const_cast<void *>(Wq8));
        dnnl::memory c_m(c_md, dnnl_eng_[static_cast<size_t>(dev)], C);
        dnnl::memory s_m(s_md, dnnl_eng_[static_cast<size_t>(dev)], const_cast<void *>(Wscale));
        prim.execute(dnnl_strm_[static_cast<size_t>(dev)], {{DNNL_ARG_SRC, a_m},
                                                            {DNNL_ARG_WEIGHTS, b_m},
                                                            {DNNL_ARG_DST, c_m},
                                                            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, s_m}});
    }

    // DPAS attention for flash-tier prefill chunks (global layers, T > 1).
    // Since attn_fused_xmx, the k=v branch here is a FALLBACK
    // (ORACLE_GPU_NO_FUSED_ATTN) — the live users are sliding (ring) layers and
    // plain-K/V globals (E-series kv-shared), whose scratch is ring-bounded /
    // score-capped rather than context-scaled.
    // k=v layers first materialize K/V rows from source+rn ONCE per layer-chunk
    // (bitwise the rows attn_core rebuilds per query — see recompute_k), then
    // per query head:
    //   scores[Tq,S] = Q_h @ K^T                       (DPAS, f32)
    //   full-row causal softmax                        (attn_core's fixed-order
    //                                                   max/denom, bf16 probs,
    //                                                   zeros past the bound)
    //   Out_h[Tq,H]  = probs @ V                       (DPAS, one bf16 round)
    // Same per-element products as the bit-exact attn_core, with GEMM-ordered
    // sums and a true (not online) max — so it sits TIGHTER to the default path
    // than the online-softmax flash kernels, and runs at XMX rate. The zeroed
    // probs past a query's causal bound add exact +0 in the PV GEMM. Scores
    // scratch is [Tq,S] f32; Tq shrinks once S*4*T exceeds gemm_cap_ (default
    // 512MB — engages past ~128K context at chunk 1024).
    void gemm_attention(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int64_t T, int64_t S0, int n,
                        int G, int kh, int H, const KVRecompute kv, int64_t window = 0, int64_t ring = 0)
    {
        const int64_t S = S0 + T; // cache rows valid for this chunk's last query
        // Sliding layers (window > 0): only keys [lo, S) can be attended by any
        // query of this chunk; ring caches hold exactly those (ring >= window +
        // chunk), unwrapped below into linear scratch so the GEMMs read
        // contiguously. L is the scratch/key length; the softmax kernel applies
        // the band [M-window, M) per query.
        const int64_t lo = (window > 0) ? std::max<int64_t>(0, S0 - window + 1) : 0;
        const int64_t L = S - lo;
        const size_t sd = static_cast<size_t>(dev);
        const int64_t khH = static_cast<int64_t>(kh) * H;
        const int64_t nH = static_cast<int64_t>(n) * H;
        const bf16 *Km = K;
        const bf16 *Vm = V;
        if (ring > 0)
        {
            // Unwrap logical rows [lo, S) from the ring (row x lives at x % ring)
            // into kmat_/vmat_ — a ~L*khH bf16 gather, sub-ms vs the GEMMs it feeds.
            if (kmat_.size() < devs_.size())
            {
                kmat_.resize(devs_.size());
            }
            if (vmat_.size() < devs_.size())
            {
                vmat_.resize(devs_.size());
            }
            ensure_bytes(dev, kmat_[sd], L * khH * 2);
            ensure_bytes(dev, vmat_[sd], L * khH * 2);
            bf16 *KM = as_bf16m(kmat_[sd]);
            bf16 *VM = as_bf16m(vmat_[sd]);
            const int64_t W = ring, khHl = khH, lol = lo;
            qs_[dev].parallel_for(sycl::range<1>(static_cast<size_t>(L * khH)), [=](sycl::id<1> gid) {
                const int64_t i = static_cast<int64_t>(gid[0]);
                const int64_t src = ((lol + i / khHl) % W) * khHl + i % khHl;
                KM[i] = K[src];
                VM[i] = V[src];
            });
            Km = KM;
            Vm = VM;
        }
        else if (lo > 0)
        {
            Km = K + lo * khH; // linear sliding cache: just skip the dead prefix
            Vm = V + lo * khH;
        }
        if (kv.src)
        {
            if (kmat_.size() < devs_.size())
            {
                kmat_.resize(devs_.size());
            }
            if (vmat_.size() < devs_.size())
            {
                vmat_.resize(devs_.size());
            }
            ensure_bytes(dev, kmat_[sd], S * khH * 2);
            ensure_bytes(dev, vmat_[sd], S * khH * 2);
            bf16 *KM = as_bf16m(kmat_[sd]);
            bf16 *VM = as_bf16m(vmat_[sd]);
            const KVRecompute kvc = kv;
            const int half = H / 2;
            const int khl = kh;
            qs_[dev].parallel_for(sycl::range<1>(static_cast<size_t>(S * khH)), [=](sycl::id<1> gid) {
                const int64_t i = static_cast<int64_t>(gid[0]);
                const int64_t key = i / khH;
                const int64_t rem = i % khH;
                const int64_t kk = rem / H;
                const int d = static_cast<int>(rem % H);
                const bf16 *srcrow = kvc.src + key * khH + kk * H;
                const float rn = kvc.rn[key * khl + kk];
                KM[i] =
                    bf16(recompute_k(srcrow, rn, kvc.kscale, kvc.rope + key * 2 * kvc.rotated, kvc.rotated, half, d));
                VM[i] = bf16(static_cast<float>(srcrow[d]) * rn);
            });
            Km = KM;
            Vm = VM;
        }
        if (gsc_.size() < devs_.size())
        {
            gsc_.resize(devs_.size());
        }
        if (gpr_.size() < devs_.size())
        {
            gpr_.resize(devs_.size());
        }
        const int64_t Tq_cap = std::max<int64_t>(1, gemm_cap_ / (L * 4));
        const int64_t rows = std::min<int64_t>(Tq_cap, T);
        ensure_bytes(dev, gsc_[sd], rows * L * 4);
        ensure_bytes(dev, gpr_[sd], rows * L * 2);
        static const bool trace_bufs = std::getenv("ORACLE_TRACE_ATTN_BUFS") != nullptr;
        if (trace_bufs)
        {
            std::fprintf(stderr,
                         "[attn-buf] dev%d T=%lld L=%lld window=%lld kv.src=%d: "
                         "gsc_=%.0f gpr_=%.0f kmat_=%.0f vmat_=%.0f MiB\n",
                         dev, (long long)T, (long long)L, (long long)window, kv.src ? 1 : 0, gsc_[sd].bytes / 1048576.0,
                         gpr_[sd].bytes / 1048576.0, kmat_.size() > sd ? kmat_[sd].bytes / 1048576.0 : 0.0,
                         vmat_.size() > sd ? vmat_[sd].bytes / 1048576.0 : 0.0);
        }
        float *SC = as_f32m(gsc_[sd]);
        bf16 *PR = as_bf16m(gpr_[sd]);
        for (int64_t q0 = 0; q0 < T; q0 += Tq_cap)
        {
            const int64_t Tq = std::min<int64_t>(Tq_cap, T - q0);
            const int64_t P0 = S0 + q0; // global position of row 0 in this block
            for (int hd = 0; hd < n; ++hd)
            {
                const int khh = hd / G;
                dnnl_mm(dev, Tq, H, L, Q + (q0 * n + hd) * H, nH, Km + khh * H, 1, khH, SC, L,
                        /*c_f32=*/true);
                const int64_t Sl = L;
                const int64_t lol = lo, wnd = window;
                qs_[dev].submit([&](sycl::handler &h) {
                    sycl::local_accessor<float, 1> red(kWG / kSG, h);
                    h.parallel_for(sycl::nd_range<1>(Tq * kWG, kWG),
                                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                       auto sg = it.get_sub_group();
                                       const int64_t r = it.get_group(0);
                                       const int tid = static_cast<int>(it.get_local_id(0));
                                       const int sgid = static_cast<int>(sg.get_group_id()[0]);
                                       const int nsg = kWG / kSG;
                                       float *srow = SC + r * Sl;
                                       bf16 *prow = PR + r * Sl;
                                       // causal upper bound + sliding band lower bound, both in
                                       // scratch coordinates (key j = logical position lol + j).
                                       const int64_t M = P0 + r + 1 - lol; // keys [LB, M)
                                       const int64_t LB = (wnd > 0 && M - wnd > 0) ? M - wnd : 0;
                                       float m = -3.4e38f;
                                       for (int64_t j = LB + tid; j < M; j += kWG)
                                       {
                                           m = sycl::fmax(m, srow[j]);
                                       }
                                       for (int off = kSG / 2; off > 0; off >>= 1)
                                       {
                                           m = sycl::fmax(m, sycl::shift_group_left(sg, m, off));
                                       }
                                       m = sycl::group_broadcast(sg, m, 0);
                                       if (sg.get_local_id()[0] == 0)
                                       {
                                           red[sgid] = m;
                                       }
                                       it.barrier(sycl::access::fence_space::local_space);
                                       if (tid == 0)
                                       {
                                           float mm = red[0];
                                           for (int i2 = 1; i2 < nsg; ++i2)
                                           {
                                               mm = sycl::fmax(mm, red[i2]);
                                           }
                                           red[0] = mm;
                                       }
                                       it.barrier(sycl::access::fence_space::local_space);
                                       m = red[0];
                                       it.barrier(sycl::access::fence_space::local_space);
                                       float ss = 0.0f;
                                       for (int64_t j = LB + tid; j < M; j += kWG)
                                       {
                                           const float e = sycl::exp(srow[j] - m);
                                           srow[j] = e;
                                           ss += e;
                                       }
                                       ss = sg_sum(sg, ss);
                                       if (sg.get_local_id()[0] == 0)
                                       {
                                           red[sgid] = ss;
                                       }
                                       it.barrier(sycl::access::fence_space::local_space);
                                       if (tid == 0)
                                       {
                                           float s2 = 0.0f;
                                           for (int i2 = 0; i2 < nsg; ++i2)
                                           {
                                               s2 += red[i2]; // fixed order
                                           }
                                           red[0] = s2;
                                       }
                                       it.barrier(sycl::access::fence_space::local_space);
                                       const float denom = red[0];
                                       for (int64_t j = tid; j < LB; j += kWG)
                                       {
                                           prow[j] = bf16(0.0f);
                                       }
                                       for (int64_t j = LB + tid; j < M; j += kWG)
                                       {
                                           prow[j] = bf16(srow[j] / denom);
                                       }
                                       for (int64_t j = M + tid; j < Sl; j += kWG)
                                       {
                                           prow[j] = bf16(0.0f);
                                       }
                                   });
                });
                dnnl_mm(dev, Tq, L, H, PR, L, Vm + khh * H, khH, 1, Out + (q0 * n + hd) * H, nH,
                        /*c_f32=*/false);
            }
        }
    }

    // Fused causal prefill attention: one oneDNN Graph SDPA partition (the
    // micro_sdpa flash kernel) per chunk, replacing gemm_attention's per-head
    // QK^T GEMM -> f32 score table -> softmax -> bf16 probs -> PV GEMM loop.
    // GQA is expressed in 5-D so the existing buffers map with zero copies:
    //   Q/Out [T, n, H]   as [1, kh, G, T, H]  strides {-, G*H, H, n*H, 1}
    //   K/V   [S, kh, H]  as [1, kh, 1, L, H]  strides {-, H,   H, kh*H, 1}
    // and the chunk's causal bound is the bottom-right mask
    //   row + (L - T) >= col,  i.e. query row r sees keys [0, S0 + r],
    // built from GenIndex ops with L and T passed as runtime host scalars.
    // Q arrives pre-scaled (scale op = 1). Scores and the softmax stay f32 and
    // the probabilities enter the PV product as bf16 -- the same quantization
    // points as gemm_attention; against an f64 reference it measured equal or
    // lower error, and it is run-to-run deterministic (no split-K reduction).
    // Shapes key a compiled-partition LRU: a new (T, L) reuses the JIT'd kernel
    // and compiles in ~0.3-4 ms; a new kernel variant JITs once per machine
    // (~0.3 s, then the driver's persistent cache). No device allocations at
    // compile or execute (the seal-aware graph_alloc enforces that).
    struct SdpaPart
    {
        dnnl::graph::compiled_partition cp;
        dnnl::graph::logical_tensor q, k, v, o, scale, skv, sq, ninf;
        std::list<std::vector<int64_t>>::iterator lru;
        int dev = 0;
    };

    SdpaPart sdpa_build(int dev, int64_t T, int64_t L, int n, int kh, int H)
    {
        using lt = dnnl::graph::logical_tensor;
        using dnnl::graph::op;
        const int64_t G = n / kh;
        const lt::dims q_sz = {1, kh, G, T, H}, q_st = {T * n * H, G * H, H, static_cast<int64_t>(n) * H, 1};
        const lt::dims kv_sz = {1, kh, 1, L, H}, kv_st = {L * kh * H, H, H, static_cast<int64_t>(kh) * H, 1};
        const lt::dims sc_sz = {1, kh, G, T, L};
        const auto strided = lt::layout_type::strided;
        size_t id = 0;
        SdpaPart p;
        p.dev = dev;
        p.q = lt(id++, lt::data_type::bf16, q_sz, q_st);
        p.k = lt(id++, lt::data_type::bf16, kv_sz, kv_st);
        p.v = lt(id++, lt::data_type::bf16, kv_sz, kv_st);
        p.o = lt(id++, lt::data_type::bf16, q_sz, q_st);
        p.scale = lt(id++, lt::data_type::f32, 0, strided, lt::property_type::host_scalar);
        p.skv = lt(id++, lt::data_type::s32, 0, strided, lt::property_type::host_scalar);
        p.sq = lt(id++, lt::data_type::s32, 0, strided, lt::property_type::host_scalar);
        p.ninf = lt(id++, lt::data_type::f32, 0, strided, lt::property_type::host_scalar);
        const lt score(id++, lt::data_type::f32, sc_sz, strided);
        const lt scaled(id++, lt::data_type::f32, sc_sz, strided);
        const lt irow(id++, lt::data_type::s32, sc_sz, strided);
        const lt shifted(id++, lt::data_type::s32, sc_sz, strided);
        const lt bound(id++, lt::data_type::s32, sc_sz, strided);
        const lt icol(id++, lt::data_type::s32, sc_sz, strided);
        const lt keep(id++, lt::data_type::boolean, sc_sz, strided);
        const lt masked(id++, lt::data_type::f32, sc_sz, strided);
        const lt probs(id++, lt::data_type::bf16, sc_sz, strided);
        op bmm1(id++, op::kind::MatMul, "bmm1");
        bmm1.set_attr<bool>(op::attr::transpose_b, true);
        bmm1.add_inputs({p.q, p.k});
        bmm1.add_outputs({score});
        op smul(id++, op::kind::Multiply, "scale");
        smul.add_inputs({score, p.scale});
        smul.add_outputs({scaled});
        op gir(id++, op::kind::GenIndex, "row");
        gir.set_attr<int64_t>(op::attr::axis, -2);
        gir.add_inputs({scaled});
        gir.add_outputs({irow});
        op madd(id++, op::kind::Add, "row_plus_kv");
        madd.add_inputs({irow, p.skv});
        madd.add_outputs({shifted});
        op msub(id++, op::kind::Subtract, "minus_q");
        msub.add_inputs({shifted, p.sq});
        msub.add_outputs({bound});
        op gic(id++, op::kind::GenIndex, "col");
        gic.set_attr<int64_t>(op::attr::axis, -1);
        gic.add_inputs({scaled});
        gic.add_outputs({icol});
        op mge(id++, op::kind::GreaterEqual, "causal");
        mge.add_inputs({bound, icol});
        mge.add_outputs({keep});
        op sel(id++, op::kind::Select, "mask");
        sel.add_inputs({keep, scaled, p.ninf});
        sel.add_outputs({masked});
        op smx(id++, op::kind::SoftMax, "softmax");
        smx.set_attr<int64_t>(op::attr::axis, -1);
        smx.set_attr<std::string>(op::attr::mode, "inf_as_zero");
        smx.add_inputs({masked});
        smx.add_outputs({probs});
        op bmm2(id++, op::kind::MatMul, "bmm2");
        bmm2.add_inputs({probs, p.v});
        bmm2.add_outputs({p.o});
        dnnl::graph::graph g(dnnl::engine::kind::gpu);
        for (const op *o : {&bmm1, &smul, &gir, &madd, &msub, &gic, &mge, &sel, &smx, &bmm2})
        {
            g.add_op(*o);
        }
        g.finalize();
        auto parts = g.get_partitions();
        if (parts.size() != 1 || !parts[0].is_supported())
        {
            throw std::runtime_error("SDPA graph did not fuse into one partition (" + std::to_string(parts.size()) +
                                     ")");
        }
        p.cp = parts[0].compile({p.q, p.k, p.scale, p.skv, p.sq, p.ninf, p.v}, {p.o},
                                sdpa_eng_[static_cast<size_t>(dev)]);
        return p;
    }

    // Compiled partition for this shape (LRU, like dnnl_prim: chunked prefill
    // keys on the live context length). 1024 entries match oneDNN Graph's own
    // compiled-partition cache, which holds them anyway (~72 KiB of host memory
    // each, measured), and cover a 262K two-card ingest (514 shapes) without an
    // eviction. Evicting drains the owning queue so no queued kernel outlives
    // its partition. ORACLE_GPU_SDPA_CAP overrides the capacity;
    // ORACLE_TRACE_SDPA logs every compile with its cost.
    SdpaPart &sdpa_part(int dev, int64_t T, int64_t L, int n, int kh, int H)
    {
        static const size_t cap = [] {
            const char *e = std::getenv("ORACLE_GPU_SDPA_CAP");
            return e ? std::max<size_t>(1, std::strtoull(e, nullptr, 10)) : size_t{1024};
        }();
        static const bool trace = std::getenv("ORACLE_TRACE_SDPA") != nullptr;
        const std::vector<int64_t> key{dev, T, L, n, kh, H};
        auto it = sdpa_parts_.find(key);
        if (it != sdpa_parts_.end())
        {
            sdpa_lru_.splice(sdpa_lru_.begin(), sdpa_lru_, it->second.lru);
            return it->second;
        }
        const auto t0 = std::chrono::steady_clock::now();
        SdpaPart p = sdpa_build(dev, T, L, n, kh, H);
        if (trace)
        {
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[sdpa] dev%d compile T=%lld L=%lld: %.2f ms\n", dev, static_cast<long long>(T),
                         static_cast<long long>(L), ms);
        }
        if (sdpa_parts_.size() >= cap)
        {
            auto old = sdpa_parts_.find(sdpa_lru_.back());
            qs_[static_cast<size_t>(old->second.dev)].wait();
            sdpa_parts_.erase(old);
            sdpa_lru_.pop_back();
        }
        sdpa_lru_.push_front(key);
        p.lru = sdpa_lru_.begin();
        return sdpa_parts_.emplace(key, std::move(p)).first->second;
    }

    // Runs the fused causal attention for a T > 1 chunk at depth S0. Returns
    // false (caller falls back to gemm_attention) only if the partition could
    // not be built for this shape.
    bool graph_sdpa(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int64_t T, int64_t S0, int n,
                    int kh, int H)
    {
        const int64_t L = S0 + T;
        SdpaPart *p = nullptr;
        try
        {
            p = &sdpa_part(dev, T, L, n, kh, H);
        }
        catch (const std::exception &e)
        {
            std::fprintf(stderr, "[sdpa] T=%lld L=%lld unavailable (%s); using gemm_attention\n",
                         static_cast<long long>(T), static_cast<long long>(L), e.what());
            return false;
        }
        using dnnl::graph::tensor;
        const dnnl::engine &eng = sdpa_eng_[static_cast<size_t>(dev)];
        // Host scalars are read when the kernel is submitted.
        int32_t kv_len = static_cast<int32_t>(L), q_len = static_cast<int32_t>(T);
        float one = 1.0f, ninf = -std::numeric_limits<float>::infinity();
        const tensor tq(p->q, eng, const_cast<bf16 *>(Q)), tk(p->k, eng, const_cast<bf16 *>(K)),
            tv(p->v, eng, const_cast<bf16 *>(V)), to(p->o, eng, Out);
        p->cp.execute(sdpa_strm_[static_cast<size_t>(dev)],
                      {tq, tk, tensor::make_scalar_tensor(p->scale, &one), tensor::make_scalar_tensor(p->skv, &kv_len),
                       tensor::make_scalar_tensor(p->sq, &q_len), tensor::make_scalar_tensor(p->ninf, &ninf), tv},
                      {to});
        return true;
    }
#endif

    void matmul(int dev, const Buf &x, const Buf &w, const Buf &y, int64_t T, int64_t D, int64_t O, bool y_f32,
                const Clip *clip) override
    {
#if ORACLE_GPU_DNNL
        // Fast-prefill tier: BATCHED (T >= 2) unclipped matmuls run on DPAS/XMX.
        // Decode steps (T == 1) and every default-path call keep the bit-exact
        // kernel; clipped matmuls (E-series audio/vision ClippedEinsum) clamp the
        // INPUT before the product, which a oneDNN post-op can't express — they
        // stay put. (Was T >= 8; a spec-decode verify of 2-7 tokens is compute-
        // bound on the vector-FMA kernels — DPAS is ~2.5x faster there.)
        if (dnnl_on_ && flash_prefill_ && T >= 2 && clip == nullptr)
        {
            // The [O,D] row-major weight passes as a [D,O] view with strides {1,D}.
            dnnl_mm(dev, T, D, O, x.p, D, w.p, 1, D, y.p, O, y_f32);
            return;
        }
        // Decode GEMVs (T == 1) also go to oneDNN. This started as a forensic
        // A/B against irun, which uses oneDNN for its matmuls, and the answer
        // was that they were right: 27B BF16 two-card decode 17.55 -> 18.26
        // tok/s, +4.0%. Shape-aware routing for fused split-destination
        // projections and exact Qwen attention close the rest of the measured
        // dense-model gap. Q8 decode is unaffected (it runs MMVQ, not this
        // path).
        //
        // Not bitwise equal to the hand-written GEMV -- DPAS accumulates in its
        // own order -- so it is refereed against the f64 oracle instead, and
        // comes out slightly AHEAD of the kernel it replaces: at the final
        // decode position of the 0.8B probe, mean |d| 0.0230 vs 0.0238 and
        // max |d| 0.158 vs 0.163, same argmax. Deterministic run to run
        // (A/A bitwise). ORACLE_GPU_NO_DNNL_DECODE=1 restores the hand kernel,
        // which is the bit-exact path the low-precision gates use.
        //
        // Seal-safe: prewarm executes a T == 1 decode at maximum depth, so
        // every decode-shaped primitive is created and cached before the
        // allocation seal arms.
        if (dnnl_on_ && dnnl_decode_ && T == 1 && clip == nullptr)
        {
            dnnl_mm(dev, T, D, O, x.p, D, w.p, 1, D, y.p, O, y_f32);
            return;
        }
#endif
        const bf16 *X = as_bf16(x);
        const bf16 *W = as_bf16(w);
        bf16 *Yb = as_bf16m(y);
        float *Yf = as_f32m(y);
        const bool has_clip = clip != nullptr;
        const float cilo = has_clip ? static_cast<float>(bf16(static_cast<float>(clip->in_lo))) : 0.0f;
        const float cihi = has_clip ? static_cast<float>(bf16(static_cast<float>(clip->in_hi))) : 0.0f;
        const float colo = has_clip ? static_cast<float>(bf16(static_cast<float>(clip->out_lo))) : 0.0f;
        const float cohi = has_clip ? static_cast<float>(bf16(static_cast<float>(clip->out_hi))) : 0.0f;

        // T >= 2 uses the tiled path so a small BATCH (e.g. a spec-decode verify
        // of k+1 tokens) reads each weight row ONCE for all tokens instead of once
        // per token — the per-(t,o) accumulation is identical to the GEMV, so this
        // is bitwise-neutral. (Was T >= 8; verify batches are 2-9 tokens and were
        // paying (k+1)x the weight bandwidth on the per-token GEMV.)
        if (T >= 2)
        {
            // Prefill-tiled path: each work-group covers a [kTt tokens x 8 outputs]
            // tile; every weight element is read ONCE per tile instead of once per
            // token. The per-(t,o) accumulation order (lane-strided k, subgroup
            // tree) is IDENTICAL to the GEMV path below, so results are bitwise
            // the same regardless of which path runs.
            constexpr int kTt = 16;
            const int64_t tt = (T + kTt - 1) / kTt;
            const int64_t ot = (O + 8 - 1) / 8;
            qs_[dev].submit([&](sycl::handler &h) {
                sycl::local_accessor<float, 1> xs(kTt * kSG, h); // x chunk [kTt, 32]
                h.parallel_for(sycl::nd_range<1>(tt * ot * kWG, kWG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                   auto sg = it.get_sub_group();
                                   const int64_t wg = it.get_group(0);
                                   const int64_t t0 = (wg / ot) * kTt;
                                   const int64_t o0 = (wg % ot) * 8;
                                   const int tid = static_cast<int>(it.get_local_id(0));
                                   const int lane = static_cast<int>(sg.get_local_id()[0]);
                                   const int sgid = static_cast<int>(sg.get_group_id()[0]);
                                   const int64_t o = o0 + sgid;
                                   const int64_t tlim = sycl::min<int64_t>(kTt, T - t0);
                                   float acc[kTt];
                                   for (int i = 0; i < kTt; ++i)
                                   {
                                       acc[i] = 0.0f;
                                   }
                                   const bf16 *wr = W + o * D;
                                   for (int64_t k0 = 0; k0 < D; k0 += kSG)
                                   {
                                       // cooperative x-chunk load: [tlim, 32] with clip applied
                                       for (int i = tid; i < kTt * kSG; i += kWG)
                                       {
                                           const int xt = i / kSG, xk = i % kSG;
                                           float v = 0.0f;
                                           if (xt < tlim && k0 + xk < D)
                                           {
                                               v = static_cast<float>(X[(t0 + xt) * D + k0 + xk]);
                                               if (has_clip)
                                               {
                                                   v = sycl::fmin(sycl::fmax(v, cilo), cihi);
                                               }
                                           }
                                           xs[i] = v;
                                       }
                                       it.barrier(sycl::access::fence_space::local_space);
                                       if (o < O && k0 + lane < D)
                                       {
                                           const float wv = static_cast<float>(wr[k0 + lane]);
                                           for (int i = 0; i < kTt; ++i)
                                           {
                                               acc[i] = sycl::fma(xs[i * kSG + lane], wv, acc[i]);
                                           }
                                       }
                                       it.barrier(sycl::access::fence_space::local_space);
                                   }
                                   if (o >= O)
                                   {
                                       return;
                                   }
                                   for (int i = 0; i < static_cast<int>(tlim); ++i)
                                   {
                                       const float r = sg_sum(sg, acc[i]);
                                       if (lane != 0)
                                       {
                                           continue;
                                       }
                                       const int64_t oi = (t0 + i) * O + o;
                                       if (y_f32)
                                       {
                                           Yf[oi] = r;
                                       }
                                       else
                                       {
                                           float v = static_cast<float>(bf16(r));
                                           if (has_clip)
                                           {
                                               v = sycl::fmin(sycl::fmax(v, colo), cohi);
                                           }
                                           Yb[oi] = bf16(v);
                                       }
                                   }
                               });
            });
            return;
        }

        // Register-blocked GEMV: one subgroup per kRB consecutive output rows of
        // one token. The x value loads once per d and feeds kRB independent fma
        // chains; each chain accumulates in the exact lane-strided d order of the
        // single-output kernel and reduces through the same sg_sum shuffle tree,
        // so every output is BITWISE identical to the one-output-per-subgroup
        // form — the blocking only amortizes x loads and overlaps chain latency.
        // OFF unless gemv_block_ (E4B opt-in; see set_gemv_block): measured to
        // help E4B decode but regress the dense models and E2B. When on, a narrow
        // band of row lengths still prefers UNBLOCKED (D=7680 12B-down wants RB1;
        // D=5120/10240/15360 prefer blocked — ~15KB rows thrash four streams), so
        // rows with D in [RB1_MIND, RB1_MAXD) stay unblocked. Bitwise-neutral
        // either way (ORACLE_GPU_GEMV_RB1_MIND/_MAXD override for tuning).
        static const int64_t rb1_mind = [] {
            const char *e = std::getenv("ORACLE_GPU_GEMV_RB1_MIND");
            return e ? std::atoll(e) : 6144;
        }();
        static const int64_t rb1_maxd = [] {
            const char *e = std::getenv("ORACLE_GPU_GEMV_RB1_MAXD");
            return e ? std::atoll(e) : 9216;
        }();
        if (!gemv_block_ || (D >= rb1_mind && D < rb1_maxd))
        {
            const int64_t outs = T * O;
            const int64_t per_wg = kWG / kSG;
            const int64_t wgs = (outs + per_wg - 1) / per_wg;
            qs_[dev].parallel_for(sycl::nd_range<1>(wgs * kWG, kWG),
                                  [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                      auto sg = it.get_sub_group();
                                      const int64_t oi = it.get_group(0) * per_wg + sg.get_group_id()[0];
                                      if (oi >= outs)
                                      {
                                          return;
                                      }
                                      const int64_t t = oi / O, o = oi % O;
                                      const bf16 *xr = X + t * D;
                                      const bf16 *wr = W + o * D;
                                      float acc = 0.0f;
                                      for (int64_t d = sg.get_local_id()[0]; d < D; d += kSG)
                                      {
                                          float xv = static_cast<float>(xr[d]);
                                          if (has_clip)
                                          {
                                              xv = sycl::fmin(sycl::fmax(xv, cilo), cihi);
                                          }
                                          acc = sycl::fma(xv, static_cast<float>(wr[d]), acc);
                                      }
                                      acc = sg_sum(sg, acc);
                                      if (sg.get_local_id()[0] != 0)
                                      {
                                          return;
                                      }
                                      if (y_f32)
                                      {
                                          Yf[oi] = acc;
                                      }
                                      else
                                      {
                                          float v = static_cast<float>(bf16(acc));
                                          if (has_clip)
                                          {
                                              v = sycl::fmin(sycl::fmax(v, colo), cohi);
                                          }
                                          Yb[oi] = bf16(v);
                                      }
                                  });
            return;
        }
        constexpr int kRB = 4;
        const int64_t oblk = (O + kRB - 1) / kRB;
        const int64_t outs = T * oblk;
        const int64_t per_wg = kWG / kSG;
        const int64_t wgs = (outs + per_wg - 1) / per_wg;
        qs_[dev].parallel_for(sycl::nd_range<1>(wgs * kWG, kWG),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                  auto sg = it.get_sub_group();
                                  const int64_t bi = it.get_group(0) * per_wg + sg.get_group_id()[0];
                                  if (bi >= outs)
                                  {
                                      return;
                                  }
                                  const int64_t t = bi / oblk, o0 = (bi % oblk) * kRB;
                                  const int rlim = static_cast<int>(sycl::min<int64_t>(kRB, O - o0));
                                  const bf16 *xr = X + t * D;
                                  const bf16 *wr = W + o0 * D;
                                  float acc[kRB] = {0.0f, 0.0f, 0.0f, 0.0f};
                                  if (rlim == kRB)
                                  {
                                      for (int64_t d = sg.get_local_id()[0]; d < D; d += kSG)
                                      {
                                          float xv = static_cast<float>(xr[d]);
                                          if (has_clip)
                                          {
                                              xv = sycl::fmin(sycl::fmax(xv, cilo), cihi);
                                          }
#pragma unroll
                                          for (int r = 0; r < kRB; ++r)
                                              acc[r] = sycl::fma(xv, static_cast<float>(wr[r * D + d]), acc[r]);
                                      }
                                  }
                                  else
                                  {
                                      for (int64_t d = sg.get_local_id()[0]; d < D; d += kSG)
                                      {
                                          float xv = static_cast<float>(xr[d]);
                                          if (has_clip)
                                              xv = sycl::fmin(sycl::fmax(xv, cilo), cihi);
                                          for (int r = 0; r < rlim; ++r)
                                              acc[r] = sycl::fma(xv, static_cast<float>(wr[r * D + d]), acc[r]);
                                      }
                                  }
                                  for (int r = 0; r < rlim; ++r)
                                  {
                                      const float red = sg_sum(sg, acc[r]);
                                      if (sg.get_local_id()[0] != 0)
                                          continue;
                                      const int64_t oi = t * O + o0 + r;
                                      if (y_f32)
                                      {
                                          Yf[oi] = red;
                                      }
                                      else
                                      {
                                          float v = static_cast<float>(bf16(red));
                                          if (has_clip)
                                          {
                                              // Clamp against the bf16-cast bounds (torch semantics: the
                                              // scalar bound converts to the tensor dtype), so bound-clamped
                                              // outputs stay on the bf16 grid. Differs from the CPU twin's
                                              // f64 bounds only when a clamp actually binds.
                                              v = sycl::fmin(sycl::fmax(v, colo), cohi);
                                          }
                                          Yb[oi] = bf16(v);
                                      }
                                  }
                              });
    }

    void rmsnorm(int dev, const Buf &x, const Buf &scale, const Buf &y, int64_t rows, int64_t dim, float eps) override
    {
        const bf16 *X = as_bf16(x);
        bf16 *Y = as_bf16m(y);
        const float *S = scale ? as_f32(scale) : nullptr;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(kWG, h);
            h.parallel_for(sycl::nd_range<1>(rows * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int64_t r = it.get_group(0);
                const int tid = static_cast<int>(it.get_local_id(0));
                const bf16 *xr = X + r * dim;
                float s = 0.0f;
                for (int64_t i = tid; i < dim; i += kWG)
                {
                    const float v = static_cast<float>(xr[i]);
                    s = sycl::fma(v, v, s);
                }
                slm[tid] = s;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                { // fixed halving tree
                    if (tid < off)
                    {
                        slm[tid] += slm[tid + off];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const float rn = cr_rn_f32(cr_div_f32(slm[0], static_cast<float>(dim)) + eps);
                bf16 *yr = Y + r * dim;
                for (int64_t i = tid; i < dim; i += kWG)
                {
                    const float v = static_cast<float>(xr[i]) * rn;
                    yr[i] = bf16(S ? v * S[i] : v);
                }
            });
        });
    }

    void rms_scale(int dev, const Buf &x, const Buf &rn_out, int64_t rows, int64_t dim, float eps) override
    {
        const bf16 *X = as_bf16(x);
        float *R = as_f32m(rn_out);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(kWG, h);
            h.parallel_for(sycl::nd_range<1>(rows * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int64_t r = it.get_group(0);
                const int tid = static_cast<int>(it.get_local_id(0));
                const bf16 *xr = X + r * dim;
                float s = 0.0f; // SAME reduction as rmsnorm (fixed halving tree)
                for (int64_t i = tid; i < dim; i += kWG)
                {
                    const float v = static_cast<float>(xr[i]);
                    s = sycl::fma(v, v, s);
                }
                slm[tid] = s;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                {
                    if (tid < off)
                    {
                        slm[tid] += slm[tid + off];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                if (tid == 0)
                {
                    R[r] = cr_rn_f32(cr_div_f32(slm[0], static_cast<float>(dim)) + eps);
                }
            });
        });
    }

    void rope(int dev, const Buf &qk, int64_t T, int n, int H, const Buf &table, int rotated, int64_t pos0) override
    {
        bf16 *Q = as_bf16m(qk);
        const float *Tab = as_f32(table); // [max_pos, 2, rotated] sin then cos
        const int half = H / 2;           // pair offset is H/2 even under partial rotation
        qs_[dev].parallel_for(sycl::range<1>(T * n * rotated), [=](sycl::id<1> gid) {
            const int64_t i = gid[0];
            const int d = static_cast<int>(i % rotated);
            const int64_t tn = i / rotated;
            const int64_t t = tn / n;
            bf16 *row = Q + tn * H;
            const float *tr = Tab + (pos0 + t) * 2 * rotated;
            const float s = tr[d], c = tr[rotated + d];
            const float a = static_cast<float>(row[d]);
            const float b = static_cast<float>(row[d + half]);
            row[d] = bf16(a * c - b * s);
            row[d + half] = bf16(b * c + a * s);
        });
    }

    void rope_qwen(int dev, const Buf &qk, int64_t T, int n, int head_dim,
                   int rotary_dim, const Buf &table, int64_t pos0) override
    {
        if (rotary_dim <= 0 || rotary_dim > head_dim || rotary_dim % 2)
        {
            throw std::runtime_error("rope_qwen: invalid rotary dimension");
        }
        bf16 *Q = as_bf16m(qk);
        const float *Tab = as_f32(table);
        const int pairs = rotary_dim / 2;
        qs_[dev].parallel_for(sycl::range<1>(T * n * pairs), [=](sycl::id<1> gid) {
            const int64_t i = gid[0];
            const int d = static_cast<int>(i % pairs);
            const int64_t tn = i / pairs;
            const int64_t t = tn / n;
            bf16 *row = Q + tn * head_dim;
            const float *tr = Tab + (pos0 + t) * 2 * pairs;
            const float s = tr[d], c = tr[pairs + d];
            const float a = static_cast<float>(row[d]);
            const float b = static_cast<float>(row[d + pairs]);
            // Qwen casts cos/sin to the activation dtype, materializes both
            // products, then materializes their sum.
            const bf16 ac(a * c), bs(-b * s);
            const bf16 bc(b * c), as(a * s);
            row[d] = bf16(static_cast<float>(ac) + static_cast<float>(bs));
            row[d + pairs] =
                bf16(static_cast<float>(bc) + static_cast<float>(as));
        });
    }

    void qkv_split(int dev, const Buf &qkv, const Buf &q, const Buf &k,
                   const Buf &v, int64_t T, int64_t D) override
    {
        const bf16 *X = as_bf16(qkv);
        bf16 *Q = as_bf16m(q);
        bf16 *K = as_bf16m(k);
        bf16 *V = as_bf16m(v);
        qs_[dev].parallel_for(
            sycl::range<1>(static_cast<size_t>(T * D)),
            [=](sycl::id<1> gid) {
                const int64_t i = static_cast<int64_t>(gid[0]);
                const int64_t t = i / D;
                const int64_t d = i % D;
                const bf16 *row = X + t * 3 * D;
                Q[i] = row[d];
                K[i] = row[D + d];
                V[i] = row[2 * D + d];
            });
    }

    void replace_rows_bf16(int dev, const Buf &activation,
                           const Buf &image_features,
                           const Buf &row_for_token, int64_t T,
                           int64_t D) override
    {
        bf16 *X = as_bf16m(activation);
        const bf16 *F = as_bf16(image_features);
        const int32_t *R = static_cast<const int32_t *>(row_for_token.p);
        qs_[dev].parallel_for(
            sycl::range<1>(static_cast<size_t>(T * D)),
            [=](sycl::id<1> gid) {
                const int64_t i = static_cast<int64_t>(gid[0]);
                const int64_t t = i / D;
                const int32_t r = R[t];
                if (r >= 0)
                {
                    X[i] = F[static_cast<int64_t>(r) * D + i % D];
                }
            });
    }

    void concat_rows_bf16(int dev, const Buf &a, const Buf &b,
                          const Buf &out, int64_t rows,
                          int64_t D) override
    {
        const bf16 *A = as_bf16(a);
        const bf16 *B = as_bf16(b);
        bf16 *O = as_bf16m(out);
        qs_[dev].parallel_for(
            sycl::range<1>(static_cast<size_t>(rows * 2 * D)),
            [=](sycl::id<1> gid) {
                const int64_t i = static_cast<int64_t>(gid[0]);
                const int64_t row = i / (2 * D);
                const int64_t col = i % (2 * D);
                O[i] = col < D ? A[row * D + col]
                               : B[row * D + col - D];
            });
    }

    void attention(int dev, const Buf &q, const Buf &k, const Buf &v, const Buf &out, int64_t T, int64_t S0, int64_t S,
                   int n, int kh, int H, int64_t window, int64_t ring) override
    {
        attn_dispatch(dev, as_bf16(q), as_bf16(k), as_bf16(v), as_bf16m(out), T, S0, S, n, kh, H, window, ring,
                      KVRecompute{});
    }

    // k=v global cache-sharing: rebuild K/V from the stored source + rn inside
    // attention (bit-exact; halves the global cache). Global k_eq_v layers only,
    // so window==0 and the cache is linear (ring==0). See KVRecompute/recompute_k.
    void attention_kshare(int dev, const Buf &q, const Buf &src, const Buf &rn, const Buf &kscale, const Buf &rope,
                          int rotated, const Buf &out, int64_t T, int64_t S0, int64_t S, int n, int kh, int H) override
    {
        const KVRecompute kv{as_bf16(src), as_f32(rn), as_f32(kscale), as_f32(rope), rotated};
        attn_dispatch(dev, as_bf16(q), nullptr, nullptr, as_bf16m(out), T, S0, S, n, kh, H,
                      /*window=*/0, /*ring=*/0, kv);
    }

    // Derive one key-slab of K' rows [kk][key][H] and V'^T [kk][H][key] from
    // the k=v source into fused_kv_ — the same per-element bf16 rounds as the
    // kmat_/vmat_ gather (bitwise recompute_k / bf16(src*rn)), windowed to
    // [k0, k1) and zero-padded to the midtile boundary so a partial final
    // midtile multiplies exact zeros.
    void fused_derive_slab(int dev, const KVRecompute &kv, int kh, int H, int64_t slab, int64_t k0, int64_t k1)
    {
        const size_t sd = static_cast<size_t>(dev);
        bf16 *Kd = as_bf16m(fused_kv_[sd]);
        bf16 *Vt = Kd + static_cast<int64_t>(kh) * slab * H;
        const int64_t pad = std::min<int64_t>(slab, ((k1 - k0 + kFusedMT - 1) / kFusedMT) * kFusedMT);
        const KVRecompute kvc = kv;
        const int half = H / 2, khl = kh, Hl = H;
        const int64_t k0l = k0, k1l = k1, slabl = slab;
        qs_[dev].parallel_for(sycl::range<1>(static_cast<size_t>(pad * khl * Hl)), [=](sycl::id<1> gid) {
            const int64_t i = static_cast<int64_t>(gid[0]);
            const int64_t ko = i / (khl * Hl);
            const int64_t rem = i % (khl * Hl);
            const int kk = static_cast<int>(rem / Hl);
            const int d = static_cast<int>(rem % Hl);
            const int64_t key = k0l + ko;
            bf16 kd(0.0f), vd(0.0f);
            if (key < k1l)
            {
                const bf16 *srcrow = kvc.src + (key * khl + kk) * Hl;
                const float rn = kvc.rn[key * khl + kk];
                kd = bf16(recompute_k(srcrow, rn, kvc.kscale, kvc.rope + key * 2 * kvc.rotated, kvc.rotated, half, d));
                vd = bf16(static_cast<float>(srcrow[d]) * rn);
            }
            Kd[(static_cast<int64_t>(kk) * slabl + ko) * Hl + d] = kd;
            Vt[(static_cast<int64_t>(kk) * Hl + d) * slabl + ko] = vd;
        });
    }

    // Fused XMX flash attention driver (k=v global layers, T > 1): slab loop
    // (derive -> attn per slab, running state carried in fused_state_) plus the
    // O/l epilogue. Scratch is bounded — the slab is ORACLE_FUSED_SLAB keys
    // (default 4096, L2-resident) and the state is chunk-scaled — so nothing
    // here grows with context depth, unlike gemm_attention's kmat_/vmat_.
    void fused_attention(int dev, const bf16 *Q, bf16 *Out, int64_t T, int64_t S0, int n, int G, int kh, int H,
                         const KVRecompute kv)
    {
        const size_t sd = static_cast<size_t>(dev);
        const int64_t S = S0 + T;
        static const int64_t slab_cfg = [] {
            const char *e = std::getenv("ORACLE_FUSED_SLAB");
            int64_t v = e ? std::atoll(e) : 4096;
            v = std::max<int64_t>(kFusedMT, std::min<int64_t>(v, 65536));
            return ((v + kFusedMT - 1) / kFusedMT) * kFusedMT;
        }();
        const int64_t slab = slab_cfg;
        if (fused_kv_.size() < devs_.size())
        {
            fused_kv_.resize(devs_.size());
            fused_state_.resize(devs_.size());
        }
        ensure_bytes(dev, fused_kv_[sd], 4LL * kh * slab * H);
        ensure_bytes(dev, fused_state_[sd], T * n * (H + 2) * 4);
        static const bool trace_bufs = std::getenv("ORACLE_TRACE_ATTN_BUFS") != nullptr;
        if (trace_bufs)
        {
            std::fprintf(stderr, "[attn-buf] dev%d T=%lld S=%lld fused: kv=%.0f state=%.0f MiB (slab=%lld)\n", dev,
                         static_cast<long long>(T), static_cast<long long>(S), fused_kv_[sd].bytes / 1048576.0,
                         fused_state_[sd].bytes / 1048576.0, static_cast<long long>(slab));
        }
        float *state = as_f32m(fused_state_[sd]);
        const bf16 *Kd = as_bf16(fused_kv_[sd]);
        const bf16 *Vt = Kd + static_cast<int64_t>(kh) * slab * H;
        const int64_t wgpk = (T * G + kFusedBM - 1) / kFusedBM;
        static const int probe_cfg = [] { // forensic phase pricing, outputs WRONG when set
            const char *e = std::getenv("ORACLE_FUSED_PROBE");
            return e ? std::atoi(e) : 0;
        }();
        const int probe = probe_cfg;
        const int Hl = H, nl = n, Gl = G;
        const int64_t Tl = T, S0l = S0, slabl = slab;
        for (int64_t k0 = 0; k0 < S; k0 += slab)
        {
            const int64_t k1 = std::min<int64_t>(S, k0 + slab);
            fused_derive_slab(dev, kv, kh, H, slab, k0, k1);
            const int64_t k0l = k0, k1l = k1;
            qs_[dev].submit([&](sycl::handler &h) {
                sycl::local_accessor<bf16, 1> Qs(kFusedBM * kFusedH, h);
                sycl::local_accessor<float, 1> scb(kFusedBM * kFusedMT, h);
                sycl::local_accessor<bf16, 1> Pb(kFusedBM * kFusedMT, h);
                sycl::local_accessor<float, 1> st(kFusedBM + 8, h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(kh * wgpk) * kFusedWG, kFusedWG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                                   attn_fused_xmx(it, it.get_sub_group(), &Qs[0], &scb[0], &Pb[0], &st[0], Q, Kd, Vt,
                                                  state, Tl, nl, Gl, S0l, k0l, k1l, slabl, wgpk, probe);
                               });
            });
        }
        bf16 *O = Out;
        qs_[dev].parallel_for(sycl::range<1>(static_cast<size_t>(T * n * Hl)), [=](sycl::id<1> gid) {
            const int64_t i = static_cast<int64_t>(gid[0]);
            const int64_t row = i / Hl;
            O[i] = bf16(state[row * (Hl + 2) + i % Hl] / state[row * (Hl + 2) + Hl + 1]);
        });
    }

    // Shared SLM/gmem-scores dispatch. Below the SLM cap the scores are an SLM
    // local_accessor; above it, a global-memory scratch slice — same attn_core,
    // bit-identical. `kv.src` non-null => rebuild K/V from source+rn (k=v).
    // Streaming (flash) global-attention submit (window==0 only). Query-blocked
    // (attn_flash_qb) for prefill (T>1: K/V read+recomputed once per BQ queries);
    // single-query (attn_flash) for a decode step (T==1, no block to share).
    void submit_flash(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int64_t T, int64_t S0, int n,
                      int G, int kh, int H, const KVRecompute kv, int64_t window = 0, int64_t ring = 0)
    {
        if (T > 1)
        {
            // Fused XMX flash attention for k=v global layers: bounded slab
            // scratch instead of full-context kmat_/vmat_ + gsc_/gpr_, and the
            // K/V stream is read once per query block instead of once per GEMM.
            // ORACLE_GPU_NO_FUSED_ATTN reverts to the DPAS/qb paths below —
            // getenv stays LIVE (the gemm-kshare unit gate pins the fallback
            // via setenv); T>1 only, so decode never pays the environ scan.
            // H == kFusedH: the kernel's fragment/register layout is compiled
            // for the family's global head_dim; any other shape falls back.
            const bool no_fused = std::getenv("ORACLE_GPU_NO_FUSED_ATTN") != nullptr;
            if (kv.src && window == 0 && H == kFusedH && !no_fused)
            {
                fused_attention(dev, Q, Out, T, S0, n, G, kh, H, kv);
                return;
            }
#if ORACLE_GPU_DNNL
            // DPAS (GEMM) attention when built with oneDNN; the query-blocked
            // kernel below stays as the fallback (ORACLE_GPU_NO_DNNL[_ATTN]).
            // window/ring > 0 (sliding layers) reach here only via the DNNL-gated
            // dispatch in attention() — the fallback kernels are causal-global only.
            // Plain causal global layers (every Qwen layer) take the fused
            // oneDNN Graph SDPA; gemm_attention is its fallback and A/B
            // control (ORACLE_GPU_NO_SDPA).
            if (dnnl_on_ && !dnnl_attn_off_)
            {
                const bool plain = kv.src == nullptr && window == 0 && ring == 0;
                if (sdpa_on_ && plain && graph_sdpa(dev, Q, K, V, Out, T, S0, n, kh, H))
                {
                    return;
                }
                // Once SDPA qualified at prewarm, gemm_attention's scratch is
                // not reserved: a sealed backend takes the allocation-free
                // streaming kernel below for a shape SDPA could not build.
                if (!(sdpa_on_ && plain && sealed_ != 0 && !gemm_attn_reserved_))
                {
                    gemm_attention(dev, Q, K, V, Out, T, S0, n, G, kh, H, kv, window, ring);
                    return;
                }
            }
#endif
            (void)window;
            (void)ring;
            const int BQ = kFlashBQ, TK = kFlashTileK;
            const int64_t blocks = (T + BQ - 1) / BQ;
            qs_[dev].submit([&](sycl::handler &h) {
                sycl::local_accessor<float, 1> Qs(BQ * H, h);
                sycl::local_accessor<float, 1> acc(BQ * H, h);
                sycl::local_accessor<float, 1> sc(BQ * TK, h);
                sycl::local_accessor<float, 1> st(3 * BQ, h);
                h.parallel_for(sycl::nd_range<1>(blocks * n * kWG, kWG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                   attn_flash_qb(it, it.get_sub_group(), &Qs[0], &acc[0], &sc[0], &st[0], Q, K, V, Out,
                                                 T, n, G, kh, H, S0, kv, BQ, TK);
                               });
            });
        }
        else
        {
            const int TILE = 512;
            qs_[dev].submit([&](sycl::handler &h) {
                sycl::local_accessor<float, 1> ts(TILE, h);
                sycl::local_accessor<float, 1> acc(H, h);
                sycl::local_accessor<float, 1> red(kWG / kSG, h);
                h.parallel_for(sycl::nd_range<1>(T * n * kWG, kWG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                   attn_flash(it, it.get_sub_group(), &ts[0], &acc[0], &red[0], Q, K, V, Out, n, G, kh,
                                              H, S0, kv, TILE);
                               });
            });
        }
    }

    // OpenCL flash-decode partial (variant 7): irun's lane-owns-position kernel
    // ported to our k=v layout, runtime-compiled via kernel_compiler and
    // dispatched on our queue — to test whether ocloc/IGC OpenCL codegen closes
    // the k=v gap our SYCL leaves. Writes the SAME [acc[H] | m | l] partial
    // layout as v5/v6 so the existing SYCL combine finishes it. GRP=256.
    static const char *ocl_flash_src()
    {
        return R"CLC(
inline float bf2f(ushort b){ return as_float((uint)b << 16); }
inline float rbf(float x){ uint u=as_uint(x); uint r=(u + 0x7fff + ((u>>16)&1u))>>16; return as_float(r<<16); }
__attribute__((reqd_work_group_size(256,1,1)))
kernel void flash_partial(
    global float* P, global const ushort* Q, global const ushort* SRC,
    global const float* RN, global const float* KSC, global const float* ROPE,
    long M, long lo, long ring, int G, int kh, int H, int rotated, int nsplit, long stride){
  const int grp = get_group_id(0);
  const int hd = grp / nsplit, s = grp % nsplit;
  const int lid = get_local_id(0), GRP = 256;
  const int khh = hd / G, hf = H/2;
  const long chunk = (M + nsplit - 1)/nsplit;
  const long k0 = (long)s*chunk, k1 = min(k0+chunk, M);
  const int clen = (int)(k1-k0);
  local float qsl[512];
  local float scores[1024];
  local float red[256];
  for (int d=lid; d<H; d+=GRP) qsl[d] = bf2f(Q[(long)hd*H + d]);
  barrier(CLK_LOCAL_MEM_FENCE);
  global float* out = P + ((long)hd*nsplit + s)*stride;
  if (clen<=0){ if(lid==0){out[H]=-3.4e38f; out[H+1]=0.0f;} for(int d=lid;d<H;d+=GRP) out[d]=0.0f; return; }
  // Pass A: lane owns positions; rebuild K, full dot in registers.
  float m_lane = -3.4e38f;
  for (int i=lid; i<clen; i+=GRP){
    const long key = k0+i;
    const long row = ring ? (lo+key)%ring : (lo+key);
    global const ushort* srow = SRC + (row*kh+khh)*H;
    const float rnv = RN[row*kh+khh];
    global const float* rp = ROPE + row*2*rotated;   // sin[rotated], cos[rotated]
    float dp = 0.0f;
    for (int d=0; d<hf; d++){
      const float kn_lo = rbf(bf2f(srow[d])*rnv*KSC[d]);
      const float kn_hi = rbf(bf2f(srow[d+hf])*rnv*KSC[d+hf]);
      if (d < rotated){
        const float sn=rp[d], cs=rp[rotated+d];
        dp += qsl[d]*rbf(kn_lo*cs - kn_hi*sn) + qsl[d+hf]*rbf(kn_hi*cs + kn_lo*sn);
      } else {
        dp += qsl[d]*kn_lo + qsl[d+hf]*kn_hi;
      }
    }
    scores[i]=dp; m_lane=max(m_lane,dp);
  }
  red[lid]=m_lane; barrier(CLK_LOCAL_MEM_FENCE);
  for(int t=GRP>>1;t>0;t>>=1){ if(lid<t) red[lid]=max(red[lid],red[lid+t]); barrier(CLK_LOCAL_MEM_FENCE); }
  const float m = red[0]; barrier(CLK_LOCAL_MEM_FENCE);
  float l_lane=0.0f;
  for(int i=lid;i<clen;i+=GRP){ float e=exp(scores[i]-m); scores[i]=e; l_lane+=e; }
  red[lid]=l_lane; barrier(CLK_LOCAL_MEM_FENCE);
  for(int t=GRP>>1;t>0;t>>=1){ if(lid<t) red[lid]+=red[lid+t]; barrier(CLK_LOCAL_MEM_FENCE); }
  const float l = red[0];
  // Pass B: lane owns HD dims; V = bf16(src*rn), no rope/scale.
  for(int d=lid; d<H; d+=GRP){
    float acc=0.0f;
    for(int i=0;i<clen;i++){
      const long key=k0+i; const long row=ring?(lo+key)%ring:(lo+key);
      acc += scores[i]*rbf(bf2f(SRC[(row*kh+khh)*H+d])*RN[row*kh+khh]);
    }
    out[d]=acc;
  }
  if(lid==0){ out[H]=m; out[H+1]=l; }
}
)CLC";
    }

    void ensure_ocl_kernel(int dev)
    {
        if (ocl_kernels_.size() < devs_.size())
        {
            ocl_kernels_.resize(devs_.size());
        }
        if (ocl_kernels_[static_cast<size_t>(dev)])
        {
            return;
        }
        namespace syclex = sycl::ext::oneapi::experimental;
        auto &q = qs_[static_cast<size_t>(dev)];
        auto src_kb =
            syclex::create_kernel_bundle_from_source(q.get_context(), syclex::source_language::opencl, ocl_flash_src());
        auto exe_kb = syclex::build(src_kb);
        ocl_kernels_[static_cast<size_t>(dev)] =
            std::make_shared<sycl::kernel>(exe_kb.ext_oneapi_get_kernel("flash_partial"));
    }

    // Variant 7: OpenCL partial (k=v only) + SYCL combine (reuses v5/v6 layout).
    void submit_flash_decode_ocl(int dev, const bf16 *Q, bf16 *Out, int n, int G, int kh, int H, int64_t M, int64_t lo,
                                 int64_t ring, const KVRecompute kv)
    {
        constexpr int SC = 1024;
        int nsplit = 1;
        while (nsplit < 64 && static_cast<int64_t>(n) * (nsplit * 2) <= 96 && M / (nsplit * 2) >= 128)
        {
            nsplit *= 2;
        }
        while ((M + nsplit - 1) / nsplit > SC && nsplit < 512)
        {
            ++nsplit;
        }
        const int64_t stride = H + 2;
        ensure_flash_part(dev, static_cast<int64_t>(n) * nsplit * stride);
        float *P = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        ensure_ocl_kernel(dev);
        sycl::kernel k = *ocl_kernels_[static_cast<size_t>(dev)];
        const uint16_t *Qs = reinterpret_cast<const uint16_t *>(Q);
        const uint16_t *SRC = reinterpret_cast<const uint16_t *>(kv.src);
        qs_[dev].submit([&](sycl::handler &h) {
            h.set_arg(0, P);
            h.set_arg(1, Qs);
            h.set_arg(2, SRC);
            h.set_arg(3, kv.rn);
            h.set_arg(4, kv.kscale);
            h.set_arg(5, kv.rope);
            h.set_arg(6, M);
            h.set_arg(7, lo);
            h.set_arg(8, ring);
            h.set_arg(9, G);
            h.set_arg(10, kh);
            h.set_arg(11, H);
            h.set_arg(12, kv.rotated);
            h.set_arg(13, nsplit);
            h.set_arg(14, stride);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * nsplit * 256, 256), k);
        });
        // combine (partials share their own maxes -> flash rescale).
        const int nsp = nsplit;
        const int64_t strd = stride;
        const float *Pc = P;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> w(64, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(n) * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int hd = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const float *base = Pc + static_cast<int64_t>(hd) * nsp * strd;
                float mg = -3.4e38f;
                for (int s = 0; s < nsp; ++s)
                {
                    mg = sycl::fmax(mg, base[s * strd + H]);
                }
                for (int s = tid; s < nsp; s += kWG)
                {
                    w[s] = sycl::exp(base[s * strd + H] - mg);
                }
                it.barrier(sycl::access::fence_space::local_space);
                float den = 0.0f;
                for (int s = 0; s < nsp; ++s)
                {
                    den += w[s] * base[s * strd + H + 1];
                }
                bf16 *orow = Out + hd * H;
                for (int d = tid; d < H; d += kWG)
                {
                    float a = 0.0f;
                    for (int s = 0; s < nsp; ++s)
                    {
                        a = sycl::fma(w[s], base[s * strd + d], a);
                    }
                    orow[d] = bf16(a / den);
                }
            });
        });
    }

    // WITHIN-BAND flash decode via split-K (T==1 global). attn_flash/attn_core
    // run only n work-groups at decode (one per query head), starving the
    // machine at depth. Here nsplit work-groups per head each own a KEY SLICE
    // and produce a partial (running max m_s, denom l_s, acc_s[H]); a combine
    // kernel merges the nsplit partials with the standard FlashAttention
    // rescale. NOT bit-exact (online rescale + cross-split merge reorder the
    // softmax; probs stay f32, no per-prob bf16 round) — a within-twin-band
    // tier, gated (flash_decode_ / ORACLE_GPU_FLASH_DECODE). Variant 0 = online
    // one-pass; variant 1 = two-pass (global max first, no online rescale —
    // more accurate, ~1.5x the key traffic). Fills n*nsplit WGs.
    void ensure_flash_part(int dev, int64_t floats)
    {
        if (flash_part_.size() < devs_.size())
        {
            flash_part_.resize(devs_.size());
        }
        Buf &b = flash_part_[static_cast<size_t>(dev)];
        if (b.bytes >= floats * 4)
        {
            return;
        }
        qs_[dev].wait();
        if (b)
        {
            release(b);
        }
        int64_t cap = 1 << 16;
        while (cap < floats * 4)
        {
            cap <<= 1;
        }
        b = alloc(dev, cap);
    }

    // Variant 3: LANE-OWNS-POSITION partial (matches irun's attn_flash_partial).
    // Each work-item streams whole KEY POSITIONS and computes the full q.k dot
    // in registers — NO per-score cross-lane reduction (the subgroup-per-
    // position variants 1/2 pay one sg_sum shuffle tree PER KEY). With GRP=kWG
    // lanes that is kWG positions in flight per WG vs 8 for the subgroup form
    // -> far more memory-level parallelism, the dominant factor for latency-
    // bound decode. Each split's scores fit in SLM (chunk<=1024) so the split-
    // internal softmax is single-max (accurate); the cross-split combine is the
    // shared flash rescale. This collapses the online/two-pass distinction.
    void submit_flash_decode_lane(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int n, int G, int kh,
                                  int H, int64_t M, const KVRecompute kv)
    {
        constexpr int SC = 1024;                          // per-split score SLM (== max chunk)
        int nsplit = static_cast<int>((M + SC - 1) / SC); // chunk <= SC
        if (nsplit < 1)
        {
            nsplit = 1;
        }
        while (static_cast<int64_t>(n) * nsplit < 48 && M / (nsplit + 1) >= 256)
        {
            nsplit++;
        }
        if (nsplit > 64)
        {
            nsplit = 64;
        }
        const int64_t stride = H + 2;
        ensure_flash_part(dev, static_cast<int64_t>(n) * nsplit * stride);
        float *P = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        const int half = H / 2;
        const int64_t chunk = (M + nsplit - 1) / nsplit;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> qsl(H, h);
            sycl::local_accessor<float, 1> scores(SC, h);
            sycl::local_accessor<float, 1> red(kWG, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<int64_t>(n) * nsplit * kWG, kWG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                    const int64_t wg = it.get_group(0);
                    const int hd = static_cast<int>(wg / nsplit);
                    const int s = static_cast<int>(wg % nsplit);
                    const int tid = static_cast<int>(it.get_local_id(0));
                    const int khh = hd / G;
                    const bf16 *qrow = Q + hd * H;
                    for (int d = tid; d < H; d += kWG)
                    {
                        qsl[d] = static_cast<float>(qrow[d]);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const int64_t k0 = static_cast<int64_t>(s) * chunk;
                    const int64_t k1 = sycl::min(k0 + chunk, M);
                    const int clen = static_cast<int>(k1 - k0);
                    float *out = P + (static_cast<int64_t>(hd) * nsplit + s) * stride;
                    if (clen <= 0)
                    {
                        if (tid == 0)
                        {
                            out[H] = -3.4e38f;
                            out[H + 1] = 0.0f;
                        }
                        for (int d = tid; d < H; d += kWG)
                        {
                            out[d] = 0.0f;
                        }
                        return;
                    }
                    // Pass A: lane owns positions; full q.k dot in registers.
                    float m_lane = -3.4e38f;
                    for (int i = tid; i < clen; i += kWG)
                    {
                        const int64_t p = k0 + i;
                        float dp = 0.0f;
                        if (kv.src)
                        {
                            const bf16 *srcrow = kv.src + p * kh * H + khh * H;
                            const float rn = kv.rn[p * kh + khh];
                            const float *ropej = kv.rope + p * 2 * kv.rotated;
                            for (int d = 0; d < H; ++d)
                            {
                                dp = sycl::fma(qsl[d], recompute_k(srcrow, rn, kv.kscale, ropej, kv.rotated, half, d),
                                               dp);
                            }
                        }
                        else
                        {
                            const bf16 *krow = K + p * kh * H + khh * H;
                            for (int d = 0; d < H; ++d)
                            {
                                dp = sycl::fma(qsl[d], static_cast<float>(krow[d]), dp);
                            }
                        }
                        scores[i] = dp; // NO attention scaling (gemma-4)
                        m_lane = sycl::fmax(m_lane, dp);
                    }
                    red[tid] = m_lane;
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int t = kWG >> 1; t > 0; t >>= 1)
                    {
                        if (tid < t)
                        {
                            red[tid] = sycl::fmax(red[tid], red[tid + t]);
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    const float m = red[0];
                    it.barrier(sycl::access::fence_space::local_space);
                    // Pass A2: exp in place, denom.
                    float l_lane = 0.0f;
                    for (int i = tid; i < clen; i += kWG)
                    {
                        const float e = sycl::exp(scores[i] - m);
                        scores[i] = e;
                        l_lane += e;
                    }
                    red[tid] = l_lane;
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int t = kWG >> 1; t > 0; t >>= 1)
                    {
                        if (tid < t)
                        {
                            red[tid] += red[tid + t];
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    const float l = red[0];
                    // Pass B: lane owns HD dims; V-weighted accumulate over the chunk.
                    for (int d = tid; d < H; d += kWG)
                    {
                        float acc = 0.0f;
                        for (int i = 0; i < clen; ++i)
                        {
                            const int64_t p = k0 + i;
                            float Vd;
                            if (kv.src)
                            {
                                Vd = static_cast<float>(
                                    bf16(static_cast<float>(kv.src[p * kh * H + khh * H + d]) * kv.rn[p * kh + khh]));
                            }
                            else
                            {
                                Vd = static_cast<float>(V[p * kh * H + khh * H + d]);
                            }
                            acc = sycl::fma(scores[i], Vd, acc);
                        }
                        out[d] = acc;
                    }
                    if (tid == 0)
                    {
                        out[H] = m;
                        out[H + 1] = l;
                    }
                });
        });
        // shared combine (n WGs, flash rescale over the nsplit partials)
        const int nsp = nsplit;
        const int64_t strd = stride;
        const float *Pc = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> w(64, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(n) * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int hd = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const float *base = Pc + static_cast<int64_t>(hd) * nsp * strd;
                float mg = -3.4e38f;
                for (int s = 0; s < nsp; ++s)
                {
                    mg = sycl::fmax(mg, base[s * strd + H]);
                }
                for (int s = tid; s < nsp; s += kWG)
                {
                    w[s] = sycl::exp(base[s * strd + H] - mg);
                }
                it.barrier(sycl::access::fence_space::local_space);
                float den = 0.0f;
                for (int s = 0; s < nsp; ++s)
                {
                    den += w[s] * base[s * strd + H + 1];
                }
                bf16 *orow = Out + hd * H;
                for (int d = tid; d < H; d += kWG)
                {
                    float a = 0.0f;
                    for (int s = 0; s < nsp; ++s)
                    {
                        a = sycl::fma(w[s], base[s * strd + d], a);
                    }
                    orow[d] = bf16(a / den);
                }
            });
        });
    }

    // Variant 5: SINGLE K rebuild (v4's speed) AND a GLOBAL max (v2's accuracy —
    // v4's per-split max + rescale flipped a knife-edge token at depth, 12B
    // step 5). Three kernels: A rebuilds K once, writes scores to gmem, tracks
    // per-split max; B reduces to the per-head global max; C reads scores back
    // (NO rebuild), exps against the global max, and does the V-weighted PV.
    // All partials share the global max so the combine is a plain sum. Covers
    // global (lo=0,ring=0) and sliding (window ring). Within-band, not bit-exact.
    void submit_flash_decode_v5(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int n, int G, int kh,
                                int H, int64_t M, int64_t lo, int64_t ring, const KVRecompute kv)
    {
        constexpr int SC = 1024;
        int nsplit = 1;
        while (nsplit < 64 && static_cast<int64_t>(n) * (nsplit * 2) <= 96 && M / (nsplit * 2) >= 128)
        {
            nsplit *= 2;
        }
        while ((M + nsplit - 1) / nsplit > SC && nsplit < 512)
        {
            ++nsplit;
        }
        const int64_t stride = H + 2;
        ensure_scores(dev, static_cast<int64_t>(n) * M);                       // gmem scores [n, M]
        ensure_flash_part(dev, static_cast<int64_t>(n) * nsplit * stride + n); // partials + GM tail
        float *Sg = as_f32m(scores_scratch_[static_cast<size_t>(dev)]);
        float *P = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        float *GM = P + static_cast<int64_t>(n) * nsplit * stride;
        const int half = H / 2;
        const int64_t chunk = (M + nsplit - 1) / nsplit;
        // A: rebuild K once, scores -> gmem, per-split max -> partial.m
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> red(kWG / kSG, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<int64_t>(n) * nsplit * kWG, kWG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                    auto sg = it.get_sub_group();
                    const int64_t wg = it.get_group(0);
                    const int hd = static_cast<int>(wg / nsplit), s = static_cast<int>(wg % nsplit);
                    const int tid = static_cast<int>(it.get_local_id(0));
                    const int sgid = static_cast<int>(sg.get_group_id()[0]);
                    const int lane = static_cast<int>(sg.get_local_id()[0]);
                    const int nsg = kWG / kSG, khh = hd / G;
                    const bf16 *qrow = Q + hd * H;
                    const int64_t k0 = static_cast<int64_t>(s) * chunk, k1 = sycl::min(k0 + chunk, M);
                    float *sh = Sg + static_cast<int64_t>(hd) * M;
                    for (int64_t key = k0 + sgid; key < k1; key += nsg)
                    {
                        const int64_t row = ring ? (lo + key) % ring : (lo + key);
                        float dot = 0.0f;
                        if (kv.src)
                        {
                            const bf16 *srcrow = kv.src + row * kh * H + khh * H;
                            const float rn = kv.rn[row * kh + khh];
                            const float *ropej = kv.rope + row * 2 * kv.rotated;
                            for (int d = lane; d < H; d += kSG)
                            {
                                dot = sycl::fma(static_cast<float>(qrow[d]),
                                                recompute_k(srcrow, rn, kv.kscale, ropej, kv.rotated, half, d), dot);
                            }
                        }
                        else
                        {
                            const bf16 *krow = K + row * kh * H + khh * H;
                            for (int d = lane; d < H; d += kSG)
                            {
                                dot = sycl::fma(static_cast<float>(qrow[d]), static_cast<float>(krow[d]), dot);
                            }
                        }
                        dot = sg_sum(sg, dot);
                        if (lane == 0)
                        {
                            sh[key] = dot;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    float mx = -3.4e38f;
                    for (int64_t key = k0 + tid; key < k1; key += kWG)
                    {
                        mx = sycl::fmax(mx, sh[key]);
                    }
                    for (int off = kSG / 2; off > 0; off >>= 1)
                    {
                        mx = sycl::fmax(mx, sycl::shift_group_left(sg, mx, off));
                    }
                    if (lane == 0)
                    {
                        red[sgid] = mx;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0)
                    {
                        float x = red[0];
                        for (int i2 = 1; i2 < nsg; ++i2)
                        {
                            x = sycl::fmax(x, red[i2]);
                        }
                        P[(static_cast<int64_t>(hd) * nsplit + s) * stride + H] = x;
                    }
                });
        });
        // B: per-head global max
        const int nsp = nsplit;
        const int64_t strd = stride;
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            float mm = -3.4e38f;
            for (int s = 0; s < nsp; ++s)
            {
                mm = sycl::fmax(mm, P[(i[0] * nsp + s) * strd + H]);
            }
            GM[i[0]] = mm;
        });
        // C: read scores, exp(global max), PV. No K rebuild.
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> es(SC, h);
            sycl::local_accessor<float, 1> red(kWG / kSG, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(n) * nsplit * kWG, kWG),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                               auto sg = it.get_sub_group();
                               const int64_t wg = it.get_group(0);
                               const int hd = static_cast<int>(wg / nsplit), s = static_cast<int>(wg % nsplit);
                               const int tid = static_cast<int>(it.get_local_id(0));
                               const int sgid = static_cast<int>(sg.get_group_id()[0]);
                               const int lane = static_cast<int>(sg.get_local_id()[0]);
                               const int nsg = kWG / kSG, khh = hd / G;
                               const int64_t k0 = static_cast<int64_t>(s) * chunk, k1 = sycl::min(k0 + chunk, M);
                               const int clen = static_cast<int>(k1 - k0);
                               const float m = GM[hd];
                               const float *sh = Sg + static_cast<int64_t>(hd) * M;
                               float *out = P + (static_cast<int64_t>(hd) * nsplit + s) * stride;
                               if (clen <= 0)
                               {
                                   if (tid == 0)
                                   {
                                       out[H] = m;
                                       out[H + 1] = 0.0f;
                                   }
                                   for (int d = tid; d < H; d += kWG)
                                   {
                                       out[d] = 0.0f;
                                   }
                                   return;
                               }
                               float l_lane = 0.0f;
                               for (int jj = tid; jj < clen; jj += kWG)
                               {
                                   const float e = sycl::exp(sh[k0 + jj] - m);
                                   es[jj] = e;
                                   l_lane += e;
                               }
                               l_lane = sg_sum(sg, l_lane);
                               if (lane == 0)
                               {
                                   red[sgid] = l_lane;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               if (tid == 0)
                               {
                                   float x = 0.0f;
                                   for (int i2 = 0; i2 < nsg; ++i2)
                                   {
                                       x += red[i2];
                                   }
                                   red[0] = x;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               const float l = red[0];
                               for (int d = tid; d < H; d += kWG)
                               {
                                   float a = 0.0f;
                                   for (int jj = 0; jj < clen; ++jj)
                                   {
                                       const int64_t row = ring ? (lo + k0 + jj) % ring : (lo + k0 + jj);
                                       float Vd;
                                       if (kv.src)
                                       {
                                           Vd = static_cast<float>(
                                               bf16(static_cast<float>(kv.src[row * kh * H + khh * H + d]) *
                                                    kv.rn[row * kh + khh]));
                                       }
                                       else
                                       {
                                           Vd = static_cast<float>(V[row * kh * H + khh * H + d]);
                                       }
                                       a = sycl::fma(es[jj], Vd, a);
                                   }
                                   out[d] = a;
                               }
                               if (tid == 0)
                               {
                                   out[H] = m;
                                   out[H + 1] = l;
                               }
                           });
        });
        // combine (all partials share GM -> weights 1; general form is safe)
        const float *Pc = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> w(64, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(n) * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int hd = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const float *base = Pc + static_cast<int64_t>(hd) * nsp * strd;
                float mg = -3.4e38f;
                for (int s = 0; s < nsp; ++s)
                {
                    mg = sycl::fmax(mg, base[s * strd + H]);
                }
                for (int s = tid; s < nsp; s += kWG)
                {
                    w[s] = sycl::exp(base[s * strd + H] - mg);
                }
                it.barrier(sycl::access::fence_space::local_space);
                float den = 0.0f;
                for (int s = 0; s < nsp; ++s)
                {
                    den += w[s] * base[s * strd + H + 1];
                }
                bf16 *orow = Out + hd * H;
                for (int d = tid; d < H; d += kWG)
                {
                    float a = 0.0f;
                    for (int s = 0; s < nsp; ++s)
                    {
                        a = sycl::fma(w[s], base[s * strd + d], a);
                    }
                    orow[d] = bf16(a / den);
                }
            });
        });
    }

    // Variant 8: GQA-GROUPED deep decode. v5 assigns one work-group per QUERY
    // head, so the G query heads sharing a KV head each re-read (and k=v-rebuild)
    // the same K/V rows — an 8x read amplification on gemma-4's global layers
    // (32 query heads over 4 KV heads, head_dim 512), which measured ~12 ms per
    // global layer at M=12K on one card (~6 GB/token of redundant traffic).
    // Here a work-group owns (kv head, split) and carries ALL G query heads: the
    // K/V row is read once and applied to G accumulators. Per-element math and
    // reduction ORDER are identical to v5 (lane-strided dot -> sg_sum; sequential
    // PV over the chunk), so results are bitwise-equal to v5 — this is purely a
    // traffic/occupancy change within the same (non-bit-exact) flash tier.
    // Chunk is bounded so the group's exp-scores fit SLM: G * chunk <= 4096.
    // Largest GQA group v8 carries: bounds its per-lane accumulator arrays
    // (acc[]/a[]) and the SLM exp-score tile (G*chunk <= 4096 floats). MQA
    // layers reach G=16 (gemma-4 12B global at g==1: 16 query heads, 1 KV head).
    static constexpr int kGqaMaxG = 16;
    // The best general-purpose deep-decode kernel for this geometry: v8 (GQA
    // grouped, bitwise-identical to v5 and strictly less traffic) whenever a KV
    // head is actually shared, else v5. EVERY fallback should land here rather
    // than on v5 directly — the ESIMD depth/k=v fallbacks used to drop straight
    // to v5, which silently cost E-series the grouping at >40K context.
    void submit_flash_decode_best(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int n, int G, int kh,
                                  int H, int64_t M, int64_t lo, int64_t ring, const KVRecompute kv)
    {
        if (G >= 2 && G <= kGqaMaxG)
        {
            submit_flash_decode_gqa(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
        }
        else
        {
            submit_flash_decode_v5(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
        }
    }
    // GMAX bounds the per-lane accumulator arrays at COMPILE time: sizing them
    // for the worst case (16) costs registers in the common G<=8 case, so the
    // kernel is instantiated per bucket and dispatched below.
    template <int GMAX>
    void submit_flash_decode_gqa_impl(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int n, int G,
                                      int kh, int H, int64_t M, int64_t lo, int64_t ring, const KVRecompute kv)
    {
        // Two constraints: (a) G*chunk exp-scores must fit SLM, (b) kh*nsplit must
        // keep the machine busy — grouping cuts the WG count by G, so nsplit has to
        // rise to compensate or the traffic win is swamped by lost occupancy.
        // 192 measured best across the E-series fleet at 64K depth, re-swept after
        // the GMAX=4 bucket landed (E2B 1gpu 46.9->49.8, E2B 2gpu 60.9->65.6,
        // E4B 1gpu 29.2->30.8, E4B 2gpu 43.1->45.2, 12B 2gpu 28.4->29.3, 12B
        // 1gpu neutral). Qwen3.6-27B has a different per-card geometry
        // (G=6,H=256,kh=2): at 64K, 256 improves 13.77->14.32/14.47 tok/s while
        // 224 gives 14.17 and 384 gives 13.70, so give only that shape its measured
        // target. ORACLE_GQA_WGS continues to override both defaults.
        // The response is sharply non-monotonic — 128 and 384 are both WORSE than
        // either neighbour — so this is a measured optimum, not a "more is better"
        // knob: past it the per-split partials the combine merges cost more than the
        // extra parallelism buys, and below it the machine goes idle. The earlier
        // 256 was swept at shallow depth, where the tradeoff sits elsewhere.
        static const int wg_override = [] {
            const char *e = std::getenv("ORACLE_GQA_WGS");
            return e ? std::atoi(e) : -1;
        }();
        const int wg_target = wg_override >= 0 ? wg_override : ((G == 6 && H == 256) ? 256 : 192);
        const int SCg = std::max(32, std::min(1024, 4096 / std::max(1, G)));
        int nsplit = static_cast<int>((M + SCg - 1) / SCg);
        if (kh > 0)
        {
            nsplit = std::max(nsplit, (wg_target + kh - 1) / kh);
        }
        while (nsplit > 1 && (M + nsplit - 1) / nsplit < 32)
        {
            --nsplit; // keep chunks useful
        }
        if (nsplit < 1)
        {
            nsplit = 1;
        }
        if (nsplit > 512)
        {
            nsplit = 512;
        }
        const int64_t chunk = (M + nsplit - 1) / nsplit;
        const int64_t stride = H + 2;
        ensure_scores(dev, static_cast<int64_t>(n) * M);
        ensure_flash_part(dev, static_cast<int64_t>(n) * nsplit * stride + n);
        float *Sg = as_f32m(scores_scratch_[static_cast<size_t>(dev)]);
        float *P = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        float *GM = P + static_cast<int64_t>(n) * nsplit * stride;
        const int half = H / 2;
        // TIMING PROBE (forensic only, output WRONG): 1 = skip the PV kernel,
        // 2 = skip the score/rebuild kernel, 3 = skip EVERY kernel (prices whatever
        // remains in the call: the ensure_* scratch checks and dispatch itself).
        static const int gqa_probe = [] {
            const char *e = std::getenv("ORACLE_GQA_PROBE");
            return e ? std::atoi(e) : 0;
        }();
        if (gqa_probe == 3)
        {
            return;
        }
        // A: one WG per (kv head, split) — K rebuilt ONCE, scored into all G heads.
        if (gqa_probe != 2)
        {
            qs_[dev].submit([&](sycl::handler &h) {
                sycl::local_accessor<float, 1> red(kWG / kSG, h);
                h.parallel_for(
                    sycl::nd_range<1>(static_cast<int64_t>(kh) * nsplit * kWG, kWG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                        auto sg = it.get_sub_group();
                        const int64_t wg = it.get_group(0);
                        const int khh = static_cast<int>(wg / nsplit), s = static_cast<int>(wg % nsplit);
                        const int tid = static_cast<int>(it.get_local_id(0));
                        const int sgid = static_cast<int>(sg.get_group_id()[0]);
                        const int lane = static_cast<int>(sg.get_local_id()[0]);
                        const int nsg = kWG / kSG;
                        const int64_t k0 = static_cast<int64_t>(s) * chunk, k1 = sycl::min(k0 + chunk, M);
                        for (int64_t key = k0 + sgid; key < k1; key += nsg)
                        {
                            const int64_t row = ring ? (lo + key) % ring : (lo + key);
                            float acc[GMAX];
                            for (int g = 0; g < G; ++g)
                            {
                                acc[g] = 0.0f;
                            }
                            if (kv.src)
                            {
                                const bf16 *srcrow = kv.src + row * kh * H + khh * H;
                                const float rn = kv.rn[row * kh + khh];
                                const float *ropej = kv.rope + row * 2 * kv.rotated;
                                for (int d = lane; d < H; d += kSG)
                                {
                                    const float kd = recompute_k(srcrow, rn, kv.kscale, ropej, kv.rotated, half, d);
                                    for (int g = 0; g < G; ++g)
                                    {
                                        acc[g] = sycl::fma(static_cast<float>(Q[(khh * G + g) * H + d]), kd, acc[g]);
                                    }
                                }
                            }
                            else
                            {
                                const bf16 *krow = K + row * kh * H + khh * H;
                                for (int d = lane; d < H; d += kSG)
                                {
                                    const float kd = static_cast<float>(krow[d]);
                                    for (int g = 0; g < G; ++g)
                                    {
                                        acc[g] = sycl::fma(static_cast<float>(Q[(khh * G + g) * H + d]), kd, acc[g]);
                                    }
                                }
                            }
                            for (int g = 0; g < G; ++g)
                            {
                                const float t = sg_sum(sg, acc[g]);
                                if (lane == 0)
                                {
                                    Sg[static_cast<int64_t>(khh * G + g) * M + key] = t;
                                }
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        for (int g = 0; g < G; ++g)
                        { // per-split max, per head (uniform loop)
                            const int hd = khh * G + g;
                            const float *sh = Sg + static_cast<int64_t>(hd) * M;
                            float mx = -3.4e38f;
                            for (int64_t key = k0 + tid; key < k1; key += kWG)
                            {
                                mx = sycl::fmax(mx, sh[key]);
                            }
                            for (int off = kSG / 2; off > 0; off >>= 1)
                            {
                                mx = sycl::fmax(mx, sycl::shift_group_left(sg, mx, off));
                            }
                            if (lane == 0)
                            {
                                red[sgid] = mx;
                            }
                            it.barrier(sycl::access::fence_space::local_space);
                            if (tid == 0)
                            {
                                float x = red[0];
                                for (int i2 = 1; i2 < nsg; ++i2)
                                {
                                    x = sycl::fmax(x, red[i2]);
                                }
                                P[(static_cast<int64_t>(hd) * nsplit + s) * stride + H] = x;
                            }
                            it.barrier(sycl::access::fence_space::local_space);
                        }
                    });
            });
        }
        // B: per-head global max (identical to v5)
        const int nsp = nsplit;
        const int64_t strd = stride;
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            float mm = -3.4e38f;
            for (int s = 0; s < nsp; ++s)
            {
                mm = sycl::fmax(mm, P[(i[0] * nsp + s) * strd + H]);
            }
            GM[i[0]] = mm;
        });
        // C: one WG per (kv head, split) — V read ONCE per (key,d), G accumulators.
        if (gqa_probe != 1)
        {
            qs_[dev].submit([&](sycl::handler &h) {
                sycl::local_accessor<float, 1> es(4096, h); // [G][clen], G*clen <= 4096
                sycl::local_accessor<float, 1> red(kWG / kSG, h);
                h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(kh) * nsplit * kWG, kWG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                   auto sg = it.get_sub_group();
                                   const int64_t wg = it.get_group(0);
                                   const int khh = static_cast<int>(wg / nsplit), s = static_cast<int>(wg % nsplit);
                                   const int tid = static_cast<int>(it.get_local_id(0));
                                   const int sgid = static_cast<int>(sg.get_group_id()[0]);
                                   const int lane = static_cast<int>(sg.get_local_id()[0]);
                                   const int nsg = kWG / kSG;
                                   const int64_t k0 = static_cast<int64_t>(s) * chunk, k1 = sycl::min(k0 + chunk, M);
                                   const int clen = static_cast<int>(k1 - k0);
                                   if (clen <= 0)
                                   {
                                       for (int g = 0; g < G; ++g)
                                       {
                                           float *out = P + (static_cast<int64_t>(khh * G + g) * nsplit + s) * stride;
                                           if (tid == 0)
                                           {
                                               out[H] = GM[khh * G + g];
                                               out[H + 1] = 0.0f;
                                           }
                                           for (int d = tid; d < H; d += kWG)
                                           {
                                               out[d] = 0.0f;
                                           }
                                       }
                                       return;
                                   }
                                   for (int g = 0; g < G; ++g)
                                   { // exp into SLM + per-head l
                                       const int hd = khh * G + g;
                                       const float m = GM[hd];
                                       const float *sh = Sg + static_cast<int64_t>(hd) * M;
                                       float l_lane = 0.0f;
                                       for (int jj = tid; jj < clen; jj += kWG)
                                       {
                                           const float e = sycl::exp(sh[k0 + jj] - m);
                                           es[g * clen + jj] = e;
                                           l_lane += e;
                                       }
                                       l_lane = sg_sum(sg, l_lane);
                                       if (lane == 0)
                                       {
                                           red[sgid] = l_lane;
                                       }
                                       it.barrier(sycl::access::fence_space::local_space);
                                       if (tid == 0)
                                       {
                                           float x = 0.0f;
                                           for (int i2 = 0; i2 < nsg; ++i2)
                                           {
                                               x += red[i2];
                                           }
                                           float *out = P + (static_cast<int64_t>(hd) * nsplit + s) * stride;
                                           out[H] = m;
                                           out[H + 1] = x;
                                       }
                                       it.barrier(sycl::access::fence_space::local_space);
                                   }
                                   for (int d = tid; d < H; d += kWG)
                                   { // PV: one V read, G accumulators
                                       float a[GMAX];
                                       for (int g = 0; g < G; ++g)
                                       {
                                           a[g] = 0.0f;
                                       }
                                       for (int jj = 0; jj < clen; ++jj)
                                       {
                                           const int64_t row = ring ? (lo + k0 + jj) % ring : (lo + k0 + jj);
                                           float Vd;
                                           if (kv.src)
                                           {
                                               Vd = static_cast<float>(
                                                   bf16(static_cast<float>(kv.src[row * kh * H + khh * H + d]) *
                                                        kv.rn[row * kh + khh]));
                                           }
                                           else
                                           {
                                               Vd = static_cast<float>(V[row * kh * H + khh * H + d]);
                                           }
                                           for (int g = 0; g < G; ++g)
                                           {
                                               a[g] = sycl::fma(es[g * clen + jj], Vd, a[g]);
                                           }
                                       }
                                       for (int g = 0; g < G; ++g)
                                       {
                                           P[(static_cast<int64_t>(khh * G + g) * nsplit + s) * stride + d] = a[g];
                                       }
                                   }
                               });
            });
        }
        // combine (identical to v5)
        const float *Pc = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> w(512, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(n) * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int hd = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const float *base = Pc + static_cast<int64_t>(hd) * nsp * strd;
                float mg = -3.4e38f;
                for (int s = 0; s < nsp; ++s)
                {
                    mg = sycl::fmax(mg, base[s * strd + H]);
                }
                for (int s = tid; s < nsp; s += kWG)
                {
                    w[s] = sycl::exp(base[s * strd + H] - mg);
                }
                it.barrier(sycl::access::fence_space::local_space);
                float den = 0.0f;
                for (int s = 0; s < nsp; ++s)
                {
                    den += w[s] * base[s * strd + H + 1];
                }
                bf16 *orow = Out + hd * H;
                for (int d = tid; d < H; d += kWG)
                {
                    float a = 0.0f;
                    for (int s = 0; s < nsp; ++s)
                    {
                        a = sycl::fma(w[s], base[s * strd + d], a);
                    }
                    orow[d] = bf16(a / den);
                }
            });
        });
    }

    void submit_flash_decode_gqa(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int n, int G, int kh,
                                 int H, int64_t M, int64_t lo, int64_t ring, const KVRecompute kv)
    {
        // G=4 is NOT a rare corner: it is E4B on one card (8 query / 2 global KV
        // heads) and both E2B and E4B once the 2-way tensor split halves the query
        // heads. Bucketing it with G<=8 doubled every lane's accumulator arrays for
        // nothing — the same register-pressure mistake that the 8-vs-16 split was
        // introduced to fix, just one boundary lower.
        if (G <= 4)
        {
            submit_flash_decode_gqa_impl<4>(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
        }
        else if (G <= 8)
        {
            submit_flash_decode_gqa_impl<8>(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
        }
        else
        {
            submit_flash_decode_gqa_impl<kGqaMaxG>(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
        }
    }

    // Exact Qwen decode tier: keys per stable-softmax PV partial. GQA4 benefits
    // from extra split parallelism through the shallow/mid band, then from
    // fewer partials once combine traffic dominates: 512 keys wins through
    // ~24K, 1024 at 32K/49K, 2048 at 64K. Preserve the already-qualified
    // 1024-key schedule for GQA6. ORACLE_QWEN_PV_CHUNK pins it.
    static int qwen_pv_chunk(int64_t M, int G)
    {
        static const int pv_chunk_override = [] {
            const char *e = std::getenv("ORACLE_QWEN_PV_CHUNK");
            const int v = e ? std::atoi(e) : 1024;
            return e && (v == 512 || v == 1024 || v == 2048) ? v : -1;
        }();
        return pv_chunk_override > 0 ? pv_chunk_override
                                     : (G == 4 ? (M < 32768 ? 512 : (M < 65536 ? 1024 : 2048)) : 1024);
    }

    static int qwen_pv_lanes()
    {
        static const int lanes = [] {
            const char *e = std::getenv("ORACLE_QWEN_PV_LANES");
            return e && std::atoi(e) == 4 ? 4 : 2;
        }();
        return lanes;
    }

    // The exact Qwen tier runs on the fused XMX kernel (esimd::qwen_xmx_attn)
    // for T == 1 and for verify rows; ORACLE_QWEN_XMX=0 restores the two-phase
    // ESIMD score/PV kernels.
    static bool qwen_xmx_on()
    {
        static const bool on = [] {
            const char *e = std::getenv("ORACLE_QWEN_XMX");
            return !(e && e[0] == '0');
        }();
        return on;
    }

    // Keys per stable-softmax partial on the exact Qwen tier at M keys. The XMX
    // kernel wants split parallelism while shallow and fewer partials deep:
    // 512 keys below 32K, 1024 below 64K, 2048 beyond, for both geometries
    // (measured on a 27B card from 2K to 188K; ORACLE_QWEN_XMX_SPLIT pins it).
    // The ESIMD kernels keep their PV chunk.
    static int qwen_split(int64_t M, int G)
    {
        if (!qwen_xmx_on())
        {
            return qwen_pv_chunk(M, G);
        }
        static const int split_override = [] {
            const char *e = std::getenv("ORACLE_QWEN_XMX_SPLIT");
            const int v = e ? std::atoi(e) : 0;
            return v == 512 || v == 1024 || v == 2048 ? v : -1;
        }();
        return split_override > 0 ? split_override : (M < 32768 ? 512 : (M < 65536 ? 1024 : 2048));
    }

    // GQA4 crosses the generic kernel near 96 keys. The direct
    // BF16-input/f64-output component oracle qualifies both geometries at
    // that boundary and through every production PV template.
    static int64_t qwen_esimd_min_m()
    {
        static const int64_t m = [] {
            const char *e = std::getenv("ORACLE_QWEN_ESIMD_MIN_M");
            return e ? std::max<int64_t>(1, std::strtoll(e, nullptr, 10)) : int64_t{96};
        }();
        return m;
    }

    // Most partials any decode row up to max_seq keys can need: the split is
    // piecewise constant in M, so the bound sits at a segment's end.
    static int64_t qwen_splits_bound(int64_t max_seq, int G)
    {
        int64_t most = 1;
        for (const int64_t m : {std::min<int64_t>(max_seq, 32767), std::min<int64_t>(max_seq, 65535), max_seq})
        {
            const int64_t c = qwen_split(m, G);
            most = std::max(most, (m + c - 1) / c);
        }
        return most;
    }

    // Whether a T == 1 decode row of this geometry takes the exact Qwen ESIMD
    // tier (attn_dispatch's predicate for a global layer: no window, linear
    // cache; the tier also starts at qwen_esimd_min_m() keys).
    bool qwen_esimd_tier(int64_t n, int64_t kh, int64_t H) const
    {
        static const bool no_qwen_esimd = std::getenv("ORACLE_GPU_NO_QWEN_ESIMD") != nullptr;
        const int64_t G = kh > 0 ? n / kh : 0;
        return !no_qwen_esimd && (flash_decode_ == 8 || flash_decode_ == 9) && (G == 4 || G == 6) && H == 256 &&
               n == kh * G && std::getenv("ORACLE_GPU_FORCE_FLASH") == nullptr;
    }

    // Whether attention_rows batches rows of this geometry.
    bool qwen_rows_tier(int64_t n, int64_t kh, int64_t H) const
    {
        return attn_rows_cap_ > 1 && qwen_esimd_tier(n, kh, H);
    }

    // Decode attention for a block of T query rows: row t is the decode query
    // of position S0 + t against keys [0, S0 + t] -- bitwise what T separate
    // T == 1 attention() calls compute (speculative verify rows, MTP commit
    // rows). Rows the exact Qwen tier would take run as one launch, so each
    // K/V tile comes from DRAM once for the whole block instead of once per
    // row; any other row takes the single-row dispatch. ORACLE_GPU_ATTN_ROWS=1
    // forces the per-row loop.
    void attention_rows(int dev, const Buf &q, const Buf &k, const Buf &v, const Buf &out, int64_t T, int64_t S0,
                        int n, int kh, int H) override
    {
        const int64_t row_elems = static_cast<int64_t>(n) * H;
        const int64_t row_bytes = row_elems * static_cast<int64_t>(sizeof(bf16));
        const int G = kh > 0 ? n / kh : 0;
        const bool tier = T > 1 && qwen_rows_tier(n, kh, H);
        int64_t t = 0;
        while (t < T)
        {
            const int64_t M0 = S0 + t + 1;
            int64_t rows = tier && M0 >= qwen_esimd_min_m() ? std::min<int64_t>(T - t, attn_rows_cap_) : 1;
            while (rows > 1 && qwen_split(M0 + rows - 1, G) != qwen_split(M0, G))
            {
                --rows; // keep one split size per launch; the rest go next
            }
            if (rows < 2)
            {
                attention(dev, view(q, t * row_bytes), k, v, view(out, t * row_bytes), 1, S0 + t, S0 + t + 1, n, kh,
                          H, 0, 0);
                ++t;
                continue;
            }
            submit_qwen_esimd_rows(dev, as_bf16(q) + t * row_elems, as_bf16(k), as_bf16(v),
                                   as_bf16m(out) + t * row_elems, M0, static_cast<int>(rows), n, G, kh, H);
            t += rows;
        }
    }

    void submit_qwen_esimd_rows(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int64_t M0,
                                int rows, int n, int G, int kh, int H)
    {
        if (qwen_xmx_on())
        {
            submit_qwen_xmx(dev, Q, K, V, Out, M0, rows, n, G, kh, H);
            return;
        }
        constexpr int kScoreTile = 64;
        const int chunk = qwen_pv_chunk(M0, G);
        const int64_t m_max = M0 + rows - 1;
        const int64_t kt_max = (m_max + kScoreTile - 1) / kScoreTile;
        const int ns_max = static_cast<int>((m_max + chunk - 1) / chunk);
        const int64_t stride = H + 2;
        ensure_scores(dev, static_cast<int64_t>(rows) * n * m_max);
        ensure_flash_part(dev, static_cast<int64_t>(rows) * n * (ns_max * stride + kt_max));
        float *Sg = as_f32m(scores_scratch_[static_cast<size_t>(dev)]);
        float *P = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        float *TM = P + static_cast<int64_t>(rows) * n * ns_max * stride;

        esimd::QwenGqaRowsParams p{};
        p.q = Q;
        p.K = K;
        p.V = V;
        p.probs = Sg;
        p.tile_max = TM;
        p.partials = P;
        p.M0 = M0;
        p.rows = rows;
        p.stride = stride;
        p.G = G;
        p.kh = kh;
        p.tiles_per_split = chunk / kScoreTile;
        p.local_lanes = qwen_pv_lanes();
        esimd::qwen_gqa_scores_rows(qs_[static_cast<size_t>(dev)], p);
        esimd::qwen_gqa_pv_rows(qs_[static_cast<size_t>(dev)], p);
        submit_rows_combine(dev, P, Out, M0, rows, n, H, ns_max, chunk);
    }

    // Exact Qwen tier on the fused XMX kernel: rows decode queries at M0..,
    // one launch, then the stable-softmax combine. T == 1 is rows == 1.
    void submit_qwen_xmx(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int64_t M0, int rows, int n,
                         int G, int kh, int H)
    {
        const int split = qwen_split(M0, G);
        const int64_t m_max = M0 + rows - 1;
        const int ns_max = static_cast<int>((m_max + split - 1) / split);
        const int64_t stride = H + 2;
        ensure_flash_part(dev, static_cast<int64_t>(rows) * n * ns_max * stride);
        float *P = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        esimd::QwenXmxParams p{Q, K, V, P, M0, rows, G, kh, split};
        esimd::qwen_xmx_attn(qs_[static_cast<size_t>(dev)], p);
        submit_rows_combine(dev, P, Out, M0, rows, n, H, ns_max, split);
    }

    // Stable-softmax combine of [rows][n][ns_max][H + 2] partials: the
    // single-row combine (submit_flash_decode_qwen_esimd) once per (row, head),
    // over that row's own partial count ceil((M0 + r) / chunk).
    void submit_rows_combine(int dev, const float *P, bf16 *Out, int64_t M0, int rows, int n, int H, int ns_max,
                             int chunk)
    {
        const float *Pc = P;
        const int nsm = ns_max;
        const int64_t strd = H + 2;
        const int64_t first = M0;
        const int chk = chunk;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> w(512, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<int64_t>(rows) * n * kWG, kWG), [=](sycl::nd_item<1> it) {
                    const int64_t rh = it.get_group(0);
                    const int64_t r = rh / n;
                    const int hd = static_cast<int>(rh % n);
                    const int tid = static_cast<int>(it.get_local_id(0));
                    const int nsp = static_cast<int>((first + r + chk - 1) / chk);
                    const float *base = Pc + (r * n + hd) * nsm * strd;
                    float mg = -3.4e38f;
                    for (int s = 0; s < nsp; ++s)
                    {
                        mg = sycl::fmax(mg, base[s * strd + H]);
                    }
                    for (int s = tid; s < nsp; s += kWG)
                    {
                        w[s] = sycl::exp(base[s * strd + H] - mg);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    float den = 0.0f;
                    for (int s = 0; s < nsp; ++s)
                    {
                        den += w[s] * base[s * strd + H + 1];
                    }
                    bf16 *orow = Out + (r * n + hd) * H;
                    for (int d = tid; d < H; d += kWG)
                    {
                        float a = 0.0f;
                        for (int s = 0; s < nsp; ++s)
                        {
                            a = sycl::fma(w[s], base[s * strd + d], a);
                        }
                        orow[d] = bf16(a / den);
                    }
                });
        });
    }

    // Qwen dense exact per-card full-attention shapes. Intel's page-attention
    // schedule is the useful part here, not its FP16 paged cache: keep our linear
    // BF16 cache and run one-pass ESIMD GQA4/GQA6 score/PV phases over it. The 2D
    // V loads are the decisive win. Exact GQA4 is iRun's native geometry and
    // covers 0.8B/2B/9B; exact GQA6 covers 27B without iRun's G=6 -> 8 padding.
    // Every other shape falls back to the general GQA kernel.
    void submit_flash_decode_qwen_esimd(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int n, int G,
                                        int kh, int H, int64_t M, int64_t lo, int64_t ring, const KVRecompute kv)
    {
        if ((G != 4 && G != 6) || H != 256 || n != kh * G || lo != 0 || ring != 0 || kv.src != nullptr)
        {
            submit_flash_decode_best(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
            return;
        }
        if (qwen_xmx_on())
        {
            submit_qwen_xmx(dev, Q, K, V, Out, M, 1, n, G, kh, H);
            return;
        }
        constexpr int kScoreTile = 64;
        const int kPvChunk = qwen_pv_chunk(M, G);
        const int kPvLanes = qwen_pv_lanes();
        const int64_t ktiles = (M + kScoreTile - 1) / kScoreTile;
        const int nsplit = static_cast<int>((M + kPvChunk - 1) / kPvChunk);
        const int64_t stride = H + 2;
        ensure_scores(dev, static_cast<int64_t>(n) * M);
        ensure_flash_part(dev, static_cast<int64_t>(n) * nsplit * stride + static_cast<int64_t>(n) * ktiles);
        float *Sg = as_f32m(scores_scratch_[static_cast<size_t>(dev)]);
        float *P = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        float *TM = P + static_cast<int64_t>(n) * nsplit * stride;

        esimd::QwenGqaScoreParams sp;
        sp.q = Q;
        sp.K = K;
        sp.probs = Sg;
        sp.tile_max = TM;
        sp.M = M;
        sp.G = G;
        sp.kh = kh;
        esimd::qwen_gqa_scores(qs_[static_cast<size_t>(dev)], sp);

        esimd::QwenGqaPVParams vp;
        vp.probs = Sg;
        vp.tile_max = TM;
        vp.V = V;
        vp.partials = P;
        vp.M = M;
        vp.stride = stride;
        vp.G = G;
        vp.kh = kh;
        vp.nsplit = nsplit;
        vp.tiles_per_split = kPvChunk / kScoreTile;
        vp.local_lanes = kPvLanes;
        esimd::qwen_gqa_pv(qs_[static_cast<size_t>(dev)], vp);

        // Stable-softmax combine across the key-slice partials. Unlike v8,
        // each partial deliberately keeps its own max; the rescale below is
        // therefore substantive rather than a no-op.
        const float *Pc = P;
        const int nsp = nsplit;
        const int64_t strd = stride;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> w(512, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(n) * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int hd = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const float *base = Pc + static_cast<int64_t>(hd) * nsp * strd;
                float mg = -3.4e38f;
                for (int s = 0; s < nsp; ++s)
                {
                    mg = sycl::fmax(mg, base[s * strd + H]);
                }
                for (int s = tid; s < nsp; s += kWG)
                {
                    w[s] = sycl::exp(base[s * strd + H] - mg);
                }
                it.barrier(sycl::access::fence_space::local_space);
                float den = 0.0f;
                for (int s = 0; s < nsp; ++s)
                {
                    den += w[s] * base[s * strd + H + 1];
                }
                bf16 *orow = Out + hd * H;
                for (int d = tid; d < H; d += kWG)
                {
                    float a = 0.0f;
                    for (int s = 0; s < nsp; ++s)
                    {
                        a = sycl::fma(w[s], base[s * strd + d], a);
                    }
                    orow[d] = bf16(a / den);
                }
            });
        });
    }

    // Variant 4: subgroup-per-position (COALESCED K reads, which beat lane-per-
    // position on B70) + each split's scores held in SLM so it does a SINGLE K
    // rebuild + single max per split (two-pass v2 rebuilds K twice: a max pass
    // then a score pass — expensive for the global k=v layers at M=12718). The
    // cross-split combine is the shared flash rescale. Covers global (lo=0,
    // ring=0) and sliding (window offset + ring). Within-band, not bit-exact.
    void submit_flash_decode_sg(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int n, int G, int kh,
                                int H, int64_t M, int64_t lo, int64_t ring, const KVRecompute kv)
    {
        constexpr int SC = 1024; // per-split score SLM (== max chunk)
        // Match the subgroup variants' occupancy (n*nsplit ~ 64 WGs) for small M
        // (sliding); THEN bump nsplit until chunk fits SLM for large M (global) —
        // so v4 keeps v2's sliding WG count AND its own single-rebuild win at
        // depth. (The naive ceil(M/SC) starved small-M occupancy → E4B lost.)
        int nsplit = 1;
        while (nsplit < 64 && static_cast<int64_t>(n) * (nsplit * 2) <= 96 && M / (nsplit * 2) >= 128)
        {
            nsplit *= 2;
        }
        while ((M + nsplit - 1) / nsplit > SC && nsplit < 512)
        {
            ++nsplit; // ceil chunk <= SLM
        }
        const int64_t stride = H + 2;
        ensure_flash_part(dev, static_cast<int64_t>(n) * nsplit * stride);
        float *P = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        const int half = H / 2;
        const int64_t chunk = (M + nsplit - 1) / nsplit;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> scores(SC, h);
            sycl::local_accessor<float, 1> red(kWG / kSG, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<int64_t>(n) * nsplit * kWG, kWG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                    auto sg = it.get_sub_group();
                    const int64_t wg = it.get_group(0);
                    const int hd = static_cast<int>(wg / nsplit);
                    const int s = static_cast<int>(wg % nsplit);
                    const int tid = static_cast<int>(it.get_local_id(0));
                    const int sgid = static_cast<int>(sg.get_group_id()[0]);
                    const int lane = static_cast<int>(sg.get_local_id()[0]);
                    const int nsg = kWG / kSG;
                    const int khh = hd / G;
                    const bf16 *qrow = Q + hd * H;
                    const int64_t k0 = static_cast<int64_t>(s) * chunk;
                    const int64_t k1 = sycl::min(k0 + chunk, M);
                    const int clen = static_cast<int>(k1 - k0);
                    float *out = P + (static_cast<int64_t>(hd) * nsplit + s) * stride;
                    if (clen <= 0)
                    {
                        if (tid == 0)
                        {
                            out[H] = -3.4e38f;
                            out[H + 1] = 0.0f;
                        }
                        for (int d = tid; d < H; d += kWG)
                        {
                            out[d] = 0.0f;
                        }
                        return;
                    }
                    // Pass A: subgroup owns positions, coalesced K read, sg_sum. Single
                    // K rebuild — all scores land in SLM.
                    for (int jj = sgid; jj < clen; jj += nsg)
                    {
                        const int64_t key = k0 + jj;
                        const int64_t row = ring ? (lo + key) % ring : (lo + key);
                        float dot = 0.0f;
                        if (kv.src)
                        {
                            const bf16 *srcrow = kv.src + row * kh * H + khh * H;
                            const float rn = kv.rn[row * kh + khh];
                            const float *ropej = kv.rope + row * 2 * kv.rotated;
                            for (int d = lane; d < H; d += kSG)
                            {
                                dot = sycl::fma(static_cast<float>(qrow[d]),
                                                recompute_k(srcrow, rn, kv.kscale, ropej, kv.rotated, half, d), dot);
                            }
                        }
                        else
                        {
                            const bf16 *krow = K + row * kh * H + khh * H;
                            for (int d = lane; d < H; d += kSG)
                            {
                                dot = sycl::fma(static_cast<float>(qrow[d]), static_cast<float>(krow[d]), dot);
                            }
                        }
                        dot = sg_sum(sg, dot);
                        if (lane == 0)
                        {
                            scores[jj] = dot;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    // split-local max (all threads over SLM scores)
                    float mm = -3.4e38f;
                    for (int jj = tid; jj < clen; jj += kWG)
                    {
                        mm = sycl::fmax(mm, scores[jj]);
                    }
                    for (int off = kSG / 2; off > 0; off >>= 1)
                    {
                        mm = sycl::fmax(mm, sycl::shift_group_left(sg, mm, off));
                    }
                    if (lane == 0)
                    {
                        red[sgid] = mm;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0)
                    {
                        float x = red[0];
                        for (int i2 = 1; i2 < nsg; ++i2)
                        {
                            x = sycl::fmax(x, red[i2]);
                        }
                        red[0] = x;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const float m = red[0];
                    it.barrier(sycl::access::fence_space::local_space);
                    // exp + denom
                    float l_lane = 0.0f;
                    for (int jj = tid; jj < clen; jj += kWG)
                    {
                        const float e = sycl::exp(scores[jj] - m);
                        scores[jj] = e;
                        l_lane += e;
                    }
                    l_lane = sg_sum(sg, l_lane);
                    if (lane == 0)
                    {
                        red[sgid] = l_lane;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0)
                    {
                        float x = 0.0f;
                        for (int i2 = 0; i2 < nsg; ++i2)
                        {
                            x += red[i2];
                        }
                        red[0] = x;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const float l = red[0];
                    // PV: thread owns dims, single V read pass.
                    for (int d = tid; d < H; d += kWG)
                    {
                        float a = 0.0f;
                        for (int jj = 0; jj < clen; ++jj)
                        {
                            const int64_t row = ring ? (lo + k0 + jj) % ring : (lo + k0 + jj);
                            float Vd;
                            if (kv.src)
                            {
                                Vd = static_cast<float>(bf16(static_cast<float>(kv.src[row * kh * H + khh * H + d]) *
                                                             kv.rn[row * kh + khh]));
                            }
                            else
                            {
                                Vd = static_cast<float>(V[row * kh * H + khh * H + d]);
                            }
                            a = sycl::fma(scores[jj], Vd, a);
                        }
                        out[d] = a;
                    }
                    if (tid == 0)
                    {
                        out[H] = m;
                        out[H + 1] = l;
                    }
                });
        });
        const int nsp = nsplit;
        const int64_t strd = stride;
        const float *Pc = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> w(64, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(n) * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int hd = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const float *base = Pc + static_cast<int64_t>(hd) * nsp * strd;
                float mg = -3.4e38f;
                for (int s = 0; s < nsp; ++s)
                {
                    mg = sycl::fmax(mg, base[s * strd + H]);
                }
                for (int s = tid; s < nsp; s += kWG)
                {
                    w[s] = sycl::exp(base[s * strd + H] - mg);
                }
                it.barrier(sycl::access::fence_space::local_space);
                float den = 0.0f;
                for (int s = 0; s < nsp; ++s)
                {
                    den += w[s] * base[s * strd + H + 1];
                }
                bf16 *orow = Out + hd * H;
                for (int d = tid; d < H; d += kWG)
                {
                    float a = 0.0f;
                    for (int s = 0; s < nsp; ++s)
                    {
                        a = sycl::fma(w[s], base[s * strd + d], a);
                    }
                    orow[d] = bf16(a / den);
                }
            });
        });
    }

    // Variant 6: ESIMD score pass (wide block-loads + register-resident dot,
    // esimd_attn.cpp) then SYCL global-max + PV + combine (v5's tail). Same
    // algorithm as v5 (single rebuild, global max) — only the score kernel
    // changes. Tests whether ESIMD beats our subgroup dot on the B70.
    void submit_flash_decode_esimd(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int n, int G,
                                   int kh, int H, int64_t M, int64_t lo, int64_t ring, const KVRecompute kv)
    {
        // ESIMD wins for PLAIN K/V (E4B global, all sliding: block-load K/V, no
        // rebuild) but LOSES for k=v (12B global): the ESIMD score kernel's
        // in-register rope REBUILD is register-pressure-bound and loses to v5's
        // subgroup path (measured 12B@12718 19.7 vs 26.7). And at extreme depth
        // the score pass turns memory-bound and loses (100K: 12.6 vs 13.8). So
        // ESIMD only handles plain-K/V at moderate depth; everything else -> v5.
        static const int64_t esimd_maxm = [] {
            const char *e = std::getenv("ORACLE_GPU_ESIMD_MAXM");
            return e ? std::atoll(e) : 40000;
        }();
        if (!esimd_attn_ || kv.src != nullptr || M > esimd_maxm)
        {
            submit_flash_decode_best(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
            return;
        }
        constexpr int SC = 1024;
        int nsplit = 1;
        while (nsplit < 64 && static_cast<int64_t>(n) * (nsplit * 2) <= 96 && M / (nsplit * 2) >= 128)
        {
            nsplit *= 2;
        }
        while ((M + nsplit - 1) / nsplit > SC && nsplit < 512)
        {
            ++nsplit;
        }
        const int64_t stride = H + 2;
        ensure_scores(dev, static_cast<int64_t>(n) * M);
        ensure_flash_part(dev, static_cast<int64_t>(n) * nsplit * stride + n);
        float *Sg = as_f32m(scores_scratch_[static_cast<size_t>(dev)]);
        float *P = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        float *GM = P + static_cast<int64_t>(n) * nsplit * stride;
        const int64_t chunk = (M + nsplit - 1) / nsplit;
        // A (ESIMD): scores -> Sg[hd*M + key]
        esimd::FlashScoreParams sp;
        sp.q = Q;
        sp.K = kv.src ? nullptr : K;
        sp.src = kv.src;
        sp.rn = kv.rn;
        sp.kscale = kv.kscale;
        sp.rope = kv.rope;
        sp.Sg = Sg;
        sp.M = M;
        sp.lo = lo;
        sp.ring = ring;
        sp.n = n;
        sp.G = G;
        sp.kh = kh;
        sp.H = H;
        sp.rotated = kv.rotated;
        esimd::flash_scores(qs_[static_cast<size_t>(dev)], sp);
        // B: global max per head over Sg (one WG/head)
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> red(kWG / kSG, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(n) * kWG, kWG),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                               auto sg = it.get_sub_group();
                               const int hd = static_cast<int>(it.get_group(0));
                               const int tid = static_cast<int>(it.get_local_id(0));
                               const int sgid = static_cast<int>(sg.get_group_id()[0]);
                               const int nsg = kWG / kSG;
                               const float *sh = Sg + static_cast<int64_t>(hd) * M;
                               float mx = -3.4e38f;
                               for (int64_t j = tid; j < M; j += kWG)
                               {
                                   mx = sycl::fmax(mx, sh[j]);
                               }
                               for (int off = kSG / 2; off > 0; off >>= 1)
                               {
                                   mx = sycl::fmax(mx, sycl::shift_group_left(sg, mx, off));
                               }
                               if (sg.get_local_id()[0] == 0)
                               {
                                   red[sgid] = mx;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               if (tid == 0)
                               {
                                   float x = red[0];
                                   for (int i2 = 1; i2 < nsg; ++i2)
                                   {
                                       x = sycl::fmax(x, red[i2]);
                                   }
                                   GM[hd] = x;
                               }
                           });
        });
        // PV: for PLAIN V (E4B global, all sliding) the ESIMD PV wins (block-load
        // V, prob broadcast). For k=v (12B global) the ESIMD V-REBUILD is a net
        // loss (memory-bound on the source reads) — measured 12B@12718 20.1 vs
        // 26.6 — so k=v uses the SYCL PV. Both share the combine.
        if (kv.src)
        {
            flash_pv_from_scores(dev, V, Out, n, G, kh, H, M, lo, ring, kv, nsplit, stride, chunk, Sg, GM, P);
            return;
        }
        // C1 (SYCL): exp(Sg - global max) in place + per-split denom l_s -> partial.
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> red(kWG / kSG, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(n) * nsplit * kWG, kWG),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                               auto sg = it.get_sub_group();
                               const int64_t wg = it.get_group(0);
                               const int hd = static_cast<int>(wg / nsplit), s = static_cast<int>(wg % nsplit);
                               const int tid = static_cast<int>(it.get_local_id(0));
                               const int sgid = static_cast<int>(sg.get_group_id()[0]);
                               const int lane = static_cast<int>(sg.get_local_id()[0]);
                               const int nsg = kWG / kSG;
                               const int64_t k0 = static_cast<int64_t>(s) * chunk, k1 = sycl::min(k0 + chunk, M);
                               const float m = GM[hd];
                               float *sh = Sg + static_cast<int64_t>(hd) * M;
                               float *out = P + (static_cast<int64_t>(hd) * nsplit + s) * stride;
                               float l_lane = 0.0f;
                               for (int64_t jj = k0 + tid; jj < k1; jj += kWG)
                               {
                                   const float e = sycl::exp(sh[jj] - m);
                                   sh[jj] = e;
                                   l_lane += e;
                               }
                               l_lane = sg_sum(sg, l_lane);
                               if (lane == 0)
                               {
                                   red[sgid] = l_lane;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               if (tid == 0)
                               {
                                   float x = 0.0f;
                                   for (int i2 = 0; i2 < nsg; ++i2)
                                   {
                                       x += red[i2];
                                   }
                                   out[H] = m;
                                   out[H + 1] = x;
                               }
                           });
        });
        // C2 (ESIMD): PV — acc = sum_key probs[key] * V[key][d] -> partial.acc.
        esimd::FlashPVParams pv;
        pv.probs = Sg;
        pv.V = V;
        pv.src = nullptr;
        pv.rn = kv.rn;
        pv.P = P;
        pv.M = M;
        pv.lo = lo;
        pv.ring = ring;
        pv.stride = stride;
        pv.chunk = chunk;
        pv.n = n;
        pv.G = G;
        pv.kh = kh;
        pv.H = H;
        pv.nsplit = nsplit;
        esimd::flash_pv(qs_[static_cast<size_t>(dev)], pv);
        // combine (all partials share GM -> plain sum).
        const int nsp = nsplit;
        const int64_t strd = stride;
        const float *Pc = P;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> w(64, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(n) * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int hd = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const float *base = Pc + static_cast<int64_t>(hd) * nsp * strd;
                float mg = -3.4e38f;
                for (int s = 0; s < nsp; ++s)
                {
                    mg = sycl::fmax(mg, base[s * strd + H]);
                }
                for (int s = tid; s < nsp; s += kWG)
                {
                    w[s] = sycl::exp(base[s * strd + H] - mg);
                }
                it.barrier(sycl::access::fence_space::local_space);
                float den = 0.0f;
                for (int s = 0; s < nsp; ++s)
                {
                    den += w[s] * base[s * strd + H + 1];
                }
                bf16 *orow = Out + hd * H;
                for (int d = tid; d < H; d += kWG)
                {
                    float a = 0.0f;
                    for (int s = 0; s < nsp; ++s)
                    {
                        a = sycl::fma(w[s], base[s * strd + d], a);
                    }
                    orow[d] = bf16(a / den);
                }
            });
        });
    }

    // Shared PV+combine given gmem scores Sg and per-head global max GM.
    void flash_pv_from_scores(int dev, const bf16 *V, bf16 *Out, int n, int G, int kh, int H, int64_t M, int64_t lo,
                              int64_t ring, const KVRecompute kv, int nsplit, int64_t stride, int64_t chunk,
                              const float *Sg, const float *GM, float *P)
    {
        constexpr int SC = 1024;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> es(SC, h);
            sycl::local_accessor<float, 1> red(kWG / kSG, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(n) * nsplit * kWG, kWG),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                               auto sg = it.get_sub_group();
                               const int64_t wg = it.get_group(0);
                               const int hd = static_cast<int>(wg / nsplit), s = static_cast<int>(wg % nsplit);
                               const int tid = static_cast<int>(it.get_local_id(0));
                               const int sgid = static_cast<int>(sg.get_group_id()[0]);
                               const int lane = static_cast<int>(sg.get_local_id()[0]);
                               const int nsg = kWG / kSG, khh = hd / G;
                               const int64_t k0 = static_cast<int64_t>(s) * chunk, k1 = sycl::min(k0 + chunk, M);
                               const int clen = static_cast<int>(k1 - k0);
                               const float m = GM[hd];
                               const float *sh = Sg + static_cast<int64_t>(hd) * M;
                               float *out = P + (static_cast<int64_t>(hd) * nsplit + s) * stride;
                               if (clen <= 0)
                               {
                                   if (tid == 0)
                                   {
                                       out[H] = m;
                                       out[H + 1] = 0.0f;
                                   }
                                   for (int d = tid; d < H; d += kWG)
                                   {
                                       out[d] = 0.0f;
                                   }
                                   return;
                               }
                               float l_lane = 0.0f;
                               for (int jj = tid; jj < clen; jj += kWG)
                               {
                                   const float e = sycl::exp(sh[k0 + jj] - m);
                                   es[jj] = e;
                                   l_lane += e;
                               }
                               l_lane = sg_sum(sg, l_lane);
                               if (lane == 0)
                               {
                                   red[sgid] = l_lane;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               if (tid == 0)
                               {
                                   float x = 0.0f;
                                   for (int i2 = 0; i2 < nsg; ++i2)
                                   {
                                       x += red[i2];
                                   }
                                   red[0] = x;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               const float l = red[0];
                               for (int d = tid; d < H; d += kWG)
                               {
                                   float a = 0.0f;
                                   for (int jj = 0; jj < clen; ++jj)
                                   {
                                       const int64_t row = ring ? (lo + k0 + jj) % ring : (lo + k0 + jj);
                                       float Vd;
                                       if (kv.src)
                                       {
                                           Vd = static_cast<float>(
                                               bf16(static_cast<float>(kv.src[row * kh * H + khh * H + d]) *
                                                    kv.rn[row * kh + khh]));
                                       }
                                       else
                                       {
                                           Vd = static_cast<float>(V[row * kh * H + khh * H + d]);
                                       }
                                       a = sycl::fma(es[jj], Vd, a);
                                   }
                                   out[d] = a;
                               }
                               if (tid == 0)
                               {
                                   out[H] = m;
                                   out[H + 1] = l;
                               }
                           });
        });
        const int nsp = nsplit;
        const int64_t strd = stride;
        const float *Pc = P;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> w(64, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(n) * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int hd = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const float *base = Pc + static_cast<int64_t>(hd) * nsp * strd;
                float mg = -3.4e38f;
                for (int s = 0; s < nsp; ++s)
                {
                    mg = sycl::fmax(mg, base[s * strd + H]);
                }
                for (int s = tid; s < nsp; s += kWG)
                {
                    w[s] = sycl::exp(base[s * strd + H] - mg);
                }
                it.barrier(sycl::access::fence_space::local_space);
                float den = 0.0f;
                for (int s = 0; s < nsp; ++s)
                {
                    den += w[s] * base[s * strd + H + 1];
                }
                bf16 *orow = Out + hd * H;
                for (int d = tid; d < H; d += kWG)
                {
                    float a = 0.0f;
                    for (int s = 0; s < nsp; ++s)
                    {
                        a = sycl::fma(w[s], base[s * strd + d], a);
                    }
                    orow[d] = bf16(a / den);
                }
            });
        });
    }

    void submit_flash_decode(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int n, int G, int kh,
                             int H, int64_t M, int64_t lo, int64_t ring, const KVRecompute kv, int variant)
    {
        if (variant == 9)
        {
            submit_flash_decode_qwen_esimd(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
            return;
        }
        if (variant == 7)
        {
            // OpenCL partial handles k=v; plain/deep fall back to v5.
            if (kv.src != nullptr && M <= 40000)
            {
                submit_flash_decode_ocl(dev, Q, Out, n, G, kh, H, M, lo, ring, kv);
            }
            else
            {
                submit_flash_decode_v5(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
            }
            return;
        }
        if (variant == 8)
        {
            // The exact Qwen shape takes the direct-oracle, deterministic, and
            // 64K-qualified ESIMD tier by default. Keep a forensic escape hatch;
            // non-Qwen shapes fall back inside the wrapper to the established
            // grouped kernel.
            static const bool no_qwen_esimd = std::getenv("ORACLE_GPU_NO_QWEN_ESIMD") != nullptr;
            if (!no_qwen_esimd)
            {
                submit_flash_decode_qwen_esimd(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
            }
            else
            {
                submit_flash_decode_best(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
            }
            return;
        }
        if (variant == 6)
        {
            // ESIMD kernel assumes the <=8 group size it was written for.
            if (G <= 8)
            {
                submit_flash_decode_esimd(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
                return;
            }
            submit_flash_decode_best(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
            return;
        }
        if (variant == 5)
        {
            submit_flash_decode_v5(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
            return;
        }
        if (variant == 4)
        {
            submit_flash_decode_sg(dev, Q, K, V, Out, n, G, kh, H, M, lo, ring, kv);
            return;
        }
        if (variant == 3)
        {
            submit_flash_decode_lane(dev, Q, K, V, Out, n, G, kh, H, M, kv);
            return;
        }
        // Key j in [0,M) maps to cache row (lo+j) for a linear cache, or
        // (lo+j)%ring for a sliding ring — so the same kernel serves both global
        // (lo=0, ring=0) and sliding (lo=window start, ring=window+chunk) decode.
        // pick nsplit so n*nsplit ~ 64 WGs, bounded by keys-per-split >= 128
        int nsplit = 1;
        while (nsplit < 32 && static_cast<int64_t>(n) * (nsplit * 2) <= 96 && M / (nsplit * 2) >= 128)
        {
            nsplit *= 2;
        }
        const int64_t stride = H + 2; // per (head,split): [acc[H] | m | l]
        ensure_flash_part(dev, static_cast<int64_t>(n) * nsplit * stride);
        float *P = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        const int half = H / 2;
        const int64_t chunk = (M + nsplit - 1) / nsplit;
        const int TILE = 512;

        auto stream_partial = [&](bool two_pass_second, const float *gmax) {
            qs_[dev].submit([&](sycl::handler &h) {
                sycl::local_accessor<float, 1> ts(TILE, h);
                sycl::local_accessor<float, 1> acc(H, h);
                sycl::local_accessor<float, 1> red(kWG / kSG, h);
                h.parallel_for(
                    sycl::nd_range<1>(static_cast<int64_t>(n) * nsplit * kWG, kWG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                        auto sg = it.get_sub_group();
                        const int64_t wg = it.get_group(0);
                        const int hd = static_cast<int>(wg / nsplit);
                        const int s = static_cast<int>(wg % nsplit);
                        const int tid = static_cast<int>(it.get_local_id(0));
                        const int sgid = static_cast<int>(sg.get_group_id()[0]);
                        const int lane = static_cast<int>(sg.get_local_id()[0]);
                        const int nsg = kWG / kSG;
                        const int khh = hd / G;
                        const bf16 *qrow = Q + hd * H;
                        const int64_t k0 = static_cast<int64_t>(s) * chunk;
                        const int64_t k1 = sycl::min(k0 + chunk, M);
                        float *out = P + (static_cast<int64_t>(hd) * nsplit + s) * stride;
                        for (int d = tid; d < H; d += kWG)
                        {
                            acc[d] = 0.0f;
                        }
                        const bool tp2 = two_pass_second;
                        float m = tp2 ? gmax[hd] : -3.4e38f, l = 0.0f;
                        it.barrier(sycl::access::fence_space::local_space);
                        if (k0 >= k1)
                        {
                            if (tid == 0)
                            {
                                out[H] = -3.4e38f;
                                out[H + 1] = 0.0f;
                            }
                            for (int d = tid; d < H; d += kWG)
                            {
                                out[d] = 0.0f;
                            }
                            return;
                        }
                        for (int64_t base = k0; base < k1; base += TILE)
                        {
                            const int64_t tl = sycl::min(static_cast<int64_t>(TILE), k1 - base);
                            for (int64_t jj = sgid; jj < tl; jj += nsg)
                            {
                                const int64_t key = base + jj;
                                const int64_t row = ring ? (lo + key) % ring : (lo + key);
                                float dot = 0.0f;
                                if (kv.src)
                                {
                                    const bf16 *srcrow = kv.src + row * kh * H + khh * H;
                                    const float rn = kv.rn[row * kh + khh];
                                    const float *ropej = kv.rope + row * 2 * kv.rotated;
                                    for (int d = lane; d < H; d += kSG)
                                    {
                                        dot = sycl::fma(static_cast<float>(qrow[d]),
                                                        recompute_k(srcrow, rn, kv.kscale, ropej, kv.rotated, half, d),
                                                        dot);
                                    }
                                }
                                else
                                {
                                    const bf16 *krow = K + row * kh * H + khh * H;
                                    for (int d = lane; d < H; d += kSG)
                                    {
                                        dot = sycl::fma(static_cast<float>(qrow[d]), static_cast<float>(krow[d]), dot);
                                    }
                                }
                                dot = sg_sum(sg, dot);
                                if (lane == 0)
                                {
                                    ts[jj] = dot;
                                }
                            }
                            it.barrier(sycl::access::fence_space::local_space);
                            float m_new;
                            if (tp2)
                            {
                                m_new = m; // fixed global max, no rescale
                            }
                            else
                            {
                                float tmax = -3.4e38f;
                                for (int64_t jj = tid; jj < tl; jj += kWG)
                                {
                                    tmax = sycl::fmax(tmax, ts[jj]);
                                }
                                for (int off = kSG / 2; off > 0; off >>= 1)
                                {
                                    tmax = sycl::fmax(tmax, sycl::shift_group_left(sg, tmax, off));
                                }
                                if (lane == 0)
                                {
                                    red[sgid] = tmax;
                                }
                                it.barrier(sycl::access::fence_space::local_space);
                                float mt = red[0];
                                for (int i2 = 1; i2 < nsg; ++i2)
                                {
                                    mt = sycl::fmax(mt, red[i2]);
                                }
                                m_new = sycl::fmax(m, mt);
                            }
                            const float corr = tp2 ? 1.0f : sycl::exp(m - m_new);
                            float tsum = 0.0f;
                            for (int64_t jj = tid; jj < tl; jj += kWG)
                            {
                                const float e = sycl::exp(ts[jj] - m_new);
                                ts[jj] = e;
                                tsum += e;
                            }
                            tsum = sg_sum(sg, tsum);
                            if (lane == 0)
                            {
                                red[sgid] = tsum;
                            }
                            it.barrier(sycl::access::fence_space::local_space);
                            float s2 = 0.0f;
                            for (int i2 = 0; i2 < nsg; ++i2)
                            {
                                s2 += red[i2];
                            }
                            l = l * corr + s2;
                            for (int d = tid; d < H; d += kWG)
                            {
                                float a = acc[d] * corr;
                                if (kv.src)
                                {
                                    for (int64_t jj = 0; jj < tl; ++jj)
                                    {
                                        const int64_t row = ring ? (lo + base + jj) % ring : (lo + base + jj);
                                        const float Vd = static_cast<float>(
                                            bf16(static_cast<float>(kv.src[row * kh * H + khh * H + d]) *
                                                 kv.rn[row * kh + khh]));
                                        a = sycl::fma(ts[jj], Vd, a);
                                    }
                                }
                                else
                                {
                                    for (int64_t jj = 0; jj < tl; ++jj)
                                    {
                                        const int64_t row = ring ? (lo + base + jj) % ring : (lo + base + jj);
                                        a = sycl::fma(ts[jj], static_cast<float>(V[row * kh * H + khh * H + d]), a);
                                    }
                                }
                                acc[d] = a;
                            }
                            m = m_new;
                            it.barrier(sycl::access::fence_space::local_space);
                        }
                        for (int d = tid; d < H; d += kWG)
                        {
                            out[d] = acc[d];
                        }
                        if (tid == 0)
                        {
                            out[H] = m;
                            out[H + 1] = l;
                        }
                    });
            });
        };

        if (variant == 1)
        {
            // two-pass: pass 1 produces per-split max (reuse stream but only max is
            // used); a tiny kernel reduces to global max; pass 2 accumulates.
            // Pass 1 (max only): compute per-split max into out[H].
            qs_[dev].submit([&](sycl::handler &h) {
                sycl::local_accessor<float, 1> red(kWG / kSG, h);
                h.parallel_for(
                    sycl::nd_range<1>(static_cast<int64_t>(n) * nsplit * kWG, kWG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                        auto sg = it.get_sub_group();
                        const int64_t wg = it.get_group(0);
                        const int hd = static_cast<int>(wg / nsplit);
                        const int s = static_cast<int>(wg % nsplit);
                        const int tid = static_cast<int>(it.get_local_id(0));
                        const int sgid = static_cast<int>(sg.get_group_id()[0]);
                        const int lane = static_cast<int>(sg.get_local_id()[0]);
                        const int nsg = kWG / kSG;
                        const int khh = hd / G;
                        const bf16 *qrow = Q + hd * H;
                        const int64_t k0 = static_cast<int64_t>(s) * chunk, k1 = sycl::min(k0 + chunk, M);
                        float mx = -3.4e38f;
                        for (int64_t key = k0 + sgid; key < k1; key += nsg)
                        {
                            const int64_t row = ring ? (lo + key) % ring : (lo + key);
                            float dot = 0.0f;
                            if (kv.src)
                            {
                                const bf16 *srcrow = kv.src + row * kh * H + khh * H;
                                const float rn = kv.rn[row * kh + khh];
                                const float *ropej = kv.rope + row * 2 * kv.rotated;
                                for (int d = lane; d < H; d += kSG)
                                {
                                    dot =
                                        sycl::fma(static_cast<float>(qrow[d]),
                                                  recompute_k(srcrow, rn, kv.kscale, ropej, kv.rotated, half, d), dot);
                                }
                            }
                            else
                            {
                                const bf16 *krow = K + row * kh * H + khh * H;
                                for (int d = lane; d < H; d += kSG)
                                {
                                    dot = sycl::fma(static_cast<float>(qrow[d]), static_cast<float>(krow[d]), dot);
                                }
                            }
                            dot = sg_sum(sg, dot);
                            if (lane == 0)
                            {
                                mx = sycl::fmax(mx, dot);
                            }
                        }
                        mx = sycl::group_broadcast(sg, mx, 0);
                        if (lane == 0)
                        {
                            red[sgid] = mx;
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        if (tid == 0)
                        {
                            float mm = red[0];
                            for (int i2 = 1; i2 < nsg; ++i2)
                            {
                                mm = sycl::fmax(mm, red[i2]);
                            }
                            P[(static_cast<int64_t>(hd) * nsplit + s) * stride + H] = mm;
                        }
                    });
            });
            // reduce per-split max -> global max per head (in a small scratch tail)
            ensure_flash_part(dev, static_cast<int64_t>(n) * nsplit * stride + n);
            P = as_f32m(flash_part_[static_cast<size_t>(dev)]);
            float *GM = P + static_cast<int64_t>(n) * nsplit * stride;
            const int nsp = nsplit;
            const int64_t strd = stride;
            qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
                float mm = -3.4e38f;
                for (int s = 0; s < nsp; ++s)
                {
                    mm = sycl::fmax(mm, P[(i[0] * nsp + s) * strd + H]);
                }
                GM[i[0]] = mm;
            });
            stream_partial(true, GM);
        }
        else
        {
            stream_partial(false, nullptr);
        }

        // combine: per head, merge nsplit partials with FlashAttention rescale.
        const int nsp = nsplit;
        const int64_t strd = stride;
        const float *Pc = as_f32m(flash_part_[static_cast<size_t>(dev)]);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> w(32, h); // per-split weight exp(m_s - mg)
            h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(n) * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int hd = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const float *base = Pc + static_cast<int64_t>(hd) * nsp * strd;
                float mg = -3.4e38f;
                for (int s = 0; s < nsp; ++s)
                {
                    mg = sycl::fmax(mg, base[s * strd + H]);
                }
                float den = 0.0f;
                for (int s = tid; s < nsp; s += kWG)
                {
                    w[s] = sycl::exp(base[s * strd + H] - mg);
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int s = 0; s < nsp; ++s)
                {
                    den += w[s] * base[s * strd + H + 1];
                }
                bf16 *orow = Out + hd * H;
                for (int d = tid; d < H; d += kWG)
                {
                    float a = 0.0f;
                    for (int s = 0; s < nsp; ++s)
                    {
                        a = sycl::fma(w[s], base[s * strd + d], a);
                    }
                    orow[d] = bf16(a / den);
                }
            });
        });
    }

    // Split-kernel GLOBAL decode attention (T==1, window==0, k=v layers).
    // attn_core runs T*n work-groups — at T==1 that is n (<=16) WGs re-reading
    // the whole source+rope stream once per QUERY head, which starves the
    // machine and made decode linear in S at ~10us/pos (12B @12.7K: 36.5 ->
    // 6.5 tok/s). Split into three kernels, each phase BITWISE-identical to
    // the attn_core phase it replaces:
    //   A scores: WGs over (kv-head, 1024-key blocks); per key the roped K
    //     element vector is rebuilt ONCE into registers and reused by all G
    //     query-head dots (attn_core rebuilds it per q-head). Each dot keeps
    //     the exact lane-strided fma order + sg_sum tree. Scores land in the
    //     gmem scratch (per-key independent => any WG split is bit-free).
    //   B softmax: one WG per q-head, the VERBATIM attn_core middle (max /
    //     exp+denom / normalize thread mapping and fixed reduction orders).
    //   C PV: WGs over (kv-head, kWG-wide d slices); V[j][d] is rebuilt once
    //     per key and fma'd into G per-(q,d) accumulator chains, each chain
    //     j-ascending exactly like attn_core's serial PV loop.
    // ORACLE_GPU_NO_SPLIT_DECODE reverts to attn_core (bit-identical, slow).
    void submit_split_decode(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int n, int G, int kh,
                             int H, int64_t M, int64_t lo, int64_t ring, const KVRecompute kv, const AttnProbe pr)
    {
        ensure_scores(dev, n * M);
        float *Sg = as_f32m(scores_scratch_[static_cast<size_t>(dev)]);
        const int half = H / 2;
        if (!pr.no_score)
        { // A: scores (probe: skip => softmax/PV run on stale scratch)
            constexpr int64_t KB = 1024;
            const int64_t nblk = (M + KB - 1) / KB;
            qs_[dev].parallel_for(
                sycl::nd_range<1>(kh * nblk * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                    auto sg = it.get_sub_group();
                    const int64_t wg = it.get_group(0);
                    const int khh = static_cast<int>(wg % kh);
                    const int64_t j0 = (wg / kh) * KB;
                    const int64_t jlim = sycl::min<int64_t>(KB, M - j0);
                    const int sgid = static_cast<int>(sg.get_group_id()[0]);
                    const int lane = static_cast<int>(sg.get_local_id()[0]);
                    const int nsg = kWG / kSG;
                    for (int64_t lj = sgid; lj < jlim; lj += nsg)
                    {
                        const int64_t j = j0 + lj;
                        const int64_t krow_i = ring ? (lo + j) % ring : (lo + j);
                        float kel[16]; // H <= 512: H/kSG <= 16 lane-owned K dims
                        int nk = 0;
                        if (kv.src)
                        { // rebuild K[j] from source+rn (k=v layers)
                            const bf16 *srcrow = kv.src + krow_i * kh * H + khh * H;
                            const float rn = kv.rn[krow_i * kh + khh];
                            const float *ropej = kv.rope + krow_i * 2 * kv.rotated;
                            for (int d = lane; d < H; d += kSG)
                            {
                                kel[nk++] = recompute_k(srcrow, rn, kv.kscale, ropej, kv.rotated, half, d);
                            }
                        }
                        else
                        { // plain K cache (sliding layers; k_eq_v=false globals)
                            const bf16 *krow = K + krow_i * kh * H + khh * H;
                            for (int d = lane; d < H; d += kSG)
                            {
                                kel[nk++] = static_cast<float>(krow[d]);
                            }
                        }
                        for (int g = 0; g < G; ++g)
                        {
                            const bf16 *qrow = Q + (khh * G + g) * H;
                            float acc = 0.0f;
                            int i = 0;
                            for (int d = lane; d < H; d += kSG, ++i)
                            {
                                acc = sycl::fma(static_cast<float>(qrow[d]), kel[i], acc);
                            }
                            acc = sg_sum(sg, acc);
                            if (lane == 0)
                            {
                                Sg[(khh * G + g) * M + j] = acc; // NO attention scaling (gemma-4)
                            }
                        }
                    }
                });
        }
        { // B: exact softmax — verbatim attn_core middle per q-head row
            qs_[dev].submit([&](sycl::handler &h) {
                sycl::local_accessor<float, 1> red(kWG / kSG, h);
                h.parallel_for(sycl::nd_range<1>(n * kWG, kWG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                   auto sg = it.get_sub_group();
                                   float *sc = Sg + it.get_group(0) * M;
                                   const int tid = static_cast<int>(it.get_local_id(0));
                                   const int sgid = static_cast<int>(sg.get_group_id()[0]);
                                   const int nsg = kWG / kSG;
                                   float m = -3.4e38f;
                                   for (int64_t j = tid; j < M; j += kWG)
                                   {
                                       m = sycl::fmax(m, sc[j]);
                                   }
                                   for (int off = kSG / 2; off > 0; off >>= 1)
                                   {
                                       m = sycl::fmax(m, sycl::shift_group_left(sg, m, off));
                                   }
                                   m = sycl::group_broadcast(sg, m, 0);
                                   if (sg.get_local_id()[0] == 0)
                                   {
                                       red[sgid] = m;
                                   }
                                   it.barrier(sycl::access::fence_space::local_space);
                                   if (tid == 0)
                                   {
                                       float mm = red[0];
                                       for (int i2 = 1; i2 < nsg; ++i2)
                                       {
                                           mm = sycl::fmax(mm, red[i2]);
                                       }
                                       red[0] = mm;
                                   }
                                   it.barrier(sycl::access::fence_space::local_space);
                                   m = red[0];
                                   it.barrier(sycl::access::fence_space::local_space);
                                   float ss = 0.0f;
                                   for (int64_t j = tid; j < M; j += kWG)
                                   {
                                       const float e = sycl::exp(sc[j] - m);
                                       sc[j] = e;
                                       ss += e;
                                   }
                                   ss = sg_sum(sg, ss);
                                   if (sg.get_local_id()[0] == 0)
                                   {
                                       red[sgid] = ss;
                                   }
                                   it.barrier(sycl::access::fence_space::local_space);
                                   if (tid == 0)
                                   {
                                       float s2 = 0.0f;
                                       for (int i2 = 0; i2 < nsg; ++i2)
                                       {
                                           s2 += red[i2]; // fixed order
                                       }
                                       red[0] = s2;
                                   }
                                   it.barrier(sycl::access::fence_space::local_space);
                                   const float denom = red[0];
                                   it.barrier(sycl::access::fence_space::local_space);
                                   for (int64_t j = tid; j < M; j += kWG)
                                   {
                                       sc[j] = static_cast<float>(bf16(sc[j] / denom));
                                   }
                               });
            });
        }
        if (!pr.no_pv)
        { // C: PV — j-ascending chains per (g, d). A naive serial-j loop is
            // memory-LATENCY-bound (every iteration waits on a V load; measured
            // ~10x slower than traffic). Pipeline it: cooperatively stage a TJ-key
            // tile of V values (independent loads, hardware-pipelined) and the
            // G-pair's probs into SLM, then run the chains from SLM. Chain order
            // per (g,d) stays exactly j-ascending with identical operand values
            // (f32 staged through SLM is exact), so outputs are bitwise attn_core.
            constexpr int64_t TJ = 64;
            const int64_t dblk = (H + kWG - 1) / kWG;
            const int64_t gpair = (G + 1) / 2;
            qs_[dev].submit([&](sycl::handler &h) {
                sycl::local_accessor<float, 1> vt(TJ * kWG, h);
                sycl::local_accessor<float, 1> st(2 * TJ, h);
                h.parallel_for(sycl::nd_range<1>(kh * dblk * gpair * kWG, kWG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                   const int64_t wg = it.get_group(0);
                                   const int khh = static_cast<int>(wg % kh);
                                   const int64_t db = (wg / kh) % dblk;
                                   const int g0 = static_cast<int>((wg / (kh * dblk)) * 2);
                                   const int glim = sycl::min(2, G - g0);
                                   const int tid = static_cast<int>(it.get_local_id(0));
                                   const int d = static_cast<int>(db * kWG + tid);
                                   const bool dok = d < H;
                                   float acc0 = 0.0f, acc1 = 0.0f;
                                   for (int64_t j0 = 0; j0 < M; j0 += TJ)
                                   {
                                       const int64_t jlim = sycl::min<int64_t>(TJ, M - j0);
                                       if (dok)
                                       {
                                           for (int64_t jt = 0; jt < jlim; ++jt)
                                           {
                                               const int64_t vrow_i = ring ? (lo + j0 + jt) % ring : (lo + j0 + jt);
                                               float Vd;
                                               if (kv.src)
                                               { // V[j] = bf16(src*rn) (v_norm no scale, no rope)
                                                   Vd = static_cast<float>(
                                                       bf16(static_cast<float>(kv.src[vrow_i * kh * H + khh * H + d]) *
                                                            kv.rn[vrow_i * kh + khh]));
                                               }
                                               else
                                               {
                                                   Vd = static_cast<float>(V[vrow_i * kh * H + khh * H + d]);
                                               }
                                               vt[jt * kWG + tid] = Vd;
                                           }
                                       }
                                       for (int64_t idx = tid; idx < 2 * TJ; idx += kWG)
                                       {
                                           const int g = static_cast<int>(idx / TJ);
                                           const int64_t jt = idx % TJ;
                                           if (g < glim && jt < jlim)
                                           {
                                               st[idx] = Sg[(khh * G + g0 + g) * M + j0 + jt];
                                           }
                                       }
                                       it.barrier(sycl::access::fence_space::local_space);
                                       if (dok)
                                       {
                                           for (int64_t jt = 0; jt < jlim; ++jt)
                                           {
                                               const float Vd = vt[jt * kWG + tid];
                                               acc0 = sycl::fma(st[jt], Vd, acc0);
                                               if (glim > 1)
                                               {
                                                   acc1 = sycl::fma(st[TJ + jt], Vd, acc1);
                                               }
                                           }
                                       }
                                       it.barrier(sycl::access::fence_space::local_space);
                                   }
                                   if (!dok)
                                   {
                                       return;
                                   }
                                   Out[(khh * G + g0) * H + d] = bf16(acc0);
                                   if (glim > 1)
                                   {
                                       Out[(khh * G + g0 + 1) * H + d] = bf16(acc1);
                                   }
                               });
            });
        }
    }

    void attn_dispatch(int dev, const bf16 *Q, const bf16 *K, const bf16 *V, bf16 *Out, int64_t T, int64_t S0,
                       int64_t S, int n, int kh, int H, int64_t window, int64_t ring, const KVRecompute kv)
    {
        const int G = n / kh;
        const int64_t max_keys = (window > 0) ? std::min<int64_t>(window, S) : S;
        // ORACLE_GPU_FORCE_FLASH forces the streaming path (global only) even at
        // small S so the A/B gate can compare it to attn_core (close, not bitwise).
        if (window == 0 && std::getenv("ORACLE_GPU_FORCE_FLASH") != nullptr)
        {
            submit_flash(dev, Q, K, V, Out, T, S0, n, G, kh, H, kv);
            return;
        }
        // The fast-prefill tier routes EVERY global prefill chunk (T > 1) through
        // the tier's attention, not just the SLM-overflow ones: below the cap the
        // bit-exact kernel keeps all S scores in SLM, which starves occupancy as S
        // grows (64 KB of scores at S=16K => <=2 work-groups/core) and runs
        // several-fold slower than the tier — measured 107s vs 23s attention on a
        // 16K prefill (12B W=2). Opting into --flash-prefill opts into tier
        // numerics for the whole prefill, so take the fast path uniformly; decode
        // steps (T == 1) always stay on the bit-exact kernels below.
        if (flash_prefill_ && T > 1)
        {
            // Global layers (window==0): DPAS GEMM attention (or the flash fallback
            // without oneDNN). Sliding layers (window>0, ring or linear cache):
            // DPAS-only — the ring is unwrapped into linear scratch and the softmax
            // applies the causal band, closing the 40-of-48-layers prefill gap
            // (sliding attention was 84% of a 12B chunk; profile 2026-07-19).
            // ORACLE_GPU_NO_FLASH_SLIDING reverts sliding to the exact kernels.
            bool ok = (window == 0);
#if ORACLE_GPU_DNNL
            static const bool no_flash_sliding = std::getenv("ORACLE_GPU_NO_FLASH_SLIDING") != nullptr;
            if (window > 0 && dnnl_on_ && !dnnl_attn_off_ && !no_flash_sliding)
            {
                ok = true;
            }
#endif
            if (ok)
            {
                submit_flash(dev, Q, K, V, Out, T, S0, n, G, kh, H, kv, window, ring);
                return;
            }
        }
        // TIMING PROBES (forensic only, outputs WRONG): price attention phases
        // (attn_core's inline phases, or the split path's A/C kernels).
        static const AttnProbe attn_probe = {std::getenv("ORACLE_GPU_PROBE_ATTN_NOSCORE") != nullptr,
                                             std::getenv("ORACLE_GPU_PROBE_ATTN_NOPV") != nullptr};
        const AttnProbe pr = attn_probe;
        // Within-band flash DECODE (split-K, non-bit-exact) at depth — fills
        // n*nsplit WGs where the bit-exact paths run only n. Armed by
        // --flash-prefill / ORACLE_GPU_FLASH_DECODE. Covers BOTH global layers
        // (window==0, keys [0,S)) AND sliding layers (window>0 ring, keys
        // [lo,lo+max_keys) via the ring map) — the sliding layers were 44% of
        // the 12B decode token (40 layers on the 8-WG attn_core; profile 2026-
        // 07-14). Generic global attention engages at S>=2048. Exact Qwen
        // GQA4/GQA6 can engage earlier because its 64-key ESIMD tiling remains
        // occupied where attn_core launches only n work-groups. Sliding engages
        // once the window is ~half full (max_keys>=512).
        // FORENSIC: ORACLE_ATTN_TRACE prints the geometry + chosen path for the
        // first few decode calls (which kernel actually serves each layer kind).
        static const bool attn_trace = std::getenv("ORACLE_ATTN_TRACE") != nullptr;
        static int trace_left = 24;
        auto trace = [&](const char *path) {
            if (attn_trace && T == 1 && trace_left > 0)
            {
                --trace_left;
                std::fprintf(stderr,
                             "[attn] %-12s n=%d kh=%d G=%d H=%d window=%lld ring=%lld S=%lld "
                             "max_keys=%lld kvsrc=%d fd=%d\n",
                             path, n, kh, G, H, static_cast<long long>(window), static_cast<long long>(ring),
                             static_cast<long long>(S), static_cast<long long>(max_keys), kv.src ? 1 : 0,
                             flash_decode_);
            }
        };
        // G is the GQA group (query heads per KV head). The cap here used to be 8,
        // which silently EXCLUDED MQA-style layers: gemma-4 12B's global layers are
        // 1 KV head x 16 query heads (G=16) at g==1, so they fell through to
        // attn_core and decode-at-depth collapsed (12B @12K: 6.8 tok/s on 1 GPU vs
        // 26.8 on 2, where the head split makes G=8 and the tier engaged). v5 has
        // no G-sized state, so it handles any group size; the variants that DO
        // (v6 ESIMD, v8's accumulator arrays) fall back to v5 above G=8.
        static const bool no_qwen_esimd = std::getenv("ORACLE_GPU_NO_QWEN_ESIMD") != nullptr;
        const bool exact_qwen_esimd =
            !no_qwen_esimd && (flash_decode_ == 8 || flash_decode_ == 9) && window == 0 && ring == 0 &&
            (G == 4 || G == 6) && H == 256 && n == kh * G && kv.src == nullptr && S >= qwen_esimd_min_m();
        if (T == 1 && H <= 512 && G <= 64 && flash_decode_ != 0 &&
            (exact_qwen_esimd || (window == 0 && ring == 0 && S >= 2048) ||
             (window > 0 && max_keys >= 512)))
        {
            const int64_t lo = (window > 0) ? std::max<int64_t>(0, S0 - window + 1) : static_cast<int64_t>(0);
            trace(exact_qwen_esimd ? "qwen_esimd" : "flash_decode");
            submit_flash_decode(dev, Q, K, V, Out, n, G, kh, H, max_keys, lo, ring, kv, flash_decode_);
            return;
        }
        // Bit-exact deep-decode split path (see submit_split_decode) for GLOBAL
        // layers; covers k=v (kv.src) and plain-K/V caches. Sliding layers stay
        // on attn_core (its 8-WG grid beats the split's 4 at M=1024) unless
        // ORACLE_GPU_SPLIT_SLIDING opts the windowed form in (kept for the ring
        // unit gate + tuning). getenv stays LIVE (the unit test toggles
        // ORACLE_GPU_NO_SPLIT_DECODE via setenv within one process to A/B the
        // paths), but the cheap integer guards are ordered FIRST so shallow
        // decode (S<2048, max_keys<1024) short-circuits before any getenv — a
        // per-call getenv scans environ and cost ~4% off dense-model decode.
        const bool deep_global = window == 0 && ring == 0 && S >= 2048;
        const bool deep_sliding = window > 0 && max_keys >= 1024 && std::getenv("ORACLE_GPU_SPLIT_SLIDING") != nullptr;
        if (T == 1 && H <= 512 && G <= 8 && (deep_global || deep_sliding) &&
            std::getenv("ORACLE_GPU_NO_SPLIT_DECODE") == nullptr)
        {
            const int64_t lo = (window > 0) ? std::max<int64_t>(0, S0 - window + 1) : static_cast<int64_t>(0);
            trace("split_decode");
            submit_split_decode(dev, Q, K, V, Out, n, G, kh, H, max_keys, lo, ring, kv, pr);
            return;
        }
        trace("attn_core");
        // ORACLE_GPU_FORCE_GMEM_SCORES forces the gmem path at small S too, so the
        // A/B gate can prove it bit-identical to the SLM path.
        const bool use_gmem = (max_keys > kScoreSlmCap) || std::getenv("ORACLE_GPU_FORCE_GMEM_SCORES") != nullptr;
        if (!use_gmem)
        {
            qs_[dev].submit([&](sycl::handler &h) {
                sycl::local_accessor<float, 1> scores(max_keys, h);
                sycl::local_accessor<float, 1> red(kWG / kSG, h);
                h.parallel_for(sycl::nd_range<1>(T * n * kWG, kWG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                   attn_core(it, it.get_sub_group(), &scores[0], &red[0], Q, K, V, Out, n, G, kh, H, S0,
                                             window, ring, kv, pr);
                               });
            });
        }
        else
        {
            const int64_t need = T * n * max_keys; // f32 scores across all work-groups
            if (need * 4 > kScoreGmemLimit)
            {
                // A prefill chunk at S>cap: too many scores for either SLM or gmem.
                // --flash-prefill streams the softmax (within-band, not bit-exact).
                if (flash_prefill_ && window == 0)
                {
                    submit_flash(dev, Q, K, V, Out, T, S0, n, G, kh, H, kv);
                    return;
                }
                throw std::runtime_error("attention: sequence exceeds SLM score cap and gmem scratch too large "
                                         "(long prompt needs --flash-prefill)");
            }
            ensure_scores(dev, need);
            float *Sg = as_f32m(scores_scratch_[static_cast<size_t>(dev)]);
            const int64_t mk = max_keys;
            qs_[dev].submit([&](sycl::handler &h) {
                sycl::local_accessor<float, 1> red(kWG / kSG, h);
                h.parallel_for(sycl::nd_range<1>(T * n * kWG, kWG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                   attn_core(it, it.get_sub_group(), Sg + it.get_group(0) * mk, &red[0], Q, K, V, Out,
                                             n, G, kh, H, S0, window, ring, kv, pr);
                               });
            });
        }
    }

    void geglu(int dev, const Buf &gate, const Buf &up, int64_t n) override
    {
        bf16 *Gb = as_bf16m(gate);
        const bf16 *U = as_bf16(up);
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            Gb[i[0]] = bf16(gelu_f32(static_cast<float>(Gb[i[0]])) * static_cast<float>(U[i[0]]));
        });
    }

    void swiglu(int dev, const Buf &gate, const Buf &up, int64_t n) override
    {
        bf16 *G = as_bf16m(gate);
        const bf16 *U = as_bf16(up);
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const float x = static_cast<float>(G[i[0]]);
            const bf16 silu(x / (1.0f + sycl::exp(-x)));
            G[i[0]] =
                bf16(static_cast<float>(silu) * static_cast<float>(U[i[0]]));
        });
    }

    void sigmoid_mul(int dev, const Buf &x, const Buf &gate, int64_t rows,
                     int64_t dim, bool scalar_gate) override
    {
        bf16 *X = as_bf16m(x);
        const bf16 *G = as_bf16(gate);
        qs_[dev].parallel_for(sycl::range<1>(rows * dim), [=](sycl::id<1> i) {
            const int64_t gi = scalar_gate ? i[0] / dim : i[0];
            const float gv = static_cast<float>(G[gi]);
            const bf16 sig(1.0f / (1.0f + sycl::exp(-gv)));
            X[i[0]] = bf16(static_cast<float>(X[i[0]]) * static_cast<float>(sig));
        });
    }

    void gelu_tanh_bf16(int dev, const Buf &x, int64_t n) override
    {
        bf16 *X = as_bf16m(x);
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            X[i[0]] = bf16(gelu_f32(static_cast<float>(X[i[0]])));
        });
    }

    void gelu_erf_bf16(int dev, const Buf &x, int64_t n) override
    {
        bf16 *X = as_bf16m(x);
        constexpr float rsqrt2 = 0.7071067811865475244f;
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const float v = static_cast<float>(X[i[0]]);
            X[i[0]] = bf16(0.5f * v * (1.0f + sycl::erf(v * rsqrt2)));
        });
    }

    void add_bf16(int dev, const Buf &a, const Buf &b, const Buf &out, int64_t n, float scale) override
    {
        const bf16 *A = as_bf16(a);
        const bf16 *B = as_bf16(b);
        bf16 *O = as_bf16m(out);
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            float v = static_cast<float>(A[i[0]]) + static_cast<float>(B[i[0]]);
            if (scale != 1.0f)
            {
                v *= scale;
            }
            O[i[0]] = bf16(v);
        });
    }

    void scale_bf16(int dev, const Buf &x, const Buf &out, int64_t n, float scale) override
    {
        const bf16 *X = as_bf16(x);
        bf16 *O = as_bf16m(out);
        qs_[dev].parallel_for(sycl::range<1>(n),
                              [=](sycl::id<1> i) { O[i[0]] = bf16(static_cast<float>(X[i[0]]) * scale); });
    }

    void embed(int dev, const int32_t *ids_host, int64_t T, const Buf &table, const Buf &out, int64_t D, double scale,
               int64_t v0, int64_t vs, bool out_f32) override
    {
        ensure_ids(dev, T);
        // Synchronous like upload(): no reliance on the caller's ids outliving
        // an in-flight async copy (see the staging-reuse warning in backend.h).
        qs_[dev].memcpy(ids_[dev].p, ids_host, static_cast<size_t>(T) * sizeof(int32_t)).wait();
        const int32_t *Ids = static_cast<const int32_t *>(ids_[dev].p);
        const bf16 *Tab = as_bf16(table);
        bf16 *Ob = as_bf16m(out);
        float *Of = as_f32m(out);
        // The caller passes the twin's bf16-held sqrt(D) (model.cpp holds the
        // embed scale at bf16 in twin mode); the multiply is f32 like the twin.
        // Negative ids are media placeholders (embed PAD row 0; media merge
        // overwrites those rows — wired up in the media phase, M5).
        const float scf = static_cast<float>(scale);
        qs_[dev].parallel_for(sycl::range<1>(T * D), [=](sycl::id<1> gid) {
            const int64_t t = gid[0] / D, d = gid[0] % D;
            int64_t v = Ids[t];
            if (v < 0)
            {
                v = 0;
            }
            const bool own = (v >= v0 && v < v0 + vs);
            // Foreign rows write zero so vocab-split partials sum to the row.
            // The value is bf16-rounded HERE even on the f32 path — the reduce
            // adds an exact zero to it, keeping split == single-device bitwise.
            const float val = own ? static_cast<float>(bf16(static_cast<float>(Tab[(v - v0) * D + d]) * scf)) : 0.0f;
            if (out_f32)
            {
                Of[t * D + d] = val;
            }
            else
            {
                Ob[t * D + d] = bf16(val);
            }
        });
    }

    void head(int dev, const Buf &hbuf, const Buf &table, const Buf &logits, int64_t T, int64_t D, int64_t Vs,
              float cap) override
    {
        matmul(dev, hbuf, table, logits, T, D, Vs, /*y_f32=*/true, nullptr);
        // Twin order: logits rounded to bf16 after the matmul, softcap in f32,
        // rounded to bf16 again (model.cpp: mm -> round; softcap_f32 -> round).
        float *L = as_f32m(logits);
        qs_[dev].parallel_for(sycl::range<1>(T * Vs), [=](sycl::id<1> i) {
            float v = static_cast<float>(bf16(L[i[0]]));
            if (cap > 0.0f)
            {
                v = static_cast<float>(bf16(cap * sycl::tanh(v / cap)));
            }
            L[i[0]] = v;
        });
    }

    // Cross-queue ordering for the pair exchanges, with ZERO host syncs:
    // each queue's pull-copy waits on a barrier event of the OTHER queue
    // (producer of the src it reads), and a reverse barrier prevents either
    // queue's later work from clobbering its src while the peer still copies.
    // Values and order are identical to the old host-synced version — outputs
    // stay bitwise the same; only host stalls are removed.
    template <typename T>
    void allreduce_pair_impl(const Buf &src0, const Buf &src1, const Buf &dst0, const Buf &dst1, int64_t n)
    {
        // TIMING PROBE (forensic only — outputs are WRONG when active): a local
        // dst = src + src stands in for the reduce, keeping the add kernel's
        // launch+traffic shape but dropping the cross-device copy+event legs, so
        // a decode A/B prices exactly the cross-device component of every reduce.
        static const bool local_only = std::getenv("ORACLE_GPU_PROBE_LOCAL_REDUCE") != nullptr;
        if (local_only)
        {
            const T *S0 = static_cast<const T *>(src0.p);
            const T *S1 = static_cast<const T *>(src1.p);
            T *D0 = static_cast<T *>(dst0.p);
            T *D1 = static_cast<T *>(dst1.p);
            qs_[0].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { D0[i[0]] = S0[i[0]] + S0[i[0]]; });
            qs_[1].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { D1[i[0]] = S1[i[0]] + S1[i[0]]; });
            return;
        }
        ensure_comm(n * static_cast<int64_t>(sizeof(T)));
        auto b0 = qs_[0].ext_oneapi_submit_barrier();
        auto b1 = qs_[1].ext_oneapi_submit_barrier();
        auto c0 = qs_[0].submit([&](sycl::handler &h) {
            h.depends_on(b1);
            h.memcpy(comm_[0].p, src1.p, static_cast<size_t>(n) * sizeof(T));
        });
        auto c1 = qs_[1].submit([&](sycl::handler &h) {
            h.depends_on(b0);
            h.memcpy(comm_[1].p, src0.p, static_cast<size_t>(n) * sizeof(T));
        });
        qs_[0].ext_oneapi_submit_barrier({c1}); // q0 must not clobber src0 early
        qs_[1].ext_oneapi_submit_barrier({c0}); // q1 must not clobber src1 early
        const T *S0 = static_cast<const T *>(src0.p);
        const T *S1 = static_cast<const T *>(src1.p);
        const T *C0 = static_cast<const T *>(comm_[0].p);
        const T *C1 = static_cast<const T *>(comm_[1].p);
        T *D0 = static_cast<T *>(dst0.p);
        T *D1 = static_cast<T *>(dst1.p);
        qs_[0].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { D0[i[0]] = S0[i[0]] + C0[i[0]]; });
        qs_[1].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { D1[i[0]] = C1[i[0]] + S1[i[0]]; });
    }

    void allreduce_pair_f32(const Buf &src0, const Buf &src1, const Buf &dst0, const Buf &dst1, int64_t n) override
    {
        // GPUGPU: pairwise only; N>2 needs a ring.
        // The exchange is a copy-engine D2D pull into local scratch followed by
        // a purely local add. IEEE f32 addition commutes bitwise, so both
        // devices produce identical sums despite the mirrored operand order.
        //
        // This is a PERFORMANCE choice, not a correctness one. Older comments
        // here claimed kernels must never dereference peer pointers because the
        // first touch returned silent zeros around 400 KB and killed the device
        // at 256 MB. Re-measured 2026-07-25 and that is no longer true (and
        // probably never was, once peer access moved ahead of context creation
        // -- see the constructor, where enabling it afterwards is what silently
        // breaks peer reads): a kernel on dev0 reading dev1 USM returns correct
        // data at 64 KiB through 512 MiB with no device loss.
        //
        // Peer-read BANDWIDTH is about access width, not peer-ness. On a
        // 20 MiB partial, fused add + bf16 round:
        //     scalar peer read (4 B/work-item)   2.098 ms   10.0 GB/s
        //     float4 peer read (16 B/work-item)  0.751 ms   27.9 GB/s
        //     copy-engine pull alone             0.751 ms   27.9 GB/s
        //     copy-engine pull + scalar add      0.997 ms   21.0 GB/s
        // A wide peer read saturates the link exactly like the copy engine, and
        // folding the add in beats pull-then-add by 1.33x. So the pull is kept
        // NOT because it is faster but because the peer-read formulation hangs
        // at 27B scale -- see allreduce_round_pair. irun's `add` kernel is the
        // scalar form, which is why reading the peer directly buys it nothing.
        if (gpus() != 2)
        {
            throw std::runtime_error("allreduce_pair_f32 requires 2 GPUs");
        }
        allreduce_pair_impl<float>(src0, src1, dst0, dst1, n);
    }

    // allreduce_pair_f32 + round_to_bf16 fused into one pass: each card pulls
    // the peer partials once and writes bf16 straight out, instead of writing
    // an f32 sum and reading it back to round it. Device memory traffic per
    // card drops from 22n bytes to 14n, and one kernel launch per card per
    // collective disappears. Bitwise identical -- same operand order (dev0
    // local+peer, dev1 peer+local; IEEE addition commutes), same single
    // rounding. This is the hottest collective in the model: twice per layer.
    // bf16-partial exchange: each card rounds its own partial, both cards
    // exchange the rounded halves, and both sum bf16(a) + bf16(b) in f32 and
    // round once more. Half the link bytes of the default, one exchange, and
    // symmetric -- both cards evaluate the identical expression, so they hold
    // identical bytes. Not bitwise equal to the default (the addends are
    // pre-rounded); refereed against the f64 oracle. Opt-in only
    // (ORACLE_GPU_ALLREDUCE=bf16). The rounded partial goes to a send buffer
    // (comm_tx_) and the peer's lands in comm_, so no allocation is read by
    // one card while the other writes it (see allreduce_round_pair).
    void allreduce_round_pair_bf16(const Buf &src0, const Buf &src1, const Buf &dst0, const Buf &dst1, int64_t n)
    {
        ensure_comm(n * static_cast<int64_t>(sizeof(bf16)));
        ensure_pair(comm_tx_, n * static_cast<int64_t>(sizeof(bf16)));
        const float *S0 = as_f32(src0);
        const float *S1 = as_f32(src1);
        bf16 *T0 = static_cast<bf16 *>(comm_tx_[0].p); // local rounded
        bf16 *T1 = static_cast<bf16 *>(comm_tx_[1].p);
        const bf16 *P0 = static_cast<const bf16 *>(comm_[0].p); // peer rounded
        const bf16 *P1 = static_cast<const bf16 *>(comm_[1].p);
        bf16 *D0 = as_bf16m(dst0);
        bf16 *D1 = as_bf16m(dst1);

        qs_[0].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { T0[i[0]] = bf16(S0[i[0]]); });
        qs_[1].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { T1[i[0]] = bf16(S1[i[0]]); });

        auto b0 = qs_[0].ext_oneapi_submit_barrier();
        auto b1 = qs_[1].ext_oneapi_submit_barrier();
        auto c0 = qs_[0].submit([&](sycl::handler &h) {
            h.depends_on(b1);
            h.memcpy(comm_[0].p, T1, static_cast<size_t>(n) * sizeof(bf16));
        });
        auto c1 = qs_[1].submit([&](sycl::handler &h) {
            h.depends_on(b0);
            h.memcpy(comm_[1].p, T0, static_cast<size_t>(n) * sizeof(bf16));
        });
        qs_[0].ext_oneapi_submit_barrier({c1}); // q0 must not rewrite T0 early
        qs_[1].ext_oneapi_submit_barrier({c0});

        // Same expression on both cards: rounded-dev0 + rounded-dev1.
        qs_[0].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            D0[i[0]] = bf16(static_cast<float>(T0[i[0]]) + static_cast<float>(P0[i[0]]));
        });
        qs_[1].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            D1[i[0]] = bf16(static_cast<float>(P1[i[0]]) + static_cast<float>(T1[i[0]]));
        });
    }

    // ORACLE_GPU_ALLREDUCE, read once; the modes are described in
    // allreduce_round_pair.
    enum class AllreduceMode
    {
        Full,
        Scatter,
        Bf16
    };
    static AllreduceMode allreduce_mode()
    {
        static const AllreduceMode mode = [] {
            const char *e = std::getenv("ORACLE_GPU_ALLREDUCE");
            if (e == nullptr || *e == '\0')
            {
                return AllreduceMode::Full;
            }
            const std::string s(e);
            if (s == "full")
            {
                return AllreduceMode::Full;
            }
            if (s == "scatter")
            {
                std::fprintf(stderr, "[gpu] ORACLE_GPU_ALLREDUCE=scatter is experimental (one "
                                     "unexplained 27B GT reset)\n");
                return AllreduceMode::Scatter;
            }
            if (s == "bf16")
            {
                return AllreduceMode::Bf16;
            }
            std::fprintf(stderr, "[gpu] ORACLE_GPU_ALLREDUCE=%s unknown (full|scatter|bf16); using full\n", e);
            return AllreduceMode::Full;
        }();
        return mode;
    }

    bool allreduce_split() const override
    {
        return gpus() == 2 && allreduce_mode() == AllreduceMode::Full;
    }

    void allreduce_round_pair(const Buf &src0, const Buf &src1, const Buf &dst0, const Buf &dst1,
                              int64_t n) override
    {
        if (gpus() != 2)
        {
            throw std::runtime_error("allreduce_round_pair requires 2 GPUs");
        }
        if (n < 1)
        {
            return;
        }
        // The exchange is a copy-engine D2D pull into local scratch, fused
        // with the bf16 round. It is NOT possible to do better by having the
        // kernel read the peer's partial directly, and the reason is worth
        // recording carefully because a first pass here got it wrong twice.
        //
        // Reading peer USM from a kernel is legal on this box: one
        // sycl::context spans both devices and peer access is enabled before it
        // is created. ONE-WAY peer reads are correct and fast -- verified from
        // 64 KiB to 512 MiB with no device loss, and a float4-wide peer read
        // saturates the link at 27.9 GB/s, matching the copy engine, so folding
        // the add into the stream beats pull-then-add by 1.33x on paper.
        //
        // But an all-reduce needs BOTH cards reading each other AT THE SAME
        // TIME, and that takes the device out. A standalone reproducer -- two
        // barriers, two kernels, each card reading the other's buffer
        // concurrently, no shared mutable state -- raises DEVICE_LOST at
        // 0.16 MiB. It is not a missing synchronization; there is nothing left
        // to synchronize. So the staging pull is not a workaround for a stale
        // driver bug, it is the only shape that works, and the earlier comment
        // in this file that forbade peer dereferences was right even though the
        // symptoms it cited (silent zeros at ~400 KB, DEVICE_LOST at 256 MB)
        // describe the one-way case, which is fine.
        //
        // ORACLE_GPU_ALLREDUCE=scatter (opt-in) gives large collectives
        // (prefill chunks) a reduce-scatter plus a bf16 all-gather: each card
        // reduces half the elements in f32 and rounds them, then pulls back
        // the other half. 3n bytes per direction instead of 4n and half the
        // device-memory traffic, bitwise identical to the full-width exchange
        // (same operands, same single rounding); decode-sized collectives (<
        // 1 MiB) keep the single full-width exchange, whose latency the
        // second exchange would outweigh. 27B pp2048 +7.7%.
        //
        // It is not the default because a 27B run still hung once (GuC job
        // timeout, GT reset) after the deterministic trigger below was fixed.
        // That trigger: the gather pulled each card's reduced half straight
        // out of the peer's OUTPUT buffer while that card's own gather copy was
        // writing the other half of the same buffer -- one allocation read by
        // one card and written by the other at the same time -- which hung
        // every 27B pp2048 and 0.8B at --chunk 5120. The reduced half now also
        // goes to a send region of comm_, and the gather reads only that.
        // =full pins the default; =bf16 selects the bf16-partial exchange (not
        // bitwise; opt-in).
        const AllreduceMode mode = allreduce_mode();
        if (mode == AllreduceMode::Bf16)
        {
            allreduce_round_pair_bf16(src0, src1, dst0, dst1, n);
            return;
        }
        constexpr int64_t kScatterMin = int64_t{1} << 18; // f32 elements (1 MiB)
        const bool full_width = mode == AllreduceMode::Full || n < kScatterMin;
        const int64_t split = n / 2;
        const int64_t lo0 = 0;
        const int64_t hi0 = full_width ? n : split;
        const int64_t lo1 = full_width ? 0 : split;
        const int64_t hi1 = n;
        const int64_t cnt0 = hi0 - lo0;
        const int64_t cnt1 = hi1 - lo1;
        const int64_t cmax = std::max(cnt0, cnt1);
        // scatter: comm_[d] = [peer f32 partial for d's range | d's reduced
        // bf16 half, sent to the peer]. The gather reads the peer's send
        // region, never its output buffer, so no allocation is read by one
        // device while the other device writes it. Sized 4n in every mode --
        // the scatter layout needs only 6*ceil(n/2) <= 4n bytes -- so the
        // request grows with n and prewarm's widest chunk covers every later
        // collective (a size that drops at the scatter threshold would let a
        // short final chunk allocate after the seal).
        ensure_comm(n * static_cast<int64_t>(sizeof(float)));

        const float *S0 = as_f32(src0);
        const float *S1 = as_f32(src1);
        bf16 *D0 = as_bf16m(dst0);
        bf16 *D1 = as_bf16m(dst1);

        const float *C0 = static_cast<const float *>(comm_[0].p);
        const float *C1 = static_cast<const float *>(comm_[1].p);
        bf16 *R0 = reinterpret_cast<bf16 *>(static_cast<float *>(comm_[0].p) + cmax);
        bf16 *R1 = reinterpret_cast<bf16 *>(static_cast<float *>(comm_[1].p) + cmax);
        const bool send = !full_width;

        // scatter: each card pulls the peer partials over its own range
        auto b0 = qs_[0].ext_oneapi_submit_barrier();
        auto b1 = qs_[1].ext_oneapi_submit_barrier();
        auto c0 = qs_[0].submit([&](sycl::handler &h) {
            h.depends_on(b1);
            h.memcpy(comm_[0].p, S1 + lo0, static_cast<size_t>(cnt0) * sizeof(float));
        });
        auto c1 = qs_[1].submit([&](sycl::handler &h) {
            h.depends_on(b0);
            h.memcpy(comm_[1].p, S0 + lo1, static_cast<size_t>(cnt1) * sizeof(float));
        });
        qs_[0].ext_oneapi_submit_barrier({c1}); // q0 must not clobber src0 early
        qs_[1].ext_oneapi_submit_barrier({c0}); // q1 must not clobber src1 early

        // fused add + round. Operand order matches the unfused two-call form:
        // dev0 local+peer, dev1 peer+local (IEEE addition commutes bitwise).
        qs_[0].parallel_for(sycl::range<1>(cnt0), [=](sycl::id<1> i) {
            const int64_t j = lo0 + static_cast<int64_t>(i[0]);
            const bf16 r(S0[j] + C0[i[0]]);
            D0[j] = r;
            if (send)
            {
                R0[i[0]] = r;
            }
        });
        qs_[1].parallel_for(sycl::range<1>(cnt1), [=](sycl::id<1> i) {
            const int64_t j = lo1 + static_cast<int64_t>(i[0]);
            const bf16 r(C1[i[0]] + S1[j]);
            D1[j] = r;
            if (send)
            {
                R1[i[0]] = r;
            }
        });
        if (full_width)
        {
            return; // both cards already hold every element
        }

        // gather: each card pulls back the bf16 half the other one reduced
        auto e0 = qs_[0].ext_oneapi_submit_barrier();
        auto e1 = qs_[1].ext_oneapi_submit_barrier();
        auto g0 = qs_[0].submit([&](sycl::handler &h) {
            h.depends_on(e1);
            h.memcpy(D0 + lo1, R1, static_cast<size_t>(cnt1) * sizeof(bf16));
        });
        auto g1 = qs_[1].submit([&](sycl::handler &h) {
            h.depends_on(e0);
            h.memcpy(D1 + lo0, R0, static_cast<size_t>(cnt0) * sizeof(bf16));
        });
        qs_[0].ext_oneapi_submit_barrier({g1}); // q0 must not rewrite R0 early
        qs_[1].ext_oneapi_submit_barrier({g0});
    }

    // Split full-width exchange (see Backend::allreduce_round_begin). The
    // pulls go on per-card copy queues, so the compute queues are free to run
    // the other microbatch while the link transfers. Ordering, all on events:
    // each pull waits for BOTH compute queues to reach begin (the peer's
    // partial is written; this card's staging range, read by the previous
    // end's add, is free), and end makes BOTH compute queues wait for BOTH
    // pulls (this card's staging is filled; the peer has finished reading this
    // card's partial, which the next phase rewrites).
    void allreduce_round_begin(int slot, const Buf &src0, const Buf &src1, int64_t off, int64_t n) override
    {
        if (!allreduce_split() || slot < 0 || slot > 1)
        {
            throw std::runtime_error("allreduce_round_begin: needs two GPUs, the full exchange, slot 0 or 1");
        }
        if (n < 1)
        {
            return;
        }
        // The staging must already cover the range: growing it here would
        // free it under the other slot's pull, which is still in flight.
        const int64_t bytes = (off + n) * static_cast<int64_t>(sizeof(float));
        if (comm_.size() < 2 || comm_[0].bytes < bytes || comm_[1].bytes < bytes)
        {
            throw std::runtime_error("allreduce_round_begin: staging not reserved (run allreduce_round_pair over "
                                     "the whole chunk first)");
        }
        if (cq_.empty())
        {
            for (const sycl::device &d : devs_)
            {
                cq_.emplace_back(ctx_, d, sycl::property::queue::in_order());
            }
        }
        const float *S0 = as_f32(src0) + off;
        const float *S1 = as_f32(src1) + off;
        float *C0 = static_cast<float *>(comm_[0].p) + off;
        float *C1 = static_cast<float *>(comm_[1].p) + off;
        const sycl::event e0 = qs_[0].ext_oneapi_submit_barrier();
        const sycl::event e1 = qs_[1].ext_oneapi_submit_barrier();
        pulls_[slot][0] = cq_[0].submit([&](sycl::handler &h) {
            h.depends_on({e0, e1});
            h.memcpy(C0, S1, static_cast<size_t>(n) * sizeof(float));
        });
        pulls_[slot][1] = cq_[1].submit([&](sycl::handler &h) {
            h.depends_on({e0, e1});
            h.memcpy(C1, S0, static_cast<size_t>(n) * sizeof(float));
        });
    }

    void allreduce_round_end(int slot, const Buf &src0, const Buf &src1, const Buf &dst0, const Buf &dst1,
                             int64_t off, int64_t n) override
    {
        if (gpus() != 2 || slot < 0 || slot > 1)
        {
            throw std::runtime_error("allreduce_round_end: two GPUs, slot 0 or 1");
        }
        if (n < 1)
        {
            return;
        }
        const std::vector<sycl::event> pulls{pulls_[slot][0], pulls_[slot][1]};
        qs_[0].ext_oneapi_submit_barrier(pulls);
        qs_[1].ext_oneapi_submit_barrier(pulls);
        const float *S0 = as_f32(src0) + off;
        const float *S1 = as_f32(src1) + off;
        const float *C0 = static_cast<const float *>(comm_[0].p) + off;
        const float *C1 = static_cast<const float *>(comm_[1].p) + off;
        bf16 *D0 = as_bf16m(dst0) + off;
        bf16 *D1 = as_bf16m(dst1) + off;
        // allreduce_round_pair's operand order: dev0 local + peer, dev1 peer + local.
        qs_[0].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { D0[i[0]] = bf16(S0[i[0]] + C0[i[0]]); });
        qs_[1].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { D1[i[0]] = bf16(C1[i[0]] + S1[i[0]]); });
    }

    void round_to_bf16(int dev, const Buf &f32_in, const Buf &bf16_out, int64_t n) override
    {
        const float *X = as_f32(f32_in);
        bf16 *Y = as_bf16m(bf16_out);
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { Y[i[0]] = bf16(X[i[0]]); });
    }

    void widen_bf16(int dev, const Buf &bf16_in, const Buf &f32_out,
                    int64_t n) override
    {
        const bf16 *X = as_bf16(bf16_in);
        float *Y = as_f32m(f32_out);
        qs_[dev].parallel_for(
            sycl::range<1>(n),
            [=](sycl::id<1> i) { Y[i[0]] = static_cast<float>(X[i[0]]); });
    }

    // ---- f64 ops ----

    void matmul_f64w(int dev, const Buf &x, const Buf &w_bf16, double wscale, const Buf &y, int64_t T, int64_t D,
                     int64_t O) override
    {
        const bf16 *X = as_bf16(x);
        const bf16 *Wb = as_bf16(w_bf16);
        double *Y = static_cast<double *>(y.p);
        const int64_t outs = T * O;
        const int64_t per_wg = kWG / kSG;
        const int64_t wgs = (outs + per_wg - 1) / per_wg;
        qs_[dev].parallel_for(sycl::nd_range<1>(wgs * kWG, kWG),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                  auto sg = it.get_sub_group();
                                  const int64_t oi = it.get_group(0) * per_wg + sg.get_group_id()[0];
                                  if (oi >= outs)
                                  {
                                      return;
                                  }
                                  const int64_t t = oi / O, o = oi % O;
                                  const bf16 *xr = X + t * D;
                                  const bf16 *wr = Wb + o * D;
                                  double acc = 0.0;
                                  for (int64_t d = sg.get_local_id()[0]; d < D; d += kSG)
                                  {
                                      acc = sycl::fma(static_cast<double>(static_cast<float>(xr[d])),
                                                      static_cast<double>(static_cast<float>(wr[d])) * wscale, acc);
                                  }
                                  acc = sg_sum(sg, acc);
                                  if (sg.get_local_id()[0] == 0)
                                  {
                                      Y[oi] = acc;
                                  }
                              });
    }

    void rmsnorm_f64(int dev, const Buf &x, const Buf &scale, const Buf &y, int64_t rows, int64_t dim,
                     double eps) override
    {
        const double *X = static_cast<const double *>(x.p);
        double *Y = static_cast<double *>(y.p);
        const double *S = scale ? static_cast<const double *>(scale.p) : nullptr;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<double, 1> slm(kWG, h);
            h.parallel_for(sycl::nd_range<1>(rows * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int64_t r = it.get_group(0);
                const int tid = static_cast<int>(it.get_local_id(0));
                const double *xr = X + r * dim;
                double s = 0.0;
                for (int64_t i = tid; i < dim; i += kWG)
                {
                    s = sycl::fma(xr[i], xr[i], s);
                }
                slm[tid] = s;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                {
                    if (tid < off)
                    {
                        slm[tid] += slm[tid + off];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const double rn = 1.0 / sycl::sqrt(slm[0] / static_cast<double>(dim) + eps);
                double *yr = Y + r * dim;
                for (int64_t i = tid; i < dim; i += kWG)
                {
                    const double v = xr[i] * rn;
                    yr[i] = S ? v * S[i] : v;
                }
            });
        });
    }

    void matmul_geglu_ple(int dev, const Buf &x, const Buf &w, const Buf &ple_f64, const Buf &y, int64_t T, int64_t D,
                          int64_t P, int64_t row_stride, int64_t off) override
    {
        const bf16 *X = as_bf16(x);
        const bf16 *W = as_bf16(w);
        const double *PL = static_cast<const double *>(ple_f64.p);
        bf16 *Y = as_bf16m(y);
        const int64_t outs = T * P;
        const int64_t per_wg = kWG / kSG;
        const int64_t wgs = (outs + per_wg - 1) / per_wg;
        qs_[dev].parallel_for(sycl::nd_range<1>(wgs * kWG, kWG),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                  auto sg = it.get_sub_group();
                                  const int64_t oi = it.get_group(0) * per_wg + sg.get_group_id()[0];
                                  if (oi >= outs)
                                  {
                                      return;
                                  }
                                  const int64_t t = oi / P, o = oi % P;
                                  const bf16 *xr = X + t * D;
                                  const bf16 *wr = W + o * D;
                                  float acc = 0.0f; // EXACT matmul-GEMV accumulation
                                  for (int64_t d = sg.get_local_id()[0]; d < D; d += kSG)
                                  {
                                      acc = sycl::fma(static_cast<float>(xr[d]), static_cast<float>(wr[d]), acc);
                                  }
                                  acc = sg_sum(sg, acc);
                                  if (sg.get_local_id()[0] != 0)
                                  {
                                      return;
                                  }
                                  const float v = static_cast<float>(bf16(acc)); // matmul's bf16 store
                                  const float pl = static_cast<float>(PL[t * row_stride + off + o]);
                                  Y[t * P + o] = bf16(gelu_f32(v) * pl); // geglu_ple's exact epilogue
                              });
    }

    void norm_add(int dev, const Buf &x_bf16, const Buf &scale, const Buf &xn_bf16, int64_t rows, int64_t D,
                  float eps) override
    {
        const bf16 *X = as_bf16(x_bf16);
        const float *S = as_f32(scale);
        bf16 *Xn = as_bf16m(xn_bf16);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(kWG, h);
            h.parallel_for(sycl::nd_range<1>(rows * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int64_t r = it.get_group(0);
                const int tid = static_cast<int>(it.get_local_id(0));
                const bf16 *xr = X + r * D;
                bf16 *xnr = Xn + r * D;
                float s2 = 0.0f;
                for (int64_t i = tid; i < D; i += kWG)
                {
                    const float v = static_cast<float>(xr[i]);
                    s2 = sycl::fma(v, v, s2);
                }
                slm[tid] = s2;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                {
                    if (tid < off)
                    {
                        slm[tid] += slm[tid + off];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const float rn = cr_rn_f32(cr_div_f32(slm[0], static_cast<float>(D)) + eps);
                for (int64_t i = tid; i < D; i += kWG)
                {
                    const bf16 n = bf16(static_cast<float>(xr[i]) * rn * S[i]);
                    xnr[i] = bf16(static_cast<float>(n) + static_cast<float>(xnr[i]));
                }
            });
        });
    }

    void ple_combine(int dev, const int32_t *ids_host, int64_t T, const Buf &table, const Buf &x, int64_t NLP,
                     double sqrt_p, double rsqrt2) override
    {
        ensure_ids(dev, T);
        qs_[dev].memcpy(ids_[dev].p, ids_host, static_cast<size_t>(T) * sizeof(int32_t)).wait();
        const int32_t *Ids = static_cast<const int32_t *>(ids_[dev].p);
        const bf16 *Tab = as_bf16(table);
        double *X = static_cast<double *>(x.p);
        qs_[dev].parallel_for(sycl::range<1>(T * NLP), [=](sycl::id<1> gid) {
            const int64_t t = gid[0] / NLP, j = gid[0] % NLP;
            int64_t v = Ids[t];
            if (v < 0)
            {
                v = 0; // reference clamps out-of-range to row 0
            }
            const double y = static_cast<double>(static_cast<float>(Tab[v * NLP + j])) * sqrt_p;
            X[t * NLP + j] = (X[t * NLP + j] + y) * rsqrt2;
        });
    }

    void geglu_ple(int dev, const Buf &gate, const Buf &ple_f64, int64_t T, int64_t P, int64_t row_stride,
                   int64_t off) override
    {
        bf16 *G = as_bf16m(gate);
        const double *PL = static_cast<const double *>(ple_f64.p);
        qs_[dev].parallel_for(sycl::range<1>(T * P), [=](sycl::id<1> gid) {
            const int64_t t = gid[0] / P, p = gid[0] % P;
            const float pl = static_cast<float>(PL[t * row_stride + off + p]);
            G[gid[0]] = bf16(gelu_f32(static_cast<float>(G[gid[0]])) * pl);
        });
    }

    void router_f64(int dev, const Buf &h1, const Buf &rscale_f64, const Buf &rw, const Buf &logits_f32, int64_t T,
                    int64_t D, int64_t E, double rsqrtD, double eps) override
    {
        const bf16 *H = as_bf16(h1);
        const double *RS = static_cast<const double *>(rscale_f64.p);
        const bf16 *RW = as_bf16(rw);
        float *L = as_f32m(logits_f32);
        // Two kernels. The original fused ONE work-group per token (rms + rin in
        // SLM + all E dots) — at decode T==1 that is a single Xe core doing 128
        // f64 dots while the rest idle: measured ~10.9ms/token on 26B (43% of
        // the token; SKIP_ROUTER probe, 2026-07-14). Split: (1) rms+scale chain
        // -> rin in GLOBAL f64 scratch, T work-groups, the identical fixed tree;
        // (2) one subgroup per (t, e) dot over the whole GPU — the identical
        // lane-striding and subgroup tree the fused kernel used per expert, so
        // the logits are BITWISE unchanged (unit-gated vs a host predictor).
        if (rin_scratch_.size() < devs_.size())
        {
            rin_scratch_.resize(devs_.size());
        }
        ensure_bytes(dev, rin_scratch_[static_cast<size_t>(dev)], T * D * 8);
        double *RIN = static_cast<double *>(rin_scratch_[static_cast<size_t>(dev)].p);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<double, 1> red(kWG, h);
            h.parallel_for(sycl::nd_range<1>(T * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int64_t t = it.get_group(0);
                const int tid = static_cast<int>(it.get_local_id(0));
                const bf16 *hr = H + t * D;
                double s = 0.0;
                for (int64_t i = tid; i < D; i += kWG)
                {
                    const double v = static_cast<double>(static_cast<float>(hr[i]));
                    s = sycl::fma(v, v, s);
                }
                red[tid] = s;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                {
                    if (tid < off)
                    {
                        red[tid] += red[tid + off];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const double rn = 1.0 / sycl::sqrt(red[0] / static_cast<double>(D) + eps);
                double *rr = RIN + t * D;
                for (int64_t i = tid; i < D; i += kWG)
                {
                    const double v = static_cast<double>(static_cast<float>(hr[i]));
                    rr[i] = ((v * rn) * rsqrtD) * RS[i];
                }
            });
        });
        const int64_t per_wg = kWG / kSG;
        const int64_t outs = T * E;
        const int64_t wgs = (outs + per_wg - 1) / per_wg;
        qs_[dev].parallel_for(sycl::nd_range<1>(wgs * kWG, kWG),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                  auto sg = it.get_sub_group();
                                  const int64_t oi = it.get_group(0) * per_wg + sg.get_group_id()[0];
                                  if (oi >= outs)
                                  {
                                      return;
                                  }
                                  const int64_t t = oi / E, e = oi % E;
                                  const double *rr = RIN + t * D;
                                  const bf16 *wr = RW + e * D;
                                  double acc = 0.0;
                                  for (int64_t d = sg.get_local_id()[0]; d < D; d += kSG)
                                  {
                                      acc = sycl::fma(rr[d], static_cast<double>(static_cast<float>(wr[d])), acc);
                                  }
                                  acc = sg_sum(sg, acc);
                                  if (sg.get_local_id()[0] == 0)
                                  {
                                      L[t * E + e] = static_cast<float>(acc);
                                  }
                              });
    }

    void gather_rows(int dev, const Buf &src, const Buf &idx_i32, const Buf &dst, int64_t M, int64_t D) override
    {
        const bf16 *S = as_bf16(src);
        const int32_t *I = static_cast<const int32_t *>(idx_i32.p);
        bf16 *Y = as_bf16m(dst);
        qs_[dev].parallel_for(sycl::range<1>(M * D), [=](sycl::id<1> gid) {
            const int64_t m = gid[0] / D, d = gid[0] % D;
            Y[m * D + d] = S[static_cast<int64_t>(I[m]) * D + d];
        });
    }

    void geglu_f32(int dev, const Buf &gate, const Buf &up, const Buf &out, int64_t n) override
    {
        const float *G = as_f32(gate);
        const float *U = as_f32(up);
        bf16 *O = as_bf16m(out);
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { O[i[0]] = bf16(gelu_f32(G[i[0]]) * U[i[0]]); });
    }

    void swiglu_f32(int dev, const Buf &gate, const Buf &up, const Buf &out, int64_t n) override
    {
        const float *G = as_f32(gate);
        const float *U = as_f32(up);
        bf16 *O = as_bf16m(out);
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const bf16 x(G[i[0]]);
            const bf16 upv(U[i[0]]);
            const float xf = static_cast<float>(x);
            const bf16 silu(xf / (1.0f + sycl::exp(-xf)));
            O[i[0]] =
                bf16(static_cast<float>(silu) * static_cast<float>(upv));
        });
    }

    void scatter_fma_f64(int dev, const Buf &src_f32, const Buf &idx_i32, const Buf &wk_f64, double pes,
                         const Buf &dst_f64, int64_t M, int64_t D) override
    {
        const float *S = as_f32(src_f32);
        const int32_t *I = static_cast<const int32_t *>(idx_i32.p);
        const double *WK = static_cast<const double *>(wk_f64.p);
        double *Y = static_cast<double *>(dst_f64.p);
        qs_[dev].parallel_for(sycl::range<1>(M * D), [=](sycl::id<1> gid) {
            const int64_t m = gid[0] / D, d = gid[0] % D;
            const double eo = static_cast<double>(S[m * D + d]) * pes;
            double *yp = Y + static_cast<int64_t>(I[m]) * D + d;
            *yp = sycl::fma(WK[m], eo, *yp);
        });
    }

    void fill_f64(int dev, const Buf &b, int64_t n, double v) override
    {
        double *P = static_cast<double *>(b.p);
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { P[i[0]] = v; });
    }

    // One work-group per token. Parallel phases only where the host algorithm
    // is order-free (exp per element; max is exact fmax); the ORDER-BEARING
    // f32 sums (softmax denom ascending e, renorm ascending chosen) and the
    // top-K pick run serially on thread 0, mirroring the host loops verbatim.
    void moe_select(int dev, const Buf &logits_f32, const Buf &sel, int64_t T, int64_t E, int K) override
    {
        if (expf_nofma_)
        {
            moe_select_impl<false>(dev, logits_f32, sel, T, E, K);
        }
        else
        {
            moe_select_impl<true>(dev, logits_f32, sel, T, E, K);
        }
    }

    // GATE-ONLY: y[i] = the moe_select exp (glibc-expf device port, the
    // variant moe_select actually uses) of x[i]; gpu_tests sweeps it against
    // host libm expf for bit-identity.
    void expf_test(int dev, const Buf &x_f32, const Buf &y_f32, int64_t n) override
    {
        const float *X = as_f32(x_f32);
        float *Y = as_f32m(y_f32);
        if (expf_nofma_)
        {
            qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { Y[i[0]] = expf_glibc<false>(X[i[0]]); });
        }
        else
        {
            qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { Y[i[0]] = expf_glibc<true>(X[i[0]]); });
        }
    }

    template <bool kFma>
    void moe_select_impl(int dev, const Buf &logits_f32, const Buf &sel, int64_t T, int64_t E, int K)
    {
        if (K > 16)
        {
            throw std::runtime_error("moe_select: K > 16");
        }
        const float *L = as_f32(logits_f32);
        char *SEL = static_cast<char *>(sel.p);
        const int64_t rec = static_cast<int64_t>(K) * 16; // bytes per token record
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> probs(E, h);
            sycl::local_accessor<uint8_t, 1> taken(E, h);
            sycl::local_accessor<float, 1> red(kWG, h);
            sycl::local_accessor<float, 1> cand_p(kWG, h);
            sycl::local_accessor<int, 1> cand_i(kWG, h);
            h.parallel_for(sycl::nd_range<1>(T * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int64_t t = it.get_group(0);
                const int tid = static_cast<int>(it.get_local_id(0));
                const float *lr = L + t * E;
                // max: fmax is exact -> any reduction shape matches the host loop.
                float m = -3.4e38f;
                for (int64_t e = tid; e < E; e += kWG)
                {
                    m = sycl::fmax(m, lr[e]);
                }
                red[tid] = m;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                {
                    if (tid < off)
                    {
                        red[tid] = sycl::fmax(red[tid], red[tid + off]);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const float mx = red[0];
                // exp per element (order-free); glibc-expf port = BIT-identical to
                // the host libm exp the twin/oracle selection uses.
                for (int64_t e = tid; e < E; e += kWG)
                {
                    probs[e] = expf_glibc<kFma>(lr[e] - mx);
                    taken[e] = 0;
                }
                it.barrier(sycl::access::fence_space::local_space);
                // Serial ORDER-BEARING denom on thread 0 (ascending-e f32 chain, the
                // reference's summation order), then the divides in parallel
                // (elementwise, cr_div_f32 keeps them correctly rounded).
                if (tid == 0)
                {
                    float denom = 0.0f;
                    for (int64_t e = 0; e < E; ++e)
                    {
                        denom += probs[e];
                    }
                    red[0] = denom;
                }
                it.barrier(sycl::access::fence_space::local_space);
                {
                    const float denom = red[0];
                    for (int64_t e = tid; e < E; e += kWG)
                    {
                        probs[e] = cr_div_f32(probs[e], denom);
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                // top-K = selection-sort prefix of the (prob desc, index asc) order.
                // Parallelized as K rounds of a deterministic max-tree over the total
                // order (prob, -index) — identical picks to the serial scan (the
                // serial version cost ~1.3K dependent ops on one thread; measured as
                // part of the 43%-of-token router+select chain, 2026-07-14).
                double *wk = reinterpret_cast<double *>(SEL + t * rec);
                int32_t *idx = reinterpret_cast<int32_t *>(SEL + t * rec + K * 8);
                int32_t *ranked = idx + K;
                for (int k = 0; k < K; ++k)
                {
                    float bp = -3.4e38f;
                    int bi = -1;
                    for (int64_t e = tid; e < E; e += kWG)
                    {
                        if (!taken[e] && (bi < 0 || probs[e] > bp || (probs[e] == bp && e < bi)))
                        {
                            bp = probs[e];
                            bi = static_cast<int>(e);
                        }
                    }
                    cand_p[tid] = bp;
                    cand_i[tid] = bi;
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int off = kWG / 2; off > 0; off >>= 1)
                    {
                        if (tid < off)
                        {
                            const float op = cand_p[tid + off];
                            const int oi = cand_i[tid + off];
                            if (oi >= 0 &&
                                (cand_i[tid] < 0 || op > cand_p[tid] || (op == cand_p[tid] && oi < cand_i[tid])))
                            {
                                cand_p[tid] = op;
                                cand_i[tid] = oi;
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    if (tid == 0)
                    {
                        ranked[k] = cand_i[0];
                        taken[cand_i[0]] = 1;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                if (tid == 0)
                {
                    int asc[16]; // chosen ascending (host sorts `chosen`)
                    for (int k = 0; k < K; ++k)
                    {
                        asc[k] = ranked[k];
                    }
                    for (int a = 1; a < K; ++a)
                    { // insertion sort, K <= 16
                        const int v = asc[a];
                        int b = a - 1;
                        for (; b >= 0 && asc[b] > v; --b)
                        {
                            asc[b + 1] = asc[b];
                        }
                        asc[b + 1] = v;
                    }
                    float renorm = 0.0f; // host order: ascending-chosen f32 chain
                    for (int k = 0; k < K; ++k)
                    {
                        renorm += probs[asc[k]];
                    }
                    if (!(renorm > 0.0f))
                    {
                        renorm = 1.0f;
                    }
                    for (int k = 0; k < K; ++k)
                    {
                        idx[k] = asc[k];
                        wk[k] = static_cast<double>(cr_div_f32(probs[asc[k]], renorm));
                    }
                }
            });
        });
    }

    void copy_d2d_after(const Buf &src, const Buf &dst, int64_t n) override
    {
        // Barrier-event on the producer queue; the consumer-side copy depends on
        // it. Copy runs on the DESTINATION queue (copy-engine pull, the reliable
        // direction on this driver), ordered against later dst-device kernels by
        // its in-order queue. The trailing barrier keeps the producer queue from
        // OVERWRITING src before the pull lands (same clobber guard as the
        // allreduce) — src buffers are typically reused every layer.
        const int sq = src.dev < 0 ? 0 : src.dev;
        auto done = qs_[sq].ext_oneapi_submit_barrier();
        auto cp = qs_[dst.dev < 0 ? 0 : dst.dev].submit([&](sycl::handler &h) {
            h.depends_on(done);
            h.memcpy(dst.p, src.p, static_cast<size_t>(n));
        });
        qs_[sq].ext_oneapi_submit_barrier({cp});
    }

    void moe_gemv_batch(int dev, const Buf &x_bf16, const Buf &w_bf16, const Buf &sel, int K, int64_t e_lo, int64_t Es,
                        int64_t stride_e, int64_t off_e, int64_t x_stride_k, const Buf &y_f32, int64_t D,
                        int64_t O) override
    {
        const bf16 *X = as_bf16(x_bf16);
        const bf16 *W = as_bf16(w_bf16);
        const int32_t *Idx =
            reinterpret_cast<const int32_t *>(static_cast<const char *>(sel.p) + static_cast<int64_t>(K) * 8);
        float *Y = as_f32m(y_f32);
        const int64_t outs = static_cast<int64_t>(K) * O;
        const int64_t per_wg = kWG / kSG;
        const int64_t wgs = (outs + per_wg - 1) / per_wg;
        qs_[dev].parallel_for(sycl::nd_range<1>(wgs * kWG, kWG),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                  auto sg = it.get_sub_group();
                                  const int64_t oi = it.get_group(0) * per_wg + sg.get_group_id()[0];
                                  if (oi >= outs)
                                  {
                                      return;
                                  }
                                  const int64_t k = oi / O, o = oi % O;
                                  const int64_t el = static_cast<int64_t>(Idx[k]) - e_lo;
                                  if (el < 0 || el >= Es)
                                  {
                                      return; // not this card's expert
                                  }
                                  const bf16 *xr = X + k * x_stride_k;
                                  const bf16 *wr = W + el * stride_e + off_e + o * D;
                                  float acc = 0.0f; // EXACT matmul-GEMV accumulation (lane stride, tree)
                                  for (int64_t d = sg.get_local_id()[0]; d < D; d += kSG)
                                  {
                                      acc = sycl::fma(static_cast<float>(xr[d]), static_cast<float>(wr[d]), acc);
                                  }
                                  acc = sg_sum(sg, acc);
                                  if (sg.get_local_id()[0] == 0)
                                  {
                                      Y[k * O + o] = acc;
                                  }
                              });
    }

    void geglu_moe(int dev, const Buf &y_f32, const Buf &gb_bf16, int K, int64_t EH) override
    {
        const float *Y = as_f32(y_f32);
        bf16 *O = as_bf16m(gb_bf16);
        qs_[dev].parallel_for(sycl::range<1>(static_cast<size_t>(K) * EH), [=](sycl::id<1> i) {
            const int64_t k = static_cast<int64_t>(i[0]) / EH, j = static_cast<int64_t>(i[0]) % EH;
            O[i[0]] = bf16(gelu_f32(Y[k * 2 * EH + j]) * Y[k * 2 * EH + EH + j]);
        });
    }

    void swiglu_moe(int dev, const Buf &y_f32, const Buf &gb_bf16, int K,
                    int64_t EH) override
    {
        const float *Y = as_f32(y_f32);
        bf16 *O = as_bf16m(gb_bf16);
        qs_[dev].parallel_for(sycl::range<1>(static_cast<size_t>(K) * EH),
                              [=](sycl::id<1> i) {
                                  const int64_t k = static_cast<int64_t>(i[0]) / EH;
                                  const int64_t j = static_cast<int64_t>(i[0]) % EH;
                                  const bf16 x(Y[k * 2 * EH + j]);
                                  const bf16 up(
                                      Y[k * 2 * EH + EH + j]);
                                  const float xf = static_cast<float>(x);
                                  const bf16 silu(
                                      xf / (1.0f + sycl::exp(-xf)));
                                  O[i[0]] =
                                      bf16(static_cast<float>(silu) *
                                           static_cast<float>(up));
                              });
    }

    void qwen_moe_scatter_f32(
        int dev, const Buf &src_f32, const Buf &idx_i32,
        const Buf &wk_f64, const Buf &dst_f32, int64_t M,
        int64_t D) override
    {
        const float *S = as_f32(src_f32);
        const int32_t *I = static_cast<const int32_t *>(idx_i32.p);
        const double *W = static_cast<const double *>(wk_f64.p);
        float *Y = as_f32m(dst_f32);
        qs_[dev].parallel_for(
            sycl::range<1>(M * D), [=](sycl::id<1> gid) {
                const int64_t m = gid[0] / D;
                const int64_t d = gid[0] % D;
                const bf16 z(S[m * D + d]);
                const bf16 w(static_cast<float>(W[m]));
                const bf16 contribution(
                    static_cast<float>(z) * static_cast<float>(w));
                float *dst =
                    Y + static_cast<int64_t>(I[m]) * D + d;
                *dst += static_cast<float>(contribution);
            });
    }

    void qwen_moe_combine_f32(
        int dev, const Buf &src_f32, const Buf &sel, int K,
        int64_t e_lo, int64_t Es, const Buf &dst_f32,
        int64_t D) override
    {
        const float *S = as_f32(src_f32);
        const char *record = static_cast<const char *>(sel.p);
        const double *W = reinterpret_cast<const double *>(record);
        const int32_t *I = reinterpret_cast<const int32_t *>(
            record + static_cast<int64_t>(K) * 8);
        float *Y = as_f32m(dst_f32);
        qs_[dev].parallel_for(sycl::range<1>(D), [=](sycl::id<1> gid) {
            const int64_t d = gid[0];
            float acc = 0.0f;
            for (int k = 0; k < K; ++k)
            {
                const int64_t e = I[k];
                if (e < e_lo || e >= e_lo + Es)
                {
                    continue;
                }
                const bf16 z(S[static_cast<int64_t>(k) * D + d]);
                const bf16 w(static_cast<float>(W[k]));
                const bf16 contribution(
                    static_cast<float>(z) * static_cast<float>(w));
                acc += static_cast<float>(contribution);
            }
            Y[d] = acc;
        });
    }

    void gdn_conv_silu(int dev, const Buf &raw_bf16, const Buf &weight_f32,
                       const Buf &state_bf16, const Buf &out_bf16, int64_t T,
                       int64_t channels, int kernel) override
    {
        if (kernel < 1)
        {
            throw std::runtime_error("gdn_conv_silu: kernel must be positive");
        }
        const bf16 *X = as_bf16(raw_bf16);
        const float *W = as_f32(weight_f32);
        bf16 *S = as_bf16m(state_bf16); // [(kernel-1), channels]
        bf16 *O = as_bf16m(out_bf16);
        const int hist = kernel - 1;
        qs_[dev].parallel_for(sycl::range<1>(T * channels), [=](sycl::id<1> gid) {
            const int64_t t = gid[0] / channels;
            const int64_t c = gid[0] % channels;
            float acc = 0.0f;
            for (int j = 0; j < kernel; ++j)
            {
                const int64_t ti = t - hist + j;
                const float xv =
                    ti < 0 ? static_cast<float>(S[(ti + hist) * channels + c])
                           : static_cast<float>(X[ti * channels + c]);
                acc = sycl::fma(xv, W[c * kernel + j], acc);
            }
            const bf16 conv(acc);
            const float cv = static_cast<float>(conv);
            O[t * channels + c] =
                bf16(cv / (1.0f + sycl::exp(-cv)));
        });
        if (hist)
        {
            // The in-order queue makes this update start only after every
            // convolution output has finished reading the old history. One
            // work-item owns a channel so short decode calls shift history
            // without an in-place cross-work-item race.
            qs_[dev].parallel_for(sycl::range<1>(channels), [=](sycl::id<1> gid) {
                const int64_t c = gid[0];
                if (T >= hist)
                {
                    for (int h = 0; h < hist; ++h)
                    {
                        S[static_cast<int64_t>(h) * channels + c] =
                            X[(T - hist + h) * channels + c];
                    }
                }
                else
                {
                    const int keep = hist - static_cast<int>(T);
                    for (int h = 0; h < keep; ++h)
                    {
                        S[static_cast<int64_t>(h) * channels + c] =
                            S[static_cast<int64_t>(h + T) * channels + c];
                    }
                    for (int h = keep; h < hist; ++h)
                    {
                        S[static_cast<int64_t>(h) * channels + c] =
                            X[static_cast<int64_t>(h - keep) * channels + c];
                    }
                }
            });
        }
    }

    // ---- Column-parallel Gated DeltaNet scan -------------------------------
    //
    // The SLM tier below is capped at ONE work-group per value head, and no
    // amount of lane cooperation inside those work-groups lifts the cap. The
    // reason is the fused output RMSNorm: it reduces over all dv columns, so
    // every column has to sit in the same work-group. On a 27B at W=2 that is
    // 24 work-groups for the entire card.
    //
    // Splitting the norm into its own kernel removes the constraint, and then
    // one SUBGROUP can own one state column: the column lives in registers
    // (dk/kSG floats per lane), the two per-token dot products become subgroup
    // shuffle trees instead of SLM trees, and the state never moves during the
    // token loop -- it is read once at entry and written once at exit. The card
    // runs nvh * dv / kGdnCols work-groups (768 on that same 27B, 32x the SLM
    // tier) and the scan stops being the prefill bottleneck.
    //
    // Three kernels, running the fused kernel's stages in the same order:
    //   gdn_prep_qk : per (t, k-head)   l2-normalized q and k
    //   gdn_scan_cols : per (head, column)  the recurrent scan itself
    //   gdn_out_norm : per (t, v-head)  output RMSNorm, norm weight, z gate
    // Each stage keeps the element order the fused kernel used, and none of
    // them branches on T, so the three together stay chunk-invariant: T tokens
    // in one call equals one token T times, bitwise (see gdn_scan_slm below on
    // why that is a per-kernel property and not a whole-model one).
    //
    // NOTE: this tier stores the recurrent state COLUMN-major (st[d*dk + j]) so
    // a subgroup's lanes read consecutive floats. The SLM tier stores it
    // row-major. The state is opaque outside these kernels, but the tier must
    // therefore stay fixed for the lifetime of a model.
    //
    // The per-token gates (beta = sigmoid(b) rounded to bf16, decay =
    // exp(-exp(A_log) * softplus(a + dt_bias))) depend only on (t, value head),
    // so the prep kernel computes them once into Gate[2][T][nvh] -- the same
    // expressions the scan used to evaluate in every lane of every column
    // (dv * 32 times per head per token) -- and the scan just loads them.
    void gdn_prep_qk(int dev, const bf16 *QKV, const bf16 *B, const bf16 *A,
                     const float *AL, const float *DT, float *QN, float *KN,
                     float *Gate, int64_t T, int nkh, int nvh, int dk, int dv,
                     bf16 *QH = nullptr, bf16 *KH = nullptr)
    {
        const int64_t kd_all = static_cast<int64_t>(nkh) * dk;
        const int64_t vd_all = static_cast<int64_t>(nvh) * dv;
        const int repeat = nvh / nkh;
        const int wg = dk;
        const bool bf_out = QH != nullptr;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> buf(dk, h);
            sycl::local_accessor<float, 1> red(wg, h);
            h.parallel_for(
                sycl::nd_range<1>(T * static_cast<int64_t>(nkh) * wg, wg),
                [=](sycl::nd_item<1> it) {
                    const int64_t gid = it.get_group(0);
                    const int64_t t = gid / nkh;
                    const int kh = static_cast<int>(gid % nkh);
                    const int d = static_cast<int>(it.get_local_id(0));
                    const bf16 *row = QKV + t * (2 * kd_all + vd_all);
                    const float qscale =
                        1.0f / sycl::sqrt(static_cast<float>(dk));

                    if (d < repeat)
                    {
                        const int vh = kh * repeat + d;
                        const int64_t gi = t * static_cast<int64_t>(nvh) + vh;
                        const float bv = static_cast<float>(B[gi]);
                        Gate[gi] = static_cast<float>(
                            bf16(1.0f / (1.0f + sycl::exp(-bv))));
                        const float av = static_cast<float>(A[gi]) + DT[vh];
                        const float softplus =
                            av > 20.0f ? av : sycl::log(1.0f + sycl::exp(av));
                        Gate[T * static_cast<int64_t>(nvh) + gi] =
                            sycl::exp(-sycl::exp(AL[vh]) * softplus);
                    }
                    // q: sum of bf16-rounded squares, halving tree, then the
                    // bf16 normalize-and-scale the fused kernel applied.
                    const float q = static_cast<float>(row[kh * dk + d]);
                    buf[d] = q;
                    red[d] = static_cast<float>(bf16(q * q));
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int off = wg / 2; off > 0; off >>= 1)
                    {
                        if (d < off)
                        {
                            red[d] += red[d + off];
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    const bf16 qsum(red[0]);
                    const bf16 qeps(static_cast<float>(qsum) + 1.0e-6f);
                    const bf16 qrn(1.0f /
                                   sycl::sqrt(static_cast<float>(qeps)));
                    const bf16 qhat(buf[d] * static_cast<float>(qrn));
                    QN[(t * nkh + kh) * dk + d] =
                        static_cast<float>(qhat) * qscale;
                    if (bf_out)
                    {
                        QH[(t * nkh + kh) * dk + d] = qhat;
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    const float k =
                        static_cast<float>(row[kd_all + kh * dk + d]);
                    buf[d] = k;
                    red[d] = static_cast<float>(bf16(k * k));
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int off = wg / 2; off > 0; off >>= 1)
                    {
                        if (d < off)
                        {
                            red[d] += red[d + off];
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    const bf16 ksum(red[0]);
                    const bf16 keps(static_cast<float>(ksum) + 1.0e-6f);
                    const bf16 krn(1.0f /
                                   sycl::sqrt(static_cast<float>(keps)));
                    const bf16 khat(buf[d] * static_cast<float>(krn));
                    KN[(t * nkh + kh) * dk + d] = static_cast<float>(khat);
                    if (bf_out)
                    {
                        KH[(t * nkh + kh) * dk + d] = khat;
                    }
                });
        });
    }

    // RPL = dk / kSG state rows per lane, CPW columns (subgroups) per group.
    // gate_T is the row count of the Gate block the pointer is offset into
    // (its decay half starts gate_T rows in), so a call can finish rows past
    // a chunked prefix.
    template <int RPL, int CPW>
    void gdn_scan_cols(int dev, const bf16 *QKV, const float *Gate,
                       const float *QN, const float *KN, float *State,
                       float *Raw, int64_t T, int nkh, int nvh, int dk, int dv,
                       int64_t gate_T)
    {
        const int64_t kd_all = static_cast<int64_t>(nkh) * dk;
        const int64_t vd_all = static_cast<int64_t>(nvh) * dv;
        const int repeat = nvh / nkh;
        const int wg = CPW * kSG;
        const int blocks = dv / CPW;  // column blocks per value head
        const int64_t cells = static_cast<int64_t>(dk) * dv;
        qs_[dev].submit([&](sycl::handler &h) {
            h.parallel_for(
                sycl::nd_range<1>(static_cast<int64_t>(nvh) * blocks * wg, wg),
                [=](sycl::nd_item<1> it)
                    [[sycl::reqd_sub_group_size(kSG)]] {
                        const sycl::sub_group sg = it.get_sub_group();
                        const int64_t gid = it.get_group(0);
                        const int vh = static_cast<int>(gid / blocks);
                        const int blk = static_cast<int>(gid % blocks);
                        const int tid = static_cast<int>(it.get_local_id(0));
                        const int lane = tid % kSG;
                        const int d = blk * CPW + tid / kSG;
                        const int kh = vh / repeat;

                        float *st = State + static_cast<int64_t>(vh) * cells +
                                    static_cast<int64_t>(d) * dk;
                        float s[RPL];
#pragma unroll
                        for (int r = 0; r < RPL; ++r)
                        {
                            s[r] = st[r * kSG + lane];
                        }

                        for (int64_t t = 0; t < T; ++t)
                        {
                            const float *qn = QN + (t * nkh + kh) * dk;
                            const float *kn = KN + (t * nkh + kh) * dk;
                            const int64_t gi = t * static_cast<int64_t>(nvh) + vh;
                            const float beta = Gate[gi];
                            const float decay = Gate[gate_T * static_cast<int64_t>(nvh) + gi];

                            float acc = 0.0f;
#pragma unroll
                            for (int r = 0; r < RPL; ++r)
                            {
                                s[r] *= decay;
                                acc = sycl::fma(kn[r * kSG + lane], s[r], acc);
                            }
                            const float pred = sg_sum(sg, acc);

                            const bf16 *row = QKV + t * (2 * kd_all + vd_all);
                            const float vv = static_cast<float>(
                                row[2 * kd_all +
                                    static_cast<int64_t>(vh) * dv + d]);
                            const float delta = (vv - pred) * beta;

                            float ao = 0.0f;
#pragma unroll
                            for (int r = 0; r < RPL; ++r)
                            {
                                s[r] = sycl::fma(kn[r * kSG + lane], delta,
                                                 s[r]);
                                ao = sycl::fma(qn[r * kSG + lane], s[r], ao);
                            }
                            const float ov = sg_sum(sg, ao);
                            if (lane == 0)
                            {
                                Raw[(t * static_cast<int64_t>(nvh) + vh) * dv +
                                    d] = static_cast<float>(bf16(ov));
                            }
                        }

#pragma unroll
                        for (int r = 0; r < RPL; ++r)
                        {
                            st[r * kSG + lane] = s[r];
                        }
                    });
        });
    }

    void gdn_out_norm(int dev, const float *Raw, const bf16 *Z,
                      const float *NW, bf16 *Out, int64_t T, int nvh, int dv,
                      float eps)
    {
        const int wg = dv;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> red(wg, h);
            h.parallel_for(
                sycl::nd_range<1>(T * static_cast<int64_t>(nvh) * wg, wg),
                [=](sycl::nd_item<1> it) {
                    const int64_t gid = it.get_group(0);
                    const int d = static_cast<int>(it.get_local_id(0));
                    const int64_t base = gid * dv;
                    const float o = Raw[base + d];
                    red[d] = o * o;
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int off = wg / 2; off > 0; off >>= 1)
                    {
                        if (d < off)
                        {
                            red[d] += red[d + off];
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    const float rn =
                        1.0f /
                        sycl::sqrt(red[0] / static_cast<float>(dv) + eps);
                    const float zv = static_cast<float>(Z[base + d]);
                    const float zg = zv / (1.0f + sycl::exp(-zv));
                    const bf16 xh(o * rn);
                    const bf16 weighted(static_cast<float>(xh) * NW[d]);
                    Out[base + d] =
                        bf16(static_cast<float>(weighted) * zg);
                });
        });
    }

    // ---- Chunked (WY / UT-transform) Gated DeltaNet prefill ---------------
    //
    // The column scan is still token-sequential: a layer's state walks T
    // dependent steps. The chunked form of the gated delta rule (the FLA
    // chunk_gated_delta_rule) turns each C-token chunk into small matrix
    // products for the DPAS engines and leaves only a chunk-to-chunk
    // dependence. Per (value head, chunk) with chunk-start state S0 [dk x dv]
    // and in-chunk cumulative log decay gl:
    //   A_ij = b_i e^{gl_i-gl_j} k_i.k_j (j < i),  Tm = (I + A)^-1
    //   W = Tm diag(b e^gl) K,  U = Tm diag(b) V,  Delta = U - W S0
    //   O = qscale (diag(e^gl) Qh S0 + P Delta),
    //       P_ij = e^{gl_i-gl_j} qh_i.k_j (j <= i)
    //   S_end = e^{gl_C-1} S0 + Kt^T Delta,  Kt_j = e^{gl_C-1 - gl_j} k_j
    // gdn_chunk_prep runs per (head, chunk) in parallel: gates, the triangular
    // inverse, W, U, P, Kt. gdn_chunk_state walks the chunks in order per
    // (head, 32-column block), carrying the state and recording each chunk's
    // start state and Delta. gdn_chunk_out computes the outputs in parallel.
    // q, k and v enter the products as their exact bf16 values; every derived
    // operand (Tm, W, P, Kt, S, Delta) travels as a bf16 hi + lo pair through
    // three DPAS passes, which keeps the arithmetic at f32 class. A single
    // bf16 pass drifts the state by ~3e-3 relative, which decode would
    // inherit. Every decay factor is e^{gl_i - gl_j} <= 1 (gl never rises).
    //
    // The state stays in the column tier's column-major layout, so rows past
    // the last whole chunk, decode and verify blocks continue from it on the
    // sequential scan; verify rows therefore stay bitwise equal to T = 1.
    static constexpr int kGdnC = 32;        // chunk length
    static constexpr int kGdnBV = 32;       // state columns per sequential work-group
    static constexpr int64_t kGdnPiece = 512; // rows per chunked call (bounds scratch)

    struct GdnChunkBufs
    {
        float *gam; // [nvh][n] in-chunk cumulative log decay
        bf16 *P;    // [nvh][NC][2][C][C] masked, decayed Qh K^T (hi, lo)
        bf16 *W;    // [nvh][NC][2][C][dk] -W (hi, lo)
        float *U;   // [nvh][NC][C][dv]
        bf16 *Kt;   // [nvh][NC][2][dk][C] decayed K^T (hi, lo)
        bf16 *Sh;   // [nvh][NC][2][dk][dv] chunk-start state, row-major (hi, lo)
        bf16 *Vn;   // [nvh][NC][2][C][dv] Delta (hi, lo)
    };

    // Bytes of GdnChunkBufs for n rows (a multiple of kGdnC), dk = dv = 128.
    static int64_t gdn_chunk_bytes(int64_t n, int nvh)
    {
        const int64_t nc = n / kGdnC;
        const int64_t per_head = n * 4 + nc * 2 * kGdnC * kGdnC * 2 + nc * 2 * kGdnC * 128 * 2 +
                                 nc * kGdnC * 128 * 4 + nc * 2 * 128 * kGdnC * 2 + nc * 2 * 128 * 128 * 2 +
                                 nc * 2 * kGdnC * 128 * 2;
        return per_head * nvh + 7 * 256; // each region 256-byte aligned
    }

    static GdnChunkBufs gdn_chunk_carve(void *base, int64_t n, int nvh)
    {
        const int64_t nc = n / kGdnC;
        char *p = static_cast<char *>(base);
        auto take = [&](int64_t bytes) {
            char *r = p;
            p += (bytes + 255) / 256 * 256;
            return r;
        };
        GdnChunkBufs b;
        b.gam = reinterpret_cast<float *>(take(nvh * n * 4));
        b.P = reinterpret_cast<bf16 *>(take(nvh * nc * 2 * kGdnC * kGdnC * 2));
        b.W = reinterpret_cast<bf16 *>(take(nvh * nc * 2 * kGdnC * 128 * 2));
        b.U = reinterpret_cast<float *>(take(nvh * nc * kGdnC * 128 * 4));
        b.Kt = reinterpret_cast<bf16 *>(take(nvh * nc * 2 * 128 * kGdnC * 2));
        b.Sh = reinterpret_cast<bf16 *>(take(nvh * nc * 2 * 128 * 128 * 2));
        b.Vn = reinterpret_cast<bf16 *>(take(nvh * nc * 2 * kGdnC * 128 * 2));
        return b;
    }

    // Chunked prefill for calls of at least ORACLE_GPU_GDN_CHUNK_MIN rows
    // (default 64); ORACLE_GPU_GDN_CHUNK=0 keeps every call sequential.
    static bool gdn_chunked(int64_t T, int dk, int dv)
    {
        static const bool on = [] {
            const char *e = std::getenv("ORACLE_GPU_GDN_CHUNK");
            return !(e && e[0] == '0');
        }();
        static const int64_t min_rows = [] {
            const char *e = std::getenv("ORACLE_GPU_GDN_CHUNK_MIN");
            return e ? std::max<int64_t>(kGdnC, std::atoll(e)) : int64_t{64};
        }();
        return on && dk == 128 && dv == 128 && T >= min_rows;
    }

    template <int C>
    void gdn_chunk_prep(int dev, const bf16 *QKV, const bf16 *QH, const bf16 *KH, const bf16 *Bv,
                        const bf16 *Av, const float *AL, const float *DT, GdnChunkBufs cb, int64_t T,
                        int nkh, int nvh)
    {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        constexpr int DK = 128, DV = 128, WG = 128, NS = WG / 16;
        const int NC = static_cast<int>(T / C);
        const int repeat = nvh / nkh;
        const int64_t ldqk = static_cast<int64_t>(nkh) * DK;
        const int64_t ldv = 2 * ldqk + static_cast<int64_t>(nvh) * DV;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> gs(C, h), bs(C, h), ks(C, h);
            sycl::local_accessor<float, 1> Gs(C * C, h), Ps(NS * 256, h);
            sycl::local_accessor<bf16, 1> Th(C * C, h), Tl(C * C, h), Bh(C * C, h), Bl(C * C, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(nvh) * NC * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    const int gid = static_cast<int>(it.get_group(0));
                    const int vh = gid / NC, n = gid % NC;
                    const int kh = vh / repeat;
                    const int tid = static_cast<int>(it.get_local_id(0));
                    const int sgid = static_cast<int>(sg.get_group_id()[0]);
                    const int lane = static_cast<int>(sg.get_local_id()[0]);
                    const int64_t t0 = static_cast<int64_t>(n) * C;
                    float *gsp = &gs[0];
                    float *bsp = &bs[0];
                    float *Gp = &Gs[0];
                    float *Pp = &Ps[0];
                    bf16 *Thp = &Th[0];
                    bf16 *Tlp = &Tl[0];
                    bf16 *Bhp = &Bh[0];
                    bf16 *Blp = &Bl[0];
                    // 1) gates (the column tier's expressions) and the in-chunk
                    // cumulative log decay
                    float g = 0.0f, beta = 0.0f;
                    if (tid < C)
                    {
                        const int64_t t = t0 + tid;
                        const float bv = static_cast<float>(Bv[t * nvh + vh]);
                        beta = static_cast<float>(bf16(1.0f / (1.0f + sycl::exp(-bv))));
                        const float av = static_cast<float>(Av[t * nvh + vh]) + DT[vh];
                        const float sp = av > 20.0f ? av : sycl::log(1.0f + sycl::exp(av));
                        g = -sycl::exp(AL[vh]) * sp;
                    }
                    const float cg = sycl::inclusive_scan_over_group(it.get_group(), g, sycl::plus<float>());
                    if (tid < C)
                    {
                        gsp[tid] = cg;
                        bsp[tid] = beta;
                        cb.gam[static_cast<int64_t>(vh) * T + t0 + tid] = cg;
                    }
                    // the P tiles below read every gsp entry from other subgroups
                    it.barrier(sycl::access::fence_space::local_space);
                    // 2) G = K K^T into SLM, P = Qh K^T masked and decayed to
                    // global (lower tiles only)
                    constexpr int NT = C / 16;
                    for (int ti = sgid; ti < 2 * NT * NT; ti += NS)
                    {
                        const bool isG = ti < NT * NT;
                        const int t2 = ti % (NT * NT);
                        const int mi = t2 / NT, ni = t2 % NT;
                        if (ni > mi)
                        {
                            continue;
                        }
                        jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 16, 16, jm::layout::row_major> ma;
                        jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 16, jm::layout::col_major> mb;
                        jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 16, 16> mc;
                        jm::joint_matrix_fill(sg, mc, 0.0f);
                        const bf16 *Asrc = (isG ? KH : QH) + (t0 + mi * 16) * ldqk + kh * DK;
                        const bf16 *Bsrc = KH + (t0 + ni * 16) * ldqk + kh * DK;
#pragma unroll
                        for (int kk = 0; kk < DK / 16; ++kk)
                        {
                            jm::joint_matrix_load(sg, ma, sycl::global_ptr<const bf16>(Asrc + kk * 16), ldqk);
                            jm::joint_matrix_load(sg, mb, sycl::global_ptr<const bf16>(Bsrc + kk * 16), ldqk);
                            jm::joint_matrix_mad(sg, mc, ma, mb, mc);
                        }
                        if (isG)
                        {
                            jm::joint_matrix_store(sg, mc, sycl::local_ptr<float>(Gp + mi * 16 * C + ni * 16), C,
                                                   jm::layout::row_major);
                        }
                        else
                        {
                            float *ps = Pp + sgid * 256;
                            jm::joint_matrix_store(sg, mc, sycl::local_ptr<float>(ps), 16, jm::layout::row_major);
                            sycl::group_barrier(sg);
                            bf16 *Pg = cb.P + (static_cast<int64_t>(vh) * NC + n) * 2 * C * C;
                            for (int e = lane; e < 256; e += 16)
                            {
                                const int i = mi * 16 + e / 16, j = ni * 16 + e % 16;
                                const float pv = (j <= i) ? sycl::exp(gsp[i] - gsp[j]) * ps[e] : 0.0f;
                                const bf16 ph(pv);
                                Pg[i * C + j] = ph;
                                Pg[C * C + i * C + j] = bf16(pv - static_cast<float>(ph));
                            }
                            sycl::group_barrier(sg);
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    // 3) A = strict-lower(beta_i e^{gl_i-gl_j} G_ij)
                    if (tid < C)
                    {
                        ks[tid] = sycl::exp(gsp[C - 1] - gsp[tid]);
                    }
                    for (int idx = tid; idx < C * C; idx += WG)
                    {
                        const int i = idx / C, j = idx % C;
                        Gp[idx] = (j < i) ? bsp[i] * sycl::exp(gsp[i] - gsp[j]) * Gp[idx] : 0.0f;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    // 4) Tm = (I + A)^-1 by forward substitution, one lane per
                    // column; scaled copies diag(b e^gl) and diag(b) as hi/lo
                    if (tid < C)
                    {
                        const int j = tid;
                        float x[C];
#pragma unroll
                        for (int k = 0; k < C; ++k)
                        {
                            x[k] = (k == j) ? 1.0f : 0.0f;
                        }
#pragma unroll
                        for (int i = 1; i < C; ++i)
                        {
                            float acc = 0.0f;
#pragma unroll
                            for (int k = 0; k < i; ++k)
                            {
                                acc = sycl::fma(Gp[i * C + k], x[k], acc);
                            }
                            x[i] = (i > j) ? -acc : x[i];
                        }
                        const float cs = bsp[j] * sycl::exp(gsp[j]);
                        const float cbeta = bsp[j];
#pragma unroll
                        for (int i = 0; i < C; ++i)
                        {
                            const float ts = x[i] * cs;
                            const bf16 tsh(ts);
                            Thp[i * C + j] = tsh;
                            Tlp[i * C + j] = bf16(ts - static_cast<float>(tsh));
                            const float tb = x[i] * cbeta;
                            const bf16 tbh(tb);
                            Bhp[i * C + j] = tbh;
                            Blp[i * C + j] = bf16(tb - static_cast<float>(tbh));
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    // 5) W = Ts K (negated, hi/lo), U = Tb V (f32)
                    bf16 *Wg = cb.W + (static_cast<int64_t>(vh) * NC + n) * 2 * C * DK;
                    float *Ug = cb.U + (static_cast<int64_t>(vh) * NC + n) * C * DV;
                    float *scr = Pp + sgid * 256;
                    for (int ti = sgid; ti < 2 * NT * (DK / 16); ti += NS)
                    {
                        const bool isW = ti < NT * (DK / 16);
                        const int t2 = ti % (NT * (DK / 16));
                        const int mi = t2 / (DK / 16), ni = t2 % (DK / 16);
                        jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 16, 16, jm::layout::row_major> ah, al;
                        jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 16, jm::layout::row_major> mb;
                        jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 16, 16> mc;
                        jm::joint_matrix_fill(sg, mc, 0.0f);
                        const bf16 *Ah = isW ? Thp : Bhp;
                        const bf16 *Al = isW ? Tlp : Blp;
                        for (int kk = 0; kk <= mi; ++kk)
                        {
                            const bf16 *Bsrc = isW ? (KH + (t0 + kk * 16) * ldqk + kh * DK + ni * 16)
                                                   : (QKV + (t0 + kk * 16) * ldv + 2 * ldqk + vh * DV + ni * 16);
                            jm::joint_matrix_load(sg, mb, sycl::global_ptr<const bf16>(Bsrc), isW ? ldqk : ldv);
                            jm::joint_matrix_load(sg, ah, sycl::local_ptr<const bf16>(Ah + mi * 16 * C + kk * 16), C);
                            jm::joint_matrix_mad(sg, mc, ah, mb, mc);
                            jm::joint_matrix_load(sg, al, sycl::local_ptr<const bf16>(Al + mi * 16 * C + kk * 16), C);
                            jm::joint_matrix_mad(sg, mc, al, mb, mc);
                        }
                        if (isW)
                        {
                            jm::joint_matrix_store(sg, mc, sycl::local_ptr<float>(scr), 16, jm::layout::row_major);
                            sycl::group_barrier(sg);
                            for (int e = lane; e < 256; e += 16)
                            {
                                const int r = e / 16, c = e % 16;
                                const float w = -scr[e];
                                const bf16 wh(w);
                                const int64_t o = static_cast<int64_t>(mi * 16 + r) * DK + ni * 16 + c;
                                Wg[o] = wh;
                                Wg[C * DK + o] = bf16(w - static_cast<float>(wh));
                            }
                            sycl::group_barrier(sg);
                        }
                        else
                        {
                            jm::joint_matrix_store(sg, mc, sycl::global_ptr<float>(Ug + mi * 16 * DV + ni * 16), DV,
                                                   jm::layout::row_major);
                        }
                    }
                    // 6) Kt^T [dk][C] (hi/lo)
                    bf16 *Kg = cb.Kt + (static_cast<int64_t>(vh) * NC + n) * 2 * DK * C;
                    for (int idx = tid; idx < DK * C; idx += WG)
                    {
                        const int tok = idx / DK, dim = idx % DK;
                        const float v = ks[tok] * static_cast<float>(KH[(t0 + tok) * ldqk + kh * DK + dim]);
                        const bf16 vh16(v);
                        Kg[dim * C + tok] = vh16;
                        Kg[DK * C + dim * C + tok] = bf16(v - static_cast<float>(vh16));
                    }
                });
        });
    }

    // Sequential over chunks; one work-group per (head, BV state columns),
    // each subgroup holding 16 state rows x BV columns in accumulators. The
    // state is read from and written back to the column tier's layout.
    template <int C, int BV>
    void gdn_chunk_state(int dev, GdnChunkBufs cb, float *St, int64_t T, int nvh)
    {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        constexpr int DK = 128, DV = 128, WG = 128, NS = WG / 16;
        constexpr int NT = C / 16, NB = BV / 16;
        const int NC = static_cast<int>(T / C);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> Sf(DK * BV, h), Vf(C * BV, h), gs(C, h);
            sycl::local_accessor<bf16, 1> Sh(DK * BV, h), Sl(DK * BV, h), Vh(C * BV, h), Vl(C * BV, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(nvh) * (DV / BV) * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    const int gid = static_cast<int>(it.get_group(0));
                    const int vh = gid / (DV / BV), v0 = (gid % (DV / BV)) * BV;
                    const int tid = static_cast<int>(it.get_local_id(0));
                    const int sgid = static_cast<int>(sg.get_group_id()[0]);
                    float *Sfp = &Sf[0];
                    float *Vfp = &Vf[0];
                    float *gsp = &gs[0];
                    bf16 *Shp = &Sh[0];
                    bf16 *Slp = &Sl[0];
                    bf16 *Vhp = &Vh[0];
                    bf16 *Vlp = &Vl[0];
                    using Acc = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 16, 16>;
                    using MA = jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 16, 16, jm::layout::row_major>;
                    using MB = jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 16, jm::layout::row_major>;
                    Acc S[NB];
                    // column-major per head: element (row j, column d) at
                    // d * DK + j; transposed through SLM (no column-major
                    // accumulator load/store at this shape)
                    float *Sg = St + static_cast<int64_t>(vh) * DK * DV;
                    for (int idx = tid; idx < DK * BV; idx += WG)
                    {
                        const int c = idx / DK, j = idx % DK;
                        Sfp[j * BV + c] = Sg[static_cast<int64_t>(v0 + c) * DK + j];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                    for (int c = 0; c < NB; ++c)
                    {
                        jm::joint_matrix_load(sg, S[c], sycl::local_ptr<float>(Sfp + (sgid * 16) * BV + c * 16), BV,
                                              jm::layout::row_major);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int n = 0; n < NC; ++n)
                    {
                        const int64_t t0 = static_cast<int64_t>(n) * C;
                        const int64_t cn = static_cast<int64_t>(vh) * NC + n;
#pragma unroll
                        for (int c = 0; c < NB; ++c)
                        {
                            jm::joint_matrix_store(sg, S[c], sycl::local_ptr<float>(Sfp + (sgid * 16) * BV + c * 16),
                                                   BV, jm::layout::row_major);
                        }
                        if (tid < C)
                        {
                            gsp[tid] = cb.gam[static_cast<int64_t>(vh) * T + t0 + tid];
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        // record the chunk-start state (hi/lo) for the output pass
                        bf16 *Shg = cb.Sh + cn * 2 * DK * DV;
                        for (int idx = tid; idx < DK * BV; idx += WG)
                        {
                            const float v = Sfp[idx];
                            const bf16 hh(v);
                            const bf16 ll(v - static_cast<float>(hh));
                            Shp[idx] = hh;
                            Slp[idx] = ll;
                            const int64_t go = static_cast<int64_t>(idx / BV) * DV + v0 + idx % BV;
                            Shg[go] = hh;
                            Shg[DK * DV + go] = ll;
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        // Delta = U - W S
                        const bf16 *Wg = cb.W + cn * 2 * C * DK;
                        const float *Ug = cb.U + cn * C * DV;
                        for (int ti = sgid; ti < NT * NB; ti += NS)
                        {
                            const int mi = ti / NB, ni = ti % NB;
                            Acc va;
                            jm::joint_matrix_load(sg, va,
                                                  sycl::global_ptr<const float>(Ug + mi * 16 * DV + v0 + ni * 16), DV,
                                                  jm::layout::row_major);
                            MA ah, al;
                            MB bh, bl;
#pragma unroll
                            for (int kk = 0; kk < DK / 16; ++kk)
                            {
                                jm::joint_matrix_load(sg, bh, sycl::local_ptr<const bf16>(Shp + kk * 16 * BV + ni * 16),
                                                      BV);
                                jm::joint_matrix_load(sg, ah, sycl::global_ptr<const bf16>(Wg + mi * 16 * DK + kk * 16),
                                                      DK);
                                jm::joint_matrix_mad(sg, va, ah, bh, va);
                                jm::joint_matrix_load(sg, bl, sycl::local_ptr<const bf16>(Slp + kk * 16 * BV + ni * 16),
                                                      BV);
                                jm::joint_matrix_load(
                                    sg, al, sycl::global_ptr<const bf16>(Wg + C * DK + mi * 16 * DK + kk * 16), DK);
                                jm::joint_matrix_mad(sg, va, ah, bl, va);
                                jm::joint_matrix_mad(sg, va, al, bh, va);
                            }
                            jm::joint_matrix_store(sg, va, sycl::local_ptr<float>(Vfp + mi * 16 * BV + ni * 16), BV,
                                                   jm::layout::row_major);
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        bf16 *Vng = cb.Vn + cn * 2 * C * DV;
                        for (int idx = tid; idx < C * BV; idx += WG)
                        {
                            const float v = Vfp[idx];
                            const bf16 hh(v);
                            const bf16 ll(v - static_cast<float>(hh));
                            Vhp[idx] = hh;
                            Vlp[idx] = ll;
                            const int64_t go = static_cast<int64_t>(idx / BV) * DV + v0 + idx % BV;
                            Vng[go] = hh;
                            Vng[C * DV + go] = ll;
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        // S = e^{gl_C-1} S + Kt^T Delta
                        const bf16 *Kg = cb.Kt + cn * 2 * DK * C;
                        const float dc = sycl::exp(gsp[C - 1]);
#pragma unroll
                        for (int c = 0; c < NB; ++c)
                        {
                            jm::joint_matrix_apply(sg, S[c], [=](float &x) { x *= dc; });
                            MA ah, al;
                            MB bh, bl;
#pragma unroll
                            for (int kk = 0; kk < NT; ++kk)
                            {
                                jm::joint_matrix_load(sg, ah,
                                                      sycl::global_ptr<const bf16>(Kg + (sgid * 16) * C + kk * 16), C);
                                jm::joint_matrix_load(sg, bh, sycl::local_ptr<const bf16>(Vhp + kk * 16 * BV + c * 16),
                                                      BV);
                                jm::joint_matrix_mad(sg, S[c], ah, bh, S[c]);
                                jm::joint_matrix_load(
                                    sg, al, sycl::global_ptr<const bf16>(Kg + DK * C + (sgid * 16) * C + kk * 16), C);
                                jm::joint_matrix_load(sg, bl, sycl::local_ptr<const bf16>(Vlp + kk * 16 * BV + c * 16),
                                                      BV);
                                jm::joint_matrix_mad(sg, S[c], ah, bl, S[c]);
                                jm::joint_matrix_mad(sg, S[c], al, bh, S[c]);
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
#pragma unroll
                    for (int c = 0; c < NB; ++c)
                    {
                        jm::joint_matrix_store(sg, S[c], sycl::local_ptr<float>(Sfp + (sgid * 16) * BV + c * 16), BV,
                                               jm::layout::row_major);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int idx = tid; idx < DK * BV; idx += WG)
                    {
                        const int c = idx / DK, j = idx % DK;
                        Sg[static_cast<int64_t>(v0 + c) * DK + j] = Sfp[j * BV + c];
                    }
                });
        });
    }

    // Outputs per (head, chunk), rounded to bf16 into the column tier's Raw
    // layout for gdn_out_norm.
    template <int C>
    void gdn_chunk_out(int dev, const bf16 *QH, GdnChunkBufs cb, float *Raw, int64_t T, int nkh, int nvh)
    {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        constexpr int DK = 128, DV = 128, WG = 128, NS = WG / 16;
        constexpr int NT = C / 16;
        const int NC = static_cast<int>(T / C);
        const int repeat = nvh / nkh;
        const int64_t ldqk = static_cast<int64_t>(nkh) * DK;
        const float qscale = 1.0f / std::sqrt(static_cast<float>(DK));
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> scr(NS * 512, h), gs(C, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(nvh) * NC * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    const int gid = static_cast<int>(it.get_group(0));
                    const int vh = gid / NC, n = gid % NC;
                    const int kh = vh / repeat;
                    const int tid = static_cast<int>(it.get_local_id(0));
                    const int sgid = static_cast<int>(sg.get_group_id()[0]);
                    const int lane = static_cast<int>(sg.get_local_id()[0]);
                    const int64_t t0 = static_cast<int64_t>(n) * C;
                    const int64_t cn = static_cast<int64_t>(vh) * NC + n;
                    float *gsp = &gs[0];
                    float *s0 = &scr[0] + sgid * 512;
                    float *s1 = s0 + 256;
                    if (tid < C)
                    {
                        gsp[tid] = cb.gam[static_cast<int64_t>(vh) * T + t0 + tid];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    using Acc = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 16, 16>;
                    using MA = jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 16, 16, jm::layout::row_major>;
                    using MB = jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 16, jm::layout::row_major>;
                    const bf16 *Shg = cb.Sh + cn * 2 * DK * DV;
                    const bf16 *Vng = cb.Vn + cn * 2 * C * DV;
                    const bf16 *Pg = cb.P + cn * 2 * C * C;
                    for (int ti = sgid; ti < NT * (DV / 16); ti += NS)
                    {
                        const int mi = ti / (DV / 16), ni = ti % (DV / 16);
                        Acc ob, pv;
                        jm::joint_matrix_fill(sg, ob, 0.0f);
                        jm::joint_matrix_fill(sg, pv, 0.0f);
                        MA qa, ah, al;
                        MB bh, bl;
#pragma unroll
                        for (int kk = 0; kk < DK / 16; ++kk)
                        {
                            jm::joint_matrix_load(
                                sg, qa, sycl::global_ptr<const bf16>(QH + (t0 + mi * 16) * ldqk + kh * DK + kk * 16),
                                ldqk);
                            jm::joint_matrix_load(sg, bh, sycl::global_ptr<const bf16>(Shg + kk * 16 * DV + ni * 16),
                                                  DV);
                            jm::joint_matrix_mad(sg, ob, qa, bh, ob);
                            jm::joint_matrix_load(
                                sg, bl, sycl::global_ptr<const bf16>(Shg + DK * DV + kk * 16 * DV + ni * 16), DV);
                            jm::joint_matrix_mad(sg, ob, qa, bl, ob);
                        }
                        for (int kk = 0; kk <= mi; ++kk)
                        {
                            jm::joint_matrix_load(sg, ah, sycl::global_ptr<const bf16>(Pg + mi * 16 * C + kk * 16), C);
                            jm::joint_matrix_load(sg, bh, sycl::global_ptr<const bf16>(Vng + kk * 16 * DV + ni * 16),
                                                  DV);
                            jm::joint_matrix_mad(sg, pv, ah, bh, pv);
                            jm::joint_matrix_load(sg, al,
                                                  sycl::global_ptr<const bf16>(Pg + C * C + mi * 16 * C + kk * 16), C);
                            jm::joint_matrix_load(
                                sg, bl, sycl::global_ptr<const bf16>(Vng + C * DV + kk * 16 * DV + ni * 16), DV);
                            jm::joint_matrix_mad(sg, pv, ah, bl, pv);
                            jm::joint_matrix_mad(sg, pv, al, bh, pv);
                        }
                        jm::joint_matrix_store(sg, ob, sycl::local_ptr<float>(s0), 16, jm::layout::row_major);
                        jm::joint_matrix_store(sg, pv, sycl::local_ptr<float>(s1), 16, jm::layout::row_major);
                        sycl::group_barrier(sg);
                        for (int e = lane; e < 256; e += 16)
                        {
                            const int i = mi * 16 + e / 16, c = ni * 16 + e % 16;
                            const float o = qscale * (sycl::exp(gsp[i]) * s0[e] + s1[e]);
                            Raw[((t0 + i) * nvh + vh) * DV + c] = static_cast<float>(bf16(o));
                        }
                        sycl::group_barrier(sg);
                    }
                });
        });
    }

    // Recurrent Gated DeltaNet scan with the head state staged in SLM.
    //
    // gdn_recurrent_global() below is the reference shape: the [dk, dv] state
    // lives in device memory, one work-group owns one value head, and one lane
    // owns one output column. On a 27B at W=2 that is 24 work-groups of 128
    // useful lanes for 20 Xe cores, and each token walks the whole state twice
    // as a dependent fma chain against L2. Prefill attribution
    // (ORACLE_GPU_PROBE=skip_gdn_scan) put that scan at 81% of BF16 pp2048.
    //
    // This variant fixes both halves of that:
    //   * the head's state is copied into SLM once per call and written back
    //     once, so the per-token traffic never leaves the Xe core;
    //   * LPD lanes cooperate on each output column, so the dependent chain is
    //     dk/LPD long instead of dk and the work-group carries LPD times more
    //     active lanes (work-group size is LPD * dv).
    //
    // Determinism: every reduction order is fixed by (dk, dv, LPD) alone --
    // never by T, by the token, by the device count, or by the launch -- so
    // THIS KERNEL is chunk-invariant: feeding it T tokens equals feeding it one
    // token T times, bitwise. (The MODEL is not, and never was: the matmul
    // tiers dispatch on T, which is exactly why the engine routes a prompt's
    // final token through the T==1 decode path. With --no-flash-prefill, which
    // removes that dispatch, the whole forward becomes chunk-invariant and the
    // property is directly observable.)
    // LPD == 1 reproduces the reference order exactly (the norm trees are
    // unaffected for any LPD: with WG >= dk, dv every lane holds at most one
    // term and the extra lanes contribute exact zeros). LPD > 1 sums each
    // j-range as LPD interleaved partials joined by a fixed binary tree, which
    // is a different but equally fixed order, refereed against the f64 oracle
    // rather than against the previous build's bits.
    template <int LPD>
    void gdn_scan_slm(int dev, const bf16 *QKV, const bf16 *Z, const bf16 *B,
                      const bf16 *A, const float *AL, const float *DT,
                      const float *NW, float *State, bf16 *Out, int64_t T,
                      int nkh, int nvh, int dk, int dv, float eps)
    {
        const int64_t kd_all = static_cast<int64_t>(nkh) * dk;
        const int64_t vd_all = static_cast<int64_t>(nvh) * dv;
        const int repeat = nvh / nkh;
        const int wg = LPD * dv;
        const int64_t cells = static_cast<int64_t>(dk) * dv;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> qbuf(dk, h);
            sycl::local_accessor<float, 1> kbuf(dk, h);
            sycl::local_accessor<float, 1> obuf(dv, h);
            sycl::local_accessor<float, 1> red(wg, h);
            sycl::local_accessor<float, 1> st_slm(cells, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<int64_t>(nvh) * wg, wg),
                [=](sycl::nd_item<1> it) {
                    const int vh = static_cast<int>(it.get_group(0));
                    const int tid = static_cast<int>(it.get_local_id(0));
                    const int kh = vh / repeat;
                    const int dg = tid / LPD;   // output column this lane serves
                    const int sub = tid % LPD;  // partial index within the column
                    float *st = State + static_cast<int64_t>(vh) * cells;
                    const float qscale =
                        1.0f / sycl::sqrt(static_cast<float>(dk));

                    for (int64_t i = tid; i < cells; i += wg)
                    {
                        st_slm[i] = st[i];
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    for (int64_t t = 0; t < T; ++t)
                    {
                        const bf16 *row = QKV + t * (2 * kd_all + vd_all);
                        float sq = 0.0f;
                        for (int d = tid; d < dk; d += wg)
                        {
                            const float q = static_cast<float>(row[kh * dk + d]);
                            qbuf[d] = q;
                            sq += static_cast<float>(bf16(q * q));
                        }
                        red[tid] = sq;
                        it.barrier(sycl::access::fence_space::local_space);
                        for (int off = wg / 2; off > 0; off >>= 1)
                        {
                            if (tid < off)
                            {
                                red[tid] += red[tid + off];
                            }
                            it.barrier(sycl::access::fence_space::local_space);
                        }
                        const bf16 qsum(red[0]);
                        const bf16 qeps(static_cast<float>(qsum) + 1.0e-6f);
                        const bf16 qrn(
                            1.0f / sycl::sqrt(static_cast<float>(qeps)));
                        for (int d = tid; d < dk; d += wg)
                        {
                            qbuf[d] =
                                static_cast<float>(
                                    bf16(qbuf[d] * static_cast<float>(qrn))) *
                                qscale;
                        }
                        it.barrier(sycl::access::fence_space::local_space);

                        float sk = 0.0f;
                        for (int d = tid; d < dk; d += wg)
                        {
                            const float k =
                                static_cast<float>(row[kd_all + kh * dk + d]);
                            kbuf[d] = k;
                            sk += static_cast<float>(bf16(k * k));
                        }
                        red[tid] = sk;
                        it.barrier(sycl::access::fence_space::local_space);
                        for (int off = wg / 2; off > 0; off >>= 1)
                        {
                            if (tid < off)
                            {
                                red[tid] += red[tid + off];
                            }
                            it.barrier(sycl::access::fence_space::local_space);
                        }
                        const bf16 ksum(red[0]);
                        const bf16 keps(static_cast<float>(ksum) + 1.0e-6f);
                        const bf16 krn(
                            1.0f / sycl::sqrt(static_cast<float>(keps)));
                        for (int d = tid; d < dk; d += wg)
                        {
                            kbuf[d] = static_cast<float>(
                                bf16(kbuf[d] * static_cast<float>(krn)));
                        }
                        it.barrier(sycl::access::fence_space::local_space);

                        const float bv = static_cast<float>(
                            B[t * static_cast<int64_t>(nvh) + vh]);
                        const float beta = static_cast<float>(
                            bf16(1.0f / (1.0f + sycl::exp(-bv))));
                        const float av =
                            static_cast<float>(
                                A[t * static_cast<int64_t>(nvh) + vh]) +
                            DT[vh];
                        const float softplus =
                            av > 20.0f ? av : sycl::log(1.0f + sycl::exp(av));
                        const float decay =
                            sycl::exp(-sycl::exp(AL[vh]) * softplus);

                        // pass 1: decay the state and predict the current value
                        float pp = 0.0f;
                        for (int j = sub; j < dk; j += LPD)
                        {
                            float &s = st_slm[static_cast<int64_t>(j) * dv + dg];
                            s *= decay;
                            pp = sycl::fma(kbuf[j], s, pp);
                        }
                        red[tid] = pp;
                        it.barrier(sycl::access::fence_space::local_space);
                        for (int off = LPD / 2; off > 0; off >>= 1)
                        {
                            if (sub < off)
                            {
                                red[tid] += red[tid + off];
                            }
                            it.barrier(sycl::access::fence_space::local_space);
                        }
                        const float pred = red[dg * LPD];
                        const float vv = static_cast<float>(
                            row[2 * kd_all + static_cast<int64_t>(vh) * dv + dg]);
                        const float delta = (vv - pred) * beta;
                        it.barrier(sycl::access::fence_space::local_space);

                        // pass 2: absorb the correction and read the output out
                        float op = 0.0f;
                        for (int j = sub; j < dk; j += LPD)
                        {
                            float &s = st_slm[static_cast<int64_t>(j) * dv + dg];
                            s = sycl::fma(kbuf[j], delta, s);
                            op = sycl::fma(qbuf[j], s, op);
                        }
                        red[tid] = op;
                        it.barrier(sycl::access::fence_space::local_space);
                        for (int off = LPD / 2; off > 0; off >>= 1)
                        {
                            if (sub < off)
                            {
                                red[tid] += red[tid + off];
                            }
                            it.barrier(sycl::access::fence_space::local_space);
                        }
                        if (sub == 0)
                        {
                            obuf[dg] = static_cast<float>(bf16(red[dg * LPD]));
                        }
                        it.barrier(sycl::access::fence_space::local_space);

                        float so = 0.0f;
                        for (int d = tid; d < dv; d += wg)
                        {
                            so = sycl::fma(obuf[d], obuf[d], so);
                        }
                        red[tid] = so;
                        it.barrier(sycl::access::fence_space::local_space);
                        for (int off = wg / 2; off > 0; off >>= 1)
                        {
                            if (tid < off)
                            {
                                red[tid] += red[tid + off];
                            }
                            it.barrier(sycl::access::fence_space::local_space);
                        }
                        const float rn =
                            1.0f / sycl::sqrt(red[0] / static_cast<float>(dv) +
                                              eps);
                        for (int d = tid; d < dv; d += wg)
                        {
                            const int64_t oi =
                                (t * static_cast<int64_t>(nvh) + vh) * dv + d;
                            const float zv = static_cast<float>(Z[oi]);
                            const float zg = zv / (1.0f + sycl::exp(-zv));
                            const bf16 xh(obuf[d] * rn);
                            const bf16 weighted(static_cast<float>(xh) * NW[d]);
                            Out[oi] =
                                bf16(static_cast<float>(weighted) * zg);
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }

                    for (int64_t i = tid; i < cells; i += wg)
                    {
                        st[i] = st_slm[i];
                    }
                });
        });
    }

    void gdn_recurrent(int dev, const Buf &qkv_bf16, const Buf &z_bf16,
                       const Buf &beta_bf16, const Buf &a_bf16,
                       const Buf &A_log_f32, const Buf &dt_bias_f32,
                       const Buf &norm_f32, const Buf &state_f32,
                       const Buf &out_bf16, int64_t T, int nkh, int nvh,
                       int dk, int dv, float eps) override
    {
        if (nvh < 1 || nkh < 1 || nvh % nkh || dk < 1 || dv < 1)
        {
            throw std::runtime_error("gdn_recurrent: invalid head geometry");
        }
        // Column-parallel tier. Needs the state column to shard evenly over a
        // subgroup and the columns to shard evenly over the group's subgroups.
        if (gdn_tier_ == 2 && dk % kSG == 0 && dv % kGdnCols == 0 &&
            dk / kSG >= 1 && dk / kSG <= 8)
        {
            const int64_t qk = T * static_cast<int64_t>(nkh) * dk * 4;
            const int64_t raw = T * static_cast<int64_t>(nvh) * dv * 4;
            const int64_t gate = 2 * T * static_cast<int64_t>(nvh) * 4;
            if (gdn_qn_.size() < devs_.size())
            {
                gdn_qn_.resize(devs_.size());
                gdn_kn_.resize(devs_.size());
                gdn_raw_.resize(devs_.size());
                gdn_gate_.resize(devs_.size());
            }
            const size_t sd = static_cast<size_t>(dev);
            ensure_bytes(dev, gdn_qn_[sd], qk);
            ensure_bytes(dev, gdn_kn_[sd], qk);
            ensure_bytes(dev, gdn_raw_[sd], raw);
            ensure_bytes(dev, gdn_gate_[sd], gate);
            const bf16 *QKV = as_bf16(qkv_bf16);
            float *QN = as_f32m(gdn_qn_[sd]);
            float *KN = as_f32m(gdn_kn_[sd]);
            float *RAW = as_f32m(gdn_raw_[sd]);
            float *GATE = as_f32m(gdn_gate_[sd]);
            const bf16 *Bb = as_bf16(beta_bf16);
            const bf16 *Ab = as_bf16(a_bf16);
            const float *AL = as_f32(A_log_f32);
            const float *DT = as_f32(dt_bias_f32);
            // Whole kGdnC-row chunks of a long enough call run chunked.
            const int64_t Tc = gdn_chunked(T, dk, dv) ? T / kGdnC * kGdnC : 0;
            bf16 *QH = nullptr;
            bf16 *KH = nullptr;
            if (Tc > 0)
            {
                if (gdn_qh_.size() < devs_.size())
                {
                    gdn_qh_.resize(devs_.size());
                    gdn_kh_.resize(devs_.size());
                    gdn_ck_.resize(devs_.size());
                }
                ensure_bytes(dev, gdn_qh_[sd], T * static_cast<int64_t>(nkh) * dk * 2);
                ensure_bytes(dev, gdn_kh_[sd], T * static_cast<int64_t>(nkh) * dk * 2);
                ensure_bytes(dev, gdn_ck_[sd], gdn_chunk_bytes(std::min(Tc, kGdnPiece), nvh));
                QH = as_bf16m(gdn_qh_[sd]);
                KH = as_bf16m(gdn_kh_[sd]);
            }
            gdn_prep_qk(dev, QKV, Bb, Ab, AL, DT, QN, KN, GATE, T, nkh, nvh, dk, dv, QH, KH);
            float *St = as_f32m(state_f32);
            const int64_t ldqk = static_cast<int64_t>(nkh) * dk;
            const int64_t ldv = 2 * ldqk + static_cast<int64_t>(nvh) * dv;
            for (int64_t r0 = 0; r0 < Tc; r0 += kGdnPiece)
            {
                const int64_t n = std::min(kGdnPiece, Tc - r0);
                const GdnChunkBufs cb = gdn_chunk_carve(gdn_ck_[sd].p, n, nvh);
                gdn_chunk_prep<kGdnC>(dev, QKV + r0 * ldv, QH + r0 * ldqk, KH + r0 * ldqk, Bb + r0 * nvh,
                                      Ab + r0 * nvh, AL, DT, cb, n, nkh, nvh);
                gdn_chunk_state<kGdnC, kGdnBV>(dev, cb, St, n, nvh);
                gdn_chunk_out<kGdnC>(dev, QH + r0 * ldqk, cb, RAW + r0 * nvh * dv, n, nkh, nvh);
            }
            if (Tc < T)
            {
                const int64_t n = T - Tc;
                const bf16 *Q0 = QKV + Tc * ldv;
                const float *G0 = GATE + Tc * nvh;
                const float *QN0 = QN + Tc * ldqk;
                const float *KN0 = KN + Tc * ldqk;
                float *R0 = RAW + Tc * nvh * dv;
                switch (dk / kSG)
                {
                case 1:
                    gdn_scan_cols<1, kGdnCols>(dev, Q0, G0, QN0, KN0, St, R0, n, nkh, nvh, dk, dv, T);
                    break;
                case 2:
                    gdn_scan_cols<2, kGdnCols>(dev, Q0, G0, QN0, KN0, St, R0, n, nkh, nvh, dk, dv, T);
                    break;
                case 4:
                    gdn_scan_cols<4, kGdnCols>(dev, Q0, G0, QN0, KN0, St, R0, n, nkh, nvh, dk, dv, T);
                    break;
                case 8:
                    gdn_scan_cols<8, kGdnCols>(dev, Q0, G0, QN0, KN0, St, R0, n, nkh, nvh, dk, dv, T);
                    break;
                default:
                    throw std::runtime_error("gdn_recurrent: unreachable rows/lane");
                }
            }
            gdn_out_norm(dev, RAW, as_bf16(z_bf16), as_f32(norm_f32),
                         as_bf16m(out_bf16), T, nvh, dv, eps);
            return;
        }
        // The SLM tier needs the whole head state resident, a power-of-two
        // work-group of LPD * dv the device can launch, and the "every lane
        // holds at most one term" property the norm trees rely on to stay
        // equivalent to the reference (extra lanes contribute exact zeros).
        // A head geometry too wide for the requested LPD steps LPD down rather
        // than falling off to the device-memory kernel, so a narrower model
        // loses cooperation but keeps the SLM-resident state.
        int lpd = gdn_lpd_;
        while (lpd > 1 && static_cast<int64_t>(lpd) * dv > kGdnMaxWg)
        {
            lpd /= 2;
        }
        const bool pow2 = (dv & (dv - 1)) == 0 && (dk & (dk - 1)) == 0;
        const bool fits =
            gdn_lpd_ >= 1 && pow2 &&
            static_cast<int64_t>(dk) * dv * 4 <= kGdnSlmBytes &&
            static_cast<int64_t>(lpd) * dv <= kGdnMaxWg &&
            static_cast<int64_t>(lpd) * dv >= dk;
        if (fits)
        {
            const bf16 *QKV = as_bf16(qkv_bf16);
            const bf16 *Z = as_bf16(z_bf16);
            const bf16 *Bb = as_bf16(beta_bf16);
            const bf16 *Ab = as_bf16(a_bf16);
            const float *AL = as_f32(A_log_f32);
            const float *DT = as_f32(dt_bias_f32);
            const float *NW = as_f32(norm_f32);
            float *St = as_f32m(state_f32);
            bf16 *Ou = as_bf16m(out_bf16);
            switch (lpd)
            {
            case 1:
                gdn_scan_slm<1>(dev, QKV, Z, Bb, Ab, AL, DT, NW, St, Ou, T,
                                nkh, nvh, dk, dv, eps);
                return;
            case 2:
                gdn_scan_slm<2>(dev, QKV, Z, Bb, Ab, AL, DT, NW, St, Ou, T,
                                nkh, nvh, dk, dv, eps);
                return;
            case 4:
                gdn_scan_slm<4>(dev, QKV, Z, Bb, Ab, AL, DT, NW, St, Ou, T,
                                nkh, nvh, dk, dv, eps);
                return;
            case 8:
                gdn_scan_slm<8>(dev, QKV, Z, Bb, Ab, AL, DT, NW, St, Ou, T,
                                nkh, nvh, dk, dv, eps);
                return;
            default:
                break;
            }
        }
        gdn_recurrent_global(dev, qkv_bf16, z_bf16, beta_bf16, a_bf16,
                             A_log_f32, dt_bias_f32, norm_f32, state_f32,
                             out_bf16, T, nkh, nvh, dk, dv, eps);
    }

    // Reference scan: state in device memory, one lane per output column, one
    // work-group per value head. Kept for head geometries whose state does not
    // fit SLM and as the shape the SLM tier is checked against.
    void gdn_recurrent_global(int dev, const Buf &qkv_bf16, const Buf &z_bf16,
                              const Buf &beta_bf16, const Buf &a_bf16,
                              const Buf &A_log_f32, const Buf &dt_bias_f32,
                              const Buf &norm_f32, const Buf &state_f32,
                              const Buf &out_bf16, int64_t T, int nkh, int nvh,
                              int dk, int dv, float eps)
    {
        if (nvh < 1 || nkh < 1 || nvh % nkh || dk < 1 || dv < 1)
        {
            throw std::runtime_error("gdn_recurrent: invalid head geometry");
        }
        const bf16 *QKV = as_bf16(qkv_bf16);
        const bf16 *Z = as_bf16(z_bf16);
        const bf16 *B = as_bf16(beta_bf16);
        const bf16 *A = as_bf16(a_bf16);
        const float *AL = as_f32(A_log_f32);
        const float *DT = as_f32(dt_bias_f32);
        const float *NW = as_f32(norm_f32);
        float *State = as_f32m(state_f32);
        bf16 *Out = as_bf16m(out_bf16);
        const int64_t kd_all = static_cast<int64_t>(nkh) * dk;
        const int64_t vd_all = static_cast<int64_t>(nvh) * dv;
        const int repeat = nvh / nkh;
        constexpr int WG = kWG;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> qbuf(dk, h);
            sycl::local_accessor<float, 1> kbuf(dk, h);
            sycl::local_accessor<float, 1> obuf(dv, h);
            sycl::local_accessor<float, 1> red(WG, h);
            h.parallel_for(sycl::nd_range<1>(static_cast<int64_t>(nvh) * WG, WG),
                           [=](sycl::nd_item<1> it) {
                               const int vh = static_cast<int>(it.get_group(0));
                               const int tid = static_cast<int>(it.get_local_id(0));
                               const int kh = vh / repeat;
                               float *st = State + static_cast<int64_t>(vh) * dk * dv;
                               const float qscale = 1.0f / sycl::sqrt(static_cast<float>(dk));

                               for (int64_t t = 0; t < T; ++t)
                               {
                                   const bf16 *row = QKV + t * (2 * kd_all + vd_all);
                                   float sq = 0.0f;
                                   for (int d = tid; d < dk; d += WG)
                                   {
                                       const float q = static_cast<float>(row[kh * dk + d]);
                                       qbuf[d] = q;
                                       sq += static_cast<float>(bf16(q * q));
                                   }
                                   red[tid] = sq;
                                   it.barrier(sycl::access::fence_space::local_space);
                                   for (int off = WG / 2; off > 0; off >>= 1)
                                   {
                                       if (tid < off)
                                       {
                                           red[tid] += red[tid + off];
                                       }
                                       it.barrier(sycl::access::fence_space::local_space);
                                   }
                                   const bf16 qsum(red[0]);
                                   const bf16 qeps(
                                       static_cast<float>(qsum) + 1.0e-6f);
                                   const bf16 qrn(
                                       1.0f /
                                       sycl::sqrt(static_cast<float>(qeps)));
                                   for (int d = tid; d < dk; d += WG)
                                   {
                                       qbuf[d] =
                                           static_cast<float>(bf16(
                                               qbuf[d] *
                                               static_cast<float>(qrn))) *
                                           qscale;
                                   }
                                   it.barrier(sycl::access::fence_space::local_space);

                                   float sk = 0.0f;
                                   for (int d = tid; d < dk; d += WG)
                                   {
                                       const float k =
                                           static_cast<float>(row[kd_all + kh * dk + d]);
                                       kbuf[d] = k;
                                       sk += static_cast<float>(bf16(k * k));
                                   }
                                   red[tid] = sk;
                                   it.barrier(sycl::access::fence_space::local_space);
                                   for (int off = WG / 2; off > 0; off >>= 1)
                                   {
                                       if (tid < off)
                                       {
                                           red[tid] += red[tid + off];
                                       }
                                       it.barrier(sycl::access::fence_space::local_space);
                                   }
                                   const bf16 ksum(red[0]);
                                   const bf16 keps(
                                       static_cast<float>(ksum) + 1.0e-6f);
                                   const bf16 krn(
                                       1.0f /
                                       sycl::sqrt(static_cast<float>(keps)));
                                   for (int d = tid; d < dk; d += WG)
                                   {
                                       kbuf[d] = static_cast<float>(
                                           bf16(kbuf[d] *
                                                static_cast<float>(krn)));
                                   }
                                   it.barrier(sycl::access::fence_space::local_space);

                                   const float bv = static_cast<float>(
                                       B[t * static_cast<int64_t>(nvh) + vh]);
                                   const float beta = static_cast<float>(
                                       bf16(1.0f /
                                            (1.0f + sycl::exp(-bv))));
                                   const float av = static_cast<float>(
                                                        A[t * static_cast<int64_t>(nvh) + vh]) +
                                                    DT[vh];
                                   const float softplus =
                                       av > 20.0f ? av : sycl::log(1.0f + sycl::exp(av));
                                   const float decay =
                                       sycl::exp(-sycl::exp(AL[vh]) * softplus);

                                   for (int d = tid; d < dv; d += WG)
                                   {
                                       float pred = 0.0f;
                                       for (int j = 0; j < dk; ++j)
                                       {
                                           float &s = st[static_cast<int64_t>(j) * dv + d];
                                           s *= decay;
                                           pred = sycl::fma(kbuf[j], s, pred);
                                       }
                                       const float vv = static_cast<float>(
                                           row[2 * kd_all + static_cast<int64_t>(vh) * dv + d]);
                                       const float delta = (vv - pred) * beta;
                                       float ov = 0.0f;
                                       for (int j = 0; j < dk; ++j)
                                       {
                                           float &s = st[static_cast<int64_t>(j) * dv + d];
                                           s = sycl::fma(kbuf[j], delta, s);
                                           ov = sycl::fma(qbuf[j], s, ov);
                                       }
                                       obuf[d] = static_cast<float>(bf16(ov));
                                   }
                                   it.barrier(sycl::access::fence_space::local_space);

                                   float so = 0.0f;
                                   for (int d = tid; d < dv; d += WG)
                                   {
                                       so = sycl::fma(obuf[d], obuf[d], so);
                                   }
                                   red[tid] = so;
                                   it.barrier(sycl::access::fence_space::local_space);
                                   for (int off = WG / 2; off > 0; off >>= 1)
                                   {
                                       if (tid < off)
                                       {
                                           red[tid] += red[tid + off];
                                       }
                                       it.barrier(sycl::access::fence_space::local_space);
                                   }
                                   const float rn = 1.0f /
                                                    sycl::sqrt(red[0] /
                                                                   static_cast<float>(dv) +
                                                               eps);
                                   for (int d = tid; d < dv; d += WG)
                                   {
                                       const int64_t oi =
                                           (t * static_cast<int64_t>(nvh) + vh) * dv + d;
                                       const float zv = static_cast<float>(Z[oi]);
                                       const float zg = zv / (1.0f + sycl::exp(-zv));
                                       const bf16 xh(obuf[d] * rn);
                                       const bf16 weighted(
                                           static_cast<float>(xh) * NW[d]);
                                       Out[oi] = bf16(
                                           static_cast<float>(weighted) * zg);
                                   }
                                   it.barrier(sycl::access::fence_space::local_space);
                               }
                           });
        });
    }

    // One work-group; each stage reproduces its standalone kernel bit-for-bit
    // (same strided loops, same kWG halving tree), stages separated by local
    // barriers with the row carried in SLM.
    void moe_tail(int dev, const Buf &acc_f64, const Buf &post_scale, const Buf &ffw_scale, const Buf &xn_bf16,
                  int64_t D, float eps) override
    {
        const double *A = static_cast<const double *>(acc_f64.p);
        const float *S1 = as_f32(post_scale);
        const float *S2 = as_f32(ffw_scale);
        bf16 *Xn = as_bf16m(xn_bf16);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<sycl::ext::oneapi::bfloat16, 1> row(D, h);
            sycl::local_accessor<float, 1> slm(kWG, h);
            h.parallel_for(sycl::nd_range<1>(kWG, kWG), [=](sycl::nd_item<1> it) {
                const int tid = static_cast<int>(it.get_local_id(0));
                // 1) round_f64_to_bf16: two-step f64->f32->bf16
                for (int64_t i = tid; i < D; i += kWG)
                {
                    row[i] = bf16(static_cast<float>(A[i]));
                }
                it.barrier(sycl::access::fence_space::local_space);
                // 2) rmsnorm(row, S1) — identical reduction to rmsnorm()
                float s = 0.0f;
                for (int64_t i = tid; i < D; i += kWG)
                {
                    const float v = static_cast<float>(row[i]);
                    s = sycl::fma(v, v, s);
                }
                slm[tid] = s;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                {
                    if (tid < off)
                    {
                        slm[tid] += slm[tid + off];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const float rn1 = cr_rn_f32(cr_div_f32(slm[0], static_cast<float>(D)) + eps);
                it.barrier(sycl::access::fence_space::local_space);
                // 3) mn = bf16(f32(row)*rn1*S1); x = bf16(f32(xn) + f32(mn)) — strided
                // disjoint read-then-write per element, barrier before the next pass.
                for (int64_t i = tid; i < D; i += kWG)
                {
                    const bf16 mn = bf16(static_cast<float>(row[i]) * rn1 * S1[i]);
                    row[i] = bf16(static_cast<float>(Xn[i]) + static_cast<float>(mn));
                }
                it.barrier(sycl::access::fence_space::local_space);
                // 4) rmsnorm(row, S2) -> Xn
                float s2 = 0.0f;
                for (int64_t i = tid; i < D; i += kWG)
                {
                    const float v = static_cast<float>(row[i]);
                    s2 = sycl::fma(v, v, s2);
                }
                slm[tid] = s2;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                {
                    if (tid < off)
                    {
                        slm[tid] += slm[tid + off];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const float rn2 = cr_rn_f32(cr_div_f32(slm[0], static_cast<float>(D)) + eps);
                for (int64_t i = tid; i < D; i += kWG)
                {
                    Xn[i] = bf16(static_cast<float>(row[i]) * rn2 * S2[i]);
                }
            });
        });
    }

    // Post-attention tail, one WG per row: x = round_bf16(f32(attn_f32[r]));
    // mn = rmsnorm(x, post_scale); h1 = round_bf16(f32(mn) + f32(h));
    // xn = rmsnorm(h1, ffw_scale). Stage math identical to the standalone
    // round_to_bf16 / rmsnorm / add_bf16 / rmsnorm chain (CR rn makes the norm
    // reciprocal kernel-independent, which is what licenses tail fusion).
    void attn_tail(int dev, const Buf &attn_f32, const Buf &post_scale, const Buf &h_bf16, const Buf &ffw_scale,
                   const Buf &h1_bf16, const Buf &xn_bf16, int64_t rows, int64_t D, float eps) override
    {
        const float *A = as_f32(attn_f32);
        const float *S1 = as_f32(post_scale);
        const bf16 *Hb = as_bf16(h_bf16);
        const float *S2 = as_f32(ffw_scale);
        bf16 *H1 = as_bf16m(h1_bf16);
        bf16 *Xn = as_bf16m(xn_bf16);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<bf16, 1> row(D, h);
            sycl::local_accessor<float, 1> slm(kWG, h);
            h.parallel_for(sycl::nd_range<1>(rows * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int64_t r = it.get_group(0);
                const int tid = static_cast<int>(it.get_local_id(0));
                const float *ar = A + r * D;
                const bf16 *hr = Hb + r * D;
                bf16 *h1r = H1 + r * D;
                bf16 *xnr = Xn + r * D;
                for (int64_t i = tid; i < D; i += kWG)
                {
                    row[i] = bf16(ar[i]); // round_to_bf16
                }
                it.barrier(sycl::access::fence_space::local_space);
                float s = 0.0f;
                for (int64_t i = tid; i < D; i += kWG)
                {
                    const float v = static_cast<float>(row[i]);
                    s = sycl::fma(v, v, s);
                }
                slm[tid] = s;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                {
                    if (tid < off)
                    {
                        slm[tid] += slm[tid + off];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const float rn1 = cr_rn_f32(cr_div_f32(slm[0], static_cast<float>(D)) + eps);
                it.barrier(sycl::access::fence_space::local_space);
                for (int64_t i = tid; i < D; i += kWG)
                {
                    const bf16 mn = bf16(static_cast<float>(row[i]) * rn1 * S1[i]);
                    const bf16 h1 = bf16(static_cast<float>(mn) + static_cast<float>(hr[i]));
                    h1r[i] = h1;
                    row[i] = h1;
                }
                it.barrier(sycl::access::fence_space::local_space);
                float s2 = 0.0f;
                for (int64_t i = tid; i < D; i += kWG)
                {
                    const float v = static_cast<float>(row[i]);
                    s2 = sycl::fma(v, v, s2);
                }
                slm[tid] = s2;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                {
                    if (tid < off)
                    {
                        slm[tid] += slm[tid + off];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const float rn2 = cr_rn_f32(cr_div_f32(slm[0], static_cast<float>(D)) + eps);
                for (int64_t i = tid; i < D; i += kWG)
                {
                    xnr[i] = bf16(static_cast<float>(row[i]) * rn2 * S2[i]);
                }
            });
        });
    }

    // round_to_bf16 + rmsnorm fused, one WG per row (stage math identical).
    void round_norm(int dev, const Buf &x_f32, const Buf &scale, const Buf &y_bf16, int64_t rows, int64_t D,
                    float eps) override
    {
        const float *X = as_f32(x_f32);
        const float *S = as_f32(scale);
        bf16 *Y = as_bf16m(y_bf16);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<bf16, 1> row(D, h);
            sycl::local_accessor<float, 1> slm(kWG, h);
            h.parallel_for(sycl::nd_range<1>(rows * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int64_t r = it.get_group(0);
                const int tid = static_cast<int>(it.get_local_id(0));
                const float *xr = X + r * D;
                bf16 *yr = Y + r * D;
                for (int64_t i = tid; i < D; i += kWG)
                {
                    row[i] = bf16(xr[i]);
                }
                it.barrier(sycl::access::fence_space::local_space);
                float s = 0.0f;
                for (int64_t i = tid; i < D; i += kWG)
                {
                    const float v = static_cast<float>(row[i]);
                    s = sycl::fma(v, v, s);
                }
                slm[tid] = s;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                {
                    if (tid < off)
                    {
                        slm[tid] += slm[tid + off];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const float rn = cr_rn_f32(cr_div_f32(slm[0], static_cast<float>(D)) + eps);
                for (int64_t i = tid; i < D; i += kWG)
                {
                    yr[i] = bf16(static_cast<float>(row[i]) * rn * S[i]);
                }
            });
        });
    }

    // One GEMV pass over row-concatenated weights, outputs split across up to
    // three destination buffers (bf16, unclipped). Per-output accumulation
    // identical to matmul()'s GEMV path: bitwise interchangeable with separate
    // matmuls over row-offset views of w. Decode-sized (GEMV only; prefill
    // keeps separate matmuls for the tiled/DPAS paths).
    void matmul_split(int dev, const Buf &x, const Buf &w, const Buf &y0, int64_t O0, const Buf &y1, int64_t O1,
                      const Buf &y2, int64_t O2, int64_t T, int64_t D) override
    {
        const bf16 *X = as_bf16(x);
        const bf16 *W = as_bf16(w);
        bf16 *Y0 = as_bf16m(y0);
        bf16 *Y1 = O1 ? as_bf16m(y1) : nullptr;
        bf16 *Y2 = O2 ? as_bf16m(y2) : nullptr;
        const int64_t Ot = O0 + O1 + O2;
        if (!gemv_block_)
        { // dense/E2B decode: unblocked (baseline; gemv_block_ off)
            const int64_t outs = T * Ot;
            const int64_t per_wg = kWG / kSG;
            const int64_t wgs = (outs + per_wg - 1) / per_wg;
            qs_[dev].parallel_for(sycl::nd_range<1>(wgs * kWG, kWG),
                                  [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                      auto sg = it.get_sub_group();
                                      const int64_t oi = it.get_group(0) * per_wg + sg.get_group_id()[0];
                                      if (oi >= outs)
                                      {
                                          return;
                                      }
                                      const int64_t t = oi / Ot, o = oi % Ot;
                                      const bf16 *xr = X + t * D;
                                      const bf16 *wr = W + o * D;
                                      float acc = 0.0f; // EXACT matmul-GEMV accumulation
                                      for (int64_t d = sg.get_local_id()[0]; d < D; d += kSG)
                                      {
                                          acc = sycl::fma(static_cast<float>(xr[d]), static_cast<float>(wr[d]), acc);
                                      }
                                      acc = sg_sum(sg, acc);
                                      if (sg.get_local_id()[0] != 0)
                                      {
                                          return;
                                      }
                                      if (o < O0)
                                      {
                                          Y0[t * O0 + o] = bf16(acc);
                                      }
                                      else if (o < O0 + O1)
                                      {
                                          Y1[t * O1 + (o - O0)] = bf16(acc);
                                      }
                                      else
                                      {
                                          Y2[t * O2 + (o - O0 - O1)] = bf16(acc);
                                      }
                                  });
            return;
        }
        // Register-blocked like matmul()'s GEMV: kRB consecutive rows of the
        // row-concatenated weight per subgroup, each row's fma chain and sg_sum
        // tree EXACTLY the single-row order (bitwise-identical outputs). The
        // store demux runs per row, so a block may straddle Y0/Y1/Y2.
        constexpr int kRB = 4;
        const int64_t oblk = (Ot + kRB - 1) / kRB;
        const int64_t outs = T * oblk;
        const int64_t per_wg = kWG / kSG;
        const int64_t wgs = (outs + per_wg - 1) / per_wg;
        qs_[dev].parallel_for(sycl::nd_range<1>(wgs * kWG, kWG),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                  auto sg = it.get_sub_group();
                                  const int64_t bi = it.get_group(0) * per_wg + sg.get_group_id()[0];
                                  if (bi >= outs)
                                  {
                                      return;
                                  }
                                  const int64_t t = bi / oblk, o0b = (bi % oblk) * kRB;
                                  const int rlim = static_cast<int>(sycl::min<int64_t>(kRB, Ot - o0b));
                                  const bf16 *xr = X + t * D;
                                  const bf16 *wr = W + o0b * D;
                                  float acc[kRB] = {0.0f, 0.0f, 0.0f, 0.0f}; // EXACT matmul-GEMV accumulation per row
                                  if (rlim == kRB)
                                  {
                                      for (int64_t d = sg.get_local_id()[0]; d < D; d += kSG)
                                      {
                                          const float xv = static_cast<float>(xr[d]);
#pragma unroll
                                          for (int r = 0; r < kRB; ++r)
                                              acc[r] = sycl::fma(xv, static_cast<float>(wr[r * D + d]), acc[r]);
                                      }
                                  }
                                  else
                                  {
                                      for (int64_t d = sg.get_local_id()[0]; d < D; d += kSG)
                                      {
                                          const float xv = static_cast<float>(xr[d]);
                                          for (int r = 0; r < rlim; ++r)
                                              acc[r] = sycl::fma(xv, static_cast<float>(wr[r * D + d]), acc[r]);
                                      }
                                  }
                                  for (int r = 0; r < rlim; ++r)
                                  {
                                      const float red = sg_sum(sg, acc[r]);
                                      if (sg.get_local_id()[0] != 0)
                                          continue;
                                      const int64_t o = o0b + r;
                                      if (o < O0)
                                          Y0[t * O0 + o] = bf16(red);
                                      else if (o < O0 + O1)
                                          Y1[t * O1 + (o - O0)] = bf16(red);
                                      else
                                          Y2[t * O2 + (o - O0 - O1)] = bf16(red);
                                  }
                              });
    }

    // ---- Q8_0 weight tier (backend.h "Q8_0 weight tier"). Weights are the
    // SOA repack of llama.cpp q8_0 blocks (bit-identical quants — see the
    // load-time quantizer in gpu_model.cpp); every kernel below has a fixed
    // per-output reduction order (lane-strided k + sg_sum tree, exactly the
    // bf16 GEMV's shape), so runs are bitwise-deterministic per config. ----

    void set_mmvq(bool on) override
    {
        const char *e = std::getenv("ORACLE_GPU_MMVQ");
        mmvq_ = e ? (e[0] != '0') : on;
    }

    void reserve_q8_activations(int dev, int64_t elements) override
    {
        if (elements < 0 || elements % 32)
        {
            throw std::runtime_error(
                "Q8 activation reservation must be a nonnegative multiple "
                "of 32 elements");
        }
        ensure_q8_scratch(q8_xq_, dev, elements);
        ensure_q8_scratch(q8_xd_, dev, elements / 16);
    }

    void reserve_attn_scratch(int dev, int64_t chunk, int64_t heads, int64_t kv_heads, int64_t head_dim,
                              int64_t max_seq, int64_t decode_rows) override
    {
        if (chunk < 1 || heads < 1 || max_seq < 1)
        {
            return;
        }
#if ORACLE_GPU_DNNL
        // The fused SDPA tier needs no scratch. Build its widest partition now:
        // if that works, gemm_attention is only a per-shape fallback and its
        // context-scaled score/prob surfaces are not reserved (192 MiB/card).
        // If it fails, SDPA is off for every device and they all reserve.
        bool gemm = true;
        const int64_t widest = std::min(chunk, max_seq);
        if (sdpa_on_ && flash_prefill_ && widest >= 2 && kv_heads >= 1 && heads % kv_heads == 0)
        {
            try
            {
                sdpa_part(dev, widest, max_seq, static_cast<int>(heads), static_cast<int>(kv_heads),
                          static_cast<int>(head_dim));
                gemm = false;
            }
            catch (const std::exception &e)
            {
                std::fprintf(stderr, "[sdpa] disabled, using gemm_attention: %s\n", e.what());
                sdpa_on_ = false;
                for (int d = 0; d < dev; ++d)
                {
                    reserve_gemm_attention(d, chunk, max_seq);
                }
            }
        }
        if (gemm)
        {
            reserve_gemm_attention(dev, chunk, max_seq);
        }
#endif
        // Global-memory scores. With the fast-prefill tier every T > 1 chunk
        // takes the flash path, so the only users are the decode tiers (and
        // verify, which decodes row by row): n*M f32 at M <= max_seq.
        // Without it, a prefill chunk past kScoreSlmCap runs attn_core on
        // T*n*M gmem scores, handing off to the streaming tier above
        // kScoreGmemLimit, so that limit is the bound.
        if (flash_prefill_)
        {
            ensure_scores(dev, heads * max_seq);
        }
        else if (max_seq > kScoreSlmCap)
        {
            ensure_scores(dev, std::min(chunk * heads * max_seq, kScoreGmemLimit / 4));
        }
        // The exact Qwen decode tier's partials. Its split grows with depth
        // (512 -> 1024 -> 2048 keys), so a decode needs the most partials just
        // below a split change (32K, 64K keys), not at max_seq where prewarm's
        // decode runs. attention_rows puts up to attn_rows_cap_ verify rows in
        // one launch; the fused XMX kernel needs nothing else, the two-phase
        // ESIMD kernels (ORACLE_QWEN_XMX=0) also need every row's f32
        // probabilities and tile maxima. The bounds are final, so fit them
        // exactly (pow2 growth is for requirements that creep upward).
        if (qwen_esimd_tier(heads, kv_heads, head_dim))
        {
            const int64_t rows =
                qwen_rows_tier(heads, kv_heads, head_dim) ? std::clamp<int64_t>(decode_rows, 1, attn_rows_cap_) : 1;
            const int G = static_cast<int>(heads / kv_heads);
            const int64_t splits = qwen_splits_bound(max_seq, G);
            if (qwen_xmx_on())
            {
                reserve_exact(flash_part_, dev, rows * heads * splits * (head_dim + 2) * 4);
            }
            else
            {
                const int64_t tiles = (max_seq + 63) / 64;
                if (rows > 1)
                {
                    reserve_exact(scores_scratch_, dev, rows * heads * max_seq * 4);
                }
                reserve_exact(flash_part_, dev, rows * heads * (splits * (head_dim + 2) + tiles) * 4);
            }
        }
    }

    // Exact-fit growth of a per-device scratch whose final bound is known.
    void reserve_exact(std::vector<Buf> &v, int dev, int64_t bytes)
    {
        if (v.size() < devs_.size())
        {
            v.resize(devs_.size());
        }
        Buf &b = v[static_cast<size_t>(dev)];
        if (b.bytes >= bytes)
        {
            return;
        }
        qs_[dev].wait();
        if (b)
        {
            release(b);
        }
        b = alloc(dev, bytes);
    }

#if ORACLE_GPU_DNNL
    // gemm_attention (the oneDNN/DPAS prefill tier) blocks the queries so
    // scores stay under gemm_cap_, then sizes the block from the depth -- so
    // every new depth is a slightly different exact-fit request. Take both
    // buffers straight to the cap once.
    void reserve_gemm_attention(int dev, int64_t chunk, int64_t max_seq)
    {
        const int64_t sc = std::min(chunk * max_seq * 4, gemm_cap_);
        if (gsc_.size() < devs_.size())
        {
            gsc_.resize(devs_.size());
            gpr_.resize(devs_.size());
        }
        ensure_bytes(dev, gsc_[static_cast<size_t>(dev)], sc);
        ensure_bytes(dev, gpr_[static_cast<size_t>(dev)], sc / 2);
        gemm_attn_reserved_ = true;
    }
#endif

    // pow2-grow a per-device scratch (same pattern as ensure_flash_part).
    void ensure_q8_scratch(std::vector<Buf> &v, int dev, int64_t bytes)
    {
        if (v.size() < devs_.size())
        {
            v.resize(devs_.size());
        }
        Buf &b = v[static_cast<size_t>(dev)];
        if (b.bytes >= bytes)
        {
            return;
        }
        qs_[dev].wait();
        if (b)
        {
            release(b);
        }
        int64_t cap = 1 << 16;
        while (cap < bytes)
        {
            cap <<= 1;
        }
        b = alloc(dev, cap);
    }

    void dequant_q8(int dev, const QW &w, const Buf &out_bf16, int64_t rows, int64_t D) override
    {
        const int8_t *QS = static_cast<const int8_t *>(w.qs.p);
        const sycl::half *DS = static_cast<const sycl::half *>(w.d.p);
        bf16 *Y = as_bf16m(out_bf16);
        const int64_t nb32 = D / 32;
        qs_[dev].parallel_for(sycl::range<1>(static_cast<size_t>(rows * D)), [=](sycl::id<1> gid) {
            const int64_t i = static_cast<int64_t>(gid[0]);
            const int64_t r = i / D, k = i % D;
            Y[i] = bf16(static_cast<float>(QS[i]) * static_cast<float>(DS[r * nb32 + k / 32]));
        });
    }

    // Activation quantization for MMVQ: per 32-block d = amax/127 (f16-stored),
    // q = roundf(x * (1.0f/d)) — the same recipe as the weights, over bf16
    // activations widened to f32. One work-item per block; no cross-item
    // reduction => deterministic.
    void quant_x_q8(int dev, const Buf &x, int64_t rows, int64_t D)
    {
        ensure_q8_scratch(q8_xq_, dev, rows * D);
        ensure_q8_scratch(q8_xd_, dev, rows * (D / 32) * 2);
        const bf16 *X = as_bf16(x);
        int8_t *Q = static_cast<int8_t *>(q8_xq_[static_cast<size_t>(dev)].p);
        sycl::half *Dd = static_cast<sycl::half *>(q8_xd_[static_cast<size_t>(dev)].p);
        const int64_t nb = rows * (D / 32);
        qs_[dev].parallel_for(sycl::range<1>(static_cast<size_t>(nb)), [=](sycl::id<1> gid) {
            const int64_t b = static_cast<int64_t>(gid[0]);
            const int64_t base = b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i)
            {
                amax = sycl::fmax(amax, sycl::fabs(static_cast<float>(X[base + i])));
            }
            const float d = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            Dd[b] = sycl::half(d);
            for (int i = 0; i < 32; ++i)
            {
                Q[base + i] = static_cast<int8_t>(sycl::round(static_cast<float>(X[base + i]) * id));
            }
        });
    }

    // Shared q8 GEMV core: one subgroup per output row of the (optionally
    // row-concatenated) weight, outputs demuxed to up to three destinations.
    // Variant A (default): per-element dequant f32(q)*f32(d) fma'd against
    // bf16 x — lanes stride 4 quants (one aligned int load) so a subgroup
    // pass covers 128 contiguous weight bytes. Variant B (mmvq_): x
    // pre-quantized by quant_x_q8; each lane owns whole 32-blocks, the block
    // dot runs int8*int8->int32 (the dp4a idiom), acc += f32(dw)*f32(dx)*sumi.
    void q8_gemv(int dev, const Buf &x, const QW &w, int64_t T, int64_t D, const Buf &y0, int64_t O0, bool y0_f32,
                 const Buf &y1, int64_t O1, const Buf &y2, int64_t O2)
    {
        const int8_t *QS = static_cast<const int8_t *>(w.qs.p);
        const sycl::half *DS = static_cast<const sycl::half *>(w.d.p);
        bf16 *Y0b = y0_f32 ? nullptr : as_bf16m(y0);
        float *Y0f = y0_f32 ? as_f32m(y0) : nullptr;
        bf16 *Y1 = O1 ? as_bf16m(y1) : nullptr;
        bf16 *Y2 = O2 ? as_bf16m(y2) : nullptr;
        const int64_t Ot = O0 + O1 + O2;
        const int64_t outs = T * Ot;
        const int64_t per_wg = kWG / kSG;
        const int64_t wgs = (outs + per_wg - 1) / per_wg;
        const int64_t nb32 = D / 32;
        if (mmvq_)
        {
            quant_x_q8(dev, x, T, D);
            const int8_t *XQ = static_cast<const int8_t *>(q8_xq_[static_cast<size_t>(dev)].p);
            const sycl::half *XD = static_cast<const sycl::half *>(q8_xd_[static_cast<size_t>(dev)].p);
            qs_[dev].parallel_for(
                sycl::nd_range<1>(wgs * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                    auto sg = it.get_sub_group();
                    const int64_t oi = it.get_group(0) * per_wg + sg.get_group_id()[0];
                    if (oi >= outs)
                    {
                        return;
                    }
                    const int64_t t = oi / Ot, o = oi % Ot;
                    const int32_t *wr = reinterpret_cast<const int32_t *>(QS + o * D);
                    const int32_t *xr = reinterpret_cast<const int32_t *>(XQ + t * D);
                    const sycl::half *wd = DS + o * nb32;
                    const sycl::half *xd = XD + t * nb32;
                    float acc = 0.0f;
                    for (int64_t b = sg.get_local_id()[0]; b < nb32; b += kSG)
                    {
                        const int32_t *wv = wr + b * 8;
                        const int32_t *xv = xr + b * 8;
                        int sumi = 0;
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                        {
                            const int32_t a = wv[i], c = xv[i];
                            sumi = dot4_i8(a, c, sumi);
                        }
                        acc = sycl::fma(static_cast<float>(wd[b]) * static_cast<float>(xd[b]), static_cast<float>(sumi),
                                        acc);
                    }
                    acc = sg_sum(sg, acc);
                    if (sg.get_local_id()[0] != 0)
                        return;
                    if (o < O0)
                    {
                        if (Y0f)
                            Y0f[t * O0 + o] = acc;
                        else
                            Y0b[t * O0 + o] = bf16(acc);
                    }
                    else if (o < O0 + O1)
                    {
                        Y1[t * O1 + (o - O0)] = bf16(acc);
                    }
                    else
                    {
                        Y2[t * O2 + (o - O0 - O1)] = bf16(acc);
                    }
                });
            return;
        }
        const bf16 *X = as_bf16(x);
        qs_[dev].parallel_for(sycl::nd_range<1>(wgs * kWG, kWG),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                  auto sg = it.get_sub_group();
                                  const int64_t oi = it.get_group(0) * per_wg + sg.get_group_id()[0];
                                  if (oi >= outs)
                                  {
                                      return;
                                  }
                                  const int64_t t = oi / Ot, o = oi % Ot;
                                  const bf16 *xr = X + t * D;
                                  const int8_t *wr = QS + o * D;
                                  const sycl::half *dr = DS + o * nb32;
                                  float acc = 0.0f;
                                  for (int64_t k = sg.get_local_id()[0] * 4; k < D; k += kSG * 4)
                                  {
                                      const int32_t wv = *reinterpret_cast<const int32_t *>(wr + k);
                                      const float dsc = static_cast<float>(dr[k >> 5]);
                                      acc = sycl::fma(dsc * static_cast<float>(static_cast<int8_t>(wv & 0xFF)),
                                                      static_cast<float>(xr[k + 0]), acc);
                                      acc = sycl::fma(dsc * static_cast<float>(static_cast<int8_t>((wv >> 8) & 0xFF)),
                                                      static_cast<float>(xr[k + 1]), acc);
                                      acc = sycl::fma(dsc * static_cast<float>(static_cast<int8_t>((wv >> 16) & 0xFF)),
                                                      static_cast<float>(xr[k + 2]), acc);
                                      acc = sycl::fma(dsc * static_cast<float>(static_cast<int8_t>((wv >> 24) & 0xFF)),
                                                      static_cast<float>(xr[k + 3]), acc);
                                  }
                                  acc = sg_sum(sg, acc);
                                  if (sg.get_local_id()[0] != 0)
                                  {
                                      return;
                                  }
                                  if (o < O0)
                                  {
                                      if (Y0f)
                                      {
                                          Y0f[t * O0 + o] = acc;
                                      }
                                      else
                                      {
                                          Y0b[t * O0 + o] = bf16(acc);
                                      }
                                  }
                                  else if (o < O0 + O1)
                                  {
                                      Y1[t * O1 + (o - O0)] = bf16(acc);
                                  }
                                  else
                                  {
                                      Y2[t * O2 + (o - O0 - O1)] = bf16(acc);
                                  }
                              });
    }

    // Batched q8 GEMV: ONE subgroup per output o, streams the weight row ONCE
    // and applies it to all T tokens (dequant in-register). Per-(t,o) lane
    // stride + sg_sum are identical to the T==1 q8 GEMV, so bitwise the same —
    // but the weight is read once for the whole batch instead of once per token
    // (the spec-decode verify of 2-9 tokens was paying Tx the weight bandwidth).
    void matmul_q8_tiled(int dev, const Buf &x, const QW &w, const Buf &y, int64_t T, int64_t D, int64_t O, bool y_f32)
    {
        constexpr int kTmax = 16; // spec verify batches (k+1 up to 16) dispatch here
        const int8_t *QS = static_cast<const int8_t *>(w.qs.p);
        const sycl::half *DS = static_cast<const sycl::half *>(w.d.p);
        const bf16 *X = as_bf16(x);
        bf16 *Yb = y_f32 ? nullptr : as_bf16m(y);
        float *Yf = y_f32 ? as_f32m(y) : nullptr;
        const int64_t nb32 = D / 32;
        const int64_t per_wg = kWG / kSG;
        const int64_t wgs = (O + per_wg - 1) / per_wg;
        const int Ti = static_cast<int>(T);
        qs_[dev].parallel_for(sycl::nd_range<1>(wgs * kWG, kWG),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                  auto sg = it.get_sub_group();
                                  const int64_t o = it.get_group(0) * per_wg + sg.get_group_id()[0];
                                  if (o >= O)
                                  {
                                      return;
                                  }
                                  const int8_t *wr = QS + o * D;
                                  const sycl::half *dr = DS + o * nb32;
                                  float acc[kTmax];
                                  for (int t = 0; t < kTmax; ++t)
                                  {
                                      acc[t] = 0.0f;
                                  }
                                  for (int64_t k = sg.get_local_id()[0] * 4; k < D; k += kSG * 4)
                                  {
                                      const int32_t wv = *reinterpret_cast<const int32_t *>(wr + k);
                                      const float dsc = static_cast<float>(dr[k >> 5]);
                                      const float w0 = dsc * static_cast<float>(static_cast<int8_t>(wv & 0xFF));
                                      const float w1 = dsc * static_cast<float>(static_cast<int8_t>((wv >> 8) & 0xFF));
                                      const float w2 = dsc * static_cast<float>(static_cast<int8_t>((wv >> 16) & 0xFF));
                                      const float w3 = dsc * static_cast<float>(static_cast<int8_t>((wv >> 24) & 0xFF));
                                      for (int t = 0; t < Ti; ++t)
                                      {
                                          const bf16 *xr = X + t * D;
                                          acc[t] = sycl::fma(w0, static_cast<float>(xr[k + 0]), acc[t]);
                                          acc[t] = sycl::fma(w1, static_cast<float>(xr[k + 1]), acc[t]);
                                          acc[t] = sycl::fma(w2, static_cast<float>(xr[k + 2]), acc[t]);
                                          acc[t] = sycl::fma(w3, static_cast<float>(xr[k + 3]), acc[t]);
                                      }
                                  }
                                  for (int t = 0; t < Ti; ++t)
                                  {
                                      const float r = sg_sum(sg, acc[t]);
                                      if (sg.get_local_id()[0] != 0)
                                      {
                                          continue;
                                      }
                                      if (Yf)
                                      {
                                          Yf[t * O + o] = r;
                                      }
                                      else
                                      {
                                          Yb[t * O + o] = bf16(r);
                                      }
                                  }
                              });
    }

    // True int8/XMX q8 matmul for a small batch (spec verify). Activations are
    // int8-quantized per 32-block; each 32-K group is one int8 joint_matrix MMA
    // (8x16x32 s8xs8->s32) whose int32 tile is scaled by xd[m,g]*wd[o,g] and
    // f32-accumulated. The weight qs [O,D] loads directly as col-major B (no
    // VNNI repack, no memory doubling). Non-bitwise (int8 quant + XMX order) —
    // the same DPAS tier the bf16 verify uses. D%32==0, O%16==0 required.
    void matmul_q8_xmx(int dev, const Buf &x, const QW &w, const Buf &y, int64_t T, int64_t D, int64_t O, bool y_f32)
    {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        constexpr int MT = 8, NT = 16, KT = 32;
        ensure_q8_scratch(q8_xq_, dev, MT * D);            // int8 [8, D] (pad to 8 rows)
        ensure_q8_scratch(q8_xd_, dev, MT * (D / 32) * 2); // f16  [8, D/32]
        quant_x_q8(dev, x, T, D);                          // quant rows 0..T-1
        const int8_t *XQ = static_cast<const int8_t *>(q8_xq_[static_cast<size_t>(dev)].p);
        const sycl::half *XD = static_cast<const sycl::half *>(q8_xd_[static_cast<size_t>(dev)].p);
        const int8_t *WQ = static_cast<const int8_t *>(w.qs.p);        // [O, D] = col-major B
        const sycl::half *WD = static_cast<const sycl::half *>(w.d.p); // [O, D/32]
        bf16 *Yb = y_f32 ? nullptr : as_bf16m(y);
        float *Yf = y_f32 ? as_f32m(y) : nullptr;
        const int64_t ng = D / 32;
        const int64_t ntiles = O / NT;
        const int Ti = static_cast<int>(T);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<int32_t, 1> mm(MT * NT, h);
            sycl::local_accessor<float, 1> facc(MT * NT, h);
            h.parallel_for(sycl::nd_range<1>(ntiles * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(
                                                                   16)]] {
                auto sg = it.get_sub_group();
                const int64_t o0 = it.get_group(0) * NT;
                const int lid = static_cast<int>(it.get_local_id(0));
                for (int i = lid; i < MT * NT; i += 16)
                {
                    facc[i] = 0.0f;
                }
                sycl::group_barrier(it.get_group());
                jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, MT, KT, jm::layout::row_major> ma;
                jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, KT, NT, jm::layout::col_major> mb;
                jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, MT, NT> mc;
                for (int64_t g = 0; g < ng; ++g)
                {
                    const int64_t k0 = g * 32;
                    jm::joint_matrix_fill(sg, mc, 0);
                    jm::joint_matrix_load(
                        sg, ma, sycl::multi_ptr<const int8_t, sycl::access::address_space::global_space>(XQ + k0), D);
                    jm::joint_matrix_load(
                        sg, mb,
                        sycl::multi_ptr<const int8_t, sycl::access::address_space::global_space>(WQ + o0 * D + k0), D);
                    jm::joint_matrix_mad(sg, mc, ma, mb, mc);
                    jm::joint_matrix_store(
                        sg, mc, sycl::multi_ptr<int32_t, sycl::access::address_space::local_space>(mm.get_pointer()),
                        NT, jm::layout::row_major);
                    sycl::group_barrier(it.get_group());
                    for (int i = lid; i < MT * NT; i += 16)
                    {
                        const int m = i / NT, n = i % NT;
                        facc[i] += static_cast<float>(mm[i]) * static_cast<float>(XD[m * ng + g]) *
                                   static_cast<float>(WD[(o0 + n) * ng + g]);
                    }
                    sycl::group_barrier(it.get_group());
                }
                for (int i = lid; i < MT * NT; i += 16)
                {
                    const int m = i / NT, n = i % NT;
                    if (m >= Ti)
                    {
                        continue;
                    }
                    if (Yf)
                    {
                        Yf[m * O + o0 + n] = facc[i];
                    }
                    else
                    {
                        Yb[m * O + o0 + n] = bf16(facc[i]);
                    }
                }
            });
        });
    }

    // Weight-stationary MMVQ for a small batch (spec verify, 2-16 rows): one
    // subgroup per output streams the weight row ONCE and applies each 32-block
    // to every row's int8-quantized activations. Per row, the lane's block
    // order, the block dot (exact integer) and the fma chain are the T==1
    // MMVQ kernel's, and the subgroup sum is the same tree, so every row is
    // bitwise the T==1 result -- the weight is just read once per block
    // instead of once per row.
    void q8_gemv_rows(int dev, const Buf &x, const QW &w, int64_t T, int64_t D, const Buf &y, int64_t O, bool y_f32)
    {
        constexpr int kTmax = 16;
        if (T < 1 || T > kTmax)
        {
            throw std::runtime_error("q8_gemv_rows: 1-16 rows");
        }
        quant_x_q8(dev, x, T, D);
        const int8_t *QS = static_cast<const int8_t *>(w.qs.p);
        const sycl::half *DS = static_cast<const sycl::half *>(w.d.p);
        const int8_t *XQ = static_cast<const int8_t *>(q8_xq_[static_cast<size_t>(dev)].p);
        const sycl::half *XD = static_cast<const sycl::half *>(q8_xd_[static_cast<size_t>(dev)].p);
        bf16 *Yb = y_f32 ? nullptr : as_bf16m(y);
        float *Yf = y_f32 ? as_f32m(y) : nullptr;
        const int64_t nb32 = D / 32;
        const int64_t per_wg = kWG / kSG;
        const int64_t wgs = (O + per_wg - 1) / per_wg;
        const int Ti = static_cast<int>(T);
        qs_[dev].parallel_for(
            sycl::nd_range<1>(wgs * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                auto sg = it.get_sub_group();
                const int64_t o = it.get_group(0) * per_wg + sg.get_group_id()[0];
                if (o >= O)
                {
                    return;
                }
                const int32_t *wr = reinterpret_cast<const int32_t *>(QS + o * D);
                const sycl::half *wd = DS + o * nb32;
                // A lane's 32-byte block in one vector load (the subgroup then
                // reads 1 KB contiguously), the weight's once for all rows.
                using v8i = sycl::vec<int32_t, 8>;
                float acc[kTmax];
#pragma unroll
                for (int t = 0; t < kTmax; ++t)
                {
                    acc[t] = 0.0f;
                }
                for (int64_t b = sg.get_local_id()[0]; b < nb32; b += kSG)
                {
                    const v8i wv = *reinterpret_cast<const v8i *>(wr + b * 8);
                    const float wdb = static_cast<float>(wd[b]);
#pragma unroll
                    for (int t = 0; t < kTmax; ++t)
                    {
                        if (t < Ti)
                        {
                            const v8i xv = *reinterpret_cast<const v8i *>(XQ + t * D + b * 32);
                            int32_t sumi = 0;
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                            {
                                sumi = dot4_i8(wv[i], xv[i], sumi);
                            }
                            acc[t] = sycl::fma(wdb * static_cast<float>(XD[t * nb32 + b]), static_cast<float>(sumi),
                                               acc[t]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < kTmax; ++t)
                {
                    if (t < Ti)
                    {
                        const float r = sg_sum(sg, acc[t]);
                        if (sg.get_local_id()[0] == 0)
                        {
                            if (Yf)
                            {
                                Yf[t * O + o] = r;
                            }
                            else
                            {
                                Yb[t * O + o] = bf16(r);
                            }
                        }
                    }
                }
            });
    }

    void matmul_q8(int dev, const Buf &x, const QW &w, const Buf &y, int64_t T, int64_t D, int64_t O,
                   bool y_f32) override
    {
        // MMVQ (the Q8 default): a small batch (2-16 rows, a spec verify or an
        // MTP commit) runs the weight-stationary kernel, bitwise the T==1 MMVQ
        // per row. It used to take the per-(row, output) GEMV below 8 rows --
        // the weight read once per row, so Q8 MTP barely beat plain decode --
        // and the whole-weight dequant at 8+.
        if (T >= 2 && T <= 16 && mmvq_)
        {
            q8_gemv_rows(dev, x, w, T, D, y, O, y_f32);
            return;
        }
        // Without MMVQ, a small batch (2-16 tokens) reads the weight ONCE via the
        // tiled kernel — bit-identical to the variant-A per-token GEMV. Above 16,
        // the dequant-to-scratch path (below) amortizes over a real prefill
        // chunk. Was paying Tx the weight bandwidth on the T==1 GEMV per token,
        // and the scratch path is catastrophic for a tiny batch (materializes
        // all weights).
        if (T >= 2 && T <= 16 && !mmvq_)
        {
            // TRUE int8/XMX (matmul_q8_xmx): int8-quant the activations and run each
            // 32-K group as an int8 joint_matrix MMA on the systolic array (weight
            // loaded col-major straight from [O,D], no repack). CORRECT (gpu_tests
            // q8_xmx err 5e-4) but OPT-IN (ORACLE_Q8_XMX=1), NOT default — it's a
            // DOUBLE LOSS for the q8_0 verify: (1) NOT faster (71.8 vs 74ms tiled) —
            // the per-32-group scaling (120 groups x barrier + SLM store + scale)
            // negates the MMA speedup; the fine-grained q8_0 scales defeat the matrix
            // engine's batching; (2) int8-quantizing the ACTIVATIONS degrades the
            // verify (spec accept 0.5 -> 0.17). The tiled kernel (weight-once, exact
            // dequant, bf16 activations) is better on both. Kept for the record.
            static const bool q8_xmx = std::getenv("ORACLE_Q8_XMX") != nullptr;
            if (q8_xmx && flash_prefill_ && O <= 65536 && O % 16 == 0 && (D % 32) == 0)
            {
                matmul_q8_xmx(dev, x, w, y, T, D, O, y_f32);
                return;
            }
            // (dnnl_mm_q8 exists for oneDNN weight-decompression but this build
            // (2026.0, B70/xe_hp) doesn't implement it — s8-wei + grouped scales
            // fails to create at any M/dtype/layout; classic s8s8 scales are
            // per-output-channel, can't express per-32-K-group q8_0.)
            matmul_q8_tiled(dev, x, w, y, T, D, O, y_f32);
            return;
        }
        // NB: the dequant-to-bf16-scratch path materializes the WHOLE dequantized
        // weight, so it only pays off when T amortizes that (prefill chunks). For a
        // small batch (a spec verify of 2-9 tokens) it is catastrophic (24GB of
        // scratch traffic for a 12B layer stack) — small-batch q8 stays on the
        // weight-streaming batched GEMV below (q8_gemv handles T>1, weight read
        // once, dequant in-register — bit-identical to the T==1 GEMV).
        if (T >= 8)
        {
            // Prefill: dequant to bf16 scratch, delegate to matmul() (tiled/DPAS).
            // Costs one extra weight-stream (q8 read + bf16 write) per call —
            // amortized over the chunk's T tokens; prefill stays compute-bound.
            ensure_q8_scratch(q8_deq_, dev, O * D * 2);
            const Buf &s = q8_deq_[static_cast<size_t>(dev)];
            dequant_q8(dev, w, s, O, D);
            matmul(dev, x, s, y, T, D, O, y_f32, nullptr);
            return;
        }
        q8_gemv(dev, x, w, T, D, y, O, y_f32, Buf{}, 0, Buf{}, 0);
    }

    void matmul_split_q8(int dev, const Buf &x, const QW &w, const Buf &y0, int64_t O0, const Buf &y1, int64_t O1,
                         const Buf &y2, int64_t O2, int64_t T, int64_t D) override
    {
        q8_gemv(dev, x, w, T, D, y0, O0, /*y0_f32=*/false, y1, O1, y2, O2);
    }

    void moe_gemv_batch_q8(int dev, const Buf &x_bf16, const QW &w, const Buf &sel, int K, int64_t e_lo, int64_t Es,
                           int64_t stride_e, int64_t off_e, int64_t x_stride_k, const Buf &y_f32, int64_t D,
                           int64_t O) override
    {
        const int8_t *QS = static_cast<const int8_t *>(w.qs.p);
        const sycl::half *DS = static_cast<const sycl::half *>(w.d.p);
        const int32_t *Idx =
            reinterpret_cast<const int32_t *>(static_cast<const char *>(sel.p) + static_cast<int64_t>(K) * 8);
        float *Y = as_f32m(y_f32);
        const int64_t outs = static_cast<int64_t>(K) * O;
        const int64_t per_wg = kWG / kSG;
        const int64_t wgs = (outs + per_wg - 1) / per_wg;
        if (mmvq_)
        {
            // x rows: one shared row (x_stride_k == 0, gate/up) or K contiguous
            // rows of width D (down: x_stride_k == D — asserted at the call site).
            quant_x_q8(dev, x_bf16, x_stride_k == 0 ? 1 : K, D);
            const int8_t *XQ = static_cast<const int8_t *>(q8_xq_[static_cast<size_t>(dev)].p);
            const sycl::half *XD = static_cast<const sycl::half *>(q8_xd_[static_cast<size_t>(dev)].p);
            const int64_t xrow = x_stride_k == 0 ? 0 : 1; // slot k reads x row k*xrow
            const int64_t nb32 = D / 32;
            qs_[dev].parallel_for(
                sycl::nd_range<1>(wgs * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                    auto sg = it.get_sub_group();
                    const int64_t oi = it.get_group(0) * per_wg + sg.get_group_id()[0];
                    if (oi >= outs)
                    {
                        return;
                    }
                    const int64_t k = oi / O, o = oi % O;
                    const int64_t el = static_cast<int64_t>(Idx[k]) - e_lo;
                    if (el < 0 || el >= Es)
                    {
                        return;
                    }
                    const int64_t wrow = el * stride_e + off_e + o * D;
                    const int32_t *wr = reinterpret_cast<const int32_t *>(QS + wrow);
                    const sycl::half *wd = DS + wrow / 32;
                    const int32_t *xr = reinterpret_cast<const int32_t *>(XQ + k * xrow * D);
                    const sycl::half *xd = XD + k * xrow * nb32;
                    float acc = 0.0f;
                    for (int64_t b = sg.get_local_id()[0]; b < nb32; b += kSG)
                    {
                        const int32_t *wv = wr + b * 8;
                        const int32_t *xv = xr + b * 8;
                        int sumi = 0;
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                        {
                            const int32_t a = wv[i], c = xv[i];
                            sumi = dot4_i8(a, c, sumi);
                        }
                        acc = sycl::fma(static_cast<float>(wd[b]) * static_cast<float>(xd[b]), static_cast<float>(sumi),
                                        acc);
                    }
                    acc = sg_sum(sg, acc);
                    if (sg.get_local_id()[0] == 0)
                        Y[k * O + o] = acc;
                });
            return;
        }
        const bf16 *X = as_bf16(x_bf16);
        qs_[dev].parallel_for(sycl::nd_range<1>(wgs * kWG, kWG),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                  auto sg = it.get_sub_group();
                                  const int64_t oi = it.get_group(0) * per_wg + sg.get_group_id()[0];
                                  if (oi >= outs)
                                  {
                                      return;
                                  }
                                  const int64_t k = oi / O, o = oi % O;
                                  const int64_t el = static_cast<int64_t>(Idx[k]) - e_lo;
                                  if (el < 0 || el >= Es)
                                  {
                                      return;
                                  }
                                  const bf16 *xr = X + k * x_stride_k;
                                  const int64_t wrow = el * stride_e + off_e + o * D;
                                  const int8_t *wr = QS + wrow;
                                  const sycl::half *dr = DS + wrow / 32;
                                  float acc = 0.0f;
                                  for (int64_t kk = sg.get_local_id()[0] * 4; kk < D; kk += kSG * 4)
                                  {
                                      const int32_t wv = *reinterpret_cast<const int32_t *>(wr + kk);
                                      const float dsc = static_cast<float>(dr[kk >> 5]);
                                      acc = sycl::fma(dsc * static_cast<float>(static_cast<int8_t>(wv & 0xFF)),
                                                      static_cast<float>(xr[kk + 0]), acc);
                                      acc = sycl::fma(dsc * static_cast<float>(static_cast<int8_t>((wv >> 8) & 0xFF)),
                                                      static_cast<float>(xr[kk + 1]), acc);
                                      acc = sycl::fma(dsc * static_cast<float>(static_cast<int8_t>((wv >> 16) & 0xFF)),
                                                      static_cast<float>(xr[kk + 2]), acc);
                                      acc = sycl::fma(dsc * static_cast<float>(static_cast<int8_t>((wv >> 24) & 0xFF)),
                                                      static_cast<float>(xr[kk + 3]), acc);
                                  }
                                  acc = sg_sum(sg, acc);
                                  if (sg.get_local_id()[0] == 0)
                                  {
                                      Y[k * O + o] = acc;
                                  }
                              });
    }

    void head_q8(int dev, const Buf &h, const QW &table, const Buf &logits, int64_t T, int64_t D, int64_t Vs,
                 float cap) override
    {
        matmul_q8(dev, h, table, logits, T, D, Vs, /*y_f32=*/true);
        // Identical epilogue to head(): bf16 round, f32 softcap, bf16 round.
        float *L = as_f32m(logits);
        qs_[dev].parallel_for(sycl::range<1>(static_cast<size_t>(T * Vs)), [=](sycl::id<1> i) {
            float v = static_cast<float>(bf16(L[i[0]]));
            if (cap > 0.0f)
            {
                v = static_cast<float>(bf16(cap * sycl::tanh(v / cap)));
            }
            L[i[0]] = v;
        });
    }

    void embed_q8(int dev, const int32_t *ids_host, int64_t T, const QW &table, const Buf &out, int64_t D, double scale,
                  int64_t v0, int64_t vs, bool out_f32) override
    {
        ensure_ids(dev, T);
        qs_[dev].memcpy(ids_[dev].p, ids_host, static_cast<size_t>(T) * sizeof(int32_t)).wait();
        const int32_t *Ids = static_cast<const int32_t *>(ids_[dev].p);
        const int8_t *QS = static_cast<const int8_t *>(table.qs.p);
        const sycl::half *DSC = static_cast<const sycl::half *>(table.d.p);
        bf16 *Ob = as_bf16m(out);
        float *Of = as_f32m(out);
        const float scf = static_cast<float>(scale);
        const int64_t nb32 = D / 32;
        qs_[dev].parallel_for(sycl::range<1>(static_cast<size_t>(T * D)), [=](sycl::id<1> gid) {
            const int64_t t = static_cast<int64_t>(gid[0]) / D, d = static_cast<int64_t>(gid[0]) % D;
            int64_t v = Ids[t];
            if (v < 0)
            {
                v = 0;
            }
            const bool own = (v >= v0 && v < v0 + vs);
            float val = 0.0f;
            if (own)
            {
                const int64_t r = v - v0;
                const float tv = static_cast<float>(QS[r * D + d]) * static_cast<float>(DSC[r * nb32 + d / 32]);
                val = static_cast<float>(bf16(tv * scf)); // one bf16 round, like embed()
            }
            if (out_f32)
            {
                Of[t * D + d] = val;
            }
            else
            {
                Ob[t * D + d] = bf16(val);
            }
        });
    }

    void ple_combine_q8(int dev, const int32_t *ids_host, int64_t T, const QW &table, const Buf &x, int64_t NLP,
                        double sqrt_p, double rsqrt2) override
    {
        ensure_ids(dev, T);
        qs_[dev].memcpy(ids_[dev].p, ids_host, static_cast<size_t>(T) * sizeof(int32_t)).wait();
        const int32_t *Ids = static_cast<const int32_t *>(ids_[dev].p);
        const int8_t *QS = static_cast<const int8_t *>(table.qs.p);
        const sycl::half *DSC = static_cast<const sycl::half *>(table.d.p);
        double *X = static_cast<double *>(x.p);
        const int64_t nb32 = NLP / 32;
        qs_[dev].parallel_for(sycl::range<1>(static_cast<size_t>(T * NLP)), [=](sycl::id<1> gid) {
            const int64_t t = static_cast<int64_t>(gid[0]) / NLP, j = static_cast<int64_t>(gid[0]) % NLP;
            int64_t v = Ids[t];
            if (v < 0)
            {
                v = 0;
            }
            const float tv = static_cast<float>(QS[v * NLP + j]) * static_cast<float>(DSC[v * nb32 + j / 32]);
            const double y = static_cast<double>(tv) * sqrt_p;
            X[t * NLP + j] = (X[t * NLP + j] + y) * rsqrt2;
        });
    }

    // GATE-ONLY: div[i] = a[i]/b[i], sq[i] = sqrt(a[i]) in f64 on device.
    // gpu_tests sweeps these against host f64 (CR by IEEE) — the property
    // cr_div_f32/cr_rn_f32 depend on.
    void esimd_vadd_test(int dev, const Buf &a, const Buf &b, const Buf &out, int64_t n) override
    {
        esimd::vadd(qs_[static_cast<size_t>(dev)], as_f32(a), as_f32(b), as_f32m(out), n);
    }

    void ocl_vadd_test(int dev, const Buf &a, const Buf &b, const Buf &out, int64_t n) override
    {
        namespace syclex = sycl::ext::oneapi::experimental;
        static const char *kSrc = "kernel void vadd(global const float* a, global const float* b, global float* o){"
                                  " size_t i = get_global_id(0); o[i] = a[i] + b[i]; }";
        auto &q = qs_[static_cast<size_t>(dev)];
        auto src_kb = syclex::create_kernel_bundle_from_source(q.get_context(), syclex::source_language::opencl, kSrc);
        auto exe_kb = syclex::build(src_kb);
        sycl::kernel k = exe_kb.ext_oneapi_get_kernel("vadd");
        const float *A = as_f32(a);
        const float *B = as_f32(b);
        float *O = as_f32m(out);
        q.submit([&](sycl::handler &h) {
            h.set_arg(0, A);
            h.set_arg(1, B);
            h.set_arg(2, O);
            h.parallel_for(sycl::range<1>(static_cast<size_t>(n)), k);
        });
        q.wait();
    }

    void int8_mma_test(int dev, const Buf &a_s8, const Buf &b_vnni, const Buf &c_s32) override
    {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        constexpr int M = 8, N = 16, K = 32;
        const int8_t *A = static_cast<const int8_t *>(a_s8.p);
        const int8_t *B = static_cast<const int8_t *>(b_vnni.p); // VNNI-packed [K/4, N, 4]
        int32_t *C = static_cast<int32_t *>(c_s32.p);
        qs_[dev].submit([&](sycl::handler &h) {
            h.parallel_for(
                sycl::nd_range<2>({M, N}, {M, N}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = it.get_sub_group();
                    jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, M, K, jm::layout::row_major> ma;
                    jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, K, N, jm::layout::ext_intel_packed> mb;
                    jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, M, N> mc;
                    jm::joint_matrix_fill(sg, mc, 0);
                    jm::joint_matrix_load(
                        sg, ma, sycl::multi_ptr<const int8_t, sycl::access::address_space::global_space>(A), K);
                    jm::joint_matrix_load(
                        sg, mb, sycl::multi_ptr<const int8_t, sycl::access::address_space::global_space>(B), N * 4);
                    jm::joint_matrix_mad(sg, mc, ma, mb, mc);
                    jm::joint_matrix_store(sg, mc,
                                           sycl::multi_ptr<int32_t, sycl::access::address_space::global_space>(C), N,
                                           jm::layout::row_major);
                });
        });
        qs_[dev].wait();
    }

    void crf64_test(int dev, const Buf &a_f64, const Buf &b_f64, const Buf &div_f64, const Buf &sqrt_f64,
                    int64_t n) override
    {
        const double *A = static_cast<const double *>(a_f64.p);
        const double *B = static_cast<const double *>(b_f64.p);
        double *Dv = static_cast<double *>(div_f64.p);
        double *Sq = static_cast<double *>(sqrt_f64.p);
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            volatile double q = A[i[0]] / B[i[0]];
            volatile double s = sycl::sqrt(A[i[0]]);
            Dv[i[0]] = q;
            Sq[i[0]] = s;
        });
    }

    void moe_combine_f64(int dev, const Buf &z_f32, const Buf &sel, const Buf &pes_f64, int K, int64_t e_lo, int64_t Es,
                         const Buf &acc_f64, int64_t D) override
    {
        const float *Z = as_f32(z_f32);
        const int32_t *Idx =
            reinterpret_cast<const int32_t *>(static_cast<const char *>(sel.p) + static_cast<int64_t>(K) * 8);
        const double *Wk = reinterpret_cast<const double *>(sel.p);
        const double *Pes = static_cast<const double *>(pes_f64.p);
        double *Acc = static_cast<double *>(acc_f64.p);
        qs_[dev].parallel_for(sycl::range<1>(D), [=](sycl::id<1> gid) {
            const int64_t d = gid[0];
            double a = 0.0; // == fill_f64(0) + ascending-e scatter_fma_f64 chain
            for (int k = 0; k < K; ++k)
            {
                const int64_t el = static_cast<int64_t>(Idx[k]) - e_lo;
                if (el < 0 || el >= Es)
                {
                    continue;
                }
                const double eo = static_cast<double>(Z[k * D + d]) * Pes[Idx[k]];
                a = sycl::fma(Wk[k], eo, a);
            }
            Acc[d] = a;
        });
    }

    void round_f64_to_bf16(int dev, const Buf &f64_in, const Buf &bf16_out, int64_t n) override
    {
        const double *X = static_cast<const double *>(f64_in.p);
        bf16 *Y = as_bf16m(bf16_out);
        // Two-step f64->f32->bf16 matches the CPU twin's round_bf16_f64.
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { Y[i[0]] = bf16(static_cast<float>(X[i[0]])); });
    }

    void allreduce_pair_f64(const Buf &src0, const Buf &src1, const Buf &dst0, const Buf &dst1, int64_t n) override
    {
        // Same copy-engine rule as the f32 flavor (docs/gpu.md). GPUGPU: pair-only.
        if (gpus() != 2)
        {
            throw std::runtime_error("allreduce_pair_f64 requires 2 GPUs");
        }
        allreduce_pair_impl<double>(src0, src1, dst0, dst1, n);
    }

    // ---- vision tower ops ----

    void posemb_add(int dev, const Buf &x, const Buf &pe, const Buf &pos, int64_t slots, int64_t d, int64_t S) override
    {
        bf16 *X = as_bf16m(x);
        const bf16 *PE = as_bf16(pe);
        const int32_t *P = static_cast<const int32_t *>(pos.p);
        qs_[dev].parallel_for(sycl::range<1>(slots * d), [=](sycl::id<1> gid) {
            const int64_t t = gid[0] / d, j = gid[0] % d;
            const int32_t px = P[t * 2], py = P[t * 2 + 1];
            if (px < 0 && py < 0)
            {
                return;
            }
            const float ex = static_cast<float>(PE[static_cast<int64_t>(px) * d + j]);
            const float ey = static_cast<float>(PE[S * d + static_cast<int64_t>(py) * d + j]);
            X[gid[0]] = bf16(static_cast<float>(X[gid[0]]) + (ex + ey));
        });
    }

    void rope_part(int dev, const Buf &qk, int64_t T, int n, int H, int offset, int H_part, const Buf &table,
                   int angles, int64_t pos0) override
    {
        bf16 *Q = as_bf16m(qk);
        const float *Tab = as_f32(table);
        const int half = H_part / 2;
        qs_[dev].parallel_for(sycl::range<1>(T * n * angles), [=](sycl::id<1> gid) {
            const int64_t i = gid[0];
            const int a = static_cast<int>(i % angles);
            const int64_t tn = i / angles;
            const int64_t t = tn / n;
            bf16 *row = Q + tn * H + offset;
            const float *tr = Tab + (pos0 + t) * 2 * angles;
            const float s = tr[a], c = tr[angles + a];
            const float av = static_cast<float>(row[a]);
            const float bv = static_cast<float>(row[a + half]);
            row[a] = bf16(av * c - bv * s);
            row[a + half] = bf16(bv * c + av * s);
        });
    }

    void qwen_vision_attention(int dev, const Buf &q, const Buf &k,
                               const Buf &v, const Buf &out,
                               int64_t tokens, int heads, int head_dim,
                               float scale) override
    {
        if (tokens < 1 || tokens > kScoreSlmCap)
        {
            throw std::runtime_error(
                "qwen vision attention segment exceeds the SLM limit");
        }
        const bf16 *Q = as_bf16(q);
        const bf16 *K = as_bf16(k);
        const bf16 *V = as_bf16(v);
        bf16 *Out = as_bf16m(out);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> scores(
                static_cast<size_t>(tokens), h);
            sycl::local_accessor<float, 1> red(kWG / kSG, h);
            h.parallel_for(
                sycl::nd_range<1>(
                    static_cast<size_t>(tokens * heads * kWG), kWG),
                [=](sycl::nd_item<1> it)
                    [[sycl::reqd_sub_group_size(kSG)]] {
                    auto sg = it.get_sub_group();
                    const int64_t th = it.get_group(0);
                    const int64_t t = th / heads;
                    const int hd = static_cast<int>(th % heads);
                    const int tid = static_cast<int>(it.get_local_id(0));
                    const int sgid =
                        static_cast<int>(sg.get_group_id()[0]);
                    const int nsg = kWG / kSG;
                    const bf16 *qrow =
                        Q + (t * heads + hd) * head_dim;

                    for (int64_t s = sgid; s < tokens; s += nsg)
                    {
                        const bf16 *krow =
                            K + (s * heads + hd) * head_dim;
                        float acc = 0.0f;
                        for (int d =
                                 static_cast<int>(sg.get_local_id()[0]);
                             d < head_dim; d += kSG)
                        {
                            acc = sycl::fma(
                                static_cast<float>(qrow[d]),
                                static_cast<float>(krow[d]), acc);
                        }
                        acc = sg_sum(sg, acc);
                        if (sg.get_local_id()[0] == 0)
                        {
                            scores[s] = acc * scale;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    float mx = -3.4e38f;
                    for (int64_t s = tid; s < tokens; s += kWG)
                    {
                        mx = sycl::fmax(mx, scores[s]);
                    }
                    for (int off = kSG / 2; off > 0; off >>= 1)
                    {
                        mx = sycl::fmax(
                            mx, sycl::shift_group_left(sg, mx, off));
                    }
                    mx = sycl::group_broadcast(sg, mx, 0);
                    if (sg.get_local_id()[0] == 0)
                    {
                        red[sgid] = mx;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0)
                    {
                        float m = red[0];
                        for (int i = 1; i < nsg; ++i)
                        {
                            m = sycl::fmax(m, red[i]);
                        }
                        red[0] = m;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    mx = red[0];
                    it.barrier(sycl::access::fence_space::local_space);

                    float sum = 0.0f;
                    for (int64_t s = tid; s < tokens; s += kWG)
                    {
                        const float e = sycl::exp(scores[s] - mx);
                        scores[s] = e;
                        sum += e;
                    }
                    sum = sg_sum(sg, sum);
                    if (sg.get_local_id()[0] == 0)
                    {
                        red[sgid] = sum;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0)
                    {
                        float total = 0.0f;
                        for (int i = 0; i < nsg; ++i)
                        {
                            total += red[i];
                        }
                        red[0] = total;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const float denom = red[0];
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int64_t s = tid; s < tokens; s += kWG)
                    {
                        scores[s] = static_cast<float>(
                            bf16(scores[s] / denom));
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    bf16 *orow =
                        Out + (t * heads + hd) * head_dim;
                    for (int d = tid; d < head_dim; d += kWG)
                    {
                        float acc = 0.0f;
                        const bf16 *vp = V + hd * head_dim + d;
                        for (int64_t s = 0; s < tokens; ++s)
                        {
                            acc = sycl::fma(
                                scores[s],
                                static_cast<float>(
                                    vp[s * heads * head_dim]),
                                acc);
                        }
                        orow[d] = bf16(acc);
                    }
                });
        });
    }

    void vision_attention(int dev, const Buf &q, const Buf &k, const Buf &v, const Buf &out, int64_t slots, int n,
                          int H, const Buf &valid) override
    {
        const bf16 *Q = as_bf16(q);
        const bf16 *K = as_bf16(k);
        const bf16 *V = as_bf16(v);
        bf16 *Out = as_bf16m(out);
        const uint8_t *Val = static_cast<const uint8_t *>(valid.p);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> scores(slots, h);
            sycl::local_accessor<float, 1> red(kWG / kSG, h);
            h.parallel_for(sycl::nd_range<1>(slots * n * kWG, kWG),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                               auto sg = it.get_sub_group();
                               const int64_t tn = it.get_group(0);
                               const int64_t t = tn / n;
                               const int hd = static_cast<int>(tn % n);
                               const int tid = static_cast<int>(it.get_local_id(0));
                               const int sgid = static_cast<int>(sg.get_group_id()[0]);
                               const int nsg = kWG / kSG;
                               const bool vt = Val[t] != 0;
                               const bf16 *qrow = Q + (t * n + hd) * H;
                               for (int64_t s = sgid; s < slots; s += nsg)
                               {
                                   const bf16 *krow = K + (s * n + hd) * H;
                                   float acc = 0.0f;
                                   for (int d = static_cast<int>(sg.get_local_id()[0]); d < H; d += kSG)
                                   {
                                       acc = sycl::fma(static_cast<float>(qrow[d]), static_cast<float>(krow[d]), acc);
                                   }
                                   acc = sg_sum(sg, acc);
                                   if (sg.get_local_id()[0] == 0)
                                   {
                                       scores[s] = acc + ((vt && Val[s] != 0) ? 1.0f : 0.0f); // bool-ADD mask
                                   }
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               float m = -3.4e38f;
                               for (int64_t s = tid; s < slots; s += kWG)
                               {
                                   m = sycl::fmax(m, scores[s]);
                               }
                               for (int off = kSG / 2; off > 0; off >>= 1)
                               {
                                   m = sycl::fmax(m, sycl::shift_group_left(sg, m, off));
                               }
                               m = sycl::group_broadcast(sg, m, 0);
                               if (sg.get_local_id()[0] == 0)
                               {
                                   red[sgid] = m;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               if (tid == 0)
                               {
                                   float mm = red[0];
                                   for (int i2 = 1; i2 < nsg; ++i2)
                                   {
                                       mm = sycl::fmax(mm, red[i2]);
                                   }
                                   red[0] = mm;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               m = red[0];
                               it.barrier(sycl::access::fence_space::local_space);
                               float ss = 0.0f;
                               for (int64_t s = tid; s < slots; s += kWG)
                               {
                                   const float e = sycl::exp(scores[s] - m);
                                   scores[s] = e;
                                   ss += e;
                               }
                               ss = sg_sum(sg, ss);
                               if (sg.get_local_id()[0] == 0)
                               {
                                   red[sgid] = ss;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               if (tid == 0)
                               {
                                   float s2 = 0.0f;
                                   for (int i2 = 0; i2 < nsg; ++i2)
                                   {
                                       s2 += red[i2];
                                   }
                                   red[0] = s2;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               const float denom = red[0];
                               it.barrier(sycl::access::fence_space::local_space);
                               for (int64_t s = tid; s < slots; s += kWG)
                               {
                                   scores[s] = static_cast<float>(bf16(scores[s] / denom));
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               bf16 *orow = Out + (t * n + hd) * H;
                               for (int d = tid; d < H; d += kWG)
                               {
                                   float acc = 0.0f;
                                   const bf16 *vp = V + hd * H + d;
                                   for (int64_t s = 0; s < slots; ++s)
                                   {
                                       acc = sycl::fma(scores[s], static_cast<float>(vp[s * n * H]), acc);
                                   }
                                   orow[d] = bf16(acc);
                               }
                           });
        });
    }

    void vision_pool(int dev, const Buf &x, const Buf &pos, int64_t slots, int64_t d, int64_t out_len, int64_t kk,
                     int64_t kcols, const Buf &pooled_f32) override
    {
        const bf16 *X = as_bf16(x);
        const int32_t *P = static_cast<const int32_t *>(pos.p);
        float *O = as_f32m(pooled_f32);
        const float w = 1.0f / static_cast<float>(kk * kk);
        // One work-item per (flat, j): serial ascending-slot fmaf (twin order).
        qs_[dev].parallel_for(sycl::range<1>(out_len * d), [=](sycl::id<1> gid) {
            const int64_t flat = gid[0] / d, j = gid[0] % d;
            float acc = 0.0f;
            for (int64_t t = 0; t < slots; ++t)
            {
                const int32_t px = P[t * 2], py = P[t * 2 + 1];
                // floordiv toward -inf (pads are (-1,-1) -> flat < 0 -> dropped)
                const int64_t kx = (px >= 0) ? px / kk : -1;
                const int64_t ky = (py >= 0) ? py / kk : -1;
                if (kx + kcols * ky != flat || kx < 0 || ky < 0)
                {
                    continue;
                }
                acc = sycl::fma(w, static_cast<float>(X[t * d + j]), acc);
            }
            O[gid[0]] = acc;
        });
    }

    void vision_exit(int dev, const Buf &pooled_f32, const Buf &bias, const Buf &scale, const Buf &out, int64_t n,
                     float sqrt_d) override
    {
        const float *Pf = as_f32(pooled_f32);
        const float *B = bias ? as_f32(bias) : nullptr;
        const float *S = scale ? as_f32(scale) : nullptr;
        bf16 *O = as_bf16m(out);
        const int64_t d = bias ? bias.bytes / 4 : 1;
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            float v = Pf[i[0]] * sqrt_d;
            if (B)
            {
                const int64_t j = i[0] % d;
                v = (v - B[j]) * S[j];
            }
            O[i[0]] = bf16(v);
        });
    }

    void layernorm_f32(int dev, const Buf &x, const Buf &w, const Buf &b, const Buf &y, int64_t rows, int64_t dim,
                       float eps) override
    {
        const bf16 *X = as_bf16(x);
        const float *W = as_f32(w);
        const float *Bb = b ? as_f32(b) : nullptr;
        bf16 *Y = as_bf16m(y);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(kWG, h);
            h.parallel_for(sycl::nd_range<1>(rows * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int64_t r = it.get_group(0);
                const int tid = static_cast<int>(it.get_local_id(0));
                const bf16 *xr = X + r * dim;
                float s = 0.0f;
                for (int64_t i = tid; i < dim; i += kWG)
                {
                    s += static_cast<float>(xr[i]);
                }
                slm[tid] = s;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                {
                    if (tid < off)
                    {
                        slm[tid] += slm[tid + off];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const float mean = slm[0] / static_cast<float>(dim);
                it.barrier(sycl::access::fence_space::local_space);
                float v = 0.0f;
                for (int64_t i = tid; i < dim; i += kWG)
                {
                    const float c = static_cast<float>(xr[i]) - mean;
                    v = sycl::fma(c, c, v);
                }
                slm[tid] = v;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                {
                    if (tid < off)
                    {
                        slm[tid] += slm[tid + off];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const float r2 = 1.0f / sycl::sqrt(slm[0] / static_cast<float>(dim) + eps);
                bf16 *yr = Y + r * dim;
                for (int64_t i = tid; i < dim; i += kWG)
                {
                    const float normed = (static_cast<float>(xr[i]) - mean) * r2;
                    yr[i] = bf16(Bb ? normed * W[i] + Bb[i] : normed * W[i]);
                }
            });
        });
    }

    void bias_round(int dev, const Buf &yacc_f32, const Buf &bias, const Buf &y, int64_t T, int64_t O) override
    {
        const float *A = as_f32(yacc_f32);
        const float *B = as_f32(bias);
        bf16 *Y = as_bf16m(y);
        qs_[dev].parallel_for(sycl::range<1>(T * O), [=](sycl::id<1> i) { Y[i[0]] = bf16(A[i[0]] + B[i[0] % O]); });
    }

    void attention_blocks(int dev, const Buf &q, const Buf &k, const Buf &v, const Buf &out, int64_t T, int64_t S,
                          int n, int kh, int H, int64_t window, const Buf &block_id) override
    {
        const bf16 *Q = as_bf16(q);
        const bf16 *K = as_bf16(k);
        const bf16 *V = as_bf16(v);
        bf16 *Out = as_bf16m(out);
        const int32_t *Bid = static_cast<const int32_t *>(block_id.p);
        const int G = n / kh;
        // Two-sided span: [p-window+1, p+window-1] clamped; excluded keys get
        // -inf-equivalent scores (exp underflows to exact 0 — same softmax as
        // the twin's compacted index list).
        const int64_t span = 2 * window - 1;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> scores(span, h);
            sycl::local_accessor<float, 1> red(kWG / kSG, h);
            h.parallel_for(
                sycl::nd_range<1>(T * n * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                    auto sg = it.get_sub_group();
                    const int64_t tn = it.get_group(0);
                    const int64_t t = tn / n;
                    const int hd = static_cast<int>(tn % n);
                    const int tid = static_cast<int>(it.get_local_id(0));
                    const int sgid = static_cast<int>(sg.get_group_id()[0]);
                    const int nsg = kWG / kSG;
                    const int64_t p = t; // prefill-only: S0 == 0
                    const int64_t lo = sycl::max(static_cast<int64_t>(0), p - window + 1);
                    const int64_t hi2 = (Bid[t] > 0) ? sycl::min(S - 1, p + window - 1) : p;
                    const int64_t M = hi2 - lo + 1;
                    const int32_t bt = Bid[t];
                    const bf16 *qrow = Q + (t * n + hd) * H;
                    const bf16 *kbase = K + (hd / G) * H;
                    const bf16 *vbase = V + (hd / G) * H;
                    for (int64_t j = sgid; j < M; j += nsg)
                    {
                        const int64_t key = lo + j;
                        const bool keep = key <= p || (bt > 0 && Bid[key] == bt);
                        float sc = -3.4e38f;
                        if (keep)
                        {
                            const bf16 *krow = kbase + key * kh * H;
                            float acc = 0.0f;
                            for (int d = static_cast<int>(sg.get_local_id()[0]); d < H; d += kSG)
                            {
                                acc = sycl::fma(static_cast<float>(qrow[d]), static_cast<float>(krow[d]), acc);
                            }
                            acc = sg_sum(sg, acc);
                            sc = acc;
                        }
                        if (sg.get_local_id()[0] == 0)
                        {
                            scores[j] = sc;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    float m = -3.4e38f;
                    for (int64_t j = tid; j < M; j += kWG)
                    {
                        m = sycl::fmax(m, scores[j]);
                    }
                    for (int off = kSG / 2; off > 0; off >>= 1)
                    {
                        m = sycl::fmax(m, sycl::shift_group_left(sg, m, off));
                    }
                    m = sycl::group_broadcast(sg, m, 0);
                    if (sg.get_local_id()[0] == 0)
                    {
                        red[sgid] = m;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0)
                    {
                        float mm = red[0];
                        for (int i2 = 1; i2 < nsg; ++i2)
                        {
                            mm = sycl::fmax(mm, red[i2]);
                        }
                        red[0] = mm;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    m = red[0];
                    it.barrier(sycl::access::fence_space::local_space);
                    float ssum = 0.0f;
                    for (int64_t j = tid; j < M; j += kWG)
                    {
                        const float e = (scores[j] > -3.3e38f) ? sycl::exp(scores[j] - m) : 0.0f;
                        scores[j] = e;
                        ssum += e;
                    }
                    ssum = sg_sum(sg, ssum);
                    if (sg.get_local_id()[0] == 0)
                    {
                        red[sgid] = ssum;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0)
                    {
                        float s2 = 0.0f;
                        for (int i2 = 0; i2 < nsg; ++i2)
                        {
                            s2 += red[i2];
                        }
                        red[0] = s2;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const float denom = red[0];
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int64_t j = tid; j < M; j += kWG)
                    {
                        scores[j] = static_cast<float>(bf16(scores[j] / denom));
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    bf16 *orow = Out + (t * n + hd) * H;
                    for (int d = tid; d < H; d += kWG)
                    {
                        float acc = 0.0f;
                        const bf16 *vp = vbase + lo * kh * H + d;
                        for (int64_t j = 0; j < M; ++j)
                        {
                            acc = sycl::fma(scores[j], static_cast<float>(vp[j * kh * H]), acc);
                        }
                        orow[d] = bf16(acc);
                    }
                });
        });
    }

    // ---- f32 vision-tower flavors ----

    void matmul_f32io(int dev, const Buf &x, const Buf &w, const Buf &y, int64_t T, int64_t D, int64_t O,
                      const Clip *clip) override
    {
        const float *X = as_f32(x);
        const float *W = as_f32(w);
        float *Y = as_f32m(y);
        const bool hc = clip != nullptr;
        const float ilo = hc ? static_cast<float>(clip->in_lo) : 0.0f;
        const float ihi = hc ? static_cast<float>(clip->in_hi) : 0.0f;
        const float olo = hc ? static_cast<float>(clip->out_lo) : 0.0f;
        const float ohi = hc ? static_cast<float>(clip->out_hi) : 0.0f;
        const int64_t outs = T * O;
        const int64_t per_wg = kWG / kSG;
        const int64_t wgs = (outs + per_wg - 1) / per_wg;
        qs_[dev].parallel_for(sycl::nd_range<1>(wgs * kWG, kWG),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                                  auto sg = it.get_sub_group();
                                  const int64_t oi = it.get_group(0) * per_wg + sg.get_group_id()[0];
                                  if (oi >= outs)
                                  {
                                      return;
                                  }
                                  const int64_t t = oi / O, o = oi % O;
                                  const float *xr = X + t * D;
                                  const float *wr = W + o * D;
                                  float acc = 0.0f;
                                  for (int64_t d = sg.get_local_id()[0]; d < D; d += kSG)
                                  {
                                      float xv = xr[d];
                                      if (hc)
                                      {
                                          xv = sycl::fmin(sycl::fmax(xv, ilo), ihi);
                                      }
                                      acc = sycl::fma(xv, wr[d], acc);
                                  }
                                  acc = sg_sum(sg, acc);
                                  if (sg.get_local_id()[0] != 0)
                                  {
                                      return;
                                  }
                                  if (hc)
                                  {
                                      acc = sycl::fmin(sycl::fmax(acc, olo), ohi);
                                  }
                                  Y[oi] = acc;
                              });
    }

    void rmsnorm_f32io(int dev, const Buf &x, const Buf &scale, const Buf &y, int64_t rows, int64_t dim,
                       float eps) override
    {
        const float *X = as_f32(x);
        float *Y = as_f32m(y);
        const float *S = scale ? as_f32(scale) : nullptr;
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(kWG, h);
            h.parallel_for(sycl::nd_range<1>(rows * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int64_t r = it.get_group(0);
                const int tid = static_cast<int>(it.get_local_id(0));
                const float *xr = X + r * dim;
                float s = 0.0f;
                for (int64_t i = tid; i < dim; i += kWG)
                {
                    s = sycl::fma(xr[i], xr[i], s);
                }
                slm[tid] = s;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                {
                    if (tid < off)
                    {
                        slm[tid] += slm[tid + off];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const float rn = 1.0f / sycl::sqrt(slm[0] / static_cast<float>(dim) + eps);
                float *yr = Y + r * dim;
                for (int64_t i = tid; i < dim; i += kWG)
                {
                    const float v = xr[i] * rn;
                    yr[i] = S ? v * S[i] : v;
                }
            });
        });
    }

    void geglu_f32io(int dev, const Buf &gate, const Buf &up, int64_t n) override
    {
        float *G = as_f32m(gate);
        const float *U = as_f32(up);
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { G[i[0]] = gelu_f32(G[i[0]]) * U[i[0]]; });
    }

    void add_f32io(int dev, const Buf &a, const Buf &b, const Buf &out, int64_t n) override
    {
        const float *A = as_f32(a);
        const float *B = as_f32(b);
        float *O = as_f32m(out);
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { O[i[0]] = A[i[0]] + B[i[0]]; });
    }

    void rope_part_f32(int dev, const Buf &qk, int64_t T, int n, int H, int offset, int H_part, const Buf &table,
                       int angles, int64_t pos0) override
    {
        float *Q = as_f32m(qk);
        const float *Tab = as_f32(table);
        const int half = H_part / 2;
        qs_[dev].parallel_for(sycl::range<1>(T * n * angles), [=](sycl::id<1> gid) {
            const int64_t i = gid[0];
            const int a = static_cast<int>(i % angles);
            const int64_t tn = i / angles;
            const int64_t t = tn / n;
            float *row = Q + tn * H + offset;
            const float *tr = Tab + (pos0 + t) * 2 * angles;
            const float sv = tr[a], cv = tr[angles + a];
            const float av = row[a], bv = row[a + half];
            row[a] = av * cv - bv * sv;
            row[a + half] = bv * cv + av * sv;
        });
    }

    void posemb_add_f32(int dev, const Buf &x, const Buf &pe_f32, const Buf &pos, int64_t slots, int64_t d,
                        int64_t S) override
    {
        float *X = as_f32m(x);
        const float *PE = as_f32(pe_f32);
        const int32_t *P = static_cast<const int32_t *>(pos.p);
        qs_[dev].parallel_for(sycl::range<1>(slots * d), [=](sycl::id<1> gid) {
            const int64_t t = gid[0] / d, j = gid[0] % d;
            const int32_t px = P[t * 2], py = P[t * 2 + 1];
            if (px < 0 && py < 0)
            {
                return;
            }
            X[gid[0]] += PE[static_cast<int64_t>(px) * d + j] + PE[S * d + static_cast<int64_t>(py) * d + j];
        });
    }

    void vision_attention_f32(int dev, const Buf &q, const Buf &k, const Buf &v, const Buf &out, int64_t slots, int n,
                              int H, const Buf &valid) override
    {
        const float *Q = as_f32(q);
        const float *K = as_f32(k);
        const float *V = as_f32(v);
        float *Out = as_f32m(out);
        const uint8_t *Val = static_cast<const uint8_t *>(valid.p);
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> scores(slots, h);
            sycl::local_accessor<float, 1> red(kWG / kSG, h);
            h.parallel_for(sycl::nd_range<1>(slots * n * kWG, kWG),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                               auto sg = it.get_sub_group();
                               const int64_t tn = it.get_group(0);
                               const int64_t t = tn / n;
                               const int hd = static_cast<int>(tn % n);
                               const int tid = static_cast<int>(it.get_local_id(0));
                               const int sgid = static_cast<int>(sg.get_group_id()[0]);
                               const int nsg = kWG / kSG;
                               const bool vt = Val[t] != 0;
                               const float *qrow = Q + (t * n + hd) * H;
                               for (int64_t s = sgid; s < slots; s += nsg)
                               {
                                   const float *krow = K + (s * n + hd) * H;
                                   float acc = 0.0f;
                                   for (int d = static_cast<int>(sg.get_local_id()[0]); d < H; d += kSG)
                                   {
                                       acc = sycl::fma(qrow[d], krow[d], acc);
                                   }
                                   acc = sg_sum(sg, acc);
                                   if (sg.get_local_id()[0] == 0)
                                   {
                                       scores[s] = acc + ((vt && Val[s] != 0) ? 1.0f : 0.0f);
                                   }
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               float m = -3.4e38f;
                               for (int64_t s = tid; s < slots; s += kWG)
                               {
                                   m = sycl::fmax(m, scores[s]);
                               }
                               for (int off = kSG / 2; off > 0; off >>= 1)
                               {
                                   m = sycl::fmax(m, sycl::shift_group_left(sg, m, off));
                               }
                               m = sycl::group_broadcast(sg, m, 0);
                               if (sg.get_local_id()[0] == 0)
                               {
                                   red[sgid] = m;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               if (tid == 0)
                               {
                                   float mm = red[0];
                                   for (int i2 = 1; i2 < nsg; ++i2)
                                   {
                                       mm = sycl::fmax(mm, red[i2]);
                                   }
                                   red[0] = mm;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               m = red[0];
                               it.barrier(sycl::access::fence_space::local_space);
                               float ss = 0.0f;
                               for (int64_t s = tid; s < slots; s += kWG)
                               {
                                   const float e = sycl::exp(scores[s] - m);
                                   scores[s] = e;
                                   ss += e;
                               }
                               ss = sg_sum(sg, ss);
                               if (sg.get_local_id()[0] == 0)
                               {
                                   red[sgid] = ss;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               if (tid == 0)
                               {
                                   float s2 = 0.0f;
                                   for (int i2 = 0; i2 < nsg; ++i2)
                                   {
                                       s2 += red[i2];
                                   }
                                   red[0] = s2;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               const float denom = red[0];
                               it.barrier(sycl::access::fence_space::local_space);
                               for (int64_t s = tid; s < slots; s += kWG)
                               {
                                   scores[s] = scores[s] / denom;
                               }
                               it.barrier(sycl::access::fence_space::local_space);
                               float *orow = Out + (t * n + hd) * H;
                               for (int d = tid; d < H; d += kWG)
                               {
                                   float acc = 0.0f;
                                   const float *vp = V + hd * H + d;
                                   for (int64_t s = 0; s < slots; ++s)
                                   {
                                       acc = sycl::fma(scores[s], vp[s * n * H], acc);
                                   }
                                   orow[d] = acc;
                               }
                           });
        });
    }

    void vision_pool_f32in(int dev, const Buf &x_f32, const Buf &pos, int64_t slots, int64_t d, int64_t out_len,
                           int64_t kk, int64_t kcols, const Buf &pooled_f32) override
    {
        const float *X = as_f32(x_f32);
        const int32_t *P = static_cast<const int32_t *>(pos.p);
        float *O = as_f32m(pooled_f32);
        const float w = 1.0f / static_cast<float>(kk * kk);
        qs_[dev].parallel_for(sycl::range<1>(out_len * d), [=](sycl::id<1> gid) {
            const int64_t flat = gid[0] / d, j = gid[0] % d;
            float acc = 0.0f;
            for (int64_t t = 0; t < slots; ++t)
            {
                const int32_t px = P[t * 2], py = P[t * 2 + 1];
                const int64_t kx = (px >= 0) ? px / kk : -1;
                const int64_t ky = (py >= 0) ? py / kk : -1;
                if (kx + kcols * ky != flat || kx < 0 || ky < 0)
                {
                    continue;
                }
                acc = sycl::fma(w, X[t * d + j], acc);
            }
            O[gid[0]] = acc;
        });
    }

    // ---- audio conformer ops ----

    void clamp_bf16(int dev, const Buf &x, int64_t n, float gc) override
    {
        bf16 *X = as_bf16m(x);
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            X[i[0]] = bf16(sycl::fmin(sycl::fmax(static_cast<float>(X[i[0]]), -gc), gc));
        });
    }

    void silu_bf16(int dev, const Buf &x, int64_t n) override
    {
        bf16 *X = as_bf16m(x);
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const float v = static_cast<float>(X[i[0]]);
            const float sig = 0.5f * (sycl::tanh(v * 0.5f) + 1.0f); // jax sigmoid
            X[i[0]] = bf16(v * sig);
        });
    }

    void glu_bf16(int dev, const Buf &in2d, const Buf &out, int64_t T, int64_t d) override
    {
        const bf16 *I = as_bf16(in2d);
        bf16 *O = as_bf16m(out);
        qs_[dev].parallel_for(sycl::range<1>(T * d), [=](sycl::id<1> gid) {
            const int64_t t = gid[0] / d, j = gid[0] % d;
            const float a = static_cast<float>(I[t * 2 * d + j]);
            const float b = static_cast<float>(I[t * 2 * d + d + j]);
            const float sig = 0.5f * (sycl::tanh(b * 0.5f) + 1.0f);
            O[gid[0]] = bf16(a * sig);
        });
    }

    void dwconv_bf16(int dev, const Buf &g, const Buf &dw_f32, const Buf &out, int64_t T, int64_t d, int K) override
    {
        if (g.p == out.p)
        {
            throw std::runtime_error("dwconv_bf16: in-place is a cross-row race (see gpu_model)");
        }
        const bf16 *G = as_bf16(g);
        const float *W = as_f32(dw_f32);
        bf16 *O = as_bf16m(out);
        qs_[dev].parallel_for(sycl::range<1>(T * d), [=](sycl::id<1> gid) {
            const int64_t t = gid[0] / d, c = gid[0] % d;
            float acc = 0.0f;
            for (int j = 0; j < K; ++j)
            {
                const int64_t ti = t - (K - 1) + j;
                if (ti < 0)
                {
                    continue;
                }
                acc = sycl::fma(static_cast<float>(G[ti * d + c]), W[c * K + j], acc);
            }
            O[gid[0]] = bf16(acc);
        });
    }

    void axpy_bf16(int dev, const Buf &h, const Buf &y, float alpha, int64_t n) override
    {
        bf16 *H = as_bf16m(h);
        const bf16 *Y = as_bf16(y);
        qs_[dev].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            H[i[0]] = bf16(static_cast<float>(H[i[0]]) + static_cast<float>(Y[i[0]]) * alpha);
        });
    }

    void audio_attention(int dev, const Buf &q, const Buf &k, const Buf &v, const Buf &rk_f32, const Buf &qs_f32,
                         float ks, const Buf &out, int64_t T, int64_t d, int N, int H, int64_t PAST, float cap) override
    {
        const bf16 *Q = as_bf16(q);
        const bf16 *K = as_bf16(k);
        const bf16 *V = as_bf16(v);
        const float *RK = as_f32(rk_f32);
        const float *QS = as_f32(qs_f32);
        bf16 *Out = as_bf16m(out);
        // One work-group per (t, n): window is tiny (<= PAST+1 = 13 keys).
        qs_[dev].submit([&](sycl::handler &h2) {
            sycl::local_accessor<float, 1> scores(PAST + 1, h2);
            h2.parallel_for(
                sycl::nd_range<1>(T * N * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                    auto sg = it.get_sub_group();
                    const int64_t tn = it.get_group(0);
                    const int64_t t = tn / N;
                    const int hd = static_cast<int>(tn % N);
                    const int tid = static_cast<int>(it.get_local_id(0));
                    const int sgid = static_cast<int>(sg.get_group_id()[0]);
                    const int nsg = kWG / kSG;
                    const int64_t s_lo = sycl::max(static_cast<int64_t>(0), t - PAST);
                    const int64_t M = t - s_lo + 1;
                    const bf16 *qr = Q + t * d + hd * H;
                    for (int64_t j = sgid; j < M; j += nsg)
                    {
                        const int64_t sk = s_lo + j;
                        const bf16 *kr = K + sk * d + hd * H;
                        const float *rr = RK + (t - sk) * d + hd * H;
                        float a1 = 0.0f, a2 = 0.0f;
                        for (int h3 = static_cast<int>(sg.get_local_id()[0]); h3 < H; h3 += kSG)
                        {
                            const float qv = static_cast<float>(qr[h3]) * QS[h3];
                            a1 = sycl::fma(qv, static_cast<float>(kr[h3]) * ks, a1);
                            a2 = sycl::fma(qv, rr[h3], a2);
                        }
                        a1 = sg_sum(sg, a1);
                        a2 = sg_sum(sg, a2);
                        if (sg.get_local_id()[0] == 0)
                        {
                            const float lg = a1 + a2;
                            scores[j] = cap * sycl::tanh(lg / cap);
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    // softmax over M (single thread — M <= 13; keeps twin order)
                    if (tid == 0)
                    {
                        float m = -3.4e38f;
                        for (int64_t j = 0; j < M; ++j)
                        {
                            m = sycl::fmax(m, scores[j]);
                        }
                        float ssum = 0.0f;
                        for (int64_t j = 0; j < M; ++j)
                        {
                            const float e = sycl::exp(scores[j] - m);
                            scores[j] = e;
                            ssum += e;
                        }
                        for (int64_t j = 0; j < M; ++j)
                        {
                            scores[j] = static_cast<float>(bf16(scores[j] / ssum));
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    bf16 *orow = Out + t * d + hd * H;
                    for (int h3 = tid; h3 < H; h3 += kWG)
                    {
                        float acc = 0.0f;
                        for (int64_t j = 0; j < M; ++j)
                        {
                            acc = sycl::fma(scores[j], static_cast<float>(V[(s_lo + j) * d + hd * H + h3]), acc);
                        }
                        orow[h3] = bf16(acc);
                    }
                });
        });
    }

    void posemb_unified(int dev, const Buf &x, const Buf &pe, const Buf &pos, int64_t slots, int64_t d) override
    {
        bf16 *X = as_bf16m(x);
        const bf16 *PE = as_bf16(pe);
        const int32_t *P = static_cast<const int32_t *>(pos.p);
        qs_[dev].parallel_for(sycl::range<1>(slots * d), [=](sycl::id<1> gid) {
            const int64_t t = gid[0] / d, j = gid[0] % d;
            const int32_t px = P[t * 2], py = P[t * 2 + 1];
            if (px < 0 && py < 0)
            {
                return;
            }
            const float ex = (px >= 0) ? static_cast<float>(PE[(static_cast<int64_t>(px) * 2 + 0) * d + j]) : 0.0f;
            const float ey = (py >= 0) ? static_cast<float>(PE[(static_cast<int64_t>(py) * 2 + 1) * d + j]) : 0.0f;
            const float ps = static_cast<float>(bf16(ex + ey));
            X[gid[0]] = bf16(static_cast<float>(X[gid[0]]) + ps);
        });
    }

    void top2_f32(int dev, const Buf &x, int64_t n, float *v1, int64_t *i1, float *v2) override
    {
        constexpr int kNB = 128; // stage-1 work-groups
        ensure_top2(dev);
        const float *X = as_f32(x);
        float *part = static_cast<float *>(
            top2_[dev].p); // [kNB, 4]: v1, idx-as-f32? no — use struct-of-4 floats + reinterpret idx
        // Layout per partial: [v1, bitcast(i1 low), bitcast(i1 high), v2]
        qs_[dev].submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> sv1(kWG, h);
            sycl::local_accessor<int64_t, 1> si1(kWG, h);
            sycl::local_accessor<float, 1> sv2(kWG, h);
            h.parallel_for(sycl::nd_range<1>(kNB * kWG, kWG), [=](sycl::nd_item<1> it) {
                const int64_t wg = it.get_group(0);
                const int tid = static_cast<int>(it.get_local_id(0));
                float bv = -3.4e38f, sv = -3.4e38f;
                int64_t bi = n;
                for (int64_t i = wg * kWG + tid; i < n; i += static_cast<int64_t>(kNB) * kWG)
                {
                    const float v = X[i];
                    if (v > bv)
                    {
                        sv = bv;
                        bv = v;
                        bi = i;
                    }
                    else if (v > sv)
                    {
                        sv = v;
                    }
                }
                sv1[tid] = bv;
                si1[tid] = bi;
                sv2[tid] = sv;
                it.barrier(sycl::access::fence_space::local_space);
                for (int off = kWG / 2; off > 0; off >>= 1)
                {
                    if (tid < off)
                    {
                        const float ov1 = sv1[tid + off], ov2 = sv2[tid + off];
                        const int64_t oi = si1[tid + off];
                        if (ov1 > sv1[tid] || (ov1 == sv1[tid] && oi < si1[tid]))
                        {
                            sv2[tid] = sycl::fmax(sv1[tid], ov2);
                            sv1[tid] = ov1;
                            si1[tid] = oi;
                        }
                        else
                        {
                            sv2[tid] = sycl::fmax(sv2[tid], ov1);
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                if (tid == 0)
                {
                    float *p = part + wg * 4;
                    p[0] = sv1[0];
                    const uint64_t u = static_cast<uint64_t>(si1[0]);
                    p[1] = sycl::bit_cast<float>(static_cast<uint32_t>(u & 0xFFFFFFFFu));
                    p[2] = sycl::bit_cast<float>(static_cast<uint32_t>(u >> 32));
                    p[3] = sv2[0];
                }
            });
        });
        // stage 2 on host: 128 partials, 2KB download — negligible and simple.
        float hp[kNB * 4];
        be_download_partials(dev, hp, sizeof hp);
        float rv1 = -3.4e38f, rv2 = -3.4e38f;
        int64_t ri = 0;
        for (int b = 0; b < kNB; ++b)
        {
            const float pv1 = hp[b * 4], pv2 = hp[b * 4 + 3];
            uint32_t lo, hi;
            std::memcpy(&lo, hp + b * 4 + 1, 4);
            std::memcpy(&hi, hp + b * 4 + 2, 4);
            const int64_t pi = static_cast<int64_t>((static_cast<uint64_t>(hi) << 32) | lo);
            if (pv1 > rv1 || (pv1 == rv1 && pi < ri))
            {
                rv2 = std::max(rv1, pv2);
                rv1 = pv1;
                ri = pi;
            }
            else
            {
                rv2 = std::max(rv2, std::max(pv1, pv2));
            }
        }
        *v1 = rv1;
        *i1 = ri;
        *v2 = rv2;
    }

    void argmax_rows_f32(int dev, const Buf &x, int64_t rows, int64_t n, const Buf &out) override
    {
        if (rows < 1 || n < 1 || n > 0xFFFFFFFFLL || x.bytes < rows * n * 4 || out.bytes < rows * 8)
        {
            throw std::runtime_error("argmax_rows_f32: invalid shape");
        }
        // One work-group per row. A vocab-shard row (~0.5 MiB) that the head
        // GEMM just wrote is L2-resident, so one Xe core scans it in a few
        // microseconds, and a max over packed keys needs no partials pass.
        constexpr int kArgmaxWG = 1024;
        const float *X = as_f32(x);
        uint64_t *O = static_cast<uint64_t *>(out.p);
        qs_[dev].parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(rows) * kArgmaxWG, kArgmaxWG), [=](sycl::nd_item<1> it) {
                const int64_t r = static_cast<int64_t>(it.get_group(0));
                const float *row = X + r * n;
                uint64_t best = 0;
                for (int64_t i = static_cast<int64_t>(it.get_local_id(0)); i < n; i += kArgmaxWG)
                {
                    best = sycl::max(best, argmax_key(row[i], i));
                }
                best = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<uint64_t>());
                if (it.get_local_id(0) == 0)
                {
                    O[r] = best;
                }
            });
    }

  private:
    void ensure_top2(int dev)
    {
        if (top2_.size() < devs_.size())
        {
            top2_.resize(devs_.size());
        }
        if (!top2_[dev])
        {
            top2_[dev] = alloc(dev, 128 * 4 * 4);
        }
    }
    void be_download_partials(int dev, void *dst, int64_t bytes)
    {
        qs_[dev].memcpy(dst, top2_[dev].p, static_cast<size_t>(bytes)).wait();
    }

    void ensure_ids(int dev, int64_t T)
    {
        if (ids_.size() < devs_.size())
        {
            ids_.resize(devs_.size());
        }
        const int64_t need = T * static_cast<int64_t>(sizeof(int32_t));
        if (ids_[dev].bytes < need)
        {
            if (ids_[dev])
            {
                release(ids_[dev]);
            }
            ids_[dev] = alloc(dev, need);
        }
    }

    void ensure_comm(int64_t bytes)
    {
        ensure_pair(comm_, bytes);
    }

    // Grow a per-device buffer set (one allocation per card) to `bytes`.
    void ensure_pair(std::vector<Buf> &bufs, int64_t bytes)
    {
        if (bufs.size() < devs_.size())
        {
            bufs.resize(devs_.size());
        }
        bool grow = false;
        for (auto &c : bufs)
        {
            grow |= c.bytes < bytes;
        }
        if (!grow)
        {
            return;
        }
        sync_all(); // never free a comm buffer still referenced by in-flight ops
        for (int d = 0; d < static_cast<int>(devs_.size()); ++d)
        {
            if (bufs[static_cast<size_t>(d)].bytes < bytes)
            {
                if (bufs[static_cast<size_t>(d)])
                {
                    release(bufs[static_cast<size_t>(d)]);
                }
                bufs[static_cast<size_t>(d)] = alloc(d, bytes);
            }
        }
    }

    // Global-memory scores scratch for one device (grown on demand). Used only by
    // the large-S attention path; a decode step needs T*n*max_keys f32.
    void ensure_scores(int dev, int64_t floats)
    {
        if (scores_scratch_.size() < devs_.size())
        {
            scores_scratch_.resize(devs_.size());
        }
        Buf &s = scores_scratch_[static_cast<size_t>(dev)];
        if (s.bytes >= floats * 4)
        {
            return;
        }
        qs_[dev].wait(); // no in-flight kernel referencing the old scratch
        if (s)
        {
            release(s);
        }
        // Grow to the next power of two, NOT exact fit: decode calls this with
        // the requirement rising a few floats per step, and exact-fit growth
        // means a full-device sync + realloc per global layer per token — that
        // sync chain WAS the depth-decode collapse (12B @12.7K: 6.5 tok/s).
        // Pow2 headroom makes growths logarithmic (~10 per run).
        int64_t cap = 1 << 20;
        while (cap < floats * 4)
        {
            cap <<= 1;
        }
        s = alloc(dev, cap);
    }

    // Proves the D2D copy path end-to-end at init (256KB pattern, both
    // directions, host-verified) so a driver regression fails LOUDLY at
    // startup instead of silently corrupting inference.
    void self_check_peer()
    {
        const int64_t n = 1 << 16; // 64K floats — above the silent-zero window
        Buf a = alloc(0, n * 4), b = alloc(1, n * 4);
        Buf sa = alloc(0, n * 4), sb = alloc(1, n * 4);
        std::vector<float> h0(static_cast<size_t>(n)), h1(static_cast<size_t>(n)), r(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i)
        {
            h0[static_cast<size_t>(i)] = static_cast<float>(i % 8191);
            h1[static_cast<size_t>(i)] = static_cast<float>((i * 7 + 3) % 8191);
        }
        upload(a, h0.data(), n * 4);
        upload(b, h1.data(), n * 4);
        copy_d2d(b, sa, n * 4); // pull dev1 -> dev0
        copy_d2d(a, sb, n * 4); // pull dev0 -> dev1
        sync_all();
        download(sa, r.data(), n * 4);
        if (r != h1)
        {
            throw std::runtime_error("gpu self-check: D2D pull 1->0 corrupt");
        }
        download(sb, r.data(), n * 4);
        if (r != h0)
        {
            throw std::runtime_error("gpu self-check: D2D pull 0->1 corrupt");
        }
        release(a);
        release(b);
        release(sa);
        release(sb);
    }

    std::vector<sycl::device> devs_;
    sycl::context ctx_;
    std::vector<sycl::queue> qs_;
    std::vector<sycl::queue> cq_;        // per-card copy queues (allreduce_round_begin)
    sycl::event pulls_[2][2];            // [slot][card] pulls in flight
    std::vector<Buf> ids_;
    std::vector<Buf> comm_;
    std::vector<Buf> comm_tx_; // bf16-partial all-reduce: each card's send half
    std::vector<Buf> scores_scratch_;                        // per-device gmem scores (large-S attention)
    std::vector<Buf> flash_part_;                            // flash-decode split-K partials [n,nsplit,H+2]
    // Most decode rows attention_rows puts in one launch; its scratch scales
    // with this. ORACLE_GPU_ATTN_ROWS (1..8) pins it; 1 is the per-row loop.
    int attn_rows_cap_ = [] {
        const char *e = std::getenv("ORACLE_GPU_ATTN_ROWS");
        return std::clamp(e ? std::atoi(e) : 8, 1, 8);
    }();
    std::vector<std::shared_ptr<sycl::kernel>> ocl_kernels_; // variant-7 OpenCL flash partial
    std::vector<Buf> rin_scratch_;                           // router_f64 kernel-1 output, f64 [T, D]
    int sealed_ = 0;                                         // 0=off, 1=log post-load allocs, 2=abort on first
    int64_t post_load_bytes_ = 0;                            // cumulative bytes allocated after the seal
    long long post_load_hits_ = 0;
    bool flash_prefill_ = false;     // --flash-prefill: the fast-prefill tier
    bool gemv_block_ = false;        // register-blocked decode GEMVs (E4B opt-in)
    bool esimd_attn_ = false;        // ESIMD flash-decode (E-series opt-in)
    std::vector<Buf> q8_deq_;        // per-dev bf16 dequant scratch (q8 prefill)
    std::vector<Buf> q8_xq_, q8_xd_; // per-dev activation quants (MMVQ): i8 [T,D], f16 [T,D/32]
    bool mmvq_ = false;              // q8 decode-GEMV variant B (int8 dp4a)
    int flash_decode_ = 0;           // 0 off, 1 online split-K, 2 two-pass (within-band)
    int gdn_lpd_ = 4;                // SLM GDN scan lanes per output column (1|2|4|8)
    int gdn_tier_ = 2;               // 0 device-memory reference, 1 SLM, 2 column-parallel
    std::vector<Buf> gdn_qn_, gdn_kn_, gdn_raw_; // column-tier stage buffers
    std::vector<Buf> gdn_gate_;                  // column tier: [beta | decay] per (t, value head)
    std::vector<Buf> gdn_qh_, gdn_kh_;           // chunked GDN: bf16 normalized q, k
    std::vector<Buf> gdn_ck_;                    // chunked GDN: GdnChunkBufs for one piece
    std::vector<Buf> top2_;
    // Fused XMX flash attention (k=v global prefill): K'/V'^T key-slab
    // (bounded, ORACLE_FUSED_SLAB keys) + per-row (O, m, l) running state
    // (chunk-scaled). Neither grows with context depth — see attn_fused_xmx.
    std::vector<Buf> fused_kv_, fused_state_;

#if ORACLE_GPU_DNNL
    // ---- oneDNN (DPAS/XMX) state, --flash-prefill tier only ----
    // Engines/streams wrap OUR devices/context/in-order queues (SYCL interop),
    // so primitive execution is ordered against the hand-written kernels with
    // no extra syncs. See dnnl_mm for the determinism contract.
    std::vector<dnnl::engine> dnnl_eng_;
    std::vector<dnnl::stream> dnnl_strm_;
    struct DnnlPrim
    {
        dnnl::matmul prim;
        std::list<std::vector<int64_t>>::iterator lru;
        int dev;
    };
    std::map<std::vector<int64_t>, DnnlPrim> dnnl_prims_; // see dnnl_prim()
    std::list<std::vector<int64_t>> dnnl_lru_;            // most recent first
    // Fused prefill attention (graph_sdpa). Declared engines-first so the
    // compiled partitions are destroyed before the engines they were built on.
    bool sdpa_on_ = false; // ORACLE_GPU_NO_SDPA / ORACLE_GPU_NO_DNNL_ATTN: gemm_attention
    // optional: dnnl::graph::allocator's default constructor builds a host
    // allocator, which this SYCL runtime rejects.
    std::optional<dnnl::graph::allocator> sdpa_alloc_;
    std::vector<dnnl::engine> sdpa_eng_;
    std::vector<dnnl::stream> sdpa_strm_;
    std::map<std::vector<int64_t>, SdpaPart> sdpa_parts_; // see sdpa_part()
    std::list<std::vector<int64_t>> sdpa_lru_;            // most recent first
    std::vector<Buf> kmat_, vmat_; // materialized K/V rows (k=v layers)
    std::vector<Buf> gsc_, gpr_;   // gemm_attention scores f32 / probs bf16
    bool gemm_attn_reserved_ = false; // gsc_/gpr_ taken to their cap (reserve_gemm_attention)
    // Scores-scratch cap: gemm_attention blocks the queries so gsc_/gpr_ never
    // exceed this. The old 512 MiB let a deep-context chunk keep a 256 MiB score
    // matrix + 128 MiB probs when a 4x-smaller query block computes bit-identical
    // results at no measured throughput cost (the DPAS GEMMs are the same total
    // work). Lowered to 128 MiB: saves ~388 MiB on 31B @65536, ttft unchanged
    // (23.55 vs 23.56s measured). Query blocks stay >=512 rows to 65536 ctx.
    // ORACLE_GPU_GEMM_SCORE_CAP overrides. Does NOT bound kmat_/vmat_ (recomputed
    // K/V), which scale with context depth, not the query block.
    int64_t gemm_cap_ = 128LL << 20;
    bool dnnl_on_ = false;       // false when ORACLE_GPU_NO_DNNL is set (A/B lever)
    bool dnnl_attn_off_ = false; // ORACLE_GPU_NO_DNNL_ATTN: qb-kernel fallback
    bool dnnl_decode_ = false;   // T==1 GEMVs on oneDNN (see matmul)
#endif
    // ORACLE_GPU_EXPF_NOFMA: flip the glibc-expf port's polynomial contraction
    // variant if a libm update ever changes the host's (expf-sweep gate detects).
    bool expf_nofma_ = false;

    // Grow-only per-device scratch (mirrors ensure_scores). Growth drains the
    // card's queue first: kernels already enqueued may still reference the
    // old buffer (e.g. a prefill microbatch's GDN stage before a wider one).
    void ensure_bytes(int dev, Buf &s, int64_t bytes)
    {
        if (s && s.bytes >= bytes)
        {
            return;
        }
        if (s)
        {
            qs_[static_cast<size_t>(dev)].wait();
            release(s);
        }
        s = alloc(dev, bytes);
    }
};

} // namespace

std::unique_ptr<Backend> Backend::create(int gpu_count, bool verbose)
{
    return std::make_unique<SyclBackend>(gpu_count, verbose);
}

} // namespace gpu
} // namespace oracle
