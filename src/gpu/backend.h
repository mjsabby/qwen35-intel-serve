// GPU backend abstraction for the gemma-4 forward pass. The model
// orchestration speaks only to this interface; src/gpu/sycl_backend.cpp is
// the Intel (SYCL over Level-Zero) implementation for the Arc Pro B70 pair.
//
// Numerics contract = the BF16 twin policy (README "BF16 twin"): bf16
// weights/activations at op boundaries, f32 accumulation inside matmuls,
// f32 norm/softmax/rope internals. Plain f32/f64 elementwise arithmetic is
// IEEE-identical to the CPU twin; transcendentals (exp/tanh) and reduction
// orders are not, which is inside the twin's published envelope.
//
// Supported gpu_count is 1 or 2 (the tested configurations). Everything
// with an N>2 lurk is marked GPUGPU at the site.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace oracle
{
namespace gpu
{

// Opaque device buffer. Contents dtype is by convention at each call site:
// bf16 activations/weights (uint16 storage), f32 partials/logits/tables,
// int32 ids. `view` derives an offset alias (USM pointer arithmetic).
struct Buf
{
    void *p = nullptr;
    int dev = -1;
    int64_t bytes = 0;
    explicit operator bool() const
    {
        return p != nullptr;
    }
};

inline Buf view(const Buf &b, int64_t byte_off)
{
    return Buf{static_cast<char *>(b.p) + byte_off, b.dev, b.bytes - byte_off};
}

// Decoding of Backend::argmax_rows_f32 keys. The high word alone orders the
// row maxima (so shards compare by it); the low word is the complemented
// first index of that maximum.
inline uint32_t argmax_key_order(uint64_t key)
{
    return static_cast<uint32_t>(key >> 32);
}
inline int64_t argmax_key_index(uint64_t key)
{
    return static_cast<uint32_t>(~static_cast<uint32_t>(key));
}

// Q8_0 weight (serving tier, docs/gpu.md "Q8"): SOA repack of llama.cpp's
// q8_0 — qs int8 [rows, D] quants, d f16 [rows, D/32] per-32-block scales.
// Quantized at load from the bf16 checkpoint with the exact
// quantize_row_q8_0_ref recipe (f32 amax/127, f16-stored d, q = roundf(x *
// (1.0f/d))) — verified BIT-IDENTICAL to the unsloth Q8_0 GGUF blocks, so a
// Q8 run computes on the same weights llama.cpp-Q8_0 does. D (and every row
// offset) must be a multiple of 32 so views stay block-aligned.
struct QW
{
    Buf qs; // int8 quants
    Buf d;  // f16 block scales
    explicit operator bool() const
    {
        return static_cast<bool>(qs);
    }
};

// Row-offset view (row0 rows into a [rows, D] q8_0 weight).
inline QW qview(const QW &w, int64_t row0, int64_t D)
{
    return QW{view(w.qs, row0 * D), view(w.d, row0 * (D / 32) * 2)};
}

// IEEE f32 -> f16 with round-to-nearest-even (incl. denormals/inf/nan carry)
// — bit-identical to numpy/sycl::half/GGML_FP32_TO_FP16, gpu_tests gates it
// against golden pairs. The q8_0 block scales store through this.
inline uint16_t f32_to_f16_rne(float f)
{
    uint32_t x;
    __builtin_memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    x &= 0x7FFFFFFFu;
    if (x >= 0x47800000u)
    { // overflow: inf (or nan payload)
        return static_cast<uint16_t>(x > 0x7F800000u ? sign | 0x7E00u : sign | 0x7C00u);
    }
    if (x < 0x38800000u)
    { // f16 subnormal or zero
        if (x < 0x33000000u)
        {
            return static_cast<uint16_t>(sign); // < 2^-25 -> 0
        }
        const uint32_t shift = 126u - (x >> 23); // 14..24
        const uint32_t mant = (x & 0x7FFFFFu) | 0x800000u;
        uint32_t a = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (a & 1u)))
        {
            a++;
        }
        return static_cast<uint16_t>(sign | a);
    }
    const uint32_t mant = x & 0x7FFFFFu;
    uint32_t r = (((x >> 23) - 112u) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u)))
    {
        r++; // carry may bump exp: correct
    }
    return static_cast<uint16_t>(sign | r);
}

// E-series ClippedEinsum bounds: clamp(x, in_lo, in_hi) before the matmul,
// clamp(y, out_lo, out_hi) after the output round. f64 like the trained
// scalars (a clamped value equals the bound itself, off the bf16 grid —
// same as the CPU twin's clamp_buffer-after-round semantics).
struct Clip
{
    double in_lo, in_hi, out_lo, out_hi;
};

class Backend
{
  public:
    virtual ~Backend() = default;

    // gpu_count 1 or 2. GPUGPU: >2 needs all-pairs peer enabling checks,
    // topology-aware placement, and ring/hierarchical reductions; nothing
    // below is written for that.
    static std::unique_ptr<Backend> create(int gpu_count, bool verbose = false);

    virtual int gpus() const = 0;
    virtual std::string device_name(int dev) const = 0;
    virtual int64_t free_mem(int dev) const = 0;

    virtual Buf alloc(int dev, int64_t bytes) = 0;
    // Arm the post-load allocation seal (0=off, 1=log, 2=abort). Default no-op
    // so non-SYCL backends need not implement it.
    virtual void seal_allocs(int /*mode*/)
    {
    }
    // Pinned host-USM, readable/writable by kernels on ANY device over PCIe
    // (dev = -1). Used for --mmproj-host media placement (irun-style): media
    // weights AND scratch live in system RAM, VRAM cost ~0, encode pays PCIe.
    virtual Buf alloc_host(int64_t bytes) = 0;
    virtual void release(Buf &b) = 0;
    virtual void zero(int dev, const Buf &b, int64_t bytes) = 0;

    // Host<->device transfers: weight upload at load time, small per-step
    // control data (MoE indices/weights), and final logits download.
    // Inference-time inter-GPU traffic never touches host (D2D copies only).
    //
    // CONTRACT: upload() is SYNCHRONOUS — on return, `src` may be immediately
    // reused/freed by the host, and the device dst is ordered against later
    // work on that device's in-order queue. Do NOT weaken this to an async
    // copy with a reused staging buffer: a peer implementation lost days to
    // exactly that (host refilled the MoE index staging buffer while the
    // previous expert's async copy was still in flight -> corrupted routing,
    // ~1/3 of tokens got zero expert output, no NaNs — just quiet garbage).
    // If M4 pipelining ever needs async uploads, use per-slot ring staging
    // with completion events, never a single reused buffer.
    virtual void upload(const Buf &dst, const void *src, int64_t bytes) = 0;
    virtual void download(const Buf &src, void *dst, int64_t bytes) = 0;
    // Device-to-device (same or peer device; direct over PCIe when peer).
    virtual void copy_d2d(const Buf &src, const Buf &dst, int64_t bytes) = 0;

    // Interleave two head-split KV halves into a contiguous full cache, all
    // bf16 on `dev`: full[s, 0:Kl, :] = a[s], full[s, Kl:2*Kl, :] = b[s], for
    // s in [0,S). Reconstructs the base model's [S, K, H] draft cache from a
    // 2-GPU contiguous head split (dev0 holds heads [0,Kl), dev1 [Kl,2Kl)); the
    // foreign half is D2D-copied into a local buffer FIRST, so this kernel only
    // ever touches `dev`-local memory. Pure copy (no reduction) => deterministic.
    // GPUGPU: assumes exactly two halves (g==2).
    virtual void kv_interleave(int dev, const Buf &full, const Buf &a, const Buf &b, int64_t S, int64_t Kl,
                               int64_t H) = 0;

    virtual void sync(int dev) = 0;
    virtual void sync_all() = 0;

    // Opt into the fast-prefill tier (--flash-prefill). Two effects: (1) global
    // attention for EVERY prefill chunk (T > 1) runs the tier's attention —
    // DPAS GEMM attention when built with oneDNN, else the streaming
    // online-softmax kernels — which both lifts the ~32K SLM score cap (long
    // PROMPTS load) and avoids the occupancy-starved SLM kernel below it;
    // (2) when built with oneDNN, prefill-sized matmuls (T >= 8, unclipped
    // bf16) run on the XMX/DPAS engines instead of the hand-written vector-FMA
    // kernels. Neither is bit-identical to the default path (different
    // accumulation order — a within-twin-band tier), but both stay run-to-run
    // deterministic. Decode steps (T == 1) always stay on the bit-exact
    // kernels. Off by default.
    virtual void set_flash_prefill(bool on) = 0;

    // Enable register-blocked decode GEMVs (kRB output rows per subgroup, x
    // loaded once and fed to kRB fma chains). BITWISE-identical to the default
    // one-row kernel (same per-row accumulation order + sg_sum tree) — purely a
    // scheduling change. MEASURED per-model: helps E4B (+4% decode) but
    // regresses the dense models (12B/31B −3-4%) and E2B, so it is OFF by
    // default and GpuModel opts in only for the shapes that benefit.
    // ORACLE_GPU_GEMV_BLOCK={0,1} forces it off/on regardless.
    virtual void set_gemv_block(bool on) = 0;

    // Enable the ESIMD flash-decode path (variant 6) for this model. MEASURED to
    // help only E-series (all plain-K/V: E4B 44.7->50.1) and to HURT k=v models
    // (12B: the k=v rebuild is register-bound in ESIMD, and interleaving ESIMD
    // sliding with SYCL k=v-global per layer pays kernel-switch overhead). So
    // GpuModel enables it only for E-series; when armed with --flash-prefill it
    // becomes their default flash-decode variant. Off => k=v models stay on v5.
    virtual void set_esimd_attn(bool on) = 0;

    // Select the MMVQ decode-GEMV variant for the Q8 tier: activations are
    // quantized per 32-block to q8 (d = amax/127 f16, q = roundf(x/d)) once
    // per GEMV call and the dot runs int8*int8 -> int32 per block (the dp4a
    // idiom IGC pattern-matches), acc += f32(dw)*f32(dx)*f32(sumi). Off =
    // variant A: per-element dequant (f32(q)*f32(d)) fma against bf16 x.
    // ORACLE_GPU_MMVQ={0,1} forces it regardless.
    virtual void set_mmvq(bool on) = 0;
    // Reserve the backend-owned MMVQ activation quantization surfaces. The
    // buffers are shared by all Q8 GEMV variants and grow geometrically; the
    // model computes the largest reachable element count before allocation
    // sealing so prompt-dependent MoE routing cannot grow them at request
    // time.
    virtual void reserve_q8_activations(int dev, int64_t elements) = 0;
    // Reserve every depth-dependent attention scratch surface for the widest
    // chunk this model will ever run at its deepest position. Prewarm's own
    // forwards do NOT reach the high-water mark: they execute exactly two
    // shapes (widest chunk at max depth, one token at max depth), while these
    // buffers are sized from the *product* of the query block and the context
    // length and are exact-fit, so an intermediate depth reallocates. That is
    // what aborted a sealed long-context ingest: a short multi-token prefill
    // against a deep cache -- the prefix-reuse shape every follow-up turn of a
    // long conversation produces. The backend owns the sizing rules, so it is
    // given the model's shape rather than a byte count (per-device query and
    // KV heads and the head dim, so it can also qualify the fused prefill
    // attention, which needs no scratch, and skip the reservations it obsoletes).
    // decode_rows bounds the query rows one attention_rows() call can carry
    // (1 when the model never verifies a draft).
    virtual void reserve_attn_scratch(int dev, int64_t chunk, int64_t heads,
                                      int64_t kv_heads, int64_t head_dim,
                                      int64_t max_seq, int64_t decode_rows) = 0;

    // ---- Q8_0 weight tier (serving; NOT the bf16 twin contract — a separate
    // accuracy class gated against llama.cpp-Q8_0 on the same bit-identical
    // weights). All q8 matmuls: f32 accumulate, deterministic fixed-order
    // per-output reductions (run-to-run bitwise), no clip support (text
    // matmuls only). T >= 8 dequantizes to an internal bf16 scratch and
    // delegates to matmul() (tiled / DPAS prefill paths); T < 8 runs the
    // q8 GEMV (variant A or MMVQ per set_mmvq). ----
    virtual void matmul_q8(int dev, const Buf &x, const QW &w, const Buf &y, int64_t T, int64_t D, int64_t O,
                           bool y_f32 = false) = 0;
    // Split-output q8 GEMV over row-concatenated weights (decode fused q|k|v,
    // gate|up) — the q8 analogue of matmul_split.
    virtual void matmul_split_q8(int dev, const Buf &x, const QW &w, const Buf &y0, int64_t O0, const Buf &y1,
                                 int64_t O1, const Buf &y2, int64_t O2, int64_t T, int64_t D) = 0;
    // Batched expert GEMV over one selection record, q8 weights. stride_e /
    // off_e are in ELEMENTS of the [E, rows, D] layout exactly like
    // moe_gemv_batch (qs offsets = elements, d offsets = elements/32).
    virtual void moe_gemv_batch_q8(int dev, const Buf &x_bf16, const QW &w, const Buf &sel, int K, int64_t e_lo,
                                   int64_t Es, int64_t stride_e, int64_t off_e, int64_t x_stride_k, const Buf &y_f32,
                                   int64_t D, int64_t O) = 0;
    // head() over a q8 table slice (matmul_q8 y_f32 + the identical softcap
    // epilogue).
    virtual void head_q8(int dev, const Buf &h, const QW &table, const Buf &logits, int64_t T, int64_t D, int64_t Vs,
                         float cap) = 0;
    // embed() over a q8 table slice: row value dequantizes f32(q)*f32(d), the
    // sqrt(D) multiply stays f32, one bf16 round (val = bf16(q*d*scale)).
    virtual void embed_q8(int dev, const int32_t *ids_host, int64_t T, const QW &table, const Buf &out, int64_t D,
                          double scale, int64_t v0, int64_t vs, bool out_f32 = false) = 0;
    // ple_combine() over a q8 per-layer table: the row widens
    // f64(f32(q)*f32(d)) instead of f64(f32(bf16)) — llama.cpp-Q8_0 quantizes
    // per_layer_token_embd too, so the Q8 tier matches its policy.
    virtual void ple_combine_q8(int dev, const int32_t *ids_host, int64_t T, const QW &table, const Buf &x, int64_t NLP,
                                double sqrt_p, double rsqrt2) = 0;
    // out_bf16[r*D+i] = bf16(f32(qs[r*D+i]) * f32(d[r*(D/32)+i/32])) — the
    // prefill scratch dequant (and a unit-gate surface).
    virtual void dequant_q8(int dev, const QW &w, const Buf &out_bf16, int64_t rows, int64_t D) = 0;

    // ---- kernels (enqueued on dev's in-order queue) ----

    // y[T,O] = x[T,D] @ w[O,D]^T (HF weight layout), f32 accumulation.
    // x, w bf16. y bf16 rounded once after full accumulation — unless
    // y_f32, which leaves y as raw f32 partials (for cross-GPU reduction;
    // the round then happens once after the reduce, matching the twin's
    // round-after-full-sum semantics).
    virtual void matmul(int dev, const Buf &x, const Buf &w, const Buf &y, int64_t T, int64_t D, int64_t O,
                        bool y_f32 = false, const Clip *clip = nullptr) = 0;

    // RMSNorm rows x dim: f32 mean-of-squares (fixed-order tree), scale
    // multiply, bf16 out. scale is an f32 buffer or null (no-scale variant).
    // Per-head q/k/v norms are this with rows = T*heads, dim = H.
    virtual void rmsnorm(int dev, const Buf &x, const Buf &scale, const Buf &y, int64_t rows, int64_t dim,
                         float eps) = 0;

    // Per-row reciprocal RMS scalar rn = 1/sqrt(mean(x^2)+eps), f32 [rows] out.
    // Uses the SAME fixed-order reduction as rmsnorm, so a later
    // bf16(x*rn*scale) reproduces rmsnorm bit-for-bit. This is what lets k=v
    // cache-sharing store the source + rn once and recompute K/V at read
    // (K = rope(bf16(src*rn*k_scale)), V = bf16(src*rn)) bit-identically.
    virtual void rms_scale(int dev, const Buf &x, const Buf &rn_out, int64_t rows, int64_t dim, float eps) = 0;

    // In-place partial-rotation rope on qk [T, n, H] bf16 at absolute
    // positions pos0..pos0+T-1. table is f32 [max_pos, 2, H/2] (sin,cos)
    // uploaded from the host F32Emu tables (bit-identical trig to the twin);
    // pairs (d, d+H/2) rotate for d < rotated, the rest pass through.
    virtual void rope(int dev, const Buf &qk, int64_t T, int n, int H, const Buf &table, int rotated, int64_t pos0) = 0;
    // Qwen partial RoPE rotates [0,rotary_dim) with the pair offset
    // rotary_dim/2 (not head_dim/2 as Gemma's proportional partial mode does).
    virtual void rope_qwen(int dev, const Buf &qk, int64_t T, int n, int head_dim,
                           int rotary_dim, const Buf &table, int64_t pos0) = 0;

    // Split a row-interleaved Qwen vision projection [T,3*D] into three
    // contiguous [T,D] planes. The fused qkv projection is materially faster
    // than three oneDNN GEMMs, while the attention/RoPE kernels want planar
    // q/k/v storage.
    virtual void qkv_split(int dev, const Buf &qkv, const Buf &q, const Buf &k,
                           const Buf &v, int64_t T, int64_t D) = 0;

    // Replace selected rows in a replicated text activation. row_for_token[t]
    // is -1 for an ordinary token or a row of image_features otherwise.
    // Used after vocab-sharded embedding gather for <|image_pad|> injection.
    virtual void replace_rows_bf16(int dev, const Buf &activation,
                                   const Buf &image_features,
                                   const Buf &row_for_token, int64_t T,
                                   int64_t D) = 0;

    // out[r,0:D] = a[r], out[r,D:2D] = b[r], all bf16.
    virtual void concat_rows_bf16(int dev, const Buf &a, const Buf &b,
                                  const Buf &out, int64_t rows,
                                  int64_t D) = 0;

    // Attention for one (kind, layer): q [T,n,H] bf16, cache k/v [S,kh,H]
    // bf16, out [T,n,H] bf16. Query t sits at absolute position S0+t and
    // attends keys j <= S0+t with j > S0+t-window when window > 0 (sliding);
    // window == 0 means global. No attention scaling; f32 scores/softmax;
    // probs rounded bf16; f32 FMA aggregation over V.
    // ring > 0: the k/v buffers are a `ring`-row ring buffer; logical key j is
    // stored at row j % ring (sliding-window decode cache). The key iteration
    // order (j low->high) is unchanged, so the result is bit-identical to a
    // linear cache holding the same keys. ring == 0: rows are linear (j).
    // GPUGPU: bidirectional image-block masks land with the media phase.
    virtual void attention(int dev, const Buf &q, const Buf &k, const Buf &v, const Buf &out, int64_t T, int64_t S0,
                           int64_t S, int n, int kh, int H, int64_t window, int64_t ring = 0) = 0;

    // Decode attention for a block of T query rows over a linear global cache:
    // row t is the decode query at position S0 + t against keys [0, S0 + t],
    // bitwise what T separate T == 1 attention() calls produce (speculative
    // verify and MTP commit rows). Unlike a T > 1 attention() call, it never
    // takes the prefill tiers.
    virtual void attention_rows(int dev, const Buf &q, const Buf &k, const Buf &v, const Buf &out, int64_t T,
                                int64_t S0, int n, int kh, int H) = 0;

    // k=v cache-sharing (global k_eq_v layers): instead of separate K/V caches,
    // the source cache holds the bf16 k_proj output [S,kh,H] and rn holds its
    // per-key reciprocal RMS [S,kh]. attention rebuilds K = rope(bf16(src*rn*
    // kscale)) and V = bf16(src*rn) per element — bit-identical to reading stored
    // K/V (see rms_scale), halving the cache. Global => linear (no ring), no
    // window. kscale is the k_norm weight [H]; rope is [max_pos,2,rotated].
    virtual void attention_kshare(int dev, const Buf &q, const Buf &src, const Buf &rn, const Buf &kscale,
                                  const Buf &rope, int rotated, const Buf &out, int64_t T, int64_t S0, int64_t S, int n,
                                  int kh, int H) = 0;

    // gate = round_bf16(gelu_tanh_f32(gate) * f32(up)), elementwise [n], bf16.
    virtual void geglu(int dev, const Buf &gate, const Buf &up, int64_t n) = 0;

    // Qwen text/vision elementwise surfaces. All inputs/outputs are bf16 at
    // model boundaries with f32 opmath inside the kernel.
    // gate <- bf16(silu(gate) * up)
    virtual void swiglu(int dev, const Buf &gate, const Buf &up, int64_t n) = 0;
    // x <- bf16(x * bf16(sigmoid(gate))); gate may be a scalar per row when
    // gate_stride == 0, otherwise it is elementwise.
    virtual void sigmoid_mul(int dev, const Buf &x, const Buf &gate, int64_t rows,
                             int64_t dim, bool scalar_gate) = 0;
    virtual void gelu_tanh_bf16(int dev, const Buf &x, int64_t n) = 0;
    virtual void gelu_erf_bf16(int dev, const Buf &x, int64_t n) = 0;

    // out = round_bf16(f32(a) + f32(b)), bf16 [n]. With scale != 1:
    // out = round_bf16((f32(a) + f32(b)) * f32(scale)).
    virtual void add_bf16(int dev, const Buf &a, const Buf &b, const Buf &out, int64_t n, float scale = 1.0f) = 0;

    // out = round_bf16(f32(x) * f32(scale)) — the block's layer_scalar
    // multiply, a SEPARATE rounding step after the residual add in the twin.
    virtual void scale_bf16(int dev, const Buf &x, const Buf &out, int64_t n, float scale) = 0;

    // Embedding gather with vocab slice [v0, v0+vs): out[t] = rows of the
    // (sliced) table times the twin's bf16-held sqrt(D), f32 multiply. Tokens
    // outside the slice write ZERO rows, so vocab-split partials from two
    // devices sum (via allreduce) to the exact single-device rows. out is
    // bf16 by default; out_f32 emits f32 (the partial for that reduce).
    virtual void embed(int dev, const int32_t *ids_host, int64_t T, const Buf &table, const Buf &out, int64_t D,
                       double scale, int64_t v0, int64_t vs, bool out_f32 = false) = 0;

    // logits[T,Vs] f32 = h[T,D] bf16 @ table_slice[Vs,D] bf16 with f32 acc,
    // then softcap: 30*tanh(logits/30) in f32 when cap > 0.
    virtual void head(int dev, const Buf &h, const Buf &table, const Buf &logits, int64_t T, int64_t D, int64_t Vs,
                      float cap) = 0;

    // Pairwise all-reduce: dst0 = dst1 = src0 + src1 (f32, n elements).
    // Each device PULLS the other's src via a copy-engine D2D memcpy into local
    // scratch (direct over PCIe, no host staging), then adds locally. IEEE f32
    // addition commutes bitwise, so both devices hold identical sums.
    // Kernels must not read peer USM in an all-reduce. ONE-WAY peer reads are
    // legal and fast here (one spanning context, peer access enabled before
    // context creation; correct from 64 KiB to 512 MiB, and a float4-wide read
    // saturates the link at 27.9 GB/s). But an all-reduce needs BOTH cards
    // reading each other simultaneously, and that raises DEVICE_LOST at
    // 0.16 MiB -- reproduced standalone with two barriers and two kernels. The
    // copy-engine pull is the only shape that works. See sycl_backend.cpp.
    // GPUGPU: pair-only; N>2 needs a ring.
    virtual void allreduce_pair_f32(const Buf &src0, const Buf &src1, const Buf &dst0, const Buf &dst1, int64_t n) = 0;

    // allreduce_pair_f32 followed by round_to_bf16 on both cards, done as a
    // reduce-scatter + bf16 all-gather instead. Each element is summed on ONE
    // card, with the same operand order that card used before, and only the
    // bf16 result travels back -- so the link carries 3n bytes per direction
    // instead of 4n and device memory 8n instead of 22n, while every output
    // byte stays identical to the two-call form. Use wherever the reduced value
    // is consumed as bf16; the MoE paths that keep accumulating in f32 cannot.
    virtual void allreduce_round_pair(const Buf &src0, const Buf &src1, const Buf &dst0, const Buf &dst1,
                                      int64_t n) = 0;

    // allreduce_round_pair split in two for overlapped prefill (two cards).
    // begin enqueues both cards' pulls of the peer's f32 partials over
    // elements [off, off + n) on copy queues, once each compute queue reaches
    // this point; end makes both compute queues wait for those pulls and
    // writes the fused add + bf16 round to dst[off, off + n). Compute work
    // enqueued between the two -- touching neither src nor dst in that range
    // -- runs while the link transfers. Same operands, same single rounding:
    // bitwise allreduce_round_pair. Slots 0 and 1 may be in flight at once,
    // over disjoint ranges. Available when allreduce_split() (two cards on the
    // default full-width exchange); the staging must already cover
    // [0, off + n), which an allreduce_round_pair over the whole chunk
    // guarantees.
    virtual bool allreduce_split() const = 0;
    virtual void allreduce_round_begin(int slot, const Buf &src0, const Buf &src1, int64_t off, int64_t n) = 0;
    virtual void allreduce_round_end(int slot, const Buf &src0, const Buf &src1, const Buf &dst0, const Buf &dst1,
                                     int64_t off, int64_t n) = 0;

    // Round f32 buffer to bf16 buffer (RNE), [n].
    virtual void round_to_bf16(int dev, const Buf &f32_in, const Buf &bf16_out, int64_t n) = 0;
    // Exact widening of bf16 storage to f32, [n]. Used by Qwen's router:
    // the projection materializes bf16 before the f32 softmax/top-k region.
    virtual void widen_bf16(int dev, const Buf &bf16_in, const Buf &f32_out,
                            int64_t n) = 0;

    // ---- f64 ops (native fp64 on the B70). The CPU twin computes the PLE
    // chain and the MoE router/combine at f64, rounding only at use — these
    // kernels keep that policy on device. ----

    // y_f64[T,O] = x_bf16[T,D] @ (f64(w_bf16[O,D]) * wscale)^T, f64 FMA
    // accumulation. The weight widening+prescale happens IN-KERNEL — the two
    // f64 ops per element are identical to prescaling at load, so results are
    // bitwise the old f64-stored form at a quarter of the weight traffic
    // (E4B's PLE projection: 147 -> 37 MB/token).
    virtual void matmul_f64w(int dev, const Buf &x, const Buf &w_bf16, double wscale, const Buf &y, int64_t T,
                             int64_t D, int64_t O) = 0;
    // f64 RMSNorm (scale f64 or null), in-place ok.
    virtual void rmsnorm_f64(int dev, const Buf &x, const Buf &scale, const Buf &y, int64_t rows, int64_t dim,
                             double eps) = 0;
    // PLE combine: x[t, j] = (x[t, j] + f64(table_bf16[tok_t, j]) * sqrt_p) * rsqrt2
    // over j in [0, NLP). Out-of-vocab/negative tokens use row 0 (reference
    // clamp). sqrt_p and rsqrt2 are host-computed (bit-identical to the twin).
    virtual void ple_combine(int dev, const int32_t *ids_host, int64_t T, const Buf &table, const Buf &x, int64_t NLP,
                             double sqrt_p, double rsqrt2) = 0;
    // gate[t, p] = round_bf16(gelu_tanh_f32(gate[t, p]) * f32(ple[t*row_stride + off + p]))
    virtual void geglu_ple(int dev, const Buf &gate, const Buf &ple_f64, int64_t T, int64_t P, int64_t row_stride,
                           int64_t off) = 0;
    // The PLE gate GEMV with geglu_ple fused as the store epilogue: per output
    // (t, p), v = round_bf16(f32 acc) exactly as matmul(), then
    // y = round_bf16(gelu_tanh_f32(f32(v)) * f32(ple[t*row_stride + off + p]))
    // — element-for-element the matmul + geglu_ple chain, one launch.
    virtual void matmul_geglu_ple(int dev, const Buf &x, const Buf &w, const Buf &ple_f64, const Buf &y, int64_t T,
                                  int64_t D, int64_t P, int64_t row_stride, int64_t off) = 0;
    // rmsnorm + residual add fused (one WG per row, identical stage math):
    //   n  = rmsnorm(x, scale)                        (rmsnorm, fixed tree)
    //   xn = round_bf16(f32(n) + f32(xn))             (add_bf16, a=n b=xn)
    virtual void norm_add(int dev, const Buf &x_bf16, const Buf &scale, const Buf &xn_bf16, int64_t rows, int64_t D,
                          float eps) = 0;

    // MoE router: logits_f32[t, e] = f32( dot_f64( rmsnorm_f64(h1[t]) * rsqrtD *
    // rscale, rw[e] ) ) — h1/rw bf16 widened in-kernel, everything else f64
    // (the twin keeps the router input chain and dots at f64; softmax/top-k
    // then run on HOST in f32, bit-matching the reference selection).
    virtual void router_f64(int dev, const Buf &h1, const Buf &rscale_f64, const Buf &rw, const Buf &logits_f32,
                            int64_t T, int64_t D, int64_t E, double rsqrtD, double eps) = 0;
    // dst_bf16[m] = src_bf16[idx[m]] rows of width D.
    virtual void gather_rows(int dev, const Buf &src, const Buf &idx_i32, const Buf &dst, int64_t M, int64_t D) = 0;
    // out_bf16 = round_bf16(gelu_tanh_f32(gate_f32) * up_f32), elementwise [n]
    // (expert GeGLU: the twin's gate/up stay RAW f32 accumulations until here).
    virtual void geglu_f32(int dev, const Buf &gate, const Buf &up, const Buf &out, int64_t n) = 0;
    // Qwen expert equivalent: raw-f32 gate/up accumulations -> bf16 SwiGLU.
    virtual void swiglu_f32(int dev, const Buf &gate, const Buf &up, const Buf &out,
                            int64_t n) = 0;
    // dst_f64[idx[m], d] += wk_f64[m] * (f64(src_f32[m, d]) * pes)   (f64 FMA;
    // rows within a launch are disjoint; launches are in-order -> deterministic)
    virtual void scatter_fma_f64(int dev, const Buf &src_f32, const Buf &idx_i32, const Buf &wk_f64, double pes,
                                 const Buf &dst_f64, int64_t M, int64_t D) = 0;
    virtual void fill_f64(int dev, const Buf &b, int64_t n, double v) = 0;

    // ---- fused MoE decode (the ~30 router downloads + ~50 host-sequenced
    // launches per 26B token were the decode gap vs irun; docs/gpu.md) ----

    // Device-side MoE selection, BIT-identical to the retired host selection:
    // the reference algorithm verbatim (f32 softmax over E logits with an
    // ascending-e serial denom, full (prob desc, index asc) ordering, top-K,
    // ties to the lower index, ascending-e renorm, f32 divide then f64 widen)
    // with exp evaluated by a device port of glibc expf — expert choice is
    // model structure, so the device may not substitute its own exp (a
    // sycl::exp first cut swapped boundary experts and left the twin band;
    // 2026-07-13). The expf-sweep gate enforces device==libm bitwise. Per
    // token t the record at sel + t*K*16 bytes holds: wk f64[K] (renormed
    // weights, ascending expert order), idx i32[K] (chosen experts, ascending),
    // ranked i32[K] (rank order, for --dump-moe-choices). K <= 16.
    virtual void moe_select(int dev, const Buf &logits_f32, const Buf &sel, int64_t T, int64_t E, int K) = 0;

    // GATE-ONLY: y[i] = the exact exp moe_select uses (glibc-expf device port,
    // active contraction variant) — gpu_tests sweeps it against host libm expf
    // for bit-identity, the property MoE selection depends on.
    virtual void expf_test(int dev, const Buf &x_f32, const Buf &y_f32, int64_t n) = 0;

    // GATE-ONLY: ESIMD smoke test (out = a + b over n f32) — proves the ESIMD
    // toolchain compiles/runs in the AOT build alongside the SYCL kernels.
    virtual void esimd_vadd_test(int dev, const Buf &a, const Buf &b, const Buf &out, int64_t n) = 0;

    // GATE-ONLY: OpenCL-C smoke test (out = a + b) via the runtime kernel_compiler
    // — proves we can compile+dispatch ocloc-class OpenCL kernels on our queue
    // (the path to match irun's OpenCL attention codegen).
    virtual void ocl_vadd_test(int dev, const Buf &a, const Buf &b, const Buf &out, int64_t n) = 0;

    // GATE-ONLY: int8 XMX (joint_matrix) smoke — C[8,16] = A_s8[8,32] @ B_s8[32,16]
    // (B VNNI-packed) into int32. Proves the B70's int8 systolic MMA path (the
    // foundation for a true int8/XMX q8 verify: per-K-group int8 MMA + grouped
    // dequant, the path oneDNN can't provide for the q8_0 per-32-group format).
    // a_s8/b_vnni int8 device buffers (8*32, 32*16); c_s32 int32 [8*16].
    virtual void int8_mma_test(int dev, const Buf &a_s8, const Buf &b_vnni, const Buf &c_s32) = 0;

    // GATE-ONLY: device f64 divide/sqrt sweep buffers (div[i] = a[i]/b[i],
    // sq[i] = sqrt(a[i])) — gpu_tests proves them correctly rounded vs host
    // f64, the property the CR f32 norm-reciprocal recipe depends on.
    virtual void crf64_test(int dev, const Buf &a_f64, const Buf &b_f64, const Buf &div_f64, const Buf &sqrt_f64,
                            int64_t n) = 0;

    // Post-attention tail fused into one launch per row (stage math identical
    // to the standalone chain; CR rn makes the norm reciprocal
    // kernel-independent, which is what licenses the fusion):
    //   x   = round_bf16(f32(attn_f32[r]))            (round_to_bf16)
    //   mn  = rmsnorm(x, post_scale)                  (rmsnorm, fixed tree)
    //   h1  = round_bf16(f32(mn) + f32(h))            (add_bf16)
    //   xn  = rmsnorm(h1, ffw_scale)                  (rmsnorm, fixed tree)
    // h1 and xn are both emitted (residual + FFW input).
    virtual void attn_tail(int dev, const Buf &attn_f32, const Buf &post_scale, const Buf &h_bf16, const Buf &ffw_scale,
                           const Buf &h1_bf16, const Buf &xn_bf16, int64_t rows, int64_t D, float eps) = 0;

    // round_to_bf16 + rmsnorm fused (one launch per row, identical stage math).
    virtual void round_norm(int dev, const Buf &x_f32, const Buf &scale, const Buf &y_bf16, int64_t rows, int64_t D,
                            float eps) = 0;

    // One GEMV pass over row-concatenated weights with outputs split across up
    // to three destinations (bf16, unclipped; O2 == 0 or O1 == O2 == 0 for
    // fewer sections). Per-output accumulation identical to matmul()'s GEMV —
    // bitwise interchangeable with separate matmuls over row-offset views of
    // w. Decode-sized (T small); prefill keeps separate matmuls so the
    // tiled/DPAS paths stay in play.
    virtual void matmul_split(int dev, const Buf &x, const Buf &w, const Buf &y0, int64_t O0, const Buf &y1, int64_t O1,
                              const Buf &y2, int64_t O2, int64_t T, int64_t D) = 0;

    // copy_d2d ordered AFTER everything currently submitted on src's device
    // queue (cross-queue event dependency, no host sync). src/dst on different
    // devices; same-device callers should use plain copy_d2d.
    virtual void copy_d2d_after(const Buf &src, const Buf &dst, int64_t n) = 0;

    // Batched expert GEMV over one selection record (decode T==1): for slot k
    // in [0,K), expert e = idx[k]; slots outside this card's slice [e_lo,
    // e_lo+Es) are SKIPPED (their y rows untouched). Owned slots compute
    // y[k*O + o] = f32 dot(x + k*x_stride_k, W + (e-e_lo)*stride_e + off_e +
    // o*D) with the IDENTICAL lane-strided subgroup accumulation matmul()'s
    // GEMV uses — bitwise interchangeable with the packed per-expert path.
    // x_stride_k = 0 shares one row across slots (gate/up); = EH walks the
    // per-slot geglu rows (down).
    virtual void moe_gemv_batch(int dev, const Buf &x_bf16, const Buf &w_bf16, const Buf &sel, int K, int64_t e_lo,
                                int64_t Es, int64_t stride_e, int64_t off_e, int64_t x_stride_k, const Buf &y_f32,
                                int64_t D, int64_t O) = 0;

    // Fused combine: acc_f64[d] = sum over OWNED slots k (ascending — idx is
    // ascending, matching the packed path's ascending-e scatter launches) of
    // wk[k] * (f64(z[k*D+d]) * pes[idx[k]]), the identical per-element f64 fma
    // chain scatter_fma_f64 produces over a zero-filled acc. Writes every d
    // (unowned-only rows get 0), so no fill_f64 is needed.
    virtual void moe_combine_f64(int dev, const Buf &z_f32, const Buf &sel, const Buf &pes_f64, int K, int64_t e_lo,
                                 int64_t Es, const Buf &acc_f64, int64_t D) = 0;

    // GeGLU over a fused [K, 2*EH] gate|up buffer (one moe_gemv_batch with
    // O = 2*EH computes both halves in a single launch — the [E, 2EH, D]
    // expert layout stores gate rows then up rows contiguously):
    // gb[k*EH + j] = round_bf16(gelu_tanh_f32(y[k*2EH + j]) * y[k*2EH + EH + j])
    // — element-for-element the geglu_f32 math on split buffers.
    virtual void geglu_moe(int dev, const Buf &y_f32, const Buf &gb_bf16, int K, int64_t EH) = 0;
    virtual void swiglu_moe(int dev, const Buf &y_f32, const Buf &gb_bf16, int K,
                            int64_t EH) = 0;

    // Qwen MoE accumulation. Expert down projections arrive as raw f32 GEMM
    // accumulators but materialize to bf16 before routing weights are applied;
    // routing weights also materialize to bf16. Contributions are accumulated
    // in f32 and rounded once after the device-pair reduction.
    virtual void qwen_moe_scatter_f32(
        int dev, const Buf &src_f32, const Buf &idx_i32,
        const Buf &wk_f64, const Buf &dst_f32, int64_t M, int64_t D) = 0;
    // Decode form over one device-side selection record. Only experts in the
    // local [e_lo,e_lo+Es) shard contribute to dst_f32[D].
    virtual void qwen_moe_combine_f32(
        int dev, const Buf &src_f32, const Buf &sel, int K, int64_t e_lo,
        int64_t Es, const Buf &dst_f32, int64_t D) = 0;

    // ---- Qwen gated DeltaNet -------------------------------------------------
    // Depthwise causal conv over projected q|k|v rows followed by SiLU. `state`
    // holds the K-1 raw projected rows per channel and is updated in-order after
    // the output kernel, so chunked calls are exactly continuous.
    virtual void gdn_conv_silu(int dev, const Buf &raw_bf16, const Buf &weight_f32,
                               const Buf &state_bf16, const Buf &out_bf16,
                               int64_t T, int64_t channels, int kernel) = 0;
    // Recurrent delta-rule scan. qkv layout is q[nkh,dk] | k[nkh,dk] |
    // v[nvh,dv]. State is persistent f32 [nvh,dk,dv]; output is gated,
    // per-head RMS-normalized bf16 [T,nvh,dv].
    virtual void gdn_recurrent(int dev, const Buf &qkv_bf16, const Buf &z_bf16,
                               const Buf &beta_bf16, const Buf &a_bf16,
                               const Buf &A_log_f32, const Buf &dt_bias_f32,
                               const Buf &norm_f32, const Buf &state_f32,
                               const Buf &out_bf16, int64_t T, int nkh, int nvh,
                               int dk, int dv, float eps) = 0;

    // Fused MoE tail for a T==1 row (one work-group, stages barrier-separated,
    // same source expressions and reduction shapes as the standalone kernels):
    //   m   = round_bf16(f32(acc_f64[d]))               (round_f64_to_bf16)
    //   mn  = rmsnorm(m, post_scale)                    (rmsnorm, fixed tree)
    //   x   = round_bf16(f32(xn[d]) + f32(mn[d]))       (add_bf16)
    //   xn  = rmsnorm(x, ffw_scale)                     (rmsnorm, fixed tree)
    // Would replace 4 host-sequenced launches per card per MoE layer with 1,
    // and gates bitwise in ISOLATION (gpu_tests moe_tail, D=2816 hostile) —
    // but on real 26B decode its rms reduction lands 1 f32 ulp off the
    // standalone kernels' on rare rows (~1/2816 elements flip one bf16 step;
    // bisected 2026-07-13, unexplained — suspect device-codegen divergence of
    // the same-source reduction across kernels). OPT-IN via
    // ORACLE_GPU_MOE_FUSED_TAIL until the ulp is explained; the default fused
    // path keeps the four standalone kernels and stays bitwise vs packed.
    virtual void moe_tail(int dev, const Buf &acc_f64, const Buf &post_scale, const Buf &ffw_scale, const Buf &xn_bf16,
                          int64_t D, float eps) = 0;
    virtual void round_f64_to_bf16(int dev, const Buf &f64_in, const Buf &bf16_out, int64_t n) = 0;
    // f64 flavor of the pairwise all-reduce (same copy-pull + local-add rule).
    virtual void allreduce_pair_f64(const Buf &src0, const Buf &src1, const Buf &dst0, const Buf &dst1, int64_t n) = 0;

    // Deterministic top-2 over an f32 buffer [n]: best value/index with
    // first-max (lowest index) tie semantics, plus the runner-up VALUE (for
    // greedy tie margins). (value, -index) ordering is a total order, so the
    // reduction is order-independent — deterministic under any tree shape.
    virtual void top2_f32(int dev, const Buf &x, int64_t n, float *v1, int64_t *i1, float *v2) = 0;

    // Row-wise greedy argmax for speculative decoding: for each of `rows` f32
    // rows of x (length n, row stride n) writes one u64 key to out[row] whose
    // high word orders like the row's maximum value and whose low word is the
    // complement of its FIRST (lowest) index -- argmax_key_index() decodes it.
    // The answer a host `>` scan gives: -0.0 ties +0.0 and NaN never wins.
    // Enqueue only and allocation-free: the caller reserves `out` (8 B/row)
    // before the allocation seal and reads it back with download().
    virtual void argmax_rows_f32(int dev, const Buf &x, int64_t rows, int64_t n, const Buf &out) = 0;

    // ---- vision tower ops (twin semantics, src/vision.cpp) ----

    // Factorized posemb: x[t] = round_bf16(f32(x[t]) + (f32(pe_x[px]) +
    // f32(pe_y[py]))) — pe stored [2, S, d] (HF); (-1,-1) rows untouched.
    // pos is an i32 device buffer [slots, 2].
    virtual void posemb_add(int dev, const Buf &x, const Buf &pe, const Buf &pos, int64_t slots, int64_t d,
                            int64_t S) = 0;

    // Partial-range rope: rotates pairs (offset+i, offset+i+H_part/2) for
    // i < angles, table [T, 2, angles] f32 (per-slot rows; pos0 indexes them).
    virtual void rope_part(int dev, const Buf &qk, int64_t T, int n, int H, int offset, int H_part, const Buf &table,
                           int angles, int64_t pos0) = 0;

    // NaViT bool-ADD mask attention over all slots (no causality, no scaling):
    // score = f32acc(q.k) + (valid[t] && valid[s] ? 1.0f : 0.0f), f32 softmax,
    // bf16 probs, f32 FMA aggregation. valid is a u8 device buffer [slots].
    virtual void vision_attention(int dev, const Buf &q, const Buf &k, const Buf &v, const Buf &out, int64_t slots,
                                  int n, int H, const Buf &valid) = 0;

    // Qwen vision attention over one packed image/frame segment. Unlike the
    // inherited Gemma NaViT surface this is unmasked, block-local, and applies
    // head_dim^-1/2 to the f32 dot before softmax. Probabilities materialize
    // to bf16 before the V aggregation, matching torch's eager attention.
    virtual void qwen_vision_attention(int dev, const Buf &q, const Buf &k,
                                       const Buf &v, const Buf &out,
                                       int64_t tokens, int heads, int head_dim,
                                       float scale) = 0;

    // Position-based k x k average pooling into f32 (ascending-slot fmaf order,
    // matching the twin): pooled[flat(t), :] += x[t, :] / k^2 where flat uses
    // floordiv on (x, y) positions; out-of-range slots are dropped.
    virtual void vision_pool(int dev, const Buf &x, const Buf &pos, int64_t slots, int64_t d, int64_t out_len,
                             int64_t kk, int64_t kcols, const Buf &pooled_f32) = 0;

    // Exit epilogue: v = pooled_f32 * sqrt_d; if standardize: v = (v-bias)*scale
    // (f32 chain, twin policy); out = round_bf16(v). bias/scale f32 or null.
    virtual void vision_exit(int dev, const Buf &pooled_f32, const Buf &bias, const Buf &scale, const Buf &out,
                             int64_t n, float sqrt_d) = 0;

    // torch nn.LayerNorm with f32 opmath (biased var, unfused mul-add), bf16
    // in/out; w/b f32 (b may be null). The 12B unified embedder + audio SSCP.
    virtual void layernorm_f32(int dev, const Buf &x, const Buf &w, const Buf &b, const Buf &y, int64_t rows,
                               int64_t dim, float eps) = 0;

    // y_bf16[t, o] = round_bf16(yacc_f32[t, o] + bias_f32[o]) — the fused
    // addmm epilogue (bias joins the raw f32 accumulator, one round).
    virtual void bias_round(int dev, const Buf &yacc_f32, const Buf &bias, const Buf &y, int64_t T, int64_t O) = 0;

    // Text-attention bidirectional image-block overlay (sliding layers of
    // bidirectional_vision models): query t with block_id[t] > 0 additionally
    // attends FORWARD keys of the same block within the two-sided window.
    // block_id is an i32 device buffer [S] (0 = text). Prefill-only (S0 == 0).
    virtual void attention_blocks(int dev, const Buf &q, const Buf &k, const Buf &v, const Buf &out, int64_t T,
                                  int64_t S, int n, int kh, int H, int64_t window, const Buf &block_id) = 0;

    // ---- f32 flavors for the FP32 vision tower (irun-style bf16->f32
    // upconvert; matches the JAX deployment's f32-pinned multimodal params —
    // kills the bf16-tower chaos class on 31B/26B). All buffers f32. ----
    virtual void matmul_f32io(int dev, const Buf &x, const Buf &w, const Buf &y, int64_t T, int64_t D, int64_t O,
                              const Clip *clip = nullptr) = 0;
    virtual void rmsnorm_f32io(int dev, const Buf &x, const Buf &scale, const Buf &y, int64_t rows, int64_t dim,
                               float eps) = 0;
    virtual void geglu_f32io(int dev, const Buf &gate, const Buf &up, int64_t n) = 0;
    virtual void add_f32io(int dev, const Buf &a, const Buf &b, const Buf &out, int64_t n) = 0;
    virtual void rope_part_f32(int dev, const Buf &qk, int64_t T, int n, int H, int offset, int H_part,
                               const Buf &table, int angles, int64_t pos0) = 0;
    virtual void posemb_add_f32(int dev, const Buf &x, const Buf &pe_f32, const Buf &pos, int64_t slots, int64_t d,
                                int64_t S) = 0;
    virtual void vision_attention_f32(int dev, const Buf &q, const Buf &k, const Buf &v, const Buf &out, int64_t slots,
                                      int n, int H, const Buf &valid) = 0;
    virtual void vision_pool_f32in(int dev, const Buf &x_f32, const Buf &pos, int64_t slots, int64_t d, int64_t out_len,
                                   int64_t kk, int64_t kcols, const Buf &pooled_f32) = 0;

    // ---- audio conformer ops (twin semantics, src/audio.cpp b16 branches) ----
    // x = round_bf16(clamp(f32(x), -gc, gc)) — the reference gradient clip.
    virtual void clamp_bf16(int dev, const Buf &x, int64_t n, float gc) = 0;
    // x = round_bf16(f32(jswish(f32(x)))), jswish = x*sigmoid, jax sigmoid.
    virtual void silu_bf16(int dev, const Buf &x, int64_t n) = 0;
    // out[t,j] = round_bf16(f32(in[t,j]) * f32(jsigmoid(f32(in[t,d+j])))), GLU.
    virtual void glu_bf16(int dev, const Buf &in2d, const Buf &out, int64_t T, int64_t d) = 0;
    // Causal depthwise conv k: out[t,c] = round_bf16(f32 fmaf over j of
    // g[t-(K-1)+j, c] * dw[c*K+j]); dw f32.
    virtual void dwconv_bf16(int dev, const Buf &g, const Buf &dw_f32, const Buf &out, int64_t T, int64_t d, int K) = 0;
    // h = round_bf16(f32(h) + f32(y) * alpha) — weighted residual.
    virtual void axpy_bf16(int dev, const Buf &h, const Buf &y, float alpha, int64_t n) = 0;
    // Chunked local attention with XL relative-position bias:
    //   lg = f32acc(q*qs . k*ks) + f32acc(q*qs . rk[t-s]); cap*tanh(lg/cap);
    //   f32 softmax over s in [t-PAST, t]; bf16 probs; f32 FMA agg -> bf16.
    // qs f32 [H] (per-dim query scales), ks scalar, rk f32 [PAST+1, d].
    virtual void audio_attention(int dev, const Buf &q, const Buf &k, const Buf &v, const Buf &rk_f32,
                                 const Buf &qs_f32, float ks, const Buf &out, int64_t T, int64_t d, int N, int H,
                                 int64_t PAST, float cap) = 0;

    // 12B unified-vision posemb: pe stored [S, 2, d] (JAX layout); torch sums
    // the (x, y) pair FIRST (bf16-out reduction), then adds:
    //   pos = round_bf16(f32(pe[px,0,:]) + f32(pe[py,1,:]))
    //   x   = round_bf16(f32(x) + f32(pos));   (-1,-1) rows untouched.
    virtual void posemb_unified(int dev, const Buf &x, const Buf &pe, const Buf &pos, int64_t slots, int64_t d) = 0;
};

} // namespace gpu
} // namespace oracle
