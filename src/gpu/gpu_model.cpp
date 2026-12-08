#include "gpu/gpu_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace oracle
{
namespace gpu
{
namespace
{

constexpr int64_t kB16 = 2;

// Prefill/decode phase attribution by SUBTRACTION: `ORACLE_GPU_PROBE` names
// phases to skip, and the cost of a phase is (full run) - (run without it).
// Skipping leaves the phase's outputs stale, so probe runs produce garbage
// logits by construction -- this is a measurement lever, never a serving mode.
// Timing the phases in place instead would need a sync_all() per phase, which
// serializes the two devices that the layer loop deliberately overlaps.
struct Probe
{
    bool any = false;
    bool gdn_scan = false;   // the recurrent Gated DeltaNet scan
    bool gdn_conv = false;   // causal conv1d + silu ahead of the scan
    bool gdn_mm = false;     // GDN input/output projections
    bool attn_core = false;  // full-attention score/softmax/PV
    bool attn_mm = false;    // Q/K/V/O projections of the full-attn layers
    bool mlp = false;        // dense FFN (or MoE experts on a MoE checkpoint)
    bool reduce = false;     // cross-card reduction + bf16 rounding
};

Probe parse_probe()
{
    Probe p;
    const char *e = std::getenv("ORACLE_GPU_PROBE");
    if (!e || !*e)
    {
        return p;
    }
    const std::string spec(e);
    auto has = [&spec](const char *name) {
        size_t at = 0;
        const size_t n = std::strlen(name);
        while ((at = spec.find(name, at)) != std::string::npos)
        {
            const bool left = at == 0 || spec[at - 1] == ',';
            const bool right =
                at + n == spec.size() || spec[at + n] == ',';
            if (left && right)
            {
                return true;
            }
            at += n;
        }
        return false;
    };
    p.gdn_scan = has("skip_gdn_scan");
    p.gdn_conv = has("skip_gdn_conv");
    p.gdn_mm = has("skip_gdn_mm");
    p.attn_core = has("skip_attn_core");
    p.attn_mm = has("skip_attn_mm");
    p.mlp = has("skip_mlp");
    p.reduce = has("skip_reduce");
    if (has("skip_gdn"))
    {
        p.gdn_scan = p.gdn_conv = p.gdn_mm = true;
    }
    if (has("skip_attn"))
    {
        p.attn_core = p.attn_mm = true;
    }
    p.any = p.gdn_scan || p.gdn_conv || p.gdn_mm || p.attn_core ||
            p.attn_mm || p.mlp || p.reduce;
    if (p.any)
    {
        std::fprintf(stderr,
                     "[gpu] ORACLE_GPU_PROBE=%s active -- OUTPUT IS GARBAGE, "
                     "timing only\n",
                     spec.c_str());
    }
    return p;
}

const Probe &probe()
{
    static const Probe p = parse_probe();
    return p;
}

bool dnnl_decode_enabled()
{
#if defined(ORACLE_GPU_DNNL) && ORACLE_GPU_DNNL
    static const bool enabled =
        std::getenv("ORACLE_GPU_NO_DNNL") == nullptr &&
        std::getenv("ORACLE_GPU_NO_DNNL_DECODE") == nullptr;
    return enabled;
#else
    return false;
#endif
}

bool contiguous_decode_mm(int64_t width)
{
    static const bool on =
        std::getenv("ORACLE_GPU_NO_CONTIGUOUS_DECODE_MM") == nullptr;
    static const bool force =
        std::getenv("ORACLE_GPU_CONTIGUOUS_DECODE_MM") != nullptr;
    // oneDNN repays its fixed primitive/launch overhead at the 9B/27B decode
    // widths. The hand split-GEMV remains 1-2% faster end to end at H=1024/2048.
    return dnnl_decode_enabled() && on && (width >= 4096 || force);
}

int dnnl_split_decode_mask()
{
    // Forensic iRun-style projection layout. Bits select:
    //   1: Q|gate as one contiguous oneDNN matmul
    //   2: GDN beta/alpha as two oneDNN matmuls
    //   4: MLP gate/up as two oneDNN matmuls
    // ORACLE_GPU_DNNL_SPLIT keeps the original all-on shorthand.
    static const int mask = [] {
        if (const char *e = std::getenv("ORACLE_GPU_DNNL_SPLIT_MASK"))
        {
            return std::atoi(e) & 7;
        }
        return std::getenv("ORACLE_GPU_DNNL_SPLIT") ? 7 : -1;
    }();
    return mask;
}

bool dnnl_q_gate_decode_mm(int64_t)
{
    const int mask = dnnl_split_decode_mask();
    return dnnl_decode_enabled() && mask >= 0 && (mask & 1) != 0;
}

bool dnnl_gdn_decode_mm(int64_t width)
{
    const int mask = dnnl_split_decode_mask();
    return dnnl_decode_enabled() &&
           (mask >= 0 ? (mask & 2) != 0 : width >= 4096);
}

bool dnnl_mlp_decode_mm(int64_t)
{
    const int mask = dnnl_split_decode_mask();
    return dnnl_decode_enabled() && mask >= 0 && (mask & 4) != 0;
}

int64_t div_exact(int64_t a, int64_t b, const char *what)
{
    if (b < 1 || a % b)
    {
        throw std::runtime_error(std::string("gpu: ") + what +
                                 " is not divisible by GPU count");
    }
    return a / b;
}

float bf16_value(uint16_t b)
{
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

float round_bf16(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    // Round-to-nearest-even, matching SYCL's bfloat16 conversion.
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

float tensor_value(const TensorView &t, int64_t i)
{
    if (t.dtype == DType::BF16)
    {
        return bf16_value(t.bf16()[i]);
    }
    if (t.dtype == DType::F32)
    {
        return t.f32()[i];
    }
    throw std::runtime_error("gpu upload: tensor " + t.name +
                             " must be BF16 or F32");
}

void require_bf16(const TensorView &t)
{
    if (t.dtype != DType::BF16)
    {
        throw std::runtime_error("gpu matrix upload: expected BF16 tensor " +
                                 t.name);
    }
}

void quant_q8_rows(const uint16_t *src, int64_t rows, int64_t width,
                   int8_t *quants, uint16_t *scales)
{
    if (width % 32)
    {
        throw std::runtime_error("q8 matrix width must be divisible by 32");
    }
    const int64_t blocks = width / 32;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; ++r)
    {
        for (int64_t b = 0; b < blocks; ++b)
        {
            float x[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i)
            {
                x[i] = bf16_value(src[r * width + b * 32 + i]);
                amax = std::max(amax, std::fabs(x[i]));
            }
            const float d = amax / 127.0f;
            const float id = d == 0.0f ? 0.0f : 1.0f / d;
            scales[r * blocks + b] = f32_to_f16_rne(d);
            for (int i = 0; i < 32; ++i)
            {
                quants[r * width + b * 32 + i] =
                    static_cast<int8_t>(std::round(x[i] * id));
            }
        }
    }
}

} // namespace

GpuModel::GpuModel(const Config &cfg, const Weights &weights, Backend &backend,
                   int64_t max_seq, int64_t chunk_size, bool q8,
                   bool enable_mtp, bool load_vision)
    : cfg_(cfg), be_(backend), weights_(weights), g_(backend.gpus()),
      max_seq_(max_seq), chunk_(std::min<int64_t>(max_seq, chunk_size)),
      q8_(q8), mtp_enabled_(enable_mtp)
{
    if (g_ != 1 && g_ != 2)
    {
        throw std::runtime_error("gpu: only one or two devices are supported");
    }
    if (max_seq_ < 1 || chunk_ < 1)
    {
        throw std::runtime_error("gpu: max_seq and chunk must be positive");
    }
    if (mtp_enabled_ && !weights_.mtp.present)
    {
        throw std::runtime_error(
            "gpu: MTP requested but checkpoint has no mtp.* weights");
    }
    cfg_.warn_if_context_exceeded(max_seq_);
    div_exact(cfg_.vocab_size, g_, "vocab_size");
    div_exact(cfg_.num_heads, g_, "num_attention_heads");
    div_exact(cfg_.num_kv_heads, g_, "num_key_value_heads");
    div_exact(cfg_.linear_num_key_heads, g_, "linear_num_key_heads");
    div_exact(cfg_.linear_num_value_heads, g_, "linear_num_value_heads");
    if (cfg_.is_moe)
    {
        div_exact(cfg_.num_experts, g_, "num_experts");
        div_exact(cfg_.shared_expert_hidden, g_,
                  "shared_expert_intermediate_size");
    }
    else
    {
        div_exact(cfg_.intermediate_size, g_, "intermediate_size");
    }

    // Qwen's dense shapes prefer the unblocked decoder in the inherited
    // backend; oneDNN remains enabled for T>=8 when --flash-prefill is set.
    be_.set_gemv_block(false);
    be_.set_esimd_attn(false);
    be_.set_mmvq(q8_);
    // Spec verification materializes at most 32 drafts plus the pending lead.
    // Reserve those device logits up front so all verified rows share one
    // weight pass through the vocab head.
    logits_rows_ = mtp_enabled_ ? std::min<int64_t>(chunk_, 33) : 1;

    upload_all();
    if (mtp_enabled_)
    {
        upload_mtp();
    }
    if (load_vision)
    {
        vision_ =
            std::make_unique<VisionModel>(cfg_, weights_.vision, be_);
    }
    allocate_caches();
    allocate_scratch();
    dynamic_rope_host_.resize(
        static_cast<size_t>(chunk_ * 2LL * (cfg_.rotary_dim() / 2)));
    reset_cache();
}

GpuModel::~GpuModel()
{
    be_.sync_all();
}

GpuModel::Mat GpuModel::upload_host_matrix(int dev, const uint16_t *data,
                                            int64_t rows, int64_t width)
{
    Mat out;
    if (!q8_)
    {
        out.bf16 = be_.alloc(dev, rows * width * kB16);
        be_.upload(out.bf16, data, rows * width * kB16);
        return out;
    }
    if (width % 32)
    {
        throw std::runtime_error("q8 upload: contraction width is not /32");
    }
    std::vector<int8_t> qs(static_cast<size_t>(rows * width));
    std::vector<uint16_t> ds(static_cast<size_t>(rows * (width / 32)));
    quant_q8_rows(data, rows, width, qs.data(), ds.data());
    out.q8.qs = be_.alloc(dev, rows * width);
    out.q8.d = be_.alloc(dev, rows * (width / 32) * 2);
    be_.upload(out.q8.qs, qs.data(), rows * width);
    be_.upload(out.q8.d, ds.data(), rows * (width / 32) * 2);
    return out;
}

GpuModel::Mat GpuModel::upload_rows(int dev, const TensorView &t, int64_t row0,
                                    int64_t rows, int64_t row_width)
{
    require_bf16(t);
    return upload_host_matrix(dev, t.bf16() + row0 * row_width, rows, row_width);
}

GpuModel::Mat GpuModel::upload_cols(int dev, const TensorView &t, int64_t rows,
                                    int64_t row_width, int64_t col0,
                                    int64_t cols)
{
    require_bf16(t);
    std::vector<uint16_t> packed(static_cast<size_t>(rows * cols));
    for (int64_t r = 0; r < rows; ++r)
    {
        std::memcpy(packed.data() + r * cols,
                    t.bf16() + r * row_width + col0,
                    static_cast<size_t>(cols) * sizeof(uint16_t));
    }
    return upload_host_matrix(dev, packed.data(), rows, cols);
}

Buf GpuModel::upload_vector_f32(int dev, const TensorView &t, int64_t start,
                                int64_t n, bool add_one, float multiplier)
{
    std::vector<float> values(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
    {
        float v = tensor_value(t, start + i);
        if (add_one)
        {
            v += 1.0f;
        }
        values[static_cast<size_t>(i)] = v * multiplier;
    }
    return upload_host_f32(dev, values);
}

Buf GpuModel::upload_host_f32(int dev, const std::vector<float> &values)
{
    Buf out = be_.alloc(dev, static_cast<int64_t>(values.size()) * 4);
    be_.upload(out, values.data(), static_cast<int64_t>(values.size()) * 4);
    return out;
}

void GpuModel::mm(int dev, const Buf &x, const Mat &w, int64_t row0,
                  const Buf &y, int64_t T, int64_t D, int64_t O, bool y_f32)
{
    if (w.q8)
    {
        be_.matmul_q8(dev, x, qview(w.q8, row0, D), y, T, D, O, y_f32);
    }
    else
    {
        be_.matmul(dev, x, view(w.bf16, row0 * D * kB16), y, T, D, O,
                   y_f32);
    }
}

void GpuModel::mm_split(int dev, const Buf &x, const Mat &w, const Buf &y0,
                        int64_t O0, const Buf &y1, int64_t O1, const Buf &y2,
                        int64_t O2, int64_t T, int64_t D)
{
    if (w.q8)
    {
        be_.matmul_split_q8(dev, x, w.q8, y0, O0, y1, O1, y2, O2, T, D);
    }
    else
    {
        be_.matmul_split(dev, x, w.bf16, y0, O0, y1, O1, y2, O2, T, D);
    }
}

void GpuModel::upload_all()
{
    const int64_t H = cfg_.hidden_size;
    const int64_t V = cfg_.vocab_size;
    const int64_t Vs = V / g_;
    const int64_t Nl = cfg_.num_heads / g_;
    const int64_t Kl = cfg_.num_kv_heads / g_;
    const int64_t D = cfg_.head_dim;
    const int64_t Il = cfg_.intermediate_size / g_;
    const int64_t nkl = cfg_.linear_num_key_heads / g_;
    const int64_t nvl = cfg_.linear_num_value_heads / g_;
    const int64_t dk = cfg_.linear_key_head_dim;
    const int64_t dv = cfg_.linear_value_head_dim;
    const int64_t Kdl = nkl * dk;
    const int64_t Vdl = nvl * dv;
    const int64_t Cl = 2 * Kdl + Vdl;

    embed_.resize(static_cast<size_t>(g_));
    head_.resize(static_cast<size_t>(g_));
    final_norm_.resize(static_cast<size_t>(g_));
    rope_.resize(static_cast<size_t>(g_));

    const int pairs = cfg_.rotary_dim() / 2;
    std::vector<float> rope_table(
        static_cast<size_t>(max_seq_ * 2LL * pairs));
    for (int64_t p = 0; p < max_seq_; ++p)
    {
        for (int j = 0; j < pairs; ++j)
        {
            // Qwen builds inv_freq/frequencies in f32 and casts the trig
            // table to the activation dtype before applying RoPE.
            const float exponent =
                -2.0f * static_cast<float>(j) /
                static_cast<float>(cfg_.rotary_dim());
            const float inv =
                1.0f / std::pow(static_cast<float>(cfg_.rope_theta),
                                -exponent);
            const float a = static_cast<float>(p) * inv;
            rope_table[static_cast<size_t>((p * 2) * pairs + j)] =
                round_bf16(std::sin(a));
            rope_table[static_cast<size_t>((p * 2 + 1) * pairs + j)] =
                round_bf16(std::cos(a));
        }
    }

    for (int d = 0; d < g_; ++d)
    {
        embed_[static_cast<size_t>(d)] =
            upload_rows(d, *weights_.embed, d * Vs, Vs, H);
        head_[static_cast<size_t>(d)] =
            weights_.lm_head
                ? upload_rows(d, *weights_.lm_head, d * Vs, Vs, H)
                : embed_[static_cast<size_t>(d)];
        final_norm_[static_cast<size_t>(d)] =
            upload_vector_f32(d, *weights_.final_norm, 0, H, true);
        rope_[static_cast<size_t>(d)] = upload_host_f32(d, rope_table);
    }

    layers_.resize(static_cast<size_t>(cfg_.num_layers));
    for (int li = 0; li < cfg_.num_layers; ++li)
    {
        const LayerWeights &src = weights_.layers[static_cast<size_t>(li)];
        LayerBufs &dst = layers_[static_cast<size_t>(li)];
        dst.linear = cfg_.linear_layer(li);
        for (int d = 0; d < g_; ++d)
        {
            dst.input_norm.push_back(
                upload_vector_f32(d, *src.input_norm, 0, H, true));
            dst.post_norm.push_back(
                upload_vector_f32(d, *src.post_attn_norm, 0, H, true));

            if (!dst.linear)
            {
                require_bf16(*src.wq);
                std::vector<uint16_t> qg(
                    static_cast<size_t>(2 * Nl * D * H));
                const int64_t h0 = d * Nl;
                for (int64_t h = 0; h < Nl; ++h)
                {
                    const int64_t global = h0 + h;
                    std::memcpy(qg.data() + h * D * H,
                                src.wq->bf16() + global * 2 * D * H,
                                static_cast<size_t>(D * H) * 2);
                    std::memcpy(qg.data() + (Nl * D + h * D) * H,
                                src.wq->bf16() +
                                    (global * 2 * D + D) * H,
                                static_cast<size_t>(D * H) * 2);
                }
                dst.q_gate.push_back(
                    upload_host_matrix(d, qg.data(), 2 * Nl * D, H));
                dst.k.push_back(
                    upload_rows(d, *src.wk, d * Kl * D, Kl * D, H));
                dst.v.push_back(
                    upload_rows(d, *src.wv, d * Kl * D, Kl * D, H));
                dst.o.push_back(upload_cols(d, *src.wo, H,
                                                cfg_.num_heads * D,
                                                d * Nl * D, Nl * D));
                dst.q_norm.push_back(
                    upload_vector_f32(d, *src.q_norm, 0, D, true));
                dst.k_norm.push_back(
                    upload_vector_f32(d, *src.k_norm, 0, D, true));
            }
            else
            {
                require_bf16(*src.gdn_qkv);
                require_bf16(*src.gdn_z);
                // One matrix: q | k | v | z. qkv and z share the input, so a
                // decode step issues one GEMV over one contiguous weight
                // stream instead of two -- worth ~5% of this block, the same
                // reason the dense MLP keeps gate and up in one matrix.
                std::vector<uint16_t> packed(
                    static_cast<size_t>((Cl + Vdl) * H));
                const int64_t full_kd = cfg_.gdn_key_dim();
                const int64_t full_vd = cfg_.gdn_value_dim();
                const int64_t q0 = d * Kdl;
                const int64_t v0 = d * Vdl;
                std::memcpy(packed.data(),
                            src.gdn_qkv->bf16() + q0 * H,
                            static_cast<size_t>(Kdl * H) * 2);
                std::memcpy(packed.data() + Kdl * H,
                            src.gdn_qkv->bf16() + (full_kd + q0) * H,
                            static_cast<size_t>(Kdl * H) * 2);
                std::memcpy(packed.data() + 2 * Kdl * H,
                            src.gdn_qkv->bf16() +
                                (2 * full_kd + v0) * H,
                            static_cast<size_t>(Vdl * H) * 2);
                std::memcpy(packed.data() + Cl * H,
                            src.gdn_z->bf16() + v0 * H,
                            static_cast<size_t>(Vdl * H) * 2);
                dst.gdn_qkv.push_back(
                    upload_host_matrix(d, packed.data(), Cl + Vdl, H));

                require_bf16(*src.gdn_b);
                require_bf16(*src.gdn_a);
                std::vector<uint16_t> ba(
                    static_cast<size_t>(2 * nvl * H));
                std::memcpy(ba.data(),
                            src.gdn_b->bf16() + d * nvl * H,
                            static_cast<size_t>(nvl * H) * 2);
                std::memcpy(ba.data() + nvl * H,
                            src.gdn_a->bf16() + d * nvl * H,
                            static_cast<size_t>(nvl * H) * 2);
                dst.gdn_ba.push_back(
                    upload_host_matrix(d, ba.data(), 2 * nvl, H));
                dst.gdn_out.push_back(
                    upload_cols(d, *src.gdn_out, H, full_vd, v0, Vdl));

                std::vector<int64_t> rows;
                rows.reserve(static_cast<size_t>(Cl));
                for (int64_t r = 0; r < Kdl; ++r)
                {
                    rows.push_back(q0 + r);
                }
                for (int64_t r = 0; r < Kdl; ++r)
                {
                    rows.push_back(full_kd + q0 + r);
                }
                for (int64_t r = 0; r < Vdl; ++r)
                {
                    rows.push_back(2 * full_kd + v0 + r);
                }
                std::vector<float> conv(
                    static_cast<size_t>(Cl *
                                        cfg_.linear_conv_kernel_dim));
                for (int64_t r = 0; r < Cl; ++r)
                {
                    for (int k = 0; k < cfg_.linear_conv_kernel_dim; ++k)
                    {
                        conv[static_cast<size_t>(
                            r * cfg_.linear_conv_kernel_dim + k)] =
                            tensor_value(
                                *src.gdn_conv,
                                rows[static_cast<size_t>(r)] *
                                        cfg_.linear_conv_kernel_dim +
                                    k);
                    }
                }
                dst.gdn_conv_w.push_back(upload_host_f32(d, conv));
                dst.gdn_A_log.push_back(upload_vector_f32(
                    d, *src.gdn_A_log, d * nvl, nvl));
                dst.gdn_dt_bias.push_back(upload_vector_f32(
                    d, *src.gdn_dt_bias, d * nvl, nvl));
                dst.gdn_norm.push_back(
                    upload_vector_f32(d, *src.gdn_norm, 0, dv));
            }

            if (!cfg_.is_moe)
            {
                require_bf16(*src.gate);
                require_bf16(*src.up);
                std::vector<uint16_t> gu(
                    static_cast<size_t>(2 * Il * H));
                std::memcpy(gu.data(),
                            src.gate->bf16() + d * Il * H,
                            static_cast<size_t>(Il * H) * 2);
                std::memcpy(gu.data() + Il * H,
                            src.up->bf16() + d * Il * H,
                            static_cast<size_t>(Il * H) * 2);
                dst.gate_up.push_back(
                    upload_host_matrix(d, gu.data(), 2 * Il, H));
                dst.down.push_back(upload_cols(
                    d, *src.down, H, cfg_.intermediate_size, d * Il, Il));
                continue;
            }

            const int64_t E = cfg_.num_experts;
            const int64_t Es = E / g_;
            const int64_t I = cfg_.expert_hidden;
            const int64_t S = cfg_.shared_expert_hidden;
            const int64_t Sl = S / g_;
            const int64_t e0 = d * Es;
            dst.router.push_back(
                upload_rows(d, *src.router, 0, E, H));

            if (src.experts_gate_up)
            {
                dst.experts_gate_up.push_back(upload_rows(
                    d, *src.experts_gate_up, e0 * 2 * I, Es * 2 * I, H));
                dst.experts_down.push_back(upload_rows(
                    d, *src.experts_down, e0 * H, Es * H, I));
            }
            else
            {
                std::vector<uint16_t> gu(
                    static_cast<size_t>(Es * 2 * I * H));
                std::vector<uint16_t> dn(
                    static_cast<size_t>(Es * H * I));
                for (int64_t el = 0; el < Es; ++el)
                {
                    const int64_t e = e0 + el;
                    require_bf16(
                        *src.expert_gate[static_cast<size_t>(e)]);
                    require_bf16(
                        *src.expert_up[static_cast<size_t>(e)]);
                    require_bf16(
                        *src.expert_down[static_cast<size_t>(e)]);
                    std::memcpy(
                        gu.data() + el * 2 * I * H,
                        src.expert_gate[static_cast<size_t>(e)]->bf16(),
                        static_cast<size_t>(I * H) * 2);
                    std::memcpy(
                        gu.data() + (el * 2 * I + I) * H,
                        src.expert_up[static_cast<size_t>(e)]->bf16(),
                        static_cast<size_t>(I * H) * 2);
                    std::memcpy(
                        dn.data() + el * H * I,
                        src.expert_down[static_cast<size_t>(e)]->bf16(),
                        static_cast<size_t>(H * I) * 2);
                }
                dst.experts_gate_up.push_back(upload_host_matrix(
                    d, gu.data(), Es * 2 * I, H));
                dst.experts_down.push_back(upload_host_matrix(
                    d, dn.data(), Es * H, I));
            }

            require_bf16(*src.shared_gate);
            require_bf16(*src.shared_up);
            std::vector<uint16_t> shared_gu(
                static_cast<size_t>(2 * Sl * H));
            std::memcpy(shared_gu.data(),
                        src.shared_gate->bf16() + d * Sl * H,
                        static_cast<size_t>(Sl * H) * 2);
            std::memcpy(shared_gu.data() + Sl * H,
                        src.shared_up->bf16() + d * Sl * H,
                        static_cast<size_t>(Sl * H) * 2);
            dst.shared_gate_up.push_back(upload_host_matrix(
                d, shared_gu.data(), 2 * Sl, H));
            dst.shared_down.push_back(upload_cols(
                d, *src.shared_down, H, S, d * Sl, Sl));
            dst.shared_expert_gate.push_back(upload_rows(
                d, *src.shared_expert_gate, 0, 1, H));
        }
    }
}

void GpuModel::upload_mtp()
{
    const int64_t H = cfg_.hidden_size;
    const int64_t Nl = cfg_.num_heads / g_;
    const int64_t Kl = cfg_.num_kv_heads / g_;
    const int64_t D = cfg_.head_dim;
    const int64_t Il = cfg_.intermediate_size / g_;
    const MtpWeights &m = weights_.mtp;
    const LayerWeights &src = m.layer;

    mtp_layer_.linear = false;
    mtp_fc_.resize(static_cast<size_t>(g_));
    mtp_embed_norm_.resize(static_cast<size_t>(g_));
    mtp_hidden_norm_.resize(static_cast<size_t>(g_));
    mtp_final_norm_.resize(static_cast<size_t>(g_));

    for (int d = 0; d < g_; ++d)
    {
        // MTP's input projection consumes both replicated hidden halves and
        // emits a replicated residual stream, so it is intentionally
        // replicated rather than tensor-parallel.
        mtp_fc_[static_cast<size_t>(d)] =
            upload_rows(d, *m.fc, 0, H, 2 * H);
        mtp_embed_norm_[static_cast<size_t>(d)] =
            upload_vector_f32(d, *m.embed_norm, 0, H, true);
        mtp_hidden_norm_[static_cast<size_t>(d)] =
            upload_vector_f32(d, *m.hidden_norm, 0, H, true);
        mtp_final_norm_[static_cast<size_t>(d)] =
            upload_vector_f32(d, *m.final_norm, 0, H, true);

        mtp_layer_.input_norm.push_back(
            upload_vector_f32(d, *src.input_norm, 0, H, true));
        mtp_layer_.post_norm.push_back(
            upload_vector_f32(d, *src.post_attn_norm, 0, H, true));

        // q_proj is [head0.query, head0.gate, head1.query, ...]. Repack the
        // local heads as [all queries | all gates], matching the backbone's
        // fused decode projection.
        require_bf16(*src.wq);
        std::vector<uint16_t> qg(
            static_cast<size_t>(2 * Nl * D * H));
        const int64_t h0 = d * Nl;
        for (int64_t h = 0; h < Nl; ++h)
        {
            const int64_t global = h0 + h;
            std::memcpy(qg.data() + h * D * H,
                        src.wq->bf16() + global * 2 * D * H,
                        static_cast<size_t>(D * H) * 2);
            std::memcpy(qg.data() + (Nl * D + h * D) * H,
                        src.wq->bf16() +
                            (global * 2 * D + D) * H,
                        static_cast<size_t>(D * H) * 2);
        }
        mtp_layer_.q_gate.push_back(
            upload_host_matrix(d, qg.data(), 2 * Nl * D, H));
        mtp_layer_.k.push_back(
            upload_rows(d, *src.wk, d * Kl * D, Kl * D, H));
        mtp_layer_.v.push_back(
            upload_rows(d, *src.wv, d * Kl * D, Kl * D, H));
        mtp_layer_.o.push_back(
            upload_cols(d, *src.wo, H, cfg_.num_heads * D,
                        d * Nl * D, Nl * D));
        mtp_layer_.q_norm.push_back(
            upload_vector_f32(d, *src.q_norm, 0, D, true));
        mtp_layer_.k_norm.push_back(
            upload_vector_f32(d, *src.k_norm, 0, D, true));

        if (!cfg_.is_moe)
        {
            require_bf16(*src.gate);
            require_bf16(*src.up);
            std::vector<uint16_t> gu(
                static_cast<size_t>(2 * Il * H));
            std::memcpy(gu.data(),
                        src.gate->bf16() + d * Il * H,
                        static_cast<size_t>(Il * H) * 2);
            std::memcpy(gu.data() + Il * H,
                        src.up->bf16() + d * Il * H,
                        static_cast<size_t>(Il * H) * 2);
            mtp_layer_.gate_up.push_back(
                upload_host_matrix(d, gu.data(), 2 * Il, H));
            mtp_layer_.down.push_back(
                upload_cols(d, *src.down, H, cfg_.intermediate_size,
                            d * Il, Il));
            continue;
        }

        const int64_t E = cfg_.num_experts;
        const int64_t Es = E / g_;
        const int64_t I = cfg_.expert_hidden;
        const int64_t S = cfg_.shared_expert_hidden;
        const int64_t Sl = S / g_;
        const int64_t e0 = d * Es;
        mtp_layer_.router.push_back(
            upload_rows(d, *src.router, 0, E, H));

        if (src.experts_gate_up)
        {
            mtp_layer_.experts_gate_up.push_back(
                upload_rows(d, *src.experts_gate_up, e0 * 2 * I,
                            Es * 2 * I, H));
            mtp_layer_.experts_down.push_back(
                upload_rows(d, *src.experts_down, e0 * H, Es * H, I));
        }
        else
        {
            std::vector<uint16_t> gu(
                static_cast<size_t>(Es * 2 * I * H));
            std::vector<uint16_t> dn(
                static_cast<size_t>(Es * H * I));
            for (int64_t el = 0; el < Es; ++el)
            {
                const int64_t e = e0 + el;
                require_bf16(*src.expert_gate[static_cast<size_t>(e)]);
                require_bf16(*src.expert_up[static_cast<size_t>(e)]);
                require_bf16(*src.expert_down[static_cast<size_t>(e)]);
                std::memcpy(
                    gu.data() + el * 2 * I * H,
                    src.expert_gate[static_cast<size_t>(e)]->bf16(),
                    static_cast<size_t>(I * H) * 2);
                std::memcpy(
                    gu.data() + (el * 2 * I + I) * H,
                    src.expert_up[static_cast<size_t>(e)]->bf16(),
                    static_cast<size_t>(I * H) * 2);
                std::memcpy(
                    dn.data() + el * H * I,
                    src.expert_down[static_cast<size_t>(e)]->bf16(),
                    static_cast<size_t>(H * I) * 2);
            }
            mtp_layer_.experts_gate_up.push_back(
                upload_host_matrix(d, gu.data(), Es * 2 * I, H));
            mtp_layer_.experts_down.push_back(
                upload_host_matrix(d, dn.data(), Es * H, I));
        }

        require_bf16(*src.shared_gate);
        require_bf16(*src.shared_up);
        std::vector<uint16_t> shared_gu(
            static_cast<size_t>(2 * Sl * H));
        std::memcpy(shared_gu.data(),
                    src.shared_gate->bf16() + d * Sl * H,
                    static_cast<size_t>(Sl * H) * 2);
        std::memcpy(shared_gu.data() + Sl * H,
                    src.shared_up->bf16() + d * Sl * H,
                    static_cast<size_t>(Sl * H) * 2);
        mtp_layer_.shared_gate_up.push_back(
            upload_host_matrix(d, shared_gu.data(), 2 * Sl, H));
        mtp_layer_.shared_down.push_back(
            upload_cols(d, *src.shared_down, H, S, d * Sl, Sl));
        mtp_layer_.shared_expert_gate.push_back(
            upload_rows(d, *src.shared_expert_gate, 0, 1, H));
    }
}

void GpuModel::allocate_caches()
{
    const int64_t D = cfg_.head_dim;
    const int64_t Kl = cfg_.num_kv_heads / g_;
    const int64_t nkl = cfg_.linear_num_key_heads / g_;
    const int64_t nvl = cfg_.linear_num_value_heads / g_;
    const int64_t Kdl = nkl * cfg_.linear_key_head_dim;
    const int64_t Vdl = nvl * cfg_.linear_value_head_dim;
    const int64_t Cl = 2 * Kdl + Vdl;
    const int hist = cfg_.linear_conv_kernel_dim - 1;
    for (LayerBufs &l : layers_)
    {
        for (int d = 0; d < g_; ++d)
        {
            if (!l.linear)
            {
                l.k_cache.push_back(
                    be_.alloc(d, max_seq_ * Kl * D * kB16));
                l.v_cache.push_back(
                    be_.alloc(d, max_seq_ * Kl * D * kB16));
            }
            else
            {
                const int64_t conv_bytes =
                    static_cast<int64_t>(hist) * Cl * kB16;
                const int64_t state_bytes =
                    nvl * cfg_.linear_key_head_dim *
                    cfg_.linear_value_head_dim * 4LL;
                l.gdn_conv_state.push_back(be_.alloc(d, conv_bytes));
                l.gdn_state.push_back(be_.alloc(d, state_bytes));
                if (mtp_enabled_)
                {
                    // Recurrent-state snapshots back speculative verify's
                    // rollback (73.4 MiB per card on 27B). Plain serving
                    // never rolls back part of a prompt -- a diverging
                    // prefix re-prefills -- so it does not pay for them.
                    l.gdn_conv_snapshot.push_back(be_.alloc(d, conv_bytes));
                    l.gdn_state_snapshot.push_back(be_.alloc(d, state_bytes));
                    // Sized for the widest verify block (logits_rows_):
                    // 15.6 MiB per card on 27B.
                    l.gdn_verify_raw.push_back(
                        be_.alloc(d, logits_rows_ * Cl * kB16));
                    l.gdn_verify_beta.push_back(
                        be_.alloc(d, logits_rows_ * nvl * kB16));
                    l.gdn_verify_a.push_back(
                        be_.alloc(d, logits_rows_ * nvl * kB16));
                }
            }
        }
    }
    if (mtp_enabled_)
    {
        for (int d = 0; d < g_; ++d)
        {
            mtp_layer_.k_cache.push_back(
                be_.alloc(d, max_seq_ * Kl * D * kB16));
            mtp_layer_.v_cache.push_back(
                be_.alloc(d, max_seq_ * Kl * D * kB16));
        }
    }
}

void GpuModel::allocate_scratch()
{
    const int64_t H = cfg_.hidden_size;
    const int64_t NlD =
        (cfg_.num_heads / g_) * cfg_.head_dim;
    const int64_t KlD =
        (cfg_.num_kv_heads / g_) * cfg_.head_dim;
    const int64_t nkl = cfg_.linear_num_key_heads / g_;
    const int64_t nvl = cfg_.linear_num_value_heads / g_;
    const int64_t Kdl = nkl * cfg_.linear_key_head_dim;
    const int64_t Vdl = nvl * cfg_.linear_value_head_dim;
    const int64_t Cl = 2 * Kdl + Vdl;
    const int64_t Il = cfg_.intermediate_size / g_;
    const int64_t Vs = cfg_.vocab_size / g_;
    const int64_t E = cfg_.num_experts;
    const int64_t K = cfg_.top_k_experts;
    const int64_t I = cfg_.expert_hidden;
    const int64_t Sl =
        cfg_.is_moe ? cfg_.shared_expert_hidden / g_ : 0;
    const int64_t moe_rows =
        cfg_.is_moe
            ? std::max({chunk_, K,
                        static_cast<int64_t>(cfg_.num_experts / g_)})
            : 0;
    scratch_.resize(static_cast<size_t>(g_));
    argmax_host_.resize(static_cast<size_t>(g_ * logits_rows_));
    if (mtp_enabled_)
    {
        mtp_prev_backbone_.resize(static_cast<size_t>(g_));
        mtp_backbone_copy_.resize(static_cast<size_t>(g_));
        mtp_embed_.resize(static_cast<size_t>(g_));
        mtp_hidden_.resize(static_cast<size_t>(g_));
        mtp_concat_.resize(static_cast<size_t>(g_));
        mtp_chain_.resize(static_cast<size_t>(g_));
        mtp_target_hidden_.resize(static_cast<size_t>(g_));
    }
    for (int d = 0; d < g_; ++d)
    {
        Scratch &s = scratch_[static_cast<size_t>(d)];
        s.h = be_.alloc(d, chunk_ * H * kB16);
        s.xn = be_.alloc(d, chunk_ * H * kB16);
        s.tmp = be_.alloc(d, chunk_ * H * kB16);
        s.red_f32 = be_.alloc(d, chunk_ * H * 4);
        s.q = be_.alloc(d, chunk_ * NlD * kB16);
        s.gate = be_.alloc(d, chunk_ * NlD * kB16);
        if (!q8_)
        {
            s.q_gate_decode = be_.alloc(d, 2 * NlD * kB16);
        }
        s.k = be_.alloc(d, chunk_ * KlD * kB16);
        s.v = be_.alloc(d, chunk_ * KlD * kB16);
        s.attn = be_.alloc(d, chunk_ * NlD * kB16);
        s.gdn_raw = be_.alloc(d, chunk_ * Cl * kB16);
        s.gdn_conv = be_.alloc(d, chunk_ * Cl * kB16);
        s.gdn_z = be_.alloc(d, chunk_ * Vdl * kB16);
        s.gdn_qkvz = be_.alloc(d, (Cl + Vdl) * kB16);
        s.gdn_beta = be_.alloc(d, chunk_ * nvl * kB16);
        s.gdn_a = be_.alloc(d, chunk_ * nvl * kB16);
        s.gdn_out = be_.alloc(d, chunk_ * Vdl * kB16);
        if (!cfg_.is_moe)
        {
            s.ff_gate = be_.alloc(d, chunk_ * Il * kB16);
            s.ff_up = be_.alloc(d, chunk_ * Il * kB16);
            if (!q8_)
            {
                s.ff_gate_up_decode = be_.alloc(d, 2 * Il * kB16);
            }
        }
        else
        {
            s.moe_router_bf16 = be_.alloc(d, chunk_ * E * kB16);
            s.moe_router_f32 = be_.alloc(d, chunk_ * E * 4);
            s.moe_selection = be_.alloc(d, chunk_ * K * 16);
            s.moe_gather = be_.alloc(d, moe_rows * H * kB16);
            s.moe_gate_up_f32 = be_.alloc(d, moe_rows * 2 * I * 4);
            s.moe_act = be_.alloc(d, moe_rows * I * kB16);
            s.moe_down_f32 = be_.alloc(d, moe_rows * H * 4);
            s.moe_single_down_f32 =
                be_.alloc(d, (cfg_.num_experts / g_) * H * 4LL);
            s.moe_partial_f32 = be_.alloc(d, chunk_ * H * 4);
            s.moe_reduce_f32 = be_.alloc(d, chunk_ * H * 4);
            s.moe_sparse = be_.alloc(d, chunk_ * H * kB16);
            s.moe_indices = be_.alloc(d, chunk_ * K * 4);
            s.moe_weights = be_.alloc(d, chunk_ * K * 8);

            s.shared_gate = be_.alloc(d, chunk_ * Sl * kB16);
            s.shared_up = be_.alloc(d, chunk_ * Sl * kB16);
            s.shared_control = be_.alloc(d, chunk_ * kB16);
            s.shared_partial_f32 = be_.alloc(d, chunk_ * H * 4);
            s.shared_reduce_f32 = be_.alloc(d, chunk_ * H * 4);
            s.shared_out = be_.alloc(d, chunk_ * H * kB16);
        }
        s.dynamic_rope =
            be_.alloc(d, chunk_ * cfg_.rotary_dim() * 4);
        s.media_rows = be_.alloc(d, chunk_ * 4);
        if (vision_ && vision_->available())
        {
            const int64_t max_features =
                vision_->max_patches() / cfg_.vision.merge_unit();
            s.vision_features =
                be_.alloc(d, max_features * H * kB16);
        }
        s.logits = be_.alloc(d, logits_rows_ * Vs * 4);
        argmax_keys_.push_back(be_.alloc(d, logits_rows_ * 8));
        if (mtp_enabled_)
        {
            mtp_prev_backbone_[static_cast<size_t>(d)] =
                be_.alloc(d, H * kB16);
            mtp_backbone_copy_[static_cast<size_t>(d)] =
                be_.alloc(d, chunk_ * H * kB16);
            mtp_embed_[static_cast<size_t>(d)] =
                be_.alloc(d, chunk_ * H * kB16);
            mtp_hidden_[static_cast<size_t>(d)] =
                be_.alloc(d, chunk_ * H * kB16);
            mtp_concat_[static_cast<size_t>(d)] =
                be_.alloc(d, chunk_ * 2 * H * kB16);
            mtp_chain_[static_cast<size_t>(d)] =
                be_.alloc(d, H * kB16);
            mtp_target_hidden_[static_cast<size_t>(d)] =
                be_.alloc(d, logits_rows_ * H * kB16);
        }
    }
}

void GpuModel::reset_cache()
{
    const int64_t H = cfg_.hidden_size;
    for (LayerBufs &l : layers_)
    {
        if (!l.linear)
        {
            continue;
        }
        for (int d = 0; d < g_; ++d)
        {
            be_.zero(d, l.gdn_conv_state[static_cast<size_t>(d)],
                     l.gdn_conv_state[static_cast<size_t>(d)].bytes);
            be_.zero(d, l.gdn_state[static_cast<size_t>(d)],
                     l.gdn_state[static_cast<size_t>(d)].bytes);
        }
    }
    cache_len_ = 0;
    snapshot_len_ = -1;
    last_rows_ = 0;
    verify_rows_ = 0;
    position_delta_ = 0;
    mtp_cache_len_ = 0;
    if (mtp_enabled_)
    {
        for (int d = 0; d < g_; ++d)
        {
            be_.zero(d, mtp_prev_backbone_[static_cast<size_t>(d)],
                     H * kB16);
            be_.zero(d, mtp_chain_[static_cast<size_t>(d)], H * kB16);
        }
    }
}

void GpuModel::snapshot_state()
{
    if (!mtp_enabled_)
    {
        throw std::runtime_error(
            "gpu: recurrent-state snapshots are allocated only with MTP");
    }
    for (LayerBufs &l : layers_)
    {
        if (!l.linear)
        {
            continue;
        }
        for (int d = 0; d < g_; ++d)
        {
            be_.copy_d2d(l.gdn_conv_state[static_cast<size_t>(d)],
                         l.gdn_conv_snapshot[static_cast<size_t>(d)],
                         l.gdn_conv_state[static_cast<size_t>(d)].bytes);
            be_.copy_d2d(l.gdn_state[static_cast<size_t>(d)],
                         l.gdn_state_snapshot[static_cast<size_t>(d)],
                         l.gdn_state[static_cast<size_t>(d)].bytes);
        }
    }
    snapshot_len_ = cache_len_;
}

void GpuModel::restore_snapshot()
{
    if (snapshot_len_ < 0)
    {
        throw std::runtime_error("gpu: no recurrent-state snapshot");
    }
    for (LayerBufs &l : layers_)
    {
        if (!l.linear)
        {
            continue;
        }
        for (int d = 0; d < g_; ++d)
        {
            be_.copy_d2d(l.gdn_conv_snapshot[static_cast<size_t>(d)],
                         l.gdn_conv_state[static_cast<size_t>(d)],
                         l.gdn_conv_state[static_cast<size_t>(d)].bytes);
            be_.copy_d2d(l.gdn_state_snapshot[static_cast<size_t>(d)],
                         l.gdn_state[static_cast<size_t>(d)],
                         l.gdn_state[static_cast<size_t>(d)].bytes);
        }
    }
    cache_len_ = snapshot_len_;
    verify_rows_ = 0;
    // MTP rows past the restored head were speculative (drafts or a verify
    // block's commit-to-be); the next MTP prefill must start at the head.
    mtp_cache_len_ = std::min(mtp_cache_len_, cache_len_);
}

void GpuModel::set_cache_len(int64_t n)
{
    if (n == cache_len_)
    {
        return;
    }
    if (n == 0)
    {
        reset_cache();
        return;
    }
    if (n == snapshot_len_)
    {
        restore_snapshot();
        return;
    }
    throw std::runtime_error(
        "gpu: gated-DeltaNet cache rollback requires the saved snapshot");
}

void GpuModel::reduce_round_to_tmp(int64_t elements)
{
    if (probe().reduce)
    {
        return;  // stale s.tmp: timing probe only
    }
    if (g_ == 2)
    {
        // Fused reduce+round: same bytes out as reducing in f32 and rounding
        // on both cards, without the f32 round trip through device memory.
        // The hottest collective in the model -- twice per layer, every layer.
        be_.allreduce_round_pair(scratch_[0].red_f32, scratch_[1].red_f32,
                                 scratch_[0].tmp, scratch_[1].tmp, elements);
        return;
    }
    be_.round_to_bf16(0, scratch_[0].red_f32, scratch_[0].tmp, elements);
}

void GpuModel::moe_block(LayerBufs &layer, int64_t T)
{
    const int64_t H = cfg_.hidden_size;
    const int64_t E = cfg_.num_experts;
    const int64_t K = cfg_.top_k_experts;
    const int64_t I = cfg_.expert_hidden;
    const int64_t Sl = cfg_.shared_expert_hidden / g_;
    const int64_t Es = E / g_;
    // Router projection materializes in bf16; softmax/top-k/renormalization
    // then execute in f32. Device 0 selects once and broadcasts the compact
    // records to the second card.
    {
        Scratch &s = scratch_[0];
        mm(0, s.xn, layer.router[0], 0, s.moe_router_bf16, T, H, E);
        be_.widen_bf16(0, s.moe_router_bf16, s.moe_router_f32, T * E);
        be_.moe_select(0, s.moe_router_f32, s.moe_selection, T, E,
                       static_cast<int>(K));
        if (g_ == 2)
        {
            be_.copy_d2d_after(s.moe_selection,
                               scratch_[1].moe_selection, T * K * 16);
        }
    }

    if (T == 1)
    {
        // Decode: all selected experts on a card are one gate|up GEMV, one
        // activation kernel, one down GEMV, and one combine kernel.
        for (int d = 0; d < g_; ++d)
        {
            Scratch &s = scratch_[static_cast<size_t>(d)];
            const int64_t e0 = d * Es;
            const Mat &gu =
                layer.experts_gate_up[static_cast<size_t>(d)];
            const Mat &dn = layer.experts_down[static_cast<size_t>(d)];
            if (gu.q8)
            {
                be_.moe_gemv_batch_q8(
                    d, s.xn, gu.q8, s.moe_selection,
                    static_cast<int>(K), e0, Es, 2 * I * H, 0, 0,
                    s.moe_gate_up_f32, H, 2 * I);
            }
            else
            {
                be_.moe_gemv_batch(
                    d, s.xn, gu.bf16, s.moe_selection,
                    static_cast<int>(K), e0, Es, 2 * I * H, 0, 0,
                    s.moe_gate_up_f32, H, 2 * I);
            }
            be_.swiglu_moe(d, s.moe_gate_up_f32, s.moe_act,
                           static_cast<int>(K), I);
            if (dn.q8)
            {
                be_.moe_gemv_batch_q8(
                    d, s.moe_act, dn.q8, s.moe_selection,
                    static_cast<int>(K), e0, Es, H * I, 0, I,
                    s.moe_down_f32, I, H);
            }
            else
            {
                be_.moe_gemv_batch(
                    d, s.moe_act, dn.bf16, s.moe_selection,
                    static_cast<int>(K), e0, Es, H * I, 0, I,
                    s.moe_down_f32, I, H);
            }
            be_.qwen_moe_combine_f32(
                d, s.moe_down_f32, s.moe_selection,
                static_cast<int>(K), e0, Es, s.moe_partial_f32, H);
        }
    }
    else
    {
        // Prefill: group selected token rows by expert so each active expert
        // reuses its weights and reaches GEMM/oneDNN once its group is wide
        // enough. This wins decisively over a flat T*K batched GEMV on B70:
        // the latter rereads an expert matrix for every selected token.
        const int64_t work_rows = std::max<int64_t>(chunk_, K);
        std::vector<char> records(static_cast<size_t>(T * K * 16));
        be_.download(scratch_[0].moe_selection, records.data(), T * K * 16);
        std::vector<std::vector<int32_t>> rows(static_cast<size_t>(E));
        std::vector<std::vector<double>> weights(static_cast<size_t>(E));
        for (int64_t t = 0; t < T; ++t)
        {
            const char *record =
                records.data() + static_cast<size_t>(t * K * 16);
            for (int64_t k = 0; k < K; ++k)
            {
                double wk = 0.0;
                int32_t expert = -1;
                std::memcpy(&wk, record + k * 8, sizeof wk);
                std::memcpy(&expert, record + K * 8 + k * 4,
                            sizeof expert);
                rows[static_cast<size_t>(expert)].push_back(
                    static_cast<int32_t>(t));
                weights[static_cast<size_t>(expert)].push_back(wk);
            }
        }

        std::vector<int64_t> offsets(static_cast<size_t>(E), 0);
        std::vector<std::vector<int32_t>> packed_indices(
            static_cast<size_t>(g_));
        std::vector<std::vector<double>> packed_weights(
            static_cast<size_t>(g_));
        std::vector<std::vector<int32_t>> singleton_experts(
            static_cast<size_t>(g_));
        std::vector<int64_t> singleton_offset(static_cast<size_t>(E), -1);
        // Put singleton rows first on each card. They can share one fused
        // batched expert GEMV even though their expert ids differ.
        for (int64_t e = 0; e < E; ++e)
        {
            if (rows[static_cast<size_t>(e)].size() != 1)
            {
                continue;
            }
            const int d = static_cast<int>(e / Es);
            singleton_offset[static_cast<size_t>(e)] =
                static_cast<int64_t>(
                    singleton_experts[static_cast<size_t>(d)].size());
            singleton_experts[static_cast<size_t>(d)].push_back(
                static_cast<int32_t>(e));
            packed_indices[static_cast<size_t>(d)].push_back(
                rows[static_cast<size_t>(e)][0]);
            packed_weights[static_cast<size_t>(d)].push_back(
                weights[static_cast<size_t>(e)][0]);
        }
        for (int64_t e = 0; e < E; ++e)
        {
            if (rows[static_cast<size_t>(e)].size() <= 1)
            {
                continue;
            }
            const int d = static_cast<int>(e / Es);
            offsets[static_cast<size_t>(e)] =
                static_cast<int64_t>(
                    packed_indices[static_cast<size_t>(d)].size());
            packed_indices[static_cast<size_t>(d)].insert(
                packed_indices[static_cast<size_t>(d)].end(),
                rows[static_cast<size_t>(e)].begin(),
                rows[static_cast<size_t>(e)].end());
            packed_weights[static_cast<size_t>(d)].insert(
                packed_weights[static_cast<size_t>(d)].end(),
                weights[static_cast<size_t>(e)].begin(),
                weights[static_cast<size_t>(e)].end());
        }
        for (int d = 0; d < g_; ++d)
        {
            Scratch &s = scratch_[static_cast<size_t>(d)];
            be_.zero(d, s.moe_partial_f32, T * H * 4);
            if (!packed_indices[static_cast<size_t>(d)].empty())
            {
                be_.upload(
                    s.moe_indices,
                    packed_indices[static_cast<size_t>(d)].data(),
                    static_cast<int64_t>(
                        packed_indices[static_cast<size_t>(d)].size()) *
                        4);
                be_.upload(
                    s.moe_weights,
                    packed_weights[static_cast<size_t>(d)].data(),
                    static_cast<int64_t>(
                        packed_weights[static_cast<size_t>(d)].size()) *
                        8);
            }
        }

        for (int d = 0; d < g_; ++d)
        {
            const int64_t M = static_cast<int64_t>(
                singleton_experts[static_cast<size_t>(d)].size());
            if (!M)
            {
                continue;
            }
            Scratch &s = scratch_[static_cast<size_t>(d)];
            std::vector<char> synthetic(
                static_cast<size_t>(M * 16), 0);
            for (int64_t m = 0; m < M; ++m)
            {
                std::memcpy(
                    synthetic.data() + M * 8 + m * 4,
                    &singleton_experts[static_cast<size_t>(d)]
                                      [static_cast<size_t>(m)],
                    4);
            }
            be_.upload(s.moe_selection, synthetic.data(), M * 16);
            be_.gather_rows(d, s.xn, s.moe_indices, s.moe_gather,
                            M, H);
            const int64_t e0 = d * Es;
            const Mat &gu =
                layer.experts_gate_up[static_cast<size_t>(d)];
            const Mat &dn =
                layer.experts_down[static_cast<size_t>(d)];
            if (gu.q8)
            {
                be_.moe_gemv_batch_q8(
                    d, s.moe_gather, gu.q8, s.moe_selection,
                    static_cast<int>(M), e0, Es, 2 * I * H, 0, H,
                    s.moe_gate_up_f32, H, 2 * I);
            }
            else
            {
                be_.moe_gemv_batch(
                    d, s.moe_gather, gu.bf16, s.moe_selection,
                    static_cast<int>(M), e0, Es, 2 * I * H, 0, H,
                    s.moe_gate_up_f32, H, 2 * I);
            }
            be_.swiglu_moe(d, s.moe_gate_up_f32, s.moe_act,
                           static_cast<int>(M), I);
            if (dn.q8)
            {
                be_.moe_gemv_batch_q8(
                    d, s.moe_act, dn.q8, s.moe_selection,
                    static_cast<int>(M), e0, Es, H * I, 0, I,
                    s.moe_single_down_f32, I, H);
            }
            else
            {
                be_.moe_gemv_batch(
                    d, s.moe_act, dn.bf16, s.moe_selection,
                    static_cast<int>(M), e0, Es, H * I, 0, I,
                    s.moe_single_down_f32, I, H);
            }
        }

        for (int64_t e = 0; e < E; ++e)
        {
            const int64_t M =
                static_cast<int64_t>(rows[static_cast<size_t>(e)].size());
            if (!M)
            {
                continue;
            }
            const int d = static_cast<int>(e / Es);
            if (M == 1)
            {
                Scratch &s = scratch_[static_cast<size_t>(d)];
                const int64_t m =
                    singleton_offset[static_cast<size_t>(e)];
                be_.qwen_moe_scatter_f32(
                    d, view(s.moe_single_down_f32, m * H * 4),
                    view(s.moe_indices, m * 4),
                    view(s.moe_weights, m * 8), s.moe_partial_f32,
                    1, H);
                continue;
            }
            const int64_t el = e % Es;
            Scratch &s = scratch_[static_cast<size_t>(d)];
            const Buf idx =
                view(s.moe_indices, offsets[static_cast<size_t>(e)] * 4);
            const Buf wk =
                view(s.moe_weights, offsets[static_cast<size_t>(e)] * 8);
            const Buf gate = s.moe_gate_up_f32;
            const Buf up =
                view(s.moe_gate_up_f32, work_rows * I * 4);
            be_.gather_rows(d, s.xn, idx, s.moe_gather, M, H);
            mm(d, s.moe_gather,
               layer.experts_gate_up[static_cast<size_t>(d)],
               el * 2 * I, gate, M, H, I, true);
            mm(d, s.moe_gather,
               layer.experts_gate_up[static_cast<size_t>(d)],
               el * 2 * I + I, up, M, H, I, true);
            be_.swiglu_f32(d, gate, up, s.moe_act, M * I);
            mm(d, s.moe_act,
               layer.experts_down[static_cast<size_t>(d)], el * H,
               s.moe_down_f32, M, I, H, true);
            be_.qwen_moe_scatter_f32(
                d, s.moe_down_f32, idx, wk, s.moe_partial_f32, M, H);
        }
    }

    if (g_ == 2)
    {
        be_.allreduce_pair_f32(
            scratch_[0].moe_partial_f32,
            scratch_[1].moe_partial_f32,
            scratch_[0].moe_reduce_f32,
            scratch_[1].moe_reduce_f32, T * H);
    }
    for (int d = 0; d < g_; ++d)
    {
        Scratch &s = scratch_[static_cast<size_t>(d)];
        const Buf &sum =
            g_ == 2 ? s.moe_reduce_f32 : s.moe_partial_f32;
        be_.round_to_bf16(d, sum, s.moe_sparse, T * H);
    }

    // Shared expert is ordinary intermediate-parallel SwiGLU plus a scalar
    // sigmoid gate. Its H-wide down projection is reduced independently.
    for (int d = 0; d < g_; ++d)
    {
        Scratch &s = scratch_[static_cast<size_t>(d)];
        if (T == 1)
        {
            mm_split(
                d, s.xn,
                layer.shared_gate_up[static_cast<size_t>(d)],
                s.shared_gate, Sl, s.shared_up, Sl, Buf{}, 0, T, H);
        }
        else
        {
            mm(d, s.xn,
               layer.shared_gate_up[static_cast<size_t>(d)], 0,
               s.shared_gate, T, H, Sl);
            mm(d, s.xn,
               layer.shared_gate_up[static_cast<size_t>(d)], Sl,
               s.shared_up, T, H, Sl);
        }
        be_.swiglu(d, s.shared_gate, s.shared_up, T * Sl);
        mm(d, s.shared_gate,
           layer.shared_down[static_cast<size_t>(d)], 0,
           s.shared_partial_f32, T, Sl, H, true);
        mm(d, s.xn,
           layer.shared_expert_gate[static_cast<size_t>(d)], 0,
           s.shared_control, T, H, 1);
    }
    if (g_ == 2)
    {
        be_.allreduce_pair_f32(
            scratch_[0].shared_partial_f32,
            scratch_[1].shared_partial_f32,
            scratch_[0].shared_reduce_f32,
            scratch_[1].shared_reduce_f32, T * H);
    }
    for (int d = 0; d < g_; ++d)
    {
        Scratch &s = scratch_[static_cast<size_t>(d)];
        const Buf &sum =
            g_ == 2 ? s.shared_reduce_f32 : s.shared_partial_f32;
        be_.round_to_bf16(d, sum, s.shared_out, T * H);
        be_.sigmoid_mul(d, s.shared_out, s.shared_control, T, H, true);
        be_.add_bf16(d, s.moe_sparse, s.shared_out, s.tmp, T * H);
    }
}

const Buf &GpuModel::rope_for_chunk(int dev, int64_t T,
                                    const int64_t *positions3,
                                    int64_t &pos0)
{
    if (!positions3)
    {
        pos0 = cache_len_ + position_delta_;
        if (pos0 < 0 || pos0 + T > max_seq_)
        {
            throw std::runtime_error(
                "gpu: logical RoPE position exceeds the allocated table");
        }
        return rope_[static_cast<size_t>(dev)];
    }

    pos0 = 0;
    const int pairs = cfg_.rotary_dim() / 2;
    if (dev == 0)
    {
        for (int64_t t = 0; t < T; ++t)
        {
            float *row = dynamic_rope_host_.data() +
                         static_cast<size_t>(t * 2LL * pairs);
            for (int j = 0; j < pairs; ++j)
            {
                int axis = 0;
                if (j % 3 == 1 &&
                    j < cfg_.mrope_section[1] * 3)
                {
                    axis = 1;
                }
                else if (j % 3 == 2 &&
                         j < cfg_.mrope_section[2] * 3)
                {
                    axis = 2;
                }
                const float exponent =
                    -2.0f * static_cast<float>(j) /
                    static_cast<float>(cfg_.rotary_dim());
                const float inv =
                    1.0f /
                    std::pow(static_cast<float>(cfg_.rope_theta),
                             -exponent);
                const float angle =
                    static_cast<float>(positions3[t * 3 + axis]) *
                    inv;
                row[j] = round_bf16(std::sin(angle));
                row[pairs + j] = round_bf16(std::cos(angle));
            }
        }
    }
    Scratch &s = scratch_[static_cast<size_t>(dev)];
    be_.upload(s.dynamic_rope, dynamic_rope_host_.data(),
               T * 2LL * pairs * 4);
    return s.dynamic_rope;
}

void GpuModel::forward_core(const int32_t *ids, int64_t T,
                            const int64_t *positions3,
                            const int32_t *media_rows, bool verify)
{
    if (T < 1 || T > chunk_)
    {
        throw std::runtime_error("gpu: invalid forward chunk");
    }
    if (cache_len_ + T > max_seq_)
    {
        throw std::runtime_error("gpu: context exceeds max_seq");
    }
    // A verify block keeps its recurrent inputs for rollback_verify; any
    // other forward invalidates the capture.
    const bool capture = verify && mtp_enabled_ && T > 1 && T <= logits_rows_;
    verify_rows_ = capture ? T : 0;

    const int64_t H = cfg_.hidden_size;
    const int64_t Vs = cfg_.vocab_size / g_;
    std::vector<const Buf *> chunk_rope(static_cast<size_t>(g_));
    std::vector<int64_t> rope_pos0(static_cast<size_t>(g_));
    for (int d = 0; d < g_; ++d)
    {
        chunk_rope[static_cast<size_t>(d)] =
            &rope_for_chunk(d, T, positions3,
                            rope_pos0[static_cast<size_t>(d)]);
    }

    // Vocab-sharded gather. Qwen embeddings have no sqrt(hidden) scale.
    for (int d = 0; d < g_; ++d)
    {
        Scratch &s = scratch_[static_cast<size_t>(d)];
        if (embed_[static_cast<size_t>(d)].q8)
        {
            be_.embed_q8(d, ids, T, embed_[static_cast<size_t>(d)].q8,
                         g_ == 1 ? s.h : s.red_f32, H, 1.0,
                         d * Vs, Vs, g_ == 2);
        }
        else
        {
            be_.embed(d, ids, T, embed_[static_cast<size_t>(d)].bf16,
                      g_ == 1 ? s.h : s.red_f32, H, 1.0,
                      d * Vs, Vs, g_ == 2);
        }
    }
    if (g_ == 2)
    {
        be_.allreduce_round_pair(scratch_[0].red_f32, scratch_[1].red_f32,
                                 scratch_[0].h, scratch_[1].h, T * H);
    }
    if (media_rows)
    {
        for (int d = 0; d < g_; ++d)
        {
            Scratch &s = scratch_[static_cast<size_t>(d)];
            be_.upload(s.media_rows, media_rows, T * 4);
            be_.replace_rows_bf16(d, s.h, s.vision_features,
                                  s.media_rows, T, H);
        }
    }

    // Two-card prefill chunks run as two row microbatches through every
    // layer: each half's cross-card reduction (a copy-engine pull of its f32
    // partials) transfers while the other half computes, instead of stalling
    // both cards. Prefill numerics move like any change of chunk size (oneDNN
    // tiles half-height GEMMs differently; the SDPA core is row-invariant)
    // and score alike against the f64 oracle; verify blocks never split, so
    // MTP stays bitwise. ORACLE_GPU_MICROBATCH=0 is the A/B control.
    if (microbatch(T, verify))
    {
        // A takes the larger half, so B never needs scratch A did not grow.
        const int64_t rows0[2] = {0, T - T / 2};
        const int64_t rows[2] = {T - T / 2, T / 2};
        // From this depth a full-attention layer runs one attention core over
        // both halves: a half-height SDPA launch costs about a third more
        // per row (1024-row chunk), which outgrows the exchange it would hide.
        const bool whole_core = cache_len_ >= microbatch_attn_depth();
        for (size_t li = 0; li < layers_.size(); ++li)
        {
            LayerBufs &l = layers_[li];
            const bool staged = whole_core && !l.linear;
            for (int mb = 0; mb < 2; ++mb)
            {
                if (li > 0)
                {
                    reduce_end(mb, rows0[mb], rows[mb]);
                    add_residual(rows0[mb], rows[mb]);
                }
                mixer_rows(l, rows0[mb], rows[mb], false, false, chunk_rope,
                           rope_pos0, staged ? kAttnPre : kMixAll);
                if (!staged)
                {
                    reduce_begin(mb, rows0[mb], rows[mb]);
                }
            }
            if (staged)
            {
                mixer_rows(l, 0, T, false, false, chunk_rope, rope_pos0,
                           kAttnCore);
                for (int mb = 0; mb < 2; ++mb)
                {
                    mixer_rows(l, rows0[mb], rows[mb], false, false,
                               chunk_rope, rope_pos0, kAttnPost);
                    reduce_begin(mb, rows0[mb], rows[mb]);
                }
            }
            for (int mb = 0; mb < 2; ++mb)
            {
                reduce_end(mb, rows0[mb], rows[mb]);
                add_residual(rows0[mb], rows[mb]);
                post_norm_rows(l, rows0[mb], rows[mb]);
                mlp_rows(l, rows0[mb], rows[mb]);
                reduce_begin(mb, rows0[mb], rows[mb]);
            }
        }
        for (int mb = 0; mb < 2; ++mb)
        {
            reduce_end(mb, rows0[mb], rows[mb]);
            add_residual(rows0[mb], rows[mb]);
        }
        cache_len_ += T;
        last_rows_ = T;
        return;
    }

    for (LayerBufs &l : layers_)
    {
        mixer_rows(l, 0, T, verify, capture, chunk_rope, rope_pos0);
        reduce_round_to_tmp(T * H);
        for (int d = 0; d < g_; ++d)
        {
            Scratch &s = scratch_[static_cast<size_t>(d)];
            be_.add_bf16(d, s.h, s.tmp, s.h, T * H);
            be_.rmsnorm(d, s.h, l.post_norm[static_cast<size_t>(d)], s.xn,
                        T, H, static_cast<float>(cfg_.rms_norm_eps));
        }
        if (cfg_.is_moe)
        {
            if (!probe().mlp)
            {
                moe_block(l, T);
                for (int d = 0; d < g_; ++d)
                {
                    Scratch &s = scratch_[static_cast<size_t>(d)];
                    be_.add_bf16(d, s.h, s.tmp, s.h, T * H);
                }
            }
            continue;
        }
        if (probe().mlp)
        {
            continue;
        }
        mlp_rows(l, 0, T);
        reduce_round_to_tmp(T * H);
        for (int d = 0; d < g_; ++d)
        {
            Scratch &s = scratch_[static_cast<size_t>(d)];
            be_.add_bf16(d, s.h, s.tmp, s.h, T * H);
        }
    }
    cache_len_ += T;
    last_rows_ = T;
}


// A layer's token mixer -- full attention or Gated DeltaNet -- for chunk rows
// [r0, r0 + T) on every card, from the input norm through the out-projection's
// f32 partials in red_f32. Rows are views into the chunk scratch, so a prefill
// microbatch runs exactly the code a whole chunk runs. `stages` selects part
// of a full-attention layer (projections through the cache write, the
// attention core, the gate and out-projection), so a microbatched chunk can
// run one core over both halves; a Gated DeltaNet layer always runs whole.
void GpuModel::mixer_rows(LayerBufs &l, int64_t r0, int64_t T, bool verify,
                          bool capture,
                          const std::vector<const Buf *> &chunk_rope,
                          const std::vector<int64_t> &rope_pos0, int stages)
{
    const int64_t H = cfg_.hidden_size;
    const int64_t D = cfg_.head_dim;
    const int64_t Nl = cfg_.num_heads / g_;
    const int64_t Kl = cfg_.num_kv_heads / g_;
    const int64_t NlD = Nl * D;
    const int64_t KlD = Kl * D;
    const int64_t nkl = cfg_.linear_num_key_heads / g_;
    const int64_t nvl = cfg_.linear_num_value_heads / g_;
    const int64_t dk = cfg_.linear_key_head_dim;
    const int64_t dv = cfg_.linear_value_head_dim;
    const int64_t Kdl = nkl * dk;
    const int64_t Vdl = nvl * dv;
    const int64_t Cl = 2 * Kdl + Vdl;
    const int64_t cache0 = cache_len_ + r0;
    for (int d = 0; d < g_; ++d)
    {
        const Scratch s = scratch_rows(d, r0);
        if (l.linear || (stages & kAttnPre))
        {
            be_.rmsnorm(d, s.h, l.input_norm[static_cast<size_t>(d)], s.xn,
                        T, H, static_cast<float>(cfg_.rms_norm_eps));
        }
        if (!l.linear)
        {
            // A decode row projects q|gate as one fused row, read through
            // views of a buffer the row-offset scratch does not cover, so
            // only an unstaged call may use it.
            const bool fused_qg =
                stages == kMixAll && T == 1 && !probe().attn_mm && !q8_ &&
                (contiguous_decode_mm(H) || dnnl_q_gate_decode_mm(H));
            const Buf q = fused_qg ? s.q_gate_decode : s.q;
            const Buf gate =
                fused_qg ? view(s.q_gate_decode, NlD * kB16) : s.gate;
            if ((stages & kAttnPre) && !probe().attn_mm)
            {
                if (fused_qg)
                {
                    mm(d, s.xn, l.q_gate[static_cast<size_t>(d)], 0,
                       s.q_gate_decode, T, H, 2 * NlD);
                }
                else if (T == 1)
                {
                    mm_split(d, s.xn, l.q_gate[static_cast<size_t>(d)],
                             s.q, NlD, s.gate, NlD, Buf{}, 0, T, H);
                }
                else
                {
                    mm(d, s.xn, l.q_gate[static_cast<size_t>(d)], 0,
                       s.q, T, H, NlD);
                    mm(d, s.xn, l.q_gate[static_cast<size_t>(d)], NlD,
                       s.gate, T, H, NlD);
                }
                be_.rmsnorm(d, q, l.q_norm[static_cast<size_t>(d)], q,
                            T * Nl, D,
                            static_cast<float>(cfg_.rms_norm_eps));
                be_.rope_qwen(d, q, T, static_cast<int>(Nl),
                              static_cast<int>(D), cfg_.rotary_dim(),
                              *chunk_rope[static_cast<size_t>(d)],
                              rope_pos0[static_cast<size_t>(d)] + r0);
                // The inherited fast attention kernels consume already-
                // scaled queries. Keep the scale after Q normalization and
                // RoPE so the only extra materialization is this bf16
                // boundary.
                be_.scale_bf16(
                    d, q, q, T * NlD,
                    1.0f / std::sqrt(static_cast<float>(D)));

                mm(d, s.xn, l.k[static_cast<size_t>(d)], 0, s.k,
                   T, H, KlD);
                be_.rmsnorm(d, s.k, l.k_norm[static_cast<size_t>(d)], s.k,
                            T * Kl, D,
                            static_cast<float>(cfg_.rms_norm_eps));
                be_.rope_qwen(d, s.k, T, static_cast<int>(Kl),
                              static_cast<int>(D), cfg_.rotary_dim(),
                              *chunk_rope[static_cast<size_t>(d)],
                              rope_pos0[static_cast<size_t>(d)] + r0);
                mm(d, s.xn, l.v[static_cast<size_t>(d)], 0, s.v,
                   T, H, KlD);
                be_.copy_d2d(
                    s.k,
                    view(l.k_cache[static_cast<size_t>(d)],
                         cache0 * KlD * kB16),
                    T * KlD * kB16);
                be_.copy_d2d(
                    s.v,
                    view(l.v_cache[static_cast<size_t>(d)],
                         cache0 * KlD * kB16),
                    T * KlD * kB16);
            }
            if ((stages & kAttnCore) && !probe().attn_core)
            {
                if (verify)
                {
                    attention_decode_rows(
                        d, q, l.k_cache[static_cast<size_t>(d)],
                        l.v_cache[static_cast<size_t>(d)], s.attn, T,
                        cache0);
                }
                else
                {
                    be_.attention(d, q, l.k_cache[static_cast<size_t>(d)],
                                  l.v_cache[static_cast<size_t>(d)],
                                  s.attn, T, cache0, cache0 + T,
                                  static_cast<int>(Nl),
                                  static_cast<int>(Kl),
                                  static_cast<int>(D), 0, 0);
                }
            }
            if ((stages & kAttnPost) && !probe().attn_mm)
            {
                be_.sigmoid_mul(d, s.attn, gate, T, NlD, false);
                mm(d, s.attn, l.o[static_cast<size_t>(d)], 0,
                   s.red_f32, T, NlD, H, true);
            }
        }
        else
        {
            // At T == 1 the fused [Cl + Vdl] output row IS gdn_raw
            // followed by gdn_z, so the scan stages read views of it. At
            // T > 1 the rows would interleave, so the two halves stay
            // separate and the weight is used as two row-offset views.
            // A verify block (always T > 1) keeps the scan inputs in the
            // layer's capture buffers for rollback_verify.
            const size_t di = static_cast<size_t>(d);
            const Buf raw = capture ? l.gdn_verify_raw[di] : s.gdn_raw;
            const Buf beta = capture ? l.gdn_verify_beta[di] : s.gdn_beta;
            const Buf alpha = capture ? l.gdn_verify_a[di] : s.gdn_a;
            const Buf raw_in = T == 1 ? s.gdn_qkvz : raw;
            const Buf z_in =
                T == 1 ? view(s.gdn_qkvz, Cl * kB16) : s.gdn_z;
            if (!probe().gdn_mm)
            {
                if (T == 1)
                {
                    mm(d, s.xn,
                       l.gdn_qkv[static_cast<size_t>(d)], 0,
                       s.gdn_qkvz, T, H, Cl + Vdl);
                }
                else
                {
                    mm(d, s.xn, l.gdn_qkv[static_cast<size_t>(d)], 0,
                       raw, T, H, Cl);
                    mm(d, s.xn, l.gdn_qkv[static_cast<size_t>(d)], Cl,
                       s.gdn_z, T, H, Vdl);
                }
                if (T == 1)
                {
                    if (!q8_ && dnnl_gdn_decode_mm(H))
                    {
                        mm(d, s.xn,
                           l.gdn_ba[static_cast<size_t>(d)], 0,
                           beta, T, H, nvl);
                        mm(d, s.xn,
                           l.gdn_ba[static_cast<size_t>(d)], nvl,
                           alpha, T, H, nvl);
                    }
                    else
                    {
                        mm_split(
                            d, s.xn,
                            l.gdn_ba[static_cast<size_t>(d)],
                            beta, nvl, alpha, nvl, Buf{}, 0,
                            T, H);
                    }
                }
                else
                {
                    mm(d, s.xn, l.gdn_ba[static_cast<size_t>(d)], 0,
                       beta, T, H, nvl);
                    mm(d, s.xn, l.gdn_ba[static_cast<size_t>(d)], nvl,
                       alpha, T, H, nvl);
                }
            }
            if (!probe().gdn_conv)
            {
                be_.gdn_conv_silu(
                    d, raw_in, l.gdn_conv_w[static_cast<size_t>(d)],
                    l.gdn_conv_state[static_cast<size_t>(d)], s.gdn_conv,
                    T, Cl, cfg_.linear_conv_kernel_dim);
            }
            if (!probe().gdn_scan)
            {
                be_.gdn_recurrent(
                    d, s.gdn_conv, z_in, beta, alpha,
                    l.gdn_A_log[static_cast<size_t>(d)],
                    l.gdn_dt_bias[static_cast<size_t>(d)],
                    l.gdn_norm[static_cast<size_t>(d)],
                    l.gdn_state[static_cast<size_t>(d)], s.gdn_out,
                    T, static_cast<int>(nkl), static_cast<int>(nvl),
                    static_cast<int>(dk), static_cast<int>(dv),
                    static_cast<float>(cfg_.rms_norm_eps));
            }
            if (!probe().gdn_mm)
            {
                mm(d, s.gdn_out, l.gdn_out[static_cast<size_t>(d)], 0,
                   s.red_f32, T, Vdl, H, true);
            }
        }
    }
}

// A dense layer's MLP for chunk rows [r0, r0 + T) on every card, from the
// post-attention norm's output through the down-projection's f32 partials.
void GpuModel::mlp_rows(LayerBufs &l, int64_t r0, int64_t T)
{
    const int64_t H = cfg_.hidden_size;
    const int64_t Il = cfg_.intermediate_size / g_;
    for (int d = 0; d < g_; ++d)
    {
        const Scratch s = scratch_rows(d, r0);
        Buf ff_gate = s.ff_gate;
        Buf ff_up = s.ff_up;
        if (T == 1)
        {
            if (!q8_ && dnnl_mlp_decode_mm(H))
            {
                mm(d, s.xn, l.gate_up[static_cast<size_t>(d)], 0,
                   s.ff_gate, T, H, Il);
                mm(d, s.xn, l.gate_up[static_cast<size_t>(d)], Il,
                   s.ff_up, T, H, Il);
            }
            else if (!q8_ && contiguous_decode_mm(H))
            {
                mm(d, s.xn, l.gate_up[static_cast<size_t>(d)], 0,
                   s.ff_gate_up_decode, T, H, 2 * Il);
                ff_gate = s.ff_gate_up_decode;
                ff_up = view(s.ff_gate_up_decode, Il * kB16);
            }
            else
            {
                mm_split(d, s.xn, l.gate_up[static_cast<size_t>(d)],
                         s.ff_gate, Il, s.ff_up, Il, Buf{}, 0, T, H);
            }
        }
        else
        {
            mm(d, s.xn, l.gate_up[static_cast<size_t>(d)], 0,
               s.ff_gate, T, H, Il);
            mm(d, s.xn, l.gate_up[static_cast<size_t>(d)], Il,
               s.ff_up, T, H, Il);
        }
        be_.swiglu(d, ff_gate, ff_up, T * Il);
        mm(d, ff_gate, l.down[static_cast<size_t>(d)], 0,
           s.red_f32, T, Il, H, true);
    }
}

// The chunk scratch of card d seen from row r0: every per-token buffer
// offset by r0 rows. The decode-only and MoE buffers keep their base.
GpuModel::Scratch GpuModel::scratch_rows(int d, int64_t r0) const
{
    Scratch s = scratch_[static_cast<size_t>(d)];
    if (r0 == 0)
    {
        return s;
    }
    const int64_t H = cfg_.hidden_size;
    const int64_t D = cfg_.head_dim;
    const int64_t Nl = cfg_.num_heads / g_;
    const int64_t Kl = cfg_.num_kv_heads / g_;
    const int64_t NlD = Nl * D;
    const int64_t KlD = Kl * D;
    const int64_t nkl = cfg_.linear_num_key_heads / g_;
    const int64_t nvl = cfg_.linear_num_value_heads / g_;
    const int64_t dk = cfg_.linear_key_head_dim;
    const int64_t dv = cfg_.linear_value_head_dim;
    const int64_t Kdl = nkl * dk;
    const int64_t Vdl = nvl * dv;
    const int64_t Cl = 2 * Kdl + Vdl;
    const int64_t Il = cfg_.intermediate_size / g_;
    auto rows = [r0](Buf &b, int64_t row_bytes) {
        if (b)
        {
            b = view(b, r0 * row_bytes);
        }
    };
    rows(s.h, H * kB16);
    rows(s.xn, H * kB16);
    rows(s.tmp, H * kB16);
    rows(s.red_f32, H * 4);
    rows(s.q, NlD * kB16);
    rows(s.gate, NlD * kB16);
    rows(s.k, KlD * kB16);
    rows(s.v, KlD * kB16);
    rows(s.attn, NlD * kB16);
    rows(s.gdn_raw, Cl * kB16);
    rows(s.gdn_conv, Cl * kB16);
    rows(s.gdn_z, Vdl * kB16);
    rows(s.gdn_beta, nvl * kB16);
    rows(s.gdn_a, nvl * kB16);
    rows(s.gdn_out, Vdl * kB16);
    rows(s.ff_gate, Il * kB16);
    rows(s.ff_up, Il * kB16);
    return s;
}

// Two-card prefill chunks of at least 256 rows: below that the second GEMM
// launch per projection costs more than the overlap saves (pp256 -11% at 128,
// pp512 +4.7% at 256; ORACLE_GPU_MICROBATCH_MIN moves it). The verify path
// (rollback capture, decode-rows attention) stays whole, and so do the opt-in
// scatter/bf16 exchanges, which the split full-width exchange would replace.
bool GpuModel::microbatch(int64_t T, bool verify) const
{
    static const bool on = [] {
        const char *e = std::getenv("ORACLE_GPU_MICROBATCH");
        return !(e && e[0] == '0');
    }();
    return on && !microbatch_off_ && g_ == 2 && be_.allreduce_split() &&
           !verify && !cfg_.is_moe && !probe().any &&
           T >= microbatch_min_rows();
}

int64_t GpuModel::microbatch_min_rows()
{
    static const int64_t rows = [] {
        const char *e = std::getenv("ORACLE_GPU_MICROBATCH_MIN");
        return e ? std::max<int64_t>(2, std::atoll(e)) : int64_t{256};
    }();
    return rows;
}

// Cache depth from which microbatched attention layers run one attention
// core over the whole chunk (ORACLE_GPU_MICROBATCH_ATTN_DEPTH). The 27B A/B
// crosses over near 4K: below it the split core is ~1% faster (each half's
// core hides the other half's exchange); over a 188K ingest the whole core is
// 11% faster (a 512-row SDPA launch costs ~1/3 more per row).
int64_t GpuModel::microbatch_attn_depth()
{
    static const int64_t depth = [] {
        const char *e = std::getenv("ORACLE_GPU_MICROBATCH_ATTN_DEPTH");
        return e ? std::max<int64_t>(0, std::atoll(e)) : int64_t{4096};
    }();
    return depth;
}

void GpuModel::reduce_begin(int slot, int64_t r0, int64_t T)
{
    const int64_t H = cfg_.hidden_size;
    be_.allreduce_round_begin(slot, scratch_[0].red_f32, scratch_[1].red_f32,
                              r0 * H, T * H);
}

void GpuModel::reduce_end(int slot, int64_t r0, int64_t T)
{
    const int64_t H = cfg_.hidden_size;
    be_.allreduce_round_end(slot, scratch_[0].red_f32, scratch_[1].red_f32,
                            scratch_[0].tmp, scratch_[1].tmp, r0 * H, T * H);
}

void GpuModel::add_residual(int64_t r0, int64_t T)
{
    const int64_t H = cfg_.hidden_size;
    for (int d = 0; d < g_; ++d)
    {
        const Scratch s = scratch_rows(d, r0);
        be_.add_bf16(d, s.h, s.tmp, s.h, T * H);
    }
}

void GpuModel::post_norm_rows(LayerBufs &l, int64_t r0, int64_t T)
{
    const int64_t H = cfg_.hidden_size;
    for (int d = 0; d < g_; ++d)
    {
        const Scratch s = scratch_rows(d, r0);
        be_.rmsnorm(d, s.h, l.post_norm[static_cast<size_t>(d)], s.xn, T, H,
                    static_cast<float>(cfg_.rms_norm_eps));
    }
}

// Attention of a short query block as decode rows. Every row's key/value is
// already in the cache, so row t is an ordinary decode query against
// S0 + t + 1 keys: bitwise what sequential decode computes, which the T > 1
// tiers (GEMM/flash) are not -- and faster than them at depth, where they
// re-read K/V once per query head. The backend batches the rows into shared
// K/V passes where its decode tier allows.
void GpuModel::attention_decode_rows(int dev, const Buf &q, const Buf &k_cache,
                                     const Buf &v_cache, const Buf &out,
                                     int64_t T, int64_t S0)
{
    be_.attention_rows(dev, q, k_cache, v_cache, out, T, S0,
                       static_cast<int>(cfg_.num_heads / g_),
                       static_cast<int>(cfg_.num_kv_heads / g_),
                       static_cast<int>(cfg_.head_dim));
}

void GpuModel::mtp_prefill_chunk(const int32_t *ids, int64_t T,
                                 bool update_previous, bool decode_attention)
{
    if (!mtp_enabled_)
    {
        throw std::runtime_error("gpu: MTP is not enabled");
    }
    if (T < 1 || T > chunk_ ||
        mtp_cache_len_ + T != cache_len_)
    {
        throw std::runtime_error(
            "gpu: MTP prefill is not aligned with the backbone cache");
    }

    const int64_t H = cfg_.hidden_size;
    const int64_t Vs = cfg_.vocab_size / g_;

    // Preserve the backbone's PRE-final-norm rows before borrowing the common
    // layer scratch for the MTP decoder block.
    for (int d = 0; d < g_; ++d)
    {
        be_.copy_d2d(scratch_[static_cast<size_t>(d)].h,
                     mtp_backbone_copy_[static_cast<size_t>(d)],
                     T * H * kB16);
    }

    // The MTP head deliberately shares the backbone embedding table.
    for (int d = 0; d < g_; ++d)
    {
        Scratch &s = scratch_[static_cast<size_t>(d)];
        if (embed_[static_cast<size_t>(d)].q8)
        {
            be_.embed_q8(
                d, ids, T, embed_[static_cast<size_t>(d)].q8,
                g_ == 1 ? mtp_embed_[static_cast<size_t>(d)] : s.red_f32,
                H, 1.0, d * Vs, Vs, g_ == 2);
        }
        else
        {
            be_.embed(
                d, ids, T, embed_[static_cast<size_t>(d)].bf16,
                g_ == 1 ? mtp_embed_[static_cast<size_t>(d)] : s.red_f32,
                H, 1.0, d * Vs, Vs, g_ == 2);
        }
    }
    if (g_ == 2)
    {
        be_.allreduce_round_pair(scratch_[0].red_f32, scratch_[1].red_f32,
                                 mtp_embed_[0], mtp_embed_[1], T * H);
    }

    // MTP row p consumes backbone h_{p-1}. The first row takes the hidden
    // carried from the preceding chunk; later rows take this chunk shifted by
    // one. All copies stay on the device and are ordered by its in-order queue.
    for (int d = 0; d < g_; ++d)
    {
        const size_t di = static_cast<size_t>(d);
        be_.copy_d2d(mtp_prev_backbone_[di], mtp_hidden_[di],
                     H * kB16);
        if (T > 1)
        {
            be_.copy_d2d(
                mtp_backbone_copy_[di],
                view(mtp_hidden_[di], H * kB16),
                (T - 1) * H * kB16);
        }

        Scratch &s = scratch_[di];
        be_.rmsnorm(d, mtp_embed_[di], mtp_embed_norm_[di], s.xn,
                    T, H, static_cast<float>(cfg_.rms_norm_eps));
        be_.rmsnorm(d, mtp_hidden_[di], mtp_hidden_norm_[di], s.tmp,
                    T, H, static_cast<float>(cfg_.rms_norm_eps));
        be_.concat_rows_bf16(d, s.xn, s.tmp, mtp_concat_[di], T, H);
        mm(d, mtp_concat_[di], mtp_fc_[di], 0, s.h, T, 2 * H, H);
    }

    mtp_layer_forward(T, decode_attention);

    for (int d = 0; d < g_; ++d)
    {
        const size_t di = static_cast<size_t>(d);
        if (update_previous)
        {
            be_.copy_d2d(
                view(mtp_backbone_copy_[di],
                     (T - 1) * H * kB16),
                mtp_prev_backbone_[di], H * kB16);
        }
        // The caller still needs the target hidden rows for its logits or for
        // speculative commit bookkeeping.
        be_.copy_d2d(mtp_backbone_copy_[di], scratch_[di].h,
                     T * H * kB16);
    }
}

void GpuModel::mtp_layer_forward(int64_t T, bool decode_attention)
{
    if (T < 1 || T > chunk_ || mtp_cache_len_ + T > max_seq_)
    {
        throw std::runtime_error("gpu: invalid MTP decoder chunk");
    }

    LayerBufs &l = mtp_layer_;
    const int64_t H = cfg_.hidden_size;
    const int64_t D = cfg_.head_dim;
    const int64_t Nl = cfg_.num_heads / g_;
    const int64_t Kl = cfg_.num_kv_heads / g_;
    const int64_t NlD = Nl * D;
    const int64_t KlD = Kl * D;
    const int64_t Il = cfg_.intermediate_size / g_;

    for (int d = 0; d < g_; ++d)
    {
        Scratch &s = scratch_[static_cast<size_t>(d)];
        Buf q = s.q;
        Buf gate = s.gate;
        be_.rmsnorm(d, s.h, l.input_norm[static_cast<size_t>(d)], s.xn,
                    T, H, static_cast<float>(cfg_.rms_norm_eps));
        if (T == 1)
        {
            if (!q8_ &&
                (contiguous_decode_mm(H) || dnnl_q_gate_decode_mm(H)))
            {
                mm(d, s.xn, l.q_gate[static_cast<size_t>(d)], 0,
                   s.q_gate_decode, T, H, 2 * NlD);
                q = s.q_gate_decode;
                gate = view(s.q_gate_decode, NlD * kB16);
            }
            else
            {
                mm_split(d, s.xn, l.q_gate[static_cast<size_t>(d)],
                         s.q, NlD, s.gate, NlD, Buf{}, 0, T, H);
            }
        }
        else
        {
            mm(d, s.xn, l.q_gate[static_cast<size_t>(d)], 0,
               s.q, T, H, NlD);
            mm(d, s.xn, l.q_gate[static_cast<size_t>(d)], NlD,
               s.gate, T, H, NlD);
        }
        be_.rmsnorm(d, q, l.q_norm[static_cast<size_t>(d)], q,
                    T * Nl, D, static_cast<float>(cfg_.rms_norm_eps));
        be_.rope_qwen(d, q, T, static_cast<int>(Nl),
                      static_cast<int>(D), cfg_.rotary_dim(),
                      rope_[static_cast<size_t>(d)], mtp_cache_len_);
        be_.scale_bf16(
            d, q, q, T * NlD,
            1.0f / std::sqrt(static_cast<float>(D)));

        mm(d, s.xn, l.k[static_cast<size_t>(d)], 0, s.k,
           T, H, KlD);
        be_.rmsnorm(d, s.k, l.k_norm[static_cast<size_t>(d)], s.k,
                    T * Kl, D, static_cast<float>(cfg_.rms_norm_eps));
        be_.rope_qwen(d, s.k, T, static_cast<int>(Kl),
                      static_cast<int>(D), cfg_.rotary_dim(),
                      rope_[static_cast<size_t>(d)], mtp_cache_len_);
        mm(d, s.xn, l.v[static_cast<size_t>(d)], 0, s.v,
           T, H, KlD);
        be_.copy_d2d(
            s.k,
            view(l.k_cache[static_cast<size_t>(d)],
                 mtp_cache_len_ * KlD * kB16),
            T * KlD * kB16);
        be_.copy_d2d(
            s.v,
            view(l.v_cache[static_cast<size_t>(d)],
                 mtp_cache_len_ * KlD * kB16),
            T * KlD * kB16);
        if (decode_attention)
        {
            attention_decode_rows(d, q, l.k_cache[static_cast<size_t>(d)],
                                  l.v_cache[static_cast<size_t>(d)], s.attn,
                                  T, mtp_cache_len_);
        }
        else
        {
            be_.attention(d, q, l.k_cache[static_cast<size_t>(d)],
                          l.v_cache[static_cast<size_t>(d)], s.attn,
                          T, mtp_cache_len_, mtp_cache_len_ + T,
                          static_cast<int>(Nl), static_cast<int>(Kl),
                          static_cast<int>(D), 0, 0);
        }
        be_.sigmoid_mul(d, s.attn, gate, T, NlD, false);
        mm(d, s.attn, l.o[static_cast<size_t>(d)], 0,
           s.red_f32, T, NlD, H, true);
    }

    reduce_round_to_tmp(T * H);
    for (int d = 0; d < g_; ++d)
    {
        Scratch &s = scratch_[static_cast<size_t>(d)];
        be_.add_bf16(d, s.h, s.tmp, s.h, T * H);
        be_.rmsnorm(d, s.h, l.post_norm[static_cast<size_t>(d)], s.xn,
                    T, H, static_cast<float>(cfg_.rms_norm_eps));
    }

    if (cfg_.is_moe)
    {
        moe_block(l, T);
        for (int d = 0; d < g_; ++d)
        {
            Scratch &s = scratch_[static_cast<size_t>(d)];
            be_.add_bf16(d, s.h, s.tmp, s.h, T * H);
        }
    }
    else
    {
        for (int d = 0; d < g_; ++d)
        {
            Scratch &s = scratch_[static_cast<size_t>(d)];
            Buf ff_gate = s.ff_gate;
            Buf ff_up = s.ff_up;
            if (T == 1)
            {
                if (!q8_ && dnnl_mlp_decode_mm(H))
                {
                    mm(d, s.xn, l.gate_up[static_cast<size_t>(d)], 0,
                       s.ff_gate, T, H, Il);
                    mm(d, s.xn, l.gate_up[static_cast<size_t>(d)], Il,
                       s.ff_up, T, H, Il);
                }
                else if (!q8_ && contiguous_decode_mm(H))
                {
                    mm(d, s.xn, l.gate_up[static_cast<size_t>(d)], 0,
                       s.ff_gate_up_decode, T, H, 2 * Il);
                    ff_gate = s.ff_gate_up_decode;
                    ff_up = view(s.ff_gate_up_decode, Il * kB16);
                }
                else
                {
                    mm_split(d, s.xn, l.gate_up[static_cast<size_t>(d)],
                             s.ff_gate, Il, s.ff_up, Il, Buf{}, 0, T, H);
                }
            }
            else
            {
                mm(d, s.xn, l.gate_up[static_cast<size_t>(d)], 0,
                   s.ff_gate, T, H, Il);
                mm(d, s.xn, l.gate_up[static_cast<size_t>(d)], Il,
                   s.ff_up, T, H, Il);
            }
            be_.swiglu(d, ff_gate, ff_up, T * Il);
            mm(d, ff_gate, l.down[static_cast<size_t>(d)], 0,
               s.red_f32, T, Il, H, true);
        }
        reduce_round_to_tmp(T * H);
        for (int d = 0; d < g_; ++d)
        {
            Scratch &s = scratch_[static_cast<size_t>(d)];
            be_.add_bf16(d, s.h, s.tmp, s.h, T * H);
        }
    }
    mtp_cache_len_ += T;
}

// Head of one MTP row: its greedy token (first-max argmax on the device),
// plus its logits in `out` [vocab] when requested.
int32_t GpuModel::mtp_head(const std::vector<Buf> &hidden, float *out)
{
    const int64_t H = cfg_.hidden_size;
    const int64_t V = cfg_.vocab_size;
    const int64_t Vs = V / g_;
    for (int d = 0; d < g_; ++d)
    {
        Scratch &s = scratch_[static_cast<size_t>(d)];
        if (head_[static_cast<size_t>(d)].q8)
        {
            be_.head_q8(d, hidden[static_cast<size_t>(d)],
                        head_[static_cast<size_t>(d)].q8, s.logits,
                        1, H, Vs, 0.0f);
        }
        else
        {
            be_.head(d, hidden[static_cast<size_t>(d)],
                     head_[static_cast<size_t>(d)].bf16, s.logits,
                     1, H, Vs, 0.0f);
        }
        be_.argmax_rows_f32(d, s.logits, 1, Vs,
                            argmax_keys_[static_cast<size_t>(d)]);
    }
    if (out)
    {
        for (int d = 0; d < g_; ++d)
        {
            be_.download(scratch_[static_cast<size_t>(d)].logits,
                         out + d * Vs, Vs * 4);
        }
    }
    int32_t best = -1;
    read_argmax(1, &best);
    return best;
}

int32_t GpuModel::mtp_step(int32_t token, float *logits)
{
    const int64_t H = cfg_.hidden_size;
    const int64_t Vs = cfg_.vocab_size / g_;
    if (mtp_cache_len_ >= max_seq_)
    {
        throw std::runtime_error("gpu: MTP draft exceeds max_seq");
    }

    for (int d = 0; d < g_; ++d)
    {
        Scratch &s = scratch_[static_cast<size_t>(d)];
        if (embed_[static_cast<size_t>(d)].q8)
        {
            be_.embed_q8(
                d, &token, 1, embed_[static_cast<size_t>(d)].q8,
                g_ == 1 ? mtp_embed_[static_cast<size_t>(d)] : s.red_f32,
                H, 1.0, d * Vs, Vs, g_ == 2);
        }
        else
        {
            be_.embed(
                d, &token, 1, embed_[static_cast<size_t>(d)].bf16,
                g_ == 1 ? mtp_embed_[static_cast<size_t>(d)] : s.red_f32,
                H, 1.0, d * Vs, Vs, g_ == 2);
        }
    }
    if (g_ == 2)
    {
        be_.allreduce_round_pair(scratch_[0].red_f32, scratch_[1].red_f32,
                                 mtp_embed_[0], mtp_embed_[1], H);
    }

    const bool first = mtp_cache_len_ == cache_len_;
    for (int d = 0; d < g_; ++d)
    {
        const size_t di = static_cast<size_t>(d);
        Scratch &s = scratch_[di];
        const Buf &source =
            first ? mtp_prev_backbone_[di] : mtp_chain_[di];
        be_.copy_d2d(source, mtp_hidden_[di], H * kB16);
        be_.rmsnorm(d, mtp_embed_[di], mtp_embed_norm_[di], s.xn,
                    1, H, static_cast<float>(cfg_.rms_norm_eps));
        be_.rmsnorm(d, mtp_hidden_[di], mtp_hidden_norm_[di], s.tmp,
                    1, H, static_cast<float>(cfg_.rms_norm_eps));
        be_.concat_rows_bf16(d, s.xn, s.tmp, mtp_concat_[di], 1, H);
        mm(d, mtp_concat_[di], mtp_fc_[di], 0, s.h, 1, 2 * H, H);
    }

    mtp_layer_forward(1);
    for (int d = 0; d < g_; ++d)
    {
        const size_t di = static_cast<size_t>(d);
        be_.rmsnorm(d, scratch_[di].h, mtp_final_norm_[di],
                    mtp_chain_[di], 1, H,
                    static_cast<float>(cfg_.rms_norm_eps));
    }
    return mtp_head(mtp_chain_, logits);
}

void GpuModel::mtp_draft(int32_t pending, int k, int32_t *drafts,
                         float *draft_logits)
{
    if (!mtp_enabled_)
    {
        throw std::runtime_error("gpu: MTP is not enabled");
    }
    if (k < 1 || !drafts)
    {
        throw std::runtime_error("gpu: invalid MTP draft request");
    }
    if (mtp_cache_len_ < cache_len_)
    {
        throw std::runtime_error(
            "gpu: MTP cache trails the target cache; commit is missing");
    }
    if (cache_len_ + k > max_seq_)
    {
        throw std::runtime_error("gpu: MTP draft exceeds max_seq");
    }

    // Discard a prior unverified chain by logically rewinding its full-
    // attention cache. Rows at and beyond this point are overwritten below.
    mtp_cache_len_ = cache_len_;
    int32_t token = pending;
    for (int i = 0; i < k; ++i)
    {
        token = mtp_step(token, draft_logits
                                    ? draft_logits +
                                          static_cast<int64_t>(i) *
                                              cfg_.vocab_size
                                    : nullptr);
        drafts[i] = token;
    }
}

void GpuModel::mtp_draft_step(int step, int32_t token, float *logits)
{
    if (!mtp_enabled_ || step < 0 || !logits)
    {
        throw std::runtime_error("gpu: invalid MTP draft step");
    }
    if (step == 0)
    {
        if (mtp_cache_len_ < cache_len_)
        {
            throw std::runtime_error(
                "gpu: MTP cache trails the target cache; commit is missing");
        }
        mtp_cache_len_ = cache_len_;
    }
    else if (mtp_cache_len_ != cache_len_ + step)
    {
        throw std::runtime_error("gpu: non-contiguous MTP draft step");
    }
    mtp_step(token, logits);
}

void GpuModel::mtp_commit_rows(
    const std::vector<int32_t> &committed_ids, int64_t base_start)
{
    if (!mtp_enabled_)
    {
        throw std::runtime_error("gpu: MTP is not enabled");
    }
    const int64_t n = static_cast<int64_t>(committed_ids.size());
    if (n < 1 || n > chunk_ || base_start < 0 ||
        cache_len_ != base_start + n || last_rows_ != n)
    {
        throw std::runtime_error(
            "gpu: target hidden rows are not aligned for MTP commit");
    }

    // Recompute committed MTP rows from target hiddens, rather than retaining
    // the approximate draft chain. K/V rows beyond base_start are simply
    // overwritten; mtp_prev_backbone_ still carries h_{base_start-1}. A
    // committed block is verify-sized, so its attention runs the decode
    // kernel per row: within ~0.2 ms of the T > 1 tiers when shallow, several
    // times cheaper deep in the context.
    for (int d = 0; d < g_; ++d)
    {
        be_.copy_d2d(mtp_target_hidden_[static_cast<size_t>(d)],
                     scratch_[static_cast<size_t>(d)].h,
                     n * cfg_.hidden_size * kB16);
    }
    mtp_cache_len_ = base_start;
    mtp_prefill_chunk(committed_ids.data(), n, true, true);
}

void GpuModel::head_rows(int64_t row0, int64_t rows, float *out)
{
    const int64_t H = cfg_.hidden_size;
    const int64_t V = cfg_.vocab_size;
    const int64_t Vs = V / g_;
    if (rows <= logits_rows_)
    {
        for (int d = 0; d < g_; ++d)
        {
            Scratch &s = scratch_[static_cast<size_t>(d)];
            be_.rmsnorm(
                d, view(s.h, row0 * H * kB16),
                final_norm_[static_cast<size_t>(d)], s.xn, rows, H,
                static_cast<float>(cfg_.rms_norm_eps));
            if (head_[static_cast<size_t>(d)].q8)
            {
                be_.head_q8(d, s.xn, head_[static_cast<size_t>(d)].q8,
                            s.logits, rows, H, Vs, 0.0f);
            }
            else
            {
                be_.head(d, s.xn, head_[static_cast<size_t>(d)].bf16,
                         s.logits, rows, H, Vs, 0.0f);
            }
        }
        for (int d = 0; d < g_; ++d)
        {
            be_.sync(d);
            for (int64_t r = 0; r < rows; ++r)
            {
                be_.download(
                    view(scratch_[static_cast<size_t>(d)].logits,
                         r * Vs * 4),
                    out + r * V + d * Vs, Vs * 4);
            }
        }
        return;
    }
    for (int64_t r = 0; r < rows; ++r)
    {
        for (int d = 0; d < g_; ++d)
        {
            Scratch &s = scratch_[static_cast<size_t>(d)];
            be_.rmsnorm(
                d, view(s.h, (row0 + r) * H * kB16),
                final_norm_[static_cast<size_t>(d)], s.xn, 1, H,
                static_cast<float>(cfg_.rms_norm_eps));
            if (head_[static_cast<size_t>(d)].q8)
            {
                be_.head_q8(d, s.xn, head_[static_cast<size_t>(d)].q8,
                            s.logits, 1, H, Vs, 0.0f);
            }
            else
            {
                be_.head(d, s.xn, head_[static_cast<size_t>(d)].bf16,
                         s.logits, 1, H, Vs, 0.0f);
            }
        }
        for (int d = 0; d < g_; ++d)
        {
            be_.sync(d);
            be_.download(scratch_[static_cast<size_t>(d)].logits,
                         out + r * V + d * Vs, Vs * 4);
        }
    }
}

// Greedy tokens of head rows [row0, row0 + rows): first-max argmax on each
// card's vocab shard, so only 8 bytes per row and card cross PCIe.
void GpuModel::head_rows_argmax(int64_t row0, int64_t rows, int32_t *best)
{
    const int64_t H = cfg_.hidden_size;
    const int64_t Vs = cfg_.vocab_size / g_;
    if (rows < 1 || rows > logits_rows_)
    {
        throw std::runtime_error("gpu: argmax rows exceed the logits scratch");
    }
    for (int d = 0; d < g_; ++d)
    {
        Scratch &s = scratch_[static_cast<size_t>(d)];
        be_.rmsnorm(d, view(s.h, row0 * H * kB16),
                    final_norm_[static_cast<size_t>(d)], s.xn, rows, H,
                    static_cast<float>(cfg_.rms_norm_eps));
        if (head_[static_cast<size_t>(d)].q8)
        {
            be_.head_q8(d, s.xn, head_[static_cast<size_t>(d)].q8, s.logits,
                        rows, H, Vs, 0.0f);
        }
        else
        {
            be_.head(d, s.xn, head_[static_cast<size_t>(d)].bf16, s.logits,
                     rows, H, Vs, 0.0f);
        }
        be_.argmax_rows_f32(d, s.logits, rows, Vs,
                            argmax_keys_[static_cast<size_t>(d)]);
    }
    read_argmax(rows, best);
}

// Merge the per-shard argmax keys of `rows` rows into vocabulary ids. Card d
// holds ids [d * Vs, (d + 1) * Vs), so on equal maxima the lower card wins:
// the global first-max, as a scan of the concatenated row would answer.
void GpuModel::read_argmax(int64_t rows, int32_t *best)
{
    const int64_t Vs = cfg_.vocab_size / g_;
    for (int d = 0; d < g_; ++d)
    {
        be_.download(argmax_keys_[static_cast<size_t>(d)],
                     argmax_host_.data() + d * logits_rows_, rows * 8);
    }
    for (int64_t r = 0; r < rows; ++r)
    {
        uint64_t key = argmax_host_[static_cast<size_t>(r)];
        int64_t id = argmax_key_index(key);
        for (int d = 1; d < g_; ++d)
        {
            const uint64_t other =
                argmax_host_[static_cast<size_t>(d * logits_rows_ + r)];
            if (argmax_key_order(other) > argmax_key_order(key))
            {
                key = other;
                id = d * Vs + argmax_key_index(other);
            }
        }
        best[r] = static_cast<int32_t>(id);
    }
}

void GpuModel::forward_logits_f32(const std::vector<int32_t> &ids, float *out)
{
    if (ids.empty())
    {
        throw std::runtime_error("gpu: empty input");
    }
    // A draft chain that was never verified (its round was abandoned) only
    // ever wrote MTP rows past the target head: discard it before appending.
    mtp_cache_len_ = std::min(mtp_cache_len_, cache_len_);
    int64_t off = 0;
    while (off < static_cast<int64_t>(ids.size()))
    {
        const int64_t n =
            std::min<int64_t>(chunk_, static_cast<int64_t>(ids.size()) - off);
        forward_core(ids.data() + off, n);
        if (mtp_enabled_)
        {
            mtp_prefill_chunk(ids.data() + off, n, true);
        }
        off += n;
    }
    head_rows(last_rows_ - 1, 1, out);
}

void GpuModel::forward_all_f32(const std::vector<int32_t> &ids, float *out)
{
    if (ids.empty())
    {
        throw std::runtime_error("gpu: empty input");
    }
    int64_t off = 0;
    while (off < static_cast<int64_t>(ids.size()))
    {
        const int64_t n =
            std::min<int64_t>(chunk_, static_cast<int64_t>(ids.size()) - off);
        forward_core(ids.data() + off, n);
        head_rows(0, n, out + off * cfg_.vocab_size);
        off += n;
    }
}

void GpuModel::verify_block(const std::vector<int32_t> &ids)
{
    if (!mtp_enabled_ || ids.size() < 2 ||
        static_cast<int64_t>(ids.size()) > logits_rows_)
    {
        throw std::runtime_error("gpu: invalid speculative verify block");
    }
    const int64_t H = cfg_.hidden_size;
    const int64_t n = static_cast<int64_t>(ids.size());
    forward_core(ids.data(), n, nullptr, nullptr, true);
    for (int d = 0; d < g_; ++d)
    {
        be_.copy_d2d(
            scratch_[static_cast<size_t>(d)].h,
            mtp_target_hidden_[static_cast<size_t>(d)],
            n * H * kB16);
    }
}

void GpuModel::forward_verify_f32(const std::vector<int32_t> &ids, float *out)
{
    verify_block(ids);
    head_rows(0, static_cast<int64_t>(ids.size()), out);
}

void GpuModel::forward_verify_argmax(const std::vector<int32_t> &ids,
                                     int32_t *best_rows)
{
    verify_block(ids);
    head_rows_argmax(0, static_cast<int64_t>(ids.size()), best_rows);
}

void GpuModel::verify_logits_row(int64_t row, float *out)
{
    const int64_t Vs = cfg_.vocab_size / g_;
    if (row < 0 || row >= verify_rows_)
    {
        throw std::runtime_error("gpu: no such verified logits row");
    }
    for (int d = 0; d < g_; ++d)
    {
        be_.download(view(scratch_[static_cast<size_t>(d)].logits,
                          row * Vs * 4),
                     out + d * Vs, Vs * 4);
    }
}

void GpuModel::rollback_verify(int64_t keep)
{
    if (snapshot_len_ < 0 || verify_rows_ < 2 || keep < 1 ||
        keep > verify_rows_ || cache_len_ != snapshot_len_ + verify_rows_)
    {
        throw std::runtime_error(
            "gpu: verify rollback without its captured block");
    }
    const int64_t nkl = cfg_.linear_num_key_heads / g_;
    const int64_t nvl = cfg_.linear_num_value_heads / g_;
    const int64_t dk = cfg_.linear_key_head_dim;
    const int64_t dv = cfg_.linear_value_head_dim;
    const int64_t Cl = 2 * nkl * dk + nvl * dv;
    for (LayerBufs &l : layers_)
    {
        if (!l.linear)
        {
            continue;
        }
        for (int d = 0; d < g_; ++d)
        {
            const size_t di = static_cast<size_t>(d);
            Scratch &s = scratch_[di];
            be_.copy_d2d(l.gdn_conv_snapshot[di], l.gdn_conv_state[di],
                         l.gdn_conv_state[di].bytes);
            be_.copy_d2d(l.gdn_state_snapshot[di], l.gdn_state[di],
                         l.gdn_state[di].bytes);
            // Conv and scan are causal and row-sequential, so the kept prefix
            // replays to bitwise the state the verify block passed through.
            // z only gates the (discarded) output, never the state, so the
            // scan may read whatever the shared z scratch holds.
            be_.gdn_conv_silu(d, l.gdn_verify_raw[di], l.gdn_conv_w[di],
                              l.gdn_conv_state[di], s.gdn_conv, keep, Cl,
                              cfg_.linear_conv_kernel_dim);
            be_.gdn_recurrent(d, s.gdn_conv, s.gdn_z, l.gdn_verify_beta[di],
                              l.gdn_verify_a[di], l.gdn_A_log[di],
                              l.gdn_dt_bias[di], l.gdn_norm[di],
                              l.gdn_state[di], s.gdn_out, keep,
                              static_cast<int>(nkl), static_cast<int>(nvl),
                              static_cast<int>(dk), static_cast<int>(dv),
                              static_cast<float>(cfg_.rms_norm_eps));
        }
    }
    cache_len_ = snapshot_len_ + keep;
    last_rows_ = keep;
    verify_rows_ = 0;
}

void GpuModel::forward_vision_f32(
    const std::vector<int32_t> &ids, const float *pixel_values,
    int64_t patches, const std::vector<VisionGrid> &grids,
    const int32_t *token_types, float *out)
{
    if (!vision_available())
    {
        throw std::runtime_error(
            "gpu: this checkpoint has no bound vision tower");
    }
    if (cache_len_ != 0)
    {
        throw std::runtime_error(
            "gpu: multimodal prefill requires a fresh cache");
    }
    if (ids.empty() || !token_types || !out)
    {
        throw std::runtime_error(
            "gpu: invalid multimodal prefill arguments");
    }
    int64_t expected_patches = 0;
    for (const VisionGrid &g : grids)
    {
        expected_patches += g.t * g.h * g.w;
    }
    if (expected_patches != patches)
    {
        throw std::runtime_error(
            "gpu: pixel rows do not match image_grid_thw");
    }

    const Buf encoded =
        vision_->encode(pixel_values, patches, grids);
    const int64_t feature_rows = vision_->output_rows();
    const int64_t feature_bytes =
        feature_rows * cfg_.hidden_size * kB16;
    for (int d = 0; d < g_; ++d)
    {
        if (d == 0)
        {
            be_.copy_d2d(encoded, scratch_[0].vision_features,
                         feature_bytes);
        }
        else
        {
            be_.copy_d2d_after(
                encoded,
                scratch_[static_cast<size_t>(d)].vision_features,
                feature_bytes);
        }
    }

    const int64_t count = static_cast<int64_t>(ids.size());
    std::vector<int64_t> positions(
        static_cast<size_t>(count * 3), 0);
    std::vector<int32_t> media_rows(
        static_cast<size_t>(count), -1);
    int64_t current = 0;
    int64_t max_position = -1;
    int64_t grid_index = 0;
    int64_t feature_index = 0;
    const int merge = cfg_.vision.spatial_merge_size;
    for (int64_t begin = 0; begin < count;)
    {
        const int32_t type = token_types[begin];
        int64_t end = begin + 1;
        while (end < count && token_types[end] == type)
        {
            ++end;
        }
        if (type == 0)
        {
            for (int64_t i = begin; i < end; ++i)
            {
                const int64_t p = current + i - begin;
                positions[static_cast<size_t>(i * 3)] = p;
                positions[static_cast<size_t>(i * 3 + 1)] = p;
                positions[static_cast<size_t>(i * 3 + 2)] = p;
                max_position = std::max(max_position, p);
            }
            current += end - begin;
        }
        else if (type == 1 || type == 2)
        {
            if (grid_index >= static_cast<int64_t>(grids.size()))
            {
                throw std::runtime_error(
                    "gpu: more vision token groups than vision grids");
            }
            const VisionGrid &g =
                grids[static_cast<size_t>(grid_index++)];
            const int64_t gh = g.h / merge;
            const int64_t gw = g.w / merge;
            const int64_t need = g.t * gh * gw;
            if (end - begin != need)
            {
                throw std::runtime_error(
                    "gpu: vision-pad count does not match merged grid");
            }
            const int32_t expected_token =
                type == 1 ? cfg_.image_token : cfg_.video_token;
            int64_t i = begin;
            for (int64_t t = 0; t < g.t; ++t)
            {
                for (int64_t h = 0; h < gh; ++h)
                {
                    for (int64_t w = 0; w < gw; ++w, ++i)
                    {
                        const int64_t pt = current + t;
                        const int64_t ph = current + h;
                        const int64_t pw = current + w;
                        positions[static_cast<size_t>(i * 3)] = pt;
                        positions[static_cast<size_t>(i * 3 + 1)] = ph;
                        positions[static_cast<size_t>(i * 3 + 2)] = pw;
                        max_position =
                            std::max({max_position, pt, ph, pw});
                        if (ids[static_cast<size_t>(i)] !=
                            expected_token)
                        {
                            throw std::runtime_error(
                                "gpu: vision type row has the wrong token id");
                        }
                        media_rows[static_cast<size_t>(i)] =
                            static_cast<int32_t>(feature_index++);
                    }
                }
            }
            current += std::max(g.h, g.w) / merge;
        }
        else
        {
            throw std::runtime_error(
                "gpu: invalid multimodal token type");
        }
        begin = end;
    }
    if (grid_index != static_cast<int64_t>(grids.size()) ||
        feature_index != feature_rows)
    {
        throw std::runtime_error(
            "gpu: vision features and placeholder groups do not match");
    }

    int64_t off = 0;
    while (off < count)
    {
        const int64_t n = std::min<int64_t>(chunk_, count - off);
        forward_core(ids.data() + off, n,
                     positions.data() + off * 3,
                     media_rows.data() + off);
        off += n;
    }
    position_delta_ = max_position + 1 - count;
    head_rows(last_rows_ - 1, 1, out);
}

GpuModel::Greedy GpuModel::greedy_step(const std::vector<int32_t> &ids)
{
    std::vector<float> logits(static_cast<size_t>(cfg_.vocab_size));
    forward_logits_f32(ids, logits.data());
    int32_t best = 0, second = 0;
    for (int32_t i = 1; i < cfg_.vocab_size; ++i)
    {
        if (logits[static_cast<size_t>(i)] >
            logits[static_cast<size_t>(best)])
        {
            second = best;
            best = i;
        }
        else if (i != best &&
                 (second == best ||
                  logits[static_cast<size_t>(i)] >
                      logits[static_cast<size_t>(second)]))
        {
            second = i;
        }
    }
    return Greedy{best, logits[static_cast<size_t>(best)],
                  logits[static_cast<size_t>(second)]};
}

void GpuModel::prewarm_scratch()
{
    // Exercise both worst-width prefill and worst-depth decode. Attention may
    // read unspecified old cache rows here, but the result is discarded; the
    // purpose is to grow every lazy backend surface before allocation sealing.
    //
    // MMVQ activation buffers need an explicit dimension-based reservation:
    // an all-zero warmup sends every MoE token to the same experts, whereas a
    // real prompt can produce one singleton row for every local expert. That
    // prompt-dependent fused-singleton path can be wider than decode even
    // though its total token count is smaller than the prefill chunk.
    if (q8_)
    {
        const int64_t H = cfg_.hidden_size;
        int64_t contraction =
            std::max<int64_t>(H, 2 * H); // MTP embed+hidden projection
        if (cfg_.is_moe)
        {
            contraction =
                std::max<int64_t>(contraction, cfg_.expert_hidden);
            contraction = std::max<int64_t>(
                contraction, cfg_.shared_expert_hidden / g_);
        }
        else
        {
            contraction = std::max<int64_t>(
                contraction, cfg_.intermediate_size / g_);
        }

        // Ordinary Q8 matmuls quantize the activations of up to 16 rows (the
        // weight-stationary MMVQ verify kernel); split decode projections use
        // one row.
        int64_t elements =
            std::min<int64_t>(chunk_, 16) * contraction;
        if (cfg_.is_moe)
        {
            const int64_t singleton_rows = std::min<int64_t>(
                cfg_.num_experts / g_, chunk_ * cfg_.top_k_experts);
            elements = std::max<int64_t>(
                elements,
                singleton_rows *
                    std::max<int64_t>(H, cfg_.expert_hidden));
            elements = std::max<int64_t>(
                elements,
                cfg_.top_k_experts * cfg_.expert_hidden);
        }
        // All Qwen contraction widths are /32; round the product as a safety
        // net for future configs before passing it to the backend contract.
        elements = ((elements + 31) / 32) * 32;
        for (int d = 0; d < g_; ++d)
        {
            be_.reserve_q8_activations(d, elements);
        }
    }

    // Depth-dependent attention scratch. The two forwards below execute only
    // the widest chunk at max depth and one token at max depth; the attention
    // tiers size their score/probability surfaces from the query block TIMES
    // the context length and fit them exactly, so an intermediate depth still
    // reallocates. That is a real serving shape -- a short prefill against a
    // deep cache is what prefix reuse produces on every follow-up turn of a
    // long conversation -- and it aborted a sealed 96K ingest before this
    // reservation existed. The backend owns the per-tier sizing. Verify and
    // MTP commit blocks (at most logits_rows_ rows) run as decode rows.
    for (int d = 0; d < g_; ++d)
    {
        be_.reserve_attn_scratch(d, chunk_, cfg_.num_heads / g_,
                                 cfg_.num_kv_heads / g_, cfg_.head_dim,
                                 max_seq_, mtp_enabled_ ? logits_rows_ : 1);
    }

    reset_cache();
    const int64_t n = std::min<int64_t>(chunk_, max_seq_);
    std::vector<int32_t> zeros(static_cast<size_t>(n), 0);
    std::vector<float> sink(static_cast<size_t>(cfg_.vocab_size));
    // Every lazy surface grows with the row count of a call. A chunk that
    // prefill splits into microbatches runs split here; the chunks that run
    // whole -- shorter than the microbatch threshold -- also get a whole pass
    // at their tallest height when that exceeds the larger half.
    const bool split = microbatch(n, false);
    const int64_t whole_rows =
        split ? std::min<int64_t>(n, microbatch_min_rows() - 1) : n;
    auto pass = [&](int64_t rows, bool whole) {
        microbatch_off_ = whole;
        reset_cache();
        cache_len_ = max_seq_ - rows;
        if (mtp_enabled_)
        {
            mtp_cache_len_ = cache_len_;
        }
        forward_logits_f32(
            std::vector<int32_t>(zeros.begin(), zeros.begin() + rows),
            sink.data());
        microbatch_off_ = false;
    };
    if (!split || whole_rows > n - n / 2)
    {
        pass(whole_rows, true);
    }
    if (split)
    {
        pass(n, false);
    }

    reset_cache();
    cache_len_ = max_seq_ - 1;
    if (mtp_enabled_)
    {
        mtp_cache_len_ = cache_len_;
    }
    forward_logits_f32(std::vector<int32_t>{0}, sink.data());
    reset_cache();
}

} // namespace gpu
} // namespace oracle
