#include "gpu/vision_model.h"

#include <algorithm>
#include <cmath>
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

float bf16_value(uint16_t b)
{
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

uint16_t bf16_bits(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float value(const TensorView &t, int64_t i)
{
    if (t.dtype == DType::BF16)
    {
        return bf16_value(t.bf16()[i]);
    }
    if (t.dtype == DType::F32)
    {
        return t.f32()[i];
    }
    throw std::runtime_error("vision upload: unsupported dtype for " + t.name);
}

int64_t env_capacity()
{
    constexpr int64_t fallback = 4096;
    const char *s = std::getenv("ORACLE_MAX_VISION_PATCHES");
    if (!s || !*s)
    {
        return fallback;
    }
    try
    {
        const int64_t n = std::stoll(s);
        if (n < 256 || n > 32768)
        {
            throw std::runtime_error(
                "ORACLE_MAX_VISION_PATCHES must be in [256,32768]");
        }
        return n;
    }
    catch (const std::invalid_argument &)
    {
        throw std::runtime_error(
            "ORACLE_MAX_VISION_PATCHES is not an integer");
    }
    catch (const std::out_of_range &)
    {
        throw std::runtime_error(
            "ORACLE_MAX_VISION_PATCHES is out of range");
    }
}

} // namespace

VisionModel::VisionModel(const Config &cfg, const VisionWeights &weights,
                         Backend &backend)
    : cfg_(cfg), weights_(weights), be_(backend)
{
    if (!weights.patch_w)
    {
        return;
    }
    available_ = true;
    max_patches_ = env_capacity();
    const VisionConfig &v = cfg_.vision;
    const int64_t D = v.hidden_size;
    const int64_t I = v.intermediate_size;
    const int64_t P = v.patch_elements();
    const int64_t M = v.merge_unit();
    const int64_t merged = max_patches_ / M;
    if (max_patches_ % M)
    {
        throw std::runtime_error(
            "ORACLE_MAX_VISION_PATCHES must divide by the merge unit");
    }

    patch_w_ = upload_bf16(*weights.patch_w);
    patch_b_ = upload_f32(*weights.patch_b);
    for (const VisionLayerWeights &src : weights.layers)
    {
        Layer l;
        l.norm1_w = upload_f32(*src.norm1_w);
        l.norm1_b = upload_f32(*src.norm1_b);
        l.qkv_w = upload_bf16(*src.qkv_w);
        l.qkv_b = upload_f32(*src.qkv_b);
        l.proj_w = upload_bf16(*src.proj_w);
        l.proj_b = upload_f32(*src.proj_b);
        l.norm2_w = upload_f32(*src.norm2_w);
        l.norm2_b = upload_f32(*src.norm2_b);
        l.fc1_w = upload_bf16(*src.fc1_w);
        l.fc1_b = upload_f32(*src.fc1_b);
        l.fc2_w = upload_bf16(*src.fc2_w);
        l.fc2_b = upload_f32(*src.fc2_b);
        layers_.push_back(l);
    }
    merge_norm_w_ = upload_f32(*weights.merge_norm_w);
    merge_norm_b_ = upload_f32(*weights.merge_norm_b);
    merge_fc1_w_ = upload_bf16(*weights.merge_fc1_w);
    merge_fc1_b_ = upload_f32(*weights.merge_fc1_b);
    merge_fc2_w_ = upload_bf16(*weights.merge_fc2_w);
    merge_fc2_b_ = upload_f32(*weights.merge_fc2_b);

    pixel_f32_ = be_.alloc(0, max_patches_ * P * 4);
    pixel_bf16_ = be_.alloc(0, max_patches_ * P * kB16);
    h_ = be_.alloc(0, max_patches_ * D * kB16);
    xn_ = be_.alloc(0, max_patches_ * D * kB16);
    tmp_ = be_.alloc(0, max_patches_ * D * kB16);
    pos_bf16_ = be_.alloc(0, max_patches_ * D * kB16);
    rope_f32_ =
        be_.alloc(0, max_patches_ * v.head_dim() * 4);
    qkv_acc_ = be_.alloc(0, max_patches_ * 3 * D * 4);
    qkv_ = be_.alloc(0, max_patches_ * 3 * D * kB16);
    q_ = be_.alloc(0, max_patches_ * D * kB16);
    k_ = be_.alloc(0, max_patches_ * D * kB16);
    v_ = be_.alloc(0, max_patches_ * D * kB16);
    attn_ = be_.alloc(0, max_patches_ * D * kB16);
    proj_acc_ = be_.alloc(0, max_patches_ * D * 4);
    mlp_acc_ = be_.alloc(0, max_patches_ * I * 4);
    mlp_ = be_.alloc(0, max_patches_ * I * kB16);
    merge_acc_ = be_.alloc(0, merged * D * M * 4);
    merge_hidden_ = be_.alloc(0, merged * D * M * kB16);
    features_acc_ = be_.alloc(0, merged * cfg_.hidden_size * 4);
    features_ = be_.alloc(0, merged * cfg_.hidden_size * kB16);
}

Buf VisionModel::upload_bf16(const TensorView &t)
{
    if (t.dtype != DType::BF16)
    {
        throw std::runtime_error("vision matrix is not BF16: " + t.name);
    }
    Buf b = be_.alloc(0, static_cast<int64_t>(t.nbytes));
    be_.upload(b, t.data, static_cast<int64_t>(t.nbytes));
    return b;
}

Buf VisionModel::upload_f32(const TensorView &t)
{
    std::vector<float> x(static_cast<size_t>(t.numel()));
    for (int64_t i = 0; i < t.numel(); ++i)
    {
        x[static_cast<size_t>(i)] = value(t, i);
    }
    Buf b = be_.alloc(0, static_cast<int64_t>(x.size()) * 4);
    be_.upload(b, x.data(), static_cast<int64_t>(x.size()) * 4);
    return b;
}

void VisionModel::matmul(const Buf &x, const Buf &w, int64_t row0,
                         const Buf &y, int64_t T, int64_t D, int64_t O,
                         bool y_f32)
{
    be_.matmul(0, x, view(w, row0 * D * kB16), y, T, D, O, y_f32);
}

void VisionModel::make_position_tables(
    const std::vector<VisionGrid> &grids, int64_t patches,
    std::vector<uint16_t> &learned, std::vector<float> &rope) const
{
    const VisionConfig &v = cfg_.vision;
    const int64_t D = v.hidden_size;
    const int hd = v.head_dim();
    const int half = hd / 2;
    const int axis_freq = half / 2;
    const int side =
        static_cast<int>(std::sqrt(v.num_position_embeddings));
    if (side * side != v.num_position_embeddings || half % 2)
    {
        throw std::runtime_error("unsupported Qwen vision position shape");
    }

    learned.resize(static_cast<size_t>(patches * D));
    rope.resize(static_cast<size_t>(patches * hd));
    std::vector<float> inv(static_cast<size_t>(axis_freq));
    for (int j = 0; j < axis_freq; ++j)
    {
        inv[static_cast<size_t>(j)] =
            1.0f /
            std::pow(10000.0f,
                     static_cast<float>(2 * j) /
                         static_cast<float>(half));
    }

    int64_t out = 0;
    const int m = v.spatial_merge_size;
    for (const VisionGrid &g : grids)
    {
        if (g.t < 1 || g.h < 1 || g.w < 1 || g.h % m || g.w % m)
        {
            throw std::runtime_error("invalid Qwen vision grid");
        }
        for (int64_t tt = 0; tt < g.t; ++tt)
        {
            (void)tt;
            for (int64_t hb = 0; hb < g.h / m; ++hb)
            {
                for (int64_t wb = 0; wb < g.w / m; ++wb)
                {
                    for (int hi = 0; hi < m; ++hi)
                    {
                        for (int wi = 0; wi < m; ++wi)
                        {
                            const int64_t py = hb * m + hi;
                            const int64_t px = wb * m + wi;
                            const float yf =
                                g.h == 1
                                    ? 0.0f
                                    : static_cast<float>(py) *
                                          static_cast<float>(side - 1) /
                                          static_cast<float>(g.h - 1);
                            const float xf =
                                g.w == 1
                                    ? 0.0f
                                    : static_cast<float>(px) *
                                          static_cast<float>(side - 1) /
                                          static_cast<float>(g.w - 1);
                            const int y0 = static_cast<int>(yf);
                            const int x0 = static_cast<int>(xf);
                            const int y1 = std::min(y0 + 1, side - 1);
                            const int x1 = std::min(x0 + 1, side - 1);
                            const float dy = yf - static_cast<float>(y0);
                            const float dx = xf - static_cast<float>(x0);
                            const int idx[4] = {
                                y0 * side + x0, y0 * side + x1,
                                y1 * side + x0, y1 * side + x1};
                            const float wt[4] = {
                                (1.0f - dy) * (1.0f - dx),
                                (1.0f - dy) * dx,
                                dy * (1.0f - dx), dy * dx};
                            for (int64_t d = 0; d < D; ++d)
                            {
                                float acc = 0.0f;
                                for (int c = 0; c < 4; ++c)
                                {
                                    acc += value(
                                               *weights_.pos_embed,
                                               static_cast<int64_t>(idx[c]) *
                                                       D +
                                                   d) *
                                           wt[c];
                                }
                                learned[static_cast<size_t>(out * D + d)] =
                                    bf16_bits(acc);
                            }
                            float *tr =
                                rope.data() +
                                static_cast<size_t>(out * hd);
                            for (int j = 0; j < axis_freq; ++j)
                            {
                                const float ay =
                                    static_cast<float>(py) *
                                    inv[static_cast<size_t>(j)];
                                const float ax =
                                    static_cast<float>(px) *
                                    inv[static_cast<size_t>(j)];
                                tr[j] = std::sin(ay);
                                tr[axis_freq + j] = std::sin(ax);
                                tr[half + j] = std::cos(ay);
                                tr[half + axis_freq + j] =
                                    std::cos(ax);
                            }
                            ++out;
                        }
                    }
                }
            }
        }
    }
    if (out != patches)
    {
        throw std::runtime_error(
            "pixel row count does not match image_grid_thw");
    }
}

Buf VisionModel::encode(const float *pixel_values, int64_t patches,
                        const std::vector<VisionGrid> &grids)
{
    if (!available_)
    {
        throw std::runtime_error(
            "checkpoint does not contain a Qwen vision tower");
    }
    if (!pixel_values || patches < 1 || patches > max_patches_)
    {
        throw std::runtime_error(
            "vision patch count exceeds ORACLE_MAX_VISION_PATCHES=" +
            std::to_string(max_patches_));
    }
    const VisionConfig &vc = cfg_.vision;
    const int64_t D = vc.hidden_size;
    const int64_t I = vc.intermediate_size;
    const int64_t P = vc.patch_elements();
    const int64_t M = vc.merge_unit();
    const int64_t merged = patches / M;
    if (patches % M)
    {
        throw std::runtime_error("vision patches do not divide by merge unit");
    }

    std::vector<uint16_t> learned;
    std::vector<float> rope;
    make_position_tables(grids, patches, learned, rope);
    be_.upload(pixel_f32_, pixel_values, patches * P * 4);
    be_.round_to_bf16(0, pixel_f32_, pixel_bf16_, patches * P);
    be_.upload(pos_bf16_, learned.data(), patches * D * kB16);
    be_.upload(rope_f32_, rope.data(),
               static_cast<int64_t>(rope.size()) * 4);

    matmul(pixel_bf16_, patch_w_, 0, proj_acc_, patches, P, D, true);
    be_.bias_round(0, proj_acc_, patch_b_, h_, patches, D);
    be_.add_bf16(0, h_, pos_bf16_, h_, patches * D);

    const int heads = vc.num_heads;
    const int hd = vc.head_dim();
    for (const Layer &l : layers_)
    {
        be_.layernorm_f32(0, h_, l.norm1_w, l.norm1_b, xn_, patches,
                          D, 1e-6f);
        matmul(xn_, l.qkv_w, 0, qkv_acc_, patches, D, 3 * D, true);
        be_.bias_round(0, qkv_acc_, l.qkv_b, qkv_, patches, 3 * D);
        be_.qkv_split(0, qkv_, q_, k_, v_, patches, D);
        // Qwen vision RoPE keeps f32 cos/sin through the two products and
        // rounds only the final rotated q/k value; rope_part has that policy.
        be_.rope_part(0, q_, patches, heads, hd, 0, hd, rope_f32_,
                      hd / 2, 0);
        be_.rope_part(0, k_, patches, heads, hd, 0, hd, rope_f32_,
                      hd / 2, 0);

        int64_t off = 0;
        for (const VisionGrid &g : grids)
        {
            const int64_t frame = g.h * g.w;
            for (int64_t t = 0; t < g.t; ++t)
            {
                (void)t;
                be_.qwen_vision_attention(
                    0, view(q_, off * D * kB16),
                    view(k_, off * D * kB16),
                    view(v_, off * D * kB16),
                    view(attn_, off * D * kB16), frame, heads, hd,
                    1.0f / std::sqrt(static_cast<float>(hd)));
                off += frame;
            }
        }
        if (off != patches)
        {
            throw std::runtime_error("vision attention grid mismatch");
        }
        matmul(attn_, l.proj_w, 0, proj_acc_, patches, D, D, true);
        be_.bias_round(0, proj_acc_, l.proj_b, tmp_, patches, D);
        be_.add_bf16(0, h_, tmp_, h_, patches * D);

        be_.layernorm_f32(0, h_, l.norm2_w, l.norm2_b, xn_, patches,
                          D, 1e-6f);
        matmul(xn_, l.fc1_w, 0, mlp_acc_, patches, D, I, true);
        be_.bias_round(0, mlp_acc_, l.fc1_b, mlp_, patches, I);
        be_.gelu_tanh_bf16(0, mlp_, patches * I);
        matmul(mlp_, l.fc2_w, 0, proj_acc_, patches, I, D, true);
        be_.bias_round(0, proj_acc_, l.fc2_b, tmp_, patches, D);
        be_.add_bf16(0, h_, tmp_, h_, patches * D);
    }

    be_.layernorm_f32(0, h_, merge_norm_w_, merge_norm_b_, xn_,
                      patches, D, 1e-6f);
    matmul(xn_, merge_fc1_w_, 0, merge_acc_, merged, D * M, D * M,
           true);
    be_.bias_round(0, merge_acc_, merge_fc1_b_, merge_hidden_, merged,
                   D * M);
    be_.gelu_erf_bf16(0, merge_hidden_, merged * D * M);
    matmul(merge_hidden_, merge_fc2_w_, 0, features_acc_, merged,
           D * M, cfg_.hidden_size, true);
    be_.bias_round(0, features_acc_, merge_fc2_b_, features_, merged,
                   cfg_.hidden_size);
    output_rows_ = merged;
    return features_;
}

} // namespace gpu
} // namespace oracle
