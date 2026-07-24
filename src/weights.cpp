#include "weights.h"

#include <stdexcept>

namespace oracle
{
namespace
{

std::string dims(const std::vector<int64_t> &shape)
{
    std::string out = "[";
    for (size_t i = 0; i < shape.size(); ++i)
    {
        out += (i ? "," : "") + std::to_string(shape[i]);
    }
    return out + "]";
}

const TensorView *need(const Checkpoint &c, const std::string &name,
                       const std::vector<int64_t> &shape)
{
    if (!c.has(name))
    {
        throw std::runtime_error("missing tensor: " + name);
    }
    const TensorView &t = c.tensor(name);
    if (t.shape != shape)
    {
        throw std::runtime_error("shape mismatch for " + name + ": want " +
                                 dims(shape) + ", got " + dims(t.shape));
    }
    if (t.dtype != DType::BF16 && t.dtype != DType::F32 &&
        t.dtype != DType::F16)
    {
        throw std::runtime_error("unsupported dtype for " + name);
    }
    return &t;
}

void bind_mlp(const Checkpoint &c, const Config &cfg, const std::string &p,
              LayerWeights &w)
{
    const int64_t H = cfg.hidden_size;
    if (!cfg.is_moe)
    {
        w.gate = need(c, p + "mlp.gate_proj.weight", {cfg.intermediate_size, H});
        w.up = need(c, p + "mlp.up_proj.weight", {cfg.intermediate_size, H});
        w.down = need(c, p + "mlp.down_proj.weight", {H, cfg.intermediate_size});
        return;
    }

    const int64_t E = cfg.num_experts;
    const int64_t I = cfg.expert_hidden;
    const int64_t S = cfg.shared_expert_hidden;
    w.router = need(c, p + "mlp.gate.weight", {E, H});
    if (c.has(p + "mlp.experts.gate_up_proj"))
    {
        w.experts_gate_up =
            need(c, p + "mlp.experts.gate_up_proj", {E, 2 * I, H});
        w.experts_down = need(c, p + "mlp.experts.down_proj", {E, H, I});
    }
    else
    {
        for (int64_t e = 0; e < E; ++e)
        {
            const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
            w.expert_gate.push_back(need(c, ep + "gate_proj.weight", {I, H}));
            w.expert_up.push_back(need(c, ep + "up_proj.weight", {I, H}));
            w.expert_down.push_back(need(c, ep + "down_proj.weight", {H, I}));
        }
    }
    w.shared_gate = need(c, p + "mlp.shared_expert.gate_proj.weight", {S, H});
    w.shared_up = need(c, p + "mlp.shared_expert.up_proj.weight", {S, H});
    w.shared_down = need(c, p + "mlp.shared_expert.down_proj.weight", {H, S});
    w.shared_expert_gate =
        need(c, p + "mlp.shared_expert_gate.weight", {1, H});
}

void bind_attention(const Checkpoint &c, const Config &cfg,
                    const std::string &p, LayerWeights &w)
{
    const int64_t H = cfg.hidden_size;
    const int64_t D = cfg.head_dim;
    w.wq = need(c, p + "self_attn.q_proj.weight",
                {2LL * cfg.num_heads * D, H});
    w.wk = need(c, p + "self_attn.k_proj.weight",
                {1LL * cfg.num_kv_heads * D, H});
    w.wv = need(c, p + "self_attn.v_proj.weight",
                {1LL * cfg.num_kv_heads * D, H});
    w.wo = need(c, p + "self_attn.o_proj.weight",
                {H, 1LL * cfg.num_heads * D});
    w.q_norm = need(c, p + "self_attn.q_norm.weight", {D});
    w.k_norm = need(c, p + "self_attn.k_norm.weight", {D});
}

void bind_vision(const Checkpoint &c, const Config &cfg, Weights &w)
{
    const VisionConfig &v = cfg.vision;
    const std::string p = "model.visual.";
    const int64_t D = v.hidden_size;
    const int64_t I = v.intermediate_size;
    const int64_t M = v.merge_unit();
    w.vision.patch_w =
        need(c, p + "patch_embed.proj.weight",
             {D, v.in_channels, v.temporal_patch_size, v.patch_size, v.patch_size});
    w.vision.patch_b = need(c, p + "patch_embed.proj.bias", {D});
    w.vision.pos_embed =
        need(c, p + "pos_embed.weight", {v.num_position_embeddings, D});
    for (int i = 0; i < v.depth; ++i)
    {
        const std::string b = p + "blocks." + std::to_string(i) + ".";
        VisionLayerWeights x;
        x.norm1_w = need(c, b + "norm1.weight", {D});
        x.norm1_b = need(c, b + "norm1.bias", {D});
        x.qkv_w = need(c, b + "attn.qkv.weight", {3 * D, D});
        x.qkv_b = need(c, b + "attn.qkv.bias", {3 * D});
        x.proj_w = need(c, b + "attn.proj.weight", {D, D});
        x.proj_b = need(c, b + "attn.proj.bias", {D});
        x.norm2_w = need(c, b + "norm2.weight", {D});
        x.norm2_b = need(c, b + "norm2.bias", {D});
        x.fc1_w = need(c, b + "mlp.linear_fc1.weight", {I, D});
        x.fc1_b = need(c, b + "mlp.linear_fc1.bias", {I});
        x.fc2_w = need(c, b + "mlp.linear_fc2.weight", {D, I});
        x.fc2_b = need(c, b + "mlp.linear_fc2.bias", {D});
        w.vision.layers.push_back(x);
    }
    w.vision.merge_norm_w = need(c, p + "merger.norm.weight", {D});
    w.vision.merge_norm_b = need(c, p + "merger.norm.bias", {D});
    w.vision.merge_fc1_w =
        need(c, p + "merger.linear_fc1.weight", {D * M, D * M});
    w.vision.merge_fc1_b =
        need(c, p + "merger.linear_fc1.bias", {D * M});
    w.vision.merge_fc2_w =
        need(c, p + "merger.linear_fc2.weight", {cfg.hidden_size, D * M});
    w.vision.merge_fc2_b =
        need(c, p + "merger.linear_fc2.bias", {cfg.hidden_size});
}

} // namespace

Weights Weights::bind(const Checkpoint &c, const Config &cfg)
{
    Weights w;
    for (const char *p : {"model.language_model.", "language_model.", "model.", ""})
    {
        if (c.has(std::string(p) + "embed_tokens.weight"))
        {
            w.prefix = p;
            break;
        }
    }
    if (w.prefix.empty() && !c.has("embed_tokens.weight"))
    {
        throw std::runtime_error("cannot find Qwen embed_tokens.weight");
    }

    const int64_t H = cfg.hidden_size;
    w.embed = need(c, w.prefix + "embed_tokens.weight", {cfg.vocab_size, H});
    w.final_norm = need(c, w.prefix + "norm.weight", {H});
    if (!cfg.tie_word_embeddings)
    {
        w.lm_head = need(c, "lm_head.weight", {cfg.vocab_size, H});
    }

    for (int i = 0; i < cfg.num_layers; ++i)
    {
        const std::string p = w.prefix + "layers." + std::to_string(i) + ".";
        LayerWeights x;
        x.input_norm = need(c, p + "input_layernorm.weight", {H});
        x.post_attn_norm = need(c, p + "post_attention_layernorm.weight", {H});
        if (cfg.linear_layer(i))
        {
            x.gdn_qkv = need(c, p + "linear_attn.in_proj_qkv.weight",
                             {cfg.gdn_conv_dim(), H});
            x.gdn_z = need(c, p + "linear_attn.in_proj_z.weight",
                          {cfg.gdn_value_dim(), H});
            x.gdn_b = need(c, p + "linear_attn.in_proj_b.weight",
                          {cfg.linear_num_value_heads, H});
            x.gdn_a = need(c, p + "linear_attn.in_proj_a.weight",
                          {cfg.linear_num_value_heads, H});
            x.gdn_conv = need(c, p + "linear_attn.conv1d.weight",
                             {cfg.gdn_conv_dim(), 1, cfg.linear_conv_kernel_dim});
            x.gdn_A_log = need(c, p + "linear_attn.A_log",
                              {cfg.linear_num_value_heads});
            x.gdn_dt_bias = need(c, p + "linear_attn.dt_bias",
                                {cfg.linear_num_value_heads});
            x.gdn_norm = need(c, p + "linear_attn.norm.weight",
                             {cfg.linear_value_head_dim});
            x.gdn_out = need(c, p + "linear_attn.out_proj.weight",
                            {H, cfg.gdn_value_dim()});
        }
        else
        {
            bind_attention(c, cfg, p, x);
        }
        bind_mlp(c, cfg, p, x);
        w.layers.push_back(std::move(x));
    }

    if (cfg.mtp_num_hidden_layers)
    {
        if (cfg.mtp_num_hidden_layers != 1)
        {
            throw std::runtime_error("only one Qwen MTP layer is supported");
        }
        MtpWeights &m = w.mtp;
        m.present = true;
        m.fc = need(c, "mtp.fc.weight", {H, 2 * H});
        m.embed_norm = need(c, "mtp.pre_fc_norm_embedding.weight", {H});
        m.hidden_norm = need(c, "mtp.pre_fc_norm_hidden.weight", {H});
        m.final_norm = need(c, "mtp.norm.weight", {H});
        const std::string p = "mtp.layers.0.";
        m.layer.input_norm = need(c, p + "input_layernorm.weight", {H});
        m.layer.post_attn_norm =
            need(c, p + "post_attention_layernorm.weight", {H});
        bind_attention(c, cfg, p, m.layer);
        bind_mlp(c, cfg, p, m.layer);
    }

    // Text-only derivative checkpoints can retain a vision_config while
    // intentionally omitting model.visual.* (the in-repo tiny referees do).
    // Bind the tower only when its entry tensor is actually present.
    if (cfg.vision.present && c.has("model.visual.patch_embed.proj.weight"))
    {
        bind_vision(c, cfg, w);
    }
    return w;
}

} // namespace oracle
