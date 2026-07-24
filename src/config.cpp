#include "config.h"

#include <cstdio>
#include <sstream>
#include <stdexcept>

namespace oracle
{
namespace
{

void check(bool ok, const std::string &message)
{
    if (!ok)
    {
        throw std::runtime_error("config validation: " + message);
    }
}

int geti(const Json &o, const char *key, int fallback, bool required = false)
{
    const Json *v = o.get(key);
    if (!v || v->is_null())
    {
        if (required)
        {
            throw std::runtime_error(std::string("config missing ") + key);
        }
        return fallback;
    }
    return static_cast<int>(v->as_int());
}

double getd(const Json &o, const char *key, double fallback)
{
    const Json *v = o.get(key);
    return (!v || v->is_null()) ? fallback : v->as_double();
}

bool getb(const Json &o, const char *key, bool fallback)
{
    const Json *v = o.get(key);
    return (!v || v->is_null()) ? fallback : v->as_bool();
}

void append_token_ids(std::vector<int> &out, const Json *v)
{
    if (!v || v->is_null())
    {
        return;
    }
    if (v->is_array())
    {
        for (const Json &x : v->as_array())
        {
            out.push_back(static_cast<int>(x.as_int()));
        }
    }
    else
    {
        out.push_back(static_cast<int>(v->as_int()));
    }
}

} // namespace

Config Config::from_config_json(const Json &root)
{
    const Json *tcp = root.get("text_config");
    const Json &t = tcp ? *tcp : root;

    Config c;
    const Json *outer_mt = root.get("model_type");
    const Json *text_mt = t.get("model_type");
    c.model_type = outer_mt ? outer_mt->as_string() : text_mt->as_string();
    check(c.model_type == "qwen3_5" || c.model_type == "qwen3_5_text" ||
              c.model_type == "qwen3_5_moe" || c.model_type == "qwen3_5_moe_text",
          "unsupported model_type " + c.model_type);
    c.is_moe = c.model_type == "qwen3_5_moe" || c.model_type == "qwen3_5_moe_text" ||
               (text_mt && text_mt->as_string() == "qwen3_5_moe_text");

    c.vocab_size = geti(t, "vocab_size", 0, true);
    c.hidden_size = geti(t, "hidden_size", 0, true);
    c.num_layers = geti(t, "num_hidden_layers", 0, true);
    c.num_heads = geti(t, "num_attention_heads", 0, true);
    c.num_kv_heads = geti(t, "num_key_value_heads", 4);
    c.head_dim = geti(t, "head_dim", 256);
    c.max_position_embeddings = geti(t, "max_position_embeddings", 32768);
    c.rms_norm_eps = getd(t, "rms_norm_eps", 1e-6);
    c.intermediate_size = geti(t, "intermediate_size", 0);

    const Json *tie = root.get("tie_word_embeddings");
    if (!tie || tie->is_null())
    {
        tie = t.get("tie_word_embeddings");
    }
    c.tie_word_embeddings = tie && !tie->is_null() && tie->as_bool();

    c.linear_conv_kernel_dim = geti(t, "linear_conv_kernel_dim", 4);
    c.linear_key_head_dim = geti(t, "linear_key_head_dim", 128);
    c.linear_value_head_dim = geti(t, "linear_value_head_dim", 128);
    c.linear_num_key_heads = geti(t, "linear_num_key_heads", 16);
    c.linear_num_value_heads = geti(t, "linear_num_value_heads", 32);
    c.mtp_num_hidden_layers = geti(t, "mtp_num_hidden_layers", 0);
    c.mtp_use_dedicated_embeddings = getb(t, "mtp_use_dedicated_embeddings", false);

    if (c.is_moe)
    {
        c.num_experts = geti(t, "num_experts", 0, true);
        c.top_k_experts = geti(t, "num_experts_per_tok", 0, true);
        c.expert_hidden = geti(t, "moe_intermediate_size", 0, true);
        c.shared_expert_hidden = geti(t, "shared_expert_intermediate_size", 0, true);
    }

    if (const Json *types = t.get("layer_types"); types && !types->is_null())
    {
        for (const Json &x : types->as_array())
        {
            const std::string &name = x.as_string();
            if (name == "linear_attention")
            {
                c.layers.push_back(LayerKind::LinearAttention);
            }
            else if (name == "full_attention")
            {
                c.layers.push_back(LayerKind::FullAttention);
            }
            else
            {
                throw std::runtime_error("config validation: unknown layer type " + name);
            }
        }
    }
    else
    {
        const int interval = geti(t, "full_attention_interval", 4);
        check(interval > 0, "full_attention_interval must be positive");
        for (int i = 0; i < c.num_layers; ++i)
        {
            c.layers.push_back((i + 1) % interval ? LayerKind::LinearAttention
                                                  : LayerKind::FullAttention);
        }
    }

    if (const Json *rp = t.get("rope_parameters"); rp && !rp->is_null())
    {
        if (const Json *rt = rp->get("rope_type"); rt && !rt->is_null())
        {
            check(rt->as_string() == "default", "only default RoPE is supported");
        }
        c.rope_theta = getd(*rp, "rope_theta", c.rope_theta);
        c.partial_rotary_factor = getd(*rp, "partial_rotary_factor", c.partial_rotary_factor);
        c.mrope_interleaved = getb(*rp, "mrope_interleaved", true);
        if (const Json *ms = rp->get("mrope_section"); ms && !ms->is_null())
        {
            c.mrope_section.clear();
            for (const Json &x : ms->as_array())
            {
                c.mrope_section.push_back(static_cast<int>(x.as_int()));
            }
        }
    }
    else
    {
        c.rope_theta = getd(t, "rope_theta", c.rope_theta);
        c.partial_rotary_factor = getd(t, "partial_rotary_factor", c.partial_rotary_factor);
    }

    c.bos_token = geti(t, "bos_token_id", -1);
    c.pad_token = geti(t, "pad_token_id", -1);
    append_token_ids(c.eos_tokens, t.get("eos_token_id"));
    if (c.eos_tokens.empty())
    {
        append_token_ids(c.eos_tokens, root.get("eos_token_id"));
    }
    c.image_token = geti(root, "image_token_id", c.image_token);
    c.video_token = geti(root, "video_token_id", c.video_token);
    c.vision_start_token = geti(root, "vision_start_token_id", c.vision_start_token);
    c.vision_end_token = geti(root, "vision_end_token_id", c.vision_end_token);

    if (const Json *vj = root.get("vision_config"); vj && !vj->is_null())
    {
        VisionConfig &v = c.vision;
        v.present = true;
        v.depth = geti(*vj, "depth", 0, true);
        v.hidden_size = geti(*vj, "hidden_size", 0, true);
        v.intermediate_size = geti(*vj, "intermediate_size", 0, true);
        v.num_heads = geti(*vj, "num_heads", 0, true);
        v.in_channels = geti(*vj, "in_channels", 3);
        v.patch_size = geti(*vj, "patch_size", 16);
        v.temporal_patch_size = geti(*vj, "temporal_patch_size", 2);
        v.spatial_merge_size = geti(*vj, "spatial_merge_size", 2);
        v.out_hidden_size = geti(*vj, "out_hidden_size", c.hidden_size);
        v.num_position_embeddings = geti(*vj, "num_position_embeddings", 2304);
        if (const Json *a = vj->get("hidden_act"))
        {
            v.hidden_act = a->as_string();
        }
    }

    c.validate();
    return c;
}

void Config::validate() const
{
    check(vocab_size > 0 && hidden_size > 0 && num_layers > 0, "invalid core dimensions");
    check(static_cast<int>(layers.size()) == num_layers, "layer_types length mismatch");
    check(num_heads > 0 && num_kv_heads > 0 && num_heads % num_kv_heads == 0,
          "attention heads must be divisible by KV heads");
    check(head_dim > 0 && rotary_dim() > 0 && rotary_dim() <= head_dim && rotary_dim() % 2 == 0,
          "invalid rotary dimension");
    check(linear_num_key_heads > 0 && linear_num_value_heads > 0 &&
              linear_num_value_heads % linear_num_key_heads == 0,
          "linear value heads must be divisible by key heads");
    check(linear_key_head_dim > 0 && linear_value_head_dim > 0 &&
              linear_conv_kernel_dim > 0,
          "invalid DeltaNet dimensions");
    check(mrope_interleaved, "non-interleaved M-RoPE is unsupported");
    check(mrope_section.size() == 3, "mrope_section must contain t/h/w sections");
    check(mrope_section[0] + mrope_section[1] + mrope_section[2] == rotary_dim() / 2,
          "mrope_section does not cover the rotary frequency pairs");
    check(!is_moe || (num_experts > 0 && top_k_experts > 0 &&
                      top_k_experts <= num_experts && expert_hidden > 0 &&
                      shared_expert_hidden > 0),
          "invalid MoE dimensions");
    check(is_moe || intermediate_size > 0, "dense model requires intermediate_size");
    if (vision.present)
    {
        check(vision.depth > 0 && vision.hidden_size > 0 && vision.intermediate_size > 0,
              "invalid vision dimensions");
        check(vision.num_heads > 0 && vision.hidden_size % vision.num_heads == 0,
              "vision hidden size must divide into heads");
        check(vision.head_dim() % 2 == 0, "vision head dimension must be even");
        check(vision.spatial_merge_size > 0 && vision.out_hidden_size == hidden_size,
              "invalid vision merger dimensions");
        check(vision.hidden_act == "gelu_pytorch_tanh", "unsupported vision activation");
    }
}

void Config::warn_if_context_exceeded(int64_t max_seq) const
{
    if (max_position_embeddings > 0 && max_seq > max_position_embeddings)
    {
        std::fprintf(stderr,
                     "[config] WARNING: --max-seq %lld exceeds trained context %d\n",
                     static_cast<long long>(max_seq), max_position_embeddings);
    }
}

std::string Config::describe() const
{
    int linear = 0;
    for (LayerKind k : layers)
    {
        linear += k == LayerKind::LinearAttention;
    }
    std::ostringstream out;
    out << (is_moe ? "Qwen3.5/3.6 MoE" : "Qwen3.5/3.6 dense") << ": "
        << num_layers << " layers (" << linear << " linear + "
        << num_layers - linear << " full), hidden " << hidden_size
        << ", vocab " << vocab_size << ", context " << max_position_embeddings;
    if (is_moe)
    {
        out << ", " << num_experts << " experts top-" << top_k_experts;
    }
    if (vision.present)
    {
        out << ", vision " << vision.depth << "x" << vision.hidden_size;
    }
    out << "\n";
    return out.str();
}

} // namespace oracle
