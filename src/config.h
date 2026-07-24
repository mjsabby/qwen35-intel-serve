// Qwen3.5/Qwen3.6 model configuration shared by the CPU referee, SYCL
// runtime, and serving layer.  Released Qwen3.6 checkpoints intentionally
// retain the qwen3_5/qwen3_5_moe model types.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "json.h"

namespace oracle
{

enum class LayerKind
{
    LinearAttention,
    FullAttention
};

struct VisionConfig
{
    bool present = false;
    int depth = 0;
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_heads = 0;
    int in_channels = 3;
    int patch_size = 16;
    int temporal_patch_size = 2;
    int spatial_merge_size = 2;
    int out_hidden_size = 0;
    int num_position_embeddings = 2304;
    std::string hidden_act = "gelu_pytorch_tanh";

    int head_dim() const
    {
        return num_heads ? hidden_size / num_heads : 0;
    }
    int merge_unit() const
    {
        return spatial_merge_size * spatial_merge_size;
    }
    int patch_elements() const
    {
        return in_channels * temporal_patch_size * patch_size * patch_size;
    }
};

struct Config
{
    std::string model_type;
    bool is_moe = false;

    int vocab_size = 0;
    int hidden_size = 0;
    int num_layers = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int intermediate_size = 0;
    int max_position_embeddings = 0;
    double rms_norm_eps = 1e-6;
    bool tie_word_embeddings = false;

    double rope_theta = 10000000.0;
    double partial_rotary_factor = 0.25;
    bool mrope_interleaved = true;
    std::vector<int> mrope_section{11, 11, 10};

    int linear_conv_kernel_dim = 4;
    int linear_key_head_dim = 128;
    int linear_value_head_dim = 128;
    int linear_num_key_heads = 16;
    int linear_num_value_heads = 32;

    int num_experts = 0;
    int top_k_experts = 0;
    int expert_hidden = 0;
    int shared_expert_hidden = 0;

    int mtp_num_hidden_layers = 0;
    bool mtp_use_dedicated_embeddings = false;

    int bos_token = -1;
    int pad_token = -1;
    std::vector<int> eos_tokens;
    int vision_start_token = 248053;
    int vision_end_token = 248054;
    int image_token = 248056;
    int video_token = 248057;

    VisionConfig vision;
    std::vector<LayerKind> layers;

    int rotary_dim() const
    {
        return static_cast<int>(static_cast<double>(head_dim) * partial_rotary_factor);
    }
    int gdn_key_dim() const
    {
        return linear_num_key_heads * linear_key_head_dim;
    }
    int gdn_value_dim() const
    {
        return linear_num_value_heads * linear_value_head_dim;
    }
    int gdn_conv_dim() const
    {
        return 2 * gdn_key_dim() + gdn_value_dim();
    }
    int gdn_repeat() const
    {
        return linear_num_value_heads / linear_num_key_heads;
    }
    bool linear_layer(int i) const
    {
        return layers.at(static_cast<size_t>(i)) == LayerKind::LinearAttention;
    }

    static Config from_config_json(const Json &root);
    void validate() const;
    void warn_if_context_exceeded(int64_t max_seq) const;
    std::string describe() const;
};

} // namespace oracle
