// Logical Qwen3.5/Qwen3.6 weight slots bound directly to mmap'd
// safetensors.  Matrix layouts remain the Hugging Face [out,in] layouts.
#pragma once

#include <string>
#include <vector>

#include "config.h"
#include "safetensors.h"

namespace oracle
{

struct LayerWeights
{
    const TensorView *input_norm = nullptr;
    const TensorView *post_attn_norm = nullptr;

    // Full attention.
    const TensorView *wq = nullptr;
    const TensorView *wk = nullptr;
    const TensorView *wv = nullptr;
    const TensorView *wo = nullptr;
    const TensorView *q_norm = nullptr;
    const TensorView *k_norm = nullptr;

    // Gated DeltaNet.
    const TensorView *gdn_qkv = nullptr;
    const TensorView *gdn_z = nullptr;
    const TensorView *gdn_b = nullptr;
    const TensorView *gdn_a = nullptr;
    const TensorView *gdn_conv = nullptr;
    const TensorView *gdn_A_log = nullptr;
    const TensorView *gdn_dt_bias = nullptr;
    const TensorView *gdn_norm = nullptr;
    const TensorView *gdn_out = nullptr;

    // Dense SwiGLU.
    const TensorView *gate = nullptr;
    const TensorView *up = nullptr;
    const TensorView *down = nullptr;

    // Sparse MoE.
    const TensorView *router = nullptr;
    const TensorView *experts_gate_up = nullptr;
    const TensorView *experts_down = nullptr;
    std::vector<const TensorView *> expert_gate;
    std::vector<const TensorView *> expert_up;
    std::vector<const TensorView *> expert_down;
    const TensorView *shared_gate = nullptr;
    const TensorView *shared_up = nullptr;
    const TensorView *shared_down = nullptr;
    const TensorView *shared_expert_gate = nullptr;
};

struct VisionLayerWeights
{
    const TensorView *norm1_w = nullptr;
    const TensorView *norm1_b = nullptr;
    const TensorView *qkv_w = nullptr;
    const TensorView *qkv_b = nullptr;
    const TensorView *proj_w = nullptr;
    const TensorView *proj_b = nullptr;
    const TensorView *norm2_w = nullptr;
    const TensorView *norm2_b = nullptr;
    const TensorView *fc1_w = nullptr;
    const TensorView *fc1_b = nullptr;
    const TensorView *fc2_w = nullptr;
    const TensorView *fc2_b = nullptr;
};

struct VisionWeights
{
    const TensorView *patch_w = nullptr;
    const TensorView *patch_b = nullptr;
    const TensorView *pos_embed = nullptr;
    std::vector<VisionLayerWeights> layers;
    const TensorView *merge_norm_w = nullptr;
    const TensorView *merge_norm_b = nullptr;
    const TensorView *merge_fc1_w = nullptr;
    const TensorView *merge_fc1_b = nullptr;
    const TensorView *merge_fc2_w = nullptr;
    const TensorView *merge_fc2_b = nullptr;
};

struct MtpWeights
{
    bool present = false;
    const TensorView *fc = nullptr;
    const TensorView *embed_norm = nullptr;
    const TensorView *hidden_norm = nullptr;
    const TensorView *final_norm = nullptr;
    LayerWeights layer;
};

struct Weights
{
    const TensorView *embed = nullptr;
    const TensorView *lm_head = nullptr; // null when tied
    const TensorView *final_norm = nullptr;
    std::vector<LayerWeights> layers;
    VisionWeights vision;
    MtpWeights mtp;
    std::string prefix;

    static Weights bind(const Checkpoint &ckpt, const Config &cfg);
};

} // namespace oracle
