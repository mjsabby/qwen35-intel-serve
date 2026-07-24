// Qwen3.5/Qwen3.6 in-checkpoint vision tower for Intel Arc.
//
// The HF image/video processors supply normalized, merge-block-ordered patch
// rows. This class owns all tower weights and worst-case request scratch up
// front; encode() performs the Conv3d-as-GEMM patch projection, learned
// positional interpolation, 2-D RoPE transformer, and spatial merger on GPU 0.
#pragma once

#include <cstdint>
#include <vector>

#include "config.h"
#include "gpu/backend.h"
#include "weights.h"

namespace oracle
{
namespace gpu
{

struct VisionGrid
{
    int64_t t = 0;
    int64_t h = 0;
    int64_t w = 0;
};

class VisionModel
{
  public:
    VisionModel(const Config &cfg, const VisionWeights &weights,
                Backend &backend);

    bool available() const
    {
        return available_;
    }
    int64_t max_patches() const
    {
        return max_patches_;
    }

    // pixel_values is [patches, patch_elements] f32, already normalized and
    // ordered by the HF Qwen image/video processors. The returned buffer is
    // owned by this object and remains valid until the next encode.
    Buf encode(const float *pixel_values, int64_t patches,
               const std::vector<VisionGrid> &grids);
    int64_t output_rows() const
    {
        return output_rows_;
    }

  private:
    struct Layer
    {
        Buf norm1_w, norm1_b;
        Buf qkv_w, qkv_b;
        Buf proj_w, proj_b;
        Buf norm2_w, norm2_b;
        Buf fc1_w, fc1_b;
        Buf fc2_w, fc2_b;
    };

    const Config &cfg_;
    const VisionWeights &weights_;
    Backend &be_;
    bool available_ = false;
    int64_t max_patches_ = 0;
    int64_t output_rows_ = 0;

    Buf patch_w_, patch_b_;
    std::vector<Layer> layers_;
    Buf merge_norm_w_, merge_norm_b_;
    Buf merge_fc1_w_, merge_fc1_b_;
    Buf merge_fc2_w_, merge_fc2_b_;

    // Fixed-capacity request scratch, all on device 0.
    Buf pixel_f32_, pixel_bf16_;
    Buf h_, xn_, tmp_;
    Buf pos_bf16_, rope_f32_;
    Buf qkv_acc_, qkv_;
    Buf q_, k_, v_, attn_;
    Buf proj_acc_;
    Buf mlp_acc_, mlp_;
    Buf merge_acc_, merge_hidden_;
    Buf features_acc_, features_;

    Buf upload_bf16(const TensorView &t);
    Buf upload_f32(const TensorView &t);
    void matmul(const Buf &x, const Buf &w, int64_t row0, const Buf &y,
                int64_t T, int64_t D, int64_t O, bool y_f32 = false);
    void make_position_tables(const std::vector<VisionGrid> &grids,
                              int64_t patches,
                              std::vector<uint16_t> &learned,
                              std::vector<float> &rope) const;
};

} // namespace gpu
} // namespace oracle
