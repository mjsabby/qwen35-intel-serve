// Tensor-parallel Qwen3.5/Qwen3.6 bf16/Q8 runtime for one or two Intel Arc
// GPUs. Full-attention heads and dense FFN channels are split; gated DeltaNet
// heads/state are split; activations are identical replicas after two
// deterministic all-reduces per layer. Untied embedding/head tables are vocab
// sharded so 27B does not pay a multi-GiB replication penalty.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "config.h"
#include "gpu/backend.h"
#include "gpu/vision_model.h"
#include "weights.h"

namespace oracle
{
namespace gpu
{

class GpuModel
{
  public:
    // load_vision=false leaves the vision tower (weights and patch scratch,
    // ~1.2 GiB on device 0 for 27B) unallocated; media prompts then fail with
    // a capability error. Recurrent-state snapshots exist only with MTP.
    GpuModel(const Config &cfg, const Weights &weights, Backend &backend,
             int64_t max_seq = 4096, int64_t chunk_size = 1024,
             bool q8 = false, bool enable_mtp = false,
             bool load_vision = true);
    ~GpuModel();

    const Config &config() const
    {
        return cfg_;
    }
    int64_t max_seq() const
    {
        return max_seq_;
    }
    int64_t chunk_size() const
    {
        return chunk_;
    }
    int64_t cache_len() const
    {
        return cache_len_;
    }
    bool q8() const
    {
        return q8_;
    }

    void reset_cache();
    // Linear-attention state cannot be rewound from a length alone. The model
    // supports the explicit snapshot position used by speculative verify.
    void snapshot_state();
    void restore_snapshot();
    void set_cache_len(int64_t n);

    // Append ids and return the final-position distribution [vocab] as f32.
    void forward_logits_f32(const std::vector<int32_t> &ids, float *out);
    // Append ids and return every appended position [ids,vocab] as f32.
    void forward_all_f32(const std::vector<int32_t> &ids, float *out);
    // Batched speculative target verification, [ids,vocab] f32 rows. On the
    // oneDNN tier every row is what sequential T == 1 decode would produce --
    // bitwise when the T == 1 projections also run on oneDNN (hidden >= 4096):
    // its GEMMs are row-invariant and its attention runs the decode kernel one
    // row at a time. The block's recurrent-state inputs are kept for
    // rollback_verify.
    void forward_verify_f32(const std::vector<int32_t> &ids, float *out);
    // Same verification, returning each row's greedy token (first-max argmax
    // taken on the device) instead of logits.
    void forward_verify_argmax(const std::vector<int32_t> &ids,
                               int32_t *best_rows);
    // Row `row` of the last verification's logits, as forward_verify_f32
    // would have returned it.
    void verify_logits_row(int64_t row, float *out);
    // Keep only the first `keep` rows of the last verification block. Its
    // K/V rows and target hiddens are already right for that prefix; only
    // the DeltaNet state ran past it, so the snapshot is restored and just
    // conv-shift + scan are replayed from the captured inputs (~1.5 ms vs a
    // whole-backbone replay).
    void rollback_verify(int64_t keep);

    // Fresh-cache multimodal prefill. pixel_values/grid/type ids come from
    // Qwen3VLProcessor; image/video-pad embeddings are replaced with tower
    // outputs and text attention receives the checkpoint's interleaved 3-D
    // M-RoPE.
    void forward_vision_f32(const std::vector<int32_t> &ids,
                            const float *pixel_values, int64_t patches,
                            const std::vector<VisionGrid> &grids,
                            const int32_t *token_types, float *out);
    bool vision_available() const
    {
        return vision_ && vision_->available();
    }
    int64_t max_vision_patches() const
    {
        return vision_available() ? vision_->max_patches() : 0;
    }
    bool mtp_available() const
    {
        return mtp_enabled_;
    }
    int64_t mtp_cache_len() const
    {
        return mtp_cache_len_;
    }
    // Generate k greedy MTP proposals beginning with the target-sampled
    // pending token. Each step's argmax is taken on the device; per-proposal
    // draft logits [k,vocab] are downloaded only when requested.
    void mtp_draft(int32_t pending, int k, int32_t *drafts,
                   float *draft_logits = nullptr);
    // Advance a caller-sampled MTP chain. step 0 rewinds uncommitted MTP rows
    // to the current target cache head; later steps must be contiguous.
    void mtp_draft_step(int step, int32_t token, float *logits);
    // Re-align the MTP cache after target verification. committed_ids are the
    // pending lead plus the accepted draft prefix; target_hidden is their
    // pre-final-norm backbone output [n,H] on each device.
    void mtp_commit_rows(const std::vector<int32_t> &committed_ids,
                         int64_t base_start);

    struct Greedy
    {
        int32_t token = -1;
        float value = 0;
        float runner_up = 0;
    };
    Greedy greedy_step(const std::vector<int32_t> &ids);

    // Exercise/grow every lazy backend scratch surface before an allocation
    // seal. This intentionally computes on uninitialized cache rows and drops
    // the logits; it does not change the externally visible cache.
    void prewarm_scratch();
    void seal_allocations(int mode = 2)
    {
        be_.seal_allocs(mode);
    }

  private:
    struct Mat
    {
        Buf bf16;
        QW q8;
    };

    struct LayerBufs
    {
        bool linear = false;
        std::vector<Buf> input_norm;
        std::vector<Buf> post_norm;

        // Full attention.
        std::vector<Mat> q_gate;
        std::vector<Mat> k;
        std::vector<Mat> v;
        std::vector<Mat> o;
        std::vector<Buf> q_norm;
        std::vector<Buf> k_norm;
        std::vector<Buf> k_cache;
        std::vector<Buf> v_cache;

        // Gated DeltaNet.
        // qkv and z concatenated into ONE [Cl + Vdl, H] matrix: they read the
        // same input, so at T == 1 they issue as a single GEMV over one
        // contiguous weight stream. Rows [0, Cl) are qkv, [Cl, Cl + Vdl) are z;
        // the prefill path takes them as two row-offset views.
        std::vector<Mat> gdn_qkv;
        std::vector<Mat> gdn_ba;
        std::vector<Mat> gdn_out;
        std::vector<Buf> gdn_conv_w;
        std::vector<Buf> gdn_A_log;
        std::vector<Buf> gdn_dt_bias;
        std::vector<Buf> gdn_norm;
        std::vector<Buf> gdn_conv_state;
        std::vector<Buf> gdn_state;
        std::vector<Buf> gdn_conv_snapshot;
        std::vector<Buf> gdn_state_snapshot;
        // Recurrent inputs (pre-conv q|k|v rows, beta, alpha) of the last
        // speculative verify block, written there instead of the shared
        // scratch so rollback_verify can replay a kept prefix. MTP only.
        std::vector<Buf> gdn_verify_raw;
        std::vector<Buf> gdn_verify_beta;
        std::vector<Buf> gdn_verify_a;

        // Dense MLP: row-concatenated gate|up plus column-sliced down.
        std::vector<Mat> gate_up;
        std::vector<Mat> down;

        // Sparse Qwen MoE. Router is replicated; contiguous expert ranges are
        // sharded by device; the shared expert is tensor-parallel.
        std::vector<Mat> router;
        std::vector<Mat> experts_gate_up;
        std::vector<Mat> experts_down;
        std::vector<Mat> shared_gate_up;
        std::vector<Mat> shared_down;
        std::vector<Mat> shared_expert_gate;
    };

    struct Scratch
    {
        Buf h;
        Buf xn;
        Buf tmp;
        Buf red_f32;

        Buf q;
        Buf gate;
        Buf q_gate_decode; // one T=1 row: q|gate, for a contiguous decode GEMM
        Buf k;
        Buf v;
        Buf attn;

        Buf gdn_raw;
        Buf gdn_conv;
        Buf gdn_z;
        Buf gdn_qkvz; // one row: fused qkv|z GEMV destination (T == 1 only)
        Buf gdn_beta;
        Buf gdn_a;
        Buf gdn_out;

        Buf ff_gate;
        Buf ff_up;
        Buf ff_gate_up_decode; // one T=1 row: gate|up, contiguous decode GEMM
        Buf logits;

        Buf moe_router_bf16;
        Buf moe_router_f32;
        Buf moe_selection;
        Buf moe_gather;
        Buf moe_gate_up_f32;
        Buf moe_act;
        Buf moe_down_f32;
        Buf moe_single_down_f32;
        Buf moe_partial_f32;
        Buf moe_reduce_f32;
        Buf moe_sparse;
        Buf moe_indices;
        Buf moe_weights;

        Buf shared_gate;
        Buf shared_up;
        Buf shared_control;
        Buf shared_partial_f32;
        Buf shared_reduce_f32;
        Buf shared_out;

        Buf dynamic_rope;
        Buf media_rows;
        Buf vision_features;
    };

    Config cfg_;
    Backend &be_;
    const Weights &weights_;
    int g_ = 1;
    int64_t max_seq_ = 0;
    int64_t chunk_ = 0;
    bool q8_ = false;
    bool mtp_enabled_ = false;
    int64_t cache_len_ = 0;
    int64_t snapshot_len_ = -1;
    int64_t last_rows_ = 0;
    int64_t position_delta_ = 0;
    int64_t mtp_cache_len_ = 0;
    int64_t logits_rows_ = 1;
    int64_t verify_rows_ = 0; // rows of the captured verify block, 0 = none
    bool microbatch_off_ = false; // prewarm's whole-chunk pass

    std::vector<Mat> embed_;
    std::vector<Mat> head_;
    std::vector<Buf> final_norm_;
    std::vector<Buf> rope_;
    std::vector<LayerBufs> layers_;
    std::vector<Scratch> scratch_;
    std::vector<Buf> argmax_keys_;        // [logits_rows_] u64 per device
    std::vector<uint64_t> argmax_host_;   // [g_, logits_rows_] read-back
    std::unique_ptr<VisionModel> vision_;
    std::vector<float> dynamic_rope_host_;

    LayerBufs mtp_layer_;
    std::vector<Mat> mtp_fc_;
    std::vector<Buf> mtp_embed_norm_;
    std::vector<Buf> mtp_hidden_norm_;
    std::vector<Buf> mtp_final_norm_;
    std::vector<Buf> mtp_prev_backbone_;
    std::vector<Buf> mtp_backbone_copy_;
    std::vector<Buf> mtp_embed_;
    std::vector<Buf> mtp_hidden_;
    std::vector<Buf> mtp_concat_;
    std::vector<Buf> mtp_chain_;
    std::vector<Buf> mtp_target_hidden_;

    Mat upload_rows(int dev, const TensorView &t, int64_t row0, int64_t rows,
                    int64_t row_width);
    Mat upload_cols(int dev, const TensorView &t, int64_t rows,
                    int64_t row_width, int64_t col0, int64_t cols);
    Mat upload_host_matrix(int dev, const uint16_t *data, int64_t rows,
                           int64_t width);
    Buf upload_vector_f32(int dev, const TensorView &t, int64_t start,
                          int64_t n, bool add_one = false,
                          float multiplier = 1.0f);
    Buf upload_host_f32(int dev, const std::vector<float> &values);

    void mm(int dev, const Buf &x, const Mat &w, int64_t row0, const Buf &y,
            int64_t T, int64_t D, int64_t O, bool y_f32 = false);
    void mm_split(int dev, const Buf &x, const Mat &w, const Buf &y0,
                  int64_t O0, const Buf &y1, int64_t O1, const Buf &y2,
                  int64_t O2, int64_t T, int64_t D);
    void upload_all();
    void upload_mtp();
    void allocate_caches();
    void allocate_scratch();
    void forward_core(const int32_t *ids, int64_t T,
                      const int64_t *positions3 = nullptr,
                      const int32_t *media_rows = nullptr,
                      bool verify = false);
    // mixer_rows stages of a full-attention layer.
    static constexpr int kAttnPre = 1;  // norm, projections, RoPE, cache write
    static constexpr int kAttnCore = 2; // attention
    static constexpr int kAttnPost = 4; // gate, out-projection
    static constexpr int kMixAll = kAttnPre | kAttnCore | kAttnPost;
    void mixer_rows(LayerBufs &l, int64_t r0, int64_t T, bool verify,
                    bool capture,
                    const std::vector<const Buf *> &chunk_rope,
                    const std::vector<int64_t> &rope_pos0,
                    int stages = kMixAll);
    void mlp_rows(LayerBufs &l, int64_t r0, int64_t T);
    Scratch scratch_rows(int d, int64_t r0) const;
    bool microbatch(int64_t T, bool verify) const;
    static int64_t microbatch_min_rows();
    static int64_t microbatch_attn_depth();
    void reduce_begin(int slot, int64_t r0, int64_t T);
    void reduce_end(int slot, int64_t r0, int64_t T);
    void add_residual(int64_t r0, int64_t T);
    void post_norm_rows(LayerBufs &l, int64_t r0, int64_t T);
    void verify_block(const std::vector<int32_t> &ids);
    void attention_decode_rows(int dev, const Buf &q, const Buf &k_cache,
                               const Buf &v_cache, const Buf &out, int64_t T,
                               int64_t S0);
    void moe_block(LayerBufs &layer, int64_t T);
    void head_rows(int64_t row0, int64_t rows, float *out);
    void head_rows_argmax(int64_t row0, int64_t rows, int32_t *best);
    void read_argmax(int64_t rows, int32_t *best);
    void reduce_round_to_tmp(int64_t elements);
    const Buf &rope_for_chunk(int dev, int64_t T,
                              const int64_t *positions3,
                              int64_t &pos0);
    void mtp_prefill_chunk(const int32_t *ids, int64_t T,
                           bool update_previous,
                           bool decode_attention = false);
    void mtp_layer_forward(int64_t T, bool decode_attention = false);
    int32_t mtp_step(int32_t token, float *logits);
    int32_t mtp_head(const std::vector<Buf> &hidden, float *out);
};

} // namespace gpu
} // namespace oracle
