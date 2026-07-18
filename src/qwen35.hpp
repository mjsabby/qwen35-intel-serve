// Qwen3.5 (qwen3_5 / qwen3_5_moe) text-path forward in pure IEEE f64, mirroring
// transformers 5.13.0 modeling_qwen3_5.py / modeling_qwen3_5_moe.py op for op
// (see ARCHITECTURE.md for the line-referenced spec). Covers Qwen3.5-* and
// Qwen3.6-* checkpoints (both ship model_type "qwen3_5"/"qwen3_5_moe").
//
// Numerics: BF16/F32 checkpoint weights are converted exactly; every
// intermediate is f64; every reduction has a fixed order independent of thread
// count (parallelism is only across independent output elements), so results
// are bitwise reproducible.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "fmath.hpp"
#include "hf.hpp"
#include "rounding.hpp"
#include "safetensors.hpp"
#include "simd.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace qwen35
{

    struct Config
    {
        int64_t hidden_size = 0, num_hidden_layers = 0, vocab_size = 0;
        int64_t num_attention_heads = 0, num_key_value_heads = 0, head_dim = 0;
        int64_t intermediate_size = 0; // dense checkpoints only
        int64_t max_position_embeddings = 0;
        double rms_norm_eps = 1e-6;
        bool tie_word_embeddings = false;
        // rope (full_attention layers; text path => all three mrope channels equal)
        double rope_theta = 10000000.0;
        double partial_rotary_factor = 0.25;
        // linear attention (gated DeltaNet)
        int64_t linear_conv_kernel_dim = 4;
        int64_t linear_key_head_dim = 128, linear_value_head_dim = 128;
        int64_t linear_num_key_heads = 16, linear_num_value_heads = 32;
        // MoE (qwen3_5_moe): num_experts == 0 => dense MLP
        int64_t num_experts = 0, num_experts_per_tok = 0;
        int64_t moe_intermediate_size = 0, shared_expert_intermediate_size = 0;
        // MTP head shipped in the checkpoint (mtp.*): informational here
        int64_t mtp_num_hidden_layers = 0;
        std::vector<std::string> layer_types; // "linear_attention" | "full_attention"

        bool moe() const { return num_experts > 0; }
        bool layer_is_linear(int64_t i) const { return layer_types[size_t(i)] == "linear_attention"; }
        int64_t rot_dim() const
        { // Qwen3_5TextRotaryEmbedding: dim = int(head_dim * partial_rotary_factor)
            return int64_t(double(head_dim) * partial_rotary_factor);
        }
        int64_t gdn_key_dim() const { return linear_num_key_heads * linear_key_head_dim; }
        int64_t gdn_value_dim() const { return linear_num_value_heads * linear_value_head_dim; }
        int64_t gdn_conv_dim() const { return 2 * gdn_key_dim() + gdn_value_dim(); }
    };

    inline Config parse_config(const minijson::Value &root)
    {
        const minijson::Value *tcp = root.opt("text_config");
        const minijson::Value &tc = tcp ? *tcp : root;

        auto geti = [&](const char *k, int64_t dflt, bool required = false) -> int64_t
        {
            const minijson::Value *v = tc.opt(k);
            if (!v)
            {
                if (required)
                    throw std::runtime_error(std::string("config missing ") + k);
                return dflt;
            }
            return v->as_int();
        };

        Config c;
        std::string model_type;
        if (const auto *mt = root.opt("model_type"))
            model_type = mt->as_str();
        else if (const auto *mt2 = tc.opt("model_type"))
            model_type = mt2->as_str();
        const bool is_moe = model_type == "qwen3_5_moe" || model_type == "qwen3_5_moe_text";
        if (!is_moe && model_type != "qwen3_5" && model_type != "qwen3_5_text")
            throw std::runtime_error("unsupported model_type: " + model_type);

        c.hidden_size = geti("hidden_size", 0, true);
        c.num_hidden_layers = geti("num_hidden_layers", 0, true);
        c.vocab_size = geti("vocab_size", 0, true);
        c.num_attention_heads = geti("num_attention_heads", 0, true);
        // absent-key fallbacks = Qwen3_5TextConfig dataclass defaults
        // (configuration_qwen3_5.py L82-106), since HF may omit default fields
        c.num_key_value_heads = geti("num_key_value_heads", 4);
        c.head_dim = geti("head_dim", 256);
        c.max_position_embeddings = geti("max_position_embeddings", 32768);
        c.rms_norm_eps = tc.opt("rms_norm_eps") ? tc.opt("rms_norm_eps")->as_double() : 1e-6;
        c.linear_conv_kernel_dim = geti("linear_conv_kernel_dim", 4);
        c.linear_key_head_dim = geti("linear_key_head_dim", 128);
        c.linear_value_head_dim = geti("linear_value_head_dim", 128);
        c.linear_num_key_heads = geti("linear_num_key_heads", 16);
        c.linear_num_value_heads = geti("linear_num_value_heads", 32);
        c.mtp_num_hidden_layers = geti("mtp_num_hidden_layers", 0);
        if (is_moe)
        {
            c.num_experts = geti("num_experts", 0, true);
            c.num_experts_per_tok = geti("num_experts_per_tok", 0, true);
            c.moe_intermediate_size = geti("moe_intermediate_size", 0, true);
            c.shared_expert_intermediate_size = geti("shared_expert_intermediate_size", 0, true);
            if (c.num_experts < 1 || c.num_experts_per_tok < 1 ||
                c.num_experts_per_tok > c.num_experts || c.moe_intermediate_size < 1 ||
                c.shared_expert_intermediate_size < 1)
                throw std::runtime_error("invalid MoE config");
        }
        else
        {
            c.intermediate_size = geti("intermediate_size", 0, true);
        }

        // Qwen3_5ForConditionalGeneration consults the OUTER config's tie flag;
        // for bare text checkpoints the root IS the text config.
        const minijson::Value *tie = root.opt("tie_word_embeddings");
        if (!tie)
            tie = tc.opt("tie_word_embeddings");
        c.tie_word_embeddings = tie && tie->as_bool();

        // features the oracle deliberately does not implement — fail loudly
        if (const auto *v = tc.opt("attention_bias"))
            if (v->as_bool())
                throw std::runtime_error("unsupported config: attention_bias");
        if (const auto *v = tc.opt("hidden_act"))
            if (v->as_str() != "silu")
                throw std::runtime_error("unsupported hidden_act: " + v->as_str());
        // the modeling code has no gate-free attention path (q_proj is 2x wide
        // unconditionally); a checkpoint claiming otherwise would not load in HF
        if (const auto *v = tc.opt("attn_output_gate"))
            if (!v->as_bool())
                throw std::runtime_error("unsupported config: attn_output_gate=false");

        if (const auto *lt = tc.opt("layer_types"))
        {
            for (size_t i = 0; i < lt->size(); ++i)
                c.layer_types.push_back((*lt)[i].as_str());
        }
        else
        { // configuration_qwen3_5.py __post_init__: (i+1) % full_attention_interval
            int64_t interval = geti("full_attention_interval", 4);
            for (int64_t i = 0; i < c.num_hidden_layers; ++i)
                c.layer_types.push_back(((i + 1) % interval) ? "linear_attention"
                                                            : "full_attention");
        }
        if (int64_t(c.layer_types.size()) != c.num_hidden_layers)
            throw std::runtime_error("layer_types length mismatch");
        for (const auto &t : c.layer_types)
            if (t != "linear_attention" && t != "full_attention")
                throw std::runtime_error("unsupported layer type: " + t);

        // rope_parameters: rope_type default; theta; partial factor may live inside
        // rope_parameters, at the text-config top level, or fall back to the 0.25
        // BC default (configuration_qwen3_5.py __post_init__)
        double prf = 0.25;
        bool have_prf = false;
        if (const minijson::Value *rp = tc.opt("rope_parameters"))
        {
            if (const auto *v = rp->opt("rope_type"))
                if (v->as_str() != "default")
                    throw std::runtime_error("unsupported rope_type: " + v->as_str());
            if (const auto *v = rp->opt("rope_theta"))
                c.rope_theta = v->as_double();
            if (const auto *v = rp->opt("partial_rotary_factor"))
            {
                prf = v->as_double();
                have_prf = true;
            }
        }
        else if (const auto *v = tc.opt("rope_theta"))
            c.rope_theta = v->as_double();
        if (!have_prf)
            if (const auto *v = tc.opt("partial_rotary_factor"))
                prf = v->as_double();
        c.partial_rotary_factor = prf;

        if (c.rot_dim() < 2 || c.rot_dim() % 2 || c.rot_dim() > c.head_dim)
            throw std::runtime_error("invalid rotary dim");
        if (c.linear_num_value_heads % c.linear_num_key_heads)
            throw std::runtime_error("linear_num_value_heads must be a multiple of "
                                     "linear_num_key_heads");
        if (c.num_attention_heads % c.num_key_value_heads)
            throw std::runtime_error("num_attention_heads must be a multiple of "
                                     "num_key_value_heads");
        return c;
    }

    // ---------------------------------------------------------------- weights

    struct LayerWeights
    {
        const st::Tensor *input_ln = nullptr, *post_attn_ln = nullptr;
        // full_attention layers
        const st::Tensor *q_proj = nullptr, *k_proj = nullptr, *v_proj = nullptr,
                         *o_proj = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        // linear_attention layers (gated DeltaNet)
        const st::Tensor *in_qkv = nullptr, *in_z = nullptr, *in_b = nullptr,
                         *in_a = nullptr, *conv_w = nullptr, *A_log = nullptr,
                         *dt_bias = nullptr, *gdn_norm = nullptr, *gdn_out = nullptr;
        // dense MLP
        const st::Tensor *gate = nullptr, *up = nullptr, *down = nullptr;
        // MoE — packed 3D runtime layout (experts.gate_up_proj [E,2I,H] /
        // experts.down_proj [E,H,I]) or the split per-expert serialization
        // (experts.{e}.gate_proj/up_proj/down_proj.weight); transformers'
        // checkpoint conversion makes them equivalent (gate rows first).
        const st::Tensor *router = nullptr, *experts_gate_up = nullptr,
                         *experts_down = nullptr;
        std::vector<const st::Tensor *> exp_gate, exp_up, exp_down;
        const st::Tensor *shared_gate = nullptr, *shared_up = nullptr,
                         *shared_down = nullptr, *shared_expert_gate = nullptr;
    };

    struct Weights
    {
        const st::Tensor *embed = nullptr;
        const st::Tensor *final_norm = nullptr;
        const st::Tensor *lm_head = nullptr; // null => tied to embed
        std::vector<LayerWeights> layers;
        std::string prefix;
    };

    inline void check_shape(const st::Tensor &t, std::vector<int64_t> want)
    {
        if (t.shape != want)
        {
            std::string msg = t.name + ": shape [";
            for (auto s : t.shape)
                msg += std::to_string(s) + ",";
            msg += "] expected [";
            for (auto s : want)
                msg += std::to_string(s) + ",";
            msg += "]";
            throw std::runtime_error(msg);
        }
    }

    inline void bind_moe_mlp(hf::ModelFiles &mf, const Config &c, const std::string &lp,
                             LayerWeights &lw)
    {
        const int64_t H = c.hidden_size, E = c.num_experts, Im = c.moe_intermediate_size;
        auto T = [&](const std::string &n) -> const st::Tensor *
        { return &mf.tensor(lp + n); };
        lw.router = T("mlp.gate.weight");
        check_shape(*lw.router, {E, H});
        if (mf.has(lp + "mlp.experts.gate_up_proj"))
        { // packed 3D layout
            lw.experts_gate_up = T("mlp.experts.gate_up_proj");
            lw.experts_down = T("mlp.experts.down_proj");
            check_shape(*lw.experts_gate_up, {E, 2 * Im, H});
            check_shape(*lw.experts_down, {E, H, Im});
        }
        else
        { // split per-expert serialization
            for (int64_t e = 0; e < E; ++e)
            {
                std::string ep = "mlp.experts." + std::to_string(e) + ".";
                lw.exp_gate.push_back(T(ep + "gate_proj.weight"));
                lw.exp_up.push_back(T(ep + "up_proj.weight"));
                lw.exp_down.push_back(T(ep + "down_proj.weight"));
                check_shape(*lw.exp_gate.back(), {Im, H});
                check_shape(*lw.exp_up.back(), {Im, H});
                check_shape(*lw.exp_down.back(), {H, Im});
            }
        }
        lw.shared_gate = T("mlp.shared_expert.gate_proj.weight");
        lw.shared_up = T("mlp.shared_expert.up_proj.weight");
        lw.shared_down = T("mlp.shared_expert.down_proj.weight");
        lw.shared_expert_gate = T("mlp.shared_expert_gate.weight");
        check_shape(*lw.shared_gate, {c.shared_expert_intermediate_size, H});
        check_shape(*lw.shared_up, {c.shared_expert_intermediate_size, H});
        check_shape(*lw.shared_down, {H, c.shared_expert_intermediate_size});
        check_shape(*lw.shared_expert_gate, {1, H});
    }

    inline Weights bind_weights(hf::ModelFiles &mf, const Config &c)
    {
        Weights w;
        for (const char *p : {"model.language_model.", "language_model.", "model.", ""})
        {
            if (mf.has(std::string(p) + "embed_tokens.weight"))
            {
                w.prefix = p;
                break;
            }
        }
        if (w.prefix.empty() && !mf.has("embed_tokens.weight"))
            throw std::runtime_error("cannot find embed_tokens.weight under any known prefix");

        const int64_t H = c.hidden_size, D = c.head_dim;
        const int64_t nq = c.num_attention_heads, nkv = c.num_key_value_heads;
        const int64_t Vd = c.gdn_value_dim(), Cd = c.gdn_conv_dim();
        const int64_t nvh = c.linear_num_value_heads, dv = c.linear_value_head_dim;

        w.embed = &mf.tensor(w.prefix + "embed_tokens.weight");
        check_shape(*w.embed, {c.vocab_size, H});
        w.final_norm = &mf.tensor(w.prefix + "norm.weight");
        check_shape(*w.final_norm, {H});
        if (!c.tie_word_embeddings)
        {
            w.lm_head = &mf.tensor("lm_head.weight");
            check_shape(*w.lm_head, {c.vocab_size, H});
        }

        for (int64_t i = 0; i < c.num_hidden_layers; ++i)
        {
            std::string lp = w.prefix + "layers." + std::to_string(i) + ".";
            LayerWeights lw{};
            auto T = [&](const std::string &n) -> const st::Tensor *
            { return &mf.tensor(lp + n); };
            lw.input_ln = T("input_layernorm.weight");
            lw.post_attn_ln = T("post_attention_layernorm.weight");
            check_shape(*lw.input_ln, {H});
            check_shape(*lw.post_attn_ln, {H});
            if (c.layer_is_linear(i))
            {
                lw.in_qkv = T("linear_attn.in_proj_qkv.weight");
                lw.in_z = T("linear_attn.in_proj_z.weight");
                lw.in_b = T("linear_attn.in_proj_b.weight");
                lw.in_a = T("linear_attn.in_proj_a.weight");
                lw.conv_w = T("linear_attn.conv1d.weight");
                lw.A_log = T("linear_attn.A_log");
                lw.dt_bias = T("linear_attn.dt_bias");
                lw.gdn_norm = T("linear_attn.norm.weight");
                lw.gdn_out = T("linear_attn.out_proj.weight");
                check_shape(*lw.in_qkv, {Cd, H});
                check_shape(*lw.in_z, {Vd, H});
                check_shape(*lw.in_b, {nvh, H});
                check_shape(*lw.in_a, {nvh, H});
                check_shape(*lw.conv_w, {Cd, 1, c.linear_conv_kernel_dim});
                check_shape(*lw.A_log, {nvh});
                check_shape(*lw.dt_bias, {nvh});
                check_shape(*lw.gdn_norm, {dv});
                check_shape(*lw.gdn_out, {H, Vd});
            }
            else
            {
                lw.q_proj = T("self_attn.q_proj.weight");
                lw.k_proj = T("self_attn.k_proj.weight");
                lw.v_proj = T("self_attn.v_proj.weight");
                lw.o_proj = T("self_attn.o_proj.weight");
                lw.q_norm = T("self_attn.q_norm.weight");
                lw.k_norm = T("self_attn.k_norm.weight");
                check_shape(*lw.q_proj, {nq * D * 2, H}); // query|gate interleaved per head
                check_shape(*lw.k_proj, {nkv * D, H});
                check_shape(*lw.v_proj, {nkv * D, H});
                check_shape(*lw.o_proj, {H, nq * D});
                check_shape(*lw.q_norm, {D});
                check_shape(*lw.k_norm, {D});
            }
            if (c.moe())
            {
                bind_moe_mlp(mf, c, lp, lw);
            }
            else
            {
                lw.gate = T("mlp.gate_proj.weight");
                lw.up = T("mlp.up_proj.weight");
                lw.down = T("mlp.down_proj.weight");
                check_shape(*lw.gate, {c.intermediate_size, H});
                check_shape(*lw.up, {c.intermediate_size, H});
                check_shape(*lw.down, {H, c.intermediate_size});
            }
            w.layers.push_back(lw);
        }
        return w;
    }

    // ---------------------------------------------------------------- math kernels

    // Y[t,o] = sum_i W[o,i] * X[t,i].  W is a checkpoint tensor [out,in]
    // (bf16/f32), converted to f64 row by row. Parallel over output rows only;
    // the reduction per output element is simd::dot8 — the fixed 8-lane
    // fma-blocked order (AVX-512 or its bit-identical scalar execution) ->
    // deterministic across thread counts, ISAs and platforms.
    //
    // dt != F64: weights are rounded to the storage dtype after conversion
    // (identity for bf16-stored tensors in bf16 mode; the from_pretrained load
    // cast otherwise) and each output element is rounded once after the
    // f64 accumulation — nn.Linear semantics with an ideal accumulator.
    // gemm register tile shapes. Rows divide the expensive x traffic (each x
    // cache line is reused by R output rows), columns amortize the w stream;
    // R*C + C + 1 zmm registers must fit in 32. Zen 5 sweep across
    // (4,2)/(8,2)/(10,2)/(8,3)/(6,4)/(4,5)/(4,6)/(5,5): 5x5 fastest for
    // prefill-sized T, 8x3 for the tiny-T MoE expert gemms (C must not exceed
    // T or the tile never engages; 8 divides the expert row counts). The
    // shape choice never affects results — every output element keeps dot8's
    // chain under any tiling (verified bitwise across the whole sweep).
    constexpr int64_t GEMM_TILE_RMAX = 8; // wbuf rows (max over shapes)

    // one R-row block of the gemm: convert rows [o0, o0+nr), then the RxC
    // register tile over token groups with dot8 fallbacks on every edge —
    // all paths produce the same bits (each output element keeps dot8's chain)
    template <int R, int C>
    inline void gemm_rows(const st::Tensor &W, int64_t base, const double *X, double *Y,
                          int64_t T, int64_t in, int64_t out, int64_t o0, int64_t nr,
                          double *wbuf, prec::Dtype dt)
    {
        const double *wr[R];
        for (int64_t r = 0; r < nr; ++r)
        {
            double *w = wbuf + r * in;
            st::to_f64(W, base + (o0 + r) * in, in, w);
            if (dt != prec::Dtype::F64)
                for (int64_t i = 0; i < in; ++i)
                    w[i] = prec::round_act(dt, w[i]);
            wr[r] = w;
        }
        int64_t t = 0;
#if defined(__AVX512F__)
        if (nr == R && !simd::force_scalar())
        {
            // i-panel-blocked whole-block driver: w panel L1-resident across
            // token groups, accumulators parked between panels — bitwise-
            // identical to per-group dot8 tiles (see simd.hpp)
            static thread_local std::vector<double> park, res;
            const int64_t ngroups = (T + C - 1) / C;
            if (int64_t(park.size()) < ngroups * R * C * 8)
                park.resize(size_t(ngroups * R * C * 8));
            if (int64_t(res.size()) < R * T)
                res.resize(size_t(R * T));
            simd::dot8_block_panel_avx512<R, C>(wr, X, T, in, res.data(), park.data());
            for (int64_t r = 0; r < R; ++r)
                for (int64_t tt = 0; tt < T; ++tt)
                    Y[tt * out + o0 + r] = prec::round_act(dt, res[size_t(r * T + tt)]);
            t = T;
        }
#endif
        for (; t < T; ++t) // short row blocks / scalar mode
            for (int64_t r = 0; r < nr; ++r)
                Y[t * out + o0 + r] =
                    prec::round_act(dt, simd::dot8(wr[r], X + t * in, in));
    }

    template <int R, int C>
    inline void gemm_blocks_serial(const st::Tensor &W, int64_t base, const double *X,
                                   double *Y, int64_t T, int64_t in, int64_t out,
                                   double *wbuf, prec::Dtype dt)
    {
        for (int64_t ob = 0; ob < (out + R - 1) / R; ++ob)
            gemm_rows<R, C>(W, base, X, Y, T, in, out, ob * R,
                            std::min<int64_t>(R, out - ob * R), wbuf, dt);
    }

    inline void gemm_slice(const st::Tensor &W, int64_t base, const double *X, double *Y,
                           int64_t T, int64_t in, int64_t out,
                           prec::Dtype dt = prec::Dtype::F64)
    {
#pragma omp parallel
        {
            // persistent per-worker scratch: no allocation/zero-fill churn in
            // the thousands of parallel regions a forward opens
            static thread_local std::vector<double> wbuf;
            if (int64_t(wbuf.size()) < GEMM_TILE_RMAX * in)
                wbuf.resize(size_t(GEMM_TILE_RMAX * in));
            // static measured faster than dynamic here (the dequeue counter
            // costs more than the tail imbalance saves); the assignment of
            // blocks to threads never affects results either way
            if (T >= 5)
            {
#pragma omp for schedule(static)
                for (int64_t ob = 0; ob < (out + 4) / 5; ++ob)
                    gemm_rows<5, 5>(W, base, X, Y, T, in, out, ob * 5,
                                    std::min<int64_t>(5, out - ob * 5), wbuf.data(), dt);
            }
            else
            {
#pragma omp for schedule(static)
                for (int64_t ob = 0; ob < (out + 7) / 8; ++ob)
                    gemm_rows<8, 3>(W, base, X, Y, T, in, out, ob * 8,
                                    std::min<int64_t>(8, out - ob * 8), wbuf.data(), dt);
            }
        }
    }

    // fully serial gemm for small per-expert problems — no OpenMP region
    // (thousands of tiny regions per MoE forward otherwise thrash the GOMP
    // barrier/futex path); bitwise-identical to gemm_slice. wbuf must hold
    // GEMM_TILE_RMAX * in doubles.
    inline void gemm_slice_serial(const st::Tensor &W, int64_t base, const double *X,
                                  double *Y, int64_t T, int64_t in, int64_t out,
                                  double *wbuf, prec::Dtype dt)
    {
        if (T >= 5)
            gemm_blocks_serial<5, 5>(W, base, X, Y, T, in, out, wbuf, dt);
        else
            gemm_blocks_serial<8, 3>(W, base, X, Y, T, in, out, wbuf, dt);
    }

    inline void gemm(const st::Tensor &W, const double *X, double *Y, int64_t T, int64_t in,
                     int64_t out, prec::Dtype dt = prec::Dtype::F64)
    {
        check_shape(const_cast<st::Tensor &>(W), {out, in});
        gemm_slice(W, 0, X, Y, T, in, out, dt);
    }

    // load a small checkpoint vector as f64, rounded to the storage dtype
    inline void load_vec(const st::Tensor &t, int64_t base, int64_t n, double *dst,
                         prec::Dtype dt)
    {
        st::to_f64(t, base, n, dst);
        if (dt != prec::Dtype::F64)
            for (int64_t i = 0; i < n; ++i)
                dst[i] = prec::round_act(dt, dst[i]);
    }

    inline double silu(double x) { return x / (1.0 + fmath::exp(-x)); }
    inline double sigmoid(double x) { return 1.0 / (1.0 + fmath::exp(-x)); }
    // torch F.softplus (beta=1, threshold=20): x > 20 ? x : log1p(exp(x))
    inline double softplus(double x) { return x > 20.0 ? x : fmath::log1p(fmath::exp(x)); }

    // Qwen3_5RMSNorm (modeling_qwen3_5.py L740-757), zero-centered weight:
    //   y = (x * rsqrt(mean(x^2) + eps)) * (1 + w)
    // Stock HF computes the whole chain in f32 even in an f64 run (`x.float()`,
    // `weight.float()`, `.type_as(x)`): f32_compat replicates that placement.
    // dt != F64: internals stay exact f64 (stock's f32 upcast canonicalized
    // upward, as with softmax) and the output rounds once at `.type_as(x)`;
    // `w` must already hold storage-rounded values.
    // Row-parallel; in-place safe (Y may alias X).
    inline void rmsnorm1p_rows(const double *X, const double *w, double eps, double *Y,
                               int64_t rows, int64_t dim, bool f32_compat = false,
                               prec::Dtype dt = prec::Dtype::F64)
    {
#pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < rows; ++r)
        {
            const double *x = X + r * dim;
            double *y = Y + r * dim;
            if (f32_compat)
            {
                float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                int64_t i = 0;
                for (; i + 4 <= dim; i += 4)
                {
                    float x0 = float(x[i]), x1 = float(x[i + 1]);
                    float x2 = float(x[i + 2]), x3 = float(x[i + 3]);
                    b0 += x0 * x0;
                    b1 += x1 * x1;
                    b2 += x2 * x2;
                    b3 += x3 * x3;
                }
                float ftail = 0;
                for (; i < dim; ++i)
                {
                    float xi = float(x[i]);
                    ftail += xi * xi;
                }
                float ms = (((b0 + b1) + (b2 + b3)) + ftail) / float(dim) + float(eps);
                float r5 = 1.0f / std::sqrt(ms);
                for (i = 0; i < dim; ++i)
                    y[i] = double((float(x[i]) * r5) * (1.0f + float(w[i])));
                continue;
            }
            double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            int64_t i = 0;
            for (; i + 4 <= dim; i += 4)
            {
                a0 += x[i] * x[i];
                a1 += x[i + 1] * x[i + 1];
                a2 += x[i + 2] * x[i + 2];
                a3 += x[i + 3] * x[i + 3];
            }
            double tail = 0;
            for (; i < dim; ++i)
                tail += x[i] * x[i];
            double ms = (((a0 + a1) + (a2 + a3)) + tail) / double(dim) + eps;
            double r5 = 1.0 / std::sqrt(ms);
            for (i = 0; i < dim; ++i)
                y[i] = prec::round_act(dt, (x[i] * r5) * (1.0 + w[i]));
        }
    }

    // Qwen3_5RMSNormGated (L189-204), the GDN output norm over head_v_dim rows:
    //   xh = x * rsqrt(mean(x^2) + eps); y = (w * xh) * silu(z)
    // (plain weight — ones-initialized, NOT zero-centered). Stock f64 run: the
    // norm chain is f32 (`.to(torch.float32)` + `.to(input_dtype)` round-trip),
    // the weight multiply is f64, and the gate goes through f32
    // (`F.silu(gate.to(torch.float32))`) before an f64-promoting multiply.
    // dt != F64 materializations: xh at `.to(input_dtype)`, w*xh (one op),
    // silu(gate) is an f32 tensor (rnd32 of the exact silu of the f32-cast
    // gate), the product promotes to f32, and `.to(input_dtype)` rounds last.
    inline void rmsnorm_gated_rows(const double *X, const double *w, const double *Z,
                                   double eps, double *Y, int64_t rows, int64_t dim,
                                   bool f32_compat = false,
                                   prec::Dtype dt = prec::Dtype::F64)
    {
        const bool lp = dt != prec::Dtype::F64;
#pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < rows; ++r)
        {
            const double *x = X + r * dim;
            const double *z = Z + r * dim;
            double *y = Y + r * dim;
            if (f32_compat)
            {
                float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                int64_t i = 0;
                for (; i + 4 <= dim; i += 4)
                {
                    float x0 = float(x[i]), x1 = float(x[i + 1]);
                    float x2 = float(x[i + 2]), x3 = float(x[i + 3]);
                    b0 += x0 * x0;
                    b1 += x1 * x1;
                    b2 += x2 * x2;
                    b3 += x3 * x3;
                }
                float ftail = 0;
                for (; i < dim; ++i)
                {
                    float xi = float(x[i]);
                    ftail += xi * xi;
                }
                float ms = (((b0 + b1) + (b2 + b3)) + ftail) / float(dim) + float(eps);
                float r5 = 1.0f / std::sqrt(ms);
                for (i = 0; i < dim; ++i)
                {
                    double xh = double(float(x[i]) * r5); // .to(input_dtype) upcast
                    float zs = float(silu(double(float(z[i])))); // f32 silu of f32 gate
                    y[i] = (w[i] * xh) * double(zs);
                }
                continue;
            }
            double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            int64_t i = 0;
            for (; i + 4 <= dim; i += 4)
            {
                a0 += x[i] * x[i];
                a1 += x[i + 1] * x[i + 1];
                a2 += x[i + 2] * x[i + 2];
                a3 += x[i + 3] * x[i + 3];
            }
            double tail = 0;
            for (; i < dim; ++i)
                tail += x[i] * x[i];
            double ms = (((a0 + a1) + (a2 + a3)) + tail) / double(dim) + eps;
            double r5 = 1.0 / std::sqrt(ms);
            if (!lp)
            {
                for (i = 0; i < dim; ++i)
                    y[i] = (w[i] * (x[i] * r5)) * silu(z[i]);
            }
            else
            {
                for (i = 0; i < dim; ++i)
                {
                    const double xh = prec::round_act(dt, x[i] * r5);
                    const double a = prec::round_act(dt, w[i] * xh);
                    const double zs =
                        prec::round_f32(silu(prec::round_f32(z[i])));
                    y[i] = prec::round_act(dt, prec::round_f32(a * zs));
                }
            }
        }
    }

    // ---------------------------------------------------------------- rope

    struct RopeTable
    {
        int64_t rot = 0;              // rotary dims (= 2 * freqs per position)
        std::vector<double> cos, sin; // [T, rot/2]
    };

    // Qwen3_5TextRotaryEmbedding (L97-186): inv_freq[j] = theta^(-2j/rot),
    // j in [0, rot/2); rot = int(head_dim * partial_rotary_factor). Text path:
    // all three mrope position channels equal arange(T), so the interleaved
    // mrope reassembly (apply_interleaved_mrope, L171-186) is the identity and
    // the table reduces to standard RoPE at positions 0..T-1.
    // Stock HF computes inv_freq and cos/sin in f32 even in an f64 run
    // (`.float()` at L157-163 under a forced-f32 autocast region); pure mode
    // computes them in f64, f32_compat replicates the f32 chain.
    // dt != F64 replicates the stock materialization chain: f32 inv_freq buffer,
    // freqs = rnd32(pos * inv_freq), cos/sin round to storage at `.to(x.dtype)`.
    inline RopeTable build_rope_table(const Config &c, int64_t T, bool f32_compat = false,
                                      prec::Dtype dt = prec::Dtype::F64)
    {
        RopeTable rt;
        const int64_t rot = c.rot_dim(), half = rot / 2;
        rt.rot = rot;
        rt.cos.resize(size_t(T * half));
        rt.sin.resize(size_t(T * half));

        if (dt != prec::Dtype::F64)
        {
            std::vector<float> inv32(static_cast<size_t>(half));
            for (int64_t j = 0; j < half; ++j)
            {
                float e = float(2 * j) / float(rot);
                float pw = float(fmath::pow(double(float(c.rope_theta)), double(e)));
                inv32[size_t(j)] = 1.0f / pw;
            }
            for (int64_t t = 0; t < T; ++t)
                for (int64_t j = 0; j < half; ++j)
                {
                    float ang = float(t) * inv32[size_t(j)];
                    rt.cos[size_t(t * half + j)] = prec::round_act(dt, fmath::cos(double(ang)));
                    rt.sin[size_t(t * half + j)] = prec::round_act(dt, fmath::sin(double(ang)));
                }
            return rt;
        }

        std::vector<double> inv_freq(static_cast<size_t>(half));
        for (int64_t j = 0; j < half; ++j)
            inv_freq[size_t(j)] = 1.0 / fmath::pow(c.rope_theta, double(2 * j) / double(rot));
        if (f32_compat)
        {
            std::vector<float> inv32(static_cast<size_t>(half));
            for (int64_t j = 0; j < half; ++j)
                inv32[size_t(j)] = float(inv_freq[size_t(j)]);
            for (int64_t t = 0; t < T; ++t)
                for (int64_t j = 0; j < half; ++j)
                {
                    float ang = float(t) * inv32[size_t(j)];
                    rt.cos[size_t(t * half + j)] = double(float(fmath::cos(double(ang))));
                    rt.sin[size_t(t * half + j)] = double(float(fmath::sin(double(ang))));
                }
            return rt;
        }
        for (int64_t t = 0; t < T; ++t)
            for (int64_t j = 0; j < half; ++j)
            {
                double ang = double(t) * inv_freq[size_t(j)];
                rt.cos[size_t(t * half + j)] = fmath::cos(ang);
                rt.sin[size_t(t * half + j)] = fmath::sin(ang);
            }
        return rt;
    }

    // Partial rope over one head vector (apply_rotary_pos_emb, L566-609):
    // the first `rot` dims rotate (rotate_half pairs (j, j+rot/2)), dims
    // rot..head_dim pass through untouched.
    // dt != F64: torch materializes (x*cos), (rotate_half(x)*sin) and their sum
    // as three separate tensor ops — three roundings per element.
    inline void apply_rope(double *x, const RopeTable &rt, int64_t t,
                           prec::Dtype dt = prec::Dtype::F64)
    {
        const int64_t half = rt.rot / 2;
        const double *co = &rt.cos[size_t(t * half)];
        const double *si = &rt.sin[size_t(t * half)];
        if (dt != prec::Dtype::F64)
        {
            for (int64_t j = 0; j < half; ++j)
            {
                double lo = x[j], hi = x[j + half];
                x[j] = prec::round_act(dt, prec::round_act(dt, lo * co[j]) +
                                               prec::round_act(dt, -hi * si[j]));
                x[j + half] = prec::round_act(dt, prec::round_act(dt, hi * co[j]) +
                                                      prec::round_act(dt, lo * si[j]));
            }
            return;
        }
        for (int64_t j = 0; j < half; ++j)
        {
            double lo = x[j], hi = x[j + half];
            x[j] = lo * co[j] - hi * si[j];
            x[j + half] = hi * co[j] + lo * si[j];
        }
    }

    // ------------------------------------------------- gated DeltaNet (linear attention)

    // l2norm (L242-245, FLA-aligned): x * rsqrt(sum(x^2) + 1e-6), over one head
    // vector. Runs in the input dtype (f64 here) — NOT one of stock's f32 sites.
    // dt != F64: stock runs it on storage-dtype tensors; materializations are
    // x*x (per element), the sum (one rounding), +eps, rsqrt, and x*inv.
    inline void l2norm_vec(double *x, int64_t dim, prec::Dtype dt = prec::Dtype::F64)
    {
        if (dt == prec::Dtype::F64)
        {
            double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            int64_t i = 0;
            for (; i + 4 <= dim; i += 4)
            {
                a0 += x[i] * x[i];
                a1 += x[i + 1] * x[i + 1];
                a2 += x[i + 2] * x[i + 2];
                a3 += x[i + 3] * x[i + 3];
            }
            double tail = 0;
            for (; i < dim; ++i)
                tail += x[i] * x[i];
            const double s = (((a0 + a1) + (a2 + a3)) + tail) + 1e-6;
            const double inv = 1.0 / std::sqrt(s);
            for (i = 0; i < dim; ++i)
                x[i] = x[i] * inv;
            return;
        }
        auto rnd = [dt](double v)
        { return prec::round_act(dt, v); };
        double acc = 0; // torch reduction: one rounding for the sum
        for (int64_t i = 0; i < dim; ++i)
            acc += rnd(x[i] * x[i]);
        const double s = rnd(rnd(acc) + 1e-6);
        const double inv = rnd(1.0 / std::sqrt(s));
        for (int64_t i = 0; i < dim; ++i)
            x[i] = rnd(x[i] * inv);
    }

    // One head's chunked gated delta rule — torch_chunk_gated_delta_rule
    // (L248-326) op for op, ragged final chunk (bitwise-identical to HF's
    // zero-padding: padded rows carry k=v=beta=q=0 and contribute exact zeros).
    // q/k are the per-head vectors AFTER l2norm, q additionally scaled by
    // 1/sqrt(dk); g/beta per position. Real=float replicates stock's f32 scan
    // (the hard `.to(torch.float32)` at L264-266) for --hf-f32-compat; the Rnd
    // hook rounds each tensor-materialization for --dtype modes (identity in
    // pure mode).
    struct FmathExp
    {
        double operator()(double v) const { return fmath::exp(v); }
    };

    template <typename Real, typename Rnd, typename ExpFn = FmathExp>
    inline void gdn_head_chunked(const Real *q, const Real *k, const Real *v,
                                 const Real *g, const Real *beta, int64_t T,
                                 int64_t dk, int64_t dv, Real *out, Rnd rnd,
                                 ExpFn expfn = {})
    {
        constexpr int64_t C = 64; // HF chunk_size
        // dk-dot reductions use the oracle's fixed 8-lane fma order on the f64
        // paths; the f32 compat scan keeps its original sequential-float order
        auto dot = [](const Real *a, const Real *b, int64_t nn) -> Real
        {
            if constexpr (std::is_same_v<Real, double>)
                return simd::dot8(a, b, nn);
            else
            {
                Real acc = 0;
                for (int64_t d = 0; d < nn; ++d)
                    acc += a[d] * b[d];
                return acc;
            }
        };
        std::vector<Real> S(size_t(dk * dv), Real(0));
        std::vector<Real> gc(C), gexp(C), dec(C * C), Tm(C * C), U(C * dv), kcd(C * dk);
        std::vector<Real> kbeta(C * dk), vbeta(C * dv), attnc(C * C), vnew(C * dv);
        std::vector<Real> kbg(C * dk), qg(C * dk), kw(C * dk), row(C);
        std::vector<Real> acc_e(size_t(std::max(dv, dk))), acc2_e(static_cast<size_t>(dv)),
            Sadd(size_t(dk * dv));

        for (int64_t c0 = 0; c0 < T; c0 += C)
        {
            const int64_t n = std::min(C, T - c0);
            // within-chunk cumulative decay (g.cumsum(-1), L290) + its exp (used
            // by k_cumdecay and attn_inter, L299/L314)
            for (int64_t i = 0; i < n; ++i)
            {
                gc[size_t(i)] = rnd(g[c0 + i] + (i ? gc[size_t(i - 1)] : Real(0)));
                gexp[size_t(i)] = rnd(Real(expfn(double(gc[size_t(i)]))));
            }
            // decay_mask[i][j] = exp(gc_i - gc_j), j <= i (L291)
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j)
                    dec[size_t(i * C + j)] =
                        j <= i ? rnd(Real(expfn(double(rnd(gc[size_t(i)] - gc[size_t(j)])))))
                               : Real(0);
            // k_beta / v_beta (L280-281); k_beta * exp(gc) (L299); q * exp(gc) (L314)
            for (int64_t i = 0; i < n; ++i)
            {
                const Real b = beta[c0 + i];
                for (int64_t d = 0; d < dk; ++d)
                {
                    const Real kb = rnd(k[(c0 + i) * dk + d] * b);
                    kbeta[size_t(i * dk + d)] = kb;
                    kbg[size_t(i * dk + d)] = rnd(kb * gexp[size_t(i)]);
                    qg[size_t(i * dk + d)] = rnd(q[(c0 + i) * dk + d] * gexp[size_t(i)]);
                }
                for (int64_t d = 0; d < dv; ++d)
                    vbeta[size_t(i * dv + d)] = rnd(v[(c0 + i) * dv + d] * b);
            }
            // Tm = -(k_beta @ k^T * decay), strictly lower (L292)
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j)
                {
                    if (j >= i)
                    {
                        Tm[size_t(i * C + j)] = Real(0);
                        continue;
                    }
                    const Real acc = dot(&kbeta[size_t(i * dk)], &k[(c0 + j) * dk], dk);
                    Tm[size_t(i * C + j)] = rnd(-(rnd(rnd(acc) * dec[size_t(i * C + j)])));
                }
            // forward substitution (L293-296): row_i += row_i . Tm[:i,:i]
            // (j-outer form; per-col order over j is unchanged)
            for (int64_t i = 1; i < n; ++i)
            {
                for (int64_t col = 0; col < i; ++col)
                    row[size_t(col)] = 0;
                for (int64_t j = 0; j < i; ++j)
                {
                    const Real rj = Tm[size_t(i * C + j)];
                    for (int64_t col = 0; col < i; ++col)
                        row[size_t(col)] += rnd(rj * Tm[size_t(j * C + col)]);
                }
                for (int64_t col = 0; col < i; ++col)
                    Tm[size_t(i * C + col)] =
                        rnd(Tm[size_t(i * C + col)] + rnd(row[size_t(col)]));
            }
            for (int64_t i = 0; i < n; ++i)
                Tm[size_t(i * C + i)] = rnd(Tm[size_t(i * C + i)] + Real(1)); // + I (L297)
            // U = Tm @ v_beta; k_cumdecay = Tm @ (k_beta * exp(gc)) (L298-299)
            // (j-outer; per-element order over j unchanged, contiguous inner)
            for (int64_t i = 0; i < n; ++i)
            {
                for (int64_t e = 0; e < dv; ++e)
                    acc_e[size_t(e)] = 0;
                for (int64_t j = 0; j <= i; ++j)
                {
                    const Real tij = Tm[size_t(i * C + j)];
                    const Real *vb = &vbeta[size_t(j * dv)];
                    for (int64_t e = 0; e < dv; ++e)
                        acc_e[size_t(e)] += tij * vb[e];
                }
                for (int64_t e = 0; e < dv; ++e)
                    U[size_t(i * dv + e)] = rnd(acc_e[size_t(e)]);
                for (int64_t d = 0; d < dk; ++d)
                    acc_e[size_t(d)] = 0;
                for (int64_t j = 0; j <= i; ++j)
                {
                    const Real tij = Tm[size_t(i * C + j)];
                    const Real *kb = &kbg[size_t(j * dk)];
                    for (int64_t d = 0; d < dk; ++d)
                        acc_e[size_t(d)] += tij * kb[d];
                }
                for (int64_t d = 0; d < dk; ++d)
                    kcd[size_t(i * dk + d)] = rnd(acc_e[size_t(d)]);
            }
            // attn_c[i][j] = (q_i . k_j) * decay[i][j], j <= i (L311)
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j <= i; ++j)
                {
                    const Real acc = dot(&q[(c0 + i) * dk], &k[(c0 + j) * dk], dk);
                    attnc[size_t(i * C + j)] = rnd(rnd(acc) * dec[size_t(i * C + j)]);
                }
            // v_new = U - k_cumdecay @ S (L312-313); out (L314-315)
            // (d-/j-outer; per-element reduction orders unchanged)
            for (int64_t i = 0; i < n; ++i)
            {
                for (int64_t e = 0; e < dv; ++e)
                    acc_e[size_t(e)] = 0;
                for (int64_t d = 0; d < dk; ++d)
                {
                    const Real kc = kcd[size_t(i * dk + d)];
                    const Real *Sr = &S[size_t(d * dv)];
                    for (int64_t e = 0; e < dv; ++e)
                        acc_e[size_t(e)] += kc * Sr[e];
                }
                for (int64_t e = 0; e < dv; ++e)
                    vnew[size_t(i * dv + e)] =
                        rnd(U[size_t(i * dv + e)] - rnd(acc_e[size_t(e)]));
            }
            for (int64_t i = 0; i < n; ++i)
            {
                for (int64_t e = 0; e < dv; ++e)
                {
                    acc_e[size_t(e)] = 0;
                    acc2_e[size_t(e)] = 0;
                }
                for (int64_t d = 0; d < dk; ++d)
                {
                    const Real qgd = qg[size_t(i * dk + d)];
                    const Real *Sr = &S[size_t(d * dv)];
                    for (int64_t e = 0; e < dv; ++e)
                        acc_e[size_t(e)] += qgd * Sr[e];
                }
                for (int64_t j = 0; j <= i; ++j)
                {
                    const Real aij = attnc[size_t(i * C + j)];
                    const Real *vn = &vnew[size_t(j * dv)];
                    for (int64_t e = 0; e < dv; ++e)
                        acc2_e[size_t(e)] += aij * vn[e];
                }
                for (int64_t e = 0; e < dv; ++e)
                    out[(c0 + i) * dv + e] = rnd(rnd(acc_e[size_t(e)]) + rnd(acc2_e[size_t(e)]));
            }
            // state update (L316-319): S = S*exp(g_last) + (k * exp(g_last - gc))^T @ v_new
            const Real gl = gc[size_t(n - 1)];
            const Real glexp = rnd(Real(expfn(double(gl))));
            for (int64_t j = 0; j < n; ++j)
            {
                const Real wj = rnd(Real(expfn(double(rnd(gl - gc[size_t(j)])))));
                for (int64_t d = 0; d < dk; ++d)
                    kw[size_t(j * dk + d)] = rnd(k[(c0 + j) * dk + d] * wj);
            }
            for (int64_t x = 0; x < dk * dv; ++x)
                Sadd[size_t(x)] = 0;
            for (int64_t j = 0; j < n; ++j)
            {
                const Real *vn = &vnew[size_t(j * dv)];
                for (int64_t d = 0; d < dk; ++d)
                {
                    const Real kwd = kw[size_t(j * dk + d)];
                    Real *Sa = &Sadd[size_t(d * dv)];
                    for (int64_t e = 0; e < dv; ++e)
                        Sa[e] += kwd * vn[e];
                }
            }
            for (int64_t x = 0; x < dk * dv; ++x)
                S[size_t(x)] = rnd(rnd(S[size_t(x)] * glexp) + rnd(Sadd[size_t(x)]));
        }
    }

    // One head's sequential (recurrent) gated delta rule —
    // torch_recurrent_gated_delta_rule (L329-370). Algebraically identical to
    // the chunked form; used as an internal cross-check (--gdn recurrent).
    template <typename Real, typename Rnd>
    inline void gdn_head_recurrent(const Real *q, const Real *k, const Real *v,
                                   const Real *g, const Real *beta, int64_t T,
                                   int64_t dk, int64_t dv, Real *out, Rnd rnd)
    {
        std::vector<Real> S(size_t(dk * dv), Real(0)), kv(static_cast<size_t>(dv));
        for (int64_t t = 0; t < T; ++t)
        {
            const Real gexp = rnd(Real(fmath::exp(double(g[t]))));
            for (int64_t d = 0; d < dk; ++d)
                for (int64_t e = 0; e < dv; ++e)
                    S[size_t(d * dv + e)] = rnd(S[size_t(d * dv + e)] * gexp);
            for (int64_t e = 0; e < dv; ++e)
            {
                Real acc = 0;
                for (int64_t d = 0; d < dk; ++d)
                    acc += S[size_t(d * dv + e)] * k[t * dk + d];
                kv[size_t(e)] = rnd(acc);
            }
            for (int64_t e = 0; e < dv; ++e)
                kv[size_t(e)] = rnd(rnd(v[t * dv + e] - kv[size_t(e)]) * beta[t]);
            for (int64_t d = 0; d < dk; ++d)
                for (int64_t e = 0; e < dv; ++e)
                    S[size_t(d * dv + e)] =
                        rnd(S[size_t(d * dv + e)] + rnd(k[t * dk + d] * kv[size_t(e)]));
            for (int64_t e = 0; e < dv; ++e)
            {
                Real acc = 0;
                for (int64_t d = 0; d < dk; ++d)
                    acc += S[size_t(d * dv + e)] * q[t * dk + d];
                out[t * dv + e] = rnd(acc);
            }
        }
    }

    // ---------------------------------------------------------------- forward

    struct ForwardHooks
    {
        // index convention matches HF output_hidden_states: 0 = embedding,
        // i+1 = output of decoder layer i (i < L-1), L = final-norm output.
        virtual void on_hidden(int64_t /*index*/, const double * /*data*/, int64_t /*width*/) {}
        virtual ~ForwardHooks() = default;
    };

    struct ForwardOptions
    {
        ForwardHooks *hooks = nullptr;
        // Replicate stock HF's hard-coded f32 sites (RMSNorm internals, rope
        // tables, attention softmax, the GDN f32 scan, g/A_log casts, MoE
        // router softmax) instead of pure f64. Default: pure f64.
        bool hf_f32_compat = false;
        // Storage dtype of the executed model (bf16/f16 execution semantics).
        prec::Dtype dtype = prec::Dtype::F64;
        // dtype != F64 only: skip the eager materialization of attention
        // scores/probs (fused-kernel semantics).
        bool attn_flash = false;
        // use the sequential recurrent delta rule instead of HF's chunked one
        // (algebraically identical; numerical cross-check)
        bool gdn_recurrent = false;
        // capture for the MTP head: the PRE-final-norm hidden states [T, H]
        // (llama.cpp's h_nextn — "hidden state before the final output norm")
        std::vector<double> *mtp_hidden_prenorm = nullptr;
    };

    // shared by the backbone and the MTP head's single decoder layer
    struct AttnScratch
    {
        std::vector<double> Q, Gate, K, Vv, O;
        std::vector<std::vector<double>> score;
    };

    // Full-attention token mixer (Qwen3_5Attention, L649-721) on pre-normed
    // input xn [T,H]; writes o_proj output to out [T,H]. Causal, batch 1.
    inline void attention_forward(const Config &c, const st::Tensor &q_proj,
                                  const st::Tensor &k_proj, const st::Tensor &v_proj,
                                  const st::Tensor &o_proj, const st::Tensor &q_norm,
                                  const st::Tensor &k_norm, const double *xn, int64_t T,
                                  const RopeTable &rt, AttnScratch &s, double *out,
                                  bool compat, prec::Dtype dt, bool attn_flash)
    {
        const int64_t H = c.hidden_size, D = c.head_dim;
        const int64_t nq = c.num_attention_heads, nkv = c.num_key_value_heads;
        const int64_t groups = nq / nkv;
        const bool lp = dt != prec::Dtype::F64;
        // head_dim ** -0.5 — python-float scalar (f32 opmath value in lp mode)
        const double scaling = lp ? double(float(1.0 / std::sqrt(double(D))))
                                  : 1.0 / std::sqrt(double(D));

        s.Q.resize(size_t(T * nq * D));
        s.Gate.resize(size_t(T * nq * D));
        s.K.resize(size_t(T * nkv * D));
        s.Vv.resize(size_t(T * nkv * D));
        s.O.resize(size_t(T * nq * D));
#ifdef _OPENMP
        int max_threads = omp_get_max_threads();
#else
        int max_threads = 1;
#endif
        if (int(s.score.size()) < max_threads)
            s.score.assign(size_t(max_threads), std::vector<double>(static_cast<size_t>(T)));
        for (auto &v : s.score)
            if (int64_t(v.size()) < T)
                v.resize(static_cast<size_t>(T));

        // q_proj emits [query | gate] interleaved per head: view [T, nq, 2D],
        // chunk(2, dim=-1) => query = rows h*2D..h*2D+D, gate = h*2D+D..(h+1)*2D
        {
            std::vector<double> QG(size_t(T * nq * 2 * D));
            gemm(q_proj, xn, QG.data(), T, H, nq * 2 * D, dt);
#pragma omp parallel for schedule(static) collapse(2)
            for (int64_t t = 0; t < T; ++t)
                for (int64_t h = 0; h < nq; ++h)
                {
                    std::memcpy(&s.Q[size_t((t * nq + h) * D)],
                                &QG[size_t(t * nq * 2 * D + h * 2 * D)], size_t(D) * 8);
                    std::memcpy(&s.Gate[size_t((t * nq + h) * D)],
                                &QG[size_t(t * nq * 2 * D + h * 2 * D + D)], size_t(D) * 8);
                }
        }
        std::vector<double> nw(static_cast<size_t>(D));
        load_vec(q_norm, 0, D, nw.data(), dt);
        rmsnorm1p_rows(s.Q.data(), nw.data(), c.rms_norm_eps, s.Q.data(), T * nq, D, compat, dt);
#pragma omp parallel for schedule(static) collapse(2)
        for (int64_t t = 0; t < T; ++t)
            for (int64_t h = 0; h < nq; ++h)
                apply_rope(&s.Q[size_t((t * nq + h) * D)], rt, t, dt);

        gemm(k_proj, xn, s.K.data(), T, H, nkv * D, dt);
        load_vec(k_norm, 0, D, nw.data(), dt);
        rmsnorm1p_rows(s.K.data(), nw.data(), c.rms_norm_eps, s.K.data(), T * nkv, D, compat, dt);
#pragma omp parallel for schedule(static) collapse(2)
        for (int64_t t = 0; t < T; ++t)
            for (int64_t g = 0; g < nkv; ++g)
                apply_rope(&s.K[size_t((t * nkv + g) * D)], rt, t, dt);
        gemm(v_proj, xn, s.Vv.data(), T, H, nkv * D, dt);

        // eager attention (L624-646): softmax f32-forced in stock (compat),
        // f64 in pure; masked keys excluded exactly (additive-min-mask
        // equivalence: exp underflows to exact 0)
#pragma omp parallel for schedule(static) collapse(2)
        for (int64_t h = 0; h < nq; ++h)
        {
            for (int64_t tq = 0; tq < T; ++tq)
            {
#ifdef _OPENMP
                double *scores = s.score[size_t(omp_get_thread_num())].data();
#else
                double *scores = s.score[0].data();
#endif
                const int64_t g = h / groups;
                const double *q = &s.Q[size_t((tq * nq + h) * D)];
                double mx = -HUGE_VAL;
                for (int64_t tk = 0; tk <= tq; ++tk)
                {
                    double sc = simd::dot8(q, &s.K[size_t((tk * nkv + g) * D)], D);
                    if (lp && !attn_flash) // eager: matmul out and *scaling materialize
                        sc = prec::round_act(dt, prec::round_act(dt, sc) * scaling);
                    else
                        sc = sc * scaling;
                    scores[tk] = sc;
                    mx = std::max(mx, sc);
                }
                if (compat)
                {
                    // stock: softmax(dtype=float32) — scores cast f32 first (L641)
                    float m32 = -HUGE_VALF;
                    for (int64_t tk = 0; tk <= tq; ++tk)
                        m32 = std::max(m32, float(scores[tk]));
                    float sum32 = 0;
                    for (int64_t tk = 0; tk <= tq; ++tk)
                    {
                        float e = float(fmath::exp(double(float(scores[tk]) - m32)));
                        scores[tk] = e;
                        sum32 += e;
                    }
                    for (int64_t tk = 0; tk <= tq; ++tk)
                        scores[tk] = double(float(scores[tk]) / sum32);
                }
                else
                {
                    double sum = 0;
                    for (int64_t tk = 0; tk <= tq; ++tk)
                    {
                        scores[tk] = fmath::exp(scores[tk] - mx);
                        sum += scores[tk];
                    }
                    if (lp && !attn_flash) // P materializes at `.to(query.dtype)`
                        for (int64_t tk = 0; tk <= tq; ++tk)
                            scores[tk] = prec::round_act(dt, scores[tk] / sum);
                    else
                        for (int64_t tk = 0; tk <= tq; ++tk)
                            scores[tk] = scores[tk] / sum;
                }
                double *o = &s.O[size_t((tq * nq + h) * D)];
                for (int64_t d = 0; d < D; ++d)
                    o[d] = 0.0;
                for (int64_t tk = 0; tk <= tq; ++tk)
                {
                    const double p = scores[tk];
                    const double *v = &s.Vv[size_t((tk * nkv + g) * D)];
                    for (int64_t d = 0; d < D; ++d)
                        o[d] += p * v[d];
                }
                // attn_output gate (L717-718): out * sigmoid(gate), gate from the
                // raw q_proj output (pre-norm, pre-rope)
                const double *gt = &s.Gate[size_t((tq * nq + h) * D)];
                if (lp)
                    for (int64_t d = 0; d < D; ++d)
                    {
                        const double pv = prec::round_act(dt, o[d]); // P@V materializes
                        const double sg = prec::round_act(dt, sigmoid(gt[d]));
                        o[d] = prec::round_act(dt, pv * sg);
                    }
                else
                    for (int64_t d = 0; d < D; ++d)
                        o[d] = o[d] * sigmoid(gt[d]);
            }
        }
        gemm(o_proj, s.O.data(), out, T, nq * D, H, dt);
    }

    // Gated DeltaNet token mixer (Qwen3_5GatedDeltaNet.forward, L441-563) on
    // pre-normed input xn [T,H]; writes out_proj output to out [T,H].
    inline void gdn_forward(const Config &c, const LayerWeights &lw, const double *xn,
                            int64_t T, double *out, bool compat, prec::Dtype dt,
                            bool recurrent)
    {
        const int64_t H = c.hidden_size;
        const int64_t Kd = c.gdn_key_dim(), Vd = c.gdn_value_dim(), Cd = c.gdn_conv_dim();
        const int64_t nkh = c.linear_num_key_heads, nvh = c.linear_num_value_heads;
        const int64_t dk = c.linear_key_head_dim, dv = c.linear_value_head_dim;
        const int64_t rep = nvh / nkh, K = c.linear_conv_kernel_dim;
        const bool lp = dt != prec::Dtype::F64;
        auto rnd = [dt](double v)
        { return prec::round_act(dt, v); };

        std::vector<double> qkv(size_t(T * Cd)), z(size_t(T * Vd));
        std::vector<double> b(size_t(T * nvh)), a(size_t(T * nvh));
        gemm(*lw.in_qkv, xn, qkv.data(), T, H, Cd, dt);
        gemm(*lw.in_z, xn, z.data(), T, H, Vd, dt);
        gemm(*lw.in_b, xn, b.data(), T, H, nvh, dt);
        gemm(*lw.in_a, xn, a.data(), T, H, nvh, dt);

        // causal depthwise conv1d (kernel K, left zero-pad K-1) + silu (L501):
        // y[t,ch] = silu(sum_j w[ch,j] * x[t-K+1+j, ch])
        std::vector<double> conv(size_t(T * Cd));
        {
            std::vector<double> cw(size_t(Cd * K));
            load_vec(*lw.conv_w, 0, Cd * K, cw.data(), dt);
#pragma omp parallel for schedule(static)
            for (int64_t ch = 0; ch < Cd; ++ch)
            {
                const double *wc = &cw[size_t(ch * K)];
                for (int64_t t = 0; t < T; ++t)
                {
                    double acc = 0;
                    for (int64_t j = 0; j < K; ++j)
                    {
                        const int64_t src = t - (K - 1) + j;
                        if (src >= 0)
                            acc += wc[j] * qkv[size_t(src * Cd + ch)];
                    }
                    conv[size_t(t * Cd + ch)] =
                        lp ? rnd(silu(rnd(acc))) : silu(acc);
                }
            }
        }

        // split -> q [T,nkh,dk], k [T,nkh,dk], v [T,nvh,dv] (channel order q|k|v);
        // l2norm q,k per head (use_qk_l2norm_in_kernel=True). The q scaling by
        // dk**-0.5 (L277-278) happens INSIDE the kernel after the dtype cast —
        // applied per mode at the head-copy step below. The GQA
        // repeat_interleave copies identical rows, so we norm once per key head
        // and broadcast.
        std::vector<double> q(size_t(T * nkh * dk)), k(size_t(T * nkh * dk)),
            v(size_t(T * nvh * dv));
        const double qscale = 1.0 / std::sqrt(double(dk));
#pragma omp parallel for schedule(static) collapse(2)
        for (int64_t t = 0; t < T; ++t)
            for (int64_t hh = 0; hh < nkh; ++hh)
            {
                double *qp = &q[size_t((t * nkh + hh) * dk)];
                double *kp = &k[size_t((t * nkh + hh) * dk)];
                std::memcpy(qp, &conv[size_t(t * Cd + hh * dk)], size_t(dk) * 8);
                std::memcpy(kp, &conv[size_t(t * Cd + Kd + hh * dk)], size_t(dk) * 8);
                l2norm_vec(qp, dk, dt);
                l2norm_vec(kp, dk, dt);
            }
#pragma omp parallel for schedule(static)
        for (int64_t t = 0; t < T; ++t)
            std::memcpy(&v[size_t(t * nvh * dv)], &conv[size_t(t * Cd + 2 * Kd)],
                        size_t(Vd) * 8);

        // beta = sigmoid(b) (L520); g = -exp(A_log) * softplus(a + dt_bias)
        // (L522, stock casts A_log and a through f32 — compat replicates)
        std::vector<double> beta(size_t(T * nvh)), g(size_t(T * nvh));
        std::vector<double> Alog(static_cast<size_t>(nvh)), dtb(static_cast<size_t>(nvh));
        load_vec(*lw.A_log, 0, nvh, Alog.data(), dt);
        load_vec(*lw.dt_bias, 0, nvh, dtb.data(), dt);
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < T * nvh; ++j)
        {
            const int64_t hh = j % nvh;
            if (compat)
            {
                beta[size_t(j)] = sigmoid(b[size_t(j)]);
                const float e32 = float(fmath::exp(double(float(Alog[size_t(hh)]))));
                const double arg = double(float(a[size_t(j)])) + dtb[size_t(hh)];
                g[size_t(j)] = double(-e32) * softplus(arg);
            }
            else if (lp)
            {
                beta[size_t(j)] = rnd(sigmoid(b[size_t(j)]));
                // A_log.float().exp(): f32 tensor; a.float() + dt_bias: f32 (+bf16
                // promote) -> f32; softplus f32; product f32
                const double e32 = prec::round_f32(fmath::exp(Alog[size_t(hh)]));
                const double arg = prec::round_f32(a[size_t(j)] + dtb[size_t(hh)]);
                g[size_t(j)] = prec::round_f32(-e32 * prec::round_f32(softplus(arg)));
            }
            else
            {
                beta[size_t(j)] = sigmoid(b[size_t(j)]);
                g[size_t(j)] = -fmath::exp(Alog[size_t(hh)]) *
                               softplus(a[size_t(j)] + dtb[size_t(hh)]);
            }
        }

        // the scan, per value head (repeat_interleave: value head hv reads key
        // head hv / rep). compat runs the stock f32 scan; pure/lp run f64 with
        // identity/rnd32 materialization hooks.
        std::vector<double> core(size_t(T * nvh * dv));
        if (compat)
        {
            std::vector<float> qf(size_t(T * nkh * dk)), kf(size_t(T * nkh * dk)),
                vf(size_t(T * nvh * dv)), gf(size_t(T * nvh)), bf(size_t(T * nvh));
            const float qs32 = float(qscale); // q scale applied on the f32 tensor (L277-278)
            for (size_t i = 0; i < qf.size(); ++i)
            {
                qf[i] = float(q[i]) * qs32;
                kf[i] = float(k[i]);
            }
            for (size_t i = 0; i < vf.size(); ++i)
                vf[i] = float(v[i]);
            for (size_t i = 0; i < gf.size(); ++i)
            {
                gf[i] = float(g[i]);
                bf[i] = float(beta[i]);
            }
#pragma omp parallel for schedule(static)
            for (int64_t hv = 0; hv < nvh; ++hv)
            {
                const int64_t hk = hv / rep;
                std::vector<float> qh(size_t(T * dk)), kh(size_t(T * dk)), vh(size_t(T * dv)),
                    gh(static_cast<size_t>(T)), bh(static_cast<size_t>(T)), oh(size_t(T * dv));
                for (int64_t t = 0; t < T; ++t)
                {
                    std::memcpy(&qh[size_t(t * dk)], &qf[size_t((t * nkh + hk) * dk)],
                                size_t(dk) * 4);
                    std::memcpy(&kh[size_t(t * dk)], &kf[size_t((t * nkh + hk) * dk)],
                                size_t(dk) * 4);
                    std::memcpy(&vh[size_t(t * dv)], &vf[size_t((t * nvh + hv) * dv)],
                                size_t(dv) * 4);
                    gh[size_t(t)] = gf[size_t(t * nvh + hv)];
                    bh[size_t(t)] = bf[size_t(t * nvh + hv)];
                }
                auto id = [](float x)
                { return x; };
                if (recurrent)
                    gdn_head_recurrent<float>(qh.data(), kh.data(), vh.data(), gh.data(),
                                              bh.data(), T, dk, dv, oh.data(), id);
                else
                    gdn_head_chunked<float>(qh.data(), kh.data(), vh.data(), gh.data(),
                                            bh.data(), T, dk, dv, oh.data(), id);
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t e = 0; e < dv; ++e)
                        core[size_t((t * nvh + hv) * dv + e)] = double(oh[size_t(t * dv + e)]);
            }
        }
        else
        {
#pragma omp parallel for schedule(static)
            for (int64_t hv = 0; hv < nvh; ++hv)
            {
                const int64_t hk = hv / rep;
                std::vector<double> qh(size_t(T * dk)), kh(size_t(T * dk)), vh(size_t(T * dv)),
                    gh(static_cast<size_t>(T)), bh(static_cast<size_t>(T)), oh(size_t(T * dv));
                for (int64_t t = 0; t < T; ++t)
                {
                    // lp: entering the f32 scan region (`.to(torch.float32)`);
                    // the q scale is applied on the region tensor (L277-278)
                    for (int64_t d = 0; d < dk; ++d)
                    {
                        qh[size_t(t * dk + d)] =
                            lp ? prec::round_f32(
                                     prec::round_f32(q[size_t((t * nkh + hk) * dk + d)]) *
                                     double(float(qscale)))
                               : q[size_t((t * nkh + hk) * dk + d)] * qscale;
                        kh[size_t(t * dk + d)] =
                            lp ? prec::round_f32(k[size_t((t * nkh + hk) * dk + d)])
                               : k[size_t((t * nkh + hk) * dk + d)];
                    }
                    for (int64_t e = 0; e < dv; ++e)
                        vh[size_t(t * dv + e)] =
                            lp ? prec::round_f32(v[size_t((t * nvh + hv) * dv + e)])
                               : v[size_t((t * nvh + hv) * dv + e)];
                    gh[size_t(t)] = lp ? prec::round_f32(g[size_t(t * nvh + hv)])
                                       : g[size_t(t * nvh + hv)];
                    bh[size_t(t)] = lp ? prec::round_f32(beta[size_t(t * nvh + hv)])
                                       : beta[size_t(t * nvh + hv)];
                }
                if (lp)
                { // f32-materialized region: each op rounds to f32
                    auto r32 = [](double x)
                    { return prec::round_f32(x); };
                    if (recurrent)
                        gdn_head_recurrent<double>(qh.data(), kh.data(), vh.data(), gh.data(),
                                                   bh.data(), T, dk, dv, oh.data(), r32);
                    else
                        gdn_head_chunked<double>(qh.data(), kh.data(), vh.data(), gh.data(),
                                                 bh.data(), T, dk, dv, oh.data(), r32);
                }
                else
                {
                    auto id = [](double x)
                    { return x; };
                    if (recurrent)
                        gdn_head_recurrent<double>(qh.data(), kh.data(), vh.data(), gh.data(),
                                                   bh.data(), T, dk, dv, oh.data(), id);
                    else
                        gdn_head_chunked<double>(qh.data(), kh.data(), vh.data(), gh.data(),
                                                 bh.data(), T, dk, dv, oh.data(), id);
                }
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t e = 0; e < dv; ++e)
                        core[size_t((t * nvh + hv) * dv + e)] =
                            lp ? prec::round_act(dt, oh[size_t(t * dv + e)]) // .to(initial_dtype)
                               : oh[size_t(t * dv + e)];
            }
        }

        // gated RMSNorm over head_v_dim rows (L557-559), then out_proj
        std::vector<double> gnw(static_cast<size_t>(dv));
        load_vec(*lw.gdn_norm, 0, dv, gnw.data(), dt);
        rmsnorm_gated_rows(core.data(), gnw.data(), z.data(), c.rms_norm_eps, core.data(),
                           T * nvh, dv, compat, dt);
        gemm(*lw.gdn_out, core.data(), out, T, Vd, H, dt);
    }

    // Sparse MoE block (Qwen3_5MoeSparseMoeBlock, moe L798-817) on pre-normed
    // input xn [T,H]: router softmax (f32-forced in stock — lifted in pure) ->
    // top-k -> renormalize; experts accumulated in ascending expert order;
    // plus sigmoid-gated shared expert.
    inline void moe_forward(const Config &c, const LayerWeights &lw, const double *xn,
                            int64_t T, double *out, bool compat, prec::Dtype dt)
    {
        const int64_t H = c.hidden_size, E = c.num_experts, K = c.num_experts_per_tok;
        const int64_t Im = c.moe_intermediate_size, Is = c.shared_expert_intermediate_size;
        const bool lp = dt != prec::Dtype::F64;
        auto rnd = [dt](double v)
        { return prec::round_act(dt, v); };

        // shared expert MLP + sigmoid gate (L809, L813)
        std::vector<double> sg(size_t(T * Is)), su(size_t(T * Is)), shared(size_t(T * H));
        gemm(*lw.shared_gate, xn, sg.data(), T, H, Is, dt);
        gemm(*lw.shared_up, xn, su.data(), T, H, Is, dt);
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < T * Is; ++j)
            sg[size_t(j)] = lp ? rnd(rnd(silu(sg[size_t(j)])) * su[size_t(j)])
                               : silu(sg[size_t(j)]) * su[size_t(j)];
        gemm(*lw.shared_down, sg.data(), shared.data(), T, Is, H, dt);
        std::vector<double> gatev(static_cast<size_t>(T));
        {
            std::vector<double> gl(static_cast<size_t>(T));
            gemm(*lw.shared_expert_gate, xn, gl.data(), T, H, 1, dt);
            for (int64_t t = 0; t < T; ++t)
                gatev[size_t(t)] = lp ? rnd(sigmoid(gl[size_t(t)])) : sigmoid(gl[size_t(t)]);
        }

        // router (Qwen3_5MoeTopKRouter, L779-795): probs = softmax f32 (stock);
        // top-k by probability (ties -> lower index); renormalize by the top-k
        // sum; `.to(router_logits.dtype)` casts the weights back
        std::vector<double> scores(size_t(T * E));
        gemm(*lw.router, xn, scores.data(), T, H, E, dt);
        std::vector<int64_t> sel_idx(size_t(T * K));
        std::vector<double> sel_w(size_t(T * K));
#pragma omp parallel for schedule(static)
        for (int64_t t = 0; t < T; ++t)
        {
            double *s = &scores[size_t(t * E)];
            if (compat)
            { // the f32-forced router softmax (dtype=torch.float at moe L790)
                float m32 = -HUGE_VALF;
                for (int64_t e = 0; e < E; ++e)
                    m32 = std::max(m32, float(s[e]));
                float sum32 = 0;
                for (int64_t e = 0; e < E; ++e)
                {
                    float p = float(fmath::exp(double(float(s[e]) - m32)));
                    s[e] = double(p);
                    sum32 += p;
                }
                for (int64_t e = 0; e < E; ++e)
                    s[e] = double(float(s[e]) / sum32);
            }
            else if (lp)
            { // canonical f32 region: exact f64 ops, rnd32 per materialization
                double mx = -HUGE_VAL;
                for (int64_t e = 0; e < E; ++e)
                    mx = std::max(mx, s[e]);
                double sum = 0;
                for (int64_t e = 0; e < E; ++e)
                {
                    s[e] = prec::round_f32(fmath::exp(prec::round_f32(s[e] - mx)));
                    sum += s[e];
                }
                sum = prec::round_f32(sum);
                for (int64_t e = 0; e < E; ++e)
                    s[e] = prec::round_f32(s[e] / sum);
            }
            else
            {
                double mx = -HUGE_VAL;
                for (int64_t e = 0; e < E; ++e)
                    mx = std::max(mx, s[e]);
                double sum = 0;
                for (int64_t e = 0; e < E; ++e)
                {
                    s[e] = fmath::exp(s[e] - mx);
                    sum += s[e];
                }
                for (int64_t e = 0; e < E; ++e)
                    s[e] = s[e] / sum;
            }
            for (int64_t k = 0; k < K; ++k)
            {
                int64_t best = -1;
                double bv = -HUGE_VAL;
                for (int64_t e = 0; e < E; ++e)
                {
                    bool taken = false;
                    for (int64_t kk = 0; kk < k; ++kk)
                        if (sel_idx[size_t(t * K + kk)] == e)
                            taken = true;
                    if (!taken && s[e] > bv)
                    {
                        bv = s[e];
                        best = e;
                    }
                }
                sel_idx[size_t(t * K + k)] = best;
                sel_w[size_t(t * K + k)] = s[best];
            }
            if (compat)
            { // renormalization happens on the f32 tensor
                float ws = 0;
                for (int64_t k = 0; k < K; ++k)
                    ws += float(sel_w[size_t(t * K + k)]);
                for (int64_t k = 0; k < K; ++k)
                    sel_w[size_t(t * K + k)] = double(float(sel_w[size_t(t * K + k)]) / ws);
            }
            else if (lp)
            { // f32 tensor: sum (one rounding), div, then `.to(storage)` cast
                double ws = 0;
                for (int64_t k = 0; k < K; ++k)
                    ws += sel_w[size_t(t * K + k)];
                ws = prec::round_f32(ws);
                for (int64_t k = 0; k < K; ++k)
                    sel_w[size_t(t * K + k)] =
                        rnd(prec::round_f32(sel_w[size_t(t * K + k)] / ws));
            }
            else
            {
                double ws = 0;
                for (int64_t k = 0; k < K; ++k)
                    ws += sel_w[size_t(t * K + k)];
                for (int64_t k = 0; k < K; ++k)
                    sel_w[size_t(t * K + k)] = sel_w[size_t(t * K + k)] / ws;
            }
        }

        for (int64_t j = 0; j < T * H; ++j)
            out[size_t(j)] = 0.0;

        // expert loop ascending (index_add_ per expert, moe L764-774)
        std::vector<std::vector<std::pair<int64_t, double>>> routed(static_cast<size_t>(E));
        for (int64_t t = 0; t < T; ++t)
            for (int64_t k = 0; k < K; ++k)
                routed[size_t(sel_idx[size_t(t * K + k)])].push_back({t, sel_w[size_t(t * K + k)]});

        // phase 1: expert MLPs, parallel ACROSS experts with fully serial gemms
        // inside (one OpenMP region instead of thousands of tiny ones, which
        // thrash the GOMP barrier/futex path on MoE checkpoints)
        std::vector<int64_t> hit;
        for (int64_t e = 0; e < E; ++e)
            if (!routed[size_t(e)].empty())
                hit.push_back(e);
        std::vector<std::vector<double>> dn(static_cast<size_t>(E));
#pragma omp parallel
        {
            std::vector<double> Xe, Ag, Au, wbuf(size_t(GEMM_TILE_RMAX * std::max(H, Im)));
#pragma omp for schedule(dynamic)
            for (int64_t hi = 0; hi < int64_t(hit.size()); ++hi)
            {
                const int64_t e = hit[size_t(hi)];
                const auto &toks = routed[size_t(e)];
                const int64_t n = int64_t(toks.size());
                Xe.resize(size_t(n * H));
                Ag.resize(size_t(n * Im));
                Au.resize(size_t(n * Im));
                dn[size_t(e)].resize(size_t(n * H));
                for (int64_t r = 0; r < n; ++r)
                    std::memcpy(&Xe[size_t(r * H)], &xn[size_t(toks[size_t(r)].first * H)],
                                size_t(H) * 8);
                if (lw.experts_gate_up)
                { // packed [E, 2*Im, H]; first Im rows = gate (chunk(2, dim=-1))
                    gemm_slice_serial(*lw.experts_gate_up, e * 2 * Im * H, Xe.data(),
                                      Ag.data(), n, H, Im, wbuf.data(), dt);
                    gemm_slice_serial(*lw.experts_gate_up, (e * 2 * Im + Im) * H, Xe.data(),
                                      Au.data(), n, H, Im, wbuf.data(), dt);
                }
                else
                {
                    gemm_slice_serial(*lw.exp_gate[size_t(e)], 0, Xe.data(), Ag.data(), n, H,
                                      Im, wbuf.data(), dt);
                    gemm_slice_serial(*lw.exp_up[size_t(e)], 0, Xe.data(), Au.data(), n, H,
                                      Im, wbuf.data(), dt);
                }
                for (int64_t j = 0; j < n * Im; ++j)
                {
                    if (lp)
                        Ag[size_t(j)] = rnd(rnd(silu(Ag[size_t(j)])) * Au[size_t(j)]);
                    else
                        Ag[size_t(j)] = silu(Ag[size_t(j)]) * Au[size_t(j)];
                }
                if (lw.experts_down)
                    gemm_slice_serial(*lw.experts_down, e * H * Im, Ag.data(),
                                      dn[size_t(e)].data(), n, Im, H, wbuf.data(), dt);
                else
                    gemm_slice_serial(*lw.exp_down[size_t(e)], 0, Ag.data(),
                                      dn[size_t(e)].data(), n, Im, H, wbuf.data(), dt);
            }
        }
        // phase 2: accumulate in ascending expert order (index_add_ semantics —
        // per output element the adds arrive exactly as in HF's expert loop)
        for (int64_t e : hit)
        {
            const auto &toks = routed[size_t(e)];
            for (size_t r = 0; r < toks.size(); ++r)
            {
                const double wgt = toks[r].second;
                double *out_row = out + toks[r].first * H;
                const double *d = &dn[size_t(e)][r * size_t(H)];
                if (lp)
                    for (int64_t j = 0; j < H; ++j)
                        out_row[j] = rnd(out_row[j] + rnd(wgt * d[j]));
                else
                    for (int64_t j = 0; j < H; ++j)
                        out_row[j] += wgt * d[j];
            }
        }

        // expert_output + sigmoid(shared_expert_gate) * shared_expert (L813-815)
#pragma omp parallel for schedule(static)
        for (int64_t t = 0; t < T; ++t)
            for (int64_t j = 0; j < H; ++j)
            {
                const double gs = lp ? rnd(gatev[size_t(t)] * shared[size_t(t * H + j)])
                                     : gatev[size_t(t)] * shared[size_t(t * H + j)];
                out[size_t(t * H + j)] =
                    lp ? rnd(out[size_t(t * H + j)] + gs) : out[size_t(t * H + j)] + gs;
            }
    }

    inline std::vector<double> forward(const Config &c, Weights &w,
                                       const std::vector<int64_t> &ids,
                                       const ForwardOptions &opt = {})
    {
        ForwardHooks *hooks = opt.hooks;
        const bool compat = opt.hf_f32_compat;
        const prec::Dtype dt = opt.dtype;
        const bool lp = dt != prec::Dtype::F64;
        if (compat && lp)
            throw std::runtime_error("--hf-f32-compat is an f64-mode option; not valid with --dtype");
        auto rnd = [dt](double x)
        { return prec::round_act(dt, x); };
        const int64_t T = int64_t(ids.size()), H = c.hidden_size;
        const int64_t V = c.vocab_size, L = c.num_hidden_layers;
        if (T < 1)
            throw std::runtime_error("empty prompt");
        if (T > c.max_position_embeddings)
            throw std::runtime_error("prompt longer than max_position_embeddings");
        for (int64_t id : ids)
            if (id < 0 || id >= V)
                throw std::runtime_error("token id out of range: " + std::to_string(id));

        RopeTable rope = build_rope_table(c, T, compat, dt);

        // embedding — plain lookup, no scale (Qwen3_5TextModel L1147, L1174)
        std::vector<double> h(size_t(T * H));
        for (int64_t t = 0; t < T; ++t)
            load_vec(*w.embed, ids[size_t(t)] * H, H, &h[size_t(t * H)], dt);
        if (hooks)
            hooks->on_hidden(0, h.data(), H);

        std::vector<double> xn(size_t(T * H)), mix(size_t(T * H)), m(size_t(T * H));
        std::vector<double> lnw(static_cast<size_t>(H));
        std::vector<double> G, U;
        if (!c.moe())
        {
            G.resize(size_t(T * c.intermediate_size));
            U.resize(size_t(T * c.intermediate_size));
        }
        AttnScratch attn_scratch;

        for (int64_t li = 0; li < L; ++li)
        {
            const LayerWeights &lw = w.layers[size_t(li)];

            // ---- token mixer (Qwen3_5DecoderLayer.forward, L773-805)
            load_vec(*lw.input_ln, 0, H, lnw.data(), dt);
            rmsnorm1p_rows(h.data(), lnw.data(), c.rms_norm_eps, xn.data(), T, H, compat, dt);
            if (c.layer_is_linear(li))
                gdn_forward(c, lw, xn.data(), T, mix.data(), compat, dt, opt.gdn_recurrent);
            else
                attention_forward(c, *lw.q_proj, *lw.k_proj, *lw.v_proj, *lw.o_proj,
                                  *lw.q_norm, *lw.k_norm, xn.data(), T, rope,
                                  attn_scratch, mix.data(), compat, dt, opt.attn_flash);
            for (size_t j = 0; j < size_t(T * H); ++j)
                h[j] = rnd(h[j] + mix[j]);

            // ---- MLP block (L807-811)
            load_vec(*lw.post_attn_ln, 0, H, lnw.data(), dt);
            rmsnorm1p_rows(h.data(), lnw.data(), c.rms_norm_eps, xn.data(), T, H, compat, dt);
            if (c.moe())
            {
                moe_forward(c, lw, xn.data(), T, m.data(), compat, dt);
            }
            else
            {
                gemm(*lw.gate, xn.data(), G.data(), T, H, c.intermediate_size, dt);
                gemm(*lw.up, xn.data(), U.data(), T, H, c.intermediate_size, dt);
#pragma omp parallel for schedule(static)
                for (int64_t j = 0; j < T * c.intermediate_size; ++j)
                {
                    if (lp)
                        G[size_t(j)] = rnd(rnd(silu(G[size_t(j)])) * U[size_t(j)]);
                    else
                        G[size_t(j)] = silu(G[size_t(j)]) * U[size_t(j)];
                }
                gemm(*lw.down, G.data(), m.data(), T, c.intermediate_size, H, dt);
            }
            for (size_t j = 0; j < size_t(T * H); ++j)
                h[j] = rnd(h[j] + m[j]);

            if (hooks && li < L - 1)
                hooks->on_hidden(li + 1, h.data(), H);
        }

        if (opt.mtp_hidden_prenorm) // MTP consumes the PRE-final-norm hidden states
            opt.mtp_hidden_prenorm->assign(h.begin(), h.end());

        // final norm + lm_head (Qwen3_5ForCausalLM L1654-1667); no softcap
        std::vector<double> fnw(static_cast<size_t>(H));
        load_vec(*w.final_norm, 0, H, fnw.data(), dt);
        rmsnorm1p_rows(h.data(), fnw.data(), c.rms_norm_eps, h.data(), T, H, compat, dt);
        if (hooks)
            hooks->on_hidden(L, h.data(), H);

        std::vector<double> logits(size_t(T * V));
        gemm(w.lm_head ? *w.lm_head : *w.embed, h.data(), logits.data(), T, H, V, dt);
        return logits;
    }

} // namespace qwen35
