// Qwen3.5/3.6 in-checkpoint MTP ("NextN") draft head.
//
// transformers 5.13.0 ships no MTP module for qwen3_5 (the `mtp.*` tensors are
// in _keys_to_ignore_on_load_unexpected); the reference semantics implemented
// here are llama.cpp's draft-mtp (src/models/qwen35.cpp graph_mtp +
// common/speculative.cpp common_speculative_impl_draft_mtp), which is the
// production consumer of these tensors:
//
//   MTP row at position p = (token x_p, backbone PRE-final-norm hidden h_{p-1}):
//     e  = embed_tokens[x_p]                  (backbone table; no mtp embed)
//     x  = fc( concat( rmsnorm1p(e, pre_fc_norm_embedding),
//                      rmsnorm1p(h, pre_fc_norm_hidden) ) )        [H, 2H]
//     x  = full-attention Qwen3.5 decoder block(x)   (own KV cache, causal,
//          rope at position p; MoE FFN on qwen3_5_moe checkpoints)
//     hn = rmsnorm1p(x, mtp.norm)             ("h_nextn")
//     logits = lm_head(hn)                    (backbone head / tied embed)
//
//   Prefill: rows p = 0..T-1 pair the prompt token ids[p] with h_{p-1}
//   (h_{-1} = zero vector) — fills the MTP KV cache. Greedy draft step k
//   (position T+k): token = (k==0 ? argmax(backbone logits at T-1) : previous
//   draft), hidden = (k==0 ? h_{T-1} from the backbone : previous row's
//   h_nextn). All norms here are the zero-centered (1+w) kind (the GGUF
//   converter adds +1 to every mtp norm; conversion/qwen.py L302).
#pragma once

#include "qwen35.hpp"

namespace qwen35
{

    struct MtpWeights
    {
        const st::Tensor *fc = nullptr, *enorm = nullptr, *hnorm = nullptr,
                         *final_norm = nullptr;
        LayerWeights layer{}; // mtp.layers.0.* — full-attention block
    };

    inline MtpWeights bind_mtp_weights(hf::ModelFiles &mf, const Config &c,
                                       const Weights & /*w*/)
    {
        if (c.mtp_num_hidden_layers != 1)
            throw std::runtime_error("MTP: expected mtp_num_hidden_layers == 1, got " +
                                     std::to_string(c.mtp_num_hidden_layers));
        const int64_t H = c.hidden_size, D = c.head_dim;
        const int64_t nq = c.num_attention_heads, nkv = c.num_key_value_heads;
        MtpWeights m;
        m.fc = &mf.tensor("mtp.fc.weight");
        m.enorm = &mf.tensor("mtp.pre_fc_norm_embedding.weight");
        m.hnorm = &mf.tensor("mtp.pre_fc_norm_hidden.weight");
        m.final_norm = &mf.tensor("mtp.norm.weight");
        check_shape(*m.fc, {H, 2 * H});
        check_shape(*m.enorm, {H});
        check_shape(*m.hnorm, {H});
        check_shape(*m.final_norm, {H});

        const std::string lp = "mtp.layers.0.";
        auto T = [&](const std::string &n) -> const st::Tensor *
        { return &mf.tensor(lp + n); };
        LayerWeights &lw = m.layer;
        lw.input_ln = T("input_layernorm.weight");
        lw.post_attn_ln = T("post_attention_layernorm.weight");
        lw.q_proj = T("self_attn.q_proj.weight");
        lw.k_proj = T("self_attn.k_proj.weight");
        lw.v_proj = T("self_attn.v_proj.weight");
        lw.o_proj = T("self_attn.o_proj.weight");
        lw.q_norm = T("self_attn.q_norm.weight");
        lw.k_norm = T("self_attn.k_norm.weight");
        check_shape(*lw.q_proj, {nq * D * 2, H});
        check_shape(*lw.k_proj, {nkv * D, H});
        check_shape(*lw.v_proj, {nkv * D, H});
        check_shape(*lw.o_proj, {H, nq * D});
        check_shape(*lw.q_norm, {D});
        check_shape(*lw.k_norm, {D});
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
        return m;
    }

    struct MtpResult
    {
        std::vector<double> logits; // [n_draft, V]
        std::vector<int64_t> tokens;
        int64_t sampled_token = -1; // argmax of the backbone's last-position logits
    };

    namespace detail
    {
        // Process MTP decoder-layer rows [r0, r1) of the running sequence.
        // X [rows_total, H] holds the fc outputs (residual stream); Kc/Vc are
        // the layer's KV cache buffers, filled up to r1 on return.
        inline void mtp_layer_rows(const Config &c, const LayerWeights &lw,
                                   std::vector<double> &X, int64_t r0, int64_t r1,
                                   const RopeTable &rt, std::vector<double> &Kc,
                                   std::vector<double> &Vc, bool compat, prec::Dtype dt,
                                   bool attn_flash)
        {
            const int64_t H = c.hidden_size, D = c.head_dim;
            const int64_t nq = c.num_attention_heads, nkv = c.num_key_value_heads;
            const int64_t groups = nq / nkv, n = r1 - r0;
            const bool lp = dt != prec::Dtype::F64;
            auto rnd = [dt](double v)
            { return prec::round_act(dt, v); };
            const double scaling = lp ? double(float(1.0 / std::sqrt(double(D))))
                                      : 1.0 / std::sqrt(double(D));

            std::vector<double> xn(size_t(n * H)), lnw(static_cast<size_t>(H));
            std::vector<double> nw(static_cast<size_t>(D));
            load_vec(*lw.input_ln, 0, H, lnw.data(), dt);
            rmsnorm1p_rows(&X[size_t(r0 * H)], lnw.data(), c.rms_norm_eps, xn.data(), n, H,
                           compat, dt);

            // projections; q_proj emits [query | gate] interleaved per head
            std::vector<double> QG(size_t(n * nq * 2 * D)), Q(size_t(n * nq * D)),
                Gate(size_t(n * nq * D)), O(size_t(n * nq * D));
            gemm(*lw.q_proj, xn.data(), QG.data(), n, H, nq * 2 * D, dt);
            for (int64_t t = 0; t < n; ++t)
                for (int64_t h = 0; h < nq; ++h)
                {
                    std::memcpy(&Q[size_t((t * nq + h) * D)],
                                &QG[size_t(t * nq * 2 * D + h * 2 * D)], size_t(D) * 8);
                    std::memcpy(&Gate[size_t((t * nq + h) * D)],
                                &QG[size_t(t * nq * 2 * D + h * 2 * D + D)], size_t(D) * 8);
                }
            load_vec(*lw.q_norm, 0, D, nw.data(), dt);
            rmsnorm1p_rows(Q.data(), nw.data(), c.rms_norm_eps, Q.data(), n * nq, D, compat, dt);
#pragma omp parallel for schedule(static) collapse(2)
            for (int64_t t = 0; t < n; ++t)
                for (int64_t h = 0; h < nq; ++h)
                    apply_rope(&Q[size_t((t * nq + h) * D)], rt, r0 + t, dt);

            if (int64_t(Kc.size()) < r1 * nkv * D)
            {
                Kc.resize(size_t(r1 * nkv * D));
                Vc.resize(size_t(r1 * nkv * D));
            }
            gemm(*lw.k_proj, xn.data(), &Kc[size_t(r0 * nkv * D)], n, H, nkv * D, dt);
            load_vec(*lw.k_norm, 0, D, nw.data(), dt);
            rmsnorm1p_rows(&Kc[size_t(r0 * nkv * D)], nw.data(), c.rms_norm_eps,
                           &Kc[size_t(r0 * nkv * D)], n * nkv, D, compat, dt);
#pragma omp parallel for schedule(static) collapse(2)
            for (int64_t t = 0; t < n; ++t)
                for (int64_t g = 0; g < nkv; ++g)
                    apply_rope(&Kc[size_t(((r0 + t) * nkv + g) * D)], rt, r0 + t, dt);
            gemm(*lw.v_proj, xn.data(), &Vc[size_t(r0 * nkv * D)], n, H, nkv * D, dt);

            // eager causal attention over the KV cache rows 0..r0+t
            std::vector<double> attn_out(size_t(n * H));
#pragma omp parallel for schedule(static) collapse(2)
            for (int64_t h = 0; h < nq; ++h)
                for (int64_t t = 0; t < n; ++t)
                {
                    std::vector<double> scores(size_t(r0 + t + 1));
                    const int64_t g = h / groups;
                    const double *q = &Q[size_t((t * nq + h) * D)];
                    for (int64_t tk = 0; tk <= r0 + t; ++tk)
                    {
                        const double *k = &Kc[size_t((tk * nkv + g) * D)];
                        double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        int64_t d = 0;
                        for (; d + 4 <= D; d += 4)
                        {
                            a0 += q[d] * k[d];
                            a1 += q[d + 1] * k[d + 1];
                            a2 += q[d + 2] * k[d + 2];
                            a3 += q[d + 3] * k[d + 3];
                        }
                        double sc = (a0 + a1) + (a2 + a3);
                        if (lp && !attn_flash)
                            sc = prec::round_act(dt, prec::round_act(dt, sc) * scaling);
                        else
                            sc = sc * scaling;
                        scores[size_t(tk)] = sc;
                    }
                    if (compat)
                    {
                        float m32 = -HUGE_VALF;
                        for (int64_t tk = 0; tk <= r0 + t; ++tk)
                            m32 = std::max(m32, float(scores[size_t(tk)]));
                        float sum32 = 0;
                        for (int64_t tk = 0; tk <= r0 + t; ++tk)
                        {
                            float e = float(fmath::exp(double(float(scores[size_t(tk)]) - m32)));
                            scores[size_t(tk)] = e;
                            sum32 += e;
                        }
                        for (int64_t tk = 0; tk <= r0 + t; ++tk)
                            scores[size_t(tk)] = double(float(scores[size_t(tk)]) / sum32);
                    }
                    else
                    {
                        double mx = -HUGE_VAL;
                        for (int64_t tk = 0; tk <= r0 + t; ++tk)
                            mx = std::max(mx, scores[size_t(tk)]);
                        double sum = 0;
                        for (int64_t tk = 0; tk <= r0 + t; ++tk)
                        {
                            scores[size_t(tk)] = fmath::exp(scores[size_t(tk)] - mx);
                            sum += scores[size_t(tk)];
                        }
                        if (lp && !attn_flash)
                            for (int64_t tk = 0; tk <= r0 + t; ++tk)
                                scores[size_t(tk)] = prec::round_act(dt, scores[size_t(tk)] / sum);
                        else
                            for (int64_t tk = 0; tk <= r0 + t; ++tk)
                                scores[size_t(tk)] = scores[size_t(tk)] / sum;
                    }
                    double *o = &O[size_t((t * nq + h) * D)];
                    for (int64_t d = 0; d < D; ++d)
                        o[d] = 0.0;
                    for (int64_t tk = 0; tk <= r0 + t; ++tk)
                    {
                        const double p = scores[size_t(tk)];
                        const double *v = &Vc[size_t((tk * nkv + g) * D)];
                        for (int64_t d = 0; d < D; ++d)
                            o[d] += p * v[d];
                    }
                    const double *gt = &Gate[size_t((t * nq + h) * D)];
                    if (lp)
                        for (int64_t d = 0; d < D; ++d)
                        {
                            const double pv = prec::round_act(dt, o[d]);
                            const double sg = prec::round_act(dt, sigmoid(gt[d]));
                            o[d] = prec::round_act(dt, pv * sg);
                        }
                    else
                        for (int64_t d = 0; d < D; ++d)
                            o[d] = o[d] * sigmoid(gt[d]);
                }
            gemm(*lw.o_proj, O.data(), attn_out.data(), n, nq * D, H, dt);
            for (int64_t j = 0; j < n * H; ++j)
                X[size_t(r0 * H + j)] = rnd(X[size_t(r0 * H + j)] + attn_out[size_t(j)]);

            // MLP block
            load_vec(*lw.post_attn_ln, 0, H, lnw.data(), dt);
            rmsnorm1p_rows(&X[size_t(r0 * H)], lnw.data(), c.rms_norm_eps, xn.data(), n, H,
                           compat, dt);
            std::vector<double> m(size_t(n * H));
            if (c.moe())
            {
                moe_forward(c, lw, xn.data(), n, m.data(), compat, dt);
            }
            else
            {
                const int64_t I = c.intermediate_size;
                std::vector<double> G(size_t(n * I)), U(size_t(n * I));
                gemm(*lw.gate, xn.data(), G.data(), n, H, I, dt);
                gemm(*lw.up, xn.data(), U.data(), n, H, I, dt);
#pragma omp parallel for schedule(static)
                for (int64_t j = 0; j < n * I; ++j)
                {
                    if (dt != prec::Dtype::F64)
                        G[size_t(j)] = prec::round_act(
                            dt, prec::round_act(dt, silu(G[size_t(j)])) * U[size_t(j)]);
                    else
                        G[size_t(j)] = silu(G[size_t(j)]) * U[size_t(j)];
                }
                gemm(*lw.down, G.data(), m.data(), n, I, H, dt);
            }
            for (int64_t j = 0; j < n * H; ++j)
                X[size_t(r0 * H + j)] = rnd(X[size_t(r0 * H + j)] + m[size_t(j)]);
        }

        // fc(concat(rmsnorm1p(embed[tok], enorm), rmsnorm1p(h_in, hnorm))) -> X row
        inline void mtp_project_row(const Config &c, const Weights &w, const MtpWeights &mw,
                                    int64_t tok, const double *h_in, double *x_out,
                                    bool compat, prec::Dtype dt)
        {
            const int64_t H = c.hidden_size;
            std::vector<double> cat(size_t(2 * H)), nw(static_cast<size_t>(H));
            load_vec(*w.embed, tok * H, H, cat.data(), dt);
            load_vec(*mw.enorm, 0, H, nw.data(), dt);
            rmsnorm1p_rows(cat.data(), nw.data(), c.rms_norm_eps, cat.data(), 1, H, compat, dt);
            std::memcpy(&cat[size_t(H)], h_in, size_t(H) * 8);
            load_vec(*mw.hnorm, 0, H, nw.data(), dt);
            rmsnorm1p_rows(&cat[size_t(H)], nw.data(), c.rms_norm_eps, &cat[size_t(H)], 1, H,
                           compat, dt);
            gemm(*mw.fc, cat.data(), x_out, 1, 2 * H, H, dt);
        }
    } // namespace detail

    // Greedy MTP drafting: backbone prefill artifacts in (ids, prenorm_hiddens
    // [T,H], backbone logits [T,V]); returns n_draft per-step logits + tokens.
    inline MtpResult mtp_draft(const Config &c, const Weights &w, const MtpWeights &mw,
                               const std::vector<double> &prenorm_hiddens,
                               const std::vector<int64_t> &ids,
                               const std::vector<double> &backbone_logits, int64_t n_draft,
                               bool compat, prec::Dtype dt, bool attn_flash)
    {
        const int64_t T = int64_t(ids.size()), H = c.hidden_size, V = c.vocab_size;
        if (int64_t(prenorm_hiddens.size()) != T * H)
            throw std::runtime_error("mtp: prenorm hidden capture missing");
        auto argmax = [&](const double *row)
        {
            int64_t best = 0;
            for (int64_t i = 1; i < V; ++i)
                if (row[i] > row[best])
                    best = i;
            return best;
        };

        RopeTable rope = build_rope_table(c, T + n_draft, compat, dt);
        std::vector<double> X(size_t((T + n_draft) * H));
        std::vector<double> Kc, Vc;

        // prefill rows p = 0..T-1: (ids[p], h_{p-1}); h_{-1} = zeros
        std::vector<double> zeros(static_cast<size_t>(H), 0.0);
#pragma omp parallel for schedule(static)
        for (int64_t p = 0; p < T; ++p)
            detail::mtp_project_row(c, w, mw, ids[size_t(p)],
                                    p ? &prenorm_hiddens[size_t((p - 1) * H)] : zeros.data(),
                                    &X[size_t(p * H)], compat, dt);
        detail::mtp_layer_rows(c, mw.layer, X, 0, T, rope, Kc, Vc, compat, dt, attn_flash);

        MtpResult res;
        res.sampled_token = argmax(&backbone_logits[size_t((T - 1) * V)]);
        res.logits.resize(size_t(n_draft * V));

        std::vector<double> fnw(static_cast<size_t>(H)), hn(static_cast<size_t>(H));
        load_vec(*mw.final_norm, 0, H, fnw.data(), dt);

        int64_t tok = res.sampled_token;
        const double *h_in = &prenorm_hiddens[size_t((T - 1) * H)];
        std::vector<double> h_chain(static_cast<size_t>(H));
        for (int64_t k = 0; k < n_draft; ++k)
        {
            const int64_t row = T + k;
            detail::mtp_project_row(c, w, mw, tok, h_in, &X[size_t(row * H)], compat, dt);
            detail::mtp_layer_rows(c, mw.layer, X, row, row + 1, rope, Kc, Vc, compat, dt,
                                   attn_flash);
            rmsnorm1p_rows(&X[size_t(row * H)], fnw.data(), c.rms_norm_eps, hn.data(), 1, H,
                           compat, dt);
            gemm(w.lm_head ? *w.lm_head : *w.embed, hn.data(), &res.logits[size_t(k * V)], 1,
                 H, V, dt);
            tok = argmax(&res.logits[size_t(k * V)]);
            res.tokens.push_back(tok);
            std::memcpy(h_chain.data(), hn.data(), size_t(H) * 8); // h_nextn chains
            h_in = h_chain.data();
        }
        return res;
    }

} // namespace qwen35
