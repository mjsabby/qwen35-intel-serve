#!/usr/bin/env python
"""HF-transformers float64 reference forward for Qwen3.5/Qwen3.6 (text path;
model_type qwen3_5 / qwen3_5_moe).

Modes:
  --load full      : from_pretrained in f64 (tiny models / 0.8B).
  --load streamed  : model skeleton on meta, HF's own modules executed with
                     weights materialized layer-by-layer in f64 (peak RAM ~
                     embed + lm_head + 1 layer) — for the 27B/35B.

  --pure           : lift HF's hard-coded f32 casts to f64. Sites for this
                     architecture: RMSNorm internals ((1+w) kind), the gated
                     RMSNorm + its silu gate, rope tables/trig, the eager
                     attention softmax, the GDN f32 scan
                     (torch_chunk_gated_delta_rule's .to(float32)), the
                     A_log/a f32 casts in the g computation, and (MoE) the
                     router softmax. Precision-only patch; formulas and order
                     of operations stay HF's own code.

  --dtype bf16|f16 : stock torch execution in that dtype (from_pretrained in
                     the storage dtype, eager attention) — the production
                     behavior the oracle's quirk floor is measured against.

  --mtp            : run the in-checkpoint MTP head (mtp.*) draft loop after
                     prefill. transformers has no module for these tensors;
                     the reference implemented here mirrors llama.cpp's
                     draft-mtp semantics (see src/mtp.hpp) using HF's own
                     (patched) building blocks in f64.

Dumps logits.bin (f64 [T,V]) + meta.json (+ hidden_XX.bin with --dump-hidden)
into --out DIR."""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import parse_ids, resolve_model, write_f64, write_meta  # noqa: E402

import transformers  # noqa: E402
from transformers import AutoConfig  # noqa: E402
from transformers.models.qwen3_5 import modeling_qwen3_5 as MQ  # noqa: E402
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as MQM  # noqa: E402
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402


def model_class(cfg):
    arch = getattr(cfg, "architectures", None)
    if arch:
        return getattr(transformers, arch[0])
    return transformers.Qwen3_5ForConditionalGeneration


def is_moe(cfg):
    return cfg.model_type in ("qwen3_5_moe", "qwen3_5_moe_text")


# ---------------------------------------------------------------- pure-f64 patch

def pure_inv_freq(tc):
    """inv_freq recomputed in f64 — same formula as
    Qwen3_5TextRotaryEmbedding.compute_default_rope_parameters."""
    rp = tc.rope_parameters
    theta = float(rp["rope_theta"])
    partial = float(rp.get("partial_rotary_factor", 1.0))
    head_dim = getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads
    dim = int(head_dim * partial)
    return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))


def chunk_rule_pure(query, key, value, g, beta, chunk_size=64, initial_state=None,
                    output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
    """torch_chunk_gated_delta_rule with the .to(float32) casts lifted —
    identical structure and op order otherwise (modeling_qwen3_5.py L248-326)."""
    if use_qk_l2norm_in_kernel:
        query = MQ.l2norm(query, dim=-1, eps=1e-6)
        key = MQ.l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous() for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device),
                      diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype,
                    device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2)
            @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1,
                                          core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous()
    return core_attn_out, last_recurrent_state


def recurrent_rule_pure(query, key, value, g, beta, initial_state, output_final_state,
                        use_qk_l2norm_in_kernel=False):
    """torch_recurrent_gated_delta_rule, casts lifted (L329-370)."""
    if use_qk_l2norm_in_kernel:
        query = MQ.l2norm(query, dim=-1, eps=1e-6)
        key = MQ.l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous() for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale
    core_attn_out = torch.zeros(batch_size, num_heads, sequence_length, v_head_dim,
                                dtype=value.dtype, device=value.device)
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype,
                    device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)
        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)
    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous()
    return core_attn_out, last_recurrent_state


def make_gdn_forward_pure(M):
    """Qwen3_5GatedDeltaNet.forward with the g-computation f32 casts lifted
    (L522: A_log.float() / a.float()); the prefill/no-prior-state path only."""

    def gdn_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        assert attention_mask is None or (attention_mask.shape[0] == 1), "batch 1 only"
        assert cache_params is None or not cache_params.has_previous_state(self.layer_idx), \
            "pure reference covers the prefill path only"
        batch_size, seq_len, _ = hidden_states.shape

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        if cache_params is not None:
            new_conv_state = F.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))
            cache_params.update_conv_state(new_conv_state, self.layer_idx)
        mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, : mixed_qkv.shape[-1]])
        mixed_qkv = mixed_qkv.transpose(1, 2)

        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.exp() * F.softplus(a + self.dt_bias)  # f32 casts lifted
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=None,
            output_final_state=cache_params is not None, use_qk_l2norm_in_kernel=True,
            cu_seqlens=kwargs.get("cu_seq_lens_q"))
        if cache_params is not None:
            cache_params.update_recurrent_state(last_recurrent_state, self.layer_idx)

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)

    return gdn_forward


def apply_pure_f64_patches(tc):
    # (1) RMSNorm ((1+w) kind) without the .float()/.type_as() round-trip
    def rms_forward(self, x):
        ms = x.pow(2).mean(-1, keepdim=True) + self.eps
        out = x * torch.rsqrt(ms)
        return out * (1.0 + self.weight)

    # (2) gated RMSNorm (GDN output): f32 chain + f32 silu gate lifted
    def rmsg_forward(self, hidden_states, gate=None):
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states
        return hidden_states * F.silu(gate)

    # (3) rope in f64: f64 inv_freq + f64 trig, mrope reassembly unchanged
    f64_inv = pure_inv_freq(tc)

    def rope_forward(self, x, position_ids):
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        inv = f64_inv.to(x.device)
        inv_expanded = inv[None, None, :, None].expand(3, position_ids.shape[1], -1, 1)
        pos = position_ids[:, :, None, :].to(torch.float64)
        freqs = (inv_expanded @ pos).transpose(2, 3)
        freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    # (4) eager attention with dtype-preserving softmax
    def eager_pure(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = MQ.repeat_kv(key, module.num_key_value_groups)
        value_states = MQ.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, attn_weights

    # (5) MoE router without the forced-f32 softmax
    def router_pure(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        router_probs = torch.nn.functional.softmax(router_logits, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        return router_logits, router_top_value, router_indices

    for M in (MQ, MQM):
        pfx = "Qwen3_5Moe" if M is MQM else "Qwen3_5"
        getattr(M, pfx + "RMSNorm").forward = rms_forward
        getattr(M, pfx + "RMSNormGated").forward = rmsg_forward
        getattr(M, pfx + "TextRotaryEmbedding").forward = rope_forward
        getattr(M, pfx + "GatedDeltaNet").forward = make_gdn_forward_pure(M)
        # module-level functions are looked up at GatedDeltaNet.__init__ time —
        # patch before model construction
        M.torch_chunk_gated_delta_rule = chunk_rule_pure
        M.torch_recurrent_gated_delta_rule = recurrent_rule_pure
        M.eager_attention_forward = eager_pure
    MQM.Qwen3_5MoeTopKRouter.forward = router_pure

    try:
        if "eager" in ALL_ATTENTION_FUNCTIONS:
            try:
                ALL_ATTENTION_FUNCTIONS.register("eager", eager_pure)
            except Exception:
                ALL_ATTENTION_FUNCTIONS["eager"] = eager_pure
    except TypeError:
        pass
    resolved = ALL_ATTENTION_FUNCTIONS.get_interface("eager", MQ.eager_attention_forward)
    assert resolved is eager_pure, "failed to route eager attention to the pure-f64 version"


# ---------------------------------------------------------------- streamed loading

class StreamedWeights:
    def __init__(self, snap):
        from safetensors import safe_open

        index_path = os.path.join(snap, "model.safetensors.index.json")
        self.handles = {}
        self.where = {}
        if os.path.exists(index_path):
            wm = json.load(open(index_path))["weight_map"]
            for name, fname in wm.items():
                self.where[name] = fname
            files = sorted(set(wm.values()))
        else:
            files = ["model.safetensors"]
        for fname in files:
            self.handles[fname] = safe_open(os.path.join(snap, fname), framework="pt",
                                            device="cpu")
            if not self.where:
                for name in self.handles[fname].keys():
                    self.where[name] = fname
        if not os.path.exists(index_path):
            for fname, h in self.handles.items():
                for name in h.keys():
                    self.where[name] = fname

    def has(self, name):
        return name in self.where

    def get(self, name):
        return self.handles[self.where[name]].get_tensor(name)


def materialize(module, prefix, weights, dtype=torch.float64):
    module.to_empty(device="cpu")
    sd = {}
    for name, _ in module.named_parameters():
        full = prefix + name
        assert weights.has(full), f"checkpoint missing parameter {full}"
        sd[name] = weights.get(full).to(dtype)
    for name, _ in module.named_buffers():
        full = prefix + name
        if weights.has(full):
            sd[name] = weights.get(full).to(dtype)
    missing, unexpected = module.load_state_dict(sd, strict=False)
    assert not unexpected, f"unexpected keys {unexpected}"
    param_names = {n for n, _ in module.named_parameters()}
    for m in missing:
        assert m not in param_names, f"parameter {m} not materialized"


def build_streamed(snap, cfg):
    weights = StreamedWeights(snap)

    torch.set_default_dtype(torch.float64)
    with torch.device("meta"):
        model = model_class(cfg)(cfg)
    model = model.to(torch.float64)
    model.eval()

    lm = model.model.language_model
    # non-persistent buffers were created on meta: rebuild on cpu (fresh module
    # gives exactly the init-time f32 inv_freq buffer)
    lm.rotary_emb = lm.rotary_emb.__class__(cfg.get_text_config())

    materialize(lm.embed_tokens, "model.language_model.embed_tokens.", weights)
    materialize(lm.norm, "model.language_model.norm.", weights)
    if getattr(cfg, "tie_word_embeddings", False):
        model.lm_head.weight = lm.embed_tokens.weight
    else:
        materialize(model.lm_head, "lm_head.", weights)
    # model.model.visual stays on meta — never executed on the text path

    for i, layer in enumerate(lm.layers):
        prefix = f"model.language_model.layers.{i}."

        def pre_hook(module, args, kwargs, prefix=prefix):
            materialize(module, prefix, weights)
            return None

        def post_hook(module, args, kwargs, output, i=i):
            module.to("meta")
            return None

        layer.register_forward_pre_hook(pre_hook, with_kwargs=True)
        layer.register_forward_hook(post_hook, with_kwargs=True)

    return model


# ---------------------------------------------------------------- MTP reference

def run_mtp(model, cfg, snap, ids, prenorm_h, backbone_logits, n_draft):
    """The mtp.* draft head, llama.cpp draft-mtp semantics (see src/mtp.hpp):
    prefill rows p=(ids[p], h_{p-1}) build the MTP KV, then greedy drafting
    chains the head's own post-norm hidden. Built from HF's own (possibly
    pure-patched) classes in f64, weights straight from the checkpoint."""
    tc = cfg.get_text_config()
    weights = StreamedWeights(snap)
    H = tc.hidden_size
    moe = is_moe(cfg)
    M = MQM if moe else MQ
    pfx = "Qwen3_5Moe" if moe else "Qwen3_5"

    torch.set_default_dtype(torch.float64)
    full_idx = tc.layer_types.index("full_attention")
    layer = getattr(M, pfx + "DecoderLayer")(tc, full_idx).to(torch.float64)
    materialize(layer, "mtp.layers.0.", weights)
    layer.eval()

    def norm_from(name):
        n = getattr(M, pfx + "RMSNorm")(H, eps=tc.rms_norm_eps).to(torch.float64)
        with torch.no_grad():
            n.weight.copy_(weights.get(name).to(torch.float64))
        return n

    enorm = norm_from("mtp.pre_fc_norm_embedding.weight")
    hnorm = norm_from("mtp.pre_fc_norm_hidden.weight")
    fnorm = norm_from("mtp.norm.weight")
    fc = torch.nn.Linear(2 * H, H, bias=False).to(torch.float64)
    with torch.no_grad():
        fc.weight.copy_(weights.get("mtp.fc.weight").to(torch.float64))

    emb = model.get_input_embeddings()
    lm_head = model.lm_head
    rotary = model.model.language_model.rotary_emb

    from transformers.cache_utils import DynamicCache
    cache = DynamicCache()

    T = len(ids)
    x_probe = torch.zeros(1, 1, H, dtype=torch.float64)

    def mtp_row(tok, h_in, pos):
        e = emb(torch.tensor([[tok]], dtype=torch.long))
        x = fc(torch.cat([enorm(e), hnorm(h_in)], dim=-1))
        pos_t = torch.tensor([[pos]], dtype=torch.long)
        cos, sin = rotary(x_probe, pos_t)
        out = layer(x, position_embeddings=(cos, sin), attention_mask=None,
                    position_ids=pos_t, past_key_values=cache, use_cache=True)
        hn = fnorm(out)
        return hn

    with torch.inference_mode():
        # prefill rows 0..T-1: (ids[p], h_{p-1}); h_{-1} = zeros
        for p in range(T):
            h_in = prenorm_h[:, p - 1:p, :] if p else torch.zeros(1, 1, H, dtype=torch.float64)
            mtp_row(ids[p], h_in, p)

        sampled = int(np.argmax(backbone_logits[-1]))
        tok = sampled
        h_in = prenorm_h[:, T - 1:T, :]
        draft_logits, draft_tokens = [], []
        for k in range(n_draft):
            hn = mtp_row(tok, h_in, T + k)
            logits = lm_head(hn)
            tok = int(torch.argmax(logits[0, 0]))
            draft_logits.append(logits)
            draft_tokens.append(tok)
            h_in = hn
    return sampled, torch.cat(draft_logits, dim=1)[0].to(torch.float64).numpy(), draft_tokens


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="snapshot dir or repo id (local HF cache)")
    p.add_argument("--ids", required=True, help="comma/space separated token ids, or a file")
    p.add_argument("--out", required=True)
    p.add_argument("--load", choices=["full", "streamed"], default="full")
    p.add_argument("--pure", action="store_true", help="lift HF's f32 casts to f64")
    p.add_argument("--dtype", choices=["f64", "bf16", "f16"], default="f64",
                   help="storage dtype; f64 = reference, bf16/f16 = stock torch execution")
    p.add_argument("--dump-hidden", action="store_true")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--mtp", action="store_true", help="run the mtp.* draft head after prefill")
    p.add_argument("--draft", type=int, default=8)
    a = p.parse_args()

    if a.threads:
        torch.set_num_threads(a.threads)

    snap = resolve_model(a.model)
    ids = parse_ids(a.ids)
    os.makedirs(a.out, exist_ok=True)

    cfg = AutoConfig.from_pretrained(snap, local_files_only=True)
    tc = cfg.get_text_config()
    cfg._attn_implementation = "eager"
    tc._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    tc._experts_implementation = "eager"

    lp = a.dtype != "f64"
    rdt = {"bf16": torch.bfloat16, "f16": torch.float16}.get(a.dtype)
    if a.pure and lp:
        raise SystemExit("--pure --dtype (instrumented lp reference) not implemented yet")
    if a.pure:
        apply_pure_f64_patches(tc)

    if lp:
        assert a.load == "full", "stock low-precision runs load the checkpoint directly"
        model = model_class(cfg).from_pretrained(
            snap, dtype=rdt, attn_implementation="eager",
            experts_implementation="eager", local_files_only=True)
        model.eval()
    elif a.load == "full":
        model = model_class(cfg).from_pretrained(
            snap, dtype=torch.float64, attn_implementation="eager",
            experts_implementation="eager", local_files_only=True)
        model.eval()
    else:
        model = build_streamed(snap, cfg)

    lm = model.model.language_model
    assert lm.layers[full_attn_index(tc)].self_attn.config._attn_implementation == "eager"
    want = rdt if lp else torch.float64
    for _, prm in lm.named_parameters():
        assert prm.dtype == want or prm.is_meta, prm.dtype

    # the MTP head consumes the PRE-final-norm hidden states: capture the
    # input of the final norm
    prenorm = {}
    if a.mtp:
        def pre_norm_hook(module, args):
            prenorm["h"] = args[0].detach().clone()
        lm.norm.register_forward_pre_hook(pre_norm_hook)

    input_ids = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=False,
                    output_hidden_states=a.dump_hidden)

    logits = out.logits[0].to(torch.float64).numpy()
    shape = write_f64(os.path.join(a.out, "logits.bin"), logits)
    print(f"logits shape {shape}", flush=True)

    n_hidden = 0
    if a.dump_hidden:
        hs = out.hidden_states
        n_hidden = len(hs)
        print(f"captured {n_hidden} hidden-state tensors, each {list(hs[0].shape)}", flush=True)
        for i, h in enumerate(hs):
            write_f64(os.path.join(a.out, f"hidden_{i:02d}.bin"), h[0].to(torch.float64).numpy())

    if a.mtp:
        sampled, draft_logits, draft_tokens = run_mtp(
            model, cfg, snap, ids, prenorm["h"], logits, a.draft)
        mdir = os.path.join(a.out, "mtp")
        os.makedirs(mdir, exist_ok=True)
        write_f64(os.path.join(mdir, "logits.bin"), draft_logits)
        with open(os.path.join(mdir, "meta.json"), "w") as f:
            json.dump(dict(kind="hf_reference_mtp", ids=ids, T=a.draft,
                           V=int(draft_logits.shape[-1]), sampled_token=sampled,
                           draft_tokens=draft_tokens, pure=a.pure, n_hidden=0), f, indent=1)
        print("mtp sampled:", sampled, "drafted tokens:", draft_tokens, flush=True)

    top = np.argsort(logits[-1])[::-1][:5]
    print("last-position top5:", [(int(t), round(float(logits[-1, t]), 6)) for t in top])

    write_meta(a.out, dict(
        kind="hf_reference", model=os.path.abspath(snap), ids=ids, T=len(ids),
        V=int(logits.shape[-1]), load=a.load, pure=a.pure, dtype=a.dtype,
        n_hidden=n_hidden, torch=torch.__version__,
    ))


def full_attn_index(tc):
    return tc.layer_types.index("full_attention")


if __name__ == "__main__":
    main()
