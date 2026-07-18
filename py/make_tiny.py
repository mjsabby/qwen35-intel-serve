#!/usr/bin/env python
"""Create a tiny random Qwen3.5 checkpoint that exercises the qwen3_5 /
qwen3_5_moe architecture (hybrid GDN + full-attention layers, attention output
gate, partial rope, zero-centered norms, optional MoE), saved through
transformers itself so the on-disk layout (nested config,
model.language_model.* names, tied/untied lm_head, bf16 storage) matches the
real checkpoints. The MTP head tensors (mtp.*) are appended to the safetensors
file directly — transformers has no module for them (they live in
_keys_to_ignore_on_load_unexpected), exactly like the real checkpoints."""

import argparse
import json
import os

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3_5Config, Qwen3_5MoeConfig
from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5MoeForConditionalGeneration


def randomize(model):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dim() >= 2:
                param.normal_(0.0, 0.05)
            elif name.endswith("linear_attn.norm.weight"):
                # RMSNormGated: plain (ones-centered) weight
                param.uniform_(0.5, 1.5)
            elif name.endswith("A_log"):
                param.copy_(torch.empty_like(param).uniform_(0.5, 8.0).log_())
            elif name.endswith("dt_bias"):
                param.uniform_(0.5, 1.5)
            elif "norm" in name.lower() or "layernorm" in name:
                # Qwen3_5RMSNorm weights are zero-centered ((1+w) applied at
                # runtime); keep them away from the degenerate all-zeros init
                param.uniform_(-0.5, 0.5)
            else:
                param.uniform_(-0.5, 0.5)


def mtp_tensors(tc, moe, dtype):
    """Random mtp.* tensors matching the real checkpoints' layout."""
    H = tc["hidden_size"]
    D = tc["head_dim"]
    nq = tc["num_attention_heads"]
    nkv = tc["num_key_value_heads"]

    def w(*shape, std=0.05):
        return torch.randn(*shape, dtype=torch.float32).mul_(std).to(dtype)

    def zc(n):  # zero-centered norm weight
        return torch.empty(n, dtype=torch.float32).uniform_(-0.5, 0.5).to(dtype)

    t = {
        "mtp.fc.weight": w(H, 2 * H),
        "mtp.pre_fc_norm_embedding.weight": zc(H),
        "mtp.pre_fc_norm_hidden.weight": zc(H),
        "mtp.norm.weight": zc(H),
        "mtp.layers.0.input_layernorm.weight": zc(H),
        "mtp.layers.0.post_attention_layernorm.weight": zc(H),
        "mtp.layers.0.self_attn.q_proj.weight": w(nq * D * 2, H),
        "mtp.layers.0.self_attn.k_proj.weight": w(nkv * D, H),
        "mtp.layers.0.self_attn.v_proj.weight": w(nkv * D, H),
        "mtp.layers.0.self_attn.o_proj.weight": w(H, nq * D),
        "mtp.layers.0.self_attn.q_norm.weight": zc(D),
        "mtp.layers.0.self_attn.k_norm.weight": zc(D),
    }
    if moe:
        E, Im, Is = tc["num_experts"], tc["moe_intermediate_size"], tc["shared_expert_intermediate_size"]
        t.update({
            "mtp.layers.0.mlp.gate.weight": w(E, H),
            "mtp.layers.0.mlp.experts.gate_up_proj": w(E, 2 * Im, H),
            "mtp.layers.0.mlp.experts.down_proj": w(E, H, Im),
            "mtp.layers.0.mlp.shared_expert.gate_proj.weight": w(Is, H),
            "mtp.layers.0.mlp.shared_expert.up_proj.weight": w(Is, H),
            "mtp.layers.0.mlp.shared_expert.down_proj.weight": w(H, Is),
            "mtp.layers.0.mlp.shared_expert_gate.weight": w(1, H),
        })
    else:
        I = tc["intermediate_size"]
        t.update({
            "mtp.layers.0.mlp.gate_proj.weight": w(I, H),
            "mtp.layers.0.mlp.up_proj.weight": w(I, H),
            "mtp.layers.0.mlp.down_proj.weight": w(H, I),
        })
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--untie", action="store_true", help="untied lm_head (extra lm_head.weight)")
    p.add_argument("--moe", action="store_true", help="qwen3_5_moe (35B-A3B style) layers")
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--no-mtp", action="store_true", help="skip the mtp.* head tensors")
    a = p.parse_args()

    torch.manual_seed(a.seed)

    # Mirrors the 27B text_config structure at miniature scale: hybrid 3:1
    # linear/full pattern, dual GDN head counts (GQA in the delta rule),
    # attention output gate, partial (0.25) interleaved mrope, 262144-theta.
    text_config = dict(
        vocab_size=512,
        hidden_size=64,
        num_hidden_layers=a.layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hidden_act="silu",
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        tie_word_embeddings=not a.untie,
        attention_bias=False,
        attention_dropout=0.0,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=[
            "linear_attention" if (i + 1) % 4 else "full_attention" for i in range(a.layers)
        ],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        },
        mtp_num_hidden_layers=0 if a.no_mtp else 1,
        mtp_use_dedicated_embeddings=False,
    )
    if a.moe:
        text_config.update(
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=24,
        )
    else:
        text_config.update(intermediate_size=96)

    vision_config = dict(
        depth=2,
        hidden_size=32,
        hidden_act="gelu_pytorch_tanh",
        intermediate_size=48,
        num_heads=4,
        in_channels=3,
        patch_size=4,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=64,
        num_position_embeddings=64,
    )

    cfg_cls = Qwen3_5MoeConfig if a.moe else Qwen3_5Config
    mdl_cls = Qwen3_5MoeForConditionalGeneration if a.moe else Qwen3_5ForConditionalGeneration
    cfg = cfg_cls(
        text_config=text_config,
        vision_config=vision_config,
        tie_word_embeddings=not a.untie,
        image_token_id=500,
        video_token_id=501,
        vision_start_token_id=498,
        vision_end_token_id=499,
    )
    model = mdl_cls(cfg)
    randomize(model)
    model = model.to(torch.bfloat16)
    model.save_pretrained(a.out, safe_serialization=True)

    # append the MTP head tensors the way the real checkpoints carry them
    if not a.no_mtp:
        st_path = os.path.join(a.out, "model.safetensors")
        assert os.path.exists(st_path), "expected a single-shard tiny checkpoint"
        tensors = load_file(st_path)
        tensors.update(mtp_tensors(text_config, a.moe, torch.bfloat16))
        save_file(tensors, st_path, metadata={"format": "pt"})

    # make sure the saved config carries the mtp/full-attention-interval keys
    cfg_path = os.path.join(a.out, "config.json")
    with open(cfg_path) as f:
        saved = json.load(f)
    tc = saved.get("text_config", saved)
    changed = False
    for k in ("mtp_num_hidden_layers", "mtp_use_dedicated_embeddings"):
        if k not in tc and k in text_config:
            tc[k] = text_config[k]
            changed = True
    if changed:
        with open(cfg_path, "w") as f:
            json.dump(saved, f, indent=2)

    n_params = sum(p.numel() for p in model.parameters())
    kind = "qwen3_5_moe" if a.moe else "qwen3_5"
    print(f"saved tiny {kind} ({n_params / 1e6:.2f}M params, layers={a.layers}, "
          f"tie={not a.untie}, mtp={not a.no_mtp}) to {a.out}")


if __name__ == "__main__":
    main()
