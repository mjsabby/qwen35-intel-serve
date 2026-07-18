# Qwen3.5/Qwen3.6 — exact text-path specification (oracle contract)

Source of truth: `transformers 5.13.0` installed at
`/home/muks/torch/lib/python3.14/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py`
(and `models/qwen3_5_moe/modeling_qwen3_5_moe.py` for the MoE variant; line
numbers marked "moe" refer to that file). Verified checkpoints ship
`architectures: ["Qwen3_5ForConditionalGeneration"]` /
`["Qwen3_5MoeForConditionalGeneration"]`; both Qwen3.5-* and Qwen3.6-* use
these classes.

The oracle implements the **text-only** path: `input_ids → logits`, batch = 1,
no padding, `attn_implementation="eager"` semantics, `model.eval()`. For
text-only inputs `Qwen3_5ForConditionalGeneration.forward` reduces exactly to:
embedding → `Qwen3_5TextModel` decoder stack → final RMSNorm → `lm_head`
(multimodal merging is skipped when no pixel values are passed, L1553-1573;
position_ids fall back to `arange` expanded over the four mrope channels,
L1180-1191, making the interleaved M-RoPE the identity reassembly).

## Config (from checkpoint `config.json` → `text_config`)

| field | 0.8B | 27B | 35B-A3B |
|---|---|---|---|
| hidden_size H | 1024 | 5120 | 2048 |
| num_hidden_layers L | 24 | 64 | 40 |
| layer_types | 3 linear_attention : 1 full_attention, full at (i+1)%4==0 | same | same |
| vocab_size V | 248320 | 248320 | 248320 |
| full attn: heads / kv heads / head_dim D | 8 / 2 / 256 | 24 / 4 / 256 | 16 / 2 / 256 |
| GDN: k heads / v heads / dk / dv | 16 / 16 / 128 / 128 | 16 / 48 / 128 / 128 | 16 / 32 / 128 / 128 |
| linear_conv_kernel_dim | 4 | 4 | 4 |
| intermediate_size (dense) | 3584 | 17408 | — |
| MoE: E / top-k / I_moe / I_shared | — | — | 256 / 8 / 512 / 512 |
| rope θ / partial_rotary_factor | 1e7 / 0.25 → rot dim 64 | same | same |
| mrope_section (interleaved) | [11,11,10] | same | same |
| rms_norm_eps | 1e-6 | 1e-6 | 1e-6 |
| attention scaling | D^-0.5 (L658) | same | same |
| attn_output_gate | true (q_proj is 2× wide, L661-663) | same | same |
| tie_word_embeddings | **true** | false | false |
| mtp_num_hidden_layers | 1 | 1 | 1 |

Checkpoint tensor prefix: `model.language_model.…`; tensors are BF16 except
the 0.8B's `linear_attn.A_log` / `linear_attn.norm.weight` (F32 — both exactly
convertible to f64). Per linear_attention layer:
`linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj}.weight`,
`linear_attn.conv1d.weight [2·Kd+Vd, 1, 4]`, `linear_attn.{A_log,dt_bias} [nvh]`,
`linear_attn.norm.weight [dv]`. Per full_attention layer:
`self_attn.{q_proj,k_proj,v_proj,o_proj,q_norm,k_norm}.weight` (q_proj
`[2·nq·D, H]`). Every layer: `input_layernorm.weight`,
`post_attention_layernorm.weight`, dense `mlp.{gate_proj,up_proj,down_proj}`
or MoE `mlp.{gate.weight [E,H], experts.gate_up_proj [E,2I,H],
experts.down_proj [E,H,I], shared_expert.{gate,up,down}_proj,
shared_expert_gate.weight [1,H]}` (the packed 3D expert tensors may also be
serialized split per expert — `experts.{e}.gate_proj.weight` etc.; the
values and compute are identical). Global: `embed_tokens.weight [V,H]`,
`norm.weight [H]`, `lm_head.weight` (absent when tied). The `model.visual.*`
and `mtp.*` groups are outside `Qwen3_5ForCausalLM`
(`_keys_to_ignore_on_load_unexpected`, L1607); the oracle uses `mtp.*` only
under `--mtp`.

## Ops, in execution order

### 1. Embedding (L1147, L1173-1174)
`h[t,:] = embed_tokens[ids[t],:]` — plain lookup, **no scale**.

### 2. Positions and masks
`position_ids = arange(T)` expanded to the 4 mrope channels (L1180-1183);
`text_position_ids` (channel 0) drives the masks, channels 1-3 (t/h/w) drive
the rope — all equal for text. Masks (L1193-1206): full_attention layers get
`create_causal_mask` (`kv_idx <= q_idx`; eager materialization is additive
0/finfo.min — after softmax masked keys have exactly 0 probability, so the
oracle simply excludes them); linear_attention layers get
`create_recurrent_attention_mask`, consumed only by
`apply_mask_to_padding_states` (L207-216) which is a no-op at batch 1.

### 3. RoPE tables (L97-186)
`inv_freq[j] = θ^(-2j/rot)`, j ∈ [0, rot/2), rot = int(D·0.25) = 64
(L136-147). `freqs[c,t,j] = pos_c[t]·inv_freq[j]` per mrope channel c;
`apply_interleaved_mrope` (L171-186) overwrites the T channel's frequency
slots `1,4,7,…` with H and `2,5,8,…` with W — identity when all channels are
equal (text). `emb = cat(freqs, freqs)`; `cos/sin(emb)`;
`attention_scaling = 1.0`. HF computes inv_freq and cos/sin in **f32** even
in an f64 run (hard-coded `.float()` under a disabled-autocast region,
L156-167). Oracle computes them in f64 (see "Numerics policy").

### 4. RMSNorm — `Qwen3_5RMSNorm` (L740-757), zero-centered weight
`y = x · (mean(x²) + eps)^(-1/2) · (1 + w)`   (eps inside the rsqrt argument)
- **`1 + weight`** (unlike Qwen3; like Gemma) — weights are stored
  zero-centered; the GGUF converters add +1 for plain-norm runtimes.
- HF computes internals in f32 (`x.float()`, `weight.float()`, `.type_as(x)`,
  L750-754) even in f64 runs. Oracle: f64.

### 5. Decoder layer — `Qwen3_5DecoderLayer.forward` (L773-813), pre-norm
```
r = h
x = input_layernorm(h)
a = linear_attn(x)   |   self_attn(x)        # by layer_types[i]
h = r + a
r = h
x = post_attention_layernorm(h)
m = down_proj( silu(gate_proj(x)) * up_proj(x) )      # L735-737
h = r + m
```

### 6. Full attention — `Qwen3_5Attention.forward` (L676-721) + `eager_attention_forward` (L624-646)
```
qg = q_proj(x) → view [T, nq, 2D] → chunk: q = [..., :D], gate = [..., D:]
q → q_norm (RMSNorm (1+w) over D) → rope        # gate: raw, no norm/rope
k = k_proj(x) → k_norm → rope;  v = v_proj(x)   # no v norm
scores[hq, tq, tk] = (q·k) · D^-0.5             # GQA: kv head = hq // groups
softmax over tk ≤ tq (masked keys excluded); HF softmax is f32-forced (L641)
out = Σ_tk p·v → concat heads [T, nq·D]
out = out ⊙ sigmoid(gate)                        # per-element output gate, L717-718
attn_out = o_proj(out)
```
RoPE is **partial**: only dims [0, 64) rotate (rotate_half pairs (j, j+32));
dims [64, 256) pass through (apply_rotary_pos_emb, L574-609).

### 7. Gated DeltaNet — `Qwen3_5GatedDeltaNet.forward` (L441-563)
Let Kd = nkh·dk, Vd = nvh·dv, Cd = 2Kd+Vd, rep = nvh/nkh.
```
qkv = in_proj_qkv(x) [T, Cd]   (channel order q | k | v)
z   = in_proj_z(x)   [T, Vd];  b = in_proj_b(x) [T, nvh];  a = in_proj_a(x)
qkv = silu( causal_conv1d(qkv) )       # depthwise k=4, left zero-pad 3 (L501)
split → q,k [T, nkh, dk], v [T, nvh, dv]
β = sigmoid(b);  g = −exp(A_log) · softplus(a + dt_bias)      # L520-522
q,k → repeat_interleave to nvh heads (L523-525)
core = chunk_gated_delta_rule(q, k, v, g, β, l2norm_in_kernel=True)  # §7a
y = RMSNormGated(core, z) per (t, head) over dv               # §7b
out = out_proj(y [T, Vd])
```
Stock HF f32 casts here: `A_log.float()`, `a.float()` (L522), and the whole
scan (§7a) — all lifted to f64 by the oracle.

### 7a. Chunked delta rule — `torch_chunk_gated_delta_rule` (L248-326)
Per head, chunks of 64 (padded in HF; the oracle's ragged final chunk is
bitwise-identical since padded rows carry k=v=β=q=0):
```
l2norm: x · (Σx² + 1e-6)^-1/2 over dk (L242-245; runs in the input dtype)
q *= dk^-0.5 (applied after the kernel's dtype cast, L277-278)
per chunk: gc = cumsum(g); dec[i][j] = exp(gc_i − gc_j), j ≤ i
  Tm = −(k_β @ kᵀ ⊙ dec) strictly-lower;  forward substitution
    (row_i += row_i · Tm[:i,:i], L293-296);  Tm += I
  U = Tm @ v_β;  kcd = Tm @ (k_β ⊙ exp(gc))
  attn[i][j] = (q_i·k_j)·dec[i][j], j ≤ i
  v_new = U − kcd @ S;   out_i = (q_i ⊙ exp(gc_i)) @ S + Σ_{j≤i} attn[i][j]·v_new_j
  S = S·exp(gc_last) + Σ_i (k_i ⊙ exp(gc_last − gc_i)) ⊗ v_new_i
```
Stock HF casts q/k/v/β/g to **f32** for the whole scan (L264-266) — lifted.
`--gdn recurrent` runs `torch_recurrent_gated_delta_rule` (L329-370) instead:
`S = S·exp(g_t); Δ = (v_t − Sᵀk_t)·β_t; S += k_t ⊗ Δ; out = Sᵀq_t` —
algebraically identical, used as a numerical cross-check.

### 7b. Gated RMSNorm — `Qwen3_5RMSNormGated` (L189-204)
`y = (w ⊙ (x · (mean(x²)+eps)^-1/2)) ⊙ silu(z)` — plain (ones-centered)
weight, **not** `1+w`. Stock: the norm chain is f32 and the gate goes through
`F.silu(gate.to(float32))` (L195-204) — lifted.

### 8. MoE MLP — `Qwen3_5MoeSparseMoeBlock` (moe L798-817), replaces §5's MLP
- Router (moe L779-795): `logits = x @ W_router^T [T,E]`;
  `probs = softmax(logits)` — **f32-forced in stock** (`dtype=torch.float`,
  moe L790; lifted in pure mode); top-k by probability (k=8); renormalize the
  k weights by their sum; `.to(logits.dtype)`.
- Experts (moe L740-776, 3D packed): `gate_up_proj [E, 2I, H]` (first I rows
  = gate), `down_proj [E, H, I]`; per selected (token, expert):
  `down( silu(gate) ⊙ up ) · w`; accumulated per token in **ascending expert
  index** order (one_hot → nonzero loop + index_add_).
- Shared expert (moe L803-815): full SwiGLU MLP over I_shared, scaled by
  `sigmoid(shared_expert_gate(x))` (a [T,1] logit), added once:
  `out = experts + sigmoid(gate)·shared`.
- Note: routing is a discrete top-k decision — stock-f32 vs pure-f64
  probabilities can flip expert selection on near-ties; top-k ties break to
  the lower expert index (canonical; the instrumented reference uses a stable
  sort to match).

### 9. Final head (L1222, L1654-1667)
`h = norm(h)` (RMSNorm (1+w)) → `logits = h @ lm_head^T` (tied to
embed_tokens on the 0.8B). No softcap, no scaling.

## MTP ("NextN") draft head (`--mtp`)

transformers 5.13.0 ships **no module** for the `mtp.*` tensors (they are in
`_keys_to_ignore_on_load_unexpected`). The reference semantics are llama.cpp's
draft-mtp — `src/models/qwen35.cpp graph_mtp` +
`common/speculative.cpp common_speculative_impl_draft_mtp` — the production
consumer of these tensors:

- MTP row at position p pairs `(token x_p, backbone PRE-final-norm hidden
  h_{p−1})` ("h_nextn — the hidden state before the final output norm").
- Row compute: `x = fc( cat( rmsnorm1p(embed[x_p], pre_fc_norm_embedding),
  rmsnorm1p(h, pre_fc_norm_hidden) ) )` (fc `[H, 2H]`, embedding half first),
  then one full-attention Qwen3.5 decoder block (own KV cache, causal, rope
  at position p; **MoE FFN** on qwen3_5_moe checkpoints), then
  `hn = rmsnorm1p(x, mtp.norm)`, `logits = lm_head(hn)` (backbone head).
- Prefill: rows p = 0..T−1 with the prompt ids (h_{−1} = zero vector) fill
  the MTP KV cache. Greedy draft step k at position T+k: token = (k==0 ?
  argmax of the backbone's last-position logits : previous draft), hidden =
  (k==0 ? h_{T−1} from the backbone : the previous row's hn — drafting is
  autoregressive in the head's own post-norm hidden).
- All `mtp.*` norms are the zero-centered `(1+w)` kind (the GGUF converter
  adds +1 to every one of them, conversion/qwen.py L302; only
  `linear_attn.norm` is exempt — and the MTP block has none).

Verification note: draft tokens are discrete argmax decisions; near-ties
could diverge between implementations, so gates compare per-step logits and
tokens jointly.

## Numerics policy (oracle)

The oracle is **pure IEEE f64 end to end**: BF16/F32 weights are converted
exactly, every intermediate is computed in f64, and every reduction has a
**fixed, thread-count- and ISA-independent order** (parallelism only across
output rows / heads / positions; the delta-rule scan is sequential per head;
compiled with `-ffp-contract=off`, no fast-math). GEMM-class reductions —
linear-layer dots, attention q·k scores, the delta-rule's dk-dots — use the
8-lane fma-blocked order of `src/simd.hpp`: lane l accumulates elements
i ≡ l (mod 8) via IEEE fused multiply-add, lanes combine in the fixed tree
`((l0+l1)+(l2+l3)) + ((l4+l5)+(l6+l7))`, plus a sequential fma tail. The
AVX-512 execution (`vfmaddpd zmm`) and the scalar execution (`std::fma`,
selected by `--kernels scalar` or on machines without AVX-512) perform the
same abstract op sequence and are **bitwise identical**. The delta-rule's
per-output-element accumulations over chunk positions/state rows keep their
sequential ascending order (loops are merely interchanged for contiguous
access — bitwise-neutral), and norm/softmax/l2norm/conv reductions keep
their original sequential or 4-accumulator orders.

Stock HF, even when run in f64, rounds these through f32 (hard-coded casts):
RMSNorm internals (both kinds), RoPE tables, the eager attention softmax, the
gated-DeltaNet scan (its q/k/v/β/g casts), the A_log/a casts in the decay
computation, the gated norm's silu gate, and the MoE router softmax. The
oracle deliberately lifts all of these to f64 — it represents the model
function at maximum precision. Equivalence to HF is proven with a
precision-only patch of the reference (see VERIFICATION.md), plus a measured
gap to stock unpatched HF-f64.

`softplus` follows torch exactly: `x > 20 ? x : log1p(exp(x))` — `log1p` is a
FDLIBM port (≤1 ulp), so the GDN decay `g = −exp(A_log)·softplus(a+dt_bias)`
carries no avoidable error even for strongly negative `a`.

## Low-precision execution modes (`--dtype bf16|f16`)

The oracle can execute the model with **bf16 or f16 storage semantics**:
every tensor that a stock `from_pretrained(dtype=torch.bfloat16)` run
materializes is rounded to the storage dtype at exactly those points, with
**exact f64 arithmetic between them**. This defines a canonical,
platform-independent low-precision model function — the referee target for
GPU/accelerator implementations, which are bf16/f16-native.

**Rounding.** `rnd(x)` = RNE(f64→f32) then RNE(f32→bf16/f16) — torch's own
cast chain (`src/rounding.hpp`, measured in the gemma project against
`Tensor.to()` incl. double-rounding traps and f16 subnormals).

**Universal rules.**
- Weights: checkpoint bf16 bits used exactly in bf16 mode; rounded (the
  from_pretrained cast) for the 0.8B's f32-stored tensors and for f16 mode.
- Python-scalar constants take their f32 opmath value (`D^-0.5`, `dk^-0.5`).
- Every nn.Linear output rounds once after exact accumulation; residual adds,
  activations, elementwise products round once each.
- Compute-dtype upcasts (RMSNorm internals, softmax internals) are
  canonicalized to f64; one rounding lands where `.type_as()`/`.to(dtype)`
  does.
- **f32-materialized regions round each op to f32** (`rnd32`), exact f64
  between: the rope freq grid, the whole GDN scan (entry casts, per-chunk
  cumsum, decay exps, every matmul/product/sum in §7a, exit at
  `.to(initial_dtype)` → storage), the `g` chain, the gated norm's silu gate
  and its promoting product, and the MoE router softmax + renormalization.
- l2norm runs at storage granularity (per-op rounding) — it executes on
  storage tensors in stock, before the scan's f32 cast.
- Eager attention materializes S (matmul out and ·scaling separately) and P
  (at `.to(query.dtype)`); `--attn flash` skips both, rounding only the
  attention output — fused-kernel semantics. The output gate rounds sigmoid
  and the product. Rope application is three materializations
  (x·cos, rot(x)·sin, sum).
- MoE: expert outputs round as linears; the ·weight product and each
  expert's index_add_ accumulation round once, ascending expert order;
  **top-k ties break to the lower expert index** (stable sort in the
  instrumented reference). The shared expert's sigmoid gate, its product and
  the final add round once each.
- MTP under `--dtype` uses the same rules end to end.

Verified **bitwise** (zero differing bytes in logits and every per-layer
hidden dump) against the rounding-instrumented HF reference
(`py/ref_forward.py --pure --dtype bf16`) on the tiny family (dense, untied,
MoE; eager and flash; bf16 and f16) and on Qwen3.5-0.8B — see
VERIFICATION.md. The measured gap to *stock* torch bf16 is the
f32-scan/accumulation floor that separates any two correct bf16
implementations.
