# GPU engine

The production engine is a separate implementation from the float64 CPU
oracle. `src/gpu/gpu_model.cpp` owns Qwen orchestration,
`src/gpu/vision_model.cpp` owns the vision tower, and
`src/gpu/sycl_backend.cpp` provides the SYCL/Level-Zero kernels and oneDNN
dispatch. `src/gpu/c_api.cpp` is the stable C ABI used by Python.

## Target

- Intel Arc Pro B70 (`bmg-g31`), one or two devices.
- oneAPI 2026.0, Level-Zero, AOT `spir64_gen`.
- oneDNN enabled by default for prefill-sized BF16 GEMMs, attention, and fast
  speculative verification.
- Batch 1, one in-flight generation per model.

The implementation deliberately supports exactly one or two cards. Extending
it past two would require a different collective topology and a new
determinism audit.

## Parallel layout

Weights and persistent state are allocated once at model construction.

| component | split |
|---|---|
| embedding and LM head | contiguous vocabulary rows |
| full attention | query and KV heads |
| Gated DeltaNet | key/value heads and projection rows |
| dense MLP | gate/up output columns; down input columns |
| MoE experts | contiguous expert ranges |
| shared expert | intermediate dimension |
| full-attention KV | KV heads |
| MTP decoder | same split as a normal text layer |
| vision tower | device 0 |

Each card produces a fixed-order F32 partial for row-parallel outputs. With
two cards, the backend pulls the peer partial through device-to-device copy
into local memory and performs the same local add/round sequence on both
cards. Kernels do not use cross-device atomics or unordered reductions.

## Execution tiers

Decode is dominated by weights and launch latency, so it uses specialized
BF16 GEMV or Q8 MMVQ kernels, fused split projections, fused attention, and
batched expert GEMV. Prefill reuses weights over token tiles and dispatches
eligible work to oneDNN/XMX. MoE prefill groups selected rows by expert;
singleton experts share one batched kernel rather than rereading each expert
matrix separately.

### Gated DeltaNet scan

Three of every four layers are linear-attention layers, so the recurrent scan
runs three times as often as full attention and is the single largest prefill
cost on this architecture. `gdn_scan_slm<LPD>` stages the whole `[dk, dv]`
head state into SLM once per call and writes it back once, and gives each
output column `LPD` cooperating lanes so the dependent fma chain is `dk/LPD`
long instead of `dk`. The work-group is `LPD * dv` and `LPD` steps down on its
own if a head geometry would exceed the device's work-group ceiling; a state
too large for SLM falls back to `gdn_recurrent_global`, the device-memory
reference the SLM path is checked against.

Every reduction order in the scan is fixed by `(dk, dv, LPD)` and never by the
token count, so a `T`-token call stays bitwise equal to `T` single-token
calls. That is the property the split-final-token prefill relies on. `LPD > 1`
sums each `j` range as interleaved partials joined by a fixed binary tree, so
it is deterministic but not bit-identical to `LPD = 1`; it is refereed against
the float64 oracle instead (`py/diff_gpu_oracle.py`). See
[the cross-implementation comparison](comparison.md) for the tier sweep and
the gates.

The hybrid stack stores K/V only for every fourth full-attention layer.
Gated DeltaNet layers retain convolution history and recurrent matrix state,
whose size does not grow with context. MTP adds one full-attention draft
cache. `serve.chatlib.kv_bytes_per_token` derives the exact cache slope from
the checkpoint:

```text
full_layers × local_kv_heads × head_dim × (K+V) × sizeof(bf16)
```

The auto planner then subtracts checkpoint residency, quantization,
device-0 vision skew, chunk scratch, and MTP overhead from a conservative B70
budget. Its result is a startup allocation target, not a promise that every
possible media/prompt combination has identical headroom; the server also
prints actual free VRAM.

## Static allocation

`Engine` and `SpecEngine` use this startup sequence by default:

1. reserves backend Q8 activation scratch from model dimensions, including
   the worst prompt-dependent set of local singleton MoE experts;
2. executes a maximum-width chunk at maximum cache depth to materialize
   oneDNN, attention, dequantization, and prefill workspaces;
3. executes a one-token decode at maximum depth;
4. resets text, recurrent, and MTP state;
5. arm allocation seal mode 2 after prewarm returns.

Any later call to the engine's device allocator aborts and prints a
backtrace. This is intentionally strict: a model/context either fits during
startup or does not fail halfway through an agent turn. The server's
`--lazy-allocations` escape hatch is for diagnosis and unusually tight
experiments.

Host Python objects, tokenizer work, decoded media, and request bookkeeping
are not GPU allocations and are outside this seal.

## Q8_0

Q8 mode quantizes each BF16 checkpoint matrix at load, row-wise in 32-element
blocks, retaining signed int8 values and FP16 scales. It is a separate
accuracy tier from BF16. Decode can quantize the activation once per
32-element block and use int8 dot products; prefill normally dequantizes a
weight matrix to a reusable BF16 scratch surface and runs the XMX path.

The engine does not accept a GGUF file. Quantization is deterministic and
happens while loading the original safetensors, so model metadata, vision,
and MTP remain in one checkpoint.

## Vision and video

The vision path implements the checkpoint tower directly:

- spatial/temporal patch projection;
- learned positional interpolation;
- 2-D rotary positions;
- block-local causal structure for video frames;
- transformer blocks and spatial merger;
- replacement of image/video placeholder rows in text embeddings;
- 3-D text M-RoPE positions.

Video frames are represented as separate vision grids with timestamp text
between frames, matching the checkpoint processor. Image and video blocks
may be interleaved in one prompt. The default upfront capacity is 4096 raw
vision patches and can be changed with `ORACLE_MAX_VISION_PATCHES`.

## Useful controls

| control | purpose |
|---|---|
| `--gpus 1|2` | tensor-parallel width |
| `--pin-gpu IDX[,IDX]` | Level-Zero device selection |
| `--q8` | Q8_0 weight tier |
| `--max-seq N` | allocated context |
| `--chunk N` | maximum prefill chunk |
| `--no-flash-prefill` | disable oneDNN/flash prefill tier |
| `--lazy-allocations` | skip serving prewarm |
| `--seal-allocs 0|1|2` | off, log, or abort on later GPU allocation |
| `ORACLE_MAX_VISION_PATCHES=N` | upfront vision capacity |
| `ORACLE_GPU_NO_DNNL=1` | diagnostic oneDNN A/B |
| `ORACLE_GPU_MMVQ=0|1` | diagnostic Q8 decode variant pin |

The additional `ORACLE_GPU_*` variables in the backend are forensic tuning
switches. They are not stable serving API and should stay unset in production.

## Benchmarking

Use `tools/bench.sh`; it loads through the shared library and measures the
same prefix handling, final-token decode kernel, logits transfer, and host
sampling used by the server. Median per-case timing, acceptance, and
post-prewarm VRAM are emitted. Example:

```bash
./tools/bench.sh \
  --model Qwen/Qwen3.6-35B-A3B --gpus 2 --q8 \
  --prompt-tokens 16,128,1024 --decode 64 --repeats 3
```

For comparisons, pass independently collected numbers through
`--llama-pp`/`--llama-tg`. The harness never searches another installation.
