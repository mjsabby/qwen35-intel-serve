# Float64 CPU oracle

This project began as `qwen35-f64-oracle`. The original target remains
available as `qwen35-oracle` and is intentionally independent of the SYCL
production engine.

It loads Qwen3.5/Qwen3.6 safetensors through the in-repo resolver and computes
the batch-1 text model in IEEE float64. Fixed reduction orders, explicitly
implemented elementary functions, `-ffp-contract=off`, and identical scalar
and AVX-512 operation sequences make it deterministic across threads and
kernel selection. It covers the dense and 256-expert MoE text paths and the
checkpoint's MTP draft layer.

Build and run:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target qwen35-oracle

./build/qwen35-oracle \
  --model Qwen/Qwen3.6-27B \
  --ids 248045,846,198 \
  --out out/oracle
```

Useful modes include `--dump-hidden`, `--threads`, `--kernels scalar`,
`--gdn recurrent`, `--dtype bf16|f16`, `--attn flash`, and `--mtp --draft N`.
The low-precision modes are deterministic semantic twins used to establish a
reasonable correctness envelope for accelerator implementations; they are
not the fast serving engine.

The oracle consumes token IDs so tokenizer behavior is not confounded with
model math. `py/encode_prompt.py` renders a prompt with the checkpoint
tokenizer, and `py/diff_logits.py`/`py/diff_lp.py` compare result directories.

Detailed equations and reference provenance are in
[ARCHITECTURE.md](../ARCHITECTURE.md). Layer-by-layer comparisons against the
installed Transformers implementation, real-checkpoint error tables, MTP
gates, low-precision gates, and CPU performance are in
[VERIFICATION.md](../VERIFICATION.md).

The production GPU vision implementation is validated separately against
the checkpoint processor and Hugging Face outputs. The float64 target's
historical text-only scope does not limit GPU image/video serving.
