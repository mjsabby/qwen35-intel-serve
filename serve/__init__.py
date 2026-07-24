"""Python serving frontend over the Qwen GPU engine (libqwen-intel-serve.so).

The engine (C++/SYCL, src/gpu/) does prefill/decode and hands back one f32
[vocab] logit vector per step; everything else — tokenizer, chat template
(HF apply_chat_template), sampler, stops, streaming, HTTP — lives here.
Run with the oneAPI environment sourced (setvars.sh), same as oracle-gpu.
"""

__version__ = "0.1.0"
