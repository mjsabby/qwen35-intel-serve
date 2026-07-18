#!/bin/bash
# Real-checkpoint verification: Qwen3.5-0.8B (full-load ref), Qwen3.6-27B and
# Qwen3.6-35B-A3B (streamed ref — hours of torch-f64 time each). Prompts are
# re-encoded per model tokenizer.
set -e
PY=/home/muks/torch/bin/python
PROMPT="Explain, in careful detail and with several worked examples, why the sky appears blue during the day, red and orange at sunset, and black at night. Include the physics of Rayleigh scattering, the wavelength dependence of scattering intensity, how the human eye's spectral sensitivity interacts with the scattered spectrum, and why the moon's sky looks different. Then summarize the whole explanation as a haiku."
mkdir -p out

verify() { # model ids load
  local m=$1 ids=$2 load=$3 tag=$(basename $1)
  echo "=== $m (pure-f64 + MTP) ==="
  ./qwen35-oracle --model $m --ids $ids --out out/cpp_$tag --dump-hidden --mtp --draft 8 2>/dev/null | tail -2
  $PY py/ref_forward.py --model $m --ids $ids --out out/ref_$tag --pure --dump-hidden --mtp --draft 8 --load $load 2>/dev/null | tail -1
  $PY py/diff_logits.py out/ref_$tag out/cpp_$tag --assert-max-abs 1e-10 | grep -E "max abs|argmax|top-20"
  $PY py/diff_logits.py out/ref_$tag/mtp out/cpp_$tag/mtp --assert-max-abs 1e-10 | grep -E "max abs|argmax"
}

$PY py/encode_prompt.py --model Qwen/Qwen3.5-0.8B --prompt "$PROMPT" --chat --out out/ids_08b.txt
verify Qwen/Qwen3.5-0.8B out/ids_08b.txt full

echo "=== Qwen3.5-0.8B bf16 bitwise gate ==="
./qwen35-oracle --model Qwen/Qwen3.5-0.8B --ids out/ids_08b.txt --out out/cpp_08b_lp --dtype bf16 >/dev/null 2>&1
$PY py/ref_forward.py --model Qwen/Qwen3.5-0.8B --ids out/ids_08b.txt --out out/ref_08b_lp --pure --dtype bf16 >/dev/null 2>&1
cmp out/ref_08b_lp/logits.bin out/cpp_08b_lp/logits.bin && echo "0.8B bf16 BITWISE OK"

$PY py/encode_prompt.py --model Qwen/Qwen3.6-27B --prompt "$PROMPT" --chat --out out/ids_27b.txt
verify Qwen/Qwen3.6-27B out/ids_27b.txt streamed

$PY py/encode_prompt.py --model Qwen/Qwen3.6-35B-A3B --prompt "$PROMPT" --chat --out out/ids_35b.txt
verify Qwen/Qwen3.6-35B-A3B out/ids_35b.txt streamed

echo "ALL FAMILY GATES PASSED"
