#!/bin/bash
# Full tiny-checkpoint gate suite: pure-f64 floor, MTP, recurrent cross-check,
# thread determinism, and the bitwise bf16/f16 low-precision gates.
set -e
PY=/home/muks/torch/bin/python
IDS=out/ids_tiny.txt
mkdir -p out
[ -f $IDS ] || python3 -c "
import random; random.seed(7)
print(','.join(str(random.randrange(512)) for _ in range(70)))" > $IDS

$PY py/make_tiny.py --out tiny_model
$PY py/make_tiny.py --out tiny_untied --untie --seed 99
$PY py/make_tiny.py --out tiny_moe --moe --seed 4242

for m in tiny_model tiny_untied tiny_moe; do
  echo "=== $m: pure-f64 gate ==="
  $PY py/ref_forward.py --model $m --ids $IDS --out out/ref_$m --pure --dump-hidden --mtp --draft 6 >/dev/null 2>&1
  ./qwen35-oracle --model $m --ids $IDS --out out/cpp_$m --dump-hidden --mtp --draft 6 >/dev/null 2>&1
  $PY py/diff_logits.py out/ref_$m out/cpp_$m --assert-max-abs 1e-12 | grep -E "max abs|argmax"
  $PY py/diff_logits.py out/ref_$m/mtp out/cpp_$m/mtp --assert-max-abs 1e-12 | grep -E "max abs|argmax"

  echo "=== $m: bf16 bitwise gate ==="
  $PY py/ref_forward.py --model $m --ids $IDS --out out/reflp_$m --pure --dtype bf16 >/dev/null 2>&1
  ./qwen35-oracle --model $m --ids $IDS --out out/cpplp_$m --dtype bf16 >/dev/null 2>&1
  cmp out/reflp_$m/logits.bin out/cpplp_$m/logits.bin && echo "bf16 BITWISE OK"
done

echo "=== f16 + flash bitwise gates (tiny_model) ==="
$PY py/ref_forward.py --model tiny_model --ids $IDS --out out/ref_f16 --pure --dtype f16 >/dev/null 2>&1
./qwen35-oracle --model tiny_model --ids $IDS --out out/cpp_f16 --dtype f16 >/dev/null 2>&1
cmp out/ref_f16/logits.bin out/cpp_f16/logits.bin && echo "f16 BITWISE OK"
$PY py/ref_forward.py --model tiny_model --ids $IDS --out out/ref_fl --pure --dtype bf16 --attn flash >/dev/null 2>&1
./qwen35-oracle --model tiny_model --ids $IDS --out out/cpp_fl --dtype bf16 --attn flash >/dev/null 2>&1
cmp out/ref_fl/logits.bin out/cpp_fl/logits.bin && echo "flash BITWISE OK"

echo "=== AVX-512 vs scalar kernel path (same 8-lane fma order) ==="
./qwen35-oracle --model tiny_model --ids $IDS --out out/ksc --kernels scalar --mtp --draft 6 >/dev/null 2>&1
cmp out/cpp_tiny_model/logits.bin out/ksc/logits.bin && cmp out/cpp_tiny_model/mtp/logits.bin out/ksc/mtp/logits.bin && echo "KERNEL-PATH BITWISE OK"

echo "=== recurrent-GDN cross-check + thread determinism ==="
./qwen35-oracle --model tiny_model --ids $IDS --out out/cpp_rec --gdn recurrent >/dev/null 2>&1
$PY py/diff_logits.py out/cpp_tiny_model out/cpp_rec --assert-max-abs 1e-12 | grep "max abs"
./qwen35-oracle --model tiny_model --ids $IDS --out out/t1 --threads 1 >/dev/null 2>&1
./qwen35-oracle --model tiny_model --ids $IDS --out out/t32 --threads 32 >/dev/null 2>&1
cmp out/t1/logits.bin out/t32/logits.bin && echo "THREAD-DETERMINISM OK"
echo "ALL TINY GATES PASSED"
