#!/usr/bin/env bash
# Build the deterministic CPU referee/tests and, unless --cpu-only is given,
# the Arc Pro B70 SYCL backend in a compiler-isolated build directory.
set -euo pipefail
cd "$(dirname "$0")"

jobs="$(nproc)"
cpu_only=0
if [[ "${1:-}" == "--cpu-only" ]]; then
    cpu_only=1
fi

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$jobs" --target qwen35-oracle fmath-test unit_tests
ctest --test-dir build --output-on-failure

serve_python="${QWEN_PYTHON:-}"
if [[ -z "$serve_python" && -x /home/muks/torch/bin/python ]]; then
    serve_python=/home/muks/torch/bin/python
fi
if [[ -n "$serve_python" ]]; then
    "$serve_python" tests/serve_tests.py
else
    echo "warning: serving tests skipped; set QWEN_PYTHON to a Python with numpy" >&2
fi

if (( cpu_only )); then
    exit 0
fi

oneapi_vars=/opt/intel/oneapi/setvars.sh
if [[ ! -f "$oneapi_vars" ]]; then
    echo "error: $oneapi_vars not found; use --cpu-only or install oneAPI" >&2
    exit 1
fi
set +u
source "$oneapi_vars" --force >/dev/null
set -u
cmake -B build-gpu -DQWEN_GPU=ON -DCMAKE_CXX_COMPILER=icpx
cmake --build build-gpu -j"$jobs" --target qwen-gpu qwen-intel-serve
