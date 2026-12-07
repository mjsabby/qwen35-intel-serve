#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
set +u
source /opt/intel/oneapi/setvars.sh --force >/dev/null
set -u
python_bin="${QWEN_PYTHON:-/home/muks/torch/bin/python}"
exec "$python_bin" tools/spec_exact.py "$@"
