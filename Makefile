# Determinism-relevant flags:
#   -ffp-contract=off  : no COMPILER FMA contraction — the only fmas are the ones
#                        written explicitly (std::fma / _mm512_fmadd_pd), which are
#                        part of the documented reduction order
#   no -ffast-math     : IEEE semantics; the compiler cannot reorder FP reductions,
#                        so every reduction keeps the fixed order written in the code
# GEMM-class reductions use the 8-lane fma order of src/simd.hpp: with -march=native
# on an AVX-512 machine they run as vfmaddpd zmm; on anything else (or with
# --kernels scalar) as scalar std::fma — bitwise-identical either way, so dropping
# -march=native gives a portable binary with the same bits, just slower.
CXX      ?= g++
CXXFLAGS ?= -std=c++20 -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra

qwen35-oracle: src/main.cpp src/qwen35.hpp src/mtp.hpp src/bf16exec.hpp src/simd.hpp src/hf.hpp src/safetensors.hpp src/json.hpp src/fmath.hpp src/rounding.hpp
	$(CXX) $(CXXFLAGS) -o $@ src/main.cpp

# accuracy harness for the libm-free math; links glibc libm as the yardstick
fmath-test: tests/fmath_test.cpp src/fmath.hpp
	$(CXX) $(CXXFLAGS) -o $@ tests/fmath_test.cpp -lm

clean:
	rm -f qwen35-oracle fmath-test

test:
	cmake --build build --target unit_tests fmath-test
	ctest --test-dir build --output-on-failure
	$${QWEN_PYTHON:-/home/muks/torch/bin/python} tests/serve_tests.py

.PHONY: clean test
