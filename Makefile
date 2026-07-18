# Determinism-relevant flags:
#   -ffp-contract=off  : no FMA contraction — results independent of compiler fusing
#   no -ffast-math     : IEEE semantics; GCC will not vectorize FP reductions, so
#                        every reduction keeps the fixed order written in the code
# -march=native only speeds up element-wise work (bf16 conversion etc.); it does
# not change results on this machine. Drop it for a portable binary.
CXX      ?= g++
CXXFLAGS ?= -std=c++20 -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra

qwen35-oracle: src/main.cpp src/qwen35.hpp src/mtp.hpp src/hf.hpp src/safetensors.hpp src/json.hpp src/fmath.hpp src/rounding.hpp
	$(CXX) $(CXXFLAGS) -o $@ src/main.cpp

# accuracy harness for the libm-free math; links glibc libm as the yardstick
fmath-test: tests/fmath_test.cpp src/fmath.hpp
	$(CXX) $(CXXFLAGS) -o $@ tests/fmath_test.cpp -lm

clean:
	rm -f qwen35-oracle fmath-test

.PHONY: clean
