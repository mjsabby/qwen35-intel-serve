cmake_minimum_required(VERSION 3.20)
project(qwen_intel_serve CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -O3 -ffp-contract=off -fno-math-errno)
find_package(OpenMP REQUIRED)

# The existing high-precision text referee remains an intentionally compact,
# header-oriented target. It is built with g++, independently of the SYCL
# production runtime.
add_executable(qwen35-oracle src/main.cpp)
target_include_directories(qwen35-oracle PRIVATE src)
target_link_libraries(qwen35-oracle PRIVATE OpenMP::OpenMP_CXX)

add_executable(fmath-test tests/fmath_test.cpp)
target_include_directories(fmath-test PRIVATE src)
target_link_libraries(fmath-test PRIVATE OpenMP::OpenMP_CXX m)

# Model-neutral infrastructure used by the GPU engine and serving library.
add_library(qwen_core STATIC
  src/json.cpp
  src/hf_resolver.cpp
  src/safetensors.cpp
  src/sha256.cpp
  src/tensor.cpp
  src/tokenizer.cpp
  src/config.cpp
  src/weights.cpp
)
target_include_directories(qwen_core PUBLIC src)
target_link_libraries(qwen_core PUBLIC OpenMP::OpenMP_CXX)

enable_testing()
add_executable(unit_tests
  tests/test_main.cpp
  tests/test_json.cpp
  tests/test_npy.cpp
  tests/test_resolver.cpp
  tests/test_json_schema.cpp
  tests/test_sha256.cpp
  tests/test_qwen_config.cpp
)
target_compile_definitions(unit_tests PRIVATE QWEN_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(unit_tests PRIVATE qwen_core)
add_test(NAME unit_tests COMMAND unit_tests)
add_test(NAME fmath_test COMMAND fmath-test)

# Intel Arc production backend. Keep it in a separate icpx build directory so
# the g++ float64 referee's compiler/numerics contract cannot change.
option(QWEN_GPU "Build the SYCL/Level-Zero backend for Intel Arc" OFF)
if(QWEN_GPU)
  set(GPU_SYCL_COMPILE
      -fsycl
      -fsycl-targets=spir64_gen
      -ffp-model=precise
      -ffp-contract=off
      -fsycl-device-code-split=per_kernel)
  set(GPU_AOT_LINK "SHELL:-Xsycl-target-backend=spir64_gen \"-device bmg-g31\"")

  add_library(qwen_gpu_backend STATIC
    src/gpu/sycl_backend.cpp
    src/gpu/esimd_attn.cpp
  )
  target_include_directories(qwen_gpu_backend PUBLIC src)
  target_compile_options(qwen_gpu_backend PRIVATE ${GPU_SYCL_COMPILE})

  option(QWEN_GPU_DNNL "Use oneDNN/XMX for the fast prefill tier" ON)
  if(QWEN_GPU_DNNL)
    find_package(dnnl CONFIG REQUIRED)
    target_link_libraries(qwen_gpu_backend PUBLIC DNNL::dnnl)
    target_compile_definitions(qwen_gpu_backend PUBLIC ORACLE_GPU_DNNL=1)
  else()
    target_compile_definitions(qwen_gpu_backend PUBLIC ORACLE_GPU_DNNL=0)
  endif()

  target_link_libraries(qwen_gpu_backend PUBLIC qwen_core)
  target_link_options(qwen_gpu_backend INTERFACE ${GPU_SYCL_COMPILE} ${GPU_AOT_LINK})

  add_library(qwen_gpu_model STATIC
    src/gpu/gpu_model.cpp
    src/gpu/vision_model.cpp
  )
  target_include_directories(qwen_gpu_model PUBLIC src)
  target_link_libraries(qwen_gpu_model PUBLIC qwen_gpu_backend)

  add_executable(qwen-gpu
    src/gpu/gpu_main.cpp
  )
  target_link_libraries(qwen-gpu PRIVATE qwen_gpu_model)

  # Explicit hardware oracle for the exact Qwen GQA4/GQA6 ESIMD decode path.
  # It is intentionally not a default ctest: the ordinary test suite also runs
  # on hosts without an Intel GPU.
  add_executable(qwen-esimd-test
    tests/qwen_esimd_test.cpp
  )
  target_compile_options(qwen-esimd-test PRIVATE ${GPU_SYCL_COMPILE})
  target_link_libraries(qwen-esimd-test PRIVATE qwen_gpu_backend)

  # Gated DeltaNet prefill (sequential and chunked) against an f64 scan.
  add_executable(qwen-gdn-test
    tests/gdn_chunk_test.cpp
  )
  target_compile_options(qwen-gdn-test PRIVATE ${GPU_SYCL_COMPILE})
  target_link_libraries(qwen-gdn-test PRIVATE qwen_gpu_backend)

  add_library(qwen-intel-serve SHARED
    src/gpu/c_api.cpp
  )
  target_link_libraries(qwen-intel-serve PRIVATE qwen_gpu_model)

  set_target_properties(qwen_gpu_backend qwen_core
                        PROPERTIES POSITION_INDEPENDENT_CODE ON)
  set_target_properties(qwen_gpu_model
                        PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
