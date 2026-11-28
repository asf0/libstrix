# SPDX-License-Identifier: GPL-3.0-only
# Whole-array int8 GEMM for the NPU2 ("chain" design): the array
# configuration (gemm_design.*), the host packers and the cycle model of the
# array (model/). Host-only C++20. On its own:
#   cmake -S csrc/npu/gemm -B build/gemm -DSTRIX_NPU_CHAIN_ELF_DIR=<dir of gemm_chain_*.elf>
#   cmake --build build/gemm -j8 && ctest --test-dir build/gemm
# The ELFs come from csrc/npu/kernels (make PEANO=... OUT=<dir>); the tests
# that need them are skipped when the directory is not set (the environment
# variable STRIX_NPU_CHAIN_ELF_DIR overrides the configured one).
cmake_minimum_required(VERSION 3.20)
if(NOT PROJECT_NAME)
  project(strix_npu_gemm CXX)
endif()
if(NOT CMAKE_BUILD_TYPE AND PROJECT_IS_TOP_LEVEL)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(NOT TARGET strix_npu_aie)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../aie ${CMAKE_CURRENT_BINARY_DIR}/aie)
endif()

add_library(strix_npu_gemm STATIC gemm_design.cpp bringup.cpp model/array_model.cpp)
target_link_libraries(strix_npu_gemm PUBLIC strix_npu_aie)
target_compile_features(strix_npu_gemm PUBLIC cxx_std_20)
set_target_properties(strix_npu_gemm PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(strix_npu_gemm PRIVATE -Wall -Wextra)

set(STRIX_NPU_CHAIN_ELF_DIR "" CACHE PATH "Directory with gemm_chain_{headw,headn,member,tail}.elf")
option(STRIX_NPU_GEMM_TESTS "Build the gemm host tests and the model tool" ${PROJECT_IS_TOP_LEVEL})
if(STRIX_NPU_GEMM_TESTS)
  add_executable(gemm_tests tests/gemm_tests.cpp)
  target_link_libraries(gemm_tests PRIVATE strix_npu_gemm)
  target_compile_options(gemm_tests PRIVATE -Wall -Wextra)
  target_compile_definitions(gemm_tests PRIVATE STRIX_NPU_CHAIN_ELF_DIR="${STRIX_NPU_CHAIN_ELF_DIR}")
  add_executable(gemm_model model/gemm_model.cpp)
  target_link_libraries(gemm_model PRIVATE strix_npu_gemm)
  target_compile_options(gemm_model PRIVATE -Wall -Wextra)
  target_compile_definitions(gemm_model PRIVATE STRIX_NPU_CHAIN_ELF_DIR="${STRIX_NPU_CHAIN_ELF_DIR}")
  enable_testing()
  add_test(NAME gemm_tests COMMAND gemm_tests)
endif()
