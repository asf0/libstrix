# SPDX-License-Identifier: GPL-3.0-only
# NPU bring-up and measurement tools. Standalone: compiles the csrc/npu runtime
# and the csrc/npu/aie configuration library from source; no HIP, GPU or NPU is
# needed to build or to run the tests (they use the fake driver).
#
#   cmake -S tools/npu -B /tmp/npu-tools -DCMAKE_BUILD_TYPE=Release
#   cmake --build /tmp/npu-tools -j8 && ctest --test-dir /tmp/npu-tools --output-on-failure
cmake_minimum_required(VERSION 3.20)
project(strix_npu_tools LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Threads REQUIRED)

set(NPU ${CMAKE_CURRENT_SOURCE_DIR}/../../csrc/npu)
include(${NPU}/chain_elfs.cmake)
# The chain GEMM's core ELFs for npu-gemm without --elf-dir (the
# environment variable STRIX_NPU_CHAIN_ELF_DIR also works at run time).
set(STRIX_NPU_CHAIN_ELF_DIR "" CACHE PATH "Directory with gemm_chain_*.elf (csrc/npu/kernels output)")
strix_npu_chain_elfs(CHAIN_ELFS "${STRIX_NPU_CHAIN_ELF_DIR}" ${CMAKE_CURRENT_BINARY_DIR})

add_library(npu_tools_common STATIC
  common.cpp sim.cpp loop.cpp chain.cpp
  ${STRIX_NPU_RUNTIME_SOURCES} ${CHAIN_ELFS}
  ${NPU}/gemm/bringup.cpp ${NPU}/gemm/model/array_model.cpp)
target_include_directories(npu_tools_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${NPU})
target_compile_options(npu_tools_common PUBLIC -Wall -Wextra)
target_link_libraries(npu_tools_common PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

foreach(tool info loopback gemm dma-bw)
  string(REPLACE "-" "_" src ${tool})
  add_executable(npu-${tool} npu_${src}.cpp)
  target_link_libraries(npu-${tool} PRIVATE npu_tools_common)
endforeach()

add_executable(npu_tools_tests test_tools.cpp)
target_link_libraries(npu_tools_tests PRIVATE npu_tools_common)

enable_testing()
add_test(NAME unit COMMAND npu_tools_tests)
add_test(NAME fake_runs COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/fake_runs.sh ${CMAKE_CURRENT_BINARY_DIR})
