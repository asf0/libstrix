# SPDX-License-Identifier: GPL-3.0-only
# Host tests of the NPU runtime and a standalone build of libstrix_npu.so (no
# HIP compiler, GPU or NPU needed):
#
#   cmake -S csrc/npu/tests -B /tmp/npu-build [-DSTRIX_NPU_CHAIN_ELF_DIR=<dir of gemm_chain_*.elf>]
#   cmake --build /tmp/npu-build -j8
#   ctest --test-dir /tmp/npu-build --output-on-failure
cmake_minimum_required(VERSION 3.20)
project(strix_npu_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
find_package(Threads REQUIRED)

set(NPU ${CMAKE_CURRENT_SOURCE_DIR}/..)
include(${NPU}/chain_elfs.cmake)
set(STRIX_NPU_CHAIN_ELF_DIR "" CACHE PATH "Directory with gemm_chain_*.elf: embedded for the built-in provider")
strix_npu_chain_elfs(CHAIN_ELFS "${STRIX_NPU_CHAIN_ELF_DIR}" ${CMAKE_CURRENT_BINARY_DIR})
set(NPU_SOURCES ${STRIX_NPU_RUNTIME_SOURCES} ${CHAIN_ELFS})

# The library exactly as the top-level CMakeLists.txt builds it.
add_library(strix_npu SHARED ${NPU}/c_api.cpp ${NPU_SOURCES})
target_include_directories(strix_npu PRIVATE ${NPU})
target_compile_options(strix_npu PRIVATE -Wall -Wextra)
target_link_libraries(strix_npu PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(strix_npu PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

# The tests compile the sources themselves to reach the internals.
add_executable(npu_tests test_npu.cpp ${NPU}/c_api.cpp ${NPU_SOURCES})
target_include_directories(npu_tests PRIVATE ${NPU})
target_compile_options(npu_tests PRIVATE -Wall -Wextra)
target_compile_definitions(npu_tests PRIVATE STRIX_NPU_CHAIN_ELF_DIR="${STRIX_NPU_CHAIN_ELF_DIR}")
target_link_libraries(npu_tests PRIVATE Threads::Threads ${CMAKE_DL_LIBS})

enable_testing()
add_test(NAME npu_tests COMMAND npu_tests)
