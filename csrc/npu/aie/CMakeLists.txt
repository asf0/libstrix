# SPDX-License-Identifier: GPL-3.0-only
# NPU2 configuration library (PDI / transaction stream builder and decoder).
# Host-only C++20, no dependencies. Usable on its own:
#   cmake -S csrc/npu/aie -B build/aie && cmake --build build/aie && ctest --test-dir build/aie
# or from the parent project with add_subdirectory(csrc/npu/aie), which gives
# the static library target strix_npu_aie.
cmake_minimum_required(VERSION 3.20)
if(NOT PROJECT_NAME)
  project(strix_npu_aie CXX)
endif()

add_library(strix_npu_aie STATIC
  device.cpp cdo.cpp txn.cpp dma.cpp elf.cpp router.cpp design.cpp listing.cpp loopback.cpp)
target_compile_features(strix_npu_aie PUBLIC cxx_std_20)
set_target_properties(strix_npu_aie PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(strix_npu_aie PRIVATE -Wall -Wextra)

option(STRIX_NPU_AIE_TOOLS "Build aiedump and the host tests" ${PROJECT_IS_TOP_LEVEL})
if(STRIX_NPU_AIE_TOOLS)
  add_executable(aiedump tools/aiedump.cpp)
  target_link_libraries(aiedump PRIVATE strix_npu_aie)
  target_compile_options(aiedump PRIVATE -Wall -Wextra)
  add_executable(aie_tests tests/aie_tests.cpp)
  target_link_libraries(aie_tests PRIVATE strix_npu_aie)
  target_compile_options(aie_tests PRIVATE -Wall -Wextra)
  enable_testing()
  add_test(NAME aie_tests COMMAND aie_tests)
endif()
