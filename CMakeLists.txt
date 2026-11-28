cmake_minimum_required(VERSION 3.26)
project(libstrix LANGUAGES CXX HIP)

set(STRIX_GPU_ARCH "gfx1151" CACHE STRING "Target GPU architecture")
set(CMAKE_HIP_ARCHITECTURES ${STRIX_GPU_ARCH})
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_HIP_STANDARD 20)

find_package(Python REQUIRED COMPONENTS Interpreter)
execute_process(
  COMMAND ${Python_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE TORCH_CMAKE_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
list(APPEND CMAKE_PREFIX_PATH ${TORCH_CMAKE_PREFIX})
find_package(Torch REQUIRED)

file(GLOB_RECURSE STRIX_KERNELS CONFIGURE_DEPENDS csrc/*.hip)
add_library(_C SHARED csrc/torch_ops.cpp ${STRIX_KERNELS})
set_source_files_properties(csrc/torch_ops.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(_C PRIVATE csrc)
target_compile_definitions(_C PRIVATE __HIP_PLATFORM_AMD__ USE_ROCM)
target_compile_options(_C PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffp-contract=fast -munsafe-fp-atomics>)
target_link_libraries(_C PRIVATE ${TORCH_LIBRARIES})
set_target_properties(_C PROPERTIES PREFIX "" LIBRARY_OUTPUT_DIRECTORY
  ${CMAKE_CURRENT_SOURCE_DIR}/python/strix)

# libstrix_npu.so: the XDNA2 NPU runtime (csrc/npu), loaded by
# python/strix_vllm/npu.py through ctypes. C++ only: it talks to the amdxdna
# driver directly and resolves the HIP runtime of the process at run time, so it
# links neither torch nor ROCm and is not part of _C.
# With STRIX_NPU_CHAIN_ELF_DIR (the output directory of csrc/npu/kernels) the
# chain GEMM's core ELFs are embedded for the built-in program provider.
include(csrc/npu/chain_elfs.cmake)
set(STRIX_NPU_CHAIN_ELF_DIR "" CACHE PATH "Directory with gemm_chain_*.elf (csrc/npu/kernels output)")
strix_npu_chain_elfs(STRIX_NPU_CHAIN_ELFS "${STRIX_NPU_CHAIN_ELF_DIR}" ${CMAKE_CURRENT_BINARY_DIR})
add_library(strix_npu SHARED
  csrc/npu/c_api.cpp ${STRIX_NPU_RUNTIME_SOURCES} ${STRIX_NPU_CHAIN_ELFS})
target_include_directories(strix_npu PRIVATE csrc/npu)
find_package(Threads REQUIRED)
target_compile_options(strix_npu PRIVATE -Wall -Wextra)
target_link_libraries(strix_npu PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(strix_npu PROPERTIES
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/npu)
