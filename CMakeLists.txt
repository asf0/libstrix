cmake_minimum_required(VERSION 3.26)

# STRIX_DISPATCH_ONLY=ON builds _C.so from the C++ dispatch layer and the NPU
# runtime (csrc/dispatch, csrc/registry, csrc/npu: no HIP kernels, no
# torch_ops.cpp) into <build>/strix/, for CPU tests of that layer;
# python/strix is left alone. A full build is the default.
option(STRIX_DISPATCH_ONLY "Build only the C++ dispatch layer of _C.so (CPU tests)" OFF)
option(STRIX_W8S_LEGACY "Build legacy wvSplitK w8a16_skinny_gemm schedule (dev/bench oracle)" ON)
if(STRIX_DISPATCH_ONLY)
  project(libstrix LANGUAGES CXX)
else()
  project(libstrix LANGUAGES CXX HIP)
endif()

set(STRIX_GPU_ARCH "gfx1151" CACHE STRING "Target GPU architecture")
set(CMAKE_HIP_ARCHITECTURES ${STRIX_GPU_ARCH})
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_HIP_STANDARD 20)

# Development.Module: Python's headers for the pybind11 module in _C.so
# (PYBIND11_MODULE, csrc/dispatch/pymodule.cpp); nothing links libpython.
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND ${Python_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE TORCH_CMAKE_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
list(APPEND CMAKE_PREFIX_PATH ${TORCH_CMAKE_PREFIX})
find_package(Torch REQUIRED)

if(STRIX_DISPATCH_ONLY)
  set(STRIX_C_DIR ${CMAKE_CURRENT_BINARY_DIR}/strix)
else()
  set(STRIX_C_DIR ${CMAKE_CURRENT_SOURCE_DIR}/python/strix)
endif()

# The build id (csrc/dispatch/buildid.py): a hash of csrc/ and this file,
# compiled into _C.so (strix::build_id) and written next to it as
# _C.buildid, which strix_vllm hashes into vLLM's compile-cache key.
file(GLOB_RECURSE STRIX_BUILDID_INPUTS CONFIGURE_DEPENDS csrc/*)
list(FILTER STRIX_BUILDID_INPUTS EXCLUDE REGEX "/__pycache__/|\\.(pyc|so|o)$")
set(STRIX_BUILDID_CPP ${CMAKE_CURRENT_BINARY_DIR}/strix_buildid.cpp)
if(STRIX_DISPATCH_ONLY)
  set(STRIX_BUILDID_DISPATCH_ONLY 1)
else()
  set(STRIX_BUILDID_DISPATCH_ONLY 0)
endif()
if(STRIX_W8S_LEGACY)
  set(STRIX_BUILDID_W8S_LEGACY 1)
else()
  set(STRIX_BUILDID_W8S_LEGACY 0)
endif()
add_custom_command(
  OUTPUT ${STRIX_BUILDID_CPP} ${STRIX_C_DIR}/_C.buildid
  COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/csrc/dispatch/buildid.py
          --root ${CMAKE_CURRENT_SOURCE_DIR}
          --extra arch=${STRIX_GPU_ARCH}
          --extra dispatch_only=${STRIX_BUILDID_DISPATCH_ONLY}
          --extra w8s_legacy=${STRIX_BUILDID_W8S_LEGACY}
          --out-cpp ${STRIX_BUILDID_CPP} --out-id ${STRIX_C_DIR}/_C.buildid
  DEPENDS ${STRIX_BUILDID_INPUTS} ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt
  COMMENT "libstrix build id"
  VERBATIM)

# The C++ dispatch layer: plain C++ (no HIP), symbols hidden. Each family adds
# one csrc/dispatch/<family>.cpp; the registry matcher lives in csrc/registry.
file(GLOB STRIX_DISPATCH CONFIGURE_DEPENDS csrc/dispatch/*.cpp csrc/registry/*.cpp)

# The kernel table: gen_table.py turns csrc/registry/kernels.py (the data source,
# never installed) into registry_table.inc, which registry.cpp includes.
set(STRIX_REGISTRY_TABLE ${CMAKE_CURRENT_BINARY_DIR}/registry_table.inc)
add_custom_command(
  OUTPUT ${STRIX_REGISTRY_TABLE}
  COMMAND ${Python_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/csrc/registry/gen_table.py
          ${CMAKE_CURRENT_SOURCE_DIR}/csrc/registry/kernels.py ${STRIX_REGISTRY_TABLE}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/csrc/registry/kernels.py
          ${CMAKE_CURRENT_SOURCE_DIR}/csrc/registry/gen_table.py
  COMMENT "libstrix kernel table"
  VERBATIM)
set_source_files_properties(csrc/registry/registry.cpp PROPERTIES OBJECT_DEPENDS ${STRIX_REGISTRY_TABLE})
list(APPEND STRIX_DISPATCH ${STRIX_REGISTRY_TABLE})

# The XDNA2 NPU runtime (csrc/npu) and the chain GEMM's core ELFs, linked into
# _C in both builds (torch.classes.strix.NpuBuilder / NpuRuntime,
# csrc/dispatch/npu_*.cpp, drive it). Plain C++: it talks to the amdxdna driver
# directly and resolves the process's HIP runtime with dlopen at open, so the
# CPU build runs its Builder, geometry, pack and epilogue reference on the host.
# With STRIX_NPU_CHAIN_ELF_DIR (the output directory of csrc/npu/kernels) the
# ELFs are embedded for the built-in program provider. c_api.cpp (the C ABI,
# default-visible exports) is not part of _C.
include(csrc/npu/chain_elfs.cmake)
set(STRIX_NPU_CHAIN_ELF_DIR "" CACHE PATH "Directory with gemm_chain_*.elf (csrc/npu/kernels output)")
strix_npu_chain_elfs(STRIX_NPU_CHAIN_ELFS "${STRIX_NPU_CHAIN_ELF_DIR}" ${CMAKE_CURRENT_BINARY_DIR})
find_package(Threads REQUIRED)
add_library(strix_npu_runtime OBJECT ${STRIX_NPU_RUNTIME_SOURCES} ${STRIX_NPU_CHAIN_ELFS})
target_include_directories(strix_npu_runtime PRIVATE csrc/npu)
target_compile_options(strix_npu_runtime PRIVATE -Wall -Wextra)
set_target_properties(strix_npu_runtime PROPERTIES
  POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

if(STRIX_DISPATCH_ONLY)
  add_library(_C SHARED ${STRIX_DISPATCH} ${STRIX_BUILDID_CPP})
else()
  file(GLOB_RECURSE STRIX_KERNELS CONFIGURE_DEPENDS csrc/*.hip)
  add_library(_C SHARED csrc/torch_ops.cpp ${STRIX_KERNELS} ${STRIX_DISPATCH}
              ${STRIX_BUILDID_CPP})
  set_source_files_properties(csrc/torch_ops.cpp PROPERTIES LANGUAGE HIP)
  if(NOT STRIX_W8S_LEGACY)
    set_source_files_properties(csrc/gemm/w8a16_skinny_gemm.hip
                                PROPERTIES COMPILE_DEFINITIONS STRIX_W8S_LEGACY=0)
  endif()
endif()
target_include_directories(_C PRIVATE csrc)
# registry_table.inc, for the C++ sources only (the HIP compile lines stay as they were).
target_include_directories(_C PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${CMAKE_CURRENT_BINARY_DIR}>)
# Python's headers for the C++ sources only: the HIP compile lines stay as they
# were (ccache keeps hitting on the kernels). On Linux Python::Module links
# nothing; the interpreter provides the symbols at import.
target_include_directories(_C PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${Python_INCLUDE_DIRS}>)
target_compile_definitions(_C PRIVATE __HIP_PLATFORM_AMD__ USE_ROCM)
target_compile_options(_C PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffp-contract=fast -munsafe-fp-atomics>
  $<$<COMPILE_LANGUAGE:CXX>:-fvisibility=hidden -fvisibility-inlines-hidden>)
target_link_libraries(_C PRIVATE ${TORCH_LIBRARIES} strix_npu_runtime Threads::Threads
                      ${CMAKE_DL_LIBS})
set_target_properties(_C PROPERTIES PREFIX "" LIBRARY_OUTPUT_DIRECTORY ${STRIX_C_DIR})

if(STRIX_DISPATCH_ONLY)
  return()
endif()

# libstrix_npu.so: the NPU runtime behind its C ABI (csrc/npu/c_api.cpp), a dev
# artifact until the torchbind classes in _C pass device validation: the
# frozen ctypes copy (tests/legacy_npu/npu.py), tests/test_npu_runtime_abi.py
# and bench/kernels/npu_port_check.py load it. It links neither torch nor ROCm.
add_library(strix_npu SHARED csrc/npu/c_api.cpp $<TARGET_OBJECTS:strix_npu_runtime>)
target_include_directories(strix_npu PRIVATE csrc/npu)
target_compile_options(strix_npu PRIVATE -Wall -Wextra)
target_link_libraries(strix_npu PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(strix_npu PROPERTIES
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/npu)
