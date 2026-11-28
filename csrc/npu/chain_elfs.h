// SPDX-License-Identifier: GPL-3.0-only
// The chain GEMM's four core programs (csrc/npu/kernels gemm_chain_*.elf),
// embedded in libstrix_npu at build time for the built-in program provider
// (provider.h). CMake generates the definition from the directory in its
// STRIX_NPU_CHAIN_ELF_DIR option (chain_elfs.cmake); without it the stub
// chain_elfs_none.cpp returns empty images.
#pragma once

#include <array>
#include <cstddef>

namespace strix::npu {

struct EmbeddedElf {
  const unsigned char* data = nullptr;
  std::size_t size = 0;
};
// headw, headn, member, tail.
std::array<EmbeddedElf, 4> embedded_chain_elfs();

}  // namespace strix::npu
