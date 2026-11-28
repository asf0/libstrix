// SPDX-License-Identifier: GPL-3.0-only
// Built without the chain core ELFs (no STRIX_NPU_CHAIN_ELF_DIR at configure
// time): the built-in provider is available only through the environment
// variable STRIX_NPU_CHAIN_ELF_DIR.
#include "chain_elfs.h"

namespace strix::npu {
std::array<EmbeddedElf, 4> embedded_chain_elfs() { return {}; }
}  // namespace strix::npu
