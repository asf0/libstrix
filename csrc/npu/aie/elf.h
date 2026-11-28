// SPDX-License-Identifier: GPL-3.0-only
// Core ELF loader: turns an ELF32 little-endian executable for an AIE2P core
// into program-memory and data-memory loads.
//
// Rules follow Xilinx/aie-rt (MIT) driver/src/core/xaie_elfloader.c with the
// AIE2P core module properties of xaie2pgbl_reginit.c (ProgMemSize 16 KiB,
// DataMemAddr 0x40000, DataMemSize 64 KiB, not a checkerboard):
//  - only PT_LOAD program headers are used; the core starts at PC 0 after
//    reset, e_entry is not written anywhere;
//  - p_paddr < 16 KiB: program memory at that offset;
//  - otherwise data memory, addressed in the core's view: 0x40000 south
//    neighbour, 0x50000 west, 0x60000 north, 0x70000 the tile's own memory;
//  - p_filesz == 0 (bss) loads zeros.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace strix::npu::aie {

inline constexpr uint32_t kCoreViewDataBase = 0x40000;  // south, west, north, own: 64 KiB each
inline constexpr uint32_t kCoreViewOwnData = 0x70000;

struct ElfLoad {
  enum Target : uint8_t { Program, Data } target = Program;
  int8_t dcol = 0, drow = 0;    // Data: tile whose memory holds it, relative to the core
  uint32_t offset = 0;          // byte offset in program / data memory, a multiple of 4
  std::vector<uint32_t> words;  // contents, zero padded to whole words
};

struct ElfImage {
  uint32_t entry = 0;
  std::vector<ElfLoad> loads;
};

// False with `err` for anything that is not a loadable AIE core image.
bool elf_parse(std::span<const uint8_t> elf, ElfImage* out, std::string* err);

}  // namespace strix::npu::aie
