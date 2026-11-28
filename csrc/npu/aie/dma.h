// SPDX-License-Identifier: GPL-3.0-only
// DMA buffer descriptors of the three AIE2P tile kinds: one structural
// description, encoded to and decoded from the register words.
//
// Field positions: Xilinx/aie-rt (MIT) driver/src/global/xaie2pgbl_params.h,
// MEMORY_MODULE_DMA_BD0_* (compute tile, 6 words), MEM_TILE_MODULE_DMA_BD0_*
// (mem tile, 8 words), NOC_MODULE_DMA_BD0_* (shim, 8 words). Step and
// iteration fields hold value - 1, wraps hold the count (0 = no wrap), as
// aie-rt's dma/xaie_dma_aieml.c writes them.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "device.h"

namespace strix::npu::aie {

// Mem tile DMA view ([mlir-aie] AIE2 target model; visible in every NPU
// design): BD addresses and lock ids cover west neighbour, own tile, east
// neighbour in that order.
inline constexpr uint32_t kMemOwnAddr = 0x80000;  // own data memory in a mem tile BD address
inline constexpr uint32_t kMemOwnLock = 64;       // own lock 0 in a mem tile BD lock id

struct Bd {
  // Byte address, a multiple of 4. Compute tile: offset in its data memory.
  // Mem tile: DMA-view address (kMemOwnAddr + offset for its own memory).
  // Shim: offset inside the host buffer; the firmware adds the buffer's
  // address through the DDR_PATCH that follows the BD write.
  uint64_t addr = 0;
  uint32_t len_words = 0;  // transfer length in 32-bit words
  // N-dimensional addressing, inner dimension first. step in words (>= 1),
  // wrap = element count of the dimension (0 = unused). The outermost used
  // dimension has no wrap: the length ends it.
  struct Dim {
    uint32_t step = 1, wrap = 0;
    friend bool operator==(const Dim&, const Dim&) = default;
  } dim[4];
  // Address offset added per repeat of the BD: step words, over wrap repeats.
  uint32_t iter_step = 1, iter_wrap = 1, iter_current = 0;
  // Locks. Acquire value v < 0 waits until the lock is >= -v and then adds v;
  // v >= 0 waits until the lock equals v. Release adds the release value.
  bool lock_acq = false;
  uint8_t lock_acq_id = 0, lock_rel_id = 0;
  int8_t lock_acq_value = 0, lock_rel_value = 0;
  bool use_next = false;
  uint8_t next = 0;
  bool packet = false;
  uint8_t packet_id = 0, packet_type = 0, out_of_order_id = 0;
  bool tlast_suppress = false, valid = true, compression = false;
  uint8_t pad_before[3] = {}, pad_after[3] = {};  // mem tile zero padding per dimension
  // Shim AXI attributes. burst 3 = 512-byte bursts, AxCACHE 2, AxQoS 0 are
  // what every vendor design writes. Other cache/QoS values need
  // `unsafe_axi`: hipfire's NPU notes record AxQoS 15 wedging the Strix Halo
  // fabric until a power cycle (docs/npu, dma.rs).
  uint8_t burst = 3, axcache = 2, axqos = 0, smid = 0;
  bool secure = false, unsafe_axi = false;

  friend bool operator==(const Bd&, const Bd&) = default;
};

// Throws Error when a field does not fit its register field or the kind has
// no such field.
std::vector<uint32_t> encode_bd(TileKind kind, const Bd& bd);
// False when `words` set bits no field covers (then `out` is still filled).
bool decode_bd(TileKind kind, std::span<const uint32_t> words, Bd* out);
std::string bd_text(TileKind kind, const Bd& bd);

}  // namespace strix::npu::aie
