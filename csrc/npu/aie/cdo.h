// SPDX-License-Identifier: GPL-3.0-only
// CDO command stream and the PDI container around it, as the XDNA2 firmware
// loads them at DRM_IOCTL_AMDXDNA_CONFIG_HWCTX (the driver only hands the
// firmware the address of the PDI buffer: drivers/accel/amdxdna/aie2_message.c
// aie2_config_cu).
//
// Format sources (reference only): Xilinx/bootgen (Apache-2.0)
//  cdo-driver/cdo_driver.c       CDO header, command header word, DMA_WRITE alignment
//  utils/src/cdo-binary.c        command ids (CMD2_*)
//  versal/include/imageheadertable-versal.h, partitionheadertable-versal.h
//                                PDI image header table, image header, partition header
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace strix::npu::aie {

// Command ids as they appear in the header word (module 1 << 8 | id).
inline constexpr uint32_t kCdoMaskWrite = 0x102;  // [addr, mask, value]
inline constexpr uint32_t kCdoWrite = 0x103;      // [addr, value]
inline constexpr uint32_t kCdoDmaWrite = 0x105;   // [addr_hi, addr_lo, data...]
inline constexpr uint32_t kCdoNop = 0x111;        // [padding...]

struct CdoCmd {
  enum Kind : uint8_t { Write, MaskWrite, BlockWrite, Nop, Other } kind = Write;
  uint32_t id = kCdoWrite;     // header id (Other keeps the unknown one)
  bool long_form = false;      // header used the 255 escape (length in the next word)
  uint32_t addr = 0, addr_hi = 0, mask = 0, value = 0;
  std::vector<uint32_t> data;  // BlockWrite data, Nop padding, Other payload
};

// Appends commands; `words()` returns header + body.
class CdoWriter {
 public:
  void write(uint32_t addr, uint32_t value);
  void mask_write(uint32_t addr, uint32_t mask, uint32_t value);
  // Block write. The data is placed on a 16-byte boundary of the CDO with a
  // NOP in front where needed, as bootgen does for DMA_WRITE.
  void block_write(uint32_t addr, std::span<const uint32_t> data);
  void nop(size_t payload_words);
  void append(const CdoCmd& c);  // verbatim, no alignment added
  size_t commands() const { return ncmds_; }
  std::vector<uint32_t> words() const;

 private:
  void header(uint32_t id, size_t len, bool force_long = false);
  std::vector<uint32_t> body_;
  size_t ncmds_ = 0;
};

// Parses header + body. False (with `err`) on a bad header, checksum, or a
// command running past the end. Unknown ids come back as Other.
bool cdo_parse(std::span<const uint32_t> words, std::vector<CdoCmd>* out, std::string* err);
// Encodes commands verbatim (the inverse of cdo_parse).
std::vector<uint32_t> cdo_encode(const std::vector<CdoCmd>& cmds);

// ---- PDI ----
// One image ("aie_image"), one CDO partition: the shape bootgen emits for an
// NPU configuration and the only one the firmware is given by mlir-aie flows.
struct Pdi {
  uint32_t id_code = 0x14CA8093;       // image header table idCode (AIE2P NPU)
  uint32_t extended_id_code = 1;
  uint32_t image_id = 0x1C000000;      // image header imageId (AIE)
  uint32_t partition_attributes = 0x02000006;
  std::string image_name = "aie_image";
  std::vector<uint32_t> cdo;           // header + body
};
std::vector<uint8_t> pdi_build(const Pdi& pdi);
// Strict: every header word must be one this layout defines, both checksums
// must match and nothing may follow the padded partition.
bool pdi_parse(std::span<const uint8_t> bytes, Pdi* out, std::string* err);

}  // namespace strix::npu::aie
