// SPDX-License-Identifier: GPL-3.0-only
#include "cdo.h"

#include <cstring>

namespace strix::npu::aie {

namespace {
constexpr uint32_t kCdoHeaderWords = 5;
constexpr uint32_t kCdoIdent = 0x004F4443;    // "CDO\0"
constexpr uint32_t kCdoVersion = 0x00000200;  // 2.00
bool fail(std::string* err, const std::string& m) {
  if (err) *err = m;
  return false;
}
}  // namespace

void CdoWriter::header(uint32_t id, size_t len, bool force_long) {
  // Header word = payload words << 16 | id; 255 means "length in next word".
  if (len < 255 && !force_long) {
    body_.push_back(uint32_t(len << 16) | id);
  } else {
    body_.push_back((255u << 16) | id);
    body_.push_back(uint32_t(len));
  }
  ncmds_++;
}
void CdoWriter::write(uint32_t addr, uint32_t value) {
  header(kCdoWrite, 2);
  body_.insert(body_.end(), {addr, value});
}
void CdoWriter::mask_write(uint32_t addr, uint32_t mask, uint32_t value) {
  header(kCdoMaskWrite, 3);
  body_.insert(body_.end(), {addr, mask, value});
}
void CdoWriter::nop(size_t n) {
  header(kCdoNop, n);
  body_.insert(body_.end(), n, 0u);
}
void CdoWriter::block_write(uint32_t addr, std::span<const uint32_t> data) {
  size_t hdr = data.size() + 2 < 255 ? 1 : 2;
  // Word index of the first data word in the whole CDO (5-word header first).
  size_t at = kCdoHeaderWords + body_.size() + hdr + 2;
  if (size_t pad = (4 - at % 4) % 4) nop(pad - 1);  // the NOP header is one of the pad words
  header(kCdoDmaWrite, data.size() + 2);
  body_.insert(body_.end(), {0u, addr});
  body_.insert(body_.end(), data.begin(), data.end());
}
void CdoWriter::append(const CdoCmd& c) {
  switch (c.kind) {
    case CdoCmd::Write:
      header(kCdoWrite, 2, c.long_form);
      body_.insert(body_.end(), {c.addr, c.value});
      break;
    case CdoCmd::MaskWrite:
      header(kCdoMaskWrite, 3, c.long_form);
      body_.insert(body_.end(), {c.addr, c.mask, c.value});
      break;
    case CdoCmd::BlockWrite:
      header(kCdoDmaWrite, c.data.size() + 2, c.long_form);
      body_.insert(body_.end(), {c.addr_hi, c.addr});
      body_.insert(body_.end(), c.data.begin(), c.data.end());
      break;
    case CdoCmd::Nop:
    case CdoCmd::Other:
      header(c.kind == CdoCmd::Nop ? kCdoNop : c.id, c.data.size(), c.long_form);
      body_.insert(body_.end(), c.data.begin(), c.data.end());
      break;
  }
}
std::vector<uint32_t> CdoWriter::words() const {
  // [remaining header words = 4, "CDO\0", version, body words, ~sum of the four].
  std::vector<uint32_t> out = {4, kCdoIdent, kCdoVersion, uint32_t(body_.size())};
  out.push_back(~(out[0] + out[1] + out[2] + out[3]));
  out.insert(out.end(), body_.begin(), body_.end());
  return out;
}

bool cdo_parse(std::span<const uint32_t> w, std::vector<CdoCmd>* out, std::string* err) {
  out->clear();
  if (w.size() < kCdoHeaderWords) return fail(err, "CDO shorter than its header");
  if (w[0] != 4 || w[1] != kCdoIdent) return fail(err, "not a CDO (bad header words 0/1)");
  if (w[2] != kCdoVersion) return fail(err, "CDO version is not 2.00");
  if (w[4] != ~(w[0] + w[1] + w[2] + w[3])) return fail(err, "CDO header checksum mismatch");
  if (size_t(w[3]) != w.size() - kCdoHeaderWords) return fail(err, "CDO body length does not match the header");
  std::span<const uint32_t> b = w.subspan(kCdoHeaderWords);
  size_t i = 0;
  while (i < b.size()) {
    CdoCmd c;
    uint32_t h = b[i++];
    c.id = h & 0xFFFF;
    size_t len = h >> 16;
    if (len == 255) {
      if (i >= b.size()) return fail(err, "CDO long-form length past the end");
      len = b[i++];
      c.long_form = true;
    }
    if (len > b.size() - i) return fail(err, "CDO command payload past the end");
    std::span<const uint32_t> p = b.subspan(i, len);
    i += len;
    if (c.id == kCdoWrite && len == 2) {
      c.kind = CdoCmd::Write, c.addr = p[0], c.value = p[1];
    } else if (c.id == kCdoMaskWrite && len == 3) {
      c.kind = CdoCmd::MaskWrite, c.addr = p[0], c.mask = p[1], c.value = p[2];
    } else if (c.id == kCdoDmaWrite && len >= 2) {
      c.kind = CdoCmd::BlockWrite, c.addr_hi = p[0], c.addr = p[1];
      c.data.assign(p.begin() + 2, p.end());
    } else {
      c.kind = c.id == kCdoNop ? CdoCmd::Nop : CdoCmd::Other;
      c.data.assign(p.begin(), p.end());
    }
    out->push_back(std::move(c));
  }
  return true;
}

std::vector<uint32_t> cdo_encode(const std::vector<CdoCmd>& cmds) {
  CdoWriter w;
  for (const CdoCmd& c : cmds) w.append(c);
  return w.words();
}

// ---- PDI ----
namespace {
// Byte offsets. The structures are bootgen's VersalImageHeaderTableStructure
// (32 words), VersalImageHeaderStructure (16 words) and
// VersalPartitionHeaderTableStructure (32 words); the last word of each is the
// checksum ~sum(previous words).
constexpr size_t kIht = 0x10, kIh = 0x90, kPh = 0xD0, kData = 0x150;
constexpr uint32_t kSmap[4] = {0x000000DD, 0x11223344, 0x55667788, 0x99AABBCC};  // bus width detection
constexpr uint32_t kIhtVersion = 0x00040000;
constexpr uint32_t kIdent = 0x50504449;        // identificationString "IDPP"
constexpr uint32_t kHeaderSizes = 0x00201020;  // IHT 0x20, IH 0x10, PH 0x20 words

uint32_t checksum(const std::vector<uint32_t>& w, size_t byte_off, size_t words) {
  uint32_t s = 0;
  for (size_t i = 0; i + 1 < words; i++) s += w[byte_off / 4 + i];
  return ~s;
}

// The fixed part of the three headers for a PDI with `cdo_words` of CDO.
std::vector<uint32_t> headers(const Pdi& p, size_t cdo_words) {
  size_t padded = (cdo_words + 3) / 4 * 4;
  std::vector<uint32_t> w(kData / 4, 0);
  auto put = [&](size_t off, uint32_t v) { w[off / 4] = v; };
  for (int i = 0; i < 4; i++) w[i] = kSmap[i];
  put(kIht + 0x00, kIhtVersion);
  put(kIht + 0x04, 1);                        // imageTotalCount
  put(kIht + 0x08, kIh / 4);                  // firstImageHeaderWordOffset
  put(kIht + 0x0C, 1);                        // partitionTotalCount
  put(kIht + 0x10, kPh / 4);                  // firstPartitionHeaderWordOffset
  put(kIht + 0x18, p.id_code);
  put(kIht + 0x28, kIdent);
  put(kIht + 0x2C, kHeaderSizes);
  put(kIht + 0x30, (kData - kIh) / 4);        // totalMetaHdrLength, words
  put(kIht + 0x44, p.extended_id_code);
  put(kIht + 0x7C, checksum(w, kIht, 32));
  put(kIh + 0x00, kPh / 4);                   // partitionHeaderWordOffset
  put(kIh + 0x04, 1);                         // dataSectionCount
  char name[16] = {};
  std::memcpy(name, p.image_name.data(), p.image_name.size() < 15 ? p.image_name.size() : 15);
  for (int i = 0; i < 4; i++) {
    uint32_t v;
    std::memcpy(&v, name + 4 * i, 4);
    put(kIh + 0x10 + 4 * i, v);               // imageName
  }
  put(kIh + 0x20, p.image_id);
  put(kIh + 0x3C, checksum(w, kIh, 16));
  put(kPh + 0x00, uint32_t(padded));          // encryptedPartitionLength
  put(kPh + 0x04, uint32_t(cdo_words));       // unencryptedPartitionLength
  put(kPh + 0x08, uint32_t(padded));          // totalPartitionLength
  put(kPh + 0x18, 0xFFFFFFFF);                // destinationLoadAddress
  put(kPh + 0x1C, 0xFFFFFFFF);
  put(kPh + 0x20, kData / 4);                 // partitionWordOffset
  put(kPh + 0x24, p.partition_attributes);
  put(kPh + 0x28, 1);                         // dataSectionCount
  put(kPh + 0x7C, checksum(w, kPh, 32));
  return w;
}
}  // namespace

std::vector<uint8_t> pdi_build(const Pdi& p) {
  std::vector<uint32_t> w = headers(p, p.cdo.size());
  w.insert(w.end(), p.cdo.begin(), p.cdo.end());
  w.resize((w.size() + 3) / 4 * 4, 0);
  std::vector<uint8_t> out(w.size() * 4);
  std::memcpy(out.data(), w.data(), out.size());  // little-endian host, as the device
  return out;
}

bool pdi_parse(std::span<const uint8_t> bytes, Pdi* out, std::string* err) {
  if (bytes.size() < kData || bytes.size() % 16) return fail(err, "PDI size is not a header plus 16-byte blocks");
  std::vector<uint32_t> w(bytes.size() / 4);
  std::memcpy(w.data(), bytes.data(), bytes.size());
  auto at = [&](size_t off) { return w[off / 4]; };
  for (int i = 0; i < 4; i++)
    if (w[i] != kSmap[i]) return fail(err, "PDI does not start with the SMAP width pattern");
  if (at(kIht + 0x7C) != checksum(w, kIht, 32)) return fail(err, "PDI image header table checksum mismatch");
  if (at(kIh + 0x3C) != checksum(w, kIh, 16)) return fail(err, "PDI image header checksum mismatch");
  if (at(kPh + 0x7C) != checksum(w, kPh, 32)) return fail(err, "PDI partition header checksum mismatch");
  Pdi p;
  p.id_code = at(kIht + 0x18);
  p.extended_id_code = at(kIht + 0x44);
  p.image_id = at(kIh + 0x20);
  p.partition_attributes = at(kPh + 0x24);
  char name[17] = {};
  std::memcpy(name, &w[(kIh + 0x10) / 4], 16);
  p.image_name = name;
  size_t n = at(kPh + 0x04);
  if (n > w.size() - kData / 4) return fail(err, "PDI partition length past the end of the file");
  // Rebuild the headers from the parsed fields: any word this layout does not
  // define (or defines differently) shows up as a difference.
  std::vector<uint32_t> ref = headers(p, n);
  for (size_t i = 0; i < ref.size(); i++)
    if (ref[i] != w[i]) {
      char m[96];
      std::snprintf(m, sizeof m, "PDI header word at 0x%zx is 0x%08x, layout expects 0x%08x", 4 * i, w[i], ref[i]);
      return fail(err, m);
    }
  size_t padded = (n + 3) / 4 * 4;
  if (w.size() != kData / 4 + padded) return fail(err, "PDI has data after the partition");
  for (size_t i = kData / 4 + n; i < w.size(); i++)
    if (w[i]) return fail(err, "PDI partition padding is not zero");
  p.cdo.assign(w.begin() + kData / 4, w.begin() + kData / 4 + n);
  *out = std::move(p);
  return true;
}

}  // namespace strix::npu::aie
