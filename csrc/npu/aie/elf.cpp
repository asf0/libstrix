// SPDX-License-Identifier: GPL-3.0-only
#include "elf.h"

#include <cstdio>
#include <cstring>

#include "device.h"

namespace strix::npu::aie {

namespace {
struct Ehdr {  // Elf32_Ehdr
  uint8_t ident[16];
  uint16_t type, machine;
  uint32_t version, entry, phoff, shoff, flags;
  uint16_t ehsize, phentsize, phnum, shentsize, shnum, shstrndx;
};
struct Phdr {  // Elf32_Phdr
  uint32_t type, offset, vaddr, paddr, filesz, memsz, flags, align;
};
constexpr uint32_t kPtLoad = 1;

bool fail(std::string* err, const std::string& m) {
  if (err) *err = "ELF: " + m;
  return false;
}
}  // namespace

bool elf_parse(std::span<const uint8_t> elf, ElfImage* out, std::string* err) {
  Ehdr eh;
  if (elf.size() < sizeof eh) return fail(err, "shorter than an ELF32 header");
  std::memcpy(&eh, elf.data(), sizeof eh);
  if (std::memcmp(eh.ident, "\177ELF", 4) != 0) return fail(err, "bad magic");
  if (eh.ident[4] != 1 || eh.ident[5] != 1) return fail(err, "not ELF32 little-endian");
  if (eh.phentsize != sizeof(Phdr)) return fail(err, "unexpected program header size");
  if (eh.phoff > elf.size() || uint64_t(eh.phnum) * sizeof(Phdr) > elf.size() - eh.phoff)
    return fail(err, "program headers past the end of the file");
  ElfImage img;
  img.entry = eh.entry;
  char m[128];
  for (unsigned i = 0; i < eh.phnum; i++) {
    Phdr ph;
    std::memcpy(&ph, elf.data() + eh.phoff + i * sizeof ph, sizeof ph);
    if (ph.type != kPtLoad || ph.memsz == 0) continue;
    if (ph.filesz > ph.memsz) return fail(err, "segment file size exceeds its memory size");
    if (ph.offset > elf.size() || ph.filesz > elf.size() - ph.offset) return fail(err, "segment data past the end of the file");
    if (ph.paddr % 4) {
      std::snprintf(m, sizeof m, "segment %u at 0x%x is not word aligned", i, ph.paddr);
      return fail(err, m);
    }
    ElfLoad ld;
    uint64_t end = uint64_t(ph.paddr) + ph.memsz;
    if (ph.paddr < reg::kCoreProgramBytes) {
      if (end > reg::kCoreProgramBytes) return fail(err, "program segment overflows the 16 KiB program memory");
      ld.target = ElfLoad::Program;
      ld.offset = ph.paddr;
    } else {
      if (ph.paddr < kCoreViewDataBase || end > kCoreViewDataBase + 4ull * reg::kCoreDataBytes) {
        std::snprintf(m, sizeof m, "segment %u at 0x%x is in neither program nor data memory", i, ph.paddr);
        return fail(err, m);
      }
      unsigned quad = (ph.paddr - kCoreViewDataBase) / reg::kCoreDataBytes;
      if ((end - 1 - kCoreViewDataBase) / reg::kCoreDataBytes != quad)
        return fail(err, "data segment crosses a 64 KiB tile-memory boundary");
      ld.target = ElfLoad::Data;
      ld.offset = ph.paddr % reg::kCoreDataBytes;
      ld.drow = quad == 0 ? -1 : quad == 2 ? 1 : 0;
      ld.dcol = quad == 1 ? -1 : 0;
    }
    ld.words.assign((ph.memsz + 3) / 4, 0);
    if (ph.filesz) std::memcpy(ld.words.data(), elf.data() + ph.offset, ph.filesz);
    img.loads.push_back(std::move(ld));
  }
  if (img.loads.empty()) return fail(err, "no loadable segment");
  *out = std::move(img);
  return true;
}

}  // namespace strix::npu::aie
