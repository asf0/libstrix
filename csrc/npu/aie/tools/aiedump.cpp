// SPDX-License-Identifier: GPL-3.0-only
// aiedump: host-only debugging tool for NPU2 configuration images. It never
// opens the device.
//
//   aiedump pdi FILE [--data N]       list a PDI (CDO commands, decoded BDs and routes)
//   aiedump txn FILE [--data N]       list a transaction stream, with its patch table
//   aiedump loopback DIR [--cols N] [--words N] [--depth shim|mem|coredma] [--merge-sync]
//                        [--pattern split|cblock]
//                                     write the loopback design: DIR/loopback.pdi,
//                                     loopback_full.txn, loopback_lean.txn, loopback.txt;
//                                     with --pattern the receiving BD of the deepest stage
//                                     permutes the words (split: the two-channel 16-byte split
//                                     of the GEMM's A/B buffers, words / 8 per half; cblock: the
//                                     GEMM's staging-to-rows reorder, 320 words) and
//                                     DIR/loopback_perm.bin holds, per output word of a
//                                     column, the input word it must equal (uint32)
//   aiedump ports                     print the switch port tables (for checking against aie-rt)
//
// Exit status: 0 listing complete, 1 the file does not parse, 2 it parses but
// holds something the device model does not explain, 64 usage.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../listing.h"
#include "../loopback.h"

using namespace strix::npu::aie;

static bool read_file(const std::string& path, std::vector<uint8_t>* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out->assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return true;
}
static bool write_file(const std::string& path, const void* data, size_t n) {
  std::ofstream f(path, std::ios::binary);
  f.write(static_cast<const char*>(data), std::streamsize(n));
  return bool(f);
}
static void print_stats(const ListStats& s) {
  std::printf("-- %zu commands, %zu of %zu words decoded, %zu unknown commands, %zu unknown registers, "
              "%zu undefined-field writes, %zu buffer patches\n",
              s.commands, s.words_decoded, s.words, s.unknown_commands, s.unknown_registers, s.undefined_fields, s.patches);
}
static void print_patches(const std::vector<uint8_t>& txn) {
  std::vector<TxnPatch> ps;
  std::string err;
  if (!txn_patches(txn, &ps, &err)) return;
  for (const TxnPatch& p : ps)
    std::printf("-- patch at byte %u: arg %u + 0x%llx -> 0x%08x  (plus field at byte %u, length %u words at byte %u)\n",
                p.op_offset, p.arg_index, (unsigned long long)p.arg_plus, p.reg_addr, p.plus_offset, p.length_words,
                p.length_offset);
}
static int usage() {
  std::fprintf(stderr, "usage: aiedump pdi FILE [--data N] | txn FILE [--data N] | "
                       "loopback DIR [--cols N] [--words N] [--depth shim|mem|coredma] [--merge-sync] [--pattern split|cblock] | ports\n");
  return 64;
}

int main(int argc, char** argv) {
  if (argc < 2) return usage();
  std::string cmd = argv[1];
  try {
    if (cmd == "ports") {
      for (TileKind k : {TileKind::Core, TileKind::Mem, TileKind::Shim})
        for (bool master : {true, false})
          for (unsigned i = 0; i < port_total(k, master); i++) {
            Port p;
            port_from_index(k, i, master, &p);
            std::printf("%s %s %s 0x%05x\n", tile_kind_name(k), master ? "master" : "slave", port_name(p).c_str(),
                        master ? ss_master_offset(k, p) : ss_slave_offset(k, p));
          }
      return 0;
    }
    if (argc < 3) return usage();
    if (cmd == "pdi" || cmd == "txn") {
      size_t max_data = 8;
      for (int i = 3; i + 1 < argc; i++)
        if (!std::strcmp(argv[i], "--data")) max_data = std::strtoul(argv[i + 1], nullptr, 0);
      std::vector<uint8_t> bytes;
      if (!read_file(argv[2], &bytes)) return std::fprintf(stderr, "aiedump: cannot read %s\n", argv[2]), 1;
      std::string text, err;
      ListStats st;
      bool ok = cmd == "pdi" ? list_pdi(bytes, &text, &st, &err, max_data) : list_txn(bytes, &text, &st, &err, max_data);
      if (!ok) return std::fprintf(stderr, "aiedump: %s\n", err.c_str()), 1;
      std::fputs(text.c_str(), stdout);
      if (cmd == "txn") print_patches(bytes);
      print_stats(st);
      return st.complete() ? 0 : 2;
    }
    if (cmd == "loopback") {
      LoopbackOptions o;
      int pattern = 0;
      for (int i = 3; i < argc; i++) {
        std::string a = argv[i], v = i + 1 < argc ? argv[i + 1] : "";
        if (a == "--merge-sync") o.merge_sync = true;
        else if (a == "--cols") o.cols = unsigned(std::stoul(v)), i++;
        else if (a == "--words") o.words = uint32_t(std::stoul(v)), i++;
        else if (a == "--depth") {
          o.depth = v == "shim" ? LoopbackDepth::Shim : v == "mem" ? LoopbackDepth::MemTile : LoopbackDepth::CoreDma;
          if (v != "shim" && v != "mem" && v != "coredma") return usage();
          i++;
        } else if (a == "--pattern") {
          if (v == "split") pattern = 1;
          else if (v == "cblock") pattern = 2;
          else return usage();
          i++;
        } else return usage();
      }
      if (pattern == 1 && o.words % 8) return std::fprintf(stderr, "aiedump: --pattern split needs words a multiple of 8\n"), 64;
      set_layout_pattern(o, pattern == 1 ? LayoutPattern::Split : pattern == 2 ? LayoutPattern::CBlock : LayoutPattern::None);
      Program p = make_loopback(o).build();
      std::string dir = argv[2], text, part, err;
      ListStats st;
      if (!list_pdi(p.pdi, &text, &st, &err) || !list_txn(p.txn_full, &part, &st, &err)) return std::fprintf(stderr, "aiedump: %s\n", err.c_str()), 1;
      text += "\n== full stream ==\n" + part;
      part.clear();
      list_txn(p.txn_lean, &part, &st, &err);
      text += "\n== lean stream ==\n" + part;
      if (!write_file(dir + "/loopback.pdi", p.pdi.data(), p.pdi.size()) ||
          !write_file(dir + "/loopback_full.txn", p.txn_full.data(), p.txn_full.size()) ||
          !write_file(dir + "/loopback_lean.txn", p.txn_lean.data(), p.txn_lean.size()) ||
          !write_file(dir + "/loopback.txt", text.data(), text.size()))
        return std::fprintf(stderr, "aiedump: cannot write into %s\n", dir.c_str()), 1;
      if (pattern) {
        LoopbackOptions one = o;
        one.cols = 1;
        std::vector<uint32_t> id(o.words);
        for (uint32_t w = 0; w < o.words; w++) id[w] = w;
        std::vector<uint32_t> perm = loopback_expected(one, id);
        if (!write_file(dir + "/loopback_perm.bin", perm.data(), perm.size() * 4))
          return std::fprintf(stderr, "aiedump: cannot write into %s\n", dir.c_str()), 1;
      }
      std::printf("loopback: %u columns, %u words per column\n", unsigned(p.cols), o.words);
      for (size_t i = 0; i < p.args.size(); i++)
        std::printf("  arg %zu '%s' %s %llu bytes\n", i, p.args[i].name.c_str(), p.args[i].kind == ArgKind::In ? "in" : "out",
                    (unsigned long long)p.args[i].bytes);
      std::printf("  pdi %zu bytes, full stream %zu bytes, lean stream %zu bytes\n", p.pdi.size(), p.txn_full.size(), p.txn_lean.size());
      return 0;
    }
  } catch (const std::exception& e) {
    return std::fprintf(stderr, "aiedump: %s\n", e.what()), 1;
  }
  return usage();
}
