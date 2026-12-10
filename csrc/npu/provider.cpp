// SPDX-License-Identifier: GPL-3.0-only
#include "provider.h"

#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

#include "pack.h"
#include "xdna.h"

namespace strix::npu {

namespace fs = std::filesystem;

Program program_geometry(Shape shape, std::uint32_t rows, std::uint32_t shift, std::uint32_t k) {
  if (!valid_chain_k(k)) fail("k " + std::to_string(k) + " must be a multiple of 128 in 1536..3200");
  Program p;
  p.shape = shape;
  p.rows = rows;
  p.k = k;
  p.pitch = shape_pitch(shape);
  p.panels = shape_panels(shape);
  p.shift = shift;
  p.a_bytes = rows ? chain_a_bytes(rows, k) : 0;
  p.b_bytes = chain_b_panel_bytes(k);
  p.lean_after_load = true;
  p.c_bytes = std::uint64_t{rows} * p.pitch * 2;
  p.c_span = rows ? (std::uint64_t{rows - 1} * p.pitch + p.panel_n) * 2 : 0;
  for (std::uint32_t i = 0; i < p.panels; ++i) p.c_offset.push_back(std::uint64_t{i} * p.panel_n * 2);
  return p;
}

void validate_program(const Program& p, Shape shape, std::uint32_t rows, std::uint32_t k) {
  const std::string who = std::string("program ") + shape_name(shape) + "/" + std::to_string(rows) + ": ";
  auto need = [&](bool ok, const char* what) {
    if (!ok) fail(who + what);
  };
  need(p.kind == ProgramKind::Chain && p.c_type == CType::Int16, "not a chain program (int16 C)");
  need(p.shape == shape, "built for another shape");
  need(p.rows == rows && rows != 0 && p.row_granularity == kChainRows && rows % kChainRows == 0,
       "row count mismatch");
  need(valid_chain_k(k) && p.k == k && p.panel_n == kChainPanelN,
       "program K or panel_n differs from expected chain geometry");
  need(p.pitch == shape_pitch(shape) && p.panels == shape_panels(shape), "pitch or panel count differs from the shape's");
  need(p.shift <= 31, "shift must be 0..31");
  need(p.num_tiles != 0, "num_tiles is 0");
  need(!p.pdi.empty(), "empty PDI");
  need(p.streams.size() == 1 || p.streams.size() == p.panels, "needs one transaction stream, or one per panel");
  for (const auto& s : p.streams) need(!s.empty(), "empty transaction stream");
  need(p.recovery.empty() == !p.streams_lean, "lean normal streams need full recovery streams, and only they");
  need(p.recovery.empty() || p.recovery.size() == 1 || p.recovery.size() == p.panels,
       "needs one recovery stream, or one per panel");
  for (const auto& s : p.recovery) need(!s.empty(), "empty recovery stream");
  need(p.a_bytes == chain_a_bytes(rows, k), "a_bytes is not chain_steps(rows, k) * 12288");
  need(p.b_bytes == chain_b_panel_bytes(k), "b_bytes is not one packed panel");
  need(p.c_bytes == std::uint64_t{rows} * p.pitch * 2, "c_bytes is not rows * pitch * 2");
  need(p.c_offset.size() == p.panels, "c_offset needs one entry per panel");
  for (std::uint64_t off : p.c_offset) need(off <= p.c_bytes && p.c_span <= p.c_bytes - off, "panel output outside the C arena");
  for (std::uint32_t i = 0; i < p.c_offset.size(); ++i)
    need(p.c_offset[i] == std::uint64_t{i} * p.panel_n * 2, "c_offset is not panel * panel_n * 2");
  need(p.c_span != 0, "c_span is 0");
}

namespace {

bool read_file(const fs::path& path, std::vector<std::uint8_t>* out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  const std::streamsize n = f.tellg();
  out->resize(static_cast<std::size_t>(n));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(out->data()), n);
  return static_cast<bool>(f);
}

std::uint64_t parse_u64(const std::string& text, const std::string& where) {
  errno = 0;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(text.c_str(), &end, 0);
  if (text.empty() || errno != 0 || *end != '\0') fail(where + ": bad integer '" + text + "'");
  return v;
}

std::string trim(const std::string& s) {
  const std::size_t a = s.find_first_not_of(" \t\r");
  if (a == std::string::npos) return {};
  return s.substr(a, s.find_last_not_of(" \t\r") - a + 1);
}

struct Manifest {
  std::vector<std::pair<std::string, std::string>> items;  // key, value
  std::vector<std::string> where;
};

Manifest read_manifest(const fs::path& path) {
  std::ifstream f(path);
  if (!f) fail("cannot read " + path.string());
  Manifest m;
  std::string line;
  for (int no = 1; std::getline(f, line); ++no) {
    line = trim(line.substr(0, line.find('#')));
    if (line.empty()) continue;
    const std::string where = path.string() + ":" + std::to_string(no);
    const std::size_t eq = line.find('=');
    if (eq == std::string::npos) fail(where + ": expected key=value");
    m.items.emplace_back(trim(line.substr(0, eq)), trim(line.substr(eq + 1)));
    m.where.push_back(where);
  }
  return m;
}

// Applies the keys; returns the value of `stream` ("" when absent).
std::string apply_manifest(const Manifest& m, Program* p) {
  std::string stream;
  for (std::size_t i = 0; i < m.items.size(); ++i) {
    const std::string& key = m.items[i].first;
    const std::string& value = m.items[i].second;
    const std::string& where = m.where[i];
    auto u32 = [&] { return static_cast<std::uint32_t>(parse_u64(value, where)); };
    if (key == "kind") {
      if (value != "chain") fail(where + ": only kind=chain programs exist");
    } else if (key == "rows") p->rows = u32();
    else if (key == "pitch") p->pitch = u32();
    else if (key == "panels") p->panels = u32();
    else if (key == "k") p->k = u32();
    else if (key == "panel_n") p->panel_n = u32();
    else if (key == "row_granularity") p->row_granularity = u32();
    else if (key == "num_tiles") p->num_tiles = u32();
    else if (key == "max_opc") p->max_opc = u32();
    else if (key == "shift") p->shift = u32();
    else if (key == "a_bytes") p->a_bytes = parse_u64(value, where);
    else if (key == "b_bytes") p->b_bytes = parse_u64(value, where);
    else if (key == "c_bytes") p->c_bytes = parse_u64(value, where);
    else if (key == "c_span") p->c_span = parse_u64(value, where);
    else if (key == "lean_after_load") {
      const std::uint64_t v = parse_u64(value, where);
      if (v > 1) fail(where + ": lean_after_load must be 0 or 1");
      p->lean_after_load = v == 1;
    } else if (key == "stream") {
      if (value != "full" && value != "lean") fail(where + ": stream must be full or lean");
      stream = value;
    } else if (key == "c_offset") {
      p->c_offset.clear();
      std::istringstream items(value);
      for (std::string item; std::getline(items, item, ',');)
        p->c_offset.push_back(parse_u64(trim(item), where));
    } else {
      fail(where + ": unknown key '" + key + "'");
    }
  }
  return stream;
}

class DirProvider final : public ProgramProvider {
 public:
  explicit DirProvider(std::string dir) : dir_(std::move(dir)) {}

  bool has(Shape shape, std::uint32_t rows) override {
    std::error_code ec;
    return fs::is_regular_file(at(shape, rows) / "pdi.bin", ec);
  }

  void request_k(std::uint32_t k) override {
    if (!valid_chain_k(k)) fail("k " + std::to_string(k) + " must be a multiple of 128 in 1536..3200");
    k_ = k;
  }

  Program load(Shape shape, std::uint32_t rows) override {
    const fs::path d = at(shape, rows);
    std::error_code ec;
    Manifest m;
    if (fs::is_regular_file(d / "program.txt", ec)) m = read_manifest(d / "program.txt");
    Program p = program_geometry(shape, rows, 0, k_);
    if (!read_file(d / "pdi.bin", &p.pdi)) fail("cannot read " + (d / "pdi.bin").string());
    std::string stream = apply_manifest(m, &p);
    const bool have_lean = fs::is_regular_file(d / "txn_lean.bin", ec) || fs::is_regular_file(d / "txn_lean.0.bin", ec);
    if (stream.empty()) stream = have_lean ? "lean" : "full";
    std::vector<std::vector<std::uint8_t>> full = read_streams(d, "txn", p.panels);
    if (stream == "lean") {
      p.streams = read_streams(d, "txn_lean", p.panels);
      p.recovery = std::move(full);
      p.streams_lean = true;
    } else {
      p.streams = std::move(full);
      p.streams_lean = false;
    }
    validate_program(p, shape, rows, k_);
    return p;
  }

 private:
  // <d>/<base>.bin, else <d>/<base>.<p>.bin for every panel.
  static std::vector<std::vector<std::uint8_t>> read_streams(const fs::path& d, const std::string& base,
                                                             std::uint32_t panels) {
    std::vector<std::vector<std::uint8_t>> out;
    std::vector<std::uint8_t> bytes;
    if (read_file(d / (base + ".bin"), &bytes)) {
      out.push_back(std::move(bytes));
      return out;
    }
    for (std::uint32_t i = 0; i < panels; ++i) {
      const fs::path f = d / (base + "." + std::to_string(i) + ".bin");
      if (!read_file(f, &bytes)) fail("cannot read " + (d / (base + ".bin")).string() + " or " + f.string());
      out.push_back(std::move(bytes));
      bytes.clear();
    }
    return out;
  }
  fs::path at(Shape shape, std::uint32_t rows) const {
    return fs::path(dir_) / shape_name(shape) / std::to_string(rows);
  }
  std::string dir_;
  std::uint32_t k_ = kProgramK;
};

}  // namespace

std::unique_ptr<ProgramProvider> make_dir_provider(std::string dir) {
  return std::make_unique<DirProvider>(std::move(dir));
}

std::unique_ptr<ProgramProvider> default_provider() {
  const char* which = std::getenv("STRIX_NPU_PROVIDER");
  const std::string sel = which ? which : "";
  if (!sel.empty() && sel != "dir" && sel != "builtin")
    fail("STRIX_NPU_PROVIDER=" + sel + ": expected dir or builtin");
  const char* dir = std::getenv("STRIX_NPU_PROGRAM_DIR");
  const bool have_dir = dir && *dir;
  if (sel == "builtin" || (sel.empty() && !have_dir && builtin_available())) return make_builtin_provider();
  if (!have_dir)
    fail("no NPU programs: build libstrix_npu with the chain core ELFs (STRIX_NPU_CHAIN_ELF_DIR), or set "
         "STRIX_NPU_PROGRAM_DIR to a directory of saved programs (csrc/npu/provider.h)");
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) fail(std::string("STRIX_NPU_PROGRAM_DIR is not a directory: ") + dir);
  return make_dir_provider(dir);
}

}  // namespace strix::npu
