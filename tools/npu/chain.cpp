// SPDX-License-Identifier: GPL-3.0-only
#include "chain.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>

#include "chain_elfs.h"
#include "common.h"
#include "gemm/model/array_model.h"
#include "provider.h"

namespace npu_tools {

namespace {

template <typename F>
void parallel_rows(std::size_t count, F&& body) {
  const std::size_t threads = std::max<std::size_t>(1, std::min<std::size_t>({std::thread::hardware_concurrency(), 16, count}));
  std::vector<std::thread> pool;
  const std::size_t per = (count + threads - 1) / threads;
  for (std::size_t t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      for (std::size_t i = t * per; i < std::min(count, (t + 1) * per); ++i) body(i);
    });
  for (auto& th : pool) th.join();
}

std::int32_t dot(const std::int8_t* a, const std::int8_t* b, std::uint32_t k) {
  std::int32_t s = 0;
  for (std::uint32_t i = 0; i < k; ++i) s += std::int32_t(a[i]) * std::int32_t(b[i]);
  return s;
}

}  // namespace

gemm::Elfs find_chain_elfs(const std::optional<std::string>& dir, std::string* source) {
  std::string d = dir.value_or("");
  if (d.empty())
    if (const char* e = std::getenv("STRIX_NPU_CHAIN_ELF_DIR")) d = e;
  if (!d.empty()) {
    try {
      gemm::Elfs e = gemm::load_elfs(d);
      if (source) *source = d;
      return e;
    } catch (const std::exception& e) {
      throw Fatal(kUsage, std::string("chain ELFs: ") + e.what());
    }
  }
  const auto em = npu::embedded_chain_elfs();
  for (const npu::EmbeddedElf& e : em)
    if (!e.data)
      throw Fatal(kUsage, "no chain core ELFs: pass --elf-dir (csrc/npu/kernels output), set STRIX_NPU_CHAIN_ELF_DIR, "
                          "or build the tools with -DSTRIX_NPU_CHAIN_ELF_DIR=...");
  gemm::Elfs e;
  auto copy = [](const npu::EmbeddedElf& x) { return std::vector<std::uint8_t>(x.data, x.data + x.size); };
  e.headw = copy(em[0]), e.headn = copy(em[1]), e.member = copy(em[2]), e.tail = copy(em[3]);
  if (source) *source = "embedded at build time";
  return e;
}

ChainProgram build_chain_program(const gemm::Shape& s, unsigned panels, const gemm::Elfs& elfs,
                                 const std::vector<strix::npu::aie::Tile>& dump_tiles) {
  ChainProgram p;
  p.shape = s;
  p.panels = panels;
  try {
    s.check();
    gemm::Array array = gemm::make_array(s);
    if (!dump_tiles.empty()) {
      gemm::add_dump(array, dump_tiles);
      p.dump_tiles = dump_tiles;
      p.dump = gemm::make_design(gemm::dump_command(array, dump_tiles), elfs).build().txn_lean;
    }
    const aie::Program built = gemm::make_design(array, elfs).build();
    p.pdi = built.pdi, p.lean = built.txn_lean, p.full = built.txn_full;
    if (built.args.size() != 3 || built.args[0].bytes != p.a_bytes() || built.args[1].bytes != p.b_bytes() ||
        built.args[2].bytes != p.c_span())
      throw Fatal(kUsage, "the built design's argument sizes differ from the shape's");
  } catch (const aie::Error& e) {
    throw Fatal(kUsage, std::string("cannot build the chain program: ") + e.what());
  }
  p.source = "built by csrc/npu/gemm";
  return p;
}

ChainProgram load_chain_program(const std::string& dir, npu::Shape shape, std::uint32_t rows) {
  npu::Program q;
  try {
    auto provider = npu::make_dir_provider(dir);
    if (!provider->has(shape, rows)) throw npu::Error("no pdi.bin for that shape and row count");
    q = provider->load(shape, rows);
  } catch (const npu::Error& e) {
    throw Fatal(kUsage, e.what());
  }
  if (q.streams.size() != 1 || q.recovery.size() > 1) throw Fatal(kUsage, "npu-gemm runs chain programs with one stream for all panels");
  ChainProgram p;
  p.shape.rows = q.rows, p.shape.k = q.k, p.shape.shift = q.shift, p.shape.pitch = q.pitch;
  p.panels = q.panels;
  p.pdi = q.pdi;
  p.lean = q.streams_lean ? q.streams[0] : std::vector<std::uint8_t>{};
  p.full = q.streams_lean ? q.recovery[0] : q.streams[0];
  p.source = dir;
  return p;
}

void save_chain_program(const ChainProgram& p, const std::string& dir, npu::Shape shape) {
  namespace fs = std::filesystem;
  if (p.shape.cols != gemm::kArrayCols || p.shape.k != npu::kProgramK || p.panels != npu::shape_panels(shape))
    throw Fatal(kUsage, "--save writes runtime programs only: 8 columns, K 2560, the shape's panels");
  const fs::path d = fs::path(dir) / npu::shape_name(shape) / std::to_string(p.shape.rows);
  fs::create_directories(d);
  write_file((d / "pdi.bin").string(), p.pdi.data(), p.pdi.size());
  write_file((d / "txn.bin").string(), p.full.data(), p.full.size());
  write_file((d / "txn_lean.bin").string(), p.lean.data(), p.lean.size());
  const std::string m = "# written by npu-gemm --save\nstream=lean\nlean_after_load=1\nshift=" +
                        std::to_string(p.shape.shift) + "\n";
  write_file((d / "program.txt").string(), m.data(), m.size());
}

std::uint64_t chain_a_index(const gemm::Shape& s, std::uint32_t r, std::uint32_t k) {
  const std::uint32_t kc = s.kc();
  const std::uint64_t steps = s.steps();
  const std::uint32_t e = r / 16, band = (r / 8) % 2, i = r % 8, j = e % gemm::kSlots, gen = e / gemm::kSlots;
  const std::uint32_t o = gemm::slot_offset(j, kc), c = k / gemm::kChunkK;
  const std::uint64_t n = std::uint64_t{gen} * kc + o + (c + kc - o) % kc;
  const std::uint32_t pos = j * 512 + ((k % 64) / 8) * 64 + 8 * i + k % 8;
  const std::uint32_t g = pos / 16, ch = g % 2;
  return ((2 * band + ch) * steps + n) * (gemm::kAStepBytes / 2) + (g / 2) * 16 + pos % 16;
}

std::uint64_t chain_b_index(const gemm::Shape& s, std::uint32_t kk, std::uint32_t n) {
  const std::uint64_t kc = s.kc(), chunk = gemm::kBChunkBytes;
  const std::uint32_t ct = n / gemm::kTn, nn = n % gemm::kTn, col = (ct + 1) / 2;
  const std::uint32_t first = col ? 2 * col - 1 : 0, count = col ? 2 : 1, t = ct - first;
  const std::uint32_t c = kk / 64, kb = (kk % 64) / 8;
  return first * kc * chunk + (std::uint64_t{c} * count + t) * chunk + (((nn / 16) * 8 + kb) * 2 + (nn % 16) / 8) * 64 +
         (kk % 8) * 8 + nn % 8;
}

ChainData make_chain_data(std::uint32_t rows, std::uint32_t live_rows, std::size_t n_live, std::uint32_t k,
                          std::uint64_t seed) {
  ChainData d;
  d.rows = rows, d.k = k, d.n_live = n_live;
  d.a.assign(std::size_t{rows} * k, 0);
  d.a_scale.assign(rows, 0.0f);
  Rng rng(seed);
  std::vector<float> x(k);
  for (std::uint32_t t = 0; t < live_rows; ++t) {
    const float gain = t == 5 && live_rows > 6 ? 0.0f : 0.5f * float(1 + t % 7);  // one zero row
    float absmax = 0;
    for (std::uint32_t i = 0; i < k; ++i) absmax = std::max(absmax, std::fabs(x[i] = gain * rng.normal()));
    if (absmax == 0) continue;
    d.a_scale[t] = absmax / 127.0f;
    for (std::uint32_t i = 0; i < k; ++i)
      d.a[std::size_t{t} * k + i] = std::int8_t(std::clamp(int(std::nearbyint(x[i] / d.a_scale[t])), -127, 127));
  }
  d.w.resize(n_live * k);
  d.b_scale.resize(n_live);
  Rng wr(seed + 77);
  std::vector<std::uint16_t> row(k);
  for (std::size_t n = 0; n < n_live; ++n) {
    const float gain = 0.02f * float(1 + n % 5);
    for (std::uint32_t i = 0; i < k; ++i) row[i] = npu::f32_to_bf16_rne(gain * wr.normal());
    d.b_scale[n] = npu::quantize_row(row.data(), k, d.w.data() + n * k);
  }
  return d;
}

std::uint64_t chain_max_abs(const ChainData& d, bool* exact) {
  const double work = double(d.rows) * double(d.n_live) * d.k;
  if (work <= 4e9) {
    std::vector<std::uint64_t> per(d.rows, 0);
    parallel_rows(d.rows, [&](std::size_t r) {
      std::uint64_t m = 0;
      for (std::size_t n = 0; n < d.n_live; ++n) {
        const std::int64_t v = dot(&d.a[r * d.k], &d.w[n * d.k], d.k);
        m = std::max<std::uint64_t>(m, std::uint64_t(v < 0 ? -v : v));
      }
      per[r] = m;
    });
    if (exact) *exact = true;
    return *std::max_element(per.begin(), per.end());
  }
  auto norm = [&](const std::int8_t* v) {
    double s = 0;
    for (std::uint32_t i = 0; i < d.k; ++i) s += double(v[i]) * v[i];
    return std::sqrt(s);
  };
  double am = 0, wm = 0;
  for (std::uint32_t r = 0; r < d.rows; ++r) am = std::max(am, norm(&d.a[std::size_t{r} * d.k]));
  for (std::size_t n = 0; n < d.n_live; ++n) wm = std::max(wm, norm(&d.w[n * d.k]));
  if (exact) *exact = false;
  return std::uint64_t(std::ceil(am * wm));
}

void chain_sums(const ChainData& d, std::span<const std::uint32_t> rows, std::size_t col0, std::size_t ncols,
                std::int32_t* out) {
  parallel_rows(rows.size(), [&](std::size_t i) {
    const std::int8_t* a = &d.a[std::size_t{rows[i]} * d.k];
    for (std::size_t n = 0; n < ncols; ++n)
      out[i * ncols + n] = col0 + n < d.n_live ? dot(a, &d.w[(col0 + n) * d.k], d.k) : 0;
  });
}

std::vector<std::uint8_t> chain_pack_a(const gemm::Shape& s, const ChainData& d) {
  std::vector<std::uint8_t> out(s.a_bytes());
  if (s.k == npu::kProgramK) npu::pack_chain_a(d.a.data(), s.rows, out.data());  // the runtime's packer
  else gemm::pack_a(s, d.a.data(), out.data());
  return out;
}

std::vector<std::uint8_t> chain_pack_b(const gemm::Shape& s, const ChainData& d, unsigned panel) {
  std::vector<std::uint8_t> out(s.b_bytes());
  if (s.k == npu::kProgramK && s.cols == gemm::kArrayCols) {
    npu::pack_chain_panel(d.w.data(), d.n_live, panel, out.data());  // the runtime's packer
    return out;
  }
  const std::size_t np = s.panel_n(), col0 = std::size_t{panel} * np;
  std::vector<std::int8_t> b(std::size_t{s.k} * np, 0);
  for (std::size_t n = 0; n < np && col0 + n < d.n_live; ++n)
    for (std::uint32_t kk = 0; kk < s.k; ++kk) b[kk * np + n] = d.w[(col0 + n) * s.k + kk];
  gemm::pack_b(s, b.data(), out.data());
  return out;
}

SimSys::Model chain_sim_model(const gemm::Shape& s, bool array) {
  if (array) {
    auto model = std::make_shared<gemm::model::ArrayModel>(gemm::make_array(s), gemm::model::Params{});
    return [s, model](const SimSys::Cmd& c) {
      std::span<std::uint8_t> args[3] = {{reinterpret_cast<std::uint8_t*>(c.args[0]), s.a_bytes()},
                                         {reinterpret_cast<std::uint8_t*>(c.args[1]), s.b_bytes()},
                                         {reinterpret_cast<std::uint8_t*>(c.args[2]), s.c_bytes()}};
      const gemm::model::CommandResult r = model->run(args);
      if (!r.completed || !r.errors.empty())
        throw std::runtime_error("array model: command did not complete" + (r.errors.empty() ? "" : ": " + r.errors[0]));
    };
  }
  return [s](const SimSys::Cmd& c) {
    const auto* a = reinterpret_cast<const std::uint8_t*>(c.args[0]);
    const auto* b = reinterpret_cast<const std::uint8_t*>(c.args[1]);
    auto* out = reinterpret_cast<std::uint8_t*>(c.args[2]);
    const std::uint32_t np = s.panel_n();
    std::vector<std::int8_t> av(std::size_t{s.rows} * s.k), bv(std::size_t{np} * s.k);  // bv[n][k]
    parallel_rows(s.rows, [&](std::size_t r) {
      for (std::uint32_t k = 0; k < s.k; ++k) av[r * s.k + k] = std::int8_t(a[chain_a_index(s, std::uint32_t(r), k)]);
    });
    parallel_rows(np, [&](std::size_t n) {
      for (std::uint32_t k = 0; k < s.k; ++k) bv[n * s.k + k] = std::int8_t(b[chain_b_index(s, k, std::uint32_t(n))]);
    });
    parallel_rows(s.rows, [&](std::size_t r) {
      for (std::uint32_t n = 0; n < np; ++n) {
        const std::int16_t v = gemm::srs16(dot(&av[r * s.k], &bv[std::size_t{n} * s.k], s.k), s.shift);
        std::memcpy(out + gemm::c_index(s, std::uint32_t(r), n), &v, 2);
      }
    });
  };
}

double chain_model_us(const gemm::Shape& s, std::uint64_t* cycles) {
  gemm::model::Params p;
  p.compute = false;
  gemm::model::ArrayModel m(gemm::make_array(s), p);
  std::vector<std::uint8_t> a(s.a_bytes()), b(s.b_bytes()), c(s.c_bytes());
  m.run(a, b, c);
  const gemm::model::CommandResult r = m.run(a, b, c);
  if (!r.completed) throw Fatal(kUsage, "the array model did not complete the command");
  if (cycles) *cycles = r.cycles;
  return r.seconds(p) * 1e6;
}

}  // namespace npu_tools
