// SPDX-License-Identifier: GPL-3.0-only
#include "pack.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <thread>

#include "xdna.h"

namespace strix::npu {

float quantize_row(const std::uint16_t* row, std::size_t k, std::int8_t* codes) {
  float absmax = 0.0f;
  for (std::size_t i = 0; i < k; ++i) {
    const float a = std::fabs(bf16_to_f32(row[i]));
    if (a > absmax) absmax = a;  // false for NaN
  }
  if (std::isinf(absmax)) fail("infinite weight");
  const float scale = absmax / 127.0f;
  if (scale == 0.0f) {
    std::memset(codes, 0, k);
    return 0.0f;
  }
  for (std::size_t i = 0; i < k; ++i) {
    const float q = bf16_to_f32(row[i]) / scale;
    // nearbyint rounds half to even in the default rounding mode; |q| <= ~127.
    const int r = std::isnan(q) ? 0 : static_cast<int>(std::nearbyint(q));
    codes[i] = static_cast<std::int8_t>(std::clamp(r, -127, 127));
  }
  return scale;
}

namespace {
// Runs body(0 .. count-1) on a few threads; rethrows the first failure.
template <typename F>
void parallel(std::size_t count, F&& body) {
  if (count == 0) return;
  const std::size_t hw = std::max<unsigned>(1, std::thread::hardware_concurrency());
  const std::size_t threads = std::min({hw, std::size_t{32}, count});
  const std::size_t per = (count + threads - 1) / threads;
  std::vector<std::exception_ptr> errors(threads);
  std::vector<std::thread> pool;
  for (std::size_t t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      try {
        const std::size_t end = std::min(count, (t + 1) * per);
        for (std::size_t i = t * per; i < end; ++i) body(i);
      } catch (...) {
        errors[t] = std::current_exception();
      }
    });
  }
  for (auto& th : pool) th.join();
  for (auto& e : errors)
    if (e) std::rethrow_exception(e);
}
}  // namespace

QuantizedWeight quantize_weight(const std::uint16_t* weight, std::size_t n_live) {
  if (n_live == 0) fail("a layer needs at least one live column");
  QuantizedWeight q;
  q.n_live = n_live;
  q.codes.resize(n_live * kK);
  q.scales.resize(n_live);
  std::vector<std::uint64_t> l1(n_live);
  parallel(n_live, [&](std::size_t r) {
    std::int8_t* codes = q.codes.data() + r * kK;
    q.scales[r] = quantize_row(weight + r * kK, kK, codes);
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < kK; ++i) sum += static_cast<std::uint64_t>(codes[i] < 0 ? -codes[i] : codes[i]);
    l1[r] = sum;
  });
  q.max_column_l1 = *std::max_element(l1.begin(), l1.end());
  return q;
}

void pack_chain_panel(const std::int8_t* codes, std::size_t n_live, std::size_t panel, std::uint8_t* out) {
  constexpr std::size_t kc = kChunks, chunk = kTileCodeBytes;  // 40, 5120
  std::memset(out, 0, kChainPanelBytes);
  for (std::size_t n = 0; n < kChainPanelCols; ++n) {
    const std::size_t col_global = panel * kChainPanelCols + n;
    if (col_global >= n_live) break;
    const std::int8_t* src = codes + col_global * kK;
    const std::size_t ct = n / kTileN, nn = n % kTileN, col = (ct + 1) / 2;
    const std::size_t first = col ? 2 * col - 1 : 0, count = col ? 2 : 1, t = ct - first;
    // Within a 64-byte block: row k % 8, column n % 8; the block (pair, kb, half).
    const std::size_t pair = nn / 16, half = (nn % 16) / 8, j = nn % 8;
    std::uint8_t* base = out + first * kc * chunk + t * chunk;
    for (std::size_t c = 0; c < kc; ++c) {
      std::uint8_t* image = base + c * count * chunk;
      for (std::size_t kb = 0; kb < 8; ++kb) {
        std::uint8_t* block = image + ((pair * 8 + kb) * 2 + half) * 64 + j;
        const std::int8_t* k8 = src + c * kChunkK + 8 * kb;
        for (std::size_t kk = 0; kk < 8; ++kk) block[8 * kk] = static_cast<std::uint8_t>(k8[kk]);
      }
    }
  }
}

std::vector<std::vector<std::uint8_t>> pack_chain_layer(const QuantizedWeight& q, std::size_t panels) {
  if (q.n_live == 0 || q.n_live > panels * kChainPanelCols) fail("live columns outside the layer's panels");
  std::vector<std::vector<std::uint8_t>> out(panels);
  parallel(panels, [&](std::size_t p) {
    out[p].resize(kChainPanelBytes);
    pack_chain_panel(q.codes.data(), q.n_live, p, out[p].data());
  });
  return out;
}

std::uint64_t chain_a_offset(std::uint32_t rows, std::uint32_t r, std::uint32_t k) {
  constexpr std::uint32_t kc = kChainKc;
  const std::uint64_t steps = chain_steps(rows);
  const std::uint32_t e = r / 16, band = (r / 8) % 2, i = r % 8, j = e % 12, gen = e / 12;
  const std::uint32_t o = 2 * (j * kc / 24), c = k / 64;
  const std::uint64_t n = std::uint64_t{gen} * kc + o + (c + kc - o) % kc;  // the step that reads chunk c
  const std::uint32_t pos = j * 512 + ((k % 64) / 8) * 64 + 8 * i + k % 8;  // byte of the step's 6144-byte image
  const std::uint32_t g = pos / 16, ch = g % 2;
  return ((2 * band + ch) * steps + n) * (kChainAStepBytes / 4) + (g / 2) * 16 + pos % 16;
}

void pack_chain_a(const std::int8_t* a, std::uint32_t rows, std::uint8_t* out) {
  if (rows == 0 || rows % kChainRows) fail("chain A: rows must be a positive multiple of 16");
  std::memset(out, 0, chain_a_bytes(rows));
  parallel(rows, [&](std::size_t r) {
    for (std::uint32_t k = 0; k < kProgramK; ++k)
      out[chain_a_offset(rows, static_cast<std::uint32_t>(r), k)] = static_cast<std::uint8_t>(a[r * kProgramK + k]);
  });
}

void chain_epilogue(const std::int16_t* c16, std::uint32_t rows, std::uint32_t pitch, std::uint32_t n,
                    std::uint32_t shift, const float* a_scale, const float* b_scale, std::uint16_t* out) {
  const float up = std::ldexp(1.0f, static_cast<int>(shift));
  for (std::uint32_t r = 0; r < rows; ++r)
    for (std::uint32_t c = 0; c < n; ++c) {
      volatile float v = static_cast<float>(c16[std::size_t{r} * pitch + c]) * up;  // exact
      v = v * a_scale[r];
      v = v * b_scale[c];
      out[std::size_t{r} * n + c] = f32_to_bf16_rne(v);
    }
}

std::vector<float> column_scales(const QuantizedWeight& q, std::size_t columns) {
  std::vector<float> out(columns, 0.0f);
  for (std::size_t n = 0; n < std::min(columns, q.n_live); ++n)
    out[n] = q.scales[n];
  return out;
}

}  // namespace strix::npu
