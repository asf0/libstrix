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

QuantizedWeight quantize_weight(const std::uint16_t* weight, std::size_t n_live, std::size_t k) {
  if (n_live == 0) fail("a layer needs at least one live column");
  if (k == 0 || k % kChunkK != 0) fail("weight k must be a positive multiple of 64");
  QuantizedWeight q;
  q.n_live = n_live;
  q.k = k;
  q.codes.resize(n_live * k);
  q.scales.resize(n_live);
  std::vector<std::uint64_t> l1(n_live);
  parallel(n_live, [&](std::size_t r) {
    std::int8_t* codes = q.codes.data() + r * k;
    q.scales[r] = quantize_row(weight + r * k, k, codes);
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < k; ++i) {
      const int v = codes[i];
      sum += static_cast<std::uint64_t>(v < 0 ? -v : v);
    }
    l1[r] = sum;
  });
  q.max_column_l1 = *std::max_element(l1.begin(), l1.end());
  return q;
}

QuantizedWeight quantized_weight_from_i8(const std::int8_t* codes, const float* scales,
                                         std::size_t n_live, std::size_t k) {
  if (n_live == 0) fail("a layer needs at least one live column");
  if (k == 0 || k % kChunkK != 0) fail("weight k must be a positive multiple of 64");
  if (!codes || !scales) fail("null weight codes or scales");
  for (std::size_t r = 0; r < n_live; ++r)
    if (!std::isfinite(scales[r])) fail("non-finite weight scale");
  QuantizedWeight q;
  q.n_live = n_live;
  q.k = k;
  q.codes.assign(codes, codes + n_live * k);
  q.scales.assign(scales, scales + n_live);
  std::vector<std::uint64_t> l1(n_live);
  parallel(n_live, [&](std::size_t r) {
    const std::int8_t* row = q.codes.data() + r * k;
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < k; ++i) {
      const int v = row[i];
      sum += static_cast<std::uint64_t>(v < 0 ? -v : v);
    }
    l1[r] = sum;
  });
  q.max_column_l1 = *std::max_element(l1.begin(), l1.end());
  return q;
}

void pack_chain_panel(const std::int8_t* codes, std::size_t n_live, std::size_t panel,
                      std::uint8_t* out, std::size_t k) {
  if (k == 0 || k % kChunkK != 0) fail("pack_chain_panel: k must be a positive multiple of 64");
  const std::size_t kc = k / kChunkK, chunk = kTileCodeBytes;
  const std::size_t panel_bytes = static_cast<std::size_t>(chain_b_panel_bytes(static_cast<std::uint32_t>(k)));
  std::memset(out, 0, panel_bytes);
  for (std::size_t n = 0; n < kChainPanelCols; ++n) {
    const std::size_t col_global = panel * kChainPanelCols + n;
    if (col_global >= n_live) break;
    const std::int8_t* src = codes + col_global * k;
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
  const std::size_t panel_bytes = static_cast<std::size_t>(chain_b_panel_bytes(static_cast<std::uint32_t>(q.k)));
  std::vector<std::vector<std::uint8_t>> out(panels);
  parallel(panels, [&](std::size_t p) {
    out[p].resize(panel_bytes);
    pack_chain_panel(q.codes.data(), q.n_live, p, out[p].data(), q.k);
  });
  return out;
}

std::uint64_t chain_a_offset(std::uint32_t rows, std::uint32_t r, std::uint32_t k_idx, std::uint32_t k) {
  const std::uint32_t kc = chain_kc(k);
  const std::uint64_t steps = chain_steps(rows, k);
  const std::uint32_t e = r / 16, band = (r / 8) % 2, i = r % 8, j = e % 12, gen = e / 12;
  const std::uint32_t o = 2 * (j * kc / 24), c = k_idx / 64;
  const std::uint64_t n = std::uint64_t{gen} * kc + o + (c + kc - o) % kc;  // the step that reads chunk c
  const std::uint32_t pos = j * 512 + ((k_idx % 64) / 8) * 64 + 8 * i + k_idx % 8;  // byte of the step's 6144-byte image
  const std::uint32_t g = pos / 16, ch = g % 2;
  return ((2 * band + ch) * steps + n) * (kChainAStepBytes / 4) + (g / 2) * 16 + pos % 16;
}

void pack_chain_a(const std::int8_t* a, std::uint32_t rows, std::uint8_t* out, std::uint32_t k) {
  if (rows == 0 || rows % kChainRows) fail("chain A: rows must be a positive multiple of 16");
  if (k == 0 || k % 64) fail("chain A: k must be a positive multiple of 64");
  std::memset(out, 0, chain_a_bytes(rows, k));
  parallel(rows, [&](std::size_t r) {
    for (std::uint32_t ki = 0; ki < k; ++ki)
      out[chain_a_offset(rows, static_cast<std::uint32_t>(r), ki, k)] =
          static_cast<std::uint8_t>(a[r * k + ki]);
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
