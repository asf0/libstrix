// SPDX-License-Identifier: GPL-3.0-only
// Dispatch for Meta Muse-Glimmer-1.5 fractional_q4 (group_size = 256) linears
// on gfx1151.
//
// Routing (env overrides read once, reset via dispatch_init("fq4")):
//   M <= STRIX_FQ4_SKINNY_MAX (default 5):  strix::fq4_w4a16_skinny_gemm
//   M <= STRIX_FQ4_STREAM_MAX (default 48): strix::fq4_w4a16_stream_gemm
//   M >= STRIX_FQ4_DEQUANT_MIN_M (default 2048, N <= 65536, excluding o_proj):
//                                           strix::fq4_dequant + hipBLASLt bf16
//   otherwise:                              strix::fq4_w4a8_wmma_gemm
//     (or chunked fq4_w4a16_stream_gemm when STRIX_FQ4_PREFILL=w4a16)
#include <torch/library.h>

#include <cstdint>
#include <string>
#include <tuple>

#include "dispatch/common.h"

namespace strix::fq4 {
namespace {

using at::Tensor;
using CT = const at::Tensor&;
using COT = const std::optional<at::Tensor>&;
using env::Parse;
using env::When;

const OpHandle<Tensor(CT, CT, CT, COT, int64_t)> kSkinny{
    "strix::fq4_w4a16_skinny_gemm"};
const OpHandle<Tensor(CT, CT, CT, COT, int64_t)> kStream{
    "strix::fq4_w4a16_stream_gemm"};
const OpHandle<Tensor(CT, CT, CT, COT)> kWmma{"strix::fq4_w4a8_wmma_gemm"};

const OpHandle<Tensor(CT, CT)> kDequant{"strix::fq4_dequant"};

env::Var<int64_t> kSkinnyMax{
    "fq4", "STRIX_FQ4_SKINNY_MAX", 5, Parse::kEmptyIsDefault, When::kFirstCall};
env::Var<int64_t> kStreamMax{
    "fq4", "STRIX_FQ4_STREAM_MAX", 48, Parse::kEmptyIsDefault, When::kFirstCall};
env::Var<int64_t> kDequantMinM{
    "fq4", "STRIX_FQ4_DEQUANT_MIN_M", 2048, Parse::kEmptyIsDefault, When::kFirstCall};
constexpr int64_t kDequantMaxN = 65536;

bool prefill_w4a16() {
  static int8_t cached = -1;
  if (cached < 0) {
    auto v = env::raw("STRIX_FQ4_PREFILL");
    cached = (v && *v == "w4a16") ? 1 : 0;
  }
  return cached == 1;
}

enum class Kernel { kSkinny, kStream, kWmma, kStreamChunked, kDequant };

const char* name_of(Kernel k) {
  switch (k) {
    case Kernel::kSkinny: return "fq4_w4a16_skinny_gemm";
    case Kernel::kStream: return "fq4_w4a16_stream_gemm";
    case Kernel::kWmma: return "fq4_w4a8_wmma_gemm";
    case Kernel::kStreamChunked: return "fq4_w4a16_stream_chunked";
    case Kernel::kDequant: return "fq4_dequant_hipblaslt";
  }
  return "";
}

Kernel choose(int64_t m, int64_t n, int64_t k) {
  if (m <= kSkinnyMax.get()) return Kernel::kSkinny;
  if (m <= kStreamMax.get()) return Kernel::kStream;
  if (prefill_w4a16()) return Kernel::kStreamChunked;
  // o_proj (6656x4096): unpadded fq4_dequant outputs 8 KiB power-of-2 row
  // stride to hipBLASLt, hitting a MALL cliff; w4a8 wins even at M=2048..8192.
  const bool o_proj_cliff = (n == 6656 && k == 4096);
  if (!o_proj_cliff && m >= kDequantMinM.get() && n <= kDequantMaxN)
    return Kernel::kDequant;
  return Kernel::kWmma;
}

Tensor ensure_aligned_bf16(CT x) {
  if (x.scalar_type() == at::kBFloat16 && x.stride(1) == 1 &&
      x.stride(0) % 8 == 0 &&
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0) {
    return x;
  }
  return x.to(at::kBFloat16).contiguous();
}

Tensor linear_fq4(CT x, CT w_packed, CT so_row, CT so_col, COT bias,
                  int64_t /*cu_count*/) {
  const auto orig_sizes = x.sizes();
  const bool flatten = x.dim() != 2;
  Tensor x2d = flatten ? x.reshape({-1, x.size(-1)}) : x;
  const int64_t m = x2d.size(0);
  const int64_t k = x2d.size(1);
  const int64_t n = w_packed.size(0);
  if (m == 0) {
    auto out = x2d.new_empty({0, n});
    if (!flatten) return out;
    auto out_sizes = orig_sizes.vec();
    out_sizes.back() = n;
    return out.reshape(out_sizes);
  }

  Tensor out;
  switch (choose(m, n, k)) {
    case Kernel::kSkinny:
      out = kSkinny(ensure_aligned_bf16(x2d), w_packed, so_row, bias, -1);
      break;
    case Kernel::kStream:
      out = kStream(ensure_aligned_bf16(x2d), w_packed, so_row, bias, -1);
      break;
    case Kernel::kStreamChunked: {
      Tensor xa = ensure_aligned_bf16(x2d);
      out = xa.new_empty({m, n});
      for (int64_t r0 = 0; r0 < m; r0 += 64) {
        const int64_t r1 = std::min<int64_t>(r0 + 64, m);
        out.slice(0, r0, r1).copy_(
            kStream(xa.slice(0, r0, r1), w_packed, so_row, bias, -1));
      }
      break;
    }
    case Kernel::kDequant: {
      Tensor xa = x2d.to(at::kBFloat16).contiguous();
      Tensor w_bf16 = kDequant(w_packed, so_row);
      if (slice_gemm(m, xa.size(1))) {
        out = xa.new_empty({m, n});
        for (int64_t i = 0; i < m; i += kSliceRows)
          out.slice(0, i, i + kSliceRows)
              .copy_(at::linear(xa.slice(0, i, i + kSliceRows), w_bf16));
      } else {
        out = at::linear(xa, w_bf16);
      }
      if (bias.has_value()) out.add_(*bias);
      break;
    }
    case Kernel::kWmma:
      out = kWmma(x2d.to(at::kBFloat16).contiguous(), w_packed, so_col, bias);
      break;
  }

  if (x.scalar_type() != at::kBFloat16) out = out.to(x.scalar_type());
  if (!flatten) return out;
  auto out_sizes = orig_sizes.vec();
  out_sizes.back() = n;
  return out.reshape(out_sizes);
}

Tensor linear_fq4_meta(CT x, CT w_packed, CT, CT, COT, int64_t) {
  auto out_sizes = x.sym_sizes().vec();
  out_sizes.back() = w_packed.sym_size(0);
  return meta::new_empty(x, out_sizes);
}

std::tuple<std::string, int64_t> linear_fq4_choose(CT x, CT w_packed, CT, CT, COT,
                                                   int64_t) {
  const int64_t k = x.size(-1);
  const int64_t m = x.dim() == 2 ? x.size(0) : x.numel() / k;
  return {name_of(choose(m, w_packed.size(0), k)), -1};
}

}  // namespace
}  // namespace strix::fq4

TORCH_LIBRARY_FRAGMENT(strix, m) {
  m.def(
      "linear_fq4(Tensor x, Tensor w_packed, Tensor so_row, Tensor so_col, "
      "Tensor? bias, int cu_count) -> Tensor");
  m.def(
      "linear_fq4_choose(Tensor x, Tensor w_packed, Tensor so_row, Tensor "
      "so_col, Tensor? bias, int cu_count) -> (str, int)");
}

TORCH_LIBRARY_IMPL(strix, CUDA, m) {
  m.impl("linear_fq4", &strix::fq4::linear_fq4);
  m.impl("linear_fq4_choose", &strix::fq4::linear_fq4_choose);
}

TORCH_LIBRARY_IMPL(strix, Meta, m) {
  m.impl("linear_fq4", &strix::fq4::linear_fq4_meta);
}

TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  m.impl("linear_fq4_choose", &strix::fq4::linear_fq4_choose);
}
