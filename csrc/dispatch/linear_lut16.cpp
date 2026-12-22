// SPDX-License-Identifier: GPL-3.0-only
// LUT16-G32 W4A16 linears on gfx1151: packed sign-magnitude 4-bit nibbles
// mapping to the 16-level symmetric Lloyd-Max Gaussian codebook (kLut16Bf16)
// with bf16 per-32-element scales.
//
// Ops (torch.ops.strix):
//   linear_lut16(x, w_q, w_s, bias) -> Tensor
//   linear_lut16_choose(x, w_q, w_s, bias) -> (str kernel, int cfg)
#include <torch/library.h>

#include <cstdint>
#include <string>
#include <tuple>

#include "dispatch/common.h"

namespace strix::lut16 {
namespace {

using at::Tensor;
using CT = const at::Tensor&;
using COT = const std::optional<at::Tensor>&;

const OpHandle<Tensor(CT, CT, CT)> kGemv{"strix::lut16_gemv"};
const OpHandle<Tensor(CT, CT, CT, COT, int64_t)> kStream{"strix::lut16_stream_gemm"};
const OpHandle<Tensor(CT, CT)> kDequant{"strix::lut16_dequant"};
const OpHandle<Tensor(CT, CT, CT, COT)> kWmma{"strix::lut16_wmma_gemm"};

enum class Kernel { kGemv, kStream, kDequant, kWmma };

const char* name_of(Kernel k) {
  switch (k) {
    case Kernel::kGemv: return "lut16_gemv";
    case Kernel::kStream: return "lut16_stream_gemm";
    case Kernel::kDequant: return "lut16_dequant";
    case Kernel::kWmma: return "lut16_wmma_gemm";
  }
  return "";
}

inline bool lut16_linear_use_dequant(int64_t m, int64_t k) {
  if (k % 128 != 0) return true;
  if (k <= 2048) return m >= 512;
  if (k == 4096 || k >= 8192) return false;
  return m > 4096;
}

inline bool stream_ok(CT x, CT w_q, CT w_s, COT bias) {
  const int64_t m = x.size(0), k = x.size(1);
  if (m < 1 || m > 64 || k % 256 != 0) return false;
  if (!x.is_contiguous() || x.stride(0) % 8 != 0) return false;
  if (w_q.stride(1) != 1 || w_q.stride(0) % 16 != 0) return false;
  if (w_s.stride(1) != 1 || w_s.stride(0) % 8 != 0) return false;
  if (!x.is_meta()) {
    if (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 != 0) return false;
    if (reinterpret_cast<uintptr_t>(w_q.data_ptr()) % 16 != 0) return false;
    if (reinterpret_cast<uintptr_t>(w_s.data_ptr()) % 16 != 0) return false;
  }
  if (bias.has_value() && (bias->dim() != 1 || !bias->is_contiguous())) return false;
  return true;
}

Kernel choose(CT x, CT w_q, CT w_s, COT bias) {
  const int64_t m = x.size(0);
  const bool use_stream = !env::disabled("lut16_stream") && stream_ok(x, w_q, w_s, bias);
  const int64_t stream_min =
      env::get_int("STRIX_LUT16_STREAM_MIN", 4, env::Parse::kFallback);
  if (use_stream && m >= stream_min) return Kernel::kStream;
  if (m <= 8 && !bias.has_value() && x.is_contiguous() && x.stride(0) % 8 == 0 &&
      w_q.stride(0) % 16 == 0) {
    return Kernel::kGemv;
  }
  if (use_stream) return Kernel::kStream;
  if (lut16_linear_use_dequant(m, x.size(1))) return Kernel::kDequant;
  return Kernel::kWmma;
}

Tensor linear_lut16(CT x_2d, CT w_q, CT w_s, COT bias) {
  switch (choose(x_2d, w_q, w_s, bias)) {
    case Kernel::kGemv:
      return kGemv(x_2d, w_q, w_s);
    case Kernel::kStream:
      return kStream(x_2d, w_q, w_s, bias, -1);
    case Kernel::kDequant: {
      Tensor w_bf16 = kDequant(w_q, w_s);
      const int64_t m = x_2d.size(0);
      Tensor out;
      if (slice_gemm(m, x_2d.size(1))) {
        out = x_2d.new_empty({m, w_q.size(0)});
        for (int64_t i = 0; i < m; i += kSliceRows)
          out.slice(0, i, i + kSliceRows)
              .copy_(at::linear(x_2d.slice(0, i, i + kSliceRows), w_bf16));
      } else {
        out = at::linear(x_2d, w_bf16);
      }
      return bias.has_value() ? out + *bias : out;
    }
    case Kernel::kWmma:
      break;
  }
  return kWmma(w_q, x_2d.contiguous(), w_s, bias);
}

Tensor linear_lut16_meta(CT x_2d, CT w_q, CT, COT) {
  return meta::new_empty(x_2d, {x_2d.sym_size(0), w_q.sym_size(0)});
}

std::tuple<std::string, int64_t> linear_lut16_choose(CT x_2d, CT w_q, CT w_s, COT bias) {
  return {name_of(choose(x_2d, w_q, w_s, bias)), 0};
}

}  // namespace
}  // namespace strix::lut16

TORCH_LIBRARY_FRAGMENT(strix, m) {
  m.def("linear_lut16(Tensor x, Tensor w_q, Tensor w_s, Tensor? bias) -> Tensor");
  m.def("linear_lut16_choose(Tensor x, Tensor w_q, Tensor w_s, Tensor? bias) -> (str, int)");
}

TORCH_LIBRARY_IMPL(strix, CUDA, m) {
  m.impl("linear_lut16", &strix::lut16::linear_lut16);
  m.impl("linear_lut16_choose", &strix::lut16::linear_lut16_choose);
}

TORCH_LIBRARY_IMPL(strix, Meta, m) {
  m.impl("linear_lut16", &strix::lut16::linear_lut16_meta);
}
