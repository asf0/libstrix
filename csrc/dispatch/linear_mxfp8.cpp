// SPDX-License-Identifier: GPL-3.0-only
// Native MXFP8 (e4m3 + e8m0) W8A16 dense linears on gfx1151.
//
// MXFP8 dense checkpoints carry `weight` float8_e4m3fn [N, K] and
// `weight_scale` uint8 [N, K/32] (e8m0, byte s scaling its 32 values by
// 2^(s - 127)). The kernels keep both exactly as loaded: the WMMA tile
// decodes the e4m3 bytes into LDS as it stages them (the block scale folded
// into one power-of-two multiply) into a plain bf16 WMMA main loop, and the
// decode GEMV reads each byte once with register decoding.
//
// M <= 8 takes `mxfp8_gemv` (warp-per-row v_perm_b32 + v_dot2_f32_bf16
// register decoding, the mxfp4_gemv rule): the weight stream is what a
// decode step pays for, and one pass per byte beats staging the same tile
// for 16 A rows. Larger M takes `mxfp8_wmma_gemm`, which fuses an optional
// bias in its epilogue. Shapes the fused kernels do not take - a K that is
// not a multiple of 128 (the GEMV still needs K % 32), a pitched activation
// row, a misaligned weight pitch, or a bias at decode M - decode the weight
// once with `mxfp8_dequant` and run at::linear (hipBLASLt) on the bf16
// matrix, sliced in kSliceRows-row slices on the long-K shapes
// (slice_gemm, as linear_fp8 / linear_mxfp4).
//
// Ops (torch.ops.strix):
//   linear_mxfp8(x, w_q, w_s, bias) -> Tensor
//   linear_mxfp8_choose(x, w_q, w_s, bias) -> (str kernel, int cfg)
// The kernels are called through the dispatcher (OpHandle).
#include <torch/library.h>

#include <cstdint>
#include <string>
#include <tuple>

#include "dispatch/common.h"

namespace strix::mxfp8 {
namespace {

using at::Tensor;
using CT = const at::Tensor&;
using COT = const std::optional<at::Tensor>&;

const OpHandle<Tensor(CT, CT, CT)> kGemv{"strix::mxfp8_gemv"};
const OpHandle<Tensor(CT, CT)> kDequant{"strix::mxfp8_dequant"};
const OpHandle<Tensor(CT, CT, CT, COT)> kWmma{"strix::mxfp8_wmma_gemm"};

enum class Kernel { kGemv, kDequant, kWmma };

const char* name_of(Kernel k) {
  switch (k) {
    case Kernel::kGemv: return "mxfp8_gemv";
    case Kernel::kDequant: return "mxfp8_dequant";
    case Kernel::kWmma: return "mxfp8_wmma_gemm";
  }
  return "";
}

// Decode once and run hipBLASLt on prefill shapes where it beats the fused
// WMMA tile: small weights (<= 5M elems) amortize the ~15-24 us dequant from
// M >= 256 (1.14-2.12x); larger weights win from M >= 2048 (K <= 3072,
// 1.05-1.16x) or M >= 4096 (K > 3072, 1.01-1.05x).
inline bool mxfp8_use_dequant(int64_t m, int64_t n, int64_t k) {
  if (n * k <= 5000000) return m >= 256;
  return (k <= 3072) ? (m >= 2048) : (m >= 4096);
}

// Both fused kernels read the e4m3 bytes in place and need their own
// alignment (the GEMV additionally needs K % 32 for its 32-k blocks and no
// bias; the WMMA tile K % 128). Anything else - a K between the two, a
// pitched row, a bias at decode M - decodes the weight once and runs
// hipBLASLt.
Kernel choose(CT x, CT w_q, COT bias) {
  if (x.dim() != 2) return Kernel::kDequant;  // at::linear takes any layout
  const int64_t m = x.size(0), n = w_q.size(0), k = x.size(1);
  const bool cols = x.stride(1) == 1 && w_q.dim() == 2 && w_q.stride(1) == 1 &&
                    w_q.size(1) == k && w_q.stride(0) % 16 == 0 && k % 32 == 0;
  if (cols && m >= 1 && m <= 8 && !bias.has_value() && x.stride(0) % 8 == 0)
    return Kernel::kGemv;
  if (mxfp8_use_dequant(m, n, k)) return Kernel::kDequant;
  if (cols && k % 128 == 0)
    return Kernel::kWmma;
  return Kernel::kDequant;
}

Tensor linear_mxfp8(CT x_2d, CT w_q, CT w_s, COT bias) {
  switch (choose(x_2d, w_q, bias)) {
    case Kernel::kGemv:
      return kGemv(x_2d, w_q, w_s);
    case Kernel::kDequant: {
      // K >= kSliceMinK in kSliceRows-row slices: hipBLASLt drops past ~1K
      // rows on the long-K linears (the same rule as linear_fp8 and
      // linear_mxfp4). The bias is added once, on the whole output.
      Tensor w_cont = (w_q.stride(1) != 1 || w_q.stride(0) % 16 != 0)
                          ? w_q.contiguous()
                          : w_q;
      Tensor s_cont = w_s.stride(1) != 1 ? w_s.contiguous() : w_s;
      Tensor w_bf16 = kDequant(w_cont, s_cont);
      Tensor out;
      if (x_2d.dim() == 2 && slice_gemm(x_2d.size(0), x_2d.size(1))) {
        const int64_t m = x_2d.size(0);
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
  return kWmma(x_2d.contiguous(), w_q, w_s, bias);
}

// Meta: [M, N] in the activation's dtype, M kept symbolic.
Tensor linear_mxfp8_meta(CT x_2d, CT w_q, CT, COT) {
  return meta::new_empty(x_2d, {x_2d.sym_size(0), w_q.sym_size(0)});
}

// No kernel here takes a config argument: cfg is always 0.
std::tuple<std::string, int64_t> linear_mxfp8_choose(CT x_2d, CT w_q, CT,
                                                     COT bias) {
  return {name_of(choose(x_2d, w_q, bias)), 0};
}

}  // namespace
}  // namespace strix::mxfp8

TORCH_LIBRARY_FRAGMENT(strix, m) {
  // The MXFP8 linear of the dense W8A16 path: x [M, K] bf16 against e4m3
  // weights [N, K] and e8m0 scales u8 [N, K/32], read in place. Returns
  // [M, N].
  m.def("linear_mxfp8(Tensor x, Tensor w_q, Tensor w_s, Tensor? bias) -> Tensor");
  // Which kernel linear_mxfp8 runs (mxfp8_gemv, mxfp8_wmma_gemm, or
  // mxfp8_dequant followed by a hipBLASLt linear) and its config (always 0).
  // Meta tensors are enough; nothing runs.
  m.def("linear_mxfp8_choose(Tensor x, Tensor w_q, Tensor w_s, Tensor? bias) -> (str, int)");
}

TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  m.impl("linear_mxfp8", &strix::mxfp8::linear_mxfp8);
  m.impl("linear_mxfp8_choose", &strix::mxfp8::linear_mxfp8_choose);
}

// FakeTensor / Inductor: the output with the token dimension left symbolic.
TORCH_LIBRARY_IMPL(strix, Meta, m) {
  m.impl("linear_mxfp8", &strix::mxfp8::linear_mxfp8_meta);
}
