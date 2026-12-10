// SPDX-License-Identifier: GPL-3.0-only
// Native MXFP4 (e2m1 + e8m0) W4A16 linears on gfx1151: the per-forward
// routing of python/strix_vllm/mxfp4.py, ported line by line
// (tests/legacy/mxfp4.py holds the frozen original;
// tests/test_dispatch_mxfp4.py compares the two).
//
// Quark MXFP4 checkpoints carry `weight` u8 [N, K/2] (two e2m1 values per
// byte) and `weight_scale` u8 [N, K/32] (e8m0). vLLM has no native ROCm
// kernel for them - AiterMxfp4LinearKernel needs supports_mx(), false on
// gfx1151 - so EmulationMxfp4LinearKernel runs, and by default it dequantizes
// every weight matrix to bf16 on every forward. The plugin's kernel keeps the
// packed bytes and the e8m0 scales exactly as loaded and runs
// strix::mxfp4_wmma_gemm, which decodes the nibbles into LDS as it stages
// them, into a plain bf16 WMMA main loop.
//
// The activation QDQ of the emulation is deliberately skipped (W4A16): the
// checkpoint's activation format is only dynamic fp4, so keeping bf16
// activations is strictly more accurate, and there is no per-forward pass
// over x. Measured on gemma-4-31B-it-MXFP4 at 512 context: 611 ms/step decode
// for the default emulation, 271 ms for dequant-at-load and 127.5 ms for the
// WMMA tile, with 18.1 GiB of weights instead of 59.2 and teacher-forced
// top-1 agreement of 1.0000 against the dequant-at-load text.
//
// M <= 8 takes `mxfp4_gemv` instead: warp-per-row v_perm_b32 + v_dot2_f32_bf16
// register decoding beats the WMMA tile across M=1..8 on the 31B shapes
// (1.10-3.92x, reaching 227 GB/s at M=1 on N=43008, K=5376).
//
// Prefill M (>= kDequantMinM rows) decodes the weight once with
// `mxfp4_dequant` and runs hipBLASLt on the bf16 matrix (mxfp4_use_dequant in
// dispatch/common.h, which linear_w4a16 shares): the fused tile re-decodes
// every weight tile once per 128-row M block and stays at ~30 TF, while
// decode + hipBLASLt reaches 37-44 TF on the 31B's qkv / o / gate_up shapes
// at M 2048-8192 (1.16-1.40x). The 21504-K down projection wins too up to M
// 2048 but keeps the fused tile from kDequantLongKMaxM up: hipBLASLt itself
// drops to 26 TF there at M 8192.
//
// Ops (torch.ops.strix):
//   linear_mxfp4(x, w_q, w_s, bias) -> Tensor
//   linear_mxfp4_choose(x, w_q, w_s, bias) -> (str kernel, int cfg)
// The kernels are called through the dispatcher (OpHandle).
#include <pybind11/pybind11.h>
#include <torch/library.h>

#include <cstdint>
#include <string>
#include <tuple>

#include "dispatch/common.h"
#include "dispatch/pymodule.h"

namespace strix::mxfp4 {
namespace {

using at::Tensor;
using CT = const at::Tensor&;
using COT = const std::optional<at::Tensor>&;

const OpHandle<Tensor(CT, CT, CT)> kGemv{"strix::mxfp4_gemv"};
const OpHandle<Tensor(CT, CT)> kDequant{"strix::mxfp4_dequant"};
const OpHandle<Tensor(CT, CT, CT, COT)> kWmma{"strix::mxfp4_wmma_gemm"};

enum class Kernel { kGemv, kDequant, kWmma };

const char* name_of(Kernel k) {
  switch (k) {
    case Kernel::kGemv: return "mxfp4_gemv";
    case Kernel::kDequant: return "mxfp4_dequant";
    case Kernel::kWmma: return "mxfp4_wmma_gemm";
  }
  return "";
}

// Decode and small verify (M <= 8) are weight-stream bound; the v_dot2 GEMV
// reads each byte once with register decoding and beats the WMMA tile across
// M=1..8 (1.10-3.92x on Gemma-4-31B shapes). Past M=8 the WMMA tile wins.
// mxfp4_dequant is followed by a hipBLASLt linear.
Kernel choose(CT x, CT w_q, COT bias) {
  if (x.size(0) <= 8 && !bias.has_value() && x.is_contiguous() && x.stride(0) % 8 == 0 &&
      w_q.stride(0) % 16 == 0) {
    return Kernel::kGemv;
  }
  if (mxfp4_use_dequant(x.size(0), x.size(1))) return Kernel::kDequant;
  return Kernel::kWmma;
}

Tensor linear_mxfp4(CT x_2d, CT w_q, CT w_s, COT bias) {
  switch (choose(x_2d, w_q, bias)) {
    case Kernel::kGemv:
      return kGemv(x_2d, w_q, w_s);
    case Kernel::kDequant: {
      Tensor out = at::linear(x_2d, kDequant(w_q, w_s));
      return bias.has_value() ? out + *bias : out;
    }
    case Kernel::kWmma:
      break;
  }
  return kWmma(w_q, x_2d.contiguous(), w_s, bias);
}

// Meta: [M, N] in the activation's dtype, M kept symbolic.
Tensor linear_mxfp4_meta(CT x_2d, CT w_q, CT, COT) {
  return meta::new_empty(x_2d, {x_2d.sym_size(0), w_q.sym_size(0)});
}

// No kernel here takes a config argument: cfg is always 0.
std::tuple<std::string, int64_t> linear_mxfp4_choose(CT x_2d, CT w_q, CT, COT bias) {
  return {name_of(choose(x_2d, w_q, bias)), 0};
}

// strix._C: use_dequant and its constants, the compatibility aliases of
// strix_vllm.mxfp4 (linear.py and bench/arch/linear.py import use_dequant).
void add_py(pybind11::module_& m) {
  m.def("mxfp4_use_dequant", &strix::mxfp4_use_dequant, pybind11::arg("m"), pybind11::arg("k"));
  m.attr("MXFP4_DEQUANT_MIN_M") = kDequantMinM;
  m.attr("MXFP4_DEQUANT_MAX_K") = kDequantMaxK;
  m.attr("MXFP4_DEQUANT_LONG_K_MAX_M") = kDequantLongKMaxM;
}

}  // namespace
}  // namespace strix::mxfp4

STRIX_PY_REGISTER(strix::mxfp4::add_py);

TORCH_LIBRARY_FRAGMENT(strix, m) {
  // The MXFP4 linear of StrixMxfp4LinearKernel.apply_weights: x [M, K] bf16
  // against packed e2m1 weights u8 [N, K/2] and e8m0 scales u8 [N, K/32],
  // read in place. Returns [M, N].
  m.def("linear_mxfp4(Tensor x, Tensor w_q, Tensor w_s, Tensor? bias) -> Tensor");
  // Which kernel linear_mxfp4 runs (mxfp4_gemv, mxfp4_dequant followed by a
  // hipBLASLt linear, or mxfp4_wmma_gemm) and its config (always 0). Meta
  // tensors are enough; nothing runs.
  m.def("linear_mxfp4_choose(Tensor x, Tensor w_q, Tensor w_s, Tensor? bias) -> (str, int)");
}

TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  m.impl("linear_mxfp4", &strix::mxfp4::linear_mxfp4);
  m.impl("linear_mxfp4_choose", &strix::mxfp4::linear_mxfp4_choose);
}

// FakeTensor / Inductor: the output with the token dimension left symbolic.
TORCH_LIBRARY_IMPL(strix, Meta, m) {
  m.impl("linear_mxfp4", &strix::mxfp4::linear_mxfp4_meta);
}
