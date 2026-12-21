// SPDX-License-Identifier: GPL-3.0-only
// strix::npu_chain_epilogue_fused (npu_epilogue.h): the schema, its CPU
// reference (the C++ fake's arenas live in host memory, so the CPU tests run
// the fused path end to end), its Meta kernel, and the helpers NpuGroup and
// NpuRaon call. The GPU kernel is csrc/npu_gpu/chain_epilogue_fused.hip
// (full build only); without it a class keeps the unfused epilogues.
//
// STRIX_DISABLE=npu_epilogue_fused keeps the unfused epilogues everywhere.
#include "dispatch/npu_epilogue.h"

#include <ATen/ATen.h>
#include <c10/core/DispatchKey.h>
#include <c10/util/BFloat16.h>
#include <pybind11/pybind11.h>
#include <torch/library.h>

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "dispatch/common.h"
#include "dispatch/npu_runtime.h"
#include "dispatch/pymodule.h"

namespace strix::npu_epi {
namespace {

using FusedFn = void(at::IntArrayRef, at::IntArrayRef, at::IntArrayRef, at::IntArrayRef, at::TensorList,
                     at::TensorList, at::TensorList, at::IntArrayRef, double);
const OpHandle<FusedFn> kFused{"strix::npu_chain_epilogue_fused"};

// The value through memory, so no FMA can join the product before it with
// the add after it (the HIP kernel's empty asm, the C++ way).
float opaque(float v) {
  volatile float t = v;
  return t;
}

float bf16_float(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof f);
  return f;
}

// torch's float -> bf16 (round to nearest even, NaN -> 0x7fc0): what the
// fake's unfused epilogue (fakelib.chain_ops, Tensor.copy_) does on the CPU.
uint16_t to_bf16(float f) { return c10::BFloat16(f).x; }

void fused_cpu(at::IntArrayRef c_ptrs, at::IntArrayRef c_lens, at::IntArrayRef pitches, at::IntArrayRef shifts,
               at::TensorList a_scales, at::TensorList b_scales, at::TensorList outs, at::IntArrayRef tiles,
               double clamp_scale) {
  TORCH_CHECK(clamp_scale >= 0.0 && std::isfinite(clamp_scale),
              "npu_chain_epilogue_fused: clamp_scale must be finite and >= 0");
  const Plan p = plan(c_ptrs, c_lens, pitches, shifts, a_scales, b_scales, outs, tiles, "npu_chain_epilogue_fused");
  TORCH_CHECK(p.device.is_cpu(), "npu_chain_epilogue_fused: CPU kernel with tensors on ", p.device);
  for (const Tile& t : p.tiles)
    for (int64_t r = 0; r < t.rows; ++r)
      for (int64_t j = 0; j < t.n; ++j) {
        uint16_t* o = t.out + r * t.ldo + j;
        uint16_t bits = 0;
        for (int64_t k = 0; k < t.count; ++k) {
          const Source& s = p.src[static_cast<size_t>(t.first + k)];
          const float up = std::ldexp(1.0f, static_cast<int>(s.shift));
          float v = static_cast<float>(s.c[r * s.pitch + t.c_col + j]) * up;
          v = v * s.a[r];
          v = opaque(v * s.b[t.c_col + j]);
          float y = v;
          if (k > 0)
            y = bf16_float(bits) + v;
          else if (t.accumulate)
            y = bf16_float(*o) + v;
          bits = to_bf16(y);
        }
        if (clamp_scale > 0.0) {
          const float v = bf16_float(bits);
          if (v <= 0.0f) {
            bits = 0;
          } else {
            const float s = static_cast<float>(clamp_scale);
            const float c = s * std::tanh(v / s);
            bits = to_bf16(c * c);
          }
        }
        *o = bits;
      }
}

void fused_meta(at::IntArrayRef, at::IntArrayRef, at::IntArrayRef, at::IntArrayRef, at::TensorList, at::TensorList,
                at::TensorList, at::IntArrayRef, double) {}

}  // namespace

bool fused_ok(const at::Device& device) {
  const auto op = c10::Dispatcher::singleton().findSchema({"strix::npu_chain_epilogue_fused", ""});
  if (!op) return false;
  const c10::DispatchKey key = device.is_cuda() ? c10::DispatchKey::CUDA : c10::DispatchKey::CPU;
  return op->hasKernelForDispatchKey(key);
}

void fused_epilogue(const std::vector<npu_api::EpiSource>& srcs, const std::vector<at::Tensor>& outs,
                    const std::vector<int64_t>& tiles) {
  std::vector<int64_t> ptrs, lens, pitches, shifts;
  std::vector<at::Tensor> as, bs;
  for (const auto& s : srcs) {
    ptrs.push_back(s.c_ptr);
    lens.push_back(s.c_len);
    pitches.push_back(s.pitch);
    shifts.push_back(s.shift);
    as.push_back(s.a_scale);
    bs.push_back(s.b_scale);
  }
  kFused(ptrs, lens, pitches, shifts, as, bs, outs, tiles, 0.0);
}

namespace {

void add_npu_epilogue(pybind11::module_& m) {
  // Whether this build has the fused epilogue for a device ("cuda" / "cpu").
  m.def("npu_epilogue_fused_ok", [](const std::string& dev) { return fused_ok(at::Device(dev)); },
        pybind11::arg("device") = "cuda");
}

}  // namespace
}  // namespace strix::npu_epi

STRIX_PY_REGISTER(strix::npu_epi::add_npu_epilogue);

TORCH_LIBRARY_FRAGMENT(strix, m) {
  m.def(
      "npu_chain_epilogue_fused(int[] c_ptrs, int[] c_lens, int[] pitches, int[] shifts, "
      "Tensor[] a_scales, Tensor[] b_scales, Tensor(a!)[] outs, int[] tiles, float clamp_scale=0.0) -> ()");
}

TORCH_LIBRARY_IMPL(strix, CPU, m) { m.impl("npu_chain_epilogue_fused", &strix::npu_epi::fused_cpu); }

TORCH_LIBRARY_IMPL(strix, Meta, m) { m.impl("npu_chain_epilogue_fused", &strix::npu_epi::fused_meta); }
