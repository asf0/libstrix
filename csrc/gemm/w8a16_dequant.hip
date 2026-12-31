// SPDX-License-Identifier: GPL-3.0-only
// W8A16 dequantization: uint8b128 [N, K] (excess-128 bytes, rows may be padded
// to avoid 1 KiB bank-conflict cliffs) + symmetric bf16/fp16 group scales
// [N, K / group] or per-channel scales [N] -> contiguous bf16/fp16 [N, K].
// One thread decodes one 16-byte chunk (16 elements inside a single scale
// group) via 16-byte vectorized load and two 16-byte vectorized stores.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kChunk = 16;  // bytes (and output elements) per thread

__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  const half2 h = __halves2half2(__float2half(lo), __float2half(hi));
  return __builtin_bit_cast(uint32_t, h);
}

template <bool BF16, bool CHANNEL>
__global__ __launch_bounds__(256) void w8a16_dequant_kernel(
    uint16_t* __restrict__ out, const uint8_t* __restrict__ w,
    const uint16_t* __restrict__ scales, int64_t N, int64_t K, int group,
    int64_t ldw, int64_t lds_n) {
  const int64_t ch = int64_t(blockIdx.x) * 256 + threadIdx.x;
  const int64_t per_row = K / kChunk;
  if (ch >= N * per_row) return;
  const int64_t r = ch / per_row;
  const int64_t c = ch % per_row;
  const uint4 v = *reinterpret_cast<const uint4*>(w + r * ldw + c * kChunk);
  const uint16_t raw_s =
      CHANNEL ? scales[r] : scales[r * lds_n + (c * kChunk) / group];
  const float s = BF16 ? __uint_as_float(uint32_t(raw_s) << 16)
                       : __half2float(__builtin_bit_cast(__half, raw_s));

  const uint32_t words[4] = {v.x ^ 0x80808080u, v.y ^ 0x80808080u,
                             v.z ^ 0x80808080u, v.w ^ 0x80808080u};
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t wd = words[i];
    const float f0 = float(static_cast<int8_t>(wd & 0xFFu)) * s;
    const float f1 = float(static_cast<int8_t>((wd >> 8) & 0xFFu)) * s;
    const float f2 = float(static_cast<int8_t>((wd >> 16) & 0xFFu)) * s;
    const float f3 = float(static_cast<int8_t>((wd >> 24) & 0xFFu)) * s;
    if constexpr (BF16) {
      o[2 * i] = pack_bf16x2(f0, f1);
      o[2 * i + 1] = pack_bf16x2(f2, f3);
    } else {
      o[2 * i] = pack_f16x2(f0, f1);
      o[2 * i + 1] = pack_f16x2(f2, f3);
    }
  }
  uint4* dst = reinterpret_cast<uint4*>(out + r * K + c * kChunk);
  dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
  dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

}  // namespace

// w: uint8 [N, K] (uint8b128 excess-128 layout, 16-byte aligned rows, may be
// padded past K); scales: bf16 or fp16 [N, K / group] (or [N] / [N, 1] when
// group_size == 0). Returns contiguous [N, K] in scales.scalar_type().
torch::Tensor w8a16_dequant(const torch::Tensor& w, const torch::Tensor& scales,
                            int64_t group_size) {
  TORCH_CHECK(w.scalar_type() == at::kByte && w.dim() == 2 && w.stride(1) == 1 &&
                  w.stride(0) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "w must be uint8 [N, K] with 16-byte aligned rows");
  const int64_t n = w.size(0), k = w.size(1);
  TORCH_CHECK(k % kChunk == 0, "K must be a multiple of ", kChunk);
  const auto dt = scales.scalar_type();
  TORCH_CHECK(dt == at::kBFloat16 || dt == at::kHalf,
              "scales must be bfloat16 or float16");
  const bool channel = group_size == 0;
  int64_t lds_n = 0;
  if (channel) {
    const bool ok_1d = scales.dim() == 1 && scales.size(0) == n && scales.stride(0) == 1;
    const bool ok_2d =
        scales.dim() == 2 && scales.size(0) == n && scales.size(1) == 1 && scales.stride(0) == 1;
    TORCH_CHECK(ok_1d || ok_2d, "per-channel scales must be contiguous [N] or [N, 1]");
  } else {
    TORCH_CHECK(group_size > 0 && group_size % kChunk == 0 && k % group_size == 0,
                "group_size must be 0 or a positive multiple of 16 dividing K");
    TORCH_CHECK(scales.dim() == 2 && scales.size(0) == n &&
                    scales.size(1) == k / group_size && scales.stride(1) == 1,
                "scales must be [N, K / group_size] contiguous along dim 1");
    lds_n = scales.stride(0);
  }
  auto out = torch::empty({n, k}, w.options().dtype(dt));
  const int64_t chunks = n * (k / kChunk);
  if (chunks == 0) return out;
  const dim3 grid(unsigned((chunks + 255) / 256));
  auto stream = at::hip::getCurrentHIPStream();
  auto* out_p = reinterpret_cast<uint16_t*>(out.data_ptr());
  const auto* w_p = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const auto* s_p = reinterpret_cast<const uint16_t*>(scales.data_ptr());
  if (dt == at::kBFloat16) {
    if (channel)
      w8a16_dequant_kernel<true, true>
          <<<grid, 256, 0, stream>>>(out_p, w_p, s_p, n, k, 0, w.stride(0), 0);
    else
      w8a16_dequant_kernel<true, false><<<grid, 256, 0, stream>>>(
          out_p, w_p, s_p, n, k, int(group_size), w.stride(0), lds_n);
  } else {
    if (channel)
      w8a16_dequant_kernel<false, true>
          <<<grid, 256, 0, stream>>>(out_p, w_p, s_p, n, k, 0, w.stride(0), 0);
    else
      w8a16_dequant_kernel<false, false><<<grid, 256, 0, stream>>>(
          out_p, w_p, s_p, n, k, int(group_size), w.stride(0), lds_n);
  }
  return out;
}

}  // namespace strix
