// SPDX-License-Identifier: GPL-3.0-only
// The consumer of a chain NPU program's C arena (csrc/npu/c_api.cpp, "Chain
// programs"): int16 C16 [rows][pitch] -> bf16, bit for bit as
// strix_npu_ref_epilogue:
//   y[r][n] = bf16_rne(((float(C16[r][c_col + n]) * 2^shift) * a_scale[r]) * b_scale[c_col + n])
// fp32, left to right, each product rounded to nearest even (no contraction, no
// reassociation, fp32 denormals kept: the kernels build with
// float_denorm_mode_32 3), then the same fp32 -> bf16 rounding as pack.h's
// f32_to_bf16_rne: NaN -> (bits >> 16) | 0x40, overflow -> Inf.
// float(C16) * 2^shift is exact (|C16| <= 2^15, shift <= 31). A NaN a_scale
// (a poisoned row, chain_pack_a.hip) makes the row NaN. NaN payloads are the
// hardware's: a NaN created here (Inf * 0) can differ from the CPU's in sign
// and payload, never in being NaN.
//
// The result goes to out[row_off + r][col_off + n] of an existing bf16 tensor
// (any row stride), so a projection is written straight into the tensor the
// model hook assembles. `accumulate` adds it instead:
//   out = bf16_rne(float(out) + y_f32)      (one fp32 add, one rounding)
// for projections computed as several K chunks (Qwen3.8-27B's two halves).
//
// One thread per 8 consecutive columns of one row, flattened over (row, group)
// so every lane has work; 16-byte loads of C16 and stores of bf16 when the
// addresses allow, scalar otherwise and for the last partial group of a row.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cmath>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ uint32_t f32_to_bf16_bits(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return ((u >> 16) | 0x40u) & 0xffffu;
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

// The fp32 value before the bf16 rounding. The empty asm makes the result
// opaque, so the accumulate add stays a separately rounded add: the build's
// -ffp-contract=fast fuses (v * b) + out into an FMA otherwise (a file-scope
// `#pragma clang fp contract(off)` did not stop it).
__device__ __forceinline__ float epilogue_f32(int c16, float up, float a, float b) {
  float v = static_cast<float>(c16) * up;  // exact
  v = v * a;
  v = v * b;
  asm volatile("" : "+v"(v));
  return v;
}

template <bool kVecIn, bool kVecOut, bool kAcc>
__global__ __launch_bounds__(kThreads) void chain_epilogue_kernel(
    const int16_t* __restrict__ c, int64_t pitch, const float* __restrict__ a_scale,
    const float* __restrict__ b_scale, uint16_t* __restrict__ out, int64_t ldo, uint32_t n,
    uint32_t groups_per_row, uint32_t total, float up) {
  const uint32_t idx = blockIdx.x * kThreads + threadIdx.x;
  if (idx >= total) return;
  const uint32_t row = idx / groups_per_row;
  const uint32_t col0 = (idx - row * groups_per_row) * 8;
  const uint32_t cnt = min(8u, n - col0);
  const float a = a_scale[row];
  const int16_t* cp = c + int64_t(row) * pitch + col0;
  uint16_t* op = out + int64_t(row) * ldo + col0;

  if (cnt == 8) {
    int cv[8];
    float bv[8];
    if constexpr (kVecIn) {
      const uint4 w = *reinterpret_cast<const uint4*>(cp);
      const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        cv[2 * i] = int(int16_t(ws[i] & 0xffffu));
        cv[2 * i + 1] = int(int16_t(ws[i] >> 16));
      }
      const float4 b0 = *reinterpret_cast<const float4*>(b_scale + col0);
      const float4 b1 = *reinterpret_cast<const float4*>(b_scale + col0 + 4);
      bv[0] = b0.x, bv[1] = b0.y, bv[2] = b0.z, bv[3] = b0.w;
      bv[4] = b1.x, bv[5] = b1.y, bv[6] = b1.z, bv[7] = b1.w;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        cv[i] = cp[i];
        bv[i] = b_scale[col0 + i];
      }
    }
    float y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = epilogue_f32(cv[i], up, a, bv[i]);
    if constexpr (kAcc) {
      uint32_t d[4];
      if constexpr (kVecOut) {
        const uint4 dv = *reinterpret_cast<const uint4*>(op);
        d[0] = dv.x, d[1] = dv.y, d[2] = dv.z, d[3] = dv.w;
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = uint32_t(op[2 * i]) | (uint32_t(op[2 * i + 1]) << 16);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        y[2 * i] = bf16_lo(d[i]) + y[2 * i];
        y[2 * i + 1] = bf16_hi(d[i]) + y[2 * i + 1];
      }
    }
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = f32_to_bf16_bits(y[2 * i]) | (f32_to_bf16_bits(y[2 * i + 1]) << 16);
    if constexpr (kVecOut) {
      *reinterpret_cast<uint4*>(op) = make_uint4(o[0], o[1], o[2], o[3]);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        op[2 * i] = uint16_t(o[i] & 0xffffu);
        op[2 * i + 1] = uint16_t(o[i] >> 16);
      }
    }
    return;
  }
  for (uint32_t i = 0; i < cnt; ++i) {
    float y = epilogue_f32(cp[i], up, a, b_scale[col0 + i]);
    if constexpr (kAcc) y = __uint_as_float(uint32_t(op[i]) << 16) + y;
    op[i] = uint16_t(f32_to_bf16_bits(y));
  }
}

template <bool kVecIn, bool kVecOut>
void launch_acc(bool acc, dim3 grid, hipStream_t stream, const int16_t* c, int64_t pitch, const float* a,
                const float* b, uint16_t* out, int64_t ldo, uint32_t n, uint32_t gpr, uint32_t total,
                float up) {
  if (acc)
    chain_epilogue_kernel<kVecIn, kVecOut, true>
        <<<grid, kThreads, 0, stream>>>(c, pitch, a, b, out, ldo, n, gpr, total, up);
  else
    chain_epilogue_kernel<kVecIn, kVecOut, false>
        <<<grid, kThreads, 0, stream>>>(c, pitch, a, b, out, ldo, n, gpr, total, up);
}

bool aligned16(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

void launch_epilogue(const int16_t* c16, int64_t c_len, int64_t pitch, int64_t shift,
                     const torch::Tensor& a_scale, const torch::Tensor& b_scale, torch::Tensor& out,
                     int64_t rows, int64_t n, int64_t c_col, int64_t row_off, int64_t col_off,
                     bool accumulate, const char* who) {
  TORCH_CHECK(shift >= 0 && shift <= 31, who, ": shift ", shift, " outside 0..31");
  TORCH_CHECK(pitch > 0 && rows >= 0 && rows <= 65536 && n >= 0 && c_col >= 0 && c_col + n <= pitch, who,
              ": need 0 <= rows <= 65536 and 0 <= c_col, c_col + n <= pitch (rows ", rows, ", n ", n,
              ", c_col ", c_col, ", pitch ", pitch, ")");
  TORCH_CHECK(a_scale.is_cuda() && a_scale.scalar_type() == at::kFloat && a_scale.is_contiguous() &&
                  a_scale.numel() >= rows,
              who, ": a_scale must be a contiguous CUDA float32 tensor of >= rows entries");
  TORCH_CHECK(b_scale.is_cuda() && b_scale.scalar_type() == at::kFloat && b_scale.is_contiguous() &&
                  b_scale.numel() >= c_col + n,
              who, ": b_scale must be a contiguous CUDA float32 tensor of >= c_col + n entries");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.stride(1) == 1,
              who, ": out must be a CUDA bf16 2-D tensor with unit column stride");
  TORCH_CHECK(row_off >= 0 && col_off >= 0 && row_off + rows <= out.size(0) && col_off + n <= out.size(1), who,
              ": out[", row_off, ":", row_off + rows, ", ", col_off, ":", col_off + n, "] outside out ",
              out.sizes());
  if (rows == 0 || n == 0) return;
  TORCH_CHECK(c16 != nullptr && c_len >= ((rows - 1) * pitch + c_col + n) * 2, who, ": C arena of ", c_len,
              " bytes is smaller than rows x pitch int16");
  const int16_t* c = c16 + c_col;
  const float* b = b_scale.data_ptr<float>() + c_col;
  uint16_t* o = reinterpret_cast<uint16_t*>(out.data_ptr()) + row_off * out.stride(0) + col_off;
  const int64_t ldo = out.stride(0);
  const bool vin = aligned16(c) && pitch % 8 == 0 && aligned16(b);
  const bool vout = aligned16(o) && (rows == 1 || ldo % 8 == 0);
  const int64_t gpr = (n + 7) / 8, total = rows * gpr;
  TORCH_CHECK(total < (int64_t{1} << 31), who, ": rows x columns too large");
  const dim3 grid(static_cast<unsigned>((total + kThreads - 1) / kThreads));
  const float up = std::ldexp(1.0f, static_cast<int>(shift));  // 2^shift, exact
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  const float* a = a_scale.data_ptr<float>();
  const auto un = static_cast<uint32_t>(n), ugpr = static_cast<uint32_t>(gpr), utot = static_cast<uint32_t>(total);
  if (vin && vout)
    launch_acc<true, true>(accumulate, grid, stream, c, pitch, a, b, o, ldo, un, ugpr, utot, up);
  else if (vin)
    launch_acc<true, false>(accumulate, grid, stream, c, pitch, a, b, o, ldo, un, ugpr, utot, up);
  else if (vout)
    launch_acc<false, true>(accumulate, grid, stream, c, pitch, a, b, o, ldo, un, ugpr, utot, up);
  else
    launch_acc<false, false>(accumulate, grid, stream, c, pitch, a, b, o, ldo, un, ugpr, utot, up);
}

}  // namespace

// c16: the C arena as a CUDA int16 tensor (row-major [*, pitch], contiguous).
void npu_chain_epilogue(const torch::Tensor& c16, int64_t pitch, int64_t shift, const torch::Tensor& a_scale,
                        const torch::Tensor& b_scale, torch::Tensor& out, int64_t rows, int64_t n,
                        int64_t c_col, int64_t row_off, int64_t col_off, bool accumulate) {
  TORCH_CHECK(c16.is_cuda() && c16.scalar_type() == at::kShort && c16.is_contiguous(),
              "npu_chain_epilogue: c16 must be a contiguous CUDA int16 tensor");
  launch_epilogue(c16.data_ptr<int16_t>(), c16.numel() * 2, pitch, shift, a_scale, b_scale, out, rows, n, c_col,
                  row_off, col_off, accumulate, "npu_chain_epilogue");
}

// The same from a raw device address (the NPU's host-registered C arena, as
// strix_npu_arena returns it) of `c_len` bytes.
void npu_chain_epilogue_ptr(int64_t c_ptr, int64_t c_len, int64_t pitch, int64_t shift,
                            const torch::Tensor& a_scale, const torch::Tensor& b_scale, torch::Tensor& out,
                            int64_t rows, int64_t n, int64_t c_col, int64_t row_off, int64_t col_off,
                            bool accumulate) {
  TORCH_CHECK(c_ptr % 2 == 0, "npu_chain_epilogue_ptr: C arena address must be 2-byte aligned");
  launch_epilogue(reinterpret_cast<const int16_t*>(static_cast<uintptr_t>(c_ptr)), c_len, pitch, shift, a_scale,
                  b_scale, out, rows, n, c_col, row_off, col_off, accumulate, "npu_chain_epilogue_ptr");
}

}  // namespace strix
