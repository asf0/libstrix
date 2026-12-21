// SPDX-License-Identifier: GPL-3.0-only
// strix::npu_chain_epilogue_fused, the GPU kernel (contract:
// csrc/dispatch/npu_epilogue.h): a bank's chain epilogues, every destination
// and every K chunk, as one launch, bit for bit the npu_chain_epilogue_ptr
// calls it replaces (chain_epilogue.hip):
//   per element, epi_k = ((float(C16_k) * 2^shift_k) * a_k[r]) * b_k[c_col + j]
//   in fp32, left to right, each product rounded (the empty asm keeps the
//   build's -ffp-contract=fast from fusing the last product into the add);
//   bits = bf16_rne(epi_0)   (accumulate: bf16_rne(float(out) + epi_0))
//   bits = bf16_rne(float(bits) + epi_k) for the further chunks k
// with chain_epilogue.hip's f32 -> bf16 rounding (NaN -> (bits >> 16) | 0x40).
// The unfused path stores half 0's bf16 and reads it back for half 1's add;
// here it stays in a register: the same bits, one launch instead of
// (destinations x chunks), and no read-modify-write of the destination.
//
// One thread per 8 consecutive columns of one row of one tile, flattened over
// all tiles (a tile's first group index is its `start`); 16-byte loads of
// C16 / b_scale and stores of bf16 where the tile's addresses allow (decided
// per tile and source on the host, uniform within a tile), scalar otherwise
// and for a row's last partial group. Descriptors go by value in the kernel
// arguments (no copy to the device, graph-safe).
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <torch/all.h>
#include <torch/library.h>

#include <cmath>

#include "../dispatch/npu_epilogue.h"
#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kThreads = 256;
using npu_epi::kMaxPerTile;
using npu_epi::kMaxSources;
using npu_epi::kMaxTiles;

// chain_epilogue.hip's two helpers, unchanged.
__device__ __forceinline__ uint32_t f32_to_bf16_bits(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return ((u >> 16) | 0x40u) & 0xffffu;
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float epilogue_f32(int c16, float up, float a, float b) {
  float v = static_cast<float>(c16) * up;  // exact
  v = v * a;
  v = v * b;
  asm volatile("" : "+v"(v));
  return v;
}

struct FSrc {
  const int16_t* c;  // C arena (column 0)
  const float* a;
  const float* b;    // b_scale (column 0)
  int64_t pitch;
  float up;          // 2^shift
};

struct FTile {
  uint16_t* out;
  int64_t ldo;
  uint32_t rows, n, gpr, start;  // gpr: 8-column groups per row; start: first group index
  int32_t c_col, count, accumulate, vout;
  int32_t src[kMaxPerTile];
  int32_t vin[kMaxPerTile];      // 16-byte loads of that source's C16 and b_scale
};

struct FArgs {
  FSrc s[kMaxSources];
  FTile t[kMaxTiles];
  int32_t ntiles;
  uint32_t total;
};

__device__ __forceinline__ void load8(const FSrc& s, const int16_t* cp, const float* bp, bool vec, int cv[8],
                                      float bv[8]) {
  if (vec) {
    const uint4 w = *reinterpret_cast<const uint4*>(cp);
    const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      cv[2 * i] = int(int16_t(ws[i] & 0xffffu));
      cv[2 * i + 1] = int(int16_t(ws[i] >> 16));
    }
    const float4 b0 = *reinterpret_cast<const float4*>(bp);
    const float4 b1 = *reinterpret_cast<const float4*>(bp + 4);
    bv[0] = b0.x, bv[1] = b0.y, bv[2] = b0.z, bv[3] = b0.w;
    bv[4] = b1.x, bv[5] = b1.y, bv[6] = b1.z, bv[7] = b1.w;
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      cv[i] = cp[i];
      bv[i] = bp[i];
    }
  }
}

__device__ __forceinline__ uint32_t apply_clamped_relu2_bf16(uint32_t bits, float s, float inv_s) {
  const float v = __uint_as_float(bits << 16);
  if (v <= 0.0f) return 0u;
  const float e = __builtin_amdgcn_exp2f((v * inv_s) * -2.8853900817779268f);
  const float c = s * ((1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e));
  return f32_to_bf16_bits(c * c);
}

template <bool kClampedRelu2>
__global__ __launch_bounds__(kThreads) void chain_epilogue_fused_kernel(const FArgs args, float clamp_s,
                                                                        float inv_clamp_s) {
  const uint32_t idx = blockIdx.x * kThreads + threadIdx.x;
  if (idx >= args.total) return;
  int ti = 0;
  for (int i = 1; i < args.ntiles; ++i)
    if (idx >= args.t[i].start) ti = i;
  const FTile& t = args.t[ti];
  const uint32_t local = idx - t.start;
  const uint32_t row = local / t.gpr;
  const uint32_t col0 = (local - row * t.gpr) * 8;
  const uint32_t cnt = min(8u, t.n - col0);
  uint16_t* op = t.out + int64_t(row) * t.ldo + col0;

  if (cnt == 8) {
    uint32_t bits[8];
    for (int k = 0; k < t.count; ++k) {
      const FSrc& s = args.s[t.src[k]];
      const int64_t cc = int64_t(t.c_col) + col0;
      int cv[8];
      float bv[8];
      load8(s, s.c + int64_t(row) * s.pitch + cc, s.b + cc, t.vin[k] != 0, cv, bv);
      const float a = s.a[row];
      float y[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] = epilogue_f32(cv[i], s.up, a, bv[i]);
      if (k > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = __uint_as_float(bits[i] << 16) + y[i];
      } else if (t.accumulate) {
        uint32_t d[4];
        if (t.vout) {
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
#pragma unroll
      for (int i = 0; i < 8; ++i) bits[i] = f32_to_bf16_bits(y[i]);
    }
    if constexpr (kClampedRelu2) {
#pragma unroll
      for (int i = 0; i < 8; ++i) bits[i] = apply_clamped_relu2_bf16(bits[i], clamp_s, inv_clamp_s);
    }
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = bits[2 * i] | (bits[2 * i + 1] << 16);
    if (t.vout) {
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
    uint32_t bits = 0;
    for (int k = 0; k < t.count; ++k) {
      const FSrc& s = args.s[t.src[k]];
      const int64_t cc = int64_t(t.c_col) + col0 + i;
      float y = epilogue_f32(s.c[int64_t(row) * s.pitch + cc], s.up, s.a[row], s.b[cc]);
      if (k > 0)
        y = __uint_as_float(bits << 16) + y;
      else if (t.accumulate)
        y = __uint_as_float(uint32_t(op[i]) << 16) + y;
      bits = f32_to_bf16_bits(y);
    }
    if constexpr (kClampedRelu2) bits = apply_clamped_relu2_bf16(bits, clamp_s, inv_clamp_s);
    op[i] = uint16_t(bits);
  }
}

bool aligned16(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

void npu_chain_epilogue_fused(at::IntArrayRef c_ptrs, at::IntArrayRef c_lens, at::IntArrayRef pitches,
                              at::IntArrayRef shifts, at::TensorList a_scales, at::TensorList b_scales,
                              at::TensorList outs, at::IntArrayRef tiles, double clamp_scale) {
  TORCH_CHECK(clamp_scale >= 0.0 && std::isfinite(clamp_scale),
              "npu_chain_epilogue_fused: clamp_scale must be finite and >= 0");
  const npu_epi::Plan p = npu_epi::plan(c_ptrs, c_lens, pitches, shifts, a_scales, b_scales, outs, tiles,
                                        "npu_chain_epilogue_fused");
  TORCH_CHECK(p.device.is_cuda(), "npu_chain_epilogue_fused: CUDA kernel with tensors on ", p.device);
  FArgs args{};
  for (size_t s = 0; s < p.src.size(); ++s)
    args.s[s] = {p.src[s].c, p.src[s].a, p.src[s].b, p.src[s].pitch,
                 std::ldexp(1.0f, static_cast<int>(p.src[s].shift))};  // 2^shift, exact
  int64_t total = 0;
  int32_t nt = 0;
  for (const npu_epi::Tile& t : p.tiles) {
    if (t.rows == 0 || t.n == 0) continue;
    FTile& f = args.t[nt++];
    const int64_t gpr = (t.n + 7) / 8;
    f.out = t.out;
    f.ldo = t.ldo;
    f.rows = static_cast<uint32_t>(t.rows);
    f.n = static_cast<uint32_t>(t.n);
    f.gpr = static_cast<uint32_t>(gpr);
    f.start = static_cast<uint32_t>(total);
    f.c_col = static_cast<int32_t>(t.c_col);
    f.count = static_cast<int32_t>(t.count);
    f.accumulate = t.accumulate;
    f.vout = aligned16(t.out) && (t.rows == 1 || t.ldo % 8 == 0);
    for (int64_t k = 0; k < t.count; ++k) {
      const npu_epi::Source& s = p.src[static_cast<size_t>(t.first + k)];
      f.src[k] = static_cast<int32_t>(t.first + k);
      f.vin[k] = aligned16(s.c + t.c_col) && s.pitch % 8 == 0 && aligned16(s.b + t.c_col);
    }
    total += t.rows * gpr;
    TORCH_CHECK(total < (int64_t{1} << 31), "npu_chain_epilogue_fused: rows x columns too large");
  }
  if (total == 0) return;
  const c10::DeviceGuard device_guard(p.device);
  args.ntiles = nt;
  args.total = static_cast<uint32_t>(total);
  const dim3 grid(static_cast<unsigned>((total + kThreads - 1) / kThreads));
  if (clamp_scale > 0.0) {
    const float clamp_s = static_cast<float>(clamp_scale);
    chain_epilogue_fused_kernel<true>
        <<<grid, kThreads, 0, at::hip::getCurrentHIPStream()>>>(args, clamp_s, 1.0f / clamp_s);
  } else {
    chain_epilogue_fused_kernel<false><<<grid, kThreads, 0, at::hip::getCurrentHIPStream()>>>(args, 0.0f, 0.0f);
  }
}

}  // namespace
}  // namespace strix

TORCH_LIBRARY_IMPL(strix, CUDA, m) { m.impl("npu_chain_epilogue_fused", &strix::npu_chain_epilogue_fused); }
