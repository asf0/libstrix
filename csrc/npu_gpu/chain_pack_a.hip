// SPDX-License-Identifier: GPL-3.0-only
// The GPU producer of a chain NPU program's A argument (csrc/npu/c_api.cpp,
// "Chain programs"): bf16 activations x [rows, K] (K a multiple of 64, e.g.
// 2048 or 2560) -> one fp32 scale per row and int8 codes, scattered straight
// into the NPU's A arena.
//
// Scale rule (per row r over its K values; the epilogue takes the scale as an
// fp32 value):
//   amax        = max_k |x[r][k]|                    (exact, a bf16 value)
//   a_scale[r]  = amax / 127                         (fp32, correctly rounded)
//   code[r][k]  = clamp(rint(x[r][k] / a_scale[r]), -127, 127)
//                 (fp32 division, correctly rounded; rint = half to even)
//   amax == 0   -> a_scale[r] = 0 and every code 0 (y = 0 in the epilogue)
//   any NaN/Inf -> a_scale[r] = NaN (0x7fc00000) and every code 0: the
//                  epilogue turns the whole row into NaN, as a bf16 GEMM would
//                  turn it into Inf/NaN, instead of silently finite values.
// Rows from `rows` (the live rows) up to the padded rows get zero codes and no
// a_scale entry.
//
// Layout. Element (r, k) lands at
//   ((2 * band + ch) * steps + n) * 3072 + (j * 16 + kb * 2 + h) * 16 + (r % 2) * 8 + k % 8
// with e = r / 16, band = (r / 8) % 2, i = r % 8 = 4h + 2ch + (r % 2), j = e % 12,
// gen = e / 12, o = 2 * (j * 40 / 24), c = k / 64, kb = (k % 64) / 8,
// n = gen * 40 + o + (c - o + 40) % 40: the c_api.cpp formula with
// p = j * 512 + kb * 64 + i * 8 + k % 8 and g = p / 16 = j * 32 + kb * 4 + 2h + ch.
// So one 16-byte output group is rows (r, r + 1) x 8 consecutive k of one
// row group, and the 16 groups (kb, h) of a (row group, band, ch, chunk) are
// 256 contiguous bytes. Every valid byte of the padded rows is written (zero
// codes for dead rows), so stale arena contents from an earlier, larger call
// never reach a result; bytes no element maps to are not touched.
//
// One 512-thread block per row group of 16 rows: it reads the group's 80 KB of
// x once (each thread keeps its 5 x 2 x 16 bytes in registers), reduces the 16
// row maxima through LDS, then writes 40 KB as 16-byte stores, each wave two
// runs of 256 contiguous bytes.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../npu/program.h"
#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kGroupRows = 16;          // rows of one row group (two bands of 8)
constexpr int kSlots = 12;              // row-group slots per step
constexpr int kStreamStepBytes = 3072;  // bytes of one step in one of the 4 streams
constexpr int kThreads = 512;
constexpr int kMaxKc = 64;              // K <= 4096 (8 waves x up to 8 chunks per wave)
static_assert(kGroupRows == static_cast<int>(npu::kChainRows));
static_assert(4 * kStreamStepBytes == static_cast<int>(npu::kChainAStepBytes));

// Abs bits of a bf16 (sign cleared). Their unsigned order is the magnitude
// order with Inf above every finite value and NaN above Inf.
__device__ __forceinline__ uint32_t absmax_bf16x8(uint4 v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  uint32_t m = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t a = w[i] & 0x7fff7fffu;
    m = max(m, max(a & 0xffffu, a >> 16));
  }
  return m;
}

// a_scale of a row from the abs bits of its largest element.
__device__ __forceinline__ float row_scale(uint32_t amax_bits) {
  if (amax_bits >= 0x7f80u) return __uint_as_float(0x7fc00000u);  // NaN / Inf in the row
  if (amax_bits == 0) return 0.f;
  return __fdiv_rn(__uint_as_float(amax_bits << 16), 127.f);
}

// 8 bf16 -> 8 int8 codes (k order, low byte first). `quant` false -> zeros.
// `fast` uses 1-step FMA refinement over `inv = 1/scale` (exhaustively
// verified 0 mismatches vs __fdiv_rn across all 139,328 normal bf16 pairs);
// subnormal rows where `1/scale` overflows fall back to __fdiv_rn.
__device__ __forceinline__ uint2 codes8(uint4 v, float scale, float inv,
                                        bool quant, bool fast) {
  if (!quant) return make_uint2(0u, 0u);
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  uint32_t out[2] = {0u, 0u};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t bits = (i & 1) ? (w[i / 2] & 0xffff0000u) : (w[i / 2] << 16);
    const float x = __uint_as_float(bits);
    float q;
    if (fast) {
      const float q0 = x * inv;
      const float rem = __builtin_fmaf(-q0, scale, x);
      q = rintf(__builtin_fmaf(rem, inv, q0));
    } else {
      q = rintf(__fdiv_rn(x, scale));
    }
    q = fminf(fmaxf(q, -127.f), 127.f);
    const uint32_t byte = static_cast<uint32_t>(static_cast<int>(q)) & 0xffu;
    out[i / 4] |= byte << (8 * (i % 4));
  }
  return make_uint2(out[0], out[1]);
}

template <bool kVecIn>
__device__ __forceinline__ uint4 load8(const uint16_t* p) {
  if constexpr (kVecIn) {
    return *reinterpret_cast<const uint4*>(p);
  } else {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = uint32_t(p[2 * i]) | (uint32_t(p[2 * i + 1]) << 16);
    return make_uint4(w[0], w[1], w[2], w[3]);
  }
}

template <bool kVecIn, int kKc>
__global__ __launch_bounds__(kThreads) void chain_pack_a_kernel(
    const uint16_t* __restrict__ x, int64_t ldx, int rows_live, uint8_t* __restrict__ arena,
    uint32_t steps, float* __restrict__ a_scale) {
  static_assert(kKc % 8 == 0 && kKc <= kMaxKc);
  constexpr int kPerThread = kKc / 8;
  __shared__ uint32_t s_amax[kGroupRows];
  const int t = threadIdx.x;
  const int e = blockIdx.x;  // row group
  // Thread -> (h, kb, ch, band, chunk base); its kPerThread chunks are cb + 8q.
  const int h = t & 1, kb = (t >> 1) & 7, ch = (t >> 4) & 1, band = (t >> 5) & 1, cb = t >> 6;
  const int lr = band * 8 + h * 4 + ch * 2;  // local row of the group's even row (i even)
  const int r0 = e * kGroupRows + lr;
  const bool live0 = r0 < rows_live, live1 = r0 + 1 < rows_live;

  uint4 v0[kPerThread], v1[kPerThread];
  const uint16_t* x0 = x + int64_t(r0) * ldx + kb * 8;
  const uint16_t* x1 = x0 + ldx;
#pragma unroll
  for (int q = 0; q < kPerThread; ++q) {
    const int k0 = (cb + 8 * q) * 64;
    v0[q] = live0 ? load8<kVecIn>(x0 + k0) : make_uint4(0u, 0u, 0u, 0u);
    v1[q] = live1 ? load8<kVecIn>(x1 + k0) : make_uint4(0u, 0u, 0u, 0u);
  }
  if (t < kGroupRows) s_amax[t] = 0u;

  uint32_t m0 = 0, m1 = 0;
#pragma unroll
  for (int q = 0; q < kPerThread; ++q) {
    m0 = max(m0, absmax_bf16x8(v0[q]));
    m1 = max(m1, absmax_bf16x8(v1[q]));
  }
  // The 8 lanes of a wave that share the row pair differ in kb (lane bits 1-3).
#pragma unroll
  for (int s = 2; s <= 8; s <<= 1) {
    m0 = max(m0, uint32_t(xor_shuffle_b32(int(m0), s)));
    m1 = max(m1, uint32_t(xor_shuffle_b32(int(m1), s)));
  }
  barrier();  // s_amax zeroed
  if (kb == 0) {
    atomicMax(&s_amax[lr], m0);
    atomicMax(&s_amax[lr + 1], m1);
  }
  barrier();
  const float s0 = row_scale(s_amax[lr]), s1 = row_scale(s_amax[lr + 1]);
  if (t < kGroupRows && e * kGroupRows + t < rows_live) a_scale[e * kGroupRows + t] = row_scale(s_amax[t]);
  // A row's codes are zero when it is dead, all zero, or poisoned (NaN scale).
  const bool q0 = s0 > 0.f, q1 = s1 > 0.f;
  const float inv0 = q0 ? __fdiv_rn(1.0f, s0) : 0.f;
  const float inv1 = q1 ? __fdiv_rn(1.0f, s1) : 0.f;
  const bool fast0 = q0 && isfinite(inv0);
  const bool fast1 = q1 && isfinite(inv1);

  const int j = e % kSlots, gen = e / kSlots;
  const int o = 2 * ((j * kKc) / 24);
  uint8_t* const base = arena + size_t(2 * band + ch) * steps * kStreamStepBytes +
                        size_t(j * 16 + kb * 2 + h) * 16;
#pragma unroll
  for (int q = 0; q < kPerThread; ++q) {
    const int c = cb + 8 * q;
    const uint32_t n = uint32_t(gen) * kKc + o + (c - o + kKc) % kKc;
    const uint2 a = codes8(v0[q], s0, inv0, q0, fast0),
                b = codes8(v1[q], s1, inv1, q1, fast1);
    *reinterpret_cast<uint4*>(base + size_t(n) * kStreamStepBytes) = make_uint4(a.x, a.y, b.x, b.y);
  }
}

template <bool kVecIn>
__global__ __launch_bounds__(kThreads) void chain_pack_a_generic_kernel(
    const uint16_t* __restrict__ x, int64_t ldx, int rows_live, int kc,
    uint8_t* __restrict__ arena, uint32_t steps, float* __restrict__ a_scale) {
  constexpr int kMaxPerThread = kMaxKc / 8;
  __shared__ uint32_t s_amax[kGroupRows];
  const int t = threadIdx.x;
  const int e = blockIdx.x;
  const int h = t & 1, kb = (t >> 1) & 7, ch = (t >> 4) & 1, band = (t >> 5) & 1, cb = t >> 6;
  const int lr = band * 8 + h * 4 + ch * 2;
  const int r0 = e * kGroupRows + lr;
  const bool live0 = r0 < rows_live, live1 = r0 + 1 < rows_live;

  uint4 v0[kMaxPerThread], v1[kMaxPerThread];
  const uint16_t* x0 = x + int64_t(r0) * ldx + kb * 8;
  const uint16_t* x1 = x0 + ldx;
  uint32_t m0 = 0, m1 = 0;
  for (int q = 0; q < kMaxPerThread; ++q) {
    const int c = cb + 8 * q;
    if (c >= kc) break;
    const int k0 = c * 64;
    v0[q] = live0 ? load8<kVecIn>(x0 + k0) : make_uint4(0u, 0u, 0u, 0u);
    v1[q] = live1 ? load8<kVecIn>(x1 + k0) : make_uint4(0u, 0u, 0u, 0u);
    m0 = max(m0, absmax_bf16x8(v0[q]));
    m1 = max(m1, absmax_bf16x8(v1[q]));
  }
  if (t < kGroupRows) s_amax[t] = 0u;

#pragma unroll
  for (int s = 2; s <= 8; s <<= 1) {
    m0 = max(m0, uint32_t(xor_shuffle_b32(int(m0), s)));
    m1 = max(m1, uint32_t(xor_shuffle_b32(int(m1), s)));
  }
  barrier();  // s_amax zeroed
  if (kb == 0) {
    atomicMax(&s_amax[lr], m0);
    atomicMax(&s_amax[lr + 1], m1);
  }
  barrier();
  const float s0 = row_scale(s_amax[lr]), s1 = row_scale(s_amax[lr + 1]);
  if (t < kGroupRows && e * kGroupRows + t < rows_live) a_scale[e * kGroupRows + t] = row_scale(s_amax[t]);
  const bool q0 = s0 > 0.f, q1 = s1 > 0.f;
  const float inv0 = q0 ? __fdiv_rn(1.0f, s0) : 0.f;
  const float inv1 = q1 ? __fdiv_rn(1.0f, s1) : 0.f;
  const bool fast0 = q0 && isfinite(inv0);
  const bool fast1 = q1 && isfinite(inv1);

  const int j = e % kSlots, gen = e / kSlots;
  const int o = 2 * ((j * kc) / 24);
  uint8_t* const base = arena + size_t(2 * band + ch) * steps * kStreamStepBytes +
                        size_t(j * 16 + kb * 2 + h) * 16;
  for (int q = 0; q < kMaxPerThread; ++q) {
    const int c = cb + 8 * q;
    if (c >= kc) break;
    const uint32_t n = uint32_t(gen) * uint32_t(kc) + o + (c - o + kc) % kc;
    const uint2 a = codes8(v0[q], s0, inv0, q0, fast0),
                b = codes8(v1[q], s1, inv1, q1, fast1);
    *reinterpret_cast<uint4*>(base + size_t(n) * kStreamStepBytes) = make_uint4(a.x, a.y, b.x, b.y);
  }
}

template <bool kVecIn>
void dispatch_pack_a(dim3 grid, hipStream_t stream, const uint16_t* xp, int64_t ldx, int rows,
                     int kc, uint8_t* arena, uint32_t steps, float* a_scale) {
  if (kc == 40)
    chain_pack_a_kernel<kVecIn, 40><<<grid, kThreads, 0, stream>>>(xp, ldx, rows, arena, steps, a_scale);
  else if (kc == 48)
    chain_pack_a_kernel<kVecIn, 48><<<grid, kThreads, 0, stream>>>(xp, ldx, rows, arena, steps, a_scale);
  else if (kc == 32)
    chain_pack_a_kernel<kVecIn, 32><<<grid, kThreads, 0, stream>>>(xp, ldx, rows, arena, steps, a_scale);
  else
    chain_pack_a_generic_kernel<kVecIn>
        <<<grid, kThreads, 0, stream>>>(xp, ldx, rows, kc, arena, steps, a_scale);
}

void launch_pack_a(const torch::Tensor& x, uint8_t* arena, int64_t arena_len,
                   int64_t padded_rows, torch::Tensor& a_scale, const char* who) {
  const int64_t k = x.dim() == 2 ? x.size(1) : 0;
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                  k >= 64 && k <= kMaxKc * 64 && k % 64 == 0 && x.stride(1) == 1,
              who, ": x must be a CUDA bf16 [rows, K] tensor (K a multiple of 64 in 64..4096) with unit column stride");
  TORCH_CHECK(a_scale.is_cuda() && a_scale.scalar_type() == at::kFloat && a_scale.is_contiguous(),
              who, ": a_scale must be a contiguous CUDA float32 tensor");
  TORCH_CHECK(padded_rows > 0 && padded_rows <= 65536 && padded_rows % kGroupRows == 0, who,
              ": padded_rows must be a positive multiple of 16 up to 65536, got ", padded_rows);
  const int64_t rows = x.size(0);
  TORCH_CHECK(rows <= padded_rows, who, ": ", rows, " live rows exceed padded_rows ", padded_rows);
  TORCH_CHECK(a_scale.numel() >= rows, who, ": a_scale holds ", a_scale.numel(), " < ", rows, " rows");
  const auto ku = static_cast<uint32_t>(k);
  const uint64_t need = npu::chain_a_bytes(static_cast<uint32_t>(padded_rows), ku);
  TORCH_CHECK(arena != nullptr && arena_len >= 0 && static_cast<uint64_t>(arena_len) >= need, who,
              ": A arena of ", arena_len, " bytes, the program reads ", need);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(arena) % 16 == 0, who, ": A arena must be 16-byte aligned");
  const uint32_t steps = npu::chain_steps(static_cast<uint32_t>(padded_rows), ku);
  const int kc = static_cast<int>(k / 64);
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const bool vec = reinterpret_cast<uintptr_t>(xp) % 16 == 0 && (rows <= 1 || x.stride(0) % 8 == 0);
  const dim3 grid(static_cast<unsigned>(padded_rows / kGroupRows));
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  if (vec)
    dispatch_pack_a<true>(grid, stream, xp, x.stride(0), int(rows), kc, arena, steps,
                          a_scale.data_ptr<float>());
  else
    dispatch_pack_a<false>(grid, stream, xp, x.stride(0), int(rows), kc, arena, steps,
                           a_scale.data_ptr<float>());
}

}  // namespace

// x: [rows, 2560] bf16 (unit column stride, any row stride); arena: a CUDA uint8
// tensor of at least chain_a_bytes(padded_rows) bytes; a_scale: fp32 [>= rows].
void npu_chain_pack_a(const torch::Tensor& x, torch::Tensor& arena, int64_t padded_rows,
                      torch::Tensor& a_scale) {
  TORCH_CHECK(arena.is_cuda() && arena.scalar_type() == at::kByte && arena.is_contiguous(),
              "npu_chain_pack_a: arena must be a contiguous CUDA uint8 tensor");
  launch_pack_a(x, arena.data_ptr<uint8_t>(), arena.numel(), padded_rows, a_scale, "npu_chain_pack_a");
}

// The same into a raw device address (the NPU's host-registered A arena, as
// strix_npu_arena returns it) of `arena_len` bytes.
void npu_chain_pack_a_ptr(const torch::Tensor& x, int64_t arena_ptr, int64_t arena_len,
                          int64_t padded_rows, torch::Tensor& a_scale) {
  launch_pack_a(x, reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(arena_ptr)), arena_len, padded_rows,
                a_scale, "npu_chain_pack_a_ptr");
}

}  // namespace strix
