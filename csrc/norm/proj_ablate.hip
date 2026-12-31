// SPDX-License-Identifier: GPL-3.0-only
// v1 single-direction projection for contiguous BF16 rows on gfx1151 (wave32).
// One wave owns one row.  The aligned path loads eight BF16 values per lane
// with uint4; all other widths use the scalar path.  Both paths reduce the
// FP32 dot and squared norm with wave shuffles, then apply the projection and
// optional norm-preserving scale without any host synchronization.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cmath>
#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

__device__ __forceinline__ void unpack8(uint4 w, float (&v)[8]) {
  v[0] = bf16_lo(w.x);
  v[1] = bf16_hi(w.x);
  v[2] = bf16_lo(w.y);
  v[3] = bf16_hi(w.y);
  v[4] = bf16_lo(w.z);
  v[5] = bf16_hi(w.z);
  v[6] = bf16_lo(w.w);
  v[7] = bf16_hi(w.w);
}

__device__ __forceinline__ uint4 pack8(const float (&v)[8]) {
  return make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]),
                    pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7]));
}

__device__ __forceinline__ void load_f32x8(const float* p, float (&v)[8]) {
  const float4 lo = *reinterpret_cast<const float4*>(p);
  const float4 hi = *reinterpret_cast<const float4*>(p + 4);
  v[0] = lo.x;
  v[1] = lo.y;
  v[2] = lo.z;
  v[3] = lo.w;
  v[4] = hi.x;
  v[5] = hi.y;
  v[6] = hi.z;
  v[7] = hi.w;
}

// Copy BF16 words without an unpack/repack round trip.  This is used for the
// alpha=0 identity and for positive-only rows whose dot is nonpositive, so
// signed zero, infinities, NaNs, and other raw payloads survive unchanged.
template <bool kVector>
__device__ __forceinline__ void copy_raw_row(uint16_t* yr, const uint16_t* xr,
                                              int64_t d, int lane) {
  if constexpr (kVector) {
    for (int64_t col = static_cast<int64_t>(lane) * 8; col < d;
         col += static_cast<int64_t>(kWave) * 8) {
      *reinterpret_cast<uint4*>(yr + col) =
          *reinterpret_cast<const uint4*>(xr + col);
    }
  } else {
    for (int64_t col = lane; col < d; col += kWave) yr[col] = xr[col];
  }
}

// Keep the individual FP32 operations explicit: -ffp-contract=fast must not
// change the projection into a different fused expression.  The wave butterfly
// reduction is the only cross-lane communication in the forward pass.
template <bool kVector>
__global__ __launch_bounds__(kWave) void proj_ablate_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x,
    const float* __restrict__ r, int64_t d, float alpha,
    bool norm_preserving, bool positive_only) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x % kWave);
  const uint16_t* xr = x + row * d;
  uint16_t* yr = out + row * d;

  // Do not even evaluate 0 * dot: an overflowing or non-finite dot must not
  // turn the identity into NaNs or change signed zero.  Copy the raw words
  // before any projection arithmetic.
  if (alpha == 0.0f) {
    copy_raw_row<kVector>(yr, xr, d, lane);
    return;
  }

  float dot = 0.0f;
  float norm_before = 0.0f;
  float direction_sq = 0.0f;
  if constexpr (kVector) {
    // A lane owns eight consecutive BF16 values; consecutive lanes own
    // consecutive uint4 blocks, and each iteration advances by one wave.
    for (int64_t col = static_cast<int64_t>(lane) * 8; col < d;
         col += static_cast<int64_t>(kWave) * 8) {
      float xv[8], rv[8];
      unpack8(*reinterpret_cast<const uint4*>(xr + col), xv);
      load_f32x8(r + col, rv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dot = __fadd_rn(dot, __fmul_rn(xv[i], rv[i]));
        norm_before = __fadd_rn(norm_before, __fmul_rn(xv[i], xv[i]));
        direction_sq = __fadd_rn(direction_sq, __fmul_rn(rv[i], rv[i]));
      }
    }
  } else {
    // Scalar fallback: no alignment or width assumption is made here.
    for (int64_t col = lane; col < d; col += kWave) {
      const float xv = __uint_as_float(static_cast<uint32_t>(xr[col]) << 16);
      const float rv = r[col];
      dot = __fadd_rn(dot, __fmul_rn(xv, rv));
      norm_before = __fadd_rn(norm_before, __fmul_rn(xv, xv));
      direction_sq = __fadd_rn(direction_sq, __fmul_rn(rv, rv));
    }
  }

  dot = group_sum<kWave>(dot);
  norm_before = group_sum<kWave>(norm_before);
  direction_sq = group_sum<kWave>(direction_sq);

  // Positive-only rows with s <= 0 do not undergo subtraction or rescaling.
  // As for alpha=0, retain their exact BF16 words rather than round-tripping
  // through FP32.
  const bool copy_row = positive_only && dot <= 0.0f;
  if (copy_row) {
    copy_raw_row<kVector>(yr, xr, d, lane);
    return;
  }

  float scale = 1.0f;
  if (norm_preserving) {
    // For y = x - alpha * dot * r and q = ||r||^2,
    // ||y||^2 = ||x||^2 - (2*alpha - alpha^2*q) * dot^2.
    // The cross term has no additional q factor.  Keep the degenerate-row
    // floor below unchanged; all of this is device-side and graph-safe.
    const float alpha_sq = __fmul_rn(alpha, alpha);
    const float factor = __fsub_rn(
        __fmul_rn(2.0f, alpha), __fmul_rn(alpha_sq, direction_sq));
    const float norm_after = __fsub_rn(
        norm_before, __fmul_rn(factor, __fmul_rn(dot, dot)));
    const float floor = __fmul_rn(1.0e-6f, norm_before);
    // The relative floor is the contract's degenerate-row guard.  Also reject
    // non-finite intermediates so a malformed/overflowing row cannot produce a
    // NaN or infinity scale; the projection itself is still evaluated in FP32.
    if (norm_before > 0.0f && isfinite(norm_before) && isfinite(norm_after) &&
        norm_after > 0.0f && !(norm_after < floor)) {
      const float safe_after = fmaxf(norm_after, 1.0e-12f);
      const float ratio = __fdiv_rn(norm_before, safe_after);
      if (ratio > 0.0f && isfinite(ratio)) {
        scale = __builtin_amdgcn_sqrtf(ratio);
      }
    }
  }

  const float alpha_dot = __fmul_rn(alpha, dot);
  if constexpr (kVector) {
    for (int64_t col = static_cast<int64_t>(lane) * 8; col < d;
         col += static_cast<int64_t>(kWave) * 8) {
      float xv[8], rv[8], ov[8];
      unpack8(*reinterpret_cast<const uint4*>(xr + col), xv);
      load_f32x8(r + col, rv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float projected = __fmul_rn(alpha_dot, rv[i]);
        const float y = __fsub_rn(xv[i], projected);
        ov[i] = __fmul_rn(y, scale);
      }
      *reinterpret_cast<uint4*>(yr + col) = pack8(ov);
    }
  } else {
    for (int64_t col = lane; col < d; col += kWave) {
      const float xv = __uint_as_float(static_cast<uint32_t>(xr[col]) << 16);
      const float projected = __fmul_rn(alpha_dot, r[col]);
      const float y = __fsub_rn(xv, projected);
      yr[col] = static_cast<uint16_t>(round_bf16_hi(__fmul_rn(y, scale)) >> 16);
    }
  }
}

}  // namespace

torch::Tensor proj_ablate_bf16(const torch::Tensor& x, const torch::Tensor& r,
                               double alpha, bool norm_preserving,
                               bool positive_only) {
  // Empty views have no elements to access, so their strides are harmless;
  // the explicit allocation below still returns a contiguous result.
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                  (x.is_contiguous() || x.numel() == 0),
              "proj_ablate_bf16: x must be a contiguous CUDA BF16 [rows, D] tensor");
  TORCH_CHECK(r.is_cuda() && r.device() == x.device() &&
                  r.scalar_type() == at::kFloat && r.dim() == 1 &&
                  r.size(0) == x.size(1) &&
                  (r.is_contiguous() || r.numel() == 0),
              "proj_ablate_bf16: r must be a contiguous CUDA FP32 [D] tensor "
              "on x's device");
  TORCH_CHECK(std::isfinite(alpha) && alpha >= 0.0 && alpha <= 1.0,
              "proj_ablate_bf16: alpha must be finite in [0, 1], got ", alpha);

  const int64_t rows = x.size(0);
  const int64_t d = x.size(1);
  const c10::DeviceGuard device_guard(x.device());
  // Do not preserve an empty input view's strides: the operator contract is a
  // fresh, contiguous [rows, D] output for real and Meta tensors alike.
  auto out = at::empty({rows, d}, x.options());
  if (rows == 0 || d == 0) return out;
  TORCH_CHECK(rows < (int64_t(1) << 31),
              "proj_ablate_bf16: at most 2^31 - 1 rows");

  const hipStream_t stream = at::hip::getCurrentHIPStream();
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* rp = reinterpret_cast<const float*>(r.data_ptr());
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());

  // A contiguous row with D % 8 == 0 has 16-byte-aligned row starts when the
  // base allocations are aligned.  Otherwise use the scalar fallback rather
  // than risking an unaligned uint4/float4 load.
  const bool vector =
      d % 8 == 0 && (reinterpret_cast<uintptr_t>(xp) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(rp) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(op) & 15u) == 0;
  const dim3 grid(static_cast<unsigned int>(rows));
  if (vector) {
    proj_ablate_kernel<true><<<grid, kWave, 0, stream>>>(
        op, xp, rp, d, static_cast<float>(alpha), norm_preserving, positive_only);
  } else {
    proj_ablate_kernel<false><<<grid, kWave, 0, stream>>>(
        op, xp, rp, d, static_cast<float>(alpha), norm_preserving, positive_only);
  }
  return out;
}

template <bool kVector, int kRank>
__global__ __launch_bounds__(kWave) void proj_ablate_multi_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x,
    const float* __restrict__ r_basis, const float* __restrict__ alphas,
    int64_t d, bool norm_preserving, bool positive_only) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x % kWave);
  const uint16_t* xr = x + row * d;
  uint16_t* yr = out + row * d;

  float a[kRank];
  bool any_nonzero = false;
#pragma unroll
  for (int k = 0; k < kRank; ++k) {
    a[k] = alphas[k];
    if (a[k] != 0.0f) any_nonzero = true;
  }
  if (!any_nonzero) {
    copy_raw_row<kVector>(yr, xr, d, lane);
    return;
  }

  float dot[kRank];
#pragma unroll
  for (int k = 0; k < kRank; ++k) dot[k] = 0.0f;
  float norm_before = 0.0f;

  if constexpr (kVector) {
    for (int64_t col = static_cast<int64_t>(lane) * 8; col < d;
         col += static_cast<int64_t>(kWave) * 8) {
      float xv[8];
      unpack8(*reinterpret_cast<const uint4*>(xr + col), xv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        norm_before = __fadd_rn(norm_before, __fmul_rn(xv[i], xv[i]));
      }
#pragma unroll
      for (int k = 0; k < kRank; ++k) {
        float rv[8];
        load_f32x8(r_basis + static_cast<int64_t>(k) * d + col, rv);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          dot[k] = __fadd_rn(dot[k], __fmul_rn(xv[i], rv[i]));
        }
      }
    }
  } else {
    for (int64_t col = lane; col < d; col += kWave) {
      const float xv = __uint_as_float(static_cast<uint32_t>(xr[col]) << 16);
      norm_before = __fadd_rn(norm_before, __fmul_rn(xv, xv));
#pragma unroll
      for (int k = 0; k < kRank; ++k) {
        dot[k] = __fadd_rn(dot[k], __fmul_rn(xv, r_basis[static_cast<int64_t>(k) * d + col]));
      }
    }
  }

  norm_before = group_sum<kWave>(norm_before);
  float c[kRank];
  float delta_sq = 0.0f;
  bool any_active = false;
#pragma unroll
  for (int k = 0; k < kRank; ++k) {
    float dk = group_sum<kWave>(dot[k]);
    if (positive_only && dk <= 0.0f) dk = 0.0f;
    c[k] = __fmul_rn(a[k], dk);
    if (c[k] != 0.0f) any_active = true;
    // Exact Pythagorean norm delta for orthonormal basis rows (||r_k||=1, r_i . r_j = 0):
    // ||y||^2 = ||x||^2 - sum_k (2*a_k - a_k^2) * dk^2.
    const float factor = __fsub_rn(__fmul_rn(2.0f, a[k]), __fmul_rn(a[k], a[k]));
    delta_sq = __fadd_rn(delta_sq, __fmul_rn(factor, __fmul_rn(dk, dk)));
  }

  if (!any_active) {
    copy_raw_row<kVector>(yr, xr, d, lane);
    return;
  }

  float scale = 1.0f;
  if (norm_preserving) {
    const float norm_after = __fsub_rn(norm_before, delta_sq);
    const float floor = __fmul_rn(1.0e-6f, norm_before);
    if (norm_before > 0.0f && isfinite(norm_before) && isfinite(norm_after) &&
        norm_after > 0.0f && !(norm_after < floor)) {
      const float safe_after = fmaxf(norm_after, 1.0e-12f);
      const float ratio = __fdiv_rn(norm_before, safe_after);
      if (ratio > 0.0f && isfinite(ratio)) {
        scale = __builtin_amdgcn_sqrtf(ratio);
      }
    }
  }

  if constexpr (kVector) {
    for (int64_t col = static_cast<int64_t>(lane) * 8; col < d;
         col += static_cast<int64_t>(kWave) * 8) {
      float yv[8];
      unpack8(*reinterpret_cast<const uint4*>(xr + col), yv);
#pragma unroll
      for (int k = 0; k < kRank; ++k) {
        if (c[k] == 0.0f) continue;
        float rv[8];
        load_f32x8(r_basis + static_cast<int64_t>(k) * d + col, rv);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          yv[i] = __fsub_rn(yv[i], __fmul_rn(c[k], rv[i]));
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) yv[i] = __fmul_rn(yv[i], scale);
      *reinterpret_cast<uint4*>(yr + col) = pack8(yv);
    }
  } else {
    for (int64_t col = lane; col < d; col += kWave) {
      float y = __uint_as_float(static_cast<uint32_t>(xr[col]) << 16);
#pragma unroll
      for (int k = 0; k < kRank; ++k) {
        if (c[k] != 0.0f) {
          y = __fsub_rn(y, __fmul_rn(c[k], r_basis[static_cast<int64_t>(k) * d + col]));
        }
      }
      yr[col] = static_cast<uint16_t>(round_bf16_hi(__fmul_rn(y, scale)) >> 16);
    }
  }
}

torch::Tensor proj_ablate_multi_bf16(const torch::Tensor& x,
                                     const torch::Tensor& r_basis,
                                     const torch::Tensor& alphas,
                                     bool norm_preserving,
                                     bool positive_only) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                  (x.is_contiguous() || x.numel() == 0),
              "proj_ablate_multi_bf16: x must be contiguous CUDA BF16 [rows, D]");
  TORCH_CHECK(r_basis.is_cuda() && r_basis.device() == x.device() &&
                  r_basis.scalar_type() == at::kFloat && r_basis.dim() == 2 &&
                  r_basis.size(0) >= 1 && r_basis.size(0) <= 4 &&
                  r_basis.size(1) == x.size(1) && r_basis.is_contiguous(),
              "proj_ablate_multi_bf16: r_basis must be contiguous CUDA FP32 [K, D] with K in 1..4");
  TORCH_CHECK(alphas.is_cuda() && alphas.device() == x.device() &&
                  alphas.scalar_type() == at::kFloat && alphas.dim() == 1 &&
                  alphas.size(0) == r_basis.size(0) && alphas.is_contiguous(),
              "proj_ablate_multi_bf16: alphas must be contiguous CUDA FP32 [K]");

  const int64_t rows = x.size(0);
  const int64_t d = x.size(1);
  const int64_t k = r_basis.size(0);
  const c10::DeviceGuard device_guard(x.device());
  auto out = at::empty({rows, d}, x.options());
  if (rows == 0 || d == 0) return out;
  TORCH_CHECK(rows < (int64_t(1) << 31),
              "proj_ablate_multi_bf16: at most 2^31 - 1 rows");

  const hipStream_t stream = at::hip::getCurrentHIPStream();
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* rp = reinterpret_cast<const float*>(r_basis.data_ptr());
  const auto* ap = reinterpret_cast<const float*>(alphas.data_ptr());
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());

  const bool vector =
      d % 8 == 0 && (reinterpret_cast<uintptr_t>(xp) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(rp) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(op) & 15u) == 0;
  const dim3 grid(static_cast<unsigned int>(rows));

  auto launch = [&](auto rank_tag) {
    constexpr int kRank = decltype(rank_tag)::value;
    if (vector) {
      proj_ablate_multi_kernel<true, kRank><<<grid, kWave, 0, stream>>>(
          op, xp, rp, ap, d, norm_preserving, positive_only);
    } else {
      proj_ablate_multi_kernel<false, kRank><<<grid, kWave, 0, stream>>>(
          op, xp, rp, ap, d, norm_preserving, positive_only);
    }
  };
  switch (k) {
    case 1: launch(std::integral_constant<int, 1>{}); break;
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    case 4: launch(std::integral_constant<int, 4>{}); break;
  }
  return out;
}

}  // namespace strix
