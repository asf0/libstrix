// SPDX-License-Identifier: GPL-3.0-only
// Qwen3.8-Flash-Next QSA: rewrite one layer's visible K/V from the paged cache
// into compact fp16 arrays indexed by token,
//   k16[token][kvh * 256 + d], v16[token][kvh * 256 + d]
// so the sparse attention gather reads dense, contiguous rows with no
// page-table arithmetic.
//
// bf16 cache: bf16 -> fp16 is exact for the values in a K/V cache (fp16 has
// three more mantissa bits and the exponent range only matters past 65504),
// at half the bytes of the gather.
// int8_per_token_head cache: q * scale per (token, head), rounded once to
// fp16 (11 bits, finer than the int8 step).
// fp8 e4m3 cache (float8_e4m3fn or float8_e4m3fnuz): e4m3 -> fp32 (* optional
// scale) -> fp16; unit-scale e4m3 -> fp16 is exact.
//
// The cost is one pass over the visible cache per layer: at 16k tokens and
// two KV heads that is 66 MB read (33 MB for int8/fp8) and 33 MB written, ~0.5 ms.
// The caches are views of vLLM's packed layout, where each head's K is
// followed by its V (and, for int8, their scales), so the head stride is
// explicit.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kD = 256;

__global__ __launch_bounds__(256) void qsa_kv_to_f16_kernel(
    uint16_t* __restrict__ k16, uint16_t* __restrict__ v16,
    const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const int32_t* __restrict__ bt, int tokens, int width, int block_size,
    int64_t sk_b, int64_t sk_s, int64_t sk_h, int64_t sv_b, int64_t sv_s,
    int64_t sv_h) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = int64_t(tokens) * width;
  if (i >= total) return;
  const int token = int(i / width), c = int(i % width);
  const int h = c / kD, d = c % kD;
  const int64_t page = bt[token / block_size];
  const int slot = token % block_size;
  const int64_t ksrc = page * sk_b + int64_t(slot) * sk_s + h * sk_h + d;
  const int64_t vsrc = page * sv_b + int64_t(slot) * sv_s + h * sv_h + d;
  // bf16 -> fp16: widen the bf16 into fp32 and narrow.
  const float kf = __uint_as_float(uint32_t(kc[ksrc]) << 16);
  const float vf = __uint_as_float(uint32_t(vc[vsrc]) << 16);
  k16[i] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(kf));
  v16[i] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(vf));
}

// Scales: fp32 views [blocks, block_size, kv_heads] with their own strides
// (in floats).
__global__ __launch_bounds__(256) void qsa_kv_i8_to_f16_kernel(
    uint16_t* __restrict__ k16, uint16_t* __restrict__ v16,
    const int8_t* __restrict__ kc, const int8_t* __restrict__ vc,
    const float* __restrict__ ks, const float* __restrict__ vs,
    const int32_t* __restrict__ bt, int tokens, int width, int block_size,
    int64_t sk_b, int64_t sk_s, int64_t sk_h, int64_t sv_b, int64_t sv_s,
    int64_t sv_h, int64_t sks_b, int64_t sks_s, int64_t sks_h, int64_t svs_b,
    int64_t svs_s, int64_t svs_h) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = int64_t(tokens) * width;
  if (i >= total) return;
  const int token = int(i / width), c = int(i % width);
  const int h = c / kD, d = c % kD;
  const int64_t page = bt[token / block_size];
  const int slot = token % block_size;
  const float kscale = ks[page * sks_b + int64_t(slot) * sks_s + h * sks_h];
  const float vscale = vs[page * svs_b + int64_t(slot) * svs_s + h * svs_h];
  const float kf = float(kc[page * sk_b + int64_t(slot) * sk_s + h * sk_h + d]) * kscale;
  const float vf = float(vc[page * sv_b + int64_t(slot) * sv_s + h * sv_h + d]) * vscale;
  k16[i] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(kf));
  v16[i] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(vf));
}

// Asymmetric k8v4_per_token_head cache: int8 K [..., 256] with fp32 k_scale
// [blocks, bs, Hkv], and packed uint4 V [..., 128] uint8 with fp16 v_scale
// [blocks, bs, Hkv, 4, 2] ([..., 0] = scale, [..., 1] = zero).
__global__ __launch_bounds__(kD) void qsa_kv_k8v4_to_f16_kernel(
    uint16_t* __restrict__ k16, uint16_t* __restrict__ v16,
    const int8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const float* __restrict__ ks, const uint32_t* __restrict__ vmeta,
    const int32_t* __restrict__ bt, int width, int block_size,
    int64_t sk_b, int64_t sk_s, int64_t sk_h, int64_t sv_b, int64_t sv_s,
    int64_t sv_h, int64_t sks_b, int64_t sks_s, int64_t sks_h, int64_t svm_b,
    int64_t svm_s, int64_t svm_h) {
  const int token = int(blockIdx.x);
  const int h = int(blockIdx.y);
  const int d = int(threadIdx.x);
  const int64_t page = bt[token / block_size];
  const int slot = token % block_size;
  const float kscale = ks[page * sks_b + int64_t(slot) * sks_s + h * sks_h];
  const float kf =
      float(kc[page * sk_b + int64_t(slot) * sk_s + h * sk_h + d]) * kscale;
  const uint8_t vb = vc[page * sv_b + int64_t(slot) * sv_s + h * sv_h + (d >> 1)];
  const uint32_t qv = (d & 1) ? ((vb >> 4) & 0xfu) : (vb & 0xfu);
  const uint32_t sz =
      vmeta[page * svm_b + int64_t(slot) * svm_s + h * svm_h + (d >> 6)];
  const _Float16 sh = __builtin_bit_cast(_Float16, static_cast<uint16_t>(sz & 0xffffu));
  const _Float16 zh = __builtin_bit_cast(_Float16, static_cast<uint16_t>(sz >> 16));
  const _Float16 vh = static_cast<_Float16>(int(qv)) * sh + zh;
  const int64_t dst = int64_t(token) * width + int64_t(h) * kD + d;
  k16[dst] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(kf));
  v16[dst] = __builtin_bit_cast(uint16_t, vh);
}

// One e4m3 byte -> float, matching PyTorch's float8_e4m3fn (bias 7, NaN
// 0x7f/0xff, +/-0 0x00/0x80) and float8_e4m3fnuz (bias 8, NaN 0x80, +0 0x00,
// max +/-240) bit for bit.
template <bool FNUZ>
__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
  const uint32_t s = uint32_t(b & 0x80u) << 24;
  const uint32_t em = b & 0x7fu;
  const float normal =
      __uint_as_float(s | ((em << 20) + ((FNUZ ? 119u : 120u) << 23)));
  const float sub = __uint_as_float(
      s | __float_as_uint(static_cast<float>(em) *
                          (FNUZ ? 0.0009765625f : 0.001953125f)));
  const float v = em >= 8u ? normal : sub;
  const bool is_nan = FNUZ ? (b == 0x80u) : (em == 0x7fu);
  return is_nan ? __uint_as_float(0x7fc00000u) : v;
}

// One block per (token, head) of kD = 256 threads: page lookup and optional
// scales are uniform across the block, and byte loads / fp16 stores coalesce
// across d regardless of block / slot / head strides.
template <bool FNUZ>
__global__ __launch_bounds__(kD) void qsa_kv_fp8_to_f16_kernel(
    uint16_t* __restrict__ k16, uint16_t* __restrict__ v16,
    const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const float* __restrict__ ks, const float* __restrict__ vs,
    const int32_t* __restrict__ bt, int width, int block_size,
    int64_t sk_b, int64_t sk_s, int64_t sk_h, int64_t sv_b, int64_t sv_s,
    int64_t sv_h, int64_t sks_b, int64_t sks_s, int64_t sks_h, int64_t svs_b,
    int64_t svs_s, int64_t svs_h) {
  const int token = int(blockIdx.x);
  const int h = int(blockIdx.y);
  const int d = int(threadIdx.x);
  const int64_t page = bt[token / block_size];
  const int slot = token % block_size;
  const float kscale =
      ks ? ks[page * sks_b + int64_t(slot) * sks_s + h * sks_h] : 1.f;
  const float vscale =
      vs ? vs[page * svs_b + int64_t(slot) * svs_s + h * svs_h] : 1.f;
  const uint8_t kb = kc[page * sk_b + int64_t(slot) * sk_s + h * sk_h + d];
  const uint8_t vb = vc[page * sv_b + int64_t(slot) * sv_s + h * sv_h + d];
  const float kf = e4m3_to_f32<FNUZ>(kb) * kscale;
  const float vf = e4m3_to_f32<FNUZ>(vb) * vscale;
  const int64_t dst = int64_t(token) * width + int64_t(h) * kD + d;
  k16[dst] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(kf));
  v16[dst] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(vf));
}

}  // namespace

// k16, v16: [tokens, kv_heads * 256] fp16;
// key_cache / value_cache: [blocks, block_size, kv_heads, 256] bf16, int8,
// float8_e4m3fn or float8_e4m3fnuz views (any head stride);
// k_scale / v_scale: fp32 [blocks, block_size, kv_heads] for int8, optional
// fp32 (scalar, [kv_heads], or [blocks, block_size, kv_heads]) for fp8, None
// for bf16;
// block_table: [max_blocks] int32 of the request; tokens = its length.
void qsa_kv_to_f16(torch::Tensor& k16, torch::Tensor& v16,
                   const torch::Tensor& key_cache, const torch::Tensor& value_cache,
                   const torch::Tensor& block_table, int64_t tokens,
                   const std::optional<torch::Tensor>& k_scale_opt,
                   const std::optional<torch::Tensor>& v_scale_opt) {
  const auto ktype = key_cache.scalar_type();
  const auto vtype = value_cache.scalar_type();
  const bool k8v4 = (ktype == at::kChar && vtype == at::kByte);
  const bool int8 = (ktype == at::kChar && vtype == at::kChar);
  const bool fp8_fn = ktype == at::kFloat8_e4m3fn;
  const bool fp8_fnuz = ktype == at::kFloat8_e4m3fnuz;
  const bool fp8 = fp8_fn || fp8_fnuz;
  TORCH_CHECK(k16.scalar_type() == at::kHalf && v16.scalar_type() == at::kHalf,
              "k16 / v16 must be fp16");
  TORCH_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4 &&
                  key_cache.size(3) == kD &&
                  value_cache.size(3) == (k8v4 ? kD / 2 : kD) &&
                  key_cache.size(2) == value_cache.size(2) &&
                  key_cache.size(1) == value_cache.size(1) &&
                  key_cache.stride(3) == 1 && value_cache.stride(3) == 1,
              "caches must be [blocks, block_size, kv_heads, 256] (or 128 for k8v4 V)");
  const int hkv = int(key_cache.size(2));
  const int width = hkv * kD;
  TORCH_CHECK(k16.is_contiguous() && v16.is_contiguous() &&
                  k16.numel() >= tokens * width && v16.numel() >= tokens * width,
              "k16 / v16 must hold tokens * kv_heads * 256 elements");
  TORCH_CHECK(k8v4 || (vtype == ktype && (int8 || fp8 || ktype == at::kBFloat16)),
              "caches must be bf16, int8, fp8 e4m3, or k8v4 (int8 K + uint8 V)");
  if (tokens == 0 || hkv == 0) return;
  auto stream = at::hip::getCurrentHIPStream();
  if (k8v4) {
    TORCH_CHECK(k_scale_opt.has_value() && v_scale_opt.has_value(),
                "k8v4 caches need k_scale / v_scale");
    const torch::Tensor& k_scale = *k_scale_opt;
    const torch::Tensor& v_scale = *v_scale_opt;
    TORCH_CHECK(k_scale.scalar_type() == at::kFloat && k_scale.dim() == 3 &&
                    k_scale.size(2) == hkv,
                "k8v4 k_scale must be fp32 [blocks, block_size, kv_heads]");
    TORCH_CHECK(v_scale.scalar_type() == at::kHalf && v_scale.dim() == 5 &&
                    v_scale.size(2) == hkv && v_scale.size(3) == kD / 64 &&
                    v_scale.size(4) == 2 && v_scale.stride(4) == 1 &&
                    v_scale.stride(3) == 2 && v_scale.stride(2) % 2 == 0 &&
                    v_scale.stride(1) % 2 == 0 && v_scale.stride(0) % 2 == 0 &&
                    reinterpret_cast<uintptr_t>(v_scale.data_ptr()) % 4 == 0,
                "k8v4 v_scale must be fp16 [blocks, block_size, kv_heads, 4, 2] 4-byte aligned");
    const dim3 k8v4_grid{static_cast<unsigned>(tokens), static_cast<unsigned>(hkv)};
    qsa_kv_k8v4_to_f16_kernel<<<k8v4_grid, kD, 0, stream>>>(
        reinterpret_cast<uint16_t*>(k16.data_ptr()),
        reinterpret_cast<uint16_t*>(v16.data_ptr()),
        key_cache.data_ptr<int8_t>(), value_cache.data_ptr<uint8_t>(),
        k_scale.data_ptr<float>(),
        reinterpret_cast<const uint32_t*>(v_scale.data_ptr()),
        block_table.data_ptr<int32_t>(), width, int(key_cache.size(1)),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        k_scale.stride(0), k_scale.stride(1), k_scale.stride(2),
        v_scale.stride(0) / 2, v_scale.stride(1) / 2, v_scale.stride(2) / 2);
    return;
  }
  if (fp8) {
    struct ScaleView {
      const float* ptr = nullptr;
      int64_t sb = 0, ss = 0, sh = 0;
    };
    auto parse_scale = [&](const std::optional<torch::Tensor>& opt,
                           const char* name) -> ScaleView {
      if (!opt.has_value()) return {};
      const torch::Tensor& s = *opt;
      TORCH_CHECK(s.scalar_type() == at::kFloat && s.device() == key_cache.device(),
                  name, " must be fp32 on the cache device");
      if (s.numel() == 1) return {s.data_ptr<float>(), 0, 0, 0};
      if (s.dim() == 1 && s.size(0) == hkv)
        return {s.data_ptr<float>(), 0, 0, s.stride(0)};
      TORCH_CHECK(
          s.dim() == 3 && s.size(2) == hkv, name,
          " for fp8 caches must be scalar, [kv_heads], or [blocks, block_size, kv_heads]");
      return {s.data_ptr<float>(), s.stride(0), s.stride(1), s.stride(2)};
    };
    const ScaleView ks = parse_scale(k_scale_opt, "k_scale");
    const ScaleView vs = parse_scale(v_scale_opt, "v_scale");
    const dim3 fp8_grid{static_cast<unsigned>(tokens), static_cast<unsigned>(hkv)};
    auto kernel = fp8_fnuz ? qsa_kv_fp8_to_f16_kernel<true>
                           : qsa_kv_fp8_to_f16_kernel<false>;
    kernel<<<fp8_grid, kD, 0, stream>>>(
        reinterpret_cast<uint16_t*>(k16.data_ptr()),
        reinterpret_cast<uint16_t*>(v16.data_ptr()),
        reinterpret_cast<const uint8_t*>(key_cache.data_ptr()),
        reinterpret_cast<const uint8_t*>(value_cache.data_ptr()),
        ks.ptr, vs.ptr, block_table.data_ptr<int32_t>(), width,
        int(key_cache.size(1)), key_cache.stride(0), key_cache.stride(1),
        key_cache.stride(2), value_cache.stride(0), value_cache.stride(1),
        value_cache.stride(2), ks.sb, ks.ss, ks.sh, vs.sb, vs.ss, vs.sh);
    return;
  }
  const int64_t total = tokens * width;
  const int threads = 256;
  const dim3 grid((total + threads - 1) / threads);
  if (!int8) {
    qsa_kv_to_f16_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<uint16_t*>(k16.data_ptr()),
        reinterpret_cast<uint16_t*>(v16.data_ptr()),
        reinterpret_cast<const uint16_t*>(key_cache.data_ptr()),
        reinterpret_cast<const uint16_t*>(value_cache.data_ptr()),
        block_table.data_ptr<int32_t>(), int(tokens), width, int(key_cache.size(1)),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2));
    return;
  }
  TORCH_CHECK(k_scale_opt.has_value() && v_scale_opt.has_value(),
              "int8 caches need k_scale / v_scale");
  const torch::Tensor& k_scale = *k_scale_opt;
  const torch::Tensor& v_scale = *v_scale_opt;
  TORCH_CHECK(k_scale.scalar_type() == at::kFloat && v_scale.scalar_type() == at::kFloat &&
                  k_scale.dim() == 3 && v_scale.dim() == 3 &&
                  k_scale.size(2) == key_cache.size(2),
              "int8 caches need fp32 scales [blocks, block_size, kv_heads]");
  qsa_kv_i8_to_f16_kernel<<<grid, threads, 0, stream>>>(
      reinterpret_cast<uint16_t*>(k16.data_ptr()),
      reinterpret_cast<uint16_t*>(v16.data_ptr()),
      key_cache.data_ptr<int8_t>(), value_cache.data_ptr<int8_t>(),
      k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
      block_table.data_ptr<int32_t>(), int(tokens), width, int(key_cache.size(1)),
      key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
      value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
      k_scale.stride(0), k_scale.stride(1), k_scale.stride(2), v_scale.stride(0),
      v_scale.stride(1), v_scale.stride(2));
}

}  // namespace strix
