// SPDX-License-Identifier: Apache-2.0
// Derived from vLLM (Copyright contributors to the vLLM project):
// vLLM's int8_per_token_head KV cache write (TRITON_ATTN do_kv_cache_update):
// each (token, KV head) of K and of V is quantized with its own scale and
// scattered into the paged cache, bit for bit as the strix-vllm fork's Triton
// _reshape_cache_per_token_head (v1/attention/ops/
// triton_reshape_and_cache_flash.py) compiles on gfx1151:
//
//   scale = max(absmax(x) / 127, 1e-6)          two IEEE divisions (Triton's
//   inv   = 1 / scale                           fdiv, not a reciprocal)
//   q     = fma(inv, x, inv * x >= 0 ? 0.5 : -0.5)
//           (the round-half-away add, contracted into an FMA by Triton's fp
//           fusion; the sign test reads the rounded product)
//   byte  = trunc(med3(q, -128, 127))          (v_med3 then v_cvt_i32)
//
// and the fp32 scale stored at k_scale / v_scale[block, slot, head]. The max
// is order-independent, so a wave reduction gives Triton's value exactly.
//
// One wave per (token, head, K or V), D / 32 elements per lane; a slot of -1
// (padding) writes nothing. The packed cache keeps [K | K scale | V | V scale]
// per (slot, head), so V rows start 4 bytes past a multiple of 8 (head 256:
// byte 260): stores use the widest width the address allows and never touch a
// byte past the row's D.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kKvWaves = 8;  // (token, head, K|V) units per block

// VEC bf16 from p (16-byte aligned when `wide`, else 2-byte).
template <int VEC>
__device__ __forceinline__ void kv_load(const uint16_t* __restrict__ p, bool wide, float (&x)[VEC]) {
  if (wide) {
    if constexpr (VEC >= 8) {
#pragma unroll
      for (int c = 0; c < VEC / 8; ++c) {
        const uint4 v = reinterpret_cast<const uint4*>(p)[c];
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          x[c * 8 + 2 * j] = bf16_lo(w[j]);
          x[c * 8 + 2 * j + 1] = bf16_hi(w[j]);
        }
      }
    } else if constexpr (VEC == 4) {
      const uint2 v = *reinterpret_cast<const uint2*>(p);
      x[0] = bf16_lo(v.x), x[1] = bf16_hi(v.x), x[2] = bf16_lo(v.y), x[3] = bf16_hi(v.y);
    } else {
      const uint32_t v = *reinterpret_cast<const uint32_t*>(p);
      x[0] = bf16_lo(v), x[1] = bf16_hi(v);
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < VEC; ++j) x[j] = __uint_as_float(uint32_t(p[j]) << 16);
}

// VEC bytes to p, `align` (1, 2, 4, 8 or 16) the alignment of every row start.
template <int VEC>
__device__ __forceinline__ void kv_store(int8_t* __restrict__ p, int align, const uint32_t (&w)[(VEC + 3) / 4]) {
  if constexpr (VEC == 2) {
    if (align >= 2) {
      *reinterpret_cast<uint16_t*>(p) = static_cast<uint16_t>(w[0]);
    } else {
      p[0] = static_cast<int8_t>(w[0]);
      p[1] = static_cast<int8_t>(w[0] >> 8);
    }
    return;
  } else {
    if (align >= 16 && VEC % 16 == 0) {
#pragma unroll
      for (int c = 0; c < VEC / 16; ++c)
        reinterpret_cast<uint4*>(p)[c] =
            make_uint4(w[4 * c], w[4 * c + 1], w[4 * c + 2], w[4 * c + 3]);
    } else if (align >= 8 && VEC % 8 == 0) {
#pragma unroll
      for (int c = 0; c < VEC / 8; ++c)
        reinterpret_cast<uint2*>(p)[c] = make_uint2(w[2 * c], w[2 * c + 1]);
    } else if (align >= 4) {
#pragma unroll
      for (int c = 0; c < VEC / 4; ++c) reinterpret_cast<uint32_t*>(p)[c] = w[c];
    } else if (align >= 2) {
#pragma unroll
      for (int c = 0; c < VEC / 2; ++c)
        reinterpret_cast<uint16_t*>(p)[c] = static_cast<uint16_t>(w[c / 2] >> (16 * (c % 2)));
    } else {
#pragma unroll
      for (int c = 0; c < VEC; ++c) p[c] = static_cast<int8_t>(w[c / 4] >> (8 * (c % 4)));
    }
  }
}

// One int8 code as the Triton kernel computes it (see the file comment).
__device__ __forceinline__ uint32_t kv_code(float x, float inv) {
  const float p = inv * x;
  const float q = fmaf(inv, x, p >= 0.f ? 0.5f : -0.5f);
  const float c = __builtin_amdgcn_fmed3f(q, -128.f, 127.f);
  return static_cast<uint32_t>(static_cast<int>(c)) & 0xffu;
}

struct KvSide {
  const uint16_t* src;
  int8_t* cache;
  float* scale;
  int64_t s_tok, s_head;            // src strides (elements)
  int64_t c_blk, c_slot, c_head;    // cache strides (bytes)
  int64_t sc_blk, sc_slot, sc_head; // scale strides (floats)
  int align;                        // alignment of every cache row (bytes)
};

template <int D, typename SlotT>
__global__ __launch_bounds__(kKvWaves * kWave) void kv_cache_write_i8_kernel(
    KvSide k, KvSide v, const SlotT* __restrict__ slots, int64_t units, int heads,
    int block_size, bool wide_in) {
  constexpr int VEC = D / kWave;
  const int lane = threadIdx.x % kWave;
  const int64_t unit = int64_t(blockIdx.x) * kKvWaves + threadIdx.x / kWave;
  if (unit >= units) return;
  const bool is_v = unit & 1;
  // 32-bit quotients: units and slots stay below 2^31 (host checks).
  const uint32_t th = uint32_t(unit >> 1);
  const uint32_t tok = th / uint32_t(heads);
  const int head = int(th - tok * uint32_t(heads));
  const int64_t slot = static_cast<int64_t>(slots[tok]);
  if (slot < 0) return;  // padding
  const uint32_t blk = uint32_t(slot) / uint32_t(block_size);
  const uint32_t off = uint32_t(slot) - blk * uint32_t(block_size);
  const KvSide& s = is_v ? v : k;

  float x[VEC];
  kv_load<VEC>(s.src + int64_t(tok) * s.s_tok + head * s.s_head + lane * VEC, wide_in, x);
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < VEC; ++j) amax = fmaxf(amax, fabsf(x[j]));
  amax = group_max(amax);
  const float scale = fmaxf(amax / 127.0f, 1e-6f);
  const float inv = 1.0f / scale;

  uint32_t w[(VEC + 3) / 4] = {};
#pragma unroll
  for (int j = 0; j < VEC; ++j) w[j / 4] |= kv_code(x[j], inv) << (8 * (j % 4));
  kv_store<VEC>(s.cache + int64_t(blk) * s.c_blk + int64_t(off) * s.c_slot + head * s.c_head +
                    lane * VEC,
                s.align, w);
  if (lane == 0)
    s.scale[int64_t(blk) * s.sc_blk + int64_t(off) * s.sc_slot + head * s.sc_head] = scale;
}

// Largest power of two (<= cap) dividing the address and every stride.
int common_align(const void* p, std::initializer_list<int64_t> strides, int cap) {
  uint64_t bits = reinterpret_cast<uintptr_t>(p);
  for (int64_t s : strides) bits |= static_cast<uint64_t>(s);
  int a = cap;
  while (a > 1 && (bits & uint64_t(a - 1)) != 0) a /= 2;
  return a;
}

}  // namespace

// key, value: [T, H, D] bf16 (last dim contiguous); key_cache, value_cache:
// [blocks, block_size, H, >= D] int8 views (the packed cache's K and V halves,
// any strides, last dim contiguous); k_scale, v_scale: [blocks, block_size, H]
// fp32 views; slot_mapping: [>= T] int64 or int32, -1 for padding. Writes the
// D codes of every (token, head) with slot >= 0 and its scale. D in 64, 128,
// 256, 512.
void kv_cache_write_i8(const torch::Tensor& key, const torch::Tensor& value,
                       torch::Tensor& key_cache, torch::Tensor& value_cache,
                       torch::Tensor& k_scale, torch::Tensor& v_scale,
                       const torch::Tensor& slot_mapping) {
  TORCH_CHECK(key.dim() == 3 && value.sizes() == key.sizes(), "kv_cache_write_i8: key, value [T, H, D]");
  const int64_t T = key.size(0), H = key.size(1), D = key.size(2);
  TORCH_CHECK(D == 64 || D == 128 || D == 256 || D == 512, "kv_cache_write_i8: head_dim 64, 128, 256 or 512");
  for (const torch::Tensor* t : {&key, &value})
    TORCH_CHECK(t->scalar_type() == at::kBFloat16 && t->stride(2) == 1,
                "kv_cache_write_i8: bf16 key / value with a contiguous head_dim");
  for (const torch::Tensor* t : {&key_cache, &value_cache})
    TORCH_CHECK(t->scalar_type() == at::kChar && t->dim() == 4 && t->size(1) > 0 && t->size(2) == H &&
                    t->size(3) >= D && t->stride(3) == 1 &&
                    t->size(0) == key_cache.size(0) && t->size(1) == key_cache.size(1),
                "kv_cache_write_i8: int8 caches [blocks, block_size > 0, H, >= D]");
  for (const torch::Tensor* t : {&k_scale, &v_scale})
    TORCH_CHECK(t->scalar_type() == at::kFloat && t->dim() == 3 && t->size(0) == key_cache.size(0) &&
                    t->size(1) == key_cache.size(1) && t->size(2) == H,
                "kv_cache_write_i8: fp32 scales [blocks, block_size, H]");
  TORCH_CHECK((slot_mapping.scalar_type() == at::kLong || slot_mapping.scalar_type() == at::kInt) &&
                  slot_mapping.dim() == 1 && slot_mapping.stride(0) == 1 && slot_mapping.numel() >= T,
              "kv_cache_write_i8: contiguous int64 / int32 slot_mapping of >= T entries");
  TORCH_CHECK(T * H * 2 < (int64_t(1) << 31) && key_cache.size(0) * key_cache.size(1) < (int64_t(1) << 31),
              "kv_cache_write_i8: fewer than 2^31 rows and slots");
  if (T == 0 || H == 0) return;
  const int vec = int(D / kWave);
  // 16-byte loads need every (token, head) row 16-byte aligned (VEC * 2 bytes
  // for the narrower heads).
  const int in_bytes = std::min(16, vec * 2);
  bool wide_in = true;
  for (const torch::Tensor* t : {&key, &value})
    wide_in = wide_in && common_align(t->data_ptr(), {t->stride(0) * 2, t->stride(1) * 2}, in_bytes) >= in_bytes;
  auto side = [&](const torch::Tensor& src, torch::Tensor& cache, torch::Tensor& scale) {
    KvSide s;
    s.src = reinterpret_cast<const uint16_t*>(src.data_ptr());
    s.cache = reinterpret_cast<int8_t*>(cache.data_ptr());
    s.scale = scale.data_ptr<float>();
    s.s_tok = src.stride(0), s.s_head = src.stride(1);
    s.c_blk = cache.stride(0), s.c_slot = cache.stride(1), s.c_head = cache.stride(2);
    s.sc_blk = scale.stride(0), s.sc_slot = scale.stride(1), s.sc_head = scale.stride(2);
    // Lane offsets are multiples of VEC bytes, so VEC caps the width.
    s.align = common_align(cache.data_ptr(), {s.c_blk, s.c_slot, s.c_head}, std::min(16, vec));
    return s;
  };
  const KvSide ks = side(key, key_cache, k_scale), vs = side(value, value_cache, v_scale);
  const int64_t units = T * H * 2;
  const dim3 grid(static_cast<uint32_t>((units + kKvWaves - 1) / kKvWaves));
  const int bs = int(key_cache.size(1));
  auto stream = at::hip::getCurrentHIPStream();
#define KV_LAUNCH(DD, ST)                                                                         \
  kv_cache_write_i8_kernel<DD, ST><<<grid, kKvWaves * kWave, 0, stream>>>(                        \
      ks, vs, slot_mapping.data_ptr<ST>(), units, int(H), bs, wide_in)
#define KV_HEAD(DD)                                    \
  if (D == DD) {                                       \
    if (slot_mapping.scalar_type() == at::kLong)       \
      KV_LAUNCH(DD, int64_t);                          \
    else                                               \
      KV_LAUNCH(DD, int32_t);                          \
  }
  KV_HEAD(64) else KV_HEAD(128) else KV_HEAD(256) else KV_HEAD(512)
#undef KV_HEAD
#undef KV_LAUNCH
}

}  // namespace strix
