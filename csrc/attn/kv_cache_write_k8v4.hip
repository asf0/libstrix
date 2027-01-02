// SPDX-License-Identifier: GPL-3.0-only
// Asymmetric k8v4_per_token_head KV cache write for gfx1151 (wave32):
//   - K: identical to int8_per_token_head (symmetric per-(token, head) int8
//     with fp32 scale = max(absmax / 127, 1e-6), round-half-away-from-zero).
//   - V: asymmetric group-64 uint4 packed 2 nibbles/byte (low nibble = even
//     dim, high nibble = odd dim) into uint8 [blocks, block_size, H, D / 2],
//     with packed fp16 (scale, zero) per 64-element group in
//     v_scale [blocks, block_size, H, D / 64, 2] (4 bytes/group, 4-byte aligned):
//       zero  = fp16(clamp(min(v_g), -32704, 32704))
//       scale = fp16(max(clamp(max(v_g), -32704, 32704) - float(zero), 0) / 15)
//       q     = trunc(med3(fma(v - float(zero), inv, 0.5), 0, 15))
//     where inv = scale > 0 ? 1 / float(scale) : 0.
//     Dequantization is exact register-only fp16 FMA: v = q * scale + zero.
//
// Packed vLLM row layout per (slot, head):
//   [K (D B) | K_scale (4 B) | V (D/2 B) | V_meta ((D/64)*4 B)]
//   D=64:  104 B (-23.5% vs 136 B int8)   D=128: 204 B (-22.7% vs 264 B)
//   D=256: 404 B (-22.3% vs 520 B)        D=512: 804 B (-22.1% vs 1032 B)
// Every sub-region and stride is 4-byte aligned for all D in {64,128,256,512}
// and all block sizes (16, 32, 64, hybrid pages). One wave32 per (token, head,
// K or V); slot == -1 (padding) writes nothing; CUDA-graph capture safe.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kKvWaves = 8;  // (token, head, K|V) units per block

// VEC bf16 from p (16-byte aligned when `wide`, else 2-byte).
template <int VEC>
__device__ __forceinline__ void kv4_load(const uint16_t* __restrict__ p, bool wide,
                                         float (&x)[VEC]) {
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

// VEC int8 bytes to p, `align` (1, 2, 4, 8 or 16) the alignment of every row start.
template <int VEC>
__device__ __forceinline__ void kv4_store_i8(int8_t* __restrict__ p, int align,
                                             const uint32_t (&w)[(VEC + 3) / 4]) {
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

// VBYTES packed uint4 bytes (1, 2, 4, or 8) to p, `align` the alignment of
// every row start (and lane offset is a multiple of VBYTES).
template <int VBYTES>
__device__ __forceinline__ void kv4_store_u4(uint8_t* __restrict__ p, int align,
                                             const uint32_t (&w)[(VBYTES + 3) / 4]) {
  if constexpr (VBYTES == 1) {
    p[0] = static_cast<uint8_t>(w[0]);
  } else if constexpr (VBYTES == 2) {
    if (align >= 2) {
      *reinterpret_cast<uint16_t*>(p) = static_cast<uint16_t>(w[0]);
    } else {
      p[0] = static_cast<uint8_t>(w[0]);
      p[1] = static_cast<uint8_t>(w[0] >> 8);
    }
  } else if constexpr (VBYTES == 4) {
    if (align >= 4) {
      *reinterpret_cast<uint32_t*>(p) = w[0];
    } else if (align >= 2) {
      reinterpret_cast<uint16_t*>(p)[0] = static_cast<uint16_t>(w[0]);
      reinterpret_cast<uint16_t*>(p)[1] = static_cast<uint16_t>(w[0] >> 16);
    } else {
#pragma unroll
      for (int c = 0; c < 4; ++c) p[c] = static_cast<uint8_t>(w[0] >> (8 * c));
    }
  } else {
    static_assert(VBYTES == 8);
    if (align >= 8) {
      *reinterpret_cast<uint2*>(p) = make_uint2(w[0], w[1]);
    } else if (align >= 4) {
      reinterpret_cast<uint32_t*>(p)[0] = w[0];
      reinterpret_cast<uint32_t*>(p)[1] = w[1];
    } else if (align >= 2) {
#pragma unroll
      for (int c = 0; c < 4; ++c)
        reinterpret_cast<uint16_t*>(p)[c] = static_cast<uint16_t>(w[c / 2] >> (16 * (c % 2)));
    } else {
#pragma unroll
      for (int c = 0; c < 8; ++c) p[c] = static_cast<uint8_t>(w[c / 4] >> (8 * (c % 4)));
    }
  }
}

// One int8 code matching kv_cache_write_i8 bit for bit.
__device__ __forceinline__ uint32_t kv4_k_code(float x, float inv) {
  const float p = inv * x;
  const float q = fmaf(inv, x, p >= 0.f ? 0.5f : -0.5f);
  const float c = __builtin_amdgcn_fmed3f(q, -128.f, 127.f);
  return static_cast<uint32_t>(static_cast<int>(c)) & 0xffu;
}

// One asymmetric uint4 code in [0, 15].
__device__ __forceinline__ uint32_t kv4_v_code(float x, float zero, float inv) {
  const float q = fmaf(x - zero, inv, 0.5f);
  const float c = __builtin_amdgcn_fmed3f(q, 0.f, 15.f);
  return static_cast<uint32_t>(static_cast<int>(c)) & 0xfu;
}

struct KSide {
  const uint16_t* src;
  int8_t* cache;
  float* scale;
  int64_t s_tok, s_head;             // src strides (elements)
  int64_t c_blk, c_slot, c_head;     // cache strides (bytes)
  int64_t sc_blk, sc_slot, sc_head;  // scale strides (floats)
  int align;                         // row alignment (bytes)
};

struct VSide {
  const uint16_t* src;
  uint8_t* cache;
  uint32_t* meta;                    // packed fp16 (scale, zero) per 64-elem group
  int64_t s_tok, s_head;             // src strides (elements)
  int64_t c_blk, c_slot, c_head;     // cache strides (bytes)
  int64_t m_blk, m_slot, m_head;     // meta strides (uint32_t units; group stride == 1)
  int align;                         // row alignment (bytes)
};

template <int D, typename SlotT>
__global__ __launch_bounds__(kKvWaves * kWave) void kv_cache_write_k8v4_kernel(
    KSide k, VSide v, const SlotT* __restrict__ slots, int64_t units, int heads, int block_size,
    bool wide_in) {
  constexpr int VEC = D / kWave;           // 2, 4, 8, 16 bf16 elems per lane
  constexpr int VBYTES = VEC / 2;          // 1, 2, 4, 8 packed uint4 bytes per lane
  constexpr int kGV = D / 64;              // 1, 2, 4, 8 groups of 64 elems
  constexpr int kGroupLanes = kWave / kGV; // 32, 16, 8, 4 lanes per group
  static_assert(D % 64 == 0 && VEC >= 2 && VEC % 2 == 0);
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

  if (!is_v) {
    float x[VEC];
    kv4_load<VEC>(k.src + int64_t(tok) * k.s_tok + head * k.s_head + lane * VEC, wide_in, x);
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < VEC; ++j) amax = fmaxf(amax, fabsf(x[j]));
    amax = group_max<kWave>(amax);
    const float scale = fmaxf(amax / 127.0f, 1e-6f);
    const float inv = 1.0f / scale;

    uint32_t w[(VEC + 3) / 4] = {};
#pragma unroll
    for (int j = 0; j < VEC; ++j) w[j / 4] |= kv4_k_code(x[j], inv) << (8 * (j % 4));
    kv4_store_i8<VEC>(
        k.cache + int64_t(blk) * k.c_blk + int64_t(off) * k.c_slot + head * k.c_head + lane * VEC,
        k.align, w);
    if (lane == 0)
      k.scale[int64_t(blk) * k.sc_blk + int64_t(off) * k.sc_slot + head * k.sc_head] = scale;
  } else {
    float x[VEC];
    kv4_load<VEC>(v.src + int64_t(tok) * v.s_tok + head * v.s_head + lane * VEC, wide_in, x);
    float vmin = x[0], vmax = x[0];
#pragma unroll
    for (int j = 1; j < VEC; ++j) {
      vmin = fminf(vmin, x[j]);
      vmax = fmaxf(vmax, x[j]);
    }
    vmin = group_min<kGroupLanes>(vmin);
    vmax = group_max<kGroupLanes>(vmax);
    // Clamp to +-32704 so range <= 65408 and 15 * fp16(range / 15) <= 65400,
    // guaranteeing q * scale and q * scale + zero never overflow fp16.
    constexpr float kF16Max = 32704.f;
    vmin = __builtin_amdgcn_fmed3f(vmin, -kF16Max, kF16Max);
    vmax = __builtin_amdgcn_fmed3f(vmax, -kF16Max, kF16Max);
    const _Float16 z_h = static_cast<_Float16>(vmin);
    const float zero = static_cast<float>(z_h);
    const float range = fmaxf(vmax - zero, 0.f);
    const _Float16 s_h = static_cast<_Float16>(range / 15.0f);
    const float scale = static_cast<float>(s_h);
    const float inv = scale > 0.f ? (1.0f / scale) : 0.f;

    uint32_t w[(VBYTES + 3) / 4] = {};
#pragma unroll
    for (int j = 0; j < VBYTES; ++j) {
      const uint32_t q0 = kv4_v_code(x[2 * j], zero, inv);
      const uint32_t q1 = kv4_v_code(x[2 * j + 1], zero, inv);
      w[j / 4] |= (q0 | (q1 << 4)) << (8 * (j % 4));
    }
    kv4_store_u4<VBYTES>(v.cache + int64_t(blk) * v.c_blk + int64_t(off) * v.c_slot +
                             head * v.c_head + lane * VBYTES,
                         v.align, w);
    if ((lane & (kGroupLanes - 1)) == 0) {
      const int g = lane / kGroupLanes;
      const uint32_t sz = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, s_h)) |
                          (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, z_h)) << 16);
      v.meta[int64_t(blk) * v.m_blk + int64_t(off) * v.m_slot + head * v.m_head + g] = sz;
    }
  }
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

// key, value: [T, H, D] bf16 (last dim contiguous);
// key_cache: [blocks, block_size, H, >= D] int8 (last dim contiguous);
// value_cache: [blocks, block_size, H, >= D / 2] uint8 (last dim contiguous);
// k_scale: [blocks, block_size, H] fp32;
// v_scale: [blocks, block_size, H, D / 64, 2] fp16 (stride 4 == 1, stride 3 == 2,
//   even outer strides, 4-byte aligned base; [..., 0] = scale, [..., 1] = zero);
// slot_mapping: [>= T] int64 or int32, -1 for padding.
// D in {64, 128, 256, 512}.
void kv_cache_write_k8v4(const torch::Tensor& key, const torch::Tensor& value,
                         torch::Tensor& key_cache, torch::Tensor& value_cache,
                         torch::Tensor& k_scale, torch::Tensor& v_scale,
                         const torch::Tensor& slot_mapping) {
  TORCH_CHECK(key.is_cuda() && value.is_cuda() && key_cache.is_cuda() &&
                  value_cache.is_cuda() && k_scale.is_cuda() && v_scale.is_cuda() &&
                  slot_mapping.is_cuda(),
              "kv_cache_write_k8v4: all tensors must be on GPU");
  TORCH_CHECK(key.dim() == 3 && value.sizes() == key.sizes(),
              "kv_cache_write_k8v4: key, value [T, H, D]");
  const int64_t T = key.size(0), H = key.size(1), D = key.size(2);
  TORCH_CHECK(D == 64 || D == 128 || D == 256 || D == 512,
              "kv_cache_write_k8v4: head_dim must be 64, 128, 256 or 512");
  for (const torch::Tensor* t : {&key, &value})
    TORCH_CHECK(t->scalar_type() == at::kBFloat16 && t->stride(2) == 1,
                "kv_cache_write_k8v4: bf16 key / value with a contiguous head_dim");
  const int64_t blocks = key_cache.size(0), bs = key_cache.size(1);
  TORCH_CHECK(key_cache.scalar_type() == at::kChar && key_cache.dim() == 4 && bs > 0 &&
                  key_cache.size(2) == H && key_cache.size(3) >= D && key_cache.stride(3) == 1,
              "kv_cache_write_k8v4: int8 key_cache [blocks, block_size > 0, H, >= D]");
  TORCH_CHECK(value_cache.scalar_type() == at::kByte && value_cache.dim() == 4 &&
                  value_cache.size(0) == blocks && value_cache.size(1) == bs &&
                  value_cache.size(2) == H && value_cache.size(3) >= D / 2 &&
                  value_cache.stride(3) == 1,
              "kv_cache_write_k8v4: uint8 value_cache [blocks, block_size, H, >= D / 2]");
  TORCH_CHECK(k_scale.scalar_type() == at::kFloat && k_scale.dim() == 3 &&
                  k_scale.size(0) == blocks && k_scale.size(1) == bs && k_scale.size(2) == H,
              "kv_cache_write_k8v4: fp32 k_scale [blocks, block_size, H]");
  const int64_t gv = D / 64;
  TORCH_CHECK(v_scale.scalar_type() == at::kHalf && v_scale.dim() == 5 &&
                  v_scale.size(0) == blocks && v_scale.size(1) == bs && v_scale.size(2) == H &&
                  v_scale.size(3) == gv && v_scale.size(4) == 2 && v_scale.stride(4) == 1 &&
                  v_scale.stride(3) == 2 && v_scale.stride(0) % 2 == 0 &&
                  v_scale.stride(1) % 2 == 0 && v_scale.stride(2) % 2 == 0 &&
                  reinterpret_cast<uintptr_t>(v_scale.data_ptr()) % 4 == 0,
              "kv_cache_write_k8v4: fp16 v_scale [blocks, block_size, H, D/64, 2] 4-byte aligned");
  TORCH_CHECK((slot_mapping.scalar_type() == at::kLong || slot_mapping.scalar_type() == at::kInt) &&
                  slot_mapping.dim() == 1 && slot_mapping.stride(0) == 1 &&
                  slot_mapping.numel() >= T,
              "kv_cache_write_k8v4: contiguous int64 / int32 slot_mapping of >= T entries");
  TORCH_CHECK(T * H * 2 < (int64_t(1) << 31) && blocks * bs < (int64_t(1) << 31),
              "kv_cache_write_k8v4: fewer than 2^31 rows and slots");
  if (T == 0 || H == 0) return;

  const int vec = int(D / kWave);
  const int vbytes = vec / 2;
  const int in_bytes = std::min(16, vec * 2);
  bool wide_in = true;
  for (const torch::Tensor* t : {&key, &value})
    wide_in = wide_in &&
              common_align(t->data_ptr(), {t->stride(0) * 2, t->stride(1) * 2}, in_bytes) >=
                  in_bytes;

  KSide ks;
  ks.src = reinterpret_cast<const uint16_t*>(key.data_ptr());
  ks.cache = reinterpret_cast<int8_t*>(key_cache.data_ptr());
  ks.scale = k_scale.data_ptr<float>();
  ks.s_tok = key.stride(0), ks.s_head = key.stride(1);
  ks.c_blk = key_cache.stride(0), ks.c_slot = key_cache.stride(1), ks.c_head = key_cache.stride(2);
  ks.sc_blk = k_scale.stride(0), ks.sc_slot = k_scale.stride(1), ks.sc_head = k_scale.stride(2);
  ks.align = common_align(key_cache.data_ptr(), {ks.c_blk, ks.c_slot, ks.c_head},
                          std::min(16, vec));

  VSide vs;
  vs.src = reinterpret_cast<const uint16_t*>(value.data_ptr());
  vs.cache = value_cache.data_ptr<uint8_t>();
  vs.meta = reinterpret_cast<uint32_t*>(v_scale.data_ptr());
  vs.s_tok = value.stride(0), vs.s_head = value.stride(1);
  vs.c_blk = value_cache.stride(0), vs.c_slot = value_cache.stride(1),
  vs.c_head = value_cache.stride(2);
  vs.m_blk = v_scale.stride(0) / 2, vs.m_slot = v_scale.stride(1) / 2,
  vs.m_head = v_scale.stride(2) / 2;
  vs.align = common_align(value_cache.data_ptr(), {vs.c_blk, vs.c_slot, vs.c_head},
                          std::min(8, vbytes));

  const int64_t units = T * H * 2;
  const dim3 grid(static_cast<uint32_t>((units + kKvWaves - 1) / kKvWaves));
  auto stream = at::hip::getCurrentHIPStream();
#define KV4_LAUNCH(DD, ST)                                                                     \
  kv_cache_write_k8v4_kernel<DD, ST><<<grid, kKvWaves * kWave, 0, stream>>>(                   \
      ks, vs, slot_mapping.data_ptr<ST>(), units, int(H), int(bs), wide_in)
#define KV4_HEAD(DD)                                   \
  if (D == DD) {                                       \
    if (slot_mapping.scalar_type() == at::kLong)       \
      KV4_LAUNCH(DD, int64_t);                         \
    else                                               \
      KV4_LAUNCH(DD, int32_t);                         \
  }
  KV4_HEAD(64) else KV4_HEAD(128) else KV4_HEAD(256) else KV4_HEAD(512)
#undef KV4_HEAD
#undef KV4_LAUNCH
}

}  // namespace strix
