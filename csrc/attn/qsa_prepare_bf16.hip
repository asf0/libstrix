// SPDX-License-Identifier: GPL-3.0-only
// Qwen4Exp fused QSA prepare: HIP replacement for vLLM's Triton
// _qsa_prepare_kernel (vllm/models/qwen4_exp/amd/ops/qsa_prepare.py).
//
// Performs all three prepare stages in one op:
//   1. Main attention: Gemma RMSNorm (w + 1), bf16 round-trip + partial NeoX
//      RoPE / interleaved MRoPE on the first D / 2 = 64 dims, verbatim gate
//      copy, and K/V scatter into the paged main KV cache (bf16, fp8_e4m3fn or
//      fp8_e4m3fnuz with k_scale / v_scale).
//   2. Indexer Q: Gemma RMSNorm + partial NeoX RoPE / MRoPE into q_out (bf16
//      or fp8).
//   3. Indexer K: pool compress_ratio raw K rows across this chunk and the
//      circular state_cache ring, bf16-round the mean, apply Gemma RMSNorm +
//      first-token RoPE / MRoPE, scatter into compressed_cache (bf16 or fp8),
//      and on work_in_request == 0 commit the request's raw-K suffix (and
//      optional 3-axis int64 RoPE positions) into state_cache.
//
// Zero LDS, zero workgroup barriers: every head / work item runs on one wave32
// with vectorized loads/stores and cross-lane xor_shuffle_f32 swaps for the
// rotary halves (rotary_dim = 64, HALF = 32). Small batches (num_tokens <= 64,
// decode / verify) run as a single fused launch (1 wave per block) to save
// launch overhead; larger batches (prefill) run as three specialized 4-wave
// kernels for minimal VGPR pressure and peak memory bandwidth.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kIdxD = 128;
constexpr int kIdxVec = kIdxD / kWave;  // 4
constexpr int kRotHalf = kIdxD / 4;     // 32
constexpr int kCosSinStride = kIdxD / 2;  // 64

enum CacheFmt : int {
  kBf16 = 0,
  kFp8Fn = 1,
  kFp8Fnuz = 2,
  kInt8Pth = 3,
  kK8V4Pth = 4,
};

struct IntPtr {
  const int64_t* p64;
  const int32_t* p32;

  __device__ __forceinline__ int64_t load(int64_t i) const {
    return p64 ? p64[i] : static_cast<int64_t>(p32[i]);
  }
};

struct CosSinPtr {
  const float* f32;
  const uint16_t* bf16;

  __device__ __forceinline__ float load(int64_t i) const {
    return f32 ? f32[i] : bf16_lo(static_cast<uint32_t>(bf16[i]));
  }
};

__device__ __forceinline__ int64_t floor_div_pos(int64_t a, int64_t b) {
  int64_t q = a / b;
  int64_t r = a % b;
  return (r < 0) ? (q - 1) : q;
}

__device__ __forceinline__ int64_t pos_mod(int64_t a, int64_t b) {
  int64_t r = a % b;
  return r < 0 ? r + b : r;
}

__device__ __forceinline__ float bf16_round_f32(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xffff0000u);
}

// Round-to-nearest-even fp32 -> e4m3fn (bias 7, max 448, NaN 0x7f/0xff) or
// e4m3fnuz (bias 8, max 240, NaN 0x80, no -0), saturating finite overflows.
template <bool FNUZ>
__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
  const uint32_t bits = __float_as_uint(x);
  const uint32_t sign = (bits >> 24) & 0x80u;
  const uint32_t abs_bits = bits & 0x7fffffffu;

  if (abs_bits >= 0x7f800000u) {
    return FNUZ ? 0x80u : static_cast<uint8_t>(sign | 0x7fu);
  }

  constexpr uint32_t kMaxBits = FNUZ ? 0x43700000u : 0x43e00000u;
  constexpr uint8_t kMaxCode = FNUZ ? 0x7fu : 0x7eu;
  if (abs_bits >= kMaxBits) {
    return static_cast<uint8_t>(sign | kMaxCode);
  }

  constexpr uint32_t kMinNormBits = (FNUZ ? 120u : 121u) << 23;
  uint32_t em;
  if (abs_bits < kMinNormBits) {
    constexpr uint32_t kMagicBits = FNUZ ? 0x46000000u : 0x46800000u;
    const float magic = __uint_as_float(kMagicBits);
    const float rounded = __fadd_rn(__uint_as_float(abs_bits), magic);
    em = __float_as_uint(rounded) - kMagicBits;
  } else {
    constexpr uint32_t kBiasDiff = (FNUZ ? 119u : 120u) << 23;
    const uint32_t rebiased = abs_bits - kBiasDiff;
    const uint32_t rne = 0x7ffffu + ((rebiased >> 20) & 1u);
    em = (rebiased + rne) >> 20;
  }
  if constexpr (FNUZ) {
    if (em == 0u) return 0u;
  }
  return static_cast<uint8_t>(sign | em);
}

template <bool FNUZ>
__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
  return uint32_t(f32_to_e4m3<FNUZ>(a)) |
         (uint32_t(f32_to_e4m3<FNUZ>(b)) << 8) |
         (uint32_t(f32_to_e4m3<FNUZ>(c)) << 16) |
         (uint32_t(f32_to_e4m3<FNUZ>(d)) << 24);
}

template <int kVec>
__device__ __forceinline__ void load_bf16_vec(const uint16_t* __restrict__ p,
                                              float (&x)[kVec]) {
  if constexpr (kVec == 2) {
    const uint32_t w = *reinterpret_cast<const uint32_t*>(p);
    x[0] = bf16_lo(w);
    x[1] = bf16_hi(w);
  } else if constexpr (kVec == 4) {
    const uint2 w = *reinterpret_cast<const uint2*>(p);
    x[0] = bf16_lo(w.x);
    x[1] = bf16_hi(w.x);
    x[2] = bf16_lo(w.y);
    x[3] = bf16_hi(w.y);
  } else if constexpr (kVec == 8) {
    const uint4 w = *reinterpret_cast<const uint4*>(p);
    x[0] = bf16_lo(w.x);
    x[1] = bf16_hi(w.x);
    x[2] = bf16_lo(w.y);
    x[3] = bf16_hi(w.y);
    x[4] = bf16_lo(w.z);
    x[5] = bf16_hi(w.z);
    x[6] = bf16_lo(w.w);
    x[7] = bf16_hi(w.w);
  } else if constexpr (kVec == 16) {
    const uint4 w0 = reinterpret_cast<const uint4*>(p)[0];
    const uint4 w1 = reinterpret_cast<const uint4*>(p)[1];
    x[0] = bf16_lo(w0.x);
    x[1] = bf16_hi(w0.x);
    x[2] = bf16_lo(w0.y);
    x[3] = bf16_hi(w0.y);
    x[4] = bf16_lo(w0.z);
    x[5] = bf16_hi(w0.z);
    x[6] = bf16_lo(w0.w);
    x[7] = bf16_hi(w0.w);
    x[8] = bf16_lo(w1.x);
    x[9] = bf16_hi(w1.x);
    x[10] = bf16_lo(w1.y);
    x[11] = bf16_hi(w1.y);
    x[12] = bf16_lo(w1.z);
    x[13] = bf16_hi(w1.z);
    x[14] = bf16_lo(w1.w);
    x[15] = bf16_hi(w1.w);
  }
}

template <int kVec>
__device__ __forceinline__ void store_bf16_vec(uint16_t* __restrict__ p,
                                               const float (&x)[kVec]) {
  if constexpr (kVec == 2) {
    *reinterpret_cast<uint32_t*>(p) = pack_bf16x2(x[0], x[1]);
  } else if constexpr (kVec == 4) {
    *reinterpret_cast<uint2*>(p) =
        make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
  } else if constexpr (kVec == 8) {
    *reinterpret_cast<uint4*>(p) = make_uint4(
        pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]),
        pack_bf16x2(x[4], x[5]), pack_bf16x2(x[6], x[7]));
  } else if constexpr (kVec == 16) {
    reinterpret_cast<uint4*>(p)[0] = make_uint4(
        pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]),
        pack_bf16x2(x[4], x[5]), pack_bf16x2(x[6], x[7]));
    reinterpret_cast<uint4*>(p)[1] = make_uint4(
        pack_bf16x2(x[8], x[9]), pack_bf16x2(x[10], x[11]),
        pack_bf16x2(x[12], x[13]), pack_bf16x2(x[14], x[15]));
  }
}

template <int kVec>
__device__ __forceinline__ void copy_bf16_vec(uint16_t* __restrict__ dst,
                                              const uint16_t* __restrict__ src) {
  if constexpr (kVec == 2) {
    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(src);
  } else if constexpr (kVec == 4) {
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
  } else if constexpr (kVec == 8) {
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
  } else if constexpr (kVec == 16) {
    reinterpret_cast<uint4*>(dst)[0] = reinterpret_cast<const uint4*>(src)[0];
    reinterpret_cast<uint4*>(dst)[1] = reinterpret_cast<const uint4*>(src)[1];
  }
}

template <int kVec, bool FNUZ>
__device__ __forceinline__ void store_fp8_vec(uint8_t* __restrict__ p,
                                              const float (&x)[kVec],
                                              float scale, bool round_bf16) {
  float q[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    float v = round_bf16 ? bf16_round_f32(x[i]) : x[i];
    if (scale != 1.0f) v = __fdiv_rn(v, scale);
    q[i] = v;
  }
  if constexpr (kVec == 2) {
    *reinterpret_cast<uint16_t*>(p) =
        static_cast<uint16_t>(f32_to_e4m3<FNUZ>(q[0])) |
        (static_cast<uint16_t>(f32_to_e4m3<FNUZ>(q[1])) << 8);
  } else if constexpr (kVec == 4) {
    *reinterpret_cast<uint32_t*>(p) =
        pack_fp8x4<FNUZ>(q[0], q[1], q[2], q[3]);
  } else if constexpr (kVec == 8) {
    *reinterpret_cast<uint2*>(p) = make_uint2(
        pack_fp8x4<FNUZ>(q[0], q[1], q[2], q[3]),
        pack_fp8x4<FNUZ>(q[4], q[5], q[6], q[7]));
  } else if constexpr (kVec == 16) {
    *reinterpret_cast<uint4*>(p) = make_uint4(
        pack_fp8x4<FNUZ>(q[0], q[1], q[2], q[3]),
        pack_fp8x4<FNUZ>(q[4], q[5], q[6], q[7]),
        pack_fp8x4<FNUZ>(q[8], q[9], q[10], q[11]),
        pack_fp8x4<FNUZ>(q[12], q[13], q[14], q[15]));
  }
}

// Per-(token, head) symmetric int8 quantization matching kv_cache_write_i8 and
// vLLM's Triton _reshape_cache_per_token_head bit for bit. Writes kVec bytes
// per lane (4-byte stores for kVec >= 4, 2-byte store for kVec == 2 so packed
// V at offset MainD + 4 stays aligned) and the fp32 scale on lane 0.
template <int kVec>
__device__ __forceinline__ void store_int8_pth_half(
    int8_t* __restrict__ dst, float* __restrict__ scale_dst,
    const float (&vals)[kVec], bool round_bf16, int lane) {
  float x[kVec];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    x[i] = round_bf16 ? bf16_round_f32(vals[i]) : vals[i];
    amax = fmaxf(amax, fabsf(x[i]));
  }
  amax = group_max<kWave>(amax);
  const float scale = fmaxf(__fdiv_rn(amax, 127.0f), 1e-6f);
  const float inv = __fdiv_rn(1.0f, scale);
  uint32_t w[(kVec + 3) / 4] = {};
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    const float prod = inv * x[i];
    const float q = fmaf(inv, x[i], prod >= 0.0f ? 0.5f : -0.5f);
    const float c = __builtin_amdgcn_fmed3f(q, -128.0f, 127.0f);
    w[i / 4] |= (static_cast<uint32_t>(static_cast<int>(c)) & 0xffu)
                << (8 * (i % 4));
  }
  int8_t* p = dst + lane * kVec;
  if constexpr (kVec == 2) {
    *reinterpret_cast<uint16_t*>(p) = static_cast<uint16_t>(w[0]);
  } else {
#pragma unroll
    for (int c = 0; c < kVec / 4; ++c) {
      reinterpret_cast<uint32_t*>(p)[c] = w[c];
    }
  }
  if (lane == 0) *scale_dst = scale;
}

// Asymmetric group-64 uint4 V quantization matching kv_cache_write_k8v4 bit for
// bit: low nibble = even dim, high nibble = odd dim, packed fp16 (scale, zero)
// metadata per 64-element group in meta_dst[0 .. MainD/64 - 1].
template <int MainD, int kVec>
__device__ __forceinline__ void store_v_u4_g64(uint8_t* __restrict__ dst,
                                               uint32_t* __restrict__ meta_dst,
                                               const float (&vals)[kVec],
                                               int lane) {
  constexpr int kVBytes = kVec / 2;
  constexpr int kGV = MainD / 64;
  constexpr int kGroupLanes = kWave / kGV;
  static_assert(MainD % 64 == 0 && kVec >= 2 && kVec % 2 == 0);
  float vmin = vals[0], vmax = vals[0];
#pragma unroll
  for (int i = 1; i < kVec; ++i) {
    vmin = fminf(vmin, vals[i]);
    vmax = fmaxf(vmax, vals[i]);
  }
  vmin = group_min<kGroupLanes>(vmin);
  vmax = group_max<kGroupLanes>(vmax);
  constexpr float kF16Max = 32704.0f;
  vmin = __builtin_amdgcn_fmed3f(vmin, -kF16Max, kF16Max);
  vmax = __builtin_amdgcn_fmed3f(vmax, -kF16Max, kF16Max);
  const _Float16 z_h = static_cast<_Float16>(vmin);
  const float zero = static_cast<float>(z_h);
  const float range = fmaxf(vmax - zero, 0.0f);
  const _Float16 s_h = static_cast<_Float16>(range / 15.0f);
  const float scale = static_cast<float>(s_h);
  const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;

  uint32_t w[(kVBytes + 3) / 4] = {};
#pragma unroll
  for (int j = 0; j < kVBytes; ++j) {
    const float q0f = __builtin_amdgcn_fmed3f(fmaf(vals[2 * j] - zero, inv, 0.5f),
                                              0.0f, 15.0f);
    const float q1f = __builtin_amdgcn_fmed3f(fmaf(vals[2 * j + 1] - zero, inv, 0.5f),
                                              0.0f, 15.0f);
    const uint32_t q0 = static_cast<uint32_t>(static_cast<int>(q0f)) & 0xfu;
    const uint32_t q1 = static_cast<uint32_t>(static_cast<int>(q1f)) & 0xfu;
    w[j / 4] |= (q0 | (q1 << 4)) << (8 * (j % 4));
  }
  uint8_t* p = dst + lane * kVBytes;
  if constexpr (kVBytes == 1) {
    p[0] = static_cast<uint8_t>(w[0]);
  } else if constexpr (kVBytes == 2) {
    *reinterpret_cast<uint16_t*>(p) = static_cast<uint16_t>(w[0]);
  } else if constexpr (kVBytes == 4) {
    *reinterpret_cast<uint32_t*>(p) = w[0];
  } else {
    static_assert(kVBytes == 8);
    reinterpret_cast<uint32_t*>(p)[0] = w[0];
    reinterpret_cast<uint32_t*>(p)[1] = w[1];
  }
  if ((lane & (kGroupLanes - 1)) == 0) {
    const int g = lane / kGroupLanes;
    const uint32_t sz =
        static_cast<uint32_t>(__builtin_bit_cast(uint16_t, s_h)) |
        (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, z_h)) << 16);
    meta_dst[g] = sz;
  }
}

__device__ __forceinline__ void store_idx4(void* __restrict__ dst_base,
                                           int64_t off, int fmt,
                                           const float (&y)[4],
                                           bool round_bf16_for_fp8) {
  if (fmt == kBf16) {
    store_bf16_vec<4>(reinterpret_cast<uint16_t*>(dst_base) + off, y);
  } else if (fmt == kFp8Fn) {
    store_fp8_vec<4, false>(reinterpret_cast<uint8_t*>(dst_base) + off, y, 1.0f,
                            round_bf16_for_fp8);
  } else {
    store_fp8_vec<4, true>(reinterpret_cast<uint8_t*>(dst_base) + off, y, 1.0f,
                           round_bf16_for_fp8);
  }
}

struct MainParams {
  const uint16_t* qkv;
  const uint16_t* q_norm_w;
  const uint16_t* k_norm_w;
  uint16_t* q_out;
  uint16_t* gate_out;
  void* cache;
  int64_t cache_sb;
  int64_t cache_st;
  int64_t cache_sh;
  IntPtr slots;
  CosSinPtr cs;
  IntPtr pos;
  int64_t pos_sa;
  int64_t pos_st;
  float eps;
  float k_scale;
  float v_scale;
  int64_t num_tokens;
  int main_hq;
  int main_hk;
  int main_page_size;
  int main_fmt;
  int mrope_h;
  int mrope_w;
  bool is_2d_pos;
};

struct IdxQParams {
  const uint16_t* q;
  int64_t q_st;
  const uint16_t* q_norm_w;
  void* q_out;
  int64_t q_out_st;
  int64_t q_out_sh;
  CosSinPtr cs;
  IntPtr pos;
  int64_t pos_sa;
  int64_t pos_st;
  float eps;
  int64_t num_tokens;
  int hq;
  int q_out_fmt;
  int mrope_h;
  int mrope_w;
  bool is_2d_pos;
};

struct IdxKParams {
  const uint16_t* k;
  int64_t k_st;
  const uint16_t* k_norm_w;
  uint16_t* state_cache;
  int64_t sc_sb;
  int64_t sc_st;
  IntPtr state_slots;
  const int32_t* state_table;
  int64_t state_table_sr;
  IntPtr query_start_loc;
  IntPtr logical_positions;
  IntPtr compressed_slots;
  const int32_t* k_work_metadata;
  void* compressed_cache;
  int64_t cc_sb;
  int64_t cc_st;
  CosSinPtr cs;
  IntPtr pos;
  int64_t pos_sa;
  int64_t pos_st;
  float eps;
  int64_t num_tokens;
  int64_t num_state_blocks;
  int64_t num_compressed_blocks;
  int64_t num_k_work;
  int compress_ratio;
  int state_size;
  int comp_page_size;
  int comp_fmt;
  int mrope_h;
  int mrope_w;
  bool is_2d_pos;
  bool is_k_mrope;
  bool cache_has_rope_pos;
};

template <int MainD>
__device__ __forceinline__ void qsa_prepare_main_wave(const MainParams& p,
                                                      int64_t main_pid,
                                                      int lane) {
  constexpr int kVec = MainD / kWave;
  constexpr int kRotLanes = kRotHalf / kVec;
  const int64_t total_heads = p.main_hq + p.main_hk;
  const int64_t token = main_pid / total_heads;
  const int head = static_cast<int>(main_pid - token * total_heads);
  const bool is_k = head >= p.main_hq;
  const int kv_head = head - p.main_hq;

  int64_t slot = -1;
  if (is_k) {
    slot = p.slots.load(token);
    if (slot < 0) return;
  }

  const uint16_t* row = p.qkv + token * (2 * total_heads * MainD);
  const uint16_t* src =
      is_k ? (row + static_cast<int64_t>(2 * p.main_hq + kv_head) * MainD)
           : (row + static_cast<int64_t>(2 * head) * MainD);
  const uint16_t* w_ptr = is_k ? p.k_norm_w : p.q_norm_w;

  float x[kVec];
  load_bf16_vec<kVec>(src + lane * kVec, x);

  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < kVec; ++i) sq = __builtin_fmaf(x[i], x[i], sq);
  const float sum_sq = group_sum<kWave>(sq);
  const float var = __fdiv_rn(sum_sq, static_cast<float>(MainD));
  const float inv_rms =
      __fdiv_rn(1.0f, __builtin_amdgcn_sqrtf(__fadd_rn(var, p.eps)));

  float w[kVec];
  load_bf16_vec<kVec>(w_ptr + lane * kVec, w);

  float y[kVec];
  float yr[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    y[i] = x[i] * inv_rms * (w[i] + 1.0f);
    yr[i] = bf16_round_f32(y[i]);
  }

  // Exchange rotary halves unconditionally under full wave EXEC.
  float partner[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    partner[i] = xor_shuffle_f32(yr[i], kRotLanes);
  }

  if (lane < 2 * kRotLanes) {
    const bool second = lane >= kRotLanes;
    const int rot0 = (second ? (lane - kRotLanes) : lane) * kVec;
    const int64_t pos_t = p.pos.load(token * p.pos_st);
    const int64_t pos_h =
        p.is_2d_pos ? p.pos.load(p.pos_sa + token * p.pos_st) : pos_t;
    const int64_t pos_w =
        p.is_2d_pos ? p.pos.load(2 * p.pos_sa + token * p.pos_st) : pos_t;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const int r = rot0 + i;
      int64_t pos = pos_t;
      if (p.is_2d_pos) {
        const int rmod = r % 3;
        if (rmod == 1 && r < 3 * p.mrope_h) {
          pos = pos_h;
        } else if (rmod == 2 && r < 3 * p.mrope_w) {
          pos = pos_w;
        }
      }
      const float c = p.cs.load(pos * kCosSinStride + r);
      const float s = p.cs.load(pos * kCosSinStride + kRotHalf + r);
      const float x1 = second ? partner[i] : yr[i];
      const float x2 = second ? yr[i] : partner[i];
      y[i] = second ? (x2 * c + x1 * s) : (x1 * c - x2 * s);
    }
  }

  if (!is_k) {
    const int64_t out_off = (token * p.main_hq + head) * MainD + lane * kVec;
    store_bf16_vec<kVec>(p.q_out + out_off, y);
    copy_bf16_vec<kVec>(p.gate_out + out_off, src + MainD + lane * kVec);
  } else {
    const int64_t blk = slot / p.main_page_size;
    const int64_t off = slot - blk * p.main_page_size;
    const int64_t dst_base =
        blk * p.cache_sb + off * p.cache_st + static_cast<int64_t>(kv_head) * p.cache_sh;
    const uint16_t* v_src =
        src + static_cast<int64_t>(p.main_hk) * MainD + lane * kVec;
    if (p.main_fmt == kBf16) {
      auto* dst16 = reinterpret_cast<uint16_t*>(p.cache) + dst_base;
      store_bf16_vec<kVec>(dst16 + lane * kVec, y);
      copy_bf16_vec<kVec>(dst16 + MainD + lane * kVec, v_src);
    } else if (p.main_fmt == kInt8Pth) {
      auto* dst8 = reinterpret_cast<int8_t*>(p.cache) + dst_base;
      float v[kVec];
      load_bf16_vec<kVec>(v_src, v);
      store_int8_pth_half<kVec>(dst8, reinterpret_cast<float*>(dst8 + MainD), y,
                                true, lane);
      store_int8_pth_half<kVec>(dst8 + MainD + 4,
                                reinterpret_cast<float*>(dst8 + 2 * MainD + 4),
                                v, false, lane);
    } else if (p.main_fmt == kK8V4Pth) {
      auto* dst8 = reinterpret_cast<uint8_t*>(p.cache) + dst_base;
      float v[kVec];
      load_bf16_vec<kVec>(v_src, v);
      store_int8_pth_half<kVec>(reinterpret_cast<int8_t*>(dst8),
                                reinterpret_cast<float*>(dst8 + MainD), y,
                                true, lane);
      store_v_u4_g64<MainD, kVec>(
          dst8 + MainD + 4,
          reinterpret_cast<uint32_t*>(dst8 + MainD + 4 + MainD / 2), v, lane);
    } else {
      auto* dst8 = reinterpret_cast<uint8_t*>(p.cache) + dst_base;
      float v[kVec];
      load_bf16_vec<kVec>(v_src, v);
      if (p.main_fmt == kFp8Fn) {
        store_fp8_vec<kVec, false>(dst8 + lane * kVec, y, p.k_scale, true);
        store_fp8_vec<kVec, false>(dst8 + MainD + lane * kVec, v, p.v_scale, false);
      } else {
        store_fp8_vec<kVec, true>(dst8 + lane * kVec, y, p.k_scale, true);
        store_fp8_vec<kVec, true>(dst8 + MainD + lane * kVec, v, p.v_scale, false);
      }
    }
  }
}

__device__ __forceinline__ void qsa_prepare_idx_q_wave(const IdxQParams& p,
                                                       int64_t q_pid,
                                                       int lane) {
  constexpr int kRotLanes = kRotHalf / kIdxVec;  // 8
  const int64_t token = q_pid / p.hq;
  const int head = static_cast<int>(q_pid - token * p.hq);

  float x[kIdxVec];
  load_bf16_vec<kIdxVec>(p.q + token * p.q_st + head * kIdxD + lane * kIdxVec, x);

  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < kIdxVec; ++i) sq = __builtin_fmaf(x[i], x[i], sq);
  const float sum_sq = group_sum<kWave>(sq);
  const float var = __fdiv_rn(sum_sq, static_cast<float>(kIdxD));
  const float rrms =
      __fdiv_rn(1.0f, __builtin_amdgcn_sqrtf(__fadd_rn(var, p.eps)));

  float w[kIdxVec];
  load_bf16_vec<kIdxVec>(p.q_norm_w + lane * kIdxVec, w);

  const bool cs_bf16 = (p.cs.f32 == nullptr);
  float y[kIdxVec];
#pragma unroll
  for (int i = 0; i < kIdxVec; ++i) {
    y[i] = x[i] * rrms * (w[i] + 1.0f);
    if (cs_bf16) y[i] = bf16_round_f32(y[i]);
  }

  float partner[kIdxVec];
#pragma unroll
  for (int i = 0; i < kIdxVec; ++i) {
    partner[i] = xor_shuffle_f32(y[i], kRotLanes);
  }

  if (lane < 2 * kRotLanes) {
    const bool second = lane >= kRotLanes;
    const int rot0 = (second ? (lane - kRotLanes) : lane) * kIdxVec;
    const int64_t pos_t = p.pos.load(token * p.pos_st);
    const int64_t pos_h =
        p.is_2d_pos ? p.pos.load(p.pos_sa + token * p.pos_st) : pos_t;
    const int64_t pos_w =
        p.is_2d_pos ? p.pos.load(2 * p.pos_sa + token * p.pos_st) : pos_t;
#pragma unroll
    for (int i = 0; i < kIdxVec; ++i) {
      const int r = rot0 + i;
      int64_t pos = pos_t;
      if (p.is_2d_pos) {
        const int rmod = r % 3;
        if (rmod == 1 && r < 3 * p.mrope_h) {
          pos = pos_h;
        } else if (rmod == 2 && r < 3 * p.mrope_w) {
          pos = pos_w;
        }
      }
      const float c = p.cs.load(pos * kCosSinStride + r);
      const float s = p.cs.load(pos * kCosSinStride + kRotHalf + r);
      const float r0 = second ? partner[i] : y[i];
      const float r1 = second ? y[i] : partner[i];
      y[i] = second ? (r1 * c + r0 * s) : (r0 * c - r1 * s);
    }
  }

  const int64_t dst_off = token * p.q_out_st + head * p.q_out_sh + lane * kIdxVec;
  store_idx4(p.q_out, dst_off, p.q_out_fmt, y, cs_bf16);
}

__device__ __forceinline__ void qsa_prepare_idx_k_wave(const IdxKParams& p,
                                                       int64_t pid,
                                                       int lane) {
  constexpr int kRotLanes = kRotHalf / kIdxVec;  // 8
  const int32_t request = p.k_work_metadata[pid * 2];
  const int32_t work_in_request = p.k_work_metadata[pid * 2 + 1];
  if (request < 0) return;

  const int64_t query_start = p.query_start_loc.load(request);
  const int64_t query_end = p.query_start_loc.load(request + 1);
  const int64_t query_len = query_end - query_start;
  if (query_len <= 0) return;

  const int64_t chunk_end = p.logical_positions.load(query_end - 1);
  const int64_t chunk_start = chunk_end - query_len + 1;
  const int64_t num_groups = floor_div_pos(chunk_end + 1, p.compress_ratio) -
                             floor_div_pos(chunk_start, p.compress_ratio);

  if (work_in_request < num_groups) {
    const int64_t first_boundary =
        floor_div_pos(chunk_start + p.compress_ratio, p.compress_ratio) *
            p.compress_ratio -
        1;
    const int64_t end_position =
        first_boundary + static_cast<int64_t>(work_in_request) * p.compress_ratio;
    const int64_t boundary_token = query_start + end_position - chunk_start;
    const bool valid_token = (boundary_token >= query_start) &&
                             (boundary_token < query_end) &&
                             (boundary_token < p.num_tokens);
    const int64_t compressed_slot =
        valid_token ? p.compressed_slots.load(boundary_token) : -1;
    const bool valid =
        valid_token && (compressed_slot >= 0) &&
        (compressed_slot < p.num_compressed_blocks * p.comp_page_size);

    if (valid) {
      const int64_t state_block =
          p.state_table[static_cast<int64_t>(request) * p.state_table_sr];
      const bool state_block_valid =
          (state_block >= 0) && (state_block < p.num_state_blocks);

      float sum[kIdxVec] = {0.0f, 0.0f, 0.0f, 0.0f};
      const int64_t first_position = end_position - (p.compress_ratio - 1);
      for (int g = 0; g < p.compress_ratio; ++g) {
        const int64_t src_pos = first_position + g;
        float v[kIdxVec];
        if (src_pos >= chunk_start) {
          const int64_t src_tok = query_start + src_pos - chunk_start;
          if (src_tok >= query_start && src_tok < query_end &&
              src_tok < p.num_tokens) {
            load_bf16_vec<kIdxVec>(p.k + src_tok * p.k_st + lane * kIdxVec, v);
#pragma unroll
            for (int i = 0; i < kIdxVec; ++i) sum[i] += v[i];
          }
        } else if (state_block_valid) {
          const int64_t ring_off = pos_mod(src_pos, p.state_size);
          load_bf16_vec<kIdxVec>(p.state_cache + state_block * p.sc_sb +
                                     ring_off * p.sc_st + lane * kIdxVec,
                                 v);
#pragma unroll
          for (int i = 0; i < kIdxVec; ++i) sum[i] += v[i];
        }
      }

      const float inv_r = __fdiv_rn(1.0f, static_cast<float>(p.compress_ratio));
      float pooled[kIdxVec];
#pragma unroll
      for (int i = 0; i < kIdxVec; ++i) {
        pooled[i] = bf16_round_f32(sum[i] * inv_r);
      }

      int64_t pos_t = first_position;
      int64_t pos_h = first_position;
      int64_t pos_w = first_position;
      if (p.cache_has_rope_pos) {
        if (first_position >= chunk_start) {
          const int64_t first_tok = query_start + first_position - chunk_start;
          if (first_tok >= query_start && first_tok < query_end &&
              first_tok < p.num_tokens) {
            pos_t = p.pos.load(first_tok * p.pos_st);
            pos_h = p.is_2d_pos ? p.pos.load(p.pos_sa + first_tok * p.pos_st)
                                : pos_t;
            pos_w = p.is_2d_pos
                        ? p.pos.load(2 * p.pos_sa + first_tok * p.pos_st)
                        : pos_t;
          } else {
            pos_t = pos_h = pos_w = 0;
          }
        } else if (state_block_valid) {
          const int64_t ring_off = pos_mod(first_position, p.state_size);
          const auto* tail = reinterpret_cast<const int64_t*>(
              p.state_cache + state_block * p.sc_sb + ring_off * p.sc_st + kIdxD);
          pos_t = tail[0];
          pos_h = tail[1];
          pos_w = tail[2];
        } else {
          pos_t = pos_h = pos_w = 0;
        }
      }

      float sq = 0.0f;
#pragma unroll
      for (int i = 0; i < kIdxVec; ++i) {
        sq = __builtin_fmaf(pooled[i], pooled[i], sq);
      }
      const float sum_sq = group_sum<kWave>(sq);
      const float var = __fdiv_rn(sum_sq, static_cast<float>(kIdxD));
      const float rrms =
          __fdiv_rn(1.0f, __builtin_amdgcn_sqrtf(__fadd_rn(var, p.eps)));

      float w[kIdxVec];
      load_bf16_vec<kIdxVec>(p.k_norm_w + lane * kIdxVec, w);

      const bool cs_bf16 = (p.cs.f32 == nullptr);
      float y[kIdxVec];
#pragma unroll
      for (int i = 0; i < kIdxVec; ++i) {
        y[i] = pooled[i] * rrms * (w[i] + 1.0f);
        if (cs_bf16) y[i] = bf16_round_f32(y[i]);
      }

      float partner[kIdxVec];
#pragma unroll
      for (int i = 0; i < kIdxVec; ++i) {
        partner[i] = xor_shuffle_f32(y[i], kRotLanes);
      }

      if (lane < 2 * kRotLanes) {
        const bool second = lane >= kRotLanes;
        const int rot0 = (second ? (lane - kRotLanes) : lane) * kIdxVec;
#pragma unroll
        for (int i = 0; i < kIdxVec; ++i) {
          const int r = rot0 + i;
          int64_t pos = pos_t;
          if (p.is_k_mrope) {
            const int rmod = r % 3;
            if (rmod == 1 && r < 3 * p.mrope_h) {
              pos = pos_h;
            } else if (rmod == 2 && r < 3 * p.mrope_w) {
              pos = pos_w;
            }
          }
          const float c = p.cs.load(pos * kCosSinStride + r);
          const float s = p.cs.load(pos * kCosSinStride + kRotHalf + r);
          const float r0 = second ? partner[i] : y[i];
          const float r1 = second ? y[i] : partner[i];
          y[i] = second ? (r1 * c + r0 * s) : (r0 * c - r1 * s);
        }
      }

      const int64_t c_blk = compressed_slot / p.comp_page_size;
      const int64_t c_row = compressed_slot - c_blk * p.comp_page_size;
      const int64_t dst_off = c_blk * p.cc_sb + c_row * p.cc_st + lane * kIdxVec;
      store_idx4(p.compressed_cache, dst_off, p.comp_fmt, y, cs_bf16);
    }
  }

  if (work_in_request == 0) {
    // Wait for all ring reads (both VMEM and SMEM scalar loads of the RoPE
    // position tail) in this wave to complete before overwriting the ring.
    asm volatile("" ::: "memory");
    __builtin_amdgcn_s_waitcnt(gfx11_waitcnt(0, 0x7, 0));

    const int64_t num_state_rows =
        query_len < p.state_size ? query_len : static_cast<int64_t>(p.state_size);
    const int64_t max_state_slot = p.num_state_blocks * p.state_size;
    for (int64_t state_offset = 0; state_offset < num_state_rows; ++state_offset) {
      const int64_t token = query_end - num_state_rows + state_offset;
      if (token < query_start || token >= query_end || token >= p.num_tokens) {
        continue;
      }
      const int64_t slot = p.state_slots.load(token);
      if (slot < 0 || slot >= max_state_slot) continue;
      const int64_t s_blk = slot / p.state_size;
      const int64_t s_row = slot - s_blk * p.state_size;
      uint16_t* state_row = p.state_cache + s_blk * p.sc_sb + s_row * p.sc_st;
      copy_bf16_vec<kIdxVec>(state_row + lane * kIdxVec,
                             p.k + token * p.k_st + lane * kIdxVec);
      if (p.cache_has_rope_pos && lane == 0) {
        const int64_t pos_t = p.pos.load(token * p.pos_st);
        const int64_t pos_h =
            p.is_2d_pos ? p.pos.load(p.pos_sa + token * p.pos_st) : pos_t;
        const int64_t pos_w =
            p.is_2d_pos ? p.pos.load(2 * p.pos_sa + token * p.pos_st) : pos_t;
        auto* tail = reinterpret_cast<int64_t*>(state_row + kIdxD);
        tail[0] = pos_t;
        tail[1] = pos_h;
        tail[2] = pos_w;
      }
    }
  }
}

constexpr int kWavesPerBlock = 4;

template <int MainD>
__global__ __launch_bounds__(kWavesPerBlock* kWave) void qsa_prepare_main_kernel(
    MainParams p, int64_t num_main_waves) {
  const int64_t pid =
      static_cast<int64_t>(blockIdx.x) * kWavesPerBlock + (threadIdx.x / kWave);
  if (pid >= num_main_waves) return;
  qsa_prepare_main_wave<MainD>(p, pid, threadIdx.x % kWave);
}

__global__ __launch_bounds__(kWavesPerBlock* kWave) void qsa_prepare_idx_q_kernel(
    IdxQParams p, int64_t num_q_waves) {
  const int64_t pid =
      static_cast<int64_t>(blockIdx.x) * kWavesPerBlock + (threadIdx.x / kWave);
  if (pid >= num_q_waves) return;
  qsa_prepare_idx_q_wave(p, pid, threadIdx.x % kWave);
}

__global__ __launch_bounds__(kWavesPerBlock* kWave) void qsa_prepare_idx_k_kernel(
    IdxKParams p) {
  const int64_t pid =
      static_cast<int64_t>(blockIdx.x) * kWavesPerBlock + (threadIdx.x / kWave);
  if (pid >= p.num_k_work) return;
  qsa_prepare_idx_k_wave(p, pid, threadIdx.x % kWave);
}

template <int MainD>
__global__ __launch_bounds__(kWave) void qsa_prepare_fused_kernel(
    MainParams mp, IdxQParams qp, IdxKParams kp, int64_t num_q_waves) {
  const int64_t pid = blockIdx.x;
  const int lane = threadIdx.x;
  const int64_t num_index = kp.num_k_work + num_q_waves;
  if (pid >= num_index) {
    qsa_prepare_main_wave<MainD>(mp, pid - num_index, lane);
  } else if (pid >= kp.num_k_work) {
    qsa_prepare_idx_q_wave(qp, pid - kp.num_k_work, lane);
  } else {
    qsa_prepare_idx_k_wave(kp, pid, lane);
  }
}

IntPtr make_int_ptr(const torch::Tensor& t, const char* name) {
  if (t.scalar_type() == at::kLong) return {t.data_ptr<int64_t>(), nullptr};
  TORCH_CHECK(t.scalar_type() == at::kInt,
              "qsa_prepare_bf16: ", name, " must be int32 or int64");
  return {nullptr, t.data_ptr<int32_t>()};
}

int parse_cache_fmt(at::ScalarType dt, const char* name) {
  if (dt == at::kBFloat16) return kBf16;
  if (dt == at::kFloat8_e4m3fn) return kFp8Fn;
  if (dt == at::kFloat8_e4m3fnuz) return kFp8Fnuz;
  TORCH_CHECK(false, "qsa_prepare_bf16: ", name,
              " must be bf16, float8_e4m3fn or float8_e4m3fnuz");
  return kBf16;
}

int parse_main_cache_fmt(at::ScalarType dt) {
  if (dt == at::kChar) return kInt8Pth;
  if (dt == at::kByte) return kK8V4Pth;
  return parse_cache_fmt(dt, "main_kv_cache");
}

template <int MainD>
void launch_prepare(const MainParams& mp, const IdxQParams& qp,
                    const IdxKParams& kp, int64_t num_q_waves,
                    int64_t num_main_waves, hipStream_t stream) {
  if (mp.num_tokens <= 64) {
    const int64_t total = kp.num_k_work + num_q_waves + num_main_waves;
    if (total > 0) {
      qsa_prepare_fused_kernel<MainD>
          <<<dim3(static_cast<uint32_t>(total)), kWave, 0, stream>>>(
              mp, qp, kp, num_q_waves);
    }
    return;
  }
  constexpr int kT = kWavesPerBlock * kWave;
  if (kp.num_k_work > 0) {
    const dim3 gk(static_cast<uint32_t>((kp.num_k_work + kWavesPerBlock - 1) /
                                        kWavesPerBlock));
    qsa_prepare_idx_k_kernel<<<gk, kT, 0, stream>>>(kp);
  }
  if (num_q_waves > 0) {
    const dim3 gq(static_cast<uint32_t>((num_q_waves + kWavesPerBlock - 1) /
                                        kWavesPerBlock));
    qsa_prepare_idx_q_kernel<<<gq, kT, 0, stream>>>(qp, num_q_waves);
  }
  if (num_main_waves > 0) {
    const dim3 gm(static_cast<uint32_t>((num_main_waves + kWavesPerBlock - 1) /
                                        kWavesPerBlock));
    qsa_prepare_main_kernel<MainD><<<gm, kT, 0, stream>>>(mp, num_main_waves);
  }
}

}  // namespace

void qsa_prepare_bf16(
    torch::Tensor& q_out, torch::Tensor& state_cache,
    torch::Tensor& compressed_cache, torch::Tensor& main_q_out,
    torch::Tensor& main_gate_out, torch::Tensor& main_kv_cache,
    const torch::Tensor& q, const torch::Tensor& k,
    const torch::Tensor& positions, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& q_norm_weight, const torch::Tensor& k_norm_weight,
    const torch::Tensor& state_slots, const torch::Tensor& state_block_table,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& logical_positions,
    const torch::Tensor& compressed_slots, const torch::Tensor& k_work_metadata,
    const torch::Tensor& main_qkv, const torch::Tensor& main_q_norm_weight,
    const torch::Tensor& main_k_norm_weight,
    const torch::Tensor& main_slot_mapping, double eps, double main_eps,
    double main_k_scale, double main_v_scale, int64_t compress_ratio,
    int64_t mrope_h, int64_t mrope_w, bool is_k_mrope,
    bool cache_has_rope_pos) {
  const auto dev = q.device();
  const int64_t num_tokens = q.size(0);
  if (num_tokens == 0) return;

  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 &&
                  k.scalar_type() == at::kBFloat16 &&
                  state_cache.scalar_type() == at::kBFloat16 &&
                  main_qkv.scalar_type() == at::kBFloat16 &&
                  main_q_out.scalar_type() == at::kBFloat16 &&
                  main_gate_out.scalar_type() == at::kBFloat16 &&
                  q_norm_weight.scalar_type() == at::kBFloat16 &&
                  k_norm_weight.scalar_type() == at::kBFloat16 &&
                  main_q_norm_weight.scalar_type() == at::kBFloat16 &&
                  main_k_norm_weight.scalar_type() == at::kBFloat16,
              "qsa_prepare_bf16: bf16 activations, weights and state_cache required");
  TORCH_CHECK(q_out.dim() == 3 && q_out.size(0) == num_tokens &&
                  q_out.size(2) == kIdxD && q_out.stride(2) == 1,
              "qsa_prepare_bf16: q_out must be [T, HQ, 128] with unit last stride");
  const int64_t hq = q_out.size(1);
  TORCH_CHECK(q.dim() == 2 && q.size(1) == hq * kIdxD && q.stride(1) == 1 &&
                  q.stride(0) % kIdxVec == 0 &&
                  reinterpret_cast<uintptr_t>(q.data_ptr()) % 8 == 0,
              "qsa_prepare_bf16: q must be [T, HQ*128], 8-byte aligned rows");
  TORCH_CHECK(k.dim() == 2 && k.size(0) == num_tokens && k.size(1) == kIdxD &&
                  k.stride(1) == 1 && k.stride(0) % kIdxVec == 0 &&
                  reinterpret_cast<uintptr_t>(k.data_ptr()) % 8 == 0,
              "qsa_prepare_bf16: k must be [T, 128], 8-byte aligned rows");

  const int q_out_fmt = parse_cache_fmt(q_out.scalar_type(), "q_out");
  const int comp_fmt =
      parse_cache_fmt(compressed_cache.scalar_type(), "compressed_cache");
  const int main_fmt = parse_main_cache_fmt(main_kv_cache.scalar_type());

  const int q_out_align = q_out_fmt == kBf16 ? 8 : 4;
  TORCH_CHECK(q_out.stride(0) % kIdxVec == 0 && q_out.stride(1) % kIdxVec == 0 &&
                  reinterpret_cast<uintptr_t>(q_out.data_ptr()) % q_out_align == 0,
              "qsa_prepare_bf16: q_out rows must be aligned for 4-element stores");

  TORCH_CHECK(cos_sin_cache.is_contiguous() && cos_sin_cache.size(-1) == kCosSinStride &&
                  (cos_sin_cache.scalar_type() == at::kFloat ||
                   cos_sin_cache.scalar_type() == at::kBFloat16),
              "qsa_prepare_bf16: cos_sin_cache must be contiguous fp32/bf16 [..., 64]");
  TORCH_CHECK(q_norm_weight.is_contiguous() && q_norm_weight.numel() == kIdxD &&
                  reinterpret_cast<uintptr_t>(q_norm_weight.data_ptr()) % 8 == 0 &&
                  k_norm_weight.is_contiguous() && k_norm_weight.numel() == kIdxD &&
                  reinterpret_cast<uintptr_t>(k_norm_weight.data_ptr()) % 8 == 0,
              "qsa_prepare_bf16: indexer norm weights must be contiguous bf16 [128]");

  TORCH_CHECK(state_cache.dim() == 4 && state_cache.stride(3) == 1 &&
                  state_cache.stride(0) % kIdxVec == 0 &&
                  state_cache.stride(1) % kIdxVec == 0 &&
                  reinterpret_cast<uintptr_t>(state_cache.data_ptr()) % 8 == 0 &&
                  state_cache.size(3) >= (cache_has_rope_pos ? kIdxD + 12 : kIdxD),
              "qsa_prepare_bf16: invalid state_cache layout or alignment");
  const int comp_align = comp_fmt == kBf16 ? 8 : 4;
  TORCH_CHECK(compressed_cache.dim() == 4 && compressed_cache.size(3) == kIdxD &&
                  compressed_cache.stride(3) == 1 &&
                  compressed_cache.stride(0) % kIdxVec == 0 &&
                  compressed_cache.stride(1) % kIdxVec == 0 &&
                  reinterpret_cast<uintptr_t>(compressed_cache.data_ptr()) % comp_align == 0,
              "qsa_prepare_bf16: invalid compressed_cache layout or alignment");
  TORCH_CHECK(k_work_metadata.dim() == 2 && k_work_metadata.size(1) == 2 &&
                  k_work_metadata.scalar_type() == at::kInt &&
                  k_work_metadata.is_contiguous(),
              "qsa_prepare_bf16: k_work_metadata must be contiguous int32 [N, 2]");
  TORCH_CHECK(state_block_table.dim() == 2 &&
                  state_block_table.scalar_type() == at::kInt,
              "qsa_prepare_bf16: state_block_table must be 2D int32");
  TORCH_CHECK(compress_ratio >= 1, "qsa_prepare_bf16: compress_ratio must be >= 1");

  TORCH_CHECK(main_kv_cache.dim() == 4 && main_kv_cache.stride(3) == 1 &&
                  (main_kv_cache.size(3) % 2) == 0,
              "qsa_prepare_bf16: main_kv_cache must be [B, P, HK, packed_row]");
  const int64_t main_row = main_kv_cache.size(3);
  int64_t main_d = 0;
  if (main_fmt == kInt8Pth) {
    main_d = main_row / 2 - 4;
  } else if (main_fmt == kK8V4Pth) {
    if (main_row == 104) main_d = 64;
    else if (main_row == 204) main_d = 128;
    else if (main_row == 404) main_d = 256;
    else if (main_row == 804) main_d = 512;
  } else {
    main_d = main_row / 2;
  }
  TORCH_CHECK(main_d == 64 || main_d == 128 || main_d == 256 || main_d == 512,
              "qsa_prepare_bf16: main_head_dim must be 64, 128, 256 or 512");
  const int64_t main_hk = main_kv_cache.size(2);
  const int64_t main_hq = main_q_out.size(1);
  const int64_t main_vec = main_d / kWave;
  const bool main_packed_pth = (main_fmt == kInt8Pth || main_fmt == kK8V4Pth);
  const int main_bf16_align = static_cast<int>(std::min<int64_t>(16, main_vec * 2));
  const int main_cache_align =
      main_packed_pth
          ? 4
          : static_cast<int>(
                std::min<int64_t>(16, main_vec * (main_fmt == kBf16 ? 2 : 1)));
  const int64_t main_stride_align = main_packed_pth ? 4 : main_vec;

  TORCH_CHECK(main_qkv.dim() == 2 && main_qkv.size(0) == num_tokens &&
                  main_qkv.size(1) == 2 * (main_hq + main_hk) * main_d &&
                  main_qkv.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(main_qkv.data_ptr()) % main_bf16_align == 0,
              "qsa_prepare_bf16: main_qkv must be contiguous [T, 2*(HQ+HK)*MAIN_D]");
  TORCH_CHECK(main_q_out.dim() == 3 && main_q_out.size(0) == num_tokens &&
                  main_q_out.size(2) == main_d && main_q_out.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(main_q_out.data_ptr()) % main_bf16_align == 0,
              "qsa_prepare_bf16: main_q_out must be contiguous [T, MAIN_HQ, MAIN_D]");
  TORCH_CHECK(main_gate_out.sizes() == main_q_out.sizes() &&
                  main_gate_out.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(main_gate_out.data_ptr()) % main_bf16_align == 0,
              "qsa_prepare_bf16: main_gate_out must be contiguous [T, MAIN_HQ, MAIN_D]");
  TORCH_CHECK(main_q_norm_weight.is_contiguous() && main_q_norm_weight.numel() == main_d &&
                  reinterpret_cast<uintptr_t>(main_q_norm_weight.data_ptr()) % main_bf16_align == 0 &&
                  main_k_norm_weight.is_contiguous() && main_k_norm_weight.numel() == main_d &&
                  reinterpret_cast<uintptr_t>(main_k_norm_weight.data_ptr()) % main_bf16_align == 0,
              "qsa_prepare_bf16: main norm weights must be contiguous bf16 [MAIN_D]");
  TORCH_CHECK(main_kv_cache.stride(0) % main_stride_align == 0 &&
                  main_kv_cache.stride(1) % main_stride_align == 0 &&
                  main_kv_cache.stride(2) % main_stride_align == 0 &&
                  reinterpret_cast<uintptr_t>(main_kv_cache.data_ptr()) % main_cache_align == 0,
              "qsa_prepare_bf16: main_kv_cache strides/pointer must be vector-aligned");

  const bool is_2d_pos = positions.dim() == 2;
  int64_t pos_sa = 0, pos_st = 0;
  if (is_2d_pos) {
    TORCH_CHECK(positions.size(0) == 3 && positions.size(1) >= num_tokens,
                "qsa_prepare_bf16: 2D positions must be [3, >=T]");
    pos_sa = positions.stride(0);
    pos_st = positions.stride(1);
  } else {
    TORCH_CHECK(positions.dim() == 1 && positions.size(0) >= num_tokens,
                "qsa_prepare_bf16: 1D positions must be [>=T]");
    pos_st = positions.stride(0);
  }
  TORCH_CHECK(state_slots.dim() == 1 && state_slots.stride(0) == 1 &&
                  state_slots.size(0) >= num_tokens &&
                  compressed_slots.dim() == 1 && compressed_slots.stride(0) == 1 &&
                  compressed_slots.size(0) >= num_tokens &&
                  main_slot_mapping.dim() == 1 && main_slot_mapping.stride(0) == 1 &&
                  main_slot_mapping.size(0) >= num_tokens &&
                  logical_positions.dim() == 1 && logical_positions.stride(0) == 1 &&
                  logical_positions.size(0) >= num_tokens &&
                  query_start_loc.dim() == 1 && query_start_loc.stride(0) == 1,
              "qsa_prepare_bf16: slot and metadata vectors must be contiguous 1D");

  const IntPtr pos_ptr = make_int_ptr(positions, "positions");
  const CosSinPtr cs_ptr =
      cos_sin_cache.scalar_type() == at::kFloat
          ? CosSinPtr{cos_sin_cache.data_ptr<float>(), nullptr}
          : CosSinPtr{nullptr,
                      reinterpret_cast<const uint16_t*>(cos_sin_cache.data_ptr())};

  MainParams mp{};
  mp.qkv = reinterpret_cast<const uint16_t*>(main_qkv.data_ptr());
  mp.q_norm_w = reinterpret_cast<const uint16_t*>(main_q_norm_weight.data_ptr());
  mp.k_norm_w = reinterpret_cast<const uint16_t*>(main_k_norm_weight.data_ptr());
  mp.q_out = reinterpret_cast<uint16_t*>(main_q_out.data_ptr());
  mp.gate_out = reinterpret_cast<uint16_t*>(main_gate_out.data_ptr());
  mp.cache = main_kv_cache.data_ptr();
  mp.cache_sb = main_kv_cache.stride(0);
  mp.cache_st = main_kv_cache.stride(1);
  mp.cache_sh = main_kv_cache.stride(2);
  mp.slots = make_int_ptr(main_slot_mapping, "main_slot_mapping");
  mp.cs = cs_ptr;
  mp.pos = pos_ptr;
  mp.pos_sa = pos_sa;
  mp.pos_st = pos_st;
  mp.eps = static_cast<float>(main_eps);
  mp.k_scale = static_cast<float>(main_k_scale);
  mp.v_scale = static_cast<float>(main_v_scale);
  mp.num_tokens = num_tokens;
  mp.main_hq = static_cast<int>(main_hq);
  mp.main_hk = static_cast<int>(main_hk);
  mp.main_page_size = static_cast<int>(main_kv_cache.size(1));
  mp.main_fmt = main_fmt;
  mp.mrope_h = static_cast<int>(mrope_h);
  mp.mrope_w = static_cast<int>(mrope_w);
  mp.is_2d_pos = is_2d_pos;

  IdxQParams qp{};
  qp.q = reinterpret_cast<const uint16_t*>(q.data_ptr());
  qp.q_st = q.stride(0);
  qp.q_norm_w = reinterpret_cast<const uint16_t*>(q_norm_weight.data_ptr());
  qp.q_out = q_out.data_ptr();
  qp.q_out_st = q_out.stride(0);
  qp.q_out_sh = q_out.stride(1);
  qp.cs = cs_ptr;
  qp.pos = pos_ptr;
  qp.pos_sa = pos_sa;
  qp.pos_st = pos_st;
  qp.eps = static_cast<float>(eps);
  qp.num_tokens = num_tokens;
  qp.hq = static_cast<int>(hq);
  qp.q_out_fmt = q_out_fmt;
  qp.mrope_h = static_cast<int>(mrope_h);
  qp.mrope_w = static_cast<int>(mrope_w);
  qp.is_2d_pos = is_2d_pos;

  IdxKParams kp{};
  kp.k = reinterpret_cast<const uint16_t*>(k.data_ptr());
  kp.k_st = k.stride(0);
  kp.k_norm_w = reinterpret_cast<const uint16_t*>(k_norm_weight.data_ptr());
  kp.state_cache = reinterpret_cast<uint16_t*>(state_cache.data_ptr());
  kp.sc_sb = state_cache.stride(0);
  kp.sc_st = state_cache.stride(1);
  kp.state_slots = make_int_ptr(state_slots, "state_slots");
  kp.state_table = state_block_table.data_ptr<int32_t>();
  kp.state_table_sr = state_block_table.stride(0);
  kp.query_start_loc = make_int_ptr(query_start_loc, "query_start_loc");
  kp.logical_positions = make_int_ptr(logical_positions, "logical_positions");
  kp.compressed_slots = make_int_ptr(compressed_slots, "compressed_slots");
  kp.k_work_metadata = k_work_metadata.data_ptr<int32_t>();
  kp.compressed_cache = compressed_cache.data_ptr();
  kp.cc_sb = compressed_cache.stride(0);
  kp.cc_st = compressed_cache.stride(1);
  kp.cs = cs_ptr;
  kp.pos = pos_ptr;
  kp.pos_sa = pos_sa;
  kp.pos_st = pos_st;
  kp.eps = static_cast<float>(eps);
  kp.num_tokens = num_tokens;
  kp.num_state_blocks = state_cache.size(0);
  kp.num_compressed_blocks = compressed_cache.size(0);
  kp.num_k_work = k_work_metadata.size(0);
  kp.compress_ratio = static_cast<int>(compress_ratio);
  kp.state_size = static_cast<int>(state_cache.size(1));
  kp.comp_page_size = static_cast<int>(compressed_cache.size(1));
  kp.comp_fmt = comp_fmt;
  kp.mrope_h = static_cast<int>(mrope_h);
  kp.mrope_w = static_cast<int>(mrope_w);
  kp.is_2d_pos = is_2d_pos;
  kp.is_k_mrope = is_k_mrope;
  kp.cache_has_rope_pos = cache_has_rope_pos;

  const int64_t num_q_waves = num_tokens * hq;
  const int64_t num_main_waves = num_tokens * (main_hq + main_hk);

  const c10::DeviceGuard guard(dev);
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  if (main_d == 256) {
    launch_prepare<256>(mp, qp, kp, num_q_waves, num_main_waves, stream);
  } else if (main_d == 128) {
    launch_prepare<128>(mp, qp, kp, num_q_waves, num_main_waves, stream);
  } else if (main_d == 64) {
    launch_prepare<64>(mp, qp, kp, num_q_waves, num_main_waves, stream);
  } else {
    launch_prepare<512>(mp, qp, kp, num_q_waves, num_main_waves, stream);
  }
}

}  // namespace strix
