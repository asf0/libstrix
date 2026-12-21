// SPDX-License-Identifier: Apache-2.0
// W8A16 skinny GEMM for decode (M <= 8): uint8b128 weights [N, K], per-channel
// or per-group (g = 128) scales, bf16/fp16 activations.
// Moved from the asf0/strix-vllm fork (csrc/rocm/skinny_gemms_int8.cu), itself derived
// from vLLM's csrc/rocm/skinny_gemms.cu (Apache-2.0, vLLM contributors).
#include <assert.h>
#include <torch/all.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>  // std::in_range

#include "../strix_common.h"  // barrier()
#include "w8a16_skinny_plan.h"

namespace strix {



// Combined RDNA macro (gfx11 + gfx12) - both use 32-wide wavefronts
#if defined(__GFX11__) || defined(__GFX12__)
  #define __HIP__GFX1X__
#endif

// The decode tuning and the deep-K routing below were swept on gfx115x and are
// kept to it: the rest of gfx11 and gfx12 also compile this kernel, and keep
// the behaviour and the K * N bound they had.
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
    defined(__gfx1153__)
  #define __HIP__GFX115X__
#endif

#define LDS_SIZE 64 * 1024

static constexpr int get_lds_size_int8() { return 64 * 1024; }

// Host-side twin of __HIP__GFX115X__, for the tuple choices the dispatch makes.
static bool on_gfx115x_int8() {
  static const bool result = [] {
    const auto* dprops = at::cuda::getCurrentDeviceProperties();
    return std::string(dprops->gcnArchName).find("gfx115") != std::string::npos;
  }();
  return result;
}

static bool on_gfx1x_int8() {
  static const bool result = [] {
    const std::string arch(
        at::cuda::getCurrentDeviceProperties()->gcnArchName);
    return arch.find("gfx11") != std::string::npos ||
           arch.find("gfx12") != std::string::npos;
  }();
  return result;
}

#if defined(NDEBUG)
  #undef NDEBUG
  #define UNREACHABLE_CODE assert(false);
  #define NDEBUG
#else
  #define UNREACHABLE_CODE assert(false);
#endif

template <typename T>
__device__ __forceinline__ float __s2float8(T v);

template <>
__device__ __forceinline__ float __s2float8(half v) {
  return __half2float(v);
}

template <>
__device__ __forceinline__ float __s2float8(__hip_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T __float2s8(float v);

template <>
__device__ __forceinline__ half __float2s8(float v) {
  return __float2half(v);
}

template <>
__device__ __forceinline__ __hip_bfloat16 __float2s8(float v) {
  return __float2bfloat16(v);
}

template <typename T>
__device__ __forceinline__ T loadnt8(T* addr) {
  return __builtin_nontemporal_load(addr);
}

template <typename T>
struct scalar8 {};

template <>
struct scalar8<c10::Half> {
  using type = half;
};

template <>
struct scalar8<c10::BFloat16> {
  using type = __hip_bfloat16;
};

// Packed dot2 with fp32 accumulation, in the activation's own dtype. gfx11 and
// gfx12 have both v_dot2_f32_f16 and v_dot2_f32_bf16, so a bf16 activation is
// staged in LDS as bf16 and dotted as bf16: nothing rounds through fp16, so an
// activation past the fp16 range (|v| > 65504) stays exact.
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));

template <typename scalar_t>
__device__ __forceinline__ float dot2c8(float acc, uint32_t a, uint32_t w);

template <>
__device__ __forceinline__ float dot2c8<half>(float acc, uint32_t a, uint32_t w) {
  return __builtin_amdgcn_fdot2(*((half2*)(&a)), *((half2*)(&w)), acc, false);
}

template <>
__device__ __forceinline__ float dot2c8<__hip_bfloat16>(float acc, uint32_t a,
                                                        uint32_t w) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a),
                                         __builtin_bit_cast(bf16x2, w), acc,
                                         false);
}

// DPP-based wave32 reduction for GFX1X (matches skinny_gemms_int4.cu).
#if defined(__HIP__GFX1X__)
  #define REDUCE_SUM_DPP_WAVE32_8(val)                                      \
    do {                                                                    \
      val += __builtin_amdgcn_mov_dpp(val, 0x118, 0xf, 0xf, 1); /* shr8  */ \
      val += __builtin_amdgcn_mov_dpp(val, 0x114, 0xf, 0xf, 1); /* shr4  */ \
      val += __builtin_amdgcn_mov_dpp(val, 0x112, 0xf, 0xf, 1); /* shr2  */ \
      val += __builtin_amdgcn_mov_dpp(val, 0x111, 0xf, 0xf, 1); /* shr1  */ \
      val += __shfl_xor(val, 16);                                           \
    } while (0)
#endif

__device__ inline unsigned int min__8(uint32_t a, uint32_t b) {
  return min(a, b);
}

// Unpacks eight biased uint8b128 bytes (raw = signed_int8 + 128) in a, b into
// four bf16x2 words in o[0..3]. Unlike strix::q8x8_to_bf16 (signed int8), the
// bytes are already biased by +128 so no 0x80808080 XOR is applied.
__device__ __forceinline__ void u8b128x8_to_bf16(uint32_t a, uint32_t b,
                                                 uint32_t (&o)[4]) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t w = i ? b : a;
    const float f0 = static_cast<float>(w & 0xffu) - 128.f;
    const float f1 = static_cast<float>((w >> 8) & 0xffu) - 128.f;
    const float f2 = static_cast<float>((w >> 16) & 0xffu) - 128.f;
    const float f3 = static_cast<float>(w >> 24) - 128.f;
    o[2 * i] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0),
                                     0x07060302u);
    o[2 * i + 1] = __builtin_amdgcn_perm(__float_as_uint(f3),
                                         __float_as_uint(f2), 0x07060302u);
  }
}

// The 0x6400 magic turns two raw bytes into fp16 lanes (1024 + byte); each
// lane then has 1152 = 1024 + 128 subtracted, recovering the signed int8
// value of uint8b128 storage: raw - 128 in [-128, 127], exact in fp16.
[[maybe_unused]] constexpr uint32_t MAGIC_BIAS_8 = 0x64806480u;  // fp16(1152)

// LDS staging: activations are kept in their own dtype (fp16 or bf16, never
// converted). Laid out piece-major within a block of THRDS lanes
// (see skinny_gemms_int4.cu ACT_LDS_PIECE) so 16-byte LDS accesses tile the
// banks instead of colliding every fourth lane.
constexpr uint32_t ACT_LDS_PIECE8 = 8;  // halves per 16-byte LDS access
struct alignas(16) lds_piece8 {
  float f[ACT_LDS_PIECE8 / 2];
};

// One 16-byte piece (8 elements): a straight copy, whatever the activation
// dtype (a bf16 activation is never rounded through fp16).
template <typename scalar_t>
__device__ __forceinline__ void copy_piece8_one(lds_piece8* dst,
                                                const scalar_t* src) {
  *dst = *(const lds_piece8*)src;
}

// Copies A[kBase, kBase + chunkSpan) of every activation row into a
// KFIT-strided LDS band, in the activation's own dtype. The caller owns the
// barriers. Requires K % A_CHUNK == 0, which the host checks.
template <typename scalar_t, int THRDS, int A_CHUNK, int N, uint32_t KFIT>
__device__ __forceinline__ void load_act_chunk_into_lds8(
    scalar_t* s, const scalar_t* __restrict__ A, const int K, const uint32_t kBase,
    const uint32_t chunkSpan, const int _WvPrGrp) {
  const uint32_t span = min__8(chunkSpan, static_cast<uint32_t>(K) - kBase);
  const uint32_t step = THRDS * A_CHUNK * _WvPrGrp;
  const uint32_t off = (threadIdx.y * THRDS + threadIdx.x) * A_CHUNK;
  for (uint32_t k = 0; k < span; k += step) {
    uint32_t k_in = k + off;
    if (k_in >= span) break;
    // k is a multiple of THRDS * A_CHUNK, so the block base is
    // k + threadIdx.y * (THRDS * A_CHUNK); this thread owns lane
    // threadIdx.x of it.
    const uint32_t blk = k + threadIdx.y * (THRDS * A_CHUNK);
#pragma unroll
    for (int n = 0; n < N; n++) {
      const scalar_t* src = reinterpret_cast<const scalar_t*>(
          __builtin_assume_aligned(
              &A[static_cast<uint32_t>(K) * n + kBase + k_in], 16));
      lds_piece8* dst = (lds_piece8*)__builtin_assume_aligned(
          &s[n * KFIT + blk + threadIdx.x * ACT_LDS_PIECE8], 16);
#pragma unroll
      for (uint32_t p = 0; p < A_CHUNK / ACT_LDS_PIECE8; p++) {
        // Piece-major within the block (piece p of lane i at p * THRDS + i),
        // matching the compute body's reads.
        copy_piece8_one<scalar_t>(&dst[p * THRDS],
                                  src + p * ACT_LDS_PIECE8);
      }
    }
  }
}

// W8A16 skinny GEMM kernel: uint8 weights (uint8b128 storage, one byte per
// element, [M, K] rows), fp16/bf16 activations, per-channel or per-group
// scales. Targets the "sml" case, where the activation fits in LDS in its own
// dtype, and with CHUNKED the deep-K case, where it is staged there a chunk at
// a time. A_CHUNK: K-elements per thread per step. GROUP_SIZE: 0 = per-channel
// scale [M], >0 = per-group scale [M, K/GROUP_SIZE]; GROUP_SIZE % A_CHUNK ==
// 0 required when GROUP_SIZE > 0, so one thread chunk never straddles a
// group. B_row_stride_bytes is the per-row byte stride of the weights.
// CHUNKED walks K in LDS-sized chunks so all N activation rows stay in LDS
// even when K * N exceeds it. LDS_LEN is a template parameter so the band
// stride is constant and folds into the LDS address immediate.
#if defined(__HIP__GFX1X__)
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N, int GROUP_SIZE = 0, bool CHUNKED = false,
          uint32_t LDS_LEN = LDS_SIZE / 2>
__global__ void __launch_bounds__(WvPrGrp* THRDS)
    wvSplitK_int8_hf_sml_(const int K, const int M, const int Bx, const int By,
                          const uint8_t* B_packed,
                          const scalar_t* __restrict__ A,
                          const scalar_t* scale,
                          const scalar_t* __restrict__ BIAS, scalar_t* C,
                          const int _WvPrGrp, const int CuCount,
                          const int group_stride,
                          const int B_row_stride_bytes) {
  constexpr int max_lds_len = LDS_LEN;
  static_assert(std::is_same_v<scalar_t, half> ||
                    std::is_same_v<scalar_t, __hip_bfloat16>,
                "w8a16_skinny_gemm stages fp16 or bf16 activations");

  union bigTypeA {
    scalar_t e[A_CHUNK];   // the activation elements, as staged in LDS
    float f[A_CHUNK / 2];  // the same bits two at a time, for the packed dot2
  };

  union bigTypeW {
    uint8_t b[A_CHUNK];
    uint32_t u32[A_CHUNK / 4];
  };

  __shared__ scalar_t s[max_lds_len];

  [[maybe_unused]] const half2 magic_bias2 = *(const half2*)&MAGIC_BIAS_8;
  // CHUNKED fills s[] per chunk instead, and needs the waves above _WvPrGrp
  // gone before the first barrier: s_barrier is untagged on gfx11, so a wave
  // parked at a barrier it does not own would satisfy a reload barrier.
  if constexpr (!CHUNKED) {
    for (uint32_t k = 0; k < min__8(K * N, max_lds_len);
         k += THRDS * WvPrGrp * A_CHUNK) {
      uint32_t k_in = k + ((threadIdx.y * THRDS + threadIdx.x) * A_CHUNK);

      if (k_in >= min__8(K * N, max_lds_len)) break;

#pragma unroll
      for (uint32_t p = 0; p < A_CHUNK / ACT_LDS_PIECE8; p++) {
        lds_piece8 piece;
        copy_piece8_one<scalar_t>(&piece, &A[k_in + p * ACT_LDS_PIECE8]);
        *((lds_piece8*)(&s[k_in + p * ACT_LDS_PIECE8])) = piece;
      }
    }
    strix::barrier();
  }

  if (threadIdx.y >= _WvPrGrp) return;

  uint32_t m = (blockIdx.x * _WvPrGrp + (threadIdx.y % _WvPrGrp)) * YTILE;

  // Per-row LDS band stride for CHUNKED, a whole number of K_STEP steps.
  constexpr uint32_t K_STEP = THRDS * A_CHUNK * UNRL;
  constexpr uint32_t kFit = (LDS_LEN / N) - (LDS_LEN / N) % K_STEP;
  static_assert(!CHUNKED || kFit >= K_STEP,
                "CHUNKED needs at least one K_STEP of LDS per activation row");
  static_assert(!CHUNKED || static_cast<uint64_t>(kFit) * N <= LDS_LEN,
                "CHUNKED LDS band overruns s[]");
  [[maybe_unused]] uint32_t kBase = 0;

  // How much is copied per chunk need not be the band stride; spread K evenly
  // instead, still in whole K_STEP steps so a chunk boundary falls between
  // two k1 iterations.
  [[maybe_unused]] uint32_t chunkSpan = kFit;
  if constexpr (CHUNKED) {
    const uint32_t n_chunks = (static_cast<uint32_t>(K) + kFit - 1) / kFit;
    const uint32_t even = (static_cast<uint32_t>(K) + n_chunks - 1) / n_chunks;
    chunkSpan = (even + K_STEP - 1) / K_STEP * K_STEP;
  }

  // Live waves must run the m loop the same number of times or they stop
  // arriving at the reload barriers. The M % YTILE ragged case is routed to
  // CHUNKED by the host dispatch (or to YTILE = 1), so m tiles never straddle
  // the M boundary when writes happen.
  uint32_t mEnd = M;
  if constexpr (CHUNKED) {
    const uint32_t YW = YTILE * _WvPrGrp;
    mEnd = (M % YW == 0) ? M : (M - M % YW + YW);
  }

  [[maybe_unused]] const int num_groups = (GROUP_SIZE > 0) ? group_stride : 0;

  float sum[N][YTILE];

  while (m < mEnd) {
    for (int i = 0; i < YTILE; i++)
      for (int n = 0; n < N; n++) sum[n][i] = 0;

    bigTypeW bigB[YTILE][UNRL];

    // Whole K_STEP blocks take the unchecked path, where the UNRL weight
    // loads clause together; only the ragged tail pays the check.
    auto k_load = [&](auto CHECK_T, bigTypeW(&bigB)[YTILE][UNRL], uint32_t k1) {
      constexpr bool CHECK = decltype(CHECK_T)::value;
#pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        if constexpr (CHECK) {
          if (k_ >= K) break;
        }

#pragma unroll
        for (int y = 0; y < YTILE; y++) {
          const uint32_t* src = (const uint32_t*)(
              &B_packed[(m + y) * B_row_stride_bytes + k_]);
#pragma unroll
          for (int i = 0; i < A_CHUNK / 4; i++)
            bigB[y][k2].u32[i] = loadnt8((uint32_t*)(&src[i]));
        }
      }
    };

    auto k_compute = [&](auto CHECK_T, const bigTypeW(&bigB)[YTILE][UNRL],
                         uint32_t k1) {
      constexpr bool CHECK = decltype(CHECK_T)::value;

#pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        if constexpr (CHECK) {
          if (k_ >= K) break;
        }

        bigTypeA bigA[N];
        for (int n = 0; n < N; n++) {
          // Only the LDS address is chunk-relative; the scale lookup below
          // stays on the absolute k_.
          if constexpr (CHUNKED) {
            const lds_piece8* src =
                (const lds_piece8*)__builtin_assume_aligned(
                    &s[kFit * n + (k - kBase) + threadIdx.x * ACT_LDS_PIECE8],
                    16);
            auto* dst = reinterpret_cast<lds_piece8*>(&bigA[n]);
#pragma unroll
            for (uint32_t p = 0; p < A_CHUNK / ACT_LDS_PIECE8; p++)
              dst[p] = src[p * THRDS];
          } else {
            bigA[n] = *((const bigTypeA*)(&(s[k_ + K * n])));
          }
        }

#pragma unroll
        for (int y = 0; y < YTILE; y++) {
          [[maybe_unused]] float row_scale = 0.0f;
          if constexpr (GROUP_SIZE > 0) {
            const int group_pos = (m + y) * num_groups + k_ / GROUP_SIZE;
            row_scale = __s2float8(scale[group_pos]);
          }

          // The weight bytes as packed fp16 / bf16 pairs.
          uint32_t wd[2 * (A_CHUNK / 4)];
          if constexpr (std::is_same_v<scalar_t, half>) {
#pragma unroll
            for (uint32_t w = 0; w < A_CHUNK / 4; w++) {
              uint32_t qa = bigB[y][k2].u32[w];

              // Per-byte fp16 lanes: lane0 = 0x6400 | byte0 at bits 0-7,
              // lane1 = 0x6400 | byte1 shifted from bits 8-15 into 16-23.
              // One word covers elements k..k+3 in consecutive halves; the
              // group scale is applied at the chunk accumulate below (the
              // int4 sibling's structure: raw values only in the dot).
              uint32_t lo = 0x64006400u | (qa & 0x000000FFu) |
                            ((qa << 8) & 0x00FF0000u);
              uint32_t hi = 0x64006400u | ((qa >> 16) & 0x000000FFu) |
                            ((qa & 0xFF000000u) >> 8);
              *(half2*)(&wd[2 * w]) = __hsub2(*(half2*)(&lo), magic_bias2);
              *(half2*)(&wd[2 * w + 1]) = __hsub2(*(half2*)(&hi), magic_bias2);
            }
          } else {
            // bf16: q8x8_to_bf16 (strix_common.h) decodes two bytes per
            // v_perm_b32 from the biased ubyte convert - byte u = x + 128 is
            // the exact integer float whose upper 16 bits are its bf16, so
            // the result is exact for every value in [-128, 127] with no
            // fp16 lane in between.
            static_assert(A_CHUNK % 8 == 0,
                          "the bf16 weight decode packs two words at a time");
#pragma unroll
            for (uint32_t w = 0; w < A_CHUNK / 4; w += 2) {
              uint32_t q[4];
              u8b128x8_to_bf16(bigB[y][k2].u32[w], bigB[y][k2].u32[w + 1], q);
              wd[2 * w] = q[0];
              wd[2 * w + 1] = q[1];
              wd[2 * w + 2] = q[2];
              wd[2 * w + 3] = q[3];
            }
          }

#pragma unroll
          for (int n = 0; n < N; n++) {
            float partial = 0;
#pragma unroll
            for (uint32_t w = 0; w < A_CHUNK / 4; w++) {
              partial += dot2c8<scalar_t>(
                  0.0f, __builtin_bit_cast(uint32_t, bigA[n].f[2 * w]),
                  wd[2 * w]);
              partial += dot2c8<scalar_t>(
                  0.0f, __builtin_bit_cast(uint32_t, bigA[n].f[2 * w + 1]),
                  wd[2 * w + 1]);
            }

            if constexpr (GROUP_SIZE > 0) {
              sum[n][y] += partial * row_scale;
            } else {
              sum[n][y] += partial;
            }
          }
        }
      }
    };

    if constexpr (CHUNKED) {
      const uint32_t K_whole = K - (K % K_STEP);
      for (uint32_t kb = 0; kb < static_cast<uint32_t>(K); kb += chunkSpan) {
        strix::barrier();
        load_act_chunk_into_lds8<scalar_t, THRDS, A_CHUNK, N, kFit>(
            s, A, K, kb, chunkSpan, _WvPrGrp);
        strix::barrier();
        kBase = kb;
        // Waves past the real M had to reach the barriers above, but have
        // no rows to reduce.
        if (m >= M) continue;
        const uint32_t kStop = min__8(K_whole, kb + chunkSpan);
        for (uint32_t k1 = kb; k1 < kStop; k1 += K_STEP) {
          k_load(std::false_type{}, bigB, k1);
          k_compute(std::false_type{}, bigB, k1);
        }
        // chunkSpan is a multiple of K_STEP, so the ragged tail falls in
        // the final chunk.
        if (kb + chunkSpan >= static_cast<uint32_t>(K) &&
            K_whole < static_cast<uint32_t>(K)) {
          k_load(std::true_type{}, bigB, K_whole);
          k_compute(std::true_type{}, bigB, K_whole);
        }
      }
    } else {
      const uint32_t K_whole = K - (K % K_STEP);
      for (uint32_t k1 = 0; k1 < K_whole; k1 += K_STEP) {
        k_load(std::false_type{}, bigB, k1);
        k_compute(std::false_type{}, bigB, k1);
      }
      if (K_whole < K) {
        k_load(std::true_type{}, bigB, K_whole);
        k_compute(std::true_type{}, bigB, K_whole);
      }
    }

    if constexpr (CHUNKED) {
      if (m >= M) {
        m += CuCount * _WvPrGrp * YTILE;
        kBase = 0;
        continue;
      }
    }

    for (int n = 0; n < N; n++)
      for (int y = 0; y < YTILE; y++) REDUCE_SUM_DPP_WAVE32_8(sum[n][y]);

    if (threadIdx.x == (THRDS - 1)) {
      for (int n = 0; n < N; n++) {
        for (int i = 0; i < YTILE; i++) {
          if constexpr (GROUP_SIZE == 0) {
            sum[n][i] *= __s2float8(scale[m + i]);
          }
          if (BIAS) sum[n][i] += __s2float8(BIAS[(m + i) % Bx + (n % By) * M]);
          C[m + i + n * M] = __float2s8<scalar_t>(sum[n][i]);
        }
      }
    }
    m += CuCount * _WvPrGrp * YTILE;
  }
}
#else  // !defined(__HIP__GFX1X__)
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N, int GROUP_SIZE = 0, bool CHUNKED = false,
          uint32_t LDS_LEN = LDS_SIZE / 2>
__global__ void wvSplitK_int8_hf_sml_(
    const int K, const int M, const int Bx, const int By,
    const uint8_t* B_packed, const scalar_t* __restrict__ A,
    const scalar_t* scale, const scalar_t* __restrict__ BIAS, scalar_t* C,
    const int _WvPrGrp, const int CuCount, const int group_stride,
    const int B_row_stride_bytes) {
  UNREACHABLE_CODE
}
#endif  // defined(__HIP__GFX1X__)

// ---------------------------------------------------------------------------
// v2 schedule (gfx115x default): the arithmetic of wvSplitK_int8_hf_sml_,
// bit for bit, with the loads pipelined.
//
// The kernel above waits on memory several times per output tile: each wave
// loads one K step, waits (s_waitcnt vmcnt(0)) and computes, and the group
// scale it needs is loaded inside the compute and waited on again, so every
// (row, K step) pays a round trip; its persistent m loop drains the pipeline
// once per tile as well. A call that moves 13 MB in four m rounds (5,120 x
// 2,560) spent 18 us over its read floor that way, one of 576 x 2,560 4.5 us.
//
// Here a wave's work is one stream of items, an item being one 512-k pass
// (32 lanes x 16 bytes) of YT weight rows, across all of the wave's tiles.
// Items are loaded U = STRIX_W8S_DEPTH / YT at a time, one group ahead of
// the group being computed (two register buffers), weights and their scales
// together, so the stream only waits at the start. A tile's reduction and
// store happen at its last item, inside the stream.
// The activations sit in LDS: all of K for the whole kernel when N rows of it
// fit (filled once, a batch of loads in flight per thread), else (CHUNKED,
// 4 rows per wave, one item per group) in chunks of passes staged per tile.
// A chunk is requested by the load stream with the weights of its first item,
// one item ahead, and stored to LDS between two barriers when the compute
// stream reaches it, so neither the weight stream nor the chunk's L2 reads
// stall on it.
//
// What stays identical, per output: lane l sums the 16-k chunks at
// k = 512 j + 16 l in ascending j, each chunk as eight fdot2 products from a
// zero accumulator added in order into a partial, the partial added (times
// its group scale) into the lane sum; then the same DPP tree across lanes,
// the per-channel scale, the bias and the rounding. Lanes past K (a K that is
// not a multiple of 512) read zero activations from LDS and add exactly +0,
// where the kernel above skips them: the lane sum starts at +0 and adding +0
// changes no value (decoded weights and scales are finite).
//
// Knobs, the kernel choice and the launch plan: w8a16_skinny_plan.h. Run
// time: CuCount >> 16 is a bench config, 0 = auto.

#if defined(__HIP__GFX1X__)
// One 16-byte activation piece (8 elements) from registers to LDS: a straight
// copy of the activation's own bits (fp16 or bf16), zero for a piece past K.
// Built word by word: a struct written through a pointer stays in scratch.
__device__ __forceinline__ void keep_piece8(const uint32_t (&u)[4], bool keep,
                                           uint32_t (&o)[4]) {
#pragma unroll
  for (int i = 0; i < 4; i++) o[i] = keep ? u[i] : 0u;
}

template <typename scalar_t, int N, int YT, int GS, bool CHUNKED>
__global__ void __launch_bounds__(STRIX_W8S_WV * 32)
    w8s_v2_kernel(const int K, const int M, const int Bx, const int By,
                  const uint8_t* __restrict__ B, const scalar_t* __restrict__ A,
                  const scalar_t* __restrict__ scale,
                  const scalar_t* __restrict__ BIAS, scalar_t* __restrict__ C,
                  const int group_stride, const int ldb, const int span,
                  const int ntiles, const int nchunks) {
  constexpr int WV = STRIX_W8S_WV;
  constexpr int NT = WV * 32;
  constexpr int DEPTH = N >= 5 ? STRIX_W8S_DEPTH_WIDE : STRIX_W8S_DEPTH;
  // CHUNKED: one item per group, so a group holds at most one chunk start.
  constexpr int U = CHUNKED ? 1 : (DEPTH / YT > 0 ? DEPTH / YT : 1);
  constexpr int PIECES = kW8sPass / ACT_LDS_PIECE8;  // 64 per row per pass
  // Pieces per thread: a whole chunk (CHUNKED) / the initial fill's batch.
  constexpr int PF = CHUNKED ? (STRIX_W8S_CHUNK_KB * 1024 / 16 + NT - 1) / NT : 1;
  constexpr int FB = 8;
  // [N][span / 8] activation pieces, in their own dtype; within a pass, lane
  // l's two pieces sit at l and 32 + l (piece-major, as the CHUNKED kernel
  // above).
  extern __shared__ lds_piece8 s_act[];

  union bigTypeA2 {
    lds_piece8 p[2];
    float f[8];
  };

  [[maybe_unused]] const half2 magic_bias2 = *(const half2*)&MAGIC_BIAS_8;
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int npass = (K + kW8sPass - 1) / kW8sPass;
  const int ppr = span / ACT_LDS_PIECE8;  // allocated pieces per row
  // This workgroup's tiles: blockIdx.x + j * gridDim.x, j < tw (the host
  // keeps gridDim.x <= ntiles). Every wave of it runs the same item sequence,
  // so the chunk barriers below are reached by all of them.
  const int tw = (ntiles - static_cast<int>(blockIdx.x) +
                  static_cast<int>(gridDim.x) - 1) /
                 static_cast<int>(gridDim.x);

  auto tile_row0 = [&](int j) __attribute__((always_inline)) {
    return (static_cast<int>(blockIdx.x) + j * static_cast<int>(gridDim.x)) *
               (WV * YT) +
           wave * YT;
  };

  // Piece idx (< N x ppc) of the activation passes [cs, cs + ppc / 64): row
  // n = idx / ppc, LDS slot n * ppr + r. Loads are clamped and unpredicated
  // (a predicated load would make the wait cover later loads too); the store
  // writes zero past K and nothing past the chunk.
  auto stage_load = [&](int idx, int ppc, int cs, uint32_t (&v)[4])
      __attribute__((always_inline)) {
    idx = min(idx, N * ppc - 1);
    const int n = idx / ppc, r = idx - n * ppc;
    const int s = r % PIECES;
    const int k = (cs + r / PIECES) * kW8sPass + (s % 32) * 16 + (s / 32) * 8;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(
        &A[static_cast<int64_t>(K) * n + min(k, K - 8)]);
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = src[i];
  };
  auto stage_store = [&](int idx, int ppc, int cs, const uint32_t (&v)[4])
      __attribute__((always_inline)) {
    if (idx >= N * ppc) return;
    const int n = idx / ppc, r = idx - n * ppc;
    const int s = r % PIECES;
    const int k = (cs + r / PIECES) * kW8sPass + (s % 32) * 16 + (s / 32) * 8;
    uint32_t o[4];
    keep_piece8(v, k < K, o);
    *reinterpret_cast<uint4*>(&s_act[n * ppr + r]) = make_uint4(o[0], o[1], o[2], o[3]);
  };

  // All of K for all N rows, FB loads in flight per thread at a time.
  auto fill_all = [&]() __attribute__((always_inline)) {
    const int total = N * ppr;
    for (int base = threadIdx.x; base < total; base += NT * FB) {
      uint32_t v[FB][4];
#pragma unroll
      for (int i = 0; i < FB; ++i) stage_load(base + i * NT, ppr, 0, v[i]);
#pragma unroll
      for (int i = 0; i < FB; ++i) stage_store(base + i * NT, ppr, 0, v[i]);
    }
  };

  // CHUNKED: chunk c of a tile covers passes [c * npass / nchunks,
  // (c + 1) * npass / nchunks). The load stream requests a chunk's pieces
  // with the weights of its first item, into that item's buffer (pf0 / pf1
  // next to w0 / w1: one shared buffer would let the compiler assume the next
  // item's request lands in it and wait for every load); the compute stream
  // stores them into LDS between two barriers when it reaches that item.
  int l_c = 0, l_next = 0, c_c = 0, c_next = 0, c_end = 0;
  int chunk_q0 = 0;  // first pass of the chunk in LDS

  // One group of U items into (wb, sb), unpredicated: an item past the
  // stream re-reads the last one, a lane past K the row's last 16 bytes
  // (both unused or multiplied by zero activations).
  auto load_group = [&](uint32_t(&wb)[U][YT][4], scalar_t(&sb)[U][YT],
                        uint32_t(&pf)[PF][4], int& lj, int& lq)
      __attribute__((always_inline)) {
#pragma unroll
    for (int p = 0; p < U; ++p) {
      const bool past = lj >= tw;
      const int j = past ? tw - 1 : lj;
      const int q = past ? npass - 1 : lq;
      const int mb = tile_row0(j);
      // Unsigned lane offset on a uniform row pointer: the loads take the
      // scalar-base form (saddr + voffset), no 64-bit address math per lane.
      const uint32_t koff =
          static_cast<uint32_t>(min(q * kW8sPass + lane * 16, K - 16));
#pragma unroll
      for (int y = 0; y < YT; ++y) {
        const int m = min(mb + y, M - 1);
        const uint8_t* rowp = B + static_cast<int64_t>(m) * ldb;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(rowp + koff);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          wb[p][y][i] = loadnt8(const_cast<uint32_t*>(&src[i]));
        if constexpr (GS > 0)
          sb[p][y] = (scale + static_cast<int64_t>(m) * group_stride)[koff / GS];
        else
          sb[p][y] = scale[m];
      }
      if constexpr (CHUNKED) {
        if (!past && lq == l_next) {
          const int ce = ((l_c + 1) * npass) / nchunks;
          const int ppc = (ce - lq) * PIECES;
#pragma unroll
          for (int i = 0; i < PF; ++i)
            stage_load(static_cast<int>(threadIdx.x) + i * NT, ppc, lq, pf[i]);
          if (++l_c == nchunks) {
            l_c = 0;
            l_next = 0;
          } else {
            l_next = ce;
          }
        }
      }
      if (++lq == npass) {
        lq = 0;
        ++lj;
      }
    }
  };

  float sum[N][YT];
#pragma unroll
  for (int n = 0; n < N; ++n)
#pragma unroll
    for (int y = 0; y < YT; ++y) sum[n][y] = 0;

  auto compute_group = [&](const uint32_t(&wb)[U][YT][4],
                           const scalar_t(&sb)[U][YT], const uint32_t(&pf)[PF][4],
                           int& cj, int& cq) __attribute__((always_inline)) {
#pragma unroll
    for (int p = 0; p < U; ++p) {
      if (cj >= tw) break;
      if constexpr (CHUNKED) {
        if (cq == c_next) {
          c_end = ((c_c + 1) * npass) / nchunks;
          const int ppc = (c_end - cq) * PIECES;
          barrier();  // every wave is done with the previous chunk
#pragma unroll
          for (int i = 0; i < PF; ++i)
            stage_store(static_cast<int>(threadIdx.x) + i * NT, ppc, cq, pf[i]);
          barrier();
          chunk_q0 = cq;
          if (++c_c == nchunks) {
            c_c = 0;
            c_next = 0;
          } else {
            c_next = c_end;
          }
        }
      }
      const int qq = cq - chunk_q0;

      bigTypeA2 bigA[N];
#pragma unroll
      for (int n = 0; n < N; ++n) {
        const lds_piece8* src = &s_act[n * ppr + qq * PIECES + lane];
        bigA[n].p[0] = src[0];
        bigA[n].p[1] = src[32];
      }

#pragma unroll
      for (int y = 0; y < YT; ++y) {
        // The weight bytes as packed fp16 / bf16 pairs.
        uint32_t wd[8];
        if constexpr (std::is_same_v<scalar_t, half>) {
#pragma unroll
          for (int w = 0; w < 4; w++) {
            const uint32_t qa = wb[p][y][w];
            uint32_t lo = 0x64006400u | (qa & 0x000000FFu) |
                          ((qa << 8) & 0x00FF0000u);
            uint32_t hi = 0x64006400u | ((qa >> 16) & 0x000000FFu) |
                          ((qa & 0xFF000000u) >> 8);
            *(half2*)(&wd[2 * w]) = __hsub2(*(half2*)(&lo), magic_bias2);
            *(half2*)(&wd[2 * w + 1]) = __hsub2(*(half2*)(&hi), magic_bias2);
          }
        } else {
          // bf16 weights: the biased-ubyte decode of u8b128x8_to_bf16 - byte
          // u = x + 128 is the exact integer float whose upper 16 bits are its
          // bf16 - two words at a time.
#pragma unroll
          for (int w = 0; w < 4; w += 2) {
            uint32_t q[4];
            u8b128x8_to_bf16(wb[p][y][w], wb[p][y][w + 1], q);
            wd[2 * w] = q[0];
            wd[2 * w + 1] = q[1];
            wd[2 * w + 2] = q[2];
            wd[2 * w + 3] = q[3];
          }
        }
#pragma unroll
        for (int n = 0; n < N; ++n) {
          float partial = 0;
#pragma unroll
          for (int w = 0; w < 4; w++) {
            partial += dot2c8<scalar_t>(
                0.0f, __builtin_bit_cast(uint32_t, bigA[n].f[2 * w]),
                wd[2 * w]);
            partial += dot2c8<scalar_t>(
                0.0f, __builtin_bit_cast(uint32_t, bigA[n].f[2 * w + 1]),
                wd[2 * w + 1]);
          }
          if constexpr (GS > 0) {
            sum[n][y] += partial * __s2float8(sb[p][y]);
          } else {
            sum[n][y] += partial;
          }
        }
      }

      if (cq == npass - 1) {
#pragma unroll
        for (int n = 0; n < N; n++)
#pragma unroll
          for (int y = 0; y < YT; y++) REDUCE_SUM_DPP_WAVE32_8(sum[n][y]);
        if (lane == 31) {
          const int mb = tile_row0(cj);
#pragma unroll
          for (int n = 0; n < N; n++) {
#pragma unroll
            for (int i = 0; i < YT; i++) {
              const int m = mb + i;
              if (m < M) {
                if constexpr (GS == 0) {
                  sum[n][i] *= __s2float8(sb[p][i]);
                }
                if (BIAS) sum[n][i] += __s2float8(BIAS[m % Bx + (n % By) * M]);
                C[m + n * M] = __float2s8<scalar_t>(sum[n][i]);
              }
            }
          }
        }
#pragma unroll
        for (int n = 0; n < N; ++n)
#pragma unroll
          for (int y = 0; y < YT; ++y) sum[n][y] = 0;
      }
      if (++cq == npass) {
        cq = 0;
        ++cj;
      }
    }
  };

  uint32_t w0[U][YT][4], w1[U][YT][4];
  scalar_t s0[U][YT], s1[U][YT];
  uint32_t pf0[PF][4], pf1[PF][4];
  int lj = 0, lq = 0, cj = 0, cq = 0;
  // The first group's weights (and, CHUNKED, the first chunk) are requested
  // before the activation fill, so the latencies overlap.
  load_group(w0, s0, pf0, lj, lq);
  __builtin_amdgcn_sched_barrier(0);
  if constexpr (!CHUNKED) {
    fill_all();
    barrier();
  }
  for (;;) {
    load_group(w1, s1, pf1, lj, lq);
    __builtin_amdgcn_sched_barrier(0);
    compute_group(w0, s0, pf0, cj, cq);
    __builtin_amdgcn_sched_barrier(0);
    if (cj >= tw) break;
    load_group(w0, s0, pf0, lj, lq);
    __builtin_amdgcn_sched_barrier(0);
    compute_group(w1, s1, pf1, cj, cq);
    __builtin_amdgcn_sched_barrier(0);
    if (cj >= tw) break;
  }
}
#else   // !defined(__HIP__GFX1X__)
template <typename scalar_t, int N, int YT, int GS, bool CHUNKED>
__global__ void w8s_v2_kernel(const int K, const int M, const int Bx,
                              const int By, const uint8_t* __restrict__ B,
                              const scalar_t* __restrict__ A,
                              const scalar_t* __restrict__ scale,
                              const scalar_t* __restrict__ BIAS,
                              scalar_t* __restrict__ C, const int group_stride,
                              const int ldb, const int span, const int ntiles,
                              const int nchunks) {
  UNREACHABLE_CODE
}
#endif  // defined(__HIP__GFX1X__)

static int mindiv_int8(int N, int div1, int div2) {
  int nPrRnd = div1 * div2;
  int limit = div2 < 13 ? div2 : 13;
  int rnds[16];
  for (int i = 0; i < limit; i++) {
    rnds[i] = (N + nPrRnd - 1) / nPrRnd;
    nPrRnd -= div1;
  }
  for (int i = limit - 1; i >= 0; i--)
    if (rnds[0] == rnds[i]) return (div2 - i);
  return 0;
}

// W8A16 skinny GEMM: uint8 weights (uint8b128, one byte per element) with
// group-wise scales.
// in_a: weights [M, >=K] uint8; rows may be padded past K (stride >= K)
// in_b: activations [N, K] (fp16/bf16), contiguous, N in [1, 8]
// in_scale: group scales [M, K/group_size] or per-channel scales [M]
// in_bias: optional bias [M] or [N, M]
// group_size: 0 (per-channel), 32, 64, or 128. Symmetric (uint8b128)
// dequantization only; there is no zero-point support (that format stores
// raw uint8 zero points per group and is not needed by W8A16 checkpoints
// quantized with llm-compressor symmetric schemes).
torch::Tensor w8a16_skinny_gemm(const at::Tensor& in_a, const at::Tensor& in_b,
                                const at::Tensor& in_scale,
                                const std::optional<at::Tensor>& in_bias,
                                const int64_t CuCount, const int64_t group_size) {
  TORCH_CHECK(on_gfx1x_int8(),
              "w8a16_skinny_gemm targets gfx11/gfx12 wave32 GPUs only");

  auto M_in = in_a.size(0);  // weight rows = output features
  auto K_in = in_b.size(1);
  auto N_in = in_b.size(0);  // activation rows = batch, 1..8
  auto Bx_in =
      (in_bias.has_value() && in_bias->numel() > 0)
          ? (in_bias->sizes().size() == 2) ? in_bias->size(1) : in_bias->size(0)
          : 1;
  auto By_in = (in_bias.has_value() && in_bias->numel() > 0 &&
                in_bias->sizes().size() == 2)
                   ? in_bias->size(0)
                   : 1;

  TORCH_CHECK(in_a.dtype() == at::kByte,
              "Weights must be uint8 (uint8b128 layout, one byte per "
              "element), got ",
              in_a.dtype());
  TORCH_CHECK(in_a.numel() >= M_in * K_in,
              "Weight tensor must hold at least M*K bytes, got ",
              in_a.numel(), " expected >= ", M_in * K_in);
  const int64_t b_row_stride_bytes = in_a.stride(0) * in_a.element_size();
  TORCH_CHECK(b_row_stride_bytes >= K_in, "Weight row stride (",
              b_row_stride_bytes, " bytes) must hold at least K=", K_in,
              " bytes per row");
  TORCH_CHECK(std::in_range<int>(b_row_stride_bytes),
              "Weight row stride (", b_row_stride_bytes,
              " bytes) exceeds int range");
  const int b_row_stride_bytes_i32 = static_cast<int>(b_row_stride_bytes);
  TORCH_CHECK(
      in_b.dtype() == torch::kFloat16 || in_b.dtype() == torch::kBFloat16,
      "Activation must be float16 or bfloat16");
  TORCH_CHECK(in_scale.dtype() == in_b.dtype(),
              "Scale dtype must match activation dtype");
  if (in_bias.has_value() && in_bias->numel() > 0) {
    TORCH_CHECK(in_bias->dtype() == in_b.dtype(),
                "Bias dtype must match activation dtype, got ", in_bias->dtype(),
                " vs ", in_b.dtype());
    TORCH_CHECK(in_bias->is_contiguous(), "Bias must be contiguous");
  }
  TORCH_CHECK(group_size == 0 || group_size == 32 || group_size == 64 ||
                  group_size == 128,
              "group_size must be 0 (per-channel), 32, 64, or 128, got ",
              group_size);
  if (group_size > 0) {
    TORCH_CHECK(K_in % group_size == 0,
                "K must be divisible by group_size=", group_size);
    TORCH_CHECK(group_size % 16 == 0,
                "group_size must be divisible by the A_CHUNK of 16");
  }
  const int64_t num_groups = (group_size > 0) ? K_in / group_size : M_in;
  if (group_size > 0) {
    TORCH_CHECK(in_scale.dim() == 2,
                "Scale must be 2D [M, K/group_size], got shape ",
                in_scale.sizes());
    TORCH_CHECK(in_scale.size(0) == M_in && in_scale.size(1) == num_groups,
                "Scale must be [M, K/group_size] = [", M_in, ", ", num_groups,
                "] but got [", in_scale.size(0), ", ", in_scale.size(1), "]");
    // Scale rows are indexed by their own stride, so the caller may pad them
    // past K / group_size. Only dim 0 may be padded; dim 1 must stay
    // contiguous because the kernel reads consecutive groups.
    TORCH_CHECK(in_scale.stride(1) == 1, "Scale must be contiguous in dim 1");
    TORCH_CHECK(in_scale.stride(0) >= num_groups,
                "Scale row stride must be at least K/group_size=", num_groups,
                ", got ", in_scale.stride(0));
    TORCH_CHECK(std::in_range<int>(in_scale.stride(0)),
                "Scale row stride overflows int");
  } else {
    TORCH_CHECK(in_scale.dim() == 1 && in_scale.numel() == M_in,
                "Per-channel scale must be [M=", M_in, "], got shape ",
                in_scale.sizes());
    TORCH_CHECK(in_scale.stride(0) == 1, "Scale must be contiguous");
  }
  const int group_stride_i32 = static_cast<int>(in_scale.stride(0));
  TORCH_CHECK(K_in % 16 == 0,
              "K must be divisible by 16, got ", K_in);
  TORCH_CHECK(in_b.is_contiguous(), "Activation must be contiguous");

  TORCH_CHECK(N_in >= 1 && N_in <= 8, "w8a16_skinny_gemm takes 1-8 rows, got ",
              N_in);
  TORCH_CHECK(M_in >= 1 && M_in * 8 <= INT_MAX, "M out of range: ", M_in);
  TORCH_CHECK(K_in >= 16 && K_in <= INT_MAX, "K out of range: ", K_in);
  // CuCount: the GPU's CU count in the low 16 bits; above them a bench config
  // (w8a16_skinny_plan.h: bit 0 the wvSplitK kernel, bit 6 the wvSplitK
  // kernel where v2 would stage activation chunks, bits 1-5 v2's launch),
  // 0 = auto.
  const int cu = static_cast<int>(CuCount & 0xffff);
  const int cfg = static_cast<int>(CuCount >> 16);
  TORCH_CHECK(cu >= 1, "CuCount must be at least 1, got ", CuCount);
  bool use_v2 = STRIX_W8S_V2 && (!STRIX_W8S_LEGACY || on_gfx115x_int8());
  if (cfg & kW8sCfgLegacy) {
    TORCH_CHECK(STRIX_W8S_LEGACY,
                "w8a16_skinny_gemm: cfg bit 0 selects the wvSplitK kernel, which "
                "this build leaves out (STRIX_W8S_LEGACY=0)");
    use_v2 = false;
  }
  // v2 takes the call unless the config asks for the wvSplitK kernel
  // (w8s_v2_plan).
  W8sPlan pl{};
  if (use_v2) {
    pl = w8s_v2_plan(M_in, K_in, N_in, cu, cfg);
    use_v2 = pl.v2;
  }

  // gfx115x walks K in LDS-sized chunks, so K * N is unbounded there.
  // Elsewhere the activation must fit LDS outright (v2 chunks it when the
  // wvSplitK kernel is left out).
  [[maybe_unused]] const int max_lds_len = get_lds_size_int8() / 2;
  TORCH_CHECK(use_v2 || on_gfx115x_int8() || K_in * N_in <= max_lds_len,
              "K*N exceeds LDS capacity on this GPU (deep-K requires gfx115x);"
              " K=",
              K_in, " N=", N_in);

  auto out_c = torch::empty(
      {N_in, M_in},
      torch::TensorOptions().dtype(in_b.dtype()).device(in_b.device()));

  const c10::cuda::OptionalCUDAGuard device_guard(device_of(in_a));
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();

  if (use_v2) {
#define W8S_V2_LAUNCH(_N, _YT, _GS, _CH)                                      \
  w8s_v2_kernel<fptype, _N, _YT, _GS, _CH>                                    \
      <<<dim3(pl.grid), dim3(STRIX_W8S_WV * 32), pl.lds, stream>>>(           \
          static_cast<int>(K_in), static_cast<int>(M_in),                     \
          static_cast<int>(Bx_in), static_cast<int>(By_in), wptr, aptr, sptr, \
          biasptr, cptr, group_stride_i32, b_row_stride_bytes_i32, pl.span,   \
          pl.ntiles, pl.nchunks)
#define W8S_V2_GS(_N, _YT, _CH)                                               \
  {                                                                           \
    if (group_size == 0)                                                      \
      W8S_V2_LAUNCH(_N, _YT, 0, _CH);                                         \
    else if (group_size == 32)                                                \
      W8S_V2_LAUNCH(_N, _YT, 32, _CH);                                        \
    else if (group_size == 64)                                                \
      W8S_V2_LAUNCH(_N, _YT, 64, _CH);                                        \
    else                                                                      \
      W8S_V2_LAUNCH(_N, _YT, 128, _CH);                                       \
  }
#define W8S_V2_N(_N)                                                          \
  case _N:                                                                    \
    if (pl.chunked)                                                           \
      W8S_V2_GS(_N, 4, true)                                                  \
    else if (pl.yt == 4)                                                      \
      W8S_V2_GS(_N, 4, false)                                                 \
    else if (pl.yt == 2)                                                      \
      W8S_V2_GS(_N, 2, false)                                                 \
    else                                                                      \
      W8S_V2_GS(_N, 1, false)                                                 \
    break;
    AT_DISPATCH_REDUCED_FLOATING_TYPES(
        in_b.scalar_type(), "w8a16_skinny_gemm", [&] {
          using fptype = typename scalar8<scalar_t>::type;
          const uint8_t* wptr =
              reinterpret_cast<const uint8_t*>(in_a.data_ptr());
          const fptype* aptr = reinterpret_cast<const fptype*>(in_b.data_ptr());
          const fptype* sptr =
              reinterpret_cast<const fptype*>(in_scale.data_ptr());
          const fptype* biasptr =
              (in_bias.has_value() && in_bias->numel() > 0)
                  ? reinterpret_cast<const fptype*>(in_bias->data_ptr())
                  : nullptr;
          fptype* cptr = reinterpret_cast<fptype*>(out_c.data_ptr());
          switch (N_in) {
            W8S_V2_N(1)
            W8S_V2_N(2)
            W8S_V2_N(3)
            W8S_V2_N(4)
            W8S_V2_N(5)
            W8S_V2_N(6)
            W8S_V2_N(7)
            W8S_V2_N(8)
            default:
              break;
          }
        });
#undef W8S_V2_N
#undef W8S_V2_GS
#undef W8S_V2_LAUNCH
    return out_c;
  }

#if STRIX_W8S_LEGACY
  dim3 grid(cu);

// Ragged M (weight rows) must not straddle an m tile when the write happens,
// so YTILE is snapped to the largest of {4, 2, 1} that divides M.
#define WVSPLITK_INT8G_LAUNCH(_YTILE, _UNRL, _N, _GS)                         \
  {                                                                          \
    dim3 block(_THRDS8, 16);                                                 \
    int __wvPrGrp = mindiv_int8(M_in, cu * _YTILE, 16);                 \
    if (K_in * N_in <= max_lds_len)                                          \
      wvSplitK_int8_hf_sml_<fptype, _THRDS8, _YTILE, 16, A_CHUNK8, _UNRL,    \
                            _N, _GS, false, lds_elems8>                      \
          <<<grid, block, 0, stream>>>(                                      \
          K_in, M_in, Bx_in, By_in, wptr, aptr, sptr, biasptr, cptr,         \
          __wvPrGrp, cu, group_stride_i32, b_row_stride_bytes_i32);     \
    else                                                                     \
      wvSplitK_int8_hf_sml_<fptype, _THRDS8, _YTILE, 16, A_CHUNK8, _UNRL,    \
                            _N, _GS, /*CHUNKED=*/true, lds_elems8>           \
          <<<grid, block, 0, stream>>>(                                      \
          K_in, M_in, Bx_in, By_in, wptr, aptr, sptr, biasptr, cptr,         \
          __wvPrGrp, cu, group_stride_i32, b_row_stride_bytes_i32);     \
  }

#define WVSPLIT_INT8G_GS(_YTILE, _UNRL, _N)                                   \
  if (group_size == 0)                                                        \
    WVSPLITK_INT8G_LAUNCH(_YTILE, _UNRL, _N, 0)                               \
  else if (group_size == 32)                                                  \
    WVSPLITK_INT8G_LAUNCH(_YTILE, _UNRL, _N, 32)                              \
  else if (group_size == 64)                                                  \
    WVSPLITK_INT8G_LAUNCH(_YTILE, _UNRL, _N, 64)                              \
  else                                                                        \
    WVSPLITK_INT8G_LAUNCH(_YTILE, _UNRL, _N, 128)

#define WVSPLIT_INT8G_TILE(_sTY, __N)                                         \
  {                                                                           \
    /* Ragged M (weight rows) must not straddle an m tile at write time, so */\
    /* YTILE is snapped at runtime to the largest of {4, 2, 1} dividing M. */ \
    if (M_in % 4 == 0)                                                        \
      WVSPLIT_INT8G_TILE_YT(_sTY, 4, __N)                                     \
    else if (M_in % 2 == 0)                                                   \
      WVSPLIT_INT8G_TILE_YT(_sTY, 2, __N)                                     \
    else                                                                      \
      WVSPLIT_INT8G_TILE_YT(_sTY, 1, __N)                                     \
  }

#define WVSPLIT_INT8G_TILE_YT(_sYT, _YT, __N)                                 \
  {                                                                           \
    if (K_in * N_in > max_lds_len) {                                          \
      /* gfx115x deep-K: walk K in LDS-sized chunks. */                       \
      if (_sYT < 30)                                                          \
        WVSPLIT_INT8G_GS(_YT, 2, __N)                                         \
      else                                                                    \
        WVSPLIT_INT8G_GS(_YT, 1, __N)                                         \
    } else if ((__N == 1 && _sYT >= 40) || __N == 6) {                        \
      /* Many rows per CU: fewer k-steps to amortise. N = 6 at UNRL 4 */      \
      /* spills 658 VGPRs (1.9 KB scratch/lane, 5x slower); UNRL 2 fits. */   \
      WVSPLIT_INT8G_GS(_YT, 2, __N)                                           \
    } else {                                                                  \
      WVSPLIT_INT8G_GS(_YT, 4, __N)                                           \
    }                                                                         \
  }

  constexpr int A_CHUNK8 = 16;
  constexpr int _THRDS8 = 32;
  constexpr int lds_elems8 = LDS_SIZE / 2;

  AT_DISPATCH_REDUCED_FLOATING_TYPES(
      in_b.scalar_type(), "w8a16_skinny_gemm", [&] {
        using fptype = typename scalar8<scalar_t>::type;
        const uint8_t* wptr = reinterpret_cast<const uint8_t*>(in_a.data_ptr());
        const fptype* aptr = reinterpret_cast<const fptype*>(in_b.data_ptr());
        const fptype* sptr = reinterpret_cast<const fptype*>(in_scale.data_ptr());
        const fptype* biasptr =
            (in_bias.has_value() && in_bias->numel() > 0)
                ? reinterpret_cast<const fptype*>(in_bias->data_ptr())
                : nullptr;
        fptype* cptr = reinterpret_cast<fptype*>(out_c.data_ptr());

        // Largest of {4, 2, 1} dividing M keeps every m tile inside M: the
        // tile choice happens at runtime inside WVSPLIT_INT8G_TILE.
        int sYT = (M_in + cu * 4 - 1) / (cu * 4);
        switch (N_in) {
          case 1:
            WVSPLIT_INT8G_TILE(sYT, 1)
            break;
          case 2:
            WVSPLIT_INT8G_TILE(sYT, 2)
            break;
          case 3:
            WVSPLIT_INT8G_TILE(sYT, 3)
            break;
          case 4:
            WVSPLIT_INT8G_TILE(sYT, 4)
            break;
          case 5:
            WVSPLIT_INT8G_TILE(sYT, 5)
            break;
          // 6-8 rows: a verify step with 5-7 draft tokens (DFlash 2).
          case 6:
            WVSPLIT_INT8G_TILE(sYT, 6)
            break;
          case 7:
            WVSPLIT_INT8G_TILE(sYT, 7)
            break;
          default:
            WVSPLIT_INT8G_TILE(sYT, 8)
            break;
        }
      });

#undef WVSPLIT_INT8G_TILE_YT
#undef WVSPLIT_INT8G_TILE
#undef WVSPLIT_INT8G_GS
#undef WVSPLITK_INT8G_LAUNCH
#endif  // STRIX_W8S_LEGACY

  return out_c;
}
}  // namespace strix
