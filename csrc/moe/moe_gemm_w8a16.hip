// SPDX-License-Identifier: GPL-3.0-only
// Grouped FP8-weight (W8A16) expert GEMM over vLLM's moe_align_block_size
// layout (moe_gemm_fp8, moe_gemm_fp8_raw):
//   C[sid, n] = sum_k A[sid / top_k, k] * W[expert(sid), n, k]  (* w[sid])
// for every valid sorted id `sid`. Same block ownership as moe_gemm_bf16: one
// block owns BM sorted ids (one expert) and BN output columns.
//
// W is float8_e4m3fn [E, N, K]. Weights are dequantized as they are staged
// into LDS, so the main loop is the same bf16 WMMA loop as
// moe_gemm_bf16/moe_gemm_w4a16 and the activation stays bf16 (W8A16).
//
// WFMT selects the weight format: 1 float8_e4m3fn with one scale per output
// channel ([E, N] or [E, N, 1]), 2 float8_e4m3fn with 128x128 block scales
// (fp32 [E, N/128, K/128], the layout block-quantized FP8 checkpoints store).
// An e4m3 byte is decoded as the fp16 whose bit pattern is the byte shifted into the
// fp16 fields (that fp16 holds value / 2^8), widened and scaled by scale * 256.
//
// Formats 3 and 4 (kWFp8ChannelRaw, kWFp8BlockRaw) are the same weights run
// "raw": the e4m3 bytes become fp16 (value / 2^8) with shifts and masks only,
// no convert, scale or round per element, the activations arrive as fp16, and the
// matmul is the fp16 WMMA. The scale is applied to the fp32 accumulator instead:
// once per 128-wide K block for block scales, once at the end for per-channel
// scales. The weights are exact, the products are fp32, and the fused
// activation is written as fp16 for the next GEMM to read as-is. This is ~3x
// less ALU per staged weight than the bf16-staging path above (profiles:
// the w13 GEMM at 8k tokens was 40 % slower than the bf16 checkpoint's).
// A bf16 c instead makes the fused activation bf16: for models whose
// silu(gate) * up leaves the fp16 range (Flint reached 90,112), the w13 GEMM
// stays raw and only w2 takes the bf16-staging kernel.
//
// ACT fuses vLLM's {silu,gelu_tanh}_and_mul into the w13 GEMM exactly as the
// other two kernels do: W rows are [gate (N/2); up (N/2)], a block's BN rows
// are BN/2 gate rows and the matching BN/2 up rows, and c is [slots, N/2].
//
// V2 (STRIX_MOE_STAGE_V2, moe_v2.h; moe_gemm_w8a16_v2_kernel, the V1
// kernel above it unchanged) is the same arithmetic with less work around the
// WMMAs. ISA of the V1 128x128 fp8 instance per K step and wave: 32
// WMMAs, ~65 VALU in the load phase and ~242 in the staging phase (~7.5 per
// weight), against ~40 VALU in total for moe_gemm_bf16's; and the per-channel
// scale, reloaded every K step and converted where it was loaded, put an
// `s_waitcnt vmcnt(0)` in the load phase that also waited for the next tile's
// A and W loads before the WMMAs could start. V2:
//  - per-channel scales are loaded once before the K loop; block scales are
//    loaded with the tile and only converted in the staging phase (after the
//    WMMAs), so nothing waits on the prefetch until the K step's end;
//  - e4m3 -> fp16 bits with one v_perm and two ALU ops per pair of bytes
//    instead of ~5 (the same bits);
//  - the rows of each wave's 16-row fragments are interleaved over the wave
//    rows and fragments past a wave's last valid row are not run (moe_v2.h):
//    a block holding r rows runs ceil(r / 16) row tiles, not BM / 16;
//  - asks the compiler for the occupancy the LDS allows (w8_v2_waves).
// Each output still comes from the same WMMAs in the same K order on the same
// operands, so V2 is bitwise V1 for every format. V2 covers the tiles the
// plugin's tables use (dispatch_w8).
//
// V2 also computes each thread's A and W row offsets once before the K loop,
// as 32-bit byte offsets from a uniform base (the host checks they fit),
// instead of re-reading s_arow from LDS and recomputing 64-bit addresses every
// K step; A rows that are padding load token 0's row instead of zeros. A WMMA
// output row depends only on its own A row, so those rows' results are
// garbage that is never written, and every valid row is unchanged.
#include <ATen/hip/HIPContext.h>
#include <hip/hip_fp16.h>
#include <torch/all.h>

#include "../strix_common.h"
#include "moe_v2.h"

namespace strix {
namespace {

constexpr int kBK = 64;  // K per main-loop step; K must be a multiple of it
constexpr int kPad = 8;  // LDS row pitch kBK + kPad keeps 16-byte alignment
constexpr int kPitch = kBK + kPad;

enum Act : int { kActNone = 0, kActSilu = 1, kActGeluTanh = 2 };
enum Wfmt : int {
  kWFp8Channel = 1,
  kWFp8Block = 2,
  kWFp8ChannelRaw = 3,
  kWFp8BlockRaw = 4,
  kWInt8Channel = 5,
  kWUInt8Group = 6
};
constexpr int kScaleBlock = 128;

// Two signed int8 bytes (bits 0-7, 8-15) -> exact bf16 pair.
__device__ __forceinline__ uint32_t i8x2_bf16_bits(uint32_t q) {
  const int lo = static_cast<int8_t>(q & 0xFFu);
  const int hi = static_cast<int8_t>((q >> 8) & 0xFFu);
  return __builtin_amdgcn_perm(__float_as_uint(static_cast<float>(hi)),
                               __float_as_uint(static_cast<float>(lo)),
                               0x07060302u);
}

// Two e4m3 bytes (bits 0-7, 8-15) -> the fp16 pair holding value / 2^8.
__device__ __forceinline__ uint32_t fp8x2_half_bits(uint32_t q) {
  return ((q & 0x7Fu) << 7) | ((q & 0x80u) << 8) | ((q & 0x7F00u) << 15) |
         ((q & 0x8000u) << 16);
}

// Four e4m3 bytes (k order 0..3) -> the fp16 pairs (k0, k1) and (k2, k3)
// holding value / 2^8, the same bits as fp8x2_half_bits: each byte b goes to
// its own 16-bit lane with one v_perm, then (b + (b & 0x80)) << 7 moves the
// sign from bit 7 to bit 15 and the exponent / mantissa to bits 7-14.
__device__ __forceinline__ void fp8x4_half_bits(uint32_t q, uint32_t& lo,
                                                uint32_t& hi) {
  const uint32_t x0 = __builtin_amdgcn_perm(0u, q, 0x0c010c00u);  // b0, b1
  const uint32_t x1 = __builtin_amdgcn_perm(0u, q, 0x0c030c02u);  // b2, b3
  lo = (x0 + (x0 & 0x00800080u)) << 7;
  hi = (x1 + (x1 & 0x00800080u)) << 7;
}

// load_frag_bf16 as one bit cast of the two 16-byte LDS loads. The V1 raw
// instances build the fragment element by element and the compiler re-packed
// it before every fp16 WMMA (64-128 v_lshrrev + v_mov_b16 per K step on
// 64x128 / 128x128); the V2 kernel loads its fragments with this instead.
__device__ __forceinline__ bf16x16 load_frag_v2(const uint16_t* base, int64_t ld,
                                                int lane) {
  typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
  const uint4* p = reinterpret_cast<const uint4*>(base + (lane % 16) * ld);
  const uint4 lo = p[0], hi = p[1];
  const u32x8 v = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  return __builtin_bit_cast(bf16x16, v);
}

// The fused activation as fp16 bits (raw w13 output): the product is rounded
// to fp32, then to fp16. The empty asm keeps the compiler from fusing the
// multiply and the conversion into one v_fma_mix (a single rounding), which it
// did in some instances and not in others.
__device__ __forceinline__ uint16_t f16_bits(float y) {
  asm("" : "+v"(y));
  const __half h = __float2half(y);
  return *reinterpret_cast<const uint16_t*>(&h);
}

template <int ACT>
__device__ __forceinline__ float moe_gate(float g) {
  if constexpr (ACT == kActSilu) {
    return g / (1.f + __expf(-g));
  } else {
    const float z = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    return 0.5f * g * (2.f - 2.f / (__expf(2.f * z) + 1.f));
  }
}

// Waves per SIMD the V2 kernel asks for: what its LDS allows, at most 6.
template <int BM, int BN, int WM, int WN, int BK_STEP = kBK, bool DBUF = false>
constexpr int w8_v2_waves() {
  constexpr int kStepPitch = BK_STEP + kPad;
  constexpr int kBufBytes = (DBUF ? 2 : 1) * (BM + BN) * kStepPitch * 2;
  return moe_v2_waves<WM * WN * kWave>(kBufBytes + BM * 12 +
                                       4 * ((BM + 31) / 32) + 16);
}

inline int moe_fp8_cfg() {
  const char* e = std::getenv("STRIX_MOE_FP8_CFG");
  return (e && e[0] == '1' && e[1] == '\0') ? 1 : 0;
}

template <int BM, int BN, int WAVES_M, int WAVES_N, int ACT, int WFMT>
__global__ __launch_bounds__(WAVES_M* WAVES_N* kWave) void moe_gemm_w8a16_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const int8_t* __restrict__ w, const uint16_t* __restrict__ scales,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded, const float* __restrict__ topk_w,
    int64_t num_valid, int top_k, int k_dim, int s_f16, int s_f32, int64_t lda,
    int64_t ldw, int64_t w_expert_stride, int64_t s_expert_stride,
    int64_t s_row_stride, int64_t ldc, int n_half, int c_bf16, int group_shift) {
  constexpr bool I8_CH = WFMT == kWInt8Channel;
  constexpr bool U8_GRP = WFMT == kWUInt8Group;
  constexpr bool RAW = WFMT == kWFp8ChannelRaw || WFMT == kWFp8BlockRaw;
  constexpr bool BLOCK_RAW = WFMT == kWFp8BlockRaw;
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kChunksA = BM * kBK / 8;  // 16-byte bf16 chunks of A
  constexpr int kChunksB = BN * kBK / 16;  // 16-byte e4m3 chunks (16 k) of W
  constexpr int kLoadsA = (kChunksA + kThreads - 1) / kThreads;
  constexpr int kLoadsB = (kChunksB + kThreads - 1) / kThreads;
  static_assert(FM >= 1 && FN >= 1 && TM % 16 == 0 && TN % 16 == 0);

  static_assert(ACT == kActNone ||
                    (WAVES_N % 2 == 0 &&
                     BM * (BN / 2) * 4 <= (BM + BN) * kPitch * 2),
                "the fused and-mul epilogue needs an even wave split and LDS "
                "for the up half");
  static_assert(ACT == kActNone || WAVES_N % 2 == 0);
  // One buffer: s_a and s_b are carved from the front, and the fused epilogue
  // reuses the whole thing for the up half once the main loop is done.
  __shared__ __attribute__((aligned(16))) uint16_t s_buf[(BM + BN) * kPitch];
  uint16_t* s_a = s_buf;
  uint16_t* s_b = s_buf + BM * kPitch;
  __shared__ int32_t s_sid[BM];
  __shared__ int64_t s_arow[BM];

  const int mb = blockIdx.y;
  if (mb * BM >= *num_post_padded) return;
  const int expert = expert_ids[mb];
  if (expert < 0) return;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;

  for (int i = tid; i < BM; i += kThreads) {
    const int32_t sid = sorted_ids[mb * BM + i];
    const bool ok = sid < num_valid;
    s_sid[i] = ok ? sid : -1;
    s_arow[i] = ok ? int64_t(sid / top_k) * lda : -1;
  }
  barrier();

  const int64_t w_base = int64_t(expert) * w_expert_stride;
  const int64_t s_base = int64_t(expert) * s_expert_stride;

  typedef uint32_t stage_a_t __attribute__((ext_vector_type(4 * kLoadsA)));
  typedef uint32_t stage_b_t __attribute__((ext_vector_type(4 * kLoadsB)));
  stage_a_t ra = {};
  stage_b_t rb = {};
  float rs[kLoadsB];

  auto load = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      uint4 v = {};
      if (ch < kChunksA) {
        const int64_t row = s_arow[ch / (kBK / 8)];
        if (row >= 0)
          v = *reinterpret_cast<const uint4*>(a + row + k0 +
                                              (ch % (kBK / 8)) * 8);
      }
      ra[4 * i] = v.x, ra[4 * i + 1] = v.y, ra[4 * i + 2] = v.z,
      ra[4 * i + 3] = v.w;
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      uint4 v = {};
      float s = 0.f;
      if (ch < kChunksB) {
        const int brow = ch / (kBK / 16);
        const int k16 = (ch % (kBK / 16)) * 16;
        // Fused and-mul: tile rows [0, BN/2) are gate rows n0/2.., the rest
        // up rows N/2 + n0/2.. (n_half = N/2); otherwise BN consecutive rows.
        const int64_t base = ACT != kActNone ? n0 / 2 : n0;
        const bool up = ACT != kActNone && brow >= BN / 2;
        const int64_t row =
            base + (up ? int64_t(n_half - BN / 2) : 0) + brow;
        v = *reinterpret_cast<const uint4*>(w + w_base + row * ldw + (k0 + k16));
        // One scale per output channel (the whole row shares it), per 128x128
        // block, or per K-group (u8_w8a16): constant across this 16-k chunk.
        // The raw and int8-channel formats apply their scale to the accumulator.
        if constexpr (!RAW && !I8_CH) {
          const int64_t s_off =
              WFMT == kWFp8Block
                  ? s_base + (row / kScaleBlock) * s_row_stride +
                        (k0 + k16) / kScaleBlock
              : U8_GRP
                  ? s_base + row * s_row_stride + ((k0 + k16) >> group_shift)
                  : s_base + row;
          if (s_f32) {
            s = reinterpret_cast<const float*>(scales)[s_off];
          } else {
            const uint16_t sraw = scales[s_off];
            s = s_f16 ? __half2float(*reinterpret_cast<const __half*>(&sraw))
                      : __uint_as_float(uint32_t(sraw) << 16);
          }
        }
      }
      rb[4 * i] = v.x, rb[4 * i + 1] = v.y, rb[4 * i + 2] = v.z,
      rb[4 * i + 3] = v.w;
      rs[i] = U8_GRP ? s : s * 256.0f;
    }
  };
  auto store = [&]() {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      if (ch < kChunksA)
        *reinterpret_cast<uint4*>(s_a + (ch / (kBK / 8)) * kPitch +
                                  (ch % (kBK / 8)) * 8) =
            make_uint4(ra[4 * i], ra[4 * i + 1], ra[4 * i + 2], ra[4 * i + 3]);
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      if (ch < kChunksB) {
        const int brow = ch / (kBK / 16);
        const int k16 = (ch % (kBK / 16)) * 16;
        if constexpr (RAW) {
          // 16 e4m3 bytes -> 16 fp16 (value / 2^8), integer ops only.
          uint4 lo, hi;
          lo.x = fp8x2_half_bits(rb[4 * i]);
          lo.y = fp8x2_half_bits(rb[4 * i] >> 16);
          lo.z = fp8x2_half_bits(rb[4 * i + 1]);
          lo.w = fp8x2_half_bits(rb[4 * i + 1] >> 16);
          hi.x = fp8x2_half_bits(rb[4 * i + 2]);
          hi.y = fp8x2_half_bits(rb[4 * i + 2] >> 16);
          hi.z = fp8x2_half_bits(rb[4 * i + 3]);
          hi.w = fp8x2_half_bits(rb[4 * i + 3] >> 16);
          uint16_t* dst = s_b + brow * kPitch + k16;
          *reinterpret_cast<uint4*>(dst) = lo;
          *reinterpret_cast<uint4*>(dst + 8) = hi;
          continue;
        }
        if constexpr (I8_CH) {
          // 16 signed int8 bytes -> 16 exact bf16 values in LDS.
          const uint4 lo = make_uint4(
              i8x2_bf16_bits(rb[4 * i]), i8x2_bf16_bits(rb[4 * i] >> 16),
              i8x2_bf16_bits(rb[4 * i + 1]),
              i8x2_bf16_bits(rb[4 * i + 1] >> 16));
          const uint4 hi = make_uint4(
              i8x2_bf16_bits(rb[4 * i + 2]),
              i8x2_bf16_bits(rb[4 * i + 2] >> 16),
              i8x2_bf16_bits(rb[4 * i + 3]),
              i8x2_bf16_bits(rb[4 * i + 3] >> 16));
          uint16_t* dst = s_b + brow * kPitch + k16;
          *reinterpret_cast<uint4*>(dst) = lo;
          *reinterpret_cast<uint4*>(dst + 8) = hi;
          continue;
        }
        if constexpr (U8_GRP) {
          // 16 excess-128 uint8 bytes -> bf16((b - 128) * s) in LDS.
          float f[16];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const uint32_t wd = rb[4 * i + q] ^ 0x80808080u;
            f[4 * q] = static_cast<float>(static_cast<int8_t>(wd & 0xFFu)) * rs[i];
            f[4 * q + 1] = static_cast<float>(static_cast<int8_t>((wd >> 8) & 0xFFu)) * rs[i];
            f[4 * q + 2] = static_cast<float>(static_cast<int8_t>((wd >> 16) & 0xFFu)) * rs[i];
            f[4 * q + 3] = static_cast<float>(static_cast<int8_t>((wd >> 24) & 0xFFu)) * rs[i];
          }
          const uint4 lo = make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                                      pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
          const uint4 hi = make_uint4(pack_bf16x2(f[8], f[9]), pack_bf16x2(f[10], f[11]),
                                      pack_bf16x2(f[12], f[13]), pack_bf16x2(f[14], f[15]));
          uint16_t* dst = s_b + brow * kPitch + k16;
          *reinterpret_cast<uint4*>(dst) = lo;
          *reinterpret_cast<uint4*>(dst + 8) = hi;
          continue;
        }
        float f[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          // Little-endian bytes: byte t of word q is logical k = 4q + t.
          const uint32_t wd = rb[4 * i + q];
          {
            const uint32_t lo = fp8x2_half_bits(wd), hi = fp8x2_half_bits(wd >> 16);
            const half2 a = *reinterpret_cast<const half2*>(&lo);
            const half2 b = *reinterpret_cast<const half2*>(&hi);
            f[4 * q] = __half2float(a.x) * rs[i];
            f[4 * q + 1] = __half2float(a.y) * rs[i];
            f[4 * q + 2] = __half2float(b.x) * rs[i];
            f[4 * q + 3] = __half2float(b.y) * rs[i];
          }
        }
        uint4 lo = make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                              pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
        uint4 hi = make_uint4(pack_bf16x2(f[8], f[9]), pack_bf16x2(f[10], f[11]),
                              pack_bf16x2(f[12], f[13]), pack_bf16x2(f[14], f[15]));
        uint16_t* dst = s_b + brow * kPitch + k16;
        *reinterpret_cast<uint4*>(dst) = lo;
        *reinterpret_cast<uint4*>(dst + 8) = hi;
      }
    }
  };

  f32x8 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = f32x8{};
  // Block-scaled raw: each 128-wide K block accumulates in `part`, then is
  // folded into `acc` with its scale.
  f32x8 part[BLOCK_RAW ? FM : 1][BLOCK_RAW ? FN : 1];
  if constexpr (BLOCK_RAW) {
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int j = 0; j < FN; ++j) part[i][j] = f32x8{};
  }
  // This wave's rows of the weight tile, as global weight rows: its TN rows lie
  // in one 128-row scale block (the fused gate/up halves are 64-aligned).
  const int64_t wave_row0 = [&] {
    const int tr = wn * TN;
    const int64_t base = ACT != kActNone ? n0 / 2 : n0;
    const bool upw = ACT != kActNone && tr >= BN / 2;
    return base + (upw ? int64_t(n_half - BN / 2) : 0) + tr;
  }();
  const float* sblk =
      BLOCK_RAW ? reinterpret_cast<const float*>(scales) + s_base +
                      (wave_row0 / kScaleBlock) * s_row_stride
                : nullptr;

  load(0);
  store();
  barrier();
  for (int k0 = 0; k0 < k_dim; k0 += kBK) {
    const bool more = k0 + kBK < k_dim;
    if (more) load(k0 + kBK);
    const uint16_t* sa = s_a;
    const uint16_t* sb = s_b;
#pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {
      bf16x16 fb[FN];
#pragma unroll
      for (int j = 0; j < FN; ++j)
        fb[j] = load_frag_bf16(sb + (wn * TN + j * 16) * kPitch + kk, kPitch,
                               lane);
#pragma unroll
      for (int i = 0; i < FM; ++i) {
        const bf16x16 fa =
            load_frag_bf16(sa + (wm * TM + i * 16) * kPitch + kk, kPitch, lane);
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          if constexpr (BLOCK_RAW)
            part[i][j] = wmma_f16(fa, fb[j], part[i][j]);
          else if constexpr (RAW)
            acc[i][j] = wmma_f16(fa, fb[j], acc[i][j]);
          else
            acc[i][j] = wmma_bf16(fa, fb[j], acc[i][j]);
        }
      }
    }
    if constexpr (BLOCK_RAW) {
      if ((k0 + kBK) % kScaleBlock == 0) {
        const float sc = sblk[k0 / kScaleBlock] * 256.0f;
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
          for (int j = 0; j < FN; ++j) {
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] += part[i][j][e] * sc;
            part[i][j] = f32x8{};
          }
      }
    }
    if (more) {
      barrier();
      store();
      barrier();
    } else if constexpr (ACT != kActNone) {
      barrier();
    }
  }

  if constexpr ((RAW && !BLOCK_RAW) || I8_CH) {
    // Per-output-channel scale: column j*16 + col of this wave's rows.
    auto channel_scale = [&](int j) {
      const int64_t s_off = s_base + wave_row0 + j * 16 + acc_col(lane);
      float sv;
      if (s_f32) {
        sv = reinterpret_cast<const float*>(scales)[s_off];
      } else {
        const uint16_t sraw = scales[s_off];
        sv = s_f16 ? __half2float(*reinterpret_cast<const __half*>(&sraw))
                   : __uint_as_float(uint32_t(sraw) << 16);
      }
      return I8_CH ? sv : sv * 256.0f;
    };
#pragma unroll
    for (int j = 0; j < FN; ++j) {
      const float sv = channel_scale(j);
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[i][j][e] *= sv;
    }
  }

  // acc[i][j][e] = C[token row wm*TM + i*16 + acc_row(e)][n wn*TN + j*16 + col]
  if constexpr (ACT != kActNone) {
    constexpr int kHalf = BN / 2;
    float* s_up = reinterpret_cast<float*>(s_buf);  // [BM][BN/2]
    const bool up = wn >= WAVES_N / 2;
    const int col0 = (up ? wn - WAVES_N / 2 : wn) * TN;
    if (up) {
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e)
#pragma unroll
          for (int j = 0; j < FN; ++j)
            s_up[(wm * TM + i * 16 + acc_row(e, lane)) * kHalf + col0 + j * 16 +
                 acc_col(lane)] = acc[i][j][e];
    }
    barrier();
    if (!up) {
#pragma unroll
      for (int i = 0; i < FM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = wm * TM + i * 16 + acc_row(e, lane);
          const int32_t sid = s_sid[r];
          if (sid < 0) continue;
          uint16_t* crow =
              c + int64_t(sid) * ldc + n0 / 2 + col0 + acc_col(lane);
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            const float g = acc[i][j][e];
            const float u = s_up[r * kHalf + col0 + j * 16 + acc_col(lane)];
            if (RAW && !c_bf16) {
              // The next GEMM reads this as fp16.
              crow[j * 16] = f16_bits(moe_gate<ACT>(g) * u);
            } else {
              const uint32_t packed = pack_bf16x2(moe_gate<ACT>(g) * u, 0.f);
              crow[j * 16] = static_cast<uint16_t>(packed & 0xffffu);
            }
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < FM; ++i) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int32_t sid = s_sid[wm * TM + i * 16 + acc_row(e, lane)];
        if (sid < 0) continue;
        const float scale = topk_w ? topk_w[sid] : 1.f;
        uint16_t* crow = c + int64_t(sid) * ldc + n0 + wn * TN + acc_col(lane);
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          const uint32_t packed = pack_bf16x2(acc[i][j][e] * scale, 0.f);
          crow[j * 16] = static_cast<uint16_t>(packed & 0xffffu);
        }
      }
    }
  }
}

// V2 of moe_gemm_w8a16_kernel (see the header): every format staged through
// fp8x4_half_bits,
// per-channel staging scales hoisted, fragments past a wave row's last valid
// row skipped. It asks for the waves per SIMD its LDS allows, at most 6
// (w8_v2_waves): without that the scheduler took 254-256 VGPRs on the 128x128
// instances whose K loop has no global scale load (5 waves, 2 workgroups per
// WGP instead of 3); with it ~150 and no spills.
template <int BM, int BN, int WAVES_M, int WAVES_N, int ACT, int WFMT,
          int BK_STEP = kBK, bool DBUF = false>
__global__ __launch_bounds__(WAVES_M* WAVES_N* kWave)
__attribute__((amdgpu_waves_per_eu(
    w8_v2_waves<BM, BN, WAVES_M, WAVES_N, BK_STEP, DBUF>())))
void moe_gemm_w8a16_v2_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const int8_t* __restrict__ w, const uint16_t* __restrict__ scales,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded, const float* __restrict__ topk_w,
    int64_t num_valid, int top_k, int k_dim, int s_f16, int s_f32, int64_t lda,
    int64_t ldw, int64_t w_expert_stride, int64_t s_expert_stride,
    int64_t s_row_stride, int64_t ldc, int n_half, int c_bf16, int group_shift) {
  constexpr bool U8_GRP = WFMT == kWUInt8Group;
  constexpr bool RAW = WFMT == kWFp8ChannelRaw || WFMT == kWFp8BlockRaw;
  constexpr bool BLOCK_RAW = WFMT == kWFp8BlockRaw;
  // The per-channel scale goes on the accumulator after the K loop (times
  // 2^8, the staged fp16 holding value / 2^8).
  constexpr bool EPI_SCALE = WFMT == kWFp8ChannelRaw;
  // The per-channel staging scale, loaded once before the K loop.
  constexpr bool HOIST_SCALE = WFMT == kWFp8Channel;
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kStepPitch = BK_STEP + kPad;
  constexpr int kStageElems = (BM + BN) * kStepPitch;
  constexpr int kBufElems = (DBUF ? 2 : 1) * kStageElems;
  constexpr int kOutPitch = BN + 8;
  constexpr int kChunksA = BM * BK_STEP / 8;   // 16-byte bf16 chunks of A
  constexpr int kChunksB = BN * BK_STEP / 16;  // 16-byte 8-bit chunks (16 k) of W
  constexpr int kLoadsA = (kChunksA + kThreads - 1) / kThreads;
  constexpr int kLoadsB = (kChunksB + kThreads - 1) / kThreads;
  static_assert(FM >= 1 && FN >= 1 && TM % 16 == 0 && TN % 16 == 0);
  static_assert(BK_STEP % 16 == 0 && kScaleBlock % BK_STEP == 0);
  static_assert(kThreads >= BM, "liveness: one thread per row");
  static_assert(ACT == kActNone ||
                    (WAVES_N % 2 == 0 &&
                     BM * (BN / 2) * 4 <= kBufElems * 2),
                "the fused and-mul epilogue needs an even wave split and LDS "
                "for the up half");
  static_assert(ACT != kActNone || BM * kOutPitch <= kBufElems,
                "the coalesced output epilogue needs LDS for the output tile");
  // One buffer (or two stages when DBUF): s_a and s_b are carved from the
  // front, and the epilogue reuses it (up half for fused activation, or s_c
  // for coalesced w2 stores) once the main loop is done.
  __shared__ __attribute__((aligned(16))) uint16_t s_buf[kBufElems];
  __shared__ int32_t s_sid[BM];
  __shared__ uint32_t s_live[(BM + 31) / 32];

  const int mb = blockIdx.y;
  if (mb * BM >= *num_post_padded) return;
  const int expert = expert_ids[mb];
  if (expert < 0) return;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;
  const int32_t* blk = sorted_ids + int64_t(mb) * BM;
  // Whether chunk tid + i * kThreads exists (the compiler does not know that
  // tid < kThreads, so a check that always holds still masked exec).
  auto has_a = [&](int i) { return kChunksA % kThreads == 0 || tid + i * kThreads < kChunksA; };
  auto has_b = [&](int i) { return kChunksB % kThreads == 0 || tid + i * kThreads < kChunksB; };

  for (int i = tid; i < BM; i += kThreads) {
    const int32_t sid = blk[i];
    s_sid[i] = sid < num_valid ? sid : -1;
  }
  moe_live_ballot<BM>(s_live, tid < BM && blk[tid] < num_valid, tid);
  // Byte offsets of this thread's A chunks from a + k0, fixed for the K loop;
  // a padding row reads token 0's row (see the header).
  uint32_t aoff[kLoadsA];
#pragma unroll
  for (int i = 0; i < kLoadsA; ++i) {
    const int ch = tid + i * kThreads;
    aoff[i] = 0;
    if (has_a(i)) {
      const int32_t sid = blk[ch / (BK_STEP / 8)];
      const int64_t row = sid < num_valid ? sid / top_k : 0;
      aoff[i] = uint32_t((row * lda + (ch % (BK_STEP / 8)) * 8) * 2);
    }
  }
  barrier();
  // This wave row runs its fragments i < nl; fragment i is block rows
  // frow(i) ..+16, interleaved over the wave rows (moe_v2.h).
  const int nl = moe_live_frags_read<BM, WAVES_M, FM>(s_live, wm);
  auto frow = [&](int i) { return (i * WAVES_M + wm) * 16; };

  const int64_t w_base = int64_t(expert) * w_expert_stride;
  const int64_t s_base = int64_t(expert) * s_expert_stride;
  // Tile row brow -> W row. Fused and-mul: tile rows [0, BN/2) are gate rows
  // n0/2.., the rest up rows N/2 + n0/2.. (n_half = N/2); otherwise BN
  // consecutive rows.
  auto w_row = [&](int brow) -> int64_t {
    const int64_t base = ACT != kActNone ? n0 / 2 : n0;
    const bool up = ACT != kActNone && brow >= BN / 2;
    return base + (up ? int64_t(n_half - BN / 2) : 0) + brow;
  };
  // Byte offsets of this thread's W chunks from the expert's weights + k0, and
  // (block scales) the scale row of each chunk.
  uint32_t woff[kLoadsB];
  int64_t srow[kLoadsB];
#pragma unroll
  for (int i = 0; i < kLoadsB; ++i) {
    const int ch = tid + i * kThreads;
    const int64_t row = w_row(ch / (BK_STEP / 16));
    woff[i] = uint32_t(row * ldw + (ch % (BK_STEP / 16)) * 16);
    srow[i] = U8_GRP ? (s_base + row * s_row_stride)
                     : (s_base + (row / kScaleBlock) * s_row_stride);
  }
  // One per-output-channel scale (fp32, fp16 or bf16) as a float.
  auto channel_scale_raw = [&](int64_t s_off) -> float {
    if (s_f32) return reinterpret_cast<const float*>(scales)[s_off];
    const uint16_t sraw = scales[s_off];
    return s_f16 ? __half2float(*reinterpret_cast<const __half*>(&sraw))
                 : __uint_as_float(uint32_t(sraw) << 16);
  };

  typedef uint32_t stage_a_t __attribute__((ext_vector_type(4 * kLoadsA)));
  typedef uint32_t stage_b_t __attribute__((ext_vector_type(4 * kLoadsB)));
  stage_a_t ra = {};
  stage_b_t rb = {};
  // Staging scale per B chunk: hoisted per-channel scale * 2^8,
  // or the K block's fp32 scale (block-scaled), or raw scale bits (u8_w8a16),
  // loaded with the tile and converted only in store().
  float rs[U8_GRP ? 1 : kLoadsB];
  uint32_t rsb[U8_GRP ? kLoadsB : 1];
  if constexpr (HOIST_SCALE) {
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      const float s =
          has_b(i) ? channel_scale_raw(s_base + w_row(ch / (BK_STEP / 16))) : 0.f;
      rs[i] = s * 256.0f;
    }
  }

  auto load = [&](int k0) {
    const char* ak = reinterpret_cast<const char*>(a + k0);
    const char* wk = reinterpret_cast<const char*>(w + w_base + k0);
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      if (has_a(i)) {
        const uint4 v = *reinterpret_cast<const uint4*>(ak + aoff[i]);
        ra[4 * i] = v.x, ra[4 * i + 1] = v.y, ra[4 * i + 2] = v.z, ra[4 * i + 3] = v.w;
      }
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      if (has_b(i)) {
        const uint4 v = *reinterpret_cast<const uint4*>(wk + woff[i]);
        if constexpr (WFMT == kWFp8Block) {
          const int k16 = ((tid + i * kThreads) % (BK_STEP / 16)) * 16;
          rs[i] = reinterpret_cast<const float*>(scales)[srow[i] + (k0 + k16) / kScaleBlock];
        } else if constexpr (U8_GRP) {
          const int k16 = ((tid + i * kThreads) % (BK_STEP / 16)) * 16;
          const int64_t s_off = srow[i] + ((k0 + k16) >> group_shift);
          rsb[i] = s_f32 ? reinterpret_cast<const uint32_t*>(scales)[s_off]
                         : uint32_t(scales[s_off]);
        }
        rb[4 * i] = v.x, rb[4 * i + 1] = v.y, rb[4 * i + 2] = v.z, rb[4 * i + 3] = v.w;
      }
    }
  };
  auto store = [&]([[maybe_unused]] int st) {
    uint16_t* sa = s_buf + (DBUF ? st * kStageElems : 0);
    uint16_t* sb = sa + BM * kStepPitch;
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      if (has_a(i))
        *reinterpret_cast<uint4*>(sa + (ch / (BK_STEP / 8)) * kStepPitch +
                                  (ch % (BK_STEP / 8)) * 8) =
            make_uint4(ra[4 * i], ra[4 * i + 1], ra[4 * i + 2], ra[4 * i + 3]);
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      if (!has_b(i)) continue;
      uint16_t* dst =
          sb + (ch / (BK_STEP / 16)) * kStepPitch + (ch % (BK_STEP / 16)) * 16;
      uint32_t o[8];
      if constexpr (U8_GRP) {
        const uint16_t raw16 = static_cast<uint16_t>(rsb[i]);
        const float sc = s_f32   ? __uint_as_float(rsb[i])
                         : s_f16 ? __half2float(*reinterpret_cast<const __half*>(&raw16))
                                 : __uint_as_float(uint32_t(raw16) << 16);
        float f[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint32_t wd = rb[4 * i + q] ^ 0x80808080u;
          f[4 * q] = static_cast<float>(static_cast<int8_t>(wd & 0xFFu)) * sc;
          f[4 * q + 1] = static_cast<float>(static_cast<int8_t>((wd >> 8) & 0xFFu)) * sc;
          f[4 * q + 2] = static_cast<float>(static_cast<int8_t>((wd >> 16) & 0xFFu)) * sc;
          f[4 * q + 3] = static_cast<float>(static_cast<int8_t>((wd >> 24) & 0xFFu)) * sc;
        }
        o[0] = pack_bf16x2(f[0], f[1]);
        o[1] = pack_bf16x2(f[2], f[3]);
        o[2] = pack_bf16x2(f[4], f[5]);
        o[3] = pack_bf16x2(f[6], f[7]);
        o[4] = pack_bf16x2(f[8], f[9]);
        o[5] = pack_bf16x2(f[10], f[11]);
        o[6] = pack_bf16x2(f[12], f[13]);
        o[7] = pack_bf16x2(f[14], f[15]);
      } else {
        // 16 e4m3 bytes -> 8 fp16 pairs (value / 2^8), then as the format
        // stages them: raw as-is, else bf16(w * s) rounded exactly as V1
        // does.
        uint32_t h[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) fp8x4_half_bits(rb[4 * i + q], h[2 * q], h[2 * q + 1]);
        const float sc = WFMT == kWFp8Block ? rs[i] * 256.0f : HOIST_SCALE ? rs[i] : 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          if constexpr (RAW) {
            o[p] = h[p];
          } else {
            const half2 hv = *reinterpret_cast<const half2*>(&h[p]);
            o[p] = pack_bf16x2(__half2float(hv.x) * sc, __half2float(hv.y) * sc);
          }
        }
      }
      *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<uint4*>(dst + 8) = make_uint4(o[4], o[5], o[6], o[7]);
    }
  };

  f32x8 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = f32x8{};
  // Block-scaled raw: each 128-wide K block accumulates in `part`, then is
  // folded into `acc` with its scale.
  f32x8 part[BLOCK_RAW ? FM : 1][BLOCK_RAW ? FN : 1];
  if constexpr (BLOCK_RAW) {
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int j = 0; j < FN; ++j) part[i][j] = f32x8{};
  }
  // This wave's rows of the weight tile, as global weight rows: its TN rows lie
  // in one 128-row scale block (the fused gate/up halves are 64-aligned).
  const int64_t wave_row0 = w_row(wn * TN);
  const float* sblk =
      BLOCK_RAW ? reinterpret_cast<const float*>(scales) + s_base +
                      (wave_row0 / kScaleBlock) * s_row_stride
                : nullptr;

  load(0);
  store(0);
  barrier();
  // The K loop over this wave row's first NL fragments, one copy per NL
  // (moe_with_nl): a branch per fragment inside the K step made the
  // block-scaled instances spill.
  auto kloop = [&]<int NL>() {
    [[maybe_unused]] int stage = 0;
    [[maybe_unused]] float cur_sc = 0.f;
    for (int k0 = 0; k0 < k_dim; k0 += BK_STEP) {
      if constexpr (BLOCK_RAW) {
        if ((k0 % kScaleBlock) == 0) cur_sc = sblk[k0 / kScaleBlock];
      }
      const bool more = k0 + BK_STEP < k_dim;
      if (more) load(k0 + BK_STEP);
      const uint16_t* sa = s_buf + (DBUF ? stage * kStageElems : 0);
      const uint16_t* sb = sa + BM * kStepPitch;
#pragma unroll
      for (int kk = 0; kk < BK_STEP; kk += 16) {
        bf16x16 fb[FN];
#pragma unroll
        for (int j = 0; j < FN; ++j)
          fb[j] = load_frag_v2(sb + (wn * TN + j * 16) * kStepPitch + kk,
                               kStepPitch, lane);
#pragma unroll
        for (int i = 0; i < NL; ++i) {
          const bf16x16 fa =
              load_frag_v2(sa + frow(i) * kStepPitch + kk, kStepPitch, lane);
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            if constexpr (BLOCK_RAW)
              part[i][j] = wmma_f16(fa, fb[j], part[i][j]);
            else if constexpr (RAW)
              acc[i][j] = wmma_f16(fa, fb[j], acc[i][j]);
            else
              acc[i][j] = wmma_bf16(fa, fb[j], acc[i][j]);
          }
        }
      }
      if constexpr (BLOCK_RAW) {
        if ((k0 + BK_STEP) % kScaleBlock == 0) {
          const float sc = cur_sc * 256.0f;
#pragma unroll
          for (int i = 0; i < NL; ++i)
#pragma unroll
            for (int j = 0; j < FN; ++j) {
#pragma unroll
              for (int e = 0; e < 8; ++e) acc[i][j][e] += part[i][j][e] * sc;
              part[i][j] = f32x8{};
            }
        }
      }
      if constexpr (DBUF) {
        if (more) store(stage ^ 1);
        barrier();
        stage ^= 1;
      } else {
        if (more) {
          barrier();
          store(0);
          barrier();
        } else {
          barrier();
        }
      }
    }
  };
  moe_with_nl<FM>(nl, kloop);

  if constexpr (EPI_SCALE) {
    // Per-output-channel scale: column j*16 + col of this wave's rows.
#pragma unroll
    for (int j = 0; j < FN; ++j) {
      const float sv = channel_scale_raw(s_base + wave_row0 + j * 16 + acc_col(lane)) * 256.0f;
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[i][j][e] *= sv;
    }
  }

  // acc[i][j][e] = C[token row frow(i) + acc_row(e)][n wn*TN + j*16 + col]
  if constexpr (ACT != kActNone) {
    constexpr int kHalf = BN / 2;
    float* s_up = reinterpret_cast<float*>(s_buf);  // [BM][BN/2]
    const bool up = wn >= WAVES_N / 2;
    const int col0 = (up ? wn - WAVES_N / 2 : wn) * TN;
    if (up) {
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e)
#pragma unroll
          for (int j = 0; j < FN; ++j)
            s_up[(frow(i) + acc_row(e, lane)) * kHalf + col0 + j * 16 + acc_col(lane)] =
                acc[i][j][e];
    }
    barrier();
    if (!up) {
#pragma unroll
      for (int i = 0; i < FM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = frow(i) + acc_row(e, lane);
          const int32_t sid = s_sid[r];
          if (sid < 0) continue;
          uint16_t* crow = c + int64_t(sid) * ldc + n0 / 2 + col0 + acc_col(lane);
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            const float g = acc[i][j][e];
            const float u = s_up[r * kHalf + col0 + j * 16 + acc_col(lane)];
            if (RAW && !c_bf16) {
              // The next GEMM reads this as fp16.
              crow[j * 16] = f16_bits(moe_gate<ACT>(g) * u);
            } else {
              const uint32_t packed = pack_bf16x2(moe_gate<ACT>(g) * u, 0.f);
              crow[j * 16] = static_cast<uint16_t>(packed & 0xffffu);
            }
          }
        }
      }
    }
  } else {
    // Coalesced 16-byte bf16 row stores through LDS.
    uint16_t* s_c = reinterpret_cast<uint16_t*>(s_buf);  // [BM][kOutPitch]
#pragma unroll
    for (int i = 0; i < FM; ++i) {
      if (i >= nl) break;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = frow(i) + acc_row(e, lane);
        const int32_t sid = s_sid[r];
        if (sid < 0) continue;
        const float scale = topk_w ? topk_w[sid] : 1.f;
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          const uint32_t packed = pack_bf16x2(acc[i][j][e] * scale, 0.f);
          s_c[r * kOutPitch + wn * TN + j * 16 + acc_col(lane)] =
              static_cast<uint16_t>(packed & 0xffffu);
        }
      }
    }
    barrier();
    constexpr int kPieces = BN / 8;  // 16-byte pieces per row
    for (int p = tid; p < BM * kPieces; p += kThreads) {
      const int r = p / kPieces, q = p % kPieces;
      const int32_t sid = s_sid[r];
      if (sid < 0) continue;
      *reinterpret_cast<uint4*>(c + int64_t(sid) * ldc + n0 + q * 8) =
          *reinterpret_cast<const uint4*>(s_c + r * kOutPitch + q * 8);
    }
  }
}
}  // namespace

namespace {

struct MoeW8Launch {
  uint16_t* c;
  const uint16_t* a;
  const int8_t* w;
  const uint16_t* scales;
  const int32_t* sorted_ids;
  const int32_t* expert_ids;
  const int32_t* num_post_padded;
  const float* topk_w;
  int64_t num_valid;
  int top_k, k_dim, s_f16, s_f32;
  int64_t lda, ldw, w_expert_stride, s_expert_stride, s_row_stride, ldc;
  int n_half;
  int c_bf16;
  int group_shift;
  dim3 grid;
  hipStream_t stream;
};

template <int BM, int BN, int WM, int WN, int ACT, int WFMT, bool V2,
          int BK_STEP = kBK, bool DBUF = false>
inline void launch_moe_w8(const MoeW8Launch& m) {
  if constexpr (V2) {
    moe_gemm_w8a16_v2_kernel<BM, BN, WM, WN, ACT, WFMT, BK_STEP, DBUF>
        <<<m.grid, WM * WN * kWave, 0, m.stream>>>(
            m.c, m.a, m.w, m.scales, m.sorted_ids, m.expert_ids,
            m.num_post_padded, m.topk_w, m.num_valid, m.top_k, m.k_dim, m.s_f16,
            m.s_f32, m.lda, m.ldw, m.w_expert_stride, m.s_expert_stride,
            m.s_row_stride, m.ldc, m.n_half, m.c_bf16, m.group_shift);
  } else {
    moe_gemm_w8a16_kernel<BM, BN, WM, WN, ACT, WFMT>
        <<<m.grid, WM * WN * kWave, 0, m.stream>>>(
            m.c, m.a, m.w, m.scales, m.sorted_ids, m.expert_ids,
            m.num_post_padded, m.topk_w, m.num_valid, m.top_k, m.k_dim, m.s_f16,
            m.s_f32, m.lda, m.ldw, m.w_expert_stride, m.s_expert_stride,
            m.s_row_stride, m.ldc, m.n_half, m.c_bf16, m.group_shift);
  }
}

struct W8Fmt {
  int act;
  bool raw, block, v2, i8, u8_grp;
  int fp8_cfg;
};

template <int BM, int BN, int WM, int WN, int WF, bool V2,
          int BK_STEP = kBK, bool DBUF = false>
inline void launch_w8_act(const MoeW8Launch& m, int act) {
  if (act == kActNone)
    launch_moe_w8<BM, BN, WM, WN, kActNone, WF, V2, BK_STEP, DBUF>(m);
  else if (act == kActSilu)
    launch_moe_w8<BM, BN, WM, WN, kActSilu, WF, V2, BK_STEP, DBUF>(m);
  else
    launch_moe_w8<BM, BN, WM, WN, kActGeluTanh, WF, V2, BK_STEP, DBUF>(m);
}

template <int BM, int BN, int WM, int WN, bool V2>
inline void dispatch_w8_fmt(const MoeW8Launch& m, const W8Fmt& f) {
  if (f.i8) {
    if constexpr (!V2) launch_w8_act<BM, BN, WM, WN, kWInt8Channel, false>(m, f.act);
    return;
  }
  if (f.u8_grp) {
    launch_w8_act<BM, BN, WM, WN, kWUInt8Group, V2>(m, f.act);
    return;
  }
  if (f.raw && f.block) {
    if constexpr (V2 && (BM == 64 || BM == 128) && BN == 128) {
      if (f.fp8_cfg == 1) {
        launch_w8_act<BM, BN, WM, WN, kWFp8BlockRaw, V2, 32, true>(m, f.act);
        return;
      }
    }
    launch_w8_act<BM, BN, WM, WN, kWFp8BlockRaw, V2>(m, f.act);
  } else if (f.raw)
    launch_w8_act<BM, BN, WM, WN, kWFp8ChannelRaw, V2>(m, f.act);
  else if (f.block)
    launch_w8_act<BM, BN, WM, WN, kWFp8Block, V2>(m, f.act);
  else
    launch_w8_act<BM, BN, WM, WN, kWFp8Channel, V2>(m, f.act);
}

// V2 covers the tiles the plugin's tables use (16x64, 32x64, 64x64, 64x128,
// 128x128); 128x64 and 64x256 keep V1 (their V2 instances spilled: block-
// scaled raw 128x64, per-channel / block-scaled bf16-staging 64x256).
template <int BM, int BN>
constexpr bool w8_v2_tile() {
  return !(BM == 128 && BN == 64) && !(BM == 64 && BN == 256);
}

template <int BM, int BN, int WM, int WN>
inline void dispatch_w8(const MoeW8Launch& m, const W8Fmt& f) {
  if constexpr (w8_v2_tile<BM, BN>()) {
    if (f.v2) {
      dispatch_w8_fmt<BM, BN, WM, WN, true>(m, f);
      return;
    }
  }
  dispatch_w8_fmt<BM, BN, WM, WN, false>(m, f);
}

}  // namespace

// a: [rows, K] bf16 (fp16 raw; row = sid / top_k); w: float8_e4m3fn
// [E, N, K] (row pitch in bytes); scales: fp32 block scales
// [E, N/128, K/128], or per output channel (fp32, bf16 or fp16, [E, N] /
// [E, N, 1]); c: [num_valid, N] view
// (row = sid) or [num_valid, N/2] with silu_mul. Same epilogue contract as
// moe_gemm_bf16: `activation` is "silu" or "gelu_tanh".
static void moe_gemm_impl(torch::Tensor& c, const torch::Tensor& a,
                          const torch::Tensor& w, const torch::Tensor& scales,
                          const torch::Tensor& sorted_ids,
                          const torch::Tensor& expert_ids,
                          const torch::Tensor& num_post_padded,
                          const std::optional<torch::Tensor>& topk_weights,
                          int64_t top_k, int64_t block_m, int64_t block_n,
                          bool silu_mul, c10::string_view activation,
                          bool raw, bool i8 = false, bool u8_grp = false,
                          int64_t group_size = 0) {
  const bool s_f16 = scales.scalar_type() == at::kHalf;
  const bool s_f32 = scales.scalar_type() == at::kFloat;
  // Raw: fp16 activations in, fp16 out when the activation is fused (the next
  // GEMM's input) and bf16 out otherwise; a bf16 c keeps the fused activation
  // bf16 for models whose intermediate leaves the fp16 range.
  const at::ScalarType a_type = raw ? at::kHalf : at::kBFloat16;
  const at::ScalarType w_type = u8_grp ? at::kByte : i8 ? at::kChar : at::kFloat8_e4m3fn;
  const bool c_bf16 = c.scalar_type() == at::kBFloat16;
  const at::ScalarType c_type =
      raw && silu_mul && !c_bf16 ? at::kHalf : at::kBFloat16;
  TORCH_CHECK(a.scalar_type() == a_type &&
                  w.scalar_type() == w_type &&
                  (scales.scalar_type() == at::kBFloat16 || s_f16 || s_f32) &&
                  c.scalar_type() == c_type,
              "moe_gemm_w8a16: a ", a_type, ", c ", c_type,
              "; scales bf16, fp16 or fp32; w ", w_type);

  TORCH_CHECK(a.dim() == 2 && w.dim() == 3 && c.dim() == 2, "bad ranks");
  TORCH_CHECK(scales.dim() == 2 || scales.dim() == 3, "scales must be [E, N] or 3-D");
  const int64_t n = w.size(1), k = w.size(2);
  TORCH_CHECK(a.size(1) == k && c.size(1) == (silu_mul ? n / 2 : n),
              "shape mismatch");
  // Block scales: fp32 [E, ceil(N/128), K/128]; u8_w8a16: [E, N, K / group];
  // else per channel.
  const bool block = !u8_grp && scales.dim() == 3 && scales.size(1) != n;
  TORCH_CHECK(!(i8 && block), "moe_gemm_i8_w8a16: per-channel scales only");
  if (u8_grp) {
    TORCH_CHECK(scales.dim() == 3 &&
                    (group_size == 16 || group_size == 32 || group_size == 64 ||
                     group_size == 128) &&
                    k % group_size == 0 && scales.size(0) == w.size(0) &&
                    scales.size(1) == n && scales.size(2) == k / group_size,
                "u8_w8a16 scales must be [E, N, K / group] with group in {16, 32, 64, 128}");
  } else if (block) {
    TORCH_CHECK(s_f32 && n % kScaleBlock == 0 && k % kScaleBlock == 0 &&
                    scales.size(0) == w.size(0) &&
                    scales.size(1) == n / kScaleBlock &&
                    scales.size(2) == k / kScaleBlock,
                "block scales must be fp32 [E, N/128, K/128]");
  } else {
    TORCH_CHECK(scales.size(0) == w.size(0) && scales.size(1) == n &&
                    (scales.dim() == 2 || scales.size(2) == 1),
                "scales must be [E, N] or [E, N, 1]");
  }
  TORCH_CHECK(a.stride(1) == 1 && w.stride(2) == 1 && c.stride(1) == 1 &&
                  scales.stride(scales.dim() - 1) == 1,
              "last dims must be contiguous");
  TORCH_CHECK(!silu_mul || (n % 2 == 0 && !topk_weights),
              "silu_mul needs even N and no topk weights");
  TORCH_CHECK(activation == "silu" || activation == "gelu_tanh",
              "activation must be silu or gelu_tanh, got ", activation);
  TORCH_CHECK(k % kBK == 0 && n % block_n == 0, "K % ", kBK,
              " and N % block_n");
  TORCH_CHECK(a.stride(0) % 8 == 0 && w.stride(1) % 8 == 0 &&
                  w.stride(0) % 8 == 0 &&
                  (!u8_grp || (w.stride(1) % 16 == 0 && w.stride(0) % 16 == 0)),
              "16-byte aligned rows required");
  TORCH_CHECK(sorted_ids.scalar_type() == at::kInt &&
                  expert_ids.scalar_type() == at::kInt &&
                  num_post_padded.scalar_type() == at::kInt,
              "routing tensors must be int32");
  TORCH_CHECK(expert_ids.numel() * block_m >= sorted_ids.numel(),
              "expert_ids too short for block_m ", block_m);
  const float* tw = nullptr;
  if (topk_weights) {
    TORCH_CHECK(topk_weights->scalar_type() == at::kFloat &&
                    topk_weights->is_contiguous() &&
                    topk_weights->numel() == c.size(0),
                "topk_weights must be contiguous fp32 [num_valid]");
    tw = topk_weights->data_ptr<float>();
  }

  const dim3 grid(n / block_n, expert_ids.numel());
  auto stream = at::hip::getCurrentHIPStream();
  const int act = !silu_mul ? kActNone
                  : activation == "gelu_tanh" ? kActGeluTanh
                                              : kActSilu;
  const MoeW8Launch m{
      reinterpret_cast<uint16_t*>(c.data_ptr()),
      reinterpret_cast<const uint16_t*>(a.data_ptr()),
      reinterpret_cast<const int8_t*>(w.data_ptr()),
      reinterpret_cast<const uint16_t*>(scales.data_ptr()),
      sorted_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(),
      num_post_padded.data_ptr<int32_t>(),
      tw,
      c.size(0),
      int(top_k),
      int(k),
      int(s_f16),
      int(s_f32),
      a.stride(0),
      w.stride(1),
      w.stride(0),
      scales.stride(0),
      (block || u8_grp) ? scales.stride(1) : 0,
      c.stride(0),
      int(n / 2),
      int(c_bf16),
      u8_grp ? __builtin_ctz(unsigned(group_size)) : 0,
      grid,
      stream};
  // The V2 kernels (bitwise V1) unless STRIX_MOE_STAGE_V2=0 (read per call,
  // for A/B). V2 addresses A and W with 32-bit byte offsets (rows * pitch +
  // one K step); larger operands, never seen in practice, take V1.
  const bool v2 = !i8 && moe_stage_v2_enabled() &&
                  (a.size(0) * a.stride(0) + 64) * 2 < (int64_t(1) << 32) &&
                  n * w.stride(1) + 64 < (int64_t(1) << 32) &&
                  (silu_mul ||
                   (c.stride(0) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(c.data_ptr()) % 16 == 0));
  const W8Fmt f{act, raw, block, v2, i8, u8_grp, moe_fp8_cfg()};
  if (block_m == 16 && block_n == 64) dispatch_w8<16, 64, 1, 4>(m, f);
  else if (block_m == 32 && block_n == 64) dispatch_w8<32, 64, 2, 2>(m, f);
  else if (block_m == 64 && block_n == 64) dispatch_w8<64, 64, 2, 2>(m, f);
  else if (block_m == 64 && block_n == 128) dispatch_w8<64, 128, 2, 4>(m, f);
  else if (block_m == 128 && block_n == 64) dispatch_w8<128, 64, 2, 2>(m, f);
  else if (block_m == 128 && block_n == 128) dispatch_w8<128, 128, 4, 2>(m, f);
  else if (block_m == 64 && block_n == 256) dispatch_w8<64, 256, 2, 4>(m, f);
  else TORCH_CHECK(false, "unsupported block_m/block_n ", block_m, "/", block_n);
}

// bf16 activations, every weight staged as bf16(w * s).
void moe_gemm_fp8(torch::Tensor& c, const torch::Tensor& a,
                  const torch::Tensor& w, const torch::Tensor& scales,
                  const torch::Tensor& sorted_ids,
                  const torch::Tensor& expert_ids,
                  const torch::Tensor& num_post_padded,
                  const std::optional<torch::Tensor>& topk_weights,
                  int64_t top_k, int64_t block_m, int64_t block_n,
                  bool silu_mul, c10::string_view activation) {
  moe_gemm_impl(c, a, w, scales, sorted_ids, expert_ids, num_post_padded,
                topk_weights, top_k, block_m, block_n, silu_mul, activation,
                false);
}


// Raw FP8: fp16 activations, fp16 output when silu_mul (see the header). Same
// weight and scale layouts as moe_gemm_fp8.
void moe_gemm_fp8_raw(torch::Tensor& c, const torch::Tensor& a,
                      const torch::Tensor& w, const torch::Tensor& scales,
                      const torch::Tensor& sorted_ids,
                      const torch::Tensor& expert_ids,
                      const torch::Tensor& num_post_padded,
                      const std::optional<torch::Tensor>& topk_weights,
                      int64_t top_k, int64_t block_m, int64_t block_n,
                      bool silu_mul, c10::string_view activation) {
  moe_gemm_impl(c, a, w, scales, sorted_ids, expert_ids, num_post_padded,
                topk_weights, top_k, block_m, block_n, silu_mul, activation,
                true);
}

// Int8 experts [E, N, K] with bf16 activations (W8A16) and per-channel scales.
void moe_gemm_i8_w8a16(torch::Tensor& c, const torch::Tensor& a,
                       const torch::Tensor& w, const torch::Tensor& scales,
                       const torch::Tensor& sorted_ids,
                       const torch::Tensor& expert_ids,
                       const torch::Tensor& num_post_padded,
                       const std::optional<torch::Tensor>& topk_weights,
                       int64_t top_k, int64_t block_m, int64_t block_n,
                       bool silu_mul, c10::string_view activation) {
  moe_gemm_impl(c, a, w, scales, sorted_ids, expert_ids, num_post_padded,
                topk_weights, top_k, block_m, block_n, silu_mul, activation,
                false, true);
}

// Compressed-tensors W8A16 experts (excess-128 uint8 [E, N, K]) with bf16
// activations and per-group scales [E, N, K / group] (group in {16, 32, 64, 128}).
void moe_gemm_u8_w8a16(torch::Tensor& c, const torch::Tensor& a,
                       const torch::Tensor& w, const torch::Tensor& scales,
                       const torch::Tensor& sorted_ids,
                       const torch::Tensor& expert_ids,
                       const torch::Tensor& num_post_padded,
                       const std::optional<torch::Tensor>& topk_weights,
                       int64_t top_k, int64_t block_m, int64_t block_n,
                       bool silu_mul, c10::string_view activation,
                       int64_t group_size) {
  moe_gemm_impl(c, a, w, scales, sorted_ids, expert_ids, num_post_padded,
                topk_weights, top_k, block_m, block_n, silu_mul, activation,
                false, false, true, group_size);
}

}  // namespace strix
