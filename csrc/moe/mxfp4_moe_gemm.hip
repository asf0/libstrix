// SPDX-License-Identifier: GPL-3.0-only
// MXFP4 W4A16 expert GEMM over vLLM's moe_align_block_size layout
// (NemoChonk-Nano-95B-A7B-Preview routed experts): mxfp4_wmma_gemm's decode
// and main loop on moe_gemm_w4a16's block ownership. One block owns BM sorted
// ids of one expert and BN output columns, and
//   C[sid, n] = act(sum_k A[sid / a_top_k, k] * W[expert(sid), n, k]) (* w[sid])
// for every valid sorted id sid (sid >= num_valid is moe_align_block_size's
// padding; a negative one is skipped the same way).
//
// The checkpoint's weights are OCP MXFP4 exactly as the dense kernel reads
// Quark's: packed e2m1 nibbles uint8 [E, N, K/2] (low nibble = even k) with
// one UE8M0 byte per 32 elements, uint8 [E, N, K/32] (byte s scales its
// block by 2^(s - 127); s == 0 is a zero block). They are decoded to bf16 as
// they are staged into LDS - the scale folded into the exponent bits, exact
// because an e2m1 value has at most one mantissa bit - so the main loop is
// the plain bf16 WMMA loop of moe_gemm_w4a16 and no per-forward dequantized
// weight copy exists. NemoChonk-Nano: E = 512, top_k = 10, w1 (K = 768,
// N = 4096, non-gated) with the fused activation, w2 (K = 4096, N = 768)
// with the routing weights.
//
// ACT = clamped_relu2 (act_type 1) fuses vLLM PR #75400's mlp.py activation
// into the w1 GEMM: clamp_scale * tanh(v / clamp_scale), optionally rounded
// through bf16 (round_clamp: .to(bfloat16).float() is pack_bf16x2's RTNE),
// then relu().square(). It is elementwise, so unlike moe_gemm_w4a16's
// silu_and_mul epilogue it needs no paired columns and no extra LDS.
//
// mul_routed_weight selects the w2 calling convention (vLLM's Triton
// MUL_ROUTED_WEIGHT): a is [M, K] token rows indexed sid / top_k when false
// (w1), [M * top_k, K] slot rows indexed by sid itself when true (w2), and
// topk_weights[sid] scales the output. The kernel takes a_top_k (1 when
// mul_routed_weight) so both are the one expression sid / a_top_k, as
// moe_gemm_w4a16's callers pass top_k = 1 for w2.
//
// The kernel runs the 16-row fragments of a block that hold a valid row
// (moe_v2.h): moe_align pads each expert's rows up to BM, so a block often
// holds far fewer valid rows than BM. Fragment i holds block rows
// (i * WAVES_M + wm) * 16 ..+16, interleaved over the wave rows, so a partly
// filled block spreads over all of them instead of landing on wave row 0.
// The routing weight is hoisted out of the epilogue into s_tw (it was one
// scattered topk_w[sid] load per output row), BK is a template parameter (64 K
// per step: a 128-K step halves the WGP occupancy and measured slower at every
// token count, so only the benchmark configs stage 128), each CTA starts its K
// loop at a different chunk (STAGGER) so power-of-two ldw row strides spread
// over the DRAM channels, a BK 128 step loads the four e8m0 bytes of a scale
// quad with one aligned uint32 and shuffles it to the quad, and the kernel asks
// for the occupancy its LDS allows (mx4_moe_waves). The arithmetic is
// unchanged - the same bf16 WMMAs on the same operands, the same decode - so
// only STAGGER's K order and the skipped padding rows differ from the plain
// loop.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"
#include "moe_v2.h"

namespace strix {
namespace {

constexpr int kBlock = 32;  // elements per e8m0 scale byte
constexpr int kBK = 64;     // K granularity the op requires (K % 64 == 0)
constexpr int kPad = 8;     // LDS row pitch BK + kPad keeps 16-byte alignment

enum Act : int { kActNone = 0, kActClampedRelu2 = 1 };

// Exact bf16 LUT for {0, 0.5, 1, 1.5, 2, 3, 4, 6} * 2^(s - 127), built once
// per 32-element block so 8 nibbles decode in 14 v_perm_b32/bitops instead
// of ~80 scalar ops.
__device__ __forceinline__ void mxfp4_scale_lut(
    uint32_t s, uint32_t& hiLo, uint32_t& hiHi, uint32_t& loLo,
    uint32_t& loHi, uint32_t& sign_mask) {
  if (s == 0u) {
    hiLo = hiHi = loLo = loHi = sign_mask = 0u;
    return;
  }
  sign_mask = 0x80808080u;
  if (s & 1u) {
    const uint32_t h0 = ((s - 1u) >> 1) & 0xffu;
    const uint32_t h1 = (h0 + 1u) & 0xffu;
    hiLo = (h0 << 24) | (h0 << 16) | (h0 << 8);
    hiHi = (h1 << 24) | (h1 << 16) | (h1 << 8) | h1;
    loLo = 0xC0800000u;
    loHi = 0xC0804000u;
  } else {
    const uint32_t h0 = ((s >> 1) - 1u) & 0xffu;
    const uint32_t h1 = (h0 + 1u) & 0xffu;
    const uint32_t h2 = (h0 + 2u) & 0xffu;
    hiLo = (h1 << 24) | (h1 << 16) | (h0 << 8);
    hiHi = (h2 << 24) | (h2 << 16) | (h1 << 8) | h1;
    loLo = 0x40008000u;
    loHi = 0x4000C080u;
  }
}

__device__ __forceinline__ void decode_fp4x8_lut(
    uint32_t word, uint32_t hiLo, uint32_t hiHi, uint32_t loLo,
    uint32_t loHi, uint32_t sign_mask, uint32_t& w0, uint32_t& w1,
    uint32_t& w2, uint32_t& w3) {
  const uint32_t sel_e = word & 0x07070707u;
  const uint32_t sel_o = (word >> 4) & 0x07070707u;
  const uint32_t hi_e = __builtin_amdgcn_perm(hiHi, hiLo, sel_e) |
                        ((word << 4) & sign_mask);
  const uint32_t lo_e = __builtin_amdgcn_perm(loHi, loLo, sel_e);
  const uint32_t hi_o = __builtin_amdgcn_perm(hiHi, hiLo, sel_o) |
                        (word & sign_mask);
  const uint32_t lo_o = __builtin_amdgcn_perm(loHi, loLo, sel_o);
  const uint32_t e02 = __builtin_amdgcn_perm(hi_e, lo_e, 0x05010400u);
  const uint32_t e46 = __builtin_amdgcn_perm(hi_e, lo_e, 0x07030602u);
  const uint32_t o13 = __builtin_amdgcn_perm(hi_o, lo_o, 0x05010400u);
  const uint32_t o57 = __builtin_amdgcn_perm(hi_o, lo_o, 0x07030602u);
  w0 = __builtin_amdgcn_perm(o13, e02, 0x05040100u);
  w1 = __builtin_amdgcn_perm(o13, e02, 0x07060302u);
  w2 = __builtin_amdgcn_perm(o57, e46, 0x05040100u);
  w3 = __builtin_amdgcn_perm(o57, e46, 0x07060302u);
}

// vLLM PR #75400's clamped_relu2 on one fp32 accumulator. The division is a
// division, not a reciprocal product: the reference divides. fmaxf(NaN, 0)
// is 0 where torch's relu keeps NaN, which finite bf16 inputs cannot produce.
__device__ __forceinline__ float clamped_relu2(float v, float clamp_scale,
                                               float inv_clamp, int round_clamp) {
  if (v <= 0.f) return 0.f;
  const float e = __builtin_amdgcn_exp2f((v * inv_clamp) * -2.8853900817779268f);
  float c = clamp_scale * ((1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e));
  if (round_clamp) c = bf16_lo(pack_bf16x2(c, 0.f));
  c = fmaxf(c, 0.f);
  return c * c;
}

// load_frag_bf16 (strix_common.h) rebuilds a fragment element by element and
// the compiler re-packs it before every fp16 WMMA; this loads the two 16-byte
// LDS rows as one bit cast instead (moe_gemm_w8a16.hip's V2 fragments).
// STRIX_MX4_FRAG_V2=0 keeps the V1 helper, for an A/B of the fragment loads.
#ifndef STRIX_MX4_FRAG_V2
  #define STRIX_MX4_FRAG_V2 1
#endif
#if STRIX_MX4_FRAG_V2
__device__ __forceinline__ bf16x16 load_frag_v2(const uint16_t* base,
                                                int64_t ld, int lane) {
  typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
  const uint4* p = reinterpret_cast<const uint4*>(base + (lane % 16) * ld);
  const uint4 lo = p[0], hi = p[1];
  const u32x8 v = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  return __builtin_bit_cast(bf16x16, v);
}
#endif

// The fragment load the K loop runs: the bit-cast one by default, the
// element-wise one under STRIX_MX4_FRAG_V2=0.
__device__ __forceinline__ bf16x16 mx4_load_frag(const uint16_t* base,
                                                 int64_t ld, int lane) {
#if STRIX_MX4_FRAG_V2
  return load_frag_v2(base, ld, lane);
#else
  return load_frag_bf16(base, ld, lane);
#endif
}

// The LDS one tile instance allocates, and the waves per SIMD
// (amdgpu_waves_per_eu, moe_v2.h) that lets it run: the A + B tiles at pitch
// BK + kPad, s_sid, s_arow, s_live and the routing weight hoisted out of the
// epilogue into s_tw (the non-activated path only). Without the request the
// scheduler trades occupancy for ILP; asking for more than the LDS allows would
// only make it spill.
template <int BM, int BN, int ACT, int BK>
constexpr int mx4_moe_lds_bytes() {
  return ((BM + BN) * (BK + kPad)) * 2 + BM * (4 + 8) + ((BM + 31) / 32) * 4 +
         (ACT == kActNone ? BM * 4 : 0);
}
template <int BM, int BN, int WAVES_M, int WAVES_N, int ACT, int BK>
constexpr int mx4_moe_waves() {
  // LDS is allocated in 512-byte granules: asking for the unrounded figure
  // makes the linker miss the target on the small tiles ("desired occupancy
  // was 11, final occupancy is 10").
  return moe_v2_waves<WAVES_M * WAVES_N * kWave>(
      ((mx4_moe_lds_bytes<BM, BN, ACT, BK>() + 511) / 512) * 512);
}

// The occupancy request above, as a macro so a build can drop it:
// STRIX_MX4_WAVES_ATTR=0 leaves the attribute out, for an A/B of what the hint
// itself is worth (variadic: the tile's template arguments hold commas).
#ifndef STRIX_MX4_WAVES_ATTR
  #define STRIX_MX4_WAVES_ATTR 1
#endif
#if STRIX_MX4_WAVES_ATTR
  #define MX4_MOE_WAVES_ATTR(...) \
    __attribute__((amdgpu_waves_per_eu(__VA_ARGS__)))
#else
  #define MX4_MOE_WAVES_ATTR(...)
#endif

// BK is the K staged per main-loop step: 64 on every default tile, which beat
// the 128-K step at every token count (-19.4% at T=512, -3.9% at 2048, -1.9% at
// 8192) because a 128-K step halves the WGP occupancy (the 52 KiB tile then
// fits 2 blocks per WGP instead of 4). The benchmark-only STRIX_MX4_MOE_CFG
// cases 1, 2 and 5 still stage 128 where K allows it. STAGGER starts every CTA
// at a different K chunk.
template <int BM, int BN, int WAVES_M, int WAVES_N, int ACT, int BK,
          bool STAGGER>
__global__ __launch_bounds__(WAVES_M* WAVES_N* kWave)
    MX4_MOE_WAVES_ATTR(mx4_moe_waves<BM, BN, WAVES_M, WAVES_N, ACT, BK>())
void mxfp4_moe_gemm_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
    const int32_t* __restrict__ sorted_ids, const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded, const float* __restrict__ topk_w,
    int64_t num_valid, int a_top_k, int k_dim, int n_dim, int64_t lda,
    int64_t ldw, int64_t lds_n, int64_t w_es, int64_t s_es, int64_t ldc,
    float clamp_scale, int round_clamp, bool aligned_s4, bool sorted_a,
    bool sorted_c) {
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int kPitch = BK + kPad;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kSRow = BK / kBlock;          // e8m0 bytes of a staged W row
  constexpr int kChunksA = BM * BK / 8;       // 16-byte bf16 chunks of A
  constexpr int kChunksB = BN * BK / kBlock;  // 16-byte FP4 chunks (32 k)
  constexpr int kLoadsA = (kChunksA + kThreads - 1) / kThreads;
  constexpr int kLoadsB = (kChunksB + kThreads - 1) / kThreads;
  constexpr int kLdsBytes = mx4_moe_lds_bytes<BM, BN, ACT, BK>();
  static_assert(FM >= 1 && FN >= 1 && TM % 16 == 0 && TN % 16 == 0);
  static_assert(kThreads >= BM, "liveness: one thread per row");
  static_assert(kLdsBytes <= 65536, "tile exceeds the 64 KiB LDS");

  __shared__ __attribute__((aligned(16))) uint16_t s_buf[(BM + BN) * kPitch];
  uint16_t* s_a = s_buf;
  uint16_t* s_b = s_buf + BM * kPitch;
  __shared__ int32_t s_sid[BM];
  __shared__ int64_t s_arow[BM];
  __shared__ uint32_t s_live[(BM + 31) / 32];
  __shared__ float s_tw[ACT == kActNone ? BM : 1];

  const int mb = blockIdx.y;
  if (mb * BM >= *num_post_padded) return;
  const int expert = expert_ids[mb];
  if (expert < 0) return;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;

  bool rv = false;  // block row tid is a valid sorted id
  for (int i = tid; i < BM; i += kThreads) {
    const int32_t sid = sorted_ids[mb * BM + i];
    const bool ok = sid >= 0 && sid < num_valid;
    s_sid[i] = ok ? sid : -1;
    s_arow[i] =
        ok ? int64_t(sorted_a ? (mb * BM + i) : (sid / a_top_k)) * lda : -1;
    // The epilogue's routing weight, staged here so it is one coalesced pass
    // per block instead of a scattered load per output row (topk_w is null
    // when the caller applies none).
    if constexpr (ACT == kActNone) s_tw[i] = (ok && topk_w) ? topk_w[sid] : 1.f;
    if (i == tid) rv = ok;  // kThreads >= BM: the first pass is row tid
  }
  moe_live_ballot<BM>(s_live, rv, tid);
  barrier();
  // This wave row runs its fragments i < nl; fragment i is block rows
  // frow(i) ..+16, interleaved over the wave rows (moe_v2.h).
  const int nl = moe_live_frags_read<BM, WAVES_M, FM>(s_live, wm);
  auto frow = [&](int i) { return (i * WAVES_M + wm) * 16; };

  // Hoist A row offsets out of the K loop (avoids repeated LDS reads).
  int64_t arow[kLoadsA];
#pragma unroll
  for (int i = 0; i < kLoadsA; ++i) {
    const int ch = tid + i * kThreads;
    arow[i] = (ch < kChunksA) ? s_arow[ch / (BK / 8)] : -1;
  }

  const int64_t w_base = int64_t(expert) * w_es;
  const int64_t s_base = int64_t(expert) * s_es;

  uint4 ra[kLoadsA];
  uint4 rb[kLoadsB];
  uint32_t rs[kLoadsB];  // raw e8m0 bytes of the staged weight chunks

  auto load = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      uint4 v = {};
      if (ch < kChunksA) {
        const int64_t row = arow[i];
        if (row >= 0)
          v = *reinterpret_cast<const uint4*>(a + row + k0 +
                                              (ch % (BK / 8)) * 8);
      }
      ra[i] = v;
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      uint4 v = {};
      uint32_t s = 0;
      if (ch < kChunksB) {
        const int row = n0 + ch / kSRow;
        const int k32 = (ch % kSRow) * kBlock;
        if (row < n_dim) {
          v = *reinterpret_cast<const uint4*>(
              w + w_base + int64_t(row) * ldw + (k0 + k32) / 2);
          const int64_t s_at = s_base + int64_t(row) * lds_n + (k0 + k32) / kBlock;
          // BK 128: four e8m0 bytes of one row are the four k-blocks a quad of
          // lanes stages, so lane & ~3 reads them as one aligned uint32 and
          // shuffles it out. Elsewhere (BK 64, or scales / lds_n / s_es not
          // 4-byte aligned) one byte each.
          if constexpr (kSRow == 4 && (kThreads & 3) == 0) {
            if (aligned_s4) {
              const uint32_t quad =
                  (lane & 3) == 0
                      ? *reinterpret_cast<const uint32_t*>(scales + s_at)
                      : 0u;
              s = (__shfl(quad, lane & ~3, kWave) >> (8 * (lane & 3))) & 0xffu;
            } else {
              s = scales[s_at];
            }
          } else {
            s = scales[s_at];
          }
        }
      }
      rb[i] = v;
      rs[i] = s;
    }
  };
  auto store = [&]() {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      if (ch < kChunksA)
        *reinterpret_cast<uint4*>(s_a + (ch / (BK / 8)) * kPitch +
                                  (ch % (BK / 8)) * 8) = ra[i];
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      if (ch >= kChunksB) continue;
      uint32_t hiLo, hiHi, loLo, loHi, sign_mask;
      mxfp4_scale_lut(rs[i], hiLo, hiHi, loLo, loHi, sign_mask);
      const uint32_t word[4] = {rb[i].x, rb[i].y, rb[i].z, rb[i].w};
      uint32_t o[16];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        decode_fp4x8_lut(word[h], hiLo, hiHi, loLo, loHi, sign_mask,
                         o[4 * h], o[4 * h + 1], o[4 * h + 2], o[4 * h + 3]);
      }
      // 32 values = 4 uint4 stores; the row pitch keeps them 16-byte aligned.
      uint32_t* dst = reinterpret_cast<uint32_t*>(
          s_b + (ch / kSRow) * kPitch + (ch % kSRow) * kBlock);
      *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<uint4*>(dst + 4) = make_uint4(o[4], o[5], o[6], o[7]);
      *reinterpret_cast<uint4*>(dst + 8) =
          make_uint4(o[8], o[9], o[10], o[11]);
      *reinterpret_cast<uint4*>(dst + 12) =
          make_uint4(o[12], o[13], o[14], o[15]);
    }
  };

  f32x8 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = f32x8{};

  // STAGGER starts every CTA at a different K chunk and wraps around, the
  // dense kernel's rule (mxfp4_wmma_gemm.hip): the sum over K does not care
  // about the order, and W rows ldw bytes apart that is a power of two
  // (K = 4096 -> 2048 B, K = 8192 -> 4096 B) otherwise camp on the same DRAM
  // channel for the whole loop - 21 GB/s at x1 against 138 GB/s for the
  // non-aliasing K = 5376 there (bench/kernels/mxfp4_gemm.py).
  const int nch = k_dim / BK;
  const int stagger =
      (STAGGER && nch > 0) ? (blockIdx.x * 7 + blockIdx.y * 3) % nch : 0;
  // The K loop over this wave row's first NL fragments, one copy per NL
  // (moe_with_nl): a branch per fragment would break the interleaving of the
  // LDS loads with the WMMAs. The staging and the barriers stay in lockstep
  // across the waves either way.
  auto kloop = [&]<int NL>() {
    int k0 = stagger * BK;
    int knext = k0 + BK < k_dim ? k0 + BK : 0;
    load(k0);
    store();
    barrier();
    for (int done = 0; done < nch; ++done) {
      const bool more = done + 1 < nch;
      if (more) load(knext);
#pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {
        bf16x16 fb[FN];
#pragma unroll
        for (int j = 0; j < FN; ++j)
          fb[j] = mx4_load_frag(s_b + (wn * TN + j * 16) * kPitch + kk, kPitch,
                               lane);
#pragma unroll
        for (int i = 0; i < NL; ++i) {
          const bf16x16 fa = mx4_load_frag(s_a + frow(i) * kPitch + kk, kPitch,
                                          lane);
#pragma unroll
          for (int j = 0; j < FN; ++j)
            acc[i][j] = wmma_bf16(fa, fb[j], acc[i][j]);
        }
      }
      if (more) {
        barrier();
        store();
        barrier();
      }
      k0 = knext;
      knext = k0 + BK < k_dim ? k0 + BK : 0;
    }
  };
  moe_with_nl<FM>(nl, kloop);

  // acc[i][j][e] = C[token row frow(i) + acc_row(e)][n wn*TN + j*16 + col]
  const float inv_clamp = clamp_scale > 0.f ? 1.f / clamp_scale : 0.f;
#pragma unroll
  for (int i = 0; i < FM; ++i) {
    if (i >= nl) break;  // fragments past the last valid row
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = frow(i) + acc_row(e, lane);
      const int32_t sid = s_sid[r];
      // s_tw is staged on the non-activated path only (topk_w was hoisted
      // there), so ACT in the condition keeps both instantiations
      // warning-free.
      float scale = 1.f;
      if constexpr (ACT == kActNone) scale = s_tw[r];
      const int col0 = wn * TN + acc_col(lane);
      const int64_t out_row = sorted_c ? int64_t(mb * BM + r) : int64_t(sid);
      uint16_t* crow = c + out_row * ldc + n0 + col0;
#pragma unroll
      for (int j = 0; j < FN; ++j) {
        float v = acc[i][j][e];
        if constexpr (ACT == kActClampedRelu2)
          v = clamped_relu2(v, clamp_scale, inv_clamp, round_clamp);
        else
          v *= scale;
        const float v_hi = __shfl_xor(v, 1, kWave);
        if (sid >= 0 && (lane & 1) == 0 && n0 + col0 + j * 16 < n_dim)
          *reinterpret_cast<uint32_t*>(crow + j * 16) = pack_bf16x2(v, v_hi);
      }
    }
  }
}

}  // namespace

namespace {

struct MoeMxLaunch {
  uint16_t* c;
  const uint16_t* a;
  const uint8_t* w;
  const uint8_t* scales;
  const int32_t* sorted_ids;
  const int32_t* expert_ids;
  const int32_t* num_post_padded;
  const float* topk_w;
  int64_t num_valid;
  int a_top_k, k_dim, n_dim;
  int64_t lda, ldw, lds_n, w_es, s_es, ldc;
  float clamp_scale;
  int round_clamp;
  bool aligned_s4;
  bool sorted_a;
  bool sorted_c;
  int64_t expert_blocks;
  hipStream_t stream;
};

template <int BM, int BN, int WAVES_M, int WAVES_N, int BK, bool STAGGER>
inline void launch_moe_mx(const MoeMxLaunch& m, int act) {
  const dim3 grid(unsigned((m.n_dim + BN - 1) / BN), unsigned(m.expert_blocks));
  if (act == kActNone)
    mxfp4_moe_gemm_kernel<BM, BN, WAVES_M, WAVES_N, kActNone, BK, STAGGER>
        <<<grid, WAVES_M * WAVES_N * kWave, 0, m.stream>>>(
            m.c, m.a, m.w, m.scales, m.sorted_ids, m.expert_ids,
            m.num_post_padded, m.topk_w, m.num_valid, m.a_top_k, m.k_dim,
            m.n_dim, m.lda, m.ldw, m.lds_n, m.w_es, m.s_es, m.ldc,
            m.clamp_scale, m.round_clamp, m.aligned_s4, m.sorted_a, m.sorted_c);
  else
    mxfp4_moe_gemm_kernel<BM, BN, WAVES_M, WAVES_N, kActClampedRelu2, BK,
                          STAGGER>
        <<<grid, WAVES_M * WAVES_N * kWave, 0, m.stream>>>(
            m.c, m.a, m.w, m.scales, m.sorted_ids, m.expert_ids,
            m.num_post_padded, m.topk_w, m.num_valid, m.a_top_k, m.k_dim,
            m.n_dim, m.lda, m.ldw, m.lds_n, m.w_es, m.s_es, m.ldc,
            m.clamp_scale, m.round_clamp, m.aligned_s4, m.sorted_a, m.sorted_c);
}

bool aligned16(const torch::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

}  // namespace

// a: bf16 [M, K] when mul_routed_weight (w1: token rows, A row sid / top_k) or
// [M * top_k, K] when not (w2: slot rows, A row sid). w: uint8 [E, N, K/2]
// packed e2m1 nibbles (low nibble = even k); w_scale: uint8 [E, N, K/32] UE8M0.
// sorted_token_ids / expert_ids / num_tokens_post_padded: vLLM's
// moe_align_block_size output for block_size_m. topk_weights: contiguous fp32
// [M * top_k], applied iff mul_routed_weight. act_type 1 (clamped_relu2, only
// without mul_routed_weight) fuses PR #75400's activation into the epilogue.
// Returns bf16 [a.size(0) * (mul ? 1 : top_k), N]: row sid of slot sid.
torch::Tensor mxfp4_moe_gemm(const torch::Tensor& a, const torch::Tensor& w,
                             const torch::Tensor& w_scale,
                             const std::optional<torch::Tensor>& topk_weights,
                             const torch::Tensor& sorted_token_ids,
                             const torch::Tensor& expert_ids,
                             const torch::Tensor& num_tokens_post_padded,
                             int64_t n, int64_t k, int64_t top_k,
                             bool mul_routed_weight, int64_t block_size_m,
                             int64_t act_type, double clamp_scale,
                             bool round_clamp, bool sorted_io) {
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && a.dim() == 2 &&
                  a.stride(1) == 1 && a.stride(0) % 8 == 0 && aligned16(a),
              "a must be bf16 [rows, K] with 16-byte aligned rows");
  TORCH_CHECK(w.scalar_type() == at::kByte && w.dim() == 3 && w.stride(2) == 1 &&
                  w.stride(1) % 16 == 0 && w.stride(0) % 16 == 0 && aligned16(w),
              "w must be uint8 [E, N, K/2] with 16-byte aligned rows");
  TORCH_CHECK(w_scale.scalar_type() == at::kByte && w_scale.dim() == 3 &&
                  w_scale.stride(2) == 1,
              "w_scale must be uint8 [E, N, K/32]");
  TORCH_CHECK(w.size(1) == n && w.size(2) * 2 == k && a.size(1) == k,
              "shape mismatch: w is [E, ", n, ", ", w.size(2), "], a is [",
              a.size(0), ", ", a.size(1), "], K = ", k);
  TORCH_CHECK(k % kBK == 0, "K must be a multiple of ", kBK, " (got ", k, ")");
  TORCH_CHECK(n % 16 == 0, "N must be a multiple of 16 (got ", n, ")");
  TORCH_CHECK(w_scale.size(0) == w.size(0) && w_scale.size(1) == n &&
                  w_scale.size(2) == k / kBlock,
              "w_scale must be [E, N, K/32] = [", w.size(0), ", ", n, ", ",
              k / kBlock, "]");
  TORCH_CHECK(top_k >= 1, "top_k must be >= 1");
  TORCH_CHECK(act_type == kActNone || act_type == kActClampedRelu2,
              "act_type must be 0 (none) or 1 (clamped_relu2), got ", act_type);
  const bool act = act_type == kActClampedRelu2;
  TORCH_CHECK(!act || (clamp_scale > 0.0 && !mul_routed_weight),
              "clamped_relu2 needs clamp_scale > 0 and no mul_routed_weight");
  TORCH_CHECK(!topk_weights.has_value() || mul_routed_weight,
              "topk_weights apply to the w2 GEMM (mul_routed_weight)");
  TORCH_CHECK(sorted_token_ids.scalar_type() == at::kInt &&
                  expert_ids.scalar_type() == at::kInt &&
                  num_tokens_post_padded.scalar_type() == at::kInt,
              "routing tensors must be int32");
  TORCH_CHECK(block_size_m == 16 || block_size_m == 32 || block_size_m == 64 ||
                  block_size_m == 128,
              "block_size_m must be 16, 32, 64 or 128 (got ", block_size_m, ")");
  TORCH_CHECK(expert_ids.numel() * block_size_m >= sorted_token_ids.numel(),
              "expert_ids too short for block_size_m ", block_size_m);

  const bool sorted_a = sorted_io && mul_routed_weight;
  const bool sorted_c = sorted_io && !mul_routed_weight;
  if (sorted_a) {
    TORCH_CHECK(topk_weights.has_value(),
                "sorted_io w2 requires topk_weights to determine slot count");
    TORCH_CHECK(a.size(0) >= sorted_token_ids.numel(),
                "sorted_io w2 input rows (", a.size(0),
                ") smaller than sorted_token_ids (", sorted_token_ids.numel(),
                ")");
  }
  const int64_t slots =
      sorted_a ? topk_weights->numel()
               : a.size(0) * (mul_routed_weight ? 1 : top_k);
  const int64_t out_rows = sorted_c ? sorted_token_ids.numel() : slots;
  auto c = torch::empty({out_rows, n}, a.options());
  if (out_rows == 0 || slots == 0 || n == 0 || expert_ids.numel() == 0) return c;

  const float* tw = nullptr;
  if (topk_weights) {
    TORCH_CHECK(topk_weights->scalar_type() == at::kFloat &&
                    topk_weights->is_contiguous() &&
                    topk_weights->numel() >= slots,
                "topk_weights must be contiguous fp32 [M * top_k]");
    tw = topk_weights->data_ptr<float>();
  }

  // The BK 128 scale path reads one aligned uint32 per scale quad; a misaligned
  // scale tensor falls back to the byte loads.
  const bool aligned_s4 =
      (reinterpret_cast<uintptr_t>(w_scale.data_ptr()) & 3) == 0 &&
      w_scale.stride(1) % 4 == 0 && w_scale.stride(0) % 4 == 0;

  MoeMxLaunch m{
      reinterpret_cast<uint16_t*>(c.data_ptr()),
      reinterpret_cast<const uint16_t*>(a.data_ptr()),
      w.data_ptr<uint8_t>(),
      w_scale.data_ptr<uint8_t>(),
      sorted_token_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(),
      num_tokens_post_padded.data_ptr<int32_t>(),
      tw,
      slots,
      int(mul_routed_weight ? 1 : top_k),
      int(k),
      int(n),
      a.stride(0),
      w.stride(1),
      w_scale.stride(1),
      w.stride(0),
      w_scale.stride(0),
      c.stride(0),
      float(clamp_scale),
      int(round_clamp),
      aligned_s4,
      sorted_a,
      sorted_c,
      expert_ids.numel(),
      at::hip::getCurrentHIPStream()};
  const int ac = act ? kActClampedRelu2 : kActNone;
// STRIX_MX4_MOE_CFG=<n> (a build-time define, as mxfp4_wmma_gemm_cfg is a
// runtime argument) pins one 64-row tile for benchmarking instead of the
// block_size_m choice below.
#ifndef STRIX_MX4_MOE_CFG
#define STRIX_MX4_MOE_CFG -1
#endif
#define STRIX_MX_MOE(BM, BN, WM, WN, BK, ST)             \
  do {                                                   \
    launch_moe_mx<BM, BN, WM, WN, BK, ST>(m, ac);        \
    return c;                                            \
  } while (0)
#if STRIX_MX4_MOE_CFG >= 0
  // A 128-K config needs K % 128 and falls through to the default tile
  // otherwise: BK 128 only exists for these benchmark cases, the default path
  // stages 64 (a 128-K step halves the WGP occupancy).
  const bool b128 = k % 128 == 0;
  if (block_size_m == 64) {
    switch (STRIX_MX4_MOE_CFG) {
      case 0: STRIX_MX_MOE(64, 128, 2, 4, 64, true);
      case 1: if (b128) STRIX_MX_MOE(64, 128, 2, 4, 128, true); break;
      case 2: if (b128) STRIX_MX_MOE(64, 128, 2, 2, 128, true); break;
      case 3: STRIX_MX_MOE(64, 128, 2, 2, 64, true);
      case 4: STRIX_MX_MOE(64, 256, 2, 4, 64, true);
      case 5: if (b128) STRIX_MX_MOE(64, 128, 4, 2, 128, true); break;
      case 6: STRIX_MX_MOE(64, 128, 2, 4, 64, false);
      case 7: STRIX_MX_MOE(64, 128, 4, 2, 64, true);
      case 8: STRIX_MX_MOE(64, 128, 4, 2, 64, false);
      default: break;
    }
  }
  // BN 128 at block_size_m 32 as well, for the same A/B.
#if STRIX_MX4_MOE_CFG == 9
  if (block_size_m == 32) STRIX_MX_MOE(32, 128, 2, 4, 64, true);
#endif
#endif
  // K-stagger prevents DRAM channel camping when row stride ldw is a power of
  // two (K=4096 -> ldw=2048 B), and hurts slightly on non-power-of-two K=768.
  // At block_size_m=64, narrow-N w2 (N<=1024, !act) wins -51 to -77 ms across
  // 28 layers @ 2k with (64, 64, 2, 2, 64, st). At block_size_m=128 (T >= 3072),
  // 16-wave (4, 4) without stagger wins on both w1 and w2.
  const bool st = w.stride(1) > 0 && (w.stride(1) & (w.stride(1) - 1)) == 0;
  if (block_size_m == 16) {
    if (st && (k % 128 == 0)) STRIX_MX_MOE(16, 64, 1, 4, 128, true);
    if (st) STRIX_MX_MOE(16, 64, 1, 4, 64, true);
    STRIX_MX_MOE(16, 64, 1, 4, 64, false);
  } else if (block_size_m == 32) {
    if (st && (k % 128 == 0)) STRIX_MX_MOE(32, 64, 2, 2, 128, true);
    if (st) STRIX_MX_MOE(32, 128, 2, 4, 64, true);
    STRIX_MX_MOE(32, 128, 2, 4, 64, false);
  } else if (block_size_m == 64) {
    if (!act && n <= 1024) {
      if (st) STRIX_MX_MOE(64, 64, 2, 2, 64, true);
      STRIX_MX_MOE(64, 64, 2, 2, 64, false);
    }
    if (st) STRIX_MX_MOE(64, 128, 4, 2, 64, true);
    STRIX_MX_MOE(64, 128, 4, 2, 64, false);
  } else {
    STRIX_MX_MOE(128, 128, 4, 4, 64, false);
  }
#undef STRIX_MX_MOE
}

}  // namespace strix
