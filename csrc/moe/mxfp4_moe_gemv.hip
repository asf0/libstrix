// SPDX-License-Identifier: GPL-3.0-only
// MXFP4 W4A16 expert GEMV for decode-sized MoE batches
// (NemoChonk-Nano-95B-A7B-Preview routed experts, M <= 8 tokens): routed
// straight from topk_ids, without moe_align_block_size - at one token the
// model's top-10 slots would pad to ten 16-row blocks, 160 rows for 10 real
// ones. The dense mxfp4_gemv's scheme (M = 1) per routed slot: one block
// computes kRows output columns of one (token, k) slot, one warp per weight
// row, the slot's activation row staged in swizzled LDS and shared by the
// block's warps, weights decoded in registers straight from the packed stream
// via v_perm_b32 into bf16x2 pairs and dotted with v_dot2_f32_bf16, each lane
// owning 32-K blocks (16 weight bytes + one UE8M0 scale byte) with the next
// block prefetched across steps.
//
//   C[slot, n] = act(sum_k A[slot / a_top_k, k] * W[topk_ids[slot], n, k])
//
// with a_top_k = top_k for the w1 call (a is [M, K] token rows,
// mul_routed_weight false, act_type 1 fusing PR #75400's clamped_relu2) and
// a_top_k = 1 for w2 (a is [M * top_k, K] slot rows, mul_routed_weight true,
// topk_weights[slot] scaling the output). A slot whose expert id is outside
// [0, E) - vLLM's -1 for CUDA-graph and DP padding tokens - gets a zero row,
// as Triton's fused_moe writes. The grid comes from shapes only, so the
// launch is CUDA-graph capture safe.
//
// The weight stream is read once per launch, so it comes in with the streaming
// (nontemporal) hint, and the block a lane will use next is requested before
// this step's dots with scheduling barriers keeping it there:
// STRIX_MX4_MOE_GEMV_NT (default 1) picks the hint, STRIX_MX4_MOE_GEMV_STAGGER
// (default 1) rotates each warp's lane -> block map, STRIX_MX4_MOE_GEMV_ROWS
// (default 8) the warps per block. The chunk of K staged in LDS follows K:
// 1024 (2 KiB, one step) when K fits in it, 2048 (4 KiB, two steps) otherwise,
// so NemoChonk-Nano's w1 (K = 768) carries no dead second step and twice the
// blocks per CU. The kernel asks for the occupancy its LDS and thread count
// allow (amdgpu_waves_per_eu) so the scheduler does not trade it for ILP.
//
// Layout (Quark, as mxfp4_wmma_gemm reads it): w uint8 [E, N, K/2] (low
// nibble = even k), w_scale uint8 [E, N, K/32] UE8M0 (s == 0 is a zero
// block; s in 1..254 is 2^(s - 127)).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cstdlib>

#include "../strix_common.h"

// Weight and scale reads with the streaming hint: 1 __builtin_nontemporal_load,
// 0 plain (cached) loads. The same bytes either way.
#ifndef STRIX_MX4_MOE_GEMV_NT
#define STRIX_MX4_MOE_GEMV_NT 0
#endif
// Output rows per block, one warp each: 8 (256 threads) or 16 (512).
#ifndef STRIX_MX4_MOE_GEMV_ROWS
#define STRIX_MX4_MOE_GEMV_ROWS 8
#endif
// 1 rotates the lane -> 32-K block map per warp: on power-of-two (4 KiB-aligned)
// row strides every warp would otherwise read the same block offset of its own
// row at the same time, camping on one DRAM channel/bank. 0 reads each row
// straight through from lane 0.
#ifndef STRIX_MX4_MOE_GEMV_STAGGER
#define STRIX_MX4_MOE_GEMV_STAGGER 0
#endif

namespace strix {
namespace {

constexpr int kBlock = 32;   // elements per e8m0 scale byte
constexpr int kRows = STRIX_MX4_MOE_GEMV_ROWS;  // output rows per block, a warp each
constexpr int kThreads = kRows * kWave;
constexpr int kThreadsSub8 = 256;               // 8 warps, 4 rows/warp, 8 lanes/row
constexpr int kRowsSub8 = 32;
constexpr int kMaxTokens = 32;
constexpr int kMaxGroup = 4;
constexpr int kMaxGroupCap = 8;
constexpr int kWorkStride = 2 + kMaxGroupCap;
constexpr int kMaxDedupSlots = 384;
static_assert(kRows == 8 || kRows == 16, "STRIX_MX4_MOE_GEMV_ROWS must be 8 or 16");
static_assert(kThreads <= 1024, "a block of kRows warps fits one CU");
// Activation columns staged per pass, picked from K: at most 1024 (2 KiB of LDS
// and a single 32-block step) when K fits, 2048 (4 KiB, two steps) otherwise.
constexpr int kChunkHalf = 1024;
constexpr int kChunkFull = 2048;

typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float dot2_bf16(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a),
                                         __builtin_bit_cast(bf16x2, b), c,
                                         false);
}

// Decode 8 OCP MXFP4 e2m1 nibbles (4 bytes, low nibble = even k) into 4 packed
// bf16x2 words (unscaled; the block's power-of-two e8m0 scale is applied in
// fp32 after the 32-element dot product). LUT: {0, 0.5, 1, 1.5, 2, 3, 4, 6} ->
// {0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0}.
__device__ __forceinline__ void decode_fp4x8(uint32_t word, uint32_t& w0,
                                             uint32_t& w1, uint32_t& w2,
                                             uint32_t& w3) {
  constexpr uint32_t kHiLo = 0x3F3F3F00u, kHiHi = 0x40404040u;
  constexpr uint32_t kLoLo = 0xC0800000u, kLoHi = 0xC0804000u;
  const uint32_t sel_e = word & 0x07070707u;
  const uint32_t sel_o = (word >> 4) & 0x07070707u;
  const uint32_t hi_e = __builtin_amdgcn_perm(kHiHi, kHiLo, sel_e) |
                        ((word << 4) & 0x80808080u);
  const uint32_t lo_e = __builtin_amdgcn_perm(kLoHi, kLoLo, sel_e);
  const uint32_t hi_o = __builtin_amdgcn_perm(kHiHi, kHiLo, sel_o) |
                        (word & 0x80808080u);
  const uint32_t lo_o = __builtin_amdgcn_perm(kLoHi, kLoLo, sel_o);
  const uint32_t e02 = __builtin_amdgcn_perm(hi_e, lo_e, 0x05010400u);
  const uint32_t e46 = __builtin_amdgcn_perm(hi_e, lo_e, 0x07030602u);
  const uint32_t o13 = __builtin_amdgcn_perm(hi_o, lo_o, 0x05010400u);
  const uint32_t o57 = __builtin_amdgcn_perm(hi_o, lo_o, 0x07030602u);
  w0 = __builtin_amdgcn_perm(o13, e02, 0x05040100u);
  w1 = __builtin_amdgcn_perm(o13, e02, 0x07060302u);
  w2 = __builtin_amdgcn_perm(o57, e46, 0x05040100u);
  w3 = __builtin_amdgcn_perm(o57, e46, 0x07060302u);
}

// vLLM PR #75400's clamped_relu2 on one fp32 accumulator (see
// mxfp4_moe_gemm.hip).
__device__ __forceinline__ float clamped_relu2(float v, float clamp_scale,
                                               int round_clamp) {
  float c = clamp_scale * tanhf(v / clamp_scale);
  if (round_clamp) c = bf16_lo(pack_bf16x2(c, 0.f));
  c = fmaxf(c, 0.f);
  return c * c;
}

// One 16-byte weight stream and one e8m0 scale byte, read with the streaming
// hint when asked for.
__device__ __forceinline__ u32x4 load_nt16(const uint8_t* p) {
#if STRIX_MX4_MOE_GEMV_NT
  return __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
#else
  const uint4 v = *reinterpret_cast<const uint4*>(p);
  return u32x4{v.x, v.y, v.z, v.w};
#endif
}

__device__ __forceinline__ uint32_t load_nt8(const uint8_t* p) {
#if STRIX_MX4_MOE_GEMV_NT
  return __builtin_nontemporal_load(p);
#else
  return *p;
#endif
}

// Waves per SIMD the kernel asks the compiler for (amdgpu_waves_per_eu): what
// its LDS and thread count allow on one WGP (128 KiB, 4 SIMDs). 16-row blocks
// are two per CU at most (8 waves/SIMD), so they ask for no more than that;
// 8-row blocks take 12, the ceiling moe_v2_waves uses. Without the request the
// scheduler may trade occupancy for ILP.
template <int CHUNK, int THREADS>
constexpr int mx4_moe_gemv_waves() {
  const int lds = (((CHUNK / 8) * 16 + 511) / 512) * 512;
  const int blocks = 131072 / lds;
  const int waves = blocks * (THREADS / kWave) / 4;
  const int cap = THREADS > 256 ? 8 : 12;
  return waves < 1 ? 1 : waves > cap ? cap : waves;
}

enum Act : int { kActNone = 0, kActClampedRelu2 = 1 };

template <int ACT, int CHUNK>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(mx4_moe_gemv_waves<CHUNK, kThreads>()))) void
mxfp4_moe_gemv_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
    const float* __restrict__ topk_w, const int32_t* __restrict__ topk_ids,
    int n_dim, int k_dim, int num_experts, int a_top_k, int64_t lda,
    int64_t ldw, int64_t lds_n, int64_t w_es, int64_t s_es, int64_t ldc,
    float clamp_scale, int round_clamp) {
  constexpr int kChunkVec = CHUNK / 8;  // 16-byte uint4 vectors of A
  constexpr int kSteps = CHUNK / (kWave * kBlock);
  static_assert(CHUNK % (kWave * kBlock) == 0);
  static_assert(mx4_moe_gemv_waves<CHUNK, kThreads>() >= 1,
                "the LDS keeps at least one block per SIMD resident");
  __shared__ __attribute__((aligned(16))) uint4 s_a[kChunkVec];

  const int lane = threadIdx.x % kWave, warp = threadIdx.x / kWave;
  const int slot = blockIdx.y;
  const int n = blockIdx.x * kRows + warp;
  const bool live = n < n_dim;
  const int e = topk_ids[slot];

  if (e < 0 || e >= num_experts) {
    // vLLM's -1 padding / DP holes write a zero row, as Triton's fused_moe.
    if (live && lane == 0) c[int64_t(slot) * ldc + n] = 0;
    return;
  }

  const int64_t arow = int64_t(slot) / a_top_k;
  const uint8_t* wrow =
      w + int64_t(e) * w_es + (live ? int64_t(n) : 0) * ldw;
  const uint8_t* srow =
      scales + int64_t(e) * s_es + (live ? int64_t(n) : 0) * lds_n;
  const int total_blocks = k_dim / kBlock;
  float acc = 0.f;

  // Bank camping: rows 4 KiB apart (or any power of two) put every warp of a
  // block on the same DRAM channel/bank while they read the same block offset
  // of its own row. (lane + k_off) & 31 stays a bijection on 0..31 inside each
  // warp -- a step still visits all 32 of its chunk's blocks, so the staged A
  // and the dots are unchanged -- while shifting adjacent warps 64 B along
  // their rows.
  const int kb_lane =
      (lane + (STRIX_MX4_MOE_GEMV_STAGGER ? ((warp * 4) & 31) : 0)) & 31;

  // Prefetch the first weight block so it overlaps with the A staging.
  u32x4 q_cur = u32x4{};
  uint32_t s_cur = 0;
  if (live && kb_lane < total_blocks) {
    q_cur = load_nt16(wrow + int64_t(kb_lane) * 16);
    s_cur = load_nt8(srow + kb_lane);
  }

  for (int k0 = 0; k0 < k_dim; k0 += CHUNK) {
    const int kc = min(CHUNK, k_dim - k0);
    const int nvec = kc >> 3;
    // Stage the slot's A row [k0, k0 + kc) cooperatively with the dense
    // kernel's XOR bank swizzle: linear uint4 index u maps to u ^ ((u >> 3) & 3).
    for (int i = threadIdx.x; i < kChunkVec && i < nvec; i += kThreads)
      s_a[i ^ ((i >> 3) & 3)] =
          *reinterpret_cast<const uint4*>(a + arow * lda + k0 + (i << 3));
    barrier();

    const int b0 = k0 / kBlock;
    const int nb_c = kc / kBlock;
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      const int kb = kb_lane + step * kWave;
      if (live && kb < nb_c) {
        // Request this lane's next block before this step's dots, then keep
        // the two groups of instructions apart so the compiler cannot sink
        // the loads below the math (they complete in issue order, so a scale
        // fetched after the weights would make this step wait for those too).
        // The walk is linear over the global blocks of the row, so the block a
        // lane reads next is the one it uses at the next step, in the same
        // lane, and the last step of a chunk already requests the next chunk's.
        __builtin_amdgcn_sched_barrier(0);
        const int next_gb = b0 + kb + kWave;
        u32x4 q_next = u32x4{};
        uint32_t s_next = 0;
        if (next_gb < total_blocks) {
          q_next = load_nt16(wrow + int64_t(next_gb) * 16);
          s_next = load_nt8(srow + next_gb);
        }
        __builtin_amdgcn_sched_barrier(0);
        const int s0 = (kb << 2) | ((kb >> 1) & 3);
        const uint32_t words[4] = {q_cur.x, q_cur.y, q_cur.z, q_cur.w};
        float p = 0.f;
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
          uint32_t w0, w1, w2, w3;
          decode_fp4x8(words[ch], w0, w1, w2, w3);
          const uint4 av = s_a[s0 ^ ch];
          p = dot2_bf16(w0, av.x, p);
          p = dot2_bf16(w1, av.y, p);
          p = dot2_bf16(w2, av.z, p);
          p = dot2_bf16(w3, av.w, p);
        }
        const float scale = __uint_as_float(s_cur << 23);
        acc = __builtin_fmaf(p, scale, acc);
        __builtin_amdgcn_sched_barrier(0);
        q_cur = q_next;
        s_cur = s_next;
      }
    }
    if (k0 + CHUNK < k_dim) barrier();
  }

  acc = group_sum<kWave>(acc);
  if (live && lane == 0) {
    float v = acc;
    if constexpr (ACT == kActClampedRelu2)
      v = clamped_relu2(v, clamp_scale, round_clamp);
    else if (topk_w)
      v *= topk_w[slot];
    c[int64_t(slot) * ldc + n] =
        static_cast<uint16_t>(pack_bf16x2(v, 0.f) & 0xffffu);
  }
}

// 8-lane sub-warp variant for small-K shapes (256, 512, 768, 1024): 4 rows per
// warp, 32 rows per block (256 threads). Fixes NemoChonk w1 (K=768) where the
// 32-lane kernel left 8/32 lanes idle and ran only one unpipelined step.
// Each step fetches 8 lanes x 16 B = one exact 128 B cache line.
template <int ACT>
__global__ __launch_bounds__(kThreadsSub8)
__attribute__((amdgpu_waves_per_eu(12))) void
mxfp4_moe_gemv_sub8_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
    const float* __restrict__ topk_w, const int32_t* __restrict__ topk_ids,
    int n_dim, int k_dim, int num_experts, int a_top_k, int64_t lda,
    int64_t ldw, int64_t lds_n, int64_t w_es, int64_t s_es, int64_t ldc,
    float clamp_scale, int round_clamp) {
  constexpr int kChunkVec = kChunkHalf / 8;  // 128 uint4 = 2 KiB LDS
  __shared__ __attribute__((aligned(16))) uint4 s_a[kChunkVec];

  const int lane = threadIdx.x % kWave, warp = threadIdx.x / kWave;
  const int g = lane >> 3;   // 0..3: row within warp
  const int gl = lane & 7;   // 0..7: K-block lane within row
  const int slot = blockIdx.y;
  const int n = blockIdx.x * kRowsSub8 + warp * 4 + g;
  const bool live = n < n_dim;
  const int e = topk_ids[slot];

  if (e < 0 || e >= num_experts) {
    if (live && gl == 0) c[int64_t(slot) * ldc + n] = 0;
    return;
  }

  const int64_t arow = int64_t(slot) / a_top_k;
  const uint8_t* wrow =
      w + int64_t(e) * w_es + (live ? int64_t(n) : 0) * ldw;
  const uint8_t* srow =
      scales + int64_t(e) * s_es + (live ? int64_t(n) : 0) * lds_n;
  const int num_steps = k_dim >> 8;
  const int nvec = k_dim >> 3;

  // Prefetch the first 32-K block before staging A so barrier() covers both.
  u32x4 q_cur = u32x4{};
  uint32_t s_cur = 0;
  if (live) {
    q_cur = load_nt16(wrow + int64_t(gl) * 16);
    s_cur = load_nt8(srow + gl);
  }

  for (int i = threadIdx.x; i < nvec; i += kThreadsSub8) {
    s_a[i ^ ((i >> 3) & 3)] =
        *reinterpret_cast<const uint4*>(a + arow * lda + (i << 3));
  }
  barrier();

  float acc = 0.f;
  for (int step = 0; step < num_steps; ++step) {
    const int kb = gl + (step << 3);
    if (live) {
      __builtin_amdgcn_sched_barrier(0);
      u32x4 q_next = u32x4{};
      uint32_t s_next = 0;
      if (step + 1 < num_steps) {
        q_next = load_nt16(wrow + int64_t(kb + 8) * 16);
        s_next = load_nt8(srow + kb + 8);
      }
      __builtin_amdgcn_sched_barrier(0);
      const int s0 = (kb << 2) | ((kb >> 1) & 3);
      const uint32_t words[4] = {q_cur.x, q_cur.y, q_cur.z, q_cur.w};
      float p = 0.f;
#pragma unroll
      for (int ch = 0; ch < 4; ++ch) {
        uint32_t w0, w1, w2, w3;
        decode_fp4x8(words[ch], w0, w1, w2, w3);
        const uint4 av = s_a[s0 ^ ch];
        p = dot2_bf16(w0, av.x, p);
        p = dot2_bf16(w1, av.y, p);
        p = dot2_bf16(w2, av.z, p);
        p = dot2_bf16(w3, av.w, p);
      }
      const float scale = __uint_as_float(s_cur << 23);
      acc = __builtin_fmaf(p, scale, acc);
      __builtin_amdgcn_sched_barrier(0);
      q_cur = q_next;
      s_cur = s_next;
    }
  }

  acc = group_sum<8>(acc);
  if (live && gl == 0) {
    float v = acc;
    if constexpr (ACT == kActClampedRelu2)
      v = clamped_relu2(v, clamp_scale, round_clamp);
    else if (topk_w)
      v *= topk_w[slot];
    c[int64_t(slot) * ldc + n] =
        static_cast<uint16_t>(pack_bf16x2(v, 0.f) & 0xffffu);
  }
}

// Single-block slot grouper for 2 <= M <= 32: groups slots sharing the same
// valid expert id into chunks of up to max_group (4 or 8) so each expert's
// weights are streamed once. Invalid ids (< 0 or >= num_experts) each get
// their own cnt=1, exp=-1 work item so padding zeros match the single-slot
// kernel. Fixed work record stride kWorkStride = 2 + kMaxGroupCap.
__global__ __launch_bounds__(256) void mxfp4_moe_group_slots_kernel(
    int32_t* __restrict__ work, const int32_t* __restrict__ topk_ids, int S,
    int num_experts, int max_group) {
  __shared__ int32_t s_ids[kMaxDedupSlots];
  __shared__ int32_t s_rank[kMaxDedupSlots];
  __shared__ int32_t s_wbase[kMaxDedupSlots];
  __shared__ int32_t s_exp[kMaxDedupSlots];
  __shared__ int32_t s_cnt[kMaxDedupSlots];
  __shared__ int32_t s_slots[kMaxDedupSlots * kMaxGroupCap];
  __shared__ int32_t s_num_work;

  const int tid = threadIdx.x;
  if (tid == 0) s_num_work = 0;
  for (int i = tid; i < S; i += 256) {
    s_ids[i] = topk_ids[i];
    s_exp[i] = -1;
    s_cnt[i] = 0;
  }
  barrier();

  for (int i = tid; i < S; i += 256) {
    const int e = s_ids[i];
    int rank = 0;
    if (e >= 0 && e < num_experts) {
      for (int j = 0; j < i; ++j) rank += (s_ids[j] == e);
    }
    s_rank[i] = rank;
  }
  barrier();

  for (int i = tid; i < S; i += 256) {
    const int e = s_ids[i];
    const int rank = s_rank[i];
    if ((rank % max_group) == 0) {
      const int w = atomicAdd(&s_num_work, 1);
      s_wbase[i] = w;
      const bool ok = (e >= 0 && e < num_experts);
      s_exp[w] = ok ? e : -1;
      if (!ok) {
        s_cnt[w] = 1;
        s_slots[w * kMaxGroupCap] = i;
      }
    }
  }
  barrier();

  for (int i = tid; i < S; i += 256) {
    const int e = s_ids[i];
    if (e >= 0 && e < num_experts) {
      const int rank = s_rank[i];
      const int base_rank = (rank / max_group) * max_group;
      const int offset = rank - base_rank;
      int leader = i;
      if (offset != 0) {
        for (int j = 0; j < i; ++j) {
          if (s_ids[j] == e && s_rank[j] == base_rank) {
            leader = j;
            break;
          }
        }
      }
      const int w = s_wbase[leader];
      s_slots[w * kMaxGroupCap + offset] = i;
      atomicMax(&s_cnt[w], offset + 1);
    }
  }
  barrier();

  for (int w = tid; w < S; w += 256) {
    const int cnt = s_cnt[w];
    work[w * kWorkStride + 0] = s_exp[w];
    work[w * kWorkStride + 1] = cnt;
#pragma unroll
    for (int c = 0; c < kMaxGroupCap; ++c)
      work[w * kWorkStride + 2 + c] =
          (c < cnt) ? s_slots[w * kMaxGroupCap + c] : 0;
  }
}

template <int ACT, int CNT>
__device__ __forceinline__ void dedup_full_body(
    uint16_t* __restrict__ c_out, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ wrow, const uint8_t* __restrict__ srow,
    const float* __restrict__ topk_w, const int* __restrict__ slots,
    uint4* s_a_raw, bool live, int n, int lane, int kb_lane,
    int k_dim, int total_blocks, int a_top_k, int64_t lda, int64_t ldc,
    float clamp_scale, int round_clamp) {
  // Reuse the same 8 KiB LDS slab: CNT <= 2 gets CHUNK=2048 (half the barriers
  // and 2 steps/chunk with cross-step prefetch); CNT >= 3 uses CHUNK=1024.
  constexpr int kChunk = (CNT <= 2) ? kChunkFull : kChunkHalf;
  constexpr int kChunkVec = kChunk / 8;
  constexpr int kSteps = kChunk / (kWave * kBlock);
  float acc[CNT];
#pragma unroll
  for (int m = 0; m < CNT; ++m) acc[m] = 0.f;

  u32x4 q_cur = u32x4{};
  uint32_t s_cur = 0;
  if (live && kb_lane < total_blocks) {
    q_cur = load_nt16(wrow + int64_t(kb_lane) * 16);
    s_cur = load_nt8(srow + kb_lane);
  }

  for (int k0 = 0; k0 < k_dim; k0 += kChunk) {
    const int kc = min(kChunk, k_dim - k0);
    const int nvec = kc >> 3;
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
      const int64_t arow = int64_t(slots[m]) / a_top_k;
      uint4* sm = s_a_raw + m * kChunkVec;
      for (int i = threadIdx.x; i < kChunkVec && i < nvec; i += kThreads)
        sm[i ^ ((i >> 3) & 3)] =
            *reinterpret_cast<const uint4*>(a + arow * lda + k0 + (i << 3));
    }
    barrier();

    const int b0 = k0 / kBlock;
    const int nb_c = kc / kBlock;
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      const int kb = kb_lane + step * kWave;
      if (live && kb < nb_c) {
        __builtin_amdgcn_sched_barrier(0);
        const int next_gb = b0 + kb + kWave;
        u32x4 q_next = u32x4{};
        uint32_t s_next = 0;
        if (next_gb < total_blocks) {
          q_next = load_nt16(wrow + int64_t(next_gb) * 16);
          s_next = load_nt8(srow + next_gb);
        }
        __builtin_amdgcn_sched_barrier(0);
        const int s0 = (kb << 2) | ((kb >> 1) & 3);
        const uint32_t words[4] = {q_cur.x, q_cur.y, q_cur.z, q_cur.w};
        float p[CNT];
#pragma unroll
        for (int m = 0; m < CNT; ++m) p[m] = 0.f;
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
          uint32_t w0, w1, w2, w3;
          decode_fp4x8(words[ch], w0, w1, w2, w3);
#pragma unroll
          for (int m = 0; m < CNT; ++m) {
            const uint4 av = s_a_raw[m * kChunkVec + (s0 ^ ch)];
            p[m] = dot2_bf16(w0, av.x, p[m]);
            p[m] = dot2_bf16(w1, av.y, p[m]);
            p[m] = dot2_bf16(w2, av.z, p[m]);
            p[m] = dot2_bf16(w3, av.w, p[m]);
          }
        }
        const float scale = __uint_as_float(s_cur << 23);
#pragma unroll
        for (int m = 0; m < CNT; ++m) acc[m] = __builtin_fmaf(p[m], scale, acc[m]);
        __builtin_amdgcn_sched_barrier(0);
        q_cur = q_next;
        s_cur = s_next;
      }
    }
    if (k0 + kChunk < k_dim) barrier();
  }

#pragma unroll
  for (int m = 0; m < CNT; ++m) acc[m] = group_sum<kWave>(acc[m]);
  if (live && lane == 0) {
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
      float v = acc[m];
      if constexpr (ACT == kActClampedRelu2)
        v = clamped_relu2(v, clamp_scale, round_clamp);
      else if (topk_w)
        v *= topk_w[slots[m]];
      c_out[int64_t(slots[m]) * ldc + n] =
          static_cast<uint16_t>(pack_bf16x2(v, 0.f) & 0xffffu);
    }
  }
}

template <int ACT>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(12))) void
mxfp4_moe_gemv_dedup_kernel(
    uint16_t* __restrict__ c_out, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
    const float* __restrict__ topk_w, const int32_t* __restrict__ work,
    int n_dim, int k_dim, int a_top_k, int64_t lda, int64_t ldw,
    int64_t lds_n, int64_t w_es, int64_t s_es, int64_t ldc, float clamp_scale,
    int round_clamp) {
  constexpr int kLdsVecs = kMaxGroup * (kChunkHalf / 8);  // 512 uint4 = 8 KiB
  __shared__ __attribute__((aligned(16))) uint4 s_a[kLdsVecs];

  const int widx = blockIdx.y;
  const int cnt = work[widx * kWorkStride + 1];
  if (cnt <= 0) return;

  const int lane = threadIdx.x % kWave, warp = threadIdx.x / kWave;
  const int n = blockIdx.x * kRows + warp;
  const bool live = n < n_dim;
  const int e = work[widx * kWorkStride + 0];

  int slots[kMaxGroup];
#pragma unroll
  for (int m = 0; m < kMaxGroup; ++m)
    slots[m] = (m < cnt) ? work[widx * kWorkStride + 2 + m] : 0;

  if (e < 0) {
    if (live && lane == 0) c_out[int64_t(slots[0]) * ldc + n] = 0;
    return;
  }

  const uint8_t* wrow = w + int64_t(e) * w_es + (live ? int64_t(n) : 0) * ldw;
  const uint8_t* srow =
      scales + int64_t(e) * s_es + (live ? int64_t(n) : 0) * lds_n;
  const int total_blocks = k_dim / kBlock;
  const int kb_lane =
      (lane + (STRIX_MX4_MOE_GEMV_STAGGER ? ((warp * 4) & 31) : 0)) & 31;

  if (cnt == 1)
    dedup_full_body<ACT, 1>(c_out, a, wrow, srow, topk_w, slots, s_a, live, n,
                            lane, kb_lane, k_dim, total_blocks, a_top_k, lda,
                            ldc, clamp_scale, round_clamp);
  else if (cnt == 2)
    dedup_full_body<ACT, 2>(c_out, a, wrow, srow, topk_w, slots, s_a, live, n,
                            lane, kb_lane, k_dim, total_blocks, a_top_k, lda,
                            ldc, clamp_scale, round_clamp);
  else if (cnt == 3)
    dedup_full_body<ACT, 3>(c_out, a, wrow, srow, topk_w, slots, s_a, live, n,
                            lane, kb_lane, k_dim, total_blocks, a_top_k, lda,
                            ldc, clamp_scale, round_clamp);
  else
    dedup_full_body<ACT, 4>(c_out, a, wrow, srow, topk_w, slots, s_a, live, n,
                            lane, kb_lane, k_dim, total_blocks, a_top_k, lda,
                            ldc, clamp_scale, round_clamp);
}

template <int ACT, int CNT>
__device__ __forceinline__ void dedup_sub8_body(
    uint16_t* __restrict__ c_out, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ wrow, const uint8_t* __restrict__ srow,
    const float* __restrict__ topk_w, const int* __restrict__ slots,
    uint4 (*s_a)[kChunkHalf / 8], bool live, int n, int gl, int k_dim,
    int a_top_k, int64_t lda, int64_t ldc, float clamp_scale,
    int round_clamp) {
  const int num_steps = k_dim >> 8;
  const int nvec = k_dim >> 3;

  u32x4 q_cur = u32x4{};
  uint32_t s_cur = 0;
  if (live) {
    q_cur = load_nt16(wrow + int64_t(gl) * 16);
    s_cur = load_nt8(srow + gl);
  }

#pragma unroll
  for (int m = 0; m < CNT; ++m) {
    const int64_t arow = int64_t(slots[m]) / a_top_k;
    for (int i = threadIdx.x; i < nvec; i += kThreadsSub8) {
      s_a[m][i ^ ((i >> 3) & 3)] =
          *reinterpret_cast<const uint4*>(a + arow * lda + (i << 3));
    }
  }
  barrier();

  float acc[CNT];
#pragma unroll
  for (int m = 0; m < CNT; ++m) acc[m] = 0.f;

  for (int step = 0; step < num_steps; ++step) {
    const int kb = gl + (step << 3);
    if (live) {
      __builtin_amdgcn_sched_barrier(0);
      u32x4 q_next = u32x4{};
      uint32_t s_next = 0;
      if (step + 1 < num_steps) {
        q_next = load_nt16(wrow + int64_t(kb + 8) * 16);
        s_next = load_nt8(srow + kb + 8);
      }
      __builtin_amdgcn_sched_barrier(0);
      const int s0 = (kb << 2) | ((kb >> 1) & 3);
      const uint32_t words[4] = {q_cur.x, q_cur.y, q_cur.z, q_cur.w};
      float p[CNT];
#pragma unroll
      for (int m = 0; m < CNT; ++m) p[m] = 0.f;
#pragma unroll
      for (int ch = 0; ch < 4; ++ch) {
        uint32_t w0, w1, w2, w3;
        decode_fp4x8(words[ch], w0, w1, w2, w3);
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
          const uint4 av = s_a[m][s0 ^ ch];
          p[m] = dot2_bf16(w0, av.x, p[m]);
          p[m] = dot2_bf16(w1, av.y, p[m]);
          p[m] = dot2_bf16(w2, av.z, p[m]);
          p[m] = dot2_bf16(w3, av.w, p[m]);
        }
      }
      const float scale = __uint_as_float(s_cur << 23);
#pragma unroll
      for (int m = 0; m < CNT; ++m) acc[m] = __builtin_fmaf(p[m], scale, acc[m]);
      __builtin_amdgcn_sched_barrier(0);
      q_cur = q_next;
      s_cur = s_next;
    }
  }

#pragma unroll
  for (int m = 0; m < CNT; ++m) acc[m] = group_sum<8>(acc[m]);
  if (live && gl == 0) {
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
      float v = acc[m];
      if constexpr (ACT == kActClampedRelu2)
        v = clamped_relu2(v, clamp_scale, round_clamp);
      else if (topk_w)
        v *= topk_w[slots[m]];
      c_out[int64_t(slots[m]) * ldc + n] =
          static_cast<uint16_t>(pack_bf16x2(v, 0.f) & 0xffffu);
    }
  }
}

template <int ACT>
__device__ __forceinline__ void dedup_sub8_body_var(
    uint16_t* __restrict__ c_out, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ wrow, const uint8_t* __restrict__ srow,
    const float* __restrict__ topk_w, const int* __restrict__ slots, int cnt,
    uint4 (*s_a)[kChunkHalf / 8], bool live, int n, int gl, int k_dim,
    int a_top_k, int64_t lda, int64_t ldc, float clamp_scale,
    int round_clamp) {
  const int num_steps = k_dim >> 8;
  const int nvec = k_dim >> 3;

  u32x4 q_cur = u32x4{};
  uint32_t s_cur = 0;
  if (live) {
    q_cur = load_nt16(wrow + int64_t(gl) * 16);
    s_cur = load_nt8(srow + gl);
  }

  for (int m = 0; m < cnt; ++m) {
    const int64_t arow = int64_t(slots[m]) / a_top_k;
    for (int i = threadIdx.x; i < nvec; i += kThreadsSub8) {
      s_a[m][i ^ ((i >> 3) & 3)] =
          *reinterpret_cast<const uint4*>(a + arow * lda + (i << 3));
    }
  }
  barrier();

  float acc[kMaxGroupCap];
#pragma unroll
  for (int m = 0; m < kMaxGroupCap; ++m) acc[m] = 0.f;

  for (int step = 0; step < num_steps; ++step) {
    const int kb = gl + (step << 3);
    if (live) {
      __builtin_amdgcn_sched_barrier(0);
      u32x4 q_next = u32x4{};
      uint32_t s_next = 0;
      if (step + 1 < num_steps) {
        q_next = load_nt16(wrow + int64_t(kb + 8) * 16);
        s_next = load_nt8(srow + kb + 8);
      }
      __builtin_amdgcn_sched_barrier(0);
      const int s0 = (kb << 2) | ((kb >> 1) & 3);
      const uint32_t words[4] = {q_cur.x, q_cur.y, q_cur.z, q_cur.w};
      float p[kMaxGroupCap];
#pragma unroll
      for (int m = 0; m < kMaxGroupCap; ++m) p[m] = 0.f;
#pragma unroll
      for (int ch = 0; ch < 4; ++ch) {
        uint32_t w0, w1, w2, w3;
        decode_fp4x8(words[ch], w0, w1, w2, w3);
#pragma unroll
        for (int m = 0; m < kMaxGroupCap; ++m) {
          if (m < cnt) {
            const uint4 av = s_a[m][s0 ^ ch];
            p[m] = dot2_bf16(w0, av.x, p[m]);
            p[m] = dot2_bf16(w1, av.y, p[m]);
            p[m] = dot2_bf16(w2, av.z, p[m]);
            p[m] = dot2_bf16(w3, av.w, p[m]);
          }
        }
      }
      const float scale = __uint_as_float(s_cur << 23);
#pragma unroll
      for (int m = 0; m < kMaxGroupCap; ++m)
        if (m < cnt) acc[m] = __builtin_fmaf(p[m], scale, acc[m]);
      __builtin_amdgcn_sched_barrier(0);
      q_cur = q_next;
      s_cur = s_next;
    }
  }

#pragma unroll
  for (int m = 0; m < kMaxGroupCap; ++m)
    if (m < cnt) acc[m] = group_sum<8>(acc[m]);
  if (live && gl == 0) {
    for (int m = 0; m < cnt; ++m) {
      float v = acc[m];
      if constexpr (ACT == kActClampedRelu2)
        v = clamped_relu2(v, clamp_scale, round_clamp);
      else if (topk_w)
        v *= topk_w[slots[m]];
      c_out[int64_t(slots[m]) * ldc + n] =
          static_cast<uint16_t>(pack_bf16x2(v, 0.f) & 0xffffu);
    }
  }
}

template <int ACT>
__global__ __launch_bounds__(kThreadsSub8)
__attribute__((amdgpu_waves_per_eu(12))) void
mxfp4_moe_gemv_sub8_dedup_kernel(
    uint16_t* __restrict__ c_out, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
    const float* __restrict__ topk_w, const int32_t* __restrict__ work,
    int n_dim, int k_dim, int a_top_k, int64_t lda, int64_t ldw,
    int64_t lds_n, int64_t w_es, int64_t s_es, int64_t ldc, float clamp_scale,
    int round_clamp) {
  constexpr int kChunkVec = kChunkHalf / 8;  // 128 uint4 = 2 KiB * 8 = 16 KiB
  __shared__ __attribute__((aligned(16))) uint4 s_a[kMaxGroupCap][kChunkVec];

  const int widx = blockIdx.y;
  const int cnt = work[widx * kWorkStride + 1];
  if (cnt <= 0) return;

  const int lane = threadIdx.x % kWave, warp = threadIdx.x / kWave;
  const int g = lane >> 3;
  const int gl = lane & 7;
  const int n = blockIdx.x * kRowsSub8 + warp * 4 + g;
  const bool live = n < n_dim;
  const int e = work[widx * kWorkStride + 0];

  int slots[kMaxGroupCap];
#pragma unroll
  for (int m = 0; m < kMaxGroupCap; ++m)
    slots[m] = (m < cnt) ? work[widx * kWorkStride + 2 + m] : 0;

  if (e < 0) {
    if (live && gl == 0) c_out[int64_t(slots[0]) * ldc + n] = 0;
    return;
  }

  const uint8_t* wrow = w + int64_t(e) * w_es + (live ? int64_t(n) : 0) * ldw;
  const uint8_t* srow =
      scales + int64_t(e) * s_es + (live ? int64_t(n) : 0) * lds_n;

  if (cnt == 1)
    dedup_sub8_body<ACT, 1>(c_out, a, wrow, srow, topk_w, slots, s_a, live, n,
                            gl, k_dim, a_top_k, lda, ldc, clamp_scale,
                            round_clamp);
  else if (cnt == 2)
    dedup_sub8_body<ACT, 2>(c_out, a, wrow, srow, topk_w, slots, s_a, live, n,
                            gl, k_dim, a_top_k, lda, ldc, clamp_scale,
                            round_clamp);
  else if (cnt == 3)
    dedup_sub8_body<ACT, 3>(c_out, a, wrow, srow, topk_w, slots, s_a, live, n,
                            gl, k_dim, a_top_k, lda, ldc, clamp_scale,
                            round_clamp);
  else if (cnt == 4)
    dedup_sub8_body<ACT, 4>(c_out, a, wrow, srow, topk_w, slots, s_a, live, n,
                            gl, k_dim, a_top_k, lda, ldc, clamp_scale,
                            round_clamp);
  else
    dedup_sub8_body_var<ACT>(c_out, a, wrow, srow, topk_w, slots, cnt, s_a,
                             live, n, gl, k_dim, a_top_k, lda, ldc, clamp_scale,
                             round_clamp);
}

// 32-lane dedup body: 16 KiB LDS, kChunk=2048 for all CNT=1..4, warp stagger
// on power-of-2 row strides.
template <int ACT, int CNT>
__device__ __forceinline__ void dedup_full16k_body(
    uint16_t* __restrict__ c_out, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ we, const uint8_t* __restrict__ se,
    const float* __restrict__ topk_w, const int* __restrict__ slots,
    uint4* s_a_raw, bool live, int n, int lane, int kb_lane, int k_dim,
    int total_blocks, int a_top_k, int64_t lda, int64_t ldw, int64_t lds_n,
    int64_t ldc, float clamp_scale, int round_clamp) {
  constexpr int kChunk = kChunkFull;
  constexpr int kChunkVec = kChunk / 8;
  constexpr int kSteps = kChunk / (kWave * kBlock);
  float acc[CNT];
#pragma unroll
  for (int m = 0; m < CNT; ++m) acc[m] = 0.f;

  const uint8_t* wrow = we + (live ? int64_t(n) : 0) * ldw;
  const uint8_t* srow = se + (live ? int64_t(n) : 0) * lds_n;
  u32x4 q_cur = u32x4{};
  uint32_t s_cur = 0;
  if (live && kb_lane < total_blocks) {
    q_cur = load_nt16(wrow + int64_t(kb_lane) * 16);
    s_cur = load_nt8(srow + kb_lane);
  }

  for (int k0 = 0; k0 < k_dim; k0 += kChunk) {
    const int kc = min(kChunk, k_dim - k0);
    const int nvec = kc >> 3;
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
      const int64_t arow = int64_t(slots[m]) / a_top_k;
      uint4* sm = s_a_raw + m * kChunkVec;
      for (int i = threadIdx.x; i < kChunkVec && i < nvec; i += kThreads)
        sm[i ^ ((i >> 3) & 3)] =
            *reinterpret_cast<const uint4*>(a + arow * lda + k0 + (i << 3));
    }
    barrier();

    const int b0 = k0 / kBlock;
    const int nb_c = kc / kBlock;
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      const int kb = kb_lane + step * kWave;
      if (live && kb < nb_c) {
        __builtin_amdgcn_sched_barrier(0);
        const int next_gb = b0 + kb + kWave;
        u32x4 q_next = u32x4{};
        uint32_t s_next = 0;
        if (next_gb < total_blocks) {
          q_next = load_nt16(wrow + int64_t(next_gb) * 16);
          s_next = load_nt8(srow + next_gb);
        }
        __builtin_amdgcn_sched_barrier(0);
        const int s0 = (kb << 2) | ((kb >> 1) & 3);
        const uint32_t words[4] = {q_cur.x, q_cur.y, q_cur.z, q_cur.w};
        float p[CNT];
#pragma unroll
        for (int m = 0; m < CNT; ++m) p[m] = 0.f;
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
          uint32_t w0, w1, w2, w3;
          decode_fp4x8(words[ch], w0, w1, w2, w3);
#pragma unroll
          for (int m = 0; m < CNT; ++m) {
            const uint4 av = s_a_raw[m * kChunkVec + (s0 ^ ch)];
            p[m] = dot2_bf16(w0, av.x, p[m]);
            p[m] = dot2_bf16(w1, av.y, p[m]);
            p[m] = dot2_bf16(w2, av.z, p[m]);
            p[m] = dot2_bf16(w3, av.w, p[m]);
          }
        }
        const float scale = __uint_as_float(s_cur << 23);
#pragma unroll
        for (int m = 0; m < CNT; ++m) acc[m] = __builtin_fmaf(p[m], scale, acc[m]);
        __builtin_amdgcn_sched_barrier(0);
        q_cur = q_next;
        s_cur = s_next;
      }
    }
    if (k0 + kChunk < k_dim) barrier();
  }

#pragma unroll
  for (int m = 0; m < CNT; ++m) acc[m] = group_sum<kWave>(acc[m]);
  if (live && lane == 0) {
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
      float v = acc[m];
      if constexpr (ACT == kActClampedRelu2)
        v = clamped_relu2(v, clamp_scale, round_clamp);
      else if (topk_w)
        v *= topk_w[slots[m]];
      c_out[int64_t(slots[m]) * ldc + n] =
          static_cast<uint16_t>(pack_bf16x2(v, 0.f) & 0xffffu);
    }
  }
}

template <int ACT>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(12))) void
mxfp4_moe_gemv_full16k_dedup_kernel(
    uint16_t* __restrict__ c_out, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
    const float* __restrict__ topk_w, const int32_t* __restrict__ work,
    int n_dim, int k_dim, int a_top_k, int64_t lda, int64_t ldw,
    int64_t lds_n, int64_t w_es, int64_t s_es, int64_t ldc, float clamp_scale,
    int round_clamp) {
  constexpr int kLdsVecs = kMaxGroup * (kChunkFull / 8);  // 1024 uint4 = 16 KiB
  __shared__ __attribute__((aligned(16))) uint4 s_a[kLdsVecs];

  const int widx = blockIdx.y;
  const int cnt = work[widx * kWorkStride + 1];
  if (cnt <= 0) return;

  const int lane = threadIdx.x % kWave, warp = threadIdx.x / kWave;
  const int n = blockIdx.x * kRows + warp;
  const bool live = n < n_dim;
  const int e = work[widx * kWorkStride + 0];

  int slots[kMaxGroup];
#pragma unroll
  for (int m = 0; m < kMaxGroup; ++m)
    slots[m] = (m < cnt) ? work[widx * kWorkStride + 2 + m] : 0;

  if (e < 0) {
    if (live && lane == 0) c_out[int64_t(slots[0]) * ldc + n] = 0;
    return;
  }

  const uint8_t* we = w + int64_t(e) * w_es;
  const uint8_t* se = scales + int64_t(e) * s_es;
  const int total_blocks = k_dim / kBlock;
  const int kb_lane = (lane + ((warp * 4) & 31)) & 31;

  if (cnt == 1)
    dedup_full16k_body<ACT, 1>(c_out, a, we, se, topk_w, slots, s_a, live, n,
                               lane, kb_lane, k_dim, total_blocks, a_top_k, lda,
                               ldw, lds_n, ldc, clamp_scale, round_clamp);
  else if (cnt == 2)
    dedup_full16k_body<ACT, 2>(c_out, a, we, se, topk_w, slots, s_a, live, n,
                               lane, kb_lane, k_dim, total_blocks, a_top_k, lda,
                               ldw, lds_n, ldc, clamp_scale, round_clamp);
  else if (cnt == 3)
    dedup_full16k_body<ACT, 3>(c_out, a, we, se, topk_w, slots, s_a, live, n,
                               lane, kb_lane, k_dim, total_blocks, a_top_k, lda,
                               ldw, lds_n, ldc, clamp_scale, round_clamp);
  else
    dedup_full16k_body<ACT, 4>(c_out, a, we, se, topk_w, slots, s_a, live, n,
                               lane, kb_lane, k_dim, total_blocks, a_top_k, lda,
                               ldw, lds_n, ldc, clamp_scale, round_clamp);
}

inline bool moe_dedup_enabled() {
  static const bool on = [] {
    const char* env = std::getenv("STRIX_MX4_MOE_DEDUP");
    return !(env && env[0] == '0' && env[1] == '\0');
  }();
  return on;
}

}  // namespace

namespace {

bool aligned16(const torch::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

}  // namespace

// a: bf16 [M, K] when mul_routed_weight is false (w1: token rows, A row
// slot / top_k) or [M * top_k, K] when true (w2: slot rows). w: uint8 [E, N,
// K/2] packed e2m1 nibbles (low nibble = even k); w_scale: uint8 [E, N, K/32]
// UE8M0. topk_ids: contiguous int32 [M, top_k] with M <= 8. topk_weights:
// contiguous fp32 [M * top_k], applied iff mul_routed_weight. act_type 1
// (clamped_relu2, only without mul_routed_weight) fuses PR #75400's
// activation. Returns bf16 [M * top_k, N]: row slot of routed slot slot.
torch::Tensor mxfp4_moe_gemv(const torch::Tensor& a, const torch::Tensor& w,
                             const torch::Tensor& w_scale,
                             const std::optional<torch::Tensor>& topk_weights,
                             const torch::Tensor& topk_ids, int64_t n,
                             int64_t k, bool mul_routed_weight, int64_t act_type,
                             double clamp_scale, bool round_clamp) {
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.dim() == 2 &&
                  topk_ids.is_contiguous(),
              "topk_ids must be contiguous int32 [tokens, top_k]");
  const int64_t tokens = topk_ids.size(0), top_k = topk_ids.size(1);
  TORCH_CHECK(tokens >= 0 && tokens <= kMaxTokens,
              "mxfp4_moe_gemv is for at most ", kMaxTokens, " tokens");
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
  TORCH_CHECK(k % kBlock == 0, "K must be a multiple of ", kBlock);
  TORCH_CHECK(w_scale.size(0) == w.size(0) && w_scale.size(1) == n &&
                  w_scale.size(2) == k / kBlock,
              "w_scale must be [E, N, K/32] = [", w.size(0), ", ", n, ", ",
              k / kBlock, "]");
  TORCH_CHECK(act_type == kActNone || act_type == kActClampedRelu2,
              "act_type must be 0 (none) or 1 (clamped_relu2), got ", act_type);
  const bool act = act_type == kActClampedRelu2;
  TORCH_CHECK(!act || (clamp_scale > 0.0 && !mul_routed_weight),
              "clamped_relu2 needs clamp_scale > 0 and no mul_routed_weight");
  TORCH_CHECK(!topk_weights.has_value() || mul_routed_weight,
              "topk_weights apply to the w2 GEMV (mul_routed_weight)");
  const int64_t a_top_k = mul_routed_weight ? 1 : top_k;
  const int64_t slots = tokens * top_k;
  TORCH_CHECK(a_top_k >= 1 && (slots == 0 || (slots - 1) / a_top_k < a.size(0)),
              "a has fewer rows than tokens * top_k need");
  const float* tw = nullptr;
  if (topk_weights) {
    TORCH_CHECK(topk_weights->scalar_type() == at::kFloat &&
                    topk_weights->is_contiguous() &&
                    topk_weights->numel() >= slots,
                "topk_weights must be contiguous fp32 [tokens * top_k]");
    tw = topk_weights->data_ptr<float>();
  }

  auto c = torch::empty({slots, n}, a.options());
  if (slots == 0 || n == 0) return c;
  auto stream = at::hip::getCurrentHIPStream();
  if (tokens >= 2 && slots <= kMaxDedupSlots && moe_dedup_enabled()) {
    const int mg =
        (k >= 256 && k <= kChunkHalf && (k % 256 == 0)) ? kMaxGroupCap : kMaxGroup;
    auto work =
        at::empty({slots * kWorkStride}, topk_ids.options().dtype(at::kInt));
    mxfp4_moe_group_slots_kernel<<<1, 256, 0, stream>>>(
        work.data_ptr<int32_t>(), topk_ids.data_ptr<int32_t>(), int(slots),
        int(w.size(0)), mg);
#define STRIX_MX_MOE_DEDUP(ACT_T)                                             \
  mxfp4_moe_gemv_dedup_kernel<ACT_T>                                          \
      <<<dim3(unsigned((n + kRows - 1) / kRows), unsigned(slots)), kThreads,  \
         0, stream>>>(                                                        \
          reinterpret_cast<uint16_t*>(c.data_ptr()),                          \
          reinterpret_cast<const uint16_t*>(a.data_ptr()),                    \
          w.data_ptr<uint8_t>(), w_scale.data_ptr<uint8_t>(), tw,             \
          work.data_ptr<int32_t>(), int(n), int(k), int(a_top_k),             \
          a.stride(0), w.stride(1), w_scale.stride(1), w.stride(0),           \
          w_scale.stride(0), c.stride(0), float(clamp_scale),                 \
          int(round_clamp))
#define STRIX_MX_MOE_DEDUP_SUB8(ACT_T)                                        \
  mxfp4_moe_gemv_sub8_dedup_kernel<ACT_T>                                     \
      <<<dim3(unsigned((n + kRowsSub8 - 1) / kRowsSub8), unsigned(slots)),    \
         kThreadsSub8, 0, stream>>>(                                          \
          reinterpret_cast<uint16_t*>(c.data_ptr()),                          \
          reinterpret_cast<const uint16_t*>(a.data_ptr()),                    \
          w.data_ptr<uint8_t>(), w_scale.data_ptr<uint8_t>(), tw,             \
          work.data_ptr<int32_t>(), int(n), int(k), int(a_top_k),             \
          a.stride(0), w.stride(1), w_scale.stride(1), w.stride(0),           \
          w_scale.stride(0), c.stride(0), float(clamp_scale),                 \
          int(round_clamp))
#define STRIX_MX_MOE_DEDUP_FULL16K(ACT_T)                                     \
  mxfp4_moe_gemv_full16k_dedup_kernel<ACT_T>                                  \
      <<<dim3(unsigned((n + kRows - 1) / kRows), unsigned(slots)), kThreads,  \
         0, stream>>>(                                                        \
          reinterpret_cast<uint16_t*>(c.data_ptr()),                          \
          reinterpret_cast<const uint16_t*>(a.data_ptr()),                    \
          w.data_ptr<uint8_t>(), w_scale.data_ptr<uint8_t>(), tw,             \
          work.data_ptr<int32_t>(), int(n), int(k), int(a_top_k),             \
          a.stride(0), w.stride(1), w_scale.stride(1), w.stride(0),           \
          w_scale.stride(0), c.stride(0), float(clamp_scale),                 \
          int(round_clamp))
    if (k >= 256 && k <= kChunkHalf && (k % 256 == 0)) {
      if (act)
        STRIX_MX_MOE_DEDUP_SUB8(kActClampedRelu2);
      else
        STRIX_MX_MOE_DEDUP_SUB8(kActNone);
    } else if (k > kChunkHalf && !act) {
      STRIX_MX_MOE_DEDUP_FULL16K(kActNone);
    } else {
      if (act)
        STRIX_MX_MOE_DEDUP(kActClampedRelu2);
      else
        STRIX_MX_MOE_DEDUP(kActNone);
    }
#undef STRIX_MX_MOE_DEDUP_FULL16K
#undef STRIX_MX_MOE_DEDUP_SUB8
#undef STRIX_MX_MOE_DEDUP
    return c;
  }
#define STRIX_MX_MOE_GEMV(ACT_T, CHUNK)                                       \
  mxfp4_moe_gemv_kernel<ACT_T, CHUNK>                                         \
      <<<dim3(unsigned((n + kRows - 1) / kRows), unsigned(slots)), kThreads,  \
         0, stream>>>(                                                        \
          reinterpret_cast<uint16_t*>(c.data_ptr()),                          \
          reinterpret_cast<const uint16_t*>(a.data_ptr()),                    \
          w.data_ptr<uint8_t>(), w_scale.data_ptr<uint8_t>(), tw,             \
          topk_ids.data_ptr<int32_t>(), int(n), int(k), int(w.size(0)),       \
          int(a_top_k), a.stride(0), w.stride(1), w_scale.stride(1),          \
          w.stride(0), w_scale.stride(0), c.stride(0), float(clamp_scale),    \
          int(round_clamp))
#define STRIX_MX_MOE_GEMV_SUB8(ACT_T)                                         \
  mxfp4_moe_gemv_sub8_kernel<ACT_T>                                           \
      <<<dim3(unsigned((n + kRowsSub8 - 1) / kRowsSub8), unsigned(slots)),    \
         kThreadsSub8, 0, stream>>>(                                          \
          reinterpret_cast<uint16_t*>(c.data_ptr()),                          \
          reinterpret_cast<const uint16_t*>(a.data_ptr()),                    \
          w.data_ptr<uint8_t>(), w_scale.data_ptr<uint8_t>(), tw,             \
          topk_ids.data_ptr<int32_t>(), int(n), int(k), int(w.size(0)),       \
          int(a_top_k), a.stride(0), w.stride(1), w_scale.stride(1),          \
          w.stride(0), w_scale.stride(0), c.stride(0), float(clamp_scale),    \
          int(round_clamp))
  // Small-K multiples of 256 (w1's 768) use 8 lanes/row (4 rows/warp, 32
  // rows/block) so every lane is active across pipelined 128 B cache-line steps.
  if (k >= 256 && k <= kChunkHalf && (k % 256 == 0)) {
    if (act)
      STRIX_MX_MOE_GEMV_SUB8(kActClampedRelu2);
    else
      STRIX_MX_MOE_GEMV_SUB8(kActNone);
  } else if (k <= kChunkHalf) {
    if (act)
      STRIX_MX_MOE_GEMV(kActClampedRelu2, kChunkHalf);
    else
      STRIX_MX_MOE_GEMV(kActNone, kChunkHalf);
  } else {
    if (act)
      STRIX_MX_MOE_GEMV(kActClampedRelu2, kChunkFull);
    else
      STRIX_MX_MOE_GEMV(kActNone, kChunkFull);
  }
#undef STRIX_MX_MOE_GEMV_SUB8
#undef STRIX_MX_MOE_GEMV
  return c;
}

}  // namespace strix
