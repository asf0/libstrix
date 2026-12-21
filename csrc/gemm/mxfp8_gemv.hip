// SPDX-License-Identifier: GPL-3.0-only
// MXFP8 W8A16 GEMV for M <= 8: one warp per output row, kRows rows per block,
// A staged in swizzled LDS per K chunk and shared by the block's warps. Weights
// are decoded in registers straight from the e4m3 stream (the byte as an fp16
// holds value / 2^8, exact, widened to the bf16 pair) and dotted with
// v_dot2_f32_bf16; each lane owns 32-K blocks (32 weight bytes + one e8m0
// scale byte), prefetches the block one or two steps ahead inside its chunk (a
// chunk's first blocks go out with its A staging, so strix::barrier()'s
// lgkmcnt-only wait covers both), accumulates all M dot products, scales each
// block's partial by its e8m0 2^(s - 127) in fp32 and reduces over the warp.
//
// The weight stream is read once per launch, so it comes in with the streaming
// (nontemporal) hint, and the block a lane will use one or two steps later is
// requested ahead of this step's dots with scheduling barriers keeping it
// there: STRIX_MX8_GEMV_NT (default 1) picks the hint, STRIX_MX8_GEMV_PREFETCH2
// (default 0) the distance, STRIX_MX8_GEMV_ROWS (default 16) the warps per
// block. STRIX_MX8_GEMV_STAGGER (default 1) rotates each warp's lane -> block
// map and the chunk a block starts at, so the warps of a block stop lining up
// on one DRAM channel on power-of-two row strides. The kernel asks for the
// occupancy its LDS and thread count allow (amdgpu_waves_per_eu) so the
// scheduler does not trade it for ILP.
//
// Layout (Quark / OCP MXFP8): w float8_e4m3fn [N, K], scales uint8 [N, K/32]
// e8m0 (byte s scales its 32 values by 2^(s - 127); 255 is NaN, and the
// block scaled here is tiny 2^-127 values, matching the fp32 reference).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"

// Weight and scale reads with the streaming hint: 1 __builtin_nontemporal_load,
// 0 plain (cached) loads. The same bytes either way.
#ifndef STRIX_MX8_GEMV_NT
#define STRIX_MX8_GEMV_NT 1
#endif
// Blocks per lane in flight across steps: 0 requests the block one step ahead
// (32 B/lane) and 1 the one two steps ahead (64 B/lane).
#ifndef STRIX_MX8_GEMV_PREFETCH2
#define STRIX_MX8_GEMV_PREFETCH2 0
#endif
// Output rows per block, one warp each: 16 (512 threads) or 8 (256). 16 is
// faster on every shape at M = 1 and M = 4 in the cold-DRAM sweep (to +21.7%).
#ifndef STRIX_MX8_GEMV_ROWS
#define STRIX_MX8_GEMV_ROWS 16
#endif
// 1 rotates the lane -> 32-K block map per warp and starts each block's chunk
// walk at a different chunk: on power-of-two (4 KiB-aligned) row strides every
// warp would otherwise read the same block offset of its own row at the same
// time, camping on one DRAM channel/bank. 0 reads each row straight through.
#ifndef STRIX_MX8_GEMV_STAGGER
#define STRIX_MX8_GEMV_STAGGER 1
#endif

namespace strix {
namespace {

constexpr int kBlock = 32;  // elements per e8m0 scale byte
constexpr int kMaxM = 8;    // rows the op decodes (M <= 8)
constexpr int kRows = STRIX_MX8_GEMV_ROWS;  // output rows per block, a warp each
constexpr int kThreads = kRows * kWave;
static_assert(kRows == 8 || kRows == 16, "STRIX_MX8_GEMV_ROWS must be 8 or 16");
static_assert(kThreads <= 1024, "a block of kRows warps fits one CU");

typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float dot2_bf16(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a),
                                         __builtin_bit_cast(bf16x2, b), c,
                                         false);
}

// The fp32 power of two that turns the e4m3 -> fp16 decode (value / 2^8) back
// into the checkpoint's scaled value: 2^(s - 119) = 2^(s - 127) * 2^8. s == 255
// is the e8m0 NaN; s >= 247 has no fp32 exponent field (the scaled weights
// overflow bf16 anyway), clamped so the multiplier saturates to inf instead
// of wrapping into the sign bit.
__device__ __forceinline__ float e8m0_mul(int s) {
  if (s == 255) return __uint_as_float(0x7fc00000u);
  return __uint_as_float((uint32_t(s > 246 ? 246 : s) + 8u) << 23);
}

// Four e4m3 bytes (k order 0..3) -> the fp16 pairs (k0, k1) and (k2, k3)
// holding value / 2^8: each byte b goes to its own 16-bit lane with one
// v_perm, then (b + (b & 0x80)) << 7 moves the sign from bit 7 to bit 15 and
// the exponent / mantissa to bits 7-14.
__device__ __forceinline__ void fp8x4_half_bits(uint32_t q, uint32_t& lo,
                                                uint32_t& hi) {
  const uint32_t x0 = __builtin_amdgcn_perm(0u, q, 0x0c010c00u);  // b0, b1
  const uint32_t x1 = __builtin_amdgcn_perm(0u, q, 0x0c030c02u);  // b2, b3
  lo = (x0 + (x0 & 0x00800080u)) << 7;
  hi = (x1 + (x1 & 0x00800080u)) << 7;
}

// Four e4m3 bytes -> two bf16 pairs (bytes 0, 1 in lo; 2, 3 in hi) holding
// value / 2^8, exact (subnormals included). The block's e8m0 scale is a power
// of two and is applied in fp32 after the 32-element dot product instead.
__device__ __forceinline__ void e4m3x4_bf16(uint32_t q, uint32_t& lo, uint32_t& hi) {
  uint32_t l, h;
  fp8x4_half_bits(q, l, h);
  const __half2 a = *reinterpret_cast<const __half2*>(&l);
  const __half2 b = *reinterpret_cast<const __half2*>(&h);
  lo = __builtin_amdgcn_perm(__float_as_uint(__half2float(a.y)),
                             __float_as_uint(__half2float(a.x)), 0x07060302u);
  hi = __builtin_amdgcn_perm(__float_as_uint(__half2float(b.y)),
                             __float_as_uint(__half2float(b.x)), 0x07060302u);
}

// One 16-byte weight stream and one e8m0 scale byte, read with the streaming
// hint when asked for.
__device__ __forceinline__ u32x4 load_nt16(const uint8_t* p) {
#if STRIX_MX8_GEMV_NT
  return __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
#else
  const uint4 v = *reinterpret_cast<const uint4*>(p);
  return u32x4{v.x, v.y, v.z, v.w};
#endif
}

__device__ __forceinline__ uint32_t load_nt8(const uint8_t* p) {
#if STRIX_MX8_GEMV_NT
  return __builtin_nontemporal_load(p);
#else
  return *p;
#endif
}

// K values staged per chunk: keep s_a <= 16 KiB/WG so the blocks per CU the
// waves hint asks for stay resident for all M.
template <int M>
constexpr int mx8_chunk() {
  return M <= 4 ? 2048 : 1024;
}

// Waves per SIMD the kernel asks the compiler for (amdgpu_waves_per_eu): what
// its LDS and thread count allow on one WGP (128 KiB, 4 SIMDs). 16-row blocks
// are two per CU at most (8 waves/SIMD), so they ask for no more than that;
// 8-row blocks take 12, moe_v2_waves' ceiling. Without the request the
// scheduler may trade occupancy for ILP (254-256 VGPRs, one block fewer).
template <int M, int THREADS>
constexpr int mx8_gemv_waves(int chunk) {
  const int lds = ((M * (chunk / 8) * 16 + 511) / 512) * 512;
  const int blocks = 131072 / lds;
  const int waves = blocks * (THREADS / 32) / 4;
  const int cap = THREADS > 256 ? 8 : 12;
  return waves < 1 ? 1 : waves > cap ? cap : waves;
}

template <int M>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(mx8_gemv_waves<M, kThreads>(mx8_chunk<M>())))) void
mxfp8_gemv_kernel(uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
                  const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
                  int N, int K, int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc) {
  constexpr int kChunk = mx8_chunk<M>();
  constexpr int kChunkVec = kChunk / 8;  // 16-byte uint4 vectors per A row
  constexpr int kStageIters = (M * kChunkVec + kThreads - 1) / kThreads;
  constexpr int kSteps = kChunk / (kWave * kBlock);
  // How many steps ahead the prefetch requests a lane's block: with 2 the
  // block after the next is in flight too (64 B/lane instead of 32 B).
  constexpr int kAhead = STRIX_MX8_GEMV_PREFETCH2 ? 2 : 1;
  static_assert(kChunk % (kWave * kBlock) == 0);
  static_assert(M * kChunkVec * 16 <= 131072, "s_a fits one WGP's LDS");
  static_assert(mx8_gemv_waves<M, kThreads>(kChunk) >= 1,
                "the LDS keeps at least one block per SIMD resident");
  __shared__ __attribute__((aligned(16))) uint4 s_a[M][kChunkVec];

  const int lane = threadIdx.x % kWave, warp = threadIdx.x / kWave;
  const int n = blockIdx.x * kRows + warp;
  const bool live = n < N;
  const int total_blocks = K / kBlock;

  // Bank camping: rows 4 KiB apart (or any power of two) put every warp of a
  // block on the same DRAM channel/bank while they read the same block offset
  // of their own row. (lane + k_off) & 31 stays a bijection on 0..31 inside
  // each warp -- it still reads all 32 blocks of a step, so the staged A and
  // the dots are unchanged -- while shifting adjacent warps 256 B along their
  // rows, and starting each block's chunk walk at a different chunk spreads
  // the warps that read the same blocks across the chunk stream.
  const int k_off = STRIX_MX8_GEMV_STAGGER ? ((warp * 8) & (kWave - 1)) : 0;
  const int kb_lane = (lane + k_off) & (kWave - 1);
  const int nchunks = max((K + kChunk - 1) / kChunk, 1);
  int ci = STRIX_MX8_GEMV_STAGGER ? (int(blockIdx.x) * 7) % nchunks : 0;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  const uint8_t* wrow = w + int64_t(live ? n : 0) * ldw;
  const uint8_t* srow = scales + int64_t(live ? n : 0) * lds_n;

  // One lane's 32-K block: 32 weight bytes as two 16-byte streams plus the
  // block's e8m0 byte. A block past K is left as it was (and never used).
  auto load = [&](int gb, u32x4& q0, u32x4& q1, uint32_t& s) {
    if (gb < total_blocks) {
      q0 = load_nt16(wrow + int64_t(gb) * kBlock);
      q1 = load_nt16(wrow + int64_t(gb) * kBlock + 16);
      s = load_nt8(srow + gb);
    }
  };

  for (int done = 0; done < nchunks; ++done) {
    const int k0 = ci * kChunk;
    const int kc = min(kChunk, K - k0);
    const int nvec = kc >> 3;
    const int b0 = k0 / kBlock;
    const int nb_c = kc / kBlock;
    // Request this chunk's first kAhead blocks here, so they are in flight
    // while A is staged and the barrier's lgkmcnt wait covers both: chunks are
    // visited in a rotated order, so the prefetch in the step loop below only
    // ever looks ahead inside this chunk.
    u32x4 q0_cur = u32x4{}, q1_cur = u32x4{};
    uint32_t s_cur = 0;
    if (live) load(b0 + kb_lane, q0_cur, q1_cur, s_cur);
#if STRIX_MX8_GEMV_PREFETCH2
    u32x4 q0_a1 = u32x4{}, q1_a1 = u32x4{};
    uint32_t s_a1 = 0;
    if (live && kSteps > 1) load(b0 + kb_lane + kWave, q0_a1, q1_a1, s_a1);
#endif
    // Stage A rows [M][k0, k0+kc) cooperatively with XOR bank swizzle:
    // linear uint4 index u = (kb << 2) | c maps to u ^ ((kb >> 1) & 3) so
    // ds_load_b128 across 32 lanes (64-byte block stride) hits all 32 banks.
#pragma unroll
    for (int iter = 0; iter < kStageIters; ++iter) {
      const int i = threadIdx.x + iter * kThreads;
      if (i < M * kChunkVec) {
        const int m = i / kChunkVec;
        const int u = i % kChunkVec;
        if (u < nvec) {
          s_a[m][u ^ ((u >> 3) & 3)] = *reinterpret_cast<const uint4*>(
              a + int64_t(m) * lda + k0 + (u << 3));
        }
      }
    }
    barrier();

#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      const int kb = kb_lane + step * kWave;
      if (live && kb < nb_c) {
        // Request this lane's later block before this step's dots, then keep
        // the two groups of instructions apart so the compiler cannot sink
        // the loads below the math (they complete in issue order, so a scale
        // fetched after the weights would make this step wait for those too).
        __builtin_amdgcn_sched_barrier(0);
        u32x4 q0_n = u32x4{}, q1_n = u32x4{};
        uint32_t s_n = 0;
        if (step + kAhead < kSteps) load(b0 + kb + kAhead * kWave, q0_n, q1_n, s_n);
        __builtin_amdgcn_sched_barrier(0);
        const int s0 = (kb << 2) | ((kb >> 1) & 3);
        const uint32_t words[8] = {q0_cur.x, q0_cur.y, q0_cur.z, q0_cur.w,
                                  q1_cur.x, q1_cur.y, q1_cur.z, q1_cur.w};
        float p[M];
#pragma unroll
        for (int m = 0; m < M; ++m) p[m] = 0.f;
#pragma unroll
        for (int cw = 0; cw < 8; ++cw) {
          uint32_t w0, w1;
          e4m3x4_bf16(words[cw], w0, w1);
          // Weight word cw covers values 4*cw..4*cw+3: A uint4 (8 values)
          // s0 ^ (cw >> 1), its low pair for even cw, high pair for odd.
          const int sidx = s0 ^ (cw >> 1);
#pragma unroll
          for (int m = 0; m < M; ++m) {
            const uint4 av = s_a[m][sidx];
            const uint32_t a0 = (cw & 1) ? av.z : av.x;
            const uint32_t a1 = (cw & 1) ? av.w : av.y;
            p[m] = dot2_bf16(w0, a0, p[m]);
            p[m] = dot2_bf16(w1, a1, p[m]);
          }
        }
        const float scale = e8m0_mul(s_cur);
#pragma unroll
        for (int m = 0; m < M; ++m)
          acc[m] = __builtin_fmaf(p[m], scale, acc[m]);
        __builtin_amdgcn_sched_barrier(0);
#if STRIX_MX8_GEMV_PREFETCH2
        q0_cur = q0_a1, q1_cur = q1_a1, s_cur = s_a1;
        q0_a1 = q0_n, q1_a1 = q1_n, s_a1 = s_n;
#else
        q0_cur = q0_n, q1_cur = q1_n, s_cur = s_n;
#endif
      }
    }
    // The next chunk stages into s_a: keep every warp off it until the dots of
    // this one are done, whatever order the chunks are visited in.
    if (done + 1 < nchunks) barrier();
    if (++ci == nchunks) ci = 0;
  }

#pragma unroll
  for (int m = 0; m < M; ++m) {
    acc[m] = group_sum<kWave>(acc[m]);
    if (live && lane == 0)
      c[int64_t(m) * ldc + n] =
          static_cast<uint16_t>(pack_bf16x2(acc[m], 0.f) & 0xffffu);
  }
}

// Generic sub-warp MXFP8 GEMV for small K (single chunk, no idle lanes):
//   LANES=16: 2 rows/warp, 16 rows/block, 512 K/step (hits K=1536, GDN o_proj)
//   LANES=8:  4 rows/warp, 32 rows/block, 256 K/step (hits K=768, latent up_proj)
template <int M, int LANES, int MAX_K>
__global__ __launch_bounds__(256)
__attribute__((amdgpu_waves_per_eu(mx8_gemv_waves<M, 256>(MAX_K)))) void
mxfp8_gemv_sub_kernel(uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
                      const uint8_t* __restrict__ w,
                      const uint8_t* __restrict__ scales, int N, int K,
                      int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc) {
  constexpr int kThreadsSub = 256;
  constexpr int kRowsPerWarp = kWave / LANES;
  constexpr int kRowsSub = (kThreadsSub / kWave) * kRowsPerWarp;
  constexpr int kChunkVec = MAX_K / 8;
  constexpr int kStageIters = (M * kChunkVec + kThreadsSub - 1) / kThreadsSub;
  static_assert(kChunkVec * M * 16 <= 131072, "s_a fits one WGP's LDS");
  __shared__ __attribute__((aligned(16))) uint4 s_a[M][kChunkVec];

  const int lane = threadIdx.x % kWave, warp = threadIdx.x / kWave;
  const int g = lane / LANES;
  const int gl = lane & (LANES - 1);
  const int n = blockIdx.x * kRowsSub + warp * kRowsPerWarp + g;
  const bool live = n < N;
  const int num_steps = K / (LANES * kBlock);
  const int nvec = K >> 3;

  const uint8_t* wrow = w + int64_t(live ? n : 0) * ldw;
  const uint8_t* srow = scales + int64_t(live ? n : 0) * lds_n;

  auto load = [&](int gb, u32x4& q0, u32x4& q1, uint32_t& s) {
    q0 = load_nt16(wrow + int64_t(gb) * kBlock);
    q1 = load_nt16(wrow + int64_t(gb) * kBlock + 16);
    s = load_nt8(srow + gb);
  };

  u32x4 q0_cur = u32x4{}, q1_cur = u32x4{};
  uint32_t s_cur = 0;
  if (live && num_steps > 0) load(gl, q0_cur, q1_cur, s_cur);

#pragma unroll
  for (int iter = 0; iter < kStageIters; ++iter) {
    const int i = threadIdx.x + iter * kThreadsSub;
    if (i < M * kChunkVec) {
      const int m = i / kChunkVec;
      const int u = i % kChunkVec;
      if (u < nvec) {
        s_a[m][u ^ ((u >> 3) & 3)] = *reinterpret_cast<const uint4*>(
            a + int64_t(m) * lda + (u << 3));
      }
    }
  }
  barrier();

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  for (int step = 0; step < num_steps; ++step) {
    const int kb = gl + step * LANES;
    if (live) {
      __builtin_amdgcn_sched_barrier(0);
      u32x4 q0_n = u32x4{}, q1_n = u32x4{};
      uint32_t s_n = 0;
      if (step + 1 < num_steps) load(kb + LANES, q0_n, q1_n, s_n);
      __builtin_amdgcn_sched_barrier(0);
      const int s0 = (kb << 2) | ((kb >> 1) & 3);
      const uint32_t words[8] = {q0_cur.x, q0_cur.y, q0_cur.z, q0_cur.w,
                                 q1_cur.x, q1_cur.y, q1_cur.z, q1_cur.w};
      float p[M];
#pragma unroll
      for (int m = 0; m < M; ++m) p[m] = 0.f;
#pragma unroll
      for (int cw = 0; cw < 8; ++cw) {
        uint32_t w0, w1;
        e4m3x4_bf16(words[cw], w0, w1);
        const int sidx = s0 ^ (cw >> 1);
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint4 av = s_a[m][sidx];
          const uint32_t a0 = (cw & 1) ? av.z : av.x;
          const uint32_t a1 = (cw & 1) ? av.w : av.y;
          p[m] = dot2_bf16(w0, a0, p[m]);
          p[m] = dot2_bf16(w1, a1, p[m]);
        }
      }
      const float scale = e8m0_mul(s_cur);
#pragma unroll
      for (int m = 0; m < M; ++m)
        acc[m] = __builtin_fmaf(p[m], scale, acc[m]);
      __builtin_amdgcn_sched_barrier(0);
      q0_cur = q0_n, q1_cur = q1_n, s_cur = s_n;
    }
  }

#pragma unroll
  for (int m = 0; m < M; ++m) {
    acc[m] = group_sum<LANES>(acc[m]);
    if (live && gl == 0)
      c[int64_t(m) * ldc + n] =
          static_cast<uint16_t>(pack_bf16x2(acc[m], 0.f) & 0xffffu);
  }
}

}  // namespace

// x: [M, K] bf16, M <= 8, K % 32 == 0; w: float8_e4m3fn [N, K] (rows
// 16-byte aligned); scales: uint8 [N, K/32]. Returns [M, N] bf16.
torch::Tensor mxfp8_gemv(const torch::Tensor& x, const torch::Tensor& w,
                         const torch::Tensor& scales) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                  x.stride(1) == 1 && x.stride(0) % 8 == 0,
              "x must be bf16 [M, K] with 16-byte aligned rows");
  TORCH_CHECK(w.scalar_type() == at::kFloat8_e4m3fn && w.dim() == 2 &&
                  w.stride(1) == 1 && w.stride(0) % 16 == 0,
              "w must be float8_e4m3fn [N, K] with 16-byte aligned rows");
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(m >= 1 && m <= kMaxM, "mxfp8_gemv is for M <= ", kMaxM);
  TORCH_CHECK(w.size(1) == k && k % kBlock == 0, "K mismatch or K % 32");
  TORCH_CHECK(scales.scalar_type() == at::kByte && scales.dim() == 2 &&
                  scales.size(0) == n && scales.size(1) == k / kBlock &&
                  scales.stride(1) == 1,
              "scales must be uint8 [N, K/32]");
  auto c = torch::empty({m, n}, x.options());
  if (m == 0 || n == 0) return c;
  auto stream = at::hip::getCurrentHIPStream();
#define STRIX_MX8_SUB(M, LANES, MAX_K, ROWS_SUB)                              \
  mxfp8_gemv_sub_kernel<M, LANES, MAX_K>                                      \
      <<<dim3((n + (ROWS_SUB) - 1) / (ROWS_SUB)), 256, 0, stream>>>(         \
          reinterpret_cast<uint16_t*>(c.data_ptr()),                          \
          reinterpret_cast<const uint16_t*>(x.data_ptr()),                    \
          reinterpret_cast<const uint8_t*>(w.data_ptr()),                     \
          reinterpret_cast<const uint8_t*>(scales.data_ptr()), int(n), int(k),\
          x.stride(0), w.stride(0), scales.stride(0), c.stride(0))
#define STRIX_MX8_GEMV(M)                                                     \
  mxfp8_gemv_kernel<M><<<dim3((n + kRows - 1) / kRows), kThreads, 0,         \
                         stream>>>(                                          \
      reinterpret_cast<uint16_t*>(c.data_ptr()),                              \
      reinterpret_cast<const uint16_t*>(x.data_ptr()),                       \
      reinterpret_cast<const uint8_t*>(w.data_ptr()),                        \
      reinterpret_cast<const uint8_t*>(scales.data_ptr()), int(n), int(k),   \
      x.stride(0), w.stride(0), scales.stride(0), c.stride(0))
  if (k >= 512 && k <= 1536 && (k % 512 == 0)) {
    if (m == 1) STRIX_MX8_SUB(1, 16, 1536, 16);
    else if (m == 2) STRIX_MX8_SUB(2, 16, 1536, 16);
    else if (m == 3) STRIX_MX8_SUB(3, 16, 1536, 16);
    else if (m == 4) STRIX_MX8_SUB(4, 16, 1536, 16);
    else if (m == 5) STRIX_MX8_SUB(5, 16, 1536, 16);
    else if (m == 6) STRIX_MX8_SUB(6, 16, 1536, 16);
    else if (m == 7) STRIX_MX8_SUB(7, 16, 1536, 16);
    else STRIX_MX8_SUB(8, 16, 1536, 16);
  } else if (k >= 256 && k <= 1024 && (k % 256 == 0)) {
    if (m == 1) STRIX_MX8_SUB(1, 8, 1024, 32);
    else if (m == 2) STRIX_MX8_SUB(2, 8, 1024, 32);
    else if (m == 3) STRIX_MX8_SUB(3, 8, 1024, 32);
    else if (m == 4) STRIX_MX8_SUB(4, 8, 1024, 32);
    else if (m == 5) STRIX_MX8_SUB(5, 8, 1024, 32);
    else if (m == 6) STRIX_MX8_SUB(6, 8, 1024, 32);
    else if (m == 7) STRIX_MX8_SUB(7, 8, 1024, 32);
    else STRIX_MX8_SUB(8, 8, 1024, 32);
  } else {
    if (m == 1) STRIX_MX8_GEMV(1);
    else if (m == 2) STRIX_MX8_GEMV(2);
    else if (m == 3) STRIX_MX8_GEMV(3);
    else if (m == 4) STRIX_MX8_GEMV(4);
    else if (m == 5) STRIX_MX8_GEMV(5);
    else if (m == 6) STRIX_MX8_GEMV(6);
    else if (m == 7) STRIX_MX8_GEMV(7);
    else STRIX_MX8_GEMV(8);
  }
#undef STRIX_MX8_GEMV
#undef STRIX_MX8_SUB
  return c;
}

}  // namespace strix
