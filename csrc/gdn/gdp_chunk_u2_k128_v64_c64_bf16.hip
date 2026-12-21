// SPDX-License-Identifier: GPL-3.0-only
// Native U=2 Gated DeltaProduct chunked prefill (NemoChonk-Nano's
// MistralGDPAttention layers): head_k = 128, head_v = 64, 32 real tokens per
// chunk (64 flat Householder steps), bf16 q/k/v, fp32 gates and state.
//
// Eliminates the T -> 2T _expand_householder_updates materialization and the
// output[1::2] slice copy of gdn_chunk_fwd_k128_v64_c64_bf16, and cuts Q's
// L2 norm, Q@K^T (P), Q@S, and P@Vn WMMAs in half because each token only reads
// out on its odd (second) Householder update and only decays on its even
// (first) update.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kC = 64;      // flat Householder steps per chunk
constexpr int kToks = 32;   // real tokens per chunk (kC / 2)
constexpr int kD = 128;     // head_k
constexpr int kV = 64;      // head_v
constexpr int kBV = 64;
constexpr int kThreads = 256;
constexpr int kPD = kD + 8;  // 136 (16B aligned rows)
constexpr int kPC = kC + 8;  // 72  (16B aligned rows)

__device__ __forceinline__ uint16_t to_bf16(float x) {
  return static_cast<uint16_t>(pack_bf16x2(x, 0.f) & 0xffffu);
}
__device__ __forceinline__ float from_bf16(uint16_t x) {
  return __uint_as_float(uint32_t(x) << 16);
}

__device__ __forceinline__ bf16x16 load_frag_v2(const uint16_t* base, int64_t ld,
                                                int lane) {
  typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
  const uint4* p = reinterpret_cast<const uint4*>(base + (lane % 16) * ld);
  const uint4 lo = p[0], hi = p[1];
  const u32x8 v = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  return __builtin_bit_cast(bf16x16, v);
}

template <typename StateT>
__device__ __forceinline__ float load_state1(const StateT* p, int i);
template <>
__device__ __forceinline__ float load_state1<float>(const float* p, int i) {
  return p[i];
}
template <>
__device__ __forceinline__ float load_state1<uint16_t>(const uint16_t* p,
                                                       int i) {
  return from_bf16(p[i]);
}
template <typename StateT>
__device__ __forceinline__ void store_state1(StateT* p, int i, float v);
template <>
__device__ __forceinline__ void store_state1<float>(float* p, int i, float v) {
  p[i] = v;
}
template <>
__device__ __forceinline__ void store_state1<uint16_t>(uint16_t* p, int i,
                                                       float v) {
  p[i] = to_bf16(v);
}

struct ChunkPos {
  int seq, t0_tok, rows_tok, chunk;
};

__device__ __forceinline__ ChunkPos locate_chunk(const int32_t* cu,
                                                 const int32_t* chunk_off,
                                                 int nseq, int chunk) {
  int n = 0;
  for (int i = 1; i < nseq; ++i) n += chunk_off[i] <= chunk;
  const int t0 = cu[n] + (chunk - chunk_off[n]) * kToks;
  return {n, t0, min(kToks, cu[n + 1] - t0), chunk};
}

__device__ __forceinline__ void load_k_u2_128(uint16_t* dst,
                                              const uint16_t* src,
                                              int64_t ldk_t, int64_t ldk_u,
                                              int rows_tok, int tid) {
  const int rows_step = rows_tok * 2;
  for (int ch = tid; ch < kC * (kD / 8); ch += kThreads) {
    const int s = ch / (kD / 8), c = (ch % (kD / 8)) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (s < rows_step) {
      const int tok = s >> 1, u = s & 1;
      v = *reinterpret_cast<const uint4*>(src + tok * ldk_t + u * ldk_u + c);
    }
    *reinterpret_cast<uint4*>(dst + s * kPD + c) = v;
  }
}

__device__ __forceinline__ void load_q_u2_128(uint16_t* dst,
                                              const uint16_t* src,
                                              int64_t ldq_t, int rows_tok,
                                              int tid) {
  for (int ch = tid; ch < kToks * (kD / 8); ch += kThreads) {
    const int r = ch / (kD / 8), c = (ch % (kD / 8)) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < rows_tok)
      v = *reinterpret_cast<const uint4*>(src + r * ldq_t + c);
    *reinterpret_cast<uint4*>(dst + r * kPD + c) = v;
  }
}

__device__ __forceinline__ void l2norm_row_128(uint16_t* row, int lane) {
  const uint2 p = *reinterpret_cast<const uint2*>(row + lane * 4);
  const float f0 = bf16_lo(p.x), f1 = bf16_hi(p.x);
  const float f2 = bf16_lo(p.y), f3 = bf16_hi(p.y);
  const float ss = group_sum<32>(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3);
  const float inv = rsqrtf(ss + 1e-6f);
  *reinterpret_cast<uint2*>(row + lane * 4) = make_uint2(
      pack_bf16x2(f0 * inv, f1 * inv), pack_bf16x2(f2 * inv, f3 * inv));
}

__device__ __forceinline__ void l2norm_rows_u2_128(uint16_t* s_k, uint16_t* s_q,
                                                   int rows_tok, int lane,
                                                   int wave) {
  const int rows_step = rows_tok * 2;
  barrier();
  for (int r = wave; r < rows_step; r += 8)
    l2norm_row_128(s_k + r * kPD, lane);
  for (int r = wave; r < rows_tok; r += 8)
    l2norm_row_128(s_q + r * kPD, lane);
}

// Single-wave32 inclusive scan over the 32 real tokens of one chunk.
__device__ __forceinline__ void load_gates_u2(float* s_gc_tok, float* s_beta,
                                              const float* g,
                                              const float* beta,
                                              int64_t t0_tok, int rows_tok,
                                              int64_t ldg_t, int64_t ldb_t,
                                              int64_t ldb_u, int h, int tid) {
  if (tid < kToks) {
    float g_val = tid < rows_tok ? g[(t0_tok + tid) * ldg_t + h] : 0.f;
#pragma unroll
    for (int off = 1; off < kWave; off <<= 1) {
      const float u = __shfl_up(g_val, off, kWave);
      if (tid >= off) g_val += u;
    }
    s_gc_tok[tid] = g_val;
  }
  if (tid < kC) {
    const int tok = tid >> 1, u = tid & 1;
    s_beta[tid] =
        tok < rows_tok ? beta[(t0_tok + tok) * ldb_t + h * 2 + u * ldb_u] : 0.f;
  }
  barrier();
}

// ---------------------------------------------------------------- kernel 1

template <bool L2Norm>
__global__ __launch_bounds__(kThreads) void gdp_chunk_u2_prep_kernel(
    uint16_t* __restrict__ a_out, uint16_t* __restrict__ p_out,
    float* __restrict__ gc_out, const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k, const float* __restrict__ g,
    const float* __restrict__ beta, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ chunk_off, int nseq, int hv, int hk,
    int64_t ldq_t, int64_t ldq_h, int64_t ldk_t, int64_t ldk_h, int64_t ldk_u,
    int64_t ldg_t, int64_t ldb_t, int64_t ldb_u, float scale) {
  __shared__ __attribute__((aligned(16))) uint16_t s_k[kC * kPD];
  __shared__ __attribute__((aligned(16))) uint16_t s_q[kToks * kPD];
  __shared__ float s_m[kC][kC + 1];
  __shared__ float s_gc_tok[kToks], s_beta[kC];

  const int chunk = blockIdx.y;
  if (chunk >= chunk_off[nseq]) return;
  const int h = blockIdx.x, tid = threadIdx.x, lane = tid % kWave;
  const int wave = tid / kWave;
  const ChunkPos cp = locate_chunk(cu, chunk_off, nseq, chunk);
  const int kh = h / (hv / hk);

  load_gates_u2(s_gc_tok, s_beta, g, beta, cp.t0_tok, cp.rows_tok, ldg_t, ldb_t,
                ldb_u, h, tid);
  if (tid < kToks)
    gc_out[(size_t(cp.chunk) * hv + h) * kToks + tid] = s_gc_tok[tid];
  load_k_u2_128(s_k, k + cp.t0_tok * ldk_t + kh * ldk_h, ldk_t, ldk_u,
                cp.rows_tok, tid);
  load_q_u2_128(s_q, q + cp.t0_tok * ldq_t + kh * ldq_h, ldq_t, cp.rows_tok,
                tid);
  if constexpr (L2Norm)
    l2norm_rows_u2_128(s_k, s_q, cp.rows_tok, lane, wave);
  barrier();

  // M[64][64] from K@K^T (exact same tiling as gdn_chunk_prep_kernel).
  const int ti = wave / 2;
  const size_t a_base = (size_t(cp.chunk) * hv + h) * kC * kC;
  const size_t p_base = (size_t(cp.chunk) * hv + h) * kToks * kC;
#pragma unroll
  for (int jj = 0; jj < 2; ++jj) {
    const int tj = 2 * (wave % 2) + jj;
    f32x8 kk_acc = {};
    if (tj <= ti) {
#pragma unroll
      for (int d = 0; d < kD; d += 16) {
        const bf16x16 kb = load_frag_v2(s_k + tj * 16 * kPD + d, kPD, lane);
        kk_acc = wmma_bf16(load_frag_v2(s_k + ti * 16 * kPD + d, kPD, lane), kb,
                           kk_acc);
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int i = ti * 16 + acc_row(e, lane), j = tj * 16 + acc_col(lane);
      const float decay =
          i >= j ? __expf(s_gc_tok[i >> 1] - s_gc_tok[j >> 1]) : 0.f;
      s_m[i][j] = i > j ? s_beta[i] * kk_acc[e] * decay : 0.f;
    }
  }

  // P_odd[32][64] = scale * tril_odd(Q_odd @ K^T * exp(gc_i - gc_j)).
  // 8 tiles total (2 row tiles x 4 col tiles), 1 tile per wave!
  const int tr = wave / 4, tj = wave % 4;
  f32x8 qk_acc = {};
  if ((2 * (tr * 16 + 15) + 1) >= (tj * 16)) {
#pragma unroll
    for (int d = 0; d < kD; d += 16) {
      const bf16x16 qa = load_frag_v2(s_q + tr * 16 * kPD + d, kPD, lane);
      const bf16x16 kb = load_frag_v2(s_k + tj * 16 * kPD + d, kPD, lane);
      qk_acc = wmma_bf16(qa, kb, qk_acc);
    }
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int r = tr * 16 + acc_row(e, lane), j = tj * 16 + acc_col(lane);
    const int i_step = 2 * r + 1;
    const float decay =
        i_step >= j ? __expf(s_gc_tok[r] - s_gc_tok[j >> 1]) : 0.f;
    p_out[p_base + r * kC + j] =
        to_bf16(i_step >= j ? scale * qk_acc[e] * decay : 0.f);
  }
  barrier();

  // X = (I + M)^-1 by 16x16 blocks, in fp32 (reuse s_k and s_m? Wait: s_q is
  // only 32 rows = 8.7 KB < 16.6 KB, so we must NOT put float[64][65] in s_q!
  // Put s_t in s_k + 0? No, use a dedicated float buffer after s_k or reuse
  // s_k (17,408 B >= 16,640 B) and a 16,640 B buffer! Wait: s_q is 8,704 B,
  // s_k is 17,408 B, s_m is 16,640 B. Total with float s_t[64][65] (16,640 B)
  // is 59,392 B <= 65,536 B! Exact fit!)
  float(*s_x)[kC + 1] = reinterpret_cast<float(*)[kC + 1]>(s_k);
  __shared__ float s_t[kC][kC + 1];
  static_assert(sizeof(float) * kC * (kC + 1) <= sizeof(uint16_t) * kC * kPD);
  for (int idx = tid; idx < kC * kC; idx += kThreads)
    s_x[idx / kC][idx % kC] = 0.f;
  barrier();
  if (tid < kC) {
    const int blk = tid / 16, c = tid % 16, o = blk * 16;
    float x[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      float acc = r == c ? 1.f : 0.f;
#pragma unroll
      for (int j = 0; j < r; ++j) acc -= s_m[o + r][o + j] * x[j];
      x[r] = r < c ? 0.f : acc;
      s_x[o + r][o + c] = x[r];
    }
  }
  barrier();
  for (int d = 1; d < kC / 16; ++d) {
    const int nblk = kC / 16 - d;
    for (int idx = tid; idx < nblk * 256; idx += kThreads) {
      const int j = idx / 256, i = j + d, r = (idx % 256) / 16, c = idx % 16;
      float acc = 0.f;
      for (int kk = j * 16; kk < i * 16; ++kk)
        acc += s_m[i * 16 + r][kk] * s_x[kk][j * 16 + c];
      s_t[i * 16 + r][j * 16 + c] = acc;
    }
    barrier();
    for (int idx = tid; idx < nblk * 256; idx += kThreads) {
      const int j = idx / 256, i = j + d, r = (idx % 256) / 16, c = idx % 16;
      float acc = 0.f;
#pragma unroll
      for (int kk = 0; kk < 16; ++kk)
        acc -= s_x[i * 16 + r][i * 16 + kk] * s_t[i * 16 + kk][j * 16 + c];
      s_x[i * 16 + r][j * 16 + c] = acc;
    }
    barrier();
  }
  for (int idx = tid; idx < kC * kC / 2; idx += kThreads) {
    const int i = idx / (kC / 2), j = (idx % (kC / 2)) * 2;
    *reinterpret_cast<uint32_t*>(a_out + a_base + i * kC + j) =
        pack_bf16x2(s_x[i][j], s_x[i][j + 1]);
  }
}

// ---------------------------------------------------------------- kernel 2

__device__ __forceinline__ bf16x16 load_frag_kt_scaled_u2(const uint16_t* s_k,
                                                          const float* f_tok,
                                                          int d0, int k0,
                                                          int lane) {
  bf16x16 frag;
  uint32_t* w = reinterpret_cast<uint32_t*>(&frag);
  const int d = d0 + lane % 16;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float ef = f_tok[(k0 + 2 * i) >> 1];
    const float lo = from_bf16(s_k[(k0 + 2 * i) * kPD + d]) * ef;
    const float hi = from_bf16(s_k[(k0 + 2 * i + 1) * kPD + d]) * ef;
    w[i] = pack_bf16x2(lo, hi);
  }
  return frag;
}

template <int BV, typename StateT, bool L2Norm>
__global__ __launch_bounds__(kThreads) void gdp_chunk_u2_scan_kernel(
    uint16_t* __restrict__ o, StateT* __restrict__ final_state,
    const StateT* __restrict__ init_state, const uint16_t* __restrict__ a_in,
    const uint16_t* __restrict__ p_in, const float* __restrict__ gc_in,
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const float* __restrict__ beta,
    const int32_t* __restrict__ cu, const int32_t* __restrict__ chunk_off,
    int hv, int hk, int64_t ldq_t, int64_t ldq_h, int64_t ldk_t, int64_t ldk_h,
    int64_t ldk_u, int64_t ldv_t, int64_t ldv_h, int64_t ldv_u, int64_t ldb_t,
    int64_t ldb_u, int64_t ldo_t, int64_t ldo_h, float scale) {
  constexpr int kNT = BV / 32;  // 2
  constexpr int kNS = BV / 16;  // 4
  constexpr int kPool1 = (kToks + BV) * kPD;         // 96 * 136 = 13,056
  constexpr int kPool2 = (kToks + kC + BV) * kPC;    // 160 * 72 = 11,520
  __shared__ __attribute__((aligned(16))) uint16_t s_k[kC * kPD];
  __shared__ __attribute__((aligned(16)))
  uint16_t s_pool[kPool1 > kPool2 ? kPool1 : kPool2];
  __shared__ __attribute__((aligned(16))) uint16_t s_yt[BV * kPC];
  __shared__ float s_gc_tok[kToks], s_beta[kC], s_egl_tok[kToks],
      s_eg_tok[kToks];
  constexpr int kLdsBytes =
      sizeof(uint16_t) * (kC * kPD + (kPool1 > kPool2 ? kPool1 : kPool2) +
                          BV * kPC) +
      4 * (3 * kToks + kC);
  static_assert(kLdsBytes <= 65536, "gdp_chunk_u2_scan_kernel exceeds 64 KiB");

  uint16_t* s_q = s_pool;                      // [32][kPD]
  uint16_t* s_st = s_pool + kToks * kPD;       // [BV][kPD]
  uint16_t* s_p = s_pool;                      // [32][kPC]
  uint16_t* s_a = s_pool + kToks * kPC;        // [64][kPC]
  uint16_t* s_vnt = s_pool + (kToks + kC) * kPC;  // [BV][kPC]

  const int vbase = blockIdx.x * BV, h = blockIdx.y, n = blockIdx.z;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int kh = h / (hv / hk);
  const int tt = wave / 2, tv0 = (wave % 2) * kNT;
  const int dt = wave;

  const size_t state_off = (size_t(n) * hv + h) * kV * kD;
  f32x8 s_acc[kNS];
#pragma unroll
  for (int j = 0; j < kNS; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int d = dt * 16 + acc_row(e, lane),
                vv = vbase + j * 16 + acc_col(lane);
      s_acc[j][e] = load_state1(init_state + state_off + vv * kD, d);
    }

  const int seq_t0 = cu[n], seq_len_tok = cu[n + 1] - seq_t0;
  const int nchunks = (seq_len_tok + kToks - 1) / kToks;

  typedef uint32_t u32x16 __attribute__((ext_vector_type(16)));
  typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
  typedef uint16_t u16x16 __attribute__((ext_vector_type(16)));
  u32x16 rk = {};
  u32x8 rq = {}, ra = {};
  uint4 rp = {};
  u16x16 rv = {};
  float rg = 0.f, rb = 0.f;

#define STRIX_PUT4(VEC, I, X)                                               \
  VEC[4 * (I)] = (X).x, VEC[4 * (I) + 1] = (X).y, VEC[4 * (I) + 2] = (X).z, \
  VEC[4 * (I) + 3] = (X).w
#define STRIX_GET4(VEC, I) \
  make_uint4(VEC[4 * (I)], VEC[4 * (I) + 1], VEC[4 * (I) + 2], VEC[4 * (I) + 3])
#define STRIX_PREFETCH_KQ(C)                                                   \
  do {                                                                         \
    const int pt0 = seq_t0 + (C) * kToks;                                      \
    const int prows_tok = min(kToks, seq_len_tok - (C) * kToks);               \
    const int prows_step = prows_tok * 2;                                      \
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {                            \
      const int ch = tid + i * kThreads;                                       \
      const int s = ch / (kD / 8), c8 = (ch % (kD / 8)) * 8;                   \
      uint4 xk = {};                                                           \
      if (s < prows_step) {                                                    \
        const int tok = s >> 1, u = s & 1;                                     \
        xk = *reinterpret_cast<const uint4*>(                                  \
            k + (pt0 + tok) * ldk_t + kh * ldk_h + u * ldk_u + c8);            \
      }                                                                        \
      STRIX_PUT4(rk, i, xk);                                                   \
    }                                                                          \
    _Pragma("unroll") for (int i = 0; i < 2; ++i) {                            \
      const int ch = tid + i * kThreads;                                       \
      const int r = ch / (kD / 8), c8 = (ch % (kD / 8)) * 8;                   \
      uint4 xq = {};                                                           \
      if (r < prows_tok)                                                       \
        xq = *reinterpret_cast<const uint4*>(q + (pt0 + r) * ldq_t +           \
                                             kh * ldq_h + c8);                 \
      STRIX_PUT4(rq, i, xq);                                                   \
    }                                                                          \
    if (tid < kToks)                                                           \
      rg = gc_in[(size_t(chunk_off[n] + (C)) * hv + h) * kToks + tid];         \
    if (tid < kC) {                                                            \
      const int tok = tid >> 1, u = tid & 1;                                   \
      rb = tok < prows_tok                                                     \
               ? beta[(pt0 + tok) * ldb_t + h * 2 + u * ldb_u]                 \
               : 0.f;                                                          \
    }                                                                          \
  } while (0)
#define STRIX_PREFETCH_PAV(C)                                                  \
  do {                                                                         \
    const int pt0 = seq_t0 + (C) * kToks;                                      \
    const int prows_tok = min(kToks, seq_len_tok - (C) * kToks);               \
    const int prows_step = prows_tok * 2;                                      \
    const size_t a_off = (size_t(chunk_off[n] + (C)) * hv + h) * kC * kC;      \
    const size_t p_off = (size_t(chunk_off[n] + (C)) * hv + h) * kToks * kC;   \
    _Pragma("unroll") for (int i = 0; i < 2; ++i) {                            \
      const int ch = tid + i * kThreads;                                       \
      const uint4 xa = *reinterpret_cast<const uint4*>(a_in + a_off + ch * 8); \
      STRIX_PUT4(ra, i, xa);                                                   \
    }                                                                          \
    rp = *reinterpret_cast<const uint4*>(p_in + p_off + tid * 8);              \
    _Pragma("unroll") for (int j = 0; j < kNT; ++j)                            \
      _Pragma("unroll") for (int e = 0; e < 8; ++e) {                          \
        const int s = tt * 16 + acc_row(e, lane);                              \
        const int tok = s >> 1, u = s & 1;                                     \
        rv[j * 8 + e] =                                                        \
            s < prows_step                                                     \
                ? v[(pt0 + tok) * ldv_t + h * ldv_h + u * ldv_u + vbase +      \
                    (tv0 + j) * 16 + acc_col(lane)]                            \
                : uint16_t(0);                                                 \
      }                                                                        \
  } while (0)

  if (nchunks > 0) {
    STRIX_PREFETCH_KQ(0);
    STRIX_PREFETCH_PAV(0);
  }
  for (int c = 0; c < nchunks; ++c) {
    const int t0_tok = seq_t0 + c * kToks;
    const int rows_tok = min(kToks, seq_len_tok - c * kToks);
    const bool more = c + 1 < nchunks;
    barrier();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int ch = tid + i * kThreads;
      const int r = ch / (kD / 8), c8 = (ch % (kD / 8)) * 8;
      *reinterpret_cast<uint4*>(s_k + r * kPD + c8) = STRIX_GET4(rk, i);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int ch = tid + i * kThreads;
      const int r = ch / (kD / 8), c8 = (ch % (kD / 8)) * 8;
      *reinterpret_cast<uint4*>(s_q + r * kPD + c8) = STRIX_GET4(rq, i);
    }
    if constexpr (L2Norm)
      l2norm_rows_u2_128(s_k, s_q, rows_tok, lane, wave);
    if (tid < kToks) {
      s_gc_tok[tid] = rg;
      s_eg_tok[tid] = __expf(rg);
    }
    if (tid < kC) s_beta[tid] = rb;
#pragma unroll
    for (int j = 0; j < kNS; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        s_st[(j * 16 + acc_col(lane)) * kPD + dt * 16 + acc_row(e, lane)] =
            to_bf16(s_acc[j][e]);
    barrier();
    if (tid < kToks) s_egl_tok[tid] = __expf(s_gc_tok[kToks - 1] - s_gc_tok[tid]);
    if (more) STRIX_PREFETCH_KQ(c + 1);

    // X = K @ S (all 8 waves), QS = Q_odd @ S (only waves 0..3 -> tt < 2!).
    f32x8 x_acc[kNT] = {}, qs_acc[kNT] = {};
#pragma unroll
    for (int d = 0; d < kD; d += 16) {
      const bf16x16 ka = load_frag_v2(s_k + tt * 16 * kPD + d, kPD, lane);
      bf16x16 qa;
      if (tt < 2) qa = load_frag_v2(s_q + tt * 16 * kPD + d, kPD, lane);
#pragma unroll
      for (int j = 0; j < kNT; ++j) {
        const bf16x16 sb =
            load_frag_v2(s_st + (tv0 + j) * 16 * kPD + d, kPD, lane);
        x_acc[j] = wmma_bf16(ka, sb, x_acc[j]);
        if (tt < 2) qs_acc[j] = wmma_bf16(qa, sb, qs_acc[j]);
      }
    }
#pragma unroll
    for (int j = 0; j < kNT; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = tt * 16 + acc_row(e, lane);
        const int vv = (tv0 + j) * 16 + acc_col(lane);
        const float bt = s_beta[t], eg = s_eg_tok[t >> 1];
        s_yt[vv * kPC + t] =
            to_bf16(bt * from_bf16(rv[j * 8 + e]) - bt * eg * x_acc[j][e]);
        if (tt < 2) {
          const int r = tt * 16 + acc_row(e, lane);
          qs_acc[j][e] *= scale * s_eg_tok[r];
        }
      }
    barrier();

#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int ch = tid + i * kThreads;
      const int r = ch / (kC / 8), c8 = (ch % (kC / 8)) * 8;
      *reinterpret_cast<uint4*>(s_a + r * kPC + c8) = STRIX_GET4(ra, i);
    }
    {
      const int r = tid / (kC / 8), c8 = (tid % (kC / 8)) * 8;
      *reinterpret_cast<uint4*>(s_p + r * kPC + c8) = rp;
    }
    barrier();
    if (more) STRIX_PREFETCH_PAV(c + 1);

    // Vn = A @ Y
    f32x8 vn_acc[kNT] = {};
#pragma unroll
    for (int jj = 0; jj < kC; jj += 16) {
      const bf16x16 aa = load_frag_v2(s_a + tt * 16 * kPC + jj, kPC, lane);
#pragma unroll
      for (int j = 0; j < kNT; ++j)
        vn_acc[j] = wmma_bf16(
            aa, load_frag_v2(s_yt + (tv0 + j) * 16 * kPC + jj, kPC, lane),
            vn_acc[j]);
    }
#pragma unroll
    for (int j = 0; j < kNT; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        s_vnt[((tv0 + j) * 16 + acc_col(lane)) * kPC + tt * 16 +
              acc_row(e, lane)] = to_bf16(vn_acc[j][e]);
    barrier();

    // O_odd = scale * exp(gc) * Q_odd @ S + P_odd @ Vn (waves 0..3 only!)
    if (tt < 2) {
#pragma unroll
      for (int jj = 0; jj < kC; jj += 16) {
        const bf16x16 pa = load_frag_v2(s_p + tt * 16 * kPC + jj, kPC, lane);
#pragma unroll
        for (int j = 0; j < kNT; ++j)
          qs_acc[j] = wmma_bf16(
              pa, load_frag_v2(s_vnt + (tv0 + j) * 16 * kPC + jj, kPC, lane),
              qs_acc[j]);
      }
#pragma unroll
      for (int j = 0; j < kNT; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = tt * 16 + acc_row(e, lane);
          if (r < rows_tok)
            o[(t0_tok + r) * ldo_t + h * ldo_h + vbase + (tv0 + j) * 16 +
              acc_col(lane)] = to_bf16(qs_acc[j][e]);
        }
    }

    // S = exp(gl) * S + K^T @ diag(exp(gl - gc)) @ Vn
    const float egl_chunk = __expf(s_gc_tok[kToks - 1]);
#pragma unroll
    for (int j = 0; j < kNS; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) s_acc[j][e] *= egl_chunk;
#pragma unroll
    for (int t = 0; t < kC; t += 16) {
      const bf16x16 kt = load_frag_kt_scaled_u2(s_k, s_egl_tok, dt * 16, t, lane);
#pragma unroll
      for (int j = 0; j < kNS; ++j)
        s_acc[j] = wmma_bf16(
            kt, load_frag_v2(s_vnt + j * 16 * kPC + t, kPC, lane), s_acc[j]);
    }
  }
#undef STRIX_PUT4
#undef STRIX_GET4
#undef STRIX_PREFETCH_KQ
#undef STRIX_PREFETCH_PAV

  if (final_state) {
#pragma unroll
    for (int j = 0; j < kNS; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int d = dt * 16 + acc_row(e, lane),
                  vv = vbase + j * 16 + acc_col(lane);
        store_state1(final_state + state_off + vv * kD, d, s_acc[j][e]);
      }
  }
}

}  // namespace

void gdp_chunk_fwd_u2_k128_v64_c64_bf16(
    torch::Tensor& o, torch::Tensor& final_state, torch::Tensor& a,
    torch::Tensor& p, torch::Tensor& gc, const torch::Tensor& q,
    const torch::Tensor& k, const torch::Tensor& v, const torch::Tensor& g,
    const torch::Tensor& beta, const torch::Tensor& initial_state,
    const torch::Tensor& cu_seqlens, const torch::Tensor& chunk_offsets,
    int64_t max_chunks, double scale, bool l2norm) {
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kD && q.stride(2) == 1 &&
                  q.scalar_type() == at::kBFloat16 && q.stride(0) % 8 == 0 &&
                  q.stride(1) % 8 == 0,
              "gdp_chunk_u2: q must be 16B-aligned bf16 [T, Hk, 128]");
  TORCH_CHECK(k.dim() == 4 && k.size(0) == q.size(0) &&
                  k.size(1) == q.size(1) && k.size(2) == 2 && k.size(3) == kD &&
                  k.stride(3) == 1 && k.scalar_type() == at::kBFloat16 &&
                  k.stride(0) % 8 == 0 && k.stride(1) % 8 == 0 &&
                  k.stride(2) % 8 == 0,
              "gdp_chunk_u2: k must be 16B-aligned bf16 [T, Hk, 2, 128]");
  TORCH_CHECK(v.dim() == 4 && v.size(0) == q.size(0) && v.size(2) == 2 &&
                  v.size(3) == kV && v.stride(3) == 1 &&
                  v.scalar_type() == at::kBFloat16 && v.stride(0) % 8 == 0 &&
                  v.stride(1) % 8 == 0 && v.stride(2) % 8 == 0,
              "gdp_chunk_u2: v must be 16B-aligned bf16 [T, Hv, 2, 64]");
  TORCH_CHECK(o.dim() == 3 && o.size(0) == q.size(0) &&
                  o.size(1) == v.size(1) && o.size(2) == kV &&
                  o.stride(2) == 1 && o.scalar_type() == at::kBFloat16 &&
                  o.stride(0) % 8 == 0 && o.stride(1) % 8 == 0,
              "gdp_chunk_u2: o must be 16B-aligned bf16 [T, Hv, 64]");
  const int64_t hk = q.size(1), hv = v.size(1), nseq = cu_seqlens.numel() - 1;
  TORCH_CHECK(hv % hk == 0, "gdp_chunk_u2: Hv must be divisible by Hk");
  TORCH_CHECK(g.scalar_type() == at::kFloat && g.dim() == 2 &&
                  g.size(0) == q.size(0) && g.size(1) == hv && g.stride(1) == 1,
              "gdp_chunk_u2: g must be fp32 [T, Hv]");
  TORCH_CHECK(beta.scalar_type() == at::kFloat && beta.dim() == 3 &&
                  beta.size(0) == q.size(0) && beta.size(1) == hv &&
                  beta.size(2) == 2 && beta.stride(2) == 1 &&
                  beta.stride(1) == 2,
              "gdp_chunk_u2: beta must be fp32 [T, Hv, 2] with contiguous head/update");
  const auto state_dtype = initial_state.scalar_type();
  TORCH_CHECK(state_dtype == at::kFloat || state_dtype == at::kBFloat16,
              "gdp_chunk_u2: state must be fp32 or bf16");
  for (const torch::Tensor* t :
       {&initial_state, static_cast<const torch::Tensor*>(&final_state)})
    TORCH_CHECK(t->scalar_type() == state_dtype && t->is_contiguous() &&
                    t->dim() == 4 && t->size(0) == nseq && t->size(1) == hv &&
                    t->size(2) == kV && t->size(3) == kD,
                "gdp_chunk_u2: states must be contiguous [N, Hv, 64, 128]");
  TORCH_CHECK(cu_seqlens.scalar_type() == at::kInt &&
                  chunk_offsets.scalar_type() == at::kInt &&
                  chunk_offsets.numel() == nseq + 1,
              "gdp_chunk_u2: cu_seqlens/chunk_offsets must be int32 [N + 1]");
  if (max_chunks == 0) {
    final_state.copy_(initial_state);
    return;
  }
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && a.is_contiguous() &&
                  a.numel() >= max_chunks * hv * kC * kC,
              "gdp_chunk_u2: a workspace too small");
  TORCH_CHECK(p.scalar_type() == at::kBFloat16 && p.is_contiguous() &&
                  p.numel() >= max_chunks * hv * kToks * kC,
              "gdp_chunk_u2: p workspace too small");
  TORCH_CHECK(gc.scalar_type() == at::kFloat && gc.is_contiguous() &&
                  gc.numel() >= max_chunks * hv * kToks,
              "gdp_chunk_u2: gc workspace too small");

  auto stream = at::hip::getCurrentHIPStream();
  const auto* qp = reinterpret_cast<const uint16_t*>(q.data_ptr());
  const auto* kp = reinterpret_cast<const uint16_t*>(k.data_ptr());
#define STRIX_GDP_U2_LAUNCH(L2, StateT)                                        \
  do {                                                                         \
    gdp_chunk_u2_prep_kernel<L2><<<dim3(hv, max_chunks), kThreads, 0, stream>>>(\
        reinterpret_cast<uint16_t*>(a.data_ptr()),                             \
        reinterpret_cast<uint16_t*>(p.data_ptr()), gc.data_ptr<float>(), qp,   \
        kp, g.data_ptr<float>(), beta.data_ptr<float>(),                       \
        cu_seqlens.data_ptr<int32_t>(), chunk_offsets.data_ptr<int32_t>(),     \
        nseq, hv, hk, q.stride(0), q.stride(1), k.stride(0), k.stride(1),      \
        k.stride(2), g.stride(0), beta.stride(0), beta.stride(2),              \
        static_cast<float>(scale));                                            \
    gdp_chunk_u2_scan_kernel<kBV, StateT, L2>                                  \
        <<<dim3(kV / kBV, hv, nseq), kThreads, 0, stream>>>(                   \
            reinterpret_cast<uint16_t*>(o.data_ptr()),                         \
            reinterpret_cast<StateT*>(final_state.data_ptr()),                 \
            reinterpret_cast<const StateT*>(initial_state.data_ptr()),         \
            reinterpret_cast<const uint16_t*>(a.data_ptr()),                   \
            reinterpret_cast<const uint16_t*>(p.data_ptr()),                   \
            gc.data_ptr<float>(), qp, kp,                                      \
            reinterpret_cast<const uint16_t*>(v.data_ptr()),                   \
            beta.data_ptr<float>(), cu_seqlens.data_ptr<int32_t>(),            \
            chunk_offsets.data_ptr<int32_t>(), hv, hk, q.stride(0),            \
            q.stride(1), k.stride(0), k.stride(1), k.stride(2), v.stride(0),   \
            v.stride(1), v.stride(2), beta.stride(0), beta.stride(2),          \
            o.stride(0), o.stride(1), static_cast<float>(scale));              \
  } while (0)
  if (state_dtype == at::kFloat) {
    if (l2norm)
      STRIX_GDP_U2_LAUNCH(true, float);
    else
      STRIX_GDP_U2_LAUNCH(false, float);
  } else {
    if (l2norm)
      STRIX_GDP_U2_LAUNCH(true, uint16_t);
    else
      STRIX_GDP_U2_LAUNCH(false, uint16_t);
  }
#undef STRIX_GDP_U2_LAUNCH
}

}  // namespace strix
