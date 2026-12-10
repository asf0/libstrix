// SPDX-License-Identifier: GPL-3.0-only
// Inkling 2 attention-prologue Q/R per-head L2 clipping and sheared relative
// logits (`_qr_rel_kernel` / `qr_clip_rel_tokens` in
// vllm/models/inkling2/amd/ops/sconv.py and ops/norm.py) on gfx1151
// (RDNA3.5, wave32).
//
// For each token t in [0, T):
//   1. Q clipping (per head h in [0, HQ), channel d in [0, D)):
//        x = fp32(q[t, h, d]) * fp32(q_scale[h, d])
//        sum_sq = sum_d (x * x)
//        norm = sum_sq > 0 ? sum_sq * rsqrt(sum_sq) : 0
//        y = x * min(div_rn(clip_threshold, norm + clip_eps), 1.0)
//        if tau: y = fp32(bf16(y)) * tau[t]
//        q_out[t, h, d] = bf16(y)
//   2. R clipping (per head h in [0, HQ), channel k in [0, D_REL)):
//        same formula with r, r_scale, rel_threshold, clip_eps, tau -> r_clip
//   3. If r_only:
//        rel_out[t, h, k] = bf16(r_clip[t, h, k])
//      Else (sheared relative logits, E_PAD = E + 256, W = E + 512):
//        seq      = seq_idx[t]
//        q_start  = cu_seqlens_q[seq]
//        q_len    = cu_seqlens_q[seq + 1] - q_start
//        q_idx    = t - q_start
//        pos      = seq_lens[seq] - q_len + q_idx
//        tile_end = min((floor_div(q_idx, 128) + 1) * 128, q_len)
//        diag     = clamp(pos + E_PAD - cdiv(pos - q_idx + tile_end, 128) * 128,
//                         E + 1, E_PAD - 1)
//        diag8    = diag & ~7
//        shift    = diag - diag8
//        table    = rel_proj[shift, :, (E_PAD - diag8) + col]
//        rel_out[t, h, col] = bf16(sum_k r_clip[t, h, k] * table[k, col]
//                                  + fp32(table[D_REL, col]))
//
// Architecture on gfx1151:
//   - `#pragma clang fp contract(off)` + explicit __fmul_rn/__fadd_rn/__fdiv_rn
//     match Triton's `enable_fp_fusion=False` roundings.
//   - `r_only`: single zero-LDS, zero-barrier kernel; 8 heads per block with
//     16-byte uint4 accesses and wave-subgroup reductions (group_sum<2..32>).
//   - Sheared logits: hardware 16x16x16 bf16 WMMA (`wmma_bf16`) matches
//     Triton's `tl.dot` on gfx1151. `rel_proj` rows are transposed in LDS as
//     packed k-pairs (`uint32_t s_P[8][kBlockN]`) via `v_perm_b32` with zero
//     bank conflicts; WMMA outputs pack adjacent columns via DPP shuffle into
//     padded LDS (`s_out_u32[32][kBlockN/2 + 8]`) for 16-byte coalesced stores.
//   - Decode / verify (`T <= 64`): split-N grid (`BLOCK_N = 64` for `T <= 16`,
//     `128` for `17 <= T <= 64`) fans out across CUs.
//   - Prefill (`T > 64`): one 4-wave workgroup per token clips Q once, clips R
//     once (holding A fragments in registers for D_REL = 16), and streams all
//     E_PAD columns in 128-column chunks with 2 barriers per chunk.
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <torch/all.h>

#include <climits>
#include <cmath>
#include <cstdint>

#include "../strix_common.h"

#pragma clang fp contract(off)

namespace strix {
namespace {

constexpr int kShiftPad = 512;
constexpr int kRelPad = 256;
constexpr int kNV = 8;  // bf16 elements per 16-byte uint4 access
constexpr int kMaxDRel = 64;

__device__ __forceinline__ uint4 ld16(const uint16_t* p) {
  return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ void st16(uint16_t* p, uint4 v) {
  *reinterpret_cast<uint4*>(p) = v;
}

__device__ __forceinline__ float rbf16(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xffff0000u);
}

__device__ __forceinline__ void bf16x8_to_f32(uint4 v, float (&f)[kNV]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = bf16_lo(w[i]);
    f[2 * i + 1] = bf16_hi(w[i]);
  }
}

__device__ __forceinline__ uint4 f32_to_bf16x8(const float (&f)[kNV]) {
  return make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                    pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
}

__device__ __forceinline__ void load_f32x8(const float* p, float (&v)[kNV]) {
  const float4 lo = *reinterpret_cast<const float4*>(p);
  const float4 hi = *reinterpret_cast<const float4*>(p + 4);
  v[0] = lo.x;
  v[1] = lo.y;
  v[2] = lo.z;
  v[3] = lo.w;
  v[4] = hi.x;
  v[5] = hi.y;
  v[6] = hi.z;
  v[7] = hi.w;
}

__device__ __forceinline__ void load_scale8(const void* scale_base,
                                            bool scale_f32, int64_t elem_off,
                                            float (&sv)[kNV]) {
  if (scale_f32) {
    load_f32x8(reinterpret_cast<const float*>(scale_base) + elem_off, sv);
  } else {
    bf16x8_to_f32(
        ld16(reinterpret_cast<const uint16_t*>(scale_base) + elem_off), sv);
  }
}

__device__ __forceinline__ int64_t floor_div_128(int64_t x) {
  return x >= 0 ? (x >> 7) : -((-x + 127) >> 7);
}

__device__ __forceinline__ int64_t cdiv_128(int64_t x) {
  return floor_div_128(x + 127);
}

__device__ __forceinline__ int64_t i64_min(int64_t a, int64_t b) {
  return a < b ? a : b;
}

__device__ __forceinline__ int64_t i64_max(int64_t a, int64_t b) {
  return a > b ? a : b;
}

__device__ __forceinline__ const uint16_t* compute_rel_table(
    const uint16_t* __restrict__ rel_proj, const int32_t* __restrict__ seq_idx,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seq_lens, int64_t t, int D_REL, int E) {
  const int64_t E_PAD = int64_t(E) + kRelPad;
  const int64_t W = int64_t(E) + kShiftPad;
  const int32_t seq = seq_idx[t];
  const int64_t q_start = cu_seqlens_q[seq];
  const int64_t q_len = static_cast<int64_t>(cu_seqlens_q[seq + 1]) - q_start;
  const int64_t q_idx = t - q_start;
  const int64_t pos = static_cast<int64_t>(seq_lens[seq]) - q_len + q_idx;
  const int64_t tile_end = i64_min((floor_div_128(q_idx) + 1) * 128, q_len);
  int64_t diag = pos + E_PAD - cdiv_128(pos - q_idx + tile_end) * 128;
  diag = i64_max(int64_t(E) + 1, i64_min(diag, E_PAD - 1));
  const int64_t diag8 = diag & ~int64_t(7);
  const int64_t shift = diag - diag8;
  return rel_proj + shift * int64_t(D_REL + 1) * W + (E_PAD - diag8);
}

// Single-pass L2 clip for a head spanning kLanes consecutive lanes (D = 8 * kLanes).
template <int kLanes, bool kHasTau>
__device__ __forceinline__ uint4 clip_vec8(const uint16_t* __restrict__ x_ptr,
                                           const void* __restrict__ scale_base,
                                           bool scale_f32, int64_t scale_off,
                                           float threshold, float eps,
                                           float tau_val) {
  float xv[kNV], sv[kNV];
  bf16x8_to_f32(ld16(x_ptr), xv);
  load_scale8(scale_base, scale_f32, scale_off, sv);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < kNV; ++i) {
    xv[i] = __fmul_rn(xv[i], sv[i]);
    ss = __fadd_rn(ss, __fmul_rn(xv[i], xv[i]));
  }
  ss = group_sum<kLanes>(ss);
  const float norm = (ss > 0.f) ? __fmul_rn(ss, rsqrtf(ss)) : 0.f;
  const float f = fminf(__fdiv_rn(threshold, __fadd_rn(norm, eps)), 1.f);
  float yv[kNV];
#pragma unroll
  for (int i = 0; i < kNV; ++i) {
    float y = __fmul_rn(xv[i], f);
    if constexpr (kHasTau) {
      y = __fmul_rn(rbf16(y), tau_val);
    }
    yv[i] = y;
  }
  return f32_to_bf16x8(yv);
}

template <int kLanes, bool kHasTau>
__device__ __forceinline__ void clip_heads_fixed(
    const uint16_t* __restrict__ x_row, const void* __restrict__ scale,
    bool scale_f32, uint16_t* __restrict__ out_base, int64_t out_stride_h,
    int h_start, int h_end, float threshold, float eps, float tau_val, int tid,
    int nthreads) {
  constexpr int kD = kLanes * kNV;
  const int heads_per_step = nthreads / kLanes;
  const int h_off = tid / kLanes;
  const int d = (tid % kLanes) * kNV;
  for (int h = h_start + h_off; h < h_end; h += heads_per_step) {
    const int64_t off = int64_t(h) * kD + d;
    const uint4 y = clip_vec8<kLanes, kHasTau>(x_row + off, scale, scale_f32,
                                               off, threshold, eps, tau_val);
    st16(out_base + int64_t(h - h_start) * out_stride_h + d, y);
  }
}

// Clip heads [h_start, h_end) of a single token (x_row points to token t).
template <bool kHasTau>
__device__ __forceinline__ void clip_heads_token(
    const uint16_t* __restrict__ x_row, const void* __restrict__ scale,
    bool scale_f32, uint16_t* __restrict__ out_base, int64_t out_stride_h,
    int D, int h_start, int h_end, float threshold, float eps, float tau_val,
    int tid, int nthreads) {
  if (D == 128) {
    clip_heads_fixed<16, kHasTau>(x_row, scale, scale_f32, out_base,
                                  out_stride_h, h_start, h_end, threshold, eps,
                                  tau_val, tid, nthreads);
  } else if (D == 16) {
    clip_heads_fixed<2, kHasTau>(x_row, scale, scale_f32, out_base,
                                 out_stride_h, h_start, h_end, threshold, eps,
                                 tau_val, tid, nthreads);
  } else if (D == 64) {
    clip_heads_fixed<8, kHasTau>(x_row, scale, scale_f32, out_base,
                                 out_stride_h, h_start, h_end, threshold, eps,
                                 tau_val, tid, nthreads);
  } else if (D == 256) {
    clip_heads_fixed<32, kHasTau>(x_row, scale, scale_f32, out_base,
                                  out_stride_h, h_start, h_end, threshold, eps,
                                  tau_val, tid, nthreads);
  } else if (D == 32) {
    clip_heads_fixed<4, kHasTau>(x_row, scale, scale_f32, out_base,
                                 out_stride_h, h_start, h_end, threshold, eps,
                                 tau_val, tid, nthreads);
  } else {
    // General D % 8 == 0: 1 wave per head, two passes over D.
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = nthreads >> 5;
    for (int h = h_start + warp; h < h_end; h += nwarps) {
      float ss = 0.f;
      for (int d = lane * kNV; d < D; d += kWave * kNV) {
        const int64_t off = int64_t(h) * D + d;
        float xv[kNV], sv[kNV];
        bf16x8_to_f32(ld16(x_row + off), xv);
        load_scale8(scale, scale_f32, off, sv);
#pragma unroll
        for (int i = 0; i < kNV; ++i) {
          const float v = __fmul_rn(xv[i], sv[i]);
          ss = __fadd_rn(ss, __fmul_rn(v, v));
        }
      }
      ss = group_sum<kWave>(ss);
      const float norm = (ss > 0.f) ? __fmul_rn(ss, rsqrtf(ss)) : 0.f;
      const float f = fminf(__fdiv_rn(threshold, __fadd_rn(norm, eps)), 1.f);
      for (int d = lane * kNV; d < D; d += kWave * kNV) {
        const int64_t off = int64_t(h) * D + d;
        float xv[kNV], sv[kNV], yv[kNV];
        bf16x8_to_f32(ld16(x_row + off), xv);
        load_scale8(scale, scale_f32, off, sv);
#pragma unroll
        for (int i = 0; i < kNV; ++i) {
          float y = __fmul_rn(__fmul_rn(xv[i], sv[i]), f);
          if constexpr (kHasTau) {
            y = __fmul_rn(rbf16(y), tau_val);
          }
          yv[i] = y;
        }
        st16(out_base + int64_t(h - h_start) * out_stride_h + d,
             f32_to_bf16x8(yv));
      }
    }
  }
}

// ---- WMMA LDS helpers for sheared relative logits ---------------------------

// Cooperatively load P[k0..k0+15, n0..n0+kBlockN-1] from RelProj into
// s_P[8][kBlockN] as packed pairs (P[k0+2p, n], P[k0+2p+1, n]).
template <int kBlockN>
__device__ __forceinline__ void load_proj_tile(
    const uint16_t* __restrict__ table, int64_t W, int k0, int n0, int E_PAD,
    int tid, uint32_t (&s_P)[8][kBlockN]) {
  constexpr int kNVecs = kBlockN / kNV;
  const int p = tid / kNVecs;
  const int n_vec = tid % kNVecs;
  const int col = n0 + n_vec * kNV;
  uint4 lo4, hi4;
  if (col < E_PAD) {
    const uint4 v0 = ld16(table + int64_t(k0 + 2 * p) * W + col);
    const uint4 v1 = ld16(table + int64_t(k0 + 2 * p + 1) * W + col);
    lo4.x = __builtin_amdgcn_perm(v1.x, v0.x, 0x05040100u);
    lo4.y = __builtin_amdgcn_perm(v1.x, v0.x, 0x07060302u);
    lo4.z = __builtin_amdgcn_perm(v1.y, v0.y, 0x05040100u);
    lo4.w = __builtin_amdgcn_perm(v1.y, v0.y, 0x07060302u);
    hi4.x = __builtin_amdgcn_perm(v1.z, v0.z, 0x05040100u);
    hi4.y = __builtin_amdgcn_perm(v1.z, v0.z, 0x07060302u);
    hi4.z = __builtin_amdgcn_perm(v1.w, v0.w, 0x05040100u);
    hi4.w = __builtin_amdgcn_perm(v1.w, v0.w, 0x07060302u);
  } else {
    lo4 = make_uint4(0, 0, 0, 0);
    hi4 = make_uint4(0, 0, 0, 0);
  }
  *reinterpret_cast<uint4*>(&s_P[p][n_vec * kNV]) = lo4;
  *reinterpret_cast<uint4*>(&s_P[p][n_vec * kNV + 4]) = hi4;
}

template <int kBlockN>
__device__ __forceinline__ void load_pad_tile(
    const uint16_t* __restrict__ table, int64_t W, int D_REL, int n0, int E_PAD,
    int tid, uint16_t (&s_pad)[kBlockN]) {
  constexpr int kNVecs = kBlockN / kNV;
  if (tid < kNVecs) {
    const int col = n0 + tid * kNV;
    const uint4 pv = (col < E_PAD) ? ld16(table + int64_t(D_REL) * W + col)
                                   : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&s_pad[tid * kNV]) = pv;
  }
}

template <int kBlockN>
__device__ __forceinline__ bf16x16 load_b_from_sp(
    const uint32_t (&s_P)[8][kBlockN], int col) {
  bf16x16 b;
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const uint32_t w = s_P[p][col];
    b[2 * p] = static_cast<short>(w & 0xffffu);
    b[2 * p + 1] = static_cast<short>(w >> 16);
  }
  return b;
}

// Add pad, round fp32 -> bf16, pack adjacent columns via DPP shuffle, and write
// conflict-free uint32_t pairs into s_out_u32[m_off + row][col_pair].
template <int kOutStrideU32>
__device__ __forceinline__ void stage_wmma_tile(
    f32x8 d, float pad_val, int m_off, int col_base, int lane,
    uint32_t (&s_out_u32)[32][kOutStrideU32]) {
  const int col_pair = (col_base + acc_col(lane)) >> 1;
  const bool is_even = (lane & 1) == 0;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float val = __fadd_rn(d[e], pad_val);
    const uint32_t my_hi = round_bf16_hi(val);
    const uint32_t peer_hi =
        static_cast<uint32_t>(xor_shuffle_b32(static_cast<int>(my_hi), 1));
    if (is_even) {
      s_out_u32[m_off + acc_row(e, lane)][col_pair] =
          __builtin_amdgcn_perm(peer_hi, my_hi, 0x07060302u);
    }
  }
}

template <int kBlockN, int kOutStrideU32>
__device__ __forceinline__ void flush_out_tile(
    const uint32_t (&s_out_u32)[32][kOutStrideU32],
    uint16_t* __restrict__ rel_out, int64_t t, int HQ, int h_abs_base,
    int sub_h, int n0, int E_PAD, int tid) {
  constexpr int kNVecs = kBlockN / kNV;
  const int col_vec = tid % kNVecs;
  const int r_start = tid / kNVecs;
  const int col = n0 + col_vec * kNV;
  if (col < E_PAD) {
    for (int r = r_start; r < sub_h; r += 8) {
      const uint4 v =
          *reinterpret_cast<const uint4*>(&s_out_u32[r][col_vec * 4]);
      st16(rel_out + (t * HQ + h_abs_base + r) * int64_t(E_PAD) + col, v);
    }
  }
}

// Clip R heads [h_base, h_base + strip_h) into s_R and zero padding rows up to
// a multiple of 16 so WMMA A fragments are always clean.
template <int kThreads, bool kHasTau>
__device__ __forceinline__ void clip_r_to_lds_d16(
    const uint16_t* __restrict__ r_row, const void* __restrict__ r_scale,
    bool r_scale_f32, int h_base, int strip_h, float rel_threshold, float eps,
    float tau_val, int tid, uint16_t (&s_R)[64][16]) {
  const int r_pad_h = (strip_h + 15) & ~15;
  const int sub = tid & 1;
  const int d = sub * kNV;
  for (int lh = tid >> 1; lh < r_pad_h; lh += kThreads / 2) {
    if (lh < strip_h) {
      const int64_t off = int64_t(h_base + lh) * 16 + d;
      const uint4 y = clip_vec8<2, kHasTau>(
          r_row + off, r_scale, r_scale_f32, off, rel_threshold, eps, tau_val);
      st16(&s_R[lh][d], y);
    } else {
      st16(&s_R[lh][d], make_uint4(0, 0, 0, 0));
    }
  }
}

template <int kThreads, bool kHasTau>
__device__ __forceinline__ void clip_r_to_lds_gen(
    const uint16_t* __restrict__ r_row, const void* __restrict__ r_scale,
    bool r_scale_f32, int D_REL, int h_base, int strip_h, float rel_threshold,
    float eps, float tau_val, int tid, uint16_t (&s_R)[32][kMaxDRel]) {
  // 8 lanes per head (8 * 8 = 64 >= D_REL); handles D_REL in {16, 32, 48, 64}.
  const int r_pad_h = (strip_h + 15) & ~15;
  const int lane8 = tid & 7;
  const int d = lane8 * kNV;
  for (int lh = tid >> 3; lh < r_pad_h; lh += kThreads / 8) {
    if (lh < strip_h) {
      float xv[kNV], sv[kNV];
      float ss = 0.f;
      if (d < D_REL) {
        const int64_t off = int64_t(h_base + lh) * D_REL + d;
        bf16x8_to_f32(ld16(r_row + off), xv);
        load_scale8(r_scale, r_scale_f32, off, sv);
#pragma unroll
        for (int i = 0; i < kNV; ++i) {
          xv[i] = __fmul_rn(xv[i], sv[i]);
          ss = __fadd_rn(ss, __fmul_rn(xv[i], xv[i]));
        }
      }
      ss = group_sum<8>(ss);
      if (d < D_REL) {
        const float norm = (ss > 0.f) ? __fmul_rn(ss, rsqrtf(ss)) : 0.f;
        const float f =
            fminf(__fdiv_rn(rel_threshold, __fadd_rn(norm, eps)), 1.f);
        float yv[kNV];
#pragma unroll
        for (int i = 0; i < kNV; ++i) {
          float y = __fmul_rn(xv[i], f);
          if constexpr (kHasTau) {
            y = __fmul_rn(rbf16(y), tau_val);
          }
          yv[i] = y;
        }
        st16(&s_R[lh][d], f32_to_bf16x8(yv));
      }
    } else if (d < D_REL) {
      st16(&s_R[lh][d], make_uint4(0, 0, 0, 0));
    }
  }
}

// Compute and store one kBlockN-column chunk for D_REL == 16.
template <int kWarps>
__device__ __forceinline__ void run_chunk_d16(
    const uint16_t* __restrict__ table, int64_t W,
    uint16_t* __restrict__ rel_out, int64_t t, int HQ, int h_base, int strip_h,
    int n0, int E_PAD, int tid, int warp, int lane, bf16x16 a_pre0,
    bf16x16 a_pre1, const uint16_t (&s_R)[64][16],
    uint32_t (&s_P)[8][kWarps * 32], uint16_t (&s_pad)[kWarps * 32],
    uint32_t (&s_out_u32)[32][kWarps * 16 + 8]) {
  constexpr int kBlockN = kWarps * 32;
  constexpr int kOutStrideU32 = kWarps * 16 + 8;

  load_proj_tile<kBlockN>(table, W, 0, n0, E_PAD, tid, s_P);
  load_pad_tile<kBlockN>(table, W, 16, n0, E_PAD, tid, s_pad);
  barrier();

  const int w_n = warp * 32;
  const int col0 = w_n + acc_col(lane);
  const int col1 = w_n + 16 + acc_col(lane);
  const bf16x16 b0 = load_b_from_sp<kBlockN>(s_P, col0);
  const bf16x16 b1 = load_b_from_sp<kBlockN>(s_P, col1);
  const float pad0 = __uint_as_float(uint32_t(s_pad[col0]) << 16);
  const float pad1 = __uint_as_float(uint32_t(s_pad[col1]) << 16);

  for (int m_sub = 0; m_sub < strip_h; m_sub += 32) {
    const int sub_h = min(32, strip_h - m_sub);
    const bf16x16 a0 =
        (m_sub == 0) ? a_pre0 : load_frag_bf16(&s_R[m_sub][0], 16, lane);
    const f32x8 d0_m0 = wmma_bf16(a0, b0, f32x8{});
    const f32x8 d1_m0 = wmma_bf16(a0, b1, f32x8{});
    stage_wmma_tile<kOutStrideU32>(d0_m0, pad0, 0, w_n, lane, s_out_u32);
    stage_wmma_tile<kOutStrideU32>(d1_m0, pad1, 0, w_n + 16, lane, s_out_u32);
    if (sub_h > 16) {
      const bf16x16 a1 =
          (m_sub == 0) ? a_pre1 : load_frag_bf16(&s_R[m_sub + 16][0], 16, lane);
      const f32x8 d0_m1 = wmma_bf16(a1, b0, f32x8{});
      const f32x8 d1_m1 = wmma_bf16(a1, b1, f32x8{});
      stage_wmma_tile<kOutStrideU32>(d0_m1, pad0, 16, w_n, lane, s_out_u32);
      stage_wmma_tile<kOutStrideU32>(d1_m1, pad1, 16, w_n + 16, lane,
                                     s_out_u32);
    }
    barrier();
    flush_out_tile<kBlockN, kOutStrideU32>(s_out_u32, rel_out, t, HQ,
                                           h_base + m_sub, sub_h, n0, E_PAD,
                                           tid);
    if (m_sub + 32 < strip_h) barrier();
  }
}

// Compute and store one kBlockN-column chunk for general D_REL in {16,32,48,64}.
template <int kWarps>
__device__ __forceinline__ void run_chunk_gen(
    const uint16_t* __restrict__ table, int64_t W,
    uint16_t* __restrict__ rel_out, int64_t t, int HQ, int D_REL, int h_base,
    int strip_h, int n0, int E_PAD, int tid, int warp, int lane,
    const uint16_t (&s_R)[32][kMaxDRel], uint32_t (&s_P)[8][kWarps * 32],
    uint16_t (&s_pad)[kWarps * 32],
    uint32_t (&s_out_u32)[32][kWarps * 16 + 8]) {
  constexpr int kBlockN = kWarps * 32;
  constexpr int kOutStrideU32 = kWarps * 16 + 8;

  load_pad_tile<kBlockN>(table, W, D_REL, n0, E_PAD, tid, s_pad);

  const int w_n = warp * 32;
  const int col0 = w_n + acc_col(lane);
  const int col1 = w_n + 16 + acc_col(lane);

  f32x8 d0_m0{}, d1_m0{}, d0_m1{}, d1_m1{};
  for (int k0 = 0; k0 < D_REL; k0 += 16) {
    load_proj_tile<kBlockN>(table, W, k0, n0, E_PAD, tid, s_P);
    barrier();
    const bf16x16 b0 = load_b_from_sp<kBlockN>(s_P, col0);
    const bf16x16 b1 = load_b_from_sp<kBlockN>(s_P, col1);
    const bf16x16 a0 = load_frag_bf16(&s_R[0][k0], kMaxDRel, lane);
    d0_m0 = wmma_bf16(a0, b0, d0_m0);
    d1_m0 = wmma_bf16(a0, b1, d1_m0);
    if (strip_h > 16) {
      const bf16x16 a1 = load_frag_bf16(&s_R[16][k0], kMaxDRel, lane);
      d0_m1 = wmma_bf16(a1, b0, d0_m1);
      d1_m1 = wmma_bf16(a1, b1, d1_m1);
    }
    if (k0 + 16 < D_REL) barrier();
  }

  const float pad0 = __uint_as_float(uint32_t(s_pad[col0]) << 16);
  const float pad1 = __uint_as_float(uint32_t(s_pad[col1]) << 16);
  stage_wmma_tile<kOutStrideU32>(d0_m0, pad0, 0, w_n, lane, s_out_u32);
  stage_wmma_tile<kOutStrideU32>(d1_m0, pad1, 0, w_n + 16, lane, s_out_u32);
  if (strip_h > 16) {
    stage_wmma_tile<kOutStrideU32>(d0_m1, pad0, 16, w_n, lane, s_out_u32);
    stage_wmma_tile<kOutStrideU32>(d1_m1, pad1, 16, w_n + 16, lane, s_out_u32);
  }
  barrier();
  flush_out_tile<kBlockN, kOutStrideU32>(s_out_u32, rel_out, t, HQ, h_base,
                                         strip_h, n0, E_PAD, tid);
}

// ---- Kernel 1: r_only == true (Q clip + R clip, zero LDS, zero barriers) ----
template <bool kHasTau>
__global__ __launch_bounds__(128) void qr_clip_only_kernel(
    uint16_t* __restrict__ q_out, uint16_t* __restrict__ rel_out,
    const uint16_t* __restrict__ q, int64_t stride_q,
    const uint16_t* __restrict__ r, int64_t stride_r,
    const void* __restrict__ q_scale, bool q_scale_f32,
    const void* __restrict__ r_scale, bool r_scale_f32,
    const float* __restrict__ tau, int64_t T, int HQ, int D, int D_REL,
    int h_blocks, bool grid_2d, float clip_threshold, float rel_threshold,
    float clip_eps) {
  const int64_t t = grid_2d ? static_cast<int64_t>(blockIdx.x)
                            : static_cast<int64_t>(blockIdx.x) / h_blocks;
  const int h_blk = grid_2d ? static_cast<int>(blockIdx.y)
                            : static_cast<int>(blockIdx.x % h_blocks);
  if (t >= T) return;

  const int h_start = h_blk * 8;
  const int h_end = min(h_start + 8, HQ);
  if (h_start >= h_end) return;

  const int tid = static_cast<int>(threadIdx.x);
  const float tau_val = kHasTau ? tau[t] : 1.0f;

  clip_heads_token<kHasTau>(q + t * stride_q, q_scale, q_scale_f32,
                            q_out + (t * HQ + h_start) * int64_t(D), D, D,
                            h_start, h_end, clip_threshold, clip_eps, tau_val,
                            tid, 128);
  clip_heads_token<kHasTau>(r + t * stride_r, r_scale, r_scale_f32,
                            rel_out + (t * HQ + h_start) * int64_t(D_REL),
                            D_REL, D_REL, h_start, h_end, rel_threshold,
                            clip_eps, tau_val, tid, 128);
}

// ---- Kernel 2: Prefill fused (T > 64, 1 block per token, 4 waves, BN=128) ----
template <int kDRel, bool kHasTau>
__global__ __launch_bounds__(128) void qr_rel_fused_kernel(
    uint16_t* __restrict__ q_out, uint16_t* __restrict__ rel_out,
    const uint16_t* __restrict__ q, int64_t stride_q,
    const uint16_t* __restrict__ r, int64_t stride_r,
    const void* __restrict__ q_scale, bool q_scale_f32,
    const void* __restrict__ r_scale, bool r_scale_f32,
    const float* __restrict__ tau, const uint16_t* __restrict__ rel_proj,
    const int32_t* __restrict__ seq_idx,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seq_lens, int64_t T, int HQ, int D, int D_REL,
    int E, float clip_threshold, float rel_threshold, float clip_eps) {
  constexpr int kWarps = 4;
  constexpr int kThreads = kWarps * kWave;
  constexpr int kBlockN = kWarps * 32;
  constexpr int kOutStrideU32 = kWarps * 16 + 8;

  const int64_t t = static_cast<int64_t>(blockIdx.x);
  if (t >= T) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float tau_val = kHasTau ? tau[t] : 1.0f;

  // 1. Clip Q for all heads of token t.
  clip_heads_token<kHasTau>(q + t * stride_q, q_scale, q_scale_f32,
                            q_out + t * int64_t(HQ) * D, D, D, 0, HQ,
                            clip_threshold, clip_eps, tau_val, tid, kThreads);

  // 2. Locate shifted RelProj table slice for token t.
  const int E_PAD = E + kRelPad;
  const int64_t W = int64_t(E) + kShiftPad;
  const uint16_t* table =
      compute_rel_table(rel_proj, seq_idx, cu_seqlens_q, seq_lens, t, D_REL, E);

  alignas(16) __shared__ uint32_t s_P[8][kBlockN];
  alignas(16) __shared__ uint16_t s_pad[kBlockN];
  alignas(16) __shared__ uint32_t s_out_u32[32][kOutStrideU32];

  if constexpr (kDRel == 16) {
    alignas(16) __shared__ uint16_t s_R[64][16];
    for (int h_base = 0; h_base < HQ; h_base += 64) {
      const int strip_h = min(64, HQ - h_base);
      clip_r_to_lds_d16<kThreads, kHasTau>(r + t * stride_r, r_scale,
                                           r_scale_f32, h_base, strip_h,
                                           rel_threshold, clip_eps, tau_val,
                                           tid, s_R);
      barrier();
      const bf16x16 a_pre0 = load_frag_bf16(&s_R[0][0], 16, lane);
      bf16x16 a_pre1{};
      if (strip_h > 16) a_pre1 = load_frag_bf16(&s_R[16][0], 16, lane);

      for (int n0 = 0; n0 < E_PAD; n0 += kBlockN) {
        run_chunk_d16<kWarps>(table, W, rel_out, t, HQ, h_base, strip_h, n0,
                              E_PAD, tid, warp, lane, a_pre0, a_pre1, s_R, s_P,
                              s_pad, s_out_u32);
      }
      if (h_base + 64 < HQ) barrier();
    }
  } else {
    alignas(16) __shared__ uint16_t s_R[32][kMaxDRel];
    for (int h_base = 0; h_base < HQ; h_base += 32) {
      const int strip_h = min(32, HQ - h_base);
      clip_r_to_lds_gen<kThreads, kHasTau>(r + t * stride_r, r_scale,
                                           r_scale_f32, D_REL, h_base, strip_h,
                                           rel_threshold, clip_eps, tau_val,
                                           tid, s_R);
      barrier();
      for (int n0 = 0; n0 < E_PAD; n0 += kBlockN) {
        run_chunk_gen<kWarps>(table, W, rel_out, t, HQ, D_REL, h_base, strip_h,
                              n0, E_PAD, tid, warp, lane, s_R, s_P, s_pad,
                              s_out_u32);
      }
      if (h_base + 32 < HQ) barrier();
    }
  }
}

// ---- Kernel 3: Decode / verify split-N (T <= 64, BN = 64 or 128) ------------
template <int kWarps, int kDRel, bool kHasTau>
__global__ __launch_bounds__(kWarps * kWave) void qr_rel_split_kernel(
    uint16_t* __restrict__ q_out, uint16_t* __restrict__ rel_out,
    const uint16_t* __restrict__ q, int64_t stride_q,
    const uint16_t* __restrict__ r, int64_t stride_r,
    const void* __restrict__ q_scale, bool q_scale_f32,
    const void* __restrict__ r_scale, bool r_scale_f32,
    const float* __restrict__ tau, const uint16_t* __restrict__ rel_proj,
    const int32_t* __restrict__ seq_idx,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seq_lens, int64_t T, int HQ, int D, int D_REL,
    int E, float clip_threshold, float rel_threshold, float clip_eps) {
  constexpr int kThreads = kWarps * kWave;
  constexpr int kBlockN = kWarps * 32;
  constexpr int kOutStrideU32 = kWarps * 16 + 8;

  const int64_t t = static_cast<int64_t>(blockIdx.y);
  if (t >= T) return;

  const int tid = static_cast<int>(threadIdx.x);
  const float tau_val = kHasTau ? tau[t] : 1.0f;

  // blockIdx.x == 0 clips Q; blockIdx.x >= 1 computes one kBlockN column chunk.
  if (blockIdx.x == 0) {
    clip_heads_token<kHasTau>(q + t * stride_q, q_scale, q_scale_f32,
                              q_out + t * int64_t(HQ) * D, D, D, 0, HQ,
                              clip_threshold, clip_eps, tau_val, tid, kThreads);
    return;
  }

  const int n0 = static_cast<int>(blockIdx.x - 1) * kBlockN;
  const int E_PAD = E + kRelPad;
  if (n0 >= E_PAD) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t W = int64_t(E) + kShiftPad;
  const uint16_t* table =
      compute_rel_table(rel_proj, seq_idx, cu_seqlens_q, seq_lens, t, D_REL, E);

  alignas(16) __shared__ uint32_t s_P[8][kBlockN];
  alignas(16) __shared__ uint16_t s_pad[kBlockN];
  alignas(16) __shared__ uint32_t s_out_u32[32][kOutStrideU32];

  if constexpr (kDRel == 16) {
    alignas(16) __shared__ uint16_t s_R[64][16];
    for (int h_base = 0; h_base < HQ; h_base += 64) {
      const int strip_h = min(64, HQ - h_base);
      clip_r_to_lds_d16<kThreads, kHasTau>(r + t * stride_r, r_scale,
                                           r_scale_f32, h_base, strip_h,
                                           rel_threshold, clip_eps, tau_val,
                                           tid, s_R);
      barrier();
      const bf16x16 a_pre0 = load_frag_bf16(&s_R[0][0], 16, lane);
      bf16x16 a_pre1{};
      if (strip_h > 16) a_pre1 = load_frag_bf16(&s_R[16][0], 16, lane);

      run_chunk_d16<kWarps>(table, W, rel_out, t, HQ, h_base, strip_h, n0,
                            E_PAD, tid, warp, lane, a_pre0, a_pre1, s_R, s_P,
                            s_pad, s_out_u32);
      if (h_base + 64 < HQ) barrier();
    }
  } else {
    alignas(16) __shared__ uint16_t s_R[32][kMaxDRel];
    for (int h_base = 0; h_base < HQ; h_base += 32) {
      const int strip_h = min(32, HQ - h_base);
      clip_r_to_lds_gen<kThreads, kHasTau>(r + t * stride_r, r_scale,
                                           r_scale_f32, D_REL, h_base, strip_h,
                                           rel_threshold, clip_eps, tau_val,
                                           tid, s_R);
      barrier();
      run_chunk_gen<kWarps>(table, W, rel_out, t, HQ, D_REL, h_base, strip_h,
                            n0, E_PAD, tid, warp, lane, s_R, s_P, s_pad,
                            s_out_u32);
      if (h_base + 32 < HQ) barrier();
    }
  }
}

template <int kDRel, bool kHasTau>
void launch_rel_impl(uint16_t* q_out_p, uint16_t* rel_out_p,
                     const uint16_t* q_p, int64_t stride_q, const uint16_t* r_p,
                     int64_t stride_r, const void* q_scale_p, bool q_scale_f32,
                     const void* r_scale_p, bool r_scale_f32,
                     const float* tau_p, const uint16_t* rel_proj_p,
                     const int32_t* seq_idx_p, const int32_t* cu_seqlens_q_p,
                     const int32_t* seq_lens_p, int64_t T, int HQ, int D,
                     int D_REL, int E, float clip_threshold,
                     float rel_threshold, float clip_eps, hipStream_t stream) {
  const int E_PAD = E + kRelPad;
  if (T <= 16) {
    constexpr int kWarps = 2;
    constexpr int kBlockN = kWarps * 32;
    const dim3 grid(1 + (E_PAD + kBlockN - 1) / kBlockN,
                    static_cast<uint32_t>(T));
    hipLaunchKernelGGL((qr_rel_split_kernel<kWarps, kDRel, kHasTau>), grid,
                       dim3(kWarps * kWave), 0, stream, q_out_p, rel_out_p, q_p,
                       stride_q, r_p, stride_r, q_scale_p, q_scale_f32,
                       r_scale_p, r_scale_f32, tau_p, rel_proj_p, seq_idx_p,
                       cu_seqlens_q_p, seq_lens_p, T, HQ, D, D_REL, E,
                       clip_threshold, rel_threshold, clip_eps);
  } else if (T <= 64) {
    constexpr int kWarps = 4;
    constexpr int kBlockN = kWarps * 32;
    const dim3 grid(1 + (E_PAD + kBlockN - 1) / kBlockN,
                    static_cast<uint32_t>(T));
    hipLaunchKernelGGL((qr_rel_split_kernel<kWarps, kDRel, kHasTau>), grid,
                       dim3(kWarps * kWave), 0, stream, q_out_p, rel_out_p, q_p,
                       stride_q, r_p, stride_r, q_scale_p, q_scale_f32,
                       r_scale_p, r_scale_f32, tau_p, rel_proj_p, seq_idx_p,
                       cu_seqlens_q_p, seq_lens_p, T, HQ, D, D_REL, E,
                       clip_threshold, rel_threshold, clip_eps);
  } else {
    const dim3 grid(static_cast<uint32_t>(T));
    hipLaunchKernelGGL((qr_rel_fused_kernel<kDRel, kHasTau>), grid, dim3(128),
                       0, stream, q_out_p, rel_out_p, q_p, stride_q, r_p,
                       stride_r, q_scale_p, q_scale_f32, r_scale_p, r_scale_f32,
                       tau_p, rel_proj_p, seq_idx_p, cu_seqlens_q_p, seq_lens_p,
                       T, HQ, D, D_REL, E, clip_threshold, rel_threshold,
                       clip_eps);
  }
}

}  // namespace

void inkling2_qr_rel_bf16(torch::Tensor& q_out, torch::Tensor& rel_out,
                          const torch::Tensor& q, const torch::Tensor& r,
                          const torch::Tensor& q_scale,
                          const torch::Tensor& r_scale,
                          const std::optional<torch::Tensor>& tau,
                          const std::optional<torch::Tensor>& rel_proj,
                          const std::optional<torch::Tensor>& seq_idx,
                          const std::optional<torch::Tensor>& cu_seqlens_q,
                          const std::optional<torch::Tensor>& seq_lens,
                          double clip_threshold, double rel_threshold,
                          double clip_eps, bool r_only) {
  TORCH_CHECK(q.is_cuda(), "inkling2_qr_rel_bf16: q must be on GPU");
  TORCH_CHECK(q.dim() == 3 && q.scalar_type() == at::kBFloat16 &&
                  q.stride(2) == 1,
              "inkling2_qr_rel_bf16: q must be bf16 [T, HQ, D] with "
              "stride(2)==1");
  const int64_t T = q.size(0);
  const int64_t HQ64 = q.size(1);
  const int64_t D64 = q.size(2);
  TORCH_CHECK(HQ64 >= 1 && HQ64 <= INT_MAX,
              "inkling2_qr_rel_bf16: HQ must be positive");
  TORCH_CHECK(D64 >= kNV && D64 <= INT_MAX && D64 % kNV == 0,
              "inkling2_qr_rel_bf16: D must be a positive multiple of 8");
  TORCH_CHECK(HQ64 == 1 || q.stride(1) == D64,
              "inkling2_qr_rel_bf16: q.stride(1) must equal D");
  TORCH_CHECK(T <= 1 || q.stride(0) % kNV == 0,
              "inkling2_qr_rel_bf16: q.stride(0) must be a multiple of 8");

  TORCH_CHECK(r.device() == q.device() && r.dim() == 3 &&
                  r.scalar_type() == at::kBFloat16 && r.size(0) == T &&
                  r.size(1) == HQ64 && r.stride(2) == 1,
              "inkling2_qr_rel_bf16: r must be bf16 [T, HQ, D_REL] with "
              "stride(2)==1");
  const int64_t DRel64 = r.size(2);
  TORCH_CHECK(DRel64 >= 16 && DRel64 <= kMaxDRel && DRel64 % 16 == 0,
              "inkling2_qr_rel_bf16: D_REL must be a multiple of 16 in 16..",
              kMaxDRel);
  TORCH_CHECK(HQ64 == 1 || r.stride(1) == DRel64,
              "inkling2_qr_rel_bf16: r.stride(1) must equal D_REL");
  TORCH_CHECK(T <= 1 || r.stride(0) % kNV == 0,
              "inkling2_qr_rel_bf16: r.stride(0) must be a multiple of 8");

  TORCH_CHECK(q_scale.device() == q.device() && q_scale.dim() == 2 &&
                  q_scale.size(0) == HQ64 && q_scale.size(1) == D64 &&
                  q_scale.is_contiguous() &&
                  (q_scale.scalar_type() == at::kBFloat16 ||
                   q_scale.scalar_type() == at::kFloat) &&
                  reinterpret_cast<uintptr_t>(q_scale.data_ptr()) % 16 == 0,
              "inkling2_qr_rel_bf16: q_scale must be contiguous 16B-aligned "
              "bf16/fp32 [HQ, D]");
  TORCH_CHECK(r_scale.device() == q.device() && r_scale.dim() == 2 &&
                  r_scale.size(0) == HQ64 && r_scale.size(1) == DRel64 &&
                  r_scale.is_contiguous() &&
                  (r_scale.scalar_type() == at::kBFloat16 ||
                   r_scale.scalar_type() == at::kFloat) &&
                  reinterpret_cast<uintptr_t>(r_scale.data_ptr()) % 16 == 0,
              "inkling2_qr_rel_bf16: r_scale must be contiguous 16B-aligned "
              "bf16/fp32 [HQ, D_REL]");

  TORCH_CHECK(q_out.device() == q.device() && q_out.dim() == 3 &&
                  q_out.scalar_type() == at::kBFloat16 && q_out.size(0) == T &&
                  q_out.size(1) == HQ64 && q_out.size(2) == D64 &&
                  q_out.is_contiguous(),
              "inkling2_qr_rel_bf16: q_out must be contiguous bf16 [T, HQ, D]");

  const bool has_tau = tau.has_value();
  const float* tau_p = nullptr;
  if (has_tau) {
    const auto& tv = *tau;
    TORCH_CHECK(tv.device() == q.device() && tv.dim() == 1 &&
                    tv.scalar_type() == at::kFloat && tv.is_contiguous() &&
                    tv.size(0) >= T,
                "inkling2_qr_rel_bf16: tau must be contiguous fp32 [>= T]");
    if (T > 0) tau_p = tv.data_ptr<float>();
  }

  int E = 0;
  const uint16_t* rel_proj_p = nullptr;
  const int32_t* seq_idx_p = nullptr;
  const int32_t* cu_seqlens_q_p = nullptr;
  const int32_t* seq_lens_p = nullptr;
  if (r_only) {
    TORCH_CHECK(
        rel_out.device() == q.device() && rel_out.dim() == 3 &&
            rel_out.scalar_type() == at::kBFloat16 && rel_out.size(0) >= T &&
            rel_out.size(1) == HQ64 && rel_out.size(2) == DRel64 &&
            rel_out.is_contiguous(),
        "inkling2_qr_rel_bf16: r_only rel_out must be contiguous bf16 "
        "[>= T, HQ, D_REL]");
  } else {
    TORCH_CHECK(rel_proj.has_value() && seq_idx.has_value() &&
                    cu_seqlens_q.has_value() && seq_lens.has_value(),
                "inkling2_qr_rel_bf16: rel_proj, seq_idx, cu_seqlens_q, and "
                "seq_lens are required when r_only=False");
    const auto& rp = *rel_proj;
    const auto& si = *seq_idx;
    const auto& cu = *cu_seqlens_q;
    const auto& sl = *seq_lens;
    TORCH_CHECK(rp.device() == q.device() && rp.dim() == 3 &&
                    rp.scalar_type() == at::kBFloat16 && rp.is_contiguous() &&
                    rp.size(0) == 8 && rp.size(1) == DRel64 + 1 &&
                    rp.size(2) > kShiftPad,
                "inkling2_qr_rel_bf16: rel_proj must be contiguous bf16 "
                "[8, D_REL + 1, E + 512]");
    const int64_t E64 = rp.size(2) - kShiftPad;
    TORCH_CHECK(E64 >= kNV && E64 <= INT_MAX - kShiftPad && E64 % kNV == 0,
                "inkling2_qr_rel_bf16: E must be a positive multiple of 8");
    E = static_cast<int>(E64);
    TORCH_CHECK(
        rel_out.device() == q.device() && rel_out.dim() == 3 &&
            rel_out.scalar_type() == at::kBFloat16 && rel_out.size(0) >= T &&
            rel_out.size(1) == HQ64 && rel_out.size(2) == E64 + kRelPad &&
            rel_out.is_contiguous(),
        "inkling2_qr_rel_bf16: rel_out must be contiguous bf16 "
        "[>= T, HQ, E + 256]");
    TORCH_CHECK(si.device() == q.device() && si.dim() == 1 &&
                    si.scalar_type() == at::kInt && si.is_contiguous() &&
                    si.size(0) >= T,
                "inkling2_qr_rel_bf16: seq_idx must be contiguous int32 "
                "[>= T]");
    TORCH_CHECK(cu.device() == q.device() && cu.dim() == 1 &&
                    cu.scalar_type() == at::kInt && cu.is_contiguous() &&
                    (T == 0 || cu.size(0) >= 2),
                "inkling2_qr_rel_bf16: cu_seqlens_q must be contiguous int32");
    TORCH_CHECK(sl.device() == q.device() && sl.dim() == 1 &&
                    sl.scalar_type() == at::kInt && sl.is_contiguous() &&
                    (T == 0 || sl.size(0) >= 1),
                "inkling2_qr_rel_bf16: seq_lens must be contiguous int32");
    if (T > 0) {
      TORCH_CHECK(reinterpret_cast<uintptr_t>(rp.data_ptr()) % 16 == 0,
                  "inkling2_qr_rel_bf16: rel_proj must be 16-byte aligned");
      rel_proj_p = reinterpret_cast<const uint16_t*>(rp.data_ptr());
      seq_idx_p = si.data_ptr<int32_t>();
      cu_seqlens_q_p = cu.data_ptr<int32_t>();
      seq_lens_p = sl.data_ptr<int32_t>();
    }
  }

  if (T == 0) return;

  TORCH_CHECK(T <= INT_MAX, "inkling2_qr_rel_bf16: T exceeds grid limit");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(r.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(q_out.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(rel_out.data_ptr()) % 16 == 0,
              "inkling2_qr_rel_bf16: q, r, q_out, and rel_out must be "
              "16-byte aligned");

  const c10::DeviceGuard device_guard(q.device());
  const hipStream_t stream = at::hip::getCurrentHIPStream();

  auto* q_out_p = reinterpret_cast<uint16_t*>(q_out.data_ptr());
  auto* rel_out_p = reinterpret_cast<uint16_t*>(rel_out.data_ptr());
  const auto* q_p = reinterpret_cast<const uint16_t*>(q.data_ptr());
  const auto* r_p = reinterpret_cast<const uint16_t*>(r.data_ptr());
  const void* q_scale_p = q_scale.data_ptr();
  const void* r_scale_p = r_scale.data_ptr();
  const bool q_scale_f32 = q_scale.scalar_type() == at::kFloat;
  const bool r_scale_f32 = r_scale.scalar_type() == at::kFloat;
  const int64_t stride_q = q.stride(0);
  const int64_t stride_r = r.stride(0);
  const int HQ = static_cast<int>(HQ64);
  const int D = static_cast<int>(D64);
  const int D_REL = static_cast<int>(DRel64);
  const float clip_f = static_cast<float>(clip_threshold);
  const float rel_f = static_cast<float>(rel_threshold);
  const float eps_f = static_cast<float>(clip_eps);

  if (r_only) {
    const int h_blocks = (HQ + 7) / 8;
    const bool grid_2d = int64_t(T) * h_blocks > INT_MAX;
    const dim3 grid = grid_2d ? dim3(static_cast<uint32_t>(T),
                                     static_cast<uint32_t>(h_blocks))
                              : dim3(static_cast<uint32_t>(T * h_blocks));
    if (has_tau) {
      hipLaunchKernelGGL((qr_clip_only_kernel<true>), grid, dim3(128), 0,
                         stream, q_out_p, rel_out_p, q_p, stride_q, r_p,
                         stride_r, q_scale_p, q_scale_f32, r_scale_p,
                         r_scale_f32, tau_p, T, HQ, D, D_REL, h_blocks, grid_2d,
                         clip_f, rel_f, eps_f);
    } else {
      hipLaunchKernelGGL((qr_clip_only_kernel<false>), grid, dim3(128), 0,
                         stream, q_out_p, rel_out_p, q_p, stride_q, r_p,
                         stride_r, q_scale_p, q_scale_f32, r_scale_p,
                         r_scale_f32, tau_p, T, HQ, D, D_REL, h_blocks, grid_2d,
                         clip_f, rel_f, eps_f);
    }
    return;
  }

  if (D_REL == 16) {
    if (has_tau) {
      launch_rel_impl<16, true>(q_out_p, rel_out_p, q_p, stride_q, r_p,
                                stride_r, q_scale_p, q_scale_f32, r_scale_p,
                                r_scale_f32, tau_p, rel_proj_p, seq_idx_p,
                                cu_seqlens_q_p, seq_lens_p, T, HQ, D, D_REL, E,
                                clip_f, rel_f, eps_f, stream);
    } else {
      launch_rel_impl<16, false>(q_out_p, rel_out_p, q_p, stride_q, r_p,
                                 stride_r, q_scale_p, q_scale_f32, r_scale_p,
                                 r_scale_f32, tau_p, rel_proj_p, seq_idx_p,
                                 cu_seqlens_q_p, seq_lens_p, T, HQ, D, D_REL, E,
                                 clip_f, rel_f, eps_f, stream);
    }
  } else {
    if (has_tau) {
      launch_rel_impl<0, true>(q_out_p, rel_out_p, q_p, stride_q, r_p, stride_r,
                               q_scale_p, q_scale_f32, r_scale_p, r_scale_f32,
                               tau_p, rel_proj_p, seq_idx_p, cu_seqlens_q_p,
                               seq_lens_p, T, HQ, D, D_REL, E, clip_f, rel_f,
                               eps_f, stream);
    } else {
      launch_rel_impl<0, false>(q_out_p, rel_out_p, q_p, stride_q, r_p,
                                stride_r, q_scale_p, q_scale_f32, r_scale_p,
                                r_scale_f32, tau_p, rel_proj_p, seq_idx_p,
                                cu_seqlens_q_p, seq_lens_p, T, HQ, D, D_REL, E,
                                clip_f, rel_f, eps_f, stream);
    }
  }
}

}  // namespace strix
