// SPDX-License-Identifier: GPL-3.0-only
// Paged attention for R query rows per sequence on an int8_per_token_head
// cache: decode (R = 1) and speculative verify (R = 2..8, causal, the rows
// the last R positions). The R x G (row, query head) pairs of one KV head are
// the WMMA columns (NT tiles of 16), so a block reads its keys once for all
// of them. One block owns one (sequence, KV head, key segment); its waves
// form CG column groups of W = D / DW waves, the W waves of a group splitting
// head_dim (DW each). Per BN-key step:
//
//   1. every wave loads its dim slice of the step's K rows straight into fp16
//      WMMA fragments (int8 widened exactly, the per-key scale applied to the
//      score) and writes its partial S^T = K Q^T for its group's tiles to LDS;
//   barrier
//   2. group 0 stages V^T (its waves' dim slices, fp16) into LDS; the owner
//      wave of each column tile sums the W partials in a fixed order, runs the
//      online softmax (fp32, log2 units) and writes P^T (fp16, times the V
//      scale and 2^10) and the rescale factors;
//   barrier
//   3. every wave: O^T += V^T P^T for its dims and its group's tiles,
//      rescaled only in a step where a column's running max moved.
//
// The next step's K (and, group 0, V and scales) are in flight across the
// math. A column's arithmetic does not depend on R, NT or CG. Split-KV: the
// segment length comes from the sequence's own keys (at most num_splits
// segments, at least split_keys keys each when split_keys > 0), so a graph
// captured at one grid serves every context; unused segments write an empty
// partial, which attn_split_reduce skips. Same design as mla_decode_bf16.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <type_traits>

#include "../strix_common.h"
#include "attn_split_reduce.h"

namespace strix {
namespace {

typedef uint32_t u32x2 __attribute__((ext_vector_type(2), aligned(4)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4), aligned(4)));

template <int D, int G, int NT, int CG, int BN, int DW, bool V4 = false>
__global__ __launch_bounds__(CG * (D / DW) * kWave) void attn_rows_q8_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ q,
    const int8_t* __restrict__ k8, const int8_t* __restrict__ v8,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    const int32_t* __restrict__ cu_q, const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ block_table, int64_t bt_stride, int block_size,
    int64_t sq_t, int64_t sq_h, int64_t so_t, int64_t so_h, int64_t sk_b,
    int64_t sk_s, int64_t sk_h, int64_t sv_b, int64_t sv_s, int64_t sv_h,
    int64_t ss_b, int64_t ss_s, int64_t ss_h,
    int64_t svm_b, int64_t svm_s, int64_t svm_h, float scale_log2, int win_left,
    int nseg, int split_keys, float* __restrict__ o_part, float* __restrict__ ml_part) {
  constexpr int W = D / DW, NF = DW / 16, NS = BN / 16, PV = BN + 8;
  constexpr int NTG = NT / CG;  // tiles per group
  static_assert(NT % CG == 0 && NTG <= W && DW % 16 == 0 && BN % 16 == 0);
  static_assert(!V4 || (D % 64 == 0 && 64 % DW == 0));
  __shared__ __attribute__((aligned(16))) uint16_t s_vt[D * PV];
  __shared__ __attribute__((aligned(16))) float s_x[W][NT][NS][kWave][8];
  __shared__ __attribute__((aligned(16))) uint16_t s_p[NT][NS][kWave][16];
  __shared__ float s_alpha[NT][16], s_l[NT][16];
  __shared__ int s_rescale[NT];
  __shared__ float s_ks[BN], s_vs[V4 ? 1 : BN];

  const int n = blockIdx.x, kvh = blockIdx.y, seg = blockIdx.z;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int grp = wave / W, wi = wave % W;
  const int lo = lane % 16, hi = lane / 16;
  const int t0 = cu_q[n], q_len = cu_q[n + 1] - t0;
  if (q_len <= 0) return;  // a padded sequence: no tokens
  const int kv_len = seq_lens[n], pos0 = kv_len - q_len;
  const int ncol = q_len * G;
  const int k_lo = win_left >= 0 ? max(0, pos0 - win_left) : 0;
  const int keys = kv_len - k_lo;
  const int nused = split_keys > 0 ? max(1, min(nseg, keys / split_keys)) : nseg;
  // The tile this wave owns (softmax), or -1.
  const int own_t = wi < NTG ? grp * NTG + wi : -1;
  if (seg >= nused) {
    if (nseg > 1 && own_t >= 0 && hi == 0) {
      const int c = own_t * 16 + lo;
      if (c < ncol) {
        const int64_t r = (int64_t(t0 + c / G) * (gridDim.y * G) + kvh * G + c % G) * nseg + seg;
        ml_part[2 * r] = -INFINITY;
        ml_part[2 * r + 1] = 0.f;
      }
    }
    return;
  }
  const int seg_len = ((keys + nused - 1) / nused + BN - 1) / BN * BN;
  const int k_begin = k_lo + seg * seg_len;
  const int k_end = min(kv_len, k_begin + seg_len);
  const int32_t* bt = block_table + int64_t(n) * bt_stride;
  uint16_t* vt = s_vt + wi * DW * PV;

  bf16x16 qf[NTG][NF];
#pragma unroll
  for (int u = 0; u < NTG; ++u) {
    const int c = min((grp * NTG + u) * 16 + lo, ncol - 1), row = c / G, h = kvh * G + c % G;
    const uint16_t* qrow = q + int64_t(t0 + row) * sq_t + h * sq_h + wi * DW;
#pragma unroll
    for (int f = 0; f < NF; ++f) {
      qf[u][f] = load_frag_bf16(qrow + f * 16, 0, 0);
#pragma unroll
      for (int i = 0; i < 16; ++i)
        qf[u][f][i] = static_cast<short>(
            f16_bits(__uint_as_float(uint32_t(uint16_t(qf[u][f][i])) << 16)));
    }
  }
  // The owned tile's column: its query position (causality, window).
  const int own_c = own_t >= 0 ? min(own_t * 16 + lo, ncol - 1) : 0;
  const int own_pos = pos0 + own_c / G;
  f32x8 o_acc[NTG][NF];
#pragma unroll
  for (int u = 0; u < NTG; ++u)
#pragma unroll
    for (int f = 0; f < NF; ++f) o_acc[u][f] = f32x8{};
  float m_run = -INFINITY, l_run = 0.f;  // owners only
  constexpr float kPScale = 1024.f, kPInv = 1.f / kPScale;
  const uint32_t p_sel = hi ? 0x01000504u : 0x05040100u;
  const bool stager = grp == 0;  // group 0 loads and stages V and the scales
  const uint8_t* v4_h =
      V4 ? (reinterpret_cast<const uint8_t*>(v8) + kvh * sv_h + wi * (DW / 2)) : nullptr;
  const uint32_t* vmeta_h =
      V4 ? (reinterpret_cast<const uint32_t*>(vsc) + kvh * svm_h + (wi * DW) / 64) : nullptr;

  using raw_v_t = std::conditional_t<V4, uint32_t, u32x2>;
  u32x4 rk[NS * NF];
  raw_v_t rv[2][NS * NF];
  float rks[NS], rvs[V4 ? 1 : NS];
  uint32_t rvm[2][V4 ? NS : 1];
  constexpr int kSpan = BN > 16 ? 3 : 2;
  const bool hoisted = BN <= (kSpan - 1) * block_size;
  auto slot_of = [&](int k0, int key, int& blk, int& slot, const int (&blks)[kSpan], int r0) {
    if (hoisted) {
      blk = blks[0], slot = r0 + key;
#pragma unroll
      for (int s = 1; s < kSpan; ++s) {
        if (slot >= block_size) blk = blks[s], slot -= block_size;
      }
    } else {
      blk = bt[(k0 + key) / block_size], slot = (k0 + key) % block_size;
    }
  };
  // K (all waves) and, for the stagers, V and the scales of step k0 into
  // buffer vb.
  // The cache blocks of step k0, loaded one step ahead of its K/V loads: a
  // block-table load followed by its use makes every wave wait for all of
  // its loads in flight (vmcnt counts in order).
  auto load_blks = [&](int k0, int (&blks)[kSpan]) {
    if (k0 >= k_end) return;
    const int b0 = k0 / block_size, r0 = k0 - b0 * block_size;
    const int r_end = r0 + min(BN, k_end - k0);
#pragma unroll
    for (int j = 0; j < kSpan; ++j) blks[j] = bt[r_end > j * block_size ? b0 + j : b0];
  };
  int blks_next[kSpan];
#pragma unroll
  for (int j = 0; j < kSpan; ++j) blks_next[j] = 0;
  auto fetch = [&](int k0, int vb) {
    const int b0 = k0 / block_size, r0 = k0 - b0 * block_size;
    int blks[kSpan];
#pragma unroll
    for (int j = 0; j < kSpan; ++j) blks[j] = blks_next[j];
#pragma unroll
    for (int j = 0; j < NS; ++j) {
      const int key = 16 * j + lo;
#pragma unroll
      for (int f = 0; f < NF; ++f) {
        rk[j * NF + f] = u32x4{};
        if (vb == 0) rv[0][j * NF + f] = raw_v_t{};
        else rv[1][j * NF + f] = raw_v_t{};
      }
      rks[j] = 1.f;
      if constexpr (V4) {
        if (vb == 0) rvm[0][j] = 0u;
        else rvm[1][j] = 0u;
      } else {
        rvs[j] = 1.f;
      }
      if (k0 + key >= k_end) continue;
      int blk, slot;
      slot_of(k0, key, blk, slot, blks, r0);
      const int8_t* pk = k8 + blk * sk_b + slot * sk_s + kvh * sk_h + wi * DW;
#pragma unroll
      for (int f = 0; f < NF; ++f) rk[j * NF + f] = *reinterpret_cast<const u32x4*>(pk + f * 16);
      if (stager) {
        if constexpr (V4) {
          const uint8_t* pv = v4_h + blk * sv_b + slot * sv_s;
#pragma unroll
          for (int f = 0; f < NF; ++f) {
            const uint32_t x = *reinterpret_cast<const uint32_t*>(pv + (hi + 2 * f) * 4);
            if (vb == 0) rv[0][j * NF + f] = x;
            else rv[1][j * NF + f] = x;
          }
          const uint32_t vm = vmeta_h[blk * svm_b + slot * svm_s];
          if (vb == 0) rvm[0][j] = vm;
          else rvm[1][j] = vm;
          if (wi == 0) {
            const int64_t ca = blk * ss_b + slot * ss_s + kvh * ss_h;
            rks[j] = ksc[ca];
          }
        } else {
          const int8_t* pv = v8 + blk * sv_b + slot * sv_s + kvh * sv_h + wi * DW;
#pragma unroll
          for (int f = 0; f < NF; ++f) {
            const u32x2 x = *reinterpret_cast<const u32x2*>(pv + (hi + 2 * f) * 8);
            if (vb == 0) rv[0][j * NF + f] = x;
            else rv[1][j * NF + f] = x;
          }
          if (wi == 0) {
            const int64_t ca = blk * ss_b + slot * ss_s + kvh * ss_h;
            rks[j] = ksc[ca];
            rvs[j] = vsc[ca];
          }
        }
      }
    }
    load_blks(k0 + BN, blks_next);
  };
  const int n_steps = k_end > k_begin ? (k_end - k_begin + BN - 1) / BN : 0;
  load_blks(k_begin, blks_next);
  if (n_steps > 0) fetch(k_begin, 0);
  const int k_all_lo = win_left >= 0 ? max(0, pos0 + q_len - 1 - win_left) : 0;

  auto step_fn = [&](int step, auto vbc) {
    constexpr int VB = decltype(vbc)::value;
    const int k0 = k_begin + step * BN;
    // K of this step as fp16 fragments; scales into LDS (wave 0).
    bf16x16 kf[NS * NF];
#pragma unroll
    for (int j = 0; j < NS; ++j) {
      if (stager && wi == 0 && hi == 0) {
        s_ks[16 * j + lo] = rks[j] * scale_log2;
        if constexpr (!V4) s_vs[16 * j + lo] = rvs[j] * kPScale;
      }
#pragma unroll
      for (int f = 0; f < NF; ++f) {
        const u32x4 r = rk[j * NF + f];
        uint32_t w[2][4];
        q8x8_to_f16(r.x, r.y, w[0]);
        q8x8_to_f16(r.z, r.w, w[1]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          kf[j * NF + f][2 * i] = static_cast<short>(w[i / 4][i % 4] & 0xffffu);
          kf[j * NF + f][2 * i + 1] = static_cast<short>(w[i / 4][i % 4] >> 16);
        }
      }
    }
    if (step + 1 < n_steps) fetch(k0 + BN, VB ^ 1);
    // 1. partial S^T of the group's tiles over this wave's dims.
#pragma unroll
    for (int u = 0; u < NTG; ++u)
#pragma unroll
      for (int j = 0; j < NS; ++j) {
        f32x8 s = f32x8{};
#pragma unroll
        for (int f = 0; f < NF; ++f) s = wmma_f16(kf[j * NF + f], qf[u][f], s);
        float4* dst = reinterpret_cast<float4*>(&s_x[wi][grp * NTG + u][j][lane][0]);
        dst[0] = make_float4(s[0], s[1], s[2], s[3]);
        dst[1] = make_float4(s[4], s[5], s[6], s[7]);
      }
    barrier();
    // 2a. group 0 stages V^T.
    if (stager) {
#pragma unroll
      for (int j = 0; j < NS; ++j)
#pragma unroll
        for (int f = 0; f < NF; ++f) {
          uint32_t v[4];
          if constexpr (V4) q4x8_to_f16_dequant(rv[VB][j * NF + f], rvm[VB][j], v);
          else q8x8_to_f16(rv[VB][j * NF + f].x, rv[VB][j * NF + f].y, v);
          uint16_t* row = vt + (hi + 2 * f) * 8 * PV + 16 * j + lo;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            row[2 * e * PV] = static_cast<uint16_t>(v[e] & 0xffffu);
            row[(2 * e + 1) * PV] = static_cast<uint16_t>(v[e] >> 16);
          }
        }
    }
    // 2b. owners: softmax of their tile.
    if (own_t >= 0) {
      const bool full = k0 >= k_all_lo && k0 + BN <= pos0 + 1;
      float sv[NS][8];
      float m_loc = -INFINITY;
#pragma unroll
      for (int j = 0; j < NS; ++j) {
        float4 a0 = reinterpret_cast<const float4*>(&s_x[0][own_t][j][lane][0])[0];
        float4 a1 = reinterpret_cast<const float4*>(&s_x[0][own_t][j][lane][0])[1];
#pragma unroll
        for (int o = 1; o < W; ++o) {
          const float4 b0 = reinterpret_cast<const float4*>(&s_x[o][own_t][j][lane][0])[0];
          const float4 b1 = reinterpret_cast<const float4*>(&s_x[o][own_t][j][lane][0])[1];
          a0.x += b0.x, a0.y += b0.y, a0.z += b0.z, a0.w += b0.w;
          a1.x += b1.x, a1.y += b1.y, a1.z += b1.z, a1.w += b1.w;
        }
        const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int kk = 16 * j + 2 * e + hi, key = k0 + kk;
          float x = a[e] * s_ks[kk];
          if (!full) {
            const bool seen = key < k_end && key <= own_pos &&
                              (win_left < 0 || key >= own_pos - win_left);
            if (!seen) x = -INFINITY;
          }
          sv[j][e] = x;
          m_loc = fmaxf(m_loc, x);
        }
      }
      m_loc = fmaxf(m_loc, xor_shuffle_f32(m_loc, 16));
      const float m_new = fmaxf(m_run, m_loc);
      const float m_ref = m_new == -INFINITY ? 0.f : m_new;
      const float alpha = __builtin_amdgcn_exp2f(m_run - m_ref);
      float l_loc = 0.f;
#pragma unroll
      for (int j = 0; j < NS; ++j) {
        uint32_t pw[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int kk = 16 * j + 2 * e + hi;
          const float p = __builtin_amdgcn_exp2f(sv[j][e] - m_ref);
          l_loc += p;
          const uint32_t mine = f16_bits(p * (V4 ? kPScale : s_vs[kk]));
          const uint32_t other = __float_as_uint(xor_shuffle_f32(__uint_as_float(mine), 16));
          pw[e] = __builtin_amdgcn_perm(other, mine, p_sel);
        }
        uint4* dst = reinterpret_cast<uint4*>(&s_p[own_t][j][lane][0]);
        dst[0] = make_uint4(pw[0], pw[1], pw[2], pw[3]);
        dst[1] = make_uint4(pw[4], pw[5], pw[6], pw[7]);
      }
      l_loc += xor_shuffle_f32(l_loc, 16);
      l_run = l_run * alpha + l_loc;
      m_run = m_new;
      if (hi == 0) s_alpha[own_t][lo] = alpha;
      const bool any = __any(alpha != 1.f);
      if (lane == 0) s_rescale[own_t] = any;
    }
    barrier();
    // 3. O^T += V^T P^T.
#pragma unroll
    for (int u = 0; u < NTG; ++u) {
      const int t = grp * NTG + u;
      if (s_rescale[t]) {
        const float alpha = s_alpha[t][lo];
#pragma unroll
        for (int f = 0; f < NF; ++f)
#pragma unroll
          for (int e = 0; e < 8; ++e) o_acc[u][f][e] *= alpha;
      }
    }
#pragma unroll
    for (int j = 0; j < NS; ++j) {
      bf16x16 vf[NF];
#pragma unroll
      for (int f = 0; f < NF; ++f) vf[f] = load_frag_bf16(vt + f * 16 * PV + j * 16, PV, lane);
#pragma unroll
      for (int u = 0; u < NTG; ++u) {
        const uint4* src = reinterpret_cast<const uint4*>(&s_p[grp * NTG + u][j][lane][0]);
        const uint4 a = src[0], b = src[1];
        const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        bf16x16 pf;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          pf[2 * i] = static_cast<short>(w[i] & 0xffffu);
          pf[2 * i + 1] = static_cast<short>(w[i] >> 16);
        }
#pragma unroll
        for (int f = 0; f < NF; ++f) o_acc[u][f] = wmma_f16(vf[f], pf, o_acc[u][f]);
      }
    }
  };
  for (int step = 0; step < n_steps; step += 2) {
    step_fn(step, std::integral_constant<int, 0>{});
    if (step + 1 < n_steps) step_fn(step + 1, std::integral_constant<int, 1>{});
  }

  // Epilogue.
  if (nseg > 1) {
    if (own_t >= 0 && hi == 0) {
      const int c = own_t * 16 + lo;
      if (c < ncol) {
        const int64_t r = (int64_t(t0 + c / G) * (gridDim.y * G) + kvh * G + c % G) * nseg + seg;
        ml_part[2 * r] = m_run;
        ml_part[2 * r + 1] = l_run;
      }
    }
#pragma unroll
    for (int u = 0; u < NTG; ++u) {
      const int c = (grp * NTG + u) * 16 + lo;
      if (c >= ncol) continue;
      const int64_t r = (int64_t(t0 + c / G) * (gridDim.y * G) + kvh * G + c % G) * nseg + seg;
      float* prow = o_part + r * D + wi * DW;
#pragma unroll
      for (int f = 0; f < NF; ++f)
#pragma unroll
        for (int e = 0; e < 8; ++e) prow[f * 16 + 2 * e + hi] = o_acc[u][f][e] * kPInv;
    }
  } else {
    if (own_t >= 0 && hi == 0) s_l[own_t][lo] = l_run;
    barrier();
#pragma unroll
    for (int u = 0; u < NTG; ++u) {
      const int t = grp * NTG + u, c = t * 16 + lo;
      if (c >= ncol) continue;
      const float inv = s_l[t][lo] > 0.f ? (kPInv / s_l[t][lo]) : 0.f;
      uint16_t* orow = out + int64_t(t0 + c / G) * so_t + (kvh * G + c % G) * so_h + wi * DW;
#pragma unroll
      for (int f = 0; f < NF; ++f)
#pragma unroll
        for (int e = 0; e < 8; ++e)
          orow[f * 16 + 2 * e + hi] =
              static_cast<uint16_t>(pack_bf16x2(o_acc[u][f][e] * inv, 0.f) & 0xffffu);
    }
  }
}

// The same arithmetic with the step's loads made for the memory system: K and
// V read key-major (consecutive lanes read consecutive 16-byte chunks of a
// row; a lane per key, as above, reads at ~1.3x the bandwidth floor, whole
// rows at ~1.08x), K staged raw in LDS for the fragment reads, V^T staged by
// every thread, and no branch around a load. One more barrier per step (K
// staging). Faster for one query row and for 5-8 rows at head 512.
template <int D, int G, int NT, int CG, int BN, int DW, bool V4 = false>
__global__ __launch_bounds__(CG * (D / DW) * kWave) void attn_rows_q8_lds_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ q,
    const int8_t* __restrict__ k8, const int8_t* __restrict__ v8,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    const int32_t* __restrict__ cu_q, const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ block_table, int64_t bt_stride, int block_size,
    int64_t sq_t, int64_t sq_h, int64_t so_t, int64_t so_h, int64_t sk_b,
    int64_t sk_s, int64_t sk_h, int64_t sv_b, int64_t sv_s, int64_t sv_h,
    int64_t ss_b, int64_t ss_s, int64_t ss_h,
    int64_t svm_b, int64_t svm_s, int64_t svm_h, float scale_log2, int win_left,
    int nseg, int split_keys, float* __restrict__ o_part, float* __restrict__ ml_part) {
  constexpr int W = D / DW, NF = DW / 16, NS = BN / 16, PV = BN;  // V^T rows: no pad (frag reads are contiguous)
  constexpr int NTG = NT / CG;  // tiles per group
  constexpr int NTH = CG * W * kWave, kGV = D / 64;
  static_assert(NT % CG == 0 && NTG <= W && DW % 16 == 0 && BN % 16 == 0);
  static_assert(!V4 || (D % 64 == 0 && NTH >= BN * kGV));
  __shared__ __attribute__((aligned(16))) uint16_t s_vt[D * PV + D / 2];  // + 8 per 16 dims (banks)
  __shared__ __attribute__((aligned(16))) float s_x[W][NT][NS][kWave][8];
  __shared__ __attribute__((aligned(16))) uint16_t s_p[NT][NS][kWave][16];
  __shared__ float s_alpha[NT][16], s_l[NT][16];
  __shared__ int s_rescale[NT];
  __shared__ float s_ks[BN], s_vs[V4 ? 1 : BN];
  __shared__ uint32_t s_vm[V4 ? BN * kGV : 1];
  // The step's raw K rows (int8), padded so the 16 rows of a fragment read
  // fall in different banks.
  constexpr int KP = D + 16;
  __shared__ __attribute__((aligned(16))) int8_t s_k8[BN * KP];

  const int n = blockIdx.x, kvh = blockIdx.y, seg = blockIdx.z;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int grp = wave / W, wi = wave % W;
  const int lo = lane % 16, hi = lane / 16;
  const int t0 = cu_q[n], q_len = cu_q[n + 1] - t0;
  if (q_len <= 0) return;  // a padded sequence: no tokens
  const int kv_len = seq_lens[n], pos0 = kv_len - q_len;
  const int ncol = q_len * G;
  const int k_lo = win_left >= 0 ? max(0, pos0 - win_left) : 0;
  const int keys = kv_len - k_lo;
  const int nused = split_keys > 0 ? max(1, min(nseg, keys / split_keys)) : nseg;
  // The tile this wave owns (softmax), or -1.
  const int own_t = wi < NTG ? grp * NTG + wi : -1;
  if (seg >= nused) {
    if (nseg > 1 && own_t >= 0 && hi == 0) {
      const int c = own_t * 16 + lo;
      if (c < ncol) {
        const int64_t r = (int64_t(t0 + c / G) * (gridDim.y * G) + kvh * G + c % G) * nseg + seg;
        ml_part[2 * r] = -INFINITY;
        ml_part[2 * r + 1] = 0.f;
      }
    }
    return;
  }
  const int seg_len = ((keys + nused - 1) / nused + BN - 1) / BN * BN;
  const int k_begin = k_lo + seg * seg_len;
  const int k_end = min(kv_len, k_begin + seg_len);
  const int32_t* bt = block_table + int64_t(n) * bt_stride;
  uint16_t* vt = s_vt + wi * DW * PV + wi * DW / 2;

  bf16x16 qf[NTG][NF];
#pragma unroll
  for (int u = 0; u < NTG; ++u) {
    const int c = min((grp * NTG + u) * 16 + lo, ncol - 1), row = c / G, h = kvh * G + c % G;
    const uint16_t* qrow = q + int64_t(t0 + row) * sq_t + h * sq_h + wi * DW;
#pragma unroll
    for (int f = 0; f < NF; ++f) {
      qf[u][f] = load_frag_bf16(qrow + f * 16, 0, 0);
#pragma unroll
      for (int i = 0; i < 16; ++i)
        qf[u][f][i] = static_cast<short>(
            f16_bits(__uint_as_float(uint32_t(uint16_t(qf[u][f][i])) << 16)));
    }
  }
  // The owned tile's column: its query position (causality, window).
  const int own_c = own_t >= 0 ? min(own_t * 16 + lo, ncol - 1) : 0;
  const int own_pos = pos0 + own_c / G;
  f32x8 o_acc[NTG][NF];
#pragma unroll
  for (int u = 0; u < NTG; ++u)
#pragma unroll
    for (int f = 0; f < NF; ++f) o_acc[u][f] = f32x8{};
  float m_run = -INFINITY, l_run = 0.f;  // owners only
  constexpr float kPScale = 1024.f, kPInv = 1.f / kPScale;
  const uint32_t p_sel = hi ? 0x01000504u : 0x05040100u;

  // A step's keys span at most two cache blocks when BN <= block_size.
  // Global loads, 16 bytes a lane, one step ahead in registers (two
  // buffers), K and V key-major: consecutive lanes read consecutive 16-byte
  // chunks of a row (a lane per key reads at ~1.3x the floor, whole rows at
  // ~1.08x). Threads tid < BN load key tid's scales.
  constexpr int CH = D / 16, NCH = BN * CH;
  constexpr int KL = (NCH + NTH - 1) / NTH;
  using raw_v_t = std::conditional_t<V4, u32x2, u32x4>;
  u32x4 rk[2][KL];
  raw_v_t rv[2][KL];
  float rks[2], rvs[V4 ? 1 : 2];
  uint32_t rvm[V4 ? 2 : 1];
  // A step's keys span at most kSpan cache blocks (block_size >= 16, checked
  // on the host), read a step ahead of their use: a block-table read used at
  // once would wait for every load in flight. A lane picks its block by
  // comparing its slot (no branch, no per-key table read).
  constexpr int kSpan = BN / 16 + 1;
  int blk_next[kSpan] = {};
  auto load_blks = [&](int k0) {
    k0 = min(k0, k_end - 1);  // past the segment: unused, but no branch
    const int b0 = k0 / block_size, r0 = k0 - b0 * block_size;
    const int r_end = r0 + min(BN, k_end - k0);
#pragma unroll
    for (int j = 0; j < kSpan; ++j) blk_next[j] = bt[r_end > j * block_size ? b0 + j : b0];
  };
  auto locate = [&](int r0, int key, const int (&c)[kSpan], int& blk, int& slot) {
    slot = r0 + key, blk = c[0];
#pragma unroll
    for (int j = 1; j < kSpan; ++j) {
      const bool past = slot >= block_size;
      slot = past ? slot - block_size : slot;
      blk = past ? c[j] : blk;
    }
  };
  auto fetch = [&](int k0, auto vbc) {
    constexpr int VB = decltype(vbc)::value;
    const int b0 = k0 / block_size, r0 = k0 - b0 * block_size;
    // Uniform: into scalar registers, so the one wait for them comes here
    // and not before every load below.
    int c[kSpan];
#pragma unroll
    for (int j = 0; j < kSpan; ++j) c[j] = __builtin_amdgcn_readfirstlane(blk_next[j]);
    // No branch around a load: the compiler counts loads in flight only along
    // straight code, and waits for all of them after a conditional one. Keys
    // past k_end read the last key instead (finite; the softmax masks them).
    const int last = k_end - 1 - k0;
    const uint8_t* v4 = V4 ? reinterpret_cast<const uint8_t*>(v8) : nullptr;
    const uint32_t* vmeta = V4 ? reinterpret_cast<const uint32_t*>(vsc) : nullptr;
#pragma unroll
    for (int i = 0; i < KL; ++i) {
      const int ch = NCH % NTH == 0 ? tid + i * NTH : (tid + i * NTH) % NCH;
      const int kk = min(ch / CH, last), kc = ch % CH;
      int blk, slot;
      locate(r0, kk, c, blk, slot);
      rk[VB][i] = *reinterpret_cast<const u32x4*>(k8 + blk * sk_b + slot * sk_s + kvh * sk_h + kc * 16);
      if constexpr (V4) {
        rv[VB][i] = *reinterpret_cast<const u32x2*>(v4 + blk * sv_b + slot * sv_s + kvh * sv_h + kc * 8);
      } else {
        rv[VB][i] = *reinterpret_cast<const u32x4*>(v8 + blk * sv_b + slot * sv_s + kvh * sv_h + kc * 16);
      }
    }
    {
      int blk, slot;
      locate(r0, min(tid % BN, last), c, blk, slot);
      const int64_t ca = blk * ss_b + slot * ss_s + kvh * ss_h;
      rks[VB] = ksc[ca];
      if constexpr (V4) {
        int vblk, vslot;
        locate(r0, min((tid / kGV) % BN, last), c, vblk, vslot);
        rvm[VB] = vmeta[vblk * svm_b + vslot * svm_s + kvh * svm_h + (tid % kGV)];
      } else {
        rvs[VB] = vsc[ca];
      }
    }
    load_blks(k0 + BN);
  };
  const int n_steps = k_end > k_begin ? (k_end - k_begin + BN - 1) / BN : 0;
  load_blks(k_begin);
  if (n_steps > 0) fetch(k_begin, std::integral_constant<int, 0>{});
  const int k_all_lo = win_left >= 0 ? max(0, pos0 + q_len - 1 - win_left) : 0;

  auto step_fn = [&](int step, auto vbc) {
    constexpr int VB = decltype(vbc)::value;
    const int k0 = k_begin + step * BN;
    // 0. raw K rows and the scales into LDS; the next step's loads.
#pragma unroll
    for (int i = 0; i < KL; ++i) {
      const int ch = tid + i * NTH;
      if (NCH % NTH != 0 && ch >= NCH) continue;
      *reinterpret_cast<u32x4*>(s_k8 + (ch / CH) * KP + (ch % CH) * 16) = rk[VB][i];
    }
    if (tid < BN) {
      s_ks[tid] = rks[VB] * scale_log2;
      if constexpr (!V4) s_vs[tid] = rvs[VB] * kPScale;
    }
    if constexpr (V4) {
      if (tid < BN * kGV) s_vm[tid] = rvm[VB];
    }
    if (step + 1 < n_steps) fetch(k0 + BN, std::integral_constant<int, VB ^ 1>{});
    barrier();
    // K of this wave's dims as fp16 fragments.
    bf16x16 kf[NS * NF];
#pragma unroll
    for (int j = 0; j < NS; ++j)
#pragma unroll
      for (int f = 0; f < NF; ++f) {
        const u32x4 r = *reinterpret_cast<const u32x4*>(s_k8 + (16 * j + lo) * KP + wi * DW + f * 16);
        uint32_t w[2][4];
        q8x8_to_f16(r.x, r.y, w[0]);
        q8x8_to_f16(r.z, r.w, w[1]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          kf[j * NF + f][2 * i] = static_cast<short>(w[i / 4][i % 4] & 0xffffu);
          kf[j * NF + f][2 * i + 1] = static_cast<short>(w[i / 4][i % 4] >> 16);
        }
      }
    // 1. partial S^T of the group's tiles over this wave's dims.
#pragma unroll
    for (int u = 0; u < NTG; ++u)
#pragma unroll
      for (int j = 0; j < NS; ++j) {
        f32x8 s = f32x8{};
#pragma unroll
        for (int f = 0; f < NF; ++f) s = wmma_f16(kf[j * NF + f], qf[u][f], s);
        float4* dst = reinterpret_cast<float4*>(&s_x[wi][grp * NTG + u][j][lane][0]);
        dst[0] = make_float4(s[0], s[1], s[2], s[3]);
        dst[1] = make_float4(s[4], s[5], s[6], s[7]);
      }
    barrier();
    // 2a. every thread stages its V chunks as V^T (fp16).
#pragma unroll
    for (int i = 0; i < KL; ++i) {
      const int ch = tid + i * NTH;
      if (NCH % NTH != 0 && ch >= NCH) continue;
      const int vk = ch / CH, vc = ch % CH;
      uint32_t v[2][4];
      if constexpr (V4) {
        const uint32_t vm = s_vm[vk * kGV + (vc >> 2)];
        q4x8_to_f16_dequant(rv[VB][i].x, vm, v[0]);
        q4x8_to_f16_dequant(rv[VB][i].y, vm, v[1]);
      } else {
        q8x8_to_f16(rv[VB][i].x, rv[VB][i].y, v[0]);
        q8x8_to_f16(rv[VB][i].z, rv[VB][i].w, v[1]);
      }
      // dims vc * 16 ..: one 16-dim block, offset 8 per block, so the 32
      // lanes of a wave (one key, 32 blocks) spread over the banks.
      uint16_t* col = s_vt + vc * 16 * PV + vc * 8 + vk;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        col[(2 * e) * PV] = static_cast<uint16_t>(v[e / 4][e % 4] & 0xffffu);
        col[(2 * e + 1) * PV] = static_cast<uint16_t>(v[e / 4][e % 4] >> 16);
      }
    }
    // 2b. owners: softmax of their tile.
    if (own_t >= 0) {
      const bool full = k0 >= k_all_lo && k0 + BN <= pos0 + 1;
      float sv[NS][8];
      float m_loc = -INFINITY;
#pragma unroll
      for (int j = 0; j < NS; ++j) {
        float4 a0 = reinterpret_cast<const float4*>(&s_x[0][own_t][j][lane][0])[0];
        float4 a1 = reinterpret_cast<const float4*>(&s_x[0][own_t][j][lane][0])[1];
#pragma unroll
        for (int o = 1; o < W; ++o) {
          const float4 b0 = reinterpret_cast<const float4*>(&s_x[o][own_t][j][lane][0])[0];
          const float4 b1 = reinterpret_cast<const float4*>(&s_x[o][own_t][j][lane][0])[1];
          a0.x += b0.x, a0.y += b0.y, a0.z += b0.z, a0.w += b0.w;
          a1.x += b1.x, a1.y += b1.y, a1.z += b1.z, a1.w += b1.w;
        }
        const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int kk = 16 * j + 2 * e + hi, key = k0 + kk;
          float x = a[e] * s_ks[kk];
          if (!full) {
            const bool seen = key < k_end && key <= own_pos &&
                              (win_left < 0 || key >= own_pos - win_left);
            if (!seen) x = -INFINITY;
          }
          sv[j][e] = x;
          m_loc = fmaxf(m_loc, x);
        }
      }
      m_loc = fmaxf(m_loc, xor_shuffle_f32(m_loc, 16));
      const float m_new = fmaxf(m_run, m_loc);
      const float m_ref = m_new == -INFINITY ? 0.f : m_new;
      const float alpha = __builtin_amdgcn_exp2f(m_run - m_ref);
      float l_loc = 0.f;
#pragma unroll
      for (int j = 0; j < NS; ++j) {
        uint32_t pw[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int kk = 16 * j + 2 * e + hi;
          const float p = __builtin_amdgcn_exp2f(sv[j][e] - m_ref);
          l_loc += p;
          const uint32_t mine = f16_bits(p * (V4 ? kPScale : s_vs[kk]));
          const uint32_t other = __float_as_uint(xor_shuffle_f32(__uint_as_float(mine), 16));
          pw[e] = __builtin_amdgcn_perm(other, mine, p_sel);
        }
        uint4* dst = reinterpret_cast<uint4*>(&s_p[own_t][j][lane][0]);
        dst[0] = make_uint4(pw[0], pw[1], pw[2], pw[3]);
        dst[1] = make_uint4(pw[4], pw[5], pw[6], pw[7]);
      }
      l_loc += xor_shuffle_f32(l_loc, 16);
      l_run = l_run * alpha + l_loc;
      m_run = m_new;
      if (hi == 0) s_alpha[own_t][lo] = alpha;
      const bool any = __any(alpha != 1.f);
      if (lane == 0) s_rescale[own_t] = any;
    }
    barrier();
    // 3. O^T += V^T P^T.
#pragma unroll
    for (int u = 0; u < NTG; ++u) {
      const int t = grp * NTG + u;
      if (s_rescale[t]) {
        const float alpha = s_alpha[t][lo];
#pragma unroll
        for (int f = 0; f < NF; ++f)
#pragma unroll
          for (int e = 0; e < 8; ++e) o_acc[u][f][e] *= alpha;
      }
    }
#pragma unroll
    for (int j = 0; j < NS; ++j) {
      bf16x16 vf[NF];
#pragma unroll
      for (int f = 0; f < NF; ++f) vf[f] = load_frag_bf16(vt + f * 16 * PV + f * 8 + j * 16, PV, lane);
#pragma unroll
      for (int u = 0; u < NTG; ++u) {
        const uint4* src = reinterpret_cast<const uint4*>(&s_p[grp * NTG + u][j][lane][0]);
        const uint4 a = src[0], b = src[1];
        const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        bf16x16 pf;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          pf[2 * i] = static_cast<short>(w[i] & 0xffffu);
          pf[2 * i + 1] = static_cast<short>(w[i] >> 16);
        }
#pragma unroll
        for (int f = 0; f < NF; ++f) o_acc[u][f] = wmma_f16(vf[f], pf, o_acc[u][f]);
      }
    }
  };
  for (int step = 0; step < n_steps; step += 2) {
    step_fn(step, std::integral_constant<int, 0>{});
    if (step + 1 < n_steps) step_fn(step + 1, std::integral_constant<int, 1>{});
  }

  // Epilogue.
  if (nseg > 1) {
    if (own_t >= 0 && hi == 0) {
      const int c = own_t * 16 + lo;
      if (c < ncol) {
        const int64_t r = (int64_t(t0 + c / G) * (gridDim.y * G) + kvh * G + c % G) * nseg + seg;
        ml_part[2 * r] = m_run;
        ml_part[2 * r + 1] = l_run;
      }
    }
#pragma unroll
    for (int u = 0; u < NTG; ++u) {
      const int c = (grp * NTG + u) * 16 + lo;
      if (c >= ncol) continue;
      const int64_t r = (int64_t(t0 + c / G) * (gridDim.y * G) + kvh * G + c % G) * nseg + seg;
      float* prow = o_part + r * D + wi * DW;
#pragma unroll
      for (int f = 0; f < NF; ++f)
#pragma unroll
        for (int e = 0; e < 8; ++e) prow[f * 16 + 2 * e + hi] = o_acc[u][f][e] * kPInv;
    }
  } else {
    if (own_t >= 0 && hi == 0) s_l[own_t][lo] = l_run;
    barrier();
#pragma unroll
    for (int u = 0; u < NTG; ++u) {
      const int t = grp * NTG + u, c = t * 16 + lo;
      if (c >= ncol) continue;
      const float inv = s_l[t][lo] > 0.f ? (kPInv / s_l[t][lo]) : 0.f;
      uint16_t* orow = out + int64_t(t0 + c / G) * so_t + (kvh * G + c % G) * so_h + wi * DW;
#pragma unroll
      for (int f = 0; f < NF; ++f)
#pragma unroll
        for (int e = 0; e < 8; ++e)
          orow[f * 16 + 2 * e + hi] =
              static_cast<uint16_t>(pack_bf16x2(o_acc[u][f][e] * inv, 0.f) & 0xffffu);
    }
  }
}

}  // namespace

// q, out: [T, Hq, D] bf16, T = cu_seqlens_q[-1] tokens, each sequence's
// q_len = cu_seqlens_q[n + 1] - cu_seqlens_q[n] <= rows tokens being its last
// positions of seq_lens[n] keys. key_cache, value_cache: int8 [blocks,
// block_size, Hkv, D] views of vLLM's int8_per_token_head cache, k_scale,
// v_scale fp32 [blocks, block_size, Hkv]. window_left >= 0: the query at p
// sees keys p - window_left .. p. num_splits key segments per sequence, each
// of at least split_keys keys when split_keys > 0.
void attn_rows_q8(torch::Tensor& out, const torch::Tensor& q, const torch::Tensor& key_cache,
                  const torch::Tensor& value_cache, const torch::Tensor& k_scale,
                  const torch::Tensor& v_scale, const torch::Tensor& cu_seqlens_q,
                  const torch::Tensor& seq_lens, const torch::Tensor& block_table, double scale,
                  int64_t rows, int64_t num_splits, int64_t split_keys, int64_t window_left) {
  TORCH_CHECK(q.dim() == 3 && q.scalar_type() == at::kBFloat16 && q.stride(-1) == 1,
              "q must be bf16 [T, Hq, D] with a contiguous head_dim");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.sizes() == q.sizes() && out.stride(-1) == 1,
              "out must match q");
  const bool v4 = value_cache.scalar_type() == at::kByte;
  TORCH_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4 &&
                  key_cache.scalar_type() == at::kChar &&
                  (v4 || value_cache.scalar_type() == at::kChar),
              "caches must be int8 [blocks, block_size, Hkv, D] (or uint8 value_cache [.., D/2] for k8v4)");
  const int64_t d = q.size(2), hq = q.size(1), hkv = key_cache.size(2);
  TORCH_CHECK(key_cache.size(-1) >= d && key_cache.stride(-1) == 1 && key_cache.stride(0) % 4 == 0 &&
                  key_cache.stride(1) % 4 == 0 && key_cache.stride(2) % 4 == 0,
              "key_cache head_dim must be at least q's, contiguous, 4-byte aligned rows");
  TORCH_CHECK(value_cache.size(-1) >= (v4 ? d / 2 : d) && value_cache.stride(-1) == 1 &&
                  value_cache.stride(0) % 4 == 0 && value_cache.stride(1) % 4 == 0 &&
                  value_cache.stride(2) % 4 == 0,
              "value_cache head_dim must be at least D (int8) or D/2 (k8v4), contiguous, 4-byte aligned rows");
  TORCH_CHECK(k_scale.scalar_type() == at::kFloat && k_scale.dim() == 3 &&
                  k_scale.size(0) == key_cache.size(0) && k_scale.size(1) == key_cache.size(1) &&
                  k_scale.size(2) == hkv,
              "k_scale must be fp32 [blocks, block_size, Hkv]");
  int64_t svm_b = 0, svm_s = 0, svm_h = 0;
  const float* vsc_ptr = nullptr;
  if (v4) {
    TORCH_CHECK(d % 64 == 0, "k8v4 attn_rows: head_dim must be a multiple of 64");
    TORCH_CHECK(v_scale.scalar_type() == at::kHalf && v_scale.dim() == 5 &&
                    v_scale.size(0) == key_cache.size(0) && v_scale.size(1) == key_cache.size(1) &&
                    v_scale.size(2) == hkv && v_scale.size(3) == d / 64 && v_scale.size(4) == 2 &&
                    v_scale.stride(4) == 1 && v_scale.stride(3) == 2 &&
                    v_scale.stride(0) % 2 == 0 && v_scale.stride(1) % 2 == 0 &&
                    v_scale.stride(2) % 2 == 0 &&
                    reinterpret_cast<uintptr_t>(v_scale.data_ptr()) % 4 == 0,
                "k8v4 v_scale must be 4-byte aligned fp16 [blocks, block_size, Hkv, D/64, 2]");
    svm_b = v_scale.stride(0) / 2, svm_s = v_scale.stride(1) / 2, svm_h = v_scale.stride(2) / 2;
    vsc_ptr = reinterpret_cast<const float*>(v_scale.data_ptr());
  } else {
    TORCH_CHECK(v_scale.scalar_type() == at::kFloat && v_scale.dim() == 3 &&
                    v_scale.size(0) == key_cache.size(0) && v_scale.size(1) == key_cache.size(1) &&
                    v_scale.size(2) == hkv,
                "v_scale must be fp32 [blocks, block_size, Hkv]");
    TORCH_CHECK(k_scale.strides() == v_scale.strides(), "k_scale and v_scale strides must match");
    vsc_ptr = v_scale.data_ptr<float>();
  }
  TORCH_CHECK(hq % hkv == 0, "Hq % Hkv");
  const int64_t g = hq / hkv, nseq = cu_seqlens_q.numel() - 1;
  TORCH_CHECK(cu_seqlens_q.scalar_type() == at::kInt && seq_lens.scalar_type() == at::kInt &&
                  block_table.scalar_type() == at::kInt && block_table.stride(1) == 1 &&
                  seq_lens.numel() >= nseq,
              "int32 metadata");
  TORCH_CHECK(rows >= 1 && rows <= 8, "rows in [1, 8]");
  TORCH_CHECK(num_splits >= 1 && num_splits <= 64, "num_splits in [1, 64]");
  TORCH_CHECK(key_cache.size(1) >= 16, "block_size >= 16");
  if (nseq <= 0 || q.size(0) == 0) return;
  const int64_t t_tokens = q.size(0);
  torch::Tensor o_part, ml_part;
  if (num_splits > 1) {
    auto f32 = q.options().dtype(at::kFloat);
    o_part = torch::empty({t_tokens, hq, num_splits, d}, f32);
    ml_part = torch::empty({t_tokens, hq, num_splits, 2}, f32);
  }
  float* op = num_splits > 1 ? o_part.data_ptr<float>() : nullptr;
  float* mp = num_splits > 1 ? ml_part.data_ptr<float>() : nullptr;
  auto stream = at::hip::getCurrentHIPStream();
  const float scale_log2 = static_cast<float>(scale) * 1.4426950408889634f;
  const dim3 grid(nseq, hkv, num_splits);
#define STRIX_ROWS(KERNEL, D, G, NT, CG, BN, DW, V4V)                                       \
  KERNEL<D, G, NT, CG, BN, DW, V4V><<<grid, CG * (D / DW) * kWave, 0, stream>>>(            \
      reinterpret_cast<uint16_t*>(out.data_ptr()),                                          \
      reinterpret_cast<const uint16_t*>(q.data_ptr()),                                      \
      reinterpret_cast<const int8_t*>(key_cache.data_ptr()),                                \
      reinterpret_cast<const int8_t*>(value_cache.data_ptr()), k_scale.data_ptr<float>(),   \
      vsc_ptr, cu_seqlens_q.data_ptr<int32_t>(),                                            \
      seq_lens.data_ptr<int32_t>(), block_table.data_ptr<int32_t>(), block_table.stride(0), \
      key_cache.size(1), q.stride(0), q.stride(1), out.stride(0), out.stride(1),            \
      key_cache.stride(0), key_cache.stride(1), key_cache.stride(2), value_cache.stride(0), \
      value_cache.stride(1), value_cache.stride(2), k_scale.stride(0), k_scale.stride(1),   \
      k_scale.stride(2), svm_b, svm_s, svm_h, scale_log2, static_cast<int>(window_left),    \
      static_cast<int>(num_splits), static_cast<int>(split_keys), op, mp)
#define STRIX_ROWS_DISPATCH(V4V)                                                            \
  if (d == 512 && g == 8) {                                                                 \
    if (rows == 1) STRIX_ROWS(attn_rows_q8_lds_kernel, 512, 8, 1, 1, 16, 64, V4V);          \
    else if (rows == 2) STRIX_ROWS(attn_rows_q8_kernel, 512, 8, 1, 1, 16, 64, V4V);         \
    else if (rows <= 4) STRIX_ROWS(attn_rows_q8_kernel, 512, 8, 2, 2, 16, 64, V4V);         \
    else STRIX_ROWS(attn_rows_q8_lds_kernel, 512, 8, 4, 2, 16, 64, V4V);                    \
  } else if (d == 256 && g == 6) {                                                          \
    if (rows <= 2) STRIX_ROWS(attn_rows_q8_kernel, 256, 6, 1, 1, 32, 64, V4V);              \
    else if (rows <= 5) STRIX_ROWS(attn_rows_q8_kernel, 256, 6, 2, 2, 32, 64, V4V);         \
    else STRIX_ROWS(attn_rows_q8_kernel, 256, 6, 3, 3, 16, 64, V4V);                        \
  } else if (d == 256 && g == 8) {                                                          \
    if (rows <= 2) STRIX_ROWS(attn_rows_q8_lds_kernel, 256, 8, 1, 1, 16, 64, V4V);          \
    else if (rows <= 4) STRIX_ROWS(attn_rows_q8_lds_kernel, 256, 8, 2, 2, 16, 64, V4V);     \
    else STRIX_ROWS(attn_rows_q8_lds_kernel, 256, 8, 4, 2, 16, 64, V4V);                    \
  } else if (d == 128 && g == 16) {                                                         \
    if (rows == 1) STRIX_ROWS(attn_rows_q8_lds_kernel, 128, 16, 1, 1, 16, 32, V4V);         \
    else if (rows == 2) STRIX_ROWS(attn_rows_q8_kernel, 128, 16, 2, 1, 32, 32, V4V);        \
    else if (rows <= 4) STRIX_ROWS(attn_rows_q8_kernel, 128, 16, 4, 2, 32, 32, V4V);        \
    else STRIX_ROWS(attn_rows_q8_lds_kernel, 128, 16, 8, 2, 16, 32, V4V);                   \
  } else {                                                                                  \
    done = false;                                                                           \
  }
  // R x G columns in NT tiles of 16, CG column groups of D / DW waves; the
  // configuration and kernel of each row count measured fastest (graphs, vs
  // the bandwidth floor, 2k-128k keys).
  bool done = true;
  if (v4) {
    STRIX_ROWS_DISPATCH(true);
  } else {
    STRIX_ROWS_DISPATCH(false);
  }
#undef STRIX_ROWS_DISPATCH
#undef STRIX_ROWS
  TORCH_CHECK(done, "attn_rows_q8: head_dim ", d, " GQA ", g,
              " not built (128: 16; 256: 6, 8; 512: 8)");
  if (num_splits > 1)
    launch_attn_split_reduce(d, dim3(t_tokens, hq), stream, reinterpret_cast<uint16_t*>(out.data_ptr()),
                             op, mp, static_cast<int>(num_splits), hq, out.stride(0), out.stride(1),
                             nullptr);
}

}  // namespace strix
