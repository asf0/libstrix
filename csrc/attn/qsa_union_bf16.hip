// SPDX-License-Identifier: GPL-3.0-only
// Qwen3.8-Flash-Next / Qwen4-35B-A3B QSA sparse attention for a single-request
// prefill, over row unions: every query row attends to its own TOPK selected
// tokens (the indexer's choice, request-relative positions, -1 padded), and
// consecutive rows select mostly the same tokens. A block owns ROWS rows (4, 8
// or 16; default 16, selectable via STRIX_QSA_UNION_ROWS or
// STRIX_QSA_UNION_CFG): it gathers the union of their selections once and masks
// each score by whether that row selected the key. The math per (row, head) is
// the same softmax over the row's own selection.
//
// qsa_union_build_dense_kernel (max_pos <= 16384): single-pass vectorized
// build over a dense [max_pos] uint16 membership table in LDS, then a prefix
// scan and direct atomic-free compaction into uni / mem.
//
// qsa_union_build_kernel (max_pos > 16384): two-pass vectorized bitmap build
// in LDS, prefix popcount, sorted union list and 16-bit membership words.
//
// qsa_union_attn_kernel: attn_prefill_kernel's layout (bf16/fp16, head_dim 256,
// two waves per head splitting head_dim, S^T = K Q^T and O^T = V^T P^T so a
// lane owns one query column) with 16 columns = 4 rows x 4 heads per wave
// pair, G / 4 head groups (3 for GQA 12, 2 for GQA 8) times ROWS / 4 row
// sets; keys come from the union list, the mask from the membership bits.
//
// STRIX_QSA_UNION_CFG (0..4, default 0; Qwen4 G=8 F16 A/B configs):
//   0: BN=16, ROWS=16 (or STRIX_QSA_UNION_ROWS), key-fastest V gather (voff=ch%BN)
//   1: BN=16, ROWS=16 (or STRIX_QSA_UNION_ROWS), coalesced 128-B (8-lane/key) V
//      gather + zero-bank-conflict half-tile-padded s_vt
//   2: BN=32, ROWS=16 (G=8, F16), coalesced V + padded s_vt, non-aliased (53 KiB)
//   3: BN=32, ROWS=8  (G=8, F16), coalesced V + padded s_vt, staged s_k/s_vt union (28.6 KiB)
//   4: BN=16, ROWS=8  (G=8, F16), coalesced V + padded s_vt, non-staged (24.8 KiB)
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdlib>

#include "../strix_common.h"

namespace strix {
void qsa_kv_to_f16(torch::Tensor& k16, torch::Tensor& v16,
                   const torch::Tensor& key_cache, const torch::Tensor& value_cache,
                   const torch::Tensor& block_table, int64_t tokens,
                   const std::optional<torch::Tensor>& k_scale,
                   const std::optional<torch::Tensor>& v_scale);
namespace {

constexpr int kMaxWords = 4096;        // bitmap words: positions < 131072
constexpr int kDenseMaxPos = 16384;    // single-pass LDS rowmask threshold (32 KiB)

// 4-byte aligned 4x int32 vector load (indices row stride can be e.g. 2051).
typedef int32_t i32x4_u __attribute__((ext_vector_type(4), aligned(4)));
typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));

// x from the same lane of the other half of the wave without xor_shuffle's
// old-value copy (every lane is active).
__device__ __forceinline__ uint32_t swap_half(uint32_t x) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
  int old;
  return __builtin_amdgcn_permlanex16(old, int(x), permlane_identity_lo,
                                      permlane_identity_hi, false, false);
#pragma clang diagnostic pop
}
__device__ __forceinline__ float swap_half(float x) {
  return __uint_as_float(swap_half(__float_as_uint(x)));
}

// Single-pass union builder for limit <= kDenseMaxPos (16384): holds the full
// [limit] uint16 membership table in LDS as half_words uint32 pairs, reads
// indices once with 16-byte loads, and compacts directly to uni / mem with
// zero global atomics. Dynamic LDS: (half_words + T / kWave) * 4 bytes.
template <int T, int ROWS>
__global__ __launch_bounds__(T) void qsa_union_build_dense_kernel(
    const int32_t* __restrict__ idx, int64_t ld_idx, int rows, int width,
    int32_t* __restrict__ uni, uint32_t* __restrict__ mem32,
    int32_t* __restrict__ ulen, int64_t u_cap, int limit) {
  static_assert(T % kWave == 0);
  constexpr int kWaves = T / kWave;
  const int half_words = (limit + 1) >> 1;
  extern __shared__ uint32_t smem[];
  uint32_t* s_rm32 = smem;
  int32_t* s_scan = reinterpret_cast<int32_t*>(smem + half_words);

  const int group = blockIdx.x, tid = threadIdx.x;
  const int lane = tid % kWave, wave = tid / kWave;
  const int r0 = group * ROWS;
  const int r_end = min(ROWS, rows - r0);

  for (int w = tid; w < half_words; w += T) s_rm32[w] = 0;
  barrier();

  const int width_vec = width & ~3;
  for (int r = 0; r < r_end; ++r) {
    const int32_t* irow = idx + int64_t(r0 + r) * ld_idx;
    const uint32_t rbit = 1u << r;
    const uint32_t rpair = rbit | (rbit << 16);
    for (int c = tid * 4; c < width_vec; c += T * 4) {
      const i32x4_u v = *reinterpret_cast<const i32x4_u*>(irow + c);
      const int t0 = v[0], t1 = v[1], t2 = v[2], t3 = v[3];
      if ((t0 & t1 & t2 & t3) < 0) continue;  // all four -1 padding
      if (uint32_t(t0) < uint32_t(limit) && (t0 & 3) == 0 && t1 == t0 + 1 &&
          t2 == t0 + 2 && t3 == t0 + 3 && t3 < limit) {
        atomicOr(&s_rm32[t0 >> 1], rpair);
        atomicOr(&s_rm32[(t0 >> 1) + 1], rpair);
      } else {
        if (uint32_t(t0) < uint32_t(limit))
          atomicOr(&s_rm32[t0 >> 1], rbit << (16 * (t0 & 1)));
        if (uint32_t(t1) < uint32_t(limit))
          atomicOr(&s_rm32[t1 >> 1], rbit << (16 * (t1 & 1)));
        if (uint32_t(t2) < uint32_t(limit))
          atomicOr(&s_rm32[t2 >> 1], rbit << (16 * (t2 & 1)));
        if (uint32_t(t3) < uint32_t(limit))
          atomicOr(&s_rm32[t3 >> 1], rbit << (16 * (t3 & 1)));
      }
    }
    const int ct = width_vec + tid;
    if (ct < width) {
      const int t = irow[ct];
      if (uint32_t(t) < uint32_t(limit))
        atomicOr(&s_rm32[t >> 1], rbit << (16 * (t & 1)));
    }
  }
  barrier();

  const int per = (half_words + T - 1) / T;
  const int w0 = min(half_words, tid * per), w1 = min(half_words, w0 + per);
  int local = 0;
  for (int w = w0; w < w1; ++w) {
    const uint32_t m = s_rm32[w];
    if (m) local += ((m & 0xffffu) != 0) + ((m >> 16) != 0);
  }

  int scan = local;
#pragma unroll
  for (int off = 1; off < kWave; off <<= 1) {
    const int up = __shfl_up(scan, off, kWave);
    if (lane >= off) scan += up;
  }
  if (lane == kWave - 1) s_scan[wave] = scan;
  barrier();

  int wave_off = 0, n_u = 0;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    const int ws = s_scan[w];
    if (w < wave) wave_off += ws;
    n_u += ws;
  }
  if (tid == 0) ulen[group] = n_u;

  if (local > 0) {
    int p = wave_off + scan - local;
    int32_t* guni = uni + int64_t(group) * u_cap;
    uint16_t* gmem16 =
        reinterpret_cast<uint16_t*>(mem32 + int64_t(group) * (u_cap / 2));
    for (int w = w0; w < w1; ++w) {
      const uint32_t m = s_rm32[w];
      if (!m) continue;
      const uint16_t m0 = static_cast<uint16_t>(m & 0xffffu);
      const uint16_t m1 = static_cast<uint16_t>(m >> 16);
      if (m0) {
        guni[p] = 2 * w;
        gmem16[p] = m0;
        ++p;
      }
      if (m1) {
        guni[p] = 2 * w + 1;
        gmem16[p] = m1;
        ++p;
      }
    }
  }
}

// ROWS query rows per group (4, 8 or 16; one membership bit each, uint16).
// Dynamic LDS holds s_bits[smem_words] and s_pre[smem_words] (sized to
// max(words, T / kWave), <= 32 KiB at 131k tokens).
template <int T, int ROWS>
__global__ __launch_bounds__(T) void qsa_union_build_kernel(
    const int32_t* __restrict__ idx, int64_t ld_idx, int rows, int width,
    int32_t* __restrict__ uni, uint32_t* __restrict__ mem32,
    int32_t* __restrict__ ulen, int64_t u_cap, int words, int limit,
    int smem_words) {
  static_assert(T % kWave == 0);
  constexpr int kWaves = T / kWave;
  extern __shared__ uint32_t smem[];
  uint32_t* s_bits = smem;
  int32_t* s_pre = reinterpret_cast<int32_t*>(smem + smem_words);

  const int group = blockIdx.x, tid = threadIdx.x;
  const int lane = tid % kWave, wave = tid / kWave;
  const int r0 = group * ROWS;
  const int r_end = min(ROWS, rows - r0);
  uint32_t* gmem = mem32 + int64_t(group) * (u_cap / 2);

  for (int w = tid; w < words; w += T) s_bits[w] = 0;
  barrier();

  const int width_vec = width & ~3;
  for (int r = 0; r < r_end; ++r) {
    const int32_t* irow = idx + int64_t(r0 + r) * ld_idx;
    for (int c = tid * 4; c < width_vec; c += T * 4) {
      const i32x4_u v = *reinterpret_cast<const i32x4_u*>(irow + c);
      const int t0 = v[0], t1 = v[1], t2 = v[2], t3 = v[3];
      if ((t0 & t1 & t2 & t3) < 0) continue;
      if (uint32_t(t0) < uint32_t(limit) && (t0 & 3) == 0 && t1 == t0 + 1 &&
          t2 == t0 + 2 && t3 == t0 + 3 && t3 < limit) {
        atomicOr(&s_bits[t0 >> 5], 0xFu << (t0 & 31));
      } else {
        if (uint32_t(t0) < uint32_t(limit))
          atomicOr(&s_bits[t0 >> 5], 1u << (t0 & 31));
        if (uint32_t(t1) < uint32_t(limit))
          atomicOr(&s_bits[t1 >> 5], 1u << (t1 & 31));
        if (uint32_t(t2) < uint32_t(limit))
          atomicOr(&s_bits[t2 >> 5], 1u << (t2 & 31));
        if (uint32_t(t3) < uint32_t(limit))
          atomicOr(&s_bits[t3 >> 5], 1u << (t3 & 31));
      }
    }
    const int ct = width_vec + tid;
    if (ct < width) {
      const int t = irow[ct];
      if (uint32_t(t) < uint32_t(limit))
        atomicOr(&s_bits[t >> 5], 1u << (t & 31));
    }
  }
  barrier();

  // Prefix popcount: thread tid owns words [w0, w1).
  const int per = (words + T - 1) / T;
  const int w0 = min(words, tid * per), w1 = min(words, w0 + per);
  int local = 0;
  for (int w = w0; w < w1; ++w) local += __popc(s_bits[w]);

  // In-wave inclusive scan, then a kWaves-element scan via s_pre[0..kWaves-1].
  int scan = local;
#pragma unroll
  for (int off = 1; off < kWave; off <<= 1) {
    const int up = __shfl_up(scan, off, kWave);
    if (lane >= off) scan += up;
  }
  if (lane == kWave - 1) s_pre[wave] = scan;
  barrier();

  int wave_off = 0, n_u = 0;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    const int ws = s_pre[w];
    if (w < wave) wave_off += ws;
    n_u += ws;
  }
  barrier();  // done reading wave totals before writing s_pre[w]

  // Zero only the membership words actually used by this group's union.
  const int mem_words = (n_u + 1) >> 1;
  for (int w = tid; w < mem_words; w += T) gmem[w] = 0;

  int run = wave_off + scan - local;  // exclusive
  for (int w = w0; w < w1; ++w) {
    s_pre[w] = run;
    uint32_t b = s_bits[w];
    int p = run;
    while (b) {
      uni[int64_t(group) * u_cap + p++] = w * 32 + __ffs(b) - 1;
      b &= b - 1;
    }
    run = p;
  }
  if (tid == 0) ulen[group] = n_u;
  // Ensure both LDS s_pre writes (lgkmcnt) and global gmem zeroes (vscnt) are
  // visible across the workgroup before Pass 2 atomics.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_waitcnt(gfx11_waitcnt(0x3f, 0x7, 0));
  __syncthreads();

  if (n_u > 0) {
    auto emit_one = [&](int t, uint32_t rbit) {
      if (uint32_t(t) >= uint32_t(limit)) return;
      const int w = t >> 5;
      const int rank = s_pre[w] + __popc(s_bits[w] & ((1u << (t & 31)) - 1u));
      atomicOr(&gmem[rank >> 1], rbit << (16 * (rank & 1)));
    };
    for (int r = 0; r < r_end; ++r) {
      const int32_t* irow = idx + int64_t(r0 + r) * ld_idx;
      const uint32_t rbit = 1u << r;
      const uint32_t rpair = rbit | (rbit << 16);
      for (int c = tid * 4; c < width_vec; c += T * 4) {
        const i32x4_u v = *reinterpret_cast<const i32x4_u*>(irow + c);
        const int t0 = v[0], t1 = v[1], t2 = v[2], t3 = v[3];
        if ((t0 & t1 & t2 & t3) < 0) continue;
        if (uint32_t(t0) < uint32_t(limit) && (t0 & 3) == 0 && t1 == t0 + 1 &&
            t2 == t0 + 2 && t3 == t0 + 3 && t3 < limit) {
          const int w = t0 >> 5;
          const int rank =
              s_pre[w] + __popc(s_bits[w] & ((1u << (t0 & 31)) - 1u));
          if ((rank & 1) == 0) {
            atomicOr(&gmem[rank >> 1], rpair);
            atomicOr(&gmem[(rank >> 1) + 1], rpair);
          } else {
            atomicOr(&gmem[rank >> 1], rbit << 16);
            atomicOr(&gmem[(rank >> 1) + 1], rpair);
            atomicOr(&gmem[(rank >> 1) + 2], rbit);
          }
        } else {
          emit_one(t0, rbit);
          emit_one(t1, rbit);
          emit_one(t2, rbit);
          emit_one(t3, rbit);
        }
      }
      const int ct = width_vec + tid;
      if (ct < width) emit_one(irow[ct], rbit);
    }
  }
}

// Wave pair p covers head group p % (G / 4) of rows 4 * (p / (G / 4)) ..+3.
// F16: read K/V from the compact [token][kv_heads * 256] fp16 arrays that
// qsa_kv_to_f16 builds (dense rows, no page math) and run the WMMAs and P in
// fp16 instead of bf16.
// COAL_V: map 8 consecutive lanes to 128 contiguous bytes of the same V key
// (4 keys per wave, bijected so their half-tile-padded s_vt writes hit 32
// distinct LDS banks with zero bank conflicts).
// STAGE_KV: alias s_k and s_vt in one LDS union so BN=32, ROWS=8 fits in
// 28.6 KiB (3-4 WGs/WGP = 6-8 waves/EU) with K/V fetches overlapped across
// PV / QK WMMAs.
template <int D, int G, int BN, int ROWS, typename XT, bool F16 = false,
          bool COAL_V = false, bool STAGE_KV = false>
__device__ __forceinline__ void qsa_union_attn_impl(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const int32_t* __restrict__ uni, const uint16_t* __restrict__ mem,
    const int32_t* __restrict__ ulen, const int32_t* __restrict__ bt, int rows,
    int64_t u_cap, int block_size, int64_t sq_t, int64_t sq_h, int64_t so_t,
    int64_t so_h, int64_t sk_b, int64_t sk_s, int64_t sk_h, int64_t sv_b,
    int64_t sv_s, int64_t sv_h, float scale_log2, int kv_width) {
  constexpr int kHalf = 128, W = D / kHalf;  // waves per head group (2)
  constexpr int HG = G / 4;                  // head groups of 4 heads
  constexpr int HPB = HG * (ROWS / 4);       // wave pairs
  constexpr int kThreads = HPB * W * kWave;
  constexpr int kPK = D + 8;                 // K tile [key][d] pitch
  constexpr int kPV = BN + 8;                // V^T tile [d][key] pitch
  // COAL_V adds 8 uint16 (16 B = 4 banks) after each 8-row half-tile of s_vt
  // so 8 lanes x 4 keys/wave write 32 distinct banks and load_frag_bf16 stays
  // 16-byte aligned and conflict-free.
  constexpr int kHT = COAL_V ? (8 * kPV + 8) : (8 * kPV);
  constexpr int NS = BN / 16;
  constexpr int kKSize = BN * kPK;
  constexpr int kVTSize = (D / 8) * kHT;
  constexpr int kKVSize =
      STAGE_KV ? (kKSize > kVTSize ? kKSize : kVTSize) : (kKSize + kVTSize);
  static_assert(BN == 16 || BN == 32);
  static_assert(kThreads >= BN);

  __shared__ __attribute__((aligned(16))) uint16_t s_kv[kKVSize];
  uint16_t* s_k = s_kv;
  uint16_t* s_vt = STAGE_KV ? s_kv : (s_kv + kKSize);
  // Cross-wave partial scores; 16-byte aligned for vectorized uint4 exchange.
  __shared__ __attribute__((aligned(16))) XT s_x[W * HPB][NS][kWave][8];
  __shared__ __attribute__((aligned(16))) uint16_t s_mem[BN];

  const int kvh = blockIdx.x, group = blockIdx.y;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int pair = wave / W, half = wave % W, lo = lane % 16, hi = lane / 16;
  // Column lo: row 4 * (pair / HG) + lo / 4 of the group, head lo % 4 of
  // head group pair % HG.
  const int r = 4 * (pair / HG) + (lo >> 2);
  const int row = group * ROWS + r;
  const bool row_ok = row < rows;
  const int safe_row = row_ok ? row : rows - 1;
  const int h = kvh * G + (pair % HG) * 4 + (lo & 3);
  const int n_keys = ulen[group];
  const int32_t* guni = uni + int64_t(group) * u_cap;
  const uint16_t* gmem = mem + int64_t(group) * u_cap;
  // Bit mask matching this lane's (row r, key parity hi) inside a packed
  // uint32 pair of s_mem entries.
  const uint32_t r_mask = row_ok ? (1u << (r + hi * 16)) : 0u;
  const int vt_lane_off =
      (half * (kHalf / 8) + (lo >> 3)) * kHT + (lo & 7) * kPV;

  const uint8_t* kc_h = reinterpret_cast<const uint8_t*>(kc + int64_t(kvh) * D);
  const uint8_t* vc_h = reinterpret_cast<const uint8_t*>(vc + int64_t(kvh) * D);
  const uint32_t kv_stride_b = uint32_t(kv_width) * 2u;

  bf16x16 qf[kHalf / 16];
  {
    const uint16_t* qrow = q + int64_t(safe_row) * sq_t + h * sq_h + half * kHalf;
#pragma unroll
    for (int kk = 0; kk < kHalf / 16; ++kk) {
      qf[kk] = load_frag_bf16(qrow + kk * 16, 0, 0);
      if constexpr (F16) {
        // bf16 -> fp16, exact for these magnitudes; done once per block.
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const _Float16 hv = static_cast<_Float16>(
              __uint_as_float(uint32_t(uint16_t(qf[kk][i])) << 16));
          qf[kk][i] = static_cast<short>(__builtin_bit_cast(uint16_t, hv));
        }
      }
    }
  }
  f32x8 o_acc[kHalf / 16];
#pragma unroll
  for (int i = 0; i < kHalf / 16; ++i) o_acc[i] = f32x8{};
  float m_run = -INFINITY, l_run = 0.f;
  // bf16 rounds into the high half of each word, fp16 into the low half.
  const uint32_t p_sel = F16 ? (hi ? 0x01000504u : 0x05040100u)
                             : (hi ? 0x03020706u : 0x07060302u);

  constexpr int kChunks = BN * D / 8;
  constexpr int kLoads = (kChunks + kThreads - 1) / kThreads;
  constexpr bool kFullGrid = (kChunks % kThreads) == 0;
  uint4 rk[kLoads], rv[kLoads];
  uint16_t rm = 0;

  auto v_coord = [](int ch, int& voff, int& vd) {
    if constexpr (COAL_V) {
      const int lane8 = ch & 7;
      const int raw_v = (ch >> 3) & (BN - 1);
      const int q_quarter = ch >> (BN == 32 ? 8 : 7);
      voff = ((raw_v & 3) << 1) | ((raw_v >> 2) & 1) | (raw_v & ~7);
      vd = ((q_quarter << 3) | lane8) << 3;
    } else {
      voff = ch % BN;
      vd = (ch / BN) * 8;
    }
  };

  auto fetch_k = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int ch = tid + i * kThreads;
      uint4 xk = {};
      if (kFullGrid || ch < kChunks) {
        const int koff = ch / (D / 8), kd = (ch % (D / 8)) * 8;
        const int ki = k0 + koff;
        if (ki < n_keys) {
          const int t = guni[ki];
          if constexpr (F16) {
            xk = *reinterpret_cast<const uint4*>(
                kc_h + uint32_t(t) * kv_stride_b + uint32_t(kd * 2));
          } else {
            const int64_t a = int64_t(bt[t / block_size]) * sk_b +
                              int64_t(t % block_size) * sk_s + kvh * sk_h + kd;
            xk = *reinterpret_cast<const uint4*>(kc + a);
          }
        }
      }
      rk[i] = xk;
    }
    if (tid < BN) rm = (k0 + tid < n_keys) ? gmem[k0 + tid] : 0;
  };

  auto fetch_v = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int ch = tid + i * kThreads;
      uint4 xv = {};
      if (kFullGrid || ch < kChunks) {
        int voff, vd;
        v_coord(ch, voff, vd);
        const int vi = k0 + voff;
        if (vi < n_keys) {
          const int t = guni[vi];
          if constexpr (F16) {
            xv = *reinterpret_cast<const uint4*>(
                vc_h + uint32_t(t) * kv_stride_b + uint32_t(vd * 2));
          } else {
            const int64_t a = int64_t(bt[t / block_size]) * sv_b +
                              int64_t(t % block_size) * sv_s + kvh * sv_h + vd;
            xv = *reinterpret_cast<const uint4*>(vc + a);
          }
        }
      }
      rv[i] = xv;
    }
  };

  auto store_k = [&]() {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int ch = tid + i * kThreads;
      if (kFullGrid || ch < kChunks) {
        const int kkey = ch / (D / 8), kd = (ch % (D / 8)) * 8;
        *reinterpret_cast<uint4*>(s_k + kkey * kPK + kd) = rk[i];
      }
    }
    if (tid < BN) s_mem[tid] = rm;
  };

  auto store_v = [&]() {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int ch = tid + i * kThreads;
      if (kFullGrid || ch < kChunks) {
        int vkey, vd;
        v_coord(ch, vkey, vd);
        const uint32_t w[4] = {rv[i].x, rv[i].y, rv[i].z, rv[i].w};
        uint16_t* dst = s_vt + (vd >> 3) * kHT + vkey;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          dst[(2 * e) * kPV] = static_cast<uint16_t>(w[e] & 0xffffu);
          dst[(2 * e + 1) * kPV] = static_cast<uint16_t>(w[e] >> 16);
        }
      }
    }
  };

  const int n_steps = (n_keys + BN - 1) / BN;
  if (n_steps > 0) {
    fetch_k(0);
    if constexpr (!STAGE_KV) fetch_v(0);
  }
  for (int step = 0; step < n_steps; ++step) {
    const int k0 = step * BN;
    barrier();  // previous step is done with s_k / s_vt / s_x / s_mem
    store_k();
    if constexpr (!STAGE_KV) store_v();
    barrier();
    if constexpr (STAGE_KV) {
      fetch_v(k0);
    } else if (step + 1 < n_steps) {
      fetch_k(k0 + BN);
      fetch_v(k0 + BN);
    }

    // Skip QK/softmax/PV for a 4-row wave pair when none of its 4 rows
    // selected any key in this BN-key tile. Both waves of a pair evaluate the
    // exact same wave-uniform mask, and all waves still hit every barrier.
    bool pair_active = true;
    const uint4* m4 = reinterpret_cast<const uint4*>(s_mem);
    if constexpr (ROWS > 4) {
      uint32_t b = 0;
#pragma unroll
      for (int k = 0; k < 2 * NS; ++k)
        b |= m4[k].x | m4[k].y | m4[k].z | m4[k].w;
      pair_active = ((b | (b >> 16)) & (0xFu << (4 * (pair / HG)))) != 0;
    }

    f32x8 s[NS];
    if (pair_active) {
#pragma unroll
      for (int j = 0; j < NS; ++j) {
        s[j] = f32x8{};
#pragma unroll
        for (int kk = 0; kk < kHalf / 16; ++kk) {
          const bf16x16 kf =
              load_frag_bf16(s_k + j * 16 * kPK + half * kHalf + kk * 16, kPK, lane);
          s[j] = F16 ? wmma_f16(kf, qf[kk], s[j]) : wmma_bf16(kf, qf[kk], s[j]);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) s[j][e] *= scale_log2;
      }
#pragma unroll
      for (int j = 0; j < NS; ++j) {
        if constexpr (sizeof(XT) == 2) {
          union {
            f16x8 h;
            uint4 u;
          } pk;
#pragma unroll
          for (int e = 0; e < 8; ++e) pk.h[e] = static_cast<_Float16>(s[j][e]);
          *reinterpret_cast<uint4*>(s_x[wave][j][lane]) = pk.u;
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) s_x[wave][j][lane][e] = static_cast<XT>(s[j][e]);
        }
      }
    }
    barrier();  // s_x visible (and for STAGE_KV, all waves done reading s_k)

    if constexpr (STAGE_KV) {
      store_v();
      barrier();  // s_vt visible
      if (step + 1 < n_steps) fetch_k(k0 + BN);
    }

    if (pair_active) {
      // Element e of subtile j is union entry k0 + 16 j + 2 e + hi.
      float m_loc = -INFINITY;
#pragma unroll
      for (int j = 0; j < NS; ++j) {
        const uint4 ma = m4[2 * j], mb = m4[2 * j + 1];
        const uint32_t mw[8] = {ma.x, ma.y, ma.z, ma.w, mb.x, mb.y, mb.z, mb.w};
        union {
          uint4 u;
          f16x8 h;
        } upk = {};
        if constexpr (sizeof(XT) == 2 && W == 2) {
          upk.u = *reinterpret_cast<const uint4*>(
              s_x[pair * W + (half ^ 1)][j][lane]);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float v = s[j][e];
          if constexpr (sizeof(XT) == 2 && W == 2) {
            v += static_cast<float>(upk.h[e]);
          } else {
#pragma unroll
            for (int o = 1; o < W; ++o)
              v += static_cast<float>(s_x[pair * W + (half + o) % W][j][lane][e]);
          }
          s[j][e] = (mw[e] & r_mask) ? v : -INFINITY;
          m_loc = fmaxf(m_loc, s[j][e]);
        }
      }
      m_loc = fmaxf(m_loc, swap_half(m_loc));
      const float m_new = fmaxf(m_run, m_loc);
      const float m_ref = m_new == -INFINITY ? 0.f : m_new;
      const float alpha = __builtin_amdgcn_exp2f(m_run - m_ref);
      if (__any(alpha != 1.f)) {
#pragma unroll
        for (int dt = 0; dt < kHalf / 16; ++dt)
#pragma unroll
          for (int e = 0; e < 8; ++e) o_acc[dt][e] *= alpha;
      }
      float l_loc = 0.f;
#pragma unroll
      for (int j = 0; j < NS; ++j) {
        bf16x16 pf;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float p = __builtin_amdgcn_exp2f(s[j][e] - m_ref);
          l_loc += p;
          const uint32_t mine = F16 ? f16_bits(p) : round_bf16_hi(p);
          const uint32_t other = swap_half(mine);
          const uint32_t pk = __builtin_amdgcn_perm(other, mine, p_sel);
          pf[2 * e] = static_cast<short>(pk & 0xffffu);
          pf[2 * e + 1] = static_cast<short>(pk >> 16);
        }
#pragma unroll
        for (int dt = 0; dt < kHalf / 16; ++dt) {
          const bf16x16 vf = load_frag_bf16(
              s_vt + vt_lane_off + dt * (2 * kHT) + j * 16, 0, 0);
          o_acc[dt] = F16 ? wmma_f16(vf, pf, o_acc[dt]) : wmma_bf16(vf, pf, o_acc[dt]);
        }
      }
      l_loc += swap_half(l_loc);
      l_run = l_run * alpha + l_loc;
      m_run = m_new;
    }
  }

  // O^T[d][column lo]: element e of tile dt is d = dt*16 + 2e + hi. A row
  // that selected nothing gets zeros, like the Triton kernel.
  if (row_ok) {
    const float inv = l_run > 0.f ? 1.f / l_run : 0.f;
    uint16_t* orow = out + int64_t(row) * so_t + h * so_h + half * kHalf;
#pragma unroll
    for (int dt = 0; dt < kHalf / 16; ++dt)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        orow[dt * 16 + 2 * e + hi] =
            static_cast<uint16_t>(pack_bf16x2(o_acc[dt][e] * inv, 0.f) & 0xffffu);
  }
}

template <int D, int G, int BN, int ROWS, typename XT, bool F16 = false,
          bool COAL_V = false, bool STAGE_KV = false>
__global__ __launch_bounds__((G / 4) * (ROWS / 4) * (D / 128) * kWave)
__attribute__((amdgpu_waves_per_eu(8))) void qsa_union_attn_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const int32_t* __restrict__ uni, const uint16_t* __restrict__ mem,
    const int32_t* __restrict__ ulen, const int32_t* __restrict__ bt, int rows,
    int64_t u_cap, int block_size, int64_t sq_t, int64_t sq_h, int64_t so_t,
    int64_t so_h, int64_t sk_b, int64_t sk_s, int64_t sk_h, int64_t sv_b,
    int64_t sv_s, int64_t sv_h, float scale_log2, int kv_width) {
  qsa_union_attn_impl<D, G, BN, ROWS, XT, F16, COAL_V, STAGE_KV>(
      out, q, kc, vc, uni, mem, ulen, bt, rows, u_cap, block_size, sq_t, sq_h,
      so_t, so_h, sk_b, sk_s, sk_h, sv_b, sv_s, sv_h, scale_log2, kv_width);
}

// 4-8 waves/EU: ROWS=4 (small WG, max 5 WGs/WGP) and BN=32, ROWS=16 (53 KiB
// LDS, 1-2 WGs/WGP, full 256 VGPRs at 4 waves/EU without spilling).
template <int D, int G, int BN, int ROWS, typename XT, bool F16 = false,
          bool COAL_V = false, bool STAGE_KV = false>
__global__ __launch_bounds__((G / 4) * (ROWS / 4) * (D / 128) * kWave)
__attribute__((amdgpu_waves_per_eu(4, 8))) void qsa_union_attn_kernel_w48(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const int32_t* __restrict__ uni, const uint16_t* __restrict__ mem,
    const int32_t* __restrict__ ulen, const int32_t* __restrict__ bt, int rows,
    int64_t u_cap, int block_size, int64_t sq_t, int64_t sq_h, int64_t so_t,
    int64_t so_h, int64_t sk_b, int64_t sk_s, int64_t sk_h, int64_t sv_b,
    int64_t sv_s, int64_t sv_h, float scale_log2, int kv_width) {
  qsa_union_attn_impl<D, G, BN, ROWS, XT, F16, COAL_V, STAGE_KV>(
      out, q, kc, vc, uni, mem, ulen, bt, rows, u_cap, block_size, sq_t, sq_h,
      so_t, so_h, sk_b, sk_s, sk_h, sv_b, sv_s, sv_h, scale_log2, kv_width);
}

// 6-8 waves/EU: ROWS=8 with <= 29 KiB LDS (3-4 WGs/WGP = 6-8 waves/EU, full
// 256 VGPRs at 6 waves/EU on gfx11 without spilling).
template <int D, int G, int BN, int ROWS, typename XT, bool F16 = false,
          bool COAL_V = false, bool STAGE_KV = false>
__global__ __launch_bounds__((G / 4) * (ROWS / 4) * (D / 128) * kWave)
__attribute__((amdgpu_waves_per_eu(6, 8))) void qsa_union_attn_kernel_w68(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const int32_t* __restrict__ uni, const uint16_t* __restrict__ mem,
    const int32_t* __restrict__ ulen, const int32_t* __restrict__ bt, int rows,
    int64_t u_cap, int block_size, int64_t sq_t, int64_t sq_h, int64_t so_t,
    int64_t so_h, int64_t sk_b, int64_t sk_s, int64_t sk_h, int64_t sv_b,
    int64_t sv_s, int64_t sv_h, float scale_log2, int kv_width) {
  qsa_union_attn_impl<D, G, BN, ROWS, XT, F16, COAL_V, STAGE_KV>(
      out, q, kc, vc, uni, mem, ulen, bt, rows, u_cap, block_size, sq_t, sq_h,
      so_t, so_h, sk_b, sk_s, sk_h, sv_b, sv_s, sv_h, scale_log2, kv_width);
}

template <int G, bool F16, bool COAL_V = false>
auto pick_attn_kernel(int rows_per) {
  constexpr int D = 256, BN = 16;
  if (rows_per == 4)
    return qsa_union_attn_kernel_w48<D, G, BN, 4, _Float16, F16, COAL_V, false>;
  if (rows_per == 8)
    return qsa_union_attn_kernel<D, G, BN, 8, _Float16, F16, COAL_V, false>;
  return qsa_union_attn_kernel<D, G, BN, 16, _Float16, F16, COAL_V, false>;
}

}  // namespace

// out, q: [rows, Hq, 256] bf16 (last dim contiguous), Hq = 12 * Hkv (Flash-Next)
// or 8 * Hkv (Qwen4-35B-A3B);
// key_cache / value_cache: [num_blocks, block_size, Hkv, 256] bf16 views, or
// int8 views of an int8_per_token_head cache with k_scale / v_scale fp32
// [num_blocks, block_size, Hkv] (dequantized into the compact fp16 copy, so
// compact_tokens must be the request's length);
// indices: [rows, width] int32 request-relative token positions, -1 padded;
// block_table: [max_blocks] int32 of the one request. Positions must be below
// 131072 (the union bitmap); the caller keeps longer requests on Triton.
void qsa_union_attn_bf16(torch::Tensor& out, const torch::Tensor& q,
                         const torch::Tensor& key_cache,
                         const torch::Tensor& value_cache,
                         const torch::Tensor& indices,
                         const torch::Tensor& block_table,
                         int64_t compact_tokens,
                         const std::optional<torch::Tensor>& k_scale,
                         const std::optional<torch::Tensor>& v_scale) {
  const auto ktype = key_cache.scalar_type();
  const auto vtype = value_cache.scalar_type();
  const bool k8v4 = (ktype == at::kChar && vtype == at::kByte);
  const bool int8 = (ktype == at::kChar && vtype == at::kChar);
  const bool fp8 = ktype == at::kFloat8_e4m3fn || ktype == at::kFloat8_e4m3fnuz;
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 &&
                  (k8v4 || (vtype == ktype && (int8 || fp8 || ktype == at::kBFloat16))),
              "qsa_union_attn_bf16: bf16 q and out, bf16, int8, fp8, or k8v4 caches");
  TORCH_CHECK(!(k8v4 || int8 || fp8) || compact_tokens > 0,
              "a quantized cache goes through the compact fp16 copy: pass its tokens");
  TORCH_CHECK(indices.scalar_type() == at::kInt && block_table.scalar_type() == at::kInt,
              "int32 indices and block table");
  TORCH_CHECK(q.dim() == 3 && q.size(2) == 256 && q.stride(2) == 1 && out.stride(2) == 1,
              "q / out must be [rows, Hq, 256] with contiguous head_dim");
  TORCH_CHECK(key_cache.dim() == 4 && key_cache.size(3) == 256 &&
                  value_cache.size(3) == (k8v4 ? 128 : 256) &&
                  key_cache.stride(3) == 1 && value_cache.stride(3) == 1,
              "caches must be [blocks, block_size, Hkv, 256] (or 128 for k8v4 V)");
  const int64_t rows = q.size(0), hkv = key_cache.size(2);
  TORCH_CHECK(q.size(1) == 12 * hkv || q.size(1) == 8 * hkv, "GQA 12 or 8 only, got ",
              q.size(1), "/", hkv);
  TORCH_CHECK(indices.dim() == 2 && indices.size(0) == rows && indices.stride(1) == 1,
              "indices must be [rows, width]");
  TORCH_CHECK(block_table.dim() == 1 && block_table.stride(0) == 1, "block table 1-D");
  const int block_size = int(key_cache.size(1));
  const int64_t capacity = block_table.size(0) * int64_t(block_size);
  const int64_t max_pos = std::min<int64_t>(
      compact_tokens > 0 ? std::min<int64_t>(capacity, compact_tokens) : capacity,
      int64_t(kMaxWords) * 32);
  const int words = int((max_pos + 31) / 32);
  if (rows == 0) return;
  const int width = int(indices.size(1));
  constexpr int D = 256;
  const int G = q.size(1) == 8 * hkv ? 8 : 12;
  const bool f16 = compact_tokens > 0;
  const int kv_width = int(hkv * D);
  TORCH_CHECK(!f16 || int64_t(compact_tokens) * kv_width * 2 < (int64_t(1) << 32),
              "compact fp16 KV exceeds 4 GiB");

  // STRIX_QSA_UNION_CFG: 0..4 (default 3 on Qwen4 G=8 F16 unless STRIX_QSA_UNION_ROWS
  // is explicitly set, else 0; 2..4 specialize G=8 F16).
  // STRIX_QSA_UNION_ROWS: 4, 8 or 16 (unset / 0 = auto; overridden by explicit cfg 2..4).
  const char* env_cfg = std::getenv("STRIX_QSA_UNION_CFG");
  const char* env_rows = std::getenv("STRIX_QSA_UNION_ROWS");
  const int req_rows = (env_rows && *env_rows) ? std::atoi(env_rows) : 0;
  const bool has_req_rows = (req_rows == 4 || req_rows == 8 || req_rows == 16);
  const int def_cfg = (G == 8 && f16 && !has_req_rows) ? 3 : 0;
  const int raw_cfg = (env_cfg && *env_cfg) ? std::atoi(env_cfg) : def_cfg;
  const int cfg = (raw_cfg >= 0 && raw_cfg <= 4) ? raw_cfg : def_cfg;
  int rows_per = has_req_rows ? req_rows : 16;
  if (G == 8 && f16) {
    if (cfg == 2) rows_per = 16;
    else if (cfg == 3 || cfg == 4) rows_per = 8;
  }

  const int groups = int((rows + rows_per - 1) / rows_per);
  const int64_t u_cap =
      (std::min<int64_t>(int64_t(rows_per) * width, max_pos) + 3) / 4 * 4;
  auto opts = q.options();
  auto uni = at::empty({groups, u_cap}, opts.dtype(at::kInt));
  auto mem = at::empty({groups, u_cap}, opts.dtype(at::kShort));
  auto ulen = at::empty({groups}, opts.dtype(at::kInt));
  auto stream = at::hip::getCurrentHIPStream();
  constexpr int TB = 256;
  if (max_pos <= kDenseMaxPos) {
    const int half_words = int((max_pos + 1) >> 1);
    const size_t smem_bytes = size_t(half_words + TB / kWave) * sizeof(uint32_t);
    auto build_dense = rows_per == 4   ? qsa_union_build_dense_kernel<TB, 4>
                       : rows_per == 8 ? qsa_union_build_dense_kernel<TB, 8>
                                       : qsa_union_build_dense_kernel<TB, 16>;
    build_dense<<<groups, TB, smem_bytes, stream>>>(
        indices.data_ptr<int32_t>(), indices.stride(0), int(rows), width,
        uni.data_ptr<int32_t>(), reinterpret_cast<uint32_t*>(mem.data_ptr()),
        ulen.data_ptr<int32_t>(), u_cap, int(max_pos));
  } else {
    const int smem_words = std::max(words, TB / kWave);
    const size_t smem_bytes = size_t(2) * smem_words * sizeof(uint32_t);
    auto build = rows_per == 4   ? qsa_union_build_kernel<TB, 4>
                 : rows_per == 8 ? qsa_union_build_kernel<TB, 8>
                                 : qsa_union_build_kernel<TB, 16>;
    build<<<groups, TB, smem_bytes, stream>>>(
        indices.data_ptr<int32_t>(), indices.stride(0), int(rows), width,
        uni.data_ptr<int32_t>(), reinterpret_cast<uint32_t*>(mem.data_ptr()),
        ulen.data_ptr<int32_t>(), u_cap, words, int(max_pos), smem_words);
  }
  const float scale_log2 = 1.4426950408889634f / 16.f;  // log2(e) / sqrt(256)
  // compact_tokens > 0: convert this layer's visible K/V to compact fp16
  // (qsa_kv_to_f16) and read the gather from there.
  at::Tensor k16, v16;
  const void* ksrc = key_cache.data_ptr();
  const void* vsrc = value_cache.data_ptr();
  if (f16) {
    auto half_opts = q.options().dtype(at::kHalf);
    k16 = at::empty({compact_tokens * kv_width}, half_opts);
    v16 = at::empty({compact_tokens * kv_width}, half_opts);
    qsa_kv_to_f16(k16, v16, key_cache, value_cache, block_table, compact_tokens,
                  k_scale, v_scale);
    ksrc = k16.data_ptr();
    vsrc = v16.data_ptr();
  }

  auto launch = [&](auto kernel) {
    kernel<<<dim3(hkv, groups), (G / 4) * (rows_per / 4) * (D / 128) * kWave, 0, stream>>>(
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        reinterpret_cast<const uint16_t*>(q.data_ptr()),
        reinterpret_cast<const uint16_t*>(ksrc),
        reinterpret_cast<const uint16_t*>(vsrc),
        uni.data_ptr<int32_t>(), reinterpret_cast<const uint16_t*>(mem.data_ptr()),
        ulen.data_ptr<int32_t>(),
        block_table.data_ptr<int32_t>(), int(rows), u_cap, block_size, q.stride(0),
        q.stride(1), out.stride(0), out.stride(1), key_cache.stride(0),
        key_cache.stride(1), key_cache.stride(2), value_cache.stride(0),
        value_cache.stride(1), value_cache.stride(2), scale_log2, kv_width);
  };

  if (G == 8 && f16) {
    if (cfg == 1) {
      launch(pick_attn_kernel<8, true, true>(rows_per));
    } else if (cfg == 2) {
      launch(qsa_union_attn_kernel_w48<D, 8, 32, 16, _Float16, true, true, false>);
    } else if (cfg == 3) {
      launch(qsa_union_attn_kernel_w68<D, 8, 32, 8, _Float16, true, true, true>);
    } else if (cfg == 4) {
      launch(qsa_union_attn_kernel_w68<D, 8, 16, 8, _Float16, true, true, false>);
    } else {
      launch(pick_attn_kernel<8, true, false>(rows_per));
    }
  } else if (G == 8) {
    launch(pick_attn_kernel<8, false, false>(rows_per));
  } else if (f16) {
    launch(cfg == 1 ? pick_attn_kernel<12, true, true>(rows_per)
                    : pick_attn_kernel<12, true, false>(rows_per));
  } else {
    launch(pick_attn_kernel<12, false, false>(rows_per));
  }
}

}  // namespace strix
