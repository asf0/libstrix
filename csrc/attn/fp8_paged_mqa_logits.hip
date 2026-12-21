// SPDX-License-Identifier: GPL-3.0-only
// Mistral Large 5 / NemoChonk sparse-indexer paged FP8 MQA logits for decode
// and MTP verify (replacing Triton's _fp8_paged_mqa_logits_decode_kernel on
// gfx1151 wave32):
//
//   out[row, pos] = sum_{h} relu(q[b, n, h] . k[pos]) * w[row, h] * scale[pos]
//                   for 0 <= pos < seq_len
//
// where row = b * NEXT_N + n, seq_len is context_lens[row] (ctx_per_row) or
// context_lens[b] - NEXT_N + n + 1, clamped to [0, max_model_len]. Positions
// >= seq_len are never written (matching Triton's mask_pos store contract).
//
// The paged KV cache uses the block-flat NORMAL layout: each physical block
// stores [block_size * D] e4m3 value bytes followed by [block_size] fp32
// per-key scales, with block_size a multiple of 64 so every 64-key tile sits
// inside a single physical page.
//
// One 256-thread (8 wave32) CTA processes one (row, split) pair, striding
// across KV tiles by n_splits * 64. Nonzero-weight heads are compacted via
// wave ballot (NemoChonk-Nano pads H=32 with 28 zero-weight heads). When
// D == 128 and <= 8 heads are active, decoded Q is staged once in conflict-free
// LDS (s_q[8][2][32]) and each warp streams 8 keys with coalesced 128-byte
// uint32_t reads and v_dot2_f32_bf16. CUDA-graph safe: single launch, no sync,
// no dynamic allocation.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kBlockKV = 64;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWave;  // 8 wave32
constexpr int kMaxHeads = 256;
constexpr int kFastHeads = 8;

typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2_bf16(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a),
                                         __builtin_bit_cast(bf16x2, b), c,
                                         false);
}

__device__ __forceinline__ uint32_t fp8_pair_half_bits(uint32_t q) {
  return ((q & 0x7Fu) << 7) | ((q & 0x80u) << 8) | ((q & 0x7F00u) << 15) |
         ((q & 0x8000u) << 16);
}

// Four e4m3 bytes -> two bf16 pairs holding value / 2^8 (exact, subnormals
// included). Both q and k go through it, so the bf16 dot product is the true
// dot / 2^16; scaling the final output by scale * 65536.0f recovers the exact
// product in one multiply.
__device__ __forceinline__ void e4m3x4_bf16(uint32_t q, uint32_t& lo,
                                            uint32_t& hi) {
  const uint32_t l = fp8_pair_half_bits(q), h = fp8_pair_half_bits(q >> 16);
  const __half2 a = *reinterpret_cast<const __half2*>(&l);
  const __half2 b = *reinterpret_cast<const __half2*>(&h);
  lo = __builtin_amdgcn_perm(__float_as_uint(__half2float(a.y)),
                             __float_as_uint(__half2float(a.x)), 0x07060302u);
  hi = __builtin_amdgcn_perm(__float_as_uint(__half2float(b.y)),
                             __float_as_uint(__half2float(b.x)), 0x07060302u);
}

__device__ __forceinline__ uint32_t load_u32_maybe_unaligned(const uint8_t* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)
    return *reinterpret_cast<const uint32_t*>(p);
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
         (uint32_t(p[3]) << 24);
}

struct PagedMqaArgs {
  float* __restrict__ out;
  const uint8_t* __restrict__ q;
  const uint8_t* __restrict__ kv;
  const float* __restrict__ w;
  const int32_t* __restrict__ ctx_lens;
  const int32_t* __restrict__ bt;
  int64_t out_s0;
  int64_t q_s0, q_s1, q_s2;
  int64_t kv_s0;
  int64_t scale_byte_off;
  int64_t w_s0;
  int64_t bt_s0;
  int next_n;
  int H;
  int D;
  int block_size;
  int max_blocks;
  int max_model_len;
  int n_splits;
  bool ctx_per_row;
  bool q_aligned4;
  bool kv_aligned16;
};

__device__ __forceinline__ float sum8(float x) {
  x += __shfl_xor(x, 4);
  x += __shfl_xor(x, 2);
  x += __shfl_xor(x, 1);
  return x;
}

__device__ __forceinline__ void load_e4m3x16_to_bf16(const uint8_t* ptr,
                                                     bool aligned16,
                                                     bool aligned4,
                                                     uint32_t out[8]) {
  uint32_t w0, w1, w2, w3;
  if (aligned16) {
    const uint4 v = *reinterpret_cast<const uint4*>(ptr);
    w0 = v.x;
    w1 = v.y;
    w2 = v.z;
    w3 = v.w;
  } else if (aligned4) {
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(ptr);
    w0 = p4[0];
    w1 = p4[1];
    w2 = p4[2];
    w3 = p4[3];
  } else {
    w0 = load_u32_maybe_unaligned(ptr);
    w1 = load_u32_maybe_unaligned(ptr + 4);
    w2 = load_u32_maybe_unaligned(ptr + 8);
    w3 = load_u32_maybe_unaligned(ptr + 12);
  }
  e4m3x4_bf16(w0, out[0], out[1]);
  e4m3x4_bf16(w1, out[2], out[3]);
  e4m3x4_bf16(w2, out[4], out[5]);
  e4m3x4_bf16(w3, out[6], out[7]);
}

// Fast wave32 kernel for D == 128, 1 <= kNextN <= 4:
// - Groups all kNextN queries of sequence b into one CTA so MTP verify reads
//   the paged KV cache once instead of kNextN times.
// - 8 lanes/key (uint4 16-byte loads) -> 4 keys/wave, 32 keys/iter across 8
//   waves, 3-shuffle sum8 reduction, coalesced LDS tile output stores.
// - When kNextN == 1 and <= 4 active heads, Q stays in VGPRs (zero LDS reads
//   in the inner loop). When na > 4, falls back cleanly inside the CTA (no
//   host sync, CUDA-graph safe).
template <int kNextN>
__global__ __launch_bounds__(kThreads) void fp8_paged_mqa_logits_fast4_kernel(
    const PagedMqaArgs p) {
  static_assert(kNextN >= 1 && kNextN <= 4);
  __shared__ int s_wc[kWarps];
  __shared__ int s_ah[kMaxHeads];
  __shared__ float s_aw[kNextN][kMaxHeads];
  __shared__ int s_na;
  __shared__ float s_scale[kBlockKV];
  __shared__ float s_out[kNextN][kBlockKV];
  __shared__ uint32_t s_q[kNextN > 1 ? kNextN : 1][kFastHeads / 2][8][8];

  const int b = blockIdx.x;
  const int split = blockIdx.y;
  int seq_lens[kNextN];
  int max_seq_len = 0;
#pragma unroll
  for (int n = 0; n < kNextN; ++n) {
    const int row = b * kNextN + n;
    int sl = p.ctx_per_row ? p.ctx_lens[row]
                           : (p.ctx_lens[b] - kNextN + n + 1);
    if (sl < 0) sl = 0;
    if (sl > p.max_model_len) sl = p.max_model_len;
    seq_lens[n] = sl;
    if (sl > max_seq_len) max_seq_len = sl;
  }
  if (split * kBlockKV >= max_seq_len) return;

  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid >> 5;
  const int tile_stride = p.n_splits * kBlockKV;

  // Compact union of nonzero-weight heads across n = 0..kNextN-1.
  float w_vals[kNextN];
  bool nz = false;
  if (tid < p.H) {
#pragma unroll
    for (int n = 0; n < kNextN; ++n) {
      const float wv = p.w[int64_t(b * kNextN + n) * p.w_s0 + tid];
      w_vals[n] = wv;
      nz = nz || (wv != 0.0f);
    }
  } else {
#pragma unroll
    for (int n = 0; n < kNextN; ++n) w_vals[n] = 0.0f;
  }
  const uint64_t mask = __ballot(nz);
  if (lane == 0) s_wc[wave] = __popcll(mask);
  barrier();

  int off = 0;
#pragma unroll
  for (int i = 0; i < kWarps; ++i)
    if (i < wave) off += s_wc[i];
  if (nz) {
    const int rank = __popcll(mask & ((uint64_t(1) << lane) - 1));
    s_ah[off + rank] = tid;
#pragma unroll
    for (int n = 0; n < kNextN; ++n) s_aw[n][off + rank] = w_vals[n];
  }
  if (tid == 0) {
    int total = 0;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) total += s_wc[i];
    s_na = total;
  }
  barrier();

  const int na = s_na;
  const int32_t* const bt_row = p.bt + int64_t(b) * p.bt_s0;
  if (na == 0) {
    for (int kv_start = split * kBlockKV; kv_start < max_seq_len;
         kv_start += tile_stride) {
      if (tid < kBlockKV) {
#pragma unroll
        for (int n = 0; n < kNextN; ++n) {
          const int pos = kv_start + tid;
          if (pos < seq_lens[n])
            p.out[int64_t(b * kNextN + n) * p.out_s0 + pos] = 0.0f;
        }
      }
    }
    return;
  }

  // Fast path: D == 128 and <= 4 union-active heads.
  if (na <= 4) {
    const int k_sub = lane >> 3;    // 0..3 keys per wave
    const int d_lane = lane & 7;    // 0..7 lanes per key (16 B / lane)

    uint32_t q_reg[4][8];
    float aw_reg[kNextN][4];
#pragma unroll
    for (int n = 0; n < kNextN; ++n) {
#pragma unroll
      for (int ah = 0; ah < 4; ++ah)
        aw_reg[n][ah] = (ah < na) ? s_aw[n][ah] : 0.0f;
    }

    if constexpr (kNextN == 1) {
      const uint8_t* const q_row = p.q + int64_t(b) * p.q_s0;
#pragma unroll
      for (int ah = 0; ah < 4; ++ah) {
        if (ah < na) {
          const uint8_t* qp = q_row + int64_t(s_ah[ah]) * p.q_s2 + d_lane * 16;
          load_e4m3x16_to_bf16(qp, false, p.q_aligned4, q_reg[ah]);
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) q_reg[ah][i] = 0u;
        }
      }
    } else {
      const int total_q = kNextN * na * 8;
      for (int idx = tid; idx < total_q; idx += kThreads) {
        const int dl = idx & 7;
        const int tmp = idx >> 3;
        const int ah = tmp % na;
        const int n = tmp / na;
        const uint8_t* qp = p.q + int64_t(b) * p.q_s0 + int64_t(n) * p.q_s1 +
                            int64_t(s_ah[ah]) * p.q_s2 + dl * 16;
        uint32_t qb[8];
        load_e4m3x16_to_bf16(qp, false, p.q_aligned4, qb);
#pragma unroll
        for (int i = 0; i < 8; ++i) s_q[n][ah][i][dl] = qb[i];
      }
      barrier();
    }

    for (int kv_start = split * kBlockKV; kv_start < max_seq_len;
         kv_start += tile_stride) {
      const int logical_blk = kv_start / p.block_size;
      const int valid_n = min(kBlockKV, max_seq_len - kv_start);
      if (logical_blk >= p.max_blocks) {
        if (tid < kBlockKV) {
#pragma unroll
          for (int n = 0; n < kNextN; ++n) {
            const int pos = kv_start + tid;
            if (pos < seq_lens[n])
              p.out[int64_t(b * kNextN + n) * p.out_s0 + pos] = 0.0f;
          }
        }
        continue;
      }
      const int pos_in_blk_base = kv_start - logical_blk * p.block_size;
      const int64_t page = int64_t(bt_row[logical_blk]);
      const uint8_t* const blk_kv = p.kv + page * p.kv_s0;
      const float* const blk_scales =
          reinterpret_cast<const float*>(blk_kv + p.scale_byte_off);
      if (tid < valid_n)
        s_scale[tid] = blk_scales[pos_in_blk_base + tid] * 65536.0f;
      barrier();

#pragma unroll
      for (int iter = 0; iter < 2; ++iter) {
        const int k_idx = iter * 32 + wave * 4 + k_sub;
        if (k_idx < valid_n) {
          const int pos_in_blk = pos_in_blk_base + k_idx;
          const uint8_t* kp = blk_kv + int64_t(pos_in_blk) * 128 + d_lane * 16;
          uint32_t kb[8];
          load_e4m3x16_to_bf16(kp, p.kv_aligned16, true, kb);
          const float scale = s_scale[k_idx];

#pragma unroll
          for (int n = 0; n < kNextN; ++n) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ah = 0; ah < 4; ++ah) {
              if (ah < na) {
                float a = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                  const uint32_t qv =
                      (kNextN == 1) ? q_reg[ah][i] : s_q[n][ah][i][d_lane];
                  a = dot2_bf16(qv, kb[i], a);
                }
                acc[ah] = a;
              }
            }
            float total = 0.0f;
#pragma unroll
            for (int ah = 0; ah < 4; ++ah) {
              if (ah < na) {
                const float s = sum8(acc[ah]);
                total += fmaxf(s, 0.0f) * aw_reg[n][ah];
              }
            }
            if (d_lane == 0) s_out[n][k_idx] = total * scale;
          }
        }
      }
      barrier();
      if (tid < kBlockKV) {
        const int pos = kv_start + tid;
#pragma unroll
        for (int n = 0; n < kNextN; ++n) {
          if (pos < seq_lens[n])
            p.out[int64_t(b * kNextN + n) * p.out_s0 + pos] = s_out[n][tid];
        }
      }
      barrier();
    }
    return;
  }

  // Fallback for na > 4 (data-dependent, inside CTA so CUDA-graph safe).
  for (int kv_start = split * kBlockKV; kv_start < max_seq_len;
       kv_start += tile_stride) {
    const int logical_blk = kv_start / p.block_size;
    const int valid_n = min(kBlockKV, max_seq_len - kv_start);
    if (logical_blk >= p.max_blocks) {
      if (tid < kBlockKV) {
#pragma unroll
        for (int n = 0; n < kNextN; ++n) {
          const int pos = kv_start + tid;
          if (pos < seq_lens[n])
            p.out[int64_t(b * kNextN + n) * p.out_s0 + pos] = 0.0f;
        }
      }
      continue;
    }
    const int pos_in_blk_base = kv_start - logical_blk * p.block_size;
    const int64_t page = int64_t(bt_row[logical_blk]);
    const uint8_t* const blk_kv = p.kv + page * p.kv_s0;
    const float* const blk_scales =
        reinterpret_cast<const float*>(blk_kv + p.scale_byte_off);
    for (int k_idx = wave; k_idx < valid_n; k_idx += kWarps) {
      const int pos_in_blk = pos_in_blk_base + k_idx;
      const uint32_t k4 = *reinterpret_cast<const uint32_t*>(
          blk_kv + int64_t(pos_in_blk) * 128 + lane * 4);
      uint32_t klo, khi;
      e4m3x4_bf16(k4, klo, khi);
      const float scale = blk_scales[pos_in_blk] * 65536.0f;
#pragma unroll
      for (int n = 0; n < kNextN; ++n) {
        if (kv_start + k_idx >= seq_lens[n]) continue;
        const uint8_t* const q_row =
            p.q + int64_t(b) * p.q_s0 + int64_t(n) * p.q_s1;
        float total = 0.0f;
        for (int ah = 0; ah < na; ++ah) {
          const float wv = s_aw[n][ah];
          if (wv == 0.0f) continue;
          const uint8_t* qp = q_row + int64_t(s_ah[ah]) * p.q_s2 + lane * 4;
          const uint32_t q4 = p.q_aligned4 ? *reinterpret_cast<const uint32_t*>(qp)
                                           : load_u32_maybe_unaligned(qp);
          uint32_t qlo, qhi;
          e4m3x4_bf16(q4, qlo, qhi);
          float acc = dot2_bf16(qlo, klo, 0.0f);
          acc = dot2_bf16(qhi, khi, acc);
          total += fmaxf(group_sum<kWave>(acc), 0.0f) * wv;
        }
        if (lane == 0)
          p.out[int64_t(b * kNextN + n) * p.out_s0 + kv_start + k_idx] =
              total * scale;
      }
    }
  }
}

__global__ __launch_bounds__(kThreads) void fp8_paged_mqa_logits_kernel(
    const PagedMqaArgs p) {
  __shared__ int s_wc[kWarps];
  __shared__ int s_ah[kMaxHeads];
  __shared__ float s_aw[kMaxHeads];
  __shared__ int s_na;
  // Conflict-free staging for fast path (D == 128, na <= 8): lane l hits bank l.
  __shared__ uint32_t s_q[kFastHeads][2][kWave];

  const int row = blockIdx.x;
  const int split = blockIdx.y;
  const int b = row / p.next_n;
  const int n = row % p.next_n;

  int seq_len = p.ctx_per_row ? p.ctx_lens[row]
                              : (p.ctx_lens[b] - p.next_n + n + 1);
  if (seq_len < 0) seq_len = 0;
  if (seq_len > p.max_model_len) seq_len = p.max_model_len;
  if (split * kBlockKV >= seq_len) return;

  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid >> 5;

  // Compact nonzero-weight heads in ascending order via wave ballot.
  const float w_val = (tid < p.H) ? p.w[int64_t(row) * p.w_s0 + tid] : 0.0f;
  const bool nz = (w_val != 0.0f);
  const uint64_t mask = __ballot(nz);
  if (lane == 0) s_wc[wave] = __popcll(mask);
  barrier();

  int off = 0;
#pragma unroll
  for (int i = 0; i < kWarps; ++i)
    if (i < wave) off += s_wc[i];
  if (nz) {
    const int rank = __popcll(mask & ((uint64_t(1) << lane) - 1));
    s_ah[off + rank] = tid;
    s_aw[off + rank] = w_val;
  }
  if (tid == 0) {
    int total = 0;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) total += s_wc[i];
    s_na = total;
  }
  barrier();

  const int na = s_na;
  float* const out_row = p.out + int64_t(row) * p.out_s0;
  if (na == 0) {
    for (int kv_start = split * kBlockKV; kv_start < seq_len;
         kv_start += p.n_splits * kBlockKV) {
      const int pos = kv_start + tid;
      if (tid < kBlockKV && pos < seq_len) out_row[pos] = 0.0f;
    }
    return;
  }

  const uint8_t* const q_row = p.q + int64_t(b) * p.q_s0 + int64_t(n) * p.q_s1;
  const int32_t* const bt_row = p.bt + int64_t(b) * p.bt_s0;
  const int tile_stride = p.n_splits * kBlockKV;

  // Fast path: D == 128 and at most 8 active heads.
  if (p.D == 128 && na <= kFastHeads) {
    if (wave < na) {
      const int h = s_ah[wave];
      const uint8_t* qp = q_row + int64_t(h) * p.q_s2 + lane * 4;
      const uint32_t q4 = p.q_aligned4 ? *reinterpret_cast<const uint32_t*>(qp)
                                       : load_u32_maybe_unaligned(qp);
      uint32_t lo, hi;
      e4m3x4_bf16(q4, lo, hi);
      s_q[wave][0][lane] = lo;
      s_q[wave][1][lane] = hi;
    }
    barrier();

    float aw_reg[kFastHeads];
#pragma unroll
    for (int ah = 0; ah < kFastHeads; ++ah)
      aw_reg[ah] = (ah < na) ? s_aw[ah] : 0.0f;

    for (int kv_start = split * kBlockKV; kv_start < seq_len;
         kv_start += tile_stride) {
      const int logical_blk = kv_start / p.block_size;
      const int valid_n = min(kBlockKV, seq_len - kv_start);
      if (logical_blk >= p.max_blocks) {
        if (tid < valid_n) out_row[kv_start + tid] = 0.0f;
        continue;
      }
      const int pos_in_blk_base = kv_start - logical_blk * p.block_size;
      const int64_t page = int64_t(bt_row[logical_blk]);
      const uint8_t* const blk_kv = p.kv + page * p.kv_s0;
      const float* const blk_scales =
          reinterpret_cast<const float*>(blk_kv + p.scale_byte_off);

      for (int k_idx = wave; k_idx < valid_n; k_idx += kWarps) {
        const int pos_in_blk = pos_in_blk_base + k_idx;
        const uint32_t k4 = *reinterpret_cast<const uint32_t*>(
            blk_kv + int64_t(pos_in_blk) * 128 + lane * 4);
        uint32_t klo, khi;
        e4m3x4_bf16(k4, klo, khi);

        float acc[kFastHeads];
#pragma unroll
        for (int ah = 0; ah < kFastHeads; ++ah) {
          if (ah < na) {
            float a = dot2_bf16(s_q[ah][0][lane], klo, 0.0f);
            acc[ah] = dot2_bf16(s_q[ah][1][lane], khi, a);
          } else {
            acc[ah] = 0.0f;
          }
        }
        float total = 0.0f;
#pragma unroll
        for (int ah = 0; ah < kFastHeads; ++ah) {
          if (ah < na) {
            const float s = group_sum<kWave>(acc[ah]);
            total += fmaxf(s, 0.0f) * aw_reg[ah];
          }
        }
        if (lane == 0)
          out_row[kv_start + k_idx] = total * (blk_scales[pos_in_blk] * 65536.0f);
      }
    }
    return;
  }

  // General path: any D % 4 == 0 and any 1 <= na <= 256.
  for (int kv_start = split * kBlockKV; kv_start < seq_len;
       kv_start += tile_stride) {
    const int logical_blk = kv_start / p.block_size;
    const int valid_n = min(kBlockKV, seq_len - kv_start);
    if (logical_blk >= p.max_blocks) {
      if (tid < valid_n) out_row[kv_start + tid] = 0.0f;
      continue;
    }
    const int pos_in_blk_base = kv_start - logical_blk * p.block_size;
    const int64_t page = int64_t(bt_row[logical_blk]);
    const uint8_t* const blk_kv = p.kv + page * p.kv_s0;
    const float* const blk_scales =
        reinterpret_cast<const float*>(blk_kv + p.scale_byte_off);

    for (int k_idx = wave; k_idx < valid_n; k_idx += kWarps) {
      const int pos_in_blk = pos_in_blk_base + k_idx;
      const uint8_t* const k_ptr = blk_kv + int64_t(pos_in_blk) * p.D;
      float total = 0.0f;
      for (int ah = 0; ah < na; ++ah) {
        const uint8_t* const q_ptr = q_row + int64_t(s_ah[ah]) * p.q_s2;
        float acc = 0.0f;
        for (int d = lane * 4; d < p.D; d += kWave * 4) {
          const uint32_t q4 = p.q_aligned4
                                  ? *reinterpret_cast<const uint32_t*>(q_ptr + d)
                                  : load_u32_maybe_unaligned(q_ptr + d);
          const uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_ptr + d);
          uint32_t qlo, qhi, klo, khi;
          e4m3x4_bf16(q4, qlo, qhi);
          e4m3x4_bf16(k4, klo, khi);
          acc = dot2_bf16(qlo, klo, acc);
          acc = dot2_bf16(qhi, khi, acc);
        }
        const float s = group_sum<kWave>(acc);
        total += fmaxf(s, 0.0f) * s_aw[ah];
      }
      if (lane == 0)
        out_row[kv_start + k_idx] = total * (blk_scales[pos_in_blk] * 65536.0f);
    }
  }
}

}  // namespace

// out: fp32 [B * NEXT_N, >= max_model_len] (stride(1) == 1)
// q: float8_e4m3fn [B, NEXT_N, H, D] (1 <= H <= 256, D % 4 == 0, stride(3) == 1)
// kv_cache: uint8/float8_e4m3fn [num_blocks, block_size, D + 4] or
//           [num_blocks, block_size, 1, D + 4], block_size % 64 == 0,
//           inner dims contiguous (values then fp32 per-key scales).
// weights: fp32 [B * NEXT_N, H] (stride(1) == 1)
// context_lens: int32 contiguous, numel >= (ctx_per_row ? B * NEXT_N : B)
// block_tables: int32 [B, max_blocks] (stride(1) == 1)
void fp8_paged_mqa_logits(torch::Tensor& out, const torch::Tensor& q,
                          const torch::Tensor& kv_cache,
                          const torch::Tensor& weights,
                          const torch::Tensor& context_lens,
                          const torch::Tensor& block_tables,
                          int64_t max_model_len, bool ctx_per_row) {
  TORCH_CHECK(q.is_cuda() && out.is_cuda() && kv_cache.is_cuda() &&
                  weights.is_cuda() && context_lens.is_cuda() &&
                  block_tables.is_cuda(),
              "fp8_paged_mqa_logits: all tensors must be on CUDA/HIP");
  TORCH_CHECK(out.device() == q.device() && out.device() == kv_cache.device() &&
                  out.device() == weights.device() &&
                  out.device() == context_lens.device() &&
                  out.device() == block_tables.device(),
              "fp8_paged_mqa_logits: all tensors must share one device");
  TORCH_CHECK(out.scalar_type() == at::kFloat && out.dim() == 2 &&
                  out.stride(1) == 1,
              "fp8_paged_mqa_logits: out must be fp32 [rows, >=max_model_len] with stride(1)==1");
  TORCH_CHECK(q.scalar_type() == at::kFloat8_e4m3fn && q.dim() == 4 &&
                  q.stride(3) == 1,
              "fp8_paged_mqa_logits: q must be float8_e4m3fn [B, NEXT_N, H, D] with stride(3)==1");
  const auto kvt = kv_cache.scalar_type();
  TORCH_CHECK((kvt == at::kByte || kvt == at::kFloat8_e4m3fn) &&
                  (kv_cache.dim() == 3 ||
                   (kv_cache.dim() == 4 && kv_cache.size(2) == 1)),
              "fp8_paged_mqa_logits: kv_cache must be uint8/e4m3fn [blocks, block_size, (1,) D+4]");
  const int64_t B = q.size(0);
  const int64_t next_n = q.size(1);
  const int64_t H = q.size(2);
  const int64_t D = q.size(3);
  const int64_t rows = B * next_n;
  const int64_t block_size = kv_cache.size(1);
  const int64_t row_bytes = kv_cache.size(kv_cache.dim() - 1);
  TORCH_CHECK(H >= 1 && H <= kMaxHeads,
              "fp8_paged_mqa_logits: H must be in 1..256, got ", H);
  TORCH_CHECK(D > 0 && D % 4 == 0,
              "fp8_paged_mqa_logits: D must be positive and a multiple of 4, got ", D);
  TORCH_CHECK(block_size > 0 && block_size % kBlockKV == 0,
              "fp8_paged_mqa_logits: block_size must be positive and a multiple of 64, got ",
              block_size);
  TORCH_CHECK(row_bytes == D + 4,
              "fp8_paged_mqa_logits: kv_cache last dim must be D + 4 (", D + 4,
              "), got ", row_bytes);
  TORCH_CHECK(kv_cache.stride(kv_cache.dim() - 1) == 1 &&
                  kv_cache.stride(1) == row_bytes &&
                  (kv_cache.dim() == 3 || kv_cache.stride(2) == row_bytes),
              "fp8_paged_mqa_logits: kv_cache inner dims must be contiguous");
  const int64_t kv_s0 = kv_cache.stride(0);
  TORCH_CHECK(kv_s0 >= block_size * row_bytes && kv_s0 % 4 == 0 &&
                  (reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) & 3u) == 0u,
              "fp8_paged_mqa_logits: kv_cache blocks must be 4-byte aligned and non-overlapping");
  TORCH_CHECK(max_model_len >= 0,
              "fp8_paged_mqa_logits: max_model_len must be non-negative");
  TORCH_CHECK(out.size(0) == rows && out.size(1) >= max_model_len,
              "fp8_paged_mqa_logits: out must be [", rows, ", >=", max_model_len, "]");
  TORCH_CHECK(weights.scalar_type() == at::kFloat && weights.dim() == 2 &&
                  weights.size(0) == rows && weights.size(1) == H &&
                  weights.stride(1) == 1,
              "fp8_paged_mqa_logits: weights must be fp32 [rows, H] with stride(1)==1");
  TORCH_CHECK(context_lens.scalar_type() == at::kInt &&
                  context_lens.is_contiguous() &&
                  context_lens.numel() >= (ctx_per_row ? rows : B),
              "fp8_paged_mqa_logits: context_lens must be contiguous int32 with enough elements");
  TORCH_CHECK(block_tables.scalar_type() == at::kInt &&
                  block_tables.dim() == 2 && block_tables.size(0) == B &&
                  block_tables.stride(1) == 1,
              "fp8_paged_mqa_logits: block_tables must be int32 [B, max_blocks] with stride(1)==1");

  if (rows == 0 || max_model_len == 0) return;

  const int64_t tiles_cap = (max_model_len + kBlockKV - 1) / kBlockKV;
  const bool use_fast4 = (D == 128 && next_n >= 1 && next_n <= 4);
  const int64_t split_denom = use_fast4 ? B : rows;
  const int64_t n_splits = std::max<int64_t>(
      1, std::min<int64_t>(use_fast4 ? 160 : 40,
                           std::min<int64_t>(tiles_cap,
                                            std::max<int64_t>(1, 320 / split_denom))));
  const bool q_aligned4 =
      ((reinterpret_cast<uintptr_t>(q.data_ptr()) & 3u) == 0u) &&
      ((q.stride(0) & 3) == 0) && ((q.stride(1) & 3) == 0) &&
      ((q.stride(2) & 3) == 0);
  const bool kv_aligned16 =
      ((reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) & 15u) == 0u) &&
      ((kv_s0 & 15) == 0);

  PagedMqaArgs p{};
  p.out = out.data_ptr<float>();
  p.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
  p.kv = reinterpret_cast<const uint8_t*>(kv_cache.data_ptr());
  p.w = weights.data_ptr<float>();
  p.ctx_lens = context_lens.data_ptr<int32_t>();
  p.bt = block_tables.data_ptr<int32_t>();
  p.out_s0 = out.stride(0);
  p.q_s0 = q.stride(0);
  p.q_s1 = q.stride(1);
  p.q_s2 = q.stride(2);
  p.kv_s0 = kv_s0;
  p.scale_byte_off = block_size * D;
  p.w_s0 = weights.stride(0);
  p.bt_s0 = block_tables.stride(0);
  p.next_n = static_cast<int>(next_n);
  p.H = static_cast<int>(H);
  p.D = static_cast<int>(D);
  p.block_size = static_cast<int>(block_size);
  p.max_blocks = static_cast<int>(block_tables.size(1));
  p.max_model_len = static_cast<int>(max_model_len);
  p.n_splits = static_cast<int>(n_splits);
  p.ctx_per_row = ctx_per_row;
  p.q_aligned4 = q_aligned4;
  p.kv_aligned16 = kv_aligned16;

  const c10::cuda::OptionalCUDAGuard guard(device_of(q));
  const auto stream = at::hip::getCurrentHIPStream();
  if (use_fast4) {
    const dim3 grid{static_cast<unsigned>(B), static_cast<unsigned>(n_splits), 1u};
    switch (next_n) {
      case 1:
        fp8_paged_mqa_logits_fast4_kernel<1><<<grid, kThreads, 0, stream>>>(p);
        return;
      case 2:
        fp8_paged_mqa_logits_fast4_kernel<2><<<grid, kThreads, 0, stream>>>(p);
        return;
      case 3:
        fp8_paged_mqa_logits_fast4_kernel<3><<<grid, kThreads, 0, stream>>>(p);
        return;
      case 4:
        fp8_paged_mqa_logits_fast4_kernel<4><<<grid, kThreads, 0, stream>>>(p);
        return;
    }
  }
  const dim3 grid{static_cast<unsigned>(rows), static_cast<unsigned>(n_splits), 1u};
  fp8_paged_mqa_logits_kernel<<<grid, kThreads, 0, stream>>>(p);
}

}  // namespace strix
