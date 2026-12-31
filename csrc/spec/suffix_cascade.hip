// SPDX-License-Identifier: GPL-3.0-only
// Wave32 HIP kernels for zero-host-sync GPU suffix -> neural draft cascade
// (local prompt suffix scan with wave-ballot early exit, cross-request corpus
// ring + 2/4-token hash index + SuffixDecoding frequency voting, fused neural/
// suffix cascade merge, adaptive acceptance stats, and one-hot draft_logits
// sync for lossless stochastic rejection sampling).

#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kScanBlock = 256;
constexpr int kMergeBlock = 256;
constexpr int kIngestBlock = 256;
constexpr int kSyncBlock = 256;
constexpr int kMaxDepth = 32;
constexpr int kMaxW = 64;
constexpr int kBucketSlots = 8;
constexpr int kCandCount = 2 * kBucketSlots;  // 16
constexpr int kNumLenBuckets = 9;
constexpr uint64_t kHashMul = 0x9E3779B97F4A7C15ULL;

__device__ __forceinline__ int64_t read_idx(const void* ptr, int64_t i,
                                            bool is_i64) {
  return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[i]
                : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

__device__ __forceinline__ int64_t suffix_hash_step(int64_t hv, int32_t tok) {
  uint64_t u = static_cast<uint64_t>(hv) ^
               static_cast<uint64_t>(static_cast<int64_t>(tok));
  return static_cast<int64_t>(u * kHashMul);
}

__device__ __forceinline__ int64_t suffix_bucket(int64_t hv,
                                                 int64_t num_buckets) {
  return ((hv >> 29) ^ hv) & (num_buckets - 1);
}

__device__ __forceinline__ int32_t suffix_len_bucket(int64_t len) {
  if (len <= 6) return static_cast<int32_t>(len - 1);
  if (len <= 10) return 6;
  if (len <= 20) return 7;
  return 8;
}

__device__ __forceinline__ int64_t wave_max_i64(int64_t v) {
#pragma unroll
  for (int s = kWave / 2; s >= 1; s >>= 1) {
    uint64_t u = static_cast<uint64_t>(v);
    int lo = xor_shuffle_b32(static_cast<int>(u & 0xffffffffULL), s);
    int hi = xor_shuffle_b32(static_cast<int>(u >> 32), s);
    int64_t other = static_cast<int64_t>(
        (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32) |
        static_cast<uint64_t>(static_cast<uint32_t>(lo)));
    if (other > v) v = other;
  }
  return v;
}

__device__ __forceinline__ void atomic_max_i64(int64_t* addr, int64_t val) {
  auto* uaddr = reinterpret_cast<unsigned long long*>(addr);
  int64_t old = __hip_atomic_load(addr, __ATOMIC_RELAXED,
                                  __HIP_MEMORY_SCOPE_AGENT);
  while (val > old) {
    unsigned long long prev = atomicCAS(
        uaddr, static_cast<unsigned long long>(old),
        static_cast<unsigned long long>(val));
    int64_t assumed = static_cast<int64_t>(prev);
    if (assumed == old) break;
    old = assumed;
  }
}

struct SuffixMergeArgs {
  int64_t token_ids_stride;
  int64_t neural_stride;
  int64_t scratch_stride;
  int64_t n_blocks;
  int64_t lp1;
  int64_t corpus_len;
  int64_t num_buckets;
  int64_t out_stride;
  int64_t neural_conf_stride;
  int64_t out_conf_stride;
  int64_t neural_valid_stride;
  int32_t W;
  int32_t k_neural;
  int32_t eff_k_neural;
  int32_t max_depth;
  int32_t min_match;
  int32_t min_valid;
  uint8_t flags;  // bit0=idx_i64, bit1=neural_i64, bit2=has_corpus, bit3=adaptive, bit4=has_nv, bit5=extend
};

__device__ __forceinline__ int32_t load_virtual_tail_tok(
    const int32_t* __restrict__ row, int64_t seq_len,
    const void* __restrict__ neural_drafts, int64_t neural_row_off,
    bool neural_i64, int eff_k_neural, bool extend, int t) {
  if (extend) {
    if (t < eff_k_neural) {
      return static_cast<int32_t>(
          read_idx(neural_drafts, neural_row_off + (eff_k_neural - 1 - t),
                   neural_i64));
    }
    int64_t tp = seq_len - 1 - (t - eff_k_neural);
    return (tp >= 0) ? row[tp] : -2;
  }
  int64_t tp = seq_len - 1 - t;
  return (tp >= 0) ? row[tp] : -2;
}

// ---------------------------------------------------------------------------
// 1. Local suffix scan kernel: one CTA per (block, req).
//    Checks t=0 first and uses wave ballot early exit so ~99.9% of waves skip
//    t=1..max_depth-1 completely.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kScanBlock) void suffix_local_scan_kernel(
    const int32_t* __restrict__ token_ids, int64_t token_ids_stride,
    const void* __restrict__ idx_mapping, bool idx_i64,
    const int32_t* __restrict__ total_len,
    const int32_t* __restrict__ num_sampled,
    const void* __restrict__ neural_drafts, int64_t neural_stride,
    bool neural_i64, int64_t* __restrict__ scratch, int64_t scratch_stride,
    int64_t lp1, int eff_k_neural, int max_depth, bool extend) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x);
  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  const int64_t req = read_idx(idx_mapping, b, idx_i64);
  const int64_t seq_len = static_cast<int64_t>(total_len[req]);
  const int32_t ns = num_sampled[b];
  const int64_t scratch_off = b * scratch_stride + blk;

  if (blk * kScanBlock >= seq_len || seq_len <= 1 || ns <= 0 ||
      max_depth <= 0) {
    if (tid == 0) scratch[scratch_off] = 0;
    return;
  }

  const int32_t* row = token_ids + req * token_ids_stride;
  const int md = max_depth < kMaxDepth ? max_depth : kMaxDepth;

  __shared__ int32_t s_tail[kMaxDepth];
  __shared__ int64_t s_wave_max[kScanBlock / kWave];

  if (tid < md) {
    s_tail[tid] = load_virtual_tail_tok(row, seq_len, neural_drafts,
                                        b * neural_stride, neural_i64,
                                        eff_k_neural, extend, tid);
  }
  barrier();

  const int64_t pos = blk * kScanBlock + tid;
  const bool active = (pos >= 1) && (pos < seq_len);
  const int32_t t0 = active ? row[pos - 1] : -1;
  const bool m0 = active && (t0 == s_tail[0]);

  int mlen = 0;
  if (__ballot(m0) != 0ULL && m0) {
    mlen = 1;
    for (int t = 1; t < md; ++t) {
      int64_t sp = pos - 1 - t;
      if (sp < 0 || row[sp] != s_tail[t]) break;
      ++mlen;
    }
  }

  int64_t score = (mlen > 0) ? (static_cast<int64_t>(mlen) * lp1 + pos) : 0;
  score = wave_max_i64(score);

  const int lane = tid & (kWave - 1);
  const int wave = tid >> 5;
  if (lane == 0) s_wave_max[wave] = score;
  barrier();

  if (tid == 0) {
    int64_t best = 0;
#pragma unroll
    for (int w = 0; w < kScanBlock / kWave; ++w) {
      if (s_wave_max[w] > best) best = s_wave_max[w];
    }
    scratch[scratch_off] = best;
  }
}

// ---------------------------------------------------------------------------
// 2. Fused finalize + cross-request corpus voting + cascade merge kernel.
//    One CTA (256 threads) per batch row b.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kMergeBlock) void suffix_finalize_merge_kernel(
    const int32_t* __restrict__ token_ids, const void* __restrict__ idx_mapping,
    const int32_t* __restrict__ total_len,
    const int32_t* __restrict__ num_sampled,
    const int64_t* __restrict__ last_sampled,
    const void* __restrict__ neural_drafts,
    const int64_t* __restrict__ scratch, const int32_t* __restrict__ corpus,
    const int64_t* __restrict__ table, int64_t* __restrict__ out_drafts,
    int8_t* __restrict__ used_suffix_out, int32_t* __restrict__ match_len_out,
    int32_t* __restrict__ num_valid_out,
    const int64_t* __restrict__ accept_stats,
    int32_t* __restrict__ last_bucket, int32_t* __restrict__ last_valid,
    const float* __restrict__ neural_conf, float* __restrict__ out_conf,
    bool* __restrict__ neural_valid, SuffixMergeArgs a) {
  const bool idx_i64 = (a.flags & 1u) != 0;
  const bool neural_i64 = (a.flags & 2u) != 0;
  const bool has_corpus = (a.flags & 4u) != 0;
  const bool adaptive = (a.flags & 8u) != 0;
  const bool has_neural_valid = (a.flags & 16u) != 0;
  const bool extend = (a.flags & 32u) != 0;

  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & (kWave - 1);
  const int wave = tid >> 5;

  const int64_t req = read_idx(idx_mapping, b, idx_i64);
  const int64_t seq_len = static_cast<int64_t>(total_len[req]);
  const int32_t ns = num_sampled[b];
  const int64_t last_tok = last_sampled[req];
  const int32_t* row = token_ids + req * a.token_ids_stride;
  const int md = a.max_depth < kMaxDepth ? a.max_depth : kMaxDepth;
  const int suf_slots = extend ? (a.W - a.eff_k_neural) : a.W;
  const int w_cap = suf_slots < kMaxW ? (suf_slots > 0 ? suf_slots : 0) : kMaxW;
  const int64_t vseq_len = seq_len + (extend ? a.eff_k_neural : 0);

  __shared__ int64_t s_wave_max[kMergeBlock / kWave];
  __shared__ int32_t s_tail[kMaxDepth];
  __shared__ int64_t s_vals[kCandCount];
  __shared__ int64_t s_cpos[kCandCount];
  __shared__ int32_t s_clen[kCandCount];
  __shared__ int32_t s_ok[kCandCount];
  __shared__ int32_t s_cont[kCandCount * kMaxW];
  __shared__ int32_t s_best_chain[kMaxW];
  __shared__ int32_t s_tmp_chain[kMaxW];
  __shared__ int64_t s_l_len;
  __shared__ int64_t s_l_pos;
  __shared__ int64_t s_match_len;
  __shared__ int32_t s_num_valid;
  __shared__ int32_t s_source;
  __shared__ int32_t s_use_corpus;
  __shared__ int32_t s_use_suffix;

  // Phase A: reduce local scan scratch blocks.
  int64_t local_best = 0;
  const int64_t* srow = scratch + b * a.scratch_stride;
  for (int64_t blk = tid; blk < a.n_blocks; blk += kMergeBlock) {
    int64_t v = srow[blk];
    if (v > local_best) local_best = v;
  }
  local_best = wave_max_i64(local_best);
  if (lane == 0) s_wave_max[wave] = local_best;
  if (tid < md) {
    s_tail[tid] = load_virtual_tail_tok(row, seq_len, neural_drafts,
                                        b * a.neural_stride, neural_i64,
                                        a.eff_k_neural, extend, tid);
  }
  barrier();

  if (tid == 0) {
    int64_t best = 0;
#pragma unroll
    for (int w = 0; w < kMergeBlock / kWave; ++w) {
      if (s_wave_max[w] > best) best = s_wave_max[w];
    }
    int64_t l_len = (a.lp1 > 0) ? (best / a.lp1) : 0;
    int64_t l_pos = best - l_len * a.lp1;
    s_l_len = l_len;
    s_l_pos = l_pos;
  }
  barrier();

  // Phase B: optional cross-request corpus match & SuffixDecoding vote.
  if (has_corpus && vseq_len >= 2 && ns > 0 && a.num_buckets > 0 &&
      a.corpus_len > 0 && w_cap > 0) {
    if (tid < kCandCount) {
      int64_t hv = 0;
      int64_t bkt2 = 0;
      for (int d = 0; d < 4; ++d) {
        int32_t tok = (vseq_len - 1 - d >= 0 && d < md) ? s_tail[d] : 0;
        hv = suffix_hash_step(hv, tok);
        if (d == 1) bkt2 = suffix_bucket(hv, a.num_buckets);
      }
      int64_t bkt4 = suffix_bucket(hv, a.num_buckets);
      bool is4 = tid < kBucketSlots;
      int key_len = is4 ? 4 : 2;
      int64_t t_idx = is4 ? (bkt4 * kBucketSlots + tid)
                          : ((a.num_buckets + bkt2) * kBucketSlots +
                             (tid - kBucketSlots));
      int64_t val = table[t_idx];
      int64_t cpos = val & 0xFFFFFFFFLL;
      int clen = 0;
      if (val >= 0 && cpos >= 0 && cpos < a.corpus_len) {
        for (int d = 0; d < md; ++d) {
          int64_t sp = cpos - 1 - d;
          if (sp < 0 || corpus[sp] != s_tail[d]) break;
          ++clen;
        }
      }
      int32_t nxt =
          (val >= 0 && cpos >= 0 && cpos < a.corpus_len) ? corpus[cpos] : -1;
      int ok = (val >= 0 && nxt >= 0 && clen >= key_len && vseq_len >= key_len)
                   ? 1
                   : 0;
      s_vals[tid] = val;
      s_cpos[tid] = cpos;
      s_clen[tid] = clen;
      s_ok[tid] = ok;
    }
    barrier();

    // Deduplicate cpos across 2-tok & 4-tok buckets, and load continuations.
    if (tid < kCandCount) {
      if (s_ok[tid]) {
        int64_t my_cpos = s_cpos[tid];
        for (int j = 0; j < tid; ++j) {
          if (s_ok[j] && s_cpos[j] == my_cpos) {
            s_ok[tid] = 0;
            break;
          }
        }
      }
      int ok = s_ok[tid];
      int64_t cpos = s_cpos[tid];
      bool cut = !ok;
      for (int d = 0; d < w_cap; ++d) {
        int32_t tok = -1;
        if (!cut && cpos + d < a.corpus_len) {
          int32_t v = corpus[cpos + d];
          if (v >= 0) {
            tok = v;
          } else {
            cut = true;
          }
        } else {
          cut = true;
        }
        s_cont[tid * kMaxW + d] = tok;
      }
    }
    barrier();

    if (tid == 0) {
      int64_t best_num = -1;
      int64_t best_den = 1;
      int64_t g_len = 0;
      int32_t g_n = 0;

      for (int i = 0; i < kCandCount; ++i) {
        if (!s_ok[i]) continue;
        int32_t L = s_clen[i];
        bool is_first = true;
        for (int j = 0; j < i; ++j) {
          if (s_ok[j] && s_clen[j] == L) {
            is_first = false;
            break;
          }
        }
        if (!is_first || L <= 0) continue;

        uint32_t alive = 0;
        int64_t den = 0;
        for (int c = 0; c < kCandCount; ++c) {
          if (s_ok[c] && s_clen[c] >= L) {
            alive |= (1u << c);
            ++den;
          }
        }
        if (den <= 0) continue;

        int64_t num = 0;
        int32_t n_emit = 0;
        bool go = true;
        for (int d = 0; d < w_cap && go; ++d) {
          int best_cnt = 0;
          int64_t best_val = -1;
          int32_t next_tok = -1;
          for (int c = 0; c < kCandCount; ++c) {
            if (!(alive & (1u << c))) continue;
            int32_t tok = s_cont[c * kMaxW + d];
            if (tok < 0) continue;
            int cnt = 0;
            int64_t newest = s_vals[c];
            for (int c2 = 0; c2 < kCandCount; ++c2) {
              if ((alive & (1u << c2)) && s_cont[c2 * kMaxW + d] == tok) {
                ++cnt;
                if (s_vals[c2] > newest) newest = s_vals[c2];
              }
            }
            if (cnt > best_cnt || (cnt == best_cnt && newest > best_val)) {
              best_cnt = cnt;
              best_val = newest;
              next_tok = tok;
            }
          }
          if (best_cnt > 0) {
            num += best_cnt;
            s_tmp_chain[d] = next_tok;
            ++n_emit;
            uint32_t next_alive = 0;
            for (int c = 0; c < kCandCount; ++c) {
              if ((alive & (1u << c)) && s_cont[c * kMaxW + d] == next_tok) {
                next_alive |= (1u << c);
              }
            }
            alive = next_alive;
          } else {
            go = false;
          }
        }

        int64_t lhs = num * best_den;
        int64_t rhs = best_num * den;
        if (lhs > rhs || (lhs == rhs && g_len < L)) {
          best_num = num;
          best_den = den;
          g_len = L;
          g_n = n_emit;
          for (int d = 0; d < n_emit; ++d) s_best_chain[d] = s_tmp_chain[d];
        }
      }

      int64_t l_len = s_l_len;
      int64_t l_pos = s_l_pos;
      int32_t l_valid = 0;
      if (l_len > 0 && ns > 0 && suf_slots > 0) {
        int64_t avail = seq_len - l_pos;
        if (avail > 0) {
          l_valid = static_cast<int32_t>(avail < suf_slots ? avail : suf_slots);
        }
      }
      bool use_corp = (g_len > l_len);
      int64_t m_len = use_corp ? g_len : l_len;
      int32_t n_val = (ns > 0) ? (use_corp ? g_n : l_valid) : 0;
      bool use_suf =
          (m_len >= a.min_match) && (n_val >= a.min_valid) && (ns > 0);

      s_use_corpus = use_corp ? 1 : 0;
      s_match_len = (ns > 0) ? m_len : 0;
      s_num_valid = n_val;
      s_source = use_corp ? 1 : 0;
      s_use_suffix = use_suf ? 1 : 0;

      used_suffix_out[b] = static_cast<int8_t>(use_suf ? 1 : 0);
      match_len_out[b] = static_cast<int32_t>(s_match_len);
      num_valid_out[b] = n_val;
    }
  } else {
    if (tid == 0) {
      int64_t l_len = s_l_len;
      int64_t l_pos = s_l_pos;
      int32_t l_valid = 0;
      if (l_len > 0 && ns > 0 && suf_slots > 0) {
        int64_t avail = seq_len - l_pos;
        if (avail > 0) {
          l_valid = static_cast<int32_t>(avail < suf_slots ? avail : suf_slots);
        }
      }
      bool use_suf =
          (l_len >= a.min_match) && (l_valid >= a.min_valid) && (ns > 0);
      s_use_corpus = 0;
      s_match_len = (ns > 0) ? l_len : 0;
      s_num_valid = l_valid;
      s_source = 0;
      s_use_suffix = use_suf ? 1 : 0;

      used_suffix_out[b] = static_cast<int8_t>(use_suf ? 1 : 0);
      match_len_out[b] = static_cast<int32_t>(s_match_len);
      num_valid_out[b] = l_valid;
    }
  }
  barrier();

  // Phase C: write merged drafts + optional adaptive confidence & stats.
  const bool use_suf = (s_use_suffix != 0);
  const bool use_corp = (s_use_corpus != 0);
  const int32_t n_val = s_num_valid;
  const int64_t l_pos = s_l_pos;

  for (int j = tid; j < a.W; j += kMergeBlock) {
    int64_t tok = last_tok;
    if (extend) {
      if (j < a.eff_k_neural) {
        tok = read_idx(neural_drafts, b * a.neural_stride + j, neural_i64);
      } else if (use_suf) {
        int sj = j - a.eff_k_neural;
        if (sj < n_val) {
          tok = use_corp
                    ? ((sj < w_cap) ? static_cast<int64_t>(s_best_chain[sj])
                                    : last_tok)
                    : static_cast<int64_t>(row[l_pos + sj]);
        }
      }
    } else if (use_suf) {
      if (j < n_val) {
        if (use_corp) {
          tok = (j < w_cap) ? static_cast<int64_t>(s_best_chain[j]) : last_tok;
        } else {
          tok = static_cast<int64_t>(row[l_pos + j]);
        }
      }
    } else {
      if (j < a.eff_k_neural) {
        tok = read_idx(neural_drafts, b * a.neural_stride + j, neural_i64);
      }
    }
    out_drafts[b * a.out_stride + j] = tok;

    if (adaptive) {
      float conf = 0.0f;
      if (extend) {
        if (j < a.eff_k_neural) {
          conf = neural_conf[b * a.neural_conf_stride + j];
        } else if (use_suf) {
          int sj = j - a.eff_k_neural;
          if (sj < n_val) {
            int64_t m_clamped = s_match_len > 1 ? s_match_len : 1;
            int64_t bucket =
                static_cast<int64_t>(s_source) * kNumLenBuckets +
                static_cast<int64_t>(suffix_len_bucket(m_clamped));
            const int64_t* st = accept_stats + (bucket * a.W + sj) * 2;
            float acc = static_cast<float>(st[0]);
            float obs = static_cast<float>(st[1]);
            conf = (acc + 1.0f) / (obs + 2.0f);
          }
        }
      } else if (use_suf) {
        if (j < n_val) {
          int64_t m_clamped = s_match_len > 1 ? s_match_len : 1;
          int64_t bucket =
              static_cast<int64_t>(s_source) * kNumLenBuckets +
              static_cast<int64_t>(suffix_len_bucket(m_clamped));
          const int64_t* st = accept_stats + (bucket * a.W + j) * 2;
          float acc = static_cast<float>(st[0]);
          float obs = static_cast<float>(st[1]);
          conf = (acc + 1.0f) / (obs + 2.0f);
        }
      } else {
        if (j < a.eff_k_neural) {
          conf = neural_conf[b * a.neural_conf_stride + j];
        }
      }
      out_conf[b * a.out_conf_stride + j] = conf;
    }
  }

  if (adaptive) {
    if (tid == 0) {
      if (use_suf && n_val > 0 && !extend) {
        int64_t m_clamped = s_match_len > 1 ? s_match_len : 1;
        int32_t bucket = s_source * kNumLenBuckets +
                         suffix_len_bucket(m_clamped);
        last_bucket[req] = bucket;
        last_valid[req] = n_val;
      } else {
        last_bucket[req] = -1;
        last_valid[req] = 0;
      }
    }
    if (use_suf && has_neural_valid && !extend) {
      for (int j = tid; j < a.k_neural; j += kMergeBlock) {
        neural_valid[req * a.neural_valid_stride + j] = false;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Cross-request corpus ingest kernel (exact order-independent semantics).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kIngestBlock) void suffix_corpus_ingest_kernel(
    const int32_t* __restrict__ token_ids, int64_t token_ids_stride,
    const int32_t* __restrict__ docs, int num_docs,
    const int32_t* __restrict__ total_len, int32_t* __restrict__ corpus,
    int64_t corpus_len, const int64_t* __restrict__ head_ptr,
    const int64_t* __restrict__ doc_seq_ptr, int64_t* __restrict__ head_out,
    int64_t* __restrict__ doc_seq_out, int64_t* __restrict__ table,
    int64_t num_buckets) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x);
  const int f = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  const int64_t cap = corpus_len;
  const int64_t req = static_cast<int64_t>(docs[2 * f]);
  const int64_t end = static_cast<int64_t>(total_len[req]);
  int64_t start = static_cast<int64_t>(docs[2 * f + 1]);
  if (end - (cap - 1) > start) start = end - (cap - 1);
  const int64_t n = (end > start) ? (end - start) : 0;

  if (blk > 0 && blk * kIngestBlock >= n) return;

  int64_t head = head_ptr[0];
  for (int i = 0; i < f; ++i) {
    int64_t req_i = static_cast<int64_t>(docs[2 * i]);
    int64_t end_i = static_cast<int64_t>(total_len[req_i]);
    int64_t start_i = static_cast<int64_t>(docs[2 * i + 1]);
    if (end_i - (cap - 1) > start_i) start_i = end_i - (cap - 1);
    int64_t n_i = (end_i > start_i) ? (end_i - start_i) : 0;
    if (head + n_i + 1 > cap) head = 0;
    head += n_i + 1;
  }
  if (head + n + 1 > cap) head = 0;
  const int64_t doc_seq = doc_seq_ptr[0] + f;

  const int64_t j = blk * kIngestBlock + tid;
  const bool m = j < n;
  const int64_t pos = head + j;
  const int64_t sep = head + n;

  bool keep = m;
  bool keep_sep = (sep >= 0 && sep < cap);
  int64_t later = head + n + 1;
  for (int g = f + 1; g < num_docs; ++g) {
    int64_t req_g = static_cast<int64_t>(docs[2 * g]);
    int64_t end_g = static_cast<int64_t>(total_len[req_g]);
    int64_t start_g = static_cast<int64_t>(docs[2 * g + 1]);
    if (end_g - (cap - 1) > start_g) start_g = end_g - (cap - 1);
    int64_t n_g = (end_g > start_g) ? (end_g - start_g) : 0;
    if (later + n_g + 1 > cap) later = 0;
    if (pos >= later && pos <= later + n_g) keep = false;
    if (sep >= later && sep <= later + n_g) keep_sep = false;
    later += n_g + 1;
  }

  if (blk == 0 && tid == 0) {
    if (keep_sep) corpus[sep] = -1;
    if (f == num_docs - 1) {
      head_out[0] = sep + 1;
      doc_seq_out[0] = doc_seq + 1;
    }
  }

  const int32_t* row = token_ids + req * token_ids_stride + start;
  if (keep) corpus[pos] = row[j];

  if (m) {
    const int64_t slot = doc_seq % kBucketSlots;
    const int64_t val = (doc_seq << 32) | pos;
    int64_t hv = 0;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      int32_t t = (j - 1 - d >= 0) ? row[j - 1 - d] : 0;
      hv = suffix_hash_step(hv, t);
      if (d == 1 && j >= 2) {
        int64_t idx2 =
            (num_buckets + suffix_bucket(hv, num_buckets)) * kBucketSlots +
            slot;
        atomic_max_i64(table + idx2, val);
      }
      if (d == 3 && j >= 4) {
        int64_t idx4 = suffix_bucket(hv, num_buckets) * kBucketSlots + slot;
        atomic_max_i64(table + idx4, val);
      }
    }
  }
}

__global__ __launch_bounds__(kWave) void suffix_commit_ingest_state_kernel(
    int64_t* __restrict__ corpus_head, int64_t* __restrict__ doc_seq,
    const int64_t* __restrict__ ingest_out) {
  if (threadIdx.x == 0) {
    corpus_head[0] = ingest_out[0];
    doc_seq[0] = ingest_out[1];
  }
}

// ---------------------------------------------------------------------------
// 4. Adaptive acceptance stats observer kernel.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kWave) void suffix_observe_kernel(
    const void* __restrict__ idx_mapping, bool idx_i64,
    const int32_t* __restrict__ num_sampled,
    const int32_t* __restrict__ num_rejected,
    int64_t* __restrict__ accept_stats, int32_t* __restrict__ last_bucket,
    const int32_t* __restrict__ last_valid, int W) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t req = read_idx(idx_mapping, b, idx_i64);
  const int64_t bucket = static_cast<int64_t>(last_bucket[req]);
  const int64_t ns = static_cast<int64_t>(num_sampled[b]);
  if (bucket < 0 || ns <= 0) return;

  const int64_t n_acc = ns - 1;
  const int64_t n_ver = n_acc + static_cast<int64_t>(num_rejected[b]);
  const int64_t n_val = static_cast<int64_t>(last_valid[req]);

  for (int j = tid; j < W; j += kWave) {
    if (j <= n_acc && j < n_ver && j < n_val) {
      auto* st = reinterpret_cast<unsigned long long*>(
          accept_stats + (bucket * W + j) * 2);
      if (j < n_acc) atomicAdd(st, 1ULL);
      atomicAdd(st + 1, 1ULL);
    }
  }
  if (tid == 0) last_bucket[req] = -1;
}

// ---------------------------------------------------------------------------
// 5. One-hot draft_logits sync kernels (fp32 and bf16, sparse and dense).
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ T neg_inf_val();

template <>
__device__ __forceinline__ float neg_inf_val<float>() {
  return -std::numeric_limits<float>::infinity();
}

template <>
__device__ __forceinline__ __hip_bfloat16 neg_inf_val<__hip_bfloat16>() {
  return __float2bfloat16(-std::numeric_limits<float>::infinity());
}

template <typename T>
__device__ __forceinline__ T zero_val();

template <>
__device__ __forceinline__ float zero_val<float>() {
  return 0.0f;
}

template <>
__device__ __forceinline__ __hip_bfloat16 zero_val<__hip_bfloat16>() {
  return __float2bfloat16(0.0f);
}

template <typename T>
__global__ __launch_bounds__(kWave) void suffix_sync_sparse_logits_kernel(
    T* __restrict__ draft_logits, int64_t stride0, int64_t stride1,
    int64_t vocab_size, const int32_t* __restrict__ row_mapping,
    const void* __restrict__ idx_mapping, bool idx_i64,
    const int8_t* __restrict__ used_suffix,
    const int64_t* __restrict__ out_drafts, int64_t out_stride,
    int64_t* __restrict__ prev_suffix_tok,
    const int64_t* __restrict__ cached_cand, int top_k, int W, int k_neural,
    int eff_k_neural) {
  const int64_t flat = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t b = flat / W;
  const int step = static_cast<int>(flat % W);

  const int64_t req = read_idx(idx_mapping, b, idx_i64);
  const int64_t row =
      (row_mapping != nullptr) ? static_cast<int64_t>(row_mapping[req]) : req;
  if (row < 0) return;

  T* slot_base = draft_logits + row * stride0 + step * stride1;
  int64_t* prev_ptr = prev_suffix_tok + row * W + step;
  const int64_t prev_tok = prev_ptr[0];
  const bool use_suf = (used_suffix[b] != 0);
  const bool is_trailing = (step >= eff_k_neural);

  if (prev_tok >= 0 && prev_tok < vocab_size) {
    bool clear_prev = use_suf || is_trailing;
    if (!clear_prev && cached_cand != nullptr && step < k_neural) {
      bool found = false;
      const int64_t* cands =
          cached_cand + (row * k_neural + step) * static_cast<int64_t>(top_k);
      for (int i = tid; i < top_k; i += kWave) {
        if (cands[i] == prev_tok) found = true;
      }
      if (__ballot(found) == 0ULL) clear_prev = true;
    }
    if (clear_prev && tid == 0) {
      slot_base[prev_tok] = neg_inf_val<T>();
    }
  }

  if (use_suf || is_trailing) {
    if (cached_cand != nullptr && step < k_neural) {
      const int64_t* cands =
          cached_cand + (row * k_neural + step) * static_cast<int64_t>(top_k);
      for (int i = tid; i < top_k; i += kWave) {
        int64_t c = cands[i];
        if (c >= 0 && c < vocab_size) slot_base[c] = neg_inf_val<T>();
      }
    }
    __threadfence_block();
    if (tid == 0) {
      int64_t tok = out_drafts[b * out_stride + step];
      if (tok >= 0 && tok < vocab_size) {
        slot_base[tok] = zero_val<T>();
        prev_ptr[0] = tok;
      } else {
        prev_ptr[0] = -1;
      }
    }
  } else if (tid == 0) {
    prev_ptr[0] = -1;
  }
}

template <typename T>
__global__ __launch_bounds__(kSyncBlock) void suffix_sync_dense_logits_kernel(
    T* __restrict__ draft_logits, int64_t stride0, int64_t stride1,
    int64_t vocab_size, const int32_t* __restrict__ row_mapping,
    const void* __restrict__ idx_mapping, bool idx_i64,
    const int8_t* __restrict__ used_suffix,
    const int64_t* __restrict__ out_drafts, int64_t out_stride,
    int64_t* __restrict__ prev_suffix_tok, int W, int k_neural,
    int eff_k_neural) {
  const int64_t flat = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t b = flat / W;
  const int step = static_cast<int>(flat % W);

  const bool use_suf = (used_suffix[b] != 0);
  if (!use_suf && step < eff_k_neural) return;

  const int64_t req = read_idx(idx_mapping, b, idx_i64);
  const int64_t row =
      (row_mapping != nullptr) ? static_cast<int64_t>(row_mapping[req]) : req;
  if (row < 0) return;

  T* slot_base = draft_logits + row * stride0 + step * stride1;
  const int64_t tok = out_drafts[b * out_stride + step];
  const bool valid_tok = (tok >= 0 && tok < vocab_size);
  const int64_t next_state = valid_tok ? tok : -1;

  if (step >= k_neural) {
    int64_t* prev_ptr = prev_suffix_tok + row * W + step;
    const int64_t prev_tok = prev_ptr[0];
    if (prev_tok >= -1) {
      if (tid == 0) {
        if (!(valid_tok && prev_tok == tok)) {
          if (prev_tok >= 0 && prev_tok < vocab_size) {
            slot_base[prev_tok] = neg_inf_val<T>();
          }
          if (valid_tok) {
            slot_base[tok] = zero_val<T>();
          }
          prev_ptr[0] = next_state;
        }
      }
      return;
    }
  }

  const T ninf = neg_inf_val<T>();
  const T zval = zero_val<T>();
  for (int64_t v = tid; v < vocab_size; v += kSyncBlock) {
    slot_base[v] = (v == tok) ? zval : ninf;
  }
  if (step >= k_neural && tid == 0) {
    prev_suffix_tok[row * W + step] = next_state;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Host entry points
// ---------------------------------------------------------------------------

void suffix_cascade_propose(
    const torch::Tensor& token_ids, const torch::Tensor& idx_mapping,
    const torch::Tensor& total_len, const torch::Tensor& num_sampled,
    const torch::Tensor& last_sampled, const torch::Tensor& neural_drafts,
    torch::Tensor& scratch, const torch::Tensor& corpus,
    const torch::Tensor& table, torch::Tensor& out_drafts,
    torch::Tensor& used_suffix, torch::Tensor& match_len_out,
    torch::Tensor& num_valid_out,
    const std::optional<torch::Tensor>& accept_stats,
    const std::optional<torch::Tensor>& last_bucket,
    const std::optional<torch::Tensor>& last_valid,
    const std::optional<torch::Tensor>& neural_conf,
    const std::optional<torch::Tensor>& out_conf,
    const std::optional<torch::Tensor>& neural_valid, int64_t eff_k_neural,
    int64_t max_depth, int64_t min_match, int64_t min_valid,
    int64_t max_model_len, bool has_corpus, bool adaptive, bool extend) {
  TORCH_CHECK(token_ids.is_cuda() && token_ids.scalar_type() == torch::kInt32,
              "suffix_cascade_propose: token_ids must be CUDA int32");
  TORCH_CHECK(idx_mapping.is_cuda() &&
                  (idx_mapping.scalar_type() == torch::kInt32 ||
                   idx_mapping.scalar_type() == torch::kInt64),
              "suffix_cascade_propose: idx_mapping must be CUDA int32/int64");
  TORCH_CHECK(total_len.is_cuda() && total_len.scalar_type() == torch::kInt32,
              "suffix_cascade_propose: total_len must be CUDA int32");
  TORCH_CHECK(num_sampled.is_cuda() &&
                  num_sampled.scalar_type() == torch::kInt32,
              "suffix_cascade_propose: num_sampled must be CUDA int32");
  TORCH_CHECK(last_sampled.is_cuda() &&
                  last_sampled.scalar_type() == torch::kInt64,
              "suffix_cascade_propose: last_sampled must be CUDA int64");
  TORCH_CHECK(neural_drafts.is_cuda() &&
                  (neural_drafts.scalar_type() == torch::kInt64 ||
                   neural_drafts.scalar_type() == torch::kInt32),
              "suffix_cascade_propose: neural_drafts must be CUDA int32/int64");
  TORCH_CHECK(scratch.is_cuda() && scratch.scalar_type() == torch::kInt64,
              "suffix_cascade_propose: scratch must be CUDA int64");
  TORCH_CHECK(out_drafts.is_cuda() && out_drafts.scalar_type() == torch::kInt64,
              "suffix_cascade_propose: out_drafts must be CUDA int64");
  TORCH_CHECK(used_suffix.is_cuda() &&
                  used_suffix.scalar_type() == torch::kInt8,
              "suffix_cascade_propose: used_suffix must be CUDA int8");

  const int64_t B = out_drafts.size(0);
  const int64_t W = out_drafts.size(1);
  if (B == 0 || W == 0) return;

  TORCH_CHECK(B <= 65535, "suffix_cascade_propose: B > 65535");
  TORCH_CHECK(W <= kMaxW, "suffix_cascade_propose: W > 64");
  TORCH_CHECK(token_ids.stride(1) == 1 && out_drafts.stride(1) == 1 &&
                  neural_drafts.stride(1) == 1 && scratch.stride(1) == 1,
              "suffix_cascade_propose: last dim must be contiguous");

  const int64_t n_blocks =
      std::min<int64_t>((max_model_len + kScanBlock - 1) / kScanBlock,
                        scratch.size(1));
  TORCH_CHECK(n_blocks > 0, "suffix_cascade_propose: n_blocks must be > 0");

  const bool idx_i64 = (idx_mapping.scalar_type() == torch::kInt64);
  const bool neural_i64 = (neural_drafts.scalar_type() == torch::kInt64);
  const int64_t lp1 = max_model_len + 1;
  const int64_t num_buckets = has_corpus ? table.size(1) : 0;
  const int64_t corpus_len = has_corpus ? corpus.numel() : 0;
  if (has_corpus) {
    TORCH_CHECK(corpus.is_cuda() && corpus.scalar_type() == torch::kInt32,
                "suffix_cascade_propose: corpus must be CUDA int32");
    TORCH_CHECK(table.is_cuda() && table.scalar_type() == torch::kInt64 &&
                    table.dim() == 3 && table.size(0) == 2 &&
                    table.size(2) == kBucketSlots &&
                    (num_buckets & (num_buckets - 1)) == 0,
                "suffix_cascade_propose: table must be [2, pow2, 8] int64");
  }

  const int64_t* stats_ptr = nullptr;
  int32_t* lb_ptr = nullptr;
  int32_t* lv_ptr = nullptr;
  const float* nconf_ptr = nullptr;
  int64_t nconf_stride = 0;
  float* oconf_ptr = nullptr;
  int64_t oconf_stride = 0;
  bool* nvalid_ptr = nullptr;
  int64_t nvalid_stride = 0;
  bool has_nv = false;
  if (adaptive) {
    TORCH_CHECK(accept_stats.has_value() && last_bucket.has_value() &&
                    last_valid.has_value() && neural_conf.has_value() &&
                    out_conf.has_value(),
                "suffix_cascade_propose: adaptive requires stats/conf tensors");
    stats_ptr = accept_stats->data_ptr<int64_t>();
    lb_ptr = last_bucket->data_ptr<int32_t>();
    lv_ptr = last_valid->data_ptr<int32_t>();
    nconf_ptr = neural_conf->data_ptr<float>();
    nconf_stride = neural_conf->stride(0);
    oconf_ptr = out_conf->data_ptr<float>();
    oconf_stride = out_conf->stride(0);
    if (neural_valid.has_value()) {
      nvalid_ptr = neural_valid->data_ptr<bool>();
      nvalid_stride = neural_valid->stride(0);
      has_nv = true;
    }
  }

  c10::DeviceGuard guard(token_ids.device());
  hipStream_t stream = at::hip::getCurrentHIPStream().stream();

  dim3 scan_grid(static_cast<unsigned int>(n_blocks),
                 static_cast<unsigned int>(B));
  hipLaunchKernelGGL(
      suffix_local_scan_kernel, scan_grid, dim3(kScanBlock), 0, stream,
      token_ids.data_ptr<int32_t>(), token_ids.stride(0),
      idx_mapping.data_ptr(), idx_i64, total_len.data_ptr<int32_t>(),
      num_sampled.data_ptr<int32_t>(), neural_drafts.data_ptr(),
      neural_drafts.stride(0), neural_i64, scratch.data_ptr<int64_t>(),
      scratch.stride(0), lp1, static_cast<int>(eff_k_neural),
      static_cast<int>(max_depth), extend);

  SuffixMergeArgs args{
      token_ids.stride(0),
      neural_drafts.stride(0),
      scratch.stride(0),
      n_blocks,
      lp1,
      corpus_len,
      num_buckets,
      out_drafts.stride(0),
      nconf_stride,
      oconf_stride,
      nvalid_stride,
      static_cast<int32_t>(W),
      static_cast<int32_t>(neural_drafts.size(1)),
      static_cast<int32_t>(eff_k_neural),
      static_cast<int32_t>(max_depth),
      static_cast<int32_t>(min_match),
      static_cast<int32_t>(min_valid),
      static_cast<uint8_t>((idx_i64 ? 1u : 0u) | (neural_i64 ? 2u : 0u) |
                           (has_corpus ? 4u : 0u) | (adaptive ? 8u : 0u) |
                           (has_nv ? 16u : 0u) | (extend ? 32u : 0u)),
  };

  hipLaunchKernelGGL(
      suffix_finalize_merge_kernel, dim3(static_cast<unsigned int>(B)),
      dim3(kMergeBlock), 0, stream, token_ids.data_ptr<int32_t>(),
      idx_mapping.data_ptr(), total_len.data_ptr<int32_t>(),
      num_sampled.data_ptr<int32_t>(), last_sampled.data_ptr<int64_t>(),
      neural_drafts.data_ptr(), scratch.data_ptr<int64_t>(),
      has_corpus ? corpus.data_ptr<int32_t>() : nullptr,
      has_corpus ? table.data_ptr<int64_t>() : nullptr,
      out_drafts.data_ptr<int64_t>(), used_suffix.data_ptr<int8_t>(),
      match_len_out.data_ptr<int32_t>(), num_valid_out.data_ptr<int32_t>(),
      stats_ptr, lb_ptr, lv_ptr, nconf_ptr, oconf_ptr, nvalid_ptr, args);
}

void suffix_corpus_ingest(const torch::Tensor& token_ids,
                          const torch::Tensor& docs,
                          const torch::Tensor& total_len,
                          torch::Tensor& corpus, torch::Tensor& corpus_head,
                          torch::Tensor& doc_seq, torch::Tensor& ingest_out,
                          torch::Tensor& table, int64_t max_model_len) {
  TORCH_CHECK(token_ids.is_cuda() && token_ids.scalar_type() == torch::kInt32,
              "suffix_corpus_ingest: token_ids must be CUDA int32");
  TORCH_CHECK(docs.is_cuda() && docs.scalar_type() == torch::kInt32,
              "suffix_corpus_ingest: docs must be CUDA int32");
  TORCH_CHECK(corpus.is_cuda() && corpus.scalar_type() == torch::kInt32,
              "suffix_corpus_ingest: corpus must be CUDA int32");
  TORCH_CHECK(table.is_cuda() && table.scalar_type() == torch::kInt64 &&
                  table.dim() == 3 && table.size(0) == 2 &&
                  table.size(2) == kBucketSlots,
              "suffix_corpus_ingest: table must be [2, pow2, 8] int64");

  const int64_t num_docs = docs.numel() / 2;
  const int64_t corpus_len = corpus.numel();
  if (num_docs <= 0 || corpus_len <= 1) return;
  TORCH_CHECK(num_docs <= 65535, "suffix_corpus_ingest: num_docs > 65535");

  const int64_t num_buckets = table.size(1);
  TORCH_CHECK(num_buckets > 0 && (num_buckets & (num_buckets - 1)) == 0,
              "suffix_corpus_ingest: num_buckets must be power of 2");
  const int64_t n_blocks =
      std::max<int64_t>(1, (max_model_len + kIngestBlock - 1) / kIngestBlock);

  c10::DeviceGuard guard(token_ids.device());
  hipStream_t stream = at::hip::getCurrentHIPStream().stream();

  dim3 grid(static_cast<unsigned int>(n_blocks),
            static_cast<unsigned int>(num_docs));
  hipLaunchKernelGGL(
      suffix_corpus_ingest_kernel, grid, dim3(kIngestBlock), 0, stream,
      token_ids.data_ptr<int32_t>(), token_ids.stride(0),
      docs.data_ptr<int32_t>(), static_cast<int>(num_docs),
      total_len.data_ptr<int32_t>(), corpus.data_ptr<int32_t>(), corpus_len,
      corpus_head.data_ptr<int64_t>(), doc_seq.data_ptr<int64_t>(),
      ingest_out.data_ptr<int64_t>(), ingest_out.data_ptr<int64_t>() + 1,
      table.data_ptr<int64_t>(), num_buckets);

  hipLaunchKernelGGL(suffix_commit_ingest_state_kernel, dim3(1), dim3(kWave), 0,
                     stream, corpus_head.data_ptr<int64_t>(),
                     doc_seq.data_ptr<int64_t>(),
                     ingest_out.data_ptr<int64_t>());
}

void suffix_observe(const torch::Tensor& idx_mapping,
                    const torch::Tensor& num_sampled,
                    const torch::Tensor& num_rejected,
                    torch::Tensor& accept_stats, torch::Tensor& last_bucket,
                    const torch::Tensor& last_valid) {
  const int64_t B = idx_mapping.numel();
  const int64_t W = accept_stats.size(1);
  if (B == 0 || W == 0) return;

  const bool idx_i64 = (idx_mapping.scalar_type() == torch::kInt64);
  c10::DeviceGuard guard(idx_mapping.device());
  hipStream_t stream = at::hip::getCurrentHIPStream().stream();

  hipLaunchKernelGGL(
      suffix_observe_kernel, dim3(static_cast<unsigned int>(B)), dim3(kWave), 0,
      stream, idx_mapping.data_ptr(), idx_i64,
      num_sampled.data_ptr<int32_t>(), num_rejected.data_ptr<int32_t>(),
      accept_stats.data_ptr<int64_t>(), last_bucket.data_ptr<int32_t>(),
      last_valid.data_ptr<int32_t>(), static_cast<int>(W));
}

void suffix_cascade_sync_logits(
    torch::Tensor& draft_logits,
    const std::optional<torch::Tensor>& row_mapping,
    const torch::Tensor& idx_mapping, const torch::Tensor& used_suffix,
    const torch::Tensor& out_drafts, torch::Tensor& prev_suffix_tok,
    const std::optional<torch::Tensor>& cached_cand, int64_t eff_k_neural,
    int64_t k_neural) {
  TORCH_CHECK(draft_logits.is_cuda() && draft_logits.dim() == 3,
              "suffix_cascade_sync_logits: draft_logits must be 3D CUDA");
  const int64_t B = out_drafts.size(0);
  const int64_t W = out_drafts.size(1);
  if (B == 0 || W == 0) return;

  const int64_t vocab_size = draft_logits.size(2);
  const int64_t total = B * W;
  const bool idx_i64 = (idx_mapping.scalar_type() == torch::kInt64);
  const int32_t* rm_ptr =
      row_mapping.has_value() ? row_mapping->data_ptr<int32_t>() : nullptr;

  c10::DeviceGuard guard(draft_logits.device());
  hipStream_t stream = at::hip::getCurrentHIPStream().stream();

  const bool is_sparse = cached_cand.has_value();
  const int64_t* cand_ptr =
      is_sparse ? cached_cand->data_ptr<int64_t>() : nullptr;
  const int top_k = is_sparse ? static_cast<int>(cached_cand->size(2)) : 0;

  if (draft_logits.scalar_type() == torch::kFloat32) {
    if (is_sparse) {
      hipLaunchKernelGGL(
          suffix_sync_sparse_logits_kernel<float>,
          dim3(static_cast<unsigned int>(total)), dim3(kWave), 0, stream,
          draft_logits.data_ptr<float>(), draft_logits.stride(0),
          draft_logits.stride(1), vocab_size, rm_ptr, idx_mapping.data_ptr(),
          idx_i64, used_suffix.data_ptr<int8_t>(),
          out_drafts.data_ptr<int64_t>(), out_drafts.stride(0),
          prev_suffix_tok.data_ptr<int64_t>(), cand_ptr, top_k,
          static_cast<int>(W), static_cast<int>(k_neural),
          static_cast<int>(eff_k_neural));
    } else {
      hipLaunchKernelGGL(
          suffix_sync_dense_logits_kernel<float>,
          dim3(static_cast<unsigned int>(total)), dim3(kSyncBlock), 0, stream,
          draft_logits.data_ptr<float>(), draft_logits.stride(0),
          draft_logits.stride(1), vocab_size, rm_ptr, idx_mapping.data_ptr(),
          idx_i64, used_suffix.data_ptr<int8_t>(),
          out_drafts.data_ptr<int64_t>(), out_drafts.stride(0),
          prev_suffix_tok.data_ptr<int64_t>(), static_cast<int>(W),
          static_cast<int>(k_neural), static_cast<int>(eff_k_neural));
    }
  } else if (draft_logits.scalar_type() == torch::kBFloat16) {
    auto* dl_ptr =
        reinterpret_cast<__hip_bfloat16*>(draft_logits.data_ptr<at::BFloat16>());
    if (is_sparse) {
      hipLaunchKernelGGL(
          suffix_sync_sparse_logits_kernel<__hip_bfloat16>,
          dim3(static_cast<unsigned int>(total)), dim3(kWave), 0, stream,
          dl_ptr, draft_logits.stride(0), draft_logits.stride(1), vocab_size,
          rm_ptr, idx_mapping.data_ptr(), idx_i64,
          used_suffix.data_ptr<int8_t>(), out_drafts.data_ptr<int64_t>(),
          out_drafts.stride(0), prev_suffix_tok.data_ptr<int64_t>(), cand_ptr,
          top_k, static_cast<int>(W), static_cast<int>(k_neural),
          static_cast<int>(eff_k_neural));
    } else {
      hipLaunchKernelGGL(
          suffix_sync_dense_logits_kernel<__hip_bfloat16>,
          dim3(static_cast<unsigned int>(total)), dim3(kSyncBlock), 0, stream,
          dl_ptr, draft_logits.stride(0), draft_logits.stride(1), vocab_size,
          rm_ptr, idx_mapping.data_ptr(), idx_i64,
          used_suffix.data_ptr<int8_t>(), out_drafts.data_ptr<int64_t>(),
          out_drafts.stride(0), prev_suffix_tok.data_ptr<int64_t>(),
          static_cast<int>(W), static_cast<int>(k_neural),
          static_cast<int>(eff_k_neural));
    }
  } else {
    TORCH_CHECK(false,
                "suffix_cascade_sync_logits: draft_logits must be fp32 or bf16");
  }
}

}  // namespace strix
