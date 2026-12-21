// SPDX-License-Identifier: GPL-3.0-only
// Mistral 5 / NemoChonk sparse MQA decode on the flat fp8_ds_mla KV cache:
// each query row attends over its own top-k selected cache rows (up to ~2k),
// all query heads over the single MQA KV head, head_dim 256.
//
// The WMMA form of the fork's sparse_mqa_triton.py: a block owns one token's
// 16 query heads (one WMMA column each) over 16 of its selected keys a step,
// two waves per block splitting head_dim's 256 in half (qsa_decode_fp8.hip's
// architecture at D = 256). The 528-byte rows hold [K e4m3 (256) | V e4m3
// (256) | k_s0, k_s1, v_s0, v_s1] with an fp32 scale per 128-d group, so e4m3
// widens exactly to bf16 holding value * 2^-8 (fp8_mqa_logits.hip's
// e4m3x4_bf16): the 2^-8 folds once into the score's scale and once into the
// output's, and the per-group scales fold into the score once the two
// head_dim halves' partial dots are reunited (this wave's K group on its own
// partial, the other's on the one read back through s_x) and into P (per
// key, this wave's V group), never into a decoded element.
//
// A token's selection is split over blocks so a few rows still fill the GPU
// (the fork's chunk split, whole 16-key steps); sparse_mqa_fp8_merge_kernel
// combines the partial softmaxes. A 16-key tile whose keys are all invalid
// (-1 / out of range / past the token's count) is skipped without touching
// KV, uniformly across the block. A step's keys are read a step early and its
// scattered rows leave in one group before its barrier, so the selection's
// pointer chase and the rows' latency run under the step before them.
// max_logits / lse come back base-e, the fork's contract: m * ln2 and
// (m + log2(l)) * ln2, +inf when a row saw no key. CUDA-graph safe: fixed
// launches, no allocation, no sync.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kHead = 256;      // head_dim (K and V)
constexpr int kHalf = 128;     // d per wave (also the fp32 scale groups)
constexpr int kRowBytes = 528; // [K 256 | V 256 | 4 fp32 scales]
constexpr int kBN = 16;         // keys per WMMA step
constexpr int kThreads = 64;    // 2 waves: the head_dim halves
constexpr int kPV = 24;         // s_vt row pitch (keys; +8 cuts 4-way bank conflicts)
constexpr float kLogE2 = 0.6931471805599453f;

__device__ __forceinline__ uint32_t fp8_pair_half_bits(uint32_t q) {
  return ((q & 0x7Fu) << 7) | ((q & 0x80u) << 8) | ((q & 0x7F00u) << 15) |
         ((q & 0x8000u) << 16);
}

// Four e4m3 bytes -> two bf16 pairs (bytes 0, 1 in lo; 2, 3 in hi) holding
// value / 2^8, exact (subnormals included).
__device__ __forceinline__ void e4m3x4_bf16(uint32_t q, uint32_t& lo, uint32_t& hi) {
  const uint32_t l = fp8_pair_half_bits(q), h = fp8_pair_half_bits(q >> 16);
  const __half2 a = *reinterpret_cast<const __half2*>(&l);
  const __half2 b = *reinterpret_cast<const __half2*>(&h);
  lo = __builtin_amdgcn_perm(__float_as_uint(__half2float(a.y)),
                             __float_as_uint(__half2float(a.x)), 0x07060302u);
  hi = __builtin_amdgcn_perm(__float_as_uint(__half2float(b.y)),
                             __float_as_uint(__half2float(b.x)), 0x07060302u);
}

// Sixteen e4m3 bytes (a uint4) -> a bf16x16 in byte order; byte m of word
// m / 4 lands in pair 2 * (m >> 2) + ((m >> 1) & 1), low or high half as m
// is even or odd.
__device__ __forceinline__ bf16x16 e4m3x16_bf16(const uint4& raw) {
  const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
  uint32_t p[8];
#pragma unroll
  for (int e = 0; e < 4; ++e) e4m3x4_bf16(w[e], p[2 * e], p[2 * e + 1]);
  bf16x16 f;
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    const uint32_t pr = p[2 * (m >> 2) + ((m >> 1) & 1)];
    f[m] = static_cast<short>((m & 1) ? (pr >> 16) : (pr & 0xffffu));
  }
  return f;
}

// load_frag_bf16 as one bit cast of its two 16-byte LDS loads: the same 32
// bytes of row (lane % 16) in the same order, without the eight 32-bit words
// being taken apart and re-packed around every WMMA. `ld == 0` reads the one
// row every lane shares (q's fragments), any other pitch the transposed V.
__device__ __forceinline__ bf16x16 load_frag_v2(const uint16_t* base, int64_t ld,
                                                int lane) {
  typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
  const uint4* p = reinterpret_cast<const uint4*>(base + (lane % 16) * ld);
  const uint4 lo = p[0], hi = p[1];
  const u32x8 v = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  return __builtin_bit_cast(bf16x16, v);
}

// One 16-key step's keys, read a step ahead of the rows they point at: this
// lane's own key (the tile's lo) and the tile's live-key mask, from the two
// index words every lane of the block shares. Knowing them early keeps the
// selection's pointer chase off the step's critical path -- the row reads of
// step k0 leave while step k0 - kBN still computes. An invalid key reads
// nothing at all and a tile with none costs its two index words only.
struct kv_key {
  int r;
  uint32_t mask;
};

__device__ __forceinline__ kv_key gather_key(const int32_t* irow, int k0,
                                            int keys, int num_rows, int lo) {
  kv_key s;
  const int r = lo < keys ? irow[k0 + lo] : -1;
  const bool valid = r >= 0 && r < num_rows;
  s.mask = __ballot(valid);
  s.r = valid ? r : -1;
  return s;
}

// Block (split, head group, token): 16 heads over one token's selection.
// Wave `half` owns d in [half * 128, half * 128 + 128); lane l is head
// l % 16 (WMMA column lo) and carries key 2 * e + l / 16 of every 16-key
// step (WMMA row hi). K decodes straight to registers (lane lo's key), V
// stages transposed in LDS across all 64 threads. Per step all LDS writes
// sit between the two barriers and all LDS reads after the second, so a
// skipped tile branches before the first one and the barriers stay uniform.
// The step's keys are read the step before (gather_key) and its rows all
// leave in one group before the barrier, so the barrier and the previous
// step's tail cover the scatter's latency; nothing is buffered but registers.
template <int PV, bool SPLIT_K>
__global__ __launch_bounds__(kThreads) void sparse_mqa_fp8_kernel(
    uint16_t* __restrict__ out, float* __restrict__ max_logits,
    float* __restrict__ lse, const uint16_t* __restrict__ q,
    const uint8_t* __restrict__ kv, const int32_t* __restrict__ indices,
    const int32_t* __restrict__ topk_length, int num_rows, int heads, int topk,
    int64_t sq_t, int64_t sq_h, int64_t kv_stride, int64_t si_t, int64_t so_t,
    int64_t so_h, int num_splits, float scale_log2, float* __restrict__ ws_o,
    float* __restrict__ ws_ml) {
  __shared__ __attribute__((aligned(16))) uint16_t s_vt[kHead * PV];
  __shared__ __attribute__((aligned(16))) float s_ks[2][kBN], s_vs[2][kBN];
  __shared__ __attribute__((aligned(16))) float s_x[2][kWave][8];

  const int split = blockIdx.x, group = blockIdx.y;
  const int64_t token = blockIdx.z;
  const int tid = threadIdx.x, half = tid / kWave, lane = tid % kWave;
  const int lo = lane % 16, hi = lane / 16;
  const int h = group * 16 + lo;
  const bool head_mask = h < heads;
  const int h_safe = head_mask ? h : heads - 1;

  const int32_t* irow = indices + token * si_t;
  const int32_t* counts = topk_length ? topk_length + token : nullptr;
  // The fork's split: whole 16-key steps of the selection, clamped to the
  // token's own key count.
  const int chunk = ((topk + num_splits * kBN - 1) / (num_splits * kBN)) * kBN;
  const int k_lo = split * chunk;
  const int eff = counts ? min(topk, counts[0]) : topk;
  const int k_hi = min(k_lo + chunk, eff);

  bf16x16 qf[kHalf / 16];
  {
    const uint16_t* qrow = q + token * sq_t + h_safe * sq_h + half * kHalf;
#pragma unroll
    for (int kk = 0; kk < kHalf / 16; ++kk)
      qf[kk] = load_frag_v2(qrow + kk * 16, 0, 0);
  }
  f32x8 o_acc[kHalf / 16];
#pragma unroll
  for (int i = 0; i < kHalf / 16; ++i) o_acc[i] = f32x8{};
  float m_run = -INFINITY, l_run = 0.f;
  const uint32_t p_sel = hi ? 0x03020706u : 0x07060302u;

  // Each step's keys are read before the step itself, so its row reads leave
  // as early as the selection allows.
  kv_key cur = gather_key(irow, k_lo, k_hi - k_lo, num_rows, lo);
  for (int k0 = k_lo; k0 < k_hi; k0 += kBN) {
    // A step whose keys are all invalid (-1 / out of range / past the token's
    // count) reads nothing, so it takes neither barrier; every lane of the
    // block reads the same mask, so the skip is uniform across it.
    if (!cur.mask) {
      cur = gather_key(irow, k0 + kBN, k_hi - k0 - kBN, num_rows, lo);
      continue;
    }
    const uint32_t mask = cur.mask;

    // The whole step's reads -- this lane's scales, K and V -- leave in one
    // group before the barrier; scl is loaded once per key (tid < kBN).
    const uint8_t* row = kv + int64_t(max(cur.r, 0)) * kv_stride;
    const int vd0 = (tid / kBN) * 16;
    constexpr int kKLoads = SPLIT_K ? (kHalf / 32) : (kHalf / 16);
    float4 scl = float4{};
    uint4 kraw[kKLoads], vraw[4];
    if (cur.r >= 0) {
      if (tid < kBN) scl = *reinterpret_cast<const float4*>(row + 2 * kHead);
#pragma unroll
      for (int i = 0; i < kKLoads; ++i) {
        const int off = SPLIT_K ? (hi * kKLoads + i) * 16 : i * 16;
        kraw[i] = *reinterpret_cast<const uint4*>(row + half * kHalf + off);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
        vraw[i] =
            *reinterpret_cast<const uint4*>(row + kHead + vd0 + i * kThreads);
    } else {
      // An invalid key stages zeros: its P is zero, and a zero weight must
      // not pick up a NaN from whatever row the pointer clamped to.
#pragma unroll
      for (int i = 0; i < kKLoads; ++i) kraw[i] = uint4{};
#pragma unroll
      for (int i = 0; i < 4; ++i) vraw[i] = uint4{};
    }
    kv_key next = gather_key(irow, k0 + kBN, k_hi - k0 - kBN, num_rows, lo);

    // Scales and V land in LDS, K in registers; the barrier also ends the
    // previous step's LDS reads before this one overwrites them.
    barrier();
    if (tid < kBN) {
      s_ks[0][lo] = scl.x;
      s_ks[1][lo] = scl.y;
      s_vs[0][lo] = scl.z;
      s_vs[1][lo] = scl.w;
    }
    // V: 16 keys x 256 d over the 64 threads, a thread's four 16-byte chunks
    // all of its key (lo), staged transposed for the P @ V fragment loads.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const bf16x16 vf = e4m3x16_bf16(vraw[i]);
      const int vd = vd0 + i * kThreads;
#pragma unroll
      for (int m = 0; m < 16; ++m)
        s_vt[(vd + m) * PV + lo] = static_cast<uint16_t>(vf[m]);
    }

    // This wave's raw partial scores (the K group scales fold in only once
    // the halves are reunited, each partial under its own group's scale).
    f32x8 sc = f32x8{};
    if constexpr (SPLIT_K) {
      typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
#pragma unroll
      for (int i = 0; i < kKLoads; ++i) {
        const bf16x16 km = e4m3x16_bf16(kraw[i]);
        const u32x8 mw = __builtin_bit_cast(u32x8, km);
        u32x8 a0, a1;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          const uint32_t ow = static_cast<uint32_t>(
              xor_shuffle_b32(static_cast<int>(mw[w]), 16));
          a0[w] = hi ? ow : mw[w];
          a1[w] = hi ? mw[w] : ow;
        }
        sc = wmma_bf16(__builtin_bit_cast(bf16x16, a0), qf[i], sc);
        sc = wmma_bf16(__builtin_bit_cast(bf16x16, a1), qf[kKLoads + i], sc);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < kHalf / 16; ++kk)
        sc = wmma_bf16(e4m3x16_bf16(kraw[kk]), qf[kk], sc);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) s_x[half][lane][e] = sc[e];
    barrier();

    float m_loc = -INFINITY;
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int key = 2 * e + hi;
      const float part =
          sc[e] * s_ks[half][key] + s_x[1 - half][lane][e] * s_ks[1 - half][key];
      v[e] = (mask >> key) & 1u ? part * scale_log2 : -INFINITY;
      m_loc = fmaxf(m_loc, v[e]);
    }
    m_loc = fmaxf(m_loc, xor_shuffle_f32(m_loc, 16));
    const float m_new = fmaxf(m_run, m_loc);
    // -inf - -inf would be NaN; qsa_decode_fp8.hip's m_ref keeps exp2 sane.
    const float m_ref = m_new == -INFINITY ? 0.f : m_new;
    const float alpha = __builtin_amdgcn_exp2f(m_run - m_ref);
    if (__any(alpha != 1.f)) {
#pragma unroll
      for (int dt = 0; dt < kHalf / 16; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) o_acc[dt][e] *= alpha;
    }
    float l_loc = 0.f;
    bf16x16 pf;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int key = 2 * e + hi;
      const float p = __builtin_amdgcn_exp2f(v[e] - m_ref);
      l_loc += p;
      // The key's V group scale for this wave's d half folds into P, so the
      // staged raw V needs no scaling of its own.
      const uint32_t mine = round_bf16_hi(p * s_vs[half][key]);
      const uint32_t other =
          __float_as_uint(xor_shuffle_f32(__uint_as_float(mine), 16));
      const uint32_t pk = __builtin_amdgcn_perm(other, mine, p_sel);
      pf[2 * e] = static_cast<short>(pk & 0xffffu);
      pf[2 * e + 1] = static_cast<short>(pk >> 16);
    }
#pragma unroll
    for (int dt = 0; dt < kHalf / 16; ++dt) {
      const bf16x16 vfrag =
          load_frag_v2(&s_vt[(half * kHalf + dt * 16) * PV], PV, lane);
      o_acc[dt] = wmma_bf16(vfrag, pf, o_acc[dt]);
    }
    l_loc += xor_shuffle_f32(l_loc, 16);
    l_run = l_run * alpha + l_loc;
    m_run = m_new;
    cur = next;
  }

  if (num_splits == 1) {
    if (head_mask) {
      // The 2^8 of the V decode cancels here (l_run is a plain P sum).
      const float scale_o = l_run > 0.f ? 256.f / l_run : 0.f;
      uint16_t* orow = out + token * so_t + h * so_h + half * kHalf;
      // Once lane lo of hi 1 folds its eight in, lane lo of hi 0 holds its
      // head's whole 16 d of a dt tile: contiguous, and 16-byte aligned from
      // out's own checks, so two 16-byte stores replace eight 4-byte ones.
#pragma unroll
      for (int dt = 0; dt < kHalf / 16; ++dt) {
        uint32_t pw[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float o0 = o_acc[dt][e] * scale_o;
          pw[e] = pack_bf16x2(o0, xor_shuffle_f32(o0, 16));
        }
        if (hi == 0) {
          uint4* dst = reinterpret_cast<uint4*>(orow + dt * 16);
          dst[0] = make_uint4(pw[0], pw[1], pw[2], pw[3]);
          dst[1] = make_uint4(pw[4], pw[5], pw[6], pw[7]);
        }
      }
      // Lanes 0..15 already hold their head's m_run / l_run whole.
      if (half == 0 && hi == 0) {
        const int64_t slot = token * heads + h;
        max_logits[slot] = m_run * kLogE2;
        lse[slot] = l_run > 0.f ? (m_run + log2f(l_run)) * kLogE2 : INFINITY;
      }
    }
    return;
  }
  // Unnormalized partials (log2 domain), merged by sparse_mqa_fp8_merge.
  if (head_mask) {
    float* op = ws_o + ((token * heads + h) * num_splits + split) * kHead +
               half * kHalf;
#pragma unroll
    for (int dt = 0; dt < kHalf / 16; ++dt)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        op[dt * 16 + 2 * e + hi] = o_acc[dt][e] * 256.f;
    if (half == 0 && hi == 0) {
      float* mp = ws_ml + ((token * heads + h) * num_splits + split) * 2;
      mp[0] = m_run;
      mp[1] = l_run;
    }
  }
}

// out[token, head, :] = sum_p exp2(m_p - M) o_p / sum_p exp2(m_p - M) l_p,
// every partial's o already scaled by 2^8 (the fp8 decode's factor).
__global__ __launch_bounds__(kHead) void sparse_mqa_fp8_merge_kernel(
    uint16_t* __restrict__ out, float* __restrict__ max_logits,
    float* __restrict__ lse, const float* __restrict__ ws_o,
    const float* __restrict__ ws_ml, int splits, int heads, int64_t so_t,
    int64_t so_h) {
  const int64_t token = blockIdx.x;
  const int head = blockIdx.y, d = threadIdx.x;
  const int64_t slot0 = (token * heads + head) * splits;
  float m = -INFINITY;
  for (int p = 0; p < splits; ++p) m = fmaxf(m, ws_ml[(slot0 + p) * 2]);
  float l = 0.f, acc = 0.f;
  if (m != -INFINITY) {
    for (int p = 0; p < splits; ++p) {
      const float w = __builtin_amdgcn_exp2f(ws_ml[(slot0 + p) * 2] - m);
      l += w * ws_ml[(slot0 + p) * 2 + 1];
      acc += w * ws_o[(slot0 + p) * kHead + d];
    }
  }
  const float v = l > 0.f ? acc / l : 0.f;
  out[token * so_t + head * so_h + d] =
      static_cast<uint16_t>(pack_bf16x2(v, 0.f) & 0xffffu);
  if (d == 0) {
    const int64_t slot = token * heads + head;
    max_logits[slot] = m * kLogE2;
    lse[slot] = l > 0.f ? (m + log2f(l)) * kLogE2 : INFINITY;
  }
}

inline bool aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

}  // namespace

// out, q: [tokens, heads, 256] bf16; kv: the flat fp8_ds_mla cache
// [num_rows, 1, 528] uint8 ([K 256 | V 256 | k_s0, k_s1, v_s0, v_s1] per
// row); indices: [tokens, 1, topk] int32 row positions, -1 padded;
// topk_length: [tokens] int32 per-token key counts (or None for all of
// topk); max_logits / lse: [tokens, heads] fp32, base-e (lse +inf when a
// token saw no key); num_splits in {1, 2, 4, 8, 16}, with the fp32
// workspaces ws_o [tokens, heads, num_splits, 256] and ws_ml [tokens,
// heads, num_splits, 2] required once it exceeds 1.
void sparse_mqa_fp8(torch::Tensor& out, torch::Tensor& max_logits,
                    torch::Tensor& lse, const torch::Tensor& q,
                    const torch::Tensor& kv, const torch::Tensor& indices,
                    const std::optional<torch::Tensor>& topk_length,
                    double sm_scale, int64_t num_splits,
                    const std::optional<torch::Tensor>& ws_o,
                    const std::optional<torch::Tensor>& ws_ml) {
  constexpr auto row = "sparse_mqa_fp8: ";
  const int64_t tokens = q.size(0), heads = q.size(1);
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kHead &&
                  q.scalar_type() == at::kBFloat16 && q.stride(2) == 1 &&
                  q.stride(1) % 8 == 0 && q.stride(0) % 8 == 0 && q.is_cuda() &&
                  aligned16(q.data_ptr()),
              row, "q must be bf16 [tokens, heads, 256], CUDA, contiguous ",
                  "head_dim, 16-byte aligned heads");
  TORCH_CHECK(heads > 0, row, "at least one head");
  TORCH_CHECK(kv.dim() == 3 && kv.size(1) == 1 && kv.size(2) == kRowBytes &&
                  kv.scalar_type() == at::kByte && kv.stride(2) == 1 &&
                  kv.stride(0) >= kRowBytes && kv.stride(0) % 16 == 0 &&
                  kv.is_cuda() && aligned16(kv.data_ptr()),
              row, "kv must be uint8 [num_rows, 1, 528], CUDA, 16-byte ",
                  "aligned rows");
  TORCH_CHECK(indices.dim() == 3 && indices.size(0) == tokens &&
                  indices.size(1) == 1 && indices.scalar_type() == at::kInt &&
                  indices.stride(2) == 1 && indices.is_cuda(),
              row, "indices must be int32 [tokens, 1, topk], CUDA");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.sizes() == q.sizes() &&
                  out.stride(2) == 1 && out.stride(1) % 8 == 0 &&
                  out.stride(0) % 8 == 0 && aligned16(out.data_ptr()),
              row, "out must be bf16 [tokens, heads, 256] like q, 16-byte ",
                  "aligned heads");
  TORCH_CHECK(max_logits.scalar_type() == at::kFloat && max_logits.dim() == 2 &&
                  max_logits.size(0) == tokens &&
                  max_logits.size(1) == heads && max_logits.is_contiguous(),
              row, "max_logits must be fp32 [tokens, heads], contiguous");
  TORCH_CHECK(lse.scalar_type() == at::kFloat &&
                  lse.sizes() == max_logits.sizes() && lse.is_contiguous(),
              row, "lse must be fp32 [tokens, heads], contiguous");
  const auto dev = q.device();
  TORCH_CHECK(out.device() == dev && kv.device() == dev &&
                  indices.device() == dev && max_logits.device() == dev &&
                  lse.device() == dev,
              row, "all tensors on one device");
  const int32_t* counts = nullptr;
  if (topk_length.has_value()) {
    TORCH_CHECK(topk_length->scalar_type() == at::kInt &&
                    topk_length->dim() == 1 &&
                    topk_length->size(0) == tokens &&
                    topk_length->is_contiguous() && topk_length->device() == dev,
                row, "topk_length must be int32 [tokens], contiguous");
    counts = topk_length->data_ptr<int32_t>();
  }
  TORCH_CHECK(num_splits == 1 || num_splits == 2 || num_splits == 4 ||
                  num_splits == 8 || num_splits == 16,
              row, "num_splits must be one of 1, 2, 4, 8, 16");
  float* wo = nullptr;
  float* wml = nullptr;
  if (num_splits > 1) {
    TORCH_CHECK(ws_o.has_value() && ws_ml.has_value(),
                row, "num_splits > 1 needs the ws_o / ws_ml workspaces");
    TORCH_CHECK(ws_o->scalar_type() == at::kFloat && ws_o->dim() == 4 &&
                    ws_o->size(0) == tokens && ws_o->size(1) == heads &&
                    ws_o->size(2) == num_splits && ws_o->size(3) == kHead &&
                    ws_o->is_contiguous() && ws_o->device() == dev,
                row, "ws_o must be fp32 [tokens, heads, num_splits, 256], ",
                    "contiguous");
    TORCH_CHECK(ws_ml->scalar_type() == at::kFloat && ws_ml->dim() == 4 &&
                    ws_ml->size(0) == tokens && ws_ml->size(1) == heads &&
                    ws_ml->size(2) == num_splits && ws_ml->size(3) == 2 &&
                    ws_ml->is_contiguous() && ws_ml->device() == dev,
                row, "ws_ml must be fp32 [tokens, heads, num_splits, 2], ",
                    "contiguous");
    wo = ws_o->data_ptr<float>();
    wml = ws_ml->data_ptr<float>();
  }
  if (tokens == 0) return;
  auto st = at::hip::getCurrentHIPStream();
  const float scale_log2 = float(sm_scale) * 1.4426950408889634f * 256.f;
  const dim3 grid(unsigned(num_splits), unsigned((heads + 15) / 16),
                  unsigned(tokens));
  sparse_mqa_fp8_kernel<kPV, true><<<grid, kThreads, 0, st>>>(
      reinterpret_cast<uint16_t*>(out.data_ptr()), max_logits.data_ptr<float>(),
      lse.data_ptr<float>(), reinterpret_cast<const uint16_t*>(q.data_ptr()),
      reinterpret_cast<const uint8_t*>(kv.data_ptr()),
      indices.data_ptr<int32_t>(), counts, int(kv.size(0)), int(heads),
      int(indices.size(2)), q.stride(0), q.stride(1), kv.stride(0),
      indices.stride(0), out.stride(0), out.stride(1), int(num_splits),
      scale_log2, wo, wml);
  if (num_splits > 1)
    sparse_mqa_fp8_merge_kernel<<<dim3(unsigned(tokens), unsigned(heads)),
                                  kHead, 0, st>>>(
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        max_logits.data_ptr<float>(), lse.data_ptr<float>(), wo, wml,
        int(num_splits), int(heads), out.stride(0), out.stride(1));
}

}  // namespace strix
