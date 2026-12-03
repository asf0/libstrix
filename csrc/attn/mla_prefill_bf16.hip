// SPDX-License-Identifier: GPL-3.0-only
// MLA prefill attention (DeepSeek / Kimi / Raon geometry): per-head attention
// with q/k head dim 192 (128 nope + 64 "rope" channels, rotated or not - the
// kernel only sees the 192-wide dot product) and v head dim 128, one KV head
// per query head (kv_b already up-projected), bf16 q/k/v, varlen over
// cu_seqlens_q / cu_seqlens_k, causal (new tokens, bottom-right aligned: query
// i of a sequence sees keys j <= i + k_len - q_len) or not (a context chunk).
// Returns the output [Tq, H, 128] and, optionally, the natural-log LSE
// [H, Tq] the context merge of vLLM's MLA prefill takes (merge_attn_states).
// The contract is the strix-vllm fork's Triton MLA prefill backend
// (vllm/v1/attention/backends/mla/prefill/triton_prefill.py): fp32 online
// softmax and accumulation, P rounded to bf16 for the P V product, a row with
// no key gets output 0 and LSE -inf.
//
// One block owns 128 queries (8 waves of 16) of one head and walks their keys
// in steps of 32, staging the K tile ([key][192]) and the V^T tile
// ([128][key]) in LDS, the next step's tile prefetched into registers. As in
// attn_prefill_bf16 everything is transposed, S^T = K Q^T and O^T = V^T P^T:
// a lane owns one query (column), so the softmax statistics are per-lane
// scalars and P^T reaches the next WMMA's B operand through one cross-half
// lane swap. The first 128 Q channels stay in registers (8 fragments) for the
// whole walk, the last 64 in the wave's own LDS slice: that keeps the kernel
// under 240 VGPRs, so three blocks share a WGP (two before).
//
// Blocks run in groups of 16 query tiles x every head: the tiles of a group
// walk one head's keys side by side (a 32-key step is read from DRAM once and
// from L2 by the others), and the 2-4 heads in flight at a time read
// neighbouring bytes of the same token rows. A long context chunk with all of
// one head's tiles in flight at once (8192 queries) ran at half the FLOP rate
// of a short one.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <optional>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kDK = 192;           // q / k head dim
constexpr int kDV = 128;           // v head dim
constexpr int kBN = 32;            // keys per step
constexpr int kWaves = 8;          // 16-query tiles per block
constexpr int kBM = 16 * kWaves;   // queries per block
constexpr int kThreads = kWaves * kWave;
constexpr int kPK = kDK + 8;       // LDS pitch of the K tile [key][d]
constexpr int kPV = kBN + 8;       // LDS pitch of the V^T tile [d][key]
constexpr int kKChunks = kBN * kDK / 8;  // 16-byte chunks per K tile
constexpr int kVChunks = kBN * kDV / 8;
constexpr int kKLoads = kKChunks / kThreads;  // 3
constexpr int kVLoads = kVChunks / kThreads;  // 2
static_assert(kKChunks % kThreads == 0 && kVChunks % kThreads == 0);
constexpr int kQLds = 64;                       // q channels held in LDS (the last 64)
constexpr int kQRegFrags = (kDK - kQLds) / 16;  // 8 fragments in registers
constexpr int kPQ = kQLds + 8;                  // LDS pitch of a wave's q slice
constexpr int kGroupTiles = 16;                 // query tiles per scheduling group

// x from the same lane of the other half of the wave (every lane is active,
// so the destination's old value is never read).
__device__ __forceinline__ uint32_t swap_half_u32(uint32_t x) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
  int old;
  return __builtin_amdgcn_permlanex16(old, int(x), permlane_identity_lo,
                                      permlane_identity_hi, false, false);
#pragma clang diagnostic pop
}
__device__ __forceinline__ float swap_half_f32(float x) {
  return __uint_as_float(swap_half_u32(__float_as_uint(x)));
}

template <bool CAUSAL>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(6)))
void mla_prefill_kernel(
    uint16_t* __restrict__ out, float* __restrict__ lse,
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const int32_t* __restrict__ cu_q,
    const int32_t* __restrict__ cu_k, int nseq, int heads, int64_t sq_t, int64_t sq_h,
    int64_t sk_t, int64_t sk_h, int64_t sv_t, int64_t sv_h, int64_t so_t,
    int64_t so_h, int64_t sl_h, float scale_log2) {
  __shared__ __attribute__((aligned(16))) uint16_t s_k[kBN * kPK];
  __shared__ __attribute__((aligned(16))) uint16_t s_vt[kDV * kPV];
  __shared__ __attribute__((aligned(16))) uint16_t s_q[kWaves * 16 * kPQ];

  // Query tiles are counted from the last one of the last sequence (causal
  // tiles grow with position: the long ones start first) and taken 16 at a
  // time; within a group, head-major (blockIdx.x = (group, head, tile)).
  const int per_group = kGroupTiles * heads;
  const int grp = blockIdx.x / per_group, in_grp = blockIdx.x % per_group;
  const int h = in_grp / kGroupTiles;
  int n = nseq - 1, tile = -1;
  for (int rest = grp * kGroupTiles + in_grp % kGroupTiles; n >= 0; --n) {
    const int tiles = (cu_q[n + 1] - cu_q[n] + kBM - 1) / kBM;
    if (rest < tiles) {
      tile = tiles - 1 - rest;
      break;
    }
    rest -= tiles;
  }
  if (tile < 0) return;

  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int lo = lane % 16, hi = lane / 16;
  const int q0 = cu_q[n], q_len = cu_q[n + 1] - q0;
  const int kv0 = cu_k[n], k_len = cu_k[n + 1] - kv0;
  const int offset = k_len - q_len;  // causal: query i sees keys <= i + offset
  const int block0 = tile * kBM, local0 = block0 + wave * 16;
  const int rows = max(0, min(16, q_len - local0));
  const bool valid = lo < rows;
  // Lanes past the last query reuse the last valid one (never written).
  const int my_q = rows > 0 ? local0 + min(lo, rows - 1) : q_len - 1;
  const int my_pos = offset + my_q;
  const int wave_last = offset + local0 + rows - 1;
  const int block_last = offset + min(block0 + kBM, q_len) - 1;
  const int key_end = CAUSAL ? max(0, min(k_len, block_last + 1)) : k_len;
  const int n_steps = (key_end + kBN - 1) / kBN;
  // Keys this lane's query sees: [0, last_key].
  const int last_key = CAUSAL ? min(my_pos, k_len - 1) : k_len - 1;

  // Q^T B fragments: row = query lo, k = 16 dims each; channels 128..191 go
  // to this wave's LDS slice (half `hi` of the lanes stores 32 of them; the
  // first barrier of the walk orders the stores before any read).
  typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
  bf16x16 qf[kQRegFrags];
  uint16_t* s_qw = s_q + wave * 16 * kPQ;
  {
    const uint16_t* qrow = q + int64_t(q0 + my_q) * sq_t + int64_t(h) * sq_h;
#pragma unroll
    for (int kk = 0; kk < kQRegFrags; ++kk) qf[kk] = load_frag_bf16(qrow + kk * 16, 0, 0);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int d = hi * 32 + c * 8;
      *reinterpret_cast<u32x4*>(s_qw + lo * kPQ + d) =
          *reinterpret_cast<const u32x4*>(qrow + (kDK - kQLds) + d);
    }
  }
  f32x8 o_acc[kDV / 16];
#pragma unroll
  for (int i = 0; i < kDV / 16; ++i) o_acc[i] = f32x8{};
  // Running max in raw score units (the scale joins the exp2's fma).
  float m_run = -INFINITY, l_run = 0.f;
  // P pair selector: bf16 in the high half of each word, low half from key 2e.
  const uint32_t p_sel = hi ? 0x03020706u : 0x07060302u;

  // Next-step staging: K chunks key-major, V chunks key-fastest (the
  // transposed 2-byte LDS stores of a wave land side by side).
  u32x4 rk[kKLoads], rv[kVLoads];
  const uint16_t* kbase = k + int64_t(kv0) * sk_t + int64_t(h) * sk_h;
  const uint16_t* vbase = v + int64_t(kv0) * sv_t + int64_t(h) * sv_h;
  auto fetch = [&](int kb) {
#pragma unroll
    for (int i = 0; i < kKLoads; ++i) {
      const int ch = tid + i * kThreads, key = kb + ch / (kDK / 8);
      const int d = (ch % (kDK / 8)) * 8;
      rk[i] = key < k_len
                  ? *reinterpret_cast<const u32x4*>(kbase + int64_t(key) * sk_t + d)
                  : u32x4{0, 0, 0, 0};
    }
#pragma unroll
    for (int i = 0; i < kVLoads; ++i) {
      const int ch = tid + i * kThreads, key = kb + ch % kBN;
      const int d = (ch / kBN) * 8;
      rv[i] = key < k_len
                  ? *reinterpret_cast<const u32x4*>(vbase + int64_t(key) * sv_t + d)
                  : u32x4{0, 0, 0, 0};
    }
  };
  if (n_steps > 0) fetch(0);

  for (int step = 0; step < n_steps; ++step) {
    const int kb = step * kBN;
    barrier();  // the previous step is done with s_k / s_vt
#pragma unroll
    for (int i = 0; i < kKLoads; ++i) {
      const int ch = tid + i * kThreads;
      *reinterpret_cast<u32x4*>(s_k + (ch / (kDK / 8)) * kPK + (ch % (kDK / 8)) * 8) = rk[i];
    }
#pragma unroll
    for (int i = 0; i < kVLoads; ++i) {
      const int ch = tid + i * kThreads, key = ch % kBN, d = (ch / kBN) * 8;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        s_vt[(d + 2 * w) * kPV + key] = static_cast<uint16_t>(rv[i][w] & 0xffffu);
        s_vt[(d + 2 * w + 1) * kPV + key] = static_cast<uint16_t>(rv[i][w] >> 16);
      }
    }
    barrier();
    if (step + 1 < n_steps) fetch(kb + kBN);
    // A wave whose queries all precede this step's keys has nothing to add.
    if (rows == 0 || (CAUSAL && kb > wave_last)) continue;

    f32x8 s[kBN / 16];
#pragma unroll
    for (int j = 0; j < kBN / 16; ++j) s[j] = f32x8{};
#pragma unroll
    for (int kk = 0; kk < kDK / 16; ++kk) {
      const bf16x16 qb = kk < kQRegFrags
                             ? qf[kk < kQRegFrags ? kk : 0]
                             : load_frag_bf16(s_qw + (kk - kQRegFrags) * 16, kPQ, lane);
#pragma unroll
      for (int j = 0; j < kBN / 16; ++j)
        s[j] = wmma_bf16(load_frag_bf16(s_k + j * 16 * kPK + kk * 16, kPK, lane), qb, s[j]);
    }
    // Element e of subtile j is key kb + 16 j + 2 e + hi. Steps wholly
    // inside every row's visible keys skip the mask.
    const bool full = kb + kBN <= k_len && (!CAUSAL || kb + kBN - 1 <= offset + local0);
    float m_loc = -INFINITY;
    if (full) {
#pragma unroll
      for (int j = 0; j < kBN / 16; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) m_loc = fmaxf(m_loc, s[j][e]);
    } else {
      const int t_hi = last_key - hi - kb;
#pragma unroll
      for (int j = 0; j < kBN / 16; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          s[j][e] = 16 * j + 2 * e <= t_hi ? s[j][e] : -INFINITY;
          m_loc = fmaxf(m_loc, s[j][e]);
        }
    }
    m_loc = fmaxf(m_loc, swap_half_f32(m_loc));
    const float m_new = fmaxf(m_run, m_loc);
    const float m_ref = m_new == -INFINITY ? 0.f : m_new;
    const float alpha = __builtin_amdgcn_exp2f((m_run - m_ref) * scale_log2);
    const float m_neg = -m_ref * scale_log2;
    if (__any(alpha != 1.f)) {
#pragma unroll
      for (int dt = 0; dt < kDV / 16; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) o_acc[dt][e] *= alpha;
    }
    float l_loc = 0.f;
#pragma unroll
    for (int j = 0; j < kBN / 16; ++j) {
      bf16x16 pf;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float p = __builtin_amdgcn_exp2f(fmaf(s[j][e], scale_log2, m_neg));
        l_loc += p;
        // bf16 round (ties up) in the high half; the other half holds the
        // neighbouring key: one perm puts key 2e low and 2e + 1 high.
        const uint32_t mine = __float_as_uint(p) + 0x8000u;
        const uint32_t pk = __builtin_amdgcn_perm(swap_half_u32(mine), mine, p_sel);
        pf[2 * e] = static_cast<short>(pk & 0xffffu);
        pf[2 * e + 1] = static_cast<short>(pk >> 16);
      }
#pragma unroll
      for (int dt = 0; dt < kDV / 16; ++dt)
        o_acc[dt] = wmma_bf16(load_frag_bf16(s_vt + dt * 16 * kPV + j * 16, kPV, lane), pf,
                              o_acc[dt]);
    }
    l_loc += swap_half_f32(l_loc);
    l_run = l_run * alpha + l_loc;
    m_run = m_new;
  }

  // O^T[d][query lo]: element e of tile dt is d = dt * 16 + 2 e + hi; the
  // other half holds the neighbouring d, so half 0 writes the pairs.
  const float inv = l_run > 0.f ? 1.f / l_run : 0.f;
  uint16_t* orow = out + int64_t(q0 + my_q) * so_t + int64_t(h) * so_h;
#pragma unroll
  for (int dt = 0; dt < kDV / 16; ++dt)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float mine = o_acc[dt][e] * inv;
      const float other = swap_half_f32(mine);
      if (valid && hi == 0)
        *reinterpret_cast<uint32_t*>(orow + dt * 16 + 2 * e) = pack_bf16x2(mine, other);
    }
  if (lse != nullptr && valid && hi == 0)
    lse[int64_t(h) * sl_h + q0 + my_q] =
        l_run > 0.f ? (m_run * scale_log2 + __log2f(l_run)) * 0.6931471805599453f
                    : -INFINITY;
}

void check_rows(const torch::Tensor& t, const char* name, int64_t d) {
  TORCH_CHECK(t.dim() == 3 && t.size(2) == d && t.stride(2) == 1, name, " must be [T, H, ",
              d, "] with a contiguous last dim");
  TORCH_CHECK(t.scalar_type() == at::kBFloat16, name, " must be bf16");
  TORCH_CHECK(t.stride(0) % 8 == 0 && t.stride(1) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              name, " needs 16-byte aligned rows");
}

}  // namespace

// out: [Tq, H, 128] bf16; lse: optional [H, Tq] fp32 (natural log; any row
// stride, unit token stride); q: [Tq, H, 192], k: [Tk, H, 192], v: [Tk, H, 128]
// bf16, last dims contiguous, 16-byte aligned rows (any token / head strides);
// cu_seqlens_q / cu_seqlens_k: int32 [N + 1]; max_tiles: any upper bound on
// the sum of ceil(q_len / 128) (ceil(Tq / 128) + N needs no host sync).
void mla_prefill_bf16(torch::Tensor& out, const std::optional<torch::Tensor>& lse,
                      const torch::Tensor& q, const torch::Tensor& k,
                      const torch::Tensor& v, const torch::Tensor& cu_seqlens_q,
                      const torch::Tensor& cu_seqlens_k, int64_t max_tiles,
                      double scale, bool causal) {
  check_rows(q, "q", kDK);
  check_rows(k, "k", kDK);
  check_rows(v, "v", kDV);
  check_rows(out, "out", kDV);
  const int64_t heads = q.size(1), nseq = cu_seqlens_q.numel() - 1;
  TORCH_CHECK(k.size(1) == heads && v.size(1) == heads && out.size(1) == heads &&
                  out.size(0) == q.size(0) && v.size(0) == k.size(0),
              "mla_prefill_bf16: q/k/v/out shape mismatch");
  TORCH_CHECK(cu_seqlens_q.scalar_type() == at::kInt && cu_seqlens_k.scalar_type() == at::kInt &&
                  cu_seqlens_k.numel() == nseq + 1 && cu_seqlens_q.is_contiguous() &&
                  cu_seqlens_k.is_contiguous(),
              "cu_seqlens must be contiguous int32 [N + 1]");
  float* lse_p = nullptr;
  int64_t sl_h = 0;
  if (lse.has_value()) {
    TORCH_CHECK(lse->scalar_type() == at::kFloat && lse->dim() == 2 &&
                    lse->size(0) == heads && lse->size(1) == q.size(0) && lse->stride(1) == 1,
                "lse must be fp32 [H, Tq] with a unit token stride");
    lse_p = lse->data_ptr<float>();
    sl_h = lse->stride(0);
  }
  if (nseq <= 0 || q.size(0) == 0 || max_tiles <= 0) return;
  const float scale_log2 = static_cast<float>(scale * 1.4426950408889634);
  auto stream = at::hip::getCurrentHIPStream();
  const int64_t groups = (max_tiles + kGroupTiles - 1) / kGroupTiles;
  const dim3 grid(static_cast<unsigned>(groups * kGroupTiles * heads));
#define STRIX_MLA_LAUNCH(C)                                                         \
  mla_prefill_kernel<C><<<grid, kThreads, 0, stream>>>(                             \
      reinterpret_cast<uint16_t*>(out.data_ptr()), lse_p,                           \
      reinterpret_cast<const uint16_t*>(q.data_ptr()),                              \
      reinterpret_cast<const uint16_t*>(k.data_ptr()),                              \
      reinterpret_cast<const uint16_t*>(v.data_ptr()), cu_seqlens_q.data_ptr<int32_t>(), \
      cu_seqlens_k.data_ptr<int32_t>(), static_cast<int>(nseq), static_cast<int>(heads),  \
      q.stride(0), q.stride(1),                                                     \
      k.stride(0), k.stride(1), v.stride(0), v.stride(1), out.stride(0), out.stride(1),  \
      sl_h, scale_log2)
  if (causal)
    STRIX_MLA_LAUNCH(true);
  else
    STRIX_MLA_LAUNCH(false);
#undef STRIX_MLA_LAUNCH
}

}  // namespace strix
