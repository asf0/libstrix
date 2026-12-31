// SPDX-License-Identifier: GPL-3.0-only
// Grouped expert GEMM over vLLM's moe_align_block_size layout:
//   C[sid, n] = sum_k A[sid / top_k, k] * B[expert(sid), n, k]  (* w[sid])
// for every valid sorted id `sid`. One block owns BM sorted ids (one expert,
// as moe_align_block_size guarantees) and BN output columns.
//
// B rows should not sit a large power of two apart (pad the expert weights'
// row pitch): every row of a tile is read at the same k, and 4 KiB-strided
// rows camp on the same DRAM channels on gfx1151 (4x slower, measured).
//
// Around the WMMAs:
//  - the rows of each wave's 16-row fragments are interleaved over the wave
//    rows and fragments past a wave row's last valid row are not run
//    (moe_v2.h, moe_live_*): a block holding r rows runs ceil(r / 16) row
//    tiles instead of BM / 16. moe_align pads every expert to a multiple of
//    BM, so this is most of the padding cost (Qwen3.6-35B-A3B at a 2k chunk:
//    64 rows per expert in 128-row blocks); LFM2.5-24B-A2B 2k / 8k prefill
//    0.408 -> 0.384 s / 1.35 -> 1.25 s against a kernel that ran every
//    fragment;
//  - each thread's A and B row offsets are computed once before the K loop,
//    as 32-bit byte offsets from a uniform base (global_load saddr form;
//    the host checks they fit). A rows that are padding load token 0's row
//    instead of zeros (no exec masking): a WMMA output row depends only on
//    its own A row, so those rows' results are garbage that is never
//    written, and every valid row is unchanged;
//  - fragments are loaded with one bit cast (load_frag_v2);
//  - it asks the compiler for the occupancy the LDS allows (moe_v2_waves).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"
#include "moe_v2.h"

namespace strix {
namespace {

constexpr int kMinBK = 32;  // smallest K step; K must be a multiple of BK
constexpr int kPad = 8;     // LDS row pitch BK + kPad keeps 16-byte alignment

// STAGES = 2 double-buffers LDS (one barrier per K step); 1 halves LDS for
// tiles that would not fit twice.
//
// ACT fuses vLLM's {silu,gelu_tanh}_and_mul into the w13 GEMM: b rows are
// [gate (N/2); up (N/2)], a block's BN rows are BN/2 gate rows and the matching
// BN/2 up rows, and c is [slots, N/2] = act(gate) * up. The gate half of the
// tile is held by waves wn < WAVES_N / 2, the up half by the rest; the up waves
// pass their accumulators through the (by then idle) tile LDS.
//
// ACT is a *template* parameter, not a runtime `act`: each epilogue is then
// straight-line code, and kActSilu keeps the exact expression (and so the
// codegen and the bits) it had when this was `bool SILU_MUL`, which the
// 27B/35B/LFM numbers were measured on. The cost is one extra instantiation
// per tile config, selected in the host dispatcher below.
enum Act : int { kActNone = 0, kActSilu = 1, kActGeluTanh = 2, kActRelu2NoMul = 3 };

// Whether ACT is a gate/up and-mul epilogue. Non-gated activations keep the
// full N output columns and read ordinary B rows.
template <int ACT>
constexpr bool moe_gated_act() {
  return ACT == kActSilu || ACT == kActGeluTanh;
}

// Gate nonlinearity. GELU-tanh is HF's gelu_pytorch_tanh:
//   0.5 g (1 + tanh(z)), z = sqrt(2/pi) (g + 0.044715 g^3)
// with tanh(z) = 1 - 2 / (e^{2z} + 1), i.e. one __expf (a single v_exp_f32)
// instead of ocml tanhf's polynomial; the saturating limits fall out of the
// same expression (e^{2z} -> inf gives g, -> 0 gives 0, never inf * 0).
template <int ACT>
__device__ __forceinline__ float moe_gate(float g) {
  if constexpr (ACT == kActSilu) {
    return g / (1.f + __expf(-g));
  } else {
    const float z = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    return 0.5f * g * (2.f - 2.f / (__expf(2.f * z) + 1.f));
  }
}

// Non-gated ReLU², square(relu(g)). The comparison deliberately propagates
// NaNs like torch.relu; negative zero becomes positive zero.
__device__ __forceinline__ float moe_relu2(float g) {
  return g <= 0.f ? 0.f : g * g;
}

// load_frag_bf16 as one bit cast of the two 16-byte LDS loads (the same
// register contents; moe_gemm_w8a16.hip load_frag_v2).
__device__ __forceinline__ bf16x16 load_frag_v2(const uint16_t* base, int64_t ld,
                                                int lane) {
  typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
  const uint4* p = reinterpret_cast<const uint4*>(base + (lane % 16) * ld);
  const uint4 lo = p[0], hi = p[1];
  const u32x8 v = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  return __builtin_bit_cast(bf16x16, v);
}

// LDS bytes of an instance (tile buffers or the fused epilogue's up half,
// s_sid, s_live) and the waves per SIMD that allows.
template <int BM, int BN, int kBK, int STAGES, int ACT>
constexpr int bf16_lds() {
  constexpr int ab = STAGES * (BM + BN) * (kBK + kPad) * 2;
  constexpr int up = moe_gated_act<ACT>() ? BM * (BN / 2) * 4 : 0;
  return (ab > up ? ab : up) + BM * 4 + 4 * ((BM + 31) / 32) + 16;
}

// The 16x64 / 1x4-wave tile already runs at nine waves per SIMD on gfx1151;
// requesting ten only produces a linker occupancy warning. Keep the measured
// occupancy instead of asking the linker for an unattainable target.
template <int BM, int BN, int WAVES_M, int WAVES_N, int kBK, int STAGES, int ACT>
constexpr int bf16_waves() {
  constexpr int waves = moe_v2_waves<WAVES_M * WAVES_N * kWave>(
      bf16_lds<BM, BN, kBK, STAGES, ACT>());
  if constexpr (BM == 16 && BN == 64 && WAVES_M == 1 && WAVES_N == 4 && kBK == 32 &&
                STAGES == 2) {
    return waves > 9 ? 9 : waves;
  } else {
    return waves;
  }
}

// The expert GEMM (see the header). aoff / boff are byte offsets from a + k0 / the expert's weight tile + k0; the
// host checks they fit 32 bits.
template <int BM, int BN, int WAVES_M, int WAVES_N, int kBK, int STAGES, int ACT>
__global__ __launch_bounds__(WAVES_M* WAVES_N* kWave)
__attribute__((amdgpu_waves_per_eu(
    bf16_waves<BM, BN, WAVES_M, WAVES_N, kBK, STAGES, ACT>())))
void moe_gemm_bf16_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded,
    const float* __restrict__ topk_w, int64_t num_valid, int top_k, int k_dim,
    int64_t lda, int64_t ldb, int64_t b_expert_stride, int64_t ldc,
    int n_half) {
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr bool kGated = moe_gated_act<ACT>();
  constexpr bool kRelu2 = ACT == kActRelu2NoMul;
  constexpr int kPitch = kBK + kPad;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kChunksA = BM * kBK / 8, kChunksB = BN * kBK / 8;
  constexpr int kLoadsA = (kChunksA + kThreads - 1) / kThreads;
  constexpr int kLoadsB = (kChunksB + kThreads - 1) / kThreads;
  static_assert(FM >= 1 && FN >= 1 && TM % 16 == 0 && TN % 16 == 0);
  static_assert(kThreads >= BM, "liveness: one thread per row");
  static_assert(!kGated ||
                    (WAVES_N % 2 == 0 &&
                     BM * (BN / 2) * 4 <= STAGES * (BM + BN) * kPitch * 2),
                "the fused and-mul epilogue needs an even wave split and LDS "
                "for the up half");
  __shared__ __attribute__((aligned(16))) uint16_t s_buf[STAGES * (BM + BN) * kPitch];
  uint16_t(*s_a)[BM * kPitch] = reinterpret_cast<uint16_t(*)[BM * kPitch]>(s_buf);
  uint16_t(*s_b)[BN * kPitch] =
      reinterpret_cast<uint16_t(*)[BN * kPitch]>(s_buf + STAGES * BM * kPitch);
  __shared__ int32_t s_sid[BM];
  __shared__ uint32_t s_live[(BM + 31) / 32];

  const int mb = blockIdx.y;
  if (mb * BM >= *num_post_padded) return;
  const int expert = expert_ids[mb];
  if (expert < 0) return;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;
  const int32_t* blk = sorted_ids + int64_t(mb) * BM;
  // Whether chunk tid + i * kThreads exists (the compiler does not know that
  // tid < kThreads, so a check that always holds still masked exec).
  auto has_a = [&](int i) { return kChunksA % kThreads == 0 || tid + i * kThreads < kChunksA; };
  auto has_b = [&](int i) { return kChunksB % kThreads == 0 || tid + i * kThreads < kChunksB; };

  for (int i = tid; i < BM; i += kThreads) {
    const int32_t sid = blk[i];
    s_sid[i] = sid < num_valid ? sid : -1;
  }
  moe_live_ballot<BM>(s_live, tid < BM && blk[tid] < num_valid, tid);

  // Per-thread byte offsets, fixed for the whole K loop. A padding row reads
  // token 0's row (see the header).
  uint32_t aoff[kLoadsA], boff[kLoadsB];
#pragma unroll
  for (int i = 0; i < kLoadsA; ++i) {
    const int ch = tid + i * kThreads;
    aoff[i] = 0;
    if (has_a(i)) {
      const int32_t sid = blk[ch / (kBK / 8)];
      const int64_t row = sid < num_valid ? sid / top_k : 0;
      aoff[i] = uint32_t((row * lda + (ch % (kBK / 8)) * 8) * 2);
    }
  }
#pragma unroll
  for (int i = 0; i < kLoadsB; ++i) {
    const int ch = tid + i * kThreads;
    const int brow = ch / (kBK / 8);
    const bool bup = kGated && brow >= BN / 2;
    const int64_t r = bup ? int64_t(n_half - BN / 2 + brow) : int64_t(brow);
    boff[i] = uint32_t((r * ldb + (ch % (kBK / 8)) * 8) * 2);
  }
  barrier();
  // This wave row runs its fragments i < nl; fragment i is block rows
  // frow(i) ..+16, interleaved over the wave rows (moe_v2.h).
  const int nl = moe_live_frags_read<BM, WAVES_M, FM>(s_live, wm);
  auto frow = [&](int i) { return (i * WAVES_M + wm) * 16; };

  // Fused and-mul: tile rows [0, BN/2) are gate rows n0/2.., the rest up rows
  // N/2 + n0/2.. (n_half = N/2); otherwise BN consecutive rows from n0.
  const uint16_t* bexp = b + expert * b_expert_stride +
                         int64_t(kGated ? n0 / 2 : n0) * ldb;
  typedef uint32_t stage_a_t __attribute__((ext_vector_type(4 * kLoadsA)));
  typedef uint32_t stage_b_t __attribute__((ext_vector_type(4 * kLoadsB)));
  stage_a_t ra = {};
  stage_b_t rb = {};

  auto load = [&](int k0) {
    const char* ak = reinterpret_cast<const char*>(a + k0);
    const char* bk = reinterpret_cast<const char*>(bexp + k0);
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      if (has_a(i)) {
        const uint4 v = *reinterpret_cast<const uint4*>(ak + aoff[i]);
        ra[4 * i] = v.x, ra[4 * i + 1] = v.y, ra[4 * i + 2] = v.z, ra[4 * i + 3] = v.w;
      }
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      if (has_b(i)) {
        const uint4 v = *reinterpret_cast<const uint4*>(bk + boff[i]);
        rb[4 * i] = v.x, rb[4 * i + 1] = v.y, rb[4 * i + 2] = v.z, rb[4 * i + 3] = v.w;
      }
    }
  };
  auto store = [&](int st) {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      if (has_a(i))
        *reinterpret_cast<uint4*>(s_a[st] + (ch / (kBK / 8)) * kPitch + (ch % (kBK / 8)) * 8) =
            make_uint4(ra[4 * i], ra[4 * i + 1], ra[4 * i + 2], ra[4 * i + 3]);
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      if (has_b(i))
        *reinterpret_cast<uint4*>(s_b[st] + (ch / (kBK / 8)) * kPitch + (ch % (kBK / 8)) * 8) =
            make_uint4(rb[4 * i], rb[4 * i + 1], rb[4 * i + 2], rb[4 * i + 3]);
    }
  };

  f32x8 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = f32x8{};

  load(0);
  store(0);
  barrier();
  // The K loop over this wave row's first NL fragments, one copy per NL
  // (moe_with_nl), so the fragment loads still interleave with the WMMAs.
  auto kloop = [&]<int NL>() {
    int stage = 0;
    for (int k0 = 0; k0 < k_dim; k0 += kBK) {
      const bool more = k0 + kBK < k_dim;
      if (more) load(k0 + kBK);
      if constexpr (NL > 0) {
        const uint16_t* sa = s_a[stage];
        const uint16_t* sb = s_b[stage];
#pragma unroll
        for (int kk = 0; kk < kBK; kk += 16) {
          bf16x16 fb[FN];
#pragma unroll
          for (int j = 0; j < FN; ++j)
            fb[j] = load_frag_v2(sb + (wn * TN + j * 16) * kPitch + kk, kPitch, lane);
#pragma unroll
          for (int i = 0; i < NL; ++i) {
            const bf16x16 fa = load_frag_v2(sa + frow(i) * kPitch + kk, kPitch, lane);
#pragma unroll
            for (int j = 0; j < FN; ++j) acc[i][j] = wmma_bf16(fa, fb[j], acc[i][j]);
          }
        }
      }
      if constexpr (STAGES == 2) {
        if constexpr (kGated) {
          if (more) store(stage ^ 1);
          barrier();
        } else if (more) {
          store(stage ^ 1);
          barrier();
        }
        stage ^= 1;
      } else {
        if (more) {
          barrier();
          store(0);
          barrier();
        } else if constexpr (kGated) {
          barrier();
        }
      }
    }
  };
  moe_with_nl<FM>(nl, kloop);

  // acc[i][j][e] = C[block row frow(i) + acc_row(e)][n wn*TN + j*16 + col]
  if constexpr (kGated) {
    // The loop's last barrier left the tile LDS idle.
    constexpr int kHalf = BN / 2;
    float* s_up = reinterpret_cast<float*>(s_buf);  // [BM][BN/2]
    const bool up = wn >= WAVES_N / 2;
    const int col0 = (up ? wn - WAVES_N / 2 : wn) * TN;
    if (up) {
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e)
#pragma unroll
          for (int j = 0; j < FN; ++j)
            s_up[(frow(i) + acc_row(e, lane)) * kHalf + col0 + j * 16 + acc_col(lane)] =
                acc[i][j][e];
    }
    barrier();
    if (!up) {
#pragma unroll
      for (int i = 0; i < FM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = frow(i) + acc_row(e, lane);
          const int32_t sid = s_sid[r];
          if (sid < 0) continue;
          uint16_t* crow = c + int64_t(sid) * ldc + n0 / 2 + col0 + acc_col(lane);
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            const float g = acc[i][j][e];
            const float u = s_up[r * kHalf + col0 + j * 16 + acc_col(lane)];
            const uint32_t packed = pack_bf16x2(moe_gate<ACT>(g) * u, 0.f);
            crow[j * 16] = static_cast<uint16_t>(packed & 0xffffu);
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < FM; ++i) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int32_t sid = s_sid[frow(i) + acc_row(e, lane)];
        if (sid < 0) continue;
        const float scale = topk_w ? topk_w[sid] : 1.f;
        uint16_t* crow = c + int64_t(sid) * ldc + n0 + wn * TN + acc_col(lane);
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          float y = acc[i][j][e];
          if constexpr (kRelu2) {
            y = moe_relu2(y);
          } else {
            y *= scale;
          }
          const uint32_t packed = pack_bf16x2(y, 0.f);
          crow[j * 16] = static_cast<uint16_t>(packed & 0xffffu);
        }
      }
    }
  }
}

}  // namespace

namespace {

// Launch arguments as one struct so the tile dispatch below names each config
// once instead of once per activation.
struct MoeLaunch {
  uint16_t* c;
  const uint16_t* a;
  const uint16_t* b;
  const int32_t* sorted_ids;
  const int32_t* expert_ids;
  const int32_t* num_post_padded;
  const float* topk_w;
  int64_t num_valid;
  int top_k, k_dim;
  int64_t lda, ldb, b_expert_stride, ldc;
  int n_half;
  dim3 grid;
  hipStream_t stream;
};

template <int BM, int BN, int WM, int WN, int BK, int ST, int ACT>
inline void launch_moe(const MoeLaunch& m) {
  moe_gemm_bf16_kernel<BM, BN, WM, WN, BK, ST, ACT>
      <<<m.grid, WM * WN * kWave, 0, m.stream>>>(
          m.c, m.a, m.b, m.sorted_ids, m.expert_ids, m.num_post_padded, m.topk_w,
          m.num_valid, m.top_k, m.k_dim, m.lda, m.ldb, m.b_expert_stride, m.ldc,
          m.n_half);
}

}  // namespace

// a: [rows, K] bf16 (row = sid / top_k); b: [E, N, K] bf16, K contiguous;
// c: [num_valid, N] view (row = sid), written only at valid sorted ids;
// [num_valid, N / 2] = act(gate) * up when silu_mul (b rows [gate; up]), with
// `activation` picking act: "silu" (default, the original behaviour) or
// "gelu_tanh" (gemma-4's MoE, hidden_activation gelu_pytorch_tanh). With
// silu_mul=false, "relu2_no_mul" instead writes square(relu(C)) over the full
// N columns; "none" is the ordinary unactivated w2 GEMM. The parameter is
// trailing and defaulted, so existing positional calls are unchanged.
void moe_gemm_bf16(torch::Tensor& c, const torch::Tensor& a,
                   const torch::Tensor& b, const torch::Tensor& sorted_ids,
                   const torch::Tensor& expert_ids,
                   const torch::Tensor& num_post_padded,
                   const std::optional<torch::Tensor>& topk_weights,
                   int64_t top_k, int64_t block_m, int64_t block_n,
                   bool silu_mul, c10::string_view activation) {
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16 &&
                  c.scalar_type() == at::kBFloat16,
              "moe_gemm_bf16: a, b, c must be bf16");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 3 && c.dim() == 2, "bad ranks");
  TORCH_CHECK(a.stride(1) == 1 && b.stride(2) == 1 && c.stride(1) == 1,
              "last dims must be contiguous");
  const int64_t n = b.size(1), k = b.size(2);
  TORCH_CHECK(a.size(1) == k && c.size(1) == (silu_mul ? n / 2 : n),
              "shape mismatch");
  TORCH_CHECK(!silu_mul || (n % 2 == 0 && !topk_weights),
              "silu_mul needs even N and no topk weights");
  TORCH_CHECK((silu_mul && (activation == "silu" || activation == "gelu_tanh")) ||
                  (!silu_mul && (activation == "none" || activation == "relu2_no_mul" ||
                                 activation == "silu" || activation == "gelu_tanh")),
              "activation must be silu/gelu_tanh with silu_mul, or none/relu2_no_mul "
              "without it, got ",
              activation);
  TORCH_CHECK(activation != "relu2_no_mul" || (!silu_mul && !topk_weights),
              "relu2_no_mul is non-gated and takes no topk weights");
  TORCH_CHECK(k % kMinBK == 0 && n % block_n == 0, "K % ", kMinBK,
              " and N % block_n");
  TORCH_CHECK(a.stride(0) % 8 == 0 && b.stride(1) % 8 == 0 && b.stride(0) % 8 == 0,
              "16-byte aligned rows required");
  TORCH_CHECK(sorted_ids.scalar_type() == at::kInt &&
                  expert_ids.scalar_type() == at::kInt &&
                  num_post_padded.scalar_type() == at::kInt,
              "routing tensors must be int32");
  // moe_align_block_size sizes sorted_ids as numel + E * (block_m - 1), not
  // a multiple of block_m; blocks past num_post_padded exit before reading it.
  TORCH_CHECK(expert_ids.numel() * block_m >= sorted_ids.numel(),
              "expert_ids too short for block_m ", block_m);
  const float* w = nullptr;
  if (topk_weights) {
    TORCH_CHECK(topk_weights->scalar_type() == at::kFloat &&
                    topk_weights->is_contiguous() &&
                    topk_weights->numel() == c.size(0),
                "topk_weights must be contiguous fp32 [num_valid]");
    w = topk_weights->data_ptr<float>();
  }

  const dim3 grid(n / block_n, expert_ids.numel());
  auto stream = at::hip::getCurrentHIPStream();
  // A and B are addressed with 32-bit byte offsets (rows * pitch + one K
  // step).
  TORCH_CHECK((a.size(0) * a.stride(0) + 64) * 2 < (int64_t(1) << 32) &&
                  (n * b.stride(1) + 64) * 2 < (int64_t(1) << 32),
              "moe_gemm_bf16: a and one expert's weights must stay below 4 GiB");
  const int act = activation == "relu2_no_mul" ? kActRelu2NoMul
                  : !silu_mul                  ? kActNone
                  : activation == "gelu_tanh"  ? kActGeluTanh
                                               : kActSilu;
  const MoeLaunch m{
      reinterpret_cast<uint16_t*>(c.data_ptr()),
      reinterpret_cast<const uint16_t*>(a.data_ptr()),
      reinterpret_cast<const uint16_t*>(b.data_ptr()),
      sorted_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(),
      num_post_padded.data_ptr<int32_t>(),
      w,
      c.size(0),
      int(top_k),
      int(k),
      a.stride(0),
      b.stride(1),
      b.stride(0),
      c.stride(0),
      int(n / 2),
      grid,
      stream};
#define STRIX_MOE(BM, BN, WM, WN, BK, ST)                                     \
  do {                                                                        \
    TORCH_CHECK(k % BK == 0, "K % ", BK);                                     \
    if (act == kActNone) {                                                    \
      launch_moe<BM, BN, WM, WN, BK, ST, kActNone>(m);                        \
    } else if (act == kActSilu) {                                             \
      launch_moe<BM, BN, WM, WN, BK, ST, kActSilu>(m);                        \
    } else if (act == kActRelu2NoMul) {                                       \
      launch_moe<BM, BN, WM, WN, BK, ST, kActRelu2NoMul>(m);                  \
    } else {                                                                  \
      launch_moe<BM, BN, WM, WN, BK, ST, kActGeluTanh>(m);                    \
    }                                                                         \
  } while (0)
  if (block_m == 16 && block_n == 64) STRIX_MOE(16, 64, 1, 4, 32, 2);
  else if (block_m == 32 && block_n == 64) STRIX_MOE(32, 64, 2, 2, 32, 2);
  else if (block_m == 64 && block_n == 64) STRIX_MOE(64, 64, 2, 2, 32, 2);
  else if (block_m == 64 && block_n == 128) STRIX_MOE(64, 128, 2, 4, 64, 2);
  else if (block_m == 128 && block_n == 64) STRIX_MOE(128, 64, 4, 2, 64, 1);
  else if (block_m == 128 && block_n == 128) STRIX_MOE(128, 128, 4, 2, 64, 1);
  else if (block_m == 64 && block_n == 256) STRIX_MOE(64, 256, 2, 4, 32, 2);
  else TORCH_CHECK(false, "unsupported block_m/block_n ", block_m, "/", block_n);
#undef STRIX_MOE
}

}  // namespace strix
