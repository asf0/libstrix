// SPDX-License-Identifier: GPL-3.0-only
// Qwen4-35B-A3B hyper-connection combine_and_mix for prefill (4 streams of C
// columns, low rank L), three kernels in place of five:
//
// 1. hc_cn_down: combine + per-stream RMSNorm + the down GEMM, split by
//    stream. Block (s, BM rows) walks the stream's C columns in 256-column
//    steps: each wave instruction covers 512 contiguous bytes of one row (a
//    GEMM-style 32-128 byte slice of every row per step measured 5-10x slower
//    than the bytes alone: 2.0 ms at 2k rows for the loads and stores only).
//    It computes
//      out[m, s*C + k] = bf16(res[m, s*C + k] + bo[m, k] * 2 sigmoid(inj[m, s] / 4))
//    writes it, keeps sum(out^2) per row, and puts
//      a[m, k] = bf16(out + out * nw[s*C + k])      (the Gemma affine, no 1/rms)
//    in LDS. The L low-rank columns of the down GEMM run on WMMA (wave w owns
//    16-column tiles w, w+8, .. over all BM rows; B fragments straight from
//    L2); the 4 injection columns are dot products on the VALU in the same
//    pass. 1/rms is a per-row, per-stream factor, so it scales the stream's
//    partial product afterwards:
//      part[s, m, n] = rrms[m, s] * sum_k a[m, k] w_down[n, s*C + k].
//    The normed [M, 4C] is never written (vLLM writes it and reads it back
//    twice).
// 2. hc_down_reduce_silu: down = bf16(sum_s part[s]) (stream order 0..3), the
//    injection columns down[:, L:L+4] stored, lowrank = bf16(silu(down / 4)).
// 3. hc_up_gate_mix (hc_up_gate_mix.h) with NORM_X: the normed stream value
//    is rebuilt from out and rrms where the gate mix reads it.
//
// Rounding: out and lowrank as vLLM's chain; the normed value is bf16(out *
// (1 + nw)) in the GEMM (1/rms applied in fp32 after it) where vLLM rounds
// bf16(out * rrms * (1 + nw)), and bf16(out * rrms * (1 + nw)) in the gate mix
// as vLLM.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "hc_up_gate_mix.h"

namespace strix {
namespace {

constexpr int kHC = 4;
constexpr int kWaves = 8;                 // waves per block of kernel 1
constexpr int kThreads = kWaves * kWave;
constexpr int kBKA = 256;                 // columns per step (8 per lane)
constexpr int kPitchA = kBKA + 8;         // LDS row pitch, bf16
constexpr int kRowGroup = 4;           // rows whose loads are in flight together

__device__ __forceinline__ float bf16_bits_f(uint32_t h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ float round_bf16_f(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xffff0000u);
}

// BM rows of stream blockIdx.x; LT = L / 16 WMMA tiles, LT / kWaves per wave.
// PF: the first row group of the next step is loaded before this step's WMMA
// phase (kernel 1 at 8k rows 3.14 against 3.32 ms, at 2k 0.90 against 0.87).
template <int BM, int LT, bool PF>
__global__ __launch_bounds__(kThreads) void hc_cn_down_kernel(
    float* __restrict__ part, float* __restrict__ rrms_out, uint16_t* __restrict__ out,
    const uint16_t* __restrict__ res, const uint16_t* __restrict__ bo,
    const uint16_t* __restrict__ inj, const uint16_t* __restrict__ nw,
    const uint16_t* __restrict__ wd, int64_t rows, int cols, int64_t ldo, int64_t ldr,
    int64_t ldb, int64_t ldi, int64_t ldw, float eps) {
  constexpr int kRB = BM / 16;           // row blocks
  constexpr int kRW = BM / kWaves;       // rows per wave in the elementwise pass
  constexpr int kTW = LT / kWaves;       // tiles per wave
  constexpr int kRG = kRW < kRowGroup ? kRW : kRowGroup;
  constexpr int L = LT * 16;
  constexpr int P = L + kHC;             // part row width
  static_assert(BM % 16 == 0 && BM % kWaves == 0 && LT % kWaves == 0, "tiling");
  __shared__ __attribute__((aligned(16))) uint16_t s_a[BM * kPitchA];
  __shared__ float s_rr[BM];

  const int s = blockIdx.x;
  const int64_t m0 = int64_t(blockIdx.y) * BM;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int64_t kbase = int64_t(s) * cols;

  // Per-row state in LDS, each row owned by one wave (row % kWaves): the
  // gate 2 sigmoid(inj / 4), sum(out^2) and the 4 injection dot products.
  __shared__ float s_g[BM], s_st[BM][kHC + 1];
  for (int r = wave; r < BM; r += kWaves) {
    if (lane == 0) {
      const int64_t m = m0 + r;
      float gi = 0.f;
      if (m < rows) {
        const float v = bf16_bits_f(inj[m * ldi + s]);
        gi = 2.f / (1.f + expf(-v * (1.f / kHC)));
      }
      s_g[r] = gi;
#pragma unroll
      for (int q = 0; q <= kHC; ++q) s_st[r][q] = 0.f;
    }
  }
  __builtin_amdgcn_wave_barrier();

  f32x8 acc[kRB][kTW];
#pragma unroll
  for (int r = 0; r < kRB; ++r)
#pragma unroll
    for (int t = 0; t < kTW; ++t) acc[r][t] = f32x8{};

  // B fragment rows of this lane: tile wave + t*kWaves, row lane % 16.
  const uint16_t* wrow[kTW];
#pragma unroll
  for (int t = 0; t < kTW; ++t)
    wrow[t] = wd + int64_t((wave + t * kWaves) * 16 + lane % 16) * ldw + kbase;

  // Blocks start at different 256-column steps of the row (and wrap): with
  // every block at the same column offset, the rows' 16 KB stride sends all
  // concurrent accesses to the same memory channels (kernel 1 at 2k rows:
  // 2.13 ms unstaggered, 0.86 staggered by 256 columns, 1.29 by 64, 2.37 by
  // 16). A step covers columns (k0 + j) % cols, j < 256, for A and B alike.
  const int nsteps = cols / kBKA;
  const int start = int((blockIdx.y * kBKA) % cols);
  uint4 pr[kRG], pb[kRG];
  auto load_group = [&](uint4* ra, uint4* rbb, int kcol, int i0) {
#pragma unroll
    for (int ii = 0; ii < kRG; ++ii) {
      const int64_t m = m0 + wave + (i0 + ii) * kWaves;
      uint4 a = {}, b = {};
      if (m < rows) {
        a = *reinterpret_cast<const uint4*>(res + m * ldr + kbase + kcol);
        b = *reinterpret_cast<const uint4*>(bo + m * ldb + kcol);
      }
      ra[ii] = a;
      rbb[ii] = b;
    }
  };
  if (PF) load_group(pr, pb, (start + lane * 8) % cols, 0);
  for (int it = 0; it < nsteps; ++it) {
    const int k0 = start + it * kBKA;
    const int kc = (k0 + lane * 8) % cols;
    const uint4 rw = *reinterpret_cast<const uint4*>(nw + kbase + kc);
    uint4 wi[kHC];
#pragma unroll
    for (int q = 0; q < kHC; ++q)
      wi[q] = *reinterpret_cast<const uint4*>(wd + int64_t(L + q) * ldw + kbase + kc);
    const uint32_t wv[4] = {rw.x, rw.y, rw.z, rw.w};
    // Rows in groups of kRG: their loads in flight together, fewer registers
    // than all kRW at once.
#pragma unroll
    for (int i0 = 0; i0 < kRW; i0 += kRG) {
      uint4 rr[kRG], rb[kRG];
      if (PF && i0 == 0) {
#pragma unroll
        for (int ii = 0; ii < kRG; ++ii) {
          rr[ii] = pr[ii];
          rb[ii] = pb[ii];
        }
      } else {
        load_group(rr, rb, kc, i0);
      }
#pragma unroll
      for (int ii = 0; ii < kRG; ++ii) {
        const int r = wave + (i0 + ii) * kWaves;
        const int64_t m = m0 + r;
        const uint32_t rv[4] = {rr[ii].x, rr[ii].y, rr[ii].z, rr[ii].w};
        const uint32_t bv[4] = {rb[ii].x, rb[ii].y, rb[ii].z, rb[ii].w};
        const float gi = s_g[r];
        float ssi = 0.f, iji[kHC] = {};
        uint32_t ov[4], av[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float o0 = round_bf16_f(fmaf(bf16_lo(bv[q]), gi, bf16_lo(rv[q])));
          const float o1 = round_bf16_f(fmaf(bf16_hi(bv[q]), gi, bf16_hi(rv[q])));
          ssi = fmaf(o0, o0, ssi);
          ssi = fmaf(o1, o1, ssi);
          ov[q] = __builtin_amdgcn_perm(__float_as_uint(o1), __float_as_uint(o0), 0x07060302u);
          av[q] = pack_bf16x2(fmaf(o0, bf16_lo(wv[q]), o0), fmaf(o1, bf16_hi(wv[q]), o1));
          const float a0 = bf16_lo(av[q]), a1 = bf16_hi(av[q]);
#pragma unroll
          for (int j = 0; j < kHC; ++j) {
            const uint32_t w2 =
                (q == 0 ? wi[j].x : q == 1 ? wi[j].y : q == 2 ? wi[j].z : wi[j].w);
            iji[j] = fmaf(a0, bf16_lo(w2), iji[j]);
            iji[j] = fmaf(a1, bf16_hi(w2), iji[j]);
          }
        }
        ssi = group_sum<kWave>(ssi);
#pragma unroll
        for (int j = 0; j < kHC; ++j) iji[j] = group_sum<kWave>(iji[j]);
        if (lane == 0) {
          s_st[r][0] += ssi;
#pragma unroll
          for (int j = 0; j < kHC; ++j) s_st[r][1 + j] += iji[j];
        }
        if (m < rows)
          *reinterpret_cast<uint4*>(out + m * ldo + kbase + kc) =
              make_uint4(ov[0], ov[1], ov[2], ov[3]);
        *reinterpret_cast<uint4*>(s_a + r * kPitchA + lane * 8) =
            make_uint4(av[0], av[1], av[2], av[3]);
      }
    }
    barrier();
    if (PF && it + 1 < nsteps)
      load_group(pr, pb, (k0 + kBKA + lane * 8) % cols, 0);

    // WMMA over the step's 256 columns; B fragments of the next 16 columns
    // are loaded before the current ones are used.
    bf16x16 fb[2][kTW];
    auto load_b = [&](int buf, int kk) {
#pragma unroll
      for (int t = 0; t < kTW; ++t) {
        const uint4* p = reinterpret_cast<const uint4*>(wrow[t] + (k0 + kk) % cols);
        const uint4 lo = p[0], hi = p[1];
        const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          fb[buf][t][2 * e] = static_cast<short>(w[e] & 0xffffu);
          fb[buf][t][2 * e + 1] = static_cast<short>(w[e] >> 16);
        }
      }
    };
    auto mma = [&](int buf, int kk) {
#pragma unroll
      for (int r = 0; r < kRB; ++r) {
        const bf16x16 fa = load_frag_bf16(s_a + (r * 16) * kPitchA + kk, kPitchA, lane);
#pragma unroll
        for (int t = 0; t < kTW; ++t) acc[r][t] = wmma_bf16(fa, fb[buf][t], acc[r][t]);
      }
    };
    load_b(0, 0);
#pragma unroll 1
    for (int kk = 0; kk < kBKA; kk += 32) {
      load_b(1, kk + 16);
      mma(0, kk);
      if (kk + 32 < kBKA) load_b(0, kk + 32);
      mma(1, kk + 16);
    }
    barrier();
  }

  // 1/rms and the injection columns per row.
  for (int r = wave; r < BM; r += kWaves) {
    const int64_t m = m0 + r;
    if (lane == 0) {
      const float v = rsqrtf(s_st[r][0] / float(cols) + eps);
      s_rr[r] = v;
      if (m < rows) {
        rrms_out[m * kHC + s] = v;
        *reinterpret_cast<float4*>(part + (int64_t(s) * rows + m) * P + L) = make_float4(
            s_st[r][1] * v, s_st[r][2] * v, s_st[r][3] * v, s_st[r][4] * v);
      }
    }
  }
  barrier();
#pragma unroll
  for (int r = 0; r < kRB; ++r)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int row = r * 16 + acc_row(e, lane);
      const int64_t m = m0 + row;
      if (m < rows) {
        const float f = s_rr[row];
        float* p = part + (int64_t(s) * rows + m) * P + acc_col(lane);
#pragma unroll
        for (int t = 0; t < kTW; ++t) p[(wave + t * kWaves) * 16] = acc[r][t][e] * f;
      }
    }
}

// One thread per row and 4 columns of the down output (p = L + 4 columns).
__global__ void hc_down_reduce_silu_kernel(uint16_t* __restrict__ down,
                                           uint16_t* __restrict__ lowrank,
                                           const float* __restrict__ part, int64_t rows,
                                           int p, int low, int64_t ldd, int64_t ldl) {
  const int quads = p / 4;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t m = idx / quads;
  if (m >= rows) return;
  const int c = int(idx % quads) * 4;
  float4 v = *reinterpret_cast<const float4*>(part + m * p + c);
#pragma unroll
  for (int s = 1; s < kHC; ++s) {
    const float4 q = *reinterpret_cast<const float4*>(part + (int64_t(s) * rows + m) * p + c);
    v.x += q.x;
    v.y += q.y;
    v.z += q.z;
    v.w += q.w;
  }
  float d[4] = {round_bf16_f(v.x), round_bf16_f(v.y), round_bf16_f(v.z), round_bf16_f(v.w)};
  if (c >= low) {
    *reinterpret_cast<uint2*>(down + m * ldd + c) =
        make_uint2(pack_bf16x2(d[0], d[1]), pack_bf16x2(d[2], d[3]));
    return;
  }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float x = d[q] * (1.f / kHC);
    d[q] = x / (1.f + __expf(-x));
  }
  *reinterpret_cast<uint2*>(lowrank + m * ldl + c) =
      make_uint2(pack_bf16x2(d[0], d[1]), pack_bf16x2(d[2], d[3]));
}

// Kernel 1 tile: 64 rows (at 2k rows 0.87 ms, 32 rows 0.93).
constexpr int kBM = 64;
// Rows from which kernel 1 prefetches the next step (PF).
constexpr int64_t kPrefetchRows = 8192;

template <int BM, bool PF>
void launch_cn_down(hipStream_t stream, torch::Tensor& part, torch::Tensor& rrms,
                    torch::Tensor& out, const torch::Tensor& residual,
                    const torch::Tensor& block_output, const torch::Tensor& injection,
                    const torch::Tensor& norm_w, const torch::Tensor& w_down, int64_t rows,
                    int64_t cols, double eps) {
  hc_cn_down_kernel<BM, 16, PF><<<dim3(kHC, (rows + BM - 1) / BM), kThreads, 0, stream>>>(
      part.data_ptr<float>(), rrms.data_ptr<float>(),
      reinterpret_cast<uint16_t*>(out.data_ptr()),
      reinterpret_cast<const uint16_t*>(residual.data_ptr()),
      reinterpret_cast<const uint16_t*>(block_output.data_ptr()),
      reinterpret_cast<const uint16_t*>(injection.data_ptr()),
      reinterpret_cast<const uint16_t*>(norm_w.data_ptr()),
      reinterpret_cast<const uint16_t*>(w_down.data_ptr()), rows, int(cols), out.stride(0),
      residual.stride(0), block_output.stride(0), injection.stride(0), w_down.stride(0),
      float(eps));
}

}  // namespace

// residual [M, 4C], block_output [M, C], injection [M, >= 4] (the previous
// site's down columns L..), norm_w [4C] (GemmaRMSNorm per stream), w_down
// [N, 4C] (N >= L + 4: L low-rank rows, 4 injection rows, padding), w_up
// [4C, L]. Outputs: out [M, 4C] (the combined streams), y [M, C] (the next
// block's input), down [M, N] (columns L..L+3 written: the injection),
// lowrank [M, L]; scratch part [4, M, L + 4] fp32 and rrms [M, 4] fp32.
// C % 256 == 0, L = 256, 16-byte aligned rows.
void hc_prefill_mix_bf16(torch::Tensor& out, torch::Tensor& y, torch::Tensor& down,
                         torch::Tensor& lowrank, torch::Tensor& part, torch::Tensor& rrms,
                         const torch::Tensor& residual, const torch::Tensor& block_output,
                         const torch::Tensor& injection, const torch::Tensor& norm_w,
                         const torch::Tensor& w_down, const torch::Tensor& w_up, double eps) {
  const std::initializer_list<const torch::Tensor*> bf16s = {
      &out, &y, &down, &lowrank, &residual, &block_output, &injection, &norm_w, &w_down, &w_up};
  for (const torch::Tensor* t : bf16s)
    TORCH_CHECK(t->scalar_type() == at::kBFloat16 && t->dim() >= 1 && t->stride(-1) == 1,
                "hc_prefill_mix_bf16: bf16 tensors with contiguous last dims");
  TORCH_CHECK(part.scalar_type() == at::kFloat && rrms.scalar_type() == at::kFloat &&
                  part.is_contiguous() && rrms.is_contiguous(),
              "hc_prefill_mix_bf16: contiguous fp32 part / rrms");
  const int64_t rows = residual.size(0), dim = residual.size(1);
  const int64_t cols = dim / kHC, low = w_up.size(1);
  constexpr int64_t kLow = 256;
  TORCH_CHECK(dim == kHC * cols && cols % kBKA == 0, "residual [M, 4C], C % 256 == 0");
  TORCH_CHECK(block_output.size(0) == rows && block_output.size(1) == cols, "block_output [M, C]");
  TORCH_CHECK(injection.size(0) == rows && injection.size(1) >= kHC, "injection [M, >= 4]");
  TORCH_CHECK(norm_w.numel() == dim && norm_w.is_contiguous(), "norm_w [4C]");
  TORCH_CHECK(low == kLow && w_down.size(1) == dim && w_down.size(0) >= low + kHC &&
                  w_up.size(0) == dim,
              "w_down [N >= 260, 4C], w_up [4C, 256]");
  TORCH_CHECK(out.size(0) == rows && out.size(1) == dim && y.size(0) == rows &&
                  y.size(1) == cols && down.size(0) == rows && down.size(1) >= low + kHC &&
                  lowrank.size(0) == rows && lowrank.size(1) == low,
              "out [M, 4C], y [M, C], down [M, >= L + 4], lowrank [M, L]");
  TORCH_CHECK(part.numel() == kHC * rows * (low + kHC) && rrms.numel() == rows * kHC,
              "part [4, M, L + 4], rrms [M, 4]");
  const std::initializer_list<const torch::Tensor*> aligned = {
      &out, &residual, &block_output, &w_down, &w_up, &y, &lowrank, &norm_w};
  for (const torch::Tensor* t : aligned)
    TORCH_CHECK((t->dim() == 1 || t->stride(0) % 8 == 0) &&
                    reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                "hc_prefill_mix_bf16: 16-byte aligned rows");
  TORCH_CHECK(down.stride(0) % 4 == 0 && reinterpret_cast<uintptr_t>(down.data_ptr()) % 8 == 0,
              "hc_prefill_mix_bf16: 8-byte aligned down rows");
  if (rows == 0) return;
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  static_assert(kLow == 16 * 16, "kernel 1 runs L / 16 = 16 tiles");
  if (rows >= kPrefetchRows)
    launch_cn_down<kBM, true>(stream, part, rrms, out, residual, block_output, injection,
                              norm_w, w_down, rows, cols, eps);
  else
    launch_cn_down<kBM, false>(stream, part, rrms, out, residual, block_output, injection,
                               norm_w, w_down, rows, cols, eps);
  const int p = int(low + kHC);
  const int64_t threads = rows * (p / 4);
  hc_down_reduce_silu_kernel<<<dim3((threads + 255) / 256), 256, 0, stream>>>(
      reinterpret_cast<uint16_t*>(down.data_ptr()),
      reinterpret_cast<uint16_t*>(lowrank.data_ptr()), part.data_ptr<float>(), rows, p,
      int(low), down.stride(0), lowrank.stride(0));
  hc_ugm::launch<true>(stream, reinterpret_cast<uint16_t*>(y.data_ptr()),
                       reinterpret_cast<const uint16_t*>(lowrank.data_ptr()),
                       reinterpret_cast<const uint16_t*>(w_up.data_ptr()),
                       reinterpret_cast<const uint16_t*>(out.data_ptr()),
                       rrms.data_ptr<float>(),
                       reinterpret_cast<const uint16_t*>(norm_w.data_ptr()), rows,
                       int(low), int(cols), lowrank.stride(0), w_up.stride(0),
                       out.stride(0), y.stride(0));
}

}  // namespace strix
