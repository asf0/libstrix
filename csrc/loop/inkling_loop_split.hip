// SPDX-License-Identifier: GPL-3.0-only
// Lightweight 2-launch HIP split-K Inkling 2 loop controller blend for T <= 16
// (direct HIP replacement for Triton _down_rms_kernel + _up_blend_kernel):
// eliminates persistent ticket queue spinning and overlaps global down weight
// loads with the pair RMSNorm reduction.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../moe/inkling_moe_common.h"
#include "../strix_common.h"

namespace strix {
namespace {

using namespace strix::inkling;

constexpr int kSplitThreads = 128;  // 4 waves (one per rank-16 tile / 16-col tile)
constexpr int kSplitWaves = kSplitThreads / kWave;
constexpr int kRank = 64;
constexpr int kChunk = 128;      // down split width
constexpr int kUpCols = 64;      // up block column width (16 cols per wave)
constexpr int kMaxRows = 16;
constexpr int kMaxStreams = 64;
constexpr int kMaxD = 4096;
constexpr int kSplitRowVecs = kMaxD / (kWave * 4);  // 32 (up to D=4096)
constexpr int kPairStrideBf16 = kChunk + 8;         // bank-conflict-free (136 bf16)
constexpr int kHStrideBf16 = kRank + 8;             // 72 bf16
constexpr int kWsSplitInts = 128;

#pragma clang fp contract(off)

struct SplitArgs {
  const float* dest;
  const float* message;
  const uint16_t* down;
  const uint16_t* up;
  const uint16_t* norm_w;
  uint16_t* out;
  float* partials;  // [S, splits, T, kRank]
  float* x_buf;     // [S, T, D]
  float* sumsq;     // [S, n_up, T]
  int* count;       // [S], zeroed and left zeroed
  float pair_eps, norm_eps;
  int64_t dest_stride_s, w_stride_s;
  int s, t, d, splits, n_up;
};

__device__ __forceinline__ float wave_sum32(float v) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor(v, m, 32);
  return v;
}

__global__ __launch_bounds__(kSplitThreads, 8) void inkling_down_rms_kernel(SplitArgs a) {
  const int split = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int per_half = a.d / kChunk;
  const int half = split / per_half;
  const int k0 = (split % per_half) * kChunk;
  const float* src =
      half == 0 ? a.dest + s * a.dest_stride_s : a.message + (int64_t)s * a.t * a.d;

  // 1) Issue all down weight loads (4 waves cover the 4 x 16 = 64 rows of down, all 8 K-tiles of 16)
  // and chunk activation loads up front so DRAM latency overlaps row RMSNorm.
  const uint16_t* wsrc =
      a.down + (int64_t)s * kRank * 2 * a.d + (half * a.d + k0) + wave * 16 * int64_t(2 * a.d);
  bf16x16 wf[8];
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    wf[kt] = load_frag_bf16(wsrc + kt * 16, 2 * a.d, lane);
  }

  // Load src[0..T, k0..k0+128) in 4-float chunks across 128 threads (up to 4 iters for T<=16).
  constexpr int kMaxChunkIter = 4;  // 16 rows * 32 vecs / 128 threads = 4
  float4 cv[kMaxChunkIter];
  const int vr = tid >> 5, vc = (tid & 31) * 4;
#pragma unroll
  for (int q = 0; q < kMaxChunkIter; ++q) {
    const int r = vr + q * 4;
    if (r < a.t) cv[q] = *reinterpret_cast<const float4*>(src + (int64_t)r * a.d + k0 + vc);
  }

  __shared__ __attribute__((aligned(16))) uint16_t lds_pair[kMaxRows * kPairStrideBf16];
  __shared__ float lds_rstd[kMaxRows];

  // Compute row rstd across full D (4 rows concurrently across the 4 waves).
  for (int r = wave; r < a.t; r += kSplitWaves) {
    const float* row_p = src + (int64_t)r * a.d;
    float acc = 0.f;
    for (int c = lane * 4; c < a.d; c += kWave * 4) {
      const float4 v = *reinterpret_cast<const float4*>(row_p + c);
      acc = acc + v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float sum = wave_sum32(acc);
    if (lane == 0) lds_rstd[r] = rsqrtf(__fdiv_rn(sum, float(a.d)) + a.pair_eps);
  }
  strix::barrier();

  // Store scaled bf16 chunk into LDS (with padding rows zeroed to 16).
#pragma unroll
  for (int q = 0; q < kMaxChunkIter; ++q) {
    const int r = vr + q * 4;
    if (r < a.t) {
      const float rs = lds_rstd[r];
      const float4 x = cv[q];
      *reinterpret_cast<uint2*>(lds_pair + r * kPairStrideBf16 + vc) =
          make_uint2(pack_bf16x2(x.x * rs, x.y * rs), pack_bf16x2(x.z * rs, x.w * rs));
    } else if (r < kMaxRows) {
      *reinterpret_cast<uint2*>(lds_pair + r * kPairStrideBf16 + vc) = make_uint2(0u, 0u);
    }
  }
  strix::barrier();

  // Compute partial[T, 64] via 16x16x16 bf16 WMMA (wave owns columns wave*16 .. wave*16+15).
  f32x8 acc = f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    const bf16x16 af = load_frag_bf16(lds_pair + kt * 16, kPairStrideBf16, lane);
    acc = wmma_bf16(af, wf[kt], acc);
  }

  float* part_out =
      a.partials + ((int64_t)s * a.splits + split) * a.t * kRank + wave * 16;
  const int row_lo = lane >> 4, col_off = lane & 15;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int r = 2 * j + row_lo;
    if (r < a.t) part_out[r * kRank + col_off] = acc[j];
  }
}

__global__ __launch_bounds__(kSplitThreads, 8) void inkling_up_blend_kernel(SplitArgs a) {
  const int cb = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int c0 = cb * kUpCols;

  // 1) Prefetch up weights (wave owns columns c0 + wave*16 .. c0 + wave*16 + 15) + dest + message.
  const uint16_t* usrc = a.up + (int64_t)s * 2 * a.d * kRank + (c0 + wave * 16) * int64_t(kRank);
  bf16x16 gw[4], fw[4];
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    gw[kt] = load_frag_bf16(usrc + kt * 16, kRank, lane);
    fw[kt] = load_frag_bf16(usrc + (int64_t)a.d * kRank + kt * 16, kRank, lane);
  }

  // 2) Reduce split partials in exact split order (2 threads per (row, r)? We have 128 threads,
  // rank=64, so t*64 <= 1024 items; each thread handles t <= 8 rows cleanly in 1..8 steps).
  __shared__ __attribute__((aligned(16))) uint16_t lds_h[kMaxRows * kHStrideBf16];
  __shared__ float lds_sq[4][kMaxRows];
  __shared__ float lds_rstd[kMaxRows];

  const float* pbase = a.partials + (int64_t)s * a.splits * a.t * kRank;
  const int64_t step = (int64_t)a.t * kRank;
  for (int idx = tid; idx < a.t * kRank; idx += kSplitThreads) {
    const int r = idx / kRank, rk = idx % kRank;
    float h = 0.f;
    for (int sp = 0; sp < a.splits; ++sp) h = h + pbase[sp * step + idx];
    lds_h[r * kHStrideBf16 + rk] = f32_to_bf16_rtne(h);
  }
  for (int idx = tid; idx < (kMaxRows - a.t) * (kRank / 2); idx += kSplitThreads) {
    const int r = a.t + idx / (kRank / 2), rk = (idx % (kRank / 2)) * 2;
    *reinterpret_cast<uint32_t*>(lds_h + r * kHStrideBf16 + rk) = 0u;
  }
  strix::barrier();

  f32x8 g = f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32x8 f = g;
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    const bf16x16 hf = load_frag_bf16(lds_h + kt * 16, kHStrideBf16, lane);
    g = wmma_bf16(hf, gw[kt], g);
    f = wmma_bf16(hf, fw[kt], f);
  }

  const float* dest = a.dest + s * a.dest_stride_s;
  const float* msg = a.message + (int64_t)s * a.t * a.d;
  float* xs = a.x_buf + (int64_t)s * a.t * a.d;
  float* sumsq_out = a.sumsq + ((int64_t)s * a.n_up + cb) * a.t;
  const int col = c0 + wave * 16 + (lane & 15);
  const int row_lo = lane >> 4;

#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int r = 2 * j + row_lo;
    float xv = 0.f;
    if (r < a.t) {
      const int64_t off = (int64_t)r * a.d + col;
      xv = (1.f - tanhf(f[j])) * dest[off] + tanhf(g[j]) * msg[off];
      xs[off] = xv;
    }
    float sq = xv * xv;
#pragma unroll
    for (int sft = 8; sft >= 1; sft >>= 1) sq += __shfl_xor(sq, sft, 32);
    if ((lane & 15) == 0 && r < a.t) lds_sq[wave][r] = sq;
  }
  strix::barrier();

  for (int r = tid; r < a.t; r += kSplitThreads) {
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) sum = sum + lds_sq[w][r];
    sumsq_out[r] = sum;
  }

  release_block();
  __shared__ int last_s;
  if (tid == 0) last_s = atomic_add_agent(a.count + s, 1) == a.n_up - 1;
  strix::barrier();
  acquire_block();
  if (!last_s) return;
  if (tid == 0) store_relaxed_agent(a.count + s, 0);

  const float* ss = a.sumsq + (int64_t)s * a.n_up * a.t;
  for (int r = tid; r < a.t; r += kSplitThreads) {
    float acc = 0.f;
    for (int b = 0; b < a.n_up; ++b) acc = acc + ss[b * a.t + r];
    lds_rstd[r] = rsqrtf(__fdiv_rn(acc, float(a.d)) + a.norm_eps);
  }
  strix::barrier();

  const uint16_t* w_s = a.norm_w + s * a.w_stride_s;
  uint16_t* out_s = a.out + (int64_t)s * a.t * a.d;
  const int n4 = a.d >> 2;
  for (int r = 0; r < a.t; ++r) {
    const float rs = lds_rstd[r];
    const float4* __restrict__ xr = reinterpret_cast<const float4*>(xs + (int64_t)r * a.d);
    uint2* __restrict__ orow = reinterpret_cast<uint2*>(out_s + (int64_t)r * a.d);
    const uint2* __restrict__ wr = reinterpret_cast<const uint2*>(w_s);
    for (int i = tid; i < n4; i += kSplitThreads) {
      const float4 xv = xr[i];
      const uint2 ww = wr[i];
      const float4 wv = make_float4(bf16_lo(ww.x), bf16_hi(ww.x), bf16_lo(ww.y), bf16_hi(ww.y));
      orow[i] = make_uint2(pack_bf16x2((xv.x * rs) * wv.x, (xv.y * rs) * wv.y),
                           pack_bf16x2((xv.z * rs) * wv.z, (xv.w * rs) * wv.w));
    }
  }
}

#pragma clang fp contract(fast)

}  // namespace

void inkling_loop_split(torch::Tensor& out, torch::Tensor& ws, const torch::Tensor& dest,
                        const torch::Tensor& message, const torch::Tensor& down,
                        const torch::Tensor& up, const torch::Tensor& norm_w, double pair_eps,
                        double norm_eps) {
  TORCH_CHECK(message.is_cuda() && message.dim() == 3 && message.scalar_type() == at::kFloat &&
                  message.is_contiguous(),
              "inkling_loop_split: message must be contiguous fp32 (S, T, D)");
  const int64_t s = message.size(0), t = message.size(1), d = message.size(2);
  TORCH_CHECK(s >= 1 && s <= kMaxStreams && t >= 1 && t <= kMaxRows,
              "inkling_loop_split: 1..64 streams, 1..16 tokens");
  TORCH_CHECK(d % kChunk == 0 && d >= kChunk && d <= kMaxD,
              "inkling_loop_split: D % 128 == 0, D <= 4096");
  TORCH_CHECK(dest.is_cuda() && dest.scalar_type() == at::kFloat && dest.dim() == 3 &&
                  dest.sizes() == message.sizes() && dest.stride(1) == d && dest.stride(2) == 1 &&
                  dest.stride(0) % 4 == 0,
              "inkling_loop_split: dest must be fp32 (S, T, D), 16B stream stride");
  TORCH_CHECK(down.is_cuda() && down.scalar_type() == at::kBFloat16 && down.is_contiguous() &&
                  down.dim() == 3 && down.size(0) == s && down.size(1) == kRank &&
                  down.size(2) == 2 * d,
              "inkling_loop_split: down must be contiguous bf16 (S, 64, 2D)");
  TORCH_CHECK(up.is_cuda() && up.scalar_type() == at::kBFloat16 && up.is_contiguous() &&
                  up.dim() == 3 && up.size(0) == s && up.size(1) == 2 * d && up.size(2) == kRank,
              "inkling_loop_split: up must be contiguous bf16 (S, 2D, 64)");
  TORCH_CHECK(norm_w.is_cuda() && norm_w.scalar_type() == at::kBFloat16 && norm_w.dim() == 2 &&
                  norm_w.size(0) == s && norm_w.size(1) == d && norm_w.stride(1) == 1 &&
                  norm_w.stride(0) % 4 == 0,
              "inkling_loop_split: norm_w must be bf16 (S, D)");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                  out.sizes() == message.sizes(),
              "inkling_loop_split: out must be contiguous bf16 (S, T, D)");
  TORCH_CHECK(ws.is_cuda() && ws.scalar_type() == at::kInt && ws.is_contiguous() &&
                  ws.numel() >= kWsSplitInts,
              "inkling_loop_split: ws must be zeroed int32 [>= 128]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(dest.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(message.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(down.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(up.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(norm_w.data_ptr()) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0,
              "inkling_loop_split: pointer alignment mismatch");

  const int splits = int(2 * d / kChunk);
  const int n_up = int(d / kUpCols);
  const auto align256 = [](int64_t n) { return (n + 255) & ~int64_t(255); };
  const int64_t sz_part = align256(s * splits * t * kRank * 4);
  const int64_t sz_x = align256(s * t * d * 4);
  const int64_t sz_sumsq = align256(s * n_up * t * 4);
  auto scratch = torch::empty({sz_part + sz_x + sz_sumsq}, message.options().dtype(at::kByte));
  char* sp = reinterpret_cast<char*>(scratch.data_ptr());

  SplitArgs a{};
  a.dest = dest.data_ptr<float>();
  a.message = message.data_ptr<float>();
  a.down = reinterpret_cast<const uint16_t*>(down.data_ptr());
  a.up = reinterpret_cast<const uint16_t*>(up.data_ptr());
  a.norm_w = reinterpret_cast<const uint16_t*>(norm_w.data_ptr());
  a.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  a.partials = reinterpret_cast<float*>(sp);
  a.x_buf = reinterpret_cast<float*>(sp + sz_part);
  a.sumsq = reinterpret_cast<float*>(sp + sz_part + sz_x);
  a.count = ws.data_ptr<int>();
  a.pair_eps = float(pair_eps);
  a.norm_eps = float(norm_eps);
  a.dest_stride_s = dest.stride(0);
  a.w_stride_s = norm_w.stride(0);
  a.s = int(s);
  a.t = int(t);
  a.d = int(d);
  a.splits = splits;
  a.n_up = n_up;

  auto stream = at::hip::getCurrentHIPStream();
  hipLaunchKernelGGL(inkling_down_rms_kernel, dim3(splits, int(s)), dim3(kSplitThreads), 0, stream,
                     a);
  hipLaunchKernelGGL(inkling_up_blend_kernel, dim3(n_up, int(s)), dim3(kSplitThreads), 0, stream,
                     a);
}

}  // namespace strix
