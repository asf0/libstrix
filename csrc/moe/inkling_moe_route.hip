// SPDX-License-Identifier: GPL-3.0-only
// Inkling 2 Mini routing and combine in HIP (P4 track T1): replaces the
// Triton `_route_fused_kernel` / `_copy_rows_kernel` / `_scatter_bf16_kernel`
// of python/strix_vllm/inkling2_moe.py and the port's `k_group_partials`,
// `_route_tokens_kernel` and `_combine_kernel`.
//
// inkling_moe_route:
//   T <= 64   one launch. Each block is one router item (K group x 16
//             experts x 16 token rows, inkling_moe_route.h); the last block
//             to finish (a count, never a wait) selects every token's top 8
//             and lays out the rows (one bit per token per expert).
//   T > 64    two launches. Select: a block per 32 tokens runs the whole
//             router for them (8 waves x 16 experts, the three K groups as
//             three accumulators, summed in the port's order), selects their
//             top 8, counts rows per expert (integer atomics) and, with `x16`,
//             writes its rows as fp16 for the WMMA GEMM; the last block lays
//             out the experts (the port's `_place_experts`). Place: a block per
//             local expert ranks its rows in token order (ballots, no atomics)
//             and writes src2dst / gammas / rows / row_token.
//   Rows are never copied: the expert kernels gather act[row_token[r]].
//
// inkling_moe_combine: each token's slots summed in slot order in fp32 from
// zero, rounded to bf16 once (the port's `_combine_kernel`, bitwise).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "inkling_moe_route.h"

namespace strix {
namespace {

using namespace strix::inkling;

constexpr int kThreads = 256;
constexpr int kWaves = kThreads / 32;

// ---- T <= 64: one launch --------------------------------------------------------

__global__ __launch_bounds__(kThreads) void route_small_kernel(RouteSmallArgs a) {
  __shared__ __attribute__((aligned(16))) uint8_t lds[sizeof(SmallPlaceLds) > kRouterLdsBytes
                                                          ? sizeof(SmallPlaceLds)
                                                          : kRouterLdsBytes];
  __shared__ int last;
  const int item = blockIdx.x;
  const int n_tile = item % a.n_tiles;
  const int group = (item / a.n_tiles) % a.groups;
  const int rt = item / (a.n_tiles * a.groups);
  router_partial_item<kThreads>(a.x, a.w, a.partials, a.t, a.tpad, a.e, a.h, n_tile, group, rt,
                                reinterpret_cast<uint16_t*>(lds));
  release_block();
  if (threadIdx.x == 0) last = atomic_add_agent(a.ws + kWsRouteSmall, 1) == (int)gridDim.x - 1;
  acquire_block();
  if (!last) return;
  if (threadIdx.x == 0) store_relaxed_agent(a.ws + kWsRouteSmall, 0);
  route_small_finish<kThreads>(a, lds);
}

// ---- T > 64: select + place -------------------------------------------------------

constexpr int kLargeRows = 32;    // tokens per select block (two row tiles)
constexpr int kLargeKTile = 128;  // K columns staged per pass
constexpr int kLargeStride = kLargeKTile + 8;

struct RouteLargeArgs {
  const uint16_t* x;
  const uint16_t* w;
  const float* bias;
  const int32_t* bounds;
  const bool* padding;
  uint16_t* x16;  // optional fp16 copy of x
  int* ws;
  int32_t* counts;     // [num_local], zero on entry, left zero
  int32_t* slot_ids;   // [T * topk] local expert or -1
  float* slot_w;       // [T * topk]
  int32_t* starts;     // [3 * kMaxLocal]: first layout row, first routed row, end
  int32_t* src2dst;
  float* gammas;
  int32_t* rows;
  int32_t* tiles;
  int32_t* row_token;
  float route_scale;
  int t, e, h, topk, num_local, tile, max_ctas;
};

__global__ __launch_bounds__(kThreads) void route_large_select_kernel(RouteLargeArgs a) {
  constexpr int kARows = kLargeRows, kBRows = 128;
  constexpr int kChunks = (kARows + kBRows) * (kLargeKTile / 8);
  constexpr int kPer = (kChunks + kThreads - 1) / kThreads;
  __shared__ __attribute__((aligned(16))) uint16_t lds[(kARows + kBRows) * kLargeStride];
  __shared__ int last;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int tok0 = blockIdx.x * kLargeRows;
  const int k_tiles = a.h / kLargeKTile;
  const int groups = (a.h + kRouterGroup - 1) / kRouterGroup;

  uint4 reg[kPer];
  auto load = [&](int kt) {
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int c = i * kThreads + tid;
      reg[i] = make_uint4(0, 0, 0, 0);
      if (c < kChunks) {
        const int r = c / (kLargeKTile / 8);
        const int col = kt * kLargeKTile + (c % (kLargeKTile / 8)) * 8;
        if (r < kARows) {
          if (tok0 + r < a.t)
            reg[i] = *reinterpret_cast<const uint4*>(a.x + (int64_t)(tok0 + r) * a.h + col);
        } else if (r - kARows < a.e) {
          reg[i] = *reinterpret_cast<const uint4*>(a.w + (int64_t)(r - kARows) * a.h + col);
        }
      }
    }
  };
  // acc[g][rt]: K group g's partial of row tile rt for this wave's 16 experts.
  constexpr int kMaxGroups = 4;
  float8 acc[kMaxGroups][2];
#pragma unroll
  for (int g = 0; g < kMaxGroups; ++g)
#pragma unroll
    for (int r = 0; r < 2; ++r) acc[g][r] = float8{0, 0, 0, 0, 0, 0, 0, 0};

  load(0);
  for (int kt = 0; kt < k_tiles; ++kt) {
    strix::barrier();
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int c = i * kThreads + tid;
      if (c < kChunks) {
        const int r = c / (kLargeKTile / 8);
        *reinterpret_cast<uint4*>(lds + r * kLargeStride + (c % (kLargeKTile / 8)) * 8) = reg[i];
      }
    }
    strix::barrier();
    if (kt + 1 < k_tiles) load(kt + 1);
    const int g = kt / (kRouterGroup / kLargeKTile);
#pragma unroll
    for (int kk = 0; kk < kLargeKTile; kk += 16) {
      const uint4* bp = reinterpret_cast<const uint4*>(
          lds + (kARows + wave * 16 + (lane & 15)) * kLargeStride + kk);
      uint4 b2[2] = {bp[0], bp[1]};
      bf16x16 bf;
      __builtin_memcpy(&bf, b2, sizeof(bf));
#pragma unroll
      for (int rt = 0; rt < 2; ++rt) {
        const uint4* ap =
            reinterpret_cast<const uint4*>(lds + (rt * 16 + (lane & 15)) * kLargeStride + kk);
        uint4 a2[2] = {ap[0], ap[1]};
        bf16x16 af;
        __builtin_memcpy(&af, a2, sizeof(af));
        // g is uniform: a scalar switch keeps the accumulators in registers.
        switch (g) {
          case 0: acc[0][rt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc[0][rt]); break;
          case 1: acc[1][rt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc[1][rt]); break;
          case 2: acc[2][rt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc[2][rt]); break;
          default: acc[3][rt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc[3][rt]); break;
        }
      }
    }
  }
  strix::barrier();
  // Logits [32][E] in LDS: the groups summed in order; a last group shorter
  // than 1024 ran its zero tiles in the port (acc + 0, which only turns -0
  // into +0): `+ 0.0f` does the same.
  float* logits = reinterpret_cast<float*>(lds);
  const bool short_last = (a.h % kRouterGroup) != 0;
#pragma unroll
  for (int rt = 0; rt < 2; ++rt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float total = acc[0][rt][i];
      if (groups == 1 && short_last) total = total + 0.0f;
#pragma unroll
      for (int g = 1; g < kMaxGroups; ++g) {
        if (g < groups) {
          float p = acc[g][rt][i];
          if (g == groups - 1 && short_last) p = p + 0.0f;
          total = total + p;
        }
      }
      const int row = rt * 16 + 2 * i + (lane >> 4);
      const int ex = wave * 16 + (lane & 15);
      if (ex < a.e) logits[row * 128 + ex] = total;
    }
  }
  strix::barrier();
  const int lo = a.bounds[0], hi = a.bounds[1];
  for (int r = wave; r < kLargeRows; r += kWaves) {
    const int tok = tok0 + r;
    if (tok >= a.t) break;
    int ids[8];
    float wts[8];
    select_top8([&](int ex) { return logits[r * 128 + ex]; }, a.bias, a.e, a.route_scale, ids,
                wts);
    const bool pad = a.padding != nullptr && a.padding[tok];
    if (lane < 8) {
      int id = ids[0];
      float wt = wts[0];
#pragma unroll
      for (int k = 1; k < 8; ++k) {
        if (lane == k) {
          id = ids[k];
          wt = wts[k];
        }
      }
      const int local = (!pad && id >= lo && id < hi) ? id - lo : -1;
      a.slot_ids[(int64_t)tok * 8 + lane] = local;
      a.slot_w[(int64_t)tok * 8 + lane] = wt;
      if (local >= 0) atomicAdd(a.counts + local, 1);
    }
  }
  // fp16 copy of the rows for the WMMA GEMM (the staging copies it as is).
  if (a.x16 != nullptr) {
    const int vec = a.h / 8;
    for (int i = tid; i < kLargeRows * vec; i += kThreads) {
      const int r = i / vec, v = i % vec;
      if (tok0 + r < a.t) {
        const int64_t off = (int64_t)(tok0 + r) * a.h + v * 8;
        *reinterpret_cast<uint4*>(a.x16 + off) =
            bf16x8_to_f16x8(*reinterpret_cast<const uint4*>(a.x + off));
      }
    }
  }
  release_block();
  if (tid == 0) last = atomic_add_agent(a.ws + kWsRouteLarge, 1) == (int)gridDim.x - 1;
  acquire_block();
  if (!last) return;
  // The port's `_place_experts`: tile-padded expert segments in local order.
  __shared__ int cnt_s[kMaxLocal], start_s[kMaxLocal], first_s[kMaxLocal];
  for (int i = tid; i < kMaxLocal; i += kThreads) {
    cnt_s[i] = i < a.num_local ? __hip_atomic_load(a.counts + i, __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_AGENT)
                               : 0;
  }
  strix::barrier();
  if (tid < 32) {
    int my_tiles = 0, my_rows = 0;
#pragma unroll
    for (int j = 0; j < kMaxLocal / 32; ++j) {
      const int c = cnt_s[lane * (kMaxLocal / 32) + j];
      my_tiles += (c + a.tile - 1) / a.tile;
      my_rows += c;
    }
    int it = my_tiles, ir = my_rows;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int ot = __shfl_up(it, d, 32), orr = __shfl_up(ir, d, 32);
      if (lane >= d) {
        it += ot;
        ir += orr;
      }
    }
    int ta = it - my_tiles, ra = ir - my_rows;
#pragma unroll
    for (int j = 0; j < kMaxLocal / 32; ++j) {
      const int ex = lane * (kMaxLocal / 32) + j;
      const int c = cnt_s[ex];
      start_s[ex] = ta;
      first_s[ex] = ra;
      ta += (c + a.tile - 1) / a.tile;
      ra += c;
    }
    if (lane == 31) {
      a.tiles[2 * a.max_ctas] = it;
      a.tiles[2 * a.max_ctas + 1] = it * a.tile;
      a.tiles[2 * a.max_ctas + 2] = ir;
    }
  }
  strix::barrier();
  for (int ex = tid; ex < a.num_local; ex += kThreads) {
    const int t0 = start_s[ex], c = cnt_s[ex];
    const int end = t0 * a.tile + c;
    a.starts[ex] = t0 * a.tile;
    a.starts[kMaxLocal + ex] = first_s[ex];
    a.starts[2 * kMaxLocal + ex] = end;
    for (int j = t0; j * a.tile < end; ++j) {
      if (j < a.max_ctas) {
        a.tiles[j] = ex;
        a.tiles[a.max_ctas + j] = min((j + 1) * a.tile, end);
      }
    }
    a.counts[ex] = 0;
  }
  if (tid == 0) store_relaxed_agent(a.ws + kWsRouteLarge, 0);
}

// A block per local expert: its rows in token order (ballot ranks, no
// atomics). Block 0 also marks the slots no local expert takes.
__global__ __launch_bounds__(kThreads) void route_large_place_kernel(RouteLargeArgs a) {
  __shared__ int wave_cnt[kWaves];
  const int ex = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int start = a.starts[ex], first = a.starts[kMaxLocal + ex];
  const int count = a.starts[2 * kMaxLocal + ex] - start;
  if (count == 0 && ex != 0) return;
  const int slots = a.t * a.topk;
  int running = 0;
  for (int base = 0; base < slots; base += kThreads) {
    const int i = base + tid;
    const int id = i < slots ? a.slot_ids[i] : -2;
    const bool mine = id == ex;
    if (ex == 0 && id == -1) a.src2dst[i] = -1;
    const uint32_t ball = (uint32_t)__ballot(mine);
    if (lane == 0) wave_cnt[wave] = __popc(ball);
    strix::barrier();
    int before = running;
    int total = 0;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) {
      const int c = wave_cnt[w];
      if (w < wave) before += c;
      total += c;
    }
    if (mine) {
      const int rank = before + __popc(ball & ((1u << lane) - 1u));
      const int dst = start + rank;
      a.src2dst[i] = dst;
      a.gammas[dst] = a.slot_w[i];
      a.rows[first + rank] = dst;
      a.row_token[dst] = i / a.topk;
    }
    running += total;
    strix::barrier();
  }
}

// ---- combine ----------------------------------------------------------------------

__global__ __launch_bounds__(kThreads) void combine_kernel(uint16_t* __restrict__ out,
                                                          const uint16_t* __restrict__ down,
                                                          const int32_t* __restrict__ src2dst,
                                                          int h, int topk) {
  const int tok = blockIdx.x;
  int rows[kMaxTopk];
#pragma unroll
  for (int s = 0; s < kMaxTopk; ++s) rows[s] = s < topk ? src2dst[tok * topk + s] : -1;
  for (int c = threadIdx.x * 8; c < h; c += kThreads * 8) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < kMaxTopk; ++s) {
      if (s < topk) {
        uint4 v = make_uint4(0, 0, 0, 0);
        if (rows[s] >= 0) v = *reinterpret_cast<const uint4*>(down + (int64_t)rows[s] * h + c);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[2 * j] += bf16_lo(w[j]);
          acc[2 * j + 1] += bf16_hi(w[j]);
        }
      }
    }
    uint4 o;
    o.x = (uint32_t)f32_to_bf16_rtne(acc[0]) | ((uint32_t)f32_to_bf16_rtne(acc[1]) << 16);
    o.y = (uint32_t)f32_to_bf16_rtne(acc[2]) | ((uint32_t)f32_to_bf16_rtne(acc[3]) << 16);
    o.z = (uint32_t)f32_to_bf16_rtne(acc[4]) | ((uint32_t)f32_to_bf16_rtne(acc[5]) << 16);
    o.w = (uint32_t)f32_to_bf16_rtne(acc[6]) | ((uint32_t)f32_to_bf16_rtne(acc[7]) << 16);
    *reinterpret_cast<uint4*>(out + (int64_t)tok * h + c) = o;
  }
}

void check_i32(const torch::Tensor& t, int64_t min_numel, const char* name) {
  TORCH_CHECK(t.scalar_type() == at::kInt && t.is_contiguous() && t.numel() >= min_numel, name,
              ": contiguous int32 with at least ", min_numel, " entries");
}

}  // namespace

void inkling_moe_route(torch::Tensor& src2dst, torch::Tensor& gammas, torch::Tensor& rows,
                       torch::Tensor& tiles, torch::Tensor& row_token, torch::Tensor& ws,
                       torch::Tensor& counts, const torch::Tensor& x, const torch::Tensor& gate_w,
                       const torch::Tensor& bias, const torch::Tensor& expert_bounds,
                       const std::optional<torch::Tensor>& padding,
                       const std::optional<torch::Tensor>& x16,
                       const std::optional<torch::Tensor>& partials, int64_t topk,
                       double route_scale, int64_t tile, int64_t max_ctas) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2,
              "x: contiguous bf16 [T, H]");
  TORCH_CHECK(gate_w.scalar_type() == at::kBFloat16 && gate_w.is_contiguous() &&
                  gate_w.size(1) == x.size(1),
              "gate_w: contiguous bf16 [E, H]");
  TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.numel() == gate_w.size(0), "bias: fp32 [E]");
  TORCH_CHECK(topk == 8, "inkling_moe_route: top-k 8 (the renormalisation's order)");
  const int64_t t = x.size(0), h = x.size(1), e = gate_w.size(0);
  const int64_t num_local = counts.numel();
  TORCH_CHECK(e >= topk && e <= 32 * kKeysPerLane && num_local >= 1 && num_local <= kMaxLocal &&
                  h >= 128 && h % 128 == 0,
              "inkling_moe_route: topk <= E <= 256, 1..256 local experts, H >= 128 and H % 128 == 0");
  TORCH_CHECK(t >= 1, "inkling_moe_route: at least one token");
  TORCH_CHECK(t <= kSmallMaxTokens || h <= 4 * kRouterGroup,
              "inkling_moe_route: large-batch path supports H <= 4096, got ", h);
  TORCH_CHECK(max_ctas >= inkling::plan_max_ctas(t, topk, num_local, tile),
              "max_ctas below the plan's");
  const int64_t rows_n = tile * max_ctas;
  check_i32(src2dst, t * topk, "src2dst");
  check_i32(rows, t * topk, "rows");
  check_i32(tiles, 2 * max_ctas + 3, "tiles");
  check_i32(row_token, rows_n, "row_token");
  check_i32(ws, kWsInts, "ws");
  check_i32(counts, num_local, "counts");
  check_i32(expert_bounds, 2, "expert_bounds");
  TORCH_CHECK(gammas.scalar_type() == at::kFloat && gammas.numel() >= rows_n, "gammas: fp32 [rows]");
  const bool* pad_ptr = nullptr;
  if (padding) {
    TORCH_CHECK(padding->scalar_type() == at::kBool && padding->numel() == t, "padding: bool [T]");
    pad_ptr = padding->data_ptr<bool>();
  }
  auto stream = at::hip::getCurrentHIPStream();
  const auto u16 = [](const torch::Tensor& v) {
    return reinterpret_cast<const uint16_t*>(v.data_ptr());
  };
  if (t <= kSmallMaxTokens) {
    TORCH_CHECK(!x16, "x16 is written by the T > 64 path only");
    const int64_t groups = (h + kRouterGroup - 1) / kRouterGroup;
    const int64_t row_tiles = (t + 15) / 16, tpad = row_tiles * 16;
    torch::Tensor part;
    if (partials) {
      TORCH_CHECK(partials->scalar_type() == at::kFloat && partials->is_contiguous() &&
                      partials->numel() >= groups * tpad * e,
                  "partials: fp32 [groups, 16 * ceil(T / 16), E]");
      part = *partials;
    } else {
      part = torch::empty({groups, tpad, e}, x.options().dtype(at::kFloat));
    }
    RouteSmallArgs a{u16(x), u16(gate_w), bias.data_ptr<float>(), expert_bounds.data_ptr<int32_t>(),
                     pad_ptr, part.data_ptr<float>(), ws.data_ptr<int>(),
                     src2dst.data_ptr<int32_t>(), gammas.data_ptr<float>(),
                     rows.data_ptr<int32_t>(), tiles.data_ptr<int32_t>(),
                     row_token.data_ptr<int32_t>(), float(route_scale), int(t), int(tpad), int(e),
                     int(h), int(groups), int((e + 15) / 16), int(row_tiles), int(topk),
                     int(num_local), int(tile), int(max_ctas)};
    const int items = int(a.n_tiles * groups * row_tiles);
    hipLaunchKernelGGL(route_small_kernel, dim3(items), dim3(kThreads), 0, stream, a);
    return;
  }
  TORCH_CHECK(!partials, "partials are written by the T <= 64 path only");
  uint16_t* x16_ptr = nullptr;
  if (x16) {
    TORCH_CHECK(x16->scalar_type() == at::kHalf && x16->is_contiguous() && x16->numel() >= t * h,
                "x16: contiguous fp16 [T, H]");
    x16_ptr = reinterpret_cast<uint16_t*>(x16->data_ptr());
  }
  auto scratch = torch::empty({t * topk * 2 + 3 * kMaxLocal}, x.options().dtype(at::kInt));
  int32_t* sp = scratch.data_ptr<int32_t>();
  RouteLargeArgs a{u16(x), u16(gate_w), bias.data_ptr<float>(), expert_bounds.data_ptr<int32_t>(),
                   pad_ptr, x16_ptr, ws.data_ptr<int>(), counts.data_ptr<int32_t>(), sp,
                   reinterpret_cast<float*>(sp + t * topk), sp + 2 * t * topk,
                   src2dst.data_ptr<int32_t>(), gammas.data_ptr<float>(), rows.data_ptr<int32_t>(),
                   tiles.data_ptr<int32_t>(), row_token.data_ptr<int32_t>(), float(route_scale),
                   int(t), int(e), int(h), int(topk), int(num_local), int(tile), int(max_ctas)};
  TORCH_CHECK(e <= 128, "inkling_moe_route: the T > 64 path takes E <= 128");
  hipLaunchKernelGGL(route_large_select_kernel, dim3((t + kLargeRows - 1) / kLargeRows),
                     dim3(kThreads), 0, stream, a);
  hipLaunchKernelGGL(route_large_place_kernel, dim3(num_local), dim3(kThreads), 0, stream, a);
}

void inkling_moe_combine(torch::Tensor& out, const torch::Tensor& down,
                         const torch::Tensor& src2dst, int64_t topk) {
  TORCH_CHECK(down.scalar_type() == at::kBFloat16 && down.is_contiguous(), "down: contiguous bf16");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous(), "out: contiguous bf16");
  TORCH_CHECK(topk <= kMaxTopk && src2dst.scalar_type() == at::kInt && src2dst.is_contiguous(),
              "src2dst: int32 [T * topk], topk <= 8");
  const int64_t h = down.size(1);
  const int64_t t = src2dst.numel() / topk;
  TORCH_CHECK(h % 8 == 0 && out.size(0) == t && out.size(1) == h, "combine: shapes");
  if (t == 0) return;
  hipLaunchKernelGGL(combine_kernel, dim3(t), dim3(kThreads), 0, at::hip::getCurrentHIPStream(),
                     reinterpret_cast<uint16_t*>(out.data_ptr()),
                     reinterpret_cast<const uint16_t*>(down.data_ptr()),
                     src2dst.data_ptr<int32_t>(), int(h), int(topk));
}

}  // namespace strix
