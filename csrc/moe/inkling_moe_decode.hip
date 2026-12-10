// SPDX-License-Identifier: GPL-3.0-only
// Inkling 2 Mini MoE layer for decode and verify batches (T <= 64 tokens) in
// one launch: router, top-8 and layout, w13 GEMV + SwiGLU, w2 GEMV and the
// combine. Replaces four launches (route, w13, w2, combine) whose drains and
// ramps cost ~44 us of a 206 us layer at one token (arch profile: the parts
// sum to 162 us), see .py2cpp/p4-t1-design.md.
//
// Persistent blocks take work items by ticket (one global counter), in this
// order:
//   [0, R)            router items (inkling_moe_route.h); the last to finish
//                     selects and lays out every token's rows, then raises
//                     `routed`;
//   [R, R + U)        w13 items (tile, column block), tile-major: wait for
//                     `routed`, GEMV + SwiGLU (inkling_moe_gemv.h), count the
//                     tile's finished column blocks;
//   [R + U, R+U+D)    w2 items: wait until every w13 column block of the tile
//                     is done, GEMV, and the column block's last item sums the
//                     tokens' slots (the combine).
// An item only ever waits for items with lower tickets, and a ticket is only
// taken by a block that is running, so every wait ends (the waited-on items
// are held by running blocks that never wait for higher tickets): no
// co-residency assumption, no cooperative launch, safe under CUDA graphs.
// Every counter is reset by its last user, so the zeroed workspace is zero
// again when the launch ends:
//   router count      by the item that runs the selection;
//   combine counts    by the column block's last w2 item;
//   routed, done13,   by the item that finishes last (all items done, nobody
//   finished          reads them any more);
//   ticket, exit      by the last block to take its exit ticket (after it no
//                     block takes a ticket).
// The arithmetic is the standalone kernels': outputs are bitwise those of
// inkling_moe_route + inkling_moe_gemv (+ its combine epilogue).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "inkling_moe_gemv.h"
#include "inkling_moe_route.h"

namespace strix {
namespace {

using namespace strix::inkling;

constexpr int kThreads = kGemvThreads;

struct DecodeArgs {
  RouteSmallArgs route;
  GemvArgs w13;  // out: the SwiGLU rows [rows, N13 / 2]
  GemvArgs w2;   // act: those rows; out: down rows [rows, N2]; comb_out: [T, N2]
  int* ws;
  int router_items, n13_blocks, n2_blocks, total_items;
};

union DecodeLds {
  GemvLds gemv;
  uint8_t router[kRouterLdsBytes];
  SmallPlaceLds place;
};

template <bool MXFP8>
__global__ __launch_bounds__(kThreads) void inkling_moe_decode_kernel(DecodeArgs a) {
  __shared__ __attribute__((aligned(16))) DecodeLds lds;
  __shared__ int ticket_s, flag_s;
  int* ws = a.ws;
  const int u_items = a.w13.max_ctas * a.n13_blocks;
  for (;;) {
    if (threadIdx.x == 0) ticket_s = atomic_add_agent(ws + kWsDecodeTicket, 1);
    strix::barrier();
    const int item = ticket_s;
    strix::barrier();
    if (item >= a.total_items) {
      if (threadIdx.x == 0 &&
          atomic_add_agent(ws + kWsDecodeExit, 1) == (int)gridDim.x - 1) {
        store_relaxed_agent(ws + kWsDecodeTicket, 0);
        store_relaxed_agent(ws + kWsDecodeExit, 0);
      }
      return;
    }
    if (item < a.router_items) {
      const RouteSmallArgs& r = a.route;
      const int n_tile = item % r.n_tiles;
      const int group = (item / r.n_tiles) % r.groups;
      const int rt = item / (r.n_tiles * r.groups);
      router_partial_item<kThreads>(r.x, r.w, r.partials, r.t, r.tpad, r.e, r.h, n_tile, group,
                                    rt, reinterpret_cast<uint16_t*>(lds.router));
      release_block();
      if (threadIdx.x == 0)
        flag_s = atomic_add_agent(ws + kWsDecodeRouters, 1) == a.router_items - 1;
      acquire_block();
      if (flag_s) {
        if (threadIdx.x == 0) store_relaxed_agent(ws + kWsDecodeRouters, 0);
        route_small_finish<kThreads>(r, &lds.place);
        release_block();
        if (threadIdx.x == 0) __hip_atomic_store(ws + kWsDecodeRouted, 1, __ATOMIC_RELEASE,
                                                 __HIP_MEMORY_SCOPE_AGENT);
      }
    } else if (item < a.router_items + u_items) {
      const int j = item - a.router_items;
      const int tile = j / a.n13_blocks, n_blk = j % a.n13_blocks;
      if (threadIdx.x == 0) spin_until_at_least(ws + kWsDecodeRouted, 1);
      acquire_block();
      gemv_item<MXFP8, true, false>(a.w13, tile, n_blk, lds.gemv, flag_s);
      release_block();
      if (threadIdx.x == 0) atomic_add_agent(ws + kWsDone13 + tile, 1);
    } else {
      const int j = item - a.router_items - u_items;
      const int tile = j / a.n2_blocks, n_blk = j % a.n2_blocks;
      if (threadIdx.x == 0) {
        spin_until_at_least(ws + kWsDecodeRouted, 1);
        spin_until_at_least(ws + kWsDone13 + tile, a.n13_blocks);
      }
      acquire_block();
      gemv_item<MXFP8, false, true>(a.w2, tile, n_blk, lds.gemv, flag_s);
    }
    // Count the item; the last one resets the flags it and the others used.
    release_block();
    if (threadIdx.x == 0 &&
        atomic_add_agent(ws + kWsDecodeFinished, 1) == a.total_items - 1) {
      store_relaxed_agent(ws + kWsDecodeRouted, 0);
      for (int t = 0; t < a.w13.max_ctas; ++t) store_relaxed_agent(ws + kWsDone13 + t, 0);
      store_relaxed_agent(ws + kWsDecodeFinished, 0);
    }
  }
}

// Blocks that fit at once (occupancy x CUs), cached per kernel instance. More
// would only queue; fewer leaves CUs idle. Correctness does not depend on it.
int decode_grid(int items, const void* kernel, int slot) {
  static int per_cu[2] = {-1, -1};
  static int cus = 0;
  if (per_cu[slot] < 0) {
    int dev = 0;
    (void)hipGetDevice(&dev);
    hipDeviceProp_t prop;
    (void)hipGetDeviceProperties(&prop, dev);
    cus = prop.multiProcessorCount;
    int blocks = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, kThreads, 0) != hipSuccess ||
        blocks < 1)
      blocks = 1;
    per_cu[slot] = blocks;
  }
  return std::max(1, std::min(items, per_cu[slot] * cus));
}

}  // namespace

void inkling_moe_decode(torch::Tensor& out, torch::Tensor& ws, torch::Tensor& counts,
                        const torch::Tensor& x, const torch::Tensor& gate_w,
                        const torch::Tensor& bias, const torch::Tensor& expert_bounds,
                        const std::optional<torch::Tensor>& padding, const torch::Tensor& w13,
                        const torch::Tensor& w13_s, const std::optional<torch::Tensor>& w13_amax,
                        const std::optional<torch::Tensor>& w13_den, const torch::Tensor& w2,
                        const torch::Tensor& w2_s, const std::optional<torch::Tensor>& w2_amax,
                        const std::optional<torch::Tensor>& w2_den, int64_t topk,
                        double route_scale, double gate_cap, double up_cap, int64_t tile,
                        int64_t max_ctas, int64_t grid) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2,
              "x: contiguous bf16 [T, H]");
  const int64_t t = x.size(0), h = x.size(1), e = gate_w.size(0);
  const int64_t num_local = counts.numel();
  TORCH_CHECK(t >= 1 && t <= kSmallMaxTokens, "inkling_moe_decode: 1..64 tokens");
  TORCH_CHECK(topk == 8 && tile <= kGemvRows, "inkling_moe_decode: top-k 8, tiles of <= 16 rows");
  TORCH_CHECK(gate_w.scalar_type() == at::kBFloat16 && gate_w.is_contiguous() && gate_w.size(1) == h,
              "gate_w: contiguous bf16 [E, H]");
  TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.numel() == e, "bias: fp32 [E]");
  TORCH_CHECK(e <= 32 * kKeysPerLane && num_local <= kMaxLocal && h % 128 == 0,
              "E <= 256, <= 256 local experts, H % 128 == 0");
  TORCH_CHECK(max_ctas >= inkling::plan_max_ctas(t, topk, num_local, tile) &&
                  max_ctas <= kMaxTiles,
              "max_ctas: the plan's, <= 512");
  TORCH_CHECK(ws.scalar_type() == at::kInt && ws.is_contiguous() && ws.numel() >= kWsInts,
              "ws: zeroed int32 [1024]");
  TORCH_CHECK(counts.scalar_type() == at::kInt, "counts: int32");
  TORCH_CHECK(expert_bounds.scalar_type() == at::kInt && expert_bounds.numel() == 2,
              "expert_bounds: int32 [2]");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.size(0) == t,
              "out: contiguous bf16 [T, N2]");
  const bool mxfp8 = w13.scalar_type() != at::kByte;
  TORCH_CHECK((w2.scalar_type() != at::kByte) == mxfp8, "w13 and w2 in one format");
  const int64_t n13 = w13.size(1), k13 = mxfp8 ? w13.size(2) : w13.size(2) * 2;
  const int64_t n2 = w2.size(1), k2 = mxfp8 ? w2.size(2) : w2.size(2) * 2;
  TORCH_CHECK(k13 == h && k2 == n13 / 2 && n2 == out.size(1) && n13 % 256 == 0 &&
                  n2 % 128 == 0 && k2 % 64 == 0 && n2 / 128 <= kMaxNBlocks,
              "inkling_moe_decode: expert shapes");
  if (!mxfp8) {
    TORCH_CHECK(w13_amax && w13_den && w2_amax && w2_den, "NVFP4: amax and denominators");
  }
  const bool* pad_ptr = nullptr;
  if (padding) {
    TORCH_CHECK(padding->scalar_type() == at::kBool && padding->numel() == t, "padding: bool [T]");
    pad_ptr = padding->data_ptr<bool>();
  }
  const int64_t rows_n = tile * max_ctas;
  const int64_t groups = (h + kRouterGroup - 1) / kRouterGroup;
  const int64_t row_tiles = (t + 15) / 16, tpad = row_tiles * 16;
  auto i32 = x.options().dtype(at::kInt);
  // Routing outputs, the router partials, the SwiGLU rows and the down rows.
  auto meta = torch::empty({2 * t * topk + 2 * max_ctas + 3 + rows_n}, i32);
  int32_t* mp = meta.data_ptr<int32_t>();
  auto gam = torch::empty({rows_n}, x.options().dtype(at::kFloat));
  auto part = torch::empty({groups * tpad * e}, x.options().dtype(at::kFloat));
  auto act2 = torch::empty({rows_n, n13 / 2}, x.options());
  auto down = torch::empty({rows_n, n2}, x.options());
  int32_t* src2dst = mp;
  int32_t* rows = mp + t * topk;
  int32_t* tiles = rows + t * topk;
  int32_t* row_token = tiles + 2 * max_ctas + 3;

  DecodeArgs a{};
  RouteSmallArgs& r = a.route;
  r.x = reinterpret_cast<const uint16_t*>(x.data_ptr());
  r.w = reinterpret_cast<const uint16_t*>(gate_w.data_ptr());
  r.bias = bias.data_ptr<float>();
  r.bounds = expert_bounds.data_ptr<int32_t>();
  r.padding = pad_ptr;
  r.partials = part.data_ptr<float>();
  r.ws = ws.data_ptr<int>();
  r.src2dst = src2dst;
  r.gammas = gam.data_ptr<float>();
  r.rows = rows;
  r.tiles = tiles;
  r.row_token = row_token;
  r.route_scale = float(route_scale);
  r.t = int(t);
  r.tpad = int(tpad);
  r.e = int(e);
  r.h = int(h);
  r.groups = int(groups);
  r.n_tiles = int((e + 15) / 16);
  r.row_tiles = int(row_tiles);
  r.topk = int(topk);
  r.num_local = int(num_local);
  r.tile = int(tile);
  r.max_ctas = int(max_ctas);

  auto gemv = [&](GemvArgs& g, const uint16_t* act, const int32_t* row_tok, const torch::Tensor& w,
                  const torch::Tensor& s, const std::optional<torch::Tensor>& am,
                  const std::optional<torch::Tensor>& den, uint16_t* o, int64_t n, int64_t k) {
    g.act = act;
    g.row_token = row_tok;
    g.weight = w.data_ptr();
    g.scales = s.data_ptr();
    g.amax = mxfp8 ? nullptr : am->data_ptr<float>();
    g.denominator = mxfp8 ? nullptr : den->data_ptr<float>();
    g.tiles = tiles;
    g.out = o;
    g.max_ctas = int(max_ctas);
    g.tile_rows = int(tile);
    g.n = int(n);
    g.k = int(k);
  };
  gemv(a.w13, r.x, row_token, w13, w13_s, w13_amax, w13_den,
       reinterpret_cast<uint16_t*>(act2.data_ptr()), n13, k13);
  a.w13.gammas = gam.data_ptr<float>();
  a.w13.gate_cap = float(gate_cap);
  a.w13.up_cap = float(up_cap);
  gemv(a.w2, reinterpret_cast<const uint16_t*>(act2.data_ptr()), nullptr, w2, w2_s, w2_amax,
       w2_den, reinterpret_cast<uint16_t*>(down.data_ptr()), n2, k2);
  a.w2.src2dst = src2dst;
  a.w2.comb_out = reinterpret_cast<uint16_t*>(out.data_ptr());
  a.w2.comb_count = ws.data_ptr<int>() + kWsCombine;
  a.w2.t = int(t);
  a.w2.topk = int(topk);
  a.ws = ws.data_ptr<int>();
  a.router_items = int(r.n_tiles * groups * row_tiles);
  a.n13_blocks = int(n13 / 128);
  a.n2_blocks = int(n2 / 128);
  a.total_items = a.router_items + int(max_ctas) * (a.n13_blocks + a.n2_blocks);

  const void* kernel = mxfp8 ? reinterpret_cast<const void*>(&inkling_moe_decode_kernel<true>)
                             : reinterpret_cast<const void*>(&inkling_moe_decode_kernel<false>);
  const int blocks = grid > 0 ? int(std::min<int64_t>(grid, a.total_items))
                              : decode_grid(a.total_items, kernel, mxfp8 ? 1 : 0);
  auto stream = at::hip::getCurrentHIPStream();
  if (mxfp8) {
    hipLaunchKernelGGL(inkling_moe_decode_kernel<true>, dim3(blocks), dim3(kThreads), 0, stream, a);
  } else {
    hipLaunchKernelGGL(inkling_moe_decode_kernel<false>, dim3(blocks), dim3(kThreads), 0, stream,
                       a);
  }
}

}  // namespace strix
