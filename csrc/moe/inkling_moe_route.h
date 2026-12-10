// SPDX-License-Identifier: GPL-3.0-only
// Inkling 2 Mini routing on gfx1151: router logits, top-k, routing weights and
// the expert row layout, with the port's arithmetic
// (vllm.models.inkling2.amd.ops.moe: `_k_group_tile`, `_select_experts`,
// `_routing_weights`, `_place_experts`; libstrix's Triton
// `_route_fused_kernel`). Device code shared by inkling_moe_route.hip (the
// standalone routing ops) and inkling_moe_decode.hip (the decode megakernel).
//
// Router logits: the port sums 1024-wide K groups in order, each group a
// chain of eight 128-wide `tl.dot`s from zero (on gfx1151 a chain of 64
// v_wmma_f32_16x16x16_bf16 in K order). The kernels here run the same chain
// per group (zero tiles past the hidden size included) and sum the groups in
// the same order, so the logits are meant to match bitwise; the routing math
// after it (sigmoid with a correctly rounded division, the selection keys,
// log-sigmoid, the renormalisation with `_sum8`'s order) uses exp / log /
// log1p as Triton compiles them (triton_math.h; ROCm's ocml differs in the last
// bit) with contraction off. tests/test_inkling_moe_gpu.py checks it.
#pragma once

#include "inkling_moe_common.h"
#include "triton_math.h"

namespace strix {
namespace inkling {

// ---- router partials ----------------------------------------------------------
//
// One item: K group `group` of the router for 16 experts (column tile
// `n_tile`) and the 16 token rows of row tile `rt`: a chain of 64 bf16 WMMAs
// over the group's 1024 columns (columns past `h` and rows past `t` load as
// zeros, as the port's masked loads do). The block's threads load the whole
// 64 KiB slice (A 16 x 1024, B 16 x 1024 bf16) into registers at once (one
// memory latency instead of eight), then stage it into LDS a quarter at a
// time; wave 0 runs the chain. Stores the fp32 partial to
// partials[(group * tpad + row) * e + expert].
constexpr int kRouterQuarter = 256;                // K columns staged per pass
constexpr int kRouterLdsStride = kRouterQuarter + 8;  // bf16, conflict-free rows
constexpr int kRouterLdsBytes = 2 * 16 * kRouterLdsStride * 2;

template <int THREADS>
__device__ __forceinline__ void router_partial_item(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ partials,
    int t, int tpad, int e, int h, int n_tile, int group, int rt, uint16_t* lds) {
  static_assert(THREADS == 256 || THREADS == 128, "router item: 128 or 256 threads");
  // 16 rows x 1024 columns = 2048 16-byte chunks per operand; chunk c is row
  // c / 128, columns (c % 128) * 8 .. + 7.
  constexpr int kChunks = 2 * 16 * (kRouterGroup / 8);  // A then B
  constexpr int kPerThread = kChunks / THREADS;
  const int tid = threadIdx.x;
  uint4 reg[kPerThread];
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int c = i * THREADS + tid;
    const bool is_b = c >= kChunks / 2;
    const int cc = is_b ? c - kChunks / 2 : c;
    const int r = cc / (kRouterGroup / 8);
    const int col = group * kRouterGroup + (cc % (kRouterGroup / 8)) * 8;
    const int src_row = is_b ? n_tile * 16 + r : rt * 16 + r;
    const bool ok = col < h && (is_b ? src_row < e : src_row < t);
    const uint16_t* base = is_b ? w : x;
    reg[i] = ok ? *reinterpret_cast<const uint4*>(base + (int64_t)src_row * h + col)
                : make_uint4(0, 0, 0, 0);
  }
  uint16_t* lds_a = lds;
  uint16_t* lds_b = lds + 16 * kRouterLdsStride;
  float8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
  const int lane = tid & 31;
#pragma unroll
  for (int q = 0; q < kRouterGroup / kRouterQuarter; ++q) {
    strix::barrier();
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int c = i * THREADS + tid;
      const bool is_b = c >= kChunks / 2;
      const int cc = is_b ? c - kChunks / 2 : c;
      const int r = cc / (kRouterGroup / 8);
      const int col = (cc % (kRouterGroup / 8)) * 8;  // within the group
      if (col / kRouterQuarter == q) {
        uint16_t* dst = (is_b ? lds_b : lds_a) + r * kRouterLdsStride + (col % kRouterQuarter);
        *reinterpret_cast<uint4*>(dst) = reg[i];
      }
    }
    strix::barrier();
    if (tid < 32) {
#pragma unroll
      for (int kk = 0; kk < kRouterQuarter; kk += 16) {
        const uint4* ap =
            reinterpret_cast<const uint4*>(lds_a + (lane & 15) * kRouterLdsStride + kk);
        const uint4* bp =
            reinterpret_cast<const uint4*>(lds_b + (lane & 15) * kRouterLdsStride + kk);
        uint4 a2[2] = {ap[0], ap[1]};
        uint4 b2[2] = {bp[0], bp[1]};
        bf16x16 af, bf;
        __builtin_memcpy(&af, a2, sizeof(af));
        __builtin_memcpy(&bf, b2, sizeof(bf));
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc);
      }
    }
  }
  if (tid < 32) {
    const int expert = n_tile * 16 + (lane & 15);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = rt * 16 + 2 * i + (lane >> 4);
      if (row < tpad && expert < e)
        partials[((int64_t)group * tpad + row) * e + expert] = acc[i];
    }
  }
}

// ---- selection ----------------------------------------------------------------

#pragma clang fp contract(off)

// `_selection_keys`: order-preserving bits of sigmoid(logit) + bias in the
// high word, E - expert in the low 16 bits (ties prefer the lower expert).
__device__ __forceinline__ uint64_t selection_key(float logit, float bias, int expert, int e) {
  if (expert >= e) return 0;
  const float sigmoid = __fdiv_rn(1.0f, 1.0f + triton_math::exp_f32(-logit));
  const float selection = sigmoid + bias;
  uint32_t bits = __float_as_uint(selection);
  bits ^= (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return ((uint64_t)bits << 16) | (uint64_t)(uint32_t)(e - expert);
}

__device__ __forceinline__ float log_sigmoid(float x) {
  return fminf(x, 0.0f) - triton_math::log1p_f32(triton_math::exp_f32(-fabsf(x)));
}

// `_routing_weights` for top 8 (`_sum8`'s order): `lp` the log-sigmoids of
// the selected logits in slot order.
__device__ __forceinline__ void routing_weights8(const float (&lp)[8], float route_scale,
                                                 float (&w)[8]) {
  float m = lp[0];
#pragma unroll
  for (int k = 1; k < 8; ++k) m = fmaxf(m, lp[k]);
  float s[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) s[k] = triton_math::exp_f32(lp[k] - m);
  const float total = ((s[0] + s[2]) + (s[1] + s[3])) + ((s[4] + s[6]) + (s[5] + s[7]));
  const float lse = m + triton_math::log_f32(total);
#pragma unroll
  for (int k = 0; k < 8; ++k) w[k] = triton_math::exp_f32(lp[k] - lse) * route_scale;
}

#pragma clang fp contract(fast)

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int mask) {
  const uint32_t lo = (uint32_t)__shfl_xor((int)(uint32_t)v, mask, 32);
  const uint32_t hi = (uint32_t)__shfl_xor((int)(uint32_t)(v >> 32), mask, 32);
  return ((uint64_t)hi << 32) | lo;
}

// One wave selects token `token`'s top 8 from `logits(expert)` (a callable
// giving the summed logit of an expert, read by lane l for experts l, l + 32,
// ...): ids (global expert index) and routing weights in slot order, in every
// lane. E <= 32 * kKeysPerLane.
constexpr int kKeysPerLane = 8;  // 256 experts

template <class LogitFn>
__device__ __forceinline__ void select_top8(LogitFn logits, const float* __restrict__ bias,
                                            int e, float route_scale, int (&ids)[8],
                                            float (&weights)[8]) {
  const int lane = threadIdx.x & 31;
  uint64_t key[kKeysPerLane];
  float lg[kKeysPerLane];
#pragma unroll
  for (int j = 0; j < kKeysPerLane; ++j) {
    const int expert = lane + 32 * j;
    lg[j] = expert < e ? logits(expert) : 0.f;
    key[j] = expert < e ? selection_key(lg[j], bias[expert], expert, e) : 0;
  }
  float sel[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    uint64_t best = 0;
#pragma unroll
    for (int j = 0; j < kKeysPerLane; ++j) best = key[j] > best ? key[j] : best;
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
      const uint64_t o = shfl_xor_u64(best, s);
      best = o > best ? o : best;
    }
    // The owner (keys are unique) clears it and broadcasts its logit.
    float mine = 0.f;
    bool own = false;
#pragma unroll
    for (int j = 0; j < kKeysPerLane; ++j) {
      if (key[j] == best && best != 0) {
        mine = lg[j];
        own = true;
        key[j] = 0;
      }
    }
    const uint32_t owner_mask = (uint32_t)__ballot(own);
    const int owner = owner_mask ? __builtin_ctz(owner_mask) : 0;
    sel[k] = __shfl(mine, owner, 32);
    ids[k] = e - (int)(best & 0xFFFFu);
  }
  float lp[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) lp[k] = log_sigmoid(sel[k]);
  routing_weights8(lp, route_scale, weights);
}

// ---- placement for small batches (one block) ------------------------------------
//
// After `select_top8` of every token (local expert per (token, slot) in
// `local_ids`, weight in `slot_w`, both in LDS), one block lays out the rows:
// a bit per token for each local expert (T <= 64), experts in local order,
// ceil(rows / tile) tiles each, an expert's rows in token order. Writes
// src2dst, gammas, rows, row_token and tiles (entries past num_tiles left as
// they are, as the port leaves them).
struct SmallPlaceLds {
  unsigned long long masks[kMaxLocal];
  int tile_start[kMaxLocal];
  int first_routed[kMaxLocal];
  int seg_end[kMaxLocal];
  int local_ids[kSmallMaxTokens * kMaxTopk];
  float slot_w[kSmallMaxTokens * kMaxTopk];
  int totals[3];
};

template <int THREADS>
__device__ __forceinline__ void small_place(SmallPlaceLds& s, int t, int topk, int num_local,
                                            int tile, int max_ctas, int32_t* __restrict__ src2dst,
                                            float* __restrict__ gammas,
                                            int32_t* __restrict__ rows_out,
                                            int32_t* __restrict__ tiles,
                                            int32_t* __restrict__ row_token) {
  const int tid = threadIdx.x;
  for (int i = tid; i < kMaxLocal; i += THREADS) s.masks[i] = 0ull;
  strix::barrier();
  for (int i = tid; i < t * topk; i += THREADS) {
    const int l = s.local_ids[i];
    if (l >= 0) atomicOr(&s.masks[l], 1ull << (i / topk));
  }
  strix::barrier();
  // Prefix sums over the local experts in one wave (8 experts a lane).
  if (tid < 32) {
    const int lane = tid;
    int cnt[kMaxLocal / 32], tl[kMaxLocal / 32];
    int my_tiles = 0, my_rows = 0;
#pragma unroll
    for (int j = 0; j < kMaxLocal / 32; ++j) {
      const int ex = lane * (kMaxLocal / 32) + j;
      cnt[j] = ex < num_local ? __popcll(s.masks[ex]) : 0;
      tl[j] = (cnt[j] + tile - 1) / tile;
      my_tiles += tl[j];
      my_rows += cnt[j];
    }
    int inc_tiles = my_tiles, inc_rows = my_rows;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int ot = __shfl_up(inc_tiles, d, 32), orr = __shfl_up(inc_rows, d, 32);
      if (lane >= d) {
        inc_tiles += ot;
        inc_rows += orr;
      }
    }
    int tile_acc = inc_tiles - my_tiles, row_acc = inc_rows - my_rows;
#pragma unroll
    for (int j = 0; j < kMaxLocal / 32; ++j) {
      const int ex = lane * (kMaxLocal / 32) + j;
      s.tile_start[ex] = tile_acc;
      s.first_routed[ex] = row_acc;
      s.seg_end[ex] = tile_acc * tile + cnt[j];
      tile_acc += tl[j];
      row_acc += cnt[j];
    }
    if (lane == 31) {
      s.totals[0] = inc_tiles;  // num_tiles
      s.totals[1] = inc_rows;   // routed rows
    }
  }
  strix::barrier();
  const int num_tiles = s.totals[0];
  // Tiles: each tile's expert and end row.
  for (int ex = tid; ex < num_local; ex += THREADS) {
    const int t0 = s.tile_start[ex];
    const int end = s.seg_end[ex];
    for (int j = t0; j * tile < end; ++j) {
      if (j < max_ctas) {
        tiles[j] = ex;
        tiles[max_ctas + j] = min((j + 1) * tile, end);
      }
    }
  }
  if (tid == 0) {
    tiles[2 * max_ctas] = num_tiles;
    tiles[2 * max_ctas + 1] = num_tiles * tile;
    tiles[2 * max_ctas + 2] = s.totals[1];
  }
  // Rows of each (token, slot).
  for (int i = tid; i < t * topk; i += THREADS) {
    const int l = s.local_ids[i];
    const int tok = i / topk;
    int dst = -1;
    if (l >= 0) {
      const unsigned long long m = s.masks[l];
      const int rank = __popcll(m & ((1ull << tok) - 1ull));
      dst = s.tile_start[l] * tile + rank;
      gammas[dst] = s.slot_w[i];
      rows_out[s.first_routed[l] + rank] = dst;
      row_token[dst] = tok;
    }
    src2dst[i] = dst;
  }
}

// ---- the one-launch routing (T <= 64) ----------------------------------------

struct RouteSmallArgs {
  const uint16_t* x;
  const uint16_t* w;
  const float* bias;
  const int32_t* bounds;
  const bool* padding;
  float* partials;
  int* ws;
  int32_t* src2dst;
  float* gammas;
  int32_t* rows;
  int32_t* tiles;
  int32_t* row_token;
  float route_scale;
  int t, tpad, e, h, groups, n_tiles, row_tiles, topk, num_local, tile, max_ctas;
};

// The selection and placement the last router item runs (route_small_kernel
// and the decode megakernel). `lds` holds at least sizeof(SmallPlaceLds).
template <int THREADS>
__device__ __forceinline__ void route_small_finish(const RouteSmallArgs& a, void* lds) {
  constexpr int kWaves = THREADS / 32;
  SmallPlaceLds& s = *reinterpret_cast<SmallPlaceLds*>(lds);
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int lo = a.bounds[0], hi = a.bounds[1];
  for (int tok = wave; tok < a.t; tok += kWaves) {
    auto logits = [&](int ex) {
      float total = a.partials[(int64_t)tok * a.e + ex];
      for (int g = 1; g < a.groups; ++g)
        total = total + a.partials[((int64_t)g * a.tpad + tok) * a.e + ex];
      return total;
    };
    int ids[8];
    float wts[8];
    select_top8(logits, a.bias, a.e, a.route_scale, ids, wts);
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
      s.local_ids[tok * 8 + lane] = (!pad && id >= lo && id < hi) ? id - lo : -1;
      s.slot_w[tok * 8 + lane] = wt;
    }
  }
  strix::barrier();
  small_place<THREADS>(s, a.t, 8, a.num_local, a.tile, a.max_ctas, a.src2dst, a.gammas, a.rows,
                        a.tiles, a.row_token);
}

}  // namespace inkling
}  // namespace strix
