// SPDX-License-Identifier: GPL-3.0-only
// Inkling 2 hidden-stream short convolution (`short_conv` / `_sconv_kernel` in
// vllm/models/inkling2/amd/ops/sconv.py) over the paged sliding-window
// conv-state cache on gfx1151 (RDNA3.5, wave32).
//
// Cache layout: bf16 `[num_blocks, H, N, D]` where `stream_offset` (OFF) and
// `stream_width` (WS) select each stream's slice within D (`C = H * WS`).
// For each token t in [0, T) and channel c in [0, C):
//   - If slot[t] >= 0, stores x[t, c] into cache[slot/N, c/WS, slot%N, OFF + c%WS].
//   - Static causal conv (oldest tap first, fp32 FMA):
//       acc = sum_{k=0}^{W-1} fma(x_tap(t, lag=W-1-k), bf16_to_f32(w[c, k]), acc)
//     where x_tap is 0 if slot[t] < 0 or pos[t] - lag < 0, x[t - lag, c] if
//     t - lag >= query_start[t], else cache[bt[req, min((pos-lag)/N, max_blocks-1)],
//     c/WS, (pos-lag)%N, OFF + c%WS].
//   - Exact Triton `_sconv_kernel(..., enable_fp_fusion=False)` rounding order:
//       y = bf16((acc + cur) * scale)          // scale = (W + 1)^(-0.5)
//       if addend is None:   out = y
//       elif residual is None: out = bf16(fp32(addend) + fp32(y))
//       else:                out = bf16((fp32(residual) + fp32(addend)) + fp32(y))
//     Note `residual` may alias `out`, and padding tokens (`slot < 0`) skip the
//     cache write and tap sum (acc = 0) while still writing `out`.
//
// Architecture on gfx1151:
//   - Channel-fastest grid (`blockIdx.x` = channel tile, `blockIdx.y` = token
//     tile) spreads scattered cache writes across heads (8 KiB apart) and DRAM
//     channels; 8 bf16 channels per thread (`uint4`, 16-byte loads/stores).
//   - Decode (`T <= 8`): 1 token x 256 channels (1 wave) per block — exact 9
//     blocks at C = 2304 (0% lane waste, 9/36/72 CUs at T = 1/4/8), all tap /
//     input / addend / residual loads issued before any store.
//   - Verify (`9 <= T <= 64`, W = 4): 4 tokens x 256 channels per block,
//     preloading the 7-row x window in registers + scalar SKIP_IDLE_CACHE.
//   - Prefill (`T > 64`, W = 4): 16 tokens (4 rolling 4-token sub-chunks) x
//     768 channels (3 waves when C % 768 == 0 and T >= 512, else 512/256),
//     reusing x[t-3..t] in registers (1.19x vs 4x reads) and skipping all
//     paged cache reads whenever no token in the sub-chunk needs prior cache.
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <torch/all.h>

#include <climits>
#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kNV = 8;    // channels per thread (16-byte uint4 accesses)
constexpr int kMaxW = 8;  // maximum supported kernel width

struct ConvMeta {
  const int64_t* slot;    // [T] conv-cache slot (< 0: padding, no taps)
  const int64_t* pos;     // [T] absolute position
  const int32_t* seq;     // [T] request index
  const int32_t* qstart;  // [T] first row of token's request
  const int32_t* bt;      // [num_reqs, max_blocks] conv-cache physical blocks
  int64_t bt_stride;
  int max_blocks;
  int n_shift;  // log2(N), N = cache.size(2)
  uint16_t* cache;
  int64_t c_blk, c_n;
};

__device__ __forceinline__ uint4 ld16(const uint16_t* p) {
  return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ void st16(uint16_t* p, uint4 v) {
  *reinterpret_cast<uint4*>(p) = v;
}

__device__ __forceinline__ float rbf16(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xffff0000u);
}

__device__ __forceinline__ void bf16x8_to_f32(uint4 v, float (&f)[kNV]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = bf16_lo(w[i]);
    f[2 * i + 1] = bf16_hi(w[i]);
  }
}

__device__ __forceinline__ uint4 f32_to_bf16x8(const float (&f)[kNV]) {
  return make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                    pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
}

// Exact necessary & sufficient test for whether token t reads any tap from the
// paged cache: exists lag in [0, W-1] with slot >= 0, pos - lag >= 0, and
// t - lag < qstart  <=>  max(0, t - qstart + 1) <= min(W - 1, pos).
__device__ __forceinline__ bool tok_needs_cache(int t, int64_t slot,
                                                int64_t pos, int qs, int W) {
  if (slot < 0) return false;
  const int64_t lo = max(int64_t(0), int64_t(t) - int64_t(qs) + 1);
  const int64_t hi = min(int64_t(W - 1), pos);
  return lo <= hi;
}

// Load tap for a preloaded window value `winv` (intra-batch) or from cache.
__device__ __forceinline__ uint4 tap_from_win(const ConvMeta& m, int row,
                                              int qs, int64_t src, bool valid,
                                              int req, int64_t ccol,
                                              uint4 winv) {
  if (!valid || src < 0) return make_uint4(0, 0, 0, 0);
  if (row >= qs) return winv;
  const int64_t lblk = min(src >> m.n_shift, int64_t(m.max_blocks - 1));
  const int64_t blk = m.bt[int64_t(req) * m.bt_stride + lblk];
  const int64_t rem = src & ((int64_t(1) << m.n_shift) - 1);
  return ld16(m.cache + blk * m.c_blk + rem * m.c_n + ccol);
}

// Load tap directly (for decode kBT = 1 where no window array is preloaded).
__device__ __forceinline__ uint4 load_tap_direct(
    const ConvMeta& m, const uint16_t* __restrict__ x, int64_t sx, int c0,
    int64_t ccol, int t, int lag, int qs, int64_t pos, bool valid, int req,
    uint4 cur) {
  const int64_t src = pos - lag;
  if (!valid || src < 0) return make_uint4(0, 0, 0, 0);
  const int row = t - lag;
  if (row >= qs) {
    return lag == 0 ? cur : ld16(x + int64_t(row) * sx + c0);
  }
  const int64_t lblk = min(src >> m.n_shift, int64_t(m.max_blocks - 1));
  const int64_t blk = m.bt[int64_t(req) * m.bt_stride + lblk];
  const int64_t rem = src & ((int64_t(1) << m.n_shift) - 1);
  return ld16(m.cache + blk * m.c_blk + rem * m.c_n + ccol);
}

__device__ __forceinline__ void store_cache(const ConvMeta& m, int64_t slot,
                                            int64_t ccol, uint4 cur) {
  if (slot >= 0) {
    const int64_t blk = slot >> m.n_shift;
    const int64_t rem = slot & ((int64_t(1) << m.n_shift) - 1);
    st16(m.cache + blk * m.c_blk + rem * m.c_n + ccol, cur);
  }
}

// Load static weights [C, W] for channels [c0 .. c0 + 7] into wt[c][k].
// Matches Triton's `w.to(bf16).to(fp32)` for both bf16 and fp32 weights.
__device__ __forceinline__ void load_weights_w4(const void* __restrict__ weight,
                                                bool w_is_fp32, int c0,
                                                float (&wt)[kNV][4]) {
  if (w_is_fp32) {
    const float* wp = reinterpret_cast<const float*>(weight) + int64_t(c0) * 4;
#pragma unroll
    for (int c = 0; c < kNV; ++c) {
      const float4 q = *reinterpret_cast<const float4*>(wp + c * 4);
      wt[c][0] = rbf16(q.x);
      wt[c][1] = rbf16(q.y);
      wt[c][2] = rbf16(q.z);
      wt[c][3] = rbf16(q.w);
    }
  } else {
    const uint16_t* wp =
        reinterpret_cast<const uint16_t*>(weight) + int64_t(c0) * 4;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint4 q = ld16(wp + p * 8);
      wt[2 * p + 0][0] = bf16_lo(q.x);
      wt[2 * p + 0][1] = bf16_hi(q.x);
      wt[2 * p + 0][2] = bf16_lo(q.y);
      wt[2 * p + 0][3] = bf16_hi(q.y);
      wt[2 * p + 1][0] = bf16_lo(q.z);
      wt[2 * p + 1][1] = bf16_hi(q.z);
      wt[2 * p + 1][2] = bf16_lo(q.w);
      wt[2 * p + 1][3] = bf16_hi(q.w);
    }
  }
}

__device__ __forceinline__ void load_weights_gen(
    const void* __restrict__ weight, bool w_is_fp32, int c0, int W,
    float (&wt)[kNV][kMaxW]) {
  if (w_is_fp32) {
    const float* wp = reinterpret_cast<const float*>(weight) + int64_t(c0) * W;
    for (int c = 0; c < kNV; ++c) {
      for (int k = 0; k < W; ++k) wt[c][k] = rbf16(wp[c * W + k]);
    }
  } else {
    const uint16_t* wp =
        reinterpret_cast<const uint16_t*>(weight) + int64_t(c0) * W;
    for (int c = 0; c < kNV; ++c) {
      for (int k = 0; k < W; ++k)
        wt[c][k] = __uint_as_float(uint32_t(wp[c * W + k]) << 16);
    }
  }
}

// Finalize y = bf16((acc + cur) * scale) and optional residual update:
//   kMode == 0: out = y
//   kMode == 1: out = bf16(fp32(addend) + fp32(y))
//   kMode == 2: out = bf16((fp32(residual) + fp32(addend)) + fp32(y))
// Explicit __fadd_rn / __fmul_rn prevent -ffp-contract=fast from fusing across
// Triton's enable_fp_fusion=False boundaries.
template <int kMode>
__device__ __forceinline__ uint4 finish_token(const float (&acc)[kNV],
                                              uint4 cur, uint4 add_v,
                                              uint4 res_v, float scale) {
  float cf[kNV], af[kNV], rf[kNV], out_f[kNV];
  bf16x8_to_f32(cur, cf);
  if constexpr (kMode >= 1) bf16x8_to_f32(add_v, af);
  if constexpr (kMode == 2) bf16x8_to_f32(res_v, rf);
#pragma unroll
  for (int c = 0; c < kNV; ++c) {
    float y = rbf16(__fmul_rn(__fadd_rn(acc[c], cf[c]), scale));
    if constexpr (kMode == 1) {
      y = __fadd_rn(af[c], y);
    } else if constexpr (kMode == 2) {
      y = __fadd_rn(__fadd_rn(rf[c], af[c]), y);
    }
    out_f[c] = y;
  }
  return f32_to_bf16x8(out_f);
}

// ---- Decode kernel (kBT = 1, T <= 8): 1 wave (256 channels) per block -------
// Issues all tap, input, addend and residual loads before either store.
// `out` and `res` are intentionally non-__restrict__ because residual may alias out.
template <int kW, int kMode>
__global__ __launch_bounds__(32) void sconv_decode_kernel(
    uint16_t* out, const uint16_t* __restrict__ x, int64_t sx,
    const void* __restrict__ weight, bool w_is_fp32, ConvMeta m, int64_t c_h,
    const uint16_t* __restrict__ addend, const uint16_t* res, int T, int C,
    int W, int stream_offset, int stream_width, float scale) {
  const int c0 = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) * kNV;
  if (c0 >= C) return;
  const int t = int(blockIdx.y);
  if (t >= T) return;

  const int head = c0 / stream_width;
  const int within = c0 - head * stream_width;
  const int64_t ccol =
      int64_t(head) * c_h + int64_t(stream_offset) + int64_t(within);

  const int64_t slot = m.slot[t];
  const int64_t pos = m.pos[t];
  const int req = m.seq[t];
  const int qs = m.qstart[t];
  const bool valid = slot >= 0;

  const uint4 cur = ld16(x + int64_t(t) * sx + c0);
  const int64_t out_off = int64_t(t) * C + c0;
  uint4 add_v = make_uint4(0, 0, 0, 0);
  uint4 res_v = make_uint4(0, 0, 0, 0);
  if constexpr (kMode >= 1) add_v = ld16(addend + out_off);
  if constexpr (kMode == 2) res_v = ld16(res + out_off);

  float acc[kNV] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if constexpr (kW == 4) {
    float wt[kNV][4];
    load_weights_w4(weight, w_is_fp32, c0, wt);
    uint4 taps[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      taps[k] = load_tap_direct(m, x, sx, c0, ccol, t, 3 - k, qs, pos, valid,
                                req, cur);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float tv[kNV];
      bf16x8_to_f32(taps[k], tv);
#pragma unroll
      for (int c = 0; c < kNV; ++c) acc[c] = fmaf(tv[c], wt[c][k], acc[c]);
    }
  } else {
    float wt[kNV][kMaxW];
    load_weights_gen(weight, w_is_fp32, c0, W, wt);
    uint4 taps[kMaxW];
    for (int k = 0; k < W; ++k) {
      taps[k] = load_tap_direct(m, x, sx, c0, ccol, t, W - 1 - k, qs, pos,
                                valid, req, cur);
    }
    for (int k = 0; k < W; ++k) {
      float tv[kNV];
      bf16x8_to_f32(taps[k], tv);
#pragma unroll
      for (int c = 0; c < kNV; ++c) acc[c] = fmaf(tv[c], wt[c][k], acc[c]);
    }
  }

  const uint4 out_v = finish_token<kMode>(acc, cur, add_v, res_v, scale);
  store_cache(m, slot, ccol, cur);
  st16(out + out_off, out_v);
}

// ---- Specialized W = 4 verify / prefill kernel ------------------------------
// Processes kSubChunks rolling sub-chunks of 4 tokens (kBT = 4 or 16) per block
// with register reuse of x[t-3..t] and exact per-sub-chunk SKIP_IDLE_CACHE.
template <int kSubChunks, int kMode>
__global__ __launch_bounds__(96) void sconv_w4_run_kernel(
    uint16_t* out, const uint16_t* __restrict__ x, int64_t sx,
    const void* __restrict__ weight, bool w_is_fp32, ConvMeta m, int64_t c_h,
    const uint16_t* __restrict__ addend, const uint16_t* res, int T, int C,
    int stream_offset, int stream_width, float scale) {
  constexpr int kSub = 4;
  constexpr int kBT = kSub * kSubChunks;
  const int c0 = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) * kNV;
  if (c0 >= C) return;

  const int head = c0 / stream_width;
  const int within = c0 - head * stream_width;
  const int64_t ccol =
      int64_t(head) * c_h + int64_t(stream_offset) + int64_t(within);

  float wt[kNV][4];
  load_weights_w4(weight, w_is_fp32, c0, wt);

  const uint4 zero4 = make_uint4(0, 0, 0, 0);
  const int t0 = int(blockIdx.y) * kBT;

  // Preload the 3 prefix rows x[t0 - 3 .. t0 - 1] once for the entire run.
  uint4 win[3 + kSub];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int row = t0 - 3 + j;
    win[j] = (row >= 0 && row < T) ? ld16(x + int64_t(row) * sx + c0) : zero4;
  }

  for (int s = 0; s < kSubChunks; ++s) {
    const int base = t0 + s * kSub;
    if (base >= T) break;

    int64_t r_slot[kSub], r_pos[kSub];
    int r_req[kSub], r_qs[kSub];
    bool needs_cache = false;
#pragma unroll
    for (int i = 0; i < kSub; ++i) {
      const int t = base + i;
      if (t < T) {
        r_slot[i] = m.slot[t];
        r_pos[i] = m.pos[t];
        r_req[i] = m.seq[t];
        r_qs[i] = m.qstart[t];
        if (tok_needs_cache(t, r_slot[i], r_pos[i], r_qs[i], 4))
          needs_cache = true;
      } else {
        r_slot[i] = -1;
        r_pos[i] = 0;
        r_req[i] = 0;
        r_qs[i] = 0;
      }
    }

    // Burst-load x, addend, and residual for all 4 tokens before any store.
    uint4 add_v[kSub], res_v[kSub];
#pragma unroll
    for (int i = 0; i < kSub; ++i) {
      add_v[i] = zero4;
      res_v[i] = zero4;
      const int t = base + i;
      if (t < T) {
        win[3 + i] = ld16(x + int64_t(t) * sx + c0);
        const int64_t off = int64_t(t) * C + c0;
        if constexpr (kMode >= 1) add_v[i] = ld16(addend + off);
        if constexpr (kMode == 2) res_v[i] = ld16(res + off);
      } else {
        win[3 + i] = zero4;
      }
    }

    if (!needs_cache) {
      // Fast path: every valid non-negative tap is guaranteed intra-batch and
      // already resident in `win` — zero block_table or paged cache reads.
#pragma unroll
      for (int i = 0; i < kSub; ++i) {
        const int t = base + i;
        if (t >= T) break;
        const bool valid = r_slot[i] >= 0;
        const int64_t pos = r_pos[i];
        float acc[kNV] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int lag = 3 - k;
          const uint4 v = (valid && pos >= lag) ? win[i + k] : zero4;
          float tv[kNV];
          bf16x8_to_f32(v, tv);
#pragma unroll
          for (int c = 0; c < kNV; ++c) acc[c] = fmaf(tv[c], wt[c][k], acc[c]);
        }
        const uint4 out_v =
            finish_token<kMode>(acc, win[3 + i], add_v[i], res_v[i], scale);
        store_cache(m, r_slot[i], ccol, win[3 + i]);
        st16(out + int64_t(t) * C + c0, out_v);
      }
    } else {
#pragma unroll
      for (int i = 0; i < kSub; ++i) {
        const int t = base + i;
        if (t >= T) break;
        const bool valid = r_slot[i] >= 0;
        uint4 taps[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int lag = 3 - k;
          taps[k] = tap_from_win(m, t - lag, r_qs[i], r_pos[i] - lag, valid,
                                 r_req[i], ccol, win[i + k]);
        }
        float acc[kNV] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float tv[kNV];
          bf16x8_to_f32(taps[k], tv);
#pragma unroll
          for (int c = 0; c < kNV; ++c) acc[c] = fmaf(tv[c], wt[c][k], acc[c]);
        }
        const uint4 out_v =
            finish_token<kMode>(acc, win[3 + i], add_v[i], res_v[i], scale);
        store_cache(m, r_slot[i], ccol, win[3 + i]);
        st16(out + int64_t(t) * C + c0, out_v);
      }
    }

    if constexpr (kSubChunks > 1) {
      if (s + 1 < kSubChunks) {
        win[0] = win[4];
        win[1] = win[5];
        win[2] = win[6];
      }
    }
  }
}

// ---- General W in 1..8 run kernel (kBT = 8) ---------------------------------
template <int kMode>
__global__ __launch_bounds__(64) void sconv_gen_run_kernel(
    uint16_t* out, const uint16_t* __restrict__ x, int64_t sx,
    const void* __restrict__ weight, bool w_is_fp32, ConvMeta m, int64_t c_h,
    const uint16_t* __restrict__ addend, const uint16_t* res, int T, int C,
    int W, int stream_offset, int stream_width, float scale) {
  constexpr int kBT = 8;
  const int c0 = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) * kNV;
  if (c0 >= C) return;

  const int head = c0 / stream_width;
  const int within = c0 - head * stream_width;
  const int64_t ccol =
      int64_t(head) * c_h + int64_t(stream_offset) + int64_t(within);

  float wt[kNV][kMaxW];
  load_weights_gen(weight, w_is_fp32, c0, W, wt);

  const uint4 zero4 = make_uint4(0, 0, 0, 0);
  const int t0 = int(blockIdx.y) * kBT;

  uint4 win[kMaxW];
  for (int j = 0; j < W - 1; ++j) {
    const int row = t0 - (W - 1) + j;
    win[j] = (row >= 0 && row < T) ? ld16(x + int64_t(row) * sx + c0) : zero4;
  }

  for (int i = 0; i < kBT; ++i) {
    const int t = t0 + i;
    if (t >= T) break;

    const uint4 cur = ld16(x + int64_t(t) * sx + c0);
    win[W - 1] = cur;

    const int64_t slot = m.slot[t];
    const int64_t pos = m.pos[t];
    const int req = m.seq[t];
    const int qs = m.qstart[t];
    const bool valid = slot >= 0;

    const int64_t out_off = int64_t(t) * C + c0;
    uint4 add_v = zero4, res_v = zero4;
    if constexpr (kMode >= 1) add_v = ld16(addend + out_off);
    if constexpr (kMode == 2) res_v = ld16(res + out_off);

    const bool need_c = tok_needs_cache(t, slot, pos, qs, W);
    float acc[kNV] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (!need_c) {
      for (int k = 0; k < W; ++k) {
        const int lag = W - 1 - k;
        const uint4 v = (valid && pos >= lag) ? win[k] : zero4;
        float tv[kNV];
        bf16x8_to_f32(v, tv);
#pragma unroll
        for (int c = 0; c < kNV; ++c) acc[c] = fmaf(tv[c], wt[c][k], acc[c]);
      }
    } else {
      for (int k = 0; k < W; ++k) {
        const int lag = W - 1 - k;
        const uint4 v =
            tap_from_win(m, t - lag, qs, pos - lag, valid, req, ccol, win[k]);
        float tv[kNV];
        bf16x8_to_f32(v, tv);
#pragma unroll
        for (int c = 0; c < kNV; ++c) acc[c] = fmaf(tv[c], wt[c][k], acc[c]);
      }
    }

    const uint4 out_v = finish_token<kMode>(acc, cur, add_v, res_v, scale);
    store_cache(m, slot, ccol, cur);
    st16(out + out_off, out_v);

    for (int k = 0; k < W - 1; ++k) win[k] = win[k + 1];
  }
}

template <int kMode>
void launch_mode(uint16_t* out_p, const uint16_t* x_p, int64_t sx,
                 const void* w_p, bool w_is_fp32, const ConvMeta& m,
                 int64_t c_h, const uint16_t* add_p, const uint16_t* res_p,
                 int T, int C, int W, int stream_offset, int stream_width,
                 float scale, hipStream_t stream) {
  const int c_vecs = C / kNV;
  if (W == 4) {
    if (T <= 8) {
      constexpr int kThreads = 32;
      const dim3 grid((c_vecs + kThreads - 1) / kThreads, T);
      hipLaunchKernelGGL((sconv_decode_kernel<4, kMode>), grid, dim3(kThreads),
                         0, stream, out_p, x_p, sx, w_p, w_is_fp32, m, c_h,
                         add_p, res_p, T, C, 4, stream_offset, stream_width,
                         scale);
    } else if (T <= 64) {
      constexpr int kThreads = 32;
      constexpr int kBT = 4;
      const dim3 grid((c_vecs + kThreads - 1) / kThreads, (T + kBT - 1) / kBT);
      hipLaunchKernelGGL((sconv_w4_run_kernel<1, kMode>), grid, dim3(kThreads),
                         0, stream, out_p, x_p, sx, w_p, w_is_fp32, m, c_h,
                         add_p, res_p, T, C, stream_offset, stream_width,
                         scale);
    } else {
      constexpr int kBT = 16;
      // 96 threads (3 waves = 768 channels) divides C = 2304 and 4608 cleanly
      // with 0% lane waste while filling all 40 CUs for T >= 512.
      const int threads = (T >= 512 && c_vecs % 96 == 0) ? 96
                          : (T >= 256 && c_vecs >= 64)   ? 64
                                                         : 32;
      const dim3 grid((c_vecs + threads - 1) / threads, (T + kBT - 1) / kBT);
      hipLaunchKernelGGL((sconv_w4_run_kernel<4, kMode>), grid, dim3(threads),
                         0, stream, out_p, x_p, sx, w_p, w_is_fp32, m, c_h,
                         add_p, res_p, T, C, stream_offset, stream_width,
                         scale);
    }
  } else {
    if (T <= 8) {
      constexpr int kThreads = 32;
      const dim3 grid((c_vecs + kThreads - 1) / kThreads, T);
      hipLaunchKernelGGL((sconv_decode_kernel<0, kMode>), grid, dim3(kThreads),
                         0, stream, out_p, x_p, sx, w_p, w_is_fp32, m, c_h,
                         add_p, res_p, T, C, W, stream_offset, stream_width,
                         scale);
    } else {
      constexpr int kBT = 8;
      const int threads = (T >= 256 && c_vecs >= 64) ? 64 : 32;
      const dim3 grid((c_vecs + threads - 1) / threads, (T + kBT - 1) / kBT);
      hipLaunchKernelGGL((sconv_gen_run_kernel<kMode>), grid, dim3(threads), 0,
                         stream, out_p, x_p, sx, w_p, w_is_fp32, m, c_h, add_p,
                         res_p, T, C, W, stream_offset, stream_width, scale);
    }
  }
}

}  // namespace

void inkling2_sconv_bf16(torch::Tensor& out, const torch::Tensor& x,
                         const torch::Tensor& weight, torch::Tensor& cache,
                         const torch::Tensor& positions,
                         const torch::Tensor& block_table,
                         const torch::Tensor& seq_idx,
                         const torch::Tensor& slot_mapping,
                         const torch::Tensor& query_start,
                         int64_t stream_offset, int64_t stream_width,
                         double scale,
                         const std::optional<torch::Tensor>& addend,
                         const std::optional<torch::Tensor>& residual) {
  TORCH_CHECK(x.is_cuda(), "inkling2_sconv_bf16: x must be on GPU");
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16 &&
                  x.stride(1) == 1,
              "inkling2_sconv_bf16: x must be bf16 [T, C] with stride(1)==1");
  const int64_t T = x.size(0);
  const int64_t C = x.size(1);
  TORCH_CHECK(C >= kNV && C % kNV == 0,
              "inkling2_sconv_bf16: C must be a positive multiple of 8");
  TORCH_CHECK(T <= 1 || x.stride(0) % kNV == 0,
              "inkling2_sconv_bf16: x.stride(0) must be a multiple of 8");

  TORCH_CHECK(weight.device() == x.device() && weight.dim() == 2 &&
                  weight.is_contiguous() && weight.size(0) == C &&
                  weight.size(1) >= 1 && weight.size(1) <= kMaxW &&
                  (weight.scalar_type() == at::kBFloat16 ||
                   weight.scalar_type() == at::kFloat),
              "inkling2_sconv_bf16: weight must be contiguous bf16/fp32 "
              "[C, W] with W in 1..",
              kMaxW);
  const int W = static_cast<int>(weight.size(1));
  const bool w_is_fp32 = weight.scalar_type() == at::kFloat;
  if (W == 4) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
                "inkling2_sconv_bf16: W=4 weight must be 16-byte aligned");
  }

  TORCH_CHECK(cache.device() == x.device() && cache.dim() == 4 &&
                  cache.scalar_type() == at::kBFloat16 &&
                  cache.stride(3) == 1 && cache.stride(0) % kNV == 0 &&
                  cache.stride(1) % kNV == 0 && cache.stride(2) % kNV == 0,
              "inkling2_sconv_bf16: cache must be bf16 [blocks, H, N, D] with "
              "16-byte aligned rows");
  const int64_t H = cache.size(1);
  const int64_t N = cache.size(2);
  const int64_t D = cache.size(3);
  TORCH_CHECK(N > 0 && (N & (N - 1)) == 0,
              "inkling2_sconv_bf16: conv-cache block size N must be a power of 2");
  TORCH_CHECK(stream_width >= kNV && stream_width % kNV == 0 &&
                  stream_offset >= 0 && stream_offset % kNV == 0 &&
                  stream_offset + stream_width <= D && H * stream_width == C,
              "inkling2_sconv_bf16: stream_offset/stream_width must be "
              "multiples of 8 within D with H * stream_width == C");

  TORCH_CHECK(out.device() == x.device() && out.dim() == 2 &&
                  out.scalar_type() == at::kBFloat16 && out.size(0) == T &&
                  out.size(1) == C && out.is_contiguous(),
              "inkling2_sconv_bf16: out must be contiguous bf16 [T, C]");

  if (residual.has_value()) {
    TORCH_CHECK(addend.has_value(),
                "inkling2_sconv_bf16: residual requires addend");
  }
  const uint16_t* add_p = nullptr;
  if (addend.has_value()) {
    const auto& a = *addend;
    TORCH_CHECK(a.device() == x.device() && a.dim() == 2 &&
                    a.scalar_type() == at::kBFloat16 && a.size(0) == T &&
                    a.size(1) == C && a.is_contiguous(),
                "inkling2_sconv_bf16: addend must be contiguous bf16 [T, C]");
    if (T > 0) {
      TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0,
                  "inkling2_sconv_bf16: addend must be 16-byte aligned");
      add_p = reinterpret_cast<const uint16_t*>(a.data_ptr());
    }
  }
  const uint16_t* res_p = nullptr;
  if (residual.has_value()) {
    const auto& r = *residual;
    TORCH_CHECK(r.device() == x.device() && r.dim() == 2 &&
                    r.scalar_type() == at::kBFloat16 && r.size(0) == T &&
                    r.size(1) == C && r.is_contiguous(),
                "inkling2_sconv_bf16: residual must be contiguous bf16 [T, C]");
    if (T > 0) {
      TORCH_CHECK(reinterpret_cast<uintptr_t>(r.data_ptr()) % 16 == 0,
                  "inkling2_sconv_bf16: residual must be 16-byte aligned");
      res_p = reinterpret_cast<const uint16_t*>(r.data_ptr());
    }
  }

  TORCH_CHECK(positions.device() == x.device() && positions.dim() == 1 &&
                  positions.is_contiguous() &&
                  positions.scalar_type() == at::kLong && positions.size(0) >= T,
              "inkling2_sconv_bf16: positions must be contiguous int64 [>= T]");
  TORCH_CHECK(slot_mapping.device() == x.device() && slot_mapping.dim() == 1 &&
                  slot_mapping.is_contiguous() &&
                  slot_mapping.scalar_type() == at::kLong &&
                  slot_mapping.size(0) >= T,
              "inkling2_sconv_bf16: slot_mapping must be contiguous int64 [>= T]");
  TORCH_CHECK(seq_idx.device() == x.device() && seq_idx.dim() == 1 &&
                  seq_idx.is_contiguous() &&
                  seq_idx.scalar_type() == at::kInt && seq_idx.size(0) >= T,
              "inkling2_sconv_bf16: seq_idx must be contiguous int32 [>= T]");
  TORCH_CHECK(query_start.device() == x.device() && query_start.dim() == 1 &&
                  query_start.is_contiguous() &&
                  query_start.scalar_type() == at::kInt &&
                  query_start.size(0) >= T,
              "inkling2_sconv_bf16: query_start must be contiguous int32 [>= T]");
  TORCH_CHECK(block_table.device() == x.device() && block_table.dim() == 2 &&
                  block_table.stride(1) == 1 &&
                  block_table.scalar_type() == at::kInt,
              "inkling2_sconv_bf16: block_table must be int32 [reqs, max_blocks] "
              "with stride(1)==1");

  if (T == 0) return;

  TORCH_CHECK(block_table.size(1) >= 1,
              "inkling2_sconv_bf16: block_table must have max_blocks >= 1");
  TORCH_CHECK(T <= INT_MAX && C <= INT_MAX,
              "inkling2_sconv_bf16: T or C exceeds int32 range");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 &&
                  (cache.numel() == 0 ||
                   reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0),
              "inkling2_sconv_bf16: x, out, and cache must be 16-byte aligned");

  ConvMeta m;
  m.slot = slot_mapping.data_ptr<int64_t>();
  m.pos = positions.data_ptr<int64_t>();
  m.seq = seq_idx.data_ptr<int32_t>();
  m.qstart = query_start.data_ptr<int32_t>();
  m.bt = block_table.data_ptr<int32_t>();
  m.bt_stride = block_table.stride(0);
  m.max_blocks = static_cast<int>(block_table.size(1));
  m.n_shift = __builtin_ctzll(static_cast<uint64_t>(N));
  m.cache = reinterpret_cast<uint16_t*>(cache.data_ptr());
  m.c_blk = cache.stride(0);
  m.c_n = cache.stride(2);

  const c10::DeviceGuard device_guard(x.device());
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  auto* out_p = reinterpret_cast<uint16_t*>(out.data_ptr());
  const auto* x_p = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const void* w_p = weight.data_ptr();
  const int64_t sx = x.stride(0);
  const int64_t c_h = cache.stride(1);
  const int T_i = static_cast<int>(T);
  const int C_i = static_cast<int>(C);
  const int off_i = static_cast<int>(stream_offset);
  const int ws_i = static_cast<int>(stream_width);
  const float scale_f = static_cast<float>(scale);

  const int mode = !addend.has_value() ? 0 : (!residual.has_value() ? 1 : 2);
  if (mode == 0) {
    launch_mode<0>(out_p, x_p, sx, w_p, w_is_fp32, m, c_h, add_p, res_p, T_i,
                   C_i, W, off_i, ws_i, scale_f, stream);
  } else if (mode == 1) {
    launch_mode<1>(out_p, x_p, sx, w_p, w_is_fp32, m, c_h, add_p, res_p, T_i,
                   C_i, W, off_i, ws_i, scale_f, stream);
  } else {
    launch_mode<2>(out_p, x_p, sx, w_p, w_is_fp32, m, c_h, add_p, res_p, T_i,
                   C_i, W, off_i, ws_i, scale_f, stream);
  }
}

}  // namespace strix
