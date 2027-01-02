// SPDX-License-Identifier: GPL-3.0-only
// LFM2 ShortConv (gated short causal conv), the whole stage between in_proj
// and out_proj in one launch, for decode, speculative verify, prefill and
// mixed batches:
//
//   bx[t]   = bf16(B[t] * x[t])
//   conv[t] = bf16(bias + sum_j trunc_bf16(w[j] * bx[t - (W - 1) + j]))   (fp32 sum, j ascending)
//   y[t]    = bf16(C[t] * conv[t])
//
// with the conv-state update of every sequence. The roundings are those of
// vLLM's path (ShortConv.forward_cuda): the torch products B * x and C * conv
// round to nearest even, and the Triton conv kernels multiply two bf16 values
// into a bf16 product before adding it to their fp32 accumulator. Triton
// lowers that bf16 multiply on gfx11 to v_dot2_bf16_bf16 (a, 0) . (b, 0) + 0,
// which rounds toward zero, so each tap product here is truncated to bf16.
//
// B, C and x are the three [T, dim] column blocks of in_proj's output row
// (BCx [T, 3 dim]); y is [T, dim]. Rows [0, nd) are decode rows, rows
// [nd, T) prefill rows (vLLM puts decodes first).
//
// Conv state: [lines, dim, S] view (vLLM's default SD layout stores
// [lines, S, dim], so the view has unit feature stride and loads 16 bytes at
// a time; any other strides take a scalar path). S >= W - 1; position W - 2
// holds the newest input.
//
// Decode sequence s (one block per sequence and feature block), as
// causal_conv1d_update: window = state[off .. off + W - 2] with off =
// num_accepted[s] - 1 for speculative batches (0 otherwise); the state then
// holds the last W - 2 + qlen entries of (window, bx[q0 .. q1)) at positions
// 0 .. W - 3 + qlen (qlen = 1 without speculation: the plain shift).
//
// Prefill sequence n, as causal_conv1d_fn: window = state[0 .. W - 2] when
// has_initial_state[n], zeros otherwise; the state then holds the last W - 1
// entries of (window, bx[s .. e)). Token blocks are cut so that none starts
// within the first W - 1 tokens of a sequence but at its first token: only the
// block holding a sequence's first token reads its old state, and it writes
// the new one right after reading, so one launch needs no second pass.
//
// Cache lines -1 (pad) and 0 (null block) have no state: the window is zeros
// and nothing is written (vLLM skips such rows; their output is unused).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kThreads = 64;
constexpr int kVec = 8;
constexpr int kFeatPerBlock = kThreads * kVec;
constexpr int kUnroll = 4;
constexpr int kPadSlot = -1, kNullBlock = 0;

__device__ __forceinline__ float rbf16(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xffff0000u);
}
// fp32 -> bf16 toward zero: v_dot2_bf16_bf16's rounding (exact bf16 x bf16
// products fit fp32, so this is that instruction's result).
__device__ __forceinline__ float tbf16(float x) {
  return __uint_as_float(__float_as_uint(x) & 0xffff0000u);
}
__device__ __forceinline__ void unpack8(uint4 v, float* f) {
  const uint32_t p[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) f[2 * i] = bf16_lo(p[i]), f[2 * i + 1] = bf16_hi(p[i]);
}
// The values are bf16-exact already, so this keeps their bits.
__device__ __forceinline__ uint4 pack8(const float* f) {
  return make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                    pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
}
__device__ __forceinline__ uint4 ld16(const uint16_t* p) {
  return *reinterpret_cast<const uint4*>(p);
}
__device__ __forceinline__ void mul8(uint4 a, uint4 b, float* f) {
  float fa[8], fb[8];
  unpack8(a, fa), unpack8(b, fb);
#pragma unroll
  for (int i = 0; i < 8; ++i) f[i] = rbf16(fa[i] * fb[i]);
}

struct Params {
  uint16_t* y;
  int64_t ldy;
  const uint16_t* bcx;  // B at column 0, C at dim, x at 2 dim
  int64_t ldx;
  const uint16_t* w;     // [dim, W] contiguous
  const uint16_t* bias;  // [dim] or null
  int dim, nfb;
  // state
  uint16_t* st;
  int64_t s_line, s_dim, s_pos;
  int npos;
  bool st_vec;
  // decode part
  int nd_tok, nd_units;
  const int32_t* idx_d;
  int64_t idx_d_stride;
  const int32_t* qsl_d;    // null: sequence s is row s
  const int32_t* nacc_d;   // null: not speculative
  // prefill part
  int np_tok, np_seq, tpb;
  const int32_t* qsl_p;  // relative to row nd
  const int32_t* idx_p;
  int64_t idx_p_stride;
  const bool* init_p;
};

struct Lane {
  Params p;
  int f0;

  __device__ void bx(int row, float* f) const {
    const uint16_t* r = p.bcx + int64_t(row) * p.ldx + f0;
    mul8(ld16(r), ld16(r + 2 * p.dim), f);
  }
  __device__ void load_state(int line, int pos, float* f) const {
    const uint16_t* q = p.st + int64_t(line) * p.s_line + int64_t(pos) * p.s_pos;
    if (p.st_vec) {
      unpack8(ld16(q + f0), f);
    } else {
#pragma unroll
      for (int i = 0; i < kVec; ++i)
        f[i] = __uint_as_float(uint32_t(q[(f0 + i) * p.s_dim]) << 16);
    }
  }
  __device__ void store_state(int line, int pos, const float* f) const {
    if (pos >= p.npos) return;
    uint16_t* q = p.st + int64_t(line) * p.s_line + int64_t(pos) * p.s_pos;
    if (p.st_vec) {
      *reinterpret_cast<uint4*>(q + f0) = pack8(f);
    } else {
#pragma unroll
      for (int i = 0; i < kVec; ++i)
        q[(f0 + i) * p.s_dim] = static_cast<uint16_t>(__float_as_uint(f[i]) >> 16);
    }
  }
  __device__ void store_y(int row, const float* f) const {
    *reinterpret_cast<uint4*>(p.y + int64_t(row) * p.ldy + f0) = pack8(f);
  }
};

template <int W>
struct Conv {
  float w[W][kVec], b[kVec];
  float h[W - 1][kVec];  // the W - 1 inputs before the current token, oldest first

  __device__ void load_weights(const Params& p, int f0) {
    // 8 features x W taps are 16 W contiguous bytes.
    uint4 raw[W];
#pragma unroll
    for (int k = 0; k < W; ++k) raw[k] = ld16(p.w + int64_t(f0) * W + 8 * k);
    float f[8 * W];
#pragma unroll
    for (int k = 0; k < W; ++k) unpack8(raw[k], f + 8 * k);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
#pragma unroll
      for (int j = 0; j < W; ++j) w[j][i] = f[i * W + j];
      b[i] = p.bias != nullptr ? __uint_as_float(uint32_t(p.bias[f0 + i]) << 16) : 0.f;
    }
  }
  __device__ void zero_window() {
#pragma unroll
    for (int j = 0; j < W - 1; ++j)
#pragma unroll
      for (int i = 0; i < kVec; ++i) h[j][i] = 0.f;
  }
  // y = C * conv for one token with input bx; shifts bx into the window.
  __device__ void step(const float* xv, uint4 craw, float* y) {
    float c[kVec];
    unpack8(craw, c);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      float acc = b[i];
#pragma unroll
      for (int j = 0; j < W - 1; ++j) acc += tbf16(w[j][i] * h[j][i]);
      acc += tbf16(w[W - 1][i] * xv[i]);
      y[i] = rbf16(c[i] * rbf16(acc));
#pragma unroll
      for (int j = 0; j < W - 2; ++j) h[j][i] = h[j + 1][i];
      h[W - 2][i] = xv[i];
    }
  }
};

// Sequence owning token t (t < cu[nseq]): the largest n with cu[n] <= t.
__device__ __forceinline__ int seq_of(const int32_t* cu, int nseq, int t) {
  int lo = 0, hi = nseq - 1;
  for (int it = 0; it < 32 && lo < hi; ++it) {
    const int mid = (lo + hi + 1) / 2;
    if (cu[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// Block boundary t moved out of (s, s + W - 1) of its sequence, so that only
// a sequence's first block needs its initial state.
template <int W>
__device__ __forceinline__ int cut(const int32_t* cu, int nseq, int t) {
  if (t >= cu[nseq]) return t;
  const int n = seq_of(cu, nseq, t), s = cu[n];
  return t > s && t < s + (W - 1) ? min(s + (W - 1), cu[n + 1]) : t;
}

__device__ __forceinline__ bool has_line(int ci) { return ci != kPadSlot && ci != kNullBlock; }

template <int W>
__device__ void decode_seq(const Params& p, const Lane& ln, Conv<W>& cv, int s) {
  if (s == p.nd_units - 1) {
    // Decode rows past the last sequence (CUDA-graph padding of a verify
    // batch): zeros rather than whatever the allocator left there.
    const int covered =
        p.qsl_d != nullptr ? min(max(0, p.qsl_d[p.nd_units]), p.nd_tok) : p.nd_units;
    const float zero[kVec] = {};
    for (int t = covered; t < p.nd_tok; ++t) ln.store_y(t, zero);
  }
  int q0 = s, q1 = s + 1;
  if (p.qsl_d != nullptr) q0 = p.qsl_d[s], q1 = p.qsl_d[s + 1];
  q1 = min(q1, p.nd_tok);
  if (q0 < 0 || q0 >= p.nd_tok || q1 <= q0) return;
  const int ci = p.idx_d[s * p.idx_d_stride];
  const bool line = has_line(ci);
  int off = 0;
  if (p.nacc_d != nullptr) off = max(0, min(p.nacc_d[s] - 1, p.npos - (W - 1)));
  if (line) {
#pragma unroll
    for (int j = 0; j < W - 1; ++j) ln.load_state(ci, off + j, cv.h[j]);
    // Positions 0 .. W - 3 take the window's newer entries (all read above).
#pragma unroll
    for (int j = 0; j < W - 2; ++j) ln.store_state(ci, j, cv.h[j + 1]);
  } else {
    cv.zero_window();
  }
  for (int t = q0; t < q1; ++t) {
    float xv[kVec], y[kVec];
    const uint16_t* r = p.bcx + int64_t(t) * p.ldx + ln.f0;
    const uint4 craw = ld16(r + p.dim);
    mul8(ld16(r), ld16(r + 2 * p.dim), xv);
    if (line) ln.store_state(ci, W - 2 + (t - q0), xv);
    cv.step(xv, craw, y);
    ln.store_y(t, y);
  }
}

template <int W>
__device__ void prefill_block(const Params& p, const Lane& ln, Conv<W>& cv, int u) {
  const int32_t* cu = p.qsl_p;
  const int nseq = p.np_seq, ntok = p.np_tok, base = p.nd_tok;
  const int a = u * p.tpb, z = min(ntok, a + p.tpb);
  const int t_begin = cut<W>(cu, nseq, a);
  const int t_end = z == ntok ? ntok : cut<W>(cu, nseq, z);
  if (t_begin >= t_end) return;
  const int cu_end = cu[nseq];

  int n = -1, seq_end = 0;
  // Window for token t of sequence n; at the sequence's first token, the old
  // state is read and the new state written.
  auto enter = [&](int t) {
    n = seq_of(cu, nseq, t);
    const int s = cu[n];
    seq_end = cu[n + 1];
    const int ci = p.idx_p[n * p.idx_p_stride];
    const bool line = has_line(ci);
    const bool init = line && p.init_p != nullptr && p.init_p[n];
#pragma unroll
    for (int j = 0; j < W - 1; ++j) {
      const int tt = t - (W - 1) + j;
      if (tt >= s) {
        ln.bx(base + tt, cv.h[j]);
      } else if (init) {
        ln.load_state(ci, (W - 1) + (tt - s), cv.h[j]);
      } else {
#pragma unroll
        for (int i = 0; i < kVec; ++i) cv.h[j][i] = 0.f;
      }
    }
    if (t == s && line) {
      const int len = seq_end - s;
#pragma unroll
      for (int q = 0; q < W - 1; ++q) {
        const int r = len - (W - 1) + q;
        float v[kVec];
        if (r >= 0) {
          ln.bx(base + s + r, v);
        } else {
          // window entry (W - 1) + r, selected without a dynamic register index
#pragma unroll
          for (int i = 0; i < kVec; ++i) v[i] = cv.h[0][i];
#pragma unroll
          for (int j = 1; j < W - 1; ++j)
            if (j == (W - 1) + r)
#pragma unroll
              for (int i = 0; i < kVec; ++i) v[i] = cv.h[j][i];
        }
        ln.store_state(ci, q, v);
      }
    }
  };

  for (int t0 = t_begin; t0 < t_end; t0 += kUnroll) {
    uint4 braw[kUnroll], xraw[kUnroll], craw[kUnroll];
#pragma unroll
    for (int k = 0; k < kUnroll; ++k) {
      const int t = min(t0 + k, t_end - 1);
      const uint16_t* r = p.bcx + int64_t(base + t) * p.ldx + ln.f0;
      braw[k] = ld16(r), craw[k] = ld16(r + p.dim), xraw[k] = ld16(r + 2 * p.dim);
    }
#pragma unroll
    for (int k = 0; k < kUnroll; ++k) {
      const int t = t0 + k;
      if (t >= t_end) break;
      float y[kVec];
      if (t >= cu_end) {  // rows past the last sequence: not read by vLLM
#pragma unroll
        for (int i = 0; i < kVec; ++i) y[i] = 0.f;
      } else {
        if (n < 0 || t >= seq_end) enter(t);
        float xv[kVec];
        mul8(braw[k], xraw[k], xv);
        cv.step(xv, craw[k], y);
      }
      ln.store_y(base + t, y);
    }
  }
}

template <int W>
__global__ __launch_bounds__(kThreads) void short_conv_kernel(Params p) {
  const int fb = blockIdx.x % p.nfb, unit = blockIdx.x / p.nfb;
  const int f0 = (fb * kThreads + threadIdx.x) * kVec;
  if (f0 >= p.dim) return;
  const Lane ln{p, f0};
  Conv<W> cv;
  cv.load_weights(p, f0);
  if (unit < p.nd_units) decode_seq<W>(p, ln, cv, unit);
  else prefill_block<W>(p, ln, cv, unit - p.nd_units);
}

int auto_tok_per_block(int64_t ntok, int nfb) {
  // About 1,024 blocks of 2 waves: 8 tokens at 2k rows, 32 at 8k.
  int64_t t = ntok * nfb / 1024;
  int tpb = 8;
  while (tpb < 32 && tpb < t) tpb *= 2;
  return tpb;
}

const int32_t* opt_i32(const std::optional<torch::Tensor>& t, const char* what) {
  if (!t) return nullptr;
  TORCH_CHECK(t->scalar_type() == at::kInt, what, " must be int32");
  return t->data_ptr<int32_t>();
}

}  // namespace

// y: [T, dim] bf16 (unit feature stride, rows 16-byte aligned); bcx: [T, 3 dim]
// bf16, in_proj's output (B | C | x), same alignment; weight: [dim, W]
// contiguous bf16, W in {2, 3, 4}; bias: [dim] bf16 or none; conv_states:
// [lines, dim, S] bf16, S >= W - 1, any strides, updated in place.
// Decode rows [0, num_decode_tokens): idx_d [n, ...] int32 (first column used),
// qsl_d [n + 1] int32 and num_accepted [n] int32 for speculative batches (both
// or neither). Prefill rows [num_decode_tokens, T): qsl_p [m + 1] int32
// (relative to the first prefill row), idx_p [m] int32 (any stride),
// has_init_p [m] bool or none. tok_per_block 0 = automatic.
void short_conv_bf16(torch::Tensor& y, const torch::Tensor& bcx,
                     const torch::Tensor& weight,
                     const std::optional<torch::Tensor>& bias,
                     torch::Tensor& conv_states, int64_t num_decode_tokens,
                     const std::optional<torch::Tensor>& idx_d,
                     const std::optional<torch::Tensor>& qsl_d,
                     const std::optional<torch::Tensor>& num_accepted,
                     const std::optional<torch::Tensor>& qsl_p,
                     const std::optional<torch::Tensor>& idx_p,
                     const std::optional<torch::Tensor>& has_init_p,
                     int64_t tok_per_block) {
  TORCH_CHECK(weight.scalar_type() == at::kBFloat16 && weight.is_contiguous() &&
                  weight.dim() == 2 && weight.size(1) >= 2 && weight.size(1) <= 4 &&
                  reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
              "weight must be contiguous 16-byte aligned bf16 [dim, W], W in 2..4");
  const int64_t dim = weight.size(0), width = weight.size(1);
  const int64_t ntok = bcx.size(0);
  TORCH_CHECK(dim % 8 == 0, "dim must be a multiple of 8");
  for (const torch::Tensor* t : {&bcx, static_cast<const torch::Tensor*>(&y)})
    TORCH_CHECK(t->dim() == 2 && t->scalar_type() == at::kBFloat16 &&
                    t->stride(1) == 1 && t->stride(0) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                "y / bcx must be 16-byte aligned bf16 rows");
  TORCH_CHECK(bcx.size(1) == 3 * dim && y.size(0) == ntok && y.size(1) == dim,
              "bcx must be [T, 3 dim] and y [T, dim]");
  TORCH_CHECK(conv_states.scalar_type() == at::kBFloat16 && conv_states.dim() == 3 &&
                  conv_states.size(1) == dim && conv_states.size(2) >= width - 1,
              "conv_states must be bf16 [lines, dim, >= W - 1]");
  if (bias)
    TORCH_CHECK(bias->scalar_type() == at::kBFloat16 && bias->is_contiguous() &&
                    bias->numel() == dim,
                "bias must be contiguous bf16 [dim]");
  TORCH_CHECK(num_decode_tokens >= 0 && num_decode_tokens <= ntok,
              "num_decode_tokens out of range");
  TORCH_CHECK(qsl_d.has_value() == num_accepted.has_value(),
              "qsl_d and num_accepted go together");

  Params p{};
  p.y = reinterpret_cast<uint16_t*>(y.data_ptr());
  p.ldy = y.stride(0);
  p.bcx = reinterpret_cast<const uint16_t*>(bcx.data_ptr());
  p.ldx = bcx.stride(0);
  p.w = reinterpret_cast<const uint16_t*>(weight.data_ptr());
  p.bias = bias ? reinterpret_cast<const uint16_t*>(bias->data_ptr()) : nullptr;
  p.dim = static_cast<int>(dim);
  p.nfb = static_cast<int>((dim + kFeatPerBlock - 1) / kFeatPerBlock);
  p.st = reinterpret_cast<uint16_t*>(conv_states.data_ptr());
  p.s_line = conv_states.stride(0);
  p.s_dim = conv_states.stride(1);
  p.s_pos = conv_states.stride(2);
  p.npos = static_cast<int>(conv_states.size(2));
  p.st_vec = p.s_dim == 1 && p.s_pos % 8 == 0 && p.s_line % 8 == 0 &&
             reinterpret_cast<uintptr_t>(p.st) % 16 == 0;

  p.nd_tok = static_cast<int>(num_decode_tokens);
  if (num_decode_tokens > 0) {
    TORCH_CHECK(idx_d.has_value() && idx_d->dim() >= 1, "decode rows need idx_d");
    p.idx_d = opt_i32(idx_d, "idx_d");
    p.idx_d_stride = idx_d->stride(0);
    int64_t units = idx_d->size(0);
    if (qsl_d) {
      TORCH_CHECK(qsl_d->is_contiguous() && num_accepted->is_contiguous(),
                  "qsl_d / num_accepted must be contiguous");
      p.qsl_d = opt_i32(qsl_d, "qsl_d");
      p.nacc_d = opt_i32(num_accepted, "num_accepted");
      units = std::min<int64_t>({units, qsl_d->numel() - 1, num_accepted->numel()});
    } else {
      units = std::min<int64_t>(units, num_decode_tokens);
    }
    p.nd_units = static_cast<int>(std::max<int64_t>(units, 0));
  }
  p.np_tok = static_cast<int>(ntok - num_decode_tokens);
  if (p.np_tok > 0) {
    TORCH_CHECK(qsl_p.has_value() && idx_p.has_value() && qsl_p->is_contiguous() &&
                    qsl_p->numel() >= 2 && idx_p->dim() == 1,
                "prefill rows need qsl_p [m + 1] and idx_p [m]");
    p.qsl_p = opt_i32(qsl_p, "qsl_p");
    p.np_seq = static_cast<int>(qsl_p->numel() - 1);
    TORCH_CHECK(idx_p->numel() >= p.np_seq, "idx_p shorter than qsl_p");
    p.idx_p = opt_i32(idx_p, "idx_p");
    p.idx_p_stride = idx_p->stride(0);
    if (has_init_p) {
      TORCH_CHECK(has_init_p->scalar_type() == at::kBool && has_init_p->is_contiguous() &&
                      has_init_p->numel() >= p.np_seq,
                  "has_init_p must be contiguous bool [m]");
      p.init_p = has_init_p->data_ptr<bool>();
    }
    p.tpb = tok_per_block > 0 ? static_cast<int>(tok_per_block)
                              : auto_tok_per_block(p.np_tok, p.nfb);
  }
  const int64_t ntb = p.np_tok > 0 ? (p.np_tok + p.tpb - 1) / p.tpb : 0;
  const int64_t blocks = (p.nd_units + ntb) * p.nfb;
  if (blocks == 0) return;
  TORCH_CHECK(blocks < (int64_t(1) << 31), "grid too large");
  auto stream = at::hip::getCurrentHIPStream();
  auto kernel = width == 2 ? short_conv_kernel<2>
                : width == 3 ? short_conv_kernel<3>
                             : short_conv_kernel<4>;
  kernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(p);
}

}  // namespace strix
