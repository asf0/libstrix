// SPDX-License-Identifier: GPL-3.0-only
// Cascade Mamba2 causal intra-chunk scan.  This is the pointer-path Triton
// algorithm specialized to Cascade's BF16 x/C/out, FP32 cb/states/dt/dA,
// dstate <= 128, chunk_size <= 128, no z gate, and causal scan.  Both GEMMs
// use gfx1151 WMMA with FP32 accumulation and explicit strided loads.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cstdint>
#include <optional>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kBM = 64, kBN = 64, kBK = 32, kPitch = kBK + 8;
constexpr int kThreads = 128, kMaxChunk = 128, kMaxDState = 128;

struct Float8 {
  float v[8];
};

struct ScanParams {
  const float* cb;
  const uint16_t* x;
  const float* dt;
  const float* dA;
  const int32_t* seq_idx;
  const uint16_t* C;
  const float* states;
  const void* D;
  const float* init;
  const int32_t* cu;
  uint16_t* out;
  int64_t cb_chunk, cb_group, cb_m, cb_k;
  int64_t x_seq, x_head, x_hdim;
  int64_t c_seq, c_group, c_dstate;
  int64_t dt_head, dt_chunk, dt_c;
  int64_t dA_head, dA_chunk, dA_c;
  int64_t states_chunk, states_head, states_hdim, states_dstate;
  int64_t init_batch, init_head, init_hdim, init_dstate;
  int64_t D_head, D_hdim;
  int64_t out_seq, out_head, out_hdim;
  int hdim, dstate, nheads, ngroups, chunk_size;
  bool has_d, d_has_hdim, d_bf16, has_init;
};

__device__ __forceinline__ uint32_t pack2(uint16_t lo, uint16_t hi) {
  return uint32_t(lo) | (uint32_t(hi) << 16);
}

__device__ __forceinline__ float bf16_float(uint16_t x) {
  return __uint_as_float(uint32_t(x) << 16);
}

__device__ __forceinline__ float load_d(const void* p, int64_t index, bool bf16) {
  if (bf16) return bf16_float(reinterpret_cast<const uint16_t*>(p)[index]);
  return reinterpret_cast<const float*>(p)[index];
}

__device__ __forceinline__ uint4 load8_raw(const uint16_t* p, int valid) {
  if (valid >= 8 && (reinterpret_cast<uintptr_t>(p) & 15) == 0)
    return *reinterpret_cast<const uint4*>(p);
  uint32_t w[4] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint16_t lo = valid > 2 * j ? p[2 * j] : 0;
    const uint16_t hi = valid > 2 * j + 1 ? p[2 * j + 1] : 0;
    w[j] = pack2(lo, hi);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ Float8 load8_float(const float* p, int valid) {
  Float8 r;
  if (valid >= 8 && (reinterpret_cast<uintptr_t>(p) & 15) == 0) {
    const float4 lo = *reinterpret_cast<const float4*>(p);
    const float4 hi = *reinterpret_cast<const float4*>(p + 4);
    r.v[0] = lo.x; r.v[1] = lo.y; r.v[2] = lo.z; r.v[3] = lo.w;
    r.v[4] = hi.x; r.v[5] = hi.y; r.v[6] = hi.z; r.v[7] = hi.w;
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) r.v[j] = valid > j ? p[j] : 0.f;
  }
  return r;
}

// FP32 values -> eight RNE BF16 values, packed as four 32-bit words.
__device__ __forceinline__ uint4 pack8_bf16(const float* v) {
  uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) w[j] = pack_bf16x2(v[2 * j], v[2 * j + 1]);
  return make_uint4(w[0], w[1], w[2], w[3]);
}

__global__ __launch_bounds__(kThreads) void mamba_chunk_scan_kernel(ScanParams p) {
  constexpr int kWavesM = 2, kWavesN = 2;
  constexpr int kTM = kBM / kWavesM, kTN = kBN / kWavesN;
  constexpr int kFM = kTM / 16, kFN = kTN / 16;
  constexpr int kChunks = kBM * kBK / 8;
  constexpr int kLoads = kChunks / kThreads;
  static_assert(kChunks % kThreads == 0);
  __shared__ __attribute__((aligned(16))) uint16_t s_a[kBM * kPitch];
  __shared__ __attribute__((aligned(16))) uint16_t s_b[kBN * kPitch];
  __shared__ float s_dA[kMaxChunk], s_dt[kMaxChunk], s_scale_m[kMaxChunk];

  const int num_pid_n = (p.hdim + kBN - 1) / kBN;
  const int pid_m = blockIdx.x / num_pid_n;
  const int pid_n = blockIdx.x - pid_m * num_pid_n;
  const int head = blockIdx.y, chunk = blockIdx.z;
  const int start = p.cu[chunk], length = p.cu[chunk + 1] - start;
  const int m0 = pid_m * kBM, n0 = pid_n * kBN;
  const int group = head / (p.nheads / p.ngroups);
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % kWavesM, wn = wave / kWavesM;
  const int64_t cb_base = int64_t(chunk) * p.cb_chunk + int64_t(group) * p.cb_group;
  const int64_t x_base = int64_t(start) * p.x_seq + int64_t(head) * p.x_head;
  const int64_t c_base = int64_t(start) * p.c_seq + int64_t(group) * p.c_group;
  const int64_t out_base = int64_t(start) * p.out_seq + int64_t(head) * p.out_head;
  const int64_t dt_base = int64_t(head) * p.dt_head + int64_t(chunk) * p.dt_chunk;
  const int64_t dA_base = int64_t(head) * p.dA_head + int64_t(chunk) * p.dA_chunk;

  if (tid < p.chunk_size) {
    const float dav = p.dA[dA_base + int64_t(tid) * p.dA_c];
    s_dA[tid] = dav;
    s_dt[tid] = p.dt[dt_base + int64_t(tid) * p.dt_c];
    s_scale_m[tid] = __builtin_amdgcn_exp2f(dav * 1.4426950408889634f);
  }

  const int seq = p.seq_idx[chunk];
  const int seq_prev = chunk > 0 ? p.seq_idx[chunk - 1] : -1;
  const bool same_seq = chunk > 0 && seq >= 0 && seq == seq_prev;
  const bool use_init = p.has_init && !same_seq && seq >= 0;
  const bool use_states = chunk > 0 && same_seq;
  const bool has_prev = use_init || use_states;
  const float* prev = nullptr;
  int64_t prev_hdim = 0, prev_dstate = 0;
  if (use_init) {
    prev = p.init + int64_t(seq) * p.init_batch + int64_t(head) * p.init_head;
    prev_hdim = p.init_hdim;
    prev_dstate = p.init_dstate;
  } else if (use_states) {
    prev = p.states + int64_t(chunk - 1) * p.states_chunk +
           int64_t(head) * p.states_head;
    prev_hdim = p.states_hdim;
    prev_dstate = p.states_dstate;
  }
  barrier();

  f32x8 acc[kFM][kFN];
#pragma unroll
  for (int i = 0; i < kFM; ++i)
#pragma unroll
    for (int j = 0; j < kFN; ++j) acc[i][j] = f32x8{};
  uint4 ra[kLoads], rb[kLoads];

  auto dot_tile = [&]() {
#pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {
      bf16x16 fb[kFN];
#pragma unroll
      for (int j = 0; j < kFN; ++j)
        fb[j] = load_frag_bf16(s_b + (wn * kTN + j * 16) * kPitch + kk,
                               kPitch, lane);
#pragma unroll
      for (int i = 0; i < kFM; ++i) {
        const bf16x16 fa = load_frag_bf16(s_a + (wm * kTM + i * 16) * kPitch + kk,
                                          kPitch, lane);
#pragma unroll
        for (int j = 0; j < kFN; ++j) acc[i][j] = wmma_bf16(fa, fb[j], acc[i][j]);
      }
    }
  };

  // Previous-state dot: C [chunk token, dstate] @ prev_states^T, where the
  // previous state is [hdim, dstate].  Both shared tiles are already K-major.
  auto load_prev = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int ch = tid + i * kThreads;
      const int r = ch / (kBK / 8), c8 = (ch % (kBK / 8)) * 8;
      const int m = m0 + r, k = k0 + c8;
      const int valid_c = m < length && k < p.dstate ? min(8, p.dstate - k) : 0;
      ra[i] = load8_raw(p.C + c_base + int64_t(m) * p.c_seq +
                            int64_t(k) * p.c_dstate,
                        valid_c);
      const int n = n0 + r;
      const int valid_s = n < p.hdim && k < p.dstate ? min(8, p.dstate - k) : 0;
      const Float8 v = load8_float(prev + int64_t(n) * prev_hdim +
                                       int64_t(k) * prev_dstate,
                                   valid_s);
      rb[i] = pack8_bf16(v.v);
    }
  };
  auto store_prev = [&]() {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int ch = tid + i * kThreads;
      const int r = ch / (kBK / 8), c8 = (ch % (kBK / 8)) * 8;
      const uint32_t wa[4] = {ra[i].x, ra[i].y, ra[i].z, ra[i].w};
      const uint32_t wb[4] = {rb[i].x, rb[i].y, rb[i].z, rb[i].w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        s_a[r * kPitch + c8 + j] = static_cast<uint16_t>(
            j & 1 ? wa[j / 2] >> 16 : wa[j / 2] & 0xffffu);
        s_b[r * kPitch + c8 + j] = static_cast<uint16_t>(
            j & 1 ? wb[j / 2] >> 16 : wb[j / 2] & 0xffffu);
      }
    }
  };

  if (has_prev) {
    load_prev(0);
    store_prev();
    barrier();
    for (int k0 = 0; k0 < p.dstate; k0 += kBK) {
      const bool more = k0 + kBK < p.dstate;
      if (more) load_prev(k0 + kBK);
      dot_tile();
      if (more) {
        barrier();
        store_prev();
        barrier();
      }
    }
    // Triton scales the completed previous-state dot by exp(dA_cs_m), without
    // the min(..., 0) clamp used by the intra-chunk cb scaling below.
#pragma unroll
    for (int i = 0; i < kFM; ++i) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = m0 + wm * kTM + i * 16 + acc_row(e, lane);
        if (m >= p.chunk_size) continue;
        const float scale = s_scale_m[m];
#pragma unroll
        for (int j = 0; j < kFN; ++j)
          acc[i][j][e] = __fmul_rn(acc[i][j][e], scale);
      }
    }
  }
  barrier();

  // Main causal scan.  cb is FP32 [chunk token, chunk token]; x is BF16
  // [chunk token, hdim].  cb is scaled and rounded before the dot, while x is
  // transposed through LDS so both WMMA operands are K-major.
  auto load_main = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int ch = tid + i * kThreads;
      const int r = ch / (kBK / 8), c8 = (ch % (kBK / 8)) * 8;
      const int m = m0 + r, k = k0 + c8;
      const int valid = m < p.chunk_size && k < p.chunk_size
                            ? min(8, p.chunk_size - k)
                            : 0;
      const Float8 raw = load8_float(p.cb + cb_base + int64_t(m) * p.cb_m +
                                         int64_t(k) * p.cb_k,
                                     valid);
      float v[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int mm = m, kk = k + j;
        float value = j < valid ? raw.v[j] : 0.f;
        if (mm < p.chunk_size && kk < p.chunk_size) {
          const float e = __builtin_amdgcn_exp2f(
              fminf(s_dA[mm] - s_dA[kk], 0.f) * 1.4426950408889634f);
          value = __fmul_rn(value, e);
          value = __fmul_rn(value, s_dt[kk]);
          if (mm < kk) value = 0.f;  // causal, including the diagonal
        } else {
          value = 0.f;
        }
        v[j] = value;
      }
      ra[i] = pack8_bf16(v);
    }
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int ch = tid + i * kThreads;
      const int kr = ch / (kBN / 8), n8 = (ch % (kBN / 8)) * 8;
      const int token = k0 + kr, n = n0 + n8;
      const int valid = token < length ? max(0, min(8, p.hdim - n)) : 0;
      rb[i] = load8_raw(p.x + x_base + int64_t(token) * p.x_seq +
                            int64_t(n) * p.x_hdim,
                        valid);
    }
  };
  auto store_main = [&]() {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int ch = tid + i * kThreads;
      const int r = ch / (kBK / 8), c8 = (ch % (kBK / 8)) * 8;
      const uint32_t wa[4] = {ra[i].x, ra[i].y, ra[i].z, ra[i].w};
      const uint32_t wb[4] = {rb[i].x, rb[i].y, rb[i].z, rb[i].w};
      const int kr = ch / (kBN / 8), n8 = (ch % (kBN / 8)) * 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        s_a[r * kPitch + c8 + j] = static_cast<uint16_t>(
            j & 1 ? wa[j / 2] >> 16 : wa[j / 2] & 0xffffu);
        s_b[(n8 + j) * kPitch + kr] = static_cast<uint16_t>(
            j & 1 ? wb[j / 2] >> 16 : wb[j / 2] & 0xffffu);
      }
    }
  };

  load_main(0);
  store_main();
  barrier();
  const int k_max = min((pid_m + 1) * kBM, length);
  for (int k0 = 0; k0 < k_max; k0 += kBK) {
    const bool more = k0 + kBK < k_max;
    if (more) load_main(k0 + kBK);
    dot_tile();
    if (more) {
      barrier();
      store_main();
      barrier();
    }
  }

  // Residual D is added before the optional z gate (Cascade has no z gate).
  // The pointer-path output cast is RNE BF16 for Cascade's BF16 out tensor.
#pragma unroll
  for (int i = 0; i < kFM; ++i) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int ml = wm * kTM + i * 16 + acc_row(e, lane);
      const int m = m0 + ml;
      if (m >= length) continue;
#pragma unroll
      for (int j = 0; j < kFN; ++j) {
        const int nl = wn * kTN + j * 16 + acc_col(lane);
        const int n = n0 + nl;
        if (n >= p.hdim) continue;
        float value = acc[i][j][e];
        if (p.has_d) {
          const int64_t di = int64_t(head) * p.D_head +
                             (p.d_has_hdim ? int64_t(n) * p.D_hdim : 0);
          const float dv = load_d(p.D, di, p.d_bf16);
          const float xr = bf16_float(p.x[x_base + int64_t(m) * p.x_seq +
                                           int64_t(n) * p.x_hdim]);
          value = __fmaf_rn(xr, dv, value);
        }
        p.out[out_base + int64_t(m) * p.out_seq + int64_t(n) * p.out_hdim] =
            static_cast<uint16_t>(round_bf16_hi(value) >> 16);
      }
    }
  }
}

}  // namespace

void mamba_chunk_scan(const torch::Tensor& cb, const torch::Tensor& x,
                      const torch::Tensor& dt, const torch::Tensor& dA_cumsum,
                      const torch::Tensor& C, const torch::Tensor& states,
                      const torch::Tensor& seq_idx,
                      const torch::Tensor& cu_chunk_seqlens, torch::Tensor& out,
                      const std::optional<torch::Tensor>& D,
                      const std::optional<torch::Tensor>& initial_states) {
  TORCH_CHECK(cb.dim() == 4 && x.dim() == 3 && dt.dim() == 3 &&
                  dA_cumsum.dim() == 3 && C.dim() == 3 && states.dim() == 4 &&
                  seq_idx.dim() == 1 && cu_chunk_seqlens.dim() == 1 && out.dim() == 3,
              "mamba_chunk_scan: invalid tensor ranks");
  TORCH_CHECK(cb.scalar_type() == at::kFloat && dt.scalar_type() == at::kFloat &&
                  dA_cumsum.scalar_type() == at::kFloat && states.scalar_type() == at::kFloat &&
                  x.scalar_type() == at::kBFloat16 && C.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16 &&
                  seq_idx.scalar_type() == at::kInt && cu_chunk_seqlens.scalar_type() == at::kInt &&
                  seq_idx.is_contiguous() && cu_chunk_seqlens.is_contiguous(),
              "mamba_chunk_scan: unexpected dtypes or index layouts");
  TORCH_CHECK(cb.stride(3) == 1 && x.stride(2) == 1 && C.stride(2) == 1 &&
                  states.stride(3) == 1,
              "mamba_chunk_scan: cb k, x hdim, C dstate, and states dstate strides must be 1");
  const int64_t seqlen = x.size(0), nheads = x.size(1), hdim = x.size(2);
  const int64_t ngroups = C.size(1), dstate = C.size(2);
  TORCH_CHECK(cu_chunk_seqlens.numel() >= 2 && C.size(0) == seqlen &&
                  ngroups > 0 && nheads % ngroups == 0,
              "mamba_chunk_scan: invalid C shape or head/group ratio");
  const int64_t nchunks = cu_chunk_seqlens.numel() - 1;
  const int64_t chunk_size = dt.size(2);
  TORCH_CHECK(chunk_size > 0 && chunk_size <= kMaxChunk && dstate > 0 &&
                  dstate <= kMaxDState,
              "mamba_chunk_scan: specialized path needs chunk_size/dstate <= 128");
  TORCH_CHECK(cb.size(0) == nchunks && cb.size(1) == ngroups &&
                  cb.size(2) == chunk_size && cb.size(3) == chunk_size &&
                  dt.size(0) == nheads && dt.size(1) == nchunks &&
                  dA_cumsum.sizes() == dt.sizes() && seq_idx.numel() == nchunks,
              "mamba_chunk_scan: cb/dt/dA/index shape mismatch");
  TORCH_CHECK(states.size(0) == nchunks && states.size(1) == nheads &&
                  states.size(2) == hdim && states.size(3) == dstate &&
                  out.sizes() == x.sizes(),
              "mamba_chunk_scan: states/out shape mismatch");
  TORCH_CHECK(!out.is_alias_of(x), "mamba_chunk_scan: out must not alias x");
  if (D) {
    TORCH_CHECK((D->scalar_type() == at::kBFloat16 || D->scalar_type() == at::kFloat) &&
                    ((D->dim() == 1 && D->size(0) == nheads) ||
                     (D->dim() == 2 && D->size(0) == nheads && D->size(1) == hdim)),
                "mamba_chunk_scan: D must be [H] or [H,hdim] bf16/fp32");
  }
  if (initial_states) {
    TORCH_CHECK(initial_states->scalar_type() == at::kFloat &&
                    initial_states->dim() == 4 && initial_states->size(1) == nheads &&
                    initial_states->size(2) == hdim && initial_states->size(3) == dstate &&
                    initial_states->stride(3) == 1,
                "mamba_chunk_scan: initial_states must be fp32 [B,H,hdim,dstate]");
  }
  if (nchunks == 0 || nheads == 0 || hdim == 0 || dstate == 0) return;
  TORCH_CHECK(nchunks <= 65535 && nheads <= 65535,
              "mamba_chunk_scan: grid y/z limit exceeded");

  ScanParams p{};
  p.cb = cb.data_ptr<float>(); p.x = reinterpret_cast<const uint16_t*>(x.data_ptr());
  p.dt = dt.data_ptr<float>(); p.dA = dA_cumsum.data_ptr<float>();
  p.seq_idx = seq_idx.data_ptr<int32_t>();
  p.C = reinterpret_cast<const uint16_t*>(C.data_ptr());
  p.states = states.data_ptr<float>(); p.D = D ? D->data_ptr() : nullptr;
  p.init = initial_states ? initial_states->data_ptr<float>() : nullptr;
  p.cu = cu_chunk_seqlens.data_ptr<int32_t>();
  p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  p.cb_chunk = cb.stride(0); p.cb_group = cb.stride(1);
  p.cb_m = cb.stride(2); p.cb_k = cb.stride(3);
  p.x_seq = x.stride(0); p.x_head = x.stride(1); p.x_hdim = x.stride(2);
  p.c_seq = C.stride(0); p.c_group = C.stride(1); p.c_dstate = C.stride(2);
  p.dt_head = dt.stride(0); p.dt_chunk = dt.stride(1); p.dt_c = dt.stride(2);
  p.dA_head = dA_cumsum.stride(0); p.dA_chunk = dA_cumsum.stride(1);
  p.dA_c = dA_cumsum.stride(2);
  p.states_chunk = states.stride(0); p.states_head = states.stride(1);
  p.states_hdim = states.stride(2); p.states_dstate = states.stride(3);
  p.init_batch = initial_states ? initial_states->stride(0) : 0;
  p.init_head = initial_states ? initial_states->stride(1) : 0;
  p.init_hdim = initial_states ? initial_states->stride(2) : 0;
  p.init_dstate = initial_states ? initial_states->stride(3) : 0;
  p.D_head = D ? D->stride(0) : 0; p.D_hdim = D && D->dim() == 2 ? D->stride(1) : 0;
  p.out_seq = out.stride(0); p.out_head = out.stride(1); p.out_hdim = out.stride(2);
  p.hdim = hdim; p.dstate = dstate; p.nheads = nheads; p.ngroups = ngroups;
  p.chunk_size = chunk_size; p.has_d = D.has_value();
  p.d_has_hdim = D && D->dim() == 2; p.d_bf16 = D && D->scalar_type() == at::kBFloat16;
  p.has_init = initial_states.has_value();

  const int num_pid_n = (hdim + kBN - 1) / kBN;
  const dim3 grid(((chunk_size + kBM - 1) / kBM) * num_pid_n, nheads, nchunks);
  mamba_chunk_scan_kernel<<<grid, kThreads, 0, at::hip::getCurrentHIPStream()>>>(p);
}

}  // namespace strix
