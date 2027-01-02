// SPDX-License-Identifier: GPL-3.0-only
// Qwen4 / Agent-Venus / Qwen3.8-Flash-Next QSA sparse attention at decode,
// speculative verify, and small-chunk batch sizes on an int8_per_token_head
// KV cache: each query row attends over its own selected tokens (up to ~2051),
// GQA 12 (Flash-Next / Agent-Venus-125B) or 8 (Qwen4-35B / Agent-Venus-35B),
// head_dim 256.
//
// Per-row fp16 WMMA (the row's G query heads as the 16 WMMA columns over 16 of
// its selected tokens per step), reading the int8 cache and per-(token, head)
// fp32 scales directly, split across blocks so small batches saturate gfx1151:
//   - K stays compact in registers as 8 x u32x4 (32 VGPRs, 4-byte aligned for
//     vLLM's packed [K | K_scale | V | V_scale] layout) and widens 16 elements
//     at a time via q8x8_to_f16 (~1 VALU op/byte, exact for [-128, 127]),
//     keeping peak VGPRs well below 256 with zero spills.
//   - V stages key pairs (2k, 2k+1) directly into LDS as 32-bit fp16 pairs
//     (3 VALU ops + 1 ds_store_b32 per pair, matching qsa_decode_fp8 VPAIR).
//   - Partial QK dot products exchange across the two head_dim waves in fp32
//     (preventing fp16 overflow on unscaled int8 dots), then fold k_scale *
//     log2(e)/sqrt(256) before online softmax and v_scale * kPScale into the
//     fp16 P fragment before PV WMMA.
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kQD = 256;  // head_dim

// 4-byte-aligned 16-byte vector load: vLLM's packed int8_per_token_head layout
// places V at byte offset 260 (4-byte aligned, not 16-byte aligned).
typedef uint32_t u32x4 __attribute__((ext_vector_type(4), aligned(4)));
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

// Byte `byte_idx` of biased (+128) unsigned words `wa_u` (key vkey) and `wb_u`
// (key vkey + 1) -> packed fp16 pair (float16(vkey), float16(vkey + 1)), exact
// for all signed int8 values in [-128, 127].
__device__ __forceinline__ uint32_t q8x2_to_f16_pair(uint32_t wa_u, uint32_t wb_u,
                                                     int byte_idx) {
  const f16x2 bias = {static_cast<_Float16>(1152.f), static_cast<_Float16>(1152.f)};
  const uint32_t sel =
      0x0c000c00u | ((4u + static_cast<uint32_t>(byte_idx)) << 16) |
      static_cast<uint32_t>(byte_idx);
  const uint32_t u = __builtin_amdgcn_perm(wb_u, wa_u, sel) | 0x64006400u;
  return __builtin_bit_cast(uint32_t, __builtin_bit_cast(f16x2, u) - bias);
}

// HB = 2 puts both KV heads of a row in one 4-wave block (sharing index / page
// table traffic in L2/MALL); HB = 1 handles any other Hkv count via gridDim.z.
template <int G, int HB>
__global__ __launch_bounds__(HB * 2 * kWave) __attribute__((amdgpu_waves_per_eu(4)))
void qsa_decode_i8_wmma_kernel(
    uint16_t* __restrict__ out, float* __restrict__ ws_o, float* __restrict__ ws_ml,
    const uint16_t* __restrict__ q, const int8_t* __restrict__ kc,
    const int8_t* __restrict__ vc, const float* __restrict__ ksc,
    const float* __restrict__ vsc, const int32_t* __restrict__ idx, int64_t ld_idx,
    int width, const int32_t* __restrict__ bt, int64_t ld_bt, int bt_width,
    const int32_t* __restrict__ tok2req, int num_reqs, int num_blocks, int block_size,
    int hkv, int64_t sq_t, int64_t sq_h, int64_t so_t, int64_t so_h,
    int64_t sk_b, int64_t sk_s, int64_t sk_h, int64_t sv_b, int64_t sv_s, int64_t sv_h,
    int64_t sks_b, int64_t sks_s, int64_t sks_h, int64_t svs_b, int64_t svs_s,
    int64_t svs_h, int splits, float scale_log2) {
  static_assert(G <= 16, "a row's heads of one KV head fit the 16 WMMA columns");
  static_assert(HB == 1 || HB == 2, "HB must be 1 or 2 KV heads per block");
  constexpr int D = kQD, BN = 16, kHalf = 128, W = 2, kPV = 16;
  // Scale P * v_scale into normal fp16 range (min v_scale = 1e-6 -> 2.56e-4,
  // max v_scale <= 255 -> |V| <= 32k without fp16 overflow).
  constexpr float kPScale = 256.f, kPInv = 1.f / kPScale;

  __shared__ __attribute__((aligned(16))) uint16_t s_vt[HB][D * kPV];
  __shared__ __attribute__((aligned(16))) float s_x[HB * W][kWave][8];
  __shared__ float s_ks[HB][BN];
  __shared__ float s_vs[HB][BN];
  __shared__ uint16_t s_valid[HB];

  const int split = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWave;
  const int wave = tid / kWave;
  const int pair = wave / W;
  const int half = wave % W;
  const int lo = lane % 16;
  const int hi = lane / 16;
  const int kvh = HB == 2 ? pair : static_cast<int>(blockIdx.z);
  const int ptid = tid % (W * kWave);
  const int req = tok2req ? tok2req[row] : 0;
  const int32_t* brow = (req >= 0 && req < num_reqs) ? (bt + int64_t(req) * ld_bt) : nullptr;
  const int32_t* irow = idx + int64_t(row) * ld_idx;
  const int h = kvh * G + (lo < G ? lo : 0);

  // Locate the last non-negative entry in this row's selection.
  int n_valid = 0;
  if (width > 0) {
    for (int base = ((width - 1) / kWave) * kWave; base >= 0; base -= kWave) {
      const int k = base + lane;
      const uint64_t m = __ballot(k < width && irow[k] >= 0);
      if (m) {
        n_valid = base + 64 - __builtin_clzll(m);
        break;
      }
    }
  }
  // This block's range of the selection, whole 16-key steps.
  const int per = ((n_valid + splits - 1) / splits + BN - 1) / BN * BN;
  const int k_lo = min(n_valid, split * per);
  const int k_hi = min(n_valid, k_lo + per);
  const int n_steps = (k_hi - k_lo + BN - 1) / BN;

  bf16x16 qf[kHalf / 16];
  {
    const uint16_t* qrow = q + int64_t(row) * sq_t + int64_t(h) * sq_h + half * kHalf;
#pragma unroll
    for (int kk = 0; kk < kHalf / 16; ++kk) {
      qf[kk] = load_frag_bf16(qrow + kk * 16, 0, 0);
#pragma unroll
      for (int i = 0; i < 16; ++i)
        qf[kk][i] = static_cast<short>(
            f16_bits(__uint_as_float(uint32_t(uint16_t(qf[kk][i])) << 16)));
    }
  }
  f32x8 o_acc[kHalf / 16];
#pragma unroll
  for (int i = 0; i < kHalf / 16; ++i) o_acc[i] = f32x8{};
  float m_run = -INFINITY, l_run = 0.f;
  const uint32_t p_sel = hi ? 0x01000504u : 0x05040100u;

  // V: 16 keys x 256 d = 256 16-byte int8 chunks across the pair's 64 threads,
  // staged as key pairs (vkey, vkey + 1) at dim chunks vdc and vdc + 8.
  constexpr int kLoads = BN * D / 16 / (W * kWave);
  u32x4 rv[kLoads];
  u32x4 rk[kHalf / 16];

  auto token = [&](int j) -> int {
    return (k_lo + j < k_hi) ? irow[k_lo + j] : -1;
  };
  auto page_of = [&](int t) -> int {
    if (!brow || t < 0) return -1;
    const int lb = t / block_size;
    if (lb >= bt_width) return -1;
    const int pg = brow[lb];
    return (pg >= 0 && pg < num_blocks) ? pg : -1;
  };

  const int vkey = 2 * (ptid % 8);
  const int vdc = ptid / 8;
  auto fetch_v = [&](int t, int pg, int t1, int pg1) {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int vd = (vdc + 8 * (i >> 1)) * 16;
      const int tt = (i & 1) ? t1 : t;
      const int pp = (i & 1) ? pg1 : pg;
      u32x4 x = {0u, 0u, 0u, 0u};
      if (tt >= 0 && pp >= 0) {
        x = *reinterpret_cast<const u32x4*>(
            vc + int64_t(pp) * sv_b + int64_t(tt % block_size) * sv_s +
            int64_t(kvh) * sv_h + vd);
      }
      rv[i] = x;
    }
  };

  auto load_k = [&](int t, int pg, float& ks_out, float& vs_out) {
    const bool ok = t >= 0 && pg >= 0;
    const int slot = ok ? (t % block_size) : 0;
    const int8_t* kp = ok ? (kc + int64_t(pg) * sk_b + int64_t(slot) * sk_s +
                             int64_t(kvh) * sk_h + half * kHalf)
                          : nullptr;
#pragma unroll
    for (int kk = 0; kk < kHalf / 16; ++kk) {
      rk[kk] = kp ? *reinterpret_cast<const u32x4*>(kp + kk * 16)
                  : u32x4{0u, 0u, 0u, 0u};
    }
    if (half == 0 && hi == 0) {
      if (ok) {
        ks_out = ksc[int64_t(pg) * sks_b + int64_t(slot) * sks_s + int64_t(kvh) * sks_h];
        vs_out = vsc[int64_t(pg) * svs_b + int64_t(slot) * svs_s + int64_t(kvh) * svs_h];
      } else {
        ks_out = 0.f;
        vs_out = 0.f;
      }
    }
  };

  int vt = token(vkey), vpg = page_of(vt);
  int vt1 = token(vkey + 1), vpg1 = page_of(vt1);
  if (n_steps > 0) fetch_v(vt, vpg, vt1, vpg1);
  vt = token(BN + vkey);
  vpg = page_of(vt);
  vt1 = token(BN + vkey + 1);
  vpg1 = page_of(vt1);

  int kt = token(lo), kpg = page_of(kt);
  for (int step = 0; step < n_steps; ++step) {
    const int k0 = step * BN;
    float rks = 0.f, rvs = 0.f;
    load_k(kt, kpg, rks, rvs);
    const uint64_t vmask = __ballot(kt >= 0 && kpg >= 0);
    barrier();

    // Stage V^T as key pairs (32-bit fp16 pairs) and publish step scales/mask.
    uint32_t* s32 = reinterpret_cast<uint32_t*>(s_vt[pair]);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int vd = (vdc + 8 * c) * 16;
      const uint32_t wa[4] = {rv[2 * c].x ^ 0x80808080u, rv[2 * c].y ^ 0x80808080u,
                              rv[2 * c].z ^ 0x80808080u, rv[2 * c].w ^ 0x80808080u};
      const uint32_t wb[4] = {
          rv[2 * c + 1].x ^ 0x80808080u, rv[2 * c + 1].y ^ 0x80808080u,
          rv[2 * c + 1].z ^ 0x80808080u, rv[2 * c + 1].w ^ 0x80808080u};
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        s32[((vd + j) * kPV + vkey) / 2] = q8x2_to_f16_pair(wa[j / 4], wb[j / 4], j & 3);
      }
    }
    if (half == 0 && hi == 0) {
      s_ks[pair][lo] = rks * scale_log2;
      s_vs[pair][lo] = rvs * kPScale;
      if (lo == 0) s_valid[pair] = static_cast<uint16_t>(vmask & 0xffffu);
    }

    kt = token(k0 + BN + lo);
    kpg = page_of(kt);
    if (step + 1 < n_steps) {
      fetch_v(vt, vpg, vt1, vpg1);
      vt = token(k0 + 2 * BN + vkey);
      vpg = page_of(vt);
      vt1 = token(k0 + 2 * BN + vkey + 1);
      vpg1 = page_of(vt1);
    }

    // Widen 16 int8 K values at a time directly into one fp16 WMMA fragment.
    f32x8 sc = f32x8{};
#pragma unroll
    for (int kk = 0; kk < kHalf / 16; ++kk) {
      uint32_t w[2][4];
      q8x8_to_f16(rk[kk].x, rk[kk].y, w[0]);
      q8x8_to_f16(rk[kk].z, rk[kk].w, w[1]);
      bf16x16 kf;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        kf[2 * i] = static_cast<short>(w[i / 4][i % 4] & 0xffffu);
        kf[2 * i + 1] = static_cast<short>(w[i / 4][i % 4] >> 16);
      }
      sc = wmma_f16(kf, qf[kk], sc);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) s_x[wave][lane][e] = sc[e];
    barrier();

    const uint16_t valid_bits = s_valid[pair];
    float m_loc = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int kk = 2 * e + hi;
      const float v =
          (sc[e] + s_x[pair * W + (half ^ 1)][lane][e]) * s_ks[pair][kk];
      const bool seen = ((valid_bits >> kk) & 1u) != 0u;
      sc[e] = seen ? v : -INFINITY;
      m_loc = fmaxf(m_loc, sc[e]);
    }
    m_loc = fmaxf(m_loc, xor_shuffle_f32(m_loc, 16));
    const float m_new = fmaxf(m_run, m_loc);
    const float m_ref = m_new == -INFINITY ? 0.f : m_new;
    const float alpha = __builtin_amdgcn_exp2f(m_run - m_ref);
    if (__any(alpha != 1.f)) {
#pragma unroll
      for (int dt = 0; dt < kHalf / 16; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) o_acc[dt][e] *= alpha;
    }
    float l_loc = 0.f;
    bf16x16 pf;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int kk = 2 * e + hi;
      const float p = __builtin_amdgcn_exp2f(sc[e] - m_ref);
      l_loc += p;
      const uint32_t mine = f16_bits(p * s_vs[pair][kk]);
      const uint32_t other = __float_as_uint(xor_shuffle_f32(__uint_as_float(mine), 16));
      const uint32_t pk = __builtin_amdgcn_perm(other, mine, p_sel);
      pf[2 * e] = static_cast<short>(pk & 0xffffu);
      pf[2 * e + 1] = static_cast<short>(pk >> 16);
    }
#pragma unroll
    for (int dt = 0; dt < kHalf / 16; ++dt) {
      const bf16x16 vf =
          load_frag_bf16(&s_vt[pair][(half * kHalf + dt * 16) * kPV], kPV, lane);
      o_acc[dt] = wmma_f16(vf, pf, o_acc[dt]);
    }
    l_loc += xor_shuffle_f32(l_loc, 16);
    l_run = l_run * alpha + l_loc;
    m_run = m_new;
  }

  if (lo < G) {
    if (splits == 1) {
      const float inv = l_run > 0.f ? (kPInv / l_run) : 0.f;
      uint16_t* orow = out + int64_t(row) * so_t + int64_t(h) * so_h + half * kHalf;
#pragma unroll
      for (int dt = 0; dt < kHalf / 16; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e)
          orow[dt * 16 + 2 * e + hi] =
              static_cast<uint16_t>(pack_bf16x2(o_acc[dt][e] * inv, 0.f) & 0xffffu);
    } else {
      const int64_t slot = (int64_t(row) * (int64_t(hkv) * G) + h) * splits + split;
      float* op = ws_o + slot * D + half * kHalf;
#pragma unroll
      for (int dt = 0; dt < kHalf / 16; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) op[dt * 16 + 2 * e + hi] = o_acc[dt][e] * kPInv;
      if (half == 0 && hi == 0) {
        ws_ml[slot * 2] = m_run;
        ws_ml[slot * 2 + 1] = l_run;
      }
    }
  }
}

// out[row, head, :] = sum_p exp2(m_p - M) o_p / sum_p exp2(m_p - M) l_p.
__global__ __launch_bounds__(kQD) void qsa_decode_i8_merge_kernel(
    uint16_t* __restrict__ out, const float* __restrict__ ws_o,
    const float* __restrict__ ws_ml, int parts, int64_t so_t, int64_t so_h, int heads) {
  const int row = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  const int64_t slot0 = (int64_t(row) * heads + head) * parts;
  float m = -INFINITY;
  for (int p = 0; p < parts; ++p) m = fmaxf(m, ws_ml[(slot0 + p) * 2]);
  float l = 0.f, acc = 0.f;
  if (m != -INFINITY) {
    for (int p = 0; p < parts; ++p) {
      const float mp = ws_ml[(slot0 + p) * 2];
      if (mp == -INFINITY) continue;
      const float w = __builtin_amdgcn_exp2f(mp - m);
      l += w * ws_ml[(slot0 + p) * 2 + 1];
      acc += w * ws_o[(slot0 + p) * kQD + d];
    }
  }
  const float v = l > 0.f ? acc / l : 0.f;
  out[int64_t(row) * so_t + int64_t(head) * so_h + d] =
      static_cast<uint16_t>(pack_bf16x2(v, 0.f) & 0xffffu);
}

// Wave-resident split-KV grid targets (matching qsa_decode_fp8 H16+VPAIR).
#ifndef QSA_DEC_I8_BLOCKS
#define QSA_DEC_I8_BLOCKS 96
#endif
#ifndef QSA_DEC_I8_MAXSPLIT
#define QSA_DEC_I8_MAXSPLIT 64
#endif
#ifndef QSA_DEC_I8_MINKEYS
#define QSA_DEC_I8_MINKEYS 64
#endif

template <int G, int HB>
void qsa_decode_i8_launch(torch::Tensor& out, const torch::Tensor& q,
                          const torch::Tensor& key_cache, const torch::Tensor& value_cache,
                          const torch::Tensor& k_scale, const torch::Tensor& v_scale,
                          const torch::Tensor& indices, const torch::Tensor& block_table,
                          const int32_t* t2r) {
  const int64_t rows = q.size(0);
  const int64_t hkv = key_cache.size(2);
  const int64_t z_blocks = hkv / HB;
  const int width = static_cast<int>(indices.size(1));
  const int64_t base_blocks = rows * z_blocks;
  const int splits_w = static_cast<int>(std::max<int64_t>(
      1, std::min<int64_t>({QSA_DEC_I8_MAXSPLIT, QSA_DEC_I8_BLOCKS / base_blocks,
                            (int64_t(width) + QSA_DEC_I8_MINKEYS - 1) / QSA_DEC_I8_MINKEYS})));
  TORCH_CHECK(splits_w <= 65535 && rows <= 65535 && z_blocks <= 65535 &&
                  G * hkv <= 65535,
              "qsa_decode_i8: grid exceeds 65535");

  const c10::DeviceGuard guard(q.device());
  const hipStream_t st = at::hip::getCurrentHIPStream();
  const float sl2 = 1.4426950408889634f / 16.f;  // log2(e) / sqrt(256)

  torch::Tensor wo, wml;
  float* wo_ptr = nullptr;
  float* wml_ptr = nullptr;
  if (splits_w > 1) {
    auto opts_w = q.options().dtype(at::kFloat);
    wo = at::empty({rows * G * hkv * splits_w * kQD}, opts_w);
    wml = at::empty({rows * G * hkv * splits_w * 2}, opts_w);
    wo_ptr = wo.data_ptr<float>();
    wml_ptr = wml.data_ptr<float>();
  }

  const dim3 grid(static_cast<unsigned>(splits_w), static_cast<unsigned>(rows),
                  static_cast<unsigned>(z_blocks));
  qsa_decode_i8_wmma_kernel<G, HB><<<grid, HB * 2 * kWave, 0, st>>>(
      reinterpret_cast<uint16_t*>(out.data_ptr()), wo_ptr, wml_ptr,
      reinterpret_cast<const uint16_t*>(q.data_ptr()), key_cache.data_ptr<int8_t>(),
      value_cache.data_ptr<int8_t>(), k_scale.data_ptr<float>(),
      v_scale.data_ptr<float>(), indices.data_ptr<int32_t>(), indices.stride(0),
      width, block_table.data_ptr<int32_t>(), block_table.stride(0),
      static_cast<int>(block_table.size(1)), t2r,
      static_cast<int>(block_table.size(0)), static_cast<int>(key_cache.size(0)),
      static_cast<int>(key_cache.size(1)), static_cast<int>(hkv), q.stride(0),
      q.stride(1), out.stride(0), out.stride(1), key_cache.stride(0),
      key_cache.stride(1), key_cache.stride(2), value_cache.stride(0),
      value_cache.stride(1), value_cache.stride(2), k_scale.stride(0),
      k_scale.stride(1), k_scale.stride(2), v_scale.stride(0), v_scale.stride(1),
      v_scale.stride(2), splits_w, sl2);

  if (splits_w > 1) {
    qsa_decode_i8_merge_kernel<<<dim3(static_cast<unsigned>(rows),
                                      static_cast<unsigned>(G * hkv)),
                                 kQD, 0, st>>>(
        reinterpret_cast<uint16_t*>(out.data_ptr()), wo_ptr, wml_ptr, splits_w,
        out.stride(0), out.stride(1), static_cast<int>(G * hkv));
  }
}

}  // namespace

// out, q: [rows, Hq, 256] bf16 (Hq = G * Hkv, G 12 or 8);
// key_cache / value_cache: int8 [num_blocks, block_size, Hkv, >= 256] views
// (vLLM's packed int8_per_token_head cache, 4-byte aligned rows/strides);
// k_scale / v_scale: fp32 [num_blocks, block_size, Hkv] views;
// indices: [rows, width] int32 request-relative positions, -1 padded;
// block_table: [reqs, max_blocks] int32; token_to_req: [rows] int32 or None.
void qsa_decode_i8(torch::Tensor& out, const torch::Tensor& q,
                   const torch::Tensor& key_cache, const torch::Tensor& value_cache,
                   const torch::Tensor& k_scale, const torch::Tensor& v_scale,
                   const torch::Tensor& indices, const torch::Tensor& block_table,
                   const std::optional<torch::Tensor>& token_to_req) {
  TORCH_CHECK(q.is_cuda() && out.is_cuda() && key_cache.is_cuda() &&
                  value_cache.is_cuda() && k_scale.is_cuda() && v_scale.is_cuda() &&
                  indices.is_cuda() && block_table.is_cuda(),
              "qsa_decode_i8: all tensors must be on CUDA/ROCm");
  TORCH_CHECK(!out.is_alias_of(q), "qsa_decode_i8: out must not alias q");
  TORCH_CHECK(key_cache.scalar_type() == at::kChar &&
                  value_cache.scalar_type() == at::kChar,
              "qsa_decode_i8: int8 K and V caches required");
  TORCH_CHECK(k_scale.scalar_type() == at::kFloat && v_scale.scalar_type() == at::kFloat,
              "qsa_decode_i8: fp32 k_scale and v_scale required");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
              "qsa_decode_i8: bf16 q and out required");
  TORCH_CHECK(indices.scalar_type() == at::kInt && block_table.scalar_type() == at::kInt,
              "qsa_decode_i8: int32 indices and block_table required");
  TORCH_CHECK(q.dim() == 3 && out.sizes() == q.sizes() && q.size(2) == kQD &&
                  q.stride(2) == 1 && out.stride(2) == 1 && q.stride(1) % 8 == 0 &&
                  q.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0,
              "qsa_decode_i8: q / out [rows, Hq, 256], contiguous head_dim, 16-byte aligned q");
  TORCH_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4 &&
                  key_cache.size(0) == value_cache.size(0) &&
                  key_cache.size(1) == value_cache.size(1) &&
                  key_cache.size(1) > 0 &&
                  key_cache.size(2) == value_cache.size(2) &&
                  key_cache.size(3) >= kQD && value_cache.size(3) >= kQD &&
                  key_cache.stride(3) == 1 && value_cache.stride(3) == 1 &&
                  key_cache.stride(2) % 4 == 0 && value_cache.stride(2) % 4 == 0 &&
                  key_cache.stride(1) % 4 == 0 && value_cache.stride(1) % 4 == 0 &&
                  key_cache.stride(0) % 4 == 0 && value_cache.stride(0) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(key_cache.data_ptr()) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(value_cache.data_ptr()) % 4 == 0,
              "qsa_decode_i8: caches [blocks, block_size, Hkv, >= 256], 4-byte aligned");
  const int64_t rows = q.size(0), hkv = key_cache.size(2);
  TORCH_CHECK(hkv > 0 && (q.size(1) == 12 * hkv || q.size(1) == 8 * hkv),
              "qsa_decode_i8: GQA 12 or 8 only, got ", q.size(1), "/", hkv);
  for (const torch::Tensor* s : {&k_scale, &v_scale}) {
    TORCH_CHECK(s->dim() == 3 && s->size(0) == key_cache.size(0) &&
                    s->size(1) == key_cache.size(1) && s->size(2) == hkv,
                "qsa_decode_i8: scales must be fp32 [blocks, block_size, Hkv]");
  }
  TORCH_CHECK(indices.dim() == 2 && indices.size(0) == rows && indices.stride(1) == 1,
              "qsa_decode_i8: indices must be [rows, width] contiguous");
  TORCH_CHECK(block_table.dim() == 2 && block_table.stride(1) == 1,
              "qsa_decode_i8: block_table must be 2-D contiguous");
  const int32_t* t2r = nullptr;
  if (token_to_req.has_value()) {
    TORCH_CHECK(token_to_req->is_cuda() && token_to_req->scalar_type() == at::kInt &&
                    token_to_req->dim() == 1 && token_to_req->size(0) >= rows &&
                    token_to_req->stride(0) == 1,
                "qsa_decode_i8: token_to_req must be CUDA int32 [>= rows]");
    t2r = token_to_req->data_ptr<int32_t>();
  } else {
    TORCH_CHECK(block_table.size(0) == 1,
                "qsa_decode_i8: several requests need token_to_req");
  }
  if (rows == 0) return;
  if (indices.size(1) == 0) {
    out.zero_();
    return;
  }
  const bool g12 = q.size(1) == 12 * hkv;
  if (hkv == 2) {
    if (g12)
      qsa_decode_i8_launch<12, 2>(out, q, key_cache, value_cache, k_scale, v_scale,
                                  indices, block_table, t2r);
    else
      qsa_decode_i8_launch<8, 2>(out, q, key_cache, value_cache, k_scale, v_scale,
                                 indices, block_table, t2r);
  } else {
    if (g12)
      qsa_decode_i8_launch<12, 1>(out, q, key_cache, value_cache, k_scale, v_scale,
                                  indices, block_table, t2r);
    else
      qsa_decode_i8_launch<8, 1>(out, q, key_cache, value_cache, k_scale, v_scale,
                                 indices, block_table, t2r);
  }
}

}  // namespace strix
