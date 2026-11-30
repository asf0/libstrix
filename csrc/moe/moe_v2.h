// SPDX-License-Identifier: GPL-3.0-only
// Shared pieces of the V2 grouped expert GEMMs over vLLM's
// moe_align_block_size layout (moe_gemm_bf16, moe_gemm_w4a16, moe_gemm_w8a16 /
// fp8 / fp8_raw, moe_gemm_w8a8): the per-call V1 / V2 switch of the
// weight-staging kernels, the 16-row fragment liveness that skips tiles holding only
// padding, the occupancy request and the per-NL K-loop dispatch.
//
// moe_align pads each expert's rows to a multiple of BM, so a block can hold
// far fewer valid rows than BM (one extra row per expert measured +27 %
// (bf16) to +70 % (fp8 channel) on a 128-row-per-expert pass); the V2 kernels
// run only the 16-row fragments that hold a valid row.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdlib>

namespace strix {

// The second version of the weight-staging kernels (moe_gemm_w8a16 / fp8 /
// fp8_raw and moe_gemm_w4a16): scale loads that no longer stall the K loop,
// cheaper decode, and 16-row tiles holding only padding skipped. Same results
// bit for bit (see the kernels). Read per call, so one process can time both.
// On by default (2k / 8k prefill in the model:
// gemma-4-26B AWQ +16.6 / +11.5 %, LFM2.5 FP8 +15.3 / +14.1 %, Flint FP8
// +12.3 / +10.8 %, gemma-4-26B FP8 +11.2 / +8.1 %, Qwen3.6 FP8 +6.2 / +6.6 %);
// STRIX_MOE_STAGE_V2=0 runs V1.
inline bool moe_stage_v2_enabled() {
  const char* e = std::getenv("STRIX_MOE_STAGE_V2");
  return !(e && e[0] == '0' && e[1] == '\0');
}

// The V2 kernels' 16-row tile liveness. Rows of a wave's fragments are
// interleaved over the wave rows (fragment i of wave row wm holds block rows
// (i * WAVES_M + wm) * 16 ..+16), so the valid rows of a partly filled block,
// which moe_align writes first, spread over all wave rows instead of all
// landing on wave row 0. Returns how many of this wave row's FM fragments to
// run: one past its last fragment holding a valid row (a scalar). `s_live`
// is LDS for BM / 32 words, `rv` whether block row `tid` is valid (tid < BM);
// the caller's __syncthreads after the call publishes the ballots, and
// moe_live_frags_read reads them back.
template <int BM>
__device__ __forceinline__ void moe_live_ballot(uint32_t* s_live, bool rv, int tid) {
  constexpr int kWords = (BM + 31) / 32;
  const uint32_t bal = __builtin_amdgcn_ballot_w32(rv);  // wave32
  if (tid % 32 == 0 && tid / 32 < kWords) s_live[tid / 32] = bal;
}
template <int BM, int WAVES_M, int FM>
__device__ __forceinline__ int moe_live_frags_read(const uint32_t* s_live, int wm) {
  constexpr int kWords = (BM + 31) / 32;
  uint32_t live = 0;  // bit f: 16-row fragment f holds a valid row
#pragma unroll
  for (int w = 0; w < kWords; ++w) {
    const uint32_t b = s_live[w];
    live |= uint32_t((b & 0xFFFFu) != 0) << (2 * w);
    if (BM >= 32 * w + 32) live |= uint32_t((b >> 16) != 0) << (2 * w + 1);
  }
  int nl = 0;
#pragma unroll
  for (int i = 0; i < FM; ++i)
    if (live >> (i * WAVES_M + wm) & 1u) nl = i + 1;
  return __builtin_amdgcn_readfirstlane(nl);
}

// Waves per SIMD a V2 kernel asks the compiler for (amdgpu_waves_per_eu):
// what its LDS allows on one WGP (128 KiB, 4 SIMDs), at most 12. Without the
// request the scheduler may trade occupancy for ILP (254-256 VGPRs on 128x128,
// one workgroup fewer per WGP); asking for more than the LDS allows would only
// make it spill.
template <int THREADS>
constexpr int moe_v2_waves(int lds_bytes) {
  const int blocks = 131072 / lds_bytes;
  const int waves = blocks * (THREADS / 32) / 4;
  return waves < 1 ? 1 : waves > 12 ? 12 : waves;
}

// Calls f.template operator()<NL>() for the runtime (scalar) NL = nl in
// [0, N]. Each count gets its own straight-line code: no branch per fragment
// inside the K step, so the LDS loads still interleave with the WMMAs.
template <int N, typename F>
__device__ __forceinline__ void moe_with_nl(int nl, F&& f) {
  if constexpr (N > 0) {
    if (nl == N) {
      f.template operator()<N>();
      return;
    }
    moe_with_nl<N - 1>(nl, f);
  } else {
    f.template operator()<0>();
  }
}

}  // namespace strix
