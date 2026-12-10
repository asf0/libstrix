// SPDX-License-Identifier: GPL-3.0-only
// Inkling 2 Mini expert GEMV (decode, verify and small batches: routing tiles
// of <= 16 rows), NVFP4 or MXFP8, with the SwiGLU or the fused combine in the
// epilogue (inkling_moe_gemv.h). Replaces the Triton `_mxfp8_gemv_kernel`,
// `_nvfp4_gemv_tile_kernel` and (MXFP8 decode) `_mxfp8_bmm_bf16_kernel` +
// `_situ_bf16_kernel` of python/strix_vllm/inkling2_moe.py; NVFP4 is
// nvfp4_moe_gemv's arithmetic plus the combine epilogue.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "inkling_moe_gemv.h"

namespace strix {
namespace {

using namespace strix::inkling;

template <bool MXFP8, bool SWIGLU, bool COMBINE>
__global__ __launch_bounds__(kGemvThreads) void inkling_moe_gemv_kernel(GemvArgs a) {
  __shared__ GemvLds lds;
  __shared__ int last;
  gemv_item<MXFP8, SWIGLU, COMBINE>(a, blockIdx.x, blockIdx.y, lds, last);
}

}  // namespace

void inkling_moe_gemv(torch::Tensor& out, const torch::Tensor& act, const torch::Tensor& weight,
                      const torch::Tensor& scales, const std::optional<torch::Tensor>& amax,
                      const std::optional<torch::Tensor>& denominator, const torch::Tensor& tiles,
                      int64_t max_ctas, int64_t tile_rows,
                      const std::optional<torch::Tensor>& gammas, double gate_cap,
                      double up_cap, const std::optional<torch::Tensor>& row_token,
                      const std::optional<torch::Tensor>& src2dst,
                      const std::optional<torch::Tensor>& comb_out,
                      const std::optional<torch::Tensor>& ws, int64_t topk) {
  TORCH_CHECK(act.scalar_type() == at::kBFloat16 && act.is_contiguous(), "act: contiguous bf16");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous(), "out: contiguous bf16");
  TORCH_CHECK(weight.element_size() == 1 && weight.dim() == 3 && weight.is_contiguous(),
              "weight: contiguous [E, N, K/2] u8 (NVFP4, pre-tiled) or [E, N, K] e4m3 (MXFP8)");
  TORCH_CHECK(scales.element_size() == 1 && scales.is_contiguous(), "scales: 1-byte");
  TORCH_CHECK(tiles.scalar_type() == at::kInt, "tiles: int32");
  TORCH_CHECK(tile_rows <= kGemvRows, "tile_rows must be <= 16");
  // NVFP4 codes are uint8 (two per byte), MXFP8 weights e4m3.
  const bool mxfp8 = weight.scalar_type() != at::kByte;
  const int64_t n = weight.size(1);
  const int64_t k = mxfp8 ? weight.size(2) : weight.size(2) * 2;
  TORCH_CHECK(n % 128 == 0 && k % 64 == 0, "N % 128 and K % 64 must be 0");
  if (mxfp8) {
    TORCH_CHECK(scales.size(-1) * 32 == k, "MXFP8 scales: e8m0 [E, N, K/32]");
  } else {
    TORCH_CHECK(amax && denominator && amax->scalar_type() == at::kFloat &&
                    denominator->scalar_type() == at::kFloat,
                "NVFP4: amax / denominator fp32");
  }
  const bool swiglu = gammas.has_value();
  const bool combine = comb_out.has_value();
  TORCH_CHECK(!(swiglu && combine), "the combine epilogue is w2's (no gammas)");
  TORCH_CHECK(act.size(1) == k && out.size(1) == (swiglu ? n / 2 : n), "shape mismatch");
  TORCH_CHECK(out.size(0) >= max_ctas * tile_rows, "out rows < max_ctas * tile_rows");
  if (row_token) {
    TORCH_CHECK(row_token->scalar_type() == at::kInt && row_token->is_contiguous() &&
                    row_token->numel() >= max_ctas * tile_rows,
                "row_token: contiguous int32 [rows]");
  } else {
    TORCH_CHECK(act.size(0) >= max_ctas * tile_rows, "act rows < max_ctas * tile_rows");
  }
  if (swiglu) {
    TORCH_CHECK(gammas->scalar_type() == at::kFloat && gammas->is_contiguous() &&
                    gammas->numel() >= max_ctas * tile_rows,
                "gammas: contiguous fp32 [rows]");
  }
  GemvArgs a{};
  a.act = reinterpret_cast<const uint16_t*>(act.data_ptr());
  a.row_token = row_token ? row_token->data_ptr<int32_t>() : nullptr;
  a.weight = weight.data_ptr();
  a.scales = scales.data_ptr();
  a.amax = mxfp8 ? nullptr : amax->data_ptr<float>();
  a.denominator = mxfp8 ? nullptr : denominator->data_ptr<float>();
  a.tiles = tiles.data_ptr<int32_t>();
  a.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  a.gammas = swiglu ? gammas->data_ptr<float>() : nullptr;
  a.gate_cap = float(gate_cap);
  a.up_cap = float(up_cap);
  a.max_ctas = int(max_ctas);
  a.tile_rows = int(tile_rows);
  a.n = int(n);
  a.k = int(k);
  if (combine) {
    TORCH_CHECK(src2dst && ws, "combine: src2dst and the zeroed workspace");
    TORCH_CHECK(comb_out->scalar_type() == at::kBFloat16 && comb_out->is_contiguous() &&
                    comb_out->size(1) == n,
                "comb_out: contiguous bf16 [T, N]");
    TORCH_CHECK(src2dst->scalar_type() == at::kInt && src2dst->numel() == comb_out->size(0) * topk,
                "src2dst: int32 [T * topk]");
    TORCH_CHECK(ws->scalar_type() == at::kInt && ws->numel() >= kWsInts && n / 128 <= kMaxNBlocks,
                "ws: int32 [1024]");
    TORCH_CHECK(topk <= kMaxTopk, "topk <= 8");
    a.src2dst = src2dst->data_ptr<int32_t>();
    a.comb_out = reinterpret_cast<uint16_t*>(comb_out->data_ptr());
    a.comb_count = ws->data_ptr<int>() + kWsCombine;
    a.t = int(comb_out->size(0));
    a.topk = int(topk);
  }
  auto stream = at::hip::getCurrentHIPStream();
  const dim3 grid(max_ctas, n / 128);
  auto go = [&](auto kernel) { hipLaunchKernelGGL(kernel, grid, dim3(kGemvThreads), 0, stream, a); };
  if (mxfp8) {
    if (swiglu) go(inkling_moe_gemv_kernel<true, true, false>);
    else if (combine) go(inkling_moe_gemv_kernel<true, false, true>);
    else go(inkling_moe_gemv_kernel<true, false, false>);
  } else {
    if (swiglu) go(inkling_moe_gemv_kernel<false, true, false>);
    else if (combine) go(inkling_moe_gemv_kernel<false, false, true>);
    else go(inkling_moe_gemv_kernel<false, false, false>);
  }
}

}  // namespace strix
