// SPDX-License-Identifier: GPL-3.0-only
// strix::npu_chain_epilogue_fused: the epilogues of one bank (one or more
// chains, each over one or more destinations) as one launch, bit for bit the
// sequence of strix::npu_chain_epilogue_ptr calls it replaces.
//
//   npu_chain_epilogue_fused(int[] c_ptrs, int[] c_lens, int[] pitches,
//       int[] shifts, Tensor[] a_scales, Tensor[] b_scales, Tensor(a!)[] outs,
//       int[] tiles, float clamp_scale=0.0) -> ()
//
// Sources s (one per chain): the C arena at c_ptrs[s] (c_lens[s] bytes, int16
// rows of pitches[s]), its shift, per-row a_scales[s] and per-column
// b_scales[s]. Tiles t, kTileInts ints each:
//   (out index, rows, n, c_col, accumulate, first source, source count)
// tile t writes outs[i][r][j] for r < rows, j < n from C column c_col + j of
// each of its sources in order: the first one as npu_chain_epilogue_ptr with
// `accumulate`, every further one as an accumulating call after it,
//   y0 = epi(src0)                      (or bf16 out + epi(src0) when accumulate)
//   bits = bf16_rne(y0)
//   y_k = float(bits) + epi(src_k), bits = bf16_rne(y_k)    k = 1, 2, ...
// epi = ((float(C16) * 2^shift) * a_scale[r]) * b_scale[c_col + j] in fp32,
// left to right, each product rounded (csrc/npu_gpu/chain_epilogue.hip). The
// intermediate bf16 stays in a register instead of a store and a reload: the
// same bits. Tiles must not overlap in memory.
//
// Header-only: the CPU reference (csrc/dispatch/npu_epilogue.cpp) and the HIP
// kernel (csrc/npu_gpu/chain_epilogue_fused.hip) share the checks.
#pragma once

#include <ATen/ATen.h>
#include <c10/util/Exception.h>

#include <cstdint>
#include <vector>

namespace strix::npu_epi {

constexpr int64_t kTileInts = 7;
constexpr int64_t kMaxSources = 8;     // the HIP kernel's argument struct
constexpr int64_t kMaxTiles = 16;
constexpr int64_t kMaxPerTile = 4;     // sources folded into one tile

struct Source {
  const int16_t* c;
  int64_t c_len, pitch, shift;
  const float* a;
  int64_t a_len;
  const float* b;
  int64_t b_len;
};

struct Tile {
  uint16_t* out;
  int64_t ldo, rows, n, c_col;
  bool accumulate;
  int64_t first, count;
};

struct Plan {
  std::vector<Source> src;
  std::vector<Tile> tiles;
  at::Device device{at::kCPU};
};

// Checks the arguments the way npu_chain_epilogue_ptr checks its own, per
// source and tile; throws c10::Error with `who` in front.
inline Plan plan(at::IntArrayRef c_ptrs, at::IntArrayRef c_lens, at::IntArrayRef pitches, at::IntArrayRef shifts,
                 at::TensorList a_scales, at::TensorList b_scales, at::TensorList outs, at::IntArrayRef tiles,
                 const char* who) {
  const auto ns = static_cast<int64_t>(c_ptrs.size());
  TORCH_CHECK(ns > 0 && ns <= kMaxSources, who, ": 1..", kMaxSources, " sources, got ", ns);
  TORCH_CHECK(static_cast<int64_t>(c_lens.size()) == ns && static_cast<int64_t>(pitches.size()) == ns &&
                  static_cast<int64_t>(shifts.size()) == ns && static_cast<int64_t>(a_scales.size()) == ns &&
                  static_cast<int64_t>(b_scales.size()) == ns,
              who, ": c_ptrs, c_lens, pitches, shifts, a_scales and b_scales differ in length");
  TORCH_CHECK(!tiles.empty() && static_cast<int64_t>(tiles.size()) % kTileInts == 0, who, ": tiles holds ",
              kTileInts, " ints per tile");
  const int64_t nt = static_cast<int64_t>(tiles.size()) / kTileInts;
  TORCH_CHECK(nt <= kMaxTiles, who, ": at most ", kMaxTiles, " tiles, got ", nt);
  TORCH_CHECK(!outs.empty(), who, ": no outs");
  Plan p;
  p.device = outs[0].device();
  for (int64_t s = 0; s < ns; ++s) {
    const at::Tensor& a = a_scales[s];
    const at::Tensor& b = b_scales[s];
    TORCH_CHECK(shifts[s] >= 0 && shifts[s] <= 31, who, ": shift ", shifts[s], " outside 0..31");
    TORCH_CHECK(pitches[s] > 0, who, ": pitch ", pitches[s], " must be positive");
    TORCH_CHECK(c_ptrs[s] != 0 && c_ptrs[s] % 2 == 0, who, ": C arena address must be 2-byte aligned");
    TORCH_CHECK(a.device() == p.device && a.scalar_type() == at::kFloat && a.is_contiguous(), who,
                ": a_scale must be a contiguous float32 tensor on the outs' device");
    TORCH_CHECK(b.device() == p.device && b.scalar_type() == at::kFloat && b.is_contiguous(), who,
                ": b_scale must be a contiguous float32 tensor on the outs' device");
    p.src.push_back({reinterpret_cast<const int16_t*>(static_cast<uintptr_t>(c_ptrs[s])), c_lens[s], pitches[s],
                     shifts[s], a.data_ptr<float>(), a.numel(), b.data_ptr<float>(), b.numel()});
  }
  for (int64_t t = 0; t < nt; ++t) {
    const int64_t* v = tiles.data() + t * kTileInts;
    const int64_t oi = v[0], rows = v[1], n = v[2], c_col = v[3], first = v[5], count = v[6];
    TORCH_CHECK(oi >= 0 && oi < static_cast<int64_t>(outs.size()), who, ": tile ", t, " names out ", oi);
    const at::Tensor& o = outs[oi];
    TORCH_CHECK(o.device() == p.device && o.scalar_type() == at::kBFloat16 && o.dim() == 2 && o.stride(1) == 1,
                who, ": out must be a bf16 2-D tensor with unit column stride");
    TORCH_CHECK(rows >= 0 && rows <= 65536 && n >= 0 && c_col >= 0, who,
                ": need 0 <= rows <= 65536, n >= 0, c_col >= 0 (tile ", t, ")");
    TORCH_CHECK(rows <= o.size(0) && n <= o.size(1), who, ": tile ", t, " of ", rows, " x ", n, " outside out ",
                o.sizes());
    TORCH_CHECK(count >= 1 && count <= kMaxPerTile && first >= 0 && first + count <= ns, who, ": tile ", t,
                " folds sources ", first, "..", first + count - 1, " of ", ns, " (1..", kMaxPerTile, " per tile)");
    for (int64_t s = first; s < first + count; ++s) {
      const Source& q = p.src[s];
      TORCH_CHECK(c_col + n <= q.pitch, who, ": c_col + n = ", c_col + n, " past pitch ", q.pitch);
      TORCH_CHECK(q.a_len >= rows && q.b_len >= c_col + n, who, ": a_scale needs >= rows, b_scale >= c_col + n");
      TORCH_CHECK(rows == 0 || n == 0 || q.c_len >= ((rows - 1) * q.pitch + c_col + n) * 2, who, ": C arena of ",
                  q.c_len, " bytes is smaller than rows x pitch int16");
    }
    p.tiles.push_back({reinterpret_cast<uint16_t*>(o.data_ptr()), o.stride(0), rows, n, c_col, v[4] != 0, first,
                       count});
  }
  return p;
}

}  // namespace strix::npu_epi
