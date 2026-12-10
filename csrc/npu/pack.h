// SPDX-License-Identifier: GPL-3.0-only
// Weight quantization and the chain program's B panels (program.h), and the
// host-side reference of the A layout and of the epilogue.
//
// Weights: one int8 row per output column of the GEMM with one fp32 scale,
//   scale = absmax / 127                       (fp32 division, correctly rounded)
//   code  = clamp(round_half_even(w / scale), -127, 127)
// the rule csrc/npu_gpu/chain_pack_a.hip uses for the activations' rows. The
// scales never reach the NPU: the consumer multiplies column n by scale[n].
//
// Chain B panel layout, 3,072,000 bytes (gemm::pack_b): the int8 code of input
// k (0..2559) for panel column n (0..1199) is at
//   ct = n / 80, col = (ct + 1) / 2, first = col ? 2 * col - 1 : 0,
//   count = col ? 2 : 1, t = ct - first, c = k / 64,
//   first * 204800 + (c * count + t) * 5120
//     + (((n % 80) / 16 * 8 + (k % 64) / 8) * 2 + (n % 16) / 8) * 64 + (k % 8) * 8 + n % 8
// (204800 = 40 chunks x 5120 B: the column tiles of array column col are
// interleaved chunk by chunk). Columns at or past n_live are zero codes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "program.h"

namespace strix::npu {

inline constexpr std::size_t kK = kProgramK;   // GEMM inputs (model hidden size)
inline constexpr std::size_t kChunkK = 64;     // inputs per K chunk
inline constexpr std::size_t kChunks = kK / kChunkK;  // 40
inline constexpr std::size_t kTileN = 80;      // output columns of one core tile
inline constexpr std::size_t kTileCodeBytes = kChunkK * kTileN;  // 5120

inline float bf16_to_f32(std::uint16_t bits) {
  const std::uint32_t u = std::uint32_t{bits} << 16;
  float f;
  __builtin_memcpy(&f, &u, 4);
  return f;
}

// Round to nearest even (NaN stays a quiet NaN).
inline std::uint16_t f32_to_bf16_rne(float f) {
  std::uint32_t u;
  __builtin_memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<std::uint16_t>((u >> 16) | 0x40);
  u += 0x7FFF + ((u >> 16) & 1);
  return static_cast<std::uint16_t>(u >> 16);
}

// Quantizes one weight row of `k` bf16 values into `codes`; returns its scale
// (0 for an all-zero row, whose codes are all 0). NaN quantizes to 0 and does
// not count toward the row maximum; an infinite weight is an error.
float quantize_row(const std::uint16_t* row, std::size_t k, std::int8_t* codes);

// A layer's fused weight, quantized row by row (one row per output column).
struct QuantizedWeight {
  std::size_t n_live = 0;
  std::size_t k = kProgramK;
  std::vector<std::int8_t> codes;  // [n_live][k]
  std::vector<float> scales;       // [n_live]
  // max over columns of sum_k |code|: |C32| <= 127 * this for any int8 activation codes in [-127, 127].
  std::uint64_t max_column_l1 = 0;
};
// Quantizes `[n_live, k]` bf16 (row-major, raw bits) on several threads.
QuantizedWeight quantize_weight(const std::uint16_t* weight, std::size_t n_live,
                                std::size_t k = kProgramK);
// Adopts pre-quantized `[n_live, k]` signed int8 codes and `[n_live]` fp32
// per-channel scales (zero re-quantization loss, e.g. W8A8 checkpoints).
QuantizedWeight quantized_weight_from_i8(const std::int8_t* codes, const float* scales,
                                         std::size_t n_live, std::size_t k = kProgramK);

inline constexpr std::size_t kChainPanelCols = kChainPanelN;
inline constexpr std::size_t kChainPanelBytes = kChainBPanelBytes;  // 3,072,000 at K = 2560
// Packs chain panel `panel` (output columns panel * 1200 ...) from `codes`
// ([n_live][k]). `out` holds chain_b_panel_bytes(k) bytes.
void pack_chain_panel(const std::int8_t* codes, std::size_t n_live, std::size_t panel,
                      std::uint8_t* out, std::size_t k = kProgramK);
std::vector<std::vector<std::uint8_t>> pack_chain_layer(const QuantizedWeight& q, std::size_t panels);
// Byte offset of A[r][k_idx] in a chain program's A argument for `rows` rows (a
// multiple of 16), k_idx < k: the formula of c_api.cpp's header comment.
std::uint64_t chain_a_offset(std::uint32_t rows, std::uint32_t r, std::uint32_t k_idx,
                             std::uint32_t k = kProgramK);
// The chain A argument from `a` ([rows][k] int8 row-major): chain_a_bytes(rows, k)
// bytes, zero where no element lands.
void pack_chain_a(const std::int8_t* a, std::uint32_t rows, std::uint8_t* out,
                  std::uint32_t k = kProgramK);
// The chain epilogue: out[r * n + c] = bf16(((float(c16[r * pitch + c]) * 2^shift) * a_scale[r]) * b_scale[c])
// in fp32, left to right, rounded to nearest even (raw bf16 bits). NaN stays NaN.
void chain_epilogue(const std::int16_t* c16, std::uint32_t rows, std::uint32_t pitch, std::uint32_t n,
                    std::uint32_t shift, const float* a_scale, const float* b_scale, std::uint16_t* out);

// The weight scale of every output column, zero past n_live: b_scale[col] of
// the chain epilogue. `columns` entries.
std::vector<float> column_scales(const QuantizedWeight& q, std::size_t columns);

}  // namespace strix::npu
