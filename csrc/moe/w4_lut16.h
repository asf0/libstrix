// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <cstdint>

namespace strix {

// 16-level symmetric Lloyd-Max quantizer for N(0, 1) normalized so max(|lut|) == 1.0,
// rounded to exact bfloat16 encodings so offline quantization and HIP decode match bit-for-bit.
inline constexpr uint16_t kLut16Bf16[16] = {
    0xBF80u, 0xBF42u, 0xBF17u, 0xBEE8u, 0xBEACu, 0xBE6Du, 0xBE08u, 0xBD32u,
    0x3D32u, 0x3E08u, 0x3E6Du, 0x3EACu, 0x3EE8u, 0x3F17u, 0x3F42u, 0x3F80u,
};

inline constexpr float kLut16F32[16] = {
    -1.0f,         -0.7578125f,     -0.58984375f,  -0.453125f,
    -0.3359375f,   -0.2314453125f,  -0.1328125f,   -0.04345703125f,
     0.04345703125f, 0.1328125f,     0.2314453125f, 0.3359375f,
     0.453125f,     0.58984375f,     0.7578125f,    1.0f,
};

#if defined(__HIPCC__) || defined(__CUDA_ARCH__)
// Register-only v_perm_b32 decode of 8 offset-binary LUT16 nibbles (4 bytes,
// low nibble = even k, high nibble = odd k) into 4 packed bf16x2 words.
// Exact bit-for-bit match to kLut16Bf16[0..15] with zero memory loads:
//   q >= 8 -> positive, mag_idx = q & 7
//   q <  8 -> negative, mag_idx = (~q) & 7 = (q ^ 7) & 7, sign bit 0x8000
__device__ __forceinline__ void decode_lut16_offset_x8(
    uint32_t word, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
  constexpr uint32_t kHiLo = 0x3E3E3E3Du, kHiHi = 0x3F3F3F3Eu;
  constexpr uint32_t kLoLo = 0xAC6D0832u, kLoHi = 0x804217E8u;
  const uint32_t inv = ~word;
  const uint32_t s_e = inv & 0x08080808u;
  const uint32_t sel_e = (word ^ (s_e - (s_e >> 3))) & 0x07070707u;
  const uint32_t hi_e = __builtin_amdgcn_perm(kHiHi, kHiLo, sel_e) | (s_e << 4);
  const uint32_t lo_e = __builtin_amdgcn_perm(kLoHi, kLoLo, sel_e);
  const uint32_t s_o = inv & 0x80808080u;
  const uint32_t s_o4 = s_o >> 4;
  const uint32_t sel_o = ((word >> 4) ^ (s_o4 - (s_o4 >> 3))) & 0x07070707u;
  const uint32_t hi_o = __builtin_amdgcn_perm(kHiHi, kHiLo, sel_o) | s_o;
  const uint32_t lo_o = __builtin_amdgcn_perm(kLoHi, kLoLo, sel_o);
  const uint32_t e02 = __builtin_amdgcn_perm(hi_e, lo_e, 0x05010400u);
  const uint32_t e46 = __builtin_amdgcn_perm(hi_e, lo_e, 0x07030602u);
  const uint32_t o13 = __builtin_amdgcn_perm(hi_o, lo_o, 0x05010400u);
  const uint32_t o57 = __builtin_amdgcn_perm(hi_o, lo_o, 0x07030602u);
  w0 = __builtin_amdgcn_perm(o13, e02, 0x05040100u);
  w1 = __builtin_amdgcn_perm(o13, e02, 0x07060302u);
  w2 = __builtin_amdgcn_perm(o57, e46, 0x05040100u);
  w3 = __builtin_amdgcn_perm(o57, e46, 0x07060302u);
}
#endif

}  // namespace strix
