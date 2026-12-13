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

}  // namespace strix
