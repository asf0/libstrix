// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "../strix_common.h"

namespace strix {

// Triton's ocml log1p of a in [0, 1] (the IR of _rda_value_scale_kernel,
// SSA values %33 .. %146), with the fmas as written. The products are left
// to the build's -ffp-contract=fast, which fuses them into the adds that use
// them as Triton's fp fusion does (rounding each product on its own instead
// is a few ulps off).
__device__ __forceinline__ float rda_log1p(float a) {
  const float s34 = a + 1.0f;
  const float s35 = s34 + -1.0f;
  const float s36 = s35 - s34;
  const float s37 = s36 + 1.0f;
  const float s38 = a - s35;
  const float s39 = s38 + s37;
  // frexp of s34 in [1, 2] (normal): the f64 and f32 exponents agree.
  const int e42 = __builtin_amdgcn_frexp_expf(s34);
  const float m44 = __builtin_amdgcn_frexp_mantf(s34);
  const int s47 = e42 - (m44 < __uint_as_float(0x3F2AAAABu) ? 1 : 0);
  const float s48 = static_cast<float>(s47);
  const float kLn2Hi = __uint_as_float(0x3F317218u), kLn2Lo = __uint_as_float(0xB102E308u);
  const float s49 = s48 * kLn2Hi;
  const float s51 = __builtin_fmaf(s48, kLn2Hi, -s49);
  const float s52 = __builtin_fmaf(s48, kLn2Lo, s51);
  const float s54 = __builtin_ldexpf(s34, -s47);
  const float s55 = s54 + -1.0f;
  const float s56 = __builtin_ldexpf(s39, -s47);
  const float s57 = s55 + 1.0f;
  const float s58 = s54 - s57;
  const float s59 = s56 + s58;
  const float s60 = s55 + s59;
  const float s61 = s54 + 1.0f;
  const float s62 = s61 + -1.0f;
  const float s63 = s54 - s62;
  const float s64 = s56 + s63;
  const float s65 = s61 + s64;
  const float s66 = __builtin_amdgcn_rcpf(s65);
  const float s67 = s60 * s66;
  const float s68 = s65 * s67;
  const float s69 = s61 - s65;
  const float s70 = s64 + s69;
  const float s72 = __builtin_fmaf(s67, s65, -s68);
  const float s73 = __builtin_fmaf(s67, s70, s72);
  const float s74 = s68 + s73;
  const float s75 = s60 - s74;
  const float s76 = s55 - s60;
  const float s77 = s59 + s76;
  const float s78 = s60 - s75;
  const float s79 = s78 - s74;
  const float s80 = s77 + s79;
  const float s81 = s74 - s68;
  const float s82 = s81 - s73;
  const float s83 = s82 + s80;
  const float s84 = s75 + s83;
  const float s85 = s66 * s84;
  const float s86 = s67 + s85;
  const float s87 = s86 - s67;
  const float s88 = s85 - s87;
  const float s89 = s65 * s85;
  const float s91 = __builtin_fmaf(s85, s65, -s89);
  const float s92 = __builtin_fmaf(s85, s70, s91);
  const float s93 = s89 + s92;
  const float s94 = s84 - s93;
  const float s95 = s75 - s84;
  const float s96 = s83 + s95;
  const float s97 = s84 - s94;
  const float s98 = s97 - s93;
  const float s99 = s96 + s98;
  const float s100 = s93 - s89;
  const float s101 = s100 - s92;
  const float s102 = s101 + s99;
  const float s103 = s94 + s102;
  const float s104 = s66 * s103;
  const float s105 = s88 + s104;
  const float s106 = s86 + s105;
  const float s107 = s106 * s106;
  const float s108 =
      __builtin_fmaf(s107, __uint_as_float(0x3E9B6DACu), __uint_as_float(0x3ECC95A3u));
  const float s109 = __builtin_fmaf(s107, s108, __uint_as_float(0x3F2AAADAu));
  const float s110 = s106 - s86;
  const float s111 = s105 - s110;
  const float s112 = s49 + s52;
  const float s113 = s112 - s49;
  const float s114 = s52 - s113;
  const float s115 = s106 * 2.0f;
  const float s116 = s111 * 2.0f;
  const float s117 = s106 * s107;
  const float s118 = s117 * s109;
  const float s119 = s115 + s118;
  const float s120 = s119 - s115;
  const float s121 = s118 - s120;
  const float s122 = s116 + s121;
  const float s123 = s119 + s122;
  const float s124 = s123 - s119;
  const float s125 = s122 - s124;
  const float s126 = s112 + s123;
  const float s127 = s126 - s112;
  const float s128 = s126 - s127;
  const float s129 = s112 - s128;
  const float s130 = s123 - s127;
  const float s131 = s130 + s129;
  const float s132 = s114 + s125;
  const float s133 = s132 - s114;
  const float s134 = s132 - s133;
  const float s135 = s114 - s134;
  const float s136 = s125 - s133;
  const float s137 = s136 + s135;
  const float s138 = s132 + s131;
  const float s139 = s126 + s138;
  const float s140 = s139 - s126;
  const float s141 = s138 - s140;
  const float s142 = s137 + s141;
  const float s143 = s139 + s142;
  return __builtin_fabsf(a) < __uint_as_float(0x33800000u) ? a : s143;
}

__device__ __forceinline__ float rda_log_sigmoid(float x) {
  return __builtin_fminf(x, 0.0f) - rda_log1p(triton_expf(-__builtin_fabsf(x)));
}

__device__ __forceinline__ float rda_value_scale_f32(float bv, float wv) {
  return triton_expf(__fsub_rn(rda_log_sigmoid(__fadd_rn(bv, wv)), rda_log_sigmoid(bv)));
}

}  // namespace strix
