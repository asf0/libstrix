// SPDX-License-Identifier: MIT AND Apache-2.0 WITH LLVM-exception
// Derived from Triton (MIT, Copyright Triton contributors), ROCm Device
// Libraries OCML (MIT/NCSA, Copyright Advanced Micro Devices, Inc.), and
// LLVM AMDGPU lowering (Apache-2.0 WITH LLVM-exception).
// fp32 exp / log / log1p as Triton 3.8 compiles `tldevice.exp`, `tldevice.log`
// and `tldevice.log1p` for gfx1151, operation for operation, so HIP code that
// must match a Triton kernel bitwise can call these.
//
// HIP's ocml (the ROCm device libs, ROCm's LLVM) does not give the same bits:
// Triton links its own ocml.bc and lowers llvm.exp.f32 / llvm.log.f32 with its
// own LLVM (exp reduces the argument as fma(x, log2e, -rint(x * log2e)) where
// ROCm's LLVM subtracts the rounded product). Measured on gfx1151 over 4M
// normal(0, 4) inputs: __ocml_exp_f32 differs from tldevice.exp in 54 %,
// __ocml_log_f32 in 32 %, log1p(exp(-|x|)) in 60 %.
//
// Transcribed from the gfx1151 code Triton generates for those calls with
// enable_fp_fusion on (its default, and what the port's routing kernels use):
// the LLVM IR of llvm.exp.f32 / llvm.log.f32 and of Triton's ocml log1p, plus
// the fmul + fadd pairs Triton's backend fused into one fma ("fused" below;
// fusions with a product by 2 are exact either way and kept as written).
// Contraction is off here so nothing else is fused.
// Checked bitwise against Triton 3.8 on gfx1151 over 29M inputs (normal at
// scales 1e-6..100, with inf, nan, +-0, -1 and denormals): exp, log, log1p,
// log1p(exp(-|x|)), log-sigmoid and the sigmoid with div_rn all 0 differences.
// tests/test_inkling_moe_gpu.py (test_route_matches_port) checks the routing
// weights built from them. A Triton upgrade can change the bits: rerun it.
#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace strix {
namespace triton_math {

#pragma clang fp contract(off)

__device__ __forceinline__ float exp_f32(float x) {
  const float kLog2e = __uint_as_float(0x3fb8aa3bu);
  const float kLog2eLo = __uint_as_float(0x32a5705fu);
  const float ph = x * kLog2e;
  float pl = __builtin_fmaf(x, kLog2e, -ph);
  pl = __builtin_fmaf(x, kLog2eLo, pl);
  const float e = __builtin_rintf(ph);
  const float a = __builtin_fmaf(x, kLog2e, -e) + pl;
  float r = __builtin_ldexpf(__builtin_amdgcn_exp2f(a), (int)e);
  r = (x < __uint_as_float(0xc2ce8ed0u)) ? 0.0f : r;
  r = (x > __uint_as_float(0x42b17218u)) ? __uint_as_float(0x7f800000u) : r;
  return r;
}

__device__ __forceinline__ float log_f32(float x) {
  const bool small = x < __uint_as_float(0x00800000u);
  const float y = x * (small ? __uint_as_float(0x4f800000u) : 1.0f);
  const float l = __builtin_amdgcn_logf(y);
  const float kLn2 = __uint_as_float(0x3f317217u);
  const float p = l * kLn2;
  float r = __builtin_fmaf(kLn2, l, -p);
  r = __builtin_fmaf(l, __uint_as_float(0x3377d1cfu), r);
  r = __builtin_fmaf(kLn2, l, r);
  r = (__builtin_fabsf(l) < __uint_as_float(0x7f800000u)) ? r : l;
  return r - (small ? __uint_as_float(0x41b17218u) : 0.0f);
}

__device__ __forceinline__ float log1p_f32(float v10) {
  const float v11 = __builtin_fabsf(v10);
  const bool v12 = v11 < __uint_as_float(0x33800000u);
  const bool v13 = v10 == -1.0f;
  const bool v14 = v10 < -1.0f;
  const bool v15 = v10 == __uint_as_float(0x7f800000u);
  const float v16 = v10 + 1.0f;
  const int v19 = __builtin_amdgcn_frexp_exp((double)v16);
  const float v21 = __builtin_amdgcn_frexp_mantf(v16);
  const int v24 = v19 + ((v21 < __uint_as_float(0x3f2aaaabu)) ? -1 : 0);
  const float v25 = (float)v24;
  const float v26 = v25 * __uint_as_float(0x3f317218u);
  const float v28 = __builtin_fmaf(v25, __uint_as_float(0x3f317218u), -v26);
  const float v29 = __builtin_fmaf(v25, __uint_as_float(0xb102e308u), v28);
  const float v30 = __builtin_fmaf(v25, __uint_as_float(0x3f317218u), v29);  // fused
  const int v31 = -v24;
  const float v32 = __builtin_ldexpf(v16, v31);
  const float v33 = v32 + -1.0f;
  const float v34 = v16 + -1.0f;
  const float v35 = v10 - v34;
  const float v36 = v34 - v16;
  const float v37 = v36 + 1.0f;
  const float v38 = v35 + v37;
  const float v39 = __builtin_ldexpf(v38, v31);
  const float v40 = v33 + 1.0f;
  const float v41 = v32 - v40;
  const float v42 = v39 + v41;
  const float v43 = v33 + v42;
  const float v44 = v32 + 1.0f;
  const float v45 = v44 + -1.0f;
  const float v46 = v32 - v45;
  const float v47 = v39 + v46;
  const float v48 = v44 + v47;
  const float v49 = __builtin_amdgcn_rcpf(v48);
  const float v50 = v43 * v49;
  const float v51 = v48 * v50;
  const float v52 = v48 - v44;
  const float v53 = v47 - v52;
  const float v55 = __builtin_fmaf(v50, v48, -v51);
  const float v56 = __builtin_fmaf(v50, v53, v55);
  const float v57 = __builtin_fmaf(v48, v50, v56);  // fused
  const float v58 = v43 - v57;
  const float v59 = v43 - v33;
  const float v60 = v42 - v59;
  const float v61 = v43 - v58;
  const float v62 = v61 - v57;
  const float v63 = v60 + v62;
  const float v64 = __builtin_fmaf(-v48, v50, v57);  // fused
  const float v65 = v64 - v56;
  const float v66 = v65 + v63;
  const float v67 = v58 + v66;
  const float v68 = v49 * v67;
  const float v69 = __builtin_fmaf(v43, v49, v68);  // fused (v50 = v43 * v49)
  const float v70 = __builtin_fmaf(-v43, v49, v69);  // fused
  const float v71 = __builtin_fmaf(v49, v67, -v70);  // fused (v68 = v49 * v67)
  const float v72 = v48 * v68;
  const float v74 = __builtin_fmaf(v68, v48, -v72);
  const float v75 = __builtin_fmaf(v68, v53, v74);
  const float v76 = __builtin_fmaf(v48, v68, v75);  // fused
  const float v77 = v67 - v76;
  const float v78 = v58 - v67;
  const float v79 = v66 + v78;
  const float v80 = v67 - v77;
  const float v81 = v80 - v76;
  const float v82 = v79 + v81;
  const float v83 = __builtin_fmaf(-v48, v68, v76);  // fused
  const float v84 = v83 - v75;
  const float v85 = v84 + v82;
  const float v86 = v77 + v85;
  const float v87 = v49 * v86;
  const float v88 = __builtin_fmaf(v49, v86, v71);  // fused (v87 = v49 * v86)
  const float v89 = v69 + v88;
  const float v90 = v89 * 2.0f;
  const float v91 = v89 * v89;
  const float v92 = v89 * v91;
  // llvm.fmuladd: fused on gfx1151 (s_fmaak_f32 in Triton's code).
  const float v93 = __builtin_fmaf(v91, __uint_as_float(0x3e9b6dacu), __uint_as_float(0x3ecc95a3u));
  const float v94 = __builtin_fmaf(v91, v93, __uint_as_float(0x3f2aaadau));
  const float v95 = v92 * v94;
  const float v96 = v90 + v95;
  const float v97 = v89 - v69;
  const float v98 = v88 - v97;
  const float v99 = v98 * 2.0f;
  const float v100 = v96 - v90;
  const float v101 = __builtin_fmaf(v92, v94, -v100);  // fused (v95 = v92 * v94)
  const float v102 = v99 + v101;
  const float v103 = v96 + v102;
  const float v104 = v30 + v103;
  const float v105 = __builtin_fmaf(v25, -__uint_as_float(0x3f317218u), v30);  // fused
  const float v106 = v29 - v105;
  const float v107 = v103 - v96;
  const float v108 = v102 - v107;
  const float v109 = v106 + v108;
  const float v110 = v104 - v30;
  const float v111 = v103 - v110;
  const float v112 = v104 - v110;
  const float v113 = v30 - v112;
  const float v114 = v111 + v113;
  const float v115 = v109 + v114;
  const float v116 = v104 + v115;
  const float v117 = v109 - v106;
  const float v118 = v108 - v117;
  const float v119 = v109 - v117;
  const float v120 = v106 - v119;
  const float v121 = v118 + v120;
  const float v122 = v116 - v104;
  const float v123 = v115 - v122;
  const float v124 = v121 + v123;
  const float v125 = v116 + v124;
  float r = v15 ? __uint_as_float(0x7f800000u) : v125;
  r = v14 ? __uint_as_float(0x7fc00000u) : r;
  r = v13 ? __uint_as_float(0xff800000u) : r;
  return v12 ? v10 : r;
}

#pragma clang fp contract(fast)

}  // namespace triton_math
}  // namespace strix
