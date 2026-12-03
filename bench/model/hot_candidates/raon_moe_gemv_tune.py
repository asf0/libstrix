# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini 1-token MoE: the expert-path gate of raon_moe_gate.py (plain
decode on the Triton GEMVs) plus launch parameters of those GEMVs
(`raon1_mini_kernels._raon_expert_gemv_kernel`; the image's expert_gemv
launches 32 rows x 2 warps, K steps of 128 for w13 and 64 for w2). The
1-token MoE takes 295 us per layer against a 213 us weight-read floor
(round 5, bench/kernels/raon1_moe.py), x 24 MoE layers per step.

    --sweep 'bench/model/hot_candidates/raon_moe_gemv_tune.py:bn13=32|64,warps13=2|4'
    --sweep 'bench/model/hot_candidates/raon_moe_gemv_tune.py:bn2=16|32|64,warps2=1|2|4'

bk13 must divide 2,560 (64, 128, 256, 512), bk2 1,088 (32, 64). Changing a
K step reorders the fp32 sums (divergent arms need --allow-divergence); the
row tile and warp count do not change a row's sum order in the source, but
Triton's reduction layout may.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raon_moe_gate

PARAMS = {"bn13": 32, "bk13": 128, "warps13": 2, "bn2": 32, "bk2": 64, "warps2": 2,
          "decode_max": 16, "verify_max": 8}


def patch(bn13=32, bk13=128, warps13=2, bn2=32, bk2=64, warps2=2, decode_max=16,
          verify_max=8):
    import torch
    from strix_vllm import raon1_mini_kernels as K

    for name, k, bk in (("bk13", 2560, bk13), ("bk2", 1088, bk2)):
        if k % int(bk):
            raise ValueError(f"raon_moe_gemv_tune: {name}={bk} does not divide K {k}")
    orig = K.expert_gemv

    def expert_gemv(act, ids, weight, weight_scale, topk, gather, caps=None):
        _, n, k = weight.shape
        w13 = caps is not None
        bn, bk, warps = (bn13, bk13, warps13) if w13 else (bn2, bk2, warps2)
        if n % bn or k % bk:
            return orig(act, ids, weight, weight_scale, topk, gather, caps)
        out = torch.empty(
            (ids.numel(), n // 2 if w13 else n), dtype=torch.bfloat16, device=act.device
        )
        gate_cap, up_cap = caps if w13 else (4.0, 25.0)
        K._raon_expert_gemv_kernel[(n // bn, ids.numel())](
            act, ids, weight, weight_scale.view(torch.uint8), out,
            N=n, K=k, TOPK=topk, BN=int(bn), BK=int(bk), GATHER=gather, SITU=w13,
            GATE_CAP=float(gate_cap), UP_CAP=float(up_cap), num_warps=int(warps),
        )
        return out

    undo_gate = raon_moe_gate.patch(decode_max=decode_max, verify_max=verify_max)
    K.expert_gemv = expert_gemv

    def undo() -> None:
        K.expert_gemv = orig
        undo_gate()

    return undo
