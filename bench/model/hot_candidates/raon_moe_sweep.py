# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini MoE on HIP (P4 T2) in a live engine: the opt-in paths of
strix_vllm.models.raon1.mini switched on for the arm, plus the sweep's grid and
compile-time knobs. Needs an image built from this branch (the ops
strix::raon_moe_decode / raon_moe_sweep / raon_route_bf16 /
raon_combine_bf16 / raon_rda_* are compiled into its _C.so).

Switches (0 / 1), the STRIX_ENABLE names they stand for:
  sweep          raon1_moe_sweep: route + routed experts + combine as
                 strix::raon_moe_decode, the experts on the persistent sweep.
                 On by default now: sweep=0 turns it off for the arm (the
                 Triton GEMVs / raon_moe_mxfp8_decode), sweep=1 alone is
                 the baseline
  shared_stream  raon1_shared_stream: the shared expert on vLLM's aux stream
  grouped        raon1_verify_grouped: verify batches of > 8 tokens run w13
                 16 slots of an expert per pass (w2 stays at 4)
  route, combine, rda
                 raon1_route_hip, raon1_combine_hip, raon1_rda_hip: the
                 bitwise HIP twins of the Triton route / combine / RDA scales
                 on the existing paths (with sweep=0). On by default now, so
                 these arms only differ from a baseline run with
                 STRIX_DISABLE=<name>

Grid (an Override of strix::raon_moe_sweep_cfg at CompositeExplicitAutograd,
which raon_moe_decode and the aux-stream path both call through the
dispatcher): blocks (absolute) or per_cu (workgroups per CU), k13 (w13 K
chunk: 40 / 20 / 10 / 8 / 4 / 2 K tiles; capped per call at what the pass
width fits in LDS: 40 at tb <= 2, 20 at tb <= 8, 10 at 16), k2 (w2: 17). None keeps the built-in policy
(2 per CU; k13 4 up to 8 slots, past that 40 at a pass width <= 2; k2 17).

lib: a side library of strix::raon_moe_sweep from hot_hip_build.py with
compile-time knobs (csrc/moe/raon_moe_sweep.hip): RAON_SWEEP_NT=1
(nontemporal weight loads), RAON_SWEEP_ORDER=1 (round-robin units),
RAON_SWEEP_D13=<n> (w13 loads in flight per wave: the largest divisor of a
unit's loads up to n, 8 at k13 4), RAON_SWEEP_PROBE=1 (loads only, wrong
outputs: timing of the access pattern, needs --allow-divergence).

    python bench/model/hot_hip_build.py --op raon_moe_sweep -D RAON_SWEEP_NT=1
    --arm nosw=bench/model/hot_candidates/raon_moe_sweep.py:sweep=0
    --arm sws=bench/model/hot_candidates/raon_moe_sweep.py:shared_stream=1
    --sweep 'bench/model/hot_candidates/raon_moe_sweep.py:k13=2|4|8|10,per_cu=1|2|3'
    --arm nt=bench/model/hot_candidates/raon_moe_sweep.py:lib=/work/profiles/hot-ab/hip/<lib>.so
    --arm small=bench/model/hot_candidates/raon_moe_sweep.py:sweep=0,route=1,combine=1,rda=1

Arithmetic: route, combine and the RDA scales give the Triton kernels'
bits; the sweep gives raon_moe_mxfp8_decode's ktile bits with the whole K
and another fp32 order with split K, so sweep arms can diverge from a
Triton-GEMV baseline at near-ties (--allow-divergence); k13 / per_cu / tb
arms among themselves keep the same bits for a given k13.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Raon-1-mini's target model is not torch-compiled (only a DFlash 2 draft
# is): the patched functions run outside any compiled region, so a recapture
# swaps them (hot_swap_ext refuses the swap if torch.compile traced one).
RECAPTURE_ONLY = True

PARAMS = {"sweep": 1, "shared_stream": 0, "grouped": 0, "route": 0, "combine": 0, "rda": 0,
          "blocks": None, "per_cu": None, "k13": None, "k2": None, "lib": None}
K13 = {40, 20, 10, 8, 4, 2}
# Which ops a step reaches depends on the switches and the batch.
REACH_OPTIONAL = {
    "strix::raon_moe_sweep_cfg": "only with sweep=1 and a grid parameter",
}


def patch(sweep=1, shared_stream=0, grouped=0, route=0, combine=0, rda=0, blocks=None,
          per_cu=None, k13=None, k2=None, lib=None):
    from hot_swap_ext import counted
    from strix_vllm.models.raon1 import kernels as K

    names = {
        "raon1_moe_sweep": sweep, "raon1_shared_stream": shared_stream,
        "raon1_verify_grouped": grouped, "raon1_route_hip": route,
        "raon1_combine_hip": combine, "raon1_rda_hip": rda,
    }
    on = frozenset(n for n, v in names.items() if int(v or 0))
    sweep_on = "raon1_moe_sweep" in on
    if sweep_on and on == {"raon1_moe_sweep"} and all(
        v is None for v in (blocks, per_cu, k13, k2, lib)
    ):
        raise ValueError(
            "raon_moe_sweep: raon1_moe_sweep is on by default, so this arm is the "
            "baseline (sweep=0 turns it off)"
        )
    if k13 is not None and int(k13) not in K13:
        raise ValueError(f"raon_moe_sweep: k13={k13}, take one of {sorted(K13)}")
    if k2 is not None and int(k2) != 17:
        raise ValueError("raon_moe_sweep: k2 must be 17 (w2 has 17 K tiles)")
    for op in ("raon_moe_decode", "raon_moe_sweep", "raon_route_bf16", "raon_combine_bf16"):
        if not K._has_op(op):
            raise RuntimeError(f"raon_moe_sweep: strix::{op} missing (an image from p4-t2?)")
    undos = []

    if lib:
        from _hip import make_patch

        if not str(Path(lib).name).startswith("raon_moe_sweep"):
            raise ValueError(f"raon_moe_sweep: lib {lib} is not a raon_moe_sweep build")
        undos.append(make_patch(lib)())

    if any(v is not None for v in (blocks, per_cu, k13, k2)):
        from _override import Override

        def cfg(orig, slots, tb, cu_count, situ):
            b, k = orig(slots, tb, cu_count, situ)
            if blocks is not None:
                b = int(blocks)
            elif per_cu is not None:
                b = int(per_cu) * max(int(cu_count), 1)
            if situ and k13 is not None:
                # the largest K chunk the pass width fits in LDS (the kernel
                # refuses the rest): 40 at tb <= 2, 20 at <= 8, 10 at 16
                k = min(int(k13), 40 if tb <= 2 else 20 if tb <= 8 else 10)
            if not situ and k2 is not None:
                k = int(k2)
            return [int(b), int(k)]

        ov = Override("strix", "CompositeExplicitAutograd")
        ov.wrap("raon_moe_sweep_cfg", cfg)
        undos.append(ov.undo)

    orig_opt_in = K.opt_in

    def opt_in(name: str) -> bool:
        if name == "raon1_moe_sweep":
            return sweep_on
        return name in on or orig_opt_in(name)

    K.opt_in = counted(opt_in, name="raon1_mini_kernels.opt_in (raon_moe_sweep)")

    def undo() -> None:
        K.opt_in = orig_opt_in
        for u in reversed(undos):  # inner Override first
            u()

    return undo
