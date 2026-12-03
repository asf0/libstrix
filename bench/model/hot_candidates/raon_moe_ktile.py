# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini routed experts in the ktile layout (strix_vllm/
raon1_moe_layout.py), measured in a live engine without an image build: the
candidate repacks every Raon1MiniExperts' w13 / w2 in place (rows -> each
128-row x 64-byte tile contiguous) and swaps all of their consumers at once,
so nothing reads the old layout while the arm is in:

- `strix::raon_moe_mxfp8_wmma` (prefill) -> side library `moe` (this
  checkout's csrc/moe/raon_moe_mxfp8_wmma.hip: reads the 5-D ktile view);
- `strix::raon_moe_mxfp8_decode` (decode / verify) -> side library `dec`
  (csrc/moe/raon_moe_mxfp8_decode.hip: the ktile kernel);
- the Triton GEMVs (`raon1_mini_kernels.expert_gemv`, `expert_mxfp8`,
  `expert_tb`) -> this checkout's (KTILE pointer math, the same sums);
- `Raon1MiniMoE.forward` / the image's `raon1_mini.moe_forward` and
  `raon1_mini._routed_layout` -> this checkout's raon1_mini / raon1_prefill
  (5-D views, token tiles >= 64 past the decode paths, the ktile gate).

undo puts the weights back in rows first, then every function and op.

    python bench/model/hot_hip_build.py --op raon_moe_mxfp8_wmma
    python bench/model/hot_hip_build.py --op raon_moe_mxfp8_decode
    --arm kt=bench/model/hot_candidates/raon_moe_ktile.py:moe=/work/.../raon_moe_mxfp8_wmma_<tag>.so,dec=/work/.../raon_moe_mxfp8_decode_<tag>.so
    --sweep 'bench/model/hot_candidates/raon_moe_ktile.py:moe=...,dec=...,verify_max=0|8'

Parameters: decode_max / verify_max (the ktile gate, raon1_mini
GEMV_*_KTILE: plain decode up to decode_max tokens and verify batches of >= 2
requests up to verify_max on the Triton GEMVs, the rest on the HIP kernel),
decode_tb / verify_tb (expert pass widths, raon1_mini HIP_*_TB_CAP).

Arithmetic: prefill and the GEMVs give the baseline's bits; the HIP decode
kernel sums in another order (raon_moe_mxfp8_decode.hip, ktile), so arms
whose decode batches take it can diverge at near-ties (--allow-divergence).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _checkout import load_module
from _hip import load

PARAMS = {"moe": None, "dec": None, "decode_max": 1, "verify_max": 0, "decode_tb": 8,
          "verify_tb": 8}
OPS = {"moe": "raon_moe_mxfp8_wmma", "dec": "raon_moe_mxfp8_decode"}
# The expert modules (found once: a gc scan of the engine process).
_EXPERTS: list = []


def _side_op(lib: str, want: str):
    from hot_swap_ext import counted

    meta, packet, _ = load(lib)
    if meta["op"] != want:
        raise ValueError(f"raon_moe_ktile: {lib} holds {meta['op']}, not {want}")

    def side_op(*args, **kwargs):
        return packet(*args, **kwargs)

    return counted(side_op, name=f"{meta['namespace']}::{want}")


def _find(L) -> list:
    """The expert modules: under the runner's model, else a gc scan; by class
    and, failing that, by class name (a second import of the fork module)."""
    found, how = [], "none"
    try:
        from _runner import model_runner

        found, how = L.find_experts(model_runner().get_model()), "runner"
    except (ImportError, RuntimeError, AttributeError) as e:
        how = f"runner failed ({type(e).__name__}: {e})"
    if not found:
        found, how = L.find_experts(), how + " -> gc"
    if not found:
        from _runner import _live_objects

        found = [o for o in _live_objects()
                 if type(o).__name__ == "Raon1MiniExperts" and hasattr(o, "w13_weight")]
        how += " -> gc by name"
    print(f"HOTAB raon_moe_ktile: {len(found)} expert modules ({how})", flush=True)
    return found


def _why(L, mods) -> str:
    if not mods:
        return "none"
    ex = mods[0]
    w13, w2 = getattr(ex, "w13_weight", None), getattr(ex, "w2_weight", None)
    desc = lambda w: None if w is None else (str(w.dtype), tuple(w.shape), w.is_contiguous(), L.shape_ok(w))
    return f"nvfp4={getattr(ex, 'nvfp4', None)} w13={desc(w13)} w2={desc(w2)}"


def _prewarm(K, L, experts) -> None:
    """Compile the checkout's KTILE GEMVs now (eagerly), not during capture."""
    import torch

    ex = experts[0]
    w13, w2 = L.weight(ex, "w13_weight"), L.weight(ex, "w2_weight")
    dev = w13.device
    topk = ex.topk
    ids = torch.arange(topk, dtype=torch.int32, device=dev)
    x = torch.zeros((1, ex.w13_weight.shape[2]), dtype=torch.bfloat16, device=dev)
    act = K.expert_gemv(x, ids, w13, ex.w13_weight_scale, topk, gather=True,
                        caps=(float(ex.gate_cap), float(ex.up_cap)))
    K.expert_gemv(act, ids, w2, ex.w2_weight_scale, topk, gather=False)
    torch.accelerator.synchronize()


def patch(moe=None, dec=None, decode_max=1, verify_max=0, decode_tb=8, verify_tb=8):
    if not moe or not dec:
        raise ValueError("raon_moe_ktile: pass moe=<raon_moe_mxfp8_wmma lib>,dec=<raon_moe_mxfp8_decode lib>")
    import strix_vllm
    import strix_vllm.raon1_mini as image_mini
    import strix_vllm.raon1_mini_kernels as image_k
    import strix_vllm.raon1_prefill as image_prefill
    import torch
    from hot_swap_ext import counted
    from vllm.models.raon1_mini.amd import moe as fork_moe

    if "routed_layout" not in image_prefill._FORK:
        raise RuntimeError("raon_moe_ktile: the image's raon1_moe_prefill swap is off")
    ops = {k: _side_op(lib, OPS[k]) for k, lib in (("moe", moe), ("dec", dec))}

    # This checkout's modules. Their function-level `from strix_vllm import
    # raon1_moe_layout` must find the checkout's layout module (the image may
    # not have one); `raon1_mini_kernels` stays the image's, with the expert
    # functions below swapped in it.
    L = load_module("python/strix_vllm/raon1_moe_layout.py", "strix_hot_raon1_moe_layout")
    K = load_module("python/strix_vllm/raon1_mini_kernels.py", "strix_hot_raon1_mini_kernels")
    P = load_module("python/strix_vllm/raon1_prefill.py", "strix_hot_raon1_prefill")
    M = load_module("python/strix_vllm/raon1_mini.py", "strix_hot_raon1_mini")
    P._FORK["routed_layout"] = image_prefill._FORK["routed_layout"]  # the Inkling path
    M._routed_layout = P.routed_layout
    M._FORK.setdefault("moe", fork_moe.Raon1MiniMoE.__dict__["forward"])
    saved_gate = (M.GEMV_DECODE_MAX_TOKENS_KTILE, M.GEMV_VERIFY_MAX_TOKENS_KTILE,
                  M.HIP_DECODE_TB_CAP, M.HIP_VERIFY_TB_CAP)
    M.GEMV_DECODE_MAX_TOKENS_KTILE, M.GEMV_VERIFY_MAX_TOKENS_KTILE = int(decode_max), int(verify_max)
    M.HIP_DECODE_TB_CAP, M.HIP_VERIFY_TB_CAP = int(decode_tb), int(verify_tb)

    if not _EXPERTS:
        _EXPERTS.extend(_find(L))
    experts = [ex for ex in _EXPERTS if L.experts_ok(ex)]
    if not experts:
        raise RuntimeError(
            f"raon_moe_ktile: no Raon-1-mini MXFP8 experts in this process "
            f"({len(_EXPERTS)} expert modules found: {_why(L, _EXPERTS[:1])})")

    had_layout = "raon1_moe_layout" in vars(strix_vllm)
    saved_mod = (vars(strix_vllm).get("raon1_moe_layout"), sys.modules.get("strix_vllm.raon1_moe_layout"))
    saved_k = {n: getattr(image_k, n) for n in ("expert_gemv", "expert_mxfp8", "expert_tb")}
    saved_ops = {OPS[k]: getattr(torch.ops.strix, OPS[k]) for k in OPS}
    orig_cls = fork_moe.Raon1MiniMoE.__dict__["forward"]
    orig_mod = image_mini.moe_forward
    packed: list = []

    def undo() -> None:
        torch.accelerator.synchronize()
        for ex in reversed(packed):
            L.restore(ex)
        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()
        fork_moe.Raon1MiniMoE.forward = orig_cls
        image_mini.moe_forward = orig_mod
        for n, f in saved_k.items():
            setattr(image_k, n, f)
        for op, f in saved_ops.items():
            setattr(torch.ops.strix, op, f)
        if had_layout:
            strix_vllm.raon1_moe_layout = saved_mod[0]
        else:
            vars(strix_vllm).pop("raon1_moe_layout", None)
        if saved_mod[1] is not None:
            sys.modules["strix_vllm.raon1_moe_layout"] = saved_mod[1]
        else:
            sys.modules.pop("strix_vllm.raon1_moe_layout", None)
        (M.GEMV_DECODE_MAX_TOKENS_KTILE, M.GEMV_VERIFY_MAX_TOKENS_KTILE,
         M.HIP_DECODE_TB_CAP, M.HIP_VERIFY_TB_CAP) = saved_gate

    try:
        strix_vllm.raon1_moe_layout = L
        sys.modules["strix_vllm.raon1_moe_layout"] = L
        for op, f in ((OPS["moe"], ops["moe"]), (OPS["dec"], ops["dec"])):
            setattr(torch.ops.strix, op, f)
        image_k.expert_gemv = K.expert_gemv
        image_k.expert_mxfp8 = K.expert_mxfp8
        image_k.expert_tb = K.expert_tb
        torch.accelerator.synchronize()
        for ex in experts:
            L.repack(ex)
            packed.append(ex)
        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()
        _prewarm(K, L, experts)
        fwd = counted(M.moe_forward, name="raon1_mini.moe_forward (checkout, ktile)")
        fork_moe.Raon1MiniMoE.forward = fwd
        image_mini.moe_forward = fwd
    except Exception:
        undo()
        raise
    print(f"HOTAB raon_moe_ktile: {len(packed)} expert layers repacked "
          f"(gate decode_max={decode_max} verify_max={verify_max} "
          f"tb {decode_tb}/{verify_tb})", flush=True)
    return undo
