# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini MoE expert-path gate: this checkout's
strix_vllm/raon1_mini.moe_forward (plain decode and small multi-request
verify batches on the Triton GEMVs, one request's verify tokens and larger
batches on strix::raon_moe_mxfp8_decode; the choice from the attention
metadata's host counts) in place of the image's (HIP for every batch of up
to 64 tokens). Both the class attribute (`Raon1MiniMoE.forward`) and the
image plugin's module global (called by its fused mHC model forward) are
swapped.

    --arm gate=bench/model/hot_candidates/raon_moe_gate.py
    --sweep 'bench/model/hot_candidates/raon_moe_gate.py:decode_max=0|16,verify_max=0|8'

decode_max: plain-decode batches up to this many tokens on the GEMVs (0:
none); verify_max: verify batches of >= 2 requests up to this many tokens
(0: none). decode_max=0,verify_max=0 is the image's behaviour (control).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _checkout import load_module

PARAMS = {"decode_max": 16, "verify_max": 8}


def patch(decode_max=16, verify_max=8):
    import strix_vllm.raon1_mini as image
    from hot_swap_ext import counted
    from vllm.models.raon1_mini.amd import moe

    mod = load_module("python/strix_vllm/raon1_mini.py", "strix_hot_raon1_mini")
    saved = (mod.GEMV_DECODE_MAX_TOKENS, mod.GEMV_VERIFY_MAX_TOKENS)
    mod.GEMV_DECODE_MAX_TOKENS, mod.GEMV_VERIFY_MAX_TOKENS = int(decode_max), int(verify_max)
    # Batches past the decode paths keep whatever the image routes them to
    # (raon1_prefill swaps the image module's _routed_layout).
    mod._routed_layout = image._routed_layout
    fwd = counted(mod.moe_forward, name="raon1_mini.moe_forward (checkout gate)")
    orig_cls = moe.Raon1MiniMoE.__dict__["forward"]
    orig_mod = image.moe_forward
    moe.Raon1MiniMoE.forward = fwd
    image.moe_forward = fwd

    def undo() -> None:
        moe.Raon1MiniMoE.forward = orig_cls
        image.moe_forward = orig_mod
        mod.GEMV_DECODE_MAX_TOKENS, mod.GEMV_VERIFY_MAX_TOKENS = saved

    return undo
