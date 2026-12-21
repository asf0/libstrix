# SPDX-License-Identifier: GPL-3.0-only
"""NPU-7: the fused chain epilogue (strix::npu_chain_epilogue_fused) on or off
in a running engine with NPU prefill (Qwen3.8-27B, Qwen3.8-Flash-Next, or
Raon-1-mini with STRIX_ENABLE=npu).

The live NpuGroup / NpuRaon objects (qwen4_exp_npu._State.group,
qwen3_5_npu._State.groups, raon1_npu._State.raon) get set_fused(arm), and
strix_vllm.npu.fused_epilogue answers the arm for the objects a step opens
later; undo puts every live object back to the default. The output is the
same bits either way, so the arm measures only the launches saved.

- `fused=1` (default): the fused epilogue (a no-op arm on an engine that
  started with it, the default; the control there is `fused=0`);
- `fused=0`: the unfused npu_chain_epilogue_ptr calls.

Counted: the hook of the model with live objects (qwen4_exp_npu._assemble,
qwen3_5_npu._assemble or raon1_npu.shared_start), Python code of the eager prefill path: EAGER_ONLY,
with prefill steps long enough for the NPU (>= 4,096 tokens: --depths 8192).

    --arm off=bench/model/hot_candidates/npu_epilogue_fused.py:fused=0 \\
    --arm on=bench/model/hot_candidates/npu_epilogue_fused.py:fused=1 \\
    --workload prefill --depths 8192

One `HOTNPUEPI {json}` line at patch and at undo: the objects switched and
the state each took (False on a build without the GPU kernel).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"fused": None}
EAGER_ONLY = True


def _live():
    from strix_vllm.models.qwen3_5 import npu as q35
    from strix_vllm.models.qwen4 import npu as q4
    from strix_vllm.models.raon1 import npu as raon

    out = []
    if getattr(q4._State, "group", None) is not None:
        out.append(("qwen4_exp_npu", q4._State.group))
    for _, group in getattr(q35._State, "groups", {}).values():
        out.append(("qwen3_5_npu", group))
    if getattr(raon._State, "raon", None) is not None:
        out.append(("raon1_npu", raon._State.raon))
    return out


def _set_all(on: bool, when: str) -> None:
    took = [(name, obj.set_fused(on, False)) for name, obj in _live()]
    print("HOTNPUEPI " + json.dumps({"when": when, "want": on, "objects": took}), flush=True)


def patch(fused=None):
    from hot_swap_ext import counted
    from strix_vllm import npu
    from strix_vllm.models.qwen3_5 import npu as q35
    from strix_vllm.models.qwen4 import npu as q4
    from strix_vllm.models.raon1 import npu as raon

    on = str(fused if fused is not None else 1) != "0"
    live = {name for name, _ in _live()}
    if not live:
        raise RuntimeError("npu_epilogue_fused: no live NPU object (NPU prefill off in this engine?)")
    default = npu.fused_epilogue
    saved = (q4._assemble, q35._assemble, raon.shared_start)
    # Read only when a runtime opens; the open ones switch through set_fused.
    npu.fused_epilogue = counted(lambda: on, "npu.fused_epilogue",
                                 optional="read when a runtime opens; the live objects switch via set_fused")
    # Count the hook of the model this engine serves (the one with live objects).
    if "qwen4_exp_npu" in live:
        q4._assemble = counted(saved[0], "qwen4_exp_npu._assemble")
    if "qwen3_5_npu" in live:
        q35._assemble = counted(saved[1], "qwen3_5_npu._assemble")
    if "raon1_npu" in live:
        raon.shared_start = counted(saved[2], "raon1_npu.shared_start")
    _set_all(on, "patch")

    def undo():
        npu.fused_epilogue = default
        q4._assemble, q35._assemble, raon.shared_start = saved
        _set_all(default(), "undo")

    return undo
