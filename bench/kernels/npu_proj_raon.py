# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini's NPU sites on the device: the frozen Python version
(tests/legacy_npu/raon1_npu.py on the frozen ctypes npu.py and libstrix_npu.so)
and torch.classes.strix.NpuRaon (strix_vllm.models.raon1.npu on the runtime in
strix._C), opened one after the other on the same layers and fed the same
rows, compared bitwise.

    STRIX_NPU=1 STRIX_ENABLE=npu MODELS=/mnt/8tb-usb/models bench/container/run.sh \\
        python bench/kernels/npu_proj_raon.py --model /models/Raon-1-mini --check-legacy \\
        --rows 896,1664,4672 --shared

Per row count R: the RDA in_proj of each --layers layer as split_project with
R NPU rows of an R + --gpu-rows step (the GPU rows, the NPU rows' last 3,888
columns and the epilogue into one [n, 20,688] tensor), and with --shared the
shared expert's gate_up of each --shared-layers layer as shared_start /
finish in R-row kicks on three banks (the last zero-padded). Both sides also
report their runtime's shift, pinned bytes and counters.

Needs /dev/accel/accel0, unlimited memlock, the GPU, strix._C and
libstrix_npu.so (the image ships it). Exit status 1 when anything differs.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from npu_port_check import compare, legacy_module  # noqa: E402
from npu_proj import igpu_pci, make_x  # noqa: E402
from strix_vllm import npu  # noqa: E402
from strix_vllm.models.raon1 import npu as raon1_npu  # noqa: E402

K = npu.K
IN_PROJ = ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj", "rda_w_proj")


def tensor(model: Path, idx: dict, key: str) -> torch.Tensor:
    with safe_open(model / idx[key], "pt") as f:
        return f.get_tensor(key)


def load(model: Path, layers: list[int], shared: list[int]) -> tuple[dict, dict]:
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    ins = {i: torch.cat([tensor(model, idx, f"model.layers.{i}.self_attn.{n}.weight") for n in IN_PROJ])
           .to(torch.bfloat16).cuda() for i in layers}
    shs = {i: torch.cat([tensor(model, idx, f"model.layers.{i}.moe.shared_experts.{n}.weight")
                         for n in ("gate_proj", "up_proj")]).to(torch.bfloat16).cuda() for i in shared}
    return ins, shs


def gate_up_only(w: torch.Tensor):
    """An MLP whose finish returns gate_up itself (act_fn and down_proj are
    identities), for both versions' shared_start."""
    return types.SimpleNamespace(gate_up_proj=types.SimpleNamespace(weight=w), act_fn=lambda t: t,
                                 down_proj=lambda t: (t, None))


def run(name: str, mod, open_rt, ins: dict, shs: dict, rows_list: list[int], gpu_rows: int, pci: str) -> dict:
    """mod: the raon module (legacy) or None (NpuRaon). Returns the outputs on the CPU."""
    pitch = npu.pitch(npu.GDN_IN)
    entries = [(i, npu.GDN_IN, w[:pitch]) for i, w in ins.items()] + \
        [(raon1_npu._SHARED_ID + i, npu.GDN_IN, w) for i, w in shs.items()]
    rt = open_rt(max(rows_list), iter(entries), pci, banks=3)
    out = {"shift": dict(rt.shift), "pinned": rt.pinned_bytes}
    try:
        if mod is None:
            x0 = torch.zeros((rows_list[0], K), dtype=torch.bfloat16, device="cuda")
            raon = torch.classes.strix.NpuRaon(rt.c_rt, list(rows_list), 1.0, 760.0, 140.0, float("inf"), True,
                                               True, entries[0][0], x0, False)
        for rows in rows_list:
            for i, w in ins.items():
                n = rows + gpu_rows
                x = make_x(n, 8, K, seed=i * 1000 + rows)
                if mod is None:
                    y = raon.split_project(npu.GDN_IN, i, x, w, list(rows_list), "in", rows)
                else:
                    y = mod.split_project(rt, npu.GDN_IN, i, x, w, rows_list, s=rows)
                out[("in_proj", i, rows)] = y.to("cpu", copy=True)
            for i, w in shs.items():
                n = 2 * rows + rows // 2
                x = make_x(n, 8, K, seed=i * 1000 + rows + 7)
                mlp = gate_up_only(w)
                lid = raon1_npu._SHARED_ID + i
                finish = (raon1_npu.shared_start(raon, lid, mlp, x, rows, 3) if mod is None
                          else mod.shared_start(rt, lid, mlp, x, rows, 3))
                out[("shared", i, rows)] = finish().to("cpu", copy=True)
            torch.cuda.synchronize()
        rt.check()
        out["counters"] = rt.counters()
    finally:
        rt.close()
    print(f"{name}: shifts {out['shift']}, {out['pinned'] / 2**30:.3f} GiB pinned, counters {out['counters']}",
          flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--layers", default="0,1,22", help="RDA layers")
    p.add_argument("--shared", action="store_true", help="also the shared experts' gate_up")
    p.add_argument("--shared-layers", default="1,3,23", help="MoE layers")
    p.add_argument("--rows", default="896,1664,4672", help="NPU row counts (a subset of STRIX_NPU_SIZES)")
    p.add_argument("--gpu-rows", type=int, default=1152, help="split_project: the step's rows past the NPU's")
    p.add_argument("--check-legacy", action="store_true", help="compare with the frozen Python version")
    p.add_argument("--pci", default=None)
    a = p.parse_args()
    pci = a.pci or igpu_pci()
    if not pci:
        sys.exit("no Radeon 8060S (1002:1586) in /sys/bus/pci/devices: pass --pci")
    rows_list = sorted({int(r) for r in a.rows.split(",")})
    ins, shs = load(Path(a.model), [int(i) for i in a.layers.split(",")],
                    [int(i) for i in a.shared_layers.split(",")] if a.shared else [])
    new = run("NpuRaon", None, npu.NpuRuntime.open, ins, shs, rows_list, a.gpu_rows, pci)
    if not a.check_legacy:
        return
    import legacy_npu

    frozen_npu = legacy_module()  # on libstrix_npu.so
    old_raon = legacy_npu.load("raon1_npu")
    old_raon.npu = frozen_npu
    old = run("legacy (Python)", old_raon, frozen_npu.NpuRuntime.open, ins, shs, rows_list, a.gpu_rows, pci)
    bad = compare(old, new)
    print(f"{'PASS' if not bad else 'FAIL'}: {len(old) - bad} of {len(old)} items equal", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
