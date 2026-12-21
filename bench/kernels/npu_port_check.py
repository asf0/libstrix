# SPDX-License-Identifier: GPL-3.0-only
"""The NPU runtime port on the device: the frozen ctypes NpuRuntime
(tests/legacy_npu/npu.py on libstrix_npu.so) and strix_vllm.npu
(torch.classes.strix.NpuRuntime, the runtime linked into strix._C) opened one
after the other on the same layers, fed the same activations, compared
bitwise.

    STRIX_NPU=1 bench/container/run.sh python bench/kernels/npu_port_check.py \\
        --model /models/Qwen3.8-Flash-Next-AWQ-W4A16 --layers 2,3,47 --rows 2048,4096,7168,8192 --indexer
    STRIX_NPU=1 MODELS=/mnt/8tb-usb/models bench/container/run.sh python bench/kernels/npu_port_check.py \\
        --model /models/Qwen3.8-27B --layers 1,2,47 --rows 2048,3072,8192

Per runtime: the shifts, the program info of every row count, the panels of
every layer, the pinned bytes and every b_scale. Per (layer, rows, bank,
activations): the C16 rows the destinations read, a_scale and the bf16
outputs (torch.equal), with a GDN layer's projection split into the QKVZ and
BA destinations and a QSA layer's indexer columns (--indexer) as a second
destination. A 27B layer (K = 5,120) runs as two K halves in one runtime
(layer i + 1000, banks 2b and 2b + 1), half 1 accumulating, as
qwen3_5_npu does. Rows below the largest count run row-adaptive programs.

--hooks then does the same one level up, through the model hooks' NPU calls:
the frozen qwen4_exp_npu / qwen3_5_npu copies (on the frozen ctypes npu.py)
against the live modules on torch.classes.strix.NpuGroup: Flash-Next's
_runtime (open and warm-up on a stand-in model holding --layers), _npu_rows,
the kick and _assemble (the GPU rows, QKVZ / BA or attention / indexer
destinations) per row count and bank; the 27B's open_runtimes (one runtime with
both K halves), _kick and _assemble.

Needs /dev/accel/accel0, unlimited memlock, the GPU, strix._C and
libstrix_npu.so (the image ships it; STRIX_NPU_LIB overrides). Exit status 1
when anything differs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from npu_proj import igpu_pci, make_x  # noqa: E402
from strix_vllm import npu  # noqa: E402

K = npu.K
HALF1 = 1000  # layer id offset of a 27B layer's K half 1
FROZEN = Path(__file__).resolve().parents[2] / "tests/legacy_npu/npu.py"


def legacy_module():
    """The frozen npu.py as a plain module on the real libstrix_npu.so (not
    tests/legacy_npu's loader, which points it at the fake)."""
    if "npu_frozen_ctypes" in sys.modules:
        return sys.modules["npu_frozen_ctypes"]
    spec = importlib.util.spec_from_file_location("npu_frozen_ctypes", FROZEN)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look their module up there
    spec.loader.exec_module(mod)
    return mod


def load_layer(model: Path, layer: int, indexer: bool) -> tuple[int, torch.Tensor, list[int]]:
    """(shape, the fused projection weight, its part widths) of a layer."""
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    for pre in (f"model.language_model.layers.{layer}.", f"model.layers.{layer}."):
        if pre + "linear_attn.in_proj_qkv.weight" in idx:
            shape = npu.GDN_IN
            names = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b",
                     "linear_attn.in_proj_a"]
            break
        if pre + "self_attn.q_proj.weight" in idx:
            shape = npu.QSA_IN
            names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
            if indexer and pre + "self_attn.indexer.index_qk_proj.weight" in idx:
                names.append("self_attn.indexer.index_qk_proj")
            break
    else:
        sys.exit(f"layer {layer}: no linear_attn.in_proj_qkv or self_attn.q_proj weight")
    parts = []
    for n in names:
        key = pre + n + ".weight"
        with safe_open(model / idx[key], "pt") as f:
            parts.append(f.get_tensor(key))
    return shape, torch.cat(parts).to(torch.bfloat16), [t.shape[0] for t in parts]


def dests(shape: int, widths: list[int], n: int) -> list[tuple[int, int]]:
    """(c_col, n) per destination: GDN as QKVZ + BA, QSA as attention +
    indexer when loaded, else one destination."""
    if shape == npu.GDN_IN and len(widths) == 4:
        qkvz = widths[0] + widths[1]
        return [(0, qkvz), (qkvz, n - qkvz)]
    if shape == npu.QSA_IN and len(widths) == 4:
        att = sum(widths[:3])
        return [(0, att), (att, n - att)]
    return [(0, n)]


def run(mod, name: str, layers: dict, rows_list: list[int], pci: str, outliers: int) -> dict:
    """Opens one runtime of module `mod` on `layers`, projects every case and
    returns what it read (on the CPU), copied; closes the runtime."""
    halves = any(w.shape[1] == 2 * K for _, w, _ in layers.values())
    entries = []
    for layer, (shape, w, _) in layers.items():
        if halves:
            entries += [(layer, shape, w[:, :K]), (layer + HALF1, shape, w[:, K:])]
        else:
            entries.append((layer, shape, w))
    banks = 4 if halves else 2
    t0 = time.time()
    rt = mod.NpuRuntime.open(max(rows_list), iter(entries), pci, banks=banks)
    out = {}
    try:
        print(f"{name}: open in {time.time() - t0:.1f} s, {rt.pinned_bytes / 2**30:.3f} GiB pinned, "
              f"shifts {dict(rt.shift)}", flush=True)
        out["pinned"] = rt.pinned_bytes
        out["shift"] = dict(rt.shift)
        out["panels"] = dict(rt.panels)
        out["live"] = dict(rt.live)
        out["info"] = {(s, r): tuple(getattr(rt.info(s, r), f) for f in npu.ProgramInfo._fields)
                       for s in sorted(rt.shift) for r in rows_list}
        for k, v in rt.b_scale.items():
            out[("b_scale", k)] = v.to("cpu", copy=True)
        for layer, (shape, w, widths) in layers.items():
            n = w.shape[0]
            ds = dests(shape, widths, n)
            for rows in rows_list:
                for oi, outl in enumerate((0, outliers)):
                    x = make_x(rows, outl, w.shape[1], seed=layer * 100000 + rows * 10 + oi)
                    for bank in (0, 1):
                        ys = [torch.empty((rows, dn), dtype=torch.bfloat16, device="cuda") for _, dn in ds]
                        parts = [(layer, x[:, :K], 2 * bank), (layer + HALF1, x[:, K:], 2 * bank + 1)] \
                            if halves else [(layer, x, bank)]
                        seqs = [rt.kick(lid, shape, xp, b) for lid, xp, b in parts]
                        for h, ((_, _, b), seq) in enumerate(zip(parts, seqs)):
                            rt.result_into(seq, [(y, c, dn) for y, (c, dn) in zip(ys, ds)], b, accumulate=h > 0)
                        key = (layer, rows, bank, oi)
                        for h, ((_, _, b), seq) in enumerate(zip(parts, seqs)):
                            out[("c16", h, *key)] = rt.c16(seq, b)[:, :n].to("cpu", copy=True)
                            out[("a_scale", h, *key)] = rt.a_scale[b][:rows].to("cpu", copy=True)
                        for (_, _, b), seq in zip(parts, seqs):
                            rt.retire(seq, b)
                        torch.cuda.synchronize()
                        for j, y in enumerate(ys):
                            out[("y", j, *key)] = y.to("cpu", copy=True)
        rt.check()
        out["counters"] = rt.counters()
    finally:
        rt.close()
    return out


class _Lin:
    def __init__(self, w):
        self.weight = w


def stand_in_model(model: Path, layers: list[int], indexer: bool):
    """Flash-Next layers with the weights qwen4_exp_npu reads; the other
    indices hold no projection."""
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    out = []
    for i in range(max(layers) + 1):
        layer = types.SimpleNamespace(layer_type="none", ple=None, layer_idx=i)
        if i in layers:
            pre = next(p for p in (f"model.language_model.layers.{i}.", f"model.layers.{i}.")
                       if p + "linear_attn.in_proj_qkv.weight" in idx or p + "self_attn.q_proj.weight" in idx)

            def t(name):
                with safe_open(model / idx[pre + name + ".weight"], "pt") as f:
                    return f.get_tensor(pre + name + ".weight").to(torch.bfloat16).cuda()

            if pre + "linear_attn.in_proj_qkv.weight" in idx:
                layer.layer_type = "linear_attention"
                layer.linear_attn = types.SimpleNamespace(
                    in_proj_qkvz=_Lin(torch.cat([t("linear_attn.in_proj_qkv"), t("linear_attn.in_proj_z")])),
                    in_proj_ba=_Lin(torch.cat([t("linear_attn.in_proj_b"), t("linear_attn.in_proj_a")])))
            else:
                layer.layer_type = "full_attention"
                att = types.SimpleNamespace(qkv_proj=_Lin(torch.cat([t(f"self_attn.{n}_proj") for n in "qkv"])))
                if indexer and pre + "self_attn.indexer.index_qk_proj.weight" in idx:
                    att.indexer = types.SimpleNamespace(index_qk_proj=_Lin(t("self_attn.indexer.index_qk_proj")))
                layer.self_attn = att
        out.append(layer)
    return types.SimpleNamespace(layers=out)


def hooks_flash(mod, name: str, model, rows_list: list[int], indexer: bool) -> dict:
    """Flash-Next's NPU calls through module `mod` (a frozen copy or the live one)."""
    mod._SIZES, mod._ROWS_MAX, mod._WAKE_ROWS, mod._INDEXER = tuple(rows_list), max(rows_list), rows_list[0], indexer
    t0 = time.time()
    rt = mod._runtime(model)
    if rt is None:
        sys.exit(f"{name}: the runtime did not open (see the log)")
    out = {"shift": dict(rt.shift), "layers": dict(mod._State.layers), "pinned": rt.pinned_bytes}
    print(f"{name}: _runtime in {time.time() - t0:.1f} s, layers {out['layers']}", flush=True)
    try:
        for idx, shape in mod._State.layers.items():
            layer = model.layers[idx]
            for rows in rows_list:
                m = rows + 96
                for b in (0, 1):
                    x = make_x(m, 8, K, seed=idx * 1000 + rows + b)
                    k = mod._npu_rows(m)
                    seq = mod._kick(idx, shape, x[:k], b) if hasattr(mod, "_kick") else rt.kick(idx, shape, x[:k], b)
                    got = mod._assemble(layer, rt, shape, seq, b, k, x)
                    rt.retire(seq, b)
                    torch.cuda.synchronize()
                    for j, y in enumerate(got):
                        out[("hook", idx, rows, b, j)] = y.to("cpu", copy=True)
        rt.check()
        out["counters"] = rt.counters()
    finally:
        rt.close()
        mod._State.rt = None
    return out


def hooks_27b(mod, name: str, layers: dict, rows_list: list[int], pci: str) -> dict:
    """The 27B's NPU calls through module `mod`, one runtime holding both K halves."""
    mod._SIZES, mod._ROWS_MAX = tuple(rows_list), max(rows_list)
    weights = {i: w for i, (_, w, _) in layers.items()}
    rts = mod.open_runtimes(weights, pci=pci, half_runtimes=False)
    mod._State.runtimes = rts
    out = {"shift": [dict(rt.shift) for rt in rts], "pinned": sum(rt.pinned_bytes for rt in rts)}
    print(f"{name}: open_runtimes, shifts {out['shift']}", flush=True)
    try:
        for i, (_, w, widths) in layers.items():
            qkvz = widths[0] + widths[1]
            ws = (w[:qkvz].cuda(), w[qkvz:].cuda())  # the layer's GPU weights, as in serving
            for rows in rows_list:
                m = rows + 96
                for b in (0, 1):
                    x = make_x(m, 8, 2 * K, seed=i * 1000 + rows + b)
                    k = mod._rows(m)
                    got = mod._assemble(ws, x, k, mod._kick(x[:k], i, b), b)
                    torch.cuda.synchronize()
                    for j, y in enumerate(got):
                        out[("hook", i, rows, b, j)] = y.to("cpu", copy=True)
        for rt in rts:
            rt.check()
        out["counters"] = [rt.counters() for rt in rts]
    finally:
        for rt in rts:
            rt.close()
        mod._State.runtimes = None
    return out


def compare(old: dict, new: dict) -> int:
    bad = 0
    if old.keys() != new.keys():
        print(f"different keys: {sorted(map(str, old.keys() ^ new.keys()))[:10]}", flush=True)
        return 1
    for k, v in old.items():
        w = new[k]
        if isinstance(v, torch.Tensor):
            same = v.dtype == w.dtype and v.shape == w.shape and torch.equal(v, w)
            if not same:
                diff = (v.float() - w.float()).abs()
                print(f"DIFF {k}: {int((diff > 0).sum())} of {v.numel()} values, max {float(diff.max()):.4g}",
                      flush=True)
        else:
            same = v == w
            if not same:
                print(f"DIFF {k}: {v} != {w}", flush=True)
        bad += not same
    return bad


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--layers", default="2,3,47")
    p.add_argument("--rows", default="2048,8192", help="row counts; the largest is the runtime's capacity")
    p.add_argument("--indexer", action="store_true", help="QSA layers: the indexer's columns as a second destination")
    p.add_argument("--outliers", type=int, default=8, help="second activation set: channels scaled by 20")
    p.add_argument("--hooks", action="store_true", help="also compare the model hooks' NPU calls (NpuGroup)")
    p.add_argument("--pci", default=None)
    a = p.parse_args()
    pci = a.pci or igpu_pci()
    if not pci:
        sys.exit("no Radeon 8060S (1002:1586) in /sys/bus/pci/devices: pass --pci")
    model = Path(a.model)
    rows_list = sorted({int(r) for r in a.rows.split(",")})
    layers = {int(i): load_layer(model, int(i), a.indexer) for i in a.layers.split(",")}
    for i, (shape, w, widths) in layers.items():
        print(f"layer {i}: {npu.SHAPE_NAMES[shape]} {tuple(w.shape)} parts {widths}", flush=True)
    old = run(legacy_module(), "legacy (ctypes)", layers, rows_list, pci, a.outliers)
    new = run(npu, "strix._C", layers, rows_list, pci, a.outliers)
    bad = compare(old, new)
    n = len(old)
    print(f"{'PASS' if not bad else 'FAIL'}: {n - bad} of {n} items equal "
          f"(counters legacy {old['counters']}, new {new['counters']})", flush=True)
    if a.hooks:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
        import os

        import legacy_npu

        os.environ["STRIX_NPU_PCI"] = pci
        frozen = legacy_module()
        halves = any(w.shape[1] == 2 * K for _, w, _ in layers.values())
        name = "qwen3_5_npu" if halves else "qwen4_exp_npu"
        old_mod = legacy_npu.load(name)
        old_mod.npu = frozen
        if halves:
            from strix_vllm.models.qwen3_5 import npu as live_mod

            legacy_npu.load("qwen4_exp_npu").npu = frozen  # its shared helpers
            ho = hooks_27b(old_mod, f"legacy {name}", layers, rows_list, pci)
            hn = hooks_27b(live_mod, f"live {name}", layers, rows_list, pci)
        else:
            from strix_vllm.models.qwen4 import npu as live_mod

            sm = stand_in_model(model, sorted(layers), a.indexer)
            ho = hooks_flash(old_mod, f"legacy {name}", sm, rows_list, a.indexer)
            hn = hooks_flash(live_mod, f"live {name}", sm, rows_list, a.indexer)
        hbad = compare(ho, hn)
        print(f"hooks {'PASS' if not hbad else 'FAIL'}: {len(ho) - hbad} of {len(ho)} items equal", flush=True)
        bad += hbad
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
