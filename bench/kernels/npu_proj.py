# SPDX-License-Identifier: GPL-3.0-only
"""One layer's NPU input projection (strix_vllm.npu, chain programs) on real
weights, against an exact integer model and against the bf16 GPU product.

Flash-Next: the GDN in_proj_qkvz + in_proj_ba, or the QSA qkv_proj (layer type
from config.json). For `--check-rows` rows spread over the kick (first, last,
and evenly between, so every row group and both bands are hit):

  1. C16 (the NPU's int16 arena) against the integer model of the contract
     (csrc/npu/c_api.cpp "Chain programs"): weight codes from the layer's
     b_scale (strix_npu_layer_scales), activation codes from the pack's
     a_scale, exact int64 sums, (S + 2^(shift-1)) >> shift, saturation.
     Must be 100 % equal.
  2. The bf16 output (strix.npu_chain_epilogue) against the model's epilogue,
     bf16(((C16 * 2^shift) * a_scale) * b_scale) in fp32: must be 100 % equal.
  3. Against torch.mm in bf16 over all rows: relative Frobenius error, which
     must stay under --max-rel (W8A8 quantization error plus the shift's).
  4. The C16 values at +-32767/-32768 (saturation) over all rows.
Then the time per chain (kick, wait, epilogue, retire) against the GPU's GEMM.

    python bench/kernels/npu_proj.py --model /models/Qwen3.8-Flash-Next-AWQ-W4A16 \\
        [--layer 0] [--rows 8192] [--shift auto|<n>|rms:<r>] [--outliers 8] [--indexer]

Needs /dev/accel/accel0, unlimited memlock and strix._C (the NPU runtime with
the chain ELFs embedded, or STRIX_NPU_CHAIN_ELF_DIR, and the npu_chain ops).
Exit status 1 when a check fails.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from strix_vllm import npu

K = npu.K


def igpu_pci() -> str | None:
    """PCI address of the Radeon 8060S (Strix Halo iGPU, 1002:1586) from sysfs,
    or None (the model hooks use the device torch runs on)."""
    root = Path("/sys/bus/pci/devices")
    try:
        for d in sorted(root.iterdir()):
            try:
                if (d / "vendor").read_text().strip() == "0x1002" and (d / "device").read_text().strip() == "0x1586":
                    return d.name
            except OSError:
                continue
    except OSError:
        return None
    return None


def check_rows(rows: int, n: int) -> np.ndarray:
    """`n` row indices over [0, rows): both ends and evenly between."""
    return np.unique(np.linspace(0, rows - 1, num=min(n, rows)).round().astype(np.int64))


def act_codes(x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """chain_pack_a.hip's rule in NumPy fp32: (codes [rows, K] as float64,
    a_scale fp32 [rows]). Finite inputs only."""
    xf = x.float().cpu().numpy()
    am = np.abs(xf).max(axis=1)
    a = (am / np.float32(127.0)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(a[:, None] > 0, np.rint((xf / a[:, None]).astype(np.float32)), 0)
    return np.clip(q, -127, 127).astype(np.float64), a


def weight_codes(w: torch.Tensor, b_scale: np.ndarray) -> np.ndarray:
    """The library's weight codes from its column scales (pack.cpp
    quantize_row): clamp(rint(w / b_scale)), fp32 division; [n, K] float64."""
    wf = w.float().cpu().numpy()
    b = b_scale[: wf.shape[0]].astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(b[:, None] > 0, np.rint((wf / b[:, None]).astype(np.float32)), 0)
    return np.clip(q, -127, 127).astype(np.float64)


def c16_model(codes_a: np.ndarray, codes_w: np.ndarray, shift: int) -> np.ndarray:
    """int16 C of the contract (|S| < 2^53: float64 sums are exact)."""
    s = (codes_a @ codes_w.T).astype(np.int64)
    c = (s + ((1 << shift) >> 1)) >> shift
    return np.clip(c, -32768, 32767).astype(np.int16)


def epilogue_f32(c16: np.ndarray, shift: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """((C16 * 2^shift) * a_scale[r]) * b_scale[c], fp32, left to right."""
    v = c16.astype(np.float32) * np.float32(2.0**shift)
    v = (v * a[:, None].astype(np.float32)).astype(np.float32)
    return (v * b[None, : c16.shape[1]].astype(np.float32)).astype(np.float32)


def bf16(v: np.ndarray) -> torch.Tensor:
    """fp32 -> bf16, round to nearest even."""
    return torch.from_numpy(np.ascontiguousarray(v)).to(torch.bfloat16)


def equal_frac(got: torch.Tensor, want: torch.Tensor) -> float:
    """Fraction of bit-equal bf16 values."""
    return float((got.view(torch.int16) == want.view(torch.int16)).float().mean())


def make_x(rows: int, outliers: int, width: int = K, seed: int = 0) -> torch.Tensor:
    """Gaussian activations [rows, width]; `outliers` channels at 20x, as real
    hidden states have a few large channels (they lower every other code)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, width, device="cuda", generator=g) * 0.5
    if outliers:
        ch = torch.randperm(width, device="cuda", generator=g)[:outliers]
        x[:, ch] *= 20
    return x.to(torch.bfloat16)


def load_weight(model: Path, layer: int, shape: int, indexer: bool = False) -> tuple[torch.Tensor, list[int]]:
    """The layer's fused projection weight and the widths of its parts (the
    QSA indexer's index_qk_proj last when `indexer`)."""
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    pre = f"model.language_model.layers.{layer}."
    names = (
        ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a"]
        if shape == npu.GDN_IN
        else ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
        + (["self_attn.indexer.index_qk_proj"] if indexer else [])
    )
    parts = []
    for n in names:
        key = pre + n + ".weight"
        with safe_open(model / idx[key], "pt") as f:
            parts.append(f.get_tensor(key))
    return torch.cat(parts).to(torch.bfloat16), [t.shape[0] for t in parts]


def report_saturation(c16_all: torch.Tensor, what: str = "C16") -> int:
    sat = int(((c16_all == 32767) | (c16_all == -32768)).sum())
    print(f"{what} at +-32767/-32768: {sat} of {c16_all.numel()}", flush=True)
    return sat


def common_args(p: argparse.ArgumentParser, rows: int) -> None:
    p.add_argument("--model", required=True)
    p.add_argument("--rows", type=int, default=rows)
    p.add_argument("--rows-max", type=int, help="runtime capacity (default --rows): a smaller --rows runs a row-adaptive program")
    p.add_argument("--pci", default=None, help="the producer GPU's PCI address (default: the Radeon 8060S, 1002:1586, from sysfs)")
    p.add_argument("--shift", default=None, help="STRIX_NPU_SHIFT for this run: auto, <n>, gdn_in=<n>,qsa_in=<m> or rms:<r>")
    p.add_argument("--outliers", type=int, default=0, help="activation channels scaled by 20")
    p.add_argument("--check-rows", type=int, default=64)
    p.add_argument("--max-rel", type=float, default=0.05, help="bound on the relative error against bf16 torch.mm")
    p.add_argument("--reps", type=int, default=10)


def setup(a: argparse.Namespace) -> str:
    """Applies --shift and returns the PCI address to open the runtime with."""
    if a.shift is not None:
        os.environ["STRIX_NPU_SHIFT"] = a.shift
    pci = a.pci or igpu_pci()
    if not pci:
        sys.exit("no Radeon 8060S (1002:1586) in /sys/bus/pci/devices: pass --pci")
    return pci


def time_ms(fn, reps: int) -> float:
    """Wall time per call of fn (enqueue to completion), after one warm call."""
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3


def main() -> None:
    p = argparse.ArgumentParser()
    common_args(p, 8192)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--indexer", action="store_true",
                   help="QSA layer: the indexer's projection rides the panels and gets its own epilogue "
                        "destination at its column offset (STRIX_NPU_INDEXER=1)")
    a = p.parse_args()
    pci = setup(a)
    torch.manual_seed(0)

    model = Path(a.model)
    cfg = json.loads((model / "config.json").read_text())
    lt = cfg.get("text_config", cfg)["layer_types"][a.layer]
    shape = npu.GDN_IN if lt == "linear_attention" else npu.QSA_IN
    w, widths = load_weight(model, a.layer, shape, a.indexer and shape == npu.QSA_IN)
    n = w.shape[0]
    # The hook's destinations: one tensor per projection (GDN: qkvz then ba as
    # one here; QSA: qkv, and the indexer at its column offset).
    split = [sum(widths[:-1]), widths[-1]] if a.indexer and shape == npu.QSA_IN else [n]
    t0 = time.time()
    rt = npu.NpuRuntime.open(a.rows_max or a.rows, [(a.layer, shape, w)], pci)
    info = rt.info(shape, a.rows)
    print(f"layer {a.layer} {lt}: weight {tuple(w.shape)}, open {time.time() - t0:.1f} s; program rows "
          f"{info.rows}, pitch {info.pitch}, shift {info.shift}", flush=True)
    ok = True
    try:
        x = make_x(a.rows, a.outliers)
        outs = [torch.empty((a.rows, m), dtype=torch.bfloat16, device="cuda") for m in split]
        dests = [(o, sum(split[:i]), m) for i, (o, m) in enumerate(zip(outs, split))]
        seq = rt.kick(a.layer, shape, x)
        rt.result_into(seq, dests)
        c16_all = rt.c16(seq)[:, :n].clone()
        a_scale = rt.a_scale[0][: a.rows].clone()
        rt.retire(seq)
        torch.cuda.synchronize()
        rt.check()
        out = torch.cat(outs, dim=1)

        sel = check_rows(a.rows, a.check_rows)
        idx = torch.from_numpy(sel).cuda()
        codes_a, a_np = act_codes(x[idx])
        a_gpu = a_scale.cpu().numpy()[sel]
        same_a = int((a_gpu.view(np.uint32) == a_np.view(np.uint32)).sum())
        print(f"a_scale: {same_a} of {len(sel)} equal to the model", flush=True)
        b = rt.b_scale[(a.layer, shape)].cpu().numpy()
        c_want = c16_model(codes_a, weight_codes(w, b), info.shift)
        c_got = c16_all[idx].cpu().numpy()
        f_c = float((c_got == c_want).mean())
        f_y = equal_frac(out[idx].cpu(), bf16(epilogue_f32(c_got, info.shift, a_gpu, b)))
        print(f"C16 vs the integer model ({len(sel)} rows): {f_c * 100:.4f} % equal", flush=True)
        print(f"bf16 out vs the model's epilogue of the NPU's C16: {f_y * 100:.4f} % bit-equal", flush=True)
        ok &= same_a == len(sel) and f_c == 1.0 and f_y == 1.0

        wg = w.cuda()
        ref = x @ wg.T
        rel = float((out.float() - ref.float()).norm() / ref.float().norm())
        print(f"vs bf16 torch.mm ({a.rows} rows): relative error {rel:.4%} (bound {a.max_rel:.2%})", flush=True)
        ok &= rel <= a.max_rel
        report_saturation(c16_all)

        def chain():
            s = rt.kick(a.layer, shape, x)
            rt.result_into(s, dests)
            rt.retire(s)

        npu_ms = time_ms(chain, a.reps)
        rt.check()
        gpu_ms = time_ms(lambda: x @ wg.T, a.reps)
        flop = 2 * a.rows * K * n
        print(f"{a.rows} rows: NPU {npu_ms:.1f} ms ({flop / npu_ms / 1e9:.1f} TOPS incl. pack and epilogue), "
              f"GPU {gpu_ms:.1f} ms", flush=True)
    finally:
        rt.close()
    print("PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
