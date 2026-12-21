# SPDX-License-Identifier: GPL-3.0-only
"""The Qwen3.8-27B (Qwen3_5) GDN projection on the NPU: two K halves, two chains.

One layer's `in_proj_qkvz` + `in_proj_ba` (16,480 x 5,120) runs as two
2,560-wide chains (strix_vllm.models.qwen3_5.npu: both halves in one runtime, or one
runtime per half with STRIX_NPU_HALF_RUNTIMES=1), each half with its own
per-row activation scale; half 0's epilogue writes the bf16 projection and
half 1's adds its fp32 values to it (one rounding). Checked like
bench/kernels/npu_proj.py, on `--check-rows` rows:

  1. Each half's C16 against the integer model (100 % equal).
  2. The assembled bf16 output against the model of the two epilogues:
     y0 = bf16(e0), y = bf16(float(y0) + e1), e_h the fp32 epilogue of half h
     from the NPU's C16 (100 % bit-equal). The rows past the program sizes are
     not involved: --rows is at most the largest size.
  3. Against torch.mm in bf16 over all rows (relative error under --max-rel).
  4. Saturated C16 values of each half.
Then the time of the two chains (kicks, waits, epilogues, retires) against the
GPU's own GEMM at the same shape.

    python bench/kernels/npu_proj_qwen35.py --model /models/Qwen3.8-27B \\
        [--layer 1] [--rows 4096] [--shift auto|<n>|rms:<r>] [--outliers 8]

--compare-layouts checks the two layouts against each other instead: one
runtime per K half, then one runtime with both halves, opened one after the
other on the same `--layers` and activations (`--rows-list`, both banks,
`--outliers`); it prints each layout's shifts and pinned bytes and requires
the C16 bytes, a_scale and bf16 outputs to be equal (with different shifts the
outputs differ by design and the check reports it):

    python bench/kernels/npu_proj_qwen35.py --model /models/Qwen3.8-27B \\
        --compare-layouts --layers 1,2,62 --rows-list 2048,8192

Needs /dev/accel/accel0, unlimited memlock and strix._C (the NPU runtime with
the chain ELFs, and the npu_chain ops). Exit status 1 when a check fails.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from npu_proj import (
    act_codes,
    bf16,
    c16_model,
    check_rows,
    common_args,
    epilogue_f32,
    equal_frac,
    make_x,
    report_saturation,
    setup,
    time_ms,
    weight_codes,
)
from safetensors import safe_open
from strix_vllm import npu
from strix_vllm.models.qwen3_5 import npu as q35

K = npu.K


def load_layer(model: Path, layer: int) -> torch.Tensor:
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    pre = next(p for p in (f"model.language_model.layers.{layer}.", f"model.layers.{layer}.")
               if p + "linear_attn.in_proj_qkv.weight" in idx)
    parts = []
    for n in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
        with safe_open(model / idx[pre + f"linear_attn.{n}.weight"], "pt") as f:
            parts.append(f.get_tensor(pre + f"linear_attn.{n}.weight"))
    return torch.cat(parts).to(torch.bfloat16)


def run_layout(half_runtimes: bool, weights: dict, rows_list: list, outliers: int, pci: str) -> dict:
    """Opens one layout on `weights`, projects every (layer, rows, bank) and
    returns the shifts, pinned bytes and, per case, C16 of each half, a_scale
    of each half and the bf16 output (on the CPU); closes the runtimes."""
    t0 = time.time()
    runtimes = q35.open_runtimes(weights, pci, half_runtimes=half_runtimes)
    q35._State.runtimes = runtimes
    name = "two runtimes" if half_runtimes else "one runtime"
    out = {"cases": {}}
    try:
        halves = q35._halves()
        out["shifts"] = [rt.info(npu.GDN_IN, q35._SIZES[-1]).shift for rt, *_ in halves]
        out["pinned"] = sum(rt.pinned_bytes for rt in runtimes)
        print(f"{name}: open in {time.time() - t0:.1f} s; shifts (half 0, half 1) {out['shifts']}, "
              f"{out['pinned'] / 2**30:.3f} GiB pinned", flush=True)
        for layer, w in weights.items():
            n = (w() if callable(w) else w).shape[0]
            for rows in rows_list:
                x = make_x(rows, outliers, 2 * K, seed=layer * 100000 + rows)
                for bank in (0, 1):
                    y = torch.empty((rows, n), dtype=torch.bfloat16, device="cuda")
                    seqs = q35._kick(x, layer, bank)
                    rbanks = [bank * st + bo for _, _, st, bo in halves]
                    (r0, *_), (r1, *_) = halves
                    r0.result_into(seqs[0], [(y, 0, n)], rbanks[0])
                    r1.result_into(seqs[1], [(y, 0, n)], rbanks[1], accumulate=True)
                    c16 = [rt.c16(s, b)[:, :n].cpu() for (rt, *_), s, b in zip(halves, seqs, rbanks)]
                    a_sc = [rt.a_scale[b][:rows].cpu() for (rt, *_), b in zip(halves, rbanks)]
                    r0.retire(seqs[0], rbanks[0])
                    r1.retire(seqs[1], rbanks[1])
                    torch.cuda.synchronize()
                    out["cases"][(layer, rows, bank)] = (c16, a_sc, y.cpu())
        for rt in runtimes:
            rt.check()
        out["counters"] = [rt.counters() for rt in runtimes]
    finally:
        for rt in runtimes:
            rt.close()
        q35._State.runtimes = None
    return out


def compare_layouts(a, cfg, model: Path, pci: str) -> bool:
    layers = [int(v) for v in a.layers.split(",")]
    bad = [i for i in layers if cfg["layer_types"][i] != "linear_attention"]
    if bad:
        sys.exit(f"layers {bad} are not GDN layers")
    rows_list = [int(v) for v in a.rows_list.split(",")]
    if max(rows_list) > q35._SIZES[-1]:
        sys.exit(f"--rows at most {q35._SIZES[-1]}")
    weights = {i: (lambda i=i: load_layer(model, i)) for i in layers}
    two = run_layout(True, weights, rows_list, a.outliers, pci)
    one = run_layout(False, weights, rows_list, a.outliers, pci)
    same_shift = two["shifts"] == one["shifts"]
    print(f"shifts: two runtimes {two['shifts']}, one runtime {one['shifts']}"
          f" ({'equal' if same_shift else 'DIFFERENT: outputs are expected to differ, run KLD and GSM8K instead'})",
          flush=True)
    print(f"pinned: two runtimes {two['pinned']} B, one runtime {one['pinned']} B", flush=True)
    print(f"counters after the cases: two runtimes {two['counters']}, one runtime {one['counters']}", flush=True)
    ok = same_shift and two["pinned"] == one["pinned"]
    for key, (c2, s2, y2) in two["cases"].items():
        c1, s1, y1 = one["cases"][key]
        eq_c = [torch.equal(p, q) for p, q in zip(c2, c1)]
        eq_s = [torch.equal(p, q) for p, q in zip(s2, s1)]
        eq_y = torch.equal(y2, y1)
        print(f"layer {key[0]} rows {key[1]} bank {key[2]}: C16 equal {eq_c}, a_scale equal {eq_s}, "
              f"bf16 out equal {eq_y}", flush=True)
        ok &= all(eq_c) and all(eq_s) and eq_y
    return ok


def main() -> None:
    p = argparse.ArgumentParser()
    common_args(p, 4096)
    p.add_argument("--layer", type=int, default=1)
    p.add_argument("--compare-layouts", action="store_true",
                   help="one runtime per K half against one runtime with both halves (see above)")
    p.add_argument("--layers", default="1,2,62", help="--compare-layouts: GDN layers (3, 7, ..., 63 are full attention)")
    p.add_argument("--rows-list", default=None, help="--compare-layouts: row counts (default --rows)")
    a = p.parse_args()
    pci = setup(a)
    torch.manual_seed(0)
    model = Path(a.model)
    cfg = json.loads((model / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    if a.compare_layouts:
        a.rows_list = a.rows_list or str(a.rows)
        ok = compare_layouts(a, cfg, model, pci)
        print("PASS" if ok else "FAIL", flush=True)
        sys.exit(0 if ok else 1)
    while cfg["layer_types"][a.layer] != "linear_attention":
        a.layer += 1
    w = load_layer(model, a.layer)
    n = w.shape[0]
    ba_cols = 2 * cfg["linear_num_value_heads"]
    assert w.shape[1] == 2 * K and n <= npu.pitch(npu.GDN_IN), (w.shape, ba_cols)
    rows = min(a.rows, q35._SIZES[-1])
    print(f"layer {a.layer}: weight {tuple(w.shape)} {w.dtype}, {rows} rows", flush=True)

    t0 = time.time()
    runtimes = q35.open_runtimes({a.layer: w}, pci)
    q35._State.runtimes = runtimes
    # Per half: (runtime, layer id, runtime bank of bank 0).
    halves = [(rt, a.layer + off, bo) for rt, off, _, bo in q35._halves()]
    (r0, l0, b0), (r1, l1, b1) = halves
    shift = [rt.info(npu.GDN_IN, rows).shift for rt, _, _ in halves]
    print(f"{len(runtimes)} runtime(s) open in {time.time() - t0:.1f} s; shifts {shift}", flush=True)
    ok = True
    try:
        x = make_x(rows, a.outliers, 2 * K)
        out = torch.empty((rows, n), dtype=torch.bfloat16, device="cuda")
        # The hook's _assemble, unrolled to read each half's C16 before the retire.
        seqs = q35._kick(x, a.layer, 0)
        r0.result_into(seqs[0], [(out, 0, n)], b0)
        r1.result_into(seqs[1], [(out, 0, n)], b1, accumulate=True)
        c16 = [rt.c16(s, b)[:, :n].clone() for (rt, _, b), s in zip(halves, seqs)]
        a_scale = [rt.a_scale[b][:rows].clone() for rt, _, b in halves]
        r0.retire(seqs[0], b0)
        r1.retire(seqs[1], b1)
        torch.cuda.synchronize()
        for rt in runtimes:
            rt.check()

        sel = check_rows(rows, a.check_rows)
        idx = torch.from_numpy(sel).cuda()
        e = []
        for h, (rt, lid, _) in enumerate(halves):
            xh = x[idx][:, h * K: (h + 1) * K]
            codes_a, a_np = act_codes(xh)
            a_gpu = a_scale[h].cpu().numpy()[sel]
            same_a = int((a_gpu.view(np.uint32) == a_np.view(np.uint32)).sum())
            b = rt.b_scale[(lid, npu.GDN_IN)].cpu().numpy()
            c_want = c16_model(codes_a, weight_codes(w[:, h * K: (h + 1) * K], b), shift[h])
            c_got = c16[h][idx].cpu().numpy()
            f_c = float((c_got == c_want).mean())
            print(f"half {h}: a_scale {same_a} of {len(sel)} equal; C16 vs the integer model "
                  f"{f_c * 100:.4f} % equal", flush=True)
            ok &= same_a == len(sel) and f_c == 1.0
            e.append(epilogue_f32(c_got, shift[h], a_gpu, b))
        y0 = bf16(e[0]).float().numpy()
        want = bf16((y0 + e[1]).astype(np.float32))
        f_y = equal_frac(out[idx].cpu(), want)
        print(f"bf16 out vs the model of the two epilogues: {f_y * 100:.4f} % bit-equal", flush=True)
        ok &= f_y == 1.0

        wg = w.cuda()
        ref = x @ wg.T
        rel = float((out.float() - ref.float()).norm() / ref.float().norm())
        print(f"vs bf16 torch.mm ({rows} rows): relative error {rel:.4%} (bound {a.max_rel:.2%})", flush=True)
        ok &= rel <= a.max_rel
        for h in (0, 1):
            report_saturation(c16[h], f"half {h} C16")

        ws = (w[: n - ba_cols], w[n - ba_cols:])

        def chains():
            s = q35._kick(x, a.layer, 0)
            q35._assemble(ws, x, rows, s, 0)

        npu_ms = time_ms(chains, a.reps)
        for rt in runtimes:
            rt.check()
        gpu_ms = time_ms(lambda: x @ wg.T, a.reps)
        fl = 2 * rows * n * 2 * K
        print(f"{rows} rows: NPU {npu_ms:.1f} ms ({fl / npu_ms / 1e9:.1f} TOPS incl. packs and epilogues), "
              f"GPU {gpu_ms:.1f} ms", flush=True)
    finally:
        for rt in runtimes:
            rt.close()
    print("PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
