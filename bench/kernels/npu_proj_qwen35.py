# SPDX-License-Identifier: GPL-3.0-only
"""The Qwen3.8-27B (Qwen3_5) GDN projection on the NPU: two K halves, two chains.

One layer's `in_proj_qkvz` + `in_proj_ba` (16,480 x 5,120) runs as two
2,560-wide chains from two runtimes (strix_vllm.qwen3_5_npu), each half with its
own per-row activation scale; half 0's epilogue writes the bf16 projection and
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

Needs /dev/accel/accel0, unlimited memlock, libstrix_npu.so with the chain
ELFs and strix._C with the npu_chain ops. Exit status 1 when a check fails.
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
from strix_vllm import qwen3_5_npu as q35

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


def main() -> None:
    p = argparse.ArgumentParser()
    common_args(p, 4096)
    p.add_argument("--layer", type=int, default=1)
    a = p.parse_args()
    pci = setup(a)
    torch.manual_seed(0)
    model = Path(a.model)
    cfg = json.loads((model / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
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
    r0, r1 = runtimes
    shift = [rt.info(npu.GDN_IN, rows).shift for rt in runtimes]
    print(f"two runtimes open in {time.time() - t0:.1f} s; shifts {shift}", flush=True)
    ok = True
    try:
        x = make_x(rows, a.outliers, 2 * K)
        out = torch.empty((rows, n), dtype=torch.bfloat16, device="cuda")
        # The hook's _assemble, unrolled to read each half's C16 before the retire.
        seqs = q35._kick(x, a.layer, 0)
        r0.result_into(seqs[0], [(out, 0, n)], 0)
        r1.result_into(seqs[1], [(out, 0, n)], 0, accumulate=True)
        c16 = [rt.c16(s, 0)[:, :n].clone() for rt, s in zip(runtimes, seqs)]
        a_scale = [rt.a_scale[0][:rows].clone() for rt in runtimes]
        r0.retire(seqs[0], 0)
        r1.retire(seqs[1], 0)
        torch.cuda.synchronize()
        for rt in runtimes:
            rt.check()

        sel = check_rows(rows, a.check_rows)
        idx = torch.from_numpy(sel).cuda()
        e = []
        for h, rt in enumerate(runtimes):
            xh = x[idx][:, h * K: (h + 1) * K]
            codes_a, a_np = act_codes(xh)
            a_gpu = a_scale[h].cpu().numpy()[sel]
            same_a = int((a_gpu.view(np.uint32) == a_np.view(np.uint32)).sum())
            b = rt.b_scale[(a.layer, npu.GDN_IN)].cpu().numpy()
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
