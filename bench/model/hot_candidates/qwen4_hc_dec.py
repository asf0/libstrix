# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4-35B-A3B: the HC combine_and_mix of every GatedResidual with an
injection (80 of the 81 per step) as one custom op, whose decode rows (1-8)
run strix::hc_dec_mix (two kernels on dense_w8's int8 copies) instead of
hc_combine_norm, the down GEMV, hc_silu, the up GEMV and hc_gate_mix. Other
row counts take the current chain inside the op (the plugin's
strix_hc_combine_norm, the down linear's own quant method, hc_silu, the
plugin's up-gate mix). Traced code changes: run with --recompile.

- `lib`: a side library of hc_dec_mix (bench/model/hot_hip_build.py); none:
  torch.ops.strix.hc_dec_mix of the image.
- `fused=0`: every call takes the current chain (the control arm: the op
  boundary alone).
- `check=N`: the first live prefill call of N layers also runs its first 1,
  4 and 8 rows (real activations) through hc_dec_mix, the current decode
  chain and an fp32 reference (dequantized int8 weights, fp32 arithmetic):
  errors relative to the reference's max |value| of out, the block input and
  the injection, one `HOTHCDEC {json}` line per check at undo.

    --arm hc=bench/model/hot_candidates/qwen4_hc_dec.py:lib=/work/profiles/hot-ab/hip/hc_dec_mix_<tag>.so --recompile
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"lib": None, "fused": None, "check": None}

_OPS: dict[str, object] = {}


def _chain(residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low, layers):
    """The current decode / prefill chain, as the traced model ran it."""
    import torch
    from strix_vllm.qwen4_exp import _hc_unfused, _hc_up_gate_mix

    out, xn = torch.ops.vllm.strix_hc_combine_norm(
        residual, block_output, injection, norm_w, eps, hc)
    lin = layers[w_down.data_ptr()]
    down = lin.quant_method.apply(lin, xn)
    from vllm.models.qwen4_exp.amd.ops import hc as hc_ops

    lowrank = hc_ops._hc_silu(down[:, :low], hc)
    y = _hc_up_gate_mix(xn, lowrank, w_up, hc, _hc_unfused)
    return out, y, down[:, low:low + hc]


def _fused_ok(residual, w_down, w_up, hc, low):
    from strix_vllm import dense_w8

    n = residual.shape[0]
    if not (1 <= n <= 8 and hc == 4 and residual.stride(1) == 1 and residual.stride(0) % 8 == 0):
        return None
    wd8, wu8 = dense_w8.lookup(w_down), dense_w8.lookup(w_up)
    if wd8 is None or wu8 is None or wd8[2] != 128 or wu8[2] != 128:
        return None
    if w_down.shape[0] % 16 or low % 128 or w_up.shape[1] != low:
        return None
    return wd8, wu8


def _fused(packet, residual, block_output, injection, norm_w, wd8, wu8, eps, hc, low):
    import torch

    n, d = residual.shape
    nd = wd8[0].shape[0]
    out = torch.empty_like(residual)
    xn = torch.empty_like(residual)
    down = residual.new_empty((n, nd))
    y = residual.new_empty((n, d // hc))
    part = torch.empty((hc, n, nd), dtype=torch.float32, device=residual.device)
    packet(out, xn, down, y, part, residual, block_output.contiguous(), injection, norm_w,
           wd8[0], wd8[1], wu8[0], wu8[1], float(eps))
    return out, y, down[:, low:low + hc]


def _fp32_ref(residual, block_output, injection, norm_w, wd8, wu8, eps, hc, low):
    import torch

    def deq(w8):
        w_q, w_s, group, _ = w8
        k = w_s.shape[1] * group
        w = w_q[:, :k].float() - 128.0
        return (w.view(w.shape[0], -1, group) * w_s.float().unsqueeze(-1)).view(w.shape[0], k)

    r = residual.float()
    n, d = r.shape
    c = d // hc
    g = 2.0 * torch.sigmoid(injection.float() / hc)  # [n, hc]
    out = r + (block_output.float().unsqueeze(1) * g.unsqueeze(-1)).reshape(n, d)
    o = out.view(n, hc, c)
    xn = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)).view(n, d) * (1.0 + norm_w.float())
    down = xn @ deq(wd8).t()
    lr = down[:, :low] / hc
    lr = lr * torch.sigmoid(lr)
    gate = lr @ deq(wu8).t()
    y = (torch.sigmoid(gate) * xn).view(n, hc, c).mean(1)
    return out, y, down[:, low:low + hc]


def _check(packet, st, residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low):
    """fused vs chain vs fp32 on the first 1 / 4 / 8 rows of a live prefill call."""
    import torch

    for r in (1, 4, 8):
        args = (residual[:r].contiguous(), block_output[:r].contiguous(),
                injection[:r].clone(), norm_w)
        ok = _fused_ok(args[0], w_down, w_up, hc, low)
        rec = {"rows": r, "layer": st["layer_ids"].get(w_down.data_ptr())}
        try:
            f = _fused(packet, *args, ok[0], ok[1], eps, hc, low)
            c = _chain(*args, w_down, w_up, eps, hc, low, st["layers"])
            ref = _fp32_ref(*args, ok[0], ok[1], eps, hc, low)
            for nm, i in (("out", 0), ("y", 1), ("inj", 2)):
                scale = float(ref[i].abs().max()) or 1.0
                rec[nm] = {
                    "fused_rel": round(float((f[i].float() - ref[i]).abs().max()) / scale, 6),
                    "chain_rel": round(float((c[i].float() - ref[i]).abs().max()) / scale, 6),
                    "fused_vs_chain_rel": round(
                        float((f[i].float() - c[i].float()).abs().max()) / scale, 6),
                    "ref_absmax": round(scale, 4),
                }
        except Exception as e:
            rec["error"] = repr(e)[:300]
        st["records"].append(rec)


def patch(lib=None, fused=None, check=None):
    import torch
    import hot_swap_ext
    from hot_swap_ext import counted
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear
    from vllm.models.qwen4_exp.amd import hyperconnection as hcm
    from vllm.utils.torch_utils import direct_register_custom_op

    from _runner import model_runner

    use_fused = str(fused if fused is not None else 1) != "0"
    n_check = int(check or 0)
    if lib:
        from _hip import load

        meta, packet, _ = load(lib)
        tag = meta["namespace"]
    elif use_fused or n_check:
        packet = torch.ops.strix.hc_dec_mix
        tag = "builtin"
    else:
        packet, tag = None, "chain"

    model = model_runner().model
    layers, layer_ids = {}, {}  # down weight data_ptr -> its linear / index
    for mod in model.modules():
        if isinstance(mod, hcm.GatedResidual) and mod.use_combine:
            lin = mod.input_mix_weight_down_block_inject
            layer_ids[lin.weight.data_ptr()] = len(layers)
            layers[lin.weight.data_ptr()] = lin

    # Ops and their state outlive this module (imported again at every swap).
    registry = getattr(hot_swap_ext, "_QWEN4_HC_OPS", None)
    if registry is None:
        registry = hot_swap_ext._QWEN4_HC_OPS = {}
    name = f"strix_hot_hc_cam_{tag}_{int(use_fused)}"
    st = {"layers": layers, "layer_ids": layer_ids, "checks_left": n_check, "records": [],
          "packet": packet, "checked": set()}
    if name not in registry:
        def op(residual: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor,
               norm_w: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, eps: float,
               hc: int, low: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            cur = registry[name]["state"]
            ok = _fused_ok(residual, w_down, w_up, hc, low) if use_fused else None
            if (ok is None and cur["checks_left"] > 0 and residual.shape[0] > 8
                    and cur["packet"] is not None
                    and not torch.cuda.is_current_stream_capturing()
                    and w_down.data_ptr() not in cur["checked"]
                    and _fused_ok(residual[:1], w_down, w_up, hc, low) is not None):
                cur["checked"].add(w_down.data_ptr())
                cur["checks_left"] -= 1
                _check(cur["packet"], cur, residual, block_output, injection, norm_w, w_down,
                       w_up, eps, hc, low)
            if ok is None:
                return _chain(residual, block_output, injection, norm_w, w_down, w_up, eps,
                              hc, low, cur["layers"])
            return _fused(cur["packet"], residual, block_output, injection, norm_w, ok[0],
                          ok[1], eps, hc, low)

        def op_fake(residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low):
            n, d = residual.shape
            down = residual.new_empty((n, w_down.shape[0]))
            return (residual.new_empty(residual.shape), residual.new_empty((n, d // hc)),
                    down[:, low:low + hc])

        if not hasattr(torch.ops.vllm, name):
            direct_register_custom_op(op_name=name, op_func=op, fake_impl=op_fake)
        registry[name] = {"op": getattr(torch.ops.vllm, name)}
    registry[name]["state"] = st
    cam_op = registry[name]["op"]

    cls = hcm.GatedResidual
    orig = cls.combine_and_mix

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if not (self.use_combine
                and isinstance(self.input_mix_weight_up, ReplicatedLinear)
                and isinstance(self.input_mix_weight_down_block_inject, MergedColumnParallelLinear)):
            return orig(self, hidden_states, prev_block_output, prev_injection)
        return cam_op(hidden_states, prev_block_output, prev_injection, self.hc_norm.weight,
                      self.input_mix_weight_down_block_inject.weight,
                      self.input_mix_weight_up.weight, self.config.rms_norm_eps,
                      self.hc_count, self.hc_lowrank)

    cls.combine_and_mix = counted(combine_and_mix, "GatedResidual.combine_and_mix")

    def undo() -> None:
        cls.combine_and_mix = orig
        for rec in st["records"]:
            print("HOTHCDEC " + json.dumps(rec), flush=True)
        st["records"].clear()

    return undo
