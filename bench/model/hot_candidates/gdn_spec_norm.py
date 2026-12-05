# SPDX-License-Identifier: GPL-3.0-only
"""Qwen GDN layers with a speculative config: the gated RMSNorm of prefill and
mixed batches on strix::gdn_gated_rmsnorm_h128_bf16 instead of FLA's Triton
layer_norm_fwd.

With any speculative config, QwenGatedDeltaNetAttention.forward_cuda routes
every batch through the custom op qwen_gdn_attention_core_fused_norm_packed.
Its spec-decode batches take the fused kernel; every other batch runs
_forward_core and then _rms_norm_gated_cuda (vLLM: FLA layer_norm_fwd), where a
run without a draft applies the layer's RMSNormGated (strix kernel) instead.
The plugin (strix_vllm/norm.py) now rebinds _rms_norm_gated_cuda to the strix
kernel itself; this candidate's FLA path is vLLM's original method either way.

Parameters:
- `time=1`: CUDA events around every _rms_norm_gated_cuda call of at least
  512 rows (`HOTGDNN {json}` per row count at undo), on whichever path runs;
- `strix=0`: keep FLA's kernel (with time=1: a timing-only arm);
- `check=N`: the first N calls of at least 512 rows compare FLA's and strix's
  output with an fp32 reference (`HOTGDNNCHK {json}`).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"time": None, "strix": None, "check": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True


def _ref(x, z, w, eps, act):
    xf, zf, wf = x.float(), z.float(), w.float()
    y = xf * __import__("torch").rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * wf
    g = __import__("torch").sigmoid(zf)
    return y * (zf * g if act == 0 else g)


def patch(time=None, strix=None, check=None):
    import torch
    from hot_swap_ext import counted
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention as cls,
    )

    use_strix = str(strix if strix is not None else 1) != "0"
    timing = str(time or 0) != "0"
    checks = [int(check or 0)]
    orig = cls._rms_norm_gated_cuda
    fla_fn = getattr(orig, "_strix_orig", orig)  # vLLM's, under the plugin's rebinding
    events = []

    def strix_ok(self, x, z):
        norm = self.norm
        return (
            getattr(norm, "_strix_kernel", None) is not None
            and norm.norm_before_gate
            and getattr(norm, "bias", None) is None
            and x.dtype == z.dtype == torch.bfloat16
            and x.shape[-1] == 128
        )

    def run(self, x, z, out):
        if use_strix and strix_ok(self, x, z):
            act = 1 if self.norm.activation == "sigmoid" else 0
            out.copy_(torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(
                x, z, self.norm.weight, self.norm.eps, act))
        else:
            fla_fn(self, x, z, out)

    def _rms_norm_gated_cuda(self, x, output_gate, out):
        n = x.shape[0]
        if n < 512 or torch.cuda.is_current_stream_capturing():
            return run(self, x, output_gate, out)
        if checks[0] > 0 and strix_ok(self, x, output_gate):
            checks[0] -= 1
            act = 1 if self.norm.activation == "sigmoid" else 0
            ref = _ref(x, output_gate, self.norm.weight, self.norm.eps, act)
            fla = torch.empty_like(out)
            fla_fn(self, x, output_gate, fla)
            mine = torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(
                x, output_gate, self.norm.weight, self.norm.eps, act)
            scale = ref.abs().max().item()
            print("HOTGDNNCHK " + json.dumps({
                "rows": n, "ref_absmax": round(scale, 4),
                "fla_maxerr": (fla.float() - ref).abs().max().item(),
                "strix_maxerr": (mine.float() - ref).abs().max().item(),
                "fla_meanerr": (fla.float() - ref).abs().mean().item(),
                "strix_meanerr": (mine.float() - ref).abs().mean().item(),
                "strix_vs_fla_max": (mine.float() - fla.float()).abs().max().item(),
            }), flush=True)
        if not timing:
            return run(self, x, output_gate, out)
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        res = run(self, x, output_gate, out)
        b.record()
        events.append((n, a, b))
        return res

    cls._rms_norm_gated_cuda = counted(_rms_norm_gated_cuda,
                                       name="QwenGatedDeltaNetAttention._rms_norm_gated_cuda")

    def undo():
        cls._rms_norm_gated_cuda = orig
        if events:
            torch.cuda.synchronize()
            acc = defaultdict(lambda: [0, 0.0])
            for n, a, b in events:
                acc[n][0] += 1
                acc[n][1] += a.elapsed_time(b)
            for n, (calls, ms) in sorted(acc.items()):
                print("HOTGDNN " + json.dumps({"rows": n, "calls": calls, "ms": round(ms, 3),
                                               "ms_per_call": round(ms / calls, 4),
                                               "strix": use_strix}), flush=True)
            events.clear()

    return undo
