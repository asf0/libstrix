# SPDX-License-Identifier: GPL-3.0-only
"""Decode cost of one kernel family, in place: the arm skips it, and its decode
step time against the baseline's is what the family costs inside the captured
graph (kernel time plus its launch gaps). The output is garbage, so run it with
--allow-divergence --workload decode; timings of the kernels left are
data-independent at batch 1 (top-8 routing touches 8 experts either way).

`what`, `+`-separated:

- `gemv`: every strix::w8a16_skinny_gemm call (dense_w8 copies: linears, LM
  head, the HC up mix) returns a zero tensor made at the first call of that
  shape (outside capture);
- `gemv_n=N1;N2`: only those with output width N in the list (e.g. the LM
  head's vocabulary);
- `gemv_not_n=N1;N2`: all but those;
- `dup_n=N1;N2`: those run twice (the second result is returned): the cost
  of one more call in place, with the real output kept;
- `moe`: both strix::moe_decode calls of the routed experts do nothing;
- `moe_w13` / `moe_w2`: only the first (w13, top_k > 1) or second;
- `moe_bf16`: both strix::moe_gemm_bf16 calls of bf16 routed experts do
  nothing (moe_align_block_size and moe_sum still run);
- `gdn`: the GDN layers' core (conv, recurrent update, gated norm:
  QwenGatedDeltaNetAttention._forward_core_rocm / _forward_core /
  _forward_core_fused_norm_packed) returns without writing its output;
- `qsa`: the QSA layers' indexer and sparse attention
  (Qwen4ExpQSAAttention._run_qsa) return without writing their output;
- `hc_norm`: the decode hc_combine_norm (ops.hc._hc_combine_norm, reached
  through the plugin's strix_hc_combine_norm) returns its residual twice;
- `hc_silu`: the hc_silu Triton kernel is not launched;
- `hc_mix`: the decode hc_gate_mix after the up GEMV (ops.hc._hc_gate_mix,
  reached through the plugin's strix_hc_up_gate_mix) returns an empty tensor;
- `moe_sum`: vllm._custom_ops.moe_sum does nothing.

Every skipped op is called from inside an opaque custom op (dense_w8's
vllm::strix_dense_w8_apply, the HC mix, the MoE runner), outside the
torch.compile trace: RECAPTURE_ONLY. At undo one `HOTSKIP {json}` line lists
the skipped (op, rows, N) shapes.
"""
import json

PARAMS = {"what": None}
RECAPTURE_ONLY = True


def patch(what=None):
    import torch
    from hot_swap_ext import counted

    parts = [p for p in str(what or "").split("+") if p]
    if not parts:
        raise ValueError("qwen4_skip: give what=gemv|moe|...")
    ns = torch.ops.strix
    saved = {}
    seen = set()
    gemv_all = "gemv" in parts
    only_n = set()
    not_n = set()
    dup_n = set()
    for p in parts:
        if p.startswith("dup_n="):
            dup_n |= {int(x) for x in p.split("=", 1)[1].split(";") if x}
            continue
        if p.startswith("gemv_n="):
            only_n |= {int(x) for x in p.split("=", 1)[1].split(";") if x}
        elif p.startswith("gemv_not_n="):
            not_n |= {int(x) for x in p.split("=", 1)[1].split(";") if x}
        elif p not in ("gemv", "moe", "moe_w13", "moe_w2", "moe_bf16", "gdn", "qsa",
                       "hc_norm", "hc_silu", "hc_mix", "moe_sum"):
            raise ValueError(f"qwen4_skip: unknown part {p!r}")
    gemv = gemv_all or only_n or not_n or dup_n
    moe = {"moe_w13", "moe_w2"} if "moe" in parts else {
        p for p in parts if p in ("moe_w13", "moe_w2")
    }

    if gemv:
        orig = ns.w8a16_skinny_gemm
        saved["w8a16_skinny_gemm"] = orig
        zeros = {}

        def skinny(w_q, x, w_s, bias, cu, group):
            n = w_s.size(0)
            if n in dup_n:
                seen.add(("dup", x.size(0), n))
                orig(w_q, x, w_s, bias, cu, group)
                return orig(w_q, x, w_s, bias, cu, group)
            skip = (gemv_all and not not_n) or (n in only_n) or (bool(not_n) and n not in not_n)
            if not skip:
                return orig(w_q, x, w_s, bias, cu, group)
            key = (x.size(0), n, x.dtype, x.device)
            seen.add(("gemv", x.size(0), n))
            z = zeros.get(key)
            if z is None:
                z = torch.zeros((x.size(0), n), dtype=x.dtype, device=x.device)
                if not torch.cuda.is_current_stream_capturing():
                    zeros[key] = z
            return z

        ns.w8a16_skinny_gemm = counted(skinny, name="skip.w8a16_skinny_gemm")

    if moe:
        orig_m = ns.moe_decode
        saved["moe_decode"] = orig_m

        def moe_decode(out, act, w, w_scale, ids, weights, top_k, mode, activation):
            first = top_k > 1
            if ("moe_w13" in moe and first) or ("moe_w2" in moe and not first):
                seen.add(("moe_w13" if first else "moe_w2", act.size(0), out.size(1)))
                return None
            return orig_m(out, act, w, w_scale, ids, weights, top_k, mode, activation)

        ns.moe_decode = counted(moe_decode, name="skip.moe_decode")

    if "moe_bf16" in parts:
        saved["moe_gemm_bf16"] = ns.moe_gemm_bf16

        def moe_gemm_bf16(out, x, w, *args, **kwargs):
            seen.add(("moe_bf16", x.size(0), out.size(1)))
            return None

        ns.moe_gemm_bf16 = counted(moe_gemm_bf16, name="skip.moe_gemm_bf16")

    mod_saved = []  # (module, name, original)
    if {"hc_norm", "hc_silu", "hc_mix"} & set(parts):
        from vllm.models.qwen4_exp.amd.ops import hc as hc_ops

        if "hc_norm" in parts:
            def combine_norm(residual, block_output, injection_logits, norm_weight, eps, hc_count):
                seen.add(("hc_norm", residual.size(0), residual.size(1)))
                return residual, residual

            mod_saved.append((hc_ops, "_hc_combine_norm", hc_ops._hc_combine_norm))
            hc_ops._hc_combine_norm = counted(combine_norm, name="skip.hc_combine_norm")
        if "hc_silu" in parts:
            class _NoLaunch:
                def __getitem__(self, grid):
                    def run(*a, **kw):
                        seen.add(("hc_silu", 0, 0))
                    return counted(run, name="skip.hc_silu")

            mod_saved.append((hc_ops, "_hc_silu_kernel", hc_ops._hc_silu_kernel))
            hc_ops._hc_silu_kernel = _NoLaunch()
        if "hc_mix" in parts:
            def gate_mix(x, gate, hc_count):
                seen.add(("hc_mix", x.size(0), x.size(1)))
                return x.new_empty((x.size(0), x.size(1) // hc_count))

            mod_saved.append((hc_ops, "_hc_gate_mix", hc_ops._hc_gate_mix))
            hc_ops._hc_gate_mix = counted(gate_mix, name="skip.hc_gate_mix")
    if "moe_sum" in parts:
        from vllm import _custom_ops as cops

        def moe_sum(input, output, *a, **kw):
            seen.add(("moe_sum", input.size(0), input.size(-1)))

        mod_saved.append((cops, "moe_sum", cops.moe_sum))
        cops.moe_sum = counted(moe_sum, name="skip.moe_sum")

    methods = []  # (class, name, original attribute or None)
    if "gdn" in parts:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention as G,
        )

        for m in ("_forward_core_rocm", "_forward_core", "_forward_core_fused_norm_packed"):
            if hasattr(G, m):
                methods.append((G, m, vars(G).get(m)))
    if "qsa" in parts:
        from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention as Q

        methods.append((Q, "_run_qsa", vars(Q).get("_run_qsa")))
    for cls, m, _ in methods:
        def nothing(self, *a, _tag=f"{cls.__name__}.{m}", **kw):
            seen.add((_tag, 0, 0))
            return None

        setattr(cls, m, counted(nothing, name=f"skip.{cls.__name__}.{m}"))

    def undo() -> None:
        for name, fn in saved.items():
            setattr(ns, name, fn)
        for mod, name, fn in mod_saved:
            setattr(mod, name, fn)
        for cls, m, orig_m in methods:
            if orig_m is None:
                delattr(cls, m)
            else:
                setattr(cls, m, orig_m)
        print("HOTSKIP " + json.dumps({"what": parts, "skipped": sorted(seen)[:40]}), flush=True)

    return undo
