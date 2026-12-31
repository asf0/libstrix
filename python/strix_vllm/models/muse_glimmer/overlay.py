# SPDX-License-Identifier: GPL-3.0-only
"""Load-time GSQ-RCO dense overlay for Muse-Glimmer-1.5-30B (`STRIX_MUSE_OVERLAY`).

Reuses `apply_dense_overlay` from `mistral5.overlay` so `lut16g32`, `w5g32`,
`w4g32`, `w8g32` (re-packed to `w8g128` at load time), and `norm` tensors apply
identically onto `MuseGlimmerForCausalLM` / `MuseGlimmerForConditionalGeneration`
without modifying the stock BF16 checkpoint or its vision encoder / DFlash2 draft.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path

import torch

from strix_vllm import disabled
from strix_vllm.overlay_io import resolve_baked_overlay

_installed = False


def _can_prerotate(mod) -> bool:
    if mod is None:
        return False
    if not getattr(mod, "_strix_hadamard128", False):
        return False
    if getattr(mod, "tp_size", 1) != 1:
        return False
    if getattr(mod, "bias", None) is not None:
        return False
    qm = getattr(mod, "quant_method", None)
    return qm is not None and hasattr(qm, "apply_prerotated")


def _configure_h128_decode_fusions(root: torch.nn.Module) -> None:
    """Enable fused norm/silu/gate-mul + Hadamard-128 in decode/verify graphs
    when the loaded overlay carries `_strix_hadamard128=True` projections."""
    lm = getattr(root, "language_model", root)
    inner = getattr(lm, "model", lm)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return
    norm_ok = (
        not disabled("gemma_rmsnorm")
        and hasattr(torch.ops, "strix")
        and hasattr(torch.ops.strix, "gemma_rmsnorm_bf16")
    )
    gate_ok = (
        not disabled("qwen3_5_gate_mul")
        and hasattr(torch.ops, "strix")
        and hasattr(torch.ops.strix, "fused_sigmoid_gate_mul_bf16")
    )
    silu_ok = (
        not disabled("flint_silu_mul")
        and hasattr(torch.ops, "strix")
        and hasattr(torch.ops.strix, "flint_silu_and_mul_bf16")
    )
    n_attn_in = n_oproj = n_mlp_in = n_down = 0
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        in_ln = getattr(layer, "input_layernorm", None)
        pa_ln = getattr(layer, "post_attention_layernorm", None)
        pf_ln = getattr(layer, "pre_feedforward_layernorm", None)
        pff_ln = getattr(layer, "post_feedforward_layernorm", None)
        if attn is None or mlp is None:
            continue
        h_dim = int(in_ln.weight.numel()) if in_ln is not None and hasattr(in_ln, "weight") else 0
        attn_in_h128 = (
            norm_ok
            and 1032 <= h_dim <= 8192
            and h_dim % 128 == 0
            and not getattr(attn, "use_fused_qk", False)
            and _can_prerotate(getattr(attn, "qkv_proj", None))
            and _can_prerotate(getattr(attn, "output_gate_proj", None))
        )
        q_dim = int(getattr(attn, "q_size", 0))
        oproj_h128 = (
            gate_ok
            and q_dim > 0
            and q_dim % 128 == 0
            and getattr(attn, "output_gate_proj", None) is not None
            and not getattr(attn, "use_fused_qk", False)
            and _can_prerotate(getattr(attn, "o_proj", None))
        )
        mlp_in_h128 = (
            norm_ok
            and 1032 <= h_dim <= 8192
            and h_dim % 128 == 0
            and _can_prerotate(getattr(mlp, "gate_up_proj", None))
        )
        inter_dim = 0
        dp = getattr(mlp, "down_proj", None)
        if dp is not None and hasattr(dp, "weight"):
            gu = getattr(mlp, "gate_up_proj", None)
            if gu is not None and hasattr(gu, "weight"):
                inter_dim = int(gu.weight.size(0)) // 2
        down_h128 = (
            silu_ok
            and inter_dim > 0
            and inter_dim % 128 == 0
            and _can_prerotate(dp)
        )
        if (attn_in_h128 or oproj_h128 or mlp_in_h128 or down_h128) and all(
            ln is not None and hasattr(ln, "weight")
            for ln in (in_ln, pa_ln, pf_ln, pff_ln)
        ):
            layer._strix_h128_attn_in = attn_in_h128
            layer._strix_h128_oproj = oproj_h128
            layer._strix_h128_mlp_in = mlp_in_h128
            layer._strix_h128_down = down_h128
            layer._strix_in_eps = float(in_ln.variance_epsilon)
            layer._strix_pa_eps = float(pa_ln.variance_epsilon)
            layer._strix_pf_eps = float(pf_ln.variance_epsilon)
            layer._strix_pff_eps = float(pff_ln.variance_epsilon)
            layer._strix_h128_fused = True
        n_attn_in += int(attn_in_h128)
        n_oproj += int(oproj_h128)
        n_mlp_in += int(mlp_in_h128)
        n_down += int(down_h128)
    if n_attn_in or n_oproj or n_mlp_in or n_down:
        _log(
            f"muse_glimmer decode H128 fusions: {n_attn_in} attn_in, "
            f"{n_oproj} o_proj, {n_mlp_in} mlp_in, {n_down} down_proj"
        )


def _run_attn_fused(
    attn,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    in_prerotated: bool,
    oproj_h128: bool,
) -> torch.Tensor:
    if in_prerotated:
        qkv = attn.qkv_proj.quant_method.apply_prerotated(
            attn.qkv_proj, hidden_states, None
        )
    else:
        qkv, _ = attn.qkv_proj(hidden_states)
    q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)

    q = q.reshape(-1, attn.head_dim)
    q = attn.qk_norm(q).reshape(-1, attn.q_size) * attn.scale_query_by
    k = k.reshape(-1, attn.head_dim)
    k = attn.qk_norm(k).reshape(-1, attn.kv_size)
    q = q.to(v.dtype)
    k = k.to(v.dtype)

    if attn.rotary_emb is not None:
        q, k = attn.rotary_emb(positions, q, k)

    attn_output = attn.attn(q, k, v)

    if in_prerotated:
        gate = attn.output_gate_proj.quant_method.apply_prerotated(
            attn.output_gate_proj, hidden_states, None
        )
    else:
        gate, _ = attn.output_gate_proj(hidden_states)

    if oproj_h128:
        gated = torch.empty_like(attn_output)
        torch.ops.strix.fused_sigmoid_gate_mul_bf16(
            gated, attn_output.contiguous(), gate, True
        )
        return attn.o_proj.quant_method.apply_prerotated(attn.o_proj, gated, None)
    attn_output = torch.sigmoid(gate) * attn_output
    output, _ = attn.o_proj(attn_output)
    return output


def _run_mlp_fused(
    mlp,
    x: torch.Tensor,
    in_prerotated: bool,
    down_h128: bool,
) -> torch.Tensor:
    if in_prerotated:
        gate_up = mlp.gate_up_proj.quant_method.apply_prerotated(
            mlp.gate_up_proj, x, None
        )
    else:
        gate_up, _ = mlp.gate_up_proj(x)

    if down_h128:
        act = torch.empty(
            (gate_up.shape[0], gate_up.shape[1] // 2),
            dtype=gate_up.dtype,
            device=gate_up.device,
        )
        torch.ops.strix.flint_silu_and_mul_bf16(act, gate_up, True)
        return mlp.down_proj.quant_method.apply_prerotated(mlp.down_proj, act, None)
    act = mlp.act_fn(gate_up)
    out, _ = mlp.down_proj(act)
    return out


def _install_h128_forward_hooks(mg_mod) -> None:
    """Install Dynamo/CUDA-graph-safe fused H128 forward hook on
    MuseGlimmerDecoderLayer (inactive unless `_strix_h128_fused` is set at
    overlay load time; direct calls to `self_attn`/`mlp` stay untouched)."""
    dec_cls = getattr(mg_mod, "MuseGlimmerDecoderLayer", None)
    if dec_cls is not None and not getattr(dec_cls.forward, "_strix_h128_hook", False):
        orig_dec = dec_cls.forward

        @functools.wraps(orig_dec)
        def _dec_forward(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None,
            *args,
            **kwargs,
        ):
            if (
                not getattr(self, "_strix_h128_fused", False)
                or args
                or kwargs
                or hidden_states.dtype != torch.bfloat16
                or hidden_states.ndim != 2
            ):
                return orig_dec(self, positions, hidden_states, residual, *args, **kwargs)

            residual = hidden_states
            h_in = torch.empty_like(hidden_states)
            torch.ops.strix.gemma_rmsnorm_bf16(
                h_in,
                hidden_states,
                self.input_layernorm.weight,
                self._strix_in_eps,
                None,
                None,
                self._strix_h128_attn_in,
            )
            if self._strix_h128_attn_in or self._strix_h128_oproj:
                attn_out = _run_attn_fused(
                    self.self_attn,
                    positions,
                    h_in,
                    self._strix_h128_attn_in,
                    self._strix_h128_oproj,
                )
            else:
                attn_out = self.self_attn(positions=positions, hidden_states=h_in)
            post_attn = torch.empty_like(attn_out)
            torch.ops.strix.gemma_rmsnorm_bf16(
                post_attn,
                attn_out,
                self.post_attention_layernorm.weight,
                self._strix_pa_eps,
                None,
                None,
                False,
            )
            h_mlp = torch.empty_like(post_attn)
            res_mid = torch.empty_like(residual)
            torch.ops.strix.gemma_rmsnorm_bf16(
                h_mlp,
                post_attn,
                self.pre_feedforward_layernorm.weight,
                self._strix_pf_eps,
                residual,
                res_mid,
                self._strix_h128_mlp_in,
            )
            if self._strix_h128_mlp_in or self._strix_h128_down:
                mlp_out = _run_mlp_fused(
                    self.mlp,
                    h_mlp,
                    self._strix_h128_mlp_in,
                    self._strix_h128_down,
                )
            else:
                mlp_out = self.mlp(h_mlp)
            post_ffn = torch.empty_like(mlp_out)
            torch.ops.strix.gemma_rmsnorm_bf16(
                post_ffn,
                mlp_out,
                self.post_feedforward_layernorm.weight,
                self._strix_pff_eps,
                None,
                None,
                False,
            )
            hidden_states = res_mid + post_ffn
            return hidden_states, res_mid

        _dec_forward._strix_h128_hook = True  # type: ignore[attr-defined]
        dec_cls.forward = _dec_forward


def _log(msg: str) -> None:
    try:
        from vllm.logger import init_logger

        init_logger("vllm.strix_vllm.models.muse_glimmer.overlay").info(
            "libstrix: %s", msg
        )
    except Exception:
        logging.getLogger(__name__).info("libstrix: %s", msg)


def _import_muse_glimmer_module():
    for _mod in (
        "vllm.models.muse_glimmer.common.model",
        "vllm.models.muse_glimmer",
        "vllm.model_executor.models.muse_glimmer",
    ):
        try:
            mg_mod = __import__(_mod, fromlist=["MuseGlimmerForCausalLM"])
            if hasattr(mg_mod, "MuseGlimmerForCausalLM"):
                return mg_mod
        except ImportError:
            continue
    return None


def register() -> None:
    """Hook MuseGlimmer `load_weights` for explicit or baked dense overlays."""
    global _installed
    if _installed or disabled("muse_overlay"):
        return

    mg_mod = _import_muse_glimmer_module()
    if mg_mod is None:
        return

    from strix_vllm.models.mistral5.overlay import apply_dense_overlay

    hooked = 0
    for cls_name in ("MuseGlimmerForCausalLM", "MuseGlimmerForConditionalGeneration"):
        cls = getattr(mg_mod, cls_name, None)
        if cls is None:
            continue
        orig_init = cls.__init__
        if not getattr(orig_init, "_strix_overlay_init", False):
            def _make_init(fn):
                @functools.wraps(fn)
                def _init(self, *args, **kwargs):
                    fn(self, *args, **kwargs)
                    vllm_cfg = kwargs.get("vllm_config")
                    mcfg = getattr(vllm_cfg, "model_config", None)
                    if mcfg is not None:
                        self._strix_model_source = mcfg.model
                        self._strix_model_revision = mcfg.revision

                _init._strix_overlay_init = True  # type: ignore[attr-defined]
                return _init

            cls.__init__ = _make_init(orig_init)

        orig = cls.load_weights
        if getattr(orig, "_strix_overlay", False):
            continue

        def _make_loader(orig_fn):
            @functools.wraps(orig_fn)
            def _load_weights(self, weights):
                loaded = orig_fn(self, weights)
                if not getattr(self, "_strix_dense_overlay_applied", False):
                    ov_spec: str | Path | None = (
                        os.environ.get("STRIX_MUSE_OVERLAY", "").strip() or None
                    )
                    if ov_spec is None:
                        ov_spec = resolve_baked_overlay(
                            self,
                            getattr(self, "_strix_model_source", None),
                            revision=getattr(self, "_strix_model_revision", None),
                            env_name="muse_baked_overlay",
                        )
                    if ov_spec is not None:
                        counts = apply_dense_overlay(
                            self,
                            ov_spec,
                            loaded_weights=loaded if isinstance(loaded, set) else None,
                        )
                        self._strix_dense_overlay_applied = True
                        _log(
                            f"muse_glimmer dense overlay {os.path.basename(str(ov_spec))}: "
                            + ", ".join(f"{k}={v}" for k, v in counts.items() if v)
                        )
                        _configure_h128_decode_fusions(self)
                return loaded

            _load_weights._strix_overlay = True  # type: ignore[attr-defined]
            return _load_weights

        cls.load_weights = _make_loader(orig)
        hooked += 1

    if hooked:
        _install_h128_forward_hooks(mg_mod)
        _installed = True
