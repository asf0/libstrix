# SPDX-License-Identifier: GPL-3.0-only
"""Load-time GSQ-RCO dense overlay for Gemma-4 (`STRIX_GEMMA4_OVERLAY`).

Reuses `apply_dense_overlay` from `mistral5.overlay` so `lut16g32`, `w5g32`,
`w4g32`, `w8g32` (re-packed to `w8g128` at load time), `hadamard128`, and `norm`
tensors apply cleanly onto Gemma-4 checkpoints (explicit env or baked
`strix_overlay.safetensors`) without touching vision/audio towers or drafters.

When `_strix_hadamard128=True` projections are present on non-MoE Gemma-4
decoder layers, installs CUDA-graph-safe fused `hadamard128=True` decode/verify
hooks on `Gemma4DecoderLayer.forward` (using `flint_rms_norm_bf16` for
`input_layernorm` / `pre_feedforward_layernorm` and `gelu_tanh_and_mul_bf16`
for `mlp.act_fn`) so `qkv_proj`, `gate_up_proj`, and `down_proj` run via
`apply_prerotated` with zero standalone `hadamard128` calls.
"""

from __future__ import annotations

import functools
import importlib
import logging

import torch

from strix_vllm import disabled

_installed = False


def _log(msg: str) -> None:
    try:
        from vllm.logger import init_logger

        init_logger("vllm.strix_vllm.models.gemma4.overlay").info(
            "libstrix: %s", msg
        )
    except Exception:
        logging.getLogger(__name__).info("libstrix: %s", msg)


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
    """Enable fused norm/GeGLU + Hadamard-128 in decode/verify graphs when the
    loaded overlay carries `_strix_hadamard128=True` projections."""
    lm = getattr(root, "language_model", root)
    inner = getattr(lm, "model", lm)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return
    norm_ok = (
        not disabled("flint_norm")
        and hasattr(torch.ops, "strix")
        and hasattr(torch.ops.strix, "flint_rms_norm_bf16")
    )
    gelu_ok = (
        not disabled("gelu_tanh_mul")
        and hasattr(torch.ops, "strix")
        and hasattr(torch.ops.strix, "gelu_tanh_and_mul_bf16")
    )
    n_attn_in = n_mlp_in = n_down = 0
    for layer in layers:
        if getattr(layer, "enable_moe_block", False):
            continue
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        in_ln = getattr(layer, "input_layernorm", None)
        pa_ln = getattr(layer, "post_attention_layernorm", None)
        pf_ln = getattr(layer, "pre_feedforward_layernorm", None)
        pff_ln = getattr(layer, "post_feedforward_layernorm", None)
        if attn is None or mlp is None:
            continue
        if any(
            ln is None
            or not hasattr(ln, "weight")
            or getattr(ln, "variance_size_override", None) is not None
            for ln in (in_ln, pa_ln, pf_ln, pff_ln)
        ):
            continue
        h_dim = int(in_ln.weight.numel())
        h_ok = norm_ok and 128 <= h_dim <= 8192 and h_dim % 128 == 0
        attn_in_h128 = (
            h_ok
            and not getattr(attn, "is_kv_shared_layer", False)
            and getattr(attn, "fast_prefill_reader_layer_name", None) is None
            and _can_prerotate(getattr(attn, "qkv_proj", None))
        )
        mlp_in_h128 = h_ok and _can_prerotate(getattr(mlp, "gate_up_proj", None))

        dp = getattr(mlp, "down_proj", None)
        gu = getattr(mlp, "gate_up_proj", None)
        inter_dim = (
            int(gu.weight.size(0)) // 2
            if gu is not None and hasattr(gu, "weight")
            else 0
        )
        act_fn = getattr(mlp, "act_fn", None)
        down_h128 = (
            gelu_ok
            and inter_dim > 0
            and inter_dim % 128 == 0
            and getattr(act_fn, "approximate", None) == "tanh"
            and _can_prerotate(dp)
        )
        if attn_in_h128 or mlp_in_h128 or down_h128:
            layer._strix_h128_attn_in = attn_in_h128
            layer._strix_h128_mlp_in = mlp_in_h128
            layer._strix_h128_down = down_h128
            layer._strix_in_eps = float(in_ln.variance_epsilon)
            layer._strix_pf_eps = float(pf_ln.variance_epsilon)
            layer._strix_h128_fused = True
        n_attn_in += int(attn_in_h128)
        n_mlp_in += int(mlp_in_h128)
        n_down += int(down_h128)
    if n_attn_in or n_mlp_in or n_down:
        _log(
            f"gemma4 decode H128 fusions: {n_attn_in} attn_in, "
            f"{n_mlp_in} mlp_in, {n_down} down_proj"
        )


def _run_attn_fused(
    attn,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    in_prerotated: bool,
) -> torch.Tensor:
    if in_prerotated:
        qkv = attn.qkv_proj.quant_method.apply_prerotated(
            attn.qkv_proj, hidden_states, None
        )
    else:
        qkv, _ = attn.qkv_proj(hidden_states)
    q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)

    q = attn.q_norm(q.unflatten(-1, (attn.num_heads, attn.head_dim))).flatten(-2, -1)
    k = attn.k_norm(k.unflatten(-1, (attn.num_kv_heads, attn.head_dim))).flatten(
        -2, -1
    )
    q, k = attn.rotary_emb(positions, q, k)
    v = attn.v_norm(v.unflatten(-1, (attn.num_kv_heads, attn.head_dim))).flatten(
        -2, -1
    )
    attn_output = attn.attn(q, k, v)
    output, _ = attn.o_proj(attn_output)
    return output


def _run_mlp_fused(
    mlp,
    hidden_states: torch.Tensor,
    in_prerotated: bool,
    down_h128: bool,
) -> torch.Tensor:
    if in_prerotated:
        gate_up = mlp.gate_up_proj.quant_method.apply_prerotated(
            mlp.gate_up_proj, hidden_states, None
        )
    else:
        gate_up, _ = mlp.gate_up_proj(hidden_states)

    if down_h128:
        act = torch.empty(
            (gate_up.shape[0], gate_up.shape[1] // 2),
            dtype=gate_up.dtype,
            device=gate_up.device,
        )
        torch.ops.strix.gelu_tanh_and_mul_bf16(act, gate_up, True)
        return mlp.down_proj.quant_method.apply_prerotated(mlp.down_proj, act, None)
    act = mlp.act_fn(gate_up)
    out, _ = mlp.down_proj(act)
    return out


def _install_h128_forward_hooks(g4_mod) -> None:
    """Wrap `Gemma4DecoderLayer.forward` to fuse H128 into norm & GeGLU on
    decode/verify graphs while leaving `self_attn`/`mlp` untouched."""
    layer_cls = getattr(g4_mod, "Gemma4DecoderLayer", None)
    if layer_cls is None:
        return
    orig_fwd = layer_cls.forward
    if getattr(orig_fwd, "_strix_h128_hook", False):
        return

    @functools.wraps(orig_fwd)
    def _layer_forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        per_layer_input: torch.Tensor | None = None,
        **kwargs,
    ):
        if (
            not getattr(self, "_strix_h128_fused", False)
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_cuda
            or hidden_states.dim() != 2
            or kwargs.get("sp_num_tokens") is not None
            or getattr(self.self_attn, "fast_prefill_reader_layer_name", None)
            is not None
        ):
            return orig_fwd(
                self,
                positions,
                hidden_states,
                residual,
                per_layer_input=per_layer_input,
                **kwargs,
            )

        residual = hidden_states
        if self._strix_h128_attn_in:
            h_attn = torch.empty_like(residual)
            torch.ops.strix.flint_rms_norm_bf16(
                h_attn,
                residual,
                self.input_layernorm.weight.data,
                None,
                self._strix_in_eps,
                True,
            )
            hidden_states = _run_attn_fused(
                self.self_attn, positions, h_attn, True
            )
        else:
            hidden_states = self.input_layernorm(residual)
            hidden_states = self.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                **kwargs,
            )

        hidden_states = self.post_attention_layernorm(hidden_states)

        if self._strix_h128_mlp_in:
            h_mlp = torch.empty_like(hidden_states)
            torch.ops.strix.flint_rms_norm_bf16(
                h_mlp,
                hidden_states,
                self.pre_feedforward_layernorm.weight.data,
                residual,
                self._strix_pf_eps,
                True,
            )
            hidden_states = _run_mlp_fused(
                self.mlp, h_mlp, True, self._strix_h128_down
            )
        else:
            hidden_states, residual = self.pre_feedforward_layernorm(
                hidden_states, residual
            )
            if self._strix_h128_down:
                hidden_states = _run_mlp_fused(
                    self.mlp, hidden_states, False, True
                )
            else:
                hidden_states = self.mlp(hidden_states)

        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = hidden_states + residual

        if per_layer_input is not None and self.per_layer_input_gate is not None:
            gate = self.per_layer_input_gate(hidden_states)
            gate = torch.nn.functional.gelu(gate, approximate="tanh")
            gated_per_layer = gate * per_layer_input
            per_layer_contribution = self.per_layer_projection(gated_per_layer)
            per_layer_contribution = self.post_per_layer_input_norm(
                per_layer_contribution
            )
            hidden_states = hidden_states + per_layer_contribution

        hidden_states = hidden_states * self.layer_scalar
        return hidden_states, None

    _layer_forward._strix_h128_hook = True  # type: ignore[attr-defined]
    layer_cls.forward = _layer_forward


def register() -> None:
    """Hook Gemma-4 `load_weights` for explicit or baked dense overlays."""
    global _installed
    if _installed or disabled("gemma4_overlay"):
        return

    from strix_vllm.models.mistral5.overlay import install_dense_overlay_hooks

    classes: list[type] = []
    g4_mod = None
    for mod_name, cls_names in (
        ("vllm.model_executor.models.gemma4", ("Gemma4ForCausalLM",)),
        (
            "vllm.model_executor.models.gemma4_mm",
            (
                "Gemma4ForConditionalGeneration",
                "Gemma4UnifiedForConditionalGeneration",
            ),
        ),
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if mod_name.endswith(".gemma4"):
            g4_mod = mod
        for name in cls_names:
            cls = getattr(mod, name, None)
            if cls is not None:
                classes.append(cls)

    if g4_mod is not None:
        _install_h128_forward_hooks(g4_mod)

    if install_dense_overlay_hooks(
        classes,
        env_var="STRIX_GEMMA4_OVERLAY",
        baked_env_name="gemma4_baked_overlay",
        log_label="gemma4",
        logger_fn=_log,
        post_apply_fn=_configure_h128_decode_fusions,
    ):
        _installed = True
