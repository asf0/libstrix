# SPDX-License-Identifier: GPL-3.0-only
"""Load-time GSQ-RCO dense overlay for Qwen3.5 / MiniCPM-V 4.7 (`STRIX_QWEN35_OVERLAY`).

Reuses `apply_dense_overlay` from `mistral5.overlay` so `lut16g32`, `w5g32`,
`w4g32`, `w8g32` (re-packed to `w8g128` at load time), `hadamard128`, and `norm`
tensors apply cleanly onto Qwen3.5 dense (`Qwen3.8-27B`) and MoE
(`Qwen3.6-35B-A3B`, `MiniCPM-V-4.7-35B-A3B`) checkpoints without touching vision
encoders, routed MoE experts, or drafters.

When `_strix_hadamard128=True` projections are present on dense Qwen3.5 decoder
layers (`Qwen3_5ForConditionalGeneration` / `Qwen3_5ForCausalLM`), installs
CUDA-graph-safe fused `hadamard128=True` decode/verify hooks on
`Qwen3_5DecoderLayer.forward`:
  - `input_layernorm` (`gemma_rmsnorm_bf16(..., True)`) -> `qkv_proj` (full-attn)
    and `in_proj_qkvz` + pre-rotated `in_proj_ba` (GDN linear-attn);
  - `fused_sigmoid_gate_mul_bf16(..., True)` -> `o_proj` (full-attn);
  - `post_attention_layernorm` (`gemma_rmsnorm_bf16(..., True)`) -> `gate_up_proj`;
  - `flint_silu_and_mul_bf16(..., True)` -> `down_proj`.
Direct `linear_attn(x)`, `self_attn(...)`, and `mlp(x)` calls remain untouched.
"""

from __future__ import annotations

import functools
import importlib
import logging

import torch
import torch.nn.functional as F

from strix_vllm import disabled, npu
from strix_vllm.models.flint import ops as flint_ops
from strix_vllm.models.qwen3_5 import norm as norm_mod
from strix_vllm.models.qwen3_5 import qk_norm as qk_norm_mod

_installed = False


def _log(msg: str) -> None:
    try:
        from vllm.logger import init_logger

        init_logger("vllm.strix_vllm.models.qwen3_5.overlay").info(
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


def _can_rot_bf16_ba(mod) -> bool:
    if mod is None:
        return False
    if getattr(mod, "_strix_hadamard128", False):
        return False
    if getattr(mod, "tp_size", 1) != 1:
        return False
    if getattr(mod, "bias", None) is not None:
        return False
    w = getattr(mod, "weight", None)
    return (
        isinstance(w, torch.Tensor)
        and w.dim() == 2
        and w.dtype == torch.bfloat16
        and w.shape[1] % 128 == 0
    )


def _run_gemma_norm_h128(
    ln, x: torch.Tensor, residual: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Gemma RMSNorm (`(1 + w)`) + Hadamard-128 matching `forward_reduced`."""
    w = ln.weight
    eps = float(ln.variance_epsilon)
    n = x.shape[-1]
    x2 = x.reshape(-1, n)
    if residual is None:
        out = torch.empty(x2.shape, dtype=x.dtype, device=x.device)
        torch.ops.strix.gemma_rmsnorm_bf16(out, x2, w, eps, None, None, True)
        return out.reshape(x.shape), x
    r2 = residual.reshape(-1, n)
    out = torch.empty(x2.shape, dtype=x.dtype, device=x.device)
    res_out = torch.empty(x2.shape, dtype=x.dtype, device=x.device)
    torch.ops.strix.gemma_rmsnorm_bf16(out, x2, w, eps, r2, res_out, True)
    return out.reshape(x.shape), res_out.reshape(x.shape)


def _run_gdn_prerotated(
    linear_attn, h_attn: torch.Tensor, w_ba_rot: torch.Tensor
) -> torch.Tensor:
    """Run GDN `linear_attn` using pre-rotated H128 `h_attn` for `in_proj_qkvz`
    and pre-rotated `w_ba_rot` for `in_proj_ba` (leaves `linear_attn` attributes
    restored on exit)."""
    qkvz_mod = linear_attn.in_proj_qkvz
    ba_mod = linear_attn.in_proj_ba
    qkvz = qkvz_mod.quant_method.apply_prerotated(qkvz_mod, h_attn, None)
    ba = F.linear(h_attn, w_ba_rot)
    g_qkvz, g_ba = npu.Given(), npu.Given()
    g_qkvz.out, g_ba.out = qkvz, ba
    linear_attn.in_proj_qkvz, linear_attn.in_proj_ba = g_qkvz, g_ba
    try:
        return linear_attn(h_attn)
    finally:
        linear_attn.in_proj_qkvz, linear_attn.in_proj_ba = qkvz_mod, ba_mod


def _run_attn_fused(
    attn,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    in_prerotated: bool,
    oproj_h128: bool,
    given_qkv: torch.Tensor | None = None,
) -> torch.Tensor:
    if given_qkv is not None:
        qkv = given_qkv
    elif in_prerotated:
        qkv = attn.qkv_proj.quant_method.apply_prerotated(
            attn.qkv_proj, hidden_states, None
        )
    else:
        qkv, _ = attn.qkv_proj(hidden_states)

    q, k, v, gate = attn._project_qkv_gate(qkv, positions)
    attn_output = attn.attn(q, k, v)
    if gate is not None:
        if (
            oproj_h128
            and getattr(attn, "use_fused_output_gate", False)
            and qk_norm_mod.takes_gate_mul(attn_output, gate)
            and attn_output.shape[-1] % 128 == 0
        ):
            gated = torch.empty_like(attn_output)
            torch.ops.strix.fused_sigmoid_gate_mul_bf16(
                gated, attn_output, gate, True
            )
            return attn.o_proj.quant_method.apply_prerotated(
                attn.o_proj, gated, None
            )
        if not getattr(attn, "use_fused_output_gate", False):
            attn_output = attn_output * torch.sigmoid(gate)
        else:
            from vllm.kernels.triton.fused_sigmoid_gate_mul import (
                fused_sigmoid_gate_mul,
            )

            attn_output, _ = fused_sigmoid_gate_mul(attn_output, gate)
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

    if down_h128 and flint_ops.takes_silu_mul(gate_up):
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


def _configure_h128_decode_fusions(root: torch.nn.Module) -> None:
    """Enable fused norm/gate/SiLU + Hadamard-128 in decode/verify graphs when
    dense Qwen3.5 layers carry `_strix_hadamard128=True` projections."""
    lm = getattr(root, "language_model", root)
    inner = getattr(lm, "model", lm)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return

    norm_ok = (
        not disabled(norm_mod.NAME)
        and hasattr(torch.ops, "strix")
        and hasattr(torch.ops.strix, "gemma_rmsnorm_bf16")
    )
    gate_ok = (
        not disabled(qk_norm_mod.GATE_MUL_NAME)
        and hasattr(torch.ops, "strix")
        and hasattr(torch.ops.strix, "fused_sigmoid_gate_mul_bf16")
    )
    silu_ok = (
        not disabled("flint_silu_mul")
        and hasattr(torch.ops, "strix")
        and hasattr(torch.ops.strix, "flint_silu_and_mul_bf16")
    )
    has_h128 = hasattr(torch.ops, "strix") and hasattr(
        torch.ops.strix, "hadamard128"
    )

    n_gdn_in = n_attn_in = n_oproj = n_mlp_in = n_down = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None or hasattr(mlp, "experts"):
            continue
        in_ln = getattr(layer, "input_layernorm", None)
        pa_ln = getattr(layer, "post_attention_layernorm", None)
        if any(
            ln is None
            or not hasattr(ln, "weight")
            or getattr(ln, "reduce_inputs", False)
            for ln in (in_ln, pa_ln)
        ):
            continue
        if getattr(layer, "use_attn_reduce_scatter_for_moe", False):
            continue

        h_dim = int(in_ln.weight.numel())
        h_ok = norm_ok and 128 <= h_dim <= 8192 and h_dim % 128 == 0

        gdn_in_h128 = False
        attn_in_h128 = False
        oproj_h128 = False
        w_ba_rot = None
        ltype = getattr(layer, "layer_type", "")
        if ltype == "linear_attention":
            la = getattr(layer, "linear_attn", None)
            if (
                h_ok
                and has_h128
                and la is not None
                and _can_prerotate(getattr(la, "in_proj_qkvz", None))
                and _can_rot_bf16_ba(getattr(la, "in_proj_ba", None))
            ):
                w_ba = la.in_proj_ba.weight.detach()
                if w_ba.is_cuda:
                    w_ba_c = w_ba.contiguous()
                    w_ba_rot = torch.empty_like(w_ba_c)
                    torch.ops.strix.hadamard128(w_ba_c, w_ba_rot)
                else:
                    w_ba_rot = npu.rotate_bf16(w_ba, 1)
                gdn_in_h128 = True
        elif ltype == "full_attention":
            sa = getattr(layer, "self_attn", None)
            if sa is not None:
                attn_in_h128 = h_ok and _can_prerotate(
                    getattr(sa, "qkv_proj", None)
                )
                o_proj = getattr(sa, "o_proj", None)
                q_size = int(getattr(sa, "q_size", 0) or 0)
                oproj_h128 = (
                    gate_ok
                    and getattr(sa, "attn_output_gate", False)
                    and getattr(sa, "use_fused_output_gate", False)
                    and q_size > 0
                    and q_size % 128 == 0
                    and _can_prerotate(o_proj)
                )

        gu = getattr(mlp, "gate_up_proj", None)
        dp = getattr(mlp, "down_proj", None)
        mlp_in_h128 = h_ok and _can_prerotate(gu)
        inter_dim = (
            int(gu.weight.size(0)) // 2
            if gu is not None and hasattr(gu, "weight")
            else 0
        )
        down_h128 = (
            silu_ok
            and inter_dim > 0
            and inter_dim % 128 == 0
            and _can_prerotate(dp)
        )

        if gdn_in_h128 or attn_in_h128 or oproj_h128 or mlp_in_h128 or down_h128:
            layer._strix_h128_gdn_in = gdn_in_h128
            layer._strix_h128_w_ba = w_ba_rot
            layer._strix_h128_attn_in = attn_in_h128
            layer._strix_h128_oproj = oproj_h128
            layer._strix_h128_mlp_in = mlp_in_h128
            layer._strix_h128_down = down_h128
            layer._strix_h128_fused = True

        n_gdn_in += int(gdn_in_h128)
        n_attn_in += int(attn_in_h128)
        n_oproj += int(oproj_h128)
        n_mlp_in += int(mlp_in_h128)
        n_down += int(down_h128)

    if n_gdn_in or n_attn_in or n_oproj or n_mlp_in or n_down:
        _log(
            f"qwen3_5 decode H128 fusions: {n_gdn_in} gdn_in, "
            f"{n_attn_in} attn_in, {n_oproj} o_proj, "
            f"{n_mlp_in} mlp_in, {n_down} down_proj"
        )


def _scale(layer, x: torch.Tensor, kind: str) -> torch.Tensor:
    if not getattr(layer, "layer_scale", False):
        return x
    s = getattr(layer, f"{kind}_layer_scale").to(x.dtype)
    return x * (s[0] + 1 if x.dim() == 2 else s + 1)


def _install_h128_forward_hooks(q35_mod) -> None:
    """Wrap `Qwen3_5DecoderLayer.forward` to fuse H128 into norm/gate/SiLU on
    decode/verify CUDA graphs while leaving `linear_attn`/`self_attn`/`mlp`
    untouched."""
    layer_cls = getattr(q35_mod, "Qwen3_5DecoderLayer", None)
    if layer_cls is None:
        return
    orig_fwd = layer_cls.forward
    if getattr(orig_fwd, "_strix_h128_hook", False):
        return

    @functools.wraps(orig_fwd)
    def _layer_forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        **kwargs,
    ):
        if (
            not getattr(self, "_strix_h128_fused", False)
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_cuda
            or hidden_states.dim() != 2
            or getattr(self, "use_attn_reduce_scatter_for_moe", False)
            or not norm_mod.takes(hidden_states, self.input_layernorm.weight)
            or (
                residual is not None
                and (
                    residual.shape != hidden_states.shape
                    or residual.dtype != hidden_states.dtype
                    or residual.stride(1) != 1
                    or residual.stride(0) % 8 != 0
                    or residual.data_ptr() % 16 != 0
                )
            )
        ):
            return orig_fwd(self, hidden_states, residual, positions, **kwargs)

        if self.layer_type == "linear_attention":
            if (
                self._strix_h128_gdn_in
                and self._strix_h128_w_ba is not None
                and not torch.compiler.is_compiling()
            ):
                h_attn, residual = _run_gemma_norm_h128(
                    self.input_layernorm, hidden_states, residual
                )
                hidden_states = _run_gdn_prerotated(
                    self.linear_attn, h_attn, self._strix_h128_w_ba
                )
            else:
                hidden_states, residual = self.input_layernorm.forward_reduced(
                    hidden_states, residual
                )
                hidden_states = self.linear_attn(hidden_states)
        else:
            if self._strix_h128_attn_in:
                h_attn, residual = _run_gemma_norm_h128(
                    self.input_layernorm, hidden_states, residual
                )
                hidden_states = _run_attn_fused(
                    self.self_attn,
                    positions,
                    h_attn,
                    True,
                    self._strix_h128_oproj,
                )
            elif self._strix_h128_oproj:
                h_attn, residual = self.input_layernorm.forward_reduced(
                    hidden_states, residual
                )
                hidden_states = _run_attn_fused(
                    self.self_attn,
                    positions,
                    h_attn,
                    False,
                    True,
                )
            else:
                hidden_states, residual = self.input_layernorm.forward_reduced(
                    hidden_states, residual
                )
                hidden_states = self.self_attn(
                    hidden_states=hidden_states, positions=positions
                )

        hidden_states = _scale(self, hidden_states, "attn")

        if self._strix_h128_mlp_in:
            h_mlp, residual = _run_gemma_norm_h128(
                self.post_attention_layernorm, hidden_states, residual
            )
            hidden_states = _run_mlp_fused(
                self.mlp, h_mlp, True, self._strix_h128_down
            )
        elif self._strix_h128_down:
            h_mlp, residual = self.post_attention_layernorm.forward_reduced(
                hidden_states, residual
            )
            hidden_states = _run_mlp_fused(self.mlp, h_mlp, False, True)
        else:
            hidden_states, residual = self.post_attention_layernorm.forward_reduced(
                hidden_states, residual
            )
            hidden_states = self.mlp(hidden_states)

        hidden_states = _scale(self, hidden_states, "ffn")
        return hidden_states, residual

    _layer_forward._strix_h128_hook = True
    layer_cls.forward = _layer_forward


def register() -> None:
    """Hook Qwen3.5 / MiniCPM-V `load_weights` for explicit or baked dense overlays."""
    global _installed
    if _installed or disabled("qwen3_5_overlay"):
        return

    from strix_vllm.models.mistral5.overlay import install_dense_overlay_hooks

    classes: list[type] = []
    seen: set[type] = set()
    for mod_name, cls_names in (
        (
            "vllm.models.qwen3_5",
            (
                "Qwen3_5ForConditionalGeneration",
                "Qwen3_5ForCausalLM",
                "Qwen3_5MoeForConditionalGeneration",
                "Qwen3_5MoeForCausalLM",
            ),
        ),
        (
            "vllm.models.qwen3_5.amd.model",
            (
                "Qwen3_5ForConditionalGeneration",
                "Qwen3_5ForCausalLM",
                "Qwen3_5MoeForConditionalGeneration",
                "Qwen3_5MoeForCausalLM",
            ),
        ),
        (
            "vllm.model_executor.models.qwen3_5",
            (
                "Qwen3_5ForConditionalGeneration",
                "Qwen3_5ForCausalLM",
                "Qwen3_5MoeForConditionalGeneration",
                "Qwen3_5MoeForCausalLM",
            ),
        ),
        (
            "vllm.model_executor.models.minicpmv4_7",
            ("MiniCPMV4_7ForConditionalGeneration",),
        ),
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        _install_h128_forward_hooks(mod)
        for name in cls_names:
            cls = getattr(mod, name, None)
            if cls is not None and cls not in seen:
                seen.add(cls)
                classes.append(cls)

    if install_dense_overlay_hooks(
        classes,
        env_var="STRIX_QWEN35_OVERLAY",
        baked_env_name="qwen3_5_baked_overlay",
        log_label="qwen3_5",
        logger_fn=_log,
        post_apply_fn=_configure_h128_decode_fusions,
    ):
        _installed = True
