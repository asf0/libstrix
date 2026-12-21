# SPDX-License-Identifier: GPL-3.0-only
"""RMSNormGated (the GDN output norm) on strix::gdn_gated_rmsnorm_h128_bf16.

Four call sites reach it:
- the layer's RMSNormGated (an OOT CustomOp, StrixRMSNormGated below), which
  Qwen GDN layers run after the core when the engine has no draft;
- QwenGatedDeltaNetAttention._rms_norm_gated_cuda, which the same layers run
  inside the custom op qwen_gdn_attention_core_fused_norm_packed once any
  speculative config is set: forward_cuda then sends every batch through that
  op, and all but its spec-decode batches (prefill, mixed batches) end in FLA's
  Triton layer_norm_fwd. On Qwen4-35B-A3B FP8 with its MTP head that kernel
  took 11.8 ms per layer at 8k rows and 26.9 ms at 16k against 1.5 / 3.0 ms
  here (output copy included), 12 % of the prefill. The plugin rebinds the
  method to the layer's strix kernel when the layer has one.
- `_fused_gdn_gated_rms_norm`, which the fork's Qwen3.5 model on ROCm
  (vllm.models.qwen3_5.amd.model) hands its GDN layers: a Triton gated norm
  that reads z in place from the packed qkvz projection. forward_cuda runs it
  instead of RMSNormGated when the engine has no draft (with a draft every
  batch takes the custom op above). The plugin rebinds that module global,
  before the model is built, to a wrapper that runs the strix kernel on the
  shapes it takes and the fork's Triton norm on the rest.
- Non-interleaved QwenGatedDeltaNetAttention layers constructed with
  `fused_gdn_gated_rms_norm=None` (e.g. Qwen4Exp / Qwen4-35B-A3B): without
  `_fused_gdn_gated_rms_norm`, forward_cuda reshapes the strided 2D `z` slice
  from `mixed_qkvz` into a contiguous 3D tensor (`aten::copy_` on every GDN
  layer). Hooking `__init__` to bind `_fused_gdn_gated_rms_norm` to a
  module-level, torch.compile-safe strix helper skips that copy and feeds the
  strided `z` directly into `strix::gdn_gated_rmsnorm_h128_bf16`.
"""
import functools

import torch

from strix_vllm import disabled

# The module that builds the Qwen3.5 GDN layers on ROCm, and its global.
QWEN3_5_AMD = "vllm.models.qwen3_5.amd.model"
_FUSED_NORM = "_fused_gdn_gated_rms_norm"
_GDN_FUSED_NORM_OP = None


def _log_once(msg: str, *args) -> None:
    try:
        from vllm.logger import init_logger
    except ImportError:
        return
    init_logger(f"vllm.{__name__}").info_once(msg, *args)


def register() -> None:
    from vllm.config import get_cached_compilation_config
    from vllm.model_executor.layers.layernorm import RMSNormGated

    if disabled("rms_norm_gated"):
        return

    @RMSNormGated.register_oot
    class StrixRMSNormGated(RMSNormGated):
        # register_oot renames the class to "RMSNormGated"; keep honoring the
        # in-tree op name so -rms_norm_gated in custom_ops still disables it.
        @classmethod
        def enabled(cls) -> bool:
            ops = get_cached_compilation_config().custom_ops
            return "-rms_norm_gated" not in ops and "-RMSNormGated" not in ops

        def __init__(self, hidden_size: int, *args, **kwargs):
            super().__init__(hidden_size, *args, **kwargs)
            import strix

            self._strix_kernel = strix.select(
                "rms_norm_gated",
                hidden=hidden_size,
                dtype=torch.get_default_dtype(),
                weight_dtype=self.weight.dtype,
                group_size=self.group_size,
                norm_before_gate=self.norm_before_gate,
                activation=self.activation,
            )
            self._strix_g64 = False
            if (
                self._strix_kernel is None
                and self.group_size == 64
                and hidden_size > 0
                and hidden_size % 64 == 0
                and torch.get_default_dtype() == torch.bfloat16
                and self.weight.dtype in (torch.bfloat16, torch.float32)
                and self.activation in ("silu", "swish", "sigmoid")
                and hasattr(torch.ops.strix, "gdn_gated_rmsnorm_g64_bf16")
            ):
                self._strix_g64 = True
            from vllm.logger import init_logger

            # One line per geometry, for bench/container/smoke.py's kernel list.
            if self._strix_kernel is not None:
                impl_name = "strix gdn_gated_rmsnorm_h128_bf16"
            elif self._strix_g64:
                impl_name = "strix gdn_gated_rmsnorm_g64_bf16"
            else:
                impl_name = "vLLM"
            init_logger(f"vllm.{__name__}").info_once(
                "libstrix: RMSNormGated(%d, %s) -> %s",
                hidden_size,
                self.activation,
                impl_name,
            )

        def forward_hip(
            self, x: torch.Tensor, z: torch.Tensor | None = None
        ) -> torch.Tensor:
            if self._strix_kernel is not None and z is not None and x.dtype == torch.bfloat16:
                act = 1 if self.activation == "sigmoid" else 0
                return torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(
                    x, z, self.weight, self.eps, act
                )
            if (
                getattr(self, "_strix_g64", False)
                and z is not None
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and z.dtype == torch.bfloat16
                and x.dim() == 2
                and z.shape == x.shape
                and x.stride(1) == 1
                and z.stride(1) == 1
                and x.stride(0) % 8 == 0
                and z.stride(0) % 8 == 0
                and self.weight.is_contiguous()
                and (
                    torch.compiler.is_compiling()
                    or (
                        x.data_ptr() % 16 == 0
                        and z.data_ptr() % 16 == 0
                        and self.weight.data_ptr() % 16 == 0
                    )
                )
            ):
                act = 1 if self.activation == "sigmoid" else 0
                return torch.ops.strix.gdn_gated_rmsnorm_g64_bf16(
                    x, z, self.weight, self.eps, act, self.norm_before_gate
                )
            return super().forward_hip(x, z)

    _register_gdn_spec_norm()
    _register_qwen3_5_fused_norm()
    _register_gdn_zero_copy_norm()


def _register_gdn_spec_norm() -> None:
    """_rms_norm_gated_cuda(x, gate, out) on the GDN layer's strix kernel."""
    try:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention as cls,
        )
    except ImportError:
        return
    orig = getattr(cls, "_rms_norm_gated_cuda", None)
    if orig is None or getattr(orig, "_strix", False):
        return

    def _rms_norm_gated_cuda(self, x, output_gate, out):
        norm = self.norm
        if not (
            getattr(norm, "_strix_kernel", None) is not None
            and norm.norm_before_gate
            and getattr(norm, "bias", None) is None
            and x.dtype == output_gate.dtype == out.dtype == torch.bfloat16
            and x.shape[-1] == 128
            and x.shape == output_gate.shape == out.shape
        ):
            return orig(self, x, output_gate, out)
        act = 1 if norm.activation == "sigmoid" else 0
        out.copy_(
            torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(
                x, output_gate, norm.weight, norm.eps, act
            )
        )

    _rms_norm_gated_cuda._strix = True
    _rms_norm_gated_cuda._strix_orig = orig
    cls._rms_norm_gated_cuda = _rms_norm_gated_cuda


def _aligned_rows(t: torch.Tensor) -> bool:
    """`t` as strix::gdn_gated_rmsnorm_h128_bf16 reads it (check_rows): bf16,
    a contiguous last dim, row strides and the start 16-byte aligned."""
    return (
        t.dtype == torch.bfloat16
        and t.stride(-1) == 1
        and all(s % 8 == 0 for s in t.stride()[:-1])
        and t.data_ptr() % 16 == 0
    )


def fused_norm_unsupported(
    x, z, weight, out, num_v_heads, head_v_dim, norm_before_gate, activation, extra
) -> str | None:
    """Why strix::gdn_gated_rmsnorm_h128_bf16 cannot serve a call of the fork's
    fused_gdn_gated_rms_norm (None: it can). `extra`: keyword arguments the
    strix kernel has no use for (`scale`: an FP8 output)."""
    if extra.get("scale") is not None or set(extra) - {"scale"}:
        return f"arguments {sorted(extra)}"
    if not norm_before_gate:
        return "norm after the gate"
    if activation not in ("silu", "swish", "sigmoid"):
        return f"activation {activation}"
    if head_v_dim != 128:
        return f"head_v_dim {head_v_dim}"
    if not (
        x.dim() == 2
        and x.shape == z.shape == out.shape
        and x.shape[1] == num_v_heads * head_v_dim
    ):
        return f"shapes x {tuple(x.shape)} z {tuple(z.shape)} out {tuple(out.shape)}"
    if out.dtype != torch.bfloat16 or not (_aligned_rows(x) and _aligned_rows(z)):
        return (
            f"layout x {x.dtype} {x.stride()} z {z.dtype} {z.stride()} "
            f"ptr%16 {x.data_ptr() % 16}/{z.data_ptr() % 16}, out {out.dtype}"
        )
    if not (
        weight.dtype in (torch.bfloat16, torch.float32)
        and weight.shape == (128,)
        and weight.is_contiguous()
    ):
        return f"weight {weight.dtype} {tuple(weight.shape)}"
    return None


def _wrap_fused_norm(orig):
    """The fork's `_fused_gdn_gated_rms_norm(*, out, out_proj, **kwargs)` (the
    out_proj input: `out` holding norm(x) * act(z)) on the strix kernel. Its
    result is a new tensor, which the layer passes to out_proj; `out` (an
    alias of x) is left as it is."""

    def _fused_gdn_gated_rms_norm(
        *, out, out_proj, x, z, weight, eps, num_v_heads, head_v_dim,
        norm_before_gate, activation, **extra,
    ):
        why = fused_norm_unsupported(
            x, z, weight, out, num_v_heads, head_v_dim, norm_before_gate,
            activation, extra,
        )
        if why is not None:
            _log_once("libstrix: Qwen3.5 GDN fused gated norm -> vLLM Triton (%s)", why)
            return orig(
                out=out, out_proj=out_proj, x=x, z=z, weight=weight, eps=eps,
                num_v_heads=num_v_heads, head_v_dim=head_v_dim,
                norm_before_gate=norm_before_gate, activation=activation, **extra,
            )
        _log_once(
            "libstrix: Qwen3.5 GDN fused gated norm -> strix gdn_gated_rmsnorm_h128_bf16"
        )
        tokens = x.shape[0]
        y = torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(
            x.unflatten(-1, (num_v_heads, 128)),
            z.unflatten(-1, (num_v_heads, 128)),
            weight,
            eps,
            1 if activation == "sigmoid" else 0,
        )
        return y.view(tokens, num_v_heads * 128)

    _fused_gdn_gated_rms_norm._strix = True
    _fused_gdn_gated_rms_norm._strix_orig = orig
    return _fused_gdn_gated_rms_norm


def _register_qwen3_5_fused_norm() -> None:
    """Rebind the Qwen3.5 model's fused gated norm (QWEN3_5_AMD) before the
    model is built: its decoder layers read the global when they construct
    their GDN layer."""
    import importlib

    try:
        mod = importlib.import_module(QWEN3_5_AMD)
    except ImportError:
        return
    orig = getattr(mod, _FUSED_NORM, None)
    if orig is None or getattr(orig, "_strix", False):
        return
    setattr(mod, _FUSED_NORM, _wrap_fused_norm(orig))


def _fallback_gdn_norm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_v_heads: int,
    head_v_dim: int,
    norm_before_gate: bool,
    activation: str,
) -> torch.Tensor:
    """Fallback gated RMSNorm when strix::gdn_gated_rmsnorm_h128_bf16 cannot
    take the call (non-bf16, unaligned strided z, norm after gate, etc.)."""
    tokens = x.shape[0]
    x3 = x.reshape(tokens, num_v_heads, head_v_dim)
    z3 = z.reshape(tokens, num_v_heads, head_v_dim)
    if x.is_cuda and hasattr(torch.ops.vllm, "fla_rms_norm_gated"):
        return torch.ops.vllm.fla_rms_norm_gated(
            x3, z3, weight, eps, None, norm_before_gate, activation
        ).flatten(-2)
    try:
        from vllm.model_executor.layers.layernorm import RMSNormGated
    except ImportError:
        xf, zf, wf = x3.float(), z3.float(), weight.float()
        act = torch.sigmoid if activation == "sigmoid" else torch.nn.functional.silu
        if not norm_before_gate:
            xf = xf * act(zf)
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * wf
        if norm_before_gate:
            y = y * act(zf)
        return y.to(x.dtype).flatten(-2)
    return RMSNormGated.forward_static(
        x3,
        z3,
        weight,
        eps,
        x.dtype,
        group_size=None,
        norm_before_gate=norm_before_gate,
        activation=activation,
    ).flatten(-2)


def _run_gdn_fused_norm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_v_heads: int,
    head_v_dim: int,
    norm_before_gate: bool,
    activation: str,
    *,
    out: torch.Tensor | None = None,
    extra: dict | None = None,
) -> torch.Tensor:
    out_arg = x if out is None else out
    extra_arg = {} if extra is None else extra
    why = fused_norm_unsupported(
        x,
        z,
        weight,
        out_arg,
        num_v_heads,
        head_v_dim,
        norm_before_gate,
        activation,
        extra_arg,
    )
    if why is not None:
        _log_once("libstrix: GDN zero-copy gated norm -> fallback (%s)", why)
        return _fallback_gdn_norm(
            x, z, weight, eps, num_v_heads, head_v_dim, norm_before_gate, activation
        )
    _log_once("libstrix: GDN zero-copy gated norm -> strix gdn_gated_rmsnorm_h128_bf16")
    tokens = x.shape[0]
    y = torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(
        x.unflatten(-1, (num_v_heads, 128)),
        z.unflatten(-1, (num_v_heads, 128)),
        weight,
        eps,
        1 if activation == "sigmoid" else 0,
    )
    return y.view(tokens, num_v_heads * 128)


def _op_gdn_fused_norm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_v_heads: int,
    head_v_dim: int,
    norm_before_gate: bool,
    activation: str,
) -> torch.Tensor:
    return _run_gdn_fused_norm(
        x, z, weight, eps, num_v_heads, head_v_dim, norm_before_gate, activation
    )


def _fake_gdn_fused_norm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_v_heads: int,
    head_v_dim: int,
    norm_before_gate: bool,
    activation: str,
) -> torch.Tensor:
    del z, weight, eps, num_v_heads, head_v_dim, norm_before_gate, activation
    return x.new_empty(x.shape)


def _ensure_gdn_fused_norm_op():
    global _GDN_FUSED_NORM_OP
    if _GDN_FUSED_NORM_OP is not None:
        return _GDN_FUSED_NORM_OP
    op_name = "strix_gdn_fused_gated_rmsnorm"
    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        if not hasattr(torch.ops.vllm, op_name):
            direct_register_custom_op(
                op_name=op_name,
                op_func=_op_gdn_fused_norm,
                fake_impl=_fake_gdn_fused_norm,
            )
        op = getattr(torch.ops.vllm, op_name)
    except ImportError:
        if hasattr(torch.ops.strix_norm, op_name):
            op = getattr(torch.ops.strix_norm, op_name)
        else:
            op = torch.library.custom_op(f"strix_norm::{op_name}", mutates_args=())(
                _op_gdn_fused_norm
            )
            op.register_fake(_fake_gdn_fused_norm)
    _GDN_FUSED_NORM_OP = op
    return op


def _strix_gdn_fused_norm(
    *,
    out,
    out_proj,
    x,
    z,
    weight,
    eps,
    num_v_heads,
    head_v_dim,
    norm_before_gate,
    activation,
    **extra,
):
    """Module-level `_fused_gdn_gated_rms_norm` bound on non-interleaved
    QwenGatedDeltaNetAttention layers so forward_cuda skips `z.reshape(...)`.

    Routes through a registered custom op under `torch.compile` (no `data_ptr`
    or logger calls in Dynamo, no per-layer closure over `self`, zero graph
    breaks or recompiles) and runs directly in eager mode."""
    del out_proj
    if (
        torch.compiler.is_compiling()
        and _GDN_FUSED_NORM_OP is not None
        and not extra
        and out.dtype == x.dtype
    ):
        return _GDN_FUSED_NORM_OP(
            x,
            z,
            weight,
            float(eps),
            num_v_heads,
            head_v_dim,
            norm_before_gate,
            activation,
        )
    return _run_gdn_fused_norm(
        x,
        z,
        weight,
        eps,
        num_v_heads,
        head_v_dim,
        norm_before_gate,
        activation,
        out=out,
        extra=extra,
    )


_strix_gdn_fused_norm._strix = True


def _register_gdn_zero_copy_norm() -> None:
    """Hook QwenGatedDeltaNetAttention.__init__ so non-interleaved layers
    without a model-provided fused norm skip `z.reshape(...)` (which copies the
    strided z slice from mixed_qkvz) and pass strided 2D z directly to
    strix::gdn_gated_rmsnorm_h128_bf16."""
    if disabled("rms_norm_gated") or disabled("gdn_zero_copy_norm"):
        return
    try:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention as cls,
        )
    except ImportError:
        return
    orig_init = getattr(cls, "__init__", None)
    if orig_init is None or getattr(orig_init, "_strix", False):
        return
    _ensure_gdn_fused_norm_op()

    @functools.wraps(orig_init)
    def _init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        norm = getattr(self, "norm", None)
        if (
            getattr(self, "_fused_gdn_gated_rms_norm", None) is None
            and not getattr(self, "gqa_interleaved_layout", True)
            and getattr(norm, "_strix_kernel", None) is not None
            and getattr(self, "head_v_dim", None) == 128
            and getattr(norm, "bias", None) is None
            and getattr(norm, "group_size", None) is None
            and getattr(norm, "norm_before_gate", False)
        ):
            self._fused_gdn_gated_rms_norm = _strix_gdn_fused_norm

    _init._strix = True
    _init._strix_orig = orig_init
    cls.__init__ = _init
