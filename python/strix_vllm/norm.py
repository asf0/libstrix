# SPDX-License-Identifier: GPL-3.0-only
"""RMSNormGated (the GDN output norm) on strix::gdn_gated_rmsnorm_h128_bf16.

Two call sites reach it:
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
"""
import torch

from strix_vllm import disabled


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
            from vllm.logger import init_logger

            # One line per geometry, for bench/container/smoke.py's kernel list.
            init_logger(f"vllm.{__name__}").info_once(
                "libstrix: RMSNormGated(%d, %s) -> %s",
                hidden_size,
                self.activation,
                "strix gdn_gated_rmsnorm_h128_bf16"
                if self._strix_kernel is not None
                else "vLLM",
            )

        def forward_hip(
            self, x: torch.Tensor, z: torch.Tensor | None = None
        ) -> torch.Tensor:
            if self._strix_kernel is None or z is None or x.dtype != torch.bfloat16:
                return super().forward_hip(x, z)
            act = 1 if self.activation == "sigmoid" else 0
            return torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(
                x, z, self.weight, self.eps, act
            )

    _register_gdn_spec_norm()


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
