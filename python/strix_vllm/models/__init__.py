# SPDX-License-Identifier: GPL-3.0-only
"""Per-model plugin descriptors: one module per model family.

Each ``models/<family>/`` package exports ``PLUGIN``, a ModelPlugin naming the
architectures the family's swaps were measured on and the hooks that install
them, and holds the family's own op modules (``models/flint/ops.py`` and so
on). Nothing here imports strix, torch or vllm at import time: the hooks
import their op modules on first use, so importing strix_vllm stays cheap
(tests/test_build_id.py imports it and asserts strix is not loaded).
"""

import functools
import importlib
import pkgutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModelPlugin:
    """One model family: its architectures and the kernels measured on them."""

    name: str
    architectures: tuple[str, ...]
    # Architectures per ARCH_GATED swap: the family turns the swap on by
    # default for exactly these.
    arch_gates: dict[str, tuple[str, ...]] = field(default_factory=dict)
    fp16_act_unsafe: tuple[str, ...] = ()
    fp16_inter_unsafe: tuple[str, ...] = ()
    # Install hooks. register() runs the shared core ops and then
    # dense_w8/lm_head_w8/draft_head (the dense heads) first, so a family's
    # pre_dense and post_dense hooks both run after them: the family forwards
    # hook the methods those heads replaced. Of the families in use,
    # register_pre_dense runs first, then register_post_dense, then register_npu
    # last.
    register_pre_dense: Callable[[], None] | None = None
    register_post_dense: Callable[[], None] | None = None
    register_npu: Callable[[], None] | None = None


@functools.lru_cache(maxsize=1)
def all_plugins() -> tuple[ModelPlugin, ...]:
    """Every model plugin, in sorted module-name order."""
    found = pkgutil.iter_modules([str(Path(__file__).parent)])
    plugins = []
    for info in sorted(found, key=lambda info: info.name):
        if info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{__name__}.{info.name}")
        plugin = module.PLUGIN
        assert isinstance(plugin, ModelPlugin), f"{module.__name__}.PLUGIN"
        # _cache_factor scopes models/<family>/ by directory name: a plugin
        # named otherwise would scope another family's sources.
        assert plugin.name == info.name, f"{module.__name__}.PLUGIN"
        plugins.append(plugin)
    return tuple(plugins)


def plugins_for_architectures(archs: Iterable[str]) -> tuple[ModelPlugin, ...]:
    """The plugins covering any of `archs`, in all_plugins() order.

    strix_vllm activates exactly these when vLLM builds the config for the
    checkpoint it loads (VllmConfig.__post_init__), target and draft.
    """
    wanted = set(archs)
    return tuple(p for p in all_plugins() if wanted.intersection(p.architectures))


def build_arch_gates() -> dict[str, tuple[str, ...]]:
    """ARCH_GATED: each arch-gated swap and the architectures that enable it.

    Swaps that were measured (speed and accuracy) on one model family only.
    They change numerics or memory, so elsewhere they stay off unless
    STRIX_ENABLE names them: tuning them for one model cannot change another.

    - ``dense_w8``: int8 decode copies of bf16 linears, +50 % of the dense
      weight memory. On by default for the 5 families where it was measured
      (opt-in on Gemma-4 and elsewhere via STRIX_ENABLE=dense_w8).
    - ``dense_w8_verify``: dense_w8 copies also for 9-64 rows (speculative
      verify) on strix::w8a16_stream_gemm instead of the bf16 GEMM; needs
      dense_w8.
    - ``w8a8_decode``: compressed-tensors W8A8 int8 linears at decode and
      verify sizes on the W8A16 skinny / stream kernels (bf16 activations, the
      stored int8 weights, rows re-laid off the 1 KiB stride;
      strix_vllm/int8.py).
    - ``moe_w4a8``: int8 activations in the int4 MoE GEMM.
    - ``moe_w4a16_decode``: int4 experts at decode and verify sizes (the kernel
      table's token range per shape, capped by STRIX_MOE_W4_DECODE_MAX_TOKENS)
      on moe_decode (exact (q - 8) weights, fp32 dot2 sums): another summation
      order than moe_gemm_w4a16's, so measured models only (strix_vllm/moe.py).
    - ``moe_gemm_relu2``: Cascade's non-gated ReLU² BF16 routed experts, with
      full-width grouped WMMA prefill and direct BF16 decode (strix_vllm/moe_bf16.py).
    - ``hybrid_adaptive``: batch-uniform adaptive verification width for hybrid
      ``UNIFORM_BATCH`` models (strix_vllm/hybrid_adaptive.py; opt-in via
      ``STRIX_ENABLE=hybrid_adaptive`` until measured per family).
    """
    gates: dict[str, list[str]] = {"hybrid_adaptive": []}
    for plugin in all_plugins():
        for op, archs in plugin.arch_gates.items():
            gates.setdefault(op, []).extend(archs)
    return {op: tuple(dict.fromkeys(archs)) for op, archs in gates.items()}


def build_fp16_act_unsafe() -> tuple[str, ...]:
    """FP16_ACT_UNSAFE: models whose activations leave the fp16 range.

    The raw FP8 kernels (fp8_wmma_gemm_raw, moe_gemm_fp8_raw) take fp16
    activations, so these keep the bf16-activation FP8 kernels.
    """
    return tuple(dict.fromkeys(a for p in all_plugins() for a in p.fp16_act_unsafe))


def build_fp16_inter_unsafe() -> tuple[str, ...]:
    """FP16_INTER_UNSAFE: models whose fused silu(gate) * up overflows fp16.

    The expert input fits, the intermediate does not: w13 stays on the raw
    fp16-activation kernel and writes that intermediate as bf16, and only w2
    takes the bf16-activation kernel.
    """
    return tuple(dict.fromkeys(a for p in all_plugins() for a in p.fp16_inter_unsafe))
