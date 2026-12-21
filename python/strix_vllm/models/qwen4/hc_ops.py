# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4Exp HyperConnection elementwise & grouped norm ops on libstrix HIP kernels.

Replaces the four remaining Triton kernels in `vllm.models.qwen4_exp.amd.ops.hc`
(the fifth, `hc_combine_norm`, is handled by `strix_vllm.models.qwen4.exp` on
`strix::hc_combine_norm_bf16`):

- `hc_silu` -> `strix::hc_silu_bf16`
  (gated by `STRIX_DISABLE=hc_silu` or `STRIX_DISABLE=hc_ops`)
- `hc_gate_mix` -> `strix::hc_gate_mix_bf16`
  (gated by `STRIX_DISABLE=hc_gate_mix` or `STRIX_DISABLE=hc_ops`)
- `hc_combine` -> `strix::hc_combine_bf16`
  (gated by `STRIX_DISABLE=hc_combine` or `STRIX_DISABLE=hc_ops`)
- `grouped_gemma_rmsnorm` ->
  `strix::grouped_gemma_rmsnorm_bf16`
  (gated by `STRIX_DISABLE=grouped_gemma_rmsnorm` or `STRIX_DISABLE=hc_ops`)

The fork's `vllm.models.qwen4_exp.amd.ops.hc` exposes the public custom-op
wrappers (`grouped_gemma_rmsnorm`, `hc_silu`, `hc_gate_mix`, `hc_combine`);
the private `_hc_*` aliases these modules once had were removed upstream, and
the installers below rebind them only when present. `hyperconnection` imports
the public wrappers by value, and `strix_vllm.models.qwen4.exp` calls `hc_ops.hc_silu`
and `hc.hc_gate_mix`. Public wrappers route through registered
`torch.compile`-safe custom ops (`torch.ops.vllm.strix_*`) when tracing so
`torch.compile(fullgraph=True)` stays free of graph breaks, while eager calls
dispatch directly to the HIP wrapper (and fall back cleanly to the original
Triton implementation for any unsupported dtype, device, or layout).
"""

import importlib
import logging

import torch

GROUP_NAME = "hc_ops"
SILU_NAME = "hc_silu"
GATE_MIX_NAME = "hc_gate_mix"
COMBINE_NAME = "hc_combine"
NORM_NAME = "grouped_gemma_rmsnorm"

HC_MODULE = "vllm.models.qwen4_exp.amd.ops.hc"
HCM_MODULE = "vllm.models.qwen4_exp.amd.hyperconnection"

_TILE_THREADS = 64
_logged: set[tuple] = set()
_impls: dict[str, object] = {}
_custom_ops: dict[str, object] = {}


def _log_once(key: tuple, msg: str, *args) -> None:
    if key in _logged:
        return
    _logged.add(key)
    try:
        from vllm.logger import init_logger

        init_logger(f"vllm.{__name__}").info(msg, *args)
    except ImportError:
        logging.getLogger(__name__).info(msg, *args)


def _aligned_bf16_rows(t: torch.Tensor, rows: int, cols: int) -> bool:
    return (
        t.is_cuda
        and t.dtype == torch.bfloat16
        and t.dim() == 2
        and t.shape[0] == rows
        and t.shape[1] == cols
        and t.stride(1) == 1
        and (rows <= 1 or t.stride(0) % 8 == 0)
        and (rows == 0 or t.data_ptr() % 16 == 0)
    )


# ---------------------------------------------------------------------------
# Geometry / layout gates (exact match to csrc/gemm/hc_ops_bf16.hip)
# ---------------------------------------------------------------------------


def takes_hc_silu(x: torch.Tensor, hc_count: int) -> bool:
    """Whether `strix::hc_silu_bf16` accepts this call."""
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.stride(1) == 1
        and hc_count >= 1
    )


def takes_hc_gate_mix(
    x: torch.Tensor, gate: torch.Tensor, hc_count: int
) -> bool:
    """Whether `strix::hc_gate_mix_bf16` accepts this call."""
    if not (
        x.is_cuda
        and gate.is_cuda
        and x.device == gate.device
        and x.dim() == 2
        and gate.dim() == 2
        and x.shape == gate.shape
        and 1 <= hc_count <= 8
    ):
        return False
    rows, dim = x.shape
    if dim <= 0 or dim % hc_count != 0 or rows >= (1 << 31):
        return False
    hc_dim = dim // hc_count
    if hc_dim < 8 or hc_dim % 8 != 0:
        return False
    tile_blocks = (hc_dim // 8 + _TILE_THREADS - 1) // _TILE_THREADS
    if tile_blocks >= 65536:
        return False
    return _aligned_bf16_rows(x, rows, dim) and _aligned_bf16_rows(gate, rows, dim)


def takes_hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    hc_count: int,
) -> bool:
    """Whether `strix::hc_combine_bf16` accepts this call."""
    if not (
        residual.is_cuda
        and block_output.is_cuda
        and injection_logits.is_cuda
        and residual.device == block_output.device == injection_logits.device
        and residual.dim() == 2
        and block_output.dim() == 2
        and injection_logits.dim() == 2
        and 1 <= hc_count <= 8
    ):
        return False
    rows, dim = residual.shape
    if dim <= 0 or dim % hc_count != 0 or rows >= (1 << 31):
        return False
    hc_dim = dim // hc_count
    if hc_dim < 8 or hc_dim % 8 != 0:
        return False
    tile_blocks = (hc_dim // 8 + _TILE_THREADS - 1) // _TILE_THREADS
    if tile_blocks >= 65536:
        return False
    return (
        _aligned_bf16_rows(residual, rows, dim)
        and _aligned_bf16_rows(block_output, rows, hc_dim)
        and injection_logits.dtype == torch.bfloat16
        and injection_logits.shape == (rows, hc_count)
        and injection_logits.stride(1) == 1
    )


def takes_grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, num_groups: int
) -> bool:
    """Whether `strix::grouped_gemma_rmsnorm_bf16` accepts this call."""
    if not (
        x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.dim() == 2
        and num_groups >= 1
    ):
        return False
    rows, dim = x.shape
    if dim <= 0 or dim % num_groups != 0:
        return False
    group_dim = dim // num_groups
    if not (8 <= group_dim <= 8192 and group_dim % 8 == 0):
        return False
    if rows > ((1 << 31) - 1) // num_groups:
        return False
    return (
        _aligned_bf16_rows(x, rows, dim)
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and weight.numel() in (group_dim, dim)
        and weight.data_ptr() % 16 == 0
    )


# ---------------------------------------------------------------------------
# Runtime HIP wrappers (eager & inside custom ops)
# ---------------------------------------------------------------------------


def wrap_hc_silu(orig):
    def _hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
        hip = takes_hc_silu(x, hc_count)
        dim = x.shape[1] if x.dim() == 2 else 0
        _log_once(
            (SILU_NAME, dim, hc_count, hip),
            "libstrix: Qwen4Exp hc_silu(D=%d, hc=%d) -> %s",
            dim,
            hc_count,
            "strix hc_silu_bf16" if hip else "Triton hc_silu",
        )
        if not hip:
            return orig(x, hc_count)
        out = x.new_empty(x.shape)
        torch.ops.strix.hc_silu_bf16(out, x, int(hc_count))
        return out

    _hc_silu._strix = True
    _hc_silu._strix_orig = orig
    return _hc_silu


def wrap_hc_gate_mix(orig):
    def _hc_gate_mix(
        x: torch.Tensor, gate: torch.Tensor, hc_count: int
    ) -> torch.Tensor:
        hip = takes_hc_gate_mix(x, gate, hc_count)
        hc_dim = (x.shape[1] // hc_count) if (x.dim() == 2 and hc_count > 0) else 0
        _log_once(
            (GATE_MIX_NAME, hc_dim, hc_count, hip),
            "libstrix: Qwen4Exp hc_gate_mix(hc_dim=%d, hc=%d) -> %s",
            hc_dim,
            hc_count,
            "strix hc_gate_mix_bf16" if hip else "Triton hc_gate_mix",
        )
        if not hip:
            return orig(x, gate, hc_count)
        out = x.new_empty((x.shape[0], x.shape[1] // hc_count))
        torch.ops.strix.hc_gate_mix_bf16(out, x, gate, int(hc_count))
        return out

    _hc_gate_mix._strix = True
    _hc_gate_mix._strix_orig = orig
    return _hc_gate_mix


def wrap_hc_combine(orig):
    def _hc_combine(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor,
        hc_count: int,
    ) -> torch.Tensor:
        hip = takes_hc_combine(residual, block_output, injection_logits, hc_count)
        hc_dim = (
            (residual.shape[1] // hc_count)
            if (residual.dim() == 2 and hc_count > 0)
            else 0
        )
        _log_once(
            (COMBINE_NAME, hc_dim, hc_count, hip),
            "libstrix: Qwen4Exp hc_combine(hc_dim=%d, hc=%d) -> %s",
            hc_dim,
            hc_count,
            "strix hc_combine_bf16" if hip else "Triton hc_combine",
        )
        if not hip:
            return orig(residual, block_output, injection_logits, hc_count)
        out = residual.new_empty(residual.shape)
        torch.ops.strix.hc_combine_bf16(
            out, residual, block_output, injection_logits, int(hc_count)
        )
        return out

    _hc_combine._strix = True
    _hc_combine._strix_orig = orig
    return _hc_combine


def wrap_grouped_gemma_rmsnorm(orig):
    def _grouped_gemma_rmsnorm(
        x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
    ) -> torch.Tensor:
        hip = takes_grouped_gemma_rmsnorm(x, weight, num_groups)
        group_dim = (
            (x.shape[1] // num_groups) if (x.dim() == 2 and num_groups > 0) else 0
        )
        _log_once(
            (NORM_NAME, group_dim, num_groups, hip),
            "libstrix: Qwen4Exp grouped_gemma_rmsnorm(group_dim=%d, groups=%d) -> %s",
            group_dim,
            num_groups,
            "strix grouped_gemma_rmsnorm_bf16"
            if hip
            else "Triton grouped_gemma_rmsnorm",
        )
        if not hip:
            return orig(x, weight, eps, num_groups)
        out = x.new_empty(x.shape)
        torch.ops.strix.grouped_gemma_rmsnorm_bf16(
            out, x, weight, float(eps), int(num_groups)
        )
        return out

    _grouped_gemma_rmsnorm._strix = True
    _grouped_gemma_rmsnorm._strix_orig = orig
    return _grouped_gemma_rmsnorm


# ---------------------------------------------------------------------------
# torch.compile-safe custom ops
# ---------------------------------------------------------------------------


def _op_hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    return _impls[SILU_NAME](x, hc_count)


def _fake_hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    del hc_count
    return x.new_empty(x.shape)


def _op_hc_gate_mix(
    x: torch.Tensor, gate: torch.Tensor, hc_count: int
) -> torch.Tensor:
    return _impls[GATE_MIX_NAME](x, gate, hc_count)


def _fake_hc_gate_mix(
    x: torch.Tensor, gate: torch.Tensor, hc_count: int
) -> torch.Tensor:
    del gate
    return x.new_empty((x.shape[0], x.shape[1] // hc_count))


def _op_hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    return _impls[COMBINE_NAME](residual, block_output, injection_logits, hc_count)


def _fake_hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    del block_output, injection_logits, hc_count
    return residual.new_empty(residual.shape)


def _op_grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    return _impls[NORM_NAME](x, weight, eps, num_groups)


def _fake_grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    del weight, eps, num_groups
    return x.new_empty(x.shape)


def _ensure_custom_op(op_name: str, op_func, fake_impl):
    if op_name in _custom_ops:
        return _custom_ops[op_name]
    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        if not hasattr(torch.ops.vllm, op_name):
            direct_register_custom_op(
                op_name=op_name, op_func=op_func, fake_impl=fake_impl
            )
        op = getattr(torch.ops.vllm, op_name)
    except ImportError:
        if hasattr(torch.ops.strix_hc, op_name):
            op = getattr(torch.ops.strix_hc, op_name)
        else:
            op = torch.library.custom_op(f"strix_hc::{op_name}", mutates_args=())(
                op_func
            )
            op.register_fake(fake_impl)
    _custom_ops[op_name] = op
    return op


def _make_public_hc_silu(op, impl, orig):
    def hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
        if torch.compiler.is_compiling():
            return op(x, hc_count)
        return impl(x, hc_count)

    hc_silu._strix = True
    hc_silu._strix_orig = orig
    return hc_silu


def _make_public_hc_gate_mix(op, impl, orig):
    def hc_gate_mix(x: torch.Tensor, gate, hc_count: int) -> torch.Tensor:
        # Preserve strix_vllm.models.qwen4.exp._UpWeight's (lowrank, weight) tuple
        # handoff regardless of registration order between hc_ops and qwen4_exp.
        if isinstance(gate, tuple):
            return orig(x, gate, hc_count)
        if torch.compiler.is_compiling():
            return op(x, gate, hc_count)
        return impl(x, gate, hc_count)

    hc_gate_mix._strix = True
    hc_gate_mix._strix_orig = orig
    return hc_gate_mix


def _make_public_hc_combine(op, impl, orig):
    def hc_combine(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor,
        hc_count: int,
    ) -> torch.Tensor:
        if torch.compiler.is_compiling():
            return op(residual, block_output, injection_logits, hc_count)
        return impl(residual, block_output, injection_logits, hc_count)

    hc_combine._strix = True
    hc_combine._strix_orig = orig
    return hc_combine


def _make_public_grouped_gemma_rmsnorm(op, impl, orig):
    def grouped_gemma_rmsnorm(
        x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
    ) -> torch.Tensor:
        if torch.compiler.is_compiling():
            return op(x, weight, eps, num_groups)
        return impl(x, weight, eps, num_groups)

    grouped_gemma_rmsnorm._strix = True
    grouped_gemma_rmsnorm._strix_orig = orig
    return grouped_gemma_rmsnorm


# ---------------------------------------------------------------------------
# Idempotent module installers
# ---------------------------------------------------------------------------


def _install_op(
    hc_module,
    hcm_module,
    *,
    key: str,
    priv_attr: str,
    pub_attr: str,
    custom_op_name: str,
    op_func,
    fake_impl,
    wrap_impl,
    make_public,
) -> bool:
    if hc_module is None and hcm_module is None:
        return False

    changed = False
    impl = None

    # 1. Rebind private impl on hc_module (and hcm_module when imported by value).
    if hc_module is not None:
        priv = getattr(hc_module, priv_attr, None)
        if priv is not None:
            if getattr(priv, "_strix", False):
                impl = priv
            else:
                impl = wrap_impl(priv)
                setattr(hc_module, priv_attr, impl)
                changed = True
    if impl is None:
        for mod in (hc_module, hcm_module):
            if mod is None:
                continue
            cand = getattr(mod, priv_attr, None) or getattr(mod, pub_attr, None)
            if cand is not None:
                impl = cand if getattr(cand, "_strix", False) else wrap_impl(cand)
                break
    if impl is None:
        return False

    _impls[key] = impl

    if hcm_module is not None:
        hcm_priv = getattr(hcm_module, priv_attr, None)
        if hcm_priv is not None and not getattr(hcm_priv, "_strix", False):
            setattr(hcm_module, priv_attr, impl)
            changed = True

    # 2. Register the torch.compile-safe custom op and rebind public entry points.
    op = _ensure_custom_op(custom_op_name, op_func, fake_impl)
    pub_wrapped = None
    hc_pub_orig = None

    if hc_module is not None:
        hc_pub = getattr(hc_module, pub_attr, None)
        if hc_pub is not None:
            if getattr(hc_pub, "_strix", False):
                pub_wrapped = hc_pub
                hc_pub_orig = getattr(hc_pub, "_strix_orig", None)
            else:
                hc_pub_orig = hc_pub
                pub_wrapped = make_public(op, impl, hc_pub)
                setattr(hc_module, pub_attr, pub_wrapped)
                changed = True

    if hcm_module is not None:
        hcm_pub = getattr(hcm_module, pub_attr, None)
        if hcm_pub is not None and not getattr(hcm_pub, "_strix", False):
            if pub_wrapped is not None and hcm_pub is hc_pub_orig:
                setattr(hcm_module, pub_attr, pub_wrapped)
            else:
                setattr(hcm_module, pub_attr, make_public(op, impl, hcm_pub))
            changed = True

    return changed


def install_hc_silu(hc_module, hcm_module=None) -> bool:
    """Rebind `hc_silu` and `_hc_silu` on `ops.hc` and `hyperconnection`."""
    return _install_op(
        hc_module,
        hcm_module,
        key=SILU_NAME,
        priv_attr="_hc_silu",
        pub_attr="hc_silu",
        custom_op_name="strix_hc_silu",
        op_func=_op_hc_silu,
        fake_impl=_fake_hc_silu,
        wrap_impl=wrap_hc_silu,
        make_public=_make_public_hc_silu,
    )


def install_hc_gate_mix(hc_module, hcm_module=None) -> bool:
    """Rebind `hc_gate_mix` and `_hc_gate_mix` on `ops.hc` and `hyperconnection`."""
    return _install_op(
        hc_module,
        hcm_module,
        key=GATE_MIX_NAME,
        priv_attr="_hc_gate_mix",
        pub_attr="hc_gate_mix",
        custom_op_name="strix_hc_gate_mix",
        op_func=_op_hc_gate_mix,
        fake_impl=_fake_hc_gate_mix,
        wrap_impl=wrap_hc_gate_mix,
        make_public=_make_public_hc_gate_mix,
    )


def install_hc_combine(hc_module, hcm_module=None) -> bool:
    """Rebind `hc_combine` and `_hc_combine` on `ops.hc` and `hyperconnection`."""
    return _install_op(
        hc_module,
        hcm_module,
        key=COMBINE_NAME,
        priv_attr="_hc_combine",
        pub_attr="hc_combine",
        custom_op_name="strix_hc_combine",
        op_func=_op_hc_combine,
        fake_impl=_fake_hc_combine,
        wrap_impl=wrap_hc_combine,
        make_public=_make_public_hc_combine,
    )


def install_grouped_gemma_rmsnorm(hc_module, hcm_module=None) -> bool:
    """Rebind `grouped_gemma_rmsnorm` and `_grouped_gemma_rmsnorm`."""
    return _install_op(
        hc_module,
        hcm_module,
        key=NORM_NAME,
        priv_attr="_grouped_gemma_rmsnorm",
        pub_attr="grouped_gemma_rmsnorm",
        custom_op_name="strix_grouped_gemma_rmsnorm",
        op_func=_op_grouped_gemma_rmsnorm,
        fake_impl=_fake_grouped_gemma_rmsnorm,
        wrap_impl=wrap_grouped_gemma_rmsnorm,
        make_public=_make_public_grouped_gemma_rmsnorm,
    )


def _has_op(name: str) -> bool:
    try:
        getattr(torch.ops.strix, name)
        return True
    except (AttributeError, RuntimeError):
        return False


def _try_import(name: str):
    try:
        return importlib.import_module(name)
    except (ImportError, RuntimeError):
        return None


def register() -> None:
    from strix_vllm import disabled

    if disabled(GROUP_NAME):
        return

    want_silu = not disabled(SILU_NAME) and _has_op("hc_silu_bf16")
    want_gate_mix = not disabled(GATE_MIX_NAME) and _has_op("hc_gate_mix_bf16")
    want_combine = not disabled(COMBINE_NAME) and _has_op("hc_combine_bf16")
    want_norm = not disabled(NORM_NAME) and _has_op("grouped_gemma_rmsnorm_bf16")
    if not (want_silu or want_gate_mix or want_combine or want_norm):
        return

    hc_mod = _try_import(HC_MODULE)
    hcm_mod = _try_import(HCM_MODULE)
    if hc_mod is None and hcm_mod is None:
        return

    if want_silu:
        install_hc_silu(hc_mod, hcm_mod)
    if want_gate_mix:
        install_hc_gate_mix(hc_mod, hcm_mod)
    if want_combine:
        install_hc_combine(hc_mod, hcm_mod)
    if want_norm:
        install_grouped_gemma_rmsnorm(hc_mod, hcm_mod)
