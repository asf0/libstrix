# SPDX-License-Identifier: GPL-3.0-only
"""Qwen3.5 / 3.6 / 3.8 attention front-end and output-gate kernels on HIP:

- `fused_qk_rmsnorm_rope_gate` -> `strix::fused_qk_rmsnorm_rope_gate_bf16`
  (gated by `STRIX_DISABLE=qwen3_5_qk_norm`);
- `fused_sigmoid_gate_mul` -> `strix::fused_sigmoid_gate_mul_bf16`
  (gated by `STRIX_DISABLE=qwen3_5_gate_mul`).

`vllm.model_executor.models.qwen3_next` imports both functions by value from
their defining modules (`vllm.model_executor.layers.fused_qk_norm_rope` and
`vllm.kernels.triton.fused_sigmoid_gate_mul`), so `register()` rebinds BOTH
the defining module and `qwen3_next` (idempotently). Any unsupported dtype,
shape, alignment, or non-`None` `scale`/`key` falls back to the original
function, which returns `(out, scale)`.
"""

import importlib

import torch

QK_NORM_NAME = "qwen3_5_qk_norm"
GATE_MUL_NAME = "qwen3_5_gate_mul"

QK_NORM_MODULE = "vllm.model_executor.layers.fused_qk_norm_rope"
GATE_MUL_MODULE = "vllm.kernels.triton.fused_sigmoid_gate_mul"
QWEN3_NEXT_MODULE = "vllm.model_executor.models.qwen3_next"
QWEN3_5_MODULE = "vllm.model_executor.models.qwen3_5"

_qk_norm_ok: dict[tuple, bool] = {}
_gate_mul_ok: bool | None = None
_logged: set[tuple] = set()
_QK_NORM_OP = None
_GATE_MUL_OP = None
_ORIG_QK_NORM = None
_ORIG_GATE_MUL = None


def _log_once(key: tuple, msg: str, *args) -> None:
    if key in _logged:
        return
    _logged.add(key)
    try:
        from vllm.logger import init_logger

        init_logger(f"vllm.{__name__}").info(msg, *args)
    except ImportError:
        pass


def _aligned_bf16_rows(t: torch.Tensor, rows: int, cols: int) -> bool:
    return (
        t.dtype == torch.bfloat16
        and t.dim() == 2
        and t.shape[0] == rows
        and t.shape[1] == cols
        and t.stride(1) == 1
        and (rows <= 1 or t.stride(0) % 8 == 0)
        and t.data_ptr() % 16 == 0
    )


def _weight_ok(w: torch.Tensor, head_dim: int) -> bool:
    return (
        w.dtype in (torch.bfloat16, torch.float32)
        and w.dim() == 1
        and w.shape[0] == head_dim
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
    )


def takes_qk_norm(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    mrope_section=None,
) -> bool:
    """Whether `strix::fused_qk_rmsnorm_rope_gate_bf16` accepts these arguments."""
    if not (
        head_dim in (64, 128, 256)
        and rotary_dim > 0
        and rotary_dim <= head_dim
        and rotary_dim % 2 == 0
        and num_q_heads > 0
        and num_kv_heads > 0
        and q_gate.dim() == 2
    ):
        return False
    n_tokens = q_gate.shape[0]
    if n_tokens * (num_q_heads + num_kv_heads) >= (1 << 31):
        return False
    dev = q_gate.device
    if not (
        k.device == dev
        and q_weight.device == dev
        and k_weight.device == dev
        and cos_sin_cache.device == dev
        and positions.device == dev
    ):
        return False
    if not (
        _aligned_bf16_rows(q_gate, n_tokens, num_q_heads * 2 * head_dim)
        and _aligned_bf16_rows(k, n_tokens, num_kv_heads * head_dim)
        and _weight_ok(q_weight, head_dim)
        and _weight_ok(k_weight, head_dim)
        and cos_sin_cache.dtype in (torch.bfloat16, torch.float32)
        and cos_sin_cache.dim() == 2
        and cos_sin_cache.shape[1] == rotary_dim
        and cos_sin_cache.stride(1) == 1
        and positions.dtype in (torch.int32, torch.int64)
    ):
        return False
    if positions.dim() == 1:
        return positions.shape[0] == n_tokens and mrope_section is None
    if positions.dim() == 2:
        return (
            positions.shape[0] == 3
            and positions.shape[1] == n_tokens
            and mrope_section is not None
            and len(mrope_section) == 3
            and all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in mrope_section)
            and sum(mrope_section) == rotary_dim // 2
        )
    return False


def _select_qk_norm(
    head_dim: int,
    rotary_dim: int,
    q_weight_dtype: torch.dtype,
    k_weight_dtype: torch.dtype,
    cache_dtype: torch.dtype,
) -> bool:
    key = (head_dim, rotary_dim, q_weight_dtype, k_weight_dtype, cache_dtype)
    ok = _qk_norm_ok.get(key)
    if ok is None:
        import strix

        ok = (
            strix.select(
                QK_NORM_NAME,
                head_dim=head_dim,
                rotary_dim=rotary_dim,
                dtype=torch.bfloat16,
                weight_dtype=q_weight_dtype,
                cache_dtype=cache_dtype,
            )
            is not None
            and (
                k_weight_dtype == q_weight_dtype
                or strix.select(
                    QK_NORM_NAME,
                    head_dim=head_dim,
                    rotary_dim=rotary_dim,
                    dtype=torch.bfloat16,
                    weight_dtype=k_weight_dtype,
                    cache_dtype=cache_dtype,
                )
                is not None
            )
        )
        _qk_norm_ok[key] = ok
    return ok


def takes_gate_mul(
    x: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor | None = None,
) -> bool:
    """Whether `strix::fused_sigmoid_gate_mul_bf16` accepts these arguments."""
    return (
        scale is None
        and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and x.dim() == 2
        and x.shape == gate.shape
        and x.device == gate.device
        and x.is_contiguous()
        and gate.is_contiguous()
    )


def _select_gate_mul() -> bool:
    global _gate_mul_ok
    if _gate_mul_ok is None:
        import strix

        _gate_mul_ok = strix.select(GATE_MUL_NAME, dtype=torch.bfloat16) is not None
    return _gate_mul_ok


def _ensure_qk_norm_op(orig):
    global _QK_NORM_OP, _ORIG_QK_NORM
    _ORIG_QK_NORM = orig
    if _QK_NORM_OP is not None:
        return _QK_NORM_OP
    op_name = "strix_fused_qk_rmsnorm_rope_gate"

    def _op(
        q_gate: torch.Tensor,
        k: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        eps: float,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_dim: int,
        sec_t: int,
        sec_h: int,
        sec_w: int,
        norm_beta: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mrope_section = [sec_t, sec_h, sec_w] if sec_t >= 0 else None
        hip = (
            q_gate.is_cuda
            and takes_qk_norm(
                q_gate,
                k,
                q_weight,
                k_weight,
                cos_sin_cache,
                positions,
                num_q_heads,
                num_kv_heads,
                head_dim,
                rotary_dim,
                mrope_section,
            )
            and _select_qk_norm(
                head_dim, rotary_dim, q_weight.dtype, k_weight.dtype, cos_sin_cache.dtype
            )
        )
        _log_once(
            ("qk_norm", head_dim, rotary_dim, sec_t >= 0, hip),
            "libstrix: Qwen3.5 QK-norm+RoPE+gate(D=%d, rot=%d, mrope=%s) -> %s",
            head_dim,
            rotary_dim,
            sec_t >= 0,
            "strix fused_qk_rmsnorm_rope_gate_bf16" if hip else "Triton fused_qk_rmsnorm_rope_gate",
        )
        if not hip:
            return _ORIG_QK_NORM(
                q_gate,
                k,
                q_weight,
                k_weight,
                cos_sin_cache,
                positions,
                eps,
                num_q_heads,
                num_kv_heads,
                head_dim,
                rotary_dim,
                mrope_section=mrope_section,
                norm_beta=norm_beta,
            )
        n_tokens = q_gate.shape[0]
        q_out = torch.empty(
            (n_tokens, num_q_heads * head_dim), dtype=q_gate.dtype, device=q_gate.device
        )
        k_out = torch.empty(
            (n_tokens, num_kv_heads * head_dim), dtype=k.dtype, device=k.device
        )
        gate_out = torch.empty_like(q_out)
        if n_tokens == 0:
            return q_out, k_out, gate_out
        torch.ops.strix.fused_qk_rmsnorm_rope_gate_bf16(
            q_out,
            k_out,
            gate_out,
            q_gate,
            k,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            float(eps),
            int(num_q_heads),
            int(num_kv_heads),
            int(head_dim),
            int(rotary_dim),
            int(sec_t),
            int(sec_h),
            int(sec_w),
            float(norm_beta),
        )
        return q_out, k_out, gate_out

    def _fake(
        q_gate: torch.Tensor,
        k: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        eps: float,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_dim: int,
        sec_t: int,
        sec_h: int,
        sec_w: int,
        norm_beta: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del q_weight, k_weight, cos_sin_cache, positions, eps, rotary_dim, sec_t, sec_h, sec_w, norm_beta
        n_tokens = q_gate.shape[0]
        q_out = q_gate.new_empty((n_tokens, num_q_heads * head_dim))
        k_out = k.new_empty((n_tokens, num_kv_heads * head_dim))
        gate_out = torch.empty_like(q_out)
        return q_out, k_out, gate_out

    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        if not hasattr(torch.ops.vllm, op_name):
            direct_register_custom_op(
                op_name=op_name,
                op_func=_op,
                fake_impl=_fake,
            )
        _QK_NORM_OP = getattr(torch.ops.vllm, op_name)
    except ImportError:
        if hasattr(torch.ops.strix_qk, op_name):
            _QK_NORM_OP = getattr(torch.ops.strix_qk, op_name)
        else:
            op = torch.library.custom_op(f"strix_qk::{op_name}", mutates_args=())(_op)
            op.register_fake(_fake)
            _QK_NORM_OP = op
    return _QK_NORM_OP


def _ensure_gate_mul_op(orig):
    global _GATE_MUL_OP, _ORIG_GATE_MUL
    _ORIG_GATE_MUL = orig
    if _GATE_MUL_OP is not None:
        return _GATE_MUL_OP
    op_name = "strix_fused_sigmoid_gate_mul"

    def _op(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        hip = x.is_cuda and takes_gate_mul(x, gate, None) and _select_gate_mul()
        width = x.shape[-1] if x.ndim >= 1 else 0
        _log_once(
            ("gate_mul", width, hip),
            "libstrix: Qwen3.5 sigmoid_gate_mul(%d) -> %s",
            width,
            "strix fused_sigmoid_gate_mul_bf16" if hip else "Triton fused_sigmoid_gate_mul",
        )
        if not hip:
            res = _ORIG_GATE_MUL(x, gate, None)
            return res[0] if isinstance(res, tuple) else res
        out = torch.empty_like(x)
        if x.numel() == 0:
            return out
        torch.ops.strix.fused_sigmoid_gate_mul_bf16(out, x, gate)
        return out

    def _fake(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        del gate
        return torch.empty_like(x)

    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        if not hasattr(torch.ops.vllm, op_name):
            direct_register_custom_op(
                op_name=op_name,
                op_func=_op,
                fake_impl=_fake,
            )
        _GATE_MUL_OP = getattr(torch.ops.vllm, op_name)
    except ImportError:
        if hasattr(torch.ops.strix_qk, op_name):
            _GATE_MUL_OP = getattr(torch.ops.strix_qk, op_name)
        else:
            op = torch.library.custom_op(f"strix_qk::{op_name}", mutates_args=())(_op)
            op.register_fake(_fake)
            _GATE_MUL_OP = op
    return _GATE_MUL_OP


def wrap_qk_norm(orig):
    _ensure_qk_norm_op(orig)

    def fused_qk_rmsnorm_rope_gate(
        q_gate: torch.Tensor,
        k: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        eps: float,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_dim: int,
        mrope_section=None,
        norm_beta: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            torch.compiler.is_compiling()
            and _QK_NORM_OP is not None
            and q_gate.is_cuda
            and q_gate.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and head_dim in (64, 128, 256)
            and rotary_dim > 0
            and rotary_dim <= head_dim
            and rotary_dim % 2 == 0
            and (positions.dim() == 1 and mrope_section is None or positions.dim() == 2 and mrope_section is not None and len(mrope_section) == 3)
        ):
            if positions.ndim == 2:
                sec_t, sec_h, sec_w = (
                    int(mrope_section[0]),
                    int(mrope_section[1]),
                    int(mrope_section[2]),
                )
            else:
                sec_t, sec_h, sec_w = -1, 0, 0
            return _QK_NORM_OP(
                q_gate,
                k,
                q_weight,
                k_weight,
                cos_sin_cache,
                positions,
                float(eps),
                int(num_q_heads),
                int(num_kv_heads),
                int(head_dim),
                int(rotary_dim),
                sec_t,
                sec_h,
                sec_w,
                float(norm_beta),
            )
        hip = (
            q_gate.is_cuda
            and takes_qk_norm(
                q_gate,
                k,
                q_weight,
                k_weight,
                cos_sin_cache,
                positions,
                num_q_heads,
                num_kv_heads,
                head_dim,
                rotary_dim,
                mrope_section,
            )
            and _select_qk_norm(
                head_dim, rotary_dim, q_weight.dtype, k_weight.dtype, cos_sin_cache.dtype
            )
        )
        has_mrope = positions.ndim == 2
        _log_once(
            ("qk_norm", head_dim, rotary_dim, has_mrope, hip),
            "libstrix: Qwen3.5 QK-norm+RoPE+gate(D=%d, rot=%d, mrope=%s) -> %s",
            head_dim,
            rotary_dim,
            has_mrope,
            "strix fused_qk_rmsnorm_rope_gate_bf16" if hip else "Triton fused_qk_rmsnorm_rope_gate",
        )
        if not hip:
            return orig(
                q_gate,
                k,
                q_weight,
                k_weight,
                cos_sin_cache,
                positions,
                eps,
                num_q_heads,
                num_kv_heads,
                head_dim,
                rotary_dim,
                mrope_section=mrope_section,
                norm_beta=norm_beta,
            )
        n_tokens = q_gate.shape[0]
        q_out = torch.empty(
            (n_tokens, num_q_heads * head_dim), dtype=q_gate.dtype, device=q_gate.device
        )
        k_out = torch.empty(
            (n_tokens, num_kv_heads * head_dim), dtype=k.dtype, device=k.device
        )
        gate_out = torch.empty_like(q_out)
        if n_tokens == 0:
            return q_out, k_out, gate_out
        if has_mrope:
            sec_t, sec_h, sec_w = (
                int(mrope_section[0]),
                int(mrope_section[1]),
                int(mrope_section[2]),
            )
        else:
            sec_t, sec_h, sec_w = -1, 0, 0
        torch.ops.strix.fused_qk_rmsnorm_rope_gate_bf16(
            q_out,
            k_out,
            gate_out,
            q_gate,
            k,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            float(eps),
            int(num_q_heads),
            int(num_kv_heads),
            int(head_dim),
            int(rotary_dim),
            sec_t,
            sec_h,
            sec_w,
            float(norm_beta),
        )
        return q_out, k_out, gate_out

    fused_qk_rmsnorm_rope_gate._strix = True
    fused_qk_rmsnorm_rope_gate._strix_orig = orig
    return fused_qk_rmsnorm_rope_gate


def wrap_gate_mul(orig):
    _ensure_gate_mul_op(orig)

    def fused_sigmoid_gate_mul(
        x: torch.Tensor,
        gate: torch.Tensor,
        scale: torch.Tensor | None = None,
        key=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if (
            torch.compiler.is_compiling()
            and _GATE_MUL_OP is not None
            and scale is None
            and key is None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and gate.dtype == torch.bfloat16
            and x.dim() == 2
            and x.shape == gate.shape
        ):
            return _GATE_MUL_OP(x, gate), None
        hip = (
            x.is_cuda
            and key is None
            and takes_gate_mul(x, gate, scale)
            and _select_gate_mul()
        )
        width = x.shape[-1] if x.ndim >= 1 else 0
        _log_once(
            ("gate_mul", width, hip),
            "libstrix: Qwen3.5 sigmoid_gate_mul(%d) -> %s",
            width,
            "strix fused_sigmoid_gate_mul_bf16" if hip else "Triton fused_sigmoid_gate_mul",
        )
        if not hip:
            return orig(x, gate, scale) if key is None else orig(x, gate, scale, key)
        out = torch.empty_like(x)
        if x.numel() > 0:
            torch.ops.strix.fused_sigmoid_gate_mul_bf16(out, x, gate)
        return out, None

    fused_sigmoid_gate_mul._strix = True
    fused_sigmoid_gate_mul._strix_orig = orig
    return fused_sigmoid_gate_mul


def install_qk_norm(module, wrapper=None) -> bool:
    """Rebind `module.fused_qk_rmsnorm_rope_gate`; False when absent or already ours."""
    fn = getattr(module, "fused_qk_rmsnorm_rope_gate", None)
    if fn is None or getattr(fn, "_strix", False):
        return False
    module.fused_qk_rmsnorm_rope_gate = wrapper if wrapper is not None else wrap_qk_norm(fn)
    return True


def install_gate_mul(module, wrapper=None) -> bool:
    """Rebind `module.fused_sigmoid_gate_mul`; False when absent or already ours."""
    fn = getattr(module, "fused_sigmoid_gate_mul", None)
    if fn is None or getattr(fn, "_strix", False):
        return False
    module.fused_sigmoid_gate_mul = wrapper if wrapper is not None else wrap_gate_mul(fn)
    return True


def _register_qk_norm() -> None:
    from strix_vllm import disabled

    if disabled(QK_NORM_NAME):
        return
    try:
        torch.ops.strix.fused_qk_rmsnorm_rope_gate_bf16  # noqa: B018
    except (AttributeError, RuntimeError):
        return
    wrapper = None
    for mod_name in (QK_NORM_MODULE, QWEN3_NEXT_MODULE):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, "fused_qk_rmsnorm_rope_gate", None)
        if fn is None or getattr(fn, "_strix", False):
            continue
        if wrapper is None:
            wrapper = wrap_qk_norm(fn)
        mod.fused_qk_rmsnorm_rope_gate = wrapper


def _register_gate_mul() -> None:
    from strix_vllm import disabled

    if disabled(GATE_MUL_NAME):
        return
    try:
        torch.ops.strix.fused_sigmoid_gate_mul_bf16  # noqa: B018
    except (AttributeError, RuntimeError):
        return
    wrapper = None
    for mod_name in (GATE_MUL_MODULE, QWEN3_NEXT_MODULE):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, "fused_sigmoid_gate_mul", None)
        if fn is None or getattr(fn, "_strix", False):
            continue
        if wrapper is None:
            wrapper = wrap_gate_mul(fn)
        mod.fused_sigmoid_gate_mul = wrapper


def _register_qwen3_5_decoder_flags() -> None:
    """Enable fused attention gate / QK-norm flags on generic Qwen3_5DecoderLayer
    (used by MiniCPM-V-4.6/4.7 and Qwen3.5 on non-amd/model.py paths)."""
    try:
        mod = importlib.import_module(QWEN3_5_MODULE)
    except (ImportError, KeyError):
        return
    cls = getattr(mod, "Qwen3_5DecoderLayer", None)
    if cls is None:
        return
    orig_init = getattr(cls, "__init__", None)
    if orig_init is None or getattr(orig_init, "_strix", False):
        return

    def __init__(self, *args, **kwargs):
        from strix_vllm import disabled

        orig_init(self, *args, **kwargs)
        if getattr(self, "layer_type", None) == "full_attention" and hasattr(self, "self_attn"):
            if not disabled(GATE_MUL_NAME):
                self.self_attn.use_fused_output_gate = True
            if not disabled(QK_NORM_NAME) and getattr(
                self.self_attn, "supports_fused_qk_norm_rope_gate", False
            ):
                self.self_attn.use_fused_qk_norm_rope_gate = True

    __init__._strix = True
    __init__._strix_orig = orig_init
    cls.__init__ = __init__


def register() -> None:
    _register_qk_norm()
    _register_gate_mul()
    from strix_vllm import disabled

    if not (disabled(QK_NORM_NAME) and disabled(GATE_MUL_NAME)):
        _register_qwen3_5_decoder_flags()
