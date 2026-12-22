# SPDX-License-Identifier: GPL-3.0-only
"""Load-time binding and graph-safe helpers for v1 abliteration overlays.

The overlay is resolved and validated during plugin/model initialization, never
inside a forward pass.  Eager and compiled model paths use buffers attached to
 each decoder layer; the eager NPU loops can use the same spec directly.
"""

from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from strix_vllm import disabled
from strix_vllm.abliteration import AbliterationSpec, load_abliteration_from_env

_R_BUF = "_strix_ablate_r"
_ALPHA = "_strix_ablate_alpha"
_NORM = "_strix_ablate_norm_preserving"
_POSITIVE = "_strix_ablate_positive_only"
_OWNED = "_strix_ablate_owned"


@dataclass
class _OverlaySource:
    """The resolved source and validation-time identity of ``_spec``.

    A source is process-lifetime state.  In particular, a local file can be
    replaced without changing its path, so a size/mtime check alone is not
    enough: inode and ctime are included as well.  The ``spec`` reference lets
    tests or embedders replace ``_spec`` without accidentally reusing an
    unrelated source record.
    """

    requested: str
    path: Path
    stat: tuple[int, int, int, int, int] | None
    spec: AbliterationSpec


_spec: AbliterationSpec | None = None
_spec_source: _OverlaySource | None = None


def _requested_overlay() -> str | None:
    if disabled("abliteration"):
        return None
    requested = os.environ.get("STRIX_ABLITERATION_OVERLAY", "").strip()
    return requested or None


def _stat_signature(path: Path) -> tuple[int, int, int, int, int] | None:
    """Return a cheap source identity without reading overlay contents."""

    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def _make_source(requested: str, spec: AbliterationSpec) -> _OverlaySource:
    # ``spec.path`` is the resolved local path for both local and hf:// inputs.
    # Absolute paths keep a relative input stable if the process cwd changes.
    path = Path(spec.path).absolute()
    return _OverlaySource(requested, path, _stat_signature(path), spec)


def _midprocess_change_error() -> RuntimeError:
    return RuntimeError(
        "libstrix abliteration overlay changed, was unset, or was disabled "
        "after validation; restart the process (or reload and rebind every "
        "model) before changing its lifecycle"
    )


def _check_source(source: _OverlaySource, requested: str) -> None:
    """Reject changes instead of mixing new cache identity with old bindings."""

    current_stat = _stat_signature(source.path)
    if source.requested != requested or source.stat != current_stat:
        raise _midprocess_change_error()


def get_spec(device: str | torch.device | None = None) -> AbliterationSpec | None:
    """Return the process overlay, placing its directions at load time.

    The first call normally happens during plugin registration.  A later call
    with a different device only moves the already validated tensors; it does
    not resolve paths or read files again.  The source stat check is a startup
    lifecycle check: an overlay edit, environment-path change, disable, or
    unset is rejected rather than silently making the process spec and its
    cache identity differ.
    """

    global _spec, _spec_source
    requested = _requested_overlay()
    if requested is None:
        if _spec is not None:
            raise _midprocess_change_error()
        return None
    if _spec is None:
        _spec = load_abliteration_from_env()
        if _spec is None:
            _spec_source = None
            return None
        _spec_source = _make_source(requested, _spec)
    else:
        source = _spec_source
        if source is None or source.spec is not _spec:
            # This also supports embedders/tests that install an already
            # validated spec directly.  Normal runtime loads always have a
            # source record from the branch above.
            _spec_source = _make_source(requested, _spec)
        else:
            _check_source(source, requested)
    if device is not None:
        target = torch.device(device)
        if any(t.device != target for t in _spec.directions.values()):
            _spec = _spec.to(target)
            if _spec_source is not None:
                _spec_source.spec = _spec
    return _spec


def _project_with_params(
    x: torch.Tensor,
    r: torch.Tensor,
    alpha: float,
    norm_preserving: bool,
    positive_only: bool,
) -> torch.Tensor:
    """Project every D-sized branch in a contiguous BF16 residual tensor."""

    if x.dtype != torch.bfloat16:
        raise TypeError(f"abliteration expects BF16 residual states, got {x.dtype}")
    d = r.numel()
    if d == 0 or x.shape[-1] % d:
        raise ValueError(
            f"residual width {x.shape[-1]} is not divisible by direction width {d}"
        )
    if r.device != x.device:
        raise RuntimeError(
            "abliteration direction and residual are on different devices"
        )
    original_shape = x.shape
    flat = x if x.is_contiguous() else x.contiguous()
    flat = flat.reshape(-1, d)
    out = torch.ops.strix.proj_ablate_bf16(
        flat,
        r,
        float(alpha),
        bool(norm_preserving),
        bool(positive_only),
    )
    return out.reshape(original_shape)


def project(
    x: torch.Tensor,
    layer_idx: int,
    spec: AbliterationSpec | None,
) -> torch.Tensor:
    """Apply an active layer's direction to all branches in ``x``.

    This helper is intended for eager NPU loops.  Compiled/eager module paths
    should use :func:`project_bound` after :func:`bind_layer` so no spec dictionary
    lookup or overlay state is needed while tracing.
    """

    if spec is None:
        return x
    alpha = spec.active_alphas.get(int(layer_idx))
    if alpha is None:
        return x
    return _project_with_params(
        x,
        spec.directions[int(layer_idx)],
        alpha,
        spec.norm_preserving,
        spec.positive_only,
    )


def _layer_device(layer: torch.nn.Module) -> torch.device | None:
    """Find a real layer device without inspecting anything in forward."""

    for tensor in layer.parameters(recurse=False):
        return tensor.device
    for tensor in layer.buffers(recurse=False):
        return tensor.device
    return None


def _has_owned_binding(layer: torch.nn.Module) -> bool:
    if getattr(layer, _OWNED, False):
        return True
    # Recognize a complete binding made before the marker was introduced.
    # Partial user state with a reserved name is not enough to claim ownership.
    buffers = getattr(layer, "_buffers", None)
    state = getattr(layer, "__dict__", ())
    return (
        (buffers is not None and _R_BUF in buffers) or _R_BUF in state
    ) and all(
        name in state for name in (_ALPHA, _NORM, _POSITIVE)
    )


def _clear_layer(layer: torch.nn.Module) -> None:
    """Remove only state installed by :func:`bind_layer`.

    The ownership marker matters for modules that happen to have a user buffer
    or scalar with one of our reserved names.  Such state is not ours and must
    survive a disable/rebind call.
    """

    if not _has_owned_binding(layer):
        return
    buffers = getattr(layer, "_buffers", None)
    if buffers is not None and _R_BUF in buffers:
        del buffers[_R_BUF]
    non_persistent = getattr(layer, "_non_persistent_buffers_set", None)
    if non_persistent is not None:
        non_persistent.discard(_R_BUF)
    state = getattr(layer, "__dict__", None)
    if state is not None:
        for name in (_R_BUF, _ALPHA, _NORM, _POSITIVE, _OWNED):
            state.pop(name, None)


def _reserved_state_exists(layer: torch.nn.Module) -> bool:
    buffers = getattr(layer, "_buffers", None)
    state = getattr(layer, "__dict__", ())
    return any(
        (buffers is not None and name in buffers) or name in state
        for name in (_R_BUF, _ALPHA, _NORM, _POSITIVE)
    )


def bind_layer(
    layer: torch.nn.Module, spec: AbliterationSpec | None, index: int
) -> None:
    """Attach or clear one layer's direction and scalar options at load time."""

    if spec is None or index not in spec.active_alphas:
        _clear_layer(layer)
        return
    if not _has_owned_binding(layer) and _reserved_state_exists(layer):
        raise RuntimeError(
            f"{type(layer).__name__} already uses libstrix abliteration "
            "reserved state without an owned binding"
        )
    _clear_layer(layer)
    r = spec.directions[index].detach().contiguous()
    device = _layer_device(layer)
    if device is not None and r.device != device:
        # Binding happens after model construction/device placement, never in a
        # forward pass.  This also keeps a CPU-loaded spec safe with a GPU model.
        r = r.to(device=device)
    layer.register_buffer(_R_BUF, r, persistent=False)
    setattr(layer, _ALPHA, float(spec.active_alphas[index]))
    setattr(layer, _NORM, bool(spec.norm_preserving))
    setattr(layer, _POSITIVE, bool(spec.positive_only))
    setattr(layer, _OWNED, True)


def bind_layers(stack: Any, spec: AbliterationSpec | None) -> None:
    """Bind or clear a decoder ``ModuleList`` at the load-time boundary."""

    for index, layer in enumerate(stack):
        bind_layer(layer, spec, index)


def project_bound(x: torch.Tensor, layer: torch.nn.Module) -> torch.Tensor:
    """Project using only tensors/scalars already bound on ``layer``."""

    if not _has_owned_binding(layer):
        return x
    r = getattr(layer, _R_BUF, None)
    if r is None:
        return x
    return _project_with_params(
        x,
        r,
        getattr(layer, _ALPHA),
        getattr(layer, _NORM),
        getattr(layer, _POSITIVE),
    )


def has_bound_projection(layer: torch.nn.Module) -> bool:
    """Whether a layer has an active projection bound at load time."""

    return _has_owned_binding(layer) and getattr(layer, _R_BUF, None) is not None


def fingerprint(spec: AbliterationSpec) -> str:
    """Hash the complete validated overlay, including direction contents.

    This is called during startup/cache-key construction, not in a forward pass.
    CPU copies make the hash independent of whether the spec was later moved to
    a GPU.  It covers alphas, flags, active topology, and every declared vector.
    """

    h = hashlib.sha256(b"strix_ablate_v1\x00full-overlay\x00")
    h.update(struct.pack("!QQ", spec.hidden_size, spec.direction_count))
    h.update(struct.pack("!??", spec.norm_preserving, spec.positive_only))
    # Layer indices are validated as nonnegative but not capped at 63, so do
    # not truncate the arbitrary-precision active mask to a uint64.
    h.update(str(spec.active_layer_mask).encode("ascii"))
    h.update(b"\x00")
    for index in sorted(spec.layers):
        h.update(str(index).encode("ascii"))
        h.update(b"\x00")
        h.update(struct.pack("!d", float(spec.layers[index])))
        r = (
            spec.directions[index]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
        )
        h.update(struct.pack("!Q", r.numel()))
        h.update(r.numpy().tobytes())
    return h.hexdigest()


def cache_factor_from_env() -> str:
    """Return an overlay fingerprint for ``STRIX_VLLM_CACHE_KEY`` construction.

    Unchanged local and hf:// overlays reuse the validated process spec.  A
    changed source, disable, or unset is rejected by the runtime lifecycle
    checks instead of returning a key for different contents than the layers
    may already have bound.
    """

    if _requested_overlay() is None:
        if _spec is not None:
            raise _midprocess_change_error()
        return ""
    # fingerprint() makes its own CPU copies; do not move an already bound
    # GPU spec merely to construct the cache key.
    spec = get_spec()
    if spec is None:
        return ""
    # Keep the active topology identifiable in logs/cache entries while the
    # full fingerprint also covers directions, alphas, and scalar options.
    return "ablate=" + spec.active_layer_hash + "-" + fingerprint(spec)
