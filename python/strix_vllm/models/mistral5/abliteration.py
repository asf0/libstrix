# SPDX-License-Identifier: GPL-3.0-only
"""Load-time v1 abliteration binding for Mistral 5 residual streams.

The overlay is resolved by :mod:`strix_vllm.abliteration_runtime` during plugin
registration.  Decoder layers receive non-persistent direction buffers when the
model is constructed/loaded; forwards only use those buffers.  In particular,
this module never reads the overlay or moves tensors from a forward pass.
``residual_in_fp32=True`` is rejected for active overlays because the native
projection accepts BF16 residuals only.
"""

from __future__ import annotations

import os

import torch

from strix_vllm import disabled
from strix_vllm.abliteration import AbliterationSpec
from strix_vllm.abliteration_runtime import (
    bind_layer,
    get_spec,
    has_bound_attn_projection,
    has_bound_projection,
    project_bound,
    project_bound_attn,
)

_SPEC: AbliterationSpec | None = None
_BOUND_OWNER = "_strix_abliteration_bound"
_OWNED_BUFFERS = frozenset(
    (
        "_strix_ablate_r",
        "_strix_ablate_alphas",
        "_strix_ablate_attn_r",
        "_strix_ablate_attn_alphas",
    )
)


def active() -> bool:
    """Whether registration resolved an enabled overlay (without doing I/O)."""

    return (
        _SPEC is not None
        and not disabled("abliteration")
        and bool(os.environ.get("STRIX_ABLITERATION_OVERLAY", "").strip())
    )


def _has_layer_range(candidate) -> bool:
    return (
        candidate is not None
        and hasattr(candidate, "layers")
        and hasattr(candidate, "start_layer")
        and hasattr(candidate, "end_layer")
        and not isinstance(candidate.layers, torch.nn.ModuleDict)
    )


def _layer_range(owner: torch.nn.Module) -> tuple[int, int]:
    if not _has_layer_range(owner):
        raise ValueError(
            "Mistral5 decoder stacks require start_layer and end_layer metadata"
        )
    return int(owner.start_layer), int(owner.end_layer)


def _layer_owner(root: torch.nn.Module):
    """Find a decoder owner with complete global PP range metadata."""

    if _has_layer_range(root):
        return root
    language_model = getattr(root, "language_model", None)
    # MTP's string-keyed ModuleDict and incomplete wrapper stacks are not
    # guessed to be global decoder lists.
    for candidate in (
        language_model,
        getattr(language_model, "model", None),
        getattr(root, "model", None),
    ):
        if _has_layer_range(candidate):
            return candidate
    return None


def _uses_fp32_residuals(owner: torch.nn.Module) -> bool:
    return bool(
        getattr(owner, "residual_in_fp32", False)
        or getattr(getattr(owner, "config", None), "residual_in_fp32", False)
    )


def validate_residual_dtype(
    owner: torch.nn.Module, streams: torch.Tensor | None = None
) -> None:
    """Fail before layer/NPU writes when bound residuals cannot be projected."""

    if not getattr(owner, _BOUND_OWNER, False):
        return
    if _uses_fp32_residuals(owner):
        raise TypeError(
            "Mistral5 abliteration does not support residual_in_fp32=True; "
            "use BF16 residual streams or disable the overlay"
        )
    if streams is not None and streams.dtype != torch.bfloat16:
        raise TypeError(
            "Mistral5 abliteration requires BF16 residual streams, "
            f"got {streams.dtype}"
        )


def layer_at(owner: torch.nn.Module, layer_idx: int) -> torch.nn.Module:
    """Return a layer by global index for full or local decoder stacks."""

    layers = owner.layers
    start_layer, end_layer = _layer_range(owner)
    if start_layer > 0 and len(layers) == end_layer - start_layer:
        layer_idx -= start_layer
    return layers[layer_idx]


def _layer_device(layer: torch.nn.Module) -> torch.device | None:
    """Find a real device through decoder submodules, never in forward."""

    for tensor in layer.parameters():
        if tensor.device.type != "meta":
            return tensor.device
    for name, tensor in layer.named_buffers():
        if name not in _OWNED_BUFFERS and tensor.device.type != "meta":
            return tensor.device
    return None


def _clear_bound_owner(module: torch.nn.Module) -> None:
    """Remove Mistral's binding marker without touching layer projections."""

    module.__dict__.pop(_BOUND_OWNER, None)


def _validate_hidden_size(
    owner: torch.nn.Module, layer: torch.nn.Module, spec: AbliterationSpec, layer_idx: int
) -> None:
    """Reject an overlay whose D does not match the model's branch hidden size."""

    hidden_size = getattr(getattr(owner, "config", None), "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(getattr(layer, "config", None), "hidden_size", None)
    if hidden_size is not None and int(hidden_size) != spec.hidden_size:
        raise ValueError(
            f"Mistral5 abliteration layer {layer_idx}: direction width "
            f"{spec.hidden_size} does not match model hidden size {hidden_size}"
        )


def bind_model(root: torch.nn.Module, spec: AbliterationSpec | None) -> None:
    """Bind or clear directions on a CausalLM, ConditionalGen, or model root.

    ``make_layers`` keeps a full global-indexed list with ``PPMissingLayer``
    placeholders.  Only this rank's ``start_layer:end_layer`` entries are real
    layers; binding the placeholders would attach directions to the wrong
    modules.  A local stack and explicit ``layer_idx`` attributes are accepted
    as well for wrappers and CPU tests.  Owners must provide complete range
    metadata; incomplete stacks are ignored rather than guessed.  ML5 decoder
    parameters live in submodules, so choose each layer's device recursively at
    load time.  ``spec=None`` and newly inactive layers clear only owned state.
    """

    owner = _layer_owner(root)
    if owner is None:
        return
    layers = owner.layers
    start_layer, end_layer = _layer_range(owner)

    # A local stack is distinguishable from make_layers' full list on nonzero
    # PP ranks: its length is exactly the local range length.  At rank zero the
    # two representations have the same index mapping, so either interpretation
    # is safe.  Full make_layers lists always use their range indices; a
    # wrapper's local ``layer_idx`` attribute must never override them.
    local_stack = start_layer > 0 and len(layers) == end_layer - start_layer
    if local_stack:
        indexed_layers = []
        for local_index, layer in enumerate(layers):
            layer_idx = start_layer + local_index
            explicit_idx = int(getattr(layer, "layer_idx", layer_idx))
            if explicit_idx != layer_idx:
                raise ValueError(
                    f"local layer_idx {explicit_idx} does not match global "
                    f"index {layer_idx}"
                )
            indexed_layers.append((layer_idx, layer))
    else:
        indexed_layers = [
            (layer_idx, layers[layer_idx])
            for layer_idx in range(start_layer, end_layer)
        ]

    if spec is None:
        for layer_idx, layer in indexed_layers:
            bind_layer(layer, None, layer_idx)
            _clear_bound_owner(layer)
        _clear_bound_owner(owner)
        if root is not owner:
            _clear_bound_owner(root)
        return

    active_post = spec.active_alphas
    active_attn = spec.active_attn_alphas
    active_any = set(active_post) | set(active_attn)
    if (
        any(layer_idx in active_any for layer_idx, _ in indexed_layers)
        and _uses_fp32_residuals(owner)
    ):
        raise ValueError(
            "Mistral5 abliteration does not support residual_in_fp32=True; "
            "use BF16 residual streams or disable STRIX_ABLITERATION_OVERLAY"
        )

    def _ensure_dev(layer: torch.nn.Module, dev: torch.device, buf: str, attr: str | None = None) -> None:
        t = getattr(layer, buf, None)
        if isinstance(t, torch.Tensor) and t.device != dev:
            moved = t.to(device=dev).contiguous()
            layer._buffers[buf] = moved
            if attr is not None:
                setattr(layer, attr, moved)

    specs_by_device: dict[torch.device, AbliterationSpec] = {}
    bound_any = False
    for layer_idx, layer in indexed_layers:
        if layer_idx not in active_any:
            bind_layer(layer, None, layer_idx)
            _clear_bound_owner(layer)
            continue
        _validate_hidden_size(owner, layer, spec, layer_idx)
        device = _layer_device(layer)
        if device is None:
            layer_spec = spec
        else:
            layer_spec = specs_by_device.get(device)
            if layer_spec is None:
                needs_move = any(
                    tensor.device != device for tensor in spec.directions.values()
                )
                if spec.attn_directions:
                    needs_move = needs_move or any(
                        tensor.device != device
                        for tensor in spec.attn_directions.values()
                    )
                layer_spec = spec.to(device) if needs_move else spec
                specs_by_device[device] = layer_spec
        bind_layer(layer, layer_spec, layer_idx)
        if device is not None:
            _ensure_dev(layer, device, "_strix_ablate_r")
            _ensure_dev(layer, device, "_strix_ablate_alphas", "_strix_ablate_alpha")
            _ensure_dev(layer, device, "_strix_ablate_attn_r")
            _ensure_dev(layer, device, "_strix_ablate_attn_alphas", "_strix_ablate_attn_alpha")
        setattr(layer, _BOUND_OWNER, True)
        bound_any = True
    if bound_any:
        setattr(owner, _BOUND_OWNER, True)
    else:
        _clear_bound_owner(owner)


def project_post_attn(streams: torch.Tensor, layer: torch.nn.Module) -> torch.Tensor:
    """Project every D-sized branch of the post-attention residual stream."""

    if not has_bound_attn_projection(layer):
        return streams
    if streams.dtype == torch.float32:
        raise TypeError(
            "Mistral5 abliteration does not support residual_in_fp32=True; "
            "use BF16 residual streams or disable the overlay"
        )
    if streams.dtype != torch.bfloat16:
        raise TypeError(
            "Mistral5 abliteration requires BF16 residual streams, "
            f"got {streams.dtype}"
        )
    return project_bound_attn(streams, layer)


def project_post_layer(streams: torch.Tensor, layer: torch.nn.Module) -> torch.Tensor:
    """Project every D-sized branch of a fully written residual tensor.

    ``project_bound`` performs the equivalent of viewing ``[T, S, D]`` and
    flattening back, while also accepting the native ``[T, S*D]`` layout.
    Inactive layers return the original tensor without a native op call.
    FP32 residual mode is rejected explicitly; the native op is BF16-only.
    """

    if not has_bound_projection(layer):
        return streams
    if streams.dtype == torch.float32:
        raise TypeError(
            "Mistral5 abliteration does not support residual_in_fp32=True; "
            "use BF16 residual streams or disable the overlay"
        )
    if streams.dtype != torch.bfloat16:
        raise TypeError(
            "Mistral5 abliteration requires BF16 residual streams, "
            f"got {streams.dtype}"
        )
    return project_bound(streams, layer)


def wrap_stock_layer(orig):
    """Add post-layer projection to the stock decoder forward as a fallback."""

    def forward(self, positions: torch.Tensor, residual_streams: torch.Tensor):
        validate_residual_dtype(self, residual_streams)
        streams = orig(self, positions, residual_streams)
        return project_post_layer(streams, self)

    forward._strix_abliteration = True  # type: ignore[attr-defined]
    return forward


def install_stock_layer_hook() -> None:
    """Install the fallback when wide-residual kernels are unavailable/disabled."""

    if not active():
        return
    try:
        from vllm.models.mistral.mistral5.amd import model as ml5_model
    except ImportError:
        return
    model_cls = getattr(ml5_model, "Mistral5Model", None)
    if model_cls is not None and getattr(model_cls.forward, "_strix", False):
        # The cross-layer wrapper already contains the post-write projection.
        return
    layer_cls = getattr(ml5_model, "Mistral5DecoderLayer", None)
    if layer_cls is None:
        return
    layer_forward = layer_cls.forward
    if getattr(layer_forward, "_strix", False) or getattr(
        layer_forward, "_strix_abliteration", False
    ):
        # Either the optimized layer wrapper or an earlier fallback already
        # owns this forward.  Do not stack another projection wrapper on it.
        return
    layer_cls.forward = wrap_stock_layer(layer_forward)


def _install_hooks(spec: AbliterationSpec) -> bool:
    """Bind at construction/loading; return whether hooks are ready."""

    try:
        from vllm.models.mistral.mistral5.amd import model as ml5_model
    except ImportError:
        return False

    model_cls = getattr(ml5_model, "Mistral5Model", None)
    installed = model_cls is not None
    if model_cls is not None and not getattr(
        model_cls.__init__, "_strix_abliteration_init", False
    ):
        orig_init = model_cls.__init__

        def _init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            bind_model(self, spec)

        _init._strix_abliteration_init = True  # type: ignore[attr-defined]
        model_cls.__init__ = _init

    # finalize_model_weights walks children before parents.  Rebind here as
    # well as in __init__/load_weights so quantization or offload wrappers that
    # replace parameters after the weight load cannot leave CPU/meta directions
    # attached to a layer.  The hook is idempotent and preserves any stock hook.
    if model_cls is not None:
        orig_process = getattr(model_cls, "process_weights_after_loading", None)
        if not getattr(orig_process, "_strix_abliteration_process", False):

            def _process(self):
                result = orig_process(self) if orig_process is not None else None
                bind_model(self, spec)
                return result

            _process._strix_abliteration_process = True  # type: ignore[attr-defined]
            model_cls.process_weights_after_loading = _process

    for cls_name in ("Mistral5ForCausalLM", "Mistral5ForConditionalGeneration"):
        cls = getattr(ml5_model, cls_name, None)
        if cls is None:
            continue
        installed = True
        orig_load = cls.load_weights
        if getattr(orig_load, "_strix_abliteration_load", False):
            continue

        def _make_loader(orig_fn):
            def _load_weights(self, weights):
                loaded = orig_fn(self, weights)
                # Rebind after loading as well as construction: this covers
                # device placement and offload wrappers that replace parameters.
                bind_model(self, spec)
                return loaded

            _load_weights._strix_abliteration_load = True  # type: ignore[attr-defined]
            return _load_weights

        cls.load_weights = _make_loader(orig_load)

    return installed


def register() -> AbliterationSpec | None:
    """Resolve the overlay once and install load-time hooks when enabled."""

    global _SPEC
    if disabled("abliteration") or not os.environ.get(
        "STRIX_ABLITERATION_OVERLAY", ""
    ).strip():
        return None
    if _SPEC is not None:
        return _SPEC
    spec = get_spec()
    if spec is None:
        return None
    # Do not cache a spec when the model module or its classes are unavailable;
    # a later registration call can retry the load-time hook installation.
    if _install_hooks(spec) is False:
        return None
    _SPEC = spec
    return _SPEC
