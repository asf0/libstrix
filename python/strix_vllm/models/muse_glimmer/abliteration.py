# SPDX-License-Identifier: GPL-3.0-only
"""Load-time post-layer abliteration hooks for Muse-Glimmer.

The stock eager decoder returns ``(h_post, res_mid)``, where ``h_post`` is
already the complete post-layer residual state (it includes ``res_mid``).  The
wrapper below replaces only that first return value with its projection and
leaves the second value untouched.  The NPU loop has a different representation:
its ``h_post`` is only the post-FFN branch, so it explicitly forms
``res_mid + h_post`` before applying the same bound projection.

Directions are bound while the model is being constructed or loaded.  The
forward wrapper only reads the bound buffer and calls ``project_bound``; it
never resolves an overlay or performs host synchronization.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from strix_vllm import abliteration_runtime as _runtime
from strix_vllm import disabled

_installed = False
_UNSET = object()


def _make_layer_forward(orig_forward):
    """Wrap a decoder forward without changing its inactive-layer result."""

    def forward(self, positions, hidden_states, residual):
        output = orig_forward(self, positions, hidden_states, residual)
        if not _runtime.has_bound_projection(self):
            return output

        h_post, res_mid = output
        # Eager h_post already contains res_mid.  Project that complete tensor
        # directly; adding res_mid again would project a different state.
        return _runtime.project_bound(h_post, self), res_mid

    forward._strix_muse_abliteration = True  # type: ignore[attr-defined]
    return forward


def _find_layer_device(layer: torch.nn.Module) -> torch.device | None:
    """Find a real device through Muse's nested attention/MLP/norm modules.

    ``abliteration_runtime.bind_layer`` probes only direct parameters/buffers,
    while Muse decoder layers have no direct parameters.  Meta placeholders and
    our own direction buffer are not useful device hints; a later post-load
    binding pass will place the direction after vLLM finishes device placement.
    """

    for tensor in layer.parameters():
        if tensor.device.type != "meta":
            return tensor.device
    for name, tensor in layer.named_buffers():
        if name != "_strix_ablate_r" and tensor.device.type != "meta":
            return tensor.device
    return None


def _validate_hidden_size(model: Any, layer: Any, spec: Any, index: int) -> None:
    """Reject an overlay whose D does not match the model's hidden size."""

    hidden_size = getattr(getattr(model, "config", None), "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(getattr(layer, "config", None), "hidden_size", None)
    if hidden_size is not None and int(hidden_size) != spec.hidden_size:
        raise ValueError(
            f"MuseGlimmer abliteration layer {index}: direction width "
            f"{spec.hidden_size} does not match model hidden size {hidden_size}"
        )


def _bind_model(model: Any, spec: Any = _UNSET) -> None:
    """Bind active directions, or explicitly clear them with ``spec=None``.

    Omitting ``spec`` retains the normal validated runtime lookup.  In
    particular, lifecycle errors from that lookup are not hidden; callers that
    intentionally clear an old binding pass ``None`` explicitly.
    """

    if spec is _UNSET:
        spec = _runtime.get_spec()
        if spec is None:
            return
    active = {} if spec is None else spec.active_alphas
    device_specs: dict[torch.device, Any] = {}
    # make_layers keeps Muse's full ModuleList with global layer indices,
    # including PP-missing entries, so enumeration is the global index here.
    for index, layer in enumerate(model.layers):
        if index not in active:
            _runtime.bind_layer(layer, None, index)
            continue
        _validate_hidden_size(model, layer, spec, index)
        device = _find_layer_device(layer)
        if device is None or device.type == "meta":
            layer_spec = spec
        else:
            if device not in device_specs:
                device_specs[device] = spec.to(device)
            layer_spec = device_specs[device]
        _runtime.bind_layer(layer, layer_spec, index)


def _make_model_init(orig_init):
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _bind_model(self)

    __init__._strix_muse_abliteration_init = True  # type: ignore[attr-defined]
    return __init__


def _make_load_weights(orig_load):
    def load_weights(self, *args, **kwargs):
        loaded = orig_load(self, *args, **kwargs)
        # Usually model initialization has already bound the layers.  Rebind
        # after loading as well to cover models whose parameters are placed by
        # the weight loader rather than by a module .to() call.
        model = getattr(self, "model", None)
        if model is None:
            language_model = getattr(self, "language_model", None)
            model = getattr(language_model, "model", None)
        if model is not None and hasattr(model, "layers"):
            _bind_model(model)
        return loaded

    load_weights._strix_muse_abliteration_loader = True  # type: ignore[attr-defined]
    return load_weights


def _make_process_weights(orig_process):
    def process_weights_after_loading(self):
        result = orig_process(self) if orig_process is not None else None
        # finalize_model_weights calls this after quant methods have replaced
        # parameters and after device-loading contexts have finished.
        _bind_model(self)
        return result

    process_weights_after_loading._strix_muse_abliteration_process = True  # type: ignore[attr-defined]
    return process_weights_after_loading


def register() -> None:
    """Install Muse post-layer hooks when an abliteration overlay is active."""

    global _installed
    if _installed or disabled("abliteration"):
        return
    if not os.environ.get("STRIX_ABLITERATION_OVERLAY", "").strip():
        return

    # Resolve and validate at plugin registration, never in a forward pass.
    spec = _runtime.get_spec()
    if spec is None or not spec.active_alphas:
        return

    mg_mod = None
    for _mod in (
        "vllm.models.muse_glimmer.common.model",
        "vllm.model_executor.models.muse_glimmer",
    ):
        try:
            mg_mod = __import__(_mod, fromlist=["MuseGlimmerModel"])
            if hasattr(mg_mod, "MuseGlimmerModel"):
                break
        except ImportError:
            continue
    if mg_mod is None:
        return

    patched = False
    layer_cls = getattr(mg_mod, "MuseGlimmerDecoderLayer", None)
    if layer_cls is not None and not getattr(
        layer_cls.forward, "_strix_muse_abliteration", False
    ):
        layer_cls.forward = _make_layer_forward(layer_cls.forward)
        patched = True

    model_cls = getattr(mg_mod, "MuseGlimmerModel", None)
    if model_cls is not None:
        if not getattr(model_cls.__init__, "_strix_muse_abliteration_init", False):
            model_cls.__init__ = _make_model_init(model_cls.__init__)
            patched = True
        orig_process = getattr(model_cls, "process_weights_after_loading", None)
        if not getattr(orig_process, "_strix_muse_abliteration_process", False):
            model_cls.process_weights_after_loading = _make_process_weights(
                orig_process
            )
            patched = True

    # The conditional-generation architecture is registered as an alias of the
    # causal-LM class in the pinned fork.  Deduplicate by class identity while
    # still supporting a distinct class in other forks.
    seen: set[int] = set()
    for cls_name in (
        "MuseGlimmerForCausalLM",
        "MuseGlimmerForConditionalGeneration",
    ):
        cls = getattr(mg_mod, cls_name, None)
        if cls is None or id(cls) in seen:
            continue
        seen.add(id(cls))
        orig_load = getattr(cls, "load_weights", None)
        if orig_load is None or getattr(
            orig_load, "_strix_muse_abliteration_loader", False
        ):
            continue
        cls.load_weights = _make_load_weights(orig_load)
        patched = True

    if patched:
        _installed = True
