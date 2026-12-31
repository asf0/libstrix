# SPDX-License-Identifier: GPL-3.0-only
"""Post-layer v1 abliteration hooks for Qwen4Exp.

The fork delays each decoder layer's final Hyper-Connection combine until the
next layer, an auxiliary/deepstack tap, a pipeline return, or the final mixer.
An active overlay therefore materializes that combine at the end of the layer,
projects every D-sized branch, and returns a cleared pending state.  The next
layer then uses its ordinary ``mix`` path instead of fusing another combine.

Registration and binding happen at load time.  Forward paths only read the
bound buffer/scalars (plus an immutable active-index set used to reject an
unbound active layer); they do not resolve the overlay or perform host
synchronization.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from strix_vllm import disabled
from strix_vllm.abliteration_runtime import (
    bind_layer,
    get_spec,
    has_bound_attn_projection,
    has_bound_projection,
    project_bound,
    project_bound_attn,
)

_CLEARED = "_strix_qwen4_abliteration_cleared"
_LAYER_HOOK = "_strix_qwen4_abliteration_layer"
_MODEL_INIT_HOOK = "_strix_qwen4_abliteration_model_init"
_PROCESS_HOOK = "_strix_qwen4_abliteration_process"
_LOAD_HOOK = "_strix_qwen4_abliteration_load"
_MONO_HOOK = "_strix_qwen4_abliteration_mono"
_BUILD_MONO_HOOK = "_strix_qwen4_abliteration_build_mono"
_MTP_CALL_HOOK = "_strix_qwen4_abliteration_mtp_call"
_FINAL_MIXER_HOOK = "_strix_qwen4_abliteration_final_mixer"
_COMBINE_HOOK = "_strix_qwen4_abliteration_combine"
_COMBINE_ORIG = "_strix_qwen4_abliteration_original_combine"
_CAM_HOOK = "_strix_qwen4_abliteration_cam"
_CAM_ORIG = "_strix_qwen4_abliteration_original_cam"
_CLEARED_OWNER = "_strix_qwen4_abliteration_cleared_owner"
_CLEARED_PREVIOUS = "_strix_qwen4_abliteration_cleared_previous"
_BOUND_OWNER = "_strix_qwen4_abliteration_bound"
_DIRECTION_BUF = "_strix_ablate_r"
_ALPHAS_BUF = "_strix_ablate_alphas"
_ALPHA_ATTR = "_strix_ablate_alpha"
_ATTN_DIRECTION_BUF = "_strix_ablate_attn_r"
_ATTN_ALPHAS_BUF = "_strix_ablate_attn_alphas"
_ATTN_ALPHA_ATTR = "_strix_ablate_attn_alpha"
_OWNED_BUFFERS = frozenset(
    (_DIRECTION_BUF, _ALPHAS_BUF, _ATTN_DIRECTION_BUF, _ATTN_ALPHAS_BUF)
)
_CLEARED_UNSET = object()

_registered = False
_active = False
_active_indices: frozenset[int] = frozenset()
_active_attn_indices: frozenset[int] = frozenset()
_mtp_registered = False
_registration_spec: Any = None
_DEVICE_SPECS: dict[tuple[int, torch.device], tuple[Any, Any]] = {}
_UNSET = object()


def _raise_if_unbound_active(layer) -> None:
    """Refuse to silently skip an active layer whose binding was not installed."""

    raw_index = getattr(layer, "layer_idx", None)
    index = -1 if raw_index is None else int(raw_index)
    if index in _active_indices:
        raise RuntimeError(
            f"Qwen4 abliteration layer {index} is active but has no bound "
            "projection; reload the model after installing the overlay hooks"
        )


def project_post_layer(layer, hidden_states, block_output, injection):
    """Materialize and project one decoder layer's complete residual state.

    ``Qwen4ExpDecoderLayer`` returns ``(hidden, mlp_out, injection)`` with the
    last combine still pending.  Calling this helper once for that result
    returns ``(projected, None, None)``.  An already cleared result is treated
    as the complete state, which also makes the helper useful at an explicit
    boundary in the manual NPU loops.

    The optional fourth result used by ``hc_mix`` is deliberately not accepted
    here: the decoder wrapper preserves that attention-input tap verbatim.
    """

    if not has_bound_projection(layer):
        _raise_if_unbound_active(layer)
        return hidden_states, block_output, injection
    if (block_output is None) != (injection is None):
        raise ValueError("Qwen4 HC block output and injection must be paired")
    if block_output is None:
        combined = hidden_states
    else:
        combined = layer.mlp_hyper_connection.combine(
            hidden_states, block_output, injection
        )
    projected = project_bound(combined, layer)
    # The deepstack guard is installed by _bind_one at load time.  Do not mutate
    # the HC module here: this helper also runs while tracing/capturing graphs.
    return projected, None, None


def combine_pending(layer, hidden_states, block_output, injection):
    """Combine pending state, or return an already materialized state.

    Deepstack in the fork calls ``combine`` unconditionally after it has
    materialized the state.  Once an active layer has projected and cleared its
    pending tuple, that call is an identity.  Keeping this small helper in the
    manual NPU loops avoids relying on that fork detail there.
    """

    if (block_output is None) != (injection is None):
        raise ValueError("Qwen4 HC block output and injection must be paired")
    if block_output is None:
        return hidden_states
    return layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)


def _layer_device(layer) -> torch.device | None:
    """Find a real device without assuming the decoder has direct parameters."""

    hc = getattr(layer, "mlp_hyper_connection", None)
    norm = getattr(hc, "hc_norm", None)
    weight = getattr(norm, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.device.type != "meta":
        return weight.device
    for parameter in layer.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    for name, buffer in layer.named_buffers():
        # Our previous direction/alpha buffers are not evidence of the layer's
        # current device: they can be on CPU while a subsequent load places the
        # layer on a GPU.
        if name not in _OWNED_BUFFERS and buffer.device.type != "meta":
            return buffer.device
    return None


def _wrap_combine_and_mix(orig_cam, hc, layer):
    def wrapped(hidden_states, block_output, injection):
        if not has_bound_attn_projection(layer):
            return orig_cam(hidden_states, block_output, injection)
        if block_output is None and injection is None:
            combined = hidden_states
        else:
            if (block_output is None) != (injection is None):
                raise ValueError("Qwen4 HC block output and injection must be paired")
            combined = hc.combine(hidden_states, block_output, injection)
        projected = project_bound_attn(combined, layer)
        return hc.mix(projected)

    wrapped._strix_qwen4_abliteration_cam = True
    wrapped._strix_qwen4_abliteration_original_cam = orig_cam
    return wrapped


def _mark_attn_hook(layer) -> None:
    """Wrap ``mlp_hyper_connection.combine_and_mix`` to project post-attention state."""

    hc = getattr(layer, "mlp_hyper_connection", None)
    if hc is None:
        return
    if getattr(hc.combine_and_mix, _CAM_HOOK, False):
        return
    hc.combine_and_mix = _wrap_combine_and_mix(hc.combine_and_mix, hc, layer)


def _mark_cleared(layer) -> None:
    """Let the fork's unconditional deepstack combine see a cleared tuple."""

    hc = getattr(layer, "mlp_hyper_connection", None)
    if hc is None:
        return
    if not getattr(hc, _CLEARED_OWNER, False):
        # Preserve any pre-existing user marker when the overlay is cleared.
        setattr(hc, _CLEARED_PREVIOUS, getattr(hc, _CLEARED, _CLEARED_UNSET))
        setattr(hc, _CLEARED_OWNER, True)
    setattr(hc, _CLEARED, True)
    if getattr(hc.combine, _COMBINE_HOOK, False):
        return
    # This wrapper is installed only on active layers, at binding time.  The
    # original is a bound method, so the wrapper takes no explicit ``self``.
    hc.combine = _wrap_combine(hc.combine, hc)


def _clear_qwen4_layer(layer) -> None:
    """Clear only Qwen4's deepstack/post-attn hooks and binding ownership markers."""

    hc = getattr(layer, "mlp_hyper_connection", None)
    if hc is not None:
        combine = getattr(hc, "combine", None)
        owns_combine = getattr(combine, _COMBINE_HOOK, False)
        if owns_combine:
            original = getattr(combine, _COMBINE_ORIG, None)
            if original is not None and hc.combine is combine:
                hc.combine = original
        cam = getattr(hc, "combine_and_mix", None)
        if getattr(cam, _CAM_HOOK, False):
            original_cam = getattr(cam, _CAM_ORIG, None)
            if original_cam is not None and hc.combine_and_mix is cam:
                hc.combine_and_mix = original_cam
        if owns_combine or getattr(hc, _CLEARED_OWNER, False):
            previous = getattr(hc, _CLEARED_PREVIOUS, _CLEARED_UNSET)
            if previous is _CLEARED_UNSET:
                hc.__dict__.pop(_CLEARED, None)
            else:
                setattr(hc, _CLEARED, previous)
            hc.__dict__.pop(_CLEARED_PREVIOUS, None)
            hc.__dict__.pop(_CLEARED_OWNER, None)
    layer.__dict__.pop(_BOUND_OWNER, None)


def _clear_one(layer, index: int) -> None:
    """Clear shared and Qwen4-owned state for one real indexed layer."""

    bind_layer(layer, None, index)
    _clear_qwen4_layer(layer)


def _is_placeholder(layer) -> bool:
    """Whether ``layer`` is a PP placeholder rather than a decoder layer."""

    if type(layer).__name__ in {"PPMissingLayer", "StageMissingLayer"}:
        return True
    return (
        isinstance(layer, torch.nn.Identity)
        and getattr(layer, "layer_idx", None) is None
        and getattr(layer, "mlp_hyper_connection", None) is None
    )


def _validate_branch_width(layer, spec, index: int) -> None:
    """Reject an overlay whose D does not match the layer's HC branch width."""

    hc = layer.mlp_hyper_connection
    hidden_size = getattr(hc, "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(getattr(hc, "config", None), "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(getattr(layer, "config", None), "hidden_size", None)
    if hidden_size is not None and int(hidden_size) != spec.hidden_size:
        raise ValueError(
            f"Qwen4 abliteration layer {index}: direction width "
            f"{spec.hidden_size} does not match HC hidden size {hidden_size}"
        )
    if index in spec.directions:
        direction = spec.directions[index]
        if int(direction.shape[-1]) != spec.hidden_size:
            raise ValueError(
                f"Qwen4 abliteration layer {index}: direction width "
                f"{int(direction.shape[-1])}, expected {spec.hidden_size}"
            )
    if spec.attn_directions and index in spec.attn_directions:
        attn_dir = spec.attn_directions[index]
        if int(attn_dir.shape[-1]) != spec.hidden_size:
            raise ValueError(
                f"Qwen4 abliteration layer {index}: post-attn direction width "
                f"{int(attn_dir.shape[-1])}, expected {spec.hidden_size}"
            )


def _ensure_buffer_device(
    layer, device: torch.device, buf_name: str, alpha_attr: str | None = None
) -> None:
    buf = getattr(layer, buf_name, None)
    if isinstance(buf, torch.Tensor) and buf.device != device:
        moved = buf.to(device=device).contiguous()
        layer._buffers[buf_name] = moved
        if alpha_attr is not None:
            setattr(layer, alpha_attr, moved)


def _bind_one(
    layer,
    index: int,
    spec,
    device_specs: dict[tuple[int, torch.device], tuple[Any, Any]],
) -> bool:
    """Bind one real layer, returning whether an active projection was bound."""

    if _is_placeholder(layer):
        return False
    has_post = index in spec.active_alphas
    has_attn = index in spec.active_attn_alphas
    if not has_post and not has_attn:
        _clear_one(layer, index)
        return False
    hc = getattr(layer, "mlp_hyper_connection", None)
    if hc is None or not callable(getattr(hc, "combine", None)):
        raise RuntimeError(
            f"Qwen4 abliteration layer {index} is active but has no usable "
            "mlp_hyper_connection.combine"
        )
    if has_attn and (
        not callable(getattr(hc, "combine_and_mix", None))
        or not callable(getattr(hc, "mix", None))
    ):
        raise RuntimeError(
            f"Qwen4 abliteration layer {index} has active post_attn projection "
            "but mlp_hyper_connection lacks combine_and_mix/mix"
        )
    _validate_branch_width(layer, spec, index)
    device = _layer_device(layer)
    if device is None:
        layer_spec = spec
    else:
        key = (id(spec), device)
        cached = device_specs.get(key)
        if cached is not None and cached[0] is spec:
            layer_spec = cached[1]
        else:
            all_on_dev = all(t.device == device for t in spec.directions.values())
            if spec.attn_directions:
                all_on_dev = all_on_dev and all(
                    t.device == device for t in spec.attn_directions.values()
                )
            layer_spec = spec if all_on_dev else spec.to(device)
            # Retain the spec in the cache value so an id cannot be reused for a
            # different overlay while this entry is live.
            device_specs[key] = (spec, layer_spec)
    _clear_qwen4_layer(layer)
    bind_layer(layer, layer_spec, index)
    # bind_layer probes only direct parameters/buffers.  On a rebind its probe
    # can see our old CPU direction and move the new direction back to CPU even
    # though bind_model found the real layer device above.  Correct that at load
    # time; forward never moves tensors.
    if device is not None:
        _ensure_buffer_device(layer, device, _DIRECTION_BUF)
        _ensure_buffer_device(layer, device, _ALPHAS_BUF, _ALPHA_ATTR)
        _ensure_buffer_device(layer, device, _ATTN_DIRECTION_BUF)
        _ensure_buffer_device(layer, device, _ATTN_ALPHAS_BUF, _ATTN_ALPHA_ATTR)
    if has_post:
        _mark_cleared(layer)
    if has_attn:
        _mark_attn_hook(layer)
    setattr(layer, _BOUND_OWNER, True)
    return True


def _has_layer_stack(model) -> bool:
    layers = getattr(model, "layers", None)
    return layers is not None and not isinstance(layers, torch.nn.ModuleDict)


def _find_layer_owner(root):
    """Find a model/predictor owning a decoder stack on any Qwen4 wrapper."""

    queue = [root]
    seen: set[int] = set()
    while queue:
        current = queue.pop(0)
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if _has_layer_stack(current):
            return current
        for attr in ("language_model", "model"):
            child = getattr(current, attr, None)
            if child is not None and child is not current:
                queue.append(child)
    return None


def _indexed_layers(model) -> list[tuple[int, Any]]:
    """Return ``(global_index, layer)`` for full PP lists and local stacks."""

    layers = model.layers
    if isinstance(layers, torch.nn.ModuleDict):
        return []
    start = getattr(model, "start_layer", None)
    if start is None:
        # MTP predictors have a local list whose layer_idx values are global.
        start = getattr(model, "mtp_start_layer_idx", 0)
    start = int(start)
    end = getattr(model, "end_layer", None)
    if end is None:
        end = start + len(layers) if start else len(layers)
    end = int(end)

    # make_layers keeps a full global-indexed list with PPMissingLayer entries.
    # A local stack on a nonzero PP rank has exactly the local range length.
    local_stack = start > 0 and len(layers) == end - start
    if local_stack:
        return [(start + i, layer) for i, layer in enumerate(layers)]
    stop = min(max(end, start), len(layers))
    return [(i, layers[i]) for i in range(start, stop)]


def _clear_model(model) -> int:
    """Clear owned projections on every real layer in an existing model."""

    if not _has_layer_stack(model):
        raw_index = getattr(model, "layer_idx", None)
        index = -1 if raw_index is None else int(raw_index)
        if index < 0 or _is_placeholder(model):
            return 0
        _clear_one(model, index)
        return 0

    owner = _find_layer_owner(model)
    if owner is None:
        return 0
    for global_index, layer in _indexed_layers(owner):
        if _is_placeholder(layer):
            continue
        raw_index = getattr(layer, "layer_idx", None)
        index = global_index if raw_index is None else int(raw_index)
        _clear_one(layer, index)
    owner.__dict__.pop(_BOUND_OWNER, None)
    if model is not owner:
        model.__dict__.pop(_BOUND_OWNER, None)
    return 0


def bind_model(model, spec=_UNSET) -> int:
    """Bind or explicitly clear directions on existing indexed layers.

    Omitting ``spec`` performs the normal runtime lookup and deliberately does
    not hide lifecycle errors.  Passing ``None`` explicitly clears every real
    layer, including layers that were active before a rebind.  PP placeholders
    are left untouched; full PP lists, local stacks, and MTP predictors retain
    their global-index mapping.  Returns the number of active layers bound.
    """

    global _active, _active_indices, _active_attn_indices, _registration_spec
    explicit = spec is not _UNSET
    if spec is _UNSET:
        spec = get_spec()
    if explicit:
        _registration_spec = spec
        _active_indices = frozenset() if spec is None else frozenset(spec.active_alphas)
        _active_attn_indices = (
            frozenset() if spec is None else frozenset(spec.active_attn_alphas)
        )
        _active = spec is not None and bool(
            spec.active_alphas or spec.active_attn_alphas
        )
    if spec is None:
        return _clear_model(model)
    if not (1 <= getattr(spec, "direction_count", 1) <= 4) or not (1 <= getattr(spec, "k", 1) <= 4):
        raise ValueError("Qwen4 abliteration supports K in 1..4")
    if not _has_layer_stack(model):
        raw_index = getattr(model, "layer_idx", None)
        index = -1 if raw_index is None else int(raw_index)
        if index < 0:
            return 0
        return int(_bind_one(model, index, spec, _DEVICE_SPECS))

    owner = _find_layer_owner(model)
    if owner is None:
        return 0
    bound = 0
    for global_index, layer in _indexed_layers(owner):
        if _is_placeholder(layer):
            continue
        raw_index = getattr(layer, "layer_idx", None)
        index = global_index if raw_index is None else int(raw_index)
        if _bind_one(layer, index, spec, _DEVICE_SPECS):
            bound += 1
    if bound:
        setattr(owner, _BOUND_OWNER, True)
    else:
        owner.__dict__.pop(_BOUND_OWNER, None)
    if model is not owner:
        model.__dict__.pop(_BOUND_OWNER, None)
    return bound


def _bind_loaded_model(model) -> int:
    """Bind from the registration snapshot, never by resolving overlay I/O."""

    if _registration_spec is None and not _registered:
        # A wrapper installed manually without register() has no snapshot yet.
        # Registered hooks always have one and never take this fallback.
        return bind_model(model)
    return bind_model(model, _registration_spec)


def _wrap_layer_forward(orig):
    def wrapped(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        if not has_bound_projection(self):
            _raise_if_unbound_active(self)
            return out
        if not isinstance(out, (tuple, list)) or len(out) not in (3, 4):
            raise RuntimeError(
                "Qwen4 abliteration expected a 3/4-element decoder output, "
                f"got {type(out).__name__}"
            )
        if len(out) == 4:
            hidden, block_output, injection, aux = out
            hidden, block_output, injection = project_post_layer(
                self, hidden, block_output, injection
            )
            # ``aux`` is the pre-attention hc_mix input, not post-layer state.
            return hidden, block_output, injection, aux
        hidden, block_output, injection = out
        hidden, block_output, injection = project_post_layer(
            self, hidden, block_output, injection
        )
        return hidden, block_output, injection

    wrapped._strix_qwen4_abliteration_layer = True
    return wrapped


def _wrap_final_mixer(mixer) -> None:
    """Make a cleared pending tuple use the final mixer's ordinary mix path.

    The target model already checks for ``None`` before its final combine.  The
    MTP predictor in the pinned fork does not, so its stock fallback needs the
    same guard at the final mixer itself.
    """

    if mixer is None or getattr(mixer.combine_and_mix, _FINAL_MIXER_HOOK, False):
        return
    orig_combine = mixer.combine_and_mix
    orig_mix = mixer.mix

    def wrapped(hidden_states, block_output, injection):
        if block_output is None and injection is None:
            return orig_mix(hidden_states)
        if (block_output is None) != (injection is None):
            raise ValueError("Qwen4 HC block output and injection must be paired")
        return orig_combine(hidden_states, block_output, injection)

    wrapped._strix_qwen4_abliteration_final_mixer = True
    mixer.combine_and_mix = wrapped


def _prepare_model(model) -> int:
    bound = _bind_loaded_model(model)
    _wrap_final_mixer(getattr(model, "hyper_connection_mixer", None))
    return bound


def _wrap_model_init(orig):
    def wrapped(self, *args, **kwargs):
        result = orig(self, *args, **kwargs)
        _prepare_model(self)
        return result

    wrapped._strix_qwen4_abliteration_model_init = True
    return wrapped


def _wrap_process_weights(orig):
    def wrapped(self):
        # MonoDecode.build() runs inside the fork's post-load hook.  Once an
        # overlay is active, mono_forward always falls back to stock, so do not
        # build (or require support for) an unused specialized launch plan.
        if (
            _active
            and getattr(self, "mono", None) is not None
            and hasattr(self, "mono_forward")
        ):
            self.mono = None
        result = orig(self) if orig is not None else None
        _prepare_model(self)
        return result

    wrapped._strix_qwen4_abliteration_process = True
    return wrapped


def _bind_root(root) -> bool:
    owner = _find_layer_owner(root)
    if owner is None:
        return False
    _prepare_model(owner)
    return True


def _wrap_load_weights(orig):
    def wrapped(self, weights, *args, **kwargs):
        result = orig(self, weights, *args, **kwargs)
        # Cover manual load_weights calls as well as finalize_model_weights.
        # Rebinding here also handles loaders that replace parameters after the
        # decoder layer's construction hook ran.
        if not _bind_root(self):
            raise RuntimeError("Qwen4 abliteration could not find the decoder stack")
        return result

    wrapped._strix_qwen4_abliteration_load = True
    return wrapped


def _wrap_build_specialized_decode(orig):
    def wrapped(model, vllm_config):
        # The stock decoder path carries the bound projection.  Do not even
        # construct a specialized plan when an overlay is registered: some
        # monokernel configurations are unsupported and must not prevent the
        # safe stock fallback.
        if _registration_spec is not None:
            return None
        return orig(model, vllm_config)

    wrapped._strix_qwen4_abliteration_build_mono = True
    return wrapped


def _wrap_mono_forward(orig):
    def wrapped(self, *args, **kwargs):
        # Packed mono launches bypass the decoder forward and cannot carry the
        # native projection.  Falling back is correct for either split or full
        # mono plans; ordinary NPU prefill is not disabled by this hook.
        if _active:
            return None
        return orig(self, *args, **kwargs)

    wrapped._strix_qwen4_abliteration_mono = True
    return wrapped


def _wrap_mtp_call(orig):
    def wrapped(self, *args, **kwargs):
        # MonoDraft also bypasses decoder forwards.  Call the ordinary MTP
        # forward directly when an overlay is active; its decoder layers then
        # use the same bound post-layer projection as the target model.
        if _active:
            return self.forward(*args, **kwargs)
        return orig(self, *args, **kwargs)

    wrapped._strix_qwen4_abliteration_mtp_call = True
    return wrapped


def _wrap_combine(orig, hc=None):
    def wrapped(hidden_states, block_output, injection):
        # The eager model's deepstack path calls combine even after the active
        # layer returned a cleared, already projected state.  This wrapper is
        # installed only on layers marked by bind_model; all other HC modules
        # retain the fork's behavior.
        if (
            block_output is None
            and injection is None
            and (hc is None or getattr(hc, _CLEARED, False))
        ):
            return hidden_states
        if (block_output is None) != (injection is None):
            raise ValueError("Qwen4 HC block output and injection must be paired")
        return orig(hidden_states, block_output, injection)

    wrapped._strix_qwen4_abliteration_combine = True
    wrapped._strix_qwen4_abliteration_original_combine = orig
    return wrapped


def _install_model_hooks(model_cls) -> None:
    """Install construction/post-load binding on a Qwen4 model or predictor."""

    init = getattr(model_cls, "__init__", None)
    if init is not None and not getattr(init, _MODEL_INIT_HOOK, False):
        model_cls.__init__ = _wrap_model_init(init)
    process = getattr(model_cls, "process_weights_after_loading", None)
    if not getattr(process, _PROCESS_HOOK, False):
        model_cls.process_weights_after_loading = _wrap_process_weights(process)


def _install_mtp_hooks() -> bool:
    """Install MTP binding and specialized-decode fallback when available."""

    global _mtp_registered
    if _mtp_registered:
        return True
    try:
        from vllm.models.qwen4_exp.amd import mtp as qmp
    except ImportError:
        return False

    predictor = getattr(qmp, "Qwen4ExpMultiTokenPredictor", None)
    if predictor is not None:
        _install_model_hooks(predictor)
    mtp_cls = getattr(qmp, "Qwen4ExpMTP", None)
    if mtp_cls is not None:
        load = getattr(mtp_cls, "load_weights", None)
        if load is not None and not getattr(load, _LOAD_HOOK, False):
            mtp_cls.load_weights = _wrap_load_weights(load)
        call = mtp_cls.__call__
        if not getattr(call, _MTP_CALL_HOOK, False):
            mtp_cls.__call__ = _wrap_mtp_call(call)
    _mtp_registered = mtp_cls is not None
    return _mtp_registered


def register() -> None:
    """Install Qwen4 post-layer hooks when an active overlay is requested."""

    global _registered, _active, _active_indices, _active_attn_indices, _registration_spec
    if _registered or disabled("abliteration"):
        return
    if not os.environ.get("STRIX_ABLITERATION_OVERLAY", "").strip():
        return
    # Resolve and validate once, at registration, never in a forward pass.
    spec = get_spec()
    if spec is None or not (spec.active_alphas or spec.active_attn_alphas):
        return
    _registration_spec = spec
    try:
        from vllm.models.qwen4_exp.amd import model as qm
    except ImportError as exc:
        raise RuntimeError(
            "Qwen4 abliteration requires the pinned AMD Qwen4Exp model; "
            "disable STRIX_ABLITERATION_OVERLAY on unsupported platforms"
        ) from exc
    try:
        from vllm.platforms import current_platform
    except ImportError:
        current_platform = None
    layer_cls = getattr(qm, "Qwen4ExpDecoderLayer", None)
    if layer_cls is None:
        raise RuntimeError("Qwen4ExpDecoderLayer is missing from the pinned fork")
    pinned_amd = getattr(layer_cls, "__module__", "").startswith(
        "vllm.models.qwen4_exp.amd."
    )
    if current_platform is not None and not current_platform.is_rocm() and pinned_amd:
        raise RuntimeError(
            "Qwen4 abliteration requires an AMD platform; "
            "disable STRIX_ABLITERATION_OVERLAY on this platform"
        )
    if pinned_amd and not _install_mtp_hooks():
        raise RuntimeError(
            "Qwen4 abliteration could not install the MTP "
            "specialized-decode fallback; disable the overlay"
        )
    if not getattr(layer_cls.forward, _LAYER_HOOK, False):
        layer_cls.forward = _wrap_layer_forward(layer_cls.forward)

    model_cls = getattr(qm, "Qwen4ExpModel", None)
    if model_cls is None:
        raise RuntimeError("Qwen4ExpModel is missing from the pinned fork")
    build_mono = getattr(qm, "build_specialized_decode", None)
    if build_mono is not None and not getattr(build_mono, _BUILD_MONO_HOOK, False):
        qm.build_specialized_decode = _wrap_build_specialized_decode(build_mono)
    _install_model_hooks(model_cls)
    mono = getattr(model_cls, "mono_forward", None)
    if mono is not None and not getattr(mono, _MONO_HOOK, False):
        model_cls.mono_forward = _wrap_mono_forward(mono)

    # The MoE architecture names are registry aliases of these classes in the
    # pinned fork.  Wrap each distinct class so other forks with real aliases
    # are covered too, without wrapping the same class twice.
    seen: set[int] = set()
    for name in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration"):
        cls = getattr(qm, name, None)
        if cls is None or id(cls) in seen:
            continue
        seen.add(id(cls))
        load = getattr(cls, "load_weights", None)
        if load is not None and not getattr(load, _LOAD_HOOK, False):
            cls.load_weights = _wrap_load_weights(load)

    # Test doubles and other forks may not provide the AMD MTP module.  The
    # real pinned AMD fork was required to install it above.
    if not pinned_amd:
        _install_mtp_hooks()
    _active_indices = frozenset(spec.active_alphas)
    _active_attn_indices = frozenset(spec.active_attn_alphas)
    _active = True
    _registered = True
