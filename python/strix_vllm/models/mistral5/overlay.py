# SPDX-License-Identifier: GPL-3.0-only
"""Load-time dense weight & MTP drafter overlay support for Mistral 5 / NemoChonk.

Environment variables:
  STRIX_MISTRAL5_OVERLAY=/path/to/dense_overlay.safetensors
      Layers compact quantized dense/shared weights (`lut16g32`, `w4g32`,
      `w8g32`) and optional polished RMSNorm weights over stock
      `mistralai/NemoChonk-Nano-95B-A7B-Preview` at model load time without
      duplicating the untouched ~50 GB of native MXFP4 routed experts.
  STRIX_MISTRAL5_MTP_OVERLAY=/path/to/mtp_d5.safetensors
      Substitutes distilled MTP tensors (up to 18 tensors incl. FP32
      `router_biases`) into `Mistral5MTP.load_weights`.
  STRIX_MISTRAL5_MTP_NORM_SCALE=1.0
      Optional scalar multiplier applied to `mtp_norm.weight` at load time.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
import functools
from pathlib import Path

import torch
from safetensors import safe_open

from strix_vllm import disabled
from strix_vllm.overlay_io import resolve_baked_overlay, resolve_overlay_path


def _log(msg: str) -> None:
    try:
        from vllm.logger import init_logger

        init_logger("vllm.strix_vllm.models.mistral5.overlay").info(
            "libstrix: %s", msg
        )
    except Exception:
        pass


def _num_cus(device: torch.device) -> int:
    return int(torch.cuda.get_device_properties(device).multi_processor_count)


def _make_linear_methods():
    from vllm.model_executor.layers.linear import LinearMethodBase

    def _maybe_h128(layer: torch.nn.Module, x_2d: torch.Tensor) -> torch.Tensor:
        if getattr(layer, "_strix_hadamard128", False):
            if not torch.compiler.is_compiling() and (x_2d.data_ptr() & 7) != 0:
                x_2d = x_2d.clone()
            x_h = torch.empty_like(x_2d)
            torch.ops.strix.hadamard128(x_2d, x_h)
            return x_h
        return x_2d

    class _StrixLut16LinearMethod(LinearMethodBase):
        """LUT16-G32 W4A16 linear routed to torch.ops.strix.linear_lut16."""

        def create_weights(self, *args, **kwargs) -> None:
            return None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            return None

        def _apply_impl(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None,
            prerotated: bool,
        ) -> torch.Tensor:
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1])
            if x_2d.dtype != torch.bfloat16:
                x_2d = x_2d.to(torch.bfloat16)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            if not prerotated:
                x_2d = _maybe_h128(layer, x_2d)
            out = torch.ops.strix.linear_lut16(
                x_2d, layer.weight, layer.weight_scale, bias
            )
            return out.reshape(*orig_shape[:-1], layer.weight.size(0))

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self._apply_impl(layer, x, bias, False)

        def apply_prerotated(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self._apply_impl(layer, x, bias, True)

    class _StrixW4G32LinearMethod(LinearMethodBase):
        """Symmetric W4A16 group-32 linear routed to torch.ops.strix.linear_w4a16."""

        def __init__(self, group_size: int = 32) -> None:
            self.group_size = group_size

        def create_weights(self, *args, **kwargs) -> None:
            return None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            return None

        def _apply_impl(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None,
            prerotated: bool,
        ) -> torch.Tensor:
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1])
            if x_2d.dtype != torch.bfloat16:
                x_2d = x_2d.to(torch.bfloat16)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            if not prerotated:
                x_2d = _maybe_h128(layer, x_2d)
            out = torch.ops.strix.linear_w4a16(
                x_2d,
                layer.weight,
                layer.weight_scale,
                bias,
                _num_cus(x_2d.device),
                self.group_size,
            )
            return out.reshape(*orig_shape[:-1], layer.weight.size(0))

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self._apply_impl(layer, x, bias, False)

        def apply_prerotated(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self._apply_impl(layer, x, bias, True)

    class _StrixW8G32LinearMethod(LinearMethodBase):
        """Symmetric W8A16 group-32/128/per-channel linear via linear_w8a16."""

        def __init__(self, group_size: int = 32) -> None:
            self.group_size = group_size

        def create_weights(self, *args, **kwargs) -> None:
            return None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            return None

        def _apply_impl(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None,
            prerotated: bool,
        ) -> torch.Tensor:
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1])
            if x_2d.dtype != torch.bfloat16:
                x_2d = x_2d.to(torch.bfloat16)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            if not prerotated:
                x_2d = _maybe_h128(layer, x_2d)
            out = torch.ops.strix.linear_w8a16(
                x_2d,
                layer.weight,
                layer.weight_scale,
                bias,
                _num_cus(x_2d.device),
                self.group_size,
            )
            return out.reshape(*orig_shape[:-1], layer.weight.size(0))

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self._apply_impl(layer, x, bias, False)

        def apply_prerotated(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self._apply_impl(layer, x, bias, True)

    class _StrixW5LinearMethod(LinearMethodBase):
        """W5A16 group-32 linear routed to torch.ops.strix.linear_w5."""

        def create_weights(self, *args, **kwargs) -> None:
            return None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            return None

        def _apply_impl(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None,
            prerotated: bool,
        ) -> torch.Tensor:
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1])
            if x_2d.dtype != torch.bfloat16:
                x_2d = x_2d.to(torch.bfloat16)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            if not prerotated:
                x_2d = _maybe_h128(layer, x_2d)
            out = torch.ops.strix.linear_w5(
                x_2d, layer.weight, layer.weight_scale, bias
            )
            return out.reshape(*orig_shape[:-1], layer.weight.size(0))

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self._apply_impl(layer, x, bias, False)

        def apply_prerotated(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self._apply_impl(layer, x, bias, True)

    return (
        _StrixLut16LinearMethod,
        _StrixW4G32LinearMethod,
        _StrixW8G32LinearMethod,
        _StrixW5LinearMethod,
    )


def _resolve_module_with_path(
    root: torch.nn.Module, path: str
) -> tuple[torch.nn.Module, str] | None:
    """Resolve `model.layers.0.mlp.w1` under either CausalLM or ConditionalGen."""
    candidates: list[tuple[torch.nn.Module, str]] = [(root, "")]
    lm = getattr(root, "language_model", None)
    if isinstance(lm, torch.nn.Module):
        candidates.append((lm, "language_model."))
    for base, base_prefix in candidates:
        mod: object = base
        ok = True
        for part in path.split("."):
            mod = getattr(mod, part, None)
            if mod is None:
                ok = False
                break
        if ok and isinstance(mod, torch.nn.Module):
            return mod, f"{base_prefix}{path}"
    return None


def _resolve_module(root: torch.nn.Module, path: str) -> torch.nn.Module | None:
    resolved = _resolve_module_with_path(root, path)
    return resolved[0] if resolved is not None else None


def _module_device(mod: torch.nn.Module) -> torch.device:
    for p in mod.parameters(recurse=False):
        return p.device
    for b in mod.buffers(recurse=False):
        return b.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _set_non_grad_param(mod: torch.nn.Module, name: str, tensor: torch.Tensor) -> None:
    if name in mod._parameters:
        del mod._parameters[name]
    if name in mod._buffers:
        del mod._buffers[name]
    mod.register_parameter(name, torch.nn.Parameter(tensor, requires_grad=False))


def _drop_attr(mod: torch.nn.Module, name: str) -> None:
    if name in mod._parameters:
        del mod._parameters[name]
    elif name in mod._buffers:
        del mod._buffers[name]
    elif hasattr(mod, name):
        delattr(mod, name)


def _unpack_u4_nibbles_to_i32(w_u8: torch.Tensor) -> torch.Tensor:
    """uint8 [N, K/2] (low=even, high=odd, values 0..15) -> int32 [N, K]."""
    n, k2 = w_u8.shape
    out = torch.empty((n, k2 * 2), dtype=torch.int32, device=w_u8.device)
    out[:, 0::2] = (w_u8 & 0x0F).to(torch.int32)
    out[:, 1::2] = ((w_u8 >> 4) & 0x0F).to(torch.int32)
    return out


def _mark_module_loaded(
    mod: torch.nn.Module,
    full_path: str,
    loaded_weights: set[str] | None,
) -> None:
    """Record overlaid parameters and clear stacked-shard tracking for DefaultModelLoader."""
    pop_missing = getattr(mod, "pop_missing_shards", None)
    if callable(pop_missing):
        pop_missing()
    if loaded_weights is None:
        return
    for pname, _ in mod.named_parameters(recurse=False):
        loaded_weights.add(f"{full_path}.{pname}")


def apply_dense_overlay(
    root: torch.nn.Module,
    overlay_path: str | Path,
    *,
    method_factory=_make_linear_methods,
    loaded_weights: set[str] | None = None,
) -> dict[str, int]:
    """Apply a strix_m5_overlay_v1 dense overlay safetensors onto `root`."""
    path = resolve_overlay_path(overlay_path, env_name="STRIX_MISTRAL5_OVERLAY")

    methods = method_factory()
    if len(methods) == 3:
        Lut16Method, W4G32Method, W8G32Method = methods
        W5Method = None
    else:
        Lut16Method, W4G32Method, W8G32Method, W5Method = methods
    counts: dict[str, int] = {"lut16g32": 0, "w5g32": 0, "w4g32": 0, "w8g32": 0, "norm": 0}

    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if "manifest" not in meta:
            raise ValueError(f"{path}: missing __metadata__['manifest']")
        manifest = json.loads(meta["manifest"])
        for prefix, spec in manifest.items():
            fmt = spec["format"]
            resolved = _resolve_module_with_path(root, prefix)
            if resolved is None:
                raise KeyError(f"overlay target module not found: {prefix}")
            mod, full_path = resolved
            dev = _module_device(mod)

            if fmt == "norm":
                w_new = f.get_tensor(f"{prefix}.weight")
                orig = getattr(mod, "weight", None)
                if orig is None:
                    raise KeyError(f"overlay norm module has no weight: {prefix}")
                orig.data.copy_(w_new.to(device=orig.device, dtype=orig.dtype))
                _mark_module_loaded(mod, full_path, loaded_weights)
                counts["norm"] += 1
                continue

            if getattr(mod, "tp_size", 1) != 1:
                raise ValueError(
                    f"STRIX_MISTRAL5_OVERLAY requires TP=1 (got tp_size={mod.tp_size} on {prefix})"
                )

            w_cpu = f.get_tensor(f"{prefix}.weight")
            s_cpu = f.get_tensor(f"{prefix}.weight_scale")
            group_size = int(spec.get("group_size", 32))

            # Drop legacy MXFP8/MXFP4/BF16 weights and scales before placing new ones.
            _drop_attr(mod, "weight")
            _drop_attr(mod, "weight_scale")
            _drop_attr(mod, "qscale_weight")
            _drop_attr(mod, "weight_scale_inv")

            if fmt == "lut16g32":
                w_dev = w_cpu.to(device=dev, dtype=torch.uint8).contiguous()
                s_dev = s_cpu.to(device=dev, dtype=torch.bfloat16).contiguous()
                _set_non_grad_param(mod, "weight", w_dev)
                _set_non_grad_param(mod, "weight_scale", s_dev)
                mod.quant_method = Lut16Method()
                mod._strix_overlay_kind = "lut16g32"
                mod._strix_overlay_group = group_size
                counts["lut16g32"] += 1
            elif fmt == "w5g32":
                if W5Method is None:
                    raise ValueError("method_factory did not provide W5Method")
                w_dev = w_cpu.to(device=dev, dtype=torch.uint8).contiguous()
                s_dev = s_cpu.to(device=dev, dtype=torch.bfloat16).contiguous()
                _set_non_grad_param(mod, "weight", w_dev)
                _set_non_grad_param(mod, "weight_scale", s_dev)
                mod.quant_method = W5Method()
                mod._strix_overlay_kind = "w5g32"
                mod._strix_overlay_group = group_size
                counts["w5g32"] += 1
            elif fmt == "w4g32":
                from strix_vllm.linear import pack_skinny_int4

                unpacked = _unpack_u4_nibbles_to_i32(w_cpu.to(device=dev))
                w_packed = pack_skinny_int4(unpacked)
                s_dev = s_cpu.to(device=dev, dtype=torch.bfloat16).contiguous()
                _set_non_grad_param(mod, "weight", w_packed)
                _set_non_grad_param(mod, "weight_scale", s_dev)
                mod.quant_method = W4G32Method(group_size=group_size)
                mod._strix_overlay_kind = "w4g32"
                mod._strix_overlay_group = group_size
                counts["w4g32"] += 1
            elif fmt == "w8g32":
                w_u8 = w_cpu.to(device=dev, dtype=torch.uint8).contiguous()
                s_dev = s_cpu.to(device=dev, dtype=torch.bfloat16).contiguous()
                n_rows, k_cols = int(w_u8.shape[0]), int(w_u8.shape[1])
                eff_group = group_size
                eff_kind = "w8g32"
                # Re-quantize W8 from group-32 to group-128 when K % 128 == 0 so
                # M >= 6 (batched decode, verify, prefill) dispatches to native
                # w8a16_stream_gemm / w8a8_wmma_gemm instead of kDequant32 + hipBLASLt.
                if group_size == 32 and k_cols % 128 == 0:
                    w_f = (
                        (w_u8.float().view(n_rows, k_cols // 32, 32) - 128.0)
                        * s_dev.float().view(n_rows, k_cols // 32, 1)
                    ).view(n_rows, k_cols // 128, 128)
                    s_128 = w_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
                    q_128 = (
                        torch.round(w_f / s_128).clamp(-127.0, 127.0).to(torch.int32)
                        + 128
                    ).view(n_rows, k_cols)
                    w_packed = torch.ops.strix.pack_w8_rows(q_128)
                    s_dev = s_128.squeeze(-1).to(torch.bfloat16).contiguous()
                    eff_group = 128
                    eff_kind = "w8g128"
                    del w_f, s_128, q_128
                else:
                    w_packed = torch.ops.strix.pack_w8_rows(w_u8.to(torch.int32))
                _set_non_grad_param(mod, "weight", w_packed)
                _set_non_grad_param(mod, "weight_scale", s_dev)
                mod.quant_method = W8G32Method(group_size=eff_group)
                mod._strix_overlay_kind = eff_kind
                mod._strix_overlay_group = eff_group
                counts["w8g32"] += 1
            else:
                raise ValueError(f"unsupported overlay format {fmt!r} on {prefix}")
            mod._strix_hadamard128 = bool(spec.get("hadamard128", False))
            _mark_module_loaded(mod, full_path, loaded_weights)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _log(
        f"dense overlay {path.name}: "
        + ", ".join(f"{k}={v}" for k, v in counts.items() if v)
    )
    return counts


def install_dense_overlay_hooks(
    classes: Iterable[type],
    *,
    env_var: str,
    baked_env_name: str,
    log_label: str,
    logger_fn=_log,
    post_apply_fn=None,
) -> int:
    """Wrap `__init__` and `load_weights` on `classes` for explicit or baked dense overlays."""
    hooked = 0
    for cls in classes:
        if cls is None:
            continue
        orig_init = cls.__init__
        if not getattr(orig_init, "_strix_overlay_init", False):

            def _make_init(fn):
                @functools.wraps(fn)
                def _init(self, *args, **kwargs):
                    fn(self, *args, **kwargs)
                    vllm_cfg = kwargs.get("vllm_config")
                    mcfg = getattr(vllm_cfg, "model_config", None)
                    if mcfg is not None:
                        self._strix_model_source = mcfg.model
                        self._strix_model_revision = mcfg.revision
                    lm_child = getattr(self, "language_model", None)
                    if lm_child is not None:
                        # AutoWeightsLoader invokes child.load_weights per-shard
                        # on multimodal wrappers; defer overlay application to the
                        # parent wrapper after all shards finish loading.
                        lm_child._strix_overlay_deferred_to_parent = True

                _init._strix_overlay_init = True  # type: ignore[attr-defined]
                return _init

            cls.__init__ = _make_init(orig_init)

        orig = cls.load_weights
        if getattr(orig, "_strix_overlay", False):
            continue

        def _make_loader(orig_fn):
            @functools.wraps(orig_fn)
            def _load_weights(self, weights):
                loaded = orig_fn(self, weights)
                if getattr(self, "_strix_overlay_deferred_to_parent", False):
                    return loaded
                lm = getattr(self, "language_model", None)
                already = getattr(self, "_strix_dense_overlay_applied", False) or (
                    lm is not None
                    and getattr(lm, "_strix_dense_overlay_applied", False)
                )
                if not already:
                    ov_spec: str | Path | None = (
                        os.environ.get(env_var, "").strip() or None
                    )
                    if ov_spec is None:
                        ov_spec = resolve_baked_overlay(
                            self,
                            getattr(self, "_strix_model_source", None),
                            revision=getattr(self, "_strix_model_revision", None),
                            env_name=baked_env_name,
                        )
                    if ov_spec is not None:
                        counts = apply_dense_overlay(
                            self,
                            ov_spec,
                            loaded_weights=loaded if isinstance(loaded, set) else None,
                        )
                        self._strix_dense_overlay_applied = True
                        if lm is not None:
                            lm._strix_dense_overlay_applied = True
                        if post_apply_fn is not None:
                            post_apply_fn(self)
                        logger_fn(
                            f"{log_label} dense overlay {os.path.basename(str(ov_spec))}: "
                            + ", ".join(f"{k}={v}" for k, v in counts.items() if v)
                        )
                return loaded

            _load_weights._strix_overlay = True  # type: ignore[attr-defined]
            return _load_weights

        cls.load_weights = _make_loader(orig)
        hooked += 1
    return hooked


def _compute_mxfp8_qscale(weight: torch.Tensor, template_scale: torch.Tensor) -> torch.Tensor:
    """Compute a fresh FP32 power-of-2 block scale matching `template_scale.shape`."""
    m, n = template_scale.shape
    bm = weight.shape[0] // m
    bn = weight.shape[1] // n
    amax = (
        weight.float()
        .view(m, bm, n, bn)
        .abs()
        .amax(dim=(1, 3))
        .clamp_min(1e-12)
    )
    # E4M3 max finite value is 448.0; power-of-two UE8M0 scale >= amax / 448.0
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126.0, 127.0)
    return torch.exp2(exp).to(torch.float32)


def wrap_mtp_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    overlay_path: str | Path | None,
    *,
    norm_scale: float = 1.0,
) -> Iterable[tuple[str, torch.Tensor]]:
    """Substitute distilled MTP tensors and optional mtp_norm.weight scaling."""
    overlay: dict[str, torch.Tensor] = {}
    if overlay_path:
        path = resolve_overlay_path(overlay_path, env_name="STRIX_MISTRAL5_MTP_OVERLAY")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in f.keys():
                overlay[k] = f.get_tensor(k)

    replaced_stems = {
        k[: -len(".weight")] for k in overlay if k.endswith(".weight")
    }
    emitted: set[str] = set()

    for name, tensor in weights:
        # Recompute fresh MXFP8 block scale when a quantized MTP weight is replaced
        # by our BF16 distilled overlay so `prepare_ml5_weights` re-quantizes cleanly.
        if (
            name.endswith(".qscale_weight")
            and name[: -len(".qscale_weight")] in replaced_stems
        ):
            stem = name[: -len(".qscale_weight")]
            w_ov = overlay[f"{stem}.weight"]
            if w_ov.ndim == 2 and tensor.ndim == 2 and w_ov.shape[0] % tensor.shape[0] == 0 and w_ov.shape[1] % tensor.shape[1] == 0:
                tensor = _compute_mxfp8_qscale(w_ov, tensor)
        elif (
            name.endswith(".weight_scale")
            and name[: -len(".weight_scale")] in replaced_stems
        ):
            continue
        if name in overlay:
            tensor = overlay[name]
            emitted.add(name)
        if name == "mtp_norm.weight" and norm_scale != 1.0:
            tensor = (tensor.float() * float(norm_scale)).to(tensor.dtype)
        yield name, tensor

    # Emit any overlay tensors not present in the base stream (e.g. router_biases).
    for name, tensor in overlay.items():
        if name in emitted:
            continue
        if name == "mtp_norm.weight" and norm_scale != 1.0:
            tensor = (tensor.float() * float(norm_scale)).to(tensor.dtype)
        yield name, tensor


def register() -> None:
    if disabled("mistral5_overlay"):
        return
    dense_path = os.environ.get("STRIX_MISTRAL5_OVERLAY", "").strip()
    mtp_path = os.environ.get("STRIX_MISTRAL5_MTP_OVERLAY", "").strip()
    norm_scale = float(os.environ.get("STRIX_MISTRAL5_MTP_NORM_SCALE", "1.0"))

    # Always hook Mistral5 load_weights so standalone checkpoints with a baked
    # `strix_overlay.safetensors` auto-load without STRIX_MISTRAL5_OVERLAY.
    from vllm.models.mistral.mistral5.amd import model as ml5_model

    for cls_name in ("Mistral5ForCausalLM", "Mistral5ForConditionalGeneration"):
        cls = getattr(ml5_model, cls_name, None)
        if cls is None:
            continue
        orig_init = cls.__init__
        if not getattr(orig_init, "_strix_overlay_init", False):
            def _make_init(fn):
                @functools.wraps(fn)
                def _init(self, *args, **kwargs):
                    fn(self, *args, **kwargs)
                    vllm_cfg = kwargs.get("vllm_config")
                    mcfg = getattr(vllm_cfg, "model_config", None)
                    if mcfg is not None:
                        self._strix_model_source = mcfg.model
                        self._strix_model_revision = mcfg.revision
                    lm_child = getattr(self, "language_model", None)
                    if lm_child is not None:
                        # AutoWeightsLoader invokes child.load_weights per-shard
                        # on multimodal wrappers; defer overlay application to the
                        # parent wrapper after all shards finish loading.
                        lm_child._strix_overlay_deferred_to_parent = True

                _init._strix_overlay_init = True  # type: ignore[attr-defined]
                return _init

            cls.__init__ = _make_init(orig_init)

        orig = cls.load_weights
        if getattr(orig, "_strix_overlay", False):
            continue

        def _make_loader(orig_fn):
            @functools.wraps(orig_fn)
            def _load_weights(self, weights):
                loaded = orig_fn(self, weights)
                if getattr(self, "_strix_overlay_deferred_to_parent", False):
                    return loaded
                lm = getattr(self, "language_model", None)
                already = getattr(self, "_strix_dense_overlay_applied", False) or (
                    lm is not None
                    and getattr(lm, "_strix_dense_overlay_applied", False)
                )
                if not already:
                    ov_spec: str | Path | None = (
                        os.environ.get("STRIX_MISTRAL5_OVERLAY", "").strip() or None
                    )
                    if ov_spec is None:
                        ov_spec = resolve_baked_overlay(
                            self,
                            getattr(self, "_strix_model_source", None),
                            revision=getattr(self, "_strix_model_revision", None),
                            env_name="mistral5_baked_overlay",
                        )
                    if ov_spec is not None:
                        apply_dense_overlay(
                            self,
                            ov_spec,
                            loaded_weights=loaded if isinstance(loaded, set) else None,
                        )
                        self._strix_dense_overlay_applied = True
                        if lm is not None:
                            lm._strix_dense_overlay_applied = True
                return loaded

            _load_weights._strix_overlay = True  # type: ignore[attr-defined]
            return _load_weights

        cls.load_weights = _make_loader(orig)

    if mtp_path or norm_scale != 1.0:
        from vllm.models.mistral.mistral5.amd import mtp as ml5_mtp

        mtp_cls = getattr(ml5_mtp, "Mistral5MTP", None)
        if mtp_cls is not None and not getattr(
            mtp_cls.load_weights, "_strix_overlay", False
        ):
            orig_mtp = mtp_cls.load_weights

            def _mtp_load_weights(self, weights):
                wrapped = wrap_mtp_weights(
                    weights, mtp_path or None, norm_scale=norm_scale
                )
                return orig_mtp(self, wrapped)

            _mtp_load_weights._strix_overlay = True  # type: ignore[attr-defined]
            mtp_cls.load_weights = _mtp_load_weights
            _log(
                f"mistral5 MTP overlay armed: path={mtp_path or '<stock>'}, "
                f"norm_scale={norm_scale}"
            )
