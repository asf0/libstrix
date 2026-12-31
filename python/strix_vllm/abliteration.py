# SPDX-License-Identifier: GPL-3.0-only
"""Validate and load v1 abliteration direction overlays.

The safetensors ``__metadata__["manifest"]`` JSON uses this canonical form::

    {
      "version": "strix_ablate_v1",
      "hook_point": "post_layer",
      "norm_preserving": true,
      "positive_only": false,
      "K": 1,
      "directions": 1,
      "hidden_size": 4096,
      "layers": {"0": {"alpha": 0.5}, "3": {"alpha": 1.0}}
    }

Each entry has a corresponding FP32 tensor named ``layer.{index}.r`` with shape
``[hidden_size]`` and unit L2 norm.  Numeric values such as ``{"0": 0.5}`` are
accepted as shorthand.  A list of ``{"index": i, "alpha": a}`` entries (or
``{"layer": i, "alpha": a}``) is accepted as well; this form makes duplicate-index
validation explicit.  ``directions`` and ``hidden_size`` are optional, defaulting
to one direction and inference from the tensors.

``parse_abliteration_overlay`` is the disabled-independent parsing API.
``load_abliteration_overlay`` and ``load_abliteration_from_env`` are the loading
entry points and honor ``STRIX_DISABLE=abliteration`` (or ``all``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from safetensors import safe_open

from strix_vllm import disabled
from strix_vllm.overlay_io import resolve_overlay_path

VERSION = "strix_ablate_v1"
VERSION_V2 = "strix_ablate_v2"
SUPPORTED_VERSIONS = (VERSION, VERSION_V2)
HOOK_POINT = "post_layer"
HOOK_POINT_POST_ATTN = "post_attn"
HOOK_POINT_DUAL = "post_attn_and_post_layer"
SUPPORTED_V2_HOOK_POINTS = (HOOK_POINT, HOOK_POINT_POST_ATTN, HOOK_POINT_DUAL)
MAX_FILE_SIZE = 64 * 1024 * 1024  # 64 MB sanity cap, not a 1 MB weight cap.
NORM_TOLERANCE = 1e-4
ORTHO_TOLERANCE = 1e-3
MAX_V2_K = 4
MAX_V2_ALPHA = 1.5

_LAYER_NAME = re.compile(r"layer\.([0-9]+)\.(r|attn\.r)")
_LAYER_KEY = re.compile(r"-?[0-9]+")
_MISSING = object()


@dataclass(frozen=True)
class AbliterationManifest:
    """Normalized manifest fields, before direction tensors are read."""

    layers: dict[int, float | tuple[float, ...]]
    norm_preserving: bool
    positive_only: bool
    hidden_size: int | None
    direction_count: int = 1
    version: str = VERSION
    hook_point: str = HOOK_POINT
    attn_layers: dict[int, float | tuple[float, ...]] | None = None


@dataclass(frozen=True)
class AbliterationSpec:
    """A fully validated abliteration overlay (v1 K=1 or v2 K=1..4, optional dual hook).

    ``layers`` and ``directions`` contain every declared post-layer entry,
    including zero-alpha entries.  ``attn_layers`` and ``attn_directions``
    hold optional post-attention entries for ``strix_ablate_v2`` overlays using
    ``hook_point`` in ``("post_attn", "post_attn_and_post_layer")``.
    """

    path: Path
    layers: dict[int, float | tuple[float, ...]]
    directions: dict[int, torch.Tensor]
    hidden_size: int
    norm_preserving: bool
    positive_only: bool
    direction_count: int = 1
    overlay_version: str = VERSION
    overlay_hook_point: str = HOOK_POINT
    attn_layers: dict[int, float | tuple[float, ...]] | None = None
    attn_directions: dict[int, torch.Tensor] | None = None

    @property
    def version(self) -> str:
        return self.overlay_version

    @property
    def hook_point(self) -> str:
        return self.overlay_hook_point

    @property
    def k(self) -> int:
        return self.direction_count

    @staticmethod
    def _is_active_alpha(v: float | tuple[float, ...]) -> bool:
        return any(a > 0.0 for a in v) if isinstance(v, tuple) else v > 0.0

    @property
    def active_layers(self) -> tuple[int, ...]:
        """Sorted post-layer indices whose alpha(s) have at least one positive entry."""
        return tuple(
            i for i in sorted(self.layers) if self._is_active_alpha(self.layers[i])
        )

    @property
    def active_alphas(self) -> dict[int, float | tuple[float, ...]]:
        return {i: self.layers[i] for i in self.active_layers}

    @property
    def active_directions(self) -> dict[int, torch.Tensor]:
        return {i: self.directions[i] for i in self.active_layers}

    @property
    def active_attn_layers(self) -> tuple[int, ...]:
        """Sorted post-attention layer indices with at least one positive alpha."""
        if not self.attn_layers:
            return ()
        return tuple(
            i
            for i in sorted(self.attn_layers)
            if self._is_active_alpha(self.attn_layers[i])
        )

    @property
    def active_attn_alphas(self) -> dict[int, float | tuple[float, ...]]:
        if not self.attn_layers:
            return {}
        return {i: self.attn_layers[i] for i in self.active_attn_layers}

    @property
    def active_attn_directions(self) -> dict[int, torch.Tensor]:
        if not self.attn_directions:
            return {}
        return {i: self.attn_directions[i] for i in self.active_attn_layers}

    @property
    def has_any_active(self) -> bool:
        return bool(self.active_layers or self.active_attn_layers)

    @property
    def active_layer_mask(self) -> int:
        """Arbitrary-precision bitmask with bit ``i`` set for active post-layer ``i``."""

        mask = 0
        for i in self.active_layers:
            mask |= 1 << i
        return mask

    @property
    def active_attn_layer_mask(self) -> int:
        """Arbitrary-precision bitmask with bit ``i`` set for active post-attn layer ``i``."""

        mask = 0
        for i in self.active_attn_layers:
            mask |= 1 << i
        return mask

    @property
    def active_layer_hash(self) -> str:
        """Stable SHA-256 of the sorted active-layer indices.

        Unlike a Python ``hash``, this is stable across processes and machines.
        The bitmask and hash identify graph topology; scalar flags, alphas, and
        direction contents should also be included in a complete compile key.
        """

        h = hashlib.sha256(b"strix_ablate_v1\x00active-layers\x00")
        for i in self.active_layers:
            h.update(str(i).encode("ascii"))
            h.update(b"\x00")
        if self.active_attn_layers:
            h.update(b"post-attn\x00")
            for i in self.active_attn_layers:
                h.update(str(i).encode("ascii"))
                h.update(b"\x00")
        return h.hexdigest()

    def to(self, device: str | torch.device) -> AbliterationSpec:
        """Return a spec with directions placed on ``device`` at load time.

        The original spec is not mutated.  No dtype conversion is performed:
        validated directions remain FP32.  Callers choose the device explicitly
        during registration/loading rather than doing device transfers in forward.
        """

        target = torch.device(device)
        return replace(
            self,
            directions={
                i: tensor.to(device=target) for i, tensor in self.directions.items()
            },
            attn_directions=(
                {
                    i: tensor.to(device=target)
                    for i, tensor in self.attn_directions.items()
                }
                if self.attn_directions is not None
                else None
            ),
        )


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict:
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r} in abliteration manifest")
        out[key] = value
    return out


def _is_int(value: object) -> bool:
    return type(value) is int


def _layer_index(value: object, *, context: str) -> int:
    if _is_int(value):
        index = value
    elif isinstance(value, str) and _LAYER_KEY.fullmatch(value):
        index = int(value)
    else:
        raise ValueError(f"{context}: invalid layer index {value!r}")
    if index < 0:
        raise ValueError(f"{context}: layer index must be nonnegative, got {index}")
    return index


def _alpha(value: object, *, context: str, max_alpha: float = 1.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(  # noqa: TRY004 - schema errors use ValueError
            f"{context}: alpha must be a finite number in [0, {max_alpha}]"
        )
    alpha = float(value)
    if not math.isfinite(alpha) or not 0.0 <= alpha <= max_alpha:
        raise ValueError(
            f"{context}: alpha must be finite in [0, {max_alpha}], got {value!r}"
        )
    return alpha


def _parse_layers(
    value: object, *, k: int = 1, max_alpha: float = 1.0
) -> dict[int, float | tuple[float, ...]]:
    layers: dict[int, float | tuple[float, ...]] = {}

    def add(index: int, raw_alpha: object, *, context: str) -> None:
        if index in layers:
            raise ValueError(f"duplicate abliteration layer index {index}")
        if k == 1 and not isinstance(raw_alpha, (list, tuple)):
            layers[index] = _alpha(raw_alpha, context=context, max_alpha=max_alpha)
        else:
            if not isinstance(raw_alpha, (list, tuple)) or len(raw_alpha) != k:
                raise ValueError(
                    f"{context}: expected list of {k} alphas, got {raw_alpha!r}"
                )
            layers[index] = tuple(
                _alpha(a, context=f"{context}[{j}]", max_alpha=max_alpha)
                for j, a in enumerate(raw_alpha)
            )

    if isinstance(value, Mapping):
        for raw_index, entry in value.items():
            context = f"layers[{raw_index!r}]"
            index = _layer_index(raw_index, context=context)
            if isinstance(entry, Mapping):
                alpha = entry.get("alphas", entry.get("alpha", _MISSING))
                if alpha is _MISSING:
                    raise ValueError(f"{context}: missing alpha/alphas")
            else:
                alpha = entry
            add(index, alpha, context=context)
        return dict(sorted(layers.items()))

    if isinstance(value, list):
        for position, entry in enumerate(value):
            context = f"layers[{position}]"
            if not isinstance(entry, Mapping):
                raise ValueError(  # noqa: TRY004 - schema errors use ValueError
                    f"{context}: expected an object with index and alpha"
                )
            has_index = "index" in entry
            has_layer = "layer" in entry
            if has_index == has_layer:
                raise ValueError(
                    f"{context}: expected exactly one of 'index' or 'layer'"
                )
            raw_index = entry["index"] if has_index else entry["layer"]
            index = _layer_index(raw_index, context=context)
            alpha = entry.get("alphas", entry.get("alpha", _MISSING))
            if alpha is _MISSING:
                raise ValueError(f"{context}: missing alpha/alphas")
            add(index, alpha, context=context)
        return dict(sorted(layers.items()))

    raise ValueError("manifest 'layers' must be an object or a list of objects")


def parse_manifest(manifest: str | Mapping[str, object]) -> AbliterationManifest:
    """Parse and validate manifest JSON without checking the global disable switch."""

    if isinstance(manifest, str):
        try:
            manifest = json.loads(
                manifest, object_pairs_hook=_object_without_duplicates
            )
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid abliteration manifest JSON: {exc}") from exc
    if not isinstance(manifest, Mapping):
        raise ValueError(  # noqa: TRY004 - schema errors use ValueError
            "abliteration manifest must be a JSON object"
        )

    required = (
        "version",
        "hook_point",
        "norm_preserving",
        "positive_only",
        "K",
        "layers",
    )
    for key in required:
        if key not in manifest:
            raise ValueError(f"abliteration manifest missing {key!r}")

    ver = manifest["version"]
    if ver not in SUPPORTED_VERSIONS:
        raise ValueError(
            f"unsupported abliteration version {ver!r}; "
            f"expected one of {SUPPORTED_VERSIONS!r}"
        )
    hp = manifest["hook_point"]
    if ver == VERSION:
        if hp != HOOK_POINT:
            raise ValueError(
                f"unsupported abliteration hook_point {hp!r}; "
                f"expected {HOOK_POINT!r}"
            )
    else:
        if hp not in SUPPORTED_V2_HOOK_POINTS:
            raise ValueError(
                f"unsupported abliteration v2 hook_point {hp!r}; "
                f"expected one of {SUPPORTED_V2_HOOK_POINTS!r}"
            )
    for key in ("norm_preserving", "positive_only"):
        if type(manifest[key]) is not bool:
            raise ValueError(f"abliteration manifest {key!r} must be boolean")

    k = manifest["K"]
    if ver == VERSION:
        if not _is_int(k) or k != 1:
            raise ValueError(f"abliteration manifest 'K' must be 1, got {k!r}")
    else:
        if not _is_int(k) or not (1 <= k <= MAX_V2_K):
            raise ValueError(
                f"abliteration manifest 'K' must be in 1..{MAX_V2_K}, got {k!r}"
            )

    direction_count = manifest.get("directions", k)
    if not _is_int(direction_count) or direction_count != k:
        raise ValueError(
            f"abliteration manifest 'directions' must equal K={k}, got {direction_count!r}"
        )

    hidden_size = manifest.get("hidden_size")
    if "hidden_size" in manifest and (not _is_int(hidden_size) or hidden_size <= 0):
        raise ValueError(
            f"abliteration manifest 'hidden_size' must be a positive integer, "
            f"got {hidden_size!r}"
        )

    max_alpha = MAX_V2_ALPHA if ver == VERSION_V2 else 1.0
    layers = _parse_layers(manifest["layers"], k=k, max_alpha=max_alpha)
    attn_layers: dict[int, float | tuple[float, ...]] | None = None
    if "attn_layers" in manifest:
        if ver == VERSION or hp == HOOK_POINT:
            raise ValueError(
                "abliteration manifest 'attn_layers' requires version='strix_ablate_v2' "
                "and hook_point in ('post_attn', 'post_attn_and_post_layer')"
            )
        attn_layers = _parse_layers(manifest["attn_layers"], k=k, max_alpha=max_alpha)
    if ver == VERSION_V2 and hp == HOOK_POINT_POST_ATTN and layers:
        raise ValueError(
            "abliteration manifest with hook_point='post_attn' must not declare "
            "post-layer entries in 'layers'"
        )
    if not layers and not attn_layers and hidden_size is None:
        raise ValueError(
            "abliteration manifest needs 'hidden_size' when it declares no layers"
        )

    return AbliterationManifest(
        layers=layers,
        norm_preserving=manifest["norm_preserving"],
        positive_only=manifest["positive_only"],
        hidden_size=hidden_size,
        direction_count=direction_count,
        version=ver,
        hook_point=hp,
        attn_layers=attn_layers,
    )


def _read_validated(path: Path) -> AbliterationSpec:
    size = path.stat().st_size
    if size > MAX_FILE_SIZE:
        raise ValueError(
            f"{path}: abliteration overlay is {size} bytes; "
            f"maximum is {MAX_FILE_SIZE} bytes (64 MB)"
        )

    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            if "manifest" not in metadata:
                raise ValueError(f"{path}: missing __metadata__['manifest']")
            manifest = parse_manifest(metadata["manifest"])

            tensor_names: dict[int, str] = {}
            attn_tensor_names: dict[int, str] = {}
            for name in handle.keys():  # noqa: SIM118 - safe_open returns a list
                match = _LAYER_NAME.fullmatch(name)
                if match is None:
                    raise ValueError(
                        f"{path}: invalid abliteration tensor name {name!r}; "
                        "expected layer.{i}.r or layer.{i}.attn.r"
                    )
                index = int(match.group(1))
                suffix = match.group(2)
                if suffix == "attn.r":
                    if manifest.version == VERSION or manifest.hook_point == HOOK_POINT:
                        raise ValueError(
                            f"{path}: unexpected post-attention tensor {name!r} "
                            f"for version={manifest.version!r} hook_point={manifest.hook_point!r}"
                        )
                    if index in attn_tensor_names:
                        raise ValueError(
                            f"{path}: duplicate post-attn layer index {index} in tensor names"
                        )
                    if name != f"layer.{index}.attn.r":
                        raise ValueError(
                            f"{path}: non-canonical abliteration tensor name {name!r}"
                        )
                    attn_tensor_names[index] = name
                else:
                    if index in tensor_names:
                        raise ValueError(
                            f"{path}: duplicate layer index {index} in tensor names"
                        )
                    if name != f"layer.{index}.r":
                        raise ValueError(
                            f"{path}: non-canonical abliteration tensor name {name!r}"
                        )
                    tensor_names[index] = name

            declared = set(manifest.layers)
            actual = set(tensor_names)
            if declared != actual:
                missing = sorted(declared - actual)
                unexpected = sorted(actual - declared)
                raise ValueError(
                    f"{path}: layer/tensor mismatch; missing tensors for {missing}, "
                    f"unexpected tensors for {unexpected}"
                )

            declared_attn = set(manifest.attn_layers or {})
            actual_attn = set(attn_tensor_names)
            if declared_attn != actual_attn:
                missing = sorted(declared_attn - actual_attn)
                unexpected = sorted(actual_attn - declared_attn)
                raise ValueError(
                    f"{path}: attn_layer/tensor mismatch; missing tensors for {missing}, "
                    f"unexpected tensors for {unexpected}"
                )

            hidden_size = manifest.hidden_size
            k = manifest.direction_count

            def _validate_tensor(name: str) -> torch.Tensor:
                nonlocal hidden_size
                tensor = handle.get_tensor(name)
                if tensor.dtype != torch.float32:
                    raise ValueError(f"{path}: {name} must be FP32, got {tensor.dtype}")
                if manifest.version == VERSION:
                    if tensor.ndim != 1 or tensor.numel() == 0:
                        raise ValueError(
                            f"{path}: {name} must have nonempty shape [D], "
                            f"got {tuple(tensor.shape)}"
                        )
                    width = tensor.numel()
                else:
                    if tensor.ndim != 2 or tensor.shape[0] != k or tensor.shape[1] == 0:
                        raise ValueError(
                            f"{path}: {name} must have shape [{k}, D], "
                            f"got {tuple(tensor.shape)}"
                        )
                    width = int(tensor.shape[1])
                if hidden_size is None:
                    hidden_size = width
                elif width != hidden_size:
                    raise ValueError(
                        f"{path}: {name} has D={width}, expected D={hidden_size}; "
                        "all layers must have the same hidden size"
                    )
                if not bool(torch.isfinite(tensor).all()):
                    raise ValueError(f"{path}: {name} contains non-finite values")
                if tensor.ndim == 1:
                    norm = float(torch.linalg.vector_norm(tensor))
                    if not math.isfinite(norm) or abs(norm - 1.0) > NORM_TOLERANCE:
                        raise ValueError(
                            f"{path}: {name} must have unit L2 norm within "
                            f"{NORM_TOLERANCE}, got {norm}"
                        )
                else:
                    gram = tensor @ tensor.T
                    err = float((gram - torch.eye(k, dtype=torch.float32)).abs().max())
                    if not math.isfinite(err) or err > ORTHO_TOLERANCE:
                        raise ValueError(
                            f"{path}: {name} rows must be orthonormal within "
                            f"{ORTHO_TOLERANCE}, got max |R R^T - I| = {err}"
                        )
                return tensor

            directions: dict[int, torch.Tensor] = {
                index: _validate_tensor(tensor_names[index])
                for index in sorted(tensor_names)
            }
            attn_directions: dict[int, torch.Tensor] | None = (
                {
                    index: _validate_tensor(attn_tensor_names[index])
                    for index in sorted(attn_tensor_names)
                }
                if manifest.attn_layers is not None
                else None
            )

            # An empty declaration is only useful with an explicit hidden size.
            if hidden_size is None:
                raise ValueError(f"{path}: could not determine hidden size D")
            return AbliterationSpec(
                path=path,
                layers=manifest.layers,
                directions=directions,
                hidden_size=hidden_size,
                norm_preserving=manifest.norm_preserving,
                positive_only=manifest.positive_only,
                direction_count=manifest.direction_count,
                overlay_version=manifest.version,
                overlay_hook_point=manifest.hook_point,
                attn_layers=manifest.attn_layers,
                attn_directions=attn_directions,
            )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f"{path}: invalid abliteration safetensors file: {exc}"
        ) from exc


def parse_abliteration_overlay(
    overlay_path: str | Path,
    *,
    env_name: str = "STRIX_ABLITERATION_OVERLAY",
) -> AbliterationSpec:
    """Resolve and validate an overlay, ignoring ``disabled('abliteration')``.

    This parsing helper is intentionally independent of the process-wide disable
    switch so validators and tests can inspect overlays explicitly.
    """

    path = resolve_overlay_path(overlay_path, env_name=env_name)
    return _read_validated(path)


def load_abliteration_overlay(
    overlay_path: str | Path,
    *,
    device: str | torch.device | None = None,
    env_name: str = "STRIX_ABLITERATION_OVERLAY",
) -> AbliterationSpec | None:
    """Disabled-aware loading entry point, with optional load-time placement."""

    if disabled("abliteration"):
        return None
    spec = parse_abliteration_overlay(overlay_path, env_name=env_name)
    if device is not None:
        spec = spec.to(device)
    return spec


def load_abliteration_from_env(
    *,
    env_name: str = "STRIX_ABLITERATION_OVERLAY",
    device: str | torch.device | None = None,
) -> AbliterationSpec | None:
    """Load the path in ``env_name``; return ``None`` if unset or disabled."""

    if disabled("abliteration"):
        return None
    overlay_path = os.environ.get(env_name, "").strip()
    if not overlay_path:
        return None
    return load_abliteration_overlay(overlay_path, device=device, env_name=env_name)
