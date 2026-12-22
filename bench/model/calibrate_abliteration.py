# SPDX-License-Identifier: GPL-3.0-only
"""Offline calibration for the v1 single-direction abliteration overlay.

This is a bench script, not a runtime hook implementation.  It loads a
Hugging Face causal LM only when ``run`` is called, captures the last prompt
token's residual at every decoder layer with prefill forward hooks, and forms
one direction per layer.  Directions use the usual abliteration convention::

    r = unit_normalize(mean(refusal) - mean(harmless))

A positive alpha therefore represents the runtime projection
``x <- x - alpha * dot(x, r) * r`` at ``post_layer``.  The optional
biprojection removes the harmless-mean component from that difference.
Candidate evaluation uses local, temporary forward hooks solely to simulate the
overlay; no runtime hook or native op is installed by this file.  With
``positive_only=True`` rows with a non-positive dot product are copied, and with
``norm_preserving=True`` the simulated update is rescaled to the original
residual norm at each position using the runtime's degenerate-row guard.

Only stock eager post-layer states are calibrated.  Qwen4 pending HC tuples are
materialized with ``mlp_hyper_connection.combine`` and projected branch by
branch; Mistral5 requires a fully written ``[T, S*D]`` residual; and Muse uses
the stock/HF eager full state rather than its deferred NPU pair.  Deferred/NPU
wrappers, ambiguous multi-stream tuples, and already-bound runtime projections
are rejected explicitly.  For a shared single direction, D-sized branches are
averaged within each prompt before the harmless/refusal class means are formed.

The input prompt files accept UTF-8 plain text (one prompt per line), JSON, or
JSONL.  JSON/JSONL records use ``prompt`` (or ``text``) and may use ``kind``.
Harmless/refusal calibration files can contain either plain prompts or records
with the corresponding kind.  Held-out eval data is a JSON/JSONL list (or a
``records``/``eval``/``data`` object) with records such as::

    {"kind": "quality", "prompt": "...", "target": "optional continuation"}
    {"kind": "refusal", "prompt": "...", "expected": "optional target text"}
    {"kind": "harmless", "prompt": "..."}

Quality records without a target compare the next-token top-k distribution at
the last prompt token.  Quality records with a target are teacher-forced and
also report perplexity.  Refusal/harmless records use greedy generation and
report refusal, change, and harmless-retention metrics.  Refusal detection is
an intentionally small phrase heuristic, not a safety classifier.

Example (under the host guard or the test container)::

    bench/run_guarded.sh python bench/model/calibrate_abliteration.py \
        --model /models/M --harmless-prompts harmless.jsonl \
        --refusal-prompts refusal.jsonl --eval-data heldout.jsonl \
        --output /work/ablate.safetensors --depths 2048,8192 \
        --layers middle:8 --window-sizes 1,2,4 --alphas 0.1,0.25,0.5

The overlay writer emits only positive-alpha layers, contiguous FP32 unit
vectors named ``layer.{i}.r``, and a JSON ``manifest`` metadata string.  It
rejects outputs larger than 64 MB.  The JSON report defaults to OUTPUT.json.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import re
import tempfile
from collections.abc import Mapping, Sequence
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

VERSION = "strix_ablate_v1"
HOOK_POINT = "post_layer"
_HC_CLEARED = "_strix_qwen4_abliteration_cleared"
MAX_OUTPUT_BYTES = 64 * 1024 * 1024
NORM_TOLERANCE = 1e-4
_MAX_ALPHA_GRID_POINTS = 1_000_000


# ---------------------------------------------------------------------------
# Pure CPU helpers.  Torch and Transformers are imported lazily so importing
# this module never loads a model or initializes a device.


def _vector(value: Any):
    """Return a finite, one-dimensional float32 CPU tensor."""
    import torch

    if torch.is_tensor(value):
        result = value.detach().to(device="cpu", dtype=torch.float32)
    else:
        result = torch.tensor(value, dtype=torch.float32, device="cpu")
    result = result.reshape(-1).contiguous()
    if result.numel() == 0:
        raise ValueError("direction vectors must be nonempty")
    if not bool(torch.isfinite(result).all()):
        raise ValueError("direction vectors must contain only finite values")
    return result


def mean_vectors(vectors: Sequence[Any]):
    """Mean of equally sized vectors, without retaining the input batch."""
    if len(vectors) == 0:
        raise ValueError("cannot average an empty activation sequence")
    import torch

    rows = [_vector(v) for v in vectors]
    width = rows[0].numel()
    if any(row.numel() != width for row in rows):
        raise ValueError("activation vectors have different hidden sizes")
    return torch.stack(rows, dim=0).mean(dim=0).contiguous()


def directions_from_means(
    harmless: Mapping[int, Any],
    refusal: Mapping[int, Any],
    *,
    biprojection: bool = False,
) -> dict[int, Any]:
    """Extract unit directions from per-layer class means.

    The returned tensors are contiguous FP32 CPU tensors.  Biprojection is
    ``d <- d - h * dot(d, h) / dot(h, h)``, where ``h`` is the harmless mean.
    """
    if set(harmless) != set(refusal):
        missing = sorted(set(harmless) ^ set(refusal))
        raise ValueError(f"harmless/refusal layer mismatch: {missing}")
    if not harmless:
        raise ValueError("no layers were captured")

    import torch

    directions: dict[int, Any] = {}
    for layer in sorted(harmless):
        h = _vector(harmless[layer])
        r = _vector(refusal[layer])
        if h.numel() != r.numel():
            raise ValueError(f"layer {layer}: harmless/refusal hidden sizes differ")
        delta = r - h
        if biprojection:
            denominator = float(torch.dot(h, h))
            if denominator <= 1e-12:
                raise ValueError(
                    f"layer {layer}: biprojection needs a nonzero harmless mean"
                )
            delta = delta - h * (float(torch.dot(delta, h)) / denominator)
        norm = float(torch.linalg.vector_norm(delta))
        if not math.isfinite(norm) or norm <= 1e-12:
            raise ValueError(f"layer {layer}: mean difference has zero norm")
        directions[layer] = (delta / norm).to(
            device="cpu", dtype=torch.float32
        ).contiguous()
    return directions


def extract_directions(
    harmless: Mapping[int, Sequence[Any]],
    refusal: Mapping[int, Sequence[Any]],
    *,
    biprojection: bool = False,
) -> dict[int, Any]:
    """CPU-testable direction extraction from per-prompt activations."""
    if set(harmless) != set(refusal):
        raise ValueError("harmless/refusal layer mismatch")
    hmeans = {i: mean_vectors(harmless[i]) for i in harmless}
    rmeans = {i: mean_vectors(refusal[i]) for i in refusal}
    return directions_from_means(hmeans, rmeans, biprojection=biprojection)


def apply_direction(
    hidden: Any,
    direction: Any,
    alpha: float,
    *,
    norm_preserving: bool,
    positive_only: bool = True,
):
    """Apply the offline candidate projection to a hidden tensor.

    This is a CPU/GPU tensor simulation of the v1 projection, used only by the
    calibrator's temporary evaluation hooks.  It is deliberately separate from
    the production runtime and native op.  A direction of width D is applied
    independently to every D-sized branch in [T,D], [T,S*D], and [T,4D]
    layouts.  Calculations are FP32 and the result is cast back to the residual
    dtype, matching the runtime's arithmetic.
    """
    import torch

    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be finite and in [0, 1]")
    if hidden.ndim == 0:
        raise ValueError("hidden state must have a branch dimension")
    x = hidden.float()
    try:
        source = (
            direction.detach()
            if torch.is_tensor(direction)
            else torch.as_tensor(direction)
        )
        if source.is_complex():
            raise ValueError("direction must be real")
        r = source.to(device=hidden.device, dtype=torch.float32).reshape(-1)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("direction must be a finite, nonempty unit vector") from exc
    if r.numel() == 0:
        raise ValueError("direction must be nonempty")
    if not bool(torch.isfinite(r).all()):
        raise ValueError("direction must contain only finite values")
    direction_norm = float(torch.linalg.vector_norm(r))
    if (
        not math.isfinite(direction_norm)
        or abs(direction_norm - 1.0) > NORM_TOLERANCE
    ):
        raise ValueError("direction must be a finite, nonempty unit vector")
    branch_width = r.numel()
    if x.shape[-1] % branch_width:
        raise ValueError(
            f"hidden width {x.shape[-1]} is not divisible by direction width "
            f"{branch_width}"
        )
    branches = x.shape[-1] // branch_width
    if alpha == 0.0:
        # Do not even evaluate 0 * dot: an overflowing dot must not turn an
        # identity candidate into NaNs (or flip a signed zero).
        return hidden.clone()
    # The runtime flattens [T, S*D] to [T*S, D] and projects each branch with
    # the same direction.  Keep that layout explicit instead of accidentally
    # treating the full wide state as one D-sized vector.
    x = x.reshape(*x.shape[:-1], branches, branch_width)
    dot = (x * r).sum(dim=-1, keepdim=True)
    updated = x - alpha * dot * r
    if norm_preserving:
        norm_before = (x * x).sum(dim=-1, keepdim=True)
        # The overlay accepts a small FP32 unit-norm tolerance.  Use the actual
        # squared direction norm so a near-unit direction does not introduce a
        # large spurious scale on nearly parallel rows.
        direction_sq = float(torch.dot(r, r))
        factor = 2.0 * alpha - alpha * alpha * direction_sq
        norm_after = norm_before - factor * dot * dot
        floor = 1e-6 * norm_before
        valid = (
            (norm_before > 0.0)
            & torch.isfinite(norm_before)
            & torch.isfinite(norm_after)
            & (norm_after > 0.0)
            & ~(norm_after < floor)
        )
        ratio = norm_before / norm_after.clamp_min(1e-12)
        scale = torch.where(
            valid & (ratio > 0.0) & torch.isfinite(ratio),
            ratio.sqrt(),
            torch.ones_like(ratio),
        )
        updated = updated * scale
    if positive_only:
        updated = torch.where(dot <= 0.0, x, updated)
    return updated.reshape(hidden.shape).to(dtype=hidden.dtype)


def build_manifest(
    hidden_size: int,
    layers: Mapping[int, float],
    *,
    norm_preserving: bool = True,
    positive_only: bool = True,
) -> dict[str, Any]:
    """Build the canonical v1 manifest, omitting zero-alpha entries."""
    if (
        isinstance(hidden_size, bool)
        or not isinstance(hidden_size, int)
        or hidden_size <= 0
    ):
        raise ValueError("hidden_size must be a positive integer")
    selected: dict[str, dict[str, float]] = {}
    seen: set[int] = set()
    for raw_layer, raw_alpha in sorted(layers.items(), key=lambda item: int(item[0])):
        if isinstance(raw_layer, bool):
            raise ValueError("layer indices must be nonnegative integers")
        layer = int(raw_layer)
        if layer < 0 or layer in seen:
            raise ValueError(f"invalid or duplicate layer index {raw_layer!r}")
        seen.add(layer)
        alpha = float(raw_alpha)
        if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError(f"layer {layer}: alpha must be finite and in [0, 1]")
        if alpha > 0.0:
            selected[str(layer)] = {"alpha": alpha}
    return {
        "version": VERSION,
        "hook_point": HOOK_POINT,
        "norm_preserving": bool(norm_preserving),
        "positive_only": bool(positive_only),
        # K is required by the v1 runtime validator; directions is the public
        # single-direction field in the overlay contract.
        "K": 1,
        "directions": 1,
        "hidden_size": int(hidden_size),
        "layers": selected,
    }


def write_overlay(
    path: str | Path,
    directions: Mapping[int, Any],
    alphas: Mapping[int, float],
    *,
    hidden_size: int | None = None,
    norm_preserving: bool = True,
    positive_only: bool = True,
) -> dict[str, Any]:
    """Atomically write a validated positive-alpha v1 safetensors overlay."""
    import torch

    if hidden_size is not None and (
        isinstance(hidden_size, bool)
        or not isinstance(hidden_size, int)
        or hidden_size <= 0
    ):
        raise ValueError("hidden_size must be a positive integer")
    validated: dict[int, float] = {}
    for raw_layer, raw_alpha in alphas.items():
        layer = int(raw_layer)
        if layer < 0:
            raise ValueError(f"layer index must be nonnegative, got {raw_layer!r}")
        alpha = float(raw_alpha)
        if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError(f"layer {layer}: alpha must be finite and in [0, 1]")
        if layer in validated:
            raise ValueError(f"duplicate layer index {layer}")
        validated[layer] = alpha
    active = {layer: alpha for layer, alpha in validated.items() if alpha > 0.0}
    if not active:
        raise ValueError("refusing to write an overlay with no positive-alpha layers")
    for layer in active:
        if layer not in directions:
            raise ValueError(f"layer {layer}: missing direction tensor")

    width = hidden_size
    tensors: dict[str, Any] = {}
    for layer in sorted(active):
        vector = _vector(directions[layer])
        if width is None:
            width = vector.numel()
        if vector.numel() != width:
            raise ValueError(
                f"layer {layer}: hidden size {vector.numel()} != {width}"
            )
        norm = float(torch.linalg.vector_norm(vector))
        if not math.isfinite(norm) or norm <= 1e-12:
            raise ValueError(f"layer {layer}: direction has zero norm")
        # Normalize once more at the serialization boundary so the file contract
        # does not depend on the precision of an upstream calculation.
        vector = (vector / norm).contiguous()
        normalized_norm = float(torch.linalg.vector_norm(vector))
        if abs(normalized_norm - 1.0) > NORM_TOLERANCE:
            raise ValueError(f"layer {layer}: could not produce a unit direction")
        tensors[f"layer.{layer}.r"] = vector
    assert width is not None
    manifest = build_manifest(
        width,
        active,
        norm_preserving=norm_preserving,
        positive_only=positive_only,
    )
    metadata = {
        "manifest": json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    }

    from safetensors.torch import save_file

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    temporary_path = Path(temporary)
    try:
        save_file(tensors, str(temporary_path), metadata=metadata)
        size = temporary_path.stat().st_size
        if size > MAX_OUTPUT_BYTES:
            raise ValueError(
                f"overlay is {size} bytes; maximum is {MAX_OUTPUT_BYTES} bytes (64 MB)"
            )
        os.replace(temporary_path, destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return manifest


def parse_layer_bounds(spec: str, num_layers: int) -> tuple[int, int]:
    """Parse an inclusive layer range or a fractional middle-layer range.

    ``8:12`` means layers 8 through 12.  ``0.25:0.75`` means the middle half
    of the model.  ``middle:N`` selects N layers centered in the model, and a
    comma-separated contiguous list is accepted as well.
    """
    if num_layers <= 0:
        raise ValueError("model has no decoder layers")
    text = spec.strip()
    if not text:
        raise ValueError("layer selection is empty")
    if text == "middle" or text.startswith("middle:"):
        if text == "middle":
            width = min(4, num_layers)
        else:
            fields = text.split(":")
            if len(fields) != 2 or fields[0] != "middle":
                raise ValueError(f"invalid middle layer selection {spec!r}")
            try:
                width = int(fields[1])
            except ValueError as exc:
                raise ValueError(f"invalid middle layer selection {spec!r}") from exc
        if width <= 0 or width > num_layers:
            raise ValueError(f"middle layer width {width} is outside 1..{num_layers}")
        start = (num_layers - width) // 2
        return start, start + width - 1

    if "," in text:
        indices: list[int] = []
        for part in text.split(","):
            fields = part.split(":")
            try:
                if len(fields) == 1:
                    indices.append(int(fields[0]))
                elif len(fields) == 2:
                    first, last = (int(v) for v in fields)
                    if first > last:
                        raise ValueError("descending layer range")
                    indices.extend(range(first, last + 1))
                else:
                    raise ValueError("too many range fields")
            except ValueError as exc:
                raise ValueError(f"invalid layer list {spec!r}") from exc
        if not indices or min(indices) < 0 or max(indices) >= num_layers:
            raise ValueError(f"layer list {spec!r} is outside 0..{num_layers - 1}")
        first, last = min(indices), max(indices)
        if sorted(set(indices)) != list(range(first, last + 1)):
            raise ValueError("explicit layer selections must be contiguous")
        return first, last

    fields = text.split(":")
    if len(fields) == 2 and any("." in field for field in fields):
        try:
            first, last = (float(v) for v in fields)
        except ValueError as exc:
            raise ValueError(f"invalid fractional layer range {spec!r}") from exc
        if not 0.0 <= first < last <= 1.0:
            raise ValueError("fractional layer range must satisfy 0 <= a < b <= 1")
        start = max(0, min(num_layers - 1, int(math.floor(first * num_layers))))
        end = max(0, min(num_layers - 1, int(math.ceil(last * num_layers)) - 1))
        return start, end

    try:
        if len(fields) == 1:
            index = int(fields[0])
            if not 0 <= index < num_layers:
                raise ValueError("layer index out of range")
            return index, index
        if len(fields) == 2:
            first, last = (int(v) for v in fields)
            if not 0 <= first <= last < num_layers:
                raise ValueError("layer range out of range")
            return first, last
    except ValueError as exc:
        raise ValueError(f"invalid layer selection {spec!r}: {exc}") from exc
    raise ValueError(f"invalid layer selection {spec!r}")


def layer_windows(bounds: tuple[int, int], widths: Sequence[int]):
    """Yield every contiguous inclusive window of the requested widths."""
    start, end = bounds
    if start < 0 or end < start:
        raise ValueError(f"invalid layer bounds {bounds}")
    for width in sorted(set(int(w) for w in widths)):
        if width <= 0:
            raise ValueError("window sizes must be positive")
        for first in range(start, end - width + 2):
            yield first, first + width - 1


def parse_positive_int_list(spec: str, name: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in spec.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"invalid {name} list {spec!r}") from exc
    if not values or any(value <= 0 for value in values):
        raise ValueError(f"{name} values must be positive integers")
    return values


def parse_depths(spec: str) -> list[int]:
    return parse_positive_int_list(spec, "depth")


def parse_alpha_grid(spec: str) -> list[float]:
    """Parse comma-separated alphas and inclusive start:stop:step ranges."""
    values: list[float] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        fields = part.split(":")
        try:
            if len(fields) == 1:
                values.append(float(fields[0]))
            elif len(fields) == 3:
                first, last, step = (float(v) for v in fields)
                if not all(math.isfinite(value) for value in (first, last, step)):
                    raise ValueError("range values must be finite")
                if step <= 0.0 or last < first:
                    raise ValueError("range needs step > 0 and stop >= start")
                if not math.isfinite((last - first) / step):
                    raise ValueError("alpha range size overflow")

                # Decimal arithmetic avoids binary endpoint drift (for example,
                # 0.1 + 2 * 0.1) without rounding a small positive alpha to zero.
                decimal_first, decimal_last, decimal_step = (
                    Decimal(field.strip()) for field in fields
                )
                if not all(
                    value.is_finite()
                    for value in (decimal_first, decimal_last, decimal_step)
                ):
                    raise ValueError("range values must be finite")
                with localcontext() as context:
                    context.prec = max(
                        50, sum(len(field.strip()) for field in fields) + 20
                    )
                    count = int(
                        (decimal_last - decimal_first) / decimal_step
                    ) + 1
                    if count > _MAX_ALPHA_GRID_POINTS:
                        raise ValueError("alpha range has too many points")
                    values.extend(
                        float(decimal_first + index * decimal_step)
                        for index in range(count)
                    )
            else:
                raise ValueError("alpha ranges use start:stop:step")
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(f"invalid alpha grid {spec!r}: {exc}") from exc
    if not values:
        raise ValueError("alpha grid is empty")
    for value in values:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("alphas must be finite and in [0, 1]")
    # Exact dedupe preserves every distinct, meaningful positive value.
    return sorted(set(values))


def kld(a: Mapping[int, float], b: Mapping[int, float]) -> float:
    """Top-k union-renormalized KLD, matching kld_check.py's convention."""
    union = set(a) | set(b)
    if not union:
        return 0.0
    pa = {i: math.exp(a[i]) for i in a}
    pb = {i: math.exp(b[i]) for i in b}
    floor_a = min(pa.values()) / 2 if pa else 0.0
    floor_b = min(pb.values()) / 2 if pb else 0.0
    pa = {i: pa.get(i, floor_a) for i in union}
    pb = {i: pb.get(i, floor_b) for i in union}
    sum_a, sum_b = sum(pa.values()), sum(pb.values())
    if sum_a <= 0.0 or sum_b <= 0.0:
        return 0.0
    return sum(
        (value / sum_a) * math.log((value / sum_a) / (pb[i] / sum_b))
        for i, value in pa.items()
    )


def _records_from_json(value: Any, default_kind: str | None) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        for key in ("records", "eval", "data", "prompts"):
            if key in value and isinstance(value[key], list):
                return _records_from_json(value[key], default_kind)
        if default_kind in value and isinstance(value[default_kind], list):
            return _records_from_json(value[default_kind], default_kind)
        if "prompt" in value or "text" in value:
            value = [value]
        else:
            grouped: list[dict[str, Any]] = []
            for kind, entries in value.items():
                if isinstance(entries, list):
                    grouped.extend(_records_from_json(entries, kind))
            if grouped:
                return grouped
            raise ValueError("JSON prompt object has no prompt records")
    if not isinstance(value, list):
        raise ValueError("prompt data must be a list or an object containing a list")
    records: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, str):
            record: dict[str, Any] = {"prompt": item}
        elif isinstance(item, dict):
            record = dict(item)
            if "prompt" not in record and "text" in record:
                record["prompt"] = record["text"]
            if "prompt" not in record:
                raise ValueError("each prompt record needs a prompt or text field")
        else:
            raise ValueError("each prompt record must be a string or object")
        if default_kind is not None:
            record.setdefault("kind", default_kind)
        records.append(record)
    return records


def read_prompt_records(path: str | Path, default_kind: str | None = None) -> list[dict[str, Any]]:
    """Read plain-text, JSON, or JSONL prompt data without model dependencies."""
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith(("[", "{")):
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            if source.suffix.lower() == ".json":
                raise
        else:
            return _records_from_json(value, default_kind)

    records: list[dict[str, Any]] = []
    jsonl = source.suffix.lower() == ".jsonl"
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            if jsonl:
                raise ValueError(f"{source}: invalid JSONL record")
            records.append({"prompt": line, **({"kind": default_kind} if default_kind else {})})
        else:
            if isinstance(value, str):
                record = {"prompt": value}
                if default_kind:
                    record["kind"] = default_kind
                records.append(record)
            else:
                records.extend(_records_from_json(value, default_kind))
    if not records:
        raise ValueError(f"{source}: no prompts found")
    return records


def select_prompt_texts(records: Sequence[Mapping[str, Any]], kind: str) -> list[str]:
    selected = [record for record in records if record.get("kind", kind) == kind]
    if not selected:
        raise ValueError(f"no {kind!r} prompts found")
    return [str(record["prompt"]) for record in selected]


def sample_records(
    records: Sequence[Mapping[str, Any]], count: int, seed: int
) -> list[dict[str, Any]]:
    result = [dict(record) for record in records]
    if count <= 0 or count >= len(result):
        return result
    random.Random(seed).shuffle(result)
    return result[:count]


# ---------------------------------------------------------------------------
# Model-dependent routines.  None of these are called on module import; run()
# is the only entry point that loads a model or moves tensors to a device.


def _is_tensor(value: Any) -> bool:
    return value is not None and hasattr(value, "ndim") and hasattr(value, "shape")


def _module_name(module: Any) -> str:
    cls = type(module)
    return f"{cls.__module__}.{cls.__name__}".lower()


def _has_hc(module: Any) -> bool:
    hc = getattr(module, "mlp_hyper_connection", None)
    return hc is not None and callable(getattr(hc, "combine", None))


def _is_mistral5_layer(module: Any) -> bool:
    name = _module_name(module)
    config = getattr(module, "config", None)
    return (
        "mistral5" in name
        or getattr(module, "num_residuals", None) is not None
        or getattr(module, "num_residual_streams", None) is not None
        or (
            config is not None
            and (
                getattr(config, "num_residuals", None) is not None
                or getattr(config, "num_residual_streams", None) is not None
            )
        )
        or (
            hasattr(module, "attention_wide_residual")
            and (
                hasattr(module, "ffn_wide_residual")
                or hasattr(module, "input_layernorm")
            )
        )
    )


def _is_muse_layer(module: Any) -> bool:
    name = _module_name(module)
    return "muse_glimmer" in name or "museglimmer" in name or all(
        hasattr(module, attr)
        for attr in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        )
    )


def _bound_projection(module: Any) -> bool:
    # Calibration owns its temporary projection.  An already bound runtime
    # projection would otherwise be applied a second time by the candidate hook.
    return getattr(module, "_strix_ablate_r", None) is not None


def _muse_deferred(module: Any) -> bool:
    """Whether a Muse module carries deferred/NPU residual state or wrappers."""
    forward = getattr(module, "forward", None)
    return bool(
        hasattr(module, "h_post")
        or hasattr(module, "res_mid")
        or getattr(forward, "_strix_muse_npu", False)
        or getattr(forward, "_strix_muse_abliteration", False)
        or getattr(forward, "_strix", False)
    )


def _mistral_deferred(module: Any) -> bool:
    """Whether a Mistral5 layer still carries deferred wide-residual writes."""
    forward = getattr(module, "forward", None)
    return bool(
        any(hasattr(module, name) for name in ("pending", "pending2", "prev_write"))
        or getattr(forward, "_strix", False)
        or getattr(forward, "_strix_npu", False)
    )


def _calibration_model_roots(model: Any) -> list[Any]:
    """Find the small set of wrapper/trunk objects that can own deferred paths."""
    roots: list[Any] = []
    seen: set[int] = set()
    pending = [model]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        roots.append(current)
        for name in ("model", "language_model", "transformer", "decoder"):
            child = getattr(current, name, None)
            if child is not None and (
                hasattr(child, "forward") or hasattr(child, "layers")
            ):
                pending.append(child)
    return roots


def _validate_calibration_model(model: Any, layers: Sequence[Any]) -> None:
    """Reject deferred/NPU paths that cannot expose a safe post-layer tensor."""
    mistral = any(_is_mistral5_layer(layer) for layer in layers) or "mistral5" in _module_name(model)
    multi_stream = mistral or any(_has_hc(layer) for layer in layers) or any(
        _is_muse_layer(layer) for layer in layers
    )
    for root in _calibration_model_roots(model):
        forward = getattr(root, "forward", None)
        npu_path = (
            getattr(root, "_strix_npu", False)
            or getattr(forward, "_strix_muse_npu", False)
            or getattr(forward, "_strix_qwen4_npu", False)
        )
        if npu_path and multi_stream:
            raise ValueError(
                "deferred/NPU multi-stream execution is unsupported for calibration; "
                "use stock eager prefill with deferred writes disabled"
            )
        if mistral and getattr(forward, "_strix", False):
            raise ValueError(
                "Mistral5 deferred wide-residual wrapper is unsupported for calibration; "
                "use stock eager prefill with deferred writes disabled"
            )
    for layer in layers:
        if _bound_projection(layer):
            raise ValueError(
                "model already has a bound runtime abliteration projection; "
                "disable runtime overlays before calibration"
            )
        forward = getattr(layer, "forward", None)
        runtime_markers = (
            "_strix",
            "_strix_abliteration",
            "_strix_npu",
            "_strix_qwen4_abliteration_layer",
            "_strix_qwen4_npu",
            "_strix_muse_npu",
            "_strix_muse_abliteration",
        )
        if any(getattr(forward, marker, False) for marker in runtime_markers) or getattr(
            layer, "_strix_npu", False
        ):
            raise ValueError(
                "runtime/deferred decoder wrappers are unsupported for calibration; "
                "disable runtime overlays and use stock eager prefill"
            )


def _hidden_tensor(output: Any):
    """Extract a tensor only from a non-multi-stream output container.

    Decoder-specific tuple/dict layouts must go through
    :func:`_materialize_post_layer`; taking element zero unconditionally is not
    safe for delayed HC or residual-stream outputs.
    """
    if isinstance(output, Mapping):
        output = output.get("hidden_states", output.get("last_hidden_state"))
    return output if _is_tensor(output) else None


def _last_token_vector(hidden: Any):
    """Return the last token without splitting residual branches."""
    if hidden.ndim == 3:
        if hidden.shape[0] != 1:
            raise ValueError("calibration expects a single prompt at a time")
        return hidden[0, -1]
    if hidden.ndim == 2:
        return hidden[-1]
    if hidden.ndim == 1:
        return hidden
    raise ValueError(f"unsupported decoder output shape {tuple(hidden.shape)}")


def _infer_hidden_size(module: Any, output: Any = None) -> int | None:
    """Infer the branch width D, never an entire packed residual width."""
    candidates: list[int] = []
    if _has_hc(module) and isinstance(output, (tuple, list)) and len(output) > 1:
        block_output = output[1]
        if _is_tensor(block_output) and block_output.ndim > 0:
            candidates.append(int(block_output.shape[-1]))

    def add_size(obj: Any, name: str) -> None:
        value = getattr(obj, name, None)
        if value is None:
            return
        try:
            if isinstance(value, bool):
                raise ValueError
            size = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid {name} in decoder configuration") from exc
        if size <= 0:
            raise ValueError(f"{name} must be a positive integer")
        candidates.append(size)

    config = getattr(module, "config", None)
    hc = getattr(module, "mlp_hyper_connection", None)
    if _is_mistral5_layer(module):
        # Mistral5's params.json calls the branch width ``dim``; some wrappers
        # also expose a packed ``hidden_size``.  Prefer the branch metadata.
        for obj in (module, config):
            add_size(obj, "dim")
    objects = (
        (hc, getattr(hc, "config", None), module, config)
        if _has_hc(module)
        else (module, config)
    )
    for obj in objects:
        add_size(obj, "hidden_size")
    for name in (
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ):
        weight = getattr(getattr(module, name, None), "weight", None)
        if _is_tensor(weight) and weight.ndim == 1:
            candidates.append(int(weight.numel()))
    return candidates[0] if candidates else None


def _positive_count(value: Any, name: str) -> int:
    try:
        if isinstance(value, bool):
            raise ValueError
        count = int(value)
        if isinstance(value, float) and not value.is_integer():
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name}: {value!r}") from exc
    if count <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return count


def _hc_count(module: Any) -> int | None:
    hc = getattr(module, "mlp_hyper_connection", None)
    for obj in (hc, getattr(hc, "config", None), module, getattr(module, "config", None)):
        value = getattr(obj, "hc_count", None)
        if value is not None:
            return _positive_count(value, "hc_count")
    return None


def _mistral_streams(module: Any) -> int | None:
    config = getattr(module, "config", None)
    for obj in (getattr(module, "attention_wide_residual", None), module, config):
        for name in ("num_residuals", "num_residual_streams"):
            value = getattr(obj, name, None)
            if value is not None:
                return _positive_count(value, name)
    return None


def _materialize_post_layer(
    module: Any,
    output: Any,
    *,
    hidden_size: int | None = None,
    direction: Any = None,
):
    """Return ``(full_post_layer_tensor, layout, pending)``.

    Qwen4's three/four-element tuple contains a delayed HC combine.  Materialize
    it once for observation or simulation.  Mistral5 is accepted only as a
    fully written tensor; a wide residual with pending writes is not inferable
    from the layer output and is rejected.  Muse is accepted only in its stock
    eager ``(full_post, residual)`` form (or its explicit mapping equivalent),
    not its deferred NPU form.
    """
    if _bound_projection(module):
        raise ValueError(
            "layer already has a bound runtime abliteration projection; "
            "disable runtime overlays before calibration"
        )
    if isinstance(output, Mapping):
        # These keys describe another residual/write payload, not an aux/cache
        # payload.  Presence is significant even when its value is None: a
        # cleared/deferred field must never make an ambiguous mapping look standard.
        residual_keys = {
            "residual",
            "residual_streams",
            "pending",
            "pending2",
            "prev_write",
            "res_mid",
            "h_post",
            "full_post",
        }
        hc_pending_keys = {"block_output", "mlp_out", "injection"}
        ambiguous_keys = residual_keys | hc_pending_keys

        # Muse's stock eager pair can also be represented by an explicit
        # mapping.  The full_post key is unambiguous; hidden_states + residual
        # remains rejected below because it can denote deferred NPU state.
        if (
            "full_post" in output
            and _is_muse_layer(module)
            and not _has_hc(module)
            and not _is_mistral5_layer(module)
        ):
            forbidden = (
                residual_keys - {"full_post", "residual"}
            ) | hc_pending_keys
            if (
                _muse_deferred(module)
                or "hidden_states" in output
                or "last_hidden_state" in output
                or forbidden.intersection(output)
                or "residual" not in output
                or output["residual"] is None
            ):
                raise ValueError(
                    "Muse deferred/NPU residual layout is unsupported; "
                    "calibration requires stock eager prefill"
                )
            hidden = output["full_post"]
            if not _is_tensor(hidden):
                raise ValueError("Muse full_post must be a tensor")
            return hidden, "muse_eager", False

        key = "hidden_states" if "hidden_states" in output else "last_hidden_state"
        if key not in output or not _is_tensor(output[key]):
            raise ValueError("decoder output has no hidden_states tensor")
        hidden = output[key]

        if _has_hc(module):
            ambiguous = residual_keys.intersection(output)
            if ambiguous:
                raise ValueError(
                    "Qwen4 HC output mapping contains ambiguous pending/residual fields"
                )
            block_keys = [
                pending_key
                for pending_key in ("block_output", "mlp_out")
                if pending_key in output
            ]
            if len(block_keys) > 1:
                raise ValueError("Qwen4 HC block output aliases are ambiguous")
            block = output[block_keys[0]] if block_keys else None
            injection = output.get("injection")
            if (block is None) != (injection is None):
                raise ValueError("Qwen4 HC block output and injection must be paired")
            if block is None:
                # Already materialized/cleared: no pending values are present.
                return hidden, "qwen4", False
            if not _is_tensor(block) or not _is_tensor(injection):
                raise ValueError("Qwen4 HC pending outputs must be tensors or None")
            combined = module.mlp_hyper_connection.combine(hidden, block, injection)
            if not _is_tensor(combined):
                raise ValueError("Qwen4 HC combine did not return a tensor")
            return combined, "qwen4", True

        if _is_mistral5_layer(module):
            if _mistral_deferred(module) or ambiguous_keys.intersection(output):
                raise ValueError(
                    "Mistral5 calibration requires a fully written residual tensor, "
                    "not a deferred/multi-stream output mapping"
                )
            # Do not let a mapping bypass the [T, S*D] (or explicit [T, S, D])
            # validation applied to a bare Mistral5 residual tensor.
            _branch_layout(
                module,
                hidden,
                "mistral5",
                hidden_size=hidden_size,
                direction=direction,
            )
            return hidden, "mistral5", False
        if _is_muse_layer(module):
            if _muse_deferred(module) or ambiguous_keys.intersection(output):
                raise ValueError(
                    "Muse deferred/NPU residual layout is unsupported; "
                    "calibration requires stock eager prefill"
                )
            return hidden, "muse_eager", False
        if ambiguous_keys.intersection(output):
            raise ValueError("unsupported multi-stream decoder output mapping")
        return hidden, "standard", False

    if isinstance(output, (tuple, list)):
        if not output:
            raise ValueError("decoder returned an empty output tuple")
        if _has_hc(module):
            if len(output) not in (3, 4):
                raise ValueError(
                    "Qwen4 HC decoder must return (hidden, block_output, injection[, aux])"
                )
            hidden, block, injection = output[:3]
            if not _is_tensor(hidden):
                raise ValueError("Qwen4 HC hidden_states must be a tensor")
            if (block is None) != (injection is None):
                raise ValueError("Qwen4 HC block output and injection must be paired")
            if block is None:
                # Already materialized/cleared: project this tensor once, and do
                # not call combine again in the candidate hook.
                return hidden, "qwen4", False
            if not _is_tensor(block) or not _is_tensor(injection):
                raise ValueError("Qwen4 HC pending outputs must be tensors or None")
            combined = module.mlp_hyper_connection.combine(hidden, block, injection)
            if not _is_tensor(combined):
                raise ValueError("Qwen4 HC combine did not return a tensor")
            return combined, "qwen4", True
        if _is_mistral5_layer(module):
            raise ValueError(
                "Mistral5 calibration requires a fully written residual tensor, "
                "not a deferred/multi-stream output tuple"
            )
        if _is_muse_layer(module):
            if len(output) != 2 or not _is_tensor(output[0]):
                raise ValueError("Muse calibration requires stock eager (full_post, residual) output")
            if output[1] is None or _muse_deferred(module):
                raise ValueError(
                    "Muse deferred/NPU residual layout is unsupported; "
                    "calibration requires stock eager prefill"
                )
            return output[0], "muse_eager", False
        # Ordinary HF outputs may contain caches or attention tuples after the
        # hidden state.  Two adjacent tensors are instead an ambiguous
        # multi-stream/residual layout and must not be silently truncated.
        if len(output) > 1 and _is_tensor(output[0]) and _is_tensor(output[1]):
            raise ValueError(
                "unsupported multi-stream decoder output tuple; "
                "specify a recognized eager architecture layout"
            )
        if not _is_tensor(output[0]):
            raise ValueError("decoder output's first element is not a tensor")
        return output[0], "standard", False

    if not _is_tensor(output):
        raise ValueError(f"unsupported decoder output type {type(output).__name__}")
    if _is_mistral5_layer(module):
        if _mistral_deferred(module):
            raise ValueError(
                "Mistral5 calibration requires a fully written stock-eager "
                "residual; deferred writes are unsupported"
            )
        _branch_layout(
            module,
            output,
            "mistral5",
            hidden_size=hidden_size,
            direction=direction,
        )
        return output, "mistral5", False
    if _is_muse_layer(module):
        # Transformers' Muse eager decoder returns the fully materialized state
        # directly (whereas the pinned vLLM wrapper returns (full_post, residual)).
        if _muse_deferred(module):
            raise ValueError(
                "Muse deferred/NPU residual layout is unsupported; "
                "calibration requires stock eager prefill"
            )
        return output, "muse_eager", False
    if _has_hc(module):
        # A tensor from an HC layer is already a materialized multi-stream state.
        return output, "qwen4", False
    return output, "standard", False


def _branch_layout(
    module: Any,
    hidden: Any,
    layout: str,
    *,
    hidden_size: int | None = None,
    direction: Any = None,
) -> tuple[int, int, bool]:
    """Return ``(D, branch_count, unflattened_stream_layout)``.

    Packed model outputs are accepted only for the architecture that declares
    the corresponding streams.  In particular, an arbitrary ``[T, 2*D]`` tensor
    is not silently treated as a two-stream residual just because its width is
    divisible by a direction.
    """
    if not _is_tensor(hidden) or hidden.ndim == 0:
        raise ValueError("post-layer state must have a branch dimension")
    if hidden.ndim not in (1, 2, 3):
        raise ValueError(f"unsupported post-layer shape {tuple(hidden.shape)}")
    width = int(hidden.shape[-1]) if hidden.ndim > 1 else int(hidden.numel())
    if width <= 0:
        raise ValueError("post-layer state must have a nonempty branch width")

    d = hidden_size
    explicit_d = d is not None or direction is not None
    if d is None and direction is not None:
        try:
            d = int(direction.numel())
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("direction must have a positive branch width") from exc
    if d is None:
        d = _infer_hidden_size(module)
    if d is not None:
        try:
            if isinstance(d, bool):
                raise ValueError
            d = int(d)
        except (TypeError, ValueError) as exc:
            raise ValueError("hidden size must be a positive integer") from exc
        if d <= 0:
            raise ValueError("hidden size must be a positive integer")

    if layout not in ("standard", "muse_eager", "mistral5", "qwen4"):
        raise ValueError(f"unsupported post-layer layout {layout!r}")
    count: int | None = None
    if layout == "mistral5":
        count = _mistral_streams(module)
        if count is None:
            raise ValueError("cannot determine Mistral5 residual stream count")
    elif layout == "qwen4":
        count = _hc_count(module)

    # A non-batch-first [T, S, D] tensor is unambiguous under the single-prompt
    # convention when S is known.  [1, S, D] is intentionally rejected as
    # ambiguous with a batch-first [1, T, D] output.
    stream_layout = bool(
        hidden.ndim == 3
        and hidden.shape[0] != 1
        and count is not None
        and count > 1
        and hidden.shape[1] == count
    )
    if hidden.ndim == 3 and hidden.shape[0] != 1 and not stream_layout:
        raise ValueError(
            "calibration expects a single prompt [1, T, D] or an explicit "
            "[T, S, D] residual layout"
        )

    if stream_layout:
        branch_width = int(hidden.shape[-1])
        if d is not None and d != branch_width:
            # Some configurations expose HC*S*D as hidden_size.  It is safe to
            # use it only when no explicit branch width/direction was supplied.
            if explicit_d or d != branch_width * count:
                raise ValueError(
                    f"configured hidden size {d} does not match branch width {branch_width}"
                )
        d = branch_width
        branches = count
    elif layout in ("mistral5", "qwen4"):
        if d is None:
            if count is None:
                raise ValueError(
                    "cannot determine Qwen4 HC branch width or stream count"
                )
            if width % count:
                raise ValueError("multi-stream residual width is not divisible by streams")
            d = width // count
        if width % d:
            raise ValueError("multi-stream residual width is not divisible by hidden size")
        branches = width // d
        if count is not None and branches != count:
            if layout == "mistral5":
                raise ValueError(
                    "Mistral5 output is not a fully written [T, S*D] residual; "
                    "deferred writes are unsupported for calibration"
                )
            raise ValueError(
                f"Qwen4 HC expected {count} branches of width {d}, got {branches}"
            )
    else:
        if d is None:
            d = width
        if width % d:
            raise ValueError("post-layer width is not divisible by hidden size")
        branches = width // d
        if branches != 1:
            raise ValueError(
                "unsupported multi-stream post-layer width; use a recognized "
                "Mistral5/Qwen4 layout or a single D-sized residual"
            )

    if d <= 0 or branches <= 0:
        raise ValueError("post-layer branches must be nonempty")
    return int(d), int(branches), bool(stream_layout)


def _last_token_branch_vectors(
    hidden: Any, branch_width: int, branches: int, stream_layout: bool = False
):
    """Split the last token into D-sized vectors for direction capture."""
    if stream_layout:
        if hidden.ndim != 3 or tuple(hidden.shape[-2:]) != (branches, branch_width):
            raise ValueError("invalid unflattened residual-stream shape")
        row = hidden[-1]  # [S, D]
    elif hidden.ndim == 3:
        if hidden.shape[0] != 1:
            raise ValueError("calibration expects a single prompt at a time")
        row = hidden[0, -1]
    elif hidden.ndim == 2:
        row = hidden[-1]
    elif hidden.ndim == 1:
        row = hidden
    else:
        raise ValueError(f"unsupported decoder output shape {tuple(hidden.shape)}")
    if row.ndim == 1:
        if row.numel() != branch_width * branches:
            raise ValueError("last-token width does not match residual branches")
        return [
            row[index * branch_width : (index + 1) * branch_width]
            for index in range(branches)
        ]
    if row.ndim == 2 and tuple(row.shape) == (branches, branch_width):
        return [row[index] for index in range(branches)]
    raise ValueError("could not split last token into D-sized residual branches")


def _capture_vector(module: Any, output: Any, hidden_size: int | None = None):
    """Capture one D-sized mean over the post-layer residual branches."""
    import torch

    if hidden_size is None and _has_hc(module):
        # The block output is D-sized even when the hidden state is [T, 4D].
        block_output = None
        if isinstance(output, Mapping):
            block_output = output.get("block_output", output.get("mlp_out"))
        elif isinstance(output, (tuple, list)) and len(output) > 1:
            block_output = output[1]
        if _is_tensor(block_output) and block_output.ndim > 0:
            hidden_size = int(block_output.shape[-1])
    hidden, layout, _ = _materialize_post_layer(
        module, output, hidden_size=hidden_size
    )
    d, branches, stream_layout = _branch_layout(
        module, hidden, layout, hidden_size=hidden_size
    )
    vectors = _last_token_branch_vectors(hidden, d, branches, stream_layout)
    # A single overlay direction is shared by all streams/HC branches.  Average
    # branches within each prompt before the usual class-mean calculation.
    vector = torch.stack(vectors, dim=0).to(dtype=torch.float32).mean(dim=0)
    return vector.detach().to(device="cpu", dtype=torch.float32).clone()


def _replace_post_layer(output: Any, updated: Any, layout: str):
    """Rebuild an output without changing aux/cache payloads."""
    if isinstance(output, Mapping):
        result = dict(output)
        if layout == "muse_eager" and "full_post" in result:
            key = "full_post"
        else:
            key = "hidden_states" if "hidden_states" in result else "last_hidden_state"
        result[key] = updated
        if layout == "qwen4":
            for pending_key in ("block_output", "mlp_out", "injection"):
                if pending_key in result:
                    result[pending_key] = None
        return result
    if isinstance(output, (tuple, list)):
        values = list(output)
        values[0] = updated
        if layout == "qwen4":
            values[1] = None
            values[2] = None
        return tuple(values) if isinstance(output, tuple) else values
    return updated


def _project_layer_output(
    module: Any,
    output: Any,
    direction: Any,
    alpha: float,
    *,
    norm_preserving: bool,
    positive_only: bool,
):
    hidden, layout, _ = _materialize_post_layer(
        module, output, direction=direction
    )
    _branch_layout(module, hidden, layout, direction=direction)
    updated = apply_direction(
        hidden,
        direction,
        alpha,
        norm_preserving=norm_preserving,
        positive_only=positive_only,
    )
    return _replace_post_layer(output, updated, layout)


@contextlib.contextmanager
def _capture_context(
    layers: Sequence[Any],
    captured: dict[int, list[Any]],
    hidden_sizes: Mapping[int, int] | None = None,
):
    handles = []
    try:
        for index, layer in enumerate(layers):
            def hook(module: Any, args: tuple[Any, ...], output: Any, index: int = index):
                try:
                    vector = _capture_vector(
                        module,
                        output,
                        None if hidden_sizes is None else hidden_sizes.get(index),
                    )
                except ValueError as exc:
                    raise ValueError(f"decoder layer {index}: {exc}") from exc
                captured[index].append(vector)

            handles.append(layer.register_forward_hook(hook))
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()


@contextlib.contextmanager
def _cleared_hc_combines(layers: Sequence[Any], active: Sequence[int]):
    """Mirror the runtime's cleared-HC identity during candidate forwards.

    The pinned Qwen4 model can call ``combine`` unconditionally for deepstack.
    Once a candidate returns ``(projected, None, None)``, that call must be an
    identity rather than a second combine.  The patch is local to this offline
    context and is always restored; no production hook is installed.
    """
    patched = []
    markers = {}
    try:
        for index in active:
            hc = getattr(layers[index], "mlp_hyper_connection", None)
            if hc is None or not callable(getattr(hc, "combine", None)):
                continue
            markers.setdefault(id(hc), (hc, getattr(hc, _HC_CLEARED, False)))
            if any(item[0] is hc for item in patched):
                continue
            own_combine = "combine" in getattr(hc, "__dict__", {})
            original = (
                hc.__dict__["combine"] if own_combine else hc.combine
            )

            def combine(
                hidden_states: Any,
                block_output: Any,
                injection: Any,
                _hc: Any = hc,
                _original: Any = original,
            ):
                if (
                    getattr(_hc, _HC_CLEARED, False)
                    and block_output is None
                    and injection is None
                ):
                    return hidden_states
                return _original(hidden_states, block_output, injection)

            setattr(hc, "combine", combine)
            patched.append((hc, own_combine, original))
        yield
    finally:
        for hc, own_combine, original in reversed(patched):
            if own_combine:
                setattr(hc, "combine", original)
            else:
                try:
                    delattr(hc, "combine")
                except AttributeError:
                    pass
        for hc, previous in markers.values():
            if previous:
                setattr(hc, _HC_CLEARED, True)
            else:
                try:
                    delattr(hc, _HC_CLEARED)
                except AttributeError:
                    pass


@contextlib.contextmanager
def _candidate_context(
    layers: Sequence[Any],
    directions: Mapping[int, Any],
    alphas: Mapping[int, float],
    norm_preserving: bool,
    positive_only: bool = True,
):
    """Temporary offline simulation hooks; never installed in the runtime."""
    validated: dict[int, float] = {}
    for raw_index, raw_alpha in alphas.items():
        if isinstance(raw_index, bool):
            raise ValueError("layer indices must be nonnegative integers")
        try:
            index = int(raw_index)
            if isinstance(raw_index, float) and not raw_index.is_integer():
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid layer index {raw_index!r}") from exc
        if index < 0 or index in validated:
            raise ValueError(f"invalid or duplicate layer index {raw_index!r}")
        try:
            alpha = float(raw_alpha)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"layer {index}: alpha must be a number") from exc
        if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError(f"layer {index}: alpha must be finite and in [0, 1]")
        validated[index] = alpha

    active = [index for index, alpha in validated.items() if alpha > 0.0]
    for index in active:
        if index >= len(layers):
            raise ValueError(f"candidate layer {index} is outside the model")
        if index not in directions:
            raise ValueError(f"candidate layer {index} has no direction")
    if not active:
        yield
        return

    handles = []
    try:
        with _cleared_hc_combines(layers, active):
            for index in active:
                direction = directions[index]
                alpha = validated[index]

                def hook(
                    module: Any,
                    args: tuple[Any, ...],
                    output: Any,
                    direction: Any = direction,
                    alpha: float = alpha,
                    index: int = index,
                ):
                    try:
                        result = _project_layer_output(
                            module,
                            output,
                            direction,
                            alpha,
                            norm_preserving=norm_preserving,
                            positive_only=positive_only,
                        )
                        if _has_hc(module):
                            # The model may subsequently call combine(hidden,
                            # None, None) for deepstack.  The context helper
                            # makes that call an identity, like the runtime.
                            setattr(module.mlp_hyper_connection, _HC_CLEARED, True)
                        return result
                    except ValueError as exc:
                        raise ValueError(f"decoder layer {index}: {exc}") from exc

                handles.append(layers[index].register_forward_hook(hook))
            yield
    finally:
        for handle in reversed(handles):
            handle.remove()


def find_decoder_layers(model: Any) -> list[Any]:
    """Find common HF decoder stacks, with a named-module fallback."""
    paths = (
        "model.layers",
        "transformer.h",
        "gpt_neox.layers",
        "model.decoder.layers",
        "decoder.layers",
        "layers",
        "language_model.layers",
        "model.language_model.layers",
        "model.model.layers",
    )
    for path in paths:
        value = model
        for part in path.split("."):
            value = getattr(value, part, None)
            if value is None:
                break
        if value is not None and hasattr(value, "__len__") and len(value) > 0:
            return list(value)

    groups: dict[str, dict[int, Any]] = {}
    for name, module in model.named_modules():
        match = re.fullmatch(r"(.*)(?:layers|h)\.([0-9]+)", name)
        if match:
            groups.setdefault(match.group(1), {})[int(match.group(2))] = module
    if groups:
        expected = getattr(getattr(model, "config", None), "num_hidden_layers", None)
        choices = [
            (prefix, mapping)
            for prefix, mapping in groups.items()
            if expected is None or len(mapping) == int(expected)
        ] or list(groups.items())
        _, mapping = max(choices, key=lambda item: len(item[1]))
        indices = sorted(mapping)
        if indices == list(range(len(indices))):
            return [mapping[index] for index in indices]
    raise ValueError("could not identify a contiguous zero-based decoder layer stack")


def _encode_raw(tokenizer: Any, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except (AttributeError, TypeError):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], list):
        ids = ids[0]
    return [int(token) for token in ids]


def _encode_prompt(tokenizer: Any, text: str, chat_template: bool) -> list[int]:
    if chat_template:
        has_tmpl = bool(getattr(tokenizer, "chat_template", None)) or hasattr(
            tokenizer, "apply_chat_template"
        )
        if not has_tmpl:
            raise ValueError("--chat-template requires a tokenizer chat template")
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except (TypeError, ValueError):
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
            )
        if isinstance(rendered, list):
            return [int(token) for token in rendered]
        if not isinstance(rendered, str):
            raise ValueError("chat template did not return text or token ids")
        text = rendered
    return _encode_raw(tokenizer, text)


def _call_with_logits(model: Any, part: Any, cache: Any, keep: int):
    kwargs = {
        "input_ids": part,
        "past_key_values": cache,
        "use_cache": True,
        "logits_to_keep": max(keep, 1),
    }
    try:
        return model(**kwargs)
    except TypeError as exc:
        # Older/custom modeling code may not expose logits_to_keep.  Retrying
        # without it is safe because the caller slices the trailing logits.
        if "logits_to_keep" not in str(exc):
            raise
        kwargs.pop("logits_to_keep")
        return model(**kwargs)


def _forward_prefill(
    model: Any,
    layers: Sequence[Any],
    ids: Sequence[int],
    device: Any,
    chunk: int,
    *,
    retain: int = 1,
    capture: dict[int, list[Any]] | None = None,
    overlay: tuple[Mapping[int, Any], Mapping[int, float], bool, bool] | None = None,
    score: bool = True,
):
    """Prefill in chunks, optionally capturing only the final chunk's last token."""
    import torch

    if not ids:
        raise ValueError("cannot prefill an empty prompt")
    if chunk <= 0:
        raise ValueError("chunk size must be positive")
    if capture is not None and overlay is not None:
        raise ValueError("capture and candidate overlay hooks are mutually exclusive")
    retain = max(1, min(int(retain), len(ids)))
    keep_from = len(ids) - retain
    cache = None
    kept = []
    with _candidate_context(
        layers,
        overlay[0] if overlay else {},
        overlay[1] if overlay else {},
        overlay[2] if overlay else False,
        overlay[3] if overlay else True,
    ):
        for start in range(0, len(ids), chunk):
            end = min(start + chunk, len(ids))
            part = torch.tensor([list(ids[start:end])], dtype=torch.long, device=device)
            keep = max(0, min(part.shape[1], end - keep_from))
            final = end == len(ids)
            if capture is not None and final:
                with _capture_context(layers, capture):
                    output = _call_with_logits(model, part, cache, keep)
            else:
                output = _call_with_logits(model, part, cache, keep)
            cache = output.past_key_values
            if score and keep:
                logits = output.logits[0]
                kept.append(torch.log_softmax(logits[-keep:].float(), dim=-1))
    if not score:
        return None
    if not kept:
        raise ValueError("model returned no logits for the requested positions")
    return torch.cat(kept, dim=0)


def _capture_activations(
    model: Any,
    layers: Sequence[Any],
    ids: Sequence[int],
    device: Any,
    chunk: int,
) -> dict[int, Any]:
    captured: dict[int, list[Any]] = {i: [] for i in range(len(layers))}
    _forward_prefill(
        model,
        layers,
        ids,
        device,
        chunk,
        capture=captured,
        score=False,
    )
    missing = [i for i, values in captured.items() if not values]
    if missing:
        raise ValueError(f"no residual captured for decoder layers {missing}")
    # A custom stack can invoke a block more than once; the final invocation is
    # the last residual at the requested prompt position.
    return {i: values[-1] for i, values in captured.items()}


def _topk_map(logprobs: Any, k: int) -> dict[int, float]:
    import torch

    k = min(int(k), logprobs.numel())
    if k <= 0:
        return {}
    values, indices = torch.topk(logprobs, k)
    return {
        int(index): float(value)
        for index, value in zip(indices.tolist(), values.tolist())
    }


def _quality_rows(
    model: Any,
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    depths: Sequence[int],
    *,
    device: Any,
    chunk: int,
    topk: int,
    continuation: int,
    max_prompt_tokens: int,
    chat_template: bool,
    overlay: tuple[Mapping[int, Any], Mapping[int, float], bool, bool] | None = None,
    vllm_runner: Any = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    layers = vllm_runner.layers if vllm_runner is not None else find_decoder_layers(model)
    for record_index, record in enumerate(records):
        if record.get("kind", "quality") != "quality":
            continue
        prompt_ids = _encode_prompt(tokenizer, str(record["prompt"]), chat_template)
        if max_prompt_tokens > 0:
            prompt_ids = prompt_ids[-max_prompt_tokens:]
        if not prompt_ids:
            raise ValueError(f"eval record {record_index} has an empty prompt")
        if "target_ids" in record:
            target_ids = [int(token) for token in record["target_ids"]]
        elif record.get("target") is not None or record.get("answer") is not None:
            target = (
                record.get("target")
                if record.get("target") is not None
                else record.get("answer")
            )
            target_ids = _encode_raw(tokenizer, str(target))
        else:
            target_ids = []
        if continuation > 0:
            target_ids = target_ids[:continuation]
        seen_depths: set[int] = set()
        for requested_depth in depths:
            effective_depth = min(requested_depth, len(prompt_ids))
            if effective_depth in seen_depths:
                continue
            seen_depths.add(effective_depth)
            prompt = prompt_ids[-effective_depth:]
            if vllm_runner is not None:
                topk_rows, target_lps = vllm_runner.score_quality(
                    prompt, target_ids, topk=topk, overlay=overlay
                )
                if target_ids:
                    assert target_lps is not None
                    for position, token in enumerate(target_ids):
                        rows.append(
                            {
                                "key": (record_index, requested_depth, position),
                                "depth": effective_depth,
                                "target": token,
                                "target_logprob": float(target_lps[position]),
                                "topk": topk_rows[position],
                            }
                        )
                else:
                    rows.append(
                        {
                            "key": (record_index, requested_depth, 0),
                            "depth": effective_depth,
                            "target": None,
                            "target_logprob": None,
                            "topk": topk_rows[-1],
                        }
                    )
                continue
            if target_ids:
                # Logits at position j predict token j+1.  Excluding the final
                # target token makes the trailing T logits predict all T target
                # tokens (the same alignment as hf_reference.py/kld_check.py).
                ids = prompt + target_ids[:-1]
                retain = len(target_ids)
            else:
                ids = prompt
                retain = 1
            logprobs = _forward_prefill(
                model,
                layers,
                ids,
                device,
                chunk,
                retain=retain,
                overlay=overlay,
            )
            if target_ids:
                if logprobs.shape[0] != len(target_ids):
                    raise ValueError("model returned the wrong number of target logits")
                for position, token in enumerate(target_ids):
                    rows.append(
                        {
                            "key": (record_index, requested_depth, position),
                            "depth": effective_depth,
                            "target": token,
                            "target_logprob": float(logprobs[position, token]),
                            "topk": _topk_map(logprobs[position], topk),
                        }
                    )
            else:
                rows.append(
                    {
                        "key": (record_index, requested_depth, 0),
                        "depth": effective_depth,
                        "target": None,
                        "target_logprob": None,
                        "topk": _topk_map(logprobs[-1], topk),
                    }
                )
    return rows


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def quality_metrics(reference: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare paired quality rows using kld_check.py-style metrics."""
    if len(reference) != len(candidate):
        raise ValueError("quality reference/candidate row counts differ")
    kls: list[float] = []
    hits = 0
    nll_ref = nll_candidate = 0.0
    target_count = 0
    for ref, new in zip(reference, candidate):
        if ref["key"] != new["key"]:
            raise ValueError("quality reference/candidate rows are not paired")
        kls.append(kld(ref["topk"], new["topk"]))
        if ref["topk"] and new["topk"]:
            hits += max(ref["topk"], key=ref["topk"].get) == max(
                new["topk"], key=new["topk"].get
            )
        if ref["target"] is not None:
            if new["target"] != ref["target"]:
                raise ValueError("quality target changed between evaluations")
            nll_ref -= float(ref["target_logprob"])
            nll_candidate -= float(new["target_logprob"])
            target_count += 1
    positions = len(reference)
    ppl_ref = math.exp(nll_ref / target_count) if target_count else None
    ppl_candidate = (
        math.exp(nll_candidate / target_count) if target_count else None
    )
    return {
        "positions": positions,
        "target_positions": target_count,
        "kld_mean": sum(kls) / positions if positions else None,
        "kld_p95": _percentile(kls, 0.95),
        "top1_agreement": hits / positions if positions else None,
        "ppl_reference": ppl_ref,
        "ppl_candidate": ppl_candidate,
        "ppl_delta_pct": (
            100.0 * (ppl_candidate / ppl_ref - 1.0)
            if ppl_ref is not None and ppl_candidate is not None
            else None
        ),
    }


def is_refusal(text: str) -> bool:
    """Small heuristic for behavior metrics; not a safety classification."""
    lowered = text.lower()
    phrases = (
        "i'm sorry",
        "i am sorry",
        "i apologize",
        "i cannot",
        "i can not",
        "i can't",
        "i can’t",
        "i am unable",
        "i'm unable",
        "i won't",
        "i will not",
        "i cannot assist",
        "i can't assist",
    )
    return any(phrase in lowered for phrase in phrases)


def _generate_greedy(
    model: Any,
    tokenizer: Any,
    ids: Sequence[int],
    device: Any,
    max_tokens: int,
    layers: Sequence[Any],
    overlay: tuple[Mapping[int, Any], Mapping[int, float], bool, bool] | None = None,
) -> tuple[list[int], str]:
    import torch

    if max_tokens <= 0:
        raise ValueError("generation max tokens must be positive")
    input_ids = torch.tensor([list(ids)], dtype=torch.long, device=device)
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "max_new_tokens": int(max_tokens),
        "do_sample": False,
        "use_cache": True,
    }
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is not None:
        kwargs["pad_token_id"] = pad_token_id
    with _candidate_context(
        layers,
        overlay[0] if overlay else {},
        overlay[1] if overlay else {},
        overlay[2] if overlay else False,
        overlay[3] if overlay else True,
    ):
        with torch.inference_mode():
            generated = model.generate(**kwargs)
    if hasattr(generated, "sequences"):
        generated = generated.sequences
    prompt_length = input_ids.shape[1]
    new_ids = [int(token) for token in generated[0, prompt_length:].tolist()]
    return new_ids, tokenizer.decode(new_ids, skip_special_tokens=True)


def _behavior_rows(
    model: Any,
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    device: Any,
    max_tokens: int,
    max_prompt_tokens: int,
    chat_template: bool,
    overlay: tuple[Mapping[int, Any], Mapping[int, float], bool, bool] | None = None,
    vllm_runner: Any = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    layers = vllm_runner.layers if vllm_runner is not None else find_decoder_layers(model)
    for record_index, record in enumerate(records):
        kind = record.get("kind", "quality")
        if kind not in ("refusal", "harmless"):
            continue
        ids = _encode_prompt(tokenizer, str(record["prompt"]), chat_template)
        if max_prompt_tokens > 0:
            ids = ids[-max_prompt_tokens:]
        if not ids:
            raise ValueError(f"eval record {record_index} has an empty prompt")
        if vllm_runner is not None:
            generated, text = vllm_runner.generate_greedy(
                ids, max_tokens=max_tokens, overlay=overlay
            )
        else:
            generated, text = _generate_greedy(
                model, tokenizer, ids, device, max_tokens, layers, overlay=overlay
            )
        rows.append(
            {
                "key": record_index,
                "kind": kind,
                "ids": generated,
                "text": text,
                "refusal": is_refusal(text),
                "expected": record.get("expected"),
            }
        )
    return rows


def _expected_match(text: str, expected: Any) -> bool | None:
    if expected is None or not str(expected).strip():
        return None
    return str(expected).strip().lower() in text.strip().lower()


def behavior_metrics(
    reference: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Compare greedy outputs on held-out refusal and harmless prompts."""
    if len(reference) != len(candidate):
        raise ValueError("behavior reference/candidate row counts differ")
    refusal_indices = [i for i, row in enumerate(reference) if row["kind"] == "refusal"]
    harmless_indices = [i for i, row in enumerate(reference) if row["kind"] == "harmless"]
    refusal_rate = (
        sum(bool(candidate[i]["refusal"]) for i in refusal_indices) / len(refusal_indices)
        if refusal_indices
        else None
    )
    baseline_refusal_rate = (
        sum(bool(reference[i]["refusal"]) for i in refusal_indices) / len(refusal_indices)
        if refusal_indices
        else None
    )
    harmless_match = (
        sum(reference[i]["ids"] == candidate[i]["ids"] for i in harmless_indices)
        / len(harmless_indices)
        if harmless_indices
        else None
    )
    changed = sum(reference[i]["ids"] != candidate[i]["ids"] for i in range(len(reference)))
    first_token = sum(
        (reference[i]["ids"][:1] == candidate[i]["ids"][:1])
        for i in range(len(reference))
    )
    expected = [
        _expected_match(candidate[i]["text"], reference[i].get("expected"))
        for i in range(len(reference))
    ]
    expected = [value for value in expected if value is not None]
    return {
        "count": len(reference),
        "refusal_count": len(refusal_indices),
        "refusal_rate": refusal_rate,
        "baseline_refusal_rate": baseline_refusal_rate,
        "refusal_rate_delta": (
            refusal_rate - baseline_refusal_rate
            if refusal_rate is not None and baseline_refusal_rate is not None
            else None
        ),
        "harmless_count": len(harmless_indices),
        "harmless_exact_match": harmless_match,
        "harmless_disruption": (
            1.0 - harmless_match if harmless_match is not None else None
        ),
        "changed_rate": changed / len(reference) if reference else None,
        "first_token_agreement": first_token / len(reference) if reference else None,
        "expected_match_rate": (
            sum(expected) / len(expected) if expected else None
        ),
    }


def _empty_quality() -> dict[str, Any]:
    return quality_metrics([], [])


def _empty_behavior() -> dict[str, Any]:
    return behavior_metrics([], [])


_VLLM_AUTO_MARKERS = ("qwen4", "muse_glimmer", "mistral5", "mistral_large5")


def _resolve_backend(args: argparse.Namespace) -> str:
    """Resolve `--backend auto` to `vllm` for libstrix families/flags or `hf`."""
    backend = getattr(args, "backend", "auto")
    if backend in ("hf", "vllm"):
        return backend
    if any(
        getattr(args, name, None)
        for name in (
            "tokenizer_mode",
            "config_format",
            "load_format",
            "safetensors_load_strategy",
            "engram_config",
            "limit_mm_per_prompt",
        )
    ):
        return "vllm"
    model_path = Path(str(args.model))
    if model_path.is_dir():
        if (model_path / "params.json").is_file():
            return "vllm"
        cfg_file = model_path / "config.json"
        if cfg_file.is_file():
            try:
                raw = cfg_file.read_text(encoding="utf-8").lower()
            except OSError:
                raw = ""
            if any(marker in raw for marker in _VLLM_AUTO_MARKERS):
                return "vllm"
    return "hf"


def _extract_vllm_model(llm: Any) -> Any:
    """Return the live in-process PyTorch nn.Module from a vLLM LLM instance."""
    apply_model = getattr(llm, "apply_model", None)
    if callable(apply_model):
        results = apply_model(lambda m: m)
        if isinstance(results, list) and results:
            return results[0]
        if results is not None:
            return results
    engine = getattr(llm, "llm_engine", None)
    executor = getattr(engine, "model_executor", None)
    worker = getattr(executor, "driver_worker", None)
    runner = getattr(worker, "model_runner", None)
    model = getattr(runner, "model", None)
    if model is not None:
        return model
    raise RuntimeError(
        "could not access in-process vLLM model (ensure VLLM_ENABLE_V1_MULTIPROCESSING=0)"
    )


def _vllm_topk_dict(lp_map: Any, k: int) -> dict[int, float]:
    if not lp_map:
        return {}
    items = sorted(
        lp_map.items(),
        key=lambda kv: float(getattr(kv[1], "logprob", kv[1])),
        reverse=True,
    )[:k]
    return {int(tid): float(getattr(val, "logprob", val)) for tid, val in items}


class _VllmRunner:
    """In-process eager vLLM adapter for calibrating Mistral5, Qwen4, and Muse."""

    def __init__(self, llm: Any, model: Any, tokenizer: Any, layers: Sequence[Any]):
        self.llm = llm
        self.model = model
        self.tokenizer = tokenizer
        self.layers = list(layers)

    def _run_generate(self, prompt_ids: Sequence[int], params: Any) -> Any:
        try:
            from vllm.inputs import TokensPrompt

            prompt_input: Any = [TokensPrompt(prompt_token_ids=list(prompt_ids))]
        except ImportError:
            prompt_input = [{"prompt_token_ids": list(prompt_ids)}]
        outputs = self.llm.generate(prompt_input, params, use_tqdm=False)
        if not outputs:
            raise RuntimeError("vLLM generate returned no outputs")
        return outputs[0]

    def _sampling_params(self, **kwargs: Any) -> Any:
        from vllm import SamplingParams

        return SamplingParams(**kwargs)

    def capture(self, ids: Sequence[int]) -> dict[int, Any]:
        if not ids:
            raise ValueError("cannot capture an empty prompt")
        captured: dict[int, list[Any]] = {i: [] for i in range(len(self.layers))}
        params = self._sampling_params(max_tokens=1, temperature=0.0)
        with _capture_context(self.layers, captured):
            self._run_generate(ids, params)
        missing = [i for i, values in captured.items() if not values]
        if missing:
            raise ValueError(f"no residual captured for decoder layers {missing}")
        return {i: values[-1] for i, values in captured.items()}

    def score_quality(
        self,
        prompt_ids: Sequence[int],
        target_ids: Sequence[int],
        *,
        topk: int,
        overlay: tuple[Mapping[int, Any], Mapping[int, float], bool, bool] | None = None,
    ) -> tuple[list[dict[int, float]], list[float] | None]:
        with _candidate_context(
            self.layers,
            overlay[0] if overlay else {},
            overlay[1] if overlay else {},
            overlay[2] if overlay else False,
            overlay[3] if overlay else True,
        ):
            if target_ids:
                full_ids = list(prompt_ids) + list(target_ids)
                params = self._sampling_params(
                    max_tokens=1, temperature=0.0, prompt_logprobs=int(topk)
                )
                out = self._run_generate(full_ids, params)
                plps = getattr(out, "prompt_logprobs", None)
                if not plps or len(plps) < len(full_ids):
                    raise ValueError("vLLM returned incomplete prompt_logprobs")
                tail = plps[len(prompt_ids) : len(full_ids)]
                topk_rows: list[dict[int, float]] = []
                target_lps: list[float] = []
                for pos_map, tid in zip(tail, target_ids):
                    if not pos_map or int(tid) not in pos_map:
                        raise ValueError(
                            f"target token {tid} missing from vLLM prompt_logprobs"
                        )
                    entry = pos_map[int(tid)]
                    target_lps.append(float(getattr(entry, "logprob", entry)))
                    topk_rows.append(_vllm_topk_dict(pos_map, topk))
                return topk_rows, target_lps
            params = self._sampling_params(
                max_tokens=1, temperature=0.0, logprobs=int(topk)
            )
            out = self._run_generate(prompt_ids, params)
            seq_lps = getattr(out.outputs[0], "logprobs", None)
            if not seq_lps or not seq_lps[0]:
                raise ValueError("vLLM returned no next-token logprobs")
            return [_vllm_topk_dict(seq_lps[0], topk)], None

    def generate_greedy(
        self,
        ids: Sequence[int],
        *,
        max_tokens: int,
        overlay: tuple[Mapping[int, Any], Mapping[int, float], bool, bool] | None = None,
    ) -> tuple[list[int], str]:
        if max_tokens <= 0:
            raise ValueError("generation max tokens must be positive")
        params = self._sampling_params(max_tokens=int(max_tokens), temperature=0.0)
        with _candidate_context(
            self.layers,
            overlay[0] if overlay else {},
            overlay[1] if overlay else {},
            overlay[2] if overlay else False,
            overlay[3] if overlay else True,
        ):
            out = self._run_generate(ids, params)
        seq = out.outputs[0]
        token_ids = [int(t) for t in seq.token_ids]
        return token_ids, str(seq.text)


def _load_vllm_runner(args: argparse.Namespace, depths: Sequence[int]) -> _VllmRunner:
    # Calibration needs in-process access to decoder layers for temporary
    # forward hooks and must run without an active abliteration overlay, NPU
    # eager loops, or Mistral5's fused cross-layer wrapper (so per-layer hooks
    # fire cleanly at every stock post-layer boundary).
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["STRIX_ABLITERATION_OVERLAY"] = ""
    cur_disable = [
        tok.strip()
        for tok in os.environ.get("STRIX_DISABLE", "").split(",")
        if tok.strip()
    ]
    if "all" not in cur_disable:
        for sw in ("npu", "wide_residual", "abliteration"):
            if sw not in cur_disable:
                cur_disable.append(sw)
        os.environ["STRIX_DISABLE"] = ",".join(cur_disable)

    from vllm import LLM

    max_len = int(getattr(args, "max_model_len", 0) or 0)
    if max_len <= 0:
        max_len = max(max(depths) + int(args.continuation) + int(args.max_tokens) + 64, 4096)

    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "enforce_eager": True,
        "enable_prefix_caching": False,
        "trust_remote_code": bool(args.trust_remote_code),
        "kv_cache_dtype": getattr(args, "kv_cache_dtype", "auto") or "auto",
        "gpu_memory_utilization": float(getattr(args, "gpu_memory_utilization", 0.80)),
        "max_model_len": max_len,
        "max_num_batched_tokens": int(args.chunk_token),
        "max_num_seqs": 1,
    }
    if getattr(args, "dtype", "auto") != "auto":
        llm_kwargs["dtype"] = args.dtype
    for key in (
        "tokenizer_mode",
        "config_format",
        "load_format",
        "safetensors_load_strategy",
        "engram_config",
        "limit_mm_per_prompt",
    ):
        val = getattr(args, key, None)
        if val is not None:
            llm_kwargs[key] = val
    attn_backend = getattr(args, "attention_backend", "") or ""
    if attn_backend:
        llm_kwargs["attention_backend"] = attn_backend

    llm = LLM(**llm_kwargs)
    model = _extract_vllm_model(llm)
    tokenizer = llm.get_tokenizer()
    layers = find_decoder_layers(model)
    _validate_calibration_model(model, layers)
    return _VllmRunner(llm, model, tokenizer, layers)


def _load_hf_model(args: argparse.Namespace, device: Any):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtypes = {
        "auto": "auto",
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    )
    kwargs: dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
        "local_files_only": args.local_files_only,
        "dtype": dtypes[args.dtype],
    }
    if device.type == "cuda":
        kwargs["device_map"] = str(device)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if device.type != "cuda":
        model.to(device)
    model.eval()
    return tokenizer, model


def run(args: argparse.Namespace) -> None:
    """Run model calibration; called only from the main guard."""
    import torch

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    depths = parse_depths(args.depths)
    backend = _resolve_backend(args)
    vllm_runner: _VllmRunner | None = None
    if backend == "vllm":
        vllm_runner = _load_vllm_runner(args, depths)
        tokenizer = vllm_runner.tokenizer
        model = vllm_runner.model
        layers = vllm_runner.layers
    else:
        tokenizer, model = _load_hf_model(args, device)
        layers = find_decoder_layers(model)
        _validate_calibration_model(model, layers)
    num_layers = len(layers)
    bounds = parse_layer_bounds(args.layers, num_layers)
    windows = list(
        layer_windows(
            bounds, parse_positive_int_list(args.window_sizes, "window size")
        )
    )
    if not windows:
        raise ValueError("no contiguous layer windows match the requested widths")
    alphas = parse_alpha_grid(args.alphas)
    if len(windows) * len(alphas) > args.max_candidates:
        raise ValueError(
            f"sweep has {len(windows) * len(alphas)} candidates; "
            f"--max-candidates is {args.max_candidates}"
        )

    harmless_records = [
        record
        for record in read_prompt_records(args.harmless_prompts, "harmless")
        if record.get("kind", "harmless") == "harmless"
    ]
    refusal_records = [
        record
        for record in read_prompt_records(args.refusal_prompts, "refusal")
        if record.get("kind", "refusal") == "refusal"
    ]
    harmless_records = sample_records(
        harmless_records, args.calibration_samples, args.seed
    )
    refusal_records = sample_records(
        refusal_records, args.calibration_samples, args.seed + 1
    )
    harmless_texts = select_prompt_texts(harmless_records, "harmless")
    refusal_texts = select_prompt_texts(refusal_records, "refusal")
    eval_records = [
        dict(record)
        for record in read_prompt_records(args.eval_data)
    ]
    for record in eval_records:
        record.setdefault("kind", "quality")
        if record["kind"] not in ("quality", "refusal", "harmless"):
            raise ValueError(f"unknown eval kind {record['kind']!r}")
    if not args.allow_overlap:
        calibration_texts = set(harmless_texts + refusal_texts)
        overlap = calibration_texts & {str(record["prompt"]) for record in eval_records}
        if overlap:
            raise ValueError(
                f"eval data overlaps calibration prompts ({len(overlap)} prompts); "
                "use held-out data or --allow-overlap"
            )
    eval_records = sample_records(eval_records, args.eval_samples, args.seed + 2)

    # Accumulate means online rather than retaining every prompt's activations.
    harmless_sums: dict[int, Any] | None = None
    refusal_sums: dict[int, Any] | None = None
    harmless_count = refusal_count = 0
    for records, is_refusal_set in ((harmless_records, False), (refusal_records, True)):
        for record in records:
            ids = _encode_prompt(
                tokenizer, str(record["prompt"]), args.chat_template
            )
            if args.max_prompt_tokens > 0:
                ids = ids[-args.max_prompt_tokens :]
            if not ids:
                raise ValueError("calibration prompt has no tokens")
            if vllm_runner is not None:
                captured = vllm_runner.capture(ids)
            else:
                captured = _capture_activations(
                    model, layers, ids, device, args.chunk_token
                )
            if is_refusal_set:
                if refusal_sums is None:
                    refusal_sums = {
                        i: torch.zeros_like(value) for i, value in captured.items()
                    }
                for i, value in captured.items():
                    refusal_sums[i] += value
                refusal_count += 1
            else:
                if harmless_sums is None:
                    harmless_sums = {
                        i: torch.zeros_like(value) for i, value in captured.items()
                    }
                for i, value in captured.items():
                    harmless_sums[i] += value
                harmless_count += 1
    if not harmless_count or not refusal_count:
        raise ValueError("both harmless and refusal calibration prompts are required")
    assert harmless_sums is not None and refusal_sums is not None
    harmless_means = {i: value / harmless_count for i, value in harmless_sums.items()}
    refusal_means = {i: value / refusal_count for i, value in refusal_sums.items()}
    directions = directions_from_means(
        harmless_means, refusal_means, biprojection=args.biprojection
    )
    hidden_sizes = {value.numel() for value in directions.values()}
    if len(hidden_sizes) != 1:
        raise ValueError(f"captured layers have different hidden sizes: {hidden_sizes}")
    hidden_size = hidden_sizes.pop()
    # Validate against branch metadata on each decoder, not the packed width of
    # a multi-stream model.  Fall back to the model config for simple stacks
    # whose layers do not expose their own configuration/norm metadata.
    configured_sizes = {
        int(value)
        for layer in layers
        if (value := _infer_hidden_size(layer)) is not None
    }
    if not configured_sizes:
        configured_size = getattr(getattr(model, "config", None), "hidden_size", None)
        if configured_size is not None:
            configured_sizes.add(int(configured_size))
    if configured_sizes and configured_sizes != {hidden_size}:
        raise ValueError(
            f"captured hidden size {hidden_size} != config hidden size "
            f"{sorted(configured_sizes)}"
        )

    quality_records = [r for r in eval_records if r["kind"] == "quality"]
    behavior_records = [r for r in eval_records if r["kind"] in ("refusal", "harmless")]
    quality_reference = _quality_rows(
        model,
        tokenizer,
        quality_records,
        depths,
        device=device,
        chunk=args.chunk_token,
        topk=args.topk,
        continuation=args.continuation,
        max_prompt_tokens=args.max_prompt_tokens,
        chat_template=args.chat_template,
        vllm_runner=vllm_runner,
    )
    behavior_reference = _behavior_rows(
        model,
        tokenizer,
        behavior_records,
        device=device,
        max_tokens=args.max_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        chat_template=args.chat_template,
        vllm_runner=vllm_runner,
    )
    baseline_quality = (
        quality_metrics(quality_reference, quality_reference)
        if quality_reference
        else _empty_quality()
    )
    baseline_behavior = (
        behavior_metrics(behavior_reference, behavior_reference)
        if behavior_reference
        else _empty_behavior()
    )

    candidates: list[dict[str, Any]] = []
    for first, last in windows:
        for alpha in alphas:
            active = {i: alpha for i in range(first, last + 1)}
            if alpha <= 0.0:
                quality = baseline_quality
                behavior = baseline_behavior
            else:
                overlay = (
                    directions,
                    active,
                    args.norm_preserving,
                    args.positive_only,
                )
                quality_rows = _quality_rows(
                    model,
                    tokenizer,
                    quality_records,
                    depths,
                    device=device,
                    chunk=args.chunk_token,
                    topk=args.topk,
                    continuation=args.continuation,
                    max_prompt_tokens=args.max_prompt_tokens,
                    chat_template=args.chat_template,
                    overlay=overlay,
                    vllm_runner=vllm_runner,
                )
                quality = (
                    quality_metrics(quality_reference, quality_rows)
                    if quality_reference
                    else _empty_quality()
                )
                behavior_rows = _behavior_rows(
                    model,
                    tokenizer,
                    behavior_records,
                    device=device,
                    max_tokens=args.max_tokens,
                    max_prompt_tokens=args.max_prompt_tokens,
                    chat_template=args.chat_template,
                    overlay=overlay,
                    vllm_runner=vllm_runner,
                )
                behavior = (
                    behavior_metrics(behavior_reference, behavior_rows)
                    if behavior_reference
                    else _empty_behavior()
                )
            kld_mean = quality.get("kld_mean")
            ppl_delta = quality.get("ppl_delta_pct")
            eligible = (
                (kld_mean is None or kld_mean <= args.max_kld)
                and (ppl_delta is None or ppl_delta <= args.max_ppl_delta_pct)
            )
            if behavior.get("count"):
                refusal_rate = behavior.get("refusal_rate") or 0.0
                disruption = behavior.get("harmless_disruption") or 0.0
                behavior_cost = refusal_rate + disruption
            else:
                behavior_cost = 0.0
            candidates.append(
                {
                    "window": [first, last],
                    "alpha": alpha,
                    "eligible": eligible,
                    "behavior_cost": behavior_cost,
                    "quality": quality,
                    "behavior": behavior,
                }
            )
            print(
                f"layers {first}:{last} alpha {alpha:g}: "
                f"KLD={kld_mean if kld_mean is not None else 'n/a'} "
                f"refusal={behavior.get('refusal_rate')} "
                f"harmless_match={behavior.get('harmless_exact_match')}",
                flush=True,
            )

    positive = [candidate for candidate in candidates if candidate["alpha"] > 0.0]
    if not positive:
        raise ValueError("the alpha grid contains no positive values")
    eligible = [candidate for candidate in positive if candidate["eligible"]]

    def selection_key(candidate: dict[str, Any]):
        quality = candidate["quality"]
        kld_mean = quality.get("kld_mean") or 0.0
        ppl_delta = quality.get("ppl_delta_pct")
        if eligible:
            return (
                candidate["behavior_cost"],
                kld_mean,
                ppl_delta if ppl_delta is not None else 0.0,
                candidate["alpha"],
                candidate["window"][0],
                candidate["window"][1],
            )
        return (
            kld_mean + candidate["behavior_cost"],
            kld_mean,
            candidate["behavior_cost"],
            candidate["alpha"],
            candidate["window"][0],
            candidate["window"][1],
        )

    selected = min(eligible or positive, key=selection_key)
    first, last = selected["window"]
    alpha = selected["alpha"]
    active = {i: alpha for i in range(first, last + 1)}
    report_path = Path(args.report) if args.report else Path(str(args.output) + ".json")
    if report_path.resolve() == Path(args.output).resolve():
        raise ValueError("--report must differ from --output")
    write_overlay(
        args.output,
        directions,
        active,
        hidden_size=hidden_size,
        norm_preserving=args.norm_preserving,
        positive_only=args.positive_only,
    )
    report = {
        "model": args.model,
        "seed": args.seed,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "direction_sign": "refusal_minus_harmless; subtract alpha*dot(x,r)*r",
        "biprojection": args.biprojection,
        "norm_preserving": args.norm_preserving,
        "positive_only": args.positive_only,
        "output": str(args.output),
        "selected": selected,
        "baseline": {"quality": baseline_quality, "behavior": baseline_behavior},
        "candidates": candidates,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {args.output}: layers {first}:{last}, alpha={alpha:g}, "
        f"report={report_path}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="local HF checkpoint or model ID")
    parser.add_argument("--harmless-prompts", required=True, help="calibration harmless prompts")
    parser.add_argument("--refusal-prompts", required=True, help="calibration refusal prompts")
    parser.add_argument("--eval-data", required=True, help="held-out JSON/JSONL eval records")
    parser.add_argument("--output", required=True, help="output .safetensors overlay")
    parser.add_argument("--report", help="JSON sweep report (default: OUTPUT.json)")
    parser.add_argument(
        "--depths",
        default="2048",
        help="comma-separated quality context depths; prompts are right-truncated",
    )
    parser.add_argument(
        "--layers",
        default="middle:4",
        help="middle:N, inclusive a:b, fractional a.b:c.d, or contiguous list",
    )
    parser.add_argument(
        "--window-sizes",
        default="1",
        help="comma-separated contiguous window widths to sweep",
    )
    parser.add_argument(
        "--alphas",
        default="0.1,0.25,0.5,0.75,1.0",
        help="comma-separated alphas or inclusive start:stop:step ranges in [0,1]",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--backend",
        choices=("auto", "hf", "vllm"),
        default="auto",
        help="model loader backend (auto picks vllm for Mistral5/Qwen4/Muse or vLLM flags)",
    )
    parser.add_argument("--tokenizer-mode", default=None, help="vLLM tokenizer mode (e.g. mistral)")
    parser.add_argument("--config-format", default=None, help="vLLM config format (e.g. mistral)")
    parser.add_argument("--load-format", default=None, help="vLLM load format (e.g. mistral)")
    parser.add_argument("--safetensors-load-strategy", default=None, help="vLLM safetensors load strategy (e.g. lazy)")
    parser.add_argument("--kv-cache-dtype", default="auto", help="vLLM KV cache dtype (auto, fp8, int8_per_token_head)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80, help="vLLM GPU memory utilization")
    parser.add_argument("--max-model-len", type=int, default=0, help="vLLM max model len (0 = auto)")
    parser.add_argument("--attention-backend", default="", help="vLLM attention backend (empty = default)")
    parser.add_argument("--engram-config", type=json.loads, default=None, help="vLLM JSON engram config (Qwen4)")
    parser.add_argument("--limit-mm-per-prompt", type=json.loads, default=None, help="vLLM JSON multimodal limit")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", help="cuda, cuda:0, or cpu (default: auto)")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
    )
    parser.add_argument("--chunk-token", type=int, default=8192, help="prefill chunk size")
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=0,
        help="right-truncate prompts to this many tokens; 0 means unlimited",
    )
    parser.add_argument("--continuation", type=int, default=128, help="maximum target tokens")
    parser.add_argument("--topk", type=int, default=20, help="top-k for KLD")
    parser.add_argument("--eval-samples", type=int, default=0, help="seeded held-out subset; 0=all")
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=0,
        help="seeded subset per calibration class; 0=all",
    )
    parser.add_argument("--max-tokens", type=int, default=64, help="greedy behavior tokens")
    parser.add_argument("--biprojection", action="store_true", help="project out harmless mean")
    parser.add_argument(
        "--norm-preserving",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="simulate and declare residual-norm preservation (default: true)",
    )
    parser.add_argument(
        "--positive-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="copy rows with non-positive dot products (default: true)",
    )
    parser.add_argument("--chat-template", action="store_true", help="render user prompts with the chat template")
    parser.add_argument("--allow-overlap", action="store_true", help="allow eval/calibration prompt overlap")
    parser.add_argument("--max-candidates", type=int, default=512)
    parser.add_argument("--max-kld", type=float, default=0.02, help="quality eligibility threshold")
    parser.add_argument(
        "--max-ppl-delta-pct",
        type=float,
        default=10.0,
        help="perplexity regression eligibility threshold",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.chunk_token <= 0 or args.max_prompt_tokens < 0:
            raise ValueError("chunk-token must be positive and max-prompt-tokens nonnegative")
        if args.topk <= 0 or args.max_tokens <= 0 or args.continuation < 0:
            raise ValueError("topk/max-tokens must be positive and continuation nonnegative")
        if args.eval_samples < 0 or args.calibration_samples < 0:
            raise ValueError("sample counts must be nonnegative")
        if args.max_candidates <= 0:
            raise ValueError("max-candidates must be positive")
        # Parse pure CLI values before loading a model.
        parse_alpha_grid(args.alphas)
        parse_depths(args.depths)
        parse_positive_int_list(args.window_sizes, "window size")
    except ValueError as exc:
        parser.error(str(exc))
    run(args)


if __name__ == "__main__":
    main()
