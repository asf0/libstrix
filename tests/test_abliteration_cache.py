# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests for abliteration overlay compile-cache identity."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
import strix_vllm
import torch
from safetensors.torch import save_file
from strix_vllm import abliteration as ab
from strix_vllm import abliteration_runtime as runtime


def _spec(
    *,
    first_direction: torch.Tensor | None = None,
    first_alpha: float = 1.0,
    norm_preserving: bool = True,
    positive_only: bool = False,
) -> ab.AbliterationSpec:
    if first_direction is None:
        first_direction = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    return ab.AbliterationSpec(
        path=Path("overlay.safetensors"),
        layers={0: first_alpha, 2: 0.5},
        directions={
            0: first_direction,
            2: torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32),
        },
        hidden_size=4,
        norm_preserving=norm_preserving,
        positive_only=positive_only,
    )


@pytest.fixture
def cache_test_env(monkeypatch, tmp_path: Path):
    """Keep cache-key tests independent of the checkout and other switches."""
    for key in list(os.environ):
        if key.startswith("STRIX_"):
            monkeypatch.delenv(key, raising=False)
    package = tmp_path / "cache_package" / "strix_vllm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# cache test package\n")
    monkeypatch.setattr(strix_vllm, "__file__", str(package / "__init__.py"))
    monkeypatch.setattr(strix_vllm, "_strix_build_id", lambda: b"test-build-id")
    monkeypatch.setattr(strix_vllm.importlib.util, "find_spec", lambda name: None)
    # Isolate process-global runtime state between tests.  Change scenarios
    # below deliberately do not reset it between the first and second call.
    monkeypatch.setattr(runtime, "_spec", None)
    monkeypatch.setattr(runtime, "_spec_source", None)


def test_fingerprint_is_stable_and_covers_all_overlay_contents():
    spec = _spec()
    fingerprint = runtime.fingerprint(spec)
    assert len(fingerprint) == 64
    assert runtime.fingerprint(spec.to("cpu")) == fingerprint
    assert runtime.fingerprint(spec) == fingerprint

    changed_direction = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    variants = (
        replace(
            spec,
            directions={0: changed_direction, 2: spec.directions[2]},
        ),
        replace(spec, layers={0: 0.25, 2: 0.5}),
        # This also changes the active-layer mask while retaining layer 2.
        replace(spec, layers={0: 0.0, 2: 0.5}),
        replace(spec, norm_preserving=False),
        replace(spec, positive_only=True),
    )
    assert all(runtime.fingerprint(variant) != fingerprint for variant in variants)


def test_cache_factor_mixes_the_active_overlay_fingerprint(
    cache_test_env, monkeypatch
):
    monkeypatch.setenv("STRIX_ABLITERATION_OVERLAY", "overlay.safetensors")
    monkeypatch.setattr(runtime, "cache_factor_from_env", lambda: "ablate=first")
    first = strix_vllm._cache_factor(True)
    assert strix_vllm._cache_factor(True) == first

    monkeypatch.setattr(runtime, "cache_factor_from_env", lambda: "ablate=second")
    second = strix_vllm._cache_factor(True)
    assert second != first


@pytest.mark.parametrize(
    ("overlay", "disable"),
    [
        (None, None),
        ("   ", None),
        ("missing.safetensors", "abliteration"),
        ("missing.safetensors", "all"),
    ],
)
def test_cache_factor_does_not_load_unset_or_disabled_overlay(
    cache_test_env, monkeypatch, overlay, disable
):
    if overlay is not None:
        monkeypatch.setenv("STRIX_ABLITERATION_OVERLAY", overlay)
    if disable is not None:
        monkeypatch.setenv("STRIX_DISABLE", disable)

    def unexpected_load():
        raise AssertionError("cache-key construction loaded a disabled overlay")

    monkeypatch.setattr(runtime, "cache_factor_from_env", unexpected_load)
    assert strix_vllm._abliteration_cache_factor() == ""
    strix_vllm._cache_factor(True)


def test_cached_spec_is_reused_without_resolving_hf_path(cache_test_env, monkeypatch):
    monkeypatch.setenv(
        "STRIX_ABLITERATION_OVERLAY", "hf://example/overlay/overlay.safetensors"
    )
    monkeypatch.setattr(runtime, "_spec", _spec())

    def unexpected_load(*args, **kwargs):
        raise AssertionError("an already validated spec was resolved again")

    monkeypatch.setattr(runtime, "load_abliteration_from_env", unexpected_load)
    assert strix_vllm._cache_factor(True) == strix_vllm._cache_factor(True)


def _write_overlay(path: Path, direction: torch.Tensor) -> None:
    manifest = {
        "version": "strix_ablate_v1",
        "hook_point": "post_layer",
        "norm_preserving": True,
        "positive_only": False,
        "K": 1,
        "directions": 1,
        "hidden_size": 4,
        "layers": {"0": 1.0},
    }
    save_file(
        {"layer.0.r": direction},
        str(path),
        metadata={"manifest": json.dumps(manifest)},
    )


def test_unchanged_local_overlay_reuses_validated_spec(
    cache_test_env, monkeypatch, tmp_path: Path
):
    overlay = tmp_path / "overlay.safetensors"
    _write_overlay(
        overlay, torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    )
    monkeypatch.setenv("STRIX_ABLITERATION_OVERLAY", str(overlay))
    first = strix_vllm._cache_factor(True)
    validated = runtime._spec

    def unexpected_load(*args, **kwargs):
        raise AssertionError("an unchanged local overlay was resolved again")

    monkeypatch.setattr(runtime, "load_abliteration_from_env", unexpected_load)
    assert strix_vllm._cache_factor(True) == first
    assert runtime._spec is validated


def test_overlay_env_path_change_is_rejected_without_cache_reset(
    cache_test_env, monkeypatch, tmp_path: Path
):
    first_overlay = tmp_path / "first.safetensors"
    second_overlay = tmp_path / "second.safetensors"
    _write_overlay(
        first_overlay, torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    )
    _write_overlay(
        second_overlay, torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    )
    monkeypatch.setenv("STRIX_ABLITERATION_OVERLAY", str(first_overlay))
    strix_vllm._cache_factor(True)
    validated = runtime._spec
    layer = torch.nn.Linear(4, 4, bias=False)
    runtime.bind_layer(layer, validated, 0)

    monkeypatch.setenv("STRIX_ABLITERATION_OVERLAY", str(second_overlay))
    with pytest.raises(RuntimeError, match="restart the process"):
        strix_vllm._cache_factor(True)
    assert runtime._spec is validated
    # The old binding is not silently paired with a new key: the call above
    # raised before returning one.
    assert runtime.has_bound_projection(layer)


def test_same_path_overlay_edit_is_rejected_without_cache_reset(
    cache_test_env, monkeypatch, tmp_path: Path
):
    overlay = tmp_path / "overlay.safetensors"
    _write_overlay(
        overlay, torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    )
    monkeypatch.setenv("STRIX_ABLITERATION_OVERLAY", str(overlay))
    strix_vllm._cache_factor(True)
    validated = runtime._spec
    layer = torch.nn.Linear(4, 4, bias=False)
    runtime.bind_layer(layer, validated, 0)

    # No _spec reset: a same-path rewrite must not leave a stale fingerprint
    # paired with the already validated process spec and any bound layers.
    _write_overlay(
        overlay, torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    )
    with pytest.raises(RuntimeError, match="restart the process"):
        strix_vllm._cache_factor(True)
    assert runtime._spec is validated
    assert runtime.has_bound_projection(layer)


@pytest.mark.parametrize("disable", [False, True])
def test_disable_or_unset_after_validation_is_rejected_without_cache_reset(
    cache_test_env, monkeypatch, tmp_path: Path, disable: bool
):
    overlay = tmp_path / "overlay.safetensors"
    _write_overlay(
        overlay, torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    )
    monkeypatch.setenv("STRIX_ABLITERATION_OVERLAY", str(overlay))
    strix_vllm._cache_factor(True)
    validated = runtime._spec

    if disable:
        monkeypatch.setenv("STRIX_DISABLE", "abliteration")
    else:
        monkeypatch.delenv("STRIX_ABLITERATION_OVERLAY")
    with pytest.raises(RuntimeError, match="restart the process"):
        strix_vllm._cache_factor(True)
    assert runtime._spec is validated
