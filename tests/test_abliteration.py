# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests for the v1 abliteration overlay loader and validator."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from strix_vllm import abliteration as ab


def _unit(d: int = 4) -> torch.Tensor:
    tensor = torch.zeros(d, dtype=torch.float32)
    tensor[0] = 1.0
    return tensor


def _manifest() -> dict:
    return {
        "version": "strix_ablate_v1",
        "hook_point": "post_layer",
        "norm_preserving": True,
        "positive_only": False,
        "K": 1,
        "directions": 1,
        "hidden_size": 4,
        "layers": {"0": 1.0, "2": 0.5},
    }


def _tensors() -> dict[str, torch.Tensor]:
    return {"layer.0.r": _unit(), "layer.2.r": _unit()}


def _write_overlay(
    path: Path,
    *,
    manifest: dict | None = None,
    tensors: dict[str, torch.Tensor] | None = None,
    raw_manifest: str | None = None,
    include_metadata: bool = True,
) -> Path:
    if manifest is None:
        manifest = _manifest()
    if tensors is None:
        tensors = _tensors()
    metadata = None
    if include_metadata:
        metadata = {
            "manifest": raw_manifest
            if raw_manifest is not None
            else json.dumps(manifest)
        }
    save_file(tensors, str(path), metadata=metadata)
    return path


def test_valid_metadata_and_spec(tmp_path: Path):
    path = _write_overlay(tmp_path / "valid.safetensors")
    spec = ab.parse_abliteration_overlay(path)

    assert spec.path == path
    assert spec.version == "strix_ablate_v1"
    assert spec.hook_point == "post_layer"
    assert spec.k == 1
    assert spec.direction_count == 1
    assert spec.hidden_size == 4
    assert spec.norm_preserving is True
    assert spec.positive_only is False
    assert spec.layers == {0: 1.0, 2: 0.5}
    assert set(spec.directions) == {0, 2}
    assert all(t.dtype == torch.float32 for t in spec.directions.values())
    assert all(t.device.type == "cpu" for t in spec.directions.values())
    assert spec.active_layers == (0, 2)
    assert spec.active_alphas == {0: 1.0, 2: 0.5}
    assert set(spec.active_directions) == {0, 2}
    assert spec.active_layer_mask == 0b101
    assert len(spec.active_layer_hash) == 64


def test_calibrator_style_layer_entries(tmp_path: Path):
    manifest = _manifest()
    manifest["layers"] = {
        "0": {"alpha": 1.0},
        "2": {"alpha": 0.5},
    }
    path = _write_overlay(tmp_path / "calibrator-style.safetensors", manifest=manifest)

    spec = ab.parse_abliteration_overlay(path)
    assert spec.layers == {0: 1.0, 2: 0.5}
    assert spec.active_alphas == {0: 1.0, 2: 0.5}


def test_optional_directions_and_hidden_size_are_inferred(tmp_path: Path):
    manifest = _manifest()
    manifest.pop("directions")
    manifest.pop("hidden_size")
    path = _write_overlay(tmp_path / "inferred.safetensors", manifest=manifest)

    spec = ab.parse_abliteration_overlay(path)
    assert spec.direction_count == 1
    assert spec.hidden_size == 4


def test_layer_entry_list_form_and_zero_alpha(tmp_path: Path):
    manifest = _manifest()
    manifest["layers"] = [
        {"layer": 2, "alpha": 0.5},
        {"index": 0, "alpha": 0.0},
    ]
    path = _write_overlay(tmp_path / "list.safetensors", manifest=manifest)

    spec = ab.parse_abliteration_overlay(path)
    assert spec.layers == {0: 0.0, 2: 0.5}
    assert set(spec.directions) == {0, 2}, "zero-alpha tensors are still validated"
    assert spec.active_layers == (2,)
    assert spec.active_alphas == {2: 0.5}
    assert spec.active_layer_mask == 0b100


def test_local_and_premounted_hf_path_resolution(tmp_path: Path, monkeypatch):
    local = _write_overlay(tmp_path / "local.safetensors")
    spec = ab.parse_abliteration_overlay(str(local), env_name="STRIX_TEST_ABLITERATION")
    assert spec.path == local

    hf_local = _write_overlay(tmp_path / "hf.safetensors")
    monkeypatch.setenv("STRIX_OVERLAY_DIR", str(tmp_path))
    spec = ab.parse_abliteration_overlay(
        "hf://example/org/hf.safetensors",
        env_name="STRIX_TEST_ABLITERATION",
    )
    assert spec.path == hf_local

    with pytest.raises(FileNotFoundError, match="STRIX_TEST_ABLITERATION"):
        ab.parse_abliteration_overlay(
            tmp_path / "missing.safetensors",
            env_name="STRIX_TEST_ABLITERATION",
        )


def test_active_layer_hash_is_deterministic_and_active_set_sensitive(tmp_path: Path):
    first = ab.parse_abliteration_overlay(
        _write_overlay(tmp_path / "first.safetensors")
    )
    second = ab.parse_abliteration_overlay(
        _write_overlay(tmp_path / "second.safetensors")
    )
    assert first.active_layer_hash == second.active_layer_hash
    assert first.active_layer_mask == second.active_layer_mask == 0b101

    changed_manifest = _manifest()
    changed_manifest["layers"]["0"] = 0.0
    changed = ab.parse_abliteration_overlay(
        _write_overlay(tmp_path / "changed.safetensors", manifest=changed_manifest)
    )
    assert changed.active_layer_hash != first.active_layer_hash
    assert changed.active_layer_mask == 0b100


def test_load_time_device_placement_does_not_mutate_original(tmp_path: Path):
    path = _write_overlay(tmp_path / "device.safetensors")
    original = ab.parse_abliteration_overlay(path)
    moved = original.to(torch.device("cpu"))

    assert moved is not original
    assert moved.path == original.path
    assert moved.active_layer_hash == original.active_layer_hash
    for index, tensor in moved.directions.items():
        assert tensor.device.type == "cpu"
        torch.testing.assert_close(tensor, original.directions[index])

    loaded = ab.load_abliteration_overlay(path, device="cpu")
    assert loaded is not None
    assert all(t.device.type == "cpu" for t in loaded.directions.values())


@pytest.mark.parametrize(
    "field",
    ["version", "hook_point", "norm_preserving", "positive_only", "K", "layers"],
)
def test_required_manifest_fields(tmp_path: Path, field: str):
    manifest = _manifest()
    manifest.pop(field)
    path = _write_overlay(tmp_path / f"missing-{field}.safetensors", manifest=manifest)
    with pytest.raises(ValueError, match=field):
        ab.parse_abliteration_overlay(path)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("version", "strix_ablate_v2", "version"),
        ("hook_point", "pre_layer", "hook_point"),
        ("norm_preserving", 1, "norm_preserving"),
        ("positive_only", "false", "positive_only"),
        ("K", 2, "K"),
        ("K", True, "K"),
        ("directions", 2, "directions"),
        ("directions", "1", "directions"),
        ("hidden_size", 0, "hidden_size"),
        ("hidden_size", 4.0, "hidden_size"),
        ("hidden_size", None, "hidden_size"),
    ],
)
def test_invalid_manifest_fields(tmp_path: Path, field: str, value: object, match: str):
    manifest = _manifest()
    manifest[field] = value
    path = _write_overlay(tmp_path / f"bad-{field}.safetensors", manifest=manifest)
    with pytest.raises(ValueError, match=match):
        ab.parse_abliteration_overlay(path)


def test_missing_malformed_and_non_object_manifest(tmp_path: Path):
    missing = _write_overlay(
        tmp_path / "no-metadata.safetensors", include_metadata=False
    )
    with pytest.raises(ValueError, match="manifest"):
        ab.parse_abliteration_overlay(missing)

    malformed = _write_overlay(
        tmp_path / "malformed.safetensors", raw_manifest="{not json"
    )
    with pytest.raises(ValueError, match="JSON"):
        ab.parse_abliteration_overlay(malformed)

    non_object = _write_overlay(tmp_path / "array.safetensors", raw_manifest="[]")
    with pytest.raises(ValueError, match="JSON object"):
        ab.parse_abliteration_overlay(non_object)


def test_duplicate_json_keys_are_rejected(tmp_path: Path):
    raw = json.dumps(_manifest()).replace("{", '{"version": "strix_ablate_v1",', 1)
    path = _write_overlay(tmp_path / "duplicate-json.safetensors", raw_manifest=raw)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        ab.parse_abliteration_overlay(path)


@pytest.mark.parametrize(
    ("layers", "match"),
    [
        ({"-1": 1.0}, "nonnegative"),
        ({"not-a-layer": 1.0}, "invalid layer index"),
        ({"0": 1.0, "00": 0.5}, "duplicate"),
        ([{"index": -1, "alpha": 1.0}], "nonnegative"),
        ([{"index": True, "alpha": 1.0}], "invalid layer index"),
        ([{"index": 0, "alpha": 1.0}, {"layer": 0, "alpha": 0.5}], "duplicate"),
        ([{"index": 0}], "missing alpha"),
        ([{"alpha": 1.0}], "exactly one"),
        ([{"index": 0, "layer": 0, "alpha": 1.0}], "exactly one"),
        ([0], "expected an object"),
        ("0", "object or a list"),
    ],
)
def test_invalid_layers(tmp_path: Path, layers: object, match: str):
    manifest = _manifest()
    manifest["layers"] = layers
    path = _write_overlay(tmp_path / "bad-layers.safetensors", manifest=manifest)
    with pytest.raises(ValueError, match=match):
        ab.parse_abliteration_overlay(path)


@pytest.mark.parametrize(
    "alpha", [-0.01, 1.01, float("nan"), float("inf"), "0.5", True]
)
def test_invalid_alpha(tmp_path: Path, alpha: object):
    manifest = _manifest()
    manifest["layers"] = {"0": alpha}
    path = _write_overlay(tmp_path / "bad-alpha.safetensors", manifest=manifest)
    with pytest.raises(ValueError, match="alpha"):
        ab.parse_abliteration_overlay(path)


def test_layer_tensor_correspondence_and_names(tmp_path: Path):
    manifest = _manifest()
    manifest["layers"] = {"1": 1.0}
    mismatch = _write_overlay(tmp_path / "mismatch.safetensors", manifest=manifest)
    with pytest.raises(ValueError, match="layer/tensor mismatch"):
        ab.parse_abliteration_overlay(mismatch)

    bad_name = _write_overlay(
        tmp_path / "bad-name.safetensors",
        tensors={"layer.0.r": _unit(), "layer.2.q": _unit()},
    )
    with pytest.raises(ValueError, match="invalid abliteration tensor name"):
        ab.parse_abliteration_overlay(bad_name)

    single_manifest = _manifest()
    single_manifest["layers"] = {"0": 1.0}
    duplicate = _write_overlay(
        tmp_path / "duplicate-tensor.safetensors",
        manifest=single_manifest,
        tensors={"layer.0.r": _unit(), "layer.00.r": _unit()},
    )
    with pytest.raises(ValueError, match="duplicate layer index"):
        ab.parse_abliteration_overlay(duplicate)


@pytest.mark.parametrize(
    "tensor",
    [
        _unit().to(torch.float16),
        _unit().reshape(2, 2),
        _unit().reshape(4, 1),
        torch.tensor(1.0, dtype=torch.float32),
    ],
    ids=["fp16", "matrix", "column", "scalar"],
)
def test_invalid_dtype_and_shape(tmp_path: Path, tensor: torch.Tensor):
    manifest = _manifest()
    manifest["layers"] = {"0": 1.0}
    path = _write_overlay(
        tmp_path / "bad-tensor.safetensors",
        manifest=manifest,
        tensors={"layer.0.r": tensor},
    )
    with pytest.raises(ValueError, match="FP32|shape"):
        ab.parse_abliteration_overlay(path)


def test_all_layers_must_have_same_hidden_size(tmp_path: Path):
    manifest = _manifest()
    manifest.pop("hidden_size")
    path = _write_overlay(
        tmp_path / "different-d.safetensors",
        manifest=manifest,
        tensors={"layer.0.r": _unit(4), "layer.2.r": _unit(8)},
    )
    with pytest.raises(ValueError, match="same hidden size"):
        ab.parse_abliteration_overlay(path)


def test_manifest_hidden_size_must_match_tensors(tmp_path: Path):
    manifest = _manifest()
    manifest["hidden_size"] = 8
    path = _write_overlay(tmp_path / "wrong-d.safetensors", manifest=manifest)
    with pytest.raises(ValueError, match="expected D=8"):
        ab.parse_abliteration_overlay(path)


@pytest.mark.parametrize("tensor", [torch.zeros(4), 2.0 * _unit()])
def test_non_unit_norm_is_rejected(tmp_path: Path, tensor: torch.Tensor):
    manifest = _manifest()
    manifest["layers"] = {"0": 1.0}
    path = _write_overlay(
        tmp_path / "bad-norm.safetensors",
        manifest=manifest,
        tensors={"layer.0.r": tensor},
    )
    with pytest.raises(ValueError, match="unit L2 norm"):
        ab.parse_abliteration_overlay(path)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_direction_is_rejected(tmp_path: Path, value: float):
    manifest = _manifest()
    manifest["layers"] = {"0": 1.0}
    path = _write_overlay(
        tmp_path / "nonfinite.safetensors",
        manifest=manifest,
        tensors={"layer.0.r": torch.full((4,), value)},
    )
    with pytest.raises(ValueError, match="non-finite"):
        ab.parse_abliteration_overlay(path)


def test_over_one_mib_but_below_64_mb_is_accepted(tmp_path: Path):
    width = 300_000
    manifest = _manifest()
    manifest["layers"] = {"0": 1.0}
    manifest["hidden_size"] = width
    path = _write_overlay(
        tmp_path / "large-valid.safetensors",
        manifest=manifest,
        tensors={"layer.0.r": _unit(width)},
    )
    assert 1024 * 1024 < path.stat().st_size < ab.MAX_FILE_SIZE

    spec = ab.parse_abliteration_overlay(path)
    assert spec.hidden_size == width
    assert spec.directions[0].shape == (width,)


def test_over_64_mb_is_rejected_before_safetensors_parsing(tmp_path: Path):
    path = _write_overlay(tmp_path / "too-large.safetensors")
    with path.open("r+b") as handle:
        handle.truncate(ab.MAX_FILE_SIZE + 1)

    with pytest.raises(ValueError, match="64 MB"):
        ab.parse_abliteration_overlay(path)


@pytest.mark.parametrize("disable_value", ["abliteration", "all"])
def test_disabled_loading_but_not_parsing(
    tmp_path: Path, monkeypatch, disable_value: str
):
    monkeypatch.setenv("STRIX_DISABLE", disable_value)
    monkeypatch.setenv("STRIX_TEST_ABLITERATION", str(tmp_path / "missing"))
    assert ab.load_abliteration_overlay(tmp_path / "also-missing") is None
    assert ab.load_abliteration_from_env(env_name="STRIX_TEST_ABLITERATION") is None

    path = _write_overlay(tmp_path / "parse-anyway.safetensors")
    spec = ab.parse_abliteration_overlay(path)
    assert spec.active_layers == (0, 2)


def test_from_env_unset_is_noop(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.delenv("STRIX_TEST_ABLITERATION", raising=False)
    assert ab.load_abliteration_from_env(env_name="STRIX_TEST_ABLITERATION") is None


def test_parse_manifest_helper_is_independently_testable():
    manifest = copy.deepcopy(_manifest())
    parsed = ab.parse_manifest(json.dumps(manifest))
    assert parsed.layers == {0: 1.0, 2: 0.5}
    assert parsed.hidden_size == 4
    assert parsed.direction_count == 1

    manifest["K"] = 2
    with pytest.raises(ValueError, match="K"):
        ab.parse_manifest(manifest)
