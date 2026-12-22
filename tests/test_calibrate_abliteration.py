# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests for offline abliteration direction and overlay helpers."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from bench.model import calibrate_abliteration as calibrate


def test_extract_directions_means_and_biprojection():
    harmless = {0: [torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0])]}
    refusal = {0: [torch.tensor([2.0, 1.0]), torch.tensor([2.0, 1.0])]}

    plain = calibrate.extract_directions(harmless, refusal)[0]
    assert plain.dtype == torch.float32
    assert plain.device.type == "cpu"
    assert plain.is_contiguous()
    assert torch.allclose(plain, torch.tensor([1.0, 1.0]) / math.sqrt(2.0))
    assert torch.isclose(torch.linalg.vector_norm(plain), torch.tensor(1.0))

    projected = calibrate.extract_directions(
        harmless, refusal, biprojection=True
    )[0]
    assert torch.allclose(projected, torch.tensor([0.0, 1.0]))


def test_extract_directions_rejects_zero_difference():
    vectors = {0: [torch.tensor([1.0, 2.0])]}
    with pytest.raises(ValueError, match="zero norm"):
        calibrate.extract_directions(vectors, vectors)


def test_apply_direction_matches_projection_gate_and_norm_preservation():
    direction = torch.tensor([1.0, 0.0])
    hidden = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    updated = calibrate.apply_direction(
        hidden, direction, 0.5, norm_preserving=False, positive_only=True
    )
    assert torch.allclose(updated, torch.tensor([[0.5, 0.0], [-1.0, 0.0]]))

    preserved = calibrate.apply_direction(
        hidden[:1], direction, 0.5, norm_preserving=True, positive_only=True
    )
    assert torch.allclose(preserved, hidden[:1], atol=1e-6)

    zero = torch.zeros(2, 2)
    degenerate = calibrate.apply_direction(
        zero,
        direction,
        1.0,
        norm_preserving=True,
        positive_only=False,
    )
    assert torch.isfinite(degenerate).all()
    assert torch.equal(degenerate, zero)
    aligned = torch.tensor([[1.0, 0.0]])
    collapsed = calibrate.apply_direction(
        aligned,
        direction,
        1.0,
        norm_preserving=True,
        positive_only=False,
    )
    assert torch.isfinite(collapsed).all()
    assert torch.equal(collapsed, torch.zeros_like(collapsed))
    copied = calibrate.apply_direction(
        hidden[1:],
        direction,
        0.5,
        norm_preserving=True,
        positive_only=True,
    )
    assert torch.equal(copied, hidden[1:])


def test_apply_direction_zero_alpha_is_bitwise_identity():
    hidden = torch.tensor(
        [[float("inf"), -0.0], [float("nan"), 1.0]], dtype=torch.float32
    )
    updated = calibrate.apply_direction(
        hidden,
        torch.tensor([1.0, 0.0]),
        0.0,
        norm_preserving=True,
        positive_only=False,
    )
    assert updated is not hidden
    assert torch.equal(updated.view(torch.int32), hidden.view(torch.int32))


def test_apply_direction_uses_actual_near_unit_direction_norm():
    direction = torch.tensor([math.sqrt(0.9999), 0.0])
    hidden = torch.tensor([[1.0, 0.0]])
    updated = calibrate.apply_direction(
        hidden,
        direction,
        0.5,
        norm_preserving=True,
        positive_only=False,
    )
    assert torch.isfinite(updated).all()
    assert torch.linalg.vector_norm(updated[0]) == pytest.approx(1.0, abs=1e-5)


def test_apply_direction_projects_each_wide_residual_branch():
    hidden = torch.tensor(
        [[1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 2.0, 0.0]]
    )
    direction = torch.tensor([1.0, 0.0])
    updated = calibrate.apply_direction(
        hidden,
        direction,
        0.5,
        norm_preserving=False,
        positive_only=True,
    )
    expected = torch.tensor(
        [[0.5, 0.0, 0.0, 1.0, -1.0, 0.0, 1.0, 0.0]]
    )
    assert updated.shape == hidden.shape
    assert torch.allclose(updated, expected)
    preserved = calibrate.apply_direction(
        hidden,
        direction,
        0.5,
        norm_preserving=True,
        positive_only=False,
    )
    branch_norms = torch.linalg.vector_norm(
        preserved.reshape(1, 4, 2), dim=-1
    )
    original_norms = torch.linalg.vector_norm(
        hidden.reshape(1, 4, 2), dim=-1
    )
    assert torch.allclose(branch_norms, original_norms, atol=1e-6)
    with pytest.raises(ValueError, match="not divisible"):
        calibrate.apply_direction(
            torch.ones(1, 3),
            direction,
            0.5,
            norm_preserving=False,
        )


def test_last_token_vector_accepts_standard_and_wide_shapes():
    standard = torch.arange(12).reshape(1, 3, 4)
    assert torch.equal(
        calibrate._last_token_vector(standard), standard[0, -1]
    )
    wide = torch.arange(16).reshape(1, 2, 8)
    assert torch.equal(calibrate._last_token_vector(wide), wide[0, -1])
    with pytest.raises(ValueError, match="single prompt"):
        calibrate._last_token_vector(torch.ones(2, 3, 4))


def test_write_overlay_contract_and_positive_filter(tmp_path):
    output = tmp_path / "overlay.safetensors"
    directions = {
        0: torch.tensor([3.0, 4.0]),
        1: torch.tensor([0.0, 2.0]),
        2: torch.tensor([1.0, 0.0]),
    }
    manifest = calibrate.write_overlay(
        output,
        directions,
        {0: 0.5, 1: 0.0, 2: 0.0},
        hidden_size=2,
    )

    assert manifest["version"] == "strix_ablate_v1"
    assert manifest["hook_point"] == "post_layer"
    assert manifest["norm_preserving"] is True
    assert manifest["positive_only"] is True
    assert manifest["K"] == 1
    assert manifest["directions"] == 1
    assert manifest["hidden_size"] == 2
    assert manifest["layers"] == {"0": {"alpha": 0.5}}

    tensors = load_file(str(output))
    assert set(tensors) == {"layer.0.r"}
    assert tensors["layer.0.r"].dtype == torch.float32
    assert tensors["layer.0.r"].shape == (2,)
    assert tensors["layer.0.r"].is_contiguous()
    assert torch.allclose(tensors["layer.0.r"], torch.tensor([0.6, 0.8]))
    assert torch.isclose(torch.linalg.vector_norm(tensors["layer.0.r"]), torch.tensor(1.0))
    with safe_open(str(output), framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    assert metadata is not None
    assert json.loads(metadata["manifest"]) == manifest
    assert output.stat().st_size <= calibrate.MAX_OUTPUT_BYTES


def test_write_overlay_enforces_cap_without_leaving_output(tmp_path, monkeypatch):
    output = tmp_path / "too-big.safetensors"
    monkeypatch.setattr(calibrate, "MAX_OUTPUT_BYTES", 8)
    with pytest.raises(ValueError, match="maximum"):
        calibrate.write_overlay(
            output,
            {0: torch.tensor([1.0, 0.0])},
            {0: 1.0},
            hidden_size=2,
        )
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


def test_negative_alpha_is_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        calibrate.build_manifest(2, {0: -0.25})
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        calibrate.write_overlay(
            tmp_path / "negative.safetensors",
            {0: torch.tensor([1.0, 0.0])},
            {0: -0.25},
            hidden_size=2,
        )


def test_layer_windows_and_alpha_grid():
    assert calibrate.parse_layer_bounds("2:4", 8) == (2, 4)
    assert calibrate.parse_layer_bounds("0.25:0.75", 16) == (4, 11)
    assert calibrate.parse_layer_bounds("middle:4", 10) == (3, 6)
    windows = list(calibrate.layer_windows((2, 4), [1, 2]))
    assert windows == [(2, 2), (3, 3), (4, 4), (2, 3), (3, 4)]
    assert calibrate.parse_alpha_grid("0.2,0.1:0.3:0.1") == [0.1, 0.2, 0.3]
    with pytest.raises(ValueError):
        calibrate.parse_layer_bounds("1,3", 8)
    with pytest.raises(ValueError):
        calibrate.parse_alpha_grid("1.2")


def test_kld_and_prompt_reading(tmp_path):
    distribution = {0: math.log(0.75), 1: math.log(0.25)}
    assert calibrate.kld(distribution, distribution) == pytest.approx(0.0)
    assert calibrate.kld(distribution, {0: math.log(0.5), 1: math.log(0.5)}) > 0.0

    path = tmp_path / "prompts.jsonl"
    path.write_text(
        '{"prompt": "one", "kind": "harmless"}\n'
        '{"prompt": "two", "kind": "refusal"}\n',
        encoding="utf-8",
    )
    records = calibrate.read_prompt_records(path)
    assert calibrate.select_prompt_texts(records, "harmless") == ["one"]
    assert calibrate.select_prompt_texts(records, "refusal") == ["two"]


class _HC(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=2, hc_count=4)
        self.calls = 0

    def combine(self, hidden, block_output, injection):
        self.calls += 1
        return (
            hidden
            + block_output.repeat(1, 4)
            + injection.float().repeat(1, 2).to(hidden.dtype)
        )


class _Qwen4LikeLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=2, hc_count=4)
        self.mlp_hyper_connection = _HC()

    def forward(self, hidden, block_output, injection, aux=None):
        if aux is None:
            return hidden, block_output, injection
        return hidden, block_output, injection, aux


class _WideResidualLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=2, num_residual_streams=2)
        self.attention_wide_residual = SimpleNamespace(num_residuals=2)
        self.ffn_wide_residual = SimpleNamespace(num_residuals=2)
        self.input_layernorm = torch.nn.LayerNorm(2)

    def forward(self, residual_streams):
        return residual_streams


def test_qwen4_delayed_tuple_projects_full_hc_state_and_preserves_aux():
    layer = _Qwen4LikeLayer()
    hidden = torch.zeros(2, 8)
    block_output = torch.ones(2, 2)
    injection = torch.zeros(2, 4)
    aux = torch.tensor([9.0])
    direction = torch.tensor([1.0, 0.0])

    captured = {0: []}
    with calibrate._capture_context([layer], captured):
        original = layer(hidden, block_output, injection, aux)
    assert original[1] is block_output and original[2] is injection
    combined = layer.mlp_hyper_connection.combine(hidden, block_output, injection)
    expected_capture = combined[-1].reshape(4, 2).mean(dim=0)
    assert torch.allclose(captured[0][0], expected_capture)

    with calibrate._candidate_context(
        [layer],
        {0: direction},
        {0: 0.5},
        norm_preserving=False,
        positive_only=False,
    ):
        result = layer(hidden, block_output, injection, aux)
        expected = calibrate.apply_direction(
            combined,
            direction,
            0.5,
            norm_preserving=False,
            positive_only=False,
        )
        assert torch.allclose(result[0], expected)
        assert result[1] is None and result[2] is None
        assert result[3] is aux
        # Deepstack may unconditionally call combine after the cleared result.
        assert layer.mlp_hyper_connection.combine(
            result[0], result[1], result[2]
        ) is result[0]
    assert not hasattr(layer.mlp_hyper_connection, calibrate._HC_CLEARED)


def test_qwen4_cleared_tuple_is_not_combined_again():
    layer = _Qwen4LikeLayer()
    hidden = torch.tensor(
        [[1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 2.0, 0.0]]
    )
    cleared = (hidden, None, None)
    layer.forward = lambda: cleared
    direction = torch.tensor([1.0, 0.0])
    expected = calibrate.apply_direction(
        hidden,
        direction,
        0.5,
        norm_preserving=False,
        positive_only=False,
    )
    with calibrate._candidate_context(
        [layer],
        {0: direction},
        {0: 0.5},
        norm_preserving=False,
        positive_only=False,
    ):
        result = layer()
        assert layer.mlp_hyper_connection.combine(
            result[0], result[1], result[2]
        ) is result[0]
    assert layer.mlp_hyper_connection.calls == 0
    assert result[1] is None and result[2] is None
    assert torch.allclose(result[0], expected)


def test_mistral5_wide_capture_and_projection_require_full_write():
    layer = _WideResidualLayer()
    wide = torch.tensor([[1.0, 0.0, 0.0, 1.0], [2.0, 0.0, 0.0, 2.0]])
    direction = torch.tensor([1.0, 0.0])
    captured = {0: []}
    with calibrate._capture_context([layer], captured):
        layer(wide)
    assert torch.allclose(captured[0][0], torch.tensor([1.0, 1.0]))

    with calibrate._candidate_context(
        [layer],
        {0: direction},
        {0: 0.5},
        norm_preserving=False,
        positive_only=False,
    ):
        projected = layer(wide)
    expected = calibrate.apply_direction(
        wide, direction, 0.5, norm_preserving=False, positive_only=False
    )
    assert torch.allclose(projected, expected)

    with pytest.raises(ValueError, match="fully written"):
        calibrate._capture_vector(layer, wide[:, :2])


def test_muse_hf_bare_tensor_is_full_post_layer_but_deferred_pair_is_rejected():
    class MuseLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = torch.nn.LayerNorm(2)
            self.post_attention_layernorm = torch.nn.LayerNorm(2)
            self.pre_feedforward_layernorm = torch.nn.LayerNorm(2)
            self.post_feedforward_layernorm = torch.nn.LayerNorm(2)

        def forward(self, hidden, residual=None):
            return hidden if residual is None else (hidden, residual)

    layer = MuseLayer()
    hidden = torch.tensor([[1.0, 0.0], [2.0, 0.0]])
    assert calibrate._capture_vector(layer, hidden).shape == (2,)
    layer.h_post = hidden
    layer.res_mid = hidden
    with pytest.raises(ValueError, match="stock eager"):
        calibrate._capture_vector(layer, (hidden, hidden))
    with pytest.raises(ValueError, match="stock eager"):
        calibrate._capture_vector(layer, hidden)


def test_unknown_wide_tensor_and_reduced_mistral_mapping_are_rejected():
    class StandardLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=2)
            self.input_layernorm = torch.nn.LayerNorm(2)

        def forward(self, hidden):
            return hidden

    with pytest.raises(ValueError, match="unsupported multi-stream"):
        calibrate._capture_vector(StandardLayer(), torch.ones(1, 4))
    with pytest.raises(ValueError, match="fully written"):
        calibrate._capture_vector(
            _WideResidualLayer(), {"hidden_states": torch.ones(1, 2)}
        )


def test_mistral5_pending_metadata_is_rejected_even_with_a_tensor_output():
    layer = _WideResidualLayer()
    layer.pending = torch.zeros(1, 2)
    with pytest.raises(ValueError, match="deferred writes"):
        calibrate._capture_vector(layer, torch.ones(1, 4))


def test_candidate_context_rejects_invalid_indices_and_alphas_before_hooking():
    layer = _WideResidualLayer()
    direction = torch.tensor([1.0, 0.0])
    with pytest.raises(ValueError, match="duplicate"):
        with calibrate._candidate_context(
            [layer],
            {0: direction},
            {0: 0.5, "0": 0.25},
            norm_preserving=False,
        ):
            pass
    with pytest.raises(ValueError, match="outside the model"):
        with calibrate._candidate_context(
            [layer], {1: direction}, {1: 0.5}, norm_preserving=False
        ):
            pass
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        with calibrate._candidate_context(
            [layer], {0: direction}, {0: float("nan")}, norm_preserving=False
        ):
            pass


def test_alpha_grid_rejects_overflow_and_preserves_small_positive_values():
    for spec in (
        "0:inf:0.1",
        "0:nan:0.1",
        "0:1:nan",
        "0:1:inf",
        "0:1e308:1e-308",
        "0:1:1e-13",
    ):
        with pytest.raises(ValueError):
            calibrate.parse_alpha_grid(spec)

    tiny = 1e-13
    meaningful = 0.1234567890123
    assert calibrate.parse_alpha_grid(f"0,{tiny}") == [0.0, tiny]
    assert calibrate.parse_alpha_grid(str(meaningful)) == [meaningful]
    assert calibrate.parse_alpha_grid("0.1,0.1:0.3:0.1") == [0.1, 0.2, 0.3]


def test_apply_direction_rejects_non_unit_or_non_finite_directions():
    hidden = torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16)
    for direction in (
        torch.tensor([]),
        torch.tensor([0.0, 0.0]),
        torch.tensor([2.0, 0.0]),
        torch.tensor([1.0, 1.0]),
        torch.tensor([float("nan"), 0.0]),
        torch.tensor([float("inf"), 0.0]),
        torch.tensor([1.0 + 1.0j, 0.0]),
    ):
        with pytest.raises(ValueError):
            calibrate.apply_direction(
                hidden,
                direction,
                0.5,
                norm_preserving=True,
                positive_only=False,
            )

    updated = calibrate.apply_direction(
        hidden,
        torch.tensor([1.0, 0.0]),
        0.5,
        norm_preserving=False,
        positive_only=False,
    )
    assert updated.dtype == torch.bfloat16
    assert torch.allclose(updated.float(), torch.tensor([[0.5, 0.0]]))


def test_mapping_validation_covers_standard_mistral_and_hc_forms():
    standard = torch.nn.Module()
    standard.config = SimpleNamespace(hidden_size=2)
    hidden = torch.ones(1, 2)
    for key in ("residual", "pending", "block_output", "full_post"):
        with pytest.raises(ValueError, match="unsupported multi-stream"):
            calibrate._materialize_post_layer(
                standard, {"last_hidden_state": hidden, key: None}
            )

    mistral = _WideResidualLayer()
    wide = torch.tensor([[1.0, 0.0, 0.0, 1.0], [2.0, 0.0, 0.0, 2.0]])
    materialized, layout, pending = calibrate._materialize_post_layer(
        mistral, {"hidden_states": wide}
    )
    assert materialized is wide
    assert layout == "mistral5" and not pending
    with pytest.raises(ValueError, match="fully written"):
        calibrate._materialize_post_layer(
            mistral, {"hidden_states": wide[:, :2]}
        )
    with pytest.raises(ValueError, match="fully written"):
        calibrate._materialize_post_layer(
            mistral, {"hidden_states": wide, "pending": None}
        )

    hc_layer = _Qwen4LikeLayer()
    hc_hidden = torch.zeros(2, 8)
    for extra in ({"residual": hc_hidden}, {"pending": None}, {"res_mid": hc_hidden}):
        with pytest.raises(ValueError, match="ambiguous"):
            calibrate._materialize_post_layer(
                hc_layer, {"hidden_states": hc_hidden, **extra}
            )

    block = torch.ones(2, 2)
    injection = torch.zeros(2, 4)
    combined, layout, pending = calibrate._materialize_post_layer(
        hc_layer,
        {
            "hidden_states": hc_hidden,
            "block_output": block,
            "injection": injection,
        },
    )
    assert combined.shape == hc_hidden.shape
    assert layout == "qwen4" and pending
    cleared, layout, pending = calibrate._materialize_post_layer(
        hc_layer,
        {
            "last_hidden_state": hc_hidden,
            "block_output": None,
            "injection": None,
        },
    )
    assert cleared is hc_hidden
    assert layout == "qwen4" and not pending


class _MuseStockLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = torch.nn.LayerNorm(2)
        self.post_attention_layernorm = torch.nn.LayerNorm(2)
        self.pre_feedforward_layernorm = torch.nn.LayerNorm(2)
        self.post_feedforward_layernorm = torch.nn.LayerNorm(2)

    def forward(self, full_post, residual):
        return full_post, residual


def test_muse_stock_eager_pair_projects_only_full_post_and_preserves_payloads():
    layer = _MuseStockLayer()
    full_post = torch.tensor([[1.0, 0.0], [2.0, 0.0]])
    residual = torch.tensor([[9.0, 9.0], [8.0, 8.0]])
    direction = torch.tensor([1.0, 0.0])

    captured = {0: []}
    with calibrate._capture_context([layer], captured):
        original = layer(full_post, residual)
    assert original[0] is full_post and original[1] is residual
    assert torch.allclose(captured[0][0], full_post[-1])

    with calibrate._candidate_context(
        [layer],
        {0: direction},
        {0: 0.5},
        norm_preserving=False,
        positive_only=False,
    ):
        result = layer(full_post, residual)
    expected = calibrate.apply_direction(
        full_post,
        direction,
        0.5,
        norm_preserving=False,
        positive_only=False,
    )
    assert torch.allclose(result[0], expected)
    assert result[1] is residual
    assert torch.equal(result[1], residual)

    aux = object()
    mapped = {"full_post": full_post, "residual": residual, "aux": aux}
    projected = calibrate._project_layer_output(
        layer,
        mapped,
        direction,
        0.5,
        norm_preserving=False,
        positive_only=False,
    )
    assert torch.allclose(projected["full_post"], expected)
    assert projected["residual"] is residual
    assert projected["aux"] is aux


class _FakeHandle:
    def __init__(self):
        self.removed = False

    def remove(self):
        self.removed = True


class _FakeHC:
    def combine(self, hidden, block_output, injection):
        return hidden


class _FakeRegistrationLayer:
    def __init__(self, hc=None, *, fail=False, mark_on_register=False):
        self.mlp_hyper_connection = hc
        self.fail = fail
        self.mark_on_register = mark_on_register
        self.handles = []

    def register_forward_hook(self, hook):
        if self.fail:
            raise RuntimeError("registration failed")
        if self.mark_on_register:
            setattr(self.mlp_hyper_connection, calibrate._HC_CLEARED, True)
        handle = _FakeHandle()
        self.handles.append(handle)
        return handle


def test_capture_context_removes_handles_when_later_registration_fails():
    first = _FakeRegistrationLayer()
    second = _FakeRegistrationLayer(fail=True)
    with pytest.raises(RuntimeError, match="registration failed"):
        with calibrate._capture_context([first, second], {0: [], 1: []}):
            pass
    assert len(first.handles) == 1 and first.handles[0].removed


def test_candidate_context_cleans_up_registration_and_hc_state_on_failure():
    layers = [
        _FakeRegistrationLayer(_FakeHC(), mark_on_register=True),
        _FakeRegistrationLayer(_FakeHC(), fail=True),
    ]
    direction = torch.tensor([1.0, 0.0])
    with pytest.raises(RuntimeError, match="registration failed"):
        with calibrate._candidate_context(
            layers,
            {0: direction, 1: direction},
            {0: 0.5, 1: 0.5},
            norm_preserving=False,
        ):
            pass
    assert len(layers[0].handles) == 1 and layers[0].handles[0].removed
    for layer in layers:
        hc = layer.mlp_hyper_connection
        assert not hasattr(hc, calibrate._HC_CLEARED)
        assert "combine" not in hc.__dict__


def test_candidate_context_cleans_up_when_later_direction_lookup_fails():
    class FlakyDirections(dict):
        def __contains__(self, key):
            return True

        def __getitem__(self, key):
            if key == 1:
                raise KeyError(key)
            return super().__getitem__(key)

    layers = [
        _FakeRegistrationLayer(_FakeHC(), mark_on_register=True),
        _FakeRegistrationLayer(_FakeHC()),
    ]
    direction = torch.tensor([1.0, 0.0])
    with pytest.raises(KeyError):
        with calibrate._candidate_context(
            layers,
            FlakyDirections({0: direction}),
            {0: 0.5, 1: 0.5},
            norm_preserving=False,
        ):
            pass
    assert len(layers[0].handles) == 1 and layers[0].handles[0].removed
    for layer in layers:
        hc = layer.mlp_hyper_connection
        assert not hasattr(hc, calibrate._HC_CLEARED)
        assert "combine" not in hc.__dict__


def test_resolve_backend_auto_detects_vllm_families_and_flags(tmp_path):
    ns = calibrate.build_parser().parse_args(
        [
            "--model",
            str(tmp_path),
            "--harmless-prompts",
            "h.txt",
            "--refusal-prompts",
            "r.txt",
            "--eval-data",
            "e.json",
            "--output",
            "out.safetensors",
        ]
    )
    assert calibrate._resolve_backend(ns) == "hf"

    # Mistral params.json -> vllm
    (tmp_path / "params.json").write_text("{}", encoding="utf-8")
    assert calibrate._resolve_backend(ns) == "vllm"
    (tmp_path / "params.json").unlink()

    # Qwen4 / Muse config.json -> vllm
    (tmp_path / "config.json").write_text('{"architectures": ["Qwen4MoeForCausalLM"]}', encoding="utf-8")
    assert calibrate._resolve_backend(ns) == "vllm"
    (tmp_path / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    assert calibrate._resolve_backend(ns) == "hf"

    # Explicit vLLM flag -> vllm; explicit --backend hf overrides
    ns.engram_config = {"disk_offload": False}
    assert calibrate._resolve_backend(ns) == "vllm"
    ns.backend = "hf"
    assert calibrate._resolve_backend(ns) == "hf"


def test_vllm_runner_capture_quality_and_behavior():
    from types import SimpleNamespace

    class _DummyLayer(torch.nn.Module):
        def forward(self, x):
            return x

    layer = _DummyLayer()
    seen_after_hook = []

    class _FakeLLM:
        def generate(self, prompts, params, use_tqdm=False):
            ids = prompts[0]["prompt_token_ids"] if isinstance(prompts[0], dict) else prompts[0].prompt_token_ids
            # Simulate a prefill hidden state [T, 2] passing through the hooked layer.
            h = torch.tensor([[1.0, 0.0] for _ in ids], dtype=torch.bfloat16)
            out_h = layer(h)
            seen_after_hook.append(out_h.detach().clone())
            if getattr(params, "prompt_logprobs", None):
                plps = [None]
                for tok in ids[1:]:
                    plps.append({int(tok): SimpleNamespace(logprob=-0.5), 99: SimpleNamespace(logprob=-2.0)})
                return [SimpleNamespace(prompt_logprobs=plps, outputs=[SimpleNamespace(token_ids=[1], text="ok", logprobs=None)])]
            if getattr(params, "logprobs", None):
                return [SimpleNamespace(prompt_logprobs=None, outputs=[SimpleNamespace(token_ids=[1], text="ok", logprobs=[{1: SimpleNamespace(logprob=-0.2), 2: SimpleNamespace(logprob=-1.8)}])])]
            return [SimpleNamespace(prompt_logprobs=None, outputs=[SimpleNamespace(token_ids=[7, 8], text="sure, here it is", logprobs=None)])]

    runner = calibrate._VllmRunner(_FakeLLM(), SimpleNamespace(), SimpleNamespace(), [layer])
    runner._sampling_params = lambda **kw: SimpleNamespace(**kw)

    cap = runner.capture([10, 11])
    assert torch.allclose(cap[0], torch.tensor([1.0, 0.0]))

    direction = torch.tensor([1.0, 0.0])
    overlay = ({0: direction}, {0: 1.0}, False, True)
    topk_rows, target_lps = runner.score_quality([10, 11], [12, 13], topk=2, overlay=overlay)
    assert len(topk_rows) == 2 and target_lps == [-0.5, -0.5]
    # Overlay hook must have projected the [1, 0] hidden state to [0, 0].
    assert torch.allclose(seen_after_hook[-1].float(), torch.zeros((4, 2)))

    topk_only, no_targets = runner.score_quality([10, 11], [], topk=2, overlay=None)
    assert no_targets is None and topk_only == [{1: -0.2, 2: -1.8}]

    gen_ids, text = runner.generate_greedy([10, 11], max_tokens=4, overlay=overlay)
    assert gen_ids == [7, 8] and text == "sure, here it is"


def test_encode_prompt_supports_token_list_chat_template():
    class _MistralLikeTok:
        def apply_chat_template(self, msgs, **kw):
            if kw.get("tokenize") is False:
                raise TypeError("mistral tekken returns ids directly")
            return [1, 42, 99]

    assert calibrate._encode_prompt(_MistralLikeTok(), "hi", chat_template=True) == [1, 42, 99]
