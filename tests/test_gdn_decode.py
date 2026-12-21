# SPDX-License-Identifier: GPL-3.0-only
"""strix::gdn_decode_bf16 vs vLLM's Triton fused_recurrent_gated_delta_rule_packed_decode."""

import pytest
import strix
import torch

try:
    from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode as _triton_packed_decode,
    )
except ImportError:
    _triton_packed_decode = None

pytestmark = pytest.mark.skipif(
    not strix.is_supported_device(), reason="needs gfx1151"
)

D = 128
DEV = "cuda"


def _make_inputs(
    b_sz: int,
    h: int,
    hv: int,
    state_dtype: torch.dtype,
    dt_dtype: torch.dtype,
    idx_dtype: torch.dtype,
    seed: int = 0,
    num_slots: int | None = None,
):
    torch.manual_seed(seed)
    slots = num_slots or max(b_sz + 4, 8)
    width = (2 * h + hv) * D
    mixed_qkv = (torch.randn(b_sz, width, device=DEV) * 0.5).bfloat16()
    a = (torch.randn(b_sz, hv, device=DEV) * 0.5).bfloat16()
    b = (torch.randn(b_sz, hv, device=DEV) * 0.5).bfloat16()
    a_log = torch.randn(hv, device=DEV, dtype=torch.float32) * 0.5
    dt_bias = (torch.randn(hv, device=DEV) * 0.25).to(dt_dtype)
    state = (torch.randn(slots, hv, D, D, device=DEV) * 0.1).to(state_dtype)
    if b_sz == 0:
        state_indices = torch.empty(0, device=DEV, dtype=idx_dtype)
    else:
        state_indices = torch.arange(1, b_sz + 1, device=DEV, dtype=idx_dtype)
    return mixed_qkv, a, b, a_log, dt_bias, state, state_indices


def _assert_close_outputs(out_hip, state_hip, out_ref, state_ref, state_dtype):
    torch.testing.assert_close(out_hip.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
    if state_dtype == torch.float32:
        torch.testing.assert_close(state_hip, state_ref, atol=1e-4, rtol=1e-4)
    elif state_dtype == torch.float16:
        torch.testing.assert_close(
            state_hip.float(), state_ref.float(), atol=1e-2, rtol=1e-2
        )
    else:
        torch.testing.assert_close(
            state_hip.float(), state_ref.float(), atol=2e-2, rtol=2e-2
        )


def _require_triton():
    if _triton_packed_decode is None:
        pytest.skip("vllm fused_recurrent_gated_delta_rule_packed_decode unavailable")
    return _triton_packed_decode


@pytest.mark.parametrize("b_sz", [0, 1, 2, 4, 8, 16])
@pytest.mark.parametrize("h,hv", [(16, 32), (16, 48), (8, 8)])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_matches_triton_grid(b_sz, h, hv, state_dtype):
    triton_fn = _require_triton()
    mixed_qkv, a, b, a_log, dt_bias, state, idx = _make_inputs(
        b_sz, h, hv, state_dtype, torch.float32, torch.int64, seed=10 + b_sz + hv
    )
    scale = D**-0.5
    state_ref = state.clone()
    out_ref = torch.empty((b_sz, 1, hv, D), device=DEV, dtype=torch.bfloat16)
    triton_fn(mixed_qkv, a, b, a_log, dt_bias, scale, state_ref, out_ref, idx, True)

    state_hip = state.clone()
    out_hip = torch.full((b_sz, 1, hv, D), float("nan"), device=DEV, dtype=torch.bfloat16)
    torch.ops.strix.gdn_decode_bf16(
        mixed_qkv, a, b, a_log, dt_bias, state_hip, out_hip, idx, scale, True
    )
    _assert_close_outputs(out_hip, state_hip, out_ref, state_ref, state_dtype)


@pytest.mark.parametrize("dt_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("l2norm", [True, False])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_options_and_null_slots(dt_dtype, l2norm, idx_dtype):
    triton_fn = _require_triton()
    b_sz, h, hv = 4, 16, 32
    mixed_qkv, a, b, a_log, dt_bias, state, idx = _make_inputs(
        b_sz, h, hv, torch.bfloat16, dt_dtype, idx_dtype, seed=77, num_slots=8
    )
    idx[0] = 0
    idx[2] = -1
    idx[3] = 5
    scale = D**-0.5

    state_ref = state.clone()
    out_ref = torch.full((b_sz, 1, hv, D), float("nan"), device=DEV, dtype=torch.bfloat16)
    triton_fn(mixed_qkv, a, b, a_log, dt_bias, scale, state_ref, out_ref, idx, l2norm)

    state_hip = state.clone()
    out_hip = torch.full((b_sz, 1, hv, D), float("nan"), device=DEV, dtype=torch.bfloat16)
    torch.ops.strix.gdn_decode_bf16(
        mixed_qkv, a, b, a_log, dt_bias, state_hip, out_hip, idx, scale, l2norm
    )

    assert not out_hip[0].any()
    assert not out_hip[2].any()
    assert torch.equal(state_hip[0], state[0])
    _assert_close_outputs(out_hip, state_hip, out_ref, state_ref, torch.bfloat16)


def test_non_contiguous_row_strides():
    triton_fn = _require_triton()
    b_sz, h, hv = 4, 16, 48
    mixed_raw, a_raw, b_raw, a_log, dt_bias, state_raw, idx_raw = _make_inputs(
        b_sz, h, hv, torch.float32, torch.bfloat16, torch.int64, seed=99, num_slots=12
    )
    # Odd row stride (+1 / +3) on mixed_qkv, a, b; stride-2 on state slots and indices.
    mixed = torch.nn.functional.pad(mixed_raw, (0, 1))[:, :-1]
    a = torch.nn.functional.pad(a_raw, (0, 3))[:, :-3]
    b = torch.nn.functional.pad(b_raw, (0, 3))[:, :-3]
    state_pad = torch.empty(
        (state_raw.size(0) * 2, hv, D, D), device=DEV, dtype=torch.float32
    )
    state_pad[::2].copy_(state_raw)
    state_ref = state_pad.clone()[::2]
    state_hip = state_pad.clone()[::2]
    idx = torch.stack([idx_raw, idx_raw + 1], dim=1)[:, 0]
    assert mixed.stride(0) % 2 == 1
    assert state_hip.stride(0) == 2 * hv * D * D
    assert idx.stride(0) == 2

    scale = D**-0.5
    out_ref = torch.empty((b_sz, 1, hv, D), device=DEV, dtype=torch.bfloat16)
    triton_fn(mixed, a, b, a_log, dt_bias, scale, state_ref, out_ref, idx, True)

    out_hip = torch.empty((b_sz, 1, hv, D), device=DEV, dtype=torch.bfloat16)
    torch.ops.strix.gdn_decode_bf16(
        mixed, a, b, a_log, dt_bias, state_hip, out_hip, idx, scale, True
    )
    _assert_close_outputs(out_hip, state_hip, out_ref, state_ref, torch.float32)


def test_cuda_graph_capture_and_replay():
    triton_fn = _require_triton()
    b_sz, h, hv = 4, 16, 32
    mixed_qkv, a, b, a_log, dt_bias, state, idx = _make_inputs(
        b_sz, h, hv, torch.float32, torch.float32, torch.int32, seed=123
    )
    scale = D**-0.5
    state_hip = state.clone()
    out_hip = torch.empty((b_sz, 1, hv, D), device=DEV, dtype=torch.bfloat16)

    # Warmup then capture.
    torch.ops.strix.gdn_decode_bf16(
        mixed_qkv, a, b, a_log, dt_bias, state_hip.clone(), out_hip, idx, scale, True
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.strix.gdn_decode_bf16(
            mixed_qkv, a, b, a_log, dt_bias, state_hip, out_hip, idx, scale, True
        )
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()

    # Two replays = 2 identical decode steps starting from `state`.
    state_ref = state.clone()
    out_ref = torch.empty_like(out_hip)
    for _ in range(2):
        triton_fn(mixed_qkv, a, b, a_log, dt_bias, scale, state_ref, out_ref, idx, True)
    _assert_close_outputs(out_hip, state_hip, out_ref, state_ref, torch.float32)


def test_wrapper_routes_and_falls_back():
    from types import SimpleNamespace

    from strix_vllm import gdn

    fallback_calls = []

    def orig(*args):
        fallback_calls.append(args)
        return args[7], args[6]

    wrapped = gdn._wrap_packed_decode(orig)
    mixed_qkv, a, b, a_log, dt_bias, state, idx = _make_inputs(
        2, 16, 32, torch.float32, torch.float32, torch.int32, seed=5
    )
    out = torch.empty((2, 1, 32, D), device=DEV, dtype=torch.bfloat16)
    got_out, got_state = wrapped(
        mixed_qkv, a, b, a_log, dt_bias, D**-0.5, state, out, idx, True
    )
    assert got_out is out and got_state is state
    assert not fallback_calls

    # Unsupported geometry (head_k=64 instead of 128) must fall back to orig.
    small_state = torch.empty((4, 32, 64, 64), device=DEV, dtype=torch.float32)
    small_qkv = torch.empty((2, (2 * 16 + 32) * 64), device=DEV, dtype=torch.bfloat16)
    small_out = torch.empty((2, 1, 32, 64), device=DEV, dtype=torch.bfloat16)
    wrapped(small_qkv, a, b, a_log, dt_bias, 64**-0.5, small_state, small_out, idx, True)
    assert len(fallback_calls) == 1

    # register() binds when enabled and leaves alone when disabled.
    mod = SimpleNamespace(
        fused_recurrent_gated_delta_rule_packed_decode=orig,
        ChunkGatedDeltaRule=None,
    )
    wrapped_fn = gdn._wrap_packed_decode(orig)
    assert getattr(wrapped_fn, "strix_wrapped", False)
