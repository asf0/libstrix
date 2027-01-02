# SPDX-License-Identifier: GPL-3.0-only
"""CPU unit tests for Flint XDNA2 NPU prefill gating, planning, slicing, and sizing."""

from __future__ import annotations

import types

import pytest
import torch

from strix_vllm import npu as strix_npu
from strix_vllm.models.flint import npu as flint_npu

_PITCH = 16800


def _pack_ct_w4_exllama(q_int4: torch.Tensor) -> torch.Tensor:
    """Pack uint4b8 nibbles [N, K] (values 0..15) into ExLlama-shuffled int8 [N, K//2]."""
    n, k = q_int4.shape
    assert k % 8 == 0
    g8 = q_int4.to(torch.int32).view(n, k // 8, 8)
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32)
    packed_i32 = (g8 << shifts).sum(dim=-1, dtype=torch.int32)
    return packed_i32.contiguous().view(torch.int8).reshape(n, k // 2)


def _make_linear(n: int, k: int, kind: str, *, with_bias: bool = False):
    mod = types.SimpleNamespace(bias=torch.zeros(n) if with_bias else None)
    if kind == "bf16":
        mod.weight = torch.zeros((n, k), dtype=torch.bfloat16)
    elif kind == "ct_w8g128":
        mod.weight_packed = torch.full((n, k), 128, dtype=torch.uint8)
        mod.weight_scale = torch.ones((n, k // 128), dtype=torch.bfloat16)
    elif kind == "ct_w4g32":
        mod.weight_packed = torch.zeros((n, k // 2), dtype=torch.int8)
        mod.weight_scale = torch.ones((n, k // 32), dtype=torch.bfloat16)
    elif kind == "fp8":
        mod.weight = torch.zeros((n, k), dtype=torch.float8_e4m3fn)
        mod.weight_scale_inv = torch.ones((n // 128, k // 128), dtype=torch.float32)
    else:
        raise ValueError(f"unsupported test kind {kind!r}")
    return mod


def _make_flint_mock(
    kind: str,
    *,
    num_layers: int = 49,
    hidden_size: int = 2048,
    intermediate_size: int = 6144,
    shared_inter: int = 1024,
    num_heads: int = 32,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    mlp_only_layers: tuple[int, ...] = (0,),
    fused_cache: bool = False,
    use_flint_kernel: bool = False,
    ep_size: int = 1,
):
    qkv_out = (num_heads + 2 * num_kv_heads) * head_dim  # 5120
    o_in = num_heads * head_dim  # 4096
    layers = []
    for idx in range(num_layers):
        attn = types.SimpleNamespace(
            qkv_proj=_make_linear(qkv_out, hidden_size, kind),
            o_proj=_make_linear(hidden_size, o_in, kind),
            fused_cache=fused_cache,
        )
        if idx in mlp_only_layers:
            mlp = types.SimpleNamespace(
                gate_up_proj=_make_linear(2 * intermediate_size, hidden_size, kind),
                down_proj=_make_linear(hidden_size, intermediate_size, kind),
            )
        else:
            shared = types.SimpleNamespace(
                gate_up_proj=_make_linear(2 * shared_inter, hidden_size, kind),
                down_proj=_make_linear(hidden_size, shared_inter, kind),
            )
            experts = types.SimpleNamespace(
                moe_config=types.SimpleNamespace(
                    tp_size=1,
                    ep_size=ep_size,
                    dp_size=1,
                    pcp_size=1,
                    is_sequence_parallel=False,
                ),
                routed_input_transform=None,
                routed_output_transform=None,
            )
            mlp = types.SimpleNamespace(
                gate=types.SimpleNamespace(),
                experts=experts,
                shared_expert=shared,
                use_flint_kernel=use_flint_kernel,
                bf16_decode=None,
            )
        layers.append(types.SimpleNamespace(self_attn=attn, mlp=mlp))

    cfg = types.SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=num_layers)
    return types.SimpleNamespace(
        config=cfg,
        layers=layers,
        start_layer=0,
        end_layer=num_layers,
    )


# ---------------------------------------------------------------------------
# Gating, target parsing, Hadamard option, and plugin wiring
# ---------------------------------------------------------------------------


def test_enabled_gating(monkeypatch):
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)

    # Auto-enabled when /dev/accel/accel0 is usable (GPU_UTIL <= 0.82 is
    # additionally enforced in _open() via npu.util_blocks()).
    monkeypatch.setattr(strix_npu, "unavailable", lambda: None)
    assert flint_npu.enabled()

    # Off when the NPU is unavailable unless forced via STRIX_ENABLE=npu.
    monkeypatch.setattr(strix_npu, "unavailable", lambda: "no /dev/accel/accel0")
    assert not flint_npu.enabled()

    # STRIX_ENABLE=npu forces it past unavailable().
    monkeypatch.setenv("STRIX_ENABLE", "npu")
    assert flint_npu.enabled()

    monkeypatch.setenv("STRIX_ENABLE", "dense_w8,npu")
    assert flint_npu.enabled()

    # STRIX_DISABLE=npu or all always overrides both auto-on and STRIX_ENABLE=npu.
    monkeypatch.setattr(strix_npu, "unavailable", lambda: None)
    monkeypatch.setenv("STRIX_DISABLE", "npu")
    assert not flint_npu.enabled()

    monkeypatch.setenv("STRIX_DISABLE", "all")
    assert not flint_npu.enabled()


def test_targets_parsing():
    assert flint_npu.targets("") == frozenset(("qkv", "shared", "shared_down", "mlp"))
    assert flint_npu.targets("qkv,mlp") == frozenset(("qkv", "mlp"))
    assert flint_npu.targets("qkv, shared, shared_down, o_proj, mlp") == frozenset(
        ("qkv", "shared", "shared_down", "o_proj", "mlp")
    )
    # shared_down implies shared.
    assert flint_npu.targets("shared_down") == frozenset(("shared", "shared_down"))
    with pytest.raises(ValueError, match="STRIX_NPU_FLINT"):
        flint_npu.targets("qkv,bogus")


def test_hadamard_mode_parsing(monkeypatch):
    monkeypatch.delenv("STRIX_NPU_FLINT_HADAMARD", raising=False)
    assert flint_npu.hadamard_mode() == 2
    assert flint_npu.hadamard_mode("") == 2
    assert flint_npu.hadamard_mode("0") == 0
    assert flint_npu.hadamard_mode("1") == 1
    assert flint_npu.hadamard_mode("2") == 2
    monkeypatch.setenv("STRIX_NPU_FLINT_HADAMARD", "0")
    assert flint_npu.hadamard_mode() == 0
    with pytest.raises(ValueError, match="STRIX_NPU_FLINT_HADAMARD"):
        flint_npu.hadamard_mode("3")


def test_flint_plugin_registers_npu():
    from strix_vllm.models.flint import PLUGIN

    assert PLUGIN.name == "flint"
    assert PLUGIN.architectures == ("FlintForCausalLM",)
    assert PLUGIN.register_npu is not None


# ---------------------------------------------------------------------------
# plan_layers() across bf16, ct_w8g128, ct_w4g32, and fp8 (49L Flint mock)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["bf16", "ct_w8g128", "ct_w4g32", "fp8"])
def test_plan_layers_49l_flint_mock(kind):
    model = _make_flint_mock(kind, num_layers=49, mlp_only_layers=(0,))

    # Default targets: qkv, shared, shared_down, mlp.
    plan_def = flint_npu.plan_layers(model, want=flint_npu.targets(""), pitch=_PITCH)
    assert plan_def is not None and not plan_def.empty
    assert plan_def.k == 2048
    assert len(plan_def.qkv) == 49
    assert len(plan_def.mlp) == 1
    assert len(plan_def.shared_up) == 48
    assert len(plan_def.shared_dn) == 48
    assert len(plan_def.o_proj) == 0

    assert all(e.kind == kind for e in plan_def.qkv)
    assert all((e.n_out, e.k_in, e.n_chunks) == (5120, 2048, 1) for e in plan_def.qkv)
    assert (plan_def.mlp[0].layer_idx, plan_def.mlp[0].n_out, plan_def.mlp[0].k_in) == (
        0,
        12288,
        2048,
    )
    assert all(
        (e.n_out, e.k_in, e.n_chunks, e.kind) == (2048, 2048, 1, kind)
        for e in plan_def.shared_up
    )

    # All 5 targets: qkv, shared, shared_down, o_proj, mlp.
    plan_all = flint_npu.plan_layers(
        model,
        want=flint_npu.targets("qkv,shared,shared_down,o_proj,mlp"),
        pitch=_PITCH,
    )
    assert plan_all is not None and not plan_all.empty
    assert len(plan_all.qkv) == 49
    assert len(plan_all.o_proj) == 49
    assert len(plan_all.mlp) == 1
    assert len(plan_all.shared_up) == 48
    assert len(plan_all.shared_dn) == 48

    assert all(
        (e.n_out, e.k_in, e.n_chunks, e.kind) == (2048, 4096, 2, kind)
        for e in plan_all.o_proj
    )
    assert all(
        (e.n_out, e.k_in, e.n_chunks, e.kind) == (2048, 1024, 1, kind)
        for e in plan_all.shared_dn
    )

    # All assigned layer IDs (including multi-chunk IDs) must be strictly disjoint.
    all_lids: list[int] = []
    for group in (
        plan_all.qkv,
        plan_all.o_proj,
        plan_all.mlp,
        plan_all.shared_up,
        plan_all.shared_dn,
    ):
        for entry in group:
            all_lids.extend(range(entry.lid, entry.lid + entry.n_chunks))
    assert len(all_lids) == len(set(all_lids))


def test_plan_layers_skips_ineligible_configs():
    # Non-native hidden_size (< 512 or non-multiple of 128) returns None.
    bad_k = _make_flint_mock("bf16", num_layers=2, hidden_size=384)
    assert flint_npu.plan_layers(bad_k, pitch=_PITCH) is None

    # fused_cache=True skips attention projections; EP > 1 or use_flint_kernel skips MoE shared.
    model = _make_flint_mock(
        "bf16",
        num_layers=4,
        mlp_only_layers=(0,),
        fused_cache=True,
        ep_size=2,
    )
    plan = flint_npu.plan_layers(
        model,
        want=flint_npu.targets("qkv,shared,shared_down,o_proj,mlp"),
        pitch=_PITCH,
    )
    assert plan is not None
    assert len(plan.qkv) == 0
    assert len(plan.o_proj) == 0
    assert len(plan.shared_up) == 0
    assert len(plan.shared_dn) == 0
    assert len(plan.mlp) == 1

    # Biased linear is rejected.
    model.layers[0].mlp.gate_up_proj = _make_linear(12288, 2048, "bf16", with_bias=True)
    plan_empty = flint_npu.plan_layers(
        model,
        want=flint_npu.targets("qkv,shared,shared_down,o_proj,mlp"),
        pitch=_PITCH,
    )
    assert plan_empty is not None and plan_empty.empty


# ---------------------------------------------------------------------------
# 2-chunk o_proj weight slicing & 1-chunk zero-padded shared_down slicing
# ---------------------------------------------------------------------------


def test_two_chunk_o_proj_weight_slicing_bf16_and_quant():
    torch.manual_seed(17)
    n_out, k_in, k_chunk = 256, 4096, 2048
    rows = 16
    x = (torch.randn((rows, k_in)) * 0.1).to(torch.bfloat16)

    # BF16 2-chunk exact 0-pad split.
    w_bf16 = (torch.randn((n_out, k_in)) * 0.05).to(torch.bfloat16)
    chunks = flint_npu.slice_k_chunks(w_bf16, k_chunk)
    assert len(chunks) == 2
    assert all(c.shape == (n_out, k_chunk) and c.is_contiguous() for c in chunks)
    torch.testing.assert_close(chunks[0], w_bf16[:, :2048], atol=0, rtol=0)
    torch.testing.assert_close(chunks[1], w_bf16[:, 2048:], atol=0, rtol=0)

    x_chunks = flint_npu.slice_k_chunks(x, k_chunk)
    got = (
        x_chunks[0].float() @ chunks[0].float().t()
        + x_chunks[1].float() @ chunks[1].float().t()
    )
    want = x.float() @ w_bf16.float().t()
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)

    # ct_w8g128 extracted via npu.extract_bf16_rows + 2-chunk split.
    gs = 128
    w_q8 = torch.randint(0, 256, (n_out, k_in), dtype=torch.uint8)
    w_s8 = (torch.rand((n_out, k_in // gs)) * 0.04 + 0.01).to(torch.bfloat16)
    mod_w8 = types.SimpleNamespace(weight_packed=w_q8, weight_scale=w_s8, bias=None)
    assert strix_npu.linear_spec(mod_w8) == (n_out, k_in, "ct_w8g128")
    w_w8_bf16 = strix_npu.extract_bf16_rows(mod_w8, "ct_w8g128")
    c_w8 = flint_npu.slice_k_chunks(w_w8_bf16, k_chunk)
    assert len(c_w8) == 2
    got_w8 = (
        x_chunks[0].float() @ c_w8[0].float().t()
        + x_chunks[1].float() @ c_w8[1].float().t()
    )
    torch.testing.assert_close(got_w8, x.float() @ w_w8_bf16.float().t(), atol=1e-4, rtol=1e-4)

    # ct_w4g32 extracted via npu.extract_bf16_rows + 2-chunk split.
    gs4 = 32
    q_nib = torch.randint(0, 16, (n_out, k_in), dtype=torch.int32)
    w_q4 = _pack_ct_w4_exllama(q_nib)
    w_s4 = (torch.rand((n_out, k_in // gs4)) * 0.1 + 0.02).to(torch.bfloat16)
    mod_w4 = types.SimpleNamespace(weight_packed=w_q4, weight_scale=w_s4, bias=None)
    assert strix_npu.linear_spec(mod_w4) == (n_out, k_in, "ct_w4g32")
    w_w4_bf16 = strix_npu.extract_bf16_rows(mod_w4, "ct_w4g32")
    c_w4 = flint_npu.slice_k_chunks(w_w4_bf16, k_chunk)
    assert len(c_w4) == 2
    got_w4 = (
        x_chunks[0].float() @ c_w4[0].float().t()
        + x_chunks[1].float() @ c_w4[1].float().t()
    )
    torch.testing.assert_close(got_w4, x.float() @ w_w4_bf16.float().t(), atol=1e-4, rtol=1e-4)


def test_shared_down_zero_pad_slicing():
    torch.manual_seed(23)
    # Native K=1024 stays unpadded (zero wasted columns).
    n_out, k_in, k_chunk = 256, 1024, 2048
    w = (torch.randn((n_out, k_in)) * 0.05).to(torch.bfloat16)
    act = (torch.randn((16, k_in)) * 0.1).to(torch.bfloat16)

    w_chunks = flint_npu.slice_k_chunks(w, k_chunk)
    a_chunks = flint_npu.slice_k_chunks(act, k_chunk)
    assert len(w_chunks) == 1 and len(a_chunks) == 1
    assert w_chunks[0].shape == (n_out, k_in)
    assert a_chunks[0].shape == (16, k_in)
    assert torch.equal(w_chunks[0], w)
    assert torch.equal(a_chunks[0], act)

    # Non-native K=256 (< K_MIN=512) still zero-pads cleanly to k_chunk.
    w_sm = (torch.randn((n_out, 256)) * 0.05).to(torch.bfloat16)
    a_sm = (torch.randn((16, 256)) * 0.1).to(torch.bfloat16)
    wc_sm = flint_npu.slice_k_chunks(w_sm, k_chunk)
    ac_sm = flint_npu.slice_k_chunks(a_sm, k_chunk)
    assert wc_sm[0].shape == (n_out, k_chunk) and torch.all(wc_sm[0][:, 256:] == 0)
    assert ac_sm[0].shape == (16, k_chunk) and torch.all(ac_sm[0][:, 256:] == 0)
    torch.testing.assert_close(
        ac_sm[0].float() @ wc_sm[0].float().t(), a_sm.float() @ w_sm.float().t(), atol=1e-4, rtol=1e-4
    )


# ---------------------------------------------------------------------------
# _pick_step_rows
# ---------------------------------------------------------------------------


def test_pick_step_rows():
    sizes = (512, 1024, 2048, 4096)

    # Edge cases.
    assert flint_npu._pick_step_rows(0, sizes, True, 1.03, 350.0, 3) == (0, 0)
    assert flint_npu._pick_step_rows(2048, (), True, 1.03, 350.0, 3) == (0, 0)

    # Row-split enabled: 1k, 2k, 4k, 8k, 16k.
    for n, expected_prog in (
        (1024, 512),
        (2048, 1024),
        (4096, 2048),
        (8192, 4096),
        (16384, 4096),
    ):
        s, prog = flint_npu._pick_step_rows(n, sizes, True, 1.03, 350.0, 3)
        assert prog == expected_prog
        assert 0 < s <= prog
        assert s <= n
        assert s % strix_npu.ROW_GRANULARITY == 0

    # Shared-only (no row-split targets): split_s == 0, prog covers ceil(n / banks).
    assert flint_npu._pick_step_rows(1024, sizes, False, 1.03, 350.0, 3) == (0, 512)
    assert flint_npu._pick_step_rows(2048, sizes, False, 1.03, 350.0, 3) == (0, 1024)
    assert flint_npu._pick_step_rows(4096, sizes, False, 1.03, 350.0, 3) == (0, 2048)
    assert flint_npu._pick_step_rows(8192, sizes, False, 1.03, 350.0, 3) == (0, 4096)
    assert flint_npu._pick_step_rows(16384, sizes, False, 1.03, 350.0, 3) == (0, 4096)
