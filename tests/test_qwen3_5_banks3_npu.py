# SPDX-License-Identifier: GPL-3.0-only
"""CPU unit tests for Phase 2 Qwen3.5 / Qwen3.6 / MiniCPM-V-4.7 NPU prefill:
- STRIX_NPU_QWEN35_MODE parsing and MiniCPM-V-4.7 opt-in gating
- Phase 2A banks3 layer planning & weight slicing for 40L MoE (H=2048) across
  bf16, fp8, w8a8, w8a16, and w4a16
- Phase 2B dense 27B (H=5120) gate_up column-split + full-attn qkv planning and
  2-chunk mm + addmm GPU math parity."""

from __future__ import annotations

import types

import pytest
import torch

from strix_vllm.models.qwen3_5 import banks3_npu as b3
from strix_vllm.models.qwen3_5 import npu as q35


def _make_linear(n_out: int, k_in: int, kind: str, *, meta: bool = True, bias: bool = False, tp_size: int = 1):
    dev = "meta" if meta else "cpu"
    mod = torch.nn.Module()
    mod.tp_size = tp_size
    if bias:
        mod.bias = torch.nn.Parameter(torch.zeros(n_out, dtype=torch.bfloat16, device=dev), requires_grad=False)
    if kind == "bf16":
        w = torch.empty((n_out, k_in), dtype=torch.bfloat16, device=dev) if meta else (
            torch.randn(n_out, k_in, dtype=torch.bfloat16) * 0.05
        )
        mod.weight = torch.nn.Parameter(w, requires_grad=False)
    elif kind == "fp8":
        w = torch.empty((n_out, k_in), dtype=torch.float8_e4m3fn, device=dev) if meta else (
            torch.randn(n_out, k_in).clamp(-2, 2).to(torch.float8_e4m3fn)
        )
        bs_h = max(1, n_out // 128) if n_out % 128 == 0 else n_out
        bs_w = max(1, k_in // 128) if (n_out % 128 == 0 and k_in % 128 == 0) else 1
        bs = torch.empty((bs_h, bs_w), dtype=torch.float32, device=dev) if meta else (
            torch.rand(bs_h, bs_w, dtype=torch.float32) * 0.05 + 0.01
        )
        mod.weight = torch.nn.Parameter(w, requires_grad=False)
        mod.weight_scale_inv = torch.nn.Parameter(bs, requires_grad=False)
    elif kind == "w8a8":
        w = torch.empty((n_out, k_in), dtype=torch.uint8, device=dev) if meta else (
            torch.randint(0, 256, (n_out, k_in), dtype=torch.uint8)
        )
        sc = torch.empty((n_out,), dtype=torch.float32, device=dev) if meta else (
            torch.rand(n_out, dtype=torch.float32) * 0.02 + 0.005
        )
        mod.weight = torch.nn.Parameter(w, requires_grad=False)
        mod.weight_scale = torch.nn.Parameter(sc, requires_grad=False)
    elif kind == "w8a16":
        w = torch.empty((n_out, k_in), dtype=torch.uint8, device=dev) if meta else (
            torch.randint(0, 256, (n_out, k_in), dtype=torch.uint8)
        )
        sc = torch.empty((n_out, k_in // 128), dtype=torch.bfloat16, device=dev) if meta else (
            (torch.rand(n_out, k_in // 128) * 0.05 + 0.01).to(torch.bfloat16)
        )
        mod.weight_packed = w
        mod.weight_scale = sc
    elif kind == "w4a16":
        w = torch.empty((n_out, k_in // 2), dtype=torch.int8, device=dev) if meta else (
            torch.randint(-128, 128, (n_out, k_in // 2), dtype=torch.int8)
        )
        sc = torch.empty((n_out, k_in // 128), dtype=torch.bfloat16, device=dev) if meta else (
            (torch.rand(n_out, k_in // 128) * 0.05 + 0.01).to(torch.bfloat16)
        )
        mod.weight_packed = w
        mod.weight_scale = sc
        if not meta:
            # AWQ zero-point path runs on CPU without CUDA w4a16_dequant.
            zp = torch.zeros((n_out // 8, k_in // 128), dtype=torch.int32)
            mod.weight_zero_point = zp
    else:
        raise ValueError(kind)
    return mod


def _make_moe_40l_model(kind: str, *, meta: bool = True):
    """40-layer Qwen3.6-35B-A3B / MiniCPM-V-4.7-35B-A3B mock (30 GDN + 10 full-attn, H=2048)."""
    layers = []
    for idx in range(40):
        is_full = (idx % 4) == 3
        sh = types.SimpleNamespace(
            gate_up_proj=_make_linear(1024, 2048, kind, meta=meta),
            down_proj=_make_linear(2048, 512, kind, meta=meta),
            act_fn=torch.nn.Identity(),
            expert_gate=_make_linear(1, 2048, "bf16", meta=meta),
        )
        mlp = types.SimpleNamespace(
            tp_size=1,
            is_sequence_parallel=False,
            shared_expert=sh,
            shared_expert_gate=sh.expert_gate,
            experts=object(),
        )
        if is_full:
            layer = types.SimpleNamespace(
                layer_idx=idx,
                layer_type="full_attention",
                self_attn=types.SimpleNamespace(
                    qkv_proj=_make_linear(9216, 2048, kind, meta=meta),
                    o_proj=_make_linear(2048, 4096, kind, meta=meta),
                ),
                mlp=mlp,
            )
        else:
            layer = types.SimpleNamespace(
                layer_idx=idx,
                layer_type="linear_attention",
                linear_attn=types.SimpleNamespace(
                    in_proj_qkvz=_make_linear(12288, 2048, kind, meta=meta),
                    in_proj_ba=_make_linear(64, 2048, kind, meta=meta),
                    out_proj=_make_linear(2048, 4096, kind, meta=meta),
                ),
                mlp=mlp,
            )
        layers.append(layer)
    return types.SimpleNamespace(config=types.SimpleNamespace(hidden_size=2048), layers=layers)


def _make_dense_27b_model(kind: str = "bf16", *, meta: bool = True):
    """64-layer Qwen3.8-27B dense mock (48 GDN + 16 full-attn, H=5120, gate_up=34816)."""
    layers = []
    for idx in range(64):
        is_full = (idx % 4) == 3
        mlp = types.SimpleNamespace(
            gate_up_proj=_make_linear(34816, 5120, kind, meta=meta),
            down_proj=_make_linear(5120, 17408, kind, meta=meta),
            act_fn=torch.nn.Identity(),
        )
        if is_full:
            layer = types.SimpleNamespace(
                layer_idx=idx,
                layer_type="full_attention",
                self_attn=types.SimpleNamespace(
                    qkv_proj=_make_linear(14336, 5120, kind, meta=meta),
                    o_proj=_make_linear(5120, 6144, kind, meta=meta),
                ),
                mlp=mlp,
            )
        else:
            layer = types.SimpleNamespace(
                layer_idx=idx,
                layer_type="linear_attention",
                linear_attn=types.SimpleNamespace(
                    in_proj_qkvz=_make_linear(16384, 5120, kind, meta=meta),
                    in_proj_ba=_make_linear(96, 5120, kind, meta=meta),
                    out_proj=_make_linear(5120, 6144, kind, meta=meta),
                ),
                mlp=mlp,
            )
        layers.append(layer)
    return types.SimpleNamespace(config=types.SimpleNamespace(hidden_size=5120), layers=layers)


# ---- Mode parsing & MiniCPM-V-4.7 opt-in gating ----


def test_mode_parsing(monkeypatch):
    moe_model = types.SimpleNamespace(config=types.SimpleNamespace(hidden_size=2048, num_experts=256))
    dense_model = types.SimpleNamespace(config=types.SimpleNamespace(hidden_size=5120))

    monkeypatch.delenv("STRIX_NPU_QWEN35_MODE", raising=False)
    assert q35.mode() == "auto"
    assert q35.mode(moe_model) == "banks3"
    assert q35.mode(dense_model) == "banks"

    monkeypatch.setenv("STRIX_NPU_QWEN35_MODE", "auto")
    assert q35.mode() == "auto"
    assert q35.mode(moe_model) == "banks3"
    assert q35.mode(dense_model) == "banks"

    monkeypatch.setenv("STRIX_NPU_QWEN35_MODE", "banks")
    assert q35.mode() == "banks"
    assert q35.mode(moe_model) == "banks"

    monkeypatch.setenv("STRIX_NPU_QWEN35_MODE", "  BANKS3 ")
    assert q35.mode() == "banks3"
    assert q35.mode(dense_model) == "banks3"

    monkeypatch.setenv("STRIX_NPU_QWEN35_MODE", "invalid_mode")
    with pytest.raises(ValueError, match="STRIX_NPU_QWEN35_MODE"):
        q35.mode()


def test_minicpmv4_7_opt_in_gating(monkeypatch):
    calls = []

    class _FakeMiniCPM:
        def __init__(self, *, num_experts=256):
            self.language_model = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    config=types.SimpleNamespace(hidden_size=2048, num_experts=num_experts),
                    layers=[],
                )
            )

        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
            calls.append("orig")
            return "orig_out"

    q35._patch(_FakeMiniCPM, opt_in_only=True)
    m = _FakeMiniCPM(num_experts=256)
    pos = torch.arange(4096)

    # Forced legacy banks without STRIX_ENABLE=npu: bypasses NPU completely.
    monkeypatch.setenv("STRIX_NPU_QWEN35_MODE", "banks")
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    monkeypatch.setattr(q35, "_open", lambda inner: (_ for _ in ()).throw(AssertionError("should not open")))
    assert m.forward(torch.zeros(4096, dtype=torch.long), pos) == "orig_out"
    assert calls == ["orig"]

    # Default (auto -> banks3 on MoE H=2048): routes to banks3_npu.maybe_forward.
    monkeypatch.delenv("STRIX_NPU_QWEN35_MODE", raising=False)
    monkeypatch.setattr(
        b3,
        "maybe_forward",
        lambda wrapper, inner, orig, *args, **kwargs: (calls.append("banks3"), "banks3_out")[1],
    )
    assert m.forward(torch.zeros(4096, dtype=torch.long), pos) == "banks3_out"
    assert calls == ["orig", "banks3"]


# ---- Phase 2A: banks3 planning & weight slicing ----


def test_banks3_pick_split_and_checkpoints():
    sizes = (1024, 2048, 4096, 4608, 8192)
    assert b3.pick_split(4096, sizes) == (2048, 2048)
    assert b3.pick_split(8192, sizes) == (4096, 4096)
    a, prog = b3.pick_split(8080, sizes)
    assert a % 64 == 0 and prog == 4096 and a == 4032
    assert b3.pick_split(16384, sizes) == (8192, 8192)
    assert b3.pick_split(20000, sizes)[1] == 8192

    ib_ok = types.SimpleNamespace(
        mamba_prefill_checkpoints={0: {0: (2176, 0)}},
        query_start_loc_np=[0, 4096],
    )
    assert b3._checkpoints_bank_compatible(ib_ok, 2048)
    ib_bad = types.SimpleNamespace(
        mamba_prefill_checkpoints={0: {0: (2080, 0)}},  # 2080 - 2048 = 32 < 64
        query_start_loc_np=[0, 4096],
    )
    assert not b3._checkpoints_bank_compatible(ib_bad, 2048)


@pytest.mark.parametrize("kind", ["bf16", "fp8", "w8a8", "w8a16", "w4a16"])
def test_banks3_plan_moe_40l_all_quants(kind):
    model = _make_moe_40l_model(kind, meta=True)
    in_plan, sh_plan, out_plan = b3.plan_layers(
        model, rt_k=2048, pitch=16800, in_proj=True, shared=True, out_proj=True
    )
    assert len(in_plan) == 40
    assert len(sh_plan) == 40
    assert len(out_plan) == 40

    gdn_in = [idx for idx, mods in in_plan if len(mods) == 2]
    full_in = [idx for idx, mods in in_plan if len(mods) == 1]
    assert len(gdn_in) == 30
    assert len(full_in) == 10
    assert full_in == [i for i in range(40) if i % 4 == 3]

    # Every out_proj / o_proj on H=2048 (4096 -> 2048) is 2 chunks of K=2048.
    assert all(n_chunks == 2 for _idx, _mod, n_chunks in out_plan)

    # Site toggles selectively exclude sites.
    in0, sh0, out0 = b3.plan_layers(
        model, rt_k=2048, pitch=16800, in_proj=False, shared=True, out_proj=False
    )
    assert in0 == [] and len(sh0) == 40 and out0 == []


@pytest.mark.parametrize("kind", ["bf16", "fp8", "w8a8", "w8a16", "w4a16"])
def test_banks3_weight_pack_and_chunk_cpu(kind):
    # Compact shapes with K=256 (1-chunk in_proj) and K=512 (2-chunk out_proj).
    rt_k = 256
    m0 = _make_linear(128, rt_k, kind, meta=False)
    m1 = _make_linear(32, rt_k, kind, meta=False)
    packed = b3._pack_mods_weight((m0, m1))
    if kind == "w8a8":
        assert isinstance(packed, tuple)
        assert packed[0].shape == (160, rt_k) and packed[0].dtype == torch.int8
        assert packed[1].shape == (160,) and packed[1].dtype == torch.float32
    else:
        assert isinstance(packed, torch.Tensor)
        assert packed.shape == (160, rt_k) and packed.dtype == torch.bfloat16

    m_out = _make_linear(128, 2 * rt_k, kind, meta=False)
    c0 = b3._chunk_weight(m_out, 0, rt_k)
    c1 = b3._chunk_weight(m_out, 1, rt_k)
    if kind == "w8a8":
        assert isinstance(c0, tuple) and isinstance(c1, tuple)
        assert c0[0].shape == (128, rt_k) and c1[0].shape == (128, rt_k)
        assert c0[0].dtype == torch.int8 and c1[0].dtype == torch.int8
        full = m_out.weight.contiguous().bitwise_xor(0x80).view(torch.int8)
        assert torch.equal(torch.cat([c0[0], c1[0]], dim=1), full)
    else:
        assert c0.shape == (128, rt_k) and c1.shape == (128, rt_k)
        assert c0.dtype == torch.bfloat16 and c1.dtype == torch.bfloat16
        ref = q35._module_npu_weight(m_out)
        assert torch.equal(torch.cat([c0, c1], dim=1), ref)


def test_banks3_rejects_bias_and_tp():
    mod_bias = _make_linear(128, 2048, "bf16", meta=True, bias=True)
    mod_tp = _make_linear(128, 2048, "bf16", meta=True, tp_size=2)
    assert b3._linear_spec(mod_bias) is None
    assert b3._linear_spec(mod_tp) is None


# ---- Phase 2B: Dense 27B (H=5120) gate_up column-split + 2-chunk math parity ----


def test_validate_gateup_cols():
    for ok in (1200, 2400, 12000, 16800):
        assert q35.validate_gateup_cols(ok) == ok
    for bad in (0, -1200, 600, 1000, 12500, 18000):
        with pytest.raises(ValueError, match="STRIX_NPU_GATEUP_COLS"):
            q35.validate_gateup_cols(bad)


def test_validate_split_cols():
    for ok in (0, 1200, 2400, 3600, 4800):
        assert q35.validate_split_cols(ok, "STRIX_NPU_QWEN35_DOWN_COLS") == ok
    for bad in (-1200, 600, 1000, 2500, 6000):
        with pytest.raises(ValueError, match="STRIX_NPU_QWEN35_DOWN_COLS"):
            q35.validate_split_cols(bad, "STRIX_NPU_QWEN35_DOWN_COLS")


def test_dense_27b_plan_layers():
    model = _make_dense_27b_model("bf16", meta=True)
    plan = q35.plan_dense_layers(model, gateup_cols=14400, down_cols=2400, out_cols=2400)
    assert plan["n_gu"] == 14400
    assert plan["n_dn"] == 2400
    assert plan["n_out"] == 2400
    assert len(plan["gdn_layers"]) == 47  # 48 GDN minus layer 0
    assert 0 not in plan["gdn_layers"]
    assert len(plan["qkv_layers"]) == 16
    assert plan["qkv_layers"] == [i for i in range(64) if i % 4 == 3]
    assert len(plan["gateup_layers"]) == 64
    assert [idx for idx, _, _ in plan["gateup_layers"]] == list(range(64))
    assert all(n_tot == 34816 and kind == "bf16" for _, n_tot, kind in plan["gateup_layers"])
    # 64 down_proj layers (I=17408 -> 6x2560 + native 2048 tail, pad_k=0)
    assert len(plan["down_layers"]) == 64
    assert [row[0] for row in plan["down_layers"]] == list(range(64))
    assert all(
        n_tot == 5120 and k_in == 17408 and kind == "bf16" and n_chunks == 7 and pad_k == 0
        for _, n_tot, k_in, kind, n_chunks, pad_k in plan["down_layers"]
    )
    # 64 out_proj / o_proj layers (K=6144 -> 2x2560 + native 1024 tail, pad_k=0)
    assert len(plan["out_layers"]) == 64
    assert [row[0] for row in plan["out_layers"]] == list(range(64))
    assert all(
        n_tot == 5120 and k_in == 6144 and kind == "bf16" and n_chunks == 3 and pad_k == 0
        for _, _mod, n_tot, k_in, kind, n_chunks, pad_k in plan["out_layers"]
    )

    # Zeroing down_cols / out_cols cleanly disables those sites.
    plan0 = q35.plan_dense_layers(model, gateup_cols=14400, down_cols=0, out_cols=0)
    assert plan0["n_dn"] == 0 and plan0["down_layers"] == []
    assert plan0["n_out"] == 0 and plan0["out_layers"] == []

    # MoE model (H=2048, has `experts`) must not match dense gate_up/down/out planners.
    moe = _make_moe_40l_model("bf16", meta=True)
    moe_plan = q35.plan_dense_layers(moe, gateup_cols=14400, down_cols=2400, out_cols=2400)
    assert moe_plan["gateup_layers"] == []
    assert moe_plan["down_layers"] == []
    assert moe_plan["out_layers"] == []
    assert moe_plan["qkv_layers"] == []


def test_dense_2chunk_mm_and_column_split_parity():
    torch.manual_seed(42)
    rows = 32
    k_half = 128
    k_full = 2 * k_half
    n_gu = 96
    n_total = 256

    x = (torch.randn(rows, k_full) * 0.2).to(torch.bfloat16)
    w_full = (torch.randn(n_total, k_full) * 0.2).to(torch.bfloat16)

    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(w_full, requires_grad=False)

    # NPU and GPU slices partition rows cleanly without overlap or gap.
    w_npu = q35._gateup_npu_weight(mod, n_gu)
    w_gpu = q35._dense_gpu_weight(mod, "bf16", n_gu, mod.weight.detach()[n_gu:])
    assert w_npu.shape == (n_gu, k_full)
    assert w_gpu.shape == (n_total - n_gu, k_full)
    assert torch.equal(torch.cat([w_npu, w_gpu], dim=0), w_full)

    # Write GPU tail into a strided column slice gate_up[:, n_gu:] via 2-chunk mm + addmm.
    gate_up = torch.full((rows, n_total), -7.0, dtype=torch.bfloat16)
    sentinel = gate_up[:, :n_gu].clone()
    q35._gpu_2chunk_mm(x, w_gpu, gate_up[:, n_gu:], k_half=k_half)

    # NPU columns untouched; GPU columns match exact 2-chunk sum and close to full matmul.
    assert torch.equal(gate_up[:, :n_gu], sentinel)
    ref_2chunk = torch.mm(x[:, :k_half], w_gpu[:, :k_half].t()) + torch.mm(x[:, k_half:], w_gpu[:, k_half:].t())
    torch.testing.assert_close(gate_up[:, n_gu:], ref_2chunk, atol=1e-2, rtol=1e-2)
    ref_full = x @ w_gpu.t()
    torch.testing.assert_close(gate_up[:, n_gu:], ref_full, atol=5e-2, rtol=2e-2)


def test_profile_run_delegates_to_orig_after_open(monkeypatch):
    """During vLLM's startup profile_run (attn_metadata is None), maybe_forward
    must open/reserve the NPU runtime and then run `orig` (not 2-bank `forward`)
    so FusedMoE workspaces are sized and locked for the full unsplit batch size."""
    import sys

    opened = []
    called = []

    class _FakeFC:
        attn_metadata = None

    fake_mod = types.SimpleNamespace(
        is_forward_context_available=lambda: True,
        get_forward_context=lambda: _FakeFC(),
    )
    monkeypatch.setitem(sys.modules, "vllm.forward_context", fake_mod)
    monkeypatch.setattr(b3._State, "failed", False)
    monkeypatch.setattr(b3, "_runtime", lambda inner: opened.append(inner) or object())
    monkeypatch.setattr(
        b3,
        "forward",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not call 2-bank forward during profile_run")),
    )
    monkeypatch.setattr(
        b3,
        "forward_unsplit",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not call forward_unsplit during profile_run")),
    )

    inner = types.SimpleNamespace(layers=[object(), object()], start_layer=0, end_layer=2)
    wrapper = types.SimpleNamespace(model=inner)
    ids = torch.zeros(8192, dtype=torch.long)
    pos = torch.arange(8192, dtype=torch.long)

    def _orig(w, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        called.append((w, positions.shape[-1]))
        return "orig-ok"

    out = b3.maybe_forward(wrapper, inner, _orig, ids, pos)
    assert out == "orig-ok"
    assert opened == [inner]
    assert called == [(wrapper, 8192)]


def test_banks3_shared_down_spec_and_native_tail_chunk():
    model = _make_moe_40l_model("bf16", meta=False)
    for layer in model.layers[:4]:
        assert b3._shared_down_spec(layer.mlp.shared_expert, 16800) == (2048, 512)
    # 3-chunk K=6144 at rt_k=2560 uses native tail chunk K=1024 with zero padding.
    out3 = _make_linear(64, 6144, "bf16", meta=False)
    c2 = b3._chunk_weight(out3, 2, 2560, had_mode=0)
    assert c2.shape == (64, 1024)
    assert torch.equal(c2, out3.weight.detach()[:, 5120:6144])
