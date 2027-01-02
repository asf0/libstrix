# SPDX-License-Identifier: GPL-3.0-only
"""CPU & FakeRuntime unit tests for Inkling-2 XDNA2 NPU prefill (`inkling2/npu.py`).

Covers:
  * Gating (`enabled()`, `STRIX_ENABLE=npu`, `STRIX_DISABLE=npu|all`),
    target parsing (`STRIX_NPU_INKLING2`), Hadamard parsing, plugin wiring.
  * `plan_layers()` and `estimate_pinned_bytes()` on a full 24-layer looped
    Inkling-2-Mini mock (20 local + 4 full, loop core 6..17, native K=2304 &
    K_o=3072) across bf16, fp8, ct_w8g128, and ct_w4g32, plus non-looped
    Inkling2Model and ineligible configs.
  * Split sizing (`_pick_step_rows`, `_pick_split_s`, `plan_sep_qkv_split`).
  * End-to-end FakeRuntime numerical parity (with and without `rht2_bf16` /
    `hadamard128` rotation) for:
      - merged pass-0 local `qkvr` row-split (`_split_row_linear`)
      - separate `(x_q, x_k, x_v)` multi-bank `k + v + q_side` pipeline
        (`_split_qkv_separate`, both full `s_kv == n` with `s_q > 0` and
        partial `s_kv < n` regimes, including bank reuse > `rt.banks`)
      - Multi-K `wo_ud` (`K = 3072`) row-split
      - Full 3-pass looped `Inkling2LoopModel.forward` verifying exact
        `aux_hidden_state_layers` preservation (DFlash2 contract), decode
        bypass (`n < _MIN_TOKENS`), and error-path bank abort cleanup.
"""

from __future__ import annotations

import json
import types

import pytest
import torch
import torch.nn as nn

from strix_vllm import npu as strix_npu
from strix_vllm.models.inkling2 import npu as ink2_npu

_PITCH = 16800
_LOCAL_IDS_24 = (
    0, 1, 2, 3, 4,
    6, 7, 8, 9, 10,
    12, 13, 14, 15, 16,
    18, 19, 20, 21, 22,
)


def _make_linear(n: int, k: int, kind: str, *, with_bias: bool = False):
    mod = types.SimpleNamespace(
        bias=torch.zeros(n) if with_bias else None,
        tp_size=1,
    )
    if kind == "bf16":
        mod.weight = (torch.randn((n, k), dtype=torch.bfloat16) * 0.02).contiguous()
    elif kind == "ct_w8g128":
        mod.weight_packed = torch.full((n, k), 128, dtype=torch.uint8)
        mod.weight_scale = torch.ones((n, k // 128), dtype=torch.bfloat16)
    elif kind == "ct_w4g32":
        mod.weight_packed = torch.zeros((n, k // 2), dtype=torch.int8)
        mod.weight_scale = torch.ones((n, k // 32), dtype=torch.bfloat16)
    elif kind == "fp8":
        mod.weight = torch.zeros((n, k), dtype=torch.float8_e4m3fn)
        mod.weight_scale_inv = torch.ones(
            ((n + 127) // 128, (k + 127) // 128), dtype=torch.float32
        )
        # Ensure exact divisibility for npu.fp8_params check.
        if n % ((n + 127) // 128) != 0 or k % ((k + 127) // 128) != 0:
            mod.weight_scale_inv = torch.ones((n,), dtype=torch.float32)
    else:
        raise ValueError(f"unsupported test kind {kind!r}")
    return mod


def _make_inkling2_mock(
    kind: str = "bf16",
    *,
    num_layers: int = 24,
    hidden_size: int = 2304,
    num_heads: int = 24,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    d_rel: int = 16,
    local_layer_ids: tuple[int, ...] = _LOCAL_IDS_24,
    loop_core: range | None = range(6, 18),
    with_bias: bool = False,
):
    q_size = num_heads * head_dim      # 3072
    r_size = num_heads * d_rel         # 384
    gate_size = q_size                 # 3072
    sink_size = num_heads              # 24
    kv_size = num_kv_heads * head_dim  # 1024
    split_sizes = [q_size, r_size, gate_size, sink_size, kv_size, kv_size]
    q_side = sum(split_sizes[:4])
    q_side_splits = [*split_sizes[:4], -q_side % 8]
    pad_size = -sum(split_sizes) % 8
    if pad_size:
        split_sizes.append(pad_size)
    total_qkvr = sum(split_sizes)      # 8600

    local_set = set(local_layer_ids)
    layers = []
    for idx in range(num_layers):
        is_local = idx in local_set
        attn = types.SimpleNamespace(
            is_local=is_local,
            split_sizes=list(split_sizes),
            q_side_splits=list(q_side_splits),
            qkvr=_make_linear(total_qkvr, hidden_size, kind, with_bias=with_bias),
            wo_ud=_make_linear(hidden_size, q_size, kind, with_bias=with_bias),
        )
        layers.append(types.SimpleNamespace(is_local=is_local, attn=attn))

    cfg = types.SimpleNamespace(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        local_layer_ids=list(local_layer_ids),
    )
    return types.SimpleNamespace(
        config=cfg,
        layers=layers,
        loop_core=loop_core,
    )


class _FakeNpuRuntime:
    """CPU exact/int8-emulated stand-in for `npu.NpuRuntime` (multi-K, multi-bank)."""

    def __init__(
        self,
        weights: dict[int, torch.Tensor],
        *,
        banks: int = 3,
        rows_max: int = 4096,
        panel_n: int = 1200,
    ):
        self.weights = {lid: w.detach().clone().contiguous() for lid, w in weights.items()}
        self.banks = banks
        self.rows_max = rows_max
        self.panels = {
            (lid, strix_npu.GDN_IN): (w.shape[0] + panel_n - 1) // panel_n
            for lid, w in self.weights.items()
        }
        self.pinned_bytes = sum(
            self.panels[(lid, strix_npu.GDN_IN)] * panel_n * w.shape[1]
            for lid, w in self.weights.items()
        )
        self._seq = 0
        self._active: dict[int, tuple[int, torch.Tensor, int]] = {}
        self.kicked_lids: list[tuple[int, int, int]] = []  # (lid, rows_in, prog)
        self.retired_count = 0
        self.fail_on_kick: int | None = None

    def kick(
        self,
        layer: int,
        shape: int,
        x: torch.Tensor,
        bank: int = 0,
        rows: int | None = None,
    ) -> int:
        assert shape == strix_npu.GDN_IN
        assert 0 <= bank < self.banks
        assert bank not in self._active, f"bank {bank} reused before retire!"
        w = self.weights[layer]
        assert x.dim() == 2 and x.shape[1] == w.shape[1], (x.shape, w.shape)
        prog = int(x.shape[0]) if rows is None else int(rows)
        assert 0 < x.shape[0] <= prog <= self.rows_max
        if self.fail_on_kick is not None and len(self.kicked_lids) == self.fail_on_kick:
            raise RuntimeError("injected kick failure")
        self._seq += 1
        y = (x.float() @ w.float().t()).to(x.dtype)
        self._active[bank] = (self._seq, y, prog)
        self.kicked_lids.append((layer, int(x.shape[0]), prog))
        return self._seq

    def wait(self, seq: int, bank: int = 0) -> None:
        assert self._active[bank][0] == seq

    def result_into(
        self,
        seq: int,
        dests,
        bank: int = 0,
        accumulate: bool = False,
        wait: bool = True,
    ) -> None:
        s, y, _prog = self._active[bank]
        assert s == seq
        for dst, c_col, n_cols in dests:
            sl = y[:, c_col : c_col + n_cols]
            if accumulate:
                dst.add_(sl)
            else:
                dst.copy_(sl)

    def retire(self, seq: int, bank: int = 0) -> None:
        s, _, _ = self._active.pop(bank)
        assert s == seq
        self.retired_count += 1

    def take_stats(self) -> list[int]:
        n = len(self.kicked_lids)
        return [n, n * 1_000_000, n * 1_200_000, 0, 0, 0]

    def counters(self) -> dict[str, int]:
        return {"chains": len(self.kicked_lids)}

    def check(self) -> None:
        assert not self._active, f"leaked active banks: {list(self._active)}"

    def close(self) -> None:
        self._active.clear()


# ---------------------------------------------------------------------------
# Gating, target parsing, Hadamard option, and plugin wiring
# ---------------------------------------------------------------------------


def test_enabled_gating(monkeypatch):
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)

    # Auto-on when NPU hardware is usable.
    monkeypatch.setattr(strix_npu, "unavailable", lambda: None)
    assert ink2_npu.enabled()

    # Off when hardware is unavailable unless forced via STRIX_ENABLE=npu.
    monkeypatch.setattr(strix_npu, "unavailable", lambda: "no /dev/accel/accel0")
    assert not ink2_npu.enabled()

    monkeypatch.setenv("STRIX_ENABLE", "npu")
    assert ink2_npu.enabled()

    monkeypatch.setenv("STRIX_ENABLE", "dense_w8,npu")
    assert ink2_npu.enabled()

    monkeypatch.setenv("STRIX_DISABLE", "npu")
    assert not ink2_npu.enabled()

    monkeypatch.setenv("STRIX_DISABLE", "all")
    assert not ink2_npu.enabled()


def test_targets_and_hadamard_parsing(monkeypatch):
    assert ink2_npu.targets("") == frozenset(("qkvr", "qkv_sep", "wo_ud"))
    assert ink2_npu.targets("qkvr,wo_ud") == frozenset(("qkvr", "wo_ud"))
    assert ink2_npu.targets("qkv_sep") == frozenset(("qkv_sep",))
    with pytest.raises(ValueError, match="STRIX_NPU_INKLING2"):
        ink2_npu.targets("qkvr,bogus")

    monkeypatch.delenv("STRIX_NPU_INKLING2_HADAMARD", raising=False)
    assert ink2_npu.hadamard_mode() == 0
    assert ink2_npu.hadamard_mode("0") == 0
    assert ink2_npu.hadamard_mode("1") == 1
    assert ink2_npu.hadamard_mode("2") == 2
    with pytest.raises(ValueError, match="STRIX_NPU_INKLING2_HADAMARD"):
        ink2_npu.hadamard_mode("3")


def test_inkling2_plugin_wires_npu():
    from strix_vllm.models.inkling2 import PLUGIN

    assert PLUGIN.name == "inkling2"
    assert "Inkling2LoopForConditionalGeneration" in PLUGIN.architectures
    assert "Inkling2ForConditionalGeneration" in PLUGIN.architectures
    assert PLUGIN.register_npu is not None


def test_register_patches_both_base_and_loop_subclass(monkeypatch):
    """Inkling2LoopModel inherits from Inkling2Model; setting `_strix_npu` on
    the base class must not prevent patching the subclass's `forward`."""
    import sys

    class _FakeAttn:
        def forward(self, *a, **kw):
            return "attn"

    class _FakeModel:
        def forward(self, *a, **kw):
            return "model"

    class _FakeLoopModel(_FakeModel):
        def forward(self, *a, **kw):
            return "loop"

    mod_attn = types.ModuleType("vllm.models.inkling2.amd.attention")
    mod_attn.Inkling2Attention = _FakeAttn
    mod_model = types.ModuleType("vllm.models.inkling2.amd.model")
    mod_model.Inkling2Model = _FakeModel
    mod_loop = types.ModuleType("vllm.models.inkling2.amd.loop")
    mod_loop.Inkling2LoopModel = _FakeLoopModel
    pkg_amd = types.ModuleType("vllm.models.inkling2.amd")
    pkg_amd.attention = mod_attn
    pkg_amd.model = mod_model
    pkg_amd.loop = mod_loop

    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.amd", pkg_amd)
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.amd.attention", mod_attn)
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.amd.model", mod_model)
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.amd.loop", mod_loop)
    monkeypatch.setenv("STRIX_ENABLE", "npu")
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.setattr(ink2_npu, "_ORIG_ATTN_FORWARD", None)
    monkeypatch.setattr(ink2_npu, "_ORIG_MODEL_FORWARD", None)
    monkeypatch.setattr(ink2_npu, "_ORIG_LOOP_FORWARD", None)

    ink2_npu.register()

    assert "_strix_npu" in _FakeAttn.__dict__
    assert "_strix_npu" in _FakeModel.__dict__
    assert "_strix_npu" in _FakeLoopModel.__dict__
    assert _FakeAttn.forward is ink2_npu._attn_forward
    assert _FakeModel.forward is not _FakeLoopModel.forward
    assert ink2_npu._ORIG_MODEL_FORWARD is not None
    assert ink2_npu._ORIG_LOOP_FORWARD is not None


# ---------------------------------------------------------------------------
# plan_layers() and estimate_pinned_bytes()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["bf16", "ct_w8g128", "ct_w4g32", "fp8"])
def test_plan_layers_24l_looped_inkling2_mini(kind):
    model = _make_inkling2_mock(kind, num_layers=24, loop_core=range(6, 18))
    plan = ink2_npu.plan_layers(model, want=ink2_npu.targets(""), pitch=_PITCH)
    assert plan is not None and not plan.empty
    assert plan.k == 2304
    assert plan.unique_ks == (2304, 3072)

    # 20 local layers for pass-0 merged qkvr.
    assert len(plan.qkvr) == 20
    assert [e.layer_idx for e in plan.qkvr] == list(_LOCAL_IDS_24)
    assert all((e.n_out, e.k_in, e.kind) == (8600, 2304, kind) for e in plan.qkvr)

    # 4 full layers (5, 11, 17, 23) + 10 core local layers (6..10, 12..16) = 14 sep qkv layers.
    expected_sep = sorted({5, 11, 17, 23} | set(range(6, 18)))
    assert len(plan.qkv_sep) == 14
    assert [e.layer_idx for e in plan.qkv_sep] == expected_sep
    assert all(
        (e.q_side, e.q_side_pad, e.k_end, e.v_end, e.k_in, e.kind)
        == (6552, 6552, 7576, 8600, 2304, kind)
        for e in plan.qkv_sep
    )

    # All 24 layers for native Multi-K wo_ud (2304 x 3072).
    assert len(plan.wo_ud) == 24
    assert all((e.n_out, e.k_in, e.kind) == (2304, 3072, kind) for e in plan.wo_ud)

    # Every layer ID across all 5 disjoint ID spaces must be unique.
    lids = (
        [e.lid for e in plan.qkvr]
        + [lid for e in plan.qkv_sep for lid in (e.q_lid, e.k_lid, e.v_lid)]
        + [e.lid for e in plan.wo_ud]
    )
    assert len(lids) == len(set(lids))

    # Pinned RAM estimate for Inkling-2-Mini (rows_max=3200, banks=3) ~ 1.19 GiB.
    est = ink2_npu.estimate_pinned_bytes(plan, rows_max=3200, banks=3)
    assert 0.80 < est["weights"] / 2**30 < 0.95
    assert 1.10 < est["total"] / 2**30 < 1.30


def test_plan_layers_non_looped_and_ineligible():
    # Non-looped Inkling2Model: only the 4 full layers need separate qkv.
    non_loop = _make_inkling2_mock("bf16", num_layers=24, loop_core=None)
    plan = ink2_npu.plan_layers(non_loop, want=ink2_npu.targets(""), pitch=_PITCH)
    assert plan is not None
    assert len(plan.qkvr) == 20
    assert [e.layer_idx for e in plan.qkv_sep] == [5, 11, 17, 23]
    assert len(plan.wo_ud) == 24

    # Non-native hidden_size returns None.
    bad_k = _make_inkling2_mock("bf16", num_layers=2, hidden_size=384, local_layer_ids=(0,))
    assert ink2_npu.plan_layers(bad_k, pitch=_PITCH) is None

    # Biased linears are skipped.
    biased = _make_inkling2_mock(
        "bf16", num_layers=2, local_layer_ids=(0,), loop_core=None, with_bias=True
    )
    p_empty = ink2_npu.plan_layers(biased, pitch=_PITCH)
    assert p_empty is not None and p_empty.empty


# ---------------------------------------------------------------------------
# Split sizing & separate-QKV partitioning
# ---------------------------------------------------------------------------


def test_pick_step_rows_exact_zero_pad_buckets():
    sizes = (512, 1536, 2432, 2944, 3200)
    assert ink2_npu._pick_step_rows(0, sizes, 1.15, 1150.0) == (0, 0)
    assert ink2_npu._pick_step_rows(2048, (), 1.15, 1150.0) == (0, 0)

    # Exact zero-pad bucket selection: s == prog across 2k / 4k / 8k (unthrottled & throttled).
    assert ink2_npu._pick_step_rows(2048, sizes, 1.15, 1150.0) == (512, 512)
    assert ink2_npu._pick_step_rows(4096, sizes, 1.15, 1150.0) == (1536, 1536)
    assert ink2_npu._pick_step_rows(8192, sizes, 1.15, 1150.0) == (3200, 3200)
    # Warm (1.15x) steps down to 2944; throttled (1.38x) steps down to 2432 cleanly.
    assert ink2_npu._pick_step_rows(8192, sizes, 1.15 * 1.15, 1150.0 * 1.15) == (2944, 2944)
    assert ink2_npu._pick_step_rows(8192, sizes, 1.15 * 1.38, 1150.0 * 1.38) == (2432, 2432)


# ---------------------------------------------------------------------------
# End-to-end FakeRuntime numerical parity (with RHT2 & H128 rotation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("had_mode", [0, 1, 2])
def test_fake_runtime_qkvr_sep_and_wo_ud_parity(had_mode):
    torch.manual_seed(42 + had_mode)
    ink2_npu._reset_state()
    try:
        # Compact native Multi-K geometry: K=512, K_o=640 (both valid_k & %128==0).
        k_in, k_o = 512, 640
        q_sz, r_sz, g_sz, s_sz, kv_sz = 640, 64, 640, 16, 128
        split_sizes = (q_sz, r_sz, g_sz, s_sz, kv_sz, kv_sz)
        q_side = sum(split_sizes[:4])  # 1360 (% 8 == 0)
        q_side_splits = (*split_sizes[:4], 0)
        v_end = sum(split_sizes)       # 1616 (% 8 == 0)

        qkvr_mod = _make_linear(v_end, k_in, "bf16")
        wo_mod = _make_linear(k_in, k_o, "bf16")

        qkvr_plan = ink2_npu.QkvrPlan(0, 0, qkvr_mod, v_end, k_in, "bf16", split_sizes)
        sep_plan = ink2_npu.SepQkvPlan(
            1, 1001, 2001, 3001, qkvr_mod, "bf16",
            q_side, q_side, q_side + kv_sz, v_end, k_in, q_side_splits,
        )
        wo_plan = ink2_npu.WoPlan(0, 4000, wo_mod, k_in, k_o, "bf16")

        w_full = qkvr_mod.weight
        weights = {
            qkvr_plan.lid: strix_npu.rotate_weight(w_full[:v_end], had_mode),
            sep_plan.q_lid: strix_npu.rotate_weight(w_full[:q_side], had_mode),
            sep_plan.k_lid: strix_npu.rotate_weight(w_full[q_side : q_side + kv_sz], had_mode),
            sep_plan.v_lid: strix_npu.rotate_weight(w_full[q_side + kv_sz : v_end], had_mode),
            wo_plan.lid: strix_npu.rotate_weight(wo_mod.weight, had_mode),
        }
        rt = _FakeNpuRuntime(weights, banks=3, rows_max=64)

        ink2_npu._State.rt = rt
        ink2_npu._State.k = k_in
        ink2_npu._State.sizes = (32, 64)
        ink2_npu._State.hadamard_by_k = {k_in: had_mode, k_o: had_mode}

        # 1) Merged qkvr row-split (n=96, prog=64, split_s=48).
        n = 96
        step = ink2_npu._StepCtx(
            n=n, prog=64, split_s=48, wo_split_s=32, first_visit=0, is_cuda=False
        )
        x = (torch.randn((n, k_in), dtype=torch.bfloat16) * 0.5).contiguous()
        got_qkvr = ink2_npu._split_row_linear(
            qkvr_plan.lid, qkvr_mod, "bf16", v_end, x, 48, 64, step, "qkvr", 0, 0
        )
        want_qkvr = (x.float() @ w_full.float().t()).to(torch.bfloat16)
        torch.testing.assert_close(got_qkvr, want_qkvr, atol=4e-2, rtol=2e-2)

        # 2) Separate (x_q, x_k, x_v): n=96, prog=64, split_s=48 ->
        #    s_kv=96 (2 chunks k + 2 chunks v = 4) + s_q=32 (1 chunk) = 5 jobs > 3 banks!
        x_q = (torch.randn((n, k_in), dtype=torch.bfloat16) * 0.5).contiguous()
        x_k = (torch.randn((n, k_in), dtype=torch.bfloat16) * 0.5).contiguous()
        x_v = (torch.randn((n, k_in), dtype=torch.bfloat16) * 0.5).contiguous()
        # Use min_q_tail-compatible n=96, split_s=48 -> rem = (384 - 192)//6 = 32;
        # call with larger n=512? Here verify partial & full paths via monkeypatch or direct sizes.
        got_sep = ink2_npu._split_qkv_separate(sep_plan, x_q, x_k, x_v, step, 1)
        assert got_sep is not None and len(got_sep) == 6
        want_q_all = (x_q.float() @ w_full[:q_side].float().t()).to(torch.bfloat16)
        want_k = (x_k.float() @ w_full[q_side : q_side + kv_sz].float().t()).to(torch.bfloat16)
        want_v = (x_v.float() @ w_full[q_side + kv_sz : v_end].float().t()).to(torch.bfloat16)
        got_q_cat = torch.cat(got_sep[:4], dim=-1)
        torch.testing.assert_close(got_q_cat, want_q_all, atol=4e-2, rtol=2e-2)
        torch.testing.assert_close(got_sep[4], want_k, atol=4e-2, rtol=2e-2)
        torch.testing.assert_close(got_sep[5], want_v, atol=4e-2, rtol=2e-2)

        # 3) Multi-K wo_ud (K_o = 640 != K_in = 512) row-split.
        x_o = (torch.randn((n, k_o), dtype=torch.bfloat16) * 0.5).contiguous()
        got_wo = ink2_npu._split_row_linear(
            wo_plan.lid, wo_mod, "bf16", k_in, x_o, 32, 64, step, "wo_ud", 0, 0
        )
        want_wo = (x_o.float() @ wo_mod.weight.float().t()).to(torch.bfloat16)
        torch.testing.assert_close(got_wo, want_wo, atol=4e-2, rtol=2e-2)

        rt.check()
    finally:
        ink2_npu._reset_state()


def test_looped_model_forward_preserves_dflash2_aux_and_decode_bypass(monkeypatch, tmp_path):
    """Verify full 3-pass looped Inkling2LoopModel forward:
    1) Decode (n < _MIN_TOKENS) bypasses NPU completely (0 kicks).
    2) Prefill (n >= _MIN_TOKENS) exercises qkvr (local pass 0), qkv_sep (full +
       loop passes 1..2), and wo_ud (all visits) with exact DFlash2
       aux_hidden_state_layers preservation and STRIX_NPU_STATS JSONL output.
    """
    torch.manual_seed(7)
    ink2_npu._reset_state()

    k_in, k_o = 512, 640
    split_sizes = [640, 64, 640, 16, 128, 128]  # total 1616
    q_side = sum(split_sizes[:4])               # 1360
    q_side_splits = [*split_sizes[:4], 0]

    class _MockSconv:
        def dynamic_taps(self, x):
            return None

    class _MockAttn(nn.Module):
        def __init__(self, is_local: bool):
            super().__init__()
            self.is_local = is_local
            self.split_sizes = list(split_sizes)
            self.q_side_splits = list(q_side_splits)
            self.qkvr = _make_linear(sum(split_sizes), k_in, "bf16")
            self.wo_ud = _make_linear(k_in, k_o, "bf16")
            self.k_sconv = _MockSconv()
            self.v_sconv = _MockSconv()

        def _project(self, x_q, x_k, x_v):
            w = self.qkvr.weight
            if x_k is x_q and x_v is x_q:
                return list((x_q @ w.t()).split(self.split_sizes, dim=-1)[:6])
            k_end = q_side + 128
            p = x_q @ w[:q_side].t()
            k = x_k @ w[q_side:k_end].t()
            v = x_v @ w[k_end : k_end + 128].t()
            return [*p.split(self.q_side_splits, dim=-1)[:4], k, v]

        def _attention(self, positions, q, r, gate, sinks, k, v, kd, vd, tau, output, pass_idx=0):
            # Deterministic nonlinear mixing of q, gate, k, v into output [n, 640].
            kv_tile = torch.cat([k, v], dim=-1)  # [n, 256]
            out_val = q * torch.sigmoid(gate)
            out_val[:, :256] = out_val[:, :256] + 0.1 * kv_tile
            output.copy_(out_val)

        def forward(self, positions, x_q, x_k=None, x_v=None, tau=None, out=None, pass_idx=0):
            if self.is_local and x_k is None:
                x_k = x_v = x_q
            q, r, gate, sinks, k, v = self._project(x_q, x_k, x_v)
            output = torch.empty(gate.shape, dtype=q.dtype, device=q.device)
            self._attention(positions, q, r, gate, sinks, k, v, None, None, tau, output, pass_idx)
            proj = output @ self.wo_ud.weight.t()
            return proj if out is None else out.copy_(proj)

    class _MockLayer(nn.Module):
        def __init__(self, is_local: bool):
            super().__init__()
            self.is_local = is_local
            self.attn = _MockAttn(is_local)

    class _MockLoopModel(nn.Module):
        def __init__(self):
            super().__init__()
            # 4 layers: 0 (local prelude), 1 (local core), 2 (full core), 3 (local coda)
            self.config = types.SimpleNamespace(
                hidden_size=k_in, num_hidden_layers=4, local_layer_ids=[0, 1, 3]
            )
            self.loop_core = range(1, 3)
            self.layers = nn.ModuleList([_MockLayer(i != 2) for i in range(4)])
            self.aux_hidden_state_layers = (1, 3, 5)

        def forward(self, positions, inputs_embeds):
            # Visits: L0(p0), L1(p0), L2(p0), L1(p1), L2(p1), L1(p2), L2(p2), L3(p0) -> 8 visits
            visits = [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (1, 2), (2, 2), (3, 0)]
            h = inputs_embeds.clone()
            aux = []
            for visit, (idx, pidx) in enumerate(visits):
                if visit in self.aux_hidden_state_layers:
                    aux.append(h.clone())
                layer = self.layers[idx]
                if pidx == 0 and layer.is_local:
                    delta = layer.attn(positions, h, pass_idx=pidx)
                else:
                    delta = layer.attn(
                        positions, h, (h * 0.9).contiguous(), (h * 1.1).contiguous(), pass_idx=pidx
                    )
                h = (h + 0.1 * delta).contiguous()
            return h, [*aux, h]

    model = _MockLoopModel()
    positions_dec = torch.arange(4)
    x_dec = (torch.randn((4, k_in), dtype=torch.bfloat16) * 0.2).contiguous()
    positions_pf = torch.arange(128)
    x_pf = (torch.randn((128, k_in), dtype=torch.bfloat16) * 0.2).contiguous()

    # Reference GPU-only outputs.
    ref_dec_out, ref_dec_aux = model(positions_dec, x_dec)
    ref_pf_out, ref_pf_aux = model(positions_pf, x_pf)

    # Wire NPU plan + FakeRuntime.
    plan = ink2_npu.plan_layers(model, want=ink2_npu.targets(""), pitch=_PITCH)
    assert plan is not None and len(plan.qkvr) == 3 and len(plan.qkv_sep) == 2 and len(plan.wo_ud) == 4

    weights = {}
    for e in plan.qkvr:
        weights[e.lid] = strix_npu.rotate_weight(e.mod.weight[: e.n_out], 1)
    for e in plan.qkv_sep:
        weights[e.q_lid] = strix_npu.rotate_weight(e.mod.weight[: e.q_side_pad], 1)
        weights[e.k_lid] = strix_npu.rotate_weight(e.mod.weight[e.q_side : e.k_end], 1)
        weights[e.v_lid] = strix_npu.rotate_weight(e.mod.weight[e.k_end : e.v_end], 1)
    for e in plan.wo_ud:
        weights[e.lid] = strix_npu.rotate_weight(e.mod.weight[: e.n_out], 1)
    rt = _FakeNpuRuntime(weights, banks=3, rows_max=64)

    for idx, layer in enumerate(model.layers):
        layer.attn._strix_npu_layer_idx = idx

    stats_file = tmp_path / "inkling2_stats.jsonl"
    monkeypatch.setattr(ink2_npu, "_MIN_TOKENS", 64)
    monkeypatch.setattr(ink2_npu, "_WO_MIN_TOKENS", 64)
    monkeypatch.setattr(ink2_npu, "_SEP_KV_MIN_TOKENS", 64)
    monkeypatch.setattr(ink2_npu, "_LAT", 0.0)
    monkeypatch.setattr(ink2_npu, "_STATS", str(stats_file))
    monkeypatch.setattr(ink2_npu, "_ORIG_ATTN_FORWARD", _MockAttn.forward)
    monkeypatch.setattr(ink2_npu, "_ORIG_LOOP_FORWARD", _MockLoopModel.forward)
    monkeypatch.setattr(ink2_npu, "_open", lambda _m: None)
    monkeypatch.setattr(ink2_npu, "_is_profile_run", lambda: False)
    monkeypatch.setattr(_MockAttn, "forward", ink2_npu._attn_forward)
    monkeypatch.setattr(_MockLoopModel, "forward", ink2_npu._loop_forward)

    try:
        ink2_npu._State.rt = rt
        ink2_npu._State.k = k_in
        ink2_npu._State.sizes = (32, 64)
        ink2_npu._State.qkvr_layers = {e.layer_idx: e for e in plan.qkvr}
        ink2_npu._State.sep_layers = {e.layer_idx: e for e in plan.qkv_sep}
        ink2_npu._State.wo_layers = {e.layer_idx: e for e in plan.wo_ud}
        ink2_npu._State.hadamard_by_k = {k_in: 1, k_o: 1}
        ink2_npu._State.keepalive = True

        # 1) Decode step (n=4 < 64): bitwise identical, 0 NPU kicks.
        dec_out, dec_aux = model(positions_dec, x_dec)
        assert len(rt.kicked_lids) == 0
        assert torch.equal(dec_out, ref_dec_out)
        assert len(dec_aux) == len(ref_dec_aux)
        for a, b in zip(dec_aux, ref_dec_aux):
            assert torch.equal(a, b)

        # 2) Prefill step (n=128 >= 64): NPU runs across all 8 visits, aux states match.
        pf_out, pf_aux = model(positions_pf, x_pf)
        assert len(rt.kicked_lids) > 0
        assert ink2_npu._State.step is None
        rt.check()

        torch.testing.assert_close(pf_out, ref_pf_out, atol=5e-2, rtol=3e-2)
        assert len(pf_aux) == len(ref_pf_aux) == 4
        for a, b in zip(pf_aux, ref_pf_aux):
            torch.testing.assert_close(a, b, atol=5e-2, rtol=3e-2)

        # Verify STRIX_NPU_STATS JSONL was written with qkvr, qkv_sep, and wo_ud sites.
        lines = stats_file.read_text().strip().splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["model"] == "inkling2" and rec["n"] == 128
        kinds = {s["kind"] for s in rec["sites"]}
        assert kinds == {"qkvr", "qkv_sep", "wo_ud"}
    finally:
        ink2_npu._reset_state()


def test_refused_kick_aborts_cleanly_without_leaking_banks(monkeypatch):
    """If a kick raises mid-qkv_sep (3-bank mode), inflight banks abort cleanly."""
    torch.manual_seed(99)
    ink2_npu._reset_state()
    monkeypatch.setattr(ink2_npu, "_SEP_KV_MIN_TOKENS", 64)
    try:
        k_in = 512
        q_side, kv_sz, v_end = 1360, 128, 1616
        qkvr_mod = _make_linear(v_end, k_in, "bf16")
        sep_plan = ink2_npu.SepQkvPlan(
            1, 1001, 2001, 3001, qkvr_mod, "bf16",
            q_side, q_side, q_side + kv_sz, v_end, k_in, (640, 64, 640, 16, 0),
        )
        w = qkvr_mod.weight
        rt = _FakeNpuRuntime(
            {
                sep_plan.q_lid: w[:q_side],
                sep_plan.k_lid: w[q_side : q_side + kv_sz],
                sep_plan.v_lid: w[q_side + kv_sz : v_end],
            },
            banks=3,
            rows_max=64,
        )
        rt.fail_on_kick = 2  # Fail on the 3rd kick (after 2 banks are inflight)
        ink2_npu._State.rt = rt
        ink2_npu._State.k = k_in
        ink2_npu._State.sizes = (64,)
        ink2_npu._State.hadamard_by_k = {k_in: 0}

        n = 128
        step = ink2_npu._StepCtx(
            n=n, prog=64, split_s=64, wo_split_s=0, first_visit=0, is_cuda=False
        )
        x = torch.randn((n, k_in), dtype=torch.bfloat16).contiguous()
        res = ink2_npu._split_qkv_separate(sep_plan, x, x, x, step, 1)
        assert res is None
        assert ink2_npu._State.failed is True
        assert ink2_npu._State.rt is None
        rt.check()  # Zero leaked active banks.
    finally:
        ink2_npu._reset_state()
