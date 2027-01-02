# SPDX-License-Identifier: GPL-3.0-only
"""CPU unit tests for Sprint 06B memory savings:

1. `STRIX_DENSE_W8_DROP_BF16=1`: frees original BF16 `weight` storage
   (`untyped_storage().nbytes() == 0`) on eligible contiguous `K % 128 == 0`
   linears after `dense_w8` validation, leaves ineligible / untargeted layers
   untouched, and routes prefill (`M > 64`) through `linear_w8a16`
   (`w8a16_dequant` + hipBLASLt) within INT8 quantization tolerance.
2. NPU weight extraction (`npu.linear_spec`, `npu.extract_bf16_rows`,
   `npu.w8_to_npu_i8`, and model-specific hooks for Muse-Glimmer, Gemma-4,
   Cascade-3, Qwen4, Qwen3.5, LFM2, Mistral5) reads seamlessly from the
   `dense_w8` INT8 copy after BF16 has been dropped.
3. `STRIX_NPU_BUDGET_GB`: deterministic ROI-ranked site selection strictly
   respects pinned-RAM budgets on both `Agent-Venus-125B` (Qwen4) and
   `Qwen3.8-27B` (Qwen3.5 dense) geometries.
"""

from __future__ import annotations

import random
import sys
import types

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

import strix  # noqa: F401 - loads torch.ops.strix
from strix_vllm import dense_w8, npu

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "model" / "hot_candidates"))
from _override import Override  # noqa: E402

OPS = torch.ops.strix
BF16 = torch.bfloat16
CU = 40


class _GPUParam(torch.nn.Parameter):
    """CPU Parameter that answers `is_cuda=True`, so `dense_w8.convert()` runs on CPU."""

    is_cuda = True


def _good_skinny(w_q, x, w_s, bias, cu, group):
    n, k = w_q.shape
    wf = w_q.to(torch.float32) - 128.0
    if group == 0:
        w = wf * w_s.to(torch.float32).reshape(n, 1)
    else:
        w = (wf.view(n, k // group, group) * w_s.to(torch.float32).unsqueeze(-1)).view(n, k)
    out = (x.to(torch.float32) @ w.t()).to(x.dtype)
    if bias is not None:
        out = out + bias
    return out


def _bad_skinny(w_q, x, w_s, bias, cu, group):
    return torch.zeros((x.shape[0], w_q.shape[0]), dtype=x.dtype, device=x.device)


def _good_stream(x, w_q, w_s, bias, group, cfg=0):
    return _good_skinny(w_q, x, w_s, bias, CU, group)


def _stub_vllm(monkeypatch, store):
    class UnquantizedLinearMethod:
        def process_weights_after_loading(self, layer):
            layer._base_pwal = True

        def apply(self, layer, x, bias=None):
            store.append(("bf16", layer))
            return F.linear(x, layer.weight, bias)

    class UnquantizedEmbeddingMethod(UnquantizedLinearMethod):
        pass

    class ParallelLMHead(torch.nn.Module):
        pass

    class LogitsProcessor:
        head_dtype = None

        def _apply_head(self, lm_head, hidden_states, embedding_bias):
            return None

    class Logger:
        def warning_once(self, msg, *args):
            store.append(("warn", msg % args if args else msg))

        def info_once(self, msg, *args):
            store.append(("info", msg % args if args else msg))

        def debug_once(self, msg, *args):
            pass

        warning = warning_once
        info = info_once
        debug = debug_once

    import strix_vllm

    monkeypatch.setattr(strix_vllm, "_model_architectures", lambda: ())

    mods = {
        "vllm.logger": {"init_logger": lambda name: Logger()},
        "vllm.model_executor.layers.linear": {
            "UnquantizedLinearMethod": UnquantizedLinearMethod
        },
        "vllm.model_executor.layers.vocab_parallel_embedding": {
            "ParallelLMHead": ParallelLMHead,
            "UnquantizedEmbeddingMethod": UnquantizedEmbeddingMethod,
        },
        "vllm.utils.platform_utils": {"num_compute_units": lambda: CU},
        "vllm.model_executor.layers.logits_processor": {
            "LogitsProcessor": LogitsProcessor
        },
    }
    for name, attrs in mods.items():
        try:
            real_mod = __import__(name, fromlist=["*"])
        except ImportError:
            mod = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(mod, k, v)
            monkeypatch.setitem(sys.modules, name, mod)
        else:
            for k, v in attrs.items():
                monkeypatch.setattr(real_mod, k, v)
    return UnquantizedLinearMethod, UnquantizedEmbeddingMethod, ParallelLMHead


def _make_layer(
    n: int,
    k: int,
    seed: int = 0,
    prefix: str = "model.layers.0.mlp.gate_up_proj",
    *,
    contiguous: bool = True,
    cls=torch.nn.Module,
):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.05).to(BF16)
    if not contiguous:
        w = w.t().contiguous().t()
        assert not w.is_contiguous()
    layer = cls()
    layer.weight = _GPUParam(w, requires_grad=False)
    layer.prefix = prefix
    return layer, w.clone()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in (
        "STRIX_DENSE_W8_DROP_BF16",
        "STRIX_DENSE_W8_MAX_GB",
        "STRIX_DENSE_W8_STREAM_MIN",
        "STRIX_DENSE_W8_CHECK",
        "STRIX_NPU_BUDGET_GB",
        "STRIX_LM_HEAD_W8",
        "STRIX_DISABLE",
        "STRIX_ENABLE",
    ):
        monkeypatch.delenv(var, raising=False)
    OPS.dispatch_init("dense_w8")
    OPS.dispatch_init("linear")
    monkeypatch.setattr(dense_w8, "_BY_WEIGHT", {})
    monkeypatch.setattr(dense_w8, "_STREAM", {"on": False, "min": None})
    yield monkeypatch
    OPS.dispatch_init("dense_w8")
    OPS.dispatch_init("linear")


# ---------------------------------------------------------------------------
# 1. STRIX_DENSE_W8_DROP_BF16: storage freeing & eligibility
# ---------------------------------------------------------------------------


def test_drop_bf16_frees_storage_when_enabled_and_eligible(clean_env):
    clean_env.setenv("STRIX_ENABLE", "dense_w8,dense_w8_verify")
    clean_env.setenv("STRIX_DENSE_W8_DROP_BF16", "1")
    store = []
    lin_cls, emb_cls, lm_head_cls = _stub_vllm(clean_env, store)
    dense_w8.register()

    elig, orig_elig = _make_layer(64, 256, seed=1)
    bad_k, orig_bad_k = _make_layer(64, 192, seed=2)  # K % 128 != 0
    non_contig, _ = _make_layer(64, 256, seed=3, contiguous=False)
    # Cache-aliasing row-padded Parameter (stride(0) > K, _base is None), as
    # vLLM's maybe_pad_weight_avoid_cache_aliasing() produces on gfx1151.
    padded_layer, _ = _make_layer(64, 256, seed=6)
    padded_layer.weight.data = F.pad(padded_layer.weight.data, (0, 64))[..., :-64]
    assert not padded_layer.weight.is_contiguous() and padded_layer.weight._base is None
    hc_down, _ = _make_layer(
        64, 256, seed=4, prefix="model.layers.0.attn_hc.input_mix_weight_down"
    )
    head, _ = _make_layer(64, 256, seed=5, prefix="lm_head", cls=lm_head_cls)

    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", _good_skinny)
    try:
        lin = lin_cls()
        for layer in (elig, bad_k, non_contig, padded_layer, hc_down):
            lin.process_weights_after_loading(layer)
        emb_cls().process_weights_after_loading(head)
    finally:
        ov.undo()

    # Eligible layers (contiguous and owned non-contiguous/padded Parameters):
    # BF16 storage completely freed, metadata intact, INT8 copy ready.
    for layer in (elig, non_contig, padded_layer):
        assert dense_w8.dropped(layer) is True
        assert layer.weight.untyped_storage().nbytes() == 0
        assert layer.weight.numel() == 0
        assert layer.weight.dtype == BF16
        assert layer.weight.dim() == 2
        assert layer.weight.requires_grad is False
        assert hasattr(layer, "_strix_w8") and layer._strix_w8[2] == 128
        assert tuple(layer._strix_w8[0].shape) == (64, 256)
        assert layer.weight.data_ptr() not in dense_w8._BY_WEIGHT
    # PyTorch parameter inspection & state_dict must not crash.
    sd = elig.state_dict()
    assert "weight" in sd and sd["weight"].numel() == 0
    assert [p.dtype for p in elig.parameters()] == [BF16]

    # View / slice tensor (_base is not None) must still be rejected.
    base_buf = torch.randn(128, 256, dtype=BF16)
    view_slice = base_buf[:64]
    assert view_slice._base is not None
    w_q_elig, w_s_elig, grp_elig, _ = elig._strix_w8
    assert dense_w8.can_drop_bf16(elig, view_slice, w_q_elig, w_s_elig, grp_elig) is False

    # Ineligible layers: BF16 storage untouched.
    for layer, expected_nbytes in (
        (bad_k, orig_bad_k.numel() * orig_bad_k.element_size()),
        (hc_down, 64 * 256 * 2),
        (head, 64 * 256 * 2),
    ):
        assert dense_w8.dropped(layer) is False
        assert layer.weight.untyped_storage().nbytes() == expected_nbytes
        assert layer.weight.shape == ((64, 192) if layer is bad_k else (64, 256))
        assert layer.weight.data_ptr() in dense_w8._BY_WEIGHT


def test_drop_bf16_off_keeps_bf16_storage_untouched(clean_env):
    clean_env.setenv("STRIX_ENABLE", "dense_w8,dense_w8_verify")
    clean_env.setenv("STRIX_DENSE_W8_DROP_BF16", "0")
    store = []
    lin_cls, _, _ = _stub_vllm(clean_env, store)
    dense_w8.register()

    layer, orig = _make_layer(64, 256, seed=7)
    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", _good_skinny)
    try:
        lin_cls().process_weights_after_loading(layer)
    finally:
        ov.undo()

    assert dense_w8.dropped(layer) is False
    assert layer.weight.untyped_storage().nbytes() == orig.numel() * orig.element_size()
    assert torch.equal(layer.weight.data, orig)
    assert layer.weight.data_ptr() in dense_w8._BY_WEIGHT


def test_drop_bf16_keeps_bf16_when_load_check_disagrees(clean_env):
    clean_env.setenv("STRIX_ENABLE", "dense_w8")
    clean_env.setenv("STRIX_DENSE_W8_DROP_BF16", "1")
    store = []
    lin_cls, _, _ = _stub_vllm(clean_env, store)
    dense_w8.register()

    layer, orig = _make_layer(64, 256, seed=8)
    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", _bad_skinny)
    try:
        lin_cls().process_weights_after_loading(layer)
    finally:
        ov.undo()

    assert getattr(layer, "_strix_w8", None) is None
    assert dense_w8.dropped(layer) is False
    assert layer.weight.untyped_storage().nbytes() == orig.numel() * orig.element_size()


def test_drop_bf16_ignores_default_max_bytes_unless_explicit(clean_env):
    clean_env.setenv("STRIX_ENABLE", "dense_w8")
    clean_env.setenv("STRIX_DENSE_W8_DROP_BF16", "1")
    clean_env.setattr(dense_w8, "_MAX_BYTES", 1)  # tiny default cap
    store = []
    lin_cls, _, _ = _stub_vllm(clean_env, store)
    dense_w8.register()

    layer, _ = _make_layer(64, 256, seed=9)
    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", _good_skinny)
    try:
        lin_cls().process_weights_after_loading(layer)
    finally:
        ov.undo()

    assert dense_w8.dropped(layer) is True
    assert layer.weight.untyped_storage().nbytes() == 0

    # Explicit STRIX_DENSE_W8_MAX_GB is still enforced.
    clean_env.setenv("STRIX_DENSE_W8_MAX_GB", "0.000001")
    layer2, orig2 = _make_layer(64, 256, seed=10)
    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", _good_skinny)
    try:
        lin_cls().process_weights_after_loading(layer2)
    finally:
        ov.undo()
    assert getattr(layer2, "_strix_w8", None) is None
    assert layer2.weight.untyped_storage().nbytes() == orig2.numel() * orig2.element_size()


# ---------------------------------------------------------------------------
# 2. Prefill routing (`w8a16_dequant` + hipBLASLt) & numerical parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_bias", [False, True])
def test_dropped_layer_prefill_uses_w8a16_dequant_and_matches_bf16(clean_env, with_bias):
    clean_env.setenv("STRIX_ENABLE", "dense_w8,dense_w8_verify")
    clean_env.setenv("STRIX_DENSE_W8_DROP_BF16", "1")
    store = []
    lin_cls, _, _ = _stub_vllm(clean_env, store)
    dense_w8.register()

    layer, orig_w = _make_layer(128, 512, seed=12)
    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", _good_skinny)
    ov.replace("w8a16_stream_gemm", _good_stream)
    try:
        lin = lin_cls()
        lin.process_weights_after_loading(layer)
        assert dense_w8.dropped(layer) is True
        assert layer.weight.untyped_storage().nbytes() == 0

        w_q, w_s, group, cu = layer._strix_w8
        g = torch.Generator().manual_seed(99)
        bias = (torch.randn(128, generator=g) * 0.1).to(BF16) if with_bias else None

        # Prefill M > 64: linear_w8a16_choose selects w8a16_dequant.
        x_prefill = (torch.randn(96, 512, generator=g) * 0.25).to(BF16)
        kernel_name, cfg = OPS.linear_w8a16_choose(x_prefill, w_q, w_s, bias, cu, group)
        assert kernel_name == "w8a16_dequant" and cfg == 0

        # Execute dropped prefill forward (2D & 3D) and compare against original BF16.
        got = lin.apply(layer, x_prefill, bias)
        want = F.linear(x_prefill, orig_w, bias)
        assert got.shape == want.shape and got.dtype == BF16
        rel_err = float((got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-6))
        cos = float(F.cosine_similarity(got.float().reshape(-1), want.float().reshape(-1), dim=0))
        assert rel_err < 0.015, f"prefill rel_err too high: {rel_err}"
        assert cos > 0.9995, f"prefill cosine too low: {cos}"

        # 3D batch shape [2, 40, 512] (M = 80 > 64).
        x_3d = (torch.randn(2, 40, 512, generator=g) * 0.25).to(BF16)
        got_3d = lin.apply(layer, x_3d, bias)
        want_3d = F.linear(x_3d, orig_w, bias)
        assert got_3d.shape == (2, 40, 128)
        rel_3d = float(
            (got_3d.float() - want_3d.float()).norm() / want_3d.float().norm().clamp_min(1e-6)
        )
        assert rel_3d < 0.015

        # Decode M = 4 (skinny) & verify M = 16 (stream) & empty M = 0.
        x_dec = (torch.randn(4, 512, generator=g) * 0.25).to(BF16)
        got_dec = lin.apply(layer, x_dec, bias)
        want_dec = F.linear(x_dec, orig_w, bias)
        assert (
            float((got_dec.float() - want_dec.float()).norm() / want_dec.float().norm().clamp_min(1e-6))
            < 0.015
        )

        x_ver = (torch.randn(16, 512, generator=g) * 0.25).to(BF16)
        got_ver = lin.apply(layer, x_ver, bias)
        want_ver = F.linear(x_ver, orig_w, bias)
        assert (
            float((got_ver.float() - want_ver.float()).norm() / want_ver.float().norm().clamp_min(1e-6))
            < 0.015
        )

        x_empty = torch.empty((0, 512), dtype=BF16)
        got_empty = lin.apply(layer, x_empty, bias)
        assert got_empty.shape == (0, 128) and got_empty.dtype == BF16
    finally:
        ov.undo()


def test_dropped_layer_meta_fake_tensor_symbolic_m(clean_env):
    clean_env.setenv("STRIX_ENABLE", "dense_w8")
    clean_env.setenv("STRIX_DENSE_W8_DROP_BF16", "1")
    store = []
    lin_cls, _, _ = _stub_vllm(clean_env, store)
    dense_w8.register()

    layer, _ = _make_layer(96, 256, seed=13)
    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", _good_skinny)
    try:
        lin = lin_cls()
        lin.process_weights_after_loading(layer)
        assert dense_w8.dropped(layer) is True
        with FakeTensorMode():
            x_meta = torch.empty((77, 256), dtype=BF16, device="meta")
            w_q, w_s, group, cu = layer._strix_w8
            w_q_meta = torch.empty(w_q.shape, dtype=w_q.dtype, device="meta")
            w_s_meta = torch.empty(w_s.shape, dtype=w_s.dtype, device="meta")
            out = OPS.linear_w8a16(
                x_meta, w_q_meta, w_s_meta, None, cu, group
            )
            assert tuple(out.shape) == (77, 96) and out.dtype == BF16
    finally:
        ov.undo()


# ---------------------------------------------------------------------------
# 3. NPU weight extraction after BF16 drop (shared + all model hooks)
# ---------------------------------------------------------------------------


def test_npu_extractors_read_dense_w8_after_drop(clean_env):
    clean_env.setenv("STRIX_ENABLE", "dense_w8")
    clean_env.setenv("STRIX_DENSE_W8_DROP_BF16", "1")
    store = []
    lin_cls, _, _ = _stub_vllm(clean_env, store)
    dense_w8.register()

    layer, orig_w = _make_layer(128, 512, seed=21)
    layer.bias = None
    layer.tp_size = 1
    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", _good_skinny)
    try:
        lin_cls().process_weights_after_loading(layer)
    finally:
        ov.undo()

    assert dense_w8.dropped(layer) is True
    assert layer.weight.untyped_storage().nbytes() == 0

    # Shared npu.py API
    p8 = npu.dense_w8_dropped_params(layer)
    assert p8 is not None and p8[2] == 128
    assert npu.w8_packed_params(layer) is not None
    spec = npu.linear_spec(layer)
    assert spec == (128, 512, "ct_w8g128")

    full_w = npu.extract_bf16_rows(layer, spec[2])
    assert full_w.shape == (128, 512) and full_w.dtype == BF16
    rel = float((full_w.float() - orig_w.float()).norm() / orig_w.float().norm().clamp_min(1e-6))
    assert rel < 0.015

    sub_w = npu.extract_bf16_rows(layer, spec[2], 16, 80)
    assert torch.equal(sub_w, full_w[16:80])

    # Chunked direct W8 -> NPU i8 helper matches full-matrix dequant + per-row quantize.
    w_q, w_s, gs = p8
    codes_chunked, scales_chunked = npu.w8_to_npu_i8(w_q, w_s, gs, hadamard=0, chunk_rows=24)
    assert codes_chunked.shape == (128, 512) and codes_chunked.dtype == torch.int8
    assert scales_chunked.shape == (128,) and scales_chunked.dtype == torch.float32
    wf = full_w.float()
    ref_s = wf.abs().amax(dim=1) / 127.0
    ref_c = torch.where(
        ref_s[:, None] > 0,
        (wf / torch.where(ref_s > 0, ref_s, torch.ones_like(ref_s))[:, None])
        .round()
        .clamp(-127, 127),
        0.0,
    ).to(torch.int8)
    assert torch.equal(codes_chunked, ref_c)
    assert torch.allclose(scales_chunked, ref_s, atol=0.0, rtol=0.0)

    # Chunked helper with Hadamard mode 1 & 2 matches rotate_bf16(full_w).
    for hmode in (1, 2):
        c_h, s_h = npu.w8_to_npu_i8(w_q, w_s, gs, hadamard=hmode, chunk_rows=32)
        rot_ref = npu.rotate_bf16(full_w, hmode).float()
        rec_h = c_h.float() * s_h.unsqueeze(1)
        rel_h = float((rec_h - rot_ref).norm() / rot_ref.norm().clamp_min(1e-6))
        assert rel_h < 0.015

    # Per-channel (group_size=0, hadamard=0) zero-dequant sign-bit flip path.
    q_pc = torch.randint(1, 255, (32, 256), dtype=torch.uint8)
    s_pc = torch.rand(32, dtype=BF16) * 0.1
    c_pc, sc_pc = npu.w8_to_npu_i8(q_pc, s_pc, 0, hadamard=0)
    assert torch.equal(c_pc, q_pc.bitwise_xor(0x80).view(torch.int8))
    assert torch.equal(sc_pc, s_pc.float())

    # Model-specific NPU hook audits:
    from strix_vllm.models.cascade import npu as cascade_npu
    from strix_vllm.models.gemma4 import npu as gemma4_npu
    from strix_vllm.models.lfm2 import npu as lfm2_npu
    from strix_vllm.models.mistral5 import npu as mistral5_npu
    from strix_vllm.models.muse_glimmer import npu as muse_npu
    from strix_vllm.models.qwen3_5 import banks3_npu as q35_b3_npu
    from strix_vllm.models.qwen3_5 import npu as q35_npu
    from strix_vllm.models.qwen4 import npu as q4_npu

    # Muse-Glimmer
    assert muse_npu._linear_kind(layer, 128, 512) == "ct_w8g128"
    assert torch.equal(muse_npu._extract_bf16_rows(layer, "ct_w8g128", 64), full_w[:64])

    # Gemma-4
    assert gemma4_npu._linear_spec(layer, 128, 512) == (128, 512, "ct_w8g128")
    assert torch.equal(gemma4_npu._extract_bf16_rows(layer, "ct_w8g128", 0, 64), full_w[:64])
    g_w, g_s = gemma4_npu._gpu_weight_refs(layer, "ct_w8g128")
    assert g_w is w_q and g_s is w_s

    # Cascade-3
    assert cascade_npu._linear_ok(layer, 512, 16800, require_cuda=False) == (128, "ct_w8g128")
    assert cascade_npu._linear_ok(layer, 512, 16800, require_cuda=True) is None
    # Verify Cascade's GPU tail helper routes dropped layer through mod(x), not mod.weight.
    called_mod = []
    layer.forward = lambda x: (called_mod.append(x.shape) or (x @ full_w.t(), None))
    x_tail = torch.randn(8, 512, dtype=BF16)
    out_tail = torch.empty(8, 128, dtype=BF16)
    cascade_npu._gpu_linear_into(layer, x_tail, out_tail)
    assert called_mod == [torch.Size([8, 512])]
    assert torch.equal(out_tail, x_tail @ full_w.t())

    # Qwen4
    assert q4_npu._linear_spec(layer) == (128, 512, "w8a16")
    assert q4_npu._is_bf16_linear(layer) is False
    assert torch.equal(q4_npu._module_bf16_weight(layer), full_w)

    # Qwen3.5 + banks3
    assert q35_npu._module_spec(layer) == (128, 512, "w8a16")
    assert torch.equal(q35_npu._module_npu_weight(layer), full_w)
    assert q35_b3_npu._is_bf16_linear(layer) is False

    # LFM2
    assert lfm2_npu._is_bf16_linear(layer) is False

    # Mistral5
    assert mistral5_npu._linear_spec(layer, 512) == (128, 512, "ct_w8g128")
    assert torch.equal(mistral5_npu._extract_bf16_slice(layer, "ct_w8g128", 64), full_w[:64])


# ---------------------------------------------------------------------------
# 4. STRIX_NPU_BUDGET_GB: parsing, estimation, ROI ranking, determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [None, "", "0", "0.0", "off", "NONE", "unlimited"])
def test_budget_bytes_unlimited(clean_env, raw):
    if raw is not None:
        clean_env.setenv("STRIX_NPU_BUDGET_GB", raw)
    assert npu.budget_bytes() is None


def test_budget_bytes_valid_and_invalid(clean_env):
    assert npu.budget_bytes("2.5") == int(2.5 * (1 << 30))
    clean_env.setenv("STRIX_NPU_BUDGET_GB", "4")
    assert npu.budget_bytes() == 4 * (1 << 30)
    for bad in ("-1", "abc", "nan", "inf"):
        with pytest.raises(ValueError, match="STRIX_NPU_BUDGET_GB"):
            npu.budget_bytes(bad)


def test_budget_panel_and_arena_estimates():
    # At K = 2560, one 1200-col panel is exact 3,072,000 bytes (page-aligned).
    assert npu.estimate_panel_bytes(1200, 2560) == 3_072_000
    assert npu.estimate_panel_bytes(1201, 2560) == 2 * 3_072_000
    assert npu.estimate_panel_bytes(16480, 2560) == 14 * 3_072_000
    assert npu.estimate_panel_bytes(14400, (2560, 2560)) == 24 * 3_072_000
    arena = npu.estimate_arena_bytes(8192, 2560, 2, (npu.GDN_IN, npu.QSA_IN))
    assert 0.8 * (1 << 30) < arena < 1.3 * (1 << 30)


def test_budget_selection_strict_cap_roi_and_determinism_125b():
    """Agent-Venus-125B geometry: 60 GDN in_proj (16480x2560) + 18 QSA qkv (13312x2560)."""
    arena = npu.estimate_arena_bytes(8192, 2560, 2, (npu.GDN_IN, npu.QSA_IN))
    cands = []
    for i in range(2, 80):
        is_qsa = (i % 4 == 3)
        n_live = 13312 if is_qsa else 16480
        grp = "qkv" if is_qsa else "in_proj"
        cands.append(
            npu.NpuSiteCandidate(
                site_id=f"L{i}",
                group=grp,
                layer_idx=i,
                pinned_bytes=npu.estimate_panel_bytes(n_live, 2560),
                flops=2.0 * n_live * 2560,
                priority=npu.SITE_PRIORITY[grp],
            )
        )

    full_selected, full_bytes = npu.select_sites_under_budget(cands, None, arena_bytes=arena)
    assert len(full_selected) == len(cands)
    assert 4.0 * (1 << 30) < full_bytes < 5.0 * (1 << 30)

    # Cap to 2.5 GiB -> strictly under budget, prioritizes GDN in_proj over QSA qkv.
    cap = int(2.5 * (1 << 30))
    kept, est = npu.select_sites_under_budget(cands, cap, arena_bytes=arena)
    assert len(kept) > 0 and len(kept) < len(cands)
    assert est <= cap
    assert arena + sum(c.pinned_bytes for c in kept) == est
    assert all(c.group == "in_proj" for c in kept)

    # Deterministic regardless of input shuffle.
    rng = random.Random(42)
    shuffled = list(cands)
    rng.shuffle(shuffled)
    kept2, est2 = npu.select_sites_under_budget(shuffled, cap, arena_bytes=arena)
    assert {c.site_id for c in kept2} == {c.site_id for c in kept}
    assert est2 == est

    # Budget smaller than arena -> selects nothing cleanly.
    empty_kept, empty_est = npu.select_sites_under_budget(cands, arena - 1, arena_bytes=arena)
    assert empty_kept == [] and empty_est == 0


def test_qwen35_dense_27b_apply_dense_budget_prioritizes_highest_roi():
    """Qwen3.8-27B dense geometry (~13.7+ GiB full across gate_up, in_proj, qkv, out, down)."""
    from strix_vllm.models.qwen3_5 import npu as q35_npu

    def _fake_mod(n, k):
        m = types.SimpleNamespace(weight=torch.empty((n, k), dtype=BF16), bias=None, tp_size=1)
        return m

    layers = []
    for idx in range(64):
        is_attn = (idx % 4 == 3)
        layer = types.SimpleNamespace(
            layer_type="full_attention" if is_attn else "linear_attention",
            mlp=types.SimpleNamespace(
                gate_up_proj=_fake_mod(34816, 5120),
                down_proj=_fake_mod(5120, 17408),
                act_fn=lambda x: x,
            ),
        )
        if is_attn:
            layer.self_attn = types.SimpleNamespace(
                qkv_proj=_fake_mod(10240, 5120),
                o_proj=_fake_mod(5120, 6144),
            )
        else:
            layer.linear_attn = types.SimpleNamespace(
                in_proj_qkvz=_fake_mod(16384, 5120),
                in_proj_ba=_fake_mod(96, 5120),
                out_proj=_fake_mod(5120, 6144),
            )
        layers.append(layer)
    model = types.SimpleNamespace(layers=layers)

    dense_plan = q35_npu.plan_dense_layers(model, gateup_cols=14400, down_cols=2400, out_cols=2400)
    assert len(dense_plan["gateup_layers"]) == 64
    assert len(dense_plan["gdn_layers"]) == 47  # idx != 0
    assert len(dense_plan["qkv_layers"]) == 16
    assert len(dense_plan["out_layers"]) == 64
    assert len(dense_plan["down_layers"]) == 64

    # 8.0 GiB cap: keeps all 64 gate_up first, then GDN in_proj, drops low-ROI down & out.
    cap_8g = int(8.0 * (1 << 30))
    pruned_8g, est_8g = q35_npu.apply_dense_budget(model, dense_plan, cap_8g)
    assert est_8g <= cap_8g
    assert len(pruned_8g["gateup_layers"]) == 64
    assert len(pruned_8g["gdn_layers"]) > 0
    assert len(pruned_8g["down_layers"]) == 0
    assert len(pruned_8g["out_layers"]) == 0

    # Tighter 4.0 GiB cap: stays strictly under 4 GiB, keeps only highest-ROI gate_up subset.
    cap_4g = int(4.0 * (1 << 30))
    pruned_4g, est_4g = q35_npu.apply_dense_budget(model, dense_plan, cap_4g)
    assert est_4g <= cap_4g
    assert 0 < len(pruned_4g["gateup_layers"]) < 64
    assert len(pruned_4g["gdn_layers"]) == 0
    assert len(pruned_4g["qkv_layers"]) == 0
    assert len(pruned_4g["out_layers"]) == 0
    assert len(pruned_4g["down_layers"]) == 0


def test_qwen35_assemble_layer_skips_fast_bf16_path_when_dropped(monkeypatch):
    """Dropped bf16 (0, 0) placeholders must not enter _assemble(ws) mm path."""
    from strix_vllm.models.qwen3_5 import npu as q35_npu

    def _make_dropped(n, k):
        class _Mod:
            def __init__(self):
                self.weight = torch.empty((0, 0), dtype=BF16)
                self._strix_w8_dropped = True
                self._strix_w8 = (
                    torch.zeros((n, k), dtype=torch.uint8),
                    torch.ones((n, k // 128), dtype=BF16),
                    128,
                    40,
                )
                self.called = 0

            def __call__(self, x):
                self.called += 1
                return torch.full((x.shape[0], n), 2.0, dtype=x.dtype)

        return _Mod()

    qkvz = _make_dropped(64, 256)
    ba = _make_dropped(32, 256)
    layer = types.SimpleNamespace(
        layer_type="linear_attention",
        linear_attn=types.SimpleNamespace(in_proj_qkvz=qkvz, in_proj_ba=ba),
    )

    called_into = []

    class _FakeGroup:
        def assemble_q35(self, *args):
            raise AssertionError("must not call bf16 assemble_q35 on dropped (0,0) weights")

        def assemble_q35_into(self, k, seqs, bank, outs):
            called_into.append((k, [tuple(o.shape) for o in outs]))
            return outs

    monkeypatch.setattr(q35_npu, "_group", lambda: _FakeGroup())
    x = torch.zeros((10, 256), dtype=BF16)
    outs = q35_npu._assemble_layer(layer, x, 6, (1,), 0)
    assert called_into == [(6, [(10, 64), (10, 32)])]
    assert qkvz.called == 1 and ba.called == 1
    assert tuple(outs[0].shape) == (10, 64) and float(outs[0][6, 0]) == 2.0
    assert tuple(outs[1].shape) == (10, 32) and float(outs[1][6, 0]) == 2.0
