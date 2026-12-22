# SPDX-License-Identifier: GPL-3.0-only
"""draft_head: int4 shortlist head of a DFlash 2 draft (STRIX_DRAFT_HEAD_W4)
and the drop of dense_w8 copies the draft loader orphaned. CPU tests for the
quantizer, the shortlist / rescore logic and the cleanup; the int4 kernel
path on gfx1151 only."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch


def _load_draft_head():
    """This checkout's strix_vllm/draft_head.py by path (an image's installed
    plugin may predate it); its own imports resolve to the installed package."""
    path = Path(__file__).resolve().parents[1] / "python/strix_vllm/draft_head.py"
    spec = importlib.util.spec_from_file_location("strix_test_draft_head", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dh = _load_draft_head()


def test_w4_env(monkeypatch):
    for v, want in (("", 0), ("0", 0), ("off", 0), ("1", 128), ("on", 128), ("32", 32),
                    ("64", 64), ("128", 128), ("48", 0), ("x", 0)):
        monkeypatch.setenv("STRIX_DRAFT_HEAD_W4", v)
        assert dh.w4_group() == want, v
    monkeypatch.delenv("STRIX_DRAFT_HEAD_W4")
    assert dh.w4_group() == 0
    monkeypatch.setenv("STRIX_DRAFT_HEAD_W4_K", "32")
    assert dh.w4_k() == 32
    monkeypatch.setenv("STRIX_DRAFT_HEAD_W4_K", "bad")
    assert dh.w4_k() == dh.DEFAULT_W4_K


@pytest.mark.parametrize("group", dh.W4_GROUPS)
def test_quantize_w4_bounds(group):
    g = torch.Generator().manual_seed(0)
    w = (torch.randn(96, 256, generator=g) * 0.05).to(torch.bfloat16)
    w[3, :group] = 0  # an all-zero group keeps a finite scale
    q, s = dh.quantize_w4(w, group)
    assert q.dtype == torch.int32 and q.shape == w.shape
    assert int(q.min()) >= 1 and int(q.max()) <= 15
    assert s.dtype == w.dtype and s.shape == (96, 256 // group)
    assert torch.isfinite(s.float()).all() and (s.float() > 0).all()
    deq = dh.dequantize_w4(q, s, group)
    err = (deq - w.float()).abs().view(96, -1, group)
    assert (err <= s.float()[..., None] * 0.5 + 1e-6).all()
    assert (deq[3, :group] == 0).all()
    with pytest.raises(ValueError):
        dh.quantize_w4(w[:, :100], 128)


def _head(v=1000, k=64, seed=0, dtype=torch.float32):
    # fp32 on the CPU: no bf16 ties at the top-k cut, so ids compare exactly.
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(v, k, generator=g) * 0.2).to(dtype)
    x = torch.randn(3, k, generator=g).to(dtype)
    return w, x


def _exact(x, w):
    return (x.float() @ w.float().t()).to(x.dtype).float()


def test_shortlist_exact_approx_matches_full_topk():
    w, x = _head()
    ids, vals = dh.shortlist_topk(x, lambda t: t @ w.t(), w, w.shape[0], 64, 16)
    ref_vals, ref_ids = torch.topk(_exact(x, w), 16, dim=-1)
    assert ids.dtype == torch.int64 and vals.dtype == torch.float32
    assert torch.equal(ids.sort(-1).values, ref_ids.sort(-1).values)
    torch.testing.assert_close(vals, ref_vals, rtol=1e-5, atol=1e-6)


def test_shortlist_rescore_recovers_exact_values_from_noisy_logits():
    w, x = _head(seed=1)
    exact = _exact(x, w)
    g = torch.Generator().manual_seed(2)
    noise = torch.randn(exact.shape, generator=g) * 0.02

    def approx(t):
        return (t.float() @ w.float().t() + noise).to(t.dtype)

    ids, vals = dh.shortlist_topk(x, approx, w, w.shape[0], 64, 16)
    ref_vals, ref_ids = torch.topk(exact, 16, dim=-1)
    # The exact top 16 lies in the noisy top 64, so the rescored result is the
    # exact head's.
    assert torch.equal(ids.sort(-1).values, ref_ids.sort(-1).values)
    torch.testing.assert_close(vals, ref_vals, rtol=1e-5, atol=1e-6)
    # Without rescoring the values are the approximate ones.
    ids_raw, vals_raw = dh.shortlist_topk(x, approx, w, w.shape[0], 64, 16, rescore=False)
    raw_vals, raw_ids = torch.topk(approx(x).float(), 16, dim=-1)
    assert torch.equal(ids_raw, raw_ids) and torch.equal(vals_raw, raw_vals)


def test_shortlist_vocab_cut_scale_softcap():
    w, x = _head(v=1024, seed=3)
    vocab = 1000
    w = w.clone()
    w[vocab:] = 10.0  # padding rows would win if not cut
    ids, vals = dh.shortlist_topk(x, lambda t: t @ w.t(), w, vocab, 32, 8, scale=0.5,
                                  soft_cap=2.0)
    assert int(ids.max()) < vocab
    ref_vals, _ = torch.topk(_exact(x, w)[:, :vocab], 8, dim=-1)
    want = torch.tanh(ref_vals * 0.5 / 2.0) * 2.0
    torch.testing.assert_close(vals, want, rtol=1e-6, atol=1e-6)


def test_drop_orphan_w8(monkeypatch):
    from strix_vllm import dense_w8

    table = {}
    monkeypatch.setattr(dense_w8, "_BY_WEIGHT", table)
    model = torch.nn.Linear(32, 16)
    gone = torch.nn.Linear(32, 16)
    old = torch.nn.Linear(8, 8)
    entry = (torch.zeros(16, 32, dtype=torch.uint8), torch.zeros(16, 1, dtype=torch.bfloat16))
    table[old.weight.data_ptr()] = entry  # made before the draft load
    before = dh._w8_keys()
    table[model.weight.data_ptr()] = entry
    table[gone.weight.data_ptr()] = entry
    freed = dh.drop_orphan_w8(model, before)
    assert freed == 16 * 32 + 16 * 2
    assert set(table) == {old.weight.data_ptr(), model.weight.data_ptr()}


def _after_load_probe(monkeypatch, w4_installs: bool):
    """_after_load with its three steps recorded, the two head paths faked."""
    order: list[str] = []

    def w4_head(model, target_model):
        order.append("w4")
        if w4_installs:
            model._strix_draft_head_w4 = (None, None)
        return model

    def fp8_head_copy(model, target_model, vllm_config):
        order.append("fp8")
        return model

    monkeypatch.setattr(dh, "disabled", lambda name: False)
    monkeypatch.setattr(dh, "drop_orphan_w8", lambda m, b: order.append("drop") or 0)
    monkeypatch.setattr(dh, "_w4_head", w4_head)
    monkeypatch.setattr(dh, "_fp8_head_copy", fp8_head_copy)
    return order


def test_after_load_tries_the_int4_head_before_the_fp8_copy(monkeypatch):
    """The int4 shortlist reads the target's bf16 head; an FP8 copy on top of
    it would be a second one-byte copy of the same head."""
    order = _after_load_probe(monkeypatch, w4_installs=True)
    model = torch.nn.Module()
    out = dh._after_load(model, torch.nn.Module(), types.SimpleNamespace(), set())
    assert order == ["drop", "w4"]
    assert out is model
    assert model._strix_draft_head_w4 is not None


def test_after_load_falls_back_to_the_fp8_copy(monkeypatch):
    """STRIX_DRAFT_HEAD_W4 off (or a head that does not qualify): the FP8 copy
    is still made, after the int4 attempt."""
    order = _after_load_probe(monkeypatch, w4_installs=False)
    model = torch.nn.Module()
    dh._after_load(model, torch.nn.Module(), types.SimpleNamespace(), set())
    assert order == ["drop", "w4", "fp8"]
    assert not hasattr(model, "_strix_draft_head_w4")


def test_after_load_cleans_orphans_even_when_draft_head_is_disabled(monkeypatch):
    """STRIX_DISABLE=draft_head keeps the draft on the target's head, but the
    dense_w8 copy of the head the loader replaced still has to go."""
    order = _after_load_probe(monkeypatch, w4_installs=True)
    monkeypatch.setattr(dh, "disabled", lambda name: name == "draft_head")
    model = torch.nn.Module()
    dh._after_load(model, torch.nn.Module(), types.SimpleNamespace(), set())
    assert order == ["drop"]


def _gemma4_speculator(monkeypatch, load):
    """A stand-in for the fork's Gemma4Speculator module."""
    module = types.ModuleType("vllm.v1.worker.gpu.spec_decode.gemma4.speculator")
    module.Gemma4Speculator = type("Gemma4Speculator", (), {"load_draft_model": load})
    monkeypatch.setitem(
        sys.modules, "vllm.v1.worker.gpu.spec_decode.gemma4.speculator", module
    )
    return module


def test_gemma4_mtp_wrapper_drops_the_head_it_replaced(monkeypatch):
    """The MTP drafter swaps its own LM head for the target's inside the
    loader, so the dense_w8 copy of the head vLLM allocated for it is orphaned
    there, after the draft's parameters are what the model holds."""
    from strix_vllm import dense_w8

    table: dict[int, tuple] = {}
    monkeypatch.setattr(dense_w8, "_BY_WEIGHT", table)
    monkeypatch.setattr(dh, "w4_group", lambda: 0)
    drafted = torch.nn.Module()
    gone = torch.nn.Linear(8, 8)
    entry = (torch.zeros(8, 8, dtype=torch.uint8), torch.zeros(8, 1, dtype=torch.bfloat16))

    def load(self, target_model, target_attn_layer_names):
        table[gone.weight.data_ptr()] = entry  # converted by dense_w8, then replaced
        return drafted

    module = _gemma4_speculator(monkeypatch, load)
    dh._register_gemma4_mtp()
    wrapped = module.Gemma4Speculator.load_draft_model
    assert getattr(wrapped, "strix_wrapped", False)
    out = module.Gemma4Speculator().load_draft_model(torch.nn.Module(), ())
    assert out is drafted
    assert gone.weight.data_ptr() not in table

    dh._register_gemma4_mtp()  # a second register() wraps nothing twice
    assert module.Gemma4Speculator.load_draft_model is wrapped


def _fake_draft(w, top_k=16):
    model = torch.nn.Module()
    model.candidate_logits_processor = types.SimpleNamespace(
        scale=1.0, soft_cap=None, org_vocab_size=w.shape[0]
    )
    model.model = types.SimpleNamespace(candidate_selector=types.SimpleNamespace(top_k=top_k))

    def compute_candidates(h):
        vals, ids = torch.topk((h @ w.t()).float(), top_k, dim=-1)
        return ids, vals

    model.compute_candidates = compute_candidates
    return model


def test_install_refuses_non_dflash2_and_odd_heads():
    w, _ = _head()
    head = types.SimpleNamespace(weight=w, tp_size=1)
    assert dh.install_w4_head(torch.nn.Module(), head, 128, 64) is None
    model = _fake_draft(w)
    # CPU weight: refused before any kernel call.
    assert dh.install_w4_head(model, head, 128, 64) is None
    assert "_strix_draft_head_w4" not in vars(model)


def _gpu():
    try:
        import strix

        return strix.is_supported_device()
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _gpu(), reason="needs gfx1151")
@pytest.mark.parametrize("group", dh.W4_GROUPS)
def test_install_w4_head_gpu(group):
    import strix  # noqa: F401  (loads torch.ops.strix)

    torch.manual_seed(0)
    v, k = 20000, 2560
    w = (torch.randn(v, k, device="cuda") * 0.02).to(torch.bfloat16)
    head = types.SimpleNamespace(weight=w, tp_size=1)
    model = _fake_draft(w)
    orig_cc = model.compute_candidates
    orig_calls = 0

    def spy_cc(h):
        nonlocal orig_calls
        orig_calls += 1
        return orig_cc(h)

    model.compute_candidates = spy_cc
    undo = dh.install_w4_head(model, head, group, 64)
    assert undo is not None
    packed, scales = model._strix_draft_head_w4
    assert packed.dtype == torch.int8 and packed.shape == (v, k // 2)
    # int4 logits against the dequantized weights.
    x = torch.randn(3, k, device="cuda", dtype=torch.bfloat16)
    got = torch.ops.strix.w4a16_skinny_gemm(x, packed, scales, None, group, -1).float()
    q, s = dh.quantize_w4(w, group)
    want = x.float() @ dh.dequantize_w4(q, s, group).t()
    assert float((got - want).norm() / want.norm()) < 1e-2
    # Candidates: the bf16 head's top 16 (peaked logits, as a trained head's).
    h = (w[torch.randint(0, v, (3,), device="cuda")].float() * 40).to(torch.bfloat16)
    ids, vals = model.compute_candidates(h)
    assert orig_calls == 0, "w4 draft head silently fell back to original compute_candidates"
    ref_vals, ref_ids = torch.topk(_exact(h, w), 16, dim=-1)
    # bf16 logits tie at the cut and two GEMM orders can round one ulp apart:
    # compare the sorted values to an ulp and most of the ids.
    torch.testing.assert_close(vals, ref_vals, rtol=2**-7, atol=1e-3)
    for a, b in zip(ids.tolist(), ref_ids.tolist()):
        assert len(set(a) & set(b)) >= 14
    # More rows than the int4 paths take: the original path.
    max_rows = (
        dh.W4_STREAM_MAX_ROWS
        if (k % 256 == 0 and hasattr(torch.ops.strix, "w4a16_stream_gemm"))
        else dh.W4_MAX_ROWS
    )
    big = torch.randn(max_rows + 1, k, device="cuda", dtype=torch.bfloat16)
    ids_big, _ = model.compute_candidates(big)
    assert orig_calls == 1
    assert ids_big.shape == (max_rows + 1, 16)
    undo()
    assert "_strix_draft_head_w4" not in vars(model)
    assert "compute_candidates" in vars(model)  # the fake's own attribute is back
