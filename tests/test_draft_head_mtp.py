# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for universal MTP draft head (`STRIX_DRAFT_HEAD_VOCAB` /
`STRIX_DRAFT_HEAD_QUANT`) and online draft MoE quantization
(`STRIX_DRAFT_MOE_QUANT`)."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from strix_vllm import draft_head as dh
from strix_vllm import lm_head_w8 as lh


def _need_gpu():
    if not torch.cuda.is_available():
        pytest.skip("GPU required")


def _make_head(vocab: int, k: int, dtype=torch.bfloat16):
    g = torch.Generator(device="cuda").manual_seed(42)
    w = torch.randn(vocab, k, device="cuda", dtype=dtype, generator=g) * 0.1
    head = nn.Module()
    head.weight = nn.Parameter(w, requires_grad=False)
    head.tp_size = 1
    head.bias = None
    return head


def test_env_parsers(monkeypatch):
    for raw, want in [("", 0), ("0", 0), ("off", 0), ("32768", 32768), ("bad", 0)]:
        monkeypatch.setenv("STRIX_DRAFT_HEAD_VOCAB", raw)
        assert dh.draft_head_vocab() == want

    for raw, want in [
        ("", (None, 32)),
        ("w4", ("w4", 32)),
        ("w4rescore", ("w4rescore", 32)),
        ("w4rescore:16", ("w4rescore", 16)),
        ("w2rescore:24", ("w2rescore", 24)),
        ("w8", ("w8", 32)),
        ("bf16", ("bf16", 32)),
        ("bogus", (None, 32)),
    ]:
        monkeypatch.setenv("STRIX_DRAFT_HEAD_QUANT", raw)
        assert dh.draft_head_quant() == want

    for raw, want in [("", None), ("0", None), ("w4", "w4"), ("w8", "w8"), ("1", "w4")]:
        monkeypatch.setenv("STRIX_DRAFT_MOE_QUANT", raw)
        assert dh.draft_moe_quant() == want


@pytest.mark.parametrize("mode", ["w4", "w4rescore", "w8", "w2rescore", "bf16"])
@pytest.mark.parametrize("with_specials", [False, True])
def test_install_mtp_draft_head_modes(mode, with_specials):
    _need_gpu()
    vocab, k = 1024, 256
    prefix = 512
    head = _make_head(vocab, k)
    lp = SimpleNamespace(org_vocab_size=vocab, scale=1.0, soft_cap=None)
    model = nn.Module()
    model.lm_head = head
    model.logits_processor = lp
    spec = SimpleNamespace(
        speculative_config=SimpleNamespace(
            use_local_argmax_reduction=None, mtp_draft_vocab_size=None
        ),
        vllm_config=None,
        use_draft_logits=False,
        use_acceptance_estimator=False,
        use_local_argmax_reduction=False,
    )
    token_ids = list(range(prefix)) + [900, 901, 1020] if with_specials else None
    undo = dh.install_mtp_draft_head(
        spec,
        model,
        prefix_size=prefix,
        quant_mode=mode,
        rescore_k=32,
        token_ids_override=token_ids,
    )
    assert undo is not None
    assert spec.use_local_argmax_reduction is True

    g = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(4, k, device="cuda", dtype=torch.bfloat16, generator=g)
    ref_ids = (
        torch.tensor(token_ids, device="cuda", dtype=torch.long)
        if token_ids is not None
        else torch.arange(prefix, device="cuda", dtype=torch.long)
    )
    ref_logits = torch.nn.functional.linear(x, head.weight.index_select(0, ref_ids))
    ref_top = ref_ids[ref_logits.argmax(dim=-1)]

    got_top = model.get_top_tokens(x)
    assert got_top.dtype == torch.int64
    assert got_top.shape == (4,)
    if mode in ("w4rescore", "w2rescore", "w8", "bf16"):
        assert torch.equal(got_top, ref_top), f"mode={mode}: {got_top} != {ref_top}"

    full_logits = model.compute_logits(x)
    assert full_logits.shape == (4, vocab)
    # Omitted rows must be -inf
    assert torch.isneginf(full_logits[:, prefix + 10]).all()
    if mode in ("w4rescore", "w2rescore", "w8", "bf16"):
        assert torch.equal(full_logits.argmax(dim=-1), ref_top)

    undo()
    assert not hasattr(model, "_strix_mtp_draft_head")


def test_install_mtp_draft_head_reuses_target_copy():
    _need_gpu()
    vocab, k = 1024, 256
    head = _make_head(vocab, k)
    res = lh.convert(head, "w4rescore", 40, k=32)
    assert not isinstance(res, str)
    model = nn.Module()
    model.lm_head = head
    model.logits_processor = SimpleNamespace(org_vocab_size=vocab, scale=1.0, soft_cap=None)
    spec = SimpleNamespace(
        speculative_config=SimpleNamespace(
            use_local_argmax_reduction=None, mtp_draft_vocab_size=None
        ),
        vllm_config=None,
        use_draft_logits=False,
        use_acceptance_estimator=False,
        use_local_argmax_reduction=False,
    )
    before = torch.cuda.memory_allocated()
    undo = dh.install_mtp_draft_head(spec, model, prefix_size=512, quant_mode="w4")
    after = torch.cuda.memory_allocated()
    assert undo is not None
    # Contiguous prefix reuses target's packed w4 tensors with zero extra allocation.
    assert after - before < 1024 * 64
    x = torch.randn(2, k, device="cuda", dtype=torch.bfloat16)
    top = model.get_top_tokens(x)
    assert top.shape == (2,) and (top < 512).all()
    undo()


@pytest.mark.parametrize("mode", ["w4", "w8"])
def test_pack_moe_draft_weights_accuracy(mode):
    _need_gpu()
    import strix  # noqa: F401

    e, n, k, top_k, m = 8, 1024, 2048, 2, 4
    g = torch.Generator(device="cuda").manual_seed(123)
    w1 = torch.randn(e, n, k, device="cuda", dtype=torch.bfloat16, generator=g) * 0.05
    w2 = torch.randn(e, k, n // 2, device="cuda", dtype=torch.bfloat16, generator=g) * 0.05
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g)
    topk_ids = torch.tensor([[0, 3], [1, 5], [2, 7], [4, 6]], device="cuda", dtype=torch.int32)
    topk_weights = torch.full((m, top_k), 0.5, device="cuda", dtype=torch.float32)

    # BF16 reference
    ref = torch.zeros((m, k), device="cuda", dtype=torch.float32)
    for t in range(m):
        for s in range(top_k):
            eid = int(topk_ids[t, s])
            h = x[t].float() @ w1[eid].float().t()
            g_part, u_part = h.chunk(2, dim=-1)
            mid = torch.nn.functional.silu(g_part) * u_part
            ref[t] += (mid @ w2[eid].float().t()) * float(topk_weights[t, s])

    cache2 = torch.empty((m * top_k, n // 2), device="cuda", dtype=torch.bfloat16)
    cache3 = torch.empty((m * top_k, k), device="cuda", dtype=torch.bfloat16)
    if mode == "w4":
        w1_q, s1 = dh.pack_moe_w4(w1, group=32)
        w2_q, s2 = dh.pack_moe_w4(w2, group=32)
        route, bm, bn, why = torch.ops.strix.moe_wna16_plan(
            x, w1_q, w2_q, s1, s2, topk_ids, 32, "silu", False, True, True, False, False
        )
        assert route == strix._C.MOE_WNA16_W4_DECODE, why
        torch.ops.strix.moe_wna16_run(
            cache2, cache3, x, w1_q, w2_q, s1, s2, None, None, None,
            topk_weights, topk_ids, route, bm, bn, 32, "silu", False, False, False, False,
        )
        # Verify exact match against dequantized W4 weights (catches any nibble-order bug)
        def _deq4(wq, sc):
            lo = (wq & 0x0F).to(torch.float32) - 8.0
            hi = ((wq >> 4) & 0x0F).to(torch.float32) - 8.0
            q = torch.stack((lo, hi), dim=-1).view(wq.size(0), wq.size(1), -1, 32)
            return (q * sc.float().unsqueeze(-1)).view(wq.size(0), wq.size(1), -1)

        dw1, dw2 = _deq4(w1_q, s1), _deq4(w2_q, s2)
        ref_q = torch.zeros((m, k), device="cuda", dtype=torch.float32)
        for t in range(m):
            for s in range(top_k):
                eid = int(topk_ids[t, s])
                h = x[t].float() @ dw1[eid].t()
                g_part, u_part = h.chunk(2, dim=-1)
                ref_q[t] += (torch.nn.functional.silu(g_part) * u_part @ dw2[eid].t()) * float(topk_weights[t, s])
    else:
        w1_q, s1 = dh.pack_moe_w8(w1)
        w2_q, s2 = dh.pack_moe_w8(w2)
        route, bm, bn, why = torch.ops.strix.moe_int8_plan(
            x, None, None, w1_q, w2_q, s1, s2, topk_ids, True, True, "", False, True
        )
        assert route == strix._C.MOE_INT8_ROUTE_DECODE, why
        torch.ops.strix.moe_int8_decode_run(
            cache2, cache3, x, None, w1_q, w2_q, s1, s2, topk_weights, topk_ids,
            False, False, True,
        )
        ref_q = ref

    got = cache3.view(m, top_k, k).float().sum(dim=1)
    rel_err_q = float((got - ref_q).norm() / ref_q.norm().clamp_min(1e-6))
    rel_err_bf16 = float((got - ref).norm() / ref.norm().clamp_min(1e-6))
    assert rel_err_q < 0.015, f"mode={mode}: kernel vs dequant rel_err={rel_err_q:.4f}"
    assert rel_err_bf16 < (0.22 if mode == "w4" else 0.02), (
        f"mode={mode}: bf16 rel_err={rel_err_bf16:.4f}"
    )
