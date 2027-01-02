# SPDX-License-Identifier: GPL-3.0-only
"""CPU unit tests for opt-in `w4w8rescore` / `STRIX_LM_HEAD_FREE_BF16=1`:

- `is_tied_lm_head`: detects tied storage (`lm_head.weight` sharing storage
  with `embed_tokens.weight`) and `hf_config.tie_word_embeddings=True`;
- `mode()`: default `w4rescore` stays unchanged; `w4w8rescore` and
  `w4rescore` + `STRIX_LM_HEAD_FREE_BF16=1` opt into `w4w8rescore`;
- `rescore_apply_w8`: deterministic top-K INT8 rescore accuracy, argmax
  parity against BF16 reference, non-top capping, optional bias, and `out_fp32`;
- tied vs untied conversion safety: tied head falls back to `w4rescore`
  without mutating `embed_tokens.weight` or building a redundant INT8 copy;
  untied head replaces `lm_head.weight` with `w_q8` (`uint8`) and marks
  `lm_head_w8.replaced(layer) is True`.
"""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn.functional as F

from strix_vllm import lm_head_w8 as lh


def _quantize_w8_cpu(w: torch.Tensor, group: int = 128):
    n, k = w.shape
    g = k // group
    wf = w.float().view(n, g, group)
    s = (wf.abs().amax(dim=-1) / 127.0).to(w.dtype)
    s = torch.where(s == 0, torch.ones_like(s), s)
    q = (wf / s.float().unsqueeze(-1)).round().clamp(-127, 127).add(128).to(torch.uint8)
    return q.view(n, k).contiguous(), s.contiguous()


def test_mode_env_opt_in(monkeypatch):
    monkeypatch.delenv("STRIX_LM_HEAD_W8", raising=False)
    monkeypatch.delenv("STRIX_LM_HEAD_FREE_BF16", raising=False)
    assert lh.mode() is None

    # Default w4rescore stays exact w4rescore
    monkeypatch.setenv("STRIX_LM_HEAD_W8", "w4rescore")
    assert lh.mode() == "w4rescore"

    # Explicit w4w8rescore opt-in
    monkeypatch.setenv("STRIX_LM_HEAD_W8", "w4w8rescore")
    assert lh.mode() == "w4w8rescore"

    # STRIX_LM_HEAD_FREE_BF16=1 upgrades w4rescore -> w4w8rescore
    monkeypatch.setenv("STRIX_LM_HEAD_W8", "w4rescore")
    monkeypatch.setenv("STRIX_LM_HEAD_FREE_BF16", "1")
    assert lh.mode() == "w4w8rescore"

    # Does not alter unrelated modes
    monkeypatch.setenv("STRIX_LM_HEAD_W8", "rescore")
    assert lh.mode() == "rescore"


def test_is_tied_lm_head_storage_and_config(monkeypatch):
    w_shared = torch.randn(64, 128, dtype=torch.bfloat16)
    embed = torch.nn.Module()
    embed.weight = torch.nn.Parameter(w_shared, requires_grad=False)

    # Same tensor -> tied
    head_tied = torch.nn.Module()
    head_tied.weight = embed.weight
    assert lh.is_tied_lm_head(head_tied, embed) is True

    # Different view over same underlying storage -> still tied
    head_view = torch.nn.Module()
    head_view.weight = torch.nn.Parameter(w_shared.view(64, 128), requires_grad=False)
    assert lh.is_tied_lm_head(head_view, embed) is True

    # Distinct clone -> untied
    head_untied = torch.nn.Module()
    head_untied.weight = torch.nn.Parameter(w_shared.clone(), requires_grad=False)
    assert lh.is_tied_lm_head(head_untied, embed) is False

    # Config fallback when embed_tokens is not passed
    try:
        import vllm.config as vcfg
    except ImportError:
        return
    fake_cfg_tied = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(tie_word_embeddings=True)
        )
    )
    fake_cfg_untied = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(tie_word_embeddings=False)
        )
    )
    monkeypatch.setattr(vcfg, "get_current_vllm_config_or_none", lambda: fake_cfg_tied)
    assert lh.is_tied_lm_head(head_untied) is True
    monkeypatch.setattr(vcfg, "get_current_vllm_config_or_none", lambda: fake_cfg_untied)
    assert lh.is_tied_lm_head(head_untied) is False


@pytest.mark.parametrize("m", [1, 4, 16])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("out_fp32", [False, True])
def test_rescore_apply_w8_accuracy_and_capping(m, with_bias, out_fp32):
    torch.manual_seed(42 + m)
    n, k, group, top_k = 1024, 512, 128, 64
    w = (torch.randn(n, k) * 0.05).to(torch.bfloat16)
    x = torch.randn(m, k, dtype=torch.bfloat16)
    bias = (torch.randn(n) * 0.1).to(torch.bfloat16) if with_bias else None

    w_q8, w_s8 = _quantize_w8_cpu(w, group)
    ref = F.linear(x.float(), w.float(), None if bias is None else bias.float())

    # Simulate noisy W4 shortlist logits (within ~3% of BF16 so BF16 argmax is in top-64)
    noisy = (ref + torch.randn_like(ref) * (ref.std(dim=-1, keepdim=True) * 0.05)).to(
        torch.float32 if out_fp32 else torch.bfloat16
    )
    top = torch.topk(noisy, top_k, dim=-1).indices
    out = lh.rescore_apply_w8(noisy, top, w_q8, w_s8, x, bias, group)

    assert out.shape == (m, n)
    assert out.dtype == (torch.float32 if out_fp32 else torch.bfloat16)

    # 1) Exact match against dequantized INT8 weights on the rescored top-K rows
    w_deq = (w_q8.float() - 128.0).view(n, k // group, group) * w_s8.float().unsqueeze(-1)
    ref_w8 = F.linear(x.float(), w_deq.view(n, k), None if bias is None else bias.float())
    got_top = out.gather(1, top).float()
    want_top = ref_w8.gather(1, top).to(out.dtype).float()
    torch.testing.assert_close(got_top, want_top, rtol=1e-3, atol=2e-2)

    # 2) Every entry outside top-K is capped at <= min(rescored top-K)
    floor = got_top.amin(dim=-1, keepdim=True)
    rest = out.float().scatter(1, top, float("-inf"))
    assert bool((rest <= floor).all())

    # 3) Argmax matches BF16 reference closely whenever BF16 argmax was in top-K
    ref_best = ref.argmax(dim=-1)
    in_top = (top == ref_best[:, None]).any(dim=-1)
    picked = ref.gather(1, out.argmax(dim=-1, keepdim=True)).squeeze(1)
    gap = ref.amax(dim=-1) - picked
    assert bool((gap[in_top] <= ref.amax(dim=-1).abs()[in_top] * 2**-6 + 5e-2).all())


def test_tied_vs_untied_convert_safety_cpu(monkeypatch):
    """Simulate convert() on tied vs untied heads on CPU (mocking CUDA checks
    and pack_w4/quantize) to verify tied heads keep BF16 and never call
    quantize(), while untied heads drop BF16 and replace layer.weight."""
    n, k = 128, 256
    w_orig = (torch.randn(n, k) * 0.05).to(torch.bfloat16)

    # Mock draft_head.pack_w4, quantize, check_w4, check_w4w8, and memory_allocated
    import strix_vllm.draft_head as dh

    monkeypatch.setattr(
        dh,
        "pack_w4",
        lambda w, g: (
            torch.zeros(n, k // 2, dtype=torch.int8),
            torch.ones(n, k // g, dtype=w.dtype),
        ),
    )
    quant_calls = []

    def _fake_quantize(w, g):
        quant_calls.append((tuple(w.shape), g))
        wq, ws = _quantize_w8_cpu(w, g)
        return wq, ws, ws.float().t().contiguous()

    monkeypatch.setattr(lh, "quantize", _fake_quantize)
    monkeypatch.setattr(lh, "check_w4", lambda *a, **kw: None)
    monkeypatch.setattr(lh, "check_w4w8", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: 0)

    # Allow CPU tensors through convert()'s is_cuda guard in this unit test
    class _FakeCudaParam(torch.nn.Parameter):
        @property
        def is_cuda(self):
            return True

    # Case 1: TIED -> falls back to w4rescore, keeps BF16, never calls quantize()
    embed = torch.nn.Module()
    embed.weight = _FakeCudaParam(w_orig, requires_grad=False)
    head_tied = torch.nn.Module()
    head_tied.weight = embed.weight

    res_tied = lh.convert(head_tied, "w4w8rescore", 40, 64, embed_tokens=embed)
    assert isinstance(res_tied, tuple) and res_tied[1] == 0
    assert quant_calls == [], "tied head must not allocate redundant INT8 copy"
    assert head_tied.weight.dtype == torch.bfloat16
    assert head_tied._strix_lm_w8[6] == "w4"
    assert lh.replaced(head_tied) is False
    assert torch.equal(embed.weight.data, w_orig)

    # Case 2: UNTIED -> converts to w4w8, replaces layer.weight with uint8 w_q8
    head_untied = torch.nn.Module()
    head_untied.weight = _FakeCudaParam(w_orig.clone(), requires_grad=False)

    res_untied = lh.convert(head_untied, "w4w8rescore", 40, 64, embed_tokens=embed)
    assert isinstance(res_untied, tuple)
    assert len(quant_calls) == 1
    assert head_untied.weight.dtype == torch.uint8
    assert head_untied._strix_lm_w8[6] == "w4w8"
    assert lh.replaced(head_untied) is True
    assert torch.equal(embed.weight.data, w_orig)


def test_dflash2_and_mtp_draft_heads_compatible_with_w4w8rescore(monkeypatch):
    """Verify both DFlash2 (`install_w4_head`) and MTP (`install_mtp_draft_head`)
    activate cleanly on a target head converted with `w4w8rescore` (`uint8`
    weight), reuse target W4 buffers zero-copy when group matches, and rescore
    top-K via INT8 accurately."""
    import strix_vllm.draft_head as dh

    torch.manual_seed(77)
    vocab, k_dim, group = 256, 256, 128
    w_bf16 = (torch.randn(vocab, k_dim) * 0.05).to(torch.bfloat16)
    w_q8, w_s8 = _quantize_w8_cpu(w_bf16, group)
    w_s32 = w_s8.float().t().contiguous()
    q4, s4 = dh.quantize_w4(w_bf16, group)
    w4_deq = dh.dequantize_w4(q4, s4, group)
    packed_w4 = torch.zeros((vocab, k_dim // 2), dtype=torch.int8)

    class _FakeCudaParam(torch.nn.Parameter):
        @property
        def is_cuda(self):
            return True

    head = torch.nn.Module()
    head.weight = _FakeCudaParam(w_q8, requires_grad=False)
    head.tp_size = 1
    head.bias = None
    head._strix_lm_w8 = (
        packed_w4,
        s4,
        (w_q8, w_s8, w_s32),
        group,
        40,
        64,
        "w4w8",
        None,
        [0],
        32,
    )

    class _DummyLog:
        def info(self, *a, **kw):
            pass

        def warning(self, *a, **kw):
            pass

    monkeypatch.setattr(dh, "_log", lambda: _DummyLog())

    # Stub W4/W2/select_top ops on CPU so both DFlash2 & MTP execute end-to-end.
    def _fake_w4_gemm(x, p, s, bias, g, cfg=-1):
        return (x.float() @ w4_deq[: p.size(0)].t()).to(x.dtype)

    def _fake_w4_logits(x, p, s, bias, g, n):
        return (x.float() @ w4_deq[:n].t()).to(x.dtype)

    def _fake_w2_logits(x, p, sm, bias, g, n):
        # Decode exact pack_w2_from_w8 output on CPU to verify chunked W2 packing too.
        k = x.size(1)
        pv = p[:n].view(n, k // 16, 4)
        q2 = torch.empty((n, k // 16, 16), dtype=torch.uint8)
        for i in range(4):
            byte = pv[..., i]
            q2[..., 2 * i] = byte & 3
            q2[..., 2 * i + 1] = (byte >> 2) & 3
            q2[..., 8 + 2 * i] = (byte >> 4) & 3
            q2[..., 9 + 2 * i] = (byte >> 6) & 3
        s_u = (sm[:n] & 0xFFFF).to(torch.uint16).view(torch.bfloat16)
        m_u = ((sm[:n] >> 16) & 0xFFFF).to(torch.uint16).view(torch.bfloat16)
        w2 = dh.dequantize_w2(q2.view(n, k), s_u, m_u, g)
        return (x.float() @ w2.t()).to(x.dtype)

    monkeypatch.setattr(torch.ops.strix, "w4a16_skinny_gemm", _fake_w4_gemm, raising=False)
    monkeypatch.setattr(torch.ops.strix, "w4a16_stream_gemm", _fake_w4_gemm, raising=False)
    monkeypatch.setattr(torch.ops.strix, "lm_head_w4", _fake_w4_logits, raising=False)
    monkeypatch.setattr(torch.ops.strix, "lm_head_w2", _fake_w2_logits, raising=False)
    monkeypatch.setattr(lh, "w4_logits", _fake_w4_logits)
    monkeypatch.setattr(lh, "select_top", lambda logits, k: torch.topk(logits, k, dim=-1).indices)

    # --- 1) DFlash2 install_w4_head reuses target W4 zero-copy & rescores via INT8 ---
    df_model = types.SimpleNamespace(
        compute_candidates=lambda x: ("orig", x),
        candidate_logits_processor=types.SimpleNamespace(
            org_vocab_size=vocab, scale=1.0, soft_cap=None
        ),
        model=types.SimpleNamespace(
            candidate_selector=types.SimpleNamespace(top_k=16)
        ),
    )
    undo_df = dh.install_w4_head(df_model, head, group=128, k_short=64, rescore=True)
    assert undo_df is not None
    assert df_model._strix_draft_head_w4[0] is packed_w4
    assert df_model._strix_draft_head_w4[1] is s4

    x = torch.randn(4, k_dim, dtype=torch.bfloat16)
    ids, vals = df_model.compute_candidates(x)
    assert ids.shape == (4, 16) and ids.dtype == torch.int64
    assert vals.shape == (4, 16) and vals.dtype == torch.float32
    ref_w8 = F.linear(
        x.float(),
        ((w_q8.float() - 128.0).view(vocab, k_dim // group, group) * w_s8.float().unsqueeze(-1))
        .view(vocab, k_dim),
    )
    # Top-1 candidate matches INT8 reference top-1
    assert torch.equal(ids[:, 0], ref_w8.argmax(dim=-1))
    undo_df()

    # --- 2) MTP install_mtp_draft_head: w4rescore (zero-copy reuse) & w2rescore ---
    for qmode in ("w4rescore", "w2rescore", "w4", "w2"):
        mtp_model = types.SimpleNamespace(
            lm_head=head,
            logits_processor=types.SimpleNamespace(
                org_vocab_size=vocab, scale=1.0, soft_cap=None
            ),
        )
        undo_mtp = dh.install_mtp_draft_head(
            None, mtp_model, quant_mode=qmode, rescore_k=64
        )
        assert undo_mtp is not None, f"install_mtp_draft_head skipped for {qmode}"
        if qmode in ("w4", "w4rescore"):
            assert mtp_model._strix_mtp_draft_head[3][0].data_ptr() == packed_w4.data_ptr()
        top_ids = mtp_model.get_top_tokens(x)
        logits = mtp_model.compute_logits(x)
        assert top_ids.shape == (4,)
        assert logits.shape == (4, vocab)
        if qmode.endswith("rescore"):
            assert torch.equal(top_ids, ref_w8.argmax(dim=-1))
        undo_mtp()
