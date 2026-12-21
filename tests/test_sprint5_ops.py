# SPDX-License-Identifier: GPL-3.0-only
"""Tests for Sprint 5 ops and hooks:
- `strix::moe_topk_sum_bf16`
- `strix::gdn_gated_rmsnorm_g64_bf16`
- `draft_head_skip_rescore` registration on `MTPSpeculator` and `MultiModuleMTPSpeculator`
"""

import sys
import types

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

try:
    import strix  # noqa: F401

    torch.ops.strix.moe_topk_sum_bf16  # noqa: B018
    torch.ops.strix.gdn_gated_rmsnorm_g64_bf16  # noqa: B018
    HAS_OPS = True
except (ImportError, AttributeError, RuntimeError):
    HAS_OPS = False

DEV = "cuda"


def _needs_gpu():
    if not torch.cuda.is_available() or not HAS_OPS:
        pytest.skip("needs CUDA and Sprint 5 strix ops")


@pytest.mark.parametrize("tokens", [0, 1, 3, 4, 12, 32])
@pytest.mark.parametrize("top_k", [1, 2, 8, 10, 16])
@pytest.mark.parametrize("hidden", [64, 768, 3072])
def test_moe_topk_sum_bf16_parity(tokens, top_k, hidden):
    _needs_gpu()
    g = torch.Generator(device=DEV).manual_seed(17)
    down = torch.randn(
        (tokens * top_k, hidden), dtype=torch.bfloat16, device=DEV, generator=g
    )
    got = torch.ops.strix.moe_topk_sum_bf16(down, tokens, top_k)
    want = down.view(tokens, top_k, hidden).sum(dim=1, dtype=torch.float32).to(
        torch.bfloat16
    )
    assert got.shape == want.shape and got.dtype == torch.bfloat16
    torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_moe_topk_sum_bf16_cudagraph_and_meta():
    _needs_gpu()
    tokens, top_k, hidden = 4, 10, 768
    down = torch.randn((tokens * top_k, hidden), dtype=torch.bfloat16, device=DEV)
    _ = torch.ops.strix.moe_topk_sum_bf16(down, tokens, top_k)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = torch.ops.strix.moe_topk_sum_bf16(down, tokens, top_k)
    down.mul_(-0.5)
    graph.replay()
    torch.cuda.synchronize()
    want = down.view(tokens, top_k, hidden).sum(dim=1, dtype=torch.float32).to(
        torch.bfloat16
    )
    torch.testing.assert_close(out, want, atol=0, rtol=0)

    with FakeTensorMode():
        m_down = torch.empty((40, 768), dtype=torch.bfloat16, device="meta")
        m_out = torch.ops.strix.moe_topk_sum_bf16(m_down, 4, 10)
        assert tuple(m_out.shape) == (4, 768)
        assert m_out.dtype == torch.bfloat16


def _ref_gated_rmsnorm_g64(x, z, weight, eps, activation, norm_before_gate):
    xf = x.float()
    zf = z.float()
    wf = weight.float()
    act_z = torch.sigmoid(zf) if activation == 1 else torch.nn.functional.silu(zf)
    t_sz, d = x.shape
    ng = d // 64
    if not norm_before_gate:
        y = xf * act_z
        yg = y.view(t_sz, ng, 64)
        inv = torch.rsqrt(yg.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = (yg * inv).view(t_sz, d) * wf
    else:
        xg = xf.view(t_sz, ng, 64)
        inv = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = (xg * inv).view(t_sz, d) * wf * act_z
    return out.to(torch.bfloat16)


@pytest.mark.parametrize("T", [0, 1, 3, 12, 128])
@pytest.mark.parametrize("D", [64, 1536, 3072])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("activation", [0, 1])
@pytest.mark.parametrize("norm_before_gate", [False, True])
def test_gdn_gated_rmsnorm_g64_parity(T, D, w_dtype, activation, norm_before_gate):
    _needs_gpu()
    g = torch.Generator(device=DEV).manual_seed(29)
    x = torch.randn((T, D), dtype=torch.bfloat16, device=DEV, generator=g)
    # Exercise strided z (matching NemoChonk wqkv_gate slice stride 18432 when D <= 1536)
    z_stride = max(18432, D + 128)
    z_buf = torch.randn((T, z_stride), dtype=torch.bfloat16, device=DEV, generator=g)
    z = z_buf[:, :D]
    w = torch.randn((D,), dtype=w_dtype, device=DEV, generator=g)
    eps = 1e-5
    got = torch.ops.strix.gdn_gated_rmsnorm_g64_bf16(
        x, z, w, eps, activation, norm_before_gate
    )
    want = _ref_gated_rmsnorm_g64(x, z, w, eps, activation, norm_before_gate)
    assert got.shape == want.shape and got.dtype == torch.bfloat16
    torch.testing.assert_close(got, want, atol=1e-2, rtol=1e-2)


def test_gdn_gated_rmsnorm_g64_cudagraph_and_meta():
    _needs_gpu()
    T, D = 12, 1536
    x = torch.randn((T, D), dtype=torch.bfloat16, device=DEV)
    z_buf = torch.randn((T, 18432), dtype=torch.bfloat16, device=DEV)
    z = z_buf[:, 18432 - D :]
    w = torch.randn((D,), dtype=torch.bfloat16, device=DEV)
    _ = torch.ops.strix.gdn_gated_rmsnorm_g64_bf16(x, z, w, 1e-5, 0, False)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = torch.ops.strix.gdn_gated_rmsnorm_g64_bf16(x, z, w, 1e-5, 0, False)
    x.mul_(0.5)
    z.add_(0.25)
    graph.replay()
    torch.cuda.synchronize()
    want = _ref_gated_rmsnorm_g64(x, z, w, 1e-5, 0, False)
    torch.testing.assert_close(out, want, atol=1e-2, rtol=1e-2)

    with FakeTensorMode():
        mx = torch.empty((12, 1536), dtype=torch.bfloat16, device="meta")
        mz = torch.empty((12, 1536), dtype=torch.bfloat16, device="meta")
        mw = torch.empty((1536,), dtype=torch.bfloat16, device="meta")
        mo = torch.ops.strix.gdn_gated_rmsnorm_g64_bf16(mx, mz, mw, 1e-5, 0, False)
        assert tuple(mo.shape) == (12, 1536)
        assert mo.dtype == torch.bfloat16


def test_mtp_speculator_skip_rescore_hook(monkeypatch):
    from strix_vllm import draft_head

    class FakeMTP:
        def load_draft_model(self, target_model, target_attn_layer_names):
            head = types.SimpleNamespace(_strix_lm_w8=(None, None, None, 128, 40, 64, "w4"))
            lp = types.SimpleNamespace(_strix_skip_rescore=False)
            return types.SimpleNamespace(
                lm_head=head, logits_processor=lp, parameters=lambda: ()
            )

    class FakeMultiMTP:
        def load_draft_model(self, target_model, target_attn_layer_names):
            head = types.SimpleNamespace(_strix_lm_w8=(None, None, None, 128, 40, 64, "w4"))
            lp = types.SimpleNamespace(_strix_skip_rescore=False)
            return types.SimpleNamespace(
                lm_head=head, logits_processor=lp, parameters=lambda: ()
            )

    target = types.SimpleNamespace(
        logits_processor=types.SimpleNamespace(),
        get_language_model=lambda: types.SimpleNamespace(
            logits_processor=types.SimpleNamespace()
        ),
    )

    draft_head._wrap_skip_rescore_load(FakeMTP)
    draft_head._wrap_skip_rescore_load(FakeMultiMTP)

    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    m_def = FakeMTP().load_draft_model(target, set())
    assert m_def.logits_processor._strix_skip_rescore is False

    monkeypatch.setenv("STRIX_ENABLE", "draft_head_skip_rescore")
    monkeypatch.setenv("STRIX_DISABLE", "draft_head_skip_rescore")
    m_off = FakeMTP().load_draft_model(target, set())
    assert m_off.logits_processor._strix_skip_rescore is False

    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    m_on = FakeMTP().load_draft_model(target, set())
    assert m_on.logits_processor._strix_skip_rescore is True
    mm_on = FakeMultiMTP().load_draft_model(target, set())
    assert mm_on.logits_processor._strix_skip_rescore is True
