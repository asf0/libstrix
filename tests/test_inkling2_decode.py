# SPDX-License-Identifier: GPL-3.0-only
"""Inkling 2 Mini's int4 attention projections (inkling2_linear's int4-g32
copies): strix::w4a16_skinny_gemm, the default, against vLLM's
wvSplitK_int4_g (STRIX_DISABLE=inkling2_w4_skinny; close, not bitwise); a
row's output the same bits at every row count 1-16 (decode and verify agree);
the stacked q/k/v rows against separate calls (bitwise; inkling2_w4_qkv).
"""

import types

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

HIDDEN = 2304


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16)


@pytest.fixture(autouse=True)
def _fresh_w4_copies():
    """`_w4_copy` caches by data pointer; a later test's weight can reuse a
    freed one's address."""
    yield
    from strix_vllm.models.inkling2 import model as inkling2

    inkling2._W4_COPIES.clear()


def _qkvr(seed=0):
    """Inkling 2 Mini's merged attention weight: q 3072, r 384, gate 3072,
    sink 24 (the q side, 6552 rows), k 1024, v 1024."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(8600, HIDDEN, device="cuda", generator=g) * 0.02).bfloat16()


def test_w4_skinny_matches_vllm_kernel(monkeypatch):
    from strix_vllm.models.inkling2 import model as inkling2

    weight = _qkvr()
    w_q, w_s, cu = inkling2._w4_copy(weight)
    g = torch.Generator(device="cuda").manual_seed(1)
    for rows in (1, 2, 5):
        x = torch.randn(rows, HIDDEN, device="cuda", generator=g).bfloat16()
        monkeypatch.setenv("STRIX_DISABLE", "")
        assert inkling2._w4_skinny_ok()
        got = inkling2._w4_gemm(x, w_q, w_s, cu).float()
        monkeypatch.setenv("STRIX_DISABLE", "inkling2_w4_skinny")
        ref = inkling2._w4_gemm(x, w_q, w_s, cu).float()
        # Both are the dequantized-weight GEMM in fp32: they differ in the
        # summation order, so by at most a bf16 rounding of each output.
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-3)


def test_w4_rows_do_not_change_a_rows_output(monkeypatch):
    """A decode step (1 row) and a verify step (up to 16 rows) give a token
    the same projection: every row of a batch is the bits of its own call."""
    from strix_vllm.models.inkling2 import model as inkling2

    monkeypatch.setenv("STRIX_DISABLE", "")
    weight = _qkvr(seed=4)
    w_q, w_s, cu = inkling2._w4_copy(weight)
    g = torch.Generator(device="cuda").manual_seed(5)
    x = torch.randn(16, HIDDEN, device="cuda", generator=g).bfloat16()
    alone = [inkling2._w4_gemm(x[r : r + 1], w_q, w_s, cu) for r in range(16)]
    for rows in (2, 3, 5, 8, 11, 16):
        out = inkling2._w4_gemm(x[:rows], w_q, w_s, cu)
        for r in range(rows):
            assert torch.equal(_bits(out[r : r + 1]), _bits(alone[r])), (rows, r)


@pytest.mark.parametrize("tokens", [1, 2, 5])
def test_w4_stacked_rows_are_separate_calls(tokens, monkeypatch):
    from strix_vllm.models.inkling2 import model as inkling2

    monkeypatch.setenv("STRIX_DISABLE", "")
    weight = _qkvr(seed=2)
    w_q, w_s, cu = inkling2._w4_copy(weight)
    g = torch.Generator(device="cuda").manual_seed(tokens)
    inputs = torch.randn(3, tokens, HIDDEN, device="cuda", generator=g).bfloat16()
    x_q, x_k, x_v = inputs
    stacked = inkling2._stacked_rows(x_q, x_k, x_v)
    assert stacked is not None and stacked.shape == (3 * tokens, HIDDEN)
    fused = inkling2._w4_gemm(stacked, w_q[:8600], w_s[:8600], cu)
    q = inkling2._w4_gemm(x_q, w_q[:6552], w_s[:6552], cu)
    k = inkling2._w4_gemm(x_k, w_q[6552:7576], w_s[6552:7576], cu)
    v = inkling2._w4_gemm(x_v, w_q[7576:8600], w_s[7576:8600], cu)
    assert torch.equal(_bits(fused[:tokens, :6552]), _bits(q))
    assert torch.equal(_bits(fused[tokens : 2 * tokens, 6552:7576]), _bits(k))
    assert torch.equal(_bits(fused[2 * tokens :, 7576:8600]), _bits(v))
    # Not rows of one tensor: no stacked view.
    assert inkling2._stacked_rows(x_q, x_k.clone(), x_v) is None
    assert inkling2._stacked_rows(x_q, x_v, x_k) is None


def test_qkv_rows_project_matches_port(monkeypatch):
    """The installed `_project` against the port's three projections (on the
    same strix int4 kernel), on a stand-in attention layer."""
    from strix_vllm.models.inkling2 import model as inkling2

    monkeypatch.setenv("STRIX_DISABLE", "")
    weight = _qkvr(seed=3)
    split_sizes = [3072, 384, 3072, 24, 1024, 1024]
    q_side = sum(split_sizes[:4])

    class Attention:
        def __init__(self):
            self.qkvr = types.SimpleNamespace(weight=weight)
            self.split_sizes = split_sizes
            self.q_side_splits = [*split_sizes[:4], -q_side % 8]

        def _project(self, x_q, x_k, x_v):
            def linear(x, w):
                return inkling2._w4_gemm(x, *inkling2._w4_slice(weight, w))

            k_end = q_side + 1024
            projected = linear(x_q, weight[: sum(self.q_side_splits)])
            k = linear(x_k, weight[q_side:k_end])
            v = linear(x_v, weight[k_end : k_end + 1024])
            return [*projected.split(self.q_side_splits, dim=-1)[:4], k, v]

    port = Attention._project
    inkling2._register_qkv_rows(types.SimpleNamespace(Inkling2Attention=Attention))
    assert Attention._project is not port
    layer = Attention()
    for tokens in (1, 3):
        inputs = torch.randn(3, tokens, HIDDEN, device="cuda").bfloat16()
        got = layer._project(*inputs)
        ref = port(layer, *inputs)
        assert [t.shape for t in got] == [t.shape for t in ref]
        for a, b in zip(got, ref):
            assert torch.equal(_bits(a.contiguous()), _bits(b.contiguous()))
