# SPDX-License-Identifier: GPL-3.0-only
"""raon_moe_w4_decode: Raon-1-mini compressed-tensors W4A16-g32 experts at
decode / verify sizes. The op takes the checkpoint's packed int32
[E, N, K/8] weights (byte view uint8 [E, N, K/2]) with bf16 scales
[E, N, K/32], the HIP route's ids, and the SiTU caps; w13 (gate_cap > 0)
returns the SiTU-GLU of the interleaved (gate, up) row pairs [slots, N/2],
w2 the plain GEMV [slots, N].

Checks, against a PyTorch reference that multiplies each exact signed nibble
(q - 8) by the activation in fp32 and applies the bf16 group scale once per
32-k group (exact factored-scale arithmetic):

- w13 SiTU and w2 outputs match within bf16 noise, across token counts and
  tb widths, including slots routed to the same expert (tb > 1);
- ids -1 / >= E give zero rows;
- every token's output bits are invariant to the batch composition and the
  tb width (a decode step and a verify step agree on a shared token);
- CUDA-graph capture + replay reproduces the eager output;
- the plugin gate (strix_vllm.models.raon1.kernels.w4_experts_ok) takes the
  Raon CT shapes and refuses the MXFP8 experts.
"""

import pytest
import strix  # noqa: F401  (imports _C.so, which registers torch.ops.strix.*)
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

E, I, H = 4, 1088, 2560
GATE_CAP, UP_CAP = 4.0, 25.0


def _pack(q: torch.Tensor) -> torch.Tensor:
    from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32

    return pack_to_int32(q, 4)


def _rand_q(shape, dev):
    return torch.randint(-8, 8, shape, device=dev, dtype=torch.int8)


def _rand_scale(shape, dev):
    return (torch.rand(shape, device=dev, dtype=torch.float32) * 0.05 + 0.01).to(
        torch.bfloat16
    )


def _w_fp32(q, s):
    """Exact fp32 dequantized weight (q - 8) * scale — matches factored-scale dot."""
    return q.float() * s.float().repeat_interleave(32, -1)


def _situ(g, u):
    """The kernel's epilogue: bf16-rounded pair sums, fp32 SiTU, one rounding."""
    gb = g.to(torch.bfloat16).float()
    ub = u.to(torch.bfloat16).float()
    y = (GATE_CAP * torch.tanh(gb / GATE_CAP) * torch.sigmoid(gb)) * (
        UP_CAP * torch.tanh(ub / UP_CAP)
    )
    return y.to(torch.bfloat16)


def _make_experts(dev, seed=4):
    torch.manual_seed(seed)
    q13 = _rand_q((E, 2 * I, H), dev)
    s13 = _rand_scale((E, 2 * I, H // 32), dev)
    q2 = _rand_q((E, H, I), dev)
    s2 = _rand_scale((E, H, I // 32), dev)
    return q13, s13, q2, s2


def _run_w13(q13, s13, act, ids, topk, tb):
    w = _pack(q13)
    out = torch.empty((ids.numel(), I), dtype=torch.bfloat16, device=act.device)
    torch.ops.strix.raon_moe_w4_decode(
        out, act, w, s13, ids, topk, GATE_CAP, UP_CAP, tb
    )
    return out


def _run_w2(q2, s2, act, ids, tb):
    w = _pack(q2)
    out = torch.empty((ids.numel(), H), dtype=torch.bfloat16, device=act.device)
    torch.ops.strix.raon_moe_w4_decode(out, act, w, s2, ids, 1, 0.0, 0.0, tb)
    return out


@pytest.mark.parametrize("tokens", [1, 3, 8])
@pytest.mark.parametrize("tb", [1, 2, 4, 8])
def test_w13_situ_matches_reference(tokens, tb):
    dev = "cuda"
    topk = 6
    q13, s13, _, _ = _make_experts(dev)
    act = torch.randn(tokens, H, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (tokens * topk,), device=dev, dtype=torch.int32)
    # Force some slots onto the same expert so tb > 1 actually groups.
    ids[: topk * min(tokens, 2)] = 1
    out = _run_w13(q13, s13, act, ids, topk, tb)
    w = _w_fp32(q13, s13)
    for slot in range(ids.numel()):
        e = int(ids[slot])
        g = act[slot // topk].float() @ w[e, 0::2].t()
        u = act[slot // topk].float() @ w[e, 1::2].t()
        ref = _situ(g, u)
        torch.testing.assert_close(
            out[slot].float(), ref.float(), rtol=2e-2, atol=2e-2,
            msg=lambda m: f"slot {slot} expert {e}: {m}",
        )


@pytest.mark.parametrize("tokens", [1, 3, 8])
@pytest.mark.parametrize("tb", [1, 2, 4, 8])
def test_w2_matches_reference(tokens, tb):
    dev = "cuda"
    _, _, q2, s2 = _make_experts(dev)
    slots = tokens * 6
    act = torch.randn(slots, I, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (slots,), device=dev, dtype=torch.int32)
    ids[: 2 * min(slots, 6)] = 2
    out = _run_w2(q2, s2, act, ids, tb)
    w = _w_fp32(q2, s2)
    for slot in range(slots):
        e = int(ids[slot])
        ref = (act[slot].float() @ w[e].t()).to(torch.bfloat16)
        torch.testing.assert_close(
            out[slot].float(), ref.float(), rtol=2e-2, atol=2e-2,
            msg=lambda m: f"slot {slot} expert {e}: {m}",
        )


def test_padding_and_out_of_range_ids_are_zero():
    dev = "cuda"
    q13, s13, q2, s2 = _make_experts(dev)
    act = torch.randn(2, H, device=dev, dtype=torch.bfloat16)
    ids = torch.tensor([-1, 0, E, 1, -1, 3] + [0] * 6, device=dev, dtype=torch.int32)
    out = _run_w13(q13, s13, act, ids, 6, 1)
    assert torch.count_nonzero(out[0]) == 0
    assert torch.count_nonzero(out[2]) == 0
    assert torch.count_nonzero(out[4]) == 0
    assert torch.count_nonzero(out[1]) > 0
    act2 = torch.randn(ids.numel(), I, device=dev, dtype=torch.bfloat16)
    out2 = _run_w2(q2, s2, act2, ids, 1)
    assert torch.count_nonzero(out2[0]) == 0
    assert torch.count_nonzero(out2[2]) == 0
    assert torch.count_nonzero(out2[1]) > 0


def test_batch_and_tb_invariance():
    """A token's output bits do not depend on the batch or the tb width."""
    dev = "cuda"
    topk = 6
    q13, s13, _, _ = _make_experts(dev)
    act = torch.randn(3, H, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (3 * topk,), device=dev, dtype=torch.int32)
    solo = _run_w13(q13, s13, act[:1], ids[:topk], topk, 1)
    batch1 = _run_w13(q13, s13, act, ids, topk, 1)
    batch4 = _run_w13(q13, s13, act, ids, topk, 4)
    assert torch.equal(solo[0], batch1[0])
    assert torch.equal(solo[0], batch4[0])
    # Token 1 alone vs inside the batch, at another tb.
    solo1 = _run_w13(q13, s13, act[1:2], ids[topk : 2 * topk], topk, 2)
    assert torch.equal(solo1[0], batch4[topk])


def test_cuda_graph_replay():
    dev = "cuda"
    topk = 6
    q13, s13, q2, s2 = _make_experts(dev)
    act = torch.randn(2, H, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (2 * topk,), device=dev, dtype=torch.int32)
    w13 = _pack(q13)
    out = torch.empty((ids.numel(), I), dtype=torch.bfloat16, device=dev)
    eager = _run_w13(q13, s13, act, ids, topk, 2).clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.raon_moe_w4_decode(
            out, act, w13, s13, ids, topk, GATE_CAP, UP_CAP, 2
        )
    out.zero_()
    g.replay()
    assert torch.equal(out, eager)


def test_plugin_gate():
    from types import SimpleNamespace

    from strix_vllm.models.raon1.kernels import w4_experts_ok

    dev = "cuda"
    q13, s13, q2, s2 = _make_experts(dev)

    def experts(w13, s13_, w2, s2_):
        return SimpleNamespace(
            w13_weight=w13,
            w13_weight_scale=s13_,
            w2_weight=w2,
            w2_weight_scale=s2_,
            gate_cap=GATE_CAP,
            up_cap=UP_CAP,
        )

    ct = experts(_pack(q13), s13, _pack(q2), s2)
    assert w4_experts_ok(ct)
    # MXFP8 experts must be refused (wrong dtype).
    mx = experts(
        q13.to(torch.float8_e4m3fn),
        s13.to(torch.uint8),
        q2.to(torch.float8_e4m3fn),
        s2.to(torch.uint8),
    )
    assert not w4_experts_ok(mx)
