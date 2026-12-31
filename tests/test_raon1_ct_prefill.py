# SPDX-License-Identifier: GPL-3.0-only
"""CT prefill pointwise kernels: raon_situ_glu_interleaved (new) and the
reused raon_combine_bf16 with identity=False, on the Raon-1-mini
compressed-tensors prefill path (M > 64 tokens).

raon_situ_glu_interleaved must be BIT FOR BIT the fork's eager fp32
situ_glu_interleaved (vllm/models/raon1_mini/amd/ops/moe.py): every fp32 op
rounded on its own, device-library tanhf / expf, one round-to-nearest-even
bf16 store — including eager torch's scalar-division semantics (tensor /
python float is a multiply by float(1.0 / cap), verified bitwise).

raon_combine_bf16 with identity=False (sel = the fork tiled layout's src2dst,
-1 rows count 0) reproduces the fork's eager weighted_combine plus the
shared-expert and steering adds up to torch's `.sum(1)` reduction order,
which is a size-dependent vectorized tree no fixed fp32 order reproduces
(verified by exhaustive order search): measured deviation is at most one bf16
ulp at O(1) magnitude (max absolute diff 2^-7) on <= 0.005% of elements on
cancellation-heavy random data — the same deviation the shipped decode path
(identity=True) already has against the same eager reference, so the CT
prefill path reuses the op as the native prefill path does. The end-to-end
quality gates (KLD vs the stock CT path, paired GSM8K) arbitrate the
deviation.

Checks:

- SiTU output bits equal the eager reference across row counts, column
  counts, caps and input ranges (including tanh / sigmoid saturation);
- the combine matches the eager reference within 1 bf16 ulp on <= 0.01% of
  elements, with and without shared / steering;
- CUDA-graph capture + replay reproduces the eager output of both;
- the plugin gates take the CT prefill shapes and refuse bad inputs.
"""

import pytest
import strix  # noqa: F401  (imports _C.so, which registers torch.ops.strix.*)
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

I, H = 1088, 2560
GATE_CAP, UP_CAP = 4.0, 25.0


def _situ_ref(gate_up: torch.Tensor, gate_beta: float, value_beta: float) -> torch.Tensor:
    """The fork's eager situ_glu_interleaved, verbatim."""
    pairs = gate_up.view(gate_up.shape[0], -1, 2).float()
    g, u = pairs[..., 0], pairs[..., 1]
    act = (gate_beta * torch.tanh(g / gate_beta) * torch.sigmoid(g)) * (
        value_beta * torch.tanh(u / value_beta)
    )
    return act.to(gate_up.dtype)


def _combine_ref(down: torch.Tensor, src2dst: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """The fork's eager weighted_combine, verbatim."""
    tokens, k = weights.shape
    num_rows, hidden = down.shape
    padded = torch.cat([down, down.new_zeros(1, hidden)])
    idx = torch.where(src2dst >= 0, src2dst, num_rows).long()
    rows = padded.index_select(0, idx).view(tokens, k, hidden).float()
    return (rows * weights.unsqueeze(-1)).sum(1).to(down.dtype)


def _situ_op(gate_up: torch.Tensor, gate_beta: float, value_beta: float) -> torch.Tensor:
    out = torch.empty(
        (gate_up.shape[0], gate_up.shape[1] // 2),
        dtype=torch.bfloat16,
        device=gate_up.device,
    )
    if out.numel():
        torch.ops.strix.raon_situ_glu_interleaved(out, gate_up, gate_beta, value_beta)
    return out


@pytest.mark.parametrize("rows", [1, 3, 17, 128, 2304])
@pytest.mark.parametrize("cols", [64, I])
@pytest.mark.parametrize("caps", [(GATE_CAP, UP_CAP), (1.5, 7.25), (0.5, 100.0)])
def test_situ_bit_exact(rows, cols, caps):
    dev = "cuda"
    torch.manual_seed(0)
    gate_up = torch.randn(rows, 2 * cols, device=dev, dtype=torch.float32).to(torch.bfloat16)
    got = _situ_op(gate_up, *caps)
    want = _situ_ref(gate_up, *caps)
    assert torch.equal(got, want), (got.float() - want.float()).abs().max().item()


@pytest.mark.parametrize("scale", [1e-3, 1.0, 30.0, 80.0])
def test_situ_bit_exact_ranges(scale):
    """Saturation and tiny-value ranges: tanh / sigmoid limits, rounding edges."""
    dev = "cuda"
    torch.manual_seed(1)
    gate_up = (torch.randn(257, 2 * I, device=dev) * scale).to(torch.bfloat16)
    # A few exact-boundary values: 0, caps, and large magnitudes.
    flat = gate_up.view(-1)
    flat[:8] = torch.tensor([0.0, GATE_CAP, -GATE_CAP, UP_CAP, -UP_CAP, 80.0, -80.0, 1e-4], device=dev)
    got = _situ_op(gate_up, GATE_CAP, UP_CAP)
    want = _situ_ref(gate_up, GATE_CAP, UP_CAP)
    assert torch.equal(got, want), (got.float() - want.float()).abs().max().item()


def test_situ_empty():
    dev = "cuda"
    gate_up = torch.empty(0, 2 * I, device=dev, dtype=torch.bfloat16)
    out = _situ_op(gate_up, GATE_CAP, UP_CAP)
    assert out.shape == (0, I)


def test_situ_cuda_graph_replay():
    dev = "cuda"
    torch.manual_seed(2)
    gate_up = torch.randn(512, 2 * I, device=dev, dtype=torch.bfloat16)
    out = torch.empty(512, I, device=dev, dtype=torch.bfloat16)
    eager = _situ_op(gate_up, GATE_CAP, UP_CAP).clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.raon_situ_glu_interleaved(out, gate_up, GATE_CAP, UP_CAP)
    out.zero_()
    g.replay()
    assert torch.equal(out, eager)


def _make_layout(dev, tokens, topk, rows, hidden, seed=3, invalid=0):
    """A fork-style tiled layout: down [rows, hidden], src2dst [tokens*topk]
    with `invalid` entries set to -1, weights [tokens, topk] fp32."""
    torch.manual_seed(seed)
    down = torch.randn(rows, hidden, device=dev, dtype=torch.float32).to(torch.bfloat16)
    src2dst = torch.randint(0, rows, (tokens * topk,), device=dev, dtype=torch.int32)
    if invalid:
        src2dst[:invalid] = -1
    weights = torch.rand(tokens, topk, device=dev, dtype=torch.float32)
    weights = weights / weights.sum(-1, keepdim=True)
    return down, src2dst, weights


def _combine_op(down, src2dst, weights, topk, shared=None, steer=None, alpha=0.0):
    tokens = weights.shape[0]
    out = torch.empty((tokens, down.shape[1]), dtype=torch.bfloat16, device=down.device)
    torch.ops.strix.raon_combine_bf16(
        out, down, src2dst, weights.reshape(-1), shared, steer, topk, False, float(alpha)
    )
    return out


def _assert_combine_close(got: torch.Tensor, want: torch.Tensor) -> None:
    """raon_combine_bf16 vs the eager reference. torch's .sum(1) reduction
    order is a size-dependent vectorized tree no fixed fp32 order reproduces
    (verified by exhaustive order search), so outputs differ on ~0.004% of
    elements — always by at most one bf16 ulp at O(1) magnitude (max absolute
    diff 2^-7, stable across sizes; the underlying fp32 sums differ by ~1e-7
    relative and only flip the bf16 rounding at knife-edge boundaries, with
    cancellation amplifying the ulp distance at small magnitudes). The shipped
    decode path (identity=True) deviates the same way against the same eager
    reference, so the CT prefill path reuses the op as the native prefill
    path does; the end-to-end gates arbitrate.
    """
    neq = int((got != want).sum())
    assert neq <= max(1, int(0.0001 * got.numel())), f"{neq} mismatches of {got.numel()}"
    amax = float((got.float() - want.float()).abs().max())
    assert amax <= 2**-7 + 1e-9, f"max abs diff {amax}"


@pytest.mark.parametrize("tokens", [1, 5, 65, 2048])
@pytest.mark.parametrize("invalid", [0, 3])
def test_combine_reuse_close(tokens, invalid):
    dev = "cuda"
    topk = 6
    rows = tokens * topk + 7  # padded layout rows, as the fork's plan gives
    down, src2dst, weights = _make_layout(dev, tokens, topk, rows, H, invalid=invalid)
    got = _combine_op(down, src2dst, weights, topk)
    want = _combine_ref(down, src2dst, weights)
    _assert_combine_close(got, want)


def test_combine_shared_steer_close():
    """Rounds #2/#3: the fork adds the shared expert (bf16 add) and the
    steering vector ((out.float() + alpha * c).to(bf16)) after the combine."""
    dev = "cuda"
    topk, tokens, alpha = 6, 129, 0.05
    down, src2dst, weights = _make_layout(dev, tokens, topk, tokens * topk + 5, H, seed=4, invalid=2)
    shared = torch.randn(tokens, H, device=dev, dtype=torch.float32).to(torch.bfloat16)
    steer = torch.randn(H, device=dev, dtype=torch.float32)
    got = _combine_op(down, src2dst, weights, topk, shared=shared, steer=steer, alpha=alpha)
    want = _combine_ref(down, src2dst, weights)
    want = (want.float() + shared.float()).to(torch.bfloat16)
    want = (want.float() + alpha * steer.float()).to(torch.bfloat16)
    _assert_combine_close(got, want)


def test_combine_cuda_graph_replay():
    dev = "cuda"
    topk, tokens = 6, 300
    down, src2dst, weights = _make_layout(dev, tokens, topk, tokens * topk + 3, H, seed=5)
    out = torch.empty(tokens, H, device=dev, dtype=torch.bfloat16)
    eager = _combine_op(down, src2dst, weights, topk).clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.raon_combine_bf16(
            out, down, src2dst, weights.reshape(-1), None, None, topk, False, 0.0
        )
    out.zero_()
    g.replay()
    assert torch.equal(out, eager)


def test_situ_rejects_aliased_output():
    dev = "cuda"
    gate_up = torch.randn(8, 2 * I, device=dev, dtype=torch.bfloat16)
    aliased = gate_up.view(-1)[: 8 * I].view(8, I)
    with pytest.raises(RuntimeError, match="alias"):
        torch.ops.strix.raon_situ_glu_interleaved(aliased, gate_up, GATE_CAP, UP_CAP)


def test_plugin_gates(monkeypatch):
    from types import SimpleNamespace

    from strix_vllm.models.raon1 import kernels as K
    from strix_vllm.models.raon1 import npu as raon_npu

    dev = "cuda"
    gate_up = torch.randn(9, 2 * I, device=dev, dtype=torch.bfloat16)
    assert K.situ_prefill_ok(gate_up)
    assert K.opt_in("raon1_ct_prefill_hip")  # on by default
    assert not K.situ_prefill_ok(gate_up.float())
    assert not K.situ_prefill_ok(gate_up[:, ::2])  # non-contiguous
    assert not K.situ_prefill_ok(gate_up.view(9, I, 2))  # not 2-D

    # Disabling decode (raon1_moe_w4_hip) must not disable prefill shape gating.
    experts = SimpleNamespace(
        w13_weight=torch.zeros((2, 2 * I, H // 8), dtype=torch.int32, device=dev),
        w13_weight_scale=torch.ones((2, 2 * I, H // 32), dtype=torch.bfloat16, device=dev),
        w2_weight=torch.zeros((2, H, I // 8), dtype=torch.int32, device=dev),
        w2_weight_scale=torch.ones((2, H, I // 32), dtype=torch.bfloat16, device=dev),
        gate_cap=GATE_CAP,
        up_cap=UP_CAP,
    )
    assert K.w4_experts_shape_ok(experts)
    assert K.w4_experts_ok(experts)
    monkeypatch.setenv("STRIX_DISABLE", "raon1_moe_w4_hip")
    assert not K.w4_experts_ok(experts)
    assert K.w4_experts_shape_ok(experts)

    # panel_tee skips allocating 2 GiB bf16 panels when GPU_UTIL blocks NPU,
    # and _clear_panels releases attached panels cleanly on open failure.
    monkeypatch.setattr(raon_npu.npu, "util_blocks", lambda: "gpu_util 0.85 > 0.82")
    assert raon_npu.panel_tee(SimpleNamespace(model=SimpleNamespace(layers=[])), iter(())) is None
    in_proj = SimpleNamespace(npu_panel=torch.empty((4, 4), dtype=torch.bfloat16, device=dev))
    gu = SimpleNamespace(npu_panel=torch.empty((4, 4), dtype=torch.bfloat16, device=dev))
    fake_model = SimpleNamespace(
        layers=[
            SimpleNamespace(
                self_attn=SimpleNamespace(in_proj=in_proj),
                moe=SimpleNamespace(shared_experts=SimpleNamespace(gate_up_proj=gu)),
                mlp=None,
            )
        ]
    )
    assert raon_npu._clear_panels(fake_model) == 2
    assert not hasattr(in_proj, "npu_panel") and not hasattr(gu, "npu_panel")
