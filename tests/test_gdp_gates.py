# SPDX-License-Identifier: GPL-3.0-only
"""`strix::gdp_gates` vs the fp32 gate arithmetic of Mistral 5's GDP layers.

`MistralGDPAttention._gates` (vllm/models/mistral/mistral_large5/amd/gdp.py)
splits its packed gate logits [T, HV + HV * H] into the decay [T, HV] and the
Householder beta logits [T, HV, H], then runs `compute_log_decay` plus a
sigmoid over them. `strix::gdp_gates` (csrc/gdn/gdp_gates.hip) computes both
tensors in one launch, in the fp32 the reference chain is evaluated in:

  g    = -exp(A_log) * softplus(decay + dt_bias)   (clamped up to the layer's
                                                   decay_lower_bound)
  beta = sigmoid(beta_logits)

The reference here is that same torch chain, written directly. Beyond the
happy path this file covers empty and long forwards, bf16 / fp16 / fp32 gate
logits and A_log / dt_bias dtypes, a dense gate logits buffer plus the strided
layouts the model hands over (a slice of a wider fused-projection row, and
every other row of a taller one), the softplus threshold's both sides, the
lower bound, CUDA-graph capture and replay, and the Meta kernel.
"""

import pytest
import strix
import torch
import torch.nn.functional as F

DEV = "cuda"
# NemoChonk-Nano-95B-A7B's GDP layers: 24 v heads, 3 Householder updates.
HV, H = 24, 3
# 2048 tokens (prefill), 0 (an empty forward still returns both tensors).
TOKENS = (0, 1, 4, 16, 128, 2048)
LAYOUTS = ("dense", "row_slice", "row_stride")
# Both are computed in fp32 from the same converted inputs; the few ULP left
# are the device libm's log1pf / expf against torch's own.
TOL = {"rtol": 1e-5, "atol": 1e-6}


def _has_op() -> bool:
    try:
        torch.ops.strix.gdp_gates  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


pytestmark = pytest.mark.skipif(
    not strix.is_supported_device() or not _has_op(),
    reason="needs gfx1151 and strix::gdp_gates",
)


def _reference(logits, a_log, dt_bias, hv=HV, h=H, lower_bound=None):
    """`compute_log_decay` + `_gates` in fp32, as the fork writes them."""
    decay, beta_logits = logits.float().split([hv, hv * h], dim=-1)
    g = -a_log.float().exp() * F.softplus(decay + dt_bias.float())
    if lower_bound is not None:
        g = g.clamp_min(lower_bound)
    return g, beta_logits.unflatten(-1, (hv, h)).sigmoid()


def _params(hv=HV, seed=0) -> tuple[torch.Tensor, torch.Tensor]:
    """A_log (positive: it is exp'd) and dt_bias, as the model's parameters."""
    torch.manual_seed(seed)
    return (
        torch.rand(hv, device=DEV, dtype=torch.float32) * 3.0,
        torch.randn(hv, device=DEV, dtype=torch.float32),
    )


def _logits(tokens, dtype=torch.bfloat16, seed=0) -> dict[str, torch.Tensor]:
    """The packed gate logits in the layouts the model hands the kernel over.

    The forward slices one fused projection, so a row is not dense: only the
    last stride is required to be 1 and the row stride is arbitrary.
    """
    torch.manual_seed(seed)
    width = HV * (1 + H)
    dense = torch.randn(tokens, width, device=DEV, dtype=dtype) * 3.0
    wider = torch.randn(tokens, width + 24, device=DEV, dtype=dtype) * 3.0
    taller = torch.randn(2 * tokens, width, device=DEV, dtype=dtype) * 3.0
    return {
        "dense": dense,
        "row_slice": wider[:, :width],
        "row_stride": taller[::2],
    }


def _call(logits, a_log, dt_bias, hv=HV, h=H, lower_bound=None):
    return torch.ops.strix.gdp_gates(logits, a_log, dt_bias, hv, h, lower_bound)


def _check(got, want, what):
    """A fresh contiguous fp32 output matching the fp32 reference."""
    assert got.shape == want.shape, what
    assert got.dtype == torch.float32 and got.is_contiguous(), what
    torch.testing.assert_close(got, want, msg=what, **TOL)


@pytest.mark.parametrize("lower_bound", [None, -2.5])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("tokens", TOKENS)
def test_parity(tokens, dtype, layout, lower_bound):
    """Every token count, gate dtype and row layout matches the reference."""
    a_log, dt_bias = _params()
    logits = _logits(tokens, dtype)[layout]
    assert logits.stride(-1) == 1 and logits.shape == (tokens, HV * (1 + H))

    g, beta = _call(logits, a_log, dt_bias, lower_bound=lower_bound)

    want_g, want_beta = _reference(logits, a_log, dt_bias, lower_bound=lower_bound)
    _check(g, want_g, f"g T={tokens} {dtype} {layout} lb={lower_bound}")
    _check(beta, want_beta, f"beta T={tokens} {dtype} {layout} lb={lower_bound}")


@pytest.mark.parametrize("param_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_param_dtypes(param_dtype):
    """A_log / dt_bias are widened to fp32 in kernel from any of the dtypes."""
    a_log, dt_bias = _params(seed=3)
    a, d = a_log.to(param_dtype), dt_bias.to(param_dtype)
    logits = _logits(16, seed=4)["dense"]

    g, beta = _call(logits, a, d)

    want_g, want_beta = _reference(logits, a, d)
    _check(g, want_g, f"g A_log={param_dtype}")
    _check(beta, want_beta, f"beta A_log={param_dtype}")


def test_softplus_threshold_and_lower_bound():
    """x on both sides of the softplus threshold, and the decay lower bound."""
    values = torch.tensor([-30.0, 0.0, 20.0, 30.0, 50.0, 90.0], device=DEV)
    tokens = values.numel()
    logits = torch.empty(tokens, HV * (1 + H), device=DEV)
    # dt_bias is zero here so the decay column is exactly the softplus input.
    logits[:, :HV] = values[:, None]
    logits[:, HV:] = torch.linspace(-40.0, 40.0, tokens * HV * H, device=DEV).view(
        tokens, HV * H
    )
    a_log, _ = _params(seed=6)
    dt_bias = torch.zeros(HV, device=DEV)

    for lower_bound in (None, -2.5):
        g, beta = _call(logits, a_log, dt_bias, lower_bound=lower_bound)
        want_g, want_beta = _reference(logits, a_log, dt_bias, lower_bound=lower_bound)
        _check(g, want_g, f"g extremes lb={lower_bound}")
        _check(beta, want_beta, f"beta extremes lb={lower_bound}")
        if lower_bound is not None:
            assert g.min() >= lower_bound
            # x = 90 gives a large negative log-decay, far below the bound:
            # that row is clamped exactly.
            assert torch.equal(g[-1], torch.full_like(g[-1], lower_bound))

    # Above the threshold softplus is the input, so g is the plain product.
    g, _ = _call(logits, a_log, dt_bias)
    for row, x in enumerate(values.tolist()):
        if x <= 20.0:
            continue
        want = -a_log.exp() * x
        torch.testing.assert_close(g[row], want, msg=f"sp({x})", **TOL)


def test_column_strided_gate_logits_are_rejected():
    """The kernel needs stride(1) == 1: a column slice is a caller bug."""
    a_log, dt_bias = _params(seed=7)
    wide = torch.randn(4, 2 * HV * (1 + H), device=DEV, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="stride"):
        _call(wide[:, ::2], a_log, dt_bias)


def test_wrong_width_is_rejected():
    """HV / H must describe the packed row the layer produced."""
    a_log, dt_bias = _params(seed=8)
    logits = _logits(4, seed=9)["dense"]
    with pytest.raises(RuntimeError, match="gate_logits"):
        _call(logits, a_log, dt_bias, h=H + 1)


@pytest.mark.parametrize("tokens", [1, 4])
def test_cuda_graph_capture_and_replay(tokens):
    """Capture-safe: the launch allocates and synchronizes nothing host-side."""
    a_log, dt_bias = _params(seed=11)
    logits = _logits(tokens, seed=12)["dense"]

    # Warm up outside the graph (the first call loads the module and grows the
    # allocator), then capture one forward.
    _call(logits, a_log, dt_bias)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g, beta = _call(logits, a_log, dt_bias)
    start = logits.clone()

    for scale in (1.0, 2.0):
        logits.copy_(start * scale)
        graph.replay()
        torch.cuda.synchronize()

        want_g, want_beta = _reference(logits, a_log, dt_bias)
        _check(g, want_g, f"replayed g T={tokens} x{scale}")
        _check(beta, want_beta, f"replayed beta T={tokens} x{scale}")
    # The replay wrote through the captured output buffers, not fresh ones.
    assert g.data_ptr() != 0 and beta.numel() == tokens * HV * H


def test_meta_kernel():
    """torch.compile learns both outputs' shapes and dtypes without a device."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    tokens = 7
    with FakeTensorMode():
        logits = torch.empty((tokens, HV * (1 + H)), device=DEV, dtype=torch.bfloat16)
        a_log, dt_bias = _params()
        g, beta = _call(logits, a_log, dt_bias, lower_bound=-2.5)

        assert g.shape == (tokens, HV) and g.dtype == torch.float32
        assert g.is_contiguous()
        assert beta.shape == (tokens, HV, H) and beta.dtype == torch.float32
        assert beta.is_contiguous()
