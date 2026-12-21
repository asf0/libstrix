# SPDX-License-Identifier: GPL-3.0-only
"""strix::gemma_rmsnorm_bf16 against the fork's Triton gemma_rmsnorm /
gemma_fused_add_rmsnorm (models/minimax_m3/amd/ops/gemma_rmsnorm.py), bit for
bit: every output and residual_out element compared as bits. Hidden 2048
(Qwen3.6-35B-A3B) and 5120 (Qwen3.8-27B), plus one size in each other thread
layout the registry row allows (1032, 3072, 8192); rows of decode (1),
speculative verify at batch 1 / 4 / 8 with 8-token windows (8, 32, 64) and a
prefill (2048). Also through the plugin's wrappers on a 3-D input and on rows
with a padded stride.

    bench/container/run.sh python -m pytest tests/test_gemma_rmsnorm_gpu.py -q
"""

import types

import pytest
import torch

import strix

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

EPS = 1e-6


def fork():
    # The ops package re-exports the function under the module's name, so
    # `from ...ops import gemma_rmsnorm` yields the function, not the module.
    import importlib

    return importlib.import_module("vllm.models.minimax_m3.amd.ops.gemma_rmsnorm")


def bits_equal(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16),
                                              b.contiguous().view(torch.int16))


def inputs(rows, n, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(rows, n, generator=g, device="cuda") * scale).bfloat16()
    r = (torch.randn(rows, n, generator=g, device="cuda") * 4 * scale).bfloat16()
    w = (torch.randn(n, generator=g, device="cuda") * 0.2).bfloat16()
    return x, r, w


def mismatch(a, b):
    d = (a.view(torch.int16) != b.view(torch.int16)).nonzero()
    return f"{d.shape[0]} elements differ, first at {d[:4].tolist()}"


@pytest.mark.parametrize("n", [2048, 5120, 1032, 3072, 8192])
@pytest.mark.parametrize("rows", [1, 8, 32, 64, 2048])
@pytest.mark.parametrize("seed", [0, 1])
def test_fused_add(n, rows, seed):
    x, r, w = inputs(rows, n, seed, scale=[1.0, 30.0][seed])
    ref_out, ref_res = fork().gemma_fused_add_rmsnorm(x, r, w, EPS)
    out, res = torch.empty_like(x), torch.empty_like(x)
    torch.ops.strix.gemma_rmsnorm_bf16(out, x, w, EPS, r, res)
    assert bits_equal(res, ref_res), mismatch(res, ref_res)
    assert bits_equal(out, ref_out), mismatch(out, ref_out)


@pytest.mark.parametrize("n", [2048, 5120, 1032, 3072, 8192])
@pytest.mark.parametrize("rows", [1, 8, 64, 2048])
def test_norm(n, rows):
    x, _, w = inputs(rows, n, 3)
    ref = fork().gemma_rmsnorm(x, w, EPS)
    out = torch.empty_like(x)
    torch.ops.strix.gemma_rmsnorm_bf16(out, x, w, EPS)
    assert bits_equal(out, ref), mismatch(out, ref)


def test_tiny_and_large_values():
    """Rows near zero (eps dominates) and rows of large values."""
    x, r, w = inputs(16, 5120, 4)
    x[:4], r[:4] = x[:4] * 1e-4, r[:4] * 1e-4
    x[4:8], r[4:8] = x[4:8] * 1e3, r[4:8] * 1e3
    ref_out, ref_res = fork().gemma_fused_add_rmsnorm(x, r, w, EPS)
    out, res = torch.empty_like(x), torch.empty_like(x)
    torch.ops.strix.gemma_rmsnorm_bf16(out, x, w, EPS, r, res)
    assert bits_equal(res, ref_res) and bits_equal(out, ref_out), mismatch(out, ref_out)


@pytest.mark.parametrize("n", [2048, 5120])
def test_wrappers(n):
    from strix_vllm.models.qwen3_5 import norm as qn

    f = fork()
    fallback_calls = 0

    def spy_rms(*args, **kwargs):
        nonlocal fallback_calls
        fallback_calls += 1
        return f.gemma_rmsnorm(*args, **kwargs)

    def spy_fused(*args, **kwargs):
        nonlocal fallback_calls
        fallback_calls += 1
        return f.gemma_fused_add_rmsnorm(*args, **kwargs)

    mod = types.SimpleNamespace(gemma_rmsnorm=spy_rms, gemma_fused_add_rmsnorm=spy_fused)
    assert qn.install(mod)
    x, r, w = inputs(24, n, 5)
    x3, r3 = x.view(3, 8, n), r.view(3, 8, n)
    assert qn.takes(x, w), "the wrappers would run Triton: nothing compared"
    ref_out, ref_res = f.gemma_fused_add_rmsnorm(x3, r3, w, EPS)
    out, res = mod.gemma_fused_add_rmsnorm(x3, r3, w, EPS)
    assert out.shape == ref_out.shape and res.shape == ref_res.shape
    assert bits_equal(out, ref_out) and bits_equal(res, ref_res)
    assert bits_equal(mod.gemma_rmsnorm(x3, w, EPS), f.gemma_rmsnorm(x3, w, EPS))
    # Rows with a padded stride (a view into a wider buffer).
    wide = torch.randn(24, n + 64, device="cuda").bfloat16()
    xs = wide[:, :n]
    assert qn.takes(xs, w)
    ref_out, ref_res = f.gemma_fused_add_rmsnorm(xs, r, w, EPS)
    out, res = mod.gemma_fused_add_rmsnorm(xs, r, w, EPS)
    assert bits_equal(out, ref_out) and bits_equal(res, ref_res)
    assert fallback_calls == 0, "gemma_rmsnorm wrappers silently fell back to Triton"


def test_cuda_graph():
    """Captured and replayed, the result of the eager call."""
    x, r, w = inputs(8, 5120, 6)
    out, res = torch.empty_like(x), torch.empty_like(x)
    ref_out, ref_res = fork().gemma_fused_add_rmsnorm(x, r, w, EPS)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        torch.ops.strix.gemma_rmsnorm_bf16(out, x, w, EPS, r, res)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.gemma_rmsnorm_bf16(out, x, w, EPS, r, res)
    out.zero_()
    res.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert bits_equal(out, ref_out) and bits_equal(res, ref_res)
