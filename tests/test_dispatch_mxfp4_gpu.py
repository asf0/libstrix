# SPDX-License-Identifier: GPL-3.0-only
"""GPU half of test_dispatch_mxfp4.py (needs a gfx1151): the C++ MXFP4 linear
against the frozen Python path with the real kernels.

- bitwise: `strix::linear_mxfp4` equals tests/legacy/mxfp4.py `_apply_impl`
  (torch.equal) over rows (gemv, hipBLASLt after the dequantizer, the WMMA
  tile), K, activation and weight layouts, bias;
- torch.compile(fullgraph=True, dynamic=True) equals eager bit for bit, one
  compile for every M (error_on_recompile), with M crossing every route;
- CUDA graphs: capture and replay at M = 1, 2 (gemv), 4, 16 (WMMA) and 1024
  (dequantizer + hipBLASLt), static input buffers, equals eager.
Run: bench/container/run.sh python -m pytest tests/test_dispatch_mxfp4_gpu.py -q
"""

import itertools

import pytest
import torch
import torch._dynamo

import strix
from test_dispatch_mxfp4 import BF16, N, U8, leg, x_variant  # noqa: F401
from test_dispatch_w8a8 import raw

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

OPS = torch.ops.strix


def device_weights(k, w_kind="contig", seed=0):
    """Quark-style MXFP4: e2m1 pairs u8 [N, K/2] and e8m0 scales u8 [N, K/32]
    near 2^0."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    kb = k // 2
    pad = {"contig": 0, "pitched": 8, "aligned": 16}[w_kind]
    full = torch.randint(0, 256, (N, kb + pad), device="cuda", dtype=U8, generator=g)
    w = full[:, :kb] if pad else full
    s = torch.randint(118, 134, (N, k // 32), device="cuda", dtype=U8, generator=g)
    return w, s


def device_x(m, k, kind, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = x_variant(kind, m, k, "cuda")
    buf = torch.randn(x.untyped_storage().nbytes() // x.element_size(), device="cuda",
                      generator=g).to(BF16)
    return buf.as_strided(x.shape, x.stride(), x.storage_offset())


def pair(x, w, s, b):
    """(legacy, new) results, or None when the legacy path rejects the input:
    then the new op must raise the same error (M = 1 with a row pitch that is
    not a multiple of 16 bytes, and a misaligned weight pitch, are rejected by
    the kernels' own checks)."""
    try:
        want = leg()._apply_impl(x, w, s, b)
    except RuntimeError as e:
        with pytest.raises(RuntimeError) as got:
            OPS.linear_mxfp4(x, w, s, b)
        assert str(got.value).split("\n")[0] == str(e).split("\n")[0]
        return None
    return want, OPS.linear_mxfp4(x, w, s, b)


def _new_use_dequant(m, k):
    # Matches mxfp4_linear_use_dequant in csrc/dispatch/linear_mxfp4.cpp
    if k <= 2048:
        return m >= 512
    if k == 4096 or k >= 8192:
        return False
    return m >= 4096


def _same_choice_as_legacy(m, k, x, w, b):
    if m <= 8 and b is None and x.is_contiguous() and x.stride(0) % 8 == 0 and w.stride(0) % 16 == 0:
        return m <= 2
    return _new_use_dequant(m, k) == leg().use_dequant(m, k)


def _close_bf16(got, want):
    a, b = got.float(), want.float()
    amax = b.abs().amax().clamp_min(torch.finfo(torch.float32).tiny)
    torch.testing.assert_close(a / amax, b / amax, rtol=0, atol=2**-7)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("w_kind", ["contig", "pitched", "aligned"])
@pytest.mark.parametrize("k", [256, 1024, 2688, 8192])
def test_bitwise_equal_to_legacy(k, w_kind, bias):
    w, s = device_weights(k, w_kind)
    b = torch.randn(N, device="cuda").to(BF16) if bias else None
    ms = [1, 2, 3, 5, 16, 33, 513, 1023, 1024, 1025, 2048]
    compared = 0
    for kind, m in itertools.product(["contig", "pitched", "pitch4", "offset8", "colslice"], ms):
        x = device_x(m, k, kind)
        r = pair(x, w, s, b)
        if r is None:
            continue
        want, got = r
        compared += 1
        torch.cuda.synchronize()
        assert got.dtype == want.dtype and got.shape == want.shape and got.stride() == want.stride()
        # Post-freeze: M in 3..8 takes mxfp4_gemv, and post-LUT mxfp4_wmma_gemm
        # updates the dequant crossover (different fp32 summation order -> close).
        if not _same_choice_as_legacy(m, k, x, w, b):
            _close_bf16(got, want)
        else:
            assert torch.equal(raw(got), raw(want)), (m, k, kind, w_kind, bias)
    # "pitched" weights (8 bytes of padding) are rejected for every x
    assert (compared == 0) == (w_kind == "pitched")


def test_bitwise_long_k_keeps_the_fused_tile_at_large_m():
    # K above 8192 keeps the fused WMMA tile across M (post-LUT beats hipBLASLt)
    k = 10752
    w, s = device_weights(k)
    for m in (2048, 4096):
        x = device_x(m, k, "contig")
        got = OPS.linear_mxfp4(x, w, s, None)
        want = leg()._apply_impl(x, w, s, None)
        if _same_choice_as_legacy(m, k, x, w, None):
            assert torch.equal(raw(got), raw(want))
        else:
            _close_bf16(got, want)


def test_bitwise_zero_rows():
    w, s = device_weights(256)
    x = torch.empty(0, 256, device="cuda", dtype=BF16)
    # no kernel takes 0 rows: the legacy path raises, and so does the op
    with pytest.raises(RuntimeError, match="mxfp4_gemv is for M <= 8"):
        leg()._apply_impl(x, w, s, None)
    with pytest.raises(RuntimeError, match="mxfp4_gemv is for M <= 8"):
        OPS.linear_mxfp4(x, w, s, None)


# ------------------------------------------------------------------ compile


def _f(x, w, s, b):
    return OPS.linear_mxfp4(x, w, s, b) + 1


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("bias", [False, True])
def test_compile_dynamic_bitwise_and_no_recompile(backend, bias):
    k = 2688
    w, s = device_weights(k)
    b = torch.randn(N, device="cuda").to(BF16) if bias else None
    torch._dynamo.reset()
    compiled = torch.compile(_f, backend=backend, dynamic=True, fullgraph=True)

    def run(m):
        x = device_x(m, k, "contig", seed=m)
        want = _f(x, w, s, b)
        torch._dynamo.decorators.mark_unbacked(x, 0)  # M = 1 must not specialize
        got = compiled(x, w, s, b)
        torch.cuda.synchronize()
        assert torch.equal(raw(got), raw(want)), m
        leg_out = leg()._apply_impl(x, w, s, b) + 1
        if _same_choice_as_legacy(m, k, x, w, b):
            assert torch.equal(raw(got), raw(leg_out)), m
        else:
            _close_bf16(got, leg_out)

    run(5)  # traced with a symbolic M
    with torch._dynamo.config.patch(error_on_recompile=True):
        for m in (1, 2, 4, 16, 33, 1023, 1024, 2048):  # gemv, tile, dequant + hipBLASLt
            run(m)
    torch._dynamo.reset()


# --------------------------------------------------------------- CUDA graphs


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("k", [1024, 2688])
@pytest.mark.parametrize("m", [1, 2, 4, 16, 1024])
def test_cuda_graph_replay_equals_eager(m, k, bias):
    w, s = device_weights(k)
    b = torch.randn(N, device="cuda").to(BF16) if bias else None
    x = device_x(m, k, "contig", seed=1)  # the static input buffer
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):  # warm up the kernels (and hipBLASLt) outside the capture
            OPS.linear_mxfp4(x, w, s, b)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = OPS.linear_mxfp4(x, w, s, b)
    for seed in (2, 3):
        x.copy_(device_x(m, k, "contig", seed=seed))
        graph.replay()
        torch.cuda.synchronize()
        want = leg()._apply_impl(x.clone(), w, s, b)
        if not _same_choice_as_legacy(m, k, x, w, b):
            _close_bf16(out, want)
        else:
            assert torch.equal(raw(out), raw(want)), (m, k, seed)
        assert torch.equal(raw(out), raw(OPS.linear_mxfp4(x, w, s, b)))
