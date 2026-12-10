# SPDX-License-Identifier: GPL-3.0-only
"""GPU half of test_dispatch_w8a8.py (needs a gfx1151): the C++ W8A8 linear
against the frozen Python path with the real kernels.

- bitwise: `strix::linear_w8a8` equals tests/legacy/int8.py `_apply_impl`
  (torch.equal) over rows, shapes, scale copies, activation layouts, bias;
- load-time prep: `w8a8_prep` and the whole `process_weights_after_loading`
  leave identical bytes, strides and padded storage size, on the device;
- torch.compile(fullgraph=True, dynamic=True) equals eager bit for bit, one
  compile for every M (error_on_recompile), with M crossing every route;
- CUDA graphs: capture and replay at M = 1, 4, 8, 16 (skinny and stream) and
  33 (wmma), static input buffers, equals eager.
Run: bench/container/run.sh python -m pytest tests/test_dispatch_w8a8_gpu.py -q
"""

import itertools

import pytest
import torch
import torch._dynamo

import legacy
import strix
from test_dispatch_w8a8 import (  # noqa: F401  (fixtures and helpers)
    BF16, FP16, F32, I8, U8, layer_state, kernel, leg, make_layer, raw, vllm_stub, x_variant,
)

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

OPS = torch.ops.strix
CU = 40
SHAPES = [(2048, 2048), (1024, 2048), (2048, 512), (256, 4096), (1024, 1024), (512, 128)]
MS = [1, 2, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 300, 2048]


def device_weights(n, k, seed=0, decode=True):
    """Weights as the plugin lays them out: excess-128 bytes, rows re-laid
    off the 1 KiB stride when decode, fp32 scales, and their bf16 copy."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randint(0, 256, (n, k), device="cuda", dtype=U8, generator=g)
    s = (torch.rand(n, device="cuda", generator=g) * 0.01 + 1e-4).to(BF16).float()
    s16 = s.to(BF16) if decode else None
    if decode:
        w = leg()._pad_rows(w)
    return w, s, s16


def device_x(m, k, kind, dtype=BF16, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = x_variant(kind, m, k, "cuda", dtype)
    # fill the whole buffer behind the view: the kernels must read only the view
    buf = torch.randn(x.untyped_storage().nbytes() // x.element_size(), device="cuda",
                      generator=g).to(dtype)
    return buf.as_strided(x.shape, x.stride(), x.storage_offset())


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("n,k", SHAPES)
def test_bitwise_equal_to_legacy(n, k, decode, bias):
    w, s, s16 = device_weights(n, k, decode=decode)
    b = torch.randn(n, device="cuda").to(BF16) if bias else None
    for kind, m in itertools.product(["contig", "pitched", "pitch4", "offset8", "colslice"], MS):
        x = device_x(m, k, kind)
        want = leg()._apply_impl(x, w, s, b, s16, CU)
        got = OPS.linear_w8a8(x, w, s, b, s16, CU)
        torch.cuda.synchronize()
        assert got.dtype == want.dtype and got.shape == want.shape and got.stride() == want.stride()
        assert torch.equal(raw(got), raw(want)), (n, k, m, kind, decode, bias)


def test_bitwise_fp16_activations():
    w, s, _ = device_weights(1024, 2048, decode=True)
    s16 = s.to(FP16)
    # fp16 activations with fp16 scales: w8a16_stream_gemm is bf16-only, so
    # 9-32 rows now fall back cleanly to w8a8_wmma_gemm instead of crashing.
    for m in (9, 32):
        x = device_x(m, 2048, "contig", FP16)
        got = OPS.linear_w8a8(x, w, s, None, s16, CU)
        assert got.shape == (m, 1024) and got.dtype == FP16 and torch.isfinite(got.float()).all()
    for m in (1, 8, 33, 300):
        x = device_x(m, 2048, "contig", FP16)
        assert torch.equal(raw(leg()._apply_impl(x, w, s, None, s16, CU)),
                           raw(OPS.linear_w8a8(x, w, s, None, s16, CU)))
    # scales in the other half dtype: the w8a8 route
    x = device_x(4, 2048, "contig", BF16)
    assert torch.equal(raw(leg()._apply_impl(x, w, s, None, s16, CU)),
                       raw(OPS.linear_w8a8(x, w, s, None, s16, CU)))


def test_bitwise_zero_rows():
    w, s, s16 = device_weights(256, 1024)
    x = torch.empty(0, 1024, device="cuda", dtype=BF16)
    out = OPS.linear_w8a8(x, w, s, None, s16, CU)
    assert out.shape == (0, 256) and out.dtype == BF16


# ---------------------------------------------------------------- load time


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("dtype", [I8, U8])
@pytest.mark.parametrize("n,k,stride_pad", [(256, 1024, 0), (128, 2048, 0), (64, 256, 0),
                                            (64, 1024, 128), (32, 192, 0)])
@pytest.mark.parametrize("params_dtype", [BF16, FP16])
def test_process_weights_on_the_device(vllm_stub, decode, dtype, n, k, stride_pad, params_dtype):
    from strix_vllm import int8 as new

    vllm_stub.setenv("STRIX_ENABLE" if decode else "STRIX_DISABLE", "w8a8_decode")

    old_layer = make_layer(n, k, dtype, (n, 1), params_dtype, stride_pad, device="cuda")
    new_layer = make_layer(n, k, dtype, (n, 1), params_dtype, stride_pad, device="cuda")
    old, nw = kernel(leg()), kernel(new)
    old.process_weights_after_loading(old_layer)
    nw.process_weights_after_loading(new_layer)
    torch.cuda.synchronize()
    assert layer_state(new_layer) == layer_state(old_layer)
    assert new_layer.weight.device.type == "cuda"
    if k % 128 == 0:
        # the loaded layer then serves the same outputs
        x = device_x(8, k, "contig", params_dtype)
        got = OPS.linear_w8a8(x, new_layer.weight, new_layer.weight_scale, None,
                              new_layer._strix_w_s16, nw._cu_count)
        want = leg()._apply_impl(x, old_layer.weight, old_layer.weight_scale, None,
                                 old_layer._strix_w_s16, old._cu_count)
        assert torch.equal(raw(got), raw(want))


def test_pad_rows_on_the_device():
    for n, k in [(256, 1024), (64, 2048), (64, 512)]:
        w = torch.randint(0, 256, (n, k), device="cuda", dtype=U8)
        a, b = leg()._pad_rows(w), OPS.w8a8_pad_rows(w)
        assert a.stride() == b.stride() and a.untyped_storage().nbytes() == b.untyped_storage().nbytes()
        assert torch.equal(a, b)


# ------------------------------------------------------------------ compile


def _f(x, w, s, s16, b):
    return OPS.linear_w8a8(x, w, s, b, s16, CU) + 1


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("bias", [False, True])
def test_compile_dynamic_bitwise_and_no_recompile(backend, bias):
    w, s, s16 = device_weights(1024, 2048)
    b = torch.randn(1024, device="cuda").to(BF16) if bias else None
    torch._dynamo.reset()
    compiled = torch.compile(_f, backend=backend, dynamic=True, fullgraph=True)

    def run(m):
        x = device_x(m, 2048, "contig", seed=m)
        want = _f(x, w, s, s16, b)
        torch._dynamo.decorators.mark_unbacked(x, 0)  # M = 1 must not specialize
        got = compiled(x, w, s, s16, b)
        torch.cuda.synchronize()
        assert torch.equal(raw(got), raw(want)), m
        assert torch.equal(raw(got), raw(leg()._apply_impl(x, w, s, b, s16, CU) + 1)), m

    run(5)  # traced with a symbolic M
    with torch._dynamo.config.patch(error_on_recompile=True):
        for m in (1, 4, 8, 9, 16, 33, 64, 300, 1024):  # skinny, stream, wmma
            run(m)
    torch._dynamo.reset()


# --------------------------------------------------------------- CUDA graphs


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("n,k", [(1024, 2048), (2048, 512)])
@pytest.mark.parametrize("m", [1, 4, 8, 16, 33])
def test_cuda_graph_replay_equals_eager(m, n, k, bias):
    w, s, s16 = device_weights(n, k)
    b = torch.randn(n, device="cuda").to(BF16) if bias else None
    x = device_x(m, k, "contig", seed=1)  # the static input buffer
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):  # warm up the kernels outside the capture
            OPS.linear_w8a8(x, w, s, b, s16, CU)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = OPS.linear_w8a8(x, w, s, b, s16, CU)
    for seed in (2, 3):
        x.copy_(device_x(m, k, "contig", seed=seed))
        graph.replay()
        torch.cuda.synchronize()
        want = leg()._apply_impl(x.clone(), w, s, b, s16, CU)
        assert torch.equal(raw(out), raw(want)), (m, n, k, seed)
        assert torch.equal(raw(out), raw(OPS.linear_w8a8(x, w, s, b, s16, CU)))
