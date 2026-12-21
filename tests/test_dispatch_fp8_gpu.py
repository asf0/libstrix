# SPDX-License-Identifier: GPL-3.0-only
"""The FP8 linear in C++ (torch.ops.strix.linear_fp8, fp8_prep_block,
fp8_prep_channel) against the frozen Python (tests/legacy/fp8.py), with the
real HIP kernels. GPU only (gfx1151); the CPU half is
tests/test_dispatch_fp8.py.

- bitwise: the legacy `_apply_impl` and the C++ op, every route (skinny, WMMA
  raw and bf16, dequantize + hipBLASLt, sliced), block and channel scales,
  raw on and off, bias, padded rows, strided activations: `torch.equal`.
- the load-time prep on cuda tensors: bytes (the uninitialized pad filled by
  deterministic mode), shapes, strides, storage offset and padded storage size
  identical.
- the Meta kernel against the real output (shape, dtype, strides).
- torch.compile(fullgraph=True, dynamic=True), inductor and aot_eager, equal
  to eager bit for bit with no recompile across M.
- CUDA graphs: capture and replay at M = 1, 4, 8, 16 (skinny, listed and
  unlisted shapes) equal to eager.

Run (one GPU job at a time; see AGENTS.md):
    bench/container/run.sh python -m pytest tests/test_dispatch_fp8_gpu.py -q
"""

import pytest
import torch
import torch._dynamo

import legacy
import strix
from test_dispatch_fp8 import (  # noqa: F401
    legacy_prep_block,
    legacy_prep_channel,
    scale_shape,
)
from test_strix_api import deterministic_empty  # noqa: F401  (autouse)

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

OPS = torch.ops.strix
BF16, FP16, F32, FP8 = torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn
CU = 40


def leg():
    return legacy.load("fp8")


def fp8_weight(n, k, seed=0, pad=None):
    """[N, K] e4m3 weight; pad: extra bytes per row (a view of a wider buffer),
    default as the plugin lays them out (128 when K is a multiple of 1 KiB)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, device="cuda", generator=g) * 40).clamp(-448, 448).to(FP8)
    pad = (128 if k % 1024 == 0 else 0) if pad is None else pad
    if not pad:
        return w
    buf = torch.empty(n, k + pad, dtype=FP8, device="cuda")
    buf[:, :k] = w
    return buf[:, :k]


def scales(n, k, block, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.rand(scale_shape(n, k, block), device="cuda", generator=g) * 0.02 + 0.005


def acts(m, k, seed=2, kind="contig"):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if kind == "slice":
        return torch.randn(m, k + 64, device="cuda", generator=g).to(BF16)[:, 32 : 32 + k]
    return torch.randn(m, k, device="cuda", generator=g).to(BF16)


def bias_of(n, seed=3):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(n, device="cuda", generator=g) * 0.1).to(BF16)


# (n, k, block): Qwen3.8-27B out_proj (skinny to 6 rows), a table shape with an
# empty entry (WMMA from one row), Muse-Glimmer down_proj (skinny to 12), the
# gemma-4 per-channel shapes, unlisted ones, and K >= 16384 for the slices.
SHAPES = [
    (5120, 6144, True),
    (2048, 4096, True),
    (6656, 19968, True),
    (5376, 16384, False),
    (9216, 2048, False),
    (640, 2048, True),
    (300, 2048, False),
    (256, 16384, True),
]
ROWS = [1, 2, 5, 6, 8, 12, 16, 17, 64, 256, 257, 767, 768, 1025, 2050]


def raw_false_ref(w, x, s, b, m, n, k, block):
    """The kernel linear_fp8 runs with raw=False on a bf16 activation, called
    directly: fp8_skinny_gemm on the shapes that have a table entry (it stages
    and dots bf16 now, so FP16_ACT_UNSAFE no longer stops it), else the
    bf16-staging fp8_wmma_gemm. fp8_wmma_gemm_raw never runs with raw=False."""
    kernel, cfg = OPS.linear_fp8_choose(m, n, k, block, False)
    if kernel == "fp8_skinny_gemm":
        return OPS.fp8_skinny_gemm(w, x, s, b, CU, cfg)
    out = OPS.fp8_wmma_gemm(w, x, s)
    return out if b is None else out + b


@pytest.mark.parametrize("n,k,block", SHAPES)
@pytest.mark.parametrize("raw", [False, True])
def test_bitwise_against_legacy(n, k, block, raw):
    w, s = fp8_weight(n, k), scales(n, k, block)
    for m in ROWS:
        if m > 1100 and n * k > 40_000_000:
            continue  # the dequantized copy of the largest shapes
        for with_bias in (False, True):
            x = acts(m, k)
            b = bias_of(n) if with_bias else None
            want = leg()._apply_impl(x, w, s, b, CU, raw)
            got = OPS.linear_fp8(x, w, s, b, CU, raw)
            assert (got.shape, got.stride(), got.dtype) == (want.shape, want.stride(), want.dtype)
            if not raw and m <= 16:
                # C1 fix, since narrowed: raw=False never runs the fp16 raw tile.
                # Post-freeze update: bf16 activations keep fp8_skinny_gemm, where
                # legacy fell back to bf16 fp8_wmma_gemm.
                assert torch.equal(got, raw_false_ref(w, x, s, b, m, n, k, block)), (
                    m, n, k, block, raw, with_bias)
            else:
                assert torch.equal(got, want), (m, n, k, block, raw, with_bias)


@pytest.mark.parametrize("m", [1, 5, 6, 40, 300, 800])
def test_bitwise_strided_activations(m):
    n, k = 640, 2048
    w, s = fp8_weight(n, k), scales(n, k, True)
    x = acts(m, k, kind="slice")
    for raw in (False, True):
        got = OPS.linear_fp8(x, w, s, None, CU, raw)
        if not raw and m <= 16:
            assert torch.equal(got, raw_false_ref(w, x.contiguous(), s, None, m, n, k, True))
        else:
            assert torch.equal(got, leg()._apply_impl(x, w, s, None, CU, raw))


@pytest.mark.parametrize("n,k,block", [(5120, 6144, True), (640, 2048, False)])
def test_skinny_cfg_every_row_count(n, k, block):
    """The op at each row count from 1 to 20 on the real kernels (the routing
    changes at the table's end and at 16)."""
    w, s = fp8_weight(n, k), scales(n, k, block)
    for m in range(1, 21):
        x = acts(m, k, seed=m)
        for raw in (False, True):
            got = OPS.linear_fp8(x, w, s, None, CU, raw)
            if not raw and m <= 16:
                assert torch.equal(
                    got, raw_false_ref(w, x, s, None, m, n, k, block)), (m, raw)
            else:
                assert torch.equal(got, leg()._apply_impl(x, w, s, None, CU, raw)), (m, raw)


# ------------------------------------------------------------- the load-time prep


def layout(t):
    return (tuple(t.shape), tuple(t.stride()), t.dtype, t.storage_offset(),
            t.untyped_storage().nbytes(), t.device.type)


def storage_bytes(t):
    st = t.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=t.device).set_(st).cpu().numpy().tobytes()


def same_tensor(a, b):
    assert layout(a) == layout(b), (layout(a), layout(b))
    assert storage_bytes(a) == storage_bytes(b)


@pytest.mark.parametrize("n,k", [(300, 1024), (256, 2048), (256, 2176), (5120, 6144),
                                 (4096, 4096), (130, 384)])
@pytest.mark.parametrize("kind", ["contig", "slice", "t"])
@pytest.mark.parametrize("scale_dtype", [F32, BF16])
def test_prep_block_identical(n, k, kind, scale_dtype):
    g = torch.Generator(device="cuda").manual_seed(4)
    shape = (k, n) if kind == "t" else (n, k + 64 if kind == "slice" else k)
    base = torch.randint(0, 127, shape, device="cuda", generator=g, dtype=torch.uint8).view(FP8)
    w = base.t() if kind == "t" else (base[:, 16 : 16 + k] if kind == "slice" else base)
    bs = (torch.rand(-(-n // 128), k // 128, device="cuda", generator=g) + 0.5).to(scale_dtype)
    want_w, want_s = legacy_prep_block(w, bs)
    got_w, got_s = OPS.fp8_prep_block(w, bs)
    same_tensor(got_w, want_w)
    same_tensor(got_s, want_s)
    # and the prepared weight is what the kernels expect: same bytes in, same out
    x = acts(4, k)
    assert torch.equal(
        OPS.linear_fp8(x, got_w, got_s, None, CU, True),
        leg()._apply_impl(x, want_w, want_s, None, CU, True))


@pytest.mark.parametrize("n,k", [(256, 256), (512, 256), (256, 512), (300, 1024), (2048, 2048),
                                 (1024, 1024), (5376, 5376)])
@pytest.mark.parametrize("handed", ["t", "plain"])
@pytest.mark.parametrize("scale_shape_kind", ["col", "flat"])
def test_prep_channel_identical(n, k, handed, scale_shape_kind):
    g = torch.Generator(device="cuda").manual_seed(5)
    raw = torch.randint(0, 127, (k, n) if handed == "t" else (n, k), device="cuda",
                        generator=g, dtype=torch.uint8).view(FP8)
    w = raw.t() if handed == "t" else raw
    s = torch.rand((n, 1) if scale_shape_kind == "col" else (n,), device="cuda",
                   generator=g) + 0.5
    want_w, want_s = legacy_prep_channel(w, s, n)
    got_w, got_s = OPS.fp8_prep_channel(w, s, n)
    same_tensor(got_w, want_w)
    same_tensor(got_s, want_s)
    x = acts(3, got_w.size(1))
    assert torch.equal(
        OPS.linear_fp8(x, got_w, got_s, None, CU, True),
        leg()._apply_impl(x, want_w, want_s, None, CU, True))
    # raw=False: the skinny kernel keeps a bf16 activation (post-freeze), so the
    # reference is the kernel linear_fp8 picks rather than the bf16 WMMA tile.
    assert torch.equal(
        OPS.linear_fp8(x, got_w, got_s, None, CU, False),
        raw_false_ref(got_w, x, got_s, None, 3, n, k, False))


# ----------------------------------------------------------------------- Meta


@pytest.mark.parametrize("m", [1, 7, 300, 2050])
@pytest.mark.parametrize("with_bias", [False, True])
def test_meta_kernel_matches_the_real_op(m, with_bias):
    n, k = 640, 2048
    w, s = fp8_weight(n, k), scales(n, k, True)
    x = acts(m, k)
    b = bias_of(n) if with_bias else None
    real = OPS.linear_fp8(x, w, s, b, CU, True)
    fake = OPS.linear_fp8(
        torch.empty_like(x, device="meta"), torch.empty_like(w, device="meta"),
        torch.empty_like(s, device="meta"),
        None if b is None else torch.empty_like(b, device="meta"), CU, True)
    assert (real.shape, real.stride(), real.dtype) == (fake.shape, fake.stride(), fake.dtype)


# --------------------------------------------------------------------- compile


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("block", [True, False])
def test_compile_dynamic_equals_eager(backend, block):
    n, k = 640, 2048
    w, s = fp8_weight(n, k), scales(n, k, block)
    b = bias_of(n)

    def f(x, w, s, b):
        return OPS.linear_fp8(x, w, s, b, CU, True) * 1

    torch._dynamo.reset()
    compiled = torch.compile(f, backend=backend, dynamic=True, fullgraph=True)
    # 7 first: M = 0 and 1 are specialized, and vLLM marks M dynamic from the start;
    # 7 is no other dimension (the block scales are 5 x 16), or duck sizing ties M to it
    assert torch.equal(compiled(acts(7, k), w, s, b), f(acts(7, k), w, s, b))
    with torch._dynamo.config.patch(error_on_recompile=True):
        for m in (2, 6, 9, 33, 300, 770, 1025, 2050):
            x = acts(m, k, seed=m)
            assert torch.equal(compiled(x, w, s, b), f(x, w, s, b)), m
    torch._dynamo.reset()


# ----------------------------------------------------------------- CUDA graphs


@pytest.mark.parametrize("n,k,block", [(5120, 6144, True), (640, 2048, False),
                                        (6656, 19968, True), (2048, 4096, True)])
@pytest.mark.parametrize("m", [1, 4, 8, 16])
@pytest.mark.parametrize("raw", [False, True])
def test_cuda_graph_capture_replay(n, k, block, m, raw):
    w, s = fp8_weight(n, k), scales(n, k, block)
    b = bias_of(n)
    x = torch.zeros(m, k, device="cuda", dtype=BF16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        OPS.linear_fp8(x, w, s, b, CU, raw)  # warm-up (kernel loading, occupancy query)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = OPS.linear_fp8(x, w, s, b, CU, raw)
    for seed in range(3):
        x.copy_(acts(m, k, seed=40 + seed))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, OPS.linear_fp8(x, w, s, b, CU, raw))
        if raw or m > 16:
            assert torch.equal(out, leg()._apply_impl(x, w, s, b, CU, raw))
        else:
            assert torch.equal(out, raw_false_ref(w, x, s, b, m, n, k, block))
