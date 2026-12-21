# SPDX-License-Identifier: GPL-3.0-only
"""Native MXFP8 (e4m3 + e8m0 block-32 scales) W8A16 GEMM / GEMV / dispatch.

The reference is the checkpoint's own arithmetic: the e4m3 value times its
block's 2^(s - 127), computed in fp32. The kernel decodes e4m3 -> bf16 exactly
(a 3-bit mantissa times a power of two), so the only rounding against the
reference is the bf16 activations; the e8m0 NaN (byte 255) scales its whole
block to NaN, and byte 0 keeps the spec's 2^-127 (tiny, not Quark MXFP4's
zero block). e4m3 NaN bytes never occur in a cast (torch saturates instead),
so the random weights here are NaN-free by construction.
"""

import pytest
import strix
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

OPS = torch.ops.strix
U8 = torch.uint8
BF16 = torch.bfloat16
F8 = torch.float8_e4m3fn

# NemoChonk-Nano dense shapes: the 3072 hidden projections at every width,
# plus the 12288-K down projection.
SHAPES = [(256, 3072), (3072, 3072), (4096, 3072), (6144, 3072), (12288, 3072), (3072, 12288)]
MS = [1, 2, 4, 8, 9, 16, 64, 257]


def weights(n, k, seed=0):
    """Quark-style MXFP8: e4m3 [N, K] near unit scale, e8m0 [N, K/32] near 2^0."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.25).to(F8)
    s = torch.randint(118, 135, (n, k // 32), device="cuda", dtype=U8, generator=g)
    return w, s


def block_scale(s):
    """2^(s - 127) per block, expanded to [N, K].

    Built through fp64 so 2^-127 (s == 0) stays exact instead of depending
    on fp32 subnormal handling in exp2.
    """
    return torch.exp2(s.double() - 127.0).float().repeat_interleave(32, dim=1)


def reference(x, w, s):
    """x @ (w * 2^(s - 127)).T in fp32, the checkpoint's arithmetic."""
    return x.float() @ (w.float() * block_scale(s)).t()


def close_to_reference(out, ref, atol=1e-2):
    amax = ref.abs().amax().clamp_min(torch.finfo(torch.float32).tiny)
    torch.testing.assert_close(out.float() / amax, ref / amax, rtol=0, atol=atol)


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", MS)
def test_matches_reference(n, k, m):
    torch.manual_seed(0)
    x = torch.randn(m, k, dtype=BF16, device="cuda")
    w, s = weights(n, k, seed=64 + n + k)
    ref = reference(x, w, s)
    # M <= 8: the decode GEMV; every M: the WMMA tile and the dispatcher.
    if m <= 8:
        close_to_reference(OPS.mxfp8_gemv(x, w, s), ref)
    close_to_reference(OPS.mxfp8_wmma_gemm(x, w, s, None), ref)
    close_to_reference(OPS.linear_mxfp8(x, w, s, None), ref)


@pytest.mark.parametrize("s_val", [115, 127, 138])
def test_edge_scales(s_val):
    # UE8M0 bounds of a real checkpoint: 2^-12, 2^0 and 2^11 blocks.
    torch.manual_seed(0)
    n, k, m = 256, 1024, 5
    w, _ = weights(n, k)
    s = torch.full((n, k // 32), s_val, dtype=U8, device="cuda")
    x = torch.randn(m, k, dtype=BF16, device="cuda")
    ref = reference(x, w, s)
    close_to_reference(OPS.mxfp8_gemv(x, w, s), ref)
    close_to_reference(OPS.mxfp8_wmma_gemm(x, w, s, None), ref)
    close_to_reference(OPS.linear_mxfp8(x, w, s, None), ref)


def test_zero_scale_is_tiny():
    # The OCP e8m0 byte 0 is 2^-127 (below FLT_MIN, so gfx1151 FMA flushes
    # unit weights scaled by byte 0 to zero / tiny values without wrapping or
    # producing NaN).
    torch.manual_seed(0)
    n, k, m = 64, 1024, 2
    w, s_real = weights(n, k)
    s = torch.zeros((n, k // 32), dtype=U8, device="cuda")
    x = torch.randn(m, k, dtype=BF16, device="cuda")
    ref = reference(x, w, s)
    assert (ref.abs() < 1e-30).all()
    for out in (OPS.mxfp8_gemv(x, w, s), OPS.mxfp8_wmma_gemm(x, w, s, None)):
        assert not torch.isnan(out).any()
        assert (out.float().abs() < 1e-30).all()
    # Mixed with real blocks: byte-0 columns contribute nothing anomalous.
    s_real[:, 0] = 0
    ref_mix = reference(x, w, s_real)
    close_to_reference(OPS.mxfp8_gemv(x, w, s_real), ref_mix)
    close_to_reference(OPS.mxfp8_wmma_gemm(x, w, s_real, None), ref_mix)


def test_nan_scale_is_nan():
    # Byte 255 is the e8m0 NaN: its whole 32-value block scales to NaN.
    torch.manual_seed(0)
    n, k, m = 64, 1024, 2
    w, s = weights(n, k)
    s[:, 0] = 255
    x = torch.randn(m, k, dtype=BF16, device="cuda")
    for out in (OPS.mxfp8_gemv(x, w, s), OPS.mxfp8_wmma_gemm(x, w, s, None)):
        assert torch.isnan(out.float()).all()
    assert torch.isnan(OPS.mxfp8_dequant(w, s)[:, :32].float()).all()


def test_dequant_byte_exact():
    # The whole-matrix decode the dispatcher feeds at::linear: the same
    # values as the fp32 reference rounded to bf16, exactly (the e4m3 value
    # times a power of two is representable), NaN blocks included.
    torch.manual_seed(0)
    w, s = weights(256, 1024)
    s[1, :2] = 255  # the e8m0 NaN
    out = OPS.mxfp8_dequant(w, s)
    assert out.dtype == BF16 and out.shape == w.shape
    assert torch.isnan(out[1, :64]).all()
    assert torch.isnan(out).sum() == 64
    ref = w.float() * block_scale(s)
    ref[1, :64] = float("nan")
    torch.testing.assert_close(out.float(), ref.to(BF16).float(), rtol=0, atol=0, equal_nan=True)


def test_dequant_all_bytes():
    # Every finite e4m3fn code, once per row, against the float reference.
    codes = torch.arange(256, device="cuda", dtype=U8)
    codes = codes[(codes & 0x7F) != 0x7F]  # no NaN
    k = 256
    w = torch.nn.functional.pad(codes, (0, k - codes.numel())).view(F8).reshape(1, -1).repeat(64, 1)
    s = torch.full((64, k // 32), 127, dtype=U8, device="cuda")
    out = OPS.mxfp8_dequant(w.contiguous(), s)
    torch.testing.assert_close(out.float(), w.float(), rtol=0, atol=0)


@pytest.mark.parametrize("bias_dim", [1, 2])
@pytest.mark.parametrize("m", [2, 33])
def test_linear_bias(m, bias_dim):
    # A bias at M <= 8 routes to the WMMA tile (which fuses it); at larger M
    # it always did. bias_dim 2 is a [M, N] bias.
    torch.manual_seed(0)
    n, k = 512, 1024
    x = torch.randn(m, k, dtype=BF16, device="cuda")
    w, s = weights(n, k)
    bias = torch.randn(n if bias_dim == 1 else m * n, device="cuda").to(BF16)
    if bias_dim == 2:
        bias = bias.reshape(m, n)
    out = OPS.linear_mxfp8(x, w, s, bias)
    ref = reference(x, w, s) + bias.float()
    close_to_reference(out, ref)
    assert OPS.linear_mxfp8_choose(x, w, s, bias)[0] == "mxfp8_wmma_gemm"


def test_choose_routes():
    torch.manual_seed(0)
    n, k = 256, 1024
    w, s = weights(n, k)
    bias = torch.randn(n, device="cuda").to(BF16)
    x2 = torch.randn(2, k, dtype=BF16, device="cuda")
    assert OPS.linear_mxfp8_choose(x2, w, s, None) == ("mxfp8_gemv", 0)
    assert OPS.linear_mxfp8_choose(x2, w, s, bias) == ("mxfp8_wmma_gemm", 0)
    assert OPS.linear_mxfp8_choose(torch.randn(9, k, dtype=BF16, device="cuda"), w, s, None) == (
        "mxfp8_wmma_gemm",
        0,
    )
    # K % 32 == 0 but not % 128: only the decode + hipBLASLt path fits M > 8.
    k96, m16 = 96, 16
    w96, s96 = weights(n, k96, seed=7)
    x16 = torch.randn(m16, k96, dtype=BF16, device="cuda")
    assert OPS.linear_mxfp8_choose(x16, w96, s96, None) == ("mxfp8_dequant", 0)
    # A pitched activation row (16-byte misaligned, still column contiguous)
    # is one the WMMA tile takes via x.contiguous(); a stride-2 layout no
    # fused kernel reads falls back to decode + at::linear.
    buf = torch.randn(2, k + 1, dtype=BF16, device="cuda")
    assert OPS.linear_mxfp8_choose(buf[:, :k], w, s, None) == ("mxfp8_wmma_gemm", 0)
    wide = torch.randn(2, 2 * k, dtype=BF16, device="cuda")
    assert OPS.linear_mxfp8_choose(wide[:, ::2], w, s, None) == ("mxfp8_dequant", 0)


def test_unaligned_k_dequant_path():
    # K = 96: K % 32 == 0 without being % 128, so linear_mxfp8 decodes the
    # weight once and runs at::linear on the bf16 matrix.
    torch.manual_seed(0)
    n, k, m = 128, 96, 16
    x = torch.randn(m, k, dtype=BF16, device="cuda")
    w, s = weights(n, k, seed=3)
    out = OPS.linear_mxfp8(x, w, s, None)
    assert out.shape == (m, n) and out.dtype == BF16
    close_to_reference(out, reference(x, w, s))


def test_linear_matches_direct_kernels():
    # The dispatcher picks exactly the kernels the parity tests exercised.
    torch.manual_seed(0)
    n, k = 256, 1024
    w, s = weights(n, k)
    x2 = torch.randn(2, k, dtype=BF16, device="cuda")
    assert torch.equal(OPS.linear_mxfp8(x2, w, s, None), OPS.mxfp8_gemv(x2, w, s))
    x33 = torch.randn(33, k, dtype=BF16, device="cuda")
    assert torch.equal(OPS.linear_mxfp8(x33, w, s, None), OPS.mxfp8_wmma_gemm(x33, w, s, None))
    # The GEMV and the tile differ only in fp32 summation order.
    a, b = OPS.mxfp8_gemv(x2, w, s).float(), OPS.mxfp8_wmma_gemm(x2, w, s, None).float()
    amax = a.abs().amax().clamp_min(torch.finfo(torch.float32).tiny)
    torch.testing.assert_close(a / amax, b / amax, rtol=0, atol=2**-7)


def test_rejects_unbuilt_shapes():
    torch.manual_seed(0)
    w, s = weights(64, 1024)
    x9 = torch.randn(9, 1024, dtype=BF16, device="cuda")
    with pytest.raises(RuntimeError, match="mxfp8_gemv is for M <= 8"):
        OPS.mxfp8_gemv(x9, w, s)
    w96, s96 = weights(64, 96)
    x4 = torch.randn(4, 96, dtype=BF16, device="cuda")
    with pytest.raises(RuntimeError, match="K must be a multiple of 128"):
        OPS.mxfp8_wmma_gemm(x4, w96, s96, None)
    x4_full = torch.randn(4, 1024, dtype=BF16, device="cuda")
    with pytest.raises(RuntimeError, match="scale must be uint8"):
        OPS.mxfp8_wmma_gemm(x4_full, w, torch.zeros(64, 32, device="cuda"), None)


# --------------------------------------------------------------- CUDA graphs


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("m", [1, 2, 9, 64])
def test_cuda_graph_replay_equals_eager(m, bias):
    # GEMV (M <= 2 without bias), WMMA tile and the fused bias epilogue all
    # capture and replay: static input buffer, equals eager bit for bit.
    n, k = 256, 3072
    w, s = weights(n, k)
    b = torch.randn(n, device="cuda").to(BF16) if bias else None
    x = torch.randn(m, k, dtype=BF16, device="cuda")  # the static input buffer
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):  # warm up the kernels outside the capture
            OPS.linear_mxfp8(x, w, s, b)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = OPS.linear_mxfp8(x, w, s, b)
    for seed in (2, 3):
        x.copy_(torch.randn(m, k, dtype=BF16, device="cuda"))
        graph.replay()
        torch.cuda.synchronize()
        want = OPS.linear_mxfp8(x, w, s, b)
        torch.cuda.synchronize()
        assert torch.equal(out, want), (m, bias, seed)


def test_cuda_graph_dequant_path():
    # The K % 32-but-not-128 fallback (dequant + at::linear) captures too.
    torch.manual_seed(0)
    n, k, m = 128, 96, 16
    w, s = weights(n, k, seed=5)
    x = torch.randn(m, k, dtype=BF16, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            OPS.linear_mxfp8(x, w, s, None)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = OPS.linear_mxfp8(x, w, s, None)
    x.copy_(torch.randn(m, k, dtype=BF16, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, OPS.linear_mxfp8(x, w, s, None))


# ------------------------------------------------------------ Meta / fake


def test_fake_tensor_meta():
    # The C++ Meta kernels: shapes and dtypes without touching the GPU.
    with FakeTensorMode():
        x4 = torch.randn(4, 3072, dtype=BF16, device="cuda")
        x16 = torch.randn(16, 3072, dtype=BF16, device="cuda")
        w = torch.empty(256, 3072, dtype=F8, device="cuda")
        s = torch.empty(256, 96, dtype=U8, device="cuda")
        out = OPS.linear_mxfp8(x4, w, s, None)
        assert isinstance(out, FakeTensor)
        assert out.shape == (4, 256) and out.dtype == BF16 and out.is_contiguous()
        assert OPS.linear_mxfp8_choose(x4, w, s, None) == ("mxfp8_gemv", 0)
        assert OPS.linear_mxfp8_choose(x16, w, s, None) == ("mxfp8_wmma_gemm", 0)
        gemm = OPS.mxfp8_wmma_gemm(x16, w, s, None)
        assert gemm.shape == (16, 256) and gemm.dtype == BF16
        cfg = OPS.mxfp8_wmma_gemm_cfg(x16, w, s, None, 0)
        assert cfg.shape == (16, 256) and cfg.dtype == BF16
        gemv = OPS.mxfp8_gemv(x4, w, s)
        assert gemv.shape == (4, 256) and gemv.dtype == BF16
        deq = OPS.mxfp8_dequant(w, s)
        assert deq.shape == (256, 3072) and deq.dtype == BF16
        for t in (out, gemm, cfg, gemv, deq):
            assert isinstance(t, FakeTensor)


@pytest.mark.parametrize(
    ("n", "k"),
    [(3072, 768), (3072, 1536), (768, 3072), (4096, 3072)],
)
@pytest.mark.parametrize("m", [1, 3, 4, 8, 12, 16])
def test_mxfp8_subwarp_and_m16_parity(n, k, m):
    torch.manual_seed(11 + n + k + m)
    x = torch.randn(m, k, dtype=BF16, device="cuda")
    w, s = weights(n, k, seed=13)
    ref = reference(x, w, s)
    if m <= 8:
        close_to_reference(OPS.mxfp8_gemv(x, w, s), ref)
    close_to_reference(OPS.mxfp8_wmma_gemm(x, w, s, None), ref)
    close_to_reference(OPS.linear_mxfp8(x, w, s, None), ref)


def test_mxfp8_choose_routes_m8_to_gemv_and_m9_to_wmma():
    w_wide, s_wide = weights(4096, 3072, seed=21)
    w_mid, s_mid = weights(3072, 1536, seed=22)
    w_up, s_up = weights(3072, 768, seed=23)
    w_dn, s_dn = weights(768, 3072, seed=24)
    assert OPS.linear_mxfp8_choose(torch.empty(1, 3072, dtype=BF16, device="cuda"), w_wide, s_wide, None)[0] == "mxfp8_gemv"
    assert OPS.linear_mxfp8_choose(torch.empty(8, 3072, dtype=BF16, device="cuda"), w_wide, s_wide, None)[0] == "mxfp8_gemv"
    assert OPS.linear_mxfp8_choose(torch.empty(9, 3072, dtype=BF16, device="cuda"), w_wide, s_wide, None)[0] == "mxfp8_wmma_gemm"
    assert OPS.linear_mxfp8_choose(torch.empty(1, 1536, dtype=BF16, device="cuda"), w_mid, s_mid, None)[0] == "mxfp8_gemv"
    assert OPS.linear_mxfp8_choose(torch.empty(3, 1536, dtype=BF16, device="cuda"), w_mid, s_mid, None)[0] == "mxfp8_gemv"
    assert OPS.linear_mxfp8_choose(torch.empty(3, 768, dtype=BF16, device="cuda"), w_up, s_up, None)[0] == "mxfp8_gemv"
    assert OPS.linear_mxfp8_choose(torch.empty(8, 768, dtype=BF16, device="cuda"), w_up, s_up, None)[0] == "mxfp8_gemv"
    assert OPS.linear_mxfp8_choose(torch.empty(8, 3072, dtype=BF16, device="cuda"), w_dn, s_dn, None)[0] == "mxfp8_gemv"


def test_mxfp8_subwarp_cudagraph_replay():
    for (n, k) in ((3072, 768), (3072, 1536)):
        x = torch.randn(3, k, dtype=BF16, device="cuda")
        w, s = weights(n, k, seed=29)
        _ = OPS.mxfp8_gemv(x, w, s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = OPS.mxfp8_gemv(x, w, s)
        x.mul_(0.5)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, OPS.mxfp8_gemv(x, w, s))


@pytest.mark.parametrize(
    ("n", "k", "m_wmma", "m_deq"),
    [
        (3072, 1536, 128, 256),
        (4096, 3072, 1024, 2048),
        (3072, 4096, 2048, 4096),
    ],
)
def test_mxfp8_use_dequant_thresholds_and_parity(n, k, m_wmma, m_deq):
    torch.manual_seed(41 + n + k)
    w, s = weights(n, k, seed=41)
    xw = torch.randn(m_wmma, k, dtype=BF16, device="cuda")
    xd = torch.randn(m_deq, k, dtype=BF16, device="cuda")
    assert OPS.linear_mxfp8_choose(xw, w, s, None)[0] == "mxfp8_wmma_gemm"
    assert OPS.linear_mxfp8_choose(xd, w, s, None)[0] == "mxfp8_dequant"
    # Verify numerical parity on a slice of the dequant path vs fused WMMA.
    out_d = OPS.linear_mxfp8(xd, w, s, None)
    out_w = OPS.mxfp8_wmma_gemm(xd, w, s, None)
    amax = out_w.float().abs().amax().clamp_min(torch.finfo(torch.float32).tiny)
    torch.testing.assert_close(out_d.float() / amax, out_w.float() / amax, rtol=0, atol=2**-7)
