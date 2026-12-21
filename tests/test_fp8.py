# SPDX-License-Identifier: GPL-3.0-only
import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")


def make(n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n, k, device="cuda", generator=g)
    w_q = (w * 40).clamp(-448, 448).to(torch.float8_e4m3fn)
    bs = torch.rand((n + 127) // 128, k // 128, device="cuda", generator=g) * 0.02 + 0.005
    return w_q, bs


def ref_weight(w_q, bs):
    n, k = w_q.shape
    s = bs.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)
    return w_q.float() * s


# 27B shapes: qkvz 16384x5120, down 5120x17408, small.
SHAPES = [(16384, 5120), (5120, 17408), (256, 1024), (6144, 5120)]


@pytest.mark.parametrize("n,k", SHAPES)
def test_dequant_exact(n, k):
    w_q, bs = make(n, k)
    out = torch.ops.strix.fp8_dequant(w_q, bs)
    ref = ref_weight(w_q, bs).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_dequant_padded_rows():
    w_q, bs = make(512, 1024)
    buf = torch.empty(512, 1024 + 128, dtype=torch.float8_e4m3fn, device="cuda")
    buf[:, :1024] = w_q
    out = torch.ops.strix.fp8_dequant(buf[:, :1024], bs)
    torch.testing.assert_close(out, ref_weight(w_q, bs).to(torch.bfloat16), rtol=0, atol=0)


def test_fp8_decode_all_bytes():
    # Every finite e4m3fn code, once per row, against the float reference.
    codes = torch.arange(256, device="cuda", dtype=torch.uint8)
    codes = codes[(codes & 0x7F) != 0x7F]  # no NaN
    w_q = codes.view(torch.float8_e4m3fn).reshape(1, -1).repeat(128, 1)
    k = 128 * ((w_q.size(1) + 127) // 128)
    w_q = torch.nn.functional.pad(w_q.view(torch.uint8), (0, k - w_q.size(1))).view(
        torch.float8_e4m3fn
    )
    bs = torch.ones(1, k // 128, device="cuda")
    out = torch.ops.strix.fp8_dequant(w_q.contiguous(), bs)
    torch.testing.assert_close(out.float(), w_q.float(), rtol=0, atol=0)


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", [1, 2, 3, 5])
def test_skinny_matches_reference(n, k, m):
    w_q, bs = make(n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    s = bs.repeat_interleave(128, 0)[:n].contiguous()
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    out = torch.ops.strix.fp8_skinny_gemm(w_q, x, s, bias, 40)
    ref = x.float() @ ref_weight(w_q, bs).t() + bias.float()
    scale = ref.abs().amax()
    torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=8e-3)


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", [6, 16, 17, 33, 64, 129, 300])
def test_wmma_matches_reference(n, k, m):
    w_q, bs = make(n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    out = torch.ops.strix.fp8_wmma_gemm(w_q, x, bs)
    ref = x.float() @ ref_weight(w_q, bs).t()
    scale = ref.abs().amax()
    torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=8e-3)


@pytest.mark.parametrize("cfg", range(10))
def test_wmma_every_cfg(cfg):
    w_q, bs = make(5120, 5120 + 1024)
    x = torch.randn(70, 5120 + 1024, device="cuda", dtype=torch.bfloat16)
    out = torch.ops.strix.fp8_wmma_gemm_cfg(w_q, x, bs, cfg)
    ref = x.float() @ ref_weight(w_q, bs).t()
    scale = ref.abs().amax()
    torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=8e-3)


def test_wmma_padded_rows():
    w_q, bs = make(512, 1024)
    buf = torch.empty(512, 1024 + 128, dtype=torch.float8_e4m3fn, device="cuda")
    buf[:, :1024] = w_q
    x = torch.randn(40, 1024, device="cuda", dtype=torch.bfloat16)
    out = torch.ops.strix.fp8_wmma_gemm(buf[:, :1024], x, bs)
    ref = x.float() @ ref_weight(w_q, bs).t()
    scale = ref.abs().amax()
    torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=8e-3)


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", [6, 16, 17, 33, 64, 129, 300])
def test_wmma_raw_matches_reference(n, k, m):
    w_q, bs = make(n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    out = torch.ops.strix.fp8_wmma_gemm_raw(w_q, x, bs)
    assert out.dtype == torch.bfloat16
    ref = x.float() @ ref_weight(w_q, bs).t()
    scale = ref.abs().amax()
    # exact weights and fp32 products: only the bf16 output rounding is left
    torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=4e-3)


@pytest.mark.parametrize("cfg", range(10))
def test_wmma_raw_every_cfg(cfg):
    w_q, bs = make(5120, 5120 + 1024)
    x = torch.randn(70, 5120 + 1024, device="cuda", dtype=torch.float16)
    out = torch.ops.strix.fp8_wmma_gemm_raw_cfg(w_q, x, bs, cfg)
    ref = x.float() @ ref_weight(w_q, bs).t()
    scale = ref.abs().amax()
    torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=4e-3)


def test_wmma_raw_ragged_n_and_padded_rows():
    # N not a multiple of 128 (the last scale block is partial) and padded rows.
    n, k = 300, 1024
    w_q, bs = make(n, k)
    buf = torch.empty(n, k + 128, dtype=torch.float8_e4m3fn, device="cuda")
    buf[:, :k] = w_q
    x = torch.randn(40, k, device="cuda", dtype=torch.float16)
    out = torch.ops.strix.fp8_wmma_gemm_raw(buf[:, :k], x, bs)
    ref = x.float() @ ref_weight(w_q, bs).t()
    scale = ref.abs().amax()
    torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=4e-3)


# Per-output-channel scales (compressed-tensors "channel" checkpoints: Sage-A1.5,
# MiniCPM-V-4.7, gemma-4). gemma's K = 2112 / 704 are multiples of 64, not 128.
CH_SHAPES = [(4096, 2048), (2048, 4096), (2816, 2112), (4224, 2816), (300, 704)]


def make_ch(n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n, k, device="cuda", generator=g)
    w_q = (w * 40).clamp(-448, 448).to(torch.float8_e4m3fn)
    s = torch.rand(n, device="cuda", generator=g) * 0.02 + 0.005
    return w_q, s


@pytest.mark.parametrize("n,k", CH_SHAPES)
def test_channel_dequant_exact(n, k):
    w_q, s = make_ch(n, k)
    out = torch.ops.strix.fp8_dequant(w_q, s)
    torch.testing.assert_close(out, (w_q.float() * s[:, None]).to(torch.bfloat16), rtol=0, atol=0)


@pytest.mark.parametrize("n,k", CH_SHAPES)
@pytest.mark.parametrize("m", [1, 2, 5])
def test_channel_skinny(n, k, m):
    w_q, s = make_ch(n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    out = torch.ops.strix.fp8_skinny_gemm(w_q, x, s, None, 40)
    ref = x.float() @ (w_q.float() * s[:, None]).t()
    scale = ref.abs().amax()
    torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=8e-3)


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("n,k", CH_SHAPES)
@pytest.mark.parametrize("m", [6, 17, 64, 129, 300])
def test_channel_wmma(n, k, m, raw):
    w_q, s = make_ch(n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16 if raw else torch.bfloat16)
    op = torch.ops.strix.fp8_wmma_gemm_raw if raw else torch.ops.strix.fp8_wmma_gemm
    out = op(w_q, x, s)
    ref = x.float() @ (w_q.float() * s[:, None]).t()
    scale = ref.abs().amax()
    torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=8e-3)


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("cfg", range(10))
def test_channel_every_cfg(cfg, raw):
    for k in (2112, 2816):  # BK 64 and 128 tiles
        w_q, s = make_ch(1408, k)
        x = torch.randn(70, k, device="cuda", dtype=torch.float16 if raw else torch.bfloat16)
        op = torch.ops.strix.fp8_wmma_gemm_raw_cfg if raw else torch.ops.strix.fp8_wmma_gemm_cfg
        out = op(w_q, x, s, cfg)
        ref = x.float() @ (w_q.float() * s[:, None]).t()
        scale = ref.abs().amax()
        torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=8e-3)


def _channel_kernel():
    """strix_vllm's StrixFp8ChannelMMKernel, registered once."""
    pytest.importorskip("vllm")
    import vllm.model_executor.kernels.linear as linear_kernels
    from vllm.platforms import PlatformEnum

    from strix_vllm import fp8 as strix_fp8

    kernels = linear_kernels._POSSIBLE_FP8_KERNELS[PlatformEnum.ROCM]
    found = [c for c in kernels if c.__name__ == "StrixFp8ChannelMMKernel"]
    if not found:
        strix_fp8.register()
        found = [c for c in kernels if c.__name__ == "StrixFp8ChannelMMKernel"]
    return found[0]


# vLLM hands per-channel weights over as a transposed (K, N) view. A square
# weight has the same sizes either way: it was once used transposed (an online
# FP8 draft's 2048 x 2048 o_proj then proposed garbage). The layer's own output
# is checked, against a copy of the weight: vLLM's replace_parameter copies in
# place when the shapes match, so the handed-over storage itself is rewritten.
@pytest.mark.parametrize("n,k", [(256, 256), (512, 256), (256, 512)])
@pytest.mark.parametrize("m", [1, 8])
def test_channel_layer_square_and_not(n, k, m):
    from types import SimpleNamespace

    cls = _channel_kernel()
    kernel = cls.__new__(cls)
    kernel.config = SimpleNamespace(weight_shape=(n, k))
    kernel.layer_param_names = ("weight", "weight_scale", "input_scale", "input_scale_ub")
    w_q, _ = make(n, k)
    scale = torch.rand(n, 1, device="cuda") + 0.5
    ref_w = w_q.float() * scale
    layer = torch.nn.Module()
    # (N, K) storage handed over as its (K, N) view, as process_fp8_weight_channel_strategy does.
    layer.weight = torch.nn.Parameter(w_q.clone().t(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale.clone(), requires_grad=False)
    kernel.process_weights_after_loading(layer)
    x = torch.randn(m, k, device="cuda").bfloat16()
    out = kernel.apply_weights(layer, x)
    ref = x.float() @ ref_w.t()
    torch.testing.assert_close(out.float(), ref, atol=0.05 * ref.abs().max().item(), rtol=0.02)


# ---- fp8_skinny_gemm tiles (cfg -1 auto, 1..12 fixed) against each other and
# the dequantized reference. Every tile runs the same arithmetic (lane -> k
# mapping, dot2 order, scale fold, DPP reduction), so they must give the same
# bits, on the block table and on row-expanded scales alike.
# Shapes: Muse-Glimmer-30B down_proj (6656x19968: K not a multiple of the
# 512-k pass, two LDS chunks at 1 row), the 27B up_proj, an odd N with a
# partial last scale block and padded rows, and a tiny one.
SKINNY_CFGS = [-1] + list(range(1, 13))
SKINNY_SHAPES = [(6656, 19968), (17408, 5120), (300, 2048), (40, 1152)]


def _padded(w_q):
    n, k = w_q.shape
    pad = 128 if k % 1024 == 0 else 0
    buf = torch.empty(n, k + pad, dtype=torch.float8_e4m3fn, device="cuda")
    buf[:, :k] = w_q
    return buf[:, :k]


@pytest.mark.parametrize("n,k", SKINNY_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_skinny_tiles_bitwise(n, k, dtype):
    w_q, bs = make(n, k)
    w_q = _padded(w_q)
    rs = bs.repeat_interleave(128, 0)[:n].contiguous()
    bias = torch.randn(n, device="cuda", dtype=dtype)
    for m in range(1, 17):
        x = torch.randn(m, k, device="cuda", dtype=dtype)
        ref = torch.ops.strix.fp8_skinny_gemm(w_q, x, bs, bias, 40, -1)
        for cfg in SKINNY_CFGS:
            for scales in (bs, rs):  # block table and row-expanded
                out = torch.ops.strix.fp8_skinny_gemm(w_q, x, scales, bias, 40, cfg)
                assert torch.equal(out, ref), (m, cfg, scales.shape)


@pytest.mark.parametrize("n,k", SKINNY_SHAPES)
@pytest.mark.parametrize("m", range(1, 17))
def test_skinny_tiles_match_reference(n, k, m):
    w_q, bs = make(n, k)
    w_q = _padded(w_q)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    ref = x.float() @ ref_weight(w_q, bs).t() + bias.float()
    scale = ref.abs().amax()
    outs = {cfg: torch.ops.strix.fp8_skinny_gemm(w_q, x, bs, bias, 40, cfg) for cfg in SKINNY_CFGS}
    for cfg, out in outs.items():
        torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=8e-3)
        # Same arithmetic in every tile: identical bits at every row count.
        assert torch.equal(out, outs[-1]), cfg


@pytest.mark.parametrize("n,k", CH_SHAPES)
@pytest.mark.parametrize("m", [1, 3, 8, 9, 16])
def test_skinny_tiles_channel(n, k, m):
    w_q, s = make_ch(n, k)
    w_q = _padded(w_q)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    ref = x.float() @ (w_q.float() * s[:, None]).t()
    scale = ref.abs().amax()
    auto = torch.ops.strix.fp8_skinny_gemm(w_q, x, s, None, 40, -1)
    for cfg in SKINNY_CFGS:
        out = torch.ops.strix.fp8_skinny_gemm(w_q, x, s, None, 40, cfg)
        torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=8e-3)
        assert torch.equal(out, auto), cfg


# bf16 activations past the fp16 range: the weights decode to bf16 and the dots
# run in bf16 (v_dot2_f32_bf16), so an activation of 1e5 — Inf once it went
# through fp16 — stays exact. Finite, and the fp32 reference still matches.
@pytest.mark.parametrize("n,k", [(640, 2048), (5120, 17408)])
@pytest.mark.parametrize("m", [1, 5, 8, 16])
def test_skinny_bf16_past_fp16_range(n, k, m):
    w_q, bs = make(n, k)
    w_q = _padded(w_q)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16).mul_(100000.0)
    assert x.abs().amax().item() > 65504.0  # past the fp16 max
    ref = x.float() @ ref_weight(w_q, bs).t()
    assert torch.isfinite(ref).all()
    scale = ref.abs().amax()
    for cfg in (-1, 1, 3):
        out = torch.ops.strix.fp8_skinny_gemm(w_q, x, bs, None, 40, cfg)
        assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
        torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=8e-3)


# The plugin's own path with raw=False (STRIX_DISABLE=fp8_raw / FP16_ACT_UNSAFE):
# fp8_skinny_gemm keeps a bf16 activation, so the decode-sized rows still run it
# and a 1e5 magnitude stays finite.
@pytest.mark.parametrize("m", [1, 3, 5])
def test_apply_raw_false_bf16_past_fp16_range(m):
    from strix_vllm import fp8 as strix_fp8

    n, k = 640, 2048
    w_q, bs = make(n, k)
    w_q = _padded(w_q)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16).mul_(100000.0)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    assert torch.ops.strix.linear_fp8_choose(m, n, k, True, False)[0] == "fp8_skinny_gemm"
    out = strix_fp8._apply_impl(x, w_q, bs, bias, 40, False)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    ref = x.float() @ ref_weight(w_q, bs).t() + bias.float()
    scale = ref.abs().amax()
    torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=8e-3)


def test_skinny_rejects_more_than_16_rows():
    w_q, bs = make(256, 1024)
    x = torch.randn(17, 1024, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="1..16 rows"):
        torch.ops.strix.fp8_skinny_gemm(w_q, x, bs, None, 40, -1)


# Served decode runs under CUDA graphs: the auto tile is chosen at capture
# (a host-side occupancy query) and replays on new inputs.
@pytest.mark.parametrize("n,k", [(6656, 19968), (17408, 5120)])
@pytest.mark.parametrize("m", [1, 8, 16])
def test_skinny_cuda_graph(n, k, m):
    w_q, bs = make(n, k)
    w_q = _padded(w_q)
    x = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.ops.strix.fp8_skinny_gemm(w_q, x, bs, None, 40, -1)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = torch.ops.strix.fp8_skinny_gemm(w_q, x, bs, None, 40, -1)
    for seed in range(3):
        torch.manual_seed(20 + seed)
        x.copy_(torch.randn(m, k, device="cuda", dtype=torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, torch.ops.strix.fp8_skinny_gemm(w_q, x, bs, None, 40, -1))


# The plugin's dispatcher across the skinny row limit: up to
# skinny_max_rows(raw) the skinny op on the block table, then the WMMA tiles.
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("m", [1, 5, 6, 8, 9, 16, 17])
def test_fp8_apply_dispatch(m, raw):
    from strix_vllm import fp8 as strix_fp8

    n, k = 640, 2048
    w_q, bs = make(n, k)
    w_q = _padded(w_q)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    out = strix_fp8._apply_impl(x, w_q, bs, bias, 40, raw)
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    ref = x.float() @ ref_weight(w_q, bs).t() + bias.float()
    scale = ref.abs().amax()
    torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=8e-3)


# The measured per-shape table: skinny with the table's tile while it beats
# WMMA, then the WMMA tile; empty entries go to WMMA from one row; unknown
# shapes keep the skinny kernel to 5 rows. `raw` (STRIX_DISABLE=fp8_raw /
# FP16_ACT_UNSAFE) closes the gate in skinny_cfg itself; linear_fp8 opens it for
# a bf16 activation, which the kernel stages and dots as bf16.
def test_skinny_table_rule():
    import legacy
    from strix_vllm import fp8 as strix_fp8

    t = legacy.load("fp8").SKINNY_TABLE[(6656, 19968, True)]  # the table is C++ now
    for m in range(1, 17):
        want = t[m - 1] if m <= len(t) else None
        assert strix_fp8.skinny_cfg(m, 6656, 19968, True, True) == want
    assert strix_fp8.skinny_cfg(6, 6656, 19968, True, False) is None  # raw gate closed
    assert strix_fp8.skinny_cfg(1, 2048, 4096, True, True) is None
    assert strix_fp8.skinny_cfg(5, 640, 2048, True, True) == -1
    assert strix_fp8.skinny_cfg(6, 640, 2048, True, True) is None


@pytest.mark.parametrize("m", range(1, 17))
def test_fp8_apply_table_shape(m):
    from strix_vllm import fp8 as strix_fp8

    n, k = 5120, 6144  # Qwen3.8-27B out_proj: skinny to 6 rows, then WMMA
    w_q, bs = make(n, k)
    w_q = _padded(w_q)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    out = strix_fp8._apply_impl(x, w_q, bs, None, 40, True)
    ref = x.float() @ ref_weight(w_q, bs).t()
    scale = ref.abs().amax()
    torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=8e-3)
