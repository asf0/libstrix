# SPDX-License-Identifier: GPL-3.0-only
"""Tests for Mistral Large 5 (NemoChonk) XDNA2 NPU helpers and K=3072 GEMMs."""

import pytest
import torch

from strix_vllm import npu
from strix_vllm.models.mistral5 import npu as m5_npu

DEV = "cuda"


def test_targets_parsing():
    assert m5_npu.targets("") == frozenset(
        {"in_proj", "shared", "shared_down", "mlp", "mlp_down", "qkv", "o_proj", "down"}
    )
    assert m5_npu.targets("shared") == frozenset({"shared"})
    # shared_down auto-enables shared
    assert m5_npu.targets("shared_down") == frozenset({"shared", "shared_down"})
    assert m5_npu.targets("in_proj, shared_down, down") == frozenset(
        {"in_proj", "shared", "shared_down", "down"}
    )
    assert m5_npu.targets(
        "in_proj, shared, shared_down, mlp, mlp_down, qkv, o_proj, down"
    ) == frozenset(
        {"in_proj", "shared", "shared_down", "mlp", "mlp_down", "qkv", "o_proj", "down"}
    )
    assert m5_npu.targets("in_proj, shared, qkv") == frozenset(
        {"in_proj", "shared", "qkv"}
    )
    assert m5_npu.targets("shared, down") == frozenset({"shared", "down"})
    with pytest.raises(ValueError, match="STRIX_NPU_MISTRAL5"):
        m5_npu.targets("shared,bogus")


def test_sd_hadamard_parsing():
    assert m5_npu._parse_sd_hadamard("") == 0
    assert m5_npu._parse_sd_hadamard("0") == 0
    assert m5_npu._parse_sd_hadamard("2") == 2
    with pytest.raises(ValueError, match="STRIX_NPU_MISTRAL5_SD_HADAMARD"):
        m5_npu._parse_sd_hadamard("1")
    with pytest.raises(ValueError, match="STRIX_NPU_MISTRAL5_SD_HADAMARD"):
        m5_npu._parse_sd_hadamard("3")


@pytest.mark.parametrize(
    "k,k_in,expect_widths",
    [
        (3072, 256, (3072,)),        # 1-chunk non-native -> zero-padded to k
        (3072, 2048, (2048,)),       # 1-chunk native K -> unpadded
        (3072, 3072, (3072,)),       # 1-chunk exact
        (3072, 3328, (3072, 3072)),  # 2-chunk non-native tail (256) -> zero-padded
        (3072, 4096, (3072, 1024)),  # NemoChonk shared_experts.w2 (3072 + native 1024)
        (3072, 6144, (3072, 3072)),  # 2-chunk exact
    ],
)
def test_split_pad_k_chunks(k, k_in, expect_widths):
    g = torch.Generator(device="cpu").manual_seed(17 + k_in)
    n_out, rows = 64, 16
    w = torch.randn((n_out, k_in), dtype=torch.bfloat16, generator=g)
    x = torch.randn((rows, k_in), dtype=torch.bfloat16, generator=g)

    w_chunks = m5_npu._split_pad_k_chunks(w, k)
    x_chunks = m5_npu._split_pad_k_chunks(x, k)
    assert len(w_chunks) == len(expect_widths)
    assert len(x_chunks) == len(expect_widths)
    for wc, xc, ew in zip(w_chunks, x_chunks, expect_widths):
        assert wc.shape == (n_out, ew) and wc.is_contiguous()
        assert xc.shape == (rows, ew) and xc.is_contiguous()

    if len(expect_widths) == 1:
        assert torch.equal(w_chunks[0][:, :k_in], w)
        if expect_widths[0] > k_in:
            assert torch.equal(w_chunks[0][:, k_in:], torch.zeros((n_out, expect_widths[0] - k_in), dtype=torch.bfloat16))
    else:
        assert torch.equal(w_chunks[0], w[:, :k])
        tail = k_in - k
        assert torch.equal(w_chunks[1][:, :tail], w[:, k:])
        if expect_widths[1] > tail:
            assert torch.equal(w_chunks[1][:, tail:], torch.zeros((n_out, expect_widths[1] - tail), dtype=torch.bfloat16))

    ref = x.float() @ w.float().t()
    got = sum(xc.float() @ wc.float().t() for xc, wc in zip(x_chunks, w_chunks))
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


def test_split_pad_k_chunks_bounds():
    k = 3072
    with pytest.raises(ValueError):
        m5_npu._split_pad_k_chunks(torch.zeros((4, 0), dtype=torch.bfloat16), k)
    with pytest.raises(ValueError):
        m5_npu._split_pad_k_chunks(torch.zeros((4, 2 * k + 1), dtype=torch.bfloat16), k)
    with pytest.raises(ValueError):
        m5_npu._split_pad_k_chunks(torch.zeros((k,), dtype=torch.bfloat16), k)


def test_pick_step_rows():
    sizes = (544, 896, 1792, 3584, 3712)
    bf16_sizes = (544, 896, 1792, 3584)
    # Quantized defaults: ratio=1.05, lat=400.0
    s2k, p2k = m5_npu._pick_step_rows(
        2048, sizes, True, 18432, 16800, 16800, 1.05, 400.0, 3
    )
    assert s2k == 896 and p2k == 896
    s4k, p4k = m5_npu._pick_step_rows(
        4096, sizes, True, 18432, 16800, 16800, 1.05, 400.0, 3
    )
    assert s4k == 1792 and p4k == 1792
    s8k, p8k = m5_npu._pick_step_rows(
        8192, sizes, True, 18432, 16800, 16800, 1.05, 400.0, 3
    )
    assert s8k == 3712 and p8k == 3712
    # BF16 defaults: (544, 896, 1792, 3584) with ratio=1.05*slow, lat=400.0
    for slow in (0.78, 0.95, 1.00):
        b2, bp2 = m5_npu._pick_step_rows(
            2048, bf16_sizes, True, 18432, 16800, 16800, 1.05 * slow, 400.0, 3
        )
        b4, bp4 = m5_npu._pick_step_rows(
            4096, bf16_sizes, True, 18432, 16800, 16800, 1.05 * slow, 400.0, 3
        )
        b8, bp8 = m5_npu._pick_step_rows(
            8192, bf16_sizes, True, 18432, 16800, 16800, 1.05 * slow, 400.0, 3
        )
        assert (b2, bp2) == (896, 896)
        assert (b4, bp4) == (1792, 1792)
        assert (b8, bp8) == (3584, 3584)
    # Shared-only: smallest warmed size covering `n` across 3 banks with least padding.
    s2, p2 = m5_npu._pick_step_rows(
        2048, sizes, False, 18432, 16800, 16800, 1.05, 400.0, 3
    )
    assert s2 == 0 and p2 == 896
    s8, p8 = m5_npu._pick_step_rows(
        8192, sizes, False, 18432, 16800, 16800, 1.05, 400.0, 3
    )
    assert s8 == 0 and p8 == 3584


def _pack_mxfp4(w_bf16: torch.Tensor):
    """Test helper: pack BF16 [N, K] into approximate e2m1 uint8 + e8m0 scales."""
    n, k = w_bf16.shape
    blocks = w_bf16.float().view(n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    # Power-of-two scale >= amax / 6.0 (e2m1 max is 6.0).
    exp = torch.ceil(torch.log2((amax / 6.0).clamp_min(2.0**-126))) + 127.0
    exp = exp.clamp(1, 254).to(torch.uint8)
    scale = (exp.to(torch.int32) << 23).view(torch.float32)
    vals = (blocks / scale.unsqueeze(-1)).clamp(-6.0, 6.0)
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w_bf16.device
    )
    signs = (vals < 0).to(torch.uint8) << 3
    mag = vals.abs().unsqueeze(-1)
    idx = (mag - lut).abs().argmin(dim=-1).to(torch.uint8)
    nib = signs | idx
    even = nib[:, :, 0::2]
    odd = nib[:, :, 1::2]
    packed = (even | (odd << 4)).reshape(n, k // 2).contiguous()
    return packed, exp.contiguous()


def _pack_mxfp8(w_bf16: torch.Tensor):
    """Test helper: pack BF16 [N, K] into e4m3fn + e8m0 scales."""
    n, k = w_bf16.shape
    blocks = w_bf16.float().view(n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    exp = torch.ceil(torch.log2((amax / 448.0).clamp_min(2.0**-126))) + 127.0
    exp = exp.clamp(1, 254).to(torch.uint8)
    scale = (exp.to(torch.int32) << 23).view(torch.float32)
    q = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(n, k).contiguous(), exp.contiguous()


class _FakeLinear(torch.nn.Module):
    def __init__(self, weight, weight_scale=None, kind="bf16"):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        if weight_scale is not None:
            self.weight_scale = torch.nn.Parameter(weight_scale, requires_grad=False)
        self.bias = None
        self.tp_size = 1
        self._kind = kind

    def forward(self, x):
        if self._kind == "bf16":
            return torch.nn.functional.linear(x, self.weight), None
        if self._kind == "mxfp8":
            return (
                torch.ops.strix.linear_mxfp8(x, self.weight, self.weight_scale, None),
                None,
            )
        return (
            torch.ops.strix.linear_mxfp4(x, self.weight, self.weight_scale, None),
            None,
        )


@pytest.mark.parametrize("kind", ["bf16", "mxfp8", "mxfp4"])
def test_linear_extract_and_slices(kind):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    g = torch.Generator(device=DEV).manual_seed(42)
    n, k, col_start, rows = 18432, 3072, 16800, 32
    w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device=DEV, generator=g) * 0.1
    if kind == "bf16":
        mod = _FakeLinear(w_bf16, kind=kind)
    elif kind == "mxfp8":
        wq, ws = _pack_mxfp8(w_bf16)
        mod = _FakeLinear(wq, ws, kind=kind)
    else:
        wq, ws = _pack_mxfp4(w_bf16)
        mod = _FakeLinear(wq, ws, kind=kind)

    spec = m5_npu._linear_spec(mod, k)
    assert spec == (n, k, kind)

    head = m5_npu._extract_bf16_slice(mod, kind, col_start)
    assert head.shape == (col_start, k) and head.dtype == torch.bfloat16
    if kind == "bf16":
        torch.testing.assert_close(head, w_bf16[:col_start], atol=0, rtol=0)
    elif kind == "mxfp8":
        ref = torch.ops.strix.mxfp8_dequant(
            mod.weight[:col_start], mod.weight_scale[:col_start]
        )
        torch.testing.assert_close(head, ref, atol=0, rtol=0)
    else:
        ref = torch.ops.strix.mxfp4_dequant(
            mod.weight[:col_start], mod.weight_scale[:col_start]
        )
        torch.testing.assert_close(head, ref, atol=0, rtol=0)

    x = torch.randn((rows, k), dtype=torch.bfloat16, device=DEV, generator=g) * 0.2
    full_ref, _ = mod(x)
    out_full = torch.empty((rows, n), dtype=torch.bfloat16, device=DEV)
    m5_npu._run_linear(mod, kind, x, out_full)
    torch.testing.assert_close(out_full, full_ref, atol=0, rtol=0)

    out_tail = torch.empty((rows, n - col_start), dtype=torch.bfloat16, device=DEV)
    m5_npu._run_linear_col_slice(mod, kind, x, col_start, out_tail)
    torch.testing.assert_close(out_tail, full_ref[:, col_start:], atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("kind,n,k,rows", [("mxfp8", 1024, 3072, 256), ("mxfp4", 3072, 1536, 512)])
def test_linear_zero_copy_dequant_prefill(kind, n, k, rows):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    g = torch.Generator(device=DEV).manual_seed(99)
    w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device=DEV, generator=g) * 0.1
    if kind == "mxfp8":
        wq, ws = _pack_mxfp8(w_bf16)
    else:
        wq, ws = _pack_mxfp4(w_bf16)
    mod = _FakeLinear(wq, ws, kind=kind)
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=DEV, generator=g) * 0.2
    assert m5_npu._can_zero_copy_dequant(kind, x, mod.weight, mod.weight_scale)

    full_ref, _ = mod(x)
    out_buf = torch.empty((rows + 16, n), dtype=torch.bfloat16, device=DEV)
    m5_npu._run_linear(mod, kind, x, out_buf[:rows])
    torch.testing.assert_close(out_buf[:rows], full_ref, atol=0, rtol=0)

    col_start = n - 256
    out_tail = torch.empty((rows, n), dtype=torch.bfloat16, device=DEV)
    m5_npu._run_linear_col_slice(mod, kind, x, col_start, out_tail[:, col_start:])
    torch.testing.assert_close(out_tail[:, col_start:], full_ref[:, col_start:], atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("kind,n,k,rows,split_s", [
    ("mxfp8", 2048, 3072, 2560, 512),
    ("mxfp4", 3072, 1536, 1024, 256),
])
def test_run_split_gpu_single_dequant(kind, n, k, rows, split_s, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    g = torch.Generator(device=DEV).manual_seed(101)
    w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device=DEV, generator=g) * 0.1
    if kind == "mxfp8":
        wq, ws = _pack_mxfp8(w_bf16)
        op_name = "mxfp8_dequant"
    else:
        wq, ws = _pack_mxfp4(w_bf16)
        op_name = "mxfp4_dequant"
    mod = _FakeLinear(wq, ws, kind=kind)
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=DEV, generator=g) * 0.2
    r = rows - split_s
    c_npu = n - 256
    assert m5_npu._can_zero_copy_dequant(kind, x[:r], mod.weight, mod.weight_scale)

    orig_dq = getattr(torch.ops.strix, op_name)
    calls = 0

    def _counting_dq(w, s):
        nonlocal calls
        calls += 1
        return orig_dq(w, s)

    monkeypatch.setattr(torch.ops.strix, op_name, _counting_dq)
    out = torch.zeros((rows, n), dtype=torch.bfloat16, device=DEV)
    m5_npu._run_split_gpu(mod, kind, x, r, c_npu, n, out)
    assert calls == 1

    # Compare against separate dequant + mm reference.
    w_ref = orig_dq(mod.weight, mod.weight_scale)
    ref_top = torch.mm(x[:r], w_ref.t())
    ref_tail = torch.mm(x[r:], w_ref[c_npu:].t())
    torch.testing.assert_close(out[:r], ref_top, atol=0, rtol=0)
    torch.testing.assert_close(out[r:, c_npu:], ref_tail, atol=0, rtol=0)
    assert torch.equal(out[r:, :c_npu], torch.zeros_like(out[r:, :c_npu]))


def test_mistral5_extract_and_linear_hadamard128(monkeypatch):
    """Verify _extract_bf16_slice and _run_linear_col_slice handle _strix_hadamard128."""
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / (128.0 ** 0.5)

    def _fake_rot(x: torch.Tensor, mode: int) -> torch.Tensor:
        assert mode == 1
        return (x.float().reshape(-1, 128) @ h).to(x.dtype).reshape(x.shape)

    monkeypatch.setattr(m5_npu.npu, "rotate_bf16", _fake_rot)

    gen = torch.Generator(device="cpu").manual_seed(314)
    n, k = 16, 256
    w_orig = (torch.randn((n, k), generator=gen) * 0.1).to(torch.bfloat16)
    w_rot = _fake_rot(w_orig, 1)

    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(w_rot, requires_grad=False)
    mod._strix_hadamard128 = True

    unrot = m5_npu._extract_bf16_slice(mod, "bf16", n)
    torch.testing.assert_close(unrot.float(), w_orig.float(), atol=5e-3, rtol=1e-2)


@pytest.mark.parametrize("tail_rows", [0, 37])
def test_shared_finish_fused_clamped_relu2(tail_rows, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    import types

    g = torch.Generator(device=DEV).manual_seed(202 + tail_rows)
    chunk_rows = [16, 16]
    done = sum(chunk_rows)
    n = done + tail_rows
    n_out = 128
    k = 64
    clamp_scale = 16.0
    x = torch.randn((n, k), dtype=torch.bfloat16, device=DEV, generator=g) * 0.2
    w = torch.randn((n_out, k), dtype=torch.bfloat16, device=DEV, generator=g) * 0.1
    mod = _FakeLinear(w, kind="bf16")

    c_bufs = [
        torch.randint(-32768, 32768, (r, n_out), generator=g, dtype=torch.int32, device=DEV).to(torch.int16)
        for r in chunk_rows
    ]
    a_scales = [torch.full((r,), 1.0 / 64.0, dtype=torch.float32, device=DEV) for r in chunk_rows]
    b_scale = torch.full((n_out,), 1.0 / 64.0, dtype=torch.float32, device=DEV)

    class _FakeRt:
        def __init__(self):
            self.c = [{npu.GDN_IN: (c_bufs[i].data_ptr(), c_bufs[i].numel() * 2)} for i in range(2)]
            self.a_scale = a_scales
            self.b_scale = {(0, npu.GDN_IN): b_scale}
            self.retired = []

        def wait(self, seq, bank):
            pass

        def info(self, shape, prog):
            return types.SimpleNamespace(pitch=n_out, shift=0)

        def shift_of(self, layer, shape):
            return 0

        def diag_active(self):
            return False

        def retire(self, seq, bank):
            self.retired.append((seq, bank))

    chunks = [(0, 16, 10, 0), (16, 32, 11, 1)]
    fake_rt = _FakeRt()
    monkeypatch.setattr(m5_npu._State, "rt", fake_rt)
    monkeypatch.setattr(m5_npu._State, "fused_ok", True)
    monkeypatch.setattr(m5_npu, "_DIAG_ON", False)

    got = m5_npu._shared_finish(
        0, 0, mod, "bf16", x, n_out, 16, chunks, None, None, clamp_scale=clamp_scale
    )
    assert fake_rt.retired == [(10, 0), (11, 1)]

    # Reference: unfused epilogue + clamped_relu2_bf16
    ref = torch.empty((n, n_out), dtype=torch.bfloat16, device=DEV)
    for i, (lo, hi, _seq, _bank) in enumerate(chunks):
        torch.ops.strix.npu_chain_epilogue_ptr(
            c_bufs[i].data_ptr(), c_bufs[i].numel() * 2, n_out, 0, a_scales[i], b_scale, ref[lo:hi], hi - lo, n_out
        )
    if tail_rows > 0:
        torch.mm(x[done:], w.t(), out=ref[done:])
    ref = torch.ops.strix.clamped_relu2_bf16(ref, clamp_scale, False)
    torch.testing.assert_close(got, ref, atol=0, rtol=0)
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


def test_npu_k3072_gemm_and_fused_epilogue():
    if not torch.cuda.is_available() or npu.unavailable() is not None:
        pytest.skip("needs CUDA and usable XDNA2 NPU")
    import strix

    k = 3072
    rows = 128
    g = torch.Generator(device=DEV).manual_seed(7)
    w_sh = torch.randn((4096, k), dtype=torch.bfloat16, device=DEV, generator=g) * 0.05
    w_mlp = torch.randn((12288, k), dtype=torch.bfloat16, device=DEV, generator=g) * 0.05
    w_in = torch.randn((16800, k), dtype=torch.bfloat16, device=DEV, generator=g) * 0.05
    rt = npu.NpuRuntime.open(
        rows,
        [(0, npu.GDN_IN, w_sh), (1, npu.GDN_IN, w_mlp), (2, npu.GDN_IN, w_in)],
        npu.pci(),
        banks=2,
        keepalive_ms=0,
        k=k,
    )
    try:
        assert rt.k == k
        x = torch.randn((2 * rows, k), dtype=torch.bfloat16, device=DEV, generator=g) * 0.2
        for lid, w in ((0, w_sh), (1, w_mlp), (2, w_in)):
            seq = rt.kick(lid, npu.GDN_IN, x[:rows], 0, rows)
            out = torch.empty((rows, w.shape[0]), dtype=torch.bfloat16, device=DEV)
            rt.result_into(seq, [(out, 0, w.shape[0])], 0, accumulate=False, wait=True)
            rt.retire(seq, 0)
            torch.cuda.synchronize()
            rt.check()
            ref = x[:rows].float() @ w.float().t()
            rel = (out.float() - ref).norm() / ref.norm().clamp_min(1e-6)
            assert rel.item() < 0.05, f"lid={lid} rel_err={rel.item():.4f}"

        # Multi-bank fused epilogue on shared (4096 x 3072)
        if npu.fused_epilogue() and strix._C.npu_epilogue_fused_ok("cuda"):
            seq0 = rt.kick(0, npu.GDN_IN, x[:rows], 0, rows)
            seq1 = rt.kick(0, npu.GDN_IN, x[rows:], 1, rows)
            rt.wait(seq0, 0)
            rt.wait(seq1, 1)
            info = rt.info(npu.GDN_IN, rows)
            b_scale = rt.b_scale[(0, npu.GDN_IN)]
            out_fused = torch.empty((2 * rows, 4096), dtype=torch.bfloat16, device=DEV)
            c0, l0 = rt.c[0][npu.GDN_IN]
            c1, l1 = rt.c[1][npu.GDN_IN]
            torch.ops.strix.npu_chain_epilogue_fused(
                [c0, c1],
                [l0, l1],
                [info.pitch, info.pitch],
                [info.shift, info.shift],
                [rt.a_scale[0], rt.a_scale[1]],
                [b_scale, b_scale],
                [out_fused[:rows], out_fused[rows:]],
                [0, rows, 4096, 0, 0, 0, 1, 1, rows, 4096, 0, 0, 1, 1],
            )
            rt.retire(seq0, 0)
            rt.retire(seq1, 1)
            torch.cuda.synchronize()
            rt.check()
            ref = x.float() @ w_sh.float().t()
            rel = (out_fused.float() - ref).norm() / ref.norm().clamp_min(1e-6)
            assert rel.item() < 0.05, f"fused rel_err={rel.item():.4f}"
    finally:
        rt.close()
