# SPDX-License-Identifier: GPL-3.0-only
"""GPU half of test_npu_epilogue_fused.py (needs a gfx1151, no NPU): the fused
chain epilogue's HIP kernel (csrc/npu_gpu/chain_epilogue_fused.hip) against
the unfused one (chain_epilogue.hip, strix::npu_chain_epilogue_ptr) called in
the sequence it replaces, bit for bit (the same NaN rule, so NaN payloads
too), on random C16 and scales:

- K chunks folded (1-4), accumulate, several tiles of odd widths and column
  offsets, strided and unaligned destinations (the scalar paths), a pitch not
  a multiple of 8, shifts 0-31, scales from subnormal to overflow, NaN rows;
- the 27B's shape (two K halves into [qkvz | ba] at 4,672 rows) and the
  shared expert's (three chunks stacked by rows);
- NpuGroup on the C++ fake with its arenas on the GPU (pattern C16): fused
  against unfused through assemble_q35 (both layouts) and assemble_qwen4.

Run: bench/container/run.sh python -m pytest tests/test_npu_epilogue_fused_gpu.py -q
"""

from __future__ import annotations

import pytest
import torch

import strix
from npu_fake_cpp import CppFake, installed
from strix_vllm import npu as live

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

OPS = torch.ops.strix
K = 2560


def _src(g, rows, pitch, lo=-30, hi=30, nan_row=None):
    c = torch.randint(-32768, 32768, (rows, pitch), generator=g, dtype=torch.int32).to(torch.int16)
    a = torch.exp2(torch.randint(lo, hi, (rows,), generator=g).float()) * (torch.rand(rows, generator=g) + 0.5)
    b = torch.exp2(torch.randint(lo, hi, (pitch,), generator=g).float()) * (torch.rand(pitch, generator=g) + 0.5)
    if nan_row is not None:
        a[nan_row] = float("nan")
    return c.cuda(), a.cuda(), b.cuda()


def _unfused(srcs, shifts, out, rows, n, c_col, accumulate):
    for k, ((c, a, b), s) in enumerate(zip(srcs, shifts)):
        OPS.npu_chain_epilogue_ptr(c.data_ptr(), c.numel() * 2, c.shape[1], s, a, b, out, rows, n, c_col, 0, 0,
                                   accumulate or k > 0)


def _fused(srcs, shifts, outs, tiles, clamp_scale=0.0):
    OPS.npu_chain_epilogue_fused([c.data_ptr() for c, _, _ in srcs], [c.numel() * 2 for c, _, _ in srcs],
                                 [c.shape[1] for c, _, _ in srcs], list(shifts), [a for _, a, _ in srcs],
                                 [b for _, _, b in srcs], outs, tiles, clamp_scale=clamp_scale)


def _bits_equal(x, y):
    torch.cuda.synchronize()
    assert torch.equal(x.view(torch.int16), y.view(torch.int16)), (x.float() - y.float()).abs().nan_to_num().max()


@pytest.mark.parametrize("chunks", [1, 2, 3, 4])
@pytest.mark.parametrize("pitch", [1024, 1000])
@pytest.mark.parametrize("accumulate", [False, True])
def test_kernel_equals_the_unfused_sequence(chunks, pitch, accumulate):
    g = torch.Generator().manual_seed(chunks * 100 + pitch + accumulate)
    rows = 301
    srcs = [_src(g, rows, pitch, nan_row=7 if k == 1 else None) for k in range(chunks)]
    shifts = [(3 * k + 9) % 32 for k in range(chunks)]
    # (c_col, n, row offset, column offset): aligned, odd width, unaligned destination
    tiles_spec = [(0, 512, 0, 0), (512, 77, 1, 3), (589, 400, 0, 8), (989, 11, 2, 1)]
    base = [torch.randn(rows + 4, n + 16, generator=g).to(torch.bfloat16).cuda() for _, n, _, _ in tiles_spec]
    want = [t.clone() for t in base]
    got = [t.clone() for t in base]
    outs, tiles = [], []
    for j, (c_col, n, ro, co) in enumerate(tiles_spec):
        _unfused(srcs, shifts, want[j][ro:ro + rows, co:co + n], rows, n, c_col, accumulate)
        outs.append(got[j][ro:ro + rows, co:co + n])
        tiles += [j, rows, n, c_col, int(accumulate), 0, chunks]
    _fused(srcs, shifts, outs, tiles)
    for x, y in zip(want, got):
        _bits_equal(x, y)


def test_extreme_scales():
    g = torch.Generator().manual_seed(3)
    srcs = [_src(g, 64, 256, lo=-140, hi=120) for _ in range(2)]
    want = torch.zeros(64, 256, dtype=torch.bfloat16, device="cuda")
    got = want.clone()
    _unfused(srcs, [31, 0], want, 64, 256, 0, False)
    _fused(srcs, [31, 0], [got], [0, 64, 256, 0, 0, 0, 2])
    _bits_equal(want, got)
    assert torch.isinf(want.float()).any()


def test_27b_shape():
    """Two K halves into [qkvz | ba] (16,384 + 96 columns of a 16,480-column C) at 4,672 rows."""
    g = torch.Generator().manual_seed(27)
    rows, pitch = 4672, 16480
    srcs = [_src(g, rows, pitch) for _ in range(2)]
    shifts = [10, 11]
    full = [torch.empty(rows + 1152, n, dtype=torch.bfloat16, device="cuda") for n in (16384, 96)]
    want = [t[:rows] for t in full]
    got_full = [torch.empty_like(t) for t in full]
    got = [t[:rows] for t in got_full]
    _unfused(srcs, shifts, want[0], rows, 16384, 0, False)
    _unfused(srcs, shifts, want[1], rows, 96, 16384, False)
    _fused(srcs, shifts, got, [0, rows, 16384, 0, 0, 0, 2, 1, rows, 96, 16384, 0, 0, 2])
    for x, y in zip(want, got):
        _bits_equal(x, y)


def test_shared_expert_shape():
    """Three chunks of 1,664 rows (the last 1,000 live), stacked into gate_up [*, 2,176]."""
    g = torch.Generator().manual_seed(8)
    rows = [1664, 1664, 1000]
    srcs = [_src(g, r, 2176) for r in rows]
    want = torch.empty(sum(rows) + 500, 2176, dtype=torch.bfloat16, device="cuda")
    got = torch.empty_like(want)
    lo, outs, tiles = 0, [], []
    for i, ((c, a, b), r) in enumerate(zip(srcs, rows)):
        OPS.npu_chain_epilogue_ptr(c.data_ptr(), c.numel() * 2, 2176, 12, a, b, want[lo:lo + r], r, 2176)
        outs.append(got[lo:lo + r])
        tiles += [i, r, 2176, 0, 0, i, 1]
        lo += r
    _fused(srcs, [12] * 3, outs, tiles)
    _bits_equal(want[:lo], got[:lo])


def test_fused_clamped_relu2_matches_unfused_plus_op():
    """Fused clamp_scale=16.0 matches unfused epilogue + clamped_relu2_bf16 bit-for-bit."""
    g = torch.Generator().manual_seed(321)
    clamp_scale = 16.0
    # 1) Aligned + odd/unaligned tiles with multi-chunk folding.
    rows, pitch = 37, 256
    srcs = [_src(g, rows, pitch, lo=-6, hi=4) for _ in range(2)]
    shifts = [8, 9]
    tiles_spec = [(0, 128, 0, 0), (128, 13, 1, 3), (141, 100, 0, 8), (241, 11, 2, 1)]
    base = [torch.zeros(rows + 4, n + 16, dtype=torch.bfloat16, device="cuda") for _, n, _, _ in tiles_spec]
    want = [t.clone() for t in base]
    got = [t.clone() for t in base]
    outs, tiles = [], []
    for j, (c_col, n, ro, co) in enumerate(tiles_spec):
        unfused_dst = want[j][ro:ro + rows, co:co + n]
        _unfused(srcs, shifts, unfused_dst, rows, n, c_col, False)
        unfused_dst.copy_(OPS.clamped_relu2_bf16(unfused_dst.contiguous(), clamp_scale, False))
        outs.append(got[j][ro:ro + rows, co:co + n])
        tiles += [j, rows, n, c_col, 0, 0, 2]
    _fused(srcs, shifts, outs, tiles, clamp_scale=clamp_scale)
    for x, y in zip(want, got):
        _bits_equal(x, y)

    # 2) Three-chunk shared-expert stacked layout.
    chunk_rows = [1664, 1664, 1000]
    sh_srcs = [_src(g, r, 2176, lo=-6, hi=4) for r in chunk_rows]
    sh_want = torch.empty(sum(chunk_rows), 2176, dtype=torch.bfloat16, device="cuda")
    sh_got = torch.empty_like(sh_want)
    lo, sh_outs, sh_tiles = 0, [], []
    for i, ((c, a, b), r) in enumerate(zip(sh_srcs, chunk_rows)):
        OPS.npu_chain_epilogue_ptr(c.data_ptr(), c.numel() * 2, 2176, 12, a, b, sh_want[lo:lo + r], r, 2176)
        sh_outs.append(sh_got[lo:lo + r])
        sh_tiles += [i, r, 2176, 0, 0, i, 1]
        lo += r
    sh_want = OPS.clamped_relu2_bf16(sh_want, clamp_scale, False)
    _fused(sh_srcs, [12] * 3, sh_outs, sh_tiles, clamp_scale=clamp_scale)
    _bits_equal(sh_want, sh_got)


def test_kernel_is_registered():
    assert strix._C.npu_epilogue_fused_ok("cuda")


# ---- the classes on the GPU fake ---------------------------------------------------


def _group_run(fused: bool, half_runtimes: bool | None):
    """assemble_q35 (half_runtimes False / True) or assemble_qwen4 (None) on pattern C16."""
    g = torch.Generator().manual_seed(1)
    fake = CppFake(device="cuda", fill="pattern")
    out = []
    with installed(fake):
        if half_runtimes is None:
            w = (torch.randn(1400, K, generator=g) * 0.02).to(torch.bfloat16)
            rt = live.NpuRuntime.open(64, [(2, live.GDN_IN, w)], "p", banks=2)
            rts, chunks = [rt], ([rt.c_rt], [0], [1], [0], [0])
            ws = (w[:1300].cuda(), w[1300:].cuda())
        else:
            w = (torch.randn(1400, 2 * K, generator=g) * 0.02).to(torch.bfloat16)
            halves = (w[:, :K].contiguous(), w[:, K:].contiguous())
            if half_runtimes:
                rts = [live.NpuRuntime.open(64, [(2, live.GDN_IN, h)], "p", banks=2) for h in halves]
                chunks = ([r.c_rt for r in rts], [0, 0], [1, 1], [0, 0], [0, K])
            else:
                rts = [live.NpuRuntime.open(64, [(2, live.GDN_IN, halves[0]), (2 + 1024, live.GDN_IN, halves[1])],
                                            "p", banks=4)]
                chunks = ([rts[0].c_rt] * 2, [0, 1024], [2, 2], [0, 1], [0, K])
            ws = (w[:1300].cuda(), w[1300:].cuda())
        group = torch.classes.strix.NpuGroup(*chunks, "x", False, False)
        assert group.set_fused(fused, False) == fused
        width = K if half_runtimes is None else 2 * K
        for m, k in ((64, 64), (50, 48), (20, 16)):
            for bank in (0, 1):
                x = (torch.randn(m, width, generator=g) * 0.5).to(torch.bfloat16).cuda()
                seqs = group.kick(2, live.GDN_IN, x[:k], bank)
                if half_runtimes is None:
                    got = group.assemble_qwen4(2, live.GDN_IN, seqs[0], bank, k, x, list(ws))
                    rts[0].retire(seqs[0], bank)
                else:
                    got = group.assemble_q35(list(ws), x, k, seqs, bank)
                torch.cuda.synchronize()
                out += [t.cpu() for t in got]
        for rt in rts:
            rt.check()
            rt.close()
    return [e for e in fake.log], out


@pytest.mark.parametrize("half_runtimes", [None, False, True])
def test_group_fused_equals_unfused(half_runtimes):
    (lo, off), (ln, on) = _group_run(False, half_runtimes), _group_run(True, half_runtimes)
    assert lo == ln  # the library calls (the HIP kernels are not logged)
    for a, b in zip(off, on):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert any((t != 0).any() for t in on)


def test_group_warm_and_stats_on_the_index_less_backend_device():
    """The real backend reports plain "cuda" (index -1), as the "cuda" fake
    does: warm (synchronize) and the stats (events) must run on it."""
    g = torch.Generator().manual_seed(2)
    fake = CppFake(device="cuda", fill="pattern")
    with installed(fake):
        w = (torch.randn(1400, K, generator=g) * 0.02).to(torch.bfloat16)
        rt = live.NpuRuntime.open(64, [(2, live.GDN_IN, w)], "p", banks=2)
        group = torch.classes.strix.NpuGroup([rt.c_rt], [0], [1], [0], [0], "x", False, False)
        group.warm_rows_shape_bank([16, 64], [live.GDN_IN], [2], 2)
        group.set_stats(True)
        x = (torch.randn(64, K, generator=g) * 0.5).to(torch.bfloat16).cuda()
        ws = [w[:1300].cuda(), w[1300:].cuda()]
        seqs = group.kick(2, live.GDN_IN, x[:48], 0)
        group.assemble_qwen4(2, live.GDN_IN, seqs[0], 0, 48, x, ws)
        rt.retire(seqs[0], 0)
        torch.cuda.synchronize()
        chains = group.take_chains()
        rt.check()
        rt.close()
    assert len(chains) == 1 and chains[0][0] == 2
