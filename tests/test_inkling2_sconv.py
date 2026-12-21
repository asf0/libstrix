# SPDX-License-Identifier: GPL-3.0-only
"""Inkling 2 short_conv (strix::inkling2_sconv_bf16 and strix_vllm.models.inkling2.sconv):
CPU gate, registry, and module-rebind tests plus GPU parity tests against the
reference and vLLM's Triton `short_conv`, including packed multi-request batches,
padding slots, residual aliasing, general widths W=1..8, and CUDA graphs."""

import importlib
import types

import pytest
import torch

import strix
from strix_vllm.models.inkling2 import sconv as isc

try:
    _GPU = strix.is_supported_device()
except Exception:
    _GPU = False

gpu = pytest.mark.skipif(not _GPU, reason="needs gfx1151")

BF16 = torch.bfloat16
FP32 = torch.float32


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    )


def _make_packed_batch(
    t: int,
    c: int = 2304,
    *,
    w: int = 4,
    h: int = 8,
    n: int = 16,
    d: int = 1024,
    stream_offset: int = 256,
    weight_dtype: torch.dtype = BF16,
    has_addend: bool = False,
    has_residual: bool = False,
    strided_x: bool = False,
    device: str = "cuda",
    seed: int = 0,
):
    """Build a realistic Inkling 2 packed batch with mixed pos=0 requests,
    continuations crossing cache block boundaries, intra-batch taps, and
    padding slots (slot=-1)."""
    ws = c // h
    assert h * ws == c and stream_offset + ws <= d
    gen = torch.Generator(device=device).manual_seed(seed)

    if strided_x:
        x_full = torch.randn(t, c + 64, generator=gen, device=device, dtype=BF16)
        x = x_full[:, :c]
    else:
        x = torch.randn(t, c, generator=gen, device=device, dtype=BF16)

    weight = (torch.randn(c, w, generator=gen, device=device) * 0.25).to(weight_dtype)
    addend = (
        torch.randn(t, c, generator=gen, device=device, dtype=BF16)
        if has_addend
        else None
    )
    residual = (
        torch.randn(t, c, generator=gen, device=device, dtype=BF16)
        if has_residual
        else None
    )

    if t == 0:
        cache = torch.randn(2, h, n, d, generator=gen, device=device, dtype=BF16)
        positions = torch.empty(0, dtype=torch.int64, device=device)
        block_table = torch.zeros((1, 2), dtype=torch.int32, device=device)
        seq_idx = torch.empty(0, dtype=torch.int32, device=device)
        slot_mapping = torch.empty(0, dtype=torch.int64, device=device)
        query_start = torch.empty(0, dtype=torch.int32, device=device)
        return (
            x,
            weight,
            cache,
            positions,
            block_table,
            seq_idx,
            slot_mapping,
            query_start,
            stream_offset,
            ws,
            addend,
            residual,
        )

    # Partition t tokens into requests + padding slots.
    if t == 1:
        # Single decode token reading cached taps across a block boundary.
        specs = [(n, 1)]  # (start_pos, length)
        pad_tail = 0
    elif t <= 8:
        # Mix of pos=0, continuation crossing block boundary, and a padding slot.
        pad_tail = 1
        rem = t - pad_tail
        if rem >= 3:
            specs = [(0, 1), (n - 1, rem - 1)]
        else:
            specs = [(n, rem)]
    else:
        # Multi-request batch: pos=0 fresh prompt, block-boundary continuation,
        # mid-block continuation, plus interleaved & tail padding.
        pad_tail = min(3, max(1, t // 16))
        rem = t - pad_tail
        l0 = min(7, rem)
        l1 = min(max(1, rem // 3), rem - l0)
        l2 = min(max(1, rem // 3), rem - l0 - l1)
        l3 = rem - l0 - l1 - l2
        specs = [(0, l0)]
        if l1 > 0:
            specs.append((n - 2, l1))  # crosses block boundary within first W taps
        if l2 > 0:
            specs.append((2 * n + 1, l2))  # cached taps in prev & cur blocks
        if l3 > 0:
            specs.append((0, l3))  # fresh prompt mid-batch

    num_reqs = len(specs)
    max_pos = max(sp + ln for sp, ln in specs)
    max_blocks = max(2, (max_pos + n - 1) // n + 1)

    # Assign disjoint physical blocks to every (req, logical_block), leaving
    # block 0 unused as a canary.
    bt_cpu = torch.zeros((num_reqs, max_blocks), dtype=torch.int32)
    next_blk = 1
    for r, (sp, ln) in enumerate(specs):
        end_blk = (sp + ln + n - 1) // n
        for lb in range(end_blk):
            bt_cpu[r, lb] = next_blk
            next_blk += 1
    num_blocks = next_blk + 1

    pos_cpu = torch.zeros(t, dtype=torch.int64)
    seq_cpu = torch.zeros(t, dtype=torch.int32)
    slot_cpu = torch.full((t,), -1, dtype=torch.int64)
    qs_cpu = torch.zeros(t, dtype=torch.int32)

    row = 0
    for r, (sp, ln) in enumerate(specs):
        qstart = row
        for j in range(ln):
            p = sp + j
            blk = int(bt_cpu[r, p // n])
            pos_cpu[row] = p
            seq_cpu[row] = r
            slot_cpu[row] = blk * n + (p % n)
            qs_cpu[row] = qstart
            row += 1
    # Optionally mark one interior token in larger batches as padding too.
    if t >= 16:
        mid = specs[0][1] // 2
        slot_cpu[mid] = -1
        pos_cpu[mid] = 0
        seq_cpu[mid] = 0
        qs_cpu[mid] = 0

    cache = torch.randn(num_blocks, h, n, d, generator=gen, device=device, dtype=BF16)
    return (
        x,
        weight,
        cache,
        pos_cpu.to(device),
        bt_cpu.to(device),
        seq_cpu.to(device),
        slot_cpu.to(device),
        qs_cpu.to(device),
        stream_offset,
        ws,
        addend,
        residual,
    )


def _ref_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    stream_offset: int,
    stream_width: int,
    addend: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference matching `_sconv_kernel` in vllm/models/inkling2/amd/ops/sconv.py."""
    t, c = x.shape
    w = weight.shape[1]
    _, h, n, _ = cache.shape
    scale = (w + 1) ** -0.5

    cache_out = cache.clone()
    out = torch.empty((t, c), dtype=cache.dtype, device=x.device)
    if t == 0:
        return out, cache_out

    w_f = weight.to(cache.dtype).float()  # [C, W]
    x_bf = x.to(cache.dtype)
    max_blocks = block_table.shape[1]

    pos_l = positions.tolist()
    seq_l = seq_idx.tolist()
    slot_l = slot_mapping.tolist()
    qs_l = query_start.tolist()
    bt_l = block_table.tolist()

    # Read taps before updating cache (matches CACHE_FIRST=True).
    for row in range(t):
        slot = slot_l[row]
        valid = slot >= 0
        pos = pos_l[row]
        req = seq_l[row]
        qs = qs_l[row]
        cur = x_bf[row]

        acc = torch.zeros(c, dtype=FP32, device=x.device)
        for k in range(w):
            lag = w - 1 - k
            src = pos - lag
            src_row = row - lag
            if not valid or src < 0:
                xt = torch.zeros(c, dtype=FP32, device=x.device)
            elif src_row >= qs:
                xt = x_bf[src_row].float()
            else:
                lblk = min(src // n, max_blocks - 1)
                blk = bt_l[req][lblk]
                # [H, WS] -> [C]
                xt = (
                    cache_out[blk, :, src % n, stream_offset : stream_offset + stream_width]
                    .reshape(c)
                    .float()
                )
            acc = acc + xt * w_f[:, k]

        y = ((acc + cur.float()) * scale).to(cache.dtype)
        if addend is not None:
            res_acc = addend[row].float()
            if residual is not None:
                res_acc = residual[row].float() + res_acc
            y = (res_acc + y.float()).to(cache.dtype)
        out[row] = y

    # Write current inputs to cache for valid slots.
    for row in range(t):
        slot = slot_l[row]
        if slot >= 0:
            blk = slot // n
            rem = slot % n
            cache_out[blk, :, rem, stream_offset : stream_offset + stream_width] = (
                x_bf[row].view(h, stream_width)
            )

    return out, cache_out


# ---- CPU registry, gate & rebind tests --------------------------------------


def test_registry_row():
    sel = lambda **kw: strix.select(  # noqa: E731
        "inkling2_sconv",
        **{
            "channels": 2304,
            "stream_width": 288,
            "stream_offset": 256,
            "width": 4,
            "dtype": BF16,
            "weight_dtype": BF16,
            "cache_dtype": BF16,
            **kw,
        },
    )
    for c in (8, 128, 2304, 4608):
        assert sel(channels=c) == "inkling2_sconv_bf16", c
    for c in (0, 4, 2300):
        assert sel(channels=c) is None, c
    for ws in (8, 128, 288, 576):
        assert sel(stream_width=ws) == "inkling2_sconv_bf16", ws
    for ws in (0, 4, 100):
        assert sel(stream_width=ws) is None, ws
    for off in (0, 128, 256, 544):
        assert sel(stream_offset=off) == "inkling2_sconv_bf16", off
    for off in (-8, 4, 252):
        assert sel(stream_offset=off) is None, off
    for w in range(1, 9):
        assert sel(width=w) == "inkling2_sconv_bf16", w
    for w in (0, 9):
        assert sel(width=w) is None, w
    for wd in (BF16, FP32):
        assert sel(weight_dtype=wd) == "inkling2_sconv_bf16", wd
    assert sel(weight_dtype=torch.float16) is None
    assert sel(dtype=torch.float16) is None
    assert sel(cache_dtype=FP32) is None


@pytest.mark.parametrize("w", [1, 2, 4, 8])
@pytest.mark.parametrize("weight_dtype", [BF16, FP32])
@pytest.mark.parametrize("stream_offset", [256, 544])
@pytest.mark.parametrize("n", [16, 32])
def test_takes_accepts(w, weight_dtype, stream_offset, n):
    args = _make_packed_batch(
        8,
        2304,
        w=w,
        h=8,
        n=n,
        d=1024,
        stream_offset=stream_offset,
        weight_dtype=weight_dtype,
        has_addend=True,
        has_residual=True,
        strided_x=True,
        device="cpu",
    )
    assert isc.takes(*args)
    # Plain (no addend / residual) and addend-only and residual-aliasing-out.
    base = args[:10]
    assert isc.takes(*base, None, None, None)
    assert isc.takes(*base, args[10], None, None)
    assert isc.takes(*base, args[10], args[11], args[11])


def test_takes_accepts_empty_tokens():
    args = _make_packed_batch(0, 2304, has_addend=True, has_residual=True, device="cpu")
    assert isc.takes(*args)


def test_takes_refuses():
    args = list(
        _make_packed_batch(
            8, 2304, has_addend=True, has_residual=True, device="cpu"
        )
    )
    x, weight, cache, pos, bt, seq, slot, qs, off, ws, addend, residual = args
    out = torch.empty_like(x)

    # Unsupported W
    assert not isc.takes(x, torch.zeros(2304, 9, dtype=BF16), cache, pos, bt, seq, slot, qs, off, ws)
    assert not isc.takes(x, torch.zeros(2304, 0, dtype=BF16), cache, pos, bt, seq, slot, qs, off, ws)
    # Non-contiguous weight
    assert not isc.takes(x, weight.t().contiguous().t(), cache, pos, bt, seq, slot, qs, off, ws)
    # Wrong dtypes
    assert not isc.takes(x.float(), weight, cache, pos, bt, seq, slot, qs, off, ws)
    assert not isc.takes(x, weight.half(), cache, pos, bt, seq, slot, qs, off, ws)
    assert not isc.takes(x, weight, cache.float(), pos, bt, seq, slot, qs, off, ws)
    assert not isc.takes(x, weight, cache, pos.int(), bt, seq, slot, qs, off, ws)
    assert not isc.takes(x, weight, cache, pos, bt.long(), seq, slot, qs, off, ws)
    assert not isc.takes(x, weight, cache, pos, bt, seq.long(), slot, qs, off, ws)
    assert not isc.takes(x, weight, cache, pos, bt, seq, slot.int(), qs, off, ws)
    assert not isc.takes(x, weight, cache, pos, bt, seq, slot, qs.long(), off, ws)
    assert not isc.takes(x, weight, cache, pos, bt, seq, slot, qs, off, ws, addend.float())
    assert not isc.takes(x, weight, cache, pos, bt, seq, slot, qs, off, ws, addend, residual.float())
    assert not isc.takes(x, weight, cache, pos, bt, seq, slot, qs, off, ws, addend, residual, out.float())
    # Residual without addend
    assert not isc.takes(x, weight, cache, pos, bt, seq, slot, qs, off, ws, None, residual)
    # Non-power-of-2 N
    bad_cache_n = torch.zeros(4, 8, 12, 1024, dtype=BF16)
    assert not isc.takes(x, weight, bad_cache_n, pos, bt, seq, slot, qs, off, ws)
    # Bad stream_offset / stream_width / C != H * WS
    assert not isc.takes(x, weight, cache, pos, bt, seq, slot, qs, 252, ws)
    assert not isc.takes(x, weight, cache, pos, bt, seq, slot, qs, -8, ws)
    assert not isc.takes(x, weight, cache, pos, bt, seq, slot, qs, 1024 - ws + 8, ws)
    assert not isc.takes(x, weight, cache, pos, bt, seq, slot, qs, off, ws - 8)
    # Misaligned x.stride(0) and data_ptr
    bad_sx = torch.zeros(8, 2304 + 4, dtype=BF16)[:, :2304]
    assert not isc.takes(bad_sx, weight, cache, pos, bt, seq, slot, qs, off, ws)
    unaligned_x = torch.zeros(8 * 2304 + 1, dtype=BF16)[1:].view(8, 2304)
    assert not isc.takes(unaligned_x, weight, cache, pos, bt, seq, slot, qs, off, ws)
    unaligned_out = torch.zeros(8 * 2304 + 1, dtype=BF16)[1:].view(8, 2304)
    assert not isc.takes(x, weight, cache, pos, bt, seq, slot, qs, off, ws, None, None, unaligned_out)
    unaligned_w = torch.zeros(2304 * 4 + 1, dtype=BF16)[1:].view(2304, 4)
    assert not isc.takes(x, unaligned_w, cache, pos, bt, seq, slot, qs, off, ws)
    # Bad cache stride alignment
    bad_cache_d = torch.zeros(4, 8, 16, 1028, dtype=BF16)
    assert not isc.takes(x, weight, bad_cache_d, pos, bt, seq, slot, qs, off, ws)
    # Empty block_table columns when T > 0
    assert not isc.takes(x, weight, cache, pos, torch.zeros((2, 0), dtype=torch.int32), seq, slot, qs, off, ws)
    # Metadata shorter than T
    assert not isc.takes(x, weight, cache, pos[:4], bt, seq, slot, qs, off, ws)


def test_takes_skips_data_ptr_checks_when_compiling(monkeypatch):
    args = list(
        _make_packed_batch(
            8, 2304, has_addend=True, has_residual=True, device="cpu"
        )
    )
    x, weight, cache, pos, bt, seq, slot, qs, off, ws, addend, residual = args
    unaligned_x = torch.zeros(8 * 2304 + 1, dtype=BF16)[1:].view(8, 2304)
    unaligned_w = torch.zeros(2304 * 4 + 1, dtype=BF16)[1:].view(2304, 4)
    unaligned_cache = torch.zeros(cache.numel() + 1, dtype=BF16)[1:].view(cache.shape)
    unaligned_aux = torch.zeros(8 * 2304 + 1, dtype=BF16)[1:].view(8, 2304)
    assert not isc.takes(
        unaligned_x, unaligned_w, unaligned_cache, pos, bt, seq, slot, qs, off, ws,
        unaligned_aux, unaligned_aux, unaligned_aux,
    )
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert isc.takes(
        unaligned_x, unaligned_w, unaligned_cache, pos, bt, seq, slot, qs, off, ws,
        unaligned_aux, unaligned_aux, unaligned_aux,
    )


@pytest.fixture
def fake_op(monkeypatch):
    """Recording stand-in for torch.ops.strix.inkling2_sconv_bf16."""
    calls = []

    def op(
        out,
        x,
        weight,
        cache,
        positions,
        block_table,
        seq_idx,
        slot_mapping,
        query_start,
        stream_offset,
        stream_width,
        scale,
        addend=None,
        residual=None,
    ):
        calls.append(
            (out, x, weight, cache, stream_offset, stream_width, scale, addend, residual)
        )
        out.fill_(3.0)

    monkeypatch.setattr(torch.ops.strix, "inkling2_sconv_bf16", op, raising=False)
    monkeypatch.setattr(isc, "_log", lambda c, w, hip: None)
    return calls


def _fake_two_modules():
    orig_calls = []

    def orig_short_conv(
        x,
        weight,
        cache,
        positions,
        block_table,
        seq_idx,
        slot_mapping,
        query_start,
        stream_offset,
        stream_width,
        addend=None,
        residual=None,
        out=None,
    ):
        orig_calls.append((x.shape, weight.shape, stream_offset, stream_width))
        if out is None:
            out = torch.empty(x.shape, dtype=cache.dtype, device=x.device)
        out.fill_(7.0)
        return out

    ops_mod = types.SimpleNamespace(short_conv=orig_short_conv)
    sconv_mod = types.SimpleNamespace(short_conv=orig_short_conv)
    return ops_mod, sconv_mod, orig_short_conv, orig_calls


def test_install_rebinds_modules():
    ops_mod, sconv_mod, orig, _ = _fake_two_modules()
    assert isc.install(ops_mod, sconv_mod)
    assert ops_mod.short_conv._strix is True
    assert ops_mod.short_conv._strix_orig is orig
    assert sconv_mod.short_conv is ops_mod.short_conv
    # Idempotent on second call.
    assert not isc.install(ops_mod, sconv_mod)
    # Late-imported module gets the same wrapper, not double-wrapped.
    late_mod = types.SimpleNamespace(short_conv=orig)
    assert isc.install(ops_mod, late_mod)
    assert late_mod.short_conv is ops_mod.short_conv
    assert late_mod.short_conv._strix_orig is orig
    assert not isc.install(types.SimpleNamespace())


def test_wrapper_dispatch_and_fallbacks(fake_op):
    ops_mod, sconv_mod, _, orig_calls = _fake_two_modules()
    isc.install(ops_mod, sconv_mod)

    args = _make_packed_batch(
        8, 2304, has_addend=True, has_residual=True, device="cpu"
    )
    x, weight, cache, pos, bt, seq, slot, qs, off, ws, addend, residual = args

    # Supported calls through both modules route to HIP op.
    out1 = ops_mod.short_conv(x, weight, cache, pos, bt, seq, slot, qs, off, ws)
    assert out1.shape == x.shape and out1.dtype == BF16 and bool((out1 == 3.0).all())

    out_buf = residual.clone()
    out2 = sconv_mod.short_conv(
        x, weight, cache, pos, bt, seq, slot, qs, off, ws,
        addend=addend, residual=out_buf, out=out_buf,
    )
    assert out2 is out_buf and bool((out2 == 3.0).all())
    assert len(fake_op) == 2
    assert fake_op[0][6] == pytest.approx(5.0**-0.5)
    assert fake_op[1][7] is addend and fake_op[1][8] is out_buf
    assert orig_calls == []

    # Unsupported geometry (W=9) falls back cleanly to Triton orig.
    bad_w = torch.zeros(2304, 9, dtype=BF16)
    out_fb = sconv_mod.short_conv(x, bad_w, cache, pos, bt, seq, slot, qs, off, ws)
    assert bool((out_fb == 7.0).all())
    assert len(orig_calls) == 1
    assert len(fake_op) == 2


@pytest.mark.parametrize("disable_val", ["inkling2_sconv", "all"])
def test_register_honors_strix_disable(monkeypatch, disable_val):
    seen = []
    monkeypatch.setenv("STRIX_DISABLE", disable_val)
    monkeypatch.setattr(isc, "install", lambda *mods: seen.extend(mods))
    isc.register()
    assert seen == []


# ---- GPU parity tests -------------------------------------------------------


@gpu
@pytest.mark.parametrize("t", [0, 1, 4, 8, 56, 512, 2048])
@pytest.mark.parametrize("mode", ["plain", "addend", "residual", "residual_alias"])
@pytest.mark.parametrize("n", [16, 32])
def test_gpu_parity_inkling2_mini_vs_ref(t, mode, n):
    """Inkling 2 Mini shape (C=2304, W=4, H=8, WS=288, D=1024) across all
    token regimes, cache page sizes, and residual modes (including residual==out)."""
    stream_offset = 256 if mode == "plain" else 544
    has_addend = mode != "plain"
    has_residual = mode in ("residual", "residual_alias")
    seed = t * 31 + n * 7 + (0 if mode == "plain" else 1 if mode == "addend" else 2)

    (
        x,
        weight,
        cache,
        pos,
        bt,
        seq,
        slot,
        qs,
        off,
        ws,
        addend,
        residual,
    ) = _make_packed_batch(
        t,
        2304,
        w=4,
        h=8,
        n=n,
        d=1024,
        stream_offset=stream_offset,
        has_addend=has_addend,
        has_residual=has_residual,
        strided_x=(mode == "addend"),
        device="cuda",
        seed=seed,
    )

    ref_out, ref_cache = _ref_short_conv(
        x, weight, cache, pos, bt, seq, slot, qs, off, ws, addend, residual
    )

    hip_cache = cache.clone()
    if mode == "residual_alias":
        hip_out = residual.clone()
        hip_res = hip_out
    else:
        hip_out = torch.empty_like(x)
        hip_res = residual

    torch.ops.strix.inkling2_sconv_bf16(
        hip_out,
        x,
        weight,
        hip_cache,
        pos,
        bt,
        seq,
        slot,
        qs,
        off,
        ws,
        5.0**-0.5,
        addend,
        hip_res,
    )

    assert _bits_equal(hip_cache, ref_cache)
    torch.testing.assert_close(hip_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)


@gpu
@pytest.mark.parametrize("t", [1, 4, 8, 56, 512, 2048])
@pytest.mark.parametrize("mode", ["plain", "addend", "residual", "residual_alias"])
@pytest.mark.parametrize("n", [16, 32])
def test_gpu_matches_triton_short_conv(t, mode, n):
    """Bit-for-bit parity against vLLM's Triton `short_conv` on Inkling 2 Mini
    shapes (C=2304, W=4, H=8, WS=288, OFF=256/544, N=16/32)."""
    pytest.importorskip("vllm.models.inkling2.amd.ops.sconv")
    triton_mod = importlib.import_module("vllm.models.inkling2.amd.ops.sconv")
    triton_fn = getattr(triton_mod.short_conv, "_strix_orig", triton_mod.short_conv)

    stream_offset = 256 if mode == "plain" else 544
    has_addend = mode != "plain"
    has_residual = mode in ("residual", "residual_alias")
    seed = 1000 + t * 17 + n * 3 + hash(mode) % 97

    (
        x,
        weight,
        cache,
        pos,
        bt,
        seq,
        slot,
        qs,
        off,
        ws,
        addend,
        residual,
    ) = _make_packed_batch(
        t,
        2304,
        w=4,
        h=8,
        n=n,
        d=1024,
        stream_offset=stream_offset,
        weight_dtype=FP32 if mode == "addend" else BF16,
        has_addend=has_addend,
        has_residual=has_residual,
        strided_x=(mode == "residual"),
        device="cuda",
        seed=seed,
    )

    ref_cache = cache.clone()
    if mode == "residual_alias":
        ref_out = residual.clone()
        ref_res = ref_out
    else:
        ref_out = torch.empty_like(x)
        ref_res = residual
    triton_fn(
        x,
        weight,
        ref_cache,
        pos,
        bt,
        seq,
        slot,
        qs,
        off,
        ws,
        addend=addend,
        residual=ref_res,
        out=ref_out,
    )

    hip_cache = cache.clone()
    if mode == "residual_alias":
        hip_out = residual.clone()
        hip_res = hip_out
    else:
        hip_out = torch.empty_like(x)
        hip_res = residual
    torch.ops.strix.inkling2_sconv_bf16(
        hip_out,
        x,
        weight,
        hip_cache,
        pos,
        bt,
        seq,
        slot,
        qs,
        off,
        ws,
        5.0**-0.5,
        addend,
        hip_res,
    )

    assert _bits_equal(hip_cache, ref_cache)
    assert _bits_equal(hip_out, ref_out)


@gpu
@pytest.mark.parametrize("w", [1, 2, 3, 5, 6, 7, 8])
@pytest.mark.parametrize("t", [4, 32, 260])
@pytest.mark.parametrize("weight_dtype", [BF16, FP32])
def test_gpu_general_widths(w, t, weight_dtype):
    """Covers general W in 1..8 (both decode T<=8 and run T>8 paths) with
    bf16 and fp32 weights, mixed cached/intra/padding tokens, and residual."""
    (
        x,
        weight,
        cache,
        pos,
        bt,
        seq,
        slot,
        qs,
        off,
        ws,
        addend,
        residual,
    ) = _make_packed_batch(
        t,
        512,
        w=w,
        h=4,
        n=16,
        d=512,
        stream_offset=128,
        weight_dtype=weight_dtype,
        has_addend=True,
        has_residual=True,
        device="cuda",
        seed=w * 100 + t,
    )

    hip_cache = cache.clone()
    hip_out = residual.clone()
    torch.ops.strix.inkling2_sconv_bf16(
        hip_out,
        x,
        weight,
        hip_cache,
        pos,
        bt,
        seq,
        slot,
        qs,
        off,
        ws,
        (w + 1) ** -0.5,
        addend,
        hip_out,
    )

    ref_out, ref_cache = _ref_short_conv(
        x, weight, cache, pos, bt, seq, slot, qs, off, ws, addend, residual
    )
    assert _bits_equal(hip_cache, ref_cache)
    torch.testing.assert_close(hip_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)

    # Triton `_conv` static_asserts W == 4 when CACHE_FIRST=True (T <= 256).
    if t <= 256:
        return
    try:
        triton_mod = importlib.import_module("vllm.models.inkling2.amd.ops.sconv")
    except ImportError:
        return
    triton_fn = getattr(triton_mod.short_conv, "_strix_orig", triton_mod.short_conv)
    tri_cache = cache.clone()
    tri_out = residual.clone()
    triton_fn(
        x,
        weight,
        tri_cache,
        pos,
        bt,
        seq,
        slot,
        qs,
        off,
        ws,
        addend=addend,
        residual=tri_out,
        out=tri_out,
    )
    assert _bits_equal(hip_cache, tri_cache)
    assert _bits_equal(hip_out, tri_out)


@gpu
@pytest.mark.parametrize("t", [1, 56, 512])
def test_gpu_cuda_graph(t):
    (
        x,
        weight,
        cache,
        pos,
        bt,
        seq,
        slot,
        qs,
        off,
        ws,
        addend,
        residual,
    ) = _make_packed_batch(
        t,
        2304,
        w=4,
        h=8,
        n=16,
        d=1024,
        stream_offset=544,
        has_addend=True,
        has_residual=True,
        device="cuda",
        seed=777 + t,
    )

    ref_cache = cache.clone()
    ref_out = torch.empty_like(x)
    torch.ops.strix.inkling2_sconv_bf16(
        ref_out, x, weight, ref_cache, pos, bt, seq, slot, qs, off, ws, 5.0**-0.5, addend, residual
    )

    g_cache = cache.clone()
    g_out = torch.empty_like(x)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        torch.ops.strix.inkling2_sconv_bf16(
            g_out, x, weight, g_cache, pos, bt, seq, slot, qs, off, ws, 5.0**-0.5, addend, residual
        )
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.inkling2_sconv_bf16(
            g_out, x, weight, g_cache, pos, bt, seq, slot, qs, off, ws, 5.0**-0.5, addend, residual
        )

    g_cache.copy_(cache)
    g_out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert _bits_equal(g_cache, ref_cache)
    assert _bits_equal(g_out, ref_out)


@gpu
def test_gpu_rejects_bad_inputs():
    (
        x,
        weight,
        cache,
        pos,
        bt,
        seq,
        slot,
        qs,
        off,
        ws,
        addend,
        residual,
    ) = _make_packed_batch(
        8, 2304, w=4, h=8, n=16, d=1024, stream_offset=256,
        has_addend=True, has_residual=True, device="cuda",
    )
    out = torch.empty_like(x)

    # Residual without addend
    with pytest.raises(RuntimeError):
        torch.ops.strix.inkling2_sconv_bf16(
            out, x, weight, cache, pos, bt, seq, slot, qs, off, ws, 5.0**-0.5, None, residual
        )
    # W > 8
    with pytest.raises(RuntimeError):
        torch.ops.strix.inkling2_sconv_bf16(
            out, x, torch.zeros(2304, 9, dtype=BF16, device="cuda"),
            cache, pos, bt, seq, slot, qs, off, ws, 10.0**-0.5, None, None,
        )
    # Non-power-of-2 cache block size N
    with pytest.raises(RuntimeError):
        torch.ops.strix.inkling2_sconv_bf16(
            out, x, weight, torch.zeros(4, 8, 12, 1024, dtype=BF16, device="cuda"),
            pos, bt, seq, slot, qs, off, ws, 5.0**-0.5, None, None,
        )
    # Misaligned stream_offset
    with pytest.raises(RuntimeError):
        torch.ops.strix.inkling2_sconv_bf16(
            out, x, weight, cache, pos, bt, seq, slot, qs, 252, ws, 5.0**-0.5, None, None
        )
