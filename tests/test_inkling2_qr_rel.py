# SPDX-License-Identifier: GPL-3.0-only
"""Inkling 2 attention-prologue Q/R L2 clipping & sheared relative logits
(strix::inkling2_qr_rel_bf16 and strix_vllm.models.inkling2.qr_rel): CPU registry,
gate, and proxy-rebind tests plus GPU parity tests against the reference and
vLLM's Triton `_qr_rel_kernel`, including multi-request varlen batches,
chunked prefill, CUDA-graph padding rows, CUDA graphs, and torch.compile."""

import importlib
import types

import pytest
import torch

import strix
from strix_vllm.models.inkling2 import qr_rel as iqr

try:
    _GPU = strix.is_supported_device()
except Exception:
    _GPU = False

gpu = pytest.mark.skipif(not _GPU, reason="needs gfx1151")

BF16 = torch.bfloat16
FP32 = torch.float32
CLIP_THRESHOLD = 22.627416997969522
REL_THRESHOLD = 8.0
CLIP_EPS = 1e-6


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(
            a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
        )
    )


def _ref_shift_rel_proj(rel_proj: torch.Tensor, is_local: bool) -> torch.Tensor:
    """Exact copy of `shift_rel_proj` from vllm/models/inkling2/amd/ops/sconv.py."""
    d_rel, extent = rel_proj.shape
    shift = torch.arange(8, device=rel_proj.device)[:, None]
    y = torch.arange(extent + iqr.SHIFT_PAD, device=rel_proj.device)
    dist = shift + extent + 256 - y
    outside = (dist < 0) | (dist >= extent)
    proj = rel_proj[:, dist.clamp(0, extent - 1)].transpose(0, 1)
    pad = (dist >= extent) if is_local else torch.zeros_like(outside)
    pad = (dist < 0) | pad
    pad = torch.zeros_like(proj[:, :1]).masked_fill(pad[:, None], float("-inf"))
    return torch.cat([proj.masked_fill(outside[:, None], 0), pad], 1).contiguous()


def _ref_l2_clip(
    x: torch.Tensor,
    scale: torch.Tensor,
    threshold: float,
    eps: float,
    tau: torch.Tensor | None,
) -> torch.Tensor:
    """Exact reference matching `_l2_clip` in vllm/models/inkling2/amd/ops/norm.py."""
    xf = x.float() * scale.float().unsqueeze(0)
    sum_sq = (xf * xf).sum(dim=-1, keepdim=True)
    norm = torch.where(sum_sq > 0, sum_sq * torch.rsqrt(sum_sq.clamp_min(1e-38)), 0.0)
    f = torch.minimum(threshold / (norm + eps), torch.ones_like(norm))
    y = xf * f
    if tau is not None:
        y = y.to(x.dtype).float() * tau[: x.shape[0]].view(-1, 1, 1)
    return y.to(x.dtype)


def _ref_qr_rel(
    q: torch.Tensor,
    r: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    tau: torch.Tensor | None,
    rel_proj: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    seq_lens: torch.Tensor | None,
    *,
    clip_threshold: float = CLIP_THRESHOLD,
    rel_threshold: float = REL_THRESHOLD,
    clip_eps: float = CLIP_EPS,
    r_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference matching `qr_clip_rel_tokens` in norm.py."""
    t, hq, _ = q.shape
    d_rel = r.shape[2]
    q_out = _ref_l2_clip(q, q_scale, clip_threshold, clip_eps, tau)
    r_clip = _ref_l2_clip(r, r_scale, rel_threshold, clip_eps, tau)
    if r_only:
        return q_out, r_clip

    assert rel_proj is not None and seq_idx is not None
    assert cu_seqlens_q is not None and seq_lens is not None
    w = rel_proj.shape[2]
    extent = w - iqr.SHIFT_PAD
    e_pad = extent + iqr.REL_PAD
    rel_out = torch.empty((t, hq, e_pad), dtype=q.dtype, device=q.device)
    if t == 0:
        return q_out, rel_out

    seq_l = seq_idx[:t].tolist()
    cu_l = cu_seqlens_q.tolist()
    sl_l = seq_lens.tolist()
    for row in range(t):
        seq = seq_l[row]
        q_start = cu_l[seq]
        q_len = cu_l[seq + 1] - q_start
        q_idx = row - q_start
        pos = sl_l[seq] - q_len + q_idx
        tile_end = min((q_idx // 128 + 1) * 128, q_len)
        diag = pos + e_pad - ((pos - q_idx + tile_end + 127) // 128) * 128
        diag = max(extent + 1, min(diag, e_pad - 1))
        diag8 = (diag // 8) * 8
        shift = diag - diag8
        y0 = e_pad - diag8
        proj = rel_proj[shift, :d_rel, y0 : y0 + e_pad].float()
        pad = rel_proj[shift, d_rel, y0 : y0 + e_pad].float()
        logits = r_clip[row].float() @ proj + pad.unsqueeze(0)
        rel_out[row] = logits.to(q.dtype)
    return q_out, rel_out


def _make_inputs(
    t: int,
    hq: int = 24,
    d: int = 128,
    d_rel: int = 16,
    extent: int = 1024,
    *,
    has_tau: bool = False,
    r_only: bool = False,
    is_local: bool = False,
    q_scale_dtype: torch.dtype = BF16,
    r_scale_dtype: torch.dtype = BF16,
    strided_qr: bool = True,
    pad_tail: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build realistic Inkling 2 attention-prologue inputs including row-strided
    q/r views (as sliced from `qkvr`), multi-request varlen + chunked prefill
    metadata, and optional CUDA-graph padding rows."""
    gen = torch.Generator(device=device).manual_seed(seed)

    if strided_qr:
        # Mirror Inkling2Attention.qkvr packed layout: [q | r | gate | sinks | pad]
        q_size = hq * d
        r_size = hq * d_rel
        row_pitch = q_size + r_size + q_size + hq
        row_pitch += -row_pitch % 8
        packed = torch.randn(t, row_pitch, generator=gen, device=device, dtype=BF16) * 2.5
        q = packed[:, :q_size].view(t, hq, d)
        r = packed[:, q_size : q_size + r_size].view(t, hq, d_rel)
    else:
        q = torch.randn(t, hq, d, generator=gen, device=device, dtype=BF16) * 2.5
        r = torch.randn(t, hq, d_rel, generator=gen, device=device, dtype=BF16) * 2.5

    q_scale = (torch.randn(hq, d, generator=gen, device=device) * 0.5 + 1.0).to(
        q_scale_dtype
    )
    r_scale = (torch.randn(hq, d_rel, generator=gen, device=device) * 0.5 + 1.0).to(
        r_scale_dtype
    )
    tau = (
        (1.0 + 0.1 * torch.rand(t, generator=gen, device=device, dtype=FP32))
        if has_tau
        else None
    )

    rel_proj_raw = (
        torch.randn(d_rel, extent, generator=gen, device=device, dtype=BF16) * 0.3
    )
    rel_proj = _ref_shift_rel_proj(rel_proj_raw, is_local=is_local)

    q_out = torch.empty((t, hq, d), dtype=BF16, device=device)
    if r_only:
        rel_out = torch.empty((t, hq, d_rel), dtype=BF16, device=device)
    else:
        rel_out = torch.empty(
            (t + 128, hq, extent + iqr.REL_PAD), dtype=BF16, device=device
        )

    if t == 0:
        seq_idx = torch.empty(0, dtype=torch.int32, device=device)
        cu_seqlens_q = torch.zeros(1, dtype=torch.int32, device=device)
        seq_lens = torch.empty(0, dtype=torch.int32, device=device)
    else:
        real_t = max(1, t - pad_tail)
        if real_t == 1:
            q_lens = [1]
            pasts = [317]
        elif real_t <= 8:
            q_lens = [1, real_t - 1]
            pasts = [511, 130]
        else:
            l0 = min(135, real_t // 2)
            l1 = min(64, real_t - l0)
            l2 = real_t - l0 - l1
            q_lens = [x for x in (l0, l1, l2) if x > 0]
            pasts = [0, 513, 1290][: len(q_lens)]

        cu_list = [0]
        sl_list = []
        seq_list = []
        for req_id, (ql, past) in enumerate(zip(q_lens, pasts)):
            cu_list.append(cu_list[-1] + ql)
            sl_list.append(past + ql)
            seq_list.extend([req_id] * ql)
        # Trailing CUDA-graph padding rows (seq_idx = 0, q_idx past q_len).
        while len(seq_list) < t:
            seq_list.append(0)

        seq_idx = torch.tensor(seq_list, dtype=torch.int32, device=device)
        cu_seqlens_q = torch.tensor(cu_list, dtype=torch.int32, device=device)
        seq_lens = torch.tensor(sl_list, dtype=torch.int32, device=device)

    return (
        q,
        r,
        q_scale,
        r_scale,
        tau,
        rel_proj,
        q_out,
        rel_out,
        seq_idx,
        cu_seqlens_q,
        seq_lens,
    )


def _assert_rel_close(got: torch.Tensor, ref: torch.Tensor) -> None:
    """Exact match on -inf padding mask; tight bf16 tolerance on finite logits."""
    assert got.shape == ref.shape and got.dtype == ref.dtype
    got_f = got.float()
    ref_f = ref.float()
    got_neginf = torch.isneginf(got_f)
    ref_neginf = torch.isneginf(ref_f)
    assert torch.equal(got_neginf, ref_neginf), (
        f"-inf mask mismatch: {(got_neginf ^ ref_neginf).sum().item()} positions"
    )
    finite = ~ref_neginf
    if finite.any():
        torch.testing.assert_close(got_f[finite], ref_f[finite], atol=2e-2, rtol=2e-2)


# ---- CPU registry, gate & proxy-rebind tests --------------------------------


def test_registry_row():
    sel = lambda **kw: strix.select(  # noqa: E731
        "inkling2_qr_rel",
        **{
            "head_dim": 128,
            "d_rel": 16,
            "extent": 1024,
            "dtype": BF16,
            "q_scale_dtype": BF16,
            "r_scale_dtype": BF16,
            "r_only": False,
            **kw,
        },
    )
    for d in (8, 16, 32, 64, 96, 128, 256, 512):
        assert sel(head_dim=d) == "inkling2_qr_rel_bf16", d
    for d in (0, 4, 12, 124):
        assert sel(head_dim=d) is None, d
    for dr in (16, 32, 48, 64):
        assert sel(d_rel=dr) == "inkling2_qr_rel_bf16", dr
    for dr in (0, 8, 24, 80):
        assert sel(d_rel=dr) is None, dr
    for ext in (None, 8, 16, 64, 256, 1024, 2048):
        assert sel(extent=ext) == "inkling2_qr_rel_bf16", ext
    for ext in (0, 4, 12):
        assert sel(extent=ext) is None, ext
    for sd in (BF16, FP32):
        assert sel(q_scale_dtype=sd, r_scale_dtype=sd) == "inkling2_qr_rel_bf16", sd
    assert sel(q_scale_dtype=torch.float16) is None
    assert sel(r_scale_dtype=torch.float16) is None
    assert sel(dtype=torch.float16) is None
    assert sel(r_only=True, extent=None) == "inkling2_qr_rel_bf16"


@pytest.mark.parametrize("hq", [1, 12, 24, 48])
@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("d_rel", [16, 32, 64])
@pytest.mark.parametrize("r_only", [False, True])
@pytest.mark.parametrize("has_tau", [False, True])
def test_takes_accepts(hq, d, d_rel, r_only, has_tau):
    inputs = _make_inputs(
        8,
        hq=hq,
        d=d,
        d_rel=d_rel,
        extent=1024,
        has_tau=has_tau,
        r_only=r_only,
        q_scale_dtype=FP32 if has_tau else BF16,
        r_scale_dtype=FP32 if r_only else BF16,
        device="cpu",
    )
    assert iqr.takes(*inputs, r_only=r_only)
    if r_only:
        q, r, qs, rs, tau, _, q_out, rel_out, _, _, _ = inputs
        assert iqr.takes(
            q, r, qs, rs, tau, None, q_out, rel_out, None, None, None, r_only=True
        )


def test_takes_accepts_empty_tokens():
    for r_only in (False, True):
        inputs = _make_inputs(0, r_only=r_only, has_tau=True, device="cpu")
        assert iqr.takes(*inputs, r_only=r_only)


def test_takes_refuses():
    (
        q,
        r,
        qs,
        rs,
        tau,
        rel_proj,
        q_out,
        rel_out,
        seq_idx,
        cu_q,
        seq_lens,
    ) = _make_inputs(8, has_tau=True, r_only=False, device="cpu")

    # Wrong dtypes
    assert not iqr.takes(
        q.float(), r, qs, rs, tau, rel_proj, q_out, rel_out, seq_idx, cu_q, seq_lens
    )
    assert not iqr.takes(
        q, r.half(), qs, rs, tau, rel_proj, q_out, rel_out, seq_idx, cu_q, seq_lens
    )
    assert not iqr.takes(
        q, r, qs.half(), rs, tau, rel_proj, q_out, rel_out, seq_idx, cu_q, seq_lens
    )
    assert not iqr.takes(
        q, r, qs, rs.half(), tau, rel_proj, q_out, rel_out, seq_idx, cu_q, seq_lens
    )
    assert not iqr.takes(
        q, r, qs, rs, tau.to(BF16), rel_proj, q_out, rel_out, seq_idx, cu_q, seq_lens
    )
    assert not iqr.takes(
        q, r, qs, rs, tau, rel_proj.float(), q_out, rel_out, seq_idx, cu_q, seq_lens
    )
    assert not iqr.takes(
        q, r, qs, rs, tau, rel_proj, q_out, rel_out, seq_idx.long(), cu_q, seq_lens
    )
    assert not iqr.takes(
        q, r, qs, rs, tau, rel_proj, q_out, rel_out, seq_idx, cu_q.long(), seq_lens
    )
    assert not iqr.takes(
        q, r, qs, rs, tau, rel_proj, q_out, rel_out, seq_idx, cu_q, seq_lens.long()
    )

    # Missing required tensors when r_only=False
    assert not iqr.takes(
        q, r, qs, rs, tau, None, q_out, rel_out, seq_idx, cu_q, seq_lens
    )
    assert not iqr.takes(
        q, r, qs, rs, tau, rel_proj, q_out, rel_out, None, cu_q, seq_lens
    )
    assert not iqr.takes(
        q, r, qs, rs, tau, rel_proj, q_out, rel_out, seq_idx, None, seq_lens
    )
    assert not iqr.takes(
        q, r, qs, rs, tau, rel_proj, q_out, rel_out, seq_idx, cu_q, None
    )

    # Bad dimensions (D % 8 != 0, D_REL not in 16..64 multiple of 16, bad extent)
    bad_q = torch.zeros(8, 24, 124, dtype=BF16)
    bad_qs = torch.zeros(24, 124, dtype=BF16)
    assert not iqr.takes(
        bad_q, r, bad_qs, rs, tau, rel_proj, bad_q.clone(), rel_out, seq_idx, cu_q, seq_lens
    )
    bad_r8 = torch.zeros(8, 24, 8, dtype=BF16)
    bad_rs8 = torch.zeros(24, 8, dtype=BF16)
    assert not iqr.takes(
        q, bad_r8, qs, bad_rs8, tau, None, q_out, bad_r8.clone(), None, None, None, r_only=True
    )
    bad_proj = torch.zeros(8, 17, 512 + 4, dtype=BF16)
    assert not iqr.takes(
        q, r, qs, rs, tau, bad_proj, q_out, torch.zeros(8, 24, 260, dtype=BF16), seq_idx, cu_q, seq_lens
    )

    # Misaligned stride(0) and data_ptr
    bad_sq = torch.zeros(8, 24 * 128 + 4, dtype=BF16)[:, : 24 * 128].view(8, 24, 128)
    assert not iqr.takes(
        bad_sq, r, qs, rs, tau, rel_proj, q_out, rel_out, seq_idx, cu_q, seq_lens
    )
    unaligned_q = torch.zeros(8 * 24 * 128 + 1, dtype=BF16)[1:].view(8, 24, 128)
    assert not iqr.takes(
        unaligned_q, r, qs, rs, tau, rel_proj, q_out, rel_out, seq_idx, cu_q, seq_lens
    )
    unaligned_qs = torch.zeros(24 * 128 + 1, dtype=BF16)[1:].view(24, 128)
    assert not iqr.takes(
        q, r, unaligned_qs, rs, tau, rel_proj, q_out, rel_out, seq_idx, cu_q, seq_lens
    )
    unaligned_out = torch.zeros((8 + 128) * 24 * 1280 + 1, dtype=BF16)[1:].view(
        8 + 128, 24, 1280
    )
    assert not iqr.takes(
        q, r, qs, rs, tau, rel_proj, q_out, unaligned_out, seq_idx, cu_q, seq_lens
    )

    # Short metadata
    assert not iqr.takes(
        q, r, qs, rs, tau[:4], rel_proj, q_out, rel_out, seq_idx, cu_q, seq_lens
    )
    assert not iqr.takes(
        q, r, qs, rs, tau, rel_proj, q_out, rel_out, seq_idx[:4], cu_q, seq_lens
    )
    assert not iqr.takes(
        q, r, qs, rs, tau, rel_proj, q_out, rel_out, seq_idx, cu_q[:1], seq_lens
    )
    assert not iqr.takes(
        q, r, qs, rs, tau, rel_proj, q_out, rel_out, seq_idx, cu_q, seq_lens[:0]
    )

    # Wrong rel_out width
    assert not iqr.takes(
        q, r, qs, rs, tau, rel_proj, q_out, torch.zeros(8, 24, 16, dtype=BF16), seq_idx, cu_q, seq_lens, r_only=False
    )
    assert not iqr.takes(
        q, r, qs, rs, tau, None, q_out, rel_out, None, None, None, r_only=True
    )


@pytest.fixture
def fake_op(monkeypatch):
    """Recording stand-in for torch.ops.strix.inkling2_qr_rel_bf16."""
    calls = []

    def op(
        q_out,
        rel_out,
        q,
        r,
        q_scale,
        r_scale,
        tau,
        rel_proj,
        seq_idx,
        cu_seqlens_q,
        seq_lens,
        clip_threshold,
        rel_threshold,
        clip_eps=CLIP_EPS,
        r_only=False,
    ):
        calls.append(
            (
                q_out.shape,
                rel_out.shape,
                q.shape,
                r.shape,
                tau is not None,
                rel_proj is not None,
                clip_threshold,
                rel_threshold,
                clip_eps,
                r_only,
            )
        )
        q_out.fill_(3.0)
        rel_out[: q.shape[0]].fill_(4.0)

    monkeypatch.setattr(torch.ops.strix, "inkling2_qr_rel_bf16", op, raising=False)
    monkeypatch.setattr(iqr, "_log", lambda *a, **kw: None)
    return calls


def _fake_sconv_module():
    orig_calls = []

    class FakeTritonKernel:
        __name__ = "_qr_rel_kernel"
        custom_attr = 42

        def __getitem__(self, grid):
            def run(*args, **kwargs):
                orig_calls.append((grid, args[11], kwargs.get("R_ONLY", False)))
                q_out, rel_out = args[6], args[7]
                q_out.fill_(7.0)
                rel_out.fill_(8.0)

            return run

    orig = FakeTritonKernel()
    sentinel_kv = object()
    sentinel_sc = object()
    mod = types.SimpleNamespace(
        _qr_rel_kernel=orig,
        kv_conv_prefill=sentinel_kv,
        short_conv=sentinel_sc,
    )
    return mod, orig, orig_calls, sentinel_kv, sentinel_sc


def test_install_rebinds_and_idempotent():
    mod, orig, _, sentinel_kv, sentinel_sc = _fake_sconv_module()
    assert iqr.install(mod)
    assert mod._qr_rel_kernel._strix is True
    assert mod._qr_rel_kernel._strix_orig is orig
    assert mod._qr_rel_kernel.custom_attr == 42
    # Sibling hooks on sconv remain untouched.
    assert mod.kv_conv_prefill is sentinel_kv
    assert mod.short_conv is sentinel_sc
    # Idempotent on second call.
    assert not iqr.install(mod)
    # Empty module is a no-op.
    assert not iqr.install(types.SimpleNamespace())


def test_proxy_dispatch_and_fallbacks(fake_op):
    mod, _, orig_calls, _, _ = _fake_sconv_module()
    iqr.install(mod)

    # 1. Sheared relative logits with tau.
    (
        q,
        r,
        qs,
        rs,
        tau,
        rel_proj,
        q_out,
        rel_out,
        seq_idx,
        cu_q,
        seq_lens,
    ) = _make_inputs(8, has_tau=True, r_only=False, device="cpu")
    mod._qr_rel_kernel[(8, 6)](
        q,
        r,
        qs,
        rs,
        tau,
        rel_proj,
        q_out,
        rel_out,
        seq_idx,
        cu_q,
        seq_lens,
        8,
        q.stride(0),
        r.stride(0),
        CLIP_THRESHOLD,
        REL_THRESHOLD,
        CLIP_EPS,
        HQ=24,
        D=128,
        D_REL=16,
        E=1024,
        SHIFT_W=1536,
        HAS_TAU=True,
        BLOCK_HQ=32,
        BLOCK_E=256,
        QR_TOKENS=1,
        R_ONLY=False,
        num_warps=8,
        enable_fp_fusion=False,
    )
    assert bool((q_out == 3.0).all()) and bool((rel_out[:8] == 4.0).all())
    assert len(fake_op) == 1 and orig_calls == []
    assert fake_op[0][4] is True and fake_op[0][5] is True and fake_op[0][9] is False

    # 2. r_only=True with num_tokens < q.shape[0] slicing and HAS_TAU=False.
    q_o2 = torch.zeros_like(q_out)
    r_o2 = torch.zeros((8, 24, 16), dtype=BF16)
    mod._qr_rel_kernel[(5, 2)](
        q,
        r,
        qs,
        rs,
        None,
        rel_proj,
        q_o2,
        r_o2,
        seq_idx,
        cu_q,
        seq_lens,
        5,
        q.stride(0),
        r.stride(0),
        CLIP_THRESHOLD,
        REL_THRESHOLD,
        CLIP_EPS,
        HAS_TAU=False,
        R_ONLY=True,
    )
    assert bool((q_o2[:5] == 3.0).all()) and bool((q_o2[5:] == 0.0).all())
    assert bool((r_o2[:5] == 4.0).all()) and bool((r_o2[5:] == 0.0).all())
    assert len(fake_op) == 2 and fake_op[1][2] == (5, 24, 128)
    assert fake_op[1][4] is False and fake_op[1][5] is False and fake_op[1][9] is True
    assert orig_calls == []

    # 3. Unsupported geometry (D_REL=8) falls back cleanly to Triton orig.
    bad_r = torch.zeros(8, 24, 8, dtype=BF16)
    bad_rs = torch.zeros(24, 8, dtype=BF16)
    bad_ro = torch.zeros(8, 24, 8, dtype=BF16)
    mod._qr_rel_kernel[(8, 2)](
        q,
        bad_r,
        qs,
        bad_rs,
        None,
        rel_proj,
        q_out,
        bad_ro,
        seq_idx,
        cu_q,
        seq_lens,
        8,
        q.stride(0),
        bad_r.stride(0),
        CLIP_THRESHOLD,
        REL_THRESHOLD,
        CLIP_EPS,
        HAS_TAU=False,
        R_ONLY=True,
    )
    assert bool((q_out == 7.0).all()) and bool((bad_ro == 8.0).all())
    assert len(orig_calls) == 1 and len(fake_op) == 2


@pytest.mark.parametrize("disable_val", ["inkling2_qr_rel", "all"])
def test_register_honors_strix_disable(monkeypatch, disable_val):
    seen = []
    monkeypatch.setenv("STRIX_DISABLE", disable_val)
    monkeypatch.setattr(iqr, "install", lambda *mods: seen.extend(mods))
    iqr.register()
    assert seen == []


# ---- GPU parity tests -------------------------------------------------------


@gpu
@pytest.mark.parametrize("t", [0, 1, 8, 16, 32, 64, 128, 512, 2048])
@pytest.mark.parametrize("r_only", [False, True])
@pytest.mark.parametrize("has_tau", [False, True])
def test_gpu_parity_inkling2_mini_vs_ref(t, r_only, has_tau):
    """Inkling 2 Mini shape (HQ=24, D=128, D_REL=16, E=1024) across all token
    regimes (split-64, split-128, fused prefill), both r_only modes, with/without
    tau, strided q/r from qkvr, and trailing CUDA-graph padding rows."""
    is_local = not has_tau
    pad_tail = 3 if t >= 8 else (1 if t >= 2 else 0)
    seed = t * 19 + int(r_only) * 7 + int(has_tau) * 3
    (
        q,
        r,
        qs,
        rs,
        tau,
        rel_proj,
        q_out,
        rel_out,
        seq_idx,
        cu_q,
        seq_lens,
    ) = _make_inputs(
        t,
        hq=24,
        d=128,
        d_rel=16,
        extent=1024,
        has_tau=has_tau,
        r_only=r_only,
        is_local=is_local,
        strided_qr=True,
        pad_tail=pad_tail,
        device="cuda",
        seed=seed,
    )

    torch.ops.strix.inkling2_qr_rel_bf16(
        q_out,
        rel_out,
        q,
        r,
        qs,
        rs,
        tau,
        None if r_only else rel_proj,
        None if r_only else seq_idx,
        None if r_only else cu_q,
        None if r_only else seq_lens,
        CLIP_THRESHOLD,
        REL_THRESHOLD,
        CLIP_EPS,
        r_only,
    )

    ref_q, ref_rel = _ref_qr_rel(
        q,
        r,
        qs,
        rs,
        tau,
        None if r_only else rel_proj,
        None if r_only else seq_idx,
        None if r_only else cu_q,
        None if r_only else seq_lens,
        r_only=r_only,
    )

    torch.testing.assert_close(q_out.float(), ref_q.float(), atol=2e-2, rtol=2e-2)
    if r_only:
        torch.testing.assert_close(rel_out.float(), ref_rel.float(), atol=2e-2, rtol=2e-2)
    else:
        _assert_rel_close(rel_out[:t], ref_rel)


@gpu
@pytest.mark.parametrize("t", [1, 8, 32, 64, 128, 2048])
@pytest.mark.parametrize("r_only", [False, True])
@pytest.mark.parametrize("has_tau", [False, True])
def test_gpu_matches_triton_qr_rel(t, r_only, has_tau):
    """Direct parity against vLLM's Triton `_qr_rel_kernel` on Inkling 2 Mini
    shapes (HQ=24, D=128, D_REL=16, E=1024), verifying exact -inf mask and
    tight bf16 agreement across all launch paths."""
    pytest.importorskip("vllm.models.inkling2.amd.ops.sconv")
    triton_mod = importlib.import_module("vllm.models.inkling2.amd.ops.sconv")
    triton_kern = getattr(
        triton_mod._qr_rel_kernel, "_strix_orig", triton_mod._qr_rel_kernel
    )

    is_local = not has_tau
    pad_tail = 2 if t >= 8 else 0
    seed = 5000 + t * 13 + int(r_only) * 5 + int(has_tau)
    (
        q,
        r,
        qs,
        rs,
        tau,
        rel_proj,
        hip_q_out,
        hip_rel_out,
        seq_idx,
        cu_q,
        seq_lens,
    ) = _make_inputs(
        t,
        hq=24,
        d=128,
        d_rel=16,
        extent=1024,
        has_tau=has_tau,
        r_only=r_only,
        is_local=is_local,
        strided_qr=True,
        pad_tail=pad_tail,
        device="cuda",
        seed=seed,
    )

    tri_q_out = torch.empty_like(hip_q_out)
    tri_rel_out = torch.empty_like(hip_rel_out)
    extent = 1024
    block_e = 256
    qr_blocks = 2 if r_only else 1 + (extent + 256) // block_e
    triton_kern[(t, qr_blocks)](
        q,
        r,
        qs,
        rs,
        tau,
        rel_proj,
        tri_q_out,
        tri_rel_out,
        seq_idx,
        cu_q,
        seq_lens,
        t,
        q.stride(0),
        r.stride(0),
        CLIP_THRESHOLD,
        REL_THRESHOLD,
        CLIP_EPS,
        HQ=24,
        D=128,
        D_REL=16,
        E=extent,
        SHIFT_W=rel_proj.shape[2],
        HAS_TAU=has_tau,
        BLOCK_HQ=32,
        BLOCK_E=block_e,
        QR_TOKENS=1,
        R_ONLY=r_only,
        num_warps=8,
        enable_fp_fusion=False,
    )

    torch.ops.strix.inkling2_qr_rel_bf16(
        hip_q_out,
        hip_rel_out,
        q,
        r,
        qs,
        rs,
        tau,
        None if r_only else rel_proj,
        None if r_only else seq_idx,
        None if r_only else cu_q,
        None if r_only else seq_lens,
        CLIP_THRESHOLD,
        REL_THRESHOLD,
        CLIP_EPS,
        r_only,
    )

    torch.testing.assert_close(hip_q_out.float(), tri_q_out.float(), atol=2e-2, rtol=2e-2)
    if r_only:
        torch.testing.assert_close(
            hip_rel_out.float(), tri_rel_out.float(), atol=2e-2, rtol=2e-2
        )
    else:
        _assert_rel_close(hip_rel_out[:t], tri_rel_out[:t])


@gpu
@pytest.mark.parametrize(
    "hq,d,d_rel,extent,t",
    [
        (1, 128, 16, 256, 4),
        (12, 64, 16, 64, 16),
        (16, 256, 16, 16, 32),
        (48, 128, 16, 1024, 80),  # Inkling 2 Full (HQ=48), fused prefill
        (72, 128, 16, 256, 70),   # HQ > 64 multi-strip path
        (24, 96, 32, 256, 8),     # general D (96) + D_REL=32 split-64
        (24, 384, 48, 512, 32),   # general D (384 > 256) + D_REL=48 split-128
        (40, 32, 64, 128, 72),    # HQ > 32 + D_REL=64 fused prefill
        (8, 16, 16, 1024, 4),     # D=16
    ],
)
@pytest.mark.parametrize("r_only", [False, True])
def test_gpu_general_shapes_and_fp32_scales(hq, d, d_rel, extent, t, r_only):
    """Covers general HQ (1..72), D (16..384), D_REL (16..64), E (16..1024),
    and fp32 q_scale / r_scale."""
    (
        q,
        r,
        qs,
        rs,
        tau,
        rel_proj,
        q_out,
        rel_out,
        seq_idx,
        cu_q,
        seq_lens,
    ) = _make_inputs(
        t,
        hq=hq,
        d=d,
        d_rel=d_rel,
        extent=extent,
        has_tau=True,
        r_only=r_only,
        is_local=True,
        q_scale_dtype=FP32,
        r_scale_dtype=FP32,
        strided_qr=False,
        device="cuda",
        seed=hq * 100 + d + d_rel + extent + t,
    )

    torch.ops.strix.inkling2_qr_rel_bf16(
        q_out,
        rel_out,
        q,
        r,
        qs,
        rs,
        tau,
        None if r_only else rel_proj,
        None if r_only else seq_idx,
        None if r_only else cu_q,
        None if r_only else seq_lens,
        CLIP_THRESHOLD,
        REL_THRESHOLD,
        CLIP_EPS,
        r_only,
    )

    ref_q, ref_rel = _ref_qr_rel(
        q,
        r,
        qs,
        rs,
        tau,
        None if r_only else rel_proj,
        None if r_only else seq_idx,
        None if r_only else cu_q,
        None if r_only else seq_lens,
        r_only=r_only,
    )

    torch.testing.assert_close(q_out.float(), ref_q.float(), atol=2e-2, rtol=2e-2)
    if r_only:
        torch.testing.assert_close(rel_out.float(), ref_rel.float(), atol=2e-2, rtol=2e-2)
    else:
        _assert_rel_close(rel_out[:t], ref_rel)


@gpu
def test_gpu_clip_regimes_and_zero_inputs():
    """Verify exact behavior when sum_sq == 0 (norm=0), norm < threshold
    (unclipped, factor=1.0), and norm >> threshold (active L2 clipping)."""
    (
        q,
        r,
        qs,
        rs,
        tau,
        rel_proj,
        q_out,
        rel_out,
        seq_idx,
        cu_q,
        seq_lens,
    ) = _make_inputs(12, has_tau=True, r_only=False, is_local=True, strided_qr=False, seed=77)
    q[0:4].zero_()
    r[0:4].zero_()
    q[4:8] *= 1e-2  # unclipped
    r[4:8] *= 1e-2
    q[8:12] *= 1e2  # heavily clipped
    r[8:12] *= 1e2

    torch.ops.strix.inkling2_qr_rel_bf16(
        q_out,
        rel_out,
        q,
        r,
        qs,
        rs,
        tau,
        rel_proj,
        seq_idx,
        cu_q,
        seq_lens,
        CLIP_THRESHOLD,
        REL_THRESHOLD,
        CLIP_EPS,
        False,
    )
    ref_q, ref_rel = _ref_qr_rel(
        q, r, qs, rs, tau, rel_proj, seq_idx, cu_q, seq_lens, r_only=False
    )
    assert torch.isfinite(q_out).all()
    assert bool((q_out[0:4] == 0).all())
    torch.testing.assert_close(q_out.float(), ref_q.float(), atol=2e-2, rtol=2e-2)
    _assert_rel_close(rel_out[:12], ref_rel)


@gpu
@pytest.mark.parametrize("t", [1, 8, 32, 128])
@pytest.mark.parametrize("r_only", [False, True])
def test_gpu_cuda_graph(t, r_only):
    (
        q,
        r,
        qs,
        rs,
        tau,
        rel_proj,
        ref_q,
        ref_rel,
        seq_idx,
        cu_q,
        seq_lens,
    ) = _make_inputs(t, has_tau=True, r_only=r_only, is_local=not r_only, seed=900 + t)

    rp = None if r_only else rel_proj
    si = None if r_only else seq_idx
    cu = None if r_only else cu_q
    sl = None if r_only else seq_lens

    torch.ops.strix.inkling2_qr_rel_bf16(
        ref_q, ref_rel, q, r, qs, rs, tau, rp, si, cu, sl,
        CLIP_THRESHOLD, REL_THRESHOLD, CLIP_EPS, r_only,
    )

    got_q = torch.empty_like(ref_q)
    got_rel = torch.empty_like(ref_rel)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        torch.ops.strix.inkling2_qr_rel_bf16(
            got_q, got_rel, q, r, qs, rs, tau, rp, si, cu, sl,
            CLIP_THRESHOLD, REL_THRESHOLD, CLIP_EPS, r_only,
        )
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.inkling2_qr_rel_bf16(
            got_q, got_rel, q, r, qs, rs, tau, rp, si, cu, sl,
            CLIP_THRESHOLD, REL_THRESHOLD, CLIP_EPS, r_only,
        )
    got_q.zero_()
    got_rel.zero_()
    g.replay()
    torch.cuda.synchronize()

    assert _bits_equal(got_q, ref_q)
    assert _bits_equal(got_rel[:t], ref_rel[:t])


@gpu
@pytest.mark.parametrize("r_only", [False, True])
def test_gpu_torch_compile_fullgraph(r_only):
    (
        q,
        r,
        qs,
        rs,
        tau,
        rel_proj,
        ref_q,
        ref_rel,
        seq_idx,
        cu_q,
        seq_lens,
    ) = _make_inputs(16, has_tau=True, r_only=r_only, seed=1234 + int(r_only))

    def fn(q, r, qs, rs, tau, rel_proj, q_out, rel_out, seq_idx, cu_q, seq_lens):
        iqr.qr_clip_rel(
            q,
            r,
            qs,
            rs,
            tau,
            rel_proj,
            q_out,
            rel_out,
            seq_idx,
            cu_q,
            seq_lens,
            clip_threshold=CLIP_THRESHOLD,
            rel_threshold=REL_THRESHOLD,
            clip_eps=CLIP_EPS,
            r_only=r_only,
        )
        return q_out, rel_out

    fn(q, r, qs, rs, tau, rel_proj, ref_q, ref_rel, seq_idx, cu_q, seq_lens)

    compiled = torch.compile(fn, fullgraph=True)
    got_q = torch.empty_like(ref_q)
    got_rel = torch.empty_like(ref_rel)
    compiled(q, r, qs, rs, tau, rel_proj, got_q, got_rel, seq_idx, cu_q, seq_lens)

    assert _bits_equal(got_q, ref_q)
    assert _bits_equal(got_rel[:16], ref_rel[:16])


@gpu
def test_gpu_rejects_bad_inputs():
    (
        q,
        r,
        qs,
        rs,
        tau,
        rel_proj,
        q_out,
        rel_out,
        seq_idx,
        cu_q,
        seq_lens,
    ) = _make_inputs(8, has_tau=True, r_only=False, device="cuda")

    # Missing rel_proj when r_only=False
    with pytest.raises(RuntimeError):
        torch.ops.strix.inkling2_qr_rel_bf16(
            q_out, rel_out, q, r, qs, rs, tau, None, seq_idx, cu_q, seq_lens,
            CLIP_THRESHOLD, REL_THRESHOLD, CLIP_EPS, False,
        )
    # Wrong rel_out shape for r_only=True
    with pytest.raises(RuntimeError):
        torch.ops.strix.inkling2_qr_rel_bf16(
            q_out, rel_out, q, r, qs, rs, tau, None, None, None, None,
            CLIP_THRESHOLD, REL_THRESHOLD, CLIP_EPS, True,
        )
    # Wrong q dtype
    with pytest.raises(RuntimeError):
        torch.ops.strix.inkling2_qr_rel_bf16(
            q_out, rel_out, q.float(), r, qs, rs, tau, rel_proj, seq_idx, cu_q, seq_lens,
            CLIP_THRESHOLD, REL_THRESHOLD, CLIP_EPS, False,
        )
    # Unsupported D_REL (8)
    with pytest.raises(RuntimeError):
        bad_r = torch.zeros(8, 24, 8, dtype=BF16, device="cuda")
        torch.ops.strix.inkling2_qr_rel_bf16(
            q_out, bad_r.clone(), q, bad_r, qs, torch.zeros(24, 8, dtype=BF16, device="cuda"),
            tau, None, None, None, None, CLIP_THRESHOLD, REL_THRESHOLD, CLIP_EPS, True,
        )
