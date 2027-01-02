# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for asymmetric k8v4_per_token_head KV cache:
  - CPU-only layout, stride, alignment, view carving, and attn.py routing tests
    (run without a GPU).
  - GPU parity & accuracy tests (auto-skipped off gfx1151):
      * strix::kv_cache_write_k8v4 bit-exact K parity vs kv_cache_write_i8,
        exact uint4 nibble pack & group-64 fp16 (scale, zero) layout, HND/NHD,
        fused QKV strided inputs, odd-offset narrow loads, int64/int32 slots,
        -1 padding slots, special values, and CUDA-graph capture replay.
      * strix.attn_decode, strix.attn_rows, and strix.attn_prefill numerical
        accuracy vs FP32 reference across head_dim in {64, 128, 256, 512},
        all built GQA ratios, non-aligned seq lengths, paged block boundaries
        (block_size in {16, 32, 64, 528}), split-KV, sliding windows, sinks,
        non-causal draft blocks, and CUDA-graph capture replay.
      * End-to-end kv_cache_write_k8v4 -> attention roundtrip vs unquantized
        BF16 FP32 reference.

    pytest tests/test_kv_k8v4.py -q
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from strix_vllm import attn

try:
    import strix

    HAS_GFX1151 = strix.is_supported_device()
except Exception:
    strix = None
    HAS_GFX1151 = False

gpu_only = pytest.mark.skipif(not HAS_GFX1151, reason="needs gfx1151")

HEAD_DIMS = (64, 128, 256, 512)
BLOCK_SIZES = (16, 32, 64)

# All 10 geometries built in attn_decode_bf16 and attn_prefill_bf16:
# (num_q_heads, num_kv_heads, head_dim)
DECODE_PREFILL_GEOMETRIES = [
    (8, 2, 64),    # GQA 4 (LFM2.5)
    (8, 2, 128),   # GQA 4 (DFlash drafts)
    (16, 2, 128),  # GQA 8 (Flint)
    (32, 2, 128),  # GQA 16 (Muse-Glimmer)
    (4, 2, 256),   # GQA 2 (Gemma-4 sliding)
    (8, 2, 256),   # GQA 4 (Bolt / Gemma-4-E4B sliding)
    (12, 2, 256),  # GQA 6 (Qwen3.8-27B)
    (16, 2, 256),  # GQA 8 (Qwen3.6-35B)
    (8, 2, 512),   # GQA 4 (Bolt / Gemma-4-E4B full)
    (16, 2, 512),  # GQA 8 (Gemma-4 full)
]

# All 4 geometries built in attn_rows_q8:
ROWS_GEOMETRIES = [
    (16, 2, 512),  # GQA 8
    (12, 2, 256),  # GQA 6
    (16, 2, 256),  # GQA 8
    (32, 2, 128),  # GQA 16
]


# ---------------------------------------------------------------------------
# Reference quantize / dequantize & packed cache helpers
# ---------------------------------------------------------------------------


def _alloc_k8v4_cache(
    blocks: int,
    block_size: int,
    heads: int,
    head_dim: int,
    *,
    nhd: bool = False,
    device: str = "cpu",
    fill_random: bool = True,
    seed: int = 0,
    storage_offset_bytes: int = 0,
) -> torch.Tensor:
    """Allocate a packed k8v4 byte cache in logical [B, H, bs, C] shape."""
    c = attn.k8v4_content_bytes(head_dim)
    shape = (blocks, block_size, heads, c) if nhd else (blocks, heads, block_size, c)
    numel = math.prod(shape)
    g = torch.Generator(device=device).manual_seed(seed)
    if fill_random:
        flat = torch.randint(0, 256, (storage_offset_bytes + numel,), generator=g, dtype=torch.uint8, device=device)
    else:
        flat = torch.zeros(storage_offset_bytes + numel, dtype=torch.uint8, device=device)
    raw = flat[storage_offset_bytes:].view(shape)
    return raw.transpose(1, 2) if nhd else raw


def _quantize_k_ref(k_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference symmetric per-(token, head) int8 K quantization."""
    xf = k_bf16.float()
    amax = xf.abs().amax(dim=-1)
    scale = torch.clamp(amax / 127.0, min=1e-6)
    inv = 1.0 / scale.unsqueeze(-1)
    p = xf * inv
    q = torch.where(p >= 0.0, p + 0.5, p - 0.5)
    q = torch.clamp(q, -128.0, 127.0).trunc().to(torch.int8)
    return q, scale.float()


def _quantize_v_ref(v_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference asymmetric group-64 uint4 V quantization matching kv_cache_write_k8v4."""
    *lead, d = v_bf16.shape
    gv = d // 64
    xf = v_bf16.float().reshape(*lead, gv, 64)
    vmin = xf.amin(dim=-1).clamp(-32704.0, 32704.0)
    vmax = xf.amax(dim=-1).clamp(-32704.0, 32704.0)
    z_h = vmin.to(torch.float16)
    zero = z_h.float()
    scale_range = torch.clamp(vmax - zero, min=0.0)
    s_h = (scale_range / 15.0).to(torch.float16)
    scale = s_h.float()
    inv = torch.where(scale > 0.0, 1.0 / scale, torch.zeros_like(scale))
    q = ((xf - zero.unsqueeze(-1)) * inv.unsqueeze(-1) + 0.5).clamp(0.0, 15.0).trunc().to(torch.uint8)
    q = q.reshape(*lead, d)
    packed = (q[..., 0::2] & 0xF) | ((q[..., 1::2] & 0xF) << 4)
    v_meta = torch.stack([s_h, z_h], dim=-1)  # [..., gv, 2] fp16
    return packed, v_meta


def _dequantize_k8v4(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize paged k8v4 cache views to FP32 [B, bs, H, D]."""
    k_f = key_cache.float() * k_scale.float().unsqueeze(-1)
    lo = (value_cache & 0xF).to(torch.float16)
    hi = ((value_cache >> 4) & 0xF).to(torch.float16)
    b, bs, h, half_d = value_cache.shape
    d = half_d * 2
    gv = d // 64
    q_h = torch.stack([lo, hi], dim=-1).reshape(b, bs, h, gv, 64)
    sc = v_scale[..., 0:1]  # fp16
    zp = v_scale[..., 1:2]  # fp16
    v_f = (q_h * sc + zp).reshape(b, bs, h, d).float()
    return k_f, v_f


def _dense_attn_ref(
    q: torch.Tensor,
    k_cache_f32: torch.Tensor,
    v_cache_f32: torch.Tensor,
    cu_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    scale: float,
    window_left: int = -1,
    sinks: torch.Tensor | None = None,
    causal: bool = True,
) -> torch.Tensor:
    """Exact FP32 dense paged attention reference."""
    hq, hkv = q.size(1), k_cache_f32.size(2)
    bs = k_cache_f32.size(1)
    out = torch.empty_like(q, dtype=torch.float32)
    for n in range(cu_q.numel() - 1):
        a, b, kv_len = int(cu_q[n]), int(cu_q[n + 1]), int(seq_lens[n])
        q_len = b - a
        if q_len == 0:
            continue
        pos = torch.arange(kv_len, device=q.device)
        blks = block_table[n, pos // bs].long()
        k = k_cache_f32[blks, pos % bs].repeat_interleave(hq // hkv, dim=1)
        v = v_cache_f32[blks, pos % bs].repeat_interleave(hq // hkv, dim=1)
        qs = q[a:b].float()
        s = torch.einsum("thd,khd->htk", qs, k) * scale
        qpos = kv_len - q_len + torch.arange(q_len, device=q.device)
        dist = qpos[:, None] - pos[None, :]
        hidden = (dist < 0) if causal else torch.zeros_like(dist, dtype=torch.bool)
        if window_left >= 0:
            hidden = hidden | (dist > window_left)
        s = s.masked_fill(hidden[None], float("-inf"))
        if sinks is not None:
            sink = sinks.float()[:, None, None].expand(-1, q_len, 1)
            p = torch.cat([s, sink], dim=-1).softmax(dim=-1)[..., :-1]
        else:
            p = s.softmax(dim=-1)
        out[a:b] = torch.einsum("htk,khd->thd", p, v)
    return out


def _assert_close_rows(out: torch.Tensor, ref: torch.Tensor, rms_tol: float = 0.015, max_tol: float = 0.05):
    assert out.isfinite().all(), "non-finite values in attention output"
    rms = ref.square().mean(-1).sqrt().clamp_min(1e-6)
    err = (out.float() - ref).abs()
    rel_rms = float((err.square().mean(-1).sqrt() / rms).max())
    rel_max = float((err.amax(-1) / rms).max())
    assert rel_rms <= rms_tol and rel_max <= max_tol, (
        f"row error rms={rel_rms:.5f} (tol {rms_tol}), max={rel_max:.5f} (tol {max_tol})"
    )


# ---------------------------------------------------------------------------
# CPU-only tests: layout math, view carving, alignment, and routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d,expected", [(64, 104), (128, 204), (256, 404), (512, 804)])
def test_cpu_content_bytes_and_savings(d, expected):
    assert attn.k8v4_content_bytes(d) == expected
    assert expected % 4 == 0
    int8_bytes = 2 * (d + 4)
    savings = 1.0 - expected / int8_bytes
    assert savings > 0.22, f"expected >22% savings vs int8, got {savings:.3%}"


@pytest.mark.parametrize("d", HEAD_DIMS)
@pytest.mark.parametrize("bs", [16, 32, 64, 528])
@pytest.mark.parametrize("nhd", [False, True])
@pytest.mark.parametrize("off", [0, 16])
def test_cpu_k8v4_views_disjoint_and_aligned(d, bs, nhd, off):
    blocks, hkv = 3, 2
    kv = _alloc_k8v4_cache(blocks, bs, hkv, d, nhd=nhd, device="cpu", fill_random=False, storage_offset_bytes=off)
    kc, vc, ks, vs = attn.k8v4_kv_views(kv, d)
    assert kc.shape == (blocks, bs, hkv, d) and kc.dtype == torch.int8
    assert vc.shape == (blocks, bs, hkv, d // 2) and vc.dtype == torch.uint8
    assert ks.shape == (blocks, bs, hkv) and ks.dtype == torch.float32
    assert vs.shape == (blocks, bs, hkv, d // 64, 2) and vs.dtype == torch.float16
    assert kc.stride(3) == 1 and vc.stride(3) == 1
    assert vs.stride(4) == 1 and vs.stride(3) == 2
    assert all(s % 4 == 0 for s in kc.stride()[:3])
    assert all(s % 4 == 0 for s in vc.stride()[:3])
    assert all(s % 2 == 0 for s in vs.stride()[:3])
    assert (kc.data_ptr() % 4 == 0) and (vc.data_ptr() % 4 == 0)
    assert (ks.data_ptr() % 4 == 0) and (vs.data_ptr() % 4 == 0)

    # Write distinct sentinels into each view and verify zero overlap!
    kc.fill_(11)
    ks.fill_(3.25)
    vc.fill_(0xA5)
    vs[..., 0].fill_(0.5)
    vs[..., 1].fill_(-1.25)
    assert (kc == 11).all()
    assert (ks == 3.25).all()
    assert (vc == 0xA5).all()
    assert (vs[..., 0] == 0.5).all()
    assert (vs[..., 1] == -1.25).all()


def test_cpu_k8v4_write_gates(monkeypatch):
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    for d in HEAD_DIMS:
        assert attn.kv_write_k8v4_ok(True, True, d)
        key = torch.zeros(4, 2, d, dtype=torch.bfloat16)
        val = torch.zeros(4, 2, d, dtype=torch.bfloat16)
        kv_u8 = _alloc_k8v4_cache(2, 16, 2, d, fill_random=False)
        slots = torch.arange(4, dtype=torch.int64)
        assert attn.kv_write_k8v4_call_ok(key, val, kv_u8, slots)
        assert attn.kv_write_k8v4_call_ok(key, val, kv_u8.view(torch.int8), slots.int())
        assert not attn.kv_write_k8v4_call_ok(key.half(), val.half(), kv_u8, slots)
        assert not attn.kv_write_k8v4_call_ok(key, val, kv_u8, slots[:3])
    assert not attn.kv_write_k8v4_ok(False, True, 256)
    assert not attn.kv_write_k8v4_ok(True, False, 256)
    assert not attn.kv_write_k8v4_ok(True, True, 96)
    monkeypatch.setenv("STRIX_DISABLE", "kv_write")
    assert not attn.kv_write_k8v4_ok(True, True, 256)


def test_cpu_k8v4_routing(monkeypatch):
    path = Path(__file__).parents[1] / "csrc" / "registry" / "kernels.py"
    spec = importlib.util.spec_from_file_location("_k8v4_route_reg", path)
    reg = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reg
    spec.loader.exec_module(reg)
    monkeypatch.setitem(sys.modules, "strix", SimpleNamespace(geometries=reg.geometries))
    monkeypatch.delenv("STRIX_DISABLE", raising=False)

    # Gemma-4 full (D=512, GQA=8): rows for 1..8, verify for 9..16, prefill for >=64
    k512 = attn.layer_kernels(512, 8, sinks=False, window=False)
    assert "k8v4" in k512.decode and "k8v4" in k512.verify and k512.rows and k512.prefill
    assert attn.route(k512, 1, 1, "k8v4", 131072, -1, 4)[0] == "rows"
    assert attn.route(k512, 8, 1, "k8v4", 131072, -1, 4)[0] == "rows"
    assert attn.route(k512, 12, 1, "k8v4", 131072, -1, 4)[0] == "verify"
    assert attn.route(k512, 128, 1, "k8v4", 131072, -1, 4)[0] == "prefill"

    # Qwen3.6-35B (D=256, GQA=8): decode at 1, rows at 2..8, prefill at >=64
    k256 = attn.layer_kernels(256, 8, sinks=False, window=False)
    assert attn.route(k256, 1, 1, "k8v4", 131072, -1, 2)[0] == "decode"
    assert attn.route(k256, 4, 1, "k8v4", 131072, -1, 2)[0] == "rows"
    assert attn.route(k256, 128, 1, "k8v4", 131072, -1, 2)[0] == "prefill"

    # Flint (D=128, GQA=8, sinks=True, window=True)
    k128 = attn.layer_kernels(128, 8, sinks=True, window=True)
    assert "k8v4" in k128.decode and "k8v4" in k128.verify
    assert attn.route(k128, 1, 1, "k8v4", 131072, 512, 4)[0] == "decode"
    assert attn.route(k128, 4, 1, "k8v4", 131072, 512, 4)[0] == "verify"

    # LFM2.5 (D=64, GQA=4)
    k64 = attn.layer_kernels(64, 4, sinks=False, window=False)
    assert "k8v4" in k64.decode and "k8v4" in k64.verify
    assert attn.route(k64, 1, 1, "k8v4", 131072, -1, 8)[0] == "decode"
    assert attn.route(k64, 5, 1, "k8v4", 131072, -1, 8)[0] == "verify"


# ---------------------------------------------------------------------------
# GPU tests: kv_cache_write_k8v4
# ---------------------------------------------------------------------------


def _make_kv_inputs(tokens: int, heads: int, d: int, seed: int, fused: bool = True):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if not fused:
        k = (torch.randn(tokens, heads, d, generator=g, device="cuda") * 2.5).bfloat16()
        v = (torch.randn(tokens, heads, d, generator=g, device="cuda") * 2.0 + 0.7).bfloat16()
        return k, v
    hq = 4 * heads
    qkv = (torch.randn(tokens, (hq + 2 * heads) * d, generator=g, device="cuda") * 2.0).bfloat16()
    k = qkv[:, hq * d : (hq + heads) * d].view(tokens, heads, d)
    v = qkv[:, (hq + heads) * d :].view(tokens, heads, d)
    return k, v


def _make_slots(tokens: int, blocks: int, block_size: int, pad_every: int, dtype, seed: int):
    g = torch.Generator().manual_seed(seed)
    slots = torch.randperm(blocks * block_size, generator=g)[:tokens]
    if pad_every:
        slots[::pad_every] = -1
    return slots.to(dtype).cuda()


@gpu_only
@pytest.mark.parametrize("d", HEAD_DIMS)
@pytest.mark.parametrize("bs", BLOCK_SIZES)
@pytest.mark.parametrize("nhd", [False, True])
@pytest.mark.parametrize("tokens", [1, 7, 131])
def test_gpu_kv_write_k8v4_exact_layout(d, bs, nhd, tokens):
    heads = 2
    blocks = max(8, (tokens + bs - 1) // bs + 3)
    key, value = _make_kv_inputs(tokens, heads, d, seed=d * 13 + tokens + bs)
    slots = _make_slots(tokens, blocks, bs, pad_every=5 if tokens > 1 else 0, dtype=torch.int64, seed=d + bs)

    kv = _alloc_k8v4_cache(blocks, bs, heads, d, nhd=nhd, device="cuda", seed=42)
    before = kv.clone()
    kc, vc, ks, vs = attn.k8v4_kv_views(kv, d)

    torch.ops.strix.kv_cache_write_k8v4(key, value, kc, vc, ks, vs, slots)
    torch.cuda.synchronize()

    k_ref, ks_ref = _quantize_k_ref(key)
    v_ref, vs_ref = _quantize_v_ref(value)

    # Also verify K is bit-exact with kv_cache_write_i8!
    kc_i8 = torch.zeros_like(kc)
    vc_i8 = torch.zeros_like(kc)
    ks_i8 = torch.zeros_like(ks)
    vs_i8 = torch.zeros_like(ks)
    torch.ops.strix.kv_cache_write_i8(key, value, kc_i8, vc_i8, ks_i8, vs_i8, slots)
    torch.cuda.synchronize()

    written_slots = set()
    for t in range(tokens):
        s = int(slots[t])
        if s < 0:
            continue
        written_slots.add(s)
        blk, off = divmod(s, bs)
        assert torch.equal(kc[blk, off], kc_i8[blk, off]), f"K int8 mismatch vs kv_cache_write_i8 at t={t}"
        assert torch.equal(ks[blk, off], ks_i8[blk, off]), f"K scale mismatch vs kv_cache_write_i8 at t={t}"
        # K is already bit-exact vs kv_cache_write_i8 above; allow +-1 ULP FMA tie vs PyTorch mul+add ref
        assert int((kc[blk, off].to(torch.int16) - k_ref[t].to(torch.int16)).abs().max()) <= 1, (
            f"K int8 mismatch vs ref at t={t}"
        )
        assert torch.allclose(ks[blk, off], ks_ref[t], rtol=1e-6, atol=1e-7)
        assert torch.equal(vs[blk, off], vs_ref[t]), f"V meta mismatch at t={t}"
        # Allow +-1 ULP tie differences on exact .5 boundary, verify max nibble diff <= 1
        lo_got = (vc[blk, off] & 0xF).to(torch.int16)
        hi_got = ((vc[blk, off] >> 4) & 0xF).to(torch.int16)
        lo_ref = (v_ref[t] & 0xF).to(torch.int16)
        hi_ref = ((v_ref[t] >> 4) & 0xF).to(torch.int16)
        assert int((lo_got - lo_ref).abs().max()) <= 1
        assert int((hi_got - hi_ref).abs().max()) <= 1

    # Verify untouched slots were not corrupted!
    kc_b, vc_b, ks_b, vs_b = attn.k8v4_kv_views(before, d)
    for blk in range(blocks):
        for off in range(bs):
            if blk * bs + off not in written_slots:
                assert torch.equal(kc[blk, off], kc_b[blk, off])
                assert torch.equal(vc[blk, off], vc_b[blk, off])
                assert torch.equal(ks[blk, off].view(torch.uint32), ks_b[blk, off].view(torch.uint32))
                assert torch.equal(vs[blk, off].view(torch.uint16), vs_b[blk, off].view(torch.uint16))


@gpu_only
@pytest.mark.parametrize("d", HEAD_DIMS)
def test_gpu_kv_write_k8v4_special_values_and_narrow_loads(d):
    heads, tokens = 2, 6
    base_k = torch.zeros(tokens * heads * d + 1, dtype=torch.bfloat16, device="cuda")
    base_v = torch.zeros(tokens * heads * d + 1, dtype=torch.bfloat16, device="cuda")
    # 1-element offset exercises the narrow 2-byte load path.
    key = base_k[1:].view(tokens, heads, d)
    value = base_v[1:].view(tokens, heads, d)
    # Token 0: all zeros; Token 1: constant non-zero (scale=0, zero=c);
    # Token 2: asymmetric positive-only range; Token 3: extreme values (> 65504);
    # Token 4: subnormals and -0.0; Token 5: random normal.
    value[1].fill_(3.75)
    value[2] = torch.linspace(10.0, 25.0, d, device="cuda").bfloat16().expand(heads, d)
    value[3] = (torch.randn(heads, d, device="cuda") * 1e6).bfloat16()
    key[3] = (torch.randn(heads, d, device="cuda") * 1e20).bfloat16()
    value[4] = -0.0
    value[4, :, 3] = 1e-6
    key[5] = torch.randn(heads, d, device="cuda").bfloat16()
    value[5] = torch.randn(heads, d, device="cuda").bfloat16()

    slots = torch.tensor([0, 3, -1, 7, 15, 21], dtype=torch.int32, device="cuda")
    kv = _alloc_k8v4_cache(4, 16, heads, d, nhd=True, device="cuda", seed=9)
    kc, vc, ks, vs = attn.k8v4_kv_views(kv, d)
    torch.ops.strix.kv_cache_write_k8v4(key, value, kc, vc, ks, vs, slots)
    torch.cuda.synchronize()

    k_dq, v_dq = _dequantize_k8v4(kc, vc, ks, vs)
    # Token 0 (slot 0): all zeros
    assert (v_dq[0, 0] == 0.0).all()
    assert torch.isfinite(k_dq[0, 0]).all()
    # Token 1 (slot 3): constant 3.75 reconstructed exactly
    assert torch.allclose(v_dq[0, 3], torch.full_like(v_dq[0, 3], 3.75), atol=1e-3)
    # Token 3 (slot 7): clamped cleanly, finite everywhere
    assert torch.isfinite(v_dq[0, 7]).all()
    assert torch.isfinite(vs[0, 7]).all()
    # Token 4 (slot 15): finite everywhere
    assert torch.isfinite(v_dq[0, 15]).all()


@gpu_only
@pytest.mark.parametrize("d", [128, 256, 512])
def test_gpu_kv_write_k8v4_graph_replay(d):
    tokens, heads, blocks, bs = 8, 2, 16, 16
    key, value = _make_kv_inputs(tokens, heads, d, seed=101)
    slots = _make_slots(tokens, blocks, bs, pad_every=3, dtype=torch.int64, seed=101)
    kv = _alloc_k8v4_cache(blocks, bs, heads, d, nhd=False, device="cuda", seed=7)
    kc, vc, ks, vs = attn.k8v4_kv_views(kv, d)

    def run():
        torch.ops.strix.kv_cache_write_k8v4(key, value, kc, vc, ks, vs, slots)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    for seed in (102, 103):
        k2, v2 = _make_kv_inputs(tokens, heads, d, seed=seed)
        s2 = _make_slots(tokens, blocks, bs, pad_every=2, dtype=torch.int64, seed=seed)
        key.copy_(k2)
        value.copy_(v2)
        slots.copy_(s2)
        graph.replay()
        torch.cuda.synchronize()
        _, vs_ref = _quantize_v_ref(v2)
        for t in range(tokens):
            sl = int(s2[t])
            if sl >= 0:
                blk, off = divmod(sl, bs)
                assert torch.equal(vs[blk, off], vs_ref[t])


# ---------------------------------------------------------------------------
# GPU tests: attn_decode, attn_rows, attn_prefill on k8v4 KV
# ---------------------------------------------------------------------------


def _build_k8v4_case(
    q_lens: list[int],
    ctx_lens: list[int],
    hq: int,
    hkv: int,
    d: int,
    block_size: int,
    *,
    nhd: bool = True,
    seed: int = 0,
):
    """Populate a paged k8v4 cache via kv_cache_write_k8v4 and return inputs + FP32 dequant K/V."""
    torch.manual_seed(seed)
    seq_lens = [q + c for q, c in zip(q_lens, ctx_lens)]
    nblk = [(s + block_size - 1) // block_size for s in seq_lens]
    total_blocks = sum(nblk) + 4
    kv = _alloc_k8v4_cache(total_blocks, block_size, hkv, d, nhd=nhd, device="cuda", seed=seed + 1)
    kc, vc, ks, vs = attn.k8v4_kv_views(kv, d)

    perm = torch.randperm(total_blocks, device="cuda")
    table = torch.zeros(len(q_lens), max(nblk), dtype=torch.int32, device="cuda")
    used = 0
    all_slots = []
    all_k_bf16 = []
    all_v_bf16 = []
    for i, (nb, slen) in enumerate(zip(nblk, seq_lens)):
        blks = perm[used : used + nb]
        table[i, :nb] = blks.to(torch.int32)
        used += nb
        pos = torch.arange(slen, device="cuda")
        slots = blks[pos // block_size].long() * block_size + (pos % block_size)
        all_slots.append(slots)
        all_k_bf16.append((torch.randn(slen, hkv, d, device="cuda") * 1.5).bfloat16())
        all_v_bf16.append((torch.randn(slen, hkv, d, device="cuda") * 1.2 + 0.3).bfloat16())

    k_cat = torch.cat(all_k_bf16, dim=0)
    v_cat = torch.cat(all_v_bf16, dim=0)
    slot_cat = torch.cat(all_slots, dim=0)
    torch.ops.strix.kv_cache_write_k8v4(k_cat, v_cat, kc, vc, ks, vs, slot_cat)
    torch.cuda.synchronize()

    k_f32, v_f32 = _dequantize_k8v4(kc, vc, ks, vs)
    # Also build unquantized BF16 cache for end-to-end quantization error check
    k_raw = torch.zeros(total_blocks, block_size, hkv, d, dtype=torch.float32, device="cuda")
    v_raw = torch.zeros_like(k_raw)
    k_raw[slot_cat // block_size, slot_cat % block_size] = k_cat.float()
    v_raw[slot_cat // block_size, slot_cat % block_size] = v_cat.float()

    t_q = sum(q_lens)
    q = (torch.randn(t_q, hq, d, device="cuda") * 0.8).bfloat16()
    cu = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
    sl = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    scale = 1.0 / math.sqrt(d)
    return SimpleNamespace(
        q=q, kc=kc, vc=vc, ks=ks, vs=vs, cu=cu, seq_lens=sl, table=table,
        scale=scale, k_f32=k_f32, v_f32=v_f32, k_raw=k_raw, v_raw=v_raw,
    )


@gpu_only
@pytest.mark.parametrize("hq,hkv,d", DECODE_PREFILL_GEOMETRIES)
@pytest.mark.parametrize("block_size", [16, 32, 64])
def test_gpu_attn_decode_k8v4(hq, hkv, d, block_size):
    c = _build_k8v4_case([1, 1, 1], [19, 137, 513], hq, hkv, d, block_size, seed=d + hq + block_size)
    ref = _dense_attn_ref(c.q, c.k_f32, c.v_f32, c.cu, c.seq_lens, c.table, c.scale)
    for num_splits in (1, 4, 16):
        out = torch.full_like(c.q, float("nan"))
        strix.attn_decode(
            out, c.q, c.kc, c.vc, c.seq_lens, c.table, c.scale,
            num_splits, -1, c.ks, c.vs, None,
        )
        torch.cuda.synchronize()
        _assert_close_rows(out, ref)


@gpu_only
def test_gpu_attn_decode_k8v4_window_and_sinks():
    # Flint geometry (128, GQA 8) supports both sliding window and sinks.
    c = _build_k8v4_case([1, 1], [700, 120], 16, 2, 128, 32, seed=77)
    sinks = torch.randn(16, dtype=torch.float32, device="cuda") * 0.5
    for window_left in (-1, 127):
        ref = _dense_attn_ref(c.q, c.k_f32, c.v_f32, c.cu, c.seq_lens, c.table, c.scale, window_left, sinks)
        for splits in (1, 8):
            out = torch.full_like(c.q, float("nan"))
            strix.attn_decode(
                out, c.q, c.kc, c.vc, c.seq_lens, c.table, c.scale,
                splits, window_left, c.ks, c.vs, sinks,
            )
            torch.cuda.synchronize()
            _assert_close_rows(out, ref)


@gpu_only
@pytest.mark.parametrize("hq,hkv,d", ROWS_GEOMETRIES)
@pytest.mark.parametrize("q_lens", [[1, 1], [2, 2], [4, 4], [8, 8], [1, 7, 3]])
def test_gpu_attn_rows_k8v4(hq, hkv, d, q_lens):
    ctx = [317, 45, 709][: len(q_lens)]
    c = _build_k8v4_case(q_lens, ctx, hq, hkv, d, 32, seed=d + sum(q_lens))
    ref = _dense_attn_ref(c.q, c.k_f32, c.v_f32, c.cu, c.seq_lens, c.table, c.scale)
    for splits, split_keys in ((1, 0), (8, 0), (16, 128)):
        out = torch.full_like(c.q, float("nan"))
        strix.attn_rows(
            out, c.q, c.kc, c.vc, c.ks, c.vs, c.cu, c.seq_lens, c.table,
            c.scale, max(q_lens), splits, split_keys, -1,
        )
        torch.cuda.synchronize()
        _assert_close_rows(out, ref)


@gpu_only
@pytest.mark.parametrize("hq,hkv,d", DECODE_PREFILL_GEOMETRIES)
@pytest.mark.parametrize("block_size", [16, 64])
def test_gpu_attn_prefill_and_verify_k8v4(hq, hkv, d, block_size):
    # Unsplit prefill with ragged non-aligned query and context lengths.
    c = _build_k8v4_case([73, 19], [111, 0], hq, hkv, d, block_size, seed=d * 3 + hq + block_size)
    ref = _dense_attn_ref(c.q, c.k_f32, c.v_f32, c.cu, c.seq_lens, c.table, c.scale)
    out = torch.full_like(c.q, float("nan"))
    strix.attn_prefill(
        out, c.q, c.kc, c.vc, c.cu, c.seq_lens, c.table, c.scale,
        1, -1, c.ks, c.vs, None, 0, 0,
    )
    torch.cuda.synchronize()
    _assert_close_rows(out, ref)

    # Split-KV verify (4 queries/seq, non-aligned context).
    cv = _build_k8v4_case([4, 4], [271, 63], hq, hkv, d, block_size, seed=d * 5 + hq)
    ref_v = _dense_attn_ref(cv.q, cv.k_f32, cv.v_f32, cv.cu, cv.seq_lens, cv.table, cv.scale)
    out_v = torch.full_like(cv.q, float("nan"))
    strix.attn_prefill(
        out_v, cv.q, cv.kc, cv.vc, cv.cu, cv.seq_lens, cv.table, cv.scale,
        8, -1, cv.ks, cv.vs, None, 64, 0,
    )
    torch.cuda.synchronize()
    _assert_close_rows(out_v, ref_v)


@gpu_only
@pytest.mark.parametrize("hq,hkv,d", [(16, 2, 256), (16, 2, 512), (16, 2, 128)])
def test_gpu_k8v4_end_to_end_quant_quality(hq, hkv, d):
    """End-to-end kv_cache_write_k8v4 -> attention vs unquantized BF16 reference."""
    c = _build_k8v4_case([1], [512], hq, hkv, d, 32, seed=999 + d)
    ref_bf16 = _dense_attn_ref(c.q, c.k_raw, c.v_raw, c.cu, c.seq_lens, c.table, c.scale)
    out = torch.empty_like(c.q)
    strix.attn_decode(out, c.q, c.kc, c.vc, c.seq_lens, c.table, c.scale, 8, -1, c.ks, c.vs, None)
    torch.cuda.synchronize()
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref_bf16.flatten(), dim=0)
    assert float(cos) > 0.99, f"k8v4 end-to-end cosine similarity too low: {float(cos):.5f}"


@gpu_only
@pytest.mark.parametrize("hq,hkv,d", [(16, 2, 256), (16, 2, 512)])
def test_gpu_k8v4_attention_graph_replay(hq, hkv, d):
    c = _build_k8v4_case([1], [512], hq, hkv, d, 32, seed=321 + d)
    out_dec = torch.full_like(c.q, float("nan"))
    out_row = torch.full_like(c.q, float("nan"))

    def run_dec():
        strix.attn_decode(out_dec, c.q, c.kc, c.vc, c.seq_lens, c.table, c.scale, 8, -1, c.ks, c.vs, None)

    def run_row():
        strix.attn_rows(out_row, c.q, c.kc, c.vc, c.ks, c.vs, c.cu, c.seq_lens, c.table, c.scale, 1, 8, 64, -1)

    run_dec()
    run_row()
    torch.cuda.synchronize()

    g_dec = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dec):
        run_dec()
    g_row = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_row):
        run_row()

    for slen in (37, 255, 512):
        c.seq_lens.fill_(slen)
        out_dec.fill_(float("nan"))
        out_row.fill_(float("nan"))
        g_dec.replay()
        g_row.replay()
        torch.cuda.synchronize()
        ref = _dense_attn_ref(c.q, c.k_f32, c.v_f32, c.cu, c.seq_lens, c.table, c.scale)
        _assert_close_rows(out_dec, ref)
        _assert_close_rows(out_row, ref)
