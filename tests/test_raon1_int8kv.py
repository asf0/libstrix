# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini's int8_per_token_head MLA KV cache: the strix-vllm fork's
write, context gather and Triton decode, and `strix::mla_decode_bf16` on the
int8 rows, against an fp64 reference:

- the row layout: [kv_c int8 512 | k_pe int8 64 | kv_c scale | k_pe scale]
  (584 bytes; `MLACommonBackend.customize_spec`'s page, TRITON_MLA's
  supported dtypes, the hybrid page of the block-size alignment);
- the write (`mla_int8_per_token_head.concat_and_cache_mla`): bytes and
  scales against a torch quantizer (absmax / 127 per part, round half away
  from zero), padding slots skipped;
- the context gather of chunked prefill (`gather_and_dequant_cache`):
  requests with starts, against the torch dequantization (bitwise);
- the fork's Triton decode (`decode_attention_fwd(kv_scale_inline=True)`,
  the TritonMLAImpl.forward_mqa launch) and `mla_decode` (strix) on the same
  int8 cache: decode and causal verify rows, a padded page, against fp64 on
  the dequantized cache (strix no worse than the fork, 25 % margin for the
  sum order as in test_raon1_decode.py), LSE, rows with no key, segment
  invariance, batch independence, and the quantization error against fp64 on
  the bf16 cache it came from;
- the plugin's forward_mqa routing for an int8_per_token_head impl.

STRIX_MLA_DECODE_LIB=<side library from bench/model/hot_hip_build.py> runs
the strix tests on that library's mla_decode_bf16 (an image whose _C.so
predates the int8 path).

    bench/container/run.sh python -m pytest tests/test_raon1_int8kv.py -q -s
"""

from __future__ import annotations

import pytest
import strix
import test_raon1_decode as D
import torch

gpu = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")
needs_mla_op = D.needs_mla_op

LAT, ROPE, HEADS, SCALE = D.MLA_LAT, D.MLA_ROPE, D.MLA_HEADS, D.MLA_SCALE
ROW = LAT + ROPE + 8


def _fork_int8():
    try:
        from vllm.v1.attention.ops import mla_int8_per_token_head as m
    except ImportError:
        pytest.skip("strix-vllm fork without the int8_per_token_head MLA cache")
    return m


# ------------------------------------------------------------- reference


def _quantize(x: torch.Tensor, scale: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The per-token-head write's int8 quantization of rows x [..., D]: (int8,
    fp32 scale [...]). scale: use these scales (the kernel's own) instead."""
    xf = x.float()
    if scale is None:
        scale = (xf.abs().amax(-1) / 127.0).clamp_min(1e-6)
    q = xf * (1.0 / scale).unsqueeze(-1)
    q = torch.where(q >= 0, q + 0.5, q - 0.5).clamp(-128, 127).to(torch.int8)
    return q, scale


def _pack(kv: torch.Tensor) -> torch.Tensor:
    """bf16 rows [..., 576] -> int8_per_token_head rows [..., 584]."""
    c, sc = _quantize(kv[..., :LAT])
    pe, spe = _quantize(kv[..., LAT:])
    scales = torch.stack([sc, spe], -1).contiguous().view(torch.int8)
    return torch.cat([c, pe, scales], -1)


def _unpack(rows: torch.Tensor) -> torch.Tensor:
    """int8_per_token_head rows [..., 584] -> their fp64 values [..., 576]."""
    scales = rows[..., LAT + ROPE :].contiguous().view(torch.float32).double()
    c = rows[..., :LAT].double() * scales[..., :1]
    pe = rows[..., LAT : LAT + ROPE].double() * scales[..., 1:]
    return torch.cat([c, pe], -1)


def _kernel_keys(rows: torch.Tensor) -> torch.Tensor:
    """The keys strix mla_decode_bf16 scores against, fp64 [..., 576]: the
    int8 latent is exact in bf16 and its scale is applied in fp32 to the
    score; k_pe is brought to the latent's units in bf16, bf16(pe * (s_pe /
    s_lat)), so the pe part carries one bf16 rounding."""
    scales = rows[..., LAT + ROPE :].contiguous().view(torch.float32)
    sc, spe = scales[..., :1], scales[..., 1:]
    c = rows[..., :LAT].double() * sc.double()
    pe = (rows[..., LAT : LAT + ROPE].float() * (spe / sc)).bfloat16().double() * sc.double()
    return torch.cat([c, pe], -1)


def _int8_case(lens, qlen, block_size, seed, pad_page=0):
    """test_raon1_decode's case with the cache packed to int8 rows; k_pe at a
    different range than the latent. pad_page: extra bytes between blocks (a
    padded hybrid page)."""
    q_nope, q_pe, kv, table, seq_lens = D._mla_case(lens, qlen, block_size, seed)
    kv = kv.float()
    kv[..., LAT:] *= 6.0  # raw k_pe: wider than the RMS-normed latent
    kv = kv.bfloat16()
    rows = _pack(kv)
    if pad_page:
        nb = rows.shape[0]
        page = block_size * ROW + pad_page
        flat = torch.zeros(nb * page, dtype=torch.int8, device="cuda")
        cache = flat.as_strided((nb, block_size, ROW), (page, ROW, 1))
        cache.copy_(rows)
    else:
        cache = rows
    return q_nope, q_pe, kv, cache, table, seq_lens


def _fork_decode(q_nope, q_pe, cache, table, seq_lens, qlen, causal, splits):
    """TritonMLAImpl.forward_mqa's launch on the int8 cache."""
    from vllm.v1.attention.ops.triton_decode_attention import decode_attention_fwd

    q = torch.cat([q_nope, q_pe], -1)
    rows, heads = q.shape[:2]
    o = torch.zeros(rows, heads, LAT, dtype=q.dtype, device=q.device)
    lse = torch.zeros(rows, heads, dtype=torch.float32, device=q.device)
    logits = torch.empty(rows, heads, splits, LAT + 1, dtype=torch.float32, device=q.device)
    bt, sl = table, seq_lens
    if qlen > 1:
        bt = table.repeat_interleave(qlen, 0)
        if causal:
            off = torch.arange(1 - qlen, 1, device=sl.device, dtype=sl.dtype)
            sl = (seq_lens.unsqueeze(1) + off).flatten().clamp(min=0)
        else:
            sl = seq_lens.repeat_interleave(qlen)
    k = cache[..., : LAT + ROPE].unsqueeze(2)
    decode_attention_fwd(
        q, k, k[..., :LAT], o, lse, bt, sl, logits, splits, SCALE, cache.shape[1],
        is_mla=True, kv_scale_inline=True,
    )
    return o


# ------------------------------------------------------------- layout


def test_int8_mla_page_layout():
    """584 bytes a token: the per-token-head page MLACommonBackend sizes,
    TRITON_MLA takes the dtype, the fork's row helpers agree."""
    m = _fork_int8()
    from vllm.v1.attention.backends.mla.triton_mla import TritonMLABackend
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, get_kv_quant_mode

    assert "int8_per_token_head" in TritonMLABackend.supported_kv_cache_dtypes
    spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=LAT + ROPE,
        dtype=torch.int8,
        cache_dtype_str="int8_per_token_head",
        kv_quant_mode=get_kv_quant_mode("int8_per_token_head"),
    )
    spec = TritonMLABackend.customize_spec(spec)
    assert spec.page_size_bytes == 16 * ROW
    assert m.row_bytes(LAT + ROPE) == ROW
    rows = torch.arange(2 * 16 * ROW, dtype=torch.int32).to(torch.int8).view(2, 16, ROW)
    c, pe, sc, spe = m.kv_views(rows, LAT)
    assert c.shape == (2, 16, 1, LAT) and pe.shape == (2, 16, 1, ROPE)
    assert sc.shape == (2, 16, 1) and sc.dtype == torch.float32
    assert torch.equal(
        sc.contiguous().view(torch.int8).view(2, 16, 4), rows[..., LAT + ROPE : LAT + ROPE + 4]
    )
    assert torch.equal(spe.contiguous().view(torch.int8).view(2, 16, 4), rows[..., -4:])


# ------------------------------------------------------------- write / gather


@gpu
def test_int8_write():
    """Bytes and scales of the fork's write against the torch quantizer;
    slot -1 (padding) writes nothing."""
    m = _fork_int8()
    g = torch.Generator(device="cuda").manual_seed(1)
    tokens, block_size, nblocks = 300, 32, 12
    kv_c = torch.randn(tokens, LAT, device="cuda", generator=g).bfloat16()
    k_pe = (torch.randn(tokens, 1, ROPE, device="cuda", generator=g) * 5).bfloat16()
    kv_c[7] = 0  # an all-zero latent: the scale floor
    slots = torch.randperm(nblocks * block_size, device="cuda")[:tokens]
    slots[11] = -1
    cache = torch.full((nblocks, block_size, ROW), 99, dtype=torch.int8, device="cuda")
    # The fork passes a strided k_pe (a split of the fused projection).
    fused = torch.cat([kv_c, k_pe[:, 0]], -1)
    m.concat_and_cache_mla(fused[:, :LAT], fused[:, LAT:].unsqueeze(1), cache, slots)
    flat = cache.view(-1, ROW)
    keep = slots >= 0
    # The kernel's fp32 absmax / 127 can be 1 ulp off torch's (Triton
    # division): scales to 1 ulp, then the ints exactly from its own scales.
    got = flat[slots[keep].long()]
    src = torch.cat([kv_c, k_pe[:, 0]], -1)[keep]
    ref = _pack(src)
    got_s = got[:, LAT + ROPE :].contiguous().view(torch.float32)
    ref_s = ref[:, LAT + ROPE :].contiguous().view(torch.float32)
    torch.testing.assert_close(got_s, ref_s, rtol=1.2e-7, atol=0)
    c, _ = _quantize(src[:, :LAT], got_s[:, 0])
    pe, _ = _quantize(src[:, LAT:], got_s[:, 1])
    assert torch.equal(got[:, :LAT], c) and torch.equal(got[:, LAT : LAT + ROPE], pe)
    untouched = torch.ones(flat.shape[0], dtype=torch.bool, device="cuda")
    untouched[slots[keep].long()] = False
    assert bool((flat[untouched] == 99).all())
    s = flat[slots[7].long(), LAT + ROPE :].contiguous().view(torch.float32)
    assert float(s[0]) == pytest.approx(1e-6) and bool((flat[slots[7].long(), :LAT] == 0).all())


@gpu
def test_int8_context_gather():
    """The chunked-prefill gather: request r's rows starts[r] + i into
    dst[cu[r] + i], dequantized to bf16 (bitwise against torch)."""
    m = _fork_int8()
    g = torch.Generator(device="cuda").manual_seed(2)
    block_size, nblocks = 16, 40
    kv = torch.randn(nblocks, block_size, LAT + ROPE, device="cuda", generator=g)
    kv[..., LAT:] *= 4
    cache = _pack(kv.bfloat16())
    perm = torch.randperm(nblocks)
    table = perm[: 3 * 12].view(3, 12).int().cuda()
    starts = torch.tensor([0, 37, 130], dtype=torch.int32, device="cuda")
    lens = [50, 9, 61]
    cu = torch.tensor([0, 50, 59, 120], dtype=torch.int32, device="cuda")
    t2s = torch.repeat_interleave(torch.arange(3, device="cuda"), torch.tensor(lens, device="cuda")).int()
    dst = torch.zeros(128, LAT + ROPE, dtype=torch.bfloat16, device="cuda")
    m.gather_and_dequant_cache(cache, dst, table, cu, t2s, 120, LAT, starts)
    vals = _unpack(cache).float()  # the kernel's fp32 product, then bf16
    for r, n in enumerate(lens):
        pos = int(starts[r]) + torch.arange(n, device="cuda")
        blk = table[r, pos // block_size].long()
        ref = vals[blk, pos % block_size].bfloat16()
        assert torch.equal(dst[int(cu[r]) : int(cu[r]) + n], ref), r
    assert bool((dst[120:] == 0).all())


# ------------------------------------------------------------- decode

CASES = [
    ([1], 1, 16, 1, 0),  # a single key
    ([37], 1, 16, 4, 0),  # a partial last step, segments past the end
    ([2048], 1, 64, 16, 0),
    ([5000, 130, 777, 2048], 1, 32, 20, 0),
    ([3000, 700], 1, 32, 12, 96),  # a padded page (block stride > rows)
    ([2052], 4, 64, 20, 0),  # verify: 160 rows, 32-row workgroups per segment
    ([1000], 2, 64, 8, 0),
    ([777, 64], 3, 32, 6, 0),
    ([300, 4100, 900, 50], 4, 16, 10, 0),  # verify of 4 requests: the 32-row tile
    ([8192, 9], 8, 528, 5, 0),  # qlen 8, a hybrid-sized block
    ([3], 4, 16, 2, 0),  # causal rows with no key at all
]


@gpu
@needs_mla_op
@pytest.mark.parametrize("lens,qlen,block_size,splits,pad", CASES)
def test_int8_mla_decode(lens, qlen, block_size, splits, pad):
    q_nope, q_pe, kv, cache, table, seq_lens = _int8_case(
        lens, qlen, block_size, seed=sum(lens) + 5, pad_page=pad
    )
    deq = _unpack(cache)
    ref = D._mla_reference(q_nope, q_pe, deq, table, lens, qlen, True)
    out, lse = D._mla_strix(q_nope, q_pe, cache, table, seq_lens, True, splits)
    fork = _fork_decode(q_nope, q_pe, cache, table, seq_lens, qlen, True, max(splits, 1))
    ok = torch.isfinite(fork.float()).flatten(1).all(-1)
    assert bool(torch.isfinite(out.float()).all())
    rows = {"strix": D._errors(out, ref, ok), "fork": D._errors(fork, ref, ok)}
    # Against fp64 on the bf16 cache the rows came from: what int8 costs.
    ref16 = D._mla_reference(q_nope, q_pe, kv, table, lens, qlen, True)
    rows["vs bf16"] = D._errors(out, ref16)
    D._report(
        f"int8 mla_decode lens {lens} qlen {qlen} bs {block_size} splits {splits} pad {pad}"
        f" ({int((~ok).sum())} of {ok.numel()} rows NaN in the fork)",
        rows,
    )
    D._no_worse(rows["strix"], rows["fork"], "int8 mla decode", margin=1.25)
    assert D._errors(out, ref)[2] < 1e-2
    assert rows["vs bf16"][2] < 3e-2
    q = torch.cat([q_nope, q_pe], -1).double()
    kk = _kernel_keys(cache)
    for n, length in enumerate(lens):
        blocks = table[n, : -(-length // block_size)].long()
        keys = kk[blocks].reshape(-1, LAT + ROPE)
        for t in range(qlen):
            ext = length - (qlen - 1 - t)
            r = n * qlen + t
            if ext <= 0:
                assert bool((out[r] == 0).all()) and bool(torch.isinf(lse[r]).all())
                continue
            ref_lse = torch.logsumexp(q[r] @ keys[:ext].T * SCALE, -1)
            assert torch.allclose(lse[r].double(), ref_lse, atol=2e-3, rtol=1e-4)


@gpu
@needs_mla_op
def test_int8_mla_decode_split_invariance():
    """Segment counts and min_chunk change only the fp32 sum order;
    non-causal rows see the whole request."""
    lens, qlen = [3000, 1500], 4
    q_nope, q_pe, _kv, cache, table, seq_lens = _int8_case(lens, qlen, 32, seed=7)
    base, _ = D._mla_strix(q_nope, q_pe, cache, table, seq_lens, True, 1, 16)
    for splits, chunk in ((3, 128), (16, 16), (64, 256), (128, 128)):
        out, _ = D._mla_strix(q_nope, q_pe, cache, table, seq_lens, True, splits, chunk)
        d = (out.float() - base.float()).abs().max().item()
        assert d <= 2e-2, (splits, chunk, d)
    deq = _unpack(cache)
    ref = D._mla_reference(q_nope, q_pe, deq, table, lens, qlen, False)
    out, _ = D._mla_strix(q_nope, q_pe, cache, table, seq_lens, False, 8)
    fork = _fork_decode(q_nope, q_pe, cache, table, seq_lens, qlen, False, 8)
    rows = {"strix": D._errors(out, ref), "fork": D._errors(fork, ref)}
    D._report("int8 mla_decode non-causal 2 x 4", rows)
    D._no_worse(rows["strix"], rows["fork"], "int8 mla decode non-causal", margin=1.25)


@gpu
@needs_mla_op
def test_int8_mla_decode_rows_independent():
    lens, qlen = [4000, 700, 2500], 1
    q_nope, q_pe, _kv, cache, table, seq_lens = _int8_case(lens, qlen, 16, seed=11)
    full, _ = D._mla_strix(q_nope, q_pe, cache, table, seq_lens, True, 12)
    for n in range(len(lens)):
        one, _ = D._mla_strix(
            q_nope[n : n + 1], q_pe[n : n + 1], cache, table[n : n + 1],
            seq_lens[n : n + 1], True, 12,
        )
        assert torch.equal(one, full[n : n + 1])


@gpu
@needs_mla_op
def test_int8_mla_decode_plugin_wrapper():
    """forward_mqa takes the strix path for an int8_per_token_head impl and
    the fork's for an int8 cache under any other dtype name."""
    from types import SimpleNamespace

    raon1_decode = D._decode_module()
    lens, qlen = [1800, 64], 4
    q_nope, q_pe, _kv, cache, table, seq_lens = _int8_case(lens, qlen, 32, seed=3)
    calls = []

    def fork(self, q, c, md, layer):
        calls.append(1)
        return "fork", None

    impl = SimpleNamespace(
        kv_lora_rank=LAT,
        scale=SCALE,
        decode_sliding_window=None,
        dcp_world_size=1,
        kv_cache_dtype="int8_per_token_head",
        _vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=262144)),
        _strix_mla_decode=True,
    )
    md = SimpleNamespace(decode=SimpleNamespace(seq_lens=seq_lens, block_table=table), causal=True)
    fwd = raon1_decode.make_forward_mqa(fork)
    out, lse = fwd(impl, (q_nope, q_pe), cache, md, None)
    assert lse is None and not calls
    ref = D._mla_reference(q_nope, q_pe, _unpack(cache), table, lens, qlen, True)
    assert D._errors(out, ref)[2] < 1e-2
    impl.kv_cache_dtype = "auto"
    assert fwd(impl, (q_nope, q_pe), cache, md, None)[0] == "fork"
    impl.kv_cache_dtype = "int8_per_token_head"
    assert fwd(impl, (q_nope, q_pe), cache[..., :-8], md, None)[0] == "fork"  # no scales
    assert len(calls) == 2
