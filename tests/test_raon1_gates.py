# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only: the host-side choices of the Raon-1-mini decode paths, which
must depend on host counts alone (graph-safe):

- `raon1_decode`: the MLA decode split count, the query split and the
  geometry gate of the forward_mqa swap (fork fallback for anything else);
- `raon1_mini.moe_prefer_gemv`: Triton GEMVs for plain decode and small
  multi-request verify batches, the HIP experts otherwise, from the forward
  context's attention metadata.
"""

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from strix_vllm import raon1_decode, raon1_mini


@pytest.mark.parametrize(
    "seqs,rows,max_len,want",
    [
        (1, 40, 262144, 80),  # one request: 2 workgroups per CU on 40 CUs
        (1, 160, 262144, 20),  # verify 1 x 4: four row groups per segment
        (4, 40, 262144, 20),
        (8, 160, 262144, 3),
        (64, 40, 262144, 2),
        (1, 40, 1000, 8),  # capped by max_len / MIN_CHUNK
        (1, 40, 16, 1),
    ],
)
def test_num_splits(seqs, rows, max_len, want):
    assert raon1_decode.num_splits(seqs, rows, max_len, 40) == want


def test_num_splits_ignores_sequence_lengths():
    # Only (requests, rows per request, max_model_len, CUs) enter: the split
    # count of a captured graph holds for every context length.
    import inspect

    assert list(inspect.signature(raon1_decode.num_splits).parameters) == [
        "num_seqs", "rows_per_seq", "max_len", "cus", "block_rows", "blocks_per_cu",
    ]


@pytest.mark.parametrize(
    "seqs,rows,cus,want",
    [
        (1, 160, 20, 12),  # verify 1 x 4: five 32-row groups, 3 per CU on 20
        (1, 80, 20, 20),  # 1 x 2: three groups
        (2, 160, 20, 6),
        (1, 320, 20, 6),  # 1 x 8: ten groups
    ],
)
def test_num_splits_verify(seqs, rows, cus, want):
    got = raon1_decode.num_splits(
        seqs, rows, 262144, cus, raon1_decode.VERIFY_BLOCK_ROWS,
        raon1_decode.VERIFY_BLOCKS_PER_CU,
    )
    assert got == want


@pytest.mark.parametrize(
    "seqs,qlen,want",
    [
        (1, 1, (48, 2)), (8, 1, (48, 2)),  # plain decode
        (1, 4, (48, 2)), (2, 4, (48, 2)), (3, 8, (48, 2)),  # small verify batches
        (4, 4, (32, 3)), (8, 2, (32, 3)),
    ],
)
def test_mla_tile(seqs, qlen, want):
    assert raon1_decode.tile(seqs, qlen) == want


def test_split_query():
    q = torch.zeros(3, 40, 576, dtype=torch.bfloat16)
    nope, pe = raon1_decode.split_query(q)
    assert nope.shape == (3, 40, 512) and pe.shape == (3, 40, 64)
    assert pe.data_ptr() - q.data_ptr() == 512 * 2
    pair = (torch.zeros(3, 40, 512), torch.zeros(3, 40, 64))
    assert raon1_decode.split_query(pair) == pair
    assert raon1_decode.split_query(torch.zeros(3, 40, 512)) is None


def _impl(**kw):
    base = {
        "kv_lora_rank": 512,
        "scale": 192**-0.5,
        "decode_sliding_window": None,
        "dcp_world_size": 1,
        "_strix_mla_decode": True,
        "_vllm_config": SimpleNamespace(model_config=SimpleNamespace(max_model_len=4096)),
    }
    base.update(kw)
    return SimpleNamespace(**base)


def _case(nseq=2, qlen=4, block=32, kv_dtype=torch.bfloat16):
    rows = nseq * qlen
    q = torch.zeros(rows, 40, 192 + 512, dtype=torch.bfloat16)
    nope = torch.zeros(rows, 40, 512, dtype=torch.bfloat16)
    pe = q[..., 128:192]
    kv = torch.zeros(8, block, 576, dtype=kv_dtype)
    md = SimpleNamespace(
        decode=SimpleNamespace(
            seq_lens=torch.full((nseq,), 40, dtype=torch.int32),
            block_table=torch.zeros(nseq, 4, dtype=torch.int32),
        ),
        causal=True,
    )
    return nope, pe, kv, md


def test_mla_decode_ok_geometry():
    nope, pe, kv, md = _case()
    assert raon1_decode.mla_decode_ok(_impl(), nope, pe, kv, md)
    assert not raon1_decode.mla_decode_ok(_impl(decode_sliding_window=2048), nope, pe, kv, md)
    assert not raon1_decode.mla_decode_ok(_impl(dcp_world_size=2), nope, pe, kv, md)
    assert not raon1_decode.mla_decode_ok(_impl(kv_lora_rank=256), nope, pe, kv, md)
    _, _, kv16, _ = _case(kv_dtype=torch.float16)
    assert not raon1_decode.mla_decode_ok(_impl(), nope, pe, kv16, md)
    _, _, kv_odd, _ = _case(block=8)  # block size not a multiple of 16
    assert not raon1_decode.mla_decode_ok(_impl(), nope, pe, kv_odd, md)
    # rows not a whole number of tokens per request
    assert not raon1_decode.mla_decode_ok(_impl(), nope[:7], pe[:7], kv, md)
    md.decode.seq_lens = md.decode.seq_lens.long()
    assert not raon1_decode.mla_decode_ok(_impl(), nope, pe, kv, md)
    assert not raon1_decode.mla_decode_ok(_impl(), nope, pe, kv, SimpleNamespace(decode=None))


def test_forward_mqa_falls_back():
    calls = []

    def fork(self, q, cache, md, layer):
        calls.append(self)
        return "fork", "lse"

    fwd = raon1_decode.make_forward_mqa(fork)
    nope, pe, kv, md = _case()
    other = _impl(_strix_mla_decode=False)
    assert fwd(other, (nope, pe), kv, md, None) == ("fork", "lse")  # not Raon's
    raon = _impl()
    _, _, kv16, _ = _case(kv_dtype=torch.float16)
    assert fwd(raon, (nope, pe), kv16, md, None) == ("fork", "lse")  # geometry
    assert calls == [other, raon]
    assert fwd.__wrapped__ is fork


@pytest.fixture
def forward_context(monkeypatch):
    """A stand-in vllm.forward_context whose context the test sets."""
    state = {"ctx": None}
    mod = types.ModuleType("vllm.forward_context")
    mod.is_forward_context_available = lambda: state["ctx"] is not None
    mod.get_forward_context = lambda: state["ctx"]
    monkeypatch.setitem(sys.modules, "vllm.forward_context", mod)

    def set_batch(metas):
        state["ctx"] = SimpleNamespace(attn_metadata=metas, additional_kwargs={})

    return set_batch


def _mla_md(decodes, tokens, prefills=0):
    return SimpleNamespace(num_decodes=decodes, num_decode_tokens=tokens,
                           num_prefills=prefills, decode=object() if decodes else None)


@pytest.mark.parametrize(
    "reqs,qlen,gemv",
    [
        (1, 1, True), (2, 1, False), (4, 1, False), (8, 1, False), (16, 1, False),
        (1, 4, False), (1, 6, False), (1, 8, False),  # one request's verify: HIP
        (2, 4, True), (4, 2, True),  # several requests, <= 8 tokens: GEMV
        (4, 4, False), (8, 4, False),
    ],
)
def test_moe_prefer_gemv(forward_context, reqs, qlen, gemv):
    gdn = SimpleNamespace(num_decodes=reqs, num_decode_tokens=reqs * qlen, num_prefills=0)
    forward_context({"layers.0.self_attn": gdn, "layers.3.self_attn.attn": _mla_md(
        reqs, reqs * qlen)})
    assert raon1_mini.decode_shape() == (reqs, qlen)
    assert raon1_mini.moe_prefer_gemv(reqs * qlen) is gemv


def test_moe_prefer_gemv_unknown_shapes(forward_context):
    forward_context({"a": _mla_md(2, 2, prefills=1)})  # mixed batch
    assert raon1_mini.decode_shape() is None
    assert not raon1_mini.moe_prefer_gemv(2)
    forward_context({"a": _mla_md(0, 0, prefills=1)})  # prefill only
    assert not raon1_mini.moe_prefer_gemv(5)
    forward_context([{"a": _mla_md(1, 1)}])  # microbatches
    assert not raon1_mini.moe_prefer_gemv(1)
    forward_context({"a": _mla_md(4, 4)})
    assert not raon1_mini.moe_prefer_gemv(3)  # token count disagrees
    forward_context(None)
    assert raon1_mini.decode_shape() is None


def test_decode_shape_cached_per_forward(forward_context):
    forward_context({"a": _mla_md(3, 3)})
    assert raon1_mini.decode_shape() == (3, 1)
    ctx = sys.modules["vllm.forward_context"].get_forward_context()
    ctx.attn_metadata = {"a": _mla_md(1, 4)}  # same forward: cached
    assert raon1_mini.decode_shape() == (3, 1)
    forward_context({"a": _mla_md(1, 4)})  # next forward
    assert raon1_mini.decode_shape() == (1, 4)
