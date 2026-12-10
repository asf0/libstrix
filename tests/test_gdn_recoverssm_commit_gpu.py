# SPDX-License-Identifier: GPL-3.0-only
"""strix::gdn_recoverssm_commit against the Triton commit chain it replaces,
bit for bit. The reference is the live gdn_recoverssm Triton fallback
(ctx.hip = False: _prepare_commit_plan_kernel, _compact_conv_state_kernel,
and _commit_gdn_state_kernel); the candidate is the live context with its HIP
path on. Both commit the same group, built twice
from one seed in vLLM's page layout (each layer's conv state, state and three
records carved out of one page per block, so block strides are the page's).

Shapes: the served KV cache groups, Qwen3.6-35B-A3B (10 GDN layers, 16 key /
32 value heads, conv dim 8192) and Qwen3.8-27B (16 layers, 16 / 48, 10240),
windows of 8 tokens (SPEC_TOKENS 7) and a conv history of 3, batch 1, 4 and 8.
Align mode (prefix caching) and its aliasing cases (source == boundary,
boundary == final, source == final) run on two layers of the same heads, which
keeps the block tables' memory small. Every byte of every page is compared,
the blocks no request owns included, and the plan buffers.

    bench/container/run.sh python -m pytest tests/test_gdn_recoverssm_commit_gpu.py -q
"""

import random

import pytest
import torch

import strix

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

D = 128
SPEC = 8
CONV_LEN = 3 + SPEC - 1  # width - 1 + num_speculative_tokens
# (H, HV, conv_dim, layers a group)
GEOMETRY = {"35b": (16, 32, 8192, 10), "27b": (16, 48, 10240, 16)}
NULL = 0


class Layer:
    def __init__(self, kv_cache):
        self.kv_cache = kv_cache


def _carve(raw, h, hv, conv_dim, state_dtype, conv_dtype):
    """conv, state, correction, key, decay views of one layer's pages."""
    blocks = raw.shape[0]
    shapes = (
        (conv_dtype, (CONV_LEN, conv_dim)),
        (state_dtype, (hv, D, D)),
        (torch.float32, (hv, SPEC, D)),
        (torch.float32, (h, SPEC, D)),
        (torch.float32, (hv, SPEC)),
    )
    views, off = [], 0
    for dtype, shape in shapes:
        nbytes = torch.Size(shape).numel() * dtype.itemsize
        views.append(raw[:, off : off + nbytes].view(dtype).view(blocks, *shape))
        off += (nbytes + 255) // 256 * 256
    return views


def page_bytes(h, hv, conv_dim, state_dtype, conv_dtype):
    sizes = (CONV_LEN * conv_dim * conv_dtype.itemsize, hv * D * D * state_dtype.itemsize,
             hv * SPEC * D * 4, h * SPEC * D * 4, hv * SPEC * 4)
    return sum((s + 255) // 256 * 256 for s in sizes)


def make_group(h, hv, conv_dim, layers, blocks, state_dtype, conv_dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    raws = []
    for _ in range(layers):
        raw = torch.zeros(blocks, page_bytes(h, hv, conv_dim, state_dtype, conv_dtype),
                          dtype=torch.uint8, device="cuda")
        conv, state, corr, key, decay = _carve(raw, h, hv, conv_dim, state_dtype, conv_dtype)
        rn = lambda t, s: torch.randn(t.shape, generator=g, device="cuda") * s  # noqa: E731
        conv.copy_(rn(conv, 1.0))
        state.copy_(rn(state, 0.1))
        corr.copy_(rn(corr, 0.1))
        key.copy_(rn(key, D**-0.5))
        decay.copy_(torch.rand(decay.shape, generator=g, device="cuda") * 0.2 + 0.8)
        raws.append(raw)
    return raws


def layers_of(raws, h, hv, conv_dim, state_dtype, conv_dtype):
    return [Layer(_carve(r, h, hv, conv_dim, state_dtype, conv_dtype)) for r in raws]


def plain_batch(batch, rng):
    """Non-align metadata: one checkpoint block per request; a null row and a
    short window when there are several; accepted counts 0..12 (above the
    window: clamped)."""
    qlens = [SPEC] * batch
    if batch >= 4:
        qlens[2] = 5
    acc = [rng.choice([0, 1, 3, 5, 8, 8, 12]) for _ in range(batch)]
    acc[0] = SPEC
    src = list(range(1, batch + 1))
    if batch >= 4:
        src[1] = NULL
    return qlens, acc, src


def run(h, hv, conv_dim, layers, state_dtype, conv_dtype, meta, blocks, seed=0, rows=None,
        monkeypatch=None):
    """Commit `meta` on two copies of one group, Triton and HIP; compare."""
    from strix_vllm import gdn_recoverssm as live
    from strix_vllm import gdn_recoverssm_hip as hipmod

    hipmod.register()
    assert hipmod.enabled(), "torch.ops.strix.gdn_recoverssm_commit missing or disabled"
    if rows is not None:
        monkeypatch.setattr(hipmod, "ROWS", rows)
    raws_t = make_group(h, hv, conv_dim, layers, blocks, state_dtype, conv_dtype, seed)
    raws_h = [r.clone() for r in raws_t]
    before = [r.clone() for r in raws_t]
    args = (h, hv, conv_dim, state_dtype, conv_dtype)
    ctx_t = live.GDNRecoverSSMCommitContext.create(
        layers_of(raws_t, *args), spec_query_len=SPEC, max_num_reqs=16)
    ctx_t.hip = False
    ctx_h = live.GDNRecoverSSMCommitContext.create(
        layers_of(raws_h, *args), spec_query_len=SPEC, max_num_reqs=16)
    assert ctx_h.hip and not getattr(ctx_t, "hip", False)
    for ctx in (ctx_t, ctx_h):
        for buf in (ctx.commit_lens, ctx.final_state_indices, ctx.boundary_state_indices,
                    ctx.boundary_recovery_lens):
            buf.fill_(-5)
    calls = []
    real_op = hipmod._op

    def spy(*args):
        calls.append(1)
        return real_op(*args)

    hipmod._op = spy
    try:
        ctx_t.commit(**meta)
        ctx_h.commit(**meta)
    finally:
        hipmod._op = real_op
    assert calls == [1], "the HIP commit did not run (fell back to Triton)"
    torch.cuda.synchronize()
    batch = meta["state_indices"].shape[0]
    for name in ("commit_lens", "final_state_indices", "boundary_state_indices",
                 "boundary_recovery_lens"):
        a, b = getattr(ctx_t, name), getattr(ctx_h, name)
        assert torch.equal(a[:batch], b[:batch]), (name, a[:batch].tolist(), b[:batch].tolist())
    changed = False
    for i, (rt, rh, r0) in enumerate(zip(raws_t, raws_h, before)):
        changed |= not torch.equal(rt, r0)
        if torch.equal(rt, rh):
            continue
        names = ("conv", "state", "correction", "key", "decay")
        for nm, vt, vh in zip(names, _carve(rt, *args), _carve(rh, *args)):
            bad = [blk for blk in range(vt.shape[0])
                   if not torch.equal(vt[blk].view(torch.uint8), vh[blk].view(torch.uint8))]
            if bad:
                pytest.fail(f"layer {i} {nm}: blocks {bad} differ")
        pytest.fail(f"layer {i}: pages differ")
    if int(ctx_t.commit_lens[:batch].max()) > 0:
        assert changed, "nothing was committed: the comparison proves nothing"


def _meta(qlens, acc, src, request_indices=None, block_table=None, num_computed=None,
          block_size=None):
    dev = "cuda"
    qsl = torch.tensor([0, *torch.tensor(qlens).cumsum(0).tolist()], dtype=torch.int32,
                       device=dev)
    # state_indices arrives as column 0 of the [batch, slots] spec state table.
    si = torch.zeros(len(src), 2, dtype=torch.int32, device=dev)
    si[:, 0] = torch.tensor(src, dtype=torch.int32)
    m = dict(
        num_accepted_tokens=torch.tensor(acc, dtype=torch.int32, device=dev),
        state_indices=si[:, 0],
        query_start_loc=qsl,
        request_indices=None if request_indices is None else torch.tensor(
            request_indices, dtype=torch.int32, device=dev),
    )
    if block_table is not None:
        m.update(
            block_table=torch.tensor(block_table, dtype=torch.int32, device=dev),
            num_computed_tokens=torch.tensor(num_computed, dtype=torch.int32, device=dev),
            mamba_block_size=block_size,
        )
    return m


@pytest.mark.parametrize("model", sorted(GEOMETRY))
@pytest.mark.parametrize("batch", [1, 4, 8])
def test_plain(model, batch):
    h, hv, conv_dim, layers = GEOMETRY[model]
    qlens, acc, src = plain_batch(batch, random.Random(batch))
    run(h, hv, conv_dim, layers, torch.float32, torch.bfloat16, _meta(qlens, acc, src),
        blocks=batch + 2)


@pytest.mark.parametrize("model", sorted(GEOMETRY))
def test_request_indices(model):
    """Speculative requests that do not lead the batch: num_accepted is read
    at the request's batch row."""
    h, hv, conv_dim, layers = GEOMETRY[model]
    qlens, _, src = plain_batch(4, random.Random(0))
    acc_rows = [8, 2, 7, 4, 1, 6, 3]
    run(h, hv, conv_dim, layers, torch.float32, torch.bfloat16,
        _meta(qlens, acc_rows, src, request_indices=[1, 3, 4, 6]), blocks=6)


@pytest.mark.parametrize("state_dtype,conv_dtype,rows", [
    (torch.bfloat16, torch.bfloat16, None),
    (torch.float32, torch.float32, None),
    (torch.float32, torch.bfloat16, 64),
    (torch.bfloat16, torch.bfloat16, 64),
])
def test_other_dtypes_and_rows(state_dtype, conv_dtype, rows, monkeypatch):
    h, hv, conv_dim, _ = GEOMETRY["27b"]
    qlens, acc, src = plain_batch(8, random.Random(1))
    run(h, hv, conv_dim, 4, state_dtype, conv_dtype, _meta(qlens, acc, src), blocks=10,
        rows=rows, monkeypatch=monkeypatch)


def align_batch(batch, bs):
    """Align-mode requests with every aliasing case. Per request (num_accepted,
    query_len, num_computed, source): the source is the table's block of the
    current position ("cur", the boundary block when a boundary is crossed),
    the table's block of the final position ("fin": source == final), a block
    outside the tables ("own") or the null block."""
    specs = [
        (6, SPEC, bs - 3, "cur"),      # crosses: boundary after 3 tokens, final next block
        (3, SPEC, bs - 3, "cur"),      # lands on the edge: boundary == final
        (4, SPEC, 2, "fin"),           # no crossing, source == final
        (8, SPEC, bs - 1, "own"),      # crosses after 1 token
        (0, SPEC, 5, "cur"),           # nothing accepted
        (12, 5, bs + 2, "cur"),        # clamped to a short window
        (8, SPEC, 2 * bs - 8, "null"),  # no checkpoint
        (1, SPEC, bs, "cur"),          # one token at the start of a block
    ]
    specs = (specs * 2)[:batch] if batch > 1 else [specs[0]]
    width = 4
    rows = batch + 1
    table, nxt = [], 1
    for _ in range(rows):
        table.append(list(range(nxt, nxt + width)))
        nxt += width
    req = list(range(1, rows))  # row 0 is not speculative
    acc_rows = [0] * rows
    nc_rows = [0] * rows
    qlens, src = [], []
    for b, (acc, ql, nc, which) in enumerate(specs):
        r = req[b]
        acc_rows[r], nc_rows[r] = acc, nc
        qlens.append(ql)
        commit = min(max(acc, 0), ql, SPEC)
        if which == "cur":
            src.append(table[r][nc // bs])
        elif which == "fin":
            src.append(table[r][max(nc + commit - 1, 0) // bs])
        elif which == "own":
            src.append(nxt)
            nxt += 1
        else:
            src.append(NULL)
    return dict(qlens=qlens, acc=acc_rows, src=src, request_indices=req, block_table=table,
                num_computed=nc_rows, block_size=bs), nxt


@pytest.mark.parametrize("model", sorted(GEOMETRY))
@pytest.mark.parametrize("batch", [1, 4, 8])
@pytest.mark.parametrize("bs", [16, 64])
def test_align(model, batch, bs):
    h, hv, conv_dim, _ = GEOMETRY[model]
    spec, blocks = align_batch(batch, bs)
    run(h, hv, conv_dim, 2, torch.float32, torch.bfloat16, _meta(**spec), blocks=blocks)


def test_align_bf16_rows64(monkeypatch):
    h, hv, conv_dim, _ = GEOMETRY["35b"]
    spec, blocks = align_batch(8, 16)
    run(h, hv, conv_dim, 2, torch.bfloat16, torch.bfloat16, _meta(**spec), blocks=blocks,
        rows=64, monkeypatch=monkeypatch)


def test_empty_batch():
    from strix_vllm import gdn_recoverssm as live
    from strix_vllm import gdn_recoverssm_hip as hipmod

    hipmod.register()
    h, hv, conv_dim, _ = GEOMETRY["35b"]
    args = (h, hv, conv_dim, torch.float32, torch.bfloat16)
    raws = make_group(*args[:3], 1, 3, torch.float32, torch.bfloat16, 0)
    before = [r.clone() for r in raws]
    ctx = live.GDNRecoverSSMCommitContext.create(layers_of(raws, *args), spec_query_len=SPEC,
                                                 max_num_reqs=4)
    e = torch.zeros(0, dtype=torch.int32, device="cuda")
    ctx.commit(e, e, torch.zeros(1, dtype=torch.int32, device="cuda"))
    torch.cuda.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(raws, before))


def test_cuda_graph():
    """Captured and replayed under a CUDA graph, bit for bit against Triton."""
    from strix_vllm import gdn_recoverssm as live
    from strix_vllm import gdn_recoverssm_hip as hipmod

    hipmod.register()
    assert hipmod.enabled()
    h, hv, conv_dim, _ = GEOMETRY["35b"]
    args = (h, hv, conv_dim, torch.float32, torch.bfloat16)
    qlens, acc, src = plain_batch(4, random.Random(11))
    meta = _meta(qlens, acc, src)
    raws_t = make_group(h, hv, conv_dim, 2, 6, torch.float32, torch.bfloat16, 11)
    raws_h = [r.clone() for r in raws_t]
    orig = [r.clone() for r in raws_t]
    ctx_t = live.GDNRecoverSSMCommitContext.create(
        layers_of(raws_t, *args), spec_query_len=SPEC, max_num_reqs=8
    )
    ctx_t.hip = False
    ctx_h = live.GDNRecoverSSMCommitContext.create(
        layers_of(raws_h, *args), spec_query_len=SPEC, max_num_reqs=8
    )
    assert ctx_h.hip
    ctx_t.commit(**meta)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        ctx_h.commit(**meta)
    torch.cuda.current_stream().wait_stream(s)
    for r, o in zip(raws_h, orig):
        r.copy_(o)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ctx_h.commit(**meta)
    for r, o in zip(raws_h, orig):
        r.copy_(o)
    g.replay()
    torch.cuda.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(raws_t, raws_h))
