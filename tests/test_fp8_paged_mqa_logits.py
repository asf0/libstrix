# SPDX-License-Identifier: GPL-3.0-only
"""Tests for `strix::fp8_paged_mqa_logits` and Sprint 4 mistral5 hooks.

Covers parity against the FP32 reference across decode and MTP verify shapes,
both fast (D=128, active heads <= 8) and general paths, 3D/4D block-flat
NORMAL KV caches (uint8 and e4m3fn), ctx_per_row True/False, boundary context
lengths (0, 1, 20, 64, 65, 513, 4096), all-zero weights, non-contiguous outer
strides, out-of-bounds block_tables guard, untouched positions >= seq_len,
CUDA-graph capture & replay, FakeTensorMode, and hook tests for
`sparse_mqa_draft_meta` and `gdp.causal_conv1d_update`.
"""

import sys
import types

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

try:
    import strix  # noqa: F401

    torch.ops.strix.fp8_paged_mqa_logits  # noqa: B018
    HAS_OP = True
except (ImportError, AttributeError, RuntimeError):
    HAS_OP = False

DEV = "cuda"


def _fp8(shape, seed=0):
    """Finite e4m3fn values (no 0x7f/0xff NaN)."""
    g = torch.Generator().manual_seed(seed)
    b = torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)
    b = torch.where((b & 0x7F) == 0x7F, b ^ 1, b)
    return b.view(torch.float8_e4m3fn).to(DEV)


def _make_kv_cache(num_blocks, block_size, d, seed=1, dim4=False, as_fp8=False):
    """Build block-flat NORMAL KV cache with finite e4m3 values and fp32 scales."""
    vals = _fp8((num_blocks, block_size, d), seed=seed)
    g = torch.Generator().manual_seed(seed + 100)
    scales = (torch.rand(num_blocks, block_size, generator=g) + 0.25).to(DEV)
    raw = torch.empty((num_blocks, block_size * (d + 4)), dtype=torch.uint8, device=DEV)
    raw[:, : block_size * d] = vals.view(torch.uint8).reshape(num_blocks, -1)
    raw[:, block_size * d :] = scales.view(torch.uint8).reshape(num_blocks, -1)
    shape = (
        (num_blocks, block_size, 1, d + 4) if dim4 else (num_blocks, block_size, d + 4)
    )
    kv = raw.view(shape)
    if as_fp8:
        kv = kv.view(torch.float8_e4m3fn)
    return kv, vals, scales


def _ref_paged_mqa_logits(
    q, vals, scales, weights, ctx_lens, block_tables, max_model_len, ctx_per_row
):
    """FP32 reference matching Triton's relu(q . k) * w * scale formula."""
    b_sz, next_n, h, d = q.shape
    block_size = vals.shape[1]
    rows = b_sz * next_n
    max_blocks = block_tables.shape[1]
    out = torch.full((rows, max_model_len), -999.0, dtype=torch.float32, device=q.device)
    floor = torch.zeros((rows, max_model_len), dtype=torch.float32, device=q.device)
    qf = q.float()
    vf = vals.float()
    for b in range(b_sz):
        for n in range(next_n):
            row = b * next_n + n
            seq_len = (
                int(ctx_lens[row].item())
                if ctx_per_row
                else int(ctx_lens[b].item()) - next_n + n + 1
            )
            seq_len = max(0, min(seq_len, max_model_len))
            if seq_len == 0:
                continue
            w = weights[row]
            pos = torch.arange(seq_len, device=q.device)
            lblk = pos // block_size
            in_blk = pos % block_size
            blk_ok = lblk < max_blocks
            safe_lblk = lblk.clamp(max=max(max_blocks - 1, 0))
            pages = (
                block_tables[b][safe_lblk].long()
                if max_blocks > 0
                else torch.zeros_like(lblk, dtype=torch.long)
            )
            k_seq = torch.where(
                blk_ok[:, None],
                vf[pages, in_blk],
                torch.zeros((seq_len, d), device=q.device),
            )
            sc_seq = torch.where(
                blk_ok,
                scales[pages, in_blk],
                torch.zeros(seq_len, device=q.device),
            )
            dots = qf[b, n] @ k_seq.T  # [H, seq_len]
            r = dots.relu()
            s = (r * w[:, None]).sum(dim=0) * sc_seq
            abs_sum = (r * w.abs()[:, None]).sum(dim=0) * sc_seq.abs()
            out[row, :seq_len] = s
            floor[row, :seq_len] = abs_sum * 1e-5 + 1e-2
    return out, floor


def _check_with_sentinel(
    out, want, floor, ctx_lens, b_sz, next_n, max_model_len, ctx_per_row
):
    for b in range(b_sz):
        for n in range(next_n):
            row = b * next_n + n
            seq_len = (
                int(ctx_lens[row].item())
                if ctx_per_row
                else int(ctx_lens[b].item()) - next_n + n + 1
            )
            seq_len = max(0, min(seq_len, max_model_len))
            if seq_len > 0:
                got = out[row, :seq_len]
                exp = want[row, :seq_len]
                diff = (got - exp).abs()
                lim = torch.maximum(exp.abs() * 1e-3, floor[row, :seq_len])
                assert (diff <= lim).all(), (
                    f"row {row} seq_len {seq_len}: max diff {diff.max().item()} "
                    f"vs lim {lim.max().item()}"
                )
            if seq_len < max_model_len:
                assert (out[row, seq_len:] == -999.0).all(), (
                    f"row {row}: wrote past seq_len={seq_len}"
                )


def _needs_gpu():
    if not torch.cuda.is_available() or not HAS_OP:
        pytest.skip("needs CUDA and strix::fp8_paged_mqa_logits")


@pytest.mark.parametrize("B,NEXT_N", [(1, 1), (1, 3), (4, 1), (4, 3), (4, 4)])
@pytest.mark.parametrize("H,active", [(32, 4), (4, 4), (16, 16)])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("ctx_per_row", [False, True])
def test_paged_parity(B, NEXT_N, H, active, D, block_size, ctx_per_row):
    _needs_gpu()
    ctx_max = 193
    max_model_len = 200
    max_blocks = (max_model_len + block_size - 1) // block_size
    num_blocks = B * max_blocks + 3
    q = _fp8((B, NEXT_N, H, D), seed=11)
    kv, vals, scales = _make_kv_cache(num_blocks, block_size, D, seed=17)
    g = torch.Generator().manual_seed(23)
    weights = torch.randn((B * NEXT_N, H), generator=g).to(DEV)
    if active < H:
        weights[:, active:] = 0.0
    # Random unique page permutation per batch
    perm = torch.randperm(num_blocks, generator=g)[: B * max_blocks]
    block_tables = perm.view(B, max_blocks).to(dtype=torch.int32, device=DEV)
    if ctx_per_row:
        ctx_lens = torch.randint(
            0, ctx_max + 1, (B * NEXT_N,), generator=g, dtype=torch.int32
        ).to(DEV)
    else:
        ctx_lens = torch.randint(
            0, ctx_max + 1, (B,), generator=g, dtype=torch.int32
        ).to(DEV)
    out = torch.full((B * NEXT_N, max_model_len), -999.0, dtype=torch.float32, device=DEV)
    torch.ops.strix.fp8_paged_mqa_logits(
        out, q, kv, weights, ctx_lens, block_tables, max_model_len, ctx_per_row
    )
    want, floor = _ref_paged_mqa_logits(
        q, vals, scales, weights, ctx_lens, block_tables, max_model_len, ctx_per_row
    )
    _check_with_sentinel(
        out, want, floor, ctx_lens, B, NEXT_N, max_model_len, ctx_per_row
    )


@pytest.mark.parametrize("ctx_len", [0, 1, 20, 64, 65, 513, 4096])
def test_context_lengths(ctx_len):
    _needs_gpu()
    B, NEXT_N, H, D, block_size = 1, 3, 32, 128, 64
    max_model_len = max(4096, ctx_len)
    max_blocks = (max_model_len + block_size - 1) // block_size
    num_blocks = max_blocks + 2
    q = _fp8((B, NEXT_N, H, D), seed=31)
    kv, vals, scales = _make_kv_cache(num_blocks, block_size, D, seed=37, dim4=True)
    weights = torch.randn((B * NEXT_N, H), device=DEV)
    weights[:, 4:] = 0.0
    block_tables = torch.arange(max_blocks, dtype=torch.int32, device=DEV).view(1, -1)
    ctx_lens = torch.tensor([ctx_len], dtype=torch.int32, device=DEV)
    out = torch.full((B * NEXT_N, max_model_len), -999.0, dtype=torch.float32, device=DEV)
    torch.ops.strix.fp8_paged_mqa_logits(
        out, q, kv, weights, ctx_lens, block_tables, max_model_len, False
    )
    want, floor = _ref_paged_mqa_logits(
        q, vals, scales, weights, ctx_lens, block_tables, max_model_len, False
    )
    _check_with_sentinel(out, want, floor, ctx_lens, B, NEXT_N, max_model_len, False)


def test_zero_weights_and_oob_block_table():
    _needs_gpu()
    B, NEXT_N, H, D, block_size = 2, 3, 32, 128, 64
    max_model_len = 256
    # Intentionally fewer blocks in block_tables than ctx_len needs.
    max_blocks = 2
    num_blocks = 4
    q = _fp8((B, NEXT_N, H, D), seed=41)
    kv, vals, scales = _make_kv_cache(
        num_blocks, block_size, D, seed=43, as_fp8=True
    )
    block_tables = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device=DEV)
    ctx_lens = torch.tensor([200, 140], dtype=torch.int32, device=DEV)

    # All-zero weights: live positions are 0, past seq_len untouched.
    zero_w = torch.zeros((B * NEXT_N, H), dtype=torch.float32, device=DEV)
    out = torch.full((B * NEXT_N, max_model_len), -999.0, dtype=torch.float32, device=DEV)
    torch.ops.strix.fp8_paged_mqa_logits(
        out, q, kv, zero_w, ctx_lens, block_tables, max_model_len, False
    )
    want, floor = _ref_paged_mqa_logits(
        q, vals, scales, zero_w, ctx_lens, block_tables, max_model_len, False
    )
    _check_with_sentinel(out, want, floor, ctx_lens, B, NEXT_N, max_model_len, False)

    # Nonzero weights with OOB logical blocks: OOB positions must be 0.
    w = torch.randn((B * NEXT_N, H), device=DEV)
    w[:, 4:] = 0.0
    out.fill_(-999.0)
    torch.ops.strix.fp8_paged_mqa_logits(
        out, q, kv, w, ctx_lens, block_tables, max_model_len, False
    )
    want, floor = _ref_paged_mqa_logits(
        q, vals, scales, w, ctx_lens, block_tables, max_model_len, False
    )
    _check_with_sentinel(out, want, floor, ctx_lens, B, NEXT_N, max_model_len, False)


def test_noncontiguous_outer_strides():
    _needs_gpu()
    B, NEXT_N, H, D, block_size = 2, 3, 32, 128, 64
    max_model_len = 140
    max_blocks = 3
    num_blocks = 12
    q_big = _fp8((B, NEXT_N * 2, H + 4, D), seed=51)
    q = q_big[:, ::2, :H, :]  # non-contiguous outer strides, unit last dim
    kv_big, vals_big, scales_big = _make_kv_cache(num_blocks, block_size, D, seed=53)
    kv = kv_big[::2]
    vals = vals_big[::2]
    scales = scales_big[::2]
    w_big = torch.randn((B * NEXT_N, H + 8), device=DEV)
    weights = w_big[:, :H]
    weights[:, 4:] = 0.0
    bt_big = torch.arange(B * 2 * max_blocks, dtype=torch.int32, device=DEV) % kv.shape[0]
    block_tables = bt_big.view(B * 2, max_blocks)[::2]
    ctx_lens = torch.tensor([130, 70], dtype=torch.int32, device=DEV)
    out_big = torch.full((B * NEXT_N, max_model_len + 17), -999.0, dtype=torch.float32, device=DEV)
    out = out_big[:, :max_model_len]
    torch.ops.strix.fp8_paged_mqa_logits(
        out, q, kv, weights, ctx_lens, block_tables, max_model_len, False
    )
    want, floor = _ref_paged_mqa_logits(
        q, vals, scales, weights, ctx_lens, block_tables, max_model_len, False
    )
    _check_with_sentinel(out, want, floor, ctx_lens, B, NEXT_N, max_model_len, False)


def test_cuda_graph_replay():
    _needs_gpu()
    B, NEXT_N, H, D, block_size = 2, 3, 32, 128, 64
    max_model_len = 256
    max_blocks = 4
    num_blocks = 10
    q = _fp8((B, NEXT_N, H, D), seed=61)
    kv, vals, scales = _make_kv_cache(num_blocks, block_size, D, seed=67)
    weights = torch.randn((B * NEXT_N, H), device=DEV)
    weights[:, 4:] = 0.0
    block_tables = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32, device=DEV)
    ctx_lens = torch.tensor([100, 150], dtype=torch.int32, device=DEV)
    out = torch.full((B * NEXT_N, max_model_len), -999.0, dtype=torch.float32, device=DEV)

    # Warmup
    torch.ops.strix.fp8_paged_mqa_logits(
        out, q, kv, weights, ctx_lens, block_tables, max_model_len, False
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.fp8_paged_mqa_logits(
            out, q, kv, weights, ctx_lens, block_tables, max_model_len, False
        )
    # Replay with updated ctx_lens and weights
    ctx_lens.copy_(torch.tensor([200, 65], dtype=torch.int32, device=DEV))
    weights[:, :4].mul_(-0.5)
    out.fill_(-999.0)
    g.replay()
    torch.cuda.synchronize()
    want, floor = _ref_paged_mqa_logits(
        q, vals, scales, weights, ctx_lens, block_tables, max_model_len, False
    )
    _check_with_sentinel(out, want, floor, ctx_lens, B, NEXT_N, max_model_len, False)


def test_fake_tensor_mode():
    if not HAS_OP:
        pytest.skip("needs strix::fp8_paged_mqa_logits")
    with FakeTensorMode():
        out = torch.empty((3, 128), dtype=torch.float32, device="meta")
        q = torch.empty((1, 3, 32, 128), dtype=torch.float8_e4m3fn, device="meta")
        kv = torch.empty((4, 64, 132), dtype=torch.uint8, device="meta")
        w = torch.empty((3, 32), dtype=torch.float32, device="meta")
        cl = torch.empty((1,), dtype=torch.int32, device="meta")
        bt = torch.empty((1, 2), dtype=torch.int32, device="meta")
        torch.ops.strix.fp8_paged_mqa_logits(out, q, kv, w, cl, bt, 128, False)


def test_sparse_mqa_draft_meta_hook(monkeypatch):
    from strix_vllm.models.mistral5 import ops

    class FakeBackend:
        @classmethod
        def supports_compute_capability(cls, capability):
            return False

    class FakeBuilder:
        supports_draft_decode_metadata_update = False

    fake_mod = types.ModuleType("vllm.models.mistral.mistral5.amd.sparse_mqa")
    fake_mod.MistralSparseMQABackend = FakeBackend
    fake_mod.SparseMQAMetadataBuilder = FakeBuilder

    for name in (
        "vllm",
        "vllm.models",
        "vllm.models.mistral",
        "vllm.models.mistral.mistral5",
        "vllm.models.mistral.mistral5.amd",
    ):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(
        sys.modules, "vllm.models.mistral.mistral5.amd.sparse_mqa", fake_mod
    )

    monkeypatch.setenv("STRIX_DISABLE", "sparse_mqa_draft_meta")
    ops._patch_sparse_mqa_backend()
    assert FakeBuilder.supports_draft_decode_metadata_update is False

    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    ops._patch_sparse_mqa_backend()
    assert FakeBuilder.supports_draft_decode_metadata_update is True
    assert FakeBuilder().update_draft_decode_metadata(object()) is None


def test_gdp_conv_update_hook(monkeypatch):
    _needs_gpu()
    from strix_vllm.models.mistral5 import ops

    B, qlen, dim, width = 2, 3, 128, 4
    total = B * qlen
    x = torch.randn((total, dim), dtype=torch.bfloat16, device=DEV)
    weight = torch.randn((dim, width), dtype=torch.bfloat16, device=DEV)
    conv_state_hip = torch.randn((6, dim, width - 1), dtype=torch.bfloat16, device=DEV)
    conv_state_ref = conv_state_hip.clone()
    slots = torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.int64, device=DEV)
    accepted = torch.tensor([1, 1], dtype=torch.int64, device=DEV)
    starts = torch.tensor([0, 3, 6], dtype=torch.int64, device=DEV)
    out = torch.empty_like(x)

    orig_called = []

    def fake_orig(*args, **kwargs):
        orig_called.append(True)
        return args[0]

    wrapped = ops._wrap_gdp_conv_update(fake_orig)
    res = wrapped(
        x,
        conv_state_hip,
        weight,
        activation="silu",
        conv_state_indices=slots[:, 0],  # strided int64
        num_accepted_tokens=accepted,
        query_start_loc=starts,
        out=out,
    )
    assert res is out
    assert not orig_called

    ref_out = torch.empty_like(x)
    torch.ops.strix.causal_conv1d_update_bf16(
        ref_out,
        x,
        weight,
        None,
        conv_state_ref,
        slots[:, 0].to(torch.int32),
        accepted.to(torch.int32),
        starts.to(torch.int32).contiguous(),
        0,
        True,
        True,
    )
    torch.testing.assert_close(out, ref_out, atol=0, rtol=0)
    torch.testing.assert_close(conv_state_hip, conv_state_ref, atol=0, rtol=0)
