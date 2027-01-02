# SPDX-License-Identifier: GPL-3.0-only
"""Per-request variable query_len (`query_start_loc` / varlen_decode) tests for
GDN MTP decode, GDN RecoverSSM verify/commit, GDN causal_conv1d_update, and
LFM2 ShortConv, including CUDA-graph capture/replay with changing
`query_start_loc` across replays.

GPU tests require a gfx1151 device and rebuilt `_C.so`; CPU contract tests for
Python wrappers run unconditionally.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import strix
import torch

DEV = "cuda"
D = 128

_NEEDS_GPU = pytest.mark.skipif(
    not strix.is_supported_device(), reason="needs gfx1151"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cu_seqlens(lens: list[int], device: str = DEV) -> torch.Tensor:
    cu = [0]
    for q in lens:
        cu.append(cu[-1] + q)
    return torch.tensor(cu, dtype=torch.int32, device=device)


def _make_conv_state(
    lines: int, dim: int, npos: int, layout: str, seed: int
) -> torch.Tensor:
    g = torch.Generator(device=DEV).manual_seed(seed)
    if layout == "SD":
        return (
            torch.randn(lines, npos, dim, device=DEV, generator=g)
            .bfloat16()
            .transpose(1, 2)
        )
    return torch.randn(lines, dim, npos, device=DEV, generator=g).bfloat16()


def _run_mtp_individually(
    mixed: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    si: torch.Tensor,
    lens: list[int],
    acc: torch.Tensor,
    state: torch.Tensor,
    gate: torch.Tensor,
    norm_w: torch.Tensor,
    scale: float,
    eps: float,
    act: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run each active request alone through uniform single-request
    strix.gdn_decode_mtp_bf16 as the bit-exact reference."""
    ref_state = state.clone()
    ref_out = torch.zeros(
        mixed.size(0), state.size(1), D, dtype=torch.bfloat16, device=DEV
    )
    bos = 0
    for r, qlen in enumerate(lens):
        eos = bos + qlen
        if qlen > 0:
            cu1 = torch.tensor([0, qlen], dtype=torch.int32, device=DEV)
            out1 = torch.empty(
                qlen, state.size(1), D, dtype=torch.bfloat16, device=DEV
            )
            torch.ops.strix.gdn_decode_mtp_bf16(
                mixed[bos:eos].contiguous(),
                a[bos:eos].contiguous(),
                b[bos:eos].contiguous(),
                a_log,
                dt_bias,
                si[r : r + 1].contiguous(),
                cu1,
                acc[r : r + 1].contiguous(),
                ref_state,
                gate[bos:eos].contiguous(),
                norm_w,
                out1,
                scale,
                eps,
                act,
            )
            ref_out[bos:eos] = out1
        bos = eos
    return ref_out, ref_state


def _run_recoverssm_verify_individually(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    lens: list[int],
    idx: torch.Tensor,
    rec_len: int,
    scale: float,
    null_block: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hv, hk = state.size(1), q.size(1)
    blocks = state.size(0)
    ref_corr = torch.full((blocks, hv, rec_len, D), -7.0, device=DEV)
    ref_keys = torch.full((blocks, hk, rec_len, D), -7.0, device=DEV)
    ref_decays = torch.full((blocks, hv, rec_len), -7.0, device=DEV)
    ref_out = torch.zeros_like(v)
    bos = 0
    for r, qlen in enumerate(lens):
        eos = bos + qlen
        if qlen > 0:
            cu1 = torch.tensor([0, qlen], dtype=torch.int32, device=DEV)
            out1 = torch.empty(qlen, hv, D, dtype=torch.bfloat16, device=DEV)
            torch.ops.strix.gdn_recoverssm_verify_bf16(
                q[bos:eos].contiguous(),
                k[bos:eos].contiguous(),
                v[bos:eos].contiguous(),
                a[bos:eos].contiguous(),
                b[bos:eos].contiguous(),
                a_log,
                dt_bias,
                state,
                ref_corr,
                ref_keys,
                ref_decays,
                cu1,
                idx[r : r + 1].to(torch.int64).contiguous(),
                out1,
                scale,
                null_block,
            )
            ref_out[bos:eos] = out1
        bos = eos
    return ref_out, ref_corr, ref_keys, ref_decays


# ---------------------------------------------------------------------------
# 1. GDN MTP varlen decode (gdn_decode_mtp_bf16)
# ---------------------------------------------------------------------------


@_NEEDS_GPU
@pytest.mark.parametrize("h,hv", [(16, 32), (16, 48), (8, 32)])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("act", ["silu", "sigmoid"])
@pytest.mark.parametrize(
    "lens,total_tokens,si_width",
    [
        ([1, 8, 2, 5, 1, 7, 3, 4], 31, 8),  # mixed full batch, exact fit
        ([1, 8, 2, 5, 0, 0, 0, 0], 32, 8),  # padded CUDA-graph slots & tokens
        ([1, 16, 3, 12, 0, 0], 40, 16),  # MaxTok=16 path + padding
    ],
)
def test_gdn_mtp_varlen_matches_individual(
    h: int,
    hv: int,
    state_dtype: torch.dtype,
    act: str,
    lens: list[int],
    total_tokens: int,
    si_width: int,
):
    torch.manual_seed(42)
    n_reqs = len(lens)
    active_slots_needed = 1 + n_reqs * si_width
    mixed = torch.randn(total_tokens, (2 * h + hv) * D, device=DEV).bfloat16()
    ab = torch.randn(total_tokens, 2 * hv, device=DEV).bfloat16()
    a, b = ab[:, :hv].contiguous(), ab[:, hv:].contiguous()
    a_log = torch.rand(hv, device=DEV)
    dt_bias = torch.randn(hv, device=DEV)
    gate = torch.randn(total_tokens, hv, D, device=DEV).bfloat16()
    norm_w = torch.rand(D, device=DEV)
    state = (torch.randn(active_slots_needed, hv, D, D, device=DEV) * 0.1).to(
        state_dtype
    )

    si = torch.zeros((n_reqs, si_width), dtype=torch.int32, device=DEV)
    acc = torch.ones(n_reqs, dtype=torch.int32, device=DEV)
    next_slot = 1
    for r, qlen in enumerate(lens):
        if qlen > 0:
            si[r] = torch.arange(
                next_slot, next_slot + si_width, dtype=torch.int32, device=DEV
            )
            next_slot += si_width
            acc[r] = (r % si_width) + 1
        else:
            # Padded CUDA-graph slot: NULL_BLOCK_ID = 0
            si[r].zero_()
            acc[r] = 1

    cu = _cu_seqlens(lens)
    scale, eps = D**-0.5, 1e-6

    ref_out, ref_state = _run_mtp_individually(
        mixed, a, b, a_log, dt_bias, si, lens, acc, state, gate, norm_w, scale, eps, act
    )

    out = torch.full(
        (total_tokens, hv, D), float("nan"), dtype=torch.bfloat16, device=DEV
    )
    st = state.clone()
    torch.ops.strix.gdn_decode_mtp_bf16(
        mixed, a, b, a_log, dt_bias, si, cu, acc, st, gate, norm_w, out, scale, eps, act
    )

    active_tokens = sum(lens)
    assert torch.equal(out[:active_tokens], ref_out[:active_tokens])
    if active_tokens < total_tokens:
        # Trailing padded output rows must be deterministically zeroed (no NaNs).
        assert torch.equal(
            out[active_tokens:], torch.zeros_like(out[active_tokens:])
        )
    assert torch.equal(st, ref_state)
    # Null block 0 must remain untouched.
    assert torch.equal(st[0], state[0])


@_NEEDS_GPU
def test_gdn_mtp_varlen_multistep_state_carryover():
    """Verify 2-step adaptive width changes (e.g. 8 -> 1, 1 -> 7) preserve exact
    recurrent state across steps when compared to single-request execution."""
    torch.manual_seed(7)
    h, hv, si_width, n_reqs = 16, 32, 8, 6
    slots = 1 + n_reqs * si_width
    state0 = (torch.randn(slots, hv, D, D, device=DEV) * 0.1).float()
    a_log = torch.rand(hv, device=DEV)
    dt_bias = torch.randn(hv, device=DEV)
    norm_w = torch.rand(D, device=DEV)
    si = (
        torch.arange(1, 1 + n_reqs * si_width, dtype=torch.int32, device=DEV)
        .view(n_reqs, si_width)
        .contiguous()
    )
    scale, eps = D**-0.5, 1e-6

    # Step 1: mixed widths [8, 1, 5, 3, 7, 2], accept [5, 1, 4, 2, 1, 2]
    # Step 2: widths change sharply [1, 7, 2, 8, 4, 1]
    steps = [
        ([8, 1, 5, 3, 7, 2], [1, 1, 1, 1, 1, 1]),
        ([1, 7, 2, 8, 4, 1], [5, 1, 4, 2, 1, 2]),
    ]
    st_batch = state0.clone()
    st_ref = state0.clone()
    for lens, acc_list in steps:
        ntok = sum(lens)
        mixed = torch.randn(ntok, (2 * h + hv) * D, device=DEV).bfloat16()
        a = torch.randn(ntok, hv, device=DEV).bfloat16()
        b = torch.randn(ntok, hv, device=DEV).bfloat16()
        gate = torch.randn(ntok, hv, D, device=DEV).bfloat16()
        acc = torch.tensor(acc_list, dtype=torch.int32, device=DEV)
        cu = _cu_seqlens(lens)

        ref_out, st_ref = _run_mtp_individually(
            mixed, a, b, a_log, dt_bias, si, lens, acc, st_ref, gate, norm_w,
            scale, eps, "silu",
        )
        out = torch.empty(ntok, hv, D, dtype=torch.bfloat16, device=DEV)
        torch.ops.strix.gdn_decode_mtp_bf16(
            mixed, a, b, a_log, dt_bias, si, cu, acc, st_batch, gate, norm_w,
            out, scale, eps, "silu",
        )
        assert torch.equal(out, ref_out)
        assert torch.equal(st_batch, st_ref)


# ---------------------------------------------------------------------------
# 2. GDN RecoverSSM varlen verify + commit
# ---------------------------------------------------------------------------


@_NEEDS_GPU
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "lens,total_tokens",
    [
        ([1, 8, 2, 5, 1, 7, 3, 4], 31),
        ([1, 8, 2, 5, 0, 0, 0, 0], 32),
    ],
)
def test_gdn_recoverssm_varlen_verify_and_commit(
    state_dtype: torch.dtype,
    idx_dtype: torch.dtype,
    lens: list[int],
    total_tokens: int,
):
    torch.manual_seed(11)
    h, hv, rec_len = 16, 32, 8
    n_reqs = len(lens)
    blocks = n_reqs + 3
    q = torch.randn(total_tokens, h, D, device=DEV).bfloat16()
    k = torch.randn(total_tokens, h, D, device=DEV).bfloat16()
    v = torch.randn(total_tokens, hv, D, device=DEV).bfloat16()
    a = torch.randn(total_tokens, hv, device=DEV).bfloat16()
    b = torch.randn(total_tokens, hv, device=DEV).bfloat16()
    a_log = torch.rand(hv, device=DEV)
    dt_bias = torch.randn(hv, device=DEV)
    state = (torch.randn(blocks, hv, D, D, device=DEV) * 0.1).to(state_dtype)

    # Strided 2D block-table column-0 view to mirror vLLM's spec_state_indices_tensor[:, 0].
    table = torch.zeros((n_reqs, 2), dtype=idx_dtype, device=DEV)
    for r, qlen in enumerate(lens):
        table[r, 0] = r + 1 if qlen > 0 else 0
    idx = table[:, 0]
    cu = _cu_seqlens(lens)
    scale = D**-0.5

    ref_out, ref_corr, ref_keys, ref_decays = _run_recoverssm_verify_individually(
        q, k, v, a, b, a_log, dt_bias, state, lens, idx, rec_len, scale
    )

    corr = torch.full((blocks, hv, rec_len, D), -7.0, device=DEV)
    keys = torch.full((blocks, h, rec_len, D), -7.0, device=DEV)
    decays = torch.full((blocks, hv, rec_len), -7.0, device=DEV)
    out = torch.full(
        (total_tokens, hv, D), float("nan"), dtype=torch.bfloat16, device=DEV
    )
    state_before = state.clone()

    torch.ops.strix.gdn_recoverssm_verify_bf16(
        q, k, v, a, b, a_log, dt_bias, state, corr, keys, decays,
        cu, idx, out, scale, 0,
    )

    assert torch.equal(state, state_before)  # checkpoint is read-only
    active_tokens = sum(lens)
    assert torch.equal(out[:active_tokens], ref_out[:active_tokens])
    if active_tokens < total_tokens:
        assert torch.equal(
            out[active_tokens:], torch.zeros_like(out[active_tokens:])
        )
    assert torch.equal(corr, ref_corr)
    assert torch.equal(keys, ref_keys)
    assert torch.equal(decays, ref_decays)

    # Commit with per-request accepted counts (including a count > q_len_i to
    # test clamping, and padded slots with q_len == 0).
    conv_dim = 512
    conv_hist = 3
    conv = torch.randn(blocks, conv_dim, conv_hist + rec_len, device=DEV).bfloat16()
    conv_batch = conv.clone()
    st_commit = state.clone()
    acc_vals = [min(ql, max(1, (r % 5) + 1)) if ql > 0 else 7 for r, ql in enumerate(lens)]
    # Deliberately exceed q_len on request 0 (q_len=1, num_accepted=4 -> clamp to 1)
    acc_vals[0] = 4
    num_accepted = torch.tensor(acc_vals, dtype=torch.int32, device=DEV)
    si32 = idx.to(torch.int32).contiguous()
    commit_lens = torch.empty(n_reqs, dtype=torch.int32, device=DEV)
    final_idx = torch.empty(n_reqs, dtype=torch.int32, device=DEV)
    bnd_idx = torch.empty(n_reqs, dtype=torch.int32, device=DEV)
    bnd_lens = torch.empty(n_reqs, dtype=torch.int32, device=DEV)

    def _i64(val: int) -> torch.Tensor:
        return torch.tensor([val], dtype=torch.int64, device=DEV)

    torch.ops.strix.gdn_recoverssm_commit(
        num_accepted,
        None,
        si32,
        cu,
        None,
        None,
        commit_lens,
        final_idx,
        bnd_idx,
        bnd_lens,
        st_commit,
        _i64(st_commit.data_ptr()),
        _i64(st_commit.stride(0)),
        corr,
        _i64(corr.data_ptr()),
        _i64(corr.stride(0)),
        keys,
        _i64(keys.data_ptr()),
        _i64(keys.stride(0)),
        decays,
        _i64(decays.data_ptr()),
        _i64(decays.stride(0)),
        conv_batch,
        _i64(conv_batch.data_ptr()),
        _i64(conv_batch.stride(0)),
        _i64(conv_batch.stride(1)),
        _i64(conv_batch.stride(2)),
        conv_hist,
        rec_len,
        1,
        0,
        32,
    )

    # Check commit plan & exact per-request state/conv replay
    for r, qlen in enumerate(lens):
        expected_cl = min(acc_vals[r], qlen, rec_len) if qlen > 0 else 0
        assert int(commit_lens[r]) == expected_cl
        slot = int(si32[r])
        if expected_cl == 0:
            assert int(final_idx[r]) == 0
            continue
        assert int(final_idx[r]) == slot
        # Replay reference from recorded corr/keys/decays in fp32
        h_ref = state[slot].float().clone()
        for t in range(expected_cl):
            dec = decays[slot, :, t].view(hv, 1, 1)
            c_t = corr[slot, :, t, :].view(hv, D, 1)
            k_t = (
                keys[slot, :, t, :]
                .repeat_interleave(hv // h, dim=0)
                .view(hv, 1, D)
            )
            h_ref = torch.addcmul(h_ref * dec, c_t, k_t)
        torch.testing.assert_close(
            st_commit[slot].float(),
            h_ref.to(state_dtype).float(),
            atol=1e-4 if state_dtype == torch.float32 else 1e-2,
            rtol=1e-4 if state_dtype == torch.float32 else 1e-2,
        )
        # Conv history compaction: positions [commit_len - 1 .. commit_len - 1 + conv_hist)
        expected_conv = conv[slot, :, expected_cl - 1 : expected_cl - 1 + conv_hist]
        assert torch.equal(conv_batch[slot, :, :conv_hist], expected_conv)


# ---------------------------------------------------------------------------
# 3. GDN causal_conv1d_update_bf16 & LFM2 short_conv_bf16 varlen verify
# ---------------------------------------------------------------------------


@_NEEDS_GPU
@pytest.mark.parametrize("layout", ["SD", "DS"])
@pytest.mark.parametrize("width", [3, 4])
@pytest.mark.parametrize("silu", [True, False])
@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize(
    "lens,total_tokens",
    [
        ([1, 8, 2, 5, 1, 7, 3, 4], 31),
        ([1, 8, 2, 5, 0, 0, 0, 0], 32),
    ],
)
def test_causal_conv1d_update_varlen_matches_individual(
    layout: str,
    width: int,
    silu: bool,
    inplace: bool,
    lens: list[int],
    total_tokens: int,
):
    torch.manual_seed(23)
    dim = 1024
    k_max = 8
    npos = (width - 1) + (k_max - 1)
    n_reqs = len(lens)
    lines = n_reqs + 3
    x = torch.randn(total_tokens, dim, device=DEV).bfloat16()
    w = (torch.randn(dim, width, device=DEV) * 0.5).bfloat16().contiguous()
    bias = (torch.randn(dim, device=DEV) * 0.1).bfloat16().contiguous()
    st0 = _make_conv_state(lines, dim, npos, layout, seed=29)

    table = torch.zeros((n_reqs, k_max), dtype=torch.int32, device=DEV)
    nacc = torch.ones(n_reqs, dtype=torch.int32, device=DEV)
    for r, qlen in enumerate(lens):
        if qlen > 0:
            table[r, 0] = r + 1
            nacc[r] = (r % k_max) + 1
    csi = table[:, 0]  # strided column-0 view like vLLM's spec_state_indices_tensor[:, 0]
    cu = _cu_seqlens(lens)

    # Reference: run each active request individually
    ref_st = st0.clone()
    ref_out = torch.zeros_like(x)
    bos = 0
    for r, qlen in enumerate(lens):
        eos = bos + qlen
        if qlen > 0:
            cu1 = torch.tensor([0, qlen], dtype=torch.int32, device=DEV)
            out1 = torch.empty(qlen, dim, dtype=torch.bfloat16, device=DEV)
            torch.ops.strix.causal_conv1d_update_bf16(
                out1,
                x[bos:eos].contiguous(),
                w,
                bias,
                ref_st,
                csi[r : r + 1],
                nacc[r : r + 1],
                cu1,
                0,
                True,
                silu,
            )
            ref_out[bos:eos] = out1
        bos = eos

    st = st0.clone()
    if inplace:
        out = x.clone()
        x_in = out
    else:
        x_in = x
        out = torch.full_like(x, float("nan"))

    torch.ops.strix.causal_conv1d_update_bf16(
        out, x_in, w, bias, st, csi, nacc, cu, 0, True, silu
    )

    active_tokens = sum(lens)
    assert torch.equal(out[:active_tokens], ref_out[:active_tokens])
    if active_tokens < total_tokens:
        assert torch.equal(
            out[active_tokens:], torch.zeros_like(out[active_tokens:])
        )
    assert torch.equal(st, ref_st)


@_NEEDS_GPU
@pytest.mark.parametrize("layout", ["SD", "DS"])
@pytest.mark.parametrize(
    "lens,nd_tok",
    [
        ([1, 5, 2, 4, 1, 3, 5, 2], 23),
        ([1, 5, 2, 4, 0, 0, 0, 0], 32),
    ],
)
def test_short_conv_varlen_matches_individual(
    layout: str, lens: list[int], nd_tok: int
):
    torch.manual_seed(31)
    dim, width, k_max = 2048, 3, 5  # LFM2.5-24B geometry
    npos = (width - 1) + (k_max - 1)
    n_reqs = len(lens)
    lines = n_reqs + 3
    bcx = torch.randn(nd_tok, 3 * dim, device=DEV).bfloat16().contiguous()
    w = (torch.randn(dim, width, device=DEV) * 0.5).bfloat16().contiguous()
    bias = (torch.randn(dim, device=DEV) * 0.1).bfloat16().contiguous()
    st0 = _make_conv_state(lines, dim, npos, layout, seed=37)

    idx = torch.zeros((n_reqs, k_max), dtype=torch.int32, device=DEV)
    nacc = torch.ones(n_reqs, dtype=torch.int32, device=DEV)
    for r, qlen in enumerate(lens):
        if qlen > 0:
            idx[r, 0] = r + 1
            nacc[r] = (r % k_max) + 1
    qsl = _cu_seqlens(lens)

    # Reference: run each active request individually
    ref_st = st0.clone()
    ref_y = torch.zeros((nd_tok, dim), dtype=torch.bfloat16, device=DEV)
    bos = 0
    for r, qlen in enumerate(lens):
        eos = bos + qlen
        if qlen > 0:
            qsl1 = torch.tensor([0, qlen], dtype=torch.int32, device=DEV)
            y1 = torch.empty((qlen, dim), dtype=torch.bfloat16, device=DEV)
            torch.ops.strix.short_conv_bf16(
                y1,
                bcx[bos:eos].contiguous(),
                w,
                bias,
                ref_st,
                qlen,
                idx[r : r + 1],
                qsl1,
                nacc[r : r + 1],
                None,
                None,
                None,
                0,
            )
            ref_y[bos:eos] = y1
        bos = eos

    st = st0.clone()
    y = torch.full((nd_tok, dim), float("nan"), dtype=torch.bfloat16, device=DEV)
    torch.ops.strix.short_conv_bf16(
        y, bcx, w, bias, st, nd_tok, idx, qsl, nacc, None, None, None, 0
    )

    active_tokens = sum(lens)
    assert torch.equal(y[:active_tokens], ref_y[:active_tokens])
    if active_tokens < nd_tok:
        assert torch.equal(y[active_tokens:], torch.zeros_like(y[active_tokens:]))
    assert torch.equal(st, ref_st)


# ---------------------------------------------------------------------------
# 4. CUDA-graph capture & replay with changing query_start_loc across replays
# ---------------------------------------------------------------------------


_REPLAY_PATTERNS = [
    [1, 8, 2, 5, 1, 7, 3, 4],  # 31 tokens, 1 trailing pad
    [8, 1, 4, 2, 0, 0, 0, 0],  # 15 tokens, 4 padded slots
    [4, 4, 4, 4, 4, 4, 4, 4],  # 32 tokens, uniform full
    [1, 0, 0, 0, 0, 0, 0, 0],  # 1 token, 7 padded slots
]


@_NEEDS_GPU
def test_gdn_mtp_varlen_cuda_graph_replay():
    """Capture ONE fixed (B_max=8, T_cap=32) FULL CUDA graph for
    gdn_decode_mtp_bf16 and replay it with 4 different query_start_loc patterns."""
    torch.manual_seed(101)
    h, hv, b_max, t_cap, si_width = 16, 32, 8, 32, 8
    slots = 1 + b_max * si_width
    scale, eps = D**-0.5, 1e-6

    mixed = torch.randn(t_cap, (2 * h + hv) * D, device=DEV).bfloat16()
    a = torch.randn(t_cap, hv, device=DEV).bfloat16()
    b = torch.randn(t_cap, hv, device=DEV).bfloat16()
    a_log = torch.rand(hv, device=DEV)
    dt_bias = torch.randn(hv, device=DEV)
    gate = torch.randn(t_cap, hv, D, device=DEV).bfloat16()
    norm_w = torch.rand(D, device=DEV)
    state_init = (torch.randn(slots, hv, D, D, device=DEV) * 0.1).float()

    # Persistent graph buffers
    si_buf = torch.zeros((b_max, si_width), dtype=torch.int32, device=DEV)
    cu_buf = _cu_seqlens([4] * b_max)
    acc_buf = torch.ones(b_max, dtype=torch.int32, device=DEV)
    state_buf = state_init.clone()
    out_buf = torch.empty((t_cap, hv, D), dtype=torch.bfloat16, device=DEV)

    # Warmup & capture
    torch.ops.strix.gdn_decode_mtp_bf16(
        mixed, a, b, a_log, dt_bias, si_buf, cu_buf, acc_buf, state_buf,
        gate, norm_w, out_buf, scale, eps, "silu",
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.gdn_decode_mtp_bf16(
            mixed, a, b, a_log, dt_bias, si_buf, cu_buf, acc_buf, state_buf,
            gate, norm_w, out_buf, scale, eps, "silu",
        )

    for step, lens in enumerate(_REPLAY_PATTERNS):
        # Refresh persistent buffers in-place (just as AdaptiveVerificationManager
        # + GDNAttentionMetadataBuilder do before graph replay).
        state_buf.copy_(state_init)
        out_buf.fill_(float("nan"))
        cu_buf.copy_(_cu_seqlens(lens))
        si_buf.zero_()
        acc_buf.fill_(1)
        nxt = 1
        for r, ql in enumerate(lens):
            if ql > 0:
                si_buf[r] = torch.arange(
                    nxt, nxt + si_width, dtype=torch.int32, device=DEV
                )
                nxt += si_width
                acc_buf[r] = ((r + step) % si_width) + 1

        g.replay()
        torch.cuda.synchronize()

        ref_out, ref_state = _run_mtp_individually(
            mixed, a, b, a_log, dt_bias, si_buf, lens, acc_buf, state_init,
            gate, norm_w, scale, eps, "silu",
        )
        active = sum(lens)
        assert torch.equal(out_buf[:active], ref_out[:active])
        if active < t_cap:
            assert torch.equal(
                out_buf[active:], torch.zeros_like(out_buf[active:])
            )
        assert torch.equal(state_buf, ref_state)


@_NEEDS_GPU
def test_gdn_recoverssm_verify_varlen_cuda_graph_replay():
    """Capture ONE fixed (B_max=8, T_cap=32) graph for gdn_recoverssm_verify_bf16
    with int32 state_indices and replay across changing query_start_loc."""
    torch.manual_seed(102)
    h, hv, b_max, t_cap, rec_len = 16, 32, 8, 32, 8
    blocks = b_max + 2
    scale = D**-0.5

    q = torch.randn(t_cap, h, D, device=DEV).bfloat16()
    k = torch.randn(t_cap, h, D, device=DEV).bfloat16()
    v = torch.randn(t_cap, hv, D, device=DEV).bfloat16()
    a = torch.randn(t_cap, hv, device=DEV).bfloat16()
    b = torch.randn(t_cap, hv, device=DEV).bfloat16()
    a_log = torch.rand(hv, device=DEV)
    dt_bias = torch.randn(hv, device=DEV)
    state = (torch.randn(blocks, hv, D, D, device=DEV) * 0.1).float()

    cu_buf = _cu_seqlens([4] * b_max)
    idx_buf = torch.zeros(b_max, dtype=torch.int32, device=DEV)
    corr_buf = torch.full((blocks, hv, rec_len, D), -7.0, device=DEV)
    keys_buf = torch.full((blocks, h, rec_len, D), -7.0, device=DEV)
    dec_buf = torch.full((blocks, hv, rec_len), -7.0, device=DEV)
    out_buf = torch.empty((t_cap, hv, D), dtype=torch.bfloat16, device=DEV)

    torch.ops.strix.gdn_recoverssm_verify_bf16(
        q, k, v, a, b, a_log, dt_bias, state, corr_buf, keys_buf, dec_buf,
        cu_buf, idx_buf, out_buf, scale, 0,
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.gdn_recoverssm_verify_bf16(
            q, k, v, a, b, a_log, dt_bias, state, corr_buf, keys_buf, dec_buf,
            cu_buf, idx_buf, out_buf, scale, 0,
        )

    for lens in _REPLAY_PATTERNS:
        cu_buf.copy_(_cu_seqlens(lens))
        idx_buf.copy_(
            torch.tensor(
                [r + 1 if ql > 0 else 0 for r, ql in enumerate(lens)],
                dtype=torch.int32,
                device=DEV,
            )
        )
        corr_buf.fill_(-7.0)
        keys_buf.fill_(-7.0)
        dec_buf.fill_(-7.0)
        out_buf.fill_(float("nan"))

        g.replay()
        torch.cuda.synchronize()

        ref_out, ref_c, ref_k, ref_d = _run_recoverssm_verify_individually(
            q, k, v, a, b, a_log, dt_bias, state, lens, idx_buf, rec_len, scale
        )
        active = sum(lens)
        assert torch.equal(out_buf[:active], ref_out[:active])
        if active < t_cap:
            assert torch.equal(
                out_buf[active:], torch.zeros_like(out_buf[active:])
            )
        assert torch.equal(corr_buf, ref_c)
        assert torch.equal(keys_buf, ref_k)
        assert torch.equal(dec_buf, ref_d)


@_NEEDS_GPU
def test_conv_and_short_conv_varlen_cuda_graph_replay():
    """Capture ONE fixed (B_max=8, T_cap=32) graph for both
    causal_conv1d_update_bf16 (GDN) and short_conv_bf16 (LFM2.5) and replay
    with changing query_start_loc across replays."""
    torch.manual_seed(103)
    b_max, t_cap, dim, width = 8, 32, 1024, 4
    k_max = 8
    npos = (width - 1) + (k_max - 1)
    lines = b_max + 2

    x = torch.randn(t_cap, dim, device=DEV).bfloat16().contiguous()
    bcx = torch.randn(t_cap, 3 * dim, device=DEV).bfloat16().contiguous()
    w4 = (torch.randn(dim, width, device=DEV) * 0.5).bfloat16().contiguous()
    bias = (torch.randn(dim, device=DEV) * 0.1).bfloat16().contiguous()
    st_init = _make_conv_state(lines, dim, npos, "SD", seed=107)

    cu_buf = _cu_seqlens([4] * b_max)
    idx_buf = torch.zeros((b_max, k_max), dtype=torch.int32, device=DEV)
    nacc_buf = torch.ones(b_max, dtype=torch.int32, device=DEV)
    st_conv_buf = st_init.clone()
    out_conv_buf = torch.empty_like(x)
    st_sc_buf = st_init.clone()
    out_sc_buf = torch.empty((t_cap, dim), dtype=torch.bfloat16, device=DEV)

    torch.ops.strix.causal_conv1d_update_bf16(
        out_conv_buf, x, w4, bias, st_conv_buf, idx_buf[:, 0], nacc_buf, cu_buf,
        0, True, True,
    )
    torch.ops.strix.short_conv_bf16(
        out_sc_buf, bcx, w4, bias, st_sc_buf, t_cap, idx_buf, cu_buf, nacc_buf,
        None, None, None, 0,
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.causal_conv1d_update_bf16(
            out_conv_buf, x, w4, bias, st_conv_buf, idx_buf[:, 0], nacc_buf,
            cu_buf, 0, True, True,
        )
        torch.ops.strix.short_conv_bf16(
            out_sc_buf, bcx, w4, bias, st_sc_buf, t_cap, idx_buf, cu_buf,
            nacc_buf, None, None, None, 0,
        )

    for step, lens in enumerate(_REPLAY_PATTERNS):
        cu_buf.copy_(_cu_seqlens(lens))
        idx_buf.zero_()
        nacc_buf.fill_(1)
        for r, ql in enumerate(lens):
            if ql > 0:
                idx_buf[r, 0] = r + 1
                nacc_buf[r] = ((r + step) % k_max) + 1
        st_conv_buf.copy_(st_init)
        out_conv_buf.fill_(float("nan"))
        st_sc_buf.copy_(st_init)
        out_sc_buf.fill_(float("nan"))

        g.replay()
        torch.cuda.synchronize()

        # Eager references
        st_conv_ref = st_init.clone()
        out_conv_ref = torch.full_like(x, float("nan"))
        torch.ops.strix.causal_conv1d_update_bf16(
            out_conv_ref, x, w4, bias, st_conv_ref, idx_buf[:, 0], nacc_buf,
            cu_buf, 0, True, True,
        )
        st_sc_ref = st_init.clone()
        out_sc_ref = torch.full_like(out_sc_buf, float("nan"))
        torch.ops.strix.short_conv_bf16(
            out_sc_ref, bcx, w4, bias, st_sc_ref, t_cap, idx_buf, cu_buf,
            nacc_buf, None, None, None, 0,
        )
        active = sum(lens)
        assert torch.equal(out_conv_buf, out_conv_ref)
        assert torch.equal(st_conv_buf, st_conv_ref)
        assert torch.equal(out_sc_buf, out_sc_ref)
        assert torch.equal(st_sc_buf, st_sc_ref)
        if active < t_cap:
            assert torch.equal(
                out_conv_buf[active:], torch.zeros_like(out_conv_buf[active:])
            )
            assert torch.equal(
                out_sc_buf[active:], torch.zeros_like(out_sc_buf[active:])
            )


# ---------------------------------------------------------------------------
# 5. CPU contract tests for strix_vllm.gdn varlen wrappers
# ---------------------------------------------------------------------------


def test_gdn_mtp_unsupported_accepts_padded_cu_seqlens():
    """mtp_decode_unsupported allows oversized persistent cu_seqlens (>= n + 1)
    and rejects undersized ones (< n + 1)."""
    from strix_vllm.gdn import mtp_decode_unsupported

    h, hv, n, s, t = 4, 8, 4, 8, 12
    mixed = torch.zeros(t, (2 * h + hv) * D, dtype=torch.bfloat16)
    a = torch.zeros(t, hv, dtype=torch.bfloat16)
    b = torch.zeros(t, hv, dtype=torch.bfloat16)
    a_log = torch.zeros(hv, dtype=torch.float32)
    dt_bias = torch.zeros(hv, dtype=torch.float32)
    si = torch.zeros((n, s), dtype=torch.int32)
    cu_exact = torch.zeros(n + 1, dtype=torch.int32)
    cu_padded = torch.zeros(n + 5, dtype=torch.int32)
    cu_short = torch.zeros(n, dtype=torch.int32)
    acc = torch.ones(n, dtype=torch.int32)
    acc_padded = torch.ones(n + 4, dtype=torch.int32)
    state = torch.zeros((4, hv, D, D), dtype=torch.float32)
    gate = torch.zeros((t, hv, D), dtype=torch.bfloat16)
    norm_w = torch.ones(D, dtype=torch.float32)
    out = torch.zeros((t, hv, D), dtype=torch.bfloat16)

    assert (
        mtp_decode_unsupported(
            mixed, a, b, a_log, dt_bias, si, cu_exact, acc, state, gate,
            norm_w, out, "silu",
        )
        is None
    )
    assert (
        mtp_decode_unsupported(
            mixed, a, b, a_log, dt_bias, si, cu_padded, acc_padded, state, gate,
            norm_w, out, "silu",
        )
        is None
    )
    assert (
        mtp_decode_unsupported(
            mixed, a, b, a_log, dt_bias, si, cu_short, acc, state, gate,
            norm_w, out, "silu",
        )
        == "request counts differ"
    )


def test_gdn_conv_update_wrapper_falls_back_on_cpu_and_bad_shapes():
    """_wrap_conv_update cleanly falls back to Triton on CPU / unsupported
    widths and sets strix_wrapped=True."""
    from strix_vllm.gdn import _wrap_conv_update

    calls = []

    def orig(x, *args, **kwargs):
        calls.append((x.shape, kwargs.get("query_start_loc")))
        return x

    wrapped = _wrap_conv_update(orig)
    assert getattr(wrapped, "strix_wrapped", False) is True

    x = torch.zeros(8, 64, dtype=torch.bfloat16)
    st = torch.zeros(4, 64, 10, dtype=torch.bfloat16)
    w = torch.zeros(64, 4, dtype=torch.bfloat16)
    csi = torch.tensor([1, 2], dtype=torch.int32)
    qsl = torch.tensor([0, 3, 8], dtype=torch.int32)
    out = wrapped(x, st, w, activation="silu", conv_state_indices=csi, query_start_loc=qsl)
    assert out is x
    assert len(calls) == 1


def test_recoverssm_verify_wrapper_zero_copy_int32_and_fallback(monkeypatch):
    """_wrap_recoverssm_verify preserves int32 state_indices without casting to
    int64, and falls back to Triton when query_start_loc is too short."""
    from strix_vllm.gdn import _wrap_recoverssm_verify

    seen_hip = []
    seen_triton = []

    def fake_hip(*args):
        seen_hip.append(args)

    def fake_triton(*args):
        seen_triton.append(args)
        return torch.zeros_like(args[2])

    # Provide a fake torch.ops.strix.gdn_recoverssm_verify_bf16 and vllm NULL_BLOCK_ID
    monkeypatch.setattr(
        torch.ops.strix, "gdn_recoverssm_verify_bf16", fake_hip, raising=False
    )
    import sys

    fake_utils = SimpleNamespace(NULL_BLOCK_ID=0)
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.utils", fake_utils)

    verify = _wrap_recoverssm_verify(fake_triton)
    h, hv, t, n, s = 2, 4, 5, 2, 8
    q = torch.zeros(1, t, h, D, dtype=torch.bfloat16)
    k = torch.zeros(1, t, h, D, dtype=torch.bfloat16)
    v = torch.zeros(1, t, hv, D, dtype=torch.bfloat16)
    a = torch.zeros(t, hv, dtype=torch.bfloat16)
    b = torch.zeros(t, hv, dtype=torch.bfloat16)
    a_log = torch.zeros(hv, dtype=torch.float32)
    dt_bias = torch.zeros(hv, dtype=torch.float32)
    state = torch.zeros(4, hv, D, D, dtype=torch.float32)
    corr = torch.zeros(4, hv, s, D, dtype=torch.float32)
    keys = torch.zeros(4, h, s, D, dtype=torch.float32)
    decays = torch.zeros(4, hv, s, dtype=torch.float32)
    cu = torch.tensor([0, 2, 5], dtype=torch.int32)
    table = torch.tensor([[1, 9], [2, 9]], dtype=torch.int32)
    si = table[:, 0]  # strided int32 view

    verify(q, k, v, a, b, a_log, dt_bias, state, corr, keys, decays, cu, si, s)
    assert len(seen_hip) == 1
    assert len(seen_triton) == 0
    # qsl and si passed zero-copy with exact original tensor identities
    assert seen_hip[0][11] is cu
    assert seen_hip[0][12] is si
    assert seen_hip[0][12].dtype == torch.int32

    # Undersized query_start_loc falls back cleanly to Triton
    verify(
        q, k, v, a, b, a_log, dt_bias, state, corr, keys, decays, cu[:2], si, s
    )
    assert len(seen_triton) == 1
