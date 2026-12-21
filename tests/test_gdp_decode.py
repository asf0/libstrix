# SPDX-License-Identifier: GPL-3.0-only
"""`strix::gdp_decode_bf16` vs the fork's FP32 Householder recurrence.

Mistral 5's `MistralGDPAttention` decode (NemoChonk-Nano-95B-A7B's 64 GDP
layers): a token's U Householder updates on its [64, 128] head state in one
launch, in place of the U `fused_recurrent_gated_delta_rule` steps vLLM expands
them into. No vLLM kernel is called here: the reference is the direct
recurrence the fork's `_reference_window` pins
(tests/models/mistral/test_mistral_large5_amd_gdp.py), in fp32, over the same
ragged windows, paged pool and speculative slot rows.

Beyond the happy path this file covers NemoChonk-Nano's 24/24 heads at U 1..3
and the GQA ratios (1/4, 2/8), fp32 and bf16 states, a strided pool
(`backing[::2]`), the non-dense packed split views the model hands the kernel
(plus strided g / beta), an empty batch, empty sequences inside a ragged batch,
CUDA-graph padding rows, null slots (`state_idx <= 0`), a speculative window
whose read slot is also a write slot, CUDA-graph capture and replay with
updating state / indices buffers, and the Meta kernel under FakeTensorMode.
"""

import itertools

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(
    not strix.is_supported_device(), reason="needs gfx1151"
)

K, V = 128, 64
DEV = "cuda"
# vLLM's NULL_BLOCK_ID: a slot <= 0 is padding, read and written by nothing.
NULL_BLOCK_ID = 0
# Every other backing row is a pool slot, so 20 rows are slots 0..9.
BACKING, SLOTS = 20, 10

# NemoChonk-Nano-95B-A7B's GDP layers, then the GQA ratios.
GEOMETRIES = [
    (24, 24, 3),
    (24, 24, 1),
    (24, 24, 2),
    (1, 4, 3),
    (2, 8, 3),
]


def _strided(t: torch.Tensor) -> torch.Tensor:
    """The same values in a stride-2 view (the kernel reads strides)."""
    wide = t.new_zeros(*t.shape[:-1], t.size(-1) * 2)
    wide[..., ::2] = t
    return wide[..., ::2]


def _inputs(
    tokens: int,
    hk: int,
    hv: int,
    updates: int,
    seed: int = 0,
    strided: bool = False,
):
    """Packed projection slices, as the model's own forward hands them over.

    q, k and v come out of one fused projection, so their token strides are not
    dense; `strided` keeps g and beta stride-2 as well.
    """
    torch.manual_seed(seed)
    columns = [hk * K, hk * updates * K, hv * updates * V]
    packed = torch.randn(tokens, sum(columns) + 32, device=DEV, dtype=torch.bfloat16)
    q, k, v, _ = packed.split([*columns, 32], dim=-1)
    logits = torch.randn(tokens, hv * (1 + updates), device=DEV)
    decay, beta = logits.split([hv, hv * updates], dim=-1)
    g = -0.4 * torch.nn.functional.softplus(decay)
    beta = beta.unflatten(-1, (hv, updates)).sigmoid()
    if strided:
        g, beta = _strided(g), _strided(beta)
    return (
        q.unflatten(-1, (hk, K)),
        k.unflatten(-1, (hk, updates, K)),
        v.unflatten(-1, (hv, updates, V)),
        g,
        beta,
    )


def _pool(hv: int, state_dtype: torch.dtype, seed: int = 3):
    """A paged pool: 20 backing rows, every other one in use."""
    torch.manual_seed(seed)
    backing = (0.05 * torch.randn(BACKING, hv, V, K, device=DEV)).to(state_dtype)
    return backing, backing[::2]


def _reference_window(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct FP32 Householder recurrence, including each token's snapshot."""
    state = initial_state.float()
    if not q.size(0):
        return state.new_empty(0, *v.shape[1::2]), state.new_empty(0, *state.shape)
    heads_per_qk = v.size(1) // q.size(1)
    q, k = [
        (
            x.float() * (x.float().square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        ).repeat_interleave(heads_per_qk, dim=1)
        for x in (q, k)
    ]
    outputs, states = [], []
    for t in range(q.size(0)):
        state = state * g[t, :, None, None].exp()
        for u in range(k.size(2)):
            key = k[t, :, u, None, :]
            residual = v[t, :, u].float() - (state * key).sum(-1)
            state = state + (residual * beta[t, :, u, None])[:, :, None] * key
        states.append(state)
        outputs.append((state * q[t, :, None, :]).sum(-1) * q.size(-1) ** -0.5)
    return torch.stack(outputs), torch.stack(states)


def _reference_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    pool: torch.Tensor,
    rows: torch.Tensor,
    offsets: list[int],
    accepted: torch.Tensor | None = None,
    tokens: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The window reference over the pool, padding rows and null slots included."""
    tokens = q.size(0) if tokens is None else tokens
    want = pool.clone()
    out = torch.zeros(tokens, v.size(1), V, device=DEV, dtype=torch.float32)
    for b, (start, end) in enumerate(itertools.pairwise(offsets)):
        if start == end:
            continue
        first = int(rows[b][0 if accepted is None else int(accepted[b]) - 1])
        if first <= NULL_BLOCK_ID:
            continue
        window, snapshots = _reference_window(
            *(x[start:end] for x in (q, k, v, g, beta)), pool[first]
        )
        out[start:end] = window
        for j, snapshot in enumerate(snapshots):
            slot = int(rows[b][j])
            if slot > NULL_BLOCK_ID:
                want[slot] = snapshot.to(pool.dtype)
    return out, want


def _call(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    pool: torch.Tensor,
    rows: torch.Tensor,
    offsets: torch.Tensor,
    accepted: torch.Tensor | None = None,
    tokens: int | None = None,
) -> torch.Tensor:
    """The op's window, with NaN in every row it must write."""
    tokens = q.size(0) if tokens is None else tokens
    out = torch.full(
        (tokens, v.size(1), V), float("nan"), device=DEV, dtype=torch.bfloat16
    )
    torch.ops.strix.gdp_decode_bf16(out, q, k, v, g, beta, pool, rows, offsets, accepted)
    return out


def _check(
    got_out: torch.Tensor,
    got_pool: torch.Tensor,
    want_out: torch.Tensor,
    want_pool: torch.Tensor,
    state_dtype: torch.dtype,
    live: int | None = None,
    untouched: tuple[int, ...] = (),
) -> None:
    """The window's rows and the pool, plus the slots nothing may touch."""
    rows = slice(None, live)
    torch.testing.assert_close(
        got_out.float()[rows], want_out[rows], atol=2e-2, rtol=2e-2
    )
    if live is not None:
        assert not got_out.float()[live:].any(), "padding rows must be zeroed"
    if state_dtype == torch.float32:
        atol, rtol = 2e-3, 5e-3
    else:
        atol, rtol = 2e-2, 2e-2
    torch.testing.assert_close(got_pool.float(), want_pool.float(), atol=atol, rtol=rtol)
    for slot in untouched:
        assert torch.equal(got_pool[slot], want_pool[slot])


def _offsets(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, device=DEV, dtype=torch.int32)


def _rows(values: list[list[int]]) -> torch.Tensor:
    return torch.tensor(values, device=DEV, dtype=torch.int32)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("hk", "hv", "updates"), GEOMETRIES)
def test_matches_reference(hk, hv, updates, state_dtype):
    """NemoChonk-Nano's geometry and the GQA ratios, on a strided pool."""
    offsets, rows = _offsets([0, 2, 4]), _rows([[3, 4, 5], [6, 7, 8]])
    q, k, v, g, beta = _inputs(4, hk, hv, updates, seed=10 + hv + updates)
    backing, pool = _pool(hv, state_dtype)
    want_backing = backing.clone()

    out = _call(q, k, v, g, beta, pool, rows, offsets)

    want_out, want_pool = _reference_decode(
        q, k, v, g, beta, want_backing[::2], rows, [0, 2, 4]
    )
    _check(out, pool, want_out, want_pool, state_dtype, untouched=(0, 1, 2, 9))
    # The unused backing rows between pool slots stay byte-identical.
    torch.testing.assert_close(
        backing[1::2].float(), want_backing[1::2].float(), atol=0, rtol=0
    )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_strided_g_and_beta(state_dtype):
    """g and beta are read through their strides, not made dense first."""
    offsets, rows = _offsets([0, 2, 4]), _rows([[2, 3, 4], [5, 6, 7]])
    q, k, v, g, beta = _inputs(4, 2, 8, 3, seed=21, strided=True)
    assert g.stride(1) != 1 and beta.stride(2) != 1
    backing, pool = _pool(8, state_dtype)
    want_backing = backing.clone()

    out = _call(q, k, v, g, beta, pool, rows, offsets)

    want_out, want_pool = _reference_decode(
        q, k, v, g, beta, want_backing[::2], rows, [0, 2, 4]
    )
    _check(out, pool, want_out, want_pool, state_dtype)


def test_single_token_windows():
    """The non-speculative decode: one token per request, a one-column row."""
    offsets, rows = _offsets([0, 1, 2]), _rows([[2], [5]])
    q, k, v, g, beta = _inputs(2, 2, 8, 3, seed=31)
    backing, pool = _pool(8, torch.float32)
    want_backing = backing.clone()

    out = _call(q, k, v, g, beta, pool, rows, offsets)

    want_out, want_pool = _reference_decode(
        q, k, v, g, beta, want_backing[::2], rows, [0, 1, 2]
    )
    _check(out, pool, want_out, want_pool, torch.float32, untouched=(0, 1, 3, 4))


def test_empty_batch():
    """No request, no rows: nothing to launch and nothing to write."""
    q, k, v, g, beta = _inputs(0, 2, 8, 3, seed=41)
    backing, pool = _pool(8, torch.float32)
    before = backing.clone()
    rows = torch.empty(0, 3, device=DEV, dtype=torch.int32)

    out = _call(q, k, v, g, beta, pool, rows, _offsets([0]))

    assert out.shape == (0, 8, V)
    assert torch.equal(backing, before)


def test_empty_sequences_in_a_ragged_batch():
    """An empty sequence owns no rows and writes no state."""
    offsets = _offsets([0, 3, 5, 5])
    rows = _rows([[1, 2, 3], [4, 5, 6], [0, 0, 0]])
    q, k, v, g, beta = _inputs(5, 2, 8, 3, seed=51)
    backing, pool = _pool(8, torch.bfloat16)
    want_backing = backing.clone()

    out = _call(q, k, v, g, beta, pool, rows, offsets)

    want_out, want_pool = _reference_decode(
        q, k, v, g, beta, want_backing[::2], rows, [0, 3, 5, 5]
    )
    _check(out, pool, want_out, want_pool, torch.bfloat16)


def test_padded_rows_are_zeroed():
    """CUDA-graph padding (`t >= query_start_loc[-1]`) reads and writes nothing."""
    offsets, rows = _offsets([0, 2, 3]), _rows([[3, 4, 5], [6, 7, 8]])
    q, k, v, g, beta = _inputs(6, 2, 8, 3, seed=61)
    backing, pool = _pool(8, torch.float32)
    want_backing = backing.clone()

    out = _call(q, k, v, g, beta, pool, rows, offsets, tokens=6)

    want_out, want_pool = _reference_decode(
        q, k, v, g, beta, want_backing[::2], rows, [0, 2, 3], tokens=6
    )
    _check(out, pool, want_out, want_pool, torch.float32, live=3)
    assert torch.equal(out[3:], torch.zeros_like(out[3:]))


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_null_write_slot_skips_that_token(state_dtype):
    """A null write slot is skipped for its own token only."""
    offsets, rows = _offsets([0, 2, 4]), _rows([[3, 0, 4], [5, 6, 7]])
    q, k, v, g, beta = _inputs(4, 2, 8, 3, seed=71)
    backing, pool = _pool(8, state_dtype)
    want_backing = backing.clone()

    out = _call(q, k, v, g, beta, pool, rows, offsets)

    want_out, want_pool = _reference_decode(
        q, k, v, g, beta, want_backing[::2], rows, [0, 2, 4]
    )
    _check(out, pool, want_out, want_pool, state_dtype, untouched=(0, 1, 2, 4, 7))


def test_null_start_slot_zeroes_the_window():
    """`state_idx <= 0` is vLLM's NULL_BLOCK_ID: zero output, untouched pool."""
    offsets, rows = _offsets([0, 3]), _rows([[0, 0, 0]])
    q, k, v, g, beta = _inputs(3, 2, 8, 3, seed=81)
    backing, pool = _pool(8, torch.float32)
    before = backing.clone()

    out = _call(q, k, v, g, beta, pool, rows, offsets)

    assert not out.any()
    assert torch.equal(backing, before)


def test_speculative_window_reading_its_own_write_slot():
    """`accepted=2` reads row 1's slot (4) while the window writes it: the state
    is read once, so the recurrence starts from the request's start state."""
    offsets = _offsets([0, 3, 5, 5])
    rows = _rows([[1, 4, 5], [2, 3, 6], [0, 0, 0]])
    accepted = torch.tensor([2, 3, 1], device=DEV, dtype=torch.int32)
    q, k, v, g, beta = _inputs(7, 2, 8, 3, seed=91)
    backing, pool = _pool(8, torch.float32)
    want_backing = backing.clone()
    start_rows = want_backing.clone()

    out = _call(q, k, v, g, beta, pool, rows, offsets, accepted, tokens=7)

    want_out, want_pool = _reference_decode(
        q, k, v, g, beta, want_backing[::2], rows, [0, 3, 5, 5], accepted, tokens=7
    )
    _check(out, pool, want_out, want_pool, torch.float32, live=5)
    # Slot 4 is row 0's read slot and its second token's write slot: it ends up
    # holding that token's snapshot, not the state the window started from.
    assert not torch.equal(pool[4], start_rows[::2][4])
    assert torch.equal(pool[0], start_rows[::2][0])


def test_cuda_graph_capture_and_replay():
    """Replays follow the state, the decay and the slot rows updated in place."""
    hk, hv, updates = 2, 8, 3
    offsets = [0, 3, 5]
    rows = _rows([[3, 4, 5], [6, 7, 8]])
    starts = _offsets(offsets)
    tokens = 6
    q, k, v, g, beta = _inputs(tokens, hk, hv, updates, seed=101)
    backing, pool = _pool(hv, torch.float32)
    out = torch.empty(tokens, hv, V, device=DEV, dtype=torch.bfloat16)

    # Warm up outside the graph, then capture one window.
    torch.ops.strix.gdp_decode_bf16(out, q, k, v, g, beta, pool, rows, starts, None)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.strix.gdp_decode_bf16(out, q, k, v, g, beta, pool, rows, starts, None)

    initial = pool.clone()
    start_backing = backing.clone()
    for shift in (1, 2):
        rows.copy_(_rows([[3 + shift, 4, 5], [6, 7, 8]]))
        g.copy_(g * 0.5)
        pool.copy_(initial)
        graph.replay()
        torch.cuda.synchronize()

        want_out, want_pool = _reference_decode(
            q, k, v, g, beta, initial, rows, offsets, tokens=tokens
        )
        _check(out, pool, want_out, want_pool, torch.float32, live=5)
        # The replay wrote through the strided pool, not a dense copy of it.
        assert not torch.equal(backing[::2], start_backing[::2])


def test_fake_tensor_mode():
    """Every strix op has a Meta kernel: the window records no guard."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    tokens, hk, hv, updates = 5, 2, 8, 3
    with FakeTensorMode():
        q = torch.empty((tokens, hk, K), device=DEV, dtype=torch.bfloat16)
        k = torch.empty((tokens, hk, updates, K), device=DEV, dtype=torch.bfloat16)
        v = torch.empty((tokens, hv, updates, V), device=DEV, dtype=torch.bfloat16)
        g = torch.empty((tokens, hv), device=DEV, dtype=torch.float32)
        beta = torch.empty((tokens, hv, updates), device=DEV, dtype=torch.float32)
        out = torch.empty((tokens, hv, V), device=DEV, dtype=torch.bfloat16)
        backing = torch.empty((BACKING, hv, V, K), device=DEV, dtype=torch.float32)
        rows = torch.empty((2, 3), device=DEV, dtype=torch.int32)
        starts = torch.empty((3,), device=DEV, dtype=torch.int32)
        accepted = torch.empty((2,), device=DEV, dtype=torch.int32)
        assert (
            torch.ops.strix.gdp_decode_bf16(
                out, q, k, v, g, beta, backing[::2], rows, starts, accepted
            )
            is None
        )
        assert (
            torch.ops.strix.gdp_decode_bf16(
                out, q, k, v, g, beta, backing[::2], rows, starts, None
            )
            is None
        )
        gl = torch.empty((tokens, hv + hv * updates), device=DEV, dtype=torch.bfloat16)
        al = torch.empty((hv,), device=DEV, dtype=torch.float32)
        db = torch.empty((hv,), device=DEV, dtype=torch.float32)
        assert (
            torch.ops.strix.gdp_decode_fused_gates_bf16(
                out, q, k, v, gl, al, db, -5.0, backing[::2], rows, starts, accepted
            )
            is None
        )


@pytest.mark.parametrize("updates", [1, 2, 3])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("lb", [None, -2.5])
def test_gdp_decode_fused_gates_parity(updates, state_dtype, gate_dtype, lb):
    """gdp_decode_fused_gates_bf16 matches gdp_gates + gdp_decode_bf16."""
    tokens, hk, hv = 5, 2, 8
    offsets, rows = _offsets([0, 2, 5]), _rows([[2, 3, 4], [5, 6, 7]])
    q, k, v, _, _ = _inputs(tokens, hk, hv, updates, seed=91)
    gen = torch.Generator(device=DEV).manual_seed(97)
    gl_buf = torch.randn(
        (tokens, hv + hv * updates + 16), device=DEV, dtype=gate_dtype, generator=gen
    )
    gl = gl_buf[:, : hv + hv * updates]  # strided gate_logits
    a_log = torch.randn((hv,), device=DEV, dtype=torch.float32, generator=gen)
    dt_bias = torch.randn((hv,), device=DEV, dtype=torch.float32, generator=gen)
    backing_ref, pool_ref = _pool(8, state_dtype)
    backing_got, pool_got = backing_ref.clone(), None
    pool_got = backing_got[::2]

    g_ref, beta_ref = torch.ops.strix.gdp_gates(gl, a_log, dt_bias, hv, updates, lb)
    out_ref = _call(q, k, v, g_ref, beta_ref, pool_ref, rows, offsets)
    out_got = torch.empty((tokens, hv, V), device=DEV, dtype=torch.bfloat16)
    torch.ops.strix.gdp_decode_fused_gates_bf16(
        out_got, q, k, v, gl, a_log, dt_bias, lb, pool_got, rows, offsets, None
    )
    _check(out_got, pool_got, out_ref.float(), pool_ref.float(), state_dtype)


def test_gdp_decode_fused_gates_cudagraph():
    tokens, hk, hv, updates = 4, 2, 8, 2
    offsets, rows = _offsets([0, 2, 4]), _rows([[1, 2, 3], [4, 5, 6]])
    q, k, v, _, _ = _inputs(tokens, hk, hv, updates, seed=111)
    gl = torch.randn((tokens, hv + hv * updates), device=DEV, dtype=torch.bfloat16)
    a_log = torch.randn((hv,), device=DEV, dtype=torch.float32)
    dt_bias = torch.randn((hv,), device=DEV, dtype=torch.float32)
    backing, pool = _pool(8, torch.float32)
    out = torch.empty((tokens, hv, V), device=DEV, dtype=torch.bfloat16)

    torch.ops.strix.gdp_decode_fused_gates_bf16(
        out, q, k, v, gl, a_log, dt_bias, -3.0, pool, rows, offsets, None
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.strix.gdp_decode_fused_gates_bf16(
            out, q, k, v, gl, a_log, dt_bias, -3.0, pool, rows, offsets, None
        )
    backing_ref = backing.clone()
    gl.mul_(0.5)
    graph.replay()
    torch.cuda.synchronize()
    g_ref, beta_ref = torch.ops.strix.gdp_gates(gl, a_log, dt_bias, hv, updates, -3.0)
    out_ref = _call(q, k, v, g_ref, beta_ref, backing_ref[::2], rows, offsets)
    _check(out, pool, out_ref.float(), backing_ref[::2].float(), torch.float32)
