# SPDX-License-Identifier: GPL-3.0-only
"""`strix::gdn_chunk_fwd_k128_v64_c64_bf16` (Mistral 5 / NemoChonk-Nano
`MistralGDPAttention` prefill) against a token-serial fp32 recurrence.

head_k 128, head_v 64, chunk 64, varlen over cu_seqlens. The plugin wrapper
expands a token's U Householder updates into U consecutive flat steps of one
chunked scan (`gdp._expand_householder_updates`: the token's log gate on its
first step, zero on the rest, its q on the last), so the kernel itself runs the
plain gated delta rule over an expanded sequence. What this file pins:

- the flat-step expansion: a token's first U - 1 rows read no key (q is zero
  there, so their outputs are exactly zero) and the last row is the token's
  output, with the gate applied once per token;
- fla's in-kernel l2 norm of q and k (`l2norm=True`): x * rsqrt(sum(x^2) +
  1e-6) on the bf16 row, round-tripped through bf16 exactly as the kernel's
  `l2norm_row_128` writes it, against the same recurrence on the raw rows;
- NemoChonk-Nano's GDP geometry (24 k heads over 24 v heads) and the GQA
  ratios (4 / 8: two v heads per k head), U 1..3, fp32 and bf16 initial /
  final states, one sequence and ragged batches with a 0-length sequence,
  chunk tails that are not 64-aligned, and an empty window (`T == 0`,
  `max_chunks == 0`, the state copied through untouched).

The reference is the direct recurrence in fp32 (as `tests/test_gdn_chunk.py`
uses for the 128-wide sibling): bf16 q / k / v are widened once, the state is
carried in fp32 from a possibly bf16 start, and nothing else is rounded. The
kernel's own bf16 matmuls (A, P, Y, Vn are bf16 workspaces) and fp32 A
inverse put the parity bar at 2e-2.
"""

import itertools

import pytest
import torch
import torch.nn.functional as F

K, V, CHUNK = 128, 64, 64
DEV = "cuda"
OP = "gdn_chunk_fwd_k128_v64_c64_bf16"

try:  # python/strix/_C.so: the tests skip without it
    import strix
except (ImportError, OSError):  # pragma: no cover - no extension on this host
    strix = None


def _has_op() -> bool:
    """`strix::gdn_chunk_fwd_k128_v64_c64_bf16` is registered and implemented."""
    packet = getattr(torch.ops, "strix", None)
    if packet is None:
        return False
    try:
        getattr(packet, OP)
        return True
    except (AttributeError, RuntimeError):
        return False


pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.skipif(
        not _has_op(), reason=f"strix::{OP} is not built into this image"
    ),
]


# -- the flat-step expansion --------------------------------------------------


def _steps(x: torch.Tensor) -> torch.Tensor:
    """[T, H, U, ...] -> [T * U, H, ...], token-major (the fork's flatten(0, 1))."""
    return x.transpose(1, 2).flatten(0, 1).contiguous()


def _expand(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    updates: int,
) -> tuple[torch.Tensor, ...]:
    """`gdp._expand_householder_updates` for per-token projections [T, H, U, D].

    q is [T, Hk, K]; k / v / beta are [T, H, U, *]; g is [T, Hv]. A token's U
    updates become U consecutive rows: log decay on the first, q on the last.
    """
    tokens = q.size(0)
    expanded_q = q.new_zeros(tokens * updates, *q.shape[1:])
    expanded_q[updates - 1 :: updates] = q
    expanded_g = g.new_zeros(tokens * updates, g.size(1))
    expanded_g[0::updates] = g
    return expanded_q, _steps(k), _steps(v), expanded_g, _steps(beta)


def _inputs(
    lens: list[int],
    hk: int,
    hv: int,
    updates: int,
    seed: int = 0,
) -> tuple[torch.Tensor, ...]:
    """One packed GDP window, already expanded to flat steps.

    q and k are unit-ish (1 / sqrt(K) per element) rather than exactly normal,
    so `l2norm` changes the rows by the per-row norm it divides out - a row of
    the wrong path would miss tolerance - while staying well conditioned
    (k_i . k_j ~ 0.09, so the (I + M) inverse the kernel takes is tame).
    """
    torch.manual_seed(seed)
    tokens = sum(lens)
    q = (torch.randn(tokens, hk, K, device=DEV) / K**0.5).bfloat16()
    k = (torch.randn(tokens, hk, updates, K, device=DEV) / K**0.5).bfloat16()
    v = torch.randn(tokens, hv, updates, V, device=DEV).bfloat16()
    g = F.logsigmoid(torch.randn(tokens, hv, device=DEV) + 3)
    beta = torch.rand(tokens, hv, updates, device=DEV).sigmoid()
    return _expand(q, k, v, g, beta, updates)


def _metadata(lens: list[int], updates: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """cu_seqlens / chunk_offsets over the expanded steps, and a max_chunks bound.

    max_chunks is an upper bound the kernel tolerates (the wrapper passes
    ceil(T * U / 64) + N, and kernel 1 returns early past the last chunk).
    """
    starts = [0, *itertools.accumulate(lens)]
    steps = [length * updates for length in lens]
    offsets = [0]
    for length in steps:
        offsets.append(offsets[-1] + (length + CHUNK - 1) // CHUNK)
    cu = torch.tensor(
        [start * updates for start in starts], device=DEV, dtype=torch.int32
    )
    return cu, torch.tensor(offsets, device=DEV, dtype=torch.int32), (
        (sum(steps) + CHUNK - 1) // CHUNK + len(lens)
    )


# -- the reference ------------------------------------------------------------


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    """fla's l2norm_fwd as the kernel runs it: bf16(x * rsqrt(sum x^2 + 1e-6))."""
    rows = x.float()
    return (rows * (rows.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).to(x.dtype)


def _recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    cu: torch.Tensor,
    scale: float,
    l2norm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-by-token gated delta rule in fp32; state is [N, Hv, V, K].

    Per token: S <- e^g S (I - beta k k^T) + beta k v^T, o = scale (S q). The
    kernel reaches the same numbers through its chunk form (gc_i - gc_j gates,
    the A inverse of the within-chunk deltas, P over the causal block).
    """
    if l2norm:
        q, k = _l2norm(q), _l2norm(k)
    q, k, v = q.float(), k.float(), v.float()
    hv, hk = v.size(1), q.size(1)
    rep = hv // hk
    o = torch.zeros_like(v)
    final = state.clone().float()
    for n in range(cu.numel() - 1):
        s = final[n].transpose(-1, -2).contiguous()  # [Hv, K, V]
        for t in range(int(cu[n]), int(cu[n + 1])):
            kt = k[t].repeat_interleave(rep, 0)  # [Hv, K]
            qt = q[t].repeat_interleave(rep, 0)
            s = s * g[t].exp()[:, None, None]
            delta = (v[t] - (s * kt[:, :, None]).sum(-2)) * beta[t][:, None]
            s = s + kt[:, :, None] * delta[:, None, :]
            o[t] = scale * (s * qt[:, :, None]).sum(-2)
        final[n] = s.transpose(-1, -2)
    return o, final


# -- the op -------------------------------------------------------------------


def _window(
    lens: list[int],
    hk: int,
    hv: int,
    updates: int,
    state_dtype: torch.dtype,
    seed: int = 0,
) -> tuple[torch.Tensor, ...]:
    """Expanded steps, the initial state [N, Hv, V, K] and the varlen metadata."""
    q, k, v, g, beta = _inputs(lens, hk, hv, updates, seed)
    cu, chunk_offsets, max_chunks = _metadata(lens, updates)
    torch.manual_seed(seed + 1)
    state = (0.1 * torch.randn(len(lens), hv, V, K, device=DEV)).to(state_dtype)
    return q, k, v, g, beta, state, cu, chunk_offsets, max_chunks


def _run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    cu: torch.Tensor,
    chunk_offsets: torch.Tensor,
    max_chunks: int,
    l2norm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One kernel call, with the a / p / gc workspaces the wrapper allocates."""
    hv = v.size(1)
    o = torch.empty_like(v)
    final = torch.empty_like(state)
    a = torch.empty((max_chunks, hv, CHUNK, CHUNK), dtype=torch.bfloat16, device=DEV)
    p = torch.empty_like(a)
    gc = torch.empty((max_chunks, hv, CHUNK), dtype=torch.float32, device=DEV)
    torch.ops.strix.gdn_chunk_fwd_k128_v64_c64_bf16(
        o,
        final,
        a,
        p,
        gc,
        q,
        k,
        v,
        g,
        beta,
        state,
        cu,
        chunk_offsets,
        max_chunks,
        K**-0.5,
        l2norm,
    )
    return o, final


def _check(
    got: tuple[torch.Tensor, torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    cu: torch.Tensor,
    l2norm: bool,
    updates: int,
) -> None:
    """The whole expanded window against the fp32 recurrence."""
    o, final = got
    want_o, want_final = _recurrence(q, k, v, g, beta, state, cu, K**-0.5, l2norm)
    assert o.dtype == torch.bfloat16 and o.shape == v.shape
    assert final.dtype == state.dtype and final.shape == state.shape
    torch.testing.assert_close(o.float(), want_o, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(final.float(), want_final, atol=2e-2, rtol=2e-2)
    if updates > 1:
        # A token's first U - 1 steps carry no q, so those rows output nothing.
        rows = o.view(-1, updates, o.size(1), V)
        assert not rows[:, : updates - 1].any(), "expansion rows must read no key"


# NemoChonk-Nano-95B-A7B's GDP layers are 24 k heads over 24 v heads, one
# v head per k head; the 4 / 8 pair is a GQA ratio of two.
GEOMETRIES = [(4, 8), (24, 24)]


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("updates", [1, 2, 3])
@pytest.mark.parametrize("hk,hv", GEOMETRIES)
@pytest.mark.parametrize("l2norm", [False, True])
def test_matches_recurrence(hk, hv, updates, l2norm, state_dtype):
    """One 200-token sequence: chunk carries and a tail off the 64 boundary."""
    window = _window([200], hk, hv, updates, state_dtype, seed=hk + hv + updates)
    q, k, v, g, beta, state, cu, chunk_offsets, max_chunks = window

    got = _run(q, k, v, g, beta, state, cu, chunk_offsets, max_chunks, l2norm)

    _check(got, q, k, v, g, beta, state, cu, l2norm, updates)


# Ragged batches: lengths off the 64 boundary, chunk carries across them, a
# 1-token sequence, and a 0-length sequence inside the batch.
VARLEN = ([37, 130, 64, 5], [140, 1, 0, 63])


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("lens", VARLEN)
@pytest.mark.parametrize("hk,hv", GEOMETRIES)
def test_varlen_windows(hk, hv, lens, state_dtype):
    """U 3 over a ragged batch: 3 flat steps per token, 0-length sequences too."""
    updates = 3
    window = _window(lens, hk, hv, updates, state_dtype, seed=lens[0] + hv)
    q, k, v, g, beta, state, cu, chunk_offsets, max_chunks = window
    assert q.size(0) == sum(lens) * updates

    got = _run(q, k, v, g, beta, state, cu, chunk_offsets, max_chunks, True)

    _check(got, q, k, v, g, beta, state, cu, True, updates)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("lens", [[0], [0, 0]])
def test_empty_window_copies_the_state(lens, state_dtype):
    """T == 0 with max_chunks == 0: the final state is the initial state, and
    no chunk workspace is read (the wrapper's early return)."""
    hv, updates = 8, 3
    window = _window(lens, 4, hv, updates, state_dtype, seed=7)
    q, k, v, g, beta, state, cu, chunk_offsets, _ = window
    assert q.size(0) == 0 and not int(chunk_offsets[-1])

    o, final = _run(q, k, v, g, beta, state, cu, chunk_offsets, 0, True)

    assert o.shape == (0, hv, V) and o.numel() == 0
    assert final.dtype == state.dtype
    assert torch.equal(final, state), "an empty window copies the state through"
