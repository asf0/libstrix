# SPDX-License-Identifier: GPL-3.0-only
"""`strix::fp8_mqa_logits` vs the exact FP32 reference of DeepGEMM's `fp8_mqa_logits`.

Mistral 5 / NemoChonk's sparse indexer scores its FP8 MQA logits over the
block-flat e4m3 K cache with per-key fp32 scales (DeepGEMM's fp8_mqa_logits
contract): `out[m, n]` is -inf outside `[cu_seqlen_ks[m], cu_seqlen_ke[m])`
and the weighted head sum of `relu(q[m, h] . k[n] * k_scale[n])` inside it.
Unlike vLLM's fallback `fp8_mqa_logits_torch` (whose `einsum(q.bf16, k.bf16)`
rounds dot products to bf16 before multiplying `k_scale`), `strix::fp8_mqa_logits`
keeps the `dot2_bf16` fp32 accumulator in fp32 all the way through scaling,
ReLU, and weighted reduction — matching the FP32 contract without BF16
dot-product truncation error.

Covered: every head count NemoChonk uses (4 live, 16, 32 with 28 zero-weight
padded heads, 64) over head_dim 64/128/256 (256 exercises the chunked
D > 128 staging) and the minimum D % 8 contract (8, 24, 40), non-aligned M/N
across tile boundaries, causal and varlen windows, fully masked and inverted
windows, `[N]` and `[N, 1]` scales, positive and negative scales, empty
batches, the 8192 x 8192 decode shape's memory (out is the only large
buffer; no [H, M, N] intermediate), and CUDA-graph capture with in-place
input updates between replays.
"""

import pytest
import torch

try:
    import strix  # noqa: F401  (registers torch.ops.strix.*)

    torch.ops.strix.fp8_mqa_logits  # noqa: B018
    HAS_OP = True
except (ImportError, AttributeError, RuntimeError):
    HAS_OP = False

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.skipif(not HAS_OP, reason="needs strix::fp8_mqa_logits"),
]

DEV = "cuda"
# Non-aligned sizes across the 16 x 64 tile boundaries (and one empty side).
SIZES = ((1, 1), (1, 7), (7, 17), (17, 65), (65, 130), (130, 3))


def fp8_mqa_logits_ref(q, k, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke):
    """Exact fp32-dot reference matching DeepGEMM's fp8_mqa_logits semantics."""
    seq_len_kv = k.shape[0]
    kf = k.to(torch.float32)
    qf = q.to(torch.float32)
    device = q.device
    ar = torch.arange(seq_len_kv, device=device)
    mask = (ar[None, :] >= cu_seqlen_ks[:, None]) & (
        ar[None, :] < cu_seqlen_ke[:, None]
    )
    score = torch.einsum("mhd,nd->hmn", qf, kf) * k_scale.reshape(-1)
    logits = (score.relu() * weights.unsqueeze(-1).transpose(0, 1)).sum(dim=0)
    return logits.masked_fill(~mask, float("-inf"))


def _cancellation_floor(q, k, k_scale, weights):
    """Bound fp32 summation rounding when opposite-sign heads cancel out."""
    score = (
        torch.einsum("mhd,nd->hmn", q.to(torch.float32), k.to(torch.float32))
        * k_scale.reshape(-1)
    )
    abs_sum = (score.relu() * weights.abs().unsqueeze(-1).transpose(0, 1)).sum(dim=0)
    return abs_sum * 1e-5 + 1e-3


def run_fp8_mqa_logits(q, k, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke):
    out = torch.empty((q.shape[0], k.shape[0]), dtype=torch.float32, device=q.device)
    torch.ops.strix.fp8_mqa_logits(
        out, q, k, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke
    )
    return out


def _fp8(shape, seed=0):
    """Full-range finite e4m3fn bytes (subnormals, negatives, +-448; no 0x7f/0xff NaN)."""
    g = torch.Generator().manual_seed(seed)
    b = torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)
    b = torch.where((b & 0x7F) == 0x7F, b ^ 1, b)
    return b.view(torch.float8_e4m3fn).to(DEV)


def _scale(n, negative=False, column=False, seed=3):
    g = torch.Generator().manual_seed(seed)
    s = -torch.rand(n, generator=g) - 0.25 if negative else torch.rand(n, generator=g) + 0.25
    return s.view(n, 1).to(DEV) if column else s.to(DEV)


def _weights(m, h, seed=4):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(m, h, generator=g).to(DEV)


def _causal(m, n):
    """One sequence: row m sees keys [0, min(m + 1, n))."""
    ks = torch.zeros(m, dtype=torch.int32, device=DEV)
    ke = torch.arange(1, m + 1, dtype=torch.int32, device=DEV).clamp(max=n)
    return ks, ke


def _varlen(m, n, seed=5):
    """Up to three packed sequences: row m sees its own sequence's prefix."""
    g = torch.Generator().manual_seed(seed)
    nseq = min(3, max(n, 1))
    cuts = (
        sorted(torch.randint(1, n, (nseq - 1,), generator=g).tolist())
        if nseq > 1
        else []
    )
    bounds = [0] + cuts + [n]
    ks = torch.empty(m, dtype=torch.int32)
    ke = torch.empty(m, dtype=torch.int32)
    for m_ in range(m):
        s = m_ % nseq
        ks[m_] = bounds[s]
        # A degenerate (zero-length) sequence leaves its rows fully masked.
        ke[m_] = bounds[s] + min(m_ // nseq + 1, bounds[s + 1] - bounds[s])
    return ks.to(DEV), ke.to(DEV)


def _check(out, want, ks, ke, floor=None):
    """Parity: -inf exactly on the masked cells, close elsewhere."""
    assert out.shape == want.shape and out.dtype == torch.float32
    n = want.shape[1]
    if n:
        ar = torch.arange(n, device=DEV)
        live = (ar[None, :] >= ks[:, None]) & (ar[None, :] < ke[:, None])
        assert torch.isfinite(want[live]).all()
        assert (out[~live] == float("-inf")).all()
        if floor is not None and live.any():
            diff = (out[live] - want[live]).abs()
            lim = torch.maximum(want[live].abs() * 1e-3, floor[live])
            assert (diff <= lim).all(), (
                f"max diff {diff.max().item()} vs lim {lim.max().item()}"
            )
            return
    torch.testing.assert_close(out, want, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("H", (4, 16, 32, 64))
@pytest.mark.parametrize("D", (64, 128, 256))
def test_causal_parity(H, D):
    """Causal windows over every head count and head_dim, non-aligned sizes,
    both scale shapes, positive and negative scales."""
    for i, (m, n) in enumerate(SIZES):
        q = _fp8((m, H, D), seed=10 + i)
        k = _fp8((n, D), seed=20 + i)
        weights = _weights(m, H, seed=30 + i)
        ks, ke = _causal(m, n)
        for negative in (False, True):
            for column in (False, True):
                scale = _scale(n, negative=negative, column=column, seed=40 + i)
                out = run_fp8_mqa_logits(q, k, scale, weights, ks, ke)
                want = fp8_mqa_logits_ref(q, k, scale, weights, ks, ke)
                _check(out, want, ks, ke, _cancellation_floor(q, k, scale, weights))


@pytest.mark.parametrize("D", (8, 24, 40))
def test_small_head_dim(D):
    """The D % 8 == 0 contract down to the minimum, including rows only
    8-byte aligned (D not a multiple of 16)."""
    m, n, h = 17, 70, 4
    q = _fp8((m, h, D), seed=1)
    k = _fp8((n, D), seed=2)
    weights = _weights(m, h, seed=3)
    ks, ke = _varlen(m, n, seed=4)
    scale = _scale(n, seed=5)
    out = run_fp8_mqa_logits(q, k, scale, weights, ks, ke)
    want = fp8_mqa_logits_ref(q, k, scale, weights, ks, ke)
    _check(out, want, ks, ke)


def test_varlen_windows():
    """Interleaved rows of packed sequences each see only their own keys."""
    for i, (m, n) in enumerate(SIZES):
        q = _fp8((m, 16, 128), seed=50 + i)
        k = _fp8((n, 128), seed=60 + i)
        weights = _weights(m, 16, seed=70 + i)
        ks, ke = _varlen(m, n, seed=80 + i)
        scale = _scale(n, column=True, seed=90 + i)
        out = run_fp8_mqa_logits(q, k, scale, weights, ks, ke)
        want = fp8_mqa_logits_ref(q, k, scale, weights, ks, ke)
        _check(out, want, ks, ke)


def test_fully_masked_rows():
    """Empty (`ks == ke`) and inverted (`ks > ke`) windows are all -inf, the
    tile-level early exit fills whole 16 x 64 blocks, and the live rows
    around them stay exact."""
    m, n, h, d = 33, 70, 8, 64
    q = _fp8((m, h, d), seed=1)
    k = _fp8((n, d), seed=2)
    weights = _weights(m, h, seed=3)
    ks = torch.zeros(m, dtype=torch.int32, device=DEV)
    ke = torch.arange(1, m + 1, dtype=torch.int32, device=DEV).clamp(max=n)
    ks[5:9] = ke[5:9] = 7  # empty windows
    ks[12], ke[12] = 20, 5  # inverted window
    ks[16] = n  # window past every key
    ke[16] = n
    for negative in (False, True):
        scale = _scale(n, negative=negative, seed=4)
        out = run_fp8_mqa_logits(q, k, scale, weights, ks, ke)
        want = fp8_mqa_logits_ref(q, k, scale, weights, ks, ke)
        _check(out, want, ks, ke)


def test_zero_weight_heads():
    """NemoChonk-Nano pads H to 32 with 28 zero heads: they are skipped
    wholesale, and an all-zero weight matrix leaves the live cells at 0."""
    m, n, h, d = 17, 70, 32, 128
    q = _fp8((m, h, d), seed=1)
    k = _fp8((n, d), seed=2)
    ks, ke = _varlen(m, n, seed=3)
    scale = _scale(n, seed=4)
    padded = _weights(m, h, seed=5)
    padded[:, 4:] = 0.0
    out = run_fp8_mqa_logits(q, k, scale, padded, ks, ke)
    want = fp8_mqa_logits_ref(q, k, scale, padded, ks, ke)
    _check(out, want, ks, ke)

    zeros = torch.zeros(m, h, device=DEV)
    out = run_fp8_mqa_logits(q, k, scale, zeros, ks, ke)
    want = fp8_mqa_logits_ref(q, k, scale, zeros, ks, ke)
    _check(out, want, ks, ke)


def test_empty_batches():
    """M == 0 and N == 0 return their empty outs untouched (the kernel never
    launches)."""
    h, d, m, n = 4, 64, 7, 5
    for q, k, weights, ks, ke in (
        (
            _fp8((0, h, d)),
            _fp8((n, d), seed=1),
            _weights(0, h),
            torch.zeros(0, dtype=torch.int32, device=DEV),
            torch.zeros(0, dtype=torch.int32, device=DEV),
        ),
        (
            _fp8((m, h, d), seed=2),
            _fp8((0, d), seed=3),
            _weights(m, h, seed=4),
            torch.zeros(m, dtype=torch.int32, device=DEV),
            torch.zeros(m, dtype=torch.int32, device=DEV),
        ),
    ):
        scale = _scale(k.shape[0], seed=6)
        out = run_fp8_mqa_logits(q, k, scale, weights, ks, ke)
        want = fp8_mqa_logits_ref(q, k, scale, weights, ks, ke)
        assert out.shape == want.shape
        assert out.numel() == 0


def test_large_decode_shape_memory():
    """The 8192-row decode shape: `out` (256 MiB) plus the inputs is all the
    kernel touches - no [H, M, N] intermediate (8 GiB at these sizes)."""
    m = n = 8192
    h, d = 32, 128
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    q = _fp8((m, h, d), seed=1)
    k = _fp8((n, d), seed=2)
    scale = _scale(n, seed=3)
    weights = torch.rand(m, h, device=DEV)
    ks = torch.zeros(m, dtype=torch.int32, device=DEV)
    ke = torch.full((m,), n, dtype=torch.int32, device=DEV)
    out = torch.empty((m, n), dtype=torch.float32, device=DEV)
    torch.ops.strix.fp8_mqa_logits(out, q, k, scale, weights, ks, ke)
    torch.cuda.synchronize()
    grew = torch.cuda.max_memory_allocated() - base
    assert grew < 512 * 1024 * 1024, f"allocated {grew / 1024**2:.0f} MiB"
    assert torch.isfinite(out).all()
    # A live spot check against the reference on a small slice of rows.
    rows = torch.arange(0, m, 2048)
    want = fp8_mqa_logits_ref(
        q[rows], k, scale, weights[rows], ks[rows], ke[rows]
    )
    torch.testing.assert_close(out[rows], want, atol=1e-3, rtol=1e-3)


def test_cuda_graph_capture_and_replay():
    """One launch, no allocation: capture replays follow in-place updates of
    every input buffer."""
    m, n, h, d = 17, 70, 8, 64
    q = _fp8((m, h, d), seed=1)
    k = _fp8((n, d), seed=2)
    scale = _scale(n, seed=3)
    weights = _weights(m, h, seed=4)
    ks, ke = _varlen(m, n, seed=5)
    out = torch.empty((m, n), dtype=torch.float32, device=DEV)

    torch.ops.strix.fp8_mqa_logits(out, q, k, scale, weights, ks, ke)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.strix.fp8_mqa_logits(out, q, k, scale, weights, ks, ke)

    for shift in (1, 2):
        q.copy_(_fp8((m, h, d), seed=10 + shift))
        k.copy_(_fp8((n, d), seed=20 + shift))
        scale.copy_(_scale(n, negative=shift == 2, seed=30 + shift))
        weights.copy_(_weights(m, h, seed=40 + shift))
        graph.replay()
        torch.cuda.synchronize()
        want = fp8_mqa_logits_ref(q, k, scale, weights, ks, ke)
        _check(out, want, ks, ke)
