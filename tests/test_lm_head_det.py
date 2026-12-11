# SPDX-License-Identifier: GPL-3.0-only
"""The deterministic LM head rescore (csrc/dispatch/dense_w8.cpp,
"Reproducibility") and STRIX_LM_HEAD_W8=w4rescore.

CPU (reference kernels at the dispatcher, as test_dispatch_dense_w8.py):
- lm_head_rescore_select: the k largest logits, ties to the lower index, by
  index (a stable descending sort's first k);
- lm_head_rescore_apply: the entries recomputed as fp32 products summed per
  row, + bias, rounded once, the rest capped at the smallest of them;
- lm_head_w8_rescore past 4 rows and lm_head_w4_rescore_top: exactly
  select + apply on the int8 / int4 logits; the int4 op's routes (skinny /
  stream / 64-row chunks) and its miss counters.
GPU (gfx1151): bitwise run-to-run reproducibility of both rescores at every
row count, w4rescore against the bf16 head (argmax, values), CUDA-graph
replay, the counters on real kernels, lm_head_w8.convert's w4rescore and the
draft's reuse of its int4 copy.
"""

import sys
from pathlib import Path

import pytest
import strix
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "model" / "hot_candidates"))
from _override import Override  # noqa: E402

OPS = torch.ops.strix
BF16 = torch.bfloat16


def _gpu() -> bool:
    try:
        return strix.is_supported_device()
    except Exception:  # noqa: BLE001
        return False


gpu = pytest.mark.skipif(not _gpu(), reason="needs gfx1151")


# ---- references ----------------------------------------------------------------


def ref_select(logits, k):
    k = min(k, logits.shape[1])
    order = torch.sort(logits.float(), dim=-1, descending=True, stable=True).indices[:, :k]
    return order.sort(-1).values


def ref_apply(logits, top, weight, x, bias, chunk=64):
    """Row chunks of 64, as the op (the reduction's order depends on its shape)."""
    out = logits.clone()
    for r0 in range(0, top.shape[0], chunk):
        t, xr = top[r0 : r0 + chunk], x[r0 : r0 + chunk]
        exact = (weight[t].float() * xr.float().unsqueeze(1)).sum(-1)
        if bias is not None:
            exact = exact + bias.float()[t]
        exact = exact.to(logits.dtype)
        o = torch.minimum(logits[r0 : r0 + chunk], exact.amin(-1, keepdim=True))
        out[r0 : r0 + chunk] = o.scatter(1, t, exact)
    return out


def bf16_ties(m, n, seed=0, scale=2.0):
    """Logits rounded to a coarse grid: many ties at every rank."""
    g = torch.Generator().manual_seed(seed)
    return (torch.round(torch.randn(m, n, generator=g) * scale) / 4).to(BF16)


# ---- CPU: select / apply ------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 5, 64, 300, 1000])
@pytest.mark.parametrize("m", [1, 3, 9])
def test_select_ties_to_lower_index(m, k):
    logits = bf16_ties(m, 500, seed=m)
    top = OPS.lm_head_rescore_select(logits, k)
    assert top.dtype == torch.int64 and top.shape == (m, min(k, 500))
    assert torch.equal(top, ref_select(logits, k))


def test_select_fp32_and_all_equal():
    x = torch.zeros(2, 100)
    assert torch.equal(OPS.lm_head_rescore_select(x, 7), torch.arange(7).expand(2, 7))
    y = torch.randn(4, 333)
    assert torch.equal(OPS.lm_head_rescore_select(y, 16), ref_select(y, 16))


def test_select_nan_rows_stay_in_range():
    x = torch.randn(2, 50)
    x[1, 3] = float("nan")
    top = OPS.lm_head_rescore_select(x, 8)
    assert ((top >= 0) & (top < 50)).all()
    assert torch.equal(top[0], ref_select(x[:1], 8)[0])


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype", [BF16, torch.float16, torch.float32])
def test_apply_matches_reference(dtype, bias):
    n, h, m, k = 400, 128, 5, 16
    g = torch.Generator().manual_seed(1)
    w = (torch.randn(n, h, generator=g) * 0.05).to(BF16)
    x = torch.randn(m, h, generator=g).to(BF16)
    b = torch.randn(n, generator=g).to(BF16) if bias else None
    logits = (x.float() @ w.float().t() + torch.randn(m, n, generator=g) * 0.01).to(dtype)
    top = ref_select(logits, k)
    got = OPS.lm_head_rescore_apply(logits, top, w, x, b)
    assert got.dtype == dtype
    assert torch.equal(got, ref_apply(logits, top, w, x, b))
    rest = got.float().scatter(1, top, float("-inf"))
    assert (rest <= got.float().gather(1, top).amin(-1, keepdim=True)).all()


# ---- CPU: the int8 rescore past 4 rows ---------------------------------------------


def _deq8(w_q, w_s):
    n, k = w_q.shape
    g = k // w_s.shape[1]
    return ((w_q.float() - 128).view(n, -1, g) * w_s.float().unsqueeze(-1)).view(n, k)


class RefKernels:
    """CPU reference kernels at the dispatcher (int8 skinny / WMMA; int4
    skinny / stream as `int4(x)`), counting calls."""

    def __init__(self, int4=None):
        self.int4 = int4
        self.calls = []

    def skinny(self, w_q, x, w_s, bias, cu, group):
        self.calls.append("w8a16_skinny_gemm")
        return (x.float() @ _deq8(w_q, w_s).t()).to(x.dtype)

    def wmma(self, w_q, x, w_s32):
        self.calls.append("w8a8_wmma_gemm")
        return (x.float() @ _deq8(w_q, w_s32.t()).t()).to(x.dtype)

    def w4(self, name):
        def f(x, w, s, bias, group, cfg=-1):
            self.calls.append(name)
            return self.int4(x)
        return f

    def __enter__(self):
        self.ov = Override("strix", "CPU")
        self.ov.replace("w8a16_skinny_gemm", self.skinny)
        self.ov.replace("w8a8_wmma_gemm", self.wmma)
        self.ov.replace("w4a16_skinny_gemm", self.w4("w4a16_skinny_gemm"))
        self.ov.replace("w4a16_stream_gemm", self.w4("w4a16_stream_gemm"))
        return self

    def __exit__(self, *exc):
        self.ov.undo()


def _head8(n=600, h=256, seed=3):
    from strix_vllm import lm_head_w8 as lh

    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, h, generator=g) * 0.02).to(BF16)
    return (w, *lh.quantize(w, 128))


@pytest.mark.parametrize("out_fp32", [False, True])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("m", [5, 8, 9, 64, 65, 150])
def test_int8_rescore_past_4_rows_is_select_apply(m, bias, out_fp32):
    w, w_q, w_s, w_s32 = _head8()
    b = torch.randn(w.shape[0]).to(BF16) if bias else None
    x = torch.randn(m, w.shape[1]).to(BF16)
    with RefKernels() as kern:
        out, top = OPS.lm_head_w8_rescore_top(x, w_q, w_s, w_s32, w, b, 40, 128, 64, out_fp32)
        logits = OPS.lm_head_w8(x, w_q, w_s, w_s32, b, 40, 128)
    if out_fp32:
        logits = logits.float()
    want_top = torch.cat([ref_select(logits[r : r + 64], 64) for r in range(0, m, 64)])
    assert torch.equal(top, want_top)
    assert torch.equal(out, ref_apply(logits, want_top, w, x, b))
    assert set(kern.calls) <= {"w8a16_skinny_gemm", "w8a8_wmma_gemm"}


# ---- CPU: w4rescore -----------------------------------------------------------------


def _w4_setup(n=700, h=256, seed=5, noise=0.02):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, h, generator=g) * 0.02).to(BF16)
    w4 = w.float() + torch.randn(n, h, generator=g) * noise * 0.02  # "int4" weights
    pad = 64  # the int4 kernels may return padded columns

    def int4(x):
        out = (x.float() @ w4.t()).to(x.dtype)
        return torch.cat([out, torch.full((x.shape[0], pad), -1e4, dtype=x.dtype)], 1)

    dummy_q, dummy_s = torch.zeros(1, dtype=torch.int8), torch.zeros(1, dtype=BF16)
    return w, int4, dummy_q, dummy_s


@pytest.mark.parametrize("out_fp32", [False, True])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("m", [1, 4, 16, 17, 64])
def test_w4_rescore_is_select_apply(m, bias, out_fp32):
    w, int4, q, s = _w4_setup()
    b = torch.randn(w.shape[0]).to(BF16) if bias else None
    x = torch.randn(m, w.shape[1]).to(BF16)
    with RefKernels(int4) as kern:
        out, top = OPS.lm_head_w4_rescore_top(x, q, s, w, b, 128, 64, out_fp32)
    assert kern.calls == ["w4a16_skinny_gemm" if m <= 16 else "w4a16_stream_gemm"]
    logits = int4(x)[:, : w.shape[0]]
    if b is not None:
        logits = logits + b
    if out_fp32:
        logits = logits.float()
    assert torch.equal(top, ref_select(logits, 64))
    assert torch.equal(out, ref_apply(logits, top, w, x, b))
    assert out.shape == (m, w.shape[0])


def test_w4_rescore_many_rows_in_chunks():
    w, int4, q, s = _w4_setup()
    x = torch.randn(140, w.shape[1]).to(BF16)  # 64 + 64 + 12
    with RefKernels(int4) as kern:
        out, top = OPS.lm_head_w4_rescore_top(x, q, s, w, None, 128, 64, False)
    assert kern.calls == ["w4a16_stream_gemm", "w4a16_stream_gemm", "w4a16_skinny_gemm"]
    logits = int4(x)[:, : w.shape[0]]
    want_top = torch.cat([ref_select(logits[r : r + 64], 64) for r in range(0, 140, 64)])
    assert torch.equal(top, want_top)
    assert torch.equal(out, ref_apply(logits, want_top, w, x, None))


def test_w4_rescore_miss_counters():
    w, int4, q, s = _w4_setup(noise=3.0)  # a poor int4 copy: some misses
    x = torch.randn(16, w.shape[1]).to(BF16)
    stats = torch.zeros(3, dtype=torch.int64)
    with RefKernels(int4):
        out, top = OPS.lm_head_w4_rescore_top(x, q, s, w, None, 128, 4, False, stats)
        OPS.lm_head_w4_rescore_top(x, q, s, w, None, 128, 4, False, stats)
    best = F.linear(x, w).argmax(-1)
    miss = int((~(top == best[:, None]).any(-1)).sum())
    diff = int((out.argmax(-1) != best).sum())
    assert stats.tolist() == [32, 2 * miss, 2 * diff]
    assert miss > 0  # the case is meant to exercise the counter


def test_w4_mode_parsing(monkeypatch):
    from strix_vllm import lm_head_w8 as lh

    monkeypatch.setenv("STRIX_LM_HEAD_W8", "W4Rescore")
    assert lh.mode() == "w4rescore" and lh.MODES["w4rescore"] == (128, True)
    assert "w4rescore" in lh.W4_MODES
    monkeypatch.setenv("STRIX_LM_HEAD_W4_MISS", "1")
    assert lh.w4_miss_on()
    monkeypatch.setenv("STRIX_LM_HEAD_W4_MISS", "0")
    assert not lh.w4_miss_on()


def test_meta_shapes():
    x = torch.empty(3, 256, device="meta", dtype=BF16)
    w = torch.empty(700, 256, device="meta", dtype=BF16)
    q, s = torch.empty(1, device="meta"), torch.empty(1, device="meta")
    out, top = OPS.lm_head_w4_rescore_top(x, q, s, w, None, 128, 64, True)
    assert out.shape == (3, 700) and out.dtype == torch.float32 and top.shape == (3, 64)
    lg = torch.empty(3, 700, device="meta", dtype=BF16)
    assert OPS.lm_head_rescore_select(lg, 64).shape == (3, 64)
    t = torch.empty(3, 64, device="meta", dtype=torch.int64)
    assert OPS.lm_head_rescore_apply(lg, t, w, x, None).shape == (3, 700)


# ---- GPU ---------------------------------------------------------------------------

N, K = 32768, 2560  # a vocabulary slice of Raon-1-mini's head (259,840 x 2,560)


@pytest.fixture(scope="module")
def heads():
    from strix_vllm import draft_head as dh
    from strix_vllm import lm_head_w8 as lh

    g = torch.Generator(device="cuda").manual_seed(0)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.02).to(BF16)
    q4, s4 = dh.pack_w4(w, 128)
    return w, lh.quantize(w, 128), (q4, s4)


def _cu():
    return torch.cuda.get_device_properties(0).multi_processor_count


def _xs(m, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(m, K, device="cuda", generator=g).to(BF16)


@gpu
@pytest.mark.parametrize("m", [1, 2, 4, 5, 8, 9, 16, 17, 32, 64])
def test_gpu_rescores_bit_reproducible(heads, m):
    w, (w_q, w_s, w_s32), (q4, s4) = heads
    x = _xs(m, seed=m)
    runs8 = [OPS.lm_head_w8_rescore(x, w_q, w_s, w_s32, w, None, _cu(), 128, 64, False)
             for _ in range(8)]
    runs4 = [OPS.lm_head_w4_rescore_top(x, q4, s4, w, None, 128, 64, False)[0] for _ in range(8)]
    for r in runs8[1:]:
        assert torch.equal(r.view(torch.int16), runs8[0].view(torch.int16)), m
    for r in runs4[1:]:
        assert torch.equal(r.view(torch.int16), runs4[0].view(torch.int16)), m


@gpu
@pytest.mark.parametrize("m", [1, 4, 16, 17, 64])
def test_gpu_w4_against_bf16(heads, m):
    w, _, (q4, s4) = heads
    x = _xs(m, seed=100 + m)
    ref = F.linear(x, w).float()
    out, top = OPS.lm_head_w4_rescore_top(x, q4, s4, w, None, 128, 64, False)
    got, want = out.gather(1, top).float(), ref.gather(1, top)
    # fp32 sums of the same products in another order, rounded once
    assert ((got - want).abs() <= want.abs() * 2**-7 + 1e-6).all()
    assert (got == want).float().mean().item() >= 0.95
    best = ref.argmax(-1)
    in_top = (top == best[:, None]).any(-1)
    assert in_top.all()  # random rows: clear winners
    gap = ref.amax(-1) - ref.gather(1, out.argmax(-1, keepdim=True)).squeeze(1)
    assert (gap <= ref.amax(-1).abs() * 2**-7).all()


@gpu
@pytest.mark.parametrize("m", [1, 8, 16, 32])
def test_gpu_w4_cuda_graph(heads, m):
    w, _, (q4, s4) = heads
    x = _xs(m, seed=7).clone()
    stats = torch.zeros(3, dtype=torch.int64, device="cuda")

    def fn(x):
        return OPS.lm_head_w4_rescore_top(x, q4, s4, w, None, 128, 64, False, stats)[0]

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn(x)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(x)
    stats.zero_()
    for seed in (8, 9):
        x.copy_(_xs(m, seed))
        graph.replay()
        eager = fn(x.clone())
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), eager.view(torch.int16))
    assert int(stats[0]) == 4 * m  # two replays + two eager calls


@gpu
def test_gpu_convert_w4rescore_and_draft_reuse(monkeypatch):
    from strix_vllm import draft_head as dh
    from strix_vllm import lm_head_w8 as lh

    monkeypatch.setenv("STRIX_LM_HEAD_W4_MISS", "1")
    g = torch.Generator(device="cuda").manual_seed(4)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        (torch.randn(N, K, device="cuda", generator=g) * 0.02).to(BF16), requires_grad=False)
    res = lh.convert(layer, "w4rescore", _cu(), 64)
    assert isinstance(res, tuple), res
    added, freed = res
    assert freed == 0 and N * K // 2 <= added <= N * K // 2 * 1.2
    st = layer._strix_lm_w8
    assert st[6] == "w4" and st[3] == 128 and st[5] == 64 and st[7] is not None
    assert not lh.replaced(layer)
    x = _xs(3, seed=5)
    got = lh.forward(layer, x, None)
    want = OPS.lm_head_w4_rescore_top(x, st[0], st[1], layer.weight, None, 128, 64, False)[0]
    assert torch.equal(got, want)
    assert lh.miss_stats(layer)[0] == 3
    # a draft sharing the head reuses the copy (no second pack)
    calls = []
    monkeypatch.setattr(dh, "pack_w4", lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(
        AssertionError("packed again")))

    class Sel:
        top_k = 16

    class LP:
        org_vocab_size, scale, soft_cap = N, 1.0, None

    model = torch.nn.Module()
    model.compute_candidates = lambda h: None
    model.candidate_logits_processor = LP()
    model.model = torch.nn.Module()
    model.model.candidate_selector = Sel()
    undo = dh.install_w4_head(model, layer, 128, 64)
    assert undo is not None and not calls
    assert model._strix_draft_head_w4[0] is st[0]


@gpu
def test_gpu_w4rescore_row_cap_fallback(monkeypatch):
    """Past _w4_max_rows, forward() falls back to bf16 F.linear when stats is None."""
    from strix_vllm import lm_head_w8 as lh

    monkeypatch.delenv("STRIX_LM_HEAD_W4_MISS", raising=False)
    monkeypatch.delenv("STRIX_LM_HEAD_W4_MAX_ROWS", raising=False)
    g = torch.Generator(device="cuda").manual_seed(6)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        (torch.randn(N, K, device="cuda", generator=g) * 0.02).to(BF16), requires_grad=False)
    res = lh.convert(layer, "w4rescore", _cu(), 64)
    assert isinstance(res, tuple), res
    x_big = _xs(25, seed=8)
    got_big = lh.forward(layer, x_big, None)
    want_bf16 = torch.nn.functional.linear(x_big, layer.weight)
    assert torch.equal(got_big, want_bf16)
    monkeypatch.setenv("STRIX_LM_HEAD_W4_MAX_ROWS", "0")
    got_w4 = lh.forward(layer, x_big, None)
    want_w4 = OPS.lm_head_w4_rescore_top(
        x_big, layer._strix_lm_w8[0], layer._strix_lm_w8[1], layer.weight, None, 128, 64, False
    )[0]
    assert torch.equal(got_w4, want_w4)


@gpu
@pytest.mark.parametrize("m", [1, 4, 5, 8, 16])
def test_gpu_first_form_stages(heads, m, capsys):
    """Diagnostic for the first form's run-to-run differences (P2b: 5, 8 and
    16 rows): which stage varies over 32 runs, printed (`-s`). Asserts only
    that the int8 logits are reproducible (the kernels have no atomics)."""
    w, (w_q, w_s, w_s32), _ = heads
    x = _xs(m, seed=200 + m)
    logits = [OPS.lm_head_w8(x, w_q, w_s, w_s32, None, _cu(), 128) for _ in range(32)]
    assert all(torch.equal(a, logits[0]) for a in logits[1:])
    lg = logits[0]
    tops = [torch.topk(lg, 64, -1, True, sorted=False).indices for _ in range(32)]
    order = sum(not torch.equal(t, tops[0]) for t in tops[1:])
    sets = sum(not torch.equal(t.sort(-1).values, tops[0].sort(-1).values) for t in tops[1:])
    kth = torch.topk(lg, 64, -1, True, sorted=False).values.amin(-1, keepdim=True)
    ties = int(((lg == kth).sum(-1) > 1).sum())
    rows = w.index_select(0, tops[0].reshape(-1)).view(m, 64, -1)
    bmm = [torch.bmm(rows.float(), x.float().unsqueeze(-1)).squeeze(-1) for _ in range(32)]
    bmm_var = sum(not torch.equal(b, bmm[0]) for b in bmm[1:])
    with capsys.disabled():
        print(f"\nfirst form, {m} rows: topk order differs {order}/31, set differs {sets}/31, "
              f"rows with a tie at the 64th value {ties}/{m}, bmm differs {bmm_var}/31")
