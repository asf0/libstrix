# SPDX-License-Identifier: GPL-3.0-only
"""STRIX_LM_HEAD_W8 (python/strix_vllm/lm_head_w8.py): the int8 LM head in
its three modes against the bf16 head, the 64-element-group kernels it adds,
CUDA-graph capture of the rescore path and the memory a replace mode frees."""

import pytest
import strix
import torch
import torch.nn.functional as F
from strix_vllm import lm_head_w8 as lh

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

ROWS = [1, 2, 8, 9, 16, 64]
# Qwen3.8-27B hidden size; a vocabulary slice keeps the tests small (the
# full 248,320 rows only change the grid).
K = 5120
N = 32768


def _cu() -> int:
    return torch.cuda.get_device_properties(0).multi_processor_count


def _weights(n=N, k=K, seed=0):
    """LM-head-like rows: N(0, 0.02) with sparse 4x outliers (built in row
    chunks: the tests run under a 10 % GPU memory cap)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.empty(n, k, device="cuda", dtype=torch.bfloat16)
    for r in range(0, n, 8192):
        c = torch.randn(min(8192, n - r), k, generator=g, device="cuda") * 0.02
        c *= 1 + 3 * (torch.rand(c.shape, generator=g, device="cuda") < 1e-3)
        w[r : r + 8192] = c
    return w


def _x(m, k=K, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _g64_wmma_missing(w_q, w_s32, k=K) -> bool:
    """True on an image built before the 64-element-group WMMA instance."""
    try:
        torch.ops.strix.w8a8_wmma_gemm(w_q, _x(16, k), w_s32)
    except RuntimeError as e:
        if "Scale must be [G, N]" in str(e):
            return True
        raise
    return False


@pytest.fixture(scope="module")
def head():
    w = _weights()
    qs = {g: lh.quantize(w, g) for g in (128, 64)}
    return w, qs


def test_quantize_roundtrip(head):
    """Every element within half a step of its group's stored scale, and
    group 64 closer to bf16 than group 128."""
    w, qs = head
    errs = {}
    rows = slice(0, 8192)
    for g, (w_q, w_s, w_s32) in qs.items():
        assert w_q.dtype == torch.uint8 and w_q.shape == w.shape
        # 5120-byte rows sit on the 1 KiB cliff: padded stride.
        assert w_q.stride(0) == K + 128
        assert w_s.shape == (N, K // g) and w_s.dtype == torch.bfloat16
        assert w_s32.shape == (K // g, N) and w_s32.dtype == torch.float32
        torch.testing.assert_close(w_s32.t(), w_s.float(), rtol=0, atol=0)
        s = w_s[rows].float().repeat_interleave(g, dim=1)
        deq = (w_q[rows].float() - 128) * s
        assert ((deq - w[rows].float()).abs() <= s * 0.5 * (1 + 2**-7)).all()
        errs[g] = _rel(deq, w[rows])
    assert errs[64] < errs[128] < 0.01, errs


@pytest.mark.parametrize("m", ROWS)
@pytest.mark.parametrize("group", [128, 64])
def test_replace_matches_bf16(head, m, group):
    """Modes replace128 / replace64: int8 logits against the bf16 head."""
    w, qs = head
    w_q, w_s, w_s32 = qs[group]
    if m > lh.SKINNY_MAX_ROWS and group == 64 and _g64_wmma_missing(w_q, w_s32):
        pytest.skip("image predates the 64-group w8a8_wmma_gemm instance")
    x = _x(m)
    ref = F.linear(x, w)
    out = lh.head_logits(x, w_q, w_s, w_s32, None, _cu(), group)
    assert out.shape == (m, N) and out.dtype == torch.bfloat16
    err = _rel(out, ref)
    # Weight RTN ~0.6 % (group 128) on the skinny op; the WMMA op (> 8 rows)
    # also quantizes activations per (row, 128-group).
    bound = 0.015 if m <= lh.SKINNY_MAX_ROWS else 0.03
    assert err < bound, err
    # The skinny op against the dequantized weights it reads: kernel error only.
    if m <= lh.SKINNY_MAX_ROWS:
        deq = (w_q.float() - 128) * w_s.float().repeat_interleave(group, dim=1)
        assert _rel(out, x.float() @ deq.t()) < 5e-3


@pytest.mark.parametrize("m", ROWS)
def test_group64_closer_than_128(head, m):
    w, qs = head
    if m > lh.SKINNY_MAX_ROWS and _g64_wmma_missing(qs[64][0], qs[64][2]):
        pytest.skip("image predates the 64-group w8a8_wmma_gemm instance")
    x = _x(m)
    ref = F.linear(x, w)
    e = {g: _rel(lh.head_logits(x, *qs[g], None, _cu(), g), ref) for g in qs}
    assert e[64] < e[128], e


# 200 rows: prompt logprobs (a row per prompt token), rescored in 64-row chunks.
@pytest.mark.parametrize("m", [*ROWS, 200])
@pytest.mark.parametrize("k", [1, 64])
def test_rescore_argmax_and_topk(head, m, k):
    """Mode rescore: the recomputed logits equal the bf16 head's to within its
    own rounding (almost all bitwise), the argmax is the bf16 argmax, and
    nothing outside the top k exceeds the smallest recomputed logit."""
    w, qs = head
    w_q, w_s, w_s32 = qs[128]
    x = _x(m, seed=2)
    ref = F.linear(x, w)
    out, top = lh.rescore_with_top(x, w_q, w_s, w_s32, w, None, _cu(), 128, k, False)
    assert out.shape == (m, N) and out.dtype == torch.bfloat16
    assert top.shape == (m, k)
    torch.testing.assert_close(
        out, lh.rescore_logits(x, w_q, w_s, w_s32, w, None, _cu(), 128, k, False)
    )
    got, want = out.gather(1, top).float(), ref.gather(1, top).float()
    # One bf16 step: both are fp32 sums of the same products, rounded once.
    assert ((got - want).abs() <= want.abs() * 2**-7 + 1e-6).all()
    assert (got == want).float().mean().item() >= 0.98
    floor = got.amin(-1, keepdim=True)
    rest = out.float().scatter(1, top, float("-inf"))
    assert (rest <= floor).all()
    # Argmax: the bf16 argmax is in the int8 top k here (k=1 needs the int8
    # argmax to be it; random rows have clear winners). Ties within one bf16
    # step count as equal.
    best = out.argmax(-1)
    ref_best = ref.float().argmax(-1)
    in_top = (top == ref_best[:, None]).any(-1)
    gap = ref.float().amax(-1) - ref.float().gather(1, best[:, None]).squeeze(1)
    ok = gap <= ref.float().amax(-1).abs() * 2**-7
    assert ok[in_top].all()
    if k == 64:
        assert in_top.all()


@pytest.mark.parametrize("m", [1, 9])
def test_rescore_fp32_head(head, m):
    """head_dtype float32: the recomputed logits are the unrounded fp32 sums."""
    w, qs = head
    x = _x(m, seed=3)
    out, top = lh.rescore_with_top(x, *qs[128], w, None, _cu(), 128, 64, True)
    assert out.dtype == torch.float32
    ref = x.float() @ w.float().t()
    # Same products, fp32 sums in another order.
    torch.testing.assert_close(
        out.gather(1, top), ref.gather(1, top), rtol=1e-5, atol=1e-4
    )
    assert torch.equal(out.argmax(-1), ref.argmax(-1))


@pytest.mark.parametrize("m", [1, 8, 16])
def test_rescore_cuda_graph(head, m):
    """The rescore path captured in a CUDA graph and replayed on new rows gives
    what it gives eagerly: fixed shapes, no host sync."""
    w, qs = head
    w_q, w_s, w_s32 = qs[128]
    cu = _cu()
    x_static = _x(m, seed=4).clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            lh.rescore_logits(x_static, w_q, w_s, w_s32, w, None, cu, 128, 64, False)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_static = lh.rescore_logits(
            x_static, w_q, w_s, w_s32, w, None, cu, 128, 64, False
        )
    for seed in (5, 6):
        x_new = _x(m, seed=seed)
        x_static.copy_(x_new)
        graph.replay()
        eager = lh.rescore_logits(x_new, w_q, w_s, w_s32, w, None, cu, 128, 64, False)
        torch.cuda.synchronize()
        # Same kernels on the same rows; only a top-k tie at the k-th place
        # broken the other way could move an entry (by the int8 error).
        assert (out_static == eager).float().mean().item() > 0.9999
        torch.testing.assert_close(out_static, eager, rtol=0.05, atol=0.05)
        ref = F.linear(x_new, w).float()
        picked = ref.gather(1, out_static.argmax(-1)[:, None]).squeeze(1)
        assert ((ref.amax(-1) - picked) <= ref.amax(-1).abs() * 2**-7).all()


class _Head(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)


@pytest.mark.parametrize("mode", ["replace128", "replace64", "rescore"])
def test_convert_memory(mode):
    """A replace mode frees the bf16 weight (the parameter becomes the uint8
    tensor), rescore keeps it; both add int8 + scales."""
    torch.cuda.empty_cache()
    layer = _Head(_weights(n=65536))
    bf16_bytes = layer.weight.numel() * 2
    before = torch.cuda.memory_allocated()
    res = lh.convert(layer, mode, _cu())
    if isinstance(res, str) and "Scale must be [G, N]" in res:
        pytest.skip("image predates the 64-group w8a8_wmma_gemm instance")
    assert not isinstance(res, str), res
    added, freed = res
    group, keep = lh.MODES[mode]
    int8_bytes = 65536 * (K + 128) + 65536 * (K // group) * (2 + 4)
    # The caching allocator rounds blocks (2 MiB segments): a few MiB of slack.
    slack = 8 << 20
    assert abs(added - int8_bytes) <= slack, (added, int8_bytes)
    delta = torch.cuda.memory_allocated() - before
    if keep:
        assert freed == 0 and layer.weight.dtype == torch.bfloat16
        assert abs(delta - int8_bytes) <= slack
    else:
        assert abs(freed - bf16_bytes) <= slack, (freed, bf16_bytes)
        assert layer.weight.dtype == torch.uint8
        assert abs(delta - (int8_bytes - bf16_bytes)) <= slack
        assert lh.replaced(layer)
        assert not any(p.dtype == torch.bfloat16 for p in layer.parameters())
    st = layer._strix_lm_w8
    assert st[3] == group and st[5] == (lh.DEFAULT_RESCORE_K if keep else 0)
    x = _x(4)
    out = lh.head_logits(x, st[0], st[1], st[2], None, st[4], group)
    assert out.shape == (4, 65536) and torch.isfinite(out).all()


def test_ops_compile():
    """The ops trace under torch.compile(fullgraph=True) and match the eager
    functions."""
    w = _weights(n=4096)
    w_q, w_s, w_s32 = lh.quantize(w, 128)
    cu = _cu()

    def f(x):
        a = torch.ops.strix.lm_head_w8(x, w_q, w_s, w_s32, None, cu, 128)
        b = torch.ops.strix.lm_head_w8_rescore(
            x, w_q, w_s, w_s32, w, None, cu, 128, 64, False
        )
        return a, b

    cf = torch.compile(f, fullgraph=True, dynamic=False)
    for m in (1, 16):
        x = _x(m, seed=7)
        a, b = cf(x)
        torch.testing.assert_close(a, lh.head_logits(x, w_q, w_s, w_s32, None, cu, 128))
        torch.testing.assert_close(
            b, lh.rescore_logits(x, w_q, w_s, w_s32, w, None, cu, 128, 64, False)
        )


def test_register_after_dense_w8_wraps_methods(monkeypatch):
    """dense_w8.register() sets strix_wrapped; lm_head_w8.register() must still
    install its own wrappers outside them (regression for silent no-op)."""
    from strix_vllm import dense_w8
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    monkeypatch.setenv("STRIX_LM_HEAD_W8", "replace128")
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    for cls in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod):
        monkeypatch.setattr(cls, "process_weights_after_loading", cls.process_weights_after_loading)
        monkeypatch.setattr(cls, "apply", cls.apply)
    monkeypatch.setattr(LogitsProcessor, "_apply_head", LogitsProcessor._apply_head)

    dense_w8.register()
    assert getattr(UnquantizedLinearMethod.apply, "strix_wrapped", False)
    assert getattr(UnquantizedEmbeddingMethod.apply, "strix_wrapped", False)
    assert getattr(LogitsProcessor._apply_head, "strix_wrapped", False)

    lh.register()
    assert getattr(UnquantizedLinearMethod.apply, "strix_lm_head_w8_wrapped", False)
    assert getattr(UnquantizedEmbeddingMethod.apply, "strix_lm_head_w8_wrapped", False)
    assert getattr(LogitsProcessor._apply_head, "strix_lm_head_w8_wrapped", False)


def test_forward_skip_rescore_calls_raw_ops(monkeypatch):
    """skip_rescore=True routes w4rescore to lm_head_w4 and rescore to lm_head_w8."""
    calls = []

    def fake_w4(x, q, s, bias, group, n):
        calls.append(("w4", x.shape, n))
        return torch.zeros(x.size(0), n, dtype=x.dtype)

    def fake_w4_rescore(x, q, s, w, bias, group, k, out_fp32, stats=None):
        calls.append(("w4_rescore", x.shape, k))
        return torch.zeros(x.size(0), w.size(0), dtype=x.dtype), torch.zeros(x.size(0), k, dtype=torch.int64)

    def fake_w8(x, q, s, s32, bias, cu, group):
        calls.append(("w8", x.shape, group))
        return torch.zeros(x.size(0), q.size(0), dtype=x.dtype)

    def fake_w8_rescore(x, q, s, s32, w, bias, cu, group, k, out_fp32):
        calls.append(("w8_rescore", x.shape, k))
        return torch.zeros(x.size(0), w.size(0), dtype=x.dtype)

    monkeypatch.setattr(lh, "w4_logits", fake_w4)
    monkeypatch.setattr(lh, "w4_rescore_with_top", fake_w4_rescore)
    monkeypatch.setattr(torch.ops.strix, "lm_head_w8", fake_w8)
    monkeypatch.setattr(torch.ops.strix, "lm_head_w8_rescore", fake_w8_rescore)

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.zeros(64, 128, dtype=torch.bfloat16), requires_grad=False)
    x = torch.zeros(3, 128, dtype=torch.bfloat16)

    layer._strix_lm_w8 = (torch.zeros(64, 64, dtype=torch.int8), torch.zeros(64, 1, dtype=torch.bfloat16),
                          None, 128, 40, 64, "w4", None, [0], 20)
    lh.forward(layer, x, None, skip_rescore=False)
    lh.forward(layer, x, None, skip_rescore=True)

    layer._strix_lm_w8 = (torch.zeros(64, 128, dtype=torch.uint8), torch.zeros(64, 1, dtype=torch.bfloat16),
                          torch.zeros(1, 64, dtype=torch.float32), 128, 40, 64)
    lh.forward(layer, x, None, skip_rescore=False)
    lh.forward(layer, x, None, skip_rescore=True)

    assert [c[0] for c in calls] == ["w4_rescore", "w4", "w8_rescore", "w8"]


def test_eagle_mtp_sets_skip_rescore_on_draft_only(monkeypatch):
    """draft_head._register_eagle_mtp is opt-in via STRIX_ENABLE=draft_head_skip_rescore,
    marks the draft logits_processor only, and honors STRIX_DISABLE=draft_head_skip_rescore."""
    import types

    from strix_vllm import draft_head as dh
    from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator

    shared_head = types.SimpleNamespace(
        _strix_lm_w8=(None, None, None, 128, 40, 64, "w4", None, [0], 20)
    )
    target_lp = types.SimpleNamespace()
    target = types.SimpleNamespace(
        logits_processor=target_lp,
        get_language_model=lambda: types.SimpleNamespace(logits_processor=target_lp),
    )

    def make_fake_load(draft_lp):
        def _load(self, t, names):
            return types.SimpleNamespace(
                lm_head=shared_head, logits_processor=draft_lp, parameters=lambda: []
            )
        return _load

    # Default case (off): leaves draft_lp untouched.
    draft_lp0 = types.SimpleNamespace()
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.setattr(EagleSpeculator, "load_draft_model", make_fake_load(draft_lp0))
    dh._register_eagle_mtp()
    spec = EagleSpeculator.__new__(EagleSpeculator)
    spec.load_draft_model(target, set())
    assert not hasattr(draft_lp0, "_strix_skip_rescore")

    # Enabled case: sets draft_lp._strix_skip_rescore = True, leaves target_lp untouched.
    draft_lp = types.SimpleNamespace()
    monkeypatch.setenv("STRIX_ENABLE", "draft_head_skip_rescore")
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.setattr(EagleSpeculator, "load_draft_model", make_fake_load(draft_lp))
    dh._register_eagle_mtp()
    spec.load_draft_model(target, set())
    assert getattr(draft_lp, "_strix_skip_rescore", False) is True
    assert not hasattr(target_lp, "_strix_skip_rescore")

    # Disabled case: STRIX_DISABLE=draft_head_skip_rescore overrides STRIX_ENABLE.
    draft_lp2 = types.SimpleNamespace()
    monkeypatch.setenv("STRIX_ENABLE", "draft_head_skip_rescore")
    monkeypatch.setenv("STRIX_DISABLE", "draft_head_skip_rescore")
    monkeypatch.setattr(EagleSpeculator, "load_draft_model", make_fake_load(draft_lp2))
    dh._register_eagle_mtp()
    spec.load_draft_model(target, set())
    assert not hasattr(draft_lp2, "_strix_skip_rescore")


def test_w2rescore_mode_convert_and_forward():
    assert lh.MODES["w2rescore"] == (64, True)
    assert "w2rescore" in lh.W2_MODES

    w = _weights(256, 512, seed=42)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    res = lh.convert(layer, "w2rescore", _cu(), k=32)
    assert isinstance(res, tuple), f"convert failed: {res}"
    added, freed = res
    assert added > 0 and freed == 0
    assert layer._strix_lm_w8[3] == 64
    assert layer._strix_lm_w8[6] == "w2"

    for m in (1, 3, 12):
        x = _x(m, k=512, seed=10 + m)
        got = lh.forward(layer, x, None, out_dtype=torch.float32)
        ref = torch.nn.functional.linear(x, w).float()
        top_got = got.argmax(dim=-1)
        top_ref = ref.argmax(dim=-1)
        assert torch.equal(top_got, top_ref), f"mode=w2rescore M={m}: argmax mismatch"

