# SPDX-License-Identifier: GPL-3.0-only
"""CPU gate / rebind / disable tests and GPU parity tests for Gemma-4 MoE
routing (C12):
  - strix::gemma4_routing_bf16 (csrc/moe/gemma4_routing_bf16.hip)
  - python/strix_vllm/models/gemma4/routing.py plugin wrapper and STRIX_DISABLE gate

CPU tests run anywhere:
    python -m pytest tests/test_gemma4_routing.py -q -k "not gpu"

Full suite on gfx1151 (inside the test container):
    bench/container/run.sh python -m pytest tests/test_gemma4_routing.py -q
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest
import torch

import strix
import strix_vllm.models.gemma4.routing as gr


def _gpu_available() -> bool:
    try:
        return bool(strix.is_supported_device())
    except Exception:
        return False


needs_gpu = pytest.mark.skipif(not _gpu_available(), reason="needs gfx1151")


def _ref_gemma4_routing(
    gating_output: torch.Tensor,
    topk: int,
    per_expert_scale: torch.Tensor | None,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 reference matching vLLM's `_gemma4_routing_kernel`."""
    t, e = gating_output.shape
    device = gating_output.device
    if t == 0:
        return (
            torch.empty((0, topk), dtype=torch.float32, device=device),
            torch.empty((0, topk), dtype=torch.int32, device=device),
        )
    logits = gating_output.float()
    bits = logits.contiguous().view(torch.int32)
    sign_b = bits >> 31
    min32 = -2147483648
    key = torch.where(sign_b == 0, bits ^ -1, bits ^ min32)
    sk64 = key.to(torch.int64) & 0xFFFFFFFF
    offs = torch.arange(e, dtype=torch.int64, device=device).unsqueeze(0)
    packed = (sk64 << 32) | offs
    sorted_p = torch.sort(packed, dim=-1, descending=False).values
    topk_ids = (sorted_p[:, :topk] & 0xFFFFFFFF).to(torch.int32)

    top_logits = logits.gather(1, topk_ids.to(torch.int64))
    max_l = logits.max(dim=-1, keepdim=True).values
    raw_exp = torch.exp2((top_logits - max_l) * 1.4426950408889634)
    renorm = raw_exp.sum(dim=-1, keepdim=True)
    renorm = torch.where(renorm > 0.0, renorm, torch.ones_like(renorm))
    weights = raw_exp / renorm
    if per_expert_scale is not None:
        scales = per_expert_scale.float()[topk_ids.to(torch.int64)]
        weights = weights * scales

    if is_padding is not None:
        pad = is_padding[:t].to(torch.bool).unsqueeze(-1)
        topk_ids = torch.where(pad, torch.full_like(topk_ids, -1), topk_ids)
        weights = torch.where(pad, torch.zeros_like(weights), weights)

    return weights.to(torch.float32), topk_ids.to(torch.int32)


def _try_gemma4_triton():
    """Return unwrapped `gemma4_fused_routing_kernel_triton` if importable, else None."""
    try:
        mod = importlib.import_module(gr.MODULE)
    except Exception:
        return None
    fn = getattr(mod, "gemma4_fused_routing_kernel_triton", None)
    if fn is None:
        return None
    while getattr(fn, "_strix_orig", None) is not None:
        fn = fn._strix_orig
    return fn


def _run_hip(
    gating_output: torch.Tensor,
    topk: int,
    per_expert_scale: torch.Tensor | None = None,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    t = gating_output.shape[0]
    weights = torch.empty((t, topk), dtype=torch.float32, device=gating_output.device)
    ids = torch.empty((t, topk), dtype=torch.int32, device=gating_output.device)
    torch.ops.strix.gemma4_routing_bf16(
        weights, ids, gating_output, int(topk), per_expert_scale, is_padding
    )
    return weights, ids


def _assert_routing_match(
    got_w: torch.Tensor,
    got_ids: torch.Tensor,
    ref_w: torch.Tensor,
    ref_ids: torch.Tensor,
) -> None:
    assert got_w.shape == ref_w.shape and got_w.dtype == torch.float32
    assert got_ids.shape == ref_ids.shape and got_ids.dtype == torch.int32
    assert torch.equal(got_ids, ref_ids), (
        f"topk_ids mismatch:\n  got={got_ids[:4]}\n  ref={ref_ids[:4]}"
    )
    if ref_w.numel() > 0:
        torch.testing.assert_close(got_w, ref_w, atol=1e-6, rtol=1e-5)


# ---------------------------------------------------------------------------
# CPU registry, gate, rebind, and disable tests (no GPU or vLLM required)
# ---------------------------------------------------------------------------


def test_registry_row():
    sel = lambda **kw: strix.select(  # noqa: E731
        gr.NAME,
        **{
            "num_experts": 128,
            "top_k": 8,
            "dtype": torch.float32,
            "scale_dtype": torch.bfloat16,
            **kw,
        },
    )
    for e in (1, 16, 64, 128, 256, 512):
        assert sel(num_experts=e) == "gemma4_routing_bf16", e
    for e in (0, -1, 513, 1024):
        assert sel(num_experts=e) is None, e
    for k in (1, 2, 4, 8, 16):
        assert sel(top_k=k) == "gemma4_routing_bf16", k
    for k in (0, -1, 17, 32):
        assert sel(top_k=k) is None, k
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        assert sel(dtype=dt) == "gemma4_routing_bf16", dt
    assert sel(dtype=torch.float64) is None
    assert sel(dtype=torch.int32) is None
    for sdt in (None, torch.bfloat16, torch.float16, torch.float32):
        assert sel(scale_dtype=sdt) == "gemma4_routing_bf16", sdt
    assert sel(scale_dtype=torch.float64) is None


@pytest.mark.parametrize("e", [1, 32, 64, 128, 256, 512])
@pytest.mark.parametrize("topk", [1, 4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("scale_dtype", [None, torch.bfloat16, torch.float16, torch.float32])
def test_takes_accepts(e, topk, dtype, scale_dtype):
    if topk > e:
        return
    logits = torch.zeros((4, e), dtype=dtype)
    scale = torch.ones(e, dtype=scale_dtype) if scale_dtype is not None else None
    assert gr.takes(logits, topk, scale)
    for pad_dtype in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        pad = torch.zeros(4, dtype=pad_dtype)
        assert gr.takes(logits, topk, scale, pad)
    # Empty batch (T = 0) and non-contiguous input are accepted.
    assert gr.takes(torch.empty((0, e), dtype=dtype), topk, scale)
    assert gr.takes(torch.zeros((e, 4), dtype=dtype).t(), topk, scale)


def test_takes_refuses():
    logits = torch.zeros((4, 128), dtype=torch.float32)
    scale = torch.ones(128, dtype=torch.bfloat16)

    # Bad E or topk
    assert not gr.takes(torch.zeros((4, 0), dtype=torch.float32), 1, None)
    assert not gr.takes(torch.zeros((4, gr.MAX_EXPERTS + 1), dtype=torch.float32), 8, None)
    assert not gr.takes(logits, 0, scale)
    assert not gr.takes(logits, gr.MAX_TOP_K + 1, scale)
    assert not gr.takes(torch.zeros((4, 4), dtype=torch.float32), 8, None)
    assert not gr.takes(logits, True, scale)  # bool is not a valid topk

    # Wrong dims / dtypes for logits
    assert not gr.takes(torch.zeros(128, dtype=torch.float32), 8, scale)
    assert not gr.takes(torch.zeros((2, 4, 128), dtype=torch.float32), 8, scale)
    assert not gr.takes(logits.double(), 8, scale)
    assert not gr.takes(logits.to(torch.int32), 8, scale)

    # Wrong scale shape / dtype
    assert not gr.takes(logits, 8, torch.ones(64, dtype=torch.bfloat16))
    assert not gr.takes(logits, 8, torch.ones((1, 128), dtype=torch.bfloat16))
    assert not gr.takes(logits, 8, torch.ones(128, dtype=torch.float64))

    # Wrong is_padding shape / dtype
    assert not gr.takes(logits, 8, scale, torch.zeros((4, 1), dtype=torch.bool))
    assert not gr.takes(logits, 8, scale, torch.zeros(3, dtype=torch.bool))
    assert not gr.takes(logits, 8, scale, torch.zeros(4, dtype=torch.float32))


def _fake_gemma4_module():
    orig_calls = []

    def gemma4_fused_routing_kernel_triton(
        gating_output, topk, per_expert_scale, num_warps=1, *, is_padding=None
    ):
        orig_calls.append((gating_output.shape, topk, num_warps, is_padding is not None))
        return _ref_gemma4_routing(gating_output, topk, per_expert_scale, is_padding)

    mod = types.SimpleNamespace(
        gemma4_fused_routing_kernel_triton=gemma4_fused_routing_kernel_triton
    )
    return mod, orig_calls


def test_install_rebinds_and_is_idempotent():
    assert gr.install(None) is False
    assert gr.install(types.SimpleNamespace()) is False

    mod, _ = _fake_gemma4_module()
    orig = mod.gemma4_fused_routing_kernel_triton
    assert gr.install(mod) is True
    assert getattr(mod.gemma4_fused_routing_kernel_triton, "_strix", False)
    assert mod.gemma4_fused_routing_kernel_triton._strix_orig is orig
    # Second call is a no-op (no double-wrapping).
    assert gr.install(mod) is False
    assert mod.gemma4_fused_routing_kernel_triton._strix_orig is orig


@pytest.mark.parametrize(
    "disable_val, expect_patched",
    [
        ("", True),
        ("all", False),
        ("gemma4_routing", False),
        ("other_op", True),
        ("other_op,gemma4_routing", False),
    ],
)
def test_register_disable_gates(monkeypatch, disable_val, expect_patched):
    mod, _ = _fake_gemma4_module()
    if disable_val:
        monkeypatch.setenv("STRIX_DISABLE", disable_val)
    else:
        monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.setattr(gr, "_has_op", lambda: True)
    monkeypatch.setattr(gr, "_try_import", lambda name: mod if name == gr.MODULE else None)

    gr.register()
    assert getattr(mod.gemma4_fused_routing_kernel_triton, "_strix", False) is expect_patched


def test_cpu_fallback_calls_orig(monkeypatch):
    mod, orig_calls = _fake_gemma4_module()
    assert gr.install(mod) is True

    hip_calls = []
    monkeypatch.setattr(
        torch.ops.strix,
        "gemma4_routing_bf16",
        lambda *args: hip_calls.append(args),
        raising=False,
    )

    logits = torch.randn(4, 128, dtype=torch.float32)
    scale = torch.ones(128, dtype=torch.bfloat16)
    w, ids = mod.gemma4_fused_routing_kernel_triton(logits, 8, scale)
    ref_w, ref_ids = _ref_gemma4_routing(logits, 8, scale)
    _assert_routing_match(w, ids, ref_w, ref_ids)
    assert len(orig_calls) == 1
    assert len(hip_calls) == 0


def test_wrapper_log_once_format(monkeypatch):
    logged_records = []

    class _FakeLogger:
        def info(self, msg, *args):
            logged_records.append(msg % args)

    fake_vllm_logger = types.SimpleNamespace(init_logger=lambda _name: _FakeLogger())
    monkeypatch.setattr(gr, "_logged", set())
    monkeypatch.setitem(sys.modules, "vllm.logger", fake_vllm_logger)

    gr._log_once(128, 8, True)
    gr._log_once(128, 8, True)
    gr._log_once(128, 8, False)

    assert logged_records == [
        "libstrix: Gemma-4 MoE routing(E=128, top_k=8) -> strix gemma4_routing_bf16",
        "libstrix: Gemma-4 MoE routing(E=128, top_k=8) -> Triton _gemma4_routing_kernel",
    ]


# ---------------------------------------------------------------------------
# GPU parity, tie-breaking, padding, torch.compile, and CUDA graph tests
# ---------------------------------------------------------------------------


@needs_gpu
@pytest.mark.parametrize("e", [64, 128, 256])
@pytest.mark.parametrize("topk", [4, 8])
@pytest.mark.parametrize("t", [0, 1, 4, 8, 32, 2048])
@pytest.mark.parametrize("logit_dtype", [torch.bfloat16, torch.float32])
def test_gpu_parity_sweep(e, topk, t, logit_dtype):
    gen = torch.Generator(device="cuda").manual_seed(1000 * e + 17 * topk + t)
    logits = torch.randn((t, e), generator=gen, device="cuda", dtype=torch.float32).to(
        logit_dtype
    )
    scale = (
        torch.randn(e, generator=gen, device="cuda", dtype=torch.float32) * 0.5 + 1.0
    ).to(torch.bfloat16)

    got_w, got_ids = _run_hip(logits, topk, scale)
    ref_w, ref_ids = _ref_gemma4_routing(logits, topk, scale)
    _assert_routing_match(got_w, got_ids, ref_w, ref_ids)

    triton_fn = _try_gemma4_triton()
    if triton_fn is not None and t > 0:
        tri_w, tri_ids = triton_fn(logits, topk, scale)
        _assert_routing_match(got_w, got_ids, tri_w, tri_ids)


@needs_gpu
@pytest.mark.parametrize(
    "e,topk,t,logit_dtype,scale_dtype",
    [
        (16, 1, 5, torch.float32, torch.float32),
        (48, 8, 159, torch.bfloat16, torch.bfloat16),
        (100, 8, 160, torch.float16, torch.float16),  # wpb=1 upper boundary
        (128, 8, 161, torch.float32, None),           # wpb=4 lower boundary + no scale
        (512, 16, 162, torch.bfloat16, torch.float32),  # max E=512 (EPL=16), max top_k=16
        (512, 8, 7, torch.float32, torch.bfloat16),
    ],
)
def test_gpu_extra_geometries_and_dtypes(e, topk, t, logit_dtype, scale_dtype):
    gen = torch.Generator(device="cuda").manual_seed(42 + e + topk + t)
    logits = torch.randn((t, e), generator=gen, device="cuda", dtype=torch.float32).to(
        logit_dtype
    )
    scale = (
        (torch.randn(e, generator=gen, device="cuda", dtype=torch.float32) * 0.3 + 1.0).to(
            scale_dtype
        )
        if scale_dtype is not None
        else None
    )

    got_w, got_ids = _run_hip(logits, topk, scale)
    ref_w, ref_ids = _ref_gemma4_routing(logits, topk, scale)
    _assert_routing_match(got_w, got_ids, ref_w, ref_ids)

    triton_fn = _try_gemma4_triton()
    if triton_fn is not None:
        tri_scale = (
            scale if scale is not None else torch.ones(e, device="cuda", dtype=torch.float32)
        )
        tri_w, tri_ids = triton_fn(logits, topk, tri_scale)
        _assert_routing_match(got_w, got_ids, tri_w, tri_ids)


@needs_gpu
@pytest.mark.parametrize("e,topk", [(64, 4), (128, 8), (256, 8)])
def test_gpu_ties_and_edge_cases(e, topk):
    scale = torch.linspace(0.5, 1.5, e, device="cuda", dtype=torch.float32)

    rows = []
    # 1. All zeros -> must select 0..topk-1 in order.
    rows.append(torch.zeros(e, device="cuda", dtype=torch.float32))
    # 2. All identical negative constant -> must select 0..topk-1.
    rows.append(torch.full((e,), -3.25, device="cuda", dtype=torch.float32))
    # 3. Partial ties across lanes and EPL slots right on the top-k boundary.
    row_tie = torch.full((e,), -5.0, device="cuda", dtype=torch.float32)
    # Tie many indices across lanes/slots at 1.0 to fill the remaining topk-2 slots.
    for idx in range(5, e, 7):
        row_tie[idx] = 1.0
    row_tie[e - 1] = 2.0  # clear #1 at the last lane/slot
    row_tie[33] = 2.0     # tied with e - 1 -> 33 must precede e - 1
    rows.append(row_tie)
    # 4. +0.0 vs -0.0: +0.0 must beat -0.0 (matching Triton's sign-bit bijection).
    row_zero = torch.full((e,), -0.0, device="cuda", dtype=torch.float32)
    for idx in (3, 19, 35, 63):
        if idx < e:
            row_zero[idx] = 0.0
    rows.append(row_zero)
    # 5. Extreme dynamic range with -inf entries.
    row_ext = torch.full((e,), float("-inf"), device="cuda", dtype=torch.float32)
    for idx in range(0, min(e, topk + 4)):
        row_ext[idx] = 100.0 - 25.0 * idx
    rows.append(row_ext)

    logits = torch.stack(rows, dim=0)
    got_w, got_ids = _run_hip(logits, topk, scale)
    ref_w, ref_ids = _ref_gemma4_routing(logits, topk, scale)
    _assert_routing_match(got_w, got_ids, ref_w, ref_ids)

    # Sanity-check exact expected tie outcomes on rows 0 and 1.
    expected_seq = torch.arange(topk, device="cuda", dtype=torch.int32)
    assert torch.equal(got_ids[0], expected_seq)
    assert torch.equal(got_ids[1], expected_seq)
    assert int(got_ids[2, 0].item()) == 33
    assert int(got_ids[2, 1].item()) == e - 1

    triton_fn = _try_gemma4_triton()
    if triton_fn is not None:
        tri_w, tri_ids = triton_fn(logits, topk, scale)
        _assert_routing_match(got_w, got_ids, tri_w, tri_ids)


@needs_gpu
@pytest.mark.parametrize("pad_dtype", [torch.bool, torch.uint8, torch.int32, torch.int64])
@pytest.mark.parametrize("t", [8, 256])
def test_gpu_is_padding(pad_dtype, t):
    e, topk = 128, 8
    gen = torch.Generator(device="cuda").manual_seed(77 + t)
    logits = torch.randn((t, e), generator=gen, device="cuda", dtype=torch.float32)
    scale = torch.linspace(0.75, 1.25, e, device="cuda", dtype=torch.bfloat16)
    pad_bool = (torch.arange(t, device="cuda") % 3) == 0
    is_padding = pad_bool.to(pad_dtype)

    got_w, got_ids = _run_hip(logits, topk, scale, is_padding)
    ref_w, ref_ids = _ref_gemma4_routing(logits, topk, scale, is_padding)
    _assert_routing_match(got_w, got_ids, ref_w, ref_ids)

    assert torch.all(got_ids[pad_bool] == -1)
    assert torch.all(got_w[pad_bool] == 0.0)

    triton_fn = _try_gemma4_triton()
    if triton_fn is not None:
        tri_w, tri_ids = triton_fn(logits, topk, scale, is_padding=pad_bool)
        _assert_routing_match(got_w, got_ids, tri_w, tri_ids)


@needs_gpu
def test_gpu_strided_and_non_contiguous():
    t, e, topk = 16, 128, 8
    wide = torch.randn((t, e + 37), device="cuda", dtype=torch.bfloat16)
    row_strided = wide[:, :e]
    scale = torch.randn(e, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0

    # Row-strided 2D view directly into the HIP op (stride(1) == 1, stride(0) > E).
    got_w, got_ids = _run_hip(row_strided, topk, scale)
    ref_w, ref_ids = _ref_gemma4_routing(row_strided, topk, scale)
    _assert_routing_match(got_w, got_ids, ref_w, ref_ids)

    # Non-contiguous transposed logits & sliced scale through the plugin wrapper.
    fallback_calls = 0

    def spy_orig(*args, **kwargs):
        nonlocal fallback_calls
        fallback_calls += 1
        return _ref_gemma4_routing(args[0], args[1], args[2], kwargs.get("is_padding"))

    wrapped = gr.wrap_gemma4_routing(spy_orig)
    non_contig = torch.randn((e, t), device="cuda", dtype=torch.float32).t()
    strided_scale = torch.randn(e * 2, device="cuda", dtype=torch.bfloat16)[::2]
    w2, ids2 = wrapped(non_contig, topk, strided_scale)
    ref_w2, ref_ids2 = _ref_gemma4_routing(non_contig, topk, strided_scale)
    _assert_routing_match(w2, ids2, ref_w2, ref_ids2)
    assert fallback_calls == 0


@needs_gpu
@pytest.mark.parametrize("logit_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_padding", [False, True])
def test_gpu_torch_compile_fullgraph(logit_dtype, use_padding):
    e, topk = 128, 8
    fallback_calls = 0

    def spy_orig(*args, **kwargs):
        nonlocal fallback_calls
        fallback_calls += 1
        return _ref_gemma4_routing(args[0], args[1], args[2], kwargs.get("is_padding"))

    wrapped = gr.wrap_gemma4_routing(spy_orig)
    torch._dynamo.reset()

    def fn(logits, scale, pad=None):
        return wrapped(logits, topk, scale, is_padding=pad)

    compiled = torch.compile(fn, fullgraph=True)
    scale = (torch.randn(e, device="cuda") * 0.25 + 1.0).to(torch.bfloat16)
    triton_fn = _try_gemma4_triton()

    for t in (1, 8, 256):
        logits = torch.randn((t, e), device="cuda", dtype=torch.float32).to(logit_dtype)
        pad = ((torch.arange(t, device="cuda") % 4) == 0) if use_padding else None
        got_w, got_ids = compiled(logits, scale, pad)
        ref_w, ref_ids = _ref_gemma4_routing(logits, topk, scale, pad)
        _assert_routing_match(got_w, got_ids, ref_w, ref_ids)
        if triton_fn is not None:
            tri_w, tri_ids = triton_fn(logits, topk, scale, is_padding=pad)
            _assert_routing_match(got_w, got_ids, tri_w, tri_ids)

    # Also verify dynamic batch dimension T compiles with fullgraph=True and zero breaks.
    torch._dynamo.reset()
    compiled_dyn = torch.compile(fn, fullgraph=True)
    logits_dyn = torch.randn((16, e), device="cuda", dtype=torch.float32).to(logit_dtype)
    torch._dynamo.mark_dynamic(logits_dyn, 0)
    pad_dyn = ((torch.arange(16, device="cuda") % 4) == 0) if use_padding else None
    if pad_dyn is not None:
        torch._dynamo.mark_dynamic(pad_dyn, 0)
    got_w, got_ids = compiled_dyn(logits_dyn, scale, pad_dyn)
    ref_w, ref_ids = _ref_gemma4_routing(logits_dyn, topk, scale, pad_dyn)
    _assert_routing_match(got_w, got_ids, ref_w, ref_ids)

    logits_dyn2 = torch.randn((37, e), device="cuda", dtype=torch.float32).to(logit_dtype)
    pad_dyn2 = ((torch.arange(37, device="cuda") % 4) == 0) if use_padding else None
    got_w2, got_ids2 = compiled_dyn(logits_dyn2, scale, pad_dyn2)
    ref_w2, ref_ids2 = _ref_gemma4_routing(logits_dyn2, topk, scale, pad_dyn2)
    _assert_routing_match(got_w2, got_ids2, ref_w2, ref_ids2)

    assert fallback_calls == 0


@needs_gpu
def test_gpu_cuda_graph():
    t, e, topk = 16, 128, 8
    logits = torch.randn((t, e), device="cuda", dtype=torch.float32)
    scale = (torch.randn(e, device="cuda") * 0.25 + 1.0).to(torch.bfloat16)
    is_padding = (torch.arange(t, device="cuda") % 5) == 0

    w_nopad = torch.empty((t, topk), dtype=torch.float32, device="cuda")
    ids_nopad = torch.empty((t, topk), dtype=torch.int32, device="cuda")
    w_pad = torch.empty((t, topk), dtype=torch.float32, device="cuda")
    ids_pad = torch.empty((t, topk), dtype=torch.int32, device="cuda")

    def _run():
        torch.ops.strix.gemma4_routing_bf16(w_nopad, ids_nopad, logits, topk, scale, None)
        torch.ops.strix.gemma4_routing_bf16(w_pad, ids_pad, logits, topk, scale, is_padding)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _run()
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run()

    # Mutate inputs in-place and replay the captured graph.
    new_logits = torch.randn((t, e), device="cuda", dtype=torch.float32)
    logits.copy_(new_logits)
    w_nopad.zero_()
    ids_nopad.zero_()
    w_pad.zero_()
    ids_pad.zero_()

    graph.replay()
    torch.cuda.synchronize()

    ref_w0, ref_ids0 = _ref_gemma4_routing(new_logits, topk, scale, None)
    ref_w1, ref_ids1 = _ref_gemma4_routing(new_logits, topk, scale, is_padding)
    _assert_routing_match(w_nopad, ids_nopad, ref_w0, ref_ids0)
    _assert_routing_match(w_pad, ids_pad, ref_w1, ref_ids1)
