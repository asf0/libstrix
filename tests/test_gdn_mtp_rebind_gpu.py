# SPDX-License-Identifier: GPL-3.0-only
"""The fork's fused GDN spec-decode step on ROCm (its Triton port,
`fused_gdn_decode_post_conv_mtp_triton`) against the plugin's
`fused_mtp_decode_impl` (strix_vllm.gdn: strix::gdn_decode_mtp_bf16 where it
takes the call), at the shapes of the speculating recipes without ReplaySSM:
16 key heads and 32 (Qwen4-35B-A3B, MiniCPM-V-4.7) or 48 (Qwen3.8-Flash-Next)
value heads of 128, 3 tokens per request (MTP 2), 5 (DFlash 2 / DSpark with 4
drafts) and 8 (the HIP kernel's limit), 1 and 8 requests, fp32 state
(`mamba_ssm_dtype` of those checkpoints) and bf16.

Not bitwise by construction (sum orders, `log1pf` in the softplus); both
round the output to bf16 before the gated norm. The test prints the share of
equal output elements and the largest output and state differences.
STRIX_P6_TIMING=1 also times the port, the HIP kernel at each
STRIX_GDN_MTP_CHUNKS and the gated wrapper (with the gate's choice) under
CUDA graphs, and the port and wrapper eagerly with the host side (the fork
runs this op eagerly every step); printed, not asserted."""

import os

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

H, D = 16, 128


def _triton():
    mod = pytest.importorskip(
        "vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp")
    return mod.fused_gdn_decode_post_conv_mtp_triton


def _impl():
    from strix_vllm import gdn

    return gdn._wrap_mtp_decode_impl(_triton())()


def _inputs(reqs, per, hv, state_dtype, seed=0, width=None, null_rows=()):
    """One uniform spec-decode batch as the GDN backend builds it: `per`
    tokens per request, state slots 1.. (0 = no state), accepted counts
    1..per; `width`: the block table's columns (a wider table makes the
    state indices a column slice, as on the eager path)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    tokens = reqs * per
    qkv = (2 * H + hv) * D
    mixed = torch.randn(tokens, qkv, device="cuda", generator=g).bfloat16()
    ba = torch.randn(tokens, 2 * hv, device="cuda", generator=g).bfloat16()
    b, a = ba[:, :hv], ba[:, hv:]
    qkvz = torch.randn(tokens, qkv + hv * D, device="cuda", generator=g).bfloat16()
    gate = qkvz[:, qkv:].reshape(tokens, hv, D)
    slots = 1 + reqs * per
    table = torch.arange(1, slots, dtype=torch.int32, device="cuda").view(reqs, per)
    if width is not None and width > per:
        wide = torch.zeros(reqs, width, dtype=torch.int32, device="cuda")
        wide[:, :per] = table
        table = wide[:, :per]
    for r in null_rows:
        table[r] = 0
    acc = torch.randint(1, per + 1, (reqs,), generator=torch.Generator().manual_seed(seed))
    return dict(
        mixed_qkv=mixed, a=a, b=b,
        A_log=torch.rand(hv, device="cuda", generator=g),
        dt_bias=torch.randn(hv, device="cuda", generator=g),
        state_indices=table,
        cu_seqlens=torch.arange(0, tokens + 1, per, dtype=torch.int32, device="cuda"),
        num_accepted_tokens=acc.to(torch.int32).cuda(),
        state=(torch.randn(slots, hv, D, D, device="cuda", generator=g) * 0.05).to(state_dtype),
        output_gate=gate,
        norm_weight=torch.rand(D, device="cuda", generator=g) + 0.5,
        out=torch.empty(tokens, hv, D, dtype=torch.bfloat16, device="cuda"),
        scale=D**-0.5, norm_eps=1e-6, output_gate_activation="silu",
    )


@pytest.fixture(autouse=True)
def _hip_everywhere(monkeypatch):
    """The parity tests check the HIP kernel at every shape: lift the gate
    that sends large batches to the port (test_gate_choice checks it)."""
    monkeypatch.setenv("STRIX_GDN_MTP_HIP_MAX_HEADS", "1000000")
    monkeypatch.delenv("STRIX_GDN_MTP_CHUNKS", raising=False)


def _run(fn, inp):
    args = dict(inp)
    args["state"] = inp["state"].clone()
    args["out"] = torch.empty_like(inp["out"])
    fn(**args)
    return args["out"], args["state"]


@pytest.mark.parametrize("hv", [32, 48])
@pytest.mark.parametrize("per", [3, 5, 8])
@pytest.mark.parametrize("reqs", [1, 8])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_hip_matches_fork_triton(hv, per, reqs, state_dtype):
    from strix_vllm import gdn

    inp = _inputs(reqs, per, hv, state_dtype, seed=hv + per * 3 + reqs * 11)
    triton_fn = _triton()
    fallback_calls = 0

    def spy_triton(*args, **kwargs):
        nonlocal fallback_calls
        fallback_calls += 1
        return triton_fn(*args, **kwargs)

    hip_fn = gdn._wrap_mtp_decode_impl(spy_triton)()
    want_out, want_state = _run(triton_fn, inp)
    got_out, got_state = _run(hip_fn, inp)
    assert fallback_calls == 0, "MTP decode wrapper silently fell back to Triton"
    equal = float((got_out == want_out).float().mean())
    od = float((got_out.float() - want_out.float()).abs().max())
    sd = float((got_state.float() - want_state.float()).abs().max())
    print(f"HV={hv} {reqs}x{per} {state_dtype}: {100 * equal:.2f} % of outputs bitwise "
          f"equal, max |out diff| {od:.3g}, max |state diff| {sd:.3g}")
    torch.testing.assert_close(got_out.float(), want_out.float(), atol=3e-2, rtol=3e-2)
    tol = 1e-3 if state_dtype == torch.float32 else 2e-2
    torch.testing.assert_close(got_state.float(), want_state.float(), atol=tol, rtol=tol)
    # Slot 0 and the slots past the batch are never written.
    assert torch.equal(got_state[0], inp["state"][0])


@pytest.mark.parametrize("hv,per,reqs", [(32, 3, 8), (48, 5, 4), (32, 8, 1)])
def test_state_chunks_in_flight_same_bits(hv, per, reqs, monkeypatch):
    """STRIX_GDN_MTP_CHUNKS = 1, 2, 4 (state chunks read before the token
    loop) only reorders loads: outputs and states bit for bit."""
    inp = _inputs(reqs, per, hv, torch.float32, seed=7)
    runs = {}
    for chunks in ("1", "2", "4"):
        monkeypatch.setenv("STRIX_GDN_MTP_CHUNKS", chunks)
        runs[chunks] = _run(_impl(), inp)
    for chunks in ("2", "4"):
        assert torch.equal(runs[chunks][0], runs["1"][0])
        assert torch.equal(runs[chunks][1], runs["1"][1])


def test_gate_choice(monkeypatch):
    """As served (no override): HIP up to MTP_HIP_MAX_HEADS (request, value
    head) blocks, the port past it, bit for bit."""
    from strix_vllm import gdn

    monkeypatch.delenv("STRIX_GDN_MTP_HIP_MAX_HEADS")
    # 8 reqs x 32 heads = 256 blocks <= 1024 -> HIP (with auto NT stores > 24 MiB).
    med = _inputs(8, 3, 32, torch.float32, seed=9)
    assert gdn.mtp_decode_choice(med["state_indices"], med["state"], None) == "strix"
    small = _inputs(4, 3, 32, torch.float32, seed=9)  # 128 blocks
    assert gdn.mtp_decode_choice(small["state_indices"], small["state"], None) == "strix"
    # Overriding the cap below the batch routes to Triton bit for bit.
    monkeypatch.setenv("STRIX_GDN_MTP_HIP_MAX_HEADS", "128")
    assert gdn.mtp_decode_choice(med["state_indices"], med["state"], None) == "triton"
    want_out, want_state = _run(_triton(), med)
    got_out, got_state = _run(_impl(), med)
    assert torch.equal(got_out, want_out) and torch.equal(got_state, want_state)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_nontemporal_stores_same_bits(state_dtype, monkeypatch):
    """STRIX_GDN_MTP_NT = 0 vs 1 must produce identical bits."""
    inp = _inputs(8, 3, 32, state_dtype, seed=11)
    monkeypatch.setenv("STRIX_GDN_MTP_NT", "0")
    out0, st0 = _run(_impl(), inp)
    monkeypatch.setenv("STRIX_GDN_MTP_NT", "1")
    out1, st1 = _run(_impl(), inp)
    assert torch.equal(out0, out1) and torch.equal(st0, st1)


def test_eager_column_slice_and_null_slots():
    """The eager path's state indices are a column slice of the block table
    (rows not contiguous); a request whose source slot is 0 gets zero rows."""
    inp = _inputs(4, 5, 32, torch.float32, seed=3, width=9, null_rows=(2,))
    assert not inp["state_indices"].is_contiguous()
    want_out, want_state = _run(_triton(), inp)
    got_out, got_state = _run(_impl(), inp)
    assert not got_out[10:15].any() and not want_out[10:15].any()
    torch.testing.assert_close(got_out.float(), want_out.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(got_state, want_state, atol=1e-3, rtol=1e-3)


def test_past_eight_tokens_keeps_triton():
    """Up to 16 tokens per request runs HIP; past 16 keeps the Triton port bit for bit."""
    inp12 = _inputs(2, 12, 32, torch.float32, seed=5)
    want12, want_st12 = _run(_triton(), inp12)
    got12, got_st12 = _run(_impl(), inp12)
    torch.testing.assert_close(got12.float(), want12.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(got_st12, want_st12, atol=1e-3, rtol=1e-3)

    inp17 = _inputs(2, 17, 32, torch.float32, seed=6)
    want_out, want_state = _run(_triton(), inp17)
    got_out, got_state = _run(_impl(), inp17)
    assert torch.equal(got_out, want_out) and torch.equal(got_state, want_state)


def test_rebind_on_the_fork_module():
    from strix_vllm import gdn

    layer = pytest.importorskip("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn")
    saved = layer.fused_mtp_decode_impl
    try:
        if getattr(saved, "_strix", False):  # the plugin already registered
            layer.fused_mtp_decode_impl = lambda: layer.fused_gdn_decode_post_conv_mtp_triton
        gdn._register_mtp_decode_impl(layer)
        impl = layer.fused_mtp_decode_impl
        assert getattr(impl, "_strix", False)
        gdn._register_mtp_decode_impl(layer)
        assert layer.fused_mtp_decode_impl is impl
        inp = _inputs(1, 3, 32, torch.float32)
        want_out, _ = _run(_triton(), inp)
        got_out, _ = _run(impl(), inp)
        torch.testing.assert_close(got_out.float(), want_out.float(), atol=3e-2, rtol=3e-2)
    finally:
        layer.fused_mtp_decode_impl = saved


def _eager_us(fn, reps=500):
    """Per call with the host side included: the fork runs this op eagerly
    on every step (qwen_gdn_attention_core_fused_norm_packed is an
    eager_break_during_capture op), so the gate's Python counts."""
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    import time

    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / reps


def _graph_us(fn, reps=200):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10):
            fn()
    g.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / (reps * 10)


@pytest.mark.skipif(not os.environ.get("STRIX_P6_TIMING"), reason="STRIX_P6_TIMING=1")
@pytest.mark.parametrize("hv,per", [(32, 3), (48, 5), (32, 5)])
@pytest.mark.parametrize("reqs", [1, 2, 3, 4, 6, 8, 16])
def test_timing_under_graphs(hv, per, reqs, monkeypatch):
    """Per call: the Triton port, the HIP kernel forced on at each
    STRIX_GDN_MTP_CHUNKS (state chunks in flight; same bits), and the
    wrapper as served (the gate's choice), under CUDA graphs and eagerly."""
    from strix_vllm import gdn

    inp = _inputs(reqs, per, hv, torch.float32)
    tri, hip = _triton(), _impl()
    monkeypatch.delenv("STRIX_GDN_MTP_CHUNKS", raising=False)
    monkeypatch.delenv("STRIX_GDN_MTP_HIP_MAX_HEADS", raising=False)
    choice = gdn.mtp_decode_choice(inp["state_indices"], inp["state"], None)
    t_tri = _graph_us(lambda: tri(**inp))
    t_gate = _graph_us(lambda: hip(**inp))
    e_tri = _eager_us(lambda: tri(**inp))
    e_gate = _eager_us(lambda: hip(**inp))
    monkeypatch.setenv("STRIX_GDN_MTP_HIP_MAX_HEADS", "1000000")  # HIP everywhere
    raw = {}
    for chunks in ("1", "2", "4"):
        monkeypatch.setenv("STRIX_GDN_MTP_CHUNKS", chunks)  # read at capture
        raw[chunks] = _graph_us(lambda: hip(**inp))
    best = min(raw, key=raw.get)
    print(f"HV={hv} {reqs}x{per} ({reqs * hv} blocks): graphs Triton {t_tri:.2f} us, HIP "
          + ", ".join(f"chunks={c} {raw[c]:.2f}" for c in raw)
          + f" us (best chunks={best}, {raw[best] / t_tri - 1:+.1%} vs Triton); "
          f"gate -> {choice} {t_gate:.2f} us; eager Triton {e_tri:.2f}, gate {e_gate:.2f} us")
