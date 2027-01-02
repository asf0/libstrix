# SPDX-License-Identifier: GPL-3.0-only
"""P6 tier 1 on the CPU: the plugin's rebinds of fork call sites onto existing
HIP kernels, and the two default flips, with fake fork modules and the
kernels replaced by recorders at the CPU key (no GPU, no fork version
dependency).

- B1: the Qwen3.5 GDN fused gated norm (`_fused_gdn_gated_rms_norm` of
  vllm.models.qwen3_5.amd.model) -> strix::gdn_gated_rmsnorm_h128_bf16
  (strix_vllm.norm), the fork's Triton norm for the calls it refuses;
- B2: `fused_mtp_decode_impl` (qwen_gdn_linear_attn) -> strix::gdn_decode_mtp_bf16
  (strix_vllm.gdn), the fork's Triton port past 8 tokens per request or
  off-geometry;
- L7: raon1_moe_sweep on by default (strix_vllm.models.raon1.kernels._DEFAULT_ON);
- L5: the Inkling 2 loop blend's path log (inkling2_loop_big stays opt-in;
  the C++ policy is in tests/test_dispatch_inkling2_loop.py).
The GPU parity tests: tests/test_qwen35_fused_norm_gpu.py,
tests/test_gdn_mtp_rebind_gpu.py, tests/test_raon_sweep.py,
tests/test_inkling_loop_big_gpu.py."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import strix  # noqa: F401  (loads _C.so)
import torch

OPS = torch.ops.strix
D = 128


class Recorder:
    """`strix::<kernel>` at the CPU key: records its arguments and returns
    `result(*args)`."""

    def __init__(self, kernel, result=lambda *a: None):
        if not hasattr(OPS, kernel):
            pytest.skip(f"kernel library without strix::{kernel}")
        self.calls = []
        self.lib = torch.library.Library("strix", "IMPL")
        schema = getattr(OPS, kernel).default._schema

        def fn(*args, **kwargs):
            full = list(args)  # the dispatcher drops trailing defaults
            for a in schema.arguments[len(args):]:
                full.append(kwargs.get(a.name, a.default_value))
            self.calls.append(tuple(full))
            return result(*full)

        self.lib.impl(kernel, fn, "CPU")

    def close(self):
        self.lib._destroy()


@pytest.fixture
def env(monkeypatch):
    for v in ("STRIX_DISABLE", "STRIX_ENABLE"):
        monkeypatch.delenv(v, raising=False)
    return monkeypatch


# ---- B1: Qwen3.5 GDN fused gated norm ---------------------------------------------------


def _norm_call(tokens=5, heads=4, x_dtype=torch.bfloat16, z_offset=0, **over):
    qkv = 3 * heads * D
    qkvz = torch.randn(tokens, qkv + heads * D + 8).bfloat16()
    z = qkvz[:, qkv + z_offset: qkv + z_offset + heads * D]
    x = torch.randn(tokens, heads * D).to(x_dtype)
    kw = dict(out=x, out_proj=object(), x=x, z=z, weight=torch.rand(D) + 0.5, eps=1e-6,
              num_v_heads=heads, head_v_dim=D, norm_before_gate=True, activation="silu")
    kw.update(over)
    return kw


def _unsupported(kw):
    from strix_vllm import norm

    extra = {k: v for k, v in kw.items() if k not in (
        "out", "out_proj", "x", "z", "weight", "eps", "num_v_heads", "head_v_dim",
        "norm_before_gate", "activation")}
    return norm.fused_norm_unsupported(
        kw["x"], kw["z"], kw["weight"], kw["out"], kw["num_v_heads"], kw["head_v_dim"],
        kw["norm_before_gate"], kw["activation"], extra)


def test_fused_norm_gate():
    assert _unsupported(_norm_call()) is None
    assert _unsupported(_norm_call(activation="sigmoid")) is None
    assert _unsupported(_norm_call(weight=torch.rand(D).bfloat16())) is None
    assert _unsupported(_norm_call(scale=None)) is None  # an explicit no-FP8 scale
    for kw, why in (
        (_norm_call(scale=torch.ones(1)), "arguments"),
        (_norm_call(norm_before_gate=False), "after the gate"),
        (_norm_call(activation="gelu"), "activation"),
        (_norm_call(head_v_dim=64, num_v_heads=8), "head_v_dim"),
        (_norm_call(num_v_heads=3), "shapes"),
        (_norm_call(x_dtype=torch.float16), "layout"),
        (_norm_call(z_offset=1), "layout"),  # z not 16-byte aligned
        (_norm_call(weight=torch.rand(D).half()), "weight"),
        (_norm_call(weight=torch.rand(2 * D)[::2]), "weight"),
    ):
        assert why in (_unsupported(kw) or ""), why


def test_fused_norm_wrapper_calls_the_strix_kernel():
    from strix_vllm import norm

    fork = []
    rec = Recorder("gdn_gated_rmsnorm_h128_bf16",
                   lambda x, z, w, eps, act: torch.full(x.shape, 2.0, dtype=x.dtype))
    try:
        wrapped = norm._wrap_fused_norm(lambda **kw: fork.append(kw))
        assert wrapped._strix and wrapped._strix_orig is not None
        kw = _norm_call(tokens=5, heads=4, activation="sigmoid")
        before = kw["x"].clone()
        out = wrapped(**kw)
        assert not fork and len(rec.calls) == 1
        x, z, w, eps, act = rec.calls[0]
        assert x.shape == z.shape == (5, 4, D)
        assert x.data_ptr() == kw["x"].data_ptr() and z.data_ptr() == kw["z"].data_ptr()
        assert z.stride() == (kw["z"].stride(0), D, 1)
        assert w is kw["weight"] or w.data_ptr() == kw["weight"].data_ptr()
        assert eps == pytest.approx(1e-6) and act == 1
        # The out_proj input: a new [T, HV * 128] tensor; x / out untouched.
        assert out.shape == (5, 4 * D) and bool((out == 2).all())
        assert torch.equal(kw["x"], before)
        wrapped(**_norm_call(activation="swish"))
        assert rec.calls[1][4] == 0
    finally:
        rec.close()


def test_fused_norm_wrapper_falls_back_to_the_fork():
    from strix_vllm import norm

    fork = []
    sentinel = torch.zeros(1)

    def orig(**kw):
        fork.append(kw)
        return sentinel

    rec = Recorder("gdn_gated_rmsnorm_h128_bf16", lambda x, *a: x.clone())
    try:
        wrapped = norm._wrap_fused_norm(orig)
        for kw in (_norm_call(scale=torch.ones(1)), _norm_call(z_offset=1),
                   _norm_call(norm_before_gate=False)):
            assert wrapped(**kw) is sentinel
            assert set(fork[-1]) == set(kw)
            assert all(fork[-1][k] is kw[k] for k in kw)
        assert rec.calls == []
    finally:
        rec.close()


def test_fused_norm_rebind(env):
    from strix_vllm import norm

    calls = []

    def fork_fn(*, out, out_proj, **kw):
        calls.append(kw)
        return out

    mod = types.ModuleType(norm.QWEN3_5_AMD)
    mod._fused_gdn_gated_rms_norm = fork_fn
    env.setitem(sys.modules, norm.QWEN3_5_AMD, mod)
    norm._register_qwen3_5_fused_norm()
    fn = mod._fused_gdn_gated_rms_norm
    assert fn._strix and fn._strix_orig is fork_fn
    norm._register_qwen3_5_fused_norm()  # once
    assert mod._fused_gdn_gated_rms_norm is fn
    # STRIX_DISABLE=rms_norm_gated: norm.register leaves the fork's norm.
    mod._fused_gdn_gated_rms_norm = fork_fn
    env.setenv("STRIX_DISABLE", "rms_norm_gated")
    pytest.importorskip("vllm.model_executor.layers.layernorm")
    norm.register()
    assert mod._fused_gdn_gated_rms_norm is fork_fn


def test_fused_norm_rebind_without_the_module(env):
    from strix_vllm import norm

    env.setitem(sys.modules, norm.QWEN3_5_AMD, None)  # import raises ImportError
    norm._register_qwen3_5_fused_norm()


# ---- B2: GDN spec decode (MTP) --------------------------------------------------------


def _mtp_call(reqs=2, per=3, hv=8, h=4, state_dtype=torch.float32, idx_dtype=torch.int32,
              width=None, k=D, **over):
    tokens = reqs * per
    qkv = (2 * h) * k + hv * D
    mixed = torch.zeros(tokens, qkv).bfloat16()
    ba = torch.zeros(tokens, 2 * hv).bfloat16()
    qkvz = torch.zeros(tokens, qkv + hv * D).bfloat16()
    table = torch.arange(1, 1 + reqs * per, dtype=idx_dtype).view(reqs, per)
    if width:
        wide = torch.zeros(reqs, width, dtype=idx_dtype)
        wide[:, :per] = table
        table = wide[:, :per]
    kw = dict(
        mixed_qkv=mixed, a=ba[:, hv:], b=ba[:, :hv], A_log=torch.zeros(hv),
        dt_bias=torch.zeros(hv), state_indices=table,
        cu_seqlens=torch.arange(0, tokens + 1, per, dtype=torch.int32),
        num_accepted_tokens=torch.ones(reqs, dtype=torch.int32),
        state=torch.zeros(1 + reqs * per, hv, D, k, dtype=state_dtype),
        output_gate=qkvz[:, qkv:].reshape(tokens, hv, D), norm_weight=torch.ones(D),
        out=torch.empty(tokens, hv, D, dtype=torch.bfloat16), scale=k**-0.5,
        norm_eps=1e-6, output_gate_activation="silu",
    )
    kw.update(over)
    return kw


def _mtp_unsupported(kw):
    from strix_vllm import gdn

    return gdn.mtp_decode_unsupported(
        kw["mixed_qkv"], kw["a"], kw["b"], kw["A_log"], kw["dt_bias"], kw["state_indices"],
        kw["cu_seqlens"], kw["num_accepted_tokens"], kw["state"], kw["output_gate"],
        kw["norm_weight"], kw["out"], kw["output_gate_activation"])


def test_mtp_gate():
    for kw in (_mtp_call(), _mtp_call(per=8), _mtp_call(per=16), _mtp_call(hv=8, h=8),
               _mtp_call(hv=24, h=8), _mtp_call(hv=32, h=4),
               _mtp_call(state_dtype=torch.bfloat16),
               _mtp_call(width=9),  # the eager path's column slice of the block table
               _mtp_call(output_gate_activation="sigmoid"),
               _mtp_call(dt_bias=torch.zeros(8).bfloat16(), norm_weight=torch.ones(D).bfloat16())):
        assert _mtp_unsupported(kw) is None
    for kw, why in (
        (_mtp_call(per=17), "tokens per request"),
        (_mtp_call(per=24), "tokens per request"),
        (_mtp_call(state_dtype=torch.float16), "state"),
        (_mtp_call(k=64), "K = V = 128"),
        (_mtp_call(idx_dtype=torch.int64), "metadata"),
        (_mtp_call(hv=20, h=4), "heads"),  # HV / H = 5
        (_mtp_call(reqs=0), "no tokens"),
        (_mtp_call(output_gate_activation="relu"), "activation"),
        (_mtp_call(A_log=torch.zeros(8).bfloat16()), "A_log"),
        (_mtp_call(norm_weight=torch.ones(D).half()), "norm_weight"),
    ):
        assert why in (_mtp_unsupported(kw) or ""), why
    kw = _mtp_call()
    kw["out"] = kw["out"].transpose(0, 1).contiguous().transpose(0, 1)
    assert "out" in _mtp_unsupported(kw)
    kw = _mtp_call()
    kw["output_gate"] = torch.zeros(6, 8, 2 * D).bfloat16()[..., :D]
    assert "output_gate" in _mtp_unsupported(kw)


def test_mtp_impl_calls_the_strix_kernel():
    from strix_vllm import gdn

    triton = []
    rec = Recorder("gdn_decode_mtp_bf16")
    try:
        impl = gdn._wrap_mtp_decode_impl(lambda **kw: triton.append(kw))
        assert impl._strix
        fn = impl()
        kw = _mtp_call(width=9)
        got = fn(**kw, enable_pdl=True)  # NVIDIA-only flag: dropped
        assert got is kw["out"] and not triton and len(rec.calls) == 1
        args = rec.calls[0]
        assert len(args) == 15
        names = ["mixed_qkv", "a", "b", "A_log", "dt_bias", "state_indices", "cu_seqlens",
                 "num_accepted_tokens", "state", "output_gate", "norm_weight", "out"]
        for i, n in enumerate(names):
            if n == "state_indices":
                assert args[i].is_contiguous() and torch.equal(args[i], kw[n])
            else:
                assert args[i].data_ptr() == kw[n].data_ptr(), n
        assert args[12] == pytest.approx(D**-0.5) and args[13] == pytest.approx(1e-6)
        assert args[14] == "silu"
    finally:
        rec.close()


def test_mtp_impl_falls_back_to_the_triton_port():
    from strix_vllm import gdn

    triton = []
    rec = Recorder("gdn_decode_mtp_bf16")
    try:
        fn = gdn._wrap_mtp_decode_impl(lambda **kw: triton.append(kw) or kw["out"])()
        for kw in (_mtp_call(per=17), _mtp_call(state_dtype=torch.float16)):
            assert fn(**kw, enable_pdl=False) is kw["out"]
            assert set(triton[-1]) == set(kw)  # no enable_pdl
            assert all(triton[-1][k] is kw[k] for k in kw)
        assert rec.calls == []
    finally:
        rec.close()


def test_mtp_gate_sends_large_batches_to_the_triton_port(env):
    """Past MTP_HIP_MAX_HEADS (request, value head) blocks the port is the
    faster kernel (table in strix_vllm.gdn); STRIX_GDN_MTP_HIP_MAX_HEADS
    moves the bound."""
    from strix_vllm import gdn

    env.delenv("STRIX_GDN_MTP_HIP_MAX_HEADS", raising=False)
    assert gdn.mtp_hip_max_heads() == gdn.MTP_HIP_MAX_HEADS == 1024
    assert gdn.mtp_decode_prefers_triton(4, 32) is None  # 128 blocks: HIP
    assert gdn.mtp_decode_prefers_triton(1, 48) is None
    assert gdn.mtp_decode_prefers_triton(8, 64) is None  # 512 blocks: HIP
    assert "faster on Triton" in gdn.mtp_decode_prefers_triton(32, 64)  # 2048 > 1024
    env.setenv("STRIX_GDN_MTP_HIP_MAX_HEADS", "128")
    assert "faster on Triton" in gdn.mtp_decode_prefers_triton(8, 32)
    assert gdn.mtp_decode_prefers_triton(4, 48) is not None  # 192
    env.setenv("STRIX_GDN_MTP_HIP_MAX_HEADS", "2048")
    assert gdn.mtp_decode_prefers_triton(32, 64) is None
    env.setenv("STRIX_GDN_MTP_HIP_MAX_HEADS", "0")
    assert gdn.mtp_decode_prefers_triton(1, 32) is not None

    triton = []
    rec = Recorder("gdn_decode_mtp_bf16")
    try:
        fn = gdn._wrap_mtp_decode_impl(lambda **kw: triton.append(kw) or kw["out"])()
        env.setenv("STRIX_GDN_MTP_HIP_MAX_HEADS", "15")  # _mtp_call: 2 x 8 = 16 blocks
        kw = _mtp_call()
        assert gdn.mtp_decode_choice(kw["state_indices"], kw["state"], None) == "triton"
        assert fn(**kw) is kw["out"] and len(triton) == 1 and rec.calls == []
        env.setenv("STRIX_GDN_MTP_HIP_MAX_HEADS", "16")
        assert gdn.mtp_decode_choice(kw["state_indices"], kw["state"], None) == "strix"
        assert gdn.mtp_decode_choice(kw["state_indices"], kw["state"], "x") == "triton"
        fn(**kw)
        assert len(triton) == 1 and len(rec.calls) == 1
    finally:
        rec.close()


def test_mtp_impl_rebind():
    from strix_vllm import gdn

    def port(**kw):
        return kw["out"]

    def fork_impl():
        return port

    mod = SimpleNamespace(fused_mtp_decode_impl=fork_impl,
                          fused_gdn_decode_post_conv_mtp_triton=port)
    gdn._register_mtp_decode_impl(mod)
    impl = mod.fused_mtp_decode_impl
    assert impl is not fork_impl and impl._strix and impl()._strix
    gdn._register_mtp_decode_impl(mod)
    assert mod.fused_mtp_decode_impl is impl
    # A fork without the Triton port: left alone.
    other = SimpleNamespace(fused_mtp_decode_impl=fork_impl)
    gdn._register_mtp_decode_impl(other)
    assert other.fused_mtp_decode_impl is fork_impl


# ---- L7: Raon-1-mini sweep experts on by default ------------------------------------------


# The fork's Inkling 2 kernel modules that raon1_mini_kernels / inkling2_moe
# import their Triton device helpers from; on a host without a GPU they fail
# at import (vllm.platforms.rocm queries the device), so the CPU run puts
# stand-ins in their place for the duration of a test (nothing is compiled).
_INKLING_OPS = tuple(f"vllm.models.inkling2.amd.ops.{m}"
                     for m in ("activation", "moe", "linear", "mxfp8"))


class _Fake:
    """A stand-in kernel or helper: callable, no parameters (arg_names)."""

    arg_names = ()

    def __call__(self, *args, **kwargs):
        return None


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Fake()


@pytest.fixture
def raon(env):
    import importlib

    import strix_vllm

    stubbed = ("strix_vllm.models.inkling2.moe", "strix_vllm.models.raon1.kernels")
    try:
        from strix_vllm.models.raon1 import kernels as K
        stubbed = ()
    except Exception:  # noqa: BLE001  (no GPU: see _INKLING_OPS)
        for name in _INKLING_OPS:
            env.setitem(sys.modules, name, _Stub(name))
        for name in stubbed:
            sys.modules.pop(name, None)
        K = importlib.import_module("strix_vllm.models.raon1.kernels")
    env.setattr(K, "_OPT_IN", {})
    yield K
    # Forget the stand-in based modules: later tests import the real ones.
    for name in stubbed:
        sys.modules.pop(name, None)
        attr = name.rsplit(".", 1)[1]
        if attr in vars(strix_vllm):
            delattr(strix_vllm, attr)


def test_raon_sweep_default_on(raon, env):
    K = raon
    for name in ("raon1_moe_sweep", "raon1_shared_stream"):
        assert K.opt_in(name)
    assert not K.opt_in("raon1_verify_grouped")  # still opt-in
    for off in ("raon1_moe_sweep", "all"):
        env.setattr(K, "_OPT_IN", {})
        env.setenv("STRIX_DISABLE", off)
        assert not K.opt_in("raon1_moe_sweep")
    env.setattr(K, "_OPT_IN", {})
    env.setenv("STRIX_DISABLE", "raon1_shared_stream")
    assert not K.opt_in("raon1_shared_stream")
    assert K.opt_in("raon1_moe_sweep")


def _raon_layer():
    from strix_vllm.models.raon1 import moe_layout as layout

    experts = SimpleNamespace(topk=6, **{layout.ATTR: layout.KTILE})
    gate = SimpleNamespace(renormalize=True, e_score_correction_bias=torch.zeros(128),
                           weight=torch.zeros(128, 2560).bfloat16())
    return SimpleNamespace(experts=experts, gate=gate, shared_experts=None)


def test_raon_moe_forward_takes_the_sweep_first(raon, env):
    from strix_vllm.models.raon1 import mini as M

    seen = []
    sentinel = torch.ones(1)
    env.setattr(M, "_moe_sweep", lambda self, x, alpha: seen.append(x.shape) or sentinel)
    assert M.moe_forward(_raon_layer(), torch.zeros(1, 2560).bfloat16()) is sentinel
    assert seen == [(1, 2560)]


def test_raon_sweep_steps_aside_for_raon1_route(raon, env):
    """STRIX_DISABLE=raon1_route keeps the fork's routing at decode, so the
    sweep (which routes on HIP) does not take the batch."""
    from strix_vllm.models.raon1 import mini as M

    env.setenv("STRIX_DISABLE", "raon1_route")
    assert M._moe_sweep(_raon_layer(), torch.zeros(1, 2560).bfloat16(), 0.0) is None


def test_raon_sweep_declines_prefill_batches(raon, env):
    """Past 64 tokens the sweep returns None before it reads the layer's
    tensors (it is asked first for every batch now)."""
    from strix_vllm.models.raon1 import mini as M

    layer = _raon_layer()
    del layer.gate.e_score_correction_bias
    assert M._moe_sweep(layer, torch.zeros(65, 2560).bfloat16(), 0.0) is None


def test_raon_sweep_candidate_turns_the_default_off(raon, env):
    """bench/model/hot_candidates/raon_moe_sweep.py: sweep=0 is the arm that
    turns raon1_moe_sweep off; sweep=1 alone is the baseline and refused."""
    import importlib.util

    root = Path(__file__).resolve().parents[1] / "bench" / "model"
    env.syspath_prepend(str(root))
    env.syspath_prepend(str(root / "hot_candidates"))
    pytest.importorskip("hot_swap_ext")
    spec = importlib.util.spec_from_file_location("raon_moe_sweep_cand",
                                                  root / "hot_candidates" / "raon_moe_sweep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    K = raon
    env.setattr(K, "_has_op", lambda name: True)
    with pytest.raises(ValueError, match="baseline"):
        mod.patch()
    undo = mod.patch(sweep=0)
    try:
        assert not K.opt_in("raon1_moe_sweep")
        assert K.opt_in("raon1_route_hip")
    finally:
        undo()
    assert K.opt_in("raon1_moe_sweep")
    undo = mod.patch(shared_stream=1)
    try:
        assert K.opt_in("raon1_moe_sweep") and K.opt_in("raon1_shared_stream")
    finally:
        undo()


# ---- L5: Inkling 2 loop blend path log ----------------------------------------------------


def _choose_ok():
    return hasattr(OPS, "inkling2_loop_choose")


@pytest.mark.skipif(not _choose_ok(), reason="no inkling2_loop_choose")
def test_inkling_loop_path_ranges(env):
    from strix_vllm.models.inkling2 import loop as L

    for v in ("STRIX_INKLING2_LOOP_SPLIT_MIN_TOKENS", "STRIX_INKLING2_LOOP_SPLIT_MAX_TOKENS",
              "STRIX_INKLING2_LOOP_HIP_MIN_TOKENS", "STRIX_INKLING2_LOOP_HIP_MAX_TOKENS",
              "STRIX_INKLING2_LOOP_BIG_MIN_TOKENS", "STRIX_INKLING2_LOOP_BIG_MAX_TOKENS"):
        env.delenv(v, raising=False)
    env.delenv("STRIX_ENABLE", raising=False)
    env.delenv("STRIX_DISABLE", raising=False)
    assert L.path_ranges() == [
        ("inkling_loop_split", 1, 4), ("inkling_loop_blend", 5, 64),
        ("unfused", 65, 192), ("inkling_loop_big", 193, 1024),
    ]
    env.setattr(L, "_PATHS_LOGGED", [])
    line = L.log_paths()
    assert line == (
        "libstrix: Inkling2 loop blend: 1-4 tokens -> strix inkling_loop_split (HIP), "
        "5-64 tokens -> strix inkling_loop_blend (HIP), 65-192 tokens -> HIP unfused, "
        "193+ tokens -> strix inkling_loop_big (HIP)"
    )
    assert L._PATHS_LOGGED
    env.setenv("STRIX_DISABLE", "inkling2_loop_big")
    assert L.path_ranges() == [
        ("inkling_loop_split", 1, 4), ("inkling_loop_blend", 5, 64),
        ("unfused", 65, 1024),
    ]
    env.setenv("STRIX_DISABLE", "inkling2_loop_hip")
    assert L.path_ranges() == [("unfused", 1, 1024)]
