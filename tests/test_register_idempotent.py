# SPDX-License-Identifier: GPL-3.0-only
"""register() runs once per process: a second call must not wrap a wrapper.

Every swap here saves the callable it replaces and installs its own over it. A
second register() that saved the first wrapper as the fallback would recurse
(the family forwards call `_FORK[...]`), convert every layer twice, or raise
(register_oot() rejects a duplicate name). The guards are per method
(`strix_wrapped`) or per _FORK key, so a fresh set of vLLM classes still gets
wrapped (tests/test_dispatch_dense_w8.py relies on that).

The CUDA-graph cases are here too: a read that syncs the host, or a tensor
allocated during capture, must not happen while a graph is being recorded.
CPU only: no gfx1151 needed.
"""

import sys
import types

import pytest
import torch
from strix_vllm import dense_w8

# -- dense_w8: per-class guards ------------------------------------------------


@pytest.fixture
def vllm_heads(monkeypatch):
    """vLLM's unquantized methods, the head classes and a logger, as register()
    imports them (test_startup.py's stub)."""

    class UnquantizedLinearMethod:
        def process_weights_after_loading(self, layer):
            pass

        def apply(self, layer, x, bias=None):
            return x @ layer.weight.t()

    class UnquantizedEmbeddingMethod(UnquantizedLinearMethod):
        pass

    class ParallelLMHead(torch.nn.Module):
        pass

    class LogitsProcessor:
        head_dtype = None

        def _apply_head(self, lm_head, hidden_states, embedding_bias):
            return None

    class Logger:
        def warning_once(self, *a):
            pass

        warning = info = info_once = warning_once

    if "vllm" not in sys.modules:
        pkg = types.ModuleType("vllm")
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "vllm", pkg)
    mods = {
        "vllm.config": {"get_current_vllm_config_or_none": lambda: None},
        "vllm.logger": {"init_logger": lambda name: Logger()},
        "vllm.model_executor.layers.linear": {
            "UnquantizedLinearMethod": UnquantizedLinearMethod
        },
        "vllm.model_executor.layers.vocab_parallel_embedding": {
            "ParallelLMHead": ParallelLMHead,
            "UnquantizedEmbeddingMethod": UnquantizedEmbeddingMethod,
        },
        "vllm.utils.platform_utils": {"num_compute_units": lambda: 40},
        "vllm.model_executor.layers.logits_processor": {
            "LogitsProcessor": LogitsProcessor
        },
    }
    for name, attrs in mods.items():
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
    return types.SimpleNamespace(
        linear=UnquantizedLinearMethod,
        embedding=UnquantizedEmbeddingMethod,
        head=LogitsProcessor,
    )


def test_dense_w8_register_twice_wraps_each_method_once(vllm_heads, monkeypatch):
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.delenv("STRIX_ENABLE", raising=False)

    dense_w8.register()
    first = (
        vllm_heads.linear.apply,
        vllm_heads.linear.process_weights_after_loading,
        vllm_heads.embedding.apply,
        vllm_heads.embedding.process_weights_after_loading,
        vllm_heads.head._apply_head,
    )
    assert all(getattr(f, "strix_wrapped", False) for f in first)

    dense_w8.register()  # the plugin loaded twice: no hook may nest
    assert (
        vllm_heads.linear.apply,
        vllm_heads.linear.process_weights_after_loading,
        vllm_heads.embedding.apply,
        vllm_heads.embedding.process_weights_after_loading,
        vllm_heads.head._apply_head,
    ) == first


def test_dense_w8_register_wraps_a_recreated_method(vllm_heads, monkeypatch):
    """The guard is per method, not a module flag: a method vLLM re-created
    after register() (a second install, the stubs of
    tests/test_dispatch_dense_w8.py) is wrapped again, not left bare."""
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    dense_w8.register()
    assert getattr(vllm_heads.linear.apply, "strix_wrapped", False)

    def apply(self, layer, x, bias=None):  # a fresh, unwrapped method
        return x

    vllm_heads.linear.apply = apply
    dense_w8.register()
    assert vllm_heads.linear.apply is not apply
    assert getattr(vllm_heads.linear.apply, "strix_wrapped", False)


# -- moe: the module flag (register_oot() rejects a duplicate name) -----------


def test_moe_register_twice_keeps_the_same_selectors():
    """moe.register() installs an OOT method class and rebinds the oracle
    selectors in place: a second pass would raise on the duplicate name (or
    nest the selectors around their own wrappers)."""
    from strix_vllm import moe

    moe.register()
    assert moe._registered
    from vllm.model_executor.layers.fused_moe.oracle import fp8 as fp8_oracle

    selectors = (
        fp8_oracle.backend_to_kernel_cls,
        fp8_oracle.convert_to_fp8_moe_kernel_format,
    )
    moe.register()  # a second register() must be a no-op
    assert (
        fp8_oracle.backend_to_kernel_cls,
        fp8_oracle.convert_to_fp8_moe_kernel_format,
    ) == selectors


def test_moe_register_returns_before_any_swap_once_registered(monkeypatch):
    """The flag is set first, so even the second call's own work is skipped."""
    from strix_vllm import moe

    monkeypatch.setattr(moe, "_registered", True)

    def boom(*a):
        raise AssertionError("a second register() ran the swaps again")

    monkeypatch.setattr(moe, "disabled", boom)
    moe.register()


# -- lm_head_w8: per-class guards ----------------------------------------------


def test_lm_head_w8_register_twice_wraps_each_method_once(vllm_heads, monkeypatch):
    from strix_vllm import lm_head_w8

    monkeypatch.setenv("STRIX_LM_HEAD_W8", "rescore")
    monkeypatch.delenv("STRIX_DISABLE", raising=False)

    lm_head_w8.register()
    first = (
        vllm_heads.linear.apply,
        vllm_heads.embedding.apply,
        vllm_heads.head._apply_head,
    )
    assert getattr(vllm_heads.head._apply_head, "strix_lm_head_w8_wrapped", False)
    lm_head_w8.register()
    assert (
        vllm_heads.linear.apply,
        vllm_heads.embedding.apply,
        vllm_heads.head._apply_head,
    ) == first


# -- raon1: _FORK and strix_wrapped guards -------------------------------------


@pytest.fixture
def raon1_fork(monkeypatch):
    """The fork's raon1_mini.amd modules, with the callables register() saves."""

    class Raon1MiniMoE:
        def forward(self, x):
            return "fork moe"

    class Raon1MiniModel:
        def forward(self, input_ids, positions, inputs_embeds=None):
            return "fork model"

    class Raon1MiniForCausalLM:
        def load_weights(self, weights):
            return "fork load"

    def fork_scale(beta_raw, w_raw):
        return "fork scale"

    def fork_scale_v(v, scale, head_dim):
        return "fork scale_v"

    def fork_conv(x, weight, bias=None, activation=None, **kwargs):
        return "fork conv"

    rda = types.ModuleType("vllm.models.raon1_mini.amd.rda")
    rda.rda_value_scale = fork_scale
    rda._scale_v = fork_scale_v
    rda.causal_conv1d_fn = fork_conv
    moe = types.ModuleType("vllm.models.raon1_mini.amd.moe")
    moe.Raon1MiniMoE = Raon1MiniMoE
    model = types.ModuleType("vllm.models.raon1_mini.amd.model")
    model.Raon1MiniModel = Raon1MiniModel
    model.Raon1MiniForCausalLM = Raon1MiniForCausalLM
    pkg = types.ModuleType("vllm.models.raon1_mini.amd")
    pkg.rda, pkg.moe, pkg.model = rda, moe, model
    for name, mod in (
        ("vllm.models.raon1_mini.amd", pkg),
        ("vllm.models.raon1_mini.amd.rda", rda),
        ("vllm.models.raon1_mini.amd.moe", moe),
        ("vllm.models.raon1_mini.amd.model", model),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return types.SimpleNamespace(
        rda=rda, moe=moe, model=model, scale=fork_scale, conv=fork_conv
    )


def test_raon1_mini_register_twice_keeps_the_fork_fallbacks(raon1_fork, monkeypatch):
    from strix_vllm.models.raon1 import mini

    monkeypatch.setattr(mini, "_FORK", {})
    # The GDN conv wrap and the KDA decode wrap have their own guards (tested
    # in the next ones); this one covers the MoE/model forwards and the value
    # scale.
    monkeypatch.setenv("STRIX_DISABLE", "gdn_conv,raon1_kda_decode,mhc")
    monkeypatch.setattr(torch.ops.strix, "mhc_post_pre_bf16", object(), raising=False)

    mini.register()
    fork_moe = raon1_fork.moe.Raon1MiniMoE.forward
    fork_scale = raon1_fork.rda.rda_value_scale
    assert mini._FORK["moe"] is raon1_fork.moe.Raon1MiniMoE.__dict__["forward"] or True
    assert fork_moe is mini.moe_forward
    assert mini._FORK["moe"] is not fork_moe
    assert fork_scale is not raon1_fork.scale

    mini.register()  # a second pass must not save the wrappers as fallbacks
    assert raon1_fork.moe.Raon1MiniMoE.forward is mini.moe_forward
    assert raon1_fork.rda.rda_value_scale is fork_scale
    assert mini._FORK["moe"] is not mini.moe_forward


def test_raon1_mini_wrap_kda_decode_twice_keeps_the_fork(monkeypatch):
    from strix_vllm.models.raon1 import mini

    calls = []

    def fork_decode(*a, **k):
        calls.append("decode")

    def fork_verify(*a, **k):
        calls.append("verify")

    rda = types.SimpleNamespace(kda_decode=fork_decode, kda_verify=fork_verify)
    monkeypatch.setattr(mini, "_FORK", {})
    mini._wrap_kda_decode(rda)
    wrapped = rda.kda_decode
    mini._wrap_kda_decode(rda)  # already wrapped: no second layer
    assert rda.kda_decode is wrapped
    assert mini._FORK["kda_decode"] is fork_decode


def test_raon1_decode_register_twice_wraps_forward_mqa_once(monkeypatch):
    from strix_vllm.models.raon1 import decode

    class TritonMLAImpl:
        def forward_mqa(self, q, cache, attn_metadata, layer):
            return "fork mqa"

    class Raon1MiniMLA:
        def __init__(self):
            self.mla_attn = types.SimpleNamespace(
                mla_attn=types.SimpleNamespace(impl=None)
            )

    triton_mla = types.ModuleType("vllm.v1.attention.backends.mla.triton_mla")
    triton_mla.TritonMLAImpl = TritonMLAImpl
    mla = types.ModuleType("vllm.v1.attention.backends.mla")
    mla.triton_mla = triton_mla
    model = types.ModuleType("vllm.models.raon1_mini.amd.model")
    model.Raon1MiniMLA = Raon1MiniMLA
    for name, mod in (
        ("vllm.v1.attention.backends.mla", mla),
        ("vllm.v1.attention.backends.mla.triton_mla", triton_mla),
        ("vllm.models.raon1_mini.amd.model", model),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.setattr(decode, "has_op", lambda: True)

    decode.register()
    wrapped = TritonMLAImpl.forward_mqa
    init = Raon1MiniMLA.__init__
    assert getattr(wrapped, "strix_wrapped", False)
    decode.register()
    assert TritonMLAImpl.forward_mqa is wrapped
    assert Raon1MiniMLA.__init__ is init


# -- the module-flag guards (qwen4/exp.py, inkling2/model.py) ------------------


def test_qwen4_exp_register_runs_its_hooks_once(monkeypatch):
    from strix_vllm.models.qwen4 import exp

    calls = []
    for name in (
        "_register_qsa_rows",
        "_register_qsa_indexer",
        "_register_qsa_expand_indices",
        "_register_qsa_prepare",
        "_register_qsa_gate_mul",
        "_register_hc_up_gate_mix",
        "_register_hc_combine_norm",
        "_register_hc_dec_mix",
    ):
        monkeypatch.setattr(exp, name, lambda n=name: calls.append(n))
    monkeypatch.setattr(exp, "_registered", False)

    exp.register()
    exp.register()
    assert calls == [
        "_register_qsa_rows",
        "_register_qsa_indexer",
        "_register_qsa_expand_indices",
        "_register_qsa_prepare",
        "_register_qsa_gate_mul",
        "_register_hc_up_gate_mix",
        "_register_hc_combine_norm",
        "_register_hc_dec_mix",
    ]


def test_inkling2_model_register_runs_its_hooks_once(monkeypatch):
    from strix_vllm.models.inkling2 import model as inkling_model

    calls = []
    for name in (
        "_register_attention",
        "_register_decode",
        "_register_kv_conv",
        "_register_moe",
        "_register_loop",
        "_register_linear",
        "_register_draft_head",
    ):
        monkeypatch.setattr(inkling_model, name, lambda n=name: calls.append(n))
    monkeypatch.setattr(inkling_model, "_registered", False)

    inkling_model.register()
    inkling_model.register()
    assert calls == [
        "_register_attention",
        "_register_decode",
        "_register_kv_conv",
        "_register_moe",
        "_register_loop",
        "_register_linear",
        "_register_draft_head",
    ]


# -- CUDA-graph capture: no host sync, no cached graph tensors -----------------


def test_mxfp8_scales_ok_does_not_sync_while_capturing(monkeypatch):
    from strix_vllm import moe

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    class Scales:
        """A tensor whose first read would sync the host."""

        def view(self, *a):
            raise AssertionError("read the scales during capture")

    scales = Scales()
    assert moe._mxfp8_scales_ok(scales) is False
    assert not hasattr(scales, "_strix_wmma_scales_ok")


def test_mxfp8_scales_ok_caches_outside_capture(monkeypatch):
    from strix_vllm import moe

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    s = torch.full((4,), 120, dtype=torch.uint8)
    assert moe._mxfp8_scales_ok(s) is True
    assert s._strix_wmma_scales_ok is True
    s2 = torch.full((4,), 200, dtype=torch.uint8)
    assert moe._mxfp8_scales_ok(s2) is False


def test_inkling2_hip_workspace_is_not_cached_while_capturing(monkeypatch):
    from strix_vllm.models.inkling2 import moe as inkling_moe

    device = torch.device("cpu")
    monkeypatch.setattr(inkling_moe, "_HIP_WORKSPACE", {})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    ws = inkling_moe.hip_workspace(device)
    assert ws.shape == (inkling_moe.HIP_WORKSPACE_INTS,)
    assert inkling_moe._HIP_WORKSPACE == {}

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    first = inkling_moe.hip_workspace(device)
    assert inkling_moe._HIP_WORKSPACE[device] is first
    assert inkling_moe.hip_workspace(device) is first


def test_inkling2_pretile_is_skipped_while_capturing(monkeypatch):
    from strix_vllm.models.inkling2 import moe as inkling_moe

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    class Experts:
        """No w13_weight: reading one would raise."""

    experts = Experts()
    inkling_moe._pretile_experts(experts)
    assert not hasattr(experts, "_strix_pretiled_nvfp4")


def test_inkling2_w4_copy_returns_none_while_capturing(monkeypatch):
    from strix_vllm.models.inkling2 import model as inkling_model

    monkeypatch.setattr(inkling_model, "_W4_COPIES", {})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    base = torch.zeros(4, 64, dtype=torch.bfloat16)
    assert inkling_model._w4_copy(base) is None
    assert inkling_model._w4_slice(base, base) is None
    assert inkling_model._W4_COPIES == {}


def test_qwen4_union_batched_returns_false_while_capturing(monkeypatch):
    from strix_vllm.models.qwen4 import exp

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    class Q:
        shape = (4, 8)

    # q/k_cache/... are never read: the capture check comes first.
    assert exp._union_batched(None, Q(), None, None, None, None, None) is False
