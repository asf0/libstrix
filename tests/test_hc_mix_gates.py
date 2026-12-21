# SPDX-License-Identifier: GPL-3.0-only
"""The gates that send a hyper-connection combine_and_mix to strix
(strix_vllm/models/qwen4/exp.py), on CPU: which GatedResidual modules hc_dec_mix
takes (Qwen4-35B-A3B's low rank 256 and Flash-Next's 320, layer sites and the
final mixer), which calls hc_prefill_mix_bf16 takes, which dense_w8 copies
hc_dec_mix reads, and the module hook's handling of a final mixer (no
injection out) and of a missing pending combine."""

import types

import pytest
import torch

linear = pytest.importorskip("vllm.model_executor.layers.linear")
from strix_vllm.models.qwen4 import exp as qwen4_exp  # noqa: E402

HC = 4


def _linear(cls, rows, cols):
    lin = object.__new__(cls)
    torch.nn.Module.__init__(lin)
    lin.weight = torch.nn.Parameter(torch.zeros(rows, cols, dtype=torch.bfloat16), False)
    lin.bias = None
    lin.quant_method = linear.UnquantizedLinearMethod()
    return lin


def _module(c, low, use_combine=True, per_branch=True, pad=None):
    mod = types.SimpleNamespace(
        use_combine=use_combine,
        hc_count=HC,
        hc_lowrank=low,
        hidden_size=c,
        config=types.SimpleNamespace(hc_per_branch_norm=per_branch, rms_norm_eps=1e-6),
        hc_norm=types.SimpleNamespace(weight=torch.zeros(HC * c, dtype=torch.bfloat16)),
    )
    if use_combine:
        rows = low + HC + ((-(low + HC)) % 16 if pad is None else pad)
        mod.input_mix_weight_down_block_inject = _linear(
            linear.MergedColumnParallelLinear, rows, HC * c
        )
    else:
        mod.input_mix_weight_down = _linear(linear.ReplicatedLinear, low, HC * c)
    mod.input_mix_weight_up = _linear(linear.ReplicatedLinear, HC * c, low)
    return mod


# (C, L): Qwen4-35B-A3B, Qwen3.8-Flash-Next.
MODELS = [(2048, 256), (2560, 320)]


@pytest.mark.parametrize("c,low", MODELS)
@pytest.mark.parametrize("use_combine", [True, False])
def test_dec_module_ok_takes_both_models(c, low, use_combine):
    assert qwen4_exp._hc_dec_module_ok(_module(c, low, use_combine))


def test_dec_module_ok_refuses():
    assert not qwen4_exp._hc_dec_module_ok(_module(2048, 256, per_branch=False))
    assert not qwen4_exp._hc_dec_module_ok(_module(2048, 200))  # low % 16
    assert not qwen4_exp._hc_dec_module_ok(_module(2048, 640))  # low > 512
    assert not qwen4_exp._hc_dec_module_ok(_module(2304, 256))  # C % 512
    assert not qwen4_exp._hc_dec_module_ok(_module(2048, 256, pad=2))  # rows % 16
    # A layer site whose down lost its injection rows, a final mixer with them.
    mod = _module(2048, 256)
    mod.input_mix_weight_down_block_inject.weight = torch.nn.Parameter(
        torch.zeros(256, HC * 2048, dtype=torch.bfloat16), False
    )
    assert not qwen4_exp._hc_dec_module_ok(mod)
    mod = _module(2048, 256, use_combine=False)
    mod.input_mix_weight_down.weight = torch.nn.Parameter(
        torch.zeros(272, HC * 2048, dtype=torch.bfloat16), False
    )
    assert not qwen4_exp._hc_dec_module_ok(mod)
    # A quantized down linear keeps vLLM's method.
    mod = _module(2560, 320)
    mod.input_mix_weight_down_block_inject.quant_method = object()
    assert not qwen4_exp._hc_dec_module_ok(mod)


def _pf_args(n, c, low, nd):
    d = HC * c
    bf = dict(dtype=torch.bfloat16)
    prev = torch.zeros(n, max(nd, low + 16), **bf)
    return dict(
        residual=torch.zeros(n, d, **bf),
        block_output=torch.zeros(n, c, **bf),
        injection=prev[:, low : low + HC],
        norm_w=torch.zeros(d, **bf),
        w_down=torch.zeros(nd, d, **bf),
        w_up=torch.zeros(d, low, **bf),
        hc=HC,
        low=low,
    )


@pytest.mark.parametrize("c,low,nd", [(2048, 256, 272), (2048, 256, 256), (2560, 320, 336), (2560, 320, 320)])
def test_pf_ok_shapes(monkeypatch, c, low, nd):
    monkeypatch.setattr(qwen4_exp, "_HC_PF_OP", object())
    # By default only the measured site (low rank 256 with injection rows).
    monkeypatch.setattr(qwen4_exp, "_HC_PF_ALL", False)
    assert qwen4_exp._hc_pf_ok(**_pf_args(512, c, low, nd)) == (low == 256 and nd > low)
    monkeypatch.setattr(qwen4_exp, "_HC_PF_ALL", True)
    monkeypatch.setattr(qwen4_exp, "_HC_PF_MIN_ROWS", 512)
    assert qwen4_exp._hc_pf_ok(**_pf_args(512, c, low, nd))
    assert not qwen4_exp._hc_pf_ok(**_pf_args(511, c, low, nd))
    monkeypatch.setattr(qwen4_exp, "_HC_PF_MIN_ROWS", 64)
    assert qwen4_exp._hc_pf_ok(**_pf_args(64, c, low, nd))


def test_pf_ok_refuses(monkeypatch):
    monkeypatch.setattr(qwen4_exp, "_HC_PF_OP", object())
    monkeypatch.setattr(qwen4_exp, "_HC_PF_ALL", True)
    assert not qwen4_exp._hc_pf_ok(**_pf_args(512, 2048, 128, 144))  # low 128
    assert not qwen4_exp._hc_pf_ok(**_pf_args(512, 2048, 256, 258))  # rows L + 2
    assert not qwen4_exp._hc_pf_ok(**_pf_args(512, 2176, 256, 272))  # C % 256
    monkeypatch.setattr(qwen4_exp, "_HC_PF_OP", None)  # STRIX_DISABLE=hc_prefill_mix
    assert not qwen4_exp._hc_pf_ok(**_pf_args(512, 2048, 256, 272))


def test_pf_all_env(monkeypatch):
    import importlib

    try:
        monkeypatch.setenv("STRIX_ENABLE", "hc_prefill_mix_all")
        assert importlib.reload(qwen4_exp)._HC_PF_ALL
        monkeypatch.setenv("STRIX_ENABLE", "")
        assert not importlib.reload(qwen4_exp)._HC_PF_ALL
    finally:
        monkeypatch.delenv("STRIX_ENABLE")
        importlib.reload(qwen4_exp)


def test_pf_min_rows_env(monkeypatch):
    import importlib

    try:
        monkeypatch.setenv("STRIX_HC_PF_MIN_ROWS", "128")
        assert importlib.reload(qwen4_exp)._HC_PF_MIN_ROWS == 128
        monkeypatch.setenv("STRIX_HC_PF_MIN_ROWS", "")
        assert importlib.reload(qwen4_exp)._HC_PF_MIN_ROWS == qwen4_exp._HC_MIN_ROWS
    finally:
        monkeypatch.delenv("STRIX_HC_PF_MIN_ROWS")
        importlib.reload(qwen4_exp)


@pytest.mark.parametrize("wu_group", [128, 0])
def test_dec_weights_takes_per_channel_up(monkeypatch, wu_group):
    from strix_vllm import dense_w8

    res = torch.zeros(4, HC * 2560, dtype=torch.bfloat16)
    wd, wu = torch.zeros(336, 1), torch.zeros(10240, 1)
    copies = {wd.data_ptr(): ("wd_q", "wd_s", 128, 40), wu.data_ptr(): ("wu_q", "wu_s", wu_group, 40)}
    monkeypatch.setattr(dense_w8, "lookup", lambda w: copies.get(w.data_ptr()))
    got = qwen4_exp._hc_dec_weights(res, wd, wu, HC, 320)
    assert got is not None and got[1][2] == wu_group
    # A per-channel down copy (K % 128 != 0) is not hc_dec_mix's layout.
    copies[wd.data_ptr()] = ("wd_q", "wd_s", 0, 40)
    assert qwen4_exp._hc_dec_weights(res, wd, wu, HC, 320) is None
    # 9 rows are past the decode kernel.
    copies[wd.data_ptr()] = ("wd_q", "wd_s", 128, 40)
    assert qwen4_exp._hc_dec_weights(torch.zeros(9, HC * 2560, dtype=torch.bfloat16), wd, wu, HC, 320) is None


def _hooked(monkeypatch):
    """GatedResidual.combine_and_mix as _register_hc_dec_mix rebinds it, with
    the op and the original method replaced by recorders."""
    calls = []
    hcm = types.SimpleNamespace()

    class Gated:
        def combine_and_mix(self, hidden, block, inj):
            calls.append(("orig", self))
            return "orig"

    hcm.GatedResidual = Gated

    def op(residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low):
        calls.append(("op", w_down.shape[0]))
        return "out", "y", "inj"

    import sys

    # A stand-in package: the real one builds vLLM modules (needs a device).
    amd = types.ModuleType("vllm.models.qwen4_exp.amd")
    amd.hyperconnection = hcm
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp.amd", amd)
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp.amd.hyperconnection", hcm)
    monkeypatch.setattr(qwen4_exp, "disabled", lambda name: False)
    ops = types.SimpleNamespace(
        strix=types.SimpleNamespace(hc_dec_mix=object()),
        vllm=types.SimpleNamespace(
            strix_hc_combine_norm=object(), strix_hc_combine_and_mix=op
        ),
    )
    monkeypatch.setattr(qwen4_exp.torch, "ops", ops)
    qwen4_exp._register_hc_dec_mix()
    return Gated, calls


def test_hook_final_mixer_returns_no_injection(monkeypatch):
    Gated, calls = _hooked(monkeypatch)
    x = torch.zeros(1)
    for c, low in MODELS:
        site, mixer = Gated(), Gated()
        site.__dict__.update(vars(_module(c, low)))
        mixer.__dict__.update(vars(_module(c, low, use_combine=False)))
        assert site.combine_and_mix(x, x, x) == ("out", "y", "inj")
        assert mixer.combine_and_mix(x, x, x) == ("out", "y", None)
        rows = low + HC + (-(low + HC)) % 16
        assert calls[-2:] == [("op", rows), ("op", low)]


def test_hook_without_pending_combine_keeps_vllm(monkeypatch):
    # The last layer of a DFlash 2 aux list materializes its combine, so the
    # final mixer may get no block output and no injection.
    Gated, calls = _hooked(monkeypatch)
    mixer = Gated()
    mixer.__dict__.update(vars(_module(2560, 320, use_combine=False)))
    x = torch.zeros(1)
    assert mixer.combine_and_mix(x, None, None) == "orig"
    assert calls == [("orig", mixer)]
