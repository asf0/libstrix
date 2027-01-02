# SPDX-License-Identifier: GPL-3.0-only
"""ARCH_GATED swaps apply only to the model family they were measured on."""

import pytest

import strix_vllm

QFN = ["Qwen4ExpForConditionalGeneration"]
OTHERS = [
    ["Qwen3_5ForConditionalGeneration"],  # Qwen3.8-27B
    ["Gemma4ForConditionalGeneration"],
    [],  # no vLLM config (e.g. a kernel benchmark)
]


@pytest.fixture
def arch(monkeypatch):
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.delenv("STRIX_ENABLE", raising=False)

    def set_arch(archs):
        monkeypatch.setattr(strix_vllm, "_model_architectures", lambda: list(archs))

    return set_arch


@pytest.mark.parametrize("op", sorted(strix_vllm.ARCH_GATED))
def test_on_for_qfn(arch, op):
    # QFN, or the first architecture of a swap measured elsewhere only
    # (dense_w8_verify: Raon-1-mini). Opt-in-only gates (empty tuple, e.g.
    # hybrid_adaptive) stay off by default even on QFN.
    gated = strix_vllm.ARCH_GATED[op]
    if not gated:
        arch(QFN)
        assert not strix_vllm.model_gate(op)
        return
    arch(QFN if QFN[0] in gated else [gated[0]])
    assert strix_vllm.model_gate(op)


def test_dense_w8_verify_on_for_inkling2_loop(arch):
    arch(["Inkling2LoopForConditionalGeneration"])
    assert strix_vllm.model_gate("dense_w8_verify")


@pytest.mark.parametrize("op", sorted(strix_vllm.ARCH_GATED))
@pytest.mark.parametrize("archs", OTHERS)
def test_off_elsewhere(arch, op, archs):
    arch(archs)
    want = bool(archs) and archs[0] in strix_vllm.ARCH_GATED[op]
    assert strix_vllm.model_gate(op) is want


@pytest.mark.parametrize("op", sorted(strix_vllm.ARCH_GATED))
def test_enable_overrides_arch(arch, monkeypatch, op):
    arch(OTHERS[0])
    monkeypatch.setenv("STRIX_ENABLE", f"something_else, {op}")
    assert strix_vllm.model_gate(op)


@pytest.mark.parametrize("op", sorted(strix_vllm.ARCH_GATED))
@pytest.mark.parametrize("value", ["all", "{op}"])
def test_disable_wins(arch, monkeypatch, op, value):
    arch(QFN)
    monkeypatch.setenv("STRIX_ENABLE", op)
    monkeypatch.setenv("STRIX_DISABLE", value.format(op=op))
    assert not strix_vllm.model_gate(op)
