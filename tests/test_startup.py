# SPDX-License-Identifier: GPL-3.0-only
"""Startup plan fingerprint (strix_vllm/startup.py): every setting the KV cache
size depends on changes it; nothing that varies between starts of one recipe
does. CPU only."""

import copy
from types import SimpleNamespace

import pytest

from strix_vllm import startup


def config():
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            gpu_memory_utilization=0.85, cache_dtype="int8_per_token_head",
            mamba_cache_dtype="auto", enable_prefix_caching=True, num_gpu_blocks_override=None,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=8, max_num_batched_tokens=8192,
            max_num_encoder_input_tokens=16384, encoder_cache_size=16384,
        ),
        model_config=SimpleNamespace(
            max_model_len=262144,
            multimodal_config=SimpleNamespace(
                limit_per_prompt={}, mm_processor_kwargs=None,
                language_model_only=False, mm_encoder_attn_backend="TRITON_ATTN",
            ),
        ),
        speculative_config=SimpleNamespace(
            method="dflash", model="/models/Qwen3.8-27B-DFlash2",
            num_speculative_tokens=7, quantization="fp8_per_channel",
        ),
    )


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k in list(__import__("os").environ):
        if k.startswith(("VLLM_", "STRIX_")):
            monkeypatch.delenv(k)
    from strix_vllm import npu

    monkeypatch.setattr(npu, "unavailable", lambda: "no /dev/accel/accel0")
    monkeypatch.setattr(startup, "_cache_key", lambda: "plugin-a")


CHANGES = [
    ("cache_config", "gpu_memory_utilization", 0.80),
    ("cache_config", "cache_dtype", "fp8"),
    ("scheduler_config", "max_num_seqs", 4),
    ("scheduler_config", "max_num_batched_tokens", 16384),
    ("scheduler_config", "encoder_cache_size", 8192),
    ("model_config", "max_model_len", 131072),
    ("speculative_config", "num_speculative_tokens", 3),
    ("speculative_config", "model", "/models/other"),
]


@pytest.mark.parametrize("section,field,value", CHANGES)
def test_setting_changes_fingerprint(section, field, value):
    a = config()
    b = copy.deepcopy(a)
    setattr(getattr(b, section), field, value)
    assert startup.fingerprint_extra(a) != startup.fingerprint_extra(b)


def test_mm_limits_and_no_draft_change_fingerprint():
    a = config()
    b = copy.deepcopy(a)
    b.model_config.multimodal_config.limit_per_prompt = {"image": 0}
    c = copy.deepcopy(a)
    c.speculative_config = None
    fps = {startup.fingerprint_extra(x) for x in (a, b, c)}
    assert len(fps) == 3


def test_env_plugin_and_npu_change_fingerprint(monkeypatch):
    base = startup.fingerprint_extra(config())
    monkeypatch.setenv("STRIX_ENABLE", "npu")
    assert startup.fingerprint_extra(config()) != base
    monkeypatch.delenv("STRIX_ENABLE")
    monkeypatch.setenv("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "0")
    assert startup.fingerprint_extra(config()) != base
    monkeypatch.delenv("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS")
    monkeypatch.setattr(startup, "_cache_key", lambda: "plugin-b")
    assert startup.fingerprint_extra(config()) != base
    monkeypatch.setattr(startup, "_cache_key", lambda: "plugin-a")
    from strix_vllm import npu

    monkeypatch.setattr(npu, "unavailable", lambda: None)
    assert startup.fingerprint_extra(config()) != base


def test_ports_and_paths_do_not_change_fingerprint(monkeypatch):
    base = startup.fingerprint_extra(config())
    monkeypatch.setenv("VLLM_PORT", "12345")
    monkeypatch.setenv("VLLM_CACHE_ROOT", "/elsewhere")
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "1")
    assert startup.fingerprint_extra(config()) == base
    assert startup.fingerprint_extra(config()) == base  # deterministic
