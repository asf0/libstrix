# SPDX-License-Identifier: GPL-3.0-only
"""bench/container/smoke.py's NPU check on canned startup logs: a served NPU
recipe whose runtime did not open must fail the smoke, not pass it with the
GPU path (D2 on the npu-port image passed with "npu prefill off")."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench" / "container"))
pytest.importorskip("yaml")
import smoke  # noqa: E402
from common import parse_target, recipe_env  # noqa: E402

PRE = "(EngineCore pid=94) INFO 12-06 17:35:40 [__init__.py:322] "
PATCH = PRE + "libstrix: npu prefill patch installed (STRIX_ENABLE=npu)\n"
ON = PRE + ("libstrix: npu prefill on: 46 layers resident, two banks of <= 8192 rows, "
            "from 4096 tokens, 2.77 GiB pinned\n")
OFF_DEVICE = PRE + "libstrix: npu prefill off: device id must be non-negative!-1\n"
OFF_CHAIN = PRE + "libstrix: npu prefill off after a failed NPU chain: strix-npu wait: timeout\n"
OFF_UTIL = PRE + ("libstrix: npu prefill off: --gpu-memory-utilization 0.85 leaves too little host "
                  "memory for its pinned memory (<= 0.82, or STRIX_ENABLE=npu to force it)\n")
OFF_FP8 = PRE + "libstrix: npu prefill off: no supported GDN projection weights\n"


def asked(target: str) -> bool:
    recipe, over = parse_target(target)
    return smoke.npu_asked({**recipe_env(recipe), **over})


def test_what_asks_for_the_npu():
    assert not asked("flashnext-gsq-df2.yaml")  # auto-NPU at GPU_UTIL=0.80
    assert asked("flashnext-gsq-df2.yaml:STRIX_ENABLE=npu")
    assert not asked("flashnext-gsq-df2.yaml:STRIX_ENABLE=")
    assert not asked("flashnext-gsq-df2.yaml:STRIX_DISABLE=npu")
    assert not asked("flashnext-gsq-df2.yaml:STRIX_DISABLE=all")
    assert asked("qwen3.8-27b-df2.yaml:GPU_UTIL=0.82,STRIX_NPU_DIAG=64")
    assert asked("qwen3.8-27b-df2.yaml:STRIX_NPU=1")
    assert not asked("qwen3.8-27b-df2.yaml")
    assert asked("raon-1-mini-df2.yaml:STRIX_ENABLE=npu")
    assert not asked("raon-1-mini-df2.yaml")


def test_recipe_env_resolves_defaults_over_common():
    env = recipe_env("glimmer-1.5-df2.yaml")
    assert env["STRIX_ENABLE"] == "dense_w8,dense_w8_verify"
    assert env["STRIX_NPU_DIAG"] == ""  # from common.yaml


@pytest.mark.parametrize("log, want", [
    (PATCH + ON, "on"),
    (PATCH + OFF_DEVICE, "FAIL"),  # the npu-port D2-fn-NEW log
    (PATCH, "FAIL"),  # no runtime line at all
    (PATCH + ON + OFF_CHAIN, "FAIL"),
    (PATCH + OFF_UTIL, "FAIL"),  # asked, yet off
    (PATCH + OFF_FP8, "FAIL"),  # asked, yet off
])
def test_asked(log, want):
    assert smoke.npu_state(log, True).startswith(want)


@pytest.mark.parametrize("log, want", [
    ("", "-"),
    (PATCH, "-"),  # a model the NPU does not serve
    (PATCH + ON, "on"),  # the 27B at GPU_UTIL <= 0.82
    (PATCH + OFF_UTIL, "off (GPU_UTIL)"),  # the 27B at its 0.85 default
    (PATCH + OFF_FP8, "off (checkpoint)"),  # an FP8 Qwen GDN model at GPU_UTIL <= 0.82
    (PATCH + PRE + "libstrix: npu prefill off (MuseGlimmer): no eligible BF16/fq4 layers\n", "off (checkpoint)"),
    (PATCH + PRE + "libstrix: npu prefill off (MuseGlimmer): no eligible BF16/fq4/overlay layers\n", "off (checkpoint)"),
    (PATCH + OFF_DEVICE, "FAIL"),  # tried on its own and broke
    (PATCH + ON + OFF_CHAIN, "FAIL"),
])
def test_not_asked(log, want):
    assert smoke.npu_state(log, False).startswith(want)


def test_a_failed_npu_fails_the_smoke():
    res = {"recipe": "x", "text": "ok", "npu": smoke.npu_state(PATCH + OFF_DEVICE, True)}
    assert any(str(v).startswith("FAIL") for v in res.values())


def test_long_prefill_prompt_contains_needle_and_length():
    p = smoke.long_prefill_prompt()
    assert smoke.LONG_PREFILL_NEEDLE in p
    assert len(p.splitlines()) >= 260


def test_check_long_prefill_paths():
    class _StubServer:
        def __init__(self, resp):
            self._resp = resp

        def chat(self, content, max_tokens=512, **_kw):
            assert smoke.LONG_PREFILL_NEEDLE in content
            assert max_tokens == 1024
            return self._resp

    ok = smoke.check_long_prefill(_StubServer({
        "choices": [{"message": {"content": smoke.LONG_PREFILL_NEEDLE}}],
        "usage": {"prompt_tokens": 5120},
    }))
    assert ok == "ok (5120 tok)"

    too_short = smoke.check_long_prefill(_StubServer({
        "choices": [{"message": {"content": smoke.LONG_PREFILL_NEEDLE}}],
        "usage": {"prompt_tokens": 1024},
    }))
    assert too_short.startswith("FAIL: prompt_tokens=1024")

    wrong_text = smoke.check_long_prefill(_StubServer({
        "choices": [{"message": {"content": "garbage"}}],
        "usage": {"prompt_tokens": 5120},
    }))
    assert wrong_text.startswith("FAIL:")

    err = smoke.check_long_prefill(_StubServer({
        "error": {"code": 500, "message": "TypeError: _clear_deepstack_input_embeds"},
    }))
    assert err.startswith("FAIL:")


def test_check_long_image_paths():
    class _StubServer:
        def __init__(self, resp):
            self._resp = resp

        def chat(self, content, max_tokens=512, **_kw):
            assert isinstance(content, list) and len(content) == 2
            assert content[0]["type"] == "image_url"
            assert smoke.LONG_PREFILL_NEEDLE in content[1]["text"]
            assert max_tokens == 1024
            return self._resp

    ok = smoke.check_long_image(_StubServer({
        "choices": [{"message": {"content": f"Red, {smoke.LONG_PREFILL_NEEDLE}"}}],
        "usage": {"prompt_tokens": 5600},
    }))
    assert ok == "ok (5600 tok)"

    missing_color = smoke.check_long_image(_StubServer({
        "choices": [{"message": {"content": smoke.LONG_PREFILL_NEEDLE}}],
        "usage": {"prompt_tokens": 5600},
    }))
    assert missing_color.startswith("FAIL:")

    missing_needle = smoke.check_long_image(_StubServer({
        "choices": [{"message": {"content": "red"}}],
        "usage": {"prompt_tokens": 5600},
    }))
    assert missing_needle.startswith("FAIL:")

    too_short = smoke.check_long_image(_StubServer({
        "choices": [{"message": {"content": f"red {smoke.LONG_PREFILL_NEEDLE}"}}],
        "usage": {"prompt_tokens": 512},
    }))
    assert too_short.startswith("FAIL: prompt_tokens=512")

    # Hyphen-whitespace normalization: optional spaces around '-' still match.
    for variant in ("Red, COBALT - 7429", "red: COBALT- 7429", "red COBALT -7429", "red COBALT\t-\n7429"):
        spaced_ok = smoke.check_long_image(_StubServer({
            "choices": [{"message": {"content": variant}}],
            "usage": {"prompt_tokens": 5600},
        }))
        assert spaced_ok == "ok (5600 tok)", (variant, spaced_ok)

    # Exact code still required: missing hyphen or wrong digits must fail.
    for bad in ("Red, COBALT 7429", "Red, COBALT-7428", "Red, COBALT7429"):
        bad_res = smoke.check_long_image(_StubServer({
            "choices": [{"message": {"content": bad}}],
            "usage": {"prompt_tokens": 5600},
        }))
        assert bad_res.startswith("FAIL:"), (bad, bad_res)


def test_fast_recipes_all_exist_and_cover_new_families():
    recipes_dir = Path(__file__).resolve().parent.parent / "docker" / "recipes"
    for name in smoke.FAST_RECIPES:
        assert (recipes_dir / name).is_file(), f"FAST_RECIPES entry missing: {name}"
    joined = " ".join(smoke.FAST_RECIPES)
    for family in (
        "nemochonk-95b-strix-w5",
        "glimmer-1.5-int4",
        "glimmer-1.5-strix-w5",
        "qwen3-embedding",
        "bolt-e4b",
        "cascade-3-30b",
        "qwen4-35b-strix-w4",
    ):
        assert family in joined, f"FAST_RECIPES missing family {family}"
