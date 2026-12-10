# SPDX-License-Identifier: GPL-3.0-only
"""Which int8 KV cache writes go to strix.kv_cache_write_i8 (strix_vllm/attn.py
kv_write_ok / kv_write_call_ok, StrixTritonAttentionImpl.do_kv_cache_update)
and which stay on the parent's Triton _reshape_cache_per_token_head. CPU only:
the op itself is replaced by a recorder."""

from types import SimpleNamespace

import pytest
import torch
from strix_vllm import attn

BF16, I8 = torch.bfloat16, torch.int8


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("STRIX_DISABLE", raising=False)


def _call(tokens=4, heads=2, d=256, dtype=BF16, cache=I8, slots=None, slot_dtype=torch.int64):
    key = torch.zeros(tokens, heads, d, dtype=dtype)
    value = torch.zeros(tokens, heads, d, dtype=dtype)
    kv_cache = torch.zeros(8, heads, 16, 2 * (d + 4), dtype=cache)
    if slots is None:
        slots = torch.arange(tokens, dtype=slot_dtype)
    return key, value, kv_cache, slots


@pytest.mark.parametrize("d", attn.KV_WRITE_HEADS)
def test_layer_gate_takes_built_heads(d):
    assert attn.kv_write_ok(True, True, d)


@pytest.mark.parametrize(
    "pth,writes,d",
    [(False, True, 256), (True, False, 256), (True, True, 96), (True, True, 192), (True, True, 80)],
)
def test_layer_gate_refuses(pth, writes, d):
    assert not attn.kv_write_ok(pth, writes, d)


@pytest.mark.parametrize("names", ["kv_write", "all", "attn_rows,kv_write"])
def test_disable(monkeypatch, names):
    monkeypatch.setenv("STRIX_DISABLE", names)
    assert not attn.kv_write_ok(True, True, 256)


def test_disable_other_names_keep_it(monkeypatch):
    monkeypatch.setenv("STRIX_DISABLE", "attn_rows,attn_decode")
    assert attn.kv_write_ok(True, True, 256)


@pytest.mark.parametrize("d", attn.KV_WRITE_HEADS)
@pytest.mark.parametrize("slot_dtype", [torch.int64, torch.int32])
def test_call_gate_takes(d, slot_dtype):
    assert attn.kv_write_call_ok(*_call(d=d, slot_dtype=slot_dtype))


def test_call_gate_takes_a_longer_slot_buffer():
    key, value, kv_cache, _ = _call(tokens=4)
    assert attn.kv_write_call_ok(key, value, kv_cache, torch.arange(16))
    assert attn.kv_write_call_ok(key, value, kv_cache, torch.full((4,), -1))


def test_call_gate_takes_fused_qkv_slices():
    qkv = torch.zeros(5, (8 + 2 * 2) * 256, dtype=BF16)
    key = qkv[:, 8 * 256:10 * 256].view(5, 2, 256)
    value = qkv[:, 10 * 256:].view(5, 2, 256)
    _, _, kv_cache, slots = _call(tokens=5)
    assert attn.kv_write_call_ok(key, value, kv_cache, slots)


def test_call_gate_refuses():
    key, value, kv_cache, slots = _call()
    assert not attn.kv_write_call_ok(key.half(), value.half(), kv_cache, slots)
    assert not attn.kv_write_call_ok(key, value.half(), kv_cache, slots)
    assert not attn.kv_write_call_ok(key, value, kv_cache.view(torch.uint8), slots)
    assert not attn.kv_write_call_ok(key, value, kv_cache, slots[:3])  # too short
    assert not attn.kv_write_call_ok(key, value, kv_cache, slots.float())
    assert not attn.kv_write_call_ok(key, value, kv_cache, torch.arange(8)[::2])
    assert not attn.kv_write_call_ok(key, value[:, :, :128], kv_cache, slots)
    assert not attn.kv_write_call_ok(key[:, :, ::2], value[:, :, ::2], kv_cache, slots)
    k96, v96, c96, s96 = _call(d=96)
    assert not attn.kv_write_call_ok(k96, v96, c96, s96)
    assert not attn.kv_write_call_ok(key.flatten(1), value.flatten(1), kv_cache, slots)


def _impl(monkeypatch, ok):
    """A StrixTritonAttentionImpl without __init__, its parent's update and the
    op replaced by recorders."""
    pytest.importorskip("vllm")
    calls = []
    _, impl_cls = attn._classes()
    parent = impl_cls.__mro__[1]
    monkeypatch.setattr(parent, "do_kv_cache_update",
                        lambda self, *a: calls.append(("triton", a)))
    monkeypatch.setattr(attn, "kv_write", lambda *a: calls.append(("strix", a)))
    impl = object.__new__(impl_cls)
    impl._kv_write_ok = ok
    views = (object(), object(), object(), object())
    impl._int8_kv_views = lambda kv_cache: views
    return impl, calls, views


def test_update_runs_strix(monkeypatch):
    impl, calls, views = _impl(monkeypatch, True)
    key, value, kv_cache, slots = _call()
    impl.do_kv_cache_update(SimpleNamespace(), key, value, kv_cache, slots)
    assert [c[0] for c in calls] == ["strix"]
    assert calls[0][1] == (key, value, *views, slots)


def test_update_keeps_triton_when_the_layer_is_off(monkeypatch):
    impl, calls, _ = _impl(monkeypatch, False)
    layer = SimpleNamespace()
    key, value, kv_cache, slots = _call()
    impl.do_kv_cache_update(layer, key, value, kv_cache, slots)
    assert [c[0] for c in calls] == ["triton"]
    assert calls[0][1] == (layer, key, value, kv_cache, slots)


def test_update_keeps_triton_for_a_call_it_refuses(monkeypatch):
    impl, calls, _ = _impl(monkeypatch, True)
    key, value, kv_cache, slots = _call()
    impl.do_kv_cache_update(SimpleNamespace(), key.half(), value.half(), kv_cache, slots)
    assert [c[0] for c in calls] == ["triton"]

