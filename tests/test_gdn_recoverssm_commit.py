# SPDX-License-Identifier: GPL-3.0-only
"""The HIP ReplaySSM commit's gate and selection (strix_vllm.gdn_recoverssm_hip):
the registry row, which group layouts it refuses, the plugin switch, the int32
fallback and the argument order against the op's schema. CPU only; the
kernel's parity with the Triton chain is tests/test_gdn_recoverssm_commit_gpu.py."""

import re
import types
from pathlib import Path

import pytest
import torch

import strix
from strix_vllm import gdn_recoverssm_hip as hip

REPO = Path(__file__).resolve().parents[1]
D = 128
# (H, HV, conv_dim, layers per KV cache group): Qwen3.6-35B-A3B, Qwen3.8-27B.
GEOMETRY = {"35b": (16, 32, 8192, 10), "27b": (16, 48, 10240, 16)}


def group(h, hv, conv_dim, layers=2, blocks=3, spec=8, conv_len=10,
          state_dtype=torch.float32, offset=0):
    """A group in vLLM's per-layer layout (conv state stored (len, dim), viewed
    (dim, len) as the commit context does). `offset` shifts every state view by
    that many elements off its allocation."""
    states, conv, corr, keys, decays = [], [], [], [], []
    for _ in range(layers):
        n = blocks * hv * D * D
        buf = torch.zeros(n + offset, dtype=state_dtype)
        states.append(buf[offset:].view(blocks, hv, D, D))
        conv.append(torch.zeros(blocks, conv_len, conv_dim, dtype=torch.bfloat16).transpose(-1, -2))
        corr.append(torch.zeros(blocks, hv, spec, D))
        keys.append(torch.zeros(blocks, h, spec, D))
        decays.append(torch.zeros(blocks, hv, spec))
    return states, (tuple(corr), tuple(keys), tuple(decays)), conv


def ctx_of(states, records, conv, spec=8, conv_len=10):
    return types.SimpleNamespace(
        states=tuple(states), records=records, conv_states=tuple(conv),
        spec_query_len=spec, conv_history_len=conv_len - spec + 1,
    )


# -- the registry row -------------------------------------------------------------


def test_registry_row():
    ok = dict(head_k=128, head_v=128, state_dtype=torch.float32, spec_query_len=8,
              conv_history=3)
    assert strix.select("gdn_recoverssm_commit", **ok) is not None
    assert strix.select("gdn_recoverssm_commit", **{**ok, "state_dtype": torch.bfloat16}) is not None
    for bad in ({"spec_query_len": 9}, {"spec_query_len": 0}, {"head_k": 64},
                {"state_dtype": torch.float16}, {"conv_history": 9}):
        assert strix.select("gdn_recoverssm_commit", **{**ok, **bad}) is None, bad


# -- refusal -----------------------------------------------------------------------


@pytest.mark.parametrize("model", sorted(GEOMETRY))
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_takes_the_served_groups(model, state_dtype):
    h, hv, conv_dim, _ = GEOMETRY[model]
    states, records, conv = group(h, hv, conv_dim, state_dtype=state_dtype)
    assert hip.refusal(states, records, conv, 8, 3) is None


@pytest.mark.parametrize("spec", [2, 4, 8])
def test_takes_every_window_up_to_8(spec):
    states, records, conv = group(16, 32, 8192, spec=spec, conv_len=3 + spec - 1)
    assert hip.refusal(states, records, conv, spec, 3) is None


def test_refuses_long_windows():
    states, records, conv = group(16, 32, 8192, spec=9, conv_len=11)
    assert "window 9" in hip.refusal(states, records, conv, 9, 3)


def test_refuses_misaligned_state():
    states, records, conv = group(16, 32, 8192, offset=1)
    assert hip.refusal(states, records, conv, 8, 3) == "state layout or alignment"
    # bf16 rows load 8 bytes: an offset of 4 elements is aligned, 2 is not.
    states, records, conv = group(16, 32, 8192, state_dtype=torch.bfloat16, offset=4)
    assert hip.refusal(states, records, conv, 8, 3) is None
    states, records, conv = group(16, 32, 8192, state_dtype=torch.bfloat16, offset=2)
    assert hip.refusal(states, records, conv, 8, 3) == "state layout or alignment"


def test_refuses_misaligned_keys():
    states, (corr, keys, decays), conv = group(16, 32, 8192)
    buf = torch.zeros(keys[0].numel() + 1)
    shifted = (buf[1:].view(keys[0].shape),) + keys[1:]
    assert hip.refusal(states, (corr, shifted, decays), conv, 8, 3) == "key layout or alignment"


def test_refuses_other_records():
    states, (corr, keys, decays), conv = group(16, 32, 8192)
    half = tuple(c.half() for c in corr)
    assert hip.refusal(states, (half, keys, decays), conv, 8, 3) == "records not float32 rows"
    odd = tuple(torch.zeros(3, 12, 8, D) for _ in keys)  # 32 value heads over 12 key heads
    assert hip.refusal(states, (corr, odd, decays), conv, 8, 3) == "record shapes"


def test_refuses_conv_of_other_widths():
    states, records, conv = group(16, 32, 8192)
    conv8 = [torch.zeros(3, 8192, 10, dtype=torch.float64) for _ in conv]
    assert hip.refusal(states, records, conv8, 8, 3) == "conv state"


# -- the plugin switch and the per-context choice -----------------------------------


@pytest.fixture
def op(monkeypatch):
    """A recording stand-in for torch.ops.strix.gdn_recoverssm_commit."""
    calls = []
    monkeypatch.setattr(hip, "_op", lambda *a: calls.append(a))
    monkeypatch.setattr(hip, "_logged", set())
    monkeypatch.setattr(hip, "_NULL_BLOCK", 0)
    return calls


def test_off_without_the_plugin(monkeypatch):
    monkeypatch.setattr(hip, "_op", None)
    states, records, conv = group(16, 32, 8192)
    assert not hip.enabled()
    assert hip.select(ctx_of(states, records, conv)) is False


def test_register_honors_strix_disable(monkeypatch):
    monkeypatch.setattr(hip, "_op", None)
    monkeypatch.setenv("STRIX_DISABLE", "gdn_recoverssm_commit")
    hip.register()
    assert not hip.enabled()
    monkeypatch.setenv("STRIX_DISABLE", "all")
    hip.register()
    assert not hip.enabled()


def test_register_without_the_op(monkeypatch):
    """A _C.so without the op (the CPU build, an older library): Triton."""
    monkeypatch.setattr(hip, "_op", None)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    if hasattr(torch.ops.strix, "gdn_recoverssm_commit"):
        pytest.skip("this _C.so has the op")
    hip.register()
    assert not hip.enabled()


def test_select(op):
    states, records, conv = group(16, 48, 10240)
    assert hip.select(ctx_of(states, records, conv)) is True
    states, records, conv = group(16, 48, 10240, offset=1)
    assert hip.select(ctx_of(states, records, conv)) is False
    assert any("-> Triton (state layout or alignment)" in m for m in hip._logged)
    assert any(m.endswith("-> strix gdn_recoverssm_commit") for m in hip._logged)


# -- the call ----------------------------------------------------------------------


def _schema_args():
    src = (REPO / "csrc" / "torch_ops.cpp").read_text()
    m = re.search(r'"gdn_recoverssm_commit\((.*?)\) -> \(\)"\);', src, re.DOTALL)
    text = "".join(re.findall(r'"([^"]*)"', '"' + m.group(1) + '"'))
    return [a.split()[-1].split("=")[0] for a in text.split(",")]


def _commit_ctx(batch=4):
    states, records, conv = group(16, 32, 8192)
    i32 = lambda: torch.zeros(batch, dtype=torch.int32)  # noqa: E731
    ctx = ctx_of(states, records, conv)
    i64 = lambda n: torch.zeros(n, dtype=torch.int64)  # noqa: E731
    ctx.__dict__.update(
        commit_lens=i32(), final_state_indices=i32(), boundary_state_indices=i32(),
        boundary_recovery_lens=i32(), state_base_addrs=i64(2), state_block_strides=i64(2),
        record_base_addrs=(i64(2),) * 3, record_block_strides=(i64(2),) * 3,
        conv_state_base_addrs=i64(2), conv_state_block_strides=i64(2),
        conv_state_dim_strides=i64(2), conv_state_token_strides=i64(2),
    )
    return ctx


def test_commit_argument_order(op):
    ctx = _commit_ctx()
    acc = torch.tensor([1, 8, 3, 0], dtype=torch.int32)
    si = torch.zeros(4, 2, dtype=torch.int32)[:, 0]  # a column of the block table
    qsl = torch.arange(0, 40, 8, dtype=torch.int32)
    assert hip.commit(ctx, acc, si, qsl, None, None, None, None)
    (args,) = op
    names = _schema_args()
    assert len(args) == len(names) == 32
    got = dict(zip(names, args))
    assert got["num_accepted"] is acc and got["state_indices"] is si
    assert got["query_start_loc"] is qsl and got["request_indices"] is None
    assert got["block_table"] is None and got["num_computed"] is None
    assert got["state"] is ctx.states[0] and got["conv"] is ctx.conv_states[0]
    assert got["correction"] is ctx.records[0][0] and got["keys"] is ctx.records[1][0]
    assert got["decays"] is ctx.records[2][0]
    assert got["commit_lens"] is ctx.commit_lens
    assert got["boundary_lens"] is ctx.boundary_recovery_lens
    assert (got["conv_history"], got["spec_query_len"]) == (3, 8)
    assert (got["mamba_block_size"], got["null_block"], got["rows"]) == (1, 0, hip.ROWS)


def test_commit_align_arguments(op):
    ctx = _commit_ctx()
    acc = torch.ones(6, dtype=torch.int32)
    ri = torch.tensor([0, 2, 4, 5], dtype=torch.int32)
    bt = torch.zeros(6, 9, dtype=torch.int32)
    nc = torch.zeros(6, dtype=torch.int32)
    si, qsl = torch.zeros(4, dtype=torch.int32), torch.arange(0, 40, 8, dtype=torch.int32)
    assert hip.commit(ctx, acc, si, qsl, ri, bt, nc, 64)
    got = dict(zip(_schema_args(), op[0]))
    assert got["request_indices"] is ri and got["block_table"] is bt
    assert got["num_computed"] is nc and got["mamba_block_size"] == 64


@pytest.mark.parametrize("which", ["num_accepted", "state_indices", "num_computed"])
def test_commit_leaves_int64_indices_to_triton(op, which):
    ctx = _commit_ctx()
    t = {
        "num_accepted": torch.ones(4, dtype=torch.int32),
        "state_indices": torch.zeros(4, dtype=torch.int32),
        "num_computed": torch.zeros(4, dtype=torch.int32),
    }
    t[which] = t[which].long()
    qsl = torch.arange(0, 40, 8, dtype=torch.int32)
    bt = torch.zeros(4, 9, dtype=torch.int32)
    assert not hip.commit(ctx, t["num_accepted"], t["state_indices"], qsl, None, bt,
                          t["num_computed"], 64)
    assert op == []
