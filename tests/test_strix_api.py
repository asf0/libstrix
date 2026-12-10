# SPDX-License-Identifier: GPL-3.0-only
"""The strix.* wrappers that became C++ ops (csrc/dispatch/strix_api.cpp)
against the frozen Python wrappers (tests/legacy/strix_init.py).

CPU, no GPU: the kernels they call are replaced at the dispatcher by a
recorder (torch.library IMPL on the CPU key; the ops call their kernels
through OpHandle, so the override is what they see). Each case runs the legacy
wrapper and the new op on the same inputs and compares what reaches the
kernels: the kernel, its arguments by schema name (defaults filled in), and
for every tensor its shape, strides, dtype, storage offset, whether it is an
input or a fresh allocation, and its bytes (uninitialized memory is filled
with a fixed pattern by torch.utils.deterministic, so allocations compare too).
Plus the return value, the schemas against the legacy signatures, and the
constants. The `gpu` tests at the end run the real kernels and compare the
outputs bit for bit (they need a gfx1151).
"""

import inspect
import sys
from pathlib import Path

import pytest
import torch

import legacy
import strix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "model" / "hot_candidates"))
from _override import Override  # noqa: E402

LEG = legacy.load("strix")
OPS = torch.ops.strix
SCHEMAS = legacy.op_schemas()

# the kernels these wrappers call
KERNELS = [
    "gdn_chunk_fwd_k128_v128_c64_bf16",
    "attn_prefill_bf16",
    "attn_prefill32_bf16",
    "attn_decode_bf16",
    "gdn_causal_conv1d_w4_bf16",
    "short_conv_bf16",
    "gdn_post_conv_bf16",
    "mla_prefill_bf16",
    "kda_chunk_fwd_k128_v128_c64_bf16",
    "gdn_gated_rmsnorm_h128_bf16",
    "npu_chain_pack_a",
    "npu_chain_pack_a_ptr",
    "npu_chain_epilogue",
    "npu_chain_epilogue_ptr",
]

needs_gpu = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")


@pytest.fixture(autouse=True)
def deterministic_empty():
    """torch.empty (Python and C++) returns a fixed pattern instead of garbage."""
    was = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(was)


# ---------------------------------------------------------------- recording


def flat(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            yield from flat(x)
    elif isinstance(obj, dict):
        for x in obj.values():
            yield from flat(x)


def raw(t: torch.Tensor) -> bytes:
    return t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


class Describe:
    """Tensors as comparable plain data, relative to the case's inputs."""

    def __init__(self, inputs):
        self.inputs = {}
        for i, t in enumerate(flat(inputs)):
            if t.numel():
                self.inputs.setdefault(t.data_ptr(), i)

    def tensor(self, t, groups):
        base = (tuple(t.shape), tuple(t.stride()), t.dtype, t.storage_offset(), t.device.type)
        if t.numel() and t.data_ptr() in self.inputs:
            return ("input", self.inputs[t.data_ptr()], *base)
        group = groups.setdefault(t.data_ptr(), len(groups)) if t.numel() else None
        return ("new", group, *base, raw(t))

    def value(self, v, groups):
        if isinstance(v, torch.Tensor):
            return self.tensor(v, groups)
        if isinstance(v, (list, tuple)):
            return [self.value(x, groups) for x in v]
        return v

    def call(self, call):
        groups = {}
        return (call.op, [(k, self.value(v, groups)) for k, v in call.args.items()])


class SnapList(list):
    """Recorder.calls that describes each call when it is made (a kernel
    writes nothing here, but the wrapper may touch a tensor after the call)."""

    def __init__(self, describe):
        super().__init__()
        self.describe = describe

    def append(self, call):
        super().append(self.describe.call(call))


def recorder(inputs):
    rec = legacy.recorder.Recorder()
    rec.calls = SnapList(Describe(inputs))
    return rec


def run_legacy(fn_name, args, kwargs):
    rec = recorder((args, kwargs))
    with legacy.recording(rec):
        ret = getattr(LEG, fn_name)(*args, **kwargs)
    return list(rec.calls), ret


def run_new(fn, args, kwargs):
    rec = recorder((args, kwargs))
    ov = Override("strix", "CPU")
    for name in KERNELS:
        ov.replace(name, getattr(rec, name))
    try:
        ret = fn(*args, **kwargs)
    finally:
        ov.undo()
    return list(rec.calls), ret


def call(fn, *args, **kwargs):
    """fn(*args, **kwargs) with the kernels replaced; the return value."""
    return run_new(fn, args, kwargs)[1]


def same_value(describe, a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor)
        return describe.tensor(a, {}) == describe.tensor(b, {})
    if isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), (a, b)
        return all(same_value(describe, x, y) for x, y in zip(a, b))
    return a == b and type(a) is type(b)


def check(fn_name, args, kwargs=None, fn=None):
    """New op (or `fn`) against the legacy wrapper `fn_name` on one case."""
    kwargs = kwargs or {}
    fn = fn or getattr(strix, fn_name)
    want_calls, want = run_legacy(fn_name, args, kwargs)
    got_calls, got = run_new(fn, args, kwargs)
    assert [c[0] for c in got_calls] == [c[0] for c in want_calls], "kernel call sequence"
    for g, w in zip(got_calls, want_calls):
        assert g == w, f"arguments of {g[0]}"
    assert same_value(Describe((args, kwargs)), got, want), "return value"
    # a returned input comes back as the same object
    for g, w in zip(flat(got), flat(want)):
        for a in flat((args, kwargs)):
            assert (g is a) == (w is a)
    return want_calls


# ------------------------------------------------------------------ inputs

T = torch.Tensor


def randn(*shape, dtype=torch.bfloat16):
    return torch.randn(*shape).to(dtype)


def cu_of(lens, dtype=torch.int64):
    return torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=dtype)


def seeded(seed=0):
    torch.manual_seed(seed)


# ------------------------------------------------------- gdn_chunk_fwd


def gdn_chunk_args(cu_dtype=torch.int64, state_dtype=torch.float32, hk=2, hv=4):
    seeded(1)
    lens = [30, 34, 1]  # 65 tokens: one past a chunk edge
    t = sum(lens)
    q, k = randn(t, hk, 128), randn(t, hk, 128)
    v = randn(t, hv, 128)
    g = randn(hv, t, dtype=torch.float32).t()  # fp32 and not contiguous
    beta = randn(t, hv, dtype=torch.bfloat16)
    state = randn(len(lens), hv, 128, 128, dtype=state_dtype)
    return (q, k, v, g, beta, state, cu_of(lens, cu_dtype))


@pytest.mark.parametrize("cu_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_gdn_chunk_fwd(cu_dtype, state_dtype):
    calls = check("gdn_chunk_fwd", gdn_chunk_args(cu_dtype, state_dtype))
    assert [c[0] for c in calls] == ["gdn_chunk_fwd_k128_v128_c64_bf16"]


def test_gdn_chunk_fwd_scale_out_workspace():
    args = gdn_chunk_args()
    check("gdn_chunk_fwd", (*args, 0.3))
    check("gdn_chunk_fwd", args, {"scale": 0.3})
    out = torch.empty_like(args[2])
    check("gdn_chunk_fwd", args, {"out": out})
    ws = (torch.empty(6, 4, 64, 64, dtype=torch.bfloat16), torch.empty(6, 4, 64, 64, dtype=torch.bfloat16),
          torch.empty(6, 4, 64, dtype=torch.float32))
    check("gdn_chunk_fwd", args, {"scale": 0.5, "out": out, "workspace": ws})
    check("gdn_chunk_fwd", args, {"workspace": list(ws)})
    with pytest.raises(RuntimeError, match="workspace"):
        strix.gdn_chunk_fwd(*args, workspace=ws[:2])


def test_gdn_chunk_fwd_single_token_and_state_shape():
    seeded(2)
    q, k, v = randn(1, 2, 128), randn(1, 2, 128), randn(1, 4, 128)
    g, beta = randn(1, 4, dtype=torch.float32), randn(1, 4, dtype=torch.float32)
    state = randn(1, 4, 128, 128, dtype=torch.float32)
    check("gdn_chunk_fwd", (q, k, v, g, beta, state, cu_of([1])))


# --------------------------------------------------------- attention


def attn_caches(hq=8, hkv=1, hd=128, block_size=16, lens=(17, 16), int8=False, seed=3):
    seeded(seed)
    t = sum(lens)
    nblk = 4
    q = randn(t, hq, hd)
    cache = (lambda: torch.randint(-100, 100, (nblk * 2, block_size, hkv, hd), dtype=torch.int8)) if int8 else (
        lambda: randn(nblk * 2, block_size, hkv, hd))
    kc, vc = cache(), cache()
    ks = randn(nblk * 2, block_size, hkv, dtype=torch.float32).abs() if int8 else None
    vs = randn(nblk * 2, block_size, hkv, dtype=torch.float32).abs() if int8 else None
    return dict(
        q=q, out=torch.zeros_like(q), kc=kc, vc=vc, ks=ks, vs=vs,
        cu=cu_of(list(lens)), seq_lens=torch.tensor([40, 50]),
        table=torch.arange(nblk * 2).reshape(2, nblk),
    )


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("int8", [False, True])
def test_attn_prefill(dtype, int8):
    c = attn_caches(int8=int8)
    base = (c["out"], c["q"], c["kc"], c["vc"], c["cu"].to(dtype), c["seq_lens"].to(dtype),
            c["table"].to(dtype), 0.0883)
    calls = check("attn_prefill", base)
    assert [x[0] for x in calls] == ["attn_prefill_bf16"]
    check("attn_prefill", base, {"num_splits": 4})
    check("attn_prefill", (*base, 2, 64, c["ks"], c["vs"]))
    sinks = randn(8, dtype=torch.float32)
    check("attn_prefill", base, {"num_splits": 4, "window_left": -3, "k_scale": c["ks"],
                                 "v_scale": c["vs"], "sinks": sinks, "split_keys": 128,
                                 "pack_tiles": 2})
    r = call(strix.attn_prefill, *base)
    assert r is base[0]
    assert not hasattr(strix, "attn_prefill_h256")


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
def test_attn_prefill32(dtype):
    c = attn_caches(hq=8, hkv=1, hd=512, lens=(37, 12))
    args = (c["out"], c["q"], c["kc"], c["vc"], c["cu"].to(dtype), c["seq_lens"].to(dtype),
            c["table"].to(dtype), 0.044)
    calls = check("attn_prefill32", args)
    assert [x[0] for x in calls] == ["attn_prefill32_bf16"]
    check("attn_prefill32", args[:7], {"scale": 0.044})
    assert call(strix.attn_prefill32, *args) is args[0]


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("int8", [False, True])
def test_attn_decode(dtype, int8):
    c = attn_caches(lens=(1, 1), int8=int8)
    base = (c["out"], c["q"], c["kc"], c["vc"], c["seq_lens"].to(dtype), c["table"].to(dtype), 0.0883)
    calls = check("attn_decode", base)
    assert [x[0] for x in calls] == ["attn_decode_bf16"]
    check("attn_decode", base, {"num_splits": 8, "window_left": 128})
    check("attn_decode", (*base, 4, -1, c["ks"], c["vs"], randn(8, dtype=torch.float32)))
    assert call(strix.attn_decode, *base) is base[0]


# ------------------------------------------------------------- gdn / conv


@pytest.mark.parametrize("activation", [None, "silu", "sigmoid", "gelu", ""])
def test_gdn_gated_rmsnorm(activation):
    seeded(4)
    x, z, w = randn(7, 128), randn(7, 128), randn(128)
    args = (x, z, w, 1e-6) if activation is None else (x, z, w, 1e-6, activation)
    calls = check("gdn_gated_rmsnorm_h128_bf16", args)
    assert [c[0] for c in calls] == ["gdn_gated_rmsnorm_h128_bf16"]
    want = 1 if activation == "sigmoid" else 0
    assert dict(calls[0][1])["activation"] == want
    check("gdn_gated_rmsnorm_h128_bf16", args[:4], {"activation": activation or "silu"})
    # the op itself
    check("gdn_gated_rmsnorm_h128_bf16", args, fn=OPS.gdn_gated_rmsnorm)


def conv_args(lens=(5, 9), dim=64, state_t=False):
    seeded(5)
    t = sum(lens)
    x = randn(t, dim + 8)[:, :dim]
    w = randn(dim, 4)
    lines = len(lens) + 2
    states = randn(lines, 3, dim).transpose(1, 2) if state_t else randn(lines, dim, 3)
    cu = cu_of(list(lens), torch.int32)
    idx = torch.tensor([1, 2][: len(lens)], dtype=torch.int32)
    has_init = torch.tensor([True, False][: len(lens)])
    return x, w, randn(dim), states, cu, idx, has_init


@pytest.mark.parametrize("state_t", [False, True])
def test_gdn_causal_conv1d(state_t):
    x, w, b, states, cu, idx, has_init = conv_args(state_t=state_t)
    calls = check("gdn_causal_conv1d", (x, w, b, states, cu, idx, has_init))
    assert [c[0] for c in calls] == ["gdn_causal_conv1d_w4_bf16"]
    check("gdn_causal_conv1d", (x, w, None, states, cu, idx, None, False))
    check("gdn_causal_conv1d", (x, w, None, states, cu, idx, has_init), {"silu": False})
    out = call(strix.gdn_causal_conv1d, x, w, b, states, cu, idx, has_init)
    assert out.shape == x.shape and out.dtype == x.dtype and out.is_contiguous()


def short_conv_args(ntok=10, dim=64):
    seeded(6)
    bcx = randn(ntok, 3 * dim + 8)[:, : 3 * dim]
    return bcx, randn(dim, 3), randn(dim), randn(5, dim, 2)


def test_short_conv():
    bcx, w, b, states = short_conv_args()
    idx = torch.tensor([1, 2], dtype=torch.int32)
    calls = check("short_conv", (bcx, w, b, states, 0))
    assert [c[0] for c in calls] == ["short_conv_bf16"]
    check("short_conv", (bcx, w, None, states, 4, idx))
    check("short_conv", (bcx, w, b, states, 4),
          {"idx_d": idx, "qsl_d": torch.tensor([0, 2, 4], dtype=torch.int32),
           "num_accepted": torch.tensor([1, 2], dtype=torch.int32),
           "qsl_p": torch.tensor([0, 6], dtype=torch.int32), "idx_p": idx[:1],
           "has_init_p": torch.tensor([True]), "tok_per_block": 16})
    y = torch.empty(10, 64, dtype=torch.bfloat16)
    check("short_conv", (bcx, w, b, states, 10), {"idx_d": idx, "out": y})
    assert call(strix.short_conv, bcx, w, b, states, 10, idx_d=idx, out=y) is y


def test_gdn_post_conv():
    seeded(7)
    hk, hv, t = 2, 4, 9
    conv = randn(t, (2 * hk + hv) * 128)
    a, b = randn(t, hv), randn(t, hv)
    for dtype in (torch.float32, torch.bfloat16):
        a_log, dt_bias = randn(hv, dtype=dtype), randn(hv, dtype=dtype)
        calls = check("gdn_post_conv", (conv, a, b, a_log, dt_bias, hk))
        assert [c[0] for c in calls] == ["gdn_post_conv_bf16"]
        check("gdn_post_conv", (conv, a, b, a_log, dt_bias, hk, 1e-5))
        check("gdn_post_conv", (conv, a, b, a_log, dt_bias), {"num_k_heads": hk, "eps": 1e-3})


# ---------------------------------------------------------- MLA and KDA


def test_constants():
    for name in ("MLA_PREFILL_QK", "MLA_PREFILL_V", "MLA_PREFILL_BLOCK_M", "KDA_WS_ELEMS"):
        assert getattr(strix, name) == getattr(LEG, name)
        assert getattr(strix._C, name) == getattr(LEG, name)
    assert strix.KDA_WS_ELEMS == 4 * 64 * 128 + 64 * 64


@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
def test_mla_prefill(return_lse, causal, dtype):
    seeded(8)
    h = 4
    q, k, v = randn(129, h, 192), randn(30, h, 192), randn(30, h, 128)
    args = (q, k, v, cu_of([100, 29], dtype), cu_of([10, 20], dtype), 0.07, causal, return_lse)
    calls = check("mla_prefill", args)
    assert [c[0] for c in calls] == ["mla_prefill_bf16"]
    out = torch.empty(129, h, 128, dtype=torch.bfloat16)
    check("mla_prefill", args, {"out": out})
    check("mla_prefill", args[:5], {"scale": 0.07, "causal": causal, "return_lse": return_lse})


@pytest.mark.parametrize("return_lse", [False, True])
def test_mla_prefill_no_kernel(return_lse):
    seeded(9)
    h = 4
    k, v = randn(30, h, 192), randn(30, h, 128)
    for tq, cq in ((0, cu_of([0])), (5, cu_of([]))):
        q = randn(tq, h, 192)
        calls = check("mla_prefill", (q, k, v, cq, cu_of([30]), 0.07, True, return_lse))
        assert calls == []
    lse = call(strix.mla_prefill, randn(0, h, 192), k, v, cu_of([0]), cu_of([30]), 0.1, True, True)[1]
    assert lse.shape == (h, 0)


def kda_args(lens=(40, 25), h=2, state_dtype=torch.float32, seed=10):
    seeded(seed)
    t = sum(lens)
    p = h * 128
    conv = randn(t, 3 * p)
    q, k, v = (conv[:, i * p:(i + 1) * p].view(t, h, 128) for i in range(3))
    raw_g, raw_beta = randn(t, h, 128), randn(t, h + 4)[:, :h]
    a_log, dt_bias = randn(h, dtype=torch.float32), randn(h * 128, dtype=torch.float32)
    init = randn(len(lens), h, 128, 128, dtype=state_dtype)
    return q, k, v, raw_g, raw_beta, a_log, dt_bias, -5.0, init, cu_of(list(lens))


@pytest.mark.parametrize("cu_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_kda_chunk_fwd(cu_dtype, state_dtype):
    args = kda_args(state_dtype=state_dtype)
    args = (*args[:9], args[9].to(cu_dtype))
    calls = check("kda_chunk_fwd", args)
    assert [c[0] for c in calls] == ["kda_chunk_fwd_k128_v128_c64_bf16"]
    check("kda_chunk_fwd", (*args, 0.2))
    t, h = args[0].shape[:2]
    check("kda_chunk_fwd", args, {"v_scale": randn(t, h, dtype=torch.float32), "out": torch.empty(t, h, 128, dtype=torch.bfloat16)})


@pytest.mark.parametrize("ckpt_dtype", [torch.int64, torch.int32])
def test_kda_chunk_fwd_checkpoint(ckpt_dtype):
    args = kda_args()
    ckpt = torch.full_like(args[8], 7.0)
    offs = torch.tensor([10, 20], dtype=ckpt_dtype)
    check("kda_chunk_fwd", args, {"checkpoint_state": ckpt, "checkpoint_offsets": offs})
    check("kda_chunk_fwd", args, {"checkpoint_state": ckpt})
    # a non-contiguous initial state, A_log and dt_bias in bf16
    a2 = list(args)
    a2[5], a2[6] = args[5].bfloat16(), args[6].bfloat16()
    a2[8] = torch.randn(args[8].size(0), 128, 128, 2).permute(0, 3, 1, 2)
    check("kda_chunk_fwd", tuple(a2))


def test_kda_chunk_fwd_no_tokens():
    args = kda_args(lens=(0,))
    calls = check("kda_chunk_fwd", args)
    assert dict(calls[0][1])["max_chunks"] == 0


# ------------------------------------------------------------------- NPU


def test_npu_chain_a_bytes():
    for n in [*range(-70, 600), 1024, 2560, 4096, 100000]:
        assert strix.npu_chain_a_bytes(n) == LEG.npu_chain_a_bytes(n), n
        assert OPS.npu_chain_a_bytes(n) == LEG.npu_chain_a_bytes(n), n
    assert isinstance(strix.npu_chain_a_bytes(32), int)


def test_npu_chain_pack_a():
    seeded(11)
    x = randn(5, 2560)
    arena = torch.zeros(strix.npu_chain_a_bytes(32), dtype=torch.uint8)
    scale = torch.empty(5, dtype=torch.float32)
    calls = check("npu_chain_pack_a", (x, arena, 32))
    assert [c[0] for c in calls] == ["npu_chain_pack_a"]
    check("npu_chain_pack_a", (x, arena, 32, scale))
    check("npu_chain_pack_a", (x, arena, 32), {"a_scale": scale})
    for given in (None, scale):
        # the (address, bytes) form
        calls = check("npu_chain_pack_a", (x, (arena.data_ptr(), arena.numel()), 32, given))
        assert [c[0] for c in calls] == ["npu_chain_pack_a_ptr"]
    assert call(strix.npu_chain_pack_a, x, arena, 32, scale) is scale


@pytest.mark.parametrize("via_ptr", [False, True])
def test_npu_chain_epilogue(via_ptr):
    seeded(12)
    rows, n, pitch = 6, 20, 32
    c16 = torch.randint(-1000, 1000, (rows, pitch), dtype=torch.int16)
    c = (c16.data_ptr(), c16.numel() * 2) if via_ptr else c16
    a_scale, b_scale = randn(rows, dtype=torch.float32), randn(40, dtype=torch.float32)
    want_op = "npu_chain_epilogue_ptr" if via_ptr else "npu_chain_epilogue"
    calls = check("npu_chain_epilogue", (c, pitch, 3, a_scale, b_scale, rows, n))
    assert [x[0] for x in calls] == [want_op]
    out = torch.zeros(12, 30, dtype=torch.bfloat16)
    check("npu_chain_epilogue", (c, pitch, 3, a_scale, b_scale, rows, n),
          {"c_col": 4, "out": out, "row_off": 2, "col_off": 5})
    check("npu_chain_epilogue", (c, pitch, 3, a_scale, b_scale, rows, n),
          {"out": out.float(), "accumulate": True})
    assert call(strix.npu_chain_epilogue, c, pitch, 3, a_scale, b_scale, rows, n, out=out) is out
    with pytest.raises((AssertionError, RuntimeError), match="accumulate needs an out tensor"):
        LEG.npu_chain_epilogue(c, pitch, 3, a_scale, b_scale, rows, n, accumulate=True)
    with pytest.raises(RuntimeError, match="accumulate needs an out tensor"):
        strix.npu_chain_epilogue(c, pitch, 3, a_scale, b_scale, rows, n, accumulate=True)


def test_npu_epilogue_kwargs_are_keyword_only():
    a, b = torch.ones(2), torch.ones(2)
    with pytest.raises(TypeError):
        strix.npu_chain_epilogue(torch.zeros(2, 2, dtype=torch.int16), 2, 0, a, b, 2, 2, 0)


# ------------------------------------------------- schema against legacy


# op in torch.ops.strix -> the legacy function it replaces
SAME_NAME = [
    "gdn_chunk_fwd", "attn_prefill", "attn_prefill32", "attn_decode", "gdn_causal_conv1d",
    "short_conv", "gdn_post_conv", "kda_chunk_fwd", "mla_prefill", "npu_chain_a_bytes",
]
RENAMED = {
    "gdn_gated_rmsnorm": "gdn_gated_rmsnorm_h128_bf16",
    "npu_chain_pack": "npu_chain_pack_a",
    "npu_chain_apply_epilogue": "npu_chain_epilogue",
}
PTR_FORMS = {"npu_chain_pack_ptr": "npu_chain_pack_a", "npu_chain_apply_epilogue_ptr": "npu_chain_epilogue"}


def schema_of(name):
    return getattr(OPS, name).default._schema


def param_defaults(fn):
    return {p.name: p.default for p in inspect.signature(fn).parameters.values()}


@pytest.mark.parametrize("op, legacy_name", [(n, n) for n in SAME_NAME] + list(RENAMED.items()))
def test_schema_keeps_argument_names_and_defaults(op, legacy_name):
    schema = schema_of(op)
    params = list(inspect.signature(getattr(LEG, legacy_name)).parameters.values())
    args = schema.arguments
    assert [a.name for a in args] == [p.name for p in params]
    for a, p in zip(args, params):
        assert a.kwarg_only == (p.kind is inspect.Parameter.KEYWORD_ONLY), a.name
        if p.default is inspect.Parameter.empty:
            assert not a.has_default_value(), a.name
        else:
            assert a.has_default_value(), a.name
            assert a.default_value == p.default, a.name


def test_ptr_forms_have_the_legacy_names_and_defaults():
    for op, legacy_name in PTR_FORMS.items():
        mine = {a.name: a for a in schema_of(op).arguments}
        theirs = param_defaults(getattr(LEG, legacy_name))
        for name, a in mine.items():
            if name in ("arena_ptr", "arena_len", "c_ptr", "c_len"):
                continue
            assert name in theirs or name in ("x", "c"), name
            if name in theirs and theirs[name] is not inspect.Parameter.empty:
                assert a.default_value == theirs[name], name


def test_wrapper_names_are_the_ops():
    for name in SAME_NAME:
        if name in ("mla_prefill",):
            continue
        assert getattr(strix, name) is getattr(OPS, name), name
    # not an alias of a kernel op of the same Python name
    assert strix.gdn_gated_rmsnorm_h128_bf16 is not OPS.gdn_gated_rmsnorm_h128_bf16
    assert strix.npu_chain_pack_a is not OPS.npu_chain_pack_a
    assert strix.npu_chain_epilogue is not OPS.npu_chain_epilogue


def test_kernel_schemas_unchanged():
    """The 68 kernel ops keep their frozen schemas (the wrappers call them)."""
    for name in KERNELS:
        assert str(getattr(OPS, name).default._schema).split("(", 1)[1] == (
            str(torch._C.parse_schema(SCHEMAS[name])).split("(", 1)[1]
        ), name


def test_abi_version():
    assert strix._ABI_VERSION == OPS.abi_version() == strix._C.ABI_VERSION


def test_no_python_fake_for_the_composite_ops():
    """They run as written under FakeTensorMode, down to the kernels' fakes."""
    from torch._library.simple_registry import singleton

    for op in [*SAME_NAME, *RENAMED, *PTR_FORMS]:
        entry = singleton.find(f"strix::{op}")
        assert entry.fake_impl.kernel is None, op


# ---------------------------------------------------------------- GPU, bit for bit


def gpu_pair(fn_name, make, new=None):
    """The legacy wrapper (real kernels) against the op on identical inputs:
    outputs and every mutated tensor must match bit for bit."""
    la, lk = make()
    want = getattr(LEG, fn_name)(*la, **lk)
    na, nk = make()
    got = (new or getattr(strix, fn_name))(*na, **nk)
    torch.cuda.synchronize()
    pairs = list(zip(flat(want), flat(got))) + list(zip(flat((la, lk)), flat((na, nk))))
    assert len(pairs) > 0
    for w, g in pairs:
        assert w.dtype == g.dtype and w.shape == g.shape and w.stride() == g.stride()
        assert raw(w.cpu()) == raw(g.cpu())
    return want


def to_cuda(obj):
    if isinstance(obj, torch.Tensor):
        return obj.cuda()
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cuda(x) for x in obj)
    if isinstance(obj, dict):
        return {k: to_cuda(v) for k, v in obj.items()}
    return obj


def on_gpu(make):
    """`make` builds CPU inputs from a seed; the factory moves them to the GPU."""

    def factory():
        a, k = make()
        return to_cuda(a), to_cuda(k)

    return factory


@needs_gpu
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cu_dtype", [torch.int64, torch.int32])
def test_gpu_gdn_chunk_fwd(state_dtype, cu_dtype):
    gpu_pair("gdn_chunk_fwd", on_gpu(lambda: (gdn_chunk_args(cu_dtype, state_dtype, 16, 32), {})))
    gpu_pair("gdn_chunk_fwd", on_gpu(lambda: (gdn_chunk_args(cu_dtype, state_dtype, 16, 32), {"scale": 0.3})))


@needs_gpu
@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("hd,hq,hkv", [(128, 16, 2), (256, 16, 2)])
def test_gpu_attn(int8, hd, hq, hkv):
    def prefill():
        c = attn_caches(hq=hq, hkv=hkv, hd=hd, int8=int8)
        return (c["out"], c["q"], c["kc"], c["vc"], c["cu"], c["seq_lens"], c["table"], hd**-0.5), {
            "num_splits": 2, "k_scale": c["ks"], "v_scale": c["vs"]}

    def decode():
        c = attn_caches(hq=hq, hkv=hkv, hd=hd, int8=int8, lens=(1, 1))
        return (c["out"], c["q"], c["kc"], c["vc"], c["seq_lens"], c["table"], hd**-0.5), {
            "num_splits": 2, "k_scale": c["ks"], "v_scale": c["vs"]}

    gpu_pair("attn_prefill", on_gpu(prefill))
    gpu_pair("attn_decode", on_gpu(decode))


@needs_gpu
def test_gpu_attn_prefill32():
    def make():
        c = attn_caches(hq=32, hkv=4, hd=512, block_size=16, lens=(37, 3))
        return (c["out"], c["q"], c["kc"], c["vc"], c["cu"], c["seq_lens"], c["table"], 512**-0.5), {}

    gpu_pair("attn_prefill32", on_gpu(make))


@needs_gpu
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
def test_gpu_gdn_gated_rmsnorm(activation):
    def make():
        seeded(4)
        return (randn(7, 128), randn(7, 128), randn(128), 1e-6, activation), {}

    gpu_pair("gdn_gated_rmsnorm_h128_bf16", on_gpu(make))


@needs_gpu
@pytest.mark.parametrize("state_t", [False, True])
def test_gpu_gdn_conv_and_post(state_t):
    dim = (2 * 16 + 32) * 128
    def conv():
        x, w, b, states, cu, idx, has_init = conv_args(dim=dim, state_t=state_t)
        return (x, w, None, states, cu, idx, has_init), {}

    def post():
        seeded(7)
        hk, hv, t = 16, 32, 9
        return (randn(t, (2 * hk + hv) * 128), randn(t, hv), randn(t, hv), randn(hv, dtype=torch.float32),
                randn(hv, dtype=torch.float32), hk), {}

    gpu_pair("gdn_causal_conv1d", on_gpu(conv))
    gpu_pair("gdn_post_conv", on_gpu(post))


@needs_gpu
def test_gpu_short_conv():
    def make():
        bcx, w, b, states = short_conv_args(ntok=6, dim=2048)
        idx = torch.tensor([1, 2], dtype=torch.int32)
        return (bcx, w, b, states, 0), {
            "qsl_p": torch.tensor([0, 2, 6], dtype=torch.int32), "idx_p": idx,
            "has_init_p": torch.tensor([True, False]),
        }

    gpu_pair("short_conv", on_gpu(make))


@needs_gpu
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_gpu_mla_prefill(return_lse, causal):
    def make():
        seeded(8)
        h = 16
        q, k, v = randn(20, h, 192), randn(30, h, 192), randn(30, h, 128)
        return (q, k, v, cu_of([8, 12], torch.int32), cu_of([10, 20], torch.int32), 0.07, causal,
                return_lse), {}

    gpu_pair("mla_prefill", on_gpu(make))


@needs_gpu
@pytest.mark.parametrize("ckpt", [False, True])
def test_gpu_kda_chunk_fwd(ckpt):
    def make():
        a = kda_args(h=16)
        kw = {}
        if ckpt:
            kw = {"checkpoint_state": torch.full_like(a[8], 7.0),
                  "checkpoint_offsets": torch.tensor([10, 20], dtype=torch.int32)}
        return a, kw

    gpu_pair("kda_chunk_fwd", on_gpu(make))


@needs_gpu
def test_gpu_npu_chain():
    def pack():
        seeded(11)
        return (randn(32, 2560), torch.zeros(strix.npu_chain_a_bytes(32), dtype=torch.uint8), 32), {}

    def epilogue():
        seeded(12)
        rows, n, pitch = 32, 64, 64
        return (torch.randint(-1000, 1000, (rows, pitch), dtype=torch.int16), pitch, 3,
                randn(rows, dtype=torch.float32), randn(n, dtype=torch.float32), rows, n), {}

    gpu_pair("npu_chain_pack_a", on_gpu(pack))
    gpu_pair("npu_chain_epilogue", on_gpu(epilogue))
