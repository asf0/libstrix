# SPDX-License-Identifier: GPL-3.0-only
"""The frozen legacy copies (tests/legacy) load next to the live modules, and
the recorder turns their routing into "which kernel, which config" on meta
tensors. No GPU and no _C.so needed."""

import hashlib
import json

import pytest
import torch

import legacy

META = "meta"

# sha256 of the copies as taken (python/ at v0.2.0, f58750c, with the license
# headers of df11a91). A changed copy is no longer the oracle.
SHA256 = json.loads((legacy.DIR / "SHA256SUMS.json").read_text())


@pytest.mark.parametrize("name", sorted(legacy.FILES.values()))
def test_copies_unchanged(name):
    got = hashlib.sha256((legacy.DIR / name).read_bytes()).hexdigest()
    assert got == SHA256[name], f"tests/legacy/{name} was edited; it must stay frozen"


def test_snapshot_matches_frozen_registry():
    reg = legacy.load("registry")
    assert len(reg.KERNELS) == 99
    assert legacy.snapshot() == reg.kernels()
    # bools stay bools through JSON (True == 1 would hide a change)
    for got, want in zip(legacy.snapshot(), reg.kernels()):
        for key, value in want["constraints"].items():
            assert type(got["constraints"][key]) is type(value)


def test_copies_do_not_clash_with_live_modules():
    # Other tests reload copies (fresh=True) to restart their env reads, so
    # reload the importers here: their imports then resolve to the copies
    # cached now, whatever ran before.
    lin = legacy.load("linear")
    dw8 = legacy.load("dense_w8", fresh=True)
    assert lin.__name__ == "legacy.linear"
    # dense_w8's `from strix_vllm.linear import _pack_w8_rows` took the copy
    assert dw8._pack_w8_rows is lin._pack_w8_rows
    assert dw8.lm_head_w8 is legacy.load("lm_head_w8")
    # moe's `import strix` (inside its decode gates) is the frozen package
    assert legacy.load("strix", fresh=True).select is legacy.load("registry").select
    import strix_vllm

    assert strix_vllm.disabled is lin.disabled  # live helpers stay shared


def test_fakes_collected_not_registered():
    fakes = legacy.fakes()
    assert len(fakes) == 47
    assert "w8a16_stream_gemm" in fakes and "mhc_pre_bf16" in fakes
    assert set(fakes) <= set(legacy.op_schemas())
    assert len(legacy.op_schemas()) == 68


def _w4(m, n=5120, k=5120, group=32, s_dtype=torch.bfloat16):
    x = torch.empty(m, k, dtype=torch.bfloat16, device=META)
    w_q = torch.empty(n, k // 2, dtype=torch.uint8, device=META)
    w_s = torch.empty(n, k // group, dtype=s_dtype, device=META)
    return x, w_q, w_s


@pytest.mark.parametrize(
    "m, want, cfg",
    [
        (1, ["w4a16_skinny_gemm"], 3),  # _w4_skinny_cfg: m <= 2 -> 3
        (32, ["w4a16_stream_gemm"], -1),  # group 32 streams from 9 rows
        (100, ["w4a8_wmma_gemm"], None),  # past 64, at most 128 rows
        (600, ["w4a16_wmma_gemm"], None),  # group 32 prefill, use_dequant no
        (2048, ["w4a16_dequant", "F_linear"], None),  # use_dequant(2048, 5120)
    ],
)
def test_w4a16_choice_group32(m, want, cfg):
    lin = legacy.load("linear", fresh=True)
    x, w_q, w_s = _w4(m)
    with legacy.recording() as rec:
        out = lin._w4_apply_impl(x, w_q, w_s, None, 40, 32)
    assert rec.ops == want
    assert out.shape == (m, 5120) and out.dtype == torch.bfloat16
    if cfg is not None:
        assert rec.calls[0].args["cfg"] == cfg
        assert rec.calls[0].args["group_size"] == 32
    if want == ["w4a8_wmma_gemm"]:
        s = rec.calls[0].args["in_scale"]
        assert s.dtype == torch.float32 and s.shape == (5120 // 32, 5120)


def test_w4a16_wvsplitk_and_misaligned_rows():
    lin = legacy.load("linear", fresh=True)
    # fp16 scales on bf16 activations skip the skinny op: M <= 5 goes to vLLM
    x, w_q, w_s = _w4(4, group=128, s_dtype=torch.float16)
    with legacy.recording() as rec:
        lin._w4_apply_impl(x, w_q, w_s, None, 40, 128)
    assert rec.ops == ["wvSplitK_int4_g"]
    assert rec.calls[0].args["cu_count"] == 40 and rec.calls[0].args["group_size"] == 128
    # a column-slice view one element in: meta data_ptr() is offset * itemsize,
    # so the 16-byte check fires and the op gets a contiguous clone
    x, w_q, w_s = _w4(3)
    big = torch.empty(3, 5121, dtype=torch.bfloat16, device=META)
    with legacy.recording() as rec:
        lin._w4_apply_impl(big[:, 1:], w_q, w_s, None, 40, 32)
    got = rec.calls[0].args["x"]
    assert rec.ops == ["w4a16_skinny_gemm"] and rec.calls[0].args["cfg"] == 1
    assert got.is_contiguous() and got.storage_offset() == 0


@pytest.mark.parametrize(
    "m, group, want",
    [
        (1, 128, ["w8a16_skinny_gemm"]),
        (5, 0, ["w8a16_skinny_gemm"]),
        (6, 128, ["w8a8_wmma_gemm"]),
        (64, 32, ["F_linear"]),  # 32-element groups: decoded weight, hipBLASLt
    ],
)
def test_w8a16_choice(m, group, want, monkeypatch):
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    lin = legacy.load("linear", fresh=True)
    n, k = 4096, 5120
    x = torch.empty(m, k, dtype=torch.bfloat16, device=META)
    w_q = torch.empty(n, k, dtype=torch.uint8, device=META)
    w_s = torch.empty(n, *(() if group == 0 else (k // group,)), dtype=torch.bfloat16, device=META)
    bias = torch.empty(n, dtype=torch.bfloat16, device=META)
    with legacy.recording() as rec:
        out = lin._apply_impl(x, w_q, w_s, bias, 40, group)
    assert rec.ops == want and out.shape == (m, n)
    if want == ["w8a16_skinny_gemm"]:
        assert rec.calls[0].args["in_bias"] is bias
        assert rec.calls[0].args["CuCount"] == 40


def test_w8a16_stream_opt_in(monkeypatch):
    monkeypatch.setenv("STRIX_ENABLE", "w8a16_stream")
    monkeypatch.delenv("STRIX_W8A16_STREAM_MIN", raising=False)
    lin = legacy.load("linear", fresh=True)
    n, k = 4096, 5120
    w_q = torch.empty(n, k, dtype=torch.uint8, device=META)
    w_s = torch.empty(n, k // 128, dtype=torch.bfloat16, device=META)
    got = {}
    with legacy.recording() as rec:
        for m in (8, 9, 64, 65):
            rec.clear()
            lin._apply_impl(torch.empty(m, k, dtype=torch.bfloat16, device=META), w_q, w_s,
                            None, 40, 128)
            got[m] = rec.ops
    assert got == {
        8: ["w8a8_wmma_gemm"],
        9: ["w8a16_stream_gemm"],
        64: ["w8a16_stream_gemm"],
        65: ["w8a8_wmma_gemm"],
    }


def test_recorder_outside_block_is_real_namespace():
    lin = legacy.load("linear")
    assert lin.torch.ops.strix is torch.ops.strix
    assert lin.torch.nn.functional.linear is torch.nn.functional.linear
    with legacy.recording() as rec:
        assert lin.torch.ops.strix is rec
        assert hasattr(lin.torch.ops.strix, "w4a16_stream_gemm")
        assert not hasattr(lin.torch.ops.strix, "no_such_op")


@pytest.mark.parametrize("name", sorted(legacy.FILES))
def test_every_copy_loads(name):
    mod = legacy.load(name)
    assert mod.__name__ == f"legacy.{name}"


def test_fp8_and_mxfp4_choices():
    fp8 = legacy.load("fp8", fresh=True)
    mx = legacy.load("mxfp4", fresh=True)
    n, k = 4096, 5120
    w = torch.empty(n, k, dtype=torch.float8_e4m3fn, device=META)
    bs = torch.empty(n // 128, k // 128, dtype=torch.float32, device=META)
    got = {}
    with legacy.recording() as rec:
        for m in (1, 200, 300, 768):
            rec.clear()
            fp8._apply_impl(torch.empty(m, k, dtype=torch.bfloat16, device=META), w, bs, None,
                            40, True)
            got[m] = rec.ops
        rec.clear()
        mx._apply_impl(torch.empty(1, k, dtype=torch.bfloat16, device=META),
                       torch.empty(n, k // 2, dtype=torch.uint8, device=META),
                       torch.empty(n, k // 32, dtype=torch.uint8, device=META), None)
        got["mx1"] = rec.ops
    # raw FP8 (fp16 activations) to 256 rows, then the bf16 WMMA op, from 768
    # rows a dequantized copy on hipBLASLt; skinny only for listed shapes
    assert got[200] == ["fp8_wmma_gemm_raw"]
    assert got[300] == ["fp8_wmma_gemm"]
    assert got[768] == ["fp8_dequant", "F_linear"]
    assert got[1][0] in ("fp8_skinny_gemm", "fp8_wmma_gemm_raw")
    assert got["mx1"] == ["mxfp4_gemv"]
