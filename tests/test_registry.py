# SPDX-License-Identifier: GPL-3.0-only
"""The kernel table: coverage of the registered ops, geometry points, ranges."""

import re
from pathlib import Path

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

# Ops the plugin implements without a torch.ops.strix kernel: a weight layout
# transform, a Python-side wrapper around hipBLASLt and Triton kernels.
_PLUGIN_ONLY = {
    "moe_pad",
    "row_sliced_gemm",
    "inkling2_route_fused",
    "raon1_moe_decode",
}


def test_every_registered_op_is_in_the_table():
    # Read the C++ registrations rather than the dispatcher: a new m.def that
    # never reaches the table is exactly the drift this guards against.
    root = Path(__file__).parents[1] / "csrc"
    source = (root / "torch_ops.cpp").read_text() + "\n" + (root / "dispatch" / "npu_epilogue.cpp").read_text()
    registered = set(re.findall(r'm\.def\(\s*"(\w+)\(', source))
    assert registered, "no m.def found in csrc/torch_ops.cpp"
    described = {k["name"] for k in strix.kernels()} | _PLUGIN_ONLY
    # _wmma_bf16_tile is a layout probe for tests/test_wmma_layout.py;
    # raon_moe_ktile reports that the Raon expert ops take the ktile layout;
    # npu_moe_* are internal NPU-MoE pointer helpers invoked by npu_moe.cpp.
    assert registered - described == {
        "_wmma_bf16_tile",
        "raon_moe_ktile",
        "npu_moe_bucket",
        "npu_moe_pack_a_ptr",
        "npu_moe_epilogue_act_ptr",
    }, f"registered but not in the table: {registered - described}"
    assert described - registered == _PLUGIN_ONLY, (
        f"in the table but not registered: {described - registered - _PLUGIN_ONLY}"
    )


def test_table_has_no_duplicate_names_per_geometry():
    seen = set()
    for k in strix.kernels():
        # One entry per (name, geometry); the moe_gemm rows are the same
        # kernel twice, so compare the full constraint set too.
        key = (k["name"], k["op"], tuple(sorted(k["constraints"].items())))
        assert key not in seen, f"duplicate row for {k['name']}"
        seen.add(key)


def test_attention_geometry_comes_from_the_table():
    assert strix.geometries("attn_prefill", "head_dim", "gqa") == {
        (64, 4),
        (128, 4),
        (128, 8),
        (128, 16),
        (256, 2),
        (256, 4),
        (256, 6),
        (256, 8),
        (512, 4),
        (512, 8),
    }
    # Every decode geometry takes bf16 and int8 KV.
    for kv in ("bf16", "int8"):
        assert strix.geometries("attn_decode", "head_dim", "gqa", kv_dtype=kv) == {
            (64, 4),
            (128, 4),
            (128, 8),
            (128, 16),
            (256, 2),
            (256, 4),
            (256, 6),
            (256, 8),
            (512, 4),
            (512, 8),
        }
    # Split-KV (speculative verify) takes every geometry, but head 64 GQA 4
    # on int8 KV only.
    every = strix.geometries("attn_prefill", "head_dim", "gqa")
    for kv, off in (("int8", set()), ("bf16", {(64, 4)})):
        assert (
            strix.geometries(
                "attn_prefill", "head_dim", "gqa", split_kv=True, kv_dtype=kv
            )
            == every - off
        )


def test_select_prefers_the_first_matching_row():
    skinny = {
        "weight_bits": 8,
        "group_size": 128,
        "rows": 1,
        "dtype": torch.bfloat16,
    }
    assert strix.select("w8a16", **skinny) == "w8a16_skinny_gemm"
    assert strix.select("w8a16", **{**skinny, "rows": 512}) == "w8a8_wmma_gemm"
    # fp16 activations are covered by both W8 kernels, fp32 is not.
    assert strix.select("w8a16", **{**skinny, "dtype": torch.float32}) is None


def test_range_reason_names_the_bound():
    geometry = {
        "weight_bits": 4,
        "group_size": 32,
        "rows": 64,
        "dtype": torch.bfloat16,
        "scale_dtype": torch.bfloat16,
    }
    rows = {r["name"]: r for r in strix.explain("w4a16", **geometry)}
    assert rows["w4a16_wmma_gemm"]["ok"] is False
    assert "rows=64, needs >= 129" in rows["w4a16_wmma_gemm"]["reason"]
    # The stream op needs the weight shape; without it 64 rows stay on W4A8.
    stream_rows = [r for r in strix.explain("w4a16", **geometry)
                   if r["name"] == "w4a16_stream_gemm"]
    assert [r["reason"] for r in stream_rows] == [
        "group_size=32, needs == 128", "n not given"]
    assert strix.select("w4a16", **geometry) == "w4a8_wmma_gemm"
    assert strix.select("w4a16", **{**geometry, "rows": 512}) == "w4a16_wmma_gemm"
    # gemma-4-31B down_proj (group 32): 9-64 rows on the stream op, 8 on the
    # skinny op, 65 and N < 2048 on the W4A8 op; group 128 from 8 rows.
    shape = {**geometry, "n": 5376, "k": 21504}
    assert strix.select("w4a16", **shape) == "w4a16_stream_gemm"
    assert strix.select("w4a16", **{**shape, "rows": 9}) == "w4a16_stream_gemm"
    assert strix.select("w4a16", **{**shape, "rows": 8}) == "w4a16_skinny_gemm"
    assert strix.select("w4a16", **{**shape, "rows": 65}) == "w4a8_wmma_gemm"
    assert strix.select("w4a16", **{**shape, "n": 1024}) == "w4a8_wmma_gemm"
    g128 = {**shape, "group_size": 128, "n": 5120, "k": 17408}
    assert strix.select("w4a16", **{**g128, "rows": 8}) == "w4a16_stream_gemm"
    assert strix.select("w4a16", **{**g128, "rows": 7}) == "w4a16_skinny_gemm"


def test_inkling2_moe_wmma_tile_rows_match_the_launcher():
    # csrc/moe/nvfp4_moe_wmma.hip takes tile_rows 64 or a multiple of 128.
    formats = {
        "nvfp4_moe_wmma": {"weight_dtype": "uint8", "weight_bits": 4, "quant": "nvfp4",
                           "group_size": 16},
        "mxfp8_moe_wmma": {"weight_dtype": torch.float8_e4m3fn, "weight_bits": 8,
                           "quant": "mxfp8", "group_size": 32},
    }
    for name, fmt in formats.items():
        geometry = {"dtype": torch.bfloat16, "swiglu": True, **fmt}
        for tile in (64, 128, 256, 384, 512):
            assert strix.select("inkling2_moe", **geometry, tile_rows=tile) == name
        for tile in (16, 32, 96, 192, 320):
            assert strix.select("inkling2_moe", **geometry, tile_rows=tile) != name
            rows = {r["name"]: r for r in strix.explain("inkling2_moe", **geometry,
                                                        tile_rows=tile)}
            assert "multiple of 128" in rows[name]["reason"]


def test_missing_geometry_is_reported():
    # 256 exists at GQA 2, 6 and 8, so head_dim alone is ambiguous and the
    # other rows still report their constraint (10 bf16/int8 rows + 10 k8v4 rows).
    assert strix.select("attn_decode", head_dim=256) is None
    reasons = [r["reason"] for r in strix.explain("attn_decode", head_dim=256)]
    one_tier = [
        "gqa not given",
        "head_dim=256, needs == 512",
        "gqa not given",
        "gqa not given",
        "head_dim=256, needs == 64",
        "head_dim=256, needs == 128",
        "head_dim=256, needs == 128",
        "head_dim=256, needs == 128",
        "gqa not given",
        "head_dim=256, needs == 512",
    ]
    assert reasons == one_tier + one_tier


def test_unknown_op_explains_nothing():
    assert strix.explain("no_such_op", head_dim=256) == []
    assert strix.select("no_such_op") is None


def test_raon_moe_prefill_tile_rows_match_the_launcher():
    # csrc/moe/raon_moe_mxfp8_wmma.hip takes tile_rows 64 or a multiple of 128.
    geometry = {"dtype": torch.bfloat16, "swiglu": True, "weight_dtype": torch.float8_e4m3fn,
                "weight_bits": 8, "quant": "mxfp8", "group_size": 32}
    for tile in (64, 128, 256, 384):
        assert strix.select("raon1_moe_prefill", **geometry, tile_rows=tile) == "raon_moe_mxfp8_wmma"
    for tile in (16, 32, 96, 192):
        assert strix.select("raon1_moe_prefill", **geometry, tile_rows=tile) is None
