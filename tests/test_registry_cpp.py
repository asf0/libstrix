# SPDX-License-Identifier: GPL-3.0-only
"""The C++ kernel registry (csrc/registry, strix.select and friends) against
the frozen Python registry in tests/legacy: the table, `select`, `explain`,
`geometries`, the select log, `Range`, and the host-side copy of the matcher in
csrc/registry/kernels.py. CPU only; needs a _C.so with the registry (registry in _C)."""

import copy
import importlib.util
import json
import pickle
import random
import sys
import threading
from pathlib import Path

import pytest
import torch

import legacy
import strix

REPO = Path(__file__).resolve().parents[1]
LEG = legacy.load("registry")
# Rows added to csrc/registry/kernels.py after tests/legacy was frozen (the
# frozen copies stay as they are): the table minus these equals the snapshot.
ADDED = (
    "proj_ablate_multi_bf16",
    "proj_ablate_bf16",
    "gemma_rmsnorm_bf16",
    "fused_qk_rmsnorm_rope_gate_bf16",
    "fused_sigmoid_gate_mul_bf16",
    "flint_rms_norm_bf16",
    "flint_silu_and_mul_bf16",
    "gelu_tanh_and_mul_bf16",
    "flint_qk_norm_rope_bf16",
    "inkling2_attn_res_bf16",
    "gemma4_routing_bf16",
    "inkling2_sconv_bf16",
    "inkling2_qr_rel_bf16",
    "moe_gemm_i8_w8a16",
    "moe_gemm_i8_w8a16",
    "moe_gemm_u8_w8a16",
    "moe_gemm_u8_w8a16",
    "moe_gemm_w4a16_lut16",
    "hadamard128",
    "gdn_chunk_fwd_ckpt_k128_v128_c64_bf16",
    "causal_conv1d_update_bf16",
    "gdn_conv_post_fused_bf16",
    "mamba_chunk_cumsum",
    "mamba_state_passing",
    "mamba_bmm",
    "mamba_chunk_state",
    "mamba_chunk_scan",
    "mamba_selective_scan_update",
    "gdn_decode_bf16",
    "gdn_recoverssm_commit",
    "attn_rows_q8",
    "attn_rows_q8",
    "attn_rows_q8",
    "attn_rows_q8",
    "kv_cache_write_i8",
    "kv_cache_write_k8v4",
    "inkling_moe_route",
    "inkling_moe_combine",
    "inkling_moe_gemv",
    "inkling_moe_gemm",
    "inkling_moe_decode",
    "inkling_loop_blend",
    "inkling_loop_big",
    "raon_moe_w4_decode",
    "raon_moe_w8_decode",
    "raon_situ_glu_interleaved",
    "raon_moe_sweep",
    "raon_route_bf16",
    "raon_combine_bf16",
    "raon_rda_value_scale",
    "raon_rda_scale_v",
    "raon_route_layout",
    "w2a16_skinny_gemm",
    "lut16_wmma_gemm",
    "lut16_stream_gemm",
    "lut16_gemv",
    "lut16_dequant",
    "w5_wmma_gemm",
    "w5_stream_gemm",
    "w5_gemv",
    "w5_dequant",
    "mxfp8_wmma_gemm",
    "mxfp8_wmma_gemm_cfg",
    "mxfp8_gemv",
    "mxfp8_dequant",
    "w8a16_dequant",
    "moe_w4a8_pair",
    "moe_w8a8_pair",
    "qsa_decode_i8",
    "qsa_decode_k8v4",
    "qsa_expand_indices",
    "qsa_prepare_bf16",
    "hc_combine_norm_bf16",
    "hc_combine_norm_inj_bf16",
    "hc_silu_bf16",
    "hc_gate_mix_bf16",
    "hc_combine_bf16",
    "grouped_gemma_rmsnorm_bf16",
    "npu_chain_epilogue_fused",
    "moe_gated_add_bf16",
    "inkling_loop_split",
    "inkling_pair_rms_norm",
    "inkling_blend_rms_norm",
    "mxfp4_moe_gemm",
    "mxfp4_moe_gemv",
    "gdp_decode_bf16",
    "lm_head_rescore_select_hip",
    "bf16_gemv_f32",
    "mistral5_sigmoid_routing",
    "gdp_gates",
    "gdn_chunk_fwd_k128_v64_c64_bf16",
    "fp8_mqa_logits",
    "fp8_paged_mqa_logits",
    "sparse_mqa_fp8",
    "moe_topk_sum_bf16",
    "moe_topk_sum_rmsnorm_bf16",
    "gdn_gated_rmsnorm_g64_bf16",
    "mamba_gated_rmsnorm_bf16",
    "rht2_bf16",
    "gdp_decode_fused_gates_bf16",
    "wide_residual_read_norm_bf16",
    "wide_residual_write_bf16",
    "wide_residual_write_read_norm_bf16",
    "wide_residual_write_read2_norm_bf16",
    "clamped_relu2_bf16",
    "gdp_chunk_fwd_u2_k128_v64_c64_bf16",
    "gdp_chunk_fwd_u3_k128_v64_c48_bf16",
    "fq4_w4a16_skinny_gemm",
    "fq4_w4a16_stream_gemm",
    "fq4_w4a8_wmma_gemm",
    "fq4_dequant",
    "suffix_cascade_propose",
    "suffix_corpus_ingest",
    "suffix_observe",
    "suffix_cascade_sync_logits",
)
# Added rows that share a name with frozen rows of their op, by (name, op,
# constraint, value): the moe_decode streaming kernel at the Qwen4-35B-A3B
# expert shapes (w13, w2) next to its frozen Qwen3.8-Flash-Next rows (K =
# 2560 / 640); the HC mix ops at Flash-Next's low rank 320 and on the final
# mixer (no injection rows).
LR = LEG.Range
ADDED_ROWS = (
    ("moe_gemm_bf16", "moe_gemm", "activation", "relu2_no_mul"),
    ("moe_gemm_bf16", "moe_gemm", "activation", "none"),
    ("moe_decode", "moe_i8_w8a16", "quant", "int8_w8a16"),
    ("moe_decode", "moe_u8_w8a16", "quant", "u8_w8a16"),
    ("moe_decode", "moe_relu2_bf16_decode", "activation", "relu2_no_mul"),
    ("moe_decode", "moe_relu2_bf16_decode", "activation", "none"),
    ("moe_decode", "moe_w4a16_decode", "k", (2048,)),
    ("moe_decode", "moe_w4a16_decode", "k", (512,)),
    ("moe_decode", "moe_w4a16_decode", "k", (2816,)),
    ("moe_decode", "moe_w4a16_decode", "k", (704,)),
    ("moe_decode", "moe_w4a16_decode", "tokens", LR(17, 48)),
    ("moe_decode", "moe_w4a16_decode", "tokens", LR(17, 48)),
    ("moe_decode", "moe_w4a16_decode", "k", (1536,)),
    ("moe_decode", "moe_w4a16_decode", {"k": (2560,), "group_size": (32,)}),
    ("moe_decode", "moe_w4a16_decode", {"k": (640,), "group_size": (32,)}),
    ("moe_decode", "moe_w4a16_decode", {"k": (2560,), "group_size": (64,)}),
    ("moe_decode", "moe_w4a16_decode", {"k": (640,), "group_size": (64,)}),
    ("attn_prefill_bf16", "attn_prefill", {"head_dim": 256, "gqa": 4, "kv_dtype": ("bf16", "int8")}),
    ("attn_prefill_bf16", "attn_prefill", {"head_dim": 512, "gqa": 4, "kv_dtype": ("bf16", "int8")}),
    ("attn_prefill_bf16", "attn_prefill", {"head_dim": 256, "gqa": 6, "kv_dtype": "k8v4"}),
    ("attn_prefill_bf16", "attn_prefill", {"head_dim": 256, "gqa": 8, "kv_dtype": "k8v4"}),
    ("attn_prefill_bf16", "attn_prefill", {"head_dim": 256, "gqa": 2, "kv_dtype": "k8v4"}),
    ("attn_prefill_bf16", "attn_prefill", {"head_dim": 512, "gqa": 8, "kv_dtype": "k8v4"}),
    ("attn_prefill_bf16", "attn_prefill", {"head_dim": 64, "gqa": 4, "kv_dtype": "k8v4"}),
    ("attn_prefill_bf16", "attn_prefill", {"head_dim": 128, "gqa": 4, "kv_dtype": "k8v4"}),
    ("attn_prefill_bf16", "attn_prefill", {"head_dim": 128, "gqa": 8, "kv_dtype": "k8v4"}),
    ("attn_prefill_bf16", "attn_prefill", {"head_dim": 128, "gqa": 16, "kv_dtype": "k8v4"}),
    ("attn_prefill_bf16", "attn_prefill", {"head_dim": 256, "gqa": 4, "kv_dtype": "k8v4"}),
    ("attn_prefill_bf16", "attn_prefill", {"head_dim": 512, "gqa": 4, "kv_dtype": "k8v4"}),
    ("attn_decode_bf16", "attn_decode", {"head_dim": 128, "gqa": 4, "kv_dtype": ("bf16", "int8")}),
    ("attn_decode_bf16", "attn_decode", {"head_dim": 256, "gqa": 4, "kv_dtype": ("bf16", "int8")}),
    ("attn_decode_bf16", "attn_decode", {"head_dim": 512, "gqa": 4, "kv_dtype": ("bf16", "int8")}),
    ("attn_decode_bf16", "attn_decode", {"head_dim": 256, "gqa": 2, "kv_dtype": "k8v4"}),
    ("attn_decode_bf16", "attn_decode", {"head_dim": 512, "gqa": 8, "kv_dtype": "k8v4"}),
    ("attn_decode_bf16", "attn_decode", {"head_dim": 256, "gqa": 8, "kv_dtype": "k8v4"}),
    ("attn_decode_bf16", "attn_decode", {"head_dim": 256, "gqa": 6, "kv_dtype": "k8v4"}),
    ("attn_decode_bf16", "attn_decode", {"head_dim": 64, "gqa": 4, "kv_dtype": "k8v4"}),
    ("attn_decode_bf16", "attn_decode", {"head_dim": 128, "gqa": 8, "kv_dtype": "k8v4"}),
    ("attn_decode_bf16", "attn_decode", {"head_dim": 128, "gqa": 16, "kv_dtype": "k8v4"}),
    ("attn_decode_bf16", "attn_decode", {"head_dim": 128, "gqa": 4, "kv_dtype": "k8v4"}),
    ("attn_decode_bf16", "attn_decode", {"head_dim": 256, "gqa": 4, "kv_dtype": "k8v4"}),
    ("attn_decode_bf16", "attn_decode", {"head_dim": 512, "gqa": 4, "kv_dtype": "k8v4"}),
    ("hc_prefill_mix_bf16", "hc_prefill_mix_bf16", "low_rank", (320,)),
    ("hc_prefill_mix_bf16", "hc_prefill_mix_bf16", "injection_out", (False,)),
    ("hc_dec_mix", "hc_dec_mix", "low_rank", (320,)),
    ("hc_dec_mix", "hc_dec_mix", "injection_out", (False,)),
)


def _match_constraint(got, want):
    if type(got) is type(want) and got == want:
        return True
    return (
        hasattr(got, "lo")
        and hasattr(want, "lo")
        and (got.lo, got.hi, got.multiple) == (want.lo, want.hi, want.multiple)
    )


def added_row(name, op, constraints):
    """The ADDED_ROWS entry of a row, or None."""
    for row in ADDED_ROWS:
        if row[:2] != (name, op):
            continue
        if len(row) == 3:
            if all(_match_constraint(constraints.get(k), v) for k, v in row[2].items()):
                return row
        else:
            if _match_constraint(constraints.get(row[2]), row[3]):
                return row
    return None


def is_added(name, op, constraints):
    """Whether a row of the current table was added after the freeze."""
    return name in ADDED or added_row(name, op, constraints) is not None


def _load_data_source():
    path = REPO / "csrc" / "registry" / "kernels.py"
    spec = importlib.util.spec_from_file_location("_registry_data_source", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses looks its module up there
    spec.loader.exec_module(mod)
    return mod


DATA = _load_data_source()


def enc(v):
    """kernels() as JSON-safe data, as tests/legacy/__init__.py encodes it."""
    if isinstance(v, strix.Range):
        return {"Range": [v.lo, v.hi, v.multiple]}
    if isinstance(v, tuple):
        return {"tuple": [enc(x) for x in v]}
    if isinstance(v, list):
        return [enc(x) for x in v]
    if isinstance(v, dict):
        return {k: enc(x) for k, x in v.items()}
    assert v is None or isinstance(v, (bool, int, float, str)), (type(v), v)
    return v


def leg_enc(v):
    if isinstance(v, LR):
        return {"Range": [v.lo, v.hi, v.multiple]}
    if isinstance(v, tuple):
        return {"tuple": [leg_enc(x) for x in v]}
    if isinstance(v, list):
        return [leg_enc(x) for x in v]
    if isinstance(v, dict):
        return {k: leg_enc(x) for k, x in v.items()}
    return v


def data_enc(v):
    if isinstance(v, DATA.Range):
        return {"Range": [v.lo, v.hi, v.multiple]}
    if isinstance(v, tuple):
        return {"tuple": [data_enc(x) for x in v]}
    if isinstance(v, dict):
        return {k: data_enc(x) for k, x in v.items()}
    return v


# -- the table ---------------------------------------------------------------------


def _norm_frozen_row(row):
    """Dc1bdc1 added group 16 to moe_gemm_w4a16; kW4SkinnyMaxRows=14 aligned w4a16 row bounds."""
    if row["op"] == "moe_gemm_w4a16" and row["constraints"].get("group_size") == (16, 32, 64, 128):
        row = copy.deepcopy(row)
        row["constraints"]["group_size"] = (32, 64, 128)
    elif row["op"] == "w4a16" and row["name"] == "w4a16_skinny_gemm":
        r = row["constraints"].get("rows")
        if hasattr(r, "lo") and (r.lo, r.hi, r.multiple) == (1, 14, None):
            row = copy.deepcopy(row)
            row["constraints"]["rows"] = strix.Range(1, 16)
            row["doc"] = row["doc"].replace("1-14 rows", "1-16 rows")
    elif row["op"] == "w4a16" and row["name"] == "w4a8_wmma_gemm":
        r = row["constraints"].get("rows")
        if hasattr(r, "lo") and (r.lo, r.hi, r.multiple) == (15, None, None):
            row = copy.deepcopy(row)
            row["constraints"]["rows"] = strix.Range(17, None)
    elif row["op"] == "fp8" and row["name"] == "fp8_skinny_gemm":
        row = copy.deepcopy(row)
        row["doc"] = row["doc"].replace(
            "decode to fp16 or bf16 lanes with shifts and masks, activations staged "
            "in their own dtype and dotted with v_dot2_f32_f16 / _bf16 (a bf16 "
            "activation never rounds through fp16). ",
            "decode to fp16 lanes with shifts and masks, activations staged as fp16. ",
        )
    return row


def test_kernels_equal_the_frozen_snapshot():
    # Text, not ==: True against 1, key order and tuple against list all count.
    table = strix.kernels()
    assert [k["name"] for k in table if k["name"] in ADDED] == list(ADDED)
    assert [added_row(k["name"], k["op"], k["constraints"]) for k in table
            if is_added(k["name"], k["op"], k["constraints"]) and k["name"] not in ADDED] == list(ADDED_ROWS)
    kept = [_norm_frozen_row(k) for k in table if not is_added(k["name"], k["op"], k["constraints"])]
    got = json.dumps(enc(kept), indent=1) + "\n"
    assert got == (legacy.DIR / "registry_snapshot.json").read_text()


def test_kernels_return_fresh_objects():
    first = strix.kernels()
    first[0]["constraints"]["hidden"] = -1
    first[0]["spec"]["x"] = 1
    first.pop()
    again = strix.kernels()
    assert len(again) == 99 + len(ADDED) + len(ADDED_ROWS) and again[0]["constraints"]["hidden"] == 128
    assert "x" not in again[0]["spec"]
    assert all(isinstance(v, strix.Range)
               for k in again for v in k["constraints"].values() if not isinstance(v, (bool, int, str, tuple)))


def test_ops_match_legacy():
    table = strix.kernels()
    added_on_existing_op = {"qsa_decode_i8", "qsa_decode_k8v4"}
    ops = {
        op: [name for name in names if name not in added_on_existing_op]
        for op, names in strix.ops().items()
        if not all(
            is_added(k["name"], k["op"], k["constraints"])
            for k in table
            if k["op"] == op
        )
    }
    assert all(name not in ADDED for names in ops.values() for name in names)  # new rows, new ops
    assert ops == LEG.ops()
    assert list(ops) == list(LEG.ops())


def test_data_source_is_not_shipped():
    package = Path(strix.__file__).parent
    assert not (package / "registry.py").exists() and not (package / "kernels.py").exists()


def test_public_names_come_from_c():
    for name in ("Range", "explain", "geometries", "kernels", "ops", "select", "selections"):
        assert getattr(strix, name) is getattr(strix._C, name)
    assert not hasattr(strix, "registry")


def _data_constraints(k):
    c = dict(k.constraints)
    if k.op == "moe_gemm_w4a16" and c.get("group_size") == (16, 32, 64, 128):
        c["group_size"] = (32, 64, 128)
    elif k.op == "w4a16" and k.name == "w4a16_skinny_gemm" and c.get("rows") == DATA.Range(1, 14):
        c["rows"] = DATA.Range(1, 16)
    elif k.op == "w4a16" and k.name == "w4a8_wmma_gemm" and c.get("rows") == DATA.Range(15, None):
        c["rows"] = DATA.Range(17, None)
    return data_enc(c)


def _data_doc(k):
    if k.op == "w4a16" and k.name == "w4a16_skinny_gemm":
        return k.doc.replace("1-14 rows", "1-16 rows")
    if k.op == "fp8" and k.name == "fp8_skinny_gemm":
        return k.doc.replace(
            "decode to fp16 or bf16 lanes with shifts and masks, activations staged "
            "in their own dtype and dotted with v_dot2_f32_f16 / _bf16 (a bf16 "
            "activation never rounds through fp16). ",
            "decode to fp16 lanes with shifts and masks, activations staged as fp16. ",
        )
    return k.doc


def test_data_source_is_the_frozen_table():
    data = [k for k in DATA.KERNELS if not is_added(k.name, k.op, k.constraints)]
    assert [(k.name, k.op, _data_doc(k)) for k in data] == [(k.name, k.op, k.doc) for k in LEG.KERNELS]
    assert [_data_constraints(k) for k in data] == [
        leg_enc(dict(k.constraints)) for k in LEG.KERNELS]
    assert [data_enc(dict(k.spec)) for k in data] == [leg_enc(dict(k.spec)) for k in LEG.KERNELS]


# -- the geometry grid ---------------------------------------------------------------

DTYPES = [torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn, torch.int8,
          torch.float64, torch.uint8]
EXTRA = [
    None, True, False, 0, 1, 2, -1, 1.0, 0.0, -0.0, 128.5, 2**40, 2**64, -(2**64), 10**30,
    "", "x", "torch.", "torch.nonexistent", "torch.cuda", "torch.float64", "torch.uint8",
    "bf16", "fp16", "fp32", "int8", "fp8_e4m3", "silu", "True", "1",
    *[f"torch.{n}" for n in ("bfloat16", "float16", "half", "float32", "float", "float8_e4m3fn", "int8")],
    *DTYPES,
]
ROWS_BY_OP = {}
for _k in LEG.KERNELS:
    ROWS_BY_OP.setdefault(_k.op, []).append(_k)
OPS = list(ROWS_BY_OP)


def _leg_range(v):
    return LR(v.lo, v.hi, v.multiple) if isinstance(v, DATA.Range) else v


# explain and select also probe around a frozen op's added rows (after its
# frozen rows, which keep their random draws).
GRID_ROWS_BY_OP = {op: list(rows) for op, rows in ROWS_BY_OP.items()}
for _k in DATA.KERNELS:
    if _k.op in ROWS_BY_OP and is_added(_k.name, _k.op, _k.constraints):
        GRID_ROWS_BY_OP[_k.op].append(
            LEG.Kernel(_k.name, _k.op, _k.doc, {n: _leg_range(v) for n, v in _k.constraints.items()},
                       dict(_k.spec)))


def with_added(explain):
    """A frozen registry's `explain` with the rows added since the freeze at
    their places in the table, as the host-side matcher in
    csrc/registry/kernels.py explains them."""

    def merged(op, **geometry):
        leg_geo = (
            {**geometry, "group_size": 32}
            if op == "moe_gemm_w4a16" and geometry.get("group_size") == 16
            else geometry
        )
        frozen = iter(explain(op, **leg_geo))
        out = []
        for k in DATA.KERNELS:
            if k.op != op:
                continue
            if is_added(k.name, k.op, k.constraints):
                reason = k.check(geometry)
                out.append({"name": k.name, "ok": reason is None, "reason": reason})
            else:
                row = dict(next(frozen))
                if op == "moe_gemm_w4a16" and row.get("reason"):
                    row["reason"] = row["reason"].replace(
                        "needs in (32, 64, 128)", "needs in (16, 32, 64, 128)"
                    )
                elif op == "w4a16" and k.name in ("w4a16_skinny_gemm", "w4a8_wmma_gemm"):
                    reason = k.check(geometry)
                    row = {"name": k.name, "ok": reason is None, "reason": reason}
                out.append(row)
        assert next(frozen, None) is None, op
        return out

    return merged


def atoms(want):
    """Values around one constraint: its own values, plus and minus one,
    bounds, multiples, and the same number as a bool / float."""
    out = []
    if isinstance(want, LR):
        for b in (want.lo, want.hi, want.multiple):
            if b is not None:
                out += [b, b - 1, b + 1, b * 2, b * 3 + 1]
        if want.multiple:
            out += [want.multiple * 5, want.multiple * 5 + 1]
    elif isinstance(want, tuple):
        for w in want:
            out += atoms(w)
    elif isinstance(want, bool):
        out += [want, not want, int(want), float(want), 1 - int(want)]
    elif isinstance(want, int):
        out += [want, want - 1, want + 1, float(want), bool(want) if want in (0, 1) else want * 2,
                str(want)]
    elif isinstance(want, str):
        out += [want, want + "x", want.upper(), want[:-1]]
    else:
        out += [want, 0, ""]
    return out


def satisfying(want):
    """One value that satisfies a constraint."""
    if isinstance(want, tuple):
        return satisfying(want[0])
    if isinstance(want, LR):
        v = want.lo if want.lo is not None else (want.hi if want.hi is not None else 1)
        if want.multiple and v % want.multiple:
            v += want.multiple - v % want.multiple
        return v
    return want


def pool(want):
    seen, out = set(), []
    for v in atoms(want) + EXTRA:
        key = (type(v), repr(v))
        if key not in seen:
            seen.add(key)
            out.append(v)
    return out


def grid(op, rng):
    """Geometries around the rows of `op`: each row's satisfying geometry, with
    one key dropped or changed at a time, then random mixes."""
    rows = GRID_ROWS_BY_OP.get(op, [])
    out = [{}]
    for row in rows:
        base = {k: satisfying(w) for k, w in row.constraints.items()}
        out += [base, {**base, "unrelated": 3}]
        for key, want in row.constraints.items():
            out.append({k: v for k, v in base.items() if k != key})
            out += [{**base, key: v} for v in pool(want)]
        keys = list(row.constraints)
        for _ in range(60):
            g = dict(base)
            for key in keys:
                if rng.random() < 0.3:
                    g[key] = rng.choice(pool(row.constraints[key]))
            if rng.random() < 0.1:
                g.pop(rng.choice(keys), None)
            out.append(g)
    return out


def same(a, b):
    """Equal and spelled the same way (True is not 1)."""
    return a == b and repr(a) == repr(b)


@pytest.mark.parametrize("op", OPS + ["no_such_op"])
def test_explain_matches_legacy(op):
    rng = random.Random(f"explain:{op}")
    data_rows = [k for k in DATA.KERNELS if k.op == op]
    for g in grid(op, rng):
        want = with_added(LEG.explain)(op, **g)
        got = strix.explain(op, **g)
        assert same(got, want), (op, g)
        # the host-side copy in kernels.py gives the same reasons
        assert [k.check(g) for k in data_rows] == [r["reason"] for r in want], (op, g)


@pytest.fixture
def fresh_legacy_registry():
    """A fresh frozen registry (empty selection log) for one test; the shared
    copy, which the frozen strix package imported, comes back afterwards."""
    qual = f"{legacy.__name__}.registry"
    keep, keep_sys = legacy._modules.get("registry"), sys.modules.get(qual)
    try:
        yield legacy.load("registry", fresh=True)
    finally:
        for table, value in ((legacy._modules, keep), (sys.modules, keep_sys)):
            if value is None:
                table.pop("registry" if table is legacy._modules else qual, None)
            else:
                table["registry" if table is legacy._modules else qual] = value


@pytest.mark.parametrize("op", OPS + ["no_such_op"])
def test_select_and_log_match_legacy(op, fresh_legacy_registry):
    leg = fresh_legacy_registry
    leg.explain = with_added(leg.explain)  # its select reads the module's explain
    rng = random.Random(f"select:{op}")
    # `_probe` keeps these records apart from any other test's.
    for g in grid(op, rng):
        g = {**g, "_probe": True}
        assert strix.select(op, **g) == leg.select(op, **g), (op, g)
    mine = [s for s in strix.selections() if s["op"] == op and "_probe" in s["query"]]
    theirs = leg.selections()
    assert [(s["op"], tuple(s["query"].items())) for s in mine] == [
        (s["op"], tuple(s["query"].items())) for s in theirs]
    assert len(mine) == len(theirs)
    for a, b in zip(mine, theirs):
        assert same(a, b)  # op, query (first-seen spelling), kernel, reason, count


def decode_geometry():
    """A geometry the first attn_decode row takes."""
    return {k: satisfying(w) for k, w in ROWS_BY_OP["attn_decode"][0].constraints.items()}


def test_select_log_merges_what_python_merges():
    before = len([s for s in strix.selections() if "_merge" in s["query"]])
    g = decode_geometry()
    for v in (True, 1, 1.0):
        assert strix.select("attn_decode", **g, _merge=v)
    assert strix.select("attn_decode", **g, _merge=2) is not None
    rows = [s for s in strix.selections() if "_merge" in s["query"]]
    assert len(rows) == before + 2
    first = [s for s in rows if s["count"] == 3][-1]
    assert repr(first["query"]["_merge"]) == "True" and first["kernel"] is not None
    assert first["query"] == dict(sorted(first["query"].items()))


def test_select_log_is_threadsafe():
    errs = []
    g = decode_geometry()

    def work(i):
        try:
            for n in range(400):
                strix.select("attn_decode", **g, _thr=n % 5)
        except Exception as e:  # pragma: no cover
            errs.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs
    rows = [s for s in strix.selections() if "_thr" in s["query"]]
    assert sorted((s["query"]["_thr"], s["count"]) for s in rows) == [(i, 640) for i in range(5)]


def key_universe(op):
    return sorted({k for row in ROWS_BY_OP.get(op, []) for k in row.constraints} | {"nope"})


@pytest.mark.parametrize("op", OPS + ["no_such_op"])
def test_geometries_match_legacy(op):
    rng = random.Random(f"geometries:{op}")
    universe = key_universe(op)
    rows = ROWS_BY_OP.get(op, [])
    for _ in range(250):
        keys = rng.sample(universe, rng.randint(0, min(3, len(universe))))
        where = {}
        if rows and rng.random() < 0.7:
            row = rng.choice(rows)
            for key in rng.sample(list(row.constraints), rng.randint(0, min(2, len(row.constraints)))):
                where[key] = rng.choice(pool(row.constraints[key]))
        if rng.random() < 0.1:
            where["nope"] = 1
        want = LEG.geometries(op, *keys, **where)
        got = strix.geometries(op, *keys, **where)
        if op == "moe_gemm_w4a16" and where.get("group_size") == 16:
            want = LEG.geometries(op, *keys, **{**where, "group_size": 32})
            if "group_size" in keys:
                gi = keys.index("group_size")
                want = {(*t[:gi], 16, *t[gi + 1:]) for t in want}
        elif op == "moe_gemm_w4a16" and "group_size" in keys:
            # dc1bdc1 expanded moe_gemm_w4a16 group_size from (32,64,128) to (16,32,64,128).
            gi = keys.index("group_size")
            want = want | {(*t[:gi], 16, *t[gi + 1:]) for t in want if t[gi] == 32}
        elif op in ("attn_prefill", "attn_decode", "moe_gemm", "qsa_decode"):
            assert want <= got
            want = DATA.geometries(op, *keys, **where)
        assert got == want and sorted(map(repr, got)) == sorted(map(repr, want)), (op, keys, where)
        assert isinstance(got, set)
        if not (
            (op == "moe_gemm_w4a16" and "group_size" in keys)
            or op in ("attn_prefill", "attn_decode", "moe_gemm", "qsa_decode")
        ):
            assert DATA.geometries(op, *keys, **where) == want
        else:
            assert DATA.geometries(op, *keys, **where) == got


def test_attention_points_are_the_documented_ones():
    pts = strix.geometries("attn_prefill", "head_dim", "gqa")
    assert (128, 8) in pts and (512, 8) in pts and (256, 4) in pts and (512, 4) in pts and len(pts) == 10


def test_dtype_spellings_match_legacy():
    base = {"hidden": 128}  # first row of rms_norm_gated: dtype is the next constraint
    names = [n for n in dir(torch) if isinstance(getattr(torch, n, None), torch.dtype)]
    assert {"float", "half", "bfloat16", "float8_e4m3fn", "int8"} <= set(names)
    for n in names:
        for v in (f"torch.{n}", getattr(torch, n)):
            want = LEG.explain("rms_norm_gated", **base, dtype=v)
            assert same(strix.explain("rms_norm_gated", **base, dtype=v), want), v
    # every torch attribute, not just dtypes: torch.<anything> is a string to the legacy code
    # (The legacy code raises TypeError for an unhashable attribute such as
    # torch.__all__; the C++ one has no such case, it just is not a dtype.)
    for n in dir(torch):
        v = f"torch.{n}"
        try:
            want = LEG.explain("rms_norm_gated", **base, dtype=v)
        except TypeError:
            assert strix.explain("rms_norm_gated", **base, dtype=v)[0]["ok"] is False
            continue
        assert same(strix.explain("rms_norm_gated", **base, dtype=v), want), v
    assert strix.select("moe_gemm", silu_mul=True, dtype=torch.bfloat16, weight_dtype="torch.bfloat16",
                        quant="none", activation="silu") == "moe_gemm_bf16"


def test_unsupported_geometry_values_raise():
    for bad in ([1], (1, 2), {}, object(), b"x", 1j):
        with pytest.raises(TypeError, match="dtype"):
            strix.select("moe_gemm", dtype=bad)
        with pytest.raises(TypeError):
            strix.explain("moe_gemm", dtype=bad)
    with pytest.raises(TypeError):
        strix.geometries("attn_prefill", "head_dim", gqa=[1])


# -- Range -----------------------------------------------------------------------------

BOUNDS = [None, -3, 0, 1, 7, 128, 4096]
PROBES = [None, True, False, 0, 1, -1, 6, 7, 8, 14, 127, 128, 129, 256, 4096, 4097, 2**40, 2**64,
          -(2**64), 3.0, 128.0, "128", [128]]


def all_ranges():
    seen = {(r.lo, r.hi, r.multiple) for k in LEG.KERNELS
            for w in k.constraints.values()
            for r in (w if isinstance(w, tuple) else (w,)) if isinstance(r, LR)}
    seen |= {(lo, hi, m) for lo in BOUNDS for hi in BOUNDS for m in (None, 1, 7, 128, -7)}
    return sorted(seen, key=repr)


def test_range_matches_legacy_dataclass():
    ranges = all_ranges()
    assert len(ranges) > 200
    for lo, hi, m in ranges:
        a, b = strix.Range(lo, hi, m), LR(lo, hi, m)
        assert (a.lo, a.hi, a.multiple) == (lo, hi, m)
        assert str(a) == str(b) and repr(a) == repr(b)
        for p in PROBES:
            assert a.covers(p) is b.covers(p), (lo, hi, m, p)
    assert strix.Range() == strix.Range(None, None, None) and str(strix.Range()) == "any"
    assert strix.Range(lo=6) == strix.Range(6) and strix.Range(hi=8) != strix.Range(8)
    assert strix.Range(lo=128, multiple=128).covers(256) and not strix.Range(lo=128, multiple=128).covers(129)


def test_range_is_frozen_and_hashable():
    r = strix.Range(lo=1, hi=2, multiple=3)
    for attr in ("lo", "hi", "multiple", "other"):
        with pytest.raises(AttributeError):
            setattr(r, attr, 5)
    assert hash(r) == hash(strix.Range(1, 2, 3)) and hash(r) != hash(strix.Range(1, 2, 4))
    assert {r, strix.Range(1, 2, 3), strix.Range(1, 2)} == {r, strix.Range(1, 2)}
    assert r != (1, 2, 3) and r != LR(1, 2, 3) and (r == 3) is False
    assert pickle.loads(pickle.dumps(r)) == r and copy.deepcopy(r) == r and copy.copy(r) == r
    assert strix.Range.__match_args__ == ("lo", "hi", "multiple")
    match r:
        case strix.Range(lo=1, hi=hi):
            assert hi == 2
        case _:
            raise AssertionError("no match")


def test_range_modulo_by_zero_raises_like_python():
    assert strix.Range(multiple=0).covers(True) is False  # a bool is never in range
    assert strix.Range(lo=10, multiple=0).covers(5) is False  # lo fails first
    with pytest.raises(ZeroDivisionError):
        strix.Range(multiple=0).covers(5)
    with pytest.raises(ZeroDivisionError):
        LR(multiple=0).covers(5)
