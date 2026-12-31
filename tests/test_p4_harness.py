# SPDX-License-Identifier: GPL-3.0-only
"""The P4 parity harness (tests/p4_parity.py) and microbench
(bench/kernels/p4_bench.py) on the CPU: `compare`, the tile layout, the
weight builders, the case catalogue against the frozen kernels, every
point's inputs and cost, the bench's self-test. The GPU parity checks at the
end (frozen Triton against the live launcher and the HIP siblings) skip
without a GPU."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
import torch

import p4_parity as P

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------- compare


def test_compare_bitwise():
    a = torch.randn(64, 32).to(torch.bfloat16)
    assert P.compare(a, a.clone()).ok
    b = a.clone()
    b.view(torch.int16)[3, 5] ^= 1  # one ulp
    r = P.compare(a, b)
    assert not r.ok and r.mismatches == 1 and r.worst == (3, 5)
    assert r.max_abs > 0 and "1/2048 mismatched" in str(r)
    assert P.compare(a, b, P.Tol(rtol=2.0**-6)).ok


def test_compare_nan_mask_and_errors():
    a = torch.tensor([1.0, float("nan"), 3.0])
    assert P.compare(a, a.clone()).ok  # same NaN bits
    b = torch.tensor([1.0, float("nan"), 4.0])
    assert P.compare(a, b).mismatches == 1
    assert P.compare(a, b, mask=torch.tensor([True, True, False])).ok
    assert P.compare(a, b, P.Tol(atol=0.5)).mismatches == 1
    assert P.compare(a, b, P.Tol(atol=1.0)).ok
    c = torch.tensor([1.0, 2.0, 3.0])
    assert P.compare(a, c, P.Tol(atol=10.0)).mismatches == 1  # NaN against a number
    with pytest.raises(ValueError, match="shape"):
        P.compare(a, a[:2])
    with pytest.raises(ValueError, match="dtype"):
        P.compare(a, a.double())


def test_compare_ints_and_rms_floor():
    ids = torch.tensor([[1, 2], [3, -1]], dtype=torch.int32)
    got = ids.clone()
    got[1, 1] = 7
    r = P.compare(ids, got)
    assert r.mismatches == 1 and r.worst == (1, 1) and r.max_abs == 8.0
    ref = torch.tensor([100.0, 0.0])
    near = torch.tensor([100.0, 0.5])
    assert not P.compare(ref, near, P.Tol(rtol=0.01)).ok  # 0.5 against a zero
    assert P.compare(ref, near, P.Tol(atol_rms=0.01)).ok  # 1 % of rms (70.7)


def test_tol_parse():
    assert P.Tol.parse("bitwise").bitwise
    t = P.Tol.parse("0,0.01,0.001")
    assert (t.atol, t.rtol, t.atol_rms) == (0.0, 0.01, 0.001) and not t.bitwise


# ----------------------------------------------------------- layout, weights


@pytest.mark.parametrize(
    "tokens,tile,max_ctas",
    [(1, 16, 8), (8, 16, 64), (16, 16, 128), (64, 16, 152), (128, 16, 184), (384, 32, 220),
     (512, 64, 190), (2048, 128, 255), (8192, 256, 383)],
)
def test_expert_plan(tokens, tile, max_ctas):
    plan = P.expert_plan(tokens, 8, 128)
    assert (plan.tile, plan.max_ctas) == (tile, max_ctas)


@pytest.mark.parametrize("tokens,experts,share", [(1, 128, 0.0), (8, 128, 0.5), (64, 16, 0.3),
                                                  (300, 128, 0.0), (1024, 128, 0.2)])
def test_tile_layout(tokens, experts, share):
    gen = torch.Generator().manual_seed(tokens)
    topk = 8
    ids = P.route_ids(tokens, experts, topk, gen, share)
    assert all(len(set(r.tolist())) == topk for r in ids)
    plan = P.expert_plan(tokens, topk, 128)
    w = torch.rand(tokens * topk, generator=gen)
    lay = P.tile_layout(ids, experts, plan, w)
    mc, tile = plan.max_ctas, plan.tile
    num_tiles = int(lay.tiles[2 * mc])
    assert num_tiles <= mc and int(lay.tiles[2 * mc + 2]) == tokens * topk
    assert int(lay.tiles[2 * mc + 1]) == num_tiles * tile
    for slot in range(tokens * topk):
        dst = int(lay.src2dst[slot])
        t = dst // tile
        assert t < num_tiles and int(lay.tiles[t]) == int(ids.reshape(-1)[slot])
        assert dst < int(lay.tiles[mc + t]) <= (t + 1) * tile
        assert int(lay.row_token[dst]) == slot // topk and float(lay.gammas[dst]) == float(w[slot])
    assert sorted(lay.rows.tolist()) == sorted(lay.src2dst.tolist())
    assert int(lay.valid.sum()) == tokens * topk
    # Experts in order, an expert's rows in token order.
    experts_by_tile = lay.tiles[:num_tiles].tolist()
    assert experts_by_tile == sorted(experts_by_tile)


def test_tile_layout_refuses_overflow():
    ids = torch.arange(64, dtype=torch.int32).reshape(8, 8)  # 64 experts, one row each
    with pytest.raises(ValueError, match="exceed"):
        P.tile_layout(ids, 64, P.Plan(16, 8))


def test_pretile_nvfp4_layout():
    n, kh = 256, 64  # K = 128: two 64-column steps
    w = torch.arange(n * kh, dtype=torch.int32).remainder(251).to(torch.uint8).reshape(n, kh)
    s = torch.arange(n * kh // 8, dtype=torch.int32).remainder(97).to(torch.uint8).reshape(n, kh // 8)
    tw, ts = P.pretile_nvfp4(w, s.view(torch.float8_e4m3fn))
    flat_w, flat_s = tw.reshape(-1), ts.view(torch.uint8).reshape(-1)
    for row, byte in [(0, 0), (5, 33), (130, 7), (255, 63)]:
        pos = ((row // 128) * (kh // 32) + byte // 32) * 128 * 32 + (row % 128) * 32 + byte % 32
        assert flat_w[pos] == w[row, byte]
        g = byte // 8
        spos = ((row // 128) * (kh // 32) + g // 4) * 128 * 4 + (row % 128) * 4 + g % 4
        assert flat_s[spos] == s[row, g]


def test_weight_builders():
    gen = torch.Generator().manual_seed(0)
    codes = P.e4m3_codes((4096,), gen).view(torch.float8_e4m3fn).float()
    assert torch.isfinite(codes).all() and codes.abs().max() < 2
    w, s = P.mxfp8_experts(2, 128, 256, gen)
    assert w.dtype == torch.float8_e4m3fn and s.shape == (2, 128, 8)
    assert 120 <= int(s.min()) and int(s.max()) <= 126
    w, s, amax, den = P.nvfp4_experts(2, 128, 256, gen)
    assert w.shape == (2, 128, 128) and s.shape == (2, 128, 16) and amax.shape == (2,)
    assert torch.isfinite(s.float()).all() and float(den) == 2688.0


# ------------------------------------------------------------- catalogue


def test_catalogue_covers_every_kernel():
    for c in P.CASES.values():
        assert (ROOT / "python" / "strix_vllm" / f"{c.module.replace('.', '/')}.py").is_file(), c.name
        assert c.kernels, c.name
        assert c.points and c.cost is not None and c.calls_per_token


def _vllm_ok() -> bool:
    try:
        import vllm.model_executor.layers.mamba.mamba_utils  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


@pytest.mark.parametrize(
    "name,point", [(c, p) for c in P.CASES for p in P.CASES[c].points])
def test_points_build(name, point):
    if name == "gdn_recoverssm_commit" and not _vllm_ok():
        pytest.skip("the commit builder reads vLLM's conv state layout")
    inp = P.build_inputs(name, point, seed=1)
    again = P.build_inputs(name, point, seed=1)
    def raw(t):
        return t.contiguous().reshape(-1).view(torch.uint8)

    for k, v in inp.items():
        if isinstance(v, torch.Tensor):
            assert torch.equal(raw(v), raw(again[k])), f"{k} differs for one seed"
    cost = P.CASES[name].cost(inp)
    assert cost.bytes > 0


def test_model_constants_match_configs():
    env_models = os.environ.get("MODELS")
    roots = [Path(env_models)] if env_models else []
    roots.append(Path("/models"))

    def cfg(name):
        for r in roots:
            f = r / name / "config.json"
            if f.exists():
                c = json.loads(f.read_text())
                return c.get("text_config", c), c
        return None, None

    raon, raon_full = cfg("Raon-1-mini")
    ink, _ = cfg("Inkling-2-Mini")
    if raon is None or ink is None:
        pytest.skip("checkpoints not mounted")
    assert P.RAON["hidden"] == raon["hidden_size"]
    assert P.RAON["experts"] == raon["num_experts"]
    assert P.RAON["topk"] == raon["num_experts_per_token"]
    assert P.RAON["inter"] == raon["moe_intermediate_size"]
    assert P.RAON["w13_n"] == 2 * raon["moe_intermediate_size"]
    assert P.RAON["rda_heads"] == raon_full["rda_config"]["num_heads"]
    assert P.RAON["rda_layers"] == len(raon_full["rda_config"]["rda_layers"])
    assert P.RAON["moe_layers"] == raon["num_hidden_layers"] - raon["first_k_dense_replace"]
    assert P.INKLING["hidden"] == ink["hidden_size"]
    assert P.INKLING["experts"] == ink["n_routed_experts"]
    assert P.INKLING["topk"] == ink["num_experts_per_tok"]
    assert P.INKLING["inter"] == ink["intermediate_size"]
    loop = ink["loop_config"]
    core = loop["core_end"] - loop["core_start"]
    visits = ink["num_hidden_layers"] + (loop["num_passes"] - 1) * core
    assert P.INKLING["nvfp4_visits"] + P.INKLING["mxfp8_visits"] == visits
    assert P.INKLING["loop_blend_calls"] == (loop["num_passes"] - 1) * core
    assert P.INKLING["loop_rank"] == loop["gate_rank"]


# -------------------------------------------------------------- the bench


def test_bench_self_test():
    spec = importlib.util.spec_from_file_location("p4_bench", ROOT / "bench/kernels/p4_bench.py")
    bench = importlib.util.module_from_spec(spec)
    sys.modules["p4_bench"] = bench  # dataclasses look their module up
    spec.loader.exec_module(bench)
    assert bench.self_test() == 0


def test_cli_list(capsys):
    assert P.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "raon_expert_gemv" in out and "hip: raon_moe_mxfp8_decode" in out


# ------------------------------------------------------------- GPU parity
# Frozen Triton against the live launcher (bitwise or the case's stated
# tolerance) at each case's first point, and each HIP sibling at a point it
# takes. The CLI runs every point.

_FIRST = [(c, next(iter(P.CASES[c].points))) for c in P.CASES]
_HIP = [
    ("raon_expert_gemv", "w13-t1", "hip:raon_moe_mxfp8_decode"),
    ("raon_expert_gemv", "w2-t4", "hip:raon_moe_mxfp8_decode"),
    ("nvfp4_gemv_tile", "w13-t4", "hip:nvfp4_moe_gemv"),
    ("nvfp4_bmm", "w13-t512-tile64", "hip:nvfp4_moe_wmma"),
    ("mxfp8_bmm", "w2-t512-tile64", "hip:mxfp8_moe_wmma"),
    ("gdn_recoverssm_verify", "qwen3.6-b4-w8", "hip:gdn_recoverssm_verify_bf16"),
    # P4 T1 / T1b
    ("inkling_route_fused", "gather-t4", "hip:inkling_moe_route"),
    ("inkling_scatter", "copy-t384", "hip:inkling_moe_route"),
    ("nvfp4_gemv_tile", "w2-t8", "hip:inkling_moe_gemv"),
    ("mxfp8_gemv", "w13-t4", "hip:inkling_moe_gemv"),
    ("nvfp4_bmm", "w13-t256", "hip:inkling_moe_gemm"),
    ("mxfp8_bmm", "w2-t128", "hip:inkling_moe_gemm"),
    ("inkling_loop_unfused", "s3-t1", "hip:inkling_loop_split"),
    ("inkling_loop_unfused", "s1-t2", "hip:inkling_loop_split"),
    ("inkling_loop_unfused", "s3-t16", "hip:inkling_loop_blend"),
    ("inkling_loop_unfused", "s1-t64", "hip:inkling_loop_blend"),
    ("inkling_loop_unfused", "s3-t192", "hip:inkling_loop_big"),
    ("inkling_loop_unfused", "s1-t2048", "hip:inkling_loop_big"),
    # P4 T2 (Raon MoE in HIP): route, combine and the RDA scales bit for bit,
    # the sweep experts at the GEMV's reorder tolerance.
    ("raon_route", "t1", "hip:raon_route_bf16"),
    ("raon_route", "t16", "hip:raon_route_bf16"),
    ("raon_route", "t64", "hip:raon_route_bf16"),
    ("raon_combine", "t1", "hip:raon_combine_bf16"),
    ("raon_combine", "t64", "hip:raon_combine_bf16"),
    ("raon_combine", "layout-t512", "hip:raon_combine_bf16"),
    ("rda_value_scale", "t1", "hip:raon_rda_value_scale"),
    ("rda_value_scale", "t2048", "hip:raon_rda_value_scale"),
    ("rda_scale_v", "t4", "hip:raon_rda_scale_v"),
    ("raon_expert_gemv", "w13-t1", "hip:raon_moe_sweep"),
    ("raon_expert_gemv", "w2-t1", "hip:raon_moe_sweep"),
    ("raon_expert_gemv", "w13-t4", "hip:raon_moe_sweep"),
    ("raon_expert_gemv", "w13-t1", "hip:raon_moe_sweep_k40"),
    ("raon_expert_gemv", "w13-t16", "hip:raon_moe_sweep"),
    ("raon_verify_grouped", "w13-r1x4", "hip:raon_moe_sweep"),
    ("raon_verify_grouped", "w13-r8x4", "hip:raon_moe_sweep_grouped"),
    ("raon_verify_grouped", "w13-r16x4", "hip:raon_moe_sweep_grouped"),
    ("raon_verify_grouped", "w2-r16x4", "hip:raon_moe_sweep"),
    ("raon_verify_grouped", "w13-r16x4", "hip:raon_moe_sweep_k40"),
]


@P.requires_gpu
@pytest.mark.parametrize("name,point", _FIRST)
def test_gpu_live_parity(name, point):
    P.assert_parity(name, point, "live")


@P.requires_gpu
@pytest.mark.parametrize("name,point,candidate", _HIP)
def test_gpu_hip_siblings(name, point, candidate):
    P.assert_parity(name, point, candidate)
