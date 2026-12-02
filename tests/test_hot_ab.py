# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only: hot_ab_util.py (recipe mapping, statistics, session comparison)
and the syntax of the hot_candidates files."""

import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "model"))
import hot_ab_util as util  # noqa: E402

CANDIDATES = sorted(
    p for p in (ROOT / "bench" / "model" / "hot_candidates").glob("*.py")
    if not p.name.startswith("_")
)
TARGET = "bench-inkling-2-mini"


def test_recipe_kwargs():
    kwargs, env = util.recipe_llm_kwargs(TARGET, {})
    assert kwargs["model"] == "/models/Inkling-2-Mini"
    assert kwargs["kv_cache_dtype"] == "int8_per_token_head"
    assert kwargs["max_model_len"] == 32768
    assert kwargs["max_num_seqs"] == 4
    assert kwargs["max_num_batched_tokens"] == 8192
    assert kwargs["gpu_memory_utilization"] == pytest.approx(0.80)
    assert kwargs["speculative_config"]["method"] == "dspark"
    assert env["STRIX_INKLING2_W4"] == "1"
    assert "STRIX_DISABLE" not in env  # empty values are dropped


def test_recipe_overrides():
    kwargs, env = util.recipe_llm_kwargs(
        TARGET + ":KV=auto,NO_SPEC=1,MAX_MODEL_LEN=40960,STRIX_INKLING2_W4=0", {}
    )
    assert "kv_cache_dtype" not in kwargs
    assert "speculative_config" not in kwargs
    assert kwargs["max_model_len"] == 40960
    assert env["STRIX_INKLING2_W4"] == "0"
    assert "KV" not in env and "NO_SPEC" not in env
    kwargs, _ = util.recipe_llm_kwargs(TARGET + ":KV=bfloat16", {})
    assert kwargs["kv_cache_dtype"] == "bfloat16"


def test_recipe_mtp_replaces_speculative_config():
    kwargs, env = util.recipe_llm_kwargs(TARGET + ":MTP=3", {})
    assert kwargs["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 3}
    assert env["MTP"] == "3"
    kwargs, _ = util.recipe_llm_kwargs(TARGET + ":MTP=0", {})
    assert kwargs["speculative_config"]["method"] == "dspark"


def test_recipe_base_env_and_ignored_flags():
    kwargs, _ = util.recipe_llm_kwargs(TARGET, {"GPU_UTIL": "0.6", "MAX_NUM_SEQS": "2"})
    assert kwargs["gpu_memory_utilization"] == pytest.approx(0.6)
    assert kwargs["max_num_seqs"] == 2
    ignored = util.recipe_ignored_flags(TARGET)
    assert "--tool-call-parser=inkling" in ignored
    assert not any(f.startswith("--speculative-config") for f in ignored)


def test_first_divergence():
    assert util.first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert util.first_divergence([1, 2, 3], [1, 9, 3]) == 1
    assert util.first_divergence([1, 2, 3], [1, 2]) == 2
    assert util.first_divergence([], [5]) == 0
    assert util.first_divergence([], []) is None


def test_paired_stats_identical():
    a = [10.0, 11.0, 9.5, 10.5, 10.2]
    s = util.paired_stats(a, list(a))
    assert s["n"] == 5
    assert s["rel_diff_mean"] == 0
    assert s["ci95_t"][0] <= 0 <= s["ci95_t"][1]
    assert s["ci95_boot"][0] <= 0 <= s["ci95_boot"][1]
    assert s["significant"] is False


def test_paired_stats_shift():
    a = [10.0, 11.0, 9.5, 10.5, 10.2, 9.9]
    b = [1.1 * x * (1 + 0.002 * (-1) ** i) for i, x in enumerate(a)]
    s = util.paired_stats(a, b)
    assert s["rel_diff_mean"] == pytest.approx(0.1, abs=0.01)
    assert s["significant"] is True
    assert s["ci95_t"][0] > 0.09 and s["ci95_boot"][0] > 0.09
    assert s["ci95_halfwidth"] == pytest.approx((s["ci95_t"][1] - s["ci95_t"][0]) / 2)
    assert util.paired_stats(a, b) == s  # seeded


def test_paired_stats_short():
    s = util.paired_stats([1.0], [2.0])
    assert s["n"] == 1 and s["ci95_t"] is None and s["ci95_boot"] is None
    assert s["rel_diff_mean"] == 1.0


def test_spread_stats():
    s = util.spread_stats([1.0, 2.0, 3.0])
    assert (s["n"], s["median"], s["mean"], s["min"], s["max"]) == (3, 2.0, 2.0, 1.0, 3.0)
    assert s["range_rel"] == 1.0
    assert s["cv"] == pytest.approx(0.5)
    assert util.spread_stats([4.0])["cv"] is None


def _rounds(arms: dict[str, float], n: int = 5) -> list[dict]:
    return [
        {"round": i, "arm": arm, "metrics": {"decode_tok_s_b1_ctx2048": f * (1 + 0.01 * i),
                                             "prefill_s_2048": 1.0 + 0.01 * i}}
        for i in range(n)
        for arm, f in arms.items()
    ]


def test_summarize_shape():
    rounds = _rounds({"baseline": 50.0, "fast": 55.0})
    rounds.append({"round": 9, "arm": "fast", "metrics": {"decode_tok_s_b1_ctx2048": 1.0}})
    out = util.summarize(rounds)
    assert set(out) == {"arms", "paired"}
    assert set(out["arms"]) == {"baseline", "fast"}
    assert out["arms"]["baseline"]["prefill_s_2048"]["n"] == 5
    assert set(out["paired"]) == {"fast"}
    p = out["paired"]["fast"]["decode_tok_s_b1_ctx2048"]
    assert p["n"] == 5  # round 9 has no baseline
    assert p["rel_diff_mean"] == pytest.approx(0.1)
    assert out["paired"]["fast"]["prefill_s_2048"]["rel_diff_mean"] == 0


def test_write_results_and_sessions(tmp_path):
    files = []
    for k, scale in enumerate([1.0, 1.02, 0.99]):
        rounds = _rounds({"baseline": 50.0 * scale})
        path = tmp_path / f"s{k}.json"
        util.write_results(
            str(path), {"recipe": TARGET}, "strix-vllm:test", {"baseline": {}},
            rounds, util.summarize(rounds), extra={"note": "x"},
        )
        files.append(str(path))
    data = json.loads(Path(files[0]).read_text())
    assert list(data)[:5] == ["settings", "image", "arms", "rounds", "summary"]
    assert data["note"] == "x"
    res = util.compare_sessions(files)
    m = res["metrics"]["decode_tok_s_b1_ctx2048"]
    assert m["session_medians"][0] == pytest.approx(50.0 * 1.02)
    assert m["pairwise_abs_rel_max"] == pytest.approx(0.03 / 1.02)
    assert m["pairwise_abs_rel_mean"] <= m["pairwise_abs_rel_max"]
    assert m["spread"]["n"] == 3
    assert res["metrics"]["prefill_s_2048"]["pairwise_abs_rel_max"] == 0


def test_sessions_cli(tmp_path, capsys, monkeypatch):
    files = []
    for k in range(2):
        rounds = _rounds({"baseline": 50.0 + k})
        path = tmp_path / f"s{k}.json"
        util.write_results(str(path), {}, None, {}, rounds, util.summarize(rounds))
        files.append(str(path))
    rounds = _rounds({"baseline": 50.0, "aa": 50.0})
    aa = tmp_path / "aa.json"
    util.write_results(str(aa), {}, None, {}, rounds, util.summarize(rounds))
    out = tmp_path / "out.json"
    monkeypatch.setattr(
        sys, "argv",
        ["hot_ab_util.py", "sessions", *files, "--in-process", str(aa), "--json", str(out)],
    )
    assert util.main() == 0
    assert "decode_tok_s_b1_ctx2048" in capsys.readouterr().out
    res = json.loads(out.read_text())
    assert res["in_process"]["prefill_s_2048"]["rel_diff_mean"] == 0
    assert res["in_process_arm"] == "aa"


@pytest.mark.parametrize("path", CANDIDATES, ids=lambda p: p.stem)
def test_candidate_defines_patch(path):
    tree = ast.parse(path.read_text())
    defined = {
        n.name for n in tree.body if isinstance(n, ast.FunctionDef)
    } | {
        t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
        if isinstance(t, ast.Name)
    }
    assert "patch" in defined
    assert ast.get_docstring(tree)


def test_expected_candidates():
    assert {p.stem for p in CANDIDATES} >= {
        "noop", "launch_presweep", "launch_slow", "verify_noop", "verify_waves_half",
        "verify_waves_double", "verify_cap128", "verify_single",
    }


def _stub_engine(monkeypatch):
    """Fake hot_swap_ext, vllm attention ops, strix_vllm.inkling2 and torch."""
    import types

    calls = []

    def counted(fn):
        def wrapper(*a, **k):
            calls.append(fn)
            return fn(*a, **k)

        return wrapper

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    ops = mod(
        "vllm.models.inkling2.amd.ops.attention",
        _launch=lambda *a, **k: "launched",
        _RDNA_DECODE_BLOCK_N=16,
        _RDNA_DECODE_WARPS=2,
        _RDNA_SPLIT_PROGRAMS_PER_CU=8,
    )
    parent = mod("vllm.models.inkling2.amd.ops")
    parent.attention = ops
    for name in ("vllm", "vllm.models", "vllm.models.inkling2", "vllm.models.inkling2.amd"):
        mod(name)
    sys.modules["vllm.models.inkling2.amd"].ops = parent
    plugin = mod("strix_vllm.inkling2", _verify_plan=lambda rows, reqs, kc, local: (3, 7))
    mod("strix_vllm").inkling2 = plugin
    mod("hot_swap_ext", counted=counted)
    mod("torch", int8="int8")
    return ops, plugin, calls


def _load(path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("cand_" + path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _Cache:
    def __init__(self, dtype, kv_heads=2):
        self.dtype, self.shape = dtype, (1, 1, kv_heads, 1)


def test_launch_candidates_patch_and_undo(monkeypatch):
    ops, _, calls = _stub_engine(monkeypatch)
    orig = ops._launch
    before = {k: v for k, v in vars(ops).items() if k.startswith("_RDNA")}
    expect = {
        "noop": before,
        "launch_presweep": {"_RDNA_DECODE_BLOCK_N": 64, "_RDNA_DECODE_WARPS": 4,
                            "_RDNA_SPLIT_PROGRAMS_PER_CU": 2},
        "launch_slow": {**before, "_RDNA_DECODE_BLOCK_N": 64,
                        "_RDNA_SPLIT_PROGRAMS_PER_CU": 1},
    }
    base = ROOT / "bench" / "model" / "hot_candidates"
    for name, want in expect.items():
        undo = _load(base / f"{name}.py").patch()
        assert ops._launch is not orig and ops._launch() == "launched"
        assert {k: v for k, v in vars(ops).items() if k.startswith("_RDNA")} == want
        undo()
        assert ops._launch is orig
        assert {k: v for k, v in vars(ops).items() if k.startswith("_RDNA")} == before
    assert len(calls) == 3


def test_verify_candidates_plan(monkeypatch):
    _, plugin, calls = _stub_engine(monkeypatch)
    orig = plugin._verify_plan
    base = ROOT / "bench" / "model" / "hot_candidates"
    int8, bf16 = _Cache("int8"), _Cache("bf16")
    cases = {  # name: (int8 split, bf16 local split, bf16 full split) at rows 6, 1 request
        "verify_noop": None,
        "verify_waves_half": (96 // 4, 48 // 4, 80 // 4),
        "verify_waves_double": (64, 192 // 4, 64),  # 384 // 4 and 320 // 4 hit the cap
        "verify_cap128": (192 // 4, 96 // 4, 160 // 4),
        "verify_single": (1, 1, 1),
    }
    for name, want in cases.items():
        undo = _load(base / f"{name}.py").patch()
        plan = plugin._verify_plan
        if want is None:
            assert plan(6, 1, int8, False) == (3, 7)
        else:
            assert plan(1, 1, int8, False) == (1, 1)
            # rows 6 -> q_rows 5, 2 row blocks, 2 KV heads: 4 blocks
            got = (plan(6, 1, int8, False)[1], plan(6, 1, bf16, True)[1],
                   plan(6, 1, bf16, False)[1])
            assert got == want, name
            assert plan(6, 1, int8, False)[0] == 5
        undo()
        assert plugin._verify_plan is orig
    assert calls
