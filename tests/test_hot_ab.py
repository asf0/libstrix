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
        "verify_waves_double", "verify_cap128", "verify_single", "launch_params",
        "verify_params",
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


# -- parametrized candidates and sweeps --------------------------------------

CAND = ROOT / "bench" / "model" / "hot_candidates"
LAUNCH_PARAMS = str(CAND / "launch_params.py")


def test_parse_value():
    assert util.parse_value("16") == 16 and isinstance(util.parse_value("16"), int)
    assert util.parse_value("0.5") == 0.5
    assert util.parse_value("1e-3") == 1e-3
    assert util.parse_value("true") is True and util.parse_value("False") is False
    assert util.parse_value("none") is None and util.parse_value("null") is None
    assert util.parse_value("abc") == "abc"
    assert util.parse_value("") == ""


def test_parse_arm():
    assert util.parse_arm("baseline") == ("baseline", None, None)
    name, path, params = util.parse_arm(f"x={LAUNCH_PARAMS}")
    assert (name, path, params) == ("x", LAUNCH_PARAMS, None)
    name, path, params = util.parse_arm(f"x={LAUNCH_PARAMS}:block_n=64,per_cu=none")
    assert params == {"block_n": 64, "per_cu": None}
    for bad in (f"baseline={LAUNCH_PARAMS}", "noname", f"x={LAUNCH_PARAMS}:block_n",
                f"x={LAUNCH_PARAMS}:block_n=1,block_n=2", "x=/no/such/file.py",
                f"x={LAUNCH_PARAMS}:bogus=1"):
        with pytest.raises(ValueError):
            util.parse_arm(bad)


def test_parse_sweep():
    arms = util.parse_sweep(f"{LAUNCH_PARAMS}:block_n=16|64,per_cu=1|8")
    assert [a[0] for a in arms] == [
        "launch_params[block_n=16,per_cu=1]", "launch_params[block_n=16,per_cu=8]",
        "launch_params[block_n=64,per_cu=1]", "launch_params[block_n=64,per_cu=8]",
    ]
    assert arms[2][2] == {"block_n": 64, "per_cu": 1}
    assert all(a[1] == LAUNCH_PARAMS for a in arms)
    with pytest.raises(ValueError, match="no parameter"):
        util.parse_sweep(f"{LAUNCH_PARAMS}:blockn=16|64")
    with pytest.raises(ValueError):
        util.parse_sweep(LAUNCH_PARAMS)


def test_build_arms():
    arms, params = util.build_arms(
        [f"one={LAUNCH_PARAMS}:warps=4", "baseline"],
        [f"{LAUNCH_PARAMS}:block_n=16|64"], max_arms=24,
    )
    assert list(arms) == ["baseline", "one", "launch_params[block_n=16]",
                          "launch_params[block_n=64]"]
    assert arms["baseline"] is None
    assert params == {"one": {"warps": 4}, "launch_params[block_n=16]": {"block_n": 16},
                      "launch_params[block_n=64]": {"block_n": 64}}
    with pytest.raises(ValueError, match="max-arms"):
        util.build_arms([], [f"{LAUNCH_PARAMS}:block_n=1|2|3,per_cu=1|2"], max_arms=5)
    with pytest.raises(ValueError, match="duplicate"):
        util.build_arms([], [f"{LAUNCH_PARAMS}:block_n=1|1"], max_arms=5)
    plain, none = util.build_arms([], [], 24)
    assert plain == {"baseline": None} and none == {}


def test_candidate_params(tmp_path):
    assert util.candidate_params(LAUNCH_PARAMS) == {"block_n": None, "warps": None,
                                                    "per_cu": None}
    assert set(util.candidate_params(str(CAND / "verify_params.py"))) == {
        "waves_int8", "waves_local", "waves_full", "cap"}
    assert util.candidate_params(str(CAND / "noop.py")) == {}
    assert util.candidate_params(str(CAND / "launch_slow.py")) is None  # patch = make_patch()
    f = tmp_path / "c.py"
    f.write_text("def patch(a, b=2, *, c='x', d=len):\n    pass\n")
    assert util.candidate_params(str(f)) == {"a": None, "b": 2, "c": "x", "d": "len"}
    f.write_text("def patch(**kw):\n    pass\n")
    assert util.candidate_params(str(f)) is None
    util.check_params(str(f), {"anything": 1}, "x")  # unknown: not refused here
    with pytest.raises(ValueError):
        util.check_params(str(CAND / "noop.py"), {"a": 1}, "x")


# -- statistics -------------------------------------------------------------


@pytest.mark.parametrize("alpha,df,want", [
    (0.05, 1, 12.7062), (0.05, 2, 4.3027), (0.05, 10, 2.2281), (0.05, 30, 2.0423),
    (0.10, 5, 2.0150), (0.01, 5, 4.0321), (0.01, 30, 2.7500), (0.002, 10, 4.1437),
    (0.001, 3, 12.9240), (0.001, 20, 3.8495), (0.05, 10 ** 6, 1.9600),
])
def test_t_crit_known_values(alpha, df, want):
    assert util.t_crit(alpha, df) == pytest.approx(want, abs=6e-4)


def test_t_crit_matches_table_and_sf():
    for df, t in enumerate(util.T975, 1):
        assert util.t_crit(0.05, df) == pytest.approx(t, abs=6e-4)
    assert util.t_sf(0.0, 7) == pytest.approx(0.5)
    assert util.t_sf(util.t_crit(0.0123, 4), 4) == pytest.approx(0.0123 / 2, rel=1e-9)
    assert util.t_sf(-1.0, 3) == pytest.approx(1 - util.t_sf(1.0, 3))
    with pytest.raises(ValueError):
        util.t_crit(0.0, 3)


def test_paired_stats_alpha():
    a = [10.0, 11.0, 9.5, 10.5, 10.2, 9.9]
    b = [x * (1.01 + 0.004 * (-1) ** i) for i, x in enumerate(a)]
    plain = util.paired_stats(a, b)
    s = util.paired_stats(a, b, alpha=0.05 / 6)
    assert {k: s[k] for k in plain} == plain  # the 95 % keys are unchanged
    assert "alpha" not in plain and s["alpha"] == pytest.approx(0.05 / 6)
    lo, hi = s["ci_t"]
    assert lo < plain["ci95_t"][0] and hi > plain["ci95_t"][1]
    assert s["ci_halfwidth"] == pytest.approx(
        util.t_crit(0.05 / 6, 5) / util.T975[4] * plain["ci95_halfwidth"])
    s95 = util.paired_stats(a, b, alpha=0.05)
    assert s95["ci_halfwidth"] == pytest.approx(plain["ci95_halfwidth"], rel=1e-3)
    assert util.paired_stats([1.0], [2.0], alpha=0.01)["ci_t"] is None


def test_metric_direction():
    assert util.metric_direction("decode_tok_s_b1_ctx2048") == 1
    assert util.metric_direction("accept_b4_ctx2048") == 1
    assert util.metric_direction("decode_ms_b1_ctx2048") == -1
    assert util.metric_direction("prefill_s_2048") == -1
    assert util.metric_direction("prefill_wall_s_2048") == -1
    with pytest.raises(ValueError):
        util.metric_direction("tokens")
    assert util.default_primary([2048, 8192], [4, 1]) == "decode_tok_s_b4_ctx2048"
    names = util.metric_names([2048], [1, 4], spec=True)
    assert names[:3] == ["prefill_s_2048", "prefill_wall_s_2048", "decode_tok_s_b1_ctx2048"]
    assert "accept_b4_ctx2048" in names
    assert "accept_b4_ctx2048" not in util.metric_names([2048], [1, 4], spec=False)


def test_look_alpha():
    assert util.look_alpha(0.05, 8, 3) == pytest.approx(0.05 / 6)
    assert util.look_alpha(0.05, 3, 3) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        util.look_alpha(0.05, 3, 4)


P = "decode_tok_s_b1_ctx2048"


def _seq_rounds(effects: dict[str, float], n: int, noise: float, seed: int = 0,
                metric: str = P) -> list[dict]:
    import random

    rng = random.Random(seed)
    out = []
    for i in range(n):
        shift = rng.gauss(0, 0.02)
        for arm, e in effects.items():
            out.append({"round": i, "arm": arm,
                        "metrics": {metric: 100 * (1 + e) * (1 + shift + rng.gauss(0, noise))}})
    return out


def test_sequential_decision_eliminates_loser():
    rounds = _seq_rounds({"baseline": 0, "slow": -0.1, "same": 0.0, "fast": 0.05}, 4, 0.002)
    alive = ["baseline", "slow", "same", "fast"]
    d = util.sequential_decision(rounds, alive, P, util.look_alpha(0.05, 8, 3), 0.005)
    assert d["eliminate"] == ["slow"]
    assert d["best"] == "fast"
    assert d["arms"]["fast"]["verdict"] == "better"
    assert d["arms"]["slow"]["n"] == 4 and d["arms"]["slow"]["losing"]
    assert "baseline" not in d["arms"]
    # without --eliminate nothing is dropped; the loser is decided ("worse")
    d = util.sequential_decision(rounds, alive, P, 0.01, 0.005, eliminate=False)
    assert d["eliminate"] == [] and d["arms"]["slow"]["verdict"] == "worse"


def test_sequential_decision_lower_is_better_and_best_kept():
    m = "decode_ms_b1_ctx2048"
    rounds = _seq_rounds({"baseline": 0, "a": 0.10, "b": 0.20}, 5, 0.002, metric=m)
    d = util.sequential_decision(rounds, ["baseline", "a", "b"], m, 0.01, 0.005)
    # both are slower (more ms); "a" is the best of them and stays
    assert d["direction"] == -1 and d["best"] == "a"
    assert d["eliminate"] == ["b"]
    assert d["arms"]["a"]["verdict"] == "worse" and d["decided"]


def test_sequential_decision_uses_only_rounds_run_and_undecided():
    rounds = _seq_rounds({"baseline": 0, "a": 0.0}, 6, 0.01)
    rounds = [r for r in rounds if not (r["arm"] == "a" and r["round"] >= 2)]
    d = util.sequential_decision(rounds, ["baseline", "a"], P, 0.01, 0.005)
    assert d["arms"]["a"]["n"] == 2
    one = [r for r in rounds if r["round"] == 0]
    d = util.sequential_decision(one, ["baseline", "a"], P, 0.01, 0.005)
    assert d["arms"]["a"]["ci"] is None and d["arms"]["a"]["verdict"] == "undecided"
    assert not d["decided"] and d["eliminate"] == []


def test_sequential_decision_resolution_decides():
    rounds = _seq_rounds({"baseline": 0, "a": 0.0}, 8, 0.0005, seed=3)
    d = util.sequential_decision(rounds, ["baseline", "a"], P, 0.05 / 6, 0.005)
    assert d["arms"]["a"]["halfwidth"] < 0.005
    assert d["arms"]["a"]["verdict"] in ("equal within resolution", "better", "worse")
    assert d["decided"]


def _null_runs(alpha_fn, n_exp=2000, k=3, rounds=8, min_rounds=3, seed=1):
    """Fraction of experiments where some null arm was eliminated, and the
    fraction of null arms eliminated, with the hot_ab.py loop."""
    import random

    rng = random.Random(seed)
    any_elim = arms_elim = 0
    alpha = alpha_fn(rounds, min_rounds)
    for _ in range(n_exp):
        alive = ["baseline"] + [f"a{i}" for i in range(k)]
        rs = []
        for r in range(rounds):
            shift = rng.gauss(0, 0.02)
            for a in alive:
                rs.append({"round": r, "arm": a,
                           "metrics": {P: 100 * (1 + shift + rng.gauss(0, 0.01))}})
            if r + 1 >= min_rounds:
                d = util.sequential_decision(rs, alive, P, alpha, 0.005)
                for a in d["eliminate"]:
                    alive.remove(a)
                if d["decided"]:
                    break
        dropped = k + 1 - len(alive)
        any_elim += dropped > 0
        arms_elim += dropped
    return any_elim / n_exp, arms_elim / (n_exp * k)


def test_sequential_null_false_elimination():
    """2000 experiments, 3 arms equal to the baseline, 8 rounds, looks from
    round 3: with the per-look Bonferroni alpha, a null arm is eliminated in
    under 2.5 % of runs (one-sided bound) and some arm in under 5 %; the
    uncorrected 95 % rule drops several times as many."""
    any_c, per_c = _null_runs(lambda n, m: util.look_alpha(0.05, n, m))
    any_p, per_p = _null_runs(lambda n, m: 0.05)
    assert per_c < 0.025
    assert any_c < 0.05
    assert any_p > 2 * any_c and per_p > 2 * per_c


def test_qualify_verdict():
    req = {"diverge": None, "lp_equal": True, "max_dlogprob": 0.0}
    assert util.qualify_verdict({"status": "identical", "correctness": {
        "status": "identical", "requests": [req]}}, False) == (
        True, "benchmarked: identical to the baseline")
    ok, text = util.qualify_verdict({"status": "rejected", "error": "boom"}, True)
    assert not ok and "REJECTED" in text and "boom" in text
    div = {"status": "diverged", "correctness": {"status": "diverged", "requests": [
        {**req, "max_dlogprob": 0.07},
        {"diverge": 13, "lp_equal": False, "max_dlogprob": 0.05, "base_gap": 0.07,
         "near_tie": True},
        {"diverge": 21, "lp_equal": False, "max_dlogprob": 0.06, "base_gap": 0.3,
         "near_tie": False}]}}
    ok, text = util.qualify_verdict(div, False)
    assert not ok and text.startswith("EXCLUDED")
    assert "2/3 requests diverge, first at token 13, 1 at a baseline near-tie" in text
    ok, text = util.qualify_verdict(div, True)
    assert ok and "--allow-divergence" in text
    ids = {"status": "ids_equal", "correctness": {"status": "ids_equal", "requests": [
        {**req, "lp_equal": False, "max_dlogprob": 0.19}]}}
    assert util.qualify_verdict(ids, False)[0] is True


def test_launch_params_candidate(monkeypatch):
    ops, _, calls = _stub_engine(monkeypatch)
    orig = ops._launch
    before = {k: v for k, v in vars(ops).items() if k.startswith("_RDNA")}
    m = _load(CAND / "launch_params.py")
    undo = m.patch()
    assert {k: v for k, v in vars(ops).items() if k.startswith("_RDNA")} == before
    assert ops._launch() == "launched" and len(calls) == 1
    undo()
    undo = m.patch(block_n=64, per_cu=1)
    assert ops._RDNA_DECODE_BLOCK_N == 64 and ops._RDNA_SPLIT_PROGRAMS_PER_CU == 1
    assert ops._RDNA_DECODE_WARPS == before["_RDNA_DECODE_WARPS"]
    undo()
    assert ops._launch is orig
    assert {k: v for k, v in vars(ops).items() if k.startswith("_RDNA")} == before


def test_verify_params_candidate(monkeypatch):
    _, plugin, _ = _stub_engine(monkeypatch)
    orig = plugin._verify_plan
    m = _load(CAND / "verify_params.py")
    int8, bf16 = _Cache("int8"), _Cache("bf16")
    undo = m.patch()
    assert plugin._verify_plan(6, 1, int8, False) == (3, 7)  # the original, counted
    undo()
    undo = m.patch(waves_int8=96)  # others as shipped: 96, 160, cap 64
    plan = plugin._verify_plan
    assert (plan(6, 1, int8, False)[1], plan(6, 1, bf16, True)[1],
            plan(6, 1, bf16, False)[1]) == (96 // 4, 96 // 4, 160 // 4)
    undo()
    undo = m.patch(waves_int8=1024, cap=128)
    assert plugin._verify_plan(6, 1, int8, False)[1] == 128
    undo()
    assert plugin._verify_plan is orig


def _real_ext(monkeypatch):
    """hot_swap_ext imported for real over a stub torch."""
    import importlib.util
    import types

    torch = types.ModuleType("torch")
    torch.int8 = "int8"
    torch.cuda = types.SimpleNamespace(is_current_stream_capturing=lambda: False)
    torch.compiler = types.SimpleNamespace(is_compiling=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", torch)
    spec = importlib.util.spec_from_file_location(
        "hot_swap_ext", ROOT / "bench" / "model" / "hot_swap_ext.py")
    ext = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "hot_swap_ext", ext)
    spec.loader.exec_module(ext)
    return ext


def test_swap_params_plumbing(monkeypatch):
    ops, _, _ = _stub_engine(monkeypatch)
    ext = _real_ext(monkeypatch)
    w = ext.StrixHotSwap()
    w._strix_patch(LAUNCH_PARAMS, {"block_n": 64, "warps": None})
    st = w._strix_st()
    assert st["params"] == {"block_n": 64, "warps": None}
    assert st["candidate"] == "launch_params"
    assert ops._RDNA_DECODE_BLOCK_N == 64 and ops._RDNA_DECODE_WARPS == 2
    ops._launch()
    assert ext._counters()[0]["total"] == 1
    w._strix_undo()
    assert ops._RDNA_DECODE_BLOCK_N == 16 and st["params"] is None
    w._strix_patch(LAUNCH_PARAMS)  # defaults: unchanged
    assert ops._RDNA_DECODE_BLOCK_N == 16 and st["params"] is None
    w._strix_undo()
    for path, params, match in (
        (LAUNCH_PARAMS, {"bogus": 1}, "takes params"),
        (LAUNCH_PARAMS, {"block_n": [1, 2]}, "JSON scalars"),
        (str(CAND / "noop.py"), {"block_n": 1}, "does not accept"),
        (str(CAND / "launch_slow.py"), {"block_n": 1}, "does not accept"),
    ):
        with pytest.raises(TypeError, match=match):
            w._strix_patch(path, params)
        assert st["undo"] is None and st["candidate"] == "baseline"


def test_one_capture_stream(monkeypatch):
    """Captures reuse the runner's capture stream instead of a new pool stream
    per capture (each new HIP stream costs a hardware queue)."""
    import types

    ext = _real_ext(monkeypatch)
    seen = []

    def graph_capture(device, stream=None):
        seen.append(stream)
        return stream

    for name in ("vllm", "vllm.distributed"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    ps = types.ModuleType("vllm.distributed.parallel_state")
    ps.graph_capture = graph_capture
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", ps)
    sys.modules["vllm.distributed"].parallel_state = ps
    user = types.ModuleType("fake_cudagraph_utils")  # `from ... import graph_capture`
    user.graph_capture = graph_capture
    monkeypatch.setitem(sys.modules, "fake_cudagraph_utils", user)

    w = ext.StrixHotSwap()
    w.model_runner = types.SimpleNamespace(
        cudagraph_manager=types.SimpleNamespace(capture_stream="startup-stream"))
    with w._strix_one_capture_stream():
        assert user.graph_capture("dev") == "startup-stream"
        assert ps.graph_capture("dev", None) == "startup-stream"
        assert user.graph_capture("dev", "given") == "given"
    assert user.graph_capture is graph_capture and ps.graph_capture is graph_capture
    assert seen == ["startup-stream", "startup-stream", "given"]
    with w._strix_one_capture_stream():  # cached for later swaps
        assert user.graph_capture("dev") == "startup-stream"


def test_eager_only_skips_capture_check(monkeypatch, tmp_path):
    """EAGER_ONLY = True: a candidate whose counted function never runs under
    graph capture is accepted (hot_ab.py checks its eager calls instead);
    without the flag the swap is refused. Undo clears the flag."""
    ext = _real_ext(monkeypatch)
    body = (
        '"""test candidate"""\n'
        "from hot_swap_ext import counted\n"
        "def patch():\n"
        "    f = counted(lambda: None, name='prefill_op')\n"
        "    return lambda: None\n"
    )
    eager, plain = tmp_path / "eager.py", tmp_path / "plain.py"
    eager.write_text(body + "EAGER_ONLY = True\n")
    plain.write_text(body)
    w = ext.StrixHotSwap()
    w._strix_patch(str(eager))
    assert w._strix_st()["eager_only"] is True
    assert w._strix_took_effect(False) == 0
    w._strix_undo()
    assert w._strix_st()["eager_only"] is False
    w._strix_patch(str(plain))
    with pytest.raises(RuntimeError, match="never ran during graph capture"):
        w._strix_took_effect(False)
    w._strix_undo()


def test_raon_prefill_candidates_are_eager_only():
    """The Raon-1-mini prefill side-library candidates swap ops that only run
    eagerly (prefill chunks are not graph-captured)."""
    for name in ("raon_moe_wmma", "raon_kda_chunk", "raon_prefill7"):
        tree = ast.parse((CAND / f"{name}.py").read_text())
        flags = {
            t.id: n.value.value for n in tree.body if isinstance(n, ast.Assign)
            for t in n.targets if isinstance(t, ast.Name) and isinstance(n.value, ast.Constant)
        }
        assert flags.get("EAGER_ONLY") is True, name


def test_w8s_v2_candidate_params():
    """w8s_v2.py: the sweep parses, and a bad yt / occ or a missing lib is
    refused before torch is touched."""
    arms = util.parse_sweep(f"{CAND / 'w8s_v2.py'}:lib=/x.so,yt=0|1|4,occ=0|3")
    assert len(arms) == 6
    sys.path.insert(0, str(CAND))
    import importlib.util

    spec = importlib.util.spec_from_file_location("w8s_v2_cand", CAND / "w8s_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for kw in ({"lib": None}, {"lib": "/x.so", "yt": 3}, {"lib": "/x.so", "occ": 8}):
        with pytest.raises(ValueError):
            mod.patch(**kw)


# -- persistent engine: job schema, spool, serve loop, helper purge ----------


def _hot_ab():
    import hot_ab

    return hot_ab


def test_job_round_trip_and_validation():
    job = util.Job(out="profiles/x.json", arms=["baseline", f"a={LAUNCH_PARAMS}:block_n=64"],
                   depths=[2048], batches=[1, 4], primary="decode_tok_s_b1_ctx2048")
    d = json.loads(json.dumps(job.to_dict()))
    assert util.Job.from_dict(d) == job
    with pytest.raises(ValueError, match="unknown field bogus"):
        util.Job.from_dict({**d, "bogus": 1})
    for field, bad in (("rounds", 0), ("rounds", True), ("depths", []), ("batches", [1, 0]),
                       ("out", ""), ("arms", "baseline"), ("resolution", "x"),
                       ("eliminate", 1), ("text_file", "")):
        with pytest.raises(ValueError, match=f"job: {field}="):
            util.Job.from_dict({**d, field: bad})


def test_job_defaults_match_the_parser():
    """A job built from the one-shot defaults is the Job() default."""
    hot_ab = _hot_ab()
    args = hot_ab.build_parser().parse_args(["--out", "x.json"])
    assert hot_ab.job_from_args(args) == util.Job(out="x.json")
    assert set(hot_ab.JOB_DESTS) | set(hot_ab.ENGINE_FLAGS) | {
        "serve", "submit", "stop", "idle_exit", "help"
    } == {a.dest for a in hot_ab.build_parser()._actions}


def test_plan_job_messages():
    """plan_job raises the one-shot messages (hot_ab.py exits with them)."""
    with pytest.raises(ValueError, match="--no-recapture x: not a candidate arm"):
        util.plan_job(util.Job(out="o", no_recapture=["x"]))
    with pytest.raises(ValueError, match="--min-rounds must be >= 2"):
        util.plan_job(util.Job(out="o", eliminate=True, rounds=3, min_rounds=1))
    with pytest.raises(ValueError, match="--primary/--min-rounds"):
        util.plan_job(util.Job(out="o", eliminate=True, primary="bogus"))
    plan = util.plan_job(util.Job(out="o", arms=[f"a={LAUNCH_PARAMS}:block_n=64"],
                                  stop_when_decided=True))
    assert plan["arms"] == {"baseline": None, "a": LAUNCH_PARAMS}
    assert plan["arm_params"] == {"a": {"block_n": 64}}
    assert plan["sequential"]["primary"] == "decode_tok_s_b1_ctx2048"


def test_job_paths_resolve_against_the_checkout(tmp_path):
    root = tmp_path / "repo"
    rel = "bench/model/hot_candidates/hip_op.py"
    job = util.Job(out="profiles/x.json", arms=["baseline", f"m={rel}:lib=/work/a.so"],
                   sweeps=[f"{rel}:lib=a.so|b.so"], text_file="/wikitext/wiki.test.raw")
    host = job.with_paths(lambda p: util.repo_path(p, root))
    assert host.arms == ["baseline", f"m={root / rel}:lib=/work/a.so"]
    assert host.sweeps == [f"{root / rel}:lib=a.so|b.so"]  # lib= stays as given
    assert host.out == str(root / "profiles/x.json")
    back = host.with_paths(lambda p: util.repo_relative(p, root))
    assert back == job
    assert util.repo_relative("/elsewhere/x.json", root) == "/elsewhere/x.json"
    server = back.with_paths(lambda p: util.repo_path(p, "/work"))
    assert server.out == "/work/profiles/x.json"
    assert server.arms[1] == f"m=/work/{rel}:lib=/work/a.so"


def test_submit_refuses_engine_flags_and_serve_refuses_job_flags(tmp_path, capsys):
    hot_ab = _hot_ab()
    with pytest.raises(SystemExit) as e:
        hot_ab.main(["--submit", str(tmp_path), "--recipe", "raon-1-mini",
                     "--gpu-util", "0.6", "--out", "x.json"])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "--recipe, --gpu-util: engine settings" in err and "--serve" in err
    with pytest.raises(SystemExit) as e:
        hot_ab.main(["--serve", str(tmp_path), "--recipe", "raon-1-mini", "--rounds", "3"])
    assert e.value.code == 2
    assert "--rounds: per-run settings; give them to --submit" in capsys.readouterr().err
    assert not (tmp_path / "queue").exists()


def test_limit_errors():
    limits = {"max_model_len": 16384, "max_num_seqs": 8, "max_num_batched_tokens": 8192,
              "spec_tokens": 3, "draft": True}
    plan = {"sequential": None}
    assert util.limit_errors(util.Job(out="o"), plan, limits) == []
    errs = util.limit_errors(util.Job(out="o", depths=[16384], batches=[1, 16]), plan, limits)
    assert any("batch 16 > the server's max_num_seqs 8" in e for e in errs)
    assert any("depth 16384 + 1 + 128 decode steps > the server's max_model_len 16384" in e
               for e in errs)
    # 8192 + 1 + 128 fits 8800, the batch's hold of 641 tokens does not.
    errs = util.limit_errors(util.Job(out="o", depths=[8192], batches=[8]), plan,
                             {**limits, "max_model_len": 8800})
    assert errs == ["batch 8 at 8192: 8833 tokens > the server's max_model_len 8800"]
    seq = {"sequential": {"primary": "accept_b1_ctx2048"}}
    assert util.limit_errors(util.Job(out="o", depths=[2048], batches=[1]), seq, limits) == []
    errs = util.limit_errors(util.Job(out="o", depths=[2048], batches=[1]), seq,
                             {**limits, "draft": False})
    assert "not a metric of this workload" in errs[0]
    assert util.limit_errors(util.Job(out="o", depths=[10**6]), plan, {}) == []


def test_status_format():
    for state, code, reason in (("running", None, None), ("done", 0, None),
                                ("failed", 1, "batch 16 > the server's max_num_seqs 8")):
        text = util.format_status(state, code, reason)
        assert text.count("\n") == 1
        assert util.parse_status(text) == {"state": state, "code": code, "reason": reason}
    assert util.parse_status(util.format_status("failed", 1, "a\nb"))["reason"] == "a | b"


def test_spool_queue_order_and_atomic_write(tmp_path, monkeypatch):
    spool = util.Spool(tmp_path / "spool")
    spool.create()
    times = iter([1000.000002] * 2 + [1000.000001] * 2 + [999.5] * 2)  # id, submitted
    monkeypatch.setattr(util.time, "time", lambda: next(times))
    ids = [spool.submit(util.Job(out=f"{i}.json")) for i in range(3)]
    assert [p.stem for p in spool.pending()] == [ids[2], ids[1], ids[0]]
    # A half-written job (the .tmp of an atomic write) is not picked up.
    (spool.queue / "zzz.json.tmp").write_text("{")
    spool.write(spool.stop_file, "")
    assert [p.stem for p in spool.pending()] == [ids[2], ids[1], ids[0]]
    assert not list(spool.queue.glob("*.json.tmp"))[1:]  # only the planted one
    assert not (spool.queue / "stop.tmp").exists()
    rec = json.loads(spool.pending()[0].read_text())
    assert rec["id"] == ids[2] and util.Job.from_dict(rec["job"]).out == "2.json"
    jid, d = spool.claim(spool.pending()[0])
    assert jid == ids[2] and (d / "job.json").exists() and len(spool.pending()) == 2


def test_spool_alive(tmp_path):
    spool = util.Spool(tmp_path)
    ok, why = spool.alive()
    assert not ok and why.startswith("no server") and "server.json is missing" in why
    now = 10_000.0
    spool.write_server({"pid": 7, "host": "h", "heartbeat": now - 5, "state": "idle"})
    assert spool.alive(now=now) == (True, "")
    ok, why = spool.alive(now=now + util.STALE_S + 10)
    assert not ok and "heartbeat" in why and "died" in why
    spool.write_server({"heartbeat": now, "state": "stopped", "reason": "idle 900 s"})
    ok, why = spool.alive(now=now)
    assert not ok and "stopped (idle 900 s)" in why


def test_submit_without_server_fails_fast(tmp_path, capsys):
    hot_ab = _hot_ab()
    assert hot_ab.main(["--submit", str(tmp_path), "--arm", "baseline", "--out", "x.json"]) \
        == hot_ab.NO_SERVER
    assert "no server" in capsys.readouterr().err
    assert hot_ab.main(["--submit", str(tmp_path), "--stop"]) == hot_ab.NO_SERVER


def test_follow_prints_log_and_returns_code(tmp_path, capsys, monkeypatch):
    hot_ab = _hot_ab()
    monkeypatch.setattr(hot_ab, "POLL_S", 0.0)
    spool = util.Spool(tmp_path)
    spool.create()
    spool.write_server({"heartbeat": 1e18, "state": "running"})
    spool.job_dir("j1").mkdir()
    (spool.job_dir("j1") / "log").write_text("HOTAB settings {}\nHOTAB results x.json\n")
    spool.write_status("j1", "done", 1)
    assert hot_ab.follow(spool, "j1") == 1
    assert "HOTAB results x.json" in capsys.readouterr().out
    # The server is gone while the job is still queued: withdrawn, NO_SERVER.
    (spool.queue / "j2.json").write_text("{}")
    spool.write_server({"heartbeat": 0, "state": "idle"})
    assert hot_ab.follow(spool, "j2") == hot_ab.NO_SERVER
    assert not (spool.queue / "j2.json").exists()
    assert "withdrawn" in capsys.readouterr().err


class _FakeSession:
    """What run_spooled needs of a Session, without an engine."""

    recipe, kwargs, env, ignored = "fake", {"model": "/models/x"}, {}, []
    max_seqs, check_bs = None, 4

    def __init__(self):
        self.resets = []

    def limits(self):
        return {"max_model_len": 16384, "max_num_seqs": 8, "max_num_batched_tokens": 8192,
                "spec_tokens": 0, "draft": False}

    def reset(self, recompile=False):
        self.resets.append(recompile)
        return {"swap_s": 0.1, "graphs_of": "baseline", "purged": ["_hip"]}


class _FakeServer:
    def __init__(self):
        self.stop, self.info, self.states = None, {"jobs_run": 0}, []

    def update(self, **kw):
        self.info.update(kw)
        self.states.append(kw.get("state"))


def test_serve_loop_survives_failing_jobs(tmp_path, monkeypatch, capsys):
    """A job that raises, one refused for the session's limits and one that
    exits 1 are marked failed / done in turn; every one ends with a restore
    and the loop goes on until --idle-exit."""
    hot_ab = _hot_ab()
    monkeypatch.setattr(hot_ab, "POLL_S", 0.001)
    spool = util.Spool(tmp_path / "spool")
    spool.create()
    ran = []

    def fake_run_job(session, job, plan, settings, t_start=None, serve=None):
        ran.append(job.out)
        hot_ab.hotab(f"results {job.out}")
        if job.out.endswith("boom.json"):
            raise RuntimeError("kaput")
        assert settings["serve"]["job"] == serve["job"]
        return 1 if job.out.endswith("excluded.json") else 0

    monkeypatch.setattr(hot_ab, "run_job", fake_run_job)
    ids = [spool.submit(util.Job(out=o, depths=d))
           for o, d in (("boom.json", [2048]), ("big.json", [16384]),
                        ("excluded.json", [2048]), ("ok.json", [2048]))]
    session, server = _FakeSession(), _FakeServer()
    reason, code = hot_ab.serve_loop(session, spool, server, idle_exit=0.05)
    assert "idle-exit" in reason and code == 0
    st = {jid: spool.read_status(jid) for jid in ids}
    assert st[ids[0]]["state"] == "failed" and "RuntimeError: kaput" in st[ids[0]]["reason"]
    assert st[ids[1]]["state"] == "failed" and st[ids[1]]["code"] == 1
    assert "max_model_len 16384" in st[ids[1]]["reason"]
    assert st[ids[2]] == {"state": "done", "code": 1, "reason": None}
    assert st[ids[3]] == {"state": "done", "code": 0, "reason": None}
    assert [Path(o).name for o in ran] == ["boom.json", "excluded.json", "ok.json"]
    assert ran[0] == str(ROOT / "boom.json")  # relative --out: against the checkout
    assert session.resets == [False] * 4
    log = (spool.job_dir(ids[0]) / "log").read_text()
    assert "Traceback" in log and f"job {ids[0]} restore" in log
    assert "HOTAB settings" in (spool.job_dir(ids[1]) / "log").read_text()
    assert server.info["jobs_run"] == 4 and not spool.pending()


def test_serve_loop_stop_and_broken_engine(tmp_path, monkeypatch):
    hot_ab = _hot_ab()
    monkeypatch.setattr(hot_ab, "POLL_S", 0.001)
    monkeypatch.setattr(hot_ab, "run_job", lambda *a, **k: 0)
    spool = util.Spool(tmp_path)
    spool.create()
    spool.write(spool.stop_file, "")
    spool.submit(util.Job(out="a.json"))
    reason, code = hot_ab.serve_loop(_FakeSession(), spool, _FakeServer(), idle_exit=0)
    assert "stop requested" in reason and code == 0 and len(spool.pending()) == 1
    assert not spool.stop_file.exists()

    class Broken(_FakeSession):
        def reset(self, recompile=False):
            raise RuntimeError("recapture failed")

    reason, code = hot_ab.serve_loop(Broken(), spool, _FakeServer(), idle_exit=0)
    assert code == 1 and "unusable" in reason
    jid = next(spool.jobs.iterdir()).name
    assert spool.read_status(jid)["state"] == "done"  # the results were written


def test_server_heartbeat(tmp_path, monkeypatch):
    hot_ab = _hot_ab()
    monkeypatch.setattr(util, "HEARTBEAT_S", 0.01)
    spool = util.Spool(tmp_path)
    spool.create()
    server = hot_ab.Server(spool, "raon-1-mini", 900)
    first = spool.server()["heartbeat"]
    assert spool.alive()[0] and spool.server()["state"] == "starting"
    import time

    deadline = time.time() + 5
    while spool.server()["heartbeat"] == first and time.time() < deadline:
        time.sleep(0.01)
    assert spool.server()["heartbeat"] > first
    server.close("test")
    info = spool.server()
    assert info["state"] == "stopped" and info["reason"] == "test"
    assert not spool.alive()[0]
    assert spool.orphaned() == []


def test_purge_helpers(monkeypatch, tmp_path):
    """strix_restore(purge_helpers=True) drops the modules of the candidate
    directory and the names _checkout registered, keeps hot_swap_ext and
    modules elsewhere; an edited helper is read again by the next import."""
    ext = _real_ext(monkeypatch)
    cdir = tmp_path / "cands"
    cdir.mkdir()
    (cdir / "_helper.py").write_text("VALUE = 1\n")
    (cdir / "_reg.py").write_text("HOT_MODULES = {'strix_hot_plugin_x'}\n")
    (cdir / "cand.py").write_text(
        '"""test candidate"""\n'
        "import sys\n"
        f"sys.path.insert(0, {str(cdir)!r})\n"
        "import _helper, _reg\n"
        "from hot_swap_ext import counted\n"
        "SEEN = _helper.VALUE\n"
        "def patch():\n"
        "    counted(lambda: None)\n"
        "    return lambda: None\n"
    )
    import types

    plugin = types.ModuleType("strix_hot_plugin_x")
    plugin.__file__ = str(tmp_path / "elsewhere" / "plugin.py")
    for name in ("_helper", "_reg", "strix_hot_plugin_x"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "strix_hot_plugin_x", plugin)
    monkeypatch.syspath_prepend(str(cdir))
    w = ext.StrixHotSwap()
    w._strix_patch(str(cdir / "cand.py"))
    st = w._strix_st()
    assert st["modules"][-1].SEEN == 1 and st["dirs"] == {str(cdir)}
    w._strix_undo()
    (cdir / "_helper.py").write_text("VALUE = 22\n")
    purged = ext._purge_helpers(st["dirs"])
    assert {"_helper", "_reg", "strix_hot_plugin_x"} <= set(purged)
    assert not any(n.startswith("strix_hot_") and n.endswith("_cand") for n in sys.modules)
    assert "hot_swap_ext" in sys.modules and "hot_ab_util" in sys.modules
    assert "_helper" not in sys.modules and "strix_hot_plugin_x" not in sys.modules
    w._strix_patch(str(cdir / "cand.py"))
    assert st["modules"][-1].SEEN == 22
    assert st["modules"][0].SEEN == 1  # the earlier candidate keeps its module
    w._strix_undo()


def test_purge_keeps_this_module_and_main(monkeypatch):
    """A candidate next to hot_swap_ext.py (bench/model) must not drop the
    extension, whose counters the candidates report into, nor __main__."""
    ext = _real_ext(monkeypatch)
    main = sys.modules["__main__"]
    monkeypatch.setattr(main, "__file__", str(ROOT / "bench" / "model" / "hot_ab.py"),
                        raising=False)
    saved = dict(sys.modules)
    try:
        purged = ext._purge_helpers([ROOT / "bench" / "model"])
        assert "hot_ab_util" in purged
        assert "hot_swap_ext" not in purged and "__main__" not in purged
        assert sys.modules["hot_swap_ext"] is ext and sys.modules["__main__"] is main
    finally:
        sys.modules.update(saved)


def test_checkout_registers_loaded_names(monkeypatch, tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("_checkout_t", CAND / "_checkout.py")
    co = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(co)
    monkeypatch.setattr(co, "ROOT", tmp_path)
    (tmp_path / "m.py").write_text("X = 3\n")
    monkeypatch.delitem(sys.modules, "strix_hot_m_t", raising=False)
    mod = co.load_module("m.py", "strix_hot_m_t")
    assert mod.X == 3 and co.HOT_MODULES == {"strix_hot_m_t"}
    sys.modules.pop("strix_hot_m_t")
