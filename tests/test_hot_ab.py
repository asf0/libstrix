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
TARGET = "inkling-2-mini-df2"


def test_recipe_kwargs():
    kwargs, env = util.recipe_llm_kwargs(TARGET, {})
    assert kwargs["model"] == "/models/Inkling-2-Mini"
    assert kwargs["kv_cache_dtype"] == "int8_per_token_head"
    assert kwargs["max_model_len"] == 131072
    assert kwargs["max_num_seqs"] == 8
    assert kwargs["max_num_batched_tokens"] == 8192
    assert kwargs["gpu_memory_utilization"] == pytest.approx(0.80)
    assert kwargs["speculative_config"]["method"] == "dflash"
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
    # vLLM has no "bf16" kv_cache_dtype: the short names map to its own
    for short, full in (("bf16", "bfloat16"), ("fp16", "float16")):
        kwargs, env = util.recipe_llm_kwargs(f"{TARGET}:KV={short}", {})
        assert kwargs["kv_cache_dtype"] == full and "KV" not in env
    kwargs, _ = util.recipe_llm_kwargs(TARGET + ":KV=fp8_e4m3", {})
    assert kwargs["kv_cache_dtype"] == "fp8_e4m3"


def test_recipe_mtp_replaces_speculative_config():
    kwargs, env = util.recipe_llm_kwargs(TARGET + ":MTP=3", {})
    assert kwargs["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 3}
    assert env["MTP"] == "3"
    kwargs, _ = util.recipe_llm_kwargs(TARGET + ":MTP=0", {})
    assert kwargs["speculative_config"]["method"] == "dflash"


def test_recipe_base_env_and_ignored_flags():
    kwargs, _ = util.recipe_llm_kwargs(TARGET, {"GPU_UTIL": "0.6", "MAX_NUM_SEQS": "2"})
    assert kwargs["gpu_memory_utilization"] == pytest.approx(0.6)
    assert kwargs["max_num_seqs"] == 2
    ignored = util.recipe_ignored_flags(TARGET)
    assert "--tool-call-parser=inkling" in ignored
    assert not any(f.startswith("--speculative-config") for f in ignored)


def test_recipe_tokenizer_and_engram_config():
    # Qwen4-35B-A3B: its own tokenizer (remote code), int8_per_token_head KV,
    # the checkpoint's MTP head (MTP defaults to 3); the bf16 n-gram table on
    # disk, the FP8 one in GPU memory.
    kwargs, _ = util.recipe_llm_kwargs("qwen4-35b", {})
    assert kwargs["engram_config"] == {"disk_offload": True}
    assert kwargs["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 3}
    kwargs, _ = util.recipe_llm_kwargs("qwen4-35b-fp8", {})
    assert kwargs["model"] == "/models/Qwen4-35B-A3B-FP8"
    assert "tokenizer" not in kwargs
    assert kwargs["trust_remote_code"] is True
    assert kwargs["engram_config"] == {"disk_offload": False, "cpu_offload": False}
    assert kwargs["kv_cache_dtype"] == "int8_per_token_head"
    assert kwargs["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 3}
    kwargs, _ = util.recipe_llm_kwargs("qwen4-35b-fp8:MTP=0", {})
    assert "speculative_config" not in kwargs
    ignored = util.recipe_ignored_flags("qwen4-35b-fp8")
    assert not any(f.startswith(("--trust-remote-code", "--engram-config")) for f in ignored)


def test_recipe_tokenizer_mode_and_trust_remote_code(tmp_path):
    recipe = tmp_path / "m.yaml"
    recipe.write_text(
        "services:\n"
        "  m:\n"
        "    command:\n"
        "      - /models/M\n"
        "      - --tokenizer-mode=${TOK_MODE:-qwen4}\n"
        "      - --trust-remote-code\n"
        "      - --enable-auto-tool-choice\n"
    )
    kwargs, _ = util.recipe_llm_kwargs(str(recipe), {})
    assert kwargs == {"model": "/models/M", "tokenizer_mode": "qwen4", "trust_remote_code": True}
    kwargs, _ = util.recipe_llm_kwargs(f"{recipe}:TOK_MODE=hf", {})
    assert kwargs["tokenizer_mode"] == "hf"
    assert util.recipe_ignored_flags(str(recipe)) == ["--enable-auto-tool-choice"]
    recipe.write_text(
        "services:\n  m:\n    command: [/models/M, --trust-remote-code=false]\n"
    )
    assert util.recipe_llm_kwargs(str(recipe), {})[0]["trust_remote_code"] is False


def test_recipe_mistral_loader_flags(tmp_path):
    recipe = tmp_path / "m5.yaml"
    recipe.write_text(
        "services:\n"
        "  m5:\n"
        "    command:\n"
        "      - /models/M5\n"
        "      - --tokenizer-mode=mistral\n"
        "      - --config-format=mistral\n"
        "      - --load-format=mistral\n"
        "      - --safetensors-load-strategy=lazy\n"
    )
    kwargs, _ = util.recipe_llm_kwargs(str(recipe), {})
    assert kwargs == {
        "model": "/models/M5",
        "tokenizer_mode": "mistral",
        "config_format": "mistral",
        "load_format": "mistral",
        "safetensors_load_strategy": "lazy",
    }
    assert util.recipe_ignored_flags(str(recipe)) == []


def _hot_ab():
    import hot_ab

    return hot_ab


def test_recipe_new_flags_and_replayssm(tmp_path):
    # Flags used by current recipes and REPLAYSSM=1 propagation.
    kwargs, _ = util.recipe_llm_kwargs("qwen3.6-35b-fp8-df2", {})
    assert kwargs["attention_backend"] == "TRITON_ATTN"
    assert kwargs["mm_encoder_attn_backend"] == "TRITON_ATTN"
    assert kwargs["use_replayssm"] is True
    kwargs_nospec, _ = util.recipe_llm_kwargs("qwen3.6-35b-fp8-df2:NO_SPEC=1", {})
    assert "speculative_config" not in kwargs_nospec
    assert "use_replayssm" not in kwargs_nospec

    kwargs_fn, _ = util.recipe_llm_kwargs("flashnext-gsq-df2", {})
    assert kwargs_fn["kv_cache_memory_bytes"] == 12884901888
    assert "use_replayssm" not in kwargs_fn

    r = tmp_path / "r.yaml"
    r.write_text("services:\n  r:\n    command: [/models/M, --use-replayssm, --language-model-only]\n")
    r_kwargs, _ = util.recipe_llm_kwargs(str(r), {})
    assert r_kwargs["use_replayssm"] is True
    assert r_kwargs["language_model_only"] is True


def test_session_gpu_util_clears_kv_cache_memory_bytes(monkeypatch):
    import os

    hot_ab = _hot_ab()
    orig = dict(os.environ)
    try:
        monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        monkeypatch.delenv("STRIX_HOT_CANDIDATE", raising=False)
        s_default = hot_ab.Session("flashnext-gsq-df2")
        assert s_default.kwargs["hf_overrides"] == {"aux_hidden_state": "hc_mean"}
        assert "kv_cache_memory_bytes" in s_default.kwargs
        s_override = hot_ab.Session("flashnext-gsq-df2", gpu_util=0.7)
        assert s_override.kwargs["gpu_memory_utilization"] == 0.7
        assert "kv_cache_memory_bytes" not in s_override.kwargs
    finally:
        for k in list(os.environ):
            if k not in orig:
                os.environ.pop(k, None)
        os.environ.update(orig)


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
        "noop", "hip_op", "hip_op_eager", "strix_disable", "strix_optime",
        "guard_negative", "legacy_dispatch",
    }


def _load(path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("cand_" + path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _make_fake_torch_for_candidates(monkeypatch, ops_list):
    import os
    import types

    calls = []
    registry = {}

    def counted(fn, name=None, optional=None):
        def wrapper(*a, **k):
            calls.append(name or getattr(fn, "__name__", ""))
            return fn(*a, **k)

        wrapper.strix_counter = name or "counted"
        wrapper.__wrapped__ = fn
        return wrapper

    class _Library:
        def __init__(self, ns, kind):
            self.ns = ns
            self.mine = []

        def impl(self, op, fn, key, with_keyset=False):
            registry[(self.ns, op)] = (fn, with_keyset)
            self.mine.append((self.ns, op))

        def _destroy(self):
            for k in self.mine:
                registry.pop(k, None)
            self.mine.clear()

    def get_kernel(qualname, key):
        ns, op = qualname.split("::", 1)
        return types.SimpleNamespace(call_boxed=lambda _ks, *a, **kw: ("orig", ns, op, a, kw))

    class _Ev:
        def __init__(self, enable_timing=False):
            pass

        def record(self):
            pass

        def elapsed_time(self, other):
            return 1.0

    torch = types.ModuleType("torch")
    torch.Tensor = type("FakeTensor", (), {})
    torch._C = types.SimpleNamespace(
        _dispatch_get_all_op_names=lambda: [f"strix::{op}" for op in ops_list],
        _dispatch_has_kernel_for_dispatch_key=lambda q, k: q.split("::", 1)[1] in ops_list and k == "CUDA",
        _dispatch_dump=lambda q: f"CUDA: {'ov' if tuple(q.split('::', 1)) in registry else 'orig'}",
    )
    torch.library = types.SimpleNamespace(Library=_Library, get_kernel=get_kernel)
    torch.cuda = types.SimpleNamespace(
        is_current_stream_capturing=lambda: False,
        synchronize=lambda: None,
        Event=_Ev,
    )
    torch.ops = types.SimpleNamespace(strix=types.SimpleNamespace(**{op: object() for op in ops_list}))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "hot_swap_ext", types.SimpleNamespace(counted=counted, _OVERRIDES=[]))
    # Clear cached _override so it picks up stubbed torch if needed.
    sys.modules.pop("_override", None)
    return torch, registry, calls, os


def test_noop_candidate_all_and_single_op(monkeypatch):
    _, registry, calls, _ = _make_fake_torch_for_candidates(monkeypatch, ["op_a", "op_b"])
    m = _load(CAND / "noop.py")
    undo = m.patch()
    assert sorted(registry) == [("strix", "op_a"), ("strix", "op_b")]
    fn_a, ks_a = registry[("strix", "op_a")]
    assert ks_a and fn_a(None, 1, x=2) == ("orig", "strix", "op_a", (1,), {"x": 2})
    assert calls == ["strix::op_a"]
    undo()
    assert registry == {}

    undo_single = m.patch(op="op_b")
    assert list(registry) == [("strix", "op_b")]
    undo_single()
    assert registry == {}

    with pytest.raises(ValueError, match="no CUDA or composite kernel"):
        m.patch(op="missing_op")


def test_strix_disable_candidate_modes(monkeypatch, tmp_path):
    import types

    _, registry, calls, os = _make_fake_torch_for_candidates(monkeypatch, ["my_op"])
    target_mod = types.ModuleType("fake_strix_target")
    target_mod.run = lambda x: x + 1
    monkeypatch.setitem(sys.modules, "fake_strix_target", target_mod)
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    m = _load(CAND / "strix_disable.py")

    # wrap=module:func (plain function) + STRIX_ENABLE
    undo = m.patch(ops="my_opt", wrap="fake_strix_target:run", env="STRIX_ENABLE")
    assert os.environ["STRIX_ENABLE"] == "my_opt"
    assert target_mod.run(3) == 4 and calls == ["run"]
    undo()
    assert "STRIX_ENABLE" not in os.environ and target_mod.run(3) == 4

    # op=<strix_op> + STRIX_DISABLE
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    undo2 = m.patch(ops="foo+bar", op="my_op")
    assert os.environ["STRIX_DISABLE"] == "foo,bar"
    assert list(registry) == [("strix", "my_op")]
    undo2()
    assert "STRIX_DISABLE" not in os.environ and registry == {}


def test_strix_optime_counts_all_strix_ops(monkeypatch, capsys):
    import json
    import types

    torch, registry, calls, _ = _make_fake_torch_for_candidates(
        monkeypatch, ["inkling_pair_rms_norm", "raon_route_bf16"]
    )
    runner_mod = types.ModuleType("vllm.v1.worker.gpu.model_runner")
    runner_mod.GPUModelRunner = type("GPUModelRunner", (), {"_dummy_run": lambda self: None})
    for pkg in ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu"):
        monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.model_runner", runner_mod)

    m = _load(CAND / "strix_optime.py")
    undo = m.patch(min_rows=4)
    assert sorted(registry) == [("strix", "inkling_pair_rms_norm"), ("strix", "raon_route_bf16")]

    big = torch.Tensor()
    big.dim = lambda: 2
    big.shape = (16, 128)
    for op in ("inkling_pair_rms_norm", "raon_route_bf16"):
        fn, _ = registry[("strix", op)]
        fn(None, big)
    assert calls == ["strix.inkling_pair_rms_norm", "strix.raon_route_bf16"]
    undo()
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("HOTOPT ")]
    assert {json.loads(l.removeprefix("HOTOPT "))["op"] for l in lines} == {
        "inkling_pair_rms_norm", "raon_route_bf16"
    }


# -- parametrized candidates and sweeps --------------------------------------

CAND = ROOT / "bench" / "model" / "hot_candidates"


def _make_param_cand(tmp_path):
    p = tmp_path / "launch_params.py"
    p.write_text(
        '"""test parametrized candidate"""\n'
        "PARAMS = {'block_n': None, 'warps': None, 'per_cu': None}\n"
        "def patch(block_n=None, warps=None, per_cu=None):\n"
        "    from hot_swap_ext import counted\n"
        "    import sys\n"
        "    m = sys.modules.get('hot_param_target')\n"
        "    if m is not None:\n"
        "        m.block_n = block_n\n"
        "        m.fn = counted(lambda: (block_n, warps, per_cu), name='launch')\n"
        "    return lambda: None\n"
    )
    return str(p)


def _make_no_param_cand(tmp_path):
    p = tmp_path / "plain_arm.py"
    p.write_text(
        '"""test no-param candidate"""\n'
        "def patch():\n"
        "    return lambda: None\n"
    )
    return str(p)


def test_parse_value():
    assert util.parse_value("16") == 16 and isinstance(util.parse_value("16"), int)
    assert util.parse_value("0.5") == 0.5
    assert util.parse_value("1e-3") == 1e-3
    assert util.parse_value("true") is True and util.parse_value("False") is False
    assert util.parse_value("none") is None and util.parse_value("null") is None
    assert util.parse_value("abc") == "abc"
    assert util.parse_value("") == ""


def test_parse_arm(tmp_path):
    launch_params = _make_param_cand(tmp_path)
    assert util.parse_arm("baseline") == ("baseline", None, None)
    name, path, params = util.parse_arm(f"x={launch_params}")
    assert (name, path, params) == ("x", launch_params, None)
    name, path, params = util.parse_arm(f"x={launch_params}:block_n=64,per_cu=none")
    assert params == {"block_n": 64, "per_cu": None}
    for bad in (f"baseline={launch_params}", "noname", f"x={launch_params}:block_n",
                f"x={launch_params}:block_n=1,block_n=2", "x=/no/such/file.py",
                f"x={launch_params}:bogus=1"):
        with pytest.raises(ValueError):
            util.parse_arm(bad)


def test_parse_sweep(tmp_path):
    launch_params = _make_param_cand(tmp_path)
    arms = util.parse_sweep(f"{launch_params}:block_n=16|64,per_cu=1|8")
    assert [a[0] for a in arms] == [
        "launch_params[block_n=16,per_cu=1]", "launch_params[block_n=16,per_cu=8]",
        "launch_params[block_n=64,per_cu=1]", "launch_params[block_n=64,per_cu=8]",
    ]
    assert arms[2][2] == {"block_n": 64, "per_cu": 1}
    assert all(a[1] == launch_params for a in arms)
    with pytest.raises(ValueError, match="no parameter"):
        util.parse_sweep(f"{launch_params}:blockn=16|64")
    with pytest.raises(ValueError):
        util.parse_sweep(launch_params)


def test_build_arms(tmp_path):
    launch_params = _make_param_cand(tmp_path)
    arms, params = util.build_arms(
        [f"one={launch_params}:warps=4", "baseline"],
        [f"{launch_params}:block_n=16|64"], max_arms=24,
    )
    assert list(arms) == ["baseline", "one", "launch_params[block_n=16]",
                          "launch_params[block_n=64]"]
    assert arms["baseline"] is None
    assert params == {"one": {"warps": 4}, "launch_params[block_n=16]": {"block_n": 16},
                      "launch_params[block_n=64]": {"block_n": 64}}
    with pytest.raises(ValueError, match="max-arms"):
        util.build_arms([], [f"{launch_params}:block_n=1|2|3,per_cu=1|2"], max_arms=5)
    with pytest.raises(ValueError, match="duplicate"):
        util.build_arms([], [f"{launch_params}:block_n=1|1"], max_arms=5)
    plain, none = util.build_arms([], [], 24)
    assert plain == {"baseline": None} and none == {}


def test_candidate_params(tmp_path):
    launch_params = _make_param_cand(tmp_path)
    plain = _make_no_param_cand(tmp_path)
    assert util.candidate_params(launch_params) == {"block_n": None, "warps": None,
                                                    "per_cu": None}
    assert util.candidate_params(str(CAND / "noop.py")) == {"op": None}
    assert util.candidate_params(plain) == {}
    f = tmp_path / "c.py"
    f.write_text("def patch(a, b=2, *, c='x', d=len):\n    pass\n")
    assert util.candidate_params(str(f)) == {"a": None, "b": 2, "c": "x", "d": "len"}
    f.write_text("def patch(**kw):\n    pass\n")
    assert util.candidate_params(str(f)) is None
    util.check_params(str(f), {"anything": 1}, "x")  # unknown: not refused here
    with pytest.raises(ValueError):
        util.check_params(plain, {"a": 1}, "x")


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


def test_swap_params_plumbing(monkeypatch, tmp_path):
    import types

    launch_params = _make_param_cand(tmp_path)
    plain = _make_no_param_cand(tmp_path)
    target = types.SimpleNamespace(block_n=16, fn=None)
    monkeypatch.setitem(sys.modules, "hot_param_target", target)
    ext = _real_ext(monkeypatch)
    w = ext.StrixHotSwap()
    w._strix_patch(launch_params, {"block_n": 64, "warps": None})
    st = w._strix_st()
    assert st["params"] == {"block_n": 64, "warps": None}
    assert st["candidate"] == "launch_params"
    assert target.block_n == 64
    assert target.fn() == (64, None, None)
    assert ext._counters()[0]["total"] == 1
    w._strix_undo()
    assert st["params"] is None
    w._strix_patch(launch_params)  # defaults: unchanged
    assert target.block_n is None and st["params"] is None
    w._strix_undo()
    for path, params, match in (
        (launch_params, {"bogus": 1}, "takes params"),
        (launch_params, {"block_n": [1, 2]}, "JSON scalars"),
        (str(CAND / "noop.py"), {"block_n": 1}, "takes params"),
        (plain, {"block_n": 1}, "does not accept"),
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


def test_core_candidates_flags():
    def flags(name):
        tree = ast.parse((CAND / f"{name}.py").read_text())
        return {t.id: n.value.value for n in tree.body if isinstance(n, ast.Assign)
                for t in n.targets if isinstance(t, ast.Name)
                and isinstance(n.value, ast.Constant)}

    assert flags("hip_op").get("RECAPTURE_ONLY") is True
    assert "EAGER_ONLY" not in flags("hip_op")
    assert flags("hip_op_eager").get("RECAPTURE_ONLY") is True
    assert flags("hip_op_eager").get("EAGER_ONLY") is True
    assert flags("noop").get("RECAPTURE_ONLY") is True
    assert flags("strix_optime").get("RECAPTURE_ONLY") is True
    assert flags("strix_optime").get("EAGER_ONLY") is True


def test_job_round_trip_and_validation(tmp_path):
    launch_params = _make_param_cand(tmp_path)
    job = util.Job(out="profiles/x.json", arms=["baseline", f"a={launch_params}:block_n=64"],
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


def test_plan_job_messages(tmp_path):
    """plan_job raises the one-shot messages (hot_ab.py exits with them)."""
    launch_params = _make_param_cand(tmp_path)
    with pytest.raises(ValueError, match="--no-recapture x: not a candidate arm"):
        util.plan_job(util.Job(out="o", no_recapture=["x"]))
    with pytest.raises(ValueError, match="--min-rounds must be >= 2"):
        util.plan_job(util.Job(out="o", eliminate=True, rounds=3, min_rounds=1))
    with pytest.raises(ValueError, match="--primary/--min-rounds"):
        util.plan_job(util.Job(out="o", eliminate=True, primary="bogus"))
    plan = util.plan_job(util.Job(out="o", arms=[f"a={launch_params}:block_n=64"],
                                  stop_when_decided=True))
    assert plan["arms"] == {"baseline": None, "a": launch_params}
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
        hot_ab.main(["--submit", str(tmp_path), "--recipe", "raon-1-mini-df2",
                     "--gpu-util", "0.6", "--out", "x.json"])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "--recipe, --gpu-util: engine settings" in err and "--serve" in err
    with pytest.raises(SystemExit) as e:
        hot_ab.main(["--serve", str(tmp_path), "--recipe", "raon-1-mini-df2", "--rounds", "3"])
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
    server = hot_ab.Server(spool, "raon-1-mini-df2", 900)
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


# -- workload choice ----------------------------------------------------------


def test_metric_names_per_workload():
    both = util.metric_names([2048, 8192], [1, 4], spec=True)
    assert util.metric_names([2048, 8192], [1, 4], True, "both") == both
    pre = util.metric_names([2048, 8192], [1, 4], True, "prefill")
    assert pre == ["prefill_s_2048", "prefill_wall_s_2048", "prefill_s_8192", "prefill_wall_s_8192"]
    dec = util.metric_names([2048, 8192], [1, 4], True, "decode")
    assert dec == [m for m in both if not m.startswith("prefill")]
    assert util.default_primary([2048, 8192], [4, 1], "prefill") == "prefill_s_2048"
    assert util.default_primary([2048, 8192], [4, 1], "decode") == "decode_tok_s_b4_ctx2048"
    assert util.metric_cell("accept_b4_ctx8192") == {"kind": "decode", "depth": 8192, "batch": 4}
    assert util.metric_cell("prefill_wall_s_2048") == {"kind": "prefill", "depth": 2048}
    with pytest.raises(ValueError):
        util.metric_cell("decode_tok_s_2048")


def test_plan_workload_primary_and_refusals():
    plan = util.plan_job(util.Job(out="o", workload="prefill", eliminate=True))
    assert plan["sequential"]["primary"] == "prefill_s_2048"
    assert plan["sequential"]["direction"] == -1  # seconds: lower is better
    plan = util.plan_job(util.Job(out="o", workload="decode", stop_when_decided=True))
    assert plan["sequential"]["primary"] == "decode_tok_s_b1_ctx2048"
    # accept_* passes the plan (whether there is a draft is known at run time)
    util.plan_job(util.Job(out="o", eliminate=True, primary="accept_b4_ctx8192"))
    for job, match in (
        (util.Job(out="o", workload="decode", prefill_reps=3), "--workload decode times no prefill"),
        (util.Job(out="o", workload="prefill", batches=[1, 8]), "--batches: --workload prefill"),
        (util.Job(out="o", workload="prefill", decode_steps=64), "--decode-steps: --workload pref"),
        (util.Job(out="o", workload="prefill", eliminate=True, primary="decode_tok_s_b1_ctx2048"),
         "not a metric of this workload"),
        (util.Job(out="o", workload="decode", eliminate=True, primary="prefill_s_2048"),
         "not a metric of this workload"),
        (util.Job(out="o", eliminate=True, primary="decode_tok_s_b2_ctx2048"),
         "not a metric of this workload"),
        (util.Job(out="o", workload="prefill", eliminate=True, primary="accept_b1_ctx2048"),
         "not a metric of this workload"),
    ):
        with pytest.raises(ValueError, match=match):
            util.plan_job(job)
    for field, bad in (("workload", "bogus"), ("prefill_reps", 0), ("screen", -1),
                       ("screen_steps", 0), ("screen_keep", 0), ("hip", [])):
        with pytest.raises(ValueError, match=f"job: {field}="):
            util.Job.from_dict({**util.Job(out="o").to_dict(), field: bad})


def test_limit_errors_prefill_workload():
    limits = {"max_model_len": 9000, "max_num_seqs": 2, "max_num_batched_tokens": 8192,
              "spec_tokens": 0, "draft": False}
    job = util.Job(out="o", depths=[8192], workload="prefill")
    plan = util.plan_job(util.Job(out="o", depths=[8192], workload="prefill", eliminate=True))
    assert util.limit_errors(job, plan, limits) == []  # no batch 4, no decode steps
    errs = util.limit_errors(util.Job(out="o", depths=[8192]), {"sequential": None}, limits)
    assert any("batch 4 > the server's max_num_seqs 2" in e for e in errs)
    errs = util.limit_errors(util.Job(out="o", depths=[9000], workload="prefill"),
                             {"sequential": None}, limits)
    assert errs == ["depth 9000 + 1 > the server's max_model_len 9000"]


# -- screening stage ----------------------------------------------------------


def _cands(tmp_path, *names):
    out = []
    for n in names:
        p = tmp_path / f"{n}.py"
        p.write_text('"""test candidate"""\ndef patch():\n    return lambda: None\n')
        out.append(f"{n}={p}")
    return out


def test_plan_screen_alpha_accounting(tmp_path):
    arms = ["baseline", *_cands(tmp_path, "a", "b")]
    plain = util.plan_job(util.Job(out="o", arms=arms, eliminate=True, rounds=8, min_rounds=3))
    assert plain["screen"] is None
    assert plain["sequential"]["planned_looks"] == 6 and "screen_looks" not in plain["sequential"]
    assert plain["sequential"]["alpha_look"] == util.look_alpha(0.05, 8, 3)
    both = util.plan_job(util.Job(out="o", arms=arms, eliminate=True, rounds=8, min_rounds=3,
                                  screen=4))
    assert both["sequential"]["planned_looks"] == 7 and both["sequential"]["screen_looks"] == 1
    assert both["sequential"]["alpha_look"] == pytest.approx(0.05 / 7)
    assert both["screen"]["alpha_look"] == pytest.approx(0.05 / 7)
    only = util.plan_job(util.Job(out="o", arms=arms, screen=3))
    assert only["sequential"] is None
    assert only["screen"]["alpha_look"] == 0.05 and only["screen"]["planned_looks"] == 1


def test_plan_screen_cell(tmp_path):
    arms = ["baseline", *_cands(tmp_path, "a")]
    s = util.plan_job(util.Job(out="o", arms=arms, screen=5, screen_steps=32, screen_keep=2,
                               primary="decode_ms_b4_ctx8192"))["screen"]
    assert (s["workload"], s["depths"], s["batches"], s["decode_steps"]) == (
        "decode", [8192], [4], 32)
    assert s["primary"] == "decode_ms_b4_ctx8192" and s["direction"] == -1 and s["keep"] == 2
    s = util.plan_job(util.Job(out="o", arms=arms, screen=3))["screen"]
    assert s["decode_steps"] == 128 and s["batches"] == [1] and s["depths"] == [2048]
    s = util.plan_job(util.Job(out="o", arms=arms, screen=3, workload="prefill",
                               prefill_reps=5))["screen"]
    assert (s["workload"], s["depths"], s["batches"], s["prefill_reps"]) == (
        "prefill", [2048], [], 5)
    assert s["primary"] == "prefill_s_2048"


def test_plan_screen_refusals(tmp_path):
    arms = ["baseline", *_cands(tmp_path, "a")]
    for job, match in (
        (util.Job(out="o", arms=arms, screen=2), "give >= 3 rounds"),
        (util.Job(out="o", arms=arms, screen=1), "give >= 3 rounds"),
        (util.Job(out="o", screen=3), "no candidate arm to screen"),
        (util.Job(out="o", arms=arms, screen_steps=16), "go with --screen N"),
        (util.Job(out="o", arms=arms, screen_keep=1), "go with --screen N"),
        (util.Job(out="o", arms=arms, screen=3, screen_steps=256), "> --decode-steps 128"),
        (util.Job(out="o", arms=arms, screen=3, screen_steps=16, primary="prefill_s_2048"),
         "a prefill metric"),
        (util.Job(out="o", arms=arms, screen=3, primary="bogus"), "--primary/--min-rounds"),
    ):
        with pytest.raises(ValueError, match=match):
            util.plan_job(job)
    assert util.MIN_SCREEN_ROUNDS == 3


def test_screen_drop_rule_and_keep():
    rounds = _seq_rounds({"baseline": 0, "slow": -0.10, "slower": -0.2, "same": 0.0,
                          "fast": 0.05}, 4, 0.002)
    alive = ["baseline", "slow", "slower", "same", "fast"]
    dec = util.sequential_decision(rounds, alive, P, 0.05, 0.005)
    dropped = util.screen_drop(dec, alive, keep=None)
    assert set(dropped) == {"slow", "slower"}
    assert dropped["slow"]["reason"].startswith("interval entirely worse")
    assert dropped["slow"]["n"] == 4 and dropped["slow"]["alpha"] == 0.05
    kept1 = util.screen_drop(dec, alive, keep=1)
    assert set(kept1) == {"slow", "slower", "same"}
    assert "not among the 1 best" in kept1["same"]["reason"]
    assert util.screen_drop(dec, alive, keep=5) == dropped
    # every arm worse: the best of them stays (the --eliminate rule)
    rounds = _seq_rounds({"baseline": 0, "a": -0.10, "b": -0.2}, 4, 0.002)
    dec = util.sequential_decision(rounds, ["baseline", "a", "b"], P, 0.05, 0.005)
    assert set(util.screen_drop(dec, ["baseline", "a", "b"], None)) == {"b"}


def test_screen_null_false_drop():
    """2000 screens of 4 rounds, 3 arms equal to the baseline, the screen as
    the only look (alpha 0.05): a null arm is dropped in about 2.5 % of them
    (the one-sided half of the two-sided interval, a little less for the
    best-arm exemption; Monte Carlo SE 0.2 %)."""
    import random

    rng = random.Random(7)
    drops = 0
    for _ in range(2000):
        alive = ["baseline", "a0", "a1", "a2"]
        rs = []
        for r in range(4):
            shift = rng.gauss(0, 0.02)
            for a in alive:
                rs.append({"round": r, "arm": a,
                           "metrics": {P: 100 * (1 + shift + rng.gauss(0, 0.01))}})
        dec = util.sequential_decision(rs, alive, P, 0.05, 0.005)
        drops += len(util.screen_drop(dec, alive, None))
    assert 0.015 < drops / (2000 * 3) < 0.033


# -- run_job against a fake engine ------------------------------------------


class _LP:
    def __init__(self, v):
        self.logprob = v


class _EngineSession:
    """A Session whose engine is simulated: token ids depend on the prompt
    only, times on the arm swapped in (candidate file stem -> (prefill
    factor, decode step factor)) with 0.1 % noise."""

    recipe, kwargs, env, ignored = "fake", {"model": "/models/x"}, {}, []
    max_seqs, check_bs = None, 4
    spec, per_step, budget, max_len = None, 1, 8192, 100000
    build_s, t_start = 1.0, 0.0

    def __init__(self, factors):
        import random

        self.factors, self.arm, self.clock = factors, "baseline", 0.0
        self.rng = random.Random(3)
        self.vinfo = {"image": "fake"}
        self.refs = {}
        self.llm = type("L", (), {"get_tokenizer": lambda s: [0] * 50000})()
        self.prefills = 0

    def sp(self, n, **kw):
        return {"n": n, **kw}

    def gen(self, prompts, sps):
        import types

        sps = sps if isinstance(sps, list) else [sps] * len(prompts)
        fp, fd = self.factors.get(self.arm, (1.0, 1.0))
        noise = lambda: 1 + self.rng.gauss(0, 0.001)  # noqa: E731
        pre = 1e-4 * len(prompts[0]) * fp * noise()
        step = 0.01 * (1 + 0.1 * len(prompts)) * fd * noise()
        t, first, outs = self.clock, self.clock + pre, []
        self.prefills += all(s["n"] == 1 for s in sps)
        for p, s in zip(prompts, sps):
            n = s["n"]
            lps = [{1: _LP(-0.1), 2: _LP(-2.0)} for _ in range(n)] if s.get("logprobs") else None
            m = types.SimpleNamespace(scheduled_ts=t, first_token_ts=first,
                                      last_token_ts=first + step * (n - 1), num_preemptions=0)
            shift = 1 if self.arm.startswith("div") else 0  # "div*" arms diverge
            outs.append(types.SimpleNamespace(
                outputs=[types.SimpleNamespace(token_ids=[(sum(p[:8]) + i + shift) % 997
                                                          for i in range(n)], logprobs=lps)],
                metrics=m))
        self.clock = first + step * max(s["n"] for s in sps) + 1
        return outs, pre

    def spec_counts(self):
        return 0.0, 0.0

    def state(self):
        return {"counters": [{"name": "op", "total": 1, "capture": 1, "compiling": 0}]}

    def rpc(self, method, *a, **kw):
        if method == "strix_swap" and Path(a[0]).stem.startswith("rej"):  # "rej*": refused
            raise RuntimeError("strix_swap: the model is compiled; pass --recompile")
        self.arm = Path(a[0]).stem if method == "strix_swap" else "baseline"
        return {"mode": "recapture", "swap_s": 0.1, "release_s": 0.01, "capture_s": 0.05,
                "graph_bytes": 2 ** 20, "capture_calls": 1, "num_capture_descs": 3,
                "graphs_of": self.arm, "gpu_mem_after": {"free": 2 ** 30}, "eager_only": False}


def _run_fake(tmp_path, capsys, factors, arms, **job_kw):
    hot_ab = _hot_ab()
    kw = {"depths": [64, 128], "check_depth": 64, "check_prompts": 1, "check_tokens": 8,
          **({} if job_kw.get("workload") == "prefill" else {"batches": [1, 2],
                                                             "decode_steps": 16}), **job_kw}
    job = util.Job(out=str(tmp_path / "r.json"), arms=["baseline", *_cands(tmp_path, *arms)],
                   **kw)
    plan = util.plan_job(job)
    session = _EngineSession(factors)
    settings = hot_ab.job_settings(session, job, plan)
    code = hot_ab.run_job(session, job, plan, settings)
    out = capsys.readouterr().out
    return code, json.loads(Path(job.out).read_text()), out, session


def test_run_job_screen_drops_losers(tmp_path, capsys):
    code, data, out, _ = _run_fake(
        tmp_path, capsys, {"fast": (1, 0.95), "slow": (1, 1.25), "same": (1, 1.0)},
        ["fast", "slow", "same"], rounds=3, screen=3, screen_steps=8)
    assert code == 0
    sc = data["screen"]
    assert set(sc) >= {"rounds", "summary", "dropped", "survivors"}
    assert len(sc["rounds"]) == 3 * 4 and {r["round"] for r in sc["rounds"]} == {0, 1, 2}
    # the screen times the primary's cell only, with --screen-steps
    assert all(set(r["metrics"]) == {"decode_tok_s_b1_ctx64", "decode_ms_b1_ctx64"}
               for r in sc["rounds"])
    assert set(sc["dropped"]) == {"slow"} and sc["survivors"] == ["baseline", "fast", "same"]
    assert data["arms"]["slow"]["status"] == "dropped_in_screen"
    assert data["arms"]["slow"]["screen"]["alpha"] == 0.05
    assert data["settings"]["screen"]["rounds"] == 3
    # the main rounds: survivors only, full workload, no screen record mixed in
    assert len(data["rounds"]) == 3 * 3 and "slow" not in {r["arm"] for r in data["rounds"]}
    assert "slow" not in data["summary"]["paired"]
    assert "prefill_s_128" in data["rounds"][0]["metrics"]
    assert "HOTAB DROPPED slow in the screen: interval entirely worse" in out
    assert "HOTAB screen: 2 of 3 candidate arms go on (fast, same)" in out
    assert [s["round"] for s in data["swaps"] if str(s["round"]).startswith("screen")]


def test_run_job_screen_keep_and_all_dropped(tmp_path, capsys):
    code, data, out, _ = _run_fake(
        tmp_path, capsys, {"fast": (1, 0.95), "same": (1, 1.0)}, ["fast", "same"],
        rounds=2, screen=3, screen_keep=1, eliminate=True, min_rounds=2)
    assert set(data["screen"]["dropped"]) == {"same"}
    assert data["settings"]["sequential"]["planned_looks"] == 2  # 1 main look + the screen
    assert "the screen one of them" in out
    # A lone candidate is the best arm: worse, but never dropped (the
    # --eliminate rule); the main rounds measure it.
    code, data, out, _ = _run_fake(tmp_path, capsys, {"slow": (1, 1.3)}, ["slow"],
                                   rounds=2, screen=3)
    assert data["screen"]["survivors"] == ["baseline", "slow"]
    assert data["screen"]["look"]["arms"]["slow"]["verdict"] == "worse"
    assert len(data["rounds"]) == 4 and code == 0


def test_run_job_prefill_workload_reps(tmp_path, capsys):
    code, data, out, session = _run_fake(
        tmp_path, capsys, {"pfast": (0.8, 1.0), "pslow": (1.3, 1.0)}, ["pfast", "pslow"],
        rounds=3, workload="prefill", prefill_reps=3, eliminate=True, min_rounds=2)
    assert data["settings"]["workload"] == "prefill" and data["settings"]["prefill_reps"] == 3
    r0 = data["rounds"][0]
    assert set(r0["metrics"]) == {"prefill_s_64", "prefill_wall_s_64", "prefill_s_128",
                                  "prefill_wall_s_128"}
    import statistics

    for r in data["rounds"]:
        s = r["prefill_samples"]["prefill_s_128"]
        assert len(s) == 3 and r["metrics"]["prefill_s_128"] == statistics.median(s)
    seq = data["summary"]["sequential"]
    assert seq["primary"] == "prefill_s_64" and "pslow" in seq["eliminated"]
    assert "(median of 3:" in out
    # correctness still decodes: the reference check ran with logprobs
    assert data["baseline_vs_baseline"]["status"] == "identical"
    assert data["arms"]["pfast"]["status"] == "identical"


def test_run_job_default_shape(tmp_path, capsys, monkeypatch):
    """Default flags: no new keys in the settings, results or round records."""
    import os

    for k in list(os.environ):
        if k.startswith(("STRIX_", "VLLM_", "RAON_")):
            monkeypatch.delenv(k, raising=False)
    code, data, out, _ = _run_fake(tmp_path, capsys, {"same": (1, 1)}, ["same"], rounds=2)
    assert code == 0
    assert list(data) == ["settings", "image", "arms", "rounds", "summary", "versions",
                          "engine_build_s", "time_to_first_result_s", "total_s",
                          "baseline_vs_baseline", "swaps", "startup_state"]
    assert 0 < data["total_s"]
    assert list(data["settings"]) == [
        "recipe", "llm_kwargs", "recipe_env", "ignored_flags", "arms", "arm_params", "rounds",
        "depths", "batches", "decode_steps", "text_file", "recompile", "no_recapture",
        "allow_divergence", "seed", "check", "sequential"]
    round_keys = [k for k in data["rounds"][0] if k not in ("telemetry", "host_mem_after")]
    assert round_keys == ["round", "arm", "metrics", "invalid", "check", "swap_s",
                          "counters_before", "counters_after", "wall_s"]
    assert "screen" not in out


def test_run_job_no_candidate_qualified(tmp_path, capsys):
    """Candidates given, none qualified: no rounds (no baseline-only rounds),
    results saved with the rejections, one HOTAB line, exit 1."""
    code, data, out, _ = _run_fake(tmp_path, capsys, {}, ["rej1", "rej2"], rounds=5)
    assert code == 1 and data["rounds"] == []
    assert data["summary"]["rounds_skipped"] == "no candidate arm qualified"
    assert {a: data["arms"][a]["status"] for a in ("rej1", "rej2")} == {
        "rej1": "rejected", "rej2": "rejected"}
    assert "pass --recompile" in data["arms"]["rej1"]["error"]
    assert (f"HOTAB no candidate arm qualified (2 rejected, 0 excluded of 2): no rounds run; "
            f"results {tmp_path / 'r.json'}") in out
    assert "round 0 order" not in out and "round=0" not in out
    # rejected and excluded (diverged) together; the screen is skipped the same way
    code, data, out, _ = _run_fake(tmp_path, capsys, {}, ["rej", "div"], rounds=3, screen=3)
    assert code == 1 and data["rounds"] == [] and "screen" not in data
    assert data["arms"]["div"]["status"] == "diverged"
    assert "no candidate arm qualified (1 rejected, 1 excluded of 2)" in out
    assert "screen" not in out.replace("--screen", "")
    # one qualified arm: the rounds run (exit 1 for the rejected one)
    code, data, out, _ = _run_fake(tmp_path, capsys, {}, ["rej", "same"], rounds=2)
    assert code == 1 and len(data["rounds"]) == 4 and "no candidate arm qualified" not in out


def test_run_job_baseline_only_runs_its_rounds(tmp_path, capsys):
    """--arm baseline alone (across-session comparisons) is not 'no
    candidate qualified': its rounds run."""
    code, data, out, _ = _run_fake(tmp_path, capsys, {}, [], rounds=3)
    assert code == 0 and [r["arm"] for r in data["rounds"]] == ["baseline"] * 3
    assert "no candidate arm qualified" not in out
    assert "rounds_skipped" not in data["summary"]


def test_primary_checked_without_sequential_options(tmp_path, capsys):
    """--primary is checked whenever given, not only with --eliminate,
    --stop-when-decided or --screen."""
    for job, match in (
        (util.Job(out="o", workload="prefill", primary="decode_tok_s_b1_ctx2048"),
         r"--primary decode_tok_s_b1_ctx2048: not a metric of this workload \(prefill_s_2048, "),
        (util.Job(out="o", workload="decode", primary="prefill_s_2048"),
         "not a metric of this workload"),
        (util.Job(out="o", primary="decode_tok_s_b2_ctx2048"), "not a metric of this workload"),
        (util.Job(out="o", primary="bogus"), "--primary/--min-rounds"),
    ):
        with pytest.raises(ValueError, match=match):
            util.plan_job(job)
    plan = util.plan_job(util.Job(out="o", primary="accept_b1_ctx2048"))  # draft: run time
    assert plan["sequential"] is None and plan["screen"] is None
    util.plan_job(util.Job(out="o", workload="prefill", primary="prefill_s_8192"))
    # the server's limits know whether there is a draft
    limits = {"max_model_len": 16384, "draft": False}
    errs = util.limit_errors(util.Job(out="o", primary="accept_b1_ctx2048"), plan, limits)
    assert errs and "--primary accept_b1_ctx2048: not a metric of this workload" in errs[0]
    assert util.limit_errors(util.Job(out="o", primary="accept_b1_ctx2048"), plan,
                             {**limits, "draft": True}) == []
    # the one-shot run stops before the engine starts
    hot_ab = _hot_ab()
    with pytest.raises(SystemExit) as e:
        hot_ab.main(["--recipe", "raon-1-mini-df2", "--out", str(tmp_path / "x.json"),
                     "--workload", "prefill", "--primary", "decode_tok_s_b1_ctx2048"])
    assert "--primary decode_tok_s_b1_ctx2048: not a metric of this workload" in str(e.value.code)
    # and at run time, without a draft, accept_* is refused before any round
    with pytest.raises(SystemExit, match="--primary accept_b1_ctx64: not a metric"):
        _run_fake(tmp_path, capsys, {}, ["same"], rounds=1, primary="accept_b1_ctx64")


def test_run_job_decode_workload(tmp_path, capsys):
    _, data, out, session = _run_fake(tmp_path, capsys, {}, ["same"], rounds=1,
                                      workload="decode")
    assert not any(m.startswith("prefill") for r in data["rounds"] for m in r["metrics"])
    assert "prefill_s_" not in out


# -- .hip arms ----------------------------------------------------------------

DECODE_OP = "inkling_rel_attn_decode"


def _hip_root(tmp_path):
    """A checkout for resolve_hip_arms: this one's csrc and bench, its own
    profiles/."""
    root = tmp_path / "repo"
    root.mkdir()
    for d in ("csrc", "bench"):
        (root / d).symlink_to(ROOT / d)
    src = ROOT / "csrc" / "attn" / "inkling_rel_attn_decode_bf16.hip"
    copy = tmp_path / "mine.hip"
    copy.write_text(src.read_text() + "\n// edited\n")
    return root, copy


def test_split_arm_and_hip_specs(tmp_path):
    assert util.split_arm("a=x.py:k=1") == ("a", "=", "x.py:k=1")
    assert util.split_arm("k[D=A=1]=x.py:lib=/a.so") == ("k[D=A=1]", "=", "x.py:lib=/a.so")
    assert util.split_arm("baseline") == ("baseline", "", "")
    assert util.map_spec_path("k[D=A=1]=x.py:lib=a", lambda p: "/r/" + p) == "k[D=A=1]=/r/x.py:lib=a"
    hip = tmp_path / "k.hip"
    hip.write_text("// k\n")
    extra = tmp_path / "e.hip"
    extra.write_text("// e\n")
    a = util.parse_hip_arm(f"n={hip}:op=foo,D=A=1;B,extra={extra},eager=1")
    assert (a.name, a.src, a.op, a.defines, a.extra, a.eager) == (
        "n", str(hip), "foo", ["A=1", "B"], [str(extra)], True)
    assert util.parse_hip_arm(f"n={hip}").defines == []
    for bad, match in ((f"n={hip}:lib=x", "takes op, D, extra, eager"),
                       (f"n={hip}:D=1A", "not NAME or NAME=VAL"),
                       (f"n={hip}:extra=/no/such.hip", "no file"),
                       (f"n={hip}:eager=maybe", "true/false"),
                       ("n=/no/such.hip", "no file")):
        with pytest.raises(ValueError, match=match):
            util.parse_hip_arm(bad)
    arms = util.parse_hip_sweep(f"{hip}:D=A=1|A=2;B=3")
    assert [(x.name, x.defines) for x in arms] == [("k[D=A=1]", ["A=1"]),
                                                   ("k[D=A=2;B=3]", ["A=2", "B=3"])]
    with pytest.raises(ValueError, match="resolve_hip_arms"):
        util.parse_arm(f"n={hip}")
    with pytest.raises(ValueError, match="resolve_hip_arms"):
        util.parse_sweep(f"{hip}:D=A|B")


def test_resolve_hip_arms_build(tmp_path):
    root, copy = _hip_root(tmp_path)
    eager_src = tmp_path / f"{DECODE_OP}.hip"  # op from the stem
    eager_src.write_text(copy.read_text())
    built, lines = [], []

    def fake_build(spec, out):
        built.append(spec)
        return {"lib": spec.library(out), "built": True, "pch": "warm"}

    job = util.Job(out="o", arms=["baseline", f"mine={copy}:D=X=1", f"pf={eager_src}:eager=1"],
                   sweeps=[f"{copy}:D=X=1|X=2"])
    new = util.resolve_hip_arms(job, root, "build", lib_root="/work", build=fake_build,
                                log=lines.append)
    assert [s.op for s in built] == [DECODE_OP] * 4  # the copy: the one op it defines
    assert built[0].defines == ("X=1",) and built[2].tag == built[0].tag  # same build twice
    tag = built[0].tag
    assert new.arms[0] == "baseline"
    assert new.arms[1] == (f"mine={root}/{util.HIP_CANDIDATE}:lib=/work/profiles/hot-ab/hip/"
                           f"{DECODE_OP}_{tag}.so")
    assert new.arms[2].startswith(f"pf={root}/{util.HIP_CANDIDATE_EAGER}:lib=/work/")
    assert [a.partition("=")[0] for a in new.arms[3:]] == ["mine[D", "mine[D"]
    assert [util.split_arm(a)[0] for a in new.arms[3:]] == ["mine[D=X=1]", "mine[D=X=2]"]
    assert new.sweeps == []
    assert new.hip["mine"] == {"src": str(copy), "op": DECODE_OP, "defines": ["X=1"],
                               "extra": [], "eager": False, "tag": tag,
                               "lib": f"profiles/hot-ab/hip/{DECODE_OP}_{tag}.so"}
    assert any("built in" in s and "precompiled headers: warm" in s for s in lines)
    plan = util.plan_job(new)  # the rewritten arms plan like hand-written hip_op arms
    assert plan["arm_params"]["mine"] == {"lib": f"/work/profiles/hot-ab/hip/{DECODE_OP}_{tag}.so"}
    # a library outside the checkout is refused
    with pytest.raises(ValueError, match="outside the checkout"):
        util.resolve_hip_arms(job, root, "build", out=tmp_path / "elsewhere", build=fake_build,
                              log=lines.append)
    assert util.resolve_hip_arms(util.Job(out="o"), root, "build", build=fake_build) == \
        util.Job(out="o")


def test_resolve_hip_arms_lookup(tmp_path):
    root, copy = _hip_root(tmp_path)
    job = util.Job(out="o", arms=["baseline", f"mine={copy}:D=X=1;Y"])
    with pytest.raises(ValueError) as e:
        util.resolve_hip_arms(job, root, "lookup", log=lambda s: None)
    msg = str(e.value)
    assert "no side library built yet for arm mine" in msg
    assert (f"python bench/model/hot_hip_build.py --op {DECODE_OP} --src {copy} -D X=1 -D Y"
            in msg)
    assert "--submit" in msg
    import hot_hip_build as hb

    spec = hb.plan(DECODE_OP, copy, (), ["X=1", "Y"], root / "csrc")
    lib = spec.library(root / util.HIP_OUT)
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"")
    lib.with_suffix(".so.json").write_text("{}")
    new = util.resolve_hip_arms(job, root, "lookup", log=lambda s: None)
    assert new.arms[1] == f"mine={root}/{util.HIP_CANDIDATE}:lib={lib}"
    assert new.hip["mine"]["tag"] == spec.tag


def test_resolve_hip_arms_relative_extra(tmp_path):
    root, copy = _hip_root(tmp_path)
    extra = root / "extra_helper.hip"
    extra.write_text("// extra helper\n")
    job = util.Job(out="o", arms=["baseline", f"m={copy}:extra=extra_helper.hip"])
    found = util.hip_arms(job, root=root)
    assert found[0][1].extra == [str(extra.resolve())]


def test_submit_builds_hip_arms(tmp_path, monkeypatch, capsys):
    """--submit: no server -> NO_SERVER before any build; with a server the
    arm is built on the host and queued as hip_op.py with the library as the
    server sees the checkout."""
    hot_ab = _hot_ab()
    _, copy = _hip_root(tmp_path)
    calls = []

    def fake_build(spec, out):
        calls.append(spec)
        return {"lib": spec.library(out), "built": True, "pch": "warm"}

    monkeypatch.setattr(hot_ab.hip_build, "build", fake_build)
    spool = util.Spool(tmp_path / "spool")
    argv = ["--submit", str(spool.root), "--arm", "baseline", "--arm", f"mine={copy}",
            "--out", "profiles/x.json"]
    assert hot_ab.main(argv) == hot_ab.NO_SERVER and calls == []
    spool.create()
    spool.write_server({"heartbeat": 1e18, "state": "idle", "root": "/work", "limits": {}})
    monkeypatch.setattr(hot_ab, "follow", lambda spool, jid: 0)
    assert hot_ab.main(argv) == 0 and len(calls) == 1
    rec = json.loads(spool.pending()[0].read_text())
    job = util.Job.from_dict(rec["job"])
    assert job.arms[1] == (f"mine={util.HIP_CANDIDATE}:lib=/work/profiles/hot-ab/hip/"
                           f"{DECODE_OP}_{calls[0].tag}.so")
    assert job.hip["mine"]["tag"] == calls[0].tag
    assert "HOTAB hip arm=mine" in capsys.readouterr().out


def test_one_shot_missing_hip_library_stops_before_the_engine(tmp_path):
    hot_ab = _hot_ab()
    _, copy = _hip_root(tmp_path)
    with pytest.raises(SystemExit) as e:
        hot_ab.main(["--recipe", "raon-1-mini-df2", "--arm", "baseline", "--arm", f"m={copy}",
                     "--out", str(tmp_path / "x.json")])
    assert "hot_hip_build.py --op inkling_rel_attn_decode" in str(e.value.code)


def test_new_flags_reach_the_job():
    hot_ab = _hot_ab()
    args = hot_ab.build_parser().parse_args(
        ["--out", "x", "--screen", "4", "--screen-steps", "32", "--screen-keep", "2",
         "--workload", "prefill", "--prefill-reps", "5"])
    job = hot_ab.job_from_args(args)
    assert (job.screen, job.screen_steps, job.screen_keep, job.workload, job.prefill_reps) == (
        4, 32, 2, "prefill", 5)
    with pytest.raises(SystemExit):
        hot_ab.build_parser().parse_args(["--out", "x", "--workload", "both,decode"])


# -- tracked launcher (bench/model/hot_ab_run.sh) -----------------------------

LAUNCHER = ROOT / "bench" / "model" / "hot_ab_run.sh"
FAKE_DOCKER = """#!/usr/bin/env bash
case "$1" in
  ps) [ -f "$FAKE_PS" ] && cat "$FAKE_PS"; exit 0 ;;
  run) shift; echo "fake docker run $*"; trap 'echo fake got TERM; exit 143' TERM
       for _ in $(seq "${FAKE_TICKS:-1}"); do sleep 0.1; done; exit "${FAKE_RC:-0}" ;;
esac
"""


def _launch(tmp_path, *args, **env):
    import os
    import subprocess

    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / "docker").write_text(FAKE_DOCKER)
    (bindir / "docker").chmod(0o755)
    meminfo = tmp_path / "meminfo"
    if not meminfo.exists():
        meminfo.write_text("MemTotal: 131072000 kB\nMemAvailable: 104857600 kB\n")
    base = {k: v for k, v in os.environ.items() if not k.startswith(("STRIX_", "VLLM_"))}
    base.pop("MODELS", None)
    full = {**base, "PATH": f"{bindir}:{os.environ['PATH']}", "MODELS": str(tmp_path),
            "CACHE": str(tmp_path / "cache"), "STRIX_DRI": "/dev/null", "IDLE_S": "0",
            "POLL_S": "0.2", "MEMINFO": str(meminfo), "FAKE_PS": str(tmp_path / "ps"), **env}
    full = {k: v for k, v in full.items() if v is not None}
    log = tmp_path / "logs" / "run.log"
    r = subprocess.run(["bash", str(LAUNCHER), str(log), *args], env=full,
                       capture_output=True, text=True, timeout=60)
    return r, (log.read_text().splitlines() if log.exists() else [])


def test_launcher_syntax():
    import shutil
    import subprocess

    assert subprocess.run(["bash", "-n", str(LAUNCHER)]).returncode == 0
    if shutil.which("shellcheck"):
        assert subprocess.run(["shellcheck", str(LAUNCHER)]).returncode == 0


def test_launcher_usage_and_models(tmp_path):
    r, _ = _launch(tmp_path)
    assert r.returncode == 2 and "usage" in r.stderr
    r, log = _launch(tmp_path, "python", "x.py", MODELS=None)
    assert r.returncode == 2 and "set MODELS" in r.stderr and log == []
    r, _ = _launch(tmp_path, "python", "x.py", TIMEOUT_S="soon")
    assert r.returncode == 2 and "TIMEOUT_S" in r.stderr


def test_launcher_runs_and_logs_exit_code(tmp_path):
    r, log = _launch(tmp_path, "python", "bench/model/hot_ab.py", "--rounds", "2", FAKE_RC="7")
    assert r.returncode == 7
    assert log[0].startswith("start ") and log[0].endswith("MemAvailable 100 GiB")
    assert log[-1] == "exit 7"
    run = next(line for line in log if line.startswith("fake docker run"))
    assert "-e VLLM_ENABLE_V1_MULTIPROCESSING" in run
    assert "-e STRIX_HOT_IMAGE" in run
    assert run.endswith("python bench/model/hot_ab.py --rounds 2")


def test_launcher_guards_send_sigterm(tmp_path):
    r, log = _launch(tmp_path, "python", "x.py", TIMEOUT_S="1", FAKE_TICKS="200")
    assert r.returncode == 143 and "timeout after TIMEOUT_S 1 s: SIGTERM" in "\n".join(log)
    assert log[-2:] == ["fake got TERM", "exit 143"]
    (tmp_path / "meminfo").write_text("MemAvailable: 10485760 kB\n")  # 10 GiB
    r, log = _launch(tmp_path, "python", "x.py", FAKE_TICKS="200")
    assert r.returncode == 143 and "MemAvailable 10 GiB < MIN_FREE_GIB 20" in "\n".join(log)
    (tmp_path / "meminfo").write_text("MemAvailable: 104857600 kB\n")
    (tmp_path / "ps").write_text("aaa\nbbb\n")  # ours and another one
    r, log = _launch(tmp_path, "python", "x.py", FAKE_TICKS="200")
    assert r.returncode == 143 and "another container started" in "\n".join(log)


def test_launcher_waits_for_idle(tmp_path):
    import threading

    ps = tmp_path / "ps"
    ps.write_text("busy\n")
    threading.Timer(1.5, ps.unlink).start()
    r, log = _launch(tmp_path, "python", "x.py", IDLE_S="1")
    assert r.returncode == 0 and "waiting for the running container" in r.stderr
    assert log[-1] == "exit 0"


# -- compiled models: recompile, RECAPTURE_ONLY, trace counts ------------------


def _reg_module(monkeypatch):
    """Where the test candidates register their counted functions: name ->
    (wrapper, "capture" | "traced" | "none")."""
    import types

    reg = types.ModuleType("hot_test_reg")
    reg.REG = {}

    def traced_fn():  # a function "Dynamo inlined" (test puts its code in _TRACED_CODES)
        return None

    reg.traced_fn = traced_fn
    monkeypatch.setitem(sys.modules, "hot_test_reg", reg)
    return reg


def _reg_cand(tmp_path, name, where, ro=False, fn="lambda: None"):
    p = tmp_path / f"{name}.py"
    p.write_text(
        '"""test candidate"""\n'
        "import sys\n"
        + ("RECAPTURE_ONLY = True\n" if ro else "")
        + "def patch():\n"
        "    from hot_swap_ext import counted\n"
        "    reg = sys.modules['hot_test_reg']\n"
        f"    reg.REG[{name!r}] = (counted({fn}, name={name!r}), {where!r})\n"
        "    def undo():\n"
        f"        reg.REG.pop({name!r}, None)\n"
        "    return undo\n"
    )
    return str(p)


def _fake_worker(monkeypatch, compiled=True, descs=3):
    """StrixHotSwap over a stub engine: _strix_recapture records whether it
    recompiled and runs the registered counted functions as a capture would
    ("capture": called while capturing) and a recompile's trace would
    ("traced": the trace count, only when recompiling)."""
    ext = _real_ext(monkeypatch)
    reg = _reg_module(monkeypatch)
    capturing = {"on": False}
    sys.modules["torch"].cuda.is_current_stream_capturing = lambda: capturing["on"]
    monkeypatch.setattr(ext, "_gpu_mem", lambda: {"free": 0})
    w = ext.StrixHotSwap()
    info = {"compiled": compiled, "compilation_mode": "3", "has_compiled_submodule": compiled,
            "compiled_call_impl": False, "num_capture_descs": descs,
            "cudagraph_mode": "FULL_AND_PIECEWISE", "breakable": False}
    w._strix_compile_info = lambda: dict(info)
    w._strix_check_idle = lambda what: None
    calls: list[bool] = []

    def recapture(recompile):
        calls.append(recompile)
        for f, where in list(reg.REG.values()):
            if where == "traced" and recompile:
                f.strix_counter.total += 1
                f.strix_counter.compiling += 1
            elif where == "capture":
                capturing["on"] = True
                f()
                capturing["on"] = False
        return {"release_s": 0.0, "capture_s": 0.0, "graph_bytes": 0, "free_after_release": 0}

    w._strix_recapture = recapture
    return ext, reg, w, calls


def test_compiled_swap_recompiles_traced_candidates(monkeypatch, tmp_path):
    ext, reg, w, calls = _fake_worker(monkeypatch)
    traced = _reg_cand(tmp_path, "tr", "traced")
    # Without recompile a compiled model refuses the swap before patch() runs.
    with pytest.raises(RuntimeError, match="--recompile is required"):
        w.strix_swap(traced)
    assert reg.REG == {} and calls == []
    # A function traced during the recompile is accepted (never at capture).
    res = w.strix_swap(traced, recompile=True)
    assert calls == [True] and res["mode"] == "recompile"
    assert res["capture_calls"] == 0 and res["traced_calls"] == 1
    assert res["compiled_of"] == "tr" and res["graphs_of"] == "tr"
    # Restores recompile only while the compiled code holds a candidate's trace.
    res = w.strix_restore(recompile=True)
    assert calls[-1] is True and res["mode"] == "recompile" and res["compiled_of"] == "baseline"
    res = w.strix_restore(recompile=True)
    assert calls[-1] is False and res["mode"] == "recapture"
    res = w.strix_restore(recompile=True, force_recompile=True)
    assert calls[-1] is True and res["mode"] == "recompile"
    # Even unasked: a restore over a candidate's trace recompiles.
    w.strix_swap(traced, recompile=True)
    assert w.strix_restore()["mode"] == "recompile"


def test_compiled_swap_refusals_name_the_case(monkeypatch, tmp_path):
    ext, reg, w, calls = _fake_worker(monkeypatch)
    never = _reg_cand(tmp_path, "never", "none")
    with pytest.raises(RuntimeError, match="neither ran during graph capture nor was traced"
                       r".*undone, baseline graphs recaptured"):
        w.strix_swap(never, recompile=True)
    # the failed recompile left the candidate's trace: the fallback recompiled
    assert calls == [True, True] and w._strix_st()["compiled_of"] == "baseline"
    assert w._strix_st()["candidate"] == "baseline" and reg.REG == {}


def test_recapture_only_candidates(monkeypatch, tmp_path):
    ext, reg, w, calls = _fake_worker(monkeypatch)
    moe = _reg_cand(tmp_path, "moe", "capture", ro=True)
    # Outside the trace: a recapture, with or without --recompile.
    for recompile in (False, True):
        res = w.strix_swap(moe, recompile=recompile)
        assert calls[-1] is False and res["mode"] == "recapture"
        assert res["recapture_only"] and res["capture_calls"] == 1
        assert res["compiled_of"] == "baseline"
        assert w.strix_restore(recompile=recompile)["mode"] == "recapture"
    # After a traced candidate the compiled code is the candidate's: the
    # RECAPTURE_ONLY swap recompiles once, and leaves the baseline's trace.
    w.strix_swap(_reg_cand(tmp_path, "tr", "traced"), recompile=True)
    res = w.strix_swap(moe, recompile=True)
    assert calls[-1] is True and res["mode"] == "recompile" and res["compiled_of"] == "baseline"
    assert w.strix_restore(recompile=True)["mode"] == "recapture"


def test_recapture_only_refused_when_traced(monkeypatch, tmp_path):
    ext, reg, w, calls = _fake_worker(monkeypatch)
    # Only traced, never at capture.
    with pytest.raises(RuntimeError, match="never ran during graph capture.*drop RECAPTURE_ONLY"):
        w.strix_swap(_reg_cand(tmp_path, "t1", "traced", ro=True))
    # Traced by a recompile it took part in.
    w.strix_swap(_reg_cand(tmp_path, "tr", "traced"), recompile=True)
    with pytest.raises(RuntimeError, match="RECAPTURE_ONLY, but torch.compile traced"):
        w.strix_swap(_reg_cand(tmp_path, "t2", "traced", ro=True), recompile=True)
    # Runs at capture, but its code was inlined by an earlier compile.
    ext._TRACED_CODES.add(reg.traced_fn.__code__)
    try:
        with pytest.raises(RuntimeError, match="t3 was traced into the compiled graph"):
            w.strix_swap(_reg_cand(tmp_path, "t3", "capture", ro=True,
                                   fn="sys.modules['hot_test_reg'].traced_fn"))
    finally:
        ext._TRACED_CODES.discard(reg.traced_fn.__code__)
    assert w._strix_st()["candidate"] == "baseline"


def test_not_compiled_recompile_flag_unchanged(monkeypatch, tmp_path):
    """Models that are not compiled: the recompile flag is passed through as
    before, whatever the candidate declares."""
    ext, reg, w, calls = _fake_worker(monkeypatch, compiled=False)
    for ro in (False, True):
        cand = _reg_cand(tmp_path, f"c{ro}", "capture", ro=ro)
        assert w.strix_swap(cand)["mode"] == "recapture"
        assert w.strix_swap(cand, recompile=True)["mode"] == "recompile"
        assert w.strix_restore(recompile=True)["mode"] == "recompile"
        assert w.strix_restore(force_recompile=False)["mode"] == "recapture"
    assert calls == [False, True, True, False] * 2
    with pytest.raises(RuntimeError, match="never ran during graph capture"):
        w.strix_swap(_reg_cand(tmp_path, "tr", "traced"))


def test_compile_env_pins_aot_and_disables_the_cache(monkeypatch):
    """_strix_compile_env: vllm.envs answers VLLM_DISABLE_COMPILE_CACHE=1
    inside (its cache would hide an os.environ change), keeps the AOT
    switches at their startup values, and is restored afterwards."""
    import functools
    import types

    ext = _real_ext(monkeypatch)
    values = {"VLLM_DISABLE_COMPILE_CACHE": False, "VLLM_USE_AOT_COMPILE": True,
              "VLLM_USE_MEGA_AOT_ARTIFACT": True, "VLLM_OTHER": 7}
    envs = types.ModuleType("vllm.envs")
    envs.__getattr__ = functools.cache(lambda name: values[name])
    vllm = types.ModuleType("vllm")
    vllm.envs = envs
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.envs", envs)
    w = ext.StrixHotSwap()
    for k in values:  # enable_envs_cache() at engine start
        getattr(envs, k)
    values["VLLM_USE_AOT_COMPILE"] = False  # cached at startup: still True
    with w._strix_compile_env() as pinned:
        assert envs.VLLM_DISABLE_COMPILE_CACHE is True
        assert envs.VLLM_USE_AOT_COMPILE is True and envs.VLLM_USE_MEGA_AOT_ARTIFACT is True
        assert envs.VLLM_OTHER == 7 and pinned["VLLM_DISABLE_COMPILE_CACHE"] is True
    assert envs.VLLM_DISABLE_COMPILE_CACHE is False


def test_counted_under_dynamo():
    """With real torch: Dynamo traces a counted function into a fullgraph
    compile without a graph break or an extra op, the trace is counted once
    (`compiling`), compiled calls are not, eager calls are, and the trace
    log records the wrapped function's code."""
    import subprocess
    import textwrap

    code = textwrap.dedent(f"""
        import sys
        try:
            import torch, torch._dynamo.testing
        except ImportError as e:
            print(e); sys.exit(77)
        sys.path.insert(0, {str(ROOT / "bench" / "model")!r})
        import hot_swap_ext as ext
        assert ext._install_trace_log()

        class Router(torch.nn.Module):
            def forward(self, x):
                return x * 2

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.r = Router()

            def forward(self, x):
                return self.r(x) + 1

        def ops():
            torch.compiler.reset()
            cnt = torch._dynamo.testing.CompileCounterWithBackend("eager")
            f = torch.compile(M(), fullgraph=True, backend=cnt)
            x = torch.ones(4)
            for _ in range(3):
                assert f(x).tolist() == [3.0] * 4
            return cnt

        plain = ops()
        orig = Router.forward
        Router.forward = ext.counted(orig, "Router.forward")
        cnt = ops()
        assert (cnt.frame_count, cnt.op_count) == (plain.frame_count, plain.op_count) == (1, 2)
        assert ext._counters() == [{{"name": "Router.forward", "total": 1, "capture": 0,
                                     "compiling": 1}}], ext._counters()
        assert orig.__code__ in ext._TRACED_CODES
        M()(torch.ones(4))
        assert ext._counters()[0]["total"] == 2 and ext._counters()[0]["compiling"] == 1
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       timeout=600)
    if r.returncode == 77:
        pytest.skip(f"no torch with Dynamo: {r.stdout.strip()}")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]


def test_write_results_owned_by_the_host_user(monkeypatch, tmp_path):
    """As root (the container) the results file and the directories made for
    it go to the owner of the nearest existing parent; otherwise untouched."""
    import os

    st = tmp_path.stat()
    seen = []
    monkeypatch.setattr(os, "chown", lambda p, u, g: seen.append((Path(p), u, g)))
    out = tmp_path / "a" / "b" / "r.json"
    util.write_results(str(out), {}, None, {}, [], {})
    assert out.exists() and (seen == [] or os.geteuid() == 0)
    seen.clear()
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    out2 = tmp_path / "a" / "c" / "r.json"
    util.write_results(str(out2), {}, None, {}, [], {})
    if st.st_uid == 0:
        assert seen == []
    else:
        assert seen == [(tmp_path / "a" / "c", st.st_uid, st.st_gid),
                        (out2, st.st_uid, st.st_gid)]
        seen.clear()
        util.write_results(str(out2), {}, None, {}, [], {})  # rewritten: the file again
        assert seen == [(out2, st.st_uid, st.st_gid)]


def test_hip_op_is_recapture_only_on_compiled_model(monkeypatch, tmp_path):
    """hip_op.py sets RECAPTURE_ONLY = True, so strix_swap(..., recompile=False)
    accepts it on a compiled model without recompiling."""
    import importlib
    import types

    torch, _, _, _ = _make_fake_torch_for_candidates(monkeypatch, ["op_a"])
    # Load real hot_swap_ext over stubbed torch/cuda
    ext = _real_ext(monkeypatch)
    sys.modules["torch"]._C = torch._C
    sys.modules["torch"].library = torch.library
    sys.modules["torch"].ops = torch.ops

    fake_packet = types.SimpleNamespace(
        default=types.SimpleNamespace(_schema="strix_hot_abc::op_a(Tensor x) -> ()")
    )
    torch.ops.strix.op_a = types.SimpleNamespace(
        default=types.SimpleNamespace(_schema="strix::op_a(Tensor x) -> ()")
    )
    monkeypatch.syspath_prepend(str(CAND))
    sys.modules.pop("_hip", None)
    hip_mod = importlib.import_module("_hip")
    monkeypatch.setattr(
        hip_mod,
        "load",
        lambda lib: ({"namespace": "strix_hot_abc", "op": "op_a"}, fake_packet, {"lib": "x.so"}),
    )

    w = ext.StrixHotSwap()
    info = {"compiled": True, "compilation_mode": "3", "has_compiled_submodule": True,
            "compiled_call_impl": False, "num_capture_descs": 1,
            "cudagraph_mode": "FULL_AND_PIECEWISE", "breakable": False}
    w._strix_compile_info = lambda: dict(info)
    w._strix_check_idle = lambda what: None
    monkeypatch.setattr(ext, "_gpu_mem", lambda: {"free": 0})
    monkeypatch.setattr(ext, "_TRACED_CODES", set())

    def recapture(recompile):
        assert not recompile
        sys.modules["torch"].cuda.is_current_stream_capturing = lambda: True
        try:
            for c in ext._COUNTERS:
                c.total += 1
                c.capture += 1
        finally:
            sys.modules["torch"].cuda.is_current_stream_capturing = lambda: False
        return {"release_s": 0.0, "capture_s": 0.0, "graph_bytes": 0, "free_after_release": 0}

    w._strix_recapture = recapture
    res = w.strix_swap(str(CAND / "hip_op.py"), recompile=False, params={"lib": "/tmp/x.so"})
    assert res["mode"] == "recapture" and res["recapture_only"] is True
    assert w.strix_restore()["mode"] == "recapture"


# -- Phase 1B: cached-context workload, KV sizing, disjoint suffixes, reprime --


def test_text_prompts_prefix_suffix_disjoint(tmp_path):
    from text_prompts import TextPrompts

    class _FakeTok:
        def apply_chat_template(self, msgs, **_kw):
            return "<PRE>" + msgs[0]["content"] + "<POST>"

        def encode(self, text, add_special_tokens=False):
            # Deterministic per-character token ids (100..255) for unit tests.
            return [100 + (ord(c) % 150) for c in text]

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("".join(f"word{i} " for i in range(400)), encoding="utf-8")
    tp = TextPrompts(_FakeTok(), str(corpus), seed=7)
    p512 = tp.prefix(512, 0)
    p256 = p512[:256]
    assert len(p512) == 512 and p512[:len(tp.pre)] == tp.pre
    # No closing post tokens at the end of a primed prefix.
    assert p512[-len(tp.post):] != tp.post
    sfx = tp.disjoint_suffix(128, [p512[256:288]])
    assert len(sfx) == 128 and sfx[-len(tp.post):] == tp.post
    assert sfx[:32] != p512[256:288]
    prompt = p256 + sfx
    assert prompt[:256] == p256 and len(prompt) == 384


def test_cached_context_metrics_validation_and_kv_sizing():
    names = util.metric_names([4096, 8192], [1, 4], spec=True, workload="both", append_tokens=1024)
    assert names[:4] == [
        "append_prefill_s_4096+1024", "append_prefill_wall_s_4096+1024",
        "decode_tok_s_b1_ctx4096+1024", "decode_ms_b1_ctx4096+1024",
    ]
    assert "accept_b4_ctx8192+1024" in names
    assert util.metric_direction("append_prefill_s_4096+1024") == -1
    assert util.metric_cell("append_prefill_s_4096+1024") == {
        "kind": "prefill", "depth": 4096, "append_tokens": 1024,
    }
    assert util.metric_cell("decode_tok_s_b4_ctx8192+1024") == {
        "kind": "decode", "depth": 8192, "batch": 4, "append_tokens": 1024,
    }
    assert util.default_primary([4096], [1], "prefill", 1024) == "append_prefill_s_4096+1024"

    # Validation refusals.
    with pytest.raises(ValueError, match="--shared-prefix"):
        util.check_workload(util.Job(out="x.json", shared_prefix=True))
    with pytest.raises(ValueError, match="--cached-decode"):
        util.check_workload(util.Job(out="x.json", workload="prefill", cached_decode=True))

    # Upfront KV capacity & prefix-caching flag enforcement in limit_errors.
    j = util.Job(
        out="x.json", depths=[65536, 131072], batches=[1, 4], decode_steps=128,
        append_tokens=2048, check_depth=2048,
    )
    p = util.plan_job(j)
    errs_off = util.limit_errors(j, p, {"prefix_caching": False, "max_model_len": 262144})
    assert any("--prefix-caching" in e for e in errs_off)

    # Unshared 4 slots * 131k = ~524k tokens -> rejected on 200k KV server with --shared-prefix hint.
    limits_200k = {
        "prefix_caching": True, "max_model_len": 262144, "max_num_seqs": 8,
        "max_num_batched_tokens": 8192, "spec_tokens": 0, "draft": False,
        "kv_cache_tokens": 200000, "kv_block_size": 16,
    }
    errs_cap = util.limit_errors(j, p, limits_200k)
    assert any("KV tokens" in e and "--shared-prefix" in e for e in errs_cap)

    # Shared prefix needs only 1 * 131k + active (~145k) -> fits in 200k KV!
    j_shared = util.Job(
        out="x.json", depths=[65536, 131072], batches=[1, 4], decode_steps=128,
        append_tokens=2048, shared_prefix=True, check_depth=2048,
    )
    assert util.limit_errors(j_shared, util.plan_job(j_shared), limits_200k) == []
    assert util.salted_owners_fit(j_shared, limits_200k, 1) is True
    assert util.salted_owners_fit(j_shared, limits_200k, 2) is False
    assert util.salted_owners_fit(j_shared, {**limits_200k, "kv_cache_tokens": 400000}, 2) is True


def test_cached_check_degraded_comparative_rule():
    ident = {"status": "identical", "requests": [{"max_dlogprob": 0.0}]}
    ids_small = {"status": "ids_equal", "requests": [{"max_dlogprob": 0.002}]}
    ids_big = {"status": "ids_equal", "requests": [{"max_dlogprob": 0.25}]}
    div = {"status": "diverged", "requests": [{"max_dlogprob": 0.01, "diverge": 3}]}

    assert util.cached_check_degraded(ident, ident)[0] is False
    assert util.cached_check_degraded(ident, div)[0] is True
    assert util.cached_check_degraded(ids_small, div)[0] is True
    assert util.cached_check_degraded(ids_small, ids_big)[0] is True
    # Arithmetic-changing arm diverging on BOTH cold and cached is NOT misflagged.
    assert util.cached_check_degraded(div, div)[0] is False


def test_reserved_reprime_param_and_hip_option(tmp_path):
    noop = str(CAND / "noop.py")
    util.check_params(noop, {"reprime": True}, "test")
    with pytest.raises(ValueError, match="reprime="):
        util.check_params(noop, {"reprime": "maybe"}, "test")

    hip_src = tmp_path / "k.hip"
    hip_src.write_text("// stub\n")
    arm = util.parse_hip_arm(f"kv_edit={hip_src}:op=attn_decode,reprime=1")
    assert arm.reprime is True

    import hot_swap_ext as ext

    called = {}
    mod = type("M", (), {"PARAMS": {"x": 1}, "patch": staticmethod(lambda x=1: called.update(x=x) or (lambda: None))})
    patch_params, reserved = ext._split_reserved_params(mod, Path("m.py"), {"x": 7, "reprime": True})
    assert patch_params == {"x": 7} and reserved == {"reprime": True}
    ext._call_patch(mod, Path("m.py"), patch_params)
    assert called == {"x": 7}


class _FakeCachedSession:
    """In-memory prefix-caching engine simulating chained block hashes,
    `cache_salt`, `skip_reading_prefix_cache`, and manager-level eviction."""

    spec = None
    per_step = 1
    budget = 2048
    max_len = 8192
    max_num_seqs = 8
    max_seqs = 8
    check_bs = 2
    build_s, t_start = 1.0, 0.0
    prefix_caching = True
    kv_block_size = 16
    recipe = "fake"
    kwargs = {}
    env = {}
    ignored = []

    def __init__(self, kv_cache_tokens=50000, cached_diverge_arms=(), reprime_arms=()):
        import random

        self.kv_cache_tokens = kv_cache_tokens
        self.cached_diverge_arms = set(cached_diverge_arms)
        self.reprime_arms = set(reprime_arms)
        self.arm = "baseline"
        self.arm_params = None
        self.clock = 0.0
        self.rng = random.Random(11)
        self.vinfo = {"image": "fake"}
        self.refs = {}
        self.llm = type("L", (), {"get_tokenizer": lambda s: [0] * 50000})()
        # Two KV groups simulating a hybrid model: block_id -> hash_key.
        self._groups = [{}, {}]
        self._next_bid = 1
        self.evict_calls = 0
        self.reset_calls = 0
        self.salts_seen: list[str | None] = []
        self.cold_calls_with_skip = 0

    def limits(self):
        return {
            "max_model_len": self.max_len,
            "max_num_seqs": self.max_num_seqs,
            "max_num_batched_tokens": self.budget,
            "spec_tokens": 0,
            "draft": False,
            "check_batch": self.check_bs,
            "prefix_caching": True,
            "kv_cache_tokens": self.kv_cache_tokens,
            "kv_block_size": self.kv_block_size,
        }

    def sp(self, n, skip_prefix_cache=False, **kw):
        if skip_prefix_cache:
            kw["skip_reading_prefix_cache"] = True
        return {"n": n, **kw}

    def _block_keys(self, tokens, salt):
        bs = self.kv_block_size
        keys = []
        h = ("root", salt)
        for i in range(0, len(tokens) - bs + 1, bs):
            h = (h, tuple(tokens[i : i + bs]))
            keys.append(h)
        return keys

    def gen(self, prompts, sps, cache_salt=None):
        import types

        sps = sps if isinstance(sps, list) else [sps] * len(prompts)
        self.salts_seen.append(cache_salt)
        outs = []
        t_batch = self.clock
        max_end = t_batch
        for p, s in zip(prompts, sps):
            n = s["n"]
            skip = bool(s.get("skip_reading_prefix_cache"))
            if skip:
                self.cold_calls_with_skip += 1
            keys = self._block_keys(p, cache_salt)
            cached_blocks = 0
            if not skip:
                g0_vals = set(self._groups[0].values())
                for k in keys:
                    if k in g0_vals:
                        cached_blocks += 1
                    else:
                        break
            num_cached = cached_blocks * self.kv_block_size
            # Cache all full prompt blocks (just like vLLM does on completion).
            for g in self._groups:
                existing = set(g.values())
                for k in keys:
                    if k not in existing:
                        g[self._next_bid] = k
                        self._next_bid += 1
                        existing.add(k)
            uncached = max(1, len(p) - num_cached)
            pre = 1e-4 * uncached
            step = 0.005
            first = t_batch + pre
            last = first + step * max(n - 1, 0)
            max_end = max(max_end, last)
            # Simulate a KV-affecting arm whose cached check diverges when
            # reading baseline's cache without re-priming.
            bad_cached = (not skip) and (self.arm in self.cached_diverge_arms) and (
                not self._is_reprime()
            )
            shift = 1 if bad_cached else 0
            lps = [{1 + shift: _LP(-0.1), 2 + shift: _LP(-2.0)} for _ in range(n)] if s.get("logprobs") else None
            m = types.SimpleNamespace(
                scheduled_ts=t_batch, first_token_ts=first,
                last_token_ts=last, num_preemptions=0,
            )
            o = types.SimpleNamespace(
                outputs=[types.SimpleNamespace(token_ids=[10 + shift + i for i in range(n)], logprobs=lps)],
                metrics=m,
                num_preemptions=0,
                num_cached_tokens=num_cached,
            )
            outs.append(o)
        self.clock = max_end + 0.001
        return outs, 0.01

    def _is_reprime(self):
        return (self.arm in self.reprime_arms) or bool((self.arm_params or {}).get("reprime"))

    def reset_prefix_cache(self):
        self.reset_calls += 1
        self._groups = [{}, {}]
        return True

    def snapshot_cached_blocks(self):
        return [set(g.keys()) for g in self._groups]

    def evict_unpinned_blocks(self, pinned):
        if pinned is None:
            return 0
        n = 0
        for g, pin in zip(self._groups, pinned):
            for bid in list(g.keys()):
                if bid not in pin:
                    del g[bid]
                    n += 1
        if n:
            self.evict_calls += 1
        return n

    def spec_counts(self):
        return 0.0, 0.0

    def state(self):
        c = [] if self.arm == "baseline" else [{"name": self.arm, "total": 5, "capture": 2, "compiling": 0}]
        return {"candidate": self.arm, "counters": c, "reach_optional": {},
                "reprime_prefix_cache": self._is_reprime()}

    def rpc(self, method, *a, **kw):
        if method == "strix_restore":
            self.arm = "baseline"
            self.arm_params = None
        else:
            self.arm = Path(a[0]).stem
            self.arm_params = kw.get("params")
        return {
            "mode": "recapture", "swap_s": 0.1, "release_s": 0.05, "capture_s": 0.05,
            "graph_bytes": 1 << 20, "capture_calls": 1, "num_capture_descs": 1,
            "graphs_of": self.arm, "gpu_mem_after": {"free": 80 << 30},
            "reprime_prefix_cache": self._is_reprime(),
        }


def test_run_job_cached_context_two_depths_salted_and_reprime(tmp_path):
    """Two-depth cached append + decode run verifies:
    - nested depths (256, 512) + disjoint suffix (128) hit 256 and 512 without
      suffix collision at depth 256;
    - cold checks use skip_reading_prefix_cache without wiping primed prefixes;
    - cold and cached baseline refs use distinct session.refs keys;
    - an arm that degrades on the cached check without reprime=true is rejected;
    - a reprime=true arm stays resident via cache_salt when capacity allows,
      and falls back to reset + re-prime when capacity fits only 1 owner."""
    import hot_ab

    good = tmp_path / "good.py"
    good.write_text("PARAMS = {}\n")
    bad_kv = tmp_path / "bad_kv.py"
    bad_kv.write_text("PARAMS = {}\n")
    reprime_arm = tmp_path / "reprime_arm.py"
    reprime_arm.write_text("PARAMS = {}\n")

    # Case 1: salted residency fits (50k KV) -> reprime_arm primes once!
    sess = _FakeCachedSession(
        kv_cache_tokens=50000, cached_diverge_arms={"bad_kv"}, reprime_arms={"reprime_arm"}
    )
    job = util.Job(
        out=str(tmp_path / "salted.json"),
        arms=[
            "baseline",
            f"good={good}",
            f"bad_kv={bad_kv}",
            f"reprime_arm={reprime_arm}:reprime=true",
        ],
        rounds=2, depths=[256, 512], batches=[1, 2], decode_steps=8,
        append_tokens=128, check_depth=128, check_prompts=1, check_tokens=8,
    )
    plan = util.plan_job(job)
    settings = hot_ab.job_settings(sess, job, plan)
    rc = hot_ab.run_job(sess, job, plan, settings)
    assert rc == 1  # bad_kv was rejected
    data = json.loads((tmp_path / "salted.json").read_text())
    assert data["arms"]["bad_kv"]["status"] == "rejected"
    assert "REPRIME_PREFIX_CACHE" in data["arms"]["bad_kv"]["error"]
    assert data["arms"]["good"]["status"] == "identical"
    assert data["arms"]["reprime_arm"]["status"] == "identical"
    assert data["arms"]["reprime_arm"]["reprime_prefix_cache"] is True
    # Separate ref keys for cold and cached checks.
    ref_kinds = {k[0] for k in sess.refs}
    assert ref_kinds == {"cold", "cached"}
    # Cold checks used skip_reading_prefix_cache; suffix eviction ran.
    assert sess.cold_calls_with_skip > 0 and sess.evict_calls > 0
    # Salted mode: 2 owners primed ONCE each (0 resets!).
    assert data["cached_context"]["use_salt"] is True
    assert data["cached_context"]["reprime_events"] == 2
    assert sess.reset_calls == 0
    # Verify two-depth nested prefix hits: depth 256 hit exactly 256 (NOT > 256!),
    # depth 512 hit exactly 512!
    for r in data["rounds"]:
        assert r["invalid"] == [], r["invalid"]
        assert r["cached_tokens"]["append_prefill_s_256+128"] == [256]
        assert r["cached_tokens"]["append_prefill_s_512+128"] == [512]
        assert r["cached_tokens"]["decode_b2_ctx256+128"] == [256, 256]
        assert r["cached_tokens"]["decode_b2_ctx512+128"] == [512, 512]

    # Case 2: tight KV (fits 1 owner ~800 tokens, not 2 ~1456) -> reset + re-prime!
    sess_tight = _FakeCachedSession(kv_cache_tokens=1200, reprime_arms={"reprime_arm"})
    job2 = util.Job(
        out=str(tmp_path / "reset.json"),
        arms=["baseline", f"reprime_arm={reprime_arm}:reprime=true"],
        rounds=2, depths=[256, 512], batches=[1], decode_steps=8,
        append_tokens=128, check_depth=128, check_prompts=1, check_tokens=8,
    )
    plan2 = util.plan_job(job2)
    rc2 = hot_ab.run_job(sess_tight, job2, plan2, hot_ab.job_settings(sess_tight, job2, plan2))
    assert rc2 == 0
    data2 = json.loads((tmp_path / "reset.json").read_text())
    assert data2["cached_context"]["use_salt"] is False
    assert sess_tight.reset_calls >= 2 and data2["cached_context"]["reprime_events"] >= 2


# -- Phase 2: draft_step_ms, thermal/drift telemetry, per-arm host memory -----


def test_draft_step_ms_metrics_and_direction():
    names = util.metric_names([4096], [1, 4], spec=True, workload="both", append_tokens=1024)
    assert "draft_step_ms_b1_ctx4096+1024" in names
    assert "draft_step_ms_b4_ctx4096+1024" in names
    assert "draft_step_ms_b1_ctx4096" not in util.metric_names([4096], [1], spec=False)
    assert util.metric_direction("draft_step_ms_b1_ctx4096") == -1
    assert util.metric_cell("draft_step_ms_b4_ctx8192+1024") == {
        "kind": "decode", "depth": 8192, "batch": 4, "append_tokens": 1024,
    }
    # Primary validation allows draft_step_ms_* before draft is confirmed at runtime.
    j = util.Job(out="x.json", depths=[4096], batches=[1], primary="draft_step_ms_b1_ctx4096")
    util.plan_job(j)


def test_sample_telemetry_and_baseline_drift(tmp_path):
    # Synthetic hwmon tree
    gpu = tmp_path / "hwmon0"
    gpu.mkdir()
    (gpu / "name").write_text("amdgpu\n")
    (gpu / "temp1_input").write_text("64500\n")
    (gpu / "freq1_input").write_text("2400000000\n")
    (gpu / "power1_average").write_text("78500000\n")
    cpu = tmp_path / "hwmon1"
    cpu.mkdir()
    (cpu / "name").write_text("k10temp\n")
    (cpu / "temp1_input").write_text("71000\n")

    snap = util.sample_telemetry(tmp_path)
    assert snap == {
        "gpu_temp_c": 64.5, "gpu_sclk_mhz": 2400.0,
        "gpu_power_w": 78.5, "cpu_temp_c": 71.0,
    }
    assert util.sample_telemetry(tmp_path / "missing") == {}

    # Baseline drift: decode_tok_s drops 4% (drifted), prefill_s stays flat (not drifted).
    rounds = [
        {"round": 0, "arm": "baseline", "metrics": {"decode_tok_s_b1_ctx2048": 100.0, "prefill_s_2048": 0.50},
         "telemetry": {"before": {"gpu_temp_c": 60.0}, "after": {"gpu_temp_c": 65.0}}},
        {"round": 1, "arm": "baseline", "metrics": {"decode_tok_s_b1_ctx2048": 100.0, "prefill_s_2048": 0.50},
         "telemetry": {"before": {"gpu_temp_c": 65.0}, "after": {"gpu_temp_c": 70.0}}},
        {"round": 2, "arm": "baseline", "metrics": {"decode_tok_s_b1_ctx2048": 96.0, "prefill_s_2048": 0.502},
         "telemetry": {"before": {"gpu_temp_c": 70.0}, "after": {"gpu_temp_c": 74.0}}},
        {"round": 3, "arm": "baseline", "metrics": {"decode_tok_s_b1_ctx2048": 95.5, "prefill_s_2048": 0.501},
         "telemetry": {"before": {"gpu_temp_c": 74.0}, "after": {"gpu_temp_c": 76.0}}},
    ]
    drift = util.baseline_drift(rounds, threshold=0.02)
    assert drift["drifted"] == ["decode_tok_s_b1_ctx2048"]
    assert drift["metrics"]["decode_tok_s_b1_ctx2048"]["slowdown"] > 0.04
    assert drift["metrics"]["prefill_s_2048"]["drifted"] is False
    tsum = util.telemetry_summary(rounds)
    assert tsum["gpu_temp_c"]["min"] == 60.0 and tsum["gpu_temp_c"]["max"] == 76.0


def test_launcher_exports_strix_hot_min_free_gib():
    text = (ROOT / "bench" / "model" / "hot_ab_run.sh").read_text(encoding="utf-8")
    assert 'export STRIX_HOT_MIN_FREE_GIB="${min_free_gib}"' in text
    assert "STRIX_MIN_FREE_GIB" not in text


def test_host_mem_snapshot_and_memory_warning(tmp_path, monkeypatch, capsys):
    import hot_ab

    snap = util.host_mem_snapshot()
    assert snap["rss_bytes"] > 0 and snap["host_avail_bytes"] > 0

    sess = _FakeCachedSession(kv_cache_tokens=50000)
    # Simulate spec decoding + low host MemAvailable triggering MEMORY WARNING.
    sess.spec = True
    sess.per_step = 4
    draft_calls = [0]

    def spec_counts():
        draft_calls[0] += 1
        return float(draft_calls[0] * 10), float(draft_calls[0] * 20)  # accept = 3.0

    sess.spec_counts = spec_counts
    orig_rpc = sess.rpc

    def rpc_with_mem(method, *a, **kw):
        res = orig_rpc(method, *a, **kw)
        res["gpu_mem_before"] = {"free": 80 << 30, "rss_bytes": 10 << 30, "host_avail_bytes": 30 << 30}
        res["gpu_mem_after"] = {"free": 80 << 30, "rss_bytes": 12 << 30, "hwm_bytes": 13 << 30,
                                "host_avail_bytes": 22 << 30}  # < 20 + 5 GiB -> warning
        return res

    sess.rpc = rpc_with_mem
    monkeypatch.setenv("STRIX_HOT_MIN_FREE_GIB", "20")
    monkeypatch.setattr(util, "sample_telemetry", lambda: {"gpu_temp_c": 66.0, "cpu_temp_c": 70.0})
    job = util.Job(
        out=str(tmp_path / "p2.json"), arms=["baseline"], rounds=2, depths=[256],
        batches=[1], decode_steps=8, append_tokens=64, check_depth=128,
        check_prompts=1, check_tokens=8,
    )
    plan = util.plan_job(job)
    rc = hot_ab.run_job(sess, job, plan, hot_ab.job_settings(sess, job, plan))
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "MEMORY WARNING" in out_text
    assert "step_ms=" in out_text
    data = json.loads((tmp_path / "p2.json").read_text())
    r0 = data["rounds"][0]["metrics"]
    assert pytest.approx(r0["draft_step_ms_b1_ctx256+64"]) == r0["decode_ms_b1_ctx256+64"] * r0["accept_b1_ctx256+64"]
    assert data["summary"]["telemetry"]["gpu_temp_c"]["median"] == 66.0
    assert data["arms"]["baseline"]["memory"]["min_host_avail_bytes"] <= 22 << 30


def test_cached_check_depth_exceeds_block_size(tmp_path):
    """When kv_block_size >= check_depth (e.g. Qwen4 align mode 2176), the
    cached correctness check prefix must be strictly longer than block_size so
    prefill (which leaves the last token uncached) caches at least one block."""
    import hot_ab

    sess = _FakeCachedSession(kv_cache_tokens=200000)
    sess.kv_block_size = 2176
    seen_prime_lens: list[int] = []
    orig_gen = sess.gen

    def track_gen(prompts, sps, cache_salt=None):
        s0 = sps[0] if isinstance(sps, list) else sps
        if s0.get("n") == 1 and not s0.get("skip_reading_prefix_cache"):
            for p in prompts:
                seen_prime_lens.append(len(p))
        return orig_gen(prompts, sps, cache_salt=cache_salt)

    sess.gen = track_gen
    job = util.Job(
        out=str(tmp_path / "align.json"), arms=["baseline"], rounds=1, depths=[4352],
        batches=[1], decode_steps=4, append_tokens=64, check_depth=2048,
        check_prompts=1, check_tokens=4,
    )
    plan = util.plan_job(job)
    rc = hot_ab.run_job(sess, job, plan, hot_ab.job_settings(sess, job, plan))
    assert rc == 0
    assert any(n == 2177 for n in seen_prime_lens), f"expected 2177 in {seen_prime_lens}"


def test_env_overrides_recorded_in_job_settings(monkeypatch):
    import hot_ab

    monkeypatch.setenv("STRIX_QSA_UNION_MAX_TOKENS", "131072")
    monkeypatch.setenv("STRIX_HOT_MIN_FREE_GIB", "20")
    # Stock image defaults are ignored when unchanged, but recorded if overridden.
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "rocm")
    monkeypatch.setenv("VLLM_CACHE_ROOT", "/cache/vllm")
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "0")
    sess = _FakeCachedSession(kv_cache_tokens=200000)
    sess.env = {"MTP": "2"}
    job = util.Job(out="x.json", arms=["baseline"], rounds=1, depths=[256], batches=[1])
    plan = util.plan_job(job)
    s = hot_ab.job_settings(sess, job, plan)
    assert s["env_overrides"]["STRIX_QSA_UNION_MAX_TOKENS"] == "131072"
    assert s["env_overrides"]["VLLM_ENABLE_STARTUP_PLAN"] == "0"
    assert "STRIX_HOT_MIN_FREE_GIB" not in s["env_overrides"]
    assert "VLLM_TARGET_DEVICE" not in s["env_overrides"]
    assert "VLLM_CACHE_ROOT" not in s["env_overrides"]


def test_append_mode_defaults_prefill_reps_to_3():
    import hot_ab

    ap = hot_ab.build_parser()
    j_append = hot_ab.job_from_args(ap.parse_args(["--append-tokens", "2048"]))
    assert j_append.prefill_reps == 3
    j_explicit = hot_ab.job_from_args(ap.parse_args(["--append-tokens", "2048", "--prefill-reps", "1"]))
    assert j_explicit.prefill_reps == 1
    j_cold = hot_ab.job_from_args(ap.parse_args(["--depths", "2048"]))
    assert j_cold.prefill_reps == 1
    j_dec = hot_ab.job_from_args(ap.parse_args(["--append-tokens", "2048", "--workload", "decode"]))
    assert j_dec.prefill_reps == 1


def test_baseline_drift_reports_skipped_under_min_rounds(tmp_path, capsys):
    import hot_ab

    sess = _FakeCachedSession(kv_cache_tokens=200000)
    sess.kv_block_size = 64
    job = util.Job(
        out=str(tmp_path / "drift3.json"), arms=["baseline"], rounds=3, depths=[300],
        batches=[1], decode_steps=4, append_tokens=64, check_depth=128,
        check_prompts=1, check_tokens=4,
    )
    plan = util.plan_job(job)
    rc = hot_ab.run_job(sess, job, plan, hot_ab.job_settings(sess, job, plan))
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "baseline_drift: skipped" in out_text
    assert "uncached=" in out_text
    data = json.loads((tmp_path / "drift3.json").read_text())
    bd = data["summary"]["baseline_drift"]
    assert "skipped" in bd and bd["n_baseline"] == 3
    # Depth 300 with block_size 64 caches 256 -> effective uncached = 364 - 256 = 108.
    assert data["rounds"][0]["uncached_tokens"]["append_prefill_s_300+64"] == [108]


def test_spool_reap_stale_marks_server_stopped_and_fails_orphans(tmp_path):
    sp = util.Spool(tmp_path / "sp")
    sp.create()
    sp.write_server({"pid": 99, "host": "dead", "state": "running", "job": "j1", "heartbeat": 100.0})
    (sp.job_dir("j1")).mkdir(parents=True)
    sp.write_status("j1", "running")
    assert sp.reap_stale(now=500.0, stale=60.0) is True
    assert sp.server()["state"] == "stopped"
    assert "stale heartbeat" in sp.server()["reason"]
    assert sp.read_status("j1")["state"] == "failed"
    assert sp.reap_stale(now=500.0, stale=60.0) is False


def test_short_pass_uses_cached_single_prefill_under_prefill_workload(tmp_path):
    """Under --workload prefill + cached mode, short_pass must not cold-prefill
    batched decode prompts on every swap."""
    import hot_ab

    sess = _FakeCachedSession(kv_cache_tokens=200000)
    cold_batch_calls: list[tuple[int, int]] = []
    orig_gen = sess.gen

    def spy_gen(prompts, sps, cache_salt=None):
        s0 = sps[0] if isinstance(sps, list) else sps
        if s0.get("skip_reading_prefix_cache") and len(prompts) > 1 and len(prompts[0]) > 256:
            cold_batch_calls.append((len(prompts), len(prompts[0])))
        return orig_gen(prompts, sps, cache_salt=cache_salt)

    sess.gen = spy_gen
    job = util.Job(
        out=str(tmp_path / "sp.json"), arms=["baseline"], rounds=2, depths=[512],
        batches=[1, 4], workload="prefill", append_tokens=64,
        check_depth=128, check_prompts=1, check_tokens=4,
    )
    plan = util.plan_job(job)
    rc = hot_ab.run_job(sess, job, plan, hot_ab.job_settings(sess, job, plan))
    assert rc == 0
    assert cold_batch_calls == []


class _FakeLRUCachedSession(_FakeCachedSession):
    """Models vLLM's BlockPool + FreeKVCacheBlockQueue LRU semantics:
    - Fixed pool of `num_blocks` physical blocks in FIFO/LRU order.
    - Allocation pops from the head (oldest freed block), evicting whatever
      hash was stored there.
    - Touching a cached block (or freeing a newly allocated block) appends it
      to the tail (MRU).
    - `evict_blocks` clears `block_hash` without moving the block back to the
      head (exact behavior of vllm/v1/core/block_pool.py:evict_blocks).
    Reproduces the Flash-Next 14,976/32,768 failure where check_batch during
    ref/ref2/qualify laps the pool and overwrites the deeper primed prefix's
    tail blocks while short_pass keeps touching the shallower prefix."""

    def __init__(self, num_blocks: int = 52, block_size: int = 64):
        super().__init__(kv_cache_tokens=num_blocks * block_size)
        from collections import deque

        self.kv_block_size = block_size
        self.calls: list[dict] = []
        self._num_blocks = num_blocks
        self._queue: deque[int] = deque(range(num_blocks))
        self._block_hash: dict[int, object | None] = {i: None for i in range(num_blocks)}
        self._hash_to_bid: dict[object, int] = {}

    def _evict_bid(self, bid: int) -> None:
        h = self._block_hash[bid]
        if h is not None:
            if self._hash_to_bid.get(h) == bid:
                del self._hash_to_bid[h]
            self._block_hash[bid] = None

    def _alloc_block(self, h: object | None) -> int:
        bid = self._queue.popleft()
        self._evict_bid(bid)
        self._block_hash[bid] = h
        if h is not None:
            self._hash_to_bid[h] = bid
        return bid

    def _touch_bid(self, bid: int) -> None:
        self._queue.remove(bid)
        self._queue.append(bid)

    def gen(self, prompts, sps, cache_salt=None):
        import types

        s0 = sps[0] if isinstance(sps, list) else sps
        skip = bool(s0.get("skip_reading_prefix_cache"))
        n = s0["n"]
        bs = self.kv_block_size
        self.calls.append({"prompts": [list(p) for p in prompts], "skip": skip,
                           "salt": cache_salt, "n": n})
        outs = []
        used_bids: list[int] = []
        max_end = self.clock
        for p in prompts:
            n_full = len(p) // bs
            num_cached = 0
            hit_bids: list[int] = []
            if not skip:
                for b in range(n_full):
                    h = (cache_salt, tuple(p[: (b + 1) * bs]))
                    bid = self._hash_to_bid.get(h)
                    if bid is not None and self._block_hash[bid] == h:
                        hit_bids.append(bid)
                        num_cached = (b + 1) * bs
                    else:
                        break
            for bid in hit_bids:
                self._queue.remove(bid)
                used_bids.append(bid)
            # Allocate remaining full blocks + 1 partial/tail block (as vLLM does)
            for b in range(num_cached // bs, n_full):
                h = (cache_salt, tuple(p[: (b + 1) * bs]))
                bid = self._alloc_block(h)
                used_bids.append(bid)
            if len(p) % bs != 0 or n > 0:
                bid = self._alloc_block(None)
                used_bids.append(bid)

            arr = self.clock
            ft = arr + 0.005
            lt = ft + 0.001 * max(n - 1, 0)
            max_end = max(max_end, lt)
            lps = [{10 + i: types.SimpleNamespace(logprob=-0.1),
                    11 + i: types.SimpleNamespace(logprob=-1.5)} for i in range(n)]
            m = types.SimpleNamespace(
                arrival_time=arr, scheduled_ts=arr, first_token_ts=ft, last_token_ts=lt,
                num_preemptions=0,
            )
            outs.append(types.SimpleNamespace(
                outputs=[types.SimpleNamespace(token_ids=[10 + i for i in range(n)], logprobs=lps)],
                metrics=m, num_preemptions=0, num_cached_tokens=num_cached,
            ))
        # Free all used blocks to the MRU tail of free_block_queue
        for bid in used_bids:
            self._queue.append(bid)
        self.clock = max_end + 0.001
        return outs, 0.01

    def reset_prefix_cache(self):
        self.reset_calls += 1
        for bid in range(self._num_blocks):
            self._evict_bid(bid)
        return True

    def snapshot_cached_blocks(self):
        return [{bid for bid, h in self._block_hash.items() if h is not None}]

    def snapshot_cached_block_hashes(self):
        return [{bid: h for bid, h in self._block_hash.items() if h is not None}]

    def evict_unpinned_blocks(self, pinned):
        if pinned is None:
            return 0
        pin = pinned[0]
        n = 0
        for bid, h in list(self._block_hash.items()):
            if h is not None and bid not in pin:
                # Matches vLLM BlockPool.evict_blocks: clears hash only,
                # does NOT move block back to the head of free_block_queue.
                self._evict_bid(bid)
                n += 1
        if n:
            self.evict_calls += 1
        return n


def test_cached_context_recovers_from_lru_eviction_during_qualification(tmp_path):
    """Replays the Flash-Next 14,976/32,768 failure sequence:
    Two nested depths (256, 512) are primed before warmup, then ref/ref2 and 3
    candidate qualifications each run check_batch (4 prompts) while short_pass
    only touches the shallower prefix (256). On a pool that check_batch laps
    over 5 qualifications, the deeper prefix's tail blocks (256..512) sit at
    the LRU head and get overwritten. ensure_primed must detect the lost
    primed hashes and re-prime before timed rounds so every round hits 512/512
    with zero invalid cells."""
    import hot_ab

    cands = []
    for name in ("a1", "a2", "a3"):
        p = tmp_path / f"{name}.py"
        p.write_text("PARAMS = {}\n")
        cands.append(f"{name}={p}")

    # 60 blocks * 64 = 3840 KV tokens (fits 1 salted owner easily: 512+128+128),
    # while 5 x check(True) (5 reqs x 3 blocks = 15 blocks each -> 75 > 60)
    # laps the FIFO/LRU free_block_queue and overwrites depth-512's tail blocks.
    sess = _FakeLRUCachedSession(num_blocks=60, block_size=64)
    job = util.Job(
        out=str(tmp_path / "lru.json"),
        arms=["baseline", *cands],
        rounds=2, depths=[256, 512], batches=[1, 4], workload="prefill",
        append_tokens=128, prefill_reps=2,
        check_depth=128, check_prompts=1, check_tokens=4,
    )
    plan = util.plan_job(job)
    rc = hot_ab.run_job(sess, job, plan, hot_ab.job_settings(sess, job, plan))
    assert rc == 0
    data = json.loads((tmp_path / "lru.json").read_text())
    for r in data["rounds"]:
        assert r["invalid"] == [], f"round {r['round']} arm {r['arm']} invalid: {r['invalid']}"
        assert r["cached_tokens"]["append_prefill_s_256+128"] == [256, 256]
        assert r["cached_tokens"]["append_prefill_s_512+128"] == [512, 512]
    assert data["cached_context"]["reprime_events"] >= 2
