# SPDX-License-Identifier: GPL-3.0-only
"""Per-model plugin descriptors (strix_vllm/models/): the arch gates they
build, and the phase order strix_vllm.register() installs them in. register()
leaves the model plugins to vLLM's config seams by default (`__post_init__`,
`WorkerBase.__init__`, `set_current_vllm_config`), so only the target and draft
architectures in use install hooks; STRIX_EAGER_PLUGINS installs them all
there, and the compile-cache key follows the plugins in use. CPU only: no
_C.so, no GPU, no vllm needed.

tests/test_build_id.py keeps importing strix_vllm without loading strix; the
descriptors meet that by importing their op modules inside the register hooks
only, which the subprocess test below pins. The pre-refactor module names stay
reachable through strix_vllm.__getattr__, still lazily (the last section).
"""

import contextlib
import importlib
import importlib.machinery
import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import strix_vllm
from strix_vllm.models import ModelPlugin, all_plugins, plugins_for_architectures

ROOT = Path(__file__).resolve().parents[1]

QWEN4 = (
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpForCausalLM",
    "Qwen4MoeForConditionalGeneration",
)
QWEN35 = ("Qwen3_5MoeForConditionalGeneration", "MiniCPMV4_7ForConditionalGeneration")
GEMMA4 = (
    "Gemma4ForConditionalGeneration",
    "Gemma4ForCausalLM",
    "Gemma4UnifiedForConditionalGeneration",
)

EXPECTED_ARCHITECTURES = {
    "cascade": ("NemotronHForCausalLM",),
    "flint": ("FlintForCausalLM",),
    "gemma4": GEMMA4,
    "inkling2": (
        "Inkling2LoopForConditionalGeneration",
        "Inkling2ForConditionalGeneration",
        "Inkling2DSparkModel",
    ),
    "lfm2": ("Lfm2MoeForCausalLM", "Lfm2ForCausalLM"),
    "mistral5": (
        "Mistral5ForCausalLM",
        "Mistral5ForConditionalGeneration",
        "Mistral5MTP",
    ),
    "muse_glimmer": (
        "MuseGlimmerForCausalLM",
        "MuseGlimmerForConditionalGeneration",
    ),
    "qwen3_5": (
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
        "Qwen3NextForCausalLM",
        "MiniCPMV4_7ForConditionalGeneration",
        "MiniCPMV4_6ForConditionalGeneration",
    ),
    "qwen4": (*QWEN4, "Qwen4MoeForCausalLM"),
    "raon1": ("Raon1MiniForCausalLM",),
}

EXPECTED_GATES = {
    "moe_gemm_relu2": {"NemotronHForCausalLM"},
    "dense_w8": {
        "NemotronHForCausalLM",
        *QWEN4,
        *QWEN35,
        *GEMMA4,
        "Lfm2MoeForCausalLM",
        "FlintForCausalLM",
        "Inkling2LoopForConditionalGeneration",
        "Inkling2ForConditionalGeneration",
        "Mistral5ForCausalLM",
        "Mistral5ForConditionalGeneration",
        "Raon1MiniForCausalLM",
    },
    "dense_w8_verify": {
        "NemotronHForCausalLM",
        *QWEN4,
        *QWEN35,
        *GEMMA4,
        "Lfm2MoeForCausalLM",
        "FlintForCausalLM",
        "Inkling2LoopForConditionalGeneration",
        "Mistral5ForCausalLM",
        "Mistral5ForConditionalGeneration",
        "Raon1MiniForCausalLM",
    },
    "w8a8_decode": set(QWEN4),
    "moe_w4a8": set(QWEN4),
    "moe_w4a16_decode": {
        *QWEN4,
        "Gemma4ForConditionalGeneration",
        "Lfm2MoeForCausalLM",
        "MiniCPMV4_7ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
    },
    "hybrid_adaptive": set(),
}

# -- arch gates ---------------------------------------------------------------


def test_arch_gated_keys_and_architectures():
    assert set(strix_vllm.ARCH_GATED) == set(EXPECTED_GATES)
    got = {op: set(archs) for op, archs in strix_vllm.ARCH_GATED.items()}
    assert got == EXPECTED_GATES


@pytest.mark.parametrize("op", sorted(EXPECTED_GATES))
def test_arch_gated_values_are_unique_tuples(op):
    archs = strix_vllm.ARCH_GATED[op]
    assert isinstance(archs, tuple)
    assert len(set(archs)) == len(archs)


def test_fp16_unsafe_lists():
    assert set(strix_vllm.FP16_ACT_UNSAFE) == set(GEMMA4)
    assert set(strix_vllm.FP16_INTER_UNSAFE) == {"FlintForCausalLM"}
    for unsafe in (strix_vllm.FP16_ACT_UNSAFE, strix_vllm.FP16_INTER_UNSAFE):
        assert isinstance(unsafe, tuple)
        assert len(set(unsafe)) == len(unsafe)


# -- plugin discovery ---------------------------------------------------------


def test_all_plugins_discovers_every_family():
    plugins = all_plugins()
    assert [p.name for p in plugins] == [
        "cascade",
        "flint",
        "gemma4",
        "inkling2",
        "lfm2",
        "mistral5",
        "muse_glimmer",
        "qwen3_5",
        "qwen4",
        "raon1",
    ]
    assert all(isinstance(p, ModelPlugin) for p in plugins)
    assert len({p.name for p in plugins}) == len(plugins)  # unique names
    assert all(p.architectures for p in plugins)


def test_plugin_architectures():
    got = {p.name: p.architectures for p in all_plugins()}
    assert got == EXPECTED_ARCHITECTURES


def test_plugins_for_architectures():
    def names(archs):
        return [p.name for p in plugins_for_architectures(archs)]

    # Deterministic all_plugins() order, whatever order the archs come in.
    assert names(["Inkling2DSparkModel", "Lfm2MoeForCausalLM"]) == ["inkling2", "lfm2"]
    assert names(["Raon1MiniForCausalLM"]) == ["raon1"]
    assert names(["Gemma4ForCausalLM", "Gemma4ForCausalLM"]) == ["gemma4"]
    assert names(["MuseGlimmerForConditionalGeneration"]) == ["muse_glimmer"]
    # A model family with no plugin: nothing to activate.
    assert names(["LlamaForCausalLM"]) == []
    assert names([]) == []
    assert all(isinstance(p, ModelPlugin) for p in plugins_for_architectures(QWEN4))


def test_plugin_architectures_cover_what_they_gate():
    plugins = all_plugins()
    declared = {a for p in plugins for a in p.architectures}
    gated = {a for archs in strix_vllm.ARCH_GATED.values() for a in archs}
    unsafe = set(strix_vllm.FP16_ACT_UNSAFE) | set(strix_vllm.FP16_INTER_UNSAFE)
    assert gated <= declared
    assert unsafe <= declared
    for plugin in plugins:
        for op, archs in plugin.arch_gates.items():
            assert set(archs) <= set(plugin.architectures), (plugin.name, op)


# A fresh interpreter: tests/conftest.py imports torch for the GPU tests, so the
# "no strix/torch/vllm" contract only holds where nothing else ran first.
_IMPORT_ONLY = """
import sys

import strix_vllm
from strix_vllm.models import all_plugins

assert len(all_plugins()) == 10, all_plugins()
heavy = sorted(m for m in ("strix", "torch", "vllm") if m in sys.modules)
assert not heavy, heavy
# The op modules load inside the register hooks, not with the descriptors.
left = sorted(m for m in sys.modules if m.startswith(("strix_vllm.models.cascade.mamba",
              "strix_vllm.models.flint.ops", "strix_vllm.dense_w8",
              "strix_vllm.models.raon1.npu")))
assert not left, left
# The legacy names resolve on first use, so importing strix_vllm loads none.
lazy = sorted(m for m in sys.modules
              if m in strix_vllm._LEGACY_MODEL_MODULES.values())
assert not lazy, lazy
"""


def test_importing_the_descriptors_loads_no_kernels():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(ROOT / "python"), env.get("PYTHONPATH", "")) if p
    )
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_ONLY],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


# -- register() phases --------------------------------------------------------

CORE = (
    "int8",
    "linear",
    "mxfp4",
    "mxfp8",
    "fp8",
    "gemm",
    "norm",
    "moe",
    "gdn",
    "gdn_recoverssm_hip",
    "attn",
)
# The families' op modules, by path under strix_vllm: each family descriptor
# imports its own inside its register hook (`from . import ...`).
PRE_DENSE = (
    "models.cascade.overlay",
    "models.flint.ops",
    "models.gemma4.overlay",
    "models.gemma4.routing",
    "models.lfm2.short_conv",
    "models.mistral5.ops",
    "models.muse_glimmer.overlay",
    "models.muse_glimmer.abliteration",
    "models.qwen3_5.overlay",
    "models.qwen3_5.norm",
    "models.qwen3_5.qk_norm",
    "models.qwen4.overlay",
    "models.qwen4.hc_ops",
    "models.qwen4.exp",
    "models.qwen4.abliteration",
)
POST_DENSE = (
    "models.cascade.mamba",
    "models.cascade.routing",
    "models.inkling2.model",
    "models.inkling2.attn_res",
    "models.inkling2.sconv",
    "models.inkling2.qr_rel",
    "models.raon1.mini",
    "models.raon1.prefill",
    "models.raon1.decode",
)
NPU = (
    "models.cascade.npu",
    "models.flint.npu",
    "models.gemma4.npu",
    "models.inkling2.npu",
    "models.lfm2.npu",
    "models.mistral5.npu",
    "models.muse_glimmer.npu",
    "models.qwen3_5.npu",
    "models.qwen4.npu",
    "models.raon1.npu",
)
# Everything a model plugin installs, in the order of the plugin's own hooks.
MODEL_OPS = (*PRE_DENSE, *POST_DENSE, *NPU)
HEADS = ("dense_w8", "lm_head_w8", "draft_head", "suffix_cascade", "hybrid_adaptive")


def _logger() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        info=lambda *a, **k: None,
        info_once=lambda *a, **k: None,
        warning=lambda *a, **k: None,
    )


class _Env:
    """Fake vllm/strix modules, the calls the recorded op modules took, and the
    stand-ins for vLLM's VllmConfig, WorkerBase and set_current_vllm_config
    that register() wraps."""

    def __init__(self):
        self.calls: list[str] = []
        self.current = types.SimpleNamespace(config=None)
        # The configs vLLM handed to WorkerBase.__init__ and
        # set_current_vllm_config, in order.
        self.worker_configs: list = []
        self.enter_configs: list = []

    def recording(self, name: str) -> types.ModuleType:
        module = types.ModuleType(f"strix_vllm.{name}")
        module.register = lambda: self.calls.append(name)
        return module

    def model_ops(self) -> list[str]:
        """The model plugin hooks run so far, in order."""
        return [c for c in self.calls if c in MODEL_OPS]

    @staticmethod
    def model_config(*archs):
        """A ModelConfig stand-in: hf_config.architectures plus what vLLM
        resolved."""
        return types.SimpleNamespace(
            hf_config=types.SimpleNamespace(architectures=list(archs)),
            architecture=archs[0] if archs else None,
        )

    def vllm_config(self, model_config, draft_model_config=None):
        return self.VllmConfig(
            model_config=model_config,
            speculative_config=(
                None
                if draft_model_config is None
                else types.SimpleNamespace(draft_model_config=draft_model_config)
            ),
        )


@pytest.fixture
def env(monkeypatch):
    """Fake vllm (envs, logger, platforms, config) and strix, recording
    strix_vllm op modules; resets the lazy activation state."""
    env = _Env()

    class FakeVllmConfig:
        """VllmConfig as __post_init__ sees it: register() wraps the method."""

        def __init__(self, model_config=None, speculative_config=None):
            self.model_config = model_config
            self.speculative_config = speculative_config
            self.__post_init__()

        def __post_init__(self):
            env.calls.append("__post_init__")

    env.VllmConfig = FakeVllmConfig

    class FakeWorkerBase:
        """WorkerBase as a spawned worker sees it: vLLM unpickles the parent's
        config and hands it to __init__; __post_init__ ran elsewhere."""

        def __init__(self, vllm_config=None, *args, **kwargs):
            env.calls.append("worker_init")
            env.worker_configs.append(vllm_config)

    env.WorkerBase = FakeWorkerBase

    @contextlib.contextmanager
    def set_current_vllm_config(vllm_config, check_compile=False, prefix=None):
        env.calls.append("enter_config")
        env.enter_configs.append(vllm_config)
        yield

    env.raw_set_current_vllm_config = set_current_vllm_config

    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    vllm.envs = types.SimpleNamespace(environment_variables={})
    vllm.logger = types.SimpleNamespace(init_logger=lambda name: _logger())
    vllm.platforms = types.SimpleNamespace(
        current_platform=types.SimpleNamespace(is_rocm=lambda: True)
    )
    rocm = types.SimpleNamespace(on_gfx1151=lambda: True)
    config_pkg = types.ModuleType("vllm.config")
    config_pkg.__path__ = []
    config_pkg.get_current_vllm_config_or_none = lambda: env.current.config
    config_pkg.set_current_vllm_config = set_current_vllm_config
    config_mod = types.ModuleType("vllm.config.vllm")
    config_mod.VllmConfig = FakeVllmConfig
    config_pkg.vllm = config_mod
    vllm.config = config_pkg
    worker_pkg = types.ModuleType("vllm.v1.worker")
    worker_pkg.__path__ = []
    worker_mod = types.ModuleType("vllm.v1.worker.worker_base")
    worker_mod.WorkerBase = FakeWorkerBase
    worker_pkg.worker_base = worker_mod
    # A module that imported set_current_vllm_config by name before the plugin
    # loaded: the patch rebinds it (vllm.v1.worker.gpu_worker does).
    gpu_worker = types.ModuleType("vllm.v1.worker.gpu_worker")
    gpu_worker.set_current_vllm_config = set_current_vllm_config
    worker_pkg.gpu_worker = gpu_worker
    v1_pkg = types.ModuleType("vllm.v1")
    v1_pkg.__path__ = []
    v1_pkg.worker = worker_pkg
    vllm.v1 = v1_pkg
    strix = types.ModuleType("strix")  # not imported: keeps _C.so unloaded
    strix.__spec__ = importlib.machinery.ModuleSpec("strix", None)
    for name, module in (
        ("vllm", vllm),
        ("vllm.envs", vllm.envs),
        ("vllm.logger", vllm.logger),
        ("vllm.platforms", vllm.platforms),
        ("vllm.platforms.rocm", rocm),
        ("vllm.config", config_pkg),
        ("vllm.config.vllm", config_mod),
        ("vllm.v1", v1_pkg),
        ("vllm.v1.worker", worker_pkg),
        ("vllm.v1.worker.worker_base", worker_mod),
        ("vllm.v1.worker.gpu_worker", gpu_worker),
        ("strix", strix),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    env.envs = vllm.envs
    env.config_module = config_pkg
    env.gpu_worker = gpu_worker
    for name in ("quantization", "startup", *CORE):
        monkeypatch.setattr(strix_vllm, name, env.recording(name), raising=False)
    # models/<family>/__init__.py imports its op modules with `from . import`,
    # which resolves the family package's attribute first and sys.modules
    # second: patch both so no real op module loads.
    for name in MODEL_OPS:
        family, _, mod = name.rpartition(".")
        fake = env.recording(name)
        package = importlib.import_module(f"strix_vllm.{family}")
        monkeypatch.setattr(package, mod, fake, raising=False)
        monkeypatch.setitem(sys.modules, f"strix_vllm.{name}", fake)
    monkeypatch.setattr(
        strix_vllm,
        "npu",
        types.SimpleNamespace(
            DEVICE="/nonexistent/accel0",
            forced=lambda: False,
            unavailable=lambda: None,
        ),
        raising=False,
    )
    for name in HEADS:
        monkeypatch.setattr(strix_vllm, name, env.recording(name), raising=False)

    monkeypatch.setattr(strix_vllm, "_registered", False)
    monkeypatch.setattr(strix_vllm, "_gfx1151_active", False)
    monkeypatch.setattr(strix_vllm, "_activated_plugins", set())
    monkeypatch.setattr(strix_vllm, "_active_plugin_names_seen", set())
    monkeypatch.setattr(strix_vllm, "_config_seen", False)
    monkeypatch.setattr(strix_vllm, "_npu_warned", False)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    monkeypatch.delenv("STRIX_EAGER_PLUGINS", raising=False)
    monkeypatch.setenv("VLLM_RELOAD_MODE", "layerwise")
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "1")
    return env


@pytest.fixture
def registered(env, monkeypatch):
    """register() with STRIX_EAGER_PLUGINS=1: every model plugin installed."""
    monkeypatch.setenv("STRIX_EAGER_PLUGINS", "1")
    strix_vllm.register()
    return env.calls


@pytest.fixture
def lazy(env):
    """register() in its default (lazy) mode: no model plugin yet."""
    strix_vllm.register()
    return env


def test_register_runs_core_ops_first(registered):
    assert [c for c in registered if c in CORE] == list(CORE)
    assert registered.index("quantization") < registered.index("int8")
    assert max(registered.index(c) for c in CORE) < registered.index("dense_w8")


def test_register_installs_model_plugins_after_the_heads(registered):
    # The families' forwards hook the methods dense_w8 and the heads replace,
    # in eager mode as in lazy mode (the config arrives after register()).
    first = min(registered.index(c) for c in MODEL_OPS)
    assert max(registered.index(c) for c in HEADS) < first
    assert registered.index("dense_w8") < registered.index("lm_head_w8")
    assert registered.index("lm_head_w8") < registered.index("draft_head")


def test_register_runs_a_familys_post_dense_before_its_npu(registered):
    for ops in (
        (
            "models.inkling2.model",
            "models.inkling2.attn_res",
            "models.inkling2.sconv",
            "models.inkling2.qr_rel",
            "models.inkling2.npu",
        ),
        ("models.mistral5.ops", "models.mistral5.npu"),
        ("models.qwen3_5.norm", "models.qwen3_5.qk_norm", "models.qwen3_5.npu"),
        ("models.qwen4.hc_ops", "models.qwen4.exp", "models.qwen4.npu"),
        (
            "models.raon1.mini",
            "models.raon1.prefill",
            "models.raon1.decode",
            "models.raon1.npu",
        ),
    ):
        order = [registered.index(op) for op in ops]
        assert order == sorted(order), ops
    assert registered.index("models.raon1.mini") < registered.index("models.raon1.npu")


def test_register_calls_every_op_once(registered):
    assert len(registered) == len(set(registered))
    assert set(registered) == {
        "quantization",
        "startup",
        *CORE,
        *HEADS,
        *MODEL_OPS,
    }


# -- lazy activation (VllmConfig.__post_init__) -------------------------------


def test_register_installs_no_model_plugin_until_a_config_exists(lazy):
    assert lazy.model_ops() == []
    assert set(lazy.calls) == {"quantization", "startup", *CORE, *HEADS}
    assert strix_vllm._activated_plugins == set()
    assert strix_vllm._config_seen is False


def test_post_init_activates_only_the_target_family(lazy):
    lazy.vllm_config(lazy.model_config("Gemma4ForConditionalGeneration"))
    assert lazy.model_ops() == [
        "models.gemma4.overlay",
        "models.gemma4.routing",
        "models.gemma4.npu",
    ]
    assert strix_vllm._activated_plugins == {"gemma4"}
    assert strix_vllm._active_plugin_names_seen == {"gemma4"}
    assert strix_vllm._config_seen is True
    assert lazy.calls.count("__post_init__") == 1  # the wrapped body still ran


def test_post_init_activates_a_dense_qwen3_5(lazy):
    lazy.vllm_config(lazy.model_config("Qwen3_5ForConditionalGeneration"))
    assert lazy.model_ops() == [
        "models.qwen3_5.overlay",
        "models.qwen3_5.norm",
        "models.qwen3_5.qk_norm",
        "models.qwen3_5.npu",
    ]
    assert strix_vllm._activated_plugins == {"qwen3_5"}


@pytest.mark.parametrize(
    ("target", "draft", "ops"),
    [
        (
            "Lfm2MoeForCausalLM",
            "Inkling2DSparkModel",
            [
                "models.inkling2.model",
                "models.inkling2.attn_res",
                "models.inkling2.sconv",
                "models.inkling2.qr_rel",
                "models.lfm2.short_conv",
                "models.inkling2.npu",
                "models.lfm2.npu",
            ],
        ),
        (
            "Qwen4ExpForCausalLM",
            "Raon1MiniForCausalLM",
            [
                "models.qwen4.overlay",
                "models.qwen4.hc_ops",
                "models.qwen4.exp",
                "models.qwen4.abliteration",
                "models.raon1.mini",
                "models.raon1.prefill",
                "models.raon1.decode",
                "models.qwen4.npu",
                "models.raon1.npu",
            ],
        ),
    ],
)
def test_post_init_activates_the_draft_family_too(lazy, target, draft, ops):
    lazy.vllm_config(lazy.model_config(target), lazy.model_config(draft))
    assert lazy.model_ops() == ops


def test_post_init_activates_nothing_for_a_core_only_model(lazy):
    lazy.vllm_config(lazy.model_config("LlamaForCausalLM"))
    assert lazy.model_ops() == []
    assert strix_vllm._config_seen is True
    assert strix_vllm._active_plugin_names_seen == set()
    assert strix_vllm._activated_plugins == set()


def test_post_init_ignores_a_config_without_a_model(lazy):
    lazy.vllm_config(None)
    assert lazy.model_ops() == []
    assert strix_vllm._config_seen is False


def test_post_init_is_idempotent(lazy):
    lazy.vllm_config(lazy.model_config("Gemma4ForConditionalGeneration"))
    calls = list(lazy.calls)
    lazy.vllm_config(lazy.model_config("Gemma4ForConditionalGeneration"))
    assert lazy.calls == [*calls, "__post_init__"]  # no hook ran twice
    assert strix_vllm._activated_plugins == {"gemma4"}


def test_post_init_activates_a_new_family_alone(lazy):
    lazy.vllm_config(lazy.model_config("Gemma4ForConditionalGeneration"))
    calls = list(lazy.calls)
    lazy.vllm_config(lazy.model_config("Qwen4MoeForCausalLM"))
    # The hooks run before the wrapped body, so the config's own setup sees
    # them.
    assert lazy.calls[len(calls) :] == [
        "models.qwen4.overlay",
        "models.qwen4.hc_ops",
        "models.qwen4.exp",
        "models.qwen4.abliteration",
        "models.qwen4.npu",
        "__post_init__",
    ]
    assert strix_vllm._activated_plugins == {"gemma4", "qwen4"}
    assert strix_vllm._active_plugin_names_seen == {"gemma4", "qwen4"}


def test_the_config_patch_is_installed_once(lazy):
    wrapped = lazy.VllmConfig.__post_init__
    strix_vllm._patch_vllm_config_activation(_logger())
    assert lazy.VllmConfig.__post_init__ is wrapped


def test_register_activates_an_already_built_config(lazy, monkeypatch):
    """A config built before register() ran (plugin reloaded) is honoured."""
    config = object.__new__(lazy.VllmConfig)
    config.model_config = lazy.model_config("Raon1MiniForCausalLM")
    config.speculative_config = None
    lazy.current.config = config
    monkeypatch.setattr(strix_vllm, "_registered", False)
    strix_vllm.register()
    assert strix_vllm._activated_plugins == {"raon1"}
    assert "models.raon1.mini" in lazy.calls


# -- the other seams: spawn/unpickle and late draft ---------------------------


def _unposted_config(env, model_config, draft_model_config=None):
    """A config as a spawned worker receives it: pickled by its parent, so
    __post_init__ never ran in this process."""
    config = object.__new__(env.VllmConfig)
    config.model_config = model_config
    config.speculative_config = (
        None
        if draft_model_config is None
        else types.SimpleNamespace(draft_model_config=draft_model_config)
    )
    return config


def test_worker_init_activates_a_spawned_config(lazy):
    """The worker of a spawned (or unpickled) engine activates before it loads
    the model, though its config's __post_init__ ran in another process."""
    env = lazy
    config = _unposted_config(env, env.model_config("Raon1MiniForCausalLM"))
    assert strix_vllm._activated_plugins == set()
    env.WorkerBase(config, 0, 0, "tcp://127.0.0.1:29500")
    assert strix_vllm._activated_plugins == {"raon1"}
    # Before the wrapped __init__ ran, not after.
    assert env.calls.index("models.raon1.mini") < env.calls.index("worker_init")
    assert env.worker_configs == [config]


def test_worker_init_accepts_the_config_by_keyword(lazy):
    lazy.WorkerBase(
        vllm_config=_unposted_config(lazy, lazy.model_config("FlintForCausalLM"))
    )
    assert strix_vllm._activated_plugins == {"flint"}


def test_set_current_vllm_config_activates_a_config_built_elsewhere(lazy):
    env = lazy
    config = _unposted_config(env, env.model_config("Gemma4ForConditionalGeneration"))
    with env.config_module.set_current_vllm_config(config):
        assert strix_vllm._activated_plugins == {"gemma4"}
    assert "models.gemma4.routing" in env.calls
    assert env.enter_configs == [config]


def test_the_seams_rebind_already_imported_modules(lazy):
    """worker_base, gpu_worker and friends imported set_current_vllm_config by
    name before the plugin loaded."""
    assert lazy.config_module.set_current_vllm_config is not (
        lazy.raw_set_current_vllm_config
    )
    assert (
        lazy.gpu_worker.set_current_vllm_config
        is lazy.config_module.set_current_vllm_config
    )
    assert lazy.config_module.set_current_vllm_config.strix_lazy_wrapped
    # A second patch wraps nothing twice.
    orig = lazy.raw_set_current_vllm_config
    strix_vllm._patch_vllm_config_activation(_logger())
    assert lazy.config_module.set_current_vllm_config is not orig
    assert getattr(orig, "strix_lazy_wrapped", False) is False


def test_late_draft_model_config_activates_the_draft_family(lazy):
    """vLLM fills speculative_config.draft_model_config after __post_init__:
    the first config activates the target, the draft joins later."""
    env = lazy
    config = env.vllm_config(env.model_config("Lfm2MoeForCausalLM"))
    assert strix_vllm._activated_plugins == {"lfm2"}
    config.speculative_config = types.SimpleNamespace(
        draft_model_config=env.model_config("Inkling2DSparkModel")
    )
    with env.config_module.set_current_vllm_config(config):
        pass
    assert strix_vllm._activated_plugins == {"lfm2", "inkling2"}
    assert env.model_ops() == [
        "models.lfm2.short_conv",
        "models.lfm2.npu",
        "models.inkling2.model",
        "models.inkling2.attn_res",
        "models.inkling2.sconv",
        "models.inkling2.qr_rel",
        "models.inkling2.npu",
    ]


def test_post_init_skips_a_submodel_config(lazy):
    """A submodel view is derived from a parent config that already activated
    the families in use."""
    model_config = lazy.model_config("Gemma4ForConditionalGeneration")
    model_config.is_submodel_config = True
    lazy.vllm_config(model_config)
    assert lazy.model_ops() == []
    assert strix_vllm._activated_plugins == set()
    assert strix_vllm._config_seen is False


def test_set_current_vllm_config_activates_an_unseen_submodel_view(lazy):
    """A submodel view derived in another process names a family that never
    activated here: it installs its own family, as its parent's config would."""
    config = _unposted_config(lazy, lazy.model_config("Gemma4ForConditionalGeneration"))
    config.model_config.is_submodel_config = True
    with lazy.config_module.set_current_vllm_config(config):
        pass
    assert strix_vllm._activated_plugins == {"gemma4"}
    assert "models.gemma4.routing" in lazy.calls


def test_set_current_vllm_config_skips_an_activated_submodel_view(lazy):
    """The submodel view of a parent that already activated here installs
    nothing a second time."""
    parent = _unposted_config(lazy, lazy.model_config("Gemma4ForConditionalGeneration"))
    with lazy.config_module.set_current_vllm_config(parent):
        pass
    assert strix_vllm._activated_plugins == {"gemma4"}
    ops = lazy.model_ops()
    child = _unposted_config(lazy, lazy.model_config("Gemma4ForConditionalGeneration"))
    child.model_config.is_submodel_config = True
    with lazy.config_module.set_current_vllm_config(child):
        pass
    assert lazy.model_ops() == ops


def test_a_raising_hook_leaves_the_plugin_unactivated(lazy, monkeypatch):
    """A family whose hook raises is not marked activated, so a later config
    retries it instead of running partially installed."""
    env = lazy
    calls: list[str] = []

    def boom():
        calls.append("pre_dense")
        raise RuntimeError("hook failed")

    broken = ModelPlugin(
        name="gemma4",
        architectures=("Gemma4ForConditionalGeneration",),
        register_pre_dense=boom,
        register_post_dense=lambda: calls.append("post_dense"),
    )
    monkeypatch.setattr(
        strix_vllm, "plugins_for_architectures", lambda archs: (broken,)
    )
    config = _unposted_config(env, env.model_config("Gemma4ForConditionalGeneration"))
    with (
        pytest.raises(RuntimeError, match="hook failed"),
        env.config_module.set_current_vllm_config(config),
    ):
        pass
    assert calls == ["pre_dense"]  # post_dense never ran
    assert "gemma4" not in strix_vllm._activated_plugins
    assert strix_vllm._activated_plugins == set()

    healthy = ModelPlugin(
        name="gemma4",
        architectures=("Gemma4ForConditionalGeneration",),
        register_pre_dense=lambda: calls.append("pre_dense"),
        register_post_dense=lambda: calls.append("post_dense"),
        register_npu=lambda: calls.append("npu"),
    )
    monkeypatch.setattr(
        strix_vllm, "plugins_for_architectures", lambda archs: (healthy,)
    )
    strix_vllm._activate_for_config(config, _logger())
    assert calls == ["pre_dense", "pre_dense", "post_dense", "npu"]
    assert strix_vllm._activated_plugins == {"gemma4"}


def test_a_raising_npu_hook_leaves_the_plugin_unactivated(lazy, monkeypatch):
    """register_npu runs after the dense hooks of the same plugin, and the
    plugin only counts as activated once it returned."""
    env = lazy
    state = {"npu_fails": True}
    calls: list[str] = []

    def npu():
        calls.append("npu")
        if state["npu_fails"]:
            raise RuntimeError("npu hook failed")

    plugin = ModelPlugin(
        name="raon1",
        architectures=("Raon1MiniForCausalLM",),
        register_post_dense=lambda: calls.append("post_dense"),
        register_npu=npu,
    )
    monkeypatch.setattr(
        strix_vllm, "plugins_for_architectures", lambda archs: (plugin,)
    )
    config = _unposted_config(env, env.model_config("Raon1MiniForCausalLM"))
    with pytest.raises(RuntimeError, match="npu hook failed"):
        strix_vllm._activate_for_config(config, _logger())
    assert calls == ["post_dense", "npu"]
    assert strix_vllm._activated_plugins == set()
    state["npu_fails"] = False
    strix_vllm._activate_for_config(config, _logger())
    assert calls == ["post_dense", "npu", "post_dense", "npu"]
    assert strix_vllm._activated_plugins == {"raon1"}


# -- _scoped_plugin_names() and the compile cache key -------------------------


def test_scoped_plugin_names_is_all_until_a_config_is_seen(lazy):
    assert strix_vllm._scoped_plugin_names() is None
    lazy.vllm_config(lazy.model_config("Raon1MiniForCausalLM"))
    # vLLM drops the current config after building the engine: what was seen
    # stays the scope.
    assert lazy.current.config is None
    assert strix_vllm._scoped_plugin_names() == frozenset({"raon1"})


def test_scoped_plugin_names_follows_the_live_config(lazy, monkeypatch):
    """A config being built alone decides the scope, without an activation."""
    config = object.__new__(lazy.VllmConfig)
    config.model_config = lazy.model_config("Gemma4ForConditionalGeneration")
    config.speculative_config = None
    monkeypatch.setattr(strix_vllm, "_active_plugin_names_seen", {"raon1"})
    lazy.current.config = config
    assert strix_vllm._scoped_plugin_names() == frozenset({"gemma4"})


def test_scoped_plugin_names_is_all_in_eager_mode(registered):
    assert strix_vllm._scoped_plugin_names() is None


def test_register_scopes_the_cache_key(lazy):
    key = lazy.envs.environment_variables[strix_vllm.CACHE_FACTOR]
    assert callable(key)  # vllm.envs evaluates it lazily
    unscoped = key()
    lazy.vllm_config(lazy.model_config("Raon1MiniForCausalLM"))
    assert key() != unscoped


# -- _cache_factor covers models/ ---------------------------------------------


def _fake_package(root: Path) -> Path:
    pkg = root / "strix_vllm"
    (pkg / "models" / "flint").mkdir(parents=True)
    (pkg / "models" / "raon1").mkdir(parents=True)
    (pkg / "__init__.py").write_text("# package\n")
    (pkg / "norm.py").write_text("norm\n")
    (pkg / "startup.py").write_text("startup\n")
    (pkg / "models" / "__init__.py").write_text("models\n")
    (pkg / "models" / "flint" / "__init__.py").write_text("flint\n")
    (pkg / "models" / "raon1" / "__init__.py").write_text("raon1\n")
    (pkg / "models" / "raon1" / "mini.py").write_text("mini\n")
    return pkg


@pytest.fixture
def fake_package(monkeypatch, tmp_path):
    for key in [k for k in os.environ if k.startswith("STRIX_")]:
        monkeypatch.delenv(key)
    pkg = _fake_package(tmp_path)
    monkeypatch.setattr(strix_vllm, "__file__", str(pkg / "__init__.py"))
    return pkg


def test_cache_factor_hashes_the_model_plugins(fake_package):
    base = strix_vllm._cache_factor(True)
    assert strix_vllm._cache_factor(True) == base
    (fake_package / "models" / "flint" / "__init__.py").write_text("flint, edited\n")
    assert strix_vllm._cache_factor(True) != base


def test_cache_factor_hashes_plugin_paths(fake_package):
    base = strix_vllm._cache_factor(True)
    (fake_package / "models" / "flint").rename(fake_package / "models" / "gemma4")
    assert strix_vllm._cache_factor(True) != base


def test_cache_factor_skips_startup_files_and_bytecode(fake_package):
    base = strix_vllm._cache_factor(True)
    (fake_package / "models" / "__pycache__").mkdir()
    (fake_package / "models" / "__pycache__" / "gen.py").write_text("generated\n")
    (fake_package / "models" / "__pycache__" / "flint.pyc").write_bytes(b"x")
    (fake_package / "startup.py").write_text("startup, edited\n")
    assert strix_vllm._cache_factor(True) == base


def test_cache_factor_uses_paths_relative_to_the_package(monkeypatch, tmp_path):
    for key in [k for k in os.environ if k.startswith("STRIX_")]:
        monkeypatch.delenv(key)
    one = _fake_package(tmp_path / "one")
    two = _fake_package(tmp_path / "two")
    monkeypatch.setattr(strix_vllm, "__file__", str(one / "__init__.py"))
    first = strix_vllm._cache_factor(True)
    monkeypatch.setattr(strix_vllm, "__file__", str(two / "__init__.py"))
    assert strix_vllm._cache_factor(True) == first


def test_scoped_cache_factor_ignores_other_families(fake_package):
    raon1 = strix_vllm._cache_factor(True, plugins={"raon1"})
    flint = strix_vllm._cache_factor(True, plugins={"flint"})
    nothing = strix_vllm._cache_factor(True, plugins=set())
    (fake_package / "models" / "raon1" / "mini.py").write_text("mini, edited\n")
    assert strix_vllm._cache_factor(True, plugins={"raon1"}) != raon1
    assert strix_vllm._cache_factor(True, plugins={"flint"}) == flint
    assert strix_vllm._cache_factor(True, plugins=set()) == nothing


def test_scoped_cache_factor_hashes_shared_sources_for_every_family(fake_package):
    scopes = ({"raon1"}, {"flint"}, set())
    before = {frozenset(s): strix_vllm._cache_factor(True, plugins=s) for s in scopes}
    (fake_package / "norm.py").write_text("norm, edited\n")
    for scope in scopes:
        assert strix_vllm._cache_factor(True, plugins=scope) != before[frozenset(scope)]


def test_scoped_cache_factor_hashes_models_init(fake_package):
    before = strix_vllm._cache_factor(True, plugins=set())
    # models/__init__.py has two parts, so it is never a family's own file.
    (fake_package / "models" / "__init__.py").write_text("models, edited\n")
    assert strix_vllm._cache_factor(True, plugins=set()) != before


def test_unscoped_cache_factor_hashes_every_family(fake_package):
    base = strix_vllm._cache_factor(True)
    assert strix_vllm._cache_factor(True, plugins=None) == base
    (fake_package / "models" / "raon1" / "mini.py").write_text("mini, edited\n")
    assert strix_vllm._cache_factor(True) != base
    # The scope itself counts too: distinct sets never share a key.
    assert strix_vllm._cache_factor(True, plugins=set()) != strix_vllm._cache_factor(
        True, plugins={"raon1"}
    )


# -- _cache_key_for_config() and startup.py's plan fingerprint ----------------


def test_cache_key_for_config_scopes_to_the_family(env, fake_package):
    raon1 = env.vllm_config(env.model_config("Raon1MiniForCausalLM"))
    flint = env.vllm_config(env.model_config("FlintForCausalLM"))
    key = strix_vllm._cache_key_for_config(raon1)
    assert key == strix_vllm._cache_factor(False, plugins={"raon1"})
    assert key != strix_vllm._cache_key_for_config(flint)
    # Only the families in use count, as in the env factor vllm.envs evaluates.
    (fake_package / "models" / "flint" / "__init__.py").write_text("flint, edited\n")
    assert strix_vllm._cache_key_for_config(raon1) == key
    (fake_package / "models" / "raon1" / "mini.py").write_text("mini, edited\n")
    assert strix_vllm._cache_key_for_config(raon1) != key


def test_cache_key_for_config_is_unscoped_in_eager_mode(env, fake_package, monkeypatch):
    monkeypatch.setenv("STRIX_EAGER_PLUGINS", "1")
    config = env.vllm_config(env.model_config("Raon1MiniForCausalLM"))
    assert strix_vllm._cache_key_for_config(config) == strix_vllm._cache_factor(
        False, plugins=None
    )


def test_cache_key_for_config_follows_register(env, fake_package):
    """register() records whether this host is a gfx1151 one: the key outside
    register() must agree with the env factor's."""
    config = env.vllm_config(env.model_config("Raon1MiniForCausalLM"))
    env.current.config = config
    strix_vllm.register()
    assert strix_vllm._gfx1151_active is True
    assert (
        strix_vllm._cache_key_for_config(config)
        == env.envs.environment_variables[strix_vllm.CACHE_FACTOR]()
    )


def test_startup_cache_key_follows_the_config(env, fake_package):
    """startup.py's plan fingerprint keys on the same scoped plugin key once it
    holds the config (vllm.envs evaluates CACHE_FACTOR after that)."""
    startup = importlib.import_module("strix_vllm.startup")
    config = env.vllm_config(env.model_config("Raon1MiniForCausalLM"))
    assert startup._cache_key(config) == strix_vllm._cache_key_for_config(config)
    assert startup._plugin_key(config) == strix_vllm._cache_key_for_config(config)
    # The zero-argument call still answers from vllm.envs, which has not
    # evaluated the factor in this process.
    assert startup._cache_key() == ""


# -- legacy module names ------------------------------------------------------

# The 23 modules that moved into models/<family>/: their pre-refactor names stay
# importable through strix_vllm.__getattr__ for outside callers and the frozen
# copies under tests/legacy_npu/, and still load lazily.
LEGACY_NAMES = (
    "flint_ops",
    "gemma4_routing",
    "inkling2",
    "inkling2_attn_res",
    "inkling2_loop",
    "inkling2_moe",
    "inkling2_qr_rel",
    "inkling2_sconv",
    "short_conv",
    "qwen3_5_norm",
    "qwen3_5_qk_norm",
    "qwen3_5_npu",
    "hc_ops",
    "qwen4_exp",
    "qwen4_exp_npu",
    "qwen4_banks3_npu",
    "qwen4_unsplit_npu",
    "raon1_mini",
    "raon1_mini_kernels",
    "raon1_moe_layout",
    "raon1_prefill",
    "raon1_decode",
    "raon1_npu",
)


def test_legacy_names_cover_every_moved_module():
    assert len(LEGACY_NAMES) == 23
    assert set(strix_vllm._LEGACY_MODEL_MODULES) == set(LEGACY_NAMES)


@pytest.mark.parametrize("name", LEGACY_NAMES)
def test_legacy_names_point_at_moved_modules(name):
    target = strix_vllm._LEGACY_MODEL_MODULES[name]
    assert target.startswith("strix_vllm.models."), target
    # find_spec imports the family package only, never the op module itself.
    assert importlib.util.find_spec(target) is not None, target


@pytest.mark.parametrize("name", LEGACY_NAMES)
def test_getattr_resolves_legacy_names(monkeypatch, name):
    """getattr(strix_vllm, <old>) is the moved module, without importing it.

    A stand-in in sys.modules keeps the resolution (the map, the __getattr__
    path) under test while the real op modules' torch/vllm imports stay out.
    """
    target = strix_vllm._LEGACY_MODEL_MODULES[name]
    fake = types.ModuleType(target)
    monkeypatch.setitem(sys.modules, target, fake)
    assert getattr(strix_vllm, name) is fake


@pytest.mark.parametrize("name", ("flint", "inkling2_typo", "not_a_module"))
def test_getattr_raises_for_unknown_names(name):
    # `flint` is a family descriptor (strix_vllm.models.flint), not a module.
    with pytest.raises(AttributeError, match=f"has no attribute {name!r}"):
        getattr(strix_vllm, name)
