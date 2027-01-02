# SPDX-License-Identifier: GPL-3.0-only
"""vLLM general plugin: swaps in libstrix kernels on gfx1151.

Loaded through the `vllm.general_plugins` entry point in every vLLM process,
possibly more than once. Set STRIX_DISABLE=all (or a comma list of op names,
e.g. rms_norm_gated) to keep vLLM's own kernels.
"""

import contextlib
import hashlib
import importlib
import importlib.util
import os
import sys
from collections.abc import Collection
from pathlib import Path

from strix_vllm.models import (
    ModelPlugin,
    all_plugins,
    build_arch_gates,
    build_fp16_act_unsafe,
    build_fp16_inter_unsafe,
    plugins_for_architectures,
)

_registered = False
# Whether this process is a gfx1151 one, as register() found it: the compile
# cache key needs it outside register() too (_cache_key_for_config).
_gfx1151_active: bool = False
# Model plugins whose hooks are installed. register() leaves them to the
# config's seams by default (VllmConfig.__post_init__, WorkerBase.__init__ and
# set_current_vllm_config; see _patch_vllm_config_activation), so only the
# target and draft architectures in use install anything, and a draft may add
# its own family after the target's.
_activated_plugins: set[str] = set()
# Every plugin name any config so far named: the compile-cache key's scope
# (_scoped_plugin_names) once a config has been built.
_active_plugin_names_seen: set[str] = set()
_config_seen = False
_npu_warned = False
# vLLM env factor that ties compile caches to the plugin (see _cache_factor).
CACHE_FACTOR = "STRIX_VLLM_CACHE_KEY"

# The model-specific op modules live in strix_vllm/models/<family>/ now; these
# are their pre-refactor names, resolved on first use so nothing is imported
# eagerly (tests/legacy_npu/ and outside callers keep working).
_LEGACY_MODEL_MODULES = {
    "flint_ops": "strix_vllm.models.flint.ops",
    "gemma4_routing": "strix_vllm.models.gemma4.routing",
    "inkling2": "strix_vllm.models.inkling2.model",
    "inkling2_attn_res": "strix_vllm.models.inkling2.attn_res",
    "inkling2_loop": "strix_vllm.models.inkling2.loop",
    "inkling2_moe": "strix_vllm.models.inkling2.moe",
    "inkling2_qr_rel": "strix_vllm.models.inkling2.qr_rel",
    "inkling2_sconv": "strix_vllm.models.inkling2.sconv",
    "short_conv": "strix_vllm.models.lfm2.short_conv",
    "qwen3_5_norm": "strix_vllm.models.qwen3_5.norm",
    "qwen3_5_qk_norm": "strix_vllm.models.qwen3_5.qk_norm",
    "qwen3_5_npu": "strix_vllm.models.qwen3_5.npu",
    "hc_ops": "strix_vllm.models.qwen4.hc_ops",
    "qwen4_exp": "strix_vllm.models.qwen4.exp",
    "qwen4_exp_npu": "strix_vllm.models.qwen4.npu",
    "qwen4_banks3_npu": "strix_vllm.models.qwen4.banks3_npu",
    "qwen4_unsplit_npu": "strix_vllm.models.qwen4.unsplit_npu",
    "raon1_mini": "strix_vllm.models.raon1.mini",
    "raon1_mini_kernels": "strix_vllm.models.raon1.kernels",
    "raon1_moe_layout": "strix_vllm.models.raon1.moe_layout",
    "raon1_prefill": "strix_vllm.models.raon1.prefill",
    "raon1_decode": "strix_vllm.models.raon1.decode",
    "raon1_npu": "strix_vllm.models.raon1.npu",
}


def __getattr__(name: str):
    target = _LEGACY_MODEL_MODULES.get(name)
    if target is not None:
        return importlib.import_module(target)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _env_names(var: str) -> set[str]:
    return {s.strip() for s in os.environ.get(var, "").split(",") if s.strip()}


def disabled(op: str) -> bool:
    names = _env_names("STRIX_DISABLE")
    return "all" in names or op in names


def _eager_plugins() -> bool:
    """STRIX_EAGER_PLUGINS: install every model plugin in register() instead
    of the ones the loaded checkpoint's architectures name."""
    return os.environ.get("STRIX_EAGER_PLUGINS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _current_vllm_config():
    """The VllmConfig vLLM is building, or None outside a vLLM process."""
    try:
        from vllm.config import get_current_vllm_config_or_none
    except (ImportError, AttributeError):
        return None
    return get_current_vllm_config_or_none()


def _config_architectures(vllm_config) -> list[str]:
    """Architectures of a VllmConfig's target model and of its draft model."""
    archs: list[str] = []
    for model_config in (
        getattr(vllm_config, "model_config", None),
        # DSpark/DFlash/EAGLE/assistant drafts are model classes of their own.
        getattr(
            getattr(vllm_config, "speculative_config", None),
            "draft_model_config",
            None,
        ),
    ):
        if model_config is None:
            continue
        hf_config = getattr(model_config, "hf_config", None)
        archs.extend(getattr(hf_config, "architectures", None) or ())
        arch = getattr(model_config, "architecture", None)
        if arch:
            archs.append(arch)
    return archs


def _activate_plugins(plugins: Collection[ModelPlugin], logger) -> None:
    """Install the hooks of the plugins not activated yet.

    register() has already run the core ops and the dense heads, so a family's
    pre_dense/post_dense hooks run after them in both eager and lazy mode, and
    only a config's own families are installed in lazy mode. A plugin counts as
    activated only once all of its hooks returned: a raising hook leaves
    nothing half-installed marked, so a later config retries it.
    """
    global _npu_warned
    pending = [p for p in plugins if p.name not in _activated_plugins]
    if not pending:
        return
    for plugin in pending:
        _active_plugin_names_seen.add(plugin.name)
        if plugin.register_pre_dense is not None:
            plugin.register_pre_dense()
        if plugin.register_post_dense is not None:
            plugin.register_post_dense()
        if plugin.register_npu is None:
            _activated_plugins.add(plugin.name)
    npu_plugins = [p for p in pending if p.register_npu is not None]
    if npu_plugins:
        # On where the XDNA2 NPU is usable (npu.unavailable());
        # STRIX_DISABLE=npu turns it off.
        from strix_vllm import npu

        # The device is there but not usable in this process (memlock, library,
        # permissions): say why once; the hooks stay off. No device: nothing
        # logged.
        if (
            not _npu_warned
            and not disabled("npu")
            and not npu.forced()
            and os.path.exists(npu.DEVICE)
        ):
            _npu_warned = True
            why = npu.unavailable()
            if why:
                logger.warning("libstrix: npu prefill off: %s", why)
        for plugin in npu_plugins:
            plugin.register_npu()
            _activated_plugins.add(plugin.name)
    logger.info(
        "libstrix: activated model plugins: %s", ", ".join(p.name for p in pending)
    )


def _activate_for_config(vllm_config, logger) -> None:
    """Activate the plugins a built VllmConfig names, and remember them."""
    global _config_seen
    _config_seen = True
    matched = plugins_for_architectures(_config_architectures(vllm_config))
    _active_plugin_names_seen.update(p.name for p in matched)
    _activate_plugins(matched, logger)


def _submodel_config(vllm_config) -> bool:
    """Whether a config is a submodel's derived view (vLLM sets
    `is_submodel_config` on the copy it derives from a parent config, e.g. a
    language-model or draft view): the parent already activated the families in
    use, and the view shares its architectures."""
    model_config = getattr(vllm_config, "model_config", None)
    return bool(getattr(model_config, "is_submodel_config", False))


def _names_unactivated(vllm_config) -> bool:
    """Whether a config names a plugin that no config has activated yet.

    A submodel view shares its parent's architectures, so it installs nothing
    once the parent ran here; a view whose parent ran in another process (a
    spawned worker's unpickled config) still has to activate its own family.
    """
    return any(
        p.name not in _activated_plugins
        for p in plugins_for_architectures(_config_architectures(vllm_config))
    )


def _activate_new_architectures(vllm_config, logger) -> None:
    """Activate a plugin a config named only after its wrapped body ran.

    VllmConfig.__post_init__ fills in `speculative_config.draft_model_config`
    inside the body, so the architectures the config names beforehand are the
    target's alone; the draft's family installs after that, still before any
    hook of the target's family runs its model.
    """
    if _names_unactivated(vllm_config):
        _activate_for_config(vllm_config, logger)


def _patch_vllm_config_activation(logger) -> None:
    """Activate the model plugins when vLLM's config for the checkpoint it
    loads becomes available.

    vllm.general_plugins loads before ModelConfig exists, so the checkpoint's
    architectures are unknown in register(). There are three seams, because the
    config is not always built in this process:

    - VllmConfig.__post_init__: the usual path (the API server, a bench
      script). The hooks run before the wrapped body, so the model hooks inside
      try_verify_and_update_config() and _set_cudagraph_sizes() see the active
      plugins, and _active_plugin_names_seen is filled before any compile-cache
      key is evaluated (see _scoped_plugin_names). A draft's model_config is
      filled in inside the body, so its family activates after it, still before
      the config is used. A submodel view is skipped.
    - WorkerBase.__init__: a spawned worker gets a VllmConfig pickled by its
      parent, so its __post_init__ never ran here. The hooks run before the
      worker loads the model.
    - set_current_vllm_config: it wraps model construction and every step, so
      it catches a config built elsewhere, a draft model filled in after
      __post_init__ (`speculative_config.draft_model_config`), and a submodel
      view whose family is not active yet (one derived in another process).

    The engine core and workers are forked after the parent's config exists:
    they inherit the hooks and _activated_plugins.
    """
    try:
        from vllm.config.vllm import VllmConfig
    except (ImportError, AttributeError):
        return
    orig = VllmConfig.__post_init__
    if not getattr(orig, "strix_lazy_wrapped", False):

        def _post_init(self, *args, **kwargs):
            if not _submodel_config(self) and (
                _config_architectures(self) or getattr(self, "model_config", None)
            ):
                _activate_for_config(self, logger)
            out = orig(self, *args, **kwargs)
            # The wrapped body may have filled in `draft_model_config`: its
            # family activates here, before the config is handed out.
            if not _submodel_config(self):
                _activate_new_architectures(self, logger)
            return out

        _post_init.strix_lazy_wrapped = True
        VllmConfig.__post_init__ = _post_init
    _patch_worker_init(logger)
    _patch_set_current_vllm_config(logger)


def _patch_worker_init(logger) -> None:
    """Activate from the config a worker is constructed with: a spawned or
    unpickled worker never runs its parent's VllmConfig.__post_init__."""
    try:
        from vllm.v1.worker.worker_base import WorkerBase
    except (ImportError, AttributeError):
        return
    orig = WorkerBase.__init__
    if getattr(orig, "strix_lazy_wrapped", False):
        return

    def _worker_init(self, *args, **kwargs):
        # WorkerBase.__init__(self, vllm_config, local_rank, ...): the config
        # is positional in every call site, keyword here for safety.
        vllm_config = args[0] if args else kwargs.get("vllm_config")
        if vllm_config is not None:
            _activate_for_config(vllm_config, logger)
        return orig(self, *args, **kwargs)

    _worker_init.strix_lazy_wrapped = True
    WorkerBase.__init__ = _worker_init


def _patch_set_current_vllm_config(logger) -> None:
    """Activate when vLLM enters the config it is about to build or run with.

    set_current_vllm_config wraps model construction and the per-step paths, so
    it sees a config this process did not build and a draft model that
    __post_init__ ran without (`speculative_config.draft_model_config` is filled
    in when speculative decoding is set up).
    """
    try:
        from vllm.config import set_current_vllm_config
    except (ImportError, AttributeError):
        return
    orig = set_current_vllm_config
    if getattr(orig, "strix_lazy_wrapped", False):
        return

    @contextlib.contextmanager
    def _set_current_vllm_config(vllm_config, *args, **kwargs):
        if vllm_config is not None and (
            not _submodel_config(vllm_config) or _names_unactivated(vllm_config)
        ):
            _activate_for_config(vllm_config, logger)
        with orig(vllm_config, *args, **kwargs):
            yield

    _set_current_vllm_config.strix_lazy_wrapped = True
    # Modules that imported it by name before the plugin loaded (worker_base,
    # gpu_worker, model_runner, the compilation passes), as startup.py does for
    # copy_weight_.
    for name, module in list(sys.modules.items()):
        if (
            module is not None
            and name.startswith("vllm")
            and module.__dict__.get("set_current_vllm_config") is orig
        ):
            module.set_current_vllm_config = _set_current_vllm_config


# Swaps that were measured (speed and accuracy) on one model family only.
# They change numerics or memory, so elsewhere they stay off unless
# STRIX_ENABLE names them: tuning them for one model cannot change another.
# Each family enables a swap for exactly the architectures it was measured on
# (models/<family>/); what each swap does is in strix_vllm/models/__init__.py.
ARCH_GATED = build_arch_gates()

# Models whose activations leave the fp16 range, and models whose expert
# intermediate does while their expert input does not (both documented in
# strix_vllm/models/__init__.py).
FP16_ACT_UNSAFE = build_fp16_act_unsafe()
FP16_INTER_UNSAFE = build_fp16_inter_unsafe()


def _model_architectures() -> list[str]:
    """Architectures of the model being loaded; [] outside a vLLM config."""
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    model_config = getattr(config, "model_config", None)
    if model_config is None:
        return []
    archs = list(getattr(model_config.hf_config, "architectures", None) or [])
    try:
        archs.append(model_config.architecture)
    except Exception:
        pass
    return archs


def model_gate(op: str) -> bool:
    """Whether an ARCH_GATED swap applies to the model being loaded."""
    if disabled(op):
        return False
    if op in _env_names("STRIX_ENABLE"):
        return True
    archs = _model_architectures()
    on = any(a in ARCH_GATED.get(op, ()) for a in archs)
    from vllm.logger import init_logger

    init_logger(f"vllm.{__name__}").info_once(
        "libstrix: %s %s for %s%s",
        op,
        "on" if on else "off",
        archs[0] if archs else "unknown model",
        "" if on else f" (not measured there; STRIX_ENABLE={op} to try it)",
    )
    return on


def fp16_intermediate_unsafe() -> bool:
    """Whether the model being loaded is in FP16_INTER_UNSAFE."""
    return any(a in FP16_INTER_UNSAFE for a in _model_architectures())


def strix_expert_flags() -> tuple[bool, bool]:
    """Return (hadamard128, lut16) from the loaded checkpoint's hf_config."""
    try:
        from vllm.config import get_current_vllm_config_or_none

        config = get_current_vllm_config_or_none()
    except Exception:
        return False, False
    hf_cfg = getattr(getattr(config, "model_config", None), "hf_config", None)
    if hf_cfg is None:
        return False, False
    text_cfg = getattr(hf_cfg, "text_config", None)
    hadamard = getattr(hf_cfg, "strix_expert_hadamard", None)
    if hadamard is None and text_cfg is not None:
        hadamard = getattr(text_cfg, "strix_expert_hadamard", None)
    w4_lut = getattr(hf_cfg, "strix_w4_lut", None)
    if w4_lut is None and text_cfg is not None:
        w4_lut = getattr(text_cfg, "strix_w4_lut", None)
    return hadamard == 128, w4_lut == "lut16"


def fp16_activations_ok(op: str) -> bool:
    """Whether the model being loaded may run `op`, a kernel that rounds its
    activations to fp16 (False for FP16_ACT_UNSAFE architectures)."""
    archs = _model_architectures()
    ok = not any(a in FP16_ACT_UNSAFE for a in archs)
    if not ok:
        from vllm.logger import init_logger

        init_logger(f"vllm.{__name__}").info_once(
            "libstrix: %s off for %s (activations exceed the fp16 range)",
            op,
            archs[0],
        )
    return ok


def _strix_build_id() -> bytes:
    """strix/_C.buildid: the build id of _C.so (a hash of the C++ sources it
    was built from, csrc/dispatch/buildid.py), found without importing strix
    (which would load the library)."""
    spec = importlib.util.find_spec("strix")
    for d in (spec.submodule_search_locations or []) if spec else []:
        p = Path(d) / "_C.buildid"
        if p.is_file():
            return p.read_bytes()
    return b"no strix/_C.buildid"


_CACHE_SKIP_FILES = {"startup.py", "prefetch.py"}
_CACHE_SKIP_ENV = {
    "STRIX_PREFETCH",
    "STRIX_MIN_AVAIL_GB",
    "STRIX_MIN_GPU_FREE_GB",
    "STRIX_NPU_DIAG",
    "STRIX_NPU_BUDGET_GB",
    "STRIX_DENSE_W8_CHECK",
    "STRIX_TRIM_CUDAGRAPHS",
}


def _scoped_plugin_names() -> frozenset[str] | None:
    """The model plugins a compile-cache key should cover, or None for all.

    None (every source hashed) until vLLM's config names the model, or with
    STRIX_EAGER_PLUGINS: hooks nobody ruled out may then run, and a cold
    recompile is cheaper than replaying another model's graph.
    """
    if _eager_plugins():
        return None
    config = _current_vllm_config()
    if config is not None and getattr(config, "model_config", None) is not None:
        return frozenset(
            p.name for p in plugins_for_architectures(_config_architectures(config))
        )
    if _config_seen:
        return frozenset(_active_plugin_names_seen)
    return None


def _abliteration_cache_factor() -> str:
    """Return the validated overlay's cache factor, if abliteration is active.

    Keep the runtime import lazy: a cold unset or disabled overlay has no
    effect beyond the environment values already hashed by ``_cache_factor``.
    If an overlay was already validated, disabling or unsetting it is delegated
    to the runtime so that unsupported mid-process lifecycle changes are
    rejected rather than returning a different key with old bindings.
    ``cache_factor_from_env`` uses the runtime's validated process spec when one
    is already loaded, so it does not resolve an ``hf://`` path again. If no
    spec has been loaded yet, its load/resolution is a startup operation; this
    function is only called while constructing a compile-cache key, never in a
    forward pass. Unchanged sources reuse that spec; a mid-process source change
    is rejected rather than pairing new cache identity with old layer bindings.
    """
    if disabled("abliteration") or not os.environ.get(
        "STRIX_ABLITERATION_OVERLAY", ""
    ).strip():
        # A process that already validated an overlay must not silently turn
        # into a differently keyed process while old layer bindings remain.
        # Avoid importing the runtime at all for the usual unset/disabled cold
        # start; an already imported runtime can perform the lifecycle check.
        runtime = sys.modules.get(f"{__name__}.abliteration_runtime")
        if runtime is not None and getattr(runtime, "_spec", None) is not None:
            return runtime.cache_factor_from_env()
        return ""
    from strix_vllm import abliteration_runtime

    return abliteration_runtime.cache_factor_from_env()


def _cache_factor(active: bool, *, plugins: Collection[str] | None = None) -> str:
    """Whether the plugin is active, graph-relevant STRIX_* env vars, a digest
    of graph-relevant plugin Python sources, the build id of _C.so, and any
    active validated abliteration overlay.

    Some swaps (OOT norm, W8A16 apply, GEMM wrapper) live in code that
    torch.compile traces, and vLLM keys its compile caches on its own env vars
    and config only, so without this a graph traced with the plugin off (or an
    older plugin) is replayed with it on. Activity counts on its own: a host
    whose first GPU is not the gfx1151 traces with the plugin inactive.
    Startup-only files and runtime/diagnostic switches that do not alter
    traced graphs are excluded so editing them never triggers a cold recompile.
    Every other source under the package counts, path first, so the per-model
    descriptors (models/<family>/) count too, including a rename.
    Routing that runs in C++ (inside _C.so) counts through the build id.

    `plugins` names the model plugins in use (_scoped_plugin_names): only
    models/<family>/ of those families is hashed, so editing one family's ops
    does not invalidate another family's compile cache. models/__init__.py and
    the shared modules always count. None hashes every family, the safe
    superset.
    """
    h = hashlib.sha256(b"active" if active else b"inactive")
    # Empty counts as unset (compose passes every switch, mostly empty).
    for key in sorted(
        k
        for k, v in os.environ.items()
        if k.startswith("STRIX_")
        and v
        and k not in _CACHE_SKIP_ENV
        and not k.startswith("STRIX_TEST_")
    ):
        h.update(f"{key}={os.environ[key]};".encode())
    # The env value names the overlay, but not its contents. Mix the validated
    # fingerprint as well so editing an overlay in place invalidates graphs on
    # the next startup. Mid-process edits are rejected by the runtime instead
    # of silently reusing old bindings with a new fingerprint. The fingerprint
    # covers directions, alphas, active layers, and scalar options.
    overlay_factor = _abliteration_cache_factor()
    if overlay_factor:
        h.update(overlay_factor.encode("ascii") + b";")
    if plugins is not None:
        # Distinct sets never collide, so a graph traced for one set is not
        # replayed for another.
        h.update(b"plugins=" + ",".join(sorted(plugins)).encode() + b";")
    pkg_dir = Path(__file__).parent
    sources = sorted(
        pkg_dir.rglob("*.py"), key=lambda f: f.relative_to(pkg_dir).as_posix()
    )
    for f in sources:
        parts = f.relative_to(pkg_dir).parts
        if "__pycache__" in f.parts:
            continue
        if f.parent == pkg_dir and f.name in _CACHE_SKIP_FILES:
            continue
        # models/<family>/... (models/__init__.py has two parts and always
        # counts): only the families in use.
        family = parts[1] if len(parts) >= 3 and parts[0] == "models" else None
        if plugins is not None and family is not None and family not in plugins:
            continue
        h.update("/".join(parts).encode())
        h.update(f.read_bytes())
    spec = importlib.util.find_spec("strix")
    for d in (spec.submodule_search_locations or []) if spec else []:
        for f in sorted(Path(d).glob("*.py")):
            h.update(f.read_bytes())
    h.update(b"strix _C " + _strix_build_id())
    return h.hexdigest()[:16]


def _cache_key_for_config(vllm_config) -> str:
    """_cache_factor scoped to the model plugins `vllm_config` names.

    vllm.envs evaluates the CACHE_FACTOR entry once, when enable_envs_cache()
    runs, after this config exists; a caller that holds the config earlier
    (startup.py's plan fingerprint) gets the same key here.
    """
    if _eager_plugins():
        return _cache_factor(_gfx1151_active, plugins=None)
    plugins = frozenset(
        p.name for p in plugins_for_architectures(_config_architectures(vllm_config))
    )
    return _cache_factor(_gfx1151_active, plugins=plugins)


class _GdnRecoverSSM:
    """The Triton kernels of GDN RecoverSSM (strix_vllm.gdn_recoverssm), for
    the strix-vllm fork's seam. Imported on first use: the plugin loads before
    vLLM has finished importing."""

    @staticmethod
    def verify(*args, **kwargs):
        from strix_vllm.gdn_recoverssm import gdn_recoverssm_verify

        return gdn_recoverssm_verify(*args, **kwargs)

    @staticmethod
    def create_commit_context(layers, *, spec_query_len, max_num_reqs):
        from strix_vllm.gdn_recoverssm import GDNRecoverSSMCommitContext

        return GDNRecoverSSMCommitContext.create(
            layers, spec_query_len=spec_query_len, max_num_reqs=max_num_reqs
        )


def _register_gdn_recoverssm() -> None:
    """--use-replayssm on Qwen GDN needs these kernels, so they register
    whatever STRIX_DISABLE says. A fork without the seam carries them itself."""
    try:
        from vllm.model_executor.layers.mamba.ops import gdn_recoverssm as seam
    except ImportError:
        return
    register_provider = getattr(seam, "register_gdn_recoverssm", None)
    if register_provider is not None:
        register_provider(_GdnRecoverSSM())


def register() -> None:
    global _registered, _gfx1151_active
    if _registered:
        return
    _registered = True

    # vLLM's VLLM_RELOAD_MODE=auto (upstream #71565) records a checkpoint layout
    # at every load for direct weight reload, which only RL weight updates use.
    # The record keeps a draft's own embed_tokens / lm_head alive after the
    # target's replace them (model._ckpt_modules) and keeps ROCm-padded FP8
    # storages after the strix FP8 repack (replace_parameter whole_storage):
    # 1-5.5 GiB of weights. vLLM reads it lazily at load, after plugins load; an
    # explicit setting wins.
    os.environ.setdefault("VLLM_RELOAD_MODE", "layerwise")
    # The startup plan (strix_vllm/startup.py) is on where the plugin's
    # fingerprint keys apply it, off elsewhere; empty counts as unset (compose
    # passes it empty), which vLLM would fail to parse.
    plan_unset = not os.environ.get("VLLM_ENABLE_STARTUP_PLAN")
    if plan_unset:
        os.environ["VLLM_ENABLE_STARTUP_PLAN"] = "0"

    from vllm import envs
    from vllm.logger import init_logger
    from vllm.platforms import current_platform

    gfx1151 = False
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx1151

        gfx1151 = on_gfx1151()
    _gfx1151_active = gfx1151
    # vllm.envs evaluates this lazily until enable_envs_cache(), after
    # VllmConfig.__post_init__ has activated the model plugins: the key then
    # covers the families in use, so editing one model's ops leaves the other
    # models' compile caches valid.
    envs.environment_variables.setdefault(
        CACHE_FACTOR,
        lambda: _cache_factor(_gfx1151_active, plugins=_scoped_plugin_names()),
    )

    logger = init_logger(f"vllm.{__name__}")
    # What a model needs to load or run at all (a checkpoint format, the
    # RecoverSSM kernels): registered whatever STRIX_DISABLE says, so stock
    # runs it too.
    from strix_vllm import quantization

    quantization.register()
    _register_gdn_recoverssm()
    if not current_platform.is_rocm():
        return
    # Compact runtime images omit torch/lib/aotriton.images; keep HF vision
    # towers (e.g. Gemma-4) using PyTorch SDPA from hitting hipErrorInvalidImage.
    import torch

    if not (Path(torch.__file__).parent / "lib" / "aotriton.images").is_dir():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    if not gfx1151:
        logger.info("libstrix: not gfx1151, plugin inactive")
        return
    if disabled("all"):
        logger.info("libstrix: disabled by STRIX_DISABLE=all")
        return

    # Loads torch.ops.strix in this process: several swaps call the ops
    # directly, and models without GDN layers import nothing else from strix.
    import strix  # noqa: F401

    # Startup: the startup plan on by default, and no encoder profiling pass
    # when the KV cache size is fixed (strix_vllm/startup.py).
    if not disabled("startup"):
        from strix_vllm import startup

        if plan_unset:
            os.environ["VLLM_ENABLE_STARTUP_PLAN"] = "1"
        startup.register()

    # 1. Core shared ops: the swaps every model family's kernels build on.
    from strix_vllm import (
        attn,
        fp8,
        gdn,
        gdn_recoverssm_hip,
        gemm,
        int8,
        linear,
        moe,
        mxfp4,
        mxfp8,
        norm,
    )

    for module in (
        int8,
        linear,
        mxfp4,
        mxfp8,
        fp8,
        gemm,
        norm,
        moe,
        gdn,
        gdn_recoverssm_hip,
        attn,
    ):
        module.register()

    # 2. dense_w8 copies the bf16 dense linears, then the heads on top of them.
    from strix_vllm import (
        dense_w8,
        draft_head,
        hybrid_adaptive,
        lm_head_w8,
        suffix_cascade,
    )

    dense_w8.register()
    # After dense_w8: its hooks on the unquantized methods run inside these.
    lm_head_w8.register()
    draft_head.register()
    suffix_cascade.register()
    hybrid_adaptive.register()

    # 3. Model plugins: their own ops (the families' forwards hook the methods
    # 2 replaced) and the NPU. By default only the target and draft
    # architectures in use install anything, when vLLM builds the config for
    # the checkpoint it loads; STRIX_EAGER_PLUGINS installs them all here.
    if _eager_plugins():
        _activate_plugins(all_plugins(), logger)
        logger.info("libstrix: plugin registered")
        return
    _patch_vllm_config_activation(logger)
    config = _current_vllm_config()
    if getattr(config, "model_config", None) is not None:
        # A config already built (a plugin loaded twice, a test): our wrapper
        # never saw it.
        _activate_for_config(config, logger)
    logger.info("libstrix: plugin registered (model plugins activate with the config)")
