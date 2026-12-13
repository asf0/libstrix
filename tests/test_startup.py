# SPDX-License-Identifier: GPL-3.0-only
"""Startup plan fingerprint (strix_vllm/startup.py): every setting the KV cache
size depends on changes it; nothing that varies between starts of one recipe
does. CPU only."""

import copy
import ctypes
import gc
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from strix_vllm import startup


def _ensure_strix(monkeypatch):
    """Stub `strix` and `torch.ops.strix` when `_C.so` is absent/stale on host."""
    try:
        import strix  # noqa: F401
        return
    except ImportError:
        pass

    class _FakeC:
        LM_HEAD_W8_SKINNY_MAX_ROWS = 8
        LM_HEAD_W4_MAX_ROWS = 64
        DENSE_W8_MAX_SKINNY_BATCH_SIZE = 8
        DENSE_W8_ALWAYS_ROWS = 4
        DENSE_W8_LARGE_NUMEL = 8 << 20
        DENSE_W8_STREAM_MAX_ROWS = 64
        DENSE_W8_CONVERT_OK = 0
        DENSE_W8_CONVERT_REFUSED = 1
        DENSE_W8_CONVERT_DISAGREES = 2

        def __getattr__(self, _name):
            return lambda *a, **kw: None

    strix_mod = types.ModuleType("strix")
    strix_mod._C = _FakeC()
    monkeypatch.setitem(sys.modules, "strix", strix_mod)
    monkeypatch.setattr(
        torch.classes,
        "strix",
        SimpleNamespace(NpuBuilder=SimpleNamespace(code_norms=None)),
        raising=False,
    )
    for op_name in (
        "dispatch_init",
        "dense_w8_quantize",
        "dense_w8_convert",
        "lm_head_w8_quantize",
        "lm_head_w8",
        "lm_head_w8_rescore",
        "lm_head_w8_rescore_top",
        "lm_head_w8_check",
        "lm_head_w4_rescore_top",
        "lm_head_rescore_select",
        "lm_head_rescore_apply",
    ):
        monkeypatch.setattr(torch.ops.strix, op_name, lambda *a, **kw: None, raising=False)


def config():
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            gpu_memory_utilization=0.85, cache_dtype="int8_per_token_head",
            mamba_cache_dtype="auto", enable_prefix_caching=True, num_gpu_blocks_override=None,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=8, max_num_batched_tokens=8192,
            max_num_encoder_input_tokens=16384, encoder_cache_size=16384,
        ),
        model_config=SimpleNamespace(
            max_model_len=262144,
            multimodal_config=SimpleNamespace(
                limit_per_prompt={}, mm_processor_kwargs=None,
                language_model_only=False, mm_encoder_attn_backend="TRITON_ATTN",
            ),
        ),
        speculative_config=SimpleNamespace(
            method="dflash", model="/models/Qwen3.8-27B-DFlash2",
            num_speculative_tokens=7, quantization="fp8_per_channel",
        ),
    )


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k in list(__import__("os").environ):
        if k.startswith(("VLLM_", "STRIX_")):
            monkeypatch.delenv(k)
    _ensure_strix(monkeypatch)
    from strix_vllm import npu

    monkeypatch.setattr(npu, "unavailable", lambda: "no /dev/accel/accel0")
    monkeypatch.setattr(startup, "_cache_key", lambda: "plugin-a")


CHANGES = [
    ("cache_config", "gpu_memory_utilization", 0.80),
    ("cache_config", "cache_dtype", "fp8"),
    ("scheduler_config", "max_num_seqs", 4),
    ("scheduler_config", "max_num_batched_tokens", 16384),
    ("scheduler_config", "encoder_cache_size", 8192),
    ("model_config", "max_model_len", 131072),
    ("speculative_config", "num_speculative_tokens", 3),
    ("speculative_config", "model", "/models/other"),
]


@pytest.mark.parametrize("section,field,value", CHANGES)
def test_setting_changes_fingerprint(section, field, value):
    a = config()
    b = copy.deepcopy(a)
    setattr(getattr(b, section), field, value)
    assert startup.fingerprint_extra(a) != startup.fingerprint_extra(b)


def test_mm_limits_and_no_draft_change_fingerprint():
    a = config()
    b = copy.deepcopy(a)
    b.model_config.multimodal_config.limit_per_prompt = {"image": 0}
    c = copy.deepcopy(a)
    c.speculative_config = None
    fps = {startup.fingerprint_extra(x) for x in (a, b, c)}
    assert len(fps) == 3


def test_env_plugin_and_npu_change_fingerprint(monkeypatch):
    base = startup.fingerprint_extra(config())
    monkeypatch.setenv("STRIX_ENABLE", "npu")
    assert startup.fingerprint_extra(config()) != base
    monkeypatch.delenv("STRIX_ENABLE")
    monkeypatch.setenv("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "0")
    assert startup.fingerprint_extra(config()) != base
    monkeypatch.delenv("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS")
    monkeypatch.setattr(startup, "_cache_key", lambda: "plugin-b")
    assert startup.fingerprint_extra(config()) != base
    monkeypatch.setattr(startup, "_cache_key", lambda: "plugin-a")
    from strix_vllm import npu

    monkeypatch.setattr(npu, "unavailable", lambda: None)
    assert startup.fingerprint_extra(config()) != base


def test_ports_and_paths_do_not_change_fingerprint(monkeypatch):
    base = startup.fingerprint_extra(config())
    monkeypatch.setenv("VLLM_PORT", "12345")
    monkeypatch.setenv("VLLM_CACHE_ROOT", "/elsewhere")
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "1")
    assert startup.fingerprint_extra(config()) == base
    assert startup.fingerprint_extra(config()) == base  # deterministic


# -- CUDA graph trimming -------------------------------------------------------


def _stub_vllm_cudagraph(monkeypatch, set_sizes_fn=None):
    class FakeCUDAGraphMode:
        def __init__(self, name):
            self.name = name

        def mixed_mode(self):
            if self in (FakeCUDAGraphMode.FULL_AND_PIECEWISE, FakeCUDAGraphMode.PIECEWISE):
                return FakeCUDAGraphMode.PIECEWISE
            return FakeCUDAGraphMode.NONE

    FakeCUDAGraphMode.NONE = FakeCUDAGraphMode("NONE")
    FakeCUDAGraphMode.PIECEWISE = FakeCUDAGraphMode("PIECEWISE")
    FakeCUDAGraphMode.FULL_DECODE_ONLY = FakeCUDAGraphMode("FULL_DECODE_ONLY")
    FakeCUDAGraphMode.FULL_AND_PIECEWISE = FakeCUDAGraphMode("FULL_AND_PIECEWISE")

    class FakeVllmConfig:
        def _set_cudagraph_sizes(self):
            if set_sizes_fn is not None:
                set_sizes_fn(self)

    comp_mod = types.ModuleType("vllm.config.compilation")
    comp_mod.CUDAGraphMode = FakeCUDAGraphMode
    vllm_cfg_mod = types.ModuleType("vllm.config.vllm")
    vllm_cfg_mod.VllmConfig = FakeVllmConfig
    cfg_pkg = types.ModuleType("vllm.config")
    cfg_pkg.__path__ = []
    cfg_pkg.compilation = comp_mod
    cfg_pkg.vllm = vllm_cfg_mod
    if "vllm" not in sys.modules:
        vllm_pkg = types.ModuleType("vllm")
        vllm_pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)
    monkeypatch.setitem(sys.modules, "vllm.config", cfg_pkg)
    monkeypatch.setitem(sys.modules, "vllm.config.compilation", comp_mod)
    monkeypatch.setitem(sys.modules, "vllm.config.vllm", vllm_cfg_mod)
    return FakeCUDAGraphMode, FakeVllmConfig


def _cudagraph_cfg(
    mode,
    *,
    max_num_seqs=8,
    decode_query_len=3,
    q_lens=(1, 3),
    decode_reqs=(1, 2, 4, 8),
    prefill_sizes=(1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48),
    capture_sizes=(1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48),
):
    # A sequence of query lengths maps each to the full batch grid; an explicit
    # {query_len: max_requests} dict passes through (dynamic speculative
    # decoding runs wider query lengths only for smaller batches).
    query_lens = (
        dict(q_lens) if isinstance(q_lens, dict) else {q: max_num_seqs for q in q_lens}
    )
    cc = SimpleNamespace(
        cudagraph_mode=mode,
        prefill_cudagraph_capture_token_sizes=list(prefill_sizes) if prefill_sizes is not None else None,
        max_prefill_cudagraph_capture_tokens=max(prefill_sizes) if prefill_sizes else None,
        decode_cudagraph_capture_request_sizes=list(decode_reqs) if decode_reqs is not None else None,
        max_decode_cudagraph_capture_requests=None,
        cudagraph_capture_sizes=list(capture_sizes) if capture_sizes is not None else None,
        max_cudagraph_capture_size=max(capture_sizes) if capture_sizes else None,
        post_init_calls=0,
    )
    cc.post_init_cudagraph_sizes = lambda: setattr(cc, "post_init_calls", cc.post_init_calls + 1)
    return SimpleNamespace(
        compilation_config=cc,
        model_config=SimpleNamespace(enforce_eager=False),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs, max_num_batched_tokens=8192),
        uniform_decode_query_len=decode_query_len,
        get_decode_cudagraph_query_lens=lambda q: dict(query_lens),
        speculative_config=None,
    )


def test_trim_cudagraph_sizes_trims_low_concurrency_and_keeps_decode(monkeypatch):
    FakeMode, _ = _stub_vllm_cudagraph(monkeypatch)
    cfg = _cudagraph_cfg(FakeMode.FULL_AND_PIECEWISE, max_num_seqs=8, decode_query_len=3, q_lens=(1, 3))
    cc = cfg.compilation_config

    startup._trim_cudagraph_sizes(cfg)

    assert cc.prefill_cudagraph_capture_token_sizes == [1, 2, 3, 4, 6, 12, 24]
    assert cc.max_prefill_cudagraph_capture_tokens == 24
    assert cc.cudagraph_capture_sizes == [1, 2, 3, 4, 6, 8, 12, 24]
    assert cc.max_cudagraph_capture_size == 24
    for n in cc.decode_cudagraph_capture_request_sizes:
        for q in (1, 3):
            if n * q <= 8 * 3:
                assert n * q in cc.cudagraph_capture_sizes
    assert cc.post_init_calls == 1


def test_trim_cudagraph_sizes_respects_per_query_len_max_batch(monkeypatch):
    FakeMode, _ = _stub_vllm_cudagraph(monkeypatch)
    # Dynamic speculative decoding: query length 3 only runs at one request,
    # query length 1 up to four. The prefill grid is already trimmed, so the
    # merged list can only carry the valid decode token sizes.
    cfg = _cudagraph_cfg(
        FakeMode.FULL_AND_PIECEWISE,
        max_num_seqs=4,
        decode_query_len=3,
        q_lens={3: 1, 1: 4},
        decode_reqs=[1, 2, 4],
        prefill_sizes=(1, 2, 4),
    )
    cc = cfg.compilation_config

    startup._trim_cudagraph_sizes(cfg)

    sizes = cc.cudagraph_capture_sizes
    assert 3 in sizes  # 1 * 3: the widest batch running query length 3
    assert 6 not in sizes  # 2 * 3: query length 3 never runs at batch 2
    assert 12 not in sizes  # 4 * 3: query length 3 never runs at batch 4
    assert sizes == [1, 2, 3, 4]
    assert cc.max_cudagraph_capture_size == 4
    assert cc.post_init_calls == 1


def test_trim_cudagraph_sizes_leaves_high_concurrency_untouched(monkeypatch):
    FakeMode, _ = _stub_vllm_cudagraph(monkeypatch)
    prefill = [1, 2, 4, 8, 16, 24, 32, 48]
    sizes = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
    cfg = _cudagraph_cfg(
        FakeMode.FULL_AND_PIECEWISE,
        max_num_seqs=16,
        decode_query_len=3,
        q_lens=(1, 3),
        decode_reqs=(1, 2, 4, 8, 16),
        prefill_sizes=prefill,
        capture_sizes=sizes,
    )
    cc = cfg.compilation_config

    startup._trim_cudagraph_sizes(cfg)

    assert cc.prefill_cudagraph_capture_token_sizes == prefill
    assert cc.cudagraph_capture_sizes == sizes
    assert cc.max_cudagraph_capture_size == 48
    assert cc.post_init_calls == 0


@pytest.mark.parametrize(
    "explicit_attr,explicit_val",
    [
        ("cudagraph_capture_sizes", [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48]),
        ("prefill_cudagraph_capture_token_sizes", [1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48]),
        ("max_cudagraph_capture_size", 48),
    ],
)
def test_patch_cudagraph_sizes_respects_explicit_user_sizes(monkeypatch, explicit_attr, explicit_val):
    default_prefill = [1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48]
    default_sizes = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48]

    def orig_set_sizes(self):
        cc = self.compilation_config
        if cc.decode_cudagraph_capture_request_sizes is None:
            cc.decode_cudagraph_capture_request_sizes = [1, 2, 4, 8]
        if cc.prefill_cudagraph_capture_token_sizes is None:
            cc.prefill_cudagraph_capture_token_sizes = list(default_prefill)
            cc.max_prefill_cudagraph_capture_tokens = max(default_prefill)
        if cc.cudagraph_capture_sizes is None:
            cc.cudagraph_capture_sizes = list(default_sizes)
        if cc.max_cudagraph_capture_size is None:
            cc.max_cudagraph_capture_size = max(cc.cudagraph_capture_sizes)

    FakeMode, FakeVllmConfig = _stub_vllm_cudagraph(monkeypatch, orig_set_sizes)
    startup._patch_cudagraph_sizes()

    cfg = _cudagraph_cfg(
        FakeMode.FULL_AND_PIECEWISE,
        max_num_seqs=8,
        decode_query_len=3,
        q_lens=(1, 3),
        decode_reqs=None,
        prefill_sizes=None,
        capture_sizes=None,
    )
    cc = cfg.compilation_config
    setattr(cc, explicit_attr, copy.deepcopy(explicit_val))
    FakeVllmConfig._set_cudagraph_sizes(cfg)

    assert cc.prefill_cudagraph_capture_token_sizes == default_prefill
    assert cc.cudagraph_capture_sizes == default_sizes
    assert cc.max_cudagraph_capture_size == 48
    assert cc.post_init_calls == 0

    # Without explicit attrs, the same wrapper trims sizes.
    auto_cfg = _cudagraph_cfg(
        FakeMode.FULL_AND_PIECEWISE,
        max_num_seqs=8,
        decode_query_len=3,
        q_lens=(1, 3),
        decode_reqs=None,
        prefill_sizes=None,
        capture_sizes=None,
    )
    FakeVllmConfig._set_cudagraph_sizes(auto_cfg)
    assert auto_cfg.compilation_config.cudagraph_capture_sizes == [1, 2, 3, 4, 6, 8, 12, 24]
    assert auto_cfg.compilation_config.post_init_calls == 1


def test_patch_cudagraph_sizes_disabled_by_env(monkeypatch):
    monkeypatch.setenv("STRIX_TRIM_CUDAGRAPHS", "0")
    _, FakeVllmConfig = _stub_vllm_cudagraph(monkeypatch)
    orig = FakeVllmConfig._set_cudagraph_sizes

    startup._patch_cudagraph_sizes()

    assert FakeVllmConfig._set_cudagraph_sizes is orig
    assert not getattr(FakeVllmConfig._set_cudagraph_sizes, "strix_wrapped", False)


# -- dense_w8 geometry self-check cache ----------------------------------------


class _CPUAsCUDA(torch.nn.Parameter):
    is_cuda = True


def _stub_vllm_for_dense_w8(monkeypatch, cu_box):
    class UnquantizedLinearMethod:
        def process_weights_after_loading(self, layer):
            pass

        def apply(self, layer, x, bias=None):
            return x @ layer.weight.t()

    class UnquantizedEmbeddingMethod(UnquantizedLinearMethod):
        pass

    class ParallelLMHead(torch.nn.Module):
        pass

    class LogitsProcessor:
        head_dtype = None

        def _apply_head(self, lm_head, hidden_states, embedding_bias):
            return None

    class Logger:
        def warning_once(self, *a):
            pass

        warning = info = info_once = warning_once

    if "vllm" not in sys.modules:
        vllm_pkg = types.ModuleType("vllm")
        vllm_pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)
    mods = {
        "vllm.config": {"get_current_vllm_config_or_none": lambda: None},
        "vllm.logger": {"init_logger": lambda name: Logger()},
        "vllm.model_executor.layers.linear": {"UnquantizedLinearMethod": UnquantizedLinearMethod},
        "vllm.model_executor.layers.vocab_parallel_embedding": {
            "ParallelLMHead": ParallelLMHead,
            "UnquantizedEmbeddingMethod": UnquantizedEmbeddingMethod,
        },
        "vllm.utils.platform_utils": {"num_compute_units": lambda: cu_box[0]},
        "vllm.model_executor.layers.logits_processor": {"LogitsProcessor": LogitsProcessor},
    }
    for name, attrs in mods.items():
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
    return UnquantizedLinearMethod


@pytest.mark.parametrize("check_all", [False, True])
def test_dense_w8_geometry_check_cache(monkeypatch, check_all):
    from strix_vllm import dense_w8

    monkeypatch.setenv("STRIX_ENABLE", "dense_w8")
    if check_all:
        monkeypatch.setenv("STRIX_DENSE_W8_CHECK", "all")
    monkeypatch.setattr(dense_w8, "_BY_WEIGHT", {})
    monkeypatch.setattr(dense_w8, "_STREAM", {"on": False, "min": None})

    cu_box = [40]
    lin_cls = _stub_vllm_for_dense_w8(monkeypatch, cu_box)

    convert_calls = []
    quantize_calls = []

    def fake_convert(w, cu):
        convert_calls.append((tuple(w.shape), w.dtype, cu))
        w_q = torch.empty(w.shape, dtype=torch.uint8)
        w_s = torch.empty(w.shape[0], max(1, w.shape[1] // 128), dtype=w.dtype)
        return w_q, w_s, 128, 0

    def fake_quantize(w):
        quantize_calls.append((tuple(w.shape), w.dtype))
        w_q = torch.empty(w.shape, dtype=torch.uint8)
        w_s = torch.empty(w.shape[0], max(1, w.shape[1] // 128), dtype=w.dtype)
        return w_q, w_s, 128

    monkeypatch.setattr(torch.ops.strix, "dense_w8_convert", fake_convert, raising=False)
    monkeypatch.setattr(torch.ops.strix, "dense_w8_quantize", fake_quantize, raising=False)

    dense_w8.register()
    method = lin_cls()

    def make_layer(n, k):
        layer = torch.nn.Module()
        layer.weight = _CPUAsCUDA(torch.zeros(n, k, dtype=torch.bfloat16), requires_grad=False)
        layer.prefix = "model.layers.0.mlp"
        return layer

    layers = []
    for n, k, cu in [
        (64, 128, 40),
        (64, 128, 40),
        (64, 128, 40),
        (128, 256, 40),
        (128, 256, 40),
        (64, 128, 32),
    ]:
        cu_box[0] = cu
        layer = make_layer(n, k)
        method.process_weights_after_loading(layer)
        layers.append(layer)

    assert all(getattr(layer, "_strix_w8", None) is not None for layer in layers)
    if check_all:
        assert convert_calls == [
            ((64, 128), torch.bfloat16, 40),
            ((64, 128), torch.bfloat16, 40),
            ((64, 128), torch.bfloat16, 40),
            ((128, 256), torch.bfloat16, 40),
            ((128, 256), torch.bfloat16, 40),
            ((64, 128), torch.bfloat16, 32),
        ]
        assert quantize_calls == []
    else:
        assert convert_calls == [
            ((64, 128), torch.bfloat16, 40),
            ((128, 256), torch.bfloat16, 40),
            ((64, 128), torch.bfloat16, 32),
        ]
        assert quantize_calls == [
            ((64, 128), torch.bfloat16),
            ((64, 128), torch.bfloat16),
            ((128, 256), torch.bfloat16),
        ]


# -- renderer warmup memory release (strix-vllm 088f85a730 moved into the plugin)


def _stub_vllm_renderers(monkeypatch):
    class BaseRenderer:
        def __init__(self, mm_processor=object(), done=False):
            self.mm_processor = mm_processor
            self._mm_warmup_done = done
            self.warmup_calls = 0

        def warmup_mm(self):
            self.warmup_calls += 1
            if self._mm_warmup_done:
                return
            if getattr(self, "boom", False):
                raise RuntimeError("warmup failed")
            try:
                pass  # the warmup body (a no-op stand-in)
            finally:
                self._mm_warmup_done = True

    base_mod = types.ModuleType("vllm.renderers.base")
    base_mod.BaseRenderer = BaseRenderer
    rend_pkg = types.ModuleType("vllm.renderers")
    rend_pkg.__path__ = []
    rend_pkg.base = base_mod
    if "vllm" not in sys.modules:
        vllm_pkg = types.ModuleType("vllm")
        vllm_pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)
    monkeypatch.setitem(sys.modules, "vllm.renderers", rend_pkg)
    monkeypatch.setitem(sys.modules, "vllm.renderers.base", base_mod)
    return BaseRenderer


def _record_release(monkeypatch):
    """Record _release_warmup_memory's gc.collect() and malloc_trim(0) calls."""
    gc_calls = []
    trim_calls = []
    monkeypatch.setattr(gc, "collect", lambda: gc_calls.append(1))
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda name: SimpleNamespace(malloc_trim=lambda size: trim_calls.append((name, size))),
    )
    return gc_calls, trim_calls


def test_patch_renderer_warmup_gc_trims_after_the_warmup(monkeypatch):
    BaseRenderer = _stub_vllm_renderers(monkeypatch)
    gc_calls, trim_calls = _record_release(monkeypatch)

    startup._patch_renderer_warmup_gc()
    r = BaseRenderer()
    r.warmup_mm()

    assert r.warmup_calls == 1  # the original ran
    assert gc_calls == [1]
    assert trim_calls == [("libc.so.6", 0)]
    assert getattr(BaseRenderer.warmup_mm, "strix_wrapped", False)


def test_patch_renderer_warmup_gc_is_idempotent(monkeypatch):
    BaseRenderer = _stub_vllm_renderers(monkeypatch)
    gc_calls, trim_calls = _record_release(monkeypatch)

    startup._patch_renderer_warmup_gc()
    startup._patch_renderer_warmup_gc()  # the second call must not re-wrap
    r = BaseRenderer()
    r.warmup_mm()

    assert r.warmup_calls == 1
    assert gc_calls == [1]
    assert trim_calls == [("libc.so.6", 0)]


def test_patch_renderer_warmup_gc_skips_done_and_text_only(monkeypatch):
    BaseRenderer = _stub_vllm_renderers(monkeypatch)
    gc_calls, trim_calls = _record_release(monkeypatch)

    startup._patch_renderer_warmup_gc()
    done = BaseRenderer(done=True)
    done.warmup_mm()  # the original early-returns; nothing to trim
    text = BaseRenderer(mm_processor=None)
    text.warmup_mm()  # text-only: no tokenizer-pool copies
    assert done.warmup_calls == 1 and text.warmup_calls == 1
    assert not gc_calls and not trim_calls


def test_patch_renderer_warmup_gc_propagates_warmup_errors(monkeypatch):
    BaseRenderer = _stub_vllm_renderers(monkeypatch)
    gc_calls, trim_calls = _record_release(monkeypatch)

    startup._patch_renderer_warmup_gc()
    r = BaseRenderer()
    r.boom = True
    with pytest.raises(RuntimeError):
        r.warmup_mm()
    assert not gc_calls and not trim_calls  # a failed warmup trims nothing


def test_patch_renderer_warmup_gc_no_ops_when_the_module_moves_upstream(monkeypatch):
    """A future vLLM rename of the renderers module must not break startup:
    the failed import leaves register() unharmed."""
    _stub_vllm_renderers(monkeypatch)  # ensures the vllm package exists
    monkeypatch.setitem(sys.modules, "vllm.renderers", None)
    monkeypatch.setitem(sys.modules, "vllm.renderers.base", None)
    startup._patch_renderer_warmup_gc()  # no-op, no exception


def test_patch_renderer_warmup_gc_no_ops_when_warmup_mm_is_renamed(monkeypatch):
    BaseRenderer = _stub_vllm_renderers(monkeypatch)
    del BaseRenderer.warmup_mm  # upstream renamed the method
    startup._patch_renderer_warmup_gc()  # no-op, no exception


@pytest.mark.parametrize("raise_on", ["cdll", "symbol"])
def test_release_warmup_memory_suppresses_trim_errors(monkeypatch, raise_on):
    gc_calls = []
    monkeypatch.setattr(gc, "collect", lambda: gc_calls.append(1))
    if raise_on == "cdll":
        def no_libc(_name):
            raise OSError("no libc.so.6")

        monkeypatch.setattr(ctypes, "CDLL", no_libc)
    else:
        class _NoSymbol:
            def __getattr__(self, _name):
                raise AttributeError("malloc_trim")

        monkeypatch.setattr(ctypes, "CDLL", lambda _name: _NoSymbol())

    startup._release_warmup_memory()
    assert gc_calls == [1]  # the collect ran; the trim error was suppressed
