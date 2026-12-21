# SPDX-License-Identifier: GPL-3.0-only
"""Shorter engine startup: reuse the profiled KV cache size, and skip the
multimodal encoder's profiling pass when the KV cache size is fixed.

The startup plan (VLLM_ENABLE_STARTUP_PLAN, upstream vLLM) records the
profiled KV cache size under $VLLM_CACHE_ROOT/startup_plan, and a later start
with the same fingerprint applies it instead of profiling memory (it falls
back to profiling when the device has less free memory than at the
recording). Upstream's fingerprint is the compile hash of the config plus
device and versions, which leaves out what changes memory but not the graph:
GPU_UTIL, the multimodal limits, the encoder budget, environment switches,
the plugin and the NPU. `fingerprint_extra` adds those, so a plan recorded
under other settings, another image or another plugin build is never applied.
The plan records the KV cache size the profiled start used, so later starts
get the same size, and the profile pass's cached memory is freed before a
fixed-size KV cache is allocated, as the profiled path does. The plugin turns the plan on unless the environment sets
VLLM_ENABLE_STARTUP_PLAN (strix_vllm/__init__.py).

vLLM's profile run starts with the multimodal encoder on its largest dummy
input (Qwen3.6/3.8: one 16,384-token image, 65,536 vision patches) to measure
its peak memory, which only feeds the KV cache size. With the KV cache size
fixed (`--kv-cache-memory`, or an applied plan, whose size was profiled
with that pass), the measurement is not used, yet on gfx1151 the pass takes
37 s on Qwen3.8-27B. The profile run then skips it (`skip_mm_profiling` for
its duration); a run that sizes its KV cache by profiling keeps it. The
encoder cache budget comes from the config, not from this pass.

Building HF processors with new kwargs during the multimodal warmup
(`BaseRenderer.warmup_mm`) deep-copies the renderer's tokenizer pool: each
copy is a cached tokenizer with its whole vocabulary inside a reference cycle
(about 30 per gemma-4 warmup). When the cyclic GC frees them late, glibc
keeps the pages in the warmup thread's malloc arena: 1.5-2.5 GB more
anonymous memory in the API server of multimodal checkpoints (gemma-4-26B-A4B
FP8: 3.74 GB -> 1.23 GB [anon]). The plugin wraps `warmup_mm` to
`gc.collect()` and `malloc_trim(0)` after the warmup (strix-vllm commit
088f85a730, moved into the plugin so the fork can drop it at the next
rebase).
"""

import hashlib
import inspect
import json
import os
import re
from pathlib import Path

import torch
from vllm.logger import init_logger

logger = init_logger(f"vllm.{__name__}")

# Env vars that differ between starts of the same recipe without changing
# memory (ports, addresses, paths, the switch itself).
_ENV_SKIP = re.compile(r"PORT|_IP$|HOST|ADDR|RPC|PATH|ROOT|DIR|ENABLE_STARTUP_PLAN")


def fingerprint_extra(vllm_config) -> str:
    """What the KV cache size depends on beyond upstream's fingerprint."""
    from strix_vllm import CACHE_FACTOR, npu

    cc = vllm_config.cache_config
    sc = vllm_config.scheduler_config
    mc = vllm_config.model_config
    mm = getattr(mc, "multimodal_config", None)
    spec = vllm_config.speculative_config
    refs = {p.name: p.read_text().strip() for p in Path("/opt/strix").glob("*.ref")}
    factors = {
        "gpu_memory_utilization": cc.gpu_memory_utilization,
        "cache_dtype": str(cc.cache_dtype),
        "mamba_cache_dtype": str(getattr(cc, "mamba_cache_dtype", "")),
        "enable_prefix_caching": cc.enable_prefix_caching,
        "num_gpu_blocks_override": cc.num_gpu_blocks_override,
        "max_model_len": mc.max_model_len,
        "max_num_seqs": sc.max_num_seqs,
        "max_num_batched_tokens": sc.max_num_batched_tokens,
        "max_num_encoder_input_tokens": getattr(sc, "max_num_encoder_input_tokens", None),
        "encoder_cache_size": getattr(sc, "encoder_cache_size", None),
        "mm": None if mm is None else {
            "limit_per_prompt": repr(getattr(mm, "limit_per_prompt", None)),
            "mm_processor_kwargs": repr(getattr(mm, "mm_processor_kwargs", None)),
            "language_model_only": getattr(mm, "language_model_only", None),
            "mm_encoder_attn_backend": repr(getattr(mm, "mm_encoder_attn_backend", None)),
        },
        "spec": None if spec is None else {
            "method": spec.method,
            "model": spec.model,
            "num_speculative_tokens": spec.num_speculative_tokens,
            "quantization": repr(getattr(spec, "quantization", None)),
        },
        "env": {k: v for k, v in sorted(os.environ.items())
                if k.startswith(("VLLM_", "STRIX_")) and v and not _ENV_SKIP.search(k)},
        # Plugin sources, _C.so build id and every STRIX_* switch.
        "libstrix": os.environ.get(CACHE_FACTOR) or _plugin_key(vllm_config),
        "image": refs,
        "npu": npu.unavailable() or "usable",
    }
    return hashlib.sha256(json.dumps(factors, sort_keys=True, default=str).encode()).hexdigest()


def _cache_key(vllm_config=None) -> str:
    """The plugin's compile-cache key: `_cache_key_for_config` for
    `vllm_config`'s families when the caller has the config, else whatever
    vllm.envs evaluated (it evaluates CACHE_FACTOR once, after the config
    exists)."""
    if vllm_config is not None:
        try:
            from strix_vllm import _cache_key_for_config
        except (ImportError, AttributeError):
            pass
        else:
            return _cache_key_for_config(vllm_config)
    from vllm import envs

    from strix_vllm import CACHE_FACTOR

    try:
        return str(getattr(envs, CACHE_FACTOR))
    except AttributeError:
        return ""


def _plugin_key(vllm_config) -> str:
    """`_cache_key(vllm_config)`; a replacement that takes no argument (the
    key's historical signature) still answers."""
    try:
        takes_config = bool(inspect.signature(_cache_key).parameters)
    except (TypeError, ValueError):
        takes_config = True
    return _cache_key(vllm_config) if takes_config else _cache_key()


_CONVERT = (torch.float16, torch.bfloat16, torch.float32)
# Larger tensors are few (their per-call cost does not matter) and would hold
# a GPU staging copy of their size in the allocator cache.
_STAGE_MAX = 16 << 20


def _patch_copy_weight() -> None:
    """Copy a checkpoint tensor to the GPU in its own dtype and convert it
    there (float16/bfloat16/float32 only; round to nearest even either way).
    PyTorch converts a CPU-to-GPU copy with a dtype change on the CPU, and
    in the engine process, with a draft model configured, that conversion
    took 1.6-3 ms per small tensor: 19-35 s of gemma-4-26B-A4B AWQ's load
    for its 12,185 float16 scales (5 s for the whole load without a draft).
    Tensors up to 16 MiB only."""
    import sys

    from vllm.model_executor import utils

    orig = utils.copy_weight_
    if getattr(orig, "strix_wrapped", False):
        return

    def copy_weight_(dst, src, *args, **kwargs):
        if (
            not args
            and not kwargs
            and src.device.type == "cpu"
            and dst.device.type != "cpu"
            and src.dtype != dst.dtype
            and src.dtype in _CONVERT
            and dst.dtype in _CONVERT
            and src.nbytes <= _STAGE_MAX
        ):
            staged = torch.empty(src.shape, dtype=src.dtype, device=dst.device)
            orig(staged, src)
            return dst.copy_(staged)
        return orig(dst, src, *args, **kwargs)

    copy_weight_.strix_wrapped = True
    utils.copy_weight_ = copy_weight_
    # Modules that imported it by name before the plugin loaded.
    for name, mod in list(sys.modules.items()):
        if mod is not None and name.startswith("vllm") and mod.__dict__.get("copy_weight_") is orig:
            mod.copy_weight_ = copy_weight_


def _trim_cudagraph_sizes(vllm_config) -> None:
    """Trim default prefill/shared CUDA graph sizes for low-concurrency runs.

    vLLM sizes the default prefill grid up to 2 * max_num_seqs * decode_query_len
    (e.g. 12 prefill graphs up to 48 tokens for max_num_seqs=8, MTP=2). For
    max_num_seqs <= 8 without user-specified capture sizes, capping prefill
    graphs at max_num_seqs * decode_query_len over [1, 2, 4] and
    {n * decode_query_len for n in (1, 2, 4, max_num_seqs)} cuts capture count
    while keeping every decode request size intact.
    """
    from vllm.config.compilation import CUDAGraphMode

    cc = vllm_config.compilation_config
    mc = vllm_config.model_config
    sc = vllm_config.scheduler_config
    if (
        mc is None
        or sc is None
        or mc.enforce_eager
        or cc.cudagraph_mode == CUDAGraphMode.NONE
        or sc.max_num_seqs > 8
    ):
        return

    max_num_seqs = sc.max_num_seqs
    decode_query_len = getattr(vllm_config, "uniform_decode_query_len", 1) or 1
    max_num_tokens = sc.max_num_batched_tokens
    cap = min(max_num_seqs * decode_query_len, max_num_tokens)
    if cap < 1:
        return

    trimmed_prefill = sorted(
        {
            s
            for s in ([1, 2, 4] + [n * decode_query_len for n in (1, 2, 4, max_num_seqs) if n <= max_num_seqs])
            if 1 <= s <= cap
        }
    )
    old_prefill = list(getattr(cc, "prefill_cudagraph_capture_token_sizes", None) or [])
    old_sizes = list(cc.cudagraph_capture_sizes or [])
    if not old_sizes:
        return

    # Preserve all decode token sizes (target + draft) that vLLM computed.
    decode_tokens: set[int] = set()
    decode_reqs = list(getattr(cc, "decode_cudagraph_capture_request_sizes", None) or [])
    decode_max_tokens = min(
        max_num_tokens,
        getattr(cc, "max_decode_cudagraph_capture_tokens", None) or max_num_tokens,
    )
    try:
        q_lens = vllm_config.get_decode_cudagraph_query_lens(decode_query_len)
    except Exception:
        q_lens = {decode_query_len: max_num_seqs}
    for n in decode_reqs:
        for q, max_n in q_lens.items():
            # Dynamic speculative decoding only drafts q tokens for batches
            # up to max_n, so n * q above that never reaches a decode batch.
            if n <= max_n and n * q <= decode_max_tokens:
                decode_tokens.add(n * q)
    if hasattr(vllm_config, "get_draft_decode_cudagraph_request_sizes"):
        for n in vllm_config.get_draft_decode_cudagraph_request_sizes():
            if n <= max_num_seqs and n <= decode_max_tokens:
                decode_tokens.add(n)
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is not None and getattr(spec, "enable_adaptive_verification", False):
        if hasattr(vllm_config, "get_varlen_decode_cudagraph_token_sizes"):
            for n in vllm_config.get_varlen_decode_cudagraph_token_sizes(decode_query_len):
                decode_tokens.add(n)

    if cc.cudagraph_mode.mixed_mode() == CUDAGraphMode.NONE:
        new_sizes = sorted(s for s in old_sizes if s <= cap)
        new_prefill = old_prefill
    else:
        new_prefill = (
            trimmed_prefill
            if (not old_prefill or len(trimmed_prefill) < len(old_prefill))
            else old_prefill
        )
        new_sizes = sorted(decode_tokens | set(new_prefill))
        if not new_sizes:
            new_sizes = trimmed_prefill

    if len(new_sizes) < len(old_sizes) or len(new_prefill) < len(old_prefill):
        if cc.prefill_cudagraph_capture_token_sizes is not None:
            cc.prefill_cudagraph_capture_token_sizes = new_prefill
            cc.max_prefill_cudagraph_capture_tokens = max(new_prefill, default=0)
        cc.cudagraph_capture_sizes = new_sizes
        cc.max_cudagraph_capture_size = max(new_sizes, default=0)
        cc.post_init_cudagraph_sizes()
        logger.info_once(
            "libstrix: trimmed cudagraph_capture_sizes from %d to %d sizes (prefill %d -> %d, max=%d)",
            len(old_sizes),
            len(new_sizes),
            len(old_prefill),
            len(new_prefill),
            cc.max_cudagraph_capture_size,
        )


def _patch_cudagraph_sizes() -> None:
    if os.environ.get("STRIX_TRIM_CUDAGRAPHS", "1") == "0":
        return
    from vllm.config.vllm import VllmConfig

    orig = getattr(VllmConfig, "_set_cudagraph_sizes", None)
    if orig is None or getattr(orig, "strix_wrapped", False):
        return

    _EXPLICIT_ATTRS = (
        "cudagraph_capture_sizes",
        "max_cudagraph_capture_size",
        "prefill_cudagraph_capture_token_sizes",
        "max_prefill_cudagraph_capture_tokens",
        "decode_cudagraph_capture_request_sizes",
        "max_decode_cudagraph_capture_requests",
    )

    def _set_cudagraph_sizes(self):
        cc = self.compilation_config
        explicit = any(getattr(cc, a, None) is not None for a in _EXPLICIT_ATTRS)
        orig(self)
        if not explicit:
            _trim_cudagraph_sizes(self)

    _set_cudagraph_sizes.strix_wrapped = True
    VllmConfig._set_cudagraph_sizes = _set_cudagraph_sizes


def _release_warmup_memory() -> None:
    """Free the multimodal warmup's garbage and return it to the OS.

    Building HF processors with new kwargs deep-copies them, the renderer's
    tokenizer pool included: each copy is a cached tokenizer with its whole
    vocabulary inside a reference cycle (about 30 per gemma-4 warmup, ~0.8 GB).
    Whether the cyclic GC frees them during the warmup depends on its timing,
    and once freed late, glibc keeps the pages in the warmup thread's malloc
    arena: 1.5-2.5 GB of API server memory on the multimodal checkpoints.
    Collect on this thread, then trim every arena.
    """
    import contextlib
    import ctypes
    import gc

    gc.collect()
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _patch_renderer_warmup_gc() -> None:
    """Wrap BaseRenderer.warmup_mm to release the warmup's memory (strix-vllm
    commit 088f85a730, moved into the plugin so the fork can drop it). No
    renderer subclass overrides warmup_mm and every call site looks the method
    up at call time, so the class-level wrap covers every renderer (gemma-4's
    HfRenderer included); the API-server process runs register() before any
    renderer exists.
    """
    try:
        from vllm.renderers.base import BaseRenderer
    except ImportError:
        return

    orig = getattr(BaseRenderer, "warmup_mm", None)
    if orig is None or getattr(orig, "strix_wrapped", False):
        return

    def warmup_mm(self, *args, **kwargs):
        done = getattr(self, "_mm_warmup_done", False)
        result = orig(self, *args, **kwargs)
        # Trim only when the warmup actually ran here (the already-done early
        # return allocates nothing) and the model has a multimodal processor
        # (text-only runs allocate no tokenizer-pool copies).
        if not done and getattr(self, "mm_processor", None):
            _release_warmup_memory()
        return result

    warmup_mm.strix_wrapped = True
    BaseRenderer.warmup_mm = warmup_mm


def register() -> None:
    from vllm.v1.worker import gpu_worker, startup_plan
    from vllm.v1.worker.gpu import model_runner

    _patch_copy_weight()
    _patch_cudagraph_sizes()
    _patch_renderer_warmup_gc()

    fingerprint = startup_plan.compute_plan_fingerprint
    if not getattr(fingerprint, "strix_wrapped", False):

        import weakref

        # Keyed by id(vllm_config) with a weakref identity check + finalizer:
        # VllmConfig is an unhashable dataclass (WeakKeyDictionary fails), and
        # the finalizer evicts the entry on GC so reused addresses never serve
        # a stale KV plan.
        seen: dict[int, tuple[weakref.ref, str]] = {}

        def compute_plan_fingerprint(vllm_config, *args, **kwargs):
            key = id(vllm_config)
            entry = seen.get(key)
            if entry is not None and entry[0]() is vllm_config:
                return entry[1]
            base = fingerprint(vllm_config, *args, **kwargs)
            extra = fingerprint_extra(vllm_config)
            fp = hashlib.sha256(f"{base}:{extra}".encode()).hexdigest()
            try:
                ref = weakref.ref(vllm_config)
                seen[key] = (ref, fp)

                def _evict(k=key, r=ref):
                    cur = seen.get(k)
                    if cur is not None and cur[0] is r:
                        seen.pop(k, None)

                weakref.finalize(vllm_config, _evict)
            except TypeError:
                pass
            return fp

        compute_plan_fingerprint.strix_wrapped = True
        startup_plan.compute_plan_fingerprint = compute_plan_fingerprint

    # Record the KV cache size this start used. Upstream records its
    # `--kv-cache-memory` suggestion instead, which counts CUDA graph memory
    # twice (the estimate inside the peak activation, then the captured pool)
    # and takes 150 MiB more: 0.57-0.72 GiB less KV cache on every later start.
    save = gpu_worker.maybe_save_startup_plan
    if not getattr(save, "strix_wrapped", False):

        def maybe_save_startup_plan(worker, kv_cache_memory_bytes):
            used = getattr(worker, "available_kv_cache_memory_bytes", None)
            return save(worker, int(used) if used else kv_cache_memory_bytes)

        maybe_save_startup_plan.strix_wrapped = True
        gpu_worker.maybe_save_startup_plan = maybe_save_startup_plan

    cls = model_runner.GPUModelRunner
    profile_run = cls.profile_run
    if getattr(profile_run, "strix_wrapped", False):
        return

    def wrapped(self, *args, **kwargs):
        fixed_kv = getattr(self.cache_config, "kv_cache_memory_bytes", None)
        if not fixed_kv:
            return profile_run(self, *args, **kwargs)
        mm_config = getattr(self.model_config, "multimodal_config", None)
        skip = mm_config is not None and not mm_config.skip_mm_profiling
        if skip:
            logger.info(
                "libstrix: KV cache size fixed (%.2f GiB), skipping the "
                "multimodal encoder profiling pass",
                fixed_kv / (1 << 30),
            )
            mm_config.skip_mm_profiling = True
        try:
            return profile_run(self, *args, **kwargs)
        finally:
            if skip:
                mm_config.skip_mm_profiling = False
            # The profiled path frees the pass's activations before it sizes
            # the KV cache (memory_profiling empties the allocator cache); the
            # fixed-size path does not, so the KV cache went on top of them:
            # 3.1 GiB more on raon-1-mini-dflash2, which tripped the memory
            # guard at GPU_UTIL=0.85.
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    wrapped.strix_wrapped = True
    cls.profile_run = wrapped
