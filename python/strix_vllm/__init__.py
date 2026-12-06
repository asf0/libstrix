# SPDX-License-Identifier: GPL-3.0-only
"""vLLM general plugin: swaps in libstrix kernels on gfx1151.

Loaded through the `vllm.general_plugins` entry point in every vLLM process,
possibly more than once. Set STRIX_DISABLE=all (or a comma list of op names,
e.g. rms_norm_gated) to keep vLLM's own kernels.
"""

import hashlib
import os
from pathlib import Path

_registered = False
# vLLM env factor that ties compile caches to the plugin (see _cache_factor).
CACHE_FACTOR = "STRIX_VLLM_CACHE_KEY"


def _env_names(var: str) -> set[str]:
    return {s.strip() for s in os.environ.get(var, "").split(",") if s.strip()}


def disabled(op: str) -> bool:
    names = _env_names("STRIX_DISABLE")
    return "all" in names or op in names


# Swaps that were measured (speed and accuracy) on one model family only.
# They change numerics or memory, so elsewhere they stay off unless
# STRIX_ENABLE names them: tuning them for one model cannot change another.
ARCH_GATED = {
    # int8 decode copies of bf16 linears: +50 % of the dense weight memory.
    # Flint: decode 43.4 -> 61.8 tok/s at 2k (+1.7 GiB); GSM8K 228 / 227
    # of 250 off / on, McNemar p = 1.0.
    "dense_w8": (
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
        # Qwen4-35B-A3B (the Qwen4Exp model; FP8 experts, bf16 dense):
        # decode 33.7 -> 48.2 tok/s at 1 request and 86.3 -> 107.2 at 4, 2k
        # context (hot-A/B, one engine); prefill unchanged. The bf16
        # checkpoint (+1.3 GiB): 27.8 -> 36.9 tok/s at 1 request and 66.7 ->
        # 79.0 at 4, 2k context.
        "Qwen4MoeForConditionalGeneration",
        "FlintForCausalLM",
        # Inkling 2 Mini (ROCm Inkling2 port, NVFP4/MXFP8 experts): decode
        # 25.3 -> 30.0 tok/s (+1.1 GiB); GSM8K 87 / 88 of 100 off / on,
        # McNemar p = 1.0.
        "Inkling2LoopForConditionalGeneration",
        "Inkling2ForConditionalGeneration",
        # Raon-1-mini: decode 32.2 -> 23.4 ms/step at 2k, 39.6 -> 30.7 ms at
        # 32k; GSM8K 239 / 238 of 250 stock / on, McNemar p = 1.0.
        "Raon1MiniForCausalLM",
    ),
    # dense_w8 copies also for 9-64 rows (speculative verify) on
    # strix::w8a16_stream_gemm instead of the bf16 GEMM; needs dense_w8.
    "dense_w8_verify": ("Raon1MiniForCausalLM",),
    # Compressed-tensors W8A8 int8 linears at decode and verify sizes on the
    # W8A16 skinny / stream kernels (bf16 activations, the stored int8
    # weights, rows re-laid off the 1 KiB stride; strix_vllm/int8.py).
    # Qwen4-35B-A3B W8A8 (hot-A/B, one engine, 3 rounds, no draft): decode
    # 29.6 -> 50.2 tok/s at 1 request and 81.9 -> 110.4 at 4, 2k context;
    # prefill unchanged.
    "w8a8_decode": (
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
        "Qwen4MoeForConditionalGeneration",
    ),
    # int8 activations in the int4 MoE GEMM.
    "moe_w4a8": ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"),
    # int4 experts at <= STRIX_MOE_W4_DECODE_MAX_TOKENS (16) tokens on
    # moe_decode (exact (q - 8) weights, fp32 dot2 sums): another summation
    # order than moe_gemm_w4a16's, so measured models only (strix_vllm/moe.py).
    "moe_w4a16_decode": ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"),
}


# Models whose activations leave the fp16 range. The raw FP8 kernels
# (fp8_wmma_gemm_raw, moe_gemm_fp8_raw) take fp16 activations, so these keep the
# bf16-activation FP8 kernels: on gemma-4-26B-A4B FP8 the raw expert kernel
# moved KLD against the same weights in bf16 from 0.000 to 0.23 (2k prefill).
FP16_ACT_UNSAFE = (
    "Gemma4ForConditionalGeneration",
    "Gemma4ForCausalLM",
    "Gemma4UnifiedForConditionalGeneration",
)

# Models whose expert input fits fp16 but whose fused silu(gate) * up does not:
# the w13 GEMM stays on the raw fp16-activation kernel and writes that
# intermediate as bf16, and only w2 takes the bf16-activation kernel. Flint:
# expert input |x| <= 3,104, intermediate up to 90,112 (one layer call in
# 3,008), which as fp16 gave NaN logits (one repeated token per prompt).
FP16_INTER_UNSAFE = ("FlintForCausalLM",)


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
    on = any(a in ARCH_GATED[op] for a in archs)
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


def _cache_factor(active: bool) -> str:
    """Whether the plugin is active, every STRIX_* env var and a digest of the
    plugin's Python source.

    Some swaps (OOT norm, W8A16 apply, GEMM wrapper) live in code that
    torch.compile traces, and vLLM keys its compile caches on its own env vars
    and config only, so without this a graph traced with the plugin off (or an
    older plugin) is replayed with it on. Activity counts on its own: a host
    whose first GPU is not the gfx1151 traces with the plugin inactive.
    Every STRIX_* switch counts, not only STRIX_DISABLE / STRIX_ENABLE: one
    that changes the shapes of tensors the traced graph takes would make a
    cached graph replayed with the other setting fail its size guards. An
    unrelated one only costs a compile.
    """
    h = hashlib.sha256(b"active" if active else b"inactive")
    # Empty counts as unset (compose passes every switch, mostly empty).
    for key in sorted(k for k, v in os.environ.items() if k.startswith("STRIX_") and v):
        h.update(f"{key}={os.environ[key]};".encode())
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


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
    global _registered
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

    from vllm import envs
    from vllm.logger import init_logger
    from vllm.platforms import current_platform

    gfx1151 = False
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx1151

        gfx1151 = on_gfx1151()
    key = _cache_factor(gfx1151)
    envs.environment_variables.setdefault(CACHE_FACTOR, lambda: key)

    logger = init_logger(f"vllm.{__name__}")
    # What a model needs to load or run at all (a checkpoint format, the
    # RecoverSSM kernels): registered whatever STRIX_DISABLE says, so stock
    # runs it too.
    from strix_vllm import quantization

    quantization.register()
    _register_gdn_recoverssm()
    if not current_platform.is_rocm():
        return
    if not gfx1151:
        logger.info("libstrix: not gfx1151, plugin inactive")
        return
    if disabled("all"):
        logger.info("libstrix: disabled by STRIX_DISABLE=all")
        return

    # Loads torch.ops.strix in this process: several swaps call the ops
    # directly, and models without GDN layers import nothing else from strix.
    import strix  # noqa: F401

    from strix_vllm import (
        attn,
        dense_w8,
        draft_head,
        fp8,
        gdn,
        gemm,
        inkling2,
        int8,
        linear,
        lm_head_w8,
        moe,
        mxfp4,
        norm,
        qwen4_exp,
        raon1_decode,
        raon1_mini,
        raon1_prefill,
        short_conv,
    )

    int8.register()
    linear.register()
    mxfp4.register()
    fp8.register()
    gemm.register()
    norm.register()
    moe.register()
    gdn.register()
    short_conv.register()
    attn.register()
    qwen4_exp.register()
    dense_w8.register()
    # After dense_w8: its hooks on the unquantized methods run inside these.
    lm_head_w8.register()
    draft_head.register()
    inkling2.register()
    raon1_mini.register()
    raon1_prefill.register()
    raon1_decode.register()
    # On where the XDNA2 NPU is usable (npu.unavailable()); STRIX_DISABLE=npu turns it off.
    from strix_vllm import gemma4_npu, npu, qwen3_5_npu, qwen4_exp_npu, raon1_npu

    # The device is there but not usable in this process (memlock, library,
    # permissions): say why once; the hooks stay off. No device: nothing logged.
    if not disabled("npu") and not npu.forced() and os.path.exists(npu.DEVICE):
        why = npu.unavailable()
        if why:
            logger.warning("libstrix: npu prefill off: %s", why)
    qwen4_exp_npu.register()
    qwen3_5_npu.register()
    gemma4_npu.register()
    # Raon-1-mini: opt-in only (STRIX_ENABLE=npu); after raon1_mini (it wraps
    # the fused-mHC forward and fills raon1_mini.shared_late).
    raon1_npu.register()
    logger.info("libstrix: plugin registered")
