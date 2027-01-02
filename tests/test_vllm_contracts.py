# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only vLLM contract tests for libstrix hooks.

Runs with NO GPU (including inside `docker build` / GitHub Actions before push)
to catch upstream vLLM module renames, removed classes/methods, and changed
method signatures before an image is published.

Uses two layers:
  1. AST inspection against the installed `vllm` package tree for every
     `vllm.*` module imported by `strix_vllm` (including ROCm-only AMD model
     modules whose top-level imports query `torch.cuda` and fail without a GPU).
  2. Live `inspect.signature(...).bind(...)` checks for CPU-importable core
     vLLM contracts (deepstack, draft_head QuantSpec, TritonAttention, ubatch,
     MuseGlimmer, VllmConfig/WorkerBase).
"""

from __future__ import annotations

import ast
import inspect
import pathlib
import re

import pytest

vllm = pytest.importorskip("vllm")
strix_vllm = pytest.importorskip("strix_vllm")

VLLM_ROOT = pathlib.Path(vllm.__file__).resolve().parent
STRIX_ROOT = pathlib.Path(strix_vllm.__file__).resolve().parent

_MOD_STR_RE = re.compile(r"^vllm\.(?!strix(?:_vllm)?(?:\.|$))[a-zA-Z_][a-zA-Z0-9_.]*$")

# Non-file C extensions / runtime-only synthetic modules or optional upstream
# fallbacks guarded by try/except ImportError in strix_vllm.
_IGNORED_MODULES = {
    "vllm",
    "vllm._C",
    "vllm._custom_ops",
    "vllm.triton_utils",
}


def _collect_strix_vllm_imports(root: pathlib.Path) -> dict[str, set[str]]:
    refs: dict[str, set[str]] = {}
    for py in sorted(root.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("vllm"):
                names = refs.setdefault(node.module, set())
                for alias in node.names:
                    names.add(alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("vllm"):
                        refs.setdefault(alias.name, set())
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if _MOD_STR_RE.match(node.value):
                    refs.setdefault(node.value, set())
    return refs


def _vllm_module_file(mod: str) -> pathlib.Path | None:
    rel = mod.removeprefix("vllm.").replace(".", "/")
    for cand in (VLLM_ROOT / f"{rel}.py", VLLM_ROOT / rel / "__init__.py"):
        if cand.is_file():
            return cand
    return None


def _ast_method_params(
    rel_path: str, class_name: str | None, func_name: str
) -> tuple[list[str], list[ast.expr], list[str], list[ast.expr | None], str | None, str | None]:
    path = VLLM_ROOT / rel_path
    assert path.is_file(), f"missing vLLM source file: {path}"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    body = tree.body
    if class_name is not None:
        cls = next((n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name), None)
        assert cls is not None, f"{rel_path}: missing class {class_name}"
        body = cls.body
    fn = next(
        (n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func_name),
        None,
    )
    assert fn is not None, f"{rel_path}: missing {class_name + '.' if class_name else ''}{func_name}"
    pos = [a.arg for a in fn.args.posonlyargs] + [a.arg for a in fn.args.args]
    kwonly = [a.arg for a in fn.args.kwonlyargs]
    return (
        pos,
        list(fn.args.defaults),
        kwonly,
        list(fn.args.kw_defaults),
        fn.args.vararg.arg if fn.args.vararg else None,
        fn.args.kwarg.arg if fn.args.kwarg else None,
    )


def _ast_method_sig(rel_path: str, class_name: str | None, func_name: str) -> tuple[list[str], str | None, str | None]:
    pos, _, _, _, vararg, kwarg = _ast_method_params(rel_path, class_name, func_name)
    return pos, vararg, kwarg


def _ast_has_class(rel_path: str, class_name: str) -> bool:
    path = VLLM_ROOT / rel_path
    if not path.is_file():
        return False
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return any(isinstance(n, ast.ClassDef) and n.name == class_name for n in tree.body)


def test_all_strix_vllm_referenced_modules_exist_in_vllm():
    refs = _collect_strix_vllm_imports(STRIX_ROOT)
    assert len(refs) >= 50, f"expected >= 50 vllm module refs, got {len(refs)}"
    missing: list[str] = []
    for mod in sorted(refs):
        if mod in _IGNORED_MODULES:
            continue
        if _vllm_module_file(mod) is not None:
            continue
        # Allow string constants referring to a symbol inside a valid parent module
        parent, _, _ = mod.rpartition(".")
        if parent and _vllm_module_file(parent) is not None:
            continue
        missing.append(mod)
    assert not missing, f"strix_vllm references missing vLLM modules: {missing}"


def test_qwen3_vl_deepstack_contracts():
    # Live signature check (catches the v0.3.5 _clear_deepstack_input_embeds break).
    from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration

    get_sig = inspect.signature(Qwen3VLForConditionalGeneration._get_deepstack_input_embeds)
    clear_sig = inspect.signature(Qwen3VLForConditionalGeneration._clear_deepstack_input_embeds)

    get_sig.bind(None, 4096)
    clear_sig.bind(None)
    with pytest.raises(TypeError):
        clear_sig.bind(None, 4096)


def test_draft_head_quantspec_contract():
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.quantization.online.lm_head import quantized_lm_head_copy

    quant = QuantizationConfigArgs(lm_head="fp8_per_channel").lm_head
    assert quant is not None
    sig = inspect.signature(quantized_lm_head_copy)
    sig.bind(object(), quant)


def test_triton_attention_contracts():
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionBackend,
        TritonAttentionImpl,
        TritonAttentionMetadataBuilder,
    )

    assert TritonAttentionBackend.get_impl_cls() is TritonAttentionImpl
    assert hasattr(TritonAttentionMetadataBuilder, "build")
    init_params = inspect.signature(TritonAttentionImpl.__init__).parameters
    assert "num_heads" in init_params
    assert "num_kv_heads" in init_params
    assert "kv_cache_dtype" in init_params


def test_ubatch_and_core_hook_contracts():
    from vllm.config.vllm import VllmConfig
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
        TritonExperts,
        TritonWNA16Experts,
    )
    from vllm.model_executor.layers.layernorm import RMSNormGated
    from vllm.model_executor.model_loader import utils as loader_utils
    from vllm.model_executor.model_loader import weight_utils
    from vllm.renderers.base import BaseRenderer
    from vllm.v1.worker.gpu.ubatch_utils import _slice_input_batch
    from vllm.v1.worker.worker_base import WorkerBase

    inspect.signature(_slice_input_batch).bind(object(), object(), object(), object())
    assert hasattr(VllmConfig, "__post_init__")
    assert hasattr(WorkerBase, "__init__")
    assert hasattr(BaseRenderer, "render_chat") or hasattr(BaseRenderer, "render_cmpl")
    assert hasattr(RMSNormGated, "forward")
    assert hasattr(TritonExperts, "apply")
    assert hasattr(TritonWNA16Experts, "apply")
    assert hasattr(loader_utils, "process_weights_after_loading")
    st_params = inspect.signature(weight_utils.safetensors_weights_iterator).parameters
    assert "is_unused_weight" in st_params


def test_muse_glimmer_and_gemma4_contracts():
    from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM
    try:
        from vllm.models.muse_glimmer.common.model import (
            MuseGlimmerForCausalLM,
            MuseGlimmerModel,
        )
    except ImportError:
        from vllm.model_executor.models.muse_glimmer import (
            MuseGlimmerForCausalLM,
            MuseGlimmerModel,
        )

    inspect.signature(MuseGlimmerForCausalLM.forward).bind(
        None, object(), object(), None, None
    )
    inspect.signature(MuseGlimmerModel._maybe_add_hidden_state).bind(
        None, [], 0, object(), None
    )
    assert hasattr(Gemma4ForCausalLM, "forward")


def test_rocm_model_ast_contracts():
    """AST checks for AMD/ROCm model modules (safe on CPU-only CI runners)."""
    # Qwen4Exp (Qwen4-35B-A3B + Qwen3.8-Flash-Next)
    pos, _, kw = _ast_method_sig("models/qwen4_exp/amd/model.py", "Qwen4ExpForConditionalGeneration", "forward")
    assert pos == ["self", "input_ids", "positions", "intermediate_tensors", "inputs_embeds"]
    assert kw is not None

    pos, _, kw = _ast_method_sig("models/qwen4_exp/amd/model.py", "Qwen4ExpForCausalLM", "forward")
    assert pos == ["self", "input_ids", "positions", "intermediate_tensors", "inputs_embeds"]
    assert kw is not None

    pos, _, _ = _ast_method_sig("models/qwen4_exp/amd/model.py", "Qwen4ExpModel", "forward")
    assert pos == [
        "self",
        "input_ids",
        "positions",
        "intermediate_tensors",
        "inputs_embeds",
        "query_start_loc",
        "ngram_context",
        "deepstack_input_embeds",
    ]

    # MambaHybridModelState.prepare_attn (intercepted by qwen4/npu.py for banks/banks3)
    pos, _, _ = _ast_method_sig("v1/worker/gpu/model_states/mamba_hybrid.py", "MambaHybridModelState", "prepare_attn")
    assert pos[:6] == [
        "self",
        "input_batch",
        "cudagraph_mode",
        "block_tables",
        "slot_mappings",
        "attn_groups",
    ]

    # Qwen3.5 AMD
    for cls_name in (
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
    ):
        assert _ast_has_class("models/qwen3_5/amd/model.py", cls_name), f"missing {cls_name}"

    # Mistral 5 AMD
    for rel, cls_name in (
        ("models/mistral/mistral5/amd/model.py", "Mistral5ForCausalLM"),
        ("models/mistral/mistral5/amd/model.py", "Mistral5ForConditionalGeneration"),
        ("models/mistral/mistral5/amd/gdp.py", "MistralGDPAttention"),
        ("models/mistral/mistral5/amd/mlp.py", "ClampedReLU2FeedForward"),
        ("models/mistral/mistral5/amd/moe.py", "MistralLatentMoE"),
        ("models/mistral/mistral5/amd/mxfp4_routed_experts.py", "MistralMxfp4Mxfp8BF16MoEMethod"),
        ("models/mistral/mistral5/amd/sparse_mqa.py", "MistralSparseMQAAttention"),
        ("models/mistral/mistral5/amd/wide_residual.py", "WideResidualReadout"),
    ):
        assert _ast_has_class(rel, cls_name), f"missing {cls_name} in {rel}"
    pos, _, _ = _ast_method_sig(
        "models/mistral/mistral5/amd/mtp.py", "Mistral5MTP", "is_unused_checkpoint_weight"
    )
    assert pos == ["self", "name"]

    # Raon-1-mini AMD
    pos, _, _ = _ast_method_sig("models/raon1_mini/amd/model.py", "Raon1MiniModel", "forward")
    assert pos == ["self", "input_ids", "positions", "inputs_embeds"]
    assert _ast_has_class("models/raon1_mini/amd/moe.py", "Raon1MiniExperts")

    # Inkling 2 AMD & Flint
    assert _ast_has_class("models/inkling2/amd/model.py", "Inkling2Model")
    assert (VLLM_ROOT / "models/flint/model.py").is_file()


def test_qwen_gdn_and_gemma4_forward_contracts():
    """Regression contracts for GDN forward_cuda (`output_projection`) and
    Gemma4DecoderLayer.forward (`sp_num_tokens`)."""
    pos, defaults, kwonly, kw_defaults, _, _ = _ast_method_params(
        "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
        "QwenGatedDeltaNetAttention",
        "forward_cuda",
    )
    assert pos == ["self", "hidden_states", "qkvz_input"]
    # `qkvz_input` is optional (default None) so callers passing only hidden_states work.
    assert len(pos) - len(defaults) == 2
    assert isinstance(defaults[-1], ast.Constant) and defaults[-1].value is None
    # No required keyword-only arguments; `output_projection` defaults to None when present.
    assert all(d is not None for d in kw_defaults)
    if "output_projection" in kwonly:
        idx = kwonly.index("output_projection")
        d = kw_defaults[idx]
        assert isinstance(d, ast.Constant) and d.value is None

    pos, defaults, kwonly, kw_defaults, _, kw = _ast_method_params(
        "model_executor/models/gemma4.py",
        "Gemma4DecoderLayer",
        "forward",
    )
    assert pos[:4] == ["self", "positions", "hidden_states", "residual"]
    assert kw is not None
    assert all(d is not None for d in kw_defaults)
    if "sp_num_tokens" in kwonly:
        idx = kwonly.index("sp_num_tokens")
        d = kw_defaults[idx]
        assert isinstance(d, ast.Constant) and d.value is None


def test_hot_ab_prefix_cache_contracts():
    """Contracts used by bench/model/hot_ab.py's cached-context workload:
    - SamplingParams.skip_reading_prefix_cache (cold isolation)
    - TokensPrompt / EngineCoreRequest cache_salt (multi-owner residency)
    - EngineCore.scheduler -> KVCacheManager manager-level eviction & capacity
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    sp = SamplingParams(max_tokens=1, skip_reading_prefix_cache=True)
    assert sp.skip_reading_prefix_cache is True
    assert "cache_salt" in TokensPrompt.__annotations__

    # EngineCoreRequest & InputProcessor cache_salt plumbing
    req_src = (VLLM_ROOT / "v1/engine/__init__.py").read_text(encoding="utf-8")
    assert "cache_salt" in req_src
    inp_src = (VLLM_ROOT / "v1/engine/input_processor.py").read_text(encoding="utf-8")
    assert "cache_salt" in inp_src

    # KVCacheManager manager-level eviction and pool/coordinator attributes
    pos, _, _ = _ast_method_sig("v1/core/kv_cache_manager.py", "KVCacheManager", "evict_blocks")
    assert pos == ["self", "block_ids"]
    pos, _, _ = _ast_method_sig(
        "v1/core/kv_cache_manager.py", "KVCacheManager", "evict_blocks_by_group"
    )
    assert pos == ["self", "block_ids"]
    pos, defaults, _, kw_defaults, _, _ = _ast_method_params(
        "v1/core/kv_cache_manager.py", "KVCacheManager", "reset_prefix_cache"
    )
    assert pos[0] == "self"
    assert pos in (["self"], ["self", "deferred_blocks"])
    assert len(pos) - len(defaults) == 1
    if "deferred_blocks" in pos:
        d = defaults[0]
        assert isinstance(d, ast.Tuple) and len(d.elts) == 0
    assert all(d is not None for d in kw_defaults)

    pos, _, _ = _ast_method_sig("v1/core/block_pool.py", "BlockPool", "evict_blocks")
    assert pos == ["self", "block_ids"]
    kvc_src = (VLLM_ROOT / "v1/core/kv_cache_manager.py").read_text(encoding="utf-8")
    assert "self.block_pool" in kvc_src and "self.coordinator" in kvc_src
    coord_src = (VLLM_ROOT / "v1/core/kv_cache_coordinator.py").read_text(encoding="utf-8")
    assert "single_type_managers" in coord_src
    bp_src = (VLLM_ROOT / "v1/core/block_pool.py").read_text(encoding="utf-8")
    assert "self.blocks" in bp_src and "num_gpu_blocks" in bp_src
    kv_utils = (VLLM_ROOT / "v1/core/kv_cache_utils.py").read_text(encoding="utf-8")
    assert "block_id" in kv_utils and "block_hash" in kv_utils
    assert "kv_cache_size_tokens" in kv_utils
