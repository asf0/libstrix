# SPDX-License-Identifier: GPL-3.0-only
"""`fractional_q4` quantization config (Muse-Glimmer-1.5-30B-INT4).

Stores weights in Meta's exact QAT packed INT4 format (group_size=256):
  - `weight_packed`: uint8 [N, K // 2], low nibble = even col, high = odd col
  - `weight_scale`:  float16 [N, K // 256]
  - `weight_offset`: float16 [N, K // 256] (fractional zero-point)

Exact dequant:
  q_even = weight_packed & 0x0F
  q_odd  = weight_packed >> 4
  w = ((q.float() + offset.float()) * scale.float()).to(dtype)

Registered before STRIX_DISABLE so stock runs (`STRIX_DISABLE=all`) also load
and execute the checkpoint via the exact reference path.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

_UNQUANTIZED_SUBSTRINGS = (
    "vision_encoder",
    "vision_tower",
    "vision_adapter",
    "vision_projection",
    "patch_embedder",
    "candidate_selector",
    "attention_conv",
    "mlp_conv",
)

# Row chunk size for reference dequant of large matrices (e.g. lm_head) so we
# never allocate a full 2.69 GiB temporary bf16 tensor.
_REF_DEQUANT_CHUNK_ROWS = 16384


def unpack_fractional_q4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    group_size: int = 256,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Exact reference unpack & dequant matching packed_quant_config.json."""
    n, half_k = weight_packed.shape
    k = half_k * 2
    q_even = weight_packed & 0x0F
    q_odd = weight_packed >> 4
    q = torch.stack((q_even, q_odd), dim=-1).reshape(n, k)
    ng = k // group_size
    w = (
        q.float().view(n, ng, group_size) + weight_offset.float().unsqueeze(-1)
    ) * weight_scale.float().unsqueeze(-1)
    return w.view(n, k).to(dtype)


def _reference_linear(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int = 256,
) -> torch.Tensor:
    """Chunked exact reference F.linear over fractional_q4 weights."""
    n = weight_packed.shape[0]
    orig_shape = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1])
    if n <= _REF_DEQUANT_CHUNK_ROWS:
        w = unpack_fractional_q4(
            weight_packed, weight_scale, weight_offset, group_size, x.dtype
        )
        out = F.linear(x2d, w, bias)
        return out.reshape(*orig_shape, n)

    out = torch.empty((x2d.shape[0], n), dtype=x.dtype, device=x.device)
    for start in range(0, n, _REF_DEQUANT_CHUNK_ROWS):
        end = min(start + _REF_DEQUANT_CHUNK_ROWS, n)
        w = unpack_fractional_q4(
            weight_packed[start:end],
            weight_scale[start:end],
            weight_offset[start:end],
            group_size,
            x.dtype,
        )
        b_slice = bias[start:end] if bias is not None else None
        out[:, start:end] = F.linear(x2d, w, b_slice)
    return out.reshape(*orig_shape, n)


def _fractional_q4_weight_loader(
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
    loaded_shard_id: int | str | None = None,
) -> None:
    """Default weight loader for Packed/Scale/Offset fractional_q4 parameters."""
    if loaded_shard_id is None:
        param.data.copy_(loaded_weight)
        return
    # Handled by the layer-specific loader when set on QKV/MergedColumn layers.
    raise ValueError(
        f"Unexpected loaded_shard_id={loaded_shard_id!r} for plain weight loader"
    )


def _make_weight_loader(layer: torch.nn.Module, group_size: int, is_packed: bool):
    """Build a weight_loader supporting Replicated, Column, Row, QKV, MergedColumn."""
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    if isinstance(layer, VocabParallelEmbedding):
        base_loader = layer.weight_loader

        def _embed_loader(
            param: torch.nn.Parameter, loaded_weight: torch.Tensor
        ) -> None:
            # Handle vocabulary padding/TP slicing via row copy on single rank
            # or standard shard indices when TP > 1.
            si = layer.shard_indices
            num_org = si.org_vocab_end_index - si.org_vocab_start_index
            num_added = si.added_vocab_end_index - si.added_vocab_start_index
            if param.shape[0] == loaded_weight.shape[0] and layer.tp_size == 1:
                param.data.copy_(loaded_weight)
                return
            if layer.tp_size == 1 and param.shape[0] > loaded_weight.shape[0]:
                param.data.zero_()
                param.data[: loaded_weight.shape[0]].copy_(loaded_weight)
                return
            if num_org > 0:
                param.data[:num_org].copy_(
                    loaded_weight[si.org_vocab_start_index : si.org_vocab_end_index]
                )
            if num_added > 0:
                dst = num_org + si.num_org_vocab_padding
                param.data[dst : dst + num_added].copy_(
                    loaded_weight[si.added_vocab_start_index : si.added_vocab_end_index]
                )
            del base_loader

        return _embed_loader

    if isinstance(layer, QKVParallelLinear):
        def _qkv_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: str | None = None,
        ) -> None:
            if loaded_shard_id is None:
                param.data.copy_(loaded_weight)
                return
            q_size = layer.num_heads * layer.head_size
            kv_size = layer.num_kv_heads * layer.head_size
            if loaded_shard_id == "q":
                offset, size = 0, q_size
                src_offset = layer.tp_rank * q_size
            elif loaded_shard_id == "k":
                offset, size = q_size, kv_size
                src_offset = (layer.tp_rank // layer.num_kv_head_replicas) * kv_size
            elif loaded_shard_id == "v":
                offset, size = q_size + kv_size, kv_size
                src_offset = (layer.tp_rank // layer.num_kv_head_replicas) * kv_size
            else:
                raise ValueError(f"Unknown QKV shard id: {loaded_shard_id!r}")
            src = loaded_weight.narrow(0, src_offset, size)
            param.data.narrow(0, offset, size).copy_(src)

        return _qkv_loader

    if isinstance(layer, MergedColumnParallelLinear):
        def _merged_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: int | None = None,
        ) -> None:
            if loaded_shard_id is None:
                param.data.copy_(loaded_weight)
                return
            sizes = layer.output_sizes
            offset = sum(sizes[:loaded_shard_id])
            size = sizes[loaded_shard_id]
            src_offset = layer.tp_rank * size
            src = loaded_weight.narrow(0, src_offset, size)
            param.data.narrow(0, offset, size).copy_(src)

        return _merged_loader

    if isinstance(layer, RowParallelLinear):
        def _row_loader(
            param: torch.nn.Parameter, loaded_weight: torch.Tensor
        ) -> None:
            if layer.tp_size == 1:
                param.data.copy_(loaded_weight)
                return
            k_part = param.shape[1]
            src = loaded_weight.narrow(1, layer.tp_rank * k_part, k_part)
            param.data.copy_(src)

        return _row_loader

    # ReplicatedLinear / ColumnParallelLinear
    def _col_loader(
        param: torch.nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        if param.shape == loaded_weight.shape:
            param.data.copy_(loaded_weight)
            return
        tp_rank = getattr(layer, "tp_rank", 0)
        n_part = param.shape[0]
        src = loaded_weight.narrow(0, tp_rank * n_part, n_part)
        param.data.copy_(src)

    del group_size, is_packed
    return _col_loader


def register() -> None:
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization import (
        QUANTIZATION_METHODS,
        register_quantization_config,
    )
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
        QuantizeMethodBase,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from vllm.model_executor.utils import set_weight_attrs

    if "fractional_q4" in QUANTIZATION_METHODS:
        return

    class FractionalQ4LinearMethod(QuantizeMethodBase):
        """Linear / ParallelLMHead method for fractional_q4 (gs=256)."""

        def __init__(self, quant_config: FractionalQ4Config, is_lm_head: bool = False):
            self.quant_config = quant_config
            self.group_size = quant_config.group_size
            self.is_lm_head = is_lm_head

        def create_weights(
            self,
            layer: torch.nn.Module,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs: Any,
        ) -> None:
            del input_size, output_size, extra_weight_attrs
            output_size_per_partition = sum(output_partition_sizes)
            gs = self.group_size
            if input_size_per_partition % gs != 0:
                raise ValueError(
                    f"fractional_q4 requires K ({input_size_per_partition}) "
                    f"divisible by group_size ({gs})"
                )
            ng = input_size_per_partition // gs
            half_k = input_size_per_partition // 2

            w_packed = torch.nn.Parameter(
                torch.empty((output_size_per_partition, half_k), dtype=torch.uint8),
                requires_grad=False,
            )
            w_scale = torch.nn.Parameter(
                torch.empty((output_size_per_partition, ng), dtype=torch.float16),
                requires_grad=False,
            )
            w_offset = torch.nn.Parameter(
                torch.empty((output_size_per_partition, ng), dtype=torch.float16),
                requires_grad=False,
            )

            set_weight_attrs(
                w_packed,
                {
                    "weight_loader": _make_weight_loader(layer, gs, is_packed=True),
                    "input_dim": 1,
                    "output_dim": 0,
                },
            )
            set_weight_attrs(
                w_scale,
                {
                    "weight_loader": _make_weight_loader(layer, gs, is_packed=False),
                    "input_dim": 1,
                    "output_dim": 0,
                },
            )
            set_weight_attrs(
                w_offset,
                {
                    "weight_loader": _make_weight_loader(layer, gs, is_packed=False),
                    "input_dim": 1,
                    "output_dim": 0,
                },
            )
            layer.register_parameter("weight_packed", w_packed)
            layer.register_parameter("weight_scale", w_scale)
            layer.register_parameter("weight_offset", w_offset)
            layer._strix_fq4_dtype = params_dtype

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            from strix_vllm import disabled

            if disabled("fractional_q4"):
                layer._strix_fq4_hip = False
                return
            w_p = layer.weight_packed
            if (
                not w_p.is_cuda
                or w_p.dtype != torch.uint8
                or w_p.size(1) * 2 % 256 != 0
                or layer.weight_scale.dtype != torch.float16
                or layer.weight_offset.dtype != torch.float16
            ):
                layer._strix_fq4_hip = False
                return
            so_row = (
                torch.stack(
                    (layer.weight_scale.data, layer.weight_offset.data), dim=-1
                )
                .contiguous()
                .view(torch.int32)
                .squeeze(-1)
            )
            so_col = so_row.t().contiguous()
            # Pad rows whose byte stride is a 1 KiB multiple (e.g. o_proj:
            # K=4096 -> 2048 B) by 128 B off the MALL set-aliasing cliff
            # (measured 1.41-2.71x speedup across decode/verify/M=128..256).
            if w_p.size(1) % 1024 == 0 and w_p.size(0) >= 1024:
                padded = torch.empty(
                    (w_p.size(0), w_p.size(1) + 128),
                    dtype=w_p.dtype,
                    device=w_p.device,
                )
                padded[:, : w_p.size(1)].copy_(w_p.data)
                layer.weight_packed = torch.nn.Parameter(
                    padded[:, : w_p.size(1)], requires_grad=False
                )
            layer.register_buffer("_strix_so_row", so_row, persistent=False)
            layer.register_buffer("_strix_so_col", so_col, persistent=False)
            layer._strix_fq4_hip = True
            # Free the separate fp16 scale/offset tensors once packed.
            layer.weight_scale = None
            layer.weight_offset = None
            try:
                from vllm.utils.platform_utils import num_compute_units

                layer._strix_cu = int(num_compute_units())
            except Exception:
                layer._strix_cu = 20

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if getattr(layer, "_strix_fq4_hip", False):
                import strix  # ensure _C.so ops registered

                del strix
                return torch.ops.strix.linear_fq4(
                    x,
                    layer.weight_packed,
                    layer._strix_so_row,
                    layer._strix_so_col,
                    bias,
                    getattr(layer, "_strix_cu", 20),
                )
            return _reference_linear(
                x,
                layer.weight_packed,
                layer.weight_scale,
                layer.weight_offset,
                bias,
                self.group_size,
            )

    class FractionalQ4EmbeddingMethod(QuantizeMethodBase):
        """VocabParallelEmbedding method for fractional_q4 (gs=256)."""

        def __init__(self, quant_config: FractionalQ4Config):
            self.quant_config = quant_config
            self.group_size = quant_config.group_size

        def create_weights(
            self,
            layer: torch.nn.Module,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs: Any,
        ) -> None:
            del input_size, output_size, extra_weight_attrs
            vocab_part = sum(output_partition_sizes)
            gs = self.group_size
            if input_size_per_partition % gs != 0:
                raise ValueError(
                    f"fractional_q4 embedding requires hidden_size "
                    f"({input_size_per_partition}) divisible by group_size ({gs})"
                )
            ng = input_size_per_partition // gs
            half_k = input_size_per_partition // 2

            loader = _make_weight_loader(layer, gs, is_packed=True)
            w_packed = torch.nn.Parameter(
                torch.empty((vocab_part, half_k), dtype=torch.uint8),
                requires_grad=False,
            )
            w_scale = torch.nn.Parameter(
                torch.empty((vocab_part, ng), dtype=torch.float16),
                requires_grad=False,
            )
            w_offset = torch.nn.Parameter(
                torch.empty((vocab_part, ng), dtype=torch.float16),
                requires_grad=False,
            )
            for p in (w_packed, w_scale, w_offset):
                set_weight_attrs(p, {"weight_loader": loader, "output_dim": 0})
            layer.register_parameter("weight_packed", w_packed)
            layer.register_parameter("weight_scale", w_scale)
            layer.register_parameter("weight_offset", w_offset)
            layer._strix_fq4_dtype = params_dtype

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            pass

        def embedding(
            self, layer: torch.nn.Module, input_: torch.Tensor
        ) -> torch.Tensor:
            flat = input_.reshape(-1).long()
            packed = F.embedding(flat, layer.weight_packed)
            scale = F.embedding(flat, layer.weight_scale)
            offset = F.embedding(flat, layer.weight_offset)
            dtype = getattr(layer, "_strix_fq4_dtype", torch.bfloat16)
            out = unpack_fractional_q4(packed, scale, offset, self.group_size, dtype)
            return out.reshape(*input_.shape, out.shape[-1])

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return _reference_linear(
                x,
                layer.weight_packed,
                layer.weight_scale,
                layer.weight_offset,
                bias,
                self.group_size,
            )

    @register_quantization_config("fractional_q4")
    class FractionalQ4Config(QuantizationConfig):
        """Meta Muse-Glimmer-1.5 QAT fractional_q4 (group_size=256) config."""

        def __init__(self, bits: int = 4, group_size: int = 256) -> None:
            super().__init__()
            if bits != 4:
                raise ValueError(f"fractional_q4: only bits=4 supported, got {bits}")
            if group_size != 256:
                raise ValueError(
                    f"fractional_q4: only group_size=256 supported, got {group_size}"
                )
            self.bits = bits
            self.group_size = group_size

        def get_name(self) -> str:
            return "fractional_q4"

        def get_supported_act_dtypes(self) -> list[torch.dtype]:
            return [torch.bfloat16, torch.float16]

        @classmethod
        def get_min_capability(cls) -> int:
            return 0

        @classmethod
        def get_config_filenames(cls) -> list[str]:
            return []

        @classmethod
        def from_config(cls, config: dict[str, Any]) -> FractionalQ4Config:
            bits = int(config.get("bits", 4))
            group_size = int(config.get("group_size", 256))
            return cls(bits=bits, group_size=group_size)

        def get_quant_method(
            self, layer: torch.nn.Module, prefix: str
        ) -> QuantizeMethodBase | None:
            if any(sub in prefix for sub in _UNQUANTIZED_SUBSTRINGS):
                if isinstance(layer, LinearBase):
                    return UnquantizedLinearMethod()
                return None
            if isinstance(layer, ParallelLMHead):
                return FractionalQ4LinearMethod(self, is_lm_head=True)
            if isinstance(layer, VocabParallelEmbedding):
                return FractionalQ4EmbeddingMethod(self)
            if isinstance(layer, LinearBase):
                return FractionalQ4LinearMethod(self, is_lm_head=False)
            return None

    # Expose at module scope so multiprocessing spawn can pickle VllmConfig
    # holding a FractionalQ4Config instance across MainProcess -> EngineCore.
    g = globals()
    for cls in (
        FractionalQ4LinearMethod,
        FractionalQ4EmbeddingMethod,
        FractionalQ4Config,
    ):
        cls.__qualname__ = cls.__name__
        g[cls.__name__] = cls


_EXPORTED_CLASSES = frozenset(
    (
        "FractionalQ4LinearMethod",
        "FractionalQ4EmbeddingMethod",
        "FractionalQ4Config",
    )
)


def __getattr__(name: str):
    # Ensure spawned EngineCore children register the classes before unpickling.
    if name in _EXPORTED_CLASSES:
        register()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
