# SPDX-License-Identifier: GPL-3.0-only
"""gfx1151 (Strix Halo) HIP kernels, exposed as torch.ops.strix.*."""

from pathlib import Path

# Before _C: _C.so links libtorch and libc10, which importing torch loads.
import torch

# What this Python expects of _C.so: csrc/dispatch/common.h STRIX_ABI_VERSION.
_ABI_VERSION = 12


def _load_c():
    """Imports _C.so as `strix._C` (which also registers torch.ops.strix.*)
    and checks that it is the library this Python was written for, and that
    _C.buildid (the build id strix_vllm hashes into vLLM's compile-cache key)
    was written by the same build."""
    so = Path(__file__).with_name("_C.so")
    rebuild = "rebuild it (./build.sh) or use an image built from this checkout"
    try:
        from strix import _C
    except ImportError as e:
        raise ImportError(
            f"{so}: cannot import it as strix._C ({e}); a _C.so from before ABI "
            f"{_ABI_VERSION} has no Python module: {rebuild}"
        ) from e
    got = torch.ops.strix.abi_version()
    if got != _ABI_VERSION:
        raise ImportError(
            f"{so} has ABI version {got}, this strix package expects {_ABI_VERSION}: {rebuild}"
        )
    sidecar = so.with_name("_C.buildid")
    want = torch.ops.strix.build_id()
    have = sidecar.read_text().strip() if sidecar.is_file() else None
    if have != want:
        raise ImportError(
            f"{sidecar} {'reads ' + repr(have) if have is not None else 'is missing'}, "
            f"but {so} was built as {want!r}: copy the _C.buildid written with this "
            "_C.so next to it (the compile-cache key hashes it)"
        )
    return _C


_C = _load_c()

# The kernel table (csrc/registry): pybind functions of _C.so.
Range = _C.Range
explain = _C.explain
geometries = _C.geometries
kernels = _C.kernels
ops = _C.ops
select = _C.select
selections = _C.selections


gdn_chunk_fwd = torch.ops.strix.gdn_chunk_fwd


attn_prefill = torch.ops.strix.attn_prefill


attn_prefill32 = torch.ops.strix.attn_prefill32


attn_decode = torch.ops.strix.attn_decode


attn_rows = torch.ops.strix.attn_rows


def gdn_gated_rmsnorm_h128_bf16(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    activation: str = "silu",
) -> torch.Tensor:
    # torch.ops.strix.gdn_gated_rmsnorm_h128_bf16 is the kernel (activation an
    # int); the op that takes the activation by name is gdn_gated_rmsnorm.
    return torch.ops.strix.gdn_gated_rmsnorm(x, z, weight, eps, activation)


MLA_PREFILL_QK = _C.MLA_PREFILL_QK
MLA_PREFILL_V = _C.MLA_PREFILL_V
MLA_PREFILL_BLOCK_M = _C.MLA_PREFILL_BLOCK_M


def mla_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    scale: float,
    causal: bool,
    return_lse: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """torch.ops.strix.mla_prefill: out [Tq, H, 128] and, with return_lse, the
    natural-log lse [H, Tq] fp32 (-inf for a row with no key)."""
    out, lse = torch.ops.strix.mla_prefill(
        q, k, v, cu_seqlens_q, cu_seqlens_k, scale, causal, return_lse, out
    )
    return (out, lse) if return_lse else out


KDA_WS_ELEMS = _C.KDA_WS_ELEMS
kda_chunk_fwd = torch.ops.strix.kda_chunk_fwd


gdn_causal_conv1d = torch.ops.strix.gdn_causal_conv1d
short_conv = torch.ops.strix.short_conv
gdn_post_conv = torch.ops.strix.gdn_post_conv


npu_chain_a_bytes = torch.ops.strix.npu_chain_a_bytes


def npu_chain_pack_a(
    x: torch.Tensor,
    arena: torch.Tensor | tuple[int, int],
    padded_rows: int,
    a_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """torch.ops.strix.npu_chain_pack for a CUDA uint8 `arena`, or npu_chain_pack_ptr
    for the NPU A arena as (device address, bytes). Returns a_scale."""
    if isinstance(arena, torch.Tensor):
        return torch.ops.strix.npu_chain_pack(x, arena, padded_rows, a_scale)
    return torch.ops.strix.npu_chain_pack_ptr(x, int(arena[0]), int(arena[1]), padded_rows, a_scale)


def npu_chain_epilogue(
    c: torch.Tensor | tuple[int, int],
    pitch: int,
    shift: int,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    rows: int,
    n: int,
    *,
    c_col: int = 0,
    out: torch.Tensor | None = None,
    row_off: int = 0,
    col_off: int = 0,
    accumulate: bool = False,
) -> torch.Tensor:
    """torch.ops.strix.npu_chain_apply_epilogue for a CUDA int16 `c`, or its _ptr form
    for the C arena as (device address, bytes). Returns out."""
    if isinstance(c, torch.Tensor):
        return torch.ops.strix.npu_chain_apply_epilogue(
            c, pitch, shift, a_scale, b_scale, rows, n,
            c_col=c_col, out=out, row_off=row_off, col_off=col_off, accumulate=accumulate,
        )
    return torch.ops.strix.npu_chain_apply_epilogue_ptr(
        int(c[0]), int(c[1]), pitch, shift, a_scale, b_scale, rows, n,
        c_col=c_col, out=out, row_off=row_off, col_off=col_off, accumulate=accumulate,
    )


def is_supported_device() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"


__all__ = [
    "Range",
    "attn_decode",
    "attn_prefill",
    "attn_rows",
    "explain",
    "gdn_causal_conv1d",
    "gdn_chunk_fwd",
    "gdn_gated_rmsnorm_h128_bf16",
    "gdn_post_conv",
    "geometries",
    "is_supported_device",
    "kernels",
    "npu_chain_a_bytes",
    "npu_chain_epilogue",
    "npu_chain_pack_a",
    "ops",
    "select",
    "selections",
    "short_conv",
]
