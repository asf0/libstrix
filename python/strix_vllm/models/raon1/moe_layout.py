# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini routed-expert weights in a K-tile-major layout ("ktile").

The checkpoint layout of an expert's e4m3 weights is rows: [N, K], row n at
n * K. A prefill workgroup of `raon_moe_mxfp8_wmma` reads, per 64-wide K
tile, 64 bytes of each of its 128 rows: 128 pieces of 64 bytes, one row
(2,560 or 1,088 bytes) apart. In the ktile layout each 128-row x 64-byte
tile is contiguous and a row tile's K tiles follow each other:

    ktile[e, n // 128, k // 64, n % 128, k % 64] = rows[e, n, k]

so that workgroup's K tile is one 8 KiB block and its whole row tile one
contiguous range (320 KiB for w13, 136 KiB for w2). The parameters keep their
[E, N, K] shape and storage; only the byte order inside each expert changes,
in place (one expert chunk of scratch at a time: the experts are ~25 GB, no
second copy). The kernels get the 5-D view [E, N / 128, K / 64, 128, 64].
The e8m0 scales keep the checkpoint layout [E, N, K / 32].

Every consumer of the expert weights must read the same layout:

| consumer | reads ktile |
| --- | --- |
| `strix::raon_moe_mxfp8_wmma` (prefill, raon1_moe_prefill) | yes (5-D view) |
| `strix::raon_moe_mxfp8_decode` (decode / verify, raon1_moe_hip) | yes (5-D view) |
| Triton `expert_gemv` (raon1_mini_kernels, raon1_route) | yes (5-D view) |
| Inkling 2 kernels of `raon1_mini._routed_layout` (raon1_moe_prefill off, or token tiles below 64) | no |
| the fork's `Raon1MiniMoE.forward_routed` (raon1_moe off) | no |

So the weights are repacked only when every path that can run is a plugin
path that reads ktile (`wanted`): `raon1_moe` swapped in, `raon1_moe_prefill`
swapped in and taking these experts (the batches past the decode paths then
always take the WMMA: `routed_layout` lays them out on token tiles of at
least 64 rows), the compiled ops take it (`strix::raon_moe_ktile`), and
STRIX_DISABLE does not name `raon1_moe_ktile`. Otherwise
the experts stay in rows and every kernel reads rows. The fork's model loader
writes rows: the plugin's `load_weights` wrapper (raon1_mini.register) puts
any ktile experts back in rows before it runs and repacks after.
"""

from __future__ import annotations

import torch

ROWS = 128  # rows per tile (the WMMA kernel's N tile)
COLS = 64  # e4m3 bytes per row per tile (its K tile)
# The experts module holds its layout here (absent: rows).
ATTR = "strix_expert_layout"
KTILE = "ktile"
NAMES = ("w13_weight", "w2_weight")
# Experts repacked per step (scratch: CHUNK experts of one tensor, ~89 MiB
# for w13).
CHUNK = 16


def shape_ok(w: torch.Tensor) -> bool:
    """[E, N, K] one-byte weights the ktile layout takes."""
    return (
        w.dim() == 3
        and w.element_size() == 1
        and w.is_contiguous()
        and w.shape[1] % ROWS == 0
        and w.shape[2] % COLS == 0
    )


def ktile_view(w: torch.Tensor) -> torch.Tensor:
    """The 5-D view [E, N / 128, K / 64, 128, 64] of ktile weights [E, N, K]
    (same storage; what the kernels take)."""
    e, n, k = w.shape
    return w.view(e, n // ROWS, k // COLS, ROWS, COLS)


def _permute_(w: torch.Tensor, to_ktile: bool, chunk: int = CHUNK) -> None:
    u = w.view(torch.uint8) if w.dtype != torch.uint8 else w
    e, n, k = u.shape
    with torch.no_grad():
        for e0 in range(0, e, chunk):
            blk = u[e0 : e0 + chunk]
            m = blk.shape[0]
            if to_ktile:  # [m, N/128, 128, K/64, 64] -> [m, N/128, K/64, 128, 64]
                t = blk.view(m, n // ROWS, ROWS, k // COLS, COLS).permute(0, 1, 3, 2, 4)
            else:  # [m, N/128, K/64, 128, 64] -> [m, N/128, 128, K/64, 64]
                t = blk.view(m, n // ROWS, k // COLS, ROWS, COLS).permute(0, 1, 3, 2, 4)
            blk.copy_(t.contiguous().view(m, n, k))


def pack_(w: torch.Tensor, chunk: int = CHUNK) -> None:
    """Rows [E, N, K] -> ktile, in place."""
    assert shape_ok(w), tuple(w.shape)
    _permute_(w, True, chunk)


def unpack_(w: torch.Tensor, chunk: int = CHUNK) -> None:
    """ktile -> rows [E, N, K], in place."""
    assert shape_ok(w), tuple(w.shape)
    _permute_(w, False, chunk)


def is_ktile(experts) -> bool:
    return getattr(experts, ATTR, None) == KTILE


def weight(experts, name: str) -> torch.Tensor:
    """`experts.<name>` ("w13_weight" / "w2_weight") as the kernels take it:
    the 5-D view when the experts are ktile, else the [E, N, K] parameter."""
    w = getattr(experts, name)
    return ktile_view(w) if is_ktile(experts) else w


def experts_ok(experts) -> bool:
    """Shapes and dtypes the ktile kernels take: MXFP8 w13 [E, 2I, H], w2
    [E, H, I] with N % 128 and K % 64."""
    if getattr(experts, "nvfp4", False):
        return False
    w13, w2 = getattr(experts, NAMES[0], None), getattr(experts, NAMES[1], None)
    return (
        w13 is not None
        and w2 is not None
        and w13.dtype == torch.float8_e4m3fn
        and w2.dtype == torch.float8_e4m3fn
        and shape_ok(w13)
        and shape_ok(w2)
    )


def ops_take_ktile() -> bool:
    """Whether this build's `raon_moe_mxfp8_wmma` / `raon_moe_mxfp8_decode`
    read the ktile layout (an older _C.so under newer plugin Python does not:
    it would reject or misread repacked weights)."""
    try:
        return int(torch.ops.strix.raon_moe_ktile()) >= 1
    except (AttributeError, RuntimeError):
        return False


def wanted(experts) -> bool:
    """Whether these experts should be repacked: every path that can run on
    them reads ktile (see the module docstring)."""
    from strix_vllm import disabled
    from strix_vllm.models.raon1 import mini as raon1_mini
    from strix_vllm.models.raon1 import prefill as raon1_prefill

    if disabled("raon1_moe_ktile") or disabled("raon1_moe") or disabled("raon1_moe_prefill"):
        return False
    if not ops_take_ktile():
        return False
    # The swaps themselves (an op missing from _C.so leaves a path unswapped).
    if "moe" not in raon1_mini._FORK or "routed_layout" not in raon1_prefill._FORK:
        return False
    return experts_ok(experts) and raon1_prefill.moe_prefill_static_ok(experts)


def repack(experts) -> bool:
    """Rows -> ktile in place (no-op when already ktile); True if ktile."""
    if is_ktile(experts):
        return True
    for name in NAMES:
        pack_(getattr(experts, name))
    setattr(experts, ATTR, KTILE)
    return True


def restore(experts) -> None:
    """ktile -> rows in place (no-op when rows)."""
    if not is_ktile(experts):
        return
    for name in NAMES:
        unpack_(getattr(experts, name))
    setattr(experts, ATTR, None)


def find_experts(root=None) -> list:
    """The Raon-1-mini expert modules under `root` (an nn.Module), or, with no
    root, every live one in the process (the gc's objects: hot_ab candidates,
    which have no handle on the model)."""
    from vllm.models.raon1_mini.amd.moe import Raon1MiniExperts

    if root is not None:
        return [m for m in root.modules() if isinstance(m, Raon1MiniExperts)]
    import gc

    # vLLM gc.freeze()s the heap after engine start: frozen objects are not
    # in gc.get_objects() until unfrozen.
    frozen = gc.get_freeze_count()
    if frozen:
        gc.unfreeze()
    try:
        return [o for o in gc.get_objects() if isinstance(o, Raon1MiniExperts)]
    finally:
        if frozen:
            gc.freeze()
