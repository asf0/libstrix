# SPDX-License-Identifier: GPL-3.0-only
"""FP8 expert GEMM tiles at prefill sizes (strix_vllm.moe.fp8_raw_blocks, the
raw fp16-activation kernels moe_gemm_fp8_raw that StrixFp8Experts runs above
the decode sizes).

`bm`, `bn`: the tile for batches of more than `min_tokens` tokens (default
1024); smaller batches keep the plugin's table. Tiles the kernel has:
16x64, 32x64, 64x64, 64x128, 128x64, 128x128, 64x256. `max_tokens` bounds
the range from above (default: none). The tile is looked up per call inside
the MoE runner's opaque op, outside the torch.compile trace, and prefill runs
eagerly: RECAPTURE_ONLY, EAGER_ONLY; time it with --workload prefill.
"""
PARAMS = {"bm": None, "bn": None, "min_tokens": None, "max_tokens": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True
TILES = {(16, 64), (32, 64), (64, 64), (64, 128), (128, 64), (128, 128), (64, 256)}


def patch(bm=None, bn=None, min_tokens=None, max_tokens=None):
    from hot_swap_ext import counted
    from strix_vllm import moe

    tile = (int(bm or 64), int(bn or 128))
    if tile not in TILES:
        raise ValueError(f"moe_fp8_tiles: no {tile[0]}x{tile[1]} kernel; one of {sorted(TILES)}")
    lo = int(min_tokens or 1024)
    hi = int(max_tokens) if max_tokens else 1 << 62
    orig = moe.fp8_raw_blocks

    def fp8_raw_blocks(num_tokens, n=0, k=0):
        if lo < num_tokens <= hi:
            return tile
        return orig(num_tokens, n, k)

    moe.fp8_raw_blocks = counted(fp8_raw_blocks, name="moe.fp8_raw_blocks")

    def undo() -> None:
        moe.fp8_raw_blocks = orig

    return undo
