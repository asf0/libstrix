# SPDX-License-Identifier: GPL-3.0-only
"""w8a8_decode (strix_vllm.int8) off in one engine that loaded with it on
(a gated model, or STRIX_ENABLE=w8a8_decode).

The engine's W8A8 linears hold their weights re-laid off the 1 KiB stride and
bf16 scale copies from load; this candidate sets the row bounds that
_apply_impl reads at call time (inside the opaque vllm::strix_w8a8_apply):

- `mode=off` (default): every row count runs w8a8_wmma_gemm (on the re-laid
  rows), the route of the plugin without w8a8_decode apart from the layout.
- `mode=skinny`: skinny up to 8 rows only, no stream rows.
- `mode=on`: unchanged (for a no-op arm).

w8a8_wmma_gemm is wrapped in counted() so the swap sees a captured call.
RECAPTURE_ONLY.
"""

PARAMS = {"mode": None}
RECAPTURE_ONLY = True


def patch(mode=None):
    import torch
    from hot_swap_ext import counted
    from strix_vllm import int8

    mode = mode or "off"
    names = ("_SKINNY_MAX_ROWS", "_STREAM_MAX_ROWS", "_STREAM_MAX_ROWS_SHORT_K")
    old = {n: getattr(int8, n) for n in names}
    if mode == "off":
        for n in names:
            setattr(int8, n, 0)
    elif mode == "skinny":
        int8._STREAM_MAX_ROWS = int8._SKINNY_MAX_ROWS
        int8._STREAM_MAX_ROWS_SHORT_K = int8._SKINNY_MAX_ROWS
    elif mode != "on":
        raise ValueError(f"w8a8_decode_toggle: mode must be off, skinny or on, got {mode!r}")

    ns = torch.ops.strix
    orig = ns.w8a8_wmma_gemm
    orig_sk = ns.w8a16_skinny_gemm

    def gemm(w, x, s):
        return orig(w, x, s)

    def skinny(*a):
        return orig_sk(*a)

    ns.w8a8_wmma_gemm = counted(gemm, name="strix.w8a8_wmma_gemm")
    ns.w8a16_skinny_gemm = counted(skinny, name="strix.w8a16_skinny_gemm")

    def undo():
        ns.w8a8_wmma_gemm = orig
        ns.w8a16_skinny_gemm = orig_sk
        for n, v in old.items():
            setattr(int8, n, v)

    return undo
