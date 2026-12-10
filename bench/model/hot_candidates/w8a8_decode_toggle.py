# SPDX-License-Identifier: GPL-3.0-only
"""w8a8_decode (strix::linear_w8a8) off in one engine that loaded with it on
(a gated model, or STRIX_ENABLE=w8a8_decode).

The engine's W8A8 linears hold their weights re-laid off the 1 KiB stride and
bf16 scale copies from load; this candidate replaces the row bounds that
strix::linear_w8a8 reads at call time (the policy op strix::w8a8_row_bounds,
inside the opaque linear op; overridden at the dispatcher):

- `mode=off` (default): every row count runs w8a8_wmma_gemm (on the re-laid
  rows), the route of the plugin without w8a8_decode apart from the layout.
- `mode=skinny`: skinny up to 8 rows only, no stream rows.
- `mode=on`: unchanged (for a no-op arm).

w8a8_wmma_gemm and w8a16_skinny_gemm are wrapped in counted() so the swap sees
a captured call (with `mode=off` nothing reaches w8a16_skinny_gemm: optional
for the no-op guard); the row-bounds override is counted too. RECAPTURE_ONLY.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"mode": None}
RECAPTURE_ONLY = True


def _through(orig, *args, **kwargs):
    return orig(*args, **kwargs)


def patch(mode=None):
    from _override import Override
    from hot_swap_ext import counted

    mode = mode or "off"
    if mode not in ("off", "skinny", "on"):
        raise ValueError(f"w8a8_decode_toggle: mode must be off, skinny or on, got {mode!r}")

    ov = Override("strix", "CUDA")
    ov.wrap("w8a8_wmma_gemm", counted(_through, name="strix.w8a8_wmma_gemm"))
    ov.wrap("w8a16_skinny_gemm", counted(
        _through, name="strix.w8a16_skinny_gemm",
        optional="mode=off sends every row count to w8a8_wmma_gemm" if mode == "off" else None))
    policy = None
    if mode != "on":
        # w8a8_row_bounds has no tensor argument: it dispatches to its
        # CompositeExplicitAutograd kernel.
        policy = Override("strix", "CompositeExplicitAutograd")
        if mode == "off":
            policy.wrap("w8a8_row_bounds", lambda orig, k: [0, 0])
        else:
            policy.wrap("w8a8_row_bounds", lambda orig, k: [orig(k)[0]] * 2)

    def undo():
        if policy is not None:
            policy.undo()
        ov.undo()

    return undo
