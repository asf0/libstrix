# SPDX-License-Identifier: GPL-3.0-only
"""Inkling2 (ROCm port) loop message controllers in HIP.

Each loop pass after the first blends a message into four streams through
rank-64 controllers: `pair = [rms(dest), rms(message)]` (bf16), `hidden =
pair @ down.T` (bf16), `gain_forget = hidden @ up.T` (fp32), then the blend
and the sublayer's RMSNorm.

By batch size (`inkling2_loop_choose` in csrc/dispatch/inkling2_loop.cpp),
`blend` picks the fastest HIP path measured on gfx1151:

- `1..4` tokens: `inkling_loop_split` (csrc/loop/inkling_loop_split.hip)
- `5..64` tokens: `inkling_loop_blend` (csrc/loop/inkling_loop_blend.hip)
- `65..192` tokens (and any shape the fused kernels do not take): `unfused`
  (`inkling_pair_rms_norm` + two hipBLAS `bmm` + `inkling_blend_rms_norm`,
  with csrc/loop/inkling_loop_norm.hip)
- `193+` tokens: `inkling_loop_big` (csrc/loop/inkling_loop_big.hip)

Environment switches: `STRIX_DISABLE=inkling2_loop_hip` turns all three
fused kernels off (`unfused` takes every batch); each kernel also accepts
`STRIX_DISABLE=inkling2_loop_{split,blend,big}` and MIN/MAX token overrides.
`log_paths` reports the token ranges once, at the first blend.
"""

from __future__ import annotations

import strix  # noqa: F401  (registers torch.ops.strix)
import torch

_PAIR_EPS = 1e-6
_MAX_STREAMS = 64
_HIP_WS_INTS = 512
_HIP_WS: dict[torch.device, torch.Tensor] = {}

# Batch sizes log_paths walks; its last range stands for every larger batch.
_PATHS_MAX_TOKENS = 1024
_PATHS_LOGGED: list[bool] = []


def _norm_inputs_ok(dest: torch.Tensor, message: torch.Tensor) -> bool:
    if not (
        message.is_cuda
        and dest.is_cuda
        and message.dim() == 3
        and dest.shape == message.shape
        and message.dtype == torch.float32
        and dest.dtype == torch.float32
        and message.is_contiguous()
    ):
        return False
    num_streams, _, d = message.shape
    return (
        1 <= num_streams <= 65535
        and d >= 1
        and dest.stride(1) == d
        and dest.stride(2) == 1
    )


def pair_rms_norm(
    dest: torch.Tensor, message: torch.Tensor, eps: float = _PAIR_EPS
) -> torch.Tensor:
    """bf16 `(S, T, 2D)` `[rms(dest), rms(message)]` for fp32 `(S, T, D)`
    inputs (`dest` stream-0 stride may be 0 to broadcast)."""
    if hasattr(torch.ops.strix, "inkling_pair_rms_norm") and _norm_inputs_ok(
        dest, message
    ):
        num_streams, num_tokens, d = message.shape
        out = message.new_empty(
            (num_streams, num_tokens, 2 * d), dtype=torch.bfloat16
        )
        torch.ops.strix.inkling_pair_rms_norm(out, dest, message, float(eps))
        return out
    dest_rms = dest * torch.rsqrt(dest.square().mean(-1, keepdim=True) + eps)
    msg_rms = message * torch.rsqrt(message.square().mean(-1, keepdim=True) + eps)
    return torch.cat([dest_rms, msg_rms], dim=-1).to(torch.bfloat16)


def blend_rms_norm(
    dest: torch.Tensor,
    message: torch.Tensor,
    gain_forget: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """bf16 `(S, T, D)` RMSNorm of `(1 - tanh(forget)) * dest + tanh(gain) *
    message` for fp32 inputs."""
    num_streams, num_tokens, d = message.shape
    if (
        hasattr(torch.ops.strix, "inkling_blend_rms_norm")
        and _norm_inputs_ok(dest, message)
        and gain_forget.is_cuda
        and gain_forget.shape == (num_streams, num_tokens, 2 * d)
        and gain_forget.dtype == torch.float32
        and gain_forget.is_contiguous()
        and norm_weight.is_cuda
        and norm_weight.shape == (num_streams, d)
        and norm_weight.dtype in (torch.bfloat16, torch.float32)
        and norm_weight.stride(1) == 1
    ):
        out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
        torch.ops.strix.inkling_blend_rms_norm(
            out, dest, message, gain_forget, norm_weight, float(norm_eps)
        )
        return out
    gain = torch.tanh(gain_forget[..., :d])
    forget = torch.tanh(gain_forget[..., d:])
    x = (1.0 - forget) * dest + gain * message
    rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)
    return (x * rstd * norm_weight.float()[:, None, :]).to(torch.bfloat16)


def fused_usable(dest, message, down, up, norm_weight) -> bool:
    """Shapes the fused HIP kernels take (`inkling_loop_split` / `blend` / `big`)."""
    if message.dim() != 3:
        return False
    num_streams, num_tokens, d = message.shape
    rank = down.shape[1]
    return (
        num_tokens > 0
        and num_streams <= _MAX_STREAMS
        and d % 64 == 0
        and rank in (16, 32, 64, 128)
        and down.shape == (num_streams, rank, 2 * d)
        and up.shape == (num_streams, 2 * d, rank)
        and down.dtype == up.dtype == torch.bfloat16
        and down.is_contiguous()
        and up.is_contiguous()
        and message.is_contiguous()
        and dest.shape == message.shape
        and dest.stride(1) == d
        and dest.stride(2) == 1
        and dest.dtype == message.dtype == torch.float32
        and norm_weight.shape == (num_streams, d)
        and norm_weight.stride(1) == 1
    )


def _hip_ws(device: torch.device) -> torch.Tensor | None:
    """`inkling_loop_blend` / `inkling_loop_split` workspace on `device`,
    zeroed once (None during a capture that would allocate it)."""
    ws = _HIP_WS.get(device)
    if ws is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return None
        ws = torch.zeros(_HIP_WS_INTS, dtype=torch.int32, device=device)
        _HIP_WS[device] = ws
    return ws


def path_ranges(max_tokens: int = _PATHS_MAX_TOKENS) -> list[tuple[str, int, int]]:
    """(path, first, last) token ranges of `inkling2_loop_choose` over
    1..max_tokens: a HIP kernel's name, or "unfused"."""
    if not hasattr(torch.ops.strix, "inkling2_loop_choose"):
        return [("unfused", 1, max_tokens)]
    ranges: list[tuple[str, int, int]] = []
    for t in range(1, max_tokens + 1):
        path = torch.ops.strix.inkling2_loop_choose(t)
        if ranges and ranges[-1][0] == path:
            ranges[-1] = (path, ranges[-1][1], t)
        else:
            ranges.append((path, t, t))
    return ranges


def log_paths() -> str:
    """Log (once) which blend path each batch size takes, from
    `inkling2_loop_choose` under the current STRIX_* settings."""
    _PATHS_LOGGED.append(True)
    parts = []
    for path, lo, hi in path_ranges():
        name = "HIP unfused" if path == "unfused" else f"strix {path} (HIP)"
        span = f"{lo}" if lo == hi else f"{lo}-{hi}"
        if hi == _PATHS_MAX_TOKENS:
            span = f"{lo}+"
        parts.append(f"{span} tokens -> {name}")
    line = "libstrix: Inkling2 loop blend: " + ", ".join(parts)
    from vllm.logger import init_logger

    init_logger(f"vllm.{__name__}").info(line)
    return line


def hip_usable(dest, message, down, up, norm_weight) -> bool:
    """Shapes `blend_hip` takes (on top of `fused_usable`): rank 64, D a
    multiple of 256 up to 2304, a bf16 norm weight, 16-byte aligned fp32 rows,
    and a batch `inkling2_loop_choose` gives a fused HIP kernel."""
    if not hasattr(torch.ops.strix, "inkling2_loop_choose"):
        return False
    d = message.shape[2]
    return (
        down.shape[1] == 64
        and d % 256 == 0
        and d <= 2304
        and norm_weight.dtype == torch.bfloat16
        and dest.stride(0) % 4 == 0
        and dest.data_ptr() % 16 == 0
        and message.data_ptr() % 16 == 0
        and torch.ops.strix.inkling2_loop_choose(message.shape[1]) != "unfused"
    )


def blend_hip(dest, message, down, up, norm_weight, norm_eps, ws):
    """bf16 `(S, T, D)` blend and RMSNorm in HIP (`inkling_loop_split`,
    `inkling_loop_blend`, or `inkling_loop_big` per `inkling2_loop_choose`);
    `ws`: `_hip_ws(device)`."""
    return torch.ops.strix.inkling2_loop_blend(
        dest, message, down, up, norm_weight, ws, norm_eps, _PAIR_EPS
    )


def blend(self, streams, dest, message, norm_weight, norm_eps):
    """`Inkling2LoopDecoderLayer.blend` by batch size (`blend_hip` where
    `inkling2_loop_choose` picks a fused HIP kernel, else `blend_unfused`)."""
    if not _PATHS_LOGGED:
        log_paths()
    down = self.controller_down[streams]
    up = self.controller_gain_forget[streams]
    if fused_usable(dest, message, down, up, norm_weight) and hip_usable(
        dest, message, down, up, norm_weight
    ):
        ws = _hip_ws(message.device)
        if ws is not None:
            return blend_hip(dest, message, down, up, norm_weight, norm_eps, ws)
    return blend_unfused(self, streams, dest, message, norm_weight, norm_eps)


def blend_unfused(self, streams, dest, message, norm_weight, norm_eps):
    """`Inkling2LoopDecoderLayer.blend` via HIP norm ops (`inkling_pair_rms_norm`,
    `inkling_blend_rms_norm`) and two hipBLAS `bmm`."""
    pair = pair_rms_norm(dest, message)
    down = self.controller_down[streams]
    up = self.controller_gain_forget[streams]
    hidden = torch.bmm(pair, down.transpose(1, 2))
    gain_forget = torch.bmm(hidden, up.transpose(1, 2), out_dtype=torch.float32)
    return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)
