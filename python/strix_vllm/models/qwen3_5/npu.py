# SPDX-License-Identifier: GPL-3.0-only
"""Qwen3.8-27B (Qwen3_5) prefill with the GDN input projections on the NPU.

On where the NPU is usable (enabled()), same scheme as Qwen3.8-Flash-Next
(qwen4_exp_npu): a
single-request prefill step of N >= STRIX_NPU_MIN_TOKENS tokens is split into two
row banks with their own attention / GDN metadata (bank B sees bank A as
context), and from layer 1 on each bank's layer runs while the NPU projects the
other bank's next layer.

Two differences from Flash-Next:

* **K = 5,120, the NPU program is K = 2,560.** Each projection runs as two chains
  over the K halves. Each half quantizes its activations with its own per-row
  scale; half 0's epilogue writes the projection, half 1's adds to it in fp32.
  Both halves live in one runtime: half h of layer i is layer id
  i + h * _HALF1, and bank b's half h is runtime bank 2b + h (four banks), so
  each half keeps its own A arena, C arena and a_scale, and the two chains of
  a projection run on one hardware context (same shift and row count) instead
  of switching between two runtimes' contexts (~1.9 ms each, see npu.py).
  STRIX_NPU_HALF_RUNTIMES=1 opens one runtime per K half instead (the A/B
  arm); both layouts give the same bytes when both halves get the same shift
  (the automatic shift of one runtime is the larger of the two halves').
* **No hyper-connections, no PLE, a dense MLP.** The layer is Qwen3Next's:
  input_layernorm, mixer, post_attention_layernorm, MLP. The bank's next-layer
  norm is computed right after its MLP so the projection can be kicked early.

Only the GDN layers' `in_proj_qkvz` + `in_proj_ba` (16,480 of the shape's 16,800
columns) go to the NPU; full-attention layers stay on the GPU. Steps below the
token threshold, batches of several requests, graph capture and every step of a
model whose projections are not bf16 in the 27B's shape (K = 5,120) keep the
GPU path. Quantized checkpoints (FP8, INT8) are not covered, because
quantization already made their projections cheap; any other shape turns off
with the same message - the NPU only wins where the GPU's projection is an
expensive bf16 GEMM (docs/performance.md#npu-prefill).
The mixers
and the NPU calls run eagerly; the loop's dense regions (the input norm and
the post-mixer tail) are torch.compiled (STRIX_NPU_COMPILE=0 turns that off),
which recovers the Inductor fusion vLLM's own compiled path gets and without
which the path is slower than the compiled base (docs/performance.md#npu-prefill).
Two details make that compile work: vLLM's CustomOp layers dispatch to their
native implementations only when the compile config's `custom_ops` base mode
is `none`, and the IR ops they call (`vllm_ir::fused_add_rms_norm`) are opaque
to a plain torch.compile - vLLM lowers them with its own VllmIRLoweringPass -
so the compiled regions call them through the IR op's dispatch (`_inner_call`),
the traceable body Dynamo needs.

The NPU calls (the two halves' kicks, the assembly, the warm-up, the runtime
switch count) are torch.classes.strix.NpuGroup (csrc/dispatch/npu_qwen.cpp)
with one chunk per K half (`_halves`); its `kick` is where NPU-8's grouped
kick of both halves goes.
"""

from __future__ import annotations

import os

import strix
import torch
import torch.nn.functional as F

from strix_vllm import disabled, npu
from strix_vllm.models.qwen3_5 import norm as norm_mod
from strix_vllm.models.qwen3_5 import overlay as q35_ov
from strix_vllm.models.qwen4 import npu as shared

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "4096")
# 5 warmed row counts (fits 1 + kMaxRowVariants=4): 2048/3072 serve 2k–3k
# unsplit steps; 4096/6144/8192 serve 8k–16k 2-bank steps.
_SIZES = npu.sizes("2048,3072,4096,6144,8192")
_ROWS_MAX = _SIZES[-1]
# The bank loop's dense regions (the input norm and the post-mixer tail: scale,
# post-attention norm, MLP, scale) are torch.compiled; the mixers and the NPU
# calls stay eager. Under torch.compile vLLM's CustomOp layers run their native
# IR decompositions, and the IR ops are called through `_inner_call` so Dynamo
# gets the traceable body (vLLM's own compile lowers the opaque `vllm_ir::*`
# op nodes with VllmIRLoweringPass, which a plain torch.compile does not run);
# Inductor then fuses the same kernels vLLM's compiled path fuses for this
# model. STRIX_NPU_COMPILE=0 keeps the whole loop eager.
_COMPILE = os.environ.get("STRIX_NPU_COMPILE", "1") != "0"
# Debug: run the two-bank loop with every projection on the GPU (no NPU rows).
_GPU_ONLY = os.environ.get("STRIX_NPU_GPU_ONLY", "0") != "0"
# STRIX_NPU_HALF_RUNTIMES=1: one runtime per K half (two banks each) instead of
# one runtime holding both halves (four banks); see the module docstring.
_HALF_RUNTIMES = os.environ.get("STRIX_NPU_HALF_RUNTIMES", "0") != "0"
# Layer-id offset of half 1 in the one-runtime layout (layer indices are < 1024).
_HALF1 = 1024
# Dense MLP column-split + full-attn qkv_proj offload (Qwen3.8-27B, H=5120):
# 'auto' (default) auto-enables on quantized checkpoints (GSQ-W4A16, FP8) where
# plenty of KV headroom exists and keeps BF16 opt-in via STRIX_NPU_QWEN35_DENSE_MLP=1.
_DENSE_MLP_RAW = os.environ.get("STRIX_NPU_QWEN35_DENSE_MLP", "auto").strip().lower() or "auto"
_DENSE_MLP = _DENSE_MLP_RAW not in ("0", "off", "false")
_DENSE_MLP_FORCE = _DENSE_MLP_RAW in ("1", "on", "true")
_GATEUP_COLS = int(os.environ.get("STRIX_NPU_GATEUP_COLS") or "14400")
_DOWN_COLS_RAW = os.environ.get("STRIX_NPU_QWEN35_DOWN_COLS", "").strip()
_OUT_COLS_RAW = os.environ.get("STRIX_NPU_QWEN35_OUT_COLS", "").strip()
_GU_CHUNK = os.environ.get("STRIX_NPU_QWEN35_GU_CHUNK", "0").strip() not in ("", "0")
_UNSPLIT_IN_SPLIT = os.environ.get("STRIX_NPU_QWEN35_UNSPLIT_IN_SPLIT", "0").strip() not in ("", "0")
_OUT_IN_2BANK = os.environ.get("STRIX_NPU_QWEN35_OUT_IN_2BANK", "0").strip() not in ("", "0")
_DENSE_MLP_MIN_TOKENS = int(os.environ.get("STRIX_NPU_GATEUP_MIN_TOKENS") or "1536")
_DOWN_MIN_TOKENS = int(os.environ.get("STRIX_NPU_QWEN35_DOWN_MIN_TOKENS") or "1536")
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS", "2000"))
# Disjoint layer-id spaces inside the single GDN_IN runtime:
#   0..1023      in_proj / qkv_proj half 0   (half 1: +1024)
#   2048..3071   gate_up_proj half 0         (half 1: +1024)
#   4096..4607   down_proj chunks (idx*8+c,  7 chunks of 2560 for I=17408)
#   8192..8447   out_proj/o_proj  (idx*4+c,  3 chunks of 2560 for K=6144)
_GATEUP_ID = 2048
_DOWN_ID = 4096
_MAX_DN_CHUNKS = 8
_OUT_ID = 8192
_MAX_OUT_CHUNKS = 4
# STRIX_NPU_STATS=<file>: one JSON line per bank-loop step with the runtimes'
# counter deltas (context switches inside each runtime) and the kicks that went
# to another runtime than the kick before (the switches between runtimes'
# contexts, which no runtime counts).
_STATS = os.environ.get("STRIX_NPU_STATS") or ""

_VALID_MODES = ("auto", "banks", "banks3")


def mode(model=None) -> str:
    """STRIX_NPU_QWEN35_MODE parsed: 'auto', 'banks', or 'banks3'.

    'auto' resolves to 'banks3' for MoE H==2048 models (Qwen3.6-35B-A3B and
    MiniCPM-V-4.7-35B-A3B) and 'banks' otherwise (e.g. dense Qwen3.8-27B)."""
    raw = os.environ.get("STRIX_NPU_QWEN35_MODE", "auto").strip().lower() or "auto"
    if raw not in _VALID_MODES:
        raise ValueError(
            f"STRIX_NPU_QWEN35_MODE: unknown {raw!r}; use auto, banks, or banks3"
        )
    if raw == "auto" and model is not None:
        cfg = getattr(model, "config", None)
        h = int(getattr(cfg, "hidden_size", 0) or 0)
        is_moe = (
            int(getattr(cfg, "num_experts", 0) or 0) > 0
            or getattr(cfg, "model_type", "") == "qwen3_5_moe_text"
        )
        return "banks3" if (h == 2048 and is_moe) else "banks"
    return raw


def validate_gateup_cols(cols: int) -> int:
    """Validates STRIX_NPU_GATEUP_COLS (multiples of 1200 in 1200..16800)."""
    cols = int(cols)
    if cols < 1200 or cols > 16800 or cols % 1200 != 0:
        raise ValueError(
            f"STRIX_NPU_GATEUP_COLS must be a multiple of 1200 in 1200..16800, got {cols}"
        )
    return cols


def validate_split_cols(cols: int, name: str, max_cols: int = 4800) -> int:
    """Validates column-split widths (0 or multiple of 1200 in 1200..max_cols)."""
    cols = int(cols)
    if cols == 0:
        return 0
    if cols < 1200 or cols > max_cols or cols % 1200 != 0:
        raise ValueError(
            f"{name} must be 0 or a multiple of 1200 in 1200..{max_cols}, got {cols}"
        )
    return cols


def dense_hadamard_mode(raw: str | None = None, *, default_mode: int = 0) -> int:
    """Parse ``STRIX_NPU_QWEN35_HADAMARD`` for dense Qwen3.5 (`0`=off, `1`=hadamard128,
    `2`=rht2_bf16). Defaults to `1` on checkpoints carrying baked `_strix_hadamard128`
    weights and `0` otherwise."""
    return npu.parse_hadamard_mode("STRIX_NPU_QWEN35_HADAMARD", raw, default=default_mode)


class _State:
    runtimes: list | None = None  # one holding both K halves, or one per half
    failed = False
    layers: set[int] = set()  # GDN (and dense full-attn qkv) layer indices resident on the NPU
    qkv_layers: set[int] = set()  # full-attn layer indices whose qkv_proj is on the NPU
    gateup_layers: dict = {}  # layer idx -> (n_total, kind, w_gpu_or_None)
    gateup_cols = 0
    down_layers: dict = {}  # layer idx -> (n_total, k_in, kind, n_chunks, pad_k, w_gpu_or_None)
    down_cols = 0
    out_layers: dict = {}  # layer idx -> (mod, n_total, k_in, kind, n_chunks, pad_k, w_gpu_or_None)
    out_cols = 0
    pad_buf: torch.Tensor | None = None  # [rows_max, 2560] zero-padded tail scratch
    fused_ok = False
    side_stream = None  # torch.cuda.Stream(priority=-1) for dense column-split ops
    dense_mlp_active = False
    hadamard = 0
    down_hadamard = 0
    oproj_hadamard = 0
    shared_h128 = False
    wake_x = None
    wake_layer = 0
    k = npu.K
    groups: dict = {}  # (runtimes' ids, chunks) -> (runtimes, their NpuGroup)


def _cat_i8_parts(parts: list) -> tuple[torch.Tensor, torch.Tensor]:
    """Combines per-projection bf16 tensors or (codes, scales) pairs into one
    (int8 codes, float32 scales) pair for zero-loss add_layer_i8."""
    codes, scales = [], []
    for part in parts:
        if isinstance(part, tuple):
            c, s = part
            if c.dtype == torch.uint8:
                c = c.contiguous().bitwise_xor(0x80).view(torch.int8)
            codes.append(c)
            scales.append(s.detach().to(torch.float32).reshape(-1))
        else:
            w_f = part.detach().float()
            s = w_f.abs().amax(dim=1) / 127.0
            inv = torch.where(s > 0, 1.0 / s, torch.zeros_like(s))
            c = (w_f * inv.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
            codes.append(c)
            scales.append(s)
    return torch.cat(codes, dim=0), torch.cat(scales, dim=0)


def _kernel_of(mod):
    return getattr(getattr(mod, "quant_method", None), "kernel", None) or getattr(
        getattr(mod, "scheme", None), "kernel", None
    )


def _w4_params(mod):
    """(w_q, w_s, w_zp, group_size) for a W4A16 module, or None."""
    kernel = _kernel_of(mod)
    if kernel is not None and hasattr(kernel, "w_q_name"):
        w_q = getattr(mod, kernel.w_q_name, None)
        w_s = getattr(mod, kernel.w_s_name, None)
        zp_name = getattr(kernel, "w_zp_name", None)
        w_zp = getattr(mod, zp_name, None) if zp_name else None
        if w_q is not None and w_s is not None and w_q.dtype == torch.int8:
            k = w_q.shape[1] * 2
            gs = getattr(getattr(kernel, "config", None), "group_size", 0) or (k // w_s.shape[1])
            return w_q, w_s, w_zp, gs
    for qname, sname, zname in (
        ("weight", "weight_scale", "weight_zero_point"),
        ("weight_packed", "weight_scale", "weight_zero_point"),
        ("qweight", "scales", "qzeros"),
    ):
        w_q = getattr(mod, qname, None)
        w_s = getattr(mod, sname, None)
        if w_q is not None and w_s is not None and w_q.dtype == torch.int8 and w_s.dim() == 2:
            k = w_q.shape[1] * 2
            if w_s.shape[1] > 0 and k % w_s.shape[1] == 0:
                gs = k // w_s.shape[1]
                if gs in (32, 64, 128):
                    return w_q, w_s, getattr(mod, zname, None), gs
    return None


def _w8_packed_params(mod):
    """(w_q uint8 [N, K], w_s) for a W8A16 or dense_w8-dropped module, or None."""
    p8 = npu.dense_w8_dropped_params(mod)
    if p8 is not None:
        return p8[0], p8[1]
    kernel = _kernel_of(mod)
    if kernel is not None and hasattr(kernel, "w_q_name"):
        w_q = getattr(mod, kernel.w_q_name, None)
        w_s = getattr(mod, kernel.w_s_name, None)
        if w_q is not None and w_s is not None and w_q.dtype == torch.uint8:
            return w_q, w_s
    for qname, sname in (("weight_packed", "weight_scale"), ("qweight", "scales")):
        w_q = getattr(mod, qname, None)
        w_s = getattr(mod, sname, None)
        if w_q is not None and w_s is not None and w_q.dtype == torch.uint8:
            return w_q, w_s
    return None


def _module_spec(mod) -> tuple[int, int, str] | None:
    """(n_out, k_in, kind) for a linear module without materializing bf16."""
    w = getattr(mod, "weight", None)
    overlay_kind = getattr(mod, "_strix_overlay_kind", None)
    if (
        overlay_kind is not None
        and isinstance(w, torch.Tensor)
        and w.dim() == 2
        and w.dtype == torch.uint8
    ):
        s = getattr(mod, "weight_scale", None)
        if isinstance(s, torch.Tensor) and s.dim() == 2 and s.dtype == torch.bfloat16:
            n_out = int(w.shape[0])
            if overlay_kind == "lut16g32":
                k_in = int(w.shape[1]) * 2
                if k_in % 32 == 0 and tuple(s.shape) == (n_out, k_in // 32):
                    return n_out, k_in, "lut16"
            elif overlay_kind == "w5g32":
                w_cols = int(w.shape[1])
                if w_cols % 5 == 0:
                    k_in = (w_cols // 5) * 8
                    if k_in % 32 == 0 and tuple(s.shape) == (n_out, k_in // 32):
                        return n_out, k_in, "w5"
            elif overlay_kind in ("w8g32", "w8g128"):
                k_in = int(w.shape[1])
                g = 128 if overlay_kind == "w8g128" else 32
                if k_in % g == 0 and tuple(s.shape) == (n_out, k_in // g):
                    return n_out, k_in, overlay_kind
        return None
    p8_drop = npu.dense_w8_dropped_params(mod)
    if p8_drop is not None:
        return int(p8_drop[0].shape[0]), int(p8_drop[0].shape[1]), "w8a16"
    if w is not None and w.dim() == 2 and w.shape[0] > 0 and w.shape[1] > 0:
        if w.dtype == torch.bfloat16:
            return w.shape[0], w.shape[1], "bf16"
        if w.dtype == torch.float8_e4m3fn:
            if getattr(mod, "weight_scale_inv", None) is not None or getattr(mod, "weight_scale", None) is not None:
                return w.shape[0], w.shape[1], "fp8"
        if w.dtype in (torch.uint8, torch.int8):
            s = getattr(mod, "weight_scale", None)
            if s is not None and s.numel() == w.shape[0] and getattr(mod, "weight_zero_point", None) is None:
                return w.shape[0], w.shape[1], "w8a8"
    p8 = _w8_packed_params(mod)
    if p8 is not None:
        return p8[0].shape[0], p8[0].shape[1], "w8a16"
    p4 = _w4_params(mod)
    if p4 is not None:
        return p4[0].shape[0], p4[0].shape[1] * 2, "w4a16"
    return None


def _dequant_overlay_rows(kind: str, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    if kind in ("w8g32", "w8g128"):
        g = 128 if kind == "w8g128" else 32
        return npu.dequant_w8_rows(w, s, g)
    if not w.is_contiguous():
        w = w.contiguous()
    if not s.is_contiguous():
        s = s.contiguous()
    if kind == "lut16":
        return torch.ops.strix.lut16_dequant(w, s)
    if kind == "w5":
        return torch.ops.strix.w5_dequant(w, s)
    raise ValueError(f"unsupported Qwen3.5 NPU overlay kind {kind!r}")


def _align_h128_weight(
    w: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    *,
    baked_h128: bool,
    keep_h128: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Align a weight between un-rotated space and Hadamard-128 space (`H^2 = I`).

    - `keep_h128=True, baked_h128=True`: keep as-is (zero load-time rotation).
    - `keep_h128=True, baked_h128=False`: rotate once into H128 space (e.g. BF16 `in_proj_ba`).
    - `keep_h128=False, baked_h128=True`: un-rotate once back to original space.
    - `keep_h128=False, baked_h128=False`: keep as-is.
    """
    if baked_h128 != keep_h128:
        return npu.rotate_weight(w, 1)
    return w


def _dequant_w4_awq(
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_zp: torch.Tensor,
    gs: int,
    start: int = 0,
    end: int | None = None,
) -> torch.Tensor:
    """Unpacks `[start:end, :]` of RDNA/ExLlama skinny int8 [N, K//2] + zp into bf16."""
    n_total, k = w_q.shape[0], w_q.shape[1] * 2
    g = w_s.shape[1]
    s0, s1, _ = slice(start, end).indices(n_total)
    n = s1 - s0
    if n == 0:
        return torch.empty((0, k), dtype=torch.bfloat16, device=w_q.device)
    packed_i32 = w_q[s0:s1].contiguous().view(torch.int32)
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=w_q.device)
    nibbles = ((packed_i32.unsqueeze(-1) >> shifts) & 0xF).reshape(n, k)
    if w_zp.shape[0] * 8 == n_total and w_zp.shape[1] == g:
        row_idx = torch.arange(s0, s1, dtype=torch.long, device=w_zp.device)
        zp_shifts = ((row_idx % 8) * 4).to(torch.int32)[:, None]
        zp = (w_zp[row_idx // 8] >> zp_shifts) & 0xF
    elif w_zp.shape[0] == n_total and w_zp.shape[1] * 8 == g:
        col_idx = torch.arange(g, dtype=torch.long, device=w_zp.device)
        zp_shifts = ((col_idx % 8) * 4).to(torch.int32)[None, :]
        zp = (w_zp[s0:s1, col_idx // 8] >> zp_shifts) & 0xF
    else:
        raise RuntimeError(
            f"unsupported W4A16 zero-point shape {tuple(w_zp.shape)} for N={n_total}, G={g}"
        )
    return (
        (nibbles.view(n, g, gs) - zp.unsqueeze(-1)).float()
        * w_s[s0:s1].float().unsqueeze(-1)
    ).reshape(n, k).to(torch.bfloat16)


def _module_npu_weight(
    mod, *, keep_h128: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """Extracts an NPU-loadable bf16 [N, K] tensor or (codes, scales) pair."""
    spec = _module_spec(mod)
    if spec is None:
        return None
    n, k, kind = spec
    baked_h128 = bool(getattr(mod, "_strix_hadamard128", False))
    if kind in ("lut16", "w5", "w8g32", "w8g128"):
        w_out = _dequant_overlay_rows(kind, mod.weight, mod.weight_scale)
        return _align_h128_weight(w_out, baked_h128=baked_h128, keep_h128=keep_h128)
    if kind == "bf16":
        return _align_h128_weight(mod.weight, baked_h128=baked_h128, keep_h128=keep_h128)
    if kind == "fp8":
        w = mod.weight
        bs = getattr(mod, "weight_scale_inv", None)
        if bs is None:
            bs = getattr(mod, "weight_scale")
        if bs.dim() == 2 and bs.shape != (n, 1) and bs.numel() != n:
            if n % bs.shape[0] or k % bs.shape[1]:
                return None
        w_out = npu.dequant_fp8_rows(w, bs)
        return _align_h128_weight(w_out, baked_h128=baked_h128, keep_h128=keep_h128)
    if kind == "w8a8":
        pair = (mod.weight, mod.weight_scale.detach().to(torch.float32).reshape(-1))
        return _align_h128_weight(pair, baked_h128=baked_h128, keep_h128=keep_h128)
    if kind == "w8a16":
        w_q, w_s = _w8_packed_params(mod)
        if w_s.dim() == 1 or w_s.numel() == n:
            pair = (w_q, w_s.detach().to(torch.float32).reshape(-1))
            return _align_h128_weight(pair, baked_h128=baked_h128, keep_h128=keep_h128)
        g = w_s.shape[1]
        w_out = npu.dequant_w8_rows(w_q, w_s, k // g)
        return _align_h128_weight(w_out, baked_h128=baked_h128, keep_h128=keep_h128)
    if kind == "w4a16":
        w_q, w_s, w_zp, gs = _w4_params(mod)
        w_out = (
            torch.ops.strix.w4a16_dequant(w_q, w_s, gs)
            if w_zp is None
            else _dequant_w4_awq(w_q, w_s, w_zp, gs)
        )
        return _align_h128_weight(w_out, baked_h128=baked_h128, keep_h128=keep_h128)
    return None


def _layer_modules(layer) -> tuple | None:
    if getattr(layer, "layer_type", "") != "linear_attention":
        return None
    m = layer.linear_attn
    qkvz = getattr(m, "in_proj_qkvz", None)
    ba = getattr(m, "in_proj_ba", None)
    if qkvz is None or ba is None:
        return None
    return qkvz, ba


def _weight_supported(layer) -> bool:
    """Lightweight check that the GDN layer's input projections can load on NPU."""
    mods = _layer_modules(layer)
    if mods is None:
        return False
    s0, s1 = _module_spec(mods[0]), _module_spec(mods[1])
    if s0 is None or s1 is None:
        return False
    n0, k0, _ = s0
    n1, k1, _ = s1
    if k0 != k1 or (k0 != 2 * npu.K and not npu.valid_k(k0)):
        return False
    return n0 + n1 <= npu.pitch(npu.GDN_IN)


def _is_dense_mlp(mlp) -> bool:
    """True for dense Qwen3NextMLP / Qwen3MoeMLP (non-MoE) blocks."""
    return (
        mlp is not None
        and not hasattr(mlp, "experts")
        and getattr(mlp, "gate_up_proj", None) is not None
        and getattr(mlp, "down_proj", None) is not None
        and getattr(mlp, "act_fn", None) is not None
    )


def _qkv_supported(layer) -> bool:
    """Whether a full-attention layer's qkv_proj can load on the H=5120 2-chunk NPU runtime."""
    if getattr(layer, "layer_type", "") != "full_attention":
        return False
    qkv = getattr(getattr(layer, "self_attn", None), "qkv_proj", None)
    if qkv is None or getattr(qkv, "bias", None) is not None or getattr(qkv, "tp_size", 1) != 1:
        return False
    spec = _module_spec(qkv)
    if spec is None:
        return False
    n_out, k_in, _ = spec
    return k_in == 2 * npu.K and n_out <= npu.pitch(npu.GDN_IN)


def _gateup_supported(layer, n_gu: int) -> tuple[int, str] | None:
    """(n_total, kind) when a dense MLP's gate_up_proj supports N_gu column-split on H=5120."""
    mlp = getattr(layer, "mlp", None)
    if not _is_dense_mlp(mlp):
        return None
    gu = mlp.gate_up_proj
    if getattr(gu, "bias", None) is not None or getattr(gu, "tp_size", 1) != 1:
        return None
    spec = _module_spec(gu)
    if spec is None:
        return None
    n_total, k_in, kind = spec
    if k_in != 2 * npu.K or n_total <= n_gu or n_gu > npu.pitch(npu.GDN_IN):
        return None
    return int(n_total), kind


def _down_supported(layer, n_dn: int) -> tuple[int, int, str, int, int] | None:
    """(n_total, k_in, kind, n_chunks, pad_k) for dense MLP down_proj[:N_dn]."""
    if n_dn <= 0:
        return None
    mlp = getattr(layer, "mlp", None)
    if not _is_dense_mlp(mlp):
        return None
    dn = mlp.down_proj
    if getattr(dn, "bias", None) is not None or getattr(dn, "tp_size", 1) != 1:
        return None
    spec = _module_spec(dn)
    if spec is None:
        return None
    n_total, k_in, kind = spec
    if n_total <= n_dn or n_dn > npu.pitch(npu.GDN_IN) or (k_in % 128) != 0:
        return None
    n_chunks = (k_in + npu.K - 1) // npu.K
    if n_chunks > _MAX_DN_CHUNKS:
        return None
    rem = k_in % npu.K
    pad_k = 0 if (rem == 0 or npu.valid_k(rem)) else (npu.K - rem)
    return int(n_total), int(k_in), kind, int(n_chunks), int(pad_k)


def _out_supported(layer, n_out_cols: int) -> tuple[object, int, int, str, int, int] | None:
    """(mod, n_total, k_in, kind, n_chunks, pad_k) for GDN out_proj / full-attn o_proj."""
    if n_out_cols <= 0:
        return None
    if getattr(layer, "layer_type", "") == "linear_attention":
        mod = getattr(getattr(layer, "linear_attn", None), "out_proj", None)
    else:
        mod = getattr(getattr(layer, "self_attn", None), "o_proj", None)
    if mod is None or getattr(mod, "bias", None) is not None or getattr(mod, "tp_size", 1) != 1:
        return None
    spec = _module_spec(mod)
    if spec is None:
        return None
    n_total, k_in, kind = spec
    if n_total <= n_out_cols or n_out_cols > npu.pitch(npu.GDN_IN) or (k_in % 128) != 0:
        return None
    n_chunks = (k_in + npu.K - 1) // npu.K
    if n_chunks > _MAX_OUT_CHUNKS:
        return None
    rem = k_in % npu.K
    pad_k = 0 if (rem == 0 or npu.valid_k(rem)) else (npu.K - rem)
    return mod, int(n_total), int(k_in), kind, int(n_chunks), int(pad_k)


def plan_dense_layers(
    model,
    gateup_cols: int | None = None,
    down_cols: int | None = None,
    out_cols: int | None = None,
) -> dict:
    """Plans dense H=5120 NPU offload (GDN in_proj, full-attn qkv_proj,
    column-split dense MLP gate_up_proj[:N_gu] + down_proj[:N_dn], and
    out_proj/o_proj[:N_out])."""
    n_gu = validate_gateup_cols(_GATEUP_COLS if gateup_cols is None else gateup_cols)
    req_dn = (int(_DOWN_COLS_RAW) if _DOWN_COLS_RAW else 2400) if down_cols is None else down_cols
    req_out = (int(_OUT_COLS_RAW) if _OUT_COLS_RAW else 2400) if out_cols is None else out_cols
    n_dn = validate_split_cols(req_dn, "STRIX_NPU_QWEN35_DOWN_COLS")
    n_out = validate_split_cols(req_out, "STRIX_NPU_QWEN35_OUT_COLS")
    gdn_layers: list[int] = []
    qkv_layers: list[int] = []
    gateup_layers: list[tuple[int, int, str]] = []
    down_layers: list[tuple[int, int, int, str, int, int]] = []
    out_layers: list[tuple[int, object, int, int, str, int, int]] = []
    for idx, layer in enumerate(model.layers):
        if (idx != 0 or _UNSPLIT_IN_SPLIT) and _weight_supported(layer):
            gdn_layers.append(idx)
        elif (idx != 0 or _UNSPLIT_IN_SPLIT) and _qkv_supported(layer):
            qkv_layers.append(idx)
        gu_spec = _gateup_supported(layer, n_gu)
        if gu_spec is not None:
            gateup_layers.append((idx, gu_spec[0], gu_spec[1]))
        dn_spec = _down_supported(layer, n_dn)
        if dn_spec is not None:
            down_layers.append((idx, *dn_spec))
        out_spec = _out_supported(layer, n_out)
        if out_spec is not None:
            out_layers.append((idx, *out_spec))
    return {
        "gdn_layers": gdn_layers,
        "qkv_layers": qkv_layers,
        "gateup_layers": gateup_layers,
        "down_layers": down_layers,
        "out_layers": out_layers,
        "n_gu": n_gu,
        "n_dn": n_dn,
        "n_out": n_out,
    }


def _slice_rows(w, n_rows: int):
    if isinstance(w, tuple):
        codes, scales = w
        return codes[:n_rows].contiguous(), scales[:n_rows].contiguous()
    return w[:n_rows].contiguous()


def _gateup_npu_weight(mod, n_gu: int, *, keep_h128: bool = False):
    spec = _module_spec(mod)
    if spec is None:
        return None
    _n_total, _k_in, kind = spec
    baked_h128 = bool(getattr(mod, "_strix_hadamard128", False))
    if kind in ("lut16", "w5", "w8g32", "w8g128"):
        w = _dequant_overlay_rows(kind, mod.weight[:n_gu], mod.weight_scale[:n_gu])
        return _align_h128_weight(w, baked_h128=baked_h128, keep_h128=keep_h128)
    if kind == "bf16":
        return _align_h128_weight(mod.weight.detach()[:n_gu], baked_h128=baked_h128, keep_h128=keep_h128)
    if kind == "fp8":
        w = mod.weight
        bs = getattr(mod, "weight_scale_inv", None)
        if bs is None:
            bs = getattr(mod, "weight_scale")
        w_out = npu.dequant_fp8_rows(w, bs, start=0, end=n_gu)
        return _align_h128_weight(w_out, baked_h128=baked_h128, keep_h128=keep_h128)
    if kind == "w8a16":
        w_q, w_s = _w8_packed_params(mod)
        if w_s.dim() == 1 or w_s.numel() == w_q.shape[0]:
            pair = (
                w_q[:n_gu].contiguous(),
                w_s.detach().to(torch.float32).reshape(-1)[:n_gu].contiguous(),
            )
            return _align_h128_weight(pair, baked_h128=baked_h128, keep_h128=keep_h128)
        gs = int(w_q.shape[1]) // int(w_s.shape[1])
        w_out = npu.dequant_w8_rows(w_q[:n_gu], w_s[:n_gu], gs)
        return _align_h128_weight(w_out, baked_h128=baked_h128, keep_h128=keep_h128)
    if kind == "w4a16":
        w_q, w_s, w_zp, gs = _w4_params(mod)
        if w_zp is None:
            w_out = npu.dequant_w4_rows(w_q[:n_gu], w_s[:n_gu], gs)
        else:
            w_out = _dequant_w4_awq(w_q, w_s, w_zp, gs, start=0, end=n_gu)
        return _align_h128_weight(w_out, baked_h128=baked_h128, keep_h128=keep_h128)
    extracted = _module_npu_weight(mod, keep_h128=keep_h128)
    if extracted is None:
        return None
    return _slice_rows(extracted, n_gu)


def _dense_gpu_weight(
    mod, kind: str, n_gu: int, cached_w: torch.Tensor | None, *, keep_h128: bool = False
) -> torch.Tensor:
    """Returns bf16 [N_total - N_gu, K] GPU slice for column-split dense projections."""
    if cached_w is not None:
        return cached_w
    baked_h128 = bool(getattr(mod, "_strix_hadamard128", False))
    if kind in ("lut16", "w5", "w8g32", "w8g128"):
        w = _dequant_overlay_rows(kind, mod.weight[n_gu:], mod.weight_scale[n_gu:])
        return _align_h128_weight(w, baked_h128=baked_h128, keep_h128=keep_h128)
    if kind == "fp8":
        w = mod.weight
        bs = getattr(mod, "weight_scale_inv", None)
        if bs is None:
            bs = getattr(mod, "weight_scale")
        w_out = npu.dequant_fp8_rows(w, bs, start=n_gu)
        return _align_h128_weight(w_out, baked_h128=baked_h128, keep_h128=keep_h128)
    if kind == "w4a16":
        w_q, w_s, w_zp, gs = _w4_params(mod)
        if w_zp is None:
            return npu.dequant_w4_rows(w_q[n_gu:], w_s[n_gu:], gs)
        return _dequant_w4_awq(w_q, w_s, w_zp, gs, start=n_gu)
    if kind == "w8a16":
        w_q, w_s = _w8_packed_params(mod)
        if w_s.dim() == 1 or w_s.numel() == w_q.shape[0]:
            w_out = npu.dequant_w8_rows(w_q[n_gu:], w_s[n_gu:], 0)
        else:
            gs = int(w_q.shape[1]) // int(w_s.shape[1])
            w_out = npu.dequant_w8_rows(w_q[n_gu:], w_s[n_gu:], gs)
        return _align_h128_weight(w_out, baked_h128=baked_h128, keep_h128=keep_h128)
    extracted = _module_npu_weight(mod, keep_h128=keep_h128)
    if isinstance(extracted, tuple):
        codes, scales = extracted
        c_sl = codes[n_gu:]
        s_sl = scales.reshape(-1)[n_gu:]
        if c_sl.dtype == torch.uint8:
            return npu.dequant_w8_rows(c_sl, s_sl, 0)
        return (c_sl.float() * s_sl.float().reshape(-1, 1)).to(torch.bfloat16)
    return extracted[n_gu:]


def _gpu_2chunk_mm(
    x: torch.Tensor, w_gpu: torch.Tensor, out: torch.Tensor, k_half: int = npu.K
) -> torch.Tensor:
    """Computes `x @ w_gpu.t()` into `out` as two K=k_half chunks (`mm` + `addmm`)
    so hipBLASLt yields between chunks instead of blocking the NPU side stream."""
    torch.mm(x[:, :k_half], w_gpu[:, :k_half].t(), out=out)
    torch.addmm(out, x[:, k_half:], w_gpu[:, k_half:].t(), out=out)
    return out


def enabled() -> bool:
    """On where the NPU is usable (npu.unavailable() is None) or forced with
    STRIX_ENABLE=npu; STRIX_DISABLE=npu turns it off."""
    return not disabled("npu") and (npu.forced() or npu.unavailable() is None)


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.strix_vllm.models.qwen3_5.npu")


def _weight(
    layer, *, keep_h128: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """The GDN layer's fused [qkvz | ba] projection weight, or None."""
    if not _weight_supported(layer):
        return None
    qkvz, ba = _layer_modules(layer)
    w0 = _module_npu_weight(qkvz, keep_h128=keep_h128)
    w1 = _module_npu_weight(ba, keep_h128=keep_h128)
    if w0 is None or w1 is None:
        return None
    if not isinstance(w0, tuple) and not isinstance(w1, tuple):
        return torch.cat([w0, w1])
    return _cat_i8_parts([w0, w1])


def _reset_dense_state() -> None:
    _State.qkv_layers = set()
    _State.gateup_layers = {}
    _State.gateup_cols = 0
    _State.down_layers = {}
    _State.down_cols = 0
    _State.out_layers = {}
    _State.out_cols = 0
    _State.pad_buf = None
    _State.fused_ok = False
    _State.side_stream = None
    _State.dense_mlp_active = False
    _State.hadamard = 0
    _State.down_hadamard = 0
    _State.oproj_hadamard = 0
    _State.shared_h128 = False


def _has_baked_h128(model, dense_plan: dict | None, use_dense: bool) -> bool:
    if use_dense and dense_plan is not None:
        for idx in dense_plan["gdn_layers"]:
            if getattr(model.layers[idx].linear_attn.in_proj_qkvz, "_strix_hadamard128", False):
                return True
        for idx in dense_plan["qkv_layers"]:
            if getattr(model.layers[idx].self_attn.qkv_proj, "_strix_hadamard128", False):
                return True
        for idx, _nt, _kind in dense_plan["gateup_layers"]:
            if getattr(model.layers[idx].mlp.gate_up_proj, "_strix_hadamard128", False):
                return True
        return False
    for idx, layer in enumerate(model.layers):
        if idx != 0 and _weight_supported(layer):
            mods = _layer_modules(layer)
            if mods is not None and getattr(mods[0], "_strix_hadamard128", False):
                return True
    return False


def _chunk_widths(k_in: int, n_chunks: int, pad_k: int) -> list[int]:
    k_padded = k_in + pad_k
    return [
        min(k_padded, (c + 1) * npu.K) - c * npu.K
        for c in range(n_chunks)
    ]


def apply_dense_budget(
    model,
    dense_plan: dict,
    max_bytes: int | None,
    *,
    rows_max: int = _ROWS_MAX,
) -> tuple[dict, int]:
    """Prune `dense_plan` sites deterministically to fit strictly under
    `max_bytes` (STRIX_NPU_BUDGET_GB), keeping highest-ROI sites first
    (`gate_up` > `in_proj` > `qkv` > `out_proj` > `down`)."""
    n_gu = int(dense_plan["n_gu"])
    n_dn = int(dense_plan["n_dn"])
    n_out = int(dense_plan["n_out"])
    arena_est = npu.estimate_arena_bytes(rows_max, npu.K, 4, (npu.GDN_IN,))
    cands: list[npu.NpuSiteCandidate] = []
    for idx in dense_plan["gdn_layers"]:
        mods = _layer_modules(model.layers[idx])
        s0 = _module_spec(mods[0]) if mods else None
        s1 = _module_spec(mods[1]) if mods else None
        n_live = (int(s0[0]) + int(s1[0])) if (s0 and s1) else 16480
        k_in = int(s0[1]) if s0 else 2 * npu.K
        cands.append(
            npu.NpuSiteCandidate(
                site_id=f"gdn:{idx}",
                group="in_proj",
                layer_idx=idx,
                pinned_bytes=npu.estimate_panel_bytes(n_live, (npu.K, npu.K)),
                flops=2.0 * float(n_live) * float(k_in),
                priority=npu.SITE_PRIORITY["in_proj"],
            )
        )
    for idx in dense_plan["qkv_layers"]:
        sp = _module_spec(model.layers[idx].self_attn.qkv_proj)
        n_live = int(sp[0]) if sp else 10240
        k_in = int(sp[1]) if sp else 2 * npu.K
        cands.append(
            npu.NpuSiteCandidate(
                site_id=f"qkv:{idx}",
                group="qkv",
                layer_idx=idx,
                pinned_bytes=npu.estimate_panel_bytes(n_live, (npu.K, npu.K)),
                flops=2.0 * float(n_live) * float(k_in),
                priority=npu.SITE_PRIORITY["qkv"],
            )
        )
    for idx, _n_total, _kind in dense_plan["gateup_layers"]:
        cands.append(
            npu.NpuSiteCandidate(
                site_id=f"gu:{idx}",
                group="gate_up",
                layer_idx=idx,
                pinned_bytes=npu.estimate_panel_bytes(n_gu, (npu.K, npu.K)),
                flops=2.0 * float(n_gu) * float(2 * npu.K),
                priority=npu.SITE_PRIORITY["gate_up"],
            )
        )
    for idx, _mod, _nt, k_in, _kind, n_chunks, pad_k in dense_plan["out_layers"]:
        cands.append(
            npu.NpuSiteCandidate(
                site_id=f"out:{idx}",
                group="out_proj",
                layer_idx=idx,
                pinned_bytes=npu.estimate_panel_bytes(n_out, _chunk_widths(k_in, n_chunks, pad_k)),
                flops=2.0 * float(n_out) * float(k_in),
                priority=npu.SITE_PRIORITY["out_proj"],
            )
        )
    for idx, _nt, k_in, _kind, n_chunks, pad_k in dense_plan["down_layers"]:
        cands.append(
            npu.NpuSiteCandidate(
                site_id=f"dn:{idx}",
                group="down",
                layer_idx=idx,
                pinned_bytes=npu.estimate_panel_bytes(n_dn, _chunk_widths(k_in, n_chunks, pad_k)),
                flops=2.0 * float(n_dn) * float(k_in),
                priority=npu.SITE_PRIORITY["down"],
            )
        )
    kept, est_bytes = npu.select_sites_under_budget(cands, max_bytes, arena_bytes=arena_est)
    kept_ids = {c.site_id for c in kept}
    pruned = {
        "gdn_layers": [idx for idx in dense_plan["gdn_layers"] if f"gdn:{idx}" in kept_ids],
        "qkv_layers": [idx for idx in dense_plan["qkv_layers"] if f"qkv:{idx}" in kept_ids],
        "gateup_layers": [e for e in dense_plan["gateup_layers"] if f"gu:{e[0]}" in kept_ids],
        "down_layers": [e for e in dense_plan["down_layers"] if f"dn:{e[0]}" in kept_ids],
        "out_layers": [e for e in dense_plan["out_layers"] if f"out:{e[0]}" in kept_ids],
        "n_gu": n_gu,
        "n_dn": n_dn,
        "n_out": n_out,
    }
    return pruned, est_bytes


def _open(model) -> list | None:
    """The runtime(s) holding every GDN layer from 1 (1 chunk at K=2048 or 2 K halves at K=5120),
    plus full-attn qkv_proj and dense MLP gate_up_proj[:N_gu] when STRIX_NPU_QWEN35_DENSE_MLP=1."""
    if _State.runtimes is not None or _State.failed:
        return _State.runtimes
    log = _logger()
    runtimes: list = []
    try:
        why = npu.util_blocks()
        if why:
            raise RuntimeError(why)
        # Fused weights are built one layer at a time inside open_runtimes:
        # the runtimes open in vLLM's profile run, whose peak memory sizes the
        # KV cache, so every layer's fused copy at once would take that much KV.
        dense_plan = plan_dense_layers(model) if _DENSE_MLP else None
        if (
            dense_plan is not None
            and dense_plan["gateup_layers"]
            and not _DENSE_MLP_FORCE
            and all(kind == "bf16" for _idx, _nt, kind in dense_plan["gateup_layers"])
        ):
            dense_plan = None
        use_dense = dense_plan is not None and bool(dense_plan["gateup_layers"])

        budget = npu.budget_bytes()
        if use_dense and budget is not None:
            dense_plan, est_bytes = apply_dense_budget(model, dense_plan, budget)
            if not (
                dense_plan["gdn_layers"]
                or dense_plan["qkv_layers"]
                or dense_plan["gateup_layers"]
                or dense_plan["down_layers"]
                or dense_plan["out_layers"]
            ):
                raise RuntimeError(
                    f"STRIX_NPU_BUDGET_GB={budget / 2**30:.2f} too small for Qwen3.5 dense arenas + 1 site"
                )
            log.info(
                "libstrix: npu budget %.2f GiB (Qwen3.5 dense): kept %d gate_up, %d gdn, "
                "%d qkv, %d out, %d down (~%.2f GiB est pinned)",
                budget / 2**30,
                len(dense_plan["gateup_layers"]),
                len(dense_plan["gdn_layers"]),
                len(dense_plan["qkv_layers"]),
                len(dense_plan["out_layers"]),
                len(dense_plan["down_layers"]),
                est_bytes / 2**30,
            )

        has_baked = _has_baked_h128(model, dense_plan, use_dense)
        req_had = dense_hadamard_mode(default_mode=1 if has_baked else 0)
        had_mode = npu.resolve_hadamard(req_had, npu.K)
        keep_h128 = had_mode == 1
        dn_had = npu.resolve_hadamard(
            npu.parse_hadamard_mode("STRIX_NPU_QWEN35_DOWN_HADAMARD", default=had_mode),
            npu.K,
        )
        oproj_had = npu.resolve_hadamard(
            npu.parse_hadamard_mode("STRIX_NPU_QWEN35_OPROJ_HADAMARD", default=had_mode),
            npu.K,
        )

        weights = {}
        extra_chunks = None
        if use_dense:
            n_gu = dense_plan["n_gu"]
            n_dn = dense_plan["n_dn"]
            n_out = dense_plan["n_out"]
            for idx in dense_plan["gdn_layers"]:
                layer = model.layers[idx]
                weights[idx] = lambda layer=layer, kh=keep_h128: _weight(layer, keep_h128=kh)
            for idx in dense_plan["qkv_layers"]:
                layer = model.layers[idx]
                weights[idx] = lambda layer=layer, kh=keep_h128: _module_npu_weight(
                    layer.self_attn.qkv_proj, keep_h128=kh
                )
            for idx, _n_total, _kind in dense_plan["gateup_layers"]:
                layer = model.layers[idx]
                weights[_GATEUP_ID + idx] = lambda layer=layer, n_gu=n_gu, kh=keep_h128: _gateup_npu_weight(
                    layer.mlp.gate_up_proj, n_gu, keep_h128=kh
                )
            if not _HALF_RUNTIMES and (dense_plan["down_layers"] or dense_plan["out_layers"]):
                def _extra_chunk_stream():
                    dn_keep = dn_had == 1
                    for idx, _nt, k_in, _kind, n_chunks, pad_k in dense_plan["down_layers"]:
                        w_full = _gateup_npu_weight(
                            model.layers[idx].mlp.down_proj, n_dn, keep_h128=dn_keep
                        )
                        if isinstance(w_full, tuple):
                            c_t, s_t = w_full
                            if c_t.dtype == torch.uint8:
                                w_full = npu.dequant_w8_rows(c_t, s_t, 0)
                            else:
                                w_full = (c_t.to(torch.float32) * s_t.to(torch.float32).unsqueeze(1)).to(torch.bfloat16)
                        if pad_k > 0:
                            w_full = F.pad(w_full, (0, pad_k))
                        w_cols = int(w_full.shape[1])
                        for c in range(n_chunks):
                            lo = c * npu.K
                            hi = min(w_cols, lo + npu.K)
                            sub = w_full[:, lo:hi].contiguous()
                            if dn_had >= 2:
                                sub = npu.rotate_bf16(sub, dn_had)
                            yield _DOWN_ID + idx * _MAX_DN_CHUNKS + c, npu.GDN_IN, sub
                    for idx, mod, _nt, k_in, _kind, n_chunks, pad_k in dense_plan["out_layers"]:
                        is_attn = getattr(model.layers[idx], "layer_type", "") != "linear_attention"
                        site_had = oproj_had if is_attn else had_mode
                        w_full = _gateup_npu_weight(mod, n_out, keep_h128=(site_had == 1))
                        if isinstance(w_full, tuple):
                            c_t, s_t = w_full
                            if c_t.dtype == torch.uint8:
                                w_full = npu.dequant_w8_rows(c_t, s_t, 0)
                            else:
                                w_full = (c_t.to(torch.float32) * s_t.to(torch.float32).unsqueeze(1)).to(torch.bfloat16)
                        if pad_k > 0:
                            w_full = F.pad(w_full, (0, pad_k))
                        w_cols = int(w_full.shape[1])
                        for c in range(n_chunks):
                            lo = c * npu.K
                            hi = min(w_cols, lo + npu.K)
                            sub = w_full[:, lo:hi].contiguous()
                            if site_had >= 2:
                                sub = npu.rotate_bf16(sub, site_had)
                            yield _OUT_ID + idx * _MAX_OUT_CHUNKS + c, npu.GDN_IN, sub

                extra_chunks = _extra_chunk_stream
        else:
            gdn_indices = [
                idx for idx, layer in enumerate(model.layers)
                if idx != 0 and _weight_supported(layer)
            ]
            if budget is not None and gdn_indices:
                cands = []
                sample_k = npu.K
                for idx in gdn_indices:
                    mods = _layer_modules(model.layers[idx])
                    s0, s1 = _module_spec(mods[0]), _module_spec(mods[1])
                    n_live = int(s0[0]) + int(s1[0])
                    k_in = int(s0[1])
                    sample_k = npu.K if k_in == 2 * npu.K else k_in
                    ks = (npu.K, npu.K) if k_in == 2 * npu.K else (k_in,)
                    cands.append(
                        npu.NpuSiteCandidate(
                            site_id=f"gdn:{idx}",
                            group="in_proj",
                            layer_idx=idx,
                            pinned_bytes=npu.estimate_panel_bytes(n_live, ks),
                            flops=2.0 * float(n_live) * float(k_in),
                            priority=npu.SITE_PRIORITY["in_proj"],
                        )
                    )
                est_banks = 4 if (cands and _module_spec(_layer_modules(model.layers[gdn_indices[0]])[0])[1] == 2 * npu.K) else 2
                arena_est = npu.estimate_arena_bytes(_ROWS_MAX, sample_k, est_banks, (npu.GDN_IN,))
                kept, est_bytes = npu.select_sites_under_budget(cands, budget, arena_bytes=arena_est)
                kept_ids = {c.site_id for c in kept}
                before_n = len(gdn_indices)
                gdn_indices = [idx for idx in gdn_indices if f"gdn:{idx}" in kept_ids]
                if not gdn_indices:
                    raise RuntimeError(
                        f"STRIX_NPU_BUDGET_GB={budget / 2**30:.2f} too small for Qwen3.5 arenas + 1 layer"
                    )
                log.info(
                    "libstrix: npu budget %.2f GiB (Qwen3.5): kept %d/%d GDN layers (~%.2f GiB est pinned)",
                    budget / 2**30, len(gdn_indices), before_n, est_bytes / 2**30,
                )
            for idx in gdn_indices:
                layer = model.layers[idx]
                weights[idx] = lambda layer=layer, kh=keep_h128: _weight(layer, keep_h128=kh)
        if not weights:
            raise RuntimeError("no supported GDN projection weights")
        runtimes = open_runtimes(weights, hadamard=had_mode, extra_chunks=extra_chunks)
        pinned = sum(rt.pinned_bytes for rt in runtimes)
        npu.reserve_for_kv_sizing(pinned)
        if use_dense:
            n_gu = dense_plan["n_gu"]
            n_dn = dense_plan["n_dn"]
            n_out = dense_plan["n_out"]
            in_layers = set(dense_plan["gdn_layers"]) | set(dense_plan["qkv_layers"])
            _State.layers = in_layers
            _State.qkv_layers = set(dense_plan["qkv_layers"])
            _State.gateup_layers = {
                idx: (
                    n_total,
                    kind,
                    model.layers[idx].mlp.gate_up_proj.weight.detach()[n_gu:] if kind == "bf16" else None,
                )
                for idx, n_total, kind in dense_plan["gateup_layers"]
            }
            _State.gateup_cols = n_gu
            if not _HALF_RUNTIMES:
                _State.down_layers = {
                    idx: (
                        n_total,
                        k_in,
                        kind,
                        n_chunks,
                        pad_k,
                        model.layers[idx].mlp.down_proj.weight.detach()[n_dn:] if kind == "bf16" else None,
                    )
                    for idx, n_total, k_in, kind, n_chunks, pad_k in dense_plan["down_layers"]
                }
                _State.down_cols = n_dn if _State.down_layers else 0
                _State.out_layers = {
                    idx: (
                        mod,
                        n_total,
                        k_in,
                        kind,
                        n_chunks,
                        pad_k,
                        mod.weight.detach()[n_out:] if kind == "bf16" else None,
                    )
                    for idx, mod, n_total, k_in, kind, n_chunks, pad_k in dense_plan["out_layers"]
                }
                _State.out_cols = n_out if _State.out_layers else 0
                need_pad = any(v[4] > 0 for v in _State.down_layers.values()) or any(
                    v[5] > 0 for v in _State.out_layers.values()
                )
                if need_pad:
                    _State.pad_buf = torch.zeros((_ROWS_MAX, npu.K), dtype=torch.bfloat16, device="cuda")
                else:
                    _State.pad_buf = None
            else:
                _State.down_layers = {}
                _State.down_cols = 0
                _State.out_layers = {}
                _State.out_cols = 0
                _State.pad_buf = None
            _State.fused_ok = npu.fused_epilogue() and hasattr(torch.ops.strix, "npu_chain_epilogue_fused")
            _State.side_stream = torch.cuda.Stream(priority=-1)
            _State.dense_mlp_active = True
            _State.wake_layer = min(in_layers) if in_layers else (_GATEUP_ID + dense_plan["gateup_layers"][0][0])
        else:
            _reset_dense_state()
            _State.layers = set(weights)
            _State.wake_layer = min(weights)
        _State.hadamard = had_mode
        _State.down_hadamard = dn_had
        _State.oproj_hadamard = oproj_had
        _State.shared_h128 = had_mode == 1 and has_baked
        _State.k = runtimes[0].k
        _State.wake_x = torch.zeros((_SIZES[0], _State.k), dtype=torch.bfloat16, device="cuda")
        _State.runtimes = runtimes
        chunks = 2 if (len(runtimes) == 2 or runtimes[0].banks >= 4) else 1
        mode_desc = (f"one runtime (K={_State.k})" if chunks == 1
                     else f"two K halves on {'two runtimes' if len(runtimes) == 2 else 'one runtime'}")
        rot_desc = "shared-h128" if _State.shared_h128 else f"had={had_mode}"
        if use_dense:
            extra_desc = ""
            if _State.down_layers:
                extra_desc += f" + {len(_State.down_layers)} down ({_State.down_cols} cols, had={dn_had})"
            if _State.out_layers:
                extra_desc += f" + {len(_State.out_layers)} out/o_proj ({_State.out_cols} cols, oproj_had={oproj_had})"
            log.info(
                "libstrix: npu prefill on (Qwen3.5 dense): %d GDN + %d full-attn qkv + %d gate_up "
                "(%d cols, gu_chunk=%d, from %d tokens)%s, %s, two banks of <= %d rows from %d tokens, %s, %.2f GiB pinned",
                len(dense_plan["gdn_layers"]), len(dense_plan["qkv_layers"]),
                len(dense_plan["gateup_layers"]), _State.gateup_cols, int(_GU_CHUNK),
                _DENSE_MLP_MIN_TOKENS, extra_desc, mode_desc, _ROWS_MAX, _MIN_TOKENS, rot_desc,
                pinned / 2**30,
            )
        else:
            log.info(
                "libstrix: npu prefill on (Qwen3.5): %d GDN layers, %s, two banks of <= %d rows, "
                "from %d tokens, %s, %.2f GiB pinned",
                len(weights), mode_desc, _ROWS_MAX, _MIN_TOKENS, rot_desc, pinned / 2**30,
            )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        _reset_dense_state()
        # Nothing of a failed open stays pinned, and no group of a runtime that
        # is gone outlives it.
        npu.close_quietly(*runtimes)
        _State.groups.clear()
        import traceback
        if os.environ.get("STRIX_NPU_DEBUG", "") not in ("", "0"):
            _logger().warning("libstrix: npu prefill off: %s\n%s", e, traceback.format_exc())
        else:
            _logger().warning("libstrix: npu prefill off: %s", e)
    return _State.runtimes


def _slice_w(w, half: int, k_chunk: int, hadamard: int = 0):
    lo, hi = half * k_chunk, (half + 1) * k_chunk
    if isinstance(w, tuple):
        codes, scales = w
        sub = (codes[:, lo:hi].contiguous(), scales)
    else:
        sub = w[:, lo:hi].contiguous()
    return npu.rotate_weight(sub, 2) if hadamard >= 2 else sub


def open_runtimes(
    weights: dict,
    pci: str | None = None,
    half_runtimes: bool | None = None,
    *,
    hadamard: int = 0,
    extra_chunks=None,
) -> list:
    """Opens the NPU runtime(s) for `weights` = {layer index: weight or fn}.
    For K = 2*npu.K (Qwen3.8-27B): one runtime with four banks or one runtime per
    half with two banks (`half_runtimes`). For single-chunk K (e.g. 2048 on MoE):
    one runtime with two banks at native `k`."""
    pci = pci or npu.pci()
    first = next(iter(weights.values()))
    w0 = first() if callable(first) else first
    k_total = (w0[0] if isinstance(w0, tuple) else w0).shape[1]
    two_chunk = k_total == 2 * npu.K
    split = (_HALF_RUNTIMES if half_runtimes is None else half_runtimes) if two_chunk else False
    runtimes = []

    def entries(half: int):
        for i, (idx, w) in enumerate(weights.items()):
            w_cur = w0 if (half == 0 and i == 0) else (w() if callable(w) else w)
            if two_chunk:
                yield idx, npu.GDN_IN, _slice_w(w_cur, half, npu.K, hadamard)
            else:
                yield idx, npu.GDN_IN, (npu.rotate_weight(w_cur, 2) if hadamard >= 2 else w_cur)

    def both():
        for i, (idx, w) in enumerate(weights.items()):
            w_cur = w0 if i == 0 else (w() if callable(w) else w)
            for half in (0, 1):
                yield idx + half * _HALF1, npu.GDN_IN, _slice_w(w_cur, half, npu.K, hadamard)
        if extra_chunks is not None:
            yield from extra_chunks()

    try:
        if not two_chunk:
            runtimes.append(
                npu.NpuRuntime.open(
                    _ROWS_MAX, entries(0), pci, banks=2, keepalive_ms=_KEEPALIVE_MS, k=k_total
                )
            )
        elif split:
            for half in (0, 1):
                runtimes.append(
                    npu.NpuRuntime.open(_ROWS_MAX, entries(half), pci, banks=2, keepalive_ms=_KEEPALIVE_MS)
                )
        else:
            runtimes.append(
                npu.NpuRuntime.open(_ROWS_MAX, both(), pci, banks=4, keepalive_ms=_KEEPALIVE_MS)
            )
        _State.k = runtimes[0].k
        _State.layers = set(weights)
        _warm(_halves(runtimes))
    except BaseException:
        npu.close_quietly(*runtimes)
        raise
    return runtimes


def _halves(runtimes: list | None = None) -> tuple:
    """Per K chunk: (runtime, layer-id offset, bank stride, bank offset); the
    chunk's runtime bank for bank b is b * stride + offset."""
    rts = _State.runtimes if runtimes is None else runtimes
    if len(rts) == 1:
        if rts[0].banks < 4:
            return ((rts[0], 0, 1, 0),)
        return ((rts[0], 0, 2, 0), (rts[0], _HALF1, 2, 1))
    return ((rts[0], 0, 1, 0), (rts[1], 0, 1, 0))


def _group(runtimes: list | None = None):
    """The NpuGroup of `runtimes` (default the open ones): one chunk or one per K half."""
    rts = _State.runtimes if runtimes is None else runtimes
    halves = _halves(rts)
    key = (tuple(id(rt) for rt in rts), len(halves))
    got = _State.groups.get(key)
    if got is None:
        k_offs = [0] if len(halves) == 1 else [0, npu.K]
        group = torch.classes.strix.NpuGroup(
            [h[0].c_rt for h in halves], [h[1] for h in halves], [h[2] for h in halves], [h[3] for h in halves],
            k_offs, "vllm.strix_vllm.models.qwen3_5.npu", True, False,
        )
        group.set_fused(npu.fused_epilogue(), False)
        got = _State.groups[key] = (list(rts), group)
    return got[1]


def _warm(halves: tuple) -> None:
    """Runs every row-count program once on both banks of each half, so their
    hardware contexts exist before a request (a variant's first chain takes
    ~180 ms)."""
    rts = list(dict.fromkeys(h[0] for h in halves))
    _group(rts).warm_rows_bank(list(_SIZES), min(_State.layers))


def _kick_on(rt, layer: int, x: torch.Tensor, bank: int) -> int:
    """rt.kick, counting kicks that go to another runtime than the last one."""
    c = next(i for i, h in enumerate(_halves()) if h[0] is rt)
    return _group().kick_chunk(c, layer, npu.GDN_IN, x, bank)


def _retire_chunks(seqs, bank: int) -> None:
    """Waits out and retires the chains of `seqs` (one per K chunk) on `bank`.

    A step that raised before its assemble would leave them in flight, and the
    next kick of the bank must not reuse the arena under them; a chain that
    already failed raises through `wait` and is not retired twice."""
    for (rt, _off, stride, boff), seq in zip(_halves(), seqs):
        b = bank * stride + boff
        try:
            rt.wait(seq, b)
            rt.retire(seq, b)
        except RuntimeError:
            pass


def _runtime_switches() -> int:
    """Kicks on another runtime than the kick before (process-wide)."""
    return strix._C.npu_qwen_runtime_switches()


def _rows(k: int) -> int:
    return strix._C.npu_qwen_rows(k, list(_SIZES), _GPU_ONLY)


def _split(n: int) -> int:
    """Bank A's token count: the split that covers the most rows on the NPU
    (both banks rounded to programs the NPU has), the more balanced one on
    ties. The served engine chunks prefill at sizes that do not halve
    cleanly (a 8,192-token budget chunks at 8,080); a plain half-split
    leaves one bank too big for its program and the other too small to hide
    its chain."""
    return strix._C.npu_qwen_split35(n, list(_SIZES), _GPU_ONLY)


def _kick(x: torch.Tensor, layer_idx: int, bank: int) -> tuple:
    """Two chains over x's K halves, each with its own per-row activation scale
    (kept per runtime bank until the retire); returns the two sequence
    numbers."""
    return tuple(_group().kick(layer_idx, npu.GDN_IN, x, bank))


def _kick_had(x: torch.Tensor, layer_idx: int, bank: int, *, x_is_h128: bool = False) -> tuple:
    """Kick `x` to NPU, rotating when `_State.hadamard` differs from `x`'s space."""
    had = _State.hadamard
    if had <= 0 or (had == 1 and x_is_h128):
        return _kick(x, layer_idx, bank)
    if had == 1:
        return _kick(npu.rotate_bf16(x, 1), layer_idx, bank)
    # had >= 2 (rht2_bf16): rotate each K-chunk independently.
    halves = _halves()
    if len(halves) == 1:
        return _kick(npu.rotate_bf16(x, had), layer_idx, bank)
    x0 = npu.rotate_bf16(x[:, : npu.K], had)
    x1 = npu.rotate_bf16(x[:, npu.K :], had)
    return _kick(torch.cat([x0, x1], dim=1), layer_idx, bank)


def _assemble(ws: tuple, x: torch.Tensor, k: int, seqs: tuple, bank: int) -> tuple:
    """[in_proj_qkvz | in_proj_ba] for x: rows < k from the two NPU halves (half
    0's epilogue writes bf16, half 1's adds its fp32 values and rounds once), the
    rest computed by the GPU straight into the result."""
    return tuple(_group().assemble_q35(list(ws), x, k, list(seqs), bank))


def _assemble_layer(
    layer,
    x: torch.Tensor,
    k: int,
    seqs: tuple,
    bank: int,
    *,
    x_is_h128: bool = False,
) -> tuple:
    """NPU rows [:k] + GPU tail rows [k:], supporting both bf16 and quantized modules
    for GDN [in_proj_qkvz, in_proj_ba] and full-attn [qkv_proj]."""
    if getattr(layer, "layer_type", "") == "linear_attention":
        mods = (layer.linear_attn.in_proj_qkvz, layer.linear_attn.in_proj_ba)
    else:
        mods = (layer.self_attn.qkv_proj,)
    ws = tuple(getattr(m, "weight", None) for m in mods)
    if not x_is_h128 and all(
        w is not None
        and w.dtype == torch.bfloat16
        and w.numel() > 0
        and not getattr(m, "_strix_w8_dropped", False)
        for m, w in zip(mods, ws)
    ):
        return _assemble(ws, x, k, seqs, bank)
    m = x.shape[0]
    outs = [
        torch.empty((m, _module_spec(mod)[0]), dtype=x.dtype, device=x.device)
        for mod in mods
    ]
    if k < m:
        tail_x = x[k:]
        tail_unrot = None
        for out, mod in zip(outs, mods):
            if x_is_h128:
                if q35_ov._can_prerotate(mod):
                    r = mod.quant_method.apply_prerotated(mod, tail_x, None)
                    out[k:].copy_(r)
                    continue
                if tail_unrot is None:
                    tail_unrot = npu.rotate_bf16(tail_x, 1)
                r = mod(tail_unrot)
            else:
                r = mod(tail_x)
            out[k:].copy_(r[0] if isinstance(r, tuple) else r)
    return tuple(_group().assemble_q35_into(k, list(seqs), bank, outs))


_Given = npu.Given


def _mixer(layer, normed, positions, given):
    if layer.layer_type == "linear_attention":
        m = layer.linear_attn
        if given is None:
            return m(hidden_states=normed)
        qkvz, ba = m.in_proj_qkvz, m.in_proj_ba
        m.in_proj_qkvz, m.in_proj_ba = _Given(), _Given()
        m.in_proj_qkvz.out, m.in_proj_ba.out = given
        try:
            return m(hidden_states=normed)
        finally:
            m.in_proj_qkvz, m.in_proj_ba = qkvz, ba
    a = layer.self_attn
    if given is not None and getattr(layer, "_strix_h128_oproj", False):
        return q35_ov._run_attn_fused(
            a, positions, normed, False, True, given_qkv=given[0]
        )
    if given is None:
        return a(hidden_states=normed, positions=positions)
    qkv = a.qkv_proj
    a.qkv_proj = _Given()
    a.qkv_proj.out = given[0]
    try:
        return a(hidden_states=normed, positions=positions)
    finally:
        a.qkv_proj = qkv


def _scale(layer, x, kind: str):
    """The layer's optional post-attn / post-FFN scale."""
    if not getattr(layer, "layer_scale", False):
        return x
    s = getattr(layer, f"{kind}_layer_scale").to(x.dtype)
    return x * (s[0] + 1 if x.dim() == 2 else s + 1)


def _head_fn(layer, hidden, residual):
    """The next layer's input norm (the projection's input)."""
    if residual is None:
        return layer.input_layernorm(hidden), hidden
    return layer.input_layernorm(hidden, residual)


def _tail_fn(layer, hidden, residual):
    """The layer's dense tail: mixer scale, post-attention norm, MLP, FFN scale."""
    hidden = _scale(layer, hidden, "attn")
    hidden, residual = layer.post_attention_layernorm(hidden, residual)
    hidden = _scale(layer, layer.mlp(hidden), "ffn")
    return hidden, residual


def _norm(mod, x, residual):
    """GemmaRMSNorm.forward_native with the IR op unwrapped: vLLM's own compile
    lowers opaque `vllm_ir::*` op nodes through VllmIRLoweringPass, which a plain
    torch.compile does not run, so the op is called through `_inner_call` (the
    dispatch + implementation body) to give Dynamo the traceable native body."""
    from vllm import ir

    w = mod.weight.float() + 1.0
    if residual is None:
        return ir.ops.rms_norm._inner_call(x, w, mod.variance_epsilon), x
    return ir.ops.fused_add_rms_norm._inner_call(x, residual, w, mod.variance_epsilon)


def _compiled_tail_fn(layer, hidden, residual):
    hidden = _scale(layer, hidden, "attn")
    hidden, residual = _norm(layer.post_attention_layernorm, hidden, residual)
    mlp = layer.mlp
    gate_up, _ = mlp.gate_up_proj(hidden)
    act = mlp.act_fn.forward_native(gate_up)
    out, _ = mlp.down_proj(act)
    return _scale(layer, out, "ffn"), residual


def _compiled_head_fn(layer, hidden, residual):
    return _norm(layer.input_layernorm, hidden, residual)


_head = torch.compile(_compiled_head_fn, dynamic=False) if _COMPILE else _head_fn
_tail = torch.compile(_compiled_tail_fn, dynamic=False) if _COMPILE else _tail_fn


def _pick_dense_prog(rows: int) -> int:
    for s in _SIZES:
        if rows <= s:
            return int(s)
    return int(_ROWS_MAX)


def _norm_h128_ok(ln, x: torch.Tensor, residual: torch.Tensor | None) -> bool:
    if (
        not _State.shared_h128
        or disabled(norm_mod.NAME)
        or not hasattr(torch.ops.strix, "gemma_rmsnorm_bf16")
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.dim() != 2
        or getattr(ln, "reduce_inputs", False)
        or not norm_mod.takes(x, ln.weight)
    ):
        return False
    if residual is not None:
        return (
            residual.shape == x.shape
            and residual.dtype == x.dtype
            and residual.stride(1) == 1
            and residual.stride(0) % 8 == 0
            and residual.data_ptr() % 16 == 0
        )
    return True


def _dense_silu_mul(mlp, gate_up: torch.Tensor, *, hadamard128: bool = False) -> torch.Tensor:
    from strix_vllm.models.flint import ops as flint_ops

    if (
        not disabled("flint_silu_mul")
        and hasattr(torch.ops.strix, "flint_silu_and_mul_bf16")
        and flint_ops.takes_silu_mul(gate_up)
    ):
        act = torch.empty((gate_up.shape[0], gate_up.shape[1] // 2), dtype=gate_up.dtype, device=gate_up.device)
        torch.ops.strix.flint_silu_and_mul_bf16(act, gate_up, hadamard128)
        return act
    return mlp.act_fn(gate_up)


def _abort_bank(rt: npu.NpuRuntime, seq: int, bank: int, *, waited: bool = False) -> None:
    try:
        if not waited:
            rt.wait(seq, bank)
        rt.retire(seq, bank)
    except Exception:  # noqa: BLE001
        pass


def _finish_k_wave(
    rt: npu.NpuRuntime,
    lid_start: int,
    kicked: list[tuple[int, int]],
    out_buf: torch.Tensor,
    rows: int,
    n_out: int,
    prog: int,
    *,
    accumulate: bool = False,
) -> None:
    waited: set[int] = set()
    try:
        info = rt.info(npu.GDN_IN, prog)
        c_ptrs, c_lens, pitches, shifts, a_scales, b_scales = [], [], [], [], [], []
        for idx_c, (seq, bank) in enumerate(kicked):
            rt.wait(seq, bank)
            waited.add(bank)
            cp, cl = rt.c[bank][npu.GDN_IN]
            c_ptrs.append(cp)
            c_lens.append(cl)
            pitches.append(info.pitch)
            shifts.append(rt.shift_of(lid_start + idx_c, npu.GDN_IN))
            a_scales.append(rt.a_scale[bank])
            b_scales.append(rt.b_scale[(lid_start + idx_c, npu.GDN_IN)])
        if _State.fused_ok and not rt.diag_active() and len(kicked) > 1:
            tiles = [0, rows, n_out, 0, 1 if accumulate else 0, 0, len(kicked)]
            torch.ops.strix.npu_chain_epilogue_fused(
                c_ptrs, c_lens, pitches, shifts, a_scales, b_scales, [out_buf], tiles, 0.0
            )
        else:
            for idx_c, (seq, bank) in enumerate(kicked):
                rt.result_into(
                    seq,
                    [(out_buf, 0, n_out)],
                    bank,
                    accumulate=(accumulate or idx_c > 0),
                    wait=False,
                )
    except BaseException:
        for seq, bank in kicked:
            _abort_bank(rt, seq, bank, waited=(bank in waited))
        raise
    for seq, bank in kicked:
        rt.retire(seq, bank)


def _run_dense_colsplit_npu(
    mod,
    x: torch.Tensor,
    *,
    lid_base: int,
    n_total: int,
    k_in: int,
    kind: str,
    n_npu: int,
    n_chunks: int,
    pad_k: int,
    cached_w: torch.Tensor | None,
    bank_ids: tuple[int, ...],
    prog: int,
    site_had: int,
    x_is_h128: bool,
) -> torch.Tensor:
    """Multi-wave K-chunked column-split linear (`out[:, :n_npu]` on NPU via
    `bank_ids` on `side_stream`, `out[:, n_npu:]` on GPU interleaved per wave)."""
    rt = _State.runtimes[0]
    side = _State.side_stream
    rows = int(x.shape[0])
    k_npu = (min(rows, prog) // npu.ROW_GRANULARITY) * npu.ROW_GRANULARITY
    if k_npu <= 0 or not bank_ids:
        if x_is_h128 and q35_ov._can_prerotate(mod):
            return mod.quant_method.apply_prerotated(mod, x, None)
        x_fb = npu.rotate_bf16(x, 1) if x_is_h128 else x
        r = mod(x_fb)
        return r[0] if isinstance(r, tuple) else r

    baked = bool(getattr(mod, "_strix_hadamard128", False))
    # Shared H128 when both NPU and GPU operate in H128 space!
    if baked and site_had == 1 and not x_is_h128:
        x = npu.rotate_bf16(x, 1)
        x_is_h128 = True
    keep_h128_gpu = x_is_h128 and baked
    need_npu_rot = site_had > 0 and not (site_had == 1 and x_is_h128)
    # If x is in H128 space but site_had != 1 (e.g. rht2 override), un-rotate once for NPU!
    x_npu_src = npu.rotate_bf16(x[:k_npu], 1) if (x_is_h128 and site_had != 1) else x[:k_npu]

    out = torch.empty((rows, n_total), dtype=x.dtype, device=x.device)
    cur = torch.cuda.current_stream()
    x_npu_src.record_stream(side)
    out.record_stream(side)

    nb = len(bank_ids)
    n_waves = (n_chunks + nb - 1) // nb
    strided_ok = (
        x_npu_src.stride(1) == 1
        and x_npu_src.stride(0) % 8 == 0
        and (x_npu_src.data_ptr() & 7) == 0
    )

    # Dequantize GPU weight slice [n_npu:n_total, k_in] inside wave 0 AFTER
    # kicking NPU wave 0 so GPU dequant overlaps with the NPU kick!
    w_gpu = None

    ev_done = torch.cuda.Event()
    for w_idx in range(n_waves):
        c0 = w_idx * nb
        c1 = min(n_chunks, c0 + nb)
        ev_start = torch.cuda.Event()
        ev_start.record(cur)

        kicked: list[tuple[int, int]] = []
        with torch.cuda.stream(side):
            side.wait_event(ev_start)
            try:
                for i_b, c in enumerate(range(c0, c1)):
                    bank = bank_ids[i_b]
                    lo = c * npu.K
                    hi = min(k_in, lo + npu.K)
                    rem = hi - lo
                    if rem < npu.K and not npu.valid_k(rem):
                        pb = _State.pad_buf[:k_npu]
                        pb[:, :rem].copy_(x_npu_src[:, lo:hi])
                        pb[:, rem:].zero_()
                        xc = pb
                    elif strided_ok and not need_npu_rot:
                        xc = x_npu_src[:, lo:hi]
                    else:
                        xc = x_npu_src[:, lo:hi].contiguous()
                    if need_npu_rot:
                        xc = npu.rotate_bf16(xc, site_had)
                    seq = rt.kick(lid_base + c, npu.GDN_IN, xc, bank, prog)
                    kicked.append((seq, bank))
            except BaseException:
                for seq, bank in kicked:
                    _abort_bank(rt, seq, bank, waited=False)
                raise

        try:
            if w_gpu is None:
                w_gpu = _dense_gpu_weight(mod, kind, n_npu, cached_w, keep_h128=keep_h128_gpu)
            if n_waves == 1:
                torch.mm(x, w_gpu.t(), out=out[:, n_npu:])
            else:
                # Partition GPU K across waves to match NPU chunk boundaries cleanly.
                g_lo = c0 * npu.K
                g_hi = k_in if w_idx == n_waves - 1 else min(k_in, c1 * npu.K)
                if g_lo < g_hi:
                    if w_idx == 0:
                        torch.mm(x[:, g_lo:g_hi], w_gpu[:, g_lo:g_hi].t(), out=out[:, n_npu:])
                    else:
                        torch.addmm(
                            out[:, n_npu:],
                            x[:, g_lo:g_hi],
                            w_gpu[:, g_lo:g_hi].t(),
                            out=out[:, n_npu:],
                        )
            if w_idx == n_waves - 1 and k_npu < rows:
                if kind == "bf16":
                    torch.mm(x[k_npu:], mod.weight[:n_npu].t(), out=out[k_npu:, :n_npu])
                elif keep_h128_gpu and q35_ov._can_prerotate(mod):
                    t_tail = mod.quant_method.apply_prerotated(mod, x[k_npu:], None)
                    out[k_npu:, :n_npu].copy_(t_tail[:, :n_npu])
                else:
                    x_tail = npu.rotate_bf16(x[k_npu:], 1) if x_is_h128 else x[k_npu:]
                    r_tail = mod(x_tail)
                    t_tail = r_tail[0] if isinstance(r_tail, tuple) else r_tail
                    out[k_npu:, :n_npu].copy_(t_tail[:, :n_npu])
        except BaseException:
            with torch.cuda.stream(side):
                for seq, bank in kicked:
                    _abort_bank(rt, seq, bank, waited=False)
                ev_done.record(side)
            cur.wait_event(ev_done)
            raise

        with torch.cuda.stream(side):
            _finish_k_wave(
                rt,
                lid_base + c0,
                kicked,
                out[:k_npu, :n_npu],
                k_npu,
                n_npu,
                prog,
                accumulate=(w_idx > 0),
            )
            if w_idx == n_waves - 1:
                ev_done.record(side)
    cur.wait_event(ev_done)
    return out


class _CaptureOutProj(torch.nn.Module):
    """Zero-cost stand-in to intercept GDN `out_proj` / attention `o_proj` input."""

    def __init__(self) -> None:
        super().__init__()
        self.captured: torch.Tensor | None = None

    def forward(self, x):
        self.captured = x
        t = x if isinstance(x, torch.Tensor) else x.data
        return t.new_empty((0,)), None


def _pick_unsplit_in_rows(rows: int) -> int:
    """Pick NPU row count for 2k unsplit row-split in_proj (largest warmed size <= rows//2)."""
    half = rows // 2
    best = 0
    for s in _SIZES:
        if s <= half:
            best = int(s)
    return best


def _run_unsplit_in_npu(layer, h_in: torch.Tensor, *, x_is_h128: bool) -> tuple[torch.Tensor, ...] | None:
    """Row-split `in_proj_qkvz+ba` or `qkv_proj` in `forward_dense_unsplit`:
    NPU computes rows [:k_in] on banks (0, 1) on `side_stream`, GPU computes
    rows [k_in:] concurrently on `cur` stream."""
    lidx = getattr(layer, "layer_idx", -1)
    if (
        not _UNSPLIT_IN_SPLIT
        or _GPU_ONLY
        or lidx not in _State.layers
        or _State.side_stream is None
        or _State.runtimes is None
    ):
        return None
    rows = int(h_in.shape[0])
    k_in = _pick_unsplit_in_rows(rows)
    if k_in <= 0 or k_in >= rows:
        return None

    if layer.layer_type == "linear_attention":
        mods = (layer.linear_attn.in_proj_qkvz, layer.linear_attn.in_proj_ba)
        w_ba_rot = getattr(layer, "_strix_h128_w_ba", None) if x_is_h128 else None
    else:
        mods = (layer.self_attn.qkv_proj,)
        w_ba_rot = None

    outs = [
        torch.empty((rows, _module_spec(mod)[0]), dtype=h_in.dtype, device=h_in.device)
        for mod in mods
    ]
    side = _State.side_stream
    cur = torch.cuda.current_stream()
    had = _State.hadamard
    need_npu_rot = had > 0 and not (had == 1 and x_is_h128)
    strided_ok = (
        h_in.stride(1) == 1
        and h_in.stride(0) % 8 == 0
        and (h_in.data_ptr() & 7) == 0
    )
    if strided_ok and not need_npu_rot:
        x0 = h_in[:k_in, : npu.K]
        x1 = h_in[:k_in, npu.K :]
        h_in.record_stream(side)
    else:
        x0 = h_in[:k_in, : npu.K].contiguous()
        x1 = h_in[:k_in, npu.K :].contiguous()
        x0.record_stream(side)
        x1.record_stream(side)
    for o in outs:
        o.record_stream(side)

    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()
    ev_start.record(cur)

    halves = _halves()
    seqs: list[int] = []
    with torch.cuda.stream(side):
        side.wait_event(ev_start)
        try:
            for c, (rt, loff, _stride, boff) in enumerate(halves):
                xc = x0 if c == 0 else x1
                if need_npu_rot:
                    xc = npu.rotate_bf16(xc, had)
                seqs.append(rt.kick(lidx + loff, npu.GDN_IN, xc, boff, k_in))
        except BaseException:
            for c, seq in enumerate(seqs):
                rt, _loff, _stride, boff = halves[c]
                _abort_bank(rt, seq, boff, waited=False)
            raise

    try:
        tail_x = h_in[k_in:]
        tail_unrot = None
        for idx_m, (out, mod) in enumerate(zip(outs, mods)):
            if x_is_h128:
                if q35_ov._can_prerotate(mod):
                    out[k_in:].copy_(mod.quant_method.apply_prerotated(mod, tail_x, None))
                    continue
                if idx_m == 1 and w_ba_rot is not None:
                    torch.mm(tail_x, w_ba_rot.t(), out=out[k_in:])
                    continue
                if tail_unrot is None:
                    tail_unrot = npu.rotate_bf16(tail_x, 1)
                r = mod(tail_unrot)
            else:
                r = mod(tail_x)
            out[k_in:].copy_(r[0] if isinstance(r, tuple) else r)
    except BaseException:
        with torch.cuda.stream(side):
            _retire_chunks(seqs, 0)
            ev_done.record(side)
        cur.wait_event(ev_done)
        raise

    with torch.cuda.stream(side):
        try:
            _group().assemble_q35_into(k_in, seqs, 0, outs)
        except BaseException:
            _retire_chunks(seqs, 0)
            raise
        ev_done.record(side)
    cur.wait_event(ev_done)
    return tuple(outs)


def _run_dense_mlp_npu(
    layer,
    x: torch.Tensor,
    bank: int = 0,
    prog: int | None = None,
    *,
    x_is_h128: bool = False,
    use_4banks: bool = False,
) -> torch.Tensor:
    """Column-split dense MLP gate_up_proj (+ optional down_proj): NPU computes
    [:, :N_gu] on high-priority side stream while GPU computes [:, N_gu:]."""
    lidx = getattr(layer, "layer_idx", -1)
    info = _State.gateup_layers.get(lidx)
    side = _State.side_stream
    if (
        not _State.dense_mlp_active
        or info is None
        or side is None
        or _State.runtimes is None
        or _GPU_ONLY
        or x.dim() != 2
        or x.shape[1] != 2 * npu.K
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or x.shape[0] < _DENSE_MLP_MIN_TOKENS
    ):
        if x_is_h128:
            return q35_ov._run_mlp_fused(
                layer.mlp, x, True, bool(getattr(layer, "_strix_h128_down", False))
            )
        return layer.mlp(x)

    n_total, kind, cached_w = info
    n_gu = _State.gateup_cols
    rows = x.shape[0]
    use_prog = _pick_dense_prog(rows) if prog is None else int(prog)
    k_npu = (min(rows, use_prog) // npu.ROW_GRANULARITY) * npu.ROW_GRANULARITY
    if k_npu <= 0:
        if x_is_h128:
            return q35_ov._run_mlp_fused(
                layer.mlp, x, True, bool(getattr(layer, "_strix_h128_down", False))
            )
        return layer.mlp(x)

    mlp = layer.mlp
    gu_mod = mlp.gate_up_proj
    gu_baked = bool(getattr(gu_mod, "_strix_hadamard128", False))
    keep_h128_gpu = x_is_h128 and gu_baked
    had = _State.hadamard
    need_npu_rot = had > 0 and not (had == 1 and x_is_h128)
    strided_ok = x.stride(1) == 1 and x.stride(0) % 8 == 0 and (x.data_ptr() & 7) == 0

    gate_up = torch.empty((rows, n_total), dtype=x.dtype, device=x.device)
    cur = torch.cuda.current_stream()
    if strided_ok and not need_npu_rot:
        x0 = x[:k_npu, : npu.K]
        x1 = x[:k_npu, npu.K :]
        x.record_stream(side)
    else:
        x0 = x[:k_npu, : npu.K].contiguous()
        x1 = x[:k_npu, npu.K :].contiguous()
        x0.record_stream(side)
        x1.record_stream(side)
    gate_up.record_stream(side)

    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()
    ev_start.record(cur)

    halves = _halves()
    lid_base = _GATEUP_ID + lidx
    seqs: list[int] = []
    with torch.cuda.stream(side):
        side.wait_event(ev_start)
        try:
            for c, (rt, loff, stride, boff) in enumerate(halves):
                xc = x0 if c == 0 else x1
                if need_npu_rot:
                    xc = npu.rotate_bf16(xc, had)
                b = bank * stride + boff
                seqs.append(rt.kick(lid_base + loff, npu.GDN_IN, xc, b, use_prog))
        except BaseException:
            for c, seq in enumerate(seqs):
                rt, _loff, stride, boff = halves[c]
                b = bank * stride + boff
                try:
                    rt.wait(seq, b)
                    rt.retire(seq, b)
                except RuntimeError:
                    pass
            raise

    try:
        w_gpu = _dense_gpu_weight(gu_mod, kind, n_gu, cached_w, keep_h128=keep_h128_gpu)
        if _GU_CHUNK:
            _gpu_2chunk_mm(x, w_gpu, gate_up[:, n_gu:])
        else:
            torch.mm(x, w_gpu.t(), out=gate_up[:, n_gu:])
        if k_npu < rows:
            if kind == "bf16":
                torch.mm(x[k_npu:], gu_mod.weight[:n_gu].t(), out=gate_up[k_npu:, :n_gu])
            elif keep_h128_gpu and q35_ov._can_prerotate(gu_mod):
                t_tail = gu_mod.quant_method.apply_prerotated(gu_mod, x[k_npu:], None)
                gate_up[k_npu:, :n_gu].copy_(t_tail[:, :n_gu])
            else:
                x_tail = npu.rotate_bf16(x[k_npu:], 1) if x_is_h128 else x[k_npu:]
                r_tail = gu_mod(x_tail)
                t_tail = r_tail[0] if isinstance(r_tail, tuple) else r_tail
                gate_up[k_npu:, :n_gu].copy_(t_tail[:, :n_gu])
    except BaseException:
        with torch.cuda.stream(side):
            _retire_chunks(seqs, bank)
            ev_done.record(side)
        cur.wait_event(ev_done)
        raise

    with torch.cuda.stream(side):
        try:
            _group().assemble_q35_into(k_npu, seqs, bank, [gate_up[:, :n_gu]])
        except BaseException:
            _retire_chunks(seqs, bank)
            raise
        ev_done.record(side)
    cur.wait_event(ev_done)

    from strix_vllm.models.flint import ops as flint_ops

    dn_h128 = (
        getattr(layer, "_strix_h128_down", False)
        and not disabled("flint_silu_mul")
        and hasattr(torch.ops.strix, "flint_silu_and_mul_bf16")
        and flint_ops.takes_silu_mul(gate_up)
    )
    act = _dense_silu_mul(mlp, gate_up, hadamard128=dn_h128)
    dn_info = _State.down_layers.get(lidx)
    if dn_info is not None and _State.down_cols > 0 and rows >= _DOWN_MIN_TOKENS:
        dn_n_total, dn_k_in, dn_kind, dn_chunks, dn_pad_k, dn_cached = dn_info
        bank_ids = (0, 1, 2, 3) if use_4banks else (2 * bank, 2 * bank + 1)
        return _run_dense_colsplit_npu(
            mlp.down_proj,
            act,
            lid_base=_DOWN_ID + lidx * _MAX_DN_CHUNKS,
            n_total=dn_n_total,
            k_in=dn_k_in,
            kind=dn_kind,
            n_npu=_State.down_cols,
            n_chunks=dn_chunks,
            pad_k=dn_pad_k,
            cached_w=dn_cached,
            bank_ids=bank_ids,
            prog=use_prog,
            site_had=_State.down_hadamard,
            x_is_h128=dn_h128,
        )
    if dn_h128:
        return mlp.down_proj.quant_method.apply_prerotated(mlp.down_proj, act, None)
    out, _ = mlp.down_proj(act)
    return out


def _mixer_with_out_npu(
    layer,
    normed: torch.Tensor,
    positions: torch.Tensor,
    given,
    *,
    bank_ids: tuple[int, ...],
    prog: int,
) -> torch.Tensor:
    """Run mixer while offloading `out_proj` / `o_proj` [:N_out] onto NPU."""
    lidx = getattr(layer, "layer_idx", -1)
    out_info = _State.out_layers.get(lidx)
    if out_info is None or _State.out_cols <= 0 or _GPU_ONLY or normed.shape[0] < _DENSE_MLP_MIN_TOKENS:
        return _mixer(layer, normed, positions, given)

    mod, n_total, k_in, kind, n_chunks, pad_k, cached_w = out_info
    if layer.layer_type == "linear_attention":
        m = layer.linear_attn
        cap = _CaptureOutProj()
        saved_out = m.out_proj
        saved_in = (m.in_proj_qkvz, m.in_proj_ba) if given is not None else None
        if given is not None:
            m.in_proj_qkvz, m.in_proj_ba = _Given(), _Given()
            m.in_proj_qkvz.out, m.in_proj_ba.out = given
        m.out_proj = cap
        try:
            res = m(hidden_states=normed)
        finally:
            m.out_proj = saved_out
            if saved_in is not None:
                m.in_proj_qkvz, m.in_proj_ba = saved_in
        if cap.captured is None or not isinstance(cap.captured, torch.Tensor):
            return res
        return _run_dense_colsplit_npu(
            mod,
            cap.captured,
            lid_base=_OUT_ID + lidx * _MAX_OUT_CHUNKS,
            n_total=n_total,
            k_in=k_in,
            kind=kind,
            n_npu=_State.out_cols,
            n_chunks=n_chunks,
            pad_k=pad_k,
            cached_w=cached_w,
            bank_ids=bank_ids,
            prog=prog,
            site_had=_State.hadamard,
            x_is_h128=False,
        )

    # Full-attention layer: fuse sigmoid_gate_mul with H128 when oproj_hadamard == 1!
    a = layer.self_attn
    if given is not None:
        qkv = given[0]
    else:
        qkv, _ = a.qkv_proj(normed)
    q, k, v, gate = a._project_qkv_gate(qkv, positions)
    attn_output = a.attn(q, k, v)
    x_is_h128 = False
    if gate is not None:
        from strix_vllm.models.qwen3_5 import qk_norm as qk_norm_mod

        if (
            getattr(a, "use_fused_output_gate", False)
            and qk_norm_mod.takes_gate_mul(attn_output, gate)
            and attn_output.shape[-1] % 128 == 0
        ):
            want_h128 = bool(getattr(layer, "_strix_h128_oproj", False)) and _State.oproj_hadamard == 1
            gated = torch.empty_like(attn_output)
            torch.ops.strix.fused_sigmoid_gate_mul_bf16(gated, attn_output, gate, want_h128)
            attn_output = gated
            x_is_h128 = want_h128
        elif not getattr(a, "use_fused_output_gate", False):
            attn_output = attn_output * torch.sigmoid(gate)
        else:
            from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul

            attn_output, _ = fused_sigmoid_gate_mul(attn_output, gate)
    return _run_dense_colsplit_npu(
        mod,
        attn_output,
        lid_base=_OUT_ID + lidx * _MAX_OUT_CHUNKS,
        n_total=n_total,
        k_in=k_in,
        kind=kind,
        n_npu=_State.out_cols,
        n_chunks=n_chunks,
        pad_k=pad_k,
        cached_w=cached_w,
        bank_ids=bank_ids,
        prog=prog,
        site_had=_State.oproj_hadamard,
        x_is_h128=x_is_h128,
    )


def _layer_body(layer, normed, residual, positions, given, bank: int = 0, mlp_prog: int | None = None):
    """Qwen3NextDecoderLayer.forward after its input_layernorm: the mixer runs
    eagerly (custom ops, the NPU stand-ins, the bank's forward context), the
    dense tail through the (optionally compiled) `_tail` (or column-split dense
    MLP when STRIX_NPU_QWEN35_DENSE_MLP=1), and MoE layers via `_tail_fn`."""
    if _OUT_IN_2BANK and _State.dense_mlp_active and mlp_prog is not None:
        hidden = _mixer_with_out_npu(
            layer, normed, positions, given, bank_ids=(2 * bank, 2 * bank + 1), prog=mlp_prog
        )
    else:
        hidden = _mixer(layer, normed, positions, given)
    if (
        _State.dense_mlp_active
        and getattr(layer, "layer_idx", -1) in _State.gateup_layers
        and normed.shape[0] >= _DENSE_MLP_MIN_TOKENS
    ):
        hidden = _scale(layer, hidden, "attn")
        if (
            getattr(layer, "_strix_h128_mlp_in", False)
            and _norm_h128_ok(layer.post_attention_layernorm, hidden, residual)
        ):
            hidden, residual = q35_ov._run_gemma_norm_h128(
                layer.post_attention_layernorm, hidden, residual
            )
            hidden = _run_dense_mlp_npu(
                layer, hidden, bank=bank, prog=mlp_prog, x_is_h128=True, use_4banks=False
            )
        else:
            hidden, residual = _post_norm(layer, hidden, residual)
            hidden = _run_dense_mlp_npu(
                layer, hidden, bank=bank, prog=mlp_prog, use_4banks=False
            )
        return _scale(layer, hidden, "ffn"), residual
    if not _COMPILE or not hasattr(layer.mlp, "gate_up_proj"):
        return _tail_fn(layer, hidden, residual)
    return _tail(layer, hidden, residual)


def _pre_norm(layer, hidden, residual):
    if hasattr(layer.input_layernorm, "forward_reduced"):
        return layer.input_layernorm.forward_reduced(hidden, residual)
    if residual is None:
        return layer.input_layernorm(hidden), hidden
    return layer.input_layernorm(hidden, residual)


def _post_norm(layer, hidden, residual):
    if hasattr(layer.post_attention_layernorm, "forward_reduced"):
        return layer.post_attention_layernorm.forward_reduced(hidden, residual)
    return layer.post_attention_layernorm(hidden, residual)


def _run_unsplit_mixer(
    layer,
    hidden,
    residual,
    positions,
    *,
    prog: int = 0,
    use_npu_mixer: bool = False,
):
    """Run input_layernorm + mixer on unsplit steps, fusing H128 and optionally
    row-splitting in_proj/qkv_proj + column-splitting out_proj/o_proj on NPU."""
    h128_norm = _norm_h128_ok(layer.input_layernorm, hidden, residual)
    if use_npu_mixer and prog > 0:
        can_h128 = h128_norm and (
            (
                layer.layer_type == "linear_attention"
                and getattr(layer, "_strix_h128_gdn_in", False)
                and getattr(layer, "_strix_h128_w_ba", None) is not None
            )
            or (
                layer.layer_type != "linear_attention"
                and getattr(layer, "_strix_h128_attn_in", False)
            )
        )
        if can_h128:
            h_in, residual = q35_ov._run_gemma_norm_h128(
                layer.input_layernorm, hidden, residual
            )
            given = _run_unsplit_in_npu(layer, h_in, x_is_h128=True)
            if given is not None:
                return _mixer_with_out_npu(
                    layer, h_in, positions, given, bank_ids=(0, 1, 2), prog=prog
                ), residual
            # No row-split in_proj (e.g. rows < 2*min_size): run GPU in_proj + optional NPU out_proj.
            if layer.layer_type == "linear_attention":
                qkvz = layer.linear_attn.in_proj_qkvz.quant_method.apply_prerotated(
                    layer.linear_attn.in_proj_qkvz, h_in, None
                )
                ba = F.linear(h_in, layer._strix_h128_w_ba)
                return _mixer_with_out_npu(
                    layer, h_in, positions, (qkvz, ba), bank_ids=(0, 1, 2), prog=prog
                ), residual
            qkv = layer.self_attn.qkv_proj.quant_method.apply_prerotated(
                layer.self_attn.qkv_proj, h_in, None
            )
            return _mixer_with_out_npu(
                layer, h_in, positions, (qkv,), bank_ids=(0, 1, 2), prog=prog
            ), residual
        normed, residual = _pre_norm(layer, hidden, residual)
        given = _run_unsplit_in_npu(layer, normed, x_is_h128=False)
        return _mixer_with_out_npu(
            layer, normed, positions, given, bank_ids=(0, 1, 2), prog=prog
        ), residual

    if h128_norm:
        if (
            layer.layer_type == "linear_attention"
            and getattr(layer, "_strix_h128_gdn_in", False)
            and getattr(layer, "_strix_h128_w_ba", None) is not None
        ):
            h_in, residual = q35_ov._run_gemma_norm_h128(
                layer.input_layernorm, hidden, residual
            )
            return q35_ov._run_gdn_prerotated(
                layer.linear_attn, h_in, layer._strix_h128_w_ba
            ), residual
        if (
            layer.layer_type != "linear_attention"
            and getattr(layer, "_strix_h128_attn_in", False)
        ):
            h_in, residual = q35_ov._run_gemma_norm_h128(
                layer.input_layernorm, hidden, residual
            )
            return q35_ov._run_attn_fused(
                layer.self_attn,
                positions,
                h_in,
                True,
                bool(getattr(layer, "_strix_h128_oproj", False)),
            ), residual
    normed, residual = _pre_norm(layer, hidden, residual)
    return _mixer(layer, normed, positions, None), residual


def forward_dense_unsplit(model, input_ids, positions, inputs_embeds=None):
    """Unsplit eager Qwen3_5Model.forward for dense H=5120 with row-split
    in_proj/qkv_proj and column-split out_proj/o_proj + gate_up_proj + down_proj."""
    n = int(positions.shape[-1])
    prog = _pick_dense_prog(n)
    stats = _stats_begin() if _STATS else None

    hidden = model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
    residual = None
    aux_layers = set(getattr(model, "aux_hidden_state_layers", ()))
    aux = [hidden.clone()] if 0 in aux_layers else []

    for idx, layer in enumerate(model.layers):
        hidden, residual = _run_unsplit_mixer(
            layer, hidden, residual, positions, prog=prog, use_npu_mixer=True
        )
        hidden = _scale(layer, hidden, "attn")
        if (
            getattr(layer, "_strix_h128_mlp_in", False)
            and _norm_h128_ok(layer.post_attention_layernorm, hidden, residual)
        ):
            mlp_in, residual = q35_ov._run_gemma_norm_h128(
                layer.post_attention_layernorm, hidden, residual
            )
            hidden = _run_dense_mlp_npu(
                layer, mlp_in, bank=0, prog=prog, x_is_h128=True, use_4banks=True
            )
        else:
            mlp_in, residual = _post_norm(layer, hidden, residual)
            hidden = _run_dense_mlp_npu(
                layer, mlp_in, bank=0, prog=prog, use_4banks=True
            )
        hidden = _scale(layer, hidden, "ffn")
        if idx + 1 in aux_layers:
            aux.append(hidden + residual)

    out = model.norm(hidden, residual)[0] if residual is not None else model.norm(hidden)
    torch.cuda.current_stream().synchronize()
    for rt in _State.runtimes:
        try:
            rt.check()
        except RuntimeError as e:
            _State.failed = True
            _reset_dense_state()
            runtimes, _State.runtimes = _State.runtimes, None
            _State.groups.clear()
            npu.close_quietly(*runtimes)
            _logger().error("libstrix: npu prefill off after a failed NPU chain: %s", e)
            raise
    if stats is not None:
        _stats_end(stats, n, 0)
    if aux:
        return out, aux
    return out


def forward(model, input_ids, positions, inputs_embeds=None):
    """Qwen3_5Model.forward for one single-request prefill step, two banks."""
    from vllm.forward_context import override_forward_context

    n = positions.shape[-1]
    a = _split(n)
    rows = (slice(0, a), slice(a, n))
    layers = model.layers

    stats = _stats_begin() if _STATS else None
    rt_a = _State.runtimes[0]
    wake = None
    wake_pending = False
    pre = [None, None]  # (normed input, residual, NPU seqs, NPU rows) per bank
    try:
        wake = _kick_on(rt_a, _State.wake_layer, _State.wake_x[:, : rt_a.k], 0)
        wake_pending = True
        hidden = model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        # The draft's hidden states (DFlash / EAGLE), recorded as Qwen3_5Model.forward
        # does: index 0 the embeddings, index i + 1 the residual stream after layer i.
        aux_layers = set(getattr(model, "aux_hidden_state_layers", ()))
        aux = {0: [hidden.clone()]} if 0 in aux_layers else {}
        # Layer 0 on all rows, with the step's own metadata.
        if _State.dense_mlp_active and 0 in _State.gateup_layers and n >= _DENSE_MLP_MIN_TOKENS:
            h0, res0 = _run_unsplit_mixer(layers[0], hidden, None, positions)
            rt_a.wait(wake, 0)
            rt_a.retire(wake, 0)
            wake_pending = False
            h0 = _scale(layers[0], h0, "attn")
            if (
                getattr(layers[0], "_strix_h128_mlp_in", False)
                and _norm_h128_ok(layers[0].post_attention_layernorm, h0, res0)
            ):
                mlp_in0, r = q35_ov._run_gemma_norm_h128(
                    layers[0].post_attention_layernorm, h0, res0
                )
                h = _scale(layers[0], _run_dense_mlp_npu(layers[0], mlp_in0, bank=0, x_is_h128=True), "ffn")
            else:
                mlp_in0, r = _post_norm(layers[0], h0, res0)
                h = _scale(layers[0], _run_dense_mlp_npu(layers[0], mlp_in0, bank=0), "ffn")
        else:
            h, r = layers[0](positions=positions, hidden_states=hidden, residual=None)
            rt_a.wait(wake, 0)
            rt_a.retire(wake, 0)
            wake_pending = False
        if 1 in aux_layers:
            aux[1] = [h + r]

        ctx = shared._bank_contexts(a, n)
        pos = [positions[..., sl] for sl in rows]
        state = [(h[rows[b]], None if r is None else r[rows[b]]) for b in (0, 1)]

        def premix(b, layer):
            """Norm of `layer`'s input for bank b, and that projection's NPU kick."""
            hidden_b, res = state[b]
            k = _rows(hidden_b.shape[0]) if layer.layer_idx in _State.layers else 0
            if k > 0 and _norm_h128_ok(layer.input_layernorm, hidden_b, res):
                normed, res = q35_ov._run_gemma_norm_h128(
                    layer.input_layernorm, hidden_b, res
                )
                seqs = _kick_had(normed[:k], layer.layer_idx, b, x_is_h128=True)
                pre[b] = (normed, res, seqs, k, True)
            else:
                normed, res = _head(layer, hidden_b, res)
                seqs = _kick_had(normed[:k], layer.layer_idx, b, x_is_h128=False) if k else None
                pre[b] = (normed, res, seqs, k, False)

        for b in (0, 1):
            premix(b, layers[1])

        for idx in range(1, len(layers)):
            layer = layers[idx]
            nxt = layers[idx + 1] if idx + 1 < len(layers) else None
            for b in (0, 1):
                normed, res, seqs, k, x_h128 = pre[b]
                pre[b] = None
                given = None if seqs is None else _assemble_layer(layer, normed, k, seqs, b, x_is_h128=x_h128)
                mlp_prog = k if k > 0 else (_rows(normed.shape[0]) or _pick_dense_prog(normed.shape[0]))
                with override_forward_context(ctx[b]):
                    state[b] = _layer_body(layer, normed, res, pos[b], given, bank=b, mlp_prog=mlp_prog)
                if idx + 1 in aux_layers:
                    # before premix: the next layer's fused add-norm updates res in place
                    aux.setdefault(idx + 1, []).append(state[b][0] + state[b][1])
                if nxt is not None:
                    premix(b, nxt)

        sample = []
        for b in (0, 1):
            hidden_b, res = state[b]
            out = model.norm(hidden_b, res)[0] if res is not None else model.norm(hidden_b)
            sample.append(out)
        shared._restore_step_metadata()
    except BaseException:
        # The step failed with chains possibly still in flight: retire them
        # (the banks are reused by the next step) and put the step's own
        # metadata back, as the drafter reads it after the forward.
        if wake_pending:
            try:
                rt_a.wait(wake, 0)
                rt_a.retire(wake, 0)
            except RuntimeError:
                pass
        for b in (0, 1):
            pending = pre[b]
            if pending is not None and pending[2] is not None:
                _retire_chunks(pending[2], b)
        shared._restore_step_metadata()
        raise
    torch.cuda.current_stream().synchronize()
    for rt in _State.runtimes:
        try:
            rt.check()
        except RuntimeError as e:
            _State.failed = True
            _reset_dense_state()
            runtimes, _State.runtimes = _State.runtimes, None
            # The open runtime's groups name runtimes that are about to close.
            _State.groups.clear()
            npu.close_quietly(*runtimes)
            _logger().error("libstrix: npu prefill off after a failed NPU chain: %s", e)
            raise
    if stats is not None:
        _stats_end(stats, n, a)
    out = torch.cat(sample)
    if aux_layers:
        return out, [torch.cat(aux[i]) for i in sorted(aux)]
    return out


def _stats_begin() -> dict:
    import time

    for rt in _State.runtimes:
        try:
            rt.c_rt.take_stats()
        except Exception:  # noqa: BLE001
            pass
    return {
        "t0": time.perf_counter(),
        "counters": [rt.counters() for rt in _State.runtimes],
        "runtime_switches": _runtime_switches(),
    }


def _stats_end(stats: dict, n: int, a: int) -> None:
    """One JSON line (STRIX_NPU_STATS) after the step's synchronize: every
    chain of the step has been submitted, so the counter deltas are the step's."""
    import json
    import time

    wall_ms = (time.perf_counter() - stats["t0"]) * 1e3
    deltas = [
        {k: v - before.get(k, 0) for k, v in rt.counters().items()}
        for rt, before in zip(_State.runtimes, stats["counters"])
    ]
    chains = 0
    busy_ns = 0
    for rt in _State.runtimes:
        try:
            ts = rt.c_rt.take_stats()
            chains += int(ts[0]) + int(ts[3])
            busy_ns += int(ts[1]) + int(ts[4])
        except Exception:  # noqa: BLE001
            pass
    busy_ms = busy_ns * 1e-6
    inside = sum(d.get("context_switches", 0) for d in deltas)
    between = _runtime_switches() - stats["runtime_switches"]
    line = {
        "model": "qwen3_5", "tokens": n, "bank_a": a, "runtimes": len(_State.runtimes),
        "counters": deltas, "context_switches": inside, "runtime_switches": between,
        "switches": inside + between, "hadamard": _State.hadamard,
        "shared_h128": _State.shared_h128, "chains": chains,
        "busy_ms": round(busy_ms, 2), "wall_ms": round(wall_ms, 2),
        "busy_pct": round(100.0 * busy_ms / wall_ms, 1) if wall_ms > 0 else 0.0,
    }
    with open(_STATS, "a") as f:
        f.write(json.dumps(line) + "\n")


def register() -> None:
    if not enabled():
        return
    import importlib

    req_mode = mode()  # validate STRIX_NPU_QWEN35_MODE at startup
    try:
        from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

        shared.install_step_capture(MambaHybridModelState)
    except ImportError:
        pass

    patched = 0
    # vLLM's registry loads Qwen3.5 from vllm.models.qwen3_5 (per-platform:
    # amd/model.py on ROCm); vllm.model_executor.models.qwen3_5 is the
    # torch.compile version other platforms keep. MiniCPMV4_7ForConditionalGeneration
    # calls self.language_model.model(...) directly (bypassing Qwen3_5ForCausalLM.forward),
    # so hook it directly with opt-in gating until verified.
    for module, names, opt_in_only in (
        (
            "vllm.models.qwen3_5",
            (
                "Qwen3_5ForConditionalGeneration",
                "Qwen3_5ForCausalLM",
                "Qwen3_5MoeForConditionalGeneration",
                "Qwen3_5MoeForCausalLM",
            ),
            False,
        ),
        (
            "vllm.model_executor.models.qwen3_5",
            (
                "Qwen3_5ForConditionalGeneration",
                "Qwen3_5ForCausalLM",
                "Qwen3_5MoeForConditionalGeneration",
                "Qwen3_5MoeForCausalLM",
            ),
            False,
        ),
        (
            "vllm.model_executor.models.minicpmv4_7",
            ("MiniCPMV4_7ForConditionalGeneration",),
            True,
        ),
    ):
        try:
            mod = importlib.import_module(module)
        except ImportError:
            continue
        for name in names:
            cls = getattr(mod, name, None)
            if cls is not None and not getattr(cls, "_strix_npu", False):
                _patch(cls, opt_in_only=opt_in_only)
                patched += 1
    if not patched:
        return
    _logger().info(
        "libstrix: npu prefill patch installed for Qwen3.5 (%s, mode=%s)",
        "STRIX_ENABLE=npu" if npu.forced() else f"{npu.DEVICE} found",
        req_mode,
    )


def _patch(cls, *, opt_in_only: bool = False) -> None:
    orig = cls.forward

    def patched(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        inner = self.language_model.model if hasattr(self, "language_model") else self.model
        m = mode(inner)
        if opt_in_only and m != "banks3" and not npu.forced():
            return orig(self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        if m == "banks3":
            from strix_vllm.models.qwen3_5 import banks3_npu

            return banks3_npu.maybe_forward(
                self, inner, orig, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        n = positions.shape[-1]
        st = shared._State.step
        min_open = min(_MIN_TOKENS, _DENSE_MLP_MIN_TOKENS) if _DENSE_MLP else _MIN_TOKENS
        eligible = (
            n >= min_open
            # The served engine with an MTP draft calls the target with the
            # embeddings pre-computed (input_ids None) and a placeholder
            # intermediate_tensors; the bank loop takes inputs_embeds directly.
            # Non-first pipeline ranks pass neither ids nor embeds and stay
            # on the GPU path.
            and (input_ids is not None or inputs_embeds is not None)
            and not torch.cuda.is_current_stream_capturing()
        )
        if eligible:
            _open(inner)
        long_step = eligible and n >= _MIN_TOKENS
        if (
            long_step
            and st is not None
            and st["input_batch"].num_reqs == 1
            and st["input_batch"].num_tokens == n
            and _State.runtimes is not None
            and not inner.use_sequence_parallel
            and not getattr(inner, "mlp_output_is_partial", False)
            and "prepare" in st
        ):
            return forward(inner, input_ids, positions, inputs_embeds)
        from vllm.forward_context import get_forward_context, is_forward_context_available

        profile = is_forward_context_available() and get_forward_context().attn_metadata is None
        if (
            not profile
            and _DENSE_MLP
            and eligible
            and n >= _DENSE_MLP_MIN_TOKENS
            and _State.dense_mlp_active
            and _State.runtimes is not None
            and not getattr(inner, "use_sequence_parallel", False)
            and not getattr(inner, "mlp_output_is_partial", False)
            and getattr(inner, "start_layer", 0) == 0
            and getattr(inner, "end_layer", len(inner.layers)) == len(inner.layers)
        ):
            return forward_dense_unsplit(inner, input_ids, positions, inputs_embeds)
        return orig(self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

    cls.forward = npu.releases_kv_reserve(patched)
    cls._strix_npu = True
