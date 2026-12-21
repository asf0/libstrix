# SPDX-License-Identifier: GPL-3.0-only
"""Calibration capture and offline MXFP8 / MXFP4 export of a Mistral 5
(NemoChonk-Nano-95B) consolidated checkpoint.

    # 1. capture the per-projection Hessians of the bf16 checkpoint
    bench/container/run.sh python bench/model/quant_mistral5.py capture \\
        --model /models/NemoChonk-Nano-95B-A7B-Preview \\
        --corpus /wikitext/wikitext-2-raw \\
        --out /models/_calib/nemochonk-nano-95b

    # 2. export a quantized checkpoint (params.json + consolidated shards)
    bench/container/run.sh python bench/model/quant_mistral5.py export \\
        --src /models/NemoChonk-Nano-95B-A7B-Preview \\
        --dst /models/NemoChonk-Nano-95B-A7B-Preview-MXFP8 \\
        --calib /models/_calib/nemochonk-nano-95b --mode w8

The checkpoint is the Mistral consolidated layout: `params.json` (which
carries `hybrid_layer_pattern`), `tekken.json`,
`consolidated.safetensors.index.json` and `consolidated-*.safetensors`.

`capture` runs vLLM in this process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`,
eager, one sequence at a time) and accumulates one activation Hessian
`H = mean(x^T x)` per *shared layer input* -- not per matrix, so `wq`, `wk`,
`wv` and `wo_gate` of a Gated DeltaProduct block all read the same
`layers.{a}.attention.qkv_gate_in` Hessian:

    block kind  module                        Hessian key                           K
    M (GDN)     self_attn.wqkv_gate           layers.{a}.attention.qkv_gate_in      3072
    M (GDN)     self_attn.o_proj              layers.{a}.attention.wo_in            1536
    E (MoE)     mlp.routed_expert_down_proj   layers.{f}.routed_expert_down_proj_in 3072
    E (MoE)     mlp.routed_expert_up_proj     layers.{f}.routed_expert_up_proj_in    768
    E (MoE)     mlp.shared_experts.w1         layers.{f}.shared_experts.w1_in       3072
    E (MoE)     mlp.shared_experts.w2         layers.{f}.shared_experts.w2_in       4096
    - (dense)   mlp.w1                        layers.{f}.ffn.ffn.w1_in              3072
    - (dense)   mlp.w2                        layers.{f}.ffn.ffn.w2_in             12288

Blocks come from `params.json["hybrid_layer_pattern"]`: every `M` (GDN) or
`*` (sparse MQA) starts a block, and an immediately following `-` (dense
FFN) or `E` (MoE FFN) is that block's FFN sub-layer, so a sub-layer index is
the checkpoint's own `layers.{i}` number. NemoChonk is 40 blocks: 32 GDN, 8
sparse, 4 dense FFN, 28 MoE. Warmup forwards (the memory profile) run with
recording off, and only the calibration `generate` loop is recorded.

Hessians stay on the CPU in float32 as a running mean, so the whole capture
is ~7.6 GiB for all 184 keys (the largest are the four dense `w2` at
K = 12288), which matters on Strix Halo, where the GPU reads host RAM.

`export` writes a checkpoint in the same layout, one tensor at a time
(`Reader` pread / `StreamWriter`, both from quant_w8a8.py), in three modes:

- `w8`: GDN `attention.{wq,wk,wv,wo_gate,wo}` and the latent MoE
  `routed_expert_{down,up}_proj` become MXFP8 (`weight` e4m3 [N, K] plus an
  exact-power-of-two block-32 `qscale_weight` f32 [N, K/32]);
  `attention.w_beta` / `attention.w_decay` keep bf16 and get an all-ones
  `qscale_weight`, so the loader sees a fully scaled attention block.
  Everything else is copied bit for bit.
- `mixed`: the same MXFP8 set, plus OCP MXFP4 for the dense FFN
  (`ffn.ffn.{w1,w2}`) and the shared experts (`shared_experts.{w1,w2}`)
  (`weight` uint8 [N, K/2] packed e2m1 nibbles plus a uint8 e8m0
  `weight_scale` [N, K/32]), dropping their old `qscale_weight`. The modules
  that carry MXFP4 in vLLM space (`model.layers.{b}.mlp.w1`, ...) are listed
  in `params.json["quantization"]["mxfp4_dense_modules"]`, so selection is a
  set lookup on the module prefix.
- `w4`: `mixed`, plus MXFP4 for the GDN
  `attention.{wq,wk,wv,wo_gate,wo}`. `w_beta` / `w_decay` stay bf16 with no
  scale of their own: `model.layers.{b}.self_attn.wqkv_gate` and
  `o_proj` in `mxfp4_dense_modules` route them.

Scales are never plain absmax: the e8m0 exponent is searched over
`{e0 - 2, e0 - 1, e0, e0 + 1}` (`e0` is the first exponent that cannot clip)
and the candidate with the smallest activation-weighted squared error wins.
With `--calib`, MXFP8 and MXFP4 run a full GPTQ (OBS) sweep on the captured
Hessian, re-picking each 32-column block's exponent on the OBS-updated
weights; `--no-gptq` keeps the diagonal-Hessian scale search only. Every
quantized tensor is re-dequantized and its relative error recorded in
`quant_diagnostics.json`.

One source tensor (and its Hessian) is in RAM at a time, finished shards are
fsynced and dropped from the page cache, and the run pauses while
MemAvailable < `--min-avail` GiB.
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from quant_w8a8 import (
    ST_DTYPES,
    ST_NAMES,
    OutFile,
    OutTensor,
    Reader,
    SrcTensor,
    StreamWriter,
    _file_size,
    list_tensors,
    log,
    mem_available,
    wait_for_memory,
)

# The dtypes StreamWriter can stamp into a header (ST_NAMES maps them back).
WRITABLE = frozenset(ST_DTYPES.values())

# OCP MX: 32 elements per scale byte, e8m0 exponents 1..254 (0 is the zero
# block, 255 a NaN, so neither is ever written), and the e4m3 / e2m1 maxima.
GROUP = 32
E8M0_BIAS = 127
E8M0_MIN = 1
E8M0_MAX = 254
MXFP8_MAX = 448.0
MXFP4_MAX = 6.0
# OCP MXFP4 e2m1 magnitudes, codes 0..7; bit 3 (0x8) is the sign.
MXFP4_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Midpoints between neighbouring codes: an exact hit is a tie, resolved to the
# even code (round-to-nearest-even in code space, as OCP MX converts).
MXFP4_MID = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
# Candidate exponents around `e0` (the first one that cannot clip): a smaller
# scale trades outlier clipping for resolution on everything else, which is
# what the activation-weighted search is for.
SCALE_SEARCH = (-2, -1, 0, 1)
# Elements per RTN / encode chunk: bounds the fp32 and int64 temporaries.
CHUNK_ELEMS = 1 << 21
# GPTQ damping fallbacks, tried in order before the Hessian is given up on.
DAMP_FALLBACK = (0.05, 0.1, 0.5)

BLOCK_GDN = "M"
BLOCK_SPARSE = "*"
BLOCK_FFN_DENSE = "-"
BLOCK_FFN_MOE = "E"

# NemoChonk-Nano-95B-A7B-Preview, as its params.json carries it: 40 blocks.
NEMOCHONK_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)

# Corpus preference: the split KLD is measured on (wiki.test.raw) is
# deliberately last, so calibration never sees it.
CORPUS_ORDER = ("wiki.train.raw", "wiki.valid.raw", "wiki.test.raw")

GDN_PROJ = ("wq", "wk", "wv", "wo_gate")


# ---------------------------------------------------------------------------
# The hybrid layer pattern


@dataclass(frozen=True)
class Block:
    """One decoder block: its attention sub-layer and its FFN sub-layer.

    `attn` / `ffn` are `layers.{i}` sub-layer indices from the checkpoint,
    which is what tensor names and Hessian keys use; `index` is the position
    in vLLM's `model.layers`, which is what module prefixes use.
    """

    index: int
    kind: str  # the block's own pattern character: M or *
    attn: int
    ffn: int | None


def block_map(pattern: str) -> list[Block]:
    """`M-M-M*EM...` -> one Block per `M` / `*`, with its FFN sub-layer.

    Each `M` (GDN) or `*` (sparse MQA) starts a block; an immediately
    following `-` (dense FFN) or `E` (MoE) is that block's FFN. A `-` or `E`
    with no attention block in front of it is a layout this model does not
    have, so it raises instead of guessing.
    """
    blocks: list[Block] = []
    i, n = 0, len(pattern)
    while i < n:
        char = pattern[i]
        if char not in (BLOCK_GDN, BLOCK_SPARSE):
            raise ValueError(
                f"hybrid_layer_pattern: {char!r} at {i} has no attention block "
                f"in front of it ({pattern!r})"
            )
        attn = i
        ffn = None
        if i + 1 < n and pattern[i + 1] in (BLOCK_FFN_DENSE, BLOCK_FFN_MOE):
            ffn = i + 1
            i += 2
        else:
            i += 1
        blocks.append(Block(len(blocks), char, attn, ffn))
    return blocks


@dataclass(frozen=True)
class HybridMap:
    """The sub-layer index sets the export rules switch on."""

    gdn: frozenset[int]
    moe: frozenset[int]
    dense: frozenset[int]
    block_of: dict[int, int]  # sub-layer index -> vLLM layer index
    # Mistral5 stores MoE weights under the block's attention sub-layer index
    # (`5` for block 3), while Hessian keys use the `E` sub-layer index (`6`).
    moe_key: dict[int, int] = field(default_factory=dict)

    @classmethod
    def of(cls, pattern: str, blocks: list[Block]) -> "HybridMap":
        block_of: dict[int, int] = {}
        moe_key: dict[int, int] = {}
        for b in blocks:
            block_of[b.attn] = b.index
            if b.ffn is not None:
                block_of[b.ffn] = b.index
                if pattern[b.ffn] == BLOCK_FFN_MOE:
                    moe_key[b.ffn] = b.ffn
                    moe_key[b.attn] = b.ffn
        return cls(
            gdn=frozenset(b.attn for b in blocks if b.kind == BLOCK_GDN),
            moe=frozenset(
                b.ffn
                for b in blocks
                if b.ffn is not None and pattern[b.ffn] == BLOCK_FFN_MOE
            ),
            dense=frozenset(
                b.ffn
                for b in blocks
                if b.ffn is not None and pattern[b.ffn] == BLOCK_FFN_DENSE
            ),
            block_of=block_of,
            moe_key=moe_key,
        )


def hook_targets(pattern: str, blocks: list[Block]) -> list[tuple[int, str, str]]:
    """`(vLLM layer index, module path, Hessian key)` per shared layer input."""
    out: list[tuple[int, str, str]] = []
    for b in blocks:
        if b.kind == BLOCK_GDN:
            a = b.attn
            out.append(
                (b.index, "self_attn.wqkv_gate", f"layers.{a}.attention.qkv_gate_in")
            )
            out.append((b.index, "self_attn.o_proj", f"layers.{a}.attention.wo_in"))
        if b.ffn is None:
            continue
        f = b.ffn
        kind = pattern[f]
        if kind == BLOCK_FFN_MOE:
            out += [
                (
                    b.index,
                    "mlp.routed_expert_down_proj",
                    f"layers.{f}.routed_expert_down_proj_in",
                ),
                (
                    b.index,
                    "mlp.routed_expert_up_proj",
                    f"layers.{f}.routed_expert_up_proj_in",
                ),
                (b.index, "mlp.shared_experts.w1", f"layers.{f}.shared_experts.w1_in"),
                (b.index, "mlp.shared_experts.w2", f"layers.{f}.shared_experts.w2_in"),
            ]
        elif kind == BLOCK_FFN_DENSE:
            out += [
                (b.index, "mlp.w1", f"layers.{f}.ffn.ffn.w1_in"),
                (b.index, "mlp.w2", f"layers.{f}.ffn.ffn.w2_in"),
            ]
    return out


# ---------------------------------------------------------------------------
# e8m0 block scales


def e8m0_scale(exponent: torch.Tensor) -> torch.Tensor:
    """`2^(e - 127)` as an exact IEEE-754 single: `ldexp` cannot round."""
    e = exponent.to(torch.int32) - E8M0_BIAS
    return torch.ldexp(torch.ones(e.shape, dtype=torch.float32, device=e.device), e)


def base_exponent(amax: torch.Tensor, vmax: float) -> torch.Tensor:
    """First e8m0 exponent whose scale cannot clip `amax`."""
    return torch.ceil(torch.log2(torch.clamp(amax, min=1e-30) / vmax)) + E8M0_BIAS


def row_chunks(n: int, k: int, budget: int = CHUNK_ELEMS):
    """Row ranges of at most about `budget` elements, for the temporaries."""
    step = max(1, budget // max(k, 1))
    for r0 in range(0, n, step):
        yield r0, min(n, r0 + step)


# ---------------------------------------------------------------------------
# OCP MXFP4 e2m1 codes

_CODES_MID = torch.tensor(MXFP4_MID, dtype=torch.float32)
# code -> value: codes 0..7 are the magnitudes, 8..15 the same with a sign bit.
_CODES_VALUE = torch.tensor(
    MXFP4_MAG + tuple(-v for v in MXFP4_MAG), dtype=torch.float32
)


def mxfp4_codes(v: torch.Tensor) -> torch.Tensor:
    """Nearest e2m1 code (uint8) of every element of `v`.

    Round to nearest, ties to the even code, which is what OCP MX converts:
    the two bucketize passes agree everywhere except exactly on a midpoint,
    where the tie goes to the even one of the two neighbouring codes (so
    0.25 -> 0.0, 0.75 -> 1.0, 1.25 -> 1.0, 2.5 -> 2.0, 5.0 -> 4.0).
    """
    a = v.abs().contiguous()
    mid = _CODES_MID.to(a.device)
    lo = torch.bucketize(a, mid, right=False)
    hi = torch.bucketize(a, mid, right=True)
    code = torch.where(lo == hi, lo, torch.where(lo % 2 == 0, lo, hi))
    return code.to(torch.uint8) | (torch.signbit(v).to(torch.uint8) << 3)


def mxfp4_values(codes: torch.Tensor) -> torch.Tensor:
    """Codes (uint8) -> unscaled float32 values."""
    return _CODES_VALUE.to(codes.device)[codes.to(torch.long)]


def pack_mxfp4_codes(codes: torch.Tensor) -> torch.Tensor:
    """uint8 [N, K] -> uint8 [N, K/2]: low nibble even k, high nibble odd k."""
    c = codes.to(torch.uint8)
    return (c[:, 0::2] | (c[:, 1::2] << 4)).contiguous()


def unpack_mxfp4_codes(w_q: torch.Tensor) -> torch.Tensor:
    """uint8 [N, K/2] -> uint8 [N, K] (inverse of pack_mxfp4_codes)."""
    n, k2 = w_q.shape
    out = torch.empty((n, 2 * k2), dtype=torch.uint8, device=w_q.device)
    out[:, 0::2] = w_q & 0x0F
    out[:, 1::2] = (w_q >> 4) & 0x0F
    return out


def dequant_mxfp4(w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
    """Packed e2m1 [N, K/2] + e8m0 [N, K/32] -> float32 [N, K]."""
    vals = mxfp4_values(unpack_mxfp4_codes(w_q))
    return vals * e8m0_scale(w_s).repeat_interleave(GROUP, dim=1)


def dequant_mxfp8(w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
    """e4m3 [N, K] + block-32 f32 scales [N, K/32] -> float32 [N, K]."""
    return w_q.float() * w_s.repeat_interleave(GROUP, dim=1)


# ---------------------------------------------------------------------------
# Per-block rounding and the calibrated scale search


def round_block_fp8(w_blk: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Round `w_blk / s` to e4m3 and back; `s` broadcasts on the last axis."""
    rounding = (w_blk / s).clamp_(-MXFP8_MAX, MXFP8_MAX).to(torch.float8_e4m3fn)
    return rounding.float() * s


def round_block_fp4(w_blk: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Round `w_blk / s` to the e2m1 codebook and back."""
    return mxfp4_values(mxfp4_codes(w_blk / s)) * s


def search_block_exponents(
    w_blk: torch.Tensor,
    h_blk: torch.Tensor | None,
    round_fn,
    vmax: float,
    offsets=SCALE_SEARCH,
) -> torch.Tensor:
    """Best e8m0 exponent per `[..., GROUP]` block: int32, in [1, 254].

    `h_blk` weights the block's squared error (the block's `diag(H)`, or None
    for an unweighted search); the candidate that minimises
    `sum((dequant(w) - w)^2 * h_blk)` over the last axis wins, so a scale that
    serves the columns the activations actually use beats plain absmax.
    """
    e0 = base_exponent(w_blk.abs().amax(dim=-1), vmax)
    best_e = None
    best_err = None
    for off in offsets:
        e = (e0 + off).clamp(E8M0_MIN, E8M0_MAX).to(torch.int32)
        err = (round_fn(w_blk, e8m0_scale(e).unsqueeze(-1)) - w_blk).pow(2)
        if h_blk is not None:
            err = err * h_blk
        err = err.sum(dim=-1)
        if best_err is None:
            best_e, best_err = e, err
        else:
            better = err < best_err
            best_e = torch.where(better, e, best_e)
            best_err = torch.where(better, err, best_err)
    return best_e


def _rtn_dequant(
    w: torch.Tensor, h_diag: torch.Tensor | None, round_fn, vmax: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Round to nearest with the calibrated scale search, row-chunked.

    Returns the dequantized float32 weights [N, K] and their exponents
    [N, K/32], which is what the encoders then pack.
    """
    n, k = w.shape
    g = k // GROUP
    out = torch.empty((n, k), dtype=torch.float32, device=w.device)
    exps = torch.empty((n, g), dtype=torch.int32, device=w.device)
    h = None if h_diag is None else h_diag.float().reshape(g, GROUP)
    for r0, r1 in row_chunks(n, k):
        wb = w[r0:r1].reshape(-1, g, GROUP)
        e = search_block_exponents(wb, h, round_fn, vmax)
        out[r0:r1] = round_fn(wb, e8m0_scale(e).unsqueeze(-1)).reshape(r1 - r0, k)
        exps[r0:r1] = e
    return out, exps


def _encode_mxfp8(
    w_dq: torch.Tensor, exps: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantized float32 + exponents -> (e4m3 [N, K], f32 scales [N, K/32])."""
    n, k = w_dq.shape
    g = k // GROUP
    q = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=w_dq.device)
    for r0, r1 in row_chunks(n, k):
        wb = w_dq[r0:r1].reshape(-1, g, GROUP)
        s = e8m0_scale(exps[r0:r1]).unsqueeze(-1)
        q[r0:r1] = (wb / s).clamp_(-MXFP8_MAX, MXFP8_MAX).to(
            torch.float8_e4m3fn
        ).reshape(r1 - r0, k)
    return q, e8m0_scale(exps)


def _encode_mxfp4(
    w_dq: torch.Tensor, exps: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantized float32 + exponents -> (packed e2m1 [N, K/2], e8m0 [N, K/32])."""
    n, k = w_dq.shape
    g = k // GROUP
    q = torch.empty((n, k // 2), dtype=torch.uint8, device=w_dq.device)
    for r0, r1 in row_chunks(n, k):
        wb = w_dq[r0:r1].reshape(-1, g, GROUP)
        s = e8m0_scale(exps[r0:r1]).unsqueeze(-1)
        q[r0:r1] = pack_mxfp4_codes(mxfp4_codes(wb / s).reshape(r1 - r0, k))
    return q, exps.to(torch.uint8)


def fp8_e4m3_values_and_quant(
    w_f32: torch.Tensor, h_diag: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calibrated MXFP8 round to nearest of `w_f32` [N, K].

    Returns `(q [N, K] float8_e4m3fn, qscale [N, K/32] float32)`; every scale
    is an exact power of two (zero mantissa bits, biased exponent 1..254).
    `h_diag` is the activation Hessian diagonal [K] weighting the scale
    search, or None for a plain unweighted search.
    """
    w = w_f32.float()
    if w.dim() != 2 or w.shape[1] % GROUP:
        raise ValueError(f"MXFP8 needs [N, K] with K % {GROUP} == 0, got {w.shape}")
    return _encode_mxfp8(*_rtn_dequant(w, h_diag, round_block_fp8, MXFP8_MAX))


def quantize_mxfp4_rtn(
    w_f32: torch.Tensor, h_diag: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calibrated MXFP4 round to nearest of `w_f32` [N, K].

    Returns `(w_q [N, K/2] uint8, w_s [N, K/32] uint8)`: byte `[n, j]` of
    `w_q` holds `code(2j) | code(2j + 1) << 4` and `w_s` the e8m0 exponent
    (scale `2^(e - 127)`), the layout csrc/gemm/mxfp4_gemv.hip and
    mxfp4_wmma_gemm.hip read.
    """
    w = w_f32.float()
    if w.dim() != 2 or w.shape[1] % GROUP:
        raise ValueError(f"MXFP4 needs [N, K] with K % {GROUP} == 0, got {w.shape}")
    return _encode_mxfp4(*_rtn_dequant(w, h_diag, round_block_fp4, MXFP4_MAX))


# ---------------------------------------------------------------------------
# GPTQ (OBS)


def cholesky_inverse(H: torch.Tensor, damp: float) -> tuple[torch.Tensor, float]:
    """`(H + damp * mean(diag H) * I)^-1`, with escalating damping.

    Columns whose Hessian diagonal is zero saw no calibration tokens: their
    rows and columns are zeroed and their diagonal set to one, so they get no
    correction and propagate no error. Returns the inverse and the damping
    that worked.
    """
    # Run Cholesky + inverse on CPU: trimmed ROCm images omit gfx1151
    # rocSOLVER kernels (hipErrorInvalidKernelFile), while CPU LAPACK is fast.
    src_device = H.device
    src_dtype = H.dtype
    H_cpu = H.detach().to("cpu", torch.float32)
    diag = torch.diagonal(H_cpu).clone()
    dead = diag <= 0
    idx = dead.nonzero().flatten()
    live = diag[~dead]
    mean_diag = (
        live.mean() if live.numel() else torch.tensor(1.0, dtype=torch.float32)
    )
    for d in (damp,) + DAMP_FALLBACK:
        Hd = H_cpu.clone()
        add = torch.full_like(diag, float(mean_diag) * d)
        if idx.numel():
            Hd[idx, :] = 0
            Hd[:, idx] = 0
            Hd[idx, idx] = 1
            add[idx] = 0
        Hd.diagonal().add_(add)
        try:
            factor = torch.linalg.cholesky(Hd)
        except RuntimeError:
            continue
        return torch.cholesky_inverse(factor).to(src_device, src_dtype), d
    raise RuntimeError(
        f"Hessian {tuple(H.shape)} is not positive definite even at damp 0.5"
    )


def _pick_scale_fn(round_fn, vmax: float):
    """A GPTQ scale picker: one 32-wide block -> its e8m0 exponents [N]."""

    def pick(w_blk: torch.Tensor, h_blk: torch.Tensor) -> torch.Tensor:
        return search_block_exponents(
            w_blk.unsqueeze(1), h_blk.unsqueeze(0), round_fn, vmax
        ).squeeze(1)

    return pick


_PICK_MXFP8 = _pick_scale_fn(round_block_fp8, MXFP8_MAX)
_PICK_MXFP4 = _pick_scale_fn(round_block_fp4, MXFP4_MAX)


def gptq_pass(
    w: torch.Tensor, H: torch.Tensor, damp: float, pick_scale, round_fn
) -> tuple[torch.Tensor, torch.Tensor]:
    """One left-to-right OBS sweep, 32 columns at a time (Frantar et al.).

    Each block's e8m0 exponent is picked on the columns as the sweep left
    them, then the block is rounded column by column against that fixed
    scale: a column's quantization error, divided by `Hinv[j, j]`, is spread
    over the columns to its right. Returns the dequantized float32 weights
    and their per-block exponents.
    """
    n, k = w.shape
    Hinv, _ = cholesky_inverse(H.float(), damp)
    diag = torch.diagonal(H.float()).clone()
    hdiag_inv = torch.diagonal(Hinv).clone()
    W = w.clone()
    exps = torch.empty((n, k // GROUP), dtype=torch.int32, device=w.device)
    for i0 in range(0, k, GROUP):
        i1 = min(k, i0 + GROUP)
        e = pick_scale(W[:, i0:i1], diag[i0:i1])
        exps[:, i0 // GROUP] = e
        s = e8m0_scale(e)
        errs = torch.zeros((n, i1 - i0), dtype=torch.float32, device=w.device)
        for j in range(i0, i1):
            col = W[:, j].clone()
            q = round_fn(col, s)
            W[:, j] = q
            err = (col - q) / hdiag_inv[j]
            errs[:, j - i0] = err
            if j + 1 < i1:
                W[:, j + 1 : i1] -= err[:, None] * Hinv[j, j + 1 : i1][None, :]
        if i1 < k:
            W[:, i1:] -= errs @ Hinv[i0:i1, i1:]
    return W, exps


def _gptq_or_rtn(w, H, damp, pick_scale, round_fn, encode, vmax):
    """GPTQ with an RTN fallback for rows the sweep made non-finite."""
    W, exps = gptq_pass(w, H, damp, pick_scale, round_fn)
    bad = ~torch.isfinite(W).all(dim=1)
    if bool(bad.any()):
        log(f"GPTQ: {int(bad.sum())} of {w.shape[0]} rows non-finite, RTN for them")
        W[bad], exps[bad] = _rtn_dequant(w[bad], None, round_fn, vmax)
    return encode(W, exps)


def quantize_mxfp8_gptq(
    w_f32: torch.Tensor, H_f32: torch.Tensor | None = None, damp: float = 0.01
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPTQ MXFP8: e4m3 weights, per-32-block exact-power-of-two scales."""
    w = w_f32.float()
    if H_f32 is None:
        return fp8_e4m3_values_and_quant(w)
    return _gptq_or_rtn(
        w, H_f32, damp, _PICK_MXFP8, round_block_fp8, _encode_mxfp8, MXFP8_MAX
    )


def quantize_mxfp4_gptq(
    w_f32: torch.Tensor,
    H_f32: torch.Tensor | None = None,
    damp: float = 0.01,
    block_size: int = GROUP,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPTQ MXFP4: packed e2m1 nibbles, per-32-block e8m0 scale bytes."""
    w = w_f32.float()
    if H_f32 is None:
        return quantize_mxfp4_rtn(w)
    if block_size != GROUP:
        raise ValueError(f"MX blocks are {GROUP} wide, got block_size {block_size}")
    return _gptq_or_rtn(
        w, H_f32, damp, _PICK_MXFP4, round_block_fp4, _encode_mxfp4, MXFP4_MAX
    )


def rel_error(
    w: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    h_diag: torch.Tensor | None = None,
    fp4: bool = False,
) -> torch.Tensor:
    """Per-row weighted relative squared error of a quantized matrix, [N]."""
    n, k = w.shape
    out = torch.empty(n, dtype=torch.float32, device=w.device)
    dequant = dequant_mxfp4 if fp4 else dequant_mxfp8
    for r0, r1 in row_chunks(n, k):
        err = (dequant(w_q[r0:r1], w_s[r0:r1]) - w[r0:r1]).pow(2)
        ref = w[r0:r1].pow(2)
        if h_diag is not None:
            err = err * h_diag
            ref = ref * h_diag
        out[r0:r1] = err.sum(dim=1) / ref.sum(dim=1).clamp_min(1e-30)
    return out


# ---------------------------------------------------------------------------
# capture


def find_corpus(corpus: str | None, use_train: bool) -> Path:
    """The calibration text: train first, the KLD split (test) last."""
    if not corpus:
        raise SystemExit("capture needs --corpus (or STRIX_WIKITEXT)")
    root = Path(corpus)
    if root.is_file():
        return root
    order = ("wiki.train.raw",) if use_train else CORPUS_ORDER
    for name in order:
        hits = sorted(root.rglob(name))
        if hits:
            return hits[0]
    raise SystemExit(f"no {'/'.join(order)} under {root}")


def encode_text(tok, text: str) -> list[int]:
    """Tokenize with tekken (no `encode(str)`) or with an HF tokenizer."""
    try:
        ids = tok.encode(text)
    except TypeError:
        ids = tok(text)["input_ids"]
    if not isinstance(ids, list):  # transformers 5: a BatchEncoding
        ids = ids["input_ids"]
    return list(ids)


def build_sequences(tok, text: str, samples: int, seq_len: int) -> list[list[int]]:
    """`samples` sequences of `seq_len` tokens, cycling the corpus if short."""
    ids = encode_text(tok, text)
    if not ids:
        raise SystemExit("the calibration corpus tokenized to nothing")
    need = samples * seq_len
    if len(ids) < need:
        reps = (need + len(ids) - 1) // len(ids)
        log(f"corpus is {len(ids)} tokens, cycling {reps}x for {need}")
        ids = ids * reps
    n = max(min(samples, len(ids) // seq_len), 1)
    return [ids[i * seq_len : (i + 1) * seq_len] for i in range(n)]


def resolve_attr(root: torch.nn.Module, path: str) -> torch.nn.Module | None:
    """`root.a.b` by attribute, or None if any step is missing."""
    mod: object = root
    for part in path.split("."):
        mod = getattr(mod, part, None)
        if mod is None:
            return None
    return mod if isinstance(mod, torch.nn.Module) else None


def _looks_like_language_model(mod: torch.nn.Module) -> bool:
    return hasattr(mod, "layer_specs") and hasattr(mod, "layers")


def find_language_model(mod: torch.nn.Module) -> torch.nn.Module:
    """The transformer whose `layers` are the checkpoint's blocks.

    `MistralLarge5ForCausalLM.model`, under the `language_model` wrapper a
    conditional-generation checkpoint puts in front of it, or the same thing
    found by walking the tree (`layer_specs` + `layers`, which is what the
    fork's model carries, or the class name).
    """
    if hasattr(mod, "language_model"):
        mod = mod.language_model
    inner = getattr(mod, "model", mod)
    if _looks_like_language_model(inner):
        return inner
    for _, cand in mod.named_modules():
        if _looks_like_language_model(cand):
            return cand
    for _, cand in mod.named_modules():
        if type(cand).__name__ == "MistralLarge5Model":
            return cand
    raise RuntimeError("no MistralLarge5Model under the model runner's model")


def make_hook(state: dict, key: str):
    """A pre-hook that folds the module's input into `key`'s running mean."""

    def hook(module, args) -> None:
        if not state["recording"] or not args:
            return
        x = args[0]
        if not isinstance(x, torch.Tensor) or x.dim() < 1:
            return
        x2 = x.reshape(-1, x.shape[-1])
        tokens = x2.shape[0]
        if tokens < 1:
            return
        xf = x2.detach().to(torch.float32)
        add = (xf.T @ xf).to("cpu", torch.float32)
        cur = state["acc"].get(key)
        if cur is None:
            state["acc"][key] = {"H": add / tokens, "n": tokens}
            return
        n = cur["n"] + tokens
        cur["H"].mul_(cur["n"] / n).add_(add, alpha=1.0 / n)
        cur["n"] = n

    return hook


def capture(args) -> None:
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    params = json.loads((Path(args.model) / "params.json").read_text())
    if "hybrid_layer_pattern" not in params:
        raise SystemExit(f"{args.model}/params.json has no hybrid_layer_pattern")
    pattern = params["hybrid_layer_pattern"]
    blocks = block_map(pattern)
    targets = hook_targets(pattern, blocks)
    corpus = find_corpus(args.corpus, args.use_train)
    text = corpus.read_text()
    kinds: dict[str, int] = {}
    for b in blocks:
        kinds[b.kind] = kinds.get(b.kind, 0) + 1
        if b.ffn is not None:
            kinds[pattern[b.ffn]] = kinds.get(pattern[b.ffn], 0) + 1
    log(f"{len(blocks)} blocks {kinds} (attn + ffn sub-layers); corpus {corpus}")

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        tokenizer_mode=args.tokenizer_mode,
        config_format=args.config_format,
        load_format=args.load_format,
        safetensors_load_strategy=args.safetensors_load_strategy,
        language_model_only=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_num_seqs=1,
        max_model_len=args.seq_len + 8,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        attention_backend=None,
        disable_log_stats=True,
    )
    tok = llm.get_tokenizer()
    seqs = build_sequences(tok, text, args.samples, args.seq_len)
    log(f"{len(seqs)} sequences of {args.seq_len} tokens")

    runner = llm.llm_engine.model_executor.driver_worker.model_runner
    model = find_language_model(runner.model)
    layers = model.layers
    if len(layers) != len(blocks):
        log(f"warning: {len(layers)} model layers for {len(blocks)} blocks")
    state: dict = {"recording": False, "acc": {}}
    handles = []
    for index, path, key in targets:
        mod = resolve_attr(layers[index], path)
        if mod is None:
            log(f"capture: layer {index} has no {path}, skipping {key}")
            continue
        handles.append(mod.register_forward_pre_hook(make_hook(state, key)))
    log(f"{len(handles)} Hessian hooks of {len(targets)} registered")

    sampling = SamplingParams(max_tokens=1, temperature=0.0)
    t0 = time.time()
    state["recording"] = True
    try:
        for i, ids in enumerate(seqs):
            llm.generate(
                [TokensPrompt(prompt_token_ids=ids)], sampling, use_tqdm=False
            )
            log(
                f"capture {i + 1}/{len(seqs)}: {len(ids)} tokens, "
                f"{len(state['acc'])} keys, elapsed {time.time() - t0:.0f} s"
            )
    finally:
        state["recording"] = False
        for handle in handles:
            handle.remove()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keys: dict[str, dict] = {}
    for key in sorted(state["acc"]):
        acc = state["acc"].pop(key)
        torch.save({"H": acc["H"], "n": acc["n"]}, out / f"{key}.pt")
        keys[key] = {"k": int(acc["H"].shape[0]), "tokens": int(acc["n"])}
        log(f"{key}.pt: K={keys[key]['k']}, {acc['n']} tokens")
    meta = {
        "model": str(args.model),
        "corpus": str(corpus),
        "hybrid_layer_pattern": pattern,
        "sequences": len(seqs),
        "seq_len": args.seq_len,
        "reduction": "mean of x^T x over calibration tokens, float32 on CPU",
        "keys": keys,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(f"{len(keys)} Hessians in {out} ({time.time() - t0:.0f} s)")


# ---------------------------------------------------------------------------
# export planning


def split_name(name: str) -> tuple[int | None, str]:
    """`layers.5.shared_experts.w1.weight` -> `(5, 'shared_experts.w1')`."""
    m = re.fullmatch(r"layers\.(\d+)\.(.+?)(?:\.weight)?", name)
    if m is None:
        return None, name
    return int(m.group(1)), m.group(2)


def dense_ffn_name(tail: str) -> str | None:
    """`w1` / `w2` of a block's dense FFN, whatever the checkpoint calls it."""
    m = re.fullmatch(r"(?:ffn\.|mlp\.)?(?:ffn\.)?(w[12])", tail)
    return m.group(1) if m else None


def shared_expert_name(tail: str) -> str | None:
    m = re.fullmatch(r"(?:ffn\.)?shared_experts\.(w[12])", tail)
    return m.group(1) if m else None


def decide(hybrid: HybridMap, name: str, mode: str) -> tuple[str, str | None]:
    """What to do with one checkpoint tensor: `(action, Hessian key)`.

    Actions: `copy` (bit for bit), `mxfp8_w` / `mxfp4_w` (quantize, and emit
    the matching scale companion), `dummy_s` (copy the weight, add an
    all-ones `qscale_weight`), `drop`.
    """
    layer, tail = split_name(name)
    if layer is None:
        return "copy", None
    for suffix in (".qscale_weight", ".weight_scale"):
        if tail.endswith(suffix):
            # Re-exporting an already quantized checkpoint: our own scale
            # companion replaces the source's.
            inner, _ = decide(hybrid, name[: -len(suffix)], mode)
            return ("drop" if inner != "copy" else "copy"), None
    attn = tail[len("attention.") :] if tail.startswith("attention.") else None
    if layer in hybrid.gdn and attn is not None:
        if attn in GDN_PROJ:
            kind = "mxfp4_w" if mode == "w4" else "mxfp8_w"
            return kind, f"layers.{layer}.attention.qkv_gate_in"
        if attn == "wo":
            kind = "mxfp4_w" if mode == "w4" else "mxfp8_w"
            return kind, f"layers.{layer}.attention.wo_in"
        if attn in ("w_beta", "w_decay"):
            return ("copy", None) if mode == "w4" else ("dummy_s", None)
    moe_idx = hybrid.moe_key.get(layer, layer if layer in hybrid.moe else None)
    if moe_idx is not None:
        if tail in ("routed_expert_down_proj", "routed_expert_up_proj"):
            return "mxfp8_w", f"layers.{moe_idx}.{tail}_in"
        w = shared_expert_name(tail)
        if w is not None and mode != "w8":
            return "mxfp4_w", f"layers.{moe_idx}.shared_experts.{w}_in"
    if layer in hybrid.dense and mode != "w8":
        w = dense_ffn_name(tail)
        if w is not None:
            return "mxfp4_w", f"layers.{layer}.ffn.ffn.{w}_in"
    return "copy", None


def vllm_prefix(hybrid: HybridMap, name: str) -> str | None:
    """The vLLM module an MXFP4 checkpoint tensor is loaded into."""
    layer, tail = split_name(name)
    if layer is None or layer not in hybrid.block_of:
        return None
    block = hybrid.block_of[layer]
    w = shared_expert_name(tail)
    if w is not None:
        return f"model.layers.{block}.mlp.shared_experts.{w}"
    w = dense_ffn_name(tail)
    if w is not None:
        return f"model.layers.{block}.mlp.{w}"
    attn = tail[len("attention.") :] if tail.startswith("attention.") else None
    if attn in GDN_PROJ:
        return f"model.layers.{block}.self_attn.wqkv_gate"
    if attn == "wo":
        return f"model.layers.{block}.self_attn.o_proj"
    return None


def scale_name(weight: str, kind: str) -> str:
    base = weight.removesuffix(".weight")
    return f"{base}.{kind}"


@dataclass
class Plan:
    out: list[OutTensor] = field(default_factory=list)
    keys: dict[str, str] = field(default_factory=dict)  # weight -> Hessian key
    modules: list[str] = field(default_factory=list)  # mxfp4_dense_modules
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.out)


def plan_tensors(tensors: list[SrcTensor], hybrid: HybridMap, mode: str) -> Plan:
    """The output tensor stream for one mode, in source order."""
    plan = Plan()
    for t in tensors:
        action, key = decide(hybrid, t.name, mode)
        plan.counts[action] = plan.counts.get(action, 0) + 1
        if action == "drop":
            continue
        if action == "copy":
            if t.dtype not in WRITABLE:
                raise ValueError(f"{t.name}: {t.dtype} is not writable")
            plan.out.append(OutTensor(t.name, t.dtype, t.shape, t, "copy"))
            continue
        if len(t.shape) != 2 or t.dtype != torch.bfloat16:
            raise ValueError(
                f"{t.name}: {action} needs a 2-D bf16 weight, got "
                f"{t.dtype} {tuple(t.shape)}"
            )
        n, k = t.shape
        if k % GROUP:
            raise ValueError(f"{t.name}: K={k} is not a multiple of {GROUP}")
        if action == "dummy_s":
            plan.out.append(OutTensor(t.name, t.dtype, t.shape, t, "copy"))
            plan.out.append(
                OutTensor(
                    scale_name(t.name, "qscale_weight"),
                    torch.float32,
                    (n, k // GROUP),
                    t,
                    "dummy_s",
                )
            )
        elif action == "mxfp8_w":
            plan.out.append(
                OutTensor(t.name, torch.float8_e4m3fn, (n, k), t, "mxfp8_w")
            )
            plan.out.append(
                OutTensor(
                    scale_name(t.name, "qscale_weight"),
                    torch.float32,
                    (n, k // GROUP),
                    t,
                    "mxfp8_s",
                )
            )
        elif action == "mxfp4_w":
            plan.out.append(OutTensor(t.name, torch.uint8, (n, k // 2), t, "mxfp4_w"))
            plan.out.append(
                OutTensor(
                    scale_name(t.name, "weight_scale"),
                    torch.uint8,
                    (n, k // GROUP),
                    t,
                    "mxfp4_s",
                )
            )
            prefix = vllm_prefix(hybrid, t.name)
            if prefix is not None:
                plan.modules.append(prefix)
        else:  # pragma: no cover - decide returns only the actions above
            raise ValueError(f"{t.name}: unknown action {action}")
        if key is not None:
            plan.keys[t.name] = key
    for o in plan.out:
        if o.dtype not in WRITABLE:  # pragma: no cover - defensive
            raise ValueError(f"{o.name}: {ST_NAMES.get(o.dtype)} is not writable")
    return plan


def pack(stream: list[OutTensor], limit: int) -> list[OutFile]:
    """Cut the stream into shards, keeping a weight with its scale."""
    files: list[OutFile] = []
    cur = OutFile()
    size = 0
    for t in stream:
        if cur.tensors and size + t.nbytes > limit and not t.kind.endswith("_s"):
            files.append(cur)
            cur, size = OutFile(), 0
        cur.tensors.append(t)
        size += t.nbytes
    if cur.tensors:
        files.append(cur)
    return files


class Quantizer:
    """Makes output tensors from their sources, one source tensor at a time."""

    def __init__(
        self,
        reader: Reader,
        plan: Plan,
        calib: Path | None,
        device: str,
        damp: float,
        gptq: bool,
        low: float,
        high: float,
    ) -> None:
        self.reader = reader
        self.plan = plan
        self.calib = calib
        self.device = device
        self.damp = damp
        self.gptq = gptq
        self.low, self.high = low, high
        self.diag: dict[str, dict] = {}
        self.stats = {"copy": 0, "mxfp8": 0, "mxfp4": 0, "dummy": 0}
        self._cached: tuple[str, dict] | None = None

    def hessian(self, key: str | None) -> torch.Tensor | None:
        if self.calib is None or key is None:
            return None
        path = Path(self.calib) / f"{key}.pt"
        if not path.exists():
            log(f"calibration: {path.name} missing, data-free for this tensor")
            return None
        return torch.load(path, map_location="cpu")["H"].to(torch.float32)

    def _quantized(self, t: SrcTensor, fp4: bool) -> dict:
        if self._cached is not None and self._cached[0] == t.name:
            return self._cached[1]
        wait_for_memory(self.low, self.high)
        n, k = t.shape
        H = self.hessian(self.plan.keys.get(t.name))
        if H is not None:
            if tuple(H.shape) != (k, k):
                log(f"{t.name}: Hessian {tuple(H.shape)} vs K={k}, data-free")
                H = None
            else:
                H = H.to(self.device, torch.float32)
        diag = None if H is None else torch.diagonal(H).clone()
        w = self.reader.tensor(t).to(self.device, torch.float32)
        t0 = time.time()
        use_gptq = H is not None and self.gptq
        if fp4:
            if use_gptq:
                w_q, w_s = quantize_mxfp4_gptq(w, H, self.damp)
            else:
                w_q, w_s = quantize_mxfp4_rtn(w, diag)
        elif use_gptq:
            w_q, w_s = quantize_mxfp8_gptq(w, H, self.damp)
        else:
            w_q, w_s = fp8_e4m3_values_and_quant(w, diag)
        err = rel_error(w, w_q, w_s, diag, fp4)
        self.diag[t.name] = {
            "shape": [n, k],
            "format": "mxfp4" if fp4 else "mxfp8",
            "gptq": use_gptq,
            "damp": self.damp if use_gptq else None,
            "rel_mse_mean": float(err.mean()),
            "rel_mse_max": float(err.max()),
        }
        log(
            f"{t.name}: {n}x{k} {'mxfp4' if fp4 else 'mxfp8'} "
            f"{'GPTQ' if use_gptq else 'rtn'} rel err "
            f"mean {float(err.mean()):.4f} max {float(err.max()):.4f} "
            f"({time.time() - t0:.1f} s)"
        )
        result = {"w": w_q.to("cpu"), "s": w_s.to("cpu")}
        del w, H, diag, w_q, w_s, err
        self.stats["mxfp4" if fp4 else "mxfp8"] += 1
        self._cached = (t.name, result)
        return result

    def get(self, o: OutTensor) -> torch.Tensor:
        if o.kind == "copy":
            wait_for_memory(self.low, self.high)
            self.stats["copy"] += 1
            return self.reader.read(o.src)
        if o.kind == "dummy_s":
            self.stats["dummy"] += 1
            return torch.ones(o.shape, dtype=torch.float32)
        res = self._quantized(o.src, o.kind.startswith("mxfp4"))
        return res["w"] if o.kind.endswith("_w") else res["s"]


def export(args) -> None:
    src, dst = Path(args.src), Path(args.dst)
    params = json.loads((src / "params.json").read_text())
    if "hybrid_layer_pattern" not in params:
        raise SystemExit(f"{args.src}/params.json has no hybrid_layer_pattern")
    pattern = params["hybrid_layer_pattern"]
    blocks = block_map(pattern)
    hybrid = HybridMap.of(pattern, blocks)
    tensors = list_tensors(src)
    plan = plan_tensors(tensors, hybrid, args.mode)
    files = pack(plan.out, args.shard_bytes)
    n = len(files)
    total = sum(f.nbytes for f in files)
    log(
        f"{len(tensors)} source tensors {plan.counts}; {n} shards, "
        f"{total / 1e9:.2f} GB written; mode {args.mode}; "
        f"{len(set(plan.modules))} MXFP4 modules; "
        f"MemAvailable {mem_available():.1f} GiB"
    )
    dst.mkdir(parents=True, exist_ok=True)
    reader = Reader()
    quantizer = Quantizer(
        reader,
        plan,
        args.calib,
        args.device,
        args.gptq_damp,
        not args.no_gptq,
        args.min_avail,
        args.min_avail + 6.0,
    )
    names = [f"consolidated-{i + 1:05d}-of-{n:05d}.safetensors" for i in range(n)]
    weight_map: dict[str, str] = {}
    t_start = time.time()
    for i, (f, name) in enumerate(zip(files, names)):
        for t in f.tensors:
            weight_map[t.name] = name
        path = dst / name
        if path.exists() and path.stat().st_size == _file_size(f):
            log(f"{name}: exists, skipped")
            continue
        t0 = time.time()
        writer = StreamWriter(path, f.tensors)
        for j, t in enumerate(f.tensors):
            writer.write(t.name, quantizer.get(t))
            if j % 512 == 0:
                log(f"{name} {j + 1}/{len(f.tensors)} {t.name}")
        writer.close()
        log(
            f"{name}: {f.nbytes / 1e9:.2f} GB in {time.time() - t0:.0f} s "
            f"({i + 1}/{n}); elapsed {time.time() - t_start:.0f} s"
        )
    reader.close()

    index = {
        "metadata": {"total_size": total},
        "weight_map": dict(sorted(weight_map.items())),
    }
    (dst / "consolidated.safetensors.index.json").write_text(
        json.dumps(index, indent=2) + "\n"
    )
    gptq = args.calib is not None and not args.no_gptq
    qcfg = dict(params.get("quantization") or {})
    if plan.modules:
        qcfg["mxfp4_dense_modules"] = sorted(set(plan.modules))
    params["quantization"] = qcfg
    params["strix_export"] = {
        "mode": args.mode,
        "group_size": GROUP,
        "mxfp8_layout": "e4m3 weight [N, K] + f32 qscale_weight [N, K/32] "
        "(exact power of two)",
        "mxfp4_layout": "packed e2m1 weight [N, K/2] (low nibble even k) + "
        "u8 e8m0 weight_scale [N, K/32]",
        "calibrated": args.calib is not None,
        "gptq": gptq,
    }
    (dst / "params.json").write_text(json.dumps(params, indent=2) + "\n")
    for p in sorted(src.iterdir()):
        if p.name.startswith("consolidated") or p.name in ("params.json", ".cache"):
            continue
        target = dst / p.name
        if p.is_dir():
            shutil.copytree(p, target, dirs_exist_ok=True)
        else:
            shutil.copy2(p, target)
    (dst / "quant_diagnostics.json").write_text(
        json.dumps(
            {
                "mode": args.mode,
                "calib": None if args.calib is None else str(args.calib),
                "gptq": gptq,
                "gptq_damp": args.gptq_damp,
                "group_size": GROUP,
                "tensors": {k: quantizer.diag[k] for k in sorted(quantizer.diag)},
            },
            indent=2,
        )
        + "\n"
    )
    log(
        f"done in {time.time() - t_start:.0f} s: {total / 1e9:.2f} GB, "
        f"stats {quantizer.stats}, {len(quantizer.diag)} quantized tensors "
        f"with diagnostics"
    )
    if len(quantizer.diag) < plan.counts.get("mxfp8_w", 0) + plan.counts.get(
        "mxfp4_w", 0
    ):
        log("note: shards that already existed were skipped, so their tensors "
            "have no diagnostics entry")


# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    cap = sub.add_parser("capture", help="record the per-projection Hessians")
    cap.add_argument(
        "--model", required=True,
        help="base checkpoint (/models/NemoChonk-Nano-95B-A7B-Preview)",
    )
    cap.add_argument(
        "--corpus", default=os.environ.get("STRIX_WIKITEXT"),
        help="directory holding wiki.{train,valid,test}.raw",
    )
    cap.add_argument("--out", required=True, type=Path,
                     help="calibration output directory")
    cap.add_argument("--samples", type=int, default=64)
    cap.add_argument("--seq-len", type=int, default=2048)
    cap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    cap.add_argument("--max-num-batched-tokens", type=int, default=8192)
    cap.add_argument("--tokenizer-mode", default="mistral")
    cap.add_argument("--config-format", default="mistral")
    cap.add_argument("--load-format", default="mistral")
    cap.add_argument("--safetensors-load-strategy", default="lazy")
    cap.add_argument(
        "--use-train", action="store_true",
        help="calibrate on wiki.train.raw only (the default order is train, "
             "valid, test, so the held-out split stays unseen)",
    )
    cap.set_defaults(func=capture)

    exp = sub.add_parser("export", help="write a quantized checkpoint")
    exp.add_argument("--src", required=True)
    exp.add_argument("--dst", required=True)
    exp.add_argument("--calib", type=Path,
                     help="capture output; without it the export is data-free")
    exp.add_argument("--mode", required=True, choices=("w8", "mixed", "w4"))
    exp.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    exp.add_argument("--gptq-damp", type=float, default=0.01)
    exp.add_argument("--no-gptq", action="store_true",
                     help="diagonal-Hessian scale search only, no OBS sweep")
    exp.add_argument("--shard-bytes", type=int, default=20 * 10**9)
    exp.add_argument("--min-avail", type=float, default=8.0,
                     help="GiB; pause while MemAvailable is below this")
    exp.set_defaults(func=export)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
