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

from strix_vllm import disabled, npu
from strix_vllm.models.qwen4 import npu as shared

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "4096")
_SIZES = npu.sizes("2048,3072,4096,6144,7168,8192")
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
# STRIX_NPU_STATS=<file>: one JSON line per bank-loop step with the runtimes'
# counter deltas (context switches inside each runtime) and the kicks that went
# to another runtime than the kick before (the switches between runtimes'
# contexts, which no runtime counts).
_STATS = os.environ.get("STRIX_NPU_STATS") or ""


class _State:
    runtimes: list | None = None  # one holding both K halves, or one per half
    failed = False
    layers: set[int] = set()  # GDN layer indices resident on the NPU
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
    """(w_q uint8 [N, K], w_s) for a W8A16 module, or None."""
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
    if w is not None and w.dim() == 2:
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


def _dequant_w4_awq(w_q: torch.Tensor, w_s: torch.Tensor, w_zp: torch.Tensor, gs: int) -> torch.Tensor:
    """Unpacks RDNA/ExLlama skinny int8 [N, K//2] + zp into bf16 [N, K]."""
    n, k = w_q.shape[0], w_q.shape[1] * 2
    g = w_s.shape[1]
    packed_i32 = w_q.contiguous().view(torch.int32)
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=w_q.device)
    nibbles = ((packed_i32.unsqueeze(-1) >> shifts) & 0xF).reshape(n, k)
    if w_zp.shape[0] * 8 == n and w_zp.shape[1] == g:
        row_idx = torch.arange(n, dtype=torch.long, device=w_zp.device)
        zp_shifts = ((row_idx % 8) * 4).to(torch.int32)[:, None]
        zp = (w_zp[row_idx // 8] >> zp_shifts) & 0xF
    elif w_zp.shape[0] == n and w_zp.shape[1] * 8 == g:
        col_idx = torch.arange(g, dtype=torch.long, device=w_zp.device)
        zp_shifts = ((col_idx % 8) * 4).to(torch.int32)[None, :]
        zp = (w_zp[:, col_idx // 8] >> zp_shifts) & 0xF
    else:
        raise RuntimeError(f"unsupported W4A16 zero-point shape {tuple(w_zp.shape)} for N={n}, G={g}")
    return ((nibbles.view(n, g, gs) - zp.unsqueeze(-1)).float() * w_s.float().unsqueeze(-1)).reshape(n, k).to(torch.bfloat16)


def _module_npu_weight(mod) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """Extracts an NPU-loadable bf16 [N, K] tensor or (codes, scales) pair."""
    spec = _module_spec(mod)
    if spec is None:
        return None
    n, k, kind = spec
    if kind == "bf16":
        return mod.weight
    if kind == "fp8":
        w = mod.weight
        bs = getattr(mod, "weight_scale_inv", None)
        if bs is None:
            bs = getattr(mod, "weight_scale")
        if bs.dim() == 2 and bs.shape != (n, 1) and bs.numel() != n:
            if n % bs.shape[0] or k % bs.shape[1]:
                return None
            bh, bw = n // bs.shape[0], k // bs.shape[1]
            return (w.float().view(bs.shape[0], bh, bs.shape[1], bw) * bs.float()[:, None, :, None]).reshape(n, k).to(torch.bfloat16)
        return (w.float() * bs.float().reshape(-1, 1)).to(torch.bfloat16)
    if kind == "w8a8":
        return mod.weight, mod.weight_scale.detach().to(torch.float32).reshape(-1)
    if kind == "w8a16":
        w_q, w_s = _w8_packed_params(mod)
        if w_s.dim() == 1 or w_s.numel() == n:
            return w_q, w_s.detach().to(torch.float32).reshape(-1)
        g = w_s.shape[1]
        return ((w_q.to(torch.int16) - 128).float().view(n, g, k // g) * w_s.float().unsqueeze(-1)).reshape(n, k).to(torch.bfloat16)
    if kind == "w4a16":
        w_q, w_s, w_zp, gs = _w4_params(mod)
        if w_zp is None:
            return torch.ops.strix.w4a16_dequant(w_q, w_s, gs)
        return _dequant_w4_awq(w_q, w_s, w_zp, gs)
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


def enabled() -> bool:
    """On where the NPU is usable (npu.unavailable() is None) or forced with
    STRIX_ENABLE=npu; STRIX_DISABLE=npu turns it off."""
    return not disabled("npu") and (npu.forced() or npu.unavailable() is None)


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.strix_vllm.models.qwen3_5.npu")


def _weight(layer) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """The GDN layer's fused [qkvz | ba] projection weight, or None."""
    if not _weight_supported(layer):
        return None
    qkvz, ba = _layer_modules(layer)
    w0, w1 = _module_npu_weight(qkvz), _module_npu_weight(ba)
    if w0 is None or w1 is None:
        return None
    if not isinstance(w0, tuple) and not isinstance(w1, tuple):
        return torch.cat([w0, w1])
    return _cat_i8_parts([w0, w1])


def _open(model) -> list | None:
    """The runtime(s) holding every GDN layer from 1 (1 chunk at K=2048 or 2 K halves at K=5120)."""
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
        weights = {}
        for idx, layer in enumerate(model.layers):
            if idx != 0 and _weight_supported(layer):
                weights[idx] = lambda layer=layer: _weight(layer)
        if not weights:
            raise RuntimeError("no supported GDN projection weights")
        runtimes = open_runtimes(weights)
        pinned = sum(rt.pinned_bytes for rt in runtimes)
        npu.reserve_for_kv_sizing(pinned)
        _State.layers = set(weights)
        _State.wake_layer = min(weights)
        _State.k = runtimes[0].k
        _State.wake_x = torch.zeros((_SIZES[0], _State.k), dtype=torch.bfloat16, device="cuda")
        _State.runtimes = runtimes
        chunks = 2 if (len(runtimes) == 2 or runtimes[0].banks >= 4) else 1
        mode = (f"one runtime (K={_State.k})" if chunks == 1
                else f"two K halves on {'two runtimes' if len(runtimes) == 2 else 'one runtime'}")
        log.info(
            "libstrix: npu prefill on (Qwen3.5): %d GDN layers, %s, two banks of <= %d rows, "
            "from %d tokens, %.2f GiB pinned", len(weights), mode, _ROWS_MAX, _MIN_TOKENS, pinned / 2**30,
        )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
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


def _slice_w(w, half: int, k_chunk: int):
    lo, hi = half * k_chunk, (half + 1) * k_chunk
    if isinstance(w, tuple):
        codes, scales = w
        return codes[:, lo:hi].contiguous(), scales
    return w[:, lo:hi].contiguous()


def open_runtimes(weights: dict, pci: str | None = None, half_runtimes: bool | None = None) -> list:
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
            yield idx, npu.GDN_IN, _slice_w(w_cur, half, npu.K) if two_chunk else w_cur

    def both():
        for i, (idx, w) in enumerate(weights.items()):
            w_cur = w0 if i == 0 else (w() if callable(w) else w)
            for half in (0, 1):
                yield idx + half * _HALF1, npu.GDN_IN, _slice_w(w_cur, half, npu.K)

    try:
        if not two_chunk:
            runtimes.append(npu.NpuRuntime.open(_ROWS_MAX, entries(0), pci, banks=2, k=k_total))
        elif split:
            for half in (0, 1):
                runtimes.append(npu.NpuRuntime.open(_ROWS_MAX, entries(half), pci, banks=2))
        else:
            runtimes.append(npu.NpuRuntime.open(_ROWS_MAX, both(), pci, banks=4))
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


def _assemble(ws: tuple, x: torch.Tensor, k: int, seqs: tuple, bank: int) -> tuple:
    """[in_proj_qkvz | in_proj_ba] for x: rows < k from the two NPU halves (half
    0's epilogue writes bf16, half 1's adds its fp32 values and rounds once), the
    rest computed by the GPU straight into the result."""
    return tuple(_group().assemble_q35(list(ws), x, k, list(seqs), bank))


def _assemble_layer(layer, x: torch.Tensor, k: int, seqs: tuple, bank: int) -> tuple:
    """NPU rows [:k] + GPU tail rows [k:], supporting both bf16 and quantized modules."""
    mods = (layer.linear_attn.in_proj_qkvz, layer.linear_attn.in_proj_ba)
    ws = tuple(getattr(m, "weight", None) for m in mods)
    if all(w is not None and w.dtype == torch.bfloat16 for w in ws):
        return _assemble(ws, x, k, seqs, bank)
    m = x.shape[0]
    outs = [
        torch.empty((m, _module_spec(mod)[0]), dtype=x.dtype, device=x.device)
        for mod in mods
    ]
    if k < m:
        tail_x = x[k:]
        for out, mod in zip(outs, mods):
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
    return layer.self_attn(hidden_states=normed, positions=positions)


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


def _layer_body(layer, normed, residual, positions, given):
    """Qwen3NextDecoderLayer.forward after its input_layernorm: the mixer runs
    eagerly (custom ops, the NPU stand-ins, the bank's forward context), the
    dense tail through the (optionally compiled) `_tail`, and MoE layers via
    `_tail_fn`."""
    hidden = _mixer(layer, normed, positions, given)
    if not _COMPILE or not hasattr(layer.mlp, "gate_up_proj"):
        return _tail_fn(layer, hidden, residual)
    return _tail(layer, hidden, residual)


def _pre_norm(layer, hidden, residual):
    if residual is None:
        return layer.input_layernorm(hidden), hidden
    return layer.input_layernorm(hidden, residual)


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
        h, r = layers[0](positions=positions, hidden_states=hidden, residual=None)
        if 1 in aux_layers:
            aux[1] = [h + r]
        rt_a.wait(wake, 0)
        rt_a.retire(wake, 0)
        wake_pending = False

        ctx = shared._bank_contexts(a, n)
        pos = [positions[..., sl] for sl in rows]
        state = [(h[rows[b]], None if r is None else r[rows[b]]) for b in (0, 1)]

        def premix(b, layer):
            """Norm of `layer`'s input for bank b, and that projection's NPU kick."""
            hidden_b, res = state[b]
            normed, res = _head(layer, hidden_b, res)
            k = _rows(normed.shape[0]) if layer.layer_idx in _State.layers else 0
            pre[b] = (normed, res, _kick(normed[:k], layer.layer_idx, b) if k else None, k)

        for b in (0, 1):
            premix(b, layers[1])

        for idx in range(1, len(layers)):
            layer = layers[idx]
            nxt = layers[idx + 1] if idx + 1 < len(layers) else None
            for b in (0, 1):
                normed, res, seqs, k = pre[b]
                pre[b] = None
                given = None if seqs is None else _assemble_layer(layer, normed, k, seqs, b)
                with override_forward_context(ctx[b]):
                    state[b] = _layer_body(layer, normed, res, pos[b], given)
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

    deltas = [
        {k: v - before.get(k, 0) for k, v in rt.counters().items()}
        for rt, before in zip(_State.runtimes, stats["counters"])
    ]
    inside = sum(d.get("context_switches", 0) for d in deltas)
    between = _runtime_switches() - stats["runtime_switches"]
    line = {
        "model": "qwen3_5", "tokens": n, "bank_a": a, "runtimes": len(_State.runtimes),
        "counters": deltas, "context_switches": inside, "runtime_switches": between,
        "switches": inside + between, "wall_ms": (time.perf_counter() - stats["t0"]) * 1e3,
    }
    with open(_STATS, "a") as f:
        f.write(json.dumps(line) + "\n")


def register() -> None:
    if not enabled():
        return
    import importlib

    patched = 0
    # vLLM's registry loads Qwen3.5 from vllm.models.qwen3_5 (per-platform:
    # amd/model.py on ROCm); vllm.model_executor.models.qwen3_5 is the
    # torch.compile version other platforms keep. Hook whichever exist.
    for module, names in (
        (
            "vllm.models.qwen3_5",
            (
                "Qwen3_5ForConditionalGeneration",
                "Qwen3_5ForCausalLM",
                "Qwen3_5MoeForConditionalGeneration",
                "Qwen3_5MoeForCausalLM",
            ),
        ),
        (
            "vllm.model_executor.models.qwen3_5",
            (
                "Qwen3_5ForConditionalGeneration",
                "Qwen3_5ForCausalLM",
                "Qwen3_5MoeForConditionalGeneration",
                "Qwen3_5MoeForCausalLM",
            ),
        ),
    ):
        try:
            mod = importlib.import_module(module)
        except ImportError:
            continue
        for name in names:
            cls = getattr(mod, name, None)
            if cls is not None and not getattr(cls, "_strix_npu", False):
                _patch(cls)
                patched += 1
    if not patched:
        return
    _logger().info("libstrix: npu prefill patch installed for Qwen3.5 (%s)", "STRIX_ENABLE=npu" if npu.forced() else f"{npu.DEVICE} found")


def _patch(cls) -> None:
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    orig = cls.forward

    def patched(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        inner = self.language_model.model if hasattr(self, "language_model") else self.model
        n = positions.shape[-1]
        st = shared._State.step
        long_step = (
            n >= _MIN_TOKENS
            # The served engine with an MTP draft calls the target with the
            # embeddings pre-computed (input_ids None) and a placeholder
            # intermediate_tensors; the bank loop takes inputs_embeds directly.
            # Non-first pipeline ranks pass neither ids nor embeds and stay
            # on the GPU path.
            and (input_ids is not None or inputs_embeds is not None)
            and not torch.cuda.is_current_stream_capturing()
        )
        if long_step:
            _open(inner)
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
        return orig(self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

    cls.forward = npu.releases_kv_reserve(patched)
    cls._strix_npu = True
