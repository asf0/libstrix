# SPDX-License-Identifier: GPL-3.0-only
"""Unified Hybrid 3-Site 2-Bank NPU Super-Pipeline (STRIX_NPU_QWEN4_MODE=banks3)
for Qwen4Exp (auto-selected for hidden_size == 2048, e.g. Qwen4-35B-A3B).

Registers ALL decoder layers (including PLE layers 0..first_bank_layer-1) in a
SINGLE NpuRuntime (shape GDN_IN, native K = hidden_size = 2048, banks = 3) with
ONE warmed program row count `prog` per step (zero hardware context switches):

  - Hybrid unsplit fast-path (STRIX_NPU_MIN_TOKENS <= N <
    STRIX_NPU_BANKS3_MIN_TOKENS, default 2,048..4,095; or any non-splittable
    step such as MTP draft rows or misaligned query_start_loc):
    Runs ALL layers via row-split in_proj/out_proj + 2-bank async shared_expert
    on the same 3-bank runtime (zero extra pinned memory).

  - 2-bank 3-site super-pipeline (splittable steps with N >=
    STRIX_NPU_BANKS3_MIN_TOKENS, default 4,096):
    Layers 0..first_bank_layer-1 (PLE layers 0 and 1) run unsplit with row-split
    in_proj (Bank 0) & out_proj (Banks 0 & 2) + 2-bank async shared_expert
    (Banks 0 & 1) at the EXACT SAME `prog` as the 2-bank loop (zero context
    switches; layer 0 warms & selects `prog`, so no dummy wake chain is needed).
    From layer `first_bank_layer` (layer 2) onward, every one of the 6 NPU
    chains per layer runs 100% hidden behind independent GPU work with zero bank
    collisions:

  Top-of-layer invariant (layer idx):
    Bank 0 = in_proj(idx, 0) (done or finishing)
    Bank 1 = in_proj(idx, 1) (in flight)
    Bank 2 = FREE

  Step 1 (Bank 0 mixer core + kick out_proj_0):
    wait + assemble in_proj(idx, 0) [Bank 0], retire Bank 0
    mixer_core(idx, 0) on GPU (captures core_out_0 via _CaptureOutProj)
    kick out_proj(idx, 0) halves onto [Bank 0, Bank 2]

  Step 2 (Bank 1 mixer core + assemble out_proj_0 + kick out_proj_1):
    wait + assemble in_proj(idx, 1) [Bank 1], retire Bank 1
    mixer_core(idx, 1) on GPU (hides out_proj_0 100%; captures core_out_1)
    wait + assemble out_proj(idx, 0) [Banks 0 & 2], retire Banks 0 & 2
    kick out_proj(idx, 1) halves onto [Bank 0, Bank 2]

  Step 3 (Bank 0 HC + shared_0 + MoE_0 + premix(idx+1, 0)):
    mlp_hc.combine_and_mix(0) on GPU (hides out_proj_1 100%)
    wait + assemble out_proj(idx, 1) [Banks 0 & 2], retire Banks 0 & 2
    mlp(0): kicks shared(idx, 0) on [Bank 1], routed MoE(0) hides it 100%,
            waits + finishes + retires Bank 1
    deepstack / aux_hidden_state for bank 0
    if nxt: premix(0, nxt) -> kick in_proj(idx+1, 0) on [Bank 0]

  Step 4 (Bank 1 HC + shared_1 + MoE_1 + premix(idx+1, 1)):
    mlp_hc.combine_and_mix(1) on GPU
    mlp(1): kicks shared(idx, 1) on [Bank 2], routed MoE(1) hides BOTH
            in_proj(idx+1, 0) AND shared(idx, 1) 100%, waits + retires Bank 2
    deepstack / aux_hidden_state for bank 1
    if nxt: premix(1, nxt) -> kick in_proj(idx+1, 1) on [Bank 1]

Works on bf16, FP8 (bf16 dense linears), GPTQ-Int4 (bf16 dense linears), and
W8A8 (excess-128 uint8 / int8 + weight_scale loaded losslessly via add_layer_i8).
"""

from __future__ import annotations

from contextlib import nullcontext
import json
import os
import time
from typing import ClassVar

import torch
import torch.nn.functional as F

from strix_vllm import npu
from strix_vllm.models.qwen4 import npu as q4
from strix_vllm.models.qwen4 import unsplit_npu as u4
from strix_vllm.models.qwen4.abliteration import combine_pending, project_post_layer

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "2048")
_BANKS3_MIN_TOKENS = int(os.environ.get("STRIX_NPU_BANKS3_MIN_TOKENS") or "4096")
_IN_PROJ_ON = os.environ.get("STRIX_NPU_IN_PROJ", "1") not in ("", "0")
_SHARED_ON = os.environ.get("STRIX_NPU_SHARED", "1") not in ("", "0")
_OUT_PROJ_ON = os.environ.get("STRIX_NPU_OUT_PROJ", "1") not in ("", "0")
_INDEXER = os.environ.get("STRIX_NPU_INDEXER", "1") not in ("", "0")
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS") or "2000")
_GPU_ONLY = os.environ.get("STRIX_NPU_GPU_ONLY", "0") != "0"
_DEBUG = os.environ.get("STRIX_NPU_DEBUG", "") not in ("", "0")
_STATS = os.environ.get("STRIX_NPU_STATS") or ""

# Disjoint layer-id spaces inside the single GDN_IN runtime (layer_idx < 1000).
_IN_ID = 0
_SHARED_ID = 1000
_OUT0_ID = 2000
_OUT1_ID = 3000

# NpuRuntime supports rows_max + at most kMaxRowVariants (4) smaller variants = 5 total.
# Defaults cover 2k (1024), 4k (2048), 8k (4096), ~8.9k served TTFT (4608), and 16k (8192).
_MAX_SIZES = 5
_DEFAULT_SIZES = "1024,2048,4096,4608,8192"


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.strix_vllm.models.qwen4.banks3_npu")


def _resolve_sizes() -> tuple[int, ...]:
    raw = os.environ.get("STRIX_NPU_BANKS3_SIZES", "").strip()
    vals = npu.sizes(raw or _DEFAULT_SIZES, var="STRIX_NPU_BANKS3_SIZES")
    if any(v % npu.ROW_GRANULARITY for v in vals):
        raise ValueError(
            f"STRIX_NPU_BANKS3_SIZES: row counts must be multiples of {npu.ROW_GRANULARITY}, got {vals}"
        )
    if len(vals) > _MAX_SIZES:
        _logger().warning(
            "libstrix: STRIX_NPU_BANKS3_SIZES has %d entries (> %d max variants); keeping first %d + max",
            len(vals), _MAX_SIZES, _MAX_SIZES - 1,
        )
        vals = tuple(vals[: _MAX_SIZES - 1]) + (vals[-1],)
    return tuple(vals)


def pick_split(n: int, sizes: tuple[int, ...]) -> tuple[int, int]:
    """(a, prog) for a step of `n` tokens split into [0, a) and [a, n).

    `a` is near n / 2 rounded to a multiple of 64 (GDN FLA_CHUNK_SIZE, also a
    multiple of npu.ROW_GRANULARITY = 16) when n >= 128 so internal GDN
    prefix-cache checkpoints stay 64-token aligned in Bank 1.
    `prog` is the smallest warmed program size >= max(a, n - a) (or sizes[-1]
    when n > 2 * sizes[-1], in which case rows past `prog` run on GPU).
    Both banks share `prog` so the step has zero hardware context switches."""
    g = 64 if n >= 128 else npu.ROW_GRANULARITY
    if n < 2 * npu.ROW_GRANULARITY or not sizes:
        return 0, 0
    a = ((n // 2 + g // 2) // g) * g
    a = max(g, min(n - npu.ROW_GRANULARITY, a))
    need = max(a, n - a)
    for p in sizes:
        if p >= need:
            return a, p
    return a, sizes[-1]


def _checkpoints_bank_compatible(ib, a: int) -> bool:
    """Whether every internal Mamba prefill checkpoint remains 64-token aligned
    (and >= 64) after splitting the step into [0, a) and [a, n)."""
    ckpts = getattr(ib, "mamba_prefill_checkpoints", None)
    if not ckpts:
        return True
    qsl = ib.query_start_loc_np
    for row_map in ckpts.values():
        for req_row, (ckpt_off, _slot) in row_map.items():
            rt0, rt1 = int(qsl[req_row]), int(qsl[req_row + 1])
            if rt0 < a < rt1 and ckpt_off > a - rt0:
                local_off = ckpt_off - (a - rt0)
                if local_off < 64 or (local_off % 64) != 0:
                    return False
    return True


def _first_bank_layer(model) -> int:
    """First layer index after any PLE layer (2 on Qwen4-35B-A3B)."""
    ple = [idx for idx, layer in enumerate(model.layers) if getattr(layer, "ple", None) is not None]
    return max(ple) + 1 if ple else 0


class _State:
    rt = None
    group_in = None     # 1-chunk NpuGroup for fused 2-dest in_proj epilogue
    group_out2 = None   # 2-chunk NpuGroup (banks 0 & 2) for fused 2-half out_proj epilogue
    k = 2048
    failed = False
    first_bank_layer = 2
    sizes: ClassVar[tuple[int, ...]] = ()
    wake_lid: int | None = None
    wake_x: torch.Tensor | None = None
    in_layers: ClassVar[dict[int, tuple]] = {}      # idx -> tuple of linears
    shared_layers: ClassVar[dict[int, tuple]] = {}  # idx -> (sh_mod, n_out, is_bf16)
    out_layers: ClassVar[dict[int, tuple]] = {}     # idx -> (linear_mod, n_halves, is_bf16)


def _runtime(model):
    """Opens the single GDN_IN 3-bank NPU runtime on first long step (vLLM's
    startup profile run, so pinned memory is counted before KV cache sizing)."""
    if _State.rt is not None or _State.failed:
        return _State.rt
    log = _logger()
    rt = None
    try:
        why = npu.util_blocks()
        if why:
            raise RuntimeError(why)
        sizes = _resolve_sizes()
        rows_max = sizes[-1]

        rt_k = int(model.config.hidden_size)
        if not npu.valid_k(rt_k):
            raise RuntimeError(f"hidden_size={rt_k} is not a native NPU K width")
        pitch = npu.pitch(npu.GDN_IN)
        first_bank = _first_bank_layer(model)

        in_plan: list[tuple[int, tuple]] = []
        sh_plan: list[tuple[int, object]] = []
        out_plan: list[tuple[int, object, int]] = []
        for idx, layer in enumerate(model.layers):
            if _IN_PROJ_ON:
                mods = u4._in_proj_mods(layer, rt_k, pitch, include_indexer=_INDEXER)
                if mods is not None:
                    in_plan.append((idx, mods))
            if _SHARED_ON:
                sh = u4._shared_mod(layer, rt_k, pitch)
                if sh is not None:
                    sh_plan.append((idx, sh))
            if _OUT_PROJ_ON:
                got = u4._out_proj_mod(layer, rt_k, pitch)
                if got is not None:
                    out_plan.append((idx, got[0], got[1]))

        if not in_plan and not sh_plan and not out_plan:
            raise RuntimeError(f"no supported K={rt_k} projections for banks3 NPU offload")

        site_l1 = {"in_proj": 0.0, "shared": 0.0, "out_proj": 0.0}
        first_lid: int | None = None

        def entries():
            nonlocal first_lid
            # Stream one weight at a time so the startup profile run's peak GPU
            # memory does not hold copies of all layers simultaneously.
            for idx, mods in in_plan:
                w = u4._pack_mods_weight(mods)
                site_l1["in_proj"] = max(site_l1["in_proj"], u4._weight_max_l1(w))
                lid = _IN_ID + idx
                if first_lid is None:
                    first_lid = lid
                yield lid, npu.GDN_IN, w
            for idx, sh in sh_plan:
                w = u4._pack_mods_weight((sh.gate_up_proj,))
                site_l1["shared"] = max(site_l1["shared"], u4._weight_max_l1(w))
                lid = _SHARED_ID + idx
                if first_lid is None:
                    first_lid = lid
                yield lid, npu.GDN_IN, w
            for idx, mod, n_halves in out_plan:
                for h in range(n_halves):
                    w = u4._half_weight(mod, h, rt_k)
                    site_l1["out_proj"] = max(site_l1["out_proj"], u4._weight_max_l1(w))
                    lid = (_OUT0_ID if h == 0 else _OUT1_ID) + idx
                    if first_lid is None:
                        first_lid = lid
                    yield lid, npu.GDN_IN, w

        rt = npu.NpuRuntime.open(
            rows_max, entries(), npu.pci(), banks=3, keepalive_ms=_KEEPALIVE_MS, k=rt_k,
        )
        group_in = torch.classes.strix.NpuGroup(
            [rt.c_rt], [0], [1], [0], [0], "vllm.strix_vllm.models.qwen4.banks3_npu", False, _DEBUG,
        )
        group_in.set_fused(npu.fused_epilogue(), False)

        # 2-half out_proj runs half 0 on bank 0 and half 1 on bank 2 (bank_of(c, 0) = boff[c]).
        group_out2 = None
        if any(nh == 2 for _, _, nh in out_plan):
            group_out2 = torch.classes.strix.NpuGroup(
                [rt.c_rt, rt.c_rt], [_OUT0_ID, _OUT1_ID], [3, 3], [0, 2], [0, rt_k],
                "vllm.strix_vllm.models.qwen4.banks3_npu", False, _DEBUG,
            )
            group_out2.set_fused(npu.fused_epilogue(), False)

        # Warm every program size on all 3 banks once so all hardware contexts
        # exist before the first request (~180 ms each on first build).
        assert first_lid is not None
        group_in.warm_rows_shape_bank(list(sizes), [npu.GDN_IN], [first_lid], 3)
        npu.reserve_for_kv_sizing(rt.pinned_bytes)
        u4._ensure_moe_output_alias()

        # Prefer a 1-panel shared layer for the wake kick during PLE layers 0..1
        # so pre-selecting `prog` costs ~0.5 ms hidden behind PLE.
        wake_lid = (_SHARED_ID + sh_plan[0][0]) if sh_plan else first_lid
        wake_x = torch.zeros((npu.ROW_GRANULARITY, rt.k), dtype=torch.bfloat16, device="cuda")

        _State.rt = rt
        _State.group_in = group_in
        _State.group_out2 = group_out2
        _State.k = rt.k
        _State.first_bank_layer = first_bank
        _State.sizes = sizes
        _State.wake_lid = wake_lid
        _State.wake_x = wake_x
        _State.in_layers = {idx: mods for idx, mods in in_plan}
        _State.shared_layers = {
            idx: (sh, int(sh.gate_up_proj.weight.shape[0]), sh.gate_up_proj.weight.dtype == torch.bfloat16)
            for idx, sh in sh_plan
        }
        _State.out_layers = {
            idx: (mod, nh, mod.weight.dtype == torch.bfloat16)
            for idx, mod, nh in out_plan
        }

        sh_str = []
        for name, l1 in site_l1.items():
            if l1 > 0:
                sh_str.append(f"{name}={npu.shift_for(127.0 * l1)}")
        actual_shift = rt.shift.get(npu.GDN_IN, -1)
        keepalive = _KEEPALIVE_MS > 0 and rt.counters() != {}
        log.info(
            "libstrix: npu prefill on (banks3, K=%d, 3 banks, 2-bank from layer %d & %d tokens): "
            "%d in_proj, %d shared, %d out_proj, indexer=%s, sizes %s, from %d tokens, "
            "shift gdn_in=%d (%s), %.2f GiB pinned, keep-alive %s",
            rt.k, first_bank, _BANKS3_MIN_TOKENS, len(_State.in_layers), len(_State.shared_layers),
            len(_State.out_layers), "on" if _INDEXER else "off", ",".join(map(str, sizes)),
            _MIN_TOKENS, actual_shift, ", ".join(sh_str) or "none", rt.pinned_bytes / 2**30,
            f"{_KEEPALIVE_MS} ms" if keepalive else "off",
        )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        _State.rt = _State.group_in = _State.group_out2 = None
        log.warning("libstrix: npu prefill off (banks3): %s", e)
        npu.close_quietly(rt)
    return _State.rt


def _kick_tracked(live_banks: dict[int, int], lid: int, x: torch.Tensor, bank: int, prog: int) -> int:
    seq = _State.rt.kick(lid, npu.GDN_IN, x, bank, prog)
    live_banks[bank] = seq
    return seq


def _retire_tracked(live_banks: dict[int, int], seq: int, bank: int) -> None:
    live_banks.pop(bank, None)
    _State.rt.retire(seq, bank)


def _abort_live_banks(live_banks: dict[int, int]) -> None:
    rt = _State.rt
    if rt is None or not live_banks:
        live_banks.clear()
        return
    for bank, seq in list(live_banks.items()):
        try:
            rt.wait(seq, bank)
            rt.retire(seq, bank)
        except Exception:  # noqa: BLE001
            pass
    live_banks.clear()


class _CaptureOutProj(torch.nn.Module):
    """Zero-cost stand-in for GDN out_proj / attention o_proj.

    Both QwenGatedDeltaNetAttention and Qwen4ExpQSAAttention / Qwen3NextAttention
    return `output` immediately after `output, _ = self.out_proj(x)` /
    `self.o_proj(x)`, so capturing `x` and returning a zero-element placeholder
    splits mixer_core cleanly from out_proj with zero extra compute."""

    def __init__(self) -> None:
        super().__init__()
        self.captured: torch.Tensor | None = None

    def forward(self, x):
        self.captured = x
        t = x if isinstance(x, torch.Tensor) else x.data
        return t.new_empty((0,)), None


def _assemble_in_proj(
    idx: int,
    sub_bank: int,
    mods: tuple,
    x: torch.Tensor,
    seq: int,
    npu_bank: int,
    k_b: int,
    ev0,
    stats_sites: list | None,
    live_banks: dict[int, int],
) -> tuple[torch.Tensor, ...]:
    """Wait + epilogue for a bank's in_proj, retiring `npu_bank` immediately."""
    rt = _State.rt
    m = x.shape[0]
    waited = False
    try:
        outs = [torch.empty((m, mod.weight.shape[0]), dtype=x.dtype, device=x.device) for mod in mods]
        if k_b < m:
            x_tail = x[k_b:]
            for out, mod in zip(outs, mods):
                u4._run_linear_tail(mod, x_tail, out[k_b:])
        ev1 = u4._record_event() if stats_sites is not None else None
        if stats_sites is not None:
            rt.wait(seq, npu_bank)
            waited = True
            ev2 = u4._record_event()
        else:
            ev2 = None
        if len(mods) >= 2 and _State.group_in.fused():
            _State.group_in.assemble_qwen4_into(idx, npu.GDN_IN, seq, npu_bank, k_b, outs)
            waited = True
        else:
            dests = []
            col = 0
            for out in outs:
                width = out.shape[1]
                dests.append((out[:k_b], col, width))
                col += width
            rt.result_into(seq, dests, npu_bank, accumulate=False, wait=(stats_sites is None))
            waited = True
        ev3 = u4._record_event() if stats_sites is not None else None
    except BaseException:
        live_banks.pop(npu_bank, None)
        u4._abort_bank(rt, seq, npu_bank, waited=waited)
        raise
    _retire_tracked(live_banks, seq, npu_bank)
    if stats_sites is not None:
        stats_sites.append(("in_proj", idx, sub_bank, m, k_b, ev0, ev1, ev2, ev3))
    return tuple(outs)


def _run_mixer_core(
    layer,
    block_input: torch.Tensor,
    positions: torch.Tensor,
    given: tuple[torch.Tensor, ...] | None,
    capture_out: bool,
) -> tuple[torch.Tensor | None, bool]:
    """Runs GDN or QSA/full attention with optional NPU `given` in_proj and
    optional `_CaptureOutProj` interception of out_proj / o_proj.

    Returns `(tensor, captured)` where `captured=True` means `tensor` is the
    captured `out_proj` / `o_proj` input (`core_out`), and `captured=False`
    means `tensor` is the final `attn_out`."""
    cap = _CaptureOutProj() if capture_out else None

    if layer.layer_type == "linear_attention":
        m = layer.linear_attn
        saved_in = (m.in_proj_qkvz, m.in_proj_ba) if given is not None else None
        saved_out = m.out_proj if cap is not None else None
        if given is not None:
            m.in_proj_qkvz, m.in_proj_ba = q4._Given(), q4._Given()
            m.in_proj_qkvz.out, m.in_proj_ba.out = given
        if cap is not None:
            m.out_proj = cap
        try:
            res = m(hidden_states=block_input)
        finally:
            if saved_in is not None:
                m.in_proj_qkvz, m.in_proj_ba = saved_in
            if saved_out is not None:
                m.out_proj = saved_out
        if cap is not None and cap.captured is not None:
            return cap.captured, True
        return res, False

    a = layer.self_attn
    idx_mod = getattr(getattr(a, "indexer", None), "index_qk_proj", None)
    saved_in = (a.qkv_proj, idx_mod) if given is not None else None
    saved_out = a.o_proj if cap is not None else None
    if given is not None:
        a.qkv_proj = q4._Given()
        a.qkv_proj.out = given[0]
        if idx_mod is not None and len(given) > 1:
            a.indexer.index_qk_proj = q4._Given()
            a.indexer.index_qk_proj.out = given[1]
    if cap is not None:
        a.o_proj = cap
    try:
        res = a(hidden_states=block_input, positions=positions)
    finally:
        if saved_in is not None:
            a.qkv_proj = saved_in[0]
            if saved_in[1] is not None:
                a.indexer.index_qk_proj = saved_in[1]
        if saved_out is not None:
            a.o_proj = saved_out
    if cap is not None and cap.captured is not None:
        return cap.captured, True
    return res, False


def _kick_out_proj(
    idx: int,
    out_info: tuple,
    core_out,
    prog: int,
    live_banks: dict[int, int],
    stats_sites: list | None,
) -> tuple[torch.Tensor | None, tuple | None]:
    """Kicks out_proj / o_proj onto Bank 0 (1-half) or Banks 0 & 2 (2-half).

    Returns `(None, pending)` on NPU kick, or `(attn_out, None)` on GPU fallback."""
    rt = _State.rt
    orig_mod, n_halves, is_bf16 = out_info
    k_need = n_halves * rt.k
    if (
        not isinstance(core_out, torch.Tensor)
        or core_out.dim() != 2
        or core_out.shape[1] != k_need
        or core_out.dtype != torch.bfloat16
        or not core_out.is_cuda
        or prog <= 0
    ):
        r = orig_mod(core_out)
        return (r[0] if isinstance(r, tuple) else r), None
    if core_out.stride(1) != 1:
        core_out = core_out.contiguous()
    m = core_out.shape[0]
    k_b = min(m, prog)
    if n_halves == 1:
        seq0 = _kick_tracked(live_banks, _OUT0_ID + idx, core_out[:k_b], 0, prog)
        seqs_and_banks = ((seq0, 0),)
    else:
        seq0 = _kick_tracked(live_banks, _OUT0_ID + idx, core_out[:k_b, :rt.k], 0, prog)
        seq1 = _kick_tracked(live_banks, _OUT1_ID + idx, core_out[:k_b, rt.k:], 2, prog)
        seqs_and_banks = ((seq0, 0), (seq1, 2))
    ev0 = u4._record_event() if stats_sites is not None else None
    return None, (seqs_and_banks, core_out, orig_mod, is_bf16, k_b, ev0)


def _assemble_out_proj(
    idx: int,
    sub_bank: int,
    pending: tuple,
    stats_sites: list | None,
    live_banks: dict[int, int],
) -> torch.Tensor:
    """Waits + runs epilogue for out_proj / o_proj and retires Bank 0 (& Bank 2)."""
    rt = _State.rt
    seqs_and_banks, core_out, orig_mod, is_bf16, k_b, ev0 = pending
    m = core_out.shape[0]
    n_out = int(orig_mod.weight.shape[0])

    # Fast fused 2-half C++ path: waits banks 0 & 2, folds both K halves in
    # FP32 registers in a single epilogue launch, and retires both banks.
    # Safe for W8A8 whenever k_b == m (no GPU tail mm_out on uint8 weight).
    if (
        len(seqs_and_banks) == 2
        and stats_sites is None
        and _State.group_out2 is not None
        and _State.group_out2.fused()
        and (is_bf16 or k_b == m)
    ):
        seq0, seq1 = seqs_and_banks[0][0], seqs_and_banks[1][0]
        # On success assemble_q35 retires both banks; on exception keep them in
        # live_banks so _abort_live_banks cleans up if the error happened before
        # assemble_q35's C++ catch block (already-retired banks are ignored).
        out = _State.group_out2.assemble_q35([orig_mod.weight], core_out, k_b, [seq0, seq1], 0)[0]
        live_banks.pop(0, None)
        live_banks.pop(2, None)
        return out

    waited_banks: set[int] = set()
    try:
        out = torch.empty((m, n_out), dtype=core_out.dtype, device=core_out.device)
        if k_b < m:
            u4._run_linear_tail(orig_mod, core_out[k_b:], out[k_b:])
        ev1 = u4._record_event() if stats_sites is not None else None
        for seq, bank in seqs_and_banks:
            rt.wait(seq, bank)
            waited_banks.add(bank)
        ev2 = u4._record_event() if stats_sites is not None else None
        for i, (seq, bank) in enumerate(seqs_and_banks):
            rt.result_into(seq, [(out[:k_b], 0, n_out)], bank, accumulate=(i > 0), wait=False)
        ev3 = u4._record_event() if stats_sites is not None else None
    except BaseException:
        for seq, bank in seqs_and_banks:
            live_banks.pop(bank, None)
            u4._abort_bank(rt, seq, bank, waited=(bank in waited_banks))
        raise
    for seq, bank in seqs_and_banks:
        _retire_tracked(live_banks, seq, bank)
    if stats_sites is not None:
        stats_sites.append(("out_proj", idx, sub_bank, m, k_b, ev0, ev1, ev2, ev3))
    return out


def _finish_shared_one_bank(
    idx: int,
    sub_bank: int,
    sh,
    n_out: int,
    x: torch.Tensor,
    seq: int,
    npu_bank: int,
    k_b: int,
    ev0,
    stats_sites: list | None,
    live_banks: dict[int, int],
    apply_gate: bool = True,
) -> torch.Tensor:
    """Finish shared_expert on a single pinned NPU bank after routed MoE."""
    rt = _State.rt
    m = x.shape[0]
    waited = False
    try:
        gate_up = torch.empty((m, n_out), dtype=x.dtype, device=x.device)
        if k_b < m:
            u4._run_linear_tail(sh.gate_up_proj, x[k_b:], gate_up[k_b:])
        ev1 = u4._record_event() if stats_sites is not None else None
        if stats_sites is not None:
            rt.wait(seq, npu_bank)
            waited = True
            ev2 = u4._record_event()
        else:
            ev2 = None
        rt.result_into(seq, [(gate_up[:k_b], 0, n_out)], npu_bank, accumulate=False,
                       wait=(stats_sites is None))
        waited = True
        ev3 = u4._record_event() if stats_sites is not None else None
    except BaseException:
        live_banks.pop(npu_bank, None)
        u4._abort_bank(rt, seq, npu_bank, waited=waited)
        raise
    _retire_tracked(live_banks, seq, npu_bank)
    if stats_sites is not None:
        stats_sites.append(("shared", idx, sub_bank, m, k_b, ev0, ev1, ev2, ev3))

    out = u4._shared_act(sh, gate_up)
    out, _ = sh.down_proj(out)
    if apply_gate and sh.expert_gate is not None:
        out = F.sigmoid(sh.expert_gate(x)[0]) * out
    return out


class _NpuSharedExpertsPinned(torch.nn.Module):
    """Proxy for MoERunner._shared_experts pinned to ONE specific NPU bank
    (bank 1 in Step 3, bank 2 in Step 4) so it can never collide with in_proj
    on bank 0."""

    def __init__(
        self,
        orig,
        idx: int,
        sub_bank: int,
        sh,
        n_out: int,
        npu_bank: int,
        prog: int,
        stats_sites: list | None,
        live_banks: dict[int, int],
    ):
        super().__init__()
        object.__setattr__(self, "_orig", orig)
        object.__setattr__(self, "_sh", sh)
        self._idx = idx
        self._sub_bank = sub_bank
        self._n_out = n_out
        self._npu_bank = npu_bank
        self._prog = prog
        self._stats_sites = stats_sites
        self._live_banks = live_banks
        self._seq: int | None = None
        self._k_b = 0
        self._x: torch.Tensor | None = None
        self._out: torch.Tensor | None = None
        self._ev0 = None
        self._active = False

    def maybe_forward_async(self, shared_experts_input: torch.Tensor | None) -> bool:
        rt = _State.rt
        if (
            shared_experts_input is None
            or shared_experts_input.shape[0] == 0
            or not u4._rows_ok(shared_experts_input, rt.k)
        ):
            self._active = False
            return self._orig.maybe_forward_async(shared_experts_input)
        m = shared_experts_input.shape[0]
        k_b = min(m, self._prog)
        self._seq = _kick_tracked(
            self._live_banks, _SHARED_ID + self._idx, shared_experts_input[:k_b], self._npu_bank, self._prog
        )
        self._k_b = k_b
        self._x = shared_experts_input
        self._ev0 = u4._record_event() if self._stats_sites is not None else None
        self._active = True
        return True

    def forward(self, shared_experts_input: torch.Tensor, order) -> None:
        if self._active:
            return None
        return self._orig(shared_experts_input, order)

    def wait(self) -> None:
        if not self._active:
            self._orig.wait()
            return
        x, self._x = self._x, None
        seq, self._seq = self._seq, None
        assert x is not None and seq is not None
        self._out = _finish_shared_one_bank(
            self._idx, self._sub_bank, self._sh, self._n_out, x, seq,
            self._npu_bank, self._k_b, self._ev0, self._stats_sites, self._live_banks,
        )

    @property
    def output(self) -> torch.Tensor:
        if self._active:
            out, self._out = self._out, None
            self._active = False
            assert out is not None
            return out
        return self._orig.output

    def abort(self) -> None:
        seq, self._seq = self._seq, None
        if seq is not None:
            rt = _State.rt
            self._live_banks.pop(self._npu_bank, None)
            if rt is not None:
                try:
                    rt.wait(seq, self._npu_bank)
                    rt.retire(seq, self._npu_bank)
                except Exception:  # noqa: BLE001
                    pass
        self._x = None
        self._out = None
        self._active = False


def _run_mlp_pinned(
    layer,
    idx: int,
    sub_bank: int,
    b_in: torch.Tensor,
    npu_bank: int,
    prog: int,
    stats_sites: list | None,
    live_banks: dict[int, int],
) -> torch.Tensor:
    """Runs layer.mlp with shared_expert.gate_up_proj pinned to `npu_bank`."""
    sh_info = _State.shared_layers.get(idx)
    if sh_info is None or prog <= 0 or b_in.shape[0] == 0 or not u4._rows_ok(b_in, _State.k):
        return layer.mlp(b_in)

    sh, n_out, _is_bf16 = sh_info
    mlp = layer.mlp
    experts = getattr(mlp, "experts", None)
    orig_se = getattr(experts, "_shared_experts", None)

    if not getattr(mlp, "replicate_shared_expert", False) and orig_se is not None:
        if u4._can_detach_shared_epilogue(experts, sh):
            orig_shape = b_in.shape
            x = b_in.view(-1, orig_shape[-1])
            k_b = min(x.shape[0], prog)
            seq = _kick_tracked(live_banks, _SHARED_ID + idx, x[:k_b], npu_bank, prog)
            ev0 = u4._record_event() if stats_sites is not None else None
            orig_entry = experts._forward_entry
            experts._shared_experts = None
            experts._forward_entry = torch.ops.vllm.moe_forward
            try:
                routed = experts(hidden_states=x, router_logits=x)
            except BaseException:
                live_banks.pop(npu_bank, None)
                u4._abort_bank(_State.rt, seq, npu_bank, waited=False)
                raise
            finally:
                experts._shared_experts = orig_se
                experts._forward_entry = orig_entry
            shared_down = _finish_shared_one_bank(
                idx, sub_bank, sh, n_out, x, seq, npu_bank, k_b, ev0, stats_sites, live_banks,
                apply_gate=False,
            )
            u4._apply_shared_epilogue(routed, shared_down, sh, x)
            return routed.view(orig_shape)

        proxy = _NpuSharedExpertsPinned(
            orig_se, idx, sub_bank, sh, n_out, npu_bank, prog, stats_sites, live_banks,
        )
        experts._shared_experts = proxy
        try:
            return mlp(b_in)
        finally:
            experts._shared_experts = orig_se
            proxy.abort()

    if getattr(mlp, "replicate_shared_expert", False) and experts is not None:
        orig_shape = b_in.shape
        x = b_in.view(-1, orig_shape[-1])
        if x.shape[0] == 0:
            return mlp(b_in)
        k_b = min(x.shape[0], prog)
        seq = _kick_tracked(live_banks, _SHARED_ID + idx, x[:k_b], npu_bank, prog)
        ev0 = u4._record_event() if stats_sites is not None else None
        try:
            routed = experts(hidden_states=x, router_logits=x)
        except BaseException:
            live_banks.pop(npu_bank, None)
            u4._abort_bank(_State.rt, seq, npu_bank, waited=False)
            raise
        shared_down = _finish_shared_one_bank(
            idx, sub_bank, sh, n_out, x, seq, npu_bank, k_b, ev0, stats_sites, live_banks,
            apply_gate=False,
        )
        u4._apply_shared_epilogue(routed, shared_down, sh, x)
        return routed.view(orig_shape)

    return mlp(b_in)


def _unsplit_ctx() -> u4.UnsplitCtx:
    """Unsplit execution context backed by banks3's single 3-bank runtime."""
    return u4.UnsplitCtx(
        rt=_State.rt,
        group_in=_State.group_in,
        group_out2=_State.group_out2,
        k=_State.k,
        in_layers=_State.in_layers,
        shared_layers=_State.shared_layers,
        out_layers=_State.out_layers,
        out_banks=(0, 2),
        max_shared_banks=2,
    )


def _on_chain_error(e: RuntimeError) -> None:
    # Close the runtime here: a failed chain leaves its DMA engines busy, and
    # this step's GDN state has already moved, so nobody reuses it.
    npu.close_quietly(_State.rt)
    _State.failed = True
    _State.rt = _State.group_in = _State.group_out2 = None
    _logger().error("libstrix: npu prefill off (banks3) after a failed NPU chain: %s", e)


def forward_unsplit(
    model,
    input_ids,
    positions,
    query_start_loc,
    ngram_context,
    inputs_embeds=None,
    deepstack=None,
):
    """Hybrid all-layers unsplit fast-path on banks3's 3-bank runtime
    (used for 2048 <= n < STRIX_NPU_BANKS3_MIN_TOKENS and non-splittable steps)."""
    return u4.forward_with_ctx(
        _unsplit_ctx(),
        model,
        input_ids,
        positions,
        query_start_loc,
        ngram_context,
        _State.sizes,
        inputs_embeds=inputs_embeds,
        deepstack=deepstack,
        gpu_only=_GPU_ONLY,
        stats_path=_STATS,
        stats_mode="banks3_unsplit",
        on_chain_error=_on_chain_error,
    )


def forward(
    model,
    input_ids,
    positions,
    query_start_loc,
    ngram_context,
    inputs_embeds=None,
    deepstack=None,
    profile: bool = False,
):
    """Qwen4ExpModel.forward using the 3-site 2-bank 3-NPU-bank super-pipeline."""
    from vllm.forward_context import override_forward_context

    rt = _State.rt
    cfg = model.config
    n = int(positions.shape[-1])
    a, prog = pick_split(n, _State.sizes)
    if _GPU_ONLY:
        prog = 0
    rows = (slice(0, a), slice(a, n))
    layers = model.layers
    first_bank_layer = _State.first_bank_layer
    use_ple_npu = prog > 0 and any(
        idx in _State.in_layers or idx in _State.shared_layers or idx in _State.out_layers
        for idx in range(first_bank_layer)
    )
    ple_n_npu = min(prog, n, u4._round16(n * u4._ROW_SPLIT)) if use_ple_npu else 0

    t0 = time.perf_counter()
    stats_sites: list | None = [] if _STATS else None
    wake_stats: dict | None = None
    host_ple_ms = 0.0
    host_ctx_ms = 0.0

    live_banks: dict[int, int] = {}
    built_bank_ctx = False

    try:
        # When PLE layers 0..first_bank_layer-1 offload onto the NPU at `prog`,
        # layer 0 already warms & selects `prog` with zero context switch; only
        # fall back to the dummy wake chain when PLE layers have no NPU ops.
        wake_seq: int | None = None
        if use_ple_npu:
            if stats_sites is not None:
                rt.take_stats()  # reset relay counters before layer 0
        elif prog > 0 and _State.wake_lid is not None and _State.wake_x is not None:
            wake_seq = _kick_tracked(live_banks, _State.wake_lid, _State.wake_x, 0, prog)

        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("input_ids or inputs_embeds is required")
            inputs_embeds = model.embed_input_ids(input_ids)
        hidden = inputs_embeds.repeat(1, cfg.hc_count)
        ds = [] if deepstack is None else [deepstack[f"deepstack_input_embeds_{i}"] for i in range(len(deepstack))]
        aux_out: list[list[torch.Tensor]] = []

        # Layers 0..first_bank_layer-1 (PLE) on all N rows in the step's context.
        # Every bank kicked by run_unsplit_layer is retired (even on exception)
        # before the next site/layer, leaving all 3 banks free for layer 2.
        bo_full = inj_full = None
        if use_ple_npu:
            uctx = _unsplit_ctx()
            for idx in range(first_bank_layer):
                hidden, bo_full, inj_full = u4.run_unsplit_layer(
                    uctx, model, idx, layers[idx], hidden, bo_full, inj_full,
                    positions, input_ids, query_start_loc, ngram_context,
                    ds, aux_out, ple_n_npu, prog, stats_sites,
                    sub_bank=-1, aux_as_list=True,
                )
        else:
            for idx in range(first_bank_layer):
                layer = layers[idx]
                hidden, bo_full, inj_full = layer(
                    hidden_states=hidden, prev_block_output=bo_full, prev_injection=inj_full,
                    positions=positions, input_ids=input_ids, query_start_loc=query_start_loc,
                    ngram_context=ngram_context,
                )
                if idx < len(ds):
                    e = ds[idx].unsqueeze(-2).expand(-1, cfg.hc_count, cfg.hidden_size).flatten(-2)
                    hidden = combine_pending(layer, hidden, bo_full, inj_full) + e
                    bo_full = inj_full = None
                if idx + 1 in model.aux_hidden_state_layers:
                    if bo_full is not None:
                        hidden = combine_pending(layer, hidden, bo_full, inj_full)
                        bo_full = inj_full = None
                    aux_out.append([hidden.unflatten(-1, (cfg.hc_count, cfg.hidden_size)).mean(dim=-2)])

        if stats_sites is not None:
            host_ple_ms = (time.perf_counter() - t0) * 1e3

        if profile:
            ctx = [None, None]
        else:
            built_bank_ctx = True
            ctx = q4._bank_contexts(a, n)
        if stats_sites is not None:
            host_ctx_ms = (time.perf_counter() - t0) * 1e3 - host_ple_ms

        # Retire the fallback wake chain (if any) before Bank 0 is used for layer 2's in_proj.
        if wake_seq is not None:
            rt.wait(wake_seq, 0)
            _retire_tracked(live_banks, wake_seq, 0)
            if stats_sites is not None:
                st = rt.take_stats()
                i = 3 * npu.GDN_IN
                wake_stats = {
                    "chains": st[i],
                    "busy_ms": round(st[i + 1] / 1e6, 2),
                    "k2d_ms": round(st[i + 2] / 1e6, 2),
                }

        pos = [positions[..., r] for r in rows]
        hs = [hidden[r] for r in rows]
        bo = [None if bo_full is None else bo_full[r] for r in rows]
        inj = [None if inj_full is None else inj_full[r] for r in rows]
        # Per bank: (block_input, in_proj_seq or None, npu_rows, ev0)
        pre: list[tuple | None] = [None, None]

        def premix(sub_bank: int, layer, npu_bank: int) -> None:
            hc = layer.attn_hyper_connection
            if bo[sub_bank] is not None:
                hs[sub_bank], bi, inj[sub_bank] = hc.combine_and_mix(hs[sub_bank], bo[sub_bank], inj[sub_bank])
            else:
                hs[sub_bank], bi, inj[sub_bank] = hc.mix(hs[sub_bank])
            bo[sub_bank] = None
            seq = None
            k_b = 0
            ev0 = None
            lidx = layer.layer_idx
            if prog > 0 and lidx in _State.in_layers and u4._rows_ok(bi, _State.k):
                k_b = min(bi.shape[0], prog)
                seq = _kick_tracked(live_banks, _IN_ID + lidx, bi[:k_b], npu_bank, prog)
                ev0 = u4._record_event() if stats_sites is not None else None
            pre[sub_bank] = (bi, seq, k_b, ev0)

        # Pre-loop: pre-mix layer `first_bank_layer` and kick in_proj(0) on Bank 0
        # and in_proj(1) on Bank 1.
        if first_bank_layer < len(layers):
            premix(0, layers[first_bank_layer], 0)
            premix(1, layers[first_bank_layer], 1)

        # ---- Main 4-step super-pipeline loop (layers 2..39) ----
        for idx in range(first_bank_layer, len(layers)):
            layer = layers[idx]
            nxt = layers[idx + 1] if idx + 1 < len(layers) else None
            stack = ds[idx] if idx < len(ds) else None
            want_aux = (idx + 1) in model.aux_hidden_state_layers
            aux_pair: list[torch.Tensor] = []

            in_mods = _State.in_layers.get(idx)
            out_info = _State.out_layers.get(idx)
            capture_out = out_info is not None and prog > 0

            # -- Step 1: Bank 0 mixer core + kick out_proj(idx, 0) on Banks [0, 2] --
            bi0, seq0, k0, ev0_0 = pre[0]
            pre[0] = None
            given0 = None
            if seq0 is not None:
                assert in_mods is not None
                given0 = _assemble_in_proj(idx, 0, in_mods, bi0, seq0, 0, k0, ev0_0, stats_sites, live_banks)
            with nullcontext() if ctx[0] is None else override_forward_context(ctx[0]):
                res0, cap0 = _run_mixer_core(layer, bi0, pos[0], given0, capture_out)
            if cap0:
                assert out_info is not None
                attn_out0, out_pend0 = _kick_out_proj(idx, out_info, res0, prog, live_banks, stats_sites)
            else:
                attn_out0, out_pend0 = res0, None

            # -- Step 2: Bank 1 mixer core (hides out_proj_0) + assemble out_proj_0 + kick out_proj_1 --
            bi1, seq1, k1, ev0_1 = pre[1]
            pre[1] = None
            given1 = None
            if seq1 is not None:
                assert in_mods is not None
                given1 = _assemble_in_proj(idx, 1, in_mods, bi1, seq1, 1, k1, ev0_1, stats_sites, live_banks)
            with nullcontext() if ctx[1] is None else override_forward_context(ctx[1]):
                res1, cap1 = _run_mixer_core(layer, bi1, pos[1], given1, capture_out)
            if out_pend0 is not None:
                attn_out0 = _assemble_out_proj(idx, 0, out_pend0, stats_sites, live_banks)
            if cap1:
                assert out_info is not None
                attn_out1, out_pend1 = _kick_out_proj(idx, out_info, res1, prog, live_banks, stats_sites)
            else:
                attn_out1, out_pend1 = res1, None

            # -- Step 3: Bank 0 HC (hides out_proj_1) + assemble out_proj_1 + shared_0 [Bank 1] + MoE_0 + premix(idx+1, 0) [Bank 0] --
            with nullcontext() if ctx[0] is None else override_forward_context(ctx[0]):
                hs[0], b_in0, inj[0] = layer.mlp_hyper_connection.combine_and_mix(hs[0], attn_out0, inj[0])
                if out_pend1 is not None:
                    attn_out1 = _assemble_out_proj(idx, 1, out_pend1, stats_sites, live_banks)
                bo[0] = _run_mlp_pinned(layer, idx, 0, b_in0, 1, prog, stats_sites, live_banks)
                hs[0], bo[0], inj[0] = project_post_layer(
                    layer, hs[0], bo[0], inj[0]
                )
            if stack is not None:
                e = stack[rows[0]].unsqueeze(-2).expand(-1, cfg.hc_count, cfg.hidden_size).flatten(-2)
                hs[0] = combine_pending(layer, hs[0], bo[0], inj[0]) + e
                bo[0] = inj[0] = None
            if want_aux:
                if bo[0] is not None:
                    hs[0] = combine_pending(layer, hs[0], bo[0], inj[0])
                    bo[0] = inj[0] = None
                aux_pair.append(hs[0].unflatten(-1, (cfg.hc_count, cfg.hidden_size)).mean(dim=-2))
            if nxt is not None:
                premix(0, nxt, 0)

            # -- Step 4: Bank 1 HC + shared_1 [Bank 2] + MoE_1 (hides in_proj(idx+1, 0) + shared_1) + premix(idx+1, 1) [Bank 1] --
            with nullcontext() if ctx[1] is None else override_forward_context(ctx[1]):
                hs[1], b_in1, inj[1] = layer.mlp_hyper_connection.combine_and_mix(hs[1], attn_out1, inj[1])
                bo[1] = _run_mlp_pinned(layer, idx, 1, b_in1, 2, prog, stats_sites, live_banks)
                hs[1], bo[1], inj[1] = project_post_layer(
                    layer, hs[1], bo[1], inj[1]
                )
            if stack is not None:
                e = stack[rows[1]].unsqueeze(-2).expand(-1, cfg.hc_count, cfg.hidden_size).flatten(-2)
                hs[1] = combine_pending(layer, hs[1], bo[1], inj[1]) + e
                bo[1] = inj[1] = None
            if want_aux:
                if bo[1] is not None:
                    hs[1] = combine_pending(layer, hs[1], bo[1], inj[1])
                    bo[1] = inj[1] = None
                aux_pair.append(hs[1].unflatten(-1, (cfg.hc_count, cfg.hidden_size)).mean(dim=-2))
                aux_out.append(aux_pair)
            if nxt is not None:
                premix(1, nxt, 1)
    except BaseException:
        _abort_live_banks(live_banks)
        if built_bank_ctx:
            try:
                q4._restore_step_metadata()
            except Exception:  # noqa: BLE001
                pass
        raise

    final = model.hyper_connection_mixer
    multi, sample = [], []
    for b in (0, 1):
        if bo[b] is not None:
            m_h, s_h, _ = final.combine_and_mix(hs[b], bo[b], inj[b])
        else:
            m_h, s_h, _ = final.mix(hs[b])
        multi.append(m_h)
        sample.append(s_h)
    if model._mtp_hidden_buffer is not None:
        model._mtp_hidden_buffer[:a].copy_(multi[0])
        model._mtp_hidden_buffer[a:n].copy_(multi[1])
    if not profile:
        q4._restore_step_metadata()

    # Check once the step's GPU work is done: a failed chain releases the GPU
    # wait so its C rows may be garbage; never return corrupted outputs.
    torch.cuda.current_stream().synchronize()
    try:
        rt.check()
    except RuntimeError as e:
        _on_chain_error(e)
        raise

    if stats_sites is not None:
        _write_stats(
            rt, n, a, prog, profile, (time.perf_counter() - t0) * 1e3,
            host_ple_ms, host_ctx_ms, wake_stats, stats_sites,
        )

    sample_hidden = torch.cat(sample)
    if aux_out:
        return sample_hidden, [torch.cat(x) for x in aux_out]
    return sample_hidden


def _write_stats(
    rt,
    n: int,
    a: int,
    prog: int,
    profile: bool,
    wall_ms: float,
    host_ple_ms: float,
    host_ctx_ms: float,
    wake_stats: dict | None,
    stats_sites: list,
) -> None:
    st = rt.take_stats()
    i = 3 * npu.GDN_IN
    sites = []
    for kind, layer, sub_bank, rows, npu_rows, ev0, ev1, ev2, ev3 in stats_sites:
        sites.append({
            "kind": kind,
            "layer": layer,
            "bank_half": sub_bank,
            "n": rows,
            "npu_rows": npu_rows,
            "window_ms": round(ev0.elapsed_time(ev1), 3),
            "stall_ms": round(ev1.elapsed_time(ev2), 3),
            "epilogue_ms": round(ev2.elapsed_time(ev3), 3),
        })
    rec = {
        "mode": "banks3",
        "n": n,
        "a": a,
        "b": n - a,
        "prog": prog,
        "profile": bool(profile),
        "wall_ms": round(wall_ms, 2),
        "host_ple_ms": round(host_ple_ms, 2),
        "host_ctx_ms": round(host_ctx_ms, 2),
        "wake": wake_stats,
        "gdn_in": {"chains": st[i], "busy_ms": round(st[i + 1] / 1e6, 2), "k2d_ms": round(st[i + 2] / 1e6, 2)},
        "counters": rt.counters(),
        "sites": sites,
    }
    with open(_STATS, "a") as f:
        f.write(json.dumps(rec) + "\n")


def maybe_forward(
    inner,
    orig,
    input_ids,
    positions,
    intermediate_tensors=None,
    inputs_embeds=None,
    query_start_loc=None,
    ngram_context=None,
    deepstack_input_embeds=None,
):
    """Dispatch entry from qwen4.npu's patched Qwen4ExpModel.forward when mode == 'banks3'."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    n = int(positions.shape[-1])
    st = q4._State.step
    can_npu = (
        n >= _MIN_TOKENS
        and intermediate_tensors is None
        and (input_ids is not None or inputs_embeds is not None)
        and not _State.failed
        and not torch.cuda.is_current_stream_capturing()
        and not inner.use_hc_sequence_parallel
        and inner.hyper_connection_mixer is not None
        and inner.start_layer == 0
        and inner.end_layer == len(inner.layers)
    )
    if not can_npu or _runtime(inner) is None:
        return orig(
            inner,
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
        )

    profile = is_forward_context_available() and get_forward_context().attn_metadata is None
    can_banks3_len = n >= _BANKS3_MIN_TOKENS and n >= 2 * npu.ROW_GRANULARITY and input_ids is not None

    if profile:
        if can_banks3_len:
            return forward(
                inner,
                input_ids,
                positions,
                query_start_loc,
                ngram_context,
                inputs_embeds,
                None,
                profile=True,
            )
        if not _GPU_ONLY and u4.pick_step_rows(n, _State.sizes, u4._ROW_SPLIT)[0] == 0:
            return orig(
                inner,
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )
        return forward_unsplit(
            inner,
            input_ids,
            positions,
            query_start_loc,
            ngram_context,
            inputs_embeds,
            None,
        )

    use_banks3 = (
        can_banks3_len
        and st is not None
        and st["input_batch"].num_tokens == n
        # Steps carrying draft rows or whose scheduled tokens do not line up
        # with the token layout cannot be 2-bank sliced -> use hybrid unsplit.
        and st["input_batch"].num_draft_tokens_per_req is None
        and int(st["input_batch"].query_start_loc_np[-1]) == n
        and _checkpoints_bank_compatible(st["input_batch"], pick_split(n, _State.sizes)[0])
    )
    if not use_banks3 and not _GPU_ONLY and u4.pick_step_rows(n, _State.sizes, u4._ROW_SPLIT)[0] == 0:
        return orig(
            inner,
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
        )

    if use_banks3:
        return forward(
            inner,
            input_ids,
            positions,
            query_start_loc,
            ngram_context,
            inputs_embeds,
            deepstack_input_embeds,
            profile=False,
        )
    return forward_unsplit(
        inner,
        input_ids,
        positions,
        query_start_loc,
        ngram_context,
        inputs_embeds,
        deepstack_input_embeds,
    )
