# SPDX-License-Identifier: GPL-3.0-only
"""XDNA2 NPU prefill overlap for LFM2.5-24B-A2B (`Lfm2MoeForCausalLM`).

LFM2.5-24B-A2B has 40 layers at native XDNA2 `K = 2048` (30 ShortConv + 10 full
attention; 2 dense MLP layers L0-L1 + 38 sparse 64-expert top-4 MoE layers, no
shared expert). All 80 conv/attention linear projections (`conv.in_proj` 6144x2048,
`conv.out_proj` 2048x2048, `self_attn.qkv_proj` 3072x2048, `self_attn.out_proj`
2048x2048) plus L0-L1 dense `feed_forward.w13` column-split (12000 of 23552 cols)
fit on ONE 3-bank `GDN_IN` runtime (`~1.2-1.4 GiB` pinned, `0` context switches).

2-bank super-pipeline (`banks3`, 3 NPU banks: 0, 1, 2):
  Pre-loop:
    premix(0, L0, bank=0) + premix(1, L0, bank=1)
  Per layer idx:
    Step 1: assemble in_proj(idx, 0) [Bank 0] -> Bank 0 mixer core (ShortConv /
            Attention, capturing out_proj input) -> kick out_proj(idx, 0) [Bank 0]
    Step 2: assemble in_proj(idx, 1) [Bank 1] -> Bank 1 mixer core (reads Bank 0
            conv_state / KV; hides out_proj_0) -> assemble out_proj(idx, 0)
            [Bank 0] -> kick out_proj(idx, 1) [Bank 2]
    Step 3: Bank 0 ffn_norm + feed_forward (12.4 ms GPU MoE hides out_proj_1 on
            Bank 2; L0-L1 dense w13 col-split uses Bank 1) -> assemble out_proj_1
            [Bank 2] -> premix(0, idx+1, bank=0)
    Step 4: Bank 1 ffn_norm + feed_forward (12.4 ms GPU MoE hides in_proj(idx+1,0)
            on Bank 0; L0-L1 dense w13 col-split uses Bank 2) -> premix(1, idx+1, bank=1)

For short / non-splittable prefills (`STRIX_NPU_MIN_TOKENS <= n <
STRIX_NPU_LFM2_BANKS3_MIN_TOKENS`, or mixed/draft steps), a hybrid unsplit
fast-path row-splits `in_proj`/`qkv`/`out_proj` and column-splits L0-L1 `w13` on
the same runtime. Decode and DSpark verify graphs are never intercepted.
"""

from __future__ import annotations

from contextlib import nullcontext
import json
import os
import time
from typing import ClassVar

import torch

from strix_vllm import disabled, npu
from strix_vllm.models.flint import ops as flint_ops
from strix_vllm.models.qwen4 import npu as q4
from strix_vllm.models.qwen4 import unsplit_npu as u4

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_LFM2_MIN_TOKENS") or os.environ.get("STRIX_NPU_MIN_TOKENS") or "1024")
_BANKS3_MIN_TOKENS = int(os.environ.get("STRIX_NPU_LFM2_BANKS3_MIN_TOKENS") or "4096")
_DEFAULT_SIZES = "768,1024,2048,3072,4096,6144,8192"
_ROW_SPLIT = float(os.environ.get("STRIX_NPU_LFM2_ROW_SPLIT") or "0.375")
_GU_COLS = int(os.environ.get("STRIX_NPU_LFM2_GU_COLS") or "12000")
_SC_SWAP = os.environ.get("STRIX_NPU_LFM2_SC_SWAP", "1") != "0"
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS", "2000"))
_GPU_ONLY = os.environ.get("STRIX_NPU_GPU_ONLY", "0") != "0"
_STATS = os.environ.get("STRIX_NPU_STATS") or ""

# Disjoint layer-id ranges inside the single GDN_IN 3-bank runtime:
_IN_ID = 0        # 0..999:    short_conv.in_proj / self_attn.qkv_proj
_OUT_ID = 1000    # 1000..1999: short_conv.out_proj / self_attn.out_proj
_MLP_ID = 2000    # 2000..2999: dense feed_forward.w13 col-split [0, gu_cols)


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.strix_vllm.models.lfm2.npu")


def hadamard_mode() -> int:
    """NPU input rotation mode for LFM2.5: 0 = off, 1 = hadamard128, 2 = rht2 (default)."""
    return npu.parse_hadamard_mode("STRIX_NPU_LFM2_HADAMARD", default=2)


def _resolve_sizes() -> tuple[int, ...]:
    sizes = tuple(sorted(set(npu.sizes(_DEFAULT_SIZES))))
    if not sizes or sizes[-1] < npu.ROW_GRANULARITY:
        raise ValueError(f"invalid STRIX_NPU_SIZES: {sizes}")
    return sizes


def pick_split(n: int, sizes: tuple[int, ...]) -> tuple[int, int]:
    """(bank_a_tokens, prog_rows) for a 2-bank step of `n` tokens."""
    a = ((n // 2) + npu.ROW_GRANULARITY - 1) // npu.ROW_GRANULARITY * npu.ROW_GRANULARITY
    a = max(npu.ROW_GRANULARITY, min(a, n - npu.ROW_GRANULARITY))
    b = n - a
    need = max(a, b)
    for s in sizes:
        if s >= need:
            return a, s
    return a, sizes[-1]


def _linear_spec(mod) -> tuple[int, int, str] | None:
    if mod is None or getattr(mod, "bias", None) is not None or getattr(mod, "tp_size", 1) != 1:
        return None
    sp = npu.linear_spec(mod)
    if sp is not None:
        return sp
    return q4._linear_spec(mod)


def _linear_n_out(mod) -> int:
    sp = _linear_spec(mod)
    if sp is not None:
        return sp[0]
    return int(mod.weight.shape[0])


def _is_bf16_linear(mod) -> bool:
    w = getattr(mod, "weight", None)
    return (
        w is not None
        and w.dim() == 2
        and w.numel() > 0
        and w.dtype == torch.bfloat16
        and not getattr(mod, "_strix_w8_dropped", False)
    )


def _extract_weight(mod, n_rows: int | None = None, *, had_mode: int = 0):
    """Extract weight for NPU packing (returns bf16 [N, K] or (i8, scale))."""
    sp = _linear_spec(mod)
    if sp is None:
        raise TypeError(f"unsupported LFM2 linear module {type(mod).__name__}")
    n_out, _k_in, kind = sp
    take = n_out if n_rows is None else min(n_rows, n_out)
    if kind == "i8":
        w_q, w_s = q4._module_i8(mod)
        if take < n_out:
            w_q, w_s = w_q[:take].contiguous(), w_s[:take].contiguous()
        return npu.rotate_weight((w_q, w_s), had_mode) if had_mode else (w_q, w_s)
    if npu.linear_spec(mod) is not None:
        w = npu.extract_bf16_rows(mod, kind, 0, take)
        return npu.rotate_weight(w, had_mode) if had_mode else w
    w = q4._module_bf16_weight(mod)[:take].contiguous()
    return npu.rotate_weight(w, had_mode) if had_mode else w


def _run_linear_col_tail(
    mod, kind: str, x: torch.Tensor, col_start: int, col_end: int, out: torch.Tensor
) -> None:
    """Compute columns `[col_start, col_end)` of `mod(x)` directly into `out`."""
    n_out = _linear_n_out(mod)
    col_end = min(col_end, n_out)
    if col_start >= col_end:
        return
    if kind == "bf16":
        torch.mm(x, mod.weight.detach()[col_start:col_end].t(), out=out)
        return
    if npu.linear_spec(mod) is not None:
        w = npu.extract_bf16_rows(mod, kind, col_start, col_end)
        torch.mm(x, w.t(), out=out)
        return
    r = mod(x)
    y = r[0] if isinstance(r, tuple) else r
    out.copy_(y[:, col_start:col_end])


def _run_linear_tail(mod, x: torch.Tensor, out: torch.Tensor) -> None:
    if _is_bf16_linear(mod):
        torch.mm(x, mod.weight.t(), out=out)
        return
    r = mod(x)
    out.copy_(r[0] if isinstance(r, tuple) else r)


def _apply_norm(norm, x: torch.Tensor, residual: torch.Tensor | None):
    """Invoke fused HIP RMSNorm directly (`strix::flint_rms_norm_bf16` or
    `torch.ops._C.{rms_norm,fused_add_rms_norm}`), bypassing vLLM's
    `VLLM_COMPILE` `rms_norm=['native']` eager fallback."""
    if (
        getattr(norm, "variance_size_override", None) is None
        and getattr(norm, "has_weight", True)
        and x.is_cuda
    ):
        w = norm.weight.data
        eps = float(norm.variance_epsilon)
        if w.dtype == x.dtype:
            use_flint_hip = (
                not disabled("flint_norm")
                and hasattr(torch.ops.strix, "flint_rms_norm_bf16")
                and flint_ops.takes_norm(x, w, residual)
            )
            if use_flint_hip:
                if residual is None:
                    out = torch.empty_like(x)
                    torch.ops.strix.flint_rms_norm_bf16(out, x, w, None, eps)
                    return out, x
                torch.ops.strix.flint_rms_norm_bf16(x, x, w, residual, eps)
                return x, residual
            if hasattr(torch.ops, "_C"):
                if residual is None and hasattr(torch.ops._C, "rms_norm"):
                    out = torch.empty_like(x)
                    torch.ops._C.rms_norm(out, x, w, eps)
                    return out, x
                if residual is not None and hasattr(torch.ops._C, "fused_add_rms_norm"):
                    torch.ops._C.fused_add_rms_norm(x, residual, w, eps)
                    return x, residual
    if residual is None:
        return norm(x), x
    return norm(x, residual)


def _fast_rms_norm_only(norm, x: torch.Tensor) -> torch.Tensor:
    """Invoke fused HIP RMSNorm without residual (used for Q/K head norms)."""
    if (
        getattr(norm, "variance_size_override", None) is None
        and getattr(norm, "has_weight", True)
        and x.is_cuda
    ):
        w = norm.weight.data
        eps = float(norm.variance_epsilon)
        if not x.is_contiguous():
            x = x.contiguous()
        if w.dtype == x.dtype:
            x2 = x.view(-1, x.shape[-1])
            if (
                not disabled("flint_norm")
                and hasattr(torch.ops.strix, "flint_rms_norm_bf16")
                and flint_ops.takes_norm(x2, w)
            ):
                out = torch.empty_like(x2)
                torch.ops.strix.flint_rms_norm_bf16(out, x2, w, None, eps)
                return out.view_as(x)
            if hasattr(torch.ops, "_C") and hasattr(torch.ops._C, "rms_norm"):
                out = torch.empty_like(x)
                torch.ops._C.rms_norm(out, x, w, eps)
                return out
    return norm(x)


def _fast_rotary_emb(rotary_emb, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor):
    """Invoke fused HIP rotary_embedding directly (bypasses `rotary_embedding=['native']`)."""
    if (
        q.is_cuda
        and not getattr(rotary_emb, "use_flashinfer", False)
        and hasattr(rotary_emb, "cos_sin_cache")
        and hasattr(torch.ops, "_C")
        and hasattr(torch.ops._C, "rotary_embedding")
    ):
        cos_sin_cache = rotary_emb.cos_sin_cache
        if cos_sin_cache.dtype != q.dtype:
            cos_sin_cache = rotary_emb._match_cos_sin_cache_dtype(q)
        torch.ops._C.rotary_embedding(
            positions,
            q,
            k,
            int(rotary_emb.head_size),
            cos_sin_cache,
            bool(rotary_emb.is_neox_style),
        )
        return q, k
    return rotary_emb(positions, q, k)


def _silu_and_mul(act_fn, gate_up: torch.Tensor) -> torch.Tensor:
    if (
        not disabled("flint_silu_mul")
        and hasattr(torch.ops.strix, "flint_silu_and_mul_bf16")
        and flint_ops.takes_silu_mul(gate_up)
    ):
        d = gate_up.shape[1] // 2
        out = torch.empty((gate_up.shape[0], d), dtype=gate_up.dtype, device=gate_up.device)
        if gate_up.shape[0] > 0:
            torch.ops.strix.flint_silu_and_mul_bf16(out, gate_up)
        return out
    return act_fn(gate_up)


class _CaptureOutProj(torch.nn.Module):
    """Captures the input to `short_conv.out_proj` or `self_attn.out_proj`
    without running the GPU projection."""

    def __init__(self):
        super().__init__()
        self.captured: torch.Tensor | None = None

    def forward(self, x: torch.Tensor):
        self.captured = x
        return x, None


def plan_layers(model, rt_k: int, pitch: int):
    """Return `(in_plan, out_plan, mlp_plan)` for `Lfm2MoeModel`."""
    in_plan: list[tuple[int, object, int]] = []      # (idx, mod, n_out)
    out_plan: list[tuple[int, object, int]] = []     # (idx, mod, n_out)
    mlp_plan: list[tuple[int, object, int, str]] = []  # (idx, w13_mod, c_npu, kind)

    for idx, layer in enumerate(model.layers):
        if hasattr(layer, "short_conv"):
            sc = layer.short_conv
            in_mod = getattr(sc, "in_proj", None)
            out_mod = getattr(sc, "out_proj", None)
        elif hasattr(layer, "self_attn"):
            sa = layer.self_attn
            in_mod = getattr(sa, "qkv_proj", None)
            out_mod = getattr(sa, "out_proj", None)
        else:
            continue

        sp_in = _linear_spec(in_mod)
        if sp_in is not None and sp_in[1] == rt_k and sp_in[0] <= pitch:
            in_plan.append((idx, in_mod, sp_in[0]))

        sp_out = _linear_spec(out_mod)
        if (
            sp_out is not None
            and sp_out[1] == rt_k
            and sp_out[0] <= pitch
            and (not _SC_SWAP or not hasattr(layer, "short_conv"))
        ):
            out_plan.append((idx, out_mod, sp_out[0]))

        ff = getattr(layer, "feed_forward", None)
        w13 = getattr(ff, "w13", None)
        if w13 is not None and _GU_COLS > 0:
            sp_gu = _linear_spec(w13)
            if sp_gu is not None and sp_gu[1] == rt_k:
                c_npu = min(_GU_COLS, sp_gu[0], pitch)
                if c_npu > 0:
                    mlp_plan.append((idx, w13, c_npu, sp_gu[2]))

    return in_plan, out_plan, mlp_plan


def _checkpoints_bank_compatible(ib, a: int) -> bool:
    ckpts = getattr(ib, "mamba_prefill_checkpoints", None)
    if not ckpts:
        return True
    qsl = ib.query_start_loc_np
    for row_map in ckpts.values():
        for req_row, (ckpt_off, _state_idx) in row_map.items():
            rt0 = int(qsl[req_row])
            rt1 = int(qsl[req_row + 1])
            if rt0 < a < rt1 and rt0 + ckpt_off >= a:
                return False
    return True


class _State:
    rt: npu.NpuRuntime | None = None
    k: int = 0
    sizes: ClassVar[tuple[int, ...]] = ()
    hadamard: int = 0
    rot_buf: torch.Tensor | None = None
    wake_lid: int | None = None
    wake_x: torch.Tensor | None = None
    failed: bool = False
    in_layers: ClassVar[dict[int, tuple[object, int]]] = {}
    out_layers: ClassVar[dict[int, tuple[object, int]]] = {}
    mlp_layers: ClassVar[dict[int, tuple[object, int, str]]] = {}


def _runtime(model):
    """Open the single 3-bank GDN_IN runtime on first qualifying step."""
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
        pitch = int(npu.pitch(npu.GDN_IN))

        in_plan, out_plan, mlp_plan = plan_layers(model, rt_k, pitch)
        if not in_plan and not out_plan:
            raise RuntimeError(f"no supported K={rt_k} projections for LFM2 NPU offload")

        had_mode = npu.resolve_hadamard(hadamard_mode(), rt_k)
        first_lid: int | None = None

        def entries():
            nonlocal first_lid
            for idx, mod, _n_out in in_plan:
                lid = _IN_ID + idx
                if first_lid is None:
                    first_lid = lid
                yield lid, npu.GDN_IN, _extract_weight(mod, had_mode=had_mode)
            for idx, mod, _n_out in out_plan:
                lid = _OUT_ID + idx
                if first_lid is None:
                    first_lid = lid
                yield lid, npu.GDN_IN, _extract_weight(mod, had_mode=had_mode)
            for idx, mod, c_npu, _kind in mlp_plan:
                lid = _MLP_ID + idx
                if first_lid is None:
                    first_lid = lid
                yield lid, npu.GDN_IN, _extract_weight(mod, n_rows=c_npu, had_mode=had_mode)

        rt = npu.NpuRuntime.open(
            rows_max,
            entries(),
            npu.pci(),
            banks=3,
            keepalive_ms=_KEEPALIVE_MS,
            k=rt_k,
        )
        assert first_lid is not None
        group = torch.classes.strix.NpuGroup(
            [rt.c_rt], [0], [1], [0], [0], "vllm.strix_vllm.models.lfm2.npu", False, False,
        )
        group.warm_rows_shape_bank(list(sizes), [npu.GDN_IN], [first_lid], 3)
        npu.reserve_for_kv_sizing(rt.pinned_bytes)

        wake_lid = (_OUT_ID + out_plan[0][0]) if out_plan else first_lid
        wake_x = torch.zeros((npu.ROW_GRANULARITY, rt.k), dtype=torch.bfloat16, device="cuda")

        _State.rt = rt
        _State.k = rt.k
        _State.sizes = sizes
        _State.hadamard = had_mode
        _State.rot_buf = (
            torch.empty((rows_max, rt.k), dtype=torch.bfloat16, device="cuda")
            if had_mode > 0
            else None
        )
        _State.wake_lid = wake_lid
        _State.wake_x = wake_x
        _State.in_layers = {idx: (mod, n_out) for idx, mod, n_out in in_plan}
        _State.out_layers = {idx: (mod, n_out) for idx, mod, n_out in out_plan}
        _State.mlp_layers = {idx: (mod, c_npu, kind) for idx, mod, c_npu, kind in mlp_plan}

        lshifts = sorted({rt.shift_of(lid, npu.GDN_IN) for lid, sh in rt.live if sh == npu.GDN_IN})
        sh_str = (
            f"{lshifts[0]}..{lshifts[-1]}"
            if len(lshifts) > 1
            else str(lshifts[0] if lshifts else rt.shift.get(npu.GDN_IN, -1))
        )
        keepalive = _KEEPALIVE_MS > 0 and rt.counters() != {}
        log.info(
            "libstrix: npu prefill on (LFM2 banks3, K=%d, 3 banks, 2-bank from %d tokens): "
            "%d in_proj/qkv, %d out_proj, %d dense_mlp_w13 (cols=%d), sizes %s, from %d tokens, "
            "shift gdn_in=%s, hadamard=%d, %.2f GiB pinned, keep-alive %s",
            rt.k, _BANKS3_MIN_TOKENS, len(_State.in_layers), len(_State.out_layers),
            len(_State.mlp_layers), _GU_COLS, ",".join(map(str, sizes)), _MIN_TOKENS,
            sh_str, had_mode, rt.pinned_bytes / 2**30,
            f"{_KEEPALIVE_MS} ms" if keepalive else "off",
        )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        _State.rt = _State.rot_buf = _State.wake_x = None
        _State.wake_lid = None
        log.warning("libstrix: npu prefill off (LFM2): %s", e)
        npu.close_quietly(rt)
    return _State.rt


def _kick_tracked(
    live_banks: dict[int, int],
    lid: int,
    x: torch.Tensor,
    bank: int,
    prog: int,
    *,
    rotate: bool = True,
) -> int:
    rt = _State.rt
    if rotate and _State.hadamard:
        x = npu.rotate_bf16(x, _State.hadamard, out=_State.rot_buf)
    seq = rt.kick(lid, npu.GDN_IN, x, bank, prog)
    live_banks[bank] = seq
    return seq


def _retire_tracked(live_banks: dict[int, int], seq: int, bank: int) -> None:
    live_banks.pop(bank, None)
    _State.rt.retire(seq, bank)


def _abort_live_banks(live_banks: dict[int, int]) -> None:
    rt = _State.rt
    if rt is None:
        live_banks.clear()
        return
    for bank, seq in list(live_banks.items()):
        live_banks.pop(bank, None)
        u4._abort_bank(rt, seq, bank, waited=False)


def _assemble_proj(
    kind: str,
    idx: int,
    sub_bank: int,
    mod,
    n_out: int,
    x: torch.Tensor,
    seq: int,
    bank: int,
    k_b: int,
    ev0,
    stats_sites: list | None,
    live_banks: dict[int, int],
) -> torch.Tensor:
    rt = _State.rt
    m = int(x.shape[0])
    waited = False
    try:
        out = torch.empty((m, n_out), dtype=x.dtype, device=x.device)
        if k_b < m:
            _run_linear_tail(mod, x[k_b:], out[k_b:])
        ev1 = u4._record_event() if stats_sites is not None else None
        if stats_sites is not None:
            rt.wait(seq, bank)
            waited = True
            ev2 = u4._record_event()
        else:
            ev2 = None
        rt.result_into(seq, [(out[:k_b], 0, n_out)], bank, accumulate=False, wait=(stats_sites is None))
        waited = True
        ev3 = u4._record_event() if stats_sites is not None else None
    except BaseException:
        live_banks.pop(bank, None)
        u4._abort_bank(rt, seq, bank, waited=waited)
        raise
    _retire_tracked(live_banks, seq, bank)
    if stats_sites is not None:
        stats_sites.append((kind, idx, sub_bank, m, k_b, ev0, ev1, ev2, ev3))
    return out


def _run_mixer_core(
    layer,
    normed: torch.Tensor,
    positions: torch.Tensor,
    given: torch.Tensor | None,
    capture_out: bool,
) -> tuple[torch.Tensor, bool]:
    """Run ShortConv or Lfm2MoeAttention with optional NPU `given` in_proj/qkv
    and optional `_CaptureOutProj` interception of `out_proj`."""
    cap = _CaptureOutProj() if capture_out else None

    if hasattr(layer, "short_conv"):
        sc = layer.short_conv
        saved_in = sc.in_proj if given is not None else None
        saved_out = sc.out_proj if cap is not None else None
        if given is not None:
            g = q4._Given()
            g.out = given
            sc.in_proj = g
        if cap is not None:
            sc.out_proj = cap
        output = torch.empty_like(normed)
        try:
            sc(normed, output)
        finally:
            if saved_in is not None:
                sc.in_proj = saved_in
            if saved_out is not None:
                sc.out_proj = saved_out
        if cap is not None and cap.captured is not None:
            return cap.captured, True
        return output, False

    sa = layer.self_attn
    if (
        hasattr(sa, "q_layernorm")
        and hasattr(sa, "k_layernorm")
        and hasattr(sa, "rotary_emb")
        and hasattr(sa, "attn")
    ):
        n_tokens = int(normed.shape[0])
        if given is not None:
            qkv = given
        else:
            qkv, _ = sa.qkv_proj(normed)
        q, k, v = qkv.split([sa.q_size, sa.kv_size, sa.kv_size], dim=-1)
        q = _fast_rms_norm_only(sa.q_layernorm, q.view(n_tokens, sa.num_heads, sa.head_dim))
        k = _fast_rms_norm_only(sa.k_layernorm, k.view(n_tokens, sa.num_kv_heads, sa.head_dim))
        q, k = _fast_rotary_emb(sa.rotary_emb, positions, q, k)
        q = q.view(n_tokens, sa.num_heads * sa.head_dim)
        k = k.view(n_tokens, sa.num_kv_heads * sa.head_dim)
        attn_output = sa.attn(q, k, v)
        if capture_out:
            return attn_output, True
        res, _ = sa.out_proj(attn_output)
        return res, False

    saved_in = sa.qkv_proj if given is not None else None
    saved_out = sa.out_proj if cap is not None else None
    if given is not None:
        g = q4._Given()
        g.out = given
        sa.qkv_proj = g
    if cap is not None:
        sa.out_proj = cap
    try:
        res = sa(positions=positions, hidden_states=normed)
    finally:
        if saved_in is not None:
            sa.qkv_proj = saved_in
        if saved_out is not None:
            sa.out_proj = saved_out
    if cap is not None and cap.captured is not None:
        return cap.captured, True
    return res, False


def _run_ffn_pinned(
    layer,
    idx: int,
    sub_bank: int,
    x: torch.Tensor,
    npu_bank: int,
    prog: int,
    stats_sites: list | None,
    live_banks: dict[int, int],
) -> torch.Tensor:
    """Run `layer.feed_forward`, overlapping L0-L1 dense `w13` col-split on `npu_bank`."""
    mlp_info = _State.mlp_layers.get(idx)
    if mlp_info is None or prog <= 0 or not u4._rows_ok(x, _State.k):
        return layer.feed_forward(x)

    w13, c_npu, kind = mlp_info
    ff = layer.feed_forward
    m = int(x.shape[0])
    total = _linear_n_out(w13)
    k_b = min(m, prog)
    seq = _kick_tracked(live_banks, _MLP_ID + idx, x[:k_b], npu_bank, prog)
    ev0 = u4._record_event() if stats_sites is not None else None
    rt = _State.rt
    waited = False
    try:
        gate_up = torch.empty((m, total), dtype=x.dtype, device=x.device)
        if c_npu < total:
            _run_linear_col_tail(w13, kind, x, c_npu, total, gate_up[:, c_npu:])
        if k_b < m:
            _run_linear_col_tail(w13, kind, x[k_b:], 0, c_npu, gate_up[k_b:, :c_npu])
        ev1 = u4._record_event() if stats_sites is not None else None
        if stats_sites is not None:
            rt.wait(seq, npu_bank)
            waited = True
            ev2 = u4._record_event()
        else:
            ev2 = None
        rt.result_into(seq, [(gate_up[:k_b, :c_npu], 0, c_npu)], npu_bank, accumulate=False, wait=(stats_sites is None))
        waited = True
        ev3 = u4._record_event() if stats_sites is not None else None
    except BaseException:
        live_banks.pop(npu_bank, None)
        u4._abort_bank(rt, seq, npu_bank, waited=waited)
        raise
    _retire_tracked(live_banks, seq, npu_bank)
    if stats_sites is not None:
        stats_sites.append(("dense_w13", idx, sub_bank, m, k_b, ev0, ev1, ev2, ev3))

    act = _silu_and_mul(ff.act_fn, gate_up)
    out, _ = ff.w2(act)
    return out


def _on_chain_error(e: RuntimeError) -> None:
    npu.close_quietly(_State.rt)
    _State.failed = True
    _State.rt = _State.rot_buf = _State.wake_x = None
    _State.wake_lid = None
    _logger().error("libstrix: npu prefill off (LFM2) after a failed NPU chain: %s", e)


def _write_stats(
    rt,
    mode: str,
    n: int,
    a: int,
    b: int,
    prog: int,
    wall_ms: float,
    host_ctx_ms: float,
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
        "model": "lfm2",
        "mode": mode,
        "n": n,
        "a": a,
        "b": b,
        "prog": prog,
        "wall_ms": round(wall_ms, 2),
        "host_ctx_ms": round(host_ctx_ms, 2),
        "gdn_in": {"chains": st[i], "busy_ms": round(st[i + 1] / 1e6, 2), "k2d_ms": round(st[i + 2] / 1e6, 2)},
        "counters": rt.counters(),
        "sites": sites,
    }
    with open(_STATS, "a") as f:
        f.write(json.dumps(rec) + "\n")


class _OutProjStandInUnsplit(torch.nn.Module):
    def __init__(self, idx: int, orig, n_out: int, n_npu: int, prog: int, stats_sites: list | None):
        super().__init__()
        object.__setattr__(self, "_orig", orig)
        self._idx = idx
        self._n_out = n_out
        self._n_npu = n_npu
        self._prog = prog
        self._stats_sites = stats_sites

    def forward(self, x: torch.Tensor):
        if (
            not u4._rows_ok(x, _State.k)
            or self._n_npu <= 0
            or self._n_npu > int(x.shape[0])
        ):
            return self._orig(x)
        live: dict[int, int] = {}
        seq = _kick_tracked(live, _OUT_ID + self._idx, x[: self._n_npu], 0, self._prog)
        ev0 = u4._record_event() if self._stats_sites is not None else None
        out = _assemble_proj(
            "out_proj", self._idx, -1, self._orig, self._n_out, x,
            seq, 0, self._n_npu, ev0, self._stats_sites, live,
        )
        return out, None


def forward_unsplit(model, input_ids, positions, inputs_embeds=None):
    """Unsplit hybrid fast-path for short / non-splittable prefills."""
    rt = _State.rt
    n = int(positions.shape[-1])
    n_npu, prog = (0, 0) if _GPU_ONLY else u4.pick_step_rows(n, _State.sizes, _ROW_SPLIT)

    t0 = time.perf_counter()
    stats_sites: list | None = [] if _STATS else None
    if stats_sites is not None:
        rt.take_stats()

    hidden = model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
    residual = None
    aux_layers = set(getattr(model, "aux_hidden_state_layers", ()))
    aux_out: list[torch.Tensor] = [hidden.clone()] if 0 in aux_layers else []

    live: dict[int, int] = {}
    try:
        for idx, layer in enumerate(model.layers):
            normed, residual = _apply_norm(layer.operator_norm, hidden, residual)

            given = None
            in_info = _State.in_layers.get(idx)
            if in_info is not None and n_npu > 0 and u4._rows_ok(normed, _State.k):
                in_mod, in_out = in_info
                seq = _kick_tracked(live, _IN_ID + idx, normed[:n_npu], 0, prog)
                ev0 = u4._record_event() if stats_sites is not None else None
                given = _assemble_proj(
                    "in_proj", idx, -1, in_mod, in_out, normed,
                    seq, 0, n_npu, ev0, stats_sites, live,
                )

            out_info = _State.out_layers.get(idx)
            use_out = out_info is not None and n_npu > 0 and n >= 4096

            if hasattr(layer, "short_conv"):
                sc = layer.short_conv
                saved_in = sc.in_proj if given is not None else None
                saved_out = sc.out_proj if use_out else None
                if given is not None:
                    g = q4._Given()
                    g.out = given
                    sc.in_proj = g
                if use_out:
                    sc.out_proj = _OutProjStandInUnsplit(idx, out_info[0], out_info[1], n_npu, prog, stats_sites)
                output = torch.empty_like(normed)
                try:
                    sc(normed, output)
                finally:
                    if saved_in is not None:
                        sc.in_proj = saved_in
                    if saved_out is not None:
                        sc.out_proj = saved_out
                mix_out = output
            else:
                sa = layer.self_attn
                res_m, cap = _run_mixer_core(layer, normed, positions, given, use_out)
                if cap and u4._rows_ok(res_m, _State.k) and n_npu <= int(res_m.shape[0]):
                    assert out_info is not None
                    seq = _kick_tracked(live, _OUT_ID + idx, res_m[:n_npu], 0, prog)
                    ev0 = u4._record_event() if stats_sites is not None else None
                    mix_out = _assemble_proj(
                        "out_proj", idx, -1, out_info[0], out_info[1], res_m,
                        seq, 0, n_npu, ev0, stats_sites, live,
                    )
                elif cap:
                    assert out_info is not None
                    r = out_info[0](res_m)
                    mix_out = r[0] if isinstance(r, tuple) else r
                else:
                    mix_out = res_m

            mlp_in, residual = _apply_norm(layer.ffn_norm, mix_out, residual)
            hidden = _run_ffn_pinned(layer, idx, -1, mlp_in, 0, prog, stats_sites, live)
            if idx + 1 in aux_layers:
                aux_out.append(hidden + residual)
    except BaseException:
        _abort_live_banks(live)
        raise

    out, _ = _apply_norm(model.embedding_norm, hidden, residual)
    torch.cuda.current_stream().synchronize()
    try:
        rt.check()
    except RuntimeError as e:
        _on_chain_error(e)
        raise

    if stats_sites is not None:
        _write_stats(rt, "lfm2_unsplit", n, n_npu, 0, prog, (time.perf_counter() - t0) * 1e3, 0.0, stats_sites)

    if aux_out:
        return out, aux_out
    return out


def forward_banks3(model, input_ids, positions, inputs_embeds=None):
    """Lfm2MoeModel.forward using the 2-bank 3-NPU-bank super-pipeline."""
    from vllm.forward_context import override_forward_context

    rt = _State.rt
    n = int(positions.shape[-1])
    a, prog = pick_split(n, _State.sizes)
    if _GPU_ONLY:
        prog = 0
    rows = (slice(0, a), slice(a, n))
    layers = model.layers

    t0 = time.perf_counter()
    stats_sites: list | None = [] if _STATS else None
    host_ctx_ms = 0.0
    live_banks: dict[int, int] = {}
    built_bank_ctx = False

    try:
        wake_seq: int | None = None
        if prog > 0 and _State.wake_lid is not None and _State.wake_x is not None:
            wake_seq = _kick_tracked(live_banks, _State.wake_lid, _State.wake_x, 0, prog, rotate=False)
        elif stats_sites is not None:
            rt.take_stats()

        hidden = model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        aux_layers = set(getattr(model, "aux_hidden_state_layers", ()))
        aux: dict[int, list[torch.Tensor]] = {0: [hidden.clone()]} if 0 in aux_layers else {}

        t_ctx0 = time.perf_counter()
        built_bank_ctx = True
        ctx = q4._bank_contexts(a, n)
        if stats_sites is not None:
            host_ctx_ms = (time.perf_counter() - t_ctx0) * 1e3

        if wake_seq is not None:
            rt.wait(wake_seq, 0)
            _retire_tracked(live_banks, wake_seq, 0)
            if stats_sites is not None:
                rt.take_stats()

        pos = [positions[..., r] for r in rows]
        state: list[tuple[torch.Tensor, torch.Tensor | None]] = [(hidden[r], None) for r in rows]
        pre: list[tuple | None] = [None, None]

        def premix(sub_bank: int, idx: int, layer, npu_bank: int) -> None:
            h_b, res_b = state[sub_bank]
            normed, res_b = _apply_norm(layer.operator_norm, h_b, res_b)
            seq = None
            k_b = 0
            ev0 = None
            if prog > 0 and idx in _State.in_layers and u4._rows_ok(normed, _State.k):
                k_b = min(int(normed.shape[0]), prog)
                seq = _kick_tracked(live_banks, _IN_ID + idx, normed[:k_b], npu_bank, prog)
                ev0 = u4._record_event() if stats_sites is not None else None
            pre[sub_bank] = (normed, res_b, seq, k_b, ev0)

        if len(layers) > 0:
            premix(0, 0, layers[0], 0)
            premix(1, 0, layers[0], 1)

        for idx, layer in enumerate(layers):
            nxt = layers[idx + 1] if idx + 1 < len(layers) else None
            want_aux = (idx + 1) in aux_layers
            aux_pair: list[torch.Tensor] = []

            in_info = _State.in_layers.get(idx)
            out_info = _State.out_layers.get(idx)
            is_short_conv = hasattr(layer, "short_conv")

            if _SC_SWAP and is_short_conv:
                # ShortConv core is only ~0.28 ms, so waiting on in_proj(idx, 1)
                # right after ShortConv_0 stalls ~2.1 ms/layer (~64 ms at 8k).
                # Instead, run ShortConv_0 + GPU out_proj_0 (~0.85 ms) then Bank 0
                # FFN (~12-15 ms), which hides in_proj(idx, 1) on Bank 1 completely
                # (0 ms stall), then ShortConv_1 + GPU out_proj_1, then Bank 1 FFN
                # (hides in_proj(idx+1, 0) on Bank 0). Dense L0-L1 w13 uses Bank 2.
                normed0, res0, seq0, k0, ev0_0 = pre[0]
                pre[0] = None
                given0 = None
                if seq0 is not None:
                    assert in_info is not None
                    given0 = _assemble_proj(
                        "in_proj", idx, 0, in_info[0], in_info[1], normed0,
                        seq0, 0, k0, ev0_0, stats_sites, live_banks,
                    )
                with override_forward_context(ctx[0]):
                    mix_out0, _ = _run_mixer_core(layer, normed0, pos[0], given0, False)
                    mlp_in0, res0 = _apply_norm(layer.ffn_norm, mix_out0, res0)
                    h0 = _run_ffn_pinned(layer, idx, 0, mlp_in0, 2, prog, stats_sites, live_banks)
                    state[0] = (h0, res0)
                if want_aux:
                    aux_pair.append(state[0][0] + state[0][1])
                if nxt is not None:
                    premix(0, idx + 1, nxt, 0)

                normed1, res1, seq1, k1, ev0_1 = pre[1]
                pre[1] = None
                given1 = None
                if seq1 is not None:
                    assert in_info is not None
                    given1 = _assemble_proj(
                        "in_proj", idx, 1, in_info[0], in_info[1], normed1,
                        seq1, 1, k1, ev0_1, stats_sites, live_banks,
                    )
                with override_forward_context(ctx[1]):
                    mix_out1, _ = _run_mixer_core(layer, normed1, pos[1], given1, False)
                    mlp_in1, res1 = _apply_norm(layer.ffn_norm, mix_out1, res1)
                    h1 = _run_ffn_pinned(layer, idx, 1, mlp_in1, 2, prog, stats_sites, live_banks)
                    state[1] = (h1, res1)
                if want_aux:
                    aux_pair.append(state[1][0] + state[1][1])
                    aux[idx + 1] = aux_pair
                if nxt is not None:
                    premix(1, idx + 1, nxt, 1)
                continue

            capture_out = out_info is not None and prog > 0

            # -- Step 1: Bank 0 mixer core + kick out_proj(idx, 0) on Bank 0 --
            normed0, res0, seq0, k0, ev0_0 = pre[0]
            pre[0] = None
            given0 = None
            if seq0 is not None:
                assert in_info is not None
                given0 = _assemble_proj(
                    "in_proj", idx, 0, in_info[0], in_info[1], normed0,
                    seq0, 0, k0, ev0_0, stats_sites, live_banks,
                )
            with override_forward_context(ctx[0]):
                res_m0, cap0 = _run_mixer_core(layer, normed0, pos[0], given0, capture_out)
            out_pend0 = None
            if cap0 and u4._rows_ok(res_m0, _State.k):
                assert out_info is not None
                k_o0 = min(int(res_m0.shape[0]), prog)
                seq_o0 = _kick_tracked(live_banks, _OUT_ID + idx, res_m0[:k_o0], 0, prog)
                ev_o0 = u4._record_event() if stats_sites is not None else None
                out_pend0 = (res_m0, seq_o0, k_o0, ev_o0)
                mix_out0 = None
            elif cap0:
                assert out_info is not None
                r = out_info[0](res_m0)
                mix_out0 = r[0] if isinstance(r, tuple) else r
            else:
                mix_out0 = res_m0

            # -- Step 2: Bank 1 mixer core (hides out_proj_0) + assemble out_proj_0 + kick out_proj_1 [Bank 2] --
            normed1, res1, seq1, k1, ev0_1 = pre[1]
            pre[1] = None
            given1 = None
            if seq1 is not None:
                assert in_info is not None
                given1 = _assemble_proj(
                    "in_proj", idx, 1, in_info[0], in_info[1], normed1,
                    seq1, 1, k1, ev0_1, stats_sites, live_banks,
                )
            with override_forward_context(ctx[1]):
                res_m1, cap1 = _run_mixer_core(layer, normed1, pos[1], given1, capture_out)
            if out_pend0 is not None:
                assert out_info is not None
                rm0, so0, ko0, evo0 = out_pend0
                mix_out0 = _assemble_proj(
                    "out_proj", idx, 0, out_info[0], out_info[1], rm0,
                    so0, 0, ko0, evo0, stats_sites, live_banks,
                )
            out_pend1 = None
            if cap1 and u4._rows_ok(res_m1, _State.k):
                assert out_info is not None
                k_o1 = min(int(res_m1.shape[0]), prog)
                seq_o1 = _kick_tracked(live_banks, _OUT_ID + idx, res_m1[:k_o1], 2, prog)
                ev_o1 = u4._record_event() if stats_sites is not None else None
                out_pend1 = (res_m1, seq_o1, k_o1, ev_o1)
                mix_out1 = None
            elif cap1:
                assert out_info is not None
                r = out_info[0](res_m1)
                mix_out1 = r[0] if isinstance(r, tuple) else r
            else:
                mix_out1 = res_m1

            # -- Step 3: Bank 0 FFN (hides out_proj_1 on Bank 2) + assemble out_proj_1 + premix(idx+1, 0) [Bank 0] --
            with override_forward_context(ctx[0]):
                mlp_in0, res0 = _apply_norm(layer.ffn_norm, mix_out0, res0)
                h0 = _run_ffn_pinned(layer, idx, 0, mlp_in0, 1, prog, stats_sites, live_banks)
                state[0] = (h0, res0)
            if out_pend1 is not None:
                assert out_info is not None
                rm1, so1, ko1, evo1 = out_pend1
                mix_out1 = _assemble_proj(
                    "out_proj", idx, 1, out_info[0], out_info[1], rm1,
                    so1, 2, ko1, evo1, stats_sites, live_banks,
                )
            if want_aux:
                aux_pair.append(state[0][0] + state[0][1])
            if nxt is not None:
                premix(0, idx + 1, nxt, 0)

            # -- Step 4: Bank 1 FFN (hides in_proj(idx+1, 0) on Bank 0) + premix(idx+1, 1) [Bank 1] --
            with override_forward_context(ctx[1]):
                mlp_in1, res1 = _apply_norm(layer.ffn_norm, mix_out1, res1)
                h1 = _run_ffn_pinned(layer, idx, 1, mlp_in1, 2, prog, stats_sites, live_banks)
                state[1] = (h1, res1)
            if want_aux:
                aux_pair.append(state[1][0] + state[1][1])
                aux[idx + 1] = aux_pair
            if nxt is not None:
                premix(1, idx + 1, nxt, 1)

        sample = []
        for b in (0, 1):
            h_b, r_b = state[b]
            out_b, _ = _apply_norm(model.embedding_norm, h_b, r_b)
            sample.append(out_b)
        q4._restore_step_metadata()
    except BaseException:
        _abort_live_banks(live_banks)
        if built_bank_ctx:
            try:
                q4._restore_step_metadata()
            except Exception:  # noqa: BLE001
                pass
        raise

    torch.cuda.current_stream().synchronize()
    try:
        rt.check()
    except RuntimeError as e:
        _on_chain_error(e)
        raise

    if stats_sites is not None:
        _write_stats(
            rt, "lfm2_banks3", n, a, n - a, prog,
            (time.perf_counter() - t0) * 1e3, host_ctx_ms, stats_sites,
        )

    out = torch.cat(sample)
    if aux_layers:
        return out, [torch.cat(aux[i]) for i in sorted(aux)]
    return out


def is_enabled() -> bool:
    if disabled("npu"):
        return False
    if npu.forced():
        return True
    return npu.unavailable() is None


def register() -> None:
    if not is_enabled():
        return

    try:
        from vllm.model_executor.models.lfm2_moe import Lfm2MoeForCausalLM
    except ImportError:
        return

    if getattr(Lfm2MoeForCausalLM, "_strix_lfm2_npu", False):
        return

    hadamard_mode()  # validate STRIX_NPU_LFM2_HADAMARD at startup
    try:
        from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

        q4.install_step_capture(MambaHybridModelState)
    except ImportError:
        pass
    orig = Lfm2MoeForCausalLM.forward

    @npu.releases_kv_reserve
    def patched(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        from vllm.forward_context import get_forward_context, is_forward_context_available

        inner = self.model
        n = int(positions.shape[-1])
        st = q4._State.step
        can_npu = (
            n >= _MIN_TOKENS
            and (input_ids is not None or inputs_embeds is not None)
            and intermediate_tensors is None
            and not _State.failed
            and not torch.cuda.is_current_stream_capturing()
            and getattr(inner, "start_layer", 0) == 0
            and getattr(inner, "end_layer", len(inner.layers)) == len(inner.layers)
        )
        if not can_npu or _runtime(inner) is None:
            return orig(self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

        profile = is_forward_context_available() and get_forward_context().attn_metadata is None
        if profile:
            return orig(self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

        can_banks3 = (
            n >= _BANKS3_MIN_TOKENS
            and n >= 2 * npu.ROW_GRANULARITY
            and st is not None
            and "prepare" in st
            and st["input_batch"].num_tokens == n
            and st["input_batch"].num_draft_tokens_per_req is None
            and int(st["input_batch"].query_start_loc_np[-1]) == n
            and _checkpoints_bank_compatible(st["input_batch"], pick_split(n, _State.sizes)[0])
        )
        if can_banks3:
            return forward_banks3(inner, input_ids, positions, inputs_embeds)

        if not _GPU_ONLY and u4.pick_step_rows(n, _State.sizes, _ROW_SPLIT)[0] == 0:
            return orig(self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        return forward_unsplit(inner, input_ids, positions, inputs_embeds)

    Lfm2MoeForCausalLM.forward = patched
    Lfm2MoeForCausalLM._strix_lfm2_npu = True
    _logger().info(
        "libstrix: npu prefill patch installed for LFM2.5 (%s)",
        "STRIX_ENABLE=npu" if npu.forced() else f"{npu.DEVICE} found",
    )
