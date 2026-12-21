# SPDX-License-Identifier: GPL-3.0-only
"""KDA, MLA and mHC cases for the architecture profiler (GPU): the mixers and
the residual of Raon-1-mini (KRAFTON), on synthetic tensors of the layer's
geometry. KDA and MLA are also Kimi-Linear / Kimi-K3's; the strix-vllm fork
runs both there (vllm/models/kimi_k3/amd), so its Triton kernels are the stock
column here.

KDA (Kimi delta attention; Raon's RDA adds a write gate), one Timing per
sub-op like GDN (`extra["sub_op"]`):

    prefill (> 16 rows)  conv, write_gate, chunk, gated_rmsnorm
    decode (1, 4, 16)    decode, write_gate, gated_rmsnorm
    verify (other <= 16) verify, write_gate, gated_rmsnorm

    conv           q | k | v short conv + SiLU of one prefill sequence: strix
                   gdn_causal_conv1d_w4_bf16 through the plugin's conv wrapper
                   (it takes the three bands as one conv, as Kimi's port
                   does); stock vLLM's causal_conv1d_fn.
    write_gate     RDA only: v *= exp(logsigmoid(b + w) - logsigmoid(b)).
                   strix: what the plugin runs (raon1_rda_vscale): the scale
                   by rda_value_scale (Triton), the multiply folded into the
                   next kernel where the plugin serves one (kda_chunk_fwd at
                   prefill, kda_decode_bf16 at decode / verify), else
                   rda_scale_v (Triton) too; stock: the torch reference.
    chunk          l2norm + per-channel gate + chunked delta rule: stock
                   Kimi's Triton chunk_kda_with_fused_gate (the fused HIP chunk
                   is gfx942 / gfx950 only). No strix kernel takes a decay per
                   key channel; the nearest, gdn_chunk_fwd (one decay per
                   head), is timed on the same tensors as `proxy_us`.
    decode         one token per sequence: stock causal_conv1d_update +
                   Kimi's Triton fused_recurrent_kda_packed_decode; strix
                   (raon1_kda_decode) the same conv update + kda_decode_bf16
                   with the write-gate scale folded in.
    verify         one sequence of R tokens: Kimi's Triton fused_recurrent_kda;
                   strix kda_decode_bf16 in its verify form (R <= 8).
    gated_rmsnorm  per-head RMSNorm x sigmoid(g): strix
                   gdn_gated_rmsnorm_h128_bf16 (activation sigmoid), stock
                   Kimi's FusedRMSNormGated (rms_norm_gated, Triton).

The strix column is empty where no kernel takes the sub-op; backend "vllm"
then, and the report counts the stock time.

MLA, per KV dtype, depth and batch like attn.py:

    decode / verify  absorbed MQA over the latent cache (K = the 576-wide
                     latent, V = its first 512 channels, all heads on one
                     latent head). Stock: vLLM's TRITON_MLA decode_attention_fwd
                     as TritonMLAImpl.forward_mqa launches it. Strix: what the
                     plugin serves (raon1_decode.mla_decode on mla_decode_bf16,
                     its own split count, max_model_len CAPTURE_LEN); without
                     it, the nearest kernel, attn_decode (head 512 GQA 8;
                     attn_prefill's split-KV rows for verify), on the same
                     latent with the heads split over 5 KV heads that alias it
                     (rope channels left out) as `proxy_us`. Floor: the latent
                     bytes.
    prefill          per-head MHA (K 192, V 128, as many KV heads as query
                     heads) on attn.py's case with V padded to 192: the strix
                     column is whatever the plugin routes head 192 GQA 1 to (no
                     attn_prefill row: the vendored Triton kernel), stock
                     vLLM's unified_attention. vLLM's MLA prefill runs
                     flash_attn varlen on ROCm; the context's kv_b_proj
                     expansion is not timed (its FLOPs are in extra).

The latent cache is bf16 (int8_per_token_head has no MLA layout), so MLA
rows are bf16 only, whatever --kv-dtypes asks; the report counts them in
every KV dtype's step budget.

mHC (Raon_mHC, one site = one attention or MLP branch), one Timing per
row count (sub_op "site"):

    strix      what the plugin runs at a site boundary: strix_vllm.models.raon1.mini.
               mhc_post_pre (mhc_post_pre_bf16: the mix of the site before,
               then this site's route, aggregate and RMSNorm; one launch up to
               64 rows, the one-pass token kernel above) on the fork's RaonMHC
               site class with synthetic weights
    stock      the torch reference of the same work (RaonMHC.route, the
               aggregate + RMSNorm, the mix), about 10 torch kernels

The floor is the bytes the fused boundary must move: the streams and the
branch output read, the mixed streams and the branch input written, phi
once; at decode it is below a launch (no floor).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from . import attn as attn_mod
from .attn import budget_bytes
from .mixers import (
    _bf16,
    _conv,
    _conv_states,
    _err,
    _Gdn,
    _kind,
    _over_budget,
    _registry,
    _timed,
)
from .schema import (
    DECODE_MAX_ROWS,
    HIP,
    KDA,
    MHC,
    MLA,
    TRITON,
    VLLM,
    Layer,
    Options,
    Timing,
)
from .timing import copies_for, free, read_floor_us

FAMILIES = (KDA, MLA, MHC)

GIB = 1 << 30
# RMSNorm eps of the RDA output norm (config rms_norm_eps).
NORM_EPS = 1e-5
KIMI_OPS = "vllm.models.kimi_k3.amd.ops.third_party.kda"


def cases(layers: list[Layer], opts: Options) -> Iterator[Timing]:
    by = {f: [x for x in layers if x.family == f] for f in FAMILIES}
    yield from _kda_cases(by[KDA], opts)
    yield from _mla_cases(by[MLA], opts)
    yield from _mhc_cases(by[MHC], opts)


def _group(layers: list[Layer], geometry, family: str):
    groups: dict = {}
    bad: list[Timing] = []
    for layer in layers:
        geo, why = geometry(layer)
        if geo is None:
            bad.append(Timing(layer.key, family, 0, note=why))
            continue
        groups.setdefault(geo, []).append(layer)
    return groups, bad


# ---------------------------------------------------------------------- KDA


@dataclass(frozen=True)
class _Kda:
    h: int
    dk: int
    dv: int
    width: int
    lower_bound: float | None
    write_gate: bool

    @property
    def conv_dim(self) -> int:  # [q | k | v]
        return self.h * (2 * self.dk + self.dv)

    @property
    def proj_dim(self) -> int:  # a merged q | k | v | g projection's row
        return self.conv_dim + self.h * self.dv

    @property
    def state_bytes(self) -> int:  # one fp32 recurrent state [H, V, K]
        return self.h * self.dv * self.dk * 4

    def gdn(self) -> _Gdn:
        """The GDN geometry with the same conv bands (q | k | v) and a
        q | k | v | g projection row, for the GDN cases reused here."""
        return _Gdn(self.dk, self.dv, self.h, self.h, self.width)


def _kda_geometry(layer: Layer) -> tuple[_Kda | None, str | None]:
    g = layer.geometry
    try:
        geo = _Kda(int(g["num_heads"]), int(g["head_dim"]), int(g.get("head_v_dim") or g["head_dim"]),
                   int(g["conv_width"]),
                   None if g.get("gate_lower_bound") is None else float(g["gate_lower_bound"]),
                   bool(g.get("write_gate")))
    except (KeyError, TypeError, ValueError):
        return None, "geometry lacks num_heads / head_dim / conv_width"
    if min(geo.h, geo.dk, geo.dv, geo.width) <= 0:
        return None, f"geometry out of range: {geo}"
    return geo, None


def _kda_cases(layers: list[Layer], opts: Options) -> Iterator[Timing]:
    groups, bad = _group(layers, _kda_geometry, KDA)
    yield from bad
    plan = {
        "prefill": (_kda_conv, _kda_write_gate, _kda_chunk, _kda_gated_rmsnorm),
        "decode": (_kda_decode, _kda_write_gate, _kda_gated_rmsnorm),
        "verify": (_kda_verify, _kda_write_gate, _kda_gated_rmsnorm),
    }
    for geo, members in groups.items():
        for rows in opts.rows:
            for sub in plan[_kind(rows)]:
                name = sub.__name__.removeprefix("_kda_")
                if name == "write_gate" and not geo.write_gate:
                    continue
                try:
                    t = sub(geo, rows, opts)
                except Exception as e:  # noqa: BLE001 - a case never stops the run
                    t = Timing("", KDA, rows, note=f"case failed: {_err(e)}")
                t = replace(t, family=KDA)
                t.extra.setdefault("sub_op", name)
                free()
                for layer in members:
                    yield replace(t, layer_key=layer.key, extra=dict(t.extra))


def _kda_timing(geo: _Kda, rows: int, sub_op: str, seqs: int) -> Timing:
    return Timing(
        "", KDA, rows,
        extra={"sub_op": sub_op, "seqs": seqs, "queries_per_seq": rows // seqs, "num_heads": geo.h,
               "head_k_dim": geo.dk, "head_v_dim": geo.dv},
    )  # fmt: skip


def _kda_params(geo: _Kda):
    a_log = torch.rand(geo.h, device="cuda").mul_(2.0).sub_(1.0)  # fp32, as the layer holds it
    dt_bias = torch.randn(geo.h * geo.dk, device="cuda").mul_(0.1)  # fp32 [H * K]
    return a_log, dt_bias


def _kda_conv(geo: _Kda, rows: int, opts: Options) -> Timing:
    """The q | k | v short conv of one prefill sequence: mixers._conv on the
    same bands (a [rows, q | k | v | g] projection's column slice)."""
    t = _conv(geo.gdn(), rows, opts)
    t.note = "; ".join(p for p in (
        t.note,
        "the plugin rebinds causal_conv1d_fn inside qwen_gdn_linear_attn only: a KDA port reaches "
        "gdn_causal_conv1d_w4_bf16 through the same rebinding",
    ) if p)  # fmt: skip
    return t


def _rda_vscale_plugin(kind: str):
    """(raon1_mini_kernels, folded, what) when the plugin computes the RDA
    write-gate scale (raon1_rda_vscale); folded: the next kernel the plugin
    serves applies it (kda_chunk_fwd at prefill, kda_decode_bf16 at decode /
    verify). (None, False, reason) otherwise."""
    from strix_vllm import disabled

    if disabled("raon1_rda_vscale"):
        return None, False, "raon1_rda_vscale off"
    try:
        from strix_vllm.models.raon1 import kernels as K
    except Exception as e:  # noqa: BLE001 - the plugin module needs the fork's ops
        return None, False, f"raon1_mini_kernels unavailable: {_err(e)}"
    import strix  # noqa: F401  (registers torch.ops.strix)

    if kind == "prefill":
        name, op = "kda_chunk", "kda_chunk_fwd_k128_v128_c64_bf16"
    else:
        name, op = "raon1_kda_decode", "kda_decode_bf16"
    try:
        getattr(torch.ops.strix, op)
        has = True
    except (AttributeError, RuntimeError):
        has = False
    return K, has and not disabled(name), op if has and not disabled(name) else f"{name} not served"


def _kda_write_gate(geo: _Kda, rows: int, opts: Options) -> Timing:
    """RDA's write gate: strix as the plugin serves it (raon1_rda_vscale: the
    Triton scale, the multiply folded into the next strix kernel where it
    serves one), stock as Raon1MiniRDA.forward's torch reference computes it
    (fp32): v scaled per head by exp(logsigmoid(b + w) - logsigmoid(b))."""
    kind = _kind(rows)
    seqs = rows if kind == "decode" else 1
    t = _kda_timing(geo, rows, "write_gate", seqs)
    t.backend = VLLM
    notes = ["stock: the torch reference"]
    act = 2 * rows * geo.h * geo.dv * 2 + 2 * rows * geo.h * 2  # v read and written, b and w read
    copies = copies_for(act) if rows <= DECODE_MAX_ROWS else 1
    if skip := _over_budget(copies * (act + rows * geo.proj_dim * 2) + (16 << 20), opts):
        t.note = "; ".join([*notes, skip])
        return t
    K, folded, what = _rda_vscale_plugin(kind)
    if K is not None and folded:
        # b and w read, the fp32 scale written: the multiply rides on the
        # recurrence's v loads.
        act = rows * geo.h * (2 + 2 + 4)
    t.floor_us, t.floor_kind = read_floor_us(act), "read"
    t.extra.update(floor_bytes=act, copies=copies, scale_folded=bool(K is not None and folded))
    sets = []
    for _ in range(copies):
        v = _bf16(rows, geo.h, geo.dv)
        bw = _bf16(rows, 2 * geo.h)
        sets.append((v, bw[:, : geo.h], bw[:, geo.h :], torch.empty_like(v)))
    t.stock_kernel = "torch: logsigmoid, exp, mul (Raon reference)"

    def stock_launch():
        for v, b, w, out in sets:
            bf, wf = b.float(), w.float()
            ratio = torch.exp(F.logsigmoid(bf + wf) - F.logsigmoid(bf))
            out.copy_((v.float() * ratio.unsqueeze(-1)).to(v.dtype))

    if opts.stock:
        _timed(stock_launch, rows, opts, copies, t, notes, "stock")
    if K is None:
        notes.insert(0, f"no strix path: {what}")
    else:
        if folded:
            t.strix_kernel = f"raon_rda_value_scale (HIP; the multiply folded into {what})"
        else:
            t.strix_kernel = f"raon_rda_value_scale + raon_rda_scale_v (HIP; {what})"
        t.backend = HIP
        notes.insert(0, "strix: the plugin's raon1_rda_vscale (STRIX_DISABLE=raon1_rda_vscale)")

        def strix_launch():
            for v, b, w, _ in sets:
                scale = K.rda_value_scale_hip(b, w)
                if not folded:
                    K.rda_scale_v_hip(v.view(rows, -1), scale, geo.dv)

        _timed(strix_launch, rows, opts, copies, t, notes, "strix")
    t.note = "; ".join(notes)
    return t


def _kda_chunk(geo: _Kda, rows: int, opts: Options) -> Timing:
    """Chunked KDA over one sequence of `rows` tokens, as Kimi's AMD layer
    calls chunk_kda_prefill with the Triton backend: raw post-conv q / k
    (l2norm in the kernel), the raw gate projection, raw beta, A_log,
    dt_bias, the lower bound."""
    t = _kda_timing(geo, rows, "chunk", 1)
    t.backend = VLLM
    notes = ["no strix kernel: gdn_chunk takes one decay per head, KDA one per key channel"]
    chunks = -(-rows // 64) + 1
    need = (rows * geo.h * (2 * geo.dk + 2 * geo.dv + geo.dk) * 2 * 3
            + chunks * geo.h * 64 * 64 * 8 * 3 + 4 * geo.state_bytes + (64 << 20))  # fmt: skip
    if skip := _over_budget(need, opts):
        t.note = "; ".join([*notes, skip])
        return t
    q = _bf16(1, rows, geo.h, geo.dk)
    k = _bf16(1, rows, geo.h, geo.dk)
    v = _bf16(1, rows, geo.h, geo.dv)
    raw_g = _bf16(1, rows, geo.h, geo.dk)
    raw_beta = _bf16(1, rows, geo.h)
    a_log, dt_bias = _kda_params(geo)
    state = torch.zeros(1, geo.h, geo.dv, geo.dk, device="cuda")
    cu = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    t.extra["state_dtype"] = "fp32"

    if opts.stock:
        try:
            import importlib

            kimi = importlib.import_module(KIMI_OPS)
            from vllm.third_party.flash_linear_attention.ops.index import (
                prepare_chunk_indices,
                prepare_chunk_offsets,
            )

            indices = prepare_chunk_indices(cu, 64)
            offsets = prepare_chunk_offsets(cu, 64)
            t.stock_kernel = "chunk_kda_with_fused_gate (Kimi-K3 AMD Triton)"

            def stock_launch():
                kimi.chunk_kda_with_fused_gate(
                    q=q, k=k, v=v, raw_g=raw_g, raw_beta=raw_beta, A_log=a_log, g_bias=dt_bias,
                    initial_state=state, output_final_state=True, lower_bound=geo.lower_bound,
                    use_qk_l2norm_in_kernel=True, cu_seqlens=cu, chunk_indices=indices,
                    chunk_offsets=offsets,
                )  # fmt: skip

        except Exception as e:  # noqa: BLE001
            stock_launch = None
            notes.append(f"stock unavailable: {_err(e)}")
        _timed(stock_launch, rows, opts, 1, t, notes, "stock")

    # The strix KDA chunk kernel (models/raon1/prefill.py's kda_chunk swap).
    hit, reason = _registry(
        "kda_chunk", head_k=geo.dk, head_v=geo.dv, chunk=64, dtype="bf16", l2norm_in_kernel=True,
        lower_bound=geo.lower_bound is not None, state_dtype="fp32",
    )  # fmt: skip
    if hit and geo.lower_bound is not None:
        import strix

        t.strix_kernel, t.backend = hit, HIP
        notes[0] = "strix kda_chunk (plugin: STRIX_DISABLE=kda_chunk)"
        _timed(lambda: strix.kda_chunk_fwd(q[0], k[0], v[0], raw_g[0], raw_beta[0], a_log, dt_bias,
                                           geo.lower_bound, state, cu), rows, opts, 1, t, notes, "strix")  # fmt: skip
        t.note = "; ".join(notes)
        return t
    notes.append(f"kda_chunk: {reason}")
    # The nearest strix kernel: the GDN chunk with one decay per head.
    hit, reason = _registry(
        "gdn_chunk", head_k=geo.dk, head_v=geo.dv, chunk=64, dtype="bf16", l2norm_in_kernel=False,
        state_dtype="fp32",
    )  # fmt: skip
    if hit:
        import strix

        qn = F.normalize(q[0].float(), dim=-1).bfloat16()
        kn = F.normalize(k[0].float(), dim=-1).bfloat16()
        g = F.logsigmoid(torch.randn(rows, geo.h, device="cuda") + 3)
        beta = torch.rand(rows, geo.h, device="cuda")
        proxy = Timing("", KDA, rows)
        _timed(lambda: strix.gdn_chunk_fwd(qn, kn, v[0], g, beta, state, cu), rows, opts, 1, proxy, notes, "strix")
        if proxy.strix_us is not None:
            t.extra.update(proxy_us=proxy.strix_us, proxy_kernel=hit)
            notes.append(f"nearest strix kernel {hit} (one decay per head, q / k normalized before): "
                         f"{proxy.strix_us:.1f} us")
    else:
        notes.append(f"gdn_chunk: {reason}")
    t.note = "; ".join(notes)
    return t


def _kda_decode_op(geo: _Kda, positions: int):
    """(torch.ops.strix.kda_decode_bf16, None) when the plugin serves the RDA
    recurrence of `positions` tokens per request on it (raon1_kda_decode),
    else (None, reason)."""
    from strix_vllm import disabled

    if disabled("raon1_kda_decode"):
        return None, "raon1_kda_decode off"
    if not (geo.dk == geo.dv == 128 and geo.lower_bound is not None):
        return None, "kda_decode_bf16 takes head 128 with a lower bound"
    if positions > 8:
        return None, "kda_decode_bf16 takes <= 8 positions per request"
    import strix  # noqa: F401  (registers torch.ops.strix)

    try:
        return torch.ops.strix.kda_decode_bf16, None
    except (AttributeError, RuntimeError):
        return None, "_C.so without kda_decode_bf16"


def _kda_strix_inputs(geo: _Kda, tokens: int):
    """kda_decode_bf16's per-token inputs: q | k | v [T, 3 H 128] (post-conv),
    the gate projection [T, H 128], beta [T, H], the write-gate scale [T, H]
    (fp32) and the output [T, H, 128]."""
    v_scale = torch.rand(tokens, geo.h, device="cuda").add_(0.5)
    return (_bf16(tokens, geo.h, geo.dv), _bf16(tokens, 3 * geo.h * geo.dk), _bf16(tokens, geo.h * geo.dk),
            _bf16(tokens, geo.h), v_scale)  # fmt: skip


def _kda_decode(geo: _Kda, rows: int, opts: Options) -> Timing:
    """One non-speculative decode step of `rows` sequences, Kimi's AMD
    pure-decode branch (kda.py): causal_conv1d_update into a separate
    buffer, then fused_recurrent_kda_packed_decode; strix: the same conv
    update, then kda_decode_bf16 (raon1_kda_decode, the write-gate scale
    folded in)."""
    seqs = rows
    t = _kda_timing(geo, rows, "decode", seqs)
    t.backend = VLLM
    notes = ["no strix kernel: gdn_decode_mtp_bf16 has one decay per head and a SiLU gate; "
             "Kimi's fused HIP decode is gfx942 / gfx950 only"]
    dim = geo.conv_dim
    lines = seqs + 1
    states = seqs * geo.state_bytes
    copies = copies_for(states)
    conv_state = lines * dim * (geo.width - 1) * 2
    need = copies * (lines * geo.state_bytes + conv_state) + (16 << 20)
    if skip := _over_budget(need, opts):
        t.note = "; ".join([*notes, skip])
        return t
    # Recurrent state read and written; conv state read and written; q | k | v and the gate in.
    nbytes = 2 * states + 2 * seqs * dim * (geo.width - 1) * 2 + seqs * (dim + geo.h * geo.dk) * 2
    t.floor_us, t.floor_kind = read_floor_us(nbytes), "read"
    t.extra.update(floor_bytes=nbytes, copies=copies, state_dtype="fp32")
    op, why = _kda_decode_op(geo, 1)
    if op is not None:
        notes[0] = "strix kda_decode_bf16 (plugin raon1_kda_decode: STRIX_DISABLE=raon1_kda_decode)"
    else:
        notes.append(f"kda_decode_bf16: {why}")
    if not opts.stock and op is None:
        t.note = "; ".join(notes)
        return t
    try:
        import importlib

        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_update,
        )

        kimi = importlib.import_module(KIMI_OPS) if opts.stock else None
    except Exception as e:  # noqa: BLE001 - keep the floor
        t.note = "; ".join([*notes, f"stock unavailable: {_err(e)}"])
        return t
    mixed = _bf16(seqs, geo.proj_dim)
    x = mixed[:, :dim]
    raw_g = _bf16(1, seqs, geo.h, geo.dk)
    raw_beta = _bf16(1, seqs, geo.h)
    w = _bf16(dim, geo.width, gain=0.25)
    a_log, dt_bias = _kda_params(geo)
    idx = torch.arange(1, seqs + 1, dtype=torch.int32, device="cuda")
    out = torch.empty(seqs, dim, dtype=torch.bfloat16, device="cuda")
    sets = [
        (_conv_states(lines, geo.width, dim), torch.randn(lines, geo.h, geo.dv, geo.dk, device="cuda") * 0.1)
        for _ in range(copies)
    ]
    t.stock_kernel = "causal_conv1d_update + fused_recurrent_kda_packed_decode (Kimi-K3 AMD Triton)"

    def stock_launch():
        for cs, ssm in sets:
            y = causal_conv1d_update(x, cs, w, None, activation="silu", conv_state_indices=idx,
                                     validate_data=False, out=out)
            kimi.fused_recurrent_kda_packed_decode(
                mixed_qkv=y, raw_g=raw_g, raw_beta=raw_beta, A_log=a_log, dt_bias=dt_bias,
                lower_bound=geo.lower_bound, initial_state=ssm, state_indices=idx,
            )  # fmt: skip

    if opts.stock:
        _timed(stock_launch, rows, opts, copies, t, notes, "stock")
    if op is not None:
        o, _, g2, beta2, v_scale = _kda_strix_inputs(geo, seqs)
        t.strix_kernel, t.backend = "causal_conv1d_update + kda_decode_bf16", HIP

        def strix_launch():
            for cs, ssm in sets:
                y = causal_conv1d_update(x, cs, w, None, activation="silu", conv_state_indices=idx,
                                         validate_data=False, out=out)
                op(o, y, g2, beta2, v_scale, a_log, dt_bias, ssm, idx, None, None, geo.dk ** -0.5,
                   float(geo.lower_bound))

        _timed(strix_launch, rows, opts, copies, t, notes, "strix")
    t.note = "; ".join(notes)
    return t


def _kda_verify(geo: _Kda, rows: int, opts: Options) -> Timing:
    """A speculative verify window: one sequence of `rows` tokens through
    Kimi's Triton fused_recurrent_kda (gate and beta in the kernel), in its
    spec-decode form as vLLM calls it: 2-D state indices (one slot per draft
    position, each written) and `num_accepted_tokens` (the window starts from
    the first slot's state)."""
    t = _kda_timing(geo, rows, "verify", 1)
    t.backend = VLLM
    notes = ["no strix kernel: gdn_recoverssm_verify_bf16 / gdn_decode_mtp_bf16 take one decay per head"]
    # One state slot per position, plus slot 0 (the null slot: never read).
    slots = rows + 1
    copies = copies_for(slots * geo.state_bytes)
    need = copies * slots * geo.state_bytes + rows * geo.proj_dim * 2 * 4 + (16 << 20)
    if skip := _over_budget(need, opts):
        t.note = "; ".join([*notes, skip])
        return t
    # One state read, `rows` written (one per draft position).
    nbytes = (1 + rows) * geo.state_bytes + rows * (
        geo.conv_dim + geo.h * geo.dk + geo.h * geo.dv
    ) * 2
    t.floor_us, t.floor_kind = read_floor_us(nbytes), "read"
    t.extra.update(floor_bytes=nbytes, copies=copies, state_dtype="fp32", spec_query_len=rows)
    op, why = _kda_decode_op(geo, rows)
    if op is not None:
        notes[0] = "strix kda_decode_bf16, verify form (plugin raon1_kda_decode: STRIX_DISABLE=raon1_kda_decode)"
    else:
        notes.append(f"kda_decode_bf16: {why}")
    kimi = None
    if opts.stock:
        try:
            import importlib

            kimi = importlib.import_module(KIMI_OPS)
        except Exception as e:  # noqa: BLE001 - keep the floor
            notes.append(f"stock unavailable: {_err(e)}")
    if kimi is None and op is None:
        t.note = "; ".join(notes)
        return t
    q = _bf16(1, rows, geo.h, geo.dk)
    k = _bf16(1, rows, geo.h, geo.dk)
    v = _bf16(1, rows, geo.h, geo.dv)
    raw_g = _bf16(1, rows, geo.h, geo.dk)
    raw_beta = _bf16(1, rows, geo.h)
    a_log, dt_bias = _kda_params(geo)
    cu = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    # A 1-D index means one token per sequence (the kernel asserts T == N):
    # a verify window takes [N, rows] slots and the accepted-token count.
    idx = torch.arange(1, slots, dtype=torch.int32, device="cuda").view(1, rows)
    accepted = torch.ones(1, dtype=torch.int32, device="cuda")
    states = [
        torch.randn(slots, geo.h, geo.dv, geo.dk, device="cuda") * 0.1 for _ in range(copies)
    ]
    if kimi is not None:
        t.stock_kernel = "fused_recurrent_kda (Kimi-K3 AMD Triton, spec-decode form)"

        def stock_launch():
            for st in states:
                kimi.fused_recurrent_kda(
                    q=q, k=k, v=v, raw_g=raw_g, raw_beta=raw_beta, A_log=a_log, dt_bias=dt_bias,
                    lower_bound=geo.lower_bound, initial_state=st, cu_seqlens=cu, ssm_state_indices=idx,
                    num_accepted_tokens=accepted,
                )  # fmt: skip

        _timed(stock_launch, rows, opts, copies, t, notes, "stock")
    if op is not None:
        o, mixed, g2, beta2, v_scale = _kda_strix_inputs(geo, rows)
        t.strix_kernel, t.backend = "kda_decode_bf16 (verify)", HIP

        def strix_launch():
            for st in states:
                op(o, mixed, g2, beta2, v_scale, a_log, dt_bias, st, idx, cu, accepted, geo.dk ** -0.5,
                   float(geo.lower_bound))

        _timed(strix_launch, rows, opts, copies, t, notes, "strix")
    t.note = "; ".join(notes)
    return t


def _kda_gated_rmsnorm(geo: _Kda, rows: int, opts: Options) -> Timing:
    """Per-head RMSNorm x sigmoid(g) of the KDA output (Raon o_norm + full
    rank gate, Kimi FusedRMSNormGated(activation="sigmoid")): g a strided
    view of a merged q | k | v | g projection."""
    t = _kda_timing(geo, rows, "gated_rmsnorm", rows if _kind(rows) == "decode" else 1)
    notes: list[str] = []
    act = 3 * rows * geo.h * geo.dv * 2
    copies = copies_for(act)
    need = copies * (rows * geo.proj_dim * 2 + 2 * rows * geo.h * geo.dv * 2) + (16 << 20)
    if skip := _over_budget(need, opts):
        t.note = skip
        return t
    t.floor_us, t.floor_kind = read_floor_us(act), "read"
    t.extra.update(floor_bytes=act, copies=copies)
    off = geo.conv_dim
    pairs = []
    for _ in range(copies):
        buf = _bf16(rows, geo.proj_dim)
        z = buf[:, off:].reshape(rows, geo.h, geo.dv)
        pairs.append((_bf16(rows, geo.h, geo.dv), z))
    w = torch.ones(geo.dv, dtype=torch.bfloat16, device="cuda")

    hit, reason = _registry(
        "rms_norm_gated", hidden=geo.dv, dtype="bf16", weight_dtype="bf16", group_size=None,
        norm_before_gate=True, activation="sigmoid",
    )  # fmt: skip
    strix_launch = None
    if hit:
        t.strix_kernel, t.backend = hit, HIP
        notes.append("StrixRMSNormGated hooks RMSNormGated: a port on Kimi's FusedRMSNormGated does not reach it")

        def strix_launch():
            for x, z in pairs:
                torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(x, z, w, NORM_EPS, 1)
    else:
        t.backend = VLLM
        notes.append("no strix kernel: " + reason)
    _timed(strix_launch, rows, opts, copies, t, notes, "strix")

    if opts.stock:
        try:
            from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated

            t.stock_kernel = "rms_norm_gated sigmoid (FusedRMSNormGated, vLLM FLA Triton)"

            def stock_launch():
                for x, z in pairs:
                    rms_norm_gated(x, z, w, None, "sigmoid", eps=NORM_EPS)

        except Exception as e:  # noqa: BLE001
            stock_launch = None
            notes.append(f"stock unavailable: {_err(e)}")
        _timed(stock_launch, rows, opts, copies, t, notes, "stock")
    t.note = "; ".join(notes) or None
    return t


# ---------------------------------------------------------------------- MLA


@dataclass(frozen=True)
class _Mla:
    heads: int
    kv_lora: int
    rope: int
    nope: int
    vd: int
    causal: bool = True

    @property
    def latent(self) -> int:
        return self.kv_lora + self.rope

    @property
    def qk(self) -> int:
        return self.nope + self.rope


def _mla_geometry(layer: Layer) -> tuple[_Mla | None, str | None]:
    g = layer.geometry
    try:
        geo = _Mla(int(g["num_heads"]), int(g["kv_lora_rank"]), int(g["qk_rope_head_dim"]),
                   int(g["qk_nope_head_dim"]), int(g["v_head_dim"]), bool(g.get("causal", True)))
    except (KeyError, TypeError, ValueError):
        return None, "geometry lacks num_heads / kv_lora_rank / qk_rope_head_dim / qk_nope_head_dim / v_head_dim"
    return geo, None


# The strix kernel nearest to the absorbed decode: attn_decode head 512 GQA 8.
PROXY_HD, PROXY_GQA = 512, 8


def _mla_cases(layers: list[Layer], opts: Options) -> Iterator[Timing]:
    groups, bad = _group(layers, _mla_geometry, MLA)
    yield from bad
    if not groups:
        return
    try:
        env = attn_mod._Env()
    except Exception as e:  # noqa: BLE001
        note = f"cannot import strix / strix_vllm / vLLM attention: {type(e).__name__}: {e}"
        for members in groups.values():
            for layer in members:
                yield Timing(layer.key, MLA, 0, note=note)
        return
    others = [kv for kv in opts.kv_dtypes if attn_mod.KV_NAMES.get(kv) != "bf16"]
    kv_note = (
        f"latent cache bf16 ({', '.join(others)} has no MLA layout): bf16 rows only"
        if others
        else None
    )
    for geo, members in groups.items():
        for depth in opts.depths:
            for kind, seqs, qps in attn_mod._batches(opts.rows):
                if kind == "prefill" and qps > depth:
                    continue
                try:
                    if kind == "prefill":
                        t = _mla_prefill(env, geo, depth, qps, opts)
                    else:
                        t = _mla_decode(env, geo, depth, kind, seqs, qps, opts)
                except Exception as e:  # noqa: BLE001
                    t = Timing("", MLA, seqs * qps, depth=depth,
                               note=f"case failed: {type(e).__name__}: {e}"[:300],
                               extra={"batch": kind, "seqs": seqs, "queries_per_seq": qps})
                t = replace(t, family=MLA, kv_dtype="bf16")
                free()
                if kv_note:
                    t.note = "; ".join(p for p in (t.note, kv_note) if p)
                for layer in members:
                    yield replace(t, layer_key=layer.key, extra=dict(t.extra))


def _mla_decode_plugin(geo: _Mla, qps: int):
    """(strix_vllm.models.raon1.decode, None) when the plugin serves this absorbed
    decode on mla_decode_bf16 (the Raon1MiniMLA layers' forward_mqa), else
    (None, reason)."""
    from strix_vllm import disabled

    if disabled("mla_decode"):
        return None, "mla_decode off"
    hit, reason = _registry("mla_decode", latent_dim=geo.kv_lora, rope_dim=geo.rope, dtype="bf16",
                            kv_dtype="bf16", query_len=qps)  # fmt: skip
    if not hit:
        return None, f"mla_decode: {reason}"
    try:
        from strix_vllm.models.raon1 import decode as raon1_decode
    except Exception as e:  # noqa: BLE001
        return None, f"strix_vllm.models.raon1.decode unavailable: {_err(e)}"
    if not raon1_decode.has_op():
        return None, "_C.so without mla_decode_bf16"
    return raon1_decode, None


def _mla_decode(env, geo: _Mla, depth: int, kind: str, seqs: int, qps: int, opts: Options) -> Timing:
    rows = seqs * qps
    page = attn_mod.PAGE
    t = Timing("", MLA, rows, depth=depth,
               extra={"batch": kind, "seqs": seqs, "queries_per_seq": qps, "page": page,
                      "latent_dim": geo.latent, "num_heads": geo.heads})
    notes = [f"no strix kernel for the absorbed MLA decode (K {geo.latent}, V {geo.kv_lora} aliased, "
             f"{geo.heads} heads on one latent head)"]
    t.backend = VLLM
    seq_len = depth + qps
    keys = seq_len
    kv_bytes = seqs * keys * geo.latent * 2
    t.extra.update(visible_keys=keys, kv_bytes=kv_bytes)
    t.floor_us, t.floor_kind = read_floor_us(kv_bytes), "read"
    live = attn_mod._live_blocks(seq_len, keys)
    copies = copies_for(kv_bytes)
    block = page * geo.latent * 2
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    from vllm.v1.attention.backends.mla.triton_mla import _compute_num_kv_splits

    splits = _compute_num_kv_splits(seq_len, sm)
    scratch = rows * geo.heads * splits * (geo.kv_lora + 1) * 4
    need = (1 + copies * seqs * len(live)) * block + scratch + 3 * rows * geo.heads * geo.latent * 2 + (16 << 20)
    if need > budget_bytes(opts) and copies > 1:
        copies = 1
        need = (1 + seqs * len(live)) * block + scratch + (16 << 20)
    if need > budget_bytes(opts):
        t.note = "; ".join([*notes, f"skipped: needs {need / GIB:.1f} GiB, over the memory budget"])
        return t
    t.extra.update(copies=copies, case_bytes=need, num_kv_splits=splits)
    blocks = 1 + copies * seqs * len(live)
    cache = torch.empty(blocks, page, geo.latent, dtype=torch.bfloat16, device="cuda").normal_()
    tables = attn_mod._tables(seqs, live, copies, False, blocks, opts.seed)  # [copies, seqs, entries]
    gen = torch.Generator(device="cuda").manual_seed(opts.seed)
    q = torch.randn(rows, geo.heads, geo.latent, generator=gen, device="cuda").bfloat16()
    lens = torch.full((seqs,), seq_len, dtype=torch.int32, device="cuda")
    scale = geo.qk ** -0.5

    if opts.stock:
        from vllm.v1.attention.ops.triton_decode_attention import decode_attention_fwd

        kbuf = cache.unsqueeze(2)
        vbuf = kbuf[..., : geo.kv_lora]
        o = torch.empty(rows, geo.heads, geo.kv_lora, dtype=torch.bfloat16, device="cuda")
        lse = torch.empty(rows, geo.heads, dtype=torch.float32, device="cuda")
        logits = torch.empty(rows, geo.heads, splits, geo.kv_lora + 1, dtype=torch.float32, device="cuda")
        one = torch.ones((), dtype=torch.float32, device="cuda")
        if qps > 1:
            # forward_mqa: one row per (request, token), the block table repeated,
            # row t of a request sees the prefix plus tokens 0..t
            off = torch.arange(1 - qps, 1, device="cuda", dtype=torch.int32)
            row_lens = (lens.unsqueeze(1) + off).flatten().clamp(min=0) if geo.causal else lens.repeat_interleave(qps)
            row_tables = [tb.repeat_interleave(qps, dim=0) for tb in tables]
        else:
            row_lens, row_tables = lens, list(tables)
        t.stock_kernel = "decode_attention_fwd (vLLM TRITON_MLA)"

        def stock_launch():
            for tb in row_tables:
                decode_attention_fwd(q, kbuf, vbuf, o, lse, tb, row_lens, logits, splits, scale, page,
                                     k_scale=one, v_scale=one, is_mla=True)

        _timed(stock_launch, rows, opts, copies, t, notes, "stock")

    # The served strix path: raon1_decode.mla_decode (its own split count,
    # graphs captured at max_model_len CAPTURE_LEN).
    dec_mod, why = _mla_decode_plugin(geo, qps)
    if dec_mod is not None:
        q_nope, q_pe = q[..., : geo.kv_lora], q[..., geo.kv_lora :]
        out = torch.empty(rows, geo.heads, geo.kv_lora, dtype=torch.bfloat16, device="cuda")
        notes[0] = ("strix mla_decode_bf16 (plugin raon1_decode: TritonMLAImpl.forward_mqa of Raon's MLA "
                    "layers; STRIX_DISABLE=mla_decode)")
        t.strix_kernel, t.backend = "mla_decode_bf16", HIP

        def strix_launch():
            for tb in tables:
                dec_mod.mla_decode(q_nope, q_pe, cache, lens, tb, scale, geo.causal, attn_mod.CAPTURE_LEN,
                                   out=out)

        _timed(strix_launch, rows, opts, copies, t, notes, "strix")
        t.note = "; ".join(notes)
        return t
    notes.append(why)

    # The nearest strix kernel: head 512 GQA 8 on the latent's first 512
    # channels, the query heads over latent-aliasing KV heads.
    if geo.heads % PROXY_GQA == 0 and geo.kv_lora >= PROXY_HD:
        hkv = geo.heads // PROXY_GQA
        pgeo = attn_mod._Geo(PROXY_HD, geo.heads, hkv, -1, False, geo.causal)
        kernel, psplits, kernels, _ = attn_mod._route(env, pgeo, "bf16", seqs, qps, seq_len, kind)
        if kernel != "triton":
            view = cache.unsqueeze(2).expand(blocks, page, hkv, geo.latent)[..., :PROXY_HD]
            b = SimpleNamespace(
                geo=pgeo, k=view, v=view, ks=None, vs=None, qps=qps, seq_len=seq_len, scale=scale,
                tables=tables, q=q[..., :PROXY_HD].contiguous(), lens=lens, sinks=None,
                cu=torch.arange(seqs + 1, dtype=torch.int32, device="cuda") * qps,
            )  # fmt: skip
            extra = {}
            if kernel == "verify" and hasattr(env.plug, "verify_args"):
                extra = env.plug.verify_args(kernels, kernel, "bf16", qps, seqs, hkv, -1, geo.causal)
            proxy = Timing("", MLA, rows)
            _timed(attn_mod._strix_run(env, kernel, psplits, b, extra), rows, opts, copies, proxy, notes, "strix")
            if proxy.strix_us is not None:
                name = "attn_decode_bf16" if kernel == "decode" else "attn_prefill_bf16 (split-KV)"
                t.extra.update(proxy_us=proxy.strix_us, proxy_kernel=name, proxy_splits=psplits)
                notes.append(f"nearest strix kernel {name} head {PROXY_HD} GQA {PROXY_GQA} on the latent "
                             f"({hkv} KV heads aliasing it, rope channels left out): {proxy.strix_us:.1f} us")
        else:
            notes.append(f"nearest strix kernel (head {PROXY_HD} GQA {PROXY_GQA}): no route for this batch")
    t.note = "; ".join(notes)
    return t


def _mla_prefill(env, geo: _Mla, depth: int, qps: int, opts: Options) -> Timing:
    """MLA prefill as vLLM's MLA backend runs it on the up-projected K / V: the
    qps new tokens causal, plus (depth > qps) one context chunk of
    depth - qps keys, non-causal with the LSE. strix: mla_prefill_bf16;
    stock: the fork's Triton MLA prefill backend. Without either, attn.py's
    per-head MHA case (_mla_prefill_mha)."""
    hit, reason = _registry("mla_prefill", qk_head_dim=geo.qk, v_head_dim=geo.vd, gqa=1, dtype="bf16",
                            causal=True, paged=False)  # fmt: skip
    try:
        from vllm.v1.attention.backends.mla.prefill import triton_prefill
    except ImportError:
        triton_prefill = None
    if not hit or triton_prefill is None:
        t = _mla_prefill_mha(env, geo, depth, qps, opts)
        t.note = "; ".join(p for p in (t.note, f"mla_prefill: {reason or 'no fork Triton MLA prefill'}") if p)
        return t
    import strix

    ctx = depth - qps
    t = Timing("", MLA, qps, depth=depth,
               extra={"batch": "prefill", "seqs": 1, "queries_per_seq": qps, "context_keys": ctx})  # fmt: skip
    notes: list[str] = []
    need = (qps * geo.heads * (2 * geo.qk + 2 * 256 + geo.vd) + max(ctx, 0) * geo.heads * (geo.qk + 256)) * 2
    if skip := _over_budget(need + (64 << 20), opts):
        t.note = skip
        return t
    h, scale = geo.heads, geo.qk**-0.5
    q = _bf16(qps, h, geo.qk)

    def kv(n):
        full = _bf16(max(n, 1), h, geo.nope + geo.vd)
        k = torch.empty(max(n, 1), h, geo.qk, device="cuda", dtype=torch.bfloat16)
        k[..., : geo.nope] = full[..., : geo.nope]
        k[..., geo.nope :] = _bf16(max(n, 1), 1, geo.rope)
        return k[:n], full[:n, :, geo.nope :]

    k_new, v_new = kv(qps)
    k_ctx, v_ctx = kv(ctx)
    cu_q = torch.tensor([0, qps], dtype=torch.int32, device="cuda")
    cu_c = torch.tensor([0, ctx], dtype=torch.int32, device="cuda")

    def launch(fn):
        def run():
            fn(q, k_new, v_new, cu_q, cu_q, qps, scale, True, ctx > 0)
            if ctx > 0:
                fn(q, k_ctx, v_ctx, cu_q, cu_c, qps, scale, False, True)
        return run

    def strix_fn(q_, k_, v_, cq, ck, _max_q, sc, causal, lse):
        return strix.mla_prefill(q_, k_, v_, cq, ck, sc, causal, lse)

    t.strix_kernel, t.backend = hit, HIP
    t.stock_kernel = "triton_prefill.mla_prefill_attention (strix-vllm fork)"
    _timed(launch(strix_fn), qps, opts, 1, t, notes, "strix")
    if opts.stock:
        _timed(launch(triton_prefill.mla_prefill_attention), qps, opts, 1, t, notes, "stock")
    flops = 2 * h * (geo.qk + geo.vd) * (qps * (qps + 1) / 2 + qps * max(ctx, 0))
    t.extra.update(attn_flops=flops, mla_v_head_dim=geo.vd)
    ctx_flops = 2 * max(ctx, 0) * geo.kv_lora * h * (geo.nope + geo.vd)
    notes.append(f"new tokens causal + one context chunk of {max(ctx, 0)} keys; the context gather, its kv_b_proj "
                 f"expansion ({ctx_flops / 1e9:.0f} GFLOP) and merge_attn_states are not timed")  # fmt: skip
    t.note = "; ".join(notes)
    return t


def _mla_prefill_mha(env, geo: _Mla, depth: int, qps: int, opts: Options) -> Timing:
    """attn.py's prefill case on the expanded per-head K / V (V padded to
    the K width: unified_attention takes one head size)."""
    pgeo = attn_mod._Geo(geo.qk, geo.heads, geo.heads, -1, False, geo.causal)
    t = attn_mod._case(env, pgeo, "bf16", depth, "prefill", 1, qps, opts)
    # kv_b_proj expands the cached context per head (K nope + V) before the attention
    flops = 2 * depth * geo.kv_lora * geo.heads * (geo.nope + geo.vd)
    t.extra.update(ctx_expand_flops=flops, mla_v_head_dim=geo.vd)
    if t.backend != HIP:
        t.backend = t.backend or TRITON
    t.note = "; ".join(p for p in (
        t.note,
        f"MLA prefill as per-head MHA (K {geo.qk}, V {geo.vd} padded to {geo.qk}); vLLM's MLA prefill runs flash_attn "
        f"varlen on ROCm; the context's kv_b_proj expansion ({flops / 1e9:.0f} GFLOP) is not timed",
    ) if p)  # fmt: skip
    return t


# ---------------------------------------------------------------------- mHC


@dataclass(frozen=True)
class _Mhc:
    n: int
    c: int
    sel: int
    post: float
    eps: float


def _mhc_geometry(layer: Layer) -> tuple[_Mhc | None, str | None]:
    g = layer.geometry
    try:
        geo = _Mhc(int(g["streams"]), int(g["hidden"]), int(g["selector_rows"]), float(g.get("post_factor") or 2.0),
                   float(g.get("eps") or 1e-5))
    except (KeyError, TypeError, ValueError):
        return None, "geometry lacks streams / hidden / selector_rows"
    if geo.sel != 2 * geo.n + (geo.n - 1) ** 2:
        return None, f"{geo.sel} selector rows, the chart needs {2 * geo.n + (geo.n - 1) ** 2}"
    return geo, None


def _helmert(n: int) -> torch.Tensor:
    q = torch.zeros(n, n - 1)
    for k in range(1, n):
        q[:k, k - 1] = 1.0
        q[k, k - 1] = -float(k)
        q[:, k - 1] /= math.sqrt(k * (k + 1.0))
    return q


def _mhc_cases(layers: list[Layer], opts: Options) -> Iterator[Timing]:
    groups, bad = _group(layers, _mhc_geometry, MHC)
    yield from bad
    for geo, members in groups.items():
        for rows in opts.rows:
            try:
                ts = _mhc_site(geo, rows, opts)
            except Exception as e:  # noqa: BLE001
                ts = [Timing("", MHC, rows, note=f"case failed: {_err(e)}", extra={"sub_op": "site"})]
            free()
            for t in ts:
                for layer in members:
                    yield replace(t, layer_key=layer.key, extra=dict(t.extra))


def _mhc_plugin_site(geo: _Mhc):
    """The fork's RaonMHC site (and a norm stand-in) with synthetic weights,
    as bench/kernels/mhc.py builds it."""
    from vllm.models.raon1_mini.amd.mhc import RaonMHC

    cfg = SimpleNamespace(raon_mhc_streams=geo.n, hidden_size=geo.c, raon_mhc_selector_eps=geo.eps,
                          raon_mhc_post_factor=geo.post)
    site = RaonMHC(cfg)
    with torch.no_grad():
        site.phi.normal_(0, 0.01)
        site.alpha.uniform_(0.5, 1.5)
        site.bias.normal_()
        site.eta.normal_()
    site = site.cuda()
    site.process_weights_after_loading()
    norm = SimpleNamespace(weight=(torch.rand(geo.c, device="cuda") + 0.5).bfloat16(), eps=NORM_EPS)
    return site, norm


def _mhc_site(geo: _Mhc, rows: int, opts: Options) -> list[Timing]:
    """One site boundary as Raon1MiniDecoderLayer.forward runs it, on `rows`
    token rows: the plugin's mhc_post_pre (strix) and the torch reference
    (stock: route, aggregate + RMSNorm, mix)."""
    n, c = geo.n, geo.c
    width = n * c
    stream_b = rows * width * 2
    copies = copies_for(stream_b + rows * c * 2) if rows <= DECODE_MAX_ROWS else 1
    need = copies * (stream_b * 5 + rows * c * 8) + geo.sel * width * 2 + (16 << 20)
    base = {"streams": n, "hidden": c, "selector_rows": geo.sel}
    if skip := _over_budget(need, opts):
        return [Timing("", MHC, rows, note=skip, extra={**base, "sub_op": "site"})]
    w = _bf16(geo.sel, width, gain=0.02)  # phi_pre | phi_post | res.phi_z, concatenated once
    alpha = torch.ones(3, device="cuda")
    b_pre, b_post, b_z = (torch.zeros(k, device="cuda") for k in (n, n, (n - 1) ** 2))
    eta = torch.zeros((), device="cuda")
    q = _helmert(n).cuda()
    eye = torch.eye(n, device="cuda")
    chart_b = 0.5 * (eye + torch.full_like(eye, 1.0 / n))
    norm_w = torch.ones(c, dtype=torch.bfloat16, device="cuda")
    sets = []
    for _ in range(copies):
        stream = _bf16(rows, n, c)
        branch = _bf16(rows, c)
        sets.append(SimpleNamespace(stream=stream, branch=branch))

    def route(st):
        flat = st.stream.reshape(rows, width)
        inv = torch.rsqrt(flat.float().pow(2).mean(-1, keepdim=True) + geo.eps)
        z = F.linear(flat, w).float() * inv
        h_pre = torch.sigmoid(alpha[0] * z[:, :n] + b_pre)
        h_post = geo.post * torch.sigmoid(alpha[1] * z[:, n : 2 * n] + b_post)
        t_z = alpha[2] * z[:, 2 * n :] + b_z
        e = torch.einsum("im,bmk,jk->bij", q, t_z.reshape(rows, n - 1, n - 1), q)
        rho = (-e / chart_b).amax(dim=(-2, -1)).clamp_min(0.0)
        phi = chart_b + e / (1.0 + rho)[:, None, None]
        gamma = torch.sigmoid(eta)
        st.h_pre, st.h_post, st.h_res = h_pre, h_post, (1.0 - gamma) * eye + gamma * phi

    def aggregate(st):
        st.sf = st.stream.float()
        x = torch.einsum("bn,bnc->bc", st.h_pre, st.sf)
        xr = x.to(torch.bfloat16).float()
        st.branch_in = (xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + NORM_EPS) * norm_w.float()).bfloat16()

    def mix(st):
        mixed = torch.einsum("bij,bjc->bic", st.h_res, st.sf)
        st.stream.copy_((mixed + st.h_post.unsqueeze(-1) * st.branch.float().unsqueeze(1)).to(torch.bfloat16))

    def stock(st):
        mix(st)
        route(st)
        aggregate(st)

    floor_b = 2 * stream_b + 2 * rows * c * 2 + geo.sel * width * 2
    t = Timing("", MHC, rows, backend=VLLM,
               extra={**base, "sub_op": "site", "copies": copies, "floor_bytes": floor_b,
                      "seqs": rows if _kind(rows) == "decode" else 1})
    t.floor_us, t.floor_kind = read_floor_us(floor_b), "read"
    notes = []
    if t.floor_us is None:
        notes.append(f"{floor_b / 1024:.0f} KiB moved: launch-bound, no read floor")
    strix_launch = None
    try:
        from strix_vllm import disabled
        from strix_vllm.models.raon1 import mini as p

        if disabled("mhc"):
            notes.append("STRIX_DISABLE=mhc: the fork's torch RaonMHC")
        elif not p._has_mhc_ops():
            notes.append("no strix kernel: torch.ops.strix.mhc_post_pre_bf16 missing")
        elif n != 4 or c % 256 or c > 4096:
            notes.append(f"no strix kernel: {n} streams x {c} (mhc_*_bf16 take 4 streams, C % 256, C <= 4096)")
        else:
            site, norm = _mhc_plugin_site(geo)
            for st in sets:
                h_pre, h_post, h_res = site.route(st.stream.view(rows, -1))
                st.coef = torch.cat([h_pre, h_post, h_res.reshape(rows, -1)], 1).float().contiguous()

            def strix_launch():
                for st in sets:
                    p.mhc_post_pre(st.stream, st.branch, st.coef, site, norm)

            strix_launch()
            torch.cuda.synchronize()
            t.backend = HIP
            t.strix_kernel = ("mhc_post_pre_bf16 (one launch)" if rows <= p._MHC_FUSED_MAX_TOKENS
                              else "mhc_post_pre_bf16 (token kernel)")
    except Exception as e:  # noqa: BLE001 - keep the stock number
        notes.append(f"strix failed: {_err(e)}")
        torch.cuda.synchronize()
        strix_launch = None
    if strix_launch is not None:
        _timed(strix_launch, rows, opts, copies, t, notes, "strix")
    if opts.stock:
        for st in sets:  # eager h_* / sf for the first mix
            route(st)
            aggregate(st)
        torch.cuda.synchronize()
        t.stock_kernel = "torch RaonMHC: mix + route + aggregate + RMSNorm"
        _timed(lambda: [stock(st) for st in sets], rows, opts, copies, t, notes, "stock")
    t.note = "; ".join(notes) or None
    return [t]
