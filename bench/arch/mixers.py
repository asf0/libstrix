# SPDX-License-Identifier: GPL-3.0-only
"""Mixer cases for the architecture profiler (GPU): Qwen GDN layers timed
per sub-op, LFM2.5 short convs on vLLM's path, pointers for QSA and Inkling.

GDN (Qwen3.6-35B-A3B, Qwen3.8-27B `linear_attn`): one Timing per sub-op and
row count, `extra["sub_op"]` naming it, shapes from the layer geometry:

    prefill (> 16 rows)  chunk, conv, post_conv, gated_rmsnorm
    decode (1, 4, 16)    decode (vLLM's packed recurrent step), gated_rmsnorm
    verify (other <= 16) recoverssm_verify, one request of that many tokens

The strix column is the plugin's path. conv, post_conv and recoverssm_verify
call the plugin's own wrappers (strix_vllm/gdn.py `_wrap_conv`,
`_wrap_post_conv`, `_wrap_recoverssm_verify`) around a stand-in for the vLLM
function that records a fallback: a wrapper that refuses the tensors leaves
the strix column empty. chunk and gated_rmsnorm live in classes the plugin
defines inside `register()`, so their op calls are mirrored here. The stock
column is the function the plugin replaces. Where the kernel table
(`strix.explain`) has no row for the geometry, only stock is timed and the
note gives the table's reason. The decode step has no strix kernel.

Mamba2 (NemotronH `mixer.*`) is listed as a pointer only: its recurrence and
state update stay on vLLM's Triton path, with no libstrix timing case yet.

Floors (floor_kind "read") are the bytes a memory-bound sub-op must move,
reads and writes, at the read bandwidth; chunk is compute-bound and has none.
Small states and activations are copied and every timed call walks all
copies (`per` = copies), so a replay reads them from DRAM, not the 32 MB
Infinity Cache.

conv (LFM2.5 ShortConv): no strix path; vLLM's causal_conv1d_fn (prefill) and
causal_conv1d_update (decode) as ShortConv.forward_cuda calls them, stock only.

QSA (Qwen3.8-Flash-Next) is not parameterized here (its cost depends on the
real token selections): one Timing per layer, rows 0, no times, the note and
`extra["commands"]` naming the scripts that measure it.

Inkling 2 (the ROCm port with the plugin, python/strix_vllm/models/inkling2/), on
synthetic tensors in the served layouts:

    rel attention  per KV dtype and depth like attn.py: decode / verify on
                   strix::inkling_rel_attn_decode with the plugin's
                   _verify_plan (the port's Triton kernel where the plugin
                   hands the batch back), prefill on the plugin's
                   _rel_attention (window layers compute their logits from
                   the clipped r, full layers read the sheared table); stock
                   the port's Triton kernels, bf16 KV only (they have no int8
                   path). Floor: the visible K / V bytes plus the queries'
                   rows of the relative table, decode and verify only.
    kv_conv        strix::inkling2_kv_conv per KV dtype: every batch of an
                   int8 cache, prefill (>= 2048 rows) of a bf16 one; bf16
                   decode runs inside the port's fused Triton prologue (not
                   separable, not timed).
    controllers    one layer visit of a loop pass after the first: the
                   plugin's blend for the attention streams (3) and the MLP
                   stream (1); stock the port's unfused blend (two bmm).
    short convs    attn_sconv / mlp_sconv (conv family): the port's Triton
                   short_conv on its stream of the shared conv state; no
                   strix path, stock only.

The attention-residual and cross-pass query vectors are out of the budget
(block mixing weights, no GEMM) and not timed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .attn import budget_bytes
from .schema import CONV, DECODE_MAX_ROWS, DECODE_SEQS, GDN, HIP, INKLING, MAMBA, QSA, VLLM, Layer, Options, Timing
from .timing import copies_for, free, read_floor_us, time_us

FAMILIES = (GDN, MAMBA, QSA, INKLING, CONV)

GIB = 1 << 30
# RMSNormGated eps of the Qwen GDN layers (config rms_norm_eps).
NORM_EPS = 1e-6

QSA_COMMANDS = (
    "VLLM_UPSTREAM=<vllm checkout> bench/upstream.sh python bench/kernels/qsa_union.py "
    "--ctx 131072  (strix qsa_union / qsa_rows vs vLLM's Triton QSA attention; "
    "--indices <dumped logical_indices.pt> for real selections)",
    "VLLM_UPSTREAM=<vllm checkout> bench/upstream.sh python bench/kernels/qsa_indexer.py "
    "--ctx 131072  (strix qsa_indexer vs vLLM's indexer scoring)",
    "VLLM_UPSTREAM=<vllm checkout> bench/upstream.sh python bench/kernels/qsa_sparse.py"
    "  (vLLM's Triton QSA attention, launch-parameter sweep)",
)
QSA_SCRIPTS = (
    "bench/kernels/qsa_union.py",
    "bench/kernels/qsa_indexer.py",
    "bench/kernels/qsa_sparse.py",
)
QSA_NOTE = (
    "QSA cost depends on the real token selections, not timed here; qsa_decode_fp8 "
    "has no op-level script (served numbers in docs/kernels.md). Measure with: "
)


def cases(layers: list[Layer], opts: Options) -> Iterator[Timing]:
    by_family: dict[str, list[Layer]] = {f: [] for f in FAMILIES}
    for layer in layers:
        if layer.family in by_family:
            by_family[layer.family].append(layer)
    yield from _gdn_cases(by_family[GDN], opts)
    for layer in by_family[MAMBA]:
        yield Timing(
            layer.key,
            MAMBA,
            0,
            note="Mamba2 recurrence/state update uses vLLM's Triton path; no libstrix timing case",
        )
    for layer in by_family[QSA]:
        yield Timing(
            layer.key, QSA, 0, note=QSA_NOTE + " | ".join(QSA_COMMANDS),
            extra={"scripts": list(QSA_SCRIPTS), "commands": list(QSA_COMMANDS)},
        )  # fmt: skip
    from . import inkling

    yield from inkling.cases(by_family[INKLING], opts)
    yield from _conv_cases(by_family[CONV], opts)


def _kind(rows: int) -> str:
    if rows in DECODE_SEQS:
        return "decode"
    return "verify" if rows <= DECODE_MAX_ROWS else "prefill"


def _err(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"[:200]


def _registry(op: str, **geometry) -> tuple[str | None, str | None]:
    """(kernel the table picks, None) or (None, the table's reasons)."""
    import strix

    rows = strix.explain(op, **geometry)
    hit = next((r["name"] for r in rows if r["ok"]), None)
    if hit:
        return hit, None
    return None, "; ".join(r["reason"] for r in rows) or f"no kernel for {op}"


class _Fallback:
    """Stands in for the vLLM function a plugin wrapper falls back to, and
    records that it did."""

    def __init__(self, fn: Callable) -> None:
        self.fn, self.hit = fn, False

    def __call__(self, *args, **kwargs):
        self.hit = True
        return self.fn(*args, **kwargs)


def _timed(launch: Callable | None, rows: int, opts: Options, per: int, t: Timing,
           notes: list[str], column: str) -> None:  # fmt: skip
    """Times one path into t.<column>_us ("strix" | "stock"); a failure
    becomes a note."""
    if launch is None:
        return
    try:
        us, timer = time_us(launch, rows, opts.reps, per=per)
        setattr(t, f"{column}_us", us)
        t.extra[f"timer_{column}"] = timer
    except Exception as e:  # noqa: BLE001 - one path failing keeps the other
        notes.append(f"{column} failed: {_err(e)}")
        torch.cuda.synchronize()


def _plugin_path(hit: str | None, reason: str | None, fallback: _Fallback,
                 launch: Callable, what: str, t: Timing,
                 notes: list[str]) -> Callable | None:  # fmt: skip
    """The strix launch through a plugin wrapper, or None: no table row,
    the probe call failed, or the wrapper fell back to vLLM."""
    if not hit:
        t.backend = VLLM
        notes.append(f"no strix kernel: {reason}")
        return None
    t.strix_kernel, t.backend = hit, HIP
    try:
        launch()
    except Exception as e:  # noqa: BLE001 - keep the stock number
        notes.append(f"strix failed: {_err(e)}")
        torch.cuda.synchronize()
        return None
    if fallback.hit:
        t.strix_kernel, t.backend = None, VLLM
        notes.append(f"no strix kernel: the plugin's {what} refuses these tensors")
        return None
    return launch


def _conv_metadata(rows: int, notes: list[str]):
    """The causal_conv1d metadata vLLM's builders compute once per step for
    one prefill sequence; without it causal_conv1d_fn rebuilds it on the host
    on every call (a device sync)."""
    try:
        from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

        nums, batch_ptr, offsets = compute_causal_conv1d_metadata(
            torch.tensor([0, rows], dtype=torch.int32), device=torch.device("cuda")
        )
    except Exception as e:  # noqa: BLE001 - the call works without it, slower
        notes.append(f"stock conv without precomputed metadata ({_err(e)})")
        return None
    return SimpleNamespace(nums_dict=nums, batch_ptr=batch_ptr, token_chunk_offset_ptr=offsets)


def _over_budget(need: int, opts: Options) -> str | None:
    budget = budget_bytes(opts)
    if need > budget:
        return f"skipped: needs {need / GIB:.2f} GiB, over the memory budget"
    return None


# ---------------------------------------------------------------------- GDN


@dataclass(frozen=True)
class _Gdn:
    dk: int
    dv: int
    hk: int
    hv: int
    width: int

    @property
    def conv_dim(self) -> int:  # [q | k | v]
        return 2 * self.hk * self.dk + self.hv * self.dv

    @property
    def qkvz_dim(self) -> int:  # in_proj_qkvz output, [q | k | v | z]
        return self.conv_dim + self.hv * self.dv

    @property
    def state_bytes(self) -> int:  # one fp32 recurrent state
        return self.hv * self.dv * self.dk * 4


def _gdn_geometry(layer: Layer) -> tuple[_Gdn | None, str | None]:
    g = layer.geometry
    try:
        hd = int(g["head_dim"])
        geo = _Gdn(
            int(g.get("head_k_dim") or hd),
            int(g.get("head_v_dim") or hd),
            int(g["num_k_heads"]),
            int(g["num_v_heads"]),
            int(g["conv_width"]),
        )
    except (KeyError, TypeError, ValueError):
        return None, "geometry lacks head_dim / num_k_heads / num_v_heads / conv_width"
    if min(geo.dk, geo.dv, geo.hk, geo.hv, geo.width) <= 0 or geo.width < 2:
        return None, f"geometry out of range: {geo}"
    return geo, None


def _gdn_cases(layers: list[Layer], opts: Options) -> Iterator[Timing]:
    groups: dict[_Gdn, list[Layer]] = {}
    for layer in layers:
        geo, why = _gdn_geometry(layer)
        if geo is None:
            yield Timing(layer.key, GDN, 0, note=why)
            continue
        groups.setdefault(geo, []).append(layer)
    plan = {
        "prefill": (_chunk, _conv, _post_conv, _gated_rmsnorm),
        "decode": (_decode, _gated_rmsnorm),
        "verify": (_recoverssm_verify,),
    }
    for geo, members in groups.items():
        for rows in opts.rows:
            for sub in plan[_kind(rows)]:
                name = sub.__name__.lstrip("_")
                try:
                    t = sub(geo, rows, opts)
                except Exception as e:  # noqa: BLE001 - a case never stops the run
                    t = Timing("", GDN, rows, note=f"case failed: {_err(e)}")
                t.extra.setdefault("sub_op", name)
                free()
                for layer in members:
                    yield replace(t, layer_key=layer.key, extra=dict(t.extra))


def _gdn_timing(geo: _Gdn, rows: int, sub_op: str, seqs: int) -> Timing:
    return Timing(
        "", GDN, rows,
        extra={"sub_op": sub_op, "seqs": seqs, "queries_per_seq": rows // seqs,
               "head_k_dim": geo.dk, "head_v_dim": geo.dv, "num_k_heads": geo.hk,
               "num_v_heads": geo.hv},
    )  # fmt: skip


def _bf16(*shape: int, gain: float = 1.0) -> torch.Tensor:
    return (torch.randn(*shape, device="cuda") * gain).bfloat16()


def _conv_states(lines: int, width: int, dim: int) -> torch.Tensor:
    """Conv-state cache in vLLM's SD layout: stored [lines, width - 1, dim],
    passed to the conv kernels transposed to [lines, dim, width - 1]."""
    z = torch.zeros(lines, width - 1, dim, dtype=torch.bfloat16, device="cuda")
    return z.transpose(1, 2)


def _chunk(geo: _Gdn, rows: int, opts: Options) -> Timing:
    """Chunked delta rule over one sequence of `rows` tokens, as
    _forward_core calls self.chunk_gated_delta_rule (qwen_gdn_linear_attn.py
    2369-2388): l2-normalized q, k from the post-conv, fp32 g and beta."""
    t = _gdn_timing(geo, rows, "chunk", 1)
    notes: list[str] = []
    chunks = -(-rows // 64) + 1
    need = (rows * (2 * geo.hk * geo.dk + 2 * geo.hv * geo.dv) * 2 * 2
            + chunks * geo.hv * 64 * 64 * 8 + 4 * geo.state_bytes + (64 << 20))  # fmt: skip
    if skip := _over_budget(need, opts):
        t.note = skip
        return t
    q = F.normalize(torch.randn(1, rows, geo.hk, geo.dk, device="cuda"), dim=-1).bfloat16()
    k = F.normalize(torch.randn(1, rows, geo.hk, geo.dk, device="cuda"), dim=-1).bfloat16()
    v = _bf16(1, rows, geo.hv, geo.dv)
    g = F.logsigmoid(torch.randn(1, rows, geo.hv, device="cuda") + 3)
    beta = torch.rand(1, rows, geo.hv, device="cuda")
    # gather_initial_states output: one fp32 state per sequence.
    state = torch.zeros(1, geo.hv, geo.dv, geo.dk, device="cuda")
    cu = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    t.extra["state_dtype"] = "fp32"

    strix_launch = None
    hit, reason = _registry(
        "gdn_chunk", head_k=geo.dk, head_v=geo.dv, chunk=64, dtype="bf16",
        l2norm_in_kernel=False, state_dtype="fp32",
    )  # fmt: skip
    # StrixChunkGatedDeltaRule.forward_strix's check (strix_vllm/gdn.py:310-320).
    plugin_ok = q.size(-1) == 128 and v.size(-1) == 128 and v.size(2) % q.size(2) == 0
    if hit and plugin_ok:
        import strix

        t.strix_kernel, t.backend = hit, HIP

        def strix_launch():
            strix.gdn_chunk_fwd(q[0], k[0], v[0], g[0], beta[0], state, cu)
    else:
        t.backend = VLLM
        notes.append("no strix kernel: " + (reason or "forward_strix refuses these tensors"))
    _timed(strix_launch, rows, opts, 1, t, notes, "strix")

    if opts.stock:
        try:
            stock_launch, t.stock_kernel = _stock_chunk(q, k, v, g, beta, state, cu)
        except Exception as e:  # noqa: BLE001
            stock_launch = None
            notes.append(f"stock unavailable: {_err(e)}")
        _timed(stock_launch, rows, opts, 1, t, notes, "stock")
    t.note = "; ".join(notes) or None
    return t


def _stock_chunk(q, k, v, g, beta, state, cu):
    """The forward ChunkGatedDeltaRule picks on gfx1151: forward_hip
    (vLLM's rdna35_gdn_chunked) where the build has it, else forward_native
    (FLA Triton); qwen_gdn_linear_attn.py 484-512, 550-579, 658-708."""
    try:
        import vllm._rocm_C  # noqa: F401  (registers torch.ops._rocm_C)
    except ImportError:
        pass
    from vllm.model_executor.layers.mamba.ops.hip_gdn_chunk import (
        chunk_gdn_hip_fwd,
        is_hip_gdn_available,
        is_hip_gdn_supported,
    )
    from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule

    if is_hip_gdn_available() and is_hip_gdn_supported(q, v, cu):

        def run():
            chunk_gdn_hip_fwd(
                q=q, k=k, v=v, g=g, beta=beta, scale=k.shape[-1] ** -0.5,
                initial_state=state, cu_seqlens=cu,
            )  # fmt: skip

        return run, "rdna35_gdn_chunked (vLLM HIP)"

    from vllm.third_party.flash_linear_attention.ops.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )
    from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

    # Built once, as GDN's metadata builder does per step (attn_metadata.
    # chunk_indices / chunk_offsets); left None, FLA rebuilds them per call
    # with a device sync.
    indices = prepare_chunk_indices(cu, FLA_CHUNK_SIZE)
    offsets = prepare_chunk_offsets(cu, FLA_CHUNK_SIZE)

    def run():
        chunk_gated_delta_rule(
            q=q, k=k, v=v, g=g, beta=beta, initial_state=state, output_final_state=True,
            cu_seqlens=cu, chunk_indices=indices, chunk_offsets=offsets,
            use_qk_l2norm_in_kernel=False,
        )  # fmt: skip

    return run, "chunk_gated_delta_rule (FLA Triton)"


def _conv(geo: _Gdn, rows: int, opts: Options) -> Timing:
    """Causal conv of one prefill sequence, as _forward_core calls
    causal_conv1d_fn (qwen_gdn_linear_attn.py 2134-2149) through the plugin's
    rebinding (strix_vllm/gdn.py `_wrap_conv`)."""
    from strix_vllm import gdn as plug
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn

    t = _gdn_timing(geo, rows, "conv", 1)
    notes: list[str] = []
    dim = geo.conv_dim
    need = rows * geo.qkvz_dim * 2 + 2 * rows * dim * 2 + (16 << 20)
    if skip := _over_budget(need, opts):
        t.note = skip
        return t
    nbytes = 2 * rows * dim * 2  # x read, out written
    t.floor_us, t.floor_kind = read_floor_us(nbytes), "read"
    t.extra["floor_bytes"] = nbytes
    # mixed_qkv is a column slice of in_proj_qkvz's output (row stride qkvz).
    proj = _bf16(rows, geo.qkvz_dim)
    x = proj[:, :dim]
    w = _bf16(dim, geo.width, gain=0.25)
    states = _conv_states(2, geo.width, dim)
    kwargs = dict(
        conv_states=states,
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32, device="cuda"),
        cache_indices=torch.tensor([1], dtype=torch.int32, device="cuda"),
        has_initial_state=torch.tensor([False], device="cuda"),
        activation="silu",
        metadata=_conv_metadata(rows, notes),
    )

    hit, reason = _registry(
        "gdn_conv", dtype="bf16", width=geo.width, activation="silu", pad_slot_id=-1,
        null_block_id=0,
    )  # fmt: skip
    fallback = _Fallback(causal_conv1d_fn)
    wrapped = plug._wrap_conv(fallback)

    def strix_launch():
        wrapped(x.t(), w, None, **kwargs)

    launch = _plugin_path(hit, reason, fallback, strix_launch, "causal_conv1d_fn", t, notes)
    _timed(launch, rows, opts, 1, t, notes, "strix")

    if opts.stock:
        t.stock_kernel = "causal_conv1d_fn (vLLM Triton)"

        def stock_launch():
            causal_conv1d_fn(x.t(), w, None, **kwargs)

        _timed(stock_launch, rows, opts, 1, t, notes, "stock")
    t.note = "; ".join(notes) or None
    return t


def _post_conv(geo: _Gdn, rows: int, opts: Options) -> Timing:
    """Split + l2norm + gating after the conv, as _forward_core calls
    fused_post_conv_prep (qwen_gdn_linear_attn.py 2197-2209) through the
    plugin's rebinding (strix_vllm/gdn.py `_wrap_post_conv`)."""
    from strix_vllm import gdn as plug
    from vllm.third_party.flash_linear_attention.ops import fused_post_conv_prep

    t = _gdn_timing(geo, rows, "post_conv", 1)
    notes: list[str] = []
    dim = geo.conv_dim
    need = 2 * rows * dim * 2 + rows * geo.hv * 12 + (16 << 20)
    if skip := _over_budget(need, opts):
        t.note = skip
        return t
    # conv read; q, k, v written; a, b read; g, beta written (fp32).
    nbytes = 2 * rows * dim * 2 + rows * geo.hv * (2 * 2 + 2 * 4)
    t.floor_us, t.floor_kind = read_floor_us(nbytes), "read"
    t.extra["floor_bytes"] = nbytes
    conv = _bf16(rows, dim)
    ab = _bf16(rows, 2 * geo.hv)
    kwargs = dict(
        conv_output=conv,
        a=ab[:, geo.hv :],
        b=ab[:, : geo.hv],
        A_log=torch.rand(geo.hv, device="cuda"),  # fp32, as the layer holds it
        dt_bias=_bf16(geo.hv),  # model dtype
        num_k_heads=geo.hk,
        head_k_dim=geo.dk,
        head_v_dim=geo.dv,
        apply_l2norm=True,
        output_g_exp=False,
        beta_scale=1.0,
    )

    hit, reason = _registry(
        "gdn_post_conv", head_k=geo.dk, head_v=geo.dv, dtype="bf16", l2norm=True,
        g_exp=False,
    )  # fmt: skip
    fallback = _Fallback(fused_post_conv_prep)
    wrapped = plug._wrap_post_conv(fallback)

    def strix_launch():
        wrapped(**kwargs)

    launch = _plugin_path(hit, reason, fallback, strix_launch, "fused_post_conv_prep", t, notes)
    _timed(launch, rows, opts, 1, t, notes, "strix")

    if opts.stock:
        t.stock_kernel = "fused_post_conv_prep (vLLM Triton)"

        def stock_launch():
            fused_post_conv_prep(**kwargs)

        _timed(stock_launch, rows, opts, 1, t, notes, "stock")
    t.note = "; ".join(notes) or None
    return t


def _gated_rmsnorm(geo: _Gdn, rows: int, opts: Options) -> Timing:
    """RMSNormGated(core_attn_out, z) of _output_projection
    (qwen_gdn_linear_attn.py 1410-1422): z a strided view of in_proj_qkvz's
    output. Strix: StrixRMSNormGated.forward_hip's op (strix_vllm/norm.py
    27-45); stock: RMSNormGated.forward_cuda's rmsnorm_fn (layernorm.py
    413-454). Output gate activation assumed silu (the Qwen default)."""
    t = _gdn_timing(geo, rows, "gated_rmsnorm", rows if _kind(rows) == "decode" else 1)
    notes: list[str] = []
    act = 3 * rows * geo.hv * geo.dv * 2  # x, z read, out written
    copies = copies_for(act)
    need = copies * (rows * geo.qkvz_dim * 2 + 2 * rows * geo.hv * geo.dv * 2) + (16 << 20)
    if skip := _over_budget(need, opts):
        t.note = skip
        return t
    t.floor_us, t.floor_kind = read_floor_us(act), "read"
    t.extra.update(floor_bytes=act, copies=copies)
    off = 2 * geo.hk * geo.dk + geo.hv * geo.dv
    pairs = []
    for _ in range(copies):
        buf = _bf16(rows, geo.qkvz_dim)
        z = buf[:, off:].reshape(rows, geo.hv, geo.dv)
        pairs.append((_bf16(rows, geo.hv, geo.dv), z))
    w = torch.ones(geo.dv, dtype=torch.bfloat16, device="cuda")

    hit, reason = _registry(
        "rms_norm_gated", hidden=geo.dv, dtype="bf16", weight_dtype="bf16", group_size=None,
        norm_before_gate=True, activation="silu",
    )  # fmt: skip
    strix_launch = None
    if hit:
        t.strix_kernel, t.backend = hit, HIP

        def strix_launch():
            for x, z in pairs:
                torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(x, z, w, NORM_EPS, 0)
    else:
        t.backend = VLLM
        notes.append("no strix kernel: " + reason)
    _timed(strix_launch, rows, opts, copies, t, notes, "strix")

    if opts.stock:
        from vllm.third_party.flash_linear_attention.ops.layernorm_guard import rmsnorm_fn

        t.stock_kernel = "rmsnorm_fn (vLLM FLA Triton)"

        def stock_launch():
            for x, z in pairs:
                rmsnorm_fn(
                    x, w, None, z=z, eps=NORM_EPS, group_size=None, norm_before_gate=True,
                    activation="silu",
                )  # fmt: skip

        _timed(stock_launch, rows, opts, copies, t, notes, "stock")
    t.note = "; ".join(notes) or None
    return t


def _decode(geo: _Gdn, rows: int, opts: Options) -> Timing:
    """One non-speculative decode step of `rows` sequences, the two calls of
    _forward_core_decode_non_spec on its packed path
    (qwen_gdn_linear_attn.py 2691-2748): causal_conv1d_update, then
    fused_recurrent_gated_delta_rule_packed_decode. No strix kernel."""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.third_party.flash_linear_attention.ops import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )

    seqs = rows
    t = _gdn_timing(geo, rows, "decode", seqs)
    t.backend = VLLM
    notes = [
        "no strix kernel for non-speculative GDN decode (VLLM_ENABLE_FLA_PACKED_RECURRENT_"
        "DECODE path; --use-replayssm runs fused_recurrent_gated_delta_rule_replayssm "
        "instead). Spec decode without ReplaySSM runs strix gdn_decode_mtp_bf16 "
        "(the plugin's fused_mtp_decode_impl) up to 8 tokens per request"
    ]
    dim = geo.conv_dim
    lines = seqs + 1
    states = seqs * geo.state_bytes
    copies = copies_for(states)
    conv_state = lines * dim * (geo.width - 1) * 2
    need = copies * (lines * geo.state_bytes + conv_state) + (16 << 20)
    if skip := _over_budget(need, opts):
        t.note = "; ".join([*notes, skip])
        return t
    # Recurrent state read and written; conv state read and written; qkv in.
    nbytes = 2 * states + 2 * seqs * dim * (geo.width - 1) * 2 + seqs * dim * 2
    t.floor_us, t.floor_kind = read_floor_us(nbytes), "read"
    t.extra.update(floor_bytes=nbytes, copies=copies, state_dtype="fp32")
    if not opts.stock:
        t.note = "; ".join(notes)
        return t
    mixed = _bf16(seqs, geo.qkvz_dim)
    x = mixed[:, :dim]
    ab = _bf16(seqs, 2 * geo.hv)
    a, b = ab[:, geo.hv :], ab[:, : geo.hv]
    w = _bf16(dim, geo.width, gain=0.25)
    a_log = torch.rand(geo.hv, device="cuda")
    dt_bias = _bf16(geo.hv)
    idx = torch.arange(1, seqs + 1, dtype=torch.int32, device="cuda")
    out = torch.empty(seqs, 1, geo.hv, geo.dv, dtype=torch.bfloat16, device="cuda")
    sets = [
        (
            _conv_states(lines, geo.width, dim),
            torch.randn(lines, geo.hv, geo.dv, geo.dk, device="cuda") * 0.1,
        )
        for _ in range(copies)
    ]
    t.stock_kernel = (
        "causal_conv1d_update + fused_recurrent_gated_delta_rule_packed_decode (vLLM Triton)"
    )

    def stock_launch():
        for conv_state_c, ssm in sets:
            y = causal_conv1d_update(
                x, conv_state_c, w, None, "silu", conv_state_indices=idx, validate_data=False
            )
            fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=y, a=a, b=b, A_log=a_log, dt_bias=dt_bias, scale=geo.dk**-0.5,
                initial_state=ssm, out=out, ssm_state_indices=idx,
                use_qk_l2norm_in_kernel=True,
            )  # fmt: skip

    _timed(stock_launch, rows, opts, copies, t, notes, "stock")
    t.note = "; ".join(notes)
    return t


def _recoverssm_verify(geo: _Gdn, rows: int, opts: Options) -> Timing:
    """ReplaySSM speculative verify of one request whose window is `rows`
    tokens (spec_query_len = rows), as _forward_core calls
    gdn_recoverssm_verify (qwen_gdn_linear_attn.py 2232-2251) through the
    plugin's wrapper (strix_vllm/gdn.py `_wrap_recoverssm_verify`); stock is
    the Triton verify the plugin carries (strix_vllm/gdn_recoverssm.py), which
    the fork's seam forwards to."""
    from strix_vllm import gdn as plug
    from strix_vllm.gdn_recoverssm import gdn_recoverssm_verify

    t = _gdn_timing(geo, rows, "recoverssm_verify", 1)
    notes: list[str] = []
    s = rows
    blocks = 2  # block 0 is the null block
    rec = blocks * (geo.hv * s * geo.dv + geo.hk * s * geo.dk + geo.hv * s) * 4
    copies = copies_for(geo.state_bytes)
    need = copies * (blocks * geo.state_bytes + rec) + (16 << 20)
    if skip := _over_budget(need, opts):
        t.note = skip
        return t
    # Checkpoint state read; correction, key and decay records written.
    nbytes = geo.state_bytes + rec // blocks
    t.floor_us, t.floor_kind = read_floor_us(nbytes), "read"
    t.extra.update(floor_bytes=nbytes, copies=copies, state_dtype="fp32", spec_query_len=s)
    q = _bf16(1, rows, geo.hk, geo.dk)
    k = _bf16(1, rows, geo.hk, geo.dk)
    v = _bf16(1, rows, geo.hv, geo.dv)
    ab = _bf16(rows, 2 * geo.hv)
    a, b = ab[:, geo.hv :], ab[:, : geo.hv]
    a_log = torch.rand(geo.hv, device="cuda")
    dt_bias = _bf16(geo.hv)
    cu = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    idx = torch.tensor([1], dtype=torch.int64, device="cuda")
    sets = [
        (
            torch.randn(blocks, geo.hv, geo.dv, geo.dk, device="cuda") * 0.1,
            torch.zeros(blocks, geo.hv, s, geo.dv, device="cuda"),
            torch.zeros(blocks, geo.hk, s, geo.dk, device="cuda"),
            torch.zeros(blocks, geo.hv, s, device="cuda"),
        )
        for _ in range(copies)
    ]

    def launch_with(fn):
        def run():
            for state, corr, keys, decays in sets:
                fn(q, k, v, a, b, a_log, dt_bias, state, corr, keys, decays, cu, idx, s)

        return run

    hit, reason = _registry(
        "gdn_recoverssm", head_k=geo.dk, head_v=geo.dv, dtype="bf16", spec_query_len=s
    )
    fallback = _Fallback(gdn_recoverssm_verify)
    strix_launch = launch_with(plug._wrap_recoverssm_verify(fallback))
    launch = _plugin_path(hit, reason, fallback, strix_launch, "gdn_recoverssm_verify", t, notes)
    _timed(launch, rows, opts, copies, t, notes, "strix")

    if opts.stock:
        t.stock_kernel = "gdn_recoverssm_verify (Triton, strix_vllm.gdn_recoverssm)"
        _timed(launch_with(gdn_recoverssm_verify), rows, opts, copies, t, notes, "stock")
    t.note = "; ".join(notes) or None
    return t


# --------------------------------------------------------------------- conv

CONV_NOTE = (
    "no strix path: the plugin rebinds causal_conv1d_fn only inside "
    "qwen_gdn_linear_attn, ShortConv calls vLLM's Triton conv"
)


def _conv_cases(layers: list[Layer], opts: Options) -> Iterator[Timing]:
    groups: dict[tuple, list[Layer]] = {}
    for layer in layers:
        g = layer.geometry
        try:
            key = (int(g["channels"]), int(g["width"]))
            if g.get("inkling_sconv"):
                key = (*key, layer.role)
        except (KeyError, TypeError, ValueError):
            yield Timing(layer.key, CONV, 0, note="geometry lacks channels / width")
            continue
        groups.setdefault(key, []).append(layer)
    for (channels, width, *_), members in groups.items():
        g = members[0].geometry
        for rows in opts.rows:
            try:
                if g.get("inkling_sconv"):
                    from . import inkling

                    t = inkling.short_conv(members[0], rows, opts)
                else:
                    t = _short_conv(channels, width, rows, opts)
            except Exception as e:  # noqa: BLE001 - a case never stops the run
                t = Timing("", CONV, rows, note=f"case failed: {_err(e)}")
            free()
            for layer in members:
                yield replace(t, layer_key=layer.key, extra=dict(t.extra))


def _short_conv(channels: int, width: int, rows: int, opts: Options) -> Timing:
    """ShortConv.forward_cuda's conv (vllm short_conv.py 292-345): prefill
    through causal_conv1d_fn, decode through causal_conv1d_update, both
    without activation and without bias (B * x and C * y are left out)."""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_fn,
        causal_conv1d_update,
    )

    kind = _kind(rows)
    seqs = rows if kind == "decode" else 1
    t = Timing(
        "", CONV, rows, backend=VLLM,
        extra={"sub_op": kind, "seqs": seqs, "queries_per_seq": rows // seqs,
               "channels": channels, "width": width},
    )  # fmt: skip
    notes = [CONV_NOTE]
    if kind == "verify":
        notes.append("verify batches not timed (the speculative conv-state layout is not built)")
        t.note = "; ".join(notes)
        return t
    lines = seqs + 1
    state = lines * channels * (width - 1) * 2
    act = 2 * rows * channels * 2  # x read, out written
    copies = copies_for(act + state) if kind == "decode" else 1
    need = copies * (state + act) + (16 << 20)
    if skip := _over_budget(need, opts):
        t.note = "; ".join([*notes, skip])
        return t
    nbytes = act + 2 * seqs * channels * (width - 1) * 2
    t.floor_us, t.floor_kind = read_floor_us(nbytes), "read"
    t.extra.update(floor_bytes=nbytes, copies=copies)
    if not opts.stock:
        t.note = "; ".join(notes)
        return t
    w = _bf16(channels, width, gain=0.25)
    if kind == "prefill":
        bx = _bf16(rows, channels)  # (B * x), contiguous
        states = _conv_states(lines, width, channels)
        cu = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
        idx = torch.tensor([1], dtype=torch.int32, device="cuda")
        init = torch.tensor([False], device="cuda")
        meta = _conv_metadata(rows, notes)
        t.stock_kernel = "causal_conv1d_fn (vLLM Triton)"

        def stock_launch():
            causal_conv1d_fn(
                bx.t(), w, None, activation=None, conv_states=states, has_initial_state=init,
                cache_indices=idx, metadata=meta, query_start_loc=cu,
            )  # fmt: skip
    else:
        sets = [
            (_bf16(seqs, channels), _conv_states(lines, width, channels)) for _ in range(copies)
        ]
        idx = torch.arange(1, seqs + 1, dtype=torch.int32, device="cuda")
        t.stock_kernel = "causal_conv1d_update (vLLM Triton)"

        def stock_launch():
            for bx, states in sets:
                causal_conv1d_update(bx, states, w, None, activation=None, conv_state_indices=idx)

    _timed(stock_launch, rows, opts, copies, t, notes, "stock")
    t.note = "; ".join(notes)
    return t
