# SPDX-License-Identifier: GPL-3.0-only
"""Attention cases for the architecture profiler (GPU).

One case is an attention layer type (head_dim, query and KV heads, window,
sinks) at one KV dtype, context depth and batch, on a synthetic paged cache:

    decode   1, 4 or 16 sequences, one query each
    verify   other row counts up to 16: one sequence, that many queries
    prefill  more than 16 rows: one sequence, a chunk of that many queries
             on top of `depth` tokens (skipped when rows > depth)

Columns:

    strix  the kernel strix_vllm.attn routes the batch to (`layer_kernels`,
           `route`, with the split count route returns): attn_decode,
           attn_prefill split-KV (verify) or attn_prefill. A batch the plugin
           leaves on Triton runs the vendored unified_attention as its
           TritonAttentionImpl fallback does; backend "triton" marks it.
    stock  vLLM's Triton unified_attention on the same cache and queries, as
           TritonAttentionImpl.forward launches it.
    floor  K and V bytes the batch must read (visible keys x KV heads x
           head_dim x 2, int8 with its fp32 scales), once per sequence;
           decode and verify only (a prefill chunk is compute-bound).

The cache is one pool in vLLM's served layout (logical [block, head, slot,
K|V] over physical [block, slot, head, K|V]); the int8_per_token_head views
come from vLLM's own TritonAttentionImpl._pth_key_value_caches, the views the
plugin hands to the op. The test builders in tests/test_attn_prefill.py are
not used: `build` lays heads before slots (not the served layout) and
`served` generates the cache on the CPU with fp32 reference copies, three
times the cache in memory at 128k. Blocks are placed at random, block 0 is
the null block, and a sliding layer's table points its older entries at it.
A cache below twice the 32 MB Infinity Cache is copied over disjoint blocks
and each timed call walks every copy (one launch per copy), so the keys come
from DRAM. A decode batch whose distinct pages do not fit the memory budget
shares one sequence's pages between its sequences (noted: the reads can hit
the cache, the time is a lower bound).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch

from .schema import ATTN, DECODE_MAX_ROWS, DECODE_SEQS, HIP, TRITON, Layer, Options, Timing
from .timing import copies_for, free, read_floor_us, time_us

FAMILIES = (ATTN,)

# vLLM's default KV page (tokens). Hybrid models serve larger pages (vLLM
# grows the attention page to the GDN state page: 784 and 1056 on the Qwen
# hybrids); the layer geometry does not say, so every case uses this one.
PAGE = 64
# max_seq_len that decode and verify CUDA graphs are captured with
# (max_model_len of most recipes): route() picks their split counts from it.
CAPTURE_LEN = 131072
# vLLM's split-KV segment count off CUDA SM120 (NUM_PAR_SOFTMAX_SEGMENTS).
SEGMENTS = 16
# Share of the memory left under Options.mem_fraction a case may take.
MEM_SHARE = 0.6
# Options.kv_dtypes -> the plugin's KV names.
KV_NAMES = {"bf16": "bf16", "int8_per_token_head": "int8", "int8": "int8"}
GIB = 1 << 30


def budget_bytes(opts: Options) -> int:
    """Bytes a case may allocate: MEM_SHARE of what the device has free and
    of what is left under the process cap (Options.mem_fraction)."""
    free_b, total = torch.cuda.mem_get_info()
    capped = opts.mem_fraction * total - torch.cuda.memory_reserved()
    return int(MEM_SHARE * max(0, min(free_b, capped)))


@dataclass(frozen=True)
class _Geo:
    hd: int
    hq: int
    hkv: int
    window_left: int  # vLLM's (window - 1, 0); -1 = full attention
    sinks: bool
    causal: bool = True  # False: a draft block (DFlash / DSpark)

    @property
    def gqa(self) -> int:
        return self.hq // self.hkv


def _geometry(layer: Layer) -> tuple[_Geo | None, str | None]:
    g = layer.geometry
    try:
        hd, hq, hkv = int(g["head_dim"]), int(g["num_heads"]), int(g["num_kv_heads"])
    except (KeyError, TypeError, ValueError):
        return None, "geometry lacks head_dim / num_heads / num_kv_heads"
    if hd <= 0 or hkv <= 0 or hq % hkv:
        return None, f"{hq} query heads over {hkv} KV heads, head_dim {hd}"
    window = g.get("window")
    # TritonAttentionImpl: sliding_window = (window - 1, 0) on decoder layers.
    wl = int(window) - 1 if window else -1
    return _Geo(hd, hq, hkv, wl, bool(g.get("sinks")), bool(g.get("causal", True))), None


def _batches(rows: tuple[int, ...]) -> list[tuple[str, int, int]]:
    """(kind, sequences, queries per sequence) per row count."""
    out = []
    for r in rows:
        if r in DECODE_SEQS:
            out.append(("decode", r, 1))
        elif r <= DECODE_MAX_ROWS:
            out.append(("verify", 1, r))
        else:
            out.append(("prefill", 1, r))
    return out


def _slot_bytes(hkv: int, hd: int, kv: str) -> int:
    """Cache bytes of one token of one layer (int8 carries two fp32 scales)."""
    return 2 * hkv * (hd + 4 if kv == "int8" else 2 * hd)


def _pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _live_blocks(seq_len: int, keys: int) -> range:
    """Table entries a layer reads; a sliding layer's older ones are freed."""
    return range((seq_len - keys) // PAGE, -(-seq_len // PAGE))


def _flops(hq: int, hd: int, ctx: int, queries: int, wl: int) -> int:
    """QK and PV multiply-adds x 2 over the keys each query sees."""
    seen = 0
    for i in range(queries):
        n = ctx + i + 1
        seen += min(n, wl + 1) if wl >= 0 else n
    return 4 * hq * hd * seen


class _Env:
    """The plugin and vLLM pieces a case calls, imported once."""

    def __init__(self) -> None:
        import strix
        from strix_vllm import attn as plug
        from strix_vllm import disabled
        from strix_vllm import triton_unified_attention as vendored
        from vllm.v1.attention.backends.triton_attn import (
            MIN_LAUNCH_GRID_SIZE_2D,
            TritonAttentionImpl,
        )
        from vllm.v1.attention.ops import triton_unified_attention as stock
        from vllm.v1.kv_cache_interface import KVQuantMode

        self.strix = strix
        self.plug = plug
        self.disabled = disabled
        self.vendored_ua = vendored.unified_attention
        self.stock_ua = stock.unified_attention
        self.max_3d_query = stock.MAX_3D_QUERY_LEN
        self.min_grid_2d = MIN_LAUNCH_GRID_SIZE_2D
        self.impl_cls = TritonAttentionImpl
        self.kvq = KVQuantMode


def cases(layers: list[Layer], opts: Options) -> Iterator[Timing]:
    groups: dict[_Geo, list[Layer]] = {}
    for layer in layers:
        if layer.family != ATTN:
            continue
        geo, why = _geometry(layer)
        if geo is None:
            yield Timing(layer.key, ATTN, 0, note=why)
            continue
        groups.setdefault(geo, []).append(layer)
    if not groups:
        return
    try:
        env = _Env()
    except Exception as e:  # noqa: BLE001 - no attention timing without these
        note = f"cannot import strix / strix_vllm / vLLM attention: {type(e).__name__}: {e}"
        for members in groups.values():
            for layer in members:
                yield Timing(layer.key, ATTN, 0, note=note)
        return
    for geo, members in groups.items():
        for kv_name in opts.kv_dtypes:
            for depth in opts.depths:
                for kind, seqs, qps in _batches(opts.rows):
                    if kind == "prefill" and qps > depth:
                        continue
                    try:
                        t = _case(env, geo, kv_name, depth, kind, seqs, qps, opts)
                    except Exception as e:  # noqa: BLE001 - a case never stops the run
                        t = Timing(
                            "", ATTN, seqs * qps, depth=depth, kv_dtype=kv_name,
                            note=f"case failed: {type(e).__name__}: {e}"[:300],
                            extra={"batch": kind, "seqs": seqs, "queries_per_seq": qps},
                        )  # fmt: skip
                    free()
                    for layer in members:
                        yield replace(t, layer_key=layer.key, extra=dict(t.extra))


def _route(env: _Env, geo: _Geo, kv: str, seqs: int, qps: int, seq_len: int, kind: str):
    """(kernel, splits, layer kernels, max_seq_len given to route) as
    StrixTritonAttentionImpl.forward picks them (strix_vllm/attn.py)."""
    plug = env.plug
    kernels = plug.layer_kernels(geo.hd, geo.gqa, sinks=geo.sinks, window=geo.window_left >= 0)
    # Graph-captured batches (decode, verify) are routed at capture time with
    # max_seq_len = max_model_len; prefill runs eagerly with the real length.
    max_seq_len = seq_len if kind == "prefill" else max(CAPTURE_LEN, seq_len)
    # _strix_ok (attn.py:256-269), the part a synthetic decoder layer can fail.
    strix_ok = kernels.prefill or bool(kernels.decode)
    if env.disabled("attn_prefill") or not strix_ok:
        return "triton", 0, kernels, max_seq_len
    kernel, splits = plug.route(
        kernels, qps, seqs, kv, max_seq_len, geo.window_left, geo.hkv, causal=geo.causal
    )
    return kernel, splits, kernels, max_seq_len


def _why_triton(env: _Env, geo: _Geo, kernels, kv: str, qps: int) -> str:
    if env.disabled("attn_prefill"):
        return "STRIX_DISABLE=attn_prefill"
    shape = f"head {geo.hd} GQA {geo.gqa}" + (", sinks" if geo.sinks else "")
    shape += ", window" if geo.window_left >= 0 else ""
    if not (kernels.prefill or kernels.decode):
        return f"no strix attention kernel for {shape}"
    if qps == 1:
        return f"no attn_decode row for {shape} on {kv} KV"
    if qps <= env.plug.VERIFY_MAX_QUERY:
        return f"no split-KV attn_prefill row for {shape} on {kv} KV"
    if qps < env.plug.PREFILL_MIN_QUERY:
        return (
            f"{qps} queries: between verify (<= {env.plug.VERIFY_MAX_QUERY}) and "
            f"prefill (>= {env.plug.PREFILL_MIN_QUERY})"
        )
    return f"no attn_prefill row for {shape}"


def _plan(geo: _Geo, kv: str, seqs: int, qps: int, live: range, kv_bytes: int, budget: int):
    """(copies, shared, bytes) of the first layout that fits, or None and the
    bytes the smallest one needs."""
    block = PAGE * _slot_bytes(geo.hkv, geo.hd, kv)
    rows = seqs * qps
    scratch = 3 * seqs * min(qps, 8) * geo.hq * SEGMENTS * (_pow2(geo.hd) + 2) * 4
    fixed = 3 * rows * geo.hq * geo.hd * 2 + scratch + (16 << 20)
    options = [(copies_for(kv_bytes), False), (1, False)]
    if seqs > 1:
        options.append((1, True))
    need = 0
    for copies, shared in options:
        need = (1 + copies * (1 if shared else seqs) * len(live)) * block + fixed
        if need <= budget:
            return copies, shared, need
    return None, False, need


def _pool(geo: _Geo, kv: str, blocks: int) -> torch.Tensor:
    """Random cache in vLLM's logical [B, H, N, C] over physical [B, N, H, C]."""
    int8 = kv == "int8"
    content = 2 * (geo.hd + 4) if int8 else 2 * geo.hd  # elements per (slot, head)
    stride = PAGE * geo.hkv * content
    raw = torch.empty(blocks * stride, dtype=torch.int8 if int8 else torch.bfloat16, device="cuda")
    if int8:
        raw.random_(-127, 128)
    else:
        raw.normal_()
    return raw.as_strided((blocks, geo.hkv, PAGE, content), (stride, content, geo.hkv * content, 1))


def _carve(env: _Env, pool: torch.Tensor, kv: str, hd: int):
    """K, V and scale views, as the plugin's forward makes them."""
    if kv == "bf16":
        # strix_vllm/attn.py:343, the parent's unquantized views.
        k, v = pool.transpose(1, 2).split(hd, dim=-1)
        return k, v, None, None
    # strix_vllm/attn.py:271-289 -> TritonAttentionImpl._pth_key_value_caches.
    impl = SimpleNamespace(
        _k_scale_cache=None,
        _v_scale_cache=None,
        _set_kv_ptr_range=False,
        _kv_quant_mode=env.kvq.INT8_PER_TOKEN_HEAD,
    )
    impl._ensure_scale_caches = functools.partial(env.impl_cls._ensure_scale_caches, impl)
    k, v = env.impl_cls._pth_key_value_caches(impl, pool)
    ks, vs = impl._k_scale_cache, impl._v_scale_cache
    # The pool's scale bytes are random; random int8 bytes times 1/73 have
    # about unit variance.
    ks.fill_(1 / 73)
    vs.fill_(1 / 73)
    return k, v, ks, vs


def _tables(seqs: int, live: range, copies: int, shared: bool, blocks: int, seed: int):
    """[copies, seqs, entries] block tables over disjoint random blocks."""
    rows = 1 if shared else seqs
    need = copies * rows * len(live)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    perm = (torch.randperm(blocks - 1, generator=gen, device="cuda")[:need] + 1).int()
    tables = torch.zeros(copies, seqs, live.stop, dtype=torch.int32, device="cuda")
    tables[:, :, live.start :] = perm.view(copies, rows, len(live)).expand(copies, seqs, len(live))
    return tables


def _triton_run(env, fn, b, threshold: int):
    """A unified_attention launch per table, with the arguments
    TritonAttentionImpl.forward passes (triton_attn.py:714-751)."""
    seqs = b.lens.numel()
    rows = max(1, seqs * min(b.qps, env.max_3d_query))
    shape = (rows, b.geo.hq, SEGMENTS)
    segm_out = torch.empty((*shape, _pow2(b.geo.hd)), dtype=torch.float32, device="cuda")
    segm_max = torch.empty(shape, dtype=torch.float32, device="cuda")
    segm_sum = torch.empty(shape, dtype=torch.float32, device="cuda")
    if b.ks is None:
        mode = env.kvq.NONE
        # layer._k_scale.expand((num_seqs, num_kv_heads)), 1.0 on bf16 KV.
        descale = torch.ones((), dtype=torch.float32, device="cuda").expand(seqs, b.geo.hkv)
    else:
        mode, descale = env.kvq.INT8_PER_TOKEN_HEAD, None
    wl = b.geo.window_left
    out = torch.empty_like(b.q)

    def run():
        for table in b.tables:
            fn(
                q=b.q, k=b.k, v=b.v, out=out, cu_seqlens_q=b.cu, max_seqlen_q=b.qps,
                seqused_k=b.lens, max_seqlen_k=b.seq_len, softmax_scale=b.scale,
                causal=b.geo.causal, window_size=(wl, 0) if wl >= 0 else (-1, -1),
                block_table=table, softcap=0, q_descale=None, k_descale=descale,
                v_descale=descale, seq_threshold_3D=threshold,
                num_par_softmax_segments=SEGMENTS, softmax_segm_output=segm_out,
                softmax_segm_max=segm_max, softmax_segm_expsum=segm_sum, sinks=b.sinks,
                kv_quant_mode=mode, k_scale_cache=b.ks, v_scale_cache=b.vs,
            )  # fmt: skip

    return run


def _strix_run(env, kernel: str, splits: int, b, extra: dict):
    """The op call of StrixTritonAttentionImpl.forward (strix_vllm/attn.py),
    with the verify_args it adds."""
    strix = env.strix
    out = torch.empty_like(b.q)
    wl = b.geo.window_left
    if kernel == "decode":

        def run():
            for table in b.tables:
                strix.attn_decode(
                    out, b.q, b.k, b.v, b.lens, table, b.scale, splits, wl, b.ks, b.vs,
                    b.sinks,
                )  # fmt: skip
    else:
        # A draft block sees the keys after the query too (attn.py:379).
        if not b.geo.causal:
            wl = env.plug.non_causal_window(wl)

        def run():
            for table in b.tables:
                strix.attn_prefill(
                    out, b.q, b.k, b.v, b.cu, b.lens, table, b.scale, splits, wl, b.ks,
                    b.vs, b.sinks, **extra,
                )  # fmt: skip

    return run


def _case(env: _Env, geo: _Geo, kv_name: str, depth: int, kind: str, seqs: int, qps: int,
          opts: Options) -> Timing:  # fmt: skip
    rows = seqs * qps
    t = Timing(
        "", ATTN, rows, depth=depth, kv_dtype=kv_name,
        extra={"batch": kind, "seqs": seqs, "queries_per_seq": qps, "page": PAGE,
               "window_left": geo.window_left, "head_dim": geo.hd, "gqa": geo.gqa},
    )  # fmt: skip
    kv = KV_NAMES.get(kv_name)
    if kv is None:
        t.note = f"kv dtype {kv_name!r} is not one this bench builds (bf16, int8_per_token_head)"
        return t
    seq_len = depth + qps
    keys = env.plug.visible_keys(seq_len, geo.window_left, qps)
    kv_bytes = seqs * keys * _slot_bytes(geo.hkv, geo.hd, kv)
    t.extra.update(visible_keys=keys, kv_bytes=kv_bytes)
    if kind != "prefill":
        t.floor_us, t.floor_kind = read_floor_us(kv_bytes), "read"
    else:
        # A chunk's queries share the keys: compute-bound, no read floor.
        t.extra["flops"] = seqs * _flops(geo.hq, geo.hd, depth, qps, geo.window_left)

    kernel, splits, kernels, max_seq_len = _route(env, geo, kv, seqs, qps, seq_len, kind)
    t.extra.update(route=kernel, splits=splits, route_max_seq_len=max_seq_len)
    verify_extra = {}
    if kernel == "verify" and hasattr(env.plug, "verify_args"):
        verify_extra = env.plug.verify_args(
            kernels, kernel, kv, qps, seqs, geo.hkv, geo.window_left, geo.causal
        )
        t.extra.update(verify_extra)
    notes = []
    if keys < seq_len:
        # A sliding window caps the keys: the floor (and the work of a kernel
        # that skips masked keys) is the same at every depth past it.
        notes.append(f"window {geo.window_left}: {keys:,} of {seq_len:,} keys visible")
        t.extra["visible_keys"] = keys
    if kernel == "triton":
        t.backend = TRITON
        vendored = not env.disabled("attn_decode")
        t.strix_kernel = f"unified_attention ({'vendored' if vendored else 'vLLM'})"
        notes.append("no HIP kernel: " + _why_triton(env, geo, kernels, kv, qps))
    else:
        t.backend = HIP
        t.strix_kernel = "attn_decode_bf16" if kernel == "decode" else "attn_prefill_bf16"

    live = _live_blocks(seq_len, keys)
    copies, shared, need = _plan(geo, kv, seqs, qps, live, kv_bytes, budget_bytes(opts))
    if copies is None:
        notes.append(f"skipped: needs {need / GIB:.1f} GiB, over the memory budget")
        t.note = "; ".join(notes)
        return t
    t.extra.update(copies=copies, shared_pages=shared, case_bytes=need)
    if shared:
        notes.append(
            f"the {seqs} sequences share one sequence's pages (distinct pages do not "
            "fit the memory budget): reads can hit the cache, times are a lower bound"
        )

    blocks = 1 + copies * (1 if shared else seqs) * len(live)
    pool = _pool(geo, kv, blocks)
    k, v, ks, vs = _carve(env, pool, kv, geo.hd)
    gen = torch.Generator(device="cuda").manual_seed(opts.seed)
    b = SimpleNamespace(
        geo=geo, k=k, v=v, ks=ks, vs=vs, qps=qps, seq_len=seq_len, scale=geo.hd**-0.5,
        tables=_tables(seqs, live, copies, shared, blocks, opts.seed),
        q=torch.randn(rows, geo.hq, geo.hd, generator=gen, device="cuda").bfloat16(),
        cu=torch.arange(seqs + 1, dtype=torch.int32, device="cuda") * qps,
        lens=torch.full((seqs,), seq_len, dtype=torch.int32, device="cuda"),
        sinks=None,
    )  # fmt: skip
    if geo.sinks:
        # About as much softmax weight as all the visible keys together.
        b.sinks = math.log(keys) + torch.randn(geo.hq, generator=gen, device="cuda")

    stock_thr = env.min_grid_2d // geo.hkv
    if kernel == "triton":
        vendored = not env.disabled("attn_decode")
        fn = env.vendored_ua if vendored else env.stock_ua
        # StrixTritonAttentionMetadataBuilder keeps every schedulable batch
        # on split-KV (seq_threshold_3D = max_num_seqs) unless attn_decode or
        # attn_prefill is disabled (then vLLM's builder runs).
        thr = max(seqs, stock_thr) if vendored and not env.disabled("attn_prefill") else stock_thr
        t.extra["seq_threshold_3D_strix"] = thr
        strix_run = _triton_run(env, fn, b, thr)
    else:
        strix_run = _strix_run(env, kernel, splits, b, verify_extra)
    try:
        t.strix_us, t.extra["timer_strix"] = time_us(strix_run, rows, opts.reps, per=copies)
    except Exception as e:  # noqa: BLE001 - keep the stock number
        notes.append(f"strix failed: {type(e).__name__}: {e}"[:200])
        torch.cuda.synchronize()

    if opts.stock:
        # vLLM's TritonAttentionMetadataBuilder: seq_threshold_3D = the
        # capture size nearest 128 / KV heads, which is 128 / KV heads for
        # 1, 2, 4, 8 and 16 KV heads.
        t.stock_kernel = "unified_attention (vLLM Triton)"
        t.extra["seq_threshold_3D_stock"] = stock_thr
        try:
            run = _triton_run(env, env.stock_ua, b, stock_thr)
            t.stock_us, t.extra["timer_stock"] = time_us(run, rows, opts.reps, per=copies)
        except Exception as e:  # noqa: BLE001 - keep the strix number
            notes.append(f"stock failed: {type(e).__name__}: {e}"[:200])
            torch.cuda.synchronize()
    t.note = "; ".join(notes) or None
    return t
