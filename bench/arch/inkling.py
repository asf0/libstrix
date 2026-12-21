# SPDX-License-Identifier: GPL-3.0-only
"""Inkling 2 cases for the architecture profiler (GPU): the relative
attention, the K / V convs, the loop controllers and the attn / mlp short
convs, as the ROCm Inkling2 port runs them with the libstrix plugin. See the
mixers.py docstring for what each column holds.

Shapes come from the layer geometry (heads, head_dim, window, rel_extent,
d_rel, channels, rank). The plugin's own functions are called where they are
module-level (`inkling2._rel_attention`, `_verify_plan`, `_kv_conv_taps`,
`inkling2_loop.blend`); the decode dispatch, a closure, is mirrored from
`inkling2._register_decode`. Caches are in the served layouts: bf16 K / V
packed per head ([block, head, slot, K|V] viewed as [block, slot, head, D]),
int8_per_token_head as int8 rows with the fp32 scale inline after each head's
128 values (tests/test_inkling_rel_attn.py padded_quantize). A window layer's
table points the logical blocks it never reads at one physical block.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from types import SimpleNamespace

import torch

from .attn import PAGE, _batches, budget_bytes
from .schema import CONV, HIP, INKLING, TRITON, VLLM, Layer, Options, Timing
from .timing import copies_for, free, read_floor_us, time_us

GIB = 1 << 30
INT8_KV = "int8_per_token_head"
# The sheared relative table is 256 wider than the extent (attention.py).
_TABLE_PAD = 256
# K/V conv-state block (Inkling2ConvState.block_size = sconv_kernel_size).
_CONV_BLOCK = 4
# Prefill batches from this size take inkling2_kv_conv on a bf16 cache.
_KV_CONV_MIN_ROWS = 2048
_CLIP, _EPS = 22.6, 1e-6


def _err(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"[:240]


def _skip(need: int, opts: Options) -> str | None:
    if need > budget_bytes(opts):
        return f"skipped: needs {need / GIB:.2f} GiB, over the memory budget"
    return None


def _timed(launch, rows: int, opts: Options, per: int, t: Timing, notes: list, column: str) -> None:
    try:
        us, timer = time_us(launch, rows, opts.reps, per=per)
        setattr(t, f"{column}_us", us)
        t.extra[f"timer_{column}"] = timer
    except Exception as e:  # noqa: BLE001 - one path failing keeps the other
        notes.append(f"{column} failed: {_err(e)}")
        torch.cuda.synchronize()


def _bf16(*shape: int, gain: float = 1.0) -> torch.Tensor:
    """Normal bf16 filled in place (no fp32 staging: caches reach GiBs)."""
    return torch.empty(shape, dtype=torch.bfloat16, device="cuda").normal_(0.0, gain)


def cases(layers: list[Layer], opts: Options) -> Iterator[Timing]:
    if not layers:
        return
    setup = None
    try:
        import strix  # noqa: F401
        from strix_vllm.models.inkling2 import model as inkling2  # noqa: F401
    except Exception as e:  # noqa: BLE001
        setup = f"cannot import strix / strix_vllm.models.inkling2.model: {_err(e)}"
    for layer in layers:
        if not layer.in_budget:
            yield Timing(layer.key, INKLING, 0, note="not in the step budget (block mixing weights, no GEMM): not timed")
            continue
        if setup:
            yield Timing(layer.key, INKLING, 0, note=setup)
            continue
        role = layer.role
        if role.endswith("rel_attn"):
            gen = _rel_attn_cases(layer, opts)
        elif role in ("kv_conv", "kv_conv_dynamic"):
            gen = _kv_conv_cases(layer, opts)
        elif role == "loop_controllers":
            gen = _controller_cases(layer, opts)
        else:
            yield Timing(layer.key, INKLING, 0, note=f"no Inkling case for role {role}")
            continue
        yield from gen


# ------------------------------------------------------------ relative attention


def _attn_geo(layer: Layer) -> dict:
    g = layer.geometry
    hq, hkv, hd = int(g["num_heads"]), int(g["num_kv_heads"]), int(g["head_dim"])
    window = g.get("window")
    extent = int(window if window else (g.get("rel_extent") or 1024))
    return {"hq": hq, "hkv": hkv, "hd": hd, "window": int(window) if window else None,
            "extent": extent, "d_rel": int(g.get("d_rel") or 16)}


def _paged(geo: dict, seqs: int, seq_len: int, int8: bool, copies: int, rows_per_seq: int):
    """The K / V caches (and int8 scale views) and block tables of `copies`
    disjoint copies of `seqs` sequences of `seq_len` tokens. Window layers
    get physical blocks for their last window + chunk keys only."""
    hkv, hd = geo["hkv"], geo["hd"]
    logical = -(-seq_len // PAGE)
    visible = seq_len if geo["window"] is None else min(seq_len, geo["window"] + rows_per_seq + PAGE)
    phys = min(logical, -(-visible // PAGE) + 1)
    nseq = seqs * copies
    blocks = 1 + nseq * phys  # block 0: the null block
    if int8:
        packed = torch.randint(-127, 128, (blocks, hkv, PAGE, 2 * (hd + 4)), dtype=torch.int8, device="cuda")
        base = packed.view(torch.float32)
        st = (base.stride(0), base.stride(2), base.stride(1))
        ks = base.as_strided((blocks, PAGE, hkv), st, hd // 4)
        vs = base.as_strided((blocks, PAGE, hkv), st, (2 * hd + 4) // 4)
        ks.fill_(0.01)
        vs.fill_(0.01)
        t = packed.transpose(1, 2)
        key, value = t[..., :hd], t[..., hd + 4 : 2 * hd + 4]
    else:
        packed = _bf16(blocks, hkv, PAGE, 2 * hd)
        key, value = packed.transpose(1, 2).split(hd, -1)
        ks = vs = None
    table = torch.zeros(nseq, logical, dtype=torch.int32, device="cuda")
    first = logical - phys
    for i in range(nseq):
        table[i, first:] = torch.arange(1 + i * phys, 1 + (i + 1) * phys, dtype=torch.int32)
    return (key, value, ks, vs, table), visible


def _rel_attn_cases(layer: Layer, opts: Options) -> Iterator[Timing]:
    try:
        geo = _attn_geo(layer)
    except (KeyError, TypeError, ValueError) as e:
        yield Timing(layer.key, INKLING, 0, note=f"geometry lacks heads / head_dim: {e}")
        return
    for kv in opts.kv_dtypes:
        for depth in opts.depths:
            for kind, seqs, qps in _batches(opts.rows):
                if kind == "prefill" and qps > depth:
                    continue
                try:
                    t = _rel_attn(geo, kv, depth, kind, seqs, qps, opts)
                except Exception as e:  # noqa: BLE001 - a case never stops the run
                    t = Timing("", INKLING, seqs * qps, depth=depth, kv_dtype=kv, note=f"case failed: {_err(e)}")
                t.extra.setdefault("sub_op", "rel_attn")
                free()
                yield replace(t, layer_key=layer.key, extra=dict(t.extra))


def _rel_attn(geo: dict, kv: str, depth: int, kind: str, seqs: int, qps: int, opts: Options) -> Timing:
    from strix_vllm import disabled
    from strix_vllm.models.inkling2 import model as p

    hq, hkv, hd, window, extent = geo["hq"], geo["hkv"], geo["hd"], geo["window"], geo["extent"]
    local = window is not None
    rows = seqs * qps
    int8 = kv == INT8_KV
    t = Timing("", INKLING, rows, depth=depth, kv_dtype=kv,
               extra={"batch": kind, "seqs": seqs, "queries_per_seq": qps, "window": window, "page": PAGE})
    notes = [f"KV page {PAGE} (the served page may differ)"]
    slot = hkv * (2 * (hd + 4) if int8 else 4 * hd)
    seq_bytes = min(depth, (window or depth) + qps + 2 * PAGE) * slot
    decodeish = kind != "prefill"
    copies = copies_for(seqs * seq_bytes) if decodeish else 1
    e_pad = extent + _TABLE_PAD
    rel_bytes = (rows + 128) * hq * e_pad * 2
    need = copies * (seqs * seq_bytes + rel_bytes) + rows * hq * hd * 2 * 6 + (64 << 20)
    if skip := _skip(need, opts):
        t.note = "; ".join([*notes, skip])
        return t
    caches, visible = _paged(geo, seqs, depth, int8, copies, qps)
    key, value, ks, vs, table = caches
    q = _bf16(rows, hq, hd)
    proj = _bf16(rows, hq * hd + hq + 8)  # gate and sink as row views of one projection
    gate, sinks = proj[:, : hq * hd], (3 * proj[:, hq * hd : hq * hd + hq] + 8)
    cu = torch.tensor([i * qps for i in range(seqs + 1)], dtype=torch.int32, device="cuda")
    lens = torch.full((seqs,), depth, dtype=torch.int32, device="cuda")
    scale = hd ** -0.5
    window_left = window - 1 if local else -1
    out = torch.empty(rows, hq * hd, dtype=torch.bfloat16, device="cuda")
    tables = [table[c * seqs : (c + 1) * seqs] for c in range(copies)]
    t.extra.update(copies=copies)

    if decodeish:
        # floor: each sequence's visible keys once, and its queries' table rows
        nbytes = seqs * min(depth, visible) * slot + rows * hq * e_pad * 2
        t.floor_us, t.floor_kind = read_floor_us(nbytes), "read"
        t.extra["floor_bytes"] = nbytes
        rel = _bf16(rows + 128, hq, e_pad)
        from vllm.models.inkling2.amd.ops.attention import plan_decode_attention, rel_decode_attention

        def port(tb):
            splits = plan_decode_attention(local, seqs, qps, hq, hkv, extent)
            if splits == 0:
                from vllm.models.inkling2.amd.ops.attention import gated_rel_attention

                return gated_rel_attention(
                    q, key, value, rel, gate, sinks, out, block_table=tb, cache_seqlens=lens,
                    cu_seqlens_q=cu, max_seqlen_q=qps, num_actual_tokens=rows,
                    softmax_scale=scale, window=window_left)
            return rel_decode_attention(
                q, key, value, rel, gate, sinks, out, block_table=tb, cache_seqlens=lens,
                cu_seqlens_q=cu, max_query_len=qps, num_actual_tokens=rows, softmax_scale=scale,
                is_local=local, num_splits=splits)

        # inkling2._register_decode: the plugin hands deep bf16 batches of
        # more than 5 queries to the port (full layers)
        to_port = disabled("inkling2_rel_decode") or (qps > 5 and not local and not int8)
        if to_port and int8:
            notes.append("no kernel takes this int8 batch (the port is bf16 only)")
        elif to_port:
            t.strix_kernel, t.backend = "the port's Triton rel_decode_attention", TRITON
            notes.append("the plugin hands this batch to the port (more than 5 queries, deep bf16)")
            _timed(lambda: [port(tb) for tb in tables], rows, opts, copies, t, notes, "strix")
        else:
            q_rows, splits = p._verify_plan(qps, seqs, key, local)
            win = e_pad - 257 if local else -1
            t.strix_kernel, t.backend = "inkling_rel_attn_decode", HIP
            t.extra.update(q_rows=q_rows, splits=splits)

            def strix_launch():
                for tb in tables:
                    torch.ops.strix.inkling_rel_attn_decode(
                        out, q, key, value, ks, vs, rel, gate, sinks, cu, lens, tb,
                        scale, splits, win, q_rows)

            _timed(strix_launch, rows, opts, copies, t, notes, "strix")
        if opts.stock and not int8:
            t.stock_kernel = "the port's Triton rel_decode_attention"
            _timed(lambda: [port(tb) for tb in tables], rows, opts, copies, t, notes, "stock")
        elif opts.stock:
            notes.append("stock: the port's kernels are bf16 only")
    else:
        lens = torch.tensor([depth], dtype=torch.int32, device="cuda")
        sheared = _bf16(rows + 128, hq, e_pad)
        # window layers: the port calls rel_attention_prefill (supports():
        # window, head 128, GQA 3, page % 32), which computes the logits from r
        fused = local and PAGE % p._REL_BLOCK_N == 0
        if disabled("inkling2_attention"):
            if int8:
                notes.append("STRIX_DISABLE=inkling2_attention: no int8 prefill kernel")
        else:
            if fused:
                r = _bf16(rows, hq, geo["d_rel"], gain=0.5)
                proj_t = _bf16(extent, geo["d_rel"], gain=0.5)
                t.strix_kernel = "inkling_rel_attn_prefill (logits from r)"
            else:
                r, proj_t = sheared, None
                t.strix_kernel = "inkling_rel_attn_prefill (sheared table)"
            t.backend = HIP

            def strix_launch():
                p._rel_attention(q, key, value, r, gate, sinks, out, table, lens, cu, rows,
                                 scale, window_left, proj_t, ks, vs)

            _timed(strix_launch, rows, opts, 1, t, notes, "strix")
        if opts.stock and not int8:
            from vllm.models.inkling2.amd.ops.attention import gated_rel_attention

            t.stock_kernel = "the port's Triton gated_rel_attention"

            def stock_launch():
                gated_rel_attention(
                    q, key, value, sheared, gate, sinks, out, block_table=table, cache_seqlens=lens,
                    cu_seqlens_q=cu, max_seqlen_q=rows, num_actual_tokens=rows,
                    softmax_scale=scale, window=window_left)

            _timed(stock_launch, rows, opts, 1, t, notes, "stock")
        elif opts.stock:
            notes.append("stock: the port's kernels are bf16 only")
        flops = 4 * rows * hq * hd * (min(depth, (window or depth)) if local else depth)
        for col in ("strix", "stock"):
            us = getattr(t, f"{col}_us")
            if us:
                t.extra[f"{col}_tflops"] = flops / us / 1e6
    t.note = "; ".join(notes)
    return t


# ------------------------------------------------------------ K / V convs


def _kv_conv_cases(layer: Layer, opts: Options) -> Iterator[Timing]:
    g = layer.geometry
    try:
        ch, width = int(g["channels"]), int(g["width"])
        hd = int(g.get("head_dim") or 128)
    except (KeyError, TypeError, ValueError):
        yield Timing(layer.key, INKLING, 0, note="geometry lacks channels / width")
        return
    dynamic = bool(g.get("dynamic"))
    for kv in opts.kv_dtypes:
        for kind, seqs, qps in _batches(opts.rows):
            try:
                t = _kv_conv(ch, width, hd, dynamic, kv, kind, seqs, qps, opts)
            except Exception as e:  # noqa: BLE001
                t = Timing("", INKLING, seqs * qps, kv_dtype=kv, note=f"case failed: {_err(e)}")
            t.extra.setdefault("sub_op", "kv_conv")
            free()
            yield replace(t, layer_key=layer.key, extra=dict(t.extra))


def _kv_conv(ch: int, width: int, hd: int, dynamic: bool, kv: str, kind: str, seqs: int, qps: int,
             opts: Options) -> Timing:
    from strix_vllm import disabled
    from strix_vllm.models.inkling2 import model as p

    rows = seqs * qps
    int8 = kv == INT8_KV
    h = ch // hd
    t = Timing("", INKLING, rows, kv_dtype=kv, extra={"batch": kind, "seqs": seqs, "dynamic": dynamic})
    notes: list[str] = []
    if disabled("inkling2_kv_conv"):
        t.note = "STRIX_DISABLE=inkling2_kv_conv"
        return t
    if not int8 and rows < _KV_CONV_MIN_ROWS:
        t.backend = VLLM
        t.note = "bf16 KV below 2048 rows: inside the port's fused Triton prologue (with q / r), not separable"
        return t
    # positions: decode / verify continue a 2k context; prefill starts at 0
    ctx = 2048 if kind != "prefill" else 0
    pos = torch.cat([torch.arange(ctx, ctx + qps) for _ in range(seqs)]).cuda()
    seq_idx = torch.arange(seqs).repeat_interleave(qps).int().cuda()
    qstart = (seq_idx * qps).int()
    nlog_conv = -(-(ctx + qps) // _CONV_BLOCK)
    nlog_kv = -(-(ctx + qps) // PAGE)
    conv_table = (torch.arange(nlog_conv) % 4).repeat(seqs, 1).cuda().int()
    conv_table += (torch.arange(seqs).cuda().int() * 4)[:, None]
    kv_table = torch.arange(seqs * nlog_kv, dtype=torch.int32, device="cuda").view(seqs, nlog_kv)
    blk_c = conv_table[seq_idx.long(), (pos // _CONV_BLOCK).long()].long()
    conv_slot = blk_c * _CONV_BLOCK + pos % _CONV_BLOCK
    blk_k = kv_table[seq_idx.long(), (pos // PAGE).long()].long()
    kv_slot = blk_k * PAGE + pos % PAGE
    head_w = 1024  # the packed conv-state head row (K, V, attn, mlp streams, pow2)
    cache = _bf16(seqs * 4, h, _CONV_BLOCK, head_w)
    if int8:
        packed = torch.zeros(seqs * nlog_kv, h, PAGE, 2 * (hd + 4), dtype=torch.int8, device="cuda")
        key_cache = packed.transpose(1, 2)[..., :hd]
        value_cache = packed.transpose(1, 2)[..., hd + 4 : 2 * hd + 4]
    else:
        packed = _bf16(seqs * nlog_kv, h, PAGE, 2 * hd)
        key_cache, value_cache = packed.transpose(1, 2).split(hd, -1)
    proj = _bf16(rows, 8600)  # k and v as column slices of the qkvr output
    k, v = proj[:, 6552 : 6552 + ch], proj[:, 6552 + ch : 6552 + 2 * ch]
    if dynamic:
        wk, wv = _bf16(width, ch, gain=0.25), _bf16(width, ch, gain=0.25)
        kd, vd = _bf16(rows, h * width, gain=0.5), _bf16(rows, h * width, gain=0.5)
    else:
        wk, wv = _bf16(ch, width, gain=0.25), _bf16(ch, width, gain=0.25)
        kd = vd = None
    tk, tv = p._kv_conv_taps(wk, dynamic), p._kv_conv_taps(wv, dynamic)
    sc = (width * (2 if dynamic else 1) + 1) ** -0.5
    slot = 2 * (hd + 4) if int8 else 4 * hd
    # K and V rows in (and dynamic taps), the KV cache rows out; the conv
    # state: the W - 1 earlier rows of each sequence in, its last rows out
    # (earlier rows of a chunk come from the batch itself)
    state = seqs * ((width - 1) * 2 * ch * 2 * (ctx > 0) + min(qps, width - 1) * 2 * ch * 2)
    nbytes = rows * 2 * ch * 2 + (rows * 2 * h * width * 2 if dynamic else 0) + rows * h * slot + state
    t.floor_us, t.floor_kind = read_floor_us(nbytes), "read"
    t.extra["floor_bytes"] = nbytes
    t.strix_kernel, t.backend = "inkling2_kv_conv", HIP

    def launch():
        torch.ops.strix.inkling2_kv_conv(
            k, v, tk, tv, kd, vd, cache, key_cache, value_cache, kv_slot, pos, seq_idx,
            conv_slot, conv_table, qstart, sc, _CLIP, _EPS, _EPS)

    _timed(launch, rows, opts, 1, t, notes, "strix")
    p._KV_CONV_TAPS.clear()  # keyed by pointer
    notes.append("stock: inside the port's fused Triton prologue (not separable)")
    t.note = "; ".join(notes)
    return t


# ------------------------------------------------------------ loop controllers


def _controller_cases(layer: Layer, opts: Options) -> Iterator[Timing]:
    g = layer.geometry
    try:
        rank, d = int(g["rank"]), int(g["hidden"])
    except (KeyError, TypeError, ValueError):
        yield Timing(layer.key, INKLING, 0, note="geometry lacks rank / hidden")
        return
    for rows in opts.rows:
        try:
            t = _controllers(rank, d, rows, opts)
        except Exception as e:  # noqa: BLE001
            t = Timing("", INKLING, rows, note=f"case failed: {_err(e)}")
        t.extra.setdefault("sub_op", "controllers")
        free()
        yield replace(t, layer_key=layer.key, extra=dict(t.extra))


def _controllers(rank: int, d: int, rows: int, opts: Options) -> Timing:
    from strix_vllm import disabled
    from strix_vllm.models.inkling2 import loop as p

    t = Timing("", INKLING, rows, extra={"rank": rank, "hidden": d})
    notes = ["one layer visit: blend of the 3 attention streams + the MLP stream"]
    wbytes = 4 * 2 * rank * 2 * d * 2
    act = rows * d * 4 * (4 + 4) + rows * d * 2 * 4
    copies = copies_for(wbytes + act) if rows <= 16 else 1
    sets = []
    for _ in range(copies):
        owner = SimpleNamespace(controller_down=_bf16(4, rank, 2 * d, gain=0.02),
                                controller_gain_forget=_bf16(4, 2 * d, rank, gain=0.02))
        dest3 = torch.randn(1, rows, d, device="cuda").expand(3, -1, -1)
        msg3 = torch.randn(3, rows, d, device="cuda")
        dest1 = torch.randn(1, rows, d, device="cuda")
        msg1 = torch.randn(1, rows, d, device="cuda")
        sets.append((owner, dest3, msg3, dest1, msg1))
    nw3, nw1 = _bf16(3, d).add_(1), _bf16(1, d).add_(1)
    nbytes = wbytes + act
    t.floor_us, t.floor_kind = read_floor_us(nbytes), "read"
    t.extra.update(floor_bytes=nbytes, copies=copies)

    def run(blend):
        def launch():
            for owner, dest3, msg3, dest1, msg1 in sets:
                blend(owner, slice(0, 3), dest3, msg3, nw3, 1e-6)
                blend(owner, slice(3, 4), dest1, msg1, nw1, 1e-6)
        return launch

    if disabled("inkling2_loop"):
        t.backend = HIP
        notes.append("STRIX_DISABLE=inkling2_loop: HIP unfused blend")
    else:
        choose = getattr(torch.ops.strix, "inkling2_loop_choose", None)
        kind = choose(rows) if choose is not None else "unfused"
        if kind == "unfused":
            t.strix_kernel = "inkling_pair_rms_norm + 2 bmm + inkling_blend_rms_norm (HIP unfused)"
        else:
            t.strix_kernel = f"{kind} (HIP)"
        t.backend = HIP
        _timed(run(p.blend), rows, opts, copies, t, notes, "strix")
    if opts.stock or disabled("inkling2_loop"):
        t.stock_kernel = "inkling_pair_rms_norm + 2 bmm + inkling_blend_rms_norm (HIP unfused)"
        _timed(run(p.blend_unfused), rows, opts, copies, t, notes, "stock")
    t.note = "; ".join(notes)
    return t


# ------------------------------------------------------------ attn / mlp short convs


def short_conv(layer: Layer, rows: int, opts: Options) -> Timing:
    """Inkling2ShortConv.forward: the port's Triton short_conv on its stream
    of the layer's conv state; mlp_sconv with the addend and the residual."""
    from vllm.models.inkling2.amd.ops.sconv import short_conv as port_conv

    g = layer.geometry
    ch, width = int(g["channels"]), int(g["width"])
    h = int(g.get("num_kv_heads") or 8)
    hd = int(g.get("head_dim") or 128)
    addend = bool(g.get("addend"))
    kind = "decode" if rows in (1, 4, 16) else ("verify" if rows <= 16 else "prefill")
    seqs = rows if kind == "decode" else 1
    qps = rows // seqs
    t = Timing("", CONV, rows, backend=VLLM,
               extra={"sub_op": kind, "seqs": seqs, "channels": ch, "width": width, "addend": addend})
    notes = ["the port's Triton short_conv (Inkling2ShortConv): no strix path"]
    per_head = ch // h
    offset = 2 * hd + (per_head if addend else 0)
    ctx = 2048 if kind != "prefill" else 0
    pos = torch.cat([torch.arange(ctx, ctx + qps) for _ in range(seqs)]).cuda()
    seq_idx = torch.arange(seqs).repeat_interleave(qps).int().cuda()
    qstart = (seq_idx * qps).int()
    nlog = -(-(ctx + qps) // _CONV_BLOCK)
    table = (torch.arange(nlog) % 4).repeat(seqs, 1).cuda().int() + (torch.arange(seqs).cuda().int() * 4)[:, None]
    blk = table[seq_idx.long(), (pos // _CONV_BLOCK).long()].long()
    slot = blk * _CONV_BLOCK + pos % _CONV_BLOCK
    head_w = 1 << (2 * hd + 2 * per_head - 1).bit_length()
    act = rows * ch * 2 * (4 if addend else 2)
    copies = copies_for(act + seqs * 4 * h * _CONV_BLOCK * head_w * 2) if rows <= 16 else 1
    sets = []
    for _ in range(copies):
        cache = _bf16(seqs * 4, h, _CONV_BLOCK, head_w)
        x = _bf16(rows, ch)
        a = _bf16(rows, ch) if addend else None
        res = _bf16(rows, ch) if addend else None
        sets.append((cache, x, a, res))
    w = _bf16(ch, width, gain=0.25)
    # x (and addend, residual) in, out written; the conv state: the W - 1
    # earlier rows of each sequence in, its last rows out
    nbytes = act + seqs * ((width - 1) * ch * 2 * (ctx > 0) + min(qps, width - 1) * ch * 2)
    t.floor_us, t.floor_kind = read_floor_us(nbytes), "read"
    t.extra.update(floor_bytes=nbytes, copies=copies)
    t.stock_kernel = "the port's Triton short_conv" + (" (addend + residual)" if addend else "")

    def launch():
        for cache, x, a, res in sets:
            port_conv(x, w, cache, pos, table, seq_idx, slot, qstart, offset, per_head,
                      a, res, res if addend else None)

    _timed(launch, rows, opts, copies, t, notes, "stock")
    t.note = "; ".join(notes)
    return t
