# SPDX-License-Identifier: GPL-3.0-only
"""Inventory -> Verdict rows: which path each layer takes with the plugin on,
per row regime, and why no HIP kernel takes it where none does (CPU).

The kernel table (csrc/registry/kernels.py) is loaded on its own, from its
data source, not through `strix`; `Kernel.check` gives the failing constraint
where the table has rows for an op. The per-call routing of the linears (row
thresholds, the FP8 shape table, the dequant crossovers) is C++
(csrc/dispatch/): it comes from the `*_choose` ops on meta tensors
(bench/arch/dispatch.py), which load _C.so but run nothing, and their
constants from strix._C. Architecture lists and the other gates that live in
the plugin's Python come from the modules in python/strix_vllm/, none of
which imports vLLM at module level. Gates written inside vLLM-bound closures
cannot be imported; each is copied once, in one small function that names the
plugin line it mirrors. `strix.select` is never called (it records into the
selection log).

Regimes: "decode" is a decode step (one query per sequence, <= 16 rows),
"prefill" a prefill chunk (thousands of rows), "any" when both take the same
path. KV-cache dependent paths are judged for int8_per_token_head (the
recipes' default) and the reason says what bf16 KV does. STRIX_DISABLE /
STRIX_ENABLE in the environment are honoured as the plugin honours them.

Run (needs torch for the kernel table; without it every verdict says so):

    cd bench && python3 -m arch.coverage /mnt/8tb-usb/models/Qwen3.8-27B-FP8
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

from .schema import (
    ATTN,
    BF16,
    CONV,
    EMBED,
    FP8_BLOCK,
    FP8_CHANNEL,
    GDN,
    HIP,
    HIPBLASLT,
    INKLING,
    INT4,
    INT8,
    KDA,
    LINEAR,
    MHC,
    MLA,
    MAMBA,
    MOE,
    MXFP4,
    MXFP8,
    NONE,
    NORM,
    NVFP4,
    QSA,
    TRITON,
    UNCLASSIFIED,
    VLLM,
    Inventory,
    Layer,
    Options,
    Verdict,
)

_REPO = Path(__file__).resolve().parents[2]
# Prefill row counts a verdict is judged at (the bench's prefill rows).
PREFILL_ROWS = tuple(r for r in Options().rows if r > 16) or (2048, 8192)
# The KV cache the recipes run (docker/recipes/common.yaml).
DEFAULT_KV = "int8"


# ------------------------------------------------------------ dependencies


def _load_registry() -> tuple[Any, str | None]:
    """The kernel table's data source (csrc/registry/kernels.py), loaded on its
    own: no torch, no _C.so, so the HIP library is never loaded here."""
    f = _REPO / "csrc" / "registry" / "kernels.py"
    if not f.exists():
        return None, "kernel table not found (csrc/registry/kernels.py)"
    s = importlib.util.spec_from_file_location("_arch_strix_registry", f)
    mod = importlib.util.module_from_spec(s)
    try:
        s.loader.exec_module(mod)
    except Exception as e:  # a broken table is reported, not raised
        return None, f"kernel table {f} failed to load: {e!r}"
    return mod, None


def _load_plugin() -> tuple[Any, str | None]:
    try:
        import torch  # noqa: F401
    except ImportError as e:
        return None, f"plugin not importable (torch: {e})"
    try:
        return importlib.import_module("strix_vllm"), None
    except ImportError:
        pass
    sys.path.insert(0, str(_REPO / "python"))
    try:
        return importlib.import_module("strix_vllm"), None
    except ImportError as e:
        return None, f"plugin not importable: {e}"


class _Env:
    """The kernel table, the plugin modules and the model's architecture."""

    def __init__(self, inv: Inventory):
        self.inv = inv
        self.archs = list(inv.architectures)
        self.arch = self.archs[0] if self.archs else "unknown model"
        self.reg, why_reg = _load_registry()
        self.sv, why_sv = (None, None) if self.reg is None else _load_plugin()
        self.why = why_reg or why_sv
        self._mods: dict[str, Any] = {}

    @property
    def ready(self) -> bool:
        return self.reg is not None and self.sv is not None

    def mod(self, name: str) -> Any:
        """strix_vllm.<name>; raises _Missing when it does not import."""
        if name not in self._mods:
            try:
                self._mods[name] = importlib.import_module(f"strix_vllm.{name}")
            except ImportError as e:
                self._mods[name] = _Missing(f"strix_vllm.{name} not importable: {e}")
        m = self._mods[name]
        if isinstance(m, _Missing):
            raise m
        return m

    def disabled(self, op: str) -> bool:
        return self.sv.disabled(op)

    def dispatch(self) -> Any:
        """bench/arch/dispatch.py with _C.so loaded (the `*_choose` ops and
        strix._C); raises _Missing when strix does not import."""
        if "_dispatch" not in self._mods:
            try:
                from . import dispatch

                dispatch.ops()
                self._mods["_dispatch"] = dispatch
            except ImportError as e:
                self._mods["_dispatch"] = _Missing(f"strix (_C.so) not importable, the routing is C++: {e}")
        m = self._mods["_dispatch"]
        if isinstance(m, _Missing):
            raise m
        return m

    def gate(self, op: str) -> bool:
        """An ARCH_GATED swap, decided as strix_vllm.model_gate decides it."""
        if self.disabled(op):
            return False
        if op in self.sv._env_names("STRIX_ENABLE"):
            return True
        return any(a in self.sv.ARCH_GATED[op] for a in self.archs)

    def fp16_ok(self) -> bool:
        """strix_vllm.fp16_activations_ok for this architecture."""
        return not any(a in self.sv.FP16_ACT_UNSAFE for a in self.archs)

    def fp16_inter_unsafe(self) -> bool:
        return any(a in self.sv.FP16_INTER_UNSAFE for a in self.archs)

    # ---- kernel table
    def explain(self, op: str, **geo: Any) -> tuple[str | None, str | None]:
        """(kernel, None) for the first row of `op` that takes `geo`, else
        (None, the failing constraint of the rows that got furthest)."""
        best, reasons = -1, []
        for k in self.reg.KERNELS:
            if k.op != op:
                continue
            r = k.check(geo)
            if r is None:
                return k.name, None
            key = r.split("=", 1)[0].split(" ", 1)[0]
            depth = list(k.constraints).index(key) if key in k.constraints else 0
            if depth > best:
                best, reasons = depth, [r]
            elif depth == best and r not in reasons:
                reasons.append(r)
        if best < 0:
            return None, f"no {op} rows in the kernel table"
        return None, f"{op}: " + " | ".join(reasons[:3])

    def attn_geometries(self, op: str, **where: Any) -> list[tuple]:
        return sorted(self.reg.geometries(op, "head_dim", "gqa", **where))


class _Missing(ImportError):
    pass


def _v(layer: Layer, regime: str, op: str | None, kernel: str | None, backend: str, reason: str | None = None) -> Verdict:
    return Verdict(layer_key=layer.key, regime=regime, op=op, kernel=kernel, backend=backend, reason=reason)


def _off(layer: Layer, op: str, backend: str = VLLM, what: str = "vLLM's own path") -> Verdict:
    return _v(layer, "any", op, None, backend, f"STRIX_DISABLE turns {op} off: {what}")


# ---------------------------------------------------------------- linears


def _dense_w8_takes(n: int, k: int) -> str | None:
    """dense_w8's own shape gate (python/strix_vllm/dense_w8.py:180-187,
    inside register()'s convert): 2-D bf16, K % 16 == 0, N >= 16."""
    if k % 16:
        return f"K={k}, dense_w8 needs K % 16 == 0"
    if n < 16:
        return f"N={n}, dense_w8 needs N >= 16"
    return None


def _segments(choose, limit: int = 128) -> str:
    """'1-7 a, 8-64 b, 65-128 c': the kernel a `*_choose` op picks per row
    count, as runs of rows."""
    runs: list[list] = []
    for r in range(1, limit + 1):
        kernel = choose(r)[0]
        if runs and runs[-1][0] == kernel:
            runs[-1][2] = r
        else:
            runs.append([kernel, r, r])
    return ", ".join(f"{lo}-{hi} {kernel}" if lo != hi else f"{lo} {kernel}" for kernel, lo, hi in runs)


def _bf16_decode(layer: Layer, env: _Env, n: int, k: int) -> Verdict:
    if not env.gate("dense_w8"):
        why = (
            "dense_w8 disabled" if env.disabled("dense_w8")
            else f"dense_w8 off for {env.arch} (ARCH_GATED; STRIX_ENABLE=dense_w8 to try)"
        )
        return _v(layer, "decode", None, None, VLLM, f"{why}: vLLM's wvSplitK skinny GEMM (<= 5 rows), hipBLASLt above")
    bad = _dense_w8_takes(n, k)
    if bad:
        return _v(layer, "decode", "dense_w8", None, VLLM, f"{bad}: vLLM's wvSplitK skinny GEMM (<= 5 rows), hipBLASLt above")
    d = env.dispatch()
    c = d.consts()
    group = c.DENSE_W8_GROUP if k % c.DENSE_W8_GROUP == 0 else 0
    kern, why = env.explain("w8a16", weight_bits=8, group_size=group, rows=1, dtype="bf16")
    if kern is None:
        return _v(layer, "decode", "dense_w8", None, VLLM, why)
    stream = env.gate("dense_w8_verify")
    rows = _segments(lambda r: d.dense_w8(r, n, k, stream), 64)
    return _v(
        layer, "decode", "dense_w8", kern, HIP,
        f"int8 copy (group {group}), strix::dense_w8 by rows: {rows} (bf16 weight)"
        + ("" if stream else "; dense_w8_verify off (no stream route)")
        + "; copies stop at STRIX_DENSE_W8_MAX_GB",
    )


def _bf16_prefill(layer: Layer, env: _Env, k: int, n: int | None = None) -> Verdict:
    gemm = env.mod("gemm")
    converted = n is not None and env.gate("dense_w8") and _dense_w8_takes(n, k) is None
    if converted and k >= gemm.MIN_K and not env.disabled("gemm_rows"):
        # dense_w8.register replaces UnquantizedLinearMethod.apply; its _impl
        # calls rocm_unquantized_gemm_impl, so gemm_rows never sees the layer.
        return _v(layer, "prefill", None, None, HIPBLASLT,
                  f"bf16 GEMM on hipBLASLt unsliced: dense_w8's apply bypasses gemm_rows (K >= {gemm.MIN_K})")
    if k >= gemm.MIN_K and not env.disabled("gemm_rows"):
        kern, why = env.explain("dense_gemm", dtype="bf16", k_min=k)
        return _v(layer, "prefill", "gemm_rows", kern, HIPBLASLT, f"hipBLASLt in {gemm.ROWS}-row slices (K >= {gemm.MIN_K})")
    return _v(
        layer, "prefill", None, None, HIPBLASLT,
        f"bf16 GEMM on hipBLASLt (rocm_unquantized_gemm); gemm_rows slices only K >= {gemm.MIN_K}",
    )


def _linear(layer: Layer, env: _Env) -> list[Verdict]:
    g = layer.geometry
    n, k, fmt = g.get("n"), g.get("k"), layer.fmt
    if not n or not k:
        return [_v(layer, "any", None, None, NONE, "logical (N, K) unknown")]
    if g.get("merged_into"):
        return [_v(layer, "any", None, None, NONE, f"not a GEMM of its own: timed in {g['merged_into']}")]
    if g.get("plain_linear"):
        return [_v(layer, "any", None, None, VLLM, "the model's F.linear on a bare parameter: no linear layer, dense_w8 does not reach it")]
    if fmt == BF16:
        if g.get("inkling_linear"):
            return _inkling_linear(layer, env, n, k)
        out = [_bf16_decode(layer, env, n, k), _bf16_prefill(layer, env, k, n)]
        if layer.role.endswith("input_mix_weight_up") and "hyper_connection" in layer.key:
            out[1] = _hc_up(layer, env, k) or out[1]
        return out
    if fmt in (FP8_BLOCK, FP8_CHANNEL):
        return _fp8_linear(layer, env, n, k, fmt == FP8_BLOCK)
    if fmt == INT8:
        return _int8_linear(layer, env, k)
    if fmt == INT4:
        return _int4_linear(layer, env, k)
    if fmt == MXFP4:
        return _mxfp4_linear(layer, env, k)
    if fmt == "fp16":
        return [_v(layer, "any", None, None, VLLM, "fp16 weights: the plugin's dense paths take bf16")]
    return [_v(layer, "any", None, None, VLLM if fmt in (NVFP4, MXFP8) else NONE, f"no strix op for {fmt} linears")]


def _fp8_linear(layer: Layer, env: _Env, n: int, k: int, block: bool) -> list[Verdict]:
    stock = "vLLM's Triton block-scaled FP8 GEMM" if block else "vLLM's FP8 scaled_mm kernel list"
    if env.disabled("fp8") or (not block and env.disabled("fp8_channel")):
        return [_off(layer, "fp8" if block else "fp8_channel", VLLM, stock)]
    d = env.dispatch()
    c = d.consts()
    mult = c.FP8_BLOCK if block else c.FP8_CH_K
    if k % mult:
        return [_v(layer, "any", "fp8", None, VLLM, f"K={k}, needs K % {mult} == 0 (fp8.py can_implement): {stock}")]
    group = 128 if block else 0
    raw = not env.disabled("fp8_raw") and env.fp16_ok()
    mid = "fp8_wmma_gemm_raw" if raw else "fp8_wmma_gemm"
    kern, why = env.explain("fp8", weight_bits=8, weight_dtype="fp8_e4m3", group_size=group, rows=1, dtype="bf16")
    choose = lambda r: d.fp8(r, n, k, block, raw)  # noqa: E731
    # raw is the fp16-activation gate: linear_fp8 opens it for bf16 activations,
    # which fp8_skinny_gemm stages and dots as bf16, so only the raw tile moves.
    gate = "" if raw else (
        " (bf16 activations keep fp8_skinny_gemm; "
        + ("fp8_raw disabled" if env.disabled("fp8_raw")
           else "activations exceed fp16 (FP16_ACT_UNSAFE)")
        + " puts fp8_wmma_gemm_raw behind the bf16 tile)")
    dec = _v(
        layer, "decode", "fp8", kern, HIP if kern else VLLM,
        (why or f"strix::linear_fp8 by rows (linear_fp8.cpp shape table): {_segments(choose, 16)}")
        + gate,
    )
    if kern and choose(1)[0] != "fp8_skinny_gemm":
        dec = _v(layer, "decode", "fp8", mid, HIP,
                 f"{n}x{k}: {mid} measured faster than fp8_skinny_gemm from 1 row (linear_fp8.cpp shape table)")
    kern, why = env.explain("fp8_dequant", weight_bits=8, weight_dtype="fp8_e4m3", group_size=group, dtype="bf16")
    sliced = f", in {c.FP8_SLICE_ROWS}-row slices" if k >= c.FP8_SLICE_MIN_K else ""
    pre = _v(
        layer, "prefill", "fp8", kern, HIPBLASLT if kern else VLLM,
        why or f"M >= {c.FP8_DEQUANT_MIN_M}: fp8_dequant to bf16, then hipBLASLt{sliced}; {mid} below",
    )
    return [dec, pre]


def _w8a16_gate(group: int, k: int) -> str | None:
    """StrixW8A16LinearKernel.can_implement (python/strix_vllm/linear.py:177-181)."""
    if group not in (0, 32, 128):
        return f"group_size {group} not in (-1, 32, 128)"
    if k % 128:
        return f"K={k} must be a multiple of 128"
    return None


def _int8_linear(layer: Layer, env: _Env, k: int) -> list[Verdict]:
    g = layer.geometry
    scheme, group = g.get("scheme"), g.get("group_size") or 0
    if g.get("zero_point"):
        return [_v(layer, "any", None, None, VLLM, "asymmetric int8 (zero points): the strix int8 paths take symmetric weights")]
    if scheme == "w8a16":
        if env.disabled("w8a16"):
            return [_off(layer, "w8a16")]
        bad = _w8a16_gate(group, k)
        if bad:
            return [_v(layer, "any", "w8a16", None, VLLM, f"{bad} (linear.py can_implement)")]
        d, n = env.dispatch(), g.get("n")
        out = []
        for regime, rows in (("decode", 1), ("prefill", max(PREFILL_ROWS))):
            kern, why = env.explain("w8a16", weight_bits=8, group_size=group, rows=rows, dtype="bf16")
            out.append(_v(layer, regime, "w8a16", kern, HIP if kern else VLLM,
                          why or (f"strix::linear_w8a16 by rows: {_segments(lambda r: d.w8a16(r, n, k, group), 64)}"
                                  if rows == 1 else "activations quantized per 128-group inside the op")))
        return out
    if scheme == "w8a8":
        if env.disabled("w8a8"):
            return [_off(layer, "w8a8", VLLM, "vLLM's Triton int8 scaled-MM")]
        if group:
            return [_v(layer, "any", "w8a8", None, VLLM, f"group {group}: strix W8A8 takes per-channel scales (int8.py can_implement)")]
        kern, why = env.explain("w8a16", weight_bits=8, group_size=0, rows=max(PREFILL_ROWS), dtype="bf16")
        skinny, stream = env.dispatch().ops().w8a8_row_bounds(k)
        note = ("w8a8_wmma_gemm at every row count, or with w8a8_decode (ARCH_GATED: Qwen4) "
                f"w8a16_skinny_gemm / w8a16_stream_gemm up to {skinny} / {stream} rows (strix::w8a8_row_bounds)")
        if kern and k % 128:
            note += f"; K={k} is not a multiple of 128, which the kernel needs and can_implement does not check"
        return [_v(layer, "any", "w8a8", kern, HIP if kern else VLLM, why or note)]
    return [_v(layer, "any", None, None, NONE, "int8 scheme (w8a16 or w8a8) not given by quantization_config")]


def _w4a16_gate(group: int, k: int, zero_point: bool) -> str | None:
    """StrixW4A16LinearKernel.can_implement (python/strix_vllm/linear.py:238-243)."""
    if zero_point:
        return "zero points: strix W4A16 takes symmetric uint4b8 weights"
    if group not in (0, 32, 128):
        return f"group_size {group} not in (-1, 32, 128)"
    if k % 128:
        return "K must be a multiple of 128"
    return None


def _int4_linear(layer: Layer, env: _Env, k: int) -> list[Verdict]:
    g = layer.geometry
    group = g.get("group_size") or 0
    if env.disabled("w4a16"):
        return [_off(layer, "w4a16", VLLM, "vLLM's RDNA W4A16 kernel (Triton prefill)")]
    bad = _w4a16_gate(group, k, bool(g.get("zero_point")))
    if bad:
        return [_v(layer, "any", "w4a16", None, VLLM, f"{bad}: vLLM's W4A16 kernel")]
    import torch

    d, n = env.dispatch(), g.get("n")
    sdt = {"fp16": torch.float16, "f16": torch.float16, "fp32": torch.float32}.get(g.get("scale_dtype"), torch.bfloat16)
    choose = lambda r: d.w4a16(r, n, k, group, sdt)  # noqa: E731
    if g.get("scale_dtype") in (None, "bf16"):
        kern, why = env.explain("w4a16", weight_bits=4, group_size=group, rows=1, dtype="bf16")
        dec = _v(layer, "decode", "w4a16", kern, HIP if kern else VLLM,
                 why or f"strix::linear_w4a16 by rows (speculative verify included): {_segments(choose, 128)}")
    else:
        dec = _v(layer, "decode", "w4a16", None, VLLM,
                 f"{g.get('scale_dtype')} scales, strix::linear_w4a16 by rows: {_segments(choose, 16)} "
                 "(wvSplitK_int4_g is vLLM's)")
    paths = []
    for m in PREFILL_ROWS:
        chosen = choose(m)[0]
        if chosen == "w4a16_dequant":
            kern, _ = env.explain("w4a16_dequant", weight_bits=4, group_size=32, dtype="bf16")
            paths.append((m, kern, HIPBLASLT, "w4a16_dequant + hipBLASLt"))
            continue
        if chosen == "w4a16_wmma_gemm":
            kern, why = env.explain("w4a16", weight_bits=4, group_size=32, rows=m, dtype="bf16", scale_dtype="bf16")
        else:
            kern, why = env.explain("w4a16", weight_bits=4, group_size=group, rows=m, dtype="bf16", scale_dtype=g.get("scale_dtype"))
        paths.append((m, kern, HIP if kern else VLLM, kern or why))
    return [dec, _by_rows(layer, "w4a16", paths)]


def _by_rows(layer: Layer, op: str, paths: list[tuple]) -> Verdict:
    """One prefill verdict from the paths at each prefill row count: the
    largest row count's kernel and backend, the others in the reason."""
    m, kern, backend, what = paths[-1]
    if len({(p[1], p[2]) for p in paths}) == 1:
        return _v(layer, "prefill", op, kern, backend, None if backend == HIP else what)
    return _v(layer, "prefill", op, kern, backend, "; ".join(f"M {p[0]}: {p[3]}" for p in paths))


def _mxfp4_linear(layer: Layer, env: _Env, k: int) -> list[Verdict]:
    if env.disabled("mxfp4"):
        return [_off(layer, "mxfp4", VLLM, "vLLM's MXFP4 emulation (dequant every forward)")]
    if k % 128:
        return [_v(layer, "any", "mxfp4", None, NONE,
                   f"K={k}: strix MXFP4 needs K % 128 == 0 and raises at load (mxfp4.py process_weights_after_loading)")]
    d, n = env.dispatch(), layer.geometry.get("n")
    gemv, why_g = env.explain("mxfp4_gemv", weight_bits=4, group_size=32, dtype="bf16", m_max=8)
    tile, why_t = env.explain("mxfp4", weight_bits=4, group_size=32, dtype="bf16", scale_dtype="e8m0")
    bias = bool(layer.geometry.get("bias"))
    dec = _v(layer, "decode", "mxfp4", gemv or tile, HIP if (gemv or tile) else VLLM,
             (why_g or why_t) or f"strix::linear_mxfp4 by rows: {_segments(lambda r: d.mxfp4(r, n, k, bias), 16)}")
    paths = []
    for m in PREFILL_ROWS:
        if d.mxfp4(m, n, k, bias)[0] == "mxfp4_dequant":
            kern, _ = env.explain("mxfp4_dequant", weight_bits=4, group_size=32, dtype="bf16")
            paths.append((m, kern, HIPBLASLT, "mxfp4_dequant + hipBLASLt"))
        else:
            paths.append((m, tile, HIP if tile else VLLM, tile or why_t))
    return [dec, _by_rows(layer, "mxfp4", paths)]


def _hc_up(layer: Layer, env: _Env, k: int) -> Verdict | None:
    if env.disabled("hc_up_gate_mix"):
        return None
    q = env.mod("models.qwen4.exp")
    hc = env.inv.text_config.get("hc_count")
    kern, why = env.explain("hc_up_gate_mix_bf16", hc_count=hc, dtype="bf16", k_min=k, rows_min=q._HC_MIN_ROWS)
    if kern is None:
        return _v(layer, "prefill", "hc_up_gate_mix", None, HIPBLASLT, why)
    return _v(layer, "prefill", "hc_up_gate_mix", kern, HIP, f"from {q._HC_MIN_ROWS} rows: up projection fused with the gated mix")


def _inkling_linear(layer: Layer, env: _Env, n: int, k: int) -> list[Verdict]:
    """The port's attention projections through the plugin's inkling2_linear
    (models/inkling2/model.py _register_linear): int4-g32 copy for
    <= _W4_MAX_ROWS rows, then dense_w8's int8 copy of the whole merged weight
    while skinny_ok, then the port's bf16 GEMM."""
    ink, d = env.mod("models.inkling2.model"), env.dispatch()
    pre = _bf16_prefill(layer, env, k)
    if env.disabled("inkling2_linear") or not env.gate("dense_w8"):
        return [_v(layer, "decode", "inkling2_linear", None, VLLM, "inkling2_linear needs dense_w8 (off or disabled): the port's bf16 GEMM"), pre]
    base = (layer.geometry.get("inkling_base_n") or n) * k
    w8 = f"<= {d.max_rows(lambda r: ('ok' if d.dense_w8_rows_ok(r, base) else '', 0), 'ok')}"
    group = d.consts().DENSE_W8_GROUP
    kern, why = env.explain("w8a16", weight_bits=8, group_size=group if k % group == 0 else 0, rows=1, dtype="bf16")
    if ink._W4 and k % ink._W4_GROUP == 0:
        strix4 = not env.disabled("inkling2_w4_skinny")
        dec = _v(layer, "decode", "inkling2_w4_skinny" if strix4 else "inkling2_linear",
                 "w4a16_skinny_gemm" if strix4 else None, HIP if strix4 else VLLM,
                 f"rows <= {ink._W4_MAX_ROWS}: int4-g{ink._W4_GROUP} copy on "
                 + ("w4a16_skinny_gemm" if strix4 else "vLLM's wvSplitK_int4_g (STRIX_DISABLE=inkling2_w4_skinny)")
                 + f"; then {kern or 'w8a16_skinny_gemm'} on the int8 copy for {w8} rows (STRIX_INKLING2_W4=0: int8 from 1 row)")
    else:
        dec = _v(layer, "decode", "inkling2_linear", kern, HIP if kern else VLLM,
                 why or f"int8 copy for {w8} rows; the port's bf16 GEMM above")
    return [dec, pre]


# --------------------------------------------------------------------- MoE


def _moe_shape_gate(n13: int, k13: int, n2: int, k2: int, kmult: int = 64) -> str | None:
    """The expert GEMMs' N % 128 and K multiple, as checked in the plugin's
    experts' plans (csrc/dispatch/moe_bf16_wna16.cpp moe_bf16_plan,
    moe_fp8_int8.cpp moe_fp8_plan / moe_int8_plan)."""
    for name, n, k in (("w13", n13, k13), ("w2", n2, k2)):
        if n % 128:
            return f"{name} N={n}, needs N % 128 == 0"
        if k % kmult:
            return f"{name} K={k}, needs K % {kmult} == 0"
    return None


def _moe_snapshot(env: _Env) -> dict[str, int]:
    """strix::moe_init: the STRIX_MOE_* token bounds, read from the
    environment as the plugin reads them at import."""
    keys = ("bm64_rows", "w4a8_min", "w4_decode_max", "w8a8_decode_max", "w8a8_prefill_min", "fp8_decode_max")
    return dict(zip(keys, env.dispatch().ops().moe_init()))


def _moe(layer: Layer, env: _Env) -> list[Verdict]:
    g = layer.geometry
    e, inter, hidden, top_k = g.get("experts"), g.get("intermediate"), g.get("hidden"), g.get("top_k") or 1
    act = g.get("activation")
    if not (e and inter and hidden):
        return [_v(layer, "any", None, None, NONE, "MoE geometry unknown")]
    if not g.get("gated", True):
        if layer.fmt == BF16 and act == "relu2_no_mul" and not g.get("bias"):
            if env is None or not env.ready:
                return [_v(layer, "any", "moe_gemm_relu2", None, NONE, "plugin/registry unavailable")]
            if env.disabled("moe_gemm") or not env.gate("moe_gemm_relu2"):
                why = "moe_gemm_relu2 disabled or arch-gated off; vLLM Triton"
                return [
                    _v(layer, "decode", "moe_gemm_relu2", None, VLLM, why),
                    _v(layer, "prefill", "moe_gemm_relu2", None, VLLM, why),
                ]
            if inter % 64 != 0 or hidden % 64 != 0:
                why = f"non-gated ReLU2 alignment needs inter/hidden % 64 == 0 (got {inter}/{hidden}); vLLM Triton"
                return [
                    _v(layer, "decode", "moe_gemm_relu2", None, VLLM, why),
                    _v(layer, "prefill", "moe_gemm_relu2", None, VLLM, why),
                ]
            return [
                _v(layer, "decode", "moe_gemm_relu2", "moe_gemm_bf16", HIP,
                   "full-width grouped WMMA (BN=64); opt-in moe_decode via STRIX_ENABLE=moe_bf16_decode"),
                _v(layer, "prefill", "moe_gemm_relu2", "moe_gemm_bf16", HIP,
                   "full-width grouped WMMA (BN=64)"),
            ]
        why = "non-gated up_proj/down_proj experts: strix BF16 MoE takes gated SiLU/GELU or Cascade ReLU2 only; vLLM Triton"
        return [
            _v(layer, "decode", None, None, VLLM, why),
            _v(layer, "prefill", None, None, VLLM, why),
        ]
    n13, k13, n2, k2 = 2 * inter, hidden, hidden, inter
    fmt = layer.fmt
    stock = "vLLM's Triton fused_moe"
    if g.get("bias"):
        return [_v(layer, "any", None, None, VLLM, f"expert bias: {stock}")]
    if fmt == MXFP8 and any("Raon1Mini" in a for a in env.archs):
        return _raon_moe(layer, env)
    if fmt in (NVFP4, MXFP8):
        return _inkling_moe(layer, env, n13, k13, n2, k2)
    if act is None:
        return [_v(layer, "any", None, None, NONE, "activation not known; the strix expert GEMMs take silu / gelu_tanh")]
    if fmt == BF16:
        op, rop = "moe_gemm", "moe_gemm"
        geo = dict(silu_mul=True, dtype="bf16", weight_dtype="bf16", quant="none", activation=act)
        kmult = 64
    elif fmt == INT4:
        op, rop = "moe_w4a16", "moe_gemm_w4a16"
        geo = dict(silu_mul=True, dtype="bf16", weight_dtype="uint8", weight_bits=4, quant="wna16",
                   group_size=g.get("group_size"), activation=act)
        kmult = 64
        if g.get("zero_point"):
            return [_v(layer, "any", op, None, VLLM, f"zero points (moe.py moe_w4a16 _strix_ok): {stock}")]
    elif fmt == INT8:
        # strix_vllm/moe_int8.py StrixInt8Experts: moe_w8a8_decode (<= 16
        # tokens), moe_w8a8_prefill (from 1024), vLLM's Triton int8 path
        # between; the token bounds are strix::moe_init's STRIX_MOE_* snapshot.
        snap = _moe_snapshot(env)
        geo = dict(dtype="bf16", weight_dtype="int8", weight_bits=8, quant="int8", group_size=0,
                   activation=act)
        kd, wd = env.explain("moe_w8a8_decode", silu_mul=True, activation_dtype="bf16", tokens=1,
                             k=k13, n=n13, **geo)
        kp, wp = env.explain("moe_w8a8_prefill", silu_mul=True, activation_dtype="int8", **geo)
        dec = (_off(layer, "moe_w8a8_decode", VLLM, stock) if env.disabled("moe_w8a8_decode")
               else _v(layer, "decode", "moe_w8a8_decode", kd, HIP if kd else VLLM,
                       wd or f"<= {snap['w8a8_decode_max']} tokens; {stock} above"))
        pre = (_off(layer, "moe_w8a8_prefill", VLLM, stock) if env.disabled("moe_w8a8_prefill")
               else _v(layer, "prefill", "moe_w8a8_prefill", kp, HIP if kp else VLLM,
                       wp or f"from {snap['w8a8_prefill_min']} tokens; {stock} below"))
        return [dec, pre]
    elif fmt in (FP8_BLOCK, FP8_CHANNEL):
        op, rop = "moe_fp8", "moe_gemm_fp8"
        raw = not env.disabled("moe_fp8_raw") and env.fp16_ok()
        geo = dict(silu_mul=True, dtype="fp16" if raw else "bf16", weight_dtype="fp8_e4m3", weight_bits=8,
                   quant="fp8", group_size=128 if fmt == FP8_BLOCK else 0, activation=act)
        kmult = 128 if fmt == FP8_BLOCK else 64
    else:
        return [_v(layer, "any", None, None, VLLM if fmt != "unknown" else NONE, f"no strix expert op for {fmt}: {stock}")]
    if env.disabled(op):
        return [_off(layer, op, VLLM, stock)]
    bad = _moe_shape_gate(n13, k13, n2, k2, kmult)
    if bad:
        return [_v(layer, "any", op, None, VLLM, f"{bad}: {stock}")]
    kern, why = env.explain(rop, **geo)
    if kern is None:
        return [_v(layer, "any", op, None, VLLM, f"{why}: {stock}")]
    if fmt in (FP8_BLOCK, FP8_CHANNEL):
        w2 = kern if geo["dtype"] == "bf16" or not env.fp16_inter_unsafe() else "moe_gemm_fp8 (FP16_INTER_UNSAFE)"
        why = None if geo["dtype"] == "fp16" else "bf16-activation kernel (moe_fp8_raw off or FP16_ACT_UNSAFE)"
        if w2 != kern:
            why = _cat(why, f"w2 on {w2}")
        return [_v(layer, "any", op, kern, HIP, _cat(why, "no row floor; needs vLLM's TRITON fp8 MoE backend"))]
    ops = env.dispatch().ops()
    first = next((t for t in range(1, 4097) if ops.moe_min_rows_ok(t, n13, k13) and ops.moe_min_rows_ok(t * top_k, n2, k2)), None)
    dec_ok = first == 1
    dec = _v(layer, "decode", op, kern if dec_ok else None, HIP if dec_ok else VLLM,
             None if dec_ok else f"below the measured floor (strix::moe_min_rows_ok): {stock} up to {first - 1 if first else 'all'} tokens")
    if fmt == INT4 and dec_ok and not env.disabled("moe_w4a16_decode"):
        cap = _moe_snapshot(env)["w4_decode_max"]
        geo4 = {"dtype": "bf16", "weight_dtype": "uint8", "weight_bits": 4, "quant": "wna16",
                "group_size": g.get("group_size"), "activation": act, "tokens": 1}
        k4, _ = env.explain("moe_w4a16_decode", silu_mul=True, k=k13, n=n13, **geo4)
        k4b, _ = env.explain("moe_w4a16_decode", silu_mul=False, k=k2, n=n2, **geo4)
        if not env.gate("moe_w4a16_decode"):
            dec = _v(layer, "decode", op, kern, HIP, f"moe_w4a16_decode off for {env.arch} (ARCH_GATED)")
        elif cap > 0 and k4 and k4b:
            dec = _v(layer, "decode", "moe_w4a16_decode", k4, HIP,
                     f"up to {cap} tokens (moe_w4a16_decode on for {env.arch}); {kern} above")
        elif cap == 0:
            dec = _v(layer, "decode", op, kern, HIP,
                     "moe_w4a16_decode token cap 0 (STRIX_MOE_W4_DECODE_MAX_TOKENS)")
    pre_kern, pre_why = kern, None
    if fmt == INT4 and env.gate("moe_w4a8") and ops.moe_w4a8_ok(max(PREFILL_ROWS), g.get("group_size") or 0, n13, k13):
        k8, w8 = env.explain("moe_gemm_w4a8", silu_mul=True, dtype="bf16", activation_dtype="int8", weight_dtype="uint8",
                             weight_bits=4, quant="wna16", group_size=g.get("group_size"), activation=act)
        if k8:
            pre_kern, pre_why = k8, f"from {_moe_snapshot(env)['w4a8_min']} tokens (moe_w4a8 on for {env.arch}); {kern} below"
    elif fmt == INT4:
        pre_why = None if env.gate("moe_w4a8") else f"moe_w4a8 off for {env.arch} (ARCH_GATED)"
    if first is None or first > max(PREFILL_ROWS):
        return [dec, _v(layer, "prefill", op, None, VLLM, f"below the measured floor at {max(PREFILL_ROWS)} tokens: {stock}")]
    return [dec, _v(layer, "prefill", op if pre_kern == kern else "moe_w4a8", pre_kern, HIP, pre_why)]


def _raon_moe(layer: Layer, env: _Env) -> list[Verdict]:
    """Raon-1-mini's routed experts: raon1_mini.moe_forward (the raon1_moe
    swap of Raon1MiniMoE.forward)."""
    if env.disabled("raon1_moe"):
        return [_off(layer, "raon1_moe", VLLM, "the fork's W8A16 grouped GEMM (Triton)")]
    if env.disabled("raon1_route"):
        dec = _v(layer, "decode", "raon1_moe", None, HIP,
                 "raon1_route off: the fork's routing and layout on raon1_prefill")
    else:
        dec = _v(layer, "decode", "raon1_moe_sweep", "raon_moe_decode", HIP,
                 "raon1_route + raon_moe_decode sweep up to 64 tokens (raon_moe_mxfp8_decode fallback)")
    if env.disabled("raon1_moe_prefill"):
        pre = _v(layer, "prefill", "raon1_moe", None, VLLM,
                 "raon1_moe_prefill off: the fork's W8A16 grouped GEMM")
    else:
        pre = _v(layer, "prefill", "raon1_moe_prefill", "raon_moe_mxfp8_wmma", HIP,
                 "the fork's routing and layout, then raon_moe_mxfp8_wmma (w13 + SiTU into fp16, w2); "
                 "exact while every e8m0 scale byte is in 105..134 (checked at run time)")
    return [dec, pre]


def _inkling_moe(layer: Layer, env: _Env, n13: int, k13: int, n2: int, k2: int) -> list[Verdict]:
    op = "inkling2_moe"
    if env.disabled(op):
        return [_v(layer, "any", op, None, NONE, "inkling2_moe disabled: the checkpoint does not load without it")]
    nv = layer.fmt == NVFP4
    geo = dict(dtype="bf16", weight_dtype="uint8" if nv else "fp8_e4m3", weight_bits=4 if nv else 8,
               quant="nvfp4" if nv else "mxfp8", group_size=16 if nv else 32, swiglu=True)
    bad = _moe_shape_gate(n13, k13, n2, k2, 64)
    pre_kern, pre_why = env.explain(op, tile_rows=128, **geo)
    if bad:
        pre_kern, pre_why = None, bad
    pre = _v(layer, "prefill", op, pre_kern, HIP if pre_kern else VLLM,
             pre_why if not pre_kern else (None if nv else "exact while every e8m0 scale byte is in 105..134 (checked at run time)"))
    if nv:
        hip_gemv = os.environ.get("STRIX_INKLING2_HIP_GEMV", "1") == "1"  # models/inkling2/moe.py:42
        dk, dw = env.explain(op, tile_rows=16, **geo)
        if dk and hip_gemv:
            # inkling2_moe.NVFP4_TILE_GEMV_MAX_CTAS: the HIP GEMV takes up to
            # 152 expert tiles; one tile per routed row while rows <= experts
            top_k, e = layer.geometry.get("top_k") or 1, layer.geometry.get("experts") or 0
            most = 152 // top_k if top_k * (152 // top_k) <= e else None
            dec = _v(layer, "decode", op, dk, HIP, "tiles of <= 16 rows (inkling2_moe._hip_gemv_ok)"
                     + (f", up to 152 expert tiles: {most} tokens at top_k {top_k}, the Triton bmm above"
                        if most is not None and most < 16 else ""))
        else:
            dec = _v(layer, "decode", op, None, TRITON, dw or "STRIX_INKLING2_HIP_GEMV=0: the plugin's Triton NVFP4 GEMV")
    else:
        # inkling2_moe._gemv_launch: the Triton GEMV needs K % 128 (w13 K =
        # hidden, w2 K = intermediate); otherwise the Triton grouped bmm.
        slow = [f"{name} K={k}" for name, k in (("w13", k13), ("w2", k2)) if k % 128]
        dec = _v(layer, "decode", op, None, TRITON,
                 "decode tiles: the plugin's Triton MXFP8 GEMV (inkling2_moe.gemm_mxfp8)"
                 + (f"; {', '.join(slow)} not % 128: Triton _mxfp8_bmm_bf16_kernel instead" if slow else ""))
    if not any("Inkling2" in a for a in env.archs):
        hook = (f"the kernels fit, but the plugin installs inkling2_moe only over Inkling2MoE.forward: "
                f"a {env.arch} port must call models/inkling2/moe.py moe_forward (stacked, interleaved w13)")
        dec.reason, pre.reason = _cat(dec.reason, hook), _cat(pre.reason, hook)
    return [dec, pre]


# --------------------------------------------------------------- attention


class _Kernels:
    """What strix_vllm.attn.layer_kernels returns, for a CPU process."""

    def __init__(self, prefill: bool, verify: frozenset, decode: frozenset):
        self.prefill, self.verify, self.decode = prefill, verify, decode


def _layer_kernels(env: _Env, hd: int, gqa: int, sinks: bool, window: bool) -> Any:
    """strix_vllm.attn.layer_kernels when strix is loaded; otherwise the same
    query on the kernel table (attn.py:80-102), since layer_kernels imports
    strix and with it the HIP library."""
    attn = env.mod("attn")
    if "strix" in sys.modules:
        return attn.layer_kernels(hd, gqa, sinks=sinks, window=window)

    def built(op: str, **where: Any) -> bool:
        return (hd, gqa) in env.reg.geometries(op, "head_dim", "gqa", sinks=sinks, window=window, **where)

    kvs = ("bf16", "int8")
    dec = () if env.disabled("attn_decode") else kvs
    return _Kernels(
        built("attn_prefill"),
        frozenset(kv for kv in kvs if built("attn_prefill", split_kv=True, kv_dtype=kv)),
        frozenset(kv for kv in dec if built("attn_decode", kv_dtype=kv)),
    )


def _attn_fallback(env: _Env) -> tuple[str, str]:
    if env.disabled("attn_decode"):
        return VLLM, "vLLM's Triton unified_attention"
    return TRITON, "the fork's gfx1151 Triton unified_attention (strix_vllm/triton_unified_attention.py)"


def _kv_note(have: frozenset) -> str | None:
    if have == frozenset({"bf16", "int8"}):
        return None
    if DEFAULT_KV in have:
        return "int8 KV only; bf16 KV runs Triton"
    return "bf16 KV only; int8 KV runs Triton"


def _attn(layer: Layer, env: _Env) -> list[Verdict]:
    g = layer.geometry
    hd, gqa = g.get("head_dim"), g.get("gqa")
    if not hd or not gqa:
        return [_v(layer, "any", None, None, NONE, "head_dim / GQA unknown")]
    sinks, window, causal = bool(g.get("sinks")), g.get("window") is not None, g.get("causal", True)
    if env.disabled("attn_prefill"):
        b, what = _attn_fallback(env)
        return [_off(layer, "attn_prefill", b, what)]
    a = env.mod("attn")
    ks = _layer_kernels(env, hd, gqa, sinks, window)
    fb, fb_what = _attn_fallback(env)
    shape = f"head_dim={hd} gqa={gqa}" + (" sinks" if sinks else "") + (" window" if window else "")
    if not causal:
        if DEFAULT_KV in ks.verify or ks.verify:
            kern, _ = env.explain("attn_prefill", head_dim=hd, gqa=gqa, dtype="bf16", kv_dtype=DEFAULT_KV if DEFAULT_KV in ks.verify else "bf16",
                                  split_kv=True, window=window, causal=False, sinks=sinks)
            return [_v(layer, "any", "attn_prefill", kern, HIP,
                       _cat("draft block (non-causal): the split-KV verify kernel, "
                            f"2-{a.VERIFY_MAX_QUERY} queries per sequence", _kv_note(ks.verify)))]
        _, why = env.explain("attn_prefill", head_dim=hd, gqa=gqa, dtype="bf16", kv_dtype=DEFAULT_KV, split_kv=True,
                             window=window, causal=False, sinks=sinks)
        return [_v(layer, "any", "attn_prefill", None, fb,
                   f"{shape}: no split-KV row ({why}; built: {env.attn_geometries('attn_prefill', split_kv=True)}): {fb_what}")]
    verify = (f"verify batches (2-{a.VERIFY_MAX_QUERY} queries): split-KV attn_prefill" + (f", {_kv_note(ks.verify)}" if _kv_note(ks.verify) else "")
              if ks.verify else f"verify batches: {fb_what}")
    if ks.decode:
        kern, _ = env.explain("attn_decode", head_dim=hd, gqa=gqa, queries=1, dtype="bf16",
                              kv_dtype=DEFAULT_KV if DEFAULT_KV in ks.decode else "bf16", window=window, sinks=sinks)
        dec = _v(layer, "decode", "attn_decode", kern, HIP if DEFAULT_KV in ks.decode else fb, _cat(_kv_note(ks.decode), verify))
    else:
        _, why = env.explain("attn_decode", head_dim=hd, gqa=gqa, queries=1, dtype="bf16", kv_dtype=DEFAULT_KV,
                             window=window, sinks=sinks)
        dec = _v(layer, "decode", "attn_decode", None, fb,
                 _cat(f"{shape}: {why} (built: {env.attn_geometries('attn_decode')}): {fb_what}", verify))
    # The prefill launch is the same kernel as the split-KV rows; the table
    # marks those rows split_kv=True, so the query asks for them.
    if ks.prefill:
        kern, _ = env.explain("attn_prefill", head_dim=hd, gqa=gqa, dtype="bf16", kv_dtype=DEFAULT_KV, split_kv=True,
                              window=window, causal=True, sinks=sinks)
        kern = kern or "attn_prefill_bf16"
        pre = _v(layer, "prefill", "attn_prefill", kern, HIP, f"batches of >= {a.PREFILL_MIN_QUERY} queries")
    else:
        _, why = env.explain("attn_prefill", head_dim=hd, gqa=gqa, dtype="bf16", kv_dtype=DEFAULT_KV, split_kv=True,
                             window=window, causal=True, sinks=sinks)
        pre = _v(layer, "prefill", "attn_prefill", None, fb,
                 f"{shape}: {why} (built: {env.attn_geometries('attn_prefill')}): {fb_what}")
    return [dec, pre]


def _qsa(layer: Layer, env: _Env) -> list[Verdict]:
    g = layer.geometry
    q = env.mod("models.qwen4.exp")
    hd, gqa, kv = g.get("head_dim"), g.get("gqa"), g.get("num_kv_heads")
    idx_kern, idx_why = env.explain("qsa_indexer_bf16", indexer_heads=g.get("indexer_heads"),
                                    indexer_head_dim=g.get("indexer_head_dim"), dtype="bf16", requests=1, rows_min=q._IDX_MIN_ROWS)
    if env.disabled("qsa_decode"):
        dec = _off(layer, "qsa_decode", VLLM, "vLLM's Triton QSA kernel")
        dec.regime = "decode"
    else:
        kern, why = env.explain("qsa_decode", head_dim=hd, gqa=gqa, kv_heads=kv, kv_dtype="fp8_e4m3", rows_max=q._MIN_ROWS - 1)
        dec = _v(layer, "decode", "qsa_decode", kern, HIP if kern else VLLM,
                 why or f"fp8 KV cache (< {q._MIN_ROWS} rows); bf16 / int8 KV decode and the indexer keep vLLM's Triton kernels")
    if env.disabled("qsa_rows"):
        pre = _off(layer, "qsa_rows", VLLM, "vLLM's Triton QSA kernel")
        pre.regime = "prefill"
        return [dec, pre]
    rows, why_r = env.explain("qsa_rows", head_dim=hd, gqa=gqa, dtype="bf16", rows_min=q._BF16_MIN_ROWS)
    union, _ = env.explain("qsa_union_attn_bf16", head_dim=hd, gqa=gqa, dtype="bf16", requests=1,
                           rows_min=q._MIN_ROWS, max_position=q._UNION_MAX_TOKENS)
    indexer = (f"indexer: {idx_kern} (one request, >= {q._IDX_MIN_ROWS} rows)" if idx_kern and not env.disabled("qsa_indexer")
               else f"indexer: vLLM's Triton kernel ({idx_why or 'qsa_indexer disabled'})")
    pre = _v(layer, "prefill", "qsa_rows", union or rows, HIP if (union or rows) else VLLM,
             _cat(why_r if not rows else f"{union} for one request of <= {q._UNION_MAX_TOKENS} tokens, {rows} otherwise"
                  if union else None, indexer))
    return [dec, pre]


# --------------------------------------------------------------------- Mamba2


def _mamba(layer: Layer, env: _Env) -> list[Verdict]:
    g = layer.geometry
    if env is None or not env.ready:
        return [_v(layer, "any", "mamba_ssd", None, NONE, "plugin/registry unavailable")]
    cascade_active = any(
        p.name == "cascade" for p in env.sv.plugins_for_architectures(env.archs)
    )
    if not cascade_active:
        why = "Mamba2 HIP hooks are registered by the cascade plugin (NemotronHForCausalLM) only; vLLM Triton"
        return [
            _v(layer, "decode", "mamba_ssd", None, VLLM, why),
            _v(layer, "prefill", "mamba_ssd", None, VLLM, why),
        ]
    tc = env.inv.text_config
    dstate = g.get("state_size") or 0
    chunk_size = tc.get("chunk_size") or 128
    conv_w = g.get("conv_width") or 0
    conv_ch = g.get("conv_channels") or 0
    conv_ok = not env.disabled("mamba_conv") and 2 <= conv_w <= 4 and conv_ch % 8 == 0
    ssd_ok = not env.disabled("mamba_ssd") and 0 < dstate <= 128 and 0 < chunk_size <= 128
    conv_note = (
        "conv on causal_conv1d_update_bf16 / gdn_causal_conv1d_w4_bf16"
        if conv_ok
        else ("mamba_conv disabled" if env.disabled("mamba_conv") else f"conv width={conv_w} ch={conv_ch} -> Triton")
    )
    if not ssd_ok:
        why = "mamba_ssd disabled" if env.disabled("mamba_ssd") else f"dstate={dstate} chunk_size={chunk_size} (>128) -> Triton"
        return [
            _v(layer, "decode", "mamba_ssd", None, VLLM, f"{why}; {conv_note}"),
            _v(layer, "prefill", "mamba_ssd", None, VLLM, f"{why}; {conv_note}"),
        ]
    return [
        _v(layer, "decode", "mamba_ssd", "mamba_selective_scan_update", HIP, conv_note),
        _v(layer, "prefill", "mamba_ssd", "mamba_chunk_scan", HIP,
           f"cumsum/bmm/chunk_state/state_passing/chunk_scan; {conv_note}"),
    ]


# --------------------------------------------------------------------- GDN


def _gdn(layer: Layer, env: _Env) -> list[Verdict]:
    g = layer.geometry
    dk, dv, nk, nv, width = g.get("head_dim"), g.get("head_v_dim"), g.get("num_k_heads"), g.get("num_v_heads"), g.get("conv_width")
    tc = env.inv.text_config
    gate_act = tc.get("output_gate_type") or "silu"
    state = "fp32" if str(tc.get("mamba_ssm_dtype", "float32")) in ("float32", "fp32") else "bf16"
    norm, why_n = env.explain("rms_norm_gated", hidden=dv, dtype="bf16", weight_dtype="bf16", group_size=None,
                              norm_before_gate=True, activation=gate_act)
    norm_s = "rms_norm_gated off" if env.disabled("rms_norm_gated") else (f"gated norm on {norm}" if norm else f"gated norm: {why_n}")
    mtp_act = "silu" if gate_act in ("silu", "swish") else gate_act
    mtp, why_m = env.explain("gdn_mtp", head_k=dk, head_v=dv, dtype="bf16", output_gate_activation=mtp_act)
    ratio = nv // nk if nk and nv and nv % nk == 0 else 0
    rec, why_r = env.explain("gdn_recoverssm", head_k=dk, head_v=dv, dtype="bf16", spec_query_len=8)
    if rec and not (1 <= ratio <= 4 or ratio == 8):  # gdn.py:208-214
        rec, why_r = None, f"HV/H = {nv}/{nk}, needs 1-4 or 8"
    spec = (f"MTP verify on {mtp}" if mtp and not env.disabled("gdn_mtp") else f"MTP verify: {why_m or 'gdn_mtp off'}") + "; " + (
        f"ReplaySSM verify on {rec}" if rec and not env.disabled("gdn_recoverssm") else f"ReplaySSM verify: Triton ({why_r or 'gdn_recoverssm off'})")
    dec_k, why_d = env.explain("gdn_decode", head_k=dk, head_v=dv, dtype="bf16", state_dtype=state)
    dec_on = bool(dec_k) and not env.disabled("gdn_decode")
    dec_s = (
        f"one-token decode on {dec_k}"
        if dec_on
        else f"one-token decode: vLLM Triton ({why_d or 'gdn_decode off'})"
    )
    dec = _v(
        layer, "decode", "gdn_decode" if dec_on else None, dec_k if dec_on else None,
        HIP if dec_on else VLLM, f"{dec_s}; {norm_s}; {spec}",
    )
    if env.disabled("gdn_chunk"):
        pre = _off(layer, "gdn_chunk", VLLM, "vLLM's chunked GDN (HIP or FLA Triton)")
        pre.regime = "prefill"
        return [dec, pre]
    chunk, why_c = env.explain("gdn_chunk", head_k=dk, head_v=dv, chunk=64, dtype="bf16", l2norm_in_kernel=False, state_dtype=state)
    conv, why_cv = env.explain("gdn_conv", dtype="bf16", width=width, activation="silu", pad_slot_id=-1, null_block_id=0)
    post, why_p = env.explain("gdn_post_conv", head_k=dk, head_v=dv, dtype="bf16", l2norm=True, g_exp=False)
    conv_s = "gdn_conv off" if env.disabled("gdn_conv") else f"conv {conv or why_cv}, post-conv {post or why_p}"
    pre = _v(layer, "prefill", "gdn_chunk", chunk, HIP if chunk else VLLM,
             _cat(None if chunk else f"{why_c}: vLLM's chunked GDN", f"{conv_s}; {norm_s}"))
    return [dec, pre]


# ------------------------------------------------- KDA, MLA, mHC (Raon-1-mini)


def _kda(layer: Layer, env: _Env) -> list[Verdict]:
    """Kimi delta attention: the GDN kernels that fit as they are (conv, the
    gated norm) and the ones that need a per-key-channel decay variant
    (post-conv, decode, chunk, verify)."""
    g = layer.geometry
    dv, width = g.get("head_v_dim"), g.get("conv_width")
    conv, why_cv = env.explain("gdn_conv", dtype="bf16", width=width, activation="silu", pad_slot_id=-1, null_block_id=0)
    norm, why_n = env.explain("rms_norm_gated", hidden=dv, dtype="bf16", weight_dtype="bf16", group_size=None,
                              norm_before_gate=True, activation="sigmoid")
    conv_s = f"q / k / v conv on {conv} (as is, one launch over the three bands)" if conv else f"conv: {why_cv}"
    norm_s = (f"gated norm on {norm} (sigmoid gate; reached only through RMSNormGated, not Kimi's FusedRMSNormGated)"
              if norm and not env.disabled("rms_norm_gated") else f"gated norm: {why_n or 'rms_norm_gated off'}")
    decay = "per-key-channel decay: gdn_post_conv / gdn_chunk / gdn_decode_mtp / gdn_recoverssm take a scalar g per head"
    dk = g.get("head_dim")
    vscale = not env.disabled("raon1_rda_vscale")
    wg = ""
    if g.get("write_gate"):
        wg = ("; RDA write gate: the scale by rda_value_scale (Triton, raon1_rda_vscale), folded into the "
              "recurrence's v" if vscale else "; RDA write gate: the fork's torch ops (raon1_rda_vscale off)")
    kd, why_kd = env.explain("raon1_kda_decode", head_dim=dk, dtype="bf16", state_dtype="fp32",
                             tokens_per_request=1)
    if kd and not env.disabled("raon1_kda_decode") and g.get("gate_lower_bound") is not None:
        dec = _v(layer, "decode", "raon1_kda_decode", kd, HIP,
                 f"decode and verify: vLLM's causal_conv1d_update, then {kd} (per-key-channel decay, the v scale "
                 f"folded in, up to 8 positions per request){wg}; {norm_s}")
    else:
        why = (why_kd or ("raon1_kda_decode off" if env.disabled("raon1_kda_decode") else "no lower bound"))
        dec = _v(layer, "decode", None, None, TRITON,
                 f"decode: Kimi's Triton causal_conv1d_update + fused_recurrent_kda_packed_decode ({why}; "
                 f"{decay}){wg}; {norm_s}")
    chunk, why_ch = env.explain("kda_chunk", head_k=dk, head_v=dv or dk, chunk=64, dtype="bf16",
                                l2norm_in_kernel=True, lower_bound=g.get("gate_lower_bound") is not None,
                                state_dtype="fp32")  # fmt: skip
    if chunk and not env.disabled("kda_chunk"):
        pre = _v(layer, "prefill", "kda_chunk", chunk, HIP,
                 f"chunk KDA with the gate, l2 norm and checkpoint fused (models/raon1/prefill.py){wg}; "
                 f"{conv_s}; {norm_s}")  # fmt: skip
        return [dec, pre]
    why = "kda_chunk off" if chunk else why_ch
    pre = _v(layer, "prefill", None, None, TRITON,
             f"prefill: Kimi's Triton chunk_kda ({why}; the fused HIP chunk is gfx942/950 only){wg}; {conv_s}; {norm_s}")
    return [dec, pre]


def _mla(layer: Layer, env: _Env) -> list[Verdict]:
    """MLA: absorbed MQA decode over the latent cache, per-head prefill."""
    g = layer.geometry
    heads, latent, kvr = g.get("num_heads"), g.get("latent_dim"), g.get("kv_lora_rank")
    qk = (g.get("qk_nope_head_dim") or 0) + (g.get("qk_rope_head_dim") or 0)
    vd = g.get("v_head_dim")
    mla_k, mla_why = env.explain("mla_decode", latent_dim=kvr, rope_dim=g.get("qk_rope_head_dim"), dtype="bf16",
                                 kv_dtype="bf16", query_len=1)
    if mla_k and env.disabled("mla_decode"):
        mla_k, mla_why = None, "mla_decode off"
    if mla_k:
        dec = _v(layer, "decode", "mla_decode", mla_k, HIP,
                 f"absorbed MQA (K {latent}, V = its first {kvr} channels, {heads} heads on one latent head) for "
                 "decode and causal verify rows: TritonMLAImpl.forward_mqa of the Raon1MiniMLA impls on "
                 f"{mla_k} (models/raon1/decode.py); W_UK absorption and W_UV up-projection stay vLLM's")
    else:
        dec_k, dec_why = env.explain("attn_decode", head_dim=latent, gqa=heads, queries=1, dtype="bf16",
                                     kv_dtype="bf16", window=False, sinks=False)
        dec = _v(layer, "decode", "attn_decode", dec_k, HIP if dec_k else VLLM,
                 None if dec_k else
                 f"absorbed MQA (K {latent}, V = its first {kvr} channels, {heads} heads on one latent head): "
                 f"mla_decode: {mla_why}; {dec_why}; vLLM's TRITON_MLA decode_attention_fwd. Nearest strix "
                 "kernel: attn_decode head 512 GQA 8")
    pre_k, pre_why = env.explain("mla_prefill", qk_head_dim=qk, v_head_dim=vd, gqa=1, dtype="bf16", causal=True,
                                 paged=False)  # fmt: skip
    if pre_k and env.disabled("mla_prefill"):
        pre_k, pre_why = None, "mla_prefill off"
    pre = _v(layer, "prefill", "mla_prefill", pre_k, HIP if pre_k else VLLM,
             "the fork's Triton MLA prefill backend's kernel (new tokens and context chunks); the context gather, "
             "kv_b_proj and the merge stay vLLM's" if pre_k else
             f"per-head MHA (K {qk}, V {vd}, {heads} heads): {pre_why}; the fork's Triton MLA prefill backend")
    return [dec, pre]


def _mhc(layer: Layer, env: _Env) -> list[Verdict]:
    g = layer.geometry
    n, c = g.get("streams"), g.get("hidden") or 0
    if env.disabled("mhc"):
        return [_off(layer, "mhc", VLLM, "the fork's torch RaonMHC (~10 ops per site)")]
    if not any("Raon1Mini" in a for a in env.archs):
        return [_v(layer, "any", "mhc", None, VLLM,
                   f"the plugin installs mhc only over Raon1MiniModel.forward; a {env.arch} port runs its own")]
    if n != 4 or c % 256 or c > 4096:
        return [_v(layer, "any", "mhc", None, VLLM, f"{n} streams x {c}: mhc_*_bf16 take 4 streams, C % 256, C <= 4096")]
    return [
        _v(layer, "decode", "mhc", "mhc_post_pre_bf16", HIP,
           "one launch per site boundary (mix + the next site's route, aggregate, RMSNorm) up to 64 tokens"),
        _v(layer, "prefill", "mhc", "mhc_post_pre_bf16", HIP,
           "the one-pass token kernel (streams read and written once) above 64 tokens"),
    ]


# ----------------------------------------------------------------- Inkling


def _inkling(layer: Layer, env: _Env) -> list[Verdict]:
    g = layer.geometry
    role = layer.role
    if role.endswith("rel_attn"):
        ink = env.mod("models.inkling2.model")
        window = g.get("window") is not None
        hd, gqa = g.get("head_dim"), g.get("gqa")
        out = []
        if env.disabled("inkling2_rel_decode"):
            out.append(_v(layer, "decode", "inkling2_rel_decode", None, VLLM, "inkling2_rel_decode off: the port's Triton decode"))
        else:
            k, why = env.explain("inkling2_rel_decode", head_dim=hd, gqa=gqa, queries=1, dtype="bf16", kv_dtype=DEFAULT_KV,
                                 window=window, causal=True)
            out.append(_v(layer, "decode", "inkling2_rel_decode", k, HIP if k else VLLM, why or "decode and verify (<= 16 queries)"))
        if env.disabled("inkling2_attention"):
            out.append(_v(layer, "prefill", "inkling2_attention", None, VLLM, "inkling2_attention off: the port's Triton attention"))
        else:
            k, why = env.explain("inkling2_attention", head_dim=hd, gqa=gqa, dtype="bf16", kv_dtype=DEFAULT_KV, window=window,
                                 causal=True, q_tiles=ink._REL_Q_TILES_WINDOW if window else ink._REL_Q_TILES_FULL,
                                 block_n=ink._REL_BLOCK_N)
            out.append(_v(layer, "prefill", "inkling2_attention", k, HIP if k else VLLM,
                          why or f"KV page % {ink._REL_BLOCK_N} == 0"))
        return out
    if role.startswith("kv_conv"):
        if env.disabled("inkling2_kv_conv"):
            return [_off(layer, "inkling2_kv_conv", VLLM, "the port's Triton prologue (bf16 KV only)")]
        k, why = env.explain("inkling2_kv_conv", head_dim=g.get("head_dim"), conv_width=g.get("conv_width"), dtype="bf16",
                             kv_dtype=DEFAULT_KV)
        return [
            _v(layer, "decode", "inkling2_kv_conv", k, HIP if k else VLLM,
               why or "every batch of an int8 KV cache; bf16 KV decode runs the port's Triton prologue"),
            _v(layer, "prefill", "inkling2_kv_conv", k, HIP if k else VLLM, why or "prefill batches >= 2048 tokens"),
        ]
    if role == "loop_controllers":
        rank, hidden = g.get("rank") or 0, g.get("hidden") or 0
        if env.disabled("inkling2_loop"):
            return [_off(layer, "inkling2_loop", HIP, "HIP unfused blend")]
        if not (16 <= rank <= 128 and hidden % 64 == 0):
            return [_v(layer, "any", "inkling2_loop", None, VLLM, f"rank {rank} / hidden {hidden}: needs rank 16-128, hidden % 64")]
        return [
            _v(layer, "decode", "inkling2_loop", "inkling_loop_split / blend", HIP,
               "HIP controllers (split 1-4, blend 5-64 tokens)"),
            _v(layer, "prefill", "inkling2_loop", "inkling_loop_big / HIP unfused", HIP,
               "HIP unfused (65-192 tokens) and inkling_loop_big (193+ tokens)"),
        ]
    return [_v(layer, "any", None, None, VLLM, f"no strix op for Inkling {role}")]


# ------------------------------------------------------------------- other


def _norm(layer: Layer, env: _Env) -> list[Verdict]:
    if layer.key.endswith("hc_norm") and env.inv.by_family(QSA):
        q = env.mod("models.qwen4.exp")
        if not env.disabled("hc_combine_norm"):
            hip = not env.disabled("hc_combine_norm_hip")
            return [
                _v(layer, "decode", None, None, VLLM, f"hc_combine_norm takes >= {q._HC_MIN_ROWS} rows only"),
                _v(layer, "prefill", "hc_combine_norm", "hc_combine_norm_bf16" if hip else None,
                   HIP if hip else VLLM,
                   f"{'HIP hc_combine_norm_bf16' if hip else 'vLLM hc._hc_combine_norm (HIP disabled)'}, >= {q._HC_MIN_ROWS} rows"),
            ]
    return [_v(layer, "any", None, None, VLLM, "norms and scalars stay on vLLM (the GDN gated norm is in the GDN row)")]


def _cat(*parts: str | None) -> str | None:
    s = "; ".join(p for p in parts if p)
    return s or None


_FAMILY = {LINEAR: _linear, MOE: _moe, ATTN: _attn, QSA: _qsa, GDN: _gdn, MAMBA: _mamba, INKLING: _inkling, NORM: _norm,
           KDA: _kda, MLA: _mla, MHC: _mhc}


def verdicts(inv: Inventory) -> list[Verdict]:
    """One or two Verdicts per layer of `inv` (regime "decode" / "prefill",
    or one "any")."""
    env = _Env(inv)
    out: list[Verdict] = []
    for layer in inv.layers:
        if layer.family == UNCLASSIFIED:
            out.append(_v(layer, "any", None, None, NONE, layer.note or "unclassified tensor"))
            continue
        if layer.family == EMBED:
            out.append(_v(layer, "any", None, None, VLLM, "embedding gather"))
            continue
        if layer.family == CONV:
            out.append(_v(layer, "any", None, None, VLLM, f"no strix op for short convolutions ({layer.role})"))
            continue
        fn = _FAMILY.get(layer.family)
        if fn is None:
            out.append(_v(layer, "any", None, None, NONE, f"no coverage rule for family {layer.family}"))
            continue
        if not env.ready:
            out.append(_v(layer, "any", None, None, NONE, env.why))
            continue
        if env.disabled("all"):
            out.append(_v(layer, "any", None, None, VLLM, "STRIX_DISABLE=all"))
            continue
        try:
            out.extend(fn(layer, env))
        except _Missing as e:
            out.append(_v(layer, "any", None, None, NONE, str(e)))
    return out


# --------------------------------------------------------- architecture notes


def _vllm_known(arch: str) -> str | None:
    """Whether vLLM's model table lists `arch`, read from the source of
    vllm/model_executor/models/registry.py (vLLM is not imported); None when
    vLLM is not installed."""
    try:
        spec = importlib.util.find_spec("vllm")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    f = Path(spec.origin).parent / "model_executor" / "models" / "registry.py"
    try:
        tree = ast.parse(f.read_text())
    except (OSError, SyntaxError):
        return None
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Dict):
            names.update(k.value for k in node.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str))
    if arch in names:
        return f"vLLM's model registry lists {arch}"
    return f"{arch} is not in vLLM's model table ({f}); it can only load if a plugin or the fork registers it at run time"


def arch_notes(inv: Inventory) -> list[str]:
    """Plugin facts that depend on the architecture: ARCH_GATED swaps on or
    off, FP16-unsafe lists, and whether vLLM knows architectures[0]."""
    notes: list[str] = []
    arch = inv.architectures[0] if inv.architectures else None
    if arch is None:
        return ["config.json names no architecture"]
    sv, _ = _load_plugin()
    if sv is not None:
        env_on = sv._env_names("STRIX_ENABLE")
        for op, archs in sv.ARCH_GATED.items():
            on = not sv.disabled(op) and (op in env_on or any(a in archs for a in inv.architectures))
            how = "STRIX_DISABLE" if sv.disabled(op) else ("STRIX_ENABLE" if op in env_on else "ARCH_GATED")
            notes.append(f"{op} {'on' if on else 'off'} for {arch} ({how})")
        if any(a in sv.FP16_ACT_UNSAFE for a in inv.architectures):
            notes.append(f"{arch} is FP16_ACT_UNSAFE: fp8_wmma_gemm_raw / moe_gemm_fp8_raw are off, the bf16-activation kernels run")
        if any(a in sv.FP16_INTER_UNSAFE for a in inv.architectures):
            notes.append(f"{arch} is FP16_INTER_UNSAFE: the FP8 expert w2 GEMM takes the bf16-activation kernel")
    known = _vllm_known(arch)
    if known:
        notes.append(known)
    return notes


def _main(argv: list[str]) -> int:
    from . import inventory

    for path in argv:
        inv = inventory.load(path)
        print(f"== {inv.model}")
        for n in arch_notes(inv):
            print(f"   arch: {n}")
        for v in verdicts(inv):
            print(f"   {v.regime:7s} {v.backend:9s} {str(v.kernel):28s} {v.layer_key}" + (f"  [{v.reason}]" if v.reason else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
