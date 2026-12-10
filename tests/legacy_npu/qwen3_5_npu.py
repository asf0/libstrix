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
"""

from __future__ import annotations

import os

import torch

from strix_vllm import disabled, npu
from strix_vllm import qwen4_exp_npu as shared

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
    last_rt = None  # the runtime of the last kick (runtime_switches)
    runtime_switches = 0  # kicks on another runtime than the kick before


def enabled() -> bool:
    """On where the NPU is usable (npu.unavailable() is None) or forced with
    STRIX_ENABLE=npu; STRIX_DISABLE=npu turns it off."""
    return not disabled("npu") and (npu.forced() or npu.unavailable() is None)


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.strix_vllm.qwen3_5_npu")


def _weight(layer) -> torch.Tensor | None:
    """The GDN layer's fused [qkvz | ba] projection weight, or None."""
    if getattr(layer, "layer_type", "") != "linear_attention":
        return None
    m = layer.linear_attn
    qkvz = getattr(m, "in_proj_qkvz", None)
    ba = getattr(m, "in_proj_ba", None)
    if qkvz is None or ba is None:
        return None
    if qkvz.weight.dtype != torch.bfloat16 or ba.weight.dtype != torch.bfloat16:
        return None
    w = torch.cat([qkvz.weight, ba.weight])
    if w.shape[1] != 2 * npu.K or w.shape[0] > npu.pitch(npu.GDN_IN):
        return None
    return w


def _open(model) -> list | None:
    """The runtime(s) holding both K halves of every GDN layer from 1."""
    if _State.runtimes is not None or _State.failed:
        return _State.runtimes
    log = _logger()
    try:
        why = npu.util_blocks()
        if why:
            raise RuntimeError(why)
        # Fused weights are built one layer at a time inside open_runtimes:
        # the runtimes open in vLLM's profile run, whose peak memory sizes the
        # KV cache, so every layer's fused copy at once would take that much KV.
        weights = {}
        for idx, layer in enumerate(model.layers):
            if idx != 0 and _weight(layer) is not None:
                weights[idx] = lambda layer=layer: _weight(layer)
        if not weights:
            raise RuntimeError("no bf16 GDN projection weights")
        runtimes = open_runtimes(weights)
        pinned = sum(rt.pinned_bytes for rt in runtimes)
        npu.reserve_for_kv_sizing(pinned)
        _State.layers = set(weights)
        _State.wake_layer = min(weights)
        _State.wake_x = torch.zeros((_SIZES[0], 2 * npu.K), dtype=torch.bfloat16, device="cuda")
        _State.runtimes = runtimes
        log.info(
            "libstrix: npu prefill on (Qwen3.5): %d GDN layers, two K halves on %s, two banks of <= %d rows, "
            "from %d tokens, %.2f GiB pinned", len(weights),
            "two runtimes" if len(runtimes) == 2 else "one runtime", _ROWS_MAX, _MIN_TOKENS, pinned / 2**30,
        )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        import traceback
        if os.environ.get("STRIX_NPU_DEBUG", "") not in ("", "0"):
            _logger().warning("libstrix: npu prefill off: %s\n%s", e, traceback.format_exc())
        else:
            _logger().warning("libstrix: npu prefill off: %s", e)
    return _State.runtimes


def open_runtimes(weights: dict, pci: str | None = None, half_runtimes: bool | None = None) -> list:
    """The runtimes of both K halves, `weights` = {layer index: [qkvz | ba] bf16
    [n, 2*K], or a function returning it}; the runtimes take one layer at a
    time. One runtime with four banks holding both halves (layer ids idx and
    _HALF1 + idx, each fused weight built once), or with `half_runtimes`
    (default STRIX_NPU_HALF_RUNTIMES) one runtime per half with two banks."""
    pci = pci or shared._pci()
    split = _HALF_RUNTIMES if half_runtimes is None else half_runtimes
    runtimes = []

    def entries(half: int):
        for idx, w in weights.items():
            w = w() if callable(w) else w
            yield idx, npu.GDN_IN, w[:, half * npu.K: (half + 1) * npu.K].contiguous()

    def both():
        for idx, w in weights.items():
            w = w() if callable(w) else w
            for half in (0, 1):
                yield idx + half * _HALF1, npu.GDN_IN, w[:, half * npu.K: (half + 1) * npu.K].contiguous()

    try:
        if split:
            for half in (0, 1):
                runtimes.append(npu.NpuRuntime.open(_ROWS_MAX, entries(half), pci, banks=2))
        else:
            runtimes.append(npu.NpuRuntime.open(_ROWS_MAX, both(), pci, banks=4))
        _State.layers = set(weights)
        _warm(_halves(runtimes))
    except BaseException:
        shared._close_quietly(*runtimes)
        raise
    return runtimes


def _halves(runtimes: list | None = None) -> tuple:
    """Per K half: (runtime, layer-id offset, bank stride, bank offset); the
    half's runtime bank for bank b is b * stride + offset."""
    rts = _State.runtimes if runtimes is None else runtimes
    if len(rts) == 1:
        return ((rts[0], 0, 2, 0), (rts[0], _HALF1, 2, 1))
    return ((rts[0], 0, 1, 0), (rts[1], 0, 1, 0))


def _warm(halves: tuple) -> None:
    """Runs every row-count program once on both banks of each half, so their
    hardware contexts exist before a request (a variant's first chain takes
    ~180 ms)."""
    first = min(_State.layers)
    for rt, off, stride, boff in halves:
        for rows in _SIZES:
            x = torch.zeros((rows, npu.K), dtype=torch.bfloat16, device="cuda")
            for b in range(2):
                bank = b * stride + boff
                seq = _kick_on(rt, first + off, x, bank)
                rt.wait(seq, bank)
                rt.retire(seq, bank)
        torch.cuda.synchronize()
        rt.check()


def _kick_on(rt, layer: int, x: torch.Tensor, bank: int) -> int:
    """rt.kick, counting kicks that go to another runtime than the last one."""
    if _State.last_rt is not None and _State.last_rt is not rt:
        _State.runtime_switches += 1
    _State.last_rt = rt
    return rt.kick(layer, npu.GDN_IN, x, bank)


def _rows(k: int) -> int:
    if _GPU_ONLY:
        return 0
    return max((r for r in _SIZES if r <= k), default=0)


def _split(n: int) -> int:
    """Bank A's token count: the split that covers the most rows on the NPU
    (both banks rounded to programs the NPU has), the more balanced one on
    ties. The served engine chunks prefill at sizes that do not halve
    cleanly (a 8,192-token budget chunks at 8,080); a plain half-split
    leaves one bank too big for its program and the other too small to hide
    its chain."""
    half = n // 2
    best_a, best_cov, best_bias = half, -1, n
    for a in range(_SIZES[0], n - _SIZES[0] + 1, 1024):
        cov = _rows(a) + _rows(n - a)
        bias = abs(a - half)
        if cov > best_cov or (cov == best_cov and bias < best_bias):
            best_a, best_cov, best_bias = a, cov, bias
    return best_a


def _kick(x: torch.Tensor, layer_idx: int, bank: int) -> tuple:
    """Two chains over x's K halves, each with its own per-row activation scale
    (kept per runtime bank until the retire); returns the two sequence
    numbers."""
    (ra, la, sa, oa), (rb, lb, sb, ob) = _halves()
    return (
        _kick_on(ra, layer_idx + la, x[:, : npu.K], bank * sa + oa),
        _kick_on(rb, layer_idx + lb, x[:, npu.K:], bank * sb + ob),
    )


def _assemble(ws: tuple, x: torch.Tensor, k: int, seqs: tuple, bank: int) -> tuple:
    """[in_proj_qkvz | in_proj_ba] for x: rows < k from the two NPU halves (half
    0's epilogue writes bf16, half 1's adds its fp32 values and rounds once), the
    rest computed by the GPU straight into the result."""
    m = x.shape[0]
    out = []
    for w in ws:
        full = torch.empty((m, w.shape[0]), dtype=x.dtype, device=x.device)
        if k < m:
            torch.mm(x[k:], w.t(), out=full[k:])
        out.append(full)
    dests, col = [], 0
    for full in out:
        dests.append((full[:k], col, full.shape[1]))
        col += full.shape[1]
    (ra, _, sa, oa), (rb, _, sb, ob) = _halves()
    ra.result_into(seqs[0], dests, bank * sa + oa)
    rb.result_into(seqs[1], dests, bank * sb + ob, accumulate=True)
    ra.retire(seqs[0], bank * sa + oa)
    rb.retire(seqs[1], bank * sb + ob)
    return tuple(out)


class _Given(torch.nn.Module):
    """Stand-in projection returning the tensors set for this call."""

    def __init__(self):
        super().__init__()
        self.out = None

    def forward(self, x):  # noqa: ARG002
        out, self.out = self.out, None
        assert out is not None, "NPU stand-in called without a projection"
        return out, None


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
    dense tail through the (optionally compiled) `_tail`."""
    hidden = _mixer(layer, normed, positions, given)
    if not _COMPILE:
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
    wake = _kick_on(rt_a, _State.wake_layer, _State.wake_x[:, : npu.K], 0)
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

    ctx = shared._bank_contexts(a, n)
    pos = [positions[..., sl] for sl in rows]
    state = [(h[rows[b]], None if r is None else r[rows[b]]) for b in (0, 1)]
    pre = [None, None]  # (normed input, residual, NPU seqs, NPU rows) per bank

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
            given = None if seqs is None else _assemble(
                (layer.linear_attn.in_proj_qkvz.weight, layer.linear_attn.in_proj_ba.weight),
                normed, k, seqs, b,
            )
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
    torch.cuda.current_stream().synchronize()
    for rt in _State.runtimes:
        try:
            rt.check()
        except RuntimeError as e:
            _State.failed = True
            _State.runtimes = None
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
        "runtime_switches": _State.runtime_switches,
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
    between = _State.runtime_switches - stats["runtime_switches"]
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
    for module in ("vllm.models.qwen3_5", "vllm.model_executor.models.qwen3_5"):
        try:
            qwen3_5 = importlib.import_module(module)
        except ImportError:
            continue
        if getattr(qwen3_5, "Qwen3_5Model", None) is None:
            continue
        for name in ("Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"):
            cls = getattr(qwen3_5, name, None)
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
