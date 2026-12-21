# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini prefill kernels against the strix-vllm fork's own (stock)
Triton kernels and an fp64 reference without the intermediate bf16 roundings:

- `mla_prefill` (`strix::mla_prefill_bf16`) against the fork's Triton MLA
  prefill (`triton_prefill.mla_prefill_attention`): new tokens (causal,
  varlen, tile edges) and context chunks (non-causal, q and k lengths apart,
  an empty key range), output and LSE, with q / k / v laid out as vLLM's MLA
  prefill hands them over (k = [k_nope | k_pe broadcast], v a view of kv_b's
  output);
- `kda_chunk` (`strix::kda_chunk_fwd_k128_v128_c64_bf16`) against the fork's
  `chunk_kda_with_fused_gate` (Kimi's Triton chunk KDA) and a token-serial
  fp64 recurrence (the checkpoint's `torch_recurrent_rda` math): outputs,
  final states, prefix-cache checkpoints, fp32 and bf16 states, the fused v
  scale, the register scan against the LDS scan (STRIX_KDA_SCAN=1), and the
  plugin's dispatch wrappers (`chunk_kda_with_fused_gate`, `chunk_rda`);
- `raon1_moe_prefill` (`strix::raon_moe_mxfp8_wmma`) against the Inkling path
  it replaces (`mxfp8_moe_wmma` for w13 + SiTU and w2: bitwise) and an fp32
  reference, on the fork's routing and layout at 64 / 128 / 256-row tiles.

Each prints max / mean abs and relative (norm) error of strix and stock
against the reference; strix must be no worse than stock (a 10 % margin for
the sum order). A_log / dt_bias come from the checkpoint at RAON_CHECKPOINT
(default /models/Raon-1-mini, or /mnt/8tb-usb/models/Raon-1-mini) when it is
there, else random values of their range.

    bench/container/run.sh python -m pytest tests/test_raon1_prefill.py -q -s

STRIX_MOE_PREFILL_LIB / STRIX_KDA_CHUNK_LIB = <side library from
bench/model/hot_hip_build.py> run the MoE / KDA tests on that library's
raon_moe_mxfp8_wmma / kda_chunk_fwd_k128_v128_c64_bf16 instead of the
built-in op (torch.ops.strix.<op> points at it for every test).
"""

from __future__ import annotations

import json
import os
import types
from pathlib import Path

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

HEADS = 40
MARGIN = 1.10
SIDE_LIBS = {
    "raon_moe_mxfp8_wmma": "STRIX_MOE_PREFILL_LIB",
    "raon_route_layout": "STRIX_RAON_ROUTE_LIB",
    "kda_chunk_fwd_k128_v128_c64_bf16": "STRIX_KDA_CHUNK_LIB",
}
_SIDE_OPS: dict[str, object] = {}


def _side_op(op: str):
    """The op of the side library named by SIDE_LIBS[op]'s variable (loaded
    once), or None."""
    lib = os.environ.get(SIDE_LIBS[op])
    if not lib:
        return None
    if op not in _SIDE_OPS:
        p = Path(lib).resolve()
        meta = json.loads(p.with_suffix(".so.json").read_text())
        assert meta["op"] == op, f"{lib} holds {meta['op']}, not {op}"
        torch.ops.load_library(str(p))
        _SIDE_OPS[op] = getattr(getattr(torch.ops, meta["namespace"]), op)
    return _SIDE_OPS[op]


_SENTINEL = object()


@pytest.fixture(autouse=True)
def _side_libs():
    swapped = []
    for op in SIDE_LIBS:
        side = _side_op(op)
        if side is not None:
            swapped.append((op, getattr(torch.ops.strix, op, _SENTINEL)))
            setattr(torch.ops.strix, op, side)
    yield
    for op, builtin in swapped:
        if builtin is _SENTINEL:
            delattr(torch.ops.strix, op)
        else:
            setattr(torch.ops.strix, op, builtin)
LOWER_BOUND = -5.0


def _errors(out: torch.Tensor, ref: torch.Tensor, mask=None) -> tuple[float, float, float]:
    out, ref = out.double(), ref.double()
    if mask is not None:
        out, ref = out[mask], ref[mask]
    d = (out - ref).abs()
    rel = float(d.norm() / ref.norm().clamp_min(1e-30))
    return float(d.max()), float(d.mean()), rel


def _report(name: str, rows: dict[str, tuple[float, float, float]]) -> None:
    print(f"\n{name}")
    print(f"  {'path':<8} {'max abs':>11} {'mean abs':>11} {'rel':>11}")
    for path, (mx, mean, rel) in rows.items():
        print(f"  {path:<8} {mx:11.4e} {mean:11.4e} {rel:11.4e}")


def _no_worse(strix_err, stock_err, what: str, floor: float = 1e-7) -> None:
    for i, label in ((1, "mean abs"), (2, "rel")):
        assert strix_err[i] <= stock_err[i] * MARGIN + floor, (
            f"{what}: strix {label} {strix_err[i]:.4e} > stock {stock_err[i]:.4e}"
        )


def _cu(lens: list[int]) -> torch.Tensor:
    return torch.tensor([0] + lens, device="cuda").cumsum(0).to(torch.int32)


# ------------------------------------------------------------- MLA prefill


def _fork_mla():
    from strix_vllm.models.raon1 import prefill as raon1_prefill
    from vllm.v1.attention.backends.mla.prefill import triton_prefill

    return raon1_prefill._FORK.get("mla", triton_prefill.mla_prefill_attention)


def _mla_inputs(tq: int, tk: int, seed: int):
    """q [Tq, H, 192]; k [Tk, H, 192] = [k_nope | k_pe] with k_pe shared by
    the heads; v [Tk, H, 128] a view of the kv_b output [Tk, H, 256]."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = (torch.randn(tq, HEADS, 192, device="cuda", generator=g) * 1.5).bfloat16()
    kv = torch.randn(tk, HEADS, 256, device="cuda", generator=g).bfloat16()
    k_pe = torch.randn(tk, 1, 64, device="cuda", generator=g).bfloat16()
    k = torch.empty(tk, HEADS, 192, device="cuda", dtype=torch.bfloat16)
    k[..., :128] = kv[..., :128]
    k[..., 128:] = k_pe
    return q, k, kv[..., 128:]


def _mla_reference(q, k, v, q_lens, k_lens, scale, causal):
    out = torch.zeros(q.shape[0], HEADS, 128, dtype=torch.float64, device="cuda")
    lse = torch.full((HEADS, q.shape[0]), float("-inf"), dtype=torch.float64, device="cuda")
    qs = ks = 0
    for ql, kl in zip(q_lens, k_lens):
        if ql and kl:
            qq = q[qs : qs + ql].double().transpose(0, 1)  # [H, ql, 192]
            kk = k[ks : ks + kl].double().transpose(0, 1)
            vv = v[ks : ks + kl].double().transpose(0, 1)
            s = qq @ kk.transpose(1, 2) * scale
            if causal:
                i = torch.arange(ql, device="cuda")[:, None]
                j = torch.arange(kl, device="cuda")[None, :]
                s = s.masked_fill(j > i + (kl - ql), float("-inf"))
            lse[:, qs : qs + ql] = torch.logsumexp(s, -1)
            out[qs : qs + ql] = (torch.softmax(s, -1) @ vv).transpose(0, 1)
        qs += ql
        ks += kl
    return out, lse


@pytest.mark.parametrize(
    "q_lens,k_lens,causal",
    [
        ([1, 77, 300, 1100], None, True),
        ([2048], None, True),
        ([129], None, True),
        ([5, 200, 640], [3000, 0, 129], False),
        ([2048], [4096], False),
        ([1, 16], [1, 31], False),
        # Several 16-tile scheduling groups, sequences across group edges.
        ([3000], None, True),
        ([1500, 700, 2100], None, True),
        ([2300, 1900], [5000, 2000], False),
    ],
)
def test_mla_prefill(q_lens, k_lens, causal):
    # The fp64 reference of the long cases peaks near the suite's per-process
    # GPU cap: start without blocks earlier tests left in the cache.
    torch.cuda.empty_cache()
    k_lens = q_lens if k_lens is None else k_lens
    q, k, v = _mla_inputs(sum(q_lens), sum(k_lens), seed=len(q_lens) + sum(q_lens))
    scale = 192**-0.5
    cu_q, cu_k = _cu(q_lens), _cu(k_lens)
    ref, ref_lse = _mla_reference(q, k, v, q_lens, k_lens, scale, causal)
    s_out, s_lse = strix.mla_prefill(q, k, v, cu_q, cu_k, scale, causal, True)
    t_out, t_lse = _fork_mla()(q, k, v, cu_q, cu_k, max(q_lens), scale, causal, True)
    # Rows with no key: output 0, LSE -inf, as the fork's kernel.
    finite = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(s_lse), finite)
    empty = ~finite.any(0)
    if empty.any():
        assert float(s_out[empty].abs().max()) == 0.0
    e_s, e_t = _errors(s_out, ref), _errors(t_out, ref)
    l_s, l_t = _errors(s_lse, ref_lse, finite), _errors(t_lse, ref_lse, finite)
    _report(f"MLA prefill q {q_lens} k {k_lens} causal {causal}: out", {"strix": e_s, "stock": e_t})
    _report("  lse", {"strix": l_s, "stock": l_t})
    _no_worse(e_s, e_t, "mla out", 1e-6)
    _no_worse(l_s, l_t, "mla lse", 1e-6)
    # The given `out` is written in place.
    out = torch.empty_like(s_out)
    r = strix.mla_prefill(q, k, v, cu_q, cu_k, scale, causal, False, out=out)
    assert r is out and torch.equal(out, s_out)


def test_mla_wrapper_falls_back():
    """The plugin's wrapper takes 192 / 128 bf16 and hands other shapes to the
    fork's kernel."""
    from strix_vllm.models.raon1 import prefill as raon1_prefill

    calls = []

    def fork(*args):
        calls.append(args)
        return "fork"

    mod = types.SimpleNamespace(mla_prefill_attention=fork)
    saved = dict(raon1_prefill._FORK)
    try:
        raon1_prefill._wrap_mla(mod)
        q, k, v = _mla_inputs(64, 64, seed=3)
        cu = _cu([64])
        o = mod.mla_prefill_attention(q, k, v, cu, cu, 64, 0.07, True, False)
        assert isinstance(o, torch.Tensor) and not calls
        qh = torch.randn(64, HEADS, 128, device="cuda").bfloat16()
        kh = torch.randn(64, HEADS, 128, device="cuda").bfloat16()
        assert mod.mla_prefill_attention(qh, kh, v, cu, cu, 64, 0.07, True, False) == "fork"
        assert mod.mla_prefill_attention(q.half(), k.half(), v.half(), cu, cu, 64, 0.07, True, False) == "fork"
    finally:
        raon1_prefill._FORK.clear()
        raon1_prefill._FORK.update(saved)


# ---------------------------------------------------------------- KDA chunk


def _checkpoint() -> Path | None:
    for p in (
        os.environ.get("RAON_CHECKPOINT"),
        "/models/Raon-1-mini",
        "/mnt/8tb-usb/models/Raon-1-mini",
    ):
        if p and (Path(p) / "model.safetensors.index.json").exists():
            return Path(p)
    return None


@pytest.fixture(scope="module")
def gate_params():
    """(A_log [H], dt_bias [H * 128]) fp32: RDA layer 10's, or random ones of
    their range (A_log -0.8..0.5, dt_bias around -5 with a 3 spread)."""
    ckpt = _checkpoint()
    if ckpt is not None:
        from safetensors import safe_open

        index = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
        out = []
        for n in ("A_log", "dt_bias"):
            name = f"model.layers.10.self_attn.{n}"
            with safe_open(str(ckpt / index[name]), framework="pt", device="cpu") as h:
                out.append(h.get_tensor(name).float().cuda())
        return tuple(out)
    g = torch.Generator(device="cuda").manual_seed(7)
    a_log = torch.rand(HEADS, device="cuda", generator=g) * 1.3 - 0.8
    dt_bias = torch.randn(HEADS * 128, device="cuda", generator=g) * 3 - 5
    return a_log, dt_bias


def _kda_inputs(tokens: int, seed: int):
    """q / k / v as column slices of one packed conv output [T, 3 * H * 128]
    (the fork's layout), raw_g [T, H, 128], raw_beta [T, H] a column slice."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    p = HEADS * 128
    conv = torch.nn.functional.silu(torch.randn(tokens, 3 * p, device="cuda", generator=g)).bfloat16()
    q, k, v = (conv[:, i * p : (i + 1) * p].view(tokens, HEADS, 128) for i in range(3))
    raw_g = torch.randn(tokens, HEADS, 128, device="cuda", generator=g).bfloat16()
    proj = torch.randn(tokens, 2 * HEADS + 8, device="cuda", generator=g).bfloat16()
    raw_beta = proj[:, :HEADS]
    raw_w = proj[:, HEADS : 2 * HEADS]
    return q, k, v, raw_g, raw_beta, raw_w


def _kda_reference(q, k, v, raw_g, raw_beta, a_log, dt_bias, init, lens, ckpt_offsets=None):
    """Token-serial fp64 recurrence; state [N, H, V, K]."""
    qd, kd, vd = q.double(), k.double(), v.double()
    qn = qd / torch.sqrt((qd * qd).sum(-1, keepdim=True) + 1e-6) * 128**-0.5
    kn = kd / torch.sqrt((kd * kd).sum(-1, keepdim=True) + 1e-6)
    a = torch.exp(a_log.double())[None, :, None]
    la = LOWER_BOUND * torch.sigmoid(a * (raw_g.double() + dt_bias.double().view(HEADS, 128)))
    beta = torch.sigmoid(raw_beta.double())
    out = torch.empty(q.shape[0], HEADS, 128, dtype=torch.float64, device="cuda")
    finals, ckpts = [], []
    t0 = 0
    for n, ln in enumerate(lens):
        s = init[n].double().clone()
        ck = None
        for t in range(t0, t0 + ln):
            if ckpt_offsets is not None and t - t0 == ckpt_offsets[n]:
                ck = s.clone()
            s = s * torch.exp(la[t]).unsqueeze(-2)
            err = vd[t] - torch.einsum("hvk,hk->hv", s, kn[t])
            s = s + beta[t][:, None, None] * torch.einsum("hv,hk->hvk", err, kn[t])
            out[t] = torch.einsum("hvk,hk->hv", s, qn[t])
        finals.append(s)
        ckpts.append(ck)
        t0 += ln
    return out, torch.stack(finals), ckpts


def _fork_kda():
    from strix_vllm.models.raon1 import prefill as raon1_prefill
    from vllm.models.kimi_k3.amd.ops.third_party.kda import chunk_kda_with_fused_gate

    return raon1_prefill._FORK.get("kda", chunk_kda_with_fused_gate)


@pytest.mark.parametrize(
    "lens,init_seqs,state_dtype,ckpt",
    [
        ([64], [], torch.float32, None),
        ([1, 63, 65, 200], [1, 3], torch.float32, None),
        ([2048], [0], torch.float32, [1024]),
        ([300, 129], [0, 1], torch.float32, [128, 64]),
        ([257, 70], [1], torch.bfloat16, [192, 0]),
    ],
)
def test_kda_chunk(gate_params, lens, init_seqs, state_dtype, ckpt):
    a_log, dt_bias = gate_params
    tokens, nseq = sum(lens), len(lens)
    q, k, v, raw_g, raw_beta, _ = _kda_inputs(tokens, seed=tokens)
    init = torch.zeros(nseq, HEADS, 128, 128, device="cuda")
    for n in init_seqs:
        init[n] = torch.randn(HEADS, 128, 128, device="cuda") * 0.05
    init = init.to(state_dtype)
    cu = _cu(lens)
    ck_off = None if ckpt is None else torch.tensor(ckpt, device="cuda", dtype=torch.int32)
    ref, ref_final, ref_ck = _kda_reference(
        q, k, v, raw_g, raw_beta, a_log, dt_bias, init.float(), lens, ckpt
    )

    def ck_buf():
        return None if ckpt is None else torch.full_like(init, 7.0)

    ck_s, ck_t = ck_buf(), ck_buf()
    o_s, f_s = strix.kda_chunk_fwd(
        q, k, v, raw_g, raw_beta, a_log, dt_bias, LOWER_BOUND, init, cu,
        checkpoint_state=ck_s, checkpoint_offsets=ck_off,
    )
    o_t, f_t = _fork_kda()(
        q[None], k[None], v[None], raw_g[None], raw_beta[None], a_log, dt_bias,
        initial_state=init, output_final_state=True, lower_bound=LOWER_BOUND,
        use_qk_l2norm_in_kernel=True, cu_seqlens=cu, checkpoint_state=ck_t,
        checkpoint_offsets=ck_off,
    )
    o_t = o_t[0]
    e_s, e_t = _errors(o_s, ref), _errors(o_t, ref)
    s_s, s_t = _errors(f_s, ref_final), _errors(f_t, ref_final)
    _report(f"KDA chunk {lens} init {init_seqs} {state_dtype}: out", {"strix": e_s, "stock": e_t})
    _report("  final state", {"strix": s_s, "stock": s_t})
    assert f_s.dtype == torch.float32 and f_s.shape == ref_final.shape
    _no_worse(e_s, e_t, "kda out", 1e-6)
    _no_worse(s_s, s_t, "kda final state", 1e-6)
    if ckpt is not None:
        for n, off in enumerate(ckpt):
            stored = off > 0 and off % 64 == 0 and off < lens[n]
            if not stored:
                # Rows not on a chunk boundary inside the sequence stay untouched.
                assert torch.all(ck_s[n] == 7.0) and torch.all(ck_t[n] == 7.0)
                continue
            c_s, c_t = _errors(ck_s[n], ref_ck[n]), _errors(ck_t[n], ref_ck[n])
            _report(f"  checkpoint seq {n} at {off}", {"strix": c_s, "stock": c_t})
            _no_worse(c_s, c_t, "kda checkpoint", 1e-6)


def test_kda_v_scale_matches_prescaled(gate_params):
    """The fused v scale gives the bits of v scaled first (the fork's
    `_scale_v`: fp32 product rounded once to bf16)."""
    a_log, dt_bias = gate_params
    lens = [130, 64]
    q, k, v, raw_g, raw_beta, raw_w = _kda_inputs(sum(lens), seed=11)
    b = raw_beta.float()
    vs = torch.exp(torch.nn.functional.logsigmoid(b + raw_w.float()) - torch.nn.functional.logsigmoid(b))
    v1 = (v.float() * vs[..., None]).bfloat16()
    init = torch.randn(len(lens), HEADS, 128, 128, device="cuda") * 0.05
    cu = _cu(lens)
    o1, f1 = strix.kda_chunk_fwd(q, k, v1, raw_g, raw_beta, a_log, dt_bias, LOWER_BOUND, init, cu)
    o2, f2 = strix.kda_chunk_fwd(
        q, k, v, raw_g, raw_beta, a_log, dt_bias, LOWER_BOUND, init, cu, v_scale=vs
    )
    assert torch.equal(o1, o2) and torch.equal(f1, f2)


def test_kda_empty_and_wrapper(gate_params):
    """No tokens: the final state is the initial one. The plugin's wrapper
    runs strix for the fork's call and the fork's kernel without a lower
    bound."""
    from strix_vllm.models.raon1 import prefill as raon1_prefill

    a_log, dt_bias = gate_params
    init = torch.randn(1, HEADS, 128, 128, device="cuda")
    q, k, v, raw_g, raw_beta, _ = _kda_inputs(0, seed=1)
    o, f = strix.kda_chunk_fwd(q, k, v, raw_g, raw_beta, a_log, dt_bias, LOWER_BOUND, init, _cu([0]))
    assert o.shape == (0, HEADS, 128) and torch.equal(f, init)

    calls = []

    def fork(*args, **kwargs):
        calls.append(kwargs)
        return "fork", None

    mod = types.SimpleNamespace(chunk_kda_with_fused_gate=fork)
    saved = dict(raon1_prefill._FORK)
    try:
        raon1_prefill._wrap_kda(mod)
        q, k, v, raw_g, raw_beta, _ = _kda_inputs(100, seed=2)
        init = torch.zeros(1, HEADS, 128, 128, device="cuda")
        cu = _cu([100])
        args = (q[None], k[None], v[None], raw_g[None], raw_beta[None], a_log, dt_bias)
        kw = {
            "initial_state": init,
            "output_final_state": True,
            "use_qk_l2norm_in_kernel": True,
            "cu_seqlens": cu,
        }
        o, f = mod.chunk_kda_with_fused_gate(*args, lower_bound=LOWER_BOUND, **kw)
        o2, f2 = strix.kda_chunk_fwd(q, k, v, raw_g, raw_beta, a_log, dt_bias, LOWER_BOUND, init, cu)
        assert not calls and torch.equal(o[0], o2) and torch.equal(f, f2)
        assert mod.chunk_kda_with_fused_gate(*args, lower_bound=None, **kw)[0] == "fork"
    finally:
        raon1_prefill._FORK.clear()
        raon1_prefill._FORK.update(saved)


def test_kda_wave_scan_matches_lds_scan(gate_params, monkeypatch):
    """The register scan (default) and the LDS scan (STRIX_KDA_SCAN=1) run the
    same products in the same order: equal outputs, states and checkpoints."""
    a_log, dt_bias = gate_params
    lens = [700, 64, 1, 300]
    q, k, v, raw_g, raw_beta, raw_w = _kda_inputs(sum(lens), seed=21)
    b = raw_beta.float()
    vs = torch.exp(torch.nn.functional.logsigmoid(b + raw_w.float()) - torch.nn.functional.logsigmoid(b))
    for state_dtype in (torch.float32, torch.bfloat16):
        init = (torch.randn(len(lens), HEADS, 128, 128, device="cuda") * 0.05).to(state_dtype)
        cu = _cu(lens)
        ck_off = torch.tensor([320, 0, 0, 128], device="cuda", dtype=torch.int32)
        outs = []
        for env in ("0", "1"):
            monkeypatch.setenv("STRIX_KDA_SCAN", env)
            ck = torch.full_like(init, 7.0)
            o, f = strix.kda_chunk_fwd(
                q, k, v, raw_g, raw_beta, a_log, dt_bias, LOWER_BOUND, init, cu,
                v_scale=vs, checkpoint_state=ck, checkpoint_offsets=ck_off,
            )
            outs.append((o, f, ck))
        (o0, f0, c0), (o1, f1, c1) = outs
        assert torch.equal(o0, o1), f"{state_dtype}: out differs"
        assert torch.equal(f0, f1), f"{state_dtype}: final state differs"
        assert torch.equal(c0, c1), f"{state_dtype}: checkpoint differs"


def test_chunk_rda_wrapper(gate_params):
    """The fork's chunk_rda (v scaled by the write gate, then the chunk KDA)
    runs as one strix call with v raw and the scale fused; without a lower
    bound it goes to the fork's function."""
    from strix_vllm.models.raon1 import prefill as raon1_prefill

    a_log, dt_bias = gate_params
    calls = []

    def fork(q, k, v, v_scale, **kwargs):
        calls.append(kwargs)
        return "fork", None

    mod = types.SimpleNamespace(chunk_rda=fork)
    saved = dict(raon1_prefill._FORK)
    try:
        raon1_prefill._wrap_chunk_rda(mod)
        lens = [150, 64]
        q, k, v, raw_g, raw_beta, raw_w = _kda_inputs(sum(lens), seed=5)
        b = raw_beta.float()
        vs = torch.exp(torch.nn.functional.logsigmoid(b + raw_w.float()) - torch.nn.functional.logsigmoid(b))
        init = torch.randn(len(lens), HEADS, 128, 128, device="cuda") * 0.05
        cu = _cu(lens)
        kw = {
            "raw_g": raw_g[None], "raw_beta": raw_beta[None], "A_log": a_log,
            "g_bias": dt_bias, "initial_state": init, "output_final_state": True,
            "use_qk_l2norm_in_kernel": True, "cu_seqlens": cu, "checkpoint_state": None,
            "checkpoint_offsets": None,
        }
        o, f = mod.chunk_rda(q=q[None], k=k[None], v=v[None], v_scale=vs, lower_bound=LOWER_BOUND, **kw)
        v1 = (v.float() * vs[..., None]).bfloat16()
        o2, f2 = strix.kda_chunk_fwd(q, k, v1, raw_g, raw_beta, a_log, dt_bias, LOWER_BOUND, init, cu)
        assert not calls and torch.equal(o[0], o2) and torch.equal(f, f2)
        assert mod.chunk_rda(q=q[None], k=k[None], v=v[None], v_scale=vs, lower_bound=None, **kw)[0] == "fork"
    finally:
        raon1_prefill._FORK.clear()
        raon1_prefill._FORK.update(saved)


# ------------------------------------------------------- routed experts


GATE_CAP, UP_CAP = 4.0, 25.0


def _mxfp8_experts(e: int, n: int, k: int, seed: int):
    """e4m3 [E, N, K] with e8m0 scales [E, N, K/32] in 113..121 (Raon's
    range), from a random bf16 weight of the checkpoint's scale."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    scale = torch.randint(113, 122, (e, n, k // 32), device="cuda", generator=g, dtype=torch.int32)
    w = torch.randn(e, n, k, device="cuda", generator=g) * 0.5
    w8 = w.clamp(-448, 448).to(torch.float8_e4m3fn)
    return w8, scale.to(torch.uint8)


def _dequant(w8, s8):
    f = torch.exp2(s8.float() - 127.0).repeat_interleave(32, dim=-1)
    return w8.float() * f


def _situ_ref(gate_up: torch.Tensor) -> torch.Tensor:
    g, u = gate_up[..., 0::2], gate_up[..., 1::2]
    return GATE_CAP * torch.tanh(g / GATE_CAP) * torch.sigmoid(g) * UP_CAP * torch.tanh(u / UP_CAP)


@pytest.mark.parametrize(
    "tokens,experts,tile",
    [(256, 16, 128), (2048, 32, 128), (600, 16, 64), (3000, 16, 256), (100, 8, 128)],
)
def test_raon_moe_prefill(tokens, experts, tile):
    """`raon_moe_mxfp8_wmma` (w13 with the SiTU epilogue into fp16, w2 on fp16
    rows) against the Inkling path (`mxfp8_moe_wmma` twice, bf16 between):
    bitwise equal on every routed row; both against an fp32 reference."""
    from vllm.models.inkling2.amd.ops.triton_bmm import expert_plan
    from vllm.models.raon1_mini.amd.ops.moe import expert_layout, select_experts

    hidden, inter, topk = 2560, 1088, 6
    w13, s13 = _mxfp8_experts(experts, 2 * inter, hidden, seed=tokens)
    w2, s2 = _mxfp8_experts(experts, hidden, inter, seed=tokens + 1)
    g = torch.Generator(device="cuda").manual_seed(tokens + 2)
    x = (torch.randn(tokens, hidden, device="cuda", generator=g) * 0.3).bfloat16()
    router = torch.randn(experts, hidden, device="cuda", generator=g) * 0.05
    bias = torch.randn(experts, device="cuda", generator=g) * 0.1
    plan = expert_plan(tokens, topk, experts, tile)
    top, weights = select_experts(x, router, bias, topk, True, 1.0)
    routing = expert_layout(top, weights, experts, 0, plan.tile, plan.max_ctas)
    ones = torch.ones(plan.rows, device="cuda")
    rows = routing.src2dst.long()  # [T * K] layout row of each (token, slot)

    # Inkling path (current).
    act_i = torch.empty(plan.rows, inter, dtype=torch.bfloat16, device="cuda")
    torch.ops.strix.mxfp8_moe_wmma(
        act_i, x, w13, s13, routing.tiles, plan.max_ctas, plan.tile, ones, GATE_CAP, UP_CAP,
        routing.row_token,
    )
    down_i = torch.empty(plan.rows, hidden, dtype=torch.bfloat16, device="cuda")
    torch.ops.strix.mxfp8_moe_wmma(down_i, act_i, w2, s2, routing.tiles, plan.max_ctas, plan.tile)
    # Raon kernel: bf16 and fp16 SiTU outputs, then w2 on the fp16 rows.
    act_b = torch.empty_like(act_i)
    torch.ops.strix.raon_moe_mxfp8_wmma(
        act_b, x, w13, s13, routing.tiles, plan.max_ctas, plan.tile, ones, GATE_CAP, UP_CAP,
        routing.row_token,
    )
    act_h = torch.empty(plan.rows, inter, dtype=torch.float16, device="cuda")
    torch.ops.strix.raon_moe_mxfp8_wmma(
        act_h, x, w13, s13, routing.tiles, plan.max_ctas, plan.tile, ones, GATE_CAP, UP_CAP,
        routing.row_token,
    )
    down_r = torch.empty_like(down_i)
    torch.ops.strix.raon_moe_mxfp8_wmma(down_r, act_h, w2, s2, routing.tiles, plan.max_ctas, plan.tile)

    assert torch.equal(act_b[rows], act_i[rows]), "w13 + SiTU (bf16 out) differs"
    # The fp16 epilogue rounds the bf16 value toward zero, as the Inkling w2
    # staging does (v_cvt_pkrtz): exact in fp16's normal range, truncated to
    # the 2^-24 subnormal grid below 2^-14.
    ref_h = act_i[rows].float()
    ref_h = torch.where(ref_h.abs() < 2.0**-14, torch.trunc(ref_h * 2.0**24) / 2.0**24, ref_h)
    assert torch.equal(act_h[rows].float(), ref_h), "w13 fp16 out != bf16 values rounded toward zero"
    assert torch.equal(down_r[rows], down_i[rows]), "w2 differs from the Inkling path"

    # fp32 reference per (token, slot): x @ w13^T -> SiTU -> @ w2^T.
    ids = top.reshape(-1).long()
    xt = x.float().repeat_interleave(topk, 0)
    w13f, w2f = _dequant(w13, s13), _dequant(w2, s2)
    ref = torch.empty(tokens * topk, hidden, device="cuda")
    for ex in range(experts):
        sel = (ids == ex).nonzero().flatten()
        if sel.numel():
            act = _situ_ref(xt[sel] @ w13f[ex].t())
            ref[sel] = act @ w2f[ex].t()
    e_r, e_i = _errors(down_r[rows], ref), _errors(down_i[rows], ref)
    _report(f"Raon MoE prefill T {tokens} E {experts} tile {tile}: w2 out", {"strix": e_r, "inkling": e_i})
    _no_worse(e_r, e_i, "raon moe", 1e-6)


def _has_op(name: str) -> bool:
    try:
        getattr(torch.ops.strix, name)
        return True
    except (AttributeError, RuntimeError):
        return False


def _route_layout_call(
    x: torch.Tensor,
    router_bf16: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    route_scale: float,
    renormalize: bool,
    tile: int,
    max_ctas: int,
    padding: torch.Tensor | None = None,
    bounds: torch.Tensor | None = None,
    with_x16: bool = False,
):
    tokens, hidden = x.shape
    experts = router_bf16.shape[0]
    num_local = int(bounds[1] - bounds[0]) if bounds is not None else experts
    rows_n = tile * max_ctas
    src2dst = torch.full((tokens * topk,), -7, dtype=torch.int32, device="cuda")
    gammas = torch.zeros(rows_n, dtype=torch.float32, device="cuda")
    rows = torch.full((tokens * topk,), -7, dtype=torch.int32, device="cuda")
    tiles = torch.full((2 * max_ctas + 3,), -7, dtype=torch.int32, device="cuda")
    row_token = torch.zeros(rows_n, dtype=torch.int32, device="cuda")
    weights = torch.empty((tokens, topk), dtype=torch.float32, device="cuda")
    ws = torch.zeros(1024, dtype=torch.int32, device="cuda")
    counts = torch.zeros(num_local, dtype=torch.int32, device="cuda")
    x16 = torch.empty((tokens, hidden), dtype=torch.float16, device="cuda") if with_x16 else None
    torch.ops.strix.raon_route_layout(
        src2dst,
        gammas,
        rows,
        tiles,
        row_token,
        weights,
        ws,
        counts,
        x,
        router_bf16,
        bias,
        bounds,
        padding,
        x16,
        None,
        topk,
        float(route_scale),
        bool(renormalize),
        tile,
        max_ctas,
    )
    assert int(ws.abs().sum()) == 0, "ws left non-zero"
    assert int(counts.abs().sum()) == 0, "counts left non-zero"
    return types.SimpleNamespace(
        src2dst=src2dst,
        gammas=gammas,
        rows=rows,
        tiles=tiles,
        row_token=row_token,
        weights=weights,
        x16=x16,
    )


@pytest.mark.parametrize(
    "tokens,experts,tile,renormalize,route_scale,with_x16",
    [
        (1, 128, 64, True, 1.0, False),
        (16, 128, 64, True, 2.5, True),
        (64, 128, 64, True, 2.5, True),
        (65, 128, 64, True, 2.5, True),
        (256, 128, 128, True, 2.5, True),
        (1024, 128, 128, True, 1.0, True),
        (2048, 128, 256, True, 2.5, True),
        (300, 32, 64, False, 1.5, False),
    ],
)
def test_raon_route_layout(tokens, experts, tile, renormalize, route_scale, with_x16):
    """`raon_route_layout` across small (<= 64) and large (> 64) token counts
    against the fork's `select_experts` + `expert_layout` (and bitwise
    against `raon_route_bf16` for T <= 64)."""
    if not _has_op("raon_route_layout"):
        pytest.skip("raon_route_layout not built")
    from vllm.models.inkling2.amd.ops.triton_bmm import expert_plan
    from vllm.models.raon1_mini.amd.ops.moe import expert_layout, select_experts

    hidden, topk = 2560, 6
    g = torch.Generator(device="cuda").manual_seed(tokens + experts + tile)
    x = (torch.randn(tokens, hidden, device="cuda", generator=g) * 0.4).bfloat16()
    router = (torch.randn(experts, hidden, device="cuda", generator=g) * 0.05).bfloat16()
    bias = torch.randn(experts, device="cuda", generator=g) * 0.1
    plan = expert_plan(tokens, topk, experts, tile)

    top_ref, w_ref = select_experts(x, router.float(), bias, topk, renormalize, route_scale)
    ref = expert_layout(top_ref, w_ref, experts, 0, plan.tile, plan.max_ctas)
    got = _route_layout_call(
        x, router, bias, topk, route_scale, renormalize, plan.tile, plan.max_ctas, with_x16=with_x16
    )

    # Tiles metadata, src2dst, gammas, row_token, weights.
    nt_ref = int(ref.tiles[2 * plan.max_ctas])
    nt_got = int(got.tiles[2 * plan.max_ctas])
    assert nt_got == nt_ref
    assert torch.equal(got.tiles[2 * plan.max_ctas : 2 * plan.max_ctas + 3], ref.tiles[2 * plan.max_ctas : 2 * plan.max_ctas + 3])
    assert torch.equal(got.tiles[:nt_got], ref.tiles[:nt_ref])
    assert torch.equal(
        got.tiles[plan.max_ctas : plan.max_ctas + nt_got],
        ref.tiles[plan.max_ctas : plan.max_ctas + nt_ref],
    )
    assert torch.equal(got.src2dst, ref.src2dst)
    routed = int(got.tiles[2 * plan.max_ctas + 2])
    assert torch.equal(got.rows[:routed], ref.rows[:routed])
    ok = got.src2dst >= 0
    got_dst = got.src2dst[ok].long()
    assert torch.equal(got.row_token[got_dst], ref.row_token[got_dst])
    torch.testing.assert_close(got.weights, ref.weights, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got.gammas[got_dst], ref.gammas[got_dst], atol=1e-5, rtol=1e-5)

    if tokens <= 64 and renormalize and _has_op("raon_route_bf16"):
        ids_d = torch.empty(tokens * topk, dtype=torch.int32, device="cuda")
        wts_d = torch.empty(tokens * topk, dtype=torch.float32, device="cuda")
        parts = torch.empty(
            torch.ops.strix.raon_route_partials(tokens, hidden, experts),
            dtype=torch.float32,
            device="cuda",
        )
        ctrs = torch.zeros(64, dtype=torch.int32, device="cuda")
        torch.ops.strix.raon_route_bf16(
            ids_d, wts_d, parts, ctrs, x, router, bias, None, topk, float(route_scale)
        )
        assert torch.equal(
            got.weights.reshape(-1).view(torch.int32), wts_d.view(torch.int32)
        ), "T <= 64 weights differ bitwise from raon_route_bf16"

    if with_x16:
        assert got.x16 is not None
        xf = x.float()
        ref_x16 = torch.where(xf.abs() < 2.0**-14, torch.trunc(xf * 2.0**24) / 2.0**24, xf).half()
        assert torch.equal(got.x16, ref_x16)


@pytest.mark.parametrize("tokens", [40, 200])
def test_raon_route_layout_padding_and_ties(tokens):
    """Padding masks (partial and all-padded num_tiles == 0), EP bounds,
    and deterministic tie-breaking toward lower expert indices."""
    if not _has_op("raon_route_layout"):
        pytest.skip("raon_route_layout not built")
    from vllm.models.inkling2.amd.ops.triton_bmm import expert_plan
    from vllm.models.raon1_mini.amd.ops.moe import expert_layout, select_experts

    hidden, experts, topk, tile = 2560, 128, 6, 64
    g = torch.Generator(device="cuda").manual_seed(99 + tokens)
    x = (torch.randn(tokens, hidden, device="cuda", generator=g) * 0.4).bfloat16()
    router = (torch.randn(experts, hidden, device="cuda", generator=g) * 0.05).bfloat16()
    bias = torch.randn(experts, device="cuda", generator=g) * 0.1
    plan = expert_plan(tokens, topk, experts, tile)

    # Partial padding + local bounds [32, 96).
    pad = torch.zeros(tokens, dtype=torch.bool, device="cuda")
    pad[::4] = True
    bounds = torch.tensor([32, 96], dtype=torch.int32, device="cuda")
    top_ref, w_ref = select_experts(x, router.float(), bias, topk, True, 2.5)
    ref = expert_layout(top_ref, w_ref, 64, 32, plan.tile, plan.max_ctas, is_padding=pad)
    got = _route_layout_call(
        x, router, bias, topk, 2.5, True, plan.tile, plan.max_ctas, padding=pad, bounds=bounds
    )
    assert torch.equal(got.src2dst, ref.src2dst)
    assert bool((got.src2dst.view(tokens, topk)[pad] == -1).all())
    assert torch.equal(
        got.tiles[2 * plan.max_ctas : 2 * plan.max_ctas + 3],
        ref.tiles[2 * plan.max_ctas : 2 * plan.max_ctas + 3],
    )

    # All-padded batch -> num_tiles == 0, routed == 0, all src2dst == -1.
    all_pad = torch.ones(tokens, dtype=torch.bool, device="cuda")
    got_empty = _route_layout_call(
        x, router, bias, topk, 2.5, True, plan.tile, plan.max_ctas, padding=all_pad
    )
    assert int(got_empty.tiles[2 * plan.max_ctas]) == 0
    assert int(got_empty.tiles[2 * plan.max_ctas + 1]) == 0
    assert int(got_empty.tiles[2 * plan.max_ctas + 2]) == 0
    assert bool((got_empty.src2dst == -1).all())

    # Tie-breaking: zero logits and equal bias -> experts 0..topk-1 in ascending order.
    zero_w = torch.zeros_like(router)
    eq_bias = torch.zeros_like(bias)
    got_tie = _route_layout_call(
        x, zero_w, eq_bias, topk, 1.0, True, plan.tile, plan.max_ctas
    )
    tiles_per_expert = (tokens + plan.tile - 1) // plan.tile
    nt = int(got_tie.tiles[2 * plan.max_ctas])
    assert nt == topk * tiles_per_expert
    expected_tiles = torch.arange(topk, dtype=torch.int32, device="cuda").repeat_interleave(
        tiles_per_expert
    )
    assert torch.equal(got_tie.tiles[:nt], expected_tiles)


@pytest.mark.parametrize("ktile", [False, True])
@pytest.mark.parametrize("tokens,tile", [(400, 64), (1500, 128), (3000, 256)])
def test_raon_moe_prefill_configs_and_x16(tokens, tile, ktile):
    """`raon_moe_mxfp8_wmma` configs (BM=64/128/256), ktile 5-D weights, and
    fp16 `x16` input for w13 match `mxfp8_moe_wmma` bit for bit."""
    from strix_vllm.models.raon1 import moe_layout as layout
    from strix_vllm.models.raon1.prefill import _wmma_v2_ok
    from vllm.models.inkling2.amd.ops.triton_bmm import expert_plan
    from vllm.models.raon1_mini.amd.ops.moe import expert_layout, select_experts

    if not _wmma_v2_ok():
        pytest.skip("raon_moe_mxfp8_wmma v2 args not built")

    experts, hidden, inter, topk = 16, 2560, 1088, 6
    w13, s13 = _mxfp8_experts(experts, 2 * inter, hidden, seed=tokens + 10)
    w2, s2 = _mxfp8_experts(experts, hidden, inter, seed=tokens + 11)
    g = torch.Generator(device="cuda").manual_seed(tokens + 12)
    x = (torch.randn(tokens, hidden, device="cuda", generator=g) * 0.3).bfloat16()
    router = torch.randn(experts, hidden, device="cuda", generator=g) * 0.05
    bias = torch.randn(experts, device="cuda", generator=g) * 0.1
    plan = expert_plan(tokens, topk, experts, tile)
    top, weights = select_experts(x, router, bias, topk, True, 1.0)
    routing = expert_layout(top, weights, experts, 0, plan.tile, plan.max_ctas)
    ones = torch.ones(plan.rows, device="cuda")
    rows = routing.src2dst.long()

    act_ref = torch.empty(plan.rows, inter, dtype=torch.bfloat16, device="cuda")
    torch.ops.strix.mxfp8_moe_wmma(
        act_ref, x, w13, s13, routing.tiles, plan.max_ctas, plan.tile, ones, GATE_CAP, UP_CAP,
        routing.row_token,
    )
    down_ref = torch.empty(plan.rows, hidden, dtype=torch.bfloat16, device="cuda")
    torch.ops.strix.mxfp8_moe_wmma(
        down_ref, act_ref, w2, s2, routing.tiles, plan.max_ctas, plan.tile
    )

    if ktile:
        w13_in, w2_in = w13.clone(), w2.clone()
        layout.pack_(w13_in)
        layout.pack_(w2_in)
        w13_in = layout.ktile_view(w13_in)
        w2_in = layout.ktile_view(w2_in)
    else:
        w13_in, w2_in = w13, w2

    xf = x.float()
    x16 = torch.where(xf.abs() < 2.0**-14, torch.trunc(xf * 2.0**24) / 2.0**24, xf).half()

    cfgs = (0, 2, 3) if tile >= 128 else (0, 2, 3, 4)
    for cfg in cfgs:
        act_h = torch.empty(plan.rows, inter, dtype=torch.float16, device="cuda")
        torch.ops.strix.raon_moe_mxfp8_wmma(
            act_h, x16, w13_in, s13, routing.tiles, plan.max_ctas, plan.tile, ones, GATE_CAP,
            UP_CAP, routing.row_token, cfg,
        )
        down_r = torch.empty(plan.rows, hidden, dtype=torch.bfloat16, device="cuda")
        torch.ops.strix.raon_moe_mxfp8_wmma(
            down_r, act_h, w2_in, s2, routing.tiles, plan.max_ctas, plan.tile, None, 0.0, 0.0,
            None, cfg,
        )
        assert torch.equal(down_r[rows], down_ref[rows]), f"cfg={cfg} ktile={ktile} differs"


@pytest.mark.parametrize("cfg", [0, 2, 3])
@pytest.mark.parametrize("tokens,tile", [(400, 64), (1500, 128), (3000, 256)])
def test_raon_moe_prefill_fused_combine(tokens, tile, cfg):
    """Fused w2 combine epilogue (`comb_acc`, `comb_row_token`, `ws`, `shared`,
    `steer`, `alpha`) against unfused w2 + `raon_combine_bf16` and fp32 ref."""
    from strix_vllm.models.raon1.prefill import _wmma_v2_ok
    from vllm.models.inkling2.amd.ops.triton_bmm import expert_plan
    from vllm.models.raon1_mini.amd.ops.moe import expert_layout, select_experts

    if not _wmma_v2_ok():
        pytest.skip("raon_moe_mxfp8_wmma v2 args not built")

    experts, hidden, inter, topk = 16, 2560, 1088, 6
    w13, s13 = _mxfp8_experts(experts, 2 * inter, hidden, seed=tokens + 20)
    w2, s2 = _mxfp8_experts(experts, hidden, inter, seed=tokens + 21)
    g = torch.Generator(device="cuda").manual_seed(tokens + 22)
    x = (torch.randn(tokens, hidden, device="cuda", generator=g) * 0.3).bfloat16()
    router = torch.randn(experts, hidden, device="cuda", generator=g) * 0.05
    bias = torch.randn(experts, device="cuda", generator=g) * 0.1
    shared = (torch.randn(tokens, hidden, device="cuda", generator=g) * 0.2).bfloat16()
    steer_f32 = torch.randn(hidden, device="cuda", generator=g) * 0.1
    steer_bf16 = steer_f32.bfloat16()
    alpha = 1.0

    plan = expert_plan(tokens, topk, experts, tile)
    top, weights = select_experts(x, router, bias, topk, True, 2.5)
    routing = expert_layout(top, weights, experts, 0, plan.tile, plan.max_ctas)
    ones = torch.ones(plan.rows, device="cuda")

    act_h = torch.empty(plan.rows, inter, dtype=torch.float16, device="cuda")
    torch.ops.strix.raon_moe_mxfp8_wmma(
        act_h, x, w13, s13, routing.tiles, plan.max_ctas, plan.tile, ones, GATE_CAP, UP_CAP,
        routing.row_token, cfg,
    )
    down = torch.empty(plan.rows, hidden, dtype=torch.bfloat16, device="cuda")
    torch.ops.strix.raon_moe_mxfp8_wmma(
        down, act_h, w2, s2, routing.tiles, plan.max_ctas, plan.tile, None, 0.0, 0.0, None, cfg
    )

    ws = torch.zeros(1024, dtype=torch.int32, device="cuda")
    for steer in (None, steer_f32, steer_bf16):
        ref = torch.empty(tokens, hidden, dtype=torch.bfloat16, device="cuda")
        torch.ops.strix.raon_combine_bf16(
            ref, down, routing.src2dst, weights.reshape(-1), shared, steer, topk, False, alpha
        )
        comb_acc = torch.zeros(tokens, hidden, dtype=torch.float32, device="cuda")
        got = torch.empty(tokens, hidden, dtype=torch.bfloat16, device="cuda")
        torch.ops.strix.raon_moe_mxfp8_wmma(
            got,
            act_h,
            w2,
            s2,
            routing.tiles,
            plan.max_ctas,
            plan.tile,
            routing.gammas,
            0.0,
            0.0,
            None,
            cfg,
            comb_acc,
            routing.row_token,
            ws,
            shared,
            steer,
            alpha,
        )
        assert int(ws.abs().sum()) == 0, "ws left non-zero after fused combine"
        err = float((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30))
        assert err < 5e-3, f"fused combine err={err:.3e}"

    # Empty routing (num_tiles == 0) + invalid row_token safety.
    empty_tiles = torch.zeros(2 * plan.max_ctas + 3, dtype=torch.int32, device="cuda")
    bad_rt = torch.full((plan.rows,), -1, dtype=torch.int32, device="cuda")
    comb_acc = torch.zeros(tokens, hidden, dtype=torch.float32, device="cuda")
    got_empty = torch.empty(tokens, hidden, dtype=torch.bfloat16, device="cuda")
    torch.ops.strix.raon_moe_mxfp8_wmma(
        got_empty,
        act_h,
        w2,
        s2,
        empty_tiles,
        plan.max_ctas,
        plan.tile,
        routing.gammas,
        0.0,
        0.0,
        None,
        cfg,
        comb_acc,
        bad_rt,
        ws,
        shared,
        steer_f32,
        alpha,
    )
    assert int(ws.abs().sum()) == 0
    ref_empty = (shared.float() + alpha * steer_f32).bfloat16()
    assert torch.equal(got_empty, ref_empty)


def test_raon_prefill_wrappers_and_optouts(monkeypatch):
    """`raon1_prefill._route_prefill`, `routed_layout`, `moe_forward`, and
    `STRIX_DISABLE=raon1_prefill_route` / opt-in `STRIX_ENABLE=raon1_moe_combine`."""
    from strix_vllm.models.raon1 import prefill as raon1_prefill
    from vllm.models.inkling2.amd.ops.triton_bmm import expert_plan
    from vllm.models.raon1_mini.amd.ops.moe import expert_layout, select_experts

    tokens, experts, hidden, inter, topk = 128, 16, 2560, 1088, 6
    w13, s13 = _mxfp8_experts(experts, 2 * inter, hidden, seed=71)
    w2, s2 = _mxfp8_experts(experts, hidden, inter, seed=72)
    g = torch.Generator(device="cuda").manual_seed(73)
    x = (torch.randn(tokens, hidden, device="cuda", generator=g) * 0.3).bfloat16()
    router = (torch.randn(experts, hidden, device="cuda", generator=g) * 0.05).bfloat16()
    bias = torch.randn(experts, device="cuda", generator=g) * 0.1

    route_calls = []

    def fake_route(xx, tile, max_ctas):
        route_calls.append((xx.shape[0], tile))
        top, w = select_experts(xx, router.float(), bias, topk, True, 2.5)
        return expert_layout(top, w, experts, 0, tile, max_ctas)

    mod = types.SimpleNamespace(
        gate=types.SimpleNamespace(
            weight=router,
            e_score_correction_bias=bias,
            topk=topk,
            route_scale=2.5,
            renormalize=True,
        ),
        experts=types.SimpleNamespace(
            w13_weight=w13,
            w13_weight_scale=s13,
            w2_weight=w2,
            w2_weight_scale=s2,
            gate_cap=GATE_CAP,
            up_cap=UP_CAP,
            topk=topk,
            num_experts=experts,
            counts=torch.zeros(experts, dtype=torch.int32, device="cuda"),
            plan=lambda t: expert_plan(t, topk, experts, 64),
        ),
        shared_experts=None,
        reasoning_effort_steering=None,
        route=fake_route,
    )

    # With HIP routing on, self.route is NOT called.
    if _has_op("raon_route_layout"):
        down, src2dst, wts = raon1_prefill.routed_layout(mod, x)
        assert not route_calls and down.shape[1] == hidden and src2dst.numel() == tokens * topk
        assert wts.shape == (tokens, topk)

    # With STRIX_DISABLE=raon1_prefill_route, self.route IS called.
    monkeypatch.setenv("STRIX_DISABLE", "raon1_prefill_route")
    down2, _, _ = raon1_prefill.routed_layout(mod, x)
    assert len(route_calls) == 1 and down2.shape[1] == hidden

    # moe_forward fused combine (opt-in STRIX_ENABLE=raon1_moe_combine) vs fallback.
    if raon1_prefill._wmma_v2_ok():
        fork_calls = []
        monkeypatch.setitem(
            raon1_prefill._FORK,
            "moe_forward",
            lambda self_, xx, a=0.0: (fork_calls.append(xx.shape[0]) or torch.zeros_like(xx)),
        )
        monkeypatch.delenv("STRIX_DISABLE", raising=False)
        monkeypatch.delenv("STRIX_ENABLE", raising=False)
        _ = raon1_prefill.moe_forward(mod, x)
        assert len(fork_calls) == 1
        monkeypatch.setenv("STRIX_ENABLE", "raon1_moe_combine")
        out_fused = raon1_prefill.moe_forward(mod, x)
        assert len(fork_calls) == 1 and out_fused.shape == (tokens, hidden)
        monkeypatch.setenv("STRIX_DISABLE", "raon1_moe_combine")
        _ = raon1_prefill.moe_forward(mod, x)
        assert len(fork_calls) == 2
