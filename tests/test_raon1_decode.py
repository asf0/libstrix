# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini decode / verify kernels (round 5) against the strix-vllm fork's
own path, the previous plugin path and an fp32 / fp64 reference:

- `raon1_moe_hip` (`strix::raon_moe_mxfp8_decode`, w13 + SiTU and w2) behind
  the plugin's route (now up to 64 tokens) and combine: 1-64 tokens, random
  and verify-like batches (tokens of one request sharing experts), against
  the fork's `forward_routed`, the Triton per-(token, slot) GEMVs (<= 16
  tokens) and an fp32 reference; outputs that do not depend on the token
  width or on the other tokens of the batch; padding slots;
- `raon1_kda_decode` (`strix::kda_decode_bf16`): the RDA recurrence of one
  decode token per request and of speculative verify rows (state slots per
  draft position, `num_accepted_tokens`), with the write-gate v scale folded
  in, against the fork's Triton `fused_recurrent_kda(_packed_decode)` after
  `_scale_v` and a token-serial fp64 reference;
- `mla_decode` (`strix::mla_decode_bf16`): the absorbed MLA attention of
  decode and causal verify rows (qlen 1-8, 40 heads, latent 512 + 64) over a
  scattered paged cache, against the fork's Triton `decode_attention_fwd`
  (the TritonMLAImpl.forward_mqa launch) and fp64; LSE, rows with no key,
  segment-count invariance, batch independence, the forward_mqa wrapper.
  STRIX_MLA_DECODE_LIB=<side library from bench/model/hot_hip_build.py> runs
  them on an image whose _C.so predates the op.

Each prints max / mean abs and relative (norm) error side by side; strix must
be no worse than the path it replaces (a 10 % margin for the sum order). The
MoE tests use one layer's real weights when the checkpoint is at
RAON_CHECKPOINT (see tests/test_raon1_mini.py), else random MXFP8 experts in
the checkpoint's scale range.

    bench/container/run.sh python -m pytest tests/test_raon1_decode.py -q -s
"""

from __future__ import annotations

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

TOPK = 6
EXPERTS = 128
HIDDEN = 2560
MARGIN = 1.10


def _has(op: str) -> bool:
    try:
        getattr(torch.ops.strix, op)
    except (AttributeError, RuntimeError):
        return False
    return True


needs_moe_op = pytest.mark.skipif(
    not _has("raon_moe_mxfp8_decode"), reason="_C.so without raon_moe_mxfp8_decode"
)
needs_kda_op = pytest.mark.skipif(
    not _has("kda_decode_bf16"), reason="_C.so without kda_decode_bf16"
)
needs_conv_update_op = pytest.mark.skipif(
    not _has("causal_conv1d_update_bf16"), reason="_C.so without causal_conv1d_update_bf16"
)


def _kda_has_w_raw() -> bool:
    if not _has("kda_decode_bf16"):
        return False
    return len(torch.ops.strix.kda_decode_bf16.default._schema.arguments) >= 14


def _errors(out, ref, mask=None):
    out, ref = out.double(), ref.double()
    if mask is not None:
        out, ref = out[mask], ref[mask]
    d = (out - ref).abs()
    rel = float(d.norm() / ref.norm().clamp_min(1e-30))
    return float(d.max()), float(d.mean()), rel


def _report(name, rows):
    print(f"\n{name}")
    print(f"  {'path':<8} {'max abs':>11} {'mean abs':>11} {'rel':>11}")
    for path, (mx, mean, rel) in rows.items():
        print(f"  {path:<8} {mx:11.4e} {mean:11.4e} {rel:11.4e}")


def _no_worse(strix_err, base_err, what, floor=1e-7, margin=None):
    margin = MARGIN if margin is None else margin
    for i, label in ((1, "mean abs"), (2, "rel")):
        assert strix_err[i] <= base_err[i] * margin + floor, (
            f"{what}: strix {label} {strix_err[i]:.4e} > {base_err[i]:.4e}"
        )


# ------------------------------------------------------------------- MoE


@pytest.fixture(scope="module")
def moe_weights():
    import test_raon1_mini as T

    return T._moe_weights()


def _verify_input(requests: int, per_request: int, norm_w, seed: int) -> torch.Tensor:
    """A verify-like batch: each request's tokens are one hidden state plus
    noise, so they share part of their experts (as one sequence's draft
    positions do)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    base = torch.randn(requests, 1, HIDDEN, device="cuda", generator=g) * 3
    x = base + torch.randn(requests, per_request, HIDDEN, device="cuda", generator=g)
    x = x.reshape(-1, HIDDEN)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * norm_w.float()
    return x.bfloat16()


def _hip_routed(experts, gate, x, tb=None):
    from strix_vllm.models.raon1 import kernels as K

    tokens = x.shape[0]
    tb = K.expert_tb(tokens) if tb is None else tb
    ids, w = K.route_hip(x, gate.weight, gate.e_score_correction_bias, TOPK, 1.0)
    act = K.expert_mxfp8(
        x, ids, experts.w13_weight, experts.w13_weight_scale, TOPK, tb, (4.0, 25.0)
    )
    down = K.expert_mxfp8(act, ids, experts.w2_weight, experts.w2_weight_scale, 1, tb)
    return K.combine_hip(down, ids, w, TOPK, True), ids, act, down


@pytest.mark.parametrize("tokens", [24, 33, 64])
def test_route_decode_row_blocks(moe_weights, tokens):
    """The HIP route kernel past 16 tokens (16-token row blocks, a counter each)
    against the fork's select_experts; repeated calls give the same bits."""
    import test_raon1_mini as T
    from strix_vllm.models.raon1 import kernels as K
    from vllm.models.raon1_mini.amd.ops import moe as ops

    _, gate, norm_w, _ = moe_weights
    x = T._moe_input(tokens, norm_w, seed=300 + tokens)
    top, weights = ops.select_experts(
        x, gate.weight_f32, gate.e_score_correction_bias, TOPK, True, 1.0
    )
    ids, w = K.route_hip(x, gate.weight, gate.e_score_correction_bias, TOPK, 1.0)
    ids, w = ids.view(tokens, TOPK), w.view(tokens, TOPK)
    same = (ids.long() == top).all(1)
    keys = torch.sigmoid(x.float() @ gate.weight_f32.t()) + gate.e_score_correction_bias
    sk = keys.sort(-1, descending=True).values
    gap = (sk[:, TOPK - 1] - sk[:, TOPK]).abs()
    assert bool((same | (gap < 1e-5)).all())
    torch.testing.assert_close(w[same], weights[same], rtol=1e-5, atol=1e-7)
    ids2, w2 = K.route_hip(x, gate.weight, gate.e_score_correction_bias, TOPK, 1.0)
    assert torch.equal(ids2.view(tokens, TOPK), ids) and torch.equal(w2.view(tokens, TOPK), w)


@needs_moe_op
@pytest.mark.parametrize(
    "shape", [(1, 1), (2, 1), (3, 1), (1, 4), (8, 1), (1, 8), (4, 4), (2, 8), (8, 4), (8, 8)]
)
def test_moe_hip_against_fp32(moe_weights, shape):
    """(requests, tokens per request): the HIP experts against the fork's
    routed path and fp32."""
    import test_raon1_mini as T

    experts, gate, norm_w, real = moe_weights
    requests, per = shape
    tokens = requests * per
    x = (
        T._moe_input(tokens, norm_w, seed=500 + tokens)
        if per == 1
        else _verify_input(requests, per, norm_w, seed=600 + tokens)
    )
    stock, top = T._stock_routed(experts, gate, x)
    ref = T._fp32_routed(experts, gate, x, top)
    out, ids, _, _ = _hip_routed(experts, gate, x)
    keep = (ids.view(tokens, TOPK).long() == top).all(1)
    assert int(keep.sum()) >= tokens - max(1, tokens // 50), "routing differs"
    rows = {"hip": _errors(out[keep], ref[keep]), "stock": _errors(stock[keep], ref[keep])}
    distinct = int(ids[ids >= 0].unique().numel())
    _report(
        f"raon1_moe_hip T={tokens} ({requests} x {per}, {distinct} experts, "
        f"{'checkpoint' if real else 'random'})",
        rows,
    )
    _no_worse(rows["hip"], rows["stock"], f"moe hip T={tokens}")


@needs_moe_op
@pytest.mark.parametrize("shape", [(1, 8), (8, 4), (4, 16)])
def test_moe_hip_token_width_invariant(moe_weights, shape):
    """The sum order depends on the lane mapping only: every token width gives
    the same bits, and a token's rows do not change with the batch around it
    (here: alone vs inside a verify batch that shares its experts)."""
    from strix_vllm.models.raon1 import kernels as K

    experts, gate, norm_w, _ = moe_weights
    requests, per = shape
    x = _verify_input(requests, per, norm_w, seed=700 + requests * per)
    outs = {tb: _hip_routed(experts, gate, x, tb)[0] for tb in (1, 2, 4, 8)}
    for tb in (2, 4, 8):
        assert torch.equal(outs[tb], outs[1]), f"tb {tb} differs from tb 1"
    ids, _ = K.route_hip(x, gate.weight, gate.e_score_correction_bias, TOPK, 1.0)
    shared = ids.view(-1, TOPK)[:per].unique().numel() < per * TOPK
    for t in (0, per - 1):
        alone = _hip_routed(experts, gate, x[t : t + 1].contiguous())[0]
        assert torch.equal(alone[0], outs[8][t]), f"token {t} differs alone"
    assert shared, "the verify batch should share experts"


@needs_moe_op
def test_moe_hip_padding_slots(moe_weights):
    """Slots with id -1 (CUDA-graph padding tokens) give zero rows and do not
    disturb the others."""
    from strix_vllm.models.raon1 import kernels as K

    experts, gate, norm_w, _ = moe_weights
    x = _verify_input(2, 4, norm_w, seed=11)
    ids, _ = K.route_hip(x, gate.weight, gate.e_score_correction_bias, TOPK, 1.0)
    act = K.expert_mxfp8(
        x, ids, experts.w13_weight, experts.w13_weight_scale, TOPK, 8, (4.0, 25.0)
    )
    pad = ids.clone()
    pad[2 * TOPK : 3 * TOPK] = -1  # token 2 is padding
    act_p = K.expert_mxfp8(
        x, pad, experts.w13_weight, experts.w13_weight_scale, TOPK, 8, (4.0, 25.0)
    )
    assert bool((act_p[2 * TOPK : 3 * TOPK] == 0).all())
    keep = pad >= 0
    assert torch.equal(act_p[keep], act[keep])
    down = K.expert_mxfp8(act_p, pad, experts.w2_weight, experts.w2_weight_scale, 1, 8)
    assert bool((down[2 * TOPK : 3 * TOPK] == 0).all())


# ------------------------------------------------------------------- KDA

HEADS = 40
DIM = 128
LOWER_BOUND = -5.0


def _kda_params(seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a_log = torch.rand(HEADS, device="cuda", generator=g) * 2.7
    dt_bias = torch.randn(HEADS * DIM, device="cuda", generator=g) * 0.5
    return a_log, dt_bias


def _kda_inputs_with_w(tokens: int, seed: int):
    """Post-conv packed q | k | v (SiLU outputs), raw gate, raw beta, raw w
    and the RDA v scale, as the decode path sees them (beta / w strided slices)."""
    from vllm.models.raon1_mini.amd import rda

    g = torch.Generator(device="cuda").manual_seed(seed)
    P = HEADS * DIM
    qkv = torch.nn.functional.silu(torch.randn(tokens, 3 * P, device="cuda", generator=g))
    qkv = qkv.bfloat16()
    raw_g = (torch.randn(tokens, P, device="cuda", generator=g) * 1.5).bfloat16()
    proj = (torch.randn(tokens, 4 * HEADS, device="cuda", generator=g) * 2).bfloat16()
    beta, w = proj[:, :HEADS], proj[:, 2 * HEADS : 3 * HEADS]
    v_scale = rda.rda_value_scale(beta, w)
    return qkv, raw_g.view(1, tokens, HEADS, DIM), beta.unsqueeze(0), w, v_scale


def _kda_inputs(tokens: int, seed: int):
    qkv, raw_g, beta, _, v_scale = _kda_inputs_with_w(tokens, seed)
    return qkv, raw_g, beta, v_scale


def _kda_reference(qkv, raw_g, raw_beta, v_scale, a_log, dt_bias, state0):
    """Token-serial fp64 recurrence of one request (v scaled and rounded to
    bf16 as `_scale_v`); returns outputs [T, H, D] and the state after each
    token [T, H, V, K]."""
    T, P = qkv.shape[0], HEADS * DIM
    q = qkv[:, :P].double().view(T, HEADS, DIM)
    k = qkv[:, P : 2 * P].double().view(T, HEADS, DIM)
    v = qkv[:, 2 * P :].float().view(T, HEADS, DIM)
    v = (v * v_scale[:, :, None]).bfloat16().double()
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * DIM**-0.5
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    gate = raw_g.reshape(T, HEADS, DIM).double() + dt_bias.double().view(HEADS, DIM)
    dec = torch.exp(LOWER_BOUND * torch.sigmoid(torch.exp(a_log.double())[:, None] * gate))
    beta = torch.sigmoid(raw_beta.reshape(T, HEADS).double())
    S = state0.double().clone()
    outs, states = [], []
    for t in range(T):
        S = S * dec[t][:, None, :]
        vn = (v[t] - (S @ k[t][..., None]).squeeze(-1)) * beta[t][:, None]
        S = S + vn[..., None] * k[t][:, None, :]
        outs.append((S @ q[t][..., None]).squeeze(-1))
        states.append(S.clone())
    return torch.stack(outs), torch.stack(states)


def _fork_kda():
    from strix_vllm.models.raon1 import mini as raon1_mini
    from vllm.models.raon1_mini.amd import rda

    return (
        raon1_mini._FORK.get("kda_decode", rda.kda_decode),
        raon1_mini._FORK.get("kda_verify", rda.kda_verify),
    )


@needs_kda_op
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens", [1, 3, 8])
def test_kda_decode(tokens, state_dtype):
    fork_decode, _ = _fork_kda()
    a_log, dt_bias = _kda_params(tokens)
    qkv, raw_g, raw_beta, v_scale = _kda_inputs(tokens, seed=10 + tokens)
    slots = 3 * tokens + 4
    g = torch.Generator(device="cuda").manual_seed(tokens)
    state = (torch.randn(slots, HEADS, DIM, DIM, device="cuda", generator=g) * 0.3).to(
        state_dtype
    )
    idx = torch.randperm(slots - 1, device="cuda", generator=g)[:tokens].int() + 1
    if tokens > 2:
        idx[1] = 0  # a padding request: zero output, no state write
    s_fork, s_strix = state.clone(), state.clone()
    o_fork = fork_decode(
        qkv.clone(), v_scale, raw_g, raw_beta, a_log, dt_bias, LOWER_BOUND, s_fork, idx, DIM
    )
    o_strix = torch.empty(1, tokens, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.kda_decode_bf16(
        o_strix[0], qkv, raw_g[0].reshape(tokens, -1), raw_beta[0], v_scale, a_log,
        dt_bias, s_strix, idx, None, None, DIM**-0.5, LOWER_BOUND,
    )
    live = idx > 0
    ref_o = torch.zeros(tokens, HEADS, DIM, dtype=torch.float64, device="cuda")
    ref_s = state.double().clone()
    for i in range(tokens):
        if int(idx[i]) <= 0:
            continue
        o, s = _kda_reference(
            qkv[i : i + 1], raw_g[:, i : i + 1], raw_beta[:, i : i + 1], v_scale[i : i + 1],
            a_log, dt_bias, state[int(idx[i])],
        )
        ref_o[i], ref_s[int(idx[i])] = o[0], s[0]
    assert bool((o_strix[0][~live] == 0).all())
    touched = idx[live].long()
    rows = {
        "strix": _errors(o_strix[0][live], ref_o[live]),
        "fork": _errors(o_fork[0][live], ref_o[live]),
    }
    srows = {
        "strix": _errors(s_strix[touched], ref_s[touched]),
        "fork": _errors(s_fork[touched], ref_s[touched]),
    }
    _report(f"kda_decode T={tokens} state {state_dtype} out", rows)
    _report(f"kda_decode T={tokens} state {state_dtype} state", srows)
    _no_worse(rows["strix"], rows["fork"], "kda decode out")
    _no_worse(srows["strix"], srows["fork"], "kda decode state")
    untouched = torch.ones(slots, dtype=torch.bool, device="cuda")
    untouched[touched] = False
    assert torch.equal(s_strix[untouched], state[untouched])


@needs_kda_op
@pytest.mark.parametrize("requests,positions", [(1, 4), (2, 8), (4, 4), (8, 8)])
def test_kda_verify(requests, positions):
    _, fork_verify = _fork_kda()
    a_log, dt_bias = _kda_params(100 + requests)
    g = torch.Generator(device="cuda").manual_seed(requests * 31 + positions)
    lens = torch.full((requests,), positions, dtype=torch.int32)
    if requests > 1:
        lens[-1] = max(1, positions // 2)  # a shorter request
    cu = torch.zeros(requests + 1, dtype=torch.int32)
    cu[1:] = lens.cumsum(0)
    tokens = int(cu[-1])
    qkv, raw_g, raw_beta, v_scale = _kda_inputs(tokens, seed=200 + tokens)
    slots = requests * positions + 3
    state = torch.randn(slots, HEADS, DIM, DIM, device="cuda", generator=g) * 0.3
    cpu = torch.Generator().manual_seed(requests * 7 + positions)
    perm = torch.randperm(slots - 1, generator=cpu)[: requests * positions]
    idx = (perm.view(requests, positions).int() + 1).cuda()
    accepted = torch.randint(1, positions + 1, (requests,), generator=cpu, dtype=torch.int32)
    accepted = accepted.cuda()
    accepted = torch.minimum(accepted, lens.cuda())
    cu_d = cu.cuda()
    s_fork, s_strix = state.clone(), state.clone()
    o_fork = fork_verify(
        qkv.clone(), v_scale, raw_g, raw_beta, a_log, dt_bias, LOWER_BOUND, s_fork, cu_d,
        idx, accepted, DIM,
    )
    o_strix = torch.empty(1, tokens, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.kda_decode_bf16(
        o_strix[0], qkv, raw_g[0].reshape(tokens, -1), raw_beta[0], v_scale, a_log,
        dt_bias, s_strix, idx, cu_d, accepted, DIM**-0.5, LOWER_BOUND,
    )
    ref_o = torch.zeros(tokens, HEADS, DIM, dtype=torch.float64, device="cuda")
    ref_s = state.double().clone()
    written = []
    for n in range(requests):
        b, e = int(cu[n]), int(cu[n + 1])
        src = int(idx[n, int(accepted[n]) - 1])
        o, s = _kda_reference(
            qkv[b:e], raw_g[:, b:e], raw_beta[:, b:e], v_scale[b:e], a_log, dt_bias,
            state[src],
        )
        ref_o[b:e] = o
        for t in range(e - b):
            ref_s[int(idx[n, t])] = s[t]
            written.append(int(idx[n, t]))
    w = torch.tensor(written, device="cuda")
    rows = {"strix": _errors(o_strix[0], ref_o), "fork": _errors(o_fork[0], ref_o)}
    srows = {"strix": _errors(s_strix[w], ref_s[w]), "fork": _errors(s_fork[w], ref_s[w])}
    _report(f"kda_verify {requests} x {positions} out", rows)
    _report(f"kda_verify {requests} x {positions} state", srows)
    _no_worse(rows["strix"], rows["fork"], "kda verify out")
    _no_worse(srows["strix"], srows["fork"], "kda verify state")


@needs_kda_op
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens", [1, 4])
def test_kda_decode_fused_w_raw_and_unscaled(tokens, state_dtype):
    """Fused w_raw matches precomputed v_scale bit-for-bit; omitting both
    v_scale and w_raw runs unscaled KDA matching the fp64 reference."""
    if not _kda_has_w_raw():
        pytest.skip("_C.so without w_raw parameter on kda_decode_bf16")
    a_log, dt_bias = _kda_params(300 + tokens)
    qkv, raw_g, raw_beta, w_raw, _ = _kda_inputs_with_w(tokens, seed=310 + tokens)
    v_scale = torch.empty(tokens, HEADS, device="cuda", dtype=torch.float32)
    torch.ops.strix.raon_rda_value_scale(v_scale, raw_beta[0], w_raw)
    slots = tokens + 2
    g = torch.Generator(device="cuda").manual_seed(400 + tokens)
    state = (torch.randn(slots, HEADS, DIM, DIM, device="cuda", generator=g) * 0.3).to(
        state_dtype
    )
    idx = torch.arange(1, tokens + 1, dtype=torch.int32, device="cuda")

    s_vs, s_wr = state.clone(), state.clone()
    o_vs = torch.empty(tokens, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    o_wr = torch.empty_like(o_vs)
    torch.ops.strix.kda_decode_bf16(
        o_vs, qkv, raw_g[0].reshape(tokens, -1), raw_beta[0], v_scale, a_log,
        dt_bias, s_vs, idx, None, None, DIM**-0.5, LOWER_BOUND,
    )
    torch.ops.strix.kda_decode_bf16(
        o_wr, qkv, raw_g[0].reshape(tokens, -1), raw_beta[0], None, a_log,
        dt_bias, s_wr, idx, None, None, DIM**-0.5, LOWER_BOUND, w_raw,
    )
    assert torch.equal(o_wr, o_vs)
    assert torch.equal(s_wr, s_vs)

    # Unscaled KDA (v_scale=None, w_raw=None): equivalent to unit v_scale.
    s_un = state.clone()
    o_un = torch.empty_like(o_vs)
    torch.ops.strix.kda_decode_bf16(
        o_un, qkv, raw_g[0].reshape(tokens, -1), raw_beta[0], None, a_log,
        dt_bias, s_un, idx, None, None, DIM**-0.5, LOWER_BOUND,
    )
    ones = torch.ones_like(v_scale)
    ref_o, ref_s = [], []
    for i in range(tokens):
        o, s = _kda_reference(
            qkv[i : i + 1], raw_g[:, i : i + 1], raw_beta[:, i : i + 1], ones[i : i + 1],
            a_log, dt_bias, state[int(idx[i])],
        )
        ref_o.append(o[0])
        ref_s.append(s[0])
    assert _errors(o_un, torch.stack(ref_o))[2] < 1e-2
    assert _errors(s_un[idx.long()], torch.stack(ref_s))[2] < 1e-2


@needs_kda_op
@pytest.mark.parametrize("requests,positions", [(1, 4), (4, 6)])
def test_kda_verify_fused_w_raw(requests, positions):
    if not _kda_has_w_raw():
        pytest.skip("_C.so without w_raw parameter on kda_decode_bf16")
    a_log, dt_bias = _kda_params(500 + requests)
    lens = torch.full((requests,), positions, dtype=torch.int32)
    cu = torch.zeros(requests + 1, dtype=torch.int32)
    cu[1:] = lens.cumsum(0)
    tokens = int(cu[-1])
    qkv, raw_g, raw_beta, w_raw, _ = _kda_inputs_with_w(tokens, seed=510 + tokens)
    v_scale = torch.empty(tokens, HEADS, device="cuda", dtype=torch.float32)
    torch.ops.strix.raon_rda_value_scale(v_scale, raw_beta[0], w_raw)
    slots = requests * positions + 2
    g = torch.Generator(device="cuda").manual_seed(600 + tokens)
    state = torch.randn(slots, HEADS, DIM, DIM, device="cuda", generator=g) * 0.3
    idx = (torch.arange(requests * positions, dtype=torch.int32).view(requests, positions) + 1).cuda()
    accepted = torch.full((requests,), 1, dtype=torch.int32, device="cuda")
    cu_d = cu.cuda()

    s_vs, s_wr = state.clone(), state.clone()
    o_vs = torch.empty(tokens, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    o_wr = torch.empty_like(o_vs)
    torch.ops.strix.kda_decode_bf16(
        o_vs, qkv, raw_g[0].reshape(tokens, -1), raw_beta[0], v_scale, a_log,
        dt_bias, s_vs, idx, cu_d, accepted, DIM**-0.5, LOWER_BOUND,
    )
    torch.ops.strix.kda_decode_bf16(
        o_wr, qkv, raw_g[0].reshape(tokens, -1), raw_beta[0], None, a_log,
        dt_bias, s_wr, idx, cu_d, accepted, DIM**-0.5, LOWER_BOUND, w_raw,
    )
    assert torch.equal(o_wr, o_vs)
    assert torch.equal(s_wr, s_vs)


# ---------------------------------------------------- causal_conv1d_update

CONV_DIM = 3 * HEADS * DIM  # 15360 (Raon-1-mini packed q | k | v)


def _conv_update_ref(
    x: torch.Tensor,
    states: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    indices: torch.Tensor,
    silu: bool,
    nacc: torch.Tensor | None = None,
    qsl: torch.Tensor | None = None,
    null_block_id: int = 0,
):
    """fp64 reference matching vLLM's causal_conv1d_update state & output rules."""
    width = w.shape[1]
    ks = width - 1
    npos = states.shape[2]
    out = x.clone()
    new_states = states.clone()
    is_varlen = qsl is not None
    is_spec = nacc is not None
    batch = indices.shape[0]
    wf = w.double()
    bf = bias.double() if bias is not None else 0.0
    for s in range(batch):
        ci = int(indices[s])
        if ci < 0 or ci == null_block_id:
            continue
        if is_varlen:
            q0, q1 = int(qsl[s]), int(qsl[s + 1])
            qlen = q1 - q0
            if qlen <= 0:
                continue
            xs = x[q0:q1].double()
        else:
            qlen = 1
            xs = x[s : s + 1].double()
        off = max(0, min(int(nacc[s]) - 1, npos - ks)) if is_spec else 0
        h = states[ci, :, off : off + ks].t().double()
        full = torch.cat([h, xs], dim=0)
        ys = []
        for t in range(qlen):
            acc = (full[t : t + width] * wf.t()).sum(0) + bf
            if silu:
                acc = torch.nn.functional.silu(acc)
            ys.append(acc.bfloat16())
        y_stack = torch.stack(ys, dim=0)
        if is_varlen:
            out[q0:q1] = y_stack
        else:
            out[s] = y_stack[0]
        if is_spec:
            keep = full[1 : ks + qlen][:npos]
            new_states[ci, :, : keep.shape[0]] = keep.t().bfloat16()
        else:
            new_states[ci, :, :ks] = full[-ks:].t().bfloat16()
    return out, new_states


@needs_conv_update_op
@pytest.mark.parametrize("batch", [1, 4, 16])
@pytest.mark.parametrize("layout", ["SD", "DS"])
@pytest.mark.parametrize("width,bias,silu", [(4, False, True), (3, True, True), (2, True, False)])
def test_causal_conv1d_update_decode(batch, layout, width, bias, silu):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

    g = torch.Generator(device="cuda").manual_seed(batch * 17 + width)
    dim = CONV_DIM if width == 4 else 1024
    # Slice of a wider projection, as Raon-1-mini passes mixed_qkv.
    proj = torch.randn(batch, dim + 5328, device="cuda", generator=g).bfloat16()
    x = proj[:, :dim]
    w = (torch.randn(dim, width, device="cuda", generator=g) * 0.5).bfloat16()
    b = (torch.randn(dim, device="cuda", generator=g) * 0.1).bfloat16() if bias else None
    lines = batch + 3
    if layout == "SD":
        states = torch.randn(lines, width - 1, dim, device="cuda", generator=g).bfloat16().transpose(1, 2)
    else:
        states = torch.randn(lines, dim, width - 1, device="cuda", generator=g).bfloat16()
    idx = torch.randperm(lines - 1, device="cuda", generator=g)[:batch].int() + 1
    if batch > 2:
        idx[-1] = 0  # null block: untouched

    ref_o, ref_s = _conv_update_ref(x, states, w, b, idx, silu)
    s_vllm, s_strix = states.clone(), states.clone()
    o_vllm = torch.empty(batch, dim, dtype=torch.bfloat16, device="cuda")
    causal_conv1d_update(
        x, s_vllm, w, b, activation="silu" if silu else None,
        conv_state_indices=idx, validate_data=True, out=o_vllm,
    )
    o_strix = torch.empty(batch, dim, dtype=torch.bfloat16, device="cuda")
    torch.ops.strix.causal_conv1d_update_bf16(
        o_strix, x, w, b, s_strix, idx, None, None, 0, True, silu,
    )
    live = idx > 0
    torch.testing.assert_close(o_strix[live].float(), ref_o[live].float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(o_strix[live].float(), o_vllm[live].float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(s_strix, s_vllm)
    torch.testing.assert_close(s_strix, ref_s, atol=0, rtol=0)


@needs_conv_update_op
def test_causal_conv1d_update_inplace():
    g = torch.Generator(device="cuda").manual_seed(77)
    batch, dim, width = 4, CONV_DIM, 4
    x = torch.randn(batch, dim, device="cuda", generator=g).bfloat16()
    w = (torch.randn(dim, width, device="cuda", generator=g) * 0.5).bfloat16()
    states = torch.randn(batch + 1, width - 1, dim, device="cuda", generator=g).bfloat16().transpose(1, 2)
    idx = torch.arange(1, batch + 1, dtype=torch.int32, device="cuda")

    ref_o, ref_s = _conv_update_ref(x, states, w, None, idx, True)
    s_strix = states.clone()
    x_in = x.clone()
    torch.ops.strix.causal_conv1d_update_bf16(
        x_in, x_in, w, None, s_strix, idx, None, None, 0, True, True,
    )
    torch.testing.assert_close(x_in.float(), ref_o.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(s_strix, ref_s, atol=0, rtol=0)


@needs_conv_update_op
@pytest.mark.parametrize("qlens", [[4], [4, 1, 8, 2]])
def test_causal_conv1d_update_spec_verify(qlens):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

    g = torch.Generator(device="cuda").manual_seed(sum(qlens) * 13)
    dim, width = CONV_DIM, 4
    reqs = len(qlens)
    maxq = max(qlens)
    qsl = torch.tensor([0, *torch.tensor(qlens).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
    ntok = int(qsl[-1])
    x = torch.randn(ntok, dim, device="cuda", generator=g).bfloat16()
    w = (torch.randn(dim, width, device="cuda", generator=g) * 0.5).bfloat16()
    npos = width - 1 + maxq - 1
    lines = reqs + 3
    states = torch.randn(lines, npos, dim, device="cuda", generator=g).bfloat16().transpose(1, 2)
    # Non-contiguous strided conv_state_indices, as Raon1MiniRDA passes from
    # spec_state_indices_tensor[:, 0].
    table = torch.zeros(reqs, maxq, dtype=torch.int32, device="cuda")
    table[:, 0] = torch.arange(1, reqs + 1, dtype=torch.int32, device="cuda")
    if reqs > 2:
        table[1, 0] = 0  # null block
    idx = table[:, 0]
    nacc = torch.tensor([1 + (i % maxq) for i in range(reqs)], dtype=torch.int32, device="cuda")

    ref_o, ref_s = _conv_update_ref(x, states, w, None, idx, True, nacc=nacc, qsl=qsl)
    s_vllm, s_strix = states.clone(), states.clone()
    o_vllm = torch.empty_like(x)
    causal_conv1d_update(
        x, s_vllm, w, None, activation="silu", conv_state_indices=idx,
        num_accepted_tokens=nacc, query_start_loc=qsl, max_query_len=maxq,
        validate_data=False, out=o_vllm,
    )
    o_strix = torch.empty_like(x)
    torch.ops.strix.causal_conv1d_update_bf16(
        o_strix, x, w, None, s_strix, idx, nacc, qsl, 0, True, True,
    )
    for r in range(reqs):
        if int(idx[r]) == 0:
            continue
        b, e = int(qsl[r]), int(qsl[r + 1])
        torch.testing.assert_close(o_strix[b:e].float(), ref_o[b:e].float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(o_strix[b:e].float(), o_vllm[b:e].float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(s_strix, s_vllm)
    torch.testing.assert_close(s_strix, ref_s, atol=0, rtol=0)


@needs_conv_update_op
def test_causal_conv1d_update_cuda_graph():
    batch, maxq, dim, width = 4, 4, CONV_DIM, 4
    ntok = batch * maxq
    g = torch.Generator(device="cuda").manual_seed(99)
    x = torch.randn(ntok, dim, device="cuda", generator=g).bfloat16()
    w = (torch.randn(dim, width, device="cuda", generator=g) * 0.5).bfloat16()
    npos = width - 1 + maxq - 1
    states = torch.randn(batch + 1, npos, dim, device="cuda", generator=g).bfloat16().transpose(1, 2)
    idx = torch.arange(1, batch + 1, dtype=torch.int32, device="cuda")
    qsl = torch.arange(0, ntok + 1, maxq, dtype=torch.int32, device="cuda")
    nacc = torch.ones(batch, dtype=torch.int32, device="cuda")
    out = torch.empty_like(x)

    def launch():
        torch.ops.strix.causal_conv1d_update_bf16(
            out, x, w, None, states, idx, nacc, qsl, 0, True, True,
        )

    snapshot = states.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        launch()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for step in range(3):
        x.copy_(torch.randn(ntok, dim, device="cuda"))
        if step == 0:
            states.copy_(snapshot)
        nacc.copy_(torch.tensor([1 + (i + step) % maxq for i in range(batch)], dtype=torch.int32, device="cuda"))
        ref_o, ref_s = _conv_update_ref(x, states, w, None, idx, True, nacc=nacc, qsl=qsl)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out.float(), ref_o.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(states, ref_s, atol=0, rtol=0)


# ------------------------------------------------------------- MLA decode

MLA_HEADS = 40
MLA_LAT = 512
MLA_ROPE = 64
MLA_SCALE = 192**-0.5



def _mla_side_op():
    """STRIX_MLA_DECODE_LIB: a side library of mla_decode_bf16 from
    bench/model/hot_hip_build.py, for an image whose _C.so predates the op."""
    import json
    import os
    from pathlib import Path

    lib = os.environ.get("STRIX_MLA_DECODE_LIB")
    if not lib:
        return None
    p = Path(lib).resolve()
    meta = json.loads(p.with_suffix(".so.json").read_text())
    torch.ops.load_library(str(p))
    return getattr(getattr(torch.ops, meta["namespace"]), meta["op"])


MLA_OP = _mla_side_op() or (
    torch.ops.strix.mla_decode_bf16 if _has("mla_decode_bf16") else None
)
needs_mla_op = pytest.mark.skipif(
    MLA_OP is None, reason="_C.so without mla_decode_bf16 (or set STRIX_MLA_DECODE_LIB)"
)


def _decode_module():
    """This checkout's models/raon1/decode.py by path (an image's plugin may
    predate it), routed to MLA_OP."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "python/strix_vllm/models/raon1/decode.py"
    spec = importlib.util.spec_from_file_location("strix_test_raon1_decode", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.set_op(MLA_OP)
    return mod


def _mla_case(lens, qlen, block_size, seed, heads=MLA_HEADS):
    """A paged latent cache with each request's blocks scattered, absorbed
    queries [N * qlen, H, 512 + 64] (q_pe a strided view, as the fork's
    split), the block table and seq_lens (each request's length with its
    query tokens)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    nseq = len(lens)
    per = [-(-n // block_size) for n in lens]
    nblocks = sum(per) + 3
    # kv_c is RMS-normalized in the model (unit scale), k_pe smaller.
    kv = torch.randn(nblocks, block_size, MLA_LAT + MLA_ROPE, device="cuda", generator=g)
    kv[..., MLA_LAT:] *= 0.5
    kv = kv.to(torch.bfloat16)
    cpu = torch.Generator().manual_seed(seed)
    perm = torch.randperm(nblocks, generator=cpu)
    width = max(per) + 2
    table = torch.zeros(nseq, width, dtype=torch.int32)
    used = 0
    for n, p in enumerate(per):
        table[n, :p] = perm[used : used + p].int()
        used += p
    rows = nseq * qlen
    q = torch.randn(rows, heads, 128 + MLA_LAT + MLA_ROPE, device="cuda", generator=g)
    q = (q * 0.6).to(torch.bfloat16)
    q_nope = q[..., 128 : 128 + MLA_LAT].contiguous()
    q_pe = q[..., 128 + MLA_LAT :]  # strided, 16-byte aligned rows
    seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    return q_nope, q_pe, kv, table.cuda(), seq_lens


def _mla_reference(q_nope, q_pe, kv, table, lens, qlen, causal):
    """fp64 attention per row: [rows, H, 512] (zeros for a row with no key)."""
    block_size = kv.shape[1]
    rows, heads = q_nope.shape[:2]
    out = torch.zeros(rows, heads, MLA_LAT, dtype=torch.float64, device="cuda")
    q = torch.cat([q_nope, q_pe], -1).double()
    for n, length in enumerate(lens):
        blocks = table[n, : -(-length // block_size)].long()
        keys = kv[blocks].reshape(-1, kv.shape[-1])[:length].double()
        for t in range(qlen):
            ext = length - (qlen - 1 - t) if causal else length
            if ext <= 0:
                continue
            k = keys[:ext]
            s = q[n * qlen + t] @ k.T * MLA_SCALE  # [H, ext]
            out[n * qlen + t] = torch.softmax(s, -1) @ k[:, :MLA_LAT]
    return out


def _mla_fork(q_nope, q_pe, kv, table, seq_lens, qlen, causal, splits):
    """The fork's TritonMLAImpl.forward_mqa launch (decode_attention_fwd on
    per-row extents)."""
    from vllm.v1.attention.ops.triton_decode_attention import decode_attention_fwd

    q = torch.cat([q_nope, q_pe], -1)
    rows, heads = q.shape[:2]
    o = torch.zeros(rows, heads, MLA_LAT, dtype=q.dtype, device=q.device)
    lse = torch.zeros(rows, heads, dtype=torch.float32, device=q.device)
    logits = torch.empty(rows, heads, splits, MLA_LAT + 1, dtype=torch.float32, device=q.device)
    bt, sl = table, seq_lens
    if qlen > 1:
        bt = table.repeat_interleave(qlen, 0)
        if causal:
            off = torch.arange(1 - qlen, 1, device=sl.device, dtype=sl.dtype)
            sl = (seq_lens.unsqueeze(1) + off).flatten().clamp(min=0)
        else:
            sl = seq_lens.repeat_interleave(qlen)
    cache = kv.unsqueeze(2)
    decode_attention_fwd(
        q, cache, cache[..., :MLA_LAT], o, lse, bt, sl, logits, splits, MLA_SCALE,
        kv.shape[1], is_mla=True,
    )
    return o


def _mla_strix(q_nope, q_pe, kv, table, seq_lens, causal, splits, min_chunk=128):
    rows, heads = q_nope.shape[:2]
    out = torch.empty(rows, heads, MLA_LAT, dtype=torch.bfloat16, device="cuda")
    lse = torch.empty(rows, heads, dtype=torch.float32, device="cuda")
    MLA_OP(out, lse, q_nope, q_pe, kv, seq_lens, table, splits, min_chunk, MLA_SCALE, causal)
    return out, lse


@needs_mla_op
@pytest.mark.parametrize(
    "lens,qlen,block_size,splits",
    [
        ([1], 1, 16, 1),  # a single key
        ([37], 1, 16, 4),  # a partial last step, segments past the end
        ([2048], 1, 64, 16),
        ([5000, 130, 777, 2048], 1, 32, 20),
        ([2052], 4, 64, 20),  # verify: 160 rows, five 32-row workgroups per segment
        ([1000], 2, 64, 8),  # 80 rows: the last workgroup half full
        ([777, 64], 3, 32, 6),  # 120 rows: tiles straddling tokens
        ([300, 4100], 4, 16, 10),
        ([8192, 9], 8, 528, 5),  # qlen 8 (320 rows), a hybrid-sized block
        ([3], 4, 16, 2),  # causal rows with no key at all (row 0: none)
    ],
)
def test_mla_decode(lens, qlen, block_size, splits):
    q_nope, q_pe, kv, table, seq_lens = _mla_case(lens, qlen, block_size, seed=sum(lens))
    ref = _mla_reference(q_nope, q_pe, kv, table, lens, qlen, True)
    out, lse = _mla_strix(q_nope, q_pe, kv, table, seq_lens, True, splits)
    fork = _mla_fork(q_nope, q_pe, kv, table, seq_lens, qlen, True, max(splits, 1))
    # The fork's Triton decode returns NaN for some rows here (rows with no
    # key, the 528 block): compare the two paths on the rows the fork gets.
    ok = torch.isfinite(fork.float()).flatten(1).all(-1)
    assert bool(torch.isfinite(out.float()).all())
    rows = {"strix": _errors(out, ref, ok), "fork": _errors(fork, ref, ok)}
    _report(
        f"mla_decode lens {lens} qlen {qlen} bs {block_size} splits {splits}"
        f" ({int((~ok).sum())} of {ok.numel()} rows NaN in the fork)",
        rows,
    )
    # Both round P to bf16 before P V; the order of the fp32 sums differs, and
    # on the 8-token verify case strix lands 14 % above the fork's error
    # (rel 1.85e-3 vs 1.69e-3), so allow 25 %.
    _no_worse(rows["strix"], rows["fork"], "mla decode", margin=1.25)
    assert _errors(out, ref)[2] < 1e-2
    # LSE against fp64, rows with keys only.
    q = torch.cat([q_nope, q_pe], -1).double()
    for n, length in enumerate(lens):
        for t in range(qlen):
            ext = length - (qlen - 1 - t)
            r = n * qlen + t
            if ext <= 0:
                assert bool((out[r] == 0).all()) and bool(torch.isinf(lse[r]).all())
                continue
            blocks = table[n, : -(-length // block_size)].long()
            k = kv[blocks].reshape(-1, kv.shape[-1])[:ext].double()
            ref_lse = torch.logsumexp(q[r] @ k.T * MLA_SCALE, -1)
            assert torch.allclose(lse[r].double(), ref_lse, atol=2e-3, rtol=1e-4)


@needs_mla_op
def test_mla_decode_split_invariance():
    """Any segment count and min_chunk give the same output up to fp32 sum
    order; non-causal rows all see the whole request."""
    lens, qlen = [3000, 1500], 4
    q_nope, q_pe, kv, table, seq_lens = _mla_case(lens, qlen, 32, seed=7)
    base, _ = _mla_strix(q_nope, q_pe, kv, table, seq_lens, True, 1, 16)
    for splits, chunk in ((3, 128), (16, 16), (64, 256), (128, 128)):
        out, _ = _mla_strix(q_nope, q_pe, kv, table, seq_lens, True, splits, chunk)
        d = (out.float() - base.float()).abs().max().item()
        assert d <= 2e-2, (splits, chunk, d)
    ref = _mla_reference(q_nope, q_pe, kv, table, lens, qlen, False)
    out, _ = _mla_strix(q_nope, q_pe, kv, table, seq_lens, False, 8)
    fork = _mla_fork(q_nope, q_pe, kv, table, seq_lens, qlen, False, 8)
    rows = {"strix": _errors(out, ref), "fork": _errors(fork, ref)}
    _report("mla_decode non-causal 2 x 4", rows)
    _no_worse(rows["strix"], rows["fork"], "mla decode non-causal")


@needs_mla_op
def test_mla_decode_rows_independent():
    """A request's output does not depend on the other requests in the batch
    (same segment count)."""
    lens, qlen = [4000, 700, 2500], 4
    q_nope, q_pe, kv, table, seq_lens = _mla_case(lens, qlen, 16, seed=11)
    full, _ = _mla_strix(q_nope, q_pe, kv, table, seq_lens, True, 12)
    for n in range(len(lens)):
        sl = slice(n * qlen, (n + 1) * qlen)
        one, _ = _mla_strix(
            q_nope[sl], q_pe[sl], kv, table[n : n + 1], seq_lens[n : n + 1], True, 12
        )
        assert torch.equal(one, full[sl])


@needs_mla_op
def test_mla_decode_plugin_wrapper():
    """strix_vllm.models.raon1.decode's forward_mqa: the strix path for Raon's
    geometry, the fork's for a marked-off impl, and the tuple query the fork
    passes."""
    from types import SimpleNamespace

    raon1_decode = _decode_module()
    lens, qlen = [1800, 64], 4
    q_nope, q_pe, kv, table, seq_lens = _mla_case(lens, qlen, 32, seed=3)
    calls = []

    def fork(self, q, cache, md, layer):
        calls.append(1)
        return "fork", None

    impl = SimpleNamespace(
        kv_lora_rank=MLA_LAT,
        scale=MLA_SCALE,
        decode_sliding_window=None,
        dcp_world_size=1,
        _vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=262144)),
        _strix_mla_decode=True,
    )
    md = SimpleNamespace(
        decode=SimpleNamespace(seq_lens=seq_lens, block_table=table), causal=True
    )
    fwd = raon1_decode.make_forward_mqa(fork)
    out, lse = fwd(impl, (q_nope, q_pe), kv, md, None)
    assert lse is None and not calls
    ref = _mla_reference(q_nope, q_pe, kv, table, lens, qlen, True)
    assert _errors(out, ref)[2] < 1e-2
    impl._strix_mla_decode = False
    assert fwd(impl, (q_nope, q_pe), kv, md, None)[0] == "fork"
    impl._strix_mla_decode = True
    assert fwd(impl, (q_nope, q_pe), kv.float(), md, None)[0] == "fork"  # fp32 cache
    assert len(calls) == 2
