# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini's libstrix paths against the strix-vllm fork's own (stock) path
and an fp32 / fp64 reference without the intermediate bf16 roundings:

- `raon1_moe` (routed experts + shared output + steering): the decode path
  (route + GEMV + combine, 1 / 3 / 8 / 16 tokens) and the layout path (the
  fork's routing on the Inkling2 expert kernels, 64 / 2048 tokens);
- `raon1_route`: experts and weights against the fork's `select_experts`;
- `gdn_conv` on the packed q|k|v conv (a column slice of the in_proj output);
- `rms_norm_gated` with the sigmoid gate;
- `mhc`: `strix::mhc_pre_bf16`, `mhc_post_pre_bf16`, `mhc_post_bf16` against
  the fork's torch `RaonMHC` (route, aggregate + RMSNorm, mix).

Each prints max / mean abs and relative (norm) error of strix and stock
against the reference; strix must be no worse than stock (a 10 % margin for
the sum order). With the checkpoint at RAON_CHECKPOINT (default
/models/Raon-1-mini, or /mnt/8tb-usb/models/Raon-1-mini) the MoE and mHC
tests use one layer's real weights, else random MXFP8 experts with the
checkpoint's scale range and random mHC parameters of its magnitude.

    bench/container/run.sh python -m pytest tests/test_raon1_mini.py -q -s
"""

from __future__ import annotations

import json
import math
import os
import types
from pathlib import Path

import pytest
import strix
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

HIDDEN = 2560
EXPERTS = 128
TOPK = 6
INTER = 1088
LAYER = 13  # an MoE layer (0-based), steered in the release (12, 14, ...: no)
MHC_LAYER = 5
MARGIN = 1.10


def _checkpoint() -> Path | None:
    for p in (
        os.environ.get("RAON_CHECKPOINT"),
        "/models/Raon-1-mini",
        "/mnt/8tb-usb/models/Raon-1-mini",
    ):
        if p and (Path(p) / "model.safetensors.index.json").exists():
            return Path(p)
    return None


def _load(names: list[str]) -> dict[str, torch.Tensor] | None:
    ckpt = _checkpoint()
    if ckpt is None:
        return None
    from safetensors import safe_open

    index = json.loads((ckpt / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    by_file: dict[str, list[str]] = {}
    for n in names:
        by_file.setdefault(index[n], []).append(n)
    out = {}
    for f, ns in by_file.items():
        with safe_open(str(ckpt / f), framework="pt", device="cpu") as h:
            for n in ns:
                out[n] = h.get_tensor(n)
    return out


def _errors(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    d = (out.double() - ref.double()).abs()
    rel = float(d.norm() / ref.double().norm().clamp_min(1e-30))
    return float(d.max()), float(d.mean()), rel


def _report(name: str, rows: dict[str, tuple[float, float, float]]) -> None:
    print(f"\n{name}")
    print(f"  {'path':<8} {'max abs':>11} {'mean abs':>11} {'rel':>11}")
    for path, (mx, mean, rel) in rows.items():
        print(f"  {path:<8} {mx:11.4e} {mean:11.4e} {rel:11.4e}")


def _coef_close(coef: torch.Tensor, coef_s: torch.Tensor) -> None:
    """The routing coefficients agree to fp32 rounding except for tokens
    whose bf16-rounded selector output landed on the other side of a
    rounding boundary (one bf16 step of one z; 2-3 % of tokens measured on
    gfx1151 with the checkpoint's selectors)."""
    d = (coef - coef_s).abs()
    off = (d > 2e-5 + 2e-3 * coef_s.abs()).any(1)
    assert int(off.sum()) <= max(4, 0.05 * off.numel()), f"{int(off.sum())} of {off.numel()} tokens"
    assert float(d.max()) < 0.05


def _no_worse(strix_err, stock_err, what: str) -> None:
    # Mean and relative error; max abs is printed (one element decides it).
    for i, label in ((1, "mean abs"), (2, "rel")):
        assert strix_err[i] <= stock_err[i] * MARGIN + 1e-7, (
            f"{what}: strix {label} {strix_err[i]:.4e} > stock {stock_err[i]:.4e}"
        )


# ------------------------------------------------------------------- MoE


def _e4m3_f32(codes: torch.Tensor) -> torch.Tensor:
    return codes.view(torch.float8_e4m3fn).float()


def _moe_weights():
    """(experts namespace, gate namespace, post-attention norm weight)."""
    from vllm.models.inkling2.amd.ops import triton_bmm

    dev = "cuda"
    prefix = f"model.layers.{LAYER}."
    names = [f"{prefix}moe.gate.weight", f"{prefix}moe.gate.e_score_correction_bias"]
    names.append(f"{prefix}post_attention_layernorm.weight")
    for e in range(EXPERTS):
        for p in ("gate_proj", "up_proj", "down_proj"):
            names += [
                f"{prefix}moe.experts.{e}.{p}.weight",
                f"{prefix}moe.experts.{e}.{p}.weight_scale_inv",
            ]
    loaded = _load(names)
    w13 = torch.empty(EXPERTS, 2 * INTER, HIDDEN, dtype=torch.uint8)
    s13 = torch.empty(EXPERTS, 2 * INTER, HIDDEN // 32, dtype=torch.uint8)
    w2 = torch.empty(EXPERTS, HIDDEN, INTER, dtype=torch.uint8)
    s2 = torch.empty(EXPERTS, HIDDEN, INTER // 32, dtype=torch.uint8)
    if loaded is not None:
        for e in range(EXPERTS):
            g = f"{prefix}moe.experts.{e}."
            for shard, p in ((0, "gate_proj"), (1, "up_proj")):
                w13[e, shard::2] = loaded[g + p + ".weight"].view(torch.uint8)
                s13[e, shard::2] = loaded[g + p + ".weight_scale_inv"].view(torch.uint8)
            w2[e] = loaded[g + "down_proj.weight"].view(torch.uint8)
            s2[e] = loaded[g + "down_proj.weight_scale_inv"].view(torch.uint8)
        router = loaded[names[0]].to(torch.bfloat16)
        bias = loaded[names[1]].float()
        norm_w = loaded[names[2]].to(torch.bfloat16)
    else:
        g = torch.Generator().manual_seed(0)

        def codes(*shape):
            c = torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)
            return torch.where((c & 0x7F) == 0x7F, c ^ 1, c)  # no NaN codes

        w13, w2 = codes(*w13.shape), codes(*w2.shape)
        s13 = torch.randint(113, 121, s13.shape, generator=g, dtype=torch.uint8)
        s2 = torch.randint(113, 121, s2.shape, generator=g, dtype=torch.uint8)
        router = (torch.randn(EXPERTS, HIDDEN, generator=g) * 0.02).bfloat16()
        bias = torch.randn(EXPERTS, generator=g) * 1e-3
        norm_w = (torch.rand(HIDDEN, generator=g) * 0.5 + 0.5).bfloat16()
    experts = types.SimpleNamespace(
        num_experts=EXPERTS,
        topk=TOPK,
        gate_cap=4.0,
        up_cap=25.0,
        nvfp4=False,
        ep_size=1,
        w13_weight=w13.to(dev).view(torch.float8_e4m3fn),
        w13_weight_scale=s13.to(dev),
        w2_weight=w2.to(dev).view(torch.float8_e4m3fn),
        w2_weight_scale=s2.to(dev),
        counts=torch.zeros(EXPERTS, dtype=torch.int32, device=dev),
        expert_bounds=torch.tensor([0, EXPERTS], dtype=torch.int32, device=dev),
    )
    experts.plan = lambda tokens: triton_bmm.expert_plan(tokens, TOPK, EXPERTS)
    gate = types.SimpleNamespace(
        weight=router.to(dev).contiguous(),
        weight_f32=router.float().to(dev),
        e_score_correction_bias=bias.to(dev),
        topk=TOPK,
        renormalize=True,
        route_scale=1.0,
    )
    return experts, gate, norm_w.to(dev), loaded is not None


@pytest.fixture(scope="module")
def moe_weights():
    return _moe_weights()


def _moe_input(tokens: int, norm_w: torch.Tensor, seed: int) -> torch.Tensor:
    """The MoE input as the layer sees it: an RMSNorm output."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, HIDDEN, device="cuda", generator=g) * 3
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * norm_w.float()
    return x.bfloat16()


def _moe_namespace(experts, gate):
    from vllm.models.raon1_mini.amd.moe import Raon1MiniMoE

    ns = types.SimpleNamespace(experts=experts, gate=gate, shared_experts=None)
    ns.route = types.MethodType(Raon1MiniMoE.route, ns)
    return ns


def _stock_routed(experts, gate, x):
    """The fork's `forward_routed` (its own ops: the plugin never patches them)."""
    from vllm.models.raon1_mini.amd.ops import moe as ops

    plan = experts.plan(x.shape[0])
    top, weights = ops.select_experts(
        x, gate.weight_f32, gate.e_score_correction_bias, TOPK, True, 1.0
    )
    r = ops.expert_layout(top, weights, EXPERTS, 0, plan.tile, plan.max_ctas)
    gate_up = ops.w8a16_grouped_gemm(
        x,
        experts.w13_weight,
        experts.w13_weight_scale,
        r.tiles,
        plan.tile,
        plan.max_ctas,
        row_token=r.row_token,
    )
    act = ops.situ_glu_interleaved(gate_up, 4.0, 25.0)
    down = ops.w8a16_grouped_gemm(
        act,
        experts.w2_weight,
        experts.w2_weight_scale,
        r.tiles,
        plan.tile,
        plan.max_ctas,
    )
    return ops.weighted_combine(down, r.src2dst, r.weights), top


def _fp32_routed(experts, gate, x, top):
    """fp32 throughout (no bf16 roundings) for the experts `top` [T, 6]."""
    xf = x.float()
    scores = torch.sigmoid(xf @ gate.weight_f32.t())
    w = scores.gather(1, top)
    w = w / (w.sum(-1, keepdim=True) + 1e-20)
    out = torch.zeros_like(xf)
    for e in top.unique().tolist():
        rows, slot = torch.where(top == e)
        w13 = _e4m3_f32(experts.w13_weight[e].view(torch.uint8)) * torch.exp2(
            experts.w13_weight_scale[e].float() - 127
        ).repeat_interleave(32, 1)
        w2 = _e4m3_f32(experts.w2_weight[e].view(torch.uint8)) * torch.exp2(
            experts.w2_weight_scale[e].float() - 127
        ).repeat_interleave(32, 1)
        gu = xf[rows] @ w13.t()
        g, u = gu[:, 0::2], gu[:, 1::2]
        act = (4 * torch.tanh(g / 4) * torch.sigmoid(g)) * (25 * torch.tanh(u / 25))
        out.index_add_(0, rows, (act @ w2.t()) * w[rows, slot, None])
    return out


@pytest.mark.parametrize("tokens", [1, 3, 8, 16])
def test_route_decode_matches_fork(moe_weights, tokens):
    from strix_vllm.models.raon1 import kernels as K
    from vllm.models.raon1_mini.amd.ops import moe as ops

    _, gate, norm_w, _ = moe_weights
    x = _moe_input(tokens, norm_w, seed=tokens)
    top, weights = ops.select_experts(
        x, gate.weight_f32, gate.e_score_correction_bias, TOPK, True, 1.0
    )
    ids, w = K.route_hip(x, gate.weight, gate.e_score_correction_bias, TOPK, 1.0)
    ids, w = ids.view(tokens, TOPK), w.view(tokens, TOPK)
    same = (ids.long() == top).all(1)
    # A differing token must be a near-tie of the selection keys.
    keys = torch.sigmoid(x.float() @ gate.weight_f32.t()) + gate.e_score_correction_bias
    sorted_keys = keys.sort(-1, descending=True).values
    gap = (sorted_keys[:, TOPK - 1] - sorted_keys[:, TOPK]).abs()
    assert bool((same | (gap < 1e-5)).all()), (ids, top)
    torch.testing.assert_close(w[same], weights[same], rtol=1e-5, atol=1e-7)
    # Called again (the counter was left at zero), the same bits.
    ids2, w2 = K.route_hip(x, gate.weight, gate.e_score_correction_bias, TOPK, 1.0)
    assert torch.equal(ids2.view(tokens, TOPK), ids) and torch.equal(
        w2.view(tokens, TOPK), w
    )


@pytest.mark.parametrize("tokens", [1, 3, 8, 16, 64, 2048])
def test_moe_against_fp32(moe_weights, tokens):
    from strix_vllm.models.raon1 import kernels as K
    from strix_vllm.models.raon1 import mini as raon1_mini
    from strix_vllm.models.raon1 import prefill as raon1_prefill

    experts, gate, norm_w, real = moe_weights
    x = _moe_input(tokens, norm_w, seed=100 + tokens)
    stock, top = _stock_routed(experts, gate, x)
    ref = _fp32_routed(experts, gate, x, top)
    if tokens <= K.HIP_MAX_TOKENS:
        ids, w = K.route_hip(x, gate.weight, gate.e_score_correction_bias, TOPK, 1.0)
        tb = K.expert_tb(tokens)
        act = K.expert_mxfp8(
            x,
            ids,
            experts.w13_weight,
            experts.w13_weight_scale,
            TOPK,
            tb,
            (4.0, 25.0),
        )
        down = K.expert_mxfp8(
            act, ids, experts.w2_weight, experts.w2_weight_scale, 1, tb
        )
        out = K.combine_hip(down, ids, w, TOPK, True)
        keep = (ids.view(tokens, TOPK).long() == top).all(1)
        path = "decode"
    else:
        routed_fn = raon1_mini._routed_layout or raon1_prefill.routed_layout
        down, src2dst, w = routed_fn(_moe_namespace(experts, gate), x)
        out = K.combine_hip(down, src2dst, w.reshape(-1), TOPK, False)
        keep = torch.ones(tokens, dtype=torch.bool, device=x.device)
        path = "layout"
    assert int(keep.sum()) >= tokens - max(1, tokens // 100), "routing differs"
    e_strix = _errors(out[keep], ref[keep])
    e_stock = _errors(stock[keep], ref[keep])
    _report(
        f"raon1_moe {path} T={tokens} ({'checkpoint' if real else 'random'} layer {LAYER})",
        {"strix": e_strix, "stock": e_stock},
    )
    _no_worse(e_strix, e_stock, f"moe T={tokens}")


def test_combine_folds_shared_and_steering():
    from strix_vllm.models.raon1 import kernels as K

    torch.manual_seed(0)
    tokens = 5
    down = torch.randn(tokens * TOPK, HIDDEN, device="cuda").bfloat16()
    ids = torch.randint(0, EXPERTS, (tokens * TOPK,), device="cuda", dtype=torch.int32)
    ids[7] = -1
    w = torch.rand(tokens * TOPK, device="cuda")
    shared = torch.randn(tokens, HIDDEN, device="cuda").bfloat16()
    steer = torch.randn(HIDDEN, device="cuda")
    out = K.combine_hip(down, ids, w, TOPK, True, shared, steer, 0.05)
    rows = down.float().view(tokens, TOPK, HIDDEN) * w.view(tokens, TOPK, 1)
    rows[1, 1] = 0  # slot 7 has no expert
    routed = rows.sum(1).bfloat16()
    want = ((routed + shared).float() + 0.05 * steer).bfloat16()
    assert (out != want).float().mean() < 1e-3
    torch.testing.assert_close(out.float(), want.float(), rtol=1e-2, atol=1e-2)


# ------------------------------------------------------------------- RDA


def _conv_reference(x, w, states, cu, idx, has_init):
    out = torch.empty(x.shape, dtype=torch.float64, device=x.device)
    for n in range(cu.numel() - 1):
        s, e, ci = int(cu[n]), int(cu[n + 1]), int(idx[n])
        init = (
            states[ci].double().t()
            if bool(has_init[n])
            else x.new_zeros(3, x.size(1), dtype=torch.float64)
        )
        full = torch.cat([init, x[s:e].double()])
        for j in range(e - s):
            out[s + j] = F.silu((full[j : j + 4] * w.double().t()).sum(0))
    return out


@pytest.mark.parametrize("lens", [[1], [37], [512, 3, 1500]])
def test_gdn_conv_packed_qkv(lens):
    """The RDA prefill conv: x is the [q | k | v] column slice (15,360 of
    20,688) of the merged in_proj output, transposed; vLLM's conv-state
    layout [lines, 3, dim] viewed as [lines, dim, 3]."""
    from strix_vllm.gdn import _wrap_conv
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn

    torch.manual_seed(0)
    dim, width, t = 3 * 5120, 20688, sum(lens)
    projected = torch.randn(t, width, device="cuda").bfloat16()
    x = projected[:, :dim]
    w = (torch.randn(dim, 4, device="cuda") * 0.5).bfloat16()
    lines = len(lens) + 2
    states = torch.randn(lines, 3, dim, device="cuda").bfloat16().transpose(1, 2)
    cu = torch.tensor(
        [0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32
    ).cuda()
    idx = (torch.arange(len(lens), dtype=torch.int32) + 1).cuda()
    has_init = (torch.arange(len(lens)) % 2 == 0).cuda()
    ref = _conv_reference(x, w, states, cu, idx, has_init)
    outs = {}
    for name, fn in (
        ("strix", _wrap_conv(causal_conv1d_fn)),
        ("stock", causal_conv1d_fn),
    ):
        st = states.clone()
        outs[name] = fn(
            x.transpose(0, 1),
            w,
            None,
            activation="silu",
            conv_states=st,
            has_initial_state=has_init,
            cache_indices=idx,
            query_start_loc=cu,
        ).transpose(0, 1)
        outs[name + "_states"] = st
    e = {k: _errors(outs[k], ref) for k in ("strix", "stock")}
    _report(f"gdn_conv lens={lens}", e)
    _no_worse(e["strix"], e["stock"], "gdn_conv")
    assert torch.equal(outs["strix_states"], outs["stock_states"])


@pytest.mark.parametrize("tokens", [1, 7, 2048])
def test_rms_norm_gated_sigmoid(tokens):
    """The RDA output norm: core output [T * 40, 128], z the g_proj column
    slice of the merged in_proj (reshaped), weight bf16."""
    import vllm.model_executor.layers.layernorm  # noqa: F401  (registers the op)

    torch.manual_seed(0)
    x = torch.randn(tokens * 40, 128, device="cuda").bfloat16() * 0.3
    projected = torch.randn(tokens, 20688, device="cuda").bfloat16() * 2
    z = projected[:, 15360:20480].reshape(-1, 128)
    w = (torch.rand(128, device="cuda") + 0.5).bfloat16()
    eps = 1e-5
    xd, zd = x.double(), z.double()
    ref = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + eps) * w.double()
    ref = ref * torch.sigmoid(zd)
    out = torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(x, z, w, eps, 1)
    stock = torch.ops.vllm.fla_rms_norm_gated(x, z, w, eps, None, True, "sigmoid")
    e = {"strix": _errors(out, ref), "stock": _errors(stock, ref)}
    _report(f"rms_norm_gated sigmoid T={tokens}", e)
    _no_worse(e["strix"], e["stock"], "rms_norm_gated")


@pytest.mark.parametrize("tokens", [1, 5, 2048])
def test_rda_value_scale(tokens):
    """The write-gate value scale on the b / rda_w column slices of the
    merged in_proj output, and v (a column slice of the conv output) times
    it: strix's two launches against the fork's torch ops and fp64."""
    from strix_vllm.models.raon1 import kernels as K
    from vllm.models.raon1_mini.amd import rda

    torch.manual_seed(0)
    heads, d = 40, 128
    projected = (torch.randn(tokens, 20688, device="cuda") * 3).bfloat16()
    beta = projected[:, 20608:20648]
    w = projected[:, 20648:20688]
    conv = torch.randn(tokens, 3 * 5120, device="cuda").bfloat16()
    v = conv[:, 2 * 5120 :]
    bd, wd = beta.double(), w.double()
    scale_r = torch.exp(F.logsigmoid(bd + wd) - F.logsigmoid(bd))
    scale = K.rda_value_scale_hip(beta, w)
    scale_s = rda.rda_value_scale(beta, w)
    e = {"strix": _errors(scale, scale_r), "stock": _errors(scale_s, scale_r)}
    _report(f"rda value scale T={tokens}", e)
    _no_worse(e["strix"], e["stock"], "rda value scale")
    v_r = (v.double().view(tokens, heads, d) * scale_r[..., None]).view(tokens, -1)
    v_strix = K.rda_scale_v_hip(v, scale_s, d)
    v_stock = rda._scale_v(v, scale_s, d)
    assert torch.equal(v_strix, v_stock)
    e = {
        "strix": _errors(K.rda_scale_v_hip(v, scale, d), v_r),
        "stock": _errors(v_stock, v_r),
    }
    _report(f"rda scaled v T={tokens}", e)
    _no_worse(e["strix"], e["stock"], "rda scaled v")


# ------------------------------------------------------------------- mHC


def _mhc_sites():
    """Two fork `RaonMHC` sites (attention, MLP of layer MHC_LAYER) and the
    two RMSNorm weights."""
    from vllm.models.raon1_mini.amd.mhc import RaonMHC

    cfg = types.SimpleNamespace(
        raon_mhc_streams=4,
        hidden_size=HIDDEN,
        raon_mhc_selector_eps=1e-5,
        raon_mhc_post_factor=2.0,
    )
    prefix = f"model.layers.{MHC_LAYER}."
    fields = (
        "phi_pre",
        "phi_post",
        "res.phi_z",
        "alpha_pre",
        "alpha_post",
        "res.alpha_z",
        "b_pre",
        "b_post",
        "res.b_z",
        "res.eta",
    )
    names = [
        f"{prefix}{s}_raon_mhc.{f}" for s in ("self_attn", "mlp") for f in fields
    ] + [f"{prefix}input_layernorm.weight", f"{prefix}post_attention_layernorm.weight"]
    loaded = _load(names)
    g = torch.Generator().manual_seed(1)
    sites, norms = [], []
    for s in ("self_attn", "mlp"):
        site = RaonMHC(cfg)
        for f in fields:
            param, slot = site.field_slot(f)
            dst = param.data if slot is None else param.data[slot]
            if loaded is not None:
                t = loaded[f"{prefix}{s}_raon_mhc.{f}"]
            elif f.startswith("phi") or f == "res.phi_z":
                t = torch.randn(dst.shape, generator=g) * 0.01
            elif f.startswith("alpha") or f == "res.alpha_z":
                t = torch.rand(dst.shape, generator=g) + 0.5
            else:
                t = torch.randn(dst.shape, generator=g)
            site.load_field(f, t.reshape(dst.shape) if dst.dim() else t.reshape(()))
        site = site.cuda()
        site.process_weights_after_loading()
        sites.append(site)
    for n in names[-2:]:
        w = loaded[n] if loaded is not None else torch.rand(HIDDEN, generator=g) + 0.5
        norms.append(
            types.SimpleNamespace(weight=w.to(torch.bfloat16).cuda(), eps=1e-5)
        )
    return sites, norms, loaded is not None


@pytest.fixture(scope="module")
def mhc_sites():
    from strix_vllm.models.raon1 import mini as raon1_mini

    if not raon1_mini._has_mhc_ops():
        pytest.skip("strix built without mhc_bf16")
    return _mhc_sites()


def _mhc_stock(site, norm, stream):
    from vllm.models.raon1_mini.amd.mhc import mhc_aggregate, rms_norm_fp32

    t, n, c = stream.shape
    h_pre, h_post, h_res = site.route(stream.view(t, n * c))
    branch_in = rms_norm_fp32(
        mhc_aggregate(stream.float(), h_pre, stream.dtype), norm.weight, norm.eps
    )
    return torch.cat([h_pre, h_post, h_res.reshape(t, -1)], 1), branch_in


def _mhc_ref(site, norm, stream):
    """fp64, no intermediate rounding."""
    t, n, c = stream.shape
    s = stream.double()
    flat = s.reshape(t, n * c)
    inv = torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + site.eps)
    z = (flat @ site.phi.double().t()) * inv
    tt = site.row_scale.double() * z + site.bias.double()
    h_pre = torch.sigmoid(tt[:, :n])
    h_post = site.post_factor * torch.sigmoid(tt[:, n : 2 * n])
    q, b, eye = site.helmert.double(), site.chart_b.double(), site.eye.double()
    e = torch.einsum("im,bmk,jk->bij", q, tt[:, 2 * n :].reshape(t, n - 1, n - 1), q)
    rho = (-e / b).amax(dim=(-2, -1)).clamp_min(0.0)
    gamma = torch.sigmoid(site.eta.double())
    h_res = (1 - gamma) * eye + gamma * (b + e / (1 + rho)[:, None, None])
    agg = torch.einsum("bn,bnc->bc", h_pre, s)
    branch_in = agg * torch.rsqrt(agg.pow(2).mean(-1, keepdim=True) + norm.eps)
    branch_in = branch_in * norm.weight.double()
    return torch.cat([h_pre, h_post, h_res.reshape(t, -1)], 1), branch_in


def _mix_ref(stream, branch_out, coef):
    t, n, _ = stream.shape
    h_post = coef[:, n : 2 * n].double()
    h_res = coef[:, 2 * n :].double().view(t, n, n)
    return (
        torch.einsum("bij,bjc->bic", h_res, stream.double())
        + h_post[..., None] * branch_out.double()[:, None]
    )


def _streams(tokens: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    # Streams of different scale per channel, as the residual grows them.
    scale = torch.rand(4, HIDDEN, device="cuda", generator=g) * 4 + 0.1
    stream = (
        torch.randn(tokens, 4, HIDDEN, device="cuda", generator=g) * scale
    ).bfloat16()
    branch_out = torch.randn(tokens, HIDDEN, device="cuda", generator=g).bfloat16()
    return stream, branch_out


def _mhc_call(op, *args):
    from strix_vllm.models.raon1 import mini as raon1_mini

    return getattr(raon1_mini, op)(*args)


@pytest.mark.parametrize("tokens", [1, 3, 16, 64, 65, 2048, 8192])
def test_mhc_pre(mhc_sites, tokens):
    sites, norms, real = mhc_sites
    stream, _ = _streams(tokens, seed=tokens)
    coef, branch_in = _mhc_call("mhc_pre", stream, sites[0], norms[0])
    coef_s, branch_s = _mhc_stock(sites[0], norms[0], stream)
    coef_r, branch_r = _mhc_ref(sites[0], norms[0], stream)
    _coef_close(coef, coef_s)
    e = {"strix": _errors(branch_in, branch_r), "stock": _errors(branch_s, branch_r)}
    ec = {"strix": _errors(coef, coef_r), "stock": _errors(coef_s, coef_r)}
    src = "checkpoint" if real else "random"
    _report(f"mhc_pre branch_in T={tokens} ({src} layer {MHC_LAYER})", e)
    _report(f"mhc_pre coef T={tokens}", ec)
    _no_worse(e["strix"], e["stock"], "mhc branch_in")
    # Bitwise away from bf16 rounding boundaries.
    assert (branch_in != branch_s).float().mean() < 0.01


@pytest.mark.parametrize("tokens", [1, 3, 16, 64, 65, 2048])
def test_mhc_post_pre(mhc_sites, tokens):
    from vllm.models.raon1_mini.amd.mhc import mhc_mix

    sites, norms, _ = mhc_sites
    stream, branch_out = _streams(tokens, seed=1000 + tokens)
    coef_in, _ = _mhc_stock(sites[0], norms[0], stream)
    new_stream, coef, branch_in = _mhc_call(
        "mhc_post_pre", stream, branch_out, coef_in, sites[1], norms[1]
    )
    t, n, _ = stream.shape
    h_post, h_res = coef_in[:, n : 2 * n], coef_in[:, 2 * n :].reshape(t, n, n)
    mixed_s = mhc_mix(stream.float(), branch_out, h_post, h_res, stream.dtype)
    mixed_r = _mix_ref(stream, branch_out, coef_in)
    e = {"strix": _errors(new_stream, mixed_r), "stock": _errors(mixed_s, mixed_r)}
    _report(f"mhc_post_pre mixed streams T={tokens}", e)
    _no_worse(e["strix"], e["stock"], "mhc mix")
    assert (new_stream != mixed_s).float().mean() < 0.01
    # The next site's route on the streams as the stock mix rounded them.
    coef_s, branch_s = _mhc_stock(sites[1], norms[1], mixed_s)
    _coef_close(coef, coef_s)
    assert (branch_in != branch_s).float().mean() < 0.02
    # The mix alone.
    alone = _mhc_call("mhc_post", stream, branch_out, coef_in)
    assert torch.equal(alone, new_stream)


@pytest.mark.parametrize("tokens", [65, 67, 2048, 8191])
def test_mhc_token_kernel_matches_split(mhc_sites, tokens, monkeypatch):
    """Above 64 tokens the one-pass token kernel gives the split path's bits
    (STRIX_MHC_SPLIT=1): mixed streams, coef and branch_in, pre and post_pre,
    including a partial last token batch."""
    sites, norms, _ = mhc_sites
    stream, branch_out = _streams(tokens, seed=2000 + tokens)
    coef_in, _ = _mhc_stock(sites[0], norms[0], stream)
    token = (
        _mhc_call("mhc_pre", stream, sites[0], norms[0]),
        _mhc_call("mhc_post_pre", stream, branch_out, coef_in, sites[1], norms[1]),
    )
    monkeypatch.setenv("STRIX_MHC_SPLIT", "1")
    split = (
        _mhc_call("mhc_pre", stream, sites[0], norms[0]),
        _mhc_call("mhc_post_pre", stream, branch_out, coef_in, sites[1], norms[1]),
    )
    for name, a, b in zip(("pre", "post_pre"), token, split):
        for i, (x, y) in enumerate(zip(a, b)):
            assert torch.equal(x, y), f"{name} output {i}: token kernel != split path"


def test_mhc_counters_left_zeroed(mhc_sites):
    from strix_vllm.models.raon1 import mini as raon1_mini

    sites, norms, _ = mhc_sites
    stream, _ = _streams(5, seed=7)
    first = _mhc_call("mhc_pre", stream, sites[0], norms[0])
    for _ in range(3):
        again = _mhc_call("mhc_pre", stream, sites[0], norms[0])
        assert torch.equal(again[0], first[0]) and torch.equal(again[1], first[1])
    assert int(raon1_mini._mhc_counters(stream.device).abs().sum()) == 0


def test_mhc_params_layout(mhc_sites):
    from strix_vllm.models.raon1 import mini as raon1_mini

    site = mhc_sites[0][0]
    p = raon1_mini.mhc_params(site)
    assert p.shape == (64,)
    assert torch.equal(p[:17], site.row_scale) and torch.equal(p[17:34], site.bias)
    assert math.isclose(float(p[34]), float(torch.sigmoid(site.eta)), rel_tol=1e-7)
    assert torch.equal(p[36:48], site.helmert.reshape(-1))
    assert torch.equal(p[48:64], site.chart_b.reshape(-1))
