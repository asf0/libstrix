# SPDX-License-Identifier: GPL-3.0-only
"""CPU unit tests for Universal stock-vLLM GSQ-RCO upgrades in colab_qwen4_gsq_rco.py:
  - Block-preserving group + intra-group Act-Order permutation (zero g_idx, Marlin compatible)
  - Blocked vectorized Hessian Coordinate Descent + exact full-H_gg BF16 scale re-solve
  - Weight-balanced SwiGLU smoothing superset monotonicity
  - _GroupedMMW4FullScale exact autograd parity & FrozenPackedExpertsW4(scale_mode='full')
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_BENCH_MODEL = Path(__file__).resolve().parent.parent / "bench" / "model"
if str(_BENCH_MODEL) not in sys.path:
    sys.path.insert(0, str(_BENCH_MODEL))

import colab_qwen4_gsq_rco as m  # noqa: E402


def test_block_actorder_perm_preserves_static_groups() -> None:
    torch.manual_seed(0)
    B, K, gs = 4, 128, 32
    G = K // gs
    diag = torch.rand(B, K)
    diag[:, 5] = 100.0
    diag[:, 97] = 500.0
    col_perm, g_perm = m._block_actorder_perm(diag, gs)
    assert col_perm.shape == (B, K)
    assert g_perm.shape == (B, G)
    for b in range(B):
        assert sorted(col_perm[b].tolist()) == list(range(K))
        for pg in range(G):
            og = int(g_perm[b, pg].item())
            sl = col_perm[b, pg * gs : (pg + 1) * gs]
            assert ((sl >= og * gs) & (sl < (og + 1) * gs)).all()
            vals = diag[b, sl]
            assert (vals[:-1] >= vals[1:]).all()
    assert int(g_perm[0, 0].item()) == 3
    assert int(g_perm[0, 1].item()) == 0


def test_gptq_intra_actorder_and_cd_strictly_improve_hessian_loss() -> None:
    torch.manual_seed(42)
    B, N, K, gs = 4, 32, 128, 32
    G = K // gs
    X = torch.randn(B, 256, K)
    X[:, :, 5] *= 15.0
    X[:, :, 40] *= 8.0
    X[:, :, 97] *= 25.0
    X[:, :, 115] *= 12.0
    H = torch.bmm(X.transpose(1, 2), X) / 256.0
    W = (torch.randn(B, N, K) * 0.05).to(torch.bfloat16)

    def quad_loss(q: torch.Tensor, s: torch.Tensor) -> float:
        wh = (q.float().view(B, N, G, gs) * s.float().unsqueeze(-1)).view(B, N, K)
        d = wh - W.float()
        return float((torch.bmm(d, H) * d).sum().item())

    q0, s0 = m.quantize_gptq_w4_sym_batched(W, H, group_size=gs, damp=0.01, intra_actorder=False, cd_passes=0)
    q1, s1 = m.quantize_gptq_w4_sym_batched(W, H, group_size=gs, damp=0.01, intra_actorder=True, cd_passes=0)
    q2, s2 = m.quantize_gptq_w4_sym_batched(W, H, group_size=gs, damp=0.01, intra_actorder=False, cd_passes=3)
    q3, s3 = m.quantize_gptq_w4_sym_batched(W, H, group_size=gs, damp=0.01, intra_actorder=True, cd_passes=3)

    l0, l1, l2, l3 = quad_loss(q0, s0), quad_loss(q1, s1), quad_loss(q2, s2), quad_loss(q3, s3)
    assert l1 < l0
    assert l2 < l0
    assert l3 <= l1
    assert l3 < l0 * 0.80
    assert q3.dtype == torch.int8 and int(q3.min()) >= -8 and int(q3.max()) <= 7
    assert s3.dtype == torch.bfloat16 and s3.shape == (B, N, G)


def test_swiglu_w_balance_is_monotone_superset() -> None:
    torch.manual_seed(7)
    E, H, I, gs = 8, 64, 128, 32
    w2 = (torch.randn(E, H, I) * 0.05).to(torch.bfloat16)
    w2[:, :, 3] *= 8.0
    act_rms = torch.rand(E, I) + 0.1
    act_rms[:, 3] *= 10.0
    act_rms[:, 17] *= 12.0
    cnts = torch.full((E,), 100.0)

    def eval_err(s: torch.Tensor) -> torch.Tensor:
        w2_f = w2.float()
        ng = I // gs
        w2_g = (w2_f * s.unsqueeze(1)).view(E, H, ng, gs).permute(0, 2, 1, 3).reshape(E * ng, H, gs)
        hd = (act_rms / s).square().view(E, 1, ng, gs).transpose(1, 2).reshape(E * ng, 1, gs)
        sg = m._group_scale_w4_h(w2_g, hd).float().unsqueeze(-1)
        q = (w2_g / sg).round().clamp(-8.0, 7.0) * sg
        q = q.view(E, ng, H, gs).permute(0, 2, 1, 3).reshape(E, H, I)
        return ((q / s.unsqueeze(1) - w2_f).square() * act_rms.square().unsqueeze(1)).sum(dim=(1, 2))

    s_base, _ = m._search_swiglu_smooth(w2, act_rms, cnts, group_size=gs, w_balance=False)
    s_wbal, _ = m._search_swiglu_smooth(w2, act_rms, cnts, group_size=gs, w_balance=True)
    e_base = eval_err(s_base)
    e_wbal = eval_err(s_wbal)
    assert (e_wbal <= e_base + 1e-5).all()
    assert float(e_wbal.sum()) < float(e_base.sum())


def test_grouped_mm_full_scale_autograd_parity() -> None:
    torch.manual_seed(13)
    E, N_gu, K_in, gs = 4, 64, 64, 32
    q_i = torch.randint(-8, 8, (E, N_gu, K_in), dtype=torch.int8)
    packed = m.pack_sym_int_to_int32(q_i, 4)
    s_init = (torch.rand(E, N_gu, K_in // gs) * 0.05 + 0.01).to(torch.bfloat16)
    s_delta = (torch.randn(E, N_gu, K_in // gs) * 0.05).requires_grad_(True)
    x = torch.randn(10, K_in, dtype=torch.bfloat16).requires_grad_(True)
    offs = torch.tensor([3, 3, 7, 10], dtype=torch.int32)

    y = m._GroupedMMW4FullScale.apply(x, packed, s_init, s_delta, offs, gs, 4)
    g_out = torch.randn_like(y)
    (y * g_out).sum().backward()

    x_ref = x.detach().clone().requires_grad_(True)
    sd_ref = s_delta.detach().clone().requires_grad_(True)
    m_ref = (1.0 + sd_ref).clamp(0.5, 2.0)
    w_ref = (q_i.float().view(E, N_gu, K_in // gs, gs) * (s_init.float() * m_ref).unsqueeze(-1)).view(E, N_gu, K_in)
    chunks = []
    prev = 0
    for e, end in enumerate(offs.tolist()):
        if end > prev:
            chunks.append(F.linear(x_ref[prev:end].float(), w_ref[e]))
        prev = end
    y_ref = torch.cat(chunks, dim=0)
    (y_ref * g_out.float()).sum().backward()

    assert F.cosine_similarity(y.detach().float().flatten(), y_ref.detach().flatten(), dim=0).item() > 0.9999
    assert F.cosine_similarity(x.grad.float().flatten(), x_ref.grad.float().flatten(), dim=0).item() > 0.9999
    assert F.cosine_similarity(s_delta.grad.flatten(), sd_ref.grad.flatten(), dim=0).item() > 0.9999

    # End-to-end FrozenPackedExpertsW4(scale_mode="full") check
    q_dn = torch.randint(-8, 8, (E, K_in, N_gu // 2), dtype=torch.int8)
    mod = m.FrozenPackedExpertsW4(
        E,
        packed,
        s_init,
        m.pack_sym_int_to_int32(q_dn, 4),
        (torch.rand(E, K_in, (N_gu // 2) // gs) * 0.05 + 0.01).to(torch.bfloat16),
        group_size=gs,
        trainable_scales=True,
        scale_mode="full",
    )
    xm = torch.randn(6, K_in, dtype=torch.bfloat16, requires_grad=True)
    tidx = torch.randint(0, E, (6, 2))
    tw = torch.softmax(torch.randn(6, 2), dim=-1)
    ym = mod(xm, tidx, tw)
    ym.float().sum().backward()
    assert mod.gu_s_delta is not None and mod.gu_s_delta.grad is not None and mod.gu_s_delta.grad.abs().sum() > 0
    assert mod.dn_s_delta is not None and mod.dn_s_delta.grad is not None and mod.dn_s_delta.grad.abs().sum() > 0
    gs_out, ds_out = mod.current_scales_bf16()
    assert gs_out.shape == mod.gu_scale.shape and ds_out.shape == mod.dn_scale.shape


def test_grouped_mm_w4_qat_autograd_and_repack_parity() -> None:
    torch.manual_seed(19)
    E, N_gu, K_in, gs = 4, 64, 64, 32
    q_i = torch.randint(-6, 6, (E, N_gu, K_in), dtype=torch.int8)
    packed = m.pack_sym_int_to_int32(q_i, 4)
    s_init = (torch.rand(E, N_gu, K_in // gs) * 0.05 + 0.01).to(torch.bfloat16)
    s_delta = (torch.randn(E, N_gu, K_in // gs) * 0.05).requires_grad_(True)
    z_res = (torch.randn(E, N_gu, K_in) * 0.8).clamp(-1.4, 1.4).to(torch.float16).requires_grad_(True)
    x = torch.randn(10, K_in, dtype=torch.bfloat16).requires_grad_(True)
    offs = torch.tensor([3, 3, 7, 10], dtype=torch.int32)

    y = m._GroupedMMW4QAT.apply(x, packed, s_init, z_res, s_delta, None, None, offs, gs)
    g_out = torch.randn_like(y)
    (y * g_out).sum().backward()

    # Exact reference with STE on z_res
    x_ref = x.detach().clone().requires_grad_(True)
    sd_ref = s_delta.detach().clone().requires_grad_(True)
    z_ref = z_res.detach().float().clone().requires_grad_(True)
    q_ste = (q_i.float() + z_ref) + ((q_i.float() + z_ref.round()).clamp(-8.0, 7.0) - (q_i.float() + z_ref)).detach()
    m_ref = (1.0 + sd_ref).clamp(0.5, 2.0)
    w_ref = (q_ste.view(E, N_gu, K_in // gs, gs) * (s_init.float() * m_ref).unsqueeze(-1)).view(E, N_gu, K_in)
    chunks = []
    prev = 0
    for e, end in enumerate(offs.tolist()):
        if end > prev:
            chunks.append(F.linear(x_ref[prev:end].float(), w_ref[e]))
        prev = end
    y_ref = torch.cat(chunks, dim=0)
    (y_ref * g_out.float()).sum().backward()

    assert F.cosine_similarity(y.detach().float().flatten(), y_ref.detach().flatten(), dim=0).item() > 0.9999
    assert F.cosine_similarity(x.grad.float().flatten(), x_ref.grad.float().flatten(), dim=0).item() > 0.9999
    assert F.cosine_similarity(s_delta.grad.flatten(), sd_ref.grad.flatten(), dim=0).item() > 0.9999
    assert F.cosine_similarity(z_res.grad.float().flatten(), z_ref.grad.flatten(), dim=0).item() > 0.9995

    # Verify FrozenPackedExpertsW4(qat_z=True) repacks exact updated integers
    q_dn = torch.randint(-6, 6, (E, K_in, N_gu // 2), dtype=torch.int8)
    mod = m.FrozenPackedExpertsW4(
        E,
        packed,
        s_init,
        m.pack_sym_int_to_int32(q_dn, 4),
        (torch.rand(E, K_in, (N_gu // 2) // gs) * 0.05 + 0.01).to(torch.bfloat16),
        group_size=gs,
        trainable_scales=True,
        scale_mode="full",
        qat_z=True,
    )
    with torch.no_grad():
        mod.gu_z_res.copy_(z_res.detach())
    gp_new, _ = mod.current_packed_int32()
    q_unp = m._unpack_experts_wn_i8(gp_new, gs, num_bits=4).reshape(E, N_gu, K_in)
    q_exp = (q_i.to(torch.float16) + z_res.detach().round()).clamp(-8.0, 7.0).to(torch.int8)
    assert torch.equal(q_unp, q_exp)


def test_qep_update_reduces_propagated_error_and_respects_trust_region() -> None:
    torch.manual_seed(23)
    B, N, K, M = 4, 32, 64, 512
    W = (torch.randn(B, N, K) * 0.05).to(torch.bfloat16)
    X_ref = torch.randn(B, M, K)
    # Correlated upstream quantization drift: X_stu = X_ref @ (I + 0.05 * R) + small noise
    R = torch.randn(B, K, K) * (0.05 / (K ** 0.5))
    X_stu = torch.bmm(X_ref, torch.eye(K).unsqueeze(0) + R) + torch.randn_like(X_ref) * 0.02
    delta = X_ref - X_stu
    H_reg = torch.bmm(X_stu.transpose(1, 2), X_stu) / M
    C_reg = torch.bmm(delta.transpose(1, 2), X_stu) / M
    damp = torch.full((B, 1), 0.01)

    W_qep, mean_rel = m._apply_qep_update_batched(W, H_reg, C_reg, damp=damp, alpha=1.0, max_rel=0.15)
    Y_ref = torch.bmm(X_ref, W.float().transpose(1, 2))
    err_before = (torch.bmm(X_stu, W.float().transpose(1, 2)) - Y_ref).square().mean().item()
    err_after = (torch.bmm(X_stu, W_qep.float().transpose(1, 2)) - Y_ref).square().mean().item()
    assert err_after < err_before * 0.55
    assert 0.0 < mean_rel <= 0.15 + 1e-4

    # Extreme perturbation must respect Frobenius trust-region cap
    W_cap, cap_rel = m._apply_qep_update_batched(W, H_reg, C_reg * 100.0, damp=damp, alpha=1.0, max_rel=0.10)
    w_n = W.float().flatten(1).norm(dim=1)
    dw_n = (W_cap.float() - W.float()).flatten(1).norm(dim=1)
    assert ((dw_n / w_n) <= 0.105).all()
    assert cap_rel <= 0.105


def test_grouped_mm_w4_polish_grad_exact_parity() -> None:
    torch.manual_seed(29)
    E, N_gu, K_in, gs = 4, 64, 64, 32
    q_i = torch.randint(-7, 8, (E, N_gu, K_in), dtype=torch.int8)
    packed = m.pack_sym_int_to_int32(q_i, 4)
    s_bf16 = (torch.rand(E, N_gu, K_in // gs) * 0.05 + 0.01).to(torch.bfloat16)
    x = torch.randn(10, K_in, dtype=torch.bfloat16).requires_grad_(True)
    e_sorted = torch.tensor([0, 0, 0, 2, 2, 2, 2, 3, 3, 3], dtype=torch.int64)
    counts = torch.bincount(e_sorted, minlength=E)
    offs = counts.cumsum(0, dtype=torch.int32)

    state = {
        "g_acc": torch.zeros((E, N_gu, K_in), dtype=torch.float32),
        "x2_sum": torch.zeros((E, K_in), dtype=torch.float32),
        "tok_cnt": torch.zeros((E,), dtype=torch.int64),
    }
    y = m._GroupedMMW4PolishGrad.apply(x, packed, s_bf16, offs, e_sorted, counts, gs, state)
    g_out = torch.randn_like(y)
    (y * g_out).sum().backward()

    # Exact reference
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = (q_i.float().view(E, N_gu, K_in // gs, gs) * s_bf16.float().unsqueeze(-1)).view(E, N_gu, K_in).requires_grad_(True)
    chunks = []
    prev = 0
    for e, end in enumerate(offs.tolist()):
        if end > prev:
            chunks.append(F.linear(x_ref[prev:end].float(), w_ref[e]))
        prev = end
    y_ref = torch.cat(chunks, dim=0)
    (y_ref * g_out.float()).sum().backward()

    assert F.cosine_similarity(y.detach().float().flatten(), y_ref.detach().flatten(), dim=0).item() > 0.9999
    assert F.cosine_similarity(x.grad.float().flatten(), x_ref.grad.float().flatten(), dim=0).item() > 0.9999
    assert F.cosine_similarity(state["g_acc"].flatten(), w_ref.grad.flatten(), dim=0).item() > 0.9999
    assert torch.equal(state["tok_cnt"], counts.to(torch.int64))
    assert float(state["x2_sum"][1].abs().sum().item()) == 0.0
    assert torch.allclose(state["x2_sum"][0], x.detach()[:3].float().square().sum(dim=0), atol=1e-4)


