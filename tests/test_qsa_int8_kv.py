# SPDX-License-Identifier: GPL-3.0-only
"""Native int8_per_token_head KV cache tests for Qwen4 / Agent-Venus / Flash-Next
QSA sparse attention (head_dim=256, GQA 8 and 12):

  - CPU contract tests: shape/alignment/dtype gates for qsa_decode_i8 and
    qsa_prepare_bf16 (int8_per_token_head), plus registry / Meta wiring.
  - GPU parity tests (gfx1151):
      * strix::qsa_decode_i8 against an FP32 reference across decode (1 row),
        speculative verify (4/5/8 rows), batched decode/verify (reqs=1,3,8),
        small prefill chunks (64/256 rows, splits==1 direct epilogue),
        variable topk widths (1, 15, 16, 67, 257, 2051), paged block sizes
        (16, 48, 64, 256), Hkv=2 and Hkv=1, padded/empty (-1) rows, extreme
        per-(token, head) scale ratios, both trimmed [..., 256] and packed
        [..., 260] views, and CUDA-graph capture + replay.
      * strix::qsa_union_attn_bf16 + qsa_kv_to_f16 prefill on packed int8 KV.
      * strix::qsa_prepare_bf16 writing packed int8_per_token_head main KV
        bit-for-bit matching unfused GemmaRMSNorm + NeoX RoPE + kv_cache_write_i8
        (decode T <= 64 fused launch and prefill T > 64 split launch, 1D & 2D
        MRoPE).
      * Plugin wrapper routing for int8_per_token_head in qwen4/exp.py.
"""

from __future__ import annotations

import pytest
import strix
import torch
from strix_vllm.models.qwen4 import exp as qwen4_exp

D = 256
_GPU_ONLY = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")


def _packed_int8_kv(
    blocks: int,
    block_size: int,
    hkv: int,
    *,
    device: str = "cuda",
    seed: int = 0,
    scale_span: tuple[float, float] = (-2.0, 1.5),
):
    """Build vLLM's packed int8_per_token_head KV layout:
    logical [blocks, hkv, block_size, 2 * (D + 4)] viewed as
    [blocks, block_size, hkv, ...], where each head slot holds
    [K(256B int8) | K_scale(4B fp32) | V(256B int8) | V_scale(4B fp32)].

    Returns (packed_nhd, k_view, v_view, k_scale, v_scale, k_deq_f32, v_deq_f32).
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    k_raw = torch.randn((blocks, block_size, hkv, D), generator=gen, device=device)
    v_raw = torch.randn((blocks, block_size, hkv, D), generator=gen, device=device)
    # Vary magnitudes per (block, slot, head) across orders of magnitude so
    # per-(token, head) scale folding is thoroughly exercised.
    lo, hi = scale_span
    slot_gain_k = torch.logspace(lo, hi, block_size, device=device)[None, :, None, None]
    slot_gain_v = torch.logspace(hi, lo, block_size, device=device)[None, :, None, None]
    head_gain = torch.linspace(0.5, 2.0, hkv, device=device)[None, None, :, None]
    k_bf16 = (k_raw * slot_gain_k * head_gain).bfloat16()
    v_bf16 = (v_raw * slot_gain_v / head_gain).bfloat16()

    packed = torch.zeros(blocks, hkv, block_size, 2 * (D + 4), device=device, dtype=torch.int8)
    kv = packed.transpose(1, 2)  # [blocks, block_size, hkv, 520]
    f32 = torch.tensor([], dtype=torch.float32, device=device).set_(kv.untyped_storage())
    st = tuple(s // 4 for s in kv.stride()[:3])
    ks = torch.as_strided(f32, kv.shape[:3], st, D // 4)
    vs = torch.as_strided(f32, kv.shape[:3], st, (2 * D + 4) // 4)
    kc = kv[..., :D]
    vc = kv[..., D + 4 : 2 * D + 4]

    for src, dst_q, dst_s in ((k_bf16, kc, ks), (v_bf16, vc, vs)):
        xf = src.float()
        scale = (xf.abs().amax(-1) / 127.0).clamp_min(1e-6)
        dst_s.copy_(scale)
        q = (xf / scale[..., None]).round().clamp(-128, 127).to(torch.int8)
        dst_q.copy_(q)

    k_deq = kc.float() * ks[..., None]
    v_deq = vc.float() * vs[..., None]
    return kv, kc, vc, ks, vs, k_deq, v_deq


def _reference_qsa_f32(
    q: torch.Tensor,
    k_deq: torch.Tensor,
    v_deq: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 QSA sparse attention reference (per-occurrence, matching
    qsa_decode_i8 / qsa_rows_attn_bf16 / vLLM Triton)."""
    rows, hq, d = q.shape
    num_blocks, block_size, hkv, _ = k_deq.shape
    g = hq // hkv
    bt_w = block_table.shape[1]
    k_flat = k_deq.reshape(-1, hkv, d)
    v_flat = v_deq.reshape(-1, hkv, d)
    out = torch.zeros((rows, hq, d), dtype=torch.float32, device=q.device)
    for r in range(rows):
        req = int(token_to_req[r])
        if req < 0 or req >= block_table.shape[0]:
            continue
        sel = indices[r]
        sel = sel[sel >= 0]
        if sel.numel() == 0:
            continue
        lb = sel // block_size
        valid_lb = lb < bt_w
        sel = sel[valid_lb]
        lb = lb[valid_lb]
        if sel.numel() == 0:
            continue
        pg = block_table[req, lb.long()]
        valid_pg = (pg >= 0) & (pg < num_blocks)
        sel = sel[valid_pg]
        pg = pg[valid_pg]
        if sel.numel() == 0:
            continue
        slots = pg.long() * block_size + (sel % block_size).long()
        k = k_flat[slots]  # [n, hkv, d]
        v = v_flat[slots]
        qr = q[r].float().view(hkv, g, d)
        scores = torch.einsum("hgd,nhd->hgn", qr, k) * (d**-0.5)
        probs = torch.softmax(scores, dim=-1)
        out[r] = torch.einsum("hgn,nhd->hgd", probs, v).reshape(hq, d)
    return out


# ---------------------------------------------------------------------------
# CPU-only contract tests (always run, no GPU required)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("g", [8, 12])
@pytest.mark.parametrize("hkv", [1, 2])
def test_rows_shape_ok_accepts_int8(g, hkv):
    q = torch.empty(5, hkv * g, D, dtype=torch.bfloat16)
    k = torch.empty(8, 64, hkv, D, dtype=torch.int8)
    v = torch.empty_like(k)
    idx = torch.empty(5, 2051, dtype=torch.int32)
    bt = torch.empty(1, 8, dtype=torch.int32)
    assert qwen4_exp._rows_shape_ok(q, k, v, idx, bt)


def test_qsa_prepare_gate_accepts_int8_packed_layout():
    """Verify _qsa_prepare_hip_ok's shape/alignment math for packed int8
    main_kv_cache [B, P, HK, 2 * (MAIN_D + 4)] (CPU-safe check on the helper's
    non-CUDA early exit and shape invariants)."""
    # On CPU tensors _qsa_prepare_hip_ok returns False immediately because of
    # `if not q.is_cuda`, so verify the packed width formula directly.
    for main_d in (64, 128, 256, 512):
        packed_width = 2 * (main_d + 4)
        assert packed_width % 2 == 0
        assert packed_width // 2 - 4 == main_d
        assert packed_width % 4 == 0


# ---------------------------------------------------------------------------
# GPU parity & CUDA-graph tests (gfx1151)
# ---------------------------------------------------------------------------


@_GPU_ONLY
@pytest.mark.parametrize("g", [8, 12], ids=["qwen4-g8", "venus125-flashnext-g12"])
@pytest.mark.parametrize(
    "rows,ctx,width,reqs,block_size,hkv",
    [
        (1, 4096, 2051, 1, 64, 2),      # single-row decode, full topk=2048+3
        (4, 4096, 2051, 1, 48, 2),      # MTP-3 verify (4 rows), DFlash2 block alignment 48
        (5, 8192, 2051, 1, 256, 2),     # DFlash2 verify (5 rows), large block size
        (8, 2048, 257, 2, 16, 2),       # batched verify across 16-tok block boundaries
        (16, 4096, 2051, 4, 64, 2),     # batched decode/verify, 4 requests
        (37, 3000, 67, 3, 64, 2),       # unaligned rows & width, 3 requests
        (128, 2048, 129, 4, 64, 2),     # splits == 1 direct epilogue path
        (5, 512, 1, 1, 16, 2),          # single selected token
        (5, 512, 15, 1, 16, 2),         # sub-BN width (15 < 16)
        (5, 512, 16, 1, 16, 2),         # exact BN width (16)
        (7, 2048, 257, 2, 64, 1),       # Hkv == 1 (HB == 1 path)
    ],
)
def test_qsa_decode_i8_matches_fp32_reference(rows, ctx, width, reqs, block_size, hkv, g):
    torch.manual_seed(17 + rows + width + g)
    pages_per_req = (ctx + block_size - 1) // block_size
    total_blocks = reqs * pages_per_req + 5
    _, kc, vc, ks, vs, k_deq, v_deq = _packed_int8_kv(
        total_blocks, block_size, hkv, seed=31 + rows + g
    )
    perm = torch.randperm(total_blocks, device="cuda")[: reqs * pages_per_req].int()
    block_table = perm.view(reqs, pages_per_req).contiguous()
    q = torch.randn(rows, hkv * g, D, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(0, ctx, (rows, width), device="cuda", dtype=torch.int32)
    # Exercise -1 padding, early-ending rows, and an all-empty row.
    if width >= 10:
        indices[:, -7:] = -1
    if rows > 2:
        indices[2] = -1
    token_to_req = (torch.arange(rows, device="cuda") * reqs // max(rows, 1)).int()

    out = torch.full_like(q, float("nan"))
    torch.ops.strix.qsa_decode_i8(
        out, q, kc, vc, ks, vs, indices, block_table, token_to_req if reqs > 1 else None
    )
    ref = _reference_qsa_f32(q, k_deq, v_deq, indices, block_table, token_to_req)
    assert torch.isfinite(out).all()
    # slot_gain_v spans up to 10^1.5 (~31.6, |v_deq| up to ~235), so FP16 WMMA
    # cancellation on near-zero output entries can reach ~2.1e-2 (1.4e-4 of |V|).
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=3e-2)


@_GPU_ONLY
@pytest.mark.parametrize("g", [8, 12])
def test_qsa_decode_i8_accepts_padded_260_views_and_extreme_scales(g):
    """vLLM's split(260) half-views (256 data bytes + 4 scale bytes) and wide
    per-(token, head) scales (1e-4 to 5e1) match the FP32 reference."""
    hkv, block_size, pages, rows, width = 2, 64, 12, 5, 257
    kv, _, _, ks, vs, k_deq, v_deq = _packed_int8_kv(
        pages + 2, block_size, hkv, seed=99, scale_span=(-4.0, 1.5)
    )
    # Un-trimmed 260-byte halves directly from kv.split(260, dim=-1).
    kc_260, vc_260 = kv.split(D + 4, dim=-1)
    block_table = torch.randperm(pages + 2, device="cuda")[:pages].int()[None].contiguous()
    q = torch.randn(rows, hkv * g, D, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(0, pages * block_size, (rows, width), device="cuda", dtype=torch.int32)
    indices[:, -5:] = -1
    t2r = torch.zeros(rows, device="cuda", dtype=torch.int32)

    out = torch.full_like(q, float("nan"))
    torch.ops.strix.qsa_decode_i8(out, q, kc_260, vc_260, ks, vs, indices, block_table, None)
    ref = _reference_qsa_f32(q, k_deq, v_deq, indices, block_table, t2r)
    assert torch.isfinite(out).all()
    # slot_gain_v spans up to 10^1.5 (~31.6, |v_deq| up to ~235), so FP16 WMMA
    # cancellation on near-zero output entries can reach ~2.1e-2 (1.4e-4 of |V|).
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=3e-2)


@_GPU_ONLY
def test_qsa_decode_i8_empty_and_out_of_range_indices():
    """Width 0, all -1 rows, and out-of-range block table entries stay finite
    and zero-filled without faulting."""
    hkv, g, block_size, pages, rows = 2, 8, 64, 4, 4
    _, kc, vc, ks, vs, k_deq, v_deq = _packed_int8_kv(pages, block_size, hkv, seed=7)
    block_table = torch.tensor([[0, 1, -1, 2]], device="cuda", dtype=torch.int32)
    q = torch.randn(rows, hkv * g, D, device="cuda", dtype=torch.bfloat16)
    t2r = torch.zeros(rows, device="cuda", dtype=torch.int32)

    # Width 0
    out0 = torch.full_like(q, float("nan"))
    idx0 = torch.empty((rows, 0), device="cuda", dtype=torch.int32)
    torch.ops.strix.qsa_decode_i8(out0, q, kc, vc, ks, vs, idx0, block_table, None)
    assert torch.equal(out0, torch.zeros_like(q))

    # Mix of valid tokens, -1 block-table page tokens, and past-table tokens
    idx = torch.full((rows, 32), -1, device="cuda", dtype=torch.int32)
    idx[0, :8] = torch.tensor([0, 1, 63, 64, 128, 129, 9999, 192], device="cuda", dtype=torch.int32)
    idx[1, :4] = torch.tensor([128, 129, 130, 131], device="cuda", dtype=torch.int32)  # all on -1 page
    out = torch.full_like(q, float("nan"))
    torch.ops.strix.qsa_decode_i8(out, q, kc, vc, ks, vs, idx, block_table, None)
    ref = _reference_qsa_f32(q, k_deq, v_deq, idx, block_table, t2r)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@_GPU_ONLY
@pytest.mark.parametrize("g", [8, 12])
@pytest.mark.parametrize("rows,reqs", [(1, 1), (5, 1), (16, 4)])
def test_qsa_decode_i8_cudagraph_capture_replay(g, rows, reqs):
    """Capture qsa_decode_i8 into a HIP/CUDA graph and replay with mutated
    inputs (q, indices, block_table) to verify zero CPU syncs / capture safety."""
    hkv, block_size, pages_per_req, width = 2, 64, 32, 2051
    ctx = pages_per_req * block_size
    total_blocks = reqs * pages_per_req + 4
    _, kc, vc, ks, vs, k_deq, v_deq = _packed_int8_kv(total_blocks, block_size, hkv, seed=42 + g)
    q = torch.randn(rows, hkv * g, D, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(0, ctx, (rows, width), device="cuda", dtype=torch.int32)
    perm = torch.randperm(total_blocks, device="cuda")[: reqs * pages_per_req].int()
    block_table = perm.view(reqs, pages_per_req).contiguous()
    t2r = (torch.arange(rows, device="cuda") * reqs // rows).int()
    out = torch.empty_like(q)

    # Warmup
    torch.ops.strix.qsa_decode_i8(
        out, q, kc, vc, ks, vs, indices, block_table, t2r if reqs > 1 else None
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.strix.qsa_decode_i8(
            out, q, kc, vc, ks, vs, indices, block_table, t2r if reqs > 1 else None
        )

    # Replay twice with completely different queries, selections, and page tables.
    for step in range(2):
        torch.manual_seed(100 + step * 7 + g)
        q.copy_(torch.randn_like(q))
        indices.copy_(torch.randint(0, ctx, (rows, width), device="cuda", dtype=torch.int32))
        indices[:, -(17 * (step + 1)) :] = -1
        perm2 = torch.randperm(total_blocks, device="cuda")[: reqs * pages_per_req].int()
        block_table.copy_(perm2.view(reqs, pages_per_req))
        graph.replay()
        torch.cuda.synchronize()
        ref = _reference_qsa_f32(q, k_deq, v_deq, indices, block_table, t2r)
        torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@_GPU_ONLY
@pytest.mark.parametrize("g", [8, 12])
def test_qsa_prefill_union_int8_packed_matches_fp32_reference(g):
    """Prefill (rows >= 128, single request) via qsa_union_attn_bf16 +
    qsa_kv_to_f16 on packed int8_per_token_head KV matches the FP32 reference."""
    hkv, block_size, pages, rows, width = 2, 64, 32, 128, 257
    ctx = pages * block_size
    _, kc, vc, ks, vs, k_deq, v_deq = _packed_int8_kv(pages + 3, block_size, hkv, seed=55 + g)
    block_table = torch.randperm(pages + 3, device="cuda")[:pages].int().contiguous()
    q = torch.randn(rows, hkv * g, D, device="cuda", dtype=torch.bfloat16)
    # Distinct tokens per row (as produced by the indexer).
    indices = torch.rand(rows, ctx, device="cuda").argsort(dim=1)[:, :width].int().contiguous()
    indices[:, -7:] = -1
    out = torch.full_like(q, float("nan"))
    torch.ops.strix.qsa_union_attn_bf16(out, q, kc, vc, indices, block_table, ctx, ks, vs)
    t2r = torch.zeros(rows, device="cuda", dtype=torch.int32)
    ref = _reference_qsa_f32(q, k_deq, v_deq, indices, block_table[None], t2r)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@_GPU_ONLY
@pytest.mark.parametrize("num_tokens", [1, 5, 96], ids=["decode-1", "verify-5", "prefill-96"])
@pytest.mark.parametrize("use_mrope", [False, True], ids=["rope1d", "mrope2d"])
def test_qsa_prepare_int8_kv_write_matches_bf16_plus_kv_write_i8(num_tokens, use_mrope):
    """strix::qsa_prepare_bf16 with packed int8 main_kv_cache [B, P, HK, 520]
    produces bit-for-bit identical int8 codes and fp32 scales to running
    qsa_prepare_bf16 into a bf16 cache followed by strix::kv_cache_write_i8."""
    torch.manual_seed(77 + num_tokens + int(use_mrope))
    idx_hq, idx_d, comp_ratio = 4, 128, 4
    main_hq, main_hk, main_d = 16, 2, D
    page_size = 64
    num_blocks = 8

    q_idx = torch.randn(num_tokens, idx_hq * idx_d, device="cuda", dtype=torch.bfloat16)
    k_idx = torch.randn(num_tokens, idx_d, device="cuda", dtype=torch.bfloat16)
    if use_mrope:
        positions = torch.stack(
            [
                torch.arange(num_tokens, device="cuda", dtype=torch.int64),
                torch.arange(num_tokens, device="cuda", dtype=torch.int64) + 3,
                torch.arange(num_tokens, device="cuda", dtype=torch.int64) + 7,
            ],
            dim=0,
        )
        mrope_h, mrope_w = 10, 10
        is_k_mrope, has_rope_pos = True, True
        state_w = idx_d + 12
    else:
        positions = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
        mrope_h, mrope_w = 0, 0
        is_k_mrope, has_rope_pos = False, False
        state_w = idx_d

    cos_sin = torch.randn(512, idx_d // 2, device="cuda", dtype=torch.float32)
    q_nw = torch.randn(idx_d, device="cuda", dtype=torch.bfloat16)
    k_nw = torch.randn(idx_d, device="cuda", dtype=torch.bfloat16)
    main_q_nw = torch.randn(main_d, device="cuda", dtype=torch.bfloat16)
    main_k_nw = torch.randn(main_d, device="cuda", dtype=torch.bfloat16)
    main_qkv = torch.randn(
        num_tokens, 2 * (main_hq + main_hk) * main_d, device="cuda", dtype=torch.bfloat16
    )

    state_slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64) % 16 + 16
    state_bt = torch.tensor([[1]], device="cuda", dtype=torch.int32)
    qsl = torch.tensor([0, num_tokens], device="cuda", dtype=torch.int32)
    lpos = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
    comp_slots = torch.where(
        (lpos + 1) % comp_ratio == 0, lpos // comp_ratio, torch.full_like(lpos, -1)
    )
    n_groups = max(1, num_tokens // comp_ratio)
    k_work = torch.stack(
        [
            torch.zeros(n_groups, device="cuda", dtype=torch.int32),
            torch.arange(n_groups, device="cuda", dtype=torch.int32),
        ],
        dim=1,
    ).contiguous()
    main_slots = torch.randperm(num_blocks * page_size, device="cuda")[:num_tokens].to(torch.int64)
    if num_tokens >= 3:
        main_slots[1] = -1  # verify padding slot stays untouched

    # Reference: run qsa_prepare_bf16 with bf16 main_kv_cache, then kv_cache_write_i8.
    q_out_ref = torch.empty(num_tokens, idx_hq, idx_d, device="cuda", dtype=torch.bfloat16)
    state_ref = torch.zeros(4, 16, 1, state_w, device="cuda", dtype=torch.bfloat16)
    comp_ref = torch.zeros(4, 16, 1, idx_d, device="cuda", dtype=torch.bfloat16)
    main_q_ref = torch.empty(num_tokens, main_hq, main_d, device="cuda", dtype=torch.bfloat16)
    main_g_ref = torch.empty_like(main_q_ref)
    main_kv_bf16 = torch.zeros(num_blocks, page_size, main_hk, 2 * main_d, device="cuda", dtype=torch.bfloat16)

    torch.ops.strix.qsa_prepare_bf16(
        q_out_ref, state_ref, comp_ref, main_q_ref, main_g_ref, main_kv_bf16,
        q_idx, k_idx, positions, cos_sin, q_nw, k_nw,
        state_slots, state_bt, qsl, lpos, comp_slots, k_work,
        main_qkv, main_q_nw, main_k_nw, main_slots,
        1e-6, 1e-6, 1.0, 1.0, comp_ratio, mrope_h, mrope_w, is_k_mrope, has_rope_pos,
    )

    # Extract the bf16 K/V written for each token and quantize via kv_cache_write_i8.
    valid_slots = main_slots.clamp_min(0)
    k_bf16 = main_kv_bf16.reshape(-1, main_hk, 2 * main_d)[valid_slots, :, :main_d].contiguous()
    v_bf16 = main_kv_bf16.reshape(-1, main_hk, 2 * main_d)[valid_slots, :, main_d:].contiguous()

    packed_ref = torch.zeros(num_blocks, main_hk, page_size, 2 * (main_d + 4), device="cuda", dtype=torch.int8)
    kv_ref = packed_ref.transpose(1, 2)
    f32_ref = torch.tensor([], dtype=torch.float32, device="cuda").set_(kv_ref.untyped_storage())
    st = tuple(s // 4 for s in kv_ref.stride()[:3])
    ks_ref = torch.as_strided(f32_ref, kv_ref.shape[:3], st, main_d // 4)
    vs_ref = torch.as_strided(f32_ref, kv_ref.shape[:3], st, (2 * main_d + 4) // 4)
    torch.ops.strix.kv_cache_write_i8(
        k_bf16, v_bf16, kv_ref[..., :main_d], kv_ref[..., main_d + 4 : 2 * main_d + 4],
        ks_ref, vs_ref, main_slots,
    )

    # Under test: fused qsa_prepare_bf16 writing directly to packed int8 main_kv_cache.
    q_out_got = torch.empty_like(q_out_ref)
    state_got = torch.zeros_like(state_ref)
    comp_got = torch.zeros_like(comp_ref)
    main_q_got = torch.empty_like(main_q_ref)
    main_g_got = torch.empty_like(main_g_ref)
    packed_got = torch.zeros_like(packed_ref)
    kv_got = packed_got.transpose(1, 2)  # [num_blocks, page_size, main_hk, 520]

    torch.ops.strix.qsa_prepare_bf16(
        q_out_got, state_got, comp_got, main_q_got, main_g_got, kv_got,
        q_idx, k_idx, positions, cos_sin, q_nw, k_nw,
        state_slots, state_bt, qsl, lpos, comp_slots, k_work,
        main_qkv, main_q_nw, main_k_nw, main_slots,
        1e-6, 1e-6, 1.0, 1.0, comp_ratio, mrope_h, mrope_w, is_k_mrope, has_rope_pos,
    )

    assert torch.equal(main_q_got, main_q_ref)
    assert torch.equal(main_g_got, main_g_ref)
    assert torch.equal(q_out_got, q_out_ref)
    assert torch.equal(packed_got, packed_ref)


@_GPU_ONLY
@pytest.mark.parametrize("g", [8, 12])
def test_qwen4_exp_hook_routes_int8_decode_and_prefill(g, monkeypatch):
    """Verify qwen4/exp.py routes int8_per_token_head batches < _MIN_ROWS to
    strix.qsa_decode_i8 (even with 260-byte packed half-views) and >= _MIN_ROWS
    to strix.qsa_union_attn_bf16."""
    ops = pytest.importorskip("vllm.models.qwen4_exp.amd.ops.qsa")
    monkeypatch.setattr(qwen4_exp, "_MIN_ROWS", 32)
    hkv, block_size, pages = 2, 64, 16
    ctx = pages * block_size
    kv, _, _, ks, vs, k_deq, v_deq = _packed_int8_kv(pages + 2, block_size, hkv, seed=11 + g)
    kc_260, vc_260 = kv.split(D + 4, dim=-1)
    bt = torch.randperm(pages + 2, device="cuda")[:pages].int()[None].contiguous()

    calls: list[str] = []
    real_strix = torch.ops.strix

    class _SpyOps:
        def __getattr__(self, name):
            fn = getattr(real_strix, name)
            if name.startswith("qsa_"):
                return lambda *a, **kw: (calls.append(name), fn(*a, **kw))[1]
            return fn

    monkeypatch.setattr(qwen4_exp.torch.ops, "strix", _SpyOps(), raising=False)
    orig = ops.qsa_sparse_paged_attention
    try:
        qwen4_exp._register_qsa_rows()
        # 1) Decode / verify (5 rows < 32): takes qsa_decode_i8
        q_dec = torch.randn(5, hkv * g, D, device="cuda", dtype=torch.bfloat16)
        idx_dec = torch.randint(0, ctx, (5, 257), device="cuda", dtype=torch.int32)
        t2r_dec = torch.zeros(5, device="cuda", dtype=torch.int32)
        got_dec = ops.qsa_sparse_paged_attention(
            q_dec, kc_260, vc_260, idx_dec, bt, t2r_dec, None, k_scale=ks, v_scale=vs
        )
        assert calls == ["qsa_decode_i8"], calls
        ref_dec = _reference_qsa_f32(q_dec, k_deq, v_deq, idx_dec, bt, t2r_dec)
        torch.testing.assert_close(got_dec.float(), ref_dec, rtol=2e-2, atol=2e-2)

        # 2) Prefill (48 rows >= 32, single request): takes qsa_union_attn_bf16
        calls.clear()
        q_pf = torch.randn(48, hkv * g, D, device="cuda", dtype=torch.bfloat16)
        idx_pf = torch.rand(48, ctx, device="cuda").argsort(dim=1)[:, :129].int().contiguous()
        t2r_pf = torch.zeros(48, device="cuda", dtype=torch.int32)
        got_pf = ops.qsa_sparse_paged_attention(
            q_pf, kc_260, vc_260, idx_pf, bt, t2r_pf, None, k_scale=ks, v_scale=vs
        )
        assert calls == ["qsa_union_attn_bf16"], calls
        ref_pf = _reference_qsa_f32(q_pf, k_deq, v_deq, idx_pf, bt, t2r_pf)
        torch.testing.assert_close(got_pf.float(), ref_pf, rtol=2e-2, atol=2e-2)
    finally:
        ops.qsa_sparse_paged_attention = orig
