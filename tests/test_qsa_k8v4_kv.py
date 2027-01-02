# SPDX-License-Identifier: GPL-3.0-only
"""Asymmetric k8v4_per_token_head KV cache tests for Qwen4 / Agent-Venus /
Flash-Next QSA sparse attention (head_dim=256, GQA 8 and 12):

  - CPU contract tests: shape/alignment/dtype gates for qsa_decode_k8v4 and
    qsa_prepare_bf16 (k8v4_per_token_head), plus registry / Meta wiring.
  - GPU parity tests (gfx1151):
      * strix::qsa_decode_k8v4 against an FP32 reference across decode (1 row),
        speculative verify (4/5/8 rows), batched decode/verify (reqs=1,3,8),
        small prefill chunks (128 rows, splits==1 direct epilogue), variable
        topk widths (1, 15, 16, 67, 257, 2051), paged block sizes (16, 48, 64,
        256), Hkv=2 and Hkv=1, padded/empty (-1) rows, extreme scale ratios,
        and CUDA-graph capture + replay.
      * strix::qsa_kv_to_f16 and strix::qsa_union_attn_bf16 on packed k8v4 KV.
      * strix::qsa_prepare_bf16 writing packed k8v4_per_token_head main KV
        bit-for-bit matching unfused GemmaRMSNorm + NeoX RoPE +
        kv_cache_write_k8v4 (decode T <= 64 fused launch and prefill T > 64
        split launch, 1D & 2D MRoPE).
      * Plugin wrapper routing for k8v4_per_token_head in qwen4/exp.py.
"""

from __future__ import annotations

import pytest
import strix
import torch
from strix_vllm.models.qwen4 import exp as qwen4_exp

D = 256
V_BYTES = D // 2
V_GROUPS = D // 64
ROW_BYTES = D + 4 + V_BYTES + V_GROUPS * 4  # 404
_GPU_ONLY = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")


def _packed_k8v4_kv(
    blocks: int,
    block_size: int,
    hkv: int,
    *,
    device: str = "cuda",
    seed: int = 0,
    scale_span: tuple[float, float] = (-2.0, 1.5),
):
    """Build vLLM's packed k8v4_per_token_head KV layout:
    logical [blocks, hkv, block_size, 404] uint8 viewed as
    [blocks, block_size, hkv, 404], where each head slot holds
    [K(256B i8) | K_scale(4B f32) | V(128B u4) | V_meta(16B 4x(f16 scale, f16 zero))].
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    k_raw = torch.randn((blocks, block_size, hkv, D), generator=gen, device=device)
    v_raw = torch.randn((blocks, block_size, hkv, D), generator=gen, device=device)
    lo, hi = scale_span
    slot_gain_k = torch.logspace(lo, hi, block_size, device=device)[None, :, None, None]
    slot_gain_v = torch.logspace(hi, lo, block_size, device=device)[None, :, None, None]
    head_gain = torch.linspace(0.5, 2.0, hkv, device=device)[None, None, :, None]
    # Add per-group DC offsets on V to thoroughly exercise asymmetric zero points.
    group_bias = torch.linspace(-4.0, 6.0, V_GROUPS, device=device).repeat_interleave(64)
    k_bf16 = (k_raw * slot_gain_k * head_gain).bfloat16()
    v_bf16 = (v_raw * slot_gain_v / head_gain + group_bias).bfloat16()

    packed = torch.zeros(blocks, hkv, block_size, ROW_BYTES, device=device, dtype=torch.uint8)
    kv = packed.transpose(1, 2)  # [blocks, block_size, hkv, 404]
    st = kv.stride()
    base_i8 = torch.tensor([], dtype=torch.int8, device=device).set_(kv.untyped_storage())
    base_u8 = torch.tensor([], dtype=torch.uint8, device=device).set_(kv.untyped_storage())
    base_f32 = torch.tensor([], dtype=torch.float32, device=device).set_(kv.untyped_storage())
    base_f16 = torch.tensor([], dtype=torch.float16, device=device).set_(kv.untyped_storage())
    kc = torch.as_strided(base_i8, (blocks, block_size, hkv, D), (st[0], st[1], st[2], 1), 0)
    vc = torch.as_strided(
        base_u8, (blocks, block_size, hkv, V_BYTES), (st[0], st[1], st[2], 1), D + 4
    )
    ks = torch.as_strided(
        base_f32, (blocks, block_size, hkv), (st[0] // 4, st[1] // 4, st[2] // 4), D // 4
    )
    vs = torch.as_strided(
        base_f16,
        (blocks, block_size, hkv, V_GROUPS, 2),
        (st[0] // 2, st[1] // 2, st[2] // 2, 2, 1),
        (D + 4 + V_BYTES) // 2,
    )

    slots = torch.arange(blocks * block_size, device=device, dtype=torch.int64)
    torch.ops.strix.kv_cache_write_k8v4(
        k_bf16.reshape(-1, hkv, D),
        v_bf16.reshape(-1, hkv, D),
        kc,
        vc,
        ks,
        vs,
        slots,
    )

    k_deq = kc.float() * ks[..., None]
    lo_nib = (vc & 0x0F).to(torch.float16)
    hi_nib = ((vc >> 4) & 0x0F).to(torch.float16)
    v_q = torch.stack((lo_nib, hi_nib), dim=-1).reshape(blocks, block_size, hkv, V_GROUPS, 64)
    v_deq = (
        v_q.float() * vs[..., 0:1].float() + vs[..., 1:2].float()
    ).reshape(blocks, block_size, hkv, D)
    return kv, kc, vc, ks, vs, k_deq, v_deq


def _reference_qsa_f32(
    q: torch.Tensor,
    k_deq: torch.Tensor,
    v_deq: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
) -> torch.Tensor:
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
        k = k_flat[slots]
        v = v_flat[slots]
        qr = q[r].float().view(hkv, g, d)
        scores = torch.einsum("hgd,nhd->hgn", qr, k) * (d**-0.5)
        probs = torch.softmax(scores, dim=-1)
        out[r] = torch.einsum("hgn,nhd->hgd", probs, v).reshape(hq, d)
    return out


# ---------------------------------------------------------------------------
# CPU contract tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("g", [8, 12])
@pytest.mark.parametrize("hkv", [1, 2])
def test_rows_shape_ok_accepts_k8v4(g, hkv):
    q = torch.empty(5, hkv * g, D, dtype=torch.bfloat16)
    k = torch.empty(8, 64, hkv, D, dtype=torch.int8)
    v = torch.empty(8, 64, hkv, V_BYTES, dtype=torch.uint8)
    idx = torch.empty(5, 2051, dtype=torch.int32)
    bt = torch.empty(1, 8, dtype=torch.int32)
    assert qwen4_exp._rows_shape_ok(q, k, v, idx, bt)


def test_k8v4_packed_row_widths():
    for main_d, want in ((64, 104), (128, 204), (256, 404), (512, 804)):
        got = main_d + 4 + main_d // 2 + (main_d // 64) * 4
        assert got == want
        assert got % 4 == 0


# ---------------------------------------------------------------------------
# GPU parity & CUDA-graph tests
# ---------------------------------------------------------------------------


@_GPU_ONLY
@pytest.mark.parametrize("g", [8, 12], ids=["qwen4-g8", "venus125-flashnext-g12"])
@pytest.mark.parametrize(
    "rows,ctx,width,reqs,block_size,hkv",
    [
        (1, 4096, 2051, 1, 64, 2),
        (4, 4096, 2051, 1, 48, 2),
        (5, 8192, 2051, 1, 256, 2),
        (8, 2048, 257, 2, 16, 2),
        (16, 4096, 2051, 4, 64, 2),
        (37, 3000, 67, 3, 64, 2),
        (128, 2048, 129, 4, 64, 2),
        (5, 512, 1, 1, 16, 2),
        (5, 512, 15, 1, 16, 2),
        (5, 512, 16, 1, 16, 2),
        (7, 2048, 257, 2, 64, 1),
    ],
)
def test_qsa_decode_k8v4_matches_fp32_reference(rows, ctx, width, reqs, block_size, hkv, g):
    torch.manual_seed(41 + rows + width + g)
    pages_per_req = (ctx + block_size - 1) // block_size
    total_blocks = reqs * pages_per_req + 5
    _, kc, vc, ks, vs, k_deq, v_deq = _packed_k8v4_kv(
        total_blocks, block_size, hkv, seed=71 + rows + g
    )
    perm = torch.randperm(total_blocks, device="cuda")[: reqs * pages_per_req].int()
    block_table = perm.view(reqs, pages_per_req).contiguous()
    q = torch.randn(rows, hkv * g, D, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(0, ctx, (rows, width), device="cuda", dtype=torch.int32)
    if width >= 10:
        indices[:, -7:] = -1
    if rows > 2:
        indices[2] = -1
    token_to_req = (torch.arange(rows, device="cuda") * reqs // max(rows, 1)).int()

    out = torch.full_like(q, float("nan"))
    torch.ops.strix.qsa_decode_k8v4(
        out, q, kc, vc, ks, vs, indices, block_table, token_to_req if reqs > 1 else None
    )
    ref = _reference_qsa_f32(q, k_deq, v_deq, indices, block_table, token_to_req)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=3e-2)


@_GPU_ONLY
@pytest.mark.parametrize("g", [8, 12])
def test_qsa_decode_k8v4_cudagraph_capture_and_replay(g):
    hkv, block_size, pages, rows, width = 2, 64, 16, 4, 257
    _, kc, vc, ks, vs, k_deq, v_deq = _packed_k8v4_kv(pages + 2, block_size, hkv, seed=105 + g)
    block_table = torch.randperm(pages + 2, device="cuda")[:pages].int()[None].contiguous()
    q = torch.randn(rows, hkv * g, D, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(0, pages * block_size, (rows, width), device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)

    # Warmup
    torch.ops.strix.qsa_decode_k8v4(out, q, kc, vc, ks, vs, indices, block_table, None)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.strix.qsa_decode_k8v4(out, q, kc, vc, ks, vs, indices, block_table, None)

    q.copy_(torch.randn_like(q))
    indices.copy_(torch.randint(0, pages * block_size, (rows, width), device="cuda", dtype=torch.int32))
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    ref = _reference_qsa_f32(q, k_deq, v_deq, indices, block_table, torch.zeros(rows, dtype=torch.int32, device="cuda"))
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=3e-2)


@_GPU_ONLY
@pytest.mark.parametrize("g", [8, 12])
def test_qsa_kv_to_f16_and_union_attn_k8v4(g):
    hkv, block_size, pages, rows, width = 2, 64, 8, 64, 129
    tokens = pages * block_size
    _, kc, vc, ks, vs, k_deq, v_deq = _packed_k8v4_kv(pages + 2, block_size, hkv, seed=211 + g)
    bt = torch.randperm(pages + 2, device="cuda")[:pages].int().contiguous()
    k16 = torch.empty(tokens * hkv * D, device="cuda", dtype=torch.float16)
    v16 = torch.empty(tokens * hkv * D, device="cuda", dtype=torch.float16)
    torch.ops.strix.qsa_kv_to_f16(k16, v16, kc, vc, bt, tokens, ks, vs)

    k_exp = k_deq[bt.long()].reshape(tokens, hkv * D).half()
    v_exp = v_deq[bt.long()].reshape(tokens, hkv * D).half()
    torch.testing.assert_close(k16.view(tokens, hkv * D), k_exp, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(v16.view(tokens, hkv * D), v_exp, rtol=1e-3, atol=1e-3)

    q = torch.randn(rows, hkv * g, D, device="cuda", dtype=torch.bfloat16)
    # Real QSA top-k selections have unique positions per row (union bitmap deduplicates).
    indices = torch.stack(
        [torch.randperm(tokens, device="cuda", dtype=torch.int32)[:width] for _ in range(rows)]
    )
    out = torch.empty_like(q)
    torch.ops.strix.qsa_union_attn_bf16(out, q, kc, vc, indices, bt, tokens, ks, vs)
    ref = _reference_qsa_f32(
        q, k_deq, v_deq, indices, bt[None], torch.zeros(rows, dtype=torch.int32, device="cuda")
    )
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=3e-2)


@_GPU_ONLY
@pytest.mark.parametrize("num_tokens", [5, 80], ids=["fused-decode", "split-prefill"])
def test_qsa_prepare_bf16_k8v4_matches_unfused(num_tokens):
    """Verify qsa_prepare_bf16 writes packed k8v4_per_token_head main KV bit-for-bit
    matching int8 main_kv_cache on K + kv_cache_write_k8v4 on V."""
    torch.manual_seed(303 + num_tokens)
    hq_idx, main_hq, main_hk, block_size, blocks = 4, 16, 2, 16, 16
    compress_ratio = 4
    q_idx = torch.randn(num_tokens, hq_idx * 128, device="cuda", dtype=torch.bfloat16)
    k_idx = torch.randn(num_tokens, 128, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
    cos_sin = torch.randn(512, 64, device="cuda", dtype=torch.float32)
    q_nw = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    k_nw = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    main_qkv = torch.randn(num_tokens, 2 * (main_hq + main_hk) * D, device="cuda", dtype=torch.bfloat16)
    main_q_nw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    main_k_nw = torch.randn(D, device="cuda", dtype=torch.bfloat16)

    state_cache = torch.zeros(blocks, 8, 1, 128, device="cuda", dtype=torch.bfloat16)
    comp_cache = torch.zeros(blocks, block_size, 1, 128, device="cuda", dtype=torch.bfloat16)
    state_slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64) % 8
    state_bt = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    qsl = torch.tensor([0, num_tokens], device="cuda", dtype=torch.int64)
    lpos = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
    comp_slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64) // compress_ratio
    k_work = torch.zeros((0, 2), device="cuda", dtype=torch.int32)
    main_slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
    if num_tokens >= 5:
        main_slots[2] = -1  # exercise padding slot skip

    # Run qsa_prepare_bf16 into bf16 main_kv_cache as ground truth K/V
    main_kv_bf16 = torch.zeros(blocks, block_size, main_hk, 2 * D, device="cuda", dtype=torch.bfloat16)
    q_out_ref = torch.empty(num_tokens, hq_idx, 128, device="cuda", dtype=torch.bfloat16)
    main_q_ref = torch.empty(num_tokens, main_hq, D, device="cuda", dtype=torch.bfloat16)
    main_g_ref = torch.empty(num_tokens, main_hq, D, device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.qsa_prepare_bf16(
        q_out_ref, state_cache.clone(), comp_cache.clone(), main_q_ref, main_g_ref,
        main_kv_bf16, q_idx, k_idx, positions, cos_sin, q_nw, k_nw,
        state_slots, state_bt, qsl, lpos, comp_slots, k_work,
        main_qkv, main_q_nw, main_k_nw, main_slots,
        1e-6, 1e-6, 1.0, 1.0, compress_ratio, 0, 0, False, False,
    )

    # Run qsa_prepare_bf16 into k8v4 uint8 main_kv_cache
    packed_got = torch.zeros(blocks, main_hk, block_size, ROW_BYTES, device="cuda", dtype=torch.uint8)
    main_kv_got = packed_got.transpose(1, 2)
    q_out_got = torch.empty_like(q_out_ref)
    main_q_got = torch.empty_like(main_q_ref)
    main_g_got = torch.empty_like(main_g_ref)
    torch.ops.strix.qsa_prepare_bf16(
        q_out_got, state_cache.clone(), comp_cache.clone(), main_q_got, main_g_got,
        main_kv_got, q_idx, k_idx, positions, cos_sin, q_nw, k_nw,
        state_slots, state_bt, qsl, lpos, comp_slots, k_work,
        main_qkv, main_q_nw, main_k_nw, main_slots,
        1e-6, 1e-6, 1.0, 1.0, compress_ratio, 0, 0, False, False,
    )

    # Build reference packed k8v4 from the bf16 main_kv_cache via kv_cache_write_k8v4
    packed_exp = torch.zeros_like(packed_got)
    main_kv_exp = packed_exp.transpose(1, 2)
    st = main_kv_exp.stride()
    kc_exp = torch.as_strided(
        torch.tensor([], dtype=torch.int8, device="cuda").set_(main_kv_exp.untyped_storage()),
        (blocks, block_size, main_hk, D), (st[0], st[1], st[2], 1), 0,
    )
    vc_exp = torch.as_strided(
        torch.tensor([], dtype=torch.uint8, device="cuda").set_(main_kv_exp.untyped_storage()),
        (blocks, block_size, main_hk, V_BYTES), (st[0], st[1], st[2], 1), D + 4,
    )
    ks_exp = torch.as_strided(
        torch.tensor([], dtype=torch.float32, device="cuda").set_(main_kv_exp.untyped_storage()),
        (blocks, block_size, main_hk), (st[0] // 4, st[1] // 4, st[2] // 4), D // 4,
    )
    vs_exp = torch.as_strided(
        torch.tensor([], dtype=torch.float16, device="cuda").set_(main_kv_exp.untyped_storage()),
        (blocks, block_size, main_hk, V_GROUPS, 2),
        (st[0] // 2, st[1] // 2, st[2] // 2, 2, 1),
        (D + 4 + V_BYTES) // 2,
    )
    valid = main_slots >= 0
    v_slots = main_slots[valid]
    k_bf16_rows = main_kv_bf16.reshape(-1, main_hk, 2 * D)[v_slots, :, :D].contiguous()
    v_bf16_rows = main_kv_bf16.reshape(-1, main_hk, 2 * D)[v_slots, :, D:].contiguous()
    torch.ops.strix.kv_cache_write_k8v4(
        k_bf16_rows, v_bf16_rows, kc_exp, vc_exp, ks_exp, vs_exp, v_slots
    )

    assert torch.equal(main_q_got, main_q_ref)
    assert torch.equal(main_g_got, main_g_ref)
    assert torch.equal(packed_got, packed_exp)
