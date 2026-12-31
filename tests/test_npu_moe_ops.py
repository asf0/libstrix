# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for grouped-MoE XDNA2 NPU GPU ops (csrc/npu_gpu/npu_moe_ops.hip):
  - torch.ops.strix.npu_moe_bucket
  - torch.ops.strix.npu_moe_pack_a_ptr
  - torch.ops.strix.npu_moe_epilogue_act_ptr
  - Meta / FakeTensor tracing under symbolic token count.
"""

import math

import numpy as np
import pytest
import strix
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv, StatelessSymbolicContext

GPU_ONLY = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")


# ---- Chain geometry helpers (mirrors csrc/npu/program.h) ---------------------


def chain_steps(padded_rows: int, k: int) -> int:
    kc = k // 64
    last = padded_rows // 16 - 1
    return kc * (last // 12) + 2 * ((last % 12) * kc // 24) + kc


def chain_a_bytes(padded_rows: int, k: int) -> int:
    return chain_steps(padded_rows, k) * 12288


def pad16(n: int) -> int:
    return ((n + 15) // 16) * 16


def f32_to_bf16_bits(f: np.ndarray) -> np.ndarray:
    """Matches f32_to_bf16_bits in chain_epilogue_fused.hip / npu_moe_ops.hip."""
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32).astype(np.uint64)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    r = np.where(nan, ((u >> 16) | 0x40) & 0xFFFF, r)
    return r.astype(np.uint16)


def make_activations(rows: int, k: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, k, generator=g)
    x *= torch.exp2(torch.randint(-6, 5, (rows, 1), generator=g).float())
    hot = torch.randint(0, k, (rows, 3), generator=g)
    x.scatter_(1, hot, torch.randn(rows, 3, generator=g) * 32.0)
    return x.to(torch.bfloat16)


# ---- npu_moe_bucket ----------------------------------------------------------


def _verify_bucket(topk_ids: torch.Tensor, e_npu: int) -> None:
    counts, offsets, slot_ids = torch.ops.strix.npu_moe_bucket(topk_ids, e_npu)
    torch.cuda.synchronize()

    assert counts.device == topk_ids.device and counts.dtype == torch.int32
    assert offsets.device == topk_ids.device and offsets.dtype == torch.int32
    assert slot_ids.device == topk_ids.device and slot_ids.dtype == torch.int32
    assert counts.shape == (e_npu,)
    assert offsets.shape == (e_npu,)
    assert slot_ids.shape == (topk_ids.numel(),)

    flat = topk_ids.cpu().reshape(-1).tolist()
    want_buckets: list[set[int]] = [set() for _ in range(e_npu)]
    for slot, eid in enumerate(flat):
        if 0 <= eid < e_npu:
            want_buckets[eid].add(slot)

    got_counts = counts.cpu().tolist()
    got_offsets = offsets.cpu().tolist()
    got_slots = slot_ids.cpu().tolist()

    want_counts = [len(b) for b in want_buckets]
    assert got_counts == want_counts

    running = 0
    for e in range(e_npu):
        assert got_offsets[e] == running
        c = want_counts[e]
        bucket_slice = got_slots[running : running + c]
        assert len(bucket_slice) == len(set(bucket_slice)) == c
        assert set(bucket_slice) == want_buckets[e]
        running += c


@GPU_ONLY
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "t,top_k,e_npu,e_total",
    [
        (1, 1, 1, 4),
        (16, 4, 8, 16),
        (128, 8, 32, 128),
        (512, 8, 64, 128),
        (1024, 6, 512, 512),
    ],
)
def test_bucket_uniform_and_mixed(dtype, t, top_k, e_npu, e_total):
    g = torch.Generator().manual_seed(t * 31 + top_k * 7 + e_npu)
    topk_ids = torch.randint(0, e_total, (t, top_k), generator=g, dtype=dtype).cuda()
    _verify_bucket(topk_ids, e_npu)


@GPU_ONLY
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_bucket_skewed_and_empty_experts(dtype):
    """Heavy skew onto a few NPU experts, many empty experts, plus GPU/negative IDs."""
    g = torch.Generator().manual_seed(1234)
    t, top_k, e_npu = 300, 8, 64
    ids = torch.full((t, top_k), 100, dtype=dtype)  # default GPU expert
    # Route 60% to expert 3, 15% to expert 63, 10% to expert 0, some negative (-1).
    r = torch.rand((t, top_k), generator=g)
    ids[r < 0.60] = 3
    ids[(r >= 0.60) & (r < 0.75)] = 63
    ids[(r >= 0.75) & (r < 0.85)] = 0
    ids[(r >= 0.85) & (r < 0.90)] = -1
    _verify_bucket(ids.cuda(), e_npu)


@GPU_ONLY
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_bucket_all_gpu_and_empty(dtype):
    # All GPU experts (total_npu == 0).
    ids_gpu = torch.randint(32, 128, (64, 8), dtype=dtype).cuda()
    _verify_bucket(ids_gpu, e_npu=32)

    # Empty T == 0.
    ids_empty = torch.empty((0, 8), dtype=dtype, device="cuda")
    _verify_bucket(ids_empty, e_npu=16)


# ---- npu_moe_pack_a_ptr ------------------------------------------------------


def _build_pack_plan(counts: list[int], k: int, base_gap: int = 12288) -> tuple[
    torch.Tensor, torch.Tensor, list[tuple[int, int, int, int]], int
]:
    """Builds expert_meta [num_active, 4] and group_map [total_groups, 2] for active
    experts with non-zero counts, leaving gaps between expert slices in the arena."""
    meta_rows = []
    group_rows = []
    slices = []  # (slot_start, count, a_off, a_size)
    slot_start = 0
    a_off = base_gap  # non-zero starting offset
    for count in counts:
        if count == 0:
            continue
        padded = pad16(count)
        steps = chain_steps(padded, k)
        a_size = chain_a_bytes(padded, k)
        active_idx = len(meta_rows)
        meta_rows.append([slot_start, count, a_off, steps])
        slices.append((slot_start, count, a_off, a_size))
        for local_e in range(padded // 16):
            group_rows.append([active_idx, local_e])
        slot_start += count
        a_off += a_size + base_gap

    total_arena = a_off + base_gap
    expert_meta = torch.tensor(meta_rows, dtype=torch.int64, device="cuda")
    group_map = torch.tensor(group_rows, dtype=torch.int32, device="cuda")
    return expert_meta, group_map, slices, total_arena


@GPU_ONLY
@pytest.mark.parametrize("k", [2048, 2560, 2816, 3072, 1536])
@pytest.mark.parametrize("fill", [0x00, 0xA5])
def test_pack_a_bit_exact_vs_chain_pack_a(k, fill):
    """Bit-exact comparison of arena bytes and a_scales against npu_chain_pack_a
    across K=2048 (kc=32), 2560 (kc=40), 2816 (kc=44), 3072 (kc=48), and 1536 (generic),
    with non-multiple-of-16 counts crossing the 12-slot generation boundary."""
    counts = [1, 15, 17, 63, 130, 200]
    total_npu = sum(counts)
    top_k = 8
    t = 128
    x = make_activations(t, k, seed=k + fill).cuda()

    g = torch.Generator().manual_seed(k * 13 + 5)
    # Valid slot IDs in [0, t * top_k) with random tokens and k_idx.
    slot_ids = torch.randint(0, t * top_k, (total_npu + 17,), generator=g, dtype=torch.int32).cuda()

    expert_meta, group_map, slices, total_arena = _build_pack_plan(counts, k)
    arena = torch.full((total_arena,), fill, dtype=torch.uint8, device="cuda")
    a_scales = torch.full((total_npu + 17,), -7.5, dtype=torch.float32, device="cuda")

    ret = torch.ops.strix.npu_moe_pack_a_ptr(
        x, slot_ids, top_k, expert_meta, group_map, arena.data_ptr(), arena.numel(), a_scales
    )
    torch.cuda.synchronize()
    assert ret is a_scales

    # Verify each active expert slice matches npu_chain_pack_a bit-for-bit.
    touched = np.zeros(total_arena, dtype=bool)
    for slot_start, count, a_off, a_size in slices:
        padded = pad16(count)
        toks = torch.div(slot_ids[slot_start : slot_start + count], top_k, rounding_mode="trunc")
        x_gathered = x.index_select(0, toks.long())

        ref_arena = torch.full((a_size,), fill, dtype=torch.uint8, device="cuda")
        ref_scales = torch.full((count,), -1.0, dtype=torch.float32, device="cuda")
        torch.ops.strix.npu_chain_pack_a(x_gathered, ref_arena, padded, ref_scales)
        torch.cuda.synchronize()

        got_slice = arena[a_off : a_off + a_size]
        assert torch.equal(got_slice, ref_arena), f"arena mismatch for K={k}, count={count}"

        got_s = a_scales[slot_start : slot_start + count].view(torch.int32)
        want_s = ref_scales.view(torch.int32)
        assert torch.equal(got_s, want_s), f"a_scales mismatch for K={k}, count={count}"
        touched[a_off : a_off + a_size] = True

    # Untouched gap bytes in the arena and trailing a_scales must remain intact.
    arena_cpu = arena.cpu().numpy()
    assert np.all(arena_cpu[~touched] == fill)
    assert torch.all(a_scales[total_npu:] == -7.5)


@GPU_ONLY
@pytest.mark.parametrize("k", [2048, 2816])
def test_pack_a_edge_rows_zero_nan_inf_subnormal(k):
    """Zero rows, -0.0, NaN, +/-Inf, subnormals, and unaligned strided x."""
    f = torch.zeros(18, k, dtype=torch.float32)
    f[0] = 0.0
    f[1] = -0.0
    f[2, 13] = float("nan")
    f[3, 7] = float("inf")
    f[4, 9] = float("-inf")
    f[5] = 1e-40  # subnormal bf16
    f[5, 3] = -2e-40
    f[6, 0] = 1.0
    f[7] = 3.3895e38
    f[8:] = torch.randn(10, k)
    # Make x strided with non-8-aligned row stride to cover kVecIn=False path too.
    pad_buf = torch.empty((18, k + 2), dtype=torch.bfloat16, device="cuda")
    pad_buf[:, :k] = f.to(torch.bfloat16).cuda()
    x_strided = pad_buf[:, :k]
    assert x_strided.stride(1) == 1 and x_strided.stride(0) % 8 != 0

    top_k = 4
    counts = [11, 7]
    slot_ids = (torch.arange(18, dtype=torch.int32, device="cuda") * top_k + 2)
    expert_meta, group_map, slices, total_arena = _build_pack_plan(counts, k)
    arena = torch.full((total_arena,), 0x5A, dtype=torch.uint8, device="cuda")
    a_scales = torch.full((18,), -1.0, dtype=torch.float32, device="cuda")

    torch.ops.strix.npu_moe_pack_a_ptr(
        x_strided, slot_ids, top_k, expert_meta, group_map, arena.data_ptr(), arena.numel(), a_scales
    )
    torch.cuda.synchronize()

    for slot_start, count, a_off, a_size in slices:
        padded = pad16(count)
        toks = torch.div(slot_ids[slot_start : slot_start + count], top_k, rounding_mode="trunc")
        x_g = x_strided.index_select(0, toks.long())
        ref_arena = torch.full((a_size,), 0x5A, dtype=torch.uint8, device="cuda")
        ref_scales = torch.full((count,), -1.0, dtype=torch.float32, device="cuda")
        torch.ops.strix.npu_chain_pack_a(x_g, ref_arena, padded, ref_scales)
        torch.cuda.synchronize()

        assert torch.equal(arena[a_off : a_off + a_size], ref_arena)
        assert torch.equal(
            a_scales[slot_start : slot_start + count].view(torch.int32),
            ref_scales.view(torch.int32),
        )

    # Confirm semantic scale values on edge rows.
    s = a_scales.cpu()
    assert s[0].item() == 0.0 and s[1].item() == 0.0
    assert math.isnan(s[2].item()) and math.isnan(s[3].item()) and math.isnan(s[4].item())
    assert s[5].item() > 0.0 and math.isfinite(s[7].item())


@GPU_ONLY
def test_pack_a_empty_groups_noop():
    x = torch.zeros((4, 2048), dtype=torch.bfloat16, device="cuda")
    slot_ids = torch.empty((0,), dtype=torch.int32, device="cuda")
    expert_meta = torch.empty((0, 4), dtype=torch.int64, device="cuda")
    group_map = torch.empty((0, 2), dtype=torch.int32, device="cuda")
    a_scales = torch.full((8,), 3.25, dtype=torch.float32, device="cuda")
    ret = torch.ops.strix.npu_moe_pack_a_ptr(x, slot_ids, 4, expert_meta, group_map, 0, 0, a_scales)
    assert ret is a_scales
    assert torch.all(a_scales == 3.25)


# ---- npu_moe_epilogue_act_ptr ------------------------------------------------


def _ref_epilogue_act(
    c_arena: torch.Tensor,
    pitch: int,
    shift: int,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    slot_ids: torch.Tensor,
    expert_meta: list[list[int]],
    cache2_init: torch.Tensor,
    act_kind: int,
) -> torch.Tensor:
    """Pure fp32 reference for npu_moe_epilogue_act_ptr."""
    c_bytes = c_arena.cpu().numpy()
    a_np = a_scales.cpu().numpy().astype(np.float32)
    b_np = b_scales.cpu().numpy().astype(np.float32)
    slots_np = slot_ids.cpu().numpy()
    inter = cache2_init.shape[1]
    out = cache2_init.clone().cpu()
    up_scale = np.float32(math.ldexp(1.0, shift))

    for expert_id, slot_start, count, c_off_bytes, _row_prefix in expert_meta:
        if count == 0:
            continue
        c_slice = np.frombuffer(
            c_bytes[c_off_bytes : c_off_bytes + count * pitch * 2].tobytes(), dtype=np.int16
        ).reshape(count, pitch)
        a_e = a_np[slot_start : slot_start + count, None]
        gate_c = c_slice[:, :inter].astype(np.float32)
        up_c = c_slice[:, inter : 2 * inter].astype(np.float32)
        gate = ((gate_c * up_scale) * a_e) * b_np[expert_id, :inter][None, :]
        up = ((up_c * up_scale) * a_e) * b_np[expert_id, inter : 2 * inter][None, :]

        gate_t = torch.from_numpy(gate)
        up_t = torch.from_numpy(up)
        if act_kind == 0:
            y = F.silu(gate_t) * up_t
        else:
            y = F.gelu(gate_t, approximate="tanh") * up_t
        y_bf16 = torch.from_numpy(f32_to_bf16_bits(y.numpy()).view(np.int16)).view(torch.bfloat16)
        for r in range(count):
            out[int(slots_np[slot_start + r])] = y_bf16[r]
    return out


@GPU_ONLY
@pytest.mark.parametrize(
    "act_kind,inter,pitch,shift",
    [
        (0, 512, 1200, 9),    # silu_and_mul (Qwen-style)
        (1, 704, 2400, 10),   # gelu_tanh_and_mul (Gemma4-style)
        (0, 70, 160, 8),      # non-multiple-of-4 inter (scalar fallback)
        (1, 73, 160, 7),      # odd inter (scalar fallback)
    ],
)
def test_epilogue_act_parity_and_scatter_isolation(act_kind, inter, pitch, shift):
    """Numerical parity against fp32 reference AND strict verification that
    unwritten GPU-expert rows in cache2 stay bit-for-bit untouched."""
    g = torch.Generator().manual_seed(act_kind * 1000 + inter * 17 + pitch)
    e_npu = 16
    total_slots = 120
    # Active experts with varied counts, including a 0-count entry to test binary search.
    active_specs = [(0, 1), (3, 17), (5, 0), (9, 25), (15, 7)]
    total_rows = sum(c for _, c in active_specs)

    # Choose random unique destination slots in cache2 for NPU experts; remaining
    # slots represent GPU experts and must NOT be touched.
    perm = torch.randperm(total_slots, generator=g, dtype=torch.int32)
    npu_slots = perm[:total_rows].cuda()
    gpu_slots = perm[total_rows:].long()

    # Build C arena with non-zero offsets and gaps (include a 4-byte-aligned offset too).
    meta_rows = []
    c_off = 32
    slot_start = 0
    row_prefix = 0
    for idx, (eid, count) in enumerate(active_specs):
        # Exercise c_off_bytes % 8 != 0 on one expert when inter % 4 == 0.
        if idx == 1:
            c_off += 4
        meta_rows.append([eid, slot_start, count, c_off, row_prefix])
        c_off += max(count, 1) * pitch * 2 + 64
        slot_start += count
        row_prefix += count

    c_arena = torch.randint(0, 256, (c_off,), generator=g, dtype=torch.uint8).cuda()
    # Populate valid int16 values in each active expert's C slice (moderate range for bf16 clarity).
    for _eid, _ss, count, off, _rp in meta_rows:
        if count == 0:
            continue
        vals = torch.randint(-4096, 4096, (count, pitch), generator=g, dtype=torch.int16)
        raw = vals.view(torch.uint8).reshape(-1).cuda()
        c_arena[off : off + raw.numel()] = raw

    a_scales = (torch.rand((total_rows,), generator=g, dtype=torch.float32) * 0.02 + 1e-4).cuda()
    b_scales = (torch.rand((e_npu, pitch), generator=g, dtype=torch.float32) * 0.01 + 1e-4).cuda()
    expert_meta = torch.tensor(meta_rows, dtype=torch.int64, device="cuda")

    # Fill cache2 with a distinctive sentinel pattern (GPU expert rows must keep it).
    sentinel_bits = torch.randint(0x3C00, 0x4500, (total_slots, inter), generator=g, dtype=torch.int16)
    cache2_init = sentinel_bits.view(torch.bfloat16)
    cache2 = cache2_init.clone().cuda()

    ret = torch.ops.strix.npu_moe_epilogue_act_ptr(
        c_arena.data_ptr(),
        c_arena.numel(),
        pitch,
        shift,
        a_scales,
        b_scales,
        npu_slots,
        expert_meta,
        total_rows,
        cache2,
        act_kind,
    )
    torch.cuda.synchronize()
    assert ret is cache2

    # 1. GPU expert rows in cache2 MUST be bit-for-bit untouched!
    got_cpu = cache2.cpu()
    assert torch.equal(
        got_cpu.index_select(0, gpu_slots).view(torch.int16),
        cache2_init.index_select(0, gpu_slots).view(torch.int16),
    ), "epilogue wrote to GPU expert rows in cache2!"

    # 2. NPU expert rows match fp32 reference tightly.
    ref_cpu = _ref_epilogue_act(
        c_arena, pitch, shift, a_scales, b_scales, npu_slots, meta_rows, cache2_init, act_kind
    )
    got_npu = got_cpu.index_select(0, npu_slots.cpu().long()).float()
    ref_npu = ref_cpu.index_select(0, npu_slots.cpu().long()).float()
    max_abs = (got_npu - ref_npu).abs().max().item()
    assert max_abs <= 1e-2, f"max_abs {max_abs} > 1e-2 for act_kind={act_kind}, inter={inter}"

    # Also verify bf16 ULP distance <= 1 (expf/tanhf on GPU vs libm CPU can differ by at most 1 ULP).
    got_u = got_cpu.index_select(0, npu_slots.cpu().long()).view(torch.int16).numpy().view(np.uint16)
    ref_u = ref_cpu.index_select(0, npu_slots.cpu().long()).view(torch.int16).numpy().view(np.uint16)
    # Compare ordered signed-magnitude distance (handling +/-0).
    def ordered(u: np.ndarray) -> np.ndarray:
        i = u.astype(np.int32)
        return np.where((i & 0x8000) != 0, 0x8000 - (i & 0x7FFF), 0x8000 + i)

    ulp = np.abs(ordered(got_u) - ordered(ref_u))
    # Near zero (e.g. large negative gelu_tanh saturating to 0 vs tiny subnormal),
    # ULP distance across 0 is huge even when abs error is < 1e-6; check ULP on non-tiny values.
    big = ref_npu.abs().numpy() > 1e-4
    assert int(ulp[big].max()) <= 1, f"max bf16 ULP {int(ulp[big].max())} > 1 for act_kind={act_kind}"


@GPU_ONLY
def test_epilogue_act_poisoned_nan_and_empty():
    """Poisoned NaN a_scale propagates NaN to the scattered row; total_rows==0 is a no-op."""
    inter, pitch = 64, 128
    c_arena = torch.zeros((pitch * 4,), dtype=torch.uint8, device="cuda")
    a_scales = torch.tensor([float("nan")], dtype=torch.float32, device="cuda")
    b_scales = torch.ones((2, pitch), dtype=torch.float32, device="cuda")
    slot_ids = torch.tensor([2], dtype=torch.int32, device="cuda")
    expert_meta = torch.tensor([[1, 0, 1, 0, 0]], dtype=torch.int64, device="cuda")
    cache2 = torch.ones((4, inter), dtype=torch.bfloat16, device="cuda")

    torch.ops.strix.npu_moe_epilogue_act_ptr(
        c_arena.data_ptr(), c_arena.numel(), pitch, 8, a_scales, b_scales, slot_ids, expert_meta,
        1, cache2, 0
    )
    torch.cuda.synchronize()
    assert torch.isnan(cache2[2]).all()
    assert (cache2[0] == 1.0).all() and (cache2[1] == 1.0).all() and (cache2[3] == 1.0).all()

    # Empty total_rows == 0 no-op.
    cache2_noop = torch.full((4, inter), 2.5, dtype=torch.bfloat16, device="cuda")
    ret = torch.ops.strix.npu_moe_epilogue_act_ptr(
        0, 0, pitch, 8, a_scales, b_scales, slot_ids, torch.empty((0, 5), dtype=torch.int64, device="cuda"),
        0, cache2_noop, 1
    )
    assert ret is cache2_noop
    assert (cache2_noop == 2.5).all()


# ---- Meta / FakeTensor tests (CPU, no GPU required) --------------------------


def test_meta_ops_symbolic():
    """All 3 ops trace cleanly under FakeTensorMode with a symbolic token dim."""
    env = ShapeEnv()
    mode = FakeTensorMode(shape_env=env)
    with mode:
        ctx = StatelessSymbolicContext(
            dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.STATIC],
            constraint_sizes=[None, None],
        )
        topk_ids = mode.from_tensor(torch.empty((16, 8), dtype=torch.int32), symbolic_context=ctx)
        m = topk_ids.shape[0]

        counts, offsets, slot_ids = torch.ops.strix.npu_moe_bucket(topk_ids, 64)
        assert counts.shape == (64,) and counts.dtype == torch.int32
        assert offsets.shape == (64,) and offsets.dtype == torch.int32
        assert slot_ids.shape == (m * 8,) and slot_ids.dtype == torch.int32

        x = mode.from_tensor(torch.empty((16, 2048), dtype=torch.bfloat16), symbolic_context=ctx)
        expert_meta4 = torch.empty((4, 4), dtype=torch.int64)
        group_map = torch.empty((10, 2), dtype=torch.int32)
        a_scales = torch.empty((m * 8,), dtype=torch.float32)
        out_scales = torch.ops.strix.npu_moe_pack_a_ptr(
            x, slot_ids, 8, expert_meta4, group_map, 0x1000, 1024 * 1024, a_scales
        )
        assert out_scales is a_scales

        b_scales = torch.empty((64, 1200), dtype=torch.float32)
        expert_meta5 = torch.empty((4, 5), dtype=torch.int64)
        cache2 = torch.empty((m * 8, 512), dtype=torch.bfloat16)
        out_c2 = torch.ops.strix.npu_moe_epilogue_act_ptr(
            0x2000, 1024 * 1024, 1200, 9, a_scales, b_scales, slot_ids, expert_meta5, 32, cache2, 0
        )
        assert out_c2 is cache2
