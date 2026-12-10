# SPDX-License-Identifier: GPL-3.0-only
"""strix::kv_cache_write_i8 against the strix-vllm fork's Triton
_reshape_cache_per_token_head (triton_reshape_and_cache_flash_per_token_head_quant
with KVQuantMode.INT8_PER_TOKEN_HEAD), byte for byte over the whole packed
cache.

The cache is vLLM's int8_per_token_head layout: logical [blocks, KV heads,
block_size, 2 * (D + 4)] holding [K | K scale | V | V scale] per (slot, head),
physically HND or NHD; the K / V byte views and the fp32 scale views are
carved by TritonAttentionImpl's own _pth_key_value_caches. Both copies start
from the same random bytes, so a byte written past a row, a scale in the wrong
place or a padding slot (-1) that gets written all show. Shapes: the KV heads
x head dims of the shipped TRITON_ATTN recipes, prompt and decode token
counts, int64 and int32 slot mappings, K / V as strided slices of a fused qkv
tensor and at an odd element offset (the narrow-load path), special values
(zero rows: the 1e-6 scale floor; exact .5 ties; bf16 subnormals; -0.0;
very large values), and a CUDA graph replayed over new slots and data.

    bench/container/run.sh python -m pytest tests/test_kv_cache_write_i8.py -q
"""

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

# (KV heads, head dim) of the TRITON_ATTN recipes on int8 KV: Qwen3.6-35B-A3B
# and MiniCPM-V-4.7 (2, 256), Qwen3.8-27B (4, 256), gemma-4-26B-A4B (8, 256
# sliding; 2, 512 full), gemma-4-31B (16, 256 sliding; 4, 512 full), Flint
# (4, 128), Muse-Glimmer (2, 128), DFlash 2 drafts (8, 128), LFM2.5 (8, 64).
GEOMETRIES = [(2, 256), (4, 256), (8, 256), (16, 256), (2, 512), (4, 512), (4, 128), (2, 128),
              (8, 128), (8, 64)]
PAD = 4  # sizeof(float32) / sizeof(int8)


def _impl():
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
    from vllm.v1.kv_cache_interface import KVQuantMode

    impl = object.__new__(TritonAttentionImpl)
    impl._k_scale_cache = impl._v_scale_cache = None
    impl._set_kv_ptr_range = True
    impl._kv_quant_mode = KVQuantMode.INT8_PER_TOKEN_HEAD
    return impl


def _cache(blocks, block_size, heads, d, nhd, seed):
    """A packed int8 cache of random bytes, logical [B, H, bs, 2 (D + 4)]."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    content = 2 * (d + PAD)
    shape = (blocks, block_size, heads, content) if nhd else (blocks, heads, block_size, content)
    raw = torch.randint(-128, 128, shape, generator=g, dtype=torch.int8, device="cuda")
    return raw.transpose(1, 2) if nhd else raw


def _views(kv_cache):
    impl = _impl()
    key_cache, value_cache = impl._pth_key_value_caches(kv_cache)
    return key_cache, value_cache, impl._k_scale_cache, impl._v_scale_cache


def _triton(key, value, kv_cache, slots):
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash_per_token_head_quant,
    )
    from vllm.v1.kv_cache_interface import KVQuantMode

    kc, vc, ks, vs = _views(kv_cache)
    triton_reshape_and_cache_flash_per_token_head_quant(
        key, value, kc, vc, ks, vs, slots, kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD
    )


def _strix(key, value, kv_cache, slots):
    kc, vc, ks, vs = _views(kv_cache)
    torch.ops.strix.kv_cache_write_i8(key, value, kc, vc, ks, vs, slots)


def _bytes(kv_cache):
    return kv_cache.untyped_storage()


def _assert_same(a, b):
    ua = torch.tensor([], dtype=torch.uint8, device="cuda").set_(_bytes(a))
    ub = torch.tensor([], dtype=torch.uint8, device="cuda").set_(_bytes(b))
    diff = (ua != ub).nonzero()
    assert diff.numel() == 0, f"{diff.numel()} bytes differ, first at {diff[:8].flatten().tolist()}"


def _slots(tokens, blocks, block_size, pad_every, dtype, seed):
    """Distinct slots in a random order, every pad_every-th token -1."""
    g = torch.Generator().manual_seed(seed)
    slots = torch.randperm(blocks * block_size, generator=g)[:tokens]
    if pad_every:
        slots[::pad_every] = -1
    return slots.to(dtype).cuda()


def _kv(tokens, heads, d, seed, fused=True, scale=3.0):
    """K and V as the attention layer hands them over: slices of one fused
    [T, (Hq + 2 Hkv) D] projection output (Hq = 4 Hkv), or contiguous."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    if not fused:
        k = torch.randn(tokens, heads, d, generator=g, device="cuda") * scale
        v = torch.randn(tokens, heads, d, generator=g, device="cuda") * scale
        return k.bfloat16(), v.bfloat16()
    hq = 4 * heads
    qkv = (torch.randn(tokens, (hq + 2 * heads) * d, generator=g, device="cuda") * scale).bfloat16()
    k = qkv[:, hq * d:(hq + heads) * d].view(tokens, heads, d)
    v = qkv[:, (hq + heads) * d:].view(tokens, heads, d)
    return k, v


def _run_both(key, value, blocks, block_size, nhd, slots, seed=0):
    heads, d = key.shape[1], key.shape[2]
    a = _cache(blocks, block_size, heads, d, nhd, seed)
    b = a.clone()
    _triton(key, value, a, slots)
    _strix(key, value, b, slots)
    torch.cuda.synchronize()
    _assert_same(a, b)
    return a


@pytest.mark.parametrize("heads,d", GEOMETRIES)
@pytest.mark.parametrize("nhd", [False, True])
@pytest.mark.parametrize("tokens", [1, 8, 300])
def test_matches_triton(heads, d, nhd, tokens):
    key, value = _kv(tokens, heads, d, seed=tokens * 7 + d)
    slots = _slots(tokens, 64, 16, pad_every=5 if tokens > 1 else 0, dtype=torch.int64, seed=d)
    _run_both(key, value, 64, 16, nhd, slots)


# Hybrid models page the attention KV in large blocks (a GDN state's worth).
@pytest.mark.parametrize("heads,d", [(2, 256), (4, 512), (8, 64)])
@pytest.mark.parametrize("block_size", [64, 528, 1056])
def test_large_blocks(heads, d, block_size):
    key, value = _kv(200, heads, d, seed=block_size)
    slots = _slots(200, 4, block_size, pad_every=9, dtype=torch.int64, seed=block_size)
    _run_both(key, value, 4, block_size, nhd=False, slots=slots)


@pytest.mark.parametrize("heads,d", [(2, 256), (8, 64)])
def test_int32_slots_and_contiguous_kv(heads, d):
    key, value = _kv(57, heads, d, seed=3, fused=False)
    slots = _slots(57, 16, 16, pad_every=4, dtype=torch.int32, seed=1)
    _run_both(key, value, 16, 16, nhd=True, slots=slots)


@pytest.mark.parametrize("heads,d", [(2, 256), (4, 128), (8, 64), (2, 512)])
def test_odd_offset_narrow_loads(heads, d):
    # K / V rows one element off a 16-byte boundary: the 2-byte load path.
    base = (torch.randn(33 * heads * d + 1, device="cuda") * 2).bfloat16()
    key = base[1:].view(33, heads, d)
    value = (torch.randn(33, heads, d, device="cuda") * 2).bfloat16()
    slots = _slots(33, 8, 16, pad_every=0, dtype=torch.int64, seed=2)
    _run_both(key, value, 8, 16, nhd=False, slots=slots)


@pytest.mark.parametrize("d", [64, 128, 256, 512])
def test_special_values(d):
    heads, tokens = 2, 6
    key = torch.zeros(tokens, heads, d, dtype=torch.float32, device="cuda")
    value = torch.zeros_like(key)
    # Token 0: all zero (scale = 1e-6 floor). Token 1: absmax 127 (scale 1,
    # inv 1) with exact .5 ties of both signs. Token 2: bf16 subnormals and
    # -0.0. Token 3: huge values. Token 4: one non-zero element. Token 5:
    # random with an absmax that makes inv inexact.
    ties = torch.tensor([0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 126.5, -127.5, 127.0, -127.0])
    key[1, :, : ties.numel()] = ties.cuda()
    value[1, :, : ties.numel()] = -ties.cuda()
    key[1, :, -1] = 127.0
    value[1, :, -1] = -127.0
    key[2] = torch.tensor(1e-39).cuda() * torch.randn(heads, d, device="cuda").sign()
    value[2] = -0.0
    value[2, :, 3] = 9.2e-41
    key[3] = torch.randn(heads, d, device="cuda") * 1e30
    value[3] = torch.randn(heads, d, device="cuda") * 3e38
    key[4, :, 5] = 0.0137
    value[4, :, 7] = -1e-7
    key[5] = torch.randn(heads, d, device="cuda") * 0.731
    value[5] = torch.randn(heads, d, device="cuda") * 13.3
    slots = torch.arange(tokens, device="cuda", dtype=torch.int64) * 3
    _run_both(key.bfloat16(), value.bfloat16(), 4, 16, nhd=False, slots=slots)


def test_all_padding_writes_nothing():
    key, value = _kv(16, 2, 256, seed=5)
    slots = torch.full((16,), -1, dtype=torch.int64, device="cuda")
    a = _cache(4, 16, 2, 256, False, 9)
    before = a.clone()
    _strix(key, value, a, slots)
    torch.cuda.synchronize()
    _assert_same(a, before)


def test_longer_slot_mapping():
    # The slot buffer may cover more tokens than K / V (padded rows): only
    # the first T entries are read.
    key, value = _kv(10, 4, 256, seed=6)
    slots = _slots(16, 8, 16, pad_every=0, dtype=torch.int64, seed=4)
    a = _cache(8, 16, 4, 256, True, 1)
    b = a.clone()
    _triton(key, value, a, slots[:10])
    _strix(key, value, b, slots)
    torch.cuda.synchronize()
    _assert_same(a, b)


@pytest.mark.parametrize("heads,d", [(2, 256), (4, 512)])
def test_graph_replay(heads, d):
    tokens = 8
    key, value = _kv(tokens, heads, d, seed=11)
    slots = _slots(tokens, 16, 16, pad_every=3, dtype=torch.int64, seed=11)
    b = _cache(16, 16, heads, d, False, 2)
    a = b.clone()
    kc, vc, ks, vs = _views(b)

    def run():
        torch.ops.strix.kv_cache_write_i8(key, value, kc, vc, ks, vs, slots)

    # The eager warm-up writes b: the reference gets the same write, so the
    # slots only it touches (seed 11: 20, 106, ...) agree.
    run()
    _triton(key, value, a, slots)
    torch.cuda.synchronize()
    _assert_same(a, b)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for seed in (12, 13):
        k2, v2 = _kv(tokens, heads, d, seed=seed)
        key.copy_(k2)
        value.copy_(v2)
        slots.copy_(_slots(tokens, 16, 16, pad_every=2, dtype=torch.int64, seed=seed))
        before = b.clone()
        graph.replay()
        _triton(key, value, a, slots)
        torch.cuda.synchronize()
        assert not torch.equal(before, b), "the replay wrote nothing"
        _assert_same(a, b)


def test_rejects_bad_inputs():
    key, value = _kv(4, 2, 96, seed=0, fused=False)
    a = _cache(2, 16, 2, 96, False, 0)
    with pytest.raises(RuntimeError, match="head_dim"):
        _strix(key, value, a, torch.zeros(4, dtype=torch.int64, device="cuda"))
    key, value = _kv(4, 2, 256, seed=0, fused=False)
    a = _cache(2, 16, 2, 256, False, 0)
    with pytest.raises(RuntimeError, match="slot_mapping"):
        _strix(key, value, a, torch.zeros(3, dtype=torch.int64, device="cuda"))
