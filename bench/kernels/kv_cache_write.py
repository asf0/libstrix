# SPDX-License-Identifier: GPL-3.0-only
# ruff: noqa: B023  (the timed closures run inside their loop iteration)
"""int8_per_token_head KV cache write: strix::kv_cache_write_i8 against the
strix-vllm fork's Triton _reshape_cache_per_token_head and the bytes floor,
per (KV heads, head dim) of the shipped TRITON_ATTN recipes and token count.

    bench/container/run.sh python bench/kernels/kv_cache_write.py
    bench/container/run.sh python bench/kernels/kv_cache_write.py --tokens 1,8,2048 --geom 2x256,4x512

Times are CUDA-graph replays (decode and prefill alike), median of --iters,
on a cache of --blocks x 16 slots in the NHD layout vLLM allocates, K / V as
slices of a fused qkv projection output. The floor is the bytes one call must
move at 243 GB/s: K and V read (2 T H D bf16), their codes and scales written
(2 T H (D + 4) bytes). "same" compares the whole cache after one call of each.
A layer runs one call per step, so a step costs layers x this.
"""

import argparse

import strix  # noqa: F401  (registers torch.ops.strix)
import torch

FLOOR_GBS = 243.0
PAD = 4
# (KV heads, head dim): Qwen3.6-35B-A3B / MiniCPM-V (2, 256), Qwen3.8-27B (4,
# 256), gemma-4 sliding (8, 256; 16, 256) and full (2, 512; 4, 512), Flint /
# DFlash drafts / Muse-Glimmer (4, 128; 8, 128; 2, 128), LFM2.5 (8, 64).
GEOMS = "2x256,4x256,8x256,16x256,2x512,4x512,2x128,4x128,8x128,8x64"


def _time(fn, iters: int) -> float:
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    times.sort()
    return times[len(times) // 2]


def _views(kv_cache):
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
    from vllm.v1.kv_cache_interface import KVQuantMode

    impl = object.__new__(TritonAttentionImpl)
    impl._k_scale_cache = impl._v_scale_cache = None
    impl._set_kv_ptr_range = True
    impl._kv_quant_mode = KVQuantMode.INT8_PER_TOKEN_HEAD
    kc, vc = impl._pth_key_value_caches(kv_cache)
    return kc, vc, impl._k_scale_cache, impl._v_scale_cache


def main() -> None:
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash_per_token_head_quant,
    )
    from vllm.v1.kv_cache_interface import KVQuantMode

    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="1,4,8,16,64,512,2048,8192")
    ap.add_argument("--geom", default=GEOMS, help="KVheads x head_dim, comma-separated")
    ap.add_argument("--blocks", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()
    print(f"{'geom':>7} {'tokens':>6} {'triton us':>10} {'strix us':>9} {'floor us':>9} "
          f"{'x':>6} {'vs floor':>8} same")
    for geom in args.geom.split(","):
        heads, d = (int(x) for x in geom.split("x"))
        raw = torch.randint(-128, 128, (args.blocks, 16, heads, 2 * (d + PAD)),
                            dtype=torch.int8, device="cuda")
        kv_a = raw.transpose(1, 2)
        kv_b = raw.clone().transpose(1, 2)
        va, vb = _views(kv_a), _views(kv_b)
        for tokens in (int(t) for t in args.tokens.split(",")):
            hq = 4 * heads
            qkv = torch.randn(tokens, (hq + 2 * heads) * d, device="cuda").bfloat16()
            key = qkv[:, hq * d:(hq + heads) * d].view(tokens, heads, d)
            value = qkv[:, (hq + heads) * d:].view(tokens, heads, d)
            slots = torch.randperm(args.blocks * 16, device="cuda")[:tokens].to(torch.int64)

            def triton():
                triton_reshape_and_cache_flash_per_token_head_quant(
                    key, value, *va, slots, kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD
                )

            def hip():
                torch.ops.strix.kv_cache_write_i8(key, value, *vb, slots)

            t_tri = _time(triton, args.iters)
            t_hip = _time(hip, args.iters)
            triton()
            hip()
            torch.cuda.synchronize()
            same = torch.equal(kv_a, kv_b)
            nbytes = 2 * tokens * heads * d * 2 + 2 * tokens * heads * (d + PAD)
            floor = nbytes / FLOOR_GBS / 1e3
            print(f"{geom:>7} {tokens:6d} {t_tri:10.1f} {t_hip:9.1f} {floor:9.2f} "
                  f"{t_tri / t_hip:6.2f} {t_hip / floor:8.2f} {'yes' if same else 'NO'}")


if __name__ == "__main__":
    main()
