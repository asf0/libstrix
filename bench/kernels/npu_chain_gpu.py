# SPDX-License-Identifier: GPL-3.0-only
"""GPU side of the NPU chain programs: npu_chain_pack_a and npu_chain_epilogue
per call at 2048 / 4096 / 8192 rows, against the memory floor and against the
torch copy the epilogue replaces.

    python bench/kernels/npu_chain_gpu.py [--rows 2048,4096,8192] [--pinned]

  pack      x [rows, 2560] bf16 -> a_scale + chain A (rows * 2560 B): reads
            rows * 5120 B, writes rows * 2560 B.
  epilogue  C16 [rows, 16800] int16 (16,480 live GDN columns) -> bf16
            [rows, 16480]: reads and writes rows * 16480 * 2 B. "split" writes
            the same columns as the GDN hook's two outputs (qkvz 16,384 + ba
            96, offset c_col); "acc" adds into the destination (27B second K
            half, one more read).
  copy      the current path's torch copy of the bf16 C view into the same
            destinations (what the epilogue replaces), for comparison.

Each kernel runs as one captured CUDA graph of --reps launches that rotate over
enough buffer copies to exceed the 32 MB infinity cache, so a call streams from
DRAM as it does in a prefill step; the time is per launch. GB/s counts the bytes
a call must move once. --pinned puts the A arena and C arena in pinned host
memory (what the NPU arenas are: host memory registered with the GPU; the
kernels take its host address, which ROCm maps for the device), else device
memory.

Needs gfx1151; no NPU, no libstrix_npu.so.
"""

import argparse

import strix
import torch

K = 2560
PITCH, N_LIVE, N_QKVZ = 16800, 16480, 16384
SHIFT = 9
CACHE_BYTES = 32 << 20


def copies_for(nbytes: int) -> int:
    """Buffer sets so that one rotation exceeds twice the infinity cache."""
    return max(2, -(-2 * CACHE_BYTES // max(nbytes, 1)) + 1)


def graph_us(launch, n: int, reps: int) -> float:
    """us per launch: `reps` launches of launch(i % n) in one CUDA graph."""
    for i in range(n):
        launch(i)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(reps):
            launch(i % n)
    graph.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    best = float("inf")
    for _ in range(5):
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        best = min(best, a.elapsed_time(b) * 1e3 / reps)
    del graph
    return best


class _DevView:
    """__cuda_array_interface__ over a device address (strix_vllm/npu.py's view)."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, False), "version": 3}


def device_view(buf: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(_DevView(buf.data_ptr(), buf.numel()), device="cuda")


def buffer(nbytes: int, pinned: bool) -> torch.Tensor:
    if pinned:
        return torch.zeros(nbytes, dtype=torch.uint8, pin_memory=True)
    return torch.zeros(nbytes, dtype=torch.uint8, device="cuda")


def bench_pack(rows: int, reps: int, pinned: bool) -> dict:
    a_len = strix.npu_chain_a_bytes(rows)
    n = copies_for(rows * K * 2 + a_len)
    xs = [(torch.randn(rows, K, device="cuda") * 3).to(torch.bfloat16) for _ in range(n)]
    arenas = [buffer(a_len, pinned) for _ in range(n)]
    scales = [torch.empty(rows, dtype=torch.float32, device="cuda") for _ in range(n)]

    def launch(i):
        torch.ops.strix.npu_chain_pack_a_ptr(xs[i], arenas[i].data_ptr(), a_len, rows, scales[i])

    us = graph_us(launch, n, reps)
    moved = rows * K * 2 + rows * K + rows * 4
    return {"kernel": "pack", "rows": rows, "us": us, "gbs": moved / us / 1e3}


def bench_epilogue(rows: int, reps: int, pinned: bool) -> list[dict]:
    c_len = rows * PITCH * 2
    n = copies_for(c_len + rows * N_LIVE * 2)
    cs = [buffer(c_len, pinned) for _ in range(n)]
    for c in cs:
        c.view(torch.int16).copy_(torch.randint(-32768, 32768, (rows * PITCH,), dtype=torch.int16))
    a = torch.rand(rows, device="cuda") * 1e-3
    b = torch.rand(PITCH, device="cuda") * 1e-4
    outs = [torch.empty((rows, N_LIVE), dtype=torch.bfloat16, device="cuda") for _ in range(n)]
    qkvz = [torch.empty((rows, N_QKVZ), dtype=torch.bfloat16, device="cuda") for _ in range(n)]
    ba = [torch.empty((rows, N_LIVE - N_QKVZ), dtype=torch.bfloat16, device="cuda") for _ in range(n)]
    op = torch.ops.strix.npu_chain_epilogue_ptr

    def full(i):
        op(cs[i].data_ptr(), c_len, PITCH, SHIFT, a, b, outs[i], rows, N_LIVE)

    def split(i):
        op(cs[i].data_ptr(), c_len, PITCH, SHIFT, a, b, qkvz[i], rows, N_QKVZ)
        op(cs[i].data_ptr(), c_len, PITCH, SHIFT, a, b, ba[i], rows, N_LIVE - N_QKVZ, c_col=N_QKVZ)

    def acc(i):
        op(cs[i].data_ptr(), c_len, PITCH, SHIFT, a, b, outs[i], rows, N_LIVE, accumulate=True)

    # The current path reads the arena through a CUDA view of its address.
    views = [device_view(c).view(torch.bfloat16).view(rows, PITCH) for c in cs]

    def copy(i):
        qkvz[i].copy_(views[i][:, :N_QKVZ])
        ba[i].copy_(views[i][:, N_QKVZ:N_LIVE])

    moved = rows * N_LIVE * 2 * 2 + rows * 4 + N_LIVE * 4
    out = []
    for name, fn, extra in (("epilogue", full, 0), ("epilogue split", split, 0),
                            ("epilogue acc", acc, rows * N_LIVE * 2), ("copy (current)", copy, 0)):
        us = graph_us(fn, n, reps)
        out.append({"kernel": name, "rows": rows, "us": us, "gbs": (moved + extra) / us / 1e3})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", default="2048,4096,8192")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--pinned", action="store_true", help="arenas in pinned host memory")
    p.add_argument("--peak-gbs", type=float, default=213.0, help="DRAM bandwidth for the floor column")
    args = p.parse_args()
    assert strix.is_supported_device(), "needs gfx1151"
    torch.manual_seed(0)
    print(f"{'kernel':<16} {'rows':>6} {'us':>9} {'GB/s':>7} {'of peak':>8}")
    for rows in (int(r) for r in args.rows.split(",")):
        assert rows % 16 == 0
        for r in [bench_pack(rows, args.reps, args.pinned), *bench_epilogue(rows, args.reps, args.pinned)]:
            print(f"{r['kernel']:<16} {r['rows']:>6} {r['us']:>9.1f} {r['gbs']:>7.1f} "
                  f"{r['gbs'] / args.peak_gbs:>7.0%}")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
