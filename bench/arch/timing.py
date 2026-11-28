# SPDX-License-Identifier: GPL-3.0-only
"""Timers and floors for the architecture profiler (GPU).

Small batches are timed under a CUDA graph: production decode runs captured
graphs, and an eager launch loop measures Python's launch rate instead (an
int8 KV write read 18 us eager and 2.4-2.8 us graphed). Large batches use GPU
events around an eager loop.

A graph replay keeps its inputs where they are, so a kernel whose weights fit
the 32 MB cache reads them from cache on every replay and looks faster than in
a model, where each layer has its own. Give such a case several weight copies
and one launch per copy (`per=` divides the time back to one call).
"""

from __future__ import annotations

import gc
from collections.abc import Callable

import torch

from .schema import DECODE_MAX_ROWS

# Measured on gfx1151 (docs/kernel-audit.md): read benchmark 243 GB/s.
READ_GBPS = 243.0
# Infinity Cache: weights below this need rotating copies to read from DRAM.
CACHE_BYTES = 32 << 20


def graph_us(launch: Callable[[], object], reps: int = 20, per: int = 1) -> float:
    """Microseconds per call of `launch` replayed as a CUDA graph, divided by
    `per` (the number of layer calls `launch` makes)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        launch()  # warm up outside the capture: lazy init cannot be captured
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        launch()
    g.replay()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(reps):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    us = a.elapsed_time(b) / reps * 1e3 / per
    del g
    return us


def event_us(launch: Callable[[], object], reps: int = 10, per: int = 1) -> float:
    """Microseconds per call of `launch` run eagerly between two GPU events."""
    for _ in range(2):
        launch()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(reps):
        launch()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps * 1e3 / per


def time_us(
    launch: Callable[[], object], rows: int, reps: int = 20, per: int = 1
) -> tuple[float, str]:
    """(microseconds per call, "graph" | "eager"). Decode-sized batches go
    under a CUDA graph; if the launch cannot be captured (host sync, a data-
    dependent shape) it falls back to the eager timer and says so."""
    if rows <= DECODE_MAX_ROWS:
        try:
            return graph_us(launch, reps, per), "graph"
        except Exception:  # noqa: BLE001 - capture failures are not ours to classify
            torch.cuda.synchronize()
    return event_us(launch, max(3, reps // 2) if rows > DECODE_MAX_ROWS else reps, per), "eager"


# Below this a read takes less than a kernel launch (1 MiB at READ_GBPS is
# 4 us): the call is launch-bound and has no read floor.
MIN_FLOOR_BYTES = 1 << 20


def read_floor_us(nbytes: int) -> float | None:
    """Time to read `nbytes` once at the measured read bandwidth; None when
    the read is too small to bound the call."""
    if nbytes < MIN_FLOOR_BYTES:
        return None
    return nbytes / (READ_GBPS * 1e9) * 1e6


def copies_for(nbytes: int, limit: int = 64) -> int:
    """How many copies of a weight of `nbytes` a case should rotate over so
    that a replay reads it from DRAM: 1 once it exceeds the cache, otherwise
    enough to cover four times the cache (a 3 MB GDN state over 8 copies
    stayed in cache and read at 400 GB/s)."""
    if nbytes >= 2 * CACHE_BYTES:
        return 1
    return max(2, min(limit, -(-4 * CACHE_BYTES // max(nbytes, 1))))


def tflops(m: int, n: int, k: int, us: float) -> float:
    """TFLOPS of an M x K by N x K GEMM that took `us` microseconds."""
    return 2.0 * m * n * k / (us * 1e-6) / 1e12


def free() -> None:
    """Release a finished case's tensors before the next one allocates."""
    gc.collect()
    torch.cuda.empty_cache()


def cap_memory(fraction: float) -> None:
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction)
