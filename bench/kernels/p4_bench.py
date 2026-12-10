# SPDX-License-Identifier: GPL-3.0-only
"""Times a P4 kernel (the frozen Triton launcher, the live one, a HIP sibling
or a prototype) under CUDA graph replay and prints microseconds per call
against the memory and compute floors.

The kernel and its inputs are the parity harness's cases (tests/p4_parity.py:
the in-model shapes of .py2cpp/p4-inventory.md). One graph holds `--calls`
launches, rotating over input copies built from different seeds until a
replay reads at least four times the 32 MB Infinity Cache, as layers with
their own weights do in a model; the replay time is divided by the launches.
Production decode replays captured graphs, so this is the time users pay;
eager launch loops measure Python's launch rate instead (memory note
kernel-timing-graphs: int8 KV write 18 us eager, 2.4-2.8 us graphed). A
launcher that cannot be captured (host sync, host-to-device copies) is timed
eagerly between GPU events and flagged "eager".

Floors: the bytes a call must move at 243 GB/s (the measured read bandwidth,
bench/arch/timing.py READ_GBPS) and its FLOPs at the 59.4 TFLOPS fp16 WMMA
peak (40 CUs x 2.9 GHz x 512 FLOP/clk, bench/kernels/raon_moe_ktile.py);
"% floor" is the larger floor over the measured time. Reads under 1 MiB are
launch-bound and get no memory floor.

    bench/container/run.sh python bench/kernels/p4_bench.py raon_expert_gemv --point w13-t1
    bench/container/run.sh python bench/kernels/p4_bench.py nvfp4_gemv_tile --impl hip:nvfp4_moe_gemv
    bench/container/run.sh python bench/kernels/p4_bench.py --all --json /work/profiles/p4/t0.json
    python bench/kernels/p4_bench.py --self-test      # CPU: timer loop, floors, every case's cost

One GPU job at a time (`flock /home/ubuntu/local-llm/worktrees/.gpu.lock`).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

import torch  # noqa: E402

import p4_parity as P  # noqa: E402

READ_GBPS = 243.0
PEAK_TFLOPS = 59.4
CACHE_BYTES = 32 << 20
MIN_FLOOR_BYTES = 1 << 20
# Input copies of one graph hold at most this many bytes together.
COPY_BUDGET = 2 << 30


def mem_floor_us(nbytes: int) -> float | None:
    if nbytes < MIN_FLOOR_BYTES:
        return None
    return nbytes / (READ_GBPS * 1e3)


def compute_floor_us(flops: int) -> float | None:
    return flops / (PEAK_TFLOPS * 1e6) if flops else None


def copies_for(nbytes: int, total_bytes: int, limit: int = 64) -> int:
    """Input copies a graph rotates over so a replay reads its bytes from
    DRAM: 1 from twice the cache, else enough for four caches, within
    COPY_BUDGET of input tensors (`total_bytes` per copy)."""
    if nbytes >= 2 * CACHE_BYTES:
        return 1
    want = max(2, min(limit, -(-4 * CACHE_BYTES // max(nbytes, 1))))
    return max(1, min(want, COPY_BUDGET // max(total_bytes, 1)))


class CudaGraphTimer:
    """Captures `launches` once and replays the graph."""

    def capture(self, launches: Sequence[Callable[[], object]]) -> object:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for f in launches:  # warm up outside the capture: lazy init, JIT compiles
                f()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for f in launches:
                f()
        g.replay()
        torch.cuda.synchronize()
        return g

    def replay_us(self, graph, reps: int) -> list[float]:
        out = []
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(reps):
            a.record()
            graph.replay()
            b.record()
            torch.cuda.synchronize()
            out.append(a.elapsed_time(b) * 1e3)
        return out

    def eager_us(self, launches: Sequence[Callable[[], object]], reps: int) -> list[float]:
        for f in launches:
            f()
        out = []
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(reps):
            torch.cuda.synchronize()
            a.record()
            for f in launches:
                f()
            b.record()
            torch.cuda.synchronize()
            out.append(a.elapsed_time(b) * 1e3)
        return out

    def recover(self) -> None:
        torch.cuda.synchronize()


class FakeTimer:
    """The timer interface on the CPU for --self-test: every launch costs
    `us` microseconds of a fake clock."""

    def __init__(self, us: float = 5.0, capturable: bool = True):
        self.us, self.capturable, self.launched = us, capturable, 0

    def capture(self, launches):
        if not self.capturable:
            raise RuntimeError("operation not permitted when stream is capturing")
        for f in launches:
            f()
            self.launched += 1
        return list(launches)

    def replay_us(self, graph, reps):
        return [self.us * len(graph)] * reps

    def eager_us(self, launches, reps):
        return [self.us * len(launches)] * reps

    def recover(self) -> None:
        pass


@dataclasses.dataclass
class Timing:
    case: str
    point: str
    impl: str
    us: float
    mode: str  # "graph" | "eager"
    copies: int
    calls: int
    bytes: int
    flops: int
    mem_floor_us: float | None
    compute_floor_us: float | None

    @property
    def floor_us(self) -> float | None:
        fl = [f for f in (self.mem_floor_us, self.compute_floor_us) if f]
        return max(fl) if fl else None

    @property
    def pct_floor(self) -> float | None:
        return 100.0 * self.floor_us / self.us if self.floor_us and self.us else None

    def row(self) -> str:
        def f(v):
            return "-" if v is None else f"{v:9.1f}"

        pct = "-" if self.pct_floor is None else f"{self.pct_floor:5.1f}%"
        return (
            f"{self.case:24s} {self.point:26s} {self.impl:24s} {self.us:9.2f} {self.mode:5s} "
            f"{f(self.mem_floor_us)} {f(self.compute_floor_us)} {pct:>7s} "
            f"{self.bytes / 1e6:9.2f} MB {self.copies:3d}x"
        )


HEADER = (
    f"{'case':24s} {'point':26s} {'impl':24s} {'us/call':>9s} {'mode':5s} "
    f"{'mem fl us':>9s} {'cmp fl us':>9s} {'% floor':>7s} {'bytes':>12s} copies"
)


def _impl_fn(case: P.Case, impl: str):
    if impl == "triton":
        import importlib

        mod = importlib.import_module(f"strix_vllm.{case.module}")
        return lambda inp: case.ref(mod, inp)
    fn, _ = P._candidate(case, impl)
    return fn


def _tensor_bytes(inp: dict) -> int:
    n = 0
    for v in inp.values():
        if isinstance(v, torch.Tensor):
            n += v.numel() * v.element_size()
        elif isinstance(v, (list, tuple)):
            n += _tensor_bytes(dict(enumerate(v)))
    return n


def time_point(
    name: str,
    point: str,
    impl: str = "triton",
    calls: int = 0,
    reps: int = 20,
    small: bool = False,
    copies: int = 0,
    timer=None,
    device=None,
    fn=None,
) -> Timing:
    """Microseconds per call of `impl` at `point`, under graph replay."""
    case = P.CASES[name]
    timer = timer or CudaGraphTimer()
    device = device if device is not None else torch.device("cuda")
    fn = fn or _impl_fn(case, impl)
    first = P.build_inputs(name, point, 0, small)
    cost = case.cost(first) if case.cost else P.Cost(0)
    n_copies = copies or copies_for(cost.bytes, _tensor_bytes(first))
    inputs = [P._to_device(case, first, device)] + [
        P.build_inputs(name, point, seed, small, device) for seed in range(1, n_copies)
    ]
    del first
    calls = calls or max(n_copies, 8)
    launches = [(lambda i=inputs[c % n_copies]: fn(i)) for c in range(calls)]
    try:
        graph = timer.capture(launches)
        samples, mode = timer.replay_us(graph, reps), "graph"
        del graph
    except Exception:  # noqa: BLE001 - not capturable: host sync, H2D copy
        timer.recover()
        samples, mode = timer.eager_us(launches, max(3, reps // 2)), "eager"
    us = statistics.median(samples) / calls
    return Timing(name, point, impl, us, mode, n_copies, calls, cost.bytes, cost.flops,
                  mem_floor_us(cost.bytes), compute_floor_us(cost.flops))


def self_test() -> int:
    """CPU only: floors, copy counts, the timer loop on a fake clock, and the
    cost of every case's points on CPU-built inputs."""
    assert mem_floor_us(MIN_FLOOR_BYTES - 1) is None
    assert abs(mem_floor_us(243_000_000) - 1000.0) < 1e-9
    assert abs(compute_floor_us(59_400_000_000) - 1000.0) < 1e-9
    assert copies_for(2 * CACHE_BYTES, 1 << 20) == 1
    assert copies_for(1 << 20, 1 << 20) == 64
    assert copies_for(16 << 20, 16 << 20) == 8
    assert copies_for(16 << 20, 1 << 30) == 2  # budget: 2 GiB of inputs
    cpu = torch.device("cpu")
    calls = []

    def fake_fn(inp):
        calls.append(inp["x"].data_ptr())
        return {"out": inp["x"]}

    timer = FakeTimer(us=5.0)
    t = time_point("rda_value_scale", "t8", impl="fake", timer=timer, device=cpu, fn=lambda i: fake_fn(
        {"x": i["proj"]}), small=True, copies=3, calls=12)
    assert t.mode == "graph" and abs(t.us - 5.0) < 1e-9 and t.copies == 3 and t.calls == 12
    assert len(set(calls)) == 3, "launches rotate over the input copies"
    t = time_point("rda_value_scale", "t8", impl="fake", timer=FakeTimer(us=7.0, capturable=False),
                   device=cpu, fn=lambda i: None, small=True, copies=1, calls=4)
    assert t.mode == "eager" and abs(t.us - 7.0) < 1e-9
    n = 0
    skipped = []
    for name, case in P.CASES.items():
        for point in case.points:
            if name in ("gdn_recoverssm_commit",):  # its builder imports vLLM (conv layout)
                try:
                    import vllm.model_executor.layers.mamba.mamba_utils  # noqa: F401
                except Exception:  # noqa: BLE001
                    skipped.append(f"{name}/{point}")
                    continue
            inp = P.build_inputs(name, point, 0, small=True)
            cost = case.cost(inp)
            assert cost.bytes > 0, f"{name}/{point}: no bytes"
            n += 1
    print(f"p4_bench self-test: OK ({n} case points costed"
          + (f", {len(skipped)} skipped without vLLM" if skipped else "") + ")")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("case", nargs="?")
    p.add_argument("--point", action="append")
    p.add_argument("--impl", default="triton", help="triton, live, hip:<name> or py:<mod>:<fn>")
    p.add_argument("--all", action="store_true", help="every case and point (triton)")
    p.add_argument("--calls", type=int, default=0, help="launches per graph (default max(copies, 8))")
    p.add_argument("--copies", type=int, default=0, help="input copies (default: cache rule)")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--small", action="store_true", help="few experts (cache-resident weights)")
    p.add_argument("--mem-fraction", type=float, default=0.3)
    p.add_argument("--json")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if not torch.cuda.is_available():
        print("p4_bench: no GPU (use --self-test on the CPU)", file=sys.stderr)
        return 2
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    todo = [(c, pt) for c in P.CASES for pt in P.CASES[c].points] if a.all else [
        (a.case, pt) for pt in (a.point or P.CASES[a.case].points)]
    print(HEADER)
    rows = []
    for name, point in todo:
        try:
            t = time_point(name, point, a.impl, a.calls, a.reps, a.small, a.copies)
        except Exception as e:  # noqa: BLE001 - report and go on with the next point
            print(f"{name:24s} {point:26s} {a.impl:24s} ERROR {type(e).__name__}: {e}")
            continue
        print(t.row(), flush=True)
        rows.append(dict(dataclasses.asdict(t), floor_us=t.floor_us, pct_floor=t.pct_floor))
        torch.cuda.empty_cache()
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
