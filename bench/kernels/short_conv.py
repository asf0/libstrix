# SPDX-License-Identifier: GPL-3.0-only
"""libstrix short_conv_bf16 (LFM2 ShortConv stage in one launch) against
vLLM's path as ShortConv.forward_cuda runs it: B * x, causal_conv1d_fn
(prefill, with the per-step metadata vLLM's builder precomputes) or
causal_conv1d_update (decode / verify), C * y and the vstack.

LFM2.5-24B-A2B geometry: dim 2048, width 3, bf16 state in vLLM's SD layout.
Prefill: one sequence continuing from a cached state (a chunk of a longer
prompt), plus a varlen batch of 8 x 1k; inputs rotate over enough copies to
leave the 32 MB cache. Decode and DSpark verify (5 rows per request) are
timed under a CUDA graph with 32 calls per replay (a step's 30 conv layers).

floor = B, C and x read once + y written once at 243 GB/s (decode: launch-
bound, no floor). "conv" is vLLM's conv kernel alone, the profiler's number.
The last columns compare strix with vLLM's outputs (bitwise mismatches, max
|d|) on the first copy.

    bench/container/run.sh python bench/kernels/short_conv.py
    bench/container/run.sh python bench/kernels/short_conv.py --tpb 8,16,32
"""

import argparse
from types import SimpleNamespace

import strix
import torch
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

DIM, WIDTH = 2048, 3
READ_GBPS = 243.0
CACHE_BYTES = 32 << 20
dev = torch.device("cuda")


def graph_us(launch, reps: int = 20, per: int = 1) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        launch()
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
    return a.elapsed_time(b) / reps * 1e3 / per


def event_us(launch, reps: int = 10, per: int = 1) -> float:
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


class Case:
    def __init__(self, name, *, prefill=(), decode=0, qlen=1, copies=1, seed=0):
        g = torch.Generator(device=dev).manual_seed(seed)
        self.name, self.copies = name, copies
        self.nd = decode * qlen
        self.npt = sum(prefill)
        self.rows = self.nd + self.npt
        self.bcx = [
            torch.randn(self.rows, 3 * DIM, device=dev, generator=g).bfloat16()
            for _ in range(copies)
        ]
        self.w = (torch.randn(DIM, WIDTH, device=dev, generator=g) * 0.5).bfloat16()
        spec = qlen > 1
        npos = WIDTH - 1 + (qlen - 1)
        lines = len(prefill) + decode + 1
        self.states = (
            torch.randn(lines, npos, DIM, device=dev, generator=g)
            .bfloat16()
            .transpose(1, 2)
        )
        i32 = {"dtype": torch.int32, "device": dev}
        self.idx_d = self.qsl_d = self.nacc = None
        self.qsl_p = self.idx_p = self.init_p = self.meta = None
        if decode:
            self.idx_d = torch.arange(1, decode + 1, **i32)[:, None].repeat(1, qlen)
            if spec:
                self.qsl_d = torch.arange(0, decode * qlen + 1, qlen, **i32)
                self.nacc = torch.full((decode,), 2, **i32)
        if prefill:
            cu = [0]
            for n in prefill:
                cu.append(cu[-1] + n)
            self.qsl_p = torch.tensor(cu, **i32)
            self.idx_p = torch.arange(decode + 1, decode + 1 + len(prefill), **i32)
            self.init_p = torch.ones(len(prefill), dtype=torch.bool, device=dev)
            nums, batch_ptr, offsets = compute_causal_conv1d_metadata(
                torch.tensor(cu, dtype=torch.int32), device=dev
            )
            self.meta = SimpleNamespace(
                nums_dict=nums, batch_ptr=batch_ptr, token_chunk_offset_ptr=offsets
            )
        self.y = torch.empty(self.rows, DIM, dtype=torch.bfloat16, device=dev)

    def floor_us(self) -> float | None:
        if self.npt == 0:
            return None
        return self.rows * 4 * DIM * 2 / (READ_GBPS * 1e3)

    def strix(self, bcx, tpb=0):
        return strix.short_conv(
            bcx, self.w, None, self.states, self.nd,
            idx_d=self.idx_d, qsl_d=self.qsl_d, num_accepted=self.nacc,
            qsl_p=self.qsl_p, idx_p=self.idx_p, has_init_p=self.init_p,
            out=self.y, tok_per_block=tpb,
        )  # fmt: skip

    def vllm(self, bcx, conv_only=False):
        nd, npt = self.nd, self.npt
        B, C, x = bcx.chunk(3, dim=-1)
        outs = []
        if npt:
            if conv_only:
                bx_p = x[nd:].transpose(0, 1)  # the profiler's input: no B * x
            else:
                bx_p = (B[nd:] * x[nd:]).transpose(0, 1)
            o = causal_conv1d_fn(
                bx_p, self.w, None, activation=None, conv_states=self.states,
                has_initial_state=self.init_p, cache_indices=self.idx_p,
                metadata=self.meta, query_start_loc=self.qsl_p,
            ).transpose(0, 1)  # fmt: skip
            if conv_only:
                return o
            outs.append(C[nd:] * o)
        if nd:
            # clone: one row of x is already "contiguous", and the update writes
            # its output into its input
            bx_d = x[:nd].clone() if conv_only else (B[:nd] * x[:nd]).contiguous()
            kw = {}
            if self.qsl_d is not None:
                kw = {
                    "num_accepted_tokens": self.nacc,
                    "query_start_loc": self.qsl_d,
                    "max_query_len": self.idx_d.size(-1),
                }
            o = causal_conv1d_update(
                bx_d, self.states, self.w, None, activation=None,
                conv_state_indices=self.idx_d, **kw,
            )  # fmt: skip
            if conv_only:
                return o
            outs.insert(0, C[:nd] * o)
        return torch.vstack(outs)

    def time(self, fn) -> float:
        if self.npt:
            return event_us(lambda: [fn(b) for b in self.bcx], per=self.copies)
        calls = 32

        def launch():
            for _ in range(calls):
                fn(self.bcx[0])

        return graph_us(launch, per=calls)


def copies_for(nbytes: int) -> int:
    return 1 if nbytes >= 2 * CACHE_BYTES else max(2, -(-4 * CACHE_BYTES // nbytes))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--tpb", default="0", help="tokens per prefill block (0 = auto), comma list"
    )
    args = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.3)
    tpbs = [int(t) for t in args.tpb.split(",")]

    def prefill(name, lens):
        rows = sum(lens)
        return Case(name, prefill=lens, copies=copies_for(rows * 4 * DIM * 2))

    cases = [
        prefill("prefill 2k", [2048]),
        prefill("prefill 8k", [8192]),
        prefill("prefill 8x1k", [1024] * 8),
        Case("decode 1", decode=1),
        Case("decode 4", decode=4),
        Case("decode 16", decode=16),
        Case("verify 1x5", decode=1, qlen=5),
        Case("verify 4x5", decode=4, qlen=5),
        Case("mixed 4+2k", prefill=[2048], decode=4, copies=4),
    ]
    print(
        f"{'case':>13} {'rows':>5} {'tpb':>4} {'vllm us':>8} {'conv us':>8} {'strix us':>8} "
        f"{'floor us':>8} {'speedup':>7} {'x floor':>7} {'mism':>6} {'max|d|':>7}"
    )
    for c in cases:
        state0 = c.states.clone()
        ref = c.vllm(c.bcx[0]).clone()
        ref_state = c.states.clone()
        c.states.copy_(state0)
        tv = c.time(c.vllm)
        tconv = c.time(lambda b, c=c: c.vllm(b, conv_only=True))
        for tpb in tpbs if c.npt else [0]:
            c.states.copy_(state0)
            y = c.strix(c.bcx[0], tpb).clone()
            assert torch.equal(c.states, ref_state), (
                f"{c.name}: conv state differs from vLLM"
            )
            mism = (y != ref).sum().item()
            dmax = (y.float() - ref.float()).abs().max().item()
            ts = c.time(lambda b, c=c, tpb=tpb: c.strix(b, tpb))
            fl = c.floor_us()
            print(
                f"{c.name:>13} {c.rows:>5} {tpb:>4} {tv:8.1f} {tconv:8.1f} {ts:8.1f} "
                f"{fl if fl else float('nan'):8.1f} {tv / ts:6.2f}x "
                f"{ts / fl if fl else float('nan'):6.2f}x {mism:>6} {dmax:7.3g}",
                flush=True,
            )


if __name__ == "__main__":
    main()
