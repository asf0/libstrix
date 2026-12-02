# SPDX-License-Identifier: GPL-3.0-only
"""Shared by hip_op.py: load a side library built by
bench/model/hot_hip_build.py and point `torch.ops.strix.<op>` at its op.

The plugin calls every strix op as `torch.ops.strix.<op>(...)`, an attribute
lookup at call time on torch's op namespace object (which caches each op as
an instance attribute on first use), so setting that attribute redirects
every call site of the op at once; undo puts the built-in op back. A library
stays loaded (dlopen cannot be undone); loading the same path again reuses it.
"""

import json
import time
from pathlib import Path

# Library path -> load statistics, for every library loaded in this process.
LOADED: dict[str, dict] = {}


def _rss() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


def _signature(packet) -> str:
    """The schema without its `namespace::name`."""
    s = str(packet.default._schema)
    return s[s.index("("):]


def load(lib: str):
    """(metadata, op packet, load statistics) of side library `lib`."""
    import torch

    p = Path(lib).resolve()
    meta = json.loads(p.with_suffix(".so.json").read_text())
    stats = LOADED.get(str(p))
    if stats is None:
        torch.accelerator.synchronize()
        free0, rss0 = torch.cuda.mem_get_info()[0], _rss()
        t0 = time.perf_counter()
        torch.ops.load_library(str(p))
        stats = {
            "lib": p.name,
            "load_s": time.perf_counter() - t0,
            "rss_bytes": _rss() - rss0,
            "gpu_free_bytes_used": int(free0 - torch.cuda.mem_get_info()[0]),
            "libs_loaded": len(LOADED) + 1,
        }
        LOADED[str(p)] = stats
        print("HOTHIP load", json.dumps(stats), flush=True)
    packet = getattr(getattr(torch.ops, meta["namespace"]), meta["op"])
    return meta, packet, stats


def make_patch(lib: str):
    def patch():
        import torch
        from hot_swap_ext import counted

        meta, packet, _ = load(lib)
        op, ns = meta["op"], torch.ops.strix
        builtin = getattr(ns, op)
        if _signature(builtin) != _signature(packet):
            raise TypeError(
                f"hip_op: {meta['namespace']}::{op}{_signature(packet)} does not match "
                f"strix::{op}{_signature(builtin)}; a changed signature needs its own "
                "candidate patching the call site"
            )

        def side_op(*args, **kwargs):
            return packet(*args, **kwargs)

        setattr(ns, op, counted(side_op, name=f"{meta['namespace']}::{op}"))

        def undo() -> None:
            setattr(ns, op, builtin)

        return undo

    return patch
