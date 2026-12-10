# SPDX-License-Identifier: GPL-3.0-only
"""Shared by hip_op.py: load a side library built by
bench/model/hot_hip_build.py and make its op the kernel of `strix::<op>`.

The side op replaces the built-in kernel at the dispatcher (the CUDA key,
_override.py), so every caller sees it: Python's `torch.ops.strix.<op>(...)`,
the C++ dispatch layer in _C.so, Inductor's generated code and references
taken before the patch. Undo drops the override; the built-in kernel is back.

A library stays loaded (dlopen cannot be undone), and a process takes one
library per namespace `strix_hot_<tag>`: a second TORCH_LIBRARY of a
namespace throws from the library's static initializer, inside dlopen, which
aborts the whole process (and a --serve engine with it). So every namespace
loaded is recorded for the life of the process (HOT_HIP_LIBS on
hot_swap_ext, which hot_ab.py's helper purge never drops; this module is
dropped and imported again after every job), and torch is asked whether the
namespace is registered already. A library whose namespace is taken is never
loaded:

- the same file (same real path), identical bytes, or the same build record
  in its .so.json (op, schema, defines, arch; the tag hashes the sources):
  the loaded op is used, with a `HOTHIP reuse` line. Builds of one tag differ
  in bytes only by the build route (precompiled headers or not, output
  directory: the __hip_cuid_* symbol), not in kernel code;
- another build record: SideLibraryConflict naming both paths (the arm is
  rejected, the engine lives).
"""

import hashlib
import json
import time
from pathlib import Path

# Library path -> load statistics, for the libraries this module instance
# loaded or reused (reset when the module is imported again).
LOADED: dict[str, dict] = {}
# The .so.json fields that identify a build (besides the namespace).
BUILD_FIELDS = ("op", "schema", "defines", "arch")


class SideLibraryConflict(RuntimeError):
    """A side library whose namespace another, different build registered."""


def registry() -> dict:
    """namespace -> {"path", "sha256", "meta", "stats"} of the library that
    registered it, for the life of the process (kept on hot_swap_ext)."""
    import hot_swap_ext

    reg = getattr(hot_swap_ext, "HOT_HIP_LIBS", None)
    if reg is None:
        reg = {}
        hot_swap_ext.HOT_HIP_LIBS = reg
    return reg


def _rss() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _signature(packet) -> str:
    """The schema without its `namespace::name`."""
    s = str(packet.default._schema)
    return s[s.index("("):]


def registered(torch, namespace: str, op: str) -> bool:
    """Whether torch's dispatcher has `namespace::op` (a schema lookup:
    loads nothing). False when this torch has no such query."""
    try:
        torch._C._dispatch_find_schema_or_throw(f"{namespace}::{op}", "")
    except (RuntimeError, AttributeError):
        return False
    return True


def _match(p: Path, meta: dict, rec: dict) -> str:
    """Why library `p` (its .so.json `meta`) may use the op that `rec`'s
    library registered; SideLibraryConflict when it may not."""
    if rec["path"] is None:
        return "registered before by a library this loader did not load"
    if str(p) == rec["path"]:
        return "same file"
    if _sha256(p) == rec["sha256"]:
        return "identical bytes"
    old = rec["meta"]
    differ = [k for k in BUILD_FIELDS if meta.get(k) != old.get(k)]
    if differ:
        raise SideLibraryConflict(
            f"hip_op: {p} registers namespace {meta['namespace']}, which {rec['path']} "
            f"registered already in this process, but the two builds differ in "
            f"{', '.join(differ)}; a second library of one namespace would abort the "
            "process, so it is not loaded (rebuild it with hot_hip_build.py, or restart "
            "the engine)")
    pch, old_pch = meta.get("pch"), old.get("pch")
    return ("same build, other bytes"
            + ("" if pch == old_pch else f" (precompiled headers: {pch} here, {old_pch} loaded)"))


def load(lib: str):
    """(metadata, op packet, load statistics) of side library `lib`."""
    import torch

    p = Path(lib).resolve()
    meta = json.loads(p.with_suffix(".so.json").read_text())
    ns, op = meta["namespace"], meta["op"]
    stats = LOADED.get(str(p))
    if stats is None:
        reg = registry()
        rec = reg.get(ns)
        if rec is None and registered(torch, ns, op):
            rec = reg[ns] = {"path": None, "sha256": None, "meta": {}, "stats": None}
        if rec is None:
            torch.accelerator.synchronize()
            free0, rss0 = torch.cuda.mem_get_info()[0], _rss()
            t0 = time.perf_counter()
            torch.ops.load_library(str(p))
            stats = {
                "lib": p.name,
                "load_s": time.perf_counter() - t0,
                "rss_bytes": _rss() - rss0,
                "gpu_free_bytes_used": int(free0 - torch.cuda.mem_get_info()[0]),
                "libs_loaded": len(reg) + 1,
            }
            reg[ns] = {"path": str(p), "sha256": _sha256(p), "meta": meta, "stats": stats}
            print("HOTHIP load", json.dumps(stats), flush=True)
        else:
            why = _match(p, meta, rec)
            stats = {"lib": p.name, "namespace": ns, "loaded_from": rec["path"], "match": why}
            print("HOTHIP reuse", json.dumps(stats), flush=True)
        LOADED[str(p)] = stats
    packet = getattr(getattr(torch.ops, ns), op)
    return meta, packet, stats


def make_patch(lib: str):
    def patch():
        import torch
        from _override import Override
        from hot_swap_ext import counted

        meta, packet, _ = load(lib)
        op = meta["op"]
        builtin = getattr(torch.ops.strix, op)
        if _signature(builtin) != _signature(packet):
            raise TypeError(
                f"hip_op: {meta['namespace']}::{op}{_signature(packet)} does not match "
                f"strix::{op}{_signature(builtin)}; a changed signature needs its own "
                "candidate patching the call site"
            )

        def side_op(*args, **kwargs):
            return packet(*args, **kwargs)

        ov = Override("strix", "CUDA")
        ov.replace(op, counted(side_op, name=f"{meta['namespace']}::{op}"))
        return ov.undo

    return patch
