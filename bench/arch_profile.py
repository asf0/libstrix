# SPDX-License-Identifier: GPL-3.0-only
"""Architecture profiler: which layers a checkpoint uses, which strix kernel
takes each, and how fast each runs on synthetic tensors of its real shapes.

    python3 bench/arch_profile.py inventory /mnt/8tb-usb/models/Qwen3.8-27B-FP8
    MODELS=/mnt/8tb-usb/models bench/container/run.sh \\
      python bench/arch_profile.py bench /models/Qwen3.8-27B-FP8
    python3 bench/arch_profile.py report Qwen3.8-27B-FP8 --checkpoint /mnt/8tb-usb/models/Qwen3.8-27B-FP8

`inventory` reads config.json and the safetensors headers only (CPU, plain
python3 on the host). `bench` needs the GPU and runs inside the image; every
Timing is recorded in profiles/results.db (phase "arch") as it arrives.
`report` rebuilds the tables from the DB or from a `bench --json` file.
How to read them: docs/kernels.md, "Profiling an architecture".
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # bench/: arch, results

from arch import inventory, report  # noqa: E402  (stdlib only)
from arch.schema import (  # noqa: E402
    ATTN,
    CONV,
    DRAFT,
    GDN,
    INKLING,
    KDA,
    LINEAR,
    MAMBA,
    MHC,
    MLA,
    MOE,
    QSA,
    TEXT,
    Options,
)

# --families name -> the family module that times it (imported in `bench` only).
FAMILY_MODULES = {
    LINEAR: "linear",
    MOE: "moe",
    ATTN: "attn",
    GDN: "mixers",
    MAMBA: "mixers",
    QSA: "mixers",
    INKLING: "mixers",
    CONV: "mixers",
    MLA: "raon",
    KDA: "raon",
    MHC: "raon",
}
DEFAULT_FAMILIES = ",".join(FAMILY_MODULES)


def _ints(s: str) -> tuple[int, ...]:
    return tuple(int(x.replace("_", "")) for x in s.split(",") if x.strip())


def _strs(s: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in s.split(",") if x.strip())


def _write_json(path: str, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=1, default=str)
    print(f"wrote {path}", file=sys.stderr)


def _coverage(inv):
    """(verdicts, arch notes, reason) from arch.coverage; verdicts None and
    the reason when it cannot load the kernel table (no torch)."""
    from arch import coverage  # CPU: loads the kernel table, not the HIP library

    vs = coverage.verdicts(inv)
    notes = coverage.arch_notes(inv)
    why = report.coverage_missing(inv, vs)
    return (None if why else vs), notes, why


# ---------------------------------------------------------------- inventory


def cmd_inventory(a: argparse.Namespace) -> int:
    fams = set(_strs(a.families)) if a.families else None
    said, failed, dump = False, 0, []
    for path in a.paths:
        try:
            inv = inventory.load(path)
        except (OSError, ValueError) as e:
            print(f"{path}: {e}", file=sys.stderr)
            failed += 1
            continue
        vs, notes, why = _coverage(inv)
        if why and not said:
            print(f"Coverage: {why}; verdicts left out.\n", file=sys.stderr)
            said = True
        dump.append({
            "inventory": inv.to_dict(),
            "verdicts": [v.to_dict() for v in vs] if vs is not None else None,
            "arch_notes": notes,
            "coverage": why,
        })
        if a.summary:
            print(report.summary_line(inv, vs), flush=True)
            continue
        out = [report.header_line(inv)]
        n = report.notes_section(inv, notes)
        if n:
            out.append(n)
        out.append(report.layer_table(inv, vs, fams, a.verbose))
        out.append(report.unclassified_section(inv, a.verbose))
        print("\n\n".join(out) + "\n", flush=True)
    if a.json:
        _write_json(a.json, {"checkpoints": dump})
    return 1 if failed else 0


# ---------------------------------------------------------------- bench


def _refuse(msg: str) -> int:
    print(
        f"bench: {msg}\nIt times HIP kernels on the gfx1151 and runs inside the image, e.g.\n"
        "  MODELS=/path/to/models bench/container/run.sh python bench/arch_profile.py bench /models/<checkpoint>\n"
        "`inventory` and `report` need no GPU.",
        file=sys.stderr,
    )
    return 2


def cmd_bench(a: argparse.Namespace) -> int:
    import importlib
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return _refuse("no torch in this Python.")
    if not os.path.exists("/.dockerenv") and not a.allow_host:
        return _refuse(
            "not inside a container. On the host, HIP initialization reaches every GPU it can see; "
            "pass --allow-host (with HIP_VISIBLE_DEVICES set to the gfx1151) to run here anyway."
        )
    import torch

    if not torch.cuda.is_available():
        return _refuse("torch sees no GPU.")

    from arch import timing

    fams = _strs(a.families)
    bad = [f for f in fams if f not in FAMILY_MODULES]
    if bad:
        print(f"bench: unknown families {bad}; known: {DEFAULT_FAMILIES}", file=sys.stderr)
        return 2
    d = Options()
    opts = Options(
        rows=_ints(a.rows) if a.rows else d.rows,
        depths=_ints(a.depths) if a.depths else d.depths,
        kv_dtypes=_strs(a.kv_dtypes) if a.kv_dtypes else d.kv_dtypes,
        reps=a.reps or d.reps,
        stock=not a.no_stock,
        mem_fraction=a.mem_fraction or d.mem_fraction,
    )
    timing.cap_memory(opts.mem_fraction)
    inv = inventory.load(a.checkpoint)
    pat = re.compile(a.layers) if a.layers else None
    layers = [
        x for x in inv.layers
        if x.in_budget and x.component in (TEXT, DRAFT) and x.family in fams and (pat is None or pat.search(x.key))
    ]
    if not layers:
        print(f"bench: no in-budget layers of {fams} in {inv.model}" + (f" match {a.layers!r}" if pat else ""),
              file=sys.stderr)
        return 1

    import results

    run_id = results.start_run(__file__, inv.model)
    print(f"{inv.model}: {len(layers)} layers, run {run_id}, {opts}", flush=True)
    mods = []
    for f in fams:
        name = FAMILY_MODULES[f]
        if name not in mods:
            mods.append(name)
    got = []
    interrupted = False
    try:
        for name in mods:
            mod = importlib.import_module(f"arch.{name}")
            mine = [x for x in layers if x.family in mod.FAMILIES]
            if not mine:
                continue
            print(f"\n{report.stream_header()}", flush=True)
            for t in mod.cases(mine, opts):
                got.append(t)
                print(report.stream_line(t), flush=True)
                for metric, value in (("us_strix", t.strix_us), ("us_stock", t.stock_us), ("us_floor", t.floor_us)):
                    if value is not None:
                        results.record(
                            run_id, "arch", metric, value, label=report.label(t), depth=t.depth,
                            batch=t.rows, kv_dtype=t.kv_dtype, extra=t.to_dict(),
                        )
                # A case with no time (a script pointer, a skipped or failed
                # case) still leaves its note for `report`.
                if t.strix_us is None and t.stock_us is None and t.floor_us is None:
                    results.record(
                        run_id, "arch", "note", 0.0, label=report.label(t), depth=t.depth,
                        batch=t.rows, kv_dtype=t.kv_dtype, extra=t.to_dict(),
                    )
    except KeyboardInterrupt:
        interrupted = True
        print(f"\ninterrupted: {len(got)} timings kept in run {run_id}", file=sys.stderr)
    verdicts = None
    if not interrupted:
        try:
            verdicts, _, _ = _coverage(inv)
        except Exception as e:  # noqa: BLE001 - the timings are what this run is for
            print(f"coverage failed: {type(e).__name__}: {e}", file=sys.stderr)
    if a.json:
        _write_json(a.json, {
            "model": inv.model, "path": inv.path, "run_id": run_id,
            "options": {k: list(v) if isinstance(v, tuple) else v for k, v in vars(opts).items()},
            "inventory": inv.to_dict(),
            "verdicts": [v.to_dict() for v in verdicts] if verdicts is not None else None,
            "timings": [t.to_dict() for t in got],
        })
    if interrupted:
        return 130
    print("\n" + report.budget_text(report.budget_data(inv, got)), flush=True)
    print("\n" + report.gap_text(report.gap_data(inv, verdicts, got), top=15), flush=True)
    print(f"\nFull report: python3 bench/arch_profile.py report {inv.model} --run {run_id}", flush=True)
    return 0


# ---------------------------------------------------------------- report


def _find_checkpoint(name: str, argv: list[str] | None) -> Path | None:
    """The checkpoint folder of a run: the path it was benched with, else
    $MODELS/<name>, else /models/<name> (inside the image)."""
    cands = []
    for x in argv or []:
        if Path(x).name == name:
            cands.append(Path(x))
    if os.environ.get("MODELS"):
        cands.append(Path(os.environ["MODELS"]) / name)
    cands.append(Path("/models") / name)
    for c in cands:
        if (c / "config.json").exists():
            return c
    return None


def cmd_report(a: argparse.Namespace) -> int:
    import results

    target = Path(a.model)
    name = results.model_name(a.model)
    ckpt = Path(a.checkpoint) if a.checkpoint else (target if (target / "config.json").exists() else None)
    inv = verdicts = None
    timings, argv, head = [], None, ""
    if a.from_json:
        data = json.loads(Path(a.from_json).read_text())
        timings = [report.timing_from_dict(t) for t in data.get("timings", [])]
        name = data.get("model") or name
        head = f"{name}: {len(timings)} timings from {a.from_json}"
        if ckpt is None and data.get("inventory"):
            inv = report.inventory_from_dict(data["inventory"])
            if data.get("verdicts"):
                verdicts = [report.verdict_from_dict(v) for v in data["verdicts"]]
    else:
        rows = results.query(model=name, phase="arch")
        if a.run:
            rows = [r for r in rows if r["run_id"] == a.run]
        elif rows:
            newest = rows[-1]["run_id"]
            rows = [r for r in rows if r["run_id"] == newest]
        if not rows:
            print(f"report: no phase=arch results for {name}" + (f" in run {a.run}" if a.run else "")
                  + " in profiles/results.db", file=sys.stderr)
            return 1
        r0 = rows[0]
        timings = report.timings_from_rows(rows)
        argv = json.loads(r0["argv"] or "[]")
        dirty = "+" if r0["git_dirty"] else ""
        head = (f"{name}: run {r0['run_id']} ({r0['started_at']}, commit {(r0['git_commit'] or '?')[:8]}{dirty}, "
                f"STRIX_DISABLE={r0['strix_disable'] or '(unset)'}), {len(timings)} timings")
    if inv is None:
        ckpt = ckpt or _find_checkpoint(name, argv)
        if ckpt is not None:
            inv = inventory.load(ckpt)
    if inv is not None and verdicts is None:
        verdicts, _, why = _coverage(inv)
        if why:
            head += f"\nCoverage: {why}; untimed layers are not judged in the no-HIP lists."
    measured = results.query(model=name, phase="decode", metric="decode_ms", strix_disable="")
    print(head + "\n", flush=True)
    print(report.report_text(inv, verdicts, timings, measured, a.top, a.verbose), flush=True)
    if a.json:
        _write_json(a.json, report.report_dict(inv, verdicts, timings, measured))
    return 0


# ---------------------------------------------------------------- main

INVENTORY_EPILOG = """examples:
  python3 bench/arch_profile.py inventory /mnt/8tb-usb/models/gemma-4-31B-it
  python3 bench/arch_profile.py inventory --summary /mnt/8tb-usb/models/*
  python3 bench/arch_profile.py inventory --families moe,attn --json /tmp/inv.json /mnt/8tb-usb/models/Qwen3.6-35B-A3B

Reads config.json and the safetensors headers only; no GPU, no vLLM. The
coverage columns need torch for the kernel table: with plain python3 they are
left out (said once)."""

BENCH_EPILOG = """examples:
  MODELS=/mnt/8tb-usb/models bench/container/run.sh \\
    python bench/arch_profile.py bench /models/Qwen3.8-27B-FP8
  MODELS=/mnt/8tb-usb/models bench/container/run.sh \\
    python bench/arch_profile.py bench /models/Qwen3.6-35B-A3B --families moe --rows 1,16,8192

Needs the GPU (inside the image). One case per distinct layer shape on
synthetic tensors; each Timing is printed and recorded in profiles/results.db
(phase "arch") as it arrives, so an interrupted run keeps what it measured.
One GPU job at a time."""

REPORT_EPILOG = """examples:
  python3 bench/arch_profile.py report Qwen3.8-27B-FP8 --checkpoint /mnt/8tb-usb/models/Qwen3.8-27B-FP8
  python3 bench/arch_profile.py report /mnt/8tb-usb/models/Qwen3.8-27B-FP8 --run 20261127-101500-a1b2c3
  python3 bench/arch_profile.py report --from-json profiles/arch/qwen27-fp8.json Qwen3.8-27B-FP8

No GPU. Reads the newest phase="arch" run of the model (or --run, or
--from-json) and prints the timing tables, the step budget, the gap ranking
and, when profile_model.py measured a decode step for the checkpoint, the
check line."""


def main(argv: list[str] | None = None) -> int:
    fmt = argparse.RawDescriptionHelpFormatter
    p = argparse.ArgumentParser(description=__doc__, formatter_class=fmt)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("inventory", help="layers, formats and kernel coverage (CPU)", epilog=INVENTORY_EPILOG,
                       formatter_class=fmt)
    s.add_argument("paths", nargs="+", help="checkpoint folders")
    s.add_argument("--json", metavar="FILE", help="write the Inventory and Verdicts of every checkpoint")
    s.add_argument("--families", help="comma list of families to print (linear,moe,attn,mla,gdn,kda,qsa,inkling,mhc,conv,norm,embed)")
    s.add_argument("--summary", action="store_true",
                   help="one line per checkpoint: families, formats, layers without a HIP kernel, unclassified")
    s.add_argument("-v", "--verbose", action="store_true", help="full reasons and notes, not cut")
    s.set_defaults(fn=cmd_inventory)

    s = sub.add_parser("bench", help="time every distinct layer on synthetic tensors (GPU)", epilog=BENCH_EPILOG,
                       formatter_class=fmt)
    s.add_argument("checkpoint", help="checkpoint folder (inside the image: /models/<name>)")
    s.add_argument("--families", default=DEFAULT_FAMILIES, help=f"comma list (default {DEFAULT_FAMILIES})")
    s.add_argument("--rows", help=f"batch row counts (default {','.join(map(str, Options().rows))})")
    s.add_argument("--depths", help=f"attention context depths (default {','.join(map(str, Options().depths))})")
    s.add_argument("--kv-dtypes", help=f"attention KV dtypes (default {','.join(Options().kv_dtypes)})")
    s.add_argument("--reps", type=int, help=f"timed repetitions (default {Options().reps})")
    s.add_argument("--no-stock", action="store_true", help="skip vLLM's path (strix and floor only)")
    s.add_argument("--mem-fraction", type=float,
                   help=f"GPU memory cap for this process (default {Options().mem_fraction})")
    s.add_argument("--layers", metavar="REGEX", help="only layers whose key matches (re.search)")
    s.add_argument("--json", metavar="FILE", help="also write the Inventory and every Timing")
    s.add_argument("--allow-host", action="store_true",
                   help="run outside a container (set HIP_VISIBLE_DEVICES to the gfx1151 first)")
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("report", help="timing tables, step budget, gap ranking (no GPU)", epilog=REPORT_EPILOG,
                       formatter_class=fmt)
    s.add_argument("model", help="checkpoint folder name, or its path")
    s.add_argument("--run", metavar="RUN_ID", help="this run instead of the newest")
    s.add_argument("--from-json", metavar="FILE", help="a `bench --json` file instead of the results DB")
    s.add_argument("--checkpoint", metavar="DIR", help="checkpoint folder for the layer counts")
    s.add_argument("--json", metavar="FILE", help="write the tables as JSON")
    s.add_argument("--top", type=int, default=0, help="gap ranking: first N per row count (default 0 = all)")
    s.add_argument("-v", "--verbose", action="store_true", help="full reasons and notes, not cut")
    s.set_defaults(fn=cmd_report)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
