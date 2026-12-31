# SPDX-License-Identifier: GPL-3.0-only
"""Extract and diff AMDHSA kernel resource notes from `.hip_fatbin` binaries.

Shared by `bench/model/hot_hip_build.py` (per-arm `.hip` resource reporting in
`hot_ab.py`) and `.agents/skills/design-hip-kernel/scripts/check-hip-spills.py`.

Reports raw AMDHSA YAML fields only (no computed occupancy or theoretical block
counts): `vgpr_count`, `sgpr_count`, `vgpr_spill_count`, `sgpr_spill_count`,
`private_segment_fixed_size`, `group_segment_fixed_size`, `wavefront_size`, and
`max_flat_workgroup_size`.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import tempfile

BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
DEFAULT_TARGET = "hipv4-amdgcn-amd-amdhsa--gfx1151"

INT_KEYS = (
    "vgpr_count",
    "sgpr_count",
    "vgpr_spill_count",
    "sgpr_spill_count",
    "private_segment_fixed_size",
    "group_segment_fixed_size",
    "wavefront_size",
    "max_flat_workgroup_size",
)
TRACKED_KEYS = frozenset(("name", *INT_KEYS))

_KERNEL_START_RE = re.compile(r"^  - \.([a-zA-Z0-9_]+):\s*(.*?)\s*$")
_FIELD_RE = re.compile(
    r"^    \.("
    + "|".join(("name", *INT_KEYS))
    + r"):\s*(.+?)\s*$"
)


def target_for_arch(arch: str) -> str:
    """AMDHSA offload bundle target id for a GPU arch (e.g. gfx1151)."""
    return f"hipv4-amdgcn-amd-amdhsa--{arch}"


def find_tool(name: str, llvm_bin: str | pathlib.Path | None = None) -> str:
    """Locate an ROCm LLVM binary (`llvm-objcopy`, `clang-offload-bundler`, ...)."""
    candidates: list[str] = []
    if llvm_bin is not None:
        candidates.append(str(pathlib.Path(llvm_bin) / name))
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    candidates.extend([
        os.path.join(rocm, "lib", "llvm", "bin", name),
        os.path.join(rocm, "llvm", "bin", name),
        os.path.join(rocm, "bin", name),
        shutil.which(name) or "",
    ])
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    searched = f"{llvm_bin}, " if llvm_bin is not None else ""
    raise FileNotFoundError(
        f"Required ROCm LLVM tool '{name}' not found under {searched}{rocm}/llvm/bin or PATH"
    )


def _record_field(cur: dict[str, object], key: str, val: str) -> None:
    if key not in TRACKED_KEYS or not val:
        return
    cur[key] = val if key == "name" else int(val)


def parse_notes(notes_text: str) -> list[dict[str, object]]:
    """Parse AMDHSA YAML kernel records, including kernels with no `.args` field."""
    kernels: list[dict[str, object]] = []
    in_kernels = False
    cur: dict[str, object] | None = None

    for line in notes_text.splitlines():
        if line == "amdhsa.kernels:":
            in_kernels = True
            continue
        if not in_kernels:
            continue
        if line and not line.startswith(" "):
            if cur and "name" in cur:
                kernels.append(cur)
                cur = None
            in_kernels = False
            continue
        m_start = _KERNEL_START_RE.match(line)
        if m_start:
            if cur and "name" in cur:
                kernels.append(cur)
            cur = {}
            _record_field(cur, m_start.group(1), m_start.group(2))
            continue
        if cur is not None:
            m_field = _FIELD_RE.match(line)
            if m_field:
                _record_field(cur, m_field.group(1), m_field.group(2))

    if cur and "name" in cur:
        kernels.append(cur)
    return kernels


def _bundle_targets(bundler: str, bundle_path: str) -> set[str]:
    res = subprocess.run(
        [bundler, "--list", f"--input={bundle_path}", "--type=o"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"clang-offload-bundler --list failed on {bundle_path}: {res.stderr.strip()}"
        )
    return {line.strip() for line in res.stdout.splitlines() if line.strip()}


def _matching_target_id(listed: set[str], target: str) -> str | None:
    if target in listed:
        return target
    # clang-offload-bundler --list prints `hip-...` while --unbundle accepts `hipv4-...`
    if target.startswith("hipv4-"):
        alt = "hip-" + target[len("hipv4-"):]
        if alt in listed:
            return target
    return None


def demangle_names(
    names: list[str], llvm_bin: str | pathlib.Path | None = None
) -> dict[str, str]:
    """Demangle C++/HIP symbol names via llvm-cxxfilt (or c++filt); falls back to raw names."""
    if not names:
        return {}
    unique = list(dict.fromkeys(names))
    tool = None
    for candidate in ("llvm-cxxfilt", "c++filt"):
        try:
            tool = find_tool(candidate, llvm_bin=llvm_bin)
            break
        except FileNotFoundError:
            continue
    if tool is None:
        return {n: n for n in unique}
    res = subprocess.run(
        [tool],
        input="\n".join(unique) + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return {n: n for n in unique}
    lines = res.stdout.splitlines()
    if len(lines) != len(unique):
        return {n: n for n in unique}
    return dict(zip(unique, lines))


def short_kernel_name(name: str, demangled: str | None = None) -> str:
    """Compact human-readable kernel name keeping template args and dropping parameter types."""
    s = (demangled or name).strip()
    s = s.replace("(anonymous namespace)::", "")
    # Drop parameter list starting at the first '(' outside template brackets '<...>'.
    depth_angle = 0
    for i, ch in enumerate(s):
        if ch == "<":
            depth_angle += 1
        elif ch == ">" and depth_angle > 0:
            depth_angle -= 1
        elif ch == "(" and depth_angle == 0:
            s = s[:i].rstrip()
            break
    # Drop leading return type (e.g. `void `) outside template brackets.
    if s.startswith("void "):
        s = s[5:].lstrip()
    if s.startswith("strix::"):
        s = s[len("strix::"):]
    return s or name


def inspect_so(
    so_path: pathlib.Path,
    target: str = DEFAULT_TARGET,
    llvm_bin: str | pathlib.Path | None = None,
    demangle: bool = False,
) -> list[dict[str, object]]:
    """Extract raw AMDHSA kernel notes for `target` from all `.hip_fatbin` bundles in `so_path`."""
    objcopy = find_tool("llvm-objcopy", llvm_bin=llvm_bin)
    bundler = find_tool("clang-offload-bundler", llvm_bin=llvm_bin)
    readelf = find_tool("llvm-readelf", llvm_bin=llvm_bin)

    so_path = pathlib.Path(so_path)
    if not so_path.is_file():
        raise FileNotFoundError(f"Shared object not found: {so_path}")

    with tempfile.TemporaryDirectory(prefix="strix_hip_notes_") as td:
        fb = os.path.join(td, "fatbin.bin")
        res = subprocess.run(
            [objcopy, f"--dump-section=.hip_fatbin={fb}", str(so_path), os.devnull],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"llvm-objcopy failed on {so_path}: {res.stderr.strip()}"
            )
        data = pathlib.Path(fb).read_bytes()
        offsets: list[int] = []
        pos = 0
        while True:
            idx = data.find(BUNDLE_MAGIC, pos)
            if idx == -1:
                break
            offsets.append(idx)
            pos = idx + len(BUNDLE_MAGIC)

        if not offsets:
            raise RuntimeError(f"No {BUNDLE_MAGIC!r} bundles found in .hip_fatbin of {so_path}")

        all_kernels: list[dict[str, object]] = []
        for i, start in enumerate(offsets):
            end = offsets[i + 1] if i + 1 < len(offsets) else len(data)
            bfile = os.path.join(td, f"b{i}.bin")
            cofile = os.path.join(td, f"b{i}.co")
            pathlib.Path(bfile).write_bytes(data[start:end])
            listed = _bundle_targets(bundler, bfile)
            unbundle_target = _matching_target_id(listed, target)
            if unbundle_target is None:
                continue
            u = subprocess.run(
                [
                    bundler,
                    "--unbundle",
                    f"--targets={unbundle_target}",
                    f"--input={bfile}",
                    f"--output={cofile}",
                    "--type=o",
                ],
                capture_output=True,
                text=True,
            )
            if u.returncode != 0 or not os.path.isfile(cofile) or os.path.getsize(cofile) == 0:
                raise RuntimeError(
                    f"Bundle #{i} lists {target} but failed to unbundle: {u.stderr.strip()}"
                )
            notes = subprocess.check_output([readelf, "--notes", cofile], text=True)
            all_kernels.extend(parse_notes(notes))

    if demangle and all_kernels:
        dmap = demangle_names([str(k["name"]) for k in all_kernels], llvm_bin=llvm_bin)
        for k in all_kernels:
            raw_name = str(k["name"])
            dem = dmap.get(raw_name, raw_name)
            k["demangled"] = dem
            k["short_name"] = short_kernel_name(raw_name, dem)
    return all_kernels


def _raw_fields(k: dict) -> dict[str, int]:
    return {f: int(k[f]) for f in INT_KEYS if f in k and k[f] is not None}


def diff_kernels(
    base_kernels: list[dict] | None,
    arm_kernels: list[dict],
    *,
    scope_to_arm: bool = True,
) -> dict:
    """Per-kernel raw AMDHSA diff of `arm_kernels` against `base_kernels`.

    When `base_kernels` is None, every arm kernel is reported under `kernels`
    with `has_reference=False`. When `scope_to_arm=True` (e.g. comparing a
    single-op side library against full `_C.so`), unmatched base kernels are
    ignored rather than listed under `removed`.
    """
    if base_kernels is None:
        return {
            "has_reference": False,
            "total": len(arm_kernels),
            "unchanged_count": 0,
            "changed": [],
            "added": list(arm_kernels),
            "removed": [],
        }

    base_map = {str(k["name"]): k for k in base_kernels if "name" in k}
    arm_map = {str(k["name"]): k for k in arm_kernels if "name" in k}

    changed: list[dict] = []
    added: list[dict] = []
    unchanged = 0

    for k in arm_kernels:
        name = str(k["name"])
        short = str(k.get("short_name") or short_kernel_name(name, k.get("demangled")))
        base = base_map.get(name)
        if base is None:
            added.append(k)
            continue
        bf = _raw_fields(base)
        af = _raw_fields(k)
        delta = {
            f: af[f] - bf[f]
            for f in INT_KEYS
            if f in af and f in bf and af[f] != bf[f]
        }
        if delta:
            changed.append({
                "name": name,
                "short_name": short,
                "before": bf,
                "after": af,
                "delta": delta,
            })
        else:
            unchanged += 1

    removed = (
        []
        if scope_to_arm
        else [k for k in base_kernels if str(k.get("name", "")) not in arm_map]
    )
    return {
        "has_reference": True,
        "total": len(arm_kernels),
        "unchanged_count": unchanged,
        "changed": changed,
        "added": added,
        "removed": removed,
    }


_SHORT_LABELS = (
    ("vgpr_count", "vgpr", ""),
    ("sgpr_count", "sgpr", ""),
    ("vgpr_spill_count", "vspill", ""),
    ("sgpr_spill_count", "sspill", ""),
    ("private_segment_fixed_size", "priv", "B"),
    ("group_segment_fixed_size", "lds", "B"),
    ("wavefront_size", "wf", ""),
    ("max_flat_workgroup_size", "wg", ""),
)


def format_kernel_raw(k: dict) -> str:
    """Single-line raw AMDHSA resource string for one kernel."""
    parts = []
    for key, label, unit in _SHORT_LABELS:
        if key in k and k[key] is not None:
            parts.append(f"{label}={k[key]}{unit}")
    return " ".join(parts)


def format_kernel_change(entry: dict) -> str:
    """Single-line before->after resource string for one changed kernel."""
    before, after, delta = entry["before"], entry["after"], entry["delta"]
    parts = []
    for key, label, unit in _SHORT_LABELS:
        if key not in after:
            continue
        if key in delta:
            d = delta[key]
            parts.append(f"{label}={before[key]}->{after[key]}{unit}({d:+d})")
        else:
            parts.append(f"{label}={after[key]}{unit}")
    return " ".join(parts)


def format_diff_lines(diff: dict, reference: str | None = None) -> list[str]:
    """Human-readable per-kernel diff lines (raw AMDHSA numbers only)."""
    lines: list[str] = []
    ref_label = reference or "none"
    if not diff.get("has_reference"):
        lines.append(f"ref={ref_label} ({diff['total']} kernels, raw):")
        for k in diff.get("added", []):
            short = str(k.get("short_name") or short_kernel_name(str(k["name"]), k.get("demangled")))
            lines.append(f"  {short}: {format_kernel_raw(k)}")
        return lines

    changed = diff.get("changed", [])
    added = diff.get("added", [])
    removed = diff.get("removed", [])
    unchanged = diff.get("unchanged_count", 0)
    if not changed and not added and not removed:
        lines.append(f"ref={ref_label}: {unchanged} kernel(s), identical")
        return lines

    summary = f"ref={ref_label}: {len(changed)} changed, {len(added)} added"
    if removed:
        summary += f", {len(removed)} removed"
    summary += f", {unchanged} unchanged"
    lines.append(summary)
    for entry in changed:
        lines.append(f"  ~ {entry['short_name']}: {format_kernel_change(entry)}")
    for k in added:
        short = str(k.get("short_name") or short_kernel_name(str(k["name"]), k.get("demangled")))
        lines.append(f"  + {short}: {format_kernel_raw(k)}")
    for k in removed:
        short = str(k.get("short_name") or short_kernel_name(str(k["name"]), k.get("demangled")))
        lines.append(f"  - {short}: {format_kernel_raw(k)}")
    return lines
