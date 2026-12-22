#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Audit an upstream vLLM / strix-vllm rebase against every vLLM hook in libstrix.

Scans `python/strix_vllm/` for every static and dynamic `vllm.*` module import,
maps them (plus 1-hop `vllm.*` base-class modules they inherit from) to files in
a `strix-vllm` checkout, and compares `<old_ref>..<new_ref>`:

  1. Flags any `vllm.*` module referenced by `strix_vllm` that is missing in `<new_ref>`.
  2. Lists every hooked file modified between `<old_ref>` and `<new_ref>`.
  3. Reports removed classes/methods/functions and changed call signatures via AST diff.

Example:
    python3 tools/check_vllm_rebase.py --vllm ../strix-vllm a56a791f4b 3ffc4c0b67
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
STRIX_VLLM_PKG = REPO / "python" / "strix_vllm"

# String literals that look like vLLM module paths (skip logger names vllm.strix*).
_MOD_STR_RE = re.compile(r"^vllm\.(?!strix(?:_vllm)?(?:\.|$))[a-zA-Z_][a-zA-Z0-9_.]*$")
_GENERIC_ATTRS = {"__init__", "__call__", "__repr__", "__str__", "forward", "free", "reset", "clear"}


def collect_strix_vllm_refs(
    pkg_root: pathlib.Path = STRIX_VLLM_PKG,
) -> tuple[dict[str, set[str]], set[str]]:
    """Return ({module_name: imported_names}, all_referenced_attr_names) from python/strix_vllm/."""
    refs: dict[str, set[str]] = {}
    attr_names: set[str] = set()
    for py in sorted(pkg_root.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("vllm"):
                names = refs.setdefault(node.module, set())
                for alias in node.names:
                    names.add(alias.name)
                    attr_names.add(alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("vllm"):
                        refs.setdefault(alias.name, set())
            elif isinstance(node, ast.Attribute):
                attr_names.add(node.attr)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if _MOD_STR_RE.match(node.value):
                    refs.setdefault(node.value, set())
                elif node.value.isidentifier():
                    attr_names.add(node.value)
    return refs, attr_names


def _git_ls_tree(vllm_repo: pathlib.Path, ref: str) -> set[str]:
    out = subprocess.check_output(
        ["git", "-C", str(vllm_repo), "ls-tree", "-r", "--name-only", ref, "vllm"],
        text=True,
    )
    return set(out.splitlines())


def _git_show(vllm_repo: pathlib.Path, ref: str, rel_path: str) -> str | None:
    proc = subprocess.run(
        ["git", "-C", str(vllm_repo), "show", f"{ref}:{rel_path}"],
        capture_output=True,
        text=True,
    )
    return proc.stdout if proc.returncode == 0 else None


def _resolve_module_paths(mod: str, names: set[str], tree_files: set[str]) -> tuple[list[str], bool]:
    """Map a vllm.* module (and submodule aliases) to file paths in `tree_files`."""
    base = mod.replace(".", "/")
    found: list[str] = []
    mod_exists = False
    for cand in (f"{base}.py", f"{base}/__init__.py"):
        if cand in tree_files:
            found.append(cand)
            mod_exists = True
    for name in names:
        if name == "*":
            continue
        sub = f"{base}/{name}"
        for cand in (f"{sub}.py", f"{sub}/__init__.py"):
            if cand in tree_files:
                found.append(cand)
    return found, mod_exists


def _one_hop_base_files(src: str, tree_files: set[str]) -> set[str]:
    """Find vllm.* files imported by a hooked model file (catches base classes like qwen3_vl.py)."""
    out: set[str] = set()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("vllm."):
            base = node.module.replace(".", "/")
            for cand in (f"{base}.py", f"{base}/__init__.py"):
                if cand in tree_files:
                    out.add(cand)
    return out


def _format_args(a: ast.arguments) -> str:
    parts: list[str] = []
    posonly = [x.arg for x in a.posonlyargs]
    args = [x.arg for x in a.args]
    if posonly:
        parts.extend(posonly)
        parts.append("/")
    parts.extend(args)
    if a.vararg:
        parts.append(f"*{a.vararg.arg}")
    elif a.kwonlyargs:
        parts.append("*")
    parts.extend(x.arg for x in a.kwonlyargs)
    if a.kwarg:
        parts.append(f"**{a.kwarg.arg}")
    return f"({', '.join(parts)})"


def _extract_symbols(src: str) -> dict[str, str]:
    """Return {qualname: signature_or_'class'} for top-level defs and class methods."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return {}
    syms: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            syms[node.name] = _format_args(node.args)
        elif isinstance(node, ast.ClassDef):
            syms[node.name] = "class"
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    syms[f"{node.name}.{item.name}"] = _format_args(item.args)
    return syms


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vllm", required=True, type=pathlib.Path, help="Path to strix-vllm git checkout")
    ap.add_argument("old_ref", help="Previous strix-vllm commit/tag (e.g. a56a791f4b or strix/v0.3.4)")
    ap.add_argument("new_ref", nargs="?", default="HEAD", help="New strix-vllm commit/tag (default: HEAD)")
    ap.add_argument("--strict", action="store_true", help="Exit 1 if any missing modules or signature breaks found")
    args = ap.parse_args()

    refs, attr_names = collect_strix_vllm_refs()
    old_files = _git_ls_tree(args.vllm, args.old_ref)
    new_files = _git_ls_tree(args.vllm, args.new_ref)

    # Known non-file C extensions / runtime-only synthetic modules
    ignore_missing = {"vllm._custom_ops", "vllm._C", "vllm.triton_utils"}

    direct_files: set[str] = set()
    missing_mods: list[str] = []
    for mod, names in sorted(refs.items()):
        if mod in ignore_missing or mod == "vllm":
            continue
        paths, exists = _resolve_module_paths(mod, names, new_files)
        if not exists:
            # Could be an attribute on a parent module (e.g., vllm.models.foo.Bar)
            parent, _, attr = mod.rpartition(".")
            parent_paths, parent_exists = _resolve_module_paths(parent, {attr}, new_files)
            if parent_exists:
                direct_files.update(parent_paths)
            else:
                missing_mods.append(mod)
        else:
            direct_files.update(paths)

    # Also track 1-hop vllm.* imports from hooked model files (e.g. qwen3_vl.py for qwen4_exp).
    base_files: set[str] = set()
    for rel in sorted(direct_files):
        if rel.startswith(("vllm/models/", "vllm/model_executor/models/")):
            src = _git_show(args.vllm, args.new_ref, rel)
            if src:
                base_files.update(_one_hop_base_files(src, new_files))
    base_files -= direct_files

    changed_out = subprocess.check_output(
        ["git", "-C", str(args.vllm), "diff", "--name-only", f"{args.old_ref}..{args.new_ref}", "--", "vllm"],
        text=True,
    )
    changed_all = set(changed_out.splitlines())

    touched_direct = sorted(direct_files & changed_all)
    touched_bases = sorted(base_files & changed_all)

    print(f"Rebase audit: {args.old_ref}..{args.new_ref}")
    print(f"  strix_vllm references: {len(refs)} modules -> {len(direct_files)} direct files (+{len(base_files)} 1-hop base files)")
    print(f"  changed in rebase:     {len(touched_direct)} direct files, {len(touched_bases)} base files")

    issues = 0
    if missing_mods:
        issues += len(missing_mods)
        print("\n[MISSING MODULES in new_ref]")
        for m in missing_mods:
            was_old = any(
                c in old_files for c in (m.replace(".", "/") + ".py", m.replace(".", "/") + "/__init__.py")
            )
            tag = " (existed in old_ref!)" if was_old else " (optional / not in old_ref)"
            print(f"  - {m}{tag}")

    high_priority: list[str] = []

    def report_changes(label: str, files: list[str]) -> None:
        nonlocal issues
        if not files:
            return
        print(f"\n[{label}]")
        for rel in files:
            old_src = _git_show(args.vllm, args.old_ref, rel) or ""
            new_src = _git_show(args.vllm, args.new_ref, rel) or ""
            old_syms = _extract_symbols(old_src)
            new_syms = _extract_symbols(new_src)
            removed = sorted(k for k in old_syms if k not in new_syms)
            sig_changed = sorted(
                (k, old_syms[k], new_syms[k])
                for k in old_syms
                if k in new_syms and old_syms[k] != new_syms[k]
            )
            if not removed and not sig_changed:
                print(f"  {rel}  (body only; signatures unchanged)")
                continue
            print(f"  {rel}")
            for k in removed:
                issues += 1
                leaf = k.rsplit(".", 1)[-1]
                mark = "  <-- REFERENCED" if (leaf in attr_names and leaf not in _GENERIC_ATTRS) else ""
                if mark:
                    high_priority.append(f"{rel}: REMOVED {k}{'' if old_syms[k] == 'class' else old_syms[k]}")
                print(f"    REMOVED: {k}{'' if old_syms[k] == 'class' else old_syms[k]}{mark}")
            for k, s0, s1 in sig_changed:
                issues += 1
                leaf = k.rsplit(".", 1)[-1]
                mark = "  <-- REFERENCED" if (leaf in attr_names and leaf not in _GENERIC_ATTRS) else ""
                if mark:
                    high_priority.append(f"{rel}: CHANGED {k}: {s0} -> {s1}")
                print(f"    CHANGED: {k}: {s0}  ->  {s1}{mark}")

    report_changes("DIRECT HOOKED FILES CHANGED", touched_direct)
    report_changes("1-HOP MODEL BASE FILES CHANGED", touched_bases)

    if high_priority:
        print(f"\n[HIGH PRIORITY: {len(high_priority)} REFERENCED SYMBOLS REMOVED/CHANGED]")
        for item in high_priority:
            print(f"  ! {item}")

    return 1 if (args.strict and (missing_mods or high_priority)) else 0


if __name__ == "__main__":
    sys.exit(main())
