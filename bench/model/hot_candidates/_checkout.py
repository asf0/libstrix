# SPDX-License-Identifier: GPL-3.0-only
"""Shared by the raon_* candidates: import a module of this checkout's
plugin (python/strix_vllm/...) by path, under its own name, so an image whose
installed plugin predates it can run it. The module's own imports (strix,
strix_vllm, vllm) still resolve to the image's packages.
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# Names load_module put into sys.modules: hot_swap_ext drops them with this
# directory's modules between jobs of a long-lived engine (hot_ab.py --serve),
# so a later job reads the edited plugin files again.
HOT_MODULES: set[str] = set()


def load_module(relpath: str, name: str):
    """The module at ROOT / relpath (loaded once per name)."""
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    path = ROOT / relpath
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    HOT_MODULES.add(name)
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[name]
        raise
    return mod
