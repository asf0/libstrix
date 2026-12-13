# SPDX-License-Identifier: GPL-3.0-only
"""smoke.py --fast: the tier roster names real, resolvable top-level recipes,
--fast resolves to exactly that roster, and --fast together with explicit
targets is a usage error. CPU only (check() is stubbed; no container starts)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench" / "container"))
pytest.importorskip("yaml")
import smoke  # noqa: E402
from common import RECIPES, recipe_command, recipe_env  # noqa: E402


def test_roster_names_resolvable_top_level_recipes():
    assert len(smoke.FAST_RECIPES) >= 10, "the fast tier must keep broad coverage"
    assert len(set(smoke.FAST_RECIPES)) == len(smoke.FAST_RECIPES)
    default = {p.name for p in RECIPES.glob("*.yaml") if p.name != "common.yaml"}
    for name in smoke.FAST_RECIPES:
        assert "+" not in name and ":" not in name  # plain top-level recipes
        assert name in default, f"{name} is not a top-level recipe"
        assert (RECIPES / name).is_file()


def test_roster_recipes_resolve_under_the_harness():
    for name in smoke.FAST_RECIPES:
        assert recipe_command(name), name  # raises on a malformed recipe
        assert recipe_env(name), name  # ${VAR:-default} resolution over the base


def test_fast_runs_exactly_the_roster(monkeypatch):
    seen = []

    def fake_check(target):
        seen.append(target)
        return {"recipe": target, "pass": True}

    monkeypatch.setattr(smoke, "check", fake_check)
    monkeypatch.setattr(sys, "argv", ["smoke.py", "--fast"])
    with pytest.raises(SystemExit) as excinfo:
        smoke.main()
    assert excinfo.value.code == 0
    assert seen == smoke.FAST_RECIPES


def test_fast_with_explicit_targets_is_an_error(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smoke.py", "--fast", "raon-1-mini-dflash2.yaml"])
    with pytest.raises(SystemExit) as excinfo:
        smoke.main()
    assert excinfo.value.code == 2  # argparse usage error, before any recipe runs
