# SPDX-License-Identifier: GPL-3.0-only
"""The --speculative-config a recipe serves with, as JSON for profile_model.py.

    python3 bench/model/recipe_spec.py qwen3.6-35b-a3b-fp8-dflash2
    python3 bench/model/recipe_spec.py qwen3.6-35b-a3b-fp8-dflash2:SPEC_TOKENS=3

The recipe is a name under docker/recipes/ (with or without .yaml) or a path,
optionally followed by `:ENV=VAL,...` as for the served tests. Compose
references (`${SPEC_TOKENS:-7}`) resolve to those overrides, else to their
defaults; the shell environment is not read, so the output is what the
committed recipe serves. Every other key ("quantization",
"attention_backend", ...) and the /models/... paths stay as they are: the
image mounts $MODELS at /models. Exits 1 when the recipe has no draft.
"""

import json
import re
import shlex
import sys
from pathlib import Path

import yaml

RECIPES = Path(__file__).resolve().parents[2] / "docker" / "recipes"
FLAG = "--speculative-config"
# ${VAR}, ${VAR:-default}, ${VAR-default}
VAR = re.compile(r"\$\{(\w+)(?::?-([^}]*))?\}")


def recipe_path(name: str) -> Path:
    p = Path(name)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p
    return RECIPES / (p.name if p.suffix in (".yaml", ".yml") else p.name + ".yaml")


def interpolate(s: str, env: dict[str, str]) -> str:
    def sub(m: re.Match) -> str:
        key, default = m.group(1), m.group(2)
        if key in env:
            return env[key]
        if default is None:
            raise KeyError(f"${{{key}}} has no default; pass {key}=... after the name")
        return default

    return VAR.sub(sub, s).replace("$$", "$")


def speculative_config(recipe: str) -> dict | None:
    """The recipe's speculative config, or None when it serves without one."""
    name, _, overrides = recipe.partition(":")
    env = dict(kv.split("=", 1) for kv in overrides.split(",") if kv)
    doc = yaml.safe_load(recipe_path(name).read_text())
    for svc in (doc.get("services") or {}).values():
        cmd = svc.get("command") or []
        if isinstance(cmd, str):
            cmd = shlex.split(cmd)
        for i, arg in enumerate(map(str, cmd)):
            if arg.startswith(FLAG + "="):
                raw = arg[len(FLAG) + 1 :]
            elif arg == FLAG and i + 1 < len(cmd):
                raw = str(cmd[i + 1])
            else:
                continue
            return json.loads(interpolate(raw, env))
    return None


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.strip().split("\n\n")[1], file=sys.stderr)
        return 2
    cfg = speculative_config(sys.argv[1])
    if cfg is None:
        print(f"{sys.argv[1]}: no {FLAG} in the recipe", file=sys.stderr)
        return 1
    print(json.dumps(cfg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
