# SPDX-License-Identifier: GPL-3.0-only
"""Adds names to STRIX_DISABLE (or STRIX_ENABLE) for the arm (undo restores):
the A/B of a switch the dispatch reads on every call, in one engine. The
C++ dispatch (`env::disabled`) and `strix_vllm.disabled` read the variable
per call; the arm's graphs are captured again after the patch, so they hold
the switched path. Switches read once at load (a class or a weight layout
picked at startup) need a recipe override instead.

The no-op guard needs a counted target: the method, module function, or
dispatcher op that reaches the switched dispatch:
- known switches pick it (`inkling2_loop*`: `Inkling2LoopDecoderLayer.blend`,
  `inkling2_moe*`: `Inkling2MoE.forward`);
- `wrap=module:Class.attr` or `wrap=module:func` names a Python callable;
- `op=<strix_op>` wraps `torch.ops.strix.<strix_op>` via `_override.Override`.

    --arm no_split=bench/model/hot_candidates/strix_disable.py:ops=inkling2_loop_split
    --arm no_combine=bench/model/hot_candidates/strix_disable.py:ops=inkling2_moe_combine
    --arm both=bench/model/hot_candidates/strix_disable.py:ops=inkling2_loop_split+inkling2_moe_combine

`env=STRIX_ENABLE` adds the names to STRIX_ENABLE instead (an opt-in
kernel's A/B):

    --arm big=bench/model/hot_candidates/strix_disable.py:ops=inkling2_loop_big,env=STRIX_ENABLE
    --arm x=bench/model/hot_candidates/strix_disable.py:ops=my_opt,op=my_op,env=STRIX_ENABLE
"""

import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"ops": None, "wrap": None, "op": None, "env": "STRIX_DISABLE"}

_WRAP = {
    "inkling2_loop": "vllm.models.inkling2.amd.loop:Inkling2LoopDecoderLayer.blend",
    "inkling2_moe": "vllm.models.inkling2.amd.moe:Inkling2MoE.forward",
}


def _targets(names, wrap):
    if wrap:
        return [wrap]
    out = []
    for n in names:
        for prefix, target in _WRAP.items():
            if n.startswith(prefix) and target not in out:
                out.append(target)
    if not out:
        raise ValueError(
            f"strix_disable: no known method reaches {names}; give wrap=module:attr or op=<strix_op>"
        )
    return out


def patch(ops=None, wrap=None, op=None, env="STRIX_DISABLE"):
    from hot_swap_ext import counted

    if env not in ("STRIX_DISABLE", "STRIX_ENABLE"):
        raise ValueError(f"strix_disable: env must be STRIX_DISABLE or STRIX_ENABLE, not {env}")
    names = [n for n in str(ops or "").split("+") if n]
    if not names:
        raise ValueError("strix_disable: give ops=<name>[+<name>...]")
    wrapped = []
    if wrap is not None or op is None:
        for target in _targets(names, wrap):
            mod_name, attr = target.split(":", 1)
            mod = importlib.import_module(mod_name)
            if "." in attr:
                cls_name, meth = attr.split(".", 1)
                owner = getattr(mod, cls_name)
                orig = owner.__dict__[meth]
                attr_name = meth
            else:
                owner = mod
                orig = getattr(owner, attr)
                attr_name = attr
            setattr(owner, attr_name, counted(orig, name=attr))
            wrapped.append((owner, attr_name, orig))
    ov = None
    if op is not None:
        from _override import Override

        ov = Override("strix", "CUDA")
        if not ov.has_kernel(op):
            ov = Override("strix", "CompositeExplicitAutograd")
        ov.wrap(op, lambda orig, *a, **kw: orig(*a, **kw))
    old = os.environ.get(env)
    have = [n for n in (old or "").split(",") if n]
    os.environ[env] = ",".join(have + [n for n in names if n not in have])

    def undo() -> None:
        if ov is not None:
            ov.undo()
        for owner, attr_name, orig in wrapped:
            setattr(owner, attr_name, orig)
        if old is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = old

    return undo
