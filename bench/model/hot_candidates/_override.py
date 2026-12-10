# SPDX-License-Identifier: GPL-3.0-only
"""Replace or wrap the kernel of a torch op at the dispatcher, for one arm.

Candidates used to swap a kernel with `setattr(torch.ops.strix, op, fn)`.
That reaches Python callers that look the op up at call time and nothing
else: ops called from C++ (the dispatch layer in _C.so calls kernels through
cached dispatcher handles), from Inductor's generated code or through a
reference taken earlier never see it. An override registered at the
dispatcher reaches every caller:

    from _override import Override

    ov = Override()                              # namespace "strix", key "CUDA"
    ov.replace("w8a16_stream_gemm", side_op)     # side_op(*args, **kwargs)
    ov.wrap("w8a8_wmma_gemm", timed)             # timed(orig, *args, **kwargs)
    ...
    ov.undo()                                    # the built-in kernels again

- `replace(op, fn)` registers `fn` as op's kernel for the key
  (torch.library.Library(ns, "IMPL").impl(op, fn, key)).
- `wrap(op, fn)` takes the kernel registered now
  (torch.library.get_kernel(op, key)) before registering `fn` in its place,
  and passes `fn` a callable `orig(*args, **kwargs)` that runs that kernel
  (call_boxed, below the override: no recursion). For timing or checking
  around the built-in kernel (strix_optime.py).
- Ops without a tensor argument (the MoE tile policies, moe_min_rows_ok,
  the decode geometry checks) dispatch to their CompositeExplicitAutograd
  kernel, never to CUDA: override them with
  `Override("strix", "CompositeExplicitAutograd")`. That key reaches every
  backend, so composite ops with tensors (moe_decode_pair) take it too.
  `wrap` there runs the composite kernel registered now.
- `undo()` drops every registration of this Override (Library._destroy());
  the kernels registered before are back. Overrides nest: undo the inner one
  first.

A graph captured with the override replays the override's kernels, so
candidates that only change kernels are RECAPTURE_ONLY: the Python override
runs while a graph is captured, never at replay. The production path is
untouched: nothing here runs unless a candidate installs it.

No-op guard (hot_swap_ext, hot_ab_util.reach_problems):

- Every kernel registered here is counted (hot_swap_ext.counted, counter
  `namespace::op`, or the name of an fn that is counted already), so an arm
  whose override is never reached is rejected. `optional="reason"` (on the
  Override, or per replace / wrap) marks targets a model may legitimately
  not call (strix_optime.py wraps every op); `count=False` registers
  uncounted. Outside the engine (no hot_swap_ext importable) nothing is
  counted.
- Each Override with registrations is listed in hot_swap_ext._OVERRIDES, so
  the harness undoes one a candidate's undo() left behind.
- undo() checks that the dispatcher's entry of each op for this key is back
  to what it was before this Override (torch._C._dispatch_dump), and raises
  otherwise (overrides of one op and key undone out of order).
"""

from __future__ import annotations

import functools
from collections.abc import Callable


# Alias keys hold no runtime kernel of their own: wrap() takes the kernel the
# dispatcher computed for them, which sits in the Undefined slot (where ops
# without tensor arguments dispatch) as in every backend slot without a
# kernel of its own.
_ALIAS_KEYS = {
    "CompositeExplicitAutograd",
    "CompositeImplicitAutograd",
    "CompositeExplicitAutogradNonFunctional",
}


def _hot_swap_ext():
    """hot_swap_ext when it is importable (in the engine), else None."""
    import sys

    mod = sys.modules.get("hot_swap_ext")
    if mod is not None:
        return mod
    try:
        import hot_swap_ext
    except ImportError:
        return None
    return hot_swap_ext


def _key_line(dump: str, key: str) -> str | None:
    """The line of torch._C._dispatch_dump(op) for dispatch key `key`."""
    for line in dump.splitlines():
        if line.startswith((f"{key}:", f"{key}[alias]:")):
            return line
    return None


class Override:
    """Kernels of ops of `namespace` replaced at dispatch key `key` until undo()."""

    def __init__(self, namespace: str = "strix", key: str = "CUDA",
                 optional: str | None = None):
        import torch

        self._torch = torch
        self.namespace = namespace
        self.key = key
        self.optional = optional
        self.ops: list[str] = []
        self._lib = None
        self._before: dict[str, str | None] = {}

    def _qualname(self, op: str) -> str:
        return f"{self.namespace}::{op}"

    def _library(self):
        if self._lib is None:
            self._lib = self._torch.library.Library(self.namespace, "IMPL")
            ext = _hot_swap_ext()
            live = getattr(ext, "_OVERRIDES", None)
            if live is not None and self not in live:
                live.append(self)
        return self._lib

    def _dump(self, op: str) -> str | None:
        dump = getattr(getattr(self._torch, "_C", None), "_dispatch_dump", None)
        return None if dump is None else _key_line(dump(self._qualname(op)), self.key)

    def _count(self, op: str, fn: Callable, optional: str | None, count: bool) -> Callable:
        if not count or getattr(fn, "strix_counter", None) is not None:
            return fn
        ext = _hot_swap_ext()
        if ext is None:
            return fn
        return ext.counted(fn, name=self._qualname(op), optional=optional or self.optional)

    def _register(self, op: str, kernel: Callable, **kw) -> None:
        if op not in self._before:
            self._before[op] = self._dump(op)
        self._library().impl(op, kernel, self.key, **kw)
        self.ops.append(op)

    def has_kernel(self, op: str) -> bool:
        """Whether op has a kernel registered for this key itself (not only a
        composite or a fallback)."""
        return bool(self._torch._C._dispatch_has_kernel_for_dispatch_key(self._qualname(op),
                                                                         self.key))

    def replace(self, op: str, fn: Callable, optional: str | None = None,
                count: bool = True) -> None:
        """fn(*args, **kwargs) becomes op's kernel for this key."""
        self._register(op, self._count(op, fn, optional, count))

    def wrap(self, op: str, fn: Callable, optional: str | None = None,
             count: bool = True) -> None:
        """fn(orig, *args, **kwargs) becomes op's kernel for this key; orig runs
        the kernel it replaces."""
        key = "Undefined" if self.key in _ALIAS_KEYS else self.key
        kernel = self._torch.library.get_kernel(self._qualname(op), key)
        fn = self._count(op, fn, optional, count)

        def wrapped(keyset, *args, **kwargs):
            return fn(functools.partial(kernel.call_boxed, keyset), *args, **kwargs)

        wrapped.__name__ = wrapped.__qualname__ = f"wrapped_{op}"
        self._register(op, wrapped, with_keyset=True)

    def undo(self) -> None:
        """Drops every kernel this Override registered, then checks that each
        op's entry for this key is the one from before."""
        before, self._before = self._before, {}
        if self._lib is not None:
            self._lib._destroy()
            self._lib = None
        self.ops.clear()
        ext = _hot_swap_ext()
        live = getattr(ext, "_OVERRIDES", None)
        if live is not None and self in live:
            live.remove(self)
        changed = [op for op, line in before.items() if self._dump(op) != line]
        if changed:
            raise RuntimeError(
                f"Override.undo: {', '.join(self._qualname(op) for op in changed)} at "
                f"{self.key} is not back to its kernel from before this Override (another "
                "override of the same op and key is still registered: undo the inner one "
                "first)")
