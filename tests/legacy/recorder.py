# SPDX-License-Identifier: GPL-3.0-only
"""A stand-in for torch.ops.strix that records instead of running.

Inside `legacy.recording()`, the frozen copies call this instead of
torch.ops.strix, torch.nn.functional.linear, vllm._custom_ops.wvSplitK_int4_g
and vllm's rocm_unquantized_gemm_impl. Each call is logged with its arguments
bound to the op's schema names (defaults filled in) and returns an empty
tensor of the op's output shape and dtype (the frozen fake where there is
one), or None for ops that return nothing. With meta tensors, a legacy routing
function then answers "which kernel, with which config" without a GPU:

    with legacy.recording() as rec:
        legacy.linear._w4_apply_impl(x, w_q, w_s, None, 40, 32)
    rec.ops                 # ["w4a16_skinny_gemm"]
    rec.calls[0].args["cfg"]
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch

# Output of the returning ops that have no frozen fake (strix_init.py lists
# fakes only for ops that torch.compile can see). Each takes the bound
# arguments; all GEMMs return [M, N] in the activation's dtype, as their
# CUDA kernels allocate (torch::empty({m, n}, x.options())).
_OUT = {
    "w8a16_skinny_gemm": lambda a: a["in_b"].new_empty((a["in_b"].size(0), a["in_a"].size(0))),
    "w8a8_wmma_gemm": lambda a: a["in_act"].new_empty((a["in_act"].size(0), a["in_w8"].size(0))),
    "w8a8_wmma_gemm_cfg": lambda a: a["in_act"].new_empty(
        (a["in_act"].size(0), a["in_w8"].size(0))
    ),
    "w4a8_wmma_gemm": lambda a: a["in_act"].new_empty((a["in_act"].size(0), a["in_w4"].size(0))),
    "w4a16_skinny_gemm": lambda a: a["x"].new_empty((a["x"].size(0), a["w"].size(0))),
    "w4a16_stream_gemm": lambda a: a["x"].new_empty((a["x"].size(0), a["w"].size(0))),
    "w4a16_wmma_gemm": lambda a: a["x"].new_empty((a["x"].size(0), a["w"].size(0))),
    "raon_moe_ktile": lambda a: 1,
}

# Calls outside torch.ops.strix: name -> (argument names, output)
_EXTERN = {
    # torch.nn.functional.linear(input, weight, bias=None)
    "F_linear": (
        ("input", "weight", "bias"),
        lambda a: a["input"].new_empty((*a["input"].shape[:-1], a["weight"].size(0))),
    ),
    # vllm._custom_ops.wvSplitK_int4_g(weight, activation, scale, cu_count,
    # group_size, zero_points=None, bias=None)
    "wvSplitK_int4_g": (
        ("weight", "activation", "scale", "cu_count", "group_size", "zero_points", "bias"),
        lambda a: a["activation"].new_empty((a["activation"].size(0), a["weight"].size(0))),
    ),
    # vllm.model_executor.layers.utils.rocm_unquantized_gemm_impl(x, weight, bias=None)
    "rocm_unquantized_gemm_impl": (
        ("x", "weight", "bias"),
        lambda a: a["x"].new_empty((*a["x"].shape[:-1], a["weight"].size(0))),
    ),
}


@dataclasses.dataclass
class Call:
    op: str
    args: dict[str, Any]

    def summary(self) -> tuple:
        """(op, ((name, value), ...)) with tensors as (shape, stride, dtype,
        storage offset): comparable across runs and devices."""
        return (self.op, tuple((k, describe(v)) for k, v in self.args.items()))


def describe(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        return (
            "Tensor",
            tuple(v.shape),
            tuple(v.stride()),
            str(v.dtype).removeprefix("torch."),
            v.storage_offset(),
        )
    if isinstance(v, (list, tuple)):
        return type(v)(describe(x) for x in v)
    return v


class _Op:
    def __init__(self, rec: Recorder, name: str, params, out):
        self._rec, self._name, self._params, self._out = rec, name, params, out
        self.__name__ = name

    def bind(self, args, kwargs) -> dict[str, Any]:
        params = self._params
        if len(args) > len(params):
            raise TypeError(f"{self._name}: {len(args)} positional args, schema has {len(params)}")
        bound = dict(zip((p[0] for p in params), args))
        for k, v in kwargs.items():
            if k not in (p[0] for p in params):
                raise TypeError(f"{self._name}: unexpected argument {k!r}")
            if k in bound:
                raise TypeError(f"{self._name}: {k!r} given twice")
            bound[k] = v
        out = {}
        for name, has_default, default in params:
            if name in bound:
                out[name] = bound[name]
            elif has_default:
                out[name] = default
            else:
                raise TypeError(f"{self._name}: missing argument {name!r}")
        return out

    def __call__(self, *args, **kwargs):
        bound = self.bind(args, kwargs)
        self._rec.calls.append(Call(self._name, bound))
        return self._out(bound) if self._out is not None else None

    # torch.ops.strix.<op>.default(...) works as well
    @property
    def default(self):
        return self


class Recorder:
    """Attribute access mirrors torch.ops.strix over the 68 frozen ops
    (hasattr is True exactly for those), plus F_linear, wvSplitK_int4_g and
    rocm_unquantized_gemm_impl."""

    def __init__(self, schemas: dict[str, str] | None = None):
        import legacy

        self.calls: list[Call] = []
        self._schemas = schemas if schemas is not None else legacy.op_schemas()
        self._ops: dict[str, _Op] = {}

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        ops = self.__dict__.get("_ops")
        if ops is None:
            raise AttributeError(name)
        if name in ops:
            return ops[name]
        if name in _EXTERN:
            names, out = _EXTERN[name]
            op = _Op(self, name, [(n, i >= 2, None) for i, n in enumerate(names)], out)
        elif name in self._schemas:
            op = self._make(name)
        else:
            raise AttributeError(f"recorder: no strix op {name!r}")
        ops[name] = op
        return op

    def _make(self, name: str) -> _Op:
        schema = torch._C.parse_schema(self._schemas[name])
        params = [(a.name, a.has_default_value(), a.default_value) for a in schema.arguments]
        out = _output(name) if schema.returns else None
        return _Op(self, name, params, out)

    @property
    def ops(self) -> list[str]:
        return [c.op for c in self.calls]

    def clear(self) -> None:
        self.calls.clear()

    def summary(self) -> list[tuple]:
        return [c.summary() for c in self.calls]


def _output(name: str):
    """The output rule of a returning op, looked up at call time (attribute
    access must not fail: hasattr() probes ops while strix_init loads)."""
    if name in _OUT:
        return _OUT[name]

    def out(bound):
        import legacy

        fake = legacy.fakes().get(name)
        if fake is None:
            raise NotImplementedError(
                f"recorder: {name} returns a value but has no frozen fake and no "
                "entry in recorder._OUT"
            )
        return fake(*bound.values())

    return out
