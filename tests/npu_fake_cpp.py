# SPDX-License-Identifier: GPL-3.0-only
"""The C++ side of the NPU parity tests: strix_testing's fake backend
(csrc/dispatch/npu_common.cpp, a port of tests/legacy_npu/fakelib.py) driven
from Python, so the live strix_vllm.npu (torch.classes.strix.NpuBuilder /
NpuRuntime) runs on the CPU with the same call log as a frozen copy on
fakelib.FakeLib.

    old_fake, new_fake = legacy_npu.FakeLib(), CppFake()
    with legacy_npu.fake_device(old_fake, legacy_npu.load("npu")): ...
    with cpp_fake_device(new_fake): ...                    # strix_vllm.npu
    assert old_fake.log == new_fake.log

CppFake has FakeLib's `log`, `fail` (setting a key injects the failure into
the C++ fake) and `view(ptr, nbytes)` (the arena bytes at an address), which
fakelib.chain_ops needs for its CPU pack and epilogue kernels.
"""

from __future__ import annotations

import contextlib
import ctypes

import torch

import legacy_npu
import strix


class _Fail(dict):
    def __setitem__(self, key, msg):
        strix._C._testing.npu_fake_fail(key, msg)
        super().__setitem__(key, msg)


class CppFake:
    """strix_testing's NPU fake: log, fail, view and spec as fakelib.FakeLib."""

    def __init__(self, spec: dict | None = None, device: str = "cpu", fill: str = "codes"):
        self.spec = legacy_npu.fakelib.load_spec() if spec is None else spec
        self.device = device
        self.fill = fill
        self.log: list[tuple] = []
        self.fail = _Fail()

    def view(self, ptr: int, nbytes: int) -> torch.Tensor:
        return torch.frombuffer((ctypes.c_uint8 * nbytes).from_address(ptr), dtype=torch.uint8)

    def install(self) -> None:
        spec = {k: list(v.values()) for k, v in self.spec.items()}
        strix._C._testing.npu_fake_install(spec, self.device, self.fill, self.log.append)

    @staticmethod
    def uninstall() -> None:
        strix._C._testing.npu_fake_uninstall()


@contextlib.contextmanager
def installed(fake: CppFake):
    """Only the C++ fake backend (real streams and ops: the GPU tests)."""
    fake.install()
    try:
        yield fake
    finally:
        fake.uninstall()


@contextlib.contextmanager
def cpp_fake_device(fake: CppFake):
    """legacy_npu.fake_device for the live module: the C++ fake backend,
    "cuda" tensors on the CPU, no-op synchronize / current_stream, and
    fakelib's CPU pack and epilogue kernels at the dispatcher."""
    cuda_saved = (torch.cuda.synchronize, torch.cuda.current_stream)
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.current_stream = lambda *a, **k: legacy_npu._NullStream()
    try:
        with installed(fake), legacy_npu.fakelib.chain_ops(fake), legacy_npu._CpuAsCuda():
            yield fake
    finally:
        torch.cuda.synchronize, torch.cuda.current_stream = cuda_saved
