# SPDX-License-Identifier: GPL-3.0-only
"""Host-only tests of the NPU2 configuration library (csrc/npu/aie).

Builds csrc/npu/aie/tests/aie_tests.cpp with the system C++ compiler and runs
it. Nothing here touches the NPU or the GPU.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

AIE = Path(__file__).resolve().parents[1] / "csrc" / "npu" / "aie"
SOURCES = ["device", "cdo", "txn", "dma", "elf", "router", "design", "listing", "loopback"]


def build_and_run(workdir):
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        return None
    exe = Path(workdir) / "aie_tests"
    cmd = [cxx, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-o", str(exe)]
    cmd += [str(AIE / "tests" / "aie_tests.cpp")] + [str(AIE / f"{s}.cpp") for s in SOURCES]
    subprocess.run(cmd, check=True)
    return subprocess.run([str(exe)], capture_output=True, text=True)


def test_npu_aie_host(tmp_path):
    import pytest

    result = build_and_run(tmp_path)
    if result is None:
        pytest.skip("no C++ compiler")
    sys.stdout.write(result.stdout)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
    assert ", 0 failed" in result.stdout


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        r = build_and_run(d)
    if r is None:
        sys.exit("no C++ compiler")
    sys.stdout.write(r.stdout)
    sys.exit(r.returncode)
