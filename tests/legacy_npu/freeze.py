# SPDX-License-Identifier: GPL-3.0-only
"""Writes the frozen NPU copies, SHA256SUMS.json and fake_spec.json next to
this file.

    python tests/legacy_npu/freeze.py copies
        Byte copies of the NPU orchestration files named in FROZEN from
        python/strix_vllm/, and SHA256SUMS.json. Refuses to overwrite a copy
        whose bytes differ: a frozen copy is the oracle and never changes.

    docker run --rm --entrypoint "" -v $PWD:/work -w /work \\
        ghcr.io/asf0/strix-vllm:0.2.0 python tests/legacy_npu/freeze.py spec
        fake_spec.json: the chain program geometry per (shape, rows) from the
        image's libstrix_npu.so (strix_npu_geometry needs no device), which
        the fake runtime (fakelib.py) serves.
"""

import ctypes
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "python" / "strix_vllm"
# qwen3_5_npu.py is frozen with the one-runtime layout of the 27B (D7: bitwise
# outputs, KLD 0, TTFT equal or better). gemma4_npu.py was deleted (user
# decision 1), so it is never frozen.
FROZEN = ("npu.py", "qwen4_exp_npu.py", "raon1_npu.py", "qwen3_5_npu.py")
LIB = "/opt/strix/lib/libstrix_npu.so"
# Program rows in the spec: every multiple of 16 up to 512 (tests), and the
# row counts the hooks run (Flash-Next / 27B sizes, Raon's, the wake rows).
SPEC_ROWS = sorted(set(range(16, 513, 16)) | {
    832, 896, 1024, 1184, 1664, 2048, 2496, 3072, 3968, 4096, 4672, 5120, 6144, 7168, 8192})
FIELDS = ("struct_size", "kind", "rows", "row_granularity", "k", "panel_n", "panels", "pitch",
          "c_type", "shift", "a_scaled", "lean", "a_bytes", "b_bytes", "c_bytes", "c_span",
          "c_panel_stride")


def copies() -> None:
    for name in FROZEN:
        dst = HERE / name
        if dst.exists() and dst.read_bytes() != (SRC / name).read_bytes():
            sys.exit(f"tests/legacy_npu/{name} exists and differs from python/strix_vllm/{name}: "
                     "frozen copies are never overwritten")
        if not dst.exists():
            shutil.copyfile(SRC / name, dst)
    sums = {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in sorted(FROZEN)}
    (HERE / "SHA256SUMS.json").write_text(json.dumps(sums, indent=1) + "\n")
    print(f"{len(sums)} copies: {', '.join(sums)}")


class ProgramInfo(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint32) for n in FIELDS[:12]] + [(n, ctypes.c_uint64) for n in FIELDS[12:]]


def spec() -> None:
    L = ctypes.CDLL(LIB)
    L.strix_npu_geometry.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_uint32,
                                     ctypes.POINTER(ProgramInfo)]
    L.strix_npu_last_error.restype = ctypes.c_char_p
    geometry = {}
    for shape, name in ((0, "gdn_in"), (1, "qsa_in")):
        rows_info = {}
        for rows in SPEC_ROWS:
            info = ProgramInfo()
            info.struct_size = ctypes.sizeof(info)
            if L.strix_npu_geometry(1, shape, rows, 0, ctypes.byref(info)) != 0:
                sys.exit(f"geometry {name} {rows}: {L.strix_npu_last_error().decode()}")
            rows_info[str(rows)] = [getattr(info, f) for f in FIELDS]
        geometry[name] = rows_info
    out = {
        "source": f"strix_npu_geometry of {LIB} (ABI {L.strix_npu_abi_version()}), shift 0",
        "fields": list(FIELDS),
        "geometry": geometry,
    }
    (HERE / "fake_spec.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"fake_spec.json: {len(SPEC_ROWS)} row counts x 2 shapes")


if __name__ == "__main__":
    {"copies": copies, "spec": spec}[sys.argv[1]]()
