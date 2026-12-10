# SPDX-License-Identifier: GPL-3.0-only
"""libstrix_npu.so (csrc/npu, the dev-only C ABI build of the runtime) against
the ctypes declarations of the frozen tests/legacy_npu/npu.py, which drives it
in the legacy oracle and in bench/kernels/npu_port_check.py: every declared
function is exported, and the calls that need no device behave as that copy
expects. (strix_vllm.npu drives the runtime linked into strix._C instead.)

Needs STRIX_NPU_LIB pointing at a built library; no NPU, GPU or torch. Also
runs on its own: `STRIX_NPU_LIB=... python tests/test_npu_runtime_abi.py`.
"""

import ctypes
import os
import re
from pathlib import Path

try:
    import pytest
except ImportError:  # run directly
    pytest = None

NPU_PY = Path(__file__).resolve().parent / "legacy_npu/npu.py"


def declared() -> list[str]:
    """Function names of the `sig` table in the frozen npu.py (read, not imported)."""
    names = re.findall(r'^\s+"(strix_npu_\w+)": \(\[', NPU_PY.read_text(), flags=re.MULTILINE)
    assert len(names) == 24, names  # 21 of ABI 2, 3 of ABI 3
    return names


def load() -> ctypes.CDLL:
    path = os.environ.get("STRIX_NPU_LIB")
    if not path:
        if pytest:
            pytest.skip("STRIX_NPU_LIB is not set")
        raise SystemExit("set STRIX_NPU_LIB")
    return ctypes.CDLL(path)


def bind(L: ctypes.CDLL) -> None:
    # The same types as npu.py's `sig` table for the functions used below.
    vp, sz, i, u64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_uint64
    L.strix_npu_last_error.argtypes, L.strix_npu_last_error.restype = [], ctypes.c_char_p
    L.strix_npu_builder_new.argtypes, L.strix_npu_builder_new.restype = [sz], vp
    L.strix_npu_builder_add_layer.argtypes = [vp, sz, i, vp, sz]
    L.strix_npu_builder_add_layer.restype = i
    L.strix_npu_builder_free.argtypes, L.strix_npu_builder_free.restype = [vp], None
    L.strix_npu_open.argtypes, L.strix_npu_open.restype = [vp, ctypes.c_char_p, sz, u64], vp
    L.strix_npu_pitch.argtypes, L.strix_npu_pitch.restype = [i], sz
    L.strix_npu_chain_rows.argtypes, L.strix_npu_chain_rows.restype = [vp, i, sz], sz
    L.strix_npu_check_error.argtypes, L.strix_npu_check_error.restype = [vp], i
    L.strix_npu_close.argtypes, L.strix_npu_close.restype = [vp], i


def test_every_declared_function_is_exported():
    L = load()
    for name in declared():
        assert hasattr(L, name), name


def test_python_binds_the_v2_functions_it_needs():
    """npu.py binds the version 2 calls; the pitch comes from the program info
    (strix_npu_geometry), not from strix_npu_pitch."""
    names = set(declared())
    assert {"strix_npu_abi_version", "strix_npu_builder_set_shift", "strix_npu_geometry",
            "strix_npu_program_info", "strix_npu_layer_scales", "strix_npu_clear_error"} <= names
    assert "strix_npu_pitch" not in names


def test_calls_without_a_device():
    L = load()
    bind(L)
    assert L.strix_npu_pitch(0) == 16800 and L.strix_npu_pitch(1) == 14400
    assert L.strix_npu_pitch(2) == 0

    assert L.strix_npu_builder_new(0) is None
    assert L.strix_npu_last_error() == b"rows_max 0 is not in 1..65536"

    b = L.strix_npu_builder_new(8192)
    assert b
    weight = (ctypes.c_uint16 * (2 * 2560))(*([0x3F80, 0xBF80] * 2560))  # +1, -1
    assert L.strix_npu_builder_add_layer(b, 3, 5, weight, 2) == -1
    assert b"shape id 5" in L.strix_npu_last_error()
    assert L.strix_npu_builder_add_layer(b, 3, 1, weight, 2) == 0
    assert L.strix_npu_builder_add_layer(b, 3, 1, weight, 2) == -1
    assert b"already in the builder" in L.strix_npu_last_error()
    assert L.strix_npu_builder_add_layer(b, 4, 1, weight, 14401) == -1
    L.strix_npu_builder_free(b)

    assert L.strix_npu_chain_rows(None, 0, 100) == 0
    assert L.strix_npu_check_error(None) == -1
    assert L.strix_npu_last_error() == b"null runtime"
    assert L.strix_npu_close(None) == 0

    # Without programs, open fails before it loads HIP or opens the NPU, and it
    # consumes the builder. STRIX_NPU_PROVIDER=dir keeps a library built with the
    # chain ELFs from choosing its built-in programs (and then loading HIP).
    had = os.environ.pop("STRIX_NPU_PROGRAM_DIR", None)
    had_provider = os.environ.get("STRIX_NPU_PROVIDER")
    os.environ["STRIX_NPU_PROVIDER"] = "dir"
    try:
        b = L.strix_npu_builder_new(256)
        assert L.strix_npu_builder_add_layer(b, 0, 0, weight, 2) == 0
        assert L.strix_npu_open(b, b"0000:c6:00.0", 1, 1000) is None
        assert b"STRIX_NPU_PROGRAM_DIR" in L.strix_npu_last_error()
    finally:
        if had is not None:
            os.environ["STRIX_NPU_PROGRAM_DIR"] = had
        if had_provider is None:
            os.environ.pop("STRIX_NPU_PROVIDER", None)
        else:
            os.environ["STRIX_NPU_PROVIDER"] = had_provider


# ---- ABI version 2 (csrc/npu/c_api.cpp header comment) ----------------------

class ProgramInfo(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in (
        "struct_size", "kind", "rows", "row_granularity", "k", "panel_n", "panels", "pitch",
        "c_type", "shift", "a_scaled", "lean")] + [(name, ctypes.c_uint64) for name in (
        "a_bytes", "b_bytes", "c_bytes", "c_span", "c_panel_stride")]


V2 = ("strix_npu_abi_version", "strix_npu_builder_set_shift", "strix_npu_geometry",
      "strix_npu_program_info", "strix_npu_layer_scales", "strix_npu_clear_error",
      "strix_npu_ref_pack_a", "strix_npu_ref_epilogue")


def bind_v2(L: ctypes.CDLL) -> None:
    vp, sz, i, u32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_uint32
    pinfo = ctypes.POINTER(ProgramInfo)
    L.strix_npu_abi_version.argtypes, L.strix_npu_abi_version.restype = [], u32
    L.strix_npu_builder_set_shift.argtypes, L.strix_npu_builder_set_shift.restype = [vp, i, i], i
    L.strix_npu_geometry.argtypes, L.strix_npu_geometry.restype = [i, i, sz, u32, pinfo], i
    L.strix_npu_program_info.argtypes, L.strix_npu_program_info.restype = [vp, i, sz, pinfo], i
    L.strix_npu_layer_scales.argtypes = [vp, sz, i, ctypes.POINTER(ctypes.c_float), sz]
    L.strix_npu_layer_scales.restype = i
    L.strix_npu_clear_error.argtypes, L.strix_npu_clear_error.restype = [vp], i
    L.strix_npu_ref_pack_a.argtypes, L.strix_npu_ref_pack_a.restype = [i, sz, vp, vp, sz], i
    L.strix_npu_ref_epilogue.argtypes = [vp, sz, sz, sz, u32, vp, vp, vp]
    L.strix_npu_ref_epilogue.restype = i


def chain_steps(rows: int) -> int:
    last = rows // 16 - 1
    return 40 * (last // 12) + 2 * ((last % 12) * 40 // 24) + 40


def chain_a_offset(rows: int, r: int, k: int) -> int:
    """The A formula of c_api.cpp, transcribed."""
    steps = chain_steps(rows)
    e, band, i = r // 16, (r // 8) % 2, r % 8
    j, gen = e % 12, e // 12
    o, c = 2 * ((j * 40) // 24), k // 64
    n = gen * 40 + o + (c - o + 40) % 40
    p = j * 512 + ((k % 64) // 8) * 64 + i * 8 + k % 8
    g = p // 16
    return ((2 * band + g % 2) * steps + n) * 3072 + (g // 2) * 16 + p % 16


def test_v2_without_a_device():
    L = load()
    bind(L)
    bind_v2(L)
    for name in V2:
        assert hasattr(L, name), name
    assert L.strix_npu_abi_version() == 3
    assert ctypes.sizeof(ProgramInfo) == 88

    info = ProgramInfo()
    assert L.strix_npu_geometry(1, 0, 8192, 7, ctypes.byref(info)) == -1  # struct_size unset
    info.struct_size = ctypes.sizeof(info)
    assert L.strix_npu_geometry(1, 0, 8192, 7, ctypes.byref(info)) == 0
    assert (info.kind, info.rows, info.row_granularity, info.k) == (1, 8192, 16, 2560)
    assert (info.panel_n, info.panels, info.pitch, info.c_type, info.shift) == (1200, 14, 16800, 1, 7)
    assert info.a_scaled == 0 and info.lean == 1
    assert info.a_bytes == chain_steps(8192) * 12288 == 1742 * 12288
    assert info.b_bytes == 3072000 and info.c_bytes == 8192 * 16800 * 2
    assert info.c_span == (8191 * 16800 + 1200) * 2 and info.c_panel_stride == 2400
    assert L.strix_npu_geometry(1, 1, 208, 0, ctypes.byref(info)) == 0
    assert info.pitch == 14400 and info.panels == 12 and info.a_bytes == chain_steps(208) * 12288
    assert L.strix_npu_geometry(0, 0, 512, 0, ctypes.byref(info)) == -1  # only kind 1 exists
    assert L.strix_npu_geometry(1, 0, 500, 0, ctypes.byref(info)) == -1
    assert b"multiple of 16" in L.strix_npu_last_error()
    assert L.strix_npu_geometry(1, 0, 24, 0, ctypes.byref(info)) == -1

    # The reference A packer agrees with the documented formula on every element.
    rows = 48
    codes = bytes((r * 31 + k * 7 + 1) % 255 for r in range(rows) for k in range(2560))
    size = chain_steps(rows) * 12288
    out = (ctypes.c_uint8 * size)()
    assert L.strix_npu_ref_pack_a(1, rows, codes, out, size) == 0
    assert all(out[chain_a_offset(rows, r, k)] == codes[r * 2560 + k]
               for r in range(rows) for k in range(2560))
    assert L.strix_npu_ref_pack_a(0, rows, codes, out, size) == -1
    assert L.strix_npu_ref_pack_a(1, rows, codes, out, size - 1) == -1

    c16 = (ctypes.c_int16 * 2)(3, -5)
    a_scale = (ctypes.c_float * 1)(2.0)
    b_scale = (ctypes.c_float * 2)(1.0, 0.5)
    y = (ctypes.c_uint16 * 2)()
    assert L.strix_npu_ref_epilogue(c16, 1, 2, 2, 1, a_scale, b_scale, y) == 0
    assert list(y) == [0x4140, 0xC120]  # 12.0, -10.0 in bf16

    b = L.strix_npu_builder_new(256)
    assert L.strix_npu_builder_set_shift(b, 0, 9) == 0
    assert L.strix_npu_builder_set_shift(b, 0, 32) == -1
    assert b"is not in -1..31" in L.strix_npu_last_error()
    L.strix_npu_builder_free(b)
    assert L.strix_npu_program_info(None, 0, 16, ctypes.byref(info)) == -1
    assert L.strix_npu_last_error() == b"null runtime"
    scales = (ctypes.c_float * 4)()
    assert L.strix_npu_layer_scales(None, 0, 0, scales, 4) == -1
    assert L.strix_npu_clear_error(None) == -1


def test_v3_without_a_device():
    """ABI 3: panel trimming, keep-alive and counters refuse a null runtime."""
    L = load()
    bind(L)
    vp, sz, i, u64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_uint64
    L.strix_npu_abi_version.restype = ctypes.c_uint32
    assert L.strix_npu_abi_version() >= 3
    L.strix_npu_layer_panels.argtypes, L.strix_npu_layer_panels.restype = [vp, sz, i], sz
    L.strix_npu_set_keepalive.argtypes, L.strix_npu_set_keepalive.restype = [vp, u64], i
    L.strix_npu_counters.argtypes, L.strix_npu_counters.restype = [vp, ctypes.POINTER(u64), sz], i
    assert L.strix_npu_layer_panels(None, 0, 0) == 0
    assert b"null runtime" in L.strix_npu_last_error()
    assert L.strix_npu_set_keepalive(None, 1000) == -1
    out = (u64 * 3)()
    assert L.strix_npu_counters(None, out, 3) == -1


if __name__ == "__main__":
    test_every_declared_function_is_exported()
    test_python_binds_the_v2_functions_it_needs()
    test_calls_without_a_device()
    test_v2_without_a_device()
    test_v3_without_a_device()
    print("ok")
