# SPDX-License-Identifier: GPL-3.0-only
"""The NPU runtime classes (torch.classes.strix.NpuBuilder / NpuRuntime behind
strix_vllm.npu) against the frozen ctypes version (tests/legacy_npu/npu.py):
the same scenario through the copy on fakelib.FakeLib and through the live
module on strix_testing's C++ fake gives the same library call log, the same
pack / epilogue calls, the same tensors and the same exceptions and messages.
Plus the tensor-free helpers over grids. CPU only: no NPU, no GPU."""

from __future__ import annotations

import gc
import logging
import math

import pytest
import torch

import legacy_npu
import strix
from npu_fake_cpp import CppFake, cpp_fake_device
from strix_vllm import npu as live

K = 2560
ENV = ("STRIX_NPU_SHIFT", "STRIX_NPU_DIAG", "STRIX_NPU_WATCHDOG_MS", "STRIX_NPU_SIZES", "STRIX_NPU_TEST_SIZES")


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for var in ENV:
        monkeypatch.delenv(var, raising=False)


def old_npu():
    return legacy_npu.load("npu")


PLAIN = (int, float, str, bool, tuple, list, dict, type(None))


def catch(fn, *a, **k):
    """("ok", result) (a runtime object as its class name) or (error type, text)."""
    try:
        r = fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        return (type(e).__name__, str(e))
    return ("ok", r if isinstance(r, PLAIN) else type(r).__name__)


def fields(info) -> tuple:
    """A ProgramInfo (ctypes struct or NamedTuple) as a tuple."""
    return tuple(getattr(info, f) for f in live.ProgramInfo._fields)


class Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.got: list[tuple[int, str]] = []

    def emit(self, r):
        self.got.append((r.levelno, r.getMessage()))


def both(scenario):
    """Runs scenario(npu, fake) on the copy + FakeLib and on the live module +
    the C++ fake; asserts equal logs, results and log records."""
    lg = logging.getLogger("vllm.strix_vllm.npu")
    out = []
    for npu, fake, ctx in ((old_npu(), legacy_npu.FakeLib(), None), (live, CppFake(), cpp_fake_device)):
        rec = Records()
        lg.addHandler(rec)
        try:
            with (legacy_npu.fake_device(fake, npu) if ctx is None else ctx(fake)):
                got = scenario(npu, fake)
        finally:
            lg.removeHandler(rec)
        out.append((fake.log, got, rec.got))
    (lo, old, ro), (ln, new, rn) = out
    # ~NpuBuilder() now calls builder_free() instead of leaking when a builder is
    # discarded early (e.g. build error or env path).
    assert [e for e in ln if e != ("builder_free",)] == [e for e in lo if e != ("builder_free",)]
    assert ro == rn
    assert old.keys() == new.keys()
    for k in old:
        if isinstance(old[k], torch.Tensor):
            assert old[k].dtype == new[k].dtype and old[k].shape == new[k].shape, k
            assert torch.equal(old[k], new[k]), k
        else:
            assert old[k] == new[k], k
    return lo, old


def _weights(seed=0, sizes=((1, 40), (3, 1300))):
    g = torch.Generator().manual_seed(seed)
    return {i: (torch.randn(n, K, generator=g) * 0.02).to(torch.bfloat16) for i, n in sizes}


def state(rt, npu) -> dict:
    """What the runtime object exposes besides its calls (addresses differ)."""
    return {
        "rows_max": rt.rows_max, "banks": rt.banks, "pinned": rt.pinned_bytes,
        "live": dict(rt.live), "panels": dict(rt.panels), "shift": dict(rt.shift),
        "a_len": [n for _, n in rt.a], "c_len": [{s: n for s, (_, n) in cs.items()} for cs in rt.c],
        **{f"b_scale_{k}": v.clone() for k, v in rt.b_scale.items()},
        **{f"a_scale_{b}": v.clone() for b, v in enumerate(rt.a_scale)},
    }


# ---- scenarios -----------------------------------------------------------------


def s_two_banks(npu, fake):
    ws = _weights()
    out = {}
    rt = npu.NpuRuntime.open(64, [(i, npu.GDN_IN, w) for i, w in ws.items()], "0000:c5:00.0",
                             banks=2, keepalive_ms=500)
    out.update(state(rt, npu))
    g = torch.Generator().manual_seed(1)
    for bank, (layer, m) in enumerate(((1, 20), (3, 48))):
        x = (torch.randn(m, K, generator=g)).to(torch.bfloat16)
        n = ws[layer].shape[0]
        y = torch.zeros(m, n, dtype=torch.bfloat16)
        seq = rt.kick(layer, npu.GDN_IN, x, bank)
        rt.result_into(seq, [(y[:, :8], 0, 8), (y[:, 8:], 8, n - 8)], bank)
        rt.result_into(seq, [(y[:, 8:], 8, n - 8)], bank, accumulate=True, wait=False)
        out[f"c16_{bank}"] = rt.c16(seq, bank).clone()
        out[f"a_scale_{bank}"] = rt.a_scale[bank][:m].clone()
        out[f"busy_{bank}"] = rt.busy_ms(seq, bank)
        rt.retire(seq, bank)
        out[f"y_{bank}"] = y
    # row variants: kicks of other sizes, a padded kick, the variant cap
    x = torch.randn(64, K, generator=g).to(torch.bfloat16)
    for i, (m, rows) in enumerate(((5, None), (17, None), (33, None), (49, None), (60, None), (8, 40))):
        seq = rt.kick(3, npu.GDN_IN, x[:m], 0, rows=rows)
        y = torch.zeros(m, 1300, dtype=torch.bfloat16)
        rt.wait(seq, 0)
        rt.result_into(seq, [(y, 0, 1300)], 0, wait=False)
        rt.retire(seq, 0)
        out[f"var_{i}"] = y
    out["info"] = [fields(rt.info(npu.GDN_IN, r)) for r in (1, 16, 20, 64, 5, 17)]
    out["pitch"] = rt.pitch(npu.GDN_IN)
    out["stats"] = rt.take_stats()
    out["stats2"] = rt.take_stats()
    out["counters"] = rt.counters()
    out["keepalive"] = rt.set_keepalive(0)
    rt.check()
    rt.close()
    rt.close()  # a second close is a no-op
    return out


def s_qsa_indexer(npu, fake):
    """A QSA layer whose last 640 columns go to a second destination (the
    indexer), next to a GDN layer, on three banks."""
    g = torch.Generator().manual_seed(5)
    wq = (torch.randn(700, K, generator=g) * 0.03).to(torch.bfloat16)
    wg = (torch.randn(100, K, generator=g) * 0.01).to(torch.bfloat16)
    rt = npu.NpuRuntime.open(48, iter([(2, npu.QSA_IN, wq), (0, npu.GDN_IN, wg)]), "p", banks=3)
    out = state(rt, npu)
    x = torch.randn(40, K, generator=g).to(torch.bfloat16) * 3
    for bank in range(3):
        seq = rt.kick(2, npu.QSA_IN, x, bank, rows=48)
        a = torch.zeros(40, 60, dtype=torch.bfloat16)
        b = torch.zeros(40, 640, dtype=torch.bfloat16)
        rt.result_into(seq, [(a, 0, 60), (b, 60, 640)], bank)
        out[f"a{bank}"], out[f"b{bank}"] = a, b
        out[f"c16_{bank}"] = rt.c16(seq, bank).clone()
        rt.retire(seq, bank)
    seq = rt.kick(0, npu.GDN_IN, x[:16], 1)
    y = torch.ones(16, 100, dtype=torch.bfloat16)
    rt.result_into(seq, [(y, 0, 100)], 1, accumulate=True)
    rt.retire(seq, 1)
    out["y"] = y
    out["stats"] = rt.take_stats()
    out["counters"] = rt.counters()
    return out


def s_errors(npu, fake):
    w = _weights()[1]
    out = {}
    out["shape"] = catch(npu.NpuRuntime.open, 64, [(2, npu.GDN_IN, w[:, :-1])], "p")
    out["shape3"] = catch(npu.NpuRuntime.open, 64, [(2, npu.GDN_IN, w[None])], "p")
    out["shape1"] = catch(npu.NpuRuntime.open, 64, [(2, npu.GDN_IN, w[0])], "p")
    fake.fail["open"] = "open /dev/accel/accel0: No such file or directory (errno 2)"
    out["open"] = catch(npu.NpuRuntime.open, 64, [(1, npu.GDN_IN, w)], "p")
    fake.fail["builder"] = "out of memory"
    out["builder"] = catch(npu.NpuRuntime.open, 64, [(1, npu.GDN_IN, w)], "p")
    out["rows_max"] = catch(npu.NpuRuntime.open, 0, [(1, npu.GDN_IN, w)], "p")
    fake.fail["add_layer"] = "quantize failed"
    out["add_layer"] = catch(npu.NpuRuntime.open, 64, [(1, npu.GDN_IN, w)], "p")
    out["dup"] = catch(npu.NpuRuntime.open, 64, [(1, npu.GDN_IN, w), (1, npu.GDN_IN, w)], "p")
    out["banks0"] = catch(npu.NpuRuntime.open, 64, [(1, npu.GDN_IN, w)], "p", banks=0)
    out["keepalive"] = catch(npu.NpuRuntime.open, 64, [(1, npu.GDN_IN, w)], "p", keepalive_ms=4_000_000)

    def gen():
        yield (1, npu.GDN_IN, w)
        raise KeyError("weights gone")

    out["generator"] = catch(npu.NpuRuntime.open, 64, gen(), "p")
    rt = npu.NpuRuntime.open(64, [(1, npu.GDN_IN, w)], "p", banks=1)
    x = torch.zeros(16, K, dtype=torch.bfloat16)
    out["rows"] = catch(rt.kick, 1, npu.GDN_IN, x, 0, rows=8)
    out["rows_big"] = catch(rt.kick, 1, npu.GDN_IN, x, 0, rows=65)
    out["rows_zero"] = catch(rt.kick, 1, npu.GDN_IN, x[:0], 0)
    out["wait"] = catch(rt.wait, 99, 0)
    out["c16"] = catch(rt.c16, 99, 0)
    out["result"] = catch(rt.result_into, 99, [], 0)
    out["retire"] = catch(rt.retire, 99, 0)
    fake.fail["kick"] = "submit thread died"
    out["kick"] = catch(rt.kick, 1, npu.GDN_IN, x, 0)
    fake.fail["chain"] = "chain 1 on bank 0: the NPU reported an error"
    seq = rt.kick(1, npu.GDN_IN, x, 0)
    out["prepare"] = catch(rt.kick, 1, npu.GDN_IN, x, 0)
    out["check"] = catch(rt.check)
    out["broken_kick"] = catch(rt.kick, 1, npu.GDN_IN, x, 0)
    rt.clear_error()
    rt.check()
    out["wrong_seq"] = catch(rt.retire, seq + 1, 0)
    rt.retire(seq, 0)
    out["keepalive_big"] = catch(rt.set_keepalive, 3_600_001)
    return out


def s_env(npu, fake):
    import os

    w = _weights()
    out = {}
    os.environ["STRIX_NPU_WATCHDOG_MS"] = " 750 "
    os.environ["STRIX_NPU_SHIFT"] = "gdn_in=11"
    rt = npu.NpuRuntime.open(64, [(1, npu.GDN_IN, w[1])], "p")
    out["shift"] = dict(rt.shift)
    os.environ["STRIX_NPU_SHIFT"] = "rms:6.5"
    rt = npu.NpuRuntime.open(64, [(i, npu.GDN_IN, v) for i, v in w.items()], "p")
    out["rms"] = dict(rt.shift)
    os.environ["STRIX_NPU_SHIFT"] = "qsa=auto, gdn = 3"
    out["mixed"] = dict(npu.NpuRuntime.open(32, [(1, npu.GDN_IN, w[1])], "p").shift)
    os.environ["STRIX_NPU_SHIFT"] = "gdn_x=1"
    out["bad_shift"] = catch(npu.NpuRuntime.open, 64, [(1, npu.GDN_IN, w[1])], "p")
    os.environ["STRIX_NPU_SHIFT"] = "rms:abc"
    out["bad_rms"] = catch(npu.NpuRuntime.open, 64, [(1, npu.GDN_IN, w[1])], "p")
    del os.environ["STRIX_NPU_SHIFT"]
    for wd in ("abc", "", "3001", "-1"):
        os.environ["STRIX_NPU_WATCHDOG_MS"] = wd
        out[f"watchdog_{wd}"] = catch(npu.NpuRuntime.open, 64, [(1, npu.GDN_IN, w[1])], "p")
    del os.environ["STRIX_NPU_WATCHDOG_MS"]
    return out


def s_diag(npu, fake):
    import os

    os.environ["STRIX_NPU_DIAG"] = "2"
    g = torch.Generator().manual_seed(9)
    w = (torch.randn(1300, K, generator=g) * 0.05).to(torch.bfloat16)
    wq = (torch.randn(200, K, generator=g) * 0.05).to(torch.bfloat16)
    rt = npu.NpuRuntime.open(32, [(4, npu.GDN_IN, w), (5, npu.QSA_IN, wq)], "p", banks=2)
    out = state(rt, npu)
    x = (torch.randn(32, K, generator=g) * 40).to(torch.bfloat16)
    x[3] = 0
    for i, (layer, shape, n) in enumerate(((4, npu.GDN_IN, 1300), (5, npu.QSA_IN, 200), (4, npu.GDN_IN, 1300))):
        seq = rt.kick(layer, shape, x[: 20 + i], i % 2)
        y = torch.zeros(20 + i, n, dtype=torch.bfloat16)
        rt.result_into(seq, [(y[:, :100], 0, 100), (y[:, 100:], 100, n - 100)], i % 2)
        rt.retire(seq, i % 2)
        out[f"y{i}"] = y
    for junk in ("x", "-3", ""):
        os.environ["STRIX_NPU_DIAG"] = junk
        npu.NpuRuntime.open(32, [(4, npu.GDN_IN, w[:16])], "p")
    del os.environ["STRIX_NPU_DIAG"]
    return out


@pytest.mark.parametrize("scenario", [s_two_banks, s_qsa_indexer, s_errors, s_env, s_diag])
def test_parity(scenario):
    log, old = both(scenario)
    assert log  # the scenario reached the library


def test_two_banks_sees_what_the_oracle_saw():
    log, got = both(s_two_banks)
    kinds = [e[0] for e in log]
    assert kinds[:6] == ["builder_new", "add_layer", "add_layer", "set_shift", "open", "keepalive"]
    assert ("pack_a", (20, K), 32) in log and kinds[-1] == "close" and kinds.count("close") == 1
    assert got["c16_0"].shape == (20, 16800) and got["counters"]["context_switches"] >= 1


def test_error_texts_are_the_oracles():
    _, got = both(s_errors)
    assert got["shape"] == ("ValueError", "layer 2: weight (40, 2559), expected [n, 2560]")
    assert got["shape1"] == ("ValueError", "layer 2: weight (2560,), expected [n, 2560]")
    assert got["open"] == ("RuntimeError", "strix-npu open: open /dev/accel/accel0: No such file or directory (errno 2)")
    assert got["rows"] == ("ValueError", "kick of 16 rows as 8, the runtime holds 1..64")
    assert got["wait"] == ("RuntimeError", "strix-npu: bank 0 has no pending kick 99")
    assert got["check"][1].startswith("strix-npu chain: chain 1 on bank 0")
    assert got["generator"][0] == "KeyError"


def test_failed_open_frees_or_closes_like_the_oracle():
    log, _ = both(s_errors)
    # weight error, builder fail, add_layer fail, duplicate, generator: builder freed;
    # open fail and banks=0: consumed; keep-alive fail in open: runtime closed
    assert sum(e == ("builder_free",) for e in log) == 6
    assert ("close",) in log


def test_watchdog_parse_is_strict():
    _, got = both(s_env)
    assert got["watchdog_abc"] == ("ValueError", "invalid literal for int() with base 10: 'abc'")
    assert got["watchdog_"] == ("ValueError", "invalid literal for int() with base 10: ''")
    assert got["bad_shift"] == ("ValueError", "STRIX_NPU_SHIFT=gdn_x=1: unknown shape 'gdn_x'")
    assert got["bad_rms"] == ("ValueError", "could not convert string to float: 'abc'")
    assert got["shift"] == {0: 11}


def test_diag_report_through_the_logger():
    lg = logging.getLogger("vllm.strix_vllm.npu")
    rec = Records()
    lg.addHandler(rec)
    try:
        with cpp_fake_device(CppFake()):
            s_diag(live, None)
    finally:
        lg.removeHandler(rec)
    msgs = [m for lvl, m in rec.got if lvl == logging.WARNING]
    assert len(msgs) == 1 and msgs[0].startswith("libstrix: npu diag over 2 chains: gdn_in shift ")
    assert "qsa_in shift" in msgs[0]


def test_holder_destruction_does_not_close():
    fake = CppFake()
    with cpp_fake_device(fake):
        rt = live.NpuRuntime.open(32, [(1, live.GDN_IN, _weights()[1])], "p")
        del rt
        gc.collect()
    assert ("close",) not in fake.log


def test_real_backend_outside_the_fake():
    assert __import__("strix")._C._testing.npu_backend() == "real"
    with cpp_fake_device(CppFake()):
        assert __import__("strix")._C._testing.npu_backend() == "fake"
    assert __import__("strix")._C._testing.npu_backend() == "real"


def test_real_open_without_a_device_fails_with_the_runtime_text(monkeypatch):
    """The real backend: no programs (STRIX_NPU_PROVIDER=dir without a
    directory) fails in open, before HIP or the device, as RuntimeError."""
    monkeypatch.setenv("STRIX_NPU_PROVIDER", "dir")
    monkeypatch.delenv("STRIX_NPU_PROGRAM_DIR", raising=False)
    with pytest.raises(RuntimeError, match=r"^strix-npu open: .*STRIX_NPU_PROGRAM_DIR"):
        live.NpuRuntime.open(64, [(0, live.GDN_IN, _weights()[1][:2])], "0000:c6:00.0")
    with pytest.raises(RuntimeError, match=r"^strix-npu builder: rows_max 0 is not in 1\.\.65536$"):
        live.NpuRuntime.open(0, [], "p")


# ---- tensor-free helpers ------------------------------------------------------


def test_spec_fields_and_geometry_match_the_runtime():
    """The real runtime's geometry (strix._C, no device) is what fake_spec.json
    froze from libstrix_npu.so, and its errors read as the copy's on FakeLib."""
    import json

    d = json.loads(legacy_npu.fakelib.SPEC.read_text())
    assert d["fields"] == list(__import__("strix")._C.NPU_INFO_FIELDS)
    old = old_npu()
    for (shape, rows), want in legacy_npu.fakelib.load_spec().items():
        assert live.geometry(shape, rows)._asdict() == want, (shape, rows)
        assert fields(old.geometry(shape, rows)) == fields(live.geometry(shape, rows))
    assert live.pitch(0) == 16800 and live.pitch(1) == 14400
    for rows in (7, 0, 65552):
        assert catch(old.geometry, 0, rows) == catch(live.geometry, 0, rows)
    assert catch(live.geometry, 0, 16, 32) == ("RuntimeError", "strix-npu geometry: shift 32 is not in 0..31")
    assert catch(live.geometry, 5) == ("RuntimeError",
                                       "strix-npu geometry: shape id 5: expected 0 (GdnIn) or 1 (QsaIn)")


SIZES_CASES = [None, "", "2048", "4096,2048,4096", " 1040 , 8192 ,", "0", "65537", "-1,5", "x", "1,,2", "1_0",
               ",", " "]


@pytest.mark.parametrize("value", SIZES_CASES)
@pytest.mark.parametrize("default", ["2048,3072,4096", "x", ""])
def test_sizes(monkeypatch, value, default):
    if value is not None:
        monkeypatch.setenv("STRIX_NPU_TEST_SIZES", value)
    old = old_npu()
    assert catch(old.sizes, default, "STRIX_NPU_TEST_SIZES") == catch(live.sizes, default, "STRIX_NPU_TEST_SIZES")
    monkeypatch.delenv("STRIX_NPU_SIZES", raising=False)
    assert catch(old.sizes, default) == catch(live.sizes, default)


SHIFTS = ["", "auto", " auto ", "6", "0", "31", "32", "-1", "-2", "qsa_in=4", "gdn=3,qsa=auto", "gdn_in=7, qsa_in = 8",
          "gdn_x=1", "rms:8", "rms:0", "rms:127", "rms:127.5", "rms:nan", "rms:inf", "rms: 3e0", "rms:", "x",
          "gdn=", "=3", "gdn=x", "gdn_in=1,gdn_in=2", "qsa=40", "1_0", " 7 ", "gdn'=1", "gdn\"=1", "gdn\t=1"]


@pytest.mark.parametrize("raw", SHIFTS)
def test_shift_request(monkeypatch, raw):
    old = old_npu()
    a, b = catch(old.shift_request, raw), catch(live.shift_request, raw)
    assert a == b
    monkeypatch.setenv("STRIX_NPU_SHIFT", raw)
    assert catch(old.shift_request) == catch(live.shift_request)


def test_shift_for_and_rms_shift_grids():
    old = old_npu()
    vals = [0, 1, 0.5, 32766.5, 32767, 32767.4, 32768, 65534, 65535, 1 << 20, 127 * 127 * 2560, 2.0**45, 2.0**46,
            float("inf"), float("nan"), -5.0]
    vals += [float(2 ** (15 + s) - (1 << s) // 2 + d) for s in range(31) for d in (-1, 0, 1)]
    for v in vals:
        assert old.shift_for(v) == live.shift_for(v), v
    g = torch.Generator().manual_seed(3)
    for _ in range(300):
        l1, l2, r = (float(t) for t in torch.rand(3, generator=g, dtype=torch.float64) * torch.tensor([3e5, 5e3, 127.0], dtype=torch.float64))
        assert old.rms_shift(l1, l2, r) == live.rms_shift(l1, l2, r)


@pytest.mark.parametrize("rows", [1, 64, 2048, 2049, 4100])
def test_code_norms_exact(rows):
    old = old_npu()
    g = torch.Generator().manual_seed(rows)
    w = (torch.randn(rows, K, generator=g) * 0.02).to(torch.bfloat16)
    w[0] = 0
    if rows > 3:
        w[2, 7] = 30
    a, b = old.code_norms(w), live.code_norms(w)
    assert a == tuple(b) and all(math.isfinite(v) for v in b)
    assert old.code_norms(w.float()) == tuple(live.code_norms(w.float()))


def test_chain_layout_fake_matches_row_major():
    """The fake's "chain" fill (what its "codes" fill does on the GPU, where the
    real HIP pack writes the chain A layout) decodes the A arena with
    csrc/npu/c_api.cpp's formula: fed by the reference packer
    (strix_npu_ref_pack_a in libstrix_npu.so) it gives the C16 of fakelib's
    row-major pack, bit for bit, at program sizes of one and several row
    groups and slots."""
    import ctypes
    import sys
    from pathlib import Path

    lib_path = next((p for p in (Path("/opt/strix/lib/libstrix_npu.so"),
                                 Path(__file__).resolve().parents[1] / "build/npu/libstrix_npu.so") if p.exists()),
                    None)
    if lib_path is None:
        pytest.skip("libstrix_npu.so not found")
    lib = ctypes.CDLL(str(lib_path))
    lib.strix_npu_ref_pack_a.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_size_t]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench/model/hot_candidates"))
    from _override import Override

    def run(fill):
        fake = CppFake(fill=fill)
        g = torch.Generator().manual_seed(2)
        w = (torch.randn(300, K, generator=g) * 0.02).to(torch.bfloat16)
        out = []
        with cpp_fake_device(fake):
            ov = None
            if fill == "chain":
                def pack(x, arena_ptr, arena_len, padded_rows, a_scale=None):
                    f = x.float()
                    n = f.shape[0]
                    scale = f.abs().amax(dim=1) / 127.0
                    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
                    codes = torch.zeros(padded_rows, K, dtype=torch.int8)
                    codes[:n] = torch.where(scale[:, None] > 0, (f / safe[:, None]).round().clamp(-127, 127),
                                            0.0).to(torch.int8)
                    assert lib.strix_npu_ref_pack_a(1, padded_rows, codes.data_ptr(), arena_ptr, arena_len) == 0
                    if a_scale is None:
                        a_scale = torch.empty(n, dtype=torch.float32)
                    a_scale[:n] = scale
                    return a_scale
                ov = Override("strix", "CPU")
                ov.replace("npu_chain_pack_ptr", pack)
            try:
                rt = live.NpuRuntime.open(240, [(0, live.GDN_IN, w)], "p", banks=1)
                for m in (16, 40, 200, 240):  # 1 to 15 row groups (past the 12 slots of a step)
                    x = (torch.randn(m, K, generator=g) * 2).to(torch.bfloat16)
                    seq = rt.kick(0, live.GDN_IN, x, 0)
                    rt.wait(seq, 0)
                    out.append(rt.c16(seq, 0).clone())
                    rt.retire(seq, 0)
                rt.close()
            finally:
                if ov is not None:
                    ov.undo()
        return out

    rows, chain = run("codes"), run("chain")
    for a, b in zip(rows, chain):
        assert torch.equal(a, b)
    assert all((a != 0).any() for a in rows)


def test_backend_device_without_index_resolves_to_the_current_one():
    """The real backend's device is plain "cuda" (index -1). NpuGroup / NpuRaon
    synchronize and record events on it, and the CUDA guard refuses -1
    ("device id must be non-negative!-1", the Flash-Next runtime failed to
    open in its warm), so it resolves to the current device first."""
    resolve = strix._C._testing.npu_resolve_device
    assert resolve("cuda", 0) == "cuda:0"
    assert resolve("cuda", 3) == "cuda:3"
    assert resolve("cuda:1", 0) == "cuda:1"
    assert resolve("cpu", 0) == "cpu"


def test_npu_classes_reach_the_cuda_guard_only_through_the_resolving_helpers():
    """No raw device.index() into synchronizeDevice / getStream in the classes."""
    import pathlib
    import re

    src = pathlib.Path(__file__).resolve().parent.parent / "csrc" / "dispatch"
    for f in sorted(src.glob("npu_*.cpp")):
        if f.name == "npu_common.cpp":
            continue
        text = f.read_text()
        assert not re.search(r"synchronizeDevice\s*\(|->getStream\s*\(", text), f.name


def test_multik_per_layer_shift_kick_guard_and_diag_active(monkeypatch):
    """Multi-K layers get tighter per-layer auto shifts, reject mismatched input
    widths in kick(), toggle diag_active() off once diag chains complete, and
    report per-K diag buckets without small-K RMS polluting the primary K."""
    monkeypatch.setenv("STRIX_NPU_DIAG", "2")
    lg = logging.getLogger("vllm.strix_vllm.npu")
    rec = Records()
    lg.addHandler(rec)
    try:
        with cpp_fake_device(CppFake()):
            w2048 = torch.ones((16, 2048), dtype=torch.bfloat16)
            w512 = torch.ones((16, 512), dtype=torch.bfloat16)
            rt = live.NpuRuntime.open(
                32, [(0, live.GDN_IN, w2048), (1, live.GDN_IN, w512)], "p", banks=1, k=2048
            )
            assert rt.shift_of(0, live.GDN_IN) - rt.shift_of(1, live.GDN_IN) == 2
            assert rt.diag_active() is True
            with pytest.raises(ValueError, match="input width 2048, expected 512"):
                rt.kick(1, live.GDN_IN, torch.ones((16, 2048), dtype=torch.bfloat16), 0)
            y0 = torch.empty((16, 16), dtype=torch.bfloat16)
            seq0 = rt.kick(0, live.GDN_IN, torch.ones((16, 2048), dtype=torch.bfloat16), 0)
            rt.result_into(seq0, [(y0, 0, 16)], 0)
            rt.retire(seq0, 0)
            assert rt.diag_active() is True
            y1 = torch.empty((16, 16), dtype=torch.bfloat16)
            seq1 = rt.kick(1, live.GDN_IN, torch.ones((16, 512), dtype=torch.bfloat16), 0)
            rt.result_into(seq1, [(y1, 0, 16)], 0)
            rt.retire(seq1, 0)
            assert rt.diag_active() is False
            rt.close()
    finally:
        lg.removeHandler(rec)
    msgs = [m for lvl, m in rec.got if lvl == logging.WARNING]
    assert len(msgs) == 1
    assert "gdn_in shift " in msgs[0] and "gdn_in(K=512) shift " in msgs[0]
