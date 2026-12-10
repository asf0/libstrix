# SPDX-License-Identifier: GPL-3.0-only
"""csrc/dispatch/common.{h,cpp} against the Python it replaces (tests/legacy
and strix_vllm): the infra ops, the env parsers and cached variables, the
dispatcher handles, the SymInt Meta helpers, pack_w8_rows, the W8A8 scale
cache and mxfp4_use_dequant. CPU only (the strix_testing ops in _C.so have
CPU kernels); needs a _C.so with the dispatch layer (ABI 1 or later)."""

import gc
import math
import os

import pytest
import torch

import legacy
import strix

pytestmark = pytest.mark.skipif(
    not hasattr(strix, "_C"), reason="_C.so from before the C++ dispatch layer"
)

T = strix._C._testing if hasattr(strix, "_C") else None
ops = torch.ops.strix
tops = torch.ops.strix_testing


# -- ABI, build id, the Python module -------------------------------------------


def test_abi_and_build_id():
    assert ops.abi_version() == strix._ABI_VERSION == strix._C.ABI_VERSION
    bid = ops.build_id()
    assert bid == strix._C.BUILD_ID and len(bid) == 64 and int(bid, 16) >= 0
    side = os.path.join(os.path.dirname(strix.__file__), "_C.buildid")
    with open(side) as f:
        assert f.read() == bid + "\n"


def test_load_checks_abi(monkeypatch):
    monkeypatch.setattr(strix, "_ABI_VERSION", strix._ABI_VERSION + 1)
    with pytest.raises(ImportError, match="ABI version"):
        strix._load_c()


def test_load_checks_sidecar(monkeypatch, tmp_path):
    monkeypatch.setattr(strix, "__file__", str(tmp_path / "__init__.py"))
    with pytest.raises(ImportError, match="_C.buildid is missing"):
        strix._load_c()
    (tmp_path / "_C.buildid").write_text("0" * 64 + "\n")
    with pytest.raises(ImportError, match="was built as"):
        strix._load_c()
    (tmp_path / "_C.buildid").write_text(ops.build_id() + "\n")
    assert strix._load_c() is strix._C


def test_pybind_module():
    assert strix._C.__name__ == "strix._C"
    assert T.__name__ == "strix._C._testing"
    assert T.op_registered("strix::abi_version") and not T.op_registered("strix::nope")


# -- env: parsing as Python's int() / float() ------------------------------------

INTS = ["0", "7", " 16 ", "\t12\n", "+5", "-5", "-0", "1_000", "1__0", "_1", "1_", "007",
        "0_7", "", "  ", "+", "-", "abc", "1.0", "0x10", "1e3", "1 2", "9223372036854775807",
        "-9223372036854775808", "+_1", "\x1c3\x1f", "\x0b3\x0c"]


def _py(fn, s):
    try:
        return fn(s)
    except ValueError:
        return None


@pytest.mark.parametrize("s", INTS)
def test_parse_int_as_python(s):
    assert T.parse_int(s) == _py(int, s)


def test_parse_int_beyond_int64_is_junk():
    # Python's int() is unbounded; the C++ port keeps to int64 (documented).
    assert T.parse_int("9223372036854775808") is None
    assert T.parse_int("-9223372036854775809") is None


FLOATS = ["12", "1.5", " 1.5 ", "1e3", "1E-3", "1_0.5", "1._5", "1_.5", ".5", "1.", ".", "inf",
          "-Infinity", "INF", "nan", "+nan", "-NaN", "1e", "e5", "0x1p3", "1e400", "-1e400",
          "1e-400", "", " ", "abc", "1_000e1_0", "1e_1", "nan(1)", "in f", "+.5e-3", "1.5.2",
          "\x1c1.5", "\r1.5\x0b"]


@pytest.mark.parametrize("s", FLOATS)
def test_parse_float_as_python(s):
    got, want = T.parse_float(s), _py(float, s)
    if want is not None and math.isnan(want):
        assert got is not None and math.isnan(got)
    else:
        assert got == want


# -- env: the three parse policies (D6) -----------------------------------------

VAR = "STRIX_TESTING_POLICY"
VALUES = [None, "", " ", "7", " 7 ", "abc", "1_0", "-3"]


def _outcome(fn):
    try:
        return fn()
    except ValueError:
        return ValueError


@pytest.mark.parametrize("value", VALUES)
def test_env_int_policies(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(VAR, raising=False)
    else:
        monkeypatch.setenv(VAR, value)

    def fallback():
        try:
            return int(os.environ.get(VAR, "") or 16)
        except ValueError:
            return 16

    cases = {
        "strict": lambda: int(os.environ.get(VAR, "16")),
        "empty_is_default": lambda: int(os.environ.get(VAR) or 16),
        "fallback": fallback,
    }
    for policy, py in cases.items():
        got = _outcome(lambda p=policy: T.env_int(VAR, 16, p))
        assert got == _outcome(py), policy


@pytest.mark.parametrize("value", [None, "", "12", " 1.5 ", "abc", "1e3", "inf"])
def test_env_float_strict(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(VAR, raising=False)
    else:
        monkeypatch.setenv(VAR, value)
    want = _outcome(lambda: float(os.environ.get(VAR, "12")))
    assert _outcome(lambda: T.env_float(VAR, 12.0, "strict")) == want


def test_env_error_names_the_variable(monkeypatch):
    monkeypatch.setenv(VAR, "abc")
    with pytest.raises(ValueError, match=f"invalid literal for int.*'abc'.*{VAR}"):
        T.env_int(VAR, 16, "strict")
    with pytest.raises(ValueError, match="policy|parse must be"):
        T.env_int(VAR, 16, "lenient")


@pytest.mark.parametrize("value", [None, "", "all", "w8a16", " w8a16 , fp8 ", ",,", "all,x",
                                   "W8A16", "w8a16_stream", "fp8,\tw8a16\n", "\x1cfp8\x1f,x"])
def test_names_disabled_enabled_as_strix_vllm(monkeypatch, value):
    import strix_vllm

    for var in ("STRIX_DISABLE", "STRIX_ENABLE"):
        if value is None:
            monkeypatch.delenv(var, raising=False)
        else:
            monkeypatch.setenv(var, value)
        assert T.env_names(var) == strix_vllm._env_names(var)
    for op in ("w8a16", "fp8", "x", "all", "w8a16_stream"):
        assert T.disabled(op) == strix_vllm.disabled(op)
        assert T.enabled(op) == (op in strix_vllm._env_names("STRIX_ENABLE"))


# -- env: cached variables and dispatch_init -------------------------------------


@pytest.fixture
def testing_vars(monkeypatch):
    for k in ("STRIX_TESTING_IMPORT_ROWS", "STRIX_TESTING_FIRST_ROWS", "STRIX_TESTING_MAX_GB"):
        monkeypatch.delenv(k, raising=False)
    ops.dispatch_init("strix_testing")
    yield monkeypatch
    for k in ("STRIX_TESTING_IMPORT_ROWS", "STRIX_TESTING_FIRST_ROWS", "STRIX_TESTING_MAX_GB"):
        os.environ.pop(k, None)
    ops.dispatch_init("strix_testing")


def test_import_time_var(testing_vars):
    assert T.import_rows() == 64 and T.max_gb() == 12.0
    testing_vars.setenv("STRIX_TESTING_IMPORT_ROWS", "32")
    testing_vars.setenv("STRIX_TESTING_MAX_GB", "1.5")
    assert T.import_rows() == 64  # read at "import", not per call
    assert ops.dispatch_init("strix_testing") == 3
    assert T.import_rows() == 32 and T.max_gb() == 1.5
    testing_vars.setenv("STRIX_TESTING_IMPORT_ROWS", "")  # int(get(X, "64")) raises
    with pytest.raises(ValueError, match="STRIX_TESTING_IMPORT_ROWS"):
        ops.dispatch_init("strix_testing")


def test_first_call_var(testing_vars):
    testing_vars.setenv("STRIX_TESTING_FIRST_ROWS", "12")
    assert T.first_rows() == 12
    testing_vars.setenv("STRIX_TESTING_FIRST_ROWS", "20")
    assert T.first_rows() == 12  # cached at the first call
    ops.dispatch_init("strix_testing")  # forgets it, as a fresh import
    assert T.first_rows() == 20
    testing_vars.setenv("STRIX_TESTING_FIRST_ROWS", "junk")
    ops.dispatch_init("strix_testing")
    assert T.first_rows() == 9  # try/except: the default


def test_dispatch_init_groups():
    assert ops.dispatch_init("no_such_group") == 0
    assert ops.dispatch_init("strix_testing") == 3
    assert ops.dispatch_init() >= 3


# -- dispatcher handles -----------------------------------------------------------


def test_handle_calls_through_dispatcher():
    x = torch.arange(4.0)
    assert torch.equal(tops.call_add_one(x), (x + 1) * 2)


def test_handle_sees_python_override():
    x = torch.arange(4.0)
    lib = torch.library.Library("strix_testing", "IMPL")
    lib.impl("add_one", lambda t: t + 100, "CPU")
    try:
        assert torch.equal(tops.call_add_one(x), (x + 100) * 2)
    finally:
        lib._destroy()
    assert torch.equal(tops.call_add_one(x), (x + 1) * 2)


# Defined once per process and never destroyed: a cached handle must not
# outlive its op's schema (OpHandle's contract; strix and vLLM ops live as
# long as the process).
_LATE: list = []


def test_handle_lookup_is_lazy_and_retried():
    x = torch.arange(3.0)
    if not T.op_registered("strix_testing::late"):
        with pytest.raises(RuntimeError, match="strix_testing::late is not registered"):
            tops.call_late(x)
        lib = torch.library.Library("strix_testing", "FRAGMENT")
        lib.define("late(Tensor x) -> Tensor")
        lib.impl("late", lambda t: t * 3, "CPU")
        _LATE.append(lib)
    assert torch.equal(tops.call_late(x), x * 3)


def test_handle_checks_signature_at_first_use():
    with pytest.raises(RuntimeError, match="(?i)signature|schema"):
        tops.call_add_one_wrong(torch.ones(2))


# -- Meta helpers -----------------------------------------------------------------


def test_meta_helpers_symbolic_rows():
    """Dynamo's fake tensors with a dynamic first dimension, as vLLM traces."""
    seen = {}

    def backend(gm, example_inputs):
        for node in gm.graph.nodes:
            for name in ("rows_linear", "add_one"):
                if node.op == "call_function" and f"strix_testing.{name}" in str(node.target):
                    seen[name] = node.meta.get("example_value", node.meta.get("val"))
        return gm.forward

    def f(x, w):
        return tops.rows_linear(x, w), tops.add_one(x)

    x = torch.randn(7, 64, dtype=torch.bfloat16)
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    torch._dynamo.mark_dynamic(x, 0)
    torch._dynamo.reset()
    torch.compile(f, backend=backend, fullgraph=True)(x, w)
    y, z = seen["rows_linear"], seen["add_one"]
    assert isinstance(y.shape[0], torch.SymInt) and isinstance(z.shape[0], torch.SymInt)
    assert y.shape[1] == 32 and y.dtype == torch.bfloat16 and y.stride()[1] == 1
    assert str(y.stride()[0]) == "32" and z.stride()[1] == 1 and str(z.stride()[0]) == "64"


def test_meta_helpers_compile_without_recompile():
    def f(x, w):
        return tops.rows_linear(x, w) * 2

    cf = torch.compile(f, backend="aot_eager", dynamic=True, fullgraph=True)
    w = torch.randn(16, 8)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for m in (3, 5, 9, 64):
            x = torch.randn(m, 8)
            torch.testing.assert_close(cf(x, w), f(x, w))
        x3 = torch.randn(2, 5, 8)
    assert tops.rows_linear(x3, w).shape == (2, 5, 16)
    with torch.device("meta"):
        assert tops.rows_linear(torch.empty(2, 5, 8), torch.empty(16, 8)).shape == (2, 5, 16)


# -- pack_w8_rows ----------------------------------------------------------------


def _same_layout(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride()
    assert a.storage_offset() == b.storage_offset()
    assert a.untyped_storage().nbytes() == b.untyped_storage().nbytes()


@pytest.mark.parametrize("n,k", [(4, 512), (3, 1000), (5, 1024), (2, 2048), (6, 3072),
                                 (1, 1023), (7, 4096), (0, 1024)])
def test_pack_w8_rows_as_legacy(n, k):
    lin = legacy.load("linear")
    g = torch.Generator().manual_seed(n * 10007 + k)
    x = torch.randint(-512, 1024, (n, k), dtype=torch.int32, generator=g)
    for src in (x, x.t().contiguous().t()):  # contiguous and column-major
        got, want = ops.pack_w8_rows(src), lin._pack_w8_rows(src)
        _same_layout(got, want)
        assert torch.equal(got, want)
    with torch.device("meta"):
        m = torch.empty(n, k, dtype=torch.int32)
        _same_layout(ops.pack_w8_rows(m), lin._pack_w8_rows(m))


def test_pack_w8_rows_needs_2d():
    with pytest.raises(ValueError, match="2-D"):
        ops.pack_w8_rows(torch.zeros(4, dtype=torch.int32))


# -- w8a8_scales and its weak cache -----------------------------------------------


@pytest.fixture
def scale_cache():
    ops.w8a8_scales_cache(True)
    yield
    ops.w8a8_scales_cache(True)


def _scale_cases():
    g = torch.Generator().manual_seed(0)

    def r(*shape, dtype=torch.bfloat16):
        return torch.rand(*shape, generator=g).to(dtype)

    n, k = 256, 512
    wq = torch.zeros(n, k, dtype=torch.uint8)
    wq4 = torch.zeros(n, k // 2, dtype=torch.uint8)
    return [
        (wq, r(n, 1), 0, None, (128,)),          # per channel [N, 1]
        (wq, r(n), 0, None, (128,)),             # per channel [N]
        (wq, r(n, 2), 0, None, (128,)),          # wrong numel
        (wq, r(n, k // 128), 128, None, (128,)),  # grouped
        (wq, r(n, k // 128, dtype=torch.float16), 128, None, (128,)),
        (wq, r(n, k // 64), 64, None, (128,)),   # group not allowed
        (wq4, r(n, k // 32), 32, k, (128, 32)),  # W4A8: unpacked K, 32 groups
        (wq4, r(n, k // 128), 128, k, (128, 32)),
        (wq4, r(n, k // 64), 128, k, (128, 32)),  # wrong shape
        (torch.zeros(n, 200, dtype=torch.uint8), r(n, 1), 0, None, (128,)),  # K % 128
        (wq, r(k // 128, n).t(), 128, None, (128,)),  # column-major scales
    ]


@pytest.mark.parametrize("case", range(11))
def test_w8a8_scales_as_legacy(scale_cache, case):
    lin = legacy.load("linear", fresh=True)
    w_q, w_s, group, k, groups = _scale_cases()[case]
    want = lin._w8a8_scales(w_q, w_s, group, k, groups)
    got = ops.w8a8_scales(w_q, w_s, group, k, list(groups))
    if want is None:
        assert got is None
        return
    _same_layout(got, want)
    assert torch.equal(got, want)


def test_w8a8_scales_cache_hits_by_tensor(scale_cache):
    w_q = torch.zeros(64, 256, dtype=torch.uint8)
    w_s = torch.rand(64, 2)
    a = ops.w8a8_scales(w_q, w_s, 128)
    a2 = ops.w8a8_scales(w_q, w_s, 128)  # same (w_q, w_s, group): cache hit
    assert a2.data_ptr() == a.data_ptr() and ops.w8a8_scales_cache() == [1, 1, 1]
    b = ops.w8a8_scales(w_q, w_s * 2, 128)  # different scales: must recompute
    assert b.data_ptr() != a.data_ptr() and torch.allclose(b, a * 2)
    assert ops.w8a8_scales_cache() == [1, 2, 2]
    view = w_q[:]  # another tensor over the same storage: its own entry
    ops.w8a8_scales(view, w_s, 128)
    assert ops.w8a8_scales_cache() == [1, 3, 3]


def test_w8a8_scales_cache_drops_freed_weights(scale_cache):
    w_s = torch.rand(64, 2)
    w_q = torch.zeros(64, 256, dtype=torch.uint8)
    ops.w8a8_scales(w_q, w_s, 128)
    del w_q
    gc.collect()
    for _ in range(3):
        ops.w8a8_scales(torch.zeros(64, 256, dtype=torch.uint8), w_s, 128)
    assert ops.w8a8_scales_cache()[:2] == [0, 4]


def test_w8a8_scales_cache_fifo(scale_cache):
    w_s = torch.rand(8, 1)
    ws = [torch.zeros(8, 128, dtype=torch.uint8) for _ in range(1025)]
    for w in ws:
        ops.w8a8_scales(w, w_s, 0)
    assert ops.w8a8_scales_cache() == [0, 1025, 1024]
    ops.w8a8_scales(ws[-1], w_s, 0)  # newest: kept
    ops.w8a8_scales(ws[0], w_s, 0)  # oldest: dropped at the 1025th insert
    assert ops.w8a8_scales_cache() == [1, 1026, 1024]


# -- mxfp4_use_dequant -------------------------------------------------------------


def test_mxfp4_use_dequant_as_legacy():
    mx = legacy.load("mxfp4")
    for m in (0, 1, 512, 1023, 1024, 1025, 2048, 4095, 4096, 4097, 8192):
        for k in (0, 2560, 8191, 8192, 8193, 21504):
            assert T.mxfp4_use_dequant(m, k) == mx.use_dequant(m, k), (m, k)
