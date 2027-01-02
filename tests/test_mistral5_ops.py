# SPDX-License-Identifier: GPL-3.0-only
"""models/mistral5/ops.py: the gfx1151 device gates, the Gated DeltaProduct
decode and prefill, the routed MXFP4 experts and the OpenCV-less image
processor, with stand-ins for vLLM and the strix ops.

The kernels themselves are covered by tests/test_mxfp4_moe.py,
tests/test_gdp_decode.py, tests/test_gdp_gates.py, tests/test_gdn_chunk_v64.py,
tests/test_fp8_mqa_logits.py and tests/test_sparse_mqa_fp8.py on gfx1151;
what this file pins is the plumbing between them: which expert GEMM gets which
N/K/top_k, the CUDA-graph-safe weighting of masked (-1) routes, the sum over a
token's top_k slots, which decode window takes the HIP path (and which keeps
the fork's), the int32 index layouts the kernel checks, the prefill's flat-step
metadata (step starts, chunk offsets, workspaces, the last update's row),
which gate call takes `strix::gdp_gates` (the gate logits' device, rank, last
stride and dtype, the parameter dtypes, the lower bound) and every fallback,
the causal conv taking the plugin's GDN wrapper, the sparse indexer op registered
where `register_ops_once()` skips it, which FP8 MQA logits window takes
`strix::fp8_mqa_logits` (contiguity, the [N, 1] scale, and every fallback),
which sparse MQA decode window takes `strix::sparse_mqa_fp8` (both module
attributes patched, the split heuristic and its workspaces, and every
fallback), the pure-PIL `transform_image` that replaces the one needing
cv2, and the fallbacks (the fork's experts for a geometry the kernels do
not take, the gfx950 gate restored after SparseMQAImpl's constructor).
CPU only: no _C.so kernel is called.
"""

import sys
import types

import pytest
import torch
from strix_vllm.models.mistral5 import ops

E, TOPK, HIDDEN, INTER = 4, 2, 64, 32

# The op schemas stand-ins, kept alive for the session (torch drops a Library's
# definitions when it is collected).
_libs: list = []
_defined: set[str] = set()


class _Recording:
    """A fake op: records its calls and returns what the test says it does."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return self.fn(*args)


def _define(schema: str) -> None:
    """Define a `strix` op once for the session, keeping its Library alive."""
    name = schema.split("(")[0]
    if name in _defined or (
        hasattr(torch.ops, "strix") and hasattr(torch.ops.strix, name)
    ):
        _defined.add(name)
        return
    if not _libs:
        kind = "DEF" if not hasattr(torch.ops, "strix") else "FRAGMENT"
        _libs.append(torch.library.Library("strix", kind))
    _libs[0].define(schema)
    _defined.add(name)


def _zeros(rows, n):
    return torch.zeros(rows, n, dtype=torch.bfloat16)



@pytest.fixture
def strix_ops(monkeypatch):
    """`torch.ops.strix.mxfp4_moe_{gemv,gemm}` as recording stand-ins."""
    if not hasattr(torch.ops, "strix"):
        lib = torch.library.Library("strix", "DEF")
        _libs.append(lib)
        lib.define(
            "mxfp4_moe_gemv(Tensor a, Tensor w, Tensor w_scale, Tensor? tw, "
            "Tensor ids, int n, int k, bool mul, int act, float clamp, "
            "bool rnd) -> Tensor"
        )
        lib.define(
            "mxfp4_moe_gemm(Tensor a, Tensor w, Tensor w_scale, Tensor? tw, "
            "Tensor sorted, Tensor experts, Tensor num, int n, int k, int topk, "
            "bool mul, int block_m, int act, float clamp, bool rnd, "
            "bool sorted_io=False) -> Tensor"
        )
    gemv = _Recording(
        lambda a, w, s, tw, ids, n, k, mul, act, clamp, rnd: _zeros(
            a.size(0) * (1 if mul else ids.size(1)), n
        )
    )
    gemm = _Recording(
        lambda a, w, s, tw, sorted_ids, experts, num, n, k, topk, mul, block_m,
        act, clamp, rnd, sorted_io=False: _zeros(
            sorted_ids.numel() if (sorted_io and not mul) else a.size(0) * (1 if mul else topk),
            n,
        )
    )
    monkeypatch.setattr(torch.ops.strix, "mxfp4_moe_gemv", gemv, raising=False)
    monkeypatch.setattr(torch.ops.strix, "mxfp4_moe_gemm", gemm, raising=False)
    return gemv, gemm


@pytest.fixture
def vllm_stub(monkeypatch):
    """The vllm modules the wrapper reaches: the device probe, the aligner (a
    fixed routing, whatever the ids are) and a logger."""
    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    platforms = types.ModuleType("vllm.platforms")
    platforms.__path__ = []
    rocm = types.SimpleNamespace(on_gfx1151=lambda: True, on_gfx950=lambda: False)
    align = types.ModuleType(
        "vllm.model_executor.layers.fused_moe.moe_align_block_size"
    )

    def moe_align_block_size(topk_ids, block_m, num_experts, pad_sorted_ids):
        routes = topk_ids.numel()
        sorted_ids = torch.arange(routes, dtype=torch.int32)
        expert_ids = torch.zeros(routes // block_m + 1, dtype=torch.int32)
        return sorted_ids, expert_ids, torch.tensor(routes, dtype=torch.int32)

    align.moe_align_block_size = moe_align_block_size
    logger = types.SimpleNamespace(
        init_logger=lambda name: types.SimpleNamespace(info=lambda *a, **k: None)
    )
    for name, module in (
        ("vllm", vllm),
        ("vllm.platforms", platforms),
        ("vllm.platforms.rocm", rocm),
        ("vllm.logger", logger),
        ("vllm.model_executor.layers.fused_moe.moe_align_block_size", align),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return rocm


def _weights(e=E, hidden=HIDDEN, inter=INTER, seed=0):
    """Packed nibbles [e, N, K/2] and e8m0 bytes [e, N, K/32]."""
    g = torch.Generator().manual_seed(seed)
    w1 = torch.randint(0, 256, (e, inter, hidden // 2), dtype=torch.uint8, generator=g)
    s1 = torch.randint(122, 131, (e, inter, hidden // 32), dtype=torch.uint8, generator=g)
    w2 = torch.randint(0, 256, (e, hidden, inter // 2), dtype=torch.uint8, generator=g)
    s2 = torch.randint(122, 131, (e, hidden, inter // 32), dtype=torch.uint8, generator=g)
    return w1, s1, w2, s2


def _routing(tokens, hidden=HIDDEN):
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    ids = torch.arange(tokens * TOPK, dtype=torch.int32).reshape(tokens, TOPK) % E
    return x, ids, torch.rand(tokens, TOPK)


def _slot_values(a, w, s, tw, ids, n, k, mul, act, clamp, rnd):
    """Ones for the gate, and for w2 one row per slot counting up from 1."""
    rows = a.size(0) if mul else a.size(0) * ids.size(1)
    if not mul:
        return torch.ones(rows, n, dtype=torch.bfloat16)
    values = torch.arange(rows, dtype=torch.float32)[:, None] + 1.0
    return values.expand(rows, n).to(torch.bfloat16)


def _fail(*args):
    raise AssertionError("fell back to the fork's Triton experts")


# -- the fused experts --------------------------------------------------------


def test_gemv_path_arguments(strix_ops, vllm_stub):
    gemv, gemm = strix_ops
    w1, s1, w2, s2 = _weights()
    x, ids, tw = _routing(3)
    out = ops._wrap_fused(_fail)(x, w1, s1, w2, s2, ids, tw, 16.0)

    assert out.shape == (3, HIDDEN) and out.dtype == torch.bfloat16
    assert gemm.calls == [] and len(gemv.calls) == 2
    gate, down = gemv.calls
    a, w, s, weights, gemv_ids, n, k, mul, act, clamp, rnd = gate
    assert a is x and w is w1 and s is s1
    assert (weights, n, k, mul, act, clamp, rnd) == (
        None,
        INTER,
        HIDDEN,
        False,
        1,
        16.0,
        True,
    )
    assert torch.equal(gemv_ids, ids)
    # w2: one row per slot, the routing weights, no activation.
    a, w, s, weights, gemv_ids, n, k, mul, act, clamp, rnd = down
    assert a.shape == (3 * TOPK, INTER) and w is w2 and s is s2
    assert (n, k, mul, act, clamp, rnd) == (HIDDEN, INTER, True, 0, 0.0, False)
    assert weights.dtype == torch.float32
    assert weights.numel() == 3 * TOPK and weights.is_contiguous()


def test_gemm_path_arguments(strix_ops, vllm_stub):
    gemv, gemm = strix_ops
    w1, s1, w2, s2 = _weights(inter=64)
    # Tokens <= GEMV_MAX_TOKENS (32) route to GEMV; past it to GEMM.
    x32, ids32, tw32 = _routing(32)
    out32 = ops._wrap_fused(_fail)(x32, w1, s1, w2, s2, ids32, tw32, 16.0)
    assert out32.shape == (32, HIDDEN)
    assert len(gemv.calls) == 2 and gemm.calls == []
    gemv.calls.clear()

    x, ids, tw = _routing(40)
    out = ops._wrap_fused(_fail)(x, w1, s1, w2, s2, ids, tw, 16.0)

    assert out.shape == (40, HIDDEN)
    assert gemv.calls == [] and len(gemm.calls) == 2
    gate, down = gemm.calls
    a, w, s, weights, _, _, _, n, k, topk, mul, block_m = gate[:12]
    assert a is x and w is w1 and s is s1 and weights is None
    assert (n, k, topk, mul, block_m) == (64, HIDDEN, TOPK, False, 16)
    assert gate[12:] == (1, 16.0, True, False)
    # w2 reduces the per-slot rows: top_k 1, the routing weights.
    a, w, s, weights, _, _, _, n, k, topk, mul, block_m = down[:12]
    assert w is w2 and s is s2 and a.shape == (40 * TOPK, 64)
    assert (n, k, topk, mul, block_m) == (HIDDEN, 64, 1, True, 16)
    assert down[12:] == (0, 0.0, False, False)
    assert weights is not None and weights.numel() == 40 * TOPK


def test_block_m_grows_past_64_tokens(strix_ops, vllm_stub):
    """16-row tiles past 64 tokens, 32 to 1536, then 64-row tiles."""
    _, gemm = strix_ops
    w1, s1, w2, s2 = _weights(inter=64)
    x, ids, tw = _routing(100)
    ops._wrap_fused(_fail)(x, w1, s1, w2, s2, ids, tw, 16.0)
    assert gemm.calls[0][11] == 32

    gemm.calls.clear()
    x, ids, tw = _routing(1600)
    ops._wrap_fused(_fail)(x, w1, s1, w2, s2, ids, tw, 16.0)
    assert gemm.calls[0][11] == 64


def test_masked_routes_zero_their_weight(strix_ops, vllm_stub):
    _, gemm = strix_ops
    w1, s1, w2, s2 = _weights(inter=64)
    x, ids, tw = _routing(40)
    ids[0, 0] = -1  # a CUDA-graph / DP padding hole
    ops._wrap_fused(_fail)(x, w1, s1, w2, s2, ids, tw, 16.0)
    weights = gemm.calls[1][3]
    assert weights[0] == 0.0
    assert torch.equal(weights[1:], tw.view(-1)[1:])


def test_sum_over_the_topk_slots(strix_ops, vllm_stub):
    """A token's w2 rows are its slots, summed in fp32: row t is
    slots t * top_k .. (t + 1) * top_k - 1."""
    gemv, _ = strix_ops
    w1, s1, w2, s2 = _weights()
    x, ids, tw = _routing(3)
    gemv.fn = _slot_values
    out = ops._wrap_fused(_fail)(x, w1, s1, w2, s2, ids, tw, 16.0)
    want = torch.tensor(
        [float(sum(range(t * TOPK + 1, (t + 1) * TOPK + 1))) for t in range(3)]
    )
    assert torch.equal(out.float(), want[:, None].expand(3, HIDDEN))


def test_zero_tokens_returns_empty(strix_ops, vllm_stub):
    gemv, gemm = strix_ops
    w1, s1, w2, s2 = _weights()
    x = torch.empty(0, HIDDEN, dtype=torch.bfloat16)
    ids = torch.empty(0, TOPK, dtype=torch.int32)
    out = ops._wrap_fused(_fail)(
        x, w1, s1, w2, s2, ids, torch.empty(0, TOPK), 16.0
    )
    assert out.shape == (0, HIDDEN)
    assert gemv.calls == [] and gemm.calls == []


@pytest.mark.parametrize(
    ("hidden", "inter", "tokens"),
    # intermediate % 64 != 0 (GEMM), hidden % 64 != 0 (GEMM), and
    # intermediate % 32 != 0 (GEMV).
    [(HIDDEN, INTER + 16, 40), (96, INTER, 40), (HIDDEN, INTER + 16, 3)],
)
def test_other_geometries_keep_the_fork(strix_ops, vllm_stub, hidden, inter, tokens):
    gemv, gemm = strix_ops
    w1, s1, w2, s2 = _weights(hidden=hidden, inter=inter)
    x, ids, tw = _routing(tokens, hidden)
    called = []

    def orig(*args):
        called.append(args)
        return torch.zeros(tokens, hidden, dtype=torch.bfloat16)

    out = ops._wrap_fused(orig)(x, w1, s1, w2, s2, ids, tw, 16.0)
    assert len(called) == 1 and out.shape == (tokens, hidden)
    assert gemv.calls == [] and gemm.calls == []


@pytest.mark.parametrize(
    ("hidden", "inter", "tokens", "supported"),
    [
        (HIDDEN, INTER, 3, True),
        (HIDDEN, INTER, 32, True),  # GEMV up to 32 tokens: % 32
        (HIDDEN, INTER, 40, False),  # GEMM: intermediate % 64
        (HIDDEN, INTER, 8, True),
        (HIDDEN, 64, 40, True),
        (HIDDEN, INTER + 16, 40, False),  # GEMM: intermediate % 64
        (HIDDEN, INTER + 16, 3, False),  # GEMV: intermediate % 32
        (96, INTER, 40, False),  # GEMM: hidden % 64
        (96, INTER, 3, True),  # GEMV: 96 % 32 == 0
    ],
)
def test_unsupported_shapes(hidden, inter, tokens, supported):
    w1, _, w2, _ = _weights(hidden=hidden, inter=inter)
    x, _, _ = _routing(tokens, hidden)
    assert (ops._unsupported(x, w1, w2) is None) is supported


# -- the gfx950 gates ---------------------------------------------------------

# What `direct_register_custom_op` registers the indexer op under on ROCm.
DISPATCH_KEY = "ROCm"


def _gfx1151(monkeypatch):
    """`vllm.platforms(.rocm)` as the gates see it: a gfx1151 host."""
    rocm = types.SimpleNamespace(on_gfx950=lambda: False, on_gfx1151=lambda: True)
    platforms = types.ModuleType("vllm.platforms")
    platforms.current_platform = types.SimpleNamespace(
        is_rocm=lambda: True, dispatch_key=DISPATCH_KEY
    )
    platforms.rocm = rocm
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", rocm)
    return rocm


def _amd_stub(monkeypatch, **members):
    """A `vllm.models.mistral.mistral5.amd` stand-in on its package chain."""
    package = None
    for name in (
        "vllm",
        "vllm.models",
        "vllm.models.mistral",
        "vllm.models.mistral.mistral5",
        "vllm.models.mistral.mistral5.amd",
    ):
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        if package is not None:
            monkeypatch.setattr(package, name.rsplit(".", 1)[1], module, raising=False)
        package = module
    for key, value in members.items():
        monkeypatch.setattr(package, key, value, raising=False)
    return package


def _submodule(monkeypatch, parent, name):
    module = types.ModuleType(f"{parent.__name__}.{name}")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(parent, name, module, raising=False)
    return module


def test_verify_device_accepts_gfx1151(monkeypatch):
    """`amd.verify_device()` no longer refuses a gfx1151 host, and a second
    register() does not wrap the wrapper."""
    _gfx1151(monkeypatch)

    def verify_device():
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            raise NotImplementedError("requires gfx950")

    amd = _amd_stub(monkeypatch, verify_device=verify_device)
    ops._patch_verify_device()
    wrapper = amd.verify_device
    assert wrapper is not verify_device
    wrapper()  # no NotImplementedError
    ops._patch_verify_device()
    assert amd.verify_device is wrapper


def test_sparse_mqa_gates(monkeypatch):
    """`on_gfx950()` answers True inside SparseMQAImpl's constructor only (a
    raising one restores it too), and the backend claims gfx1151's
    capability."""
    rocm = _gfx1151(monkeypatch)

    class Backend:  # a class: classmethod needs the descriptor protocol
        supports_compute_capability = classmethod(lambda cls, cc: False)

    class SparseMQAImpl:
        def __init__(self):
            from vllm.platforms.rocm import on_gfx950

            if not on_gfx950():
                raise NotImplementedError("AMD sparse MQA requires gfx950")
            self.built = True

    sparse_mqa = _submodule(
        monkeypatch,
        _amd_stub(monkeypatch),
        "sparse_mqa",
    )
    sparse_mqa.MistralSparseMQABackend = Backend
    sparse_mqa.SparseMQAImpl = SparseMQAImpl
    original = rocm.on_gfx950

    ops._patch_sparse_mqa_backend()
    ops._patch_sparse_mqa_impl()
    assert rocm.on_gfx950 is original
    assert SparseMQAImpl().built is True
    assert rocm.on_gfx950 is original
    assert Backend.supports_compute_capability(_capability(11, 5)) is True
    assert Backend.supports_compute_capability(_capability(9, 5)) is False
    assert Backend.supports_compute_capability(_capability(10, 3)) is False
    # A second register() keeps one wrapper, and a raising constructor
    # restores the gate.
    init = SparseMQAImpl.__init__
    ops._patch_sparse_mqa_impl()
    assert SparseMQAImpl.__init__ is init

    SparseMQAImpl.__init__ = _raising
    with pytest.raises(RuntimeError):
        SparseMQAImpl()
    assert rocm.on_gfx950 is original


def _capability(major, minor):
    return types.SimpleNamespace(major=major, minor=minor)


def _raising(self):
    raise RuntimeError("boom")


# -- the FP8 sparse indexer ---------------------------------------------------


class _Indexer:
    """The `SparseAttnIndexer` attribute set the patched `forward_hip` reads."""

    def __init__(self):
        self.use_fp4_cache = False
        self.quant_block_size = 128
        self.scale_fmt = "ue8m0"
        self.topk_tokens = 8
        self.head_dim = 128
        self.max_model_len = 4096
        self.max_total_seq_len = 8192
        self.skip_k_cache_insert = False
        self.compress_ratio = 4
        self.candidate_blocks = None
        self.candidate_block_size = 0
        self.candidate_write = False
        self.use_pcp = False
        self.pcp_shard_decode_requests = False
        self.cache_layout = "NORMAL"
        self.dcp_rank = 0
        self.dcp_world_size = 1
        self.k_cache = types.SimpleNamespace(
            prefix="layers.0.attn",
            kv_cache=torch.zeros(2, 64, 1, 132, dtype=torch.uint8),
        )
        self.topk_indices_buffer = torch.zeros(2, 8, dtype=torch.int32)
        self._parallel_config = types.SimpleNamespace(cp_kv_cache_interleave_size=1)


def _sparse_vllm(monkeypatch, gfx1151=True):
    """The vllm modules `_patch_sparse_indexer` reaches, with recording
    stand-ins: the op registry, `rocm_aiter_mla_sparse`'s kernels, and the
    fork's own `forward_hip` / `rocm_fp8_paged_mqa_logits`."""
    rocm = _gfx1151(monkeypatch)
    if not gfx1151:
        rocm.on_gfx1151 = lambda: False

    def recorder(calls, value):
        def record(*args, **kwargs):
            calls.append((args, kwargs))
            return value

        return record

    registered, indexed, hip, triton, eager, fork, mqa_fork = [], [], [], [], [], [], []
    torch_utils = types.ModuleType("vllm.utils.torch_utils")
    torch_utils._encode_layer_name = lambda prefix: prefix
    torch_utils.direct_register_custom_op = recorder(registered, None)

    mla = types.ModuleType("vllm.v1.attention.ops.rocm_aiter_mla_sparse")
    mla.rocm_aiter_sparse_attn_indexer = recorder(indexed, "indexer")
    mla.rocm_aiter_sparse_attn_indexer_fake = recorder([], "fake")
    mla.rocm_fp8_paged_mqa_logits = recorder(fork, "fork")
    mla.rocm_fp8_paged_mqa_logits_triton = recorder(triton, "triton")
    mla.fp8_paged_mqa_logits_torch = recorder(eager, "eager")
    mla.rocm_fp8_mqa_logits = recorder(mqa_fork, "fork_mqa")
    mla._indexer_k_is_c4a_block_flat = lambda ratio: ratio == 4

    class SparseAttnIndexer(_Indexer):
        def forward_hip(self, hidden_states, q_quant, k, weights):
            hip.append((hidden_states, q_quant, k, weights))
            return "fork"

    layer = types.ModuleType("vllm.model_executor.layers.sparse_attn_indexer")
    layer.SparseAttnIndexer = SparseAttnIndexer
    for module in (torch_utils, mla, layer):
        monkeypatch.setitem(sys.modules, module.__name__, module)
        parent_name, _, child_name = module.__name__.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None:
            monkeypatch.setattr(parent, child_name, module, raising=False)
    return types.SimpleNamespace(
        rocm=rocm,
        mla=mla,
        layer=layer,
        registered=registered,
        indexed=indexed,
        hip=hip,
        triton=triton,
        eager=eager,
        fork=fork,
        mqa_fork=mqa_fork,
    )


def test_sparse_indexer_registers_the_missing_op(monkeypatch):
    """Without AITER and off gfx950, `rocm_aiter_ops.register_ops_once()` never
    defines the op, so the patch registers it from the fork's own function."""
    stub = _sparse_vllm(monkeypatch)
    monkeypatch.setattr(torch.ops, "vllm", types.SimpleNamespace(), raising=False)

    ops._patch_sparse_indexer()

    assert stub.registered == [
        (
            (),
            {
                "op_name": "rocm_aiter_sparse_attn_indexer",
                "op_func": stub.mla.rocm_aiter_sparse_attn_indexer,
                "mutates_args": ["topk_indices_buffer", "candidate_blocks"],
                "fake_impl": stub.mla.rocm_aiter_sparse_attn_indexer_fake,
                "dispatch_key": DISPATCH_KEY,
            },
        )
    ]


def test_sparse_indexer_keeps_an_existing_registration(monkeypatch):
    """A host that already registered it (AITER, or gfx950) is left alone, and
    a second register() wraps neither the op nor `forward_hip` twice."""
    stub = _sparse_vllm(monkeypatch)
    present = object()
    monkeypatch.setattr(
        torch.ops,
        "vllm",
        types.SimpleNamespace(rocm_aiter_sparse_attn_indexer=present),
        raising=False,
    )

    ops._patch_sparse_indexer()

    assert stub.registered == []
    assert torch.ops.vllm.rocm_aiter_sparse_attn_indexer is present
    paged = stub.mla.rocm_fp8_paged_mqa_logits
    hip = stub.layer.SparseAttnIndexer.forward_hip
    ops._patch_sparse_indexer()
    assert stub.registered == []
    assert stub.mla.rocm_fp8_paged_mqa_logits is paged
    assert stub.layer.SparseAttnIndexer.forward_hip is hip


def test_sparse_indexer_forward_hip(monkeypatch):
    """`forward_hip` calls the op with the layer's own arguments on gfx1151,
    and leaves the fork's forward in charge everywhere else."""
    stub = _sparse_vllm(monkeypatch)
    monkeypatch.setattr(
        torch.ops,
        "vllm",
        types.SimpleNamespace(
            rocm_aiter_sparse_attn_indexer=stub.mla.rocm_aiter_sparse_attn_indexer
        ),
        raising=False,
    )
    ops._patch_sparse_indexer()
    indexer = stub.layer.SparseAttnIndexer()
    hidden = torch.zeros(3, 7168, dtype=torch.bfloat16)
    q_quant = torch.zeros(3, 128, dtype=torch.uint8)
    weights = torch.zeros(3, 1, dtype=torch.float32)

    assert indexer.forward_hip(hidden, q_quant, None, weights) == "indexer"

    args, kwargs = stub.indexed[0]
    assert args[0] is hidden and args[2] is indexer.k_cache.kv_cache
    assert args[1] == "layers.0.attn" and args[3] is q_quant
    assert args[4] is None and args[5] is weights
    # quant_block_size, scale_fmt, topk_tokens, head_dim, and the two lengths.
    assert args[6:12] == (128, "ue8m0", 8, 128, 4096, 8192)
    assert args[12] is indexer.topk_indices_buffer
    assert kwargs == {
        "skip_k_cache_insert": False,
        "compress_ratio": 4,
        "candidate_blocks": None,
        "candidate_block_size": 0,
        "candidate_write": False,
        "use_pcp": False,
        "pcp_shard_decode_requests": False,
        "cache_layout": "NORMAL",
        "dcp_rank": 0,
        "dcp_world_size": 1,
        "cp_interleave": 1,
    }

    stub.rocm.on_gfx1151 = lambda: False
    assert indexer.forward_hip(hidden, q_quant, None, weights) == "fork"
    assert len(stub.indexed) == 1
    assert len(stub.hip) == 1 and stub.hip[0][0] is hidden and stub.hip[0][3] is weights


PAGED_CASES = (
    # block size, cache layout, ratio, on gfx1151, path taken
    (64, "NORMAL", 1, True, "triton"),  # block-flat: the local Triton kernel
    (64, None, 4, True, "triton"),  # C4A is block-flat by ratio
    (48, "NORMAL", 1, True, "eager"),  # page size not 64-aligned: torch ref
    (1, "NORMAL", 1, True, "fork"),  # single-token blocks stay where they were
    (64, "NORMAL", 1, False, "fork"),  # the gfx950/gfx942 gate stands
    (64, "SHUFFLE", 1, True, "fork"),  # 16x16 SHUFFLE tiles need AITER
)


@pytest.mark.parametrize(
    ("block_size", "cache_layout", "compress_ratio", "gfx1151", "taken"),
    PAGED_CASES,
)
def test_sparse_paged_mqa_logits_routes(
    monkeypatch, block_size, cache_layout, compress_ratio, gfx1151, taken
):
    """Block-flat FP8 caches (NORMAL, or C4A by ratio) take the local kernels on
    gfx1151; every other layout, page size or device keeps the fork's."""
    stub = _sparse_vllm(monkeypatch, gfx1151=gfx1151)
    ops._patch_sparse_indexer()
    q = torch.zeros(2, 1, 128, dtype=torch.uint8)
    kv_cache = torch.zeros(1, block_size, 1, 132, dtype=torch.uint8)
    weights = torch.zeros(2, 1, dtype=torch.float32)
    lens = torch.ones(2, dtype=torch.int32)
    blocks = torch.zeros(2, 1, dtype=torch.int32)
    schedule = torch.zeros(2, dtype=torch.int32)

    out = stub.mla.rocm_fp8_paged_mqa_logits(
        q,
        kv_cache,
        weights,
        lens,
        blocks,
        schedule,
        4096,
        compress_ratio=compress_ratio,
        cache_layout=cache_layout,
    )

    assert out == taken
    assert [len(stub.triton), len(stub.eager), len(stub.fork)] == [
        int(taken == "triton"),
        int(taken == "eager"),
        int(taken == "fork"),
    ]
    if taken == "fork":
        args, kwargs = stub.fork[0]
        assert args[5] is schedule and args[6] == 4096
        assert kwargs == {
            "compress_ratio": compress_ratio,
            "cache_layout": cache_layout,
            "dcp_world_size": 1,
        }
    else:
        args, kwargs = getattr(stub, taken)[0]
        assert args[0] is q and args[1] is kv_cache and args[3] is lens
        assert args[5] == 4096 and kwargs == {}


# -- the FP8 MQA logits -------------------------------------------------------


@pytest.fixture
def mqa_op(monkeypatch):
    """`torch.ops.strix.fp8_mqa_logits` as a recording stand-in (a void op)."""
    _define(
        "fp8_mqa_logits(Tensor(a!) out, Tensor q, Tensor k, Tensor k_scale, "
        "Tensor weights, Tensor cu_seqlen_ks, Tensor cu_seqlen_ke) -> ()"
    )
    op = _Recording(lambda *args: None)
    monkeypatch.setattr(torch.ops.strix, "fp8_mqa_logits", op, raising=False)
    return op


def _mqa_inputs(m=3, n=7, h=4, d=64):
    """A block-flat FP8 MQA logits window: q [m, h, d], k [n, d] e4m3, an
    [n, 1] fp32 scale, fp32 weights, int32 cu_seqlen bounds."""
    q = torch.randint(0, 256, (m, h, d), dtype=torch.uint8).view(torch.float8_e4m3fn)
    k = torch.randint(0, 256, (n, d), dtype=torch.uint8).view(torch.float8_e4m3fn)
    scale = torch.rand(n, 1)
    weights = torch.randn(m, h)
    ks = torch.zeros(m, dtype=torch.int32)
    ke = torch.arange(1, m + 1, dtype=torch.int32).clamp(max=n)
    return q, k, scale, weights, ks, ke


def _fake_cuda(monkeypatch):
    """The wrapper's `q.is_cuda` gate, answered True on CPU-only tensors."""
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))


def test_mqa_logits_fast_path(mqa_op, monkeypatch):
    """A supported window takes the strix op: every input made contiguous
    (already-contiguous ones passed as they are), the [n, 1] scale accepted,
    and the [m, n] fp32 out the wrapper allocated returned."""
    stub = _sparse_vllm(monkeypatch)
    _fake_cuda(monkeypatch)
    ops._patch_sparse_indexer()
    m, n, h, d = 3, 7, 4, 64
    _, k, scale, _, _, ke = _mqa_inputs(m, n, h, d)
    q = (
        torch.randint(0, 256, (m, 2 * h, d), dtype=torch.uint8)
        .view(torch.float8_e4m3fn)[:, ::2]
    )
    weights = torch.randn(h, m).T
    ks = torch.arange(2 * m, dtype=torch.int32)[::2]
    assert not q.is_contiguous() and not weights.is_contiguous()
    assert not ks.is_contiguous()

    out = stub.mla.rocm_fp8_mqa_logits(q, (k, scale), weights, ks, ke)

    assert stub.mqa_fork == [] and len(mqa_op.calls) == 1
    got = mqa_op.calls[0]
    assert got[0] is out and out.shape == (m, n) and out.dtype == torch.float32
    for arg in got[1:]:
        assert arg.is_contiguous()
    assert torch.equal(got[1].view(torch.uint8), q.contiguous().view(torch.uint8))
    # Already-contiguous tensors are handed over without a copy.
    assert got[2] is k and got[3] is scale and got[6] is ke
    assert torch.equal(got[4], weights.contiguous())
    assert torch.equal(got[5], ks.contiguous())


MQA_FALLBACK_CASES = (
    "q bf16",
    "k bf16",
    "scale bf16",
    "weights bf16",
    "ks int64",
    "ke int64",
    "q rank",
    "k rank",
    "weights rank",
    "ks rank",
    "ke rank",
    "row mismatch",
    "head mismatch",
    "head dim mismatch",
    "scale numel",
    "head dim % 8",
    "cpu",
    "elsewhere",
    "kv not a pair",
)


def _mqa_variant(case):
    """The supported window, perturbed by `case`."""
    q, k, scale, weights, ks, ke = _mqa_inputs()
    if case == "q bf16":
        q = torch.randn(*q.shape, dtype=torch.bfloat16)
    elif case == "k bf16":
        k = torch.randn(*k.shape, dtype=torch.bfloat16)
    elif case == "scale bf16":
        scale = scale.to(torch.bfloat16)
    elif case == "weights bf16":
        weights = weights.to(torch.bfloat16)
    elif case == "ks int64":
        ks = ks.to(torch.int64)
    elif case == "ke int64":
        ke = ke.to(torch.int64)
    elif case == "q rank":
        q = q[0]
    elif case == "k rank":
        k = k[0]
    elif case == "weights rank":
        weights = weights[0]
    elif case == "ks rank":
        ks = ks[None]
    elif case == "ke rank":
        ke = ke[None]
    elif case == "row mismatch":
        ks = ks[:-1]
    elif case == "head mismatch":
        weights = weights[:, :-1]
    elif case == "head dim mismatch":
        k = k[:, :-8]
    elif case == "scale numel":
        scale = scale[:-2]
    elif case == "head dim % 8":
        q, k = q[..., :60], k[:, :60]
    return q, k, scale, weights, ks, ke


@pytest.mark.parametrize("case", MQA_FALLBACK_CASES)
def test_mqa_logits_falls_back(mqa_op, monkeypatch, case):
    """Everything the gate rejects reaches the fork's own function with its
    arguments untouched: dtypes, ranks, mismatched shapes, a head_dim off the
    D % 8 contract, a CPU tensor, another device, and a kv that is not a
    (k, scale) pair."""
    stub = _sparse_vllm(monkeypatch)
    if case != "cpu":
        _fake_cuda(monkeypatch)
    if case == "elsewhere":
        stub.rocm.on_gfx1151 = lambda: False
    ops._patch_sparse_indexer()
    q, k, scale, weights, ks, ke = _mqa_variant(case)
    kv = k if case == "kv not a pair" else (k, scale)

    out = stub.mla.rocm_fp8_mqa_logits(q, kv, weights, ks, ke)

    assert mqa_op.calls == [] and len(stub.mqa_fork) == 1 and out == "fork_mqa"
    args, kwargs = stub.mqa_fork[0]
    assert args == (q, kv, weights, ks, ke) and kwargs == {}


def test_mqa_logits_patch_gates(mqa_op, monkeypatch):
    """STRIX_DISABLE=fp8_mqa_logits and a missing strix op keep the fork's
    function, and a second register() wraps neither twice."""
    stub = _sparse_vllm(monkeypatch)
    _fake_cuda(monkeypatch)
    orig = stub.mla.rocm_fp8_mqa_logits

    monkeypatch.setattr(ops, "disabled", lambda name: name == ops.MQA_LOGITS_NAME)
    ops._patch_sparse_indexer()
    assert stub.mla.rocm_fp8_mqa_logits is orig

    monkeypatch.setattr(ops, "disabled", lambda name: False)
    monkeypatch.setattr(ops, "_has_fp8_mqa_op", lambda: False)
    ops._patch_sparse_indexer()
    assert stub.mla.rocm_fp8_mqa_logits is orig

    monkeypatch.setattr(ops, "_has_fp8_mqa_op", lambda: True)
    ops._patch_sparse_indexer()
    wrapped = stub.mla.rocm_fp8_mqa_logits
    assert wrapped is not orig and getattr(wrapped, "_strix", False)
    ops._patch_sparse_indexer()
    assert stub.mla.rocm_fp8_mqa_logits is wrapped


# -- the sparse MQA decode ---------------------------------------------------


@pytest.fixture
def smqa_op(monkeypatch):
    """`torch.ops.strix.sparse_mqa_fp8` as a recording stand-in (a void op)."""
    _define(
        "sparse_mqa_fp8(Tensor(a!) out, Tensor(b!) max_logits, Tensor(c!) lse, "
        "Tensor q, Tensor kv, Tensor indices, Tensor? topk_length, "
        "float sm_scale, int num_splits, Tensor(d!)? ws_o, Tensor(e!)? ws_ml) "
        "-> ()"
    )
    op = _Recording(lambda *args: None)
    monkeypatch.setattr(torch.ops.strix, "sparse_mqa_fp8", op, raising=False)
    return op


def _smqa_modules(monkeypatch, orig):
    """The fork's `amd.sparse_mqa(_triton)`, `orig` bound by name in both:
    `sparse_mqa.py` imports the Triton function at module load."""
    amd = _amd_stub(monkeypatch)
    triton_mod = _submodule(monkeypatch, amd, "sparse_mqa_triton")
    sparse_mqa = _submodule(monkeypatch, amd, "sparse_mqa")
    triton_mod.triton_sparse_mqa_fp8_fwd = orig
    sparse_mqa.triton_sparse_mqa_fp8_fwd = orig
    return triton_mod, sparse_mqa


def _smqa_window(tokens=3, heads=7, topk=64, rows=32, seed=0):
    """A decode window the kernel takes: bf16 q over head_dim 256, fp8_ds_mla
    rows, int32 selections."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(tokens, heads, 256, dtype=torch.bfloat16, generator=g)
    kv = torch.randint(0, 256, (rows, 1, 528), dtype=torch.uint8, generator=g)
    indices = torch.randint(
        0, rows, (tokens, 1, topk), dtype=torch.int32, generator=g
    )
    return q, kv, indices


def _smqa_cus(monkeypatch, count):
    """The split heuristic's CU probe, answered `count` for any device, with
    the cache it fills emptied."""
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: types.SimpleNamespace(multi_processor_count=count),
        raising=False,
    )
    monkeypatch.setattr(ops, "_cu_counts", {})


def test_sparse_mqa_kernel_patches_both_modules(smqa_op, monkeypatch):
    """The wrapper lands on sparse_mqa_triton AND on sparse_mqa (the by-name
    import is what the backend calls), and a second register() re-points a
    stale by-name import at the wrapper without wrapping it twice."""
    _gfx1151(monkeypatch)
    triton_mod, sparse_mqa = _smqa_modules(monkeypatch, _fail)
    ops._patch_sparse_mqa_kernel()

    wrapped = triton_mod.triton_sparse_mqa_fp8_fwd
    assert wrapped is sparse_mqa.triton_sparse_mqa_fp8_fwd
    assert getattr(wrapped, "_strix", False)

    sparse_mqa.triton_sparse_mqa_fp8_fwd = _fail  # a stale by-name import
    ops._patch_sparse_mqa_kernel()
    assert triton_mod.triton_sparse_mqa_fp8_fwd is wrapped
    assert sparse_mqa.triton_sparse_mqa_fp8_fwd is wrapped


def test_sparse_mqa_kernel_dispatch(smqa_op, monkeypatch):
    """The fork's split heuristic from the device's CU count: 16 CUs, one
    token and 2048 keys split 16 with both fp32 workspaces; 64 keys stay at
    one split with none. An explicit num_splits, a caller's out and
    topk_length ride along, and an empty batch never reaches the op."""
    _gfx1151(monkeypatch)
    _fake_cuda(monkeypatch)
    _smqa_cus(monkeypatch, 16)
    triton_mod, _ = _smqa_modules(monkeypatch, _fail)
    ops._patch_sparse_mqa_kernel()
    fwd = triton_mod.triton_sparse_mqa_fp8_fwd

    q, kv, indices = _smqa_window(tokens=1, heads=16, topk=2048, rows=64)
    out, max_logits, lse = fwd(q, kv, indices, 0.125)

    assert len(smqa_op.calls) == 1
    got = smqa_op.calls[0]
    assert got[0] is out and out.shape == q.shape and out.dtype == torch.bfloat16
    assert got[1] is max_logits and got[2] is lse
    assert max_logits.shape == lse.shape == (1, 16)
    assert max_logits.dtype == lse.dtype == torch.float32
    assert (got[3], got[4], got[5]) == (q, kv, indices) and got[6] is None
    assert got[7] == 0.125 and got[8] == 16
    assert got[9].shape == (1, 16, 16, 256)
    assert got[10].shape == (1, 16, 16, 2)
    assert got[9].dtype == got[10].dtype == torch.float32

    # 64 keys: the topk term pins the target at 0, so one split, no workspace.
    smqa_op.calls.clear()
    q, kv, indices = _smqa_window(tokens=1, heads=16, topk=64, rows=64)
    out, _, _ = fwd(q, kv, indices, 0.125)
    got = smqa_op.calls[0]
    assert got[0] is out and got[8] == 1 and got[9] is None and got[10] is None

    # An explicit split count bypasses the heuristic.
    smqa_op.calls.clear()
    q, kv, indices = _smqa_window(tokens=1, heads=16, topk=64, rows=64)
    fwd(q, kv, indices, 0.125, num_splits=8)
    got = smqa_op.calls[0]
    assert got[8] == 8 and got[9].shape == (1, 16, 8, 256)
    assert got[10].shape == (1, 16, 8, 2)

    # A caller's out and a topk_length are handed to the op as they are.
    smqa_op.calls.clear()
    q, kv, indices = _smqa_window(tokens=2, heads=4, topk=32, rows=16)
    out = torch.empty_like(q)
    counts = torch.tensor([32, 5], dtype=torch.int32)
    ret = fwd(q, kv, indices, 0.125, topk_length=counts, out=out)
    got = smqa_op.calls[0]
    assert got[0] is out and ret[0] is out and got[6] is counts

    # An empty batch returns its empty outs without touching the op.
    smqa_op.calls.clear()
    q, kv, indices = _smqa_window(tokens=0, heads=16, topk=64, rows=32)
    out, max_logits, lse = fwd(q, kv, indices, 0.125)
    assert smqa_op.calls == []
    assert out.shape == (0, 16, 256) and max_logits.shape == (0, 16)


SMQA_FALLBACK_CASES = (
    "attn_sink",
    "elsewhere",
    "cpu",
    "q fp32",
    "kv bf16",
    "indices int64",
    "q rank",
    "kv width",
    "indices shape",
    "q last stride",
    "kv last stride",
    "indices last stride",
    "topk_length int64",
    "topk_length shape",
    "topk_length stride",
    "out dtype",
    "out shape",
    "out stride",
    "splits 3",
)


def _smqa_case(case):
    """A window the kernel takes, perturbed by `case`."""
    q, kv, indices = _smqa_window()
    kwargs = {}
    if case == "attn_sink":
        kwargs["attn_sink"] = torch.zeros(1)
    elif case == "q fp32":
        q = q.to(torch.float32)
    elif case == "kv bf16":
        kv = torch.zeros(32, 1, 528, dtype=torch.bfloat16)
    elif case == "indices int64":
        indices = indices.to(torch.int64)
    elif case == "q rank":
        q = q[0]
    elif case == "kv width":
        kv = torch.zeros(32, 1, 512, dtype=torch.uint8)
    elif case == "indices shape":
        indices = torch.zeros(3, 2, 64, dtype=torch.int32)
    elif case == "q last stride":
        q = torch.randn(3, 256, 7, dtype=torch.bfloat16).transpose(1, 2)
    elif case == "kv last stride":
        kv = torch.zeros(32, 1, 1056, dtype=torch.uint8)[:, :, ::2]
    elif case == "indices last stride":
        indices = torch.zeros(3, 1, 128, dtype=torch.int32)[:, :, ::2]
    elif case == "topk_length int64":
        kwargs["topk_length"] = torch.full((3,), 64, dtype=torch.int64)
    elif case == "topk_length shape":
        kwargs["topk_length"] = torch.full((4,), 64, dtype=torch.int32)
    elif case == "topk_length stride":
        kwargs["topk_length"] = torch.full((6,), 64, dtype=torch.int32)[::2]
    elif case == "out dtype":
        kwargs["out"] = torch.zeros(3, 7, 256, dtype=torch.float32)
    elif case == "out shape":
        kwargs["out"] = torch.zeros(3, 7, 128, dtype=torch.bfloat16)
    elif case == "out stride":
        kwargs["out"] = torch.zeros(3, 7, 512, dtype=torch.bfloat16)[:, :, ::2]
    elif case == "splits 3":
        kwargs["num_splits"] = 3
    return q, kv, indices, kwargs


@pytest.mark.parametrize("case", SMQA_FALLBACK_CASES)
def test_sparse_mqa_kernel_falls_back(smqa_op, monkeypatch, case):
    """Everything the gate rejects reaches the fork's function with its
    arguments untouched: an attention sink, another device, dtypes, ranks,
    shapes, strides, a bad topk_length / out, and a num_splits off the
    fork's own set."""
    rocm = _gfx1151(monkeypatch)
    if case != "cpu":
        _fake_cuda(monkeypatch)
    _smqa_cus(monkeypatch, 16)
    fell_back = []

    def orig(*args):
        fell_back.append(args)
        return ("fork",)

    triton_mod, _ = _smqa_modules(monkeypatch, orig)
    ops._patch_sparse_mqa_kernel()
    if case == "elsewhere":
        rocm.on_gfx1151 = lambda: False

    q, kv, indices, kwargs = _smqa_case(case)
    got = triton_mod.triton_sparse_mqa_fp8_fwd(q, kv, indices, 0.125, **kwargs)

    assert smqa_op.calls == [] and got == ("fork",) and len(fell_back) == 1
    assert fell_back[0] == (
        q,
        kv,
        indices,
        0.125,
        kwargs.get("attn_sink"),
        kwargs.get("topk_length"),
        kwargs.get("out"),
        kwargs.get("num_splits"),
    )


def test_sparse_mqa_kernel_patch_gates(smqa_op, monkeypatch):
    """STRIX_DISABLE=sparse_mqa_fp8 and a missing strix op keep the fork's
    function in both modules, and one register() is one wrapper."""
    _gfx1151(monkeypatch)

    def orig(*args):
        return ("fork",)

    triton_mod, sparse_mqa = _smqa_modules(monkeypatch, orig)

    monkeypatch.setattr(ops, "disabled", lambda name: name == ops.SPARSE_MQA_NAME)
    ops._patch_sparse_mqa_kernel()
    assert triton_mod.triton_sparse_mqa_fp8_fwd is orig
    assert sparse_mqa.triton_sparse_mqa_fp8_fwd is orig

    monkeypatch.setattr(ops, "disabled", lambda name: False)
    monkeypatch.setattr(ops, "_has_sparse_mqa_op", lambda: False)
    ops._patch_sparse_mqa_kernel()
    assert triton_mod.triton_sparse_mqa_fp8_fwd is orig
    assert sparse_mqa.triton_sparse_mqa_fp8_fwd is orig

    monkeypatch.setattr(ops, "_has_sparse_mqa_op", lambda: True)
    ops._patch_sparse_mqa_kernel()
    wrapped = triton_mod.triton_sparse_mqa_fp8_fwd
    assert wrapped is not orig and getattr(wrapped, "_strix", False)
    assert sparse_mqa.triton_sparse_mqa_fp8_fwd is wrapped
    ops._patch_sparse_mqa_kernel()
    assert triton_mod.triton_sparse_mqa_fp8_fwd is wrapped
    assert sparse_mqa.triton_sparse_mqa_fp8_fwd is wrapped


# -- the Gated DeltaProduct decode -------------------------------------------

HK, HV, UPDATES, DK, DV = 2, 8, 3, 128, 64

DECODE_CASES = (
    "zero tokens",
    "empty slots",
    "g bf16",
    "state fp16",
    "head k 64",
    "4 updates",
    "gqa",
    "q last stride",
    "state row stride",
    "state slot stride",
    "beta rank",
    "elsewhere",
)


def _decode_inputs(
    tokens=3,
    hk=HK,
    hv=HV,
    updates=UPDATES,
    state_dtype=torch.float32,
    slots=6,
    seed=0,
):
    """One ragged decode window: `tokens` rows over two requests."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(tokens, hk, DK, dtype=torch.bfloat16, generator=g)
    k = torch.randn(tokens, hk, updates, DK, dtype=torch.bfloat16, generator=g)
    v = torch.randn(tokens, hv, updates, DV, dtype=torch.bfloat16, generator=g)
    decay = torch.randn(tokens, hv, dtype=torch.float32, generator=g)
    beta = torch.rand(tokens, hv, updates, dtype=torch.float32, generator=g)
    state = torch.zeros(slots, hv, DV, DK, dtype=state_dtype)
    slots_in = torch.ones(2, updates, dtype=torch.int32)
    starts = torch.tensor([0, 1, tokens], dtype=torch.int32)
    return q, k, v, decay, beta, state, slots_in, starts


def _decode_variant(case):
    """The supported window, perturbed by `case`."""
    q, k, v, g, beta, state, slots, starts = _decode_inputs()
    if case == "zero tokens":
        q, k, v, g, beta = q[:0], k[:0], v[:0], g[:0], beta[:0]
    elif case == "empty slots":
        slots = slots[:0]
    elif case == "g bf16":
        g = g.to(torch.bfloat16)
    elif case == "state fp16":
        state = state.to(torch.float16)
    elif case == "head k 64":
        q = torch.randn(3, HK, 64, dtype=torch.bfloat16)
        k = torch.randn(3, HK, UPDATES, 64, dtype=torch.bfloat16)
        state = torch.zeros(6, HV, DV, 64)
    elif case == "4 updates":
        k = torch.randn(3, HK, 4, DK, dtype=torch.bfloat16)
        v = torch.randn(3, HV, 4, DV, dtype=torch.bfloat16)
        beta = torch.rand(3, HV, 4)
        slots = torch.ones(2, 4, dtype=torch.int32)
    elif case == "gqa":
        # 9 v heads over 2 k heads is not a whole GQA ratio.
        g = torch.randn(3, HV + 1, dtype=torch.float32)
    elif case == "q last stride":
        q = torch.randn(3, DK, HK, dtype=torch.bfloat16).transpose(1, 2)
    elif case == "state row stride":
        state = torch.zeros(6, HV, DV, DK * 2)[..., :DK]
    elif case == "state slot stride":
        flat = torch.zeros(6 * HV * DV * DK + 8)
        state = flat.as_strided(
            (6, HV, DV, DK), (HV * DV * DK + 1, DV * DK, DK, 1)
        )
    elif case == "beta rank":
        beta = torch.rand(3, HV, dtype=torch.float32)
    return q, k, v, g, beta, state, slots, starts


@pytest.fixture
def gdp_op(monkeypatch):
    """`torch.ops.strix.gdp_decode_bf16` as a recording stand-in (a void op)."""
    _define(
        "gdp_decode_bf16(Tensor(a!) out, Tensor q, Tensor k, Tensor v, "
        "Tensor g, Tensor beta, Tensor(b!) ssm_state, Tensor state_indices, "
        "Tensor query_start_loc, Tensor? num_accepted_tokens=None) -> ()"
    )
    op = _Recording(lambda *args: None)
    monkeypatch.setattr(torch.ops.strix, "gdp_decode_bf16", op, raising=False)
    return op


def _gdp_module(monkeypatch, orig):
    """`vllm.models.mistral.mistral5.amd.gdp` with a recording decode."""
    amd = _amd_stub(monkeypatch)
    monkeypatch.setitem(
        sys.modules,
        "vllm.logger",
        types.SimpleNamespace(
            init_logger=lambda *a: types.SimpleNamespace(
                info=lambda *x, **k: None, info_once=lambda *x, **k: None
            )
        ),
    )
    gdp = _submodule(monkeypatch, amd, "gdp")
    gdp.gated_delta_net_decode = orig
    gdp.MistralGDPAttention = types.SimpleNamespace(
        _decode=lambda self, *a, **k: None
    )
    return gdp


def test_gdp_decode_fast_path(gdp_op, monkeypatch):
    _gfx1151(monkeypatch)
    fell_back = []
    gdp = _gdp_module(monkeypatch, lambda *args: fell_back.append(args))
    ops._patch_gdp_decode()
    q, k, v, g, beta, state, slots, starts = _decode_inputs()

    out = gdp.gated_delta_net_decode(q, k, v, g, beta, state, slots, starts)

    assert fell_back == [] and len(gdp_op.calls) == 1
    got = gdp_op.calls[0]
    assert out.shape == (3, HV, DV) and out.dtype == torch.bfloat16
    assert got[0] is out
    assert (got[1], got[2], got[3]) == (q, k, v)
    # The kernel reads g / beta through their strides: no copies for them.
    assert got[4] is g and got[5] is beta and got[6] is state
    assert got[7] is slots and got[8] is starts and got[9] is None


def test_gdp_decode_index_layouts(gdp_op, monkeypatch):
    """int64 and non-unit-stride indices become the int32 layouts checked."""
    _gfx1151(monkeypatch)
    gdp = _gdp_module(monkeypatch, _fail)
    ops._patch_gdp_decode()
    q, k, v, g, beta, state, _, _ = _decode_inputs()
    slots = torch.tensor([[1, 2, 3, 9], [4, 5, 6, 9]], dtype=torch.int64)[:, ::2]
    starts = torch.arange(7, dtype=torch.int64)[::2]
    accepted = torch.tensor([2, 1], dtype=torch.int64)
    assert slots.stride(1) == 2 and not starts.is_contiguous()

    gdp.gated_delta_net_decode(q, k, v, g, beta, state, slots, starts, accepted)

    *_, got_slots, got_starts, got_accepted = gdp_op.calls[0]
    assert got_slots.dtype == torch.int32 and got_slots.stride(1) == 1
    assert torch.equal(got_slots, slots)
    assert got_starts.dtype == torch.int32 and got_starts.is_contiguous()
    assert torch.equal(got_starts, starts)
    assert got_accepted.dtype == torch.int32 and got_accepted.is_contiguous()
    assert torch.equal(got_accepted, accepted)


@pytest.mark.parametrize("case", DECODE_CASES)
def test_gdp_decode_falls_back(gdp_op, monkeypatch, case):
    rocm = _gfx1151(monkeypatch)
    fell_back = []

    def orig(*args):
        fell_back.append(args)
        return torch.zeros(0, dtype=torch.bfloat16)

    gdp = _gdp_module(monkeypatch, orig)
    ops._patch_gdp_decode()
    window = _decode_variant(case)
    if case == "elsewhere":
        rocm.on_gfx1151 = lambda: False

    out = gdp.gated_delta_net_decode(*window)

    assert len(fell_back) == 1 and gdp_op.calls == []
    assert out.shape == (0,)


def test_gdp_decode_patch_gates(gdp_op, monkeypatch):
    """STRIX_DISABLE=gdp_decode keeps the fork's, and one register() is one
    wrapper."""
    _gfx1151(monkeypatch)

    def orig(*args):
        return torch.zeros(0, dtype=torch.bfloat16)

    gdp = _gdp_module(monkeypatch, orig)
    monkeypatch.setattr(ops, "disabled", lambda name: name == ops.DECODE_NAME)
    ops._patch_gdp_decode()
    assert gdp.gated_delta_net_decode is orig

    monkeypatch.setattr(ops, "disabled", lambda name: False)
    ops._patch_gdp_decode()
    wrapped = gdp.gated_delta_net_decode
    assert wrapped is not orig and getattr(wrapped, "_strix", False)
    ops._patch_gdp_decode()
    assert gdp.gated_delta_net_decode is wrapped


def test_gdp_decode_patch_needs_the_op(monkeypatch):
    """Without `strix::gdp_decode_bf16` the fork's decode stays installed."""
    _gfx1151(monkeypatch)

    def orig(*args):
        return torch.zeros(0, dtype=torch.bfloat16)

    gdp = _gdp_module(monkeypatch, orig)
    monkeypatch.setattr(torch.ops, "strix", types.SimpleNamespace(), raising=False)
    ops._patch_gdp_decode()
    assert gdp.gated_delta_net_decode is orig


# -- the Gated DeltaProduct prefill and conv ----------------------------------

PHK, PHV, PUPDATES = 2, 8, 3


@pytest.fixture
def gdp_prefill_op(monkeypatch):
    """`torch.ops.strix.gdn_chunk_fwd_k128_v64_c64_bf16` as a recording
    stand-in (a void op): it fills the outputs with the flat step index."""
    _define(
        "gdn_chunk_fwd_k128_v64_c64_bf16(Tensor(a!) o, Tensor(b!) final_state, "
        "Tensor(c!) a, Tensor(d!) p, Tensor(e!) gc, Tensor q, Tensor k, "
        "Tensor v, Tensor g, Tensor beta, Tensor initial_state, "
        "Tensor cu_seqlens, Tensor chunk_offsets, int max_chunks, float scale, "
        "bool l2norm) -> ()"
    )

    def fill(
        o,
        final_state,
        a,
        p,
        gc,
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        cu,
        chunk_offsets,
        max_chunks,
        scale,
        l2norm,
    ):
        indices = torch.arange(o.size(0), dtype=torch.float32)
        o.copy_(indices[:, None, None].expand_as(o).to(o.dtype))
        final_state.copy_(initial_state)

    op = _Recording(fill)
    monkeypatch.setattr(
        torch.ops.strix, "gdn_chunk_fwd_k128_v64_c64_bf16", op, raising=False
    )
    monkeypatch.setattr(ops, "_has_gdp_prefill_u2_op", lambda: False)
    monkeypatch.setattr(ops, "_has_gdp_prefill_u3_op", lambda: False)
    return op


def _householder_steps(q, k, v, g, beta):
    """The fork's `_expand_householder_updates` stand-in: U flat rows per
    token, its q on the last, its log gate on the first."""
    steps = q.size(0) * k.size(2)
    flat_q = q.new_zeros(steps, *q.shape[1:])
    flat_q[k.size(2) - 1 :: k.size(2)] = q
    flat_g = g.new_zeros(steps, g.size(1))
    flat_g[0 :: k.size(2)] = g
    return (
        flat_q.unsqueeze(0),
        k.transpose(1, 2).reshape(steps, k.size(1), k.size(3)).unsqueeze(0),
        v.transpose(1, 2).reshape(steps, v.size(1), v.size(3)).unsqueeze(0),
        flat_g.unsqueeze(0),
        beta.transpose(1, 2).flatten(0, 1).unsqueeze(0),
    )


def _gdp_prefill_module(monkeypatch, orig):
    """`...amd.gdp` with `gated_delta_net_prefill` = `orig` and the fork's
    Householder expansion as a stand-in of the same shapes."""
    gdp = _gdp_module(monkeypatch, _fail)
    gdp.gated_delta_net_prefill = orig
    gdp._expand_householder_updates = _householder_steps
    return gdp


def _prefill_inputs(
    tokens=5,
    hk=PHK,
    hv=PHV,
    updates=PUPDATES,
    state_dtype=torch.float32,
    starts=(0, 2, 5),
    seed=0,
):
    """One packed prefill window: q [T, Hk, 128], k / v / beta with U, over
    two requests, and the [seq, Hv, 64, 128] state."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(tokens, hk, 128, dtype=torch.bfloat16, generator=g)
    k = torch.randn(tokens, hk, updates, 128, dtype=torch.bfloat16, generator=g)
    v = torch.randn(tokens, hv, updates, 64, dtype=torch.bfloat16, generator=g)
    decay = torch.randn(tokens, hv, dtype=torch.float32, generator=g)
    beta = torch.rand(tokens, hv, updates, dtype=torch.float32, generator=g)
    state = (0.1 * torch.randn(len(starts) - 1, hv, 64, 128, generator=g)).to(
        state_dtype
    )
    return q, k, v, decay, beta, state, torch.tensor(list(starts), dtype=torch.int32)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("updates", [1, 3])
def test_gdp_prefill_fast_path(gdp_prefill_op, monkeypatch, updates, state_dtype):
    """`gated_delta_net_prefill` walks the expanded steps as one chunked scan:
    U rows per token, the varlen metadata over those rows, the wrapper's own
    workspaces, in-kernel l2 norm, and the last update's row as the token's
    output (with the final state widened to fp32 for the cache row)."""
    _gfx1151(monkeypatch)
    _fake_cuda(monkeypatch)
    fell_back = []
    gdp = _gdp_prefill_module(monkeypatch, lambda *args: fell_back.append(args))
    ops._patch_gdp_prefill()
    q, k, v, g, beta, state, cu = _prefill_inputs(
        updates=updates, state_dtype=state_dtype
    )
    tokens, hv = q.size(0), v.size(1)
    steps = tokens * updates

    out, final = gdp.gated_delta_net_prefill(q, k, v, g, beta, state, cu)

    assert fell_back == [] and len(gdp_prefill_op.calls) == 1
    (
        o,
        final_state,
        a,
        p,
        gc,
        q_e,
        k_e,
        v_e,
        g_e,
        beta_e,
        state_in,
        cu_e,
        chunk_off,
        max_chunks,
        scale,
        l2norm,
    ) = gdp_prefill_op.calls[0]
    # U flat rows per token: q and the log gate land where the expansion puts
    # them, and k / v / beta are that token's updates in order.
    assert o.shape == (steps, hv, 64) and o.dtype == torch.bfloat16
    assert torch.equal(
        q_e.view(tokens, updates, q.size(1), 128)[:, -1], q
    ) and not q_e.view(tokens, updates, q.size(1), 128)[:, : updates - 1].any()
    gates = g_e.view(tokens, updates, hv)
    assert torch.equal(gates[:, 0], g) and not gates[:, 1:].any()
    assert torch.equal(k_e, k.transpose(1, 2).reshape(steps, k.size(1), 128))
    assert torch.equal(v_e, v.transpose(1, 2).reshape(steps, hv, 64))
    assert torch.equal(beta_e, beta.transpose(1, 2).flatten(0, 1))
    # The token's output is its last update's row.
    assert out.shape == (tokens, hv, 64) and out.dtype == torch.bfloat16
    assert torch.equal(
        out.view(tokens, hv * 64)[:, 0],
        torch.arange(steps)[updates - 1 :: updates].to(out.dtype),
    )
    assert torch.equal(
        out.view(tokens, hv * 64),
        out.view(tokens, hv * 64)[:, :1].expand(tokens, hv * 64),
    )
    # Varlen metadata over the steps, all on GPU and contiguous.
    assert torch.equal(cu_e, cu * updates) and cu_e.dtype == torch.int32
    assert torch.equal(chunk_off, torch.tensor([0, 1, 2], dtype=torch.int32))
    assert cu_e.is_contiguous() and chunk_off.is_contiguous()
    assert max_chunks == (steps + 63) // 64 + cu.numel() - 1
    assert a.shape == (max_chunks, hv, 64, 64) and p.shape == a.shape
    assert a.dtype == p.dtype == torch.bfloat16
    assert gc.shape == (max_chunks, hv, 64) and gc.dtype == torch.float32
    assert scale == 128.0 ** -0.5 and l2norm is True
    assert torch.equal(state_in, state)
    # The kernel's own buffer keeps the cache dtype; the wrapper hands back fp32.
    assert final_state.dtype == state.dtype
    assert final.dtype == torch.float32 and final.shape == state.shape
    assert torch.equal(final, state.float())


def test_gdp_prefill_empty_window(gdp_prefill_op, monkeypatch):
    """No tokens finishes like the fork's own early return: an empty output
    and the fp32 state, without expanding or launching anything."""
    _gfx1151(monkeypatch)
    _fake_cuda(monkeypatch)
    gdp = _gdp_prefill_module(monkeypatch, _fail)
    gdp._expand_householder_updates = _fail  # never reached
    ops._patch_gdp_prefill()
    q, k, v, g, beta, state, cu = _prefill_inputs(tokens=0, starts=(0, 0, 0))
    assert q.size(0) == 0

    out, final = gdp.gated_delta_net_prefill(q, k, v, g, beta, state, cu)

    assert gdp_prefill_op.calls == []
    assert out.shape == (0, PHV, 64) and out.dtype == torch.bfloat16
    assert final.dtype == torch.float32 and torch.equal(final, state)


PREFILL_FALLBACK_CASES = (
    "elsewhere",
    "cpu",
    "q fp32",
    "g bf16",
    "state fp16",
    "cu int64",
    "beta rank",
    "head v dim",
    "update count",
    "gqa",
    "initial state",
)


def _prefill_variant(case):
    """A window the kernel takes, perturbed by `case`."""
    q, k, v, g, beta, state, cu = _prefill_inputs()
    if case == "q fp32":
        q = q.float()
    elif case == "g bf16":
        g = g.to(torch.bfloat16)
    elif case == "state fp16":
        state = state.to(torch.float16)
    elif case == "cu int64":
        cu = cu.to(torch.int64)
    elif case == "beta rank":
        beta = beta[:, :, 0]
    elif case == "head v dim":
        v = torch.randn(5, PHV, PUPDATES, 128, dtype=torch.bfloat16)
    elif case == "update count":
        v = torch.randn(5, PHV, PUPDATES - 1, 64, dtype=torch.bfloat16)
    elif case == "gqa":
        g = torch.randn(5, PHV + 1, dtype=torch.float32)
        beta = torch.rand(5, PHV + 1, PUPDATES, dtype=torch.float32)
    elif case == "initial state":
        state = torch.zeros(3, PHV, 64, 128, dtype=torch.float32)
    return q, k, v, g, beta, state, cu


@pytest.mark.parametrize("case", PREFILL_FALLBACK_CASES)
def test_gdp_prefill_falls_back(gdp_prefill_op, monkeypatch, case):
    """Everything the gate rejects reaches the fork's prefill with its
    arguments untouched: another device, CPU tensors, dtypes, ranks, a head_v
    off 64, an update count k and v disagree on, a GQA ratio that is not
    whole, and an initial_state of another size."""
    rocm = _gfx1151(monkeypatch)
    if case != "cpu":
        _fake_cuda(monkeypatch)
    fell_back = []

    def orig(*args):
        fell_back.append(args)
        return "fork"

    gdp = _gdp_prefill_module(monkeypatch, orig)
    ops._patch_gdp_prefill()
    window = _prefill_variant(case)
    if case == "elsewhere":
        rocm.on_gfx1151 = lambda: False

    got = gdp.gated_delta_net_prefill(*window)

    assert got == "fork" and gdp_prefill_op.calls == [] and len(fell_back) == 1
    assert fell_back[0] == window


def test_gdp_prefill_patch_gates(gdp_prefill_op, monkeypatch):
    """STRIX_DISABLE=gdp_prefill and a missing kernel keep the fork's prefill,
    and one register() is one wrapper."""
    _gfx1151(monkeypatch)

    def orig(*args):
        return "fork"

    gdp = _gdp_prefill_module(monkeypatch, orig)
    monkeypatch.setattr(ops, "disabled", lambda name: name == ops.PREFILL_NAME)
    ops._patch_gdp_prefill()
    assert gdp.gated_delta_net_prefill is orig

    monkeypatch.setattr(ops, "disabled", lambda name: False)
    monkeypatch.setattr(ops, "_has_gdp_prefill_op", lambda: False)
    ops._patch_gdp_prefill()
    assert gdp.gated_delta_net_prefill is orig

    monkeypatch.setattr(ops, "_has_gdp_prefill_op", lambda: True)
    ops._patch_gdp_prefill()
    wrapped = gdp.gated_delta_net_prefill
    assert wrapped is not orig and getattr(wrapped, "_strix", False)
    ops._patch_gdp_prefill()
    assert gdp.gated_delta_net_prefill is wrapped


def test_gdp_conv_takes_the_gdn_wrapper(monkeypatch):
    """`gdp.causal_conv1d_fn` is the varlen width-4 conv the Qwen GDN layers
    call, so the plugin's conv wrapper lands on it - a drop-in that keeps the
    fork's function for every geometry it does not take."""
    _gfx1151(monkeypatch)
    fell_back = []

    def orig(*args):
        fell_back.append(args)
        return "fork"

    gdp = _gdp_module(monkeypatch, _fail)
    gdp.causal_conv1d_fn = orig

    ops._patch_gdp_conv()

    wrapped = gdp.causal_conv1d_fn
    assert wrapped is not orig and getattr(wrapped, "strix_wrapped", False)
    # An fp32 window is off-geometry: the fork's conv answers.
    x = torch.zeros(8, 16, dtype=torch.float32)
    weight = torch.zeros(8, 4)
    starts = torch.tensor([0, 8], dtype=torch.int32)
    assert wrapped(x, weight, None, None, starts) == "fork"
    assert len(fell_back) == 1 and fell_back[0][0] is x
    # A second register() keeps the one wrapper.
    ops._patch_gdp_conv()
    assert gdp.causal_conv1d_fn is wrapped


def test_gdp_conv_patch_gates(monkeypatch):
    """STRIX_DISABLE=gdn_conv keeps the fork's conv."""
    _gfx1151(monkeypatch)

    def orig(*args):
        return "fork"

    gdp = _gdp_module(monkeypatch, _fail)
    gdp.causal_conv1d_fn = orig
    monkeypatch.setattr(ops, "disabled", lambda name: name == "gdn_conv")

    ops._patch_gdp_conv()

    assert gdp.causal_conv1d_fn is orig


# -- the GDP gates ------------------------------------------------------------

HVG, HG = 4, 3


@pytest.fixture
def gates_op(monkeypatch):
    """`torch.ops.strix.gdp_gates` as a recording stand-in (two outputs)."""
    _define(
        "gdp_gates(Tensor gate_logits, Tensor a_log, Tensor dt_bias, "
        "int num_v_heads, int num_householder, "
        "float? decay_lower_bound=None) -> (Tensor, Tensor)"
    )
    op = _Recording(
        lambda logits, a_log, dt_bias, hv, h, lower_bound=None: (
            torch.zeros(logits.tokens, hv),
            torch.zeros(logits.tokens, hv, h),
        )
    )
    monkeypatch.setattr(torch.ops.strix, "gdp_gates", op, raising=False)
    return op


class _GateLogits:
    """The packed gate logits as `_gates` reads them: properties only."""

    def __init__(self, tokens=5, cuda=True, dim=2, stride=1, dtype=None):
        self.tokens = tokens
        self.is_cuda = cuda
        self.dtype = torch.bfloat16 if dtype is None else dtype
        self._dim, self._stride = dim, stride

    def dim(self):
        return self._dim

    def stride(self, dim):
        return self._stride


def _gates_module(monkeypatch, original):
    """`...amd.gdp` with a stand-in MistralGDPAttention carrying `original`."""
    amd = _amd_stub(monkeypatch)
    gdp = _submodule(monkeypatch, amd, "gdp")

    class MistralGDPAttention:
        _gates = original

    gdp.MistralGDPAttention = MistralGDPAttention
    return gdp


def _layer(cls, lower_bound=-2.5, **members):
    """A layer with the A_log / dt_bias properties `_gates` checks."""
    layer = cls()
    layer.local_v_heads, layer.num_householder = HVG, HG
    layer.decay_lower_bound = lower_bound
    layer.A_log = types.SimpleNamespace(
        is_cuda=members.get("a_cuda", True),
        dtype=members.get("a_dtype", torch.float32),
    )
    layer.dt_bias = types.SimpleNamespace(
        is_cuda=members.get("dt_cuda", True),
        dtype=members.get("dt_dtype", torch.float32),
    )
    return layer


def test_gdp_gates_fast_path(gates_op, monkeypatch):
    """The layer's own parameters go to the kernel, with the lower bound."""
    gdp = _gates_module(monkeypatch, _fail)
    ops._patch_gdp_gates()
    layer = _layer(gdp.MistralGDPAttention, dt_dtype=torch.bfloat16)
    logits = _GateLogits()

    g, beta = layer._gates(logits)

    assert len(gates_op.calls) == 1
    assert gates_op.calls[0] == (
        logits,
        layer.A_log,
        layer.dt_bias,
        HVG,
        HG,
        -2.5,
    )
    assert g.shape == (5, HVG) and beta.shape == (5, HVG, HG)


def test_gdp_gates_without_lower_bound(gates_op, monkeypatch):
    """A layer with no decay bound passes None through: the kernel clamps not."""
    gdp = _gates_module(monkeypatch, _fail)
    ops._patch_gdp_gates()
    layer = _layer(gdp.MistralGDPAttention, lower_bound=None)

    layer._gates(_GateLogits())

    assert gates_op.calls[0][-1] is None


GATE_CASES = [
    {"logits": {"cuda": False}},
    {"logits": {"dim": 3}},
    {"logits": {"stride": 2}},
    {"logits": {"dtype": torch.float64}},
    {"layer": {"a_cuda": False}},
    {"layer": {"dt_cuda": False}},
    {"layer": {"a_dtype": torch.float64}},
]


@pytest.mark.parametrize("case", GATE_CASES)
def test_gdp_gates_falls_back(gates_op, monkeypatch, case):
    """Off-property gate logits or parameters keep the fork's `_gates`."""
    fell_back = []

    def orig(self, gate_logits):
        fell_back.append(gate_logits)
        return "fork"

    gdp = _gates_module(monkeypatch, orig)
    ops._patch_gdp_gates()
    logits = _GateLogits(**case.get("logits", {}))
    layer = _layer(gdp.MistralGDPAttention, **case.get("layer", {}))

    assert layer._gates(logits) == "fork"

    assert gates_op.calls == [] and fell_back == [logits]


def test_gdp_gates_patch_gates(gates_op, monkeypatch):
    """STRIX_DISABLE=gdp_gates keeps the fork's `_gates`, and one register() is
    one wrapper."""
    def orig(self, gate_logits):
        return "fork"

    gdp = _gates_module(monkeypatch, orig)
    monkeypatch.setattr(ops, "disabled", lambda name: name == ops.GATES_NAME)

    ops._patch_gdp_gates()

    assert gdp.MistralGDPAttention._gates is orig

    monkeypatch.setattr(ops, "disabled", lambda name: False)
    ops._patch_gdp_gates()
    wrapped = gdp.MistralGDPAttention._gates
    assert wrapped is not orig and getattr(wrapped, "_strix", False)
    ops._patch_gdp_gates()
    assert gdp.MistralGDPAttention._gates is wrapped


def test_gdp_gates_patch_needs_the_op(monkeypatch):
    """Without `strix::gdp_gates` the fork's `_gates` stays installed."""
    def orig(self, gate_logits):
        return "fork"

    gdp = _gates_module(monkeypatch, orig)
    monkeypatch.setattr(torch.ops, "strix", types.SimpleNamespace(), raising=False)

    ops._patch_gdp_gates()

    assert gdp.MistralGDPAttention._gates is orig


def test_register_patches_the_image_and_decode(monkeypatch):
    """All of these run on gfx1151 before the expert gate can return."""
    _gfx1151(monkeypatch)
    ran = []
    for name in (
        "_patch_mistral_image",
        "_patch_verify_device",
        "_patch_sparse_mqa_backend",
        "_patch_sparse_mqa_impl",
        "_patch_sparse_mqa_kernel",
        "_patch_sparse_indexer",
        "_patch_gdp_decode",
        "_patch_gdp_prefill",
        "_patch_gdp_gates",
        "_patch_gdp_conv",
        "_patch_router_gate",
        "_patch_sigmoid_routing",
        "_patch_wide_residual",
        "_patch_clamped_relu2",
        "_patch_experts",
    ):
        monkeypatch.setattr(
            ops, name, lambda name=name: ran.append(name), raising=False
        )
    from strix_vllm.models.mistral5 import abliteration as m5_abliteration
    from strix_vllm.models.mistral5 import overlay as m5_overlay

    monkeypatch.setattr(m5_abliteration, "register", lambda: None)
    monkeypatch.setattr(m5_overlay, "register", lambda: None)
    monkeypatch.setattr(ops, "disabled", lambda name: name == ops.EXPERTS_NAME)

    ops.register()

    assert ran == [
        "_patch_mistral_image",
        "_patch_verify_device",
        "_patch_sparse_mqa_backend",
        "_patch_sparse_mqa_impl",
        "_patch_sparse_mqa_kernel",
        "_patch_sparse_indexer",
        "_patch_gdp_decode",
        "_patch_gdp_prefill",
        "_patch_gdp_gates",
        "_patch_gdp_conv",
        "_patch_router_gate",
        "_patch_sigmoid_routing",
        "_patch_wide_residual",
        "_patch_clamped_relu2",
    ]


# -- the OpenCV-less image processor -----------------------------------------

IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


def _mistral_common(monkeypatch, opencv):
    """`mistral_common` stand-ins: the image processor and the cv2 probe.

    Its `transform_image` asserts OpenCV, as the real one does.
    """
    np = pytest.importorskip("numpy")

    def cv2_transform_image(image, new_size):
        raise ImportError("opencv is not installed")

    def normalize(np_image, mean, std):
        out = np.divide(np_image, np.float32(255.0), dtype=np_image.dtype)
        out -= np.asarray(mean, dtype=out.dtype)
        out /= np.asarray(std, dtype=out.dtype)
        return out.transpose(2, 0, 1)

    modules = {
        "mistral_common": {},
        "mistral_common.imports": {"is_opencv_installed": lambda: opencv},
        "mistral_common.tokens": {},
        "mistral_common.tokens.tokenizers": {},
        "mistral_common.tokens.tokenizers.image": {
            "transform_image": cv2_transform_image,
            "normalize": normalize,
            "_convert_to_rgb": lambda image: image,
            "DATASET_MEAN": IMAGE_MEAN,
            "DATASET_STD": IMAGE_STD,
        },
    }
    linked = {}
    for name, members in modules.items():
        module = types.ModuleType(name)
        module.__path__ = []
        module.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            parent, _, child = name.rpartition(".")
            monkeypatch.setattr(linked[parent], child, module, raising=False)
        linked[name] = module
    return linked["mistral_common.tokens.tokenizers.image"]


def test_image_patch_replaces_missing_opencv(monkeypatch):
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    processor = _mistral_common(monkeypatch, opencv=False)
    original = processor.transform_image

    ops._patch_mistral_image()

    patched = processor.transform_image
    assert patched is not original and getattr(patched, "_strix", False)
    image = Image.fromarray(
        np.random.default_rng(0).integers(0, 256, (37, 53, 3), dtype=np.uint8)
    )
    got = patched(image, (24, 16))
    assert got.dtype == np.float32 and got.shape == (3, 16, 24)
    resized = np.array(image.resize((24, 16), Image.Resampling.BICUBIC), np.float32)
    expected = (resized / np.float32(255.0) - np.asarray(IMAGE_MEAN, np.float32)) / (
        np.asarray(IMAGE_STD, np.float32)
    )
    np.testing.assert_allclose(got, expected.transpose(2, 0, 1), rtol=1e-6, atol=1e-6)

    # A second register() keeps the one wrapper.
    ops._patch_mistral_image()
    assert processor.transform_image is patched


def test_image_patch_leaves_cv2_alone(monkeypatch):
    """With OpenCV installed the processor keeps its own transform."""
    pytest.importorskip("numpy")
    processor = _mistral_common(monkeypatch, opencv=True)
    original = processor.transform_image

    ops._patch_mistral_image()

    assert processor.transform_image is original


def test_wrap_fused_norm_w_hip_and_fallback(monkeypatch, strix_ops, vllm_stub):
    """_wrap_fused honors norm_w/norm_eps on both wrapped and fallback paths."""
    _gfx1151(monkeypatch)
    tokens, hidden, inter, topk = 4, HIDDEN, INTER, 2
    eps = 1e-5
    w1, s1, w2, s2 = _weights(hidden=hidden, inter=inter)
    x, ids, weights = _routing(tokens, hidden)
    norm_w = torch.randn((hidden,), dtype=torch.bfloat16)

    def orig_ref(x_, w1_, s1_, w2_, s2_, ids_, weights_, clamp_):
        return x_ * 0.5

    wrapped = ops._wrap_fused(orig_ref)

    # Wrapped path (uses strix_ops stub; CPU tensors exercise post-sum norm fallback)
    got_base = wrapped(x, w1, s1, w2, s2, ids, weights, 4.0)
    got_norm = wrapped(x, w1, s1, w2, s2, ids, weights, 4.0, norm_w=norm_w, norm_eps=eps)
    want_norm = ops._apply_rmsnorm_ref(got_base, norm_w, eps)
    torch.testing.assert_close(got_norm, want_norm, atol=2e-2, rtol=2e-2)

    # Fallback path (non-gfx1151)
    rocm = sys.modules["vllm.platforms.rocm"]
    monkeypatch.setattr(rocm, "on_gfx1151", lambda: False)
    got_fb = wrapped(x, w1, s1, w2, s2, ids, weights, 4.0, norm_w=norm_w, norm_eps=eps)
    want_fb = ops._apply_rmsnorm_ref(x * 0.5, norm_w, eps)
    torch.testing.assert_close(got_fb, want_fb, atol=1e-3, rtol=1e-3)
