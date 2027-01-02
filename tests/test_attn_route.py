# SPDX-License-Identifier: GPL-3.0-only
"""Which attention kernel each recipe's batches run. No GPU or vLLM needed.

python/strix_vllm/attn.py imports only torch and strix_vllm.disabled at module
scope. It reads the kernel table through `import strix`, which loads the
compiled _C.so; the table's data source (csrc/registry/kernels.py) does not
need it, so the tests load that file on its own and stand it in for `strix`.
"""

import importlib.util
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from strix_vllm import attn

RECIPES = Path(__file__).parents[1] / "docker" / "recipes"


def _load_registry():
    path = Path(__file__).parents[1] / "csrc" / "registry" / "kernels.py"
    spec = importlib.util.spec_from_file_location("_route_registry", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses looks its module up there
    spec.loader.exec_module(module)
    return module


registry = _load_registry()


@pytest.fixture(autouse=True)
def table(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "strix", SimpleNamespace(geometries=registry.geometries)
    )
    monkeypatch.delenv("STRIX_DISABLE", raising=False)


@pytest.fixture
def rows_off(monkeypatch):
    """The decode and verify launches as without strix.attn_rows, which takes
    the int8 batches of some geometries before them."""
    monkeypatch.setattr(attn, "ROWS_QUERIES", {})


# layer -> (query heads, KV heads, head dim, window_left, sinks)
LAYERS = {
    "gemma-26b-full": (16, 2, 512, -1, False),
    "gemma-26b-sliding": (16, 8, 256, 1023, False),
    "gemma-31b-full": (32, 4, 512, -1, False),
    "gemma-31b-sliding": (32, 16, 256, 1023, False),
    "muse-full": (32, 2, 128, -1, False),
    "muse-sliding": (32, 2, 128, 2047, False),
    "nemotron-cascade-3": (32, 2, 128, -1, False),
    "flint-full": (32, 4, 128, -1, True),
    "flint-sliding": (32, 4, 128, 512, True),
    "qwen3.6-35b": (16, 2, 256, -1, False),
    "qwen3.8-27b": (24, 4, 256, -1, False),
    "lfm2.5": (32, 8, 64, -1, False),
}

# The drafts' own attention (window 2047); their queries are one block
# (draft tokens + 1), never a prompt. run() routes them causal (Muse, gemma
# window layers); test_draft_attention covers the non-causal ones (Qwen / Flint
# DFlash 2, gemma's full layer, LFM's DSpark).
DRAFTS = {
    "dflash-draft": (32, 8, 128, 2047, False),
    "gemma-31b-draft": (64, 8, 128, 2047, False),
}

# recipe -> its attention layers
MODELS = {
    ("gemma-26b-full", "gemma-26b-sliding"): (
        "gemma-4-26b",
        "gemma-4-26b-fp8",
        "gemma-4-26b-gsq",
    ),
    ("gemma-31b-full", "gemma-31b-sliding"): (
        "gemma-4-31b-df",
        "gemma-4-31b-fp8-df",
        "gemma-4-31b-gsq-df",
        "gemma-4-31b-strix-mix-df",
    ),
    ("muse-full", "muse-sliding"): (
        "glimmer-1.5-df2",
        "glimmer-1.5-int4-df2",
        "glimmer-1.5-strix-w5-df2",
        "glimmer-1.5-gsq-df2",
    ),
    ("flint-full", "flint-sliding"): ("flint-1.1-gsq-df2",),
    ("qwen3.6-35b",): (
        "qwen3.6-35b-df2",
        "qwen3.6-35b-fp8-df2",
        "qwen3.6-35b-gsq-df2",
        "qwen3.6-35b-strix-mix-df2",
        "minicpm-4.7-35b-fp8-ds",
        "minicpm-4.7-35b-gsq-ds",
        "minicpm-4.7-35b-strix-mix-ds",
    ),
    ("qwen3.8-27b",): (
        "qwen3.8-27b-df2",
        "qwen3.8-27b-fp8-df2",
        "qwen3.8-27b-gsq-df2",
        "qwen3.8-27b-strix-mix-df2",
        "qwen3.8-27b-strix-w5-df2",
    ),
    ("lfm2.5",): (
        "lfm2.5-24b",
        "lfm2.5-24b-fp8-ds",
        "lfm2.5-24b-gsq-ds",
    ),
    ("nemotron-cascade-3",): ("cascade-3-30b",),
}
RECIPE_LAYERS = {r: layers for layers, rs in MODELS.items() for r in rs}

# Recipes whose attention does not go through attn.py: fp8 KV (no strix kernel
# takes it), bf16 KV (`qwen3-embedding-4b`), the qwen4_exp QSA layers
# (Flash-Next, Qwen4-35B-A3B: sparse attention through
# strix_vllm/models/qwen4/exp.py), Inkling 2's own attention, Raon-1-mini (MLA
# layers on vLLM's MLA backends, prefill on mla_prefill_bf16 through
# strix_vllm/models/raon1/prefill.py; RDA layers keep a recurrent state, no KV;
# its DFlash 2 draft's attention runs on ROCM_ATTN), and
# `bolt-e4b` / `bolt-e4b-gsq-w8`, whose Gemma-4-E4B layers (head
# dims and GQA this table has no route entry for) are not measured here.
OTHER_RECIPES = {
    "flashnext-gsq-df2",
    "flashnext-strix-mix-df2",
    "qwen4-35b",
    "qwen4-35b-fp8",
    "qwen4-35b-gsq",
    "qwen4-35b-strix-mix",
    "qwen4-35b-strix-w8",
    "qwen4-35b-strix-w4",
    "agent-venus-35b-gsq",
    "agent-venus-35b-strix-mix",
    "agent-venus-125b-gsq",
    "agent-venus-125b-strix-mix",
    "thinkingcap-35b-gsq",
    "inkling-2-mini-df2",
    "raon-1-mini-df2",
    "raon-1-mini-gsq-df2",
    "bolt-e4b",
    "bolt-e4b-gsq-w8",
    "nemochonk-95b",
    "nemochonk-95b-strix-w5",
    "qwen3-embedding-4b",
}

BATCHES = (1, 2, 4, 8)

# layer -> the kernel of a one-query batch at b1/b2/b4/b8 (no draft model), of
# a verify batch at the recipe's draft length, and of a full prefill chunk.
D, V, P, T, R = "decode", "verify", "prefill", "triton", "rows"
ROUTES = {
    "gemma-26b-full": ((R, R, R, R), R, P),
    "gemma-26b-sliding": ((D, D, D, D), V, P),
    "gemma-31b-full": ((R, R, R, R), R, P),
    "gemma-31b-sliding": ((D, D, D, D), V, P),
    "muse-full": ((D, D, D, D), V, P),
    "muse-sliding": ((D, D, D, D), V, P),
    "flint-full": ((D, D, D, D), V, P),
    "flint-sliding": ((D, D, D, D), V, P),
    "qwen3.6-35b": ((D, D, D, D), R, P),
    "qwen3.8-27b": ((D, D, D, D), V, P),
    "lfm2.5": ((D, D, D, D), V, P),
    # Cascade-3 does not draft in its base recipe: one query uses decode.
    "nemotron-cascade-3": ((D, D, D, D), D, P),
}

# Kernels (kernel, head dim, GQA, KV dtype) that no recipe's steady state runs: full
# prefill chunks, and decode steps at the recipe's draft length. A batch with a
# single query (a prompt's last chunk, a request's last token) still reaches
# the int8 decode rows.
BF16_KV = "every recipe serves int8 KV"
DRAFTED = "every recipe on this geometry drafts, so no step has one query"
NO_CALLER = "attn.py never calls it"
NO_PROMPT = "a draft has no prompt pass and no single-query step"
ROWS = "strix.attn_rows takes these int8 batches"
LONG_DRAFT = "the 27B drafts 7 tokens: 8 rows, past attn_rows' range"
OTHER_RECIPE = "nemotron-3.5-bolt-e4b (not in RECIPE_LAYERS) or draft decode"
UNREACHED = {
    (P, 128, 4, "bf16"): BF16_KV,
    (P, 128, 4, "int8"): NO_PROMPT,
    (V, 128, 4, "bf16"): BF16_KV,
    (D, 128, 4, "bf16"): OTHER_RECIPE,
    (D, 128, 4, "int8"): OTHER_RECIPE,
    (P, 256, 4, "bf16"): BF16_KV,
    (P, 256, 4, "int8"): OTHER_RECIPE,
    (V, 256, 4, "bf16"): BF16_KV,
    (V, 256, 4, "int8"): OTHER_RECIPE,
    (D, 256, 4, "bf16"): BF16_KV,
    (D, 256, 4, "int8"): OTHER_RECIPE,
    (P, 512, 4, "bf16"): BF16_KV,
    (P, 512, 4, "int8"): OTHER_RECIPE,
    (V, 512, 4, "bf16"): BF16_KV,
    (V, 512, 4, "int8"): OTHER_RECIPE,
    (D, 512, 4, "bf16"): BF16_KV,
    (D, 512, 4, "int8"): OTHER_RECIPE,
    (P, 64, 4, "bf16"): BF16_KV,
    (P, 128, 8, "bf16"): BF16_KV,
    (P, 128, 16, "bf16"): BF16_KV,
    (P, 256, 2, "bf16"): BF16_KV,
    (P, 256, 6, "bf16"): BF16_KV,
    (P, 256, 8, "bf16"): BF16_KV,
    (P, 512, 8, "bf16"): BF16_KV,
    (V, 128, 8, "bf16"): BF16_KV,
    (V, 128, 16, "bf16"): BF16_KV,
    (V, 256, 2, "bf16"): BF16_KV,
    (V, 256, 6, "bf16"): BF16_KV,
    (V, 256, 8, "bf16"): BF16_KV,
    (V, 512, 8, "bf16"): BF16_KV,
    (D, 64, 4, "bf16"): BF16_KV,
    (D, 128, 8, "bf16"): BF16_KV,
    (D, 128, 16, "bf16"): BF16_KV,
    (D, 256, 2, "bf16"): BF16_KV,
    (D, 256, 6, "bf16"): BF16_KV,
    (D, 256, 8, "bf16"): BF16_KV,
    (D, 512, 8, "bf16"): BF16_KV,
    (D, 128, 8, "int8"): DRAFTED,
    (D, 256, 2, "int8"): DRAFTED,
    (D, 256, 6, "int8"): DRAFTED,
    (D, 256, 8, "int8"): DRAFTED,
    (D, 512, 8, "int8"): ROWS,
    (V, 256, 8, "int8"): ROWS,
    (V, 512, 8, "int8"): ROWS,
    (R, 128, 16, "int8"): "steady-state recipes draft 4 tokens: attn_rows takes 2 rows only",
    (R, 256, 6, "int8"): LONG_DRAFT,
    ("prefill32", 512, 8, "bf16"): NO_CALLER,
}


def recipe(name):
    """The settings of a recipe that routing depends on."""
    text = (RECIPES / f"{name}.yaml").read_text()

    def setting(pattern, default=None):
        found = re.search(pattern, text)
        assert found or default is not None, f"{name}: no {pattern}"
        return found.group(1) if found else default

    kv_raw = setting(r"--kv-cache-dtype=(?:\$\{KV_CACHE_DTYPE:-)?(\w+)")
    assert kv_raw in ("int8_per_token_head", "auto"), f"{name}: {kv_raw}"
    kv = "int8" if kv_raw == "int8_per_token_head" else "bf16"
    # A recipe that drafts must say how much, or it would pass as draft-free.
    speculates = "--speculative-config" in text
    return SimpleNamespace(
        kv=kv,
        queries=1
        + int(setting(r"SPEC_TOKENS:-(\d+)", default=None if speculates else "0")),
        chunk=int(setting(r"MAX_BATCHED_TOKENS:-(\d+)")),
        max_seq_len=int(setting(r"MAX_MODEL_LEN:-(\d+)")),
    )


def kernels_of(layer):
    hq, hkv, head, window_left, sinks = {**LAYERS, **DRAFTS}[layer]
    return attn.layer_kernels(head, hq // hkv, sinks, window_left >= 0)


def run(layer, queries, batch, max_seq_len=131072, kv="int8"):
    """route() for `batch` sequences of `queries` query tokens each."""
    _, hkv, _, window_left, _ = {**LAYERS, **DRAFTS}[layer]
    return attn.route(
        kernels_of(layer), queries, batch, kv, max_seq_len, window_left, hkv
    )


def test_every_recipe_is_covered():
    names = {p.stem for p in RECIPES.glob("*.yaml")} - {"common"}
    assert names == set(RECIPE_LAYERS) | OTHER_RECIPES
    assert not set(RECIPE_LAYERS) & OTHER_RECIPES
    assert set(ROUTES) == set(LAYERS) == {x for ls in MODELS for x in ls}


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize(
    "name,layer", [(r, x) for r, layers in RECIPE_LAYERS.items() for x in layers]
)
def test_recipe_routes(name, layer, batch):
    r = recipe(name)
    one_query, drafted, prefill = ROUTES[layer]
    one_query = one_query[BATCHES.index(batch)]
    if r.kv == "bf16":
        # attn_rows is int8-only; bf16 KV falls through to decode / verify.
        one_query = D if one_query == R else one_query
        drafted = V if drafted == R else drafted

    assert run(layer, 1, batch, r.max_seq_len, kv=r.kv)[0] == one_query
    step = run(layer, r.queries, batch, r.max_seq_len, kv=r.kv)[0]
    assert step == (one_query if r.queries == 1 else drafted)
    assert run(layer, r.chunk, batch, r.max_seq_len, kv=r.kv)[0] == prefill


def table_kernels():
    """(kernel, head_dim, gqa, KV dtype) of every attention row."""
    where = {
        P: ("attn_prefill", {}),
        V: ("attn_prefill", {"split_kv": True}),
        D: ("attn_decode", {}),
        R: ("attn_rows", {}),
        "prefill32": ("attn_prefill32", {}),
    }
    return {
        (kernel, *point, kv)
        for kernel, (op, extra) in where.items()
        for kv in ("bf16", "int8")
        for point in registry.geometries(op, "head_dim", "gqa", kv_dtype=kv, **extra)
    }


def test_unreached_kernels():
    reached = set()
    for name, layers in RECIPE_LAYERS.items():
        r = recipe(name)
        for layer in layers:
            hq, hkv, head, *_ = LAYERS[layer]
            for batch in BATCHES:
                for queries in (r.queries, r.chunk):
                    kernel, _ = run(layer, queries, batch, r.max_seq_len, r.kv)
                    reached.add((kernel, head, hq // hkv, r.kv))
    for draft, (hq, hkv, head, *_) in DRAFTS.items():
        for batch in BATCHES:
            for queries in (4, 8, 16):
                kernel, _ = run(draft, queries, batch)
                reached.add((kernel, head, hq // hkv, "int8"))
    reached = {k for k in reached if k[0] != T}
    assert reached <= table_kernels()
    assert table_kernels() - reached == set(UNREACHED)

    # The reasons hold: without a draft the int8 decode rows are reached, and
    # on bf16 KV every row but prefill32 is.
    for (kernel, head, gqa, kv), why in UNREACHED.items():
        if why in (NO_CALLER, NO_PROMPT, LONG_DRAFT, OTHER_RECIPE):
            continue
        if (head, gqa) in ((256, 4), (512, 4)) and why == BF16_KV:
            continue
        if why == ROWS:  # reached once attn_rows is off
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(attn, "ROWS_QUERIES", {})
                layer = "qwen3.6-35b" if (head, gqa) == (256, 8) else "gemma-31b-full"
                assert run(layer, {V: 8, D: 1}[kernel], 1, kv=kv)[0] == kernel
            continue
        if (kernel, head, gqa) == (R, 128, 16):
            assert run("muse-full", 2, 1, kv=kv)[0] == R
            continue
        layer = next(
            x
            for x, (hq, hkv, d, *_) in {**LAYERS, **DRAFTS}.items()
            if (d, hq // hkv) == (head, gqa)
        )
        queries = {P: 8192, V: 8, D: 1}[kernel]
        assert run(layer, queries, 1, kv=kv)[0] == kernel, (kernel, head, gqa, kv)


def test_query_length_bounds(monkeypatch):
    # 2..VERIFY_MAX_QUERY verify, 17..63 mid-band split-KV (or Triton when off),
    # >= PREFILL_MIN_QUERY prefill.
    got = {q: run("qwen3.8-27b", q, 1)[0] for q in (0, 1, 2, 5, 6, 16, 17, 63, 64)}
    assert got == {0: T, 1: D, 2: R, 5: R, 6: V, 16: V, 17: P, 63: P, 64: P}
    got = {q: run("gemma-31b-full", q, 1)[0] for q in (1, 8, 9, 16, 17, 64)}
    assert got == {1: R, 8: R, 9: V, 16: V, 17: P, 64: P}
    monkeypatch.setattr(attn, "MID_MODE", "off")
    assert run("qwen3.8-27b", 17, 1)[0] == T
    assert run("qwen3.8-27b", 63, 1)[0] == T


def test_disable_attn_prefill_keeps_decode_and_rows(monkeypatch):
    monkeypatch.setenv("STRIX_DISABLE", "attn_prefill")
    assert run("qwen3.8-27b", 8192, 1)[0] == T
    assert run("qwen3.8-27b", 8, 1)[0] == T
    assert run("qwen3.8-27b", 1, 1)[0] == D
    assert run("qwen3.8-27b", 4, 1)[0] == R
    assert run("gemma-31b-full", 4, 1)[0] == R


def test_draft_attention():
    # Causal window layers of the DFlash drafts: the verify kernel, one block
    # of queries per sequence.
    assert run("dflash-draft", 16, 1) == (V, 7)
    assert run("dflash-draft", 8, 1) == (V, 7)
    assert run("dflash-draft", 16, 8)[1] == 3
    assert run("dflash-draft", 8, 2)[1] == 5
    assert run("gemma-31b-draft", 16, 1)[0] == V
    # A non-causal full layer (gemma draft's last, LFM's DSpark) too, and only
    # without a window; its prompt-sized batches stay on Triton.
    full = attn.layer_kernels(128, 4, sinks=False, window=False)
    assert attn.route(full, 16, 1, "int8", 8192, -1, 8, causal=False)[0] == V
    assert attn.route(full, 1, 1, "int8", 8192, -1, 8, causal=False)[0] == T
    assert attn.route(full, 64, 1, "int8", 8192, -1, 8, causal=False)[0] == T
    # A window is fine too (Qwen / Flint DFlash 2 drafts).
    window = attn.layer_kernels(128, 4, sinks=False, window=True)
    assert attn.route(window, 16, 1, "int8", 8192, 2047, 8, causal=False) == (V, 7)
    assert attn.route(window, 1, 1, "int8", 8192, 2047, 8, causal=False)[0] == T
    assert attn.non_causal_window(-1) == -2
    assert attn.non_causal_window(2047) == -2050


def test_non_causal_rows():
    # route() sends non-causal draft batches to any split-KV row, so every
    # split-KV row must take non-causal batches.
    for row in registry.KERNELS:
        if row.op == "attn_prefill" and row.constraints.get("split_kv") is True:
            causal = row.constraints.get("causal")
            assert causal == (True, False), (row.name, row.constraints)


def test_disable_attn_decode(monkeypatch, rows_off):
    monkeypatch.setenv("STRIX_DISABLE", "attn_decode")
    for layer, (_, _, prefill) in ROUTES.items():
        assert run(layer, 1, 1)[0] == T
        assert run(layer, 8192, 1)[0] == prefill


def test_sinks_and_window_come_from_the_table():
    # Only Flint's rows take sinks.
    all_kvs = {"bf16", "int8", "k8v4"}
    for window in (False, True):
        flint = attn.layer_kernels(128, 8, sinks=True, window=window)
        assert flint.prefill and flint.verify == flint.decode == all_kvs
    for head, gqa in ((64, 4), (128, 16), (256, 2), (256, 6), (256, 8), (512, 8)):
        got = attn.layer_kernels(head, gqa, sinks=True, window=False)
        assert not (got.prefill or got.verify or got.decode)
    # Decode at head 256 GQA 6 and 8 takes no window; the others do.
    for gqa in (6, 8):
        assert attn.layer_kernels(256, gqa, sinks=False, window=False).decode == all_kvs
        assert not attn.layer_kernels(256, gqa, sinks=False, window=True).decode
    for head, gqa in ((128, 8), (128, 16), (256, 2), (512, 8)):
        for window in (False, True):
            got = attn.layer_kernels(head, gqa, sinks=False, window=window)
            assert got.prefill and got.verify == got.decode == all_kvs
    # LFM: bf16 verify batches stay on Triton; decode takes no window.
    lfm = attn.layer_kernels(64, 4, sinks=False, window=False)
    assert lfm.prefill and lfm.verify == {"int8", "k8v4"} and lfm.decode == all_kvs
    assert not attn.layer_kernels(64, 4, sinks=False, window=True).decode
    assert run("lfm2.5", 5, 1, kv="bf16") == (T, 0)
    # A geometry without rows.
    got = attn.layer_kernels(128, 2, sinks=False, window=False)
    assert not (got.prefill or got.verify or got.decode)


def splits(layer, queries, kv="int8", batches=(1, 2, 4, 8, 16), **kw):
    return [run(layer, queries, b, kv=kv, **kw)[1] for b in batches]


def test_decode_split_counts(rows_off):
    # The grid the splits were measured on: 2, 2, 4 and 8 KV heads.
    assert splits("qwen3.6-35b", 1) == [20, 10, 5, 7, 7]
    assert splits("qwen3.6-35b", 1, "bf16") == [20, 10, 5, 2, 1]
    assert splits("muse-full", 1) == [30, 20, 10, 5, 10]
    assert splits("muse-full", 1, "bf16") == [30, 25, 12, 6, 3]
    assert splits("flint-full", 1) == [20, 10, 5, 10, 10]
    assert splits("qwen3.8-27b", 1, "bf16") == [20, 10, 5, 2, 1]
    assert splits("lfm2.5", 1) == [10, 10, 5, 2, 1]
    assert splits("lfm2.5", 1, "bf16") == [10, 5, 2, 1, 1]
    assert splits("gemma-26b-sliding", 1) == [10, 5, 2, 1, 1]
    # A window splits its visible keys, not the sequence.
    assert splits("flint-sliding", 1, batches=(1,)) == [6]
    assert splits("gemma-26b-sliding", 1, batches=(1,), max_seq_len=300) == [4]
    assert splits("gemma-26b-full", 1, batches=(1,), max_seq_len=10) == [1]


def test_verify_split_counts(monkeypatch, rows_off):
    # STRIX_DISABLE=attn_verify_fill: the measured table on every layer.
    monkeypatch.setenv("STRIX_DISABLE", "attn_verify_fill")
    assert splits("muse-full", 16) == [15, 5, 5, 5, 5]
    assert splits("muse-sliding", 16) == [15, 5, 5, 2, 2]
    assert splits("gemma-26b-full", 16) == [10, 10, 5, 5, 3]
    assert splits("gemma-31b-full", 16) == [10, 5, 5, 3, 3]
    assert splits("gemma-26b-sliding", 16) == [5, 3, 2, 2, 2]
    assert splits("flint-full", 4) == [20, 15, 15, 10, 10]
    assert splits("flint-sliding", 4) == [7, 7, 7, 5, 5]
    assert splits("qwen3.6-35b", 8) == [30, 15, 15, 7, 7]
    assert splits("lfm2.5", 5) == [15, 20, 20, 15, 5]
    assert splits("qwen3.8-27b", 8) == [20, 20, 10, 10, 5]
    assert splits("qwen3.8-27b", 8, batches=(1,), max_seq_len=512) == [8]
    assert splits("muse-full", 16, batches=(1,), max_seq_len=100) == [2]
    assert run("qwen3.8-27b", 8192, 1) == (P, 1)


def test_split_bounds():
    # The op takes 1..64 splits.
    for layer in LAYERS:
        for queries in (1, 2, 16):
            for kv in ("bf16", "int8"):
                for n in (0, 1, 64, 4096, 262144):
                    for batch in (0, 1, 3, 100, 1024):
                        kernel, s = run(layer, queries, batch, n, kv)
                        assert s == 0 if kernel == T else 1 <= s <= 64


def test_visible_keys():
    assert attn.visible_keys(5000, -1) == 5000
    assert attn.visible_keys(5000, 1023) == 1024
    assert attn.visible_keys(500, 1023) == 500
    # A verify tile sees the window of its first query up to its last.
    assert attn.visible_keys(5000, 1023, queries=16) == 1039
    assert attn.visible_keys(1030, 1023, queries=16) == 1030


# Full-attention verify of one sequence: VERIFY_TABLE's measured launch where
# it has one, the VERIFY_SPLITS route elsewhere.
FILL = {
    # layer: {(queries, KV dtype): (splits, tiles) or None for the route}
    "qwen3.8-27b": {
        (3, "int8"): (50, 2), (4, "int8"): (50, 2), (8, "int8"): (40, 0),
        (16, "int8"): (20, 0), (4, "bf16"): (50, 2), (8, "bf16"): (30, 0),
        (16, "bf16"): (20, 0), (5, "int8"): None, (12, "int8"): None, (2, "int8"): None,
    },
    "flint-full": {(4, "int8"): (60, 0), (8, "bf16"): (50, 0), (16, "int8"): (30, 0)},
    "gemma-26b-full": {
        (3, "int8"): (40, 2), (4, "int8"): (60, 2), (8, "int8"): (30, 2),
        (16, "int8"): None, (4, "bf16"): None, (8, "bf16"): None,
    },
    "gemma-31b-full": {
        (3, "int8"): (20, 2), (4, "int8"): (30, 2), (8, "int8"): (10, 2),
        (16, "int8"): None, (4, "bf16"): (20, 2), (8, "bf16"): None, (16, "bf16"): None,
    },
    "muse-full": {
        (4, "int8"): (60, 4), (8, "int8"): (60, 8), (16, "int8"): None, (4, "bf16"): None,
    },
    "qwen3.6-35b": {(4, "int8"): None, (8, "int8"): None, (8, "bf16"): None},
    "lfm2.5": {(5, "int8"): None, (4, "int8"): None},
}  # fmt: skip


@pytest.mark.parametrize("layer", FILL)
def test_verify_table(layer, monkeypatch, rows_off):
    _, hkv, _, window_left, _ = LAYERS[layer]
    kernels = kernels_of(layer)
    assert kernels.fill
    for (queries, kv), want in FILL[layer].items():
        args = attn.verify_args(kernels, V, kv, queries, 1, hkv, window_left)
        monkeypatch.setenv("STRIX_DISABLE", "attn_verify_fill")
        route = run(layer, queries, 1, kv=kv)
        monkeypatch.delenv("STRIX_DISABLE")
        if want is None:
            assert run(layer, queries, 1, kv=kv) == route and args == {}, (queries, kv)
            continue
        splits, tiles = want
        assert run(layer, queries, 1, kv=kv) == (V, splits), (queries, kv)
        assert args == {"split_keys": 256, **({"pack_tiles": tiles} if tiles else {})}
    # More than one sequence keeps the route.
    for (queries, kv), want in FILL[layer].items():
        for batch in (2, 4, 8):
            assert attn.verify_args(kernels, V, kv, queries, batch, hkv, window_left) == {}
            monkeypatch.setenv("STRIX_DISABLE", "attn_verify_fill")
            route = run(layer, queries, batch, kv=kv)
            monkeypatch.delenv("STRIX_DISABLE")
            assert run(layer, queries, batch, kv=kv) == route


def test_verify_off_table_is_the_route(monkeypatch, rows_off):
    """Every verify batch VERIFY_TABLE has no entry for makes exactly the
    VERIFY_SPLITS launch: the same splits and no extra op arguments."""
    for layer, (_, hkv, _, window_left, _) in LAYERS.items():
        for kv in ("bf16", "int8"):
            for queries in range(2, attn.VERIFY_MAX_QUERY + 1):
                for batch in (1, 2, 4, 8):
                    monkeypatch.delenv("STRIX_DISABLE", raising=False)
                    kernels = kernels_of(layer)
                    got = run(layer, queries, batch, kv=kv)
                    args = attn.verify_args(kernels, got[0], kv, queries, batch, hkv, window_left)
                    in_table = attn.verify_launch(kernels, kv, queries, batch, hkv) is not None
                    monkeypatch.setenv("STRIX_DISABLE", "attn_verify_fill")
                    route = run(layer, queries, batch, kv=kv)
                    if not in_table:
                        assert got == route and args == {}, (layer, kv, queries, batch)


def test_verify_table_scope(monkeypatch):
    # Window layers, draft blocks, decode and prefill are left alone.
    for layer in ("muse-sliding", "flint-sliding", "gemma-26b-sliding"):
        _, hkv, _, window_left, _ = LAYERS[layer]
        assert not kernels_of(layer).fill
        assert attn.verify_args(kernels_of(layer), V, "int8", 8, 1, hkv, window_left) == {}
    full = kernels_of("qwen3.8-27b")
    assert attn.verify_args(full, V, "int8", 8, 1, 4, -1, causal=False) == {}
    assert attn.verify_args(full, D, "int8", 1, 1, 4, -1) == {}
    assert attn.verify_args(full, P, "int8", 8192, 1, 4, -1) == {}
    lfm = kernels_of("lfm2.5")
    assert attn.route(lfm, 5, 1, "int8", 131072, -1, 8, causal=False) == (V, 15)
    # A table entry on another KV head count is not taken.
    assert attn.verify_launch(full, "int8", 8, 1, 8) is None
    # A short capture length caps the segments at one per split_keys keys.
    assert run("qwen3.8-27b", 8, 1, max_seq_len=2048) == (V, 2048 // attn.VERIFY_FILL_SPLIT_KEYS)
    assert run("qwen3.8-27b", 1, 1) == (D, 10)
    assert run("qwen3.8-27b", 8192, 1) == (P, 1)
    monkeypatch.setenv("STRIX_DISABLE", "attn_verify_fill")
    assert not kernels_of("qwen3.8-27b").fill
    assert attn.verify_args(kernels_of("qwen3.8-27b"), V, "int8", 8, 1, 4, -1) == {}
    assert run("qwen3.8-27b", 8, 1) == (V, 20)
    assert run("qwen3.8-27b", 8, 4) == (V, 10)
    assert run("qwen3.8-27b", 8, 8) == (V, 10)
    assert run("qwen3.8-27b", 8, 16) == (V, 5)


def test_verify_overrides(monkeypatch, rows_off):
    k27 = kernels_of("qwen3.8-27b")
    monkeypatch.setattr(attn, "VERIFY_FIXED_SPLITS", 24)
    monkeypatch.setattr(attn, "VERIFY_FIXED_TILES", 3)
    assert run("qwen3.8-27b", 4, 1) == (V, 24)
    assert attn.verify_args(k27, V, "int8", 4, 1, 4, -1)["pack_tiles"] == 3
    # Overrides reach cases the table leaves on the route, at any batch.
    assert run("qwen3.6-35b", 8, 4) == (V, 24)
    monkeypatch.setattr(attn, "VERIFY_FIXED_SPLITS", 500)
    assert run("qwen3.8-27b", 4, 1) == (V, 64)
    # Tiles alone keep the route's splits where the table has no entry.
    monkeypatch.setattr(attn, "VERIFY_FIXED_SPLITS", 0)
    monkeypatch.setattr(attn, "VERIFY_FIXED_TILES", 2)
    assert run("qwen3.6-35b", 4, 1) == (V, 30)
    assert attn.verify_args(kernels_of("qwen3.6-35b"), V, "int8", 4, 1, 2, -1) == {
        "split_keys": 256, "pack_tiles": 2}  # fmt: skip
    monkeypatch.setattr(attn, "VERIFY_FIXED_TILES", -1)
    monkeypatch.setattr(attn, "VERIFY_FILL_SPLIT_KEYS", 0)
    assert attn.verify_args(k27, V, "int8", 8, 1, 4, -1) == {"split_keys": 0}


HIP = Path(__file__).parents[1] / "csrc" / "attn" / "attn_prefill_bf16.hip"


@pytest.mark.skipif(not HIP.exists(), reason="needs the repo's csrc/ (not in the image)")
def test_verify_tiles_are_built():
    """VERIFY_TABLE's tiles and PACKED_TILES are the packed tiles the HIP
    dispatch builds, and every table entry is a fill geometry."""
    src = HIP.read_text()
    extra = {
        (int(d), int(g), int(t))
        for d, g, t in re.findall(r"STRIX_PACKED\((\d+), (\d+), \w+, (\d+), \d+, Q8(?:, V4)?\)", src)
    }
    default = {
        (int(d), int(g)): int(t)
        for d, g, t in re.findall(
            r"STRIX_TILE\((\d+), (\d+), \w+, \d+, \d+, \d+, \d+, (\d+), \d+, Q8(?:, V4)?\)", src
        )
    }
    assert extra and default
    for key, tiles in attn.PACKED_TILES.items():
        assert default[key] == tiles, key
    for (head, gqa, kv, hkv), rows in attn.VERIFY_TABLE.items():
        assert attn.layer_kernels(head, gqa, sinks=False, window=False).fill
        assert kv in ("bf16", "int8") and hkv > 0
        last = 0
        for lo, hi, splits, tiles in rows:
            assert last < lo <= hi <= attn.VERIFY_MAX_QUERY and 1 <= splits <= 64
            assert tiles == 0 or (head, gqa, tiles) in extra, (head, gqa, tiles)
            last = hi


def test_rows_route(monkeypatch):
    # int8 decode and causal verify of the built geometries, within their
    # query ranges; bf16, windows, draft blocks and STRIX_DISABLE keep the rest.
    for layer, (lo, hi) in (
        ("gemma-31b-full", (1, 8)),
        ("qwen3.8-27b", (2, 5)),
        ("qwen3.6-35b", (2, 8)),
        ("muse-full", (2, 2)),
    ):
        for q in range(1, 17):
            got = run(layer, q, 1)[0]
            assert (got == R) == (lo <= q <= hi), (layer, q)
        assert run(layer, 4, 1, kv="bf16")[0] != R
    assert run("gemma-31b-sliding", 4, 1)[0] != R
    full = kernels_of("gemma-31b-full")
    assert attn.route(full, 4, 1, "int8", 8192, -1, 4, causal=False)[0] == V
    monkeypatch.setenv("STRIX_DISABLE", "attn_rows")
    assert run("gemma-31b-full", 4, 1)[0] == V
    assert run("gemma-31b-full", 1, 1)[0] == D


def test_rows_splits():
    # ROWS_BLOCKS blocks, at most ROWS_MAX_SPLITS segments.
    assert splits("gemma-31b-full", 8) == [10, 5, 2, 1, 1]
    assert splits("gemma-26b-full", 4) == [20, 10, 5, 2, 1]
    assert splits("qwen3.8-27b", 4) == [10, 5, 2, 1, 1]
    assert splits("qwen3.6-35b", 4) == [20, 10, 5, 2, 1]
    assert splits("muse-full", 2) == [20, 10, 5, 2, 1]


def test_rows_queries_are_registered():
    for (head, gqa), (lo, hi) in attn.ROWS_QUERIES.items():
        assert (head, gqa) in registry.geometries("attn_rows", "head_dim", "gqa")
        row = next(
            k for k in registry.KERNELS
            if k.op == "attn_rows" and k.constraints["head_dim"] == head
            and k.constraints["gqa"] == gqa
        )  # fmt: skip
        assert row.constraints["rows"].covers(lo) and row.constraints["rows"].covers(hi)


# -- the band between verify and prefill (STRIX_ATTN_MID) ---------------------------


def test_mid_band_default_is_split(monkeypatch):
    assert attn.MID_MODE == "split"
    for layer in LAYERS:
        k = kernels_of(layer)
        _, _, _, window_left, _ = LAYERS[layer]
        for q in (17, 40, 63):
            keys = attn.visible_keys(131072, window_left, q)
            want = (P, attn.mid_splits(k, keys))
            assert run(layer, q, 1) == want, (layer, q)
            assert run(layer, q, 4) == want, (layer, q)
    monkeypatch.setattr(attn, "MID_MODE", "off")
    for layer in LAYERS:
        for q in (17, 40, 63):
            assert run(layer, q, 1)[0] == T, (layer, q)


@pytest.mark.parametrize("layer", list(LAYERS))
def test_mid_band_prefill(monkeypatch, layer):
    monkeypatch.setattr(attn, "MID_MODE", "prefill")
    for q in (17, 33, 63):
        assert run(layer, q, 1) == (P, 1), (layer, q)
        assert run(layer, q, 8) == (P, 1), (layer, q)
    # The band's edges stay where they were.
    assert run(layer, 64, 1) == (P, 1)
    assert run(layer, 16, 1)[0] in (V, R)
    assert run(layer, 1, 1)[0] in (D, R)


@pytest.mark.parametrize("layer", list(LAYERS))
def test_mid_band_split(monkeypatch, layer):
    monkeypatch.setattr(attn, "MID_MODE", "split")
    k = kernels_of(layer)
    _, _, _, window_left, _ = LAYERS[layer]
    for q, batch in ((17, 1), (40, 1), (63, 1), (24, 4), (17, 16)):
        kernel, splits = run(layer, q, batch)
        assert kernel == P, (layer, q)
        keys = attn.visible_keys(131072, window_left, q)
        assert splits == max(1, min(attn.MAX_SPLITS, attn.mid_splits(k, keys)))
    assert run(layer, 64, 1) == (P, 1)


def test_mid_band_split_count_override(monkeypatch):
    monkeypatch.setattr(attn, "MID_MODE", "split")
    monkeypatch.setattr(attn, "MID_SPLITS", 9)
    assert run("qwen3.8-27b", 30, 1) == (P, 9)
    monkeypatch.setattr(attn, "MID_SPLITS", 500)
    assert run("qwen3.8-27b", 30, 1) == (P, attn.MAX_SPLITS)


def test_mid_band_split_needs_a_split_row(monkeypatch):
    # LFM2.5 (head 64 GQA 4) has split-KV rows on int8 KV only.
    monkeypatch.setattr(attn, "MID_MODE", "split")
    assert run("lfm2.5", 30, 1, kv="int8")[0] == P
    assert run("lfm2.5", 30, 1, kv="bf16")[0] == T
    monkeypatch.setattr(attn, "MID_MODE", "prefill")
    assert run("lfm2.5", 30, 1, kv="bf16") == (P, 1)


@pytest.mark.parametrize("mode", ["prefill", "split"])
def test_mid_band_draft_blocks(monkeypatch, mode):
    # Non-causal draft blocks of more than VERIFY_MAX_QUERY queries; prompt-
    # sized non-causal batches (none in practice) stay on Triton.
    monkeypatch.setattr(attn, "MID_MODE", mode)
    full = attn.layer_kernels(128, 4, sinks=False, window=False)
    window = attn.layer_kernels(128, 4, sinks=False, window=True)
    for k, w in ((full, -1), (window, 2047)):
        kernel, splits = attn.route(k, 32, 1, "int8", 8192, w, 8, causal=False)
        assert kernel == P
        assert (splits == 1) == (mode == "prefill")
        assert attn.route(k, 64, 1, "int8", 8192, w, 8, causal=False)[0] == T
        assert attn.route(k, 16, 1, "int8", 8192, w, 8, causal=False)[0] == V


def test_mid_mode_env(monkeypatch):
    import importlib

    try:
        for value, want in (("split", "split"), ("PREFILL", "prefill"), ("off", "off"), ("", "split")):
            monkeypatch.setenv("STRIX_ATTN_MID", value)
            assert importlib.reload(attn).MID_MODE == want
        monkeypatch.setenv("STRIX_ATTN_MID", "bogus")
        with pytest.warns(UserWarning, match="STRIX_ATTN_MID"):
            assert importlib.reload(attn).MID_MODE == "off"
    finally:
        monkeypatch.delenv("STRIX_ATTN_MID")
        importlib.reload(attn)
