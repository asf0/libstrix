# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests of the Triton census (no GPU): row classification, aggregation, the
matrix renderer, the phase text fitting, and the in-container hook driven with
fake launch metadata. Run in the image (it has triton):

    docker run --rm --entrypoint python -v $PWD:/work -w /work IMAGE \
        -m pytest bench/container/test_triton_census.py -q
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import triton_census as tc  # noqa: E402

ROWS = tc.load_rows()


@pytest.mark.parametrize("module,name,row,status", [
    ("vllm.v1.worker.gpu.sample.gumbel", "_gumbel_sample_kernel", "C14", "allowed"),
    ("vllm.v1.worker.mamba_utils", "preprocess_mamba_kernel", "C14", "allowed"),
    ("vllm.v1.worker.gpu.mm.rope", "_prepare_rope_positions_kernel", "C5", "deferred"),
    ("", "triton_poi_fused_mul_silu_slice_0", "C15", "allowed"),
    ("", "triton_per_fused_rms_norm_rotary_embedding_3", "C15", "allowed"),
    ("vllm.v1.attention.ops.triton_reshape_and_cache_flash", "_reshape_cache_per_token_head", "C1", "todo"),
    ("strix_vllm.triton_unified_attention", "kernel_unified_attention", "L3", "todo"),
    ("vllm.v1.attention.ops.triton_unified_attention", "reduce_segments", "L3", "todo"),
    ("vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp", "_gdn_mtp_update_kernel", "B2", "todo"),
    ("vllm.models.qwen3_5.common.fused_gdn_gated_norm", "_fused_gdn_gated_rms_norm_kernel", "B1", "todo"),
    ("vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating", "fused_sigmoid_gating_delta_rule_update_kernel", "C2", "deferred"),
    ("vllm.third_party.flash_linear_attention.ops.chunk_o", "chunk_fwd_kernel_o", "A1", "fallback"),
    ("vllm.third_party.flash_linear_attention.ops.kda", "recompute_w_u_fwd_kernel", "A3", "fallback"),
    ("vllm.third_party.flash_linear_attention.ops.wy_fast", "recompute_w_u_fwd_kernel", "A1", "fallback"),
    ("vllm.models.flint.ops.norm", "_rms_norm_kernel", "C13", "deferred"),
    ("vllm.models.inkling2.amd.ops.norm", "_rms_norm_kernel", "C10", "deferred"),
    ("vllm.models.qwen4_exp.common.ops.ple", "_ple_conv_kernel", "C7", "deferred"),
    ("vllm.models.qwen4_exp.amd.ops.hc", "_hc_combine_kernel", "C8", "todo"),
    ("strix_vllm.gdn_recoverssm", "_commit_gdn_state_kernel", "L1", "deferred"),
    ("strix_vllm.gdn_recoverssm", "_gdn_recoverssm_verify_kernel", "L8", "fallback"),
    ("vllm.models.inkling2.amd.ops.triton_bmm", "_mxfp8_bmm_bf16_kernel", "L10", "fallback"),
    ("vllm.models.muse_spark.amd.ops.compact_moe", "_expert_kernel", "-", "unlisted"),
    ("vllm.models.flint.ops.moe", "_router_kernel", "-", "unlisted"),
    ("vllm.v1.sample.ops.topk_topp_triton", "_topk_topp_kernel", "-", "unlisted"),
])
def test_classify(module, name, row, status):
    assert tc.kernel_class(ROWS, module, name) == (row, status)


def test_rows_file_is_consistent():
    ids = [r["id"] for r in ROWS["rows"]]
    assert {r["status"] for r in ROWS["rows"]} <= set(ROWS["status"])
    assert {"C14", "C15"} <= set(ids)
    assert all(r["match"] for r in ROWS["rows"])
    # Tier 1-2 rows of the plan are todo, Tier 3-4 deferred.
    for r in ROWS["rows"]:
        assert (r["tier"] in ("T1", "T2")) == (r["status"] == "todo"), r["id"]
        assert (r["tier"] in ("T3", "T4")) == (r["status"] == "deferred"), r["id"]
    names = {(a["row"], a["status"]) for a in tc.allowlist(ROWS)}
    assert ("C14", "allowed") in names and ("C2", "deferred") in names
    assert not any(s in ("todo", "fallback") for _, s in names)


def out(pid, rows, seen=1, ts=None, floor=0.01):
    return {"pid": pid, "argv0": "x", "ts": ts or time.time(), "seen_seq": seen, "seq": seen, "phase": "p1",
            "timing": True, "floor_ms": floor, "errors": 0, "first_error": "", "counts": rows}


def test_merge_outputs_sums_processes_and_keeps_modules_apart():
    a = out(1, [["p1", "m.a", "k", 3, 1.5, 0.4, 0.6], ["p1", "m.b", "k", 1, 2.0, 2.0, 2.0]])
    b = out(2, [["p1", "m.a", "k", 2, 1.0, 0.3, 0.7], ["p2", "m.a", "k", 1, 0.0, 0.0, 0.0]])
    m = tc.merge_outputs([a, b])["kernels"]
    assert m[("m.a", "k")]["p1"] == {"n": 5, "ms": 2.5, "min_ms": 0.3, "max_ms": 0.7}
    assert m[("m.b", "k")]["p1"]["n"] == 1
    assert m[("m.a", "k")]["p2"]["n"] == 1 and m[("m.a", "k")]["p2"]["min_ms"] is None


def result(recipe, kernels, **phases):
    base = {"p1": {"wall_s": 1.0, "steps": 1, "prompt_tokens": 2000, "cached_tokens": 0, "uncached_tokens": 2000},
            "p2": {"wall_s": 0.2, "steps": 1, "prompt_tokens": 2040, "cached_tokens": 2000, "uncached_tokens": 40},
            "p3": {"wall_s": 2.0, "steps": 62}, "p4": {"wall_s": 4.0, "steps": 63},
            "p5": {"skipped": "text model"}}
    base.update(phases)
    return {"recipe": recipe, "image": "img", "date": "2026-12-08", "speculates": True, "startup": {"kv_tokens": "1,000"},
            "phases": base, "kernels": kernels}


def test_render_matrix_and_unexpected():
    k1 = {"module": "vllm.v1.attention.ops.triton_reshape_and_cache_flash", "name": "_reshape_cache_per_token_head",
          "phases": {"p1": {"n": 28, "ms": 1.4}, "p3": {"n": 1860, "ms": 6.2}, "warm": {"n": 5, "ms": 0.1}}}
    k2 = {"module": "vllm.v1.worker.gpu.sample.gumbel", "name": "_gumbel_sample_kernel",
          "phases": {"p3": {"n": 62, "ms": 0.3}}}
    k3 = {"module": "vllm.models.muse_spark.amd.ops.compact_moe", "name": "_expert_kernel",
          "phases": {"startup": {"n": 3, "ms": 0.0}}}
    k4 = {"module": "vllm.models.muse_spark.amd.ops.compact_moe", "name": "_other_kernel",
          "phases": {"p4": {"n": 8, "ms": 1.0}}}
    rs = [result("b.yaml", [k1, k2]), result("a.yaml", [dict(k1), k3, k4])]
    md = tc.render_matrix(rs, ROWS)
    assert "R01" in md and "| R02 | b.yaml |" in md
    assert "| todo | C1 | `_reshape_cache_per_token_head` |" in md
    assert "R01, R02" in md                           # both recipes ran C1
    assert "| unlisted | - | `_expert_kernel` |" in md
    assert "[R01]" in md                              # startup-only kernel shown in brackets
    assert "30.0/st 0.100" in md                      # p3: 1860 launches / 62 steps, 6.2 ms / 62
    assert "## p3: 64 decode tokens" in md and "## p2" not in md
    assert "28 / 1.40" in md
    bad = tc.unexpected(rs, ROWS)
    assert ("a.yaml", k1["module"], k1["name"], "todo") in bad
    assert not any(n == "_gumbel_sample_kernel" for _, _, n, _ in bad)
    assert not any(n == "_expert_kernel" for _, _, n, _ in bad)    # startup only: not in p1-p5
    assert any(n == "_other_kernel" for _, _, n, _ in bad)


def test_fit_text_hits_target():
    count = lambda t: len(t.split()) * 2 - 1  # noqa: E731  (a tokenizer of 2 tokens a word, minus one)
    t = tc.fit_text(count, 3, 100)
    assert count(t) <= 100 and count(t) >= 98
    assert tc.fit_text(count, 3, 100) == t and tc.fit_text(count, 4, 100) != t


def test_marker_roundtrip(tmp_path):
    m = tc.Marker(tmp_path)
    assert m.set("p1") == 1 and (tmp_path / "marker").read_text() == "1 p1\n"
    (tmp_path / "out-1.json").write_text(json.dumps(out(1, [], seen=2)))
    (tmp_path / "out-2.json").write_text(json.dumps(out(2, [], seen=1, ts=time.time() - 60)))   # dead process
    assert m.wait(2, timeout=1)
    assert not m.wait(3, timeout=0.3)


HOOK_SCRIPT = textwrap.dedent("""
    import json, os, sys, time, types
    import triton
    import triton.runtime.jit as jit
    from triton import knobs
    import sitecustomize as sc

    assert sc._enter in knobs.runtime.launch_enter_hook.calls, "enter hook not installed"
    assert sc._exit in knobs.runtime.launch_exit_hook.calls

    class Ev:
        t = 0.0
        def record(self): Ev.t += 0.25; self.at = Ev.t
        def synchronize(self): pass
        def elapsed_time(self, other): return (other.at - self.at) * 2
    cuda = types.SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True,
                                 is_current_stream_capturing=lambda: False, Event=lambda enable_timing=False: Ev())
    sys.modules["torch"] = types.SimpleNamespace(cuda=cuda)

    class MD:
        def __init__(self, name): self.data = {"name": name}
    def fake_run(self, name="kern"):
        md = MD(name)
        knobs.runtime.launch_enter_hook(md)
        knobs.runtime.launch_exit_hook(md)
    sc._ORIG_RUN = fake_run

    f = jit.JITFunction.__new__(jit.JITFunction); f.module = "vllm.test.mod"
    d = os.environ["STRIX_CENSUS"]
    def mark(seq, phase):
        open(d + "/marker.tmp", "w").write(f"{seq} {phase}\\n"); os.replace(d + "/marker.tmp", d + "/marker")
    def wait(seq):
        t0 = time.time()
        while time.time() - t0 < 5:
            try:
                o = json.load(open(f"{d}/out-{os.getpid()}.json"))
                if o["seen_seq"] >= seq: return o
            except (OSError, ValueError): pass
            time.sleep(0.05)
        raise SystemExit("no ack for %d" % seq)

    f.run("startup_kernel")                  # before any marker
    mark(1, "p1"); wait(1)
    for _ in range(3): f.run("kern")
    mark(2, "p2"); wait(2)
    f.run("kern"); f.run("other")
    mark(3, "idle"); o = wait(3)
    rows = {(r[0], r[1], r[2]): r[3:] for r in o["counts"]}
    print(json.dumps({"rows": {"|".join(k): v for k, v in rows.items()}, "timing": o["timing"],
                      "floor": o["floor_ms"], "errors": o["errors"], "first_error": o["first_error"]}))
""")


def test_hook_in_a_fresh_interpreter(tmp_path):
    """The real sitecustomize through PYTHONPATH, triton imported for real
    (nothing launches), launches faked by calling the hook chains."""
    pytest.importorskip("triton")
    census = tmp_path / "c"
    census.mkdir()
    env = {**os.environ, "STRIX_CENSUS": str(census),
           "PYTHONPATH": os.pathsep.join(p for p in (str(tc.HOOK_DIR), os.environ.get("PYTHONPATH", "")) if p)}
    r = subprocess.run([sys.executable, "-c", HOOK_SCRIPT], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:] + r.stdout[-500:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["errors"] == 0, got["first_error"]
    rows = got["rows"]
    # phase, module, name -> [n, ms, min, max]; each fake launch is two event records 0.25 apart, x2 = 0.5 ms
    assert rows["startup|vllm.test.mod|startup_kernel"][0] == 1
    assert rows["p1|vllm.test.mod|kern"] == [3, pytest.approx(1.5), 0.5, 0.5]
    assert rows["p2|vllm.test.mod|kern"][0] == 1 and rows["p2|vllm.test.mod|other"][0] == 1
    assert got["timing"] is True and got["floor"] == pytest.approx(0.5)


def test_hook_is_inert_without_the_env_var(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "STRIX_CENSUS"}
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(tc.HOOK_DIR), env.get("PYTHONPATH", "")) if p)
    r = subprocess.run([sys.executable, "-c",
                        "import sys; assert not any(type(f).__name__ == '_Finder' for f in sys.meta_path); print('ok')"],
                       env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


# --- the client against a fake server and a fake hook process -----------------

import http.server  # noqa: E402
import threading  # noqa: E402

from common import Server  # noqa: E402


class FakeEngine:
    """Serves the endpoints the census client uses, and plays the hook of one
    engine process: it counts a launch per request in the phase the marker names
    and acknowledges markers the way the real hook does."""

    BLOCK = 16

    def __init__(self, census: Path, prefix_cache: bool = True, images: bool = True):
        self.census, self.prefix_cache, self.images = census, prefix_cache, images
        self.iters = 0
        self.cached: list[list[str]] = []
        self.counts: dict[tuple, list] = {}
        self.lock = threading.Lock()
        self.seen = 0
        self.stop = threading.Event()
        eng = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path == "/metrics":
                    b = (f'vllm:iteration_tokens_total_count{{engine="0"}} {eng.iters}\n'
                         'vllm:spec_decode_num_drafts_total{engine="0"} 10\n').encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                else:
                    self._json(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/tokenize":
                    return self._json(200, {"count": len(body["prompt"].split())})
                if self.path == "/v1/chat/completions":
                    if not eng.images:
                        return self._json(400, {"message": "no images"})
                    eng.launch("vit_kernel", 4)
                    return self._json(200, {"choices": [{"message": {"content": "red"}}],
                                            "usage": {"prompt_tokens": 300, "completion_tokens": 2}})
                toks = body["prompt"].split()
                cached = 0
                if eng.prefix_cache:
                    for old in eng.cached:
                        n = 0
                        while n < min(len(old), len(toks)) and old[n] == toks[n]:
                            n += 1
                        cached = max(cached, n // eng.BLOCK * eng.BLOCK)
                    eng.cached.append(toks)
                new = len(toks) - cached
                eng.launch("attn_kernel", 28 if new < 64 else 40)
                with eng.lock:
                    eng.iters += 1
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for i in range(body["max_tokens"]):
                        self.wfile.write(b'data: {"choices": [{"text": "x"}]}\n\n')
                        self.wfile.flush()
                        eng.launch("decode_kernel", 3)
                        with eng.lock:
                            eng.iters += 1
                        time.sleep(0.002)
                    u = {"usage": {"completion_tokens": body["max_tokens"], "prompt_tokens": len(toks)}, "choices": []}
                    self.wfile.write(b"data: " + json.dumps(u).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                self._json(200, {"usage": {"prompt_tokens": len(toks), "completion_tokens": body["max_tokens"],
                                           "prompt_tokens_details": {"cached_tokens": cached}}})

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        threading.Thread(target=self.hook_thread, daemon=True).start()

    def phase(self) -> str:
        try:
            seq, _, ph = (self.census / "marker").read_text().strip().partition(" ")
            self.seq_now = int(seq)
            return ph
        except (OSError, ValueError):
            return "startup"

    def launch(self, name: str, n: int) -> None:
        with self.lock:
            c = self.counts.setdefault((self.phase(), "vllm.fake", name), [0, 0.0, 0.1, 0.2])
            c[0] += n
            c[1] += 0.1 * n

    def hook_thread(self) -> None:
        while not self.stop.is_set():
            self.phase()
            self.seen = getattr(self, "seq_now", 0)
            with self.lock:
                rows = [[*k, *v] for k, v in self.counts.items()]
            o = out(os.getpid(), rows, seen=self.seen)
            (self.census / "out-1.tmp").write_text(json.dumps(o))
            os.replace(self.census / "out-1.tmp", self.census / "out-1.json")
            time.sleep(0.02)

    def server(self) -> Server:
        s = Server.__new__(Server)
        s.base, s.model = f"http://127.0.0.1:{self.port}", "fake"
        return s

    def close(self):
        self.stop.set()
        self.httpd.shutdown()


@pytest.mark.parametrize("prefix_cache", [True, False])
def test_census_walk_against_a_fake_engine(tmp_path, prefix_cache):
    eng = FakeEngine(tmp_path, prefix_cache=prefix_cache)
    try:
        c = tc.Census(eng.server(), tc.Marker(tmp_path))
        ph = c.walk("", 2, "--max-model-len=1")
        c.m.phase("end")
        merged = tc.merge_outputs(c.m.outputs())
    finally:
        eng.close()
    assert not c.errors
    assert ph["p1"]["prompt_tokens"] == pytest.approx(2000, abs=2)
    assert ph["p3"]["completion_tokens"] == 64 and ph["p4"]["completion_tokens"] == 8 * 64
    assert ph["p3"]["steps"] and 55 <= ph["p3"]["steps"] <= 64          # counted from the first token on
    assert ph["p4"]["steps"] and ph["p4"]["steps"] >= 8 * 55
    assert ph["p5"]["prompt_tokens"] == 300
    if prefix_cache:
        assert 17 <= ph["p2"]["uncached_tokens"] <= 63 and ph["p2"]["cached_tokens"] >= 1900
        assert "probes" in ph["p2"]["note"]
    else:
        assert ph["p2"]["note"].startswith("no prefix hit")
        assert ph["p2"]["prompt_tokens"] == 40
    k = merged["kernels"]
    assert k[("vllm.fake", "attn_kernel")]["p1"]["n"] == 40
    # the first token's launches fall before the marker flips: a few of 64 x 3 land in p3pre
    assert 3 * 58 <= k[("vllm.fake", "decode_kernel")]["p3"]["n"] <= 3 * 64
    assert "p3pre" in k[("vllm.fake", "attn_kernel")] and k[("vllm.fake", "attn_kernel")]["p3pre"]["n"] == 28
    assert k[("vllm.fake", "vit_kernel")]["p5"]["n"] == 4
    res = {"recipe": "fake.yaml", "image": "i", "date": "d", "phases": ph, "kernels": tc.kernel_list(merged, ROWS)}
    md = tc.render_matrix([res], ROWS)
    assert "`attn_kernel`" in md and "## p5" in md


def test_census_text_model_skips_the_image_phase(tmp_path):
    eng = FakeEngine(tmp_path, images=False)
    try:
        c = tc.Census(eng.server(), tc.Marker(tmp_path))
        assert c.image("p5", "") == {"skipped": "text model"}
        assert c.image("p5", "--language-model-only") == {"skipped": "text only"}
    finally:
        eng.close()
    assert not c.errors


def test_hook_health():
    ok = out(1, [["p1", "m", "k", 3, 1.5, 0.4, 0.6]])
    assert tc.hook_health([ok]) == ("ok", "")
    assert tc.hook_health([out(1, [])])[0] == "dead"
    assert tc.hook_health([])[0] == "dead"
    untimed = out(1, [["p1", "m", "k", 3, 0.0, 0.0, 0.0]])
    untimed["timing"] = False
    state, detail = tc.hook_health([untimed])
    assert state == "broken" and "no event time" in detail
    bad = {**ok, "errors": 2, "first_error": "KeyError('x')"}
    state, detail = tc.hook_health([bad])
    assert state == "broken" and "KeyError" in detail
    # a process that launched nothing is not held to the timing rule
    assert tc.hook_health([ok, out(2, [])])[0] == "ok"


def test_empty_module_share():
    rows = [["p1", "m", "k", 6, 1, 0, 0], ["p1", "", "k2", 2, 1, 0, 0], ["p1", "", "triton_poi_fused_x", 100, 1, 0, 0]]
    assert tc.empty_module_share([out(1, rows)]) == pytest.approx(2 / 8)


class FakeServer:
    """Stands in for common.Server in census_one: a FakeEngine behind the same
    interface, the census dir taken from the overlay the tool generated."""

    mode = "ok"        # "ok" | "dead" | "untimed" | "startfail"
    instances: list = []

    def __init__(self, recipe, env=None):
        self.recipe, self.env = recipe, env
        overlay = Path(recipe.split("+")[1]).read_text()
        self.census = Path(next(ln for ln in overlay.splitlines() if ln.rstrip().endswith(":/census")).split("- ")[1].split(":/census")[0])
        FakeServer.instances.append(self)
        self.downs = 0

    def __enter__(self):
        if FakeServer.mode == "startfail":
            raise RuntimeError("fake exited during startup:\nValueError: No available memory for the cache blocks.\n...")
        self.engine = FakeEngine(self.census)
        if FakeServer.mode == "dead":
            self.engine.launch = lambda *a: None
        if FakeServer.mode == "untimed":
            eng = self.engine
            eng_launch = eng.launch

            def launch(name, n):
                eng_launch(name, n)
                for c in eng.counts.values():
                    c[1] = 0.0
            eng.launch = launch
        self.inner = self.engine.server()
        return self

    def __exit__(self, *exc):
        if hasattr(self, "engine"):
            self.engine.close()

    def _compose(self, *args, **kw):
        self.downs += 1

    def startup_numbers(self):
        return {"kv_tokens": "123"}

    def logs(self):
        return "libstrix: npu prefill off: no supported GDN projection weights"

    def __getattr__(self, name):          # post, metric, chat, base, model, GREEDY ...
        return getattr(self.inner, name)


@pytest.mark.parametrize("mode,code", [("ok", 0), ("dead", 3), ("untimed", 5), ("startfail", 1)])
def test_census_one_end_to_end(tmp_path, monkeypatch, mode, code):
    monkeypatch.setattr(tc, "Server", FakeServer)
    monkeypatch.setattr(tc, "image_pythonpath", lambda image: "/amdsmi")
    FakeServer.mode, FakeServer.instances = mode, []
    FakeServer.GREEDY = Server.GREEDY
    rc = tc.census_one("raon-1-mini.yaml:GPU_UTIL=0.80", tmp_path, ROWS)
    assert rc == code
    res = json.loads((tmp_path / "raon-1-mini.json").read_text())
    assert res["exit"] == code
    overlay = (tmp_path / "overlay-raon-1-mini.yaml").read_text()
    assert "PYTHONPATH: /amdsmi:/census_hook" in overlay and "STRIX_CENSUS: /census" in overlay
    assert FakeServer.instances[0].env["EXTRA_ARGS"].endswith("--enforce-eager")
    assert "--enable-prompt-tokens-details" in FakeServer.instances[0].env["EXTRA_ARGS"]
    if mode == "ok":
        assert res["hook_alive"] and res["phases"]["p2"]["uncached_tokens"] is not None
        assert res["npu"] == "off (checkpoint)" and res["startup"] == {"kv_tokens": "123"}
        assert any(k["name"] == "attn_kernel" and k["status"] == "unlisted" for k in res["kernels"])
        assert (tmp_path / "matrix.md").exists() is False   # written by main(), not census_one
        tc.write_matrix(tmp_path, ROWS)
        assert "attn_kernel" in (tmp_path / "matrix.md").read_text()
    elif mode in ("dead", "untimed"):
        assert res["hook_error"] and "phases" not in res
    else:
        assert "No available memory" in res["start_error"]
    if mode in ("dead", "untimed", "startfail"):
        pass
