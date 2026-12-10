# SPDX-License-Identifier: GPL-3.0-only
"""Profile cold and warm engine startup phases for a recipe.

Measures wall-clock time to /health at 0.25 s resolution and parses vLLM and
libstrix startup logs into per-phase durations.

    python bench/container/startup_profile.py qwen4-35b-a3b-gptq-int4.yaml --warm
    python bench/container/startup_profile.py qwen4-35b-a3b-gptq-int4.yaml --cold --warm --out /tmp/prof.json
    python bench/container/startup_profile.py qwen4-35b-a3b-gptq-int4.yaml --warm --compare /tmp/base.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from common import Server, parse_target, release_gpu_memory

POLL_INTERVAL_S = 0.25

_TS_RE = re.compile(r"\b(\d{2}-\d{2} \d{2}:\d{2}:\d{2})\b")


def _parse_ts(line: str, year: int) -> float | None:
    m = _TS_RE.search(line)
    if not m:
        return None
    try:
        dt = datetime.strptime(f"{year}-{m.group(1)}", "%Y-%m-%d %H:%M:%S")
        return dt.timestamp()
    except ValueError:
        return None


def parse_startup_log(text: str, total_s: float) -> dict:
    """Extract phase timings and startup metadata from container logs."""
    lines = text.splitlines()
    year = datetime.now().year

    first_ts: float | None = None
    milestones: dict[str, float] = {}

    weight_load_times: list[float] = []
    model_load_total_s: float | None = None
    weights_gib: float | None = None
    dynamo_times: list[float] = []
    compile_times: list[float] = []
    profile_times: list[float] = []
    cudagraph_times: list[float] = []
    cudagraph_gib: float | None = None
    cudagraph_counts: list[int] = []
    engine_init_s: float | None = None
    startup_plan_applied = False
    startup_plan_saved = False
    mm_profiling_skipped = False
    trimmed_cudagraphs: str | None = None
    dense_w8_stats: str | None = None

    def mark(key: str, ts: float | None) -> None:
        if ts is not None and key not in milestones:
            milestones[key] = ts

    for line in lines:
        ts = _parse_ts(line, year)
        if ts is not None and first_ts is None:
            first_ts = ts

        if "(APIServer" in line:
            mark("api_first", ts)
        if "libstrix: plugin registered" in line:
            mark("plugin_registered", ts)
        if "Initializing a V1 LLM engine" in line:
            mark("engine_init", ts)
        if "Starting to load model" in line or "Loading safetensors checkpoint shards" in line:
            mark("weights_start", ts)
        if "Loading weights took" in line:
            mark("weights_end", ts)
        if "Memory profiling takes" in line:
            mark("profile_end", ts)
        if "Applying persisted startup plan" in line:
            startup_plan_applied = True
            mark("startup_plan_applied", ts)
        if "Saved startup plan to" in line:
            startup_plan_saved = True
        if "skipping the multimodal encoder profiling pass" in line:
            mm_profiling_skipped = True
        if "Graph capturing finished in" in line:
            mark("cudagraph_end", ts)
        if "Application startup complete" in line or "Starting vLLM API server" in line:
            mark("api_ready", ts)

        if m := re.search(r"Loading weights took ([\d.]+) seconds", line):
            weight_load_times.append(float(m.group(1)))
        if m := re.search(r"Model loading took ([\d.]+) GiB memory and ([\d.]+) seconds", line):
            weights_gib = float(m.group(1))
            model_load_total_s = float(m.group(2))
        elif m := re.search(r"Model loading took ([\d.]+) GiB", line):
            weights_gib = float(m.group(1))
        if m := re.search(r"Dynamo bytecode transform time:\s*([\d.]+)\s*s", line):
            dynamo_times.append(float(m.group(1)))
        if m := re.search(r"torch\.compile takes\s*([\d.]+)\s*s", line):
            compile_times.append(float(m.group(1)))
        elif m := re.search(r"torch\.compile took\s*([\d.]+)\s*s", line):
            compile_times.append(float(m.group(1)))
        if m := re.search(r"Memory profiling takes\s*([\d.]+)\s*seconds", line):
            profile_times.append(float(m.group(1)))
        if m := re.search(r"Graph capturing finished in\s*([\d.]+)\s*secs,\s*took\s*([\d.]+)\s*GiB", line):
            cudagraph_times.append(float(m.group(1)))
            cudagraph_gib = float(m.group(2))
        if m := re.search(r"init engine \([^)]*\) took ([\d.]+) s", line):
            engine_init_s = float(m.group(1))
        if m := re.search(r"Capturing CUDA graphs.*?(\d+)\s+sizes", line):
            cudagraph_counts.append(int(m.group(1)))
        if m := re.search(r"libstrix: trimmed cudagraph_capture_sizes.*", line):
            trimmed_cudagraphs = m.group(0)
        if m := re.search(r"libstrix: dense_w8.*", line):
            dense_w8_stats = m.group(0)

    def delta(a: str, b: str) -> float | None:
        if a in milestones and b in milestones:
            dt = milestones[b] - milestones[a]
            # Handle midnight wrap if needed.
            if dt < -43200:
                dt += 86400
            return round(max(0.0, dt), 2)
        return None

    boot_to_plugin = None
    if first_ts is not None and "plugin_registered" in milestones:
        boot_to_plugin = round(max(0.0, milestones["plugin_registered"] - first_ts), 2)

    boot_to_engine = None
    if first_ts is not None and "engine_init" in milestones:
        boot_to_engine = round(max(0.0, milestones["engine_init"] - first_ts), 2)

    # Compile + Inductor window: between weights_end (or engine_init) and
    # cudagraph_end minus profile & cudagraph capture, or explicit Dynamo/compile timers.
    compile_window_s = None
    if "weights_end" in milestones:
        end_key = "profile_end" if "profile_end" in milestones else (
            "cudagraph_end" if "cudagraph_end" in milestones else None
        )
        if end_key is not None:
            raw = delta("weights_end", end_key)
            if raw is not None:
                sub = sum(profile_times) + (sum(cudagraph_times) if end_key == "cudagraph_end" else 0.0)
                compile_window_s = round(max(0.0, raw - sub), 2)

    return {
        "total_s": round(total_s, 2),
        "api_to_engine_s": delta("api_first", "engine_init"),
        "boot_to_plugin_s": boot_to_plugin,
        "boot_to_engine_s": boot_to_engine,
        "engine_to_weights_s": delta("engine_init", "weights_start"),
        "weight_load_s": round(sum(weight_load_times), 2) if weight_load_times else delta("weights_start", "weights_end"),
        "model_load_total_s": model_load_total_s,
        "dynamo_s": round(sum(dynamo_times), 2) if dynamo_times else None,
        "torch_compile_s": round(sum(compile_times), 2) if compile_times else None,
        "post_weights_compile_s": compile_window_s,
        "profile_s": round(sum(profile_times), 2) if profile_times else (0.0 if startup_plan_applied else None),
        "cudagraph_s": round(sum(cudagraph_times), 2) if cudagraph_times else None,
        "engine_init_s": engine_init_s,
        "cudagraph_counts": cudagraph_counts,
        "cudagraph_gib": cudagraph_gib,
        "weights_gib": weights_gib,
        "startup_plan_applied": startup_plan_applied,
        "startup_plan_saved": startup_plan_saved,
        "mm_profiling_skipped": mm_profiling_skipped,
        "trimmed_cudagraphs": trimmed_cudagraphs,
        "dense_w8_stats": dense_w8_stats,
    }


class FastPollServer(Server):
    """Server that polls /health every 0.25 s and records exact startup latency."""

    def __init__(self, recipe: str, env: dict[str, str] | None = None, timeout: int = 2400):
        super().__init__(recipe, env, timeout=timeout)
        self.startup_s: float = 0.0

    def __enter__(self) -> FastPollServer:
        from common import gpu_busy

        busy = gpu_busy()
        if busy and not os.environ.get("STRIX_TEST_FORCE"):
            sys.exit(f"GPU in use by {', '.join(busy)}; stop it or set STRIX_TEST_FORCE=1")
        self._compose("down", "--remove-orphans", check=False)
        release_gpu_memory()
        t0 = time.monotonic()
        self._compose("up", "-d")
        while time.monotonic() - t0 < self.timeout:
            try:
                urllib.request.urlopen(self.base + "/health", timeout=2)
                self.startup_s = time.monotonic() - t0
                break
            except Exception:  # noqa: BLE001
                pass
            if not self._compose("ps", "-q").stdout.strip():
                lines = self.logs().splitlines()
                errors = [ln for ln in lines if re.search(r"\b\w*(Error|Exception)\b:", ln)][:6]
                tail = "\n".join(errors + ["..."] + lines[-12:])
                self.__exit__(None, None, None)
                raise RuntimeError(f"{self.recipe} exited during startup:\n{tail}")
            time.sleep(POLL_INTERVAL_S)
        else:
            self.__exit__(None, None, None)
            raise RuntimeError(f"{self.recipe} not healthy after {self.timeout} s")
        self.model = self.get("/v1/models")["data"][0]["id"]
        return self


def run_once(target: str, mode: str, log_out: str | None = None) -> dict:
    recipe, env = parse_target(target)
    if mode == "cold":
        env = {**env, "CACHE_TMPFS": "1"}
    else:
        env = {**env, "CACHE_TMPFS": "0"}
    with FastPollServer(recipe, env) as s:
        logs = s.logs()
        if log_out:
            Path(log_out).write_text(logs)
        parsed = parse_startup_log(logs, s.startup_s)
        parsed.update(s.startup_numbers())
        parsed["recipe"] = target
        parsed["mode"] = mode
        parsed["image"] = s.env.get("IMAGE", "strix-vllm:test")
        return parsed


def _fmt(v: object) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.2f}s"
    return str(v)


def print_result(res: dict, ref: dict | None = None) -> None:
    print(f"\n=== {res['recipe']} ({res['mode']}, image={res['image']}) ===")
    fields = [
        ("total_s", "Total (/health)"),
        ("api_to_engine_s", "APIServer -> EngineCore"),
        ("weight_load_s", "Weight load (safetensors)"),
        ("model_load_total_s", "Model load total (incl. repack)"),
        ("dynamo_s", "Dynamo transform"),
        ("torch_compile_s", "torch.compile"),
        ("profile_s", "Memory profile"),
        ("cudagraph_s", "HIP graph capture"),
        ("engine_init_s", "Engine init (compile+prof+cg)"),
    ]
    for key, label in fields:
        val = res.get(key)
        delta_str = ""
        if ref is not None and isinstance(val, (int, float)) and isinstance(ref.get(key), (int, float)):
            diff = val - ref[key]
            pct = (diff / ref[key] * 100.0) if ref[key] else 0.0
            delta_str = f"  ({diff:+.2f}s / {pct:+.1f}%)"
        print(f"  {label:<28s} {_fmt(val):>10s}{delta_str}")
    print(
        f"  plan_applied={res['startup_plan_applied']}  "
        f"plan_saved={res['startup_plan_saved']}  "
        f"mm_skip={res['mm_profiling_skipped']}  "
        f"weights={res.get('weights_gib') or '-'} GiB  "
        f"kv={res.get('kv_gib') or '-'} GiB"
    )
    if res.get("trimmed_cudagraphs"):
        print(f"  {res['trimmed_cudagraphs']}")
    if res.get("dense_w8_stats"):
        print(f"  {res['dense_w8_stats']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Profile cold/warm vLLM + libstrix startup.")
    ap.add_argument("target", help="recipe.yaml[:ENV=VAL,...]")
    ap.add_argument("--warm", action="store_true", help="Run warm startup (uses CACHE)")
    ap.add_argument("--cold", action="store_true", help="Run cold startup (fresh temp CACHE)")
    ap.add_argument("--warmup-runs", type=int, default=0,
                    help="Extra warm runs before recording --warm (populates cache/plan)")
    ap.add_argument("--out", help="Write JSON result(s) to file")
    ap.add_argument("--compare", help="Compare against baseline JSON from --out")
    ap.add_argument("--log-dir", help="Optional directory to save raw container startup logs")
    args = ap.parse_args()

    modes = []
    if args.cold:
        modes.append("cold")
    if args.warm or not args.cold:
        modes.append("warm")

    refs: dict[str, dict] = {}
    if args.compare:
        loaded = json.loads(Path(args.compare).read_text())
        if isinstance(loaded, list):
            refs = {r["mode"]: r for r in loaded}
        elif isinstance(loaded, dict):
            refs = {loaded.get("mode", "warm"): loaded}

    results = []
    for mode in modes:
        if mode == "warm" and args.warmup_runs > 0:
            for i in range(args.warmup_runs):
                print(f"[warmup {i + 1}/{args.warmup_runs}] {args.target} ...", file=sys.stderr, flush=True)
                run_once(args.target, "warm")
        log_path = None
        if args.log_dir:
            Path(args.log_dir).mkdir(parents=True, exist_ok=True)
            safe = re.sub(r"[^a-zA-Z0-9._-]", "_", args.target)
            log_path = str(Path(args.log_dir) / f"{safe}.{mode}.log")
        res = run_once(args.target, mode, log_out=log_path)
        results.append(res)
        print_result(res, refs.get(mode))

    if args.out:
        payload = results[0] if len(results) == 1 else results
        Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
