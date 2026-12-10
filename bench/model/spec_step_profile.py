# SPDX-License-Identifier: GPL-3.0-only
"""Where a speculative decoding step's time goes, measured in one engine.

Builds one in-process `vllm.LLM` from a recipe (a draft recipe such as
raon-1-mini-dflash2), runs greedy single-stream decodes after each --depths
context, and times every engine step with CUDA events recorded around the
model runner's phases (no host sync inside the step, so the timing does not
change the overlap it measures):

| segment | GPU time between |
| --- | --- |
| prep | execute_model entry .. target graph replay (input copies, prepare kernels) |
| target | the target's FULL graph replay (verify of 1 + k tokens per request) |
| sample | runner.sample: logits, rejection sampling |
| post | sample end .. propose (postprocess_sampled, prepare_propose) |
| draft_prep | propose entry .. draft graph replay (aux staging, prepare_dflash_inputs, metadata) |
| draft | the draft's FULL graph replay (fc + context K/V, draft layers, head, selector) |
| draft_tail | draft graph end .. propose exit |
| tail | propose exit .. sample_tokens exit |
| gap | sample_tokens exit .. next execute_model entry (GPU idle waiting on the host) |

plus the host time of execute_model and sample_tokens. Only decode steps
(every request scheduled 1 + k tokens, both graphs replayed) count; medians
over --decode-steps per depth. The acceptance comes from vLLM's spec-decode
counters.

--micro then times the draft's parts alone, each captured in a CUDA graph
and replayed (graphs, not repeated eager launches: small kernels look several
times slower eagerly), at the shapes of one request's step: fc on 1 + k
rows of the target taps, the context K/V projection, one draft layer's
linears (x number of layers), the grouped conv, the draft head with top-k
(and the head GEMM alone), torch.topk over the vocabulary, the selector's
edge scores, and the target head at 1 + k rows; dense_w8 layers both on
their int8 copy and on bf16 (the copy hidden for the call). With this
checkout's python/strix_vllm/draft_head.py it also times the int4 shortlist
head (STRIX_DRAFT_HEAD_W4) at each group.

    VLLM_ENABLE_V1_MULTIPROCESSING=0 IMAGE=strix-vllm:raon8 MODELS=/mnt/8tb-usb/models \\
    STRIX_WIKITEXT=/path/to/wikitext bench/container/run.sh \\
      python bench/model/spec_step_profile.py --recipe raon-1-mini-dflash2 \\
        --depths 2048,32768 --decode-steps 128 --micro \\
        --text-file /wikitext/wikitext-2-raw/wiki.test.raw --gpu-util 0.60 \\
        --out /work/profiles/raon-1-mini/round9/step_profile.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hot_ab_util as util
from text_prompts import TextPrompts

BW_GBS = 240.0  # LPDDR5X-8000 practical read bandwidth used for floors
SEGMENTS = ("prep", "target", "sample", "post", "draft_prep", "draft", "draft_tail",
            "tail", "gap")


def _live_objects() -> list:
    """gc.get_objects(), including what gc.freeze() moved out of its view
    (vLLM freezes the heap after engine start)."""
    import gc

    frozen = gc.get_freeze_count()
    if frozen:
        gc.unfreeze()
    try:
        return gc.get_objects()
    finally:
        if frozen:
            gc.freeze()


def find_runner():
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    for o in _live_objects():
        if isinstance(o, GPUModelRunner):
            return o
    raise SystemExit("no GPUModelRunner in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0?)")


class StepTimer:
    """CUDA events around the runner's phases; one dict per engine step."""

    def __init__(self, runner):
        import torch

        self.torch = torch
        self.runner = runner
        self.on = False
        self.steps: list[dict] = []
        self.cur: dict | None = None
        self.undo: list = []

    def ev(self, name: str, first: bool = False) -> None:
        if self.cur is not None:
            if first and name in self.cur["ev"]:
                return
            e = self.torch.cuda.Event(enable_timing=True)
            e.record()
            self.cur["ev"][name] = e

    def _wrap(self, obj, attr: str, before=None, after=None) -> None:
        fn = getattr(obj, attr)
        had = attr in vars(obj)

        def wrapped(*a, **kw):
            if self.on and before is not None:
                before(a, kw)
            out = fn(*a, **kw)
            if self.on and after is not None:
                after(a, kw, out)
            return out

        setattr(obj, attr, wrapped)
        self.undo.append((obj, attr, fn, had))

    def install(self) -> None:
        r = self.runner
        spec = r.speculator

        def exec_before(a, kw):
            so = a[0] if a else kw.get("scheduler_output")
            if self.cur is not None:  # a step that never reached sample_tokens
                self.steps.append(self.cur)
            self.cur = {"ev": {}, "flags": set(), "cpu": {}, "t0": time.perf_counter(),
                        "tokens": int(getattr(so, "total_num_scheduled_tokens", -1)),
                        "reqs": len(getattr(so, "num_scheduled_tokens", {}) or {})}
            self.ev("exec_start")

        def exec_after(a, kw, out):
            if self.cur is not None:
                self.cur["cpu"]["execute_model"] = time.perf_counter() - self.cur["t0"]

        def st_before(a, kw):
            if self.cur is not None:
                self.cur["t1"] = time.perf_counter()

        def st_after(a, kw, out):
            if self.cur is None:
                return
            self.ev("st_end")
            self.cur["cpu"]["sample_tokens"] = time.perf_counter() - self.cur.get("t1", 0.0)
            self.steps.append(self.cur)
            self.cur = None

        def mark(name, flag=None, first=False):
            def f(a, kw, out=None):
                self.ev(name, first)
                if flag and self.cur is not None:
                    self.cur["flags"].add(flag)
                    self.cur["n_" + flag] = self.cur.get("n_" + flag, 0) + 1
            return f

        self._wrap(r, "execute_model", exec_before, exec_after)
        self._wrap(r, "sample_tokens", st_before, st_after)
        self._wrap(r, "sample", mark("sample_start"), mark("sample_end"))
        if r.cudagraph_manager is not None:
            self._wrap(r.cudagraph_manager, "run_fullgraph", mark("tgt_start"),
                       mark("tgt_end", "target_graph"))
        if spec is not None:
            self._wrap(spec, "propose", mark("prop_start"), mark("prop_end"))
            # DFlash / DFlash 2: one query graph. MTP and other autoregressive
            # drafts: a first pass over 1 + k rows, then one graph per extra
            # draft token; draft spans the first start to the last end.
            for attr in ("query_cudagraph_manager", "prefill_cudagraph_manager",
                         "decode_cudagraph_manager", "cudagraph_manager"):
                qm = getattr(spec, attr, None)
                if qm is not None and hasattr(qm, "run_fullgraph"):
                    self._wrap(qm, "run_fullgraph", mark("draft_start", first=True),
                               mark("draft_end", "draft_graph"))

    def remove(self) -> None:
        for obj, attr, fn, had in reversed(self.undo):
            if had:
                setattr(obj, attr, fn)
            else:
                delattr(obj, attr)
        self.undo.clear()

    def collect(self, tokens_per_step: int) -> list[dict]:
        """Per decode step, ms per segment (needs a synchronize first)."""
        self.torch.cuda.synchronize()
        out = []
        steps = self.steps
        order = [("exec_start", "tgt_start", "prep"), ("tgt_start", "tgt_end", "target"),
                 ("sample_start", "sample_end", "sample"), ("sample_end", "prop_start", "post"),
                 ("prop_start", "draft_start", "draft_prep"),
                 ("draft_start", "draft_end", "draft"), ("draft_end", "prop_end", "draft_tail"),
                 ("prop_end", "st_end", "tail")]
        self.coverage = {"decode_steps": 0, "target_graph": 0, "draft_graph": 0}
        for i, s in enumerate(steps):
            ev = s["ev"]
            if s["reqs"] <= 0 or s["tokens"] != s["reqs"] * tokens_per_step:
                continue
            self.coverage["decode_steps"] += 1
            for f in ("target_graph", "draft_graph"):
                self.coverage[f] += f in s["flags"]
            if not {"target_graph", "draft_graph"} <= s["flags"]:
                continue
            row = {"reqs": s["reqs"], "tokens": s["tokens"],
                   "draft_graphs": s.get("n_draft_graph", 0)}
            for a, b, name in order:
                if a in ev and b in ev:
                    row[name] = ev[a].elapsed_time(ev[b])
            nxt = steps[i + 1]["ev"] if i + 1 < len(steps) else {}
            if "st_end" in ev and "exec_start" in nxt:
                row["gap"] = ev["st_end"].elapsed_time(nxt["exec_start"])
                row["step"] = ev["exec_start"].elapsed_time(nxt["exec_start"])
            row["cpu_execute_model"] = s["cpu"].get("execute_model", float("nan")) * 1e3
            row["cpu_sample_tokens"] = s["cpu"].get("sample_tokens", float("nan")) * 1e3
            out.append(row)
        return out


def med(rows: list[dict], key: str) -> float:
    xs = [r[key] for r in rows if key in r]
    return statistics.median(xs) if xs else float("nan")


# --- component microbench ---------------------------------------------------


def graph_ms(torch, fn, iters: int = 50) -> float:
    """ms per call of `fn` captured in a CUDA graph and replayed."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        g.replay()
    b.record()
    b.synchronize()
    ms = a.elapsed_time(b) / iters
    del g
    return ms


class hide_w8:
    """Hides a layer's dense_w8 copy (bf16 path) for the duration."""

    def __init__(self, layer):
        self.layer = layer

    def __enter__(self):
        self.saved = vars(self.layer).pop("_strix_w8", None)

    def __exit__(self, *exc):
        if self.saved is not None:
            self.layer._strix_w8 = self.saved


def micro(runner, k: int, out: dict) -> None:
    import torch

    spec = runner.speculator
    draft = spec.model
    target = runner.model
    dev = torch.device("cuda")
    dt = torch.bfloat16
    q = k + 1
    rows_out: list[dict] = []

    def add(name, fn, weight_bytes=0, layers=1, w8_layer=None):
        rec = {"name": name, "layers": layers}
        with torch.inference_mode():
            rec["ms"] = graph_ms(torch, fn) * layers
            if w8_layer is not None and getattr(w8_layer, "_strix_w8", None) is not None:
                with hide_w8(w8_layer):
                    rec["ms_bf16"] = graph_ms(torch, fn) * layers
        if weight_bytes:
            rec["floor_ms"] = weight_bytes * layers / (BW_GBS * 1e6)
        rows_out.append(rec)
        print(f"MICRO {name:<34} {rec['ms']:8.3f} ms"
              + (f"  bf16 {rec['ms_bf16']:8.3f}" if "ms_bf16" in rec else "")
              + (f"  floor {rec['floor_ms']:7.3f}" if "floor_ms" in rec else ""), flush=True)

    def w8_bytes(layer):
        w8 = getattr(layer, "_strix_w8", None)
        if w8 is None:
            return layer.weight.numel() * layer.weight.element_size()
        return w8[0].numel() + w8[1].numel() * w8[1].element_size()

    inner = draft.model
    nl = len(inner.layers)
    hid = inner.config.hidden_size
    with torch.inference_mode():
        if getattr(inner, "use_aux_hidden_state", False):
            fc = inner.fc
            x_fc = torch.randn(q, fc.input_size, device=dev, dtype=dt)
            add(f"fc [{q}x{fc.input_size}]", lambda: fc(x_fc), w8_bytes(fc), 1, fc)
        h_ctx = torch.randn(q, hid, device=dev, dtype=dt)
        pos = torch.arange(1000, 1000 + q, device=dev, dtype=torch.int64)
        kvw = getattr(inner, "_fused_kv_weight", None)
        add("context K/V (norm, fused GEMM, rope)",
            lambda: draft.precompute_and_store_context_kv(h_ctx, pos, None),
            0 if kvw is None else kvw.numel() * kvw.element_size())
        layer = inner.layers[0]
        x_h = torch.randn(q, hid, device=dev, dtype=dt)
        mlp = layer.mlp
        x_i = torch.randn(q, mlp.down_proj.input_size, device=dev, dtype=dt)
        attn = layer.self_attn
        x_o = torch.randn(q, attn.o_proj.input_size, device=dev, dtype=dt)
        for name, mod, x in (("qkv_proj", attn.qkv_proj, x_h), ("o_proj", attn.o_proj, x_o),
                             ("gate_up_proj", mlp.gate_up_proj, x_h),
                             ("down_proj", mlp.down_proj, x_i)):
            add(f"layer {name} x{nl}", lambda m=mod, x=x: m(x), w8_bytes(mod), nl, mod)
        for cname in ("attention_conv", "mlp_conv"):
            conv = getattr(layer, cname, None)
            if conv is None:
                continue
            kp = conv.kernel_projection
            add(f"layer {cname}.kernel_projection x{nl}", lambda kp=kp: kp(x_h),
                w8_bytes(kp), nl, kp)
            add(f"layer {cname} prepare+finish x{nl}",
                lambda conv=conv: conv.finish(*conv.prepare(x_h)), 0, nl)
        head = draft.lm_head
        x_k = torch.randn(k, hid, device=dev, dtype=dt)
        if hasattr(draft, "compute_candidates"):
            add(f"draft head + top-k [{k} rows]", lambda: draft.compute_candidates(x_k),
                w8_bytes(head), 1, head)
        add(f"head GEMM only [{k} rows]",
            lambda: head.quant_method.apply(head, x_k), w8_bytes(head), 1, head)
        logits = torch.randn(k, head.weight.shape[0], device=dev, dtype=dt)
        sel = getattr(inner, "candidate_selector", None)
        top_k = int(sel.top_k) if sel is not None else 16
        add(f"torch.topk({top_k}) over vocab [{k} rows]",
            lambda: torch.topk(logits, top_k, dim=-1))
        if sel is not None:
            ids = torch.randint(0, head.weight.shape[0], (1, k, top_k), device=dev)
            un = torch.randn(1, k, top_k, device=dev, dtype=torch.float32)
            hs = torch.randn(1, k, hid, device=dev, dtype=dt)
            anchor = torch.randint(0, head.weight.shape[0], (1,), device=dev)
            hp = sel.hidden_projection
            add("selector projection + edge scores",
                lambda: torch.ops.vllm.dflash2_score_edges(
                    sel.predecessor_codebook, sel.successor_codebook, ids, un,
                    hp(hs.flatten(0, 1)).view(1, k, -1), anchor))
        t_head = getattr(target, "lm_head", None)
        if t_head is not None and t_head is not head:
            x_q = torch.randn(q, hid, device=dev, dtype=dt)
            add(f"target head [{q} rows]", lambda: t_head.quant_method.apply(t_head, x_q),
                w8_bytes(t_head), 1, t_head)
        elif t_head is not None:
            x_q = torch.randn(q, hid, device=dev, dtype=dt)
            add(f"shared head, verify [{q} rows]",
                lambda: t_head.quant_method.apply(t_head, x_q), w8_bytes(t_head), 1, t_head)

        # The int4 shortlist head of this checkout (not in older images).
        if hasattr(draft, "compute_candidates") and head.weight.dtype == dt:
            try:
                sys.path.insert(0, str(HERE / "hot_candidates"))
                from _checkout import load_module

                dh = load_module("python/strix_vllm/draft_head.py", "strix_hot_draft_head")
            except Exception as e:  # noqa: BLE001
                print(f"MICRO int4 head skipped: {e}")
                dh = None
            if dh is not None and hasattr(torch.ops.strix, "w4a16_skinny_gemm"):
                for g in dh.W4_GROUPS:
                    undo = dh.install_w4_head(draft, head, g, dh.DEFAULT_W4_K)
                    if undo is None:
                        continue
                    try:
                        packed, scales = draft._strix_draft_head_w4
                        nbytes = packed.numel() + scales.numel() * scales.element_size()
                        add(f"draft head int4 g{g} shortlist {dh.DEFAULT_W4_K} + top-k",
                            lambda: draft.compute_candidates(x_k), nbytes)
                        # Candidate sets against the int8 and the bf16 head on
                        # random rows (flatter logits than real hidden states).
                        xs = torch.randn(k * 21, hid, device=dev, dtype=dt) * 2

                        def cand_ids(xs=xs):
                            return torch.cat([draft.compute_candidates(xs[i:i + k])[0]
                                              for i in range(0, xs.shape[0], k)]).sort(-1).values

                        ids4 = cand_ids()
                        undo()
                        ids8 = cand_ids()
                        with hide_w8(head):
                            ids16 = cand_ids()
                        rows_out[-1]["same_candidates_vs_int8"] = float(
                            (ids4 == ids8).all(-1).float().mean())
                        rows_out[-1]["same_candidates_vs_bf16"] = float(
                            (ids4 == ids16).all(-1).float().mean())
                        rows_out[-1]["int8_same_as_bf16"] = float(
                            (ids8 == ids16).all(-1).float().mean())
                    finally:
                        if "_strix_draft_head_w4" in vars(draft):
                            undo()
                    torch.cuda.empty_cache()
    out["micro"] = rows_out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--depths", default="2048,32768")
    ap.add_argument("--decode-steps", type=int, default=128)
    ap.add_argument("--text-file")
    ap.add_argument("--chat", action="store_true",
                    help="the 16 chat prompts of bench/container/spec_speed.py (greedy, "
                         "thinking off, up to --decode-steps tokens, stops at EOS) "
                         "instead of --depths")
    ap.add_argument("--concurrency", default="1",
                    help="requests started together (comma list); prompts run in "
                         "groups of that many")
    ap.add_argument("--spec-config",
                    help="JSON speculative config replacing the recipe's (keys merged "
                         "over it when it starts with '+', e.g. '+{\"num_speculative_tokens\": 3}')")
    ap.add_argument("--gpu-util", type=float)
    ap.add_argument("--max-model-len", type=int)
    ap.add_argument("--micro", action="store_true", help="also time the draft's parts")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        raise SystemExit("set VLLM_ENABLE_V1_MULTIPROCESSING=0: the timers run in-process")

    kwargs, env = util.recipe_llm_kwargs(args.recipe)
    os.environ.update(env)
    if env.get("REPLAYSSM") == "1" and kwargs.get("speculative_config"):
        kwargs["use_replayssm"] = True  # docker/entrypoint.sh adds --use-replayssm
    if args.spec_config:
        if args.spec_config.startswith("+"):
            base = kwargs.get("speculative_config") or {}
            if isinstance(base, str):
                base = json.loads(base)
            kwargs["speculative_config"] = {**base, **json.loads(args.spec_config[1:])}
        else:
            kwargs["speculative_config"] = json.loads(args.spec_config)
    if args.gpu_util is not None:
        kwargs["gpu_memory_utilization"] = args.gpu_util
    if args.max_model_len is not None:
        kwargs["max_model_len"] = args.max_model_len
    kwargs.update(enable_prefix_caching=False, disable_log_stats=False)

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(**kwargs)
    cfg = llm.llm_engine.vllm_config
    spec_cfg = cfg.speculative_config
    k = (spec_cfg.num_speculative_tokens or 0) if spec_cfg else 0
    runner = find_runner()
    tok = llm.get_tokenizer()
    text = TextPrompts(tok, args.text_file, seed=0) if args.text_file else None

    def prompt(depth: int, i: int = 0) -> list[int]:
        if text is not None:
            return text.batch(1, depth)[0]
        import random

        rng = random.Random(depth * 1000 + i)
        return [rng.randrange(1000, 150000) for _ in range(depth)]

    def counts() -> tuple[float, float, list[float]]:
        d = a = 0.0
        pos: list[float] = []
        for m in llm.get_metrics():
            if m.name == "vllm:spec_decode_num_drafts":
                d += getattr(m, "value", 0.0)
            elif m.name == "vllm:spec_decode_num_accepted_tokens":
                a += getattr(m, "value", 0.0)
            elif m.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
                vals = list(getattr(m, "values", []))
                pos = [x + y for x, y in zip(pos, vals)] if pos else [float(v) for v in vals]
        return d, a, pos

    # Warm up: Triton kernels compile on first use.
    llm.generate([TokensPrompt(prompt_token_ids=prompt(512))],
                 SamplingParams(max_tokens=16, temperature=0.0, ignore_eos=True), use_tqdm=False)

    if args.chat:
        sys.path.insert(0, str(HERE.parent / "container"))
        from spec_speed import PROMPTS as CHAT

        workloads = [("chat", None)]
        sp = SamplingParams(max_tokens=args.decode_steps, temperature=0.0)
    else:
        workloads = [(str(int(x)), int(x)) for x in args.depths.split(",") if x]
        sp = SamplingParams(max_tokens=1 + args.decode_steps, temperature=0.0, ignore_eos=True)

    def run_group(depth, idx: list[int]):
        if depth is None:
            convs = [[{"role": "user", "content": CHAT[i]}] for i in idx]
            return llm.chat(convs, sp, use_tqdm=False,
                            chat_template_kwargs={"enable_thinking": False})
        return llm.generate([TokensPrompt(prompt_token_ids=prompt(depth, i)) for i in idx],
                            sp, use_tqdm=False)

    timer = StepTimer(runner)
    timer.install()
    result: dict = {"recipe": args.recipe, "k": k, "image": os.environ.get("STRIX_HOT_IMAGE"),
                    "runs": {}}
    levels = [int(x) for x in args.concurrency.split(",") if x]
    try:
        for name, depth in workloads:
            for n in levels:
                n_prompts = len(CHAT) if depth is None else n
                groups = [list(range(i, min(i + n, n_prompts)))
                          for i in range(0, n_prompts, n)]
                timer.steps.clear()
                d0, a0, p0 = counts()
                timer.on = True
                t0 = time.perf_counter()
                outs = []
                for g in groups:
                    outs += run_group(depth, g)
                wall = time.perf_counter() - t0
                timer.on = False
                d1, a1, p1 = counts()
                rows = timer.collect(1 + k)
                toks = sum(len(o.outputs[0].token_ids) for o in outs)
                acc = 1 + (a1 - a0) / (d1 - d0) if d1 > d0 else float("nan")
                by_pos = [round((y - x) / (d1 - d0), 4) for x, y in zip(p0, p1)] \
                    if d1 > d0 and p1 else []
                full = [r for r in rows if r["reqs"] == n] or rows
                summ = {seg: med(full, seg) for seg in SEGMENTS + ("step",)}
                summ.update(cpu_execute_model=med(full, "cpu_execute_model"),
                            cpu_sample_tokens=med(full, "cpu_sample_tokens"),
                            step_mean=statistics.fmean(r["step"] for r in full if "step" in r)
                            if any("step" in r for r in full) else float("nan"),
                            draft_graphs=med(full, "draft_graphs"),
                            accept=acc, accept_by_pos=by_pos, tokens=toks,
                            tok_s=toks / wall, wall_s=wall,
                            steps_at_n=len([r for r in rows if r["reqs"] == n]),
                            decode_steps_timed=len(rows), coverage=dict(timer.coverage))
                key = f"{name}@{n}"
                result["runs"][key] = {"summary": summ, "steps": rows}
                print(f"STEP {key} steps={len(rows)} (at n: {summ['steps_at_n']}) "
                      f"accept={acc:.3f} by_pos={by_pos} tok/s={toks / wall:.1f} "
                      f"step={summ['step']:.3f} ms (mean {summ['step_mean']:.3f}) "
                      f"coverage={timer.coverage}", flush=True)
                for seg in SEGMENTS:
                    print(f"STEP   {seg:<11} {summ[seg]:8.3f} ms", flush=True)
                print(f"STEP   host execute_model {summ['cpu_execute_model']:.3f} ms, "
                      f"sample_tokens {summ['cpu_sample_tokens']:.3f} ms", flush=True)
    finally:
        timer.remove()

    if args.micro and runner.speculator is not None:
        micro(runner, k, result)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
