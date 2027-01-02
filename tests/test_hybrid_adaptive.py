# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only unit tests for batch-uniform hybrid adaptive verification (Sprint 05).

Covers:
  * Config parsing, env precedence, and candidate width grids across hybrid
    families (NemoChonk MTP=2, Qwen4/Raon-1 K=3, LFM2.5 DSpark=4,
    Qwen3.6/Qwen3.8/MiniCPM-V-4.7 DFlash2=7).
  * Cost-model width selection across B=1, 4, 8 and low/medium/high acceptance
    rates (both analytical roofline and hardware-profiled StepTimingSample fits).
  * Dynamic shrinkage & expansion with right-censored MLE recovery, zero-width
    probing, per-request tracking, and anti-thrashing hysteresis.
  * CUDA-graph capture safety (zero host syncs / `.item()` calls, UNIFORM_BATCH
    query lengths, MTP/EAGLE fused graph specialization).
  * Exact greedy equivalence (0 token divergences vs static verification).
  * Compatibility with strix-vllm @ 2bb41ee495's
    GPUModelRunner._get_num_drafted_and_verified(self, input_batch, num_sampled)
    and suffix_cascade composition.
"""

from __future__ import annotations

import ast
import dataclasses
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import strix_vllm
from strix_vllm import hybrid_adaptive as ha
from strix_vllm.hybrid_adaptive import (
    AcceptanceTracker,
    AsyncConfidenceBridge,
    HybridAdaptiveConfig,
    HybridAdaptiveController,
    UniformVerifyCostModel,
    _HybridAdaptiveWidthLookup,
    default_candidate_widths,
    parse_config,
    resolve_candidate_widths,
)


# ---------------------------------------------------------------------------
# 1. Config parsing & candidate width grids
# ---------------------------------------------------------------------------


def test_parse_config_env_precedence():
    # Off by default when neither STRIX_ENABLE nor STRIX_HYBRID_ADAPTIVE is set.
    assert parse_config(env={}) is None
    assert parse_config(env={"STRIX_HYBRID_ADAPTIVE": "0"}) is None
    assert parse_config(env={"STRIX_HYBRID_ADAPTIVE": "off"}) is None

    # Opt-in via STRIX_ENABLE=hybrid_adaptive.
    cfg = parse_config(env={"STRIX_ENABLE": "dense_w8,hybrid_adaptive"})
    assert cfg == HybridAdaptiveConfig()

    # Explicit STRIX_HYBRID_ADAPTIVE=0 overrides STRIX_ENABLE=hybrid_adaptive.
    assert (
        parse_config(
            env={"STRIX_ENABLE": "hybrid_adaptive", "STRIX_HYBRID_ADAPTIVE": "0"}
        )
        is None
    )

    # STRIX_DISABLE always wins.
    assert (
        parse_config(
            env={
                "STRIX_ENABLE": "hybrid_adaptive",
                "STRIX_HYBRID_ADAPTIVE": "1",
                "STRIX_DISABLE": "hybrid_adaptive",
            }
        )
        is None
    )
    assert (
        parse_config(
            env={"STRIX_HYBRID_ADAPTIVE": "1", "STRIX_DISABLE": "all"}
        )
        is None
    )

    # Key=value parsing.
    cfg2 = parse_config(
        "widths=0/1/2/3/5/7,min_k=1,margin=0.05,hysteresis=3,probe=12,profile=0,conf_weight=0.3"
    )
    assert cfg2 is not None
    assert cfg2.widths == (0, 1, 2, 3, 5, 7)
    assert cfg2.min_k == 1
    assert cfg2.switch_margin == pytest.approx(0.05)
    assert cfg2.hysteresis_steps == 3
    assert cfg2.probe_interval == 12
    assert cfg2.profile_costs is False
    assert cfg2.conf_weight == pytest.approx(0.3)

    # Validation failures.
    with pytest.raises(ValueError):
        parse_config("unknown_key=1")
    with pytest.raises(ValueError):
        parse_config("hysteresis=0")
    with pytest.raises(ValueError):
        parse_config("ema=1.5")
    with pytest.raises(ValueError):
        parse_config("min_k=-1")
    with pytest.raises(ValueError):
        parse_config("conf_weight=2.0")


@pytest.mark.parametrize(
    ("max_k", "min_k", "expected"),
    [
        (2, 0, (0, 1, 2)),  # NemoChonk-95B MTP=2
        (3, 0, (0, 1, 2, 3)),  # Qwen4-35B MTP=3 / Raon-1-mini DF2=3
        (4, 0, (0, 1, 2, 3, 4)),  # LFM2.5-24B DSpark=4
        (7, 0, (0, 1, 2, 3, 5, 7)),  # Qwen3.6 / Qwen3.8 / MiniCPM-V-4.7 DF2=7
        (7, 1, (1, 2, 3, 5, 7)),
        (12, 0, (0, 1, 2, 3, 5, 7, 12)),
        (15, 0, (0, 1, 2, 3, 5, 7, 11, 15)),
    ],
)
def test_default_candidate_widths(max_k, min_k, expected):
    assert default_candidate_widths(max_k, min_k=min_k) == expected


def test_resolve_candidate_widths_includes_schedule_widths():
    spec = types.SimpleNamespace(
        num_speculative_tokens=7,
        num_speculative_tokens_per_batch_size=[[1, 2, 7], [3, 4, 4], [5, 8, 3]],
    )
    widths = resolve_candidate_widths(spec, HybridAdaptiveConfig())
    # Includes default (0, 1, 2, 3, 5, 7) PLUS schedule's 4.
    assert widths == (0, 1, 2, 3, 4, 5, 7)


# ---------------------------------------------------------------------------
# 2. Cost-model width selection across B=1, 4, 8 and low/medium/high acceptance
# ---------------------------------------------------------------------------


def _seed_controller(
    alpha: float,
    *,
    max_k: int = 7,
    is_parallel: bool = True,
    cost_model: UniformVerifyCostModel | None = None,
    cfg: HybridAdaptiveConfig | None = None,
) -> HybridAdaptiveController:
    widths = default_candidate_widths(max_k)
    cm = cost_model or UniformVerifyCostModel(
        max_k=max_k,
        bonus_tokens=1,
        is_parallel_drafter=is_parallel,
        captured_batch_sizes=(1, 2, 4, 8),
    )
    ctrl = HybridAdaptiveController(
        candidate_widths=widths,
        cost_model=cm,
        cfg=cfg or HybridAdaptiveConfig(hysteresis_steps=1, switch_margin=0.0),
    )
    # Seed tracker directly to steady-state acceptance rate `alpha`.
    ctrl.tracker._global_acc = 1000.0 * alpha
    ctrl.tracker._global_trials = 1000.0
    ctrl.tracker._pos_acc[:] = 1000.0 * alpha
    ctrl.tracker._pos_trials[:] = 1000.0
    ctrl.tracker.num_observations = 1000
    return ctrl


def test_cost_model_width_selection_grid_parallel_drafter():
    """Verify monotonic shrinkage as B grows (1 -> 4 -> 8) and as alpha drops."""
    results: dict[tuple[int, float], int] = {}
    for b in (1, 4, 8):
        for alpha in (0.20, 0.55, 0.88):
            ctrl = _seed_controller(alpha, max_k=7, is_parallel=True)
            k = ctrl.select_width(b)
            results[(b, alpha)] = k

    # B=1 high acceptance must preserve full K=7 (zero n=1 regression).
    assert results[(1, 0.88)] == 7
    # B=8 low acceptance must shrink aggressively (<= 1).
    assert results[(8, 0.20)] <= 1
    # Monotonic in acceptance rate for every batch size.
    for b in (1, 4, 8):
        assert results[(b, 0.20)] <= results[(b, 0.55)] <= results[(b, 0.88)]
    # Monotonic (non-increasing) in batch size for every acceptance rate.
    for alpha in (0.20, 0.55, 0.88):
        assert results[(8, alpha)] <= results[(4, alpha)] <= results[(1, alpha)]
    # Strict shrinkage from B=1 to B=8 at medium & high acceptance.
    assert results[(8, 0.55)] < results[(1, 0.55)]
    assert results[(8, 0.88)] < results[(1, 0.88)]


def test_cost_model_width_selection_mtp_autoregressive_drafter():
    """MTP (Qwen4 K=3, NemoChonk K=2) scales draft cost linearly with k."""
    cm_mtp = UniformVerifyCostModel(
        max_k=3,
        bonus_tokens=1,
        is_parallel_drafter=False,
        captured_batch_sizes=(1, 2, 4, 8),
        draft_cost_ratio=0.30,
    )
    # Autoregressive drafter strictly reduces draft cost as k shrinks 3 -> 2 -> 1 -> 0.
    assert (
        cm_mtp.draft_cost_ms(4, 0)
        < cm_mtp.draft_cost_ms(4, 1)
        < cm_mtp.draft_cost_ms(4, 2)
        < cm_mtp.draft_cost_ms(4, 3)
    )
    # Parallel drafter has constant draft cost for k >= 1 and smaller context-only for k=0.
    cm_par = UniformVerifyCostModel(
        max_k=7,
        bonus_tokens=1,
        is_parallel_drafter=True,
        captured_batch_sizes=(1, 2, 4, 8),
        draft_cost_ratio=0.20,
    )
    assert cm_par.draft_cost_ms(4, 0) < cm_par.draft_cost_ms(4, 1)
    assert cm_par.draft_cost_ms(4, 1) == pytest.approx(cm_par.draft_cost_ms(4, 7))

    # B=1 high acceptance -> full MTP K=3; B=8 low acceptance -> K<=1.
    assert _seed_controller(0.85, max_k=3, is_parallel=False, cost_model=cm_mtp).select_width(1) == 3
    assert _seed_controller(0.20, max_k=3, is_parallel=False, cost_model=cm_mtp).select_width(8) <= 1


def test_fit_from_timings_separates_kv_slope_and_pads_buckets():
    """Profiled StepTimingSamples accurately recover kv_ms_per_token and (B, q) table."""

    @dataclasses.dataclass
    class _FakeTiming:
        forward_ms: float
        drafter_ms: float
        num_target_tokens: int
        num_reqs: int
        full_cudagraph: bool
        num_kv_tokens: int

    true_kv_ms = 0.0005  # 0.5 ms per 1000 KV tokens
    samples = []
    # Captured request buckets: 1, 4, 8; widths k in (0, 1, 3, 7) -> q in (1, 2, 4, 8)
    for b in (1, 4, 8):
        for q in (1, 2, 4, 8):
            dense_ms = 10.0 + 0.4 * (b * q)
            draft_ms = 2.0 + 0.1 * b
            for ctx in (512, 4096):
                kv_toks = b * (ctx + q)
                for jitter in (-0.05, 0.0, 0.05):
                    samples.append(
                        _FakeTiming(
                            forward_ms=dense_ms + true_kv_ms * kv_toks + jitter,
                            drafter_ms=draft_ms + jitter,
                            num_target_tokens=b * q,
                            num_reqs=b,
                            full_cudagraph=True,
                            num_kv_tokens=kv_toks,
                        )
                    )

    cm = UniformVerifyCostModel.fit_from_timings(
        samples, max_k=7, bonus_tokens=1, is_parallel_drafter=True
    )
    assert cm.is_profiled is True
    assert cm.captured_batch_sizes == (1, 4, 8)
    assert cm.kv_ms_per_token == pytest.approx(true_kv_ms, rel=1e-3)
    assert cm.verify_dense_cost_ms(1, 0) == pytest.approx(10.4, rel=1e-2)
    assert cm.verify_dense_cost_ms(8, 7) == pytest.approx(10.0 + 0.4 * 64, rel=1e-2)
    # Batch padding step function: B=3 pads into captured bucket B=4.
    assert cm.verify_dense_cost_ms(3, 3) == pytest.approx(
        cm.verify_dense_cost_ms(4, 3)
    )
    # Long KV context increases total step cost, making wider K more attractive
    # (amortizing fixed KV read across more accepted tokens).
    short_ratio = cm.step_cost_ms(4, 5, total_kv_tokens=512) / cm.step_cost_ms(
        4, 1, total_kv_tokens=512
    )
    long_ratio = cm.step_cost_ms(4, 5, total_kv_tokens=131072) / cm.step_cost_ms(
        4, 1, total_kv_tokens=131072
    )
    assert long_ratio < short_ratio


# ---------------------------------------------------------------------------
# 3. Dynamic shrinkage, expansion, zero-width probing, and hysteresis
# ---------------------------------------------------------------------------


def test_dynamic_shrink_and_expand_without_truncation_bias():
    """Controller shrinks on low acceptance and expands back up on high acceptance."""
    cm = UniformVerifyCostModel(
        max_k=7,
        bonus_tokens=1,
        is_parallel_drafter=True,
        captured_batch_sizes=(1, 2, 4, 8),
    )
    ctrl = HybridAdaptiveController(
        candidate_widths=(0, 1, 2, 3, 5, 7),
        cost_model=cm,
        cfg=HybridAdaptiveConfig(
            ema_decay=0.75,
            req_ema_decay=0.70,
            pos_ema_decay=0.80,
            switch_margin=0.03,
            hysteresis_steps=2,
            probe_interval=4,
        ),
    )
    reqs = [f"r{i}" for i in range(4)]

    # Phase 1: Easy regime (accept every verified draft) -> expands to >= 5.
    k = ctrl.select_width(4, req_ids=reqs)
    for _ in range(25):
        for rid in reqs:
            if k > 0:
                ctrl.observe_verification(rid, num_accepted=k, num_verified=k)
        k = ctrl.select_width(4, req_ids=reqs)
    k_easy = k
    assert k_easy >= 5, f"expected expansion to >=5 on easy batch, got {k_easy}"

    # Phase 2: Hard regime (0 drafts accepted) -> shrinks aggressively to <= 1.
    for _ in range(30):
        for rid in reqs:
            if k > 0:
                ctrl.observe_verification(rid, num_accepted=0, num_verified=k)
        k = ctrl.select_width(4, req_ids=reqs)
    k_hard = k
    assert k_hard <= 1, f"expected shrinkage to <=1 on hard batch, got {k_hard}"

    # Phase 3: Recovery back to easy regime (even if shrunk to K=0 or K=1!).
    # Right-censored MLE + zero-width probing must recover back up to >= 5.
    probed_nonzero = False
    for _ in range(45):
        if k > 0:
            probed_nonzero = True
            for rid in reqs:
                ctrl.observe_verification(rid, num_accepted=k, num_verified=k)
        k = ctrl.select_width(4, req_ids=reqs)
    assert probed_nonzero
    assert k >= 5, f"expected recovery back to >=5 after easy shift, got {k}"


def test_hysteresis_prevents_thrashing_near_boundary():
    """Small oscillations around a boundary must not thrash widths every step."""
    # Craft a cost model where K=2 and K=3 are nearly tied around alpha ~ 0.62.
    cm = UniformVerifyCostModel(
        max_k=7,
        bonus_tokens=1,
        is_parallel_drafter=True,
        captured_batch_sizes=(4,),
    )
    ctrl = HybridAdaptiveController(
        candidate_widths=(0, 1, 2, 3, 5, 7),
        cost_model=cm,
        cfg=HybridAdaptiveConfig(
            ema_decay=0.85,
            req_ema_decay=0.85,
            switch_margin=0.05,
            hysteresis_steps=3,
        ),
    )
    # Prime at medium acceptance (~0.55) at B=4.
    reqs = ["a", "b", "c", "d"]
    for _ in range(20):
        for rid in reqs:
            ctrl.observe_verification(rid, num_accepted=1, num_verified=2)
    k_start = ctrl.select_width(4, req_ids=reqs)
    switches_before = ctrl.num_switches

    # Feed alternating noisy observations (1 and 2 accepted out of 2) for 30 steps.
    widths_seen = []
    for step in range(30):
        acc = 2 if (step % 2 == 0) else 1
        for rid in reqs:
            ctrl.observe_verification(rid, num_accepted=acc, num_verified=2)
        widths_seen.append(ctrl.select_width(4, req_ids=reqs))

    # Hysteresis + switch margin must keep switches tiny (no every-step ping-pong).
    assert ctrl.num_switches - switches_before <= 2
    # Must never alternate A -> B -> A -> B.
    flips = sum(
        1 for a, b in zip(widths_seen, widths_seen[1:]) if a != b
    )
    assert flips <= 2, f"hysteresis thrashed across widths: {widths_seen} (start={k_start})"


def test_zero_width_probes_immediately_on_new_request():
    cm = UniformVerifyCostModel(max_k=4, captured_batch_sizes=(4,))
    ctrl = HybridAdaptiveController(
        candidate_widths=(0, 1, 2, 3, 4),
        cost_model=cm,
        cfg=HybridAdaptiveConfig(hysteresis_steps=1, probe_interval=10),
    )
    # Drive to K=0 on old requests.
    old_reqs = ["old0", "old1", "old2", "old3"]
    for _ in range(20):
        for rid in old_reqs:
            ctrl.observe_verification(rid, num_accepted=0, num_verified=1)
        ctrl.select_width(4, req_ids=old_reqs)
    assert ctrl._current_k == 0

    # Stay at 0 for steps before probe_interval when same requests continue.
    assert ctrl.select_width(4, req_ids=old_reqs) == 0

    # Arrival of a brand-new request triggers immediate non-zero probe!
    k_probe = ctrl.select_width(4, req_ids=["old0", "old1", "old2", "brand_new"])
    assert k_probe == 1


def test_confidence_blending_accelerates_shrink_and_expand():
    cm = UniformVerifyCostModel(max_k=7, captured_batch_sizes=(4,))
    ctrl = HybridAdaptiveController(
        candidate_widths=(0, 1, 2, 3, 5, 7),
        cost_model=cm,
        cfg=HybridAdaptiveConfig(
            hysteresis_steps=1, switch_margin=0.0, conf_weight=0.8
        ),
    )
    # High confidence survival -> wide width.
    high_surv = np.power(0.92, np.arange(1, 8))
    k_high = ctrl.select_width(4, conf_survival=high_surv)
    # Low confidence survival -> immediate shrinkage.
    low_surv = np.power(0.15, np.arange(1, 8))
    k_low = ctrl.select_width(4, conf_survival=low_surv)
    assert k_high >= 5
    assert k_low <= 1


# ---------------------------------------------------------------------------
# 4. CUDA-graph capture safety (zero host syncs / .item() calls)
# ---------------------------------------------------------------------------


def test_async_confidence_bridge_cuda_graph_capture_safe(monkeypatch):
    """Verify AsyncConfidenceBridge never calls .item()/.synchronize() and skips capture."""
    try:
        import torch  # noqa: F401

        has_torch = True
    except ImportError:
        has_torch = False

    if not has_torch:
        # Install a minimal pure-NumPy CPU torch stand-in that forbids .item()/.cpu()
        # so the bridge logic and capture guards are verified even without torch.
        class _FakeTensor:
            def __init__(self, arr: np.ndarray):
                self._arr = np.asarray(arr, dtype=np.float32)
                self.shape = self._arr.shape

            def __getitem__(self, item):
                return _FakeTensor(self._arr[item])

            def to(self, _dtype):
                return self

            def clamp_(self, lo: float, hi: float):
                np.clip(self._arr, lo, hi, out=self._arr)
                return self

            def zero_(self):
                self._arr.fill(0.0)
                return self

            def copy_(self, other, non_blocking: bool = False):
                self._arr[...] = other._arr
                return self

            def mean(self, dim: int = 0, out=None):
                res = self._arr.mean(axis=dim)
                if out is not None:
                    out._arr[...] = res
                    return out
                return _FakeTensor(res)

            def numpy(self):
                return self._arr

            def item(self):
                raise AssertionError("forbidden .item() host sync during publish!")

            def cpu(self):
                raise AssertionError("forbidden .cpu() host sync during publish!")

        fake_torch = types.ModuleType("torch")
        fake_torch.float32 = np.float32
        fake_torch.device = lambda d: types.SimpleNamespace(type=str(d))
        fake_torch.empty = lambda shape, dtype=None, device=None: _FakeTensor(
            np.empty(shape, dtype=np.float32)
        )
        fake_torch.zeros = lambda shape, dtype=None, device=None, pin_memory=False: _FakeTensor(
            np.zeros(shape, dtype=np.float32)
        )
        fake_torch.full = lambda shape, val, dtype=None: _FakeTensor(
            np.full(shape, val, dtype=np.float32)
        )
        fake_torch.nan_to_num = lambda t, nan=0.0, posinf=1.0, neginf=0.0: _FakeTensor(
            np.nan_to_num(t._arr, nan=nan, posinf=posinf, neginf=neginf)
        )

        def _cumprod(t, dim: int = 1, out=None):
            res = np.cumprod(t._arr, axis=dim)
            if out is not None:
                out._arr[...] = res
                return out
            return _FakeTensor(res)

        fake_torch.cumprod = _cumprod
        fake_torch.mean = lambda t, dim=0, out=None: t.mean(dim=dim, out=out)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        torch_mod = fake_torch
    else:
        import torch as torch_mod

    bridge = AsyncConfidenceBridge(max_num_reqs=8, max_k=7, device="cpu")

    class _SyncGuardTensor:
        """Wraps a tensor and fails if .item() or .cpu() is called."""

        def __init__(self, inner):
            self._inner = inner
            self.shape = inner.shape

        def __getitem__(self, item):
            return self._inner[item]

        def item(self):
            raise AssertionError("forbidden .item() host sync during publish!")

        def cpu(self):
            raise AssertionError("forbidden .cpu() host sync during publish!")

    conf = torch_mod.full((4, 7), 0.8, dtype=torch_mod.float32)

    # 1. During CUDA graph capture, publish() must be a strict no-op.
    monkeypatch.setattr(ha, "_is_stream_capturing", lambda _dev: True)
    bridge.publish(_SyncGuardTensor(conf), num_reqs=4)
    assert bridge.poll() is None

    # 2. Outside capture, publish() computes exact cumulative survival without sync.
    monkeypatch.setattr(ha, "_is_stream_capturing", lambda _dev: False)
    bridge.publish(_SyncGuardTensor(conf), num_reqs=4)
    surv = bridge.poll()
    assert surv is not None
    expected = np.power(0.8, np.arange(1, 8))
    assert np.allclose(surv, expected, atol=1e-5)

    # 3. Non-blocking pending event guard: when event.query() is False,
    #    publish() must NOT block or overwrite the in-flight host buffer.
    class _BusyEvent:
        def __init__(self):
            self.ready = False
            self.queries = 0

        def query(self) -> bool:
            self.queries += 1
            return self.ready

        def synchronize(self):
            raise AssertionError("forbidden blocking synchronize()!")

    ev = _BusyEvent()
    bridge._copy_event = ev
    bridge.pending = True
    # Must skip without touching _mean_host or calling synchronize().
    bridge.publish(torch_mod.full((4, 7), 0.1, dtype=torch_mod.float32), num_reqs=4)
    assert ev.queries >= 1
    assert bridge.pending is True
    # Once event completes, poll consumes without blocking.
    ev.ready = True
    polled = bridge.poll()
    assert bridge.pending is False
    assert polled is not None


# ---------------------------------------------------------------------------
# 5. Exact greedy equivalence vs static verification
# ---------------------------------------------------------------------------


def _simulate_greedy_spec_decode(
    target_sequences: list[list[int]],
    draft_accept_probs: list[list[float]],
    *,
    max_k: int,
    seed: int,
    controller: HybridAdaptiveController | None,
) -> tuple[list[list[int]], int]:
    """Simulate exact greedy speculative verification across a batch of requests.

    At every step:
      * The drafter proposes K_step tokens; token j matches the exact target
        argmax with probability `draft_accept_probs[r][pos + j]`, otherwise
        emits a wrong token (-999).
      * Target verification is 100% exact: accepts the longest matching prefix
        of length `a in [0, K_step]` and ALWAYS emits the exact target token
        at position `pos + a` (bonus/correction token).
    Returns ``(emitted_sequences, total_verify_tokens)``.
    """
    rng = np.random.default_rng(seed)
    num_reqs = len(target_sequences)
    emitted: list[list[int]] = [[] for _ in range(num_reqs)]
    positions = [0] * num_reqs
    req_ids = [f"req_{i}" for i in range(num_reqs)]
    total_verify_tokens = 0
    k_step = max_k

    while True:
        active = [i for i in range(num_reqs) if positions[i] < len(target_sequences[i])]
        if not active:
            break

        active_ids = [req_ids[i] for i in active]
        total_kv = sum(positions[i] for i in active)
        if controller is not None:
            k_step = controller.select_width(
                len(active), req_ids=active_ids, total_kv_tokens=total_kv
            )
        else:
            k_step = max_k

        # Uniform batch verification: every active request verifies `1 + k_step` tokens.
        total_verify_tokens += len(active) * (1 + k_step)

        finished_now: list[str] = []
        for i in active:
            seq = target_sequences[i]
            probs = draft_accept_probs[i]
            pos = positions[i]
            rem = len(seq) - pos
            k_eff = min(k_step, rem - 1)

            # Propose k_eff draft tokens (stochastic match against target oracle).
            drafts = []
            for j in range(k_eff):
                p = probs[pos + j]
                if rng.random() < p:
                    drafts.append(seq[pos + j])
                else:
                    drafts.append(-999)

            # Exact greedy target verification: longest matching prefix + 1 exact token.
            accepted = 0
            while accepted < k_eff and drafts[accepted] == seq[pos + accepted]:
                emitted[i].append(drafts[accepted])
                accepted += 1
            # Bonus / correction token from exact target argmax.
            emitted[i].append(seq[pos + accepted])
            positions[i] += accepted + 1

            if controller is not None and k_eff > 0:
                controller.observe_verification(req_ids[i], accepted, k_eff)
            if positions[i] >= len(seq):
                finished_now.append(req_ids[i])

        if controller is not None and finished_now:
            controller.on_requests_finished(finished_now)

    return emitted, total_verify_tokens


@pytest.mark.parametrize("batch_size", [1, 4, 8])
def test_exact_greedy_equivalence_and_verify_savings(batch_size):
    """Adaptive verification emits bit-for-bit identical tokens to static K=7
    while reducing wasted verify tokens on hard/mixed workloads."""
    rng = np.random.default_rng(1234 + batch_size)
    seq_len = 160
    target_seqs = [
        rng.integers(10, 50000, size=seq_len).tolist() for _ in range(batch_size)
    ]
    # Hard-then-easy-then-hard acceptance schedule.
    accept_probs = [
        ([0.15] * 60 + [0.90] * 50 + [0.15] * 50) for _ in range(batch_size)
    ]

    static_out, static_verify_toks = _simulate_greedy_spec_decode(
        target_seqs, accept_probs, max_k=7, seed=42, controller=None
    )

    cm = UniformVerifyCostModel(
        max_k=7,
        bonus_tokens=1,
        is_parallel_drafter=True,
        captured_batch_sizes=(1, 2, 4, 8),
    )
    ctrl = HybridAdaptiveController(
        candidate_widths=(0, 1, 2, 3, 5, 7),
        cost_model=cm,
        cfg=HybridAdaptiveConfig(hysteresis_steps=2, switch_margin=0.03),
    )
    adaptive_out, adaptive_verify_toks = _simulate_greedy_spec_decode(
        target_seqs, accept_probs, max_k=7, seed=99, controller=ctrl
    )

    # Exact greedy equivalence: 0 token divergences!
    assert adaptive_out == static_out == target_seqs
    # Adaptive width must save significant target verification tokens vs static K=7.
    assert adaptive_verify_toks < static_verify_toks
    assert ctrl.num_switches >= 1


# ---------------------------------------------------------------------------
# 6. vLLM hook wiring, UNIFORM_BATCH preservation, MTP graph specialization,
#    suffix_cascade composition, and strix-vllm @ 2bb41ee495 compatibility
# ---------------------------------------------------------------------------


def test_plugin_wiring_and_model_gate(monkeypatch):
    assert "hybrid_adaptive" in strix_vllm.ARCH_GATED
    assert strix_vllm.ARCH_GATED["hybrid_adaptive"] == ()

    # Patch vllm.config / vllm.logger minimally for model_gate().
    fake_vllm = types.ModuleType("vllm")
    fake_config = types.ModuleType("vllm.config")
    fake_config.get_current_vllm_config_or_none = lambda: types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(
                architectures=["Qwen3_5MoeForConditionalGeneration"]
            ),
            architecture="Qwen3_5MoeForConditionalGeneration",
        )
    )
    fake_logger = types.ModuleType("vllm.logger")
    fake_logger.init_logger = lambda _name: types.SimpleNamespace(
        info=lambda *a, **k: None,
        info_once=lambda *a, **k: None,
        warning=lambda *a, **k: None,
    )
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.config", fake_config)
    monkeypatch.setitem(sys.modules, "vllm.logger", fake_logger)

    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    assert strix_vllm.model_gate("hybrid_adaptive") is False

    monkeypatch.setenv("STRIX_ENABLE", "hybrid_adaptive")
    assert strix_vllm.model_gate("hybrid_adaptive") is True

    monkeypatch.setenv("STRIX_DISABLE", "hybrid_adaptive")
    assert strix_vllm.model_gate("hybrid_adaptive") is False


def test_register_hooks_uniform_batch_and_mtp_specialization(monkeypatch):
    """Test register() end-to-end against lightweight fake vLLM classes."""
    monkeypatch.setattr(ha, "_installed", False)
    monkeypatch.setattr(ha, "_CONTROLLERS", [])
    monkeypatch.setattr(ha, "_PENDING_COST_MODEL", None)
    monkeypatch.setattr(ha, "_PENDING_CONF_BRIDGE", None)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.setenv("STRIX_ENABLE", "hybrid_adaptive")
    monkeypatch.setenv("STRIX_HYBRID_ADAPTIVE", "profile=0")

    class FakeCUDAGraphMode:
        FULL = "FULL"
        PIECEWISE = "PIECEWISE"
        NONE = "NONE"

    @dataclasses.dataclass(frozen=True)
    class FakeBatchDesc:
        cg_mode: str
        num_tokens: int
        num_reqs: int | None
        uniform_token_count: int | None = None

    @dataclasses.dataclass(frozen=True)
    class FakeSpecBatchDesc(FakeBatchDesc):
        num_speculative_tokens: int = 0

    class FakeVllmConfig:
        def __init__(self, max_k: int, max_seqs: int = 8, method: str = "dflash"):
            self.scheduler_config = types.SimpleNamespace(max_num_seqs=max_seqs)
            self.compilation_config = types.SimpleNamespace(
                decode_cudagraph_capture_request_sizes=[1, 2, 4, 8]
            )
            self.model_config = types.SimpleNamespace(
                hf_config=types.SimpleNamespace(
                    architectures=["Qwen3_5MoeForConditionalGeneration"]
                ),
                architecture="Qwen3_5MoeForConditionalGeneration",
            )
            self.speculative_config = types.SimpleNamespace(
                method=method,
                num_speculative_tokens=max_k,
                enable_adaptive_verification=False,
                num_speculative_tokens_per_batch_size=None,
            )

        def get_decode_cudagraph_query_lens(self, decode_query_len: int) -> dict[int, int]:
            return {decode_query_len: self.scheduler_config.max_num_seqs}

    class FakeSpecCGMgr:
        def __init__(self, vllm_config):
            self.vllm_config = vllm_config
            self.decode_query_len = 1
            self._capture_descs = {
                FakeCUDAGraphMode.FULL: [
                    FakeBatchDesc(FakeCUDAGraphMode.FULL, 1, 1, 1),
                    FakeBatchDesc(FakeCUDAGraphMode.FULL, 4, 4, 1),
                ],
                FakeCUDAGraphMode.PIECEWISE: [
                    FakeBatchDesc(FakeCUDAGraphMode.PIECEWISE, 8, None, None),
                ],
            }
            self.captured_specialize_arg = None

        def capture(self, forward_fn, *args, specialize_spec_tokens=False, **kwargs):
            self.captured_specialize_arg = specialize_spec_tokens

    class FakeScheduler:
        def __init__(self, vllm_config):
            self.vllm_config = vllm_config
            self.dynamic_sd_lookup = None
            self.num_sampled_tokens_per_step = 1
            self.running = [
                types.SimpleNamespace(request_id=f"r{i}", num_computed_tokens=256)
                for i in range(4)
            ]

        def update_from_output(self, scheduler_output, model_runner_output):
            return "ok"

    class FakeModelRunner:
        def capture_model(self, *, profile_only=False):
            return 0

    # Wire fake vllm modules into sys.modules.
    vllm_pkg = types.ModuleType("vllm")
    comp_mod = types.ModuleType("vllm.config.compilation")
    comp_mod.CUDAGraphMode = FakeCUDAGraphMode
    cfg_vllm = types.ModuleType("vllm.config.vllm")
    cfg_vllm.VllmConfig = FakeVllmConfig
    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda _name: types.SimpleNamespace(
        info=lambda *a, **k: None, warning=lambda *a, **k: None
    )
    sched_mod = types.ModuleType("vllm.v1.core.sched.scheduler")
    sched_mod.Scheduler = FakeScheduler
    mr_mod = types.ModuleType("vllm.v1.worker.gpu.model_runner")
    mr_mod.GPUModelRunner = FakeModelRunner
    sd_mod = types.ModuleType("vllm.v1.worker.gpu.spec_decode")
    sd_mod.init_speculator = lambda vc, dev, rs: types.SimpleNamespace()
    ar_cg_mod = types.ModuleType(
        "vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils"
    )
    ar_cg_mod.SpeculatorCudaGraphManager = FakeSpecCGMgr
    ar_cg_mod.SpeculatorBatchDescriptor = FakeSpecBatchDesc

    for mod_name, mod in (
        ("vllm", vllm_pkg),
        ("vllm.config", types.ModuleType("vllm.config")),
        ("vllm.config.compilation", comp_mod),
        ("vllm.config.vllm", cfg_vllm),
        ("vllm.logger", logger_mod),
        ("vllm.v1", types.ModuleType("vllm.v1")),
        ("vllm.v1.core", types.ModuleType("vllm.v1.core")),
        ("vllm.v1.core.sched", types.ModuleType("vllm.v1.core.sched")),
        ("vllm.v1.core.sched.scheduler", sched_mod),
        ("vllm.v1.worker", types.ModuleType("vllm.v1.worker")),
        ("vllm.v1.worker.gpu", types.ModuleType("vllm.v1.worker.gpu")),
        ("vllm.v1.worker.gpu.model_runner", mr_mod),
        ("vllm.v1.worker.gpu.spec_decode", sd_mod),
        (
            "vllm.v1.worker.gpu.spec_decode.autoregressive",
            types.ModuleType("vllm.v1.worker.gpu.spec_decode.autoregressive"),
        ),
        (
            "vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils",
            ar_cg_mod,
        ),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    ha.register()

    # 1. VllmConfig.get_decode_cudagraph_query_lens captures all UNIFORM_BATCH widths.
    vc_df2 = FakeVllmConfig(max_k=7, max_seqs=8, method="dflash")
    q_lens = vc_df2.get_decode_cudagraph_query_lens(decode_query_len=8)
    assert q_lens == {1: 8, 2: 8, 3: 8, 4: 8, 6: 8, 8: 8}
    assert vc_df2.speculative_config.enable_adaptive_verification is False

    # 2. MTP fused decode graphs are specialized across all k > 1 (FULL only).
    vc_mtp = FakeVllmConfig(max_k=3, max_seqs=8, method="mtp")
    mgr = FakeSpecCGMgr(vc_mtp)

    def _fused_multi_step_decode():
        pass

    mgr.capture(_fused_multi_step_decode, specialize_spec_tokens=True)
    assert mgr.captured_specialize_arg is False
    full_descs = mgr._capture_descs[FakeCUDAGraphMode.FULL]
    assert {(d.num_reqs, d.num_speculative_tokens) for d in full_descs} == {
        (1, 3),
        (1, 2),
        (4, 3),
        (4, 2),
    }
    # PIECEWISE untouched.
    assert len(mgr._capture_descs[FakeCUDAGraphMode.PIECEWISE]) == 1

    # 3. Scheduler attaches lookup and observes update_from_output cleanly.
    sched = FakeScheduler(vc_df2)
    assert isinstance(sched.dynamic_sd_lookup, _HybridAdaptiveWidthLookup)
    ctrl = sched._strix_hybrid_adaptive
    assert ctrl is not None
    assert sched.dynamic_sd_lookup[4] in ctrl.candidate_widths

    sched_out = types.SimpleNamespace(
        scheduled_spec_decode_tokens={
            "r0": [-1, -1, -1],
            "r1": [-1, -1, -1],
        },
        finished_req_ids=["r1"],
    )
    mr_out = types.SimpleNamespace(
        req_ids=["r0", "r1"],
        sampled_token_ids=[[10, 11, 12, 13], [20]],  # r0: 3 acc; r1: 0 acc
        num_verified_tokens_per_req=[3, 3],
    )
    assert sched.update_from_output(sched_out, mr_out) == "ok"
    assert ctrl.tracker.num_observations == 2
    assert "r0" in ctrl.tracker._req_stats
    assert "r1" not in ctrl.tracker._req_stats  # cleaned up on finish


def test_suffix_cascade_composition():
    """When suffix_cascade is hot, its wide width wins; when cold, adaptive wins."""
    cm = UniformVerifyCostModel(max_k=7, captured_batch_sizes=(1, 4, 8))
    ctrl = HybridAdaptiveController(
        candidate_widths=(0, 1, 2, 3, 5, 7),
        cost_model=cm,
        cfg=HybridAdaptiveConfig(hysteresis_steps=1),
    )
    # Drive adaptive controller to low width at B=8.
    for _ in range(20):
        ctrl.observe_verification("r0", num_accepted=0, num_verified=3)
    assert ctrl.select_width(8) <= 1

    fake_suffix_state = types.SimpleNamespace(last_hot=True, cooldown=2)

    class _FakeSuffixLookup:
        def __init__(self):
            self.state = fake_suffix_state
            self.wide_k = 7

        def __getitem__(self, batch_size: int) -> int:
            return self.wide_k if self.state.last_hot else 3

    lut = _HybridAdaptiveWidthLookup(
        controller=ctrl, scheduler=None, base_lookup=_FakeSuffixLookup()
    )
    # Suffix hot -> preserves suffix burst width 7.
    assert lut[8] == 7
    # Suffix cold -> falls back to adaptive controller's shrunk width (<= 1).
    fake_suffix_state.last_hot = False
    fake_suffix_state.cooldown = 0
    assert lut[8] <= 1


def test_strix_vllm_2bb41ee495_get_num_drafted_and_verified_contract():
    """Verify compatibility with strix-vllm @ 2bb41ee495's 2-arg
    GPUModelRunner._get_num_drafted_and_verified(self, input_batch, num_sampled)."""
    import importlib.util
    import os

    mr_path: Path | None = None
    vllm_root = os.environ.get("STRIX_VLLM", "").strip()
    if vllm_root:
        cand = Path(vllm_root) / "vllm/v1/worker/gpu/model_runner.py"
        if cand.is_file():
            mr_path = cand
    if mr_path is None:
        spec = importlib.util.find_spec("vllm.v1.worker.gpu.model_runner")
        if spec and spec.origin and Path(spec.origin).is_file():
            mr_path = Path(spec.origin)
    if mr_path is None:
        pytest.skip("vllm model_runner.py not present")

    tree = ast.parse(mr_path.read_text(encoding="utf-8"), filename=str(mr_path))
    runner_cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GPUModelRunner"
    )
    fn = next(
        n
        for n in runner_cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "_get_num_drafted_and_verified"
    )
    args = [a.arg for a in fn.args.args]
    assert args == ["self", "input_batch", "num_sampled"], (
        f"unexpected _get_num_drafted_and_verified signature: {args}"
    )

    # Confirm hybrid_adaptive.py does not monkeypatch or call _get_num_drafted_and_verified.
    ha_tree = ast.parse(
        Path(ha.__file__).read_text(encoding="utf-8"), filename=str(ha.__file__)
    )
    referenced_attrs = {
        node.attr for node in ast.walk(ha_tree) if isinstance(node, ast.Attribute)
    }
    assert "_get_num_drafted_and_verified" not in referenced_attrs


def test_online_step_timing_calibrates_moe_cost_curve():
    """Online real-step timing corrects MoE randomize_inputs inflation while staying monotone."""
    cm = UniformVerifyCostModel(
        max_k=3,
        bonus_tokens=1,
        is_parallel_drafter=False,
        captured_batch_sizes=(8,),
        verify_dense_ms={(8, 1): 50.0, (8, 2): 70.0, (8, 3): 110.0, (8, 4): 130.0},
        draft_ms_by_batch={8: 10.0},
        kv_ms_per_token=0.0,
    )
    # Before online calibration, K=2 looks inflated (~117.8 ms vs K=1 ~75.7 ms).
    assert cm.step_cost_ms(8, 2) > 110.0

    # Extreme outlier must be ignored.
    cm.observe_step_timing(8, 2, 9999.0)
    assert cm.observed_count(8, 2) == 0

    # Feed real served step times (~83 ms at B=8, K=2).
    for _ in range(12):
        cm.observe_step_timing(8, 2, 83.0)
    assert cm.observed_count(8, 2) == 12
    assert 82.0 <= cm.step_cost_ms(8, 2) <= 92.0
    # Bucket-level scale propagates to unobserved widths without creating fake gaps.
    # Prior B=8, K=1 was ~75.7 ms and prior K=2 was ~117.8 ms (scale ~0.76),
    # so unobserved K=1 scales down proportionally instead of staying inflated.
    assert cm.step_cost_ms(8, 1) < 70.0
    # Monotonicity preserved across neighbors.
    assert cm.step_cost_ms(8, 1) <= cm.step_cost_ms(8, 2) <= cm.step_cost_ms(8, 3)


def test_async_step_timer_nonblocking_and_capture_safe(monkeypatch):
    """AsyncStepTimer never calls synchronize() and skips CUDA graph capture."""
    cm = UniformVerifyCostModel(
        max_k=3,
        bonus_tokens=1,
        is_parallel_drafter=False,
        captured_batch_sizes=(4,),
        verify_dense_ms={(4, 1): 20.0, (4, 2): 25.0, (4, 3): 30.0, (4, 4): 35.0},
        draft_ms_by_batch={4: 5.0},
    )

    class _FakeEvent:
        def __init__(self, enable_timing: bool = True):
            self.enable_timing = enable_timing
            self.ready = False
            self.recorded = 0

        def record(self, _stream=None):
            self.recorded += 1

        def query(self) -> bool:
            return self.ready

        def elapsed_time(self, other) -> float:
            return 28.0

        def synchronize(self):
            raise AssertionError("AsyncStepTimer must never call synchronize()!")

    timer = ha.AsyncStepTimer(cm, "cpu", ring_size=2)
    timer._is_cuda = True
    timer._events = [(_FakeEvent(), _FakeEvent()), (_FakeEvent(), _FakeEvent())]

    import types as _types

    fake_cuda = _types.SimpleNamespace(current_stream=lambda _dev: None)
    import torch

    monkeypatch.setattr(torch.cuda, "current_stream", fake_cuda.current_stream)

    # During CUDA graph capture, begin_step must be a strict no-op.
    monkeypatch.setattr(ha, "_is_stream_capturing", lambda _dev: True)
    timer.begin_step(4, 2, 1024)
    assert timer._active is None

    # Outside capture, record a step; poll does not consume until event.query() is True.
    monkeypatch.setattr(ha, "_is_stream_capturing", lambda _dev: False)
    timer.begin_step(4, 2, 1024)
    timer.end_step()
    assert timer.poll() == 0
    assert cm.observed_count(4, 2) == 0

    # Mark completed -> poll consumes without blocking.
    for _, end_ev in timer._events:
        end_ev.ready = True
    assert timer.poll() == 1
    assert cm.observed_count(4, 2) == 1
