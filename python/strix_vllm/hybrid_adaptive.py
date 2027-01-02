# SPDX-License-Identifier: GPL-3.0-only
"""Batch-uniform adaptive verification width for hybrid (UNIFORM_BATCH) models.

Upstream vLLM's ``enable_adaptive_verification`` requires ``varlen_decode=True``
(``AttentionCGSupport.ALWAYS``) so different requests in one batch can verify
different numbers of draft tokens. Hybrid recurrent/stateful models (GDN, QSA,
ShortConv, GDP, MLA, Mamba2, RDA) require ``UNIFORM_BATCH`` (every decode
request in the batch shares one query length ``q = K_step + bonus``) to capture
and replay FULL CUDA graphs.

This module implements **Option 1 (Batch-Uniform Adaptive Width)** cleanly
inside ``libstrix`` without editing ``strix-vllm``:

* Keeps ``varlen_decode=False`` (``UNIFORM_BATCH``) so FULL CUDA graphs cover
  every hybrid recurrent layer untouched.
* Captures FULL decode CUDA graphs across a compact ladder of candidate widths
  ``k in candidate_widths`` (e.g. ``(0, 1, 2, 3, 5, 7)`` for ``K_max=7``) via
  ``VllmConfig.get_decode_cudagraph_query_lens``, and expands MTP/EAGLE
  ``SpeculatorCudaGraphManager`` fused decode graphs across all ``k > 1`` so no
  speculator falls back to eager.
* Profiles exact ``(B, q)`` verify + draft + KV latency at startup via vLLM's
  ``StepTimingCollector`` (with a calibrated Strix Halo roofline fallback).
* Tracks exact right-censored acceptance statistics from
  ``Scheduler.update_from_output`` (zero GPU syncs, compatible with
  ``AsyncScheduler``, ``DFlash2``, ``DSpark``, and ``MTP``, and with
  ``GPUModelRunner._get_num_drafted_and_verified(self, input_batch, num_sampled)``),
  optionally fused with zero-sync async D2H draft confidences when a speculator
  has a native confidence head.
* Picks ``K_step = argmax_k E[accepted_batch(k)] / step_cost_ms(B, k, kv)``
  with hysteresis and zero-width probing, guaranteeing exact greedy equivalence
  (target verification stays untouched).

Opt-in via ``STRIX_ENABLE=hybrid_adaptive`` or ``STRIX_HYBRID_ADAPTIVE=...``
(``STRIX_DISABLE=hybrid_adaptive`` always wins).
"""

from __future__ import annotations

import math
import os
import weakref
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from strix_vllm import ARCH_GATED, _env_names, disabled

_installed = False

# Process-local registry linking GPUModelRunner (cost profiling + optional
# async confidence bridge) to Scheduler's HybridAdaptiveController when both
# run in the same process (e.g. UniprocExecutor on Strix Halo TP=1).
_CONTROLLERS: list[weakref.ref[HybridAdaptiveController]] = []
_PENDING_COST_MODEL: UniformVerifyCostModel | None = None
_PENDING_CONF_BRIDGE: AsyncConfidenceBridge | None = None


@dataclass(frozen=True)
class HybridAdaptiveConfig:
    """Configuration for batch-uniform adaptive verification width."""

    widths: tuple[int, ...] | None = None
    min_k: int = 0
    max_k: int | None = None
    ema_decay: float = 0.85
    req_ema_decay: float = 0.85
    pos_ema_decay: float = 0.90
    unobserved_decay: float = 0.95
    init_accept_rate: float = 0.65
    prior_weight: float = 4.0
    req_prior_weight: float = 4.0
    pos_prior_weight: float = 4.0
    switch_margin: float = 0.015
    hysteresis_steps: int = 2
    probe_interval: int = 8
    profile_costs: bool = True
    profile_replays: int = 2
    profile_context_len: int = 4096
    online_timing: bool = True
    use_confidence_head: bool = True
    conf_weight: float = 0.5
    per_token_cost: float = 0.035
    ridge_tokens: int = 12
    compute_slope: float = 0.075
    draft_cost_ratio: float = 0.18


def _parse_bool(val: str) -> bool:
    low = val.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"STRIX_HYBRID_ADAPTIVE: invalid boolean {val!r}")


def _parse_widths(val: str) -> tuple[int, ...]:
    tokens = [
        t.strip()
        for t in val.replace("+", "/").replace(";", "/").split("/")
        if t.strip()
    ]
    if not tokens:
        raise ValueError("STRIX_HYBRID_ADAPTIVE: widths must not be empty")
    widths = tuple(sorted({int(t) for t in tokens}))
    if widths[0] < 0:
        raise ValueError(f"STRIX_HYBRID_ADAPTIVE: widths must be >= 0, got {widths}")
    return widths


def parse_config(
    raw: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    arch_gated_default: bool = False,
) -> HybridAdaptiveConfig | None:
    """Parse ``STRIX_HYBRID_ADAPTIVE`` / ``STRIX_ENABLE=hybrid_adaptive``.

    Returns ``None`` when disabled or not opted in.
    """
    environ = os.environ if env is None else env
    disable_set = {
        s.strip() for s in environ.get("STRIX_DISABLE", "").split(",") if s.strip()
    }
    if "all" in disable_set or "hybrid_adaptive" in disable_set:
        return None

    enable_set = {
        s.strip() for s in environ.get("STRIX_ENABLE", "").split(",") if s.strip()
    }
    val = (
        raw if raw is not None else environ.get("STRIX_HYBRID_ADAPTIVE", "")
    ).strip()

    if not val:
        if "hybrid_adaptive" in enable_set or arch_gated_default:
            return HybridAdaptiveConfig()
        return None

    low = val.lower()
    if low in ("0", "off", "false", "no", "none"):
        return None
    if low in ("1", "on", "true", "yes"):
        return HybridAdaptiveConfig()

    kwargs: dict[str, Any] = {}
    parts = [p.strip() for p in val.replace(";", ",").split(",") if p.strip()]
    for part in parts:
        if "=" not in part:
            raise ValueError(
                f"STRIX_HYBRID_ADAPTIVE: expected key=val, got {part!r}"
            )
        k, v = (s.strip().lower() for s in part.split("=", 1))
        if k in ("widths", "k_grid", "grid"):
            kwargs["widths"] = _parse_widths(v)
        elif k in ("min_k", "min"):
            kwargs["min_k"] = int(v)
        elif k in ("max_k", "max"):
            kwargs["max_k"] = int(v)
        elif k in ("ema", "ema_decay", "decay"):
            kwargs["ema_decay"] = float(v)
        elif k in ("req_ema", "req_ema_decay"):
            kwargs["req_ema_decay"] = float(v)
        elif k in ("pos_ema", "pos_ema_decay"):
            kwargs["pos_ema_decay"] = float(v)
        elif k in ("init_rate", "init_accept_rate", "init"):
            kwargs["init_accept_rate"] = float(v)
        elif k in ("margin", "switch_margin"):
            kwargs["switch_margin"] = float(v)
        elif k in ("hysteresis", "hysteresis_steps", "hyst"):
            kwargs["hysteresis_steps"] = int(v)
        elif k in ("probe", "probe_interval"):
            kwargs["probe_interval"] = int(v)
        elif k in ("profile", "profile_costs"):
            kwargs["profile_costs"] = _parse_bool(v)
        elif k in ("replays", "profile_replays"):
            kwargs["profile_replays"] = int(v)
        elif k in ("profile_ctx", "profile_context_len"):
            kwargs["profile_context_len"] = int(v)
        elif k in ("online", "online_timing"):
            kwargs["online_timing"] = _parse_bool(v)
        elif k in ("use_conf", "use_confidence_head"):
            kwargs["use_confidence_head"] = _parse_bool(v)
        elif k in ("conf_weight", "cw"):
            kwargs["conf_weight"] = float(v)
        elif k in ("per_token_cost", "slope"):
            kwargs["per_token_cost"] = float(v)
        elif k in ("ridge", "ridge_tokens"):
            kwargs["ridge_tokens"] = int(v)
        elif k in ("compute_slope",):
            kwargs["compute_slope"] = float(v)
        elif k in ("draft_cost", "draft_cost_ratio"):
            kwargs["draft_cost_ratio"] = float(v)
        else:
            raise ValueError(f"STRIX_HYBRID_ADAPTIVE: unknown key {k!r}")

    cfg = HybridAdaptiveConfig(**kwargs)
    _validate_config(cfg)
    return cfg


def _validate_config(cfg: HybridAdaptiveConfig) -> None:
    if cfg.min_k < 0:
        raise ValueError(f"STRIX_HYBRID_ADAPTIVE: min_k={cfg.min_k} must be >= 0")
    if cfg.max_k is not None and cfg.max_k < cfg.min_k:
        raise ValueError(
            f"STRIX_HYBRID_ADAPTIVE: max_k={cfg.max_k} < min_k={cfg.min_k}"
        )
    for name, val in (
        ("ema_decay", cfg.ema_decay),
        ("req_ema_decay", cfg.req_ema_decay),
        ("pos_ema_decay", cfg.pos_ema_decay),
        ("unobserved_decay", cfg.unobserved_decay),
    ):
        if not (0.0 < val < 1.0):
            raise ValueError(f"STRIX_HYBRID_ADAPTIVE: {name}={val} must be in (0, 1)")
    if not (0.0 < cfg.init_accept_rate < 1.0):
        raise ValueError(
            f"STRIX_HYBRID_ADAPTIVE: init_accept_rate={cfg.init_accept_rate} "
            "must be in (0, 1)"
        )
    if cfg.switch_margin < 0.0:
        raise ValueError(
            f"STRIX_HYBRID_ADAPTIVE: switch_margin={cfg.switch_margin} must be >= 0"
        )
    if cfg.hysteresis_steps < 1:
        raise ValueError(
            f"STRIX_HYBRID_ADAPTIVE: hysteresis_steps={cfg.hysteresis_steps} "
            "must be >= 1"
        )
    if cfg.probe_interval < 1:
        raise ValueError(
            f"STRIX_HYBRID_ADAPTIVE: probe_interval={cfg.probe_interval} must be >= 1"
        )
    if cfg.profile_replays < 1:
        raise ValueError(
            f"STRIX_HYBRID_ADAPTIVE: profile_replays={cfg.profile_replays} "
            "must be >= 1"
        )
    if not (0.0 <= cfg.conf_weight <= 1.0):
        raise ValueError(
            f"STRIX_HYBRID_ADAPTIVE: conf_weight={cfg.conf_weight} must be in [0, 1]"
        )
    if cfg.per_token_cost < 0.0 or cfg.compute_slope < 0.0 or cfg.draft_cost_ratio < 0.0:
        raise ValueError("STRIX_HYBRID_ADAPTIVE: cost parameters must be >= 0")


def default_candidate_widths(
    max_k: int,
    *,
    min_k: int = 0,
    extra_widths: Iterable[int] = (),
) -> tuple[int, ...]:
    """Build a compact ladder of uniform decode draft widths in ``[min_k, max_k]``.

    Keeps CUDA-graph capture count small while covering fine-grained shrinkage
    at low widths and full speculation at ``max_k``:
      * ``max_k=2`` (NemoChonk MTP): ``(0, 1, 2)``
      * ``max_k=3`` (Qwen4 MTP, Raon-1 DF2): ``(0, 1, 2, 3)``
      * ``max_k=4`` (LFM2.5 DSpark): ``(0, 1, 2, 3, 4)``
      * ``max_k=7`` (Qwen3.6/3.8/MiniCPM DF2): ``(0, 1, 2, 3, 5, 7)``
    """
    max_k = int(max_k)
    min_k = max(0, min(int(min_k), max_k))
    if max_k <= 0:
        return (0,)

    if max_k <= 4:
        base = list(range(0, max_k + 1))
    elif max_k == 5:
        base = [0, 1, 2, 3, 5]
    elif max_k == 6:
        base = [0, 1, 2, 3, 4, 6]
    elif max_k == 7:
        base = [0, 1, 2, 3, 5, 7]
    else:
        base = [0, 1, 2, 3, 5, 7]
        cur = 7
        while cur * 2 < max_k:
            cur = min(max_k, cur + max(4, cur // 2))
            base.append(cur)
        base.append(max_k)

    widths = {k for k in base if min_k <= k <= max_k}
    for k in extra_widths:
        ki = int(k)
        if min_k <= ki <= max_k:
            widths.add(ki)
    widths.add(max_k)
    return tuple(sorted(widths))


def resolve_candidate_widths(
    speculative_config: Any, cfg: HybridAdaptiveConfig
) -> tuple[int, ...]:
    """Resolve the active candidate widths for a vLLM ``SpeculativeConfig``."""
    spec_max_k = int(getattr(speculative_config, "num_speculative_tokens", 0) or 0)
    if spec_max_k <= 0:
        return (0,)
    eff_max_k = (
        min(spec_max_k, cfg.max_k) if cfg.max_k is not None else spec_max_k
    )
    if cfg.widths is not None:
        filtered = tuple(
            sorted({k for k in cfg.widths if cfg.min_k <= k <= eff_max_k})
        )
        if filtered:
            return filtered
    schedule = getattr(
        speculative_config, "num_speculative_tokens_per_batch_size", None
    )
    extra: list[int] = []
    if schedule:
        for entry in schedule:
            if len(entry) >= 3:
                extra.append(int(entry[2]))
    return default_candidate_widths(eff_max_k, min_k=cfg.min_k, extra_widths=extra)


def is_parallel_speculator_config(speculative_config: Any) -> bool:
    """Return True for parallel block-drafting methods (DFlash, DFlash2, DSpark)."""
    if speculative_config is None:
        return False
    speculator_cfg = getattr(speculative_config, "speculator_config", None)
    if speculator_cfg is not None and hasattr(speculator_cfg, "parallel_drafting"):
        return bool(speculator_cfg.parallel_drafting)
    method = str(getattr(speculative_config, "method", "") or "").lower()
    return method in ("dflash", "dflash2", "dspark")


class UniformVerifyCostModel:
    """Verify + draft + KV latency model for ``UNIFORM_BATCH`` CUDA graphs.

    Supports both:
      1. **Hardware-profiled tables** fitted from ``StepTimingSample`` sweeps
         on the exact captured FULL CUDA graphs ``(B_cap, q = k + bonus)`` across
         two context lengths (separating dense verify cost from KV-read slope,
         mirroring vLLM's ``fit_verify_cost_model``).
      2. **Calibrated analytical roofline fallback** (memory-bandwidth floor +
         per-token activation/expert slope + compute-bound ridge + draft model
         cost) when profiling is disabled or unavailable.
    """

    def __init__(
        self,
        *,
        max_k: int,
        bonus_tokens: int = 1,
        is_parallel_drafter: bool = True,
        captured_batch_sizes: Sequence[int] = (),
        verify_dense_ms: Mapping[tuple[int, int], float] | None = None,
        draft_ms_by_batch: Mapping[int, float] | None = None,
        kv_ms_per_token: float = 0.0,
        per_token_cost: float = 0.035,
        ridge_tokens: int = 12,
        compute_slope: float = 0.075,
        draft_cost_ratio: float = 0.18,
        kv_cost_ratio: float = 1e-5,
    ) -> None:
        self.max_k = max(1, int(max_k))
        self.bonus_tokens = max(1, int(bonus_tokens))
        self.is_parallel_drafter = bool(is_parallel_drafter)
        self.captured_batch_sizes = tuple(sorted({int(b) for b in captured_batch_sizes if b > 0}))
        self._verify_dense_ms: dict[tuple[int, int], float] = {
            (int(b), int(q)): max(float(v), 1e-6)
            for (b, q), v in (verify_dense_ms or {}).items()
        }
        self._draft_ms_by_batch: dict[int, float] = {
            int(b): max(float(v), 0.0)
            for b, v in (draft_ms_by_batch or {}).items()
        }
        self.kv_ms_per_token = max(float(kv_ms_per_token), 0.0)
        self.per_token_cost = max(float(per_token_cost), 0.0)
        self.ridge_tokens = max(1, int(ridge_tokens))
        self.compute_slope = max(float(compute_slope), 0.0)
        self.draft_cost_ratio = max(float(draft_cost_ratio), 0.0)
        self.kv_cost_ratio = max(float(kv_cost_ratio), 0.0)
        self._profiled = bool(self._verify_dense_ms)
        # Online real-step timing calibration (fixes MoE randomize_inputs bias):
        # (b_pad, k) -> [ema_ms, count] for steady-state verify + sample + draft.
        self._obs_step_ms: dict[tuple[int, int], float] = {}
        self._obs_step_count: dict[tuple[int, int], int] = {}

        # Pre-index profiled query lengths per captured batch size.
        self._q_curves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if self._profiled:
            by_b: dict[int, list[tuple[int, float]]] = defaultdict(list)
            for (b, q), ms in self._verify_dense_ms.items():
                by_b[b].append((q, ms))
            for b, pts in by_b.items():
                pts.sort()
                qs = np.asarray([p[0] for p in pts], dtype=np.float64)
                ys = np.maximum.accumulate(
                    np.asarray([p[1] for p in pts], dtype=np.float64)
                )
                self._q_curves[b] = (qs, ys)
            if not self.captured_batch_sizes:
                self.captured_batch_sizes = tuple(sorted(self._q_curves))

    @property
    def is_profiled(self) -> bool:
        return self._profiled

    @classmethod
    def from_config(
        cls,
        cfg: HybridAdaptiveConfig,
        *,
        max_k: int,
        bonus_tokens: int = 1,
        is_parallel_drafter: bool = True,
        captured_batch_sizes: Sequence[int] = (),
    ) -> UniformVerifyCostModel:
        return cls(
            max_k=max_k,
            bonus_tokens=bonus_tokens,
            is_parallel_drafter=is_parallel_drafter,
            captured_batch_sizes=captured_batch_sizes,
            per_token_cost=cfg.per_token_cost,
            ridge_tokens=cfg.ridge_tokens,
            compute_slope=cfg.compute_slope,
            draft_cost_ratio=cfg.draft_cost_ratio,
        )

    @classmethod
    def fit_from_timings(
        cls,
        samples: Iterable[Any],
        *,
        max_k: int,
        bonus_tokens: int = 1,
        is_parallel_drafter: bool = True,
    ) -> UniformVerifyCostModel:
        """Fit ``UniformVerifyCostModel`` from ``StepTimingSample``-like records.

        Separates per-KV-token attention read slope ``kv_ms_per_token`` from
        dense verify cost ``verify_dense_ms[(B, q)]`` using multiple context
        lengths at identical ``(B, q)`` (matching vLLM's
        ``fit_verify_cost_model``).
        """
        sample_list = list(samples)
        if not sample_list:
            raise ValueError("fit_from_timings requires at least one timing sample")

        # Prefer FULL CUDA-graph samples when available; fall back to all.
        cg_samples = [s for s in sample_list if getattr(s, "full_cudagraph", True)]
        use_samples = cg_samples if cg_samples else sample_list

        # Group by (num_reqs, q) -> num_kv_tokens -> [forward_ms]
        by_bq: dict[tuple[int, int], dict[int, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        draft_by_b: dict[int, list[float]] = defaultdict(list)
        for s in use_samples:
            num_reqs = int(s.num_reqs)
            num_toks = int(s.num_target_tokens)
            if num_reqs <= 0 or num_toks <= 0 or num_toks % num_reqs != 0:
                continue
            q = num_toks // num_reqs
            kv = int(getattr(s, "num_kv_tokens", 0))
            by_bq[(num_reqs, q)][kv].append(float(s.forward_ms))
            drafter_ms = float(getattr(s, "drafter_ms", 0.0))
            if drafter_ms >= 0.0:
                draft_by_b[num_reqs].append(drafter_ms)

        if not by_bq:
            raise ValueError("fit_from_timings found no uniform (B, q) samples")

        slopes: list[float] = []
        for by_kv in by_bq.values():
            if len(by_kv) < 2:
                continue
            lo_kv, hi_kv = min(by_kv), max(by_kv)
            if hi_kv > lo_kv:
                slope = (
                    float(np.median(by_kv[hi_kv])) - float(np.median(by_kv[lo_kv]))
                ) / float(hi_kv - lo_kv)
                slopes.append(slope)
        kv_ms = max(float(np.median(slopes)), 0.0) if slopes else 0.0

        verify_dense_ms: dict[tuple[int, int], float] = {}
        for (b, q), by_kv in sorted(by_bq.items()):
            adjusted = [
                ms - kv_ms * kv for kv, mss in by_kv.items() for ms in mss
            ]
            verify_dense_ms[(b, q)] = max(float(np.median(adjusted)), 1e-4)

        draft_ms_by_batch = {
            b: max(float(np.median(vals)), 0.0)
            for b, vals in sorted(draft_by_b.items())
        }
        captured_bs = tuple(sorted({b for b, _ in verify_dense_ms}))
        return cls(
            max_k=max_k,
            bonus_tokens=bonus_tokens,
            is_parallel_drafter=is_parallel_drafter,
            captured_batch_sizes=captured_bs,
            verify_dense_ms=verify_dense_ms,
            draft_ms_by_batch=draft_ms_by_batch,
            kv_ms_per_token=kv_ms,
        )

    def _pad_batch_size(self, batch_size: int) -> int:
        b = max(1, int(batch_size))
        if not self.captured_batch_sizes:
            return b
        for cap in self.captured_batch_sizes:
            if cap >= b:
                return cap
        return b

    def _interp_verify_for_bucket(self, bucket: int, q: int) -> float:
        qs, ys = self._q_curves[bucket]
        exact_idx = np.searchsorted(qs, q)
        if exact_idx < len(qs) and int(qs[exact_idx]) == q:
            return float(ys[exact_idx])
        if q <= qs[0]:
            return float(ys[0])
        if q >= qs[-1]:
            if len(qs) >= 2:
                slope = (ys[-1] - ys[-2]) / max(qs[-1] - qs[-2], 1.0)
                return float(ys[-1] + max(slope, 0.0) * (q - qs[-1]))
            return float(ys[-1] * (q / max(qs[-1], 1.0)))
        return float(np.interp(q, qs, ys))

    def verify_dense_cost_ms(self, batch_size: int, k: int) -> float:
        """Dense target verification latency (excluding KV-read term)."""
        b_pad = self._pad_batch_size(batch_size)
        q = max(1, int(k) + self.bonus_tokens)
        if self._profiled:
            if b_pad in self._q_curves:
                return self._interp_verify_for_bucket(b_pad, q)
            # Linear extrapolation above the largest captured batch bucket.
            caps = self.captured_batch_sizes
            hi = caps[-1]
            hi_cost = self._interp_verify_for_bucket(hi, q)
            if len(caps) >= 2:
                lo = caps[-2]
                lo_cost = self._interp_verify_for_bucket(lo, q)
                slope = max((hi_cost - lo_cost) / max(hi - lo, 1), 0.0)
                return hi_cost + slope * (b_pad - hi)
            return hi_cost * (b_pad / max(hi, 1))

        # Calibrated Strix Halo roofline analytical model (normalized units).
        n_tok = b_pad * q
        extra = max(n_tok - 1, 0)
        below = min(extra, self.ridge_tokens)
        above = max(extra - self.ridge_tokens, 0)
        return 1.0 + self.per_token_cost * below + self.compute_slope * above

    def draft_cost_ms(self, batch_size: int, k: int) -> float:
        """Drafter latency for proposing ``k`` speculative tokens at ``batch_size``."""
        k = max(0, int(k))
        b_pad = self._pad_batch_size(batch_size)
        if self._profiled and self._draft_ms_by_batch:
            if b_pad in self._draft_ms_by_batch:
                full_draft = self._draft_ms_by_batch[b_pad]
            else:
                bs = sorted(self._draft_ms_by_batch)
                hi = bs[-1]
                full_draft = self._draft_ms_by_batch[hi]
                if len(bs) >= 2:
                    lo = bs[-2]
                    slope = max(
                        (full_draft - self._draft_ms_by_batch[lo]) / max(hi - lo, 1),
                        0.0,
                    )
                    full_draft = full_draft + slope * max(b_pad - hi, 0)
        else:
            full_draft = self.draft_cost_ratio * (
                1.0 + self.per_token_cost * max(b_pad - 1, 0)
            )

        if self.is_parallel_drafter:
            # DFlash / DFlash2 / DSpark: k=0 skips query forward, but still
            # runs context KV precompute + metadata prep (~50% of full draft).
            return 0.50 * full_draft if k == 0 else full_draft

        # MTP / EAGLE autoregressive drafter: prefill sync + (k-1) decode steps.
        if k == 0:
            return (0.55 if self.max_k > 1 else 0.65) * full_draft
        base_frac = 0.35 if self.max_k > 1 else 1.0
        step_frac = min(float(k) / float(self.max_k), 1.0)
        return full_draft * (base_frac + (1.0 - base_frac) * step_frac)

    def observe_step_timing(
        self,
        batch_size: int,
        k: int,
        step_ms: float,
        total_kv_tokens: int = 0,
    ) -> None:
        """Fold a real non-blocking GPU step latency into ``(B_pad, k)``.

        Corrects offline ``randomize_inputs=True`` MoE expert-routing inflation
        with actual served verify + sampling + draft latency.
        """
        if not self._profiled or step_ms <= 0.0 or not math.isfinite(step_ms):
            return
        b_pad = self._pad_batch_size(batch_size)
        ki = max(0, int(k))
        prior = self.verify_dense_cost_ms(b_pad, ki) + self.draft_cost_ms(b_pad, ki)
        kv_term = self.kv_ms_per_token * max(int(total_kv_tokens), 0)
        adj_ms = step_ms - kv_term
        # Reject extreme JIT/preemption outliers so one spike cannot poison the curve.
        if adj_ms < 0.25 * prior or adj_ms > 4.0 * prior:
            return
        key = (b_pad, ki)
        prev = self._obs_step_ms.get(key)
        if prev is None:
            self._obs_step_ms[key] = adj_ms
            self._obs_step_count[key] = 1
        else:
            self._obs_step_ms[key] = 0.80 * prev + 0.20 * adj_ms
            self._obs_step_count[key] = self._obs_step_count.get(key, 0) + 1

    def observed_count(self, batch_size: int, k: int | None = None) -> int:
        b_pad = self._pad_batch_size(batch_size)
        if k is not None:
            return self._obs_step_count.get((b_pad, max(0, int(k))), 0)
        return sum(
            cnt for (b, _), cnt in self._obs_step_count.items() if b == b_pad
        )

    def _bucket_scale(self, b_pad: int) -> float:
        """Bucket-level real/profiled latency ratio across observed widths."""
        if not self._obs_step_count:
            return 1.0
        num = 0.0
        den = 0.0
        for (ob_b, ob_k), ob_cnt in self._obs_step_count.items():
            if ob_b != b_pad or ob_cnt <= 0:
                continue
            ob_prior = self.verify_dense_cost_ms(b_pad, ob_k) + self.draft_cost_ms(
                b_pad, ob_k
            )
            if ob_prior <= 0.0:
                continue
            # Cap per-width weight so one heavily visited width doesn't drown
            # out newly calibrated widths in the same bucket.
            wt = min(float(ob_cnt), 8.0)
            num += wt * (self._obs_step_ms[(b_pad, ob_k)] / ob_prior)
            den += wt
        if den <= 0.0:
            return 1.0
        return (num + 2.0) / (den + 2.0)

    def _blended_base_cost_ms(self, b_pad: int, ki: int) -> float:
        prior = self.verify_dense_cost_ms(b_pad, ki) + self.draft_cost_ms(b_pad, ki)
        scaled_prior = prior * self._bucket_scale(b_pad)
        cnt = self._obs_step_count.get((b_pad, ki), 0)
        if cnt <= 0:
            return scaled_prior
        w = float(cnt) / (float(cnt) + 3.0)
        return (1.0 - w) * scaled_prior + w * self._obs_step_ms[(b_pad, ki)]

    def step_cost_ms(
        self, batch_size: int, k: int, total_kv_tokens: int = 0
    ) -> float:
        """Total step latency ``verify_dense + draft + kv_read`` (strictly > 0)."""
        b_pad = self._pad_batch_size(batch_size)
        ki = max(0, int(k))
        kv_term = (
            (self.kv_ms_per_token if self._profiled else self.kv_cost_ratio)
            * max(int(total_kv_tokens), 0)
        )
        base = self._blended_base_cost_ms(b_pad, ki)
        # Keep cost curve monotone in k across online-calibrated neighbors at
        # the same batch bucket so calibrating one width never inverts another.
        if self._obs_step_count:
            for (ob_b, ob_k), ob_cnt in self._obs_step_count.items():
                if ob_b != b_pad or ob_cnt <= 0 or ob_k == ki:
                    continue
                ob_cost = self._blended_base_cost_ms(b_pad, ob_k)
                if ob_k < ki and base < ob_cost:
                    base = ob_cost
                elif ob_k > ki and base > ob_cost:
                    base = ob_cost
        return max(base + kv_term, 1e-6)

    def summary_str(self, widths: Sequence[int]) -> str:
        """Compact one-line summary of profiled step costs for B in {1, 4, 8}."""
        bs = [
            b
            for b in (1, 4, 8)
            if b in self.captured_batch_sizes
        ] or list(self.captured_batch_sizes[:3])
        parts: list[str] = []
        for b in bs:
            ks = ",".join(
                f"k{k}={self.step_cost_ms(b, k):.1f}" for k in widths
            )
            parts.append(f"B{b}[{ks}]")
        return " ".join(parts)


class AcceptanceTracker:
    """Right-censored per-position & per-request acceptance rate tracker.

    Uses the exact right-censored geometric MLE denominator
    ``trials = min(num_accepted + 1, num_verified)`` so shrinking ``K_step``
    never introduces downward truncation bias and allows immediate expansion
    when a workload becomes easier.
    """

    def __init__(
        self,
        max_k: int,
        *,
        ema_decay: float = 0.85,
        req_ema_decay: float = 0.75,
        pos_ema_decay: float = 0.90,
        unobserved_decay: float = 0.95,
        init_accept_rate: float = 0.65,
        prior_weight: float = 4.0,
        req_prior_weight: float = 3.0,
        pos_prior_weight: float = 4.0,
        max_tracked_reqs: int = 4096,
    ) -> None:
        self.max_k = max(1, int(max_k))
        self.ema_decay = float(ema_decay)
        self.req_ema_decay = float(req_ema_decay)
        self.pos_ema_decay = float(pos_ema_decay)
        self.unobserved_decay = float(unobserved_decay)
        self.init_accept_rate = float(init_accept_rate)
        self.prior_weight = float(prior_weight)
        self.req_prior_weight = float(req_prior_weight)
        self.pos_prior_weight = float(pos_prior_weight)
        self.max_tracked_reqs = max(64, int(max_tracked_reqs))

        self._global_acc: float = 0.0
        self._global_trials: float = 0.0
        self._pos_acc = np.zeros(self.max_k, dtype=np.float64)
        self._pos_trials = np.zeros(self.max_k, dtype=np.float64)
        # req_id -> [ema_acc, ema_trials]
        self._req_stats: dict[str, list[float]] = {}
        self.num_observations: int = 0

    @property
    def global_accept_rate(self) -> float:
        num = self._global_acc + self.prior_weight * self.init_accept_rate
        den = self._global_trials + self.prior_weight
        return float(np.clip(num / den, 0.0, 0.995))

    def position_accept_rates(self) -> np.ndarray:
        """Per-position conditional acceptance probabilities ``[max_k]``."""
        alpha = self.global_accept_rate
        num = self._pos_acc + self.pos_prior_weight * alpha
        den = self._pos_trials + self.pos_prior_weight
        return np.clip(num / den, 0.0, 0.995)

    def request_accept_rate(self, req_id: str) -> float:
        alpha = self.global_accept_rate
        entry = self._req_stats.get(req_id)
        if entry is None:
            return alpha
        num = entry[0] + self.req_prior_weight * alpha
        den = entry[1] + self.req_prior_weight
        return float(np.clip(num / den, 0.0, 0.995))

    def observe(self, req_id: str, num_accepted: int, num_verified: int) -> None:
        """Fold one request's exact verification outcome into the tracker."""
        k = min(int(num_verified), self.max_k)
        if k <= 0:
            return
        a = max(0, min(int(num_accepted), k))
        trials = min(a + 1, k)

        # Global right-censored geometric EMA.
        self._global_acc = self.ema_decay * self._global_acc + float(a)
        self._global_trials = self.ema_decay * self._global_trials + float(trials)

        # Per-position conditional hazard EMA (only observed positions updated;
        # unobserved tail gently decays toward the current global rate).
        for j in range(trials):
            y = 1.0 if j < a else 0.0
            self._pos_acc[j] = self.pos_ema_decay * self._pos_acc[j] + y
            self._pos_trials[j] = self.pos_ema_decay * self._pos_trials[j] + 1.0
        if k < self.max_k:
            self._pos_acc[k:] *= self.unobserved_decay
            self._pos_trials[k:] *= self.unobserved_decay

        # Per-request EMA.
        entry = self._req_stats.get(req_id)
        if entry is None:
            if len(self._req_stats) >= self.max_tracked_reqs:
                # Evict oldest entry (dict preserves insertion order).
                self._req_stats.pop(next(iter(self._req_stats)), None)
            self._req_stats[req_id] = [float(a), float(trials)]
        else:
            entry[0] = self.req_ema_decay * entry[0] + float(a)
            entry[1] = self.req_ema_decay * entry[1] + float(trials)

        self.num_observations += 1

    def observe_batch(self, observations: Iterable[tuple[str, int, int]]) -> None:
        for req_id, num_accepted, num_verified in observations:
            self.observe(req_id, num_accepted, num_verified)

    def on_requests_finished(self, finished_req_ids: Iterable[str]) -> None:
        for req_id in finished_req_ids:
            self._req_stats.pop(req_id, None)

    def batch_survival_curve(
        self,
        batch_size: int,
        *,
        req_ids: Sequence[str] | None = None,
        conf_survival: np.ndarray | None = None,
        conf_weight: float = 0.0,
    ) -> np.ndarray:
        """Expected per-position survival ``S[0..max_k-1]`` averaged over the batch."""
        b = max(1, int(batch_size))
        alpha_global = self.global_accept_rate
        pos_rates = self.position_accept_rates()
        # Relative position shape captures non-geometric decay (e.g. DFlash2).
        shape_ratio = np.clip(
            pos_rates / max(alpha_global, 1e-3), 0.5, 1.5
        )

        if req_ids:
            surv_sum = np.zeros(self.max_k, dtype=np.float64)
            n_known = min(len(req_ids), b)
            for rid in req_ids[:n_known]:
                a_r = self.request_accept_rate(rid)
                p_r = np.clip(a_r * shape_ratio, 0.0, 0.995)
                surv_sum += np.cumprod(p_r)
            if n_known < b:
                base_surv = np.cumprod(pos_rates)
                surv_sum += (b - n_known) * base_surv
            obs_surv = surv_sum / float(b)
        else:
            obs_surv = np.cumprod(pos_rates)

        if conf_survival is not None and conf_weight > 0.0:
            cs = np.asarray(conf_survival, dtype=np.float64)
            if cs.ndim == 1 and cs.shape[0] >= self.max_k:
                cs = np.clip(np.nan_to_num(cs[: self.max_k], nan=0.0), 0.0, 1.0)
                w = float(np.clip(conf_weight, 0.0, 1.0))
                return w * cs + (1.0 - w) * obs_surv
        return obs_surv

    def expected_batch_tokens(
        self,
        batch_size: int,
        widths: Sequence[int],
        *,
        req_ids: Sequence[str] | None = None,
        conf_survival: np.ndarray | None = None,
        conf_weight: float = 0.0,
        bonus_tokens: int = 1,
    ) -> dict[int, float]:
        """Expected total emitted tokens (bonus + accepted drafts) per step."""
        b = max(1, int(batch_size))
        mean_surv = self.batch_survival_curve(
            b,
            req_ids=req_ids,
            conf_survival=conf_survival,
            conf_weight=conf_weight,
        )
        cum_surv = np.concatenate(([0.0], np.cumsum(mean_surv)))
        out: dict[int, float] = {}
        for k in widths:
            ki = max(0, min(int(k), self.max_k))
            out[int(k)] = float(b) * (float(bonus_tokens) + float(cum_surv[ki]))
        return out


def _is_stream_capturing(device: Any) -> bool:
    """Return True when the current CUDA/ROCm stream is capturing a graph."""
    try:
        import torch

        if getattr(device, "type", None) != "cuda":
            return False
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


class AsyncConfidenceBridge:
    """Zero-host-sync GPU -> pinned-CPU bridge for batch-mean draft survival.

    Mirrors ``suffix_cascade._SuffixHotState``: never calls ``.synchronize()``,
    ``.item()`` on a GPU tensor, or ``.cpu()`` blocking copy. Computes the
    batch-mean cumulative survival curve ``[max_k]`` in pre-allocated device
    scratch, copies it asynchronously on a dedicated stream, and polls
    non-blockingly with ``event.query()``.
    """

    def __init__(
        self,
        max_num_reqs: int,
        max_k: int,
        device: Any,
        *,
        max_stale_polls: int = 4,
    ) -> None:
        import torch

        self.max_num_reqs = max(1, int(max_num_reqs))
        self.max_k = max(1, int(max_k))
        self.device = torch.device(device)
        self.max_stale_polls = max(1, int(max_stale_polls))
        self._is_cuda = self.device.type == "cuda"

        self._surv_scratch = torch.empty(
            (self.max_num_reqs, self.max_k), dtype=torch.float32, device=self.device
        )
        self._mean_dev = torch.zeros(
            (self.max_k,), dtype=torch.float32, device=self.device
        )
        if self._is_cuda:
            self._mean_host = torch.zeros(
                (self.max_k,), dtype=torch.float32, pin_memory=True
            )
            self._copy_stream: Any = torch.cuda.Stream(device=self.device)
            self._copy_event: Any = torch.cuda.Event()
        else:
            self._mean_host = torch.zeros((self.max_k,), dtype=torch.float32)
            self._copy_stream = None
            self._copy_event = None

        self.pending: bool = False
        self._latest_survival: np.ndarray | None = None
        self._stale_polls: int = 0

    def _consume_if_ready(self) -> None:
        if not self.pending:
            return
        if self._copy_event is not None and not self._copy_event.query():
            return
        self.pending = False
        self._latest_survival = self._mean_host.numpy().copy()
        self._stale_polls = 0

    def publish(self, confidence_probs: Any, num_reqs: int) -> None:
        """Compute batch-mean survival on device and enqueue non-blocking D2H.

        Strictly a no-op during CUDA graph capture or when ``num_reqs <= 0``.
        """
        if num_reqs <= 0 or _is_stream_capturing(self.device):
            return
        import torch

        self._consume_if_ready()
        if self.pending:
            # Previous async D2H still in flight: skip rather than blocking.
            return

        n = min(int(num_reqs), self.max_num_reqs, int(confidence_probs.shape[0]))
        k = min(self.max_k, int(confidence_probs.shape[1]))
        if n <= 0 or k <= 0:
            return

        probs = confidence_probs[:n, :k].to(torch.float32)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
        surv = self._surv_scratch[:n, :k]
        torch.cumprod(probs, dim=1, out=surv)
        self._mean_dev.zero_()
        torch.mean(surv, dim=0, out=self._mean_dev[:k])

        if self._is_cuda:
            cur_stream = torch.cuda.current_stream(self.device)
            self._copy_stream.wait_stream(cur_stream)
            with torch.cuda.stream(self._copy_stream):
                self._mean_host.copy_(self._mean_dev, non_blocking=True)
                self._copy_event.record(self._copy_stream)
            self.pending = True
        else:
            self._mean_host.copy_(self._mean_dev)
            self._latest_survival = self._mean_host.numpy().copy()
            self._stale_polls = 0

    def poll(self) -> np.ndarray | None:
        """Non-blocking poll returning latest batch-mean survival or ``None``."""
        self._consume_if_ready()
        if self._latest_survival is None:
            return None
        if self._stale_polls >= self.max_stale_polls:
            return None
        self._stale_polls += 1
        return self._latest_survival


class AsyncStepTimer:
    """Zero-host-sync GPU step timer for online cost-model calibration.

    Uses a small pre-allocated ring of ``torch.cuda.Event(enable_timing=True)``
    pairs, polling completed steps non-blockingly via ``event.query()``. Never
    calls ``.synchronize()``, and is a strict no-op during CUDA graph capture.
    """

    def __init__(
        self,
        cost_model: UniformVerifyCostModel,
        device: Any,
        *,
        ring_size: int = 4,
    ) -> None:
        import torch

        self.cost_model = cost_model
        self.device = torch.device(device)
        self._is_cuda = self.device.type == "cuda"
        self._ring_size = max(2, int(ring_size))
        if self._is_cuda:
            self._events: list[tuple[Any, Any]] = [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(self._ring_size)
            ]
        else:
            self._events = []
        # Each pending entry: (slot_idx, batch_size, k, total_kv_tokens)
        self._pending: list[tuple[int, int, int, int]] = []
        self._free_slots: list[int] = list(range(self._ring_size))
        self._active: tuple[int, int, int, int] | None = None

    def poll(self) -> int:
        """Consume completed GPU timings without ever blocking."""
        if not self._is_cuda or not self._pending:
            return 0
        consumed = 0
        still_pending: list[tuple[int, int, int, int]] = []
        for slot, b, k, kv in self._pending:
            start_ev, end_ev = self._events[slot]
            if end_ev.query():
                try:
                    ms = float(start_ev.elapsed_time(end_ev))
                    self.cost_model.observe_step_timing(b, k, ms, kv)
                except Exception:
                    pass
                self._free_slots.append(slot)
                consumed += 1
            else:
                still_pending.append((slot, b, k, kv))
        self._pending = still_pending
        return consumed

    def begin_step(
        self, batch_size: int, k: int, total_kv_tokens: int = 0
    ) -> None:
        if not self._is_cuda:
            return
        self.poll()
        if self._active is not None:
            self._free_slots.append(self._active[0])
            self._active = None
        if batch_size <= 0 or k < 0 or _is_stream_capturing(self.device):
            return
        if not self._free_slots:
            return
        import torch

        slot = self._free_slots.pop()
        start_ev, _ = self._events[slot]
        start_ev.record(torch.cuda.current_stream(self.device))
        self._active = (slot, int(batch_size), int(k), max(int(total_kv_tokens), 0))

    def cancel_step(self) -> None:
        if self._active is not None:
            self._free_slots.append(self._active[0])
            self._active = None

    def end_step(self) -> None:
        if self._active is None:
            return
        slot, b, k, kv = self._active
        self._active = None
        if not self._is_cuda or _is_stream_capturing(self.device):
            self._free_slots.append(slot)
            return
        import torch

        _, end_ev = self._events[slot]
        end_ev.record(torch.cuda.current_stream(self.device))
        self._pending.append((slot, b, k, kv))


class HybridAdaptiveController:
    """Batch-uniform adaptive verification width controller with hysteresis.

    Selects one uniform ``K_step in candidate_widths`` per decode step to
    maximize expected ``accepted_tokens / step_cost_ms(B, k, kv)``.
    """

    def __init__(
        self,
        *,
        candidate_widths: Sequence[int],
        cost_model: UniformVerifyCostModel,
        cfg: HybridAdaptiveConfig | None = None,
        bonus_tokens: int = 1,
        confidence_bridge: AsyncConfidenceBridge | None = None,
    ) -> None:
        self.cfg = cfg or HybridAdaptiveConfig()
        widths = tuple(sorted({int(k) for k in candidate_widths if int(k) >= 0}))
        if not widths:
            widths = (0,)
        self.candidate_widths = widths
        self.max_k = max(widths)
        self.min_nonzero_k = next((k for k in widths if k > 0), 0)
        self.bonus_tokens = max(1, int(bonus_tokens))
        self.cost_model = cost_model
        self.confidence_bridge = confidence_bridge

        self.tracker = AcceptanceTracker(
            max(1, self.max_k),
            ema_decay=self.cfg.ema_decay,
            req_ema_decay=self.cfg.req_ema_decay,
            pos_ema_decay=self.cfg.pos_ema_decay,
            unobserved_decay=self.cfg.unobserved_decay,
            init_accept_rate=self.cfg.init_accept_rate,
            prior_weight=self.cfg.prior_weight,
            req_prior_weight=self.cfg.req_prior_weight,
            pos_prior_weight=self.cfg.pos_prior_weight,
        )

        self._current_k: int | None = None
        self._last_batch_bucket: int | None = None
        self._pending_dir: int = 0  # -1 shrink, +1 expand, 0 none
        self._pending_count: int = 0
        self._zero_steps: int = 0
        self._known_req_ids: set[str] = set()
        self._bucket_base_warmup: dict[int, int] = {}
        self._width_counts: dict[tuple[int, int], int] = defaultdict(int)
        self.num_steps: int = 0
        self.num_switches: int = 0

    def update_cost_model(self, cost_model: UniformVerifyCostModel) -> None:
        self.cost_model = cost_model

    def attach_confidence_bridge(self, bridge: AsyncConfidenceBridge) -> None:
        self.confidence_bridge = bridge

    def observe_verification(
        self, req_id: str, num_accepted: int, num_verified: int
    ) -> None:
        self.tracker.observe(req_id, num_accepted, num_verified)

    def observe_batch(self, observations: Iterable[tuple[str, int, int]]) -> None:
        self.tracker.observe_batch(observations)

    def on_requests_finished(self, finished_req_ids: Iterable[str]) -> None:
        finished = list(finished_req_ids)
        self.tracker.on_requests_finished(finished)
        for rid in finished:
            self._known_req_ids.discard(rid)

    def _closest_width(self, target: int) -> int:
        return min(self.candidate_widths, key=lambda k: (abs(k - target), -k))

    def score_widths(
        self,
        batch_size: int,
        *,
        req_ids: Sequence[str] | None = None,
        total_kv_tokens: int = 0,
        conf_survival: np.ndarray | None = None,
    ) -> dict[int, float]:
        """Return ``{k: expected_tokens_per_ms}`` for every candidate width."""
        cw = self.cfg.conf_weight if conf_survival is not None else 0.0
        exp_tokens = self.tracker.expected_batch_tokens(
            batch_size,
            self.candidate_widths,
            req_ids=req_ids,
            conf_survival=conf_survival,
            conf_weight=cw,
            bonus_tokens=self.bonus_tokens,
        )
        return {
            k: exp_tokens[k]
            / self.cost_model.step_cost_ms(batch_size, k, total_kv_tokens)
            for k in self.candidate_widths
        }

    def select_width(
        self,
        batch_size: int,
        *,
        req_ids: Sequence[str] | None = None,
        total_kv_tokens: int = 0,
        base_width: int | None = None,
        conf_survival: np.ndarray | None = None,
    ) -> int:
        """Choose the uniform verification width ``K_step`` for this batch."""
        if batch_size <= 0:
            return 0
        self.num_steps += 1

        if conf_survival is None and self.confidence_bridge is not None:
            conf_survival = self.confidence_bridge.poll()

        # Track whether any brand-new request entered the batch.
        new_req_arrived = False
        if req_ids:
            req_set = set(req_ids)
            new_req_arrived = bool(req_set - self._known_req_ids)
            self._known_req_ids.update(req_set)

        scores = self.score_widths(
            batch_size,
            req_ids=req_ids,
            total_kv_tokens=total_kv_tokens,
            conf_survival=conf_survival,
        )
        # Deterministic tie-break: prefer smaller width on exact tie (lower risk).
        best_k = max(self.candidate_widths, key=lambda k: (scores[k], -k))
        bucket = self.cost_model._pad_batch_size(batch_size)

        # When a recipe supplies an explicit batch-size schedule (base_width)
        # and online timing calibration is active on a profiled model, seed
        # each newly entered batch bucket at base_width for up to 3 steps so
        # real GPU timing calibrates the baseline width before deviating.
        if (
            base_width is not None
            and self.cfg.online_timing
            and self.cost_model.is_profiled
            and self.cost_model.observed_count(bucket, self._closest_width(base_width)) < 3
            and self._bucket_base_warmup.get(bucket, 0) < 3
        ):
            chosen = self._closest_width(base_width)
            self._bucket_base_warmup[bucket] = self._bucket_base_warmup.get(bucket, 0) + 1
            self._current_k = chosen
            self._last_batch_bucket = bucket
            self._pending_dir = 0
            self._pending_count = 0
            self._zero_steps = 1 if chosen == 0 else 0
            self._width_counts[(bucket, chosen)] += 1
            return chosen

        # Cold start before any observation: honor base_width if supplied, else best_k.
        if self._current_k is None:
            if base_width is not None and self.tracker.num_observations == 0:
                chosen = self._closest_width(base_width)
            else:
                chosen = best_k
            self._current_k = chosen
            self._last_batch_bucket = bucket
            self._zero_steps = 1 if chosen == 0 else 0
            self._width_counts[(bucket, chosen)] += 1
            return chosen

        cur_k = self._current_k
        cur_score = scores.get(cur_k, 0.0)
        best_score = scores[best_k]

        # Zero-width probe so the controller can never get permanently stuck
        # at K=0 with no verification observations.
        if cur_k == 0 and self.min_nonzero_k > 0:
            if best_k > 0:
                # External confidence or new-request rate already favors >0.
                pass
            elif new_req_arrived or self._zero_steps >= self.cfg.probe_interval:
                self._zero_steps = 0
                self._width_counts[(bucket, self.min_nonzero_k)] += 1
                return self.min_nonzero_k
            else:
                self._zero_steps += 1
                self._width_counts[(bucket, 0)] += 1
                return 0

        bucket_changed = (
            self._last_batch_bucket is not None
            and bucket != self._last_batch_bucket
        )
        self._last_batch_bucket = bucket

        if best_k == cur_k:
            self._pending_dir = 0
            self._pending_count = 0
            if cur_k == 0:
                self._zero_steps += 1
            self._width_counts[(bucket, cur_k)] += 1
            return cur_k

        rel_gain = (best_score - cur_score) / max(cur_score, 1e-12)
        margin = self.cfg.switch_margin
        if rel_gain <= margin:
            self._pending_dir = 0
            self._pending_count = 0
            if cur_k == 0:
                self._zero_steps += 1
            self._width_counts[(bucket, cur_k)] += 1
            return cur_k

        direction = 1 if best_k > cur_k else -1
        # Fast-switch when batch-size bucket changed or relative gain is large
        # (>= 3x switch_margin); otherwise require hysteresis_steps confirmations.
        fast_switch = bucket_changed or (
            margin > 0.0 and rel_gain >= 3.0 * margin
        )
        if fast_switch:
            self._current_k = best_k
            self._pending_dir = 0
            self._pending_count = 0
            self._zero_steps = 1 if best_k == 0 else 0
            self.num_switches += 1
            self._width_counts[(bucket, best_k)] += 1
            return best_k

        if direction == self._pending_dir:
            self._pending_count += 1
        else:
            self._pending_dir = direction
            self._pending_count = 1

        if self._pending_count >= self.cfg.hysteresis_steps:
            self._current_k = best_k
            self._pending_dir = 0
            self._pending_count = 0
            self._zero_steps = 1 if best_k == 0 else 0
            self.num_switches += 1
            self._width_counts[(bucket, best_k)] += 1
            return best_k

        if cur_k == 0:
            self._zero_steps += 1
        self._width_counts[(bucket, cur_k)] += 1
        return cur_k

    def diagnostics(self) -> dict[str, Any]:
        return {
            "candidate_widths": self.candidate_widths,
            "current_k": self._current_k,
            "global_accept_rate": round(self.tracker.global_accept_rate, 4),
            "position_accept_rates": [
                round(float(x), 4) for x in self.tracker.position_accept_rates()
            ],
            "num_observations": self.tracker.num_observations,
            "num_steps": self.num_steps,
            "num_switches": self.num_switches,
            "cost_profiled": self.cost_model.is_profiled,
            "width_counts": {
                f"B{b}_k{k}": cnt
                for (b, k), cnt in sorted(self._width_counts.items())
            },
            "obs_step_ms": {
                f"B{b}_k{k}": round(ms, 2)
                for (b, k), ms in sorted(self.cost_model._obs_step_ms.items())
            },
        }


class _HybridAdaptiveWidthLookup:
    """Drop-in replacement for ``Scheduler.dynamic_sd_lookup``.

    Reads active ``req_ids`` and ``total_kv_tokens`` from ``scheduler.running``
    in O(B) with zero allocations or GPU syncs, and composes cleanly with any
    pre-existing ``base_lookup`` (static schedule list or ``suffix_cascade``
    dynamic width lookup).
    """

    def __init__(
        self,
        controller: HybridAdaptiveController,
        scheduler: Any,
        base_lookup: Any = None,
    ) -> None:
        self.controller = controller
        self._scheduler_ref = weakref.ref(scheduler) if scheduler is not None else None
        self.base_lookup = base_lookup

    def _active_batch_context(self, batch_size: int) -> tuple[list[str], int]:
        sched = self._scheduler_ref() if self._scheduler_ref is not None else None
        if sched is None:
            return [], 0
        running = getattr(sched, "running", None)
        if not running:
            return [], 0
        req_ids: list[str] = []
        total_kv = 0
        for req in running[:batch_size]:
            rid = getattr(req, "request_id", None)
            if rid is not None:
                req_ids.append(rid)
            total_kv += int(getattr(req, "num_computed_tokens", 0) or 0)
        return req_ids, total_kv

    def __getitem__(self, batch_size: int) -> int:
        if batch_size <= 0:
            return 0
        base_width: int | None = None
        if self.base_lookup is not None:
            # Compose cleanly with suffix_cascade._DynamicSuffixWidthLookup:
            # when suffix matches are hot, preserve its wide width so suffix
            # speculation keeps its full burst throughput.
            suffix_state = getattr(self.base_lookup, "state", None)
            suffix_wide = getattr(self.base_lookup, "wide_k", None)
            if suffix_state is not None and suffix_wide is not None:
                suffix_k = int(self.base_lookup[batch_size])
                if getattr(suffix_state, "last_hot", False) or (
                    getattr(suffix_state, "cooldown", 0) > 0
                ):
                    return suffix_k
                base_width = suffix_k
            elif isinstance(self.base_lookup, (list, tuple)) and batch_size < len(
                self.base_lookup
            ):
                base_width = int(self.base_lookup[batch_size])

        req_ids, total_kv = self._active_batch_context(batch_size)
        return self.controller.select_width(
            batch_size,
            req_ids=req_ids or None,
            total_kv_tokens=total_kv,
            base_width=base_width,
        )


def _vllm_config_architectures(vllm_config: Any) -> list[str]:
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return []
    hf_config = getattr(model_config, "hf_config", None)
    archs = list(getattr(hf_config, "architectures", None) or ())
    arch = getattr(model_config, "architecture", None)
    if arch:
        archs.append(arch)
    return archs


def is_enabled_for_config(
    vllm_config: Any,
    cfg: HybridAdaptiveConfig | None = None,
) -> bool:
    """Whether batch-uniform adaptive verification is active for ``vllm_config``."""
    if disabled("hybrid_adaptive"):
        return False
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None:
        return False
    method = str(getattr(spec, "method", "") or "").lower()
    if method == "suffix":
        return False
    if int(getattr(spec, "num_speculative_tokens", 0) or 0) <= 0:
        return False
    # If upstream varlen adaptive verification is explicitly enabled, yield to it.
    if getattr(spec, "enable_adaptive_verification", False):
        return False

    explicit_env = os.environ.get("STRIX_HYBRID_ADAPTIVE", "").strip()
    if explicit_env.lower() in ("0", "off", "false", "no", "none"):
        return False
    if explicit_env or "hybrid_adaptive" in _env_names("STRIX_ENABLE"):
        return True
    gated_archs = ARCH_GATED.get("hybrid_adaptive", ())
    if not gated_archs:
        return False
    return any(a in gated_archs for a in _vllm_config_architectures(vllm_config))


def _register_controller(controller: HybridAdaptiveController) -> None:
    global _PENDING_COST_MODEL, _PENDING_CONF_BRIDGE
    # Prune dead refs.
    _CONTROLLERS[:] = [ref for ref in _CONTROLLERS if ref() is not None]
    _CONTROLLERS.append(weakref.ref(controller))
    if _PENDING_COST_MODEL is not None:
        controller.update_cost_model(_PENDING_COST_MODEL)
    if _PENDING_CONF_BRIDGE is not None:
        controller.attach_confidence_bridge(_PENDING_CONF_BRIDGE)


def _publish_cost_model(cost_model: UniformVerifyCostModel) -> None:
    global _PENDING_COST_MODEL
    _PENDING_COST_MODEL = cost_model
    for ref in list(_CONTROLLERS):
        ctrl = ref()
        if ctrl is not None:
            ctrl.update_cost_model(cost_model)


def _publish_confidence_bridge(bridge: AsyncConfidenceBridge) -> None:
    global _PENDING_CONF_BRIDGE
    _PENDING_CONF_BRIDGE = bridge
    for ref in list(_CONTROLLERS):
        ctrl = ref()
        if ctrl is not None:
            ctrl.attach_confidence_bridge(bridge)


def _profile_uniform_costs(
    runner: Any, cfg: HybridAdaptiveConfig, logger: Any
) -> UniformVerifyCostModel | None:
    """Profile captured FULL uniform decode ``(B, q)`` CUDA graphs on ``runner``."""
    cg_mgr = getattr(runner, "cudagraph_manager", None)
    step_timing = getattr(runner, "step_timing", None)
    spec = getattr(runner, "speculative_config", None)
    if cg_mgr is None or step_timing is None or spec is None:
        return None

    from vllm.config.compilation import CUDAGraphMode

    graphs = getattr(cg_mgr, "graphs", None) or {}
    shapes = sorted(
        {
            (int(desc.num_reqs), int(desc.uniform_token_count))
            for desc in graphs
            if desc.cg_mode == CUDAGraphMode.FULL
            and desc.num_reqs is not None
            and desc.uniform_token_count is not None
            and desc.num_active_loras == 0
            and desc.num_ubatches == 1
        }
    )
    if not shapes:
        return None

    max_model_len = int(
        getattr(runner, "max_model_len", cfg.profile_context_len)
        or cfg.profile_context_len
    )
    long_ctx = min(cfg.profile_context_len, max(64, max_model_len // 2))
    short_ctx = max(16, long_ctx // 8)
    # Profile all (B, q) at short_ctx, and only the 4 corner shapes at long_ctx
    # to fit the scalar KV slope (~2x faster startup with identical accuracy).
    all_bs = sorted({b for b, _ in shapes})
    all_qs = sorted({q for _, q in shapes})
    corner_shapes = {
        (b, q)
        for b in (all_bs[0], all_bs[-1])
        for q in (all_qs[0], all_qs[-1])
        if (b, q) in set(shapes)
    }

    with step_timing.collect() as timings:
        for b, q in shapes:
            ctxs = (
                (short_ctx, long_ctx)
                if long_ctx > short_ctx and (b, q) in corner_shapes
                else (short_ctx,)
            )
            for ctx in ctxs:
                for _ in range(cfg.profile_replays):
                    runner._dummy_run(
                        num_tokens=b * q,
                        num_reqs=b,
                        context_len=ctx,
                        skip_eplb=True,
                        randomize_inputs=True,
                    )

    if not timings:
        return None

    try:
        import torch

        if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "empty_cache"):
            torch.accelerator.empty_cache()
    except Exception:
        pass

    max_k = int(getattr(spec, "num_speculative_tokens", 1) or 1)
    bonus = int(
        getattr(
            getattr(runner, "model_state", None),
            "num_new_sampled_tokens_per_step",
            1,
        )
        or 1
    )
    model = UniformVerifyCostModel.fit_from_timings(
        timings,
        max_k=max_k,
        bonus_tokens=bonus,
        is_parallel_drafter=is_parallel_speculator_config(spec),
    )
    widths = resolve_candidate_widths(spec, cfg)
    logger.info(
        "libstrix: hybrid_adaptive profiled %d FULL (B, q) graphs "
        "(kv_ms_per_tok=%.4g, bs=%s) %s",
        len(shapes),
        model.kv_ms_per_token,
        model.captured_batch_sizes,
        model.summary_str(widths),
    )
    return model


def register() -> None:
    """Install batch-uniform adaptive verification hooks when opted in or gated."""
    global _installed
    if _installed or disabled("hybrid_adaptive"):
        return

    arch_gated_default = bool(ARCH_GATED.get("hybrid_adaptive"))
    cfg = parse_config(arch_gated_default=arch_gated_default)
    if cfg is None:
        return

    from vllm.config.vllm import VllmConfig
    from vllm.logger import init_logger
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu import model_runner as mr_mod
    from vllm.v1.worker.gpu import spec_decode as sd_mod
    from vllm.v1.worker.gpu.spec_decode.autoregressive import (
        cudagraph_utils as ar_cg_mod,
    )

    logger = init_logger(f"vllm.{__name__}")

    # 1. Capture FULL UNIFORM_BATCH decode CUDA graphs for every candidate width
    #    k + bonus (varlen_decode stays False).
    orig_get_q = VllmConfig.get_decode_cudagraph_query_lens

    def _get_decode_q_lens(self: Any, decode_query_len: int) -> dict[int, int]:
        res = dict(orig_get_q(self, decode_query_len))
        if not is_enabled_for_config(self, cfg):
            return res
        spec = self.speculative_config
        w = int(spec.num_speculative_tokens)
        bonus = decode_query_len - w
        if bonus <= 0:
            return res
        max_seqs = int(self.scheduler_config.max_num_seqs)
        for k in resolve_candidate_widths(spec, cfg):
            q = k + bonus
            res[q] = max(res.get(q, 0), max_seqs)
        return res

    VllmConfig.get_decode_cudagraph_query_lens = _get_decode_q_lens  # type: ignore[method-assign]

    # 2. For MTP / EAGLE fused multi-step draft decode graphs, expand
    #    SpeculatorCudaGraphManager._capture_descs across all candidate widths
    #    k > 1 so specialize_spec_tokens() never falls back to eager.
    orig_spec_capture = ar_cg_mod.SpeculatorCudaGraphManager.capture

    def _spec_cg_capture(
        self: Any,
        *args: Any,
        specialize_spec_tokens: bool = False,
        **kwargs: Any,
    ) -> None:
        vllm_cfg = getattr(self, "vllm_config", None)
        forward_fn = args[0] if args else kwargs.get("forward_fn")
        is_fused_decode = (
            getattr(forward_fn, "__name__", "") == "_fused_multi_step_decode"
        )
        if (
            vllm_cfg is not None
            and is_enabled_for_config(vllm_cfg, cfg)
            and getattr(self, "decode_query_len", 0) == 1
            and (specialize_spec_tokens or is_fused_decode)
        ):
            from vllm.config.compilation import CUDAGraphMode

            spec = vllm_cfg.speculative_config
            widths = sorted(
                (k for k in resolve_candidate_widths(spec, cfg) if k > 1),
                reverse=True,
            )
            if widths:
                batch_desc_cls = ar_cg_mod.SpeculatorBatchDescriptor
                new_descs: dict[Any, list[Any]] = {}
                for mode, descs in self._capture_descs.items():
                    if mode == CUDAGraphMode.FULL:
                        new_descs[mode] = [
                            batch_desc_cls(**vars(desc), num_speculative_tokens=k)
                            for desc in descs
                            for k in widths
                        ]
                    else:
                        new_descs[mode] = list(descs)
                self._capture_descs = new_descs
                specialize_spec_tokens = False
        return orig_spec_capture(
            self, *args, specialize_spec_tokens=specialize_spec_tokens, **kwargs
        )

    ar_cg_mod.SpeculatorCudaGraphManager.capture = _spec_cg_capture  # type: ignore[method-assign]

    # 3. Attach HybridAdaptiveController to Scheduler and observe exact
    #    per-request acceptance outcomes in update_from_output (zero GPU sync).
    orig_sched_init = Scheduler.__init__

    def _sched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_sched_init(self, *args, **kwargs)
        self._strix_hybrid_adaptive = None
        if not is_enabled_for_config(self.vllm_config, cfg):
            return
        spec = self.vllm_config.speculative_config
        widths = resolve_candidate_widths(spec, cfg)
        max_k = max(widths)
        bonus = max(1, int(getattr(self, "num_sampled_tokens_per_step", 1) or 1))
        comp_cfg = getattr(self.vllm_config, "compilation_config", None)
        cap_bs = (
            getattr(comp_cfg, "decode_cudagraph_capture_request_sizes", None) or ()
        )
        cost_model = UniformVerifyCostModel.from_config(
            cfg,
            max_k=max_k,
            bonus_tokens=bonus,
            is_parallel_drafter=is_parallel_speculator_config(spec),
            captured_batch_sizes=cap_bs,
        )
        controller = HybridAdaptiveController(
            candidate_widths=widths,
            cost_model=cost_model,
            cfg=cfg,
            bonus_tokens=bonus,
        )
        self._strix_hybrid_adaptive = controller
        _register_controller(controller)
        self.dynamic_sd_lookup = _HybridAdaptiveWidthLookup(
            controller=controller,
            scheduler=self,
            base_lookup=self.dynamic_sd_lookup,
        )
        logger.info(
            "libstrix: hybrid_adaptive on (widths=%s, parallel_drafter=%s, "
            "margin=%.2f, hysteresis=%d, probe=%d, profile=%s)",
            widths,
            cost_model.is_parallel_drafter,
            cfg.switch_margin,
            cfg.hysteresis_steps,
            cfg.probe_interval,
            cfg.profile_costs,
        )

    Scheduler.__init__ = _sched_init  # type: ignore[method-assign]

    orig_update = Scheduler.update_from_output

    def _sched_update_from_output(
        self: Any, scheduler_output: Any, model_runner_output: Any
    ) -> Any:
        result = orig_update(self, scheduler_output, model_runner_output)
        ctrl: HybridAdaptiveController | None = getattr(
            self, "_strix_hybrid_adaptive", None
        )
        if ctrl is None:
            return result
        sched_spec = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
        sampled_ids = getattr(model_runner_output, "sampled_token_ids", None)
        req_ids = getattr(model_runner_output, "req_ids", None)
        verified_per_req = getattr(
            model_runner_output, "num_verified_tokens_per_req", None
        )
        bonus = max(1, int(getattr(self, "num_sampled_tokens_per_step", 1) or 1))
        if sched_spec and sampled_ids and req_ids:
            for idx, req_id in enumerate(req_ids):
                spec_tokens = sched_spec.get(req_id)
                if not spec_tokens or idx >= len(sampled_ids):
                    continue
                gen = sampled_ids[idx]
                if not gen:
                    continue
                num_verified = (
                    int(verified_per_req[idx])
                    if verified_per_req is not None and idx < len(verified_per_req)
                    else len(spec_tokens)
                )
                num_accepted = max(len(gen) - bonus, 0)
                ctrl.observe_verification(req_id, num_accepted, num_verified)
        finished = getattr(scheduler_output, "finished_req_ids", None)
        if finished:
            ctrl.on_requests_finished(finished)
        if ctrl.num_steps in (250, 750, 1200, 1600, 2000):
            logged = getattr(self, "_strix_ha_logged_steps", None)
            if logged is None:
                logged = set()
                self._strix_ha_logged_steps = logged
            if ctrl.num_steps not in logged:
                logged.add(ctrl.num_steps)
                diag = ctrl.diagnostics()
                logger.info(
                    "libstrix: hybrid_adaptive stats step=%d alpha=%.3f switches=%d "
                    "widths=%s obs_ms=%s",
                    diag["num_steps"],
                    diag["global_accept_rate"],
                    diag["num_switches"],
                    diag["width_counts"],
                    diag["obs_step_ms"],
                )
        return result

    Scheduler.update_from_output = _sched_update_from_output  # type: ignore[method-assign]

    # 4. Profile exact captured (B, q) FULL CUDA graph latencies after capture,
    #    and attach a zero-sync AsyncStepTimer to calibrate real MoE/dense
    #    served step timings online.
    if cfg.profile_costs and hasattr(mr_mod, "GPUModelRunner"):
        orig_capture_model = mr_mod.GPUModelRunner.capture_model

        def _capture_model(
            self: Any, *args: Any, profile_only: bool = False, **kwargs: Any
        ) -> int:
            mem = orig_capture_model(
                self, *args, profile_only=profile_only, **kwargs
            )
            if (
                not profile_only
                and getattr(self, "adaptive_verification", None) is None
                and getattr(self, "speculator", None) is not None
                and is_enabled_for_config(self.vllm_config, cfg)
            ):
                try:
                    cost_model = _profile_uniform_costs(self, cfg, logger)
                    if cost_model is not None:
                        _publish_cost_model(cost_model)
                        if cfg.online_timing and hasattr(self, "device"):
                            self._strix_hybrid_step_timer = AsyncStepTimer(
                                cost_model, self.device
                            )
                except Exception as exc:
                    logger.warning(
                        "libstrix: hybrid_adaptive startup cost profiling "
                        "failed (%s); keeping analytical roofline model",
                        exc,
                    )
            return mem

        mr_mod.GPUModelRunner.capture_model = _capture_model  # type: ignore[method-assign]

    if cfg.online_timing and hasattr(mr_mod, "GPUModelRunner"):
        orig_execute_model = getattr(mr_mod.GPUModelRunner, "execute_model", None)
        orig_sample_tokens = getattr(mr_mod.GPUModelRunner, "sample_tokens", None)
        if callable(orig_execute_model) and callable(orig_sample_tokens):
            def _timed_execute_model(
                self: Any,
                scheduler_output: Any,
                *args: Any,
                dummy_run: bool = False,
                is_profile: bool = False,
                **kwargs: Any,
            ) -> Any:
                timer: AsyncStepTimer | None = getattr(
                    self, "_strix_hybrid_step_timer", None
                )
                started = False
                if timer is not None and not dummy_run and not is_profile:
                    num_sched = getattr(
                        scheduler_output, "num_scheduled_tokens", None
                    )
                    new_reqs = getattr(
                        scheduler_output, "scheduled_new_reqs", None
                    )
                    if num_sched and not new_reqs:
                        vals = num_sched.values()
                        q = next(iter(vals))
                        if all(v == q for v in vals):
                            bonus = max(
                                1,
                                int(
                                    getattr(
                                        getattr(self, "model_state", None),
                                        "num_new_sampled_tokens_per_step",
                                        1,
                                    )
                                    or 1
                                ),
                            )
                            k_verify = q - bonus
                            k_draft = int(
                                getattr(
                                    scheduler_output,
                                    "num_spec_tokens_to_schedule",
                                    -1,
                                )
                            )
                            if k_verify >= 0 and k_verify == k_draft:
                                cached = getattr(
                                    scheduler_output, "scheduled_cached_reqs", None
                                )
                                comp = getattr(cached, "num_computed_tokens", None)
                                kv_toks = (
                                    int(sum(comp))
                                    if comp
                                    else 0
                                ) + int(len(num_sched) * q)
                                timer.begin_step(len(num_sched), k_verify, kv_toks)
                                started = True
                out = orig_execute_model(
                    self,
                    scheduler_output,
                    *args,
                    dummy_run=dummy_run,
                    is_profile=is_profile,
                    **kwargs,
                )
                if started and out is not None and timer is not None:
                    timer.cancel_step()
                return out

            def _timed_sample_tokens(self: Any, *args: Any, **kwargs: Any) -> Any:
                timer: AsyncStepTimer | None = getattr(
                    self, "_strix_hybrid_step_timer", None
                )
                try:
                    return orig_sample_tokens(self, *args, **kwargs)
                finally:
                    if timer is not None:
                        timer.end_step()

            mr_mod.GPUModelRunner.execute_model = _timed_execute_model  # type: ignore[method-assign]
            mr_mod.GPUModelRunner.sample_tokens = _timed_sample_tokens  # type: ignore[method-assign]

    # 5. Optional zero-sync confidence bridge for speculators with a native
    #    confidence head (e.g. DSpark). Never blocks or syncs inside graphs.
    if cfg.use_confidence_head:
        orig_init_spec = sd_mod.init_speculator

        def _wrapped_init_spec(
            vllm_config: Any, device: Any, req_states: Any
        ) -> Any:
            speculator = orig_init_spec(vllm_config, device, req_states)
            if not is_enabled_for_config(vllm_config, cfg):
                return speculator
            if not hasattr(speculator, "propose") or not hasattr(
                speculator, "draft_token_confidence_probs"
            ):
                return speculator

            max_reqs = int(
                getattr(
                    speculator,
                    "max_num_reqs",
                    vllm_config.scheduler_config.max_num_seqs,
                )
            )
            max_k = int(
                getattr(
                    speculator,
                    "num_speculative_steps",
                    vllm_config.speculative_config.num_speculative_tokens,
                )
            )
            bridge = AsyncConfidenceBridge(max_reqs, max_k, device)
            _publish_confidence_bridge(bridge)

            # Enable native DSpark confidence head when weights are present.
            orig_load_model = getattr(speculator, "load_model", None)
            if callable(orig_load_model):
                def _wrapped_load_model(target_model: Any) -> Any:
                    out = orig_load_model(target_model)
                    inner = getattr(getattr(speculator, "model", None), "model", None)
                    if (
                        getattr(inner, "confidence_head", None) is not None
                        and hasattr(speculator, "use_confidence_head")
                    ):
                        speculator.use_confidence_head = True
                    return out

                speculator.load_model = _wrapped_load_model

            orig_propose = speculator.propose

            def _wrapped_propose(*p_args: Any, **p_kwargs: Any) -> Any:
                out = orig_propose(*p_args, **p_kwargs)
                if p_kwargs.get("dummy_run") or p_kwargs.get("is_profile"):
                    return out
                if not getattr(speculator, "use_confidence_head", False):
                    return out
                input_batch = p_args[0] if p_args else p_kwargs.get("input_batch")
                num_reqs = getattr(input_batch, "num_reqs", 0)
                conf = getattr(speculator, "draft_token_confidence_probs", None)
                if conf is not None and num_reqs > 0:
                    bridge.publish(conf, num_reqs)
                return out

            speculator.propose = _wrapped_propose
            return speculator

        sd_mod.init_speculator = _wrapped_init_spec
        if hasattr(mr_mod, "init_speculator"):
            mr_mod.init_speculator = _wrapped_init_spec

    _installed = True
