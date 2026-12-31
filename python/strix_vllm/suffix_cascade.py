# SPDX-License-Identifier: GPL-3.0-only
"""Zero-host-sync GPU suffix -> neural draft cascade backed by libstrix HIP.

Opt-in via ``STRIX_SUFFIX_CASCADE`` (disabled by default; ``STRIX_DISABLE=suffix_cascade``
wins). Accepted values:

* ``1`` / ``on`` / ``true``: defaults (``min_match=4``, ``min_valid=2``, ``neural=None``).
* ``min_match[:min_valid[:neural]]`` (e.g. ``4``, ``4:2``, ``4:2:3``).
* ``key=value`` pairs separated by ``,`` or ``:`` (e.g. ``min_match=4,min_valid=2,neural=3``).

Optional companion env vars:
* ``STRIX_SUFFIX_CORPUS_TOKENS``: cross-request corpus ring size (default ``262144``; ``0`` = local history only).
* ``STRIX_SUFFIX_MAX_DEPTH``: max backward suffix match depth (default ``24``, clamped to ``1..32``).

Hooks vLLM MRV2 cleanly without modifying ``strix-vllm``:
1. Sets ``SpeculatorConfig.prefer_dense_token_history = True`` so
   ``GPUModelRunner`` allocates ``req_states.all_token_ids``.
2. Patches ``DFlashSpeculatorConfig`` so ``W > K_neural`` keeps DFlash's
   ``num_query_tokens = K_neural + 1`` while scheduling ``W`` verify slots.
3. Wraps ``init_speculator`` to return ``StrixSuffixCascadeSpeculator`` around
   any ``DraftModelSpeculator`` (MTP, DFlash, DFlash2, DSpark, EAGLE).
"""

from __future__ import annotations

import copy
import inspect
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch

from strix_vllm import disabled

_SCAN_BLOCK = 256
_BUCKET_SLOTS = 8
_PROMPT_CONTEXT = 3
_NUM_LEN_BUCKETS = 9
_STATS_HALF_LIFE = 1024

_installed = False


class _SuffixHotState:
    """Process-local, zero-sync bridge from StrixSuffixCascadeSpeculator to
    vLLM's Scheduler so uniform-batch models (GDN/GDP) can dynamically switch
    between captured ``q_len = K_neural + 1`` (narrow) and ``q_len = W + 1``
    (wide) FULL CUDA graphs with zero GPU synchronization.
    """

    def __init__(self) -> None:
        self.hot_host: torch.Tensor | None = None
        self.hot_event: Any = None
        self.pending: bool = False
        self.last_hot: bool = False
        self.cooldown: int = 0
        self.cooldown_steps: int = 3

    def attach(self, hot_host: torch.Tensor, hot_event: Any, cooldown_steps: int) -> None:
        self.hot_host = hot_host
        self.hot_event = hot_event
        self.pending = False
        self.last_hot = False
        self.cooldown = 0
        self.cooldown_steps = max(0, int(cooldown_steps))

    def poll(self) -> bool:
        """Non-blocking poll: consumes any completed D2H flag and returns
        whether the batch should schedule wide ``W`` drafts."""
        if self.pending and self.hot_event is not None and self.hot_event.query():
            self.pending = False
            assert self.hot_host is not None
            hit = bool(self.hot_host.item())
            self.last_hot = hit
            if hit:
                self.cooldown = self.cooldown_steps + 1
        if self.cooldown > 0:
            self.cooldown -= 1
            return True
        return False


_HOT_STATE = _SuffixHotState()


class _DynamicSuffixWidthLookup:
    """Drop-in replacement for ``Scheduler.dynamic_sd_lookup`` that picks
    ``wide_k`` while suffix matches are hot (with hysteresis cooldown) and
    ``narrow_k`` otherwise, intersecting with any existing dynamic schedule."""

    def __init__(
        self,
        narrow_k: int,
        wide_k: int,
        base_lookup: list[int] | None,
        state: _SuffixHotState,
    ) -> None:
        self.narrow_k = int(narrow_k)
        self.wide_k = int(wide_k)
        self.base_lookup = base_lookup
        self.state = state

    def __getitem__(self, batch_size: int) -> int:
        if batch_size <= 0:
            return 0
        base = (
            self.base_lookup[batch_size]
            if self.base_lookup is not None and batch_size < len(self.base_lookup)
            else self.wide_k
        )
        if base <= 0:
            return 0
        want = self.wide_k if self.state.poll() else self.narrow_k
        return min(base, want)


@dataclass(frozen=True)
class CascadeConfig:
    min_match: int
    min_valid: int = 2
    neural_tokens: int | None = None
    corpus_tokens: int = 262144
    max_depth: int = 24
    extend: bool = False
    dynamic_width: bool = True
    cooldown_steps: int = 3


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def parse_config(raw: str | None = None) -> CascadeConfig | None:
    """Parse ``STRIX_SUFFIX_CASCADE`` into a ``CascadeConfig``, or ``None`` if off."""
    val = (
        raw
        if raw is not None
        else os.environ.get("STRIX_SUFFIX_CASCADE", "")
    ).strip()
    if not val or val.lower() in ("0", "off", "false", "no", "none"):
        return None

    min_match = 4
    min_valid = 2
    neural_tokens: int | None = None
    extend = False
    dynamic_width = True
    cooldown_steps = 3

    low = val.lower()
    if low in ("1", "on", "true", "yes"):
        pass
    elif low == "extend":
        extend = True
        min_valid = 1
    elif "=" in val:
        parts = [
            p.strip()
            for p in val.replace(":", ",").replace("/", ",").split(",")
            if p.strip()
        ]
        for p in parts:
            if "=" not in p:
                raise ValueError(f"STRIX_SUFFIX_CASCADE: expected key=val, got {p!r}")
            k, v = (s.strip().lower() for s in p.split("=", 1))
            if k in ("min_match", "match", "m"):
                min_match = int(v)
            elif k in ("min_valid", "valid", "v"):
                min_valid = int(v)
            elif k in ("neural", "neural_tokens", "k_neural", "k"):
                neural_tokens = int(v) if v not in ("", "none", "auto") else None
            elif k in ("mode", "extend"):
                extend = v in ("1", "true", "yes", "extend", "tail")
            elif k in ("dynamic", "dynamic_width", "hysteresis"):
                dynamic_width = v not in ("0", "false", "no", "off", "fixed")
            elif k in ("fixed",):
                dynamic_width = v in ("0", "false", "no", "off")
            elif k in ("cooldown", "cool"):
                cooldown_steps = int(v)
            else:
                raise ValueError(f"STRIX_SUFFIX_CASCADE: unknown key {k!r}")
    else:
        raw_nums = val
        if raw_nums[:1].lower() == "f" and len(raw_nums) > 1:
            dynamic_width = False
            raw_nums = raw_nums[1:]
        if raw_nums[:1].lower() == "e" and len(raw_nums) > 1 and raw_nums[1].isdigit():
            extend = True
            min_valid = 1
            raw_nums = raw_nums[1:]
        nums = [
            s.strip()
            for s in raw_nums.replace(",", ":").replace("/", ":").split(":")
            if s.strip()
        ]
        if len(nums) >= 1:
            min_match = int(nums[0])
        if len(nums) >= 2:
            min_valid = int(nums[1])
        if len(nums) >= 3:
            neural_tokens = int(nums[2])
        if len(nums) > 3:
            raise ValueError(
                f"STRIX_SUFFIX_CASCADE: too many fields in {val!r} "
                "(expected [f][e]min_match[:min_valid[:neural]])"
            )

    if min_match < 1:
        raise ValueError(f"STRIX_SUFFIX_CASCADE: min_match={min_match} must be >= 1")
    if min_valid < 1:
        raise ValueError(f"STRIX_SUFFIX_CASCADE: min_valid={min_valid} must be >= 1")
    if neural_tokens is not None and neural_tokens < 1:
        raise ValueError(
            f"STRIX_SUFFIX_CASCADE: neural_tokens={neural_tokens} must be >= 1"
        )

    corpus_raw = os.environ.get("STRIX_SUFFIX_CORPUS_TOKENS", "").strip()
    corpus_tokens = int(corpus_raw) if corpus_raw else 262144
    if corpus_tokens < 0:
        raise ValueError(
            f"STRIX_SUFFIX_CORPUS_TOKENS={corpus_tokens} must be >= 0"
        )

    depth_raw = os.environ.get("STRIX_SUFFIX_MAX_DEPTH", "").strip()
    max_depth = int(depth_raw) if depth_raw else 24
    max_depth = max(1, min(32, max_depth))

    return CascadeConfig(
        min_match=min_match,
        min_valid=min_valid,
        neural_tokens=neural_tokens,
        corpus_tokens=corpus_tokens,
        max_depth=max_depth,
        extend=extend,
        dynamic_width=dynamic_width,
        cooldown_steps=cooldown_steps,
    )


def _resolve_neural_tokens(speculative_config: Any, cfg: CascadeConfig) -> int:
    w = int(speculative_config.num_speculative_tokens)
    if cfg.neural_tokens is not None:
        return min(cfg.neural_tokens, w)
    draft_cfg = getattr(speculative_config, "draft_model_config", None)
    hf_cfg = getattr(draft_cfg, "hf_config", None)
    dflash_cfg = getattr(hf_cfg, "dflash_config", None)
    if isinstance(dflash_cfg, dict) and "block_size" in dflash_cfg:
        bs = int(dflash_cfg["block_size"])
        if bs > 1 and w > bs - 1:
            return bs - 1
    return w


def _build_cascade_class():
    """Define ``StrixSuffixCascadeSpeculator`` subclassing vLLM's
    ``DraftModelSpeculator`` lazily so unit tests without vLLM still import
    ``parse_config`` cleanly.
    """
    from vllm.utils.torch_utils import async_tensor_h2d
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    class StrixSuffixCascadeSpeculator(DraftModelSpeculator):
        """HIP-accelerated zero-host-sync GPU suffix -> neural draft cascade."""

        def __init__(
            self,
            vllm_config: Any,
            device: torch.device,
            req_states: Any,
            neural: DraftModelSpeculator,
            cfg: CascadeConfig,
        ):
            spec = vllm_config.speculative_config
            assert spec is not None
            self.vllm_config = vllm_config
            self.speculative_config = spec
            self.device = device
            self.req_states = req_states
            self.neural = neural
            self.cfg = cfg

            self.num_speculative_steps: int = int(spec.num_speculative_tokens)
            self.neural_steps: int = int(neural.num_speculative_steps)
            assert 1 <= self.neural_steps <= self.num_speculative_steps
            self.max_num_reqs: int = int(vllm_config.scheduler_config.max_num_seqs)
            self._max_model_len: int = int(vllm_config.model_config.max_model_len)
            self.min_match: int = cfg.min_match
            self.min_valid: int = min(cfg.min_valid, self.num_speculative_steps)
            self.max_depth: int = cfg.max_depth
            self.extend: bool = cfg.extend
            self._zeros_used = torch.zeros(
                self.max_num_reqs, dtype=torch.int8, device=device
            )
            self._dynamic_width: bool = bool(
                cfg.dynamic_width
                and self.neural_steps < self.num_speculative_steps
                and not self.enable_adaptive_verification
            )
            self._hot_dev: torch.Tensor | None = None
            self._hot_host: torch.Tensor | None = None
            self._hot_stream: Any = None
            self._hot_event: Any = None
            if self._dynamic_width:
                self._hot_dev = torch.zeros((), dtype=torch.bool, device=device)
                self._hot_host = torch.zeros((), dtype=torch.bool, pin_memory=True)
                self._hot_stream = torch.cuda.Stream(device=device)
                self._hot_event = torch.cuda.Event()
                _HOT_STATE.attach(self._hot_host, self._hot_event, cfg.cooldown_steps)

            self.supports_mm_inputs = neural.supports_mm_inputs
            self.num_query_per_req = neural.num_query_per_req
            self.enable_adaptive_verification = bool(
                getattr(neural, "enable_adaptive_verification", False)
            )

            # Local scan scratch buffer.
            n_blocks = max(1, (self._max_model_len + _SCAN_BLOCK - 1) // _SCAN_BLOCK)
            self.scratch = torch.zeros(
                (self.max_num_reqs, n_blocks), dtype=torch.int64, device=device
            )

            # Optional cross-request corpus ring + 2/4-token hash index.
            corpus_len = cfg.corpus_tokens if self.max_depth >= 2 else 0
            self.corpus_len = corpus_len
            self.has_corpus = corpus_len > 0
            self.num_buckets = (
                _next_pow2(max(16, corpus_len // 4)) if self.has_corpus else 1
            )
            self.corpus = torch.full(
                (max(corpus_len, 1),), -1, dtype=torch.int32, device=device
            )
            self.table = torch.full(
                (2, self.num_buckets, _BUCKET_SLOTS),
                -1,
                dtype=torch.int64,
                device=device,
            )
            self.corpus_head = torch.zeros(1, dtype=torch.int64, device=device)
            self.doc_seq = torch.zeros(1, dtype=torch.int64, device=device)
            self.ingest_out = torch.zeros(2, dtype=torch.int64, device=device)
            self.num_docs = 0

            # Output buffers at full target verification width W.
            self.draft_tokens = torch.zeros(
                (self.max_num_reqs, self.num_speculative_steps),
                dtype=torch.int64,
                device=device,
            )
            self.used_suffix = torch.zeros(
                self.max_num_reqs, dtype=torch.int8, device=device
            )
            self.match_len = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=device
            )
            self.num_valid = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=device
            )

            # Adaptive verification stats & confidences.
            self.draft_token_confidence_probs = torch.zeros(
                (self.max_num_reqs, self.num_speculative_steps),
                dtype=torch.float32,
                device=device,
            )
            self.accept_stats = torch.zeros(
                (2 * _NUM_LEN_BUCKETS, self.num_speculative_steps, 2),
                dtype=torch.int64,
                device=device,
            )
            self.last_bucket = torch.full(
                (self.max_num_reqs,), -1, dtype=torch.int32, device=device
            )
            self.last_valid = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=device
            )
            self.num_steps = 0
            self.new_slots: list[int] = []

            self.draft_logits: DraftLogitsCache | None = None
            self._prev_suffix_tok: torch.Tensor | None = None
            self._attach_draft_logits()

        def _attach_draft_logits(self) -> None:
            self.draft_logits = self.neural.draft_logits
            if self.draft_logits is None:
                self._prev_suffix_tok = None
                return
            dtype, fill = self.neural.draft_logits_spec(self.neural.vllm_config)
            if self.draft_logits.values.shape[1] < self.num_speculative_steps:
                sharded = self.draft_logits.row_mapping is not None
                wide_cache = DraftLogitsCache(
                    self.max_num_reqs,
                    self.num_speculative_steps,
                    self.neural.vocab_size,
                    dtype=dtype,
                    fill=fill,
                    device=self.device,
                    sharded=sharded,
                )
                self.neural.draft_logits = wide_cache
                self.draft_logits = wide_cache
            num_rows = self.draft_logits.values.shape[0]
            init_state = -1 if fill == -math.inf else -2
            self._prev_suffix_tok = torch.full(
                (num_rows, self.num_speculative_steps),
                init_state,
                dtype=torch.int64,
                device=self.device,
            )

        def __getattr__(self, name: str) -> Any:
            return getattr(self.neural, name)

        @property
        def attn_vllm_config(self) -> Any:
            return self.neural.attn_vllm_config

        @property
        def pcp_manager(self) -> Any:
            return self.neural.pcp_manager

        @pcp_manager.setter
        def pcp_manager(self, value: Any) -> None:
            self.neural.pcp_manager = value

        def add_request(self, req_index: int, new_req_data: Any) -> None:
            if self.enable_adaptive_verification:
                self.new_slots.append(req_index)
            self.neural.add_request(req_index, new_req_data)

        def on_requests_finished(self, finished_req_ids: Iterable[str]) -> None:
            finished = list(finished_req_ids)
            if self.has_corpus and finished:
                req_states = self.req_states
                docs: list[int] = []
                for req_id in sorted(finished):
                    slot = req_states.req_id_to_index.get(req_id)
                    if slot is None:
                        continue
                    start = max(int(req_states.prompt_len.np[slot]) - _PROMPT_CONTEXT, 0)
                    docs.extend((slot, start))
                if docs:
                    num_docs = len(docs) // 2
                    if self.num_docs + num_docs >= (1 << 31):
                        self.table.fill_(-1)
                        self.doc_seq.zero_()
                        self.num_docs = 0
                    self.num_docs += num_docs
                    docs_gpu = async_tensor_h2d(docs, self.device, torch.int32)
                    torch.ops.strix.suffix_corpus_ingest(
                        req_states.all_token_ids.gpu,
                        docs_gpu,
                        req_states.total_len.gpu,
                        self.corpus,
                        self.corpus_head,
                        self.doc_seq,
                        self.ingest_out,
                        self.table,
                        self._max_model_len,
                    )
            self.neural.on_requests_finished(finished)

        def reset_state(self) -> None:
            self.corpus.fill_(-1)
            self.table.fill_(-1)
            self.corpus_head.zero_()
            self.doc_seq.zero_()
            self.num_docs = 0
            self.accept_stats.zero_()
            self.last_bucket.fill_(-1)
            self.last_valid.zero_()
            self.num_steps = 0
            self.new_slots.clear()
            self.neural.reset_state()

        def init_cudagraph_manager(self, cudagraph_mode: Any) -> None:
            self.neural.init_cudagraph_manager(cudagraph_mode)

        def capture(self) -> None:
            self.neural.capture()

        def load_model(self, target_model: torch.nn.Module) -> None:
            want_wide_logits = (
                getattr(self.neural, "use_draft_logits", False)
                and self.num_speculative_steps > self.neural_steps
                and hasattr(self.neural, "_init_draft_logits")
            )
            if want_wide_logits:
                orig_init = self.neural._init_draft_logits

                def _init_wide_draft_logits(tm: torch.nn.Module) -> None:
                    self.neural.num_speculative_steps = self.num_speculative_steps
                    try:
                        orig_init(tm)
                    finally:
                        self.neural.num_speculative_steps = self.neural_steps

                self.neural._init_draft_logits = _init_wide_draft_logits  # type: ignore[method-assign]
            try:
                self.neural.load_model(target_model)
            finally:
                if want_wide_logits:
                    self.neural.__dict__.pop("_init_draft_logits", None)
            self.supports_mm_inputs = self.neural.supports_mm_inputs
            self._attach_draft_logits()

        def load_draft_model(
            self, target_model: torch.nn.Module, target_attn_layer_names: set[str]
        ) -> torch.nn.Module:
            return self.neural.load_draft_model(target_model, target_attn_layer_names)

        def free_unused_weights(self, target_model: torch.nn.Module) -> None:
            self.neural.free_unused_weights(target_model)

        def set_eplb_state(self, eplb_state: Any) -> None:
            self.neural.set_eplb_state(eplb_state)

        def supports_batch_sharded_draft_logits(self) -> bool:
            return self.neural.supports_batch_sharded_draft_logits()

        def set_attn(
            self,
            model_state: Any,
            kv_cache_config: Any,
            block_tables: Any,
            target_input_buffers: Any,
            target_attn_groups: list[list[Any]],
            kernel_block_sizes: list[int],
        ) -> None:
            self.neural.set_attn(
                model_state,
                kv_cache_config,
                block_tables,
                target_input_buffers,
                target_attn_groups,
                kernel_block_sizes,
            )

        def update_max_model_len(self, max_model_len: int) -> None:
            self.neural.update_max_model_len(max_model_len)
            self._max_model_len = int(max_model_len)

        def prepare_propose(
            self,
            input_batch: Any,
            num_sampled: torch.Tensor,
            num_rejected: torch.Tensor,
            sampler: Any,
        ) -> None:
            self.neural.prepare_propose(input_batch, num_sampled, num_rejected, sampler)

        def prepare_watermarking(
            self, watermarker: Any, idx_mapping: torch.Tensor
        ) -> None:
            self.neural.prepare_watermarking(watermarker, idx_mapping)

        def shutdown(self) -> None:
            self.neural.shutdown()

        def _sync_draft_logits(
            self,
            num_reqs: int,
            idx_mapping: torch.Tensor,
            drafts: torch.Tensor,
            eff_k_neural: int,
        ) -> None:
            assert self.draft_logits is not None
            assert self._prev_suffix_tok is not None
            cand_sampler = getattr(self.neural, "candidate_sampler", None)
            cached_cand = (
                cand_sampler.cached_candidate_ids
                if (
                    cand_sampler is not None
                    and hasattr(cand_sampler, "cached_candidate_ids")
                )
                else None
            )
            torch.ops.strix.suffix_cascade_sync_logits(
                self.draft_logits.values,
                self.draft_logits.row_mapping,
                idx_mapping,
                self._zeros_used[:num_reqs] if self.extend else self.used_suffix[:num_reqs],
                drafts,
                self._prev_suffix_tok,
                cached_cand,
                eff_k_neural,
                self.neural_steps,
            )

        @torch.inference_mode()
        def propose(
            self,
            input_batch: Any,
            attn_metadata: dict[str, Any],
            slot_mappings: dict[str, torch.Tensor],
            last_hidden_states: torch.Tensor,
            aux_hidden_states: list[torch.Tensor] | None,
            num_sampled: torch.Tensor,
            num_rejected: torch.Tensor,
            last_sampled: torch.Tensor,
            next_prefill_tokens: torch.Tensor,
            temperature: torch.Tensor,
            seeds: torch.Tensor,
            dp_sync_state: Any = None,
            dummy_run: bool = False,
            skip_attn_for_dummy_run: bool = False,
            mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
            is_profile: bool = False,
            num_speculative_tokens: int | None = None,
        ) -> torch.Tensor:
            num_reqs = input_batch.num_reqs
            if dummy_run:
                self.neural.propose(
                    input_batch=input_batch,
                    attn_metadata=attn_metadata,
                    slot_mappings=slot_mappings,
                    last_hidden_states=last_hidden_states,
                    aux_hidden_states=aux_hidden_states,
                    num_sampled=num_sampled,
                    num_rejected=num_rejected,
                    last_sampled=last_sampled,
                    next_prefill_tokens=next_prefill_tokens,
                    temperature=temperature,
                    seeds=seeds,
                    dp_sync_state=dp_sync_state,
                    dummy_run=True,
                    skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                    mm_inputs=mm_inputs,
                    is_profile=is_profile,
                    num_speculative_tokens=num_speculative_tokens,
                )
                return self.draft_tokens[:num_reqs]

            if num_speculative_tokens == 0:
                self.neural.propose(
                    input_batch=input_batch,
                    attn_metadata=attn_metadata,
                    slot_mappings=slot_mappings,
                    last_hidden_states=last_hidden_states,
                    aux_hidden_states=aux_hidden_states,
                    num_sampled=num_sampled,
                    num_rejected=num_rejected,
                    last_sampled=last_sampled,
                    next_prefill_tokens=next_prefill_tokens,
                    temperature=temperature,
                    seeds=seeds,
                    dp_sync_state=dp_sync_state,
                    dummy_run=False,
                    skip_attn_for_dummy_run=False,
                    mm_inputs=mm_inputs,
                    is_profile=is_profile,
                    num_speculative_tokens=0,
                )
                return self.draft_tokens[:num_reqs]

            neural_tokens = (
                min(num_speculative_tokens, self.neural_steps)
                if num_speculative_tokens is not None
                else self.neural_steps
            )
            neural_drafts = self.neural.propose(
                input_batch=input_batch,
                attn_metadata=attn_metadata,
                slot_mappings=slot_mappings,
                last_hidden_states=last_hidden_states,
                aux_hidden_states=aux_hidden_states,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                next_prefill_tokens=next_prefill_tokens,
                temperature=temperature,
                seeds=seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=False,
                skip_attn_for_dummy_run=False,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=neural_tokens,
            )

            idx_mapping = input_batch.idx_mapping
            neural_conf = getattr(self.neural, "draft_token_confidence_probs", None)
            adaptive = self.enable_adaptive_verification and neural_conf is not None
            if adaptive:
                if self.new_slots:
                    slots = async_tensor_h2d(self.new_slots, self.device, torch.int64)
                    self.last_bucket.index_fill_(0, slots, -1)
                    self.new_slots.clear()
                torch.ops.strix.suffix_observe(
                    idx_mapping,
                    num_sampled,
                    num_rejected,
                    self.accept_stats,
                    self.last_bucket,
                    self.last_valid,
                )
                self.num_steps += 1
                if self.num_steps % _STATS_HALF_LIFE == 0:
                    self.accept_stats.bitwise_right_shift_(1)

            est = getattr(self.neural, "acceptance_estimator", None)
            neural_valid = (
                getattr(est, "valid", None) if (adaptive and est is not None) else None
            )
            eff_k_neural = min(neural_tokens, int(neural_drafts.shape[1]))
            out = self.draft_tokens[:num_reqs]

            torch.ops.strix.suffix_cascade_propose(
                self.req_states.all_token_ids.gpu,
                idx_mapping,
                self.req_states.total_len.gpu,
                num_sampled,
                last_sampled.view(-1),
                neural_drafts,
                self.scratch,
                self.corpus,
                self.table,
                out,
                self.used_suffix[:num_reqs],
                self.match_len[:num_reqs],
                self.num_valid[:num_reqs],
                self.accept_stats if adaptive else None,
                self.last_bucket if adaptive else None,
                self.last_valid if adaptive else None,
                neural_conf if adaptive else None,
                self.draft_token_confidence_probs[:num_reqs] if adaptive else None,
                neural_valid,
                eff_k_neural,
                self.max_depth,
                self.min_match,
                self.min_valid,
                self._max_model_len,
                self.has_corpus,
                adaptive,
                self.extend,
            )

            if self._dynamic_width and not is_profile:
                assert (
                    self._hot_dev is not None
                    and self._hot_host is not None
                    and self._hot_stream is not None
                    and self._hot_event is not None
                )
                # Poll any completed async copy first so _hot_host isn't overwritten
                # while the previous D2H is still in flight.
                if not _HOT_STATE.pending or self._hot_event.query():
                    if _HOT_STATE.pending:
                        _HOT_STATE.pending = False
                        hit = bool(self._hot_host.item())
                        _HOT_STATE.last_hot = hit
                        if hit:
                            _HOT_STATE.cooldown = _HOT_STATE.cooldown_steps + 1
                    torch.any(self.used_suffix[:num_reqs] != 0, out=self._hot_dev)
                    cur_stream = torch.cuda.current_stream(self.device)
                    self._hot_stream.wait_stream(cur_stream)
                    with torch.cuda.stream(self._hot_stream):
                        self._hot_host.copy_(self._hot_dev, non_blocking=True)
                        self._hot_event.record(self._hot_stream)
                    _HOT_STATE.pending = True

            if self.draft_logits is not None:
                self._sync_draft_logits(num_reqs, idx_mapping, out, eff_k_neural)

            return out

    return StrixSuffixCascadeSpeculator


def register() -> None:
    """Install the HIP suffix -> neural draft cascade hooks when enabled."""
    global _installed
    if _installed or disabled("suffix_cascade"):
        return
    cfg = parse_config()
    if cfg is None:
        return

    from vllm.config.vllm import VllmConfig
    from vllm.logger import init_logger
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu import model_runner as mr_mod
    from vllm.v1.worker.gpu import spec_decode as sd_mod
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
    from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

    logger = init_logger(f"vllm.{__name__}")
    cascade_cls = _build_cascade_class()

    # 1. Ensure GPUModelRunner allocates req_states.all_token_ids for any
    #    DraftModelSpeculator (MTP, DFlash, DFlash2, DSpark, EAGLE).
    SpeculatorConfig.prefer_dense_token_history = True

    # 1b. When dynamic_width is active with K_neural < W (and adaptive
    #     verification is off), capture FULL CUDA graphs for BOTH q_len =
    #     K_neural + bonus AND q_len = W + bonus, and attach the zero-sync
    #     hysteresis lookup to Scheduler.dynamic_sd_lookup.
    if cfg.dynamic_width:
        orig_get_q = VllmConfig.get_decode_cudagraph_query_lens

        def _get_decode_q_lens(self: Any, decode_query_len: int) -> dict[int, int]:
            res = dict(orig_get_q(self, decode_query_len))
            spec = getattr(self, "speculative_config", None)
            if (
                spec is not None
                and getattr(spec, "method", None) != "suffix"
                and not getattr(spec, "enable_adaptive_verification", False)
            ):
                w = int(spec.num_speculative_tokens)
                k_neural = _resolve_neural_tokens(spec, cfg)
                bonus = decode_query_len - w
                if 0 < k_neural < w and bonus > 0:
                    max_seqs = int(self.scheduler_config.max_num_seqs)
                    res.setdefault(k_neural + bonus, max_seqs)
                    res.setdefault(w + bonus, max_seqs)
            return res

        VllmConfig.get_decode_cudagraph_query_lens = _get_decode_q_lens  # type: ignore[method-assign]

        orig_sched_init = Scheduler.__init__

        def _sched_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_sched_init(self, *args, **kwargs)
            spec = getattr(self.vllm_config, "speculative_config", None)
            if (
                spec is not None
                and getattr(spec, "method", None) != "suffix"
                and not getattr(spec, "enable_adaptive_verification", False)
            ):
                w = int(spec.num_speculative_tokens)
                k_neural = _resolve_neural_tokens(spec, cfg)
                if 0 < k_neural < w:
                    self.dynamic_sd_lookup = _DynamicSuffixWidthLookup(
                        narrow_k=k_neural,
                        wide_k=w,
                        base_lookup=self.dynamic_sd_lookup,
                        state=_HOT_STATE,
                    )

        Scheduler.__init__ = _sched_init  # type: ignore[method-assign]

    # 2. Allow DFlash / DFlash2 to schedule wide target verify W > K_neural
    #    while keeping the draft forward at K_neural + 1 query tokens.
    @property  # type: ignore[misc]
    def _dflash_num_query_tokens(self) -> int:
        k = _resolve_neural_tokens(self.spec_config, cfg)
        return k + (0 if self.sample_from_anchor else 1)

    @property  # type: ignore[misc]
    def _dflash_num_lookahead_tokens(self) -> int:
        if not self.num_scheduled_spec_tokens:
            return 0
        return max(self.num_speculative_tokens, self.num_query_tokens)

    def _dflash_max_num_draft_seqs(self, max_num_batched_tokens: int) -> int | None:
        num_queries = self.num_query_tokens if self.num_scheduled_spec_tokens else 0
        return max_num_batched_tokens // num_queries if num_queries else None

    DFlashSpeculatorConfig.num_query_tokens = _dflash_num_query_tokens
    DFlashSpeculatorConfig.num_lookahead_tokens = _dflash_num_lookahead_tokens
    DFlashSpeculatorConfig.max_num_draft_seqs = _dflash_max_num_draft_seqs

    # 3. Wrap init_speculator to cascade HIP suffix lookup ahead of any
    #    DraftModelSpeculator.
    orig_init = sd_mod.init_speculator

    def _wrapped_init_speculator(vllm_config: Any, device: torch.device, req_states: Any):
        spec = vllm_config.speculative_config
        if spec is None or getattr(spec, "method", None) == "suffix":
            return orig_init(vllm_config, device, req_states)

        k_neural = _resolve_neural_tokens(spec, cfg)
        w = int(spec.num_speculative_tokens)
        if k_neural < w:
            inner_vllm_config = copy.copy(vllm_config)
            inner_spec = copy.copy(spec)
            inner_spec.num_speculative_tokens = k_neural
            schedule = getattr(inner_spec, "num_speculative_tokens_per_batch_size", None)
            if schedule is not None:
                inner_spec.num_speculative_tokens_per_batch_size = [
                    (lo, hi, min(k, k_neural)) for lo, hi, k in schedule
                ]
            inner_vllm_config.speculative_config = inner_spec
            comp_cfg = getattr(vllm_config, "compilation_config", None)
            if comp_cfg is not None:
                inner_comp = copy.copy(comp_cfg)
                inner_comp.cudagraph_capture_sizes = None
                inner_comp.max_cudagraph_capture_size = None
                inner_vllm_config.compilation_config = inner_comp
                if hasattr(inner_vllm_config, "_set_cudagraph_sizes"):
                    inner_vllm_config._set_cudagraph_sizes()
            neural = orig_init(inner_vllm_config, device, req_states)
        else:
            neural = orig_init(vllm_config, device, req_states)

        if not isinstance(neural, DraftModelSpeculator):
            return neural

        logger.info(
            "libstrix: suffix_cascade on (%s: mode=%s, W=%d, K_neural=%d, "
            "dynamic_width=%s, cooldown=%d, min_match=%d, min_valid=%d, "
            "depth=%d, corpus=%d)",
            type(neural).__name__,
            "extend" if cfg.extend else "override",
            w,
            k_neural,
            cfg.dynamic_width and k_neural < w,
            cfg.cooldown_steps,
            cfg.min_match,
            min(cfg.min_valid, w),
            cfg.max_depth,
            cfg.corpus_tokens,
        )
        return cascade_cls(vllm_config, device, req_states, neural, cfg)

    sd_mod.init_speculator = _wrapped_init_speculator
    if hasattr(mr_mod, "init_speculator"):
        mr_mod.init_speculator = _wrapped_init_speculator
    _installed = True
