"""High-concurrency A/B: baseline vs adaptive verification."""

import argparse
import json
import os
import time
from contextlib import nullcontext
from dataclasses import asdict

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np

from vllm import LLM, SamplingParams

TARGET = "/data/hf_models/Qwen3-8B"
DRAFT = "/data/hf_models/dspark_qwen3_8b_block7"
PROMPTS = "/data/workspace/chenpengfei/dspark_longbench/data/short_prompts.jsonl"

BUDGETS: list[dict] = []
COST_DIAGNOSTICS = False
DECODE_TIMING = False
DECODE_ROWS: list[dict] = []
FORWARD_ONLY_TIMINGS: list[tuple] = []
COST_FIT = None
COST_CAPTURE_SIZES: list[int] = []
TIMING_RUNNER = None
TIMING_BUDGETS: list[dict | None] = []
TIMING_CURRENT_BUDGET = None
COST_GRID_SHAPE = None
CALIBRATOR = None
FUSED_CALIBRATION = False
CALIBRATION_ENABLED = True
FIT_CALIBRATION_MS = 0.0
YIELD_SLACK = 0.0
BUDGET_DIAGNOSTICS = False
TAIL_FULL_REQUESTS = 0
MIN_DRAFTS = 0
RAW_DIAGNOSTIC_SLOTS = None
CALIBRATION_EVENTS: list[tuple] = []
CALIBRATION_LABELS: list[tuple] = []
SURVIVAL_DIAGNOSTICS = False
SURVIVAL_PROFILE = None
SURVIVAL_OBSERVATIONS: list[tuple] = []
DECODE_TARGET_TOKEN_CAP = None
RECORD_GRAPH_PLAN = False
GRAPH_PLAN: dict = {}


def _install_graph_experiment(extra_full_token):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.config.vllm import VllmConfig
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if extra_full_token is not None:
        sizes_orig = VllmConfig.get_varlen_decode_cudagraph_token_sizes

        def token_sizes(self, decode_query_len):
            sizes = sizes_orig(self, decode_query_len)
            assert sizes and extra_full_token > sizes[-1]
            assert extra_full_token <= min(
                self.scheduler_config.max_num_batched_tokens,
                self.scheduler_config.max_num_seqs * decode_query_len,
            )
            return [*sizes, extra_full_token]

        VllmConfig.get_varlen_decode_cudagraph_token_sizes = token_sizes

    dispatch_orig = CudaGraphManager.dispatch

    def dispatch(self, *args, **kwargs):
        desc = dispatch_orig(self, *args, **kwargs)
        if self.varlen_decode:
            self._experiment_desc = desc
        return desc

    CudaGraphManager.dispatch = dispatch
    profile_orig = GPUModelRunner.profile_adaptive_verification

    def snapshot(manager):
        return {
            "planned": {
                mode.name: [
                    dict(asdict(desc), cg_mode=desc.cg_mode.name) for desc in descs
                ]
                for mode, descs in manager._capture_descs.items()
            },
            "captured_full": [
                dict(asdict(desc), cg_mode=desc.cg_mode.name)
                for desc in manager.graphs
                if desc.cg_mode == CUDAGraphMode.FULL
            ],
        }

    def profile(self):
        manager = self.cudagraph_manager
        target = snapshot(manager)
        full_sizes = sorted({desc["num_tokens"] for desc in target["captured_full"]})
        assert full_sizes == manager.captured_token_counts()
        if extra_full_token is not None:
            original = sizes_orig(self.vllm_config, manager.decode_query_len)
            assert full_sizes == [*original, extra_full_token]
        GRAPH_PLAN.update(
            target=target,
            draft=snapshot(self.speculator.query_cudagraph_manager),
            full_token_sizes=full_sizes,
        )
        profile_orig(self)
        assert full_sizes == COST_CAPTURE_SIZES
        GRAPH_PLAN["startup_cost_tables"] = {
            "draft_ms": self.adaptive_verification.cost_tables[0].tolist(),
            "verify_ms": self.adaptive_verification.cost_tables[1].tolist(),
        }

    GPUModelRunner.profile_adaptive_verification = profile


def _install_cost_hooks(overhead_ms: float) -> None:
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
    )

    profile_orig = AdaptiveVerificationManager.batches_to_profile

    def batches_to_profile(self, capture_sizes):
        COST_CAPTURE_SIZES[:] = capture_sizes
        yield from profile_orig(self, capture_sizes)

    AdaptiveVerificationManager.batches_to_profile = batches_to_profile
    orig = AdaptiveVerificationManager.set_cost_curves

    def set_cost_curves(self, draft_curve, verify_curve):
        orig(self, draft_curve, verify_curve)
        draft, verify = self.cost_tables
        self.cost_tables = (draft + overhead_ms, verify)

    AdaptiveVerificationManager.set_cost_curves = set_cost_curves

    if COST_DIAGNOSTICS:
        _install_timing_hooks()


def _calibration_start(phase):
    if not DECODE_TIMING or not TIMING_RUNNER.step_timing._collecting:
        return None
    import torch

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    return start, end, STEP_COUNT["total"], phase


def _calibration_end(events):
    if events is not None:
        events[1].record()
        CALIBRATION_EVENTS.append(events)


def _install_calibration_hooks(lr):
    global CALIBRATOR, RAW_DIAGNOSTIC_SLOTS
    import run_gpu_calib as calibration
    import torch

    import vllm.v1.worker.gpu.spec_decode.adaptive_verification as adaptive
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
    )

    assign_orig = adaptive.assign_draft_token_budget

    def assign_budget(probs, mapping, caps, budget, survival):
        if MIN_DRAFTS:
            events = _calibration_start("admission")
            result = calibration.assign_with_floor(
                probs, mapping, caps, budget, survival, MIN_DRAFTS
            )
            _calibration_end(events)
            return result
        return assign_orig(probs, mapping, caps, budget, survival)

    adaptive.assign_draft_token_budget = assign_budget
    CALIBRATOR = calibration
    calibration.LR = lr
    calibration.SURVIVAL_CONFIG = SURVIVAL_PROFILE
    calibration.SURVIVAL_ENABLED = SURVIVAL_PROFILE is not None
    if BUDGET_DIAGNOSTICS:
        add_orig = AdaptiveVerificationManager.add_request

        def add_request(self, req_idx):
            global RAW_DIAGNOSTIC_SLOTS
            if RAW_DIAGNOSTIC_SLOTS is None:
                RAW_DIAGNOSTIC_SLOTS = [
                    np.ones(
                        (self.req_states.max_num_reqs, self.num_speculative_steps),
                        dtype=np.float32,
                    )
                    for _ in range(2)
                ]
            for slot in RAW_DIAGNOSTIC_SLOTS:
                slot[req_idx] = 1.0
            return add_orig(self, req_idx)

        AdaptiveVerificationManager.add_request = add_request
    capacity_orig = AdaptiveVerificationManager.reallocate_drafts

    def reallocate_drafts(self, req_ids, idx_mapping):
        if not CALIBRATION_ENABLED:
            return capacity_orig(self, req_ids, idx_mapping)
        if FUSED_CALIBRATION:
            calibration.ensure_fused_state(
                idx_mapping.device, self.req_states.max_num_reqs
            )
        else:
            calibration._ensure_state(idx_mapping.device, self.req_states.max_num_reqs)
        out = capacity_orig(self, req_ids, idx_mapping)
        if BUDGET_DIAGNOSTICS and BUDGETS and "raw_old_budget" in BUDGETS[-1]:
            entry = BUDGETS[-1]
            indices = idx_mapping.cpu().numpy()
            raw_probs = calibration.RAW_BY_STATE.cpu().numpy()[indices]
            cal_probs = self._confidence_probs.cpu().numpy()[indices]
            scheduled_by_req = dict(
                zip(entry["budget_req_ids"], entry["scheduled_per_req"], strict=True)
            )
            scheduled = np.array([scheduled_by_req[r] for r in req_ids])

            def allocation(probs, budget, floor=0):
                survival = np.cumprod(probs.astype(np.float32), axis=1)
                valid = (
                    np.arange(self.num_speculative_steps)[None, :] < scheduled[:, None]
                )
                survival = np.where(
                    np.arange(self.num_speculative_steps)[None, :] < floor,
                    np.inf,
                    survival,
                )
                survival[~valid] = -1
                order = np.argsort(-survival.ravel(), kind="stable")[:budget]
                return np.bincount(
                    order // self.num_speculative_steps, minlength=len(req_ids)
                )

            actual = self._batch_draft_capacity[: len(req_ids)].cpu().numpy()
            expected = allocation(cal_probs, entry["budget"], MIN_DRAFTS)
            assert np.array_equal(actual, expected)
            raw_caps = allocation(raw_probs, entry["raw_old_budget"])
            same_total_raw_caps = allocation(raw_probs, entry["budget"])
            entry.update(
                raw_current_caps=raw_caps.tolist(),
                calibrated_current_caps=actual.tolist(),
                same_total_raw_caps=same_total_raw_caps.tolist(),
                changed_admission_at_same_budget=int(
                    np.count_nonzero(same_total_raw_caps != actual)
                ),
                requests_receiving_less_than_raw=int(
                    np.count_nonzero(actual < raw_caps)
                ),
                req_ids=list(req_ids),
            )
        if FUSED_CALIBRATION:
            return out
        events = _calibration_start("capacity")
        n = len(req_ids)
        calibration.CAP_BY_STATE.index_copy_(
            0, idx_mapping[:n].long(), self._batch_draft_capacity[:n]
        )
        _calibration_end(events)
        return out

    AdaptiveVerificationManager.reallocate_drafts = reallocate_drafts
    record_orig = AdaptiveVerificationManager.record_confidences

    def record_confidences(self, confidence_probs, input_batch):
        if calibration.BIAS is None or not CALIBRATION_ENABLED:
            return record_orig(self, confidence_probs, input_batch)
        events = _calibration_start("publish")
        if FUSED_CALIBRATION:
            cal = calibration.publish_fused(confidence_probs, input_batch)
        else:
            n = input_batch.num_reqs
            idx = input_batch.idx_mapping[:n].long()
            raw = confidence_probs[:n]
            cal = torch.clamp(raw - calibration.BIAS, 0.0, 1.0)
            calibration.RAW_BY_STATE.index_copy_(0, idx, raw)
            calibration.CAL_BY_STATE.index_copy_(0, idx, cal)
        _calibration_end(events)
        write_idx = self._stale_idx
        result = record_orig(self, cal, input_batch)
        if BUDGET_DIAGNOSTICS:
            RAW_DIAGNOSTIC_SLOTS[write_idx][:] = calibration.RAW_BY_STATE.cpu().numpy()
        return result

    AdaptiveVerificationManager.record_confidences = record_confidences


def _summarize_calibration():
    import torch

    if not CALIBRATION_LABELS:
        return {"labels": 0}
    raw, cal, y, valid = (
        torch.cat([obs[i] for obs in CALIBRATION_LABELS], dim=0).cpu().numpy()
        for i in range(4)
    )
    cap, acc = (
        torch.cat([obs[i] for obs in CALIBRATION_LABELS], dim=0).cpu().numpy()
        for i in (4, 5)
    )
    pos = np.arange(7)[None, :]
    positive = (pos < acc[:, None]) & (pos < cap[:, None])
    negative = (pos == acc[:, None]) & (acc[:, None] < cap[:, None])
    expected_valid = (positive | negative) & (cap > 0)[:, None]
    assert np.array_equal(valid, expected_valid)
    assert np.array_equal(y, positive.astype(np.float32))
    assert np.isfinite(raw).all() and np.isfinite(cal).all()
    assert ((raw >= 0) & (raw <= 1)).all()
    assert ((cal >= 0) & (cal <= 1)).all()
    result = {
        "label_contract_verified": True,
        "labels": int(valid.sum()),
        "positive_labels": int(y[valid].sum()),
        "negative_labels": int(valid.sum() - y[valid].sum()),
        "labels_per_position": valid.sum(0).tolist(),
        "bias": CALIBRATOR.BIAS.cpu().tolist(),
        "cumulative_training_labels": CALIBRATOR.SUM_COUNT.cpu().tolist(),
    }
    for name, probs in (("raw", raw), ("calibrated", cal)):
        p, target = probs[valid], y[valid]
        bins = np.minimum((p * 10).astype(np.int32), 9)
        ece = 0.0
        for b in range(10):
            selected = bins == b
            if selected.any():
                ece += selected.mean() * abs(
                    p[selected].mean() - target[selected].mean()
                )
        result[name] = {
            "ece10": float(ece),
            "brier": float(np.mean((p - target) ** 2)),
            "mean_probability": float(p.mean()),
            "mean_label": float(target.mean()),
            "position_mean_error": [
                float((probs[:, j] - y[:, j])[valid[:, j]].mean())
                if valid[:, j].any()
                else None
                for j in range(7)
            ],
        }
    return result


def _install_timing_hooks() -> None:
    import inspect

    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    propose_orig = DSparkSpeculator.propose
    propose_sig = inspect.signature(propose_orig)

    def propose(self, *args, **kwargs):
        if TIMING_RUNNER is None or kwargs.get("dummy_run", False):
            return propose_orig(self, *args, **kwargs)
        timing = TIMING_RUNNER.step_timing
        if (
            CALIBRATOR is not None
            and CALIBRATION_ENABLED
            and CALIBRATOR.BIAS is not None
            and not kwargs.get("is_profile", False)
        ):
            a = propose_sig.bind(self, *args, **kwargs).arguments
            if (
                SURVIVAL_DIAGNOSTICS
                and timing._collecting
                and TIMING_CURRENT_BUDGET["pure_decode"]
            ):
                ib = a["input_batch"]
                idx = ib.idx_mapping[: ib.num_reqs].long()
                manager = TIMING_RUNNER.adaptive_verification
                scheduled = ib.num_draft_tokens_per_req
                SURVIVAL_OBSERVATIONS.append(
                    (
                        {
                            "engine_step": STEP_COUNT["total"],
                            "req_ids": list(ib.req_ids),
                            "scheduled": scheduled.tolist()
                            if scheduled is not None
                            else [0] * ib.num_reqs,
                            "stale_calibrated": manager._stale_confidences[
                                manager._stale_idx
                            ]
                            .np[ib.idx_mapping_np]
                            .tolist(),
                        },
                        CALIBRATOR.RAW_BY_STATE.index_select(0, idx),
                        CALIBRATOR.CAL_BY_STATE.index_select(0, idx),
                        a["num_sampled"][: ib.num_reqs].clone(),
                        ib.cu_num_logits.diff().clone() - 1,
                        manager._confidence_probs.index_select(0, idx),
                    )
                )
            if a.get("num_speculative_tokens"):
                events = _calibration_start("update")
                if FUSED_CALIBRATION:
                    CALIBRATOR.update_fused(a["input_batch"], a["num_sampled"])
                else:
                    observations = CALIBRATOR.update_calibration(
                        a["input_batch"], a["num_sampled"]
                    )
                _calibration_end(events)
                if (
                    not FUSED_CALIBRATION
                    and timing._collecting
                    and TIMING_CURRENT_BUDGET["pure_decode"]
                ):
                    CALIBRATION_LABELS.append(observations)
        timing.drafter_start()
        out = propose_orig(self, *args, **kwargs)
        if timing._collecting and timing._step is not None:
            if TIMING_CURRENT_BUDGET is not None:
                TIMING_CURRENT_BUDGET["has_draft_forward"] = True
            TIMING_BUDGETS.append(TIMING_CURRENT_BUDGET)
        timing.drafter_end()
        return out

    DSparkSpeculator.propose = propose

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    sample_orig = GPUModelRunner.sample_tokens

    def sample_tokens(self, *args, **kwargs):
        out = sample_orig(self, *args, **kwargs)
        timing = self.step_timing
        if DECODE_TIMING and timing._collecting and timing._step is not None:
            FORWARD_ONLY_TIMINGS.append((timing._step, TIMING_CURRENT_BUDGET))
            timing._step = None
        return out

    GPUModelRunner.sample_tokens = sample_tokens


STEP_COUNT = {"total": 0, "decode": 0, "no_forward": 0}


def _install_step_counter() -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    orig = GPUModelRunner.execute_model

    def execute_model(self, scheduler_output, *args, **kwargs):
        global TIMING_RUNNER, TIMING_CURRENT_BUDGET
        TIMING_RUNNER = self
        if COST_GRID_SHAPE is not None and kwargs.get("dummy_run", False):
            num_reqs, query_len = COST_GRID_SHAPE
            scheduler_output.num_scheduled_tokens = {
                f"_dummy_req_{i}": query_len for i in range(num_reqs)
            }
            scheduler_output.total_num_scheduled_tokens = num_reqs * query_len
        STEP_COUNT["total"] += 1
        if scheduler_output.scheduled_spec_decode_tokens:
            STEP_COUNT["decode"] += 1
        before = len(BUDGETS)
        out = orig(self, scheduler_output, *args, **kwargs)
        if COST_DIAGNOSTICS or DECODE_TIMING:
            self.step_timing.forward_end()
            TIMING_CURRENT_BUDGET = BUDGETS[-1] if len(BUDGETS) > before else None
            if DECODE_TIMING and self.step_timing._collecting:
                if TIMING_CURRENT_BUDGET is None:
                    TIMING_CURRENT_BUDGET = {}
                state = self.execute_model_state
                if state is None:
                    assert scheduler_output.total_num_scheduled_tokens == 0
                    STEP_COUNT["no_forward"] += 1
                    return out
                ib = state.input_batch
                TIMING_CURRENT_BUDGET.update(
                    engine_step=STEP_COUNT["total"],
                    pure_decode=not ib.has_prefill,
                    scheduled_spec_decode=bool(
                        scheduler_output.scheduled_spec_decode_tokens
                    ),
                    has_draft_forward=False,
                    context_mean=float(ib.num_computed_tokens_np.mean()),
                    num_reqs=ib.num_reqs,
                    num_target_tokens=ib.num_tokens,
                    full_cudagraph=self.step_timing._batch[0],
                )
                if RECORD_GRAPH_PLAN:
                    desc = self.cudagraph_manager._experiment_desc
                    TIMING_CURRENT_BUDGET.update(
                        graph_mode=desc.cg_mode.name,
                        padded_target_tokens=desc.num_tokens,
                    )
        return out

    GPUModelRunner.execute_model = execute_model


def _install_budget_capture() -> None:
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
    )

    orig = AdaptiveVerificationManager.get_num_tokens

    def get_num_tokens(self, num_tokens_per_req, draft_tokens):
        if COST_FIT is None:
            out = orig(self, num_tokens_per_req, draft_tokens)
            _, _, budget = self._batch_budget
        else:
            budget = 0
            out = 0
        req_ids = list(num_tokens_per_req)
        scheduled = np.fromiter(
            (len(draft_tokens.get(r, ())) for r in req_ids),
            dtype=np.int32,
            count=len(req_ids),
        )
        slots = np.fromiter(
            map(self.req_states.req_id_to_index.__getitem__, req_ids),
            dtype=np.int32,
            count=len(req_ids),
        )
        stale = self._stale_confidences[self._stale_idx].np[slots]
        survival = np.cumprod(stale.astype(np.float64), axis=1)
        steps = np.arange(self.num_speculative_steps)
        valid = steps[None, :] < scheduled[:, None]
        if MIN_DRAFTS:
            priority = np.where(steps[None, :] < MIN_DRAFTS, np.inf, survival)
            order = np.argsort(-priority[valid], kind="stable")
            scores = survival[valid][order]
        else:
            scores = np.sort(survival[valid])[::-1]
        non_draft = sum(num_tokens_per_req.values()) - int(scheduled.sum())
        context = self.req_states.num_computed_tokens_np[slots]
        original_budget = budget if COST_FIT is None else None
        if COST_FIT is not None and scheduled.any():
            from vllm.distributed import get_tp_group

            maximum = min(
                len(scores),
                max(0, self._max_total_logits - len(req_ids) * self.num_bonus_tokens),
            )
            if DECODE_TARGET_TOKEN_CAP is not None:
                pure_decode = bool(
                    np.all(
                        self.req_states.num_computed_prefill_tokens[slots]
                        >= self.req_states.prefill_len.np[slots]
                    )
                )
                if pure_decode:
                    floor_tokens = int(np.minimum(scheduled, MIN_DRAFTS).sum())
                    if non_draft + floor_tokens > DECODE_TARGET_TOKEN_CAP:
                        raise ValueError("decode target cap cannot fit mandatory floor")
                    maximum = min(maximum, DECODE_TARGET_TOKEN_CAP - non_draft)
            tokens = non_draft + np.arange(maximum + 1)
            limit = self._cudagraph_limit
            captures = np.asarray(COST_CAPTURE_SIZES, dtype=np.int32)
            padded = captures[np.searchsorted(captures, np.minimum(tokens, limit))]
            graph = tokens <= limit
            kv_thousands = float(context.sum()) / 1000
            full = COST_FIT["full"]
            eager = COST_FIT["non_full"]
            verify_ms = np.where(
                graph,
                full[0] + full[1] * padded + full[2] * kv_thousands,
                eager[0] + eager[1] * tokens + eager[2] * kv_thousands,
            )
            sampling_reqs = np.count_nonzero(
                context
                + np.fromiter(num_tokens_per_req.values(), dtype=np.int32)
                - scheduled
                >= self.req_states.prefill_len.np[slots]
            )
            expected = np.concatenate(
                ([sampling_reqs], sampling_reqs + np.cumsum(scores[:maximum]))
            )
            costs = (
                self.cost_tables[0][len(req_ids)]
                + COST_FIT["wall_overhead_ms"]
                + FIT_CALIBRATION_MS
                + verify_ms
            )
            efficiency = expected / np.maximum(costs, 1e-6)
            minimum_budget = int(np.minimum(scheduled, MIN_DRAFTS).sum())
            efficiency[:minimum_budget] = -np.inf
            optimal_budget = int(np.argmax(efficiency))
            eligible = efficiency >= efficiency[optimal_budget] / (1 + YIELD_SLACK)
            budget = int(np.flatnonzero(eligible)[-1])
            if len(req_ids) <= TAIL_FULL_REQUESTS:
                budget = maximum
            budget = get_tp_group().broadcast_object(budget, src=0)
            drafts_per_req = dict(zip(req_ids, map(int, scheduled), strict=True))
            non_drafts_per_req = {
                r: num_tokens_per_req[r] - int(d)
                for r, d in zip(req_ids, scheduled, strict=True)
            }
            self._batch_budget = (drafts_per_req, non_drafts_per_req, budget)
            out = non_draft + budget
        if COST_FIT is not None and not scheduled.any():
            self._batch_budget = (
                dict.fromkeys(req_ids, 0),
                dict(num_tokens_per_req),
                0,
            )
            out = sum(num_tokens_per_req.values())
        exp_admitted = float(scores[:budget].sum())
        exp_lost = float(scores[budget:].sum())
        BUDGETS.append(
            {
                "num_reqs": len(req_ids),
                "scheduled": int(scheduled.sum()),
                "budget": int(budget),
                "original_budget": original_budget,
                "exp_admitted": exp_admitted,
                "exp_lost": exp_lost,
            }
        )
        if RECORD_GRAPH_PLAN and COST_FIT is not None and scheduled.any():
            BUDGETS[-1].update(
                predicted_verify_ms=float(verify_ms[budget]),
                predicted_padded_tokens=int(padded[budget]),
                predicted_full=bool(graph[budget]),
            )
        if BUDGET_DIAGNOSTICS and COST_FIT is not None and scheduled.any():
            raw = RAW_DIAGNOSTIC_SLOTS[self._stale_idx][slots]
            raw_survival = np.cumprod(raw.astype(np.float64), axis=1)
            raw_scores = np.sort(raw_survival[valid])[::-1][:maximum]
            raw_expected = np.concatenate(
                ([sampling_reqs], sampling_reqs + np.cumsum(raw_scores))
            )
            old_cost = self.cost_tables[0][len(req_ids)] + self.cost_tables[1][tokens]
            BUDGETS[-1].update(
                scheduled_per_req=scheduled.tolist(),
                budget_req_ids=list(req_ids),
                raw_old_budget=int(np.argmax(raw_expected / old_cost)),
                raw_fit_budget=int(np.argmax(raw_expected / costs)),
                cal_old_budget=int(np.argmax(expected / old_cost)),
                cal_fit_optimal_budget=optimal_budget,
                selected_expected_yield=float(expected[budget]),
                optimal_expected_yield=float(expected[optimal_budget]),
                efficiency_ratio=float(efficiency[budget] / efficiency[optimal_budget]),
                raw_mean=float(raw.mean()),
                calibrated_mean=float(stale.mean()),
            )
        if COST_DIAGNOSTICS:
            context = self.req_states.num_computed_tokens_np[slots]
            draft_cost, verify_cost = self.cost_tables
            non_draft = sum(num_tokens_per_req.values()) - int(scheduled.sum())
            if COST_FIT is not None and scheduled.any():
                BUDGETS[-1].update(
                    fitted_verify_ms=float(verify_ms[budget]),
                    fitted_total_ms=float(costs[budget]),
                )
            BUDGETS[-1].update(
                context_mean=float(context.mean()),
                context_min=int(context.min()),
                context_max=int(context.max()),
                predicted_draft_ms=float(draft_cost[len(req_ids)]),
                predicted_verify_ms=float(verify_cost[out]),
                predicted_full_verify_ms=float(
                    verify_cost[non_draft + int(scheduled.sum())]
                ),
            )
        return out

    AdaptiveVerificationManager.get_num_tokens = get_num_tokens


def _run(llm, reqs, sp, collect=False):
    STEP_COUNT["total"] = 0
    STEP_COUNT["decode"] = 0
    STEP_COUNT["no_forward"] = 0
    TIMING_BUDGETS.clear()
    DECODE_ROWS.clear()
    FORWARD_ONLY_TIMINGS.clear()
    CALIBRATION_EVENTS.clear()
    CALIBRATION_LABELS.clear()
    SURVIVAL_OBSERVATIONS.clear()
    if FUSED_CALIBRATION and CALIBRATOR.HISTOGRAM is not None:
        CALIBRATOR.reset_fused_metrics()
    t0 = time.time()
    context = (
        TIMING_RUNNER.step_timing.collect()
        if (COST_DIAGNOSTICS or DECODE_TIMING) and TIMING_RUNNER is not None
        else nullcontext(None)
    )
    with context as samples:
        outs = llm.generate(reqs, sp, use_tqdm=False)
    dt = time.time() - t0
    if samples is not None:
        assert len(samples) == len(TIMING_BUDGETS), (len(samples), len(TIMING_BUDGETS))
        for budget, sample in zip(TIMING_BUDGETS, samples, strict=True):
            if budget is not None:
                budget.update(asdict(sample))
                if DECODE_TIMING:
                    DECODE_ROWS.append(budget)
        if FORWARD_ONLY_TIMINGS:
            FORWARD_ONLY_TIMINGS[-1][0].forward_end.synchronize()
            for events, row in FORWARD_ONLY_TIMINGS:
                row.update(
                    forward_ms=events.forward_start.elapsed_time(events.forward_end),
                    drafter_ms=0.0,
                )
                DECODE_ROWS.append(row)
        if CALIBRATION_EVENTS:
            CALIBRATION_EVENTS[-1][1].synchronize()
        if DECODE_TIMING:
            by_step = {row["engine_step"]: row for row in DECODE_ROWS}
            for row in DECODE_ROWS:
                row["calibration_ms"] = 0.0
            for start, end, step, phase in CALIBRATION_EVENTS:
                row = by_step[step]
                elapsed = start.elapsed_time(end)
                row["calibration_" + phase + "_ms"] = elapsed
                row["calibration_ms"] += elapsed
            DECODE_ROWS.sort(key=lambda row: row["engine_step"])
            assert len(DECODE_ROWS) == (STEP_COUNT["total"] - STEP_COUNT["no_forward"])
    batch_steps = STEP_COUNT["total"]
    decode_steps = STEP_COUNT["decode"]
    steps = accepted = drafted = verified = gen = 0
    trimmed_steps = 0
    for o in outs:
        m = o.outputs[0].spec_decode_metrics
        assert m is not None
        steps += len(m.per_step_accepted)
        accepted += sum(m.per_step_accepted)
        drafted += sum(m.per_step_drafted)
        verified += sum(m.per_step_verified)
        trimmed_steps += sum(
            v < d for v, d in zip(m.per_step_verified, m.per_step_drafted)
        )
        gen += len(o.outputs[0].token_ids)
    stats = {
        "seconds": dt,
        "requests": len(outs),
        "generated_tokens": gen,
        "tokens_per_s": gen / dt,
        "steps": steps,
        "accepted": accepted,
        "drafted": drafted,
        "verified": verified,
        "mean_acceptance_length": 1.0 + accepted / steps if steps else None,
        "draft_acceptance_rate": accepted / drafted if drafted else None,
        "verified_fraction": verified / drafted if drafted else None,
        "trimmed_req_steps": trimmed_steps,
        "per_request_steps": [
            len(o.outputs[0].spec_decode_metrics.per_step_accepted) for o in outs
        ],
        "max_request_steps": max(
            len(o.outputs[0].spec_decode_metrics.per_step_accepted) for o in outs
        ),
        "batch_steps": batch_steps,
        "decode_steps": decode_steps,
        "ms_per_batch_step": dt * 1000 / batch_steps if batch_steps else None,
        "ms_per_decode_step": dt * 1000 / decode_steps if decode_steps else None,
    }
    if samples is not None:
        forward_ms = sum(s.forward_ms for s in samples)
        drafter_ms = sum(s.drafter_ms for s in samples)
        stats["cost_timing"] = {
            "timed_steps": len(samples),
            "forward_only_steps": batch_steps - len(samples),
            "forward_ms_total": forward_ms,
            "drafter_ms_total": drafter_ms,
            "wall_residual_ms_per_step": (dt * 1000 - forward_ms - drafter_ms)
            / batch_steps,
        }
    if DECODE_TIMING:
        decode = [row for row in DECODE_ROWS if row["pure_decode"]]
        assert decode
        if DECODE_TARGET_TOKEN_CAP is not None:
            assert all(
                row["num_target_tokens"] <= DECODE_TARGET_TOKEN_CAP for row in decode
            )
        forward = sum(row["forward_ms"] for row in decode)
        draft = sum(row["drafter_ms"] for row in decode)
        cal_time = sum(row["calibration_ms"] for row in decode)
        full_batch = [row for row in decode if row["num_reqs"] == len(reqs)]
        stats["decode_timing"] = {
            "steps": len(decode),
            "prefill_or_mixed_steps_excluded": len(DECODE_ROWS) - len(decode),
            "no_forward_calls_excluded": STEP_COUNT["no_forward"],
            "forward_only_steps": sum(not row["has_draft_forward"] for row in decode),
            "forward_total_ms": forward,
            "draft_total_ms": draft,
            "target_plus_draft_total_ms": forward + draft,
            "calibration_total_ms": cal_time,
            "total_ms": forward + draft + cal_time,
            "forward_ms_per_step": forward / len(decode),
            "draft_ms_per_step": draft / len(decode),
            "calibration_ms_per_step": cal_time / len(decode),
            "ms_per_step": (forward + draft + cal_time) / len(decode),
            "full_batch_steps": len(full_batch),
            "full_batch_forward_ms": float(
                np.mean([row["forward_ms"] for row in full_batch])
            )
            if full_batch
            else None,
            "full_batch_draft_ms": float(
                np.mean([row["drafter_ms"] for row in full_batch])
            )
            if full_batch
            else None,
        }
    if CALIBRATION_ENABLED and FUSED_CALIBRATION and CALIBRATOR.HISTOGRAM is not None:
        stats["calibration"] = CALIBRATOR.summarize_fused()
    elif CALIBRATOR is not None and CALIBRATION_LABELS:
        stats["calibration"] = _summarize_calibration()
    if SURVIVAL_DIAGNOSTICS:
        serialized = []
        for meta, raw, cal, num_sampled, cap, scored in SURVIVAL_OBSERVATIONS:
            serialized.append(
                dict(
                    meta,
                    raw_confidence=raw.cpu().tolist(),
                    calibrated_confidence=cal.cpu().tolist(),
                    scored_confidence=scored.cpu().tolist(),
                    num_sampled=num_sampled.cpu().tolist(),
                    verified=cap.cpu().tolist(),
                )
            )
        stats["survival_observations"] = serialized
    outputs = [list(o.outputs[0].token_ids) for o in outs] if collect else None
    return stats, outputs


def _profile_cost_grid(contexts, max_seqs):
    global COST_GRID_SHAPE
    from vllm.v1.worker.gpu.input_batch import InputBatch

    runner = TIMING_RUNNER
    rows = []
    descriptor = InputBatch.__dict__["make_dummy"]
    make_dummy_orig = InputBatch.make_dummy

    def make_dummy(
        cls, num_reqs, num_tokens, input_buffers, max_query_len=None, is_padding=True
    ):
        if input_buffers is runner.input_buffers and COST_GRID_SHAPE is not None:
            num_reqs, max_query_len = COST_GRID_SHAPE
        return make_dummy_orig(
            num_reqs,
            num_tokens,
            input_buffers,
            max_query_len=max_query_len,
            is_padding=is_padding,
        )

    InputBatch.make_dummy = classmethod(make_dummy)
    try:
        for context_len in contexts:
            for num_reqs in (16, 64, 128, 256):
                if num_reqs > max_seqs:
                    continue
                for query_len in (1, 2, 4, 6, 8):
                    num_tokens = num_reqs * query_len
                    if num_tokens > runner.max_num_tokens:
                        continue
                    COST_GRID_SHAPE = (num_reqs, query_len)
                    runner._dummy_run(
                        num_tokens, context_len=context_len, is_profile=True
                    )
                    with runner.step_timing.collect() as samples:
                        for _ in range(5):
                            runner._dummy_run(
                                num_tokens, context_len=context_len, is_profile=True
                            )
                    assert len(samples) == 5
                    assert all(
                        s.num_reqs == num_reqs
                        and s.num_target_tokens == num_tokens
                        and not s.full_cudagraph
                        for s in samples
                    ), (COST_GRID_SHAPE, [asdict(s) for s in samples])
                    rows.append(
                        {
                            "execution_mode": "eager controlled profile",
                            "kv_pool_blocks": runner.kv_cache_config.num_blocks,
                            "blocks_required_per_group": [
                                num_reqs
                                * ((context_len + query_len + size - 1) // size)
                                for size in runner.block_tables.block_sizes
                            ],
                            "context_len": context_len,
                            "num_reqs": num_reqs,
                            "query_len": query_len,
                            "forward_ms": float(
                                np.median([s.forward_ms for s in samples])
                            ),
                            "drafter_ms": float(
                                np.median([s.drafter_ms for s in samples])
                            ),
                            "samples": [asdict(s) for s in samples],
                            "table_verify_ms": float(
                                runner.adaptive_verification.cost_tables[1][num_tokens]
                            ),
                        }
                    )
        return rows
    finally:
        COST_GRID_SHAPE = None
        InputBatch.make_dummy = descriptor


def main():
    global COST_DIAGNOSTICS, COST_FIT, DECODE_TIMING
    global FUSED_CALIBRATION, FIT_CALIBRATION_MS
    global YIELD_SLACK, BUDGET_DIAGNOSTICS, CALIBRATION_ENABLED
    global TAIL_FULL_REQUESTS, MIN_DRAFTS, SURVIVAL_DIAGNOSTICS
    global SURVIVAL_PROFILE, DECODE_TARGET_TOKEN_CAP, RECORD_GRAPH_PLAN
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "adaptive"], required=True)
    ap.add_argument("--model", default=TARGET)
    ap.add_argument("--draft-model", default=DRAFT)
    ap.add_argument("--language-model-only", action="store_true")
    ap.add_argument("--num-reqs", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-batched-tokens", type=int, default=8192)
    ap.add_argument("--max-seqs", type=int, default=256)
    ap.add_argument("--gpu-util", type=float, default=0.9)
    ap.add_argument("--kv-cache-dtype", default="fp8")
    ap.add_argument("--draft-kv-cache-dtype")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default=PROMPTS)
    ap.add_argument("--prompt-offset", type=int, default=0)
    ap.add_argument("--cost-diagnostics", action="store_true")
    ap.add_argument("--decode-timing", action="store_true")
    ap.add_argument("--fit-decode-only", action="store_true")
    ap.add_argument("--online-calibration", action="store_true")
    ap.add_argument("--calibration-lr", type=float, default=0.05)
    ap.add_argument("--fused-calibration", action="store_true")
    ap.add_argument("--fit-calibration-ms", type=float, default=0.0)
    ap.add_argument("--yield-slack", type=float, default=0.0)
    ap.add_argument("--budget-diagnostics", action="store_true")
    ap.add_argument("--survival-diagnostics", action="store_true")
    ap.add_argument("--survival-profile")
    ap.add_argument("--paired-policies")
    ap.add_argument("--tail-full-requests", type=int, default=0)
    ap.add_argument("--min-drafts", type=int, default=0)
    ap.add_argument("--profile-context-len", type=int)
    ap.add_argument("--cost-overhead-ms", type=float, default=0.0)
    ap.add_argument("--cost-fit")
    ap.add_argument("--cost-grid-contexts")
    ap.add_argument("--decode-target-token-cap", type=int)
    ap.add_argument("--extra-target-full-capture-token", type=int)
    ap.add_argument("--record-graph-plan", action="store_true")
    args = ap.parse_args()
    DECODE_TARGET_TOKEN_CAP = args.decode_target_token_cap
    RECORD_GRAPH_PLAN = bool(
        args.record_graph_plan or args.extra_target_full_capture_token is not None
    )
    if DECODE_TARGET_TOKEN_CAP is not None:
        if DECODE_TARGET_TOKEN_CAP <= 0 or not (args.cost_fit and args.decode_timing):
            ap.error("decode target cap requires positive cap, fitted cost and timing")
        if args.paired_policies:
            ap.error("decode target cap requires standalone fitted policy")
    if RECORD_GRAPH_PLAN:
        if not (args.mode == "adaptive" and args.decode_timing):
            ap.error("graph experiment requires adaptive policy and timing")
        _install_graph_experiment(args.extra_target_full_capture_token)
    if args.mode != "adaptive" and (
        args.cost_diagnostics
        or args.cost_overhead_ms
        or args.profile_context_len is not None
        or args.cost_fit
        or args.cost_grid_contexts
        or args.online_calibration
    ):
        ap.error("cost options require --mode adaptive")
    if not np.isfinite(args.cost_overhead_ms) or args.cost_overhead_ms < 0:
        ap.error("--cost-overhead-ms must be finite and nonnegative")
    if args.survival_profile:
        if not (args.online_calibration and args.fused_calibration):
            ap.error("survival profile requires fused online calibration")
        with open(args.survival_profile) as f:
            SURVIVAL_PROFILE = json.load(f)
        offsets = np.asarray(SURVIVAL_PROFILE["offset"])
        scale = SURVIVAL_PROFILE["scale"]
        if offsets.shape != (7,) or not np.isfinite(offsets).all():
            ap.error("survival offsets must be seven finite numbers")
        if not np.isfinite(scale) or scale <= 0:
            ap.error("survival scale must be finite and positive")
    SURVIVAL_DIAGNOSTICS = args.survival_diagnostics
    if SURVIVAL_DIAGNOSTICS and not (args.online_calibration and args.decode_timing):
        ap.error("survival diagnostics requires online calibration and decode timing")
    MIN_DRAFTS = args.min_drafts
    if not 0 <= MIN_DRAFTS <= 7:
        ap.error("--min-drafts must be within [0, 7]")
    if MIN_DRAFTS and not (args.cost_fit and args.online_calibration):
        ap.error("--min-drafts requires calibrated fitted budget")
    TAIL_FULL_REQUESTS = args.tail_full_requests
    if TAIL_FULL_REQUESTS < 0:
        ap.error("--tail-full-requests must be nonnegative")
    YIELD_SLACK = args.yield_slack
    BUDGET_DIAGNOSTICS = args.budget_diagnostics
    if not np.isfinite(YIELD_SLACK) or not 0 <= YIELD_SLACK <= 0.1:
        ap.error("--yield-slack must be finite and within [0, 0.1]")
    if YIELD_SLACK and not args.cost_fit:
        ap.error("--yield-slack requires --cost-fit")
    if args.paired_policies and not (
        args.online_calibration
        and args.fused_calibration
        and args.cost_fit
        and args.decode_timing
    ):
        ap.error("paired policies requires fused calibration, fitted cost and timing")
    if BUDGET_DIAGNOSTICS and not (args.online_calibration and args.cost_fit):
        ap.error("budget diagnostics requires online calibration and fitted cost")
    FUSED_CALIBRATION = args.fused_calibration
    FIT_CALIBRATION_MS = args.fit_calibration_ms
    if FUSED_CALIBRATION and not args.online_calibration:
        ap.error("--fused-calibration requires --online-calibration")
    if not np.isfinite(FIT_CALIBRATION_MS) or FIT_CALIBRATION_MS < 0:
        ap.error("--fit-calibration-ms must be finite and nonnegative")
    if FIT_CALIBRATION_MS and not args.cost_fit:
        ap.error("--fit-calibration-ms requires --cost-fit")
    if args.online_calibration:
        if not args.decode_timing:
            ap.error("--online-calibration requires --decode-timing")
        if not np.isfinite(args.calibration_lr) or not 0 < args.calibration_lr <= 1:
            ap.error("--calibration-lr must be finite and in (0, 1]")
        _install_calibration_hooks(args.calibration_lr)
    COST_DIAGNOSTICS = args.cost_diagnostics
    DECODE_TIMING = args.decode_timing
    if args.fit_decode_only and not args.cost_fit:
        ap.error("--fit-decode-only requires --cost-fit")
    if args.cost_fit:
        with open(args.cost_fit) as f:
            COST_FIT = json.load(f)
        for mode in ("full", "non_full"):
            coefficients = np.asarray(COST_FIT[mode])
            if (
                coefficients.shape != (3,)
                or not np.isfinite(coefficients).all()
                or (coefficients < 0).any()
            ):
                ap.error("cost-fit coefficients must be three nonnegative numbers")
        if args.fit_decode_only:
            COST_FIT["wall_overhead_ms"] = 0.0
        overhead = COST_FIT["wall_overhead_ms"]
        if not np.isfinite(overhead) or overhead < 0:
            ap.error("cost-fit wall overhead must be finite and nonnegative")
    if args.profile_context_len is not None:
        if args.profile_context_len < 0:
            ap.error("--profile-context-len must be nonnegative")
        os.environ["VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN"] = str(
            args.profile_context_len
        )
    grid_contexts = []
    if args.cost_grid_contexts:
        grid_contexts = [int(value) for value in args.cost_grid_contexts.split(",")]
        if any(value < 0 or value + 8 > args.max_model_len for value in grid_contexts):
            ap.error(
                "cost-grid contexts must fit max-model-len with eight query tokens"
            )
    if (
        COST_DIAGNOSTICS
        or args.cost_overhead_ms
        or COST_FIT is not None
        or grid_contexts
        or RECORD_GRAPH_PLAN
    ):
        _install_cost_hooks(args.cost_overhead_ms)
    if DECODE_TIMING and not COST_DIAGNOSTICS:
        _install_timing_hooks()

    with open(args.prompts) as f:
        rows = [json.loads(line) for line in f]
    reqs = [
        {
            "prompt_token_ids": rows[(i + args.prompt_offset) % len(rows)][
                "prompt_token_ids"
            ]
        }
        for i in range(args.num_reqs)
    ]
    print(
        f"mode={args.mode} requests={len(reqs)} unique_prompts={len(rows)} "
        f"max_seqs={args.max_seqs} kv={args.kv_cache_dtype}",
        flush=True,
    )

    if args.mode == "adaptive":
        _install_budget_capture()

    _install_step_counter()
    llm = LLM(
        model=args.model,
        language_model_only=args.language_model_only,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_batched_tokens,
        max_num_seqs=args.max_seqs,
        gpu_memory_utilization=args.gpu_util,
        kv_cache_dtype=args.kv_cache_dtype,
        per_request_spec_decode_metrics="detailed",
        speculative_config={
            "model": args.draft_model,
            "kv_cache_dtype": args.draft_kv_cache_dtype,
            "method": "dspark",
            "num_speculative_tokens": 7,
            "enable_adaptive_verification": args.mode == "adaptive",
        },
    )
    cost_grid = (
        _profile_cost_grid(grid_contexts, args.max_seqs) if grid_contexts else []
    )
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)

    if args.paired_policies:
        import torch

        policies = args.paired_policies.split(",")
        if any(policy not in ("raw", "zero", "yield", "cap512") for policy in policies):
            ap.error("paired policies must be raw,zero,yield,cap512")
        configured_fit = COST_FIT
        configured_slack = YIELD_SLACK
        configured_tail = TAIL_FULL_REQUESTS
        configured_floor = MIN_DRAFTS
        paired_results = []
        for policy in policies:
            step_policy = policy in ("yield", "cap512")
            DECODE_TARGET_TOKEN_CAP = 512 if policy == "cap512" else None
            CALIBRATION_ENABLED = policy != "raw"
            CALIBRATOR.SURVIVAL_ENABLED = SURVIVAL_PROFILE is not None and step_policy
            COST_FIT = configured_fit if CALIBRATION_ENABLED else None
            YIELD_SLACK = configured_slack if step_policy else 0.0
            TAIL_FULL_REQUESTS = configured_tail if step_policy else 0
            MIN_DRAFTS = configured_floor if step_policy else 0
            if CALIBRATOR.BIAS is not None:
                with torch.inference_mode():
                    for tensor in (
                        CALIBRATOR.BIAS,
                        CALIBRATOR.SUM_DELTA,
                        CALIBRATOR.SUM_CAL_DIFF,
                        CALIBRATOR.SUM_COUNT,
                    ):
                        tensor.zero_()
            warm, _ = _run(llm, reqs, sp)
            pair_runs = []
            pair_rows = []
            outputs = None
            for i in range(args.repeat):
                BUDGETS.clear()
                run, tokens = _run(llm, reqs, sp, collect=(i == 0))
                pair_runs.append(run)
                pair_rows.extend(dict(row, run=i) for row in DECODE_ROWS)
                if tokens is not None:
                    outputs = tokens
            paired_results.append(
                {
                    "policy": policy,
                    "decode_target_token_cap": DECODE_TARGET_TOKEN_CAP,
                    "yield_slack": YIELD_SLACK,
                    "tail_full_requests": TAIL_FULL_REQUESTS,
                    "min_drafts": MIN_DRAFTS,
                    "survival_corrected": CALIBRATOR.SURVIVAL_ENABLED,
                    "calibration_enabled": CALIBRATION_ENABLED,
                    "warmup": warm,
                    "runs": pair_runs,
                    "decode_step_timings": pair_rows,
                    "measured_outputs": outputs,
                }
            )
            print(
                "paired",
                policy,
                {
                    key: float(np.mean([r["decode_timing"][key] for r in pair_runs]))
                    for key in ("steps", "forward_total_ms", "total_ms")
                },
                flush=True,
            )
        with open(args.out, "w") as f:
            json.dump(
                {
                    "config": vars(args),
                    "cost_fit": configured_fit,
                    "paired_results": paired_results,
                    "graph_plan": GRAPH_PLAN,
                    "survival_profile": SURVIVAL_PROFILE,
                },
                f,
                indent=2,
            )
        return

    warm, _ = _run(llm, reqs, sp)
    print(
        "warmup:",
        json.dumps(
            {k: round(v, 3) if isinstance(v, float) else v for k, v in warm.items()}
        ),
        flush=True,
    )

    runs = []
    all_budgets = []
    all_decode_rows = []
    measured_outputs = None
    for i in range(args.repeat):
        BUDGETS.clear()
        r, token_ids = _run(llm, reqs, sp, collect=(i == 0))
        all_budgets.extend(BUDGETS)
        all_decode_rows.extend(dict(row, run=i) for row in DECODE_ROWS)
        runs.append(r)
        if token_ids is not None:
            measured_outputs = token_ids
        print(
            f"run{i}:",
            json.dumps(
                {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}
            ),
            flush=True,
        )

    keys = [
        "seconds",
        "tokens_per_s",
        "mean_acceptance_length",
        "draft_acceptance_rate",
        "verified_fraction",
        "steps",
        "accepted",
        "drafted",
        "verified",
        "batch_steps",
        "decode_steps",
        "ms_per_batch_step",
        "ms_per_decode_step",
    ]
    agg = {}
    for k in keys:
        vals = [r[k] for r in runs]
        agg[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "values": vals,
        }
    print(
        "aggregate:",
        json.dumps(
            {
                k: {"mean": round(v["mean"], 4), "std": round(v["std"], 4)}
                for k, v in agg.items()
            }
        ),
        flush=True,
    )

    decode_agg = {}
    if DECODE_TIMING:
        for key in runs[0]["decode_timing"]:
            values = [run["decode_timing"][key] for run in runs]
            if all(value is not None for value in values):
                decode_agg[key] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "values": values,
                }
        print("decode aggregate:", json.dumps(decode_agg), flush=True)

    measured = runs[-1]
    summary = {
        "config": vars(args),
        "cost_fit": COST_FIT,
        "confidence_mode": "online_calibrated" if args.online_calibration else "raw",
        "survival_profile": SURVIVAL_PROFILE,
        "batch_invariant": os.getenv("VLLM_BATCH_INVARIANT", "0") == "1",
        "cost_capture_sizes": COST_CAPTURE_SIZES,
        "graph_plan": GRAPH_PLAN,
        "cost_grid": cost_grid,
        "mode": args.mode,
        "profile_context_len": args.profile_context_len,
        "cost_overhead_ms": args.cost_overhead_ms,
        "cost_diagnostics": args.cost_diagnostics,
        "num_reqs": args.num_reqs,
        "max_seqs": args.max_seqs,
        "max_tokens": args.max_tokens,
        "kv_cache_dtype": args.kv_cache_dtype,
        "warmup": warm,
        "runs": runs,
        "aggregate": agg,
        "decode_aggregate": decode_agg,
        "decode_step_timings": all_decode_rows,
        "budget_diagnostic_steps": all_budgets if BUDGET_DIAGNOSTICS else [],
        "measured": measured,
        "measured_outputs": measured_outputs,
    }
    if COST_DIAGNOSTICS:
        summary["cost_steps"] = all_budgets
        draft_cost, verify_cost = TIMING_RUNNER.adaptive_verification.cost_tables
        summary["cost_tables"] = {
            "draft_ms": draft_cost.tolist(),
            "verify_ms": verify_cost.tolist(),
        }
    if all_budgets:
        active = [b for b in all_budgets if b["scheduled"] > 0]
        sched = np.array([b["scheduled"] for b in active], dtype=np.float64)
        bud = np.array([b["budget"] for b in active], dtype=np.float64)
        exp_adm = np.array([b["exp_admitted"] for b in active])
        exp_lost = np.array([b["exp_lost"] for b in active])
        summary["budget"] = {
            "calls": int(len(all_budgets)),
            "active_calls": int(len(active)),
            "scheduled_drafts_mean": float(sched.mean()) if len(active) else 0.0,
            "budget_mean": float(bud.mean()) if len(active) else 0.0,
            "budget_min": int(bud.min()) if len(active) else 0,
            "budget_max": int(bud.max()) if len(active) else 0,
            "binding_calls": int((bud < sched).sum()),
            "binding_fraction": float((bud < sched).mean()) if len(active) else 0.0,
            "verified_over_drafted": float(bud.sum() / sched.sum())
            if len(active)
            else 0.0,
            "exp_accepted_admitted_total": float(exp_adm.sum()),
            "exp_accepted_lost_total": float(exp_lost.sum()),
            "exp_accepted_lost_per_call": float(exp_lost.mean())
            if len(active)
            else 0.0,
            "exp_lost_fraction": float(
                exp_lost.sum() / (exp_lost.sum() + exp_adm.sum())
            )
            if (exp_lost.sum() + exp_adm.sum()) > 0
            else 0.0,
            "hist_budget": {
                int(k): int(v)
                for k, v in zip(*np.unique(bud.astype(np.int64), return_counts=True))
            },
        }
        print("budget:", json.dumps(summary["budget"]), flush=True)

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
