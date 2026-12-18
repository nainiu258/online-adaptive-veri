"""GPU-side online per-position calibration (no per-step CPU sync).

State lives on GPU:
  BIAS[7]               per-position bias
  RAW_BY_STATE[R,7]     raw confidence of each request's last proposal
  CAP_BY_STATE[R]       admitted (verified) drafts of the step being verified

Each decode step, before proposing:
  raw = RAW_BY_STATE[idx]; cap = CAP_BY_STATE[idx]; acc = num_sampled - 1
  valid positives j < acc (if cap > 0), one negative j == acc when acc < cap
  BIAS += lr * (mean_j(raw - y) - BIAS)
Then the draft confidence is calibrated in place as clip(raw - BIAS) before the
adaptive-verification manager reads it.

--lr 0 keeps all hooks but disables the update/calibration (overhead control).
"""

import inspect
import json
import os
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np
import torch

from vllm import LLM, SamplingParams
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.worker.gpu.async_utils import stream
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
    _count_survival_at_least,
)
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

TARGET = "/data/hf_models/Qwen3-8B"
DRAFT = "/data/hf_models/dspark_qwen3_8b_block7"
PROMPTS = "/data/workspace/chenpengfei/dspark_longbench/data/short_prompts.jsonl"

LR = 0.05
BUDGET_CONF = "cal"
BIAS: torch.Tensor | None = None
RAW_BY_STATE: torch.Tensor | None = None
CAL_BY_STATE: torch.Tensor | None = None
CAP_BY_STATE: torch.Tensor | None = None
SUM_DELTA: torch.Tensor | None = None
SUM_CAL_DIFF: torch.Tensor | None = None
SUM_COUNT: torch.Tensor | None = None


def _ensure_state(device, max_reqs: int) -> None:
    global BIAS, RAW_BY_STATE, CAL_BY_STATE, CAP_BY_STATE
    global SUM_DELTA, SUM_CAL_DIFF, SUM_COUNT
    if BIAS is not None:
        return
    BIAS = torch.zeros(7, dtype=torch.float32, device=device)
    RAW_BY_STATE = torch.zeros(max_reqs, 7, dtype=torch.float32, device=device)
    CAL_BY_STATE = torch.zeros(max_reqs, 7, dtype=torch.float32, device=device)
    CAP_BY_STATE = torch.zeros(max_reqs, dtype=torch.int32, device=device)
    SUM_DELTA = torch.zeros(7, dtype=torch.float64, device=device)
    SUM_CAL_DIFF = torch.zeros(7, dtype=torch.float64, device=device)
    SUM_COUNT = torch.zeros(7, dtype=torch.float64, device=device)


HISTOGRAM = None
BRIER_SUM = None
CAL_PUBLISH = None
SURVIVAL_CONFIG = None
SURVIVAL_ENABLED = False
SURVIVAL_OFFSET = None


def ensure_fused_state(device, max_reqs):
    global HISTOGRAM, BRIER_SUM, CAL_PUBLISH, SURVIVAL_OFFSET
    _ensure_state(device, max_reqs)
    if HISTOGRAM is None:
        HISTOGRAM = torch.zeros((7, 2, 10, 3), dtype=torch.float64, device=device)
        BRIER_SUM = torch.zeros((7, 2), dtype=torch.float64, device=device)
        CAL_PUBLISH = torch.empty((max_reqs, 7), dtype=torch.float32, device=device)
    if SURVIVAL_CONFIG is not None and SURVIVAL_OFFSET is None:
        SURVIVAL_OFFSET = torch.tensor(
            SURVIVAL_CONFIG["offset"], dtype=torch.float32, device=device
        )


@triton.jit(do_not_specialize=["n"])
def _update_fused_kernel(
    raw_ptr,
    cal_ptr,
    idx_ptr,
    logits_ptr,
    sampled_ptr,
    decode_ptr,
    sum_ptr,
    cal_sum_ptr,
    count_ptr,
    bias_ptr,
    hist_ptr,
    brier_ptr,
    n,
    LR: tl.constexpr,
    ALL_DECODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    mask = rows < n
    idx = tl.load(idx_ptr + rows, mask, other=0)
    cap = (
        tl.load(logits_ptr + rows + 1, mask, other=0)
        - tl.load(logits_ptr + rows, mask, other=0)
        - 1
    )
    acc = tl.load(sampled_ptr + rows, mask, other=0) - 1
    raw = tl.load(raw_ptr + idx * 7 + j, mask, other=0)
    cal = tl.load(cal_ptr + idx * 7 + j, mask, other=0)
    positive = (j < acc) & (j < cap)
    negative = (j == acc) & (acc < cap)
    valid = mask & (cap > 0) & (positive | negative)
    if not ALL_DECODE:
        valid &= tl.load(decode_ptr + rows, mask, other=False)
    y = positive.to(tl.float32)
    delta = tl.sum(tl.where(valid, raw - y, 0).to(tl.float64), 0)
    cal_delta = tl.sum(tl.where(valid, cal - y, 0).to(tl.float64), 0)
    count = tl.sum(valid.to(tl.int32), 0)
    cumulative = tl.load(sum_ptr + j) + delta
    cumulative_count = tl.load(count_ptr + j) + count
    tl.store(sum_ptr + j, cumulative)
    tl.store(cal_sum_ptr + j, tl.load(cal_sum_ptr + j) + cal_delta)
    tl.store(count_ptr + j, cumulative_count)
    bias = tl.load(bias_ptr + j)
    mean = (cumulative / tl.maximum(cumulative_count, 1)).to(tl.float32)
    bias += LR * (mean - bias) * (cumulative_count > 0).to(tl.float32)
    tl.store(bias_ptr + j, bias)
    for mode in tl.static_range(2):
        p = raw if mode == 0 else cal
        error = p - y
        brier = tl.sum(tl.where(valid, error * error, 0).to(tl.float64), 0)
        bp = brier_ptr + j * 2 + mode
        tl.store(bp, tl.load(bp) + brier)
        bins = tl.minimum((p * 10).to(tl.int32), 9)
        for b in tl.static_range(10):
            selected = valid & (bins == b)
            sums = tl.sum(tl.where(selected, p, 0).to(tl.float64), 0)
            labels = tl.sum(tl.where(selected, y, 0).to(tl.float64), 0)
            counts = tl.sum(selected.to(tl.int32), 0)
            hp = hist_ptr + ((j * 2 + mode) * 10 + b) * 3
            tl.store(hp, tl.load(hp) + sums)
            tl.store(hp + 1, tl.load(hp + 1) + labels)
            tl.store(hp + 2, tl.load(hp + 2) + counts)


@triton.jit(do_not_specialize=["n"])
def _publish_fused_kernel(
    probs_ptr,
    idx_ptr,
    raw_ptr,
    cal_ptr,
    bias_ptr,
    out_ptr,
    n,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, j = offsets // 7, offsets % 7
    mask = row < n
    idx = tl.load(idx_ptr + row, mask, other=0)
    raw = tl.load(probs_ptr + row * STRIDE + j, mask, other=0)
    bias = tl.load(bias_ptr + j)
    cal = tl.minimum(tl.maximum(raw - bias, 0), 1)
    tl.store(raw_ptr + idx * 7 + j, raw, mask)
    tl.store(cal_ptr + idx * 7 + j, cal, mask)
    tl.store(out_ptr + offsets, cal, mask)


@triton.jit(do_not_specialize=["n"])
def _publish_survival_kernel(
    probs_ptr,
    idx_ptr,
    raw_ptr,
    cal_ptr,
    bias_ptr,
    offset_ptr,
    out_ptr,
    n,
    SCALE: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < n
    idx = tl.load(idx_ptr + rows, mask, other=0)
    base_survival = tl.full((BLOCK,), 1.0, tl.float32)
    previous = tl.full((BLOCK,), 1.0, tl.float32)
    for j in tl.static_range(7):
        raw = tl.load(probs_ptr + rows * STRIDE + j, mask, other=0)
        cal = tl.minimum(tl.maximum(raw - tl.load(bias_ptr + j), 0), 1)
        base_survival *= cal
        clipped = tl.minimum(tl.maximum(base_survival, 1e-7), 1 - 1e-7)
        logit = tl.log(clipped / (1 - clipped))
        transformed = 1 / (1 + tl.exp(-(SCALE * logit + tl.load(offset_ptr + j))))
        transformed = tl.where(base_survival == 0, 0, transformed)
        transformed = tl.where(base_survival == 1, 1, transformed)
        corrected = tl.minimum(previous, transformed)
        conditional = tl.where(previous > 0, corrected / tl.maximum(previous, 1e-30), 0)
        conditional = tl.minimum(tl.maximum(conditional, 0), 1)
        tl.store(raw_ptr + idx * 7 + j, raw, mask)
        tl.store(cal_ptr + idx * 7 + j, cal, mask)
        tl.store(out_ptr + rows * 7 + j, conditional, mask)
        previous = corrected


def update_fused(input_batch, num_sampled):
    flags = BIAS
    if input_batch.has_prefill:
        flags = torch.as_tensor(~input_batch.is_prefilling_np, device=BIAS.device)
    _update_fused_kernel[(7,)](
        RAW_BY_STATE,
        CAL_BY_STATE,
        input_batch.idx_mapping,
        input_batch.cu_num_logits,
        num_sampled,
        flags,
        SUM_DELTA,
        SUM_CAL_DIFF,
        SUM_COUNT,
        BIAS,
        HISTOGRAM,
        BRIER_SUM,
        input_batch.num_reqs,
        LR=LR,
        ALL_DECODE=not input_batch.has_prefill,
        BLOCK=triton.next_power_of_2(RAW_BY_STATE.shape[0]),
        enable_fp_fusion=False,
    )


def publish_fused(confidence_probs, input_batch):
    n = input_batch.num_reqs
    if SURVIVAL_ENABLED:
        _publish_survival_kernel[(triton.cdiv(n, 32),)](
            confidence_probs,
            input_batch.idx_mapping,
            RAW_BY_STATE,
            CAL_BY_STATE,
            BIAS,
            SURVIVAL_OFFSET,
            CAL_PUBLISH,
            n,
            SCALE=SURVIVAL_CONFIG["scale"],
            STRIDE=confidence_probs.stride(0),
            BLOCK=32,
            enable_fp_fusion=False,
        )
        return CAL_PUBLISH[:n]
    _publish_fused_kernel[(triton.cdiv(n * 7, 256),)](
        confidence_probs,
        input_batch.idx_mapping,
        RAW_BY_STATE,
        CAL_BY_STATE,
        BIAS,
        CAL_PUBLISH,
        n,
        STRIDE=confidence_probs.stride(0),
        BLOCK=256,
        enable_fp_fusion=False,
    )
    return CAL_PUBLISH[:n]


@torch.inference_mode()
def reset_fused_metrics():
    HISTOGRAM.zero_()
    BRIER_SUM.zero_()


def summarize_fused():
    hist = HISTOGRAM.cpu().numpy()
    brier = BRIER_SUM.cpu().numpy()
    counts = hist[:, 0, :, 2].sum(1)
    total = int(counts.sum())
    positives = int(hist[:, 0, :, 1].sum())
    result = {
        "labels": total,
        "positive_labels": positives,
        "negative_labels": total - positives,
        "labels_per_position": counts.astype(int).tolist(),
        "bias": BIAS.cpu().tolist(),
        "cumulative_training_labels": SUM_COUNT.cpu().tolist(),
    }
    for mode, name in enumerate(("raw", "calibrated")):
        bins = hist[:, mode].sum(0)
        mean_errors = hist[:, mode, :, 0].sum(1) - hist[:, mode, :, 1].sum(1)
        result[name] = {
            "ece10": float(abs(bins[:, 0] - bins[:, 1]).sum() / max(total, 1)),
            "brier": float(brier[:, mode].sum() / max(total, 1)),
            "mean_probability": float(bins[:, 0].sum() / max(total, 1)),
            "mean_label": float(bins[:, 1].sum() / max(total, 1)),
            "position_mean_error": [
                float(x / c) if c else None
                for x, c in zip(mean_errors, counts, strict=True)
            ],
        }
    return result


@triton.jit(do_not_specialize=["num_reqs", "draft_budget"])
def _assign_floor_kernel(
    # [max_num_reqs, num_steps]
    confidence_probs_ptr,
    confidence_probs_stride,
    # [num_reqs]
    idx_mapping_ptr,
    # [num_reqs]
    capacities_ptr,
    # [max_num_reqs * num_steps]
    survival_ptr,
    num_reqs,
    draft_budget,
    MIN_DRAFTS: tl.constexpr,
    NUM_STEPS: tl.constexpr,
    BLOCK_REQS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Survival probabilities are non-negative, so their float bits order like
    # the values; ineligible slots store -1 to rank below every real draft.
    for start in range(0, num_reqs, BLOCK_REQS):
        reqs = start + tl.arange(0, BLOCK_REQS)
        mask = reqs < num_reqs
        req_state_idx = tl.load(idx_mapping_ptr + reqs, mask=mask, other=0)
        capacity = tl.load(capacities_ptr + reqs, mask=mask, other=0)
        survival = tl.full([BLOCK_REQS], 1.0, tl.float32)
        for step in tl.static_range(NUM_STEPS):
            prob = tl.load(
                confidence_probs_ptr + req_state_idx * confidence_probs_stride + step,
                mask=mask,
                other=0.0,
            )
            survival *= prob
            bits = tl.where(step < capacity, survival.to(tl.int32, bitcast=True), -1)
            bits = tl.where((step < MIN_DRAFTS) & (step < capacity), 0x7F800000, bits)
            tl.store(survival_ptr + reqs * NUM_STEPS + step, bits, mask=mask)
    tl.debug_barrier()

    # Binary search the largest threshold that still admits draft_budget slots.
    num_slots = num_reqs * NUM_STEPS
    lo = 0
    hi = 0x7F800000
    while lo < hi:
        mid = lo + (hi - lo + 1) // 2
        if (
            _count_survival_at_least(survival_ptr, num_slots, mid, BLOCK_SIZE)
            >= draft_budget
        ):
            lo = mid
        else:
            hi = mid - 1
    ties_left = draft_budget - _count_survival_at_least(
        survival_ptr, num_slots, lo + 1, BLOCK_SIZE
    )

    # Admit every slot above the threshold and hand out ties in request order.
    for start in range(0, num_reqs, BLOCK_REQS):
        reqs = start + tl.arange(0, BLOCK_REQS)
        mask = reqs < num_reqs
        num_above = tl.zeros([BLOCK_REQS], tl.int32)
        num_tied = tl.zeros([BLOCK_REQS], tl.int32)
        for step in tl.static_range(NUM_STEPS):
            bits = tl.load(survival_ptr + reqs * NUM_STEPS + step, mask=mask, other=-1)
            num_above += (bits > lo).to(tl.int32)
            num_tied += (bits == lo).to(tl.int32)
        tied_before = tl.cumsum(num_tied, axis=0) - num_tied
        num_taken = tl.minimum(num_tied, tl.maximum(ties_left - tied_before, 0))
        tl.store(capacities_ptr + reqs, num_above + num_taken, mask=mask)
        ties_left -= tl.sum(num_tied)


def assign_with_floor(
    confidence_probs, idx_mapping, capacities, draft_budget, survival, floor
):
    _assign_floor_kernel[(1,)](
        confidence_probs,
        confidence_probs.stride(0),
        idx_mapping,
        capacities,
        survival,
        idx_mapping.shape[0],
        draft_budget,
        MIN_DRAFTS=floor,
        NUM_STEPS=confidence_probs.shape[1],
        BLOCK_REQS=256,
        BLOCK_SIZE=1024,
    )


def _install_record_confidences_hook() -> None:
    orig = AdaptiveVerificationManager.record_confidences

    def record_confidences(self, confidence_probs, input_batch):
        if BIAS is None:
            return orig(self, confidence_probs, input_batch)
        num_reqs = input_batch.num_reqs
        ready_idx = self._stale_idx ^ 1
        with gpu_sync_allowed():
            self._copy_events[ready_idx].synchronize()
        if self._pending_resets:
            self._stale_confidences[ready_idx].np[self._pending_resets] = 1.0
            self._pending_resets.clear()
        self._stale_idx, write_idx = ready_idx, self._stale_idx

        raw = confidence_probs[:num_reqs]
        cal = torch.clamp(raw - BIAS, 0.0, 1.0) if LR > 0 else raw
        self._confidence_probs[input_batch.idx_mapping] = cal
        write_slot = self._stale_confidences[write_idx]
        if BUDGET_CONF == "raw":
            # Budget reads raw probabilities; the admission kernel above uses
            # the calibrated ones.
            write_slot.gpu[input_batch.idx_mapping] = raw
        else:
            write_slot.gpu.copy_(self._confidence_probs)

        current_stream = torch.cuda.current_stream(self.req_states.device)
        self._copy_stream.wait_stream(current_stream)
        with stream(self._copy_stream, current_stream):
            write_slot.copy_to_cpu()
            self._copy_events[write_idx].record()

    AdaptiveVerificationManager.record_confidences = record_confidences


def _install_capacity_hook() -> None:
    orig = AdaptiveVerificationManager.reallocate_drafts

    def reallocate_drafts(self, req_ids, idx_mapping):
        _ensure_state(idx_mapping.device, self.req_states.max_num_reqs)
        out = orig(self, req_ids, idx_mapping)
        n = len(req_ids)
        caps = self._batch_draft_capacity[:n]
        CAP_BY_STATE.index_copy_(0, idx_mapping[:n].long(), caps)
        return out

    AdaptiveVerificationManager.reallocate_drafts = reallocate_drafts


def update_calibration(input_batch, num_sampled):
    n = input_batch.num_reqs
    idx = input_batch.idx_mapping[:n].long()
    raw = RAW_BY_STATE.index_select(0, idx)
    cal = CAL_BY_STATE.index_select(0, idx)
    cap = CAP_BY_STATE.index_select(0, idx).float()
    acc = num_sampled[:n].float() - 1.0
    pos = torch.arange(7, dtype=torch.float32, device=raw.device).unsqueeze(0)
    decode = torch.as_tensor(
        ~input_batch.is_prefilling_np, device=raw.device
    ).unsqueeze(1)
    positive = (pos < acc.unsqueeze(1)) & (pos < cap.unsqueeze(1))
    negative = (pos == acc.unsqueeze(1)) & (acc.unsqueeze(1) < cap.unsqueeze(1))
    valid = (positive | negative) & (cap > 0).unsqueeze(1) & decode
    y = positive.to(torch.float32)
    vmask = valid.to(torch.float32)
    SUM_DELTA.add_(((raw - y) * vmask).to(torch.float64).sum(0))
    SUM_CAL_DIFF.add_(((cal - y) * vmask).to(torch.float64).sum(0))
    SUM_COUNT.add_(valid.to(torch.float64).sum(0))
    if LR > 0:
        cum = SUM_DELTA / SUM_COUNT.clamp(min=1)
        BIAS.add_(LR * (cum.to(torch.float32) - BIAS) * (SUM_COUNT > 0))
    return raw, cal, y, valid, cap, acc


def _install_propose_hook() -> None:
    orig = DSparkSpeculator.propose
    sig = inspect.signature(orig)

    def propose(self, *args, **kwargs):
        a = sig.bind(self, *args, **kwargs).arguments
        if (
            a.get("dummy_run")
            or a.get("is_profile")
            or not a.get("num_speculative_tokens")
        ):
            return orig(self, *args, **kwargs)
        ib = a["input_batch"]
        n = ib.num_reqs
        idx = ib.idx_mapping[:n].long()

        if BIAS is not None:
            update_calibration(ib, a["num_sampled"])

        out = orig(self, *args, **kwargs)

        if BIAS is not None:
            raw_new = self.draft_token_confidence_probs[:n]
            RAW_BY_STATE.index_copy_(0, idx, raw_new)
            cal_new = torch.clamp(raw_new - BIAS, 0.0, 1.0) if LR > 0 else raw_new
            CAL_BY_STATE.index_copy_(0, idx, cal_new)
        return out

    DSparkSpeculator.propose = propose


STEP_COUNT = {"total": 0, "decode": 0}


def _install_step_counter() -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    orig = GPUModelRunner.execute_model

    def execute_model(self, scheduler_output, *args, **kwargs):
        STEP_COUNT["total"] += 1
        if scheduler_output.scheduled_spec_decode_tokens:
            STEP_COUNT["decode"] += 1
        return orig(self, scheduler_output, *args, **kwargs)

    GPUModelRunner.execute_model = execute_model


def _run(llm, reqs, sp):
    STEP_COUNT["total"] = 0
    STEP_COUNT["decode"] = 0
    t0 = time.time()
    outs = llm.generate(reqs, sp, use_tqdm=False)
    dt = time.time() - t0
    batch_steps = STEP_COUNT["total"]
    decode_steps = STEP_COUNT["decode"]
    steps = accepted = drafted = verified = gen = trimmed = 0
    for o in outs:
        m = o.outputs[0].spec_decode_metrics
        steps += len(m.per_step_accepted)
        accepted += sum(m.per_step_accepted)
        drafted += sum(m.per_step_drafted)
        verified += sum(m.per_step_verified)
        trimmed += sum(v < d for v, d in zip(m.per_step_verified, m.per_step_drafted))
        gen += len(o.outputs[0].token_ids)
    return {
        "seconds": dt,
        "tokens_per_s": gen / dt,
        "generated_tokens": gen,
        "steps": steps,
        "accepted": accepted,
        "drafted": drafted,
        "verified": verified,
        "mean_acceptance_length": 1.0 + accepted / steps if steps else None,
        "draft_acceptance_rate": accepted / drafted if drafted else None,
        "verified_fraction": verified / drafted if drafted else None,
        "trimmed_req_steps": trimmed,
        "batch_steps": batch_steps,
        "decode_steps": decode_steps,
        "ms_per_batch_step": dt * 1000 / batch_steps if batch_steps else None,
        "ms_per_decode_step": dt * 1000 / decode_steps if decode_steps else None,
    }


def main():
    import argparse

    global LR, BUDGET_CONF
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--budget-conf", choices=["cal", "raw"], default="cal")
    ap.add_argument("--num-reqs", type=int, default=269)
    ap.add_argument("--max-seqs", type=int, default=272)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    LR = args.lr
    BUDGET_CONF = args.budget_conf

    with open(PROMPTS) as f:
        all_rows = [json.loads(line) for line in f]
    rows = [all_rows[i % len(all_rows)] for i in range(args.num_reqs)]
    reqs = [{"prompt_token_ids": r["prompt_token_ids"]} for r in rows]

    _install_record_confidences_hook()
    _install_capacity_hook()
    _install_propose_hook()
    llm = LLM(
        model=TARGET,
        max_model_len=4096,
        max_num_batched_tokens=8192,
        max_num_seqs=args.max_seqs,
        gpu_memory_utilization=0.9,
        kv_cache_dtype="fp8",
        per_request_spec_decode_metrics="detailed",
        speculative_config={
            "model": DRAFT,
            "method": "dspark",
            "num_speculative_tokens": 7,
            "enable_adaptive_verification": True,
        },
    )
    _install_step_counter()
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)

    print(f"lr={LR} budget_conf={BUDGET_CONF} requests={len(reqs)}", flush=True)
    warm = _run(llm, reqs, sp)
    print(
        "warmup:",
        json.dumps(
            {k: round(v, 3) if isinstance(v, float) else v for k, v in warm.items()}
        ),
        flush=True,
    )
    if SUM_DELTA is not None:
        with torch.inference_mode():
            SUM_DELTA.zero_()
            SUM_CAL_DIFF.zero_()
            SUM_COUNT.zero_()

    runs = []
    for i in range(args.repeat):
        r = _run(llm, reqs, sp)
        runs.append(r)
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
        "trimmed_req_steps",
        "batch_steps",
        "decode_steps",
        "ms_per_batch_step",
        "ms_per_decode_step",
    ]
    agg = {
        k: {
            "mean": float(np.mean([r[k] for r in runs])),
            "std": float(np.std([r[k] for r in runs])),
        }
        for k in keys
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

    bias = BIAS.cpu().tolist() if BIAS is not None else None
    sd = SUM_DELTA.cpu().tolist() if SUM_DELTA is not None else None
    scd = SUM_CAL_DIFF.cpu().tolist() if SUM_CAL_DIFF is not None else None
    sc = SUM_COUNT.cpu().tolist() if SUM_COUNT is not None else None
    means = (
        [(sd[j] / sc[j]) if sc[j] else None for j in range(7)]
        if sd is not None
        else None
    )
    cal_means = (
        [(scd[j] / sc[j]) if sc[j] else None for j in range(7)]
        if scd is not None
        else None
    )
    print("final bias:", [round(x, 4) for x in bias] if bias else None)
    print(
        "measured-phase mean(raw - y):",
        [round(x, 4) if x is not None else None for x in means] if means else None,
    )
    print(
        "measured-phase mean(cal - y):",
        [round(x, 4) if x is not None else None for x in cal_means]
        if cal_means
        else None,
    )

    with open(args.out, "w") as f:
        json.dump(
            {
                "lr": LR,
                "runs": runs,
                "aggregate": agg,
                "final_bias": bias,
                "mean_raw_minus_y": means,
                "mean_cal_minus_y": cal_means,
                "counts": sc,
            },
            f,
            indent=1,
        )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
