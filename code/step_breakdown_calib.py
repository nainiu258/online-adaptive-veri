"""Per-step/all-request breakdown with GPU online calibration enabled.

Same schema as step_tables.tsv, but `conf`/`survival`/`cond`/`exante`/`mconf`
are the calibrated values; raw_* columns keep the uncalibrated ones.
"""

import json
import os
from collections import defaultdict

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np
import torch
from vllm import LLM, SamplingParams
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.worker.gpu.async_utils import stream
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
)
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

TARGET = "/data/hf_models/Qwen3-8B"
DRAFT = "/data/hf_models/dspark_qwen3_8b_block7"
PROMPTS = "/data/workspace/chenpengfei/dspark_longbench/data/short_prompts.jsonl"
OUT_JSON = "/data/workspace/chenpengfei/dspark_longbench/results/step_breakdown_calib.json"

LR = 0.05
BIAS = None
RAW_BY_STATE = None
CAL_BY_STATE = None
CAP_BY_STATE = None
SUM_DELTA = None
SUM_CAL_DIFF = None
SUM_COUNT = None

STEPS = []
REQ_STEP = defaultdict(int)


def _ensure_state(device, max_reqs):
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


def _install_record_confidences_hook():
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
        cal = torch.clamp(raw - BIAS, 0.0, 1.0)
        self._confidence_probs[input_batch.idx_mapping] = cal
        write_slot = self._stale_confidences[write_idx]
        write_slot.gpu.copy_(self._confidence_probs)
        current_stream = torch.cuda.current_stream(self.req_states.device)
        self._copy_stream.wait_stream(current_stream)
        with stream(self._copy_stream, current_stream):
            write_slot.copy_to_cpu()
            self._copy_events[write_idx].record()

    AdaptiveVerificationManager.record_confidences = record_confidences


def _install_capacity_hook():
    orig = AdaptiveVerificationManager.reallocate_drafts

    def reallocate_drafts(self, req_ids, idx_mapping):
        _ensure_state(idx_mapping.device, self.req_states.max_num_reqs)
        out = orig(self, req_ids, idx_mapping)
        n = len(req_ids)
        CAP_BY_STATE.index_copy_(
            0, idx_mapping[:n].long(), self._batch_draft_capacity[:n]
        )
        return out

    AdaptiveVerificationManager.reallocate_drafts = reallocate_drafts


def _install_propose_hook():
    orig = DSparkSpeculator.propose
    import inspect

    sig = inspect.signature(orig)

    def propose(self, *args, **kwargs):
        a = sig.bind(self, *args, **kwargs).arguments
        if a.get("dummy_run") or a.get("is_profile") or not a.get(
            "num_speculative_tokens"
        ):
            return orig(self, *args, **kwargs)
        ib = a["input_batch"]
        n = ib.num_reqs
        idx = ib.idx_mapping[:n].long()

        if BIAS is not None:
            raw = RAW_BY_STATE.index_select(0, idx)
            cal = CAL_BY_STATE.index_select(0, idx)
            cap = CAP_BY_STATE.index_select(0, idx).float()
            acc = a["num_sampled"][:n].float() - 1.0
            pos = torch.arange(7, dtype=torch.float32, device=raw.device).unsqueeze(0)
            has_cap = cap > 0
            positive = pos < acc.unsqueeze(1)
            negative = (pos == acc.unsqueeze(1)) & (acc.unsqueeze(1) < cap.unsqueeze(1))
            valid = (positive | negative) & has_cap.unsqueeze(1)
            y = positive.to(torch.float32)
            vmask = valid.to(torch.float32)
            count = valid.to(torch.float64).sum(0)
            if SUM_DELTA is not None:
                SUM_DELTA.add_(((raw - y) * vmask).to(torch.float64).sum(0))
                SUM_CAL_DIFF.add_(((cal - y) * vmask).to(torch.float64).sum(0))
                SUM_COUNT.add_(count)
            if LR > 0:
                cum = SUM_DELTA / SUM_COUNT.clamp(min=1)
                upd = SUM_COUNT > 0
                BIAS[upd] += LR * (cum.to(torch.float32)[upd] - BIAS[upd])

        out = orig(self, *args, **kwargs)

        if BIAS is not None:
            raw_new = self.draft_token_confidence_probs[:n]
            RAW_BY_STATE.index_copy_(0, idx, raw_new)
            cal_new = torch.clamp(raw_new - BIAS, 0.0, 1.0) if LR > 0 else raw_new
            CAL_BY_STATE.index_copy_(0, idx, cal_new)
        return out

    DSparkSpeculator.propose = propose


def _install_step_capture():
    orig = AdaptiveVerificationManager.get_num_tokens

    def get_num_tokens(self, num_tokens_per_req, draft_tokens):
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
        out = orig(self, num_tokens_per_req, draft_tokens)
        _, _, budget = self._batch_budget

        cal = self._confidence_probs[slots].float().cpu().numpy()
        if RAW_BY_STATE is not None:
            raw = RAW_BY_STATE.index_select(
                0, torch.as_tensor(slots, device=RAW_BY_STATE.device)
            ).cpu().numpy()
        else:
            raw = cal
        cal_surv = np.cumprod(cal.astype(np.float64), axis=1)
        raw_surv = np.cumprod(raw.astype(np.float64), axis=1)

        # Replicate the calibrated admission to validate against the engine.
        ranking = []
        for i in range(len(req_ids)):
            for j in range(int(scheduled[i])):
                ranking.append((cal_surv[i, j], i, j))
        ranking.sort(key=lambda x: (-x[0], x[1], x[2]))
        admitted = np.zeros(len(req_ids), dtype=np.int32)
        for _, i, _ in ranking[:budget]:
            admitted[i] += 1

        entries = []
        for i, rid in enumerate(req_ids):
            if scheduled[i] == 0:
                continue
            step_idx = REQ_STEP[rid]
            REQ_STEP[rid] += 1
            entries.append(
                {
                    "req": rid,
                    "step_idx": step_idx,
                    "scheduled": int(scheduled[i]),
                    "admitted": int(admitted[i]),
                    "cal_conf": cal[i, : int(scheduled[i])].tolist(),
                    "raw_conf": raw[i, : int(scheduled[i])].tolist(),
                    "cal_survival": cal_surv[i, : int(scheduled[i])].tolist(),
                    "raw_survival": raw_surv[i, : int(scheduled[i])].tolist(),
                }
            )
        STEPS.append(
            {
                "call": len(STEPS),
                "num_reqs": len(req_ids),
                "budget": int(budget),
                "scheduled_total": int(scheduled.sum()),
                "entries": entries,
            }
        )
        return out

    AdaptiveVerificationManager.get_num_tokens = get_num_tokens


def _loss(conf, v):
    c = np.asarray(conf, dtype=np.float64)
    surv = np.cumprod(c)
    exante = float(surv[v:].sum())
    base = float(surv[v - 1]) if v > 0 else 1.0
    cond = float(surv[v:].sum() / base) if base > 0 else 0.0
    return exante, cond


def main():
    all_rows = [json.loads(line) for line in open(PROMPTS)]
    reqs = [{"prompt_token_ids": r["prompt_token_ids"]} for r in all_rows[:64]]

    _install_record_confidences_hook()
    _install_capacity_hook()
    _install_propose_hook()
    _install_step_capture()
    llm = LLM(
        model=TARGET,
        max_model_len=4096,
        max_num_batched_tokens=8192,
        max_num_seqs=64,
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
    sp = SamplingParams(temperature=0.0, max_tokens=200, ignore_eos=True)
    llm.generate(reqs, sp, use_tqdm=False)  # warm bias + prefix cache

    STEPS.clear()
    REQ_STEP.clear()
    outs = llm.generate(reqs, sp, use_tqdm=False)
    by_ext = {o.request_id: o for o in outs}

    mismatches = missing = 0
    for st in STEPS:
        for e in st["entries"]:
            o = by_ext.get(e["req"].split("-")[0])
            if o is None:
                missing += 1
                continue
            m = o.outputs[0].spec_decode_metrics
            k = e["step_idx"]
            if k >= len(m.per_step_verified):
                missing += 1
                continue
            e["verified"] = int(m.per_step_verified[k])
            e["accepted"] = int(m.per_step_accepted[k])
            if e["admitted"] != e["verified"]:
                mismatches += 1
            e["trimmed"] = e["scheduled"] - e["verified"]
            e["reached_cut"] = e["accepted"] == e["verified"]
            e["exp_exante"], e["exp_cond"] = _loss(
                e["cal_conf"], e["verified"]
            )
            e["raw_exp_exante"], e["raw_exp_cond"] = _loss(
                e["raw_conf"], e["verified"]
            )
            if not e["reached_cut"]:
                e["exp_cond"] = 0.0
                e["raw_exp_cond"] = 0.0
    print(
        f"steps={len(STEPS)} entries={sum(len(s['entries']) for s in STEPS)} "
        f"missing={missing} admitted-mismatch={mismatches}"
    )
    print("final bias:", [round(float(x), 4) for x in BIAS.cpu().tolist()])
    sd = SUM_DELTA.cpu().tolist()
    scd = SUM_CAL_DIFF.cpu().tolist()
    sc = SUM_COUNT.cpu().tolist()
    print("mean(raw-y):", [round(sd[j] / sc[j], 4) if sc[j] else None for j in range(7)])
    print("mean(cal-y):", [round(scd[j] / sc[j], 4) if sc[j] else None for j in range(7)])

    with open(OUT_JSON, "w") as f:
        json.dump({"steps": STEPS}, f)
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
