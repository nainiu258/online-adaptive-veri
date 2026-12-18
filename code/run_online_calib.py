"""Online per-position calibration of the DSpark confidence head.

Each decode step, the target's verification verdicts (accepted count per
request) are used to update a per-position bias b[j]:

    b[j] <- b[j] + lr * ((c[j] - y) - b[j])

and the confidence fed to adaptive verification becomes clip(c[j] - b[j]).
This is an EMA estimate of the per-position optimism (conf - empirical accept).

Run with --lr 0 for the uncalibrated control.
"""

import inspect
import json
import os
import time
from collections import defaultdict

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np
import torch
from vllm import LLM, SamplingParams
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
)
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

TARGET = "/data/hf_models/Qwen3-8B"
DRAFT = "/data/hf_models/dspark_qwen3_8b_block7"
PROMPTS = "/data/workspace/chenpengfei/dspark_longbench/data/short_prompts.jsonl"

BIAS = np.zeros(7, dtype=np.float64)
RAW: dict[str, list[float]] = {}
CAL: dict[str, list[float]] = {}
LAST_ADMITTED: dict[str, int] = {}
LABELS: list[list[tuple[float, float, float]]] = [[] for _ in range(7)]
BUDGETS: list[dict] = []
LR = 0.02
BUDGET_CONF = "cal"


def _install_budget_capture() -> None:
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
        # The original budget selection reads the CPU-side stale confidences.
        # For BUDGET_CONF=raw, temporarily swap in the uncalibrated rows so the
        # budget is chosen from raw probabilities; the GPU admission kernel
        # below still ranks with the calibrated `_confidence_probs`.
        if BUDGET_CONF == "raw":
            buf = self._stale_confidences[self._stale_idx]
            saved = buf.np[slots].copy()
            raw_mat = np.array(
                [
                    RAW.get(
                        rid, saved[i, : self.num_speculative_steps].tolist()
                    )[: self.num_speculative_steps]
                    for i, rid in enumerate(req_ids)
                ],
                dtype=saved.dtype,
            )
            buf.np[slots] = raw_mat
            try:
                out = orig(self, num_tokens_per_req, draft_tokens)
            finally:
                buf.np[slots] = saved
        else:
            out = orig(self, num_tokens_per_req, draft_tokens)
        _, _, budget = self._batch_budget

        conf = self._confidence_probs[slots].float().cpu().numpy()
        survival = np.cumprod(conf.astype(np.float64), axis=1)
        ranking = []
        for i in range(len(req_ids)):
            for j in range(int(scheduled[i])):
                ranking.append((survival[i, j], i, j))
        ranking.sort(key=lambda x: (-x[0], x[1], x[2]))
        admitted = np.zeros(len(req_ids), dtype=np.int32)
        for _, i, _ in ranking[:budget]:
            admitted[i] += 1
        for i, rid in enumerate(req_ids):
            if scheduled[i] > 0:
                LAST_ADMITTED[rid] = int(admitted[i])
            else:
                LAST_ADMITTED.pop(rid, None)
        BUDGETS.append(
            {
                "num_reqs": len(req_ids),
                "scheduled": int(scheduled.sum()),
                "budget": int(budget),
                "admitted": int(admitted.sum()),
            }
        )
        return out

    AdaptiveVerificationManager.get_num_tokens = get_num_tokens


def _install_speculator_calibration() -> None:
    orig = DSparkSpeculator.propose
    sig = inspect.signature(orig)
    device_bias: torch.Tensor | None = None

    def propose(self, *args, **kwargs):
        nonlocal device_bias
        a = sig.bind(self, *args, **kwargs).arguments
        if a.get("dummy_run") or a.get("is_profile"):
            return orig(self, *args, **kwargs)
        num_spec = a.get("num_speculative_tokens")
        if not num_spec:
            return orig(self, *args, **kwargs)
        ib = a["input_batch"]
        n = ib.num_reqs
        ns = a["num_sampled"][:n].float().cpu().tolist()

        # Learn from the verdicts on the proposals made last step.
        for i, rid in enumerate(ib.req_ids[:n]):
            raw = RAW.get(rid)
            cal = CAL.get(rid)
            v = LAST_ADMITTED.get(rid, 0)
            if raw is None or v <= 0:
                continue
            acc = int(round(ns[i])) - 1
            for j in range(min(v, len(raw))):
                if j < acc:
                    y = 1.0
                elif j == acc:
                    y = 0.0
                else:
                    break
                LABELS[j].append((raw[j], cal[j], y))
                if LR > 0:
                    BIAS[j] = np.clip(
                        BIAS[j] + LR * ((raw[j] - y) - BIAS[j]), -0.5, 0.5
                    )

        out = orig(self, *args, **kwargs)

        conf = self.draft_token_confidence_probs[:n].float().cpu().tolist()
        for i, rid in enumerate(ib.req_ids[:n]):
            raw = conf[i]
            RAW[rid] = raw
            CAL[rid] = [float(np.clip(c - b, 0.0, 1.0)) for c, b in zip(raw, BIAS)]
        if LR > 0:
            if device_bias is None:
                device_bias = torch.zeros(
                    7, dtype=torch.float32, device=self.draft_token_confidence_probs.device
                )
            device_bias.copy_(torch.from_numpy(BIAS).float())
            self.draft_token_confidence_probs[:n].sub_(device_bias).clamp_(0.0, 1.0)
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
        trimmed += sum(
            v < d for v, d in zip(m.per_step_verified, m.per_step_drafted)
        )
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


def _calib_stats():
    print("\nper-position calibration from observed verdicts:")
    print(
        f"  {'pos':<4}{'n':>7}{'raw_conf':>10}{'cal_conf':>10}"
        f"{'empirical':>11}{'raw_gap':>9}{'cal_gap':>9}"
        f"{'raw_brier':>11}{'cal_brier':>11}"
    )
    raw_all, cal_all, y_all = [], [], []
    for j, rows in enumerate(LABELS):
        if not rows:
            continue
        r = np.array([x[0] for x in rows])
        c = np.array([x[1] for x in rows])
        y = np.array([x[2] for x in rows])
        raw_all.append(r)
        cal_all.append(c)
        y_all.append(y)
        print(
            f"  {j:<4}{len(rows):>7}{r.mean():>10.3f}{c.mean():>10.3f}"
            f"{y.mean():>11.3f}{r.mean() - y.mean():>+9.3f}"
            f"{c.mean() - y.mean():>+9.3f}"
            f"{np.mean((r - y) ** 2):>11.4f}{np.mean((c - y) ** 2):>11.4f}"
        )
    if raw_all:
        r = np.concatenate(raw_all)
        c = np.concatenate(cal_all)
        y = np.concatenate(y_all)
        print(
            f"  {'all':<4}{len(r):>7}{r.mean():>10.3f}{c.mean():>10.3f}"
            f"{y.mean():>11.3f}{r.mean() - y.mean():>+9.3f}"
            f"{c.mean() - y.mean():>+9.3f}"
            f"{np.mean((r - y) ** 2):>11.4f}{np.mean((c - y) ** 2):>11.4f}"
        )
        for name, arr in (("raw", r), ("cal", c)):
            bins = np.linspace(0, 1, 11)
            idx = np.clip(np.digitize(arr, bins) - 1, 0, 9)
            ece = 0.0
            for b in range(10):
                m = idx == b
                if m.any():
                    ece += m.mean() * abs(arr[m].mean() - y[m].mean())
            print(f"  ECE({name}) = {ece:.4f}")


def main():
    import argparse

    global LR, BUDGET_CONF
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--budget-conf", choices=["cal", "raw"], default="cal")
    ap.add_argument("--num-reqs", type=int, default=64)
    ap.add_argument("--max-seqs", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    LR = args.lr
    BUDGET_CONF = args.budget_conf

    all_rows = [json.loads(line) for line in open(PROMPTS)]
    rows = [all_rows[i % len(all_rows)] for i in range(args.num_reqs)]
    reqs = [{"prompt_token_ids": r["prompt_token_ids"]} for r in rows]
    _install_budget_capture()
    _install_speculator_calibration()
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
    print("warmup:", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in warm.items()}), flush=True)
    # Measure calibration stats on the post-warmup (converged) phase.
    for rows_ in LABELS:
        rows_.clear()
    BUDGETS.clear()

    runs = []
    for i in range(args.repeat):
        r = _run(llm, reqs, sp)
        runs.append(r)
        print(f"run{i}:", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}), flush=True)

    keys = ["seconds", "tokens_per_s", "mean_acceptance_length",
            "draft_acceptance_rate", "verified_fraction", "trimmed_req_steps",
            "batch_steps", "decode_steps", "ms_per_batch_step", "ms_per_decode_step"]
    agg = {
        k: {
            "mean": float(np.mean([r[k] for r in runs])),
            "std": float(np.std([r[k] for r in runs])),
        }
        for k in keys
    }
    print("aggregate:", json.dumps({k: {"mean": round(v["mean"], 4), "std": round(v["std"], 4)} for k, v in agg.items()}), flush=True)
    print("final bias:", [round(float(b), 4) for b in BIAS])

    import collections

    if BUDGETS:
        active = [b for b in BUDGETS if b["scheduled"] > 0]
        print(
            "budget:",
            json.dumps(
                {
                    "calls": len(BUDGETS),
                    "mean_scheduled": float(np.mean([b["scheduled"] for b in active])),
                    "mean_budget": float(np.mean([b["budget"] for b in active])),
                    "verified_over_drafted": float(
                        sum(b["admitted"] for b in active)
                        / max(1, sum(b["scheduled"] for b in active))
                    ),
                }
            ),
        )

    _calib_stats()

    with open(args.out, "w") as f:
        json.dump(
            {
                "lr": LR,
                "budget_conf": BUDGET_CONF,
                "runs": runs,
                "aggregate": agg,
                "final_bias": BIAS.tolist(),
                "budget": BUDGETS,
                "calibration": [
                    {
                        "pos": j,
                        "n": len(rows),
                        "raw_mean": float(np.mean([x[0] for x in rows])) if rows else None,
                        "cal_mean": float(np.mean([x[1] for x in rows])) if rows else None,
                        "empirical": float(np.mean([x[2] for x in rows])) if rows else None,
                    }
                    for j, rows in enumerate(LABELS)
                ],
            },
            f,
            indent=1,
        )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
