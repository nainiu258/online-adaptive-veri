"""Dump one adaptive-verification engine step, all requests in the batch.

Hooks the scheduler's draft-budget selection so every engine step records:
  - global draft budget vs total scheduled drafts
  - per request: per-position confidences, survival probabilities, scheduled
    drafts, admitted (verified) drafts
Then joins with the per-request per-step accepted counts from the engine.
"""

import json
import os
from collections import defaultdict

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np
from vllm import LLM, SamplingParams
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
)

TARGET = "/data/hf_models/Qwen3-8B"
DRAFT = "/data/hf_models/dspark_qwen3_8b_block7"
PROMPTS = "/data/workspace/chenpengfei/dspark_longbench/data/short_prompts.jsonl"
OUT = "/data/workspace/chenpengfei/dspark_longbench/results/step_breakdown.json"

STEPS: list[dict] = []
REQ_STEP: dict[str, int] = defaultdict(int)


def _install_capture() -> None:
    orig = AdaptiveVerificationManager.get_num_tokens

    def get_num_tokens(self, num_tokens_per_req, draft_tokens):
        out = orig(self, num_tokens_per_req, draft_tokens)
        req_ids = list(num_tokens_per_req)
        scheduled = np.fromiter(
            (len(draft_tokens.get(r, ())) for r in req_ids),
            dtype=np.int32,
            count=len(req_ids),
        )
        _, _, budget = self._batch_budget
        slots = np.fromiter(
            map(self.req_states.req_id_to_index.__getitem__, req_ids),
            dtype=np.int32,
            count=len(req_ids),
        )
        # The GPU-side admission kernel ranks with the current confidences;
        # the budget itself was chosen from the CPU-side stale copy.
        conf = self._confidence_probs[slots].float().cpu().numpy()
        survival = np.cumprod(conf.astype(np.float64), axis=1)

        # Replicate the global top-budget admission (prefix per request).
        ranking = []
        for i in range(len(req_ids)):
            for j in range(int(scheduled[i])):
                ranking.append((survival[i, j], i, j))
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
                    "conf": conf[i, : int(scheduled[i])].tolist(),
                    "survival": survival[i, : int(scheduled[i])].tolist(),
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
    rows = [json.loads(line) for line in open(PROMPTS)][:64]
    reqs = [{"prompt_token_ids": r["prompt_token_ids"]} for r in rows]
    _install_capture()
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
    llm.generate(reqs, sp, use_tqdm=False)  # warm prefix cache

    STEPS.clear()
    REQ_STEP.clear()
    outs = llm.generate(reqs, sp, use_tqdm=False)
    by_ext = {o.request_id: o for o in outs}

    # Validate per-request admitted counts and attach accepted counts.
    mismatches = missing = 0
    for st in STEPS:
        for e in st["entries"]:
            ext = e["req"].split("-")[0]
            o = by_ext.get(ext)
            if o is None:
                missing += 1
                continue
            m = o.outputs[0].spec_decode_metrics
            k = e["step_idx"]
            if k >= len(m.per_step_verified):
                missing += 1
                continue
            if e["admitted"] != m.per_step_verified[k]:
                mismatches += 1
            e["accepted"] = int(m.per_step_accepted[k])
            e["verified_engine"] = int(m.per_step_verified[k])
            e["trimmed"] = e["scheduled"] - e["verified_engine"]
            e["reached_cut"] = e["accepted"] == e["verified_engine"]
            ex, cond = _loss(e["conf"], e["verified_engine"])
            e["exp_loss_exante"] = ex
            e["exp_loss_cond"] = cond if e["reached_cut"] else 0.0
    print(
        f"steps={len(STEPS)} entries={sum(len(s['entries']) for s in STEPS)} "
        f"missing={missing} admitted-mismatch={mismatches}"
    )

    # Pick a full-batch binding step near the median budget ratio.
    cands = [
        s
        for s in STEPS
        if s["num_reqs"] == 64 and s["scheduled_total"] > s["budget"] and s["entries"]
    ]
    cands.sort(key=lambda s: s["budget"] / s["scheduled_total"])
    st = cands[len(cands) // 2]
    ents = sorted(st["entries"], key=lambda e: (-e["exp_loss_cond"], -e["trimmed"]))
    tot_sched = sum(e["scheduled"] for e in ents)
    tot_ver = sum(e["verified_engine"] for e in ents)
    tot_acc = sum(e["accepted"] for e in ents)
    reached = sum(e["reached_cut"] for e in ents)
    trimmed_reqs = sum(e["trimmed"] > 0 for e in ents)
    print(
        f"\nchosen step call={st['call']} reqs={st['num_reqs']} "
        f"scheduled={st['scheduled_total']} budget={st['budget']} "
        f"({st['budget'] / st['scheduled_total']:.1%}) "
        f"verified={tot_ver} accepted={tot_acc} "
        f"requests_trimmed={trimmed_reqs} requests_reached_cut={reached}"
    )
    print(
        f"sum conditional loss={sum(e['exp_loss_cond'] for e in ents):.3f}, "
        f"sum ex-ante loss={sum(e['exp_loss_exante'] for e in ents):.3f}"
    )

    print(
        f"\n{'#':<4}{'req':<12}{'sched':>6}{'ver':>5}{'acc':>5}{'trim':>6}"
        f"{'reached':>8}{'cond_loss':>10}{'exante':>8}{'mean_conf':>11}"
    )
    for k, e in enumerate(ents):
        mean_conf = float(np.mean(e["conf"])) if e["conf"] else 0.0
        print(
            f"{k:<4}{e['req'].split('-')[0]:<12}{e['scheduled']:>6}"
            f"{e['verified_engine']:>5}{e['accepted']:>5}{e['trimmed']:>6}"
            f"{str(e['reached_cut']):>8}{e['exp_loss_cond']:>10.3f}"
            f"{e['exp_loss_exante']:>8.3f}{mean_conf:>11.3f}"
        )

    print("\nselected request confidences (top 3 conditional loss / 2 zero loss):")
    show = ents[:3] + [e for e in ents if e["trimmed"] == 0][:2]
    for e in show:
        v = e["verified_engine"]
        print(
            f"  req {e['req'].split('-')[0]} v={v} a={e['accepted']} "
            f"trim={e['trimmed']} cond_loss={e['exp_loss_cond']:.3f}"
        )
        print(f"    conf    : {[round(c, 3) for c in e['conf']]}")
        print(f"    survival: {[round(c, 3) for c in e['survival']]}")

    with open(OUT, "w") as f:
        json.dump({"steps": STEPS}, f, indent=1)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
