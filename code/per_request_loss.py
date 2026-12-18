"""Per-request quantification of drafts trimmed by adaptive verification.

For every request, aligns each step's confidence-head outputs with the verify
count chosen for that step, then estimates the expected number of accepted
drafts lost to trimming: sum over trimmed positions of the survival probability
cumprod(conf[0..i]).
"""

import inspect
import json
import os
import statistics
from collections import defaultdict

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np
from vllm import LLM, SamplingParams
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

TARGET = "/data/hf_models/Qwen3-8B"
DRAFT = "/data/hf_models/dspark_qwen3_8b_block7"
PROMPTS = "/data/workspace/chenpengfei/dspark_longbench/data/short_prompts.jsonl"
OUT = "/data/workspace/chenpengfei/dspark_longbench/results/per_request_loss.json"

CONF: dict[str, list[dict]] = defaultdict(list)


def _install_conf_capture() -> None:
    orig = DSparkSpeculator.propose
    sig = inspect.signature(orig)

    def propose(self, *args, **kwargs):
        a = sig.bind(self, *args, **kwargs).arguments
        out = orig(self, *args, **kwargs)
        if a.get("dummy_run") or a.get("is_profile"):
            return out
        num_spec = a.get("num_speculative_tokens")
        if not num_spec:
            return out
        ib = a["input_batch"]
        n = ib.num_reqs
        conf = self.draft_token_confidence_probs[:n].float().cpu().tolist()
        ns = a["num_sampled"][:n].float().cpu().tolist()
        pref = (
            ib.is_prefilling_np[:n].tolist()
            if ib.is_prefilling_np is not None
            else [False] * n
        )
        for i, rid in enumerate(ib.req_ids[:n]):
            CONF[rid].append(
                {
                    "pref": bool(pref[i]),
                    "conf": conf[i],
                    "num_sampled": ns[i],
                    "num_spec": int(num_spec),
                }
            )
        return out

    DSparkSpeculator.propose = propose


def _analyze(out) -> dict | None:
    m = out.outputs[0].spec_decode_metrics
    if m is None:
        return None
    # Engine request ids are "<external_id>-<8 random chars>".
    recs = next(
        (
            v
            for k, v in CONF.items()
            if k == out.request_id or k.startswith(out.request_id + "-")
        ),
        [],
    )
    dec = [i for i, r in enumerate(recs) if not r["pref"]]
    if not dec:
        return {"id": out.request_id, "error": "no decode records"}
    first_dec = dec[0]
    initial = recs[first_dec - 1] if first_dec > 0 else None
    proposals = ([initial] if initial is not None else []) + recs[first_dec:]
    steps = len(m.per_step_accepted)
    if len(proposals) < steps:
        return {
            "id": out.request_id,
            "error": f"only {len(proposals)} proposals for {steps} steps",
        }
    extra_proposals = len(proposals) - steps
    # Each decode record grades the proposal made one step earlier. The last
    # recorded proposal is unverified (and the final step may be clamped to
    # max_tokens), so only steps[:-1] must match exactly.
    dec_grades = [
        int(round(r.get("num_sampled", 0))) - 1 for r in recs[first_dec:][:steps]
    ]
    align_ok = dec_grades[:-1] == list(m.per_step_accepted)[:-1]
    proposals = proposals[:steps]

    exp_adm = exp_trim = exp_trim_cal = exp_cond_total = 0.0
    trimmed = admitted = drafted = verified = accepted = 0
    trim_steps = trim_steps_all_accepted = 0
    detail = []
    for i, (acc, d, v) in enumerate(
        zip(m.per_step_accepted, m.per_step_drafted, m.per_step_verified)
    ):
        conf = np.asarray(proposals[i]["conf"][:d], dtype=np.float64)
        surv = np.cumprod(conf)
        exp_adm += float(surv[:v].sum())
        exp_trim += float(surv[v:d].sum())
        # crude recalibration from the batch=1 calibration: -0.036 per position
        cal = np.cumprod(np.clip(conf - 0.036, 0.0, 1.0))
        exp_trim_cal += float(cal[v:d].sum())
        # Realized loss: only steps where every verified draft was accepted can
        # lose anything; condition on the observed accepted prefix.
        if v < d:
            trim_steps += 1
        if acc == v:
            if v < d:
                trim_steps_all_accepted += 1
            base = float(surv[v - 1]) if v > 0 else 1.0
            exp_cond = float(surv[v:].sum() / base) if base > 0 else 0.0
        else:
            exp_cond = 0.0
        exp_cond_total += exp_cond
        detail.append(
            {
                "step": i,
                "conf": conf.tolist(),
                "survival": surv.tolist(),
                "accepted": int(acc),
                "verified": int(v),
                "drafted": int(d),
                "exp_trim_exante": float(surv[v:d].sum()),
                "exp_trim_cond": exp_cond,
            }
        )
        admitted += v
        trimmed += max(0, d - v)
        drafted += d
        verified += v
        accepted += acc
    return {
        "id": out.request_id,
        "steps": steps,
        "extra_proposals": extra_proposals,
        "align_ok": align_ok,
        "drafted": drafted,
        "verified": verified,
        "trimmed": trimmed,
        "accepted": accepted,
        "expected_accepted_admitted": exp_adm,
        "expected_accepted_trimmed": exp_trim,
        "expected_accepted_trimmed_calibrated": exp_trim_cal,
        "realized_expected_trimmed": exp_cond_total,
        "trim_steps": trim_steps,
        "trim_steps_all_accepted": trim_steps_all_accepted,
        "acceptance_length": 1.0 + accepted / steps,
        "steps_detail": detail,
    }


def main():
    rows = [json.loads(line) for line in open(PROMPTS)][:64]
    reqs = [{"prompt_token_ids": r["prompt_token_ids"]} for r in rows]
    _install_conf_capture()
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
    CONF.clear()
    outs = llm.generate(reqs, sp, use_tqdm=False)

    per_req = [_analyze(o) for o in outs]
    ok = [r for r in per_req if r and "error" not in r]
    errs = [r for r in per_req if r and "error" in r]
    print(f"analyzed {len(ok)}/{len(per_req)} requests, errors={len(errs)}")
    for e in errs[:5]:
        print("  error:", e)
    if not ok:
        return
    extras = np.array([r["extra_proposals"] for r in ok])
    print(
        "alignment: proposals-steps distribution:",
        {int(k): int(v) for k, v in zip(*np.unique(extras, return_counts=True))},
    )
    print(
        "alignment: num_sampled-derived accepts match per_step_accepted: "
        f"{sum(r['align_ok'] for r in ok)}/{len(ok)}"
    )

    total_trim = sum(r["trimmed"] for r in ok)
    total_draft = sum(r["drafted"] for r in ok)
    total_exp_trim = sum(r["expected_accepted_trimmed"] for r in ok)
    total_exp_trim_cal = sum(r["expected_accepted_trimmed_calibrated"] for r in ok)
    total_exp_adm = sum(r["expected_accepted_admitted"] for r in ok)
    total_acc = sum(r["accepted"] for r in ok)
    total_steps = sum(r["steps"] for r in ok)
    print(
        f"\noverall: requests={len(ok)} steps={total_steps} "
        f"drafted={total_draft} trimmed={total_trim} "
        f"({total_trim / total_draft:.1%} of drafts)"
    )
    print(
        f"expected accepted drafts: admitted={total_exp_adm:.1f} "
        f"trimmed={total_exp_trim:.1f} "
        f"(calibrated {total_exp_trim_cal:.1f}); "
        f"trimmed share={total_exp_trim / (total_exp_adm + total_exp_trim):.2%}"
    )
    print(f"actual accepted drafts={total_acc}, EL={1 + total_acc / total_steps:.4f}")

    trims = np.array([r["trimmed"] for r in ok])
    exp_trims = np.array([r["expected_accepted_trimmed"] for r in ok])
    exp_trims_cal = np.array([r["expected_accepted_trimmed_calibrated"] for r in ok])
    exp_adms = np.array([r["expected_accepted_admitted"] for r in ok])
    accs = np.array([r["accepted"] for r in ok])
    els = np.array([r["acceptance_length"] for r in ok])
    print("\nper-request distribution:")
    for name, arr in [
        ("trimmed slots/request", trims),
        ("expected accepted trimmed/request", exp_trims),
        ("calibrated expected trimmed/request", exp_trims_cal),
        ("expected accepted admitted/request", exp_adms),
        ("actual accepted/request", accs),
        ("acceptance length/request", els),
    ]:
        print(
            f"  {name:<40} mean={arr.mean():7.2f} median={np.median(arr):7.2f} "
            f"min={arr.min():6.2f} max={arr.max():7.2f}"
        )
    print(
        f"  requests with zero trimmed slots: {int((trims == 0).sum())}/{len(trims)}"
    )
    print(
        "  corr(trimmed slots, expected admitted) = "
        f"{np.corrcoef(trims, exp_adms)[0, 1]:.3f}"
    )
    print(
        "  corr(expected trimmed, actual accepted) = "
        f"{np.corrcoef(exp_trims, accs)[0, 1]:.3f}"
    )
    print(
        "  head optimism: expected admitted vs actual accepted, "
        f"ratio={exp_adms.sum() / accs.sum():.3f}"
    )

    realized = np.array([r["realized_expected_trimmed"] for r in ok])
    trim_steps = np.array([r["trim_steps"] for r in ok])
    trim_steps_all = np.array([r["trim_steps_all_accepted"] for r in ok])
    print("\nrealized (conditional) trimming loss:")
    print(
        f"  total={realized.sum():.2f} per-req mean={realized.mean():.2f} "
        f"median={np.median(realized):.2f} min={realized.min():.2f} "
        f"max={realized.max():.2f}"
    )
    print(
        f"  trimmed steps={int(trim_steps.sum())}, of which every verified draft "
        f"was accepted={int(trim_steps_all.sum())} "
        f"({trim_steps_all.sum() / trim_steps.sum():.1%}); "
        f"the rest lose nothing to trimming"
    )
    print(f"  realized loss / actual accepted = {realized.sum() / accs.sum():.2%}")

    candidates = [
        (ri, s)
        for ri, r in enumerate(ok)
        for s in r["steps_detail"]
        if s["drafted"] > s["verified"] and s["accepted"] == s["verified"]
    ]
    candidates.sort(key=lambda x: x[1]["exp_trim_cond"])
    if candidates:
        ri, s = candidates[len(candidates) // 2]
        r = ok[ri]
        v, a, d = s["verified"], s["accepted"], s["drafted"]
        print(
            f"\nrepresentative step (request #{ri}, EL={r['acceptance_length']:.2f}, "
            f"step {s['step']}/{r['steps']}): drafted={d} verified={v} "
            f"accepted={a}"
        )
        print(
            f"  {'pos':<4}{'conf':>8}{'survival':>10}{'status':>13}"
            f"{'cond>=v':>10}{'exante_loss':>13}"
        )
        for j, c in enumerate(s["conf"]):
            status = "accepted" if j < a else ("verified/rej" if j < v else "TRIMMED")
            cond = float(np.prod(s["conf"][v : j + 1])) if j >= v else float("nan")
            exante = s["survival"][j] if j >= v else 0.0
            print(
                f"  {j:<4}{c:>8.3f}{s['survival'][j]:>10.3f}{status:>13}"
                + (
                    f"{cond:>10.3f}{exante:>13.3f}"
                    if j >= v
                    else f"{'-':>10}{'-':>13}"
                )
            )
        print(
            f"  step expected trimmed-accepted: ex-ante={s['exp_trim_exante']:.3f}, "
            f"conditional on all {v} verified accepted={s['exp_trim_cond']:.3f}"
        )

        free = [
            (ri2, s2)
            for ri2, r2 in enumerate(ok)
            for s2 in r2["steps_detail"]
            if s2["drafted"] > s2["verified"] and s2["accepted"] < s2["verified"]
        ]
        if free:
            ri2, s2 = free[len(free) // 2]
            r2 = ok[ri2]
            print(
                f"\ncontrast step (request #{ri2}, step {s2['step']}): "
                f"drafted={s2['drafted']} verified={s2['verified']} "
                f"accepted={s2['accepted']} -> rejection at position "
                f"{s2['accepted']} happens before the cut at {s2['verified']}, "
                "so trimming cost 0 this step"
            )
            print(
                f"  ex-ante expected trimmed-accepted={s2['exp_trim_exante']:.3f}, "
                f"realized={s2['exp_trim_cond']:.3f}"
            )

    print("\nper-request table (sorted by expected trimmed accepted, desc):")
    print(
        f"  {'#':<4}{'steps':>7}{'trimmed':>9}{'exp_trim':>10}{'cal_trim':>10}"
        f"{'exp_adm':>10}{'actual':>8}{'EL':>7}"
    )
    for j, r in enumerate(
        sorted(ok, key=lambda x: -x["expected_accepted_trimmed"])[:15]
    ):
        print(
            f"  {j:<4}{r['steps']:>7}{r['trimmed']:>9}"
            f"{r['expected_accepted_trimmed']:>10.2f}"
            f"{r['expected_accepted_trimmed_calibrated']:>10.2f}"
            f"{r['expected_accepted_admitted']:>10.1f}"
            f"{r['accepted']:>8}{r['acceptance_length']:>7.2f}"
        )
    print("  ...")
    for j, r in enumerate(
        sorted(ok, key=lambda x: -x["expected_accepted_trimmed"])[-5:], start=len(ok) - 5
    ):
        print(
            f"  {j:<4}{r['steps']:>7}{r['trimmed']:>9}"
            f"{r['expected_accepted_trimmed']:>10.2f}"
            f"{r['expected_accepted_trimmed_calibrated']:>10.2f}"
            f"{r['expected_accepted_admitted']:>10.1f}"
            f"{r['accepted']:>8}{r['acceptance_length']:>7.2f}"
        )

    with open(OUT, "w") as f:
        json.dump(
            {
                "requests": per_req,
                "summary": {
                    "num_requests": len(ok),
                    "total_steps": total_steps,
                    "total_drafted": total_draft,
                    "total_trimmed": total_trim,
                    "total_expected_accepted_admitted": total_exp_adm,
                    "total_expected_accepted_trimmed": total_exp_trim,
                    "total_expected_accepted_trimmed_calibrated": total_exp_trim_cal,
                    "total_actual_accepted": total_acc,
                },
            },
            f,
            indent=2,
        )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
