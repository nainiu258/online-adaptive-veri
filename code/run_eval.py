"""Run LongBench-v2 prompts through Qwen3-8B + DSpark.

Modes:
  baseline   -- DSpark speculative decoding, no adaptive verification.
  adaptive   -- same, with adaptive verification enabled so the DSpark
                confidence head produces per-position acceptance estimates.

Saves one JSONL row per prompt with per-request spec-decode metrics; in
adaptive mode it also saves the aligned per-step confidence-head outputs.
"""

import argparse
import inspect
import json
import os
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np
import torch
from vllm import LLM, SamplingParams

TARGET = "/data/hf_models/Qwen3-8B"
DRAFT = "/data/hf_models/dspark_qwen3_8b_block7"

RECORDS: list[dict] = []


def _install_capture() -> None:
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    orig = DSparkSpeculator.propose
    sig = inspect.signature(orig)

    def propose(self, *args, **kwargs):
        bound = sig.bind(self, *args, **kwargs).arguments
        out = orig(self, *args, **kwargs)
        if bound.get("dummy_run") or bound.get("is_profile"):
            return out
        ib = bound["input_batch"]
        n = ib.num_reqs
        RECORDS.append(
            {
                "num_reqs": n,
                "num_tokens": int(ib.num_tokens),
                "has_prefill": bool(ib.has_prefill),
                "num_draft": None
                if ib.num_draft_tokens_per_req is None
                else int(ib.num_draft_tokens_per_req[0]),
                "num_spec": bound.get("num_speculative_tokens"),
                "num_sampled": int(round(float(bound["num_sampled"][0]))),
                "num_rejected": int(round(float(bound["num_rejected"][0]))),
                "conf": self.draft_token_confidence_probs[0].float().cpu().tolist(),
                "draft_tokens": self.draft_tokens[0].cpu().tolist(),
            }
        )
        return out

    DSparkSpeculator.propose = propose


def _align(records: list[dict], m) -> tuple[list[dict], str | None]:
    """Pair each confidence row with the acceptance verdict it predicted."""
    dec = [r for r in records if not r["has_prefill"]]
    if not dec:
        return [], "no decode records"

    first_dec = next(i for i, r in enumerate(records) if not r["has_prefill"])
    initial = records[first_dec - 1] if first_dec > 0 else None
    if initial is None or initial["num_spec"] != m.num_spec_tokens:
        return [], "missing initial proposal after prefill"

    proposals = [initial] + dec
    recorded = list(m.per_step_accepted)
    sampled = [r["num_sampled"] - 1 for r in dec]
    if len(dec) < len(recorded):
        return [], f"fewer decode records ({len(dec)}) than verify steps ({len(recorded)})"

    note = None
    accepted = sampled[: len(recorded)]
    if accepted != recorded:
        # The final verify step is clamped to max_tokens, and the engine may
        # propose one extra unverified block after it; only the last entry can
        # legitimately differ.
        if accepted[:-1] == recorded[:-1]:
            note = (
                f"last step clamped: sampled={accepted[-1]} "
                f"recorded={recorded[-1]}"
            )
            accepted = recorded
        else:
            return [], (
                f"alignment mismatch: sampled-derived {accepted} vs "
                f"per_step_accepted {recorded}"
            )

    steps = []
    for i, (acc, drafted, verified) in enumerate(
        zip(recorded, m.per_step_drafted, m.per_step_verified)
    ):
        conf = proposals[i]["conf"]
        steps.append(
            {
                "conf": conf,
                "draft_tokens": proposals[i]["draft_tokens"],
                "accepted": int(acc),
                "drafted": int(drafted),
                "verified": int(verified),
            }
        )
    return steps, note


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "adaptive"], required=True)
    ap.add_argument("--prompts", default="/data/workspace/chenpengfei/dspark_longbench/data/prompts.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=40960)
    ap.add_argument("--gpu-util", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.prompts)]
    if args.limit:
        rows = rows[: args.limit]
    print(f"prompts: {len(rows)} mode={args.mode}", flush=True)

    if args.mode == "adaptive":
        _install_capture()

    llm = LLM(
        model=TARGET,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_model_len,
        max_num_seqs=1,
        gpu_memory_utilization=args.gpu_util,
        per_request_spec_decode_metrics="detailed",
        speculative_config={
            "model": DRAFT,
            "method": "dspark",
            "num_speculative_tokens": 7,
            "enable_adaptive_verification": args.mode == "adaptive",
        },
    )
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)

    out_f = open(args.out, "w")
    total_steps = total_accepted = total_drafted = 0
    total_pred_el = total_pred_n = 0.0
    for i, r in enumerate(rows):
        ids = r["prompt_token_ids"]
        RECORDS.clear()
        t0 = time.time()
        out = llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)[0]
        dt = time.time() - t0
        o = out.outputs[0]
        m = o.spec_decode_metrics
        assert m is not None, "spec decode metrics missing"

        n_steps = len(m.per_step_accepted)
        accepted = sum(m.per_step_accepted)
        drafted = sum(m.per_step_drafted)
        row = {
            "id": r["id"],
            "domain": r["domain"],
            "length": r["length"],
            "difficulty": r["difficulty"],
            "context_tokens": r["context_tokens"],
            "prompt_tokens": r["prompt_tokens"],
            "generated_tokens": len(o.token_ids),
            "finish_reason": o.finish_reason,
            "text": o.text[:300],
            "num_spec_tokens": m.num_spec_tokens,
            "num_steps": n_steps,
            "accepted": accepted,
            "drafted": drafted,
            "verified": int(sum(m.per_step_verified)),
            "mean_acceptance_length": 1.0 + accepted / n_steps if n_steps else None,
            "draft_acceptance_rate": accepted / drafted if drafted else None,
            "histogram": m.histogram,
            "per_step_accepted": m.per_step_accepted,
            "per_step_drafted": m.per_step_drafted,
            "per_step_verified": m.per_step_verified,
            "seconds": dt,
        }
        total_steps += n_steps
        total_accepted += accepted
        total_drafted += drafted

        if args.mode == "adaptive":
            steps, note = _align(RECORDS, m)
            row["num_records"] = len(RECORDS)
            row["align_note"] = note
            if steps:
                pred = [
                    1.0 + float(np.cumprod(np.asarray(s["conf"], dtype=np.float64)).sum())
                    for s in steps
                ]
                row["pred_mean_acceptance_length"] = float(np.mean(pred))
                row["steps"] = steps
                total_pred_el += float(np.sum(pred))
                total_pred_n += len(pred)
            else:
                row["pred_mean_acceptance_length"] = None
            if not steps:
                print(f"  !! {r['id']}: {note}", flush=True)
            elif note:
                print(f"  note {r['id']}: {note}", flush=True)

        out_f.write(json.dumps(row) + "\n")
        out_f.flush()
        print(
            f"[{i + 1}/{len(rows)}] {r['id']} ctx={r['context_tokens']} "
            f"steps={n_steps} acc={accepted} EL={row['mean_acceptance_length']:.3f}"
            + (
                f" predEL={row['pred_mean_acceptance_length']:.3f}"
                if row.get("pred_mean_acceptance_length") is not None
                else ""
            )
            + f" {dt:.1f}s",
            flush=True,
        )

    out_f.close()
    print("\n=== aggregate ===")
    print(f"steps={total_steps} accepted={total_accepted} drafted={total_drafted}")
    print(f"mean acceptance length = {1.0 + total_accepted / total_steps:.4f}")
    print(f"draft acceptance rate   = {total_accepted / total_drafted:.4f}")
    if total_pred_n:
        print(f"pred mean EL            = {total_pred_el / total_pred_n:.4f}")


if __name__ == "__main__":
    main()
