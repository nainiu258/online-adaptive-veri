"""Dump per-step, all-request adaptive-verification tables to files."""

import json

import numpy as np

SRC = "/data/workspace/chenpengfei/dspark_longbench/results/step_breakdown.json"
OUT_MD = "/data/workspace/chenpengfei/dspark_longbench/results/step_tables.md"
OUT_TSV = "/data/workspace/chenpengfei/dspark_longbench/results/step_tables.tsv"

# call, label
PICKS = [
    (3, "early steady state; largest ex-ante loss among full-batch steps"),
    (8, "full batch; high conditional loss (7.98)"),
    (20, "full batch; low conditional loss (0.37), only one request actually loses"),
    (28, "full batch; most requests reaching the cut (21)"),
    (35, "full batch; highest conditional loss among full-batch steps (8.04)"),
    (41, "near-tail; 61 requests, fully mapped, cond 5.27"),
    (59, "tail; 14 requests, budget equals scheduled drafts (no trimming)"),
]


def summary(ents):
    return {
        "reqs": len(ents),
        "sched": sum(e["scheduled"] for e in ents),
        "ver": sum(e["verified_engine"] for e in ents),
        "acc": sum(e["accepted"] for e in ents),
        "trim_reqs": sum(e["trimmed"] > 0 for e in ents),
        "reached": sum(e["reached_cut"] for e in ents),
        "cond": sum(e["exp_loss_cond"] for e in ents),
        "exante": sum(e["exp_loss_exante"] for e in ents),
    }


def main():
    steps = {s["call"]: s for s in json.load(open(SRC))["steps"]}
    md = [
        "# Adaptive verification: per-step, all-request breakdown",
        "",
        "64 concurrent requests, 200 generated tokens, fp8 KV, greedy.",
        "`ver`/`acc` come from the engine's per-step verified/accepted counters;",
        "`cond` is the expected accepted drafts lost to trimming conditional on",
        "all `ver` drafts being accepted; `exante` is the unconditional version",
        "(scheduler's prior). `mconf` is the mean of the 7 confidence-head outputs.",
        "",
        "## Selected steps",
        "",
        "| call | label | reqs | sched | budget | ver | acc | trim reqs | reach | cond | exante |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    tsv = [
        "call\treq\tsched\tver\tacc\ttrim\treach\tcond\texante\tmconf\tconf\tsurvival"
    ]

    for call, label in PICKS:
        st = steps[call]
        ents = sorted(
            [e for e in st["entries"] if "verified_engine" in e],
            key=lambda e: (-e["exp_loss_cond"], -e["trimmed"]),
        )
        sm = summary(ents)
        md.append(
            f"| {call} | {label} | {sm['reqs']} | {sm['sched']} | {st['budget']} "
            f"| {sm['ver']} | {sm['acc']} | {sm['trim_reqs']} | {sm['reached']} "
            f"| {sm['cond']:.3f} | {sm['exante']:.2f} |"
        )

    for call, label in PICKS:
        st = steps[call]
        ents = sorted(
            [e for e in st["entries"] if "verified_engine" in e],
            key=lambda e: (-e["exp_loss_cond"], -e["trimmed"], e["req"]),
        )
        sm = summary(ents)
        md += [
            "",
            f"## Step call={call} — {label}",
            "",
            f"- requests: {sm['reqs']}",
            f"- scheduled drafts: {sm['sched']}, global budget: {st['budget']} "
            f"({st['budget'] / max(1, sm['sched']):.1%})",
            f"- verified: {sm['ver']}, accepted: {sm['acc']}",
            f"- requests with trimming: {sm['trim_reqs']}, "
            f"requests with all verified accepted: {sm['reached']}",
            f"- conditional expected loss: {sm['cond']:.3f} drafts, "
            f"ex-ante expected loss: {sm['exante']:.3f} drafts",
            "",
            "| # | req | ver | acc | trim | reach | cond | exante | mconf |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for k, e in enumerate(ents):
            mconf = float(np.mean(e["conf"])) if e["conf"] else 0.0
            md.append(
                f"| {k} | {e['req'].split('-')[0]} | {e['verified_engine']} "
                f"| {e['accepted']} | {e['trimmed']} | {e['reached_cut']} "
                f"| {e['exp_loss_cond']:.3f} | {e['exp_loss_exante']:.3f} "
                f"| {mconf:.3f} |"
            )
            tsv.append(
                "\t".join(
                    [
                        str(call),
                        e["req"].split("-")[0],
                        str(e["scheduled"]),
                        str(e["verified_engine"]),
                        str(e["accepted"]),
                        str(e["trimmed"]),
                        str(e["reached_cut"]),
                        f"{e['exp_loss_cond']:.4f}",
                        f"{e['exp_loss_exante']:.4f}",
                        f"{mconf:.4f}",
                        ",".join(f"{c:.4f}" for c in e["conf"]),
                        ",".join(f"{c:.4f}" for c in e["survival"]),
                    ]
                )
            )

    with open(OUT_MD, "w") as f:
        f.write("\n".join(md) + "\n")
    with open(OUT_TSV, "w") as f:
        f.write("\n".join(tsv) + "\n")
    print(f"wrote {OUT_MD} ({len(md)} lines)")
    print(f"wrote {OUT_TSV} ({len(tsv)} rows)")
    print("\nselected-step summary:")
    for call, label in PICKS:
        st = steps[call]
        ents = [e for e in st["entries"] if "verified_engine" in e]
        sm = summary(ents)
        print(
            f"  call={call:<3} reqs={sm['reqs']:<3} sched={sm['sched']:<4} "
            f"budget={st['budget']:<4} acc={sm['acc']:<4} "
            f"trimN={sm['trim_reqs']:<3} reach={sm['reached']:<3} "
            f"cond={sm['cond']:.3f} exante={sm['exante']:.2f}  # {label}"
        )


if __name__ == "__main__":
    main()
