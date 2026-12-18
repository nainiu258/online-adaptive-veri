"""Dump calibrated per-step/all-request tables in the step_tables.tsv style."""

import json

import numpy as np

SRC = "/data/workspace/chenpengfei/dspark_longbench/results/step_breakdown_calib.json"
OUT_MD = "/data/workspace/chenpengfei/dspark_longbench/results/step_tables_calibrated.md"
OUT_TSV = "/data/workspace/chenpengfei/dspark_longbench/results/step_tables_calibrated.tsv"

PICKS = [
    (3, "early steady state"),
    (8, "full batch"),
    (20, "full batch; lowest conditional loss (0.22)"),
    (28, "full batch; 18 requests reach the cut"),
    (35, "full batch"),
    (41, "near-tail; 61/62 mapped"),
    (48, "tail; 43/47 mapped; highest conditional loss (13.66)"),
    (59, "tail; 14/17 mapped; budget above scheduled drafts (no trimming)"),
]


def summary(ents):
    return {
        "reqs": len(ents),
        "sched": sum(e["scheduled"] for e in ents),
        "ver": sum(e["verified"] for e in ents),
        "acc": sum(e["accepted"] for e in ents),
        "trim_reqs": sum(e["trimmed"] > 0 for e in ents),
        "reached": sum(e["reached_cut"] for e in ents),
        "cond": sum(e["exp_cond"] for e in ents),
        "exante": sum(e["exp_exante"] for e in ents),
        "raw_cond": sum(e["raw_exp_cond"] for e in ents),
        "raw_exante": sum(e["raw_exp_exante"] for e in ents),
    }


def main():
    steps = {s["call"]: s for s in json.load(open(SRC))["steps"]}
    md = [
        "# Calibrated adaptive verification: per-step, all-request breakdown",
        "",
        "64 concurrent requests, 200 generated tokens, fp8 KV, greedy.",
        "GPU online per-position calibration (lr=0.05), budget + admission both",
        "use calibrated confidences. `conf`/`survival`/`cond`/`exante`/`mconf`",
        "are calibrated; the TSV also carries raw_* columns.",
        "",
        "`ver`/`acc` are the engine's per-step verified/accepted counters;",
        "`cond` is the expected accepted drafts lost to trimming conditional on",
        "all `ver` drafts being accepted; `exante` is the unconditional version.",
        "",
        "## Selected steps",
        "",
        "| call | label | reqs | sched | budget | ver | acc | trim reqs | reach | cond | exante | raw cond |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    tsv = [
        "call\treq\tsched\tver\tacc\ttrim\treach\tcond\texante\tmconf"
        "\tconf\tsurvival\traw_conf\traw_survival\traw_cond\traw_exante"
    ]

    for call, label in PICKS:
        st = steps[call]
        ents = [e for e in st["entries"] if "verified" in e]
        sm = summary(ents)
        md.append(
            f"| {call} | {label} | {sm['reqs']} | {sm['sched']} | {st['budget']} "
            f"| {sm['ver']} | {sm['acc']} | {sm['trim_reqs']} | {sm['reached']} "
            f"| {sm['cond']:.3f} | {sm['exante']:.3f} | {sm['raw_cond']:.3f} |"
        )

    for call, label in PICKS:
        st = steps[call]
        ents = sorted(
            [e for e in st["entries"] if "verified" in e],
            key=lambda e: (-e["exp_cond"], -e["trimmed"], e["req"]),
        )
        sm = summary(ents)
        md += [
            "",
            f"## Step call={call} — {label}",
            "",
            f"- requests mapped: {sm['reqs']}/{st['num_reqs']}",
            f"- scheduled drafts: {sm['sched']}, global budget: {st['budget']} "
            f"({st['budget'] / max(1, sm['sched']):.1%})",
            f"- verified: {sm['ver']}, accepted: {sm['acc']}",
            f"- requests with trimming: {sm['trim_reqs']}, "
            f"requests with all verified accepted: {sm['reached']}",
            f"- calibrated conditional loss: {sm['cond']:.3f}, "
            f"ex-ante: {sm['exante']:.3f}",
            f"- raw (uncalibrated) conditional loss: {sm['raw_cond']:.3f}, "
            f"ex-ante: {sm['raw_exante']:.3f}",
            "",
            "| # | req | ver | acc | trim | reach | cond | exante | mconf |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for k, e in enumerate(ents):
            mconf = float(np.mean(e["cal_conf"])) if e["cal_conf"] else 0.0
            md.append(
                f"| {k} | {e['req'].split('-')[0]} | {e['verified']} "
                f"| {e['accepted']} | {e['trimmed']} | {e['reached_cut']} "
                f"| {e['exp_cond']:.3f} | {e['exp_exante']:.3f} | {mconf:.3f} |"
            )
            tsv.append(
                "\t".join(
                    [
                        str(call),
                        e["req"].split("-")[0],
                        str(e["scheduled"]),
                        str(e["verified"]),
                        str(e["accepted"]),
                        str(e["trimmed"]),
                        str(e["reached_cut"]),
                        f"{e['exp_cond']:.4f}",
                        f"{e['exp_exante']:.4f}",
                        f"{mconf:.4f}",
                        ",".join(f"{c:.4f}" for c in e["cal_conf"]),
                        ",".join(f"{c:.4f}" for c in e["cal_survival"]),
                        ",".join(f"{c:.4f}" for c in e["raw_conf"]),
                        ",".join(f"{c:.4f}" for c in e["raw_survival"]),
                        f"{e['raw_exp_cond']:.4f}",
                        f"{e['raw_exp_exante']:.4f}",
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
        ents = [e for e in st["entries"] if "verified" in e]
        sm = summary(ents)
        print(
            f"  call={call:<3} reqs={sm['reqs']:<3} sched={sm['sched']:<4} "
            f"budget={st['budget']:<4} acc={sm['acc']:<4} trimN={sm['trim_reqs']:<3} "
            f"reach={sm['reached']:<3} cond={sm['cond']:.3f} "
            f"(raw {sm['raw_cond']:.3f}) exante={sm['exante']:.2f}"
        )


if __name__ == "__main__":
    main()
