"""Analyze acceptance length and DSpark confidence-head calibration."""

import json
import math

import numpy as np

BASE = "/data/workspace/chenpengfei/dspark_longbench/results/results_baseline.jsonl"
ADAPT = "/data/workspace/chenpengfei/dspark_longbench/results/results_adaptive.jsonl"


def load(path):
    return [json.loads(line) for line in open(path)]


def el(row):
    s = row["per_step_accepted"]
    return 1.0 + sum(s) / len(s)


def summarize(rows, name):
    steps = sum(len(r["per_step_accepted"]) for r in rows)
    acc = sum(sum(r["per_step_accepted"]) for r in rows)
    drafted = sum(sum(r["per_step_drafted"]) for r in rows)
    els = np.array([el(r) for r in rows])
    hist = np.zeros(8, dtype=np.int64)
    for r in rows:
        hist += np.array(r["histogram"])
    print(f"\n=== {name} ===")
    print(f"prompts={len(rows)} steps={steps} accepted={acc} drafted={drafted}")
    print(f"weighted mean acceptance length = {1 + acc / steps:.4f}")
    print(f"draft acceptance rate           = {acc / drafted:.4f}")
    print(
        f"per-prompt EL: mean={els.mean():.3f} median={np.median(els):.3f} "
        f"min={els.min():.3f} max={els.max():.3f} std={els.std():.3f}"
    )
    print(
        "accepted-per-step histogram (0..7):",
        hist.tolist(),
        " shares:",
        [round(x / hist.sum(), 3) for x in hist],
    )
    # domain breakdown
    doms = sorted({r["domain"] for r in rows})
    print("by domain:")
    for d in doms:
        sub = [r for r in rows if r["domain"] == d]
        s = sum(len(r["per_step_accepted"]) for r in sub)
        a = sum(sum(r["per_step_accepted"]) for r in sub)
        print(
            f"  {d:<36} n={len(sub):<3} steps={s:<5} "
            f"EL={1 + a / s:.3f} prompt-mean={np.mean([el(r) for r in sub]):.3f}"
        )


def per_position(rows):
    confs = [[] for _ in range(8)]
    for r in rows:
        for st in r.get("steps", []):
            a, v = st["accepted"], min(st["verified"], len(st["conf"]))
            for j in range(v):
                if j < a:
                    confs[j].append((st["conf"][j], 1))
                elif j == a:
                    confs[j].append((st["conf"][j], 0))
    print("\nper-position calibration (conditional acceptance):")
    print(
        f"  {'pos':<4}{'n':>7}{'mean_conf':>11}{'emp_rate':>10}{'gap':>8}{'brier':>8}"
    )
    total_brier = []
    for j, pairs in enumerate(confs):
        if not pairs:
            continue
        c = np.array([p[0] for p in pairs])
        y = np.array([p[1] for p in pairs])
        brier = np.mean((c - y) ** 2)
        total_brier.extend((c - y) ** 2)
        print(
            f"  {j:<4}{len(pairs):>7}{c.mean():>11.3f}{y.mean():>10.3f}"
            f"{c.mean() - y.mean():>+8.3f}{brier:>8.4f}"
        )
    print(f"  overall Brier = {np.mean(total_brier):.4f}")
    return confs


def ece(pairs, nbins=10):
    c = np.array([p[0] for p in pairs])
    y = np.array([p[1] for p in pairs])
    bins = np.linspace(0, 1, nbins + 1)
    idx = np.clip(np.digitize(c, bins) - 1, 0, nbins - 1)
    e = 0.0
    rows = []
    for b in range(nbins):
        m = idx == b
        if not m.any():
            continue
        cm, ym, n = c[m].mean(), y[m].mean(), int(m.sum())
        e += n / len(c) * abs(cm - ym)
        rows.append((bins[b], bins[b + 1], n, cm, ym))
    return e, rows


def calibration(rows):
    pairs = []
    for r in rows:
        for st in r.get("steps", []):
            a, v = st["accepted"], min(st["verified"], len(st["conf"]))
            for j in range(v):
                if j < a:
                    pairs.append((st["conf"][j], 1))
                elif j == a:
                    pairs.append((st["conf"][j], 0))
    confs = np.array([p[0] for p in pairs])
    ys = np.array([p[1] for p in pairs])
    print("\n=== confidence-head calibration (all positions) ===")
    print(
        f"n={len(pairs)} mean_conf={confs.mean():.4f} emp_accept={ys.mean():.4f} "
        f"bias={confs.mean() - ys.mean():+.4f}"
    )
    logloss = -np.mean(
        ys * np.log(np.clip(confs, 1e-6, 1))
        + (1 - ys) * np.log(np.clip(1 - confs, 1e-6, 1))
    )
    print(f"Brier={np.mean((confs - ys) ** 2):.4f} logloss={logloss:.4f}")
    e, bins = ece(pairs)
    print(f"ECE(10 bins)={e:.4f}")
    print(f"  {'bin':<14}{'n':>7}{'mean_conf':>11}{'emp_rate':>10}")
    for lo, hi, n, cm, ym in bins:
        print(f"  [{lo:.1f},{hi:.1f}){'':<4}{n:>7}{cm:>11.3f}{ym:>10.3f}")
    print(
        f"confidence percentiles: "
        f"p1={np.percentile(confs, 1):.3f} p10={np.percentile(confs, 10):.3f} "
        f"p50={np.percentile(confs, 50):.3f} p90={np.percentile(confs, 90):.3f} "
        f"p99={np.percentile(confs, 99):.3f} max={confs.max():.3f}"
    )


def predicted_vs_actual(rows):
    pred, act = [], []
    per_prompt = []
    for r in rows:
        ps, as_ = [], []
        for st in r.get("steps", []):
            p = 1.0 + float(np.cumprod(np.asarray(st["conf"], dtype=np.float64)).sum())
            ps.append(p)
            as_.append(1.0 + st["accepted"])
        if ps:
            pred.extend(ps)
            act.extend(as_)
            per_prompt.append((np.mean(ps), np.mean(as_)))
    pred = np.array(pred)
    act = np.array(act)
    err = pred - act
    print("\n=== predicted vs actual acceptance length ===")
    print(f"steps={len(pred)}")
    print(
        f"mean predicted EL={pred.mean():.4f} actual EL={act.mean():.4f} "
        f"bias={err.mean():+.4f} MAE={np.abs(err).mean():.4f} "
        f"RMSE={math.sqrt(np.mean(err**2)):.4f}"
    )
    print(f"Pearson r={np.corrcoef(pred, act)[0, 1]:.4f}")
    pp = np.array(per_prompt)
    print(
        f"per-prompt means: Pearson r={np.corrcoef(pp[:, 0], pp[:, 1])[0, 1]:.4f} "
        f"MAE={np.abs(pp[:, 0] - pp[:, 1]).mean():.4f}"
    )
    return per_prompt


def probability_metrics(probabilities, labels, observed):
    p = np.asarray(probabilities, dtype=np.float64)[observed]
    y = np.asarray(labels, dtype=np.float64)[observed]
    if not len(p):
        return {"n": 0}
    buckets = np.minimum((p * 10).astype(np.int32), 9)
    reliability = []
    calibration_error = 0.0
    for b in range(10):
        selected = buckets == b
        if selected.any():
            count = int(selected.sum())
            mean_p = float(p[selected].mean())
            mean_y = float(y[selected].mean())
            calibration_error += count / len(p) * abs(mean_p - mean_y)
            reliability.append(
                {"bin": b, "n": count, "predicted": mean_p, "actual": mean_y}
            )
    return {
        "n": len(p),
        "predicted": float(p.mean()),
        "actual": float(y.mean()),
        "gap": float((p - y).mean()),
        "ece10": calibration_error,
        "brier": float(np.mean((p - y) ** 2)),
        "bins": reliability,
    }


def length_metrics(prediction, actual):
    prediction = np.asarray(prediction, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if not len(actual):
        return {"n": 0}
    error = prediction - actual
    r = None
    if len(actual) > 1 and prediction.std() > 0 and actual.std() > 0:
        r = float(np.corrcoef(prediction, actual)[0, 1])
    return {
        "n": len(actual),
        "predicted": float(prediction.mean()),
        "actual": float(actual.mean()),
        "bias": float(error.mean()),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "pearson": r,
    }


def analyze_survival_capture(data):
    records = []
    excluded = {"zero_sampled": 0, "zero_verified": 0, "partial_scheduled": 0}
    for run_idx, run in enumerate(data["runs"]):
        for step in run["survival_observations"]:
            fields = (
                step["req_ids"],
                step["scheduled"],
                step["verified"],
                step["num_sampled"],
                step["raw_confidence"],
                step["calibrated_confidence"],
                step["stale_calibrated"],
                step.get("scored_confidence", step["calibrated_confidence"]),
            )
            for req, scheduled, cap, sampled, raw, cal, stale, scored in zip(
                *fields, strict=True
            ):
                if sampled <= 0:
                    excluded["zero_sampled"] += 1
                    continue
                if cap <= 0:
                    excluded["zero_verified"] += 1
                    continue
                if scheduled != 7:
                    excluded["partial_scheduled"] += 1
                    continue
                acc = sampled - 1
                assert 0 <= acc <= cap <= 7, (req, scheduled, cap, sampled)
                for probabilities in (raw, cal, stale, scored):
                    assert len(probabilities) == 7
                    assert np.isfinite(probabilities).all()
                    assert np.all(
                        (np.array(probabilities) >= 0) & (np.array(probabilities) <= 1)
                    )
                records.append(
                    {
                        "run": run_idx,
                        "request": req,
                        "engine_step": step["engine_step"],
                        "cap": cap,
                        "accepted": acc,
                        "raw": raw,
                        "calibrated": cal,
                        "stale": stale,
                        "scored": scored,
                    }
                )
    assert records, "no fully scheduled draft observations"
    caps = np.array([r["cap"] for r in records])
    accepted = np.array([r["accepted"] for r in records])
    positions = np.arange(1, 8)[None, :]
    rejection = accepted < caps
    acceptance = positions <= accepted[:, None]
    reach = positions - 1 <= accepted[:, None]
    known_acceptance = (positions <= caps[:, None]) | rejection[:, None]
    known_reach = (positions - 1 <= caps[:, None]) | rejection[:, None]
    conditional_observed = (positions <= caps[:, None]) & reach
    full_verified = caps == 7
    # If all verified drafts were accepted, the unverified tail is censored.
    full_lower = accepted
    full_upper = np.where(rejection | full_verified, accepted, 7)
    result = {
        "config": data["config"],
        "request_steps": len(records),
        "excluded": excluded,
        "full_verified_steps": int(full_verified.sum()),
        "censored_full_length_steps": int((full_upper > full_lower).sum()),
        "mean_verified": float(caps.mean()),
        "fully_scheduled_only": True,
        "positions": [],
        "length": {},
        "runs": [],
    }
    probabilities = {
        mode: np.array([r[mode] for r in records])
        for mode in ("raw", "calibrated", "scored", "stale")
    }
    survival = {
        mode: np.cumprod(probs, axis=1) for mode, probs in probabilities.items()
    }
    predicted_reach = {
        mode: np.column_stack((np.ones(len(records)), s[:, :-1]))
        for mode, s in survival.items()
    }
    admitted_predictions = {
        mode: 1 + (s * (positions <= caps[:, None])).sum(1)
        for mode, s in survival.items()
    }
    for mode in probabilities:
        full_prediction = 1 + survival[mode].sum(1)
        result["length"][mode] = {
            "admitted": length_metrics(admitted_predictions[mode], 1 + accepted),
            "full_verified": length_metrics(
                full_prediction[full_verified], 1 + accepted[full_verified]
            ),
            "full_block_all_steps": {
                "predicted": float(full_prediction.mean()),
                "actual_mean_lower_bound": float((1 + full_lower).mean()),
                "actual_mean_upper_bound": float((1 + full_upper).mean()),
                "note": "uncensored comparison requires full verification",
            },
            "conditional": probability_metrics(
                probabilities[mode], acceptance, conditional_observed
            ),
            "survival_observed": probability_metrics(
                survival[mode], acceptance, known_acceptance
            ),
            "reach_observed": probability_metrics(
                predicted_reach[mode], reach, known_reach
            ),
        }
    for j in range(7):
        item = {
            "draft_position": j + 1,
            "acceptance_known": int(known_acceptance[:, j].sum()),
            "acceptance_censored": int((~known_acceptance[:, j]).sum()),
            "reach_known": int(known_reach[:, j].sum()),
            "reach_censored": int((~known_reach[:, j]).sum()),
            "survival": {},
            "reach": {},
            "conditional": {},
            "full_verified": {},
            "all_steps_bounds": {
                "actual_survival_lower": float(acceptance[:, j].mean()),
                "actual_survival_upper": float(
                    (acceptance[:, j] | ~known_acceptance[:, j]).mean()
                ),
                "actual_reach_lower": float(reach[:, j].mean()),
                "actual_reach_upper": float((reach[:, j] | ~known_reach[:, j]).mean()),
                "predicted_survival": {
                    mode: float(survival[mode][:, j].mean()) for mode in probabilities
                },
                "predicted_reach": {
                    mode: float(predicted_reach[mode][:, j].mean())
                    for mode in probabilities
                },
            },
        }
        for mode in probabilities:
            item["survival"][mode] = probability_metrics(
                survival[mode][:, j], acceptance[:, j], known_acceptance[:, j]
            )
            item["reach"][mode] = probability_metrics(
                predicted_reach[mode][:, j], reach[:, j], known_reach[:, j]
            )
            item["conditional"][mode] = probability_metrics(
                probabilities[mode][:, j], acceptance[:, j], conditional_observed[:, j]
            )
            item["full_verified"][mode] = {
                "survival": probability_metrics(
                    survival[mode][:, j], acceptance[:, j], full_verified
                ),
                "reach": probability_metrics(
                    predicted_reach[mode][:, j], reach[:, j], full_verified
                ),
            }
        result["positions"].append(item)
    for run_idx in range(len(data["runs"])):
        mask = np.array([r["run"] == run_idx for r in records])
        result["runs"].append(
            {
                "run": run_idx,
                "n": int(mask.sum()),
                "admitted_length": {
                    mode: length_metrics(p[mask], 1 + accepted[mask])
                    for mode, p in admitted_predictions.items()
                },
            }
        )
    # Averaging over each request separates per-step noise from persistent bias.
    for mode in probabilities:
        keys = sorted({(r["run"], r["request"]) for r in records})
        grouped_prediction, grouped_actual = [], []
        for key in keys:
            mask = np.array([(r["run"], r["request"]) == key for r in records])
            grouped_prediction.append(admitted_predictions[mode][mask].mean())
            grouped_actual.append((1 + accepted[mask]).mean())
        result["length"][mode]["per_request_mean_admitted"] = length_metrics(
            grouped_prediction, grouped_actual
        )
    return result


def corrected_survival(survival, profile):
    clipped = np.clip(survival, 1e-7, 1 - 1e-7)
    logits = profile["scale"] * np.log(clipped / (1 - clipped))
    logits += np.asarray(profile["offset"])
    result = 1 / (1 + np.exp(-logits))
    result = np.where(survival == 0, 0, np.where(survival == 1, 1, result))
    return np.minimum.accumulate(result, axis=1)


def fit_survival_profile(path, train_run, output):
    with open(path) as f:
        data = json.load(f)
    probabilities, accepted = [], []
    for step in data["runs"][train_run]["survival_observations"]:
        for schedule, cap, sampled, cal in zip(
            step["scheduled"],
            step["verified"],
            step["num_sampled"],
            step["calibrated_confidence"],
            strict=True,
        ):
            if schedule == cap == 7 and sampled > 0:
                probabilities.append(cal)
                accepted.append(sampled - 1)
    assert probabilities, "fitting needs uncensored full verification"
    survival = np.cumprod(np.asarray(probabilities, dtype=np.float64), axis=1)
    labels = np.asarray(accepted)[:, None] >= np.arange(1, 8)
    clipped = np.clip(survival, 1e-7, 1 - 1e-7)
    logits = np.log(clipped / (1 - clipped))
    best = None
    scales = [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2]
    for scale in scales:
        low, high = np.full(7, -3.0), np.full(7, 3.0)
        for _ in range(50):
            mid = (low + high) / 2
            mean = (1 / (1 + np.exp(-(scale * logits + mid)))).mean(0)
            low = np.where(mean < labels.mean(0), mid, low)
            high = np.where(mean >= labels.mean(0), mid, high)
        profile = {"scale": scale, "offset": ((low + high) / 2).tolist()}
        loss = float(np.mean((corrected_survival(survival, profile) - labels) ** 2))
        if best is None or loss < best[0]:
            best = (loss, profile)
    profile = best[1]
    profile.update(
        method="shared logit temperature plus per-depth intercept; cumulative minimum",
        train_source=path,
        train_runs=[train_run],
        train_steps=len(labels),
        fit=(
            "match depth labels by bisection; "
            "minimum training Brier after cumulative minimum"
        ),
        scale_grid=scales,
        train_brier=best[0],
        base_train_brier=float(np.mean((survival - labels) ** 2)),
        runtime="fixed profile, original online conditional bias update unchanged",
    )
    with open(output, "w") as f:
        json.dump(profile, f, indent=2)
    print("fitted", profile)


def survival_main(paths, output):
    reports = []
    for path in paths:
        with open(path) as f:
            report = analyze_survival_capture(json.load(f))
        report["source"] = path
        reports.append(report)
        print(
            path,
            "request-steps",
            report["request_steps"],
            "full-verified",
            report["full_verified_steps"],
            "censored full length",
            report["censored_full_length_steps"],
        )
        for mode in ("raw", "calibrated", "scored", "stale"):
            print(
                mode,
                "admitted",
                report["length"][mode]["admitted"],
                "full-verified",
                report["length"][mode]["full_verified"],
            )
        print(
            "position,actual_survival,raw_survival,cal_survival,actual_reach,raw_reach,cal_reach,censored"
        )
        for row in report["positions"]:
            print(
                row["draft_position"],
                *[
                    round(row["survival"][m][k], 4)
                    for m, k in (
                        ("raw", "actual"),
                        ("raw", "predicted"),
                        ("calibrated", "predicted"),
                    )
                ],
                *[
                    round(row["reach"][m][k], 4)
                    for m, k in (
                        ("raw", "actual"),
                        ("raw", "predicted"),
                        ("calibrated", "predicted"),
                    )
                ],
                row["acceptance_censored"],
            )
    summary = {
        "definitions": {
            "A": "number of accepted draft tokens, excluding one bonus/correction",
            "confidence_j": "P(A >= j | A >= j-1), j is one-based",
            "survival_j": "product(confidence[1:j]) predicts P(A >= j)",
            "reach_j": "P(A >= j-1), predicted by survival_{j-1}, not survival_j",
            "admitted_expected_length": "1 + sum(survival_j for j <= verified cap)",
            "actual_admitted_length": "num_sampled = 1 + A from raw GPU verifier",
            "censoring": (
                "cap accepted without rejection leaves unverified tail unknown"
            ),
            "population": "pure decode, scheduled=7, cap>0, num_sampled>0",
            "metrics": (
                "observed-only adaptive metrics are selection-biased; "
                "full verification avoids admission censoring"
            ),
            "timing": "capture runs are diagnostics, not performance benchmarks",
        },
        "reports": reports,
    }
    with open(output, "w") as f:
        json.dump(summary, f, indent=2)
    print("wrote", output)


def fit_cost_files(paths, output):
    from pathlib import Path

    rows = []
    configs = []
    for path in paths:
        data = json.loads(Path(path).read_text())
        configs.append(data["config"])
        rows.extend(data["decode_step_timings"])
    result = {
        "train_files": paths,
        "training_run": 0,
        "heldout_run": 1,
        "features": [
            "constant",
            "actual FULL-padded tokens or actual non-FULL tokens",
            "sum_context_tokens / 1000",
        ],
        "wall_overhead_ms": 0.0,
        "algorithm": "nonnegative least squares by active subsets; fixed coefficients",
        "configs": configs,
        "metrics": {},
        "validation_scope": (
            "repeat1 held out from repeat0; same workload, not independent data"
        ),
    }
    for name, full in [("full", True), ("non_full", False)]:
        subset = [r for r in rows if r["pure_decode"] and r["full_cudagraph"] == full]
        train = [r for r in subset if r["run"] == 0]
        heldout = [r for r in subset if r["run"] == 1]

        def features(records, full=full):
            return np.array(
                [
                    [
                        1.0,
                        r["padded_target_tokens"] if full else r["num_target_tokens"],
                        r["num_reqs"] * r["context_mean"] / 1000,
                    ]
                    for r in records
                ]
            )

        x = features(train)
        if len(train) < 3 or np.linalg.matrix_rank(x) < 3:
            raise ValueError(f"insufficient independent features for {name}")
        y = np.array([r["forward_ms"] for r in train])
        scale = np.maximum(np.linalg.norm(x, axis=0), 1)
        scaled = x / scale
        candidates = [np.zeros(3)]
        for mask in range(1, 8):
            active = [i for i in range(3) if mask & (1 << i)]
            values = np.linalg.lstsq(scaled[:, active], y, rcond=None)[0]
            if (values >= 0).all():
                candidate = np.zeros(3)
                candidate[active] = values
                candidates.append(candidate)
        coefficients = (
            min(candidates, key=lambda c: float(np.square(scaled @ c - y).sum()))
            / scale
        )
        result[name] = coefficients.tolist()
        metrics = {
            "train_n": len(train),
            "feature_rank": int(np.linalg.matrix_rank(x)),
            "train_mae_ms": float(np.abs(x @ coefficients - y).mean()),
            "heldout_n": len(heldout),
        }
        if heldout:
            actual = np.array([r["forward_ms"] for r in heldout])
            metrics["heldout_mae_ms"] = float(
                np.abs(features(heldout) @ coefficients - actual).mean()
            )
        result["metrics"][name] = metrics
    result["training_graph_limit"] = max(
        r["padded_target_tokens"]
        for r in rows
        if r["pure_decode"] and r["full_cudagraph"]
    )
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["metrics"], indent=2))
    print("wrote", output)


def main():
    base = load(BASE)
    adapt = load(ADAPT)
    summarize(base, "DSpark baseline (no adaptive verification)")
    summarize(adapt, "DSpark + adaptive verification (confidence head on)")

    same_accept = all(
        b["per_step_accepted"] == a["per_step_accepted"] for b, a in zip(base, adapt)
    )
    same_verify = all(
        b["per_step_verified"] == a["per_step_verified"] for b, a in zip(base, adapt)
    )
    print(f"\nbaseline vs adaptive per-step accepted identical: {same_accept}")
    print(f"baseline vs adaptive per-step verified identical: {same_verify}")
    verified = [v for r in adapt for v in r["per_step_verified"]]
    drafted = [v for r in adapt for v in r["per_step_drafted"]]
    print(
        "adaptive run verified-token distribution:",
        {int(k): int(v) for k, v in zip(*np.unique(verified, return_counts=True))},
        f"(drafted mean {np.mean(drafted):.2f})",
    )

    print("\nacceptance length by context-length bucket:")
    for lo, hi in [(0, 15000), (15000, 25000), (25000, 999999)]:
        sub = [r for r in base if lo <= r["context_tokens"] < hi]
        if not sub:
            continue
        s = sum(len(r["per_step_accepted"]) for r in sub)
        a = sum(sum(r["per_step_accepted"]) for r in sub)
        print(
            f"  ctx [{lo / 1000:.0f}k,{hi / 1000:.0f}k): n={len(sub):<3} "
            f"steps={s:<5} EL={1 + a / s:.3f}"
        )

    per_position(adapt)
    calibration(adapt)
    predicted_vs_actual(adapt)

    print("\n=== per-prompt ===")
    print(
        f"  {'id':<26}{'domain':<22}{'ctx':>7}{'steps':>7}{'EL':>7}"
        f"{'predEL':>8}{'diff':>8}"
    )
    for r in adapt:
        p = r.get("pred_mean_acceptance_length")
        print(
            f"  {r['id']:<26}{r['domain']:<22}{r['context_tokens']:>7}"
            f"{r['num_steps']:>7}{el(r):>7.3f}"
            + (f"{p:>8.3f}{p - el(r):>+8.3f}" if p else f"{'-':>16}")
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--survival-files", nargs="+")
    parser.add_argument("--out")
    parser.add_argument("--fit-survival-profile")
    parser.add_argument("--fit-cost-files", nargs="+")
    parser.add_argument("--train-run", type=int, default=0)
    args = parser.parse_args()
    if args.fit_cost_files:
        if not args.out:
            parser.error("--out is required for cost fitting")
        fit_cost_files(args.fit_cost_files, args.out)
    elif args.fit_survival_profile:
        if not args.out:
            parser.error("--out is required for survival profile fitting")
        fit_survival_profile(args.fit_survival_profile, args.train_run, args.out)
    elif args.survival_files:
        if not args.out:
            parser.error("--out is required with --survival-files")
        survival_main(args.survival_files, args.out)
    else:
        main()
