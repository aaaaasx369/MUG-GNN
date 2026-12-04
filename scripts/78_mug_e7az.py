#!/usr/bin/env python3
"""E7-AZ: reliability-integrated provenance inference.

Uses independent family groups for audit, tuning,
conformal calibration, and final testing.

All witnesses are synthetic. Test labels are used
only for evaluation, never for calibration/inference.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SCENARIOS = {
    "original": ((.90, .75, .80), (.07, .20, .15)),
    "weak": ((.65, .60, .65), (.35, .30, .35)),
    "inverted": ((.35, .40, .35), (.65, .60, .65)),
    "no_witness": (None, None),
}


def load_au():
    path = ROOT / "scripts/75_mug_e7au_av_aw.py"
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("mug_au_az", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stable_seed(*items):
    digest = hashlib.sha256(
        "|".join(map(str, items)).encode()
    ).digest()
    return int.from_bytes(digest[:8], "big") % (2**32)


def save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def family_partition(records, sizes, seed):
    families = sorted({y["family"] for x, y in records})
    np.random.default_rng(seed).shuffle(families)
    assert sum(sizes) == len(families), (sizes, len(families))

    result = []
    start = 0
    for count in sizes:
        chosen = set(families[start:start + count])
        start += count
        result.append([
            (x, y) for x, y in records
            if y["family"] in chosen
        ])
    return result


def simulate_witness(au, x, y, seed, scenario, silent):
    _, critical = au.candidate_worlds(x)

    if not critical or scenario == "no_witness":
        return {}

    availability = np.random.default_rng(
        stable_seed(seed, y["family"], "availability")
    ).random()

    if availability < silent:
        return {}

    tpr, fpr = SCENARIOS[scenario]
    truth = set(map(tuple, y["true_edges"]))
    witnesses = {}

    for edge in critical:
        hits = []
        for channel in range(3):
            probability = (
                tpr[channel] if edge in truth
                else fpr[channel]
            )
            draw = np.random.default_rng(
                stable_seed(
                    seed, y["family"], y["side"],
                    *edge, channel
                )
            ).random()
            hits.append(int(draw < probability))
        witnesses[edge] = tuple(hits)

    return witnesses


def prepare(au, records, seed, scenario, silent):
    return [
        (
            x, y,
            simulate_witness(
                au, x, y, seed, scenario, silent
            )
        )
        for x, y in records
    ]


# AZ2: Beta posterior for each witness channel.
def audit_reliability(records):
    positive_hits = np.zeros(3)
    negative_hits = np.zeros(3)
    positive_count = 0
    negative_count = 0
    seen = set()

    for x, y, witnesses in records:
        truth = set(map(tuple, y["true_edges"]))

        for edge, hits in witnesses.items():
            # Same family/side across conditions must
            # NOT count as independent verification.
            key = (y["family"], str(y["side"]), edge)

            if key in seen:
                continue
            seen.add(key)

            if edge in truth:
                positive_hits += hits
                positive_count += 1
            else:
                negative_hits += hits
                negative_count += 1

    return {
        "tpr_a": positive_hits + 2,
        "tpr_b": positive_count - positive_hits + 2,
        "fpr_a": negative_hits + 2,
        "fpr_b": negative_count - negative_hits + 2,
        "npos": positive_count,
        "nneg": negative_count,
    }


def reliability_draws(params, seed, n):
    rng = np.random.default_rng(seed)
    tpr = rng.beta(
        params["tpr_a"], params["tpr_b"],
        size=(n, 3)
    )
    fpr = rng.beta(
        params["fpr_a"], params["fpr_b"],
        size=(n, 3)
    )
    return tpr, fpr


def reliability_report(params, draws, seed, domain, scenario):
    tpr, fpr = draws
    true_tpr, true_fpr = SCENARIOS[scenario]
    rows = []

    for j in range(3):
        rows.append({
            "seed": seed,
            "domain": domain,
            "scenario": scenario,
            "channel": j,
            "verified_positive": params["npos"],
            "verified_negative": params["nneg"],
            "tpr_mean": float(tpr[:, j].mean()),
            "fpr_mean": float(fpr[:, j].mean()),
            "tpr_low": float(np.quantile(tpr[:, j], .025)),
            "tpr_high": float(np.quantile(tpr[:, j], .975)),
            "fpr_low": float(np.quantile(fpr[:, j], .025)),
            "fpr_high": float(np.quantile(fpr[:, j], .975)),
            "inversion_probability": float(
                np.mean(tpr[:, j] < fpr[:, j])
            ),
            "true_tpr": (
                true_tpr[j] if true_tpr else np.nan
            ),
            "true_fpr": (
                true_fpr[j] if true_fpr else np.nan
            ),
        })
    return rows


# AZ1/AZ2: integrate over possible worlds and
# uncertainty about witness-channel reliability.
def origin_posterior(au, x, witnesses, draws, method):
    worlds, _ = au.candidate_worlds(x)

    if len(worlds) == 1:
        origin = tuple(sorted(
            au.V71.origin(
                x["nodes"], worlds[0], x["target"]
            )
        ))
        return {origin: 1.0}, 1

    if method == "fixed":
        tpr = np.array([[.90, .75, .80]])
        fpr = np.array([[.07, .20, .15]])
    elif method == "point":
        tpr = draws[0].mean(axis=0, keepdims=True)
        fpr = draws[1].mean(axis=0, keepdims=True)
    else:
        tpr, fpr = draws

    graph_sets = [set(map(tuple, g)) for g in worlds]
    logp = np.zeros((len(tpr), len(worlds)))

    for edge, hits in witnesses.items():
        for channel, hit in enumerate(hits):
            pt = np.clip(tpr[:, channel], 1e-8, 1-1e-8)
            pf = np.clip(fpr[:, channel], 1e-8, 1-1e-8)

            lt = np.log(pt) if hit else np.log1p(-pt)
            lf = np.log(pf) if hit else np.log1p(-pf)

            for i, graph in enumerate(graph_sets):
                logp[:, i] += lt if edge in graph else lf

    logp -= logp.max(axis=1, keepdims=True)
    weights = np.exp(logp)
    weights /= weights.sum(axis=1, keepdims=True)

    # Monte Carlo expectation over reliability posterior.
    world_probs = weights.mean(axis=0)
    origins = defaultdict(float)

    for world, probability in zip(worlds, world_probs):
        origin = tuple(sorted(
            au.V71.origin(
                x["nodes"], world, x["target"]
            )
        ))
        origins[origin] += float(probability)

    return dict(origins), len(worlds)


def make_predictions(
    au, records, draws, method,
    seed, domain, scenario
):
    rows = []

    for x, y, witnesses in records:
        posterior, nworlds = origin_posterior(
            au, x, witnesses, draws, method
        )

        ranked = sorted(
            posterior.items(),
            key=lambda item: (-item[1], item[0])
        )
        best, confidence = ranked[0]

        marginals = defaultdict(float)
        for origins, probability in posterior.items():
            for node in origins:
                marginals[node] += probability

        gold = set(y["gold"])

        rows.append({
            "seed": seed,
            "domain": domain,
            "scenario": scenario,
            "method": method,
            "family": y["family"],
            "case_id": x["case_id"],
            "condition": y["condition"],
            "gold": "|".join(sorted(gold)),
            "prediction": "|".join(best),
            "correct": int(gold == set(best)),
            "confidence": float(confidence),
            "map_origin_count": len(best),
            "has_witness": int(bool(witnesses)),
            "world_count": nworlds,
            "marginals": json.dumps(dict(marginals)),
        })

    return rows


# AZ4: calibrate using independent families.
def conformal_quantile(rows, alpha):
    family_scores = defaultdict(list)

    for row in rows:
        marginals = json.loads(row["marginals"])
        gold = row["gold"].split("|")
        score = 1 - min(
            marginals.get(n, 0.0) for n in gold
        )
        family_scores[row["family"]].append(score)

    scores = sorted(
        max(values) for values in family_scores.values()
    )
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))

    return (1.0 if k > n else scores[k-1]), n


def answer_threshold(rows, target_risk):
    feasible = []

    thresholds = np.r_[
        np.linspace(.33, 1.000001, 269),
        1.000002
    ]

    for t in thresholds:
        accepted = [
            r for r in rows
            if r["confidence"] >= t
            and r["map_origin_count"] == 1
        ]

        coverage = len(accepted) / len(rows)
        risk = (
            1 - np.mean([r["correct"] for r in accepted])
            if accepted else 0
        )

        if risk <= target_risk:
            feasible.append(
                (coverage, -risk, -t, float(t))
            )

    return (
        max(feasible)[-1]
        if feasible else 1.000002
    )


# AZ3: answer / candidate set / abstain.
def decide(rows, q, threshold, max_set, guard):
    results = []

    for raw in rows:
        r = dict(raw)
        marginals = json.loads(r["marginals"])
        cutoff = max(0, 1 - q)

        candidates = sorted(
            n for n, probability in marginals.items()
            if probability >= cutoff - 1e-9
        )

        # Critical fix: never replace an empty set
        # with an unjustified single argmax origin.
        if not candidates:
            candidates = sorted(marginals)

        r["candidate"] = "|".join(candidates)
        r["candidate_size"] = len(candidates)
        r["set_hit"] = int(
            set(r["gold"].split("|")).issubset(
                set(candidates)
            )
        )

        safe_to_answer = (
            not guard
            and r["map_origin_count"] == 1
            and len(candidates) == 1
            and r["confidence"] >= threshold
            and bool(r["has_witness"])
        )

        if safe_to_answer:
            r["action"] = "ANSWER"
        elif 1 < len(candidates) <= max_set:
            r["action"] = "CANDIDATE_SET"
        else:
            r["action"] = "ABSTAIN"

        results.append(r)

    return results


def summarize(rows):
    groups = defaultdict(list)

    for r in rows:
        key = (
            r["seed"], r["domain"], r["scenario"],
            r["method"], r["condition"]
        )
        groups[key].append(r)

    output = []

    for key, group in sorted(groups.items()):
        seed, domain, scenario, method, condition = key

        answered = [
            r for r in group
            if r["action"] == "ANSWER"
        ]
        sets = [
            r for r in group
            if r["action"] == "CANDIDATE_SET"
        ]

        output.append({
            "seed": seed,
            "domain": domain,
            "scenario": scenario,
            "method": method,
            "condition": condition,
            "cases": len(group),
            "forced_exact": float(np.mean([
                r["correct"] for r in group
            ])),
            "answer_coverage": len(answered) / len(group),
            "answer_risk": (
                1 - float(np.mean([
                    r["correct"] for r in answered
                ]))
                if answered else np.nan
            ),
            "set_coverage": len(sets) / len(group),
            "set_recall": (
                float(np.mean([
                    r["set_hit"] for r in sets
                ]))
                if sets else np.nan
            ),
            "mean_set_size": (
                float(np.mean([
                    r["candidate_size"] for r in sets
                ]))
                if sets else np.nan
            ),
            "abstention": 1 - (
                len(answered) + len(sets)
            ) / len(group),
        })

    return output


# AZ5: historical paired GNN audit.
def historical_gnn_audit(output_path):
    import pandas as pd

    path = ROOT / (
        "results/mug_e7au_av_aw/av_incremental.csv"
    )
    if not path.exists():
        return []

    df = pd.read_csv(path)
    rows = []

    for (dataset, condition), g in df.groupby(
        ["dataset", "condition"]
    ):
        rows.append({
            "dataset": dataset,
            "condition": condition,
            "cases": len(g),
            "agreement": float(g["agreement"].mean()),
            "gnn_only": int(g["gnn_only"].sum()),
            "world_only": int(g["world_only"].sum()),
            "delta_exact": float(g["delta"].mean()),
        })

    save_csv(output_path, rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", default="results/mug_e7az"
    )
    parser.add_argument(
        "--seeds",
        default="1109,1117,1123,1139,1151"
    )
    parser.add_argument(
        "--ood-families", type=int, default=110
    )
    parser.add_argument(
        "--draws", type=int, default=96
    )
    parser.add_argument(
        "--silent-rate", type=float, default=.30
    )
    parser.add_argument(
        "--alpha", type=float, default=.10
    )
    parser.add_argument(
        "--target-risk", type=float, default=.10
    )
    args = parser.parse_args()

    assert args.ood_families >= 100
    assert args.draws >= 16
    assert 0 < args.alpha < 1

    au = load_au()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    train = au.read_id("train")
    val = au.read_id("val")
    test = au.read_id("test")

    train_f = {y["family"] for x, y in train}
    val_f = {y["family"] for x, y in val}
    test_f = {y["family"] for x, y in test}

    assert train_f.isdisjoint(val_f)
    assert train_f.isdisjoint(test_f)
    assert val_f.isdisjoint(test_f)

    ood = [
        (au.visible(x), y)
        for x, y in au.AS.generate_ood(
            au.V71, args.ood_families, 987654
        )
    ]

    multi = au.generate_multi(
        args.ood_families, 876543
    )

    seeds = [
        int(s.strip())
        for s in args.seeds.split(",")
        if s.strip()
    ]

    all_predictions = []
    all_reliability = []
    all_thresholds = []

    for seed in seeds:
        print(
            f"\n========== SEED {seed} ==========",
            flush=True
        )

        val_parts = family_partition(
            val, [15, 15, 15],
            stable_seed(seed, "id_split")
        )

        ood_parts = family_partition(
            ood,
            [20, 20, 25, args.ood_families-65],
            stable_seed("ood_split")
        )

        multi_parts = family_partition(
            multi,
            [20, 20, 25, args.ood_families-65],
            stable_seed("multi_split")
        )

        domains = {
            "test": (*val_parts, test),
            "ood": tuple(ood_parts),
            "multi_ood": tuple(multi_parts),
        }

        for domain, (
            audit_raw, tune_raw,
            cal_raw, test_raw
        ) in domains.items():

            for scenario in SCENARIOS:
                audit = prepare(
                    au, audit_raw, seed, scenario,
                    args.silent_rate
                )
                tune = prepare(
                    au, tune_raw, seed, scenario,
                    args.silent_rate
                )
                calibration = prepare(
                    au, cal_raw, seed, scenario,
                    args.silent_rate
                )
                heldout = prepare(
                    au, test_raw, seed, scenario,
                    args.silent_rate
                )

                reliability = audit_reliability(audit)
                draws = reliability_draws(
                    reliability,
                    stable_seed(
                        seed, domain, scenario,
                        "beta_posterior"
                    ),
                    args.draws
                )

                all_reliability.extend(
                    reliability_report(
                        reliability, draws,
                        seed, domain, scenario
                    )
                )

                for method in (
                    "fixed", "point", "bayesian"
                ):
                    tune_rows = make_predictions(
                        au, tune, draws, method,
                        seed, "tune", scenario
                    )
                    cal_rows = make_predictions(
                        au, calibration, draws, method,
                        seed, "cal", scenario
                    )
                    test_rows = make_predictions(
                        au, heldout, draws, method,
                        seed, domain, scenario
                    )

                    q, ncal = conformal_quantile(
                        cal_rows, args.alpha
                    )
                    threshold = answer_threshold(
                        tune_rows, args.target_risk
                    )

                    guard = (
                        reliability["npos"] == 0
                        or reliability["nneg"] == 0
                    )
                    max_set = (
                        2 if domain == "test" else 3
                    )

                    all_predictions.extend(
                        decide(
                            test_rows, q, threshold,
                            max_set, guard
                        )
                    )

                    all_thresholds.append({
                        "seed": seed,
                        "domain": domain,
                        "scenario": scenario,
                        "method": method,
                        "answer_threshold": threshold,
                        "conformal_q": q,
                        "cal_families": ncal,
                        "audit_positive": reliability["npos"],
                        "audit_negative": reliability["nneg"],
                        "guard": int(guard),
                    })

                print(
                    f"[SCENARIO COMPLETE] "
                    f"{domain} {scenario} "
                    f"audit_positive={reliability['npos']} "
                    f"audit_negative={reliability['nneg']}",
                    flush=True
                )

        # Save a checkpoint after every seed.
        save_csv(
            out / "az_predictions.csv",
            all_predictions
        )
        save_csv(
            out / "az_reliability.csv",
            all_reliability
        )
        save_csv(
            out / "az_thresholds.csv",
            all_thresholds
        )
        save_csv(
            out / "az_summary.csv",
            summarize(all_predictions)
        )

        print(
            f"[SEED COMPLETE] {seed}",
            flush=True
        )

    historical_gnn_audit(
        out / "az_historical_gnn_audit.csv"
    )

    print("\n========== E7-AZ FINISHED ==========")
    print(
        "Predictions:",
        len(all_predictions)
    )
    print(
        "Theoretical setting: synthetic audited witnesses."
    )
    print(
        "OOD family calibration is independent of OOD test."
    )
    print(
        "Empirical answer-risk tuning is not a formal guarantee."
    )
    print(
        "Historical GNN results are NOT same-split AZ comparisons."
    )
    print("[DONE] E7-AZ", flush=True)


if __name__ == "__main__":
    main()
