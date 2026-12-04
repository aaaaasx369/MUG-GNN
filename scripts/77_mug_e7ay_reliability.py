#!/usr/bin/env python3
"""
E7-AY: Reliability-aware provenance inference

AY1: Independent audited source-reliability estimation
AY2: Weak/inverted/missing witness shift diagnostics
AY3: Likelihood-based constrained possible-world inference
AY4: Family-disjoint answer and candidate-set calibration
AY5: ID V7.1 and three-branch OOD comparison

No Test gold / true_edges are used in training,
reliability estimation, thresholds, or inference.

Validation families:
  audit: verified source reliability
  tune: answer threshold
  cal: set-valued conformal calibration

Synthetic witness generator can access true_edges ONLY
to create simulated observations.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_module(filename, name):
    p = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


AU = load_module("75_mug_e7au_av_aw.py", "au_ay")


SCENARIOS = {
    "original": ((.90, .75, .80), (.07, .20, .15)),
    "weak": ((.65, .60, .65), (.35, .30, .35)),
    "inverted": ((.35, .40, .35), (.65, .60, .65)),
    "no_witness": (None, None),
}


def rng(*parts):
    key = hashlib.sha256(
        "|".join(map(str, parts)).encode()
    ).digest()
    return random.Random(int.from_bytes(key[:8], "big"))


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    v = list(values)
    return float(np.mean(v)) if v else float("nan")


def group(rows, keys):
    d = defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in keys)].append(r)
    return d


def split_validation(data, seed):
    families = sorted({
        y["family"] for x, y in data
    })
    rng(seed, "validation_split").shuffle(families)

    if len(families) < 9:
        raise ValueError("At least nine validation families required")

    a = len(families) // 3
    b = 2 * len(families) // 3

    audit_ids = set(families[:a])
    tune_ids = set(families[a:b])
    cal_ids = set(families[b:])

    assert not (audit_ids & tune_ids)
    assert not (audit_ids & cal_ids)
    assert not (tune_ids & cal_ids)

    def take(ids):
        return [
            (x, y) for x, y in data
            if y["family"] in ids
        ]

    return take(audit_ids), take(tune_ids), take(cal_ids)


# ======================================================
# Synthetic witness generation
# ======================================================

def simulate(x, y, seed, scenario, silent=.30):
    _, critical = AU.candidate_worlds(x)

    if not critical or scenario == "no_witness":
        return {}

    if rng(
        seed, y["family"], "availability"
    ).random() < silent:
        return {}

    sensitivities, false_rates = SCENARIOS[scenario]
    true_edges = set(map(tuple, y["true_edges"]))

    witness = {}

    for edge in critical:
        hits = []

        for channel in range(3):
            probability = (
                sensitivities[channel]
                if edge in true_edges
                else false_rates[channel]
            )

            u = rng(
                seed, y["family"], str(y["side"]),
                edge[0], edge[1], channel
            ).random()

            hits.append(int(u < probability))

        witness[edge] = tuple(hits)

    return witness


def prepare(data, seed, scenario, silent):
    return [
        (
            x, y,
            simulate(x, y, seed, scenario, silent)
        )
        for x, y in data
    ]


# ======================================================
# AY1: Reliability estimation from VERIFIED audit data
# ======================================================

def estimate_reliability(audit):
    """
    Beta(2,2) posterior mean for TPR and FPR.

    Only verified VALIDATION audit families carry labels
    into this function. Test families never do.
    """
    tp = np.zeros(3)
    tn = np.zeros(3)
    pos = np.zeros(3)
    neg = np.zeros(3)

    verified_edges = 0

    for x, y, witness in audit:
        true_edges = set(map(tuple, y["true_edges"]))

        for edge, hits in witness.items():
            verified_edges += 1
            h = np.asarray(hits, dtype=float)

            if edge in true_edges:
                tp += h
                pos += 1
            else:
                tn += h
                neg += 1

    if verified_edges == 0:
        return {
            "tpr": [.5] * 3,
            "fpr": [.5] * 3,
            "verified_edges": 0,
            "shift_detectable": False
        }

    # Beta(2,2) prior shrinkage
    tpr = (tp + 2) / (pos + 4)
    fpr = (tn + 2) / (neg + 4)

    return {
        "tpr": tpr.tolist(),
        "fpr": fpr.tolist(),
        "verified_edges": verified_edges,
        "shift_detectable": True
    }


def reliability_report(
    estimate, scenario, seed
):
    target_tpr, target_fpr = SCENARIOS[scenario]
    rows = []

    for j in range(3):
        tpr = estimate["tpr"][j]
        fpr = estimate["fpr"][j]

        rows.append({
            "seed": seed,
            "scenario": scenario,
            "channel": j,
            "verified_edges": estimate["verified_edges"],
            "estimated_tpr": tpr,
            "estimated_fpr": fpr,
            "estimated_discrimination": tpr - fpr,
            "inverted_detected": int(
                estimate["shift_detectable"]
                and tpr < fpr
            ),
            "true_tpr": (
                target_tpr[j] if target_tpr else float("nan")
            ),
            "true_fpr": (
                target_fpr[j] if target_fpr else float("nan")
            ),
            "tpr_error": (
                abs(tpr-target_tpr[j])
                if target_tpr else float("nan")
            ),
            "fpr_error": (
                abs(fpr-target_fpr[j])
                if target_fpr else float("nan")
            ),
        })

    return rows


# ======================================================
# AY3: Constrained Bayesian-style likelihood inference
# ======================================================

def infer(
    x, witness, estimate,
    fixed=False
):
    worlds, critical = AU.candidate_worlds(x)

    if len(worlds) == 1:
        origin = tuple(sorted(
            AU.V71.origin(
                x["nodes"], worlds[0], x["target"]
            )
        ))
        return {origin: 1.0}, {
            tuple(e): 1.0 for e in worlds[0]
        }

    if fixed:
        tpr, fpr = SCENARIOS["original"]
    else:
        tpr = estimate["tpr"]
        fpr = estimate["fpr"]

    # No observed-edge reliability assumption:
    # candidate worlds get an equal structural prior.
    scores = []

    for world in worlds:
        existing = set(map(tuple, world))
        loglike = 0.0

        for edge in critical:
            if edge not in witness:
                continue

            for j, hit in enumerate(witness[edge]):
                p = (
                    tpr[j] if edge in existing
                    else fpr[j]
                )
                p = float(np.clip(p, 1e-6, 1-1e-6))
                loglike += (
                    math.log(p) if hit
                    else math.log1p(-p)
                )

        scores.append(loglike)

    scores = np.asarray(scores)
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()

    origins = defaultdict(float)
    edges = defaultdict(float)

    for world, weight in zip(worlds, weights):
        origin = tuple(sorted(
            AU.V71.origin(
                x["nodes"], world, x["target"]
            )
        ))

        origins[origin] += float(weight)

        for edge in world:
            edges[tuple(edge)] += float(weight)

    return dict(origins), dict(edges)


def posterior_rows(
    dataset, estimate, seed, scenario,
    method, dataset_name
):
    rows = []
    edge_rows = []

    for x, y, witness in dataset:
        origin_post, edge_post = infer(
            x, witness, estimate,
            fixed=(method == "fixed_reliability")
        )

        ranking = sorted(
            origin_post.items(),
            key=lambda z: (-z[1], z[0])
        )

        best, confidence = ranking[0]
        truth = tuple(sorted(y["gold"]))

        marginals = defaultdict(float)
        for origin, p in origin_post.items():
            for n in origin:
                marginals[n] += p

        rows.append({
            "seed": seed,
            "scenario": scenario,
            "dataset": dataset_name,
            "method": method,
            "family": y["family"],
            "case_id": x["case_id"],
            "condition": y["condition"],
            "gold": "|".join(truth),
            "prediction": "|".join(best),
            "correct": int(best == truth),
            "confidence": float(confidence),
            "has_witness": int(bool(witness)),
            "node_marginals": json.dumps(marginals),
            "origin_count": len(truth),
            "world_count": len(AU.candidate_worlds(x)[0]),
        })

        true_edges = set(map(tuple, y["true_edges"]))
        _, critical = AU.candidate_worlds(x)

        for edge in critical:
            edge_rows.append({
                "seed": seed,
                "scenario": scenario,
                "dataset": dataset_name,
                "method": method,
                "family": y["family"],
                "condition": y["condition"],
                "gold": int(edge in true_edges),
                "prob": edge_post.get(edge, 0.0),
                "has_witness": int(bool(witness)),
            })

    return rows, edge_rows


# ======================================================
# AY4: Family-disjoint set calibration
# ======================================================

def quantile(scores, alpha):
    ordered = sorted(scores)
    n = len(ordered)
    k = math.ceil((n+1) * (1-alpha))

    if k > n:
        return 1.0

    return float(ordered[max(0, k-1)])


def calibrate_set(calibration, alpha):
    family_scores = defaultdict(list)

    for row in calibration:
        marg = json.loads(row["node_marginals"])
        gold = [
            n for n in row["gold"].split("|") if n
        ]

        score = 1.0 - min(
            marg.get(n, 0.0) for n in gold
        )
        family_scores[row["family"]].append(score)

    scores = [
        max(v) for v in family_scores.values()
    ]

    return quantile(scores, alpha)


def tune_answer(rows, target_risk):
    candidates = []

    for threshold in np.linspace(.5, 1.000001, 201):
        selected = [
            r for r in rows
            if r["confidence"] >= threshold
            and r["origin_count"] == 1
        ]

        coverage = len(selected) / len(rows)

        risk = (
            1 - mean(r["correct"] for r in selected)
            if selected else 0
        )

        if risk <= target_risk:
            candidates.append((
                coverage, -risk, -threshold,
                float(threshold)
            ))

    return (
        max(candidates)[-1]
        if candidates else 1.000001
    )


def decisions(rows, threshold, q, max_set):
    output = []

    for original in rows:
        r = dict(original)

        marginals = json.loads(r["node_marginals"])
        cutoff = max(0., 1.-q)

        candidate = sorted(
            n for n, p in marginals.items()
            if p >= cutoff-1e-12
        )

        if not candidate and marginals:
            candidate = [
                max(marginals, key=marginals.get)
            ]

        gold = set(r["gold"].split("|"))

        r["candidate"] = "|".join(candidate)
        r["candidate_size"] = len(candidate)
        r["candidate_hit"] = int(
            gold.issubset(set(candidate))
        )

        if (
            r["origin_count"] == 1
            and len(candidate) == 1
            and r["confidence"] >= threshold
        ):
            r["action"] = "ANSWER"
        elif 1 <= len(candidate) <= max_set:
            r["action"] = "CANDIDATE_SET"
        else:
            r["action"] = "ABSTAIN"

        output.append(r)

    return output


def summarize_decisions(rows):
    result = []

    for key, group_rows in group(
        rows, ("scenario", "dataset", "method", "condition")
    ).items():
        scenario, dataset, method, condition = key

        answered = [
            r for r in group_rows
            if r["action"] == "ANSWER"
        ]
        sets = [
            r for r in group_rows
            if r["action"] == "CANDIDATE_SET"
        ]

        result.append({
            "scenario": scenario,
            "dataset": dataset,
            "method": method,
            "condition": condition,
            "n": len(group_rows),
            "forced_exact": mean(
                r["correct"] for r in group_rows
            ),
            "answer_coverage": len(answered)/len(group_rows),
            "answer_risk": (
                1-mean(r["correct"] for r in answered)
                if answered else float("nan")
            ),
            "set_coverage": len(sets)/len(group_rows),
            "set_recall": mean(
                r["candidate_hit"] for r in sets
            ),
            "set_size": mean(
                r["candidate_size"] for r in sets
            ),
            "abstention": mean(
                r["action"] == "ABSTAIN"
                for r in group_rows
            ),
        })

    return result


def edge_summary(rows):
    results = []
    for key, group_rows in group(
        rows, ("scenario", "dataset", "method")
    ).items():
        y = np.asarray(
            [r["gold"] for r in group_rows]
        )
        p = np.asarray(
            [r["prob"] for r in group_rows]
        )

        from sklearn.metrics import (
            average_precision_score,
            brier_score_loss,
        )

        results.append({
            "scenario": key[0],
            "dataset": key[1],
            "method": key[2],
            "edges": len(y),
            "ap": (
                average_precision_score(y, p)
                if len(set(y)) > 1 else float("nan")
            ),
            "brier": brier_score_loss(y, p),
        })

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", default="results/mug_e7ay"
    )
    parser.add_argument(
        "--seeds", default="1109,1117,1123,1139,1151"
    )
    parser.add_argument(
        "--ood-families", type=int, default=45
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

    if not 0 < args.alpha < 1:
        raise ValueError("alpha must be within (0,1)")

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    train = AU.read_id("train")
    val = AU.read_id("val")
    test = AU.read_id("test")

    assert {
        y["family"] for x, y in train
    }.isdisjoint({
        y["family"] for x, y in val
    })

    assert {
        y["family"] for x, y in val
    }.isdisjoint({
        y["family"] for x, y in test
    })

    ood = [
        (AU.visible(x), y)
        for x, y in AU.AS.generate_ood(
            AU.V71, args.ood_families, 987654
        )
    ]

    seeds = [
        int(s) for s in args.seeds.split(",")
    ]

    all_reliability = []
    all_decisions = []
    all_edges = []
    all_thresholds = []

    for seed in seeds:
        print(
            f"\n========== E7-AY SEED {seed} ==========",
            flush=True
        )

        audit_raw, tune_raw, cal_raw = (
            split_validation(val, seed)
        )

        for scenario in SCENARIOS:
            audit = prepare(
                audit_raw, seed, scenario,
                args.silent_rate
            )
            tune = prepare(
                tune_raw, seed, scenario,
                args.silent_rate
            )
            cal = prepare(
                cal_raw, seed, scenario,
                args.silent_rate
            )

            test_data = prepare(
                test, seed, scenario,
                args.silent_rate
            )
            ood_data = prepare(
                ood, seed, scenario,
                args.silent_rate
            )

            estimated = estimate_reliability(audit)

            all_reliability.extend(
                reliability_report(
                    estimated, scenario, seed
                )
            )

            for method in (
                "fixed_reliability",
                "audited_reliability",
            ):
                tune_rows, _ = posterior_rows(
                    tune, estimated, seed,
                    scenario, method, "tune"
                )
                cal_rows, _ = posterior_rows(
                    cal, estimated, seed,
                    scenario, method, "cal"
                )

                threshold = tune_answer(
                    tune_rows, args.target_risk
                )
                q = calibrate_set(
                    cal_rows, args.alpha
                )

                all_thresholds.append({
                    "seed": seed,
                    "scenario": scenario,
                    "method": method,
                    "answer_threshold": threshold,
                    "conformal_q": q,
                    "audit_families": len({
                        y["family"] for x, y, w in audit
                    }),
                    "tune_families": len({
                        y["family"] for x, y, w in tune
                    }),
                    "cal_families": len({
                        y["family"] for x, y, w in cal
                    }),
                })

                for dataset_name, dataset, max_set in (
                    ("test", test_data, 2),
                    ("ood", ood_data, 3),
                ):
                    rows, edges = posterior_rows(
                        dataset, estimated, seed,
                        scenario, method, dataset_name
                    )

                    all_decisions.extend(
                        decisions(
                            rows, threshold, q, max_set
                        )
                    )
                    all_edges.extend(edges)

            print(
                f"[SCENARIO DONE] seed={seed} "
                f"scenario={scenario} "
                f"audited_edges={estimated['verified_edges']} "
                f"TPR={np.round(estimated['tpr'], 3)} "
                f"FPR={np.round(estimated['fpr'], 3)}",
                flush=True
            )

        save_csv(
            out / "ay_reliability.csv",
            all_reliability
        )
        save_csv(
            out / "ay_decisions.csv",
            all_decisions
        )
        save_csv(
            out / "ay_edges.csv",
            all_edges
        )
        save_csv(
            out / "ay_thresholds.csv",
            all_thresholds
        )

        print(f"[SEED COMPLETE] {seed}", flush=True)

    save_csv(
        out / "ay_origin_summary.csv",
        summarize_decisions(all_decisions)
    )
    save_csv(
        out / "ay_edge_summary.csv",
        edge_summary(all_edges)
    )

    print("\n========== E7-AY RELIABILITY ==========")
    for r in all_reliability:
        if r["channel"] == 0:
            print(r)

    print("\n========== E7-AY ORIGIN ==========")
    for r in summarize_decisions(all_decisions):
        print(r)

    print("\nLIMITATIONS:")
    print("- Synthetic witnesses and verified audit labels.")
    print("- Reliability is shared per scenario/channel.")
    print("- Known constrained possible-world family.")
    print("- Conditional-independence approximation.")
    print("- Risk thresholds are empirical only.")
    print("- Conformal guarantee needs exchangeable families.")
    print("- OOD has no formal ID coverage guarantee.")

    print("\n[DONE] E7-AY", flush=True)


if __name__ == "__main__":
    main()
