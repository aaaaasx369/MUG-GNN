#!/usr/bin/env python3
"""
E7-AX Shortcut & Robustness Audit

Five audits:
  AX1 Training corruption prevalence
  AX2 False-observed-edge weight ablation
  AX3 Conflict-feature ablation
  AX4 Witness reliability shift
  AX5 No-witness observational equivalence

Controlled V7.1 synthetic benchmark.
Test families remain fixed across all experiments.

Required:
  scripts/75_mug_e7au_av_aw.py
  results/mug_e7ao/data/v71_*.json

All thresholds are selected on Validation only.
No test gold labels are used in inference.
"""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]

import importlib.util

SPEC = importlib.util.spec_from_file_location(
    "mug_au",
    ROOT / "scripts/75_mug_e7au_av_aw.py"
)
AU = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AU)


def stable_random(*parts):
    digest = hashlib.sha256(
        "|".join(map(str, parts)).encode()
    ).digest()

    return random.Random(
        int.from_bytes(digest[:8], "big")
    )


def save_csv(path, rows):
    if not rows:
        return

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def load_split(split):
    return AU.read_id(split)


# ========================================================
# Witness generation
# ========================================================

SCENARIOS = {
    "original": {
        "sensitivity": (.90, .75, .80),
        "false_rate": (.07, .20, .15),
    },
    "weak": {
        "sensitivity": (.65, .60, .65),
        "false_rate": (.35, .30, .35),
    },
    "inverted": {
        "sensitivity": (.35, .40, .35),
        "false_rate": (.65, .60, .65),
    },
    "none": {
        "sensitivity": (0.0, 0.0, 0.0),
        "false_rate": (0.0, 0.0, 0.0),
    },
}


def witness_for(
    x, y, seed, scenario,
    silent_rate=0.30,
):
    worlds, critical = AU.candidate_worlds(x)

    if not critical or scenario == "none":
        return {}

    is_silent = stable_random(
        "availability", seed, y["family"]
    ).random() < silent_rate

    if is_silent:
        return {}

    config = SCENARIOS[scenario]
    truth = set(map(tuple, y["true_edges"]))

    records = {}

    for edge in critical:
        hits = []

        for ch in range(3):
            p = (
                config["sensitivity"][ch]
                if edge in truth
                else config["false_rate"][ch]
            )

            u = stable_random(
                "witness", seed, y["family"],
                y["side"], edge[0], edge[1], ch
            ).random()

            hits.append(int(u < p))

        records[edge] = tuple(hits)

    return records


def prepare(records, seed, scenario, silent_rate):
    return [
        (
            x, y,
            witness_for(
                x, y, seed, scenario, silent_rate
            )
        )
        for x, y in records
    ]


# ========================================================
# AX1 Corruption prevalence
# ========================================================

def sample_training(
    records, seed, corruption_rate,
    missing_rate=0.20,
):
    """
    One condition per family/side, plus uninformative
    singleton. Keeps family/side examples from being
    duplicated under informative and corrupted labels.

    corruption_rate is conditional on not selecting
    the fixed missing_rate.
    """
    by_key = defaultdict(dict)
    singles = {}

    for x, y in records:
        if y["condition"] == "uninformative":
            singles[y["family"]] = (x, y)
        else:
            key = (y["family"], str(y["side"]))
            by_key[key][y["condition"]] = (x, y)

    selected = []
    counts = Counter()

    for key, cases in sorted(by_key.items()):
        if not all(
            condition in cases
            for condition in (
                "informative", "missing", "corrupted"
            )
        ):
            raise RuntimeError(
                f"Incomplete training triplet: {key}"
            )

        r = stable_random(
            "train_sample", seed, *key
        )
        u = r.random()

        if u < missing_rate:
            condition = "missing"
        else:
            v = (u - missing_rate) / (
                1.0 - missing_rate
            )
            condition = (
                "corrupted"
                if v < corruption_rate
                else "informative"
            )

        selected.append(cases[condition])
        counts[condition] += 1

    selected.extend(singles.values())
    counts["uninformative"] = len(singles)

    return selected, counts


# ========================================================
# AX2/AX3 Features and models
# ========================================================

def features(x, edge, witness):
    return AU.features(x, edge, witness)


FEATURE_SETS = {
    "evidence_only": [1, 2, 3, 4, 5, 8],
    "no_conflict": [0, 1, 2, 3, 4, 5, 8],
    "conflict": list(range(9)),
}


VARIANTS = {
    "evidence_weighted": (
        "evidence_only", True
    ),
    "combined_weighted": (
        "no_conflict", True
    ),
    "conflict_weighted": (
        "conflict", True
    ),
    "conflict_unweighted": (
        "conflict", False
    ),
    "observed_only": (
        None, False
    ),
}


def fit_model(records, variant, seed):
    feature_name, weighted = VARIANTS[variant]

    if feature_name is None:
        return None

    X, Y, W = [], [], []

    for x, y, witness in records:
        _, critical = AU.candidate_worlds(x)

        true_edges = set(
            map(tuple, y["true_edges"])
        )
        observed = set(
            map(tuple, x["observed_edges"])
        )

        for edge in critical:
            truth = int(edge in true_edges)
            obs = int(edge in observed)

            X.append(features(x, edge, witness))
            Y.append(truth)

            if not weighted:
                weight = 1.0
            elif truth and not obs:
                weight = 2.0
            elif not truth and obs:
                weight = 4.0
            else:
                weight = 1.0

            W.append(weight)

    X = np.asarray(X)
    Y = np.asarray(Y)
    W = np.asarray(W)

    if len(set(Y)) != 2:
        raise RuntimeError(
            "Training labels contain only one class"
        )

    cols = FEATURE_SETS[feature_name]

    model = LogisticRegression(
        C=0.7,
        max_iter=1800,
        random_state=seed,
    )

    model.fit(
        X[:, cols],
        Y,
        sample_weight=W
    )

    return model, cols


def predict_probabilities(
    model, variant, features_matrix
):
    if variant == "observed_only":
        return features_matrix[:, 0].astype(float)

    estimator, columns = model

    return estimator.predict_proba(
        features_matrix[:, columns]
    )[:, 1]


# ========================================================
# Efficient case cache
# ========================================================

def build_cache(dataset):
    rows = []
    feature_vectors = []
    offsets = []
    cursor = 0

    for x, y, witness in dataset:
        worlds, critical = AU.candidate_worlds(x)

        truth = set(map(tuple, y["true_edges"]))
        observed = set(
            map(tuple, x["observed_edges"])
        )

        for edge in critical:
            feature_vectors.append(
                features(x, edge, witness)
            )
            rows.append({
                "case_id": x["case_id"],
                "family": y["family"],
                "condition": y["condition"],
                "side": str(y["side"]),
                "edge": edge,
                "gold": int(edge in truth),
                "observed": int(edge in observed),
                "has_witness": int(bool(witness)),
            })

        offsets.append((
            cursor,
            cursor + len(critical),
            worlds,
            critical,
            x,
            y,
            witness,
        ))

        cursor += len(critical)

    if not feature_vectors:
        raise RuntimeError(
            "No critical edge candidates found"
        )

    return (
        np.asarray(
            feature_vectors,
            dtype=np.float64
        ),
        rows,
        offsets,
    )


def tune_threshold(
    probabilities, edge_rows,
    min_missing_recall=0.85,
):
    """
    Select threshold on VALIDATION:
    minimize false observed acceptance,
    subject to minimum missing true edge recall.

    If infeasible, maximize missing recall first.
    """
    missing = np.array([
        i for i, r in enumerate(edge_rows)
        if r["gold"] == 1 and r["observed"] == 0
    ], dtype=int)

    false_obs = np.array([
        i for i, r in enumerate(edge_rows)
        if r["gold"] == 0 and r["observed"] == 1
    ], dtype=int)

    if not len(missing) or not len(false_obs):
        raise RuntimeError(
            "Validation lacks missing/false observed edges"
        )

    feasible = []
    fallback = []

    for threshold in np.linspace(
        .05, .95, 91
    ):
        miss = float(np.mean(
            probabilities[missing] >= threshold
        ))
        far = float(np.mean(
            probabilities[false_obs] >= threshold
        ))

        if miss >= min_missing_recall:
            feasible.append((
                far, -miss, -threshold,
                float(threshold)
            ))

        fallback.append((
            -miss, far, -threshold,
            float(threshold)
        ))

    if feasible:
        return min(feasible)[-1], True

    return min(fallback)[-1], False


# ========================================================
# Edge and downstream origin metrics
# ========================================================

def origin_from_edge_probs(
    worlds, critical, edge_probs, x
):
    if len(worlds) == 1:
        origin = tuple(sorted(
            AU.V71.origin(
                x["nodes"],
                worlds[0],
                x["target"]
            )
        ))
        return origin, 1.0

    scores = []

    for world in worlds:
        world_edges = set(map(tuple, world))
        score = 0.0

        for edge, p in zip(critical, edge_probs):
            p = float(np.clip(
                p, 1e-6, 1 - 1e-6
            ))
            score += (
                math.log(p)
                if edge in world_edges
                else math.log1p(-p)
            )

        scores.append(score)

    scores = np.asarray(scores)
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()

    origin_weights = defaultdict(float)

    for world, weight in zip(worlds, weights):
        origin = tuple(sorted(
            AU.V71.origin(
                x["nodes"], world, x["target"]
            )
        ))
        origin_weights[origin] += float(weight)

    predicted = max(
        origin_weights,
        key=lambda k: (origin_weights[k], k)
    )

    return predicted, origin_weights[predicted]


def evaluate(
    cache, probabilities, threshold,
    seed, contamination, variant,
    scenario, split
):
    matrix, edge_rows, offsets = cache

    pred_edge = probabilities >= threshold

    categories = {
        "tp_observed": [],
        "missing_true": [],
        "false_observed": [],
        "tn_unobserved": [],
    }

    for i, row in enumerate(edge_rows):
        if row["gold"] and row["observed"]:
            cat = "tp_observed"
        elif row["gold"]:
            cat = "missing_true"
        elif row["observed"]:
            cat = "false_observed"
        else:
            cat = "tn_unobserved"
        categories[cat].append(i)

    groups = defaultdict(list)

    for i, row in enumerate(edge_rows):
        groups[row["condition"]].append(i)

    def cat_rate(category):
        idx = categories[category]
        return (
            float(np.mean(pred_edge[idx]))
            if idx else float("nan")
        )

    y = np.array([
        r["gold"] for r in edge_rows
    ])

    result = {
        "seed": seed,
        "train_corruption": contamination,
        "variant": variant,
        "scenario": scenario,
        "split": split,
        "n_edges": len(edge_rows),
        "edge_ap": (
            float(average_precision_score(
                y, probabilities
            ))
            if len(set(y)) > 1 else float("nan")
        ),
        "edge_f1": float(
            f1_score(y, pred_edge)
        ),
        "brier": float(
            brier_score_loss(
                y, probabilities
            )
        ),
        "missing_recall": cat_rate("missing_true"),
        "false_edge_accept": cat_rate("false_observed"),
        "false_edge_reject": (
            1 - cat_rate("false_observed")
        ),
        "tp_recall": cat_rate("tp_observed"),
        "tn_false_accept": cat_rate("tn_unobserved"),
        "threshold": threshold,
        "witness_coverage": float(np.mean([
            r["has_witness"] for r in edge_rows
        ])),
    }

    case_results = []

    for begin, end, worlds, critical, x, y, witness in offsets:
        pred, conf = origin_from_edge_probs(
            worlds,
            critical,
            probabilities[begin:end],
            x,
        )

        true_origin = tuple(sorted(y["gold"]))

        case_results.append({
            "seed": seed,
            "train_corruption": contamination,
            "variant": variant,
            "scenario": scenario,
            "split": split,
            "family": y["family"],
            "case_id": x["case_id"],
            "condition": y["condition"],
            "has_witness": int(bool(witness)),
            "gold": "|".join(true_origin),
            "prediction": "|".join(pred),
            "correct": int(pred == true_origin),
            "confidence": conf,
        })

    for condition, records in defaultdict_list(
        case_results,
        "condition"
    ).items():
        result[f"origin_{condition}"] = mean(
            r["correct"] for r in records
        )

    result["origin_all"] = mean(
        r["correct"] for r in case_results
    )

    result["origin_witness"] = mean(
        r["correct"] for r in case_results
        if r["has_witness"]
    )

    result["origin_no_witness"] = mean(
        r["correct"] for r in case_results
        if not r["has_witness"]
    )

    return result, case_results


def defaultdict_list(rows, key):
    groups = defaultdict(list)

    for r in rows:
        groups[r[key]].append(r)

    return groups


# ========================================================
# AX5 Identifiability / no-witness symmetry
# ========================================================

def observable_signature(x, witness):
    data = {
        "nodes": x["nodes"],
        "target": x["target"],
        "observed_edges": sorted(
            sorted(e) if False else list(e)
            for e in x["observed_edges"]
        ),
        "witnesses": sorted([
            [a, b, list(hits)]
            for (a, b), hits in witness.items()
        ]),
    }

    return hashlib.sha256(
        json.dumps(
            data,
            sort_keys=True,
            ensure_ascii=False
        ).encode()
    ).hexdigest()


def symmetry_audit(dataset, seed, name):
    groups = defaultdict(list)

    for x, y, witness in dataset:
        if witness:
            continue

        key = observable_signature(x, witness)
        groups[key].append(y)

    ambiguous = []
    total = 0
    max_correct = 0
    multigold_cases = 0

    for key, labels in groups.items():
        origins = [
            "|".join(sorted(y["gold"]))
            for y in labels
        ]

        counter = Counter(origins)

        total += len(labels)
        max_correct += max(counter.values())

        if len(counter) > 1:
            multigold_cases += len(labels)
            ambiguous.append({
                "seed": seed,
                "dataset": name,
                "observable_signature": key[:16],
                "cases": len(labels),
                "distinct_gold": len(counter),
                "best_identical_input_accuracy": (
                    max(counter.values()) / len(labels)
                ),
            })

    summary = {
        "seed": seed,
        "dataset": name,
        "no_witness_cases": total,
        "ambiguous_cases": multigold_cases,
        "ambiguous_fraction": (
            multigold_cases / total
            if total else float("nan")
        ),
        "oracle_ambiguity_ceiling": (
            max_correct / total
            if total else float("nan")
        ),
    }

    return summary, ambiguous


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out",
        default="results/mug_e7ax"
    )
    parser.add_argument(
        "--seeds",
        default="1109,1117,1123,1139,1151"
    )
    parser.add_argument(
        "--corruptions",
        default="0.10,0.30,0.50,0.70"
    )
    parser.add_argument(
        "--silent-rate",
        type=float, default=.30
    )
    parser.add_argument(
        "--min-missing-recall",
        type=float, default=.85
    )

    args = parser.parse_args()

    seeds = [
        int(z) for z in args.seeds.split(",")
    ]
    corruptions = [
        float(z) for z in args.corruptions.split(",")
    ]

    assert all(
        0 <= z <= 1 for z in corruptions
    )

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    raw = {
        split: load_split(split)
        for split in (
            "train", "val", "test"
        )
    }

    families = {
        split: {
            y["family"] for x, y in records
        }
        for split, records in raw.items()
    }

    assert families["train"].isdisjoint(
        families["val"]
    )
    assert families["train"].isdisjoint(
        families["test"]
    )
    assert families["val"].isdisjoint(
        families["test"]
    )

    all_results = []
    all_cases = []
    all_samples = []
    all_symmetry = []
    all_ambiguities = []

    for seed in seeds:
        print(
            f"\n========== SEED {seed} ==========",
            flush=True
        )

        validation = prepare(
            raw["val"], seed,
            "original", args.silent_rate
        )
        val_cache = build_cache(validation)

        test_scenarios = {}

        for scenario in SCENARIOS:
            test_data = prepare(
                raw["test"], seed,
                scenario, args.silent_rate
            )
            test_scenarios[scenario] = (
                test_data,
                build_cache(test_data)
            )

        # Identifiability is a property of the visible
        # dataset, independent of the fitted model.
        summary, ambiguous = symmetry_audit(
            test_scenarios["none"][0],
            seed,
            "V7.1_test_no_witness"
        )

        all_symmetry.append(summary)
        all_ambiguities.extend(ambiguous)

        print(
            "[AX5]",
            summary,
            flush=True
        )

        for contamination in corruptions:
            train_raw, counts = sample_training(
                raw["train"], seed,
                contamination
            )

            training = prepare(
                train_raw, seed,
                "original", args.silent_rate
            )

            all_samples.append({
                "seed": seed,
                "train_corruption": contamination,
                **dict(counts)
            })

            print(
                "[AX1] corruption=",
                contamination,
                "sample counts=",
                dict(counts),
                flush=True
            )

            for variant in VARIANTS:
                model = fit_model(
                    training,
                    variant,
                    seed
                )

                v_probs = predict_probabilities(
                    model, variant,
                    val_cache[0]
                )

                threshold, feasible = tune_threshold(
                    v_probs,
                    val_cache[1],
                    args.min_missing_recall
                )

                for scenario, (
                    test_data, test_cache
                ) in test_scenarios.items():

                    probs = predict_probabilities(
                        model, variant,
                        test_cache[0]
                    )

                    metrics, cases = evaluate(
                        test_cache,
                        probs,
                        threshold,
                        seed,
                        contamination,
                        variant,
                        scenario,
                        "test"
                    )

                    metrics["val_recall_constraint_feasible"] = (
                        int(feasible)
                    )

                    all_results.append(metrics)
                    all_cases.extend(cases)

                print(
                    "[MODEL]",
                    f"seed={seed}",
                    f"corruption={contamination}",
                    variant,
                    f"threshold={threshold:.3f}",
                    f"feasible={feasible}",
                    flush=True
                )

        # Save after each seed.
        save_csv(
            out / "ax_metrics.csv",
            all_results
        )
        save_csv(
            out / "ax_origin_predictions.csv",
            all_cases
        )
        save_csv(
            out / "ax_training_counts.csv",
            all_samples
        )
        save_csv(
            out / "ax_symmetry.csv",
            all_symmetry
        )
        save_csv(
            out / "ax_ambiguous_inputs.csv",
            all_ambiguities
        )

        print(
            f"[SEED COMPLETE] {seed}",
            flush=True
        )

    print(
        "\n========== E7-AX SUMMARY ==========",
        flush=True
    )

    for variant in VARIANTS:
        subset = [
            r for r in all_results
            if r["variant"] == variant
            and r["scenario"] == "original"
        ]

        print({
            "variant": variant,
            "missing_recall": mean(
                r["missing_recall"] for r in subset
            ),
            "false_edge_accept": mean(
                r["false_edge_accept"] for r in subset
            ),
            "origin_all": mean(
                r["origin_all"] for r in subset
            ),
        }, flush=True)

    print("\nLIMITATIONS:")
    print("- Synthetic numeric provenance only.")
    print("- Test families fixed across seeds.")
    print("- Witnesses generated from true graph.")
    print("- Candidate worlds have known constraints.")
    print("- Prevalence sweep is observational.")
    print("- Same-score ties do not imply identifiability.")
    print("- Validation edge threshold is not a")
    print("  formal generalization guarantee.")
    print("- No GraphSAGE retraining in E7-AX.")
    print("\n[DONE] E7-AX", flush=True)


if __name__ == "__main__":
    main()
