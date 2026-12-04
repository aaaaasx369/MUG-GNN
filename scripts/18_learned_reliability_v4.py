import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

CONDITIONS = [
    "identifiable",
    "partial",
    "unidentifiable",
]
METHODS = [
    "earliest",
    "citation_hard",
    "uniform",
    "learned_reliability",
]
EPS = 1e-12


def load(split):
    path = DATA / f"benchmark_v4_{split}.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


train = load("train")
val = load("val")
test = load("test")


def check_split_integrity():
    group_sets = {}

    for split, items in [
        ("train", train),
        ("val", val),
        ("test", test),
    ]:
        groups = {x["group_id"] for x in items}
        group_sets[split] = groups

        for item in items:
            assert item["gold_target_origin"] in ("A", "B")

    assert group_sets["train"].isdisjoint(
        group_sets["val"]
    )
    assert group_sets["train"].isdisjoint(
        group_sets["test"]
    )
    assert group_sets["val"].isdisjoint(
        group_sets["test"]
    )

    # Paired unidentifiable samples stay together.
    for split, items in [
        ("train", train),
        ("val", val),
        ("test", test),
    ]:
        pairs = defaultdict(list)

        for item in items:
            if item["condition"] == "unidentifiable":
                pairs[item["group_id"]].append(item)

        for group in pairs.values():
            assert len(group) == 2
            assert (
                group[0]["observed"]
                == group[1]["observed"]
            )
            assert {
                x["gold_target_origin"]
                for x in group
            } == {"A", "B"}

    print("[PASS] Group-level split integrity")


def get_features(case):
    obs = case["observed"]
    signal = obs["citation_signal"]

    return (
        signal["reliability"],
        signal["source"] or "NONE"
    )


class ReliabilityEstimator:
    def __init__(self):
        self.counts = defaultdict(
            lambda: [0, 0]
        )

    def fit(self, cases):
        # Training data only.
        for case in cases:
            key = get_features(case)
            label_a = (
                case["gold_target_origin"] == "A"
            )

            self.counts[key][0] += int(label_a)
            self.counts[key][1] += 1

        return self

    def predict_proba_a(self, case):
        key = get_features(case)
        n_a, n_total = self.counts[key]

        # Laplace smoothing.
        return (n_a + 1) / (n_total + 2)

    def print_counts(self):
        print("\n========== TRAIN COUNTS ==========")
        print(
            f"{'Condition':<18}"
            f"{'Hint':<8}"
            f"{'A':>6}{'N':>6}{'P(A)':>10}"
        )

        for key in sorted(self.counts):
            n_a, n_total = self.counts[key]
            p = (n_a + 1) / (n_total + 2)

            print(
                f"{key[0]:<18}"
                f"{key[1]:<8}"
                f"{n_a:6d}"
                f"{n_total:6d}"
                f"{p:10.4f}"
            )


estimator = ReliabilityEstimator().fit(train)


def probability_a(case, method):
    condition, hint = get_features(case)

    if method == "earliest":
        return 1.0

    if method == "uniform":
        return 0.5

    if method == "citation_hard":
        if hint == "A":
            return 1.0
        if hint == "B":
            return 0.0
        return 1.0

    if method == "learned_reliability":
        return estimator.predict_proba_a(case)

    raise ValueError(method)


def predictions_df(cases, split, method):
    records = []

    for case in cases:
        p_a = probability_a(case, method)
        gold_a = int(
            case["gold_target_origin"] == "A"
        )

        pred_a = int(p_a >= 0.5)
        confidence = max(p_a, 1 - p_a)

        clipped = np.clip(p_a, EPS, 1 - EPS)

        loss = -(
            gold_a * math.log(clipped)
            + (1 - gold_a) * math.log(1 - clipped)
        )

        records.append({
            "split": split,
            "method": method,
            "group_id": case["group_id"],
            "condition": case["condition"],
            "hint": get_features(case)[1],
            "gold_a": gold_a,
            "p_A": p_a,
            "confidence": confidence,
            "correct": int(pred_a == gold_a),
            "brier": (p_a - gold_a) ** 2,
            "log_loss": loss,
        })

    return pd.DataFrame(records)


def selective_metrics(df, threshold):
    accepted = df[
        df["confidence"] >= threshold
    ]

    coverage = len(accepted) / len(df)

    if len(accepted) == 0:
        return coverage, float("nan")

    accuracy = accepted["correct"].mean()
    return coverage, float(accuracy)


def select_threshold(val_df, max_risk=0.20):
    """
    Select threshold on validation only.

    Optimize coverage subject to selective
    error rate <= max_risk.

    This is empirical validation risk,
    NOT a statistical guarantee on test risk.
    """
    thresholds = sorted(
        {0.5, 1.000001}
        | set(val_df["confidence"].tolist())
    )

    candidates = []

    for threshold in thresholds:
        cov, acc = selective_metrics(
            val_df, threshold
        )

        if cov == 0:
            continue

        risk = 1 - acc

        if risk <= max_risk:
            candidates.append(
                (cov, threshold, risk)
            )

    if not candidates:
        return 1.000001

    # Highest coverage, then smallest risk.
    best = max(
        candidates,
        key=lambda row: (
            row[0], -row[2], row[1]
        )
    )

    return best[1]


def calibration_ece(df, n_bins=5):
    """
    ECE for probability P(A), not
    selective confidence calibration.
    """
    boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        low = boundaries[i]
        high = boundaries[i + 1]

        if i == n_bins - 1:
            part = df[
                (df["p_A"] >= low)
                & (df["p_A"] <= high)
            ]
        else:
            part = df[
                (df["p_A"] >= low)
                & (df["p_A"] < high)
            ]

        if part.empty:
            continue

        empirical = part["gold_a"].mean()
        predicted = part["p_A"].mean()

        ece += (
            len(part) / len(df)
        ) * abs(empirical - predicted)

    return float(ece)


def summary_row(df, threshold):
    coverage, accepted_acc = selective_metrics(
        df, threshold
    )

    return {
        "split": df["split"].iloc[0],
        "method": df["method"].iloc[0],
        "condition": "ALL",
        "n": len(df),
        "accuracy": df["correct"].mean(),
        "brier": df["brier"].mean(),
        "log_loss": df["log_loss"].mean(),
        "ece_5bins": calibration_ece(df),
        "threshold": threshold,
        "coverage": coverage,
        "accepted_accuracy": accepted_acc,
    }


def main():
    check_split_integrity()
    estimator.print_counts()

    rows = []
    details = []
    thresholds = {}

    for method in METHODS:
        val_pred = predictions_df(
            val, "val", method
        )

        threshold = select_threshold(
            val_pred, max_risk=0.20
        )
        thresholds[method] = threshold

        for split, cases in [
            ("val", val),
            ("test", test),
        ]:
            df = predictions_df(
                cases, split, method
            )
            details.append(df)

            rows.append(
                summary_row(df, threshold)
            )

            for condition in CONDITIONS:
                part = df[
                    df["condition"] == condition
                ]

                rows.append(
                    {
                        **summary_row(
                            part, threshold
                        ),
                        "condition": condition,
                    }
                )

    summary = pd.DataFrame(rows)
    detail = pd.concat(
        details, ignore_index=True
    )

    summary.to_csv(
        OUT / "v4_learned_reliability_summary.csv",
        index=False
    )

    detail.to_csv(
        OUT / "v4_learned_reliability_details.csv",
        index=False
    )

    print("\n========== VALIDATION THRESHOLDS ==========")
    for method, threshold in thresholds.items():
        print(
            f"{method:<22} "
            f"threshold={threshold:.6f}"
        )

    cols = [
        "method",
        "condition",
        "n",
        "accuracy",
        "brier",
        "log_loss",
        "ece_5bins",
        "coverage",
        "accepted_accuracy",
    ]

    print("\n========== TEST RESULTS ==========")
    print(
        summary[
            summary["split"] == "test"
        ][cols].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n========== KEY SANITY CHECK ==========")
    ambiguous = summary[
        (summary["split"] == "test")
        & (summary["condition"] == "unidentifiable")
    ]

    assert np.allclose(
        ambiguous["accuracy"].values,
        0.5
    )

    print("[PASS] Unidentifiable pair accuracy = 0.5")
    print("[SAVED] results/v4_learned_reliability_summary.csv")
    print("[SAVED] results/v4_learned_reliability_details.csv")


if __name__ == "__main__":
    main()
