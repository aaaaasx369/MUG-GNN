import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results"
DATA.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261102
RNG = random.Random(SEED)
N_PER_TYPE = 400

TOPICS = [
    ("Revenue may grow.", "Revenue will definitely grow."),
    ("Demand may rise.", "Demand will definitely rise."),
    ("Production may increase.", "Production will definitely increase."),
    ("Sales may improve.", "Sales will definitely improve."),
    ("Expansion may happen.", "Expansion will definitely happen."),
]

CONFIGS = {
    "identifiable": ("direct_quote", 1.0),
    "partial": ("secondary_reference", 0.75),
    "unidentifiable": ("no_reference", 0.5),
}


def make_case(group_id, condition, topic_idx, hint, origin):
    base, changed = TOPICS[topic_idx]
    quality = CONFIGS[condition][0]

    visible = {
        "target": "T",
        "claims": [
            {"id": "S", "time": 1, "text": base},
            {"id": "A", "time": 2, "text": changed},
            {"id": "B", "time": 3, "text": changed},
            {"id": "T", "time": 4, "text": changed},
        ],
        "observed_edges": [["S", "A"], ["S", "B"]],
        "citation": {
            "hint": hint,
            "evidence_quality": quality,
        },
    }

    return {
        "group_id": group_id,
        "condition": condition,
        "observed": visible,
        "gold_target_origin": origin,
        "true_edges": [
            ["S", "A"], ["S", "B"], [origin, "T"]
        ],
    }


def generate_groups():
    groups = defaultdict(list)

    for condition in CONFIGS:
        for i in range(N_PER_TYPE):
            group_id = f"{condition}_{i:05d}"
            topic_idx = RNG.randrange(len(TOPICS))

            if condition == "unidentifiable":
                # Identical visible evidence, opposite labels.
                a = make_case(
                    group_id, condition, topic_idx, None, "A"
                )
                b = make_case(
                    group_id, condition, topic_idx, None, "B"
                )
                assert a["observed"] == b["observed"]
                groups[condition].append([a, b])
                continue

            hint = RNG.choice(["A", "B"])
            correct = RNG.random() < CONFIGS[condition][1]
            origin = (
                hint if correct
                else ("B" if hint == "A" else "A")
            )
            groups[condition].append([
                make_case(
                    group_id, condition, topic_idx, hint, origin
                )
            ])

    return groups


def split_groups(groups):
    splits = {"train": [], "val": [], "test": []}
    # Groups (not individual paired records) are split.
    for condition, items in groups.items():
        RNG.shuffle(items)
        n = len(items)

        a = int(0.70 * n)
        b = int(0.85 * n)

        for split, subset in (
            ("train", items[:a]),
            ("val", items[a:b]),
            ("test", items[b:]),
        ):
            for group in subset:
                splits[split].extend(group)

    for split, cases in splits.items():
        RNG.shuffle(cases)
        path = DATA / f"benchmark_v42_{split}.json"
        path.write_text(
            json.dumps(cases, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[SAVED] {path}: {len(cases)} cases")

    return splits


def features(case):
    citation = case["observed"]["citation"]
    return (
        citation["evidence_quality"],
        citation["hint"] or "NONE",
    )


class ConditionalProbability:
    def __init__(self):
        self.counts = defaultdict(lambda: [0, 0])

    def fit(self, cases):
        for case in cases:
            key = features(case)
            self.counts[key][0] += int(
                case["gold_target_origin"] == "A"
            )
            self.counts[key][1] += 1
        return self

    def probability(self, case):
        count_a, count = self.counts[features(case)]
        return (count_a + 1) / (count + 2)


def score(cases, model, split):
    rows = []
    for case in cases:
        p_a = model.probability(case)
        y = int(case["gold_target_origin"] == "A")
        pred = int(p_a >= 0.5)
        confidence = max(p_a, 1 - p_a)

        p = np.clip(p_a, 1e-12, 1 - 1e-12)
        logloss = -(
            y * math.log(p) + (1 - y) * math.log(1 - p)
        )

        quality, hint = features(case)

        rows.append({
            "split": split,
            "group_id": case["group_id"],
            "condition": case["condition"],
            "quality": quality,
            "hint": hint,
            "gold": y,
            "p_A": p_a,
            "confidence": confidence,
            "correct": int(pred == y),
            "brier": (p_a - y) ** 2,
            "log_loss": logloss,
        })
    return pd.DataFrame(rows)


def selection_metrics(df, threshold):
    selected = df[df["confidence"] >= threshold]
    coverage = len(selected) / len(df)
    accepted_acc = (
        float(selected["correct"].mean())
        if len(selected) else float("nan")
    )
    return coverage, accepted_acc


def choose_threshold(val, max_empirical_risk=0.20):
    # Select on validation only. No test tuning.
    thresholds = sorted(
        set(val["confidence"].tolist()) | {0.5, 1.000001}
    )

    candidates = []
    for t in thresholds:
        coverage, accuracy = selection_metrics(val, t)
        if coverage > 0 and 1 - accuracy <= max_empirical_risk:
            candidates.append((coverage, accuracy, t))

    if not candidates:
        return 1.000001

    candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))
    return candidates[0][2]


def ece(df, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0

    for i in range(bins):
        lower, upper = edges[i:i+2]
        if i == bins - 1:
            part = df[
                (df.p_A >= lower) & (df.p_A <= upper)
            ]
        else:
            part = df[
                (df.p_A >= lower) & (df.p_A < upper)
            ]

        if len(part):
            total += len(part) / len(df) * abs(
                part["p_A"].mean() - part["gold"].mean()
            )
    return float(total)


def summarize(df, threshold):
    rows = []
    for name, sub in [("ALL", df)] + [
        (condition, group)
        for condition, group in df.groupby("condition")
    ]:
        coverage, accepted_acc = selection_metrics(
            sub, threshold
        )
        rows.append({
            "split": df["split"].iloc[0],
            "condition": name,
            "n": len(sub),
            "accuracy": sub["correct"].mean(),
            "brier": sub["brier"].mean(),
            "log_loss": sub["log_loss"].mean(),
            "ece_10": ece(sub),
            "coverage": coverage,
            "accepted_accuracy": accepted_acc,
        })
    return rows


def main():
    groups = generate_groups()
    splits = split_groups(groups)

    model = ConditionalProbability().fit(splits["train"])

    print("\n========== TRAINED CONDITIONAL PROBABILITIES ==========")
    for key in sorted(model.counts):
        n_a, n = model.counts[key]
        print(
            f"{str(key):<35} A={n_a:3d} "
            f"N={n:3d} P(A)={(n_a+1)/(n+2):.4f}"
        )

    val = score(splits["val"], model, "val")
    test = score(splits["test"], model, "test")

    threshold = choose_threshold(val)
    print(f"\nValidation-selected threshold: {threshold:.6f}")

    detail = pd.concat([val, test], ignore_index=True)
    summary = pd.DataFrame(
        summarize(val, threshold)
        + summarize(test, threshold)
    )

    detail.to_csv(
        OUT / "v42_reliability_details.csv", index=False
    )
    summary.to_csv(
        OUT / "v42_reliability_summary.csv", index=False
    )

    print("\n========== V4.2 TEST ==========")
    print(
        summary[summary["split"] == "test"].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # The information-theoretically indistinguishable
    # pairs must remain balanced and inseparable.
    ambiguous = test[test["condition"] == "unidentifiable"]
    assert abs(ambiguous["correct"].mean() - 0.5) < 1e-12
    assert all(
        group["gold"].sum() == 1
        and len(group) == 2
        for _, group in ambiguous.groupby("group_id")
    )

    print("\n[PASS] Paired non-identifiability check")
    print("[SAVED] results/v42_reliability_summary.csv")


if __name__ == "__main__":
    main()
