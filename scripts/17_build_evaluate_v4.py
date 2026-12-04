import json
import math
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results"

DATA.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

RNG = random.Random(42)

TOPICS = [
    (
        "revenue",
        "Revenue may increase by 10 percent.",
        "Revenue will definitely increase by 10 percent."
    ),
    (
        "expansion",
        "The company may expand next year.",
        "The company will definitely expand next year."
    ),
    (
        "production",
        "Production may increase next year.",
        "Production will definitely increase next year."
    ),
    (
        "demand",
        "Demand may strengthen next year.",
        "Demand will definitely strengthen next year."
    ),
    (
        "sales",
        "Sales may increase next year.",
        "Sales will definitely increase next year."
    ),
]

N_GROUPS_PER_TYPE = 100


def observable(case):
    """
    Only information visible to the model.

    No true edges or gold origin.
    """
    return case["observed"]


def make_case(
    condition,
    group_index,
    origin,
    hint,
    topic
):
    name, original, mutated = topic

    observed = {
        "target": "T",
        "claims": [
            {"id": "S", "time": 1, "text": original},
            {"id": "A", "time": 2, "text": mutated},
            {"id": "B", "time": 3, "text": mutated},
            {"id": "T", "time": 4, "text": mutated},
        ],
        "observed_edges": [
            ["S", "A"],
            ["S", "B"],
        ],
        "citation_signal": {
            "source": hint,
            "reliability": condition
        }
    }

    return {
        "group_id": f"{condition}_{group_index:04d}",
        "condition": condition,
        "topic": name,
        "observed": observed,

        # Gold fields are used for evaluation only.
        "gold_target_origin": origin,
        "true_edges": [
            ["S", "A"],
            ["S", "B"],
            [origin, "T"],
        ],
        "gold_mutation_origins": ["A", "B"],
    }


def generate():
    groups = []

    for i in range(N_GROUPS_PER_TYPE):
        topic = TOPICS[i % len(TOPICS)]

        # 1. Identifiable:
        # Reliable direct citation determines the
        # actual parent of target T.
        direct_origin = "A" if i % 2 == 0 else "B"

        identifiable = [
            make_case(
                "identifiable",
                i,
                direct_origin,
                direct_origin,
                topic
            )
        ]
        groups.append(identifiable)

        # 2. Partially identifiable:
        # The citation hint agrees with the true
        # origin in 3 out of every 4 groups.
        weak_hint = "A" if i % 2 == 0 else "B"

        weak_origin = (
            weak_hint
            if i % 4 != 3
            else ("B" if weak_hint == "A" else "A")
        )

        partial = [
            make_case(
                "partial",
                i,
                weak_origin,
                weak_hint,
                topic
            )
        ]
        groups.append(partial)

        # 3. Unidentifiable:
        # Same observable data, opposite true origins.
        ambiguous_a = make_case(
            "unidentifiable",
            i,
            "A",
            None,
            topic
        )

        ambiguous_b = make_case(
            "unidentifiable",
            i,
            "B",
            None,
            topic
        )

        assert observable(ambiguous_a) == observable(
            ambiguous_b
        )

        assert (
            ambiguous_a["gold_target_origin"]
            != ambiguous_b["gold_target_origin"]
        )

        groups.append([
            ambiguous_a,
            ambiguous_b
        ])

    # Split by GROUP, keeping indistinguishable
    # paired cases in the same split.
    by_type = {
        "identifiable": [],
        "partial": [],
        "unidentifiable": [],
    }

    for group in groups:
        by_type[group[0]["condition"]].append(group)

    split_groups = {
        "train": [],
        "val": [],
        "test": []
    }

    for condition, condition_groups in by_type.items():
        RNG.shuffle(condition_groups)

        split_groups["train"].extend(
            condition_groups[:70]
        )

        split_groups["val"].extend(
            condition_groups[70:85]
        )

        split_groups["test"].extend(
            condition_groups[85:]
        )

    result = {}

    for split, selected in split_groups.items():
        RNG.shuffle(selected)

        cases = [
            case
            for group in selected
            for case in group
        ]

        result[split] = cases

        path = DATA / f"benchmark_v4_{split}.json"

        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                cases,
                f,
                ensure_ascii=False,
                indent=2
            )

        print(
            f"[SAVED] {split}: "
            f"{len(cases)} cases"
        )

    return result


def predict(case, method):
    """
    Output P(true target parent = A).

    No gold information is accessed here.

    For the uncertainty-aware baseline,
    0.75 is an assumed reliability based
    on the controlled data-generation rule,
    NOT a learned or calibrated estimate.
    """
    signal = case["observed"]["citation_signal"]

    hint = signal["source"]
    condition = signal["reliability"]

    if method == "earliest":
        return 1.0

    if method == "citation_hard":
        if hint == "A":
            return 1.0
        if hint == "B":
            return 0.0
        return 1.0

    if method == "probabilistic":
        if condition == "identifiable":
            return 1.0 if hint == "A" else 0.0

        if condition == "partial":
            return 0.75 if hint == "A" else 0.25

        return 0.5

    raise ValueError(method)


def evaluate(cases, split, method):
    records = []

    for case in cases:
        p_a = predict(case, method)

        gold_a = int(
            case["gold_target_origin"] == "A"
        )

        # Ties choose A for deterministic
        # accuracy; confidence is still 0.5.
        predicted_a = int(p_a >= 0.5)

        correct = int(predicted_a == gold_a)

        eps = 1e-12
        clipped = min(max(p_a, eps), 1 - eps)

        log_loss = -(
            gold_a * math.log(clipped)
            + (1 - gold_a) * math.log(1 - clipped)
        )

        confidence = max(p_a, 1 - p_a)

        # At confidence < 0.8, abstain.
        accepted = int(confidence >= 0.8)

        records.append({
            "split": split,
            "method": method,
            "group_id": case["group_id"],
            "condition": case["condition"],
            "gold": case["gold_target_origin"],
            "p_A": p_a,
            "predicted": "A" if predicted_a else "B",
            "confidence": confidence,
            "correct": correct,
            "brier": (p_a - gold_a) ** 2,
            "log_loss": log_loss,
            "accepted": accepted,
        })

    return records


def summarize(df):
    rows = []

    for (split, method, condition), group in df.groupby(
        ["split", "method", "condition"]
    ):
        accepted = group[group["accepted"] == 1]

        rows.append({
            "split": split,
            "method": method,
            "condition": condition,
            "n": len(group),
            "accuracy": group["correct"].mean(),
            "brier": group["brier"].mean(),
            "log_loss": group["log_loss"].mean(),
            "coverage": group["accepted"].mean(),
            "accepted_accuracy": (
                accepted["correct"].mean()
                if len(accepted)
                else float("nan")
            )
        })

    return pd.DataFrame(rows)


def main():
    dataset = generate()

    all_records = []

    for split, cases in dataset.items():
        for method in [
            "earliest",
            "citation_hard",
            "probabilistic",
        ]:
            all_records.extend(
                evaluate(cases, split, method)
            )

    detail = pd.DataFrame(all_records)
    summary = summarize(detail)

    detail_path = OUT / "v4_baseline_details.csv"
    summary_path = OUT / "v4_baseline_summary.csv"

    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)

    test = summary[summary["split"] == "test"]

    print("\n========== V4 TEST RESULTS ==========")

    print(
        test[
            [
                "method",
                "condition",
                "n",
                "accuracy",
                "brier",
                "log_loss",
                "coverage",
                "accepted_accuracy",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    ambiguous = test[
        test["condition"] == "unidentifiable"
    ]

    # Each indistinguishable pair has
    # one A origin and one B origin.
    assert all(
        abs(x - 0.5) < 1e-10
        for x in ambiguous["accuracy"]
    )

    print("\n[PASS] Identifiability pair validation")
    print("[SAVED]", detail_path)
    print("[SAVED]", summary_path)


if __name__ == "__main__":
    main()
