import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed"
RESULTS = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

rng = random.Random(42)

TOPICS = [
    ("revenue", "The company guarantees revenue growth."),
    ("expansion", "The company guarantees international expansion."),
    ("production", "The factory guarantees higher production."),
    ("demand", "The company guarantees stronger demand."),
    ("sales", "The company guarantees increased sales."),
]

BASELINES = [
    "The company may experience revenue growth.",
    "The company may expand internationally.",
    "The factory may increase production.",
    "Demand may strengthen next year.",
    "Sales may increase next year.",
]


def make_case(pair_id, origin, topic_idx):
    topic, unsupported_text = TOPICS[topic_idx]
    baseline_text = BASELINES[topic_idx]

    # Both A and B independently introduce
    # the same unsupported assertion.
    claims = [
        {"id": "S", "time": 1, "text": baseline_text},
        {"id": "A", "time": 2, "text": unsupported_text},
        {"id": "B", "time": 3, "text": unsupported_text},
        {"id": "T", "time": 4, "text": unsupported_text},
    ]

    # S -> A and S -> B are observed.
    # The actual parent of T is hidden.
    observed_edges = [
        ["S", "A"],
        ["S", "B"],
    ]

    true_edges = observed_edges + [[origin, "T"]]

    return {
        "case_id": f"pair_{pair_id:04d}_{origin}",
        "pair_id": pair_id,
        "topic": topic,
        "target": "T",
        "claims": claims,
        "observed_edges": observed_edges,
        # Privileged evaluation information:
        "true_edges": true_edges,
        "gold_target_origin": origin,
    }


def observable_view(case):
    """
    Only fields available to a model.
    Excludes true_edges and gold_target_origin.
    """
    return {
        "target": case["target"],
        "claims": case["claims"],
        "observed_edges": case["observed_edges"],
    }


def earliest_carrier(case):
    target = next(
        c for c in case["claims"] if c["id"] == "T"
    )

    candidates = [
        c for c in case["claims"]
        if c["id"] != "T"
        and c["text"] == target["text"]
    ]

    return min(
        candidates, key=lambda c: c["time"]
    )["id"]


def main():
    dataset = []

    for pair_id in range(100):
        topic_idx = rng.randrange(len(TOPICS))

        case_a = make_case(pair_id, "A", topic_idx)
        case_b = make_case(pair_id, "B", topic_idx)

        # Critical test:
        # Same observable evidence, different truth.
        assert observable_view(case_a) == observable_view(case_b)
        assert (
            case_a["gold_target_origin"]
            != case_b["gold_target_origin"]
        )

        dataset.extend([case_a, case_b])

    path = OUT / "benchmark_v4_identifiability.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    rows = []

    for case in dataset:
        predicted = earliest_carrier(case)
        gold = case["gold_target_origin"]

        rows.append({
            "case_id": case["case_id"],
            "pair_id": case["pair_id"],
            "predicted": predicted,
            "gold": gold,
            "correct": int(predicted == gold),
        })

    df = pd.DataFrame(rows)

    output = RESULTS / "v4_identifiability_audit.csv"
    df.to_csv(output, index=False)

    accuracy = df["correct"].mean()

    # Since paired inputs are identical but
    # labels differ, any deterministic model
    # using only the observable view must
    # make at least one error per pair.
    assert accuracy == 0.5

    print("========== V4 IDENTIFIABILITY AUDIT ==========")
    print("Pairs:", len(dataset) // 2)
    print("Cases:", len(dataset))
    print("Identical observable pairs:", len(dataset) // 2)
    print("Earliest-carrier accuracy:", f"{accuracy:.4f}")
    print("Deterministic observable-only ceiling:", "0.5000")
    print("Pair validation: PASS")
    print("=============================================")

    print("[SAVED]", path)
    print("[SAVED]", output)


if __name__ == "__main__":
    main()
