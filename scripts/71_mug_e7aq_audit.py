#!/usr/bin/env python3
"""E7-AQ strong baseline and extended evaluation."""

import csv
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/mug_e7aq"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AQ = load_module(
    ROOT / "scripts/70_mug_e7aq_full.py", "aq"
)
AP = AQ.load_ap()


def symbolic_graph_search(x):
    """Only observed edges + visible numeric claims."""
    nodes = x["nodes"]
    edges = x["observed_edges"]
    target = x["target"]

    state = AQ.symbolic_support(AP, nodes, edges)
    incoming = AQ.parent_map(edges)

    relevant = set()
    stack = [target]

    while stack:
        n = stack.pop()
        if n in relevant:
            continue
        relevant.add(n)
        stack.extend(incoming[n])

    target_claim = AQ.claim(AP, nodes[target]["text"])

    found = []
    for n in sorted(relevant):
        if n == target or state[n] >= 0.5:
            continue

        if AQ.claim(AP, nodes[n]["text"]) != target_claim:
            continue

        inherited = any(
            state[p] < 0.5
            and AQ.claim(AP, nodes[p]["text"]) == target_claim
            for p in incoming[n]
        )

        if not inherited:
            found.append(n)

    return found[0] if len(found) == 1 else None


def ece(y, p, bins=10):
    y = np.asarray(y)
    p = np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    result = 0.0

    for i in range(bins):
        selected = (
            (p >= edges[i]) &
            (p < edges[i+1] if i < bins-1 else p <= 1)
        )
        if selected.any():
            result += selected.mean() * abs(
                y[selected].mean() - p[selected].mean()
            )
    return result


def risk_coverage(rows):
    if not rows:
        return None

    df = pd.DataFrame(rows)
    # Sort by confidence; evaluate every coverage.
    df = df.sort_values(
        "confidence", ascending=False
    )

    correct = df["correct"].to_numpy()
    n = len(correct)
    coverage = np.arange(1, n+1) / n
    risk = 1 - np.cumsum(correct) / np.arange(1, n+1)

    # Discrete area using piecewise-constant risks.
    return float(np.mean(risk))


def main():
    rows = pd.read_csv(OUT / "aq_predictions.csv")
    edge = pd.read_csv(OUT / "aq_edges.csv")
    support = pd.read_csv(OUT / "aq_support.csv")
    joint = pd.read_csv(OUT / "aq_multi_parent.csv")

    extra = []

    for split in ("val", "test"):
        root = ROOT / "results/mug_e7ao/data"
        inputs = json.loads(
            (root / f"v71_{split}_inputs.json").read_text()
        )
        labels = {
            y["case_id"]: y
            for y in json.loads(
                (root / f"v71_{split}_labels.json").read_text()
            )
        }

        for raw in inputs:
            x = AQ.visible(raw)
            y = labels[x["case_id"]]
            pred = symbolic_graph_search(x)

            extra.append({
                "split": split,
                "method": "symbolic_graph_search",
                "case_id": x["case_id"],
                "family": y["family"],
                "condition": y["condition"],
                "side": y["side"],
                "gold": y["gold"][0],
                "prediction": pred or "",
                "correct": int(pred == y["gold"][0]),
                "confidence": float(pred is not None),
                "accepted": int(pred is not None),
            })

    extra_df = pd.DataFrame(extra)
    extra_df.to_csv(
        OUT / "aq_symbolic_graph_search.csv",
        index=False
    )

    combined = pd.concat(
        [rows, extra_df], ignore_index=True
    )
    combined.to_csv(
        OUT / "aq_all_baselines.csv", index=False
    )

    report = []

    for (split, condition, method), group in combined.groupby(
        ["split", "condition", "method"]
    ):
        accepted = group[group.accepted == 1]
        report.append({
            "split": split,
            "condition": condition,
            "method": method,
            "cases": len(group),
            "exact": group.correct.mean(),
            "coverage": len(accepted) / len(group),
            "selective_risk": (
                1 - accepted.correct.mean()
                if len(accepted) else np.nan
            ),
            "aurc": risk_coverage(group.to_dict("records")),
        })

    pd.DataFrame(report).to_csv(
        OUT / "aq_full_metrics.csv",
        index=False
    )

    edge_report = []
    for (split, condition), group in edge.groupby(
        ["split", "condition"]
    ):
        edge_report.append({
            "split": split,
            "condition": condition,
            "edges": len(group),
            "edge_ap": average_precision_score(
                group.gold, group.prob
            ),
            "observed_ap": average_precision_score(
                group.gold, group.observed
            ),
            "edge_brier": brier_score_loss(
                group.gold, group.prob
            ),
            "edge_ece": ece(
                group.gold.to_numpy(),
                group.prob.to_numpy()
            ),
        })

    pd.DataFrame(edge_report).to_csv(
        OUT / "aq_edge_metrics.csv",
        index=False
    )

    pair_report = []
    informative = combined[
        combined.condition == "informative"
    ]

    for (split, method, family), group in informative.groupby(
        ["split", "method", "family"]
    ):
        if set(group.side) != {"A", "B"}:
            raise ValueError("Incomplete counterfactual pair")

        pair_report.append({
            "split": split,
            "method": method,
            "family": family,
            "both_correct": int(group.correct.sum() == 2),
        })

    pd.DataFrame(pair_report).to_csv(
        OUT / "aq_all_pairs.csv", index=False
    )

    print("\n========== M1 SUPPORT ==========")
    for split in ("val", "test"):
        s = support[support.split == split]
        j = joint[joint.split == split]
        print(
            split,
            "support_accuracy=", round((s.gold == s.pred).mean(), 4),
            "joint_accuracy=", round((j.gold == j.pred).mean(), 4),
            "joint_cases=", len(j)
        )

    print("\n========== M2 EDGE METRICS ==========")
    em = pd.read_csv(OUT / "aq_edge_metrics.csv")
    print(em[em.split == "test"].to_string(index=False))

    print("\n========== M3/M4 TEST SUMMARY ==========")
    summary = pd.read_csv(OUT / "aq_full_metrics.csv")
    print(
        summary[summary.split == "test"].to_string(
            index=False,
            float_format=lambda v: f"{v:.4f}"
        )
    )

    print("\n========== TEST PAIR BOTH-CORRECT ==========")
    pairs = pd.read_csv(OUT / "aq_all_pairs.csv")
    print(
        pairs[pairs.split == "test"]
        .groupby("method")
        .agg(
            pairs=("both_correct", "size"),
            both_correct_rate=("both_correct", "mean")
        )
        .to_string(float_format=lambda v: f"{v:.4f}")
    )

    print("\n[DONE] E7-AQ extended audit")


if __name__ == "__main__":
    main()
