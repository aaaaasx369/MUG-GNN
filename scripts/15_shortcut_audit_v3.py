import json
import random
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results"

with open(DATA / "benchmark_v3_test.json", encoding="utf-8") as f:
    dataset = json.load(f)

predictions = pd.read_csv(
    OUT / "edge_baseline_v3_test_predictions.csv"
)

SEEDS = range(30)
METHODS = [
    "earliest_carrier",
    "complete_temporal",
    "random_budget",
    "learned_top3",
    "oracle_true",
]


def infer_graph_origins(claims, edges, target):
    graph = nx.DiGraph()
    graph.add_nodes_from(claims)
    graph.add_edges_from(edges)

    assert nx.is_directed_acyclic_graph(graph)

    relevant = nx.ancestors(graph, target) | {target}

    active = {
        n: set(c["active_events"])
        for n, c in claims.items()
    }

    result = {}

    for eid in active[target]:
        origins = set()

        for node in relevant:
            if eid not in active[node]:
                continue

            if not any(
                eid in active[p]
                for p in graph.predecessors(node)
            ):
                origins.add(node)

        result[eid] = origins

    return result


def earliest_carrier(claims, target):
    """
    No graph edges are used.

    This is deliberately an oracle-state
    shortcut diagnostic.
    """
    events = set(claims[target]["active_events"])
    result = {}

    for eid in events:
        holders = [
            n for n, c in claims.items()
            if eid in c["active_events"]
        ]

        earliest_time = min(
            claims[n]["time"] for n in holders
        )

        result[eid] = {
            n for n in holders
            if claims[n]["time"] == earliest_time
        }

    return result


def get_learned_edges(item):
    df = predictions[
        predictions["graph_id"] == item["graph_id"]
    ]

    selected = (
        df.sort_values(
            "predicted_probability",
            ascending=False
        )
        .groupby("target", group_keys=False)
        .head(3)
    )

    return set(
        zip(selected["source"], selected["target"])
    )


def infer(item, method, seed):
    claims = {
        c["id"]: c for c in item["claims"]
    }

    target = item["target"]

    if method == "earliest_carrier":
        return earliest_carrier(claims, target)

    observed = set(
        map(tuple, item["observed_edges"])
    )
    true_edges = set(
        map(tuple, item["true_edges"])
    )

    times = {
        n: c["time"] for n, c in claims.items()
    }

    all_temporal = {
        (u, v)
        for u in claims
        for v in claims
        if times[u] < times[v]
    }

    if method == "complete_temporal":
        edges = all_temporal

    elif method == "oracle_true":
        edges = true_edges

    elif method == "learned_top3":
        edges = observed | get_learned_edges(item)

    elif method == "random_budget":
        # Match the learned top-3 number of added edges
        # within each graph.
        learned = get_learned_edges(item)
        candidates = sorted(all_temporal - observed)

        rng = random.Random(
            f"shortcut-audit:{item['graph_id']}:{seed}"
        )

        random_added = set(
            rng.sample(
                candidates,
                min(len(learned), len(candidates))
            )
        )
        edges = observed | random_added

    else:
        raise ValueError(method)

    return infer_graph_origins(claims, edges, target)


def evaluate(method, seed):
    tp = fp = fn = exact_events = total_events = 0
    exact_graphs = 0

    for item in dataset:
        predicted = infer(item, method, seed)
        gold = item["first_mutation_ground_truth"]

        graph_correct = True

        for eid, origin in gold.items():
            expected = {origin}
            actual = predicted[eid]

            tp += len(actual & expected)
            fp += len(actual - expected)
            fn += len(expected - actual)

            correct = actual == expected
            exact_events += int(correct)
            total_events += 1
            graph_correct &= correct

        exact_graphs += int(graph_correct)

    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0

    return {
        "method": method,
        "seed": seed,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": p,
        "recall": r,
        "f1": f1,
        "event_exact": exact_events / total_events,
        "graph_exact": exact_graphs / len(dataset),
    }


def main():
    rows = []

    for method in METHODS:
        seeds = (
            SEEDS if method == "random_budget"
            else [0]
        )

        for seed in seeds:
            rows.append(evaluate(method, seed))

    df = pd.DataFrame(rows)

    summary = (
        df.groupby("method", as_index=False)
        .agg(
            runs=("seed", "count"),
            mean_f1=("f1", "mean"),
            std_f1=("f1", "std"),
            mean_event_exact=("event_exact", "mean"),
            mean_graph_exact=("graph_exact", "mean"),
        )
    )

    summary["std_f1"] = summary["std_f1"].fillna(0)

    OUT.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        OUT / "shortcut_audit_v3_runs.csv",
        index=False
    )
    summary.to_csv(
        OUT / "shortcut_audit_v3_summary.csv",
        index=False
    )

    print("\n========== E3.2 SHORTCUT AUDIT ==========")
    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n========== IMPORTANT CHECKS ==========")

    oracle = summary[
        summary["method"] == "oracle_true"
    ]["mean_f1"].iloc[0]

    assert abs(oracle - 1.0) < 1e-10

    learned = summary[
        summary["method"] == "learned_top3"
    ]["mean_f1"].iloc[0]

    assert abs(learned - 1.0) < 1e-10

    print("[PASS] Oracle and learned-top3 endpoints")
    print("[SAVED] results/shortcut_audit_v3_summary.csv")


if __name__ == "__main__":
    main()
