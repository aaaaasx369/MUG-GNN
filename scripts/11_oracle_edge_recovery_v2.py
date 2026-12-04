import json
import random
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]
FRACTIONS = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = list(range(20))


def infer_origins(claims, edges, target):
    """
    Predict event origins from:
      - graph structure
      - active event sets
      - target ID

    No gold origins or introduced_events used.
    """
    graph = nx.DiGraph()
    graph.add_nodes_from(claims)
    graph.add_edges_from(edges)

    assert nx.is_directed_acyclic_graph(graph)

    active = {
        node: set(c["active_events"])
        for node, c in claims.items()
    }

    relevant = nx.ancestors(graph, target) | {target}
    result = {}

    for event_id in sorted(active[target]):
        candidates = set()

        for node in relevant:
            if event_id not in active[node]:
                continue

            has_upstream_carrier = any(
                event_id in active[parent]
                for parent in graph.predecessors(node)
            )

            if not has_upstream_carrier:
                candidates.add(node)

        result[event_id] = candidates

    return result


def restore_edges(item, fraction, seed):
    true_edges = {
        tuple(edge) for edge in item["true_edges"]
    }
    observed_edges = {
        tuple(edge) for edge in item["observed_edges"]
    }

    assert observed_edges <= true_edges

    missing_edges = sorted(
        true_edges - observed_edges
    )

    if fraction == 0.0:
        return sorted(observed_edges)

    if fraction == 1.0:
        return sorted(true_edges)

    rng = random.Random(
        f"{item['graph_id']}:{seed}"
    )

    count = round(len(missing_edges) * fraction)

    recovered = set(
        rng.sample(missing_edges, count)
    )

    return sorted(observed_edges | recovered)


def evaluate(items, fraction, seed):
    tp = fp = fn = 0
    exact = 0
    n_events = 0
    n_graphs = len(items)

    for item in items:
        claims = {
            c["id"]: c
            for c in item["claims"]
        }

        edges = restore_edges(
            item, fraction, seed
        )

        predicted = infer_origins(
            claims, edges, item["target"]
        )

        # Gold origins are used for scoring only.
        gold = item["first_mutation_ground_truth"]

        assert set(predicted) == set(gold)

        graph_correct = True

        for event_id, origin in gold.items():
            pred_set = predicted[event_id]
            gold_set = {origin}

            tp += len(pred_set & gold_set)
            fp += len(pred_set - gold_set)
            fn += len(gold_set - pred_set)

            n_events += 1

            if pred_set != gold_set:
                graph_correct = False

        exact += int(graph_correct)

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "recovery_fraction": fraction,
        "seed": seed,
        "graphs": n_graphs,
        "events": n_events,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "graph_exact": exact / n_graphs,
    }


def main():
    rows = []

    for split in SPLITS:
        path = DATA / f"benchmark_v2_{split}.json"

        with open(path, encoding="utf-8") as f:
            items = json.load(f)

        for fraction in FRACTIONS:
            for seed in SEEDS:
                result = evaluate(
                    items, fraction, seed
                )
                result["split"] = split
                rows.append(result)

    df = pd.DataFrame(rows)

    raw_path = OUT / "edge_recovery_v2_runs.csv"
    df.to_csv(raw_path, index=False)

    summary = (
        df.groupby(
            ["split", "recovery_fraction"],
            as_index=False
        )
        .agg(
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_f1=("f1", "mean"),
            std_f1=("f1", "std"),
            mean_graph_exact=("graph_exact", "mean"),
        )
    )

    summary_path = (
        OUT / "edge_recovery_v2_summary.csv"
    )
    summary.to_csv(summary_path, index=False)

    for split in SPLITS:
        part = summary[
            summary["split"] == split
        ]

        print(
            f"\n========== {split.upper()} "
            "ORACLE EDGE RECOVERY =========="
        )

        print(
            part[
                [
                    "recovery_fraction",
                    "mean_precision",
                    "mean_recall",
                    "mean_f1",
                    "std_f1",
                    "mean_graph_exact",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )

    # Verify both endpoints match the
    # previously measured TEST performance.
    test = summary[
        summary["split"] == "test"
    ].set_index("recovery_fraction")

    assert abs(
        test.loc[0.0, "mean_f1"] - 0.5306
    ) < 0.0001, (
        "0% recovery should reproduce "
        "the observed TEST baseline."
    )

    assert abs(
        test.loc[1.0, "mean_f1"] - 1.0
    ) < 1e-10, (
        "100% recovery should reproduce "
        "the true-graph oracle."
    )

    print("\n[PASS] Endpoint checks")
    print("[SAVED]", raw_path)
    print("[SAVED]", summary_path)


if __name__ == "__main__":
    main()
