import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

TEST_FILE = DATA / "benchmark_v3_test.json"
PRED_FILE = OUT / "edge_baseline_v3_test_predictions.csv"
SUMMARY_FILE = OUT / "reconstructed_dag_v3_summary.csv"
DETAIL_FILE = OUT / "reconstructed_dag_v3_details.csv"

with open(TEST_FILE, encoding="utf-8") as f:
    dataset = json.load(f)

predictions = pd.read_csv(PRED_FILE)

required = {
    "graph_id", "source", "target",
    "label", "predicted_probability", "predicted_label"
}
assert required <= set(predictions.columns)

predictions["predicted_probability"] = pd.to_numeric(
    predictions["predicted_probability"]
)

assert predictions["predicted_probability"].between(0, 1).all()

# The threshold was selected using validation data
# in script 13, not selected from the test results.
THRESHOLD = 0.58

METHODS = [
    "observed",
    "threshold_058",
    "top1_per_target",
    "top2_per_target",
    "top3_per_target",
    "oracle_true",
]

def choose_predictions(df, method):
    if method in ("observed", "oracle_true"):
        return set()

    if method == "threshold_058":
        selected = df[
            df["predicted_probability"] >= THRESHOLD
        ]
    else:
        k = int(method[3])
        selected = (
            df.sort_values(
                "predicted_probability",
                ascending=False
            )
            .groupby("target", group_keys=False)
            .head(k)
        )

    return set(
        zip(selected["source"], selected["target"])
    )


def infer_origins(claims, edges, target):
    """
    Use only:
      Graph structure
      Oracle active event states
      Target ID

    No gold origin lookup inside prediction.
    """
    graph = nx.DiGraph()
    graph.add_nodes_from(claims)
    graph.add_edges_from(edges)

    assert nx.is_directed_acyclic_graph(graph)

    active = {
        node: set(claim["active_events"])
        for node, claim in claims.items()
    }

    relevant = nx.ancestors(graph, target) | {target}
    result = {}

    for event_id in sorted(active[target]):
        candidates = set()

        for node in relevant:
            if event_id not in active[node]:
                continue

            upstream_carrier = any(
                event_id in active[parent]
                for parent in graph.predecessors(node)
            )

            if not upstream_carrier:
                candidates.add(node)

        result[event_id] = candidates

    return result


def evaluate_method(method):
    tp = fp = fn = 0
    exact_events = 0
    graph_exact_count = 0
    total_events = 0

    added_edges_count = 0
    added_tp = 0
    added_fp = 0

    details = []

    for item in dataset:
        graph_id = item["graph_id"]

        claims = {
            c["id"]: c for c in item["claims"]
        }

        observed = {
            tuple(e) for e in item["observed_edges"]
        }
        true_edges = {
            tuple(e) for e in item["true_edges"]
        }

        df = predictions[
            predictions["graph_id"] == graph_id
        ]

        if method == "oracle_true":
            edges = true_edges
            added = true_edges - observed
        else:
            added = choose_predictions(df, method)
            edges = observed | added

        assert observed <= edges

        # Validate chronological ordering.
        times = {
            node: c["time"]
            for node, c in claims.items()
        }

        assert all(
            times[u] < times[v]
            for u, v in edges
        )

        added_edges_count += len(added)
        added_tp += len(added & (true_edges - observed))
        added_fp += len(added - true_edges)

        result = infer_origins(
            claims, edges, item["target"]
        )

        gold = item["first_mutation_ground_truth"]
        assert set(result) == set(gold)

        graph_correct = True

        for eid, origin in gold.items():
            pred = result[eid]
            gold_set = {origin}

            t = len(pred & gold_set)
            f_p = len(pred - gold_set)
            f_n = len(gold_set - pred)

            tp += t
            fp += f_p
            fn += f_n
            total_events += 1

            exact = pred == gold_set
            exact_events += int(exact)

            if not exact:
                graph_correct = False

            details.append({
                "method": method,
                "graph_id": graph_id,
                "event_id": eid,
                "gold_origin": origin,
                "predicted_origins": ",".join(sorted(pred)),
                "exact": int(exact),
                "tp": t,
                "fp": f_p,
                "fn": f_n
            })

        graph_exact_count += int(graph_correct)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    edge_precision = (
        added_tp / added_edges_count
        if added_edges_count else float("nan")
    )

    edge_recall = (
        added_tp / (
            added_tp + sum(
                len({
                    tuple(e) for e in item["true_edges"]
                } - {
                    tuple(e) for e in item["observed_edges"]
                })
                for item in dataset
            ) - added_tp
        )
        if method != "observed" else 0.0
    )

    return {
        "method": method,
        "added_edges": added_edges_count,
        "correct_added_edges": added_tp,
        "false_added_edges": added_fp,
        "edge_precision": edge_precision,
        "hidden_edge_recall": edge_recall,
        "events": total_events,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": f1,
        "event_exact": (
            exact_events / total_events
            if total_events else float("nan")
        ),
        "graph_exact": graph_exact_count / len(dataset)
    }, details


def main():
    assert len(dataset) == 15, (
        "Expected the original 15-graph test split."
    )

    # Every scored candidate must be an unobserved
    # chronologically admissible edge.
    for item in dataset:
        df = predictions[
            predictions["graph_id"] == item["graph_id"]
        ]
        observed = set(map(tuple, item["observed_edges"]))
        pairs = list(zip(df["source"], df["target"]))
        assert len(pairs) == len(set(pairs))
        assert not (set(pairs) & observed)

    summaries = []
    details = []

    for method in METHODS:
        summary, rows = evaluate_method(method)
        summaries.append(summary)
        details.extend(rows)

    result = pd.DataFrame(summaries)
    detail = pd.DataFrame(details)

    result.to_csv(SUMMARY_FILE, index=False)
    detail.to_csv(DETAIL_FILE, index=False)

    columns = [
        "method",
        "added_edges",
        "correct_added_edges",
        "false_added_edges",
        "edge_precision",
        "hidden_edge_recall",
        "event_f1",
        "event_exact",
        "graph_exact",
    ]

    print("\n========== E3.1 RECONSTRUCTED DAG ==========")
    print(
        result[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    baseline = result.set_index("method")

    assert abs(
        baseline.loc["observed", "event_f1"] - 0.5306
    ) < 0.0001

    assert abs(
        baseline.loc["oracle_true", "event_f1"] - 1.0
    ) < 1e-10

    print("\n========== CHANGE FROM OBSERVED ==========")
    base_f1 = baseline.loc["observed", "event_f1"]

    for method in METHODS:
        value = baseline.loc[method, "event_f1"]
        print(
            f"{method:<22} "
            f"F1={value:.4f} "
            f"Delta={value-base_f1:+.4f}"
        )

    print("\n[PASS] Endpoint checks")
    print("[SAVED]", SUMMARY_FILE)
    print("[SAVED]", DETAIL_FILE)


if __name__ == "__main__":
    main()
