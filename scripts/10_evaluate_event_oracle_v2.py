import json
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]


def build_graph(nodes, edges):
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    g.add_edges_from([tuple(e) for e in edges])

    assert nx.is_directed_acyclic_graph(g)
    return g


def infer_event_origins(g, active, target):
    """
    Structural event-origin inference.

    Allowed inputs:
      - Graph edges
      - Node active event sets
      - Target ID

    Forbidden as prediction inputs:
      - introduced_events
      - inherited_events
      - true_parents
      - events[event_id]["origin"]
      - first_mutation_ground_truth

    Multiple origin candidates are allowed.
    """
    relevant = nx.ancestors(g, target) | {target}

    target_events = active[target]

    predictions = {}

    for event_id in sorted(target_events):
        origins = set()

        for node in relevant:
            if event_id not in active[node]:
                continue

            parent_has_event = any(
                event_id in active[parent]
                for parent in g.predecessors(node)
            )

            if not parent_has_event:
                origins.add(node)

        predictions[event_id] = origins

    return predictions


def evaluate_graph(item, graph_type):
    claims = {
        c["id"]: c
        for c in item["claims"]
    }

    active = {
        node: set(c["active_events"])
        for node, c in claims.items()
    }

    target = item["target"]

    edge_key = (
        "true_edges"
        if graph_type == "true"
        else "observed_edges"
    )

    g = build_graph(claims, item[edge_key])

    predicted = infer_event_origins(
        g, active, target
    )

    # Ground truth is accessed ONLY for evaluation.
    gold = item["first_mutation_ground_truth"]

    assert set(predicted) == set(gold)
    assert set(active[target]) == set(gold)

    tp = fp = fn = 0
    exact_events = 0
    ambiguous_events = 0
    details = []

    for event_id, gold_origin in sorted(gold.items()):
        pred = predicted[event_id]
        gold_set = {gold_origin}

        t = len(pred & gold_set)
        f_p = len(pred - gold_set)
        f_n = len(gold_set - pred)

        tp += t
        fp += f_p
        fn += f_n

        is_exact = pred == gold_set
        exact_events += int(is_exact)
        ambiguous_events += int(len(pred) > 1)

        details.append({
            "split": item["_split"],
            "graph_type": graph_type,
            "graph_id": item["graph_id"],
            "target": target,
            "event_id": event_id,
            "event_type": item["events"][event_id]["type"],
            "gold_origin": gold_origin,
            "predicted_origins": ",".join(sorted(pred)),
            "n_candidates": len(pred),
            "gold_in_candidates": int(gold_origin in pred),
            "exact": int(is_exact),
            "tp": t,
            "fp": f_p,
            "fn": f_n,
        })

    graph_exact = all(
        predicted[event_id] == {gold_origin}
        for event_id, gold_origin in gold.items()
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "events": len(gold),
        "exact_events": exact_events,
        "ambiguous_events": ambiguous_events,
        "graph_exact": int(graph_exact),
    }, details


def summarize(split, graph_type, items):
    counts = {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "events": 0,
        "exact_events": 0,
        "ambiguous_events": 0,
        "graph_exact": 0,
    }

    all_details = []

    for original in items:
        item = {**original, "_split": split}

        summary, details = evaluate_graph(
            item, graph_type
        )

        for key in counts:
            counts[key] += summary[key]

        all_details.extend(details)

    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    n_events = counts["events"]

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    return {
        "split": split,
        "graph_type": graph_type,
        "graphs": len(items),
        "events": n_events,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "event_exact": (
            counts["exact_events"] / n_events
            if n_events else 0.0
        ),
        "ambiguous_event_rate": (
            counts["ambiguous_events"] / n_events
            if n_events else 0.0
        ),
        "graph_exact": (
            counts["graph_exact"] / len(items)
            if items else 0.0
        ),
    }, all_details


def main():
    summaries = []
    details = []

    for split in SPLITS:
        path = DATA / f"benchmark_v2_{split}.json"

        if not path.exists():
            raise FileNotFoundError(path)

        with open(path, encoding="utf-8") as f:
            items = json.load(f)

        for graph_type in ["true", "observed"]:
            summary, rows = summarize(
                split, graph_type, items
            )

            summaries.append(summary)
            details.extend(rows)

    summary_df = pd.DataFrame(summaries)
    detail_df = pd.DataFrame(details)

    summary_file = (
        RESULTS / "event_oracle_v2_summary.csv"
    )

    detail_file = (
        RESULTS / "event_oracle_v2_details.csv"
    )

    summary_df.to_csv(
        summary_file, index=False
    )

    detail_df.to_csv(
        detail_file, index=False
    )

    print("\n========== EVENT ORACLE V2 ==========")

    columns = [
        "split",
        "graph_type",
        "graphs",
        "events",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "event_exact",
        "ambiguous_event_rate",
        "graph_exact",
    ]

    print(
        summary_df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n========== OBSERVED TEST ERRORS ==========")

    failures = detail_df[
        (detail_df["split"] == "test")
        & (detail_df["graph_type"] == "observed")
        & (detail_df["exact"] == 0)
    ]

    if failures.empty:
        print("None")
    else:
        print(
            failures[
                [
                    "graph_id",
                    "event_id",
                    "gold_origin",
                    "predicted_origins",
                    "n_candidates",
                    "tp",
                    "fp",
                    "fn",
                ]
            ].head(25).to_string(index=False)
        )

    # Sanity check:
    # The complete true DAG should yield exactly
    # one origin per event for this V2 generator.
    oracle = summary_df[
        summary_df["graph_type"] == "true"
    ]

    assert (oracle["fp"] == 0).all()
    assert (oracle["fn"] == 0).all()
    assert (oracle["event_exact"] == 1).all()

    print("\n[PASS] True-graph structural oracle")
    print("[SAVED]", summary_file)
    print("[SAVED]", detail_file)


if __name__ == "__main__":
    main()
