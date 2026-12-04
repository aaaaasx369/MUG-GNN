#!/usr/bin/env python3
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results"

SPLITS = ("train", "val", "test")


def log(*args):
    print(*args, flush=True)


def words(text):
    return set(
        re.findall(
            r"[a-z0-9]+",
            str(text).casefold()
        )
    )


def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def load_data():
    result = {}

    for split in SPLITS:
        path = DATA / f"benchmark_v5_{split}.json"

        if not path.exists():
            raise FileNotFoundError(path)

        result[split] = json.loads(
            path.read_text(encoding="utf-8")
        )

        log("[LOAD]", split, len(result[split]))

    ids = [
        graph["graph_id"]
        for graphs in result.values()
        for graph in graphs
    ]

    if len(ids) != len(set(ids)):
        raise RuntimeError(
            "Graph IDs overlap across splits"
        )

    return result


def ancestry(node_id, edges):
    parents = defaultdict(list)

    for src, dst in edges:
        parents[dst].append(src)

    reachable = {node_id}
    stack = [node_id]

    while stack:
        current = stack.pop()

        for parent in parents[current]:
            if parent not in reachable:
                reachable.add(parent)
                stack.append(parent)

    return reachable


def validate(graph):
    claims = graph["claims"]

    nodes = {
        node["id"]: node
        for node in claims
    }

    if len(nodes) != len(claims):
        raise RuntimeError("Duplicate claim IDs")

    target = graph["target"]

    if target not in nodes:
        raise RuntimeError("Target node missing")

    true_edges = [
        tuple(edge)
        for edge in graph["true_edges"]
    ]

    observed_edges = [
        tuple(edge)
        for edge in graph["observed_edges"]
    ]

    true_edge_set = set(true_edges)

    for name, edges in [
        ("true", true_edges),
        ("observed", observed_edges),
    ]:
        for a, b in edges:
            if a not in nodes or b not in nodes:
                raise RuntimeError(
                    f"{name}: unknown node"
                )

            if nodes[a]["time"] >= nodes[b]["time"]:
                raise RuntimeError(
                    f"{name}: temporal violation"
                )

    # Do not require observed_edges to be a strict
    # subset silently; record unexpected edges.
    observed_not_true = (
        set(observed_edges) - true_edge_set
    )

    gold = graph.get(
        "gold_target_fact_origins", {}
    )

    if not isinstance(gold, dict):
        raise RuntimeError(
            "Gold origins must be a dict"
        )

    for fact, origins in gold.items():
        if not isinstance(origins, list):
            raise RuntimeError(
                f"Fact {fact}: origins is not a list"
            )

        for origin in origins:
            if origin not in nodes:
                raise RuntimeError(
                    f"Unknown origin {origin}"
                )

            if nodes[origin]["time"] > nodes[target]["time"]:
                raise RuntimeError(
                    "Origin occurs after target"
                )

    return (
        nodes,
        true_edges,
        observed_edges,
        observed_not_true,
    )


def baseline_candidates(
    graph,
    nodes,
    observed_edges,
):
    target = graph["target"]

    ancestors = ancestry(
        target, observed_edges
    )

    parent_map = defaultdict(list)

    for a, b in observed_edges:
        parent_map[b].append(a)

    target_words = words(
        nodes[target]["text"]
    )

    scores = []

    for node_id in ancestors:
        node = nodes[node_id]

        if node_id == target:
            # Target can introduce unsupported claims.
            pass

        parents = parent_map[node_id]

        current = words(node["text"])

        inherited = set()

        for parent in parents:
            inherited |= words(
                nodes[parent]["text"]
            )

        novel = (
            len(current - inherited)
            / max(1, len(current))
        )

        similarity = jaccard(
            current,
            target_words
        )

        # Nodes without observed parents can be
        # disconnected or true roots. The heuristic
        # discounts them; it does not use gold labels.
        penalty = 0.45 if not parents else 1.0

        score = (
            novel
            * (0.25 + 0.75 * similarity)
            * penalty
        )

        scores.append({
            "node_id": node_id,
            "score": float(score),
            "time": node["time"],
            "has_observed_parent": int(bool(parents)),
        })

    scores.sort(
        key=lambda x: (
            -x["score"],
            x["time"],
            str(x["node_id"]),
        )
    )

    return scores


def predict(scores, threshold, cap):
    chosen = [
        row["node_id"]
        for row in scores
        if row["score"] >= threshold
    ]

    return set(chosen[:cap])


def evaluate(records, threshold, cap):
    rows = []

    for record in records:
        prediction = predict(
            record["scores"],
            threshold,
            cap,
        )

        gold = set(record["gold_origin_union"])

        tp = len(prediction & gold)
        fp = len(prediction - gold)
        fn = len(gold - prediction)

        rows.append({
            "graph_id": record["graph_id"],
            "split": record["split"],
            "gold_count": len(gold),
            "predicted_count": len(prediction),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "exact": int(
                prediction == gold
            ),
            "nonempty": int(bool(gold)),
            "predicted_origins": json.dumps(
                sorted(prediction)
            ),
            "gold_origins": json.dumps(
                sorted(gold)
            ),
        })

    df = pd.DataFrame(rows)

    TP = df["tp"].sum()
    FP = df["fp"].sum()
    FN = df["fn"].sum()

    nonempty = df[
        df["nonempty"] == 1
    ]

    return {
        "exact": df["exact"].mean(),
        "nonempty_exact": (
            nonempty["exact"].mean()
            if len(nonempty) else np.nan
        ),
        "origin_f1": (
            2*TP/max(1, 2*TP+FP+FN)
        ),
        "mean_pred_count": (
            df["predicted_count"].mean()
        ),
    }, df


def construct_records(dataset):
    records = []
    graph_rows = []
    fact_rows = []
    anomaly_rows = []

    for split, graphs in dataset.items():
        for graph in graphs:
            graph_id = graph["graph_id"]

            nodes, true_edges, observed_edges, extras = (
                validate(graph)
            )

            target = graph["target"]

            true_ancestors = ancestry(
                target, true_edges
            )

            observed_ancestors = ancestry(
                target, observed_edges
            )

            gold_by_fact = graph.get(
                "gold_target_fact_origins", {}
            )

            all_gold = set()

            for origins in gold_by_fact.values():
                all_gold.update(origins)

            true_reachable = (
                all_gold <= true_ancestors
            )

            observed_reachable = (
                all_gold <= observed_ancestors
            )

            records.append({
                "graph_id": graph_id,
                "split": split,
                "scores": baseline_candidates(
                    graph,
                    nodes,
                    observed_edges,
                ),
                "gold_origin_union": sorted(all_gold),
            })

            graph_rows.append({
                "graph_id": graph_id,
                "split": split,
                "nodes": len(nodes),
                "true_edges": len(true_edges),
                "observed_edges": len(observed_edges),
                "observed_not_true": len(extras),
                "unsupported_fact_count": len(gold_by_fact),
                "unique_origin_count": len(all_gold),
                "has_unsupported_fact": int(
                    bool(gold_by_fact)
                ),
                "has_multiple_origins": int(
                    len(all_gold) >= 2
                ),
                "gold_origin_true_reachable": int(
                    true_reachable
                ),
                "gold_origin_observed_reachable": int(
                    observed_reachable
                ),
            })

            for fact, origins in gold_by_fact.items():
                for origin in origins:
                    introduced = nodes[origin].get(
                        "introduced_unsupported", []
                    )

                    fact_rows.append({
                        "graph_id": graph_id,
                        "split": split,
                        "target": target,
                        "fact_id": fact,
                        "gold_origin": origin,
                        "gold_origin_time": nodes[origin]["time"],
                        "true_ancestor": int(
                            origin in true_ancestors
                        ),
                        "observed_ancestor": int(
                            origin in observed_ancestors
                        ),
                        "origin_lists_fact_as_introduced": int(
                            fact in introduced
                            if isinstance(introduced, list)
                            else False
                        ),
                    })

            if extras:
                anomaly_rows.append({
                    "graph_id": graph_id,
                    "split": split,
                    "extra_edges": json.dumps(
                        sorted(extras)
                    ),
                })

    return (
        records,
        pd.DataFrame(graph_rows),
        pd.DataFrame(fact_rows),
        pd.DataFrame(anomaly_rows),
    )


def main():
    dataset = load_data()

    records, graphs, facts, anomalies = (
        construct_records(dataset)
    )

    graphs.to_csv(
        OUT / "mug_e7t_v5_graph_audit.csv",
        index=False
    )

    facts.to_csv(
        OUT / "mug_e7t_v5_fact_origins.csv",
        index=False
    )

    anomalies.to_csv(
        OUT / "mug_e7t_v5_edge_anomalies.csv",
        index=False
    )

    val = [
        record for record in records
        if record["split"] == "val"
    ]

    test = [
        record for record in records
        if record["split"] == "test"
    ]

    configurations = []

    best = None

    for threshold in np.linspace(
        0.0, 0.8, 33
    ):
        for cap in (1, 2, 3, 4, 6, 10):
            stats, _ = evaluate(
                val, threshold, cap
            )

            objective = (
                stats["nonempty_exact"]
                if np.isfinite(
                    stats["nonempty_exact"]
                ) else -1.0,
                stats["origin_f1"],
                stats["exact"],
                -cap,
            )

            configurations.append({
                "threshold": float(threshold),
                "cap": cap,
                **stats,
            })

            if best is None or objective > best[0]:
                best = (
                    objective,
                    float(threshold),
                    cap,
                )

    _, threshold, cap = best

    pd.DataFrame(configurations).to_csv(
        OUT / "mug_e7t_v5_val_tuning.csv",
        index=False
    )

    test_stats, test_detail = evaluate(
        test, threshold, cap
    )

    test_detail.to_csv(
        OUT / "mug_e7t_v5_test_predictions.csv",
        index=False
    )

    test_graphs = graphs[
        graphs["split"] == "test"
    ]

    summary = pd.DataFrame([{
        "model": "observed_graph_text_novelty",
        "selected_threshold": threshold,
        "selected_cap": cap,
        "test_graphs": len(test),
        **test_stats,
        "fraction_multi_origin": (
            test_graphs["has_multiple_origins"].mean()
        ),
        "true_graph_origin_reachability": (
            test_graphs[
                "gold_origin_true_reachable"
            ].mean()
        ),
        "observed_graph_origin_reachability": (
            test_graphs[
                "gold_origin_observed_reachable"
            ].mean()
        ),
    }])

    summary.to_csv(
        OUT / "mug_e7t_v5_baseline_summary.csv",
        index=False
    )

    audit_summary = (
        graphs.groupby("split", as_index=False)
        .agg(
            graphs=("graph_id", "count"),
            avg_nodes=("nodes", "mean"),
            avg_true_edges=("true_edges", "mean"),
            avg_observed_edges=("observed_edges", "mean"),
            graphs_with_unsupported=(
                "has_unsupported_fact", "sum"
            ),
            graphs_with_multiple_origins=(
                "has_multiple_origins", "sum"
            ),
            true_origin_reachable=(
                "gold_origin_true_reachable", "mean"
            ),
            observed_origin_reachable=(
                "gold_origin_observed_reachable", "mean"
            ),
            unexpected_observed_edges=(
                "observed_not_true", "sum"
            ),
        )
    )

    audit_summary.to_csv(
        OUT / "mug_e7t_v5_audit_summary.csv",
        index=False
    )

    log("\n========== V5 DAG AUDIT ==========")
    log(audit_summary.to_string(index=False))

    log("\n========== V5 TEST BASELINE ==========")
    log(summary.to_string(index=False))

    if len(anomalies):
        log(
            "[WARNING] Observed edges not present "
            "in true_edges:",
            len(anomalies)
        )

    if len(facts):
        log(
            "[FACT LABEL AUDIT] Origin introduced agreement:",
            round(
                facts[
                    "origin_lists_fact_as_introduced"
                ].mean(),
                4
            )
        )

    log(
        "\n[NOTE] Gold labels are used only "
        "for auditing, validation tuning and "
        "test scoring, never as model inputs."
    )

    log("\n[DONE] E7-T2 completed")


if __name__ == "__main__":
    main()
