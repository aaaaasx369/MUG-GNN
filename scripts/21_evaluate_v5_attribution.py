import json
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

METHODS = [
    "earliest_carrier",
    "observed_graph",
    "complete_temporal",
    "true_graph_oracle",
]


def load(split):
    path = DATA / f"benchmark_v5_{split}.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_graph(nodes, edges):
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    g.add_edges_from(map(tuple, edges))
    assert nx.is_directed_acyclic_graph(g)
    return g


def trace_fact_origins(graph, facts, target, fact):
    """
    Fact-constrained backward provenance tracing.

    Traverse an edge parent -> child ONLY IF:
        fact in facts[parent]
        AND
        fact in facts[child].

    A node is a candidate origin if it carries
    the fact but has no observed parent carrying
    that same fact.

    Does NOT access:
        introduced_unsupported
        unsupported_lineage
        gold_target_fact_origins
    """
    assert fact in facts[target]

    visited = set()
    stack = [target]
    origins = set()

    while stack:
        node = stack.pop()

        if node in visited:
            continue

        visited.add(node)

        if fact not in facts[node]:
            continue

        carrying_parents = [
            parent
            for parent in graph.predecessors(node)
            if fact in facts[parent]
        ]

        if not carrying_parents:
            origins.add(node)
        else:
            stack.extend(carrying_parents)

    return origins


def predict(item, method):
    claims = {
        c["id"]: c
        for c in item["claims"]
    }

    facts = {
        n: set(c["facts"])
        for n, c in claims.items()
    }

    times = {
        n: c["time"]
        for n, c in claims.items()
    }

    target = item["target"]

    unsupported = sorted(
        fact
        for fact in facts[target]
        if fact.startswith("u_")
    )

    if method == "earliest_carrier":
        predictions = {}

        for fact in unsupported:
            carriers = [
                node
                for node in claims
                if fact in facts[node]
            ]

            earliest = min(
                times[node] for node in carriers
            )

            predictions[fact] = {
                node for node in carriers
                if times[node] == earliest
            }

        return predictions

    if method == "observed_graph":
        edges = item["observed_edges"]

    elif method == "true_graph_oracle":
        edges = item["true_edges"]

    elif method == "complete_temporal":
        edges = [
            (u, v)
            for u in claims
            for v in claims
            if times[u] < times[v]
        ]

    else:
        raise ValueError(method)

    graph = build_graph(claims, edges)

    predictions = {}

    for fact in unsupported:
        predictions[fact] = trace_fact_origins(
            graph, facts, target, fact
        )

    return predictions


def evaluate(split, method, dataset):
    tp = fp = fn = 0
    exact_facts = 0
    total_facts = 0

    exact_graphs_all = 0
    exact_graphs_nonempty = 0
    nonempty_graphs = 0

    multi_origin_facts = 0
    details = []

    for item in dataset:
        pred = predict(item, method)

        # Gold fields are read ONLY for scoring.
        gold = {
            fact: set(origins)
            for fact, origins in item[
                "gold_target_fact_origins"
            ].items()
        }

        assert set(pred) == set(gold)

        graph_correct = True

        if gold:
            nonempty_graphs += 1

        for fact, gold_set in sorted(gold.items()):
            pred_set = pred[fact]

            t = len(pred_set & gold_set)
            f_p = len(pred_set - gold_set)
            f_n = len(gold_set - pred_set)

            tp += t
            fp += f_p
            fn += f_n

            exact = pred_set == gold_set

            exact_facts += int(exact)
            total_facts += 1
            multi_origin_facts += int(
                len(gold_set) > 1
            )

            graph_correct &= exact

            details.append({
                "split": split,
                "method": method,
                "graph_id": item["graph_id"],
                "target": item["target"],
                "fact": fact,
                "gold_origins": ",".join(
                    sorted(gold_set)
                ),
                "pred_origins": ",".join(
                    sorted(pred_set)
                ),
                "gold_count": len(gold_set),
                "pred_count": len(pred_set),
                "tp": t,
                "fp": f_p,
                "fn": f_n,
                "exact": int(exact),
            })

        exact_graphs_all += int(graph_correct)

        if gold:
            exact_graphs_nonempty += int(
                graph_correct
            )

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

    summary = {
        "split": split,
        "method": method,
        "graphs": len(dataset),
        "nonempty_graphs": nonempty_graphs,
        "target_facts": total_facts,
        "multi_origin_facts": multi_origin_facts,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fact_exact": (
            exact_facts / total_facts
            if total_facts else float("nan")
        ),
        "graph_exact_all": (
            exact_graphs_all / len(dataset)
            if dataset else float("nan")
        ),
        "graph_exact_nonempty": (
            exact_graphs_nonempty / nonempty_graphs
            if nonempty_graphs else float("nan")
        ),
    }

    return summary, details


def run_unit_tests():
    """
    Test 1:
    Earlier mutation is omitted; a later
    mutation of the same fact reaches target.

    A(f) -> B(no f) -> C(f) -> T(f)

    Expected target origin: C, not A.
    """
    g = nx.DiGraph([
        ("A", "B"),
        ("B", "C"),
        ("C", "T"),
    ])

    facts = {
        "A": {"u_x"},
        "B": set(),
        "C": {"u_x"},
        "T": {"u_x"},
    }

    result = trace_fact_origins(
        g, facts, "T", "u_x"
    )

    assert result == {"C"}, result

    """
    Test 2:
    Two independent origins both reach T.

    A(f) -> T(f)
    B(f) -> T(f)

    Expected: {A, B}.
    """
    g = nx.DiGraph([
        ("A", "T"),
        ("B", "T"),
    ])

    facts = {
        "A": {"u_x"},
        "B": {"u_x"},
        "T": {"u_x"},
    }

    result = trace_fact_origins(
        g, facts, "T", "u_x"
    )

    assert result == {"A", "B"}, result

    """
    Test 3:
    Fact exists on a disconnected branch,
    which must not become a target origin.
    """
    g = nx.DiGraph([
        ("A", "X"),
        ("B", "T"),
    ])

    facts = {
        "A": {"u_x"},
        "X": {"u_x"},
        "B": {"u_x"},
        "T": {"u_x"},
    }

    result = trace_fact_origins(
        g, facts, "T", "u_x"
    )

    assert result == {"B"}, result

    print("[PASS] Three fact-provenance unit tests")


def main():
    run_unit_tests()

    summaries = []
    details = []

    for split in SPLITS:
        dataset = load(split)

        for method in METHODS:
            summary, rows = evaluate(
                split, method, dataset
            )

            summaries.append(summary)
            details.extend(rows)

    summary_df = pd.DataFrame(summaries)
    detail_df = pd.DataFrame(details)

    summary_path = (
        OUT / "v5_attribution_summary.csv"
    )

    detail_path = (
        OUT / "v5_attribution_details.csv"
    )

    summary_df.to_csv(
        summary_path, index=False
    )

    detail_df.to_csv(
        detail_path, index=False
    )

    columns = [
        "method",
        "graphs",
        "target_facts",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "fact_exact",
        "graph_exact_nonempty",
    ]

    for split in SPLITS:
        print(
            f"\n========== V5 {split.upper()} "
            "ATTRIBUTION =========="
        )

        part = summary_df[
            summary_df["split"] == split
        ]

        print(
            part[columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )

    print("\n========== STRICT ORACLE CHECKS ==========")

    oracle = summary_df[
        summary_df["method"] == "true_graph_oracle"
    ]

    for _, row in oracle.iterrows():
        assert row["fp"] == 0, row.to_dict()
        assert row["fn"] == 0, row.to_dict()
        assert row["fact_exact"] == 1.0, row.to_dict()
        assert row[
            "graph_exact_nonempty"
        ] == 1.0, row.to_dict()

        print(
            f"[PASS] {row['split'].upper()} "
            "true-graph oracle: "
            "F1=1.0000, FactExact=1.0000"
        )

    print("\n========== TEST OBSERVED FAILURES ==========")

    failures = detail_df[
        (detail_df["split"] == "test")
        & (detail_df["method"] == "observed_graph")
        & (detail_df["exact"] == 0)
    ]

    if failures.empty:
        print("None")
    else:
        print(
            failures[
                [
                    "graph_id",
                    "fact",
                    "gold_origins",
                    "pred_origins",
                    "tp",
                    "fp",
                    "fn",
                ]
            ].head(20).to_string(index=False)
        )

    print("\n[SAVED]", summary_path)
    print("[SAVED]", detail_path)


if __name__ == "__main__":
    main()
