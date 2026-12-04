import json
import random
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

RATES = [0.0, 0.1, 0.3, 0.5, 0.7]
SPLITS = ["train", "val", "test"]


def load_data():
    result = {}
    for split in SPLITS:
        path = DATA / f"benchmark_v1_{split}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing file: {path}\n"
                "Run 03_build_benchmark_v1.py first."
            )
        with open(path, encoding="utf-8") as f:
            result[split] = json.load(f)
    return result


def make_graph(item, edges):
    g = nx.DiGraph()
    g.add_nodes_from(c["id"] for c in item["claims"])
    g.add_edges_from(edges)
    assert nx.is_directed_acyclic_graph(g)
    return g


def locate_first(g, labels, target):
    """
    First locally mutated claim on each
    observed root-to-target path.

    This is an oracle-label diagnostic,
    not an end-to-end prediction model.
    """
    ancestors = nx.ancestors(g, target)
    relevant = ancestors | {target}
    sub = g.subgraph(relevant)

    roots = [
        n for n in sub.nodes
        if sub.in_degree(n) == 0
    ]

    first = set()

    for root in roots:
        if root == target:
            continue

        for path in nx.all_simple_paths(
            sub, root, target
        ):
            for node in path[1:]:
                if labels[node] == 1:
                    first.add(node)
                    break

    return first


def sampled_edges(item, rate):
    if rate == 0.0:
        return item["true_edges"]

    # Use saved 30% observed graph for the
    # original benchmark configuration.
    if abs(rate - 0.3) < 1e-9:
        return item["observed_edges"]

    rng = random.Random(
        f"mug-v1:{item['graph_id']}:{rate}"
    )

    return [
        e for e in item["true_edges"]
        if rng.random() >= rate
    ]


def evaluate(items, split, rate):
    tp = fp = fn = 0
    exact = 0
    zero_gold = 0
    ancestor_recall_sum = 0.0
    removed = total_edges = 0
    details = []

    for item in items:
        true_g = make_graph(
            item, item["true_edges"]
        )

        edges = sampled_edges(item, rate)
        obs_g = make_graph(item, edges)

        labels = {
            c["id"]: int(c["local_mutation"])
            for c in item["claims"]
        }

        target = item["target"]

        # Evaluate against the independently
        # stored first-mutation labels.
        gold = set(
            item["first_mutation_ground_truth"]
        )
        pred = locate_first(
            obs_g, labels, target
        )

        matched = len(pred & gold)
        false_pos = len(pred - gold)
        false_neg = len(gold - pred)

        tp += matched
        fp += false_pos
        fn += false_neg
        exact += int(pred == gold)
        zero_gold += int(len(gold) == 0)

        true_anc = nx.ancestors(true_g, target)
        obs_anc = nx.ancestors(obs_g, target)

        anc_recall = (
            len(obs_anc & true_anc) / len(true_anc)
            if true_anc else 1.0
        )
        ancestor_recall_sum += anc_recall

        total_edges += len(item["true_edges"])
        removed += (
            len(item["true_edges"]) - len(edges)
        )

        details.append({
            "split": split,
            "rate": rate,
            "graph_id": item["graph_id"],
            "target": target,
            "gold": ",".join(sorted(gold)),
            "predicted": ",".join(sorted(pred)),
            "tp": matched,
            "fp": false_pos,
            "fn": false_neg,
            "exact": int(pred == gold),
            "ancestor_recall": anc_recall,
        })

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "split": split,
        "rate": rate,
        "graphs": len(items),
        "actual_missing_rate": (
            removed / total_edges if total_edges else 0.0
        ),
        "ancestor_recall": (
            ancestor_recall_sum / len(items)
        ),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_match": exact / len(items),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "empty_gold_graphs": zero_gold,
    }, details


def main():
    dataset = load_data()

    rows = []
    all_details = []

    for split in SPLITS:
        for rate in RATES:
            summary, details = evaluate(
                dataset[split], split, rate
            )
            rows.append(summary)
            all_details.extend(details)

    summary_df = pd.DataFrame(rows)
    detail_df = pd.DataFrame(all_details)

    summary_path = (
        RESULTS / "missing_edges_v1_summary.csv"
    )
    detail_path = (
        RESULTS / "missing_edges_v1_details.csv"
    )

    summary_df.to_csv(summary_path, index=False)
    detail_df.to_csv(detail_path, index=False)

    for split in SPLITS:
        part = summary_df[
            summary_df["split"] == split
        ]

        print(
            f"\n========== {split.upper()} "
            "MISSING EDGE EXPERIMENT =========="
        )

        cols = [
            "rate",
            "actual_missing_rate",
            "ancestor_recall",
            "precision",
            "recall",
            "f1",
            "exact_match",
        ]

        print(
            part[cols].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )

    print("\n========== TEST COUNTS ==========")
    test = summary_df[
        summary_df["split"] == "test"
    ]

    print(
        test[
            ["rate", "tp", "fp", "fn",
             "empty_gold_graphs"]
        ].to_string(index=False)
    )

    print("\n========== OUTPUT FILES ==========")
    print(summary_path)
    print(detail_path)
    print("==================================")


if __name__ == "__main__":
    main()
