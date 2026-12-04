import json
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data/processed/benchmark_v1_test.json"


def make_graph(nodes, edges):
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    g.add_edges_from(edges)
    assert nx.is_directed_acyclic_graph(g)
    return g


def locate(g, labels, target, true_roots=None):
    """
    Original: skips the first node of every path.
    Root-aware: skips a path's first node only
    if it is a true root in the complete graph.
    """
    relevant = nx.ancestors(g, target) | {target}
    sub = g.subgraph(relevant)

    roots = [
        n for n in sub.nodes
        if sub.in_degree(n) == 0
    ]

    result = set()

    for root in roots:
        # A zero-length path is not a transmission.
        # But an observed root may be a mutated node
        # with a hidden parent, so handle it explicitly.
        if root == target:
            if (
                true_roots is not None
                and root not in true_roots
                and labels[root] == 1
            ):
                result.add(root)
            continue

        for path in nx.all_simple_paths(sub, root, target):
            start = 1

            if (
                true_roots is not None
                and root not in true_roots
            ):
                start = 0

            for node in path[start:]:
                if labels[node] == 1:
                    result.add(node)
                    break

    return result


def metrics(tp, fp, fn, exact, n):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0

    return p, r, f1, exact / n


def main():
    with open(PATH, encoding="utf-8") as f:
        dataset = json.load(f)

    totals = {
        name: {
            "tp": 0, "fp": 0,
            "fn": 0, "exact": 0
        }
        for name in [
            "original",
            "root_aware",
            "reachable_gold"
        ]
    }

    print("========== PER-GRAPH DIAGNOSTIC ==========")

    for item in dataset:
        claims = {
            c["id"]: c for c in item["claims"]
        }
        nodes = list(claims)

        true_g = make_graph(nodes, item["true_edges"])
        obs_g = make_graph(nodes, item["observed_edges"])

        labels = {
            n: int(c["local_mutation"])
            for n, c in claims.items()
        }

        true_roots = {
            n for n in true_g.nodes
            if true_g.in_degree(n) == 0
        }

        target = item["target"]
        gold = set(item["first_mutation_ground_truth"])

        original = locate(obs_g, labels, target)

        root_aware = locate(
            obs_g, labels, target, true_roots
        )

        # Diagnostic ceiling based on target reachability.
        reachable = nx.ancestors(obs_g, target) | {target}
        reachable_gold = gold & reachable

        predictions = {
            "original": original,
            "root_aware": root_aware,
            "reachable_gold": reachable_gold
        }

        for name, pred in predictions.items():
            t = totals[name]
            t["tp"] += len(pred & gold)
            t["fp"] += len(pred - gold)
            t["fn"] += len(gold - pred)
            t["exact"] += int(pred == gold)

        if original != gold:
            print(f"\n{item['graph_id']} target={target}")
            print("  Gold:       ", sorted(gold))
            print("  Original:   ", sorted(original))
            print("  Root-aware: ", sorted(root_aware))
            print("  Reachable:  ", sorted(reachable_gold))

    print("\n========== TEST SUMMARY ==========")
    print(
        f"{'Method':<20} {'P':>7} {'R':>7}"
        f" {'F1':>7} {'Exact':>7}"
    )

    for name, t in totals.items():
        p, r, f1, exact = metrics(
            t["tp"], t["fp"], t["fn"],
            t["exact"], len(dataset)
        )

        print(
            f"{name:<20} "
            f"{p:7.4f} {r:7.4f} "
            f"{f1:7.4f} {exact:7.4f}"
        )

        print(
            f"  counts: TP={t['tp']} "
            f"FP={t['fp']} FN={t['fn']}"
        )


if __name__ == "__main__":
    main()
