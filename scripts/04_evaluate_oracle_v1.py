import json
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"


def locate_first(graph, labels, target):
    """
    Find the first locally unsupported mutation
    along each root-to-target path.
    """
    relevant = nx.ancestors(graph, target) | {target}
    subgraph = graph.subgraph(relevant)

    roots = [
        n for n in subgraph.nodes
        if subgraph.in_degree(n) == 0
    ]

    result = set()

    for root in roots:
        if root == target:
            continue

        for path in nx.all_simple_paths(
            subgraph, root, target
        ):
            for node in path[1:]:
                if labels[node] == 1:
                    result.add(node)
                    break

    return result


def main():
    total = 0
    correct = 0
    failures = []

    for split in ["train", "val", "test"]:
        path = DATA / f"benchmark_v1_{split}.json"

        if not path.exists():
            raise FileNotFoundError(
                f"Missing dataset: {path}\n"
                "Run python scripts/03_build_benchmark_v1.py first."
            )

        with open(path, encoding="utf-8") as f:
            graphs = json.load(f)

        split_correct = 0

        for item in graphs:
            G = nx.DiGraph()

            claims = {
                c["id"]: c
                for c in item["claims"]
            }

            G.add_nodes_from(claims)
            G.add_edges_from(item["true_edges"])

            assert nx.is_directed_acyclic_graph(G)

            labels = {
                k: c["local_mutation"]
                for k, c in claims.items()
            }

            predicted = locate_first(
                G,
                labels,
                item["target"]
            )

            expected = set(
                item["first_mutation_ground_truth"]
            )

            total += 1

            if predicted == expected:
                correct += 1
                split_correct += 1
            else:
                failures.append({
                    "graph_id": item["graph_id"],
                    "predicted": sorted(predicted),
                    "expected": sorted(expected)
                })

        print(
            f"[{split.upper()}] "
            f"exact={split_correct}/{len(graphs)}"
        )

    print("\n========== ORACLE BENCHMARK ==========")
    print("Total:", total)
    print("Correct:", correct)
    print("Exact Match Accuracy:", correct / total)
    print("Failures:", len(failures))
    print("======================================")

    for failure in failures[:10]:
        print(failure)

    assert correct == total, (
        "Oracle evaluation failed. "
        "Check ground-truth generation."
    )


if __name__ == "__main__":
    main()
