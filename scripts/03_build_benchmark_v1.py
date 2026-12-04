import json
import random
from pathlib import Path
from collections import Counter

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
NUM_GRAPHS = 100
MISSING_EDGE_RATE = 0.30

rng = random.Random(SEED)


def first_mutations(graph, labels, target):
    """
    Oracle first-mutation locations on each
    root-to-target path.

    Only non-root nodes can introduce a
    local transformation.
    """
    relevant = nx.ancestors(graph, target) | {target}
    subgraph = graph.subgraph(relevant)

    result = set()

    roots = [
        v for v in subgraph.nodes
        if subgraph.in_degree(v) == 0
    ]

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

    return sorted(result)


def make_graph(index):
    n = rng.randint(8, 14)
    nodes = [f"v{i}" for i in range(n)]

    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)

    # First two nodes are independent roots.
    # Every subsequent node has 1-3 parents.
    for i in range(2, n):
        max_parents = min(3, i)

        parent_count = rng.choices(
            [1, 2, 3],
            weights=[0.40, 0.45, 0.15][:max_parents],
            k=1
        )[0]

        parent_count = min(parent_count, max_parents)

        parents = rng.sample(nodes[:i], parent_count)

        for parent in parents:
            graph.add_edge(parent, nodes[i])

    assert nx.is_directed_acyclic_graph(graph)

    target = nodes[-1]

    labels = {}
    inherited = {}
    claims = []

    for i, node in enumerate(nodes):
        parents = list(graph.predecessors(node))

        if not parents:
            local = 0
            inherited_value = 0
            transformation = "ROOT"
        else:
            local = int(rng.random() < 0.25)

            inherited_value = int(
                any(
                    labels[p] == 1 or inherited[p] == 1
                    for p in parents
                )
            )

            transformation = (
                "UNSUPPORTED_MODALITY_SHIFT"
                if local
                else "SUPPORTED_RESTATEMENT"
            )

        labels[node] = local
        inherited[node] = inherited_value

        if transformation == "ROOT":
            content = (
                f"Source statement {i}: "
                "The company may report revenue growth."
            )
        elif local:
            content = (
                f"Claim {i}: "
                "The company guarantees revenue growth."
            )
        else:
            content = (
                f"Claim {i}: "
                "The company may report revenue growth."
            )

        claims.append({
            "id": node,
            "text": content,
            "time": i + 1,
            "transformation": transformation,
            "local_mutation": local,
            "inherited_unsupported": inherited_value
        })

    true_edges = [
        [u, v] for u, v in graph.edges
    ]

    observed_edges = [
        [u, v] for u, v in true_edges
        if rng.random() >= MISSING_EDGE_RATE
    ]

    # The true graph is used only for oracle
    # labels and controlled evaluation.
    gt = first_mutations(graph, labels, target)

    return {
        "graph_id": f"graph_{index:04d}",
        "target": target,
        "claims": claims,
        "true_edges": true_edges,
        "observed_edges": observed_edges,
        "first_mutation_ground_truth": gt,
        "generation_config": {
            "missing_edge_rate": MISSING_EDGE_RATE
        }
    }


def main():
    graphs = [
        make_graph(i)
        for i in range(NUM_GRAPHS)
    ]

    # Graph-level split, not node-level split.
    rng.shuffle(graphs)

    train = graphs[:70]
    val = graphs[70:85]
    test = graphs[85:]

    for name, subset in [
        ("train", train),
        ("val", val),
        ("test", test)
    ]:
        path = OUT / f"benchmark_v1_{name}.json"

        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                subset,
                f,
                ensure_ascii=False,
                indent=2
            )

        print(f"[SAVED] {name}: {len(subset)} graphs")

    all_graphs = train + val + test

    total_nodes = sum(
        len(g["claims"]) for g in all_graphs
    )

    total_edges = sum(
        len(g["true_edges"]) for g in all_graphs
    )

    observed_edges = sum(
        len(g["observed_edges"]) for g in all_graphs
    )

    mutation_graphs = sum(
        bool(g["first_mutation_ground_truth"])
        for g in all_graphs
    )

    multi_parent_nodes = 0

    for g in all_graphs:
        degree = Counter(v for u, v in g["true_edges"])
        multi_parent_nodes += sum(
            count >= 2 for count in degree.values()
        )

    print("\n========== BENCHMARK V1 ==========")
    print("Graphs:", len(all_graphs))
    print("Nodes:", total_nodes)
    print("True edges:", total_edges)
    print("Observed edges:", observed_edges)
    print("Hidden edges:", total_edges - observed_edges)
    print("Multi-parent nodes:", multi_parent_nodes)
    print("Graphs with first mutation:", mutation_graphs)
    print("Graphs without first mutation:",
          len(all_graphs) - mutation_graphs)
    print("==================================")


if __name__ == "__main__":
    main()
