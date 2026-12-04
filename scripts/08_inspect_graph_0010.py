import json
from pathlib import Path
import networkx as nx

root = Path(__file__).resolve().parents[1]
path = root / "data/processed/benchmark_v1_test.json"

with open(path, encoding="utf-8") as f:
    dataset = json.load(f)

item = next(
    x for x in dataset
    if x["graph_id"] == "graph_0010"
)

claims = {c["id"]: c for c in item["claims"]}

true_g = nx.DiGraph()
true_g.add_nodes_from(claims)
true_g.add_edges_from(item["true_edges"])

obs_g = nx.DiGraph()
obs_g.add_nodes_from(claims)
obs_g.add_edges_from(item["observed_edges"])

target = item["target"]

print("========== GRAPH 0010 ==========")
print("Target:", target)
print("Gold:", item["first_mutation_ground_truth"])

print("\n========== CLAIMS ==========")
for n in nx.topological_sort(true_g):
    c = claims[n]
    print(
        n,
        "local_mutation=", c["local_mutation"],
        "inherited=", c["inherited_unsupported"],
        "type=", c["transformation"]
    )
    print("  text:", c["text"])

print("\n========== TRUE EDGES ==========")
for u, v in true_g.edges():
    print(f"{u} -> {v}")

print("\n========== MISSING EDGES ==========")
missing = set(true_g.edges()) - set(obs_g.edges())
for u, v in sorted(missing):
    print(f"{u} -> {v}")

print("\n========== OBSERVED ROOTS ==========")
for n in obs_g.nodes():
    if obs_g.in_degree(n) == 0:
        print(
            n,
            "true_root=", true_g.in_degree(n) == 0
        )

print("\n========== OBSERVED PATHS ==========")
anc = nx.ancestors(obs_g, target) | {target}
sub = obs_g.subgraph(anc)

for root_node in sub.nodes():
    if sub.in_degree(root_node) != 0:
        continue

    if root_node == target:
        print([target])
        continue

    for path_nodes in nx.all_simple_paths(
        sub, root_node, target
    ):
        mutations = [
            n for n in path_nodes
            if claims[n]["local_mutation"] == 1
        ]

        print(
            " -> ".join(path_nodes),
            "| mutations:", mutations,
            "| selected_first:",
            mutations[:1]
        )

print("================================")
