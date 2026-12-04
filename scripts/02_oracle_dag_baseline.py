import json
from pathlib import Path
import networkx as nx

root = Path(__file__).resolve().parents[1]
path = root / "data/raw/demo_graph.json"

with open(path, encoding="utf-8") as f:
    data = json.load(f)

G = nx.DiGraph()
claims = {c["id"]: c for c in data["claims"]}

G.add_nodes_from(claims)
G.add_edges_from(data["true_edges"])

assert nx.is_directed_acyclic_graph(G)

target = data["target"]

# Include the target and all of its ancestors.
relevant = nx.ancestors(G, target) | {target}
subgraph = G.subgraph(relevant)

first_mutations = set()

for node in subgraph.nodes:
    # Start from roots of the target's ancestry subgraph.
    if subgraph.in_degree(node) != 0:
        continue

    for path in nx.all_simple_paths(subgraph, node, target):
        for claim_id in path[1:]:
            if claims[claim_id]["local_mutation"] == 1:
                first_mutations.add(claim_id)
                break

predicted = sorted(first_mutations)
ground_truth = sorted(data["first_mutation_ground_truth"])

print("========== ORACLE DAG BASELINE ==========")
print("Target:", target)
print("Predicted:", predicted)
print("Ground Truth:", ground_truth)
print("Exact Match:", predicted == ground_truth)
print("=========================================")
