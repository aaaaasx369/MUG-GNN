import json
from pathlib import Path
import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/benchmark_v1_test.json"
DETAILS = ROOT / "results/missing_edges_v1_details.csv"

import pandas as pd

with open(DATA, encoding="utf-8") as f:
    dataset = {
        x["graph_id"]: x
        for x in json.load(f)
    }

df = pd.read_csv(DETAILS).fillna("")
df = df[
    (df["split"] == "test") &
    (abs(df["rate"] - 0.3) < 1e-8)
]

print("========== E1 FAILURE ANALYSIS ==========")

n_fail = 0
counts = {
    "disconnected_target": 0,
    "mutation_became_root": 0,
    "mutation_still_reachable": 0,
}

for _, row in df.iterrows():
    if int(row["exact"]) == 1:
        continue

    n_fail += 1

    item = dataset[row["graph_id"]]
    target = item["target"]

    true_g = nx.DiGraph()
    obs_g = nx.DiGraph()

    nodes = [c["id"] for c in item["claims"]]
    true_g.add_nodes_from(nodes)
    obs_g.add_nodes_from(nodes)

    true_g.add_edges_from(item["true_edges"])
    obs_g.add_edges_from(item["observed_edges"])

    gold = set(item["first_mutation_ground_truth"])

    predicted = (
        set(str(row["predicted"]).split(","))
        if str(row["predicted"]) else set()
    )

    missing = gold - predicted

    print(f"\nGraph: {item['graph_id']}")
    print("Target:", target)
    print("Gold:", sorted(gold))
    print("Predicted:", sorted(predicted))
    print("Missed:", sorted(missing))

    for node in sorted(missing):
        reachable = nx.has_path(obs_g, node, target)
        indegree = obs_g.in_degree(node)

        if not reachable:
            reason = "NO OBSERVED PATH TO TARGET"
            counts["disconnected_target"] += 1
        elif indegree == 0:
            reason = "MUTATION BECAME ROOT"
            counts["mutation_became_root"] += 1
        else:
            reason = "REACHABLE BUT NOT SELECTED"
            counts["mutation_still_reachable"] += 1

        print(
            f"  {node}: {reason}; "
            f"observed_indegree={indegree}"
        )

print("\n========== SUMMARY ==========")
print("Failed graphs:", n_fail)

for reason, count in counts.items():
    print(f"{reason}: {count}")

print("================================")
