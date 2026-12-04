import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
output = root / "data/raw/demo_graph.json"

claims = [
    {
        "id": "A",
        "text": "Revenue may increase by 10% next year.",
        "time": 1,
        "local_mutation": 0,
        "inherited_unsupported": 0
    },
    {
        "id": "B",
        "text": "Revenue is expected to increase by approximately 10%.",
        "time": 2,
        "local_mutation": 0,
        "inherited_unsupported": 0
    },
    {
        "id": "C",
        "text": "Revenue is guaranteed to increase by 10%.",
        "time": 3,
        "local_mutation": 1,
        "inherited_unsupported": 0
    },
    {
        "id": "D",
        "text": "The company guarantees 10% revenue growth.",
        "time": 4,
        "local_mutation": 0,
        "inherited_unsupported": 1
    }
]

data = {
    "graph_id": "demo_001",
    "target": "D",
    "claims": claims,
    "true_edges": [
        ["A", "B"],
        ["B", "C"],
        ["C", "D"]
    ],
    "observed_edges": [
        ["A", "B"],
        ["C", "D"]
    ],
    "first_mutation_ground_truth": ["C"]
}

output.parent.mkdir(parents=True, exist_ok=True)

with open(output, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print("Created:", output)
print("Claims:", len(claims))
print("True edges:", len(data["true_edges"]))
print("Observed edges:", len(data["observed_edges"]))
print("First mutation GT:", data["first_mutation_ground_truth"])
