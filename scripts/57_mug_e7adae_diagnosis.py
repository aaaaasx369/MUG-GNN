#!/usr/bin/env python3

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/mug_e7adae"

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

S = load(
    "v6_main",
    ROOT / "scripts/55_mug_e7aabc_full.py"
)

AD = load(
    "adae_main",
    ROOT / "scripts/56_mug_e7adae.py"
)

views = AD.load_graphs(
    S,
    ROOT / "results/mug_e7aabc/data"
)

train = views["train"]
val = views["val"]
test = views["test"]

selection = json.loads(
    (R / "ad_detector_selection.json").read_text()
)

chosen = selection["chosen"]
threshold = float(selection["threshold"])

print("=" * 80)
print("1. DETECTOR SELECTION")
print("=" * 80)
print(selection)

if chosen == "tfidf":
    vec, models = S.detector_fit(train)
    test_probs = S.detector_scores(test, vec, models)

elif chosen == "nli":
    scores, _ = AD.nli_scores(
        S,
        {"test": test},
        "cross-encoder/nli-distilroberta-base",
        16
    )
    test_probs = scores["test"]

else:
    raise ValueError(f"Unknown detector: {chosen}")

rows = []

for graph in test:
    gold = set(graph.gold)

    pred = {
        f
        for f, p in test_probs[graph.id].items()
        if p >= threshold
    }

    rows.append({
        "graph_id": graph.id,
        "gold_fact_count": len(gold),
        "pred_fact_count": len(pred),
        "fact_set_exact": int(pred == gold),
        "fact_tp": len(pred & gold),
        "fact_fp": len(pred - gold),
        "fact_fn": len(gold - pred),
        "gold_facts": json.dumps(sorted(gold)),
        "pred_facts": json.dumps(sorted(pred)),
    })

df = pd.DataFrame(rows)

print("\n" + "=" * 80)
print("2. FACT-SET EXACT")
print("=" * 80)

print("Test graphs:", len(df))
print("Fact-Set Exact:", df.fact_set_exact.mean())
print("Correct Fact Sets:", df.fact_set_exact.sum())
print("Incorrect Fact Sets:", (1-df.fact_set_exact).sum())

print("\nBy Gold Fact Count:")
print(
    df.groupby("gold_fact_count")
      .agg(
          graphs=("graph_id", "size"),
          fact_set_exact=("fact_set_exact", "mean"),
          avg_fp=("fact_fp", "mean"),
          avg_fn=("fact_fn", "mean"),
      )
      .to_string()
)

print("\n" + "=" * 80)
print("3. GRAPH EXACT UPPER BOUND")
print("=" * 80)

print(
    "Given the selected Fact Detector, "
    "Graph Exact cannot exceed:",
    f"{df.fact_set_exact.mean():.4%}"
)

print("\n" + "=" * 80)
print("4. HYBRID CONFIGURATION")
print("=" * 80)

configs = pd.read_csv(R / "ae_val_configs.csv")

display_cols = [
    c for c in [
        "seed", "detector", "fact_t",
        "bias", "alpha", "epsilon", "edge_t"
    ]
    if c in configs
]

print(configs[display_cols].to_string(index=False))

for row in configs.itertuples():
    if np.isclose(row.alpha, 0) or np.isclose(row.epsilon, 1):
        print(
            f"[WARNING] Seed {row.seed}: "
            "Hybrid path weighting is effectively disabled."
        )

print("\n" + "=" * 80)
print("5. COUNT HEAD")
print("=" * 80)

counts = pd.read_csv(R / "ae_count_cases.csv")

counts = counts[
    counts["mode"] == "temporal"
]

counts = counts[
    counts["drop_rate"] == 0
]

print(
    counts.groupby("gold_count").agg(
        instances=("gold_count", "size"),
        mean_pred_count=("pred_count", "mean"),
        count_exact=(
            "pred_count",
            lambda x: np.nan
        ),
    ).drop(columns=["count_exact"]).to_string()
)

counts = counts.copy()
counts["correct"] = (
    counts.gold_count == counts.pred_count
).astype(int)

print("\nCount Accuracy:")
print(
    counts.groupby("gold_count")
          .correct.agg(["size", "mean"])
          .to_string()
)

print("\n" + "=" * 80)
print("6. ORIGINAL GRAPH-LEVEL RESULTS")
print("=" * 80)

graph_cases = pd.read_csv(
    R / "ae_graph_cases.csv"
)

print(
    graph_cases.groupby(
        ["drop_rate", "mode"]
    ).graph_exact.mean().to_string()
)

out = R / "ae_fact_set_diagnosis.csv"
df.to_csv(out, index=False)

print("\nSaved:", out)
print("[DONE] Diagnostic complete")
