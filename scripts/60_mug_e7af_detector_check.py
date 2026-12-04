#!/usr/bin/env python3

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def load(name, filename):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

S = load(
    "v6_base_af",
    "55_mug_e7aabc_full.py"
)

AF = load(
    "e7af_fixed",
    "59_mug_e7af_fixed.py"
)

views = AF.load_graphs(
    S,
    ROOT / "results/mug_e7aabc/data"
)

train = views["train"]
val = views["val"]
test = views["test"]

tfidf, _ = AF.ml_scores(
    S, train, val, test
)

nli, _ = AF.nli_scores(
    S,
    {"val": val, "test": test},
    "cross-encoder/nli-distilroberta-base",
    16,
)

rule = AF.v6_rule_scores(
    S, {"val": val, "test": test}
)

rows = []

for name, probabilities in [
    ("tfidf", tfidf),
    ("nli_scoped", nli),
    ("v6_rule_diagnostic_only", rule),
]:
    threshold = (
        0.5 if name == "v6_rule_diagnostic_only"
        else AF.best_threshold(
            S, val, probabilities["val"]
        )
    )

    for split, graphs in [
        ("val", val),
        ("test", test),
    ]:
        metrics = AF.detection_metrics(
            S,
            graphs,
            probabilities[split],
            threshold,
        )

        rows.append({
            "model": name,
            "split": split,
            "threshold": threshold,
            **metrics,
        })

df = pd.DataFrame(rows)

path = ROOT / "results/mug_e7af_detector_check.csv"
df.to_csv(path, index=False)

print("\n========== E7-AF DETECTOR CHECK ==========")
print(
    df.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

test_df = df[
    (df.split == "test")
    & (df.model != "v6_rule_diagnostic_only")
]

best = test_df.sort_values(
    "fact_set_exact",
    ascending=False
).iloc[0]

print("\n========== DIAGNOSIS ==========")
print(
    "Best evaluated neural/statistical detector:",
    best["model"]
)
print(
    "Test Fact-Set Exact:",
    f"{best['fact_set_exact']:.2%}"
)
print(
    "Maximum possible Graph Exact with this detector:",
    f"{best['fact_set_exact']:.2%}"
)
print(
    "\n[WARNING] V6 rule model is NOT a deployable "
    "semantic-generalization result."
)
print("\n[DONE] Detector check complete")
