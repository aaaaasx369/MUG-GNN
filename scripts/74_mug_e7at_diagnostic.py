#!/usr/bin/env python3
"""
E7-AT0 diagnostic audit.

Requires:
  results/mug_e7as/as_predictions.csv
  results/mug_e7as/as_edge_predictions.csv

No retraining and no test-label use for threshold tuning.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("results/mug_e7as")
OUT = Path("results/mug_e7at")
OUT.mkdir(parents=True, exist_ok=True)

pred = pd.read_csv(ROOT / "as_predictions.csv")
edge = pd.read_csv(ROOT / "as_edge_predictions.csv")

pred = pred[pred["dataset"].isin(["test", "ood"])].copy()

# --------------------------------------------------
# AT0-1: World Posterior vs Posterior GNN
# --------------------------------------------------

keys = ["seed", "dataset", "case_id"]

world = pred[
    pred["method"] == "world_posterior"
][keys + [
    "family", "condition", "prediction",
    "exact", "confidence", "has_witness"
]].rename(columns={
    "prediction": "world_prediction",
    "exact": "world_correct",
    "confidence": "world_confidence"
})

gnn = pred[
    pred["method"] == "posterior_gnn"
][keys + [
    "prediction", "exact", "confidence"
]].rename(columns={
    "prediction": "gnn_prediction",
    "exact": "gnn_correct",
    "confidence": "gnn_confidence"
})

paired = world.merge(
    gnn, on=keys, how="inner",
    validate="one_to_one"
)

assert len(paired) == len(world) == len(gnn)

paired["agreement"] = (
    paired["world_prediction"].fillna("")
    == paired["gnn_prediction"].fillna("")
).astype(int)

paired["gnn_only_correct"] = (
    (paired["gnn_correct"] == 1)
    & (paired["world_correct"] == 0)
).astype(int)

paired["world_only_correct"] = (
    (paired["world_correct"] == 1)
    & (paired["gnn_correct"] == 0)
).astype(int)

paired["delta_correct"] = (
    paired["gnn_correct"] - paired["world_correct"]
)

comparison = (
    paired.groupby(["dataset", "condition"])
    .agg(
        cases=("case_id", "size"),
        agreement=("agreement", "mean"),
        world_exact=("world_correct", "mean"),
        gnn_exact=("gnn_correct", "mean"),
        gnn_only_correct=("gnn_only_correct", "sum"),
        world_only_correct=("world_only_correct", "sum"),
        delta_exact=("delta_correct", "mean"),
    )
    .reset_index()
)

paired.to_csv(
    OUT / "at_paired_predictions.csv", index=False
)

comparison.to_csv(
    OUT / "at_incremental_value.csv", index=False
)

print("\n========== AT0-1 INCREMENTAL VALUE ==========")
print(comparison.to_string(
    index=False,
    float_format=lambda x: f"{x:.5f}"
))

# --------------------------------------------------
# AT0-2: Critical edge diagnostics
# --------------------------------------------------

e = edge[
    (edge["split"].isin(["test", "ood"]))
    & (edge["method"] == "combined")
].copy()

# Use validation-calibrated thresholds from AS if
# available; otherwise do not invent a fitted value.
calibration_path = ROOT / "as_calibration.csv"

# For comparison of score quality independent of
# a cutoff, report means and category separability.
category = (
    e.groupby([
        "split", "category", "has_witness"
    ])
    .agg(
        n=("gold", "size"),
        gold_rate=("gold", "mean"),
        mean_edge_probability=("prob", "mean"),
    )
    .reset_index()
)

category.to_csv(
    OUT / "at_edge_conflicts.csv", index=False
)

print("\n========== AT0-2 EDGE CATEGORIES ==========")
print(category.to_string(
    index=False,
    float_format=lambda x: f"{x:.5f}"
))

# Threshold-free diagnostic:
# true critical edge scores versus false edge scores.
separation = []

for (split, has_witness), group in e.groupby(
    ["split", "has_witness"]
):
    pos = group[group.gold == 1].prob.to_numpy()
    neg = group[group.gold == 0].prob.to_numpy()

    separation.append({
        "dataset": split,
        "has_witness": int(has_witness),
        "positive_n": len(pos),
        "negative_n": len(neg),
        "positive_mean": (
            float(pos.mean()) if len(pos) else np.nan
        ),
        "negative_mean": (
            float(neg.mean()) if len(neg) else np.nan
        ),
        "score_gap": (
            float(pos.mean() - neg.mean())
            if len(pos) and len(neg) else np.nan
        )
    })

separation = pd.DataFrame(separation)
separation.to_csv(
    OUT / "at_edge_separation.csv", index=False
)

print("\n========== EDGE SCORE SEPARATION ==========")
print(separation.to_string(index=False))

# --------------------------------------------------
# AT0-3: Candidate Set without Witness restriction
# --------------------------------------------------

w = pred[pred.method == "world_posterior"].copy()

# Existing world_posterior "candidate" already stores
# the cumulative-posterior 90% credible origin set.
# No recomputation or access to hidden true graphs.
w["candidate"] = w["candidate"].fillna("")
w["gold"] = w["gold"].fillna("")
w["action"] = w["action"].fillna("ABSTAIN")

def tokens(s):
    return set(
        v for v in str(s).split("|") if v
    )

w["set_size"] = w["candidate"].map(
    lambda s: len(tokens(s))
)

w["set_hit"] = w.apply(
    lambda r: int(
        bool(tokens(r["gold"]))
        and tokens(r["gold"]).issubset(
            tokens(r["candidate"])
        )
    ),
    axis=1
)

# Keep previously calibrated single-answer decisions.
# Only reconsider cases that were not answered.
# A set of at most K=2 candidates is allowed,
# regardless of witness availability.
K = 2

w["action_fixed"] = np.where(
    w["action"] == "ANSWER",
    "ANSWER",
    np.where(
        (w["set_size"] > 1)
        & (w["set_size"] <= K),
        "CANDIDATE_SET",
        "ABSTAIN"
    )
)

def metrics(g):
    answer = g[g.action_fixed == "ANSWER"]
    sets = g[g.action_fixed == "CANDIDATE_SET"]

    return pd.Series({
        "cases": len(g),
        "answer_coverage": len(answer) / len(g),
        "answer_risk": (
            1 - answer.exact.mean()
            if len(answer) else np.nan
        ),
        "set_coverage": len(sets) / len(g),
        "set_recall": (
            sets.set_hit.mean()
            if len(sets) else np.nan
        ),
        "mean_set_size": (
            sets.set_size.mean()
            if len(sets) else np.nan
        ),
        "abstention": (
            (g.action_fixed == "ABSTAIN").mean()
        ),
    })

set_report = (
    w.groupby(["dataset", "condition", "has_witness"])
    .apply(metrics, include_groups=False)
    .reset_index()
)

w.to_csv(
    OUT / "at_candidate_set_decisions.csv", index=False
)

set_report.to_csv(
    OUT / "at_candidate_set_summary.csv", index=False
)

print("\n========== AT0-3 CANDIDATE SET ==========")
print(set_report.to_string(
    index=False,
    float_format=lambda x: f"{x:.5f}"
))

print("\n[DONE] E7-AT0")
print("Reports:", OUT.resolve())
