#!/usr/bin/env python3
"""E7-AK: Structural Shortcut Audit for MUG-GNN V6."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "scripts/64_mug_e7aj_graph_necessity.py"

def load_previous():
    spec = importlib.util.spec_from_file_location("e7aj", PREVIOUS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def grouped_bootstrap(a, b, seed=11, draws=3000):
    x = a.set_index("case_id")[["graph_id", "exact"]]
    y = b.set_index("case_id")[["exact"]]

    common = x.index.intersection(y.index)
    matched = x.loc[common].copy()
    matched["difference"] = (
        matched["exact"] - y.loc[common, "exact"]
    )

    # Average within graph before bootstrap.
    per_graph = matched.groupby("graph_id")["difference"].mean()
    vals = per_graph.to_numpy(dtype=float)

    if len(vals) == 0:
        return dict(
            delta=np.nan, ci_low=np.nan,
            ci_high=np.nan, graphs=0
        )

    rng = np.random.default_rng(seed)
    samples = rng.choice(
        vals, size=(draws, len(vals)), replace=True
    )
    means = samples.mean(axis=1)

    return dict(
        delta=float(vals.mean()),
        ci_low=float(np.quantile(means, .025)),
        ci_high=float(np.quantile(means, .975)),
        graphs=len(vals)
    )

def degree_diagnostic(X, meta):
    tmp = meta.copy()

    # These rank statistics measure simple synthetic
    # topology shortcuts, not causal reasoning.
    for col in [
        "in_degree", "out_degree", "total_degree",
        "ancestor_count", "descendant_count",
        "degree_rank", "reachable"
    ]:
        tmp[col] = X[col].to_numpy()

    rows = []

    for case_id, group in tmp.groupby("case_id"):
        gold = group[group.label == 1]
        if gold.empty:
            continue

        for feature in [
            "in_degree", "total_degree",
            "ancestor_count", "descendant_count"
        ]:
            max_value = group[feature].max()
            min_value = group[feature].min()

            rows.append({
                "case_id": case_id,
                "graph_id": group.graph_id.iloc[0],
                "feature": feature,
                "gold_at_max": int(
                    (gold[feature] == max_value).any()
                ),
                "gold_at_min": int(
                    (gold[feature] == min_value).any()
                ),
                "feature_constant": int(max_value == min_value),
                "candidate_count": len(group)
            })

    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument(
        "--data-dir", default="results/mug_e7aabc/data"
    )
    ap.add_argument("--out", default="results/mug_e7ak")
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    S = load_previous()
    source = S.load_source()

    splits = {}
    for split in ("train", "val", "test"):
        graphs = S.load_split(
            source, ROOT / args.data_dir, split
        )
        splits[split] = S.extract_cases(graphs, source)

    vectorizer = S.fit_vectorizer(splits["train"])

    data = {}
    for split in ("train", "val", "test"):
        X, meta = S.make_rows(
            splits[split], vectorizer, seed=args.seed
        )
        X = X.reset_index(drop=True)
        meta = meta.reset_index(drop=True)
        data[split] = (X, meta)

    degree = [
        "in_degree", "out_degree",
        "total_degree", "descendant_count",
        "ancestor_count", "degree_rank"
    ]

    other_graph = [
        "reachable", "graph_density"
    ]

    variants = {
        "Temporal": S.TEXT_FEATURES,
        "Degree-only": degree,
        "Text+Degree": S.TEXT_FEATURES + degree,
        "Graph-no-Degree": S.TEXT_FEATURES + other_graph,
        "Full-Graph": S.ALL_FEATURES
    }

    predictions = []
    feature_importances = []

    for i, (name, cols) in enumerate(variants.items()):
        Xtr, ytr = data["train"]
        Xval, yval = data["val"]
        Xte, yte = data["test"]

        model = S.fit_model(
            Xtr, ytr, cols, args.seed + i
        )

        for split, X, meta in [
            ("val", Xval, yval),
            ("test", Xte, yte)
        ]:
            p = S.predict(model, X, cols)
            pred = S.case_predictions(meta, p, name)
            pred["split"] = split
            pred["graph_id"] = pred["case_id"].map(
                meta.drop_duplicates("case_id")
                .set_index("case_id")["graph_id"]
            )
            predictions.append(pred)

        for feature, importance in zip(
            cols, model.feature_importances_
        ):
            feature_importances.append({
                "model": name,
                "feature": feature,
                "importance": float(importance)
            })

        print(f"[MODEL] {name} finished", flush=True)

    allpred = pd.concat(predictions, ignore_index=True)

    summary = (
        allpred.groupby(["split", "method"])
        .agg(
            cases=("exact", "size"),
            exact=("exact", "mean"),
            f1=("f1", "mean"),
            mrr=("mrr", "mean")
        )
        .reset_index()
    )

    test = allpred[allpred.split == "test"]
    full = test[test.method == "Full-Graph"]

    comparisons = []

    for method in variants:
        if method == "Full-Graph":
            continue

        other = test[test.method == method]
        result = grouped_bootstrap(
            full, other, seed=args.seed
        )
        comparisons.append({
            "comparison": f"Full-Graph - {method}",
            **result
        })

    # Direct comparison of degree-only and temporal.
    a = test[test.method == "Degree-only"]
    b = test[test.method == "Temporal"]
    comparisons.append({
        "comparison": "Degree-only - Temporal",
        **grouped_bootstrap(a, b, seed=args.seed)
    })

    comparison_df = pd.DataFrame(comparisons)

    Xte, meta_te = data["test"]
    shortcut = degree_diagnostic(Xte, meta_te)

    shortcut_summary = (
        shortcut.groupby("feature")
        .agg(
            cases=("case_id", "size"),
            gold_at_max_rate=("gold_at_max", "mean"),
            gold_at_min_rate=("gold_at_min", "mean"),
            constant_rate=("feature_constant", "mean")
        )
        .reset_index()
    )

    # Check whether temporal scores contain tied margins.
    temporal_test = test[test.method == "Temporal"]
    margins = temporal_test["margin"]
    margin_audit = pd.DataFrame([{
        "cases": len(margins),
        "unique_margins": margins.nunique(),
        "zero_margin_rate": float((margins == 0).mean()),
        "median_margin": float(margins.median()),
        "q25": float(margins.quantile(.25)),
        "q75": float(margins.quantile(.75)),
        "q90": float(margins.quantile(.90))
    }])

    allpred.to_csv(
        out / "ak_predictions.csv", index=False
    )
    summary.to_csv(
        out / "ak_model_summary.csv", index=False
    )
    comparison_df.to_csv(
        out / "ak_group_bootstrap.csv", index=False
    )
    shortcut_summary.to_csv(
        out / "ak_degree_shortcut.csv", index=False
    )
    shortcut.to_csv(
        out / "ak_degree_case_details.csv", index=False
    )
    margin_audit.to_csv(
        out / "ak_margin_audit.csv", index=False
    )
    pd.DataFrame(feature_importances).to_csv(
        out / "ak_feature_importance.csv", index=False
    )

    print("\n" + "=" * 90)
    print("E7-AK STRUCTURAL SHORTCUT AUDIT")
    print("=" * 90)

    for title, df in [
        ("MODEL SUMMARY", summary),
        ("GRAPH-CLUSTER BOOTSTRAP", comparison_df),
        ("DEGREE SHORTCUT AUDIT", shortcut_summary),
        ("TEMPORAL MARGIN AUDIT", margin_audit)
    ]:
        print("\n========== " + title + " ==========")
        print(df.to_string(
            index=False, float_format="%.5f"
        ))

    print("\nIMPORTANT:")
    print("Degree-only success suggests possible topology shortcuts.")
    print("It does not prove data leakage on its own.")
    print("Graph-no-Degree has only two residual graph features.")
    print("This is not yet a matched counterfactual benchmark.")
    print("\n[DONE] E7-AK Structural Shortcut Audit", flush=True)

if __name__ == "__main__":
    main()
