#!/usr/bin/env python3
"""E7-V3: controlled 2x2 ablation and graph-cluster bootstrap."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEEDS = [11, 22, 33, 44, 55]
MODES = ["observed", "augmented", "temporal", "true_oracle"]
MODELS = {"A": "M0", "B": "M3", "D": "M5"}
METRICS = ["exact", "nonempty_exact", "multi_exact",
           "empty_exact", "gold_ge3_exact", "origin_f1"]


def load_module(name, filename):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


U = load_module("e7u_v3", "45_mug_e7u_fact_origin.py")
V = load_module("e7v2_v3", "47_mug_e7v2_joint_decoder.py")


def read_previous():
    path = OUT / "mug_e7v2_cases.csv"
    if not path.exists():
        raise FileNotFoundError(
            "Missing E7-V2 cases. Complete five seeds first."
        )

    df = pd.read_csv(path)
    expected = set(SEEDS)

    for method in MODELS.values():
        for mode in MODES:
            part = df[(df.method == method) & (df["mode"] == mode)]
            if set(part.seed.unique()) != expected:
                raise RuntimeError(
                    f"Incomplete previous data: {method}/{mode}"
                )
            for seed in SEEDS:
                rows = part[part.seed == seed]
                if len(rows) != 75 or rows.graph_id.nunique() != 75:
                    raise RuntimeError(
                        f"Expected 75 unique graphs: {method}/{mode}/{seed}"
                    )

    df = df[df.method.isin(MODELS.values())].copy()
    df["ablation"] = df.method.map(
        {"M0": "A", "M3": "B", "M5": "D"}
    )
    return df


def fit_new_C(views):
    """
    Refit only the missing nonlinear + old decoder cell.
    Identical training algorithm to E7-V2 M5 ranker.
    Decoder tuned on observed validation graphs.
    """
    fb = U.FeatureBuilder(views["train"])
    records, configs = [], []

    for seed in SEEDS:
        print(f"[V3] Training C seed={seed}", flush=True)
        X, y = U.build_origin_train(views["train"], fb, seed)

        ranker = V.origin_model("nonlinear", seed)
        ranker.fit(X, y)

        val_scores = U.predict_probabilities(views["val"], fb, ranker)
        test_scores = U.predict_probabilities(views["test"], fb, ranker)

        # M0 decoder has no need for null/count predictions.
        dummy = {
            g.id: (0.0, np.array([1.0], dtype=float))
            for split in ["val", "test"]
            for g in views[split]
        }

        config = V.tune_baseline(
            views["val"], val_scores, dummy, seed
        )
        configs.append({"seed": seed, **config})

        edge_model, edge_threshold = U.tune_edge_threshold(
            views, fb, seed
        )
        edge_scores = U.edge_scores(views["test"], fb, edge_model)
        inferred = {
            g.id: U.infer_edges(
                g, edge_scores[g.id], edge_threshold
            )
            for g in views["test"]
        }

        for mode in MODES:
            frame = V.evaluate(
                views["test"], test_scores, dummy,
                mode, "M0", config,
                inferred if mode == "augmented" else None,
                seed, "test",
            )
            frame["ablation"] = "C"
            frame["original_method"] = "nonlinear_threshold_cap"
            records.append(frame)

        print(f"[V3] C seed={seed} complete", flush=True)

    pd.DataFrame(configs).to_csv(
        OUT / "mug_e7v3_C_val_configs.csv", index=False
    )
    return pd.concat(records, ignore_index=True)


def canonicalize(previous, new):
    old = previous.copy()
    old["original_method"] = old.method

    combined = pd.concat([old, new], ignore_index=True)

    required = [
        "seed", "mode", "ablation", "graph_id",
        "gold_count", "pred_count", "exact", "tp", "fp", "fn"
    ]
    if combined[required].isna().any().any():
        raise RuntimeError("Missing comparison fields")

    if combined.duplicated(
        ["seed", "mode", "ablation", "graph_id"]
    ).any():
        raise RuntimeError("Duplicate ablation rows")

    return combined


def score_df(df):
    empty = df[df.gold_count == 0]
    nonempty = df[df.gold_count > 0]
    multi = df[df.gold_count >= 2]
    ge3 = df[df.gold_count >= 3]
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    return {
        "exact": df.exact.mean(),
        "empty_exact": empty.exact.mean(),
        "nonempty_exact": nonempty.exact.mean(),
        "multi_exact": multi.exact.mean(),
        "gold_ge3_exact": ge3.exact.mean(),
        "origin_f1": 2*tp / max(1, 2*tp+fp+fn),
        "count_mae": abs(df.pred_count-df.gold_count).mean(),
    }


def summary(cases):
    rows = []
    for (model, mode, seed), frame in cases.groupby(
        ["ablation", "mode", "seed"]
    ):
        rows.append({
            "ablation": model, "mode": mode, "seed": seed,
            **score_df(frame)
        })

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(
        OUT / "mug_e7v3_seed_results.csv", index=False
    )

    metrics = [
        "exact", "empty_exact", "nonempty_exact",
        "multi_exact", "gold_ge3_exact", "origin_f1", "count_mae"
    ]
    return per_seed.groupby(
        ["ablation", "mode"], as_index=False
    )[metrics].mean()


def bootstrap(cases):
    """
    Bootstrap 75 graphs, retaining all 5 seed outcomes.
    Includes paired comparison and interaction effect.
    """
    ids = sorted(cases.graph_id.unique())
    id_to_i = {g: i for i, g in enumerate(ids)}
    seed_to_i = {s: i for i, s in enumerate(SEEDS)}
    arrays = {}
    condition = {
        "exact": lambda x: True,
        "empty_exact": lambda x: x.gold_count == 0,
        "nonempty_exact": lambda x: x.gold_count > 0,
        "multi_exact": lambda x: x.gold_count >= 2,
        "gold_ge3_exact": lambda x: x.gold_count >= 3,
    }

    for (model, mode), frame in cases.groupby(["ablation", "mode"]):
        for metric, eligible in condition.items():
            a = np.zeros((5, len(ids), 2), dtype=float)
            for r in frame.itertuples(index=False):
                if not eligible(r):
                    continue
                i = seed_to_i[r.seed]
                j = id_to_i[r.graph_id]
                a[i, j, 0] += r.exact
                a[i, j, 1] += 1
            arrays[(model, mode, metric)] = a

    rng = np.random.default_rng(20261109)
    weights = np.zeros((1501, len(ids)), dtype=float)
    weights[0] = 1

    for i in range(1, 1501):
        sample = rng.integers(0, len(ids), len(ids))
        weights[i] = np.bincount(sample, minlength=len(ids))

    def rates(key):
        sums = np.einsum("dg,sgk->dsk", weights, arrays[key])
        return np.divide(
            sums[:, :, 0], sums[:, :, 1],
            out=np.full(sums[:, :, 0].shape, np.nan),
            where=sums[:, :, 1] > 0,
        ).mean(axis=1)

    contrasts = {
        "ranker_effect_old_decoder": [
            ("C", "observed", 1), ("A", "observed", -1)
        ],
        "ranker_effect_joint_decoder": [
            ("D", "observed", 1), ("B", "observed", -1)
        ],
        "decoder_effect_linear": [
            ("B", "observed", 1), ("A", "observed", -1)
        ],
        "decoder_effect_nonlinear": [
            ("D", "observed", 1), ("C", "observed", -1)
        ],
        "interaction": [
            ("D", "observed", 1), ("B", "observed", -1),
            ("C", "observed", -1), ("A", "observed", 1)
        ],
        "M5_augmented_minus_observed": [
            ("D", "augmented", 1), ("D", "observed", -1)
        ],
        "M5_oracle_minus_observed": [
            ("D", "true_oracle", 1), ("D", "observed", -1)
        ],
    }

    rows = []
    for label, terms in contrasts.items():
        for metric in condition:
            vals = np.zeros(1501)
            for model, mode, sign in terms:
                vals += sign * rates((model, mode, metric))
            valid = vals[1:][np.isfinite(vals[1:])]
            if len(valid) < 100:
                raise RuntimeError("Not enough valid bootstrap draws")
            lo, hi = np.quantile(valid, [0.025, 0.975])
            rows.append({
                "comparison": label, "metric": metric,
                "delta": vals[0],
                "ci95_low": lo, "ci95_high": hi,
                "ci_excludes_zero": bool(lo > 0 or hi < 0),
                "graphs": len(ids), "reps": 1500,
            })
    return pd.DataFrame(rows)


def paired_graph_changes(cases, views):
    """
    Find whether inferred edges help graphs that were
    originally unreachable; describe changed predictions.
    """
    observed_reach = {
        g.id: int(
            set(g.query_gold[0]) <= g.candidate_scope("observed")
        )
        for g in views["test"]
    }

    subset = cases[cases.ablation == "D"]
    obs = subset[subset["mode"] == "observed"].copy()
    aug = subset[subset["mode"] == "augmented"].copy()

    joined = obs.merge(
        aug,
        on=["seed", "graph_id", "ablation"],
        suffixes=("_obs", "_aug"),
        validate="one_to_one",
    )
    joined["observed_gold_reachable"] = (
        joined.graph_id.map(observed_reach)
    )
    joined["exact_gain"] = joined.exact_aug - joined.exact_obs
    joined["f1_gain_numerator"] = (
        joined.tp_aug - joined.tp_obs
    )
    joined["category"] = np.select(
        [
            joined.exact_gain > 0,
            joined.exact_gain < 0,
        ],
        ["fixed", "regressed"],
        default="unchanged",
    )
    joined.to_csv(
        OUT / "mug_e7v3_M5_graph_changes.csv", index=False
    )

    group = joined.groupby(
        "observed_gold_reachable", as_index=False
    ).agg(
        graph_seed_cases=("graph_id", "size"),
        fixed=("exact_gain", lambda v: int((v > 0).sum())),
        regressed=("exact_gain", lambda v: int((v < 0).sum())),
        unchanged=("exact_gain", lambda v: int((v == 0).sum())),
        mean_exact_delta=("exact_gain", "mean"),
    )
    return group


def main():
    print("[V3] Loading E7-V2 results", flush=True)
    previous = read_previous()

    groups = U.load_dataset()
    views = U.build_views(groups)
    V.validate_views(views)

    new = fit_new_C(views)
    cases = canonicalize(previous, new)
    cases.to_csv(
        OUT / "mug_e7v3_all_cases.csv", index=False
    )

    results = summary(cases)
    results.to_csv(
        OUT / "mug_e7v3_summary.csv", index=False
    )
    boot = bootstrap(cases)
    boot.to_csv(
        OUT / "mug_e7v3_bootstrap.csv", index=False
    )
    changes = paired_graph_changes(cases, views)
    changes.to_csv(
        OUT / "mug_e7v3_M5_reachability_changes.csv",
        index=False,
    )

    print("\n========== V3 SUMMARY ==========", flush=True)
    print(results.to_string(index=False), flush=True)
    print("\n========== V3 BOOTSTRAP ==========", flush=True)
    print(boot.to_string(index=False), flush=True)
    print("\n========== M5 GRAPH CHANGES ==========", flush=True)
    print(changes.to_string(index=False), flush=True)
    print("\n[DONE] E7-V3 completed successfully", flush=True)


if __name__ == "__main__":
    main()
