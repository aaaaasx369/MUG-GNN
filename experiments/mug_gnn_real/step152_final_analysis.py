from pathlib import Path
from itertools import product
import json

import numpy as np
import pandas as pd

BASE = Path("outputs/mug_gnn_real/step151")

OUT = Path("outputs/mug_gnn_real/step152_final")
OUT.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "EXP1": BASE / "event",
    "EXP2": BASE / "event_type_template_resume"
}

MODELS = [
    "NodeText",
    "ParentText",
    "PathGRU",
    "EvidenceGRU",
    "EvidenceTransformer",
    "EdgeGNN_2",
    "EdgeGNN_4",
    "EdgeGNN_6"
]

METRICS = [
    "first_exact",
    "set_exact"
]

SEEDS = {42, 43, 44}
N_BOOTSTRAP = 10000

rng = np.random.default_rng(42)

summaries = []
event_results = []
comparisons = []
counterfactuals = []
audits = []

datasets = {}

# =====================================================
# 1. Load and validate completed experiments
# =====================================================

for experiment, folder in SOURCES.items():

    prediction_path = folder / "case_predictions.csv"
    audit_path = folder / "final_audit.json"

    assert prediction_path.exists(), prediction_path
    assert audit_path.exists(), audit_path

    audit = json.loads(audit_path.read_text())

    assert audit["completed_folds"] == 7
    assert set(audit["seeds"]) == SEEDS
    assert not audit["smoke"]

    df = pd.read_csv(
        prediction_path,
        dtype={
            "case_id": str,
            "thread_id": str,
            "family_id": str
        }
    )

    assert len(df) == audit["prediction_rows"]

    assert not df.duplicated([
        "seed",
        "model",
        "case_id"
    ]).any()

    assert set(df["seed"]) == SEEDS

    for model in MODELS:

        sub = df[df["model"] == model]

        assert len(sub) == 3992 * 3, model

        assert sub["case_id"].nunique() == 3992

        for metric in METRICS:

            assert sub[metric].isin([0, 1]).all()

    oracle = df[df["model"] == "SymbolicOracle"]

    assert len(oracle) == 3992 * 3
    assert oracle["first_exact"].eq(1).all()
    assert oracle["set_exact"].eq(1).all()

    assert df["thread_id"].nunique() == 30
    assert df["event_id"].nunique() == 7

    datasets[experiment] = df

    audits.append({
        "experiment": experiment,
        "prediction_rows": len(df),
        "threads": df["thread_id"].nunique(),
        "events": df["event_id"].nunique(),
        "validation": "PASS"
    })

    print(
        "[PASS]", experiment,
        "rows=", len(df)
    )


# =====================================================
# 2. Overall performance
# =====================================================

for experiment, df in datasets.items():

    for subset, data in [
        ("ALL", df),
        ("CROSS_NEEDED", df[df["cross_needed"] == 1]),
        ("LOCAL", df[df["condition"] == "LOCAL"])
    ]:

        for model in MODELS:

            g = data[data["model"] == model]

            if g.empty:
                continue

            seed_result = g.groupby("seed")[
                METRICS
            ].mean()

            event_result = g.groupby(
                "event_id"
            )[METRICS].mean()

            thread_result = g.groupby(
                "thread_id"
            )[METRICS].mean()

            summaries.append({

                "experiment": experiment,
                "subset": subset,
                "model": model,

                "cases": g["case_id"].nunique(),

                "FirstExact":
                    seed_result["first_exact"].mean(),

                "FirstExact_seed_std":
                    seed_result["first_exact"].std(),

                "OriginSetExact":
                    seed_result["set_exact"].mean(),

                "OriginSetExact_seed_std":
                    seed_result["set_exact"].std(),

                "EventMacroFirstExact":
                    event_result["first_exact"].mean(),

                "ThreadMacroFirstExact":
                    thread_result["first_exact"].mean()
            })

            for event, eg in g.groupby("event_id"):

                event_results.append({

                    "experiment": experiment,
                    "subset": subset,
                    "model": model,
                    "event": event,
                    "cases": eg["case_id"].nunique(),

                    "FirstExact":
                        eg["first_exact"].mean(),

                    "OriginSetExact":
                        eg["set_exact"].mean()
                })


# =====================================================
# 3. Paired thread bootstrap
#
# Average seeds before statistical inference.
# Resample source threads, not generated cases.
# =====================================================

def paired_analysis(
    df,
    experiment,
    subset,
    model_a,
    model_b,
    metric
):

    keys = [
        "seed",
        "case_id",
        "thread_id",
        "event_id"
    ]

    a = df[df["model"] == model_a][
        keys + [metric]
    ]

    b = df[df["model"] == model_b][
        keys + [metric]
    ]

    paired = a.merge(
        b,
        on=keys,
        suffixes=("_a", "_b"),
        validate="one_to_one"
    )

    if paired.empty:
        return

    assert len(paired) == len(a) == len(b)

    paired["delta"] = (
        paired[f"{metric}_a"]
        -
        paired[f"{metric}_b"]
    )

    # Aggregate three seeds for each case.

    case_delta = paired.groupby([
        "case_id",
        "thread_id",
        "event_id"
    ])["delta"].mean().reset_index()

    # Case-weighted difference.

    observed = case_delta["delta"].mean()

    # Equal-weight source-thread effect.

    thread_delta = case_delta.groupby(
        "thread_id"
    )["delta"].mean().to_numpy()

    thread_observed = thread_delta.mean()

    samples = rng.choice(

        thread_delta,

        size=(
            N_BOOTSTRAP,
            len(thread_delta)
        ),

        replace=True
    ).mean(axis=1)

    lo, hi = np.percentile(
        samples,
        [2.5, 97.5]
    )

    # Event-level paired sensitivity analysis.
    # Exact sign-flip test on event means.
    # Interpret cautiously with only seven events.

    event_delta = case_delta.groupby(
        "event_id"
    )["delta"].mean().to_numpy()

    event_observed = event_delta.mean()

    signs = np.array(list(product(
        [-1, 1],
        repeat=len(event_delta)
    )))

    null = (
        signs * event_delta
    ).mean(axis=1)

    p_event = np.mean(
        np.abs(null)
        >= abs(event_observed) - 1e-12
    )

    comparisons.append({

        "experiment": experiment,
        "subset": subset,

        "model_a": model_a,
        "model_b": model_b,

        "metric": metric,

        "paired_cases": len(case_delta),

        "source_threads": len(thread_delta),

        "source_events": len(event_delta),

        "case_weighted_delta": observed,

        "thread_macro_delta": thread_observed,

        "thread_bootstrap_ci_low": lo,

        "thread_bootstrap_ci_high": hi,

        "event_macro_delta": event_observed,

        "event_signflip_p_raw": p_event
    })


for experiment, df in datasets.items():

    for subset, data in [

        ("ALL", df),

        (
            "CROSS_NEEDED",
            df[df["cross_needed"] == 1]
        )
    ]:

        for baseline in [
            "PathGRU",
            "EvidenceGRU",
            "EvidenceTransformer"
        ]:

            for metric in METRICS:

                paired_analysis(
                    data,
                    experiment,
                    subset,
                    "EdgeGNN_4",
                    baseline,
                    metric
                )

    cross = df[
        df["cross_needed"] == 1
    ]

    for metric in METRICS:

        paired_analysis(
            cross,
            experiment,
            "CROSS_NEEDED",
            "EdgeGNN_6",
            "EdgeGNN_6_WrongGraph",
            metric
        )


# =====================================================
# 4. Counterfactual results
# =====================================================

for experiment, folder in SOURCES.items():

    p = folder / "counterfactual_metrics.csv"

    if not p.exists():
        continue

    df = pd.read_csv(p)

    for model, g in df.groupby("model"):

        counterfactuals.append({

            "experiment": experiment,

            "model": model,

            "PairSetExact_mean":
                g["PairSetExact"].mean(),

            "PairSetExact_std":
                g["PairSetExact"].std()
        })


# =====================================================
# 5. Save final tables
# =====================================================

summary_df = pd.DataFrame(summaries)
comparison_df = pd.DataFrame(comparisons)
event_df = pd.DataFrame(event_results)
counter_df = pd.DataFrame(counterfactuals)

summary_df.to_csv(
    OUT / "final_model_summary.csv",
    index=False
)

comparison_df.to_csv(
    OUT / "paired_statistical_results.csv",
    index=False
)

event_df.to_csv(
    OUT / "event_level_results.csv",
    index=False
)

counter_df.to_csv(
    OUT / "counterfactual_summary.csv",
    index=False
)

# Compare generalization performance.

overall = summary_df[
    summary_df["subset"] == "ALL"
]

generalization = overall.pivot(

    index="model",
    columns="experiment",
    values="FirstExact"
)

generalization["drop_pp"] = (
    generalization["EXP1"]
    -
    generalization["EXP2"]
) * 100

generalization.to_csv(
    OUT / "generalization_gap.csv"
)

# =====================================================
# 6. Final audit
# =====================================================

final_audit = {

    "experiments": audits,

    "bootstrap_iterations": N_BOOTSTRAP,

    "bootstrap_unit": "source_thread",

    "seed_aggregation": "mean_before_inference",

    "event_signflip_pvalues": "exploratory_unadjusted",

    "model_selection": "post_hoc_from_EXP1",

    "new_model_training": False,

    "natural_real_world_gold": False
}

(OUT / "final_audit.json").write_text(
    json.dumps(
        final_audit,
        indent=2
    )
)

print("\n========== GENERALIZATION GAP ==========")

print(
    generalization.round(4).to_string()
)

print("\n========== FINAL MODEL SUMMARY ==========")

print(
    summary_df.round(4).to_string(index=False)
)

print("\n========== PAIRED STATISTICS ==========")

print(
    comparison_df.round(4).to_string(index=False)
)

print("\n========== COUNTERFACTUAL SUMMARY ==========")

print(
    counter_df.round(4).to_string(index=False)
)

print("\n[DONE] FINAL REPORT ANALYSIS")
print("Output:", OUT)

