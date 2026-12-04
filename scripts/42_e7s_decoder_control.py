#!/usr/bin/env python3
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

spec = importlib.util.spec_from_file_location(
    "e7s_module",
    ROOT / "scripts/40_trove_e7s_multi_parent.py",
)

E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)

groups, features = E.load()

variants = [
    "edge_baseline",
    "weighted_mixed",
    "same_card",
    "nli_guided",
]
seeds = [11, 22, 33, 44, 55]
rows = []
case_rows = []

for variant in variants:
    for seed in seeds:
        checkpoint_path = (
            RESULTS
            / f"trove_e7s_{variant}_seed{seed}.pt"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        model = E.E.SetReasoner(
            features["train"]["s"].shape[-1]
        )

        model.load_state_dict(
            checkpoint["state_dict"],
            strict=True,
        )
        model.eval()

        val_records = E.E.precompute_sets(
            model,
            features["val"],
        )

        best = None

        gammas = (
            [0.0]
            if variant == "edge_baseline"
            else [0.0, 0.5, 1.0, 2.0]
        )

        for beta in [0.0, 0.5, 1.0, 2.0]:
            for gamma in gammas:
                for cap in [5, 8]:
                    prediction = E.E.select_records(
                        val_records, beta, gamma, cap
                    )

                    stats, _ = E.detailed_metrics(
                        prediction,
                        features["val"],
                        groups["val"],
                    )

                    objective = (
                        stats["covered_multi_exact"],
                        stats["multi_exact"],
                        stats["edge_f1"],
                        -cap,
                        -gamma,
                    )

                    if (
                        best is None
                        or objective > best[0]
                    ):
                        best = (
                            objective,
                            beta,
                            gamma,
                            cap,
                        )

        _, beta, gamma, cap = best

        test_records = E.E.precompute_sets(
            model,
            features["test"],
        )

        prediction = E.E.select_records(
            test_records,
            beta,
            gamma,
            cap,
        )

        stats, detail = E.detailed_metrics(
            prediction,
            features["test"],
            groups["test"],
        )

        rows.append({
            "variant": variant,
            "seed": seed,
            "beta": beta,
            "gamma": gamma,
            "cap": cap,
            **stats,
        })

        detail["variant"] = variant
        detail["seed"] = seed
        case_rows.append(detail)

        print(
            f"[DONE] {variant} seed={seed} "
            f"gamma={gamma} "
            f"covered_multi={stats['covered_multi_exact']:.4f}",
            flush=True,
        )

summary = pd.DataFrame(rows)

summary.to_csv(
    RESULTS / "trove_e7s_corrected_seed.csv",
    index=False,
)

pd.concat(
    case_rows,
    ignore_index=True,
).to_csv(
    RESULTS / "trove_e7s_corrected_cases.csv",
    index=False,
)

report = (
    summary.groupby("variant", as_index=False)
    .agg(
        edge_f1=("edge_f1", "mean"),
        all_exact=("all_exact", "mean"),
        multi_exact=("multi_exact", "mean"),
        covered_multi_exact=(
            "covered_multi_exact", "mean"
        ),
        inference_exact=("inference_exact", "mean"),
        pred_count=("mean_pred_count", "mean"),
    )
)

report.to_csv(
    RESULTS / "trove_e7s_corrected_summary.csv",
    index=False,
)

print("\n========== CORRECTED E7-S ==========")
print(report.to_string(index=False))
print("\n[DONE] Decoder control completed")
