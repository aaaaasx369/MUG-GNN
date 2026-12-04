#!/usr/bin/env python3
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SEEDS = [11, 22, 33, 44, 55]
METHODS = ["edge_count", "hard_negative_set"]
BOOT = 1500

torch.set_num_threads(min(4, os.cpu_count() or 1))


def log(*x):
    print(*x, flush=True)


def import_e7n():
    path = ROOT / "scripts/35_trove_hard_negative_sets.py"
    spec = importlib.util.spec_from_file_location(
        "e7n_reuse", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E = import_e7n()


def load_checkpoint(method, seed, dimension):
    path = R / f"trove_e7n_{method}_seed{seed}.pt"

    if not path.exists():
        raise FileNotFoundError(path)

    ckpt = torch.load(
        path, map_location="cpu", weights_only=True
    )

    if (
        ckpt["method"] != method
        or int(ckpt["seed"]) != seed
    ):
        raise RuntimeError(
            "Checkpoint metadata mismatch: " + str(path)
        )

    model = E.SetReasoner(dimension)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


def choose(records, beta, gamma, cap):
    return E.select_records(records, beta, gamma, cap)


def evaluate(pred, data, cases):
    stats, detail = E.evaluate(pred, data, cases)
    return stats, detail


def tune(records, data, cases, gamma_allowed):
    best = None

    for beta in [0.0, 0.5, 1.0, 2.0]:
        for gamma in (
            [0.0, 0.5, 1.0, 2.0]
            if gamma_allowed
            else [0.0]
        ):
            for cap in [5, 8]:
                pred = choose(records, beta, gamma, cap)
                stats, _ = evaluate(pred, data, cases)

                objective = (
                    stats["nonempty_exact"],
                    stats["edge_f1"],
                    -cap,
                )

                if best is None or objective > best[0]:
                    best = (
                        objective,
                        {
                            "beta": beta,
                            "gamma": gamma,
                            "cap": cap,
                        },
                    )

    return best[1]


def boot_diff(detail, a, b, metric, bucket):
    sub = detail[detail["bucket"] == bucket]

    docs = sorted(sub["document_id"].unique())
    if len(docs) < 2:
        return None

    by_key = {}

    for method in [a, b]:
        for seed in SEEDS:
            frame = sub[
                (sub["method"] == method)
                & (sub["seed"] == seed)
            ]

            by_key[(method, seed)] = {
                doc: frame[frame["document_id"] == doc]
                for doc in docs
            }

    def calc(frame):
        if metric == "exact":
            return float(frame["exact"].mean())

        if metric == "nonempty_exact":
            z = frame[frame["gold_count"] > 0]
            return float(z["exact"].mean()) if len(z) else np.nan

        if metric == "fully_covered_nonempty_exact":
            z = frame[
                (frame["gold_count"] > 0)
                & (frame["fully_covered"] == 1)
            ]
            return float(z["exact"].mean()) if len(z) else np.nan

        if metric == "edge_f1":
            tp = frame["tp"].sum()
            fp = frame["fp"].sum()
            fn = frame["fn"].sum()
            return float(2*tp/max(1, 2*tp+fp+fn))

        raise ValueError(metric)

    def mean_across_seeds(method, drawn):
        values = []

        for seed in SEEDS:
            frame = pd.concat(
                [by_key[(method, seed)][d] for d in drawn],
                ignore_index=True,
            )
            values.append(calc(frame))

        return float(np.nanmean(values))

    rng = np.random.default_rng(
        20261109 + sum(ord(c) for c in bucket)
    )

    sampled = [docs] + [
        list(rng.choice(docs, len(docs), replace=True))
        for _ in range(BOOT)
    ]

    values = []

    for drawn in sampled:
        values.append(
            mean_across_seeds(a, drawn)
            - mean_across_seeds(b, drawn)
        )

    values = np.asarray(values)
    valid = values[1:][np.isfinite(values[1:])]

    if len(valid) < 100:
        return None

    lo, hi = np.quantile(valid, [0.025, 0.975])

    return {
        "bucket": bucket,
        "metric": metric,
        "model_a": a,
        "model_b": b,
        "delta": float(values[0]),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "documents": len(docs),
        "bootstrap_reps": BOOT,
    }


def add_difficulty(frame, cases):
    descriptors = []

    for case in cases:
        n = len(case["global_gold"])
        labels = set(case["global_gold"].values())

        descriptors.append({
            "case_id": case["case_id"],
            "gold_bucket": str(n) if n <= 5 else "6+",
            "multi_parent": int(n >= 2),
            "has_inference": int("Inference" in labels),
            "has_compression": int("Compression" in labels),
            "has_quotation": int("Quotation" in labels),
            "has_negation": int("Negation" in labels),
        })

    return frame.merge(
        pd.DataFrame(descriptors),
        on="case_id",
        validate="many_to_one",
    )


def add_buckets(frame):
    rows = []

    for _, row in frame.iterrows():
        buckets = [
            "all",
            "gold_" + str(row["gold_bucket"]),
            "multi_parent" if row["multi_parent"] else "zero_or_one",
            "inference" if row["has_inference"] else "no_inference",
            "compression" if row["has_compression"] else "no_compression",
            "quotation" if row["has_quotation"] else "no_quotation",
            "covered" if row["fully_covered"] else "uncovered",
        ]

        if row["multi_parent"] and row["fully_covered"]:
            buckets.append("covered_multi_parent")

        if row["has_inference"] and row["fully_covered"]:
            buckets.append("covered_inference")

        for bucket in buckets:
            item = row.to_dict()
            item["bucket"] = bucket
            rows.append(item)

    return pd.DataFrame(rows)


def run_o(groups, features):
    dim = features["train"]["s"].shape[-1]

    results = []
    details = []
    configs = []

    variants = [
        ("edge_only", "edge_count", False, "none"),
        ("edge_plus_count", "edge_count", False, "count"),
        ("set_without_bonus", "hard_negative_set", False, "count"),
        ("set_with_bonus", "hard_negative_set", True, "count"),
    ]

    for method in METHODS:
        for seed in SEEDS:
            model = load_checkpoint(method, seed, dim)

            log(f"[O] {method} seed={seed}: validation sets")
            val_records = E.precompute_sets(
                model, features["val"]
            )

            log(f"[O] {method} seed={seed}: test sets")
            test_records = E.precompute_sets(
                model, features["test"]
            )

            for variant, required_method, allow_bonus, mode in variants:
                if method != required_method:
                    continue

                if mode == "none":
                    # No cardinality term and no set bonus.
                    options = []
                    for cap in [5, 8]:
                        pred = choose(val_records, 0, 0, cap)
                        stats, _ = evaluate(
                            pred, features["val"], groups["val"]
                        )
                        options.append((
                            stats["nonempty_exact"],
                            stats["edge_f1"],
                            cap,
                        ))
                    best_cap = max(options)[2]
                    params = {
                        "beta": 0.0,
                        "gamma": 0.0,
                        "cap": best_cap,
                    }
                else:
                    params = tune(
                        val_records,
                        features["val"],
                        groups["val"],
                        allow_bonus,
                    )

                pred = choose(
                    test_records,
                    params["beta"],
                    params["gamma"],
                    params["cap"],
                )

                stats, detail = evaluate(
                    pred, features["test"], groups["test"]
                )

                results.append({
                    "variant": variant,
                    "method": method,
                    "seed": seed,
                    **stats,
                })

                configs.append({
                    "variant": variant,
                    "seed": seed,
                    **params,
                })

                detail["variant"] = variant
                detail["method"] = variant
                detail["seed"] = seed

                details.append(
                    add_difficulty(detail, groups["test"])
                )

                log(
                    f"[O] {variant} seed={seed} "
                    f"Nonempty={stats['nonempty_exact']:.4f} "
                    f"Covered={stats['fully_covered_nonempty_exact']:.4f}"
                )

            del model

    results = pd.DataFrame(results)
    detail = pd.concat(details, ignore_index=True)
    configs = pd.DataFrame(configs)

    results.to_csv(
        R / "trove_e7o_decoder_seed.csv",
        index=False
    )
    detail.to_csv(
        R / "trove_e7o_decoder_cases.csv",
        index=False
    )
    configs.to_csv(
        R / "trove_e7o_val_configs.csv",
        index=False
    )

    summary = (
        results.groupby("variant", as_index=False)
        .agg(
            edge_f1=("edge_f1", "mean"),
            nonempty_exact=("nonempty_exact", "mean"),
            covered_nonempty_exact=(
                "fully_covered_nonempty_exact", "mean"
            ),
            all_exact=("set_exact", "mean"),
        )
    )

    summary.to_csv(
        R / "trove_e7o_decoder_summary.csv",
        index=False
    )

    expanded = add_buckets(detail)

    metrics_rows = []

    for (variant, seed, bucket), subset in expanded.groupby(
        ["variant", "seed", "bucket"]
    ):
        tp = subset["tp"].sum()
        fp = subset["fp"].sum()
        fn = subset["fn"].sum()

        metrics_rows.append({
            "variant": variant,
            "seed": seed,
            "bucket": bucket,
            "cases": len(subset),
            "documents": subset["document_id"].nunique(),
            "exact": subset["exact"].mean(),
            "edge_f1": 2*tp/max(1, 2*tp+fp+fn),
        })

    difficulty = pd.DataFrame(metrics_rows)

    difficulty.to_csv(
        R / "trove_e7o_difficulty_seed.csv",
        index=False
    )

    difficulty_summary = (
        difficulty.groupby(
            ["variant", "bucket"],
            as_index=False
        )
        .agg(
            cases=("cases", "mean"),
            documents=("documents", "mean"),
            exact=("exact", "mean"),
            edge_f1=("edge_f1", "mean"),
        )
    )

    difficulty_summary.to_csv(
        R / "trove_e7o_difficulty_summary.csv",
        index=False
    )

    boot_rows = []

    for a, b in [
        ("set_with_bonus", "edge_plus_count"),
        ("set_without_bonus", "edge_plus_count"),
        ("set_with_bonus", "set_without_bonus"),
    ]:
        for bucket in [
            "all",
            "zero_or_one",
            "multi_parent",
            "covered_multi_parent",
            "inference",
            "covered_inference",
        ]:
            for metric in [
                "exact",
                "edge_f1",
            ]:
                row = boot_diff(
                    expanded, a, b, metric, bucket
                )
                if row:
                    boot_rows.append(row)

    boot = pd.DataFrame(boot_rows)

    boot.to_csv(
        R / "trove_e7o_difficulty_bootstrap.csv",
        index=False
    )

    log("\n========== E7-O DECODER SUMMARY ==========")
    log(summary.to_string(index=False))
    log("\n========== E7-O MULTI-PARENT / INFERENCE ==========")
    log(
        difficulty_summary[
            difficulty_summary["bucket"].isin([
                "multi_parent",
                "covered_multi_parent",
                "inference",
                "covered_inference",
            ])
        ].to_string(index=False)
    )


def stable_rng(case_id, rate, repeat):
    raw = f"{case_id}|{rate}|{repeat}".encode()
    seed = int.from_bytes(
        hashlib.sha256(raw).digest()[:8],
        "big",
    )
    return np.random.default_rng(seed)


def corrupt_sources(data, cases, rate, repeat):
    changed = {
        key: value.copy()
        for key, value in data.items()
    }

    missing_count = []

    for i, case in enumerate(cases):
        gold_indices = np.flatnonzero(
            data["y"][i] > 0
        )

        rng = stable_rng(
            case["case_id"], rate, repeat
        )

        count = (
            min(len(gold_indices), max(1, round(
                len(gold_indices) * rate
            )))
            if len(gold_indices) and rate > 0
            else 0
        )

        removed = (
            rng.choice(
                gold_indices, size=count,
                replace=False
            )
            if count else np.array([], dtype=int)
        )

        changed["mask"][i, removed] = False
        changed["y"][i, removed] = 0
        changed["s"][i, removed] = 0
        changed["lex"][i, removed] = 0
        changed["adj"][i, removed, :] = 0
        changed["adj"][i, :, removed] = 0

        missing_count.append(count)

    # E7-N set scorer uses valid mask. If any case has
    # zero candidates remaining, skip because its
    # attention/representation was not trained for that.
    if np.any(
        changed["mask"].sum(axis=1) == 0
    ):
        raise RuntimeError(
            "Corruption produced an empty candidate pool."
        )

    return changed, np.asarray(missing_count)


def run_q(groups, features):
    dim = features["train"]["s"].shape[-1]

    rows = []
    detail_rows = []

    for method in METHODS:
        for seed in SEEDS:
            model = load_checkpoint(method, seed, dim)

            val_records = E.precompute_sets(
                model, features["val"]
            )

            selected = tune(
                val_records,
                features["val"],
                groups["val"],
                method == "hard_negative_set",
            )

            # Use same frozen validation config at every
            # corruption level. No test retuning.
            for rate in [0.0, 0.25, 0.5, 1.0]:
                for repeat in [0, 1, 2]:
                    changed, missing = corrupt_sources(
                        features["test"],
                        groups["test"],
                        rate,
                        repeat,
                    )

                    records = E.precompute_sets(
                        model, changed
                    )

                    pred = choose(
                        records,
                        selected["beta"],
                        selected["gamma"],
                        selected["cap"],
                    )

                    original_gold = np.array([
                        len(c["global_gold"])
                        for c in groups["test"]
                    ])

                    observed_gold = (
                        changed["y"].sum(axis=1)
                    ).astype(int)

                    tp = (
                        pred & (changed["y"] > 0)
                    ).sum(axis=1)

                    fp = (
                        pred & (changed["y"] == 0)
                    ).sum(axis=1)

                    fn_observed = observed_gold - tp
                    fn_original = original_gold - tp

                    exact_observed = (
                        (fp == 0)
                        & (fn_observed == 0)
                    )

                    exact_original = (
                        (fp == 0)
                        & (fn_original == 0)
                    )

                    originally_nonempty = (
                        original_gold > 0
                    )

                    original_covered = (
                        features["test"]["y"].sum(axis=1)
                        == original_gold
                    )

                    relevant = (
                        originally_nonempty
                        & original_covered
                    )

                    score = (
                        float(exact_observed[relevant].mean())
                        if relevant.any() else np.nan
                    )

                    rows.append({
                        "method": method,
                        "seed": seed,
                        "removal_rate": rate,
                        "repeat": repeat,
                        "cases": len(pred),
                        "removed_gold_mean": missing.mean(),
                        "observed_exact_on_originally_covered": score,
                        "original_exact": exact_original.mean(),
                        "avg_predicted_count": pred.sum(axis=1).mean(),
                        "fraction_predict_empty": (
                            pred.sum(axis=1) == 0
                        ).mean(),
                    })

                    for i, case in enumerate(groups["test"]):
                        detail_rows.append({
                            "method": method,
                            "seed": seed,
                            "removal_rate": rate,
                            "repeat": repeat,
                            "case_id": case["case_id"],
                            "document_id": str(
                                case["document_id"]
                            ),
                            "original_gold": int(original_gold[i]),
                            "observed_gold": int(observed_gold[i]),
                            "removed_gold": int(missing[i]),
                            "predicted_count": int(pred[i].sum()),
                            "original_exact": int(exact_original[i]),
                            "observed_exact": int(exact_observed[i]),
                            "original_fully_covered": int(
                                original_covered[i]
                            ),
                        })

                    log(
                        f"[Q] {method} seed={seed} "
                        f"remove={rate:.2f} repeat={repeat} "
                        f"covered_observed_exact={score:.4f}"
                    )

            del model

    df = pd.DataFrame(rows)
    detail = pd.DataFrame(detail_rows)

    df.to_csv(
        R / "trove_e7q_robustness_seed.csv",
        index=False
    )

    detail.to_csv(
        R / "trove_e7q_robustness_cases.csv",
        index=False
    )

    summary = (
        df.groupby(
            ["method", "removal_rate"],
            as_index=False
        )
        .agg(
            observed_exact=(
                "observed_exact_on_originally_covered",
                "mean"
            ),
            original_exact=("original_exact", "mean"),
            mean_predicted_count=(
                "avg_predicted_count", "mean"
            ),
            empty_prediction_rate=(
                "fraction_predict_empty", "mean"
            ),
        )
    )

    summary.to_csv(
        R / "trove_e7q_robustness_summary.csv",
        index=False
    )

    log("\n========== E7-Q ROBUSTNESS ==========")
    log(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["O", "Q", "all"],
        default="all",
    )
    args = parser.parse_args()

    groups, features = E.load_data()

    if args.stage in ("O", "all"):
        run_o(groups, features)

    if args.stage in ("Q", "all"):
        run_q(groups, features)

    log("\n[DONE] E7-O/Q completed")


if __name__ == "__main__":
    main()
