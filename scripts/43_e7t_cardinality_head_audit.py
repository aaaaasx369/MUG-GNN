#!/usr/bin/env python3
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEEDS = [11, 22, 33, 44, 55]
VARIANTS = [
    "edge_baseline",
    "weighted_mixed",
    "same_card",
    "nli_guided",
]
BOOT = 1500

torch.set_num_threads(min(4, __import__("os").cpu_count() or 1))


def load_module():
    path = ROOT / "scripts/40_trove_e7s_multi_parent.py"
    spec = importlib.util.spec_from_file_location(
        "e7s_reuse_t", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = load_module()


def log(*args):
    print(*args, flush=True)


def load_checkpoint(variant, seed, dim):
    path = RESULTS / f"trove_e7s_{variant}_seed{seed}.pt"

    ckpt = torch.load(
        path, map_location="cpu", weights_only=True
    )

    if ckpt["variant"] != variant or ckpt["seed"] != seed:
        raise RuntimeError("Checkpoint mismatch")

    model = S.E.SetReasoner(dim)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


def choose_validation(records, data, cases, head):
    best = None

    for beta in (0.0, 0.5, 1.0, 2.0):
        gammas = (
            (0.0,)
            if head == "disabled"
            else (0.0, 0.5, 1.0, 2.0)
        )

        for gamma in gammas:
            for cap in (5, 8):
                pred = S.E.select_records(
                    records, beta, gamma, cap
                )
                stats, _ = S.detailed_metrics(
                    pred, data, cases
                )

                obj = (
                    stats["covered_multi_exact"],
                    stats["multi_exact"],
                    stats["edge_f1"],
                    -cap,
                    -gamma,
                )

                if best is None or obj > best[0]:
                    best = (
                        obj,
                        beta,
                        gamma,
                        cap,
                    )

    return {
        "beta": best[1],
        "gamma": best[2],
        "cap": best[3],
    }


def enrich(detail):
    x = detail.copy()

    x["count_error"] = (
        x["pred_count"] - x["gold_count"]
    )

    x["absolute_error"] = x["count_error"].abs()

    x["overpredict"] = (
        x["count_error"] > 0
    ).astype(int)

    x["underpredict"] = (
        x["count_error"] < 0
    ).astype(int)

    x["count_correct"] = (
        x["count_error"] == 0
    ).astype(int)

    x["multi"] = (
        x["gold_count"] >= 2
    ).astype(int)

    x["covered_multi"] = (
        (x["multi"] == 1)
        & (x["covered"] == 1)
    ).astype(int)

    return x


def grouped_metrics(df, group_keys):
    rows = []

    for keys, group in df.groupby(
        group_keys, dropna=False
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)

        item = dict(zip(group_keys, keys))

        tp = int(group["tp"].sum())
        fp = int(group["fp"].sum())
        fn = int(group["fn"].sum())

        item.update({
            "cases": len(group),
            "documents": group["document_id"].nunique(),
            "exact": group["exact"].mean(),
            "edge_f1": (
                2*tp/max(1, 2*tp+fp+fn)
            ),
            "count_mae": group["absolute_error"].mean(),
            "over_rate": group["overpredict"].mean(),
            "under_rate": group["underpredict"].mean(),
            "count_correct_rate": group["count_correct"].mean(),
            "mean_pred_count": group["pred_count"].mean(),
            "mean_gold_count": group["gold_count"].mean(),
        })

        rows.append(item)

    return pd.DataFrame(rows)


def paired_bootstrap(data, variant, head, baseline_head):
    a = data[
        (data["variant"] == variant)
        & (data["head"] == head)
    ]
    b = data[
        (data["variant"] == "edge_baseline")
        & (data["head"] == baseline_head)
    ]

    comparisons = [
        ("all_exact", lambda x: x),
        ("multi_exact", lambda x: x[x["multi"] == 1]),
        (
            "covered_multi_exact",
            lambda x: x[x["covered_multi"] == 1],
        ),
        (
            "inference_exact",
            lambda x: x[x["has_inference"] == 1],
        ),
    ]

    docs = sorted(
        set(a["document_id"]) & set(b["document_id"])
    )

    if not docs:
        raise RuntimeError("No paired documents")

    rng = np.random.default_rng(20261109)
    draws = [
        np.arange(len(docs))
    ] + [
        rng.integers(0, len(docs), len(docs))
        for _ in range(BOOT)
    ]

    results = []

    for metric, selector in comparisons:
        def make_array(frame):
            matrix = np.zeros(
                (len(SEEDS), len(docs), 2),
                dtype=np.float64
            )

            for si, seed in enumerate(SEEDS):
                f = selector(
                    frame[frame["seed"] == seed]
                )

                grouped = f.groupby("document_id")[
                    "exact"
                ].agg(["sum", "count"])

                for di, doc in enumerate(docs):
                    if doc in grouped.index:
                        matrix[si, di] = grouped.loc[
                            doc, ["sum", "count"]
                        ].to_numpy(dtype=float)

            return matrix

        am = make_array(a)
        bm = make_array(b)

        diffs = []

        for draw in draws:
            asum = am[:, draw].sum(axis=1)
            bsum = bm[:, draw].sum(axis=1)

            av = np.divide(
                asum[:, 0], asum[:, 1],
                out=np.full(len(SEEDS), np.nan),
                where=asum[:, 1] > 0,
            )

            bv = np.divide(
                bsum[:, 0], bsum[:, 1],
                out=np.full(len(SEEDS), np.nan),
                where=bsum[:, 1] > 0,
            )

            diffs.append(
                float(np.nanmean(av - bv))
            )

        values = np.array(diffs)
        ci = np.nanquantile(
            values[1:], [0.025, 0.975]
        )

        results.append({
            "variant": variant,
            "head": head,
            "baseline_head": baseline_head,
            "metric": metric,
            "delta": values[0],
            "ci95_low": ci[0],
            "ci95_high": ci[1],
            "documents": len(docs),
        })

    return results


def main():
    groups, features = S.load()

    dimension = features["train"]["s"].shape[-1]
    rows = []
    configurations = []

    for variant in VARIANTS:
        for seed in SEEDS:
            log("[LOAD]", variant, seed)

            model = load_checkpoint(
                variant, seed, dimension
            )

            val_records = S.E.precompute_sets(
                model, features["val"]
            )

            test_records = S.E.precompute_sets(
                model, features["test"]
            )

            for head in ("disabled", "validation_selected"):
                config = choose_validation(
                    val_records,
                    features["val"],
                    groups["val"],
                    head,
                )

                # The baseline head was never trained.
                if variant == "edge_baseline":
                    config["gamma"] = 0.0

                prediction = S.E.select_records(
                    test_records,
                    config["beta"],
                    config["gamma"],
                    config["cap"],
                )

                _, detail = S.detailed_metrics(
                    prediction,
                    features["test"],
                    groups["test"],
                )

                detail = enrich(detail)

                detail["variant"] = variant
                detail["seed"] = seed
                detail["head"] = head

                rows.append(detail)

                configurations.append({
                    "variant": variant,
                    "seed": seed,
                    "head": head,
                    **config,
                })

            del model

    all_cases = pd.concat(
        rows, ignore_index=True
    )

    all_cases.to_csv(
        RESULTS / "trove_e7t_cardinality_cases.csv",
        index=False
    )

    pd.DataFrame(configurations).to_csv(
        RESULTS / "trove_e7t_decoder_configs.csv",
        index=False
    )

    by_seed = grouped_metrics(
        all_cases,
        ["variant", "head", "seed"]
    )

    by_seed.to_csv(
        RESULTS / "trove_e7t_cardinality_by_seed.csv",
        index=False
    )

    summary = (
        by_seed.groupby(
            ["variant", "head"],
            as_index=False
        )
        .agg(
            edge_f1=("edge_f1", "mean"),
            exact=("exact", "mean"),
            count_mae=("count_mae", "mean"),
            over_rate=("over_rate", "mean"),
            under_rate=("under_rate", "mean"),
            count_correct_rate=(
                "count_correct_rate", "mean"
            ),
            mean_pred_count=(
                "mean_pred_count", "mean"
            ),
        )
    )

    summary.to_csv(
        RESULTS / "trove_e7t_cardinality_summary.csv",
        index=False
    )

    by_bucket = grouped_metrics(
        all_cases,
        ["variant", "head", "seed", "gold_bucket"]
    )

    by_bucket.to_csv(
        RESULTS / "trove_e7t_cardinality_buckets.csv",
        index=False
    )

    bootstrap_rows = []

    for variant in VARIANTS:
        for head in (
            "disabled",
            "validation_selected",
        ):
            if (
                variant == "edge_baseline"
                and head == "disabled"
            ):
                continue

            bootstrap_rows.extend(
                paired_bootstrap(
                    all_cases,
                    variant,
                    head,
                    "disabled",
                )
            )

    boot = pd.DataFrame(bootstrap_rows)

    boot.to_csv(
        RESULTS / "trove_e7t_cardinality_bootstrap.csv",
        index=False
    )

    log("\n========== CARDINALITY SUMMARY ==========")
    log(summary.to_string(index=False))

    log("\n========== MULTI-PARENT BOOTSTRAP ==========")
    log(
        boot[
            boot["metric"].isin([
                "multi_exact",
                "covered_multi_exact",
                "inference_exact",
            ])
        ].to_string(index=False)
    )

    log("\n[DONE] E7-T1 completed")


if __name__ == "__main__":
    main()
