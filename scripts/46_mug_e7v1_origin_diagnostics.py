#!/usr/bin/env python3
"""
E7-V1: Controlled Origin Ranking and Decoder Diagnostics

Uses existing E7-U V5 processing and feature definitions.

TRAIN:
    Train origin ranker using TRAIN only.
    Train missing-edge predictor using TRAIN only.

VALIDATION:
    Tune missing-edge threshold.
    Tune the shared origin decoder only on OBSERVED mode.

TEST:
    Compare four candidate scopes using IDENTICAL
    origin scores, threshold and cardinality cap.

Reported:
    Candidate reachability and oracle ceilings
    Recall@1/3/5 and MRR
    Oracle-cardinality top-k exact
    Prediction cardinality errors
    Mutually exclusive failure decomposition
    Paired graph-cluster bootstrap

All experiments are exploratory because the V5 test
set has been inspected in previous research stages.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SEEDS = [11, 22, 33, 44, 55]

MODES = [
    "observed",
    "augmented",
    "temporal",
    "true_oracle",
]

BOOTSTRAP_REPS = 1500

RESULTS.mkdir(parents=True, exist_ok=True)


def log(*args):
    print(*args, flush=True)


def load_u():
    path = (
        ROOT / "scripts/45_mug_e7u_fact_origin.py"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        "e7u_reused_for_v1",
        path,
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


U = load_u()


def load_views():
    groups = U.load_dataset()
    views = U.build_views(groups)

    for split, graphs in views.items():
        for g in graphs:
            # This experiment uses the patched
            # Target-Level Origin Union task.
            if len(g.queries) != 1:
                raise RuntimeError(
                    "E7-V1 expects one full-target query. "
                    f"Found {len(g.queries)} in {g.id}"
                )

            if len(g.query_gold) != 1:
                raise RuntimeError(
                    "Gold target union missing: " + g.id
                )

            union = set()

            for origins in g.gold.values():
                union.update(origins)

            if set(g.query_gold[0]) != union:
                raise RuntimeError(
                    "Incorrect target-level gold union: "
                    + g.id
                )

    return views


def fit_models(views, fb, seed):
    # Origin classifier trained on TRAIN only.
    X, y = U.build_origin_train(
        views["train"],
        fb,
        seed,
    )

    origin_model = LogisticRegression(
        max_iter=900,
        class_weight="balanced",
        random_state=seed,
    )

    origin_model.fit(X, y)

    # Missing-edge classifier trained on TRAIN only.
    edge_model, edge_threshold = (
        U.tune_edge_threshold(
            views,
            fb,
            seed,
        )
    )

    return origin_model, edge_model, edge_threshold


def infer_missing_edges(
    graphs,
    fb,
    model,
    threshold,
):
    scored = U.edge_scores(
        graphs,
        fb,
        model,
    )

    inferred = {}

    for g in graphs:
        inferred[g.id] = U.infer_edges(
            g,
            scored[g.id],
            threshold,
        )

    return inferred


def score_origins(graphs, fb, model):
    return U.predict_probabilities(
        graphs,
        fb,
        model,
    )


def ordered_candidates(
    graph,
    origin_scores,
    mode,
    inferred,
):
    available = graph.candidate_scope(
        mode,
        inferred,
    )

    ordered = sorted(
        [
            node_id
            for node_id in origin_scores
            if node_id in available
        ],
        key=lambda node_id: (
            -float(origin_scores[node_id]),
            graph.nodes[node_id]["time"],
            str(node_id),
        ),
    )

    return ordered, available


def decode(
    ordered,
    origin_scores,
    threshold,
    cap,
):
    selected = [
        node_id
        for node_id in ordered
        if float(origin_scores[node_id])
        >= threshold
    ]

    return set(selected[:cap])


def query_metrics(
    graph,
    origin_scores,
    mode,
    threshold,
    cap,
    inferred,
    seed,
    evaluation_split,
):
    gold = set(graph.query_gold[0])

    ordered, scope = ordered_candidates(
        graph,
        origin_scores,
        mode,
        inferred,
    )

    predicted = decode(
        ordered,
        origin_scores,
        threshold,
        cap,
    )

    gold_count = len(gold)
    reachable_gold = gold & scope
    reachable_count = len(reachable_gold)

    fully_reachable = (
        reachable_count == gold_count
    )

    # Ranking performance is evaluated only for
    # gold sources that actually exist in scope.
    ranks = [
        ordered.index(node_id) + 1
        for node_id in reachable_gold
    ]

    reciprocal_rank = (
        1.0 / min(ranks)
        if ranks else np.nan
    )

    rank_recall = {}

    for k in (1, 3, 5):
        top = set(ordered[:k])

        rank_recall[f"recall_at_{k}"] = (
            len(top & gold) / gold_count
            if gold_count else np.nan
        )

        rank_recall[
            f"covered_recall_at_{k}"
        ] = (
            len(top & reachable_gold)
            / reachable_count
            if reachable_count else np.nan
        )

    # Oracle cardinality: pretend the correct
    # number of parents is known at decoding.
    # This is a diagnostic, NOT deployable.
    oracle_count_prediction = set(
        ordered[:gold_count]
    )

    oracle_count_exact = int(
        oracle_count_prediction == gold
    )

    # Oracle membership ceiling for this scope.
    # Even a perfect ranker cannot recover gold
    # outside the candidate scope.
    scope_exact_ceiling = int(fully_reachable)

    # Add the actual cap constraint.
    cap_exact_ceiling = int(
        fully_reachable
        and gold_count <= cap
    )

    topk_available = min(
        gold_count,
        len(ordered),
    )

    rank_correct = bool(
        fully_reachable
        and gold_count <= cap
        and set(ordered[:topk_available]) == gold
    )

    tp = len(predicted & gold)
    fp = len(predicted - gold)
    fn = len(gold - predicted)

    exact = int(predicted == gold)

    # Mutually exclusive diagnosis.
    if exact:
        failure = "correct"

    elif not fully_reachable:
        failure = "unreachable_gold"

    elif gold_count > cap:
        failure = "cardinality_cap"

    elif not rank_correct:
        failure = "ranking_error"

    else:
        failure = "threshold_or_count"

    predicted_count = len(predicted)

    return {
        "split": evaluation_split,
        "seed": seed,
        "mode": mode,
        "graph_id": graph.id,
        "query_id": 0,
        "gold_count": gold_count,
        "candidate_count": len(ordered),
        "reachable_gold_count": reachable_count,
        "fully_reachable": int(fully_reachable),
        "scope_exact_ceiling": scope_exact_ceiling,
        "cap_exact_ceiling": cap_exact_ceiling,
        "oracle_count_exact": oracle_count_exact,
        "rank_correct_with_gold_count": int(
            rank_correct
        ),
        "mrr_first_gold": reciprocal_rank,
        **rank_recall,
        "predicted_count": predicted_count,
        "count_mae": abs(
            predicted_count - gold_count
        ),
        "overpredict": int(
            predicted_count > gold_count
        ),
        "underpredict": int(
            predicted_count < gold_count
        ),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "exact": exact,
        "failure": failure,
        "gold_ids": json.dumps(
            sorted(gold)
        ),
        "pred_ids": json.dumps(
            sorted(predicted)
        ),
        "top5_ids": json.dumps(
            ordered[:5]
        ),
        "threshold": float(threshold),
        "cap": int(cap),
    }


def evaluate_mode(
    graphs,
    probability_map,
    mode,
    threshold,
    cap,
    inferred_map,
    seed,
    evaluation_split,
):
    rows = []

    for graph in graphs:
        probabilities = probability_map[
            (graph.id, 0)
        ]

        inferred = (
            inferred_map.get(graph.id, set())
            if inferred_map is not None
            else set()
        )

        rows.append(
            query_metrics(
                graph,
                probabilities,
                mode,
                threshold,
                cap,
                inferred,
                seed,
                evaluation_split,
            )
        )

    return pd.DataFrame(rows)


def edge_f1(frame):
    tp = frame["tp"].sum()
    fp = frame["fp"].sum()
    fn = frame["fn"].sum()

    return float(
        2 * tp
        / max(1, 2*tp + fp + fn)
    )


def metrics(frame):
    nonempty = frame[
        frame["gold_count"] > 0
    ]

    multi = frame[
        frame["gold_count"] >= 2
    ]

    reachable_nonempty = nonempty[
        nonempty["fully_reachable"] == 1
    ]

    def average(sub, column):
        return (
            float(sub[column].mean())
            if len(sub)
            else np.nan
        )

    return {
        "graphs": len(frame),
        "scope_exact_ceiling": average(
            frame,
            "scope_exact_ceiling"
        ),
        "cap_exact_ceiling": average(
            frame,
            "cap_exact_ceiling"
        ),
        "gold_reachability_nonempty": average(
            nonempty,
            "fully_reachable"
        ),
        "recall_at_1": average(
            nonempty,
            "recall_at_1"
        ),
        "recall_at_3": average(
            nonempty,
            "recall_at_3"
        ),
        "recall_at_5": average(
            nonempty,
            "recall_at_5"
        ),
        "mrr_first_gold": average(
            nonempty,
            "mrr_first_gold"
        ),
        "oracle_count_exact": average(
            frame,
            "oracle_count_exact"
        ),
        "oracle_count_nonempty_exact": average(
            nonempty,
            "oracle_count_exact"
        ),
        "exact": average(
            frame,
            "exact"
        ),
        "nonempty_exact": average(
            nonempty,
            "exact"
        ),
        "multi_exact": average(
            multi,
            "exact"
        ),
        "reachable_nonempty_exact": average(
            reachable_nonempty,
            "exact"
        ),
        "origin_f1": edge_f1(frame),
        "count_mae": average(
            frame,
            "count_mae"
        ),
        "over_rate": average(
            frame,
            "overpredict"
        ),
        "under_rate": average(
            frame,
            "underpredict"
        ),
        "empty_pred_rate": float(
            (frame["predicted_count"] == 0).mean()
        ),
    }


def tune_observed(
    validation_graphs,
    validation_scores,
    seed,
):
    """
    One shared decoder is tuned ONLY on
    the OBSERVED validation condition.
    It is then frozen for all TEST modes.
    """

    best = None

    tuning_rows = []

    for threshold in np.linspace(
        0.05, 0.95, 19
    ):
        for cap in (1, 2, 3, 5, 8):
            frame = evaluate_mode(
                validation_graphs,
                validation_scores,
                "observed",
                float(threshold),
                cap,
                None,
                seed,
                "val",
            )

            summary = metrics(frame)

            nonempty = summary[
                "nonempty_exact"
            ]

            objective = (
                nonempty if np.isfinite(
                    nonempty
                ) else -1.0,
                summary["origin_f1"],
                summary["exact"],
                -cap,
                -float(threshold),
            )

            tuning_rows.append({
                "seed": seed,
                "threshold": float(threshold),
                "cap": cap,
                **summary,
            })

            if (
                best is None
                or objective > best[0]
            ):
                best = (
                    objective,
                    float(threshold),
                    cap,
                )

    return (
        best[1],
        best[2],
        pd.DataFrame(tuning_rows),
    )


def save_failure_tables(cases):
    df = cases.copy()

    failure = (
        df.groupby(
            ["mode", "failure"],
            as_index=False
        )
        .agg(
            count=("graph_id", "count")
        )
    )

    denominator = (
        df.groupby("mode")
        ["graph_id"]
        .count()
        .to_dict()
    )

    failure["fraction"] = failure.apply(
        lambda row: (
            row["count"]
            / denominator[row["mode"]]
        ),
        axis=1,
    )

    failure.to_csv(
        RESULTS / "mug_e7v1_failure_summary.csv",
        index=False,
    )

    bucketed = df.copy()

    bucketed["gold_bucket"] = (
        bucketed["gold_count"].apply(
            lambda n: str(n)
            if n <= 5 else "6+"
        )
    )

    rows = []

    for (
        mode, seed, bucket
    ), group in bucketed.groupby(
        ["mode", "seed", "gold_bucket"]
    ):
        stat = metrics(group)

        rows.append({
            "mode": mode,
            "seed": seed,
            "gold_bucket": bucket,
            **stat,
        })

    by_bucket = pd.DataFrame(rows)

    by_bucket.to_csv(
        RESULTS / "mug_e7v1_cardinality_buckets.csv",
        index=False,
    )

    return failure, by_bucket


def bootstrap_comparisons(cases, graph_ids):
    """
    Paired graph-cluster bootstrap.
    Preserve all outcomes from one graph together.
    """

    rng = np.random.default_rng(
        20261109
    )

    index = {
        gid: i
        for i, gid in enumerate(graph_ids)
    }

    seed_index = {
        seed: i
        for i, seed in enumerate(SEEDS)
    }

    comparisons = [
        ("augmented", "observed"),
        ("temporal", "observed"),
        ("true_oracle", "observed"),
    ]

    metric_specs = {
        "exact": lambda row: True,
        "nonempty_exact": lambda row: (
            row.gold_count > 0
        ),
        "multi_exact": lambda row: (
            row.gold_count >= 2
        ),
        "fully_reachable": lambda row: True,
        "oracle_count_exact": lambda row: True,
    }

    arrays = {}

    for mode in MODES:
        subset = cases[
            cases["mode"] == mode
        ]

        for metric_name, eligible in (
            metric_specs.items()
        ):
            array = np.zeros(
                (len(SEEDS), len(graph_ids), 2),
                dtype=np.float64,
            )

            for row in subset.itertuples(
                index=False
            ):
                if not eligible(row):
                    continue

                si = seed_index[row.seed]
                gi = index[row.graph_id]

                value = (
                    row.fully_reachable
                    if metric_name == "fully_reachable"
                    else row.oracle_count_exact
                    if metric_name == "oracle_count_exact"
                    else row.exact
                )

                array[si, gi, 0] += value
                array[si, gi, 1] += 1

            arrays[(mode, metric_name)] = array

    weights = np.zeros(
        (BOOTSTRAP_REPS+1, len(graph_ids)),
        dtype=np.float64,
    )

    weights[0, :] = 1

    for i in range(1, BOOTSTRAP_REPS+1):
        sample = rng.integers(
            0, len(graph_ids), len(graph_ids)
        )

        weights[i, :] = np.bincount(
            sample,
            minlength=len(graph_ids),
        )

    results = []

    for a, b in comparisons:
        for metric_name in metric_specs:
            aa = np.einsum(
                "dg,sgk->dsk",
                weights,
                arrays[(a, metric_name)],
            )

            bb = np.einsum(
                "dg,sgk->dsk",
                weights,
                arrays[(b, metric_name)],
            )

            ar = np.divide(
                aa[:, :, 0],
                aa[:, :, 1],
                out=np.full(
                    aa[:, :, 0].shape,
                    np.nan,
                ),
                where=aa[:, :, 1] > 0,
            )

            br = np.divide(
                bb[:, :, 0],
                bb[:, :, 1],
                out=np.full(
                    bb[:, :, 0].shape,
                    np.nan,
                ),
                where=bb[:, :, 1] > 0,
            )

            differences = np.nanmean(
                ar-br,
                axis=1,
            )

            valid = differences[1:][
                np.isfinite(differences[1:])
            ]

            if len(valid) < 100:
                raise RuntimeError(
                    "Insufficient bootstrap samples"
                )

            lo, hi = np.quantile(
                valid,
                [0.025, 0.975],
            )

            results.append({
                "comparison": f"{a}_minus_{b}",
                "metric": metric_name,
                "delta": float(
                    differences[0]
                ),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
                "ci_excludes_zero": bool(
                    lo > 0 or hi < 0
                ),
                "graphs": len(graph_ids),
                "bootstrap_reps": BOOTSTRAP_REPS,
            })

    return pd.DataFrame(results)


def run(seeds):
    if list(seeds) != SEEDS:
        raise RuntimeError(
            "This version uses fixed five seeds "
            "for paired bootstrap: "
            + str(SEEDS)
        )

    views = load_views()

    fb = U.FeatureBuilder(
        views["train"]
    )

    all_cases = []
    all_summaries = []
    decoder_configs = []
    missing_edge_summaries = []

    for seed in seeds:
        log(
            "\n========== E7-V1 SEED",
            seed,
            "=========="
        )

        origin_model, edge_model, edge_t = (
            fit_models(
                views,
                fb,
                seed,
            )
        )

        # Edge model threshold tuned on VAL only.
        val_inferred = infer_missing_edges(
            views["val"],
            fb,
            edge_model,
            edge_t,
        )

        test_inferred = infer_missing_edges(
            views["test"],
            fb,
            edge_model,
            edge_t,
        )

        # Origin model trained on TRAIN only.
        val_scores = score_origins(
            views["val"],
            fb,
            origin_model,
        )

        test_scores = score_origins(
            views["test"],
            fb,
            origin_model,
        )

        threshold, cap, val_search = (
            tune_observed(
                views["val"],
                val_scores,
                seed,
            )
        )

        val_search.to_csv(
            RESULTS
            / f"mug_e7v1_val_search_seed{seed}.csv",
            index=False,
        )

        decoder_configs.append({
            "seed": seed,
            "shared_threshold": threshold,
            "shared_cap": cap,
            "edge_threshold": edge_t,
        })

        log(
            "[VAL SELECT]",
            f"threshold={threshold:.3f}",
            f"cap={cap}",
            f"edge_threshold={edge_t:.3f}",
        )

        edge_stats, _ = U.edge_quality(
            views["test"],
            U.edge_scores(
                views["test"],
                fb,
                edge_model,
            ),
            edge_t,
        )

        missing_edge_summaries.append({
            "seed": seed,
            "edge_threshold": edge_t,
            **edge_stats,
        })

        # Four modes, IDENTICAL origin model,
        # threshold and cap within this seed.
        for mode in MODES:
            inferred = (
                test_inferred
                if mode == "augmented"
                else None
            )

            frame = evaluate_mode(
                views["test"],
                test_scores,
                mode,
                threshold,
                cap,
                inferred,
                seed,
                "test",
            )

            all_cases.append(frame)

            stat = metrics(frame)

            all_summaries.append({
                "seed": seed,
                "mode": mode,
                "shared_threshold": threshold,
                "shared_cap": cap,
                **stat,
            })

            log(
                "[TEST]",
                mode,
                "reach=",
                round(
                    stat["scope_exact_ceiling"], 4
                ),
                "oracle_count=",
                round(
                    stat["oracle_count_exact"], 4
                ),
                "exact=",
                round(
                    stat["exact"], 4
                ),
                "multi=",
                round(
                    stat["multi_exact"], 4
                ),
                "MAE=",
                round(
                    stat["count_mae"], 4
                ),
            )

        # Write incremental results each seed.
        pd.concat(
            all_cases,
            ignore_index=True,
        ).to_csv(
            RESULTS / "mug_e7v1_case_diagnostics.csv",
            index=False,
        )

        pd.DataFrame(
            all_summaries
        ).to_csv(
            RESULTS / "mug_e7v1_seed_results.csv",
            index=False,
        )

    cases = pd.concat(
        all_cases,
        ignore_index=True,
    )

    seeds_df = pd.DataFrame(
        all_summaries
    )

    summary = seeds_df.groupby(
        "mode",
        as_index=False,
    ).agg(
        scope_ceiling=(
            "scope_exact_ceiling", "mean"
        ),
        cap_ceiling=(
            "cap_exact_ceiling", "mean"
        ),
        recall_at_1=(
            "recall_at_1", "mean"
        ),
        recall_at_3=(
            "recall_at_3", "mean"
        ),
        recall_at_5=(
            "recall_at_5", "mean"
        ),
        mrr=(
            "mrr_first_gold", "mean"
        ),
        oracle_count_exact=(
            "oracle_count_exact", "mean"
        ),
        actual_exact=("exact", "mean"),
        nonempty_exact=(
            "nonempty_exact", "mean"
        ),
        multi_exact=(
            "multi_exact", "mean"
        ),
        reachable_nonempty_exact=(
            "reachable_nonempty_exact", "mean"
        ),
        origin_f1=("origin_f1", "mean"),
        count_mae=("count_mae", "mean"),
        over_rate=("over_rate", "mean"),
        under_rate=("under_rate", "mean"),
    )

    summary.to_csv(
        RESULTS / "mug_e7v1_summary.csv",
        index=False,
    )

    pd.DataFrame(
        decoder_configs
    ).to_csv(
        RESULTS / "mug_e7v1_shared_decoder.csv",
        index=False,
    )

    pd.DataFrame(
        missing_edge_summaries
    ).to_csv(
        RESULTS / "mug_e7v1_missing_edges.csv",
        index=False,
    )

    failures, buckets = save_failure_tables(
        cases
    )

    boot = bootstrap_comparisons(
        cases,
        sorted(
            g.id
            for g in views["test"]
        ),
    )

    boot.to_csv(
        RESULTS / "mug_e7v1_paired_bootstrap.csv",
        index=False,
    )

    log("\n========== E7-V1 SUMMARY ==========")
    log(summary.to_string(index=False))

    log("\n========== FAILURE DECOMPOSITION ==========")
    log(failures.to_string(index=False))

    log("\n========== PAIRED BOOTSTRAP ==========")
    log(boot.to_string(index=False))

    log(
        "\n[CAUTION] V5 Test was examined previously. "
        "All findings are exploratory."
    )

    log("\n[DONE] E7-V1 completed successfully")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=SEEDS,
    )

    args = parser.parse_args()
    run(args.seeds)


if __name__ == "__main__":
    main()
