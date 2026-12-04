#!/usr/bin/env python3
"""
E7-V2: Null / Cardinality / Ranking / Joint Decoder

M0: Logistic ranker + threshold/cap
M1: M0 + Null Head
M2: Logistic ranker + Count Head
M3: Logistic ranker + Null + Count
M4: Logistic ranker + Oracle Count (diagnostic only)
M5: Nonlinear ranker + Null + Count

Training:
  - Origin models: TRAIN only
  - Null and Count heads: TRAIN out-of-fold scores
  - Missing-edge model: TRAIN only
  - Hyperparameter selection: VALIDATION only
  - TEST: evaluation only

The task remains TARGET-LEVEL origin union, not
fact-level origin identification.

Previous V5 test exposure makes results exploratory.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [11, 22, 33, 44, 55]
MODES = [
    "observed",
    "augmented",
    "temporal",
    "true_oracle",
]
METHODS = ["M0", "M1", "M2", "M3", "M4", "M5"]
COUNTS = []  # Initialized dynamically in run()


def log(*args):
    print(*args, flush=True)


def load_u():
    path = ROOT / "scripts/45_mug_e7u_fact_origin.py"

    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        "e7u_for_e7v2", path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


U = load_u()


def validate_views(views):
    for split, graphs in views.items():
        for g in graphs:
            if len(g.queries) != 1:
                raise RuntimeError(
                    "Expected target-level query: " + g.id
                )

            gold = set()
            for origins in g.gold.values():
                gold.update(origins)

            if set(g.query_gold[0]) != gold:
                raise RuntimeError(
                    "Target union mismatch: " + g.id
                )



def origin_model(kind, seed):
    if kind == "linear":
        return LogisticRegression(
            max_iter=900,
            class_weight="balanced",
            random_state=seed,
        )

    if kind == "nonlinear":
        return ExtraTreesClassifier(
            n_estimators=160,
            max_features=0.85,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=seed,
            n_jobs=4,
        )

    raise ValueError(kind)


def fit_origin(kind, graphs, fb, seed):
    X, y = U.build_origin_train(graphs, fb, seed)
    model = origin_model(kind, seed)
    model.fit(X, y)
    return model


def origin_scores(graphs, fb, model):
    return U.predict_probabilities(graphs, fb, model)


def candidate_order(g, scores, mode, inferred):
    scope = g.candidate_scope(mode, inferred)

    ranked = sorted(
        [
            n for n in scores
            if n in scope
        ],
        key=lambda n: (
            -scores[n],
            g.nodes[n]["time"],
            str(n),
        )
    )
    return ranked


def feature_vector(g, scores):
    """
    Inputs: observable graph/text and origin scores.

    Crucially, the function NEVER reads:
    g.gold, g.query_gold, introduced_unsupported,
    true_edges, unsupported_lineage, true_parents.
    """
    ordered = sorted(
        [float(v) for v in scores.values()],
        reverse=True,
    )

    ordered += [0.0] * max(0, 8-len(ordered))

    vals = np.asarray(
        list(scores.values()), dtype=float
    )

    observed_nodes = g.ancestors(g.observed)

    observed_scores = sorted(
        [
            float(scores[n])
            for n in scores
            if n in observed_nodes
        ],
        reverse=True,
    )

    observed_scores += [0.0] * max(
        0, 3-len(observed_scores)
    )

    text = g.nodes[g.target]["text"]

    observed_degree = sum(
        b == g.target for _, b in g.observed
    )

    observed_candidate_count = len(observed_nodes)

    return np.array([
        len(g.candidates) / 30.0,
        len(g.observed) / 60.0,
        observed_candidate_count / 30.0,
        observed_degree / 10.0,
        g.target_time / 30.0,
        len(str(text).split()) / 100.0,
        len(str(text)) / 600.0,
        float(np.mean(vals)),
        float(np.std(vals)),
        float(np.median(vals)),
        float(np.sum(vals >= 0.5)),
        float(np.sum(vals >= 0.7)),
        float(np.sum(vals >= 0.9)),
        *ordered[:8],
        ordered[0]-ordered[1],
        ordered[1]-ordered[2],
        ordered[2]-ordered[3],
        *observed_scores[:3],
    ], dtype=np.float32)


def oof_features(train_graphs, fb, kind, seed):
    """
    The graph used to construct each training
    head feature vector is never used to fit
    that fold's origin ranker.

    KFold is at GRAPH level, not candidate level.
    """
    kfold = KFold(
        n_splits=4,
        shuffle=True,
        random_state=seed,
    )

    n = len(train_graphs)
    vectors = [None] * n

    for fold, (train_idx, held_idx) in enumerate(
        kfold.split(np.arange(n)),
        start=1,
    ):
        train_subset = [
            train_graphs[i] for i in train_idx
        ]
        held_subset = [
            train_graphs[i] for i in held_idx
        ]

        ranker = fit_origin(
            kind,
            train_subset,
            fb,
            seed + fold * 100,
        )

        scores = origin_scores(
            held_subset, fb, ranker
        )

        for i in held_idx:
            graph = train_graphs[i]
            vectors[i] = feature_vector(
                graph,
                scores[(graph.id, 0)],
            )

        log(
            f"[OOF] {kind} seed={seed} "
            f"fold={fold}/4 finished"
        )

    if any(v is None for v in vectors):
        raise RuntimeError("Incomplete OOF features")

    X = np.stack(vectors)

    counts = np.array([
        len(g.query_gold[0])
        for g in train_graphs
    ], dtype=int)

    null_labels = (
        counts == 0
    ).astype(int)

    return X, null_labels, counts


def fit_heads(X, y_null, y_count, seed):
    null = ExtraTreesClassifier(
        n_estimators=220,
        min_samples_leaf=3,
        max_features=0.9,
        class_weight="balanced",
        random_state=seed,
        n_jobs=4,
    )

    count = ExtraTreesClassifier(
        n_estimators=220,
        min_samples_leaf=3,
        max_features=0.9,
        class_weight="balanced",
        random_state=seed+1000,
        n_jobs=4,
    )

    if len(np.unique(y_null)) != 2:
        raise RuntimeError(
            "Null training needs both classes"
        )

    null.fit(X, y_null)
    count.fit(X, y_count)

    return null, count


def head_predictions(graphs, scores, null, count):
    X = np.stack([
        feature_vector(
            g,
            scores[(g.id, 0)],
        )
        for g in graphs
    ])

    null_proba = null.predict_proba(X)

    null_pos = np.where(
        null.classes_ == 1
    )[0][0]

    p_null = null_proba[:, null_pos]

    raw_count = count.predict_proba(X)

    p_count = np.full(
        (len(graphs), len(COUNTS)),
        1e-8,
        dtype=float,
    )

    for col, klass in enumerate(count.classes_):
        if int(klass) in COUNTS:
            p_count[:, int(klass)] = (
                raw_count[:, col]
            )

    p_count /= p_count.sum(
        axis=1, keepdims=True
    )

    return {
        g.id: (
            float(p_null[i]),
            p_count[i].copy(),
        )
        for i, g in enumerate(graphs)
    }


def predict_count(
    p_count,
    bias=0.0,
    exclude_zero=False,
):
    logprobs = np.log(
        np.maximum(p_count, 1e-8)
    )

    # Bias > 0 favors larger source sets;
    # bias < 0 favors smaller source sets.
    logits = logprobs + bias*np.arange(
        len(p_count)
    )

    if exclude_zero:
        logits[0] = -1e9

    return int(np.argmax(logits))


def decode(
    method,
    ranked,
    scores,
    p_null,
    p_count,
    threshold,
    cap,
    null_threshold,
    count_bias,
    gold_count=None,
):
    if method == "M0":
        selected = [
            n for n in ranked
            if scores[n] >= threshold
        ][:cap]

        return set(selected)

    if method == "M1":
        if p_null >= null_threshold:
            return set()

        selected = [
            n for n in ranked
            if scores[n] >= threshold
        ][:cap]

        return set(selected)

    if method == "M2":
        k = predict_count(
            p_count,
            count_bias,
            exclude_zero=False,
        )
        return set(ranked[:k])

    if method in ("M3", "M5"):
        if p_null >= null_threshold:
            return set()

        k = predict_count(
            p_count,
            count_bias,
            exclude_zero=True,
        )
        return set(ranked[:k])

    if method == "M4":
        if gold_count is None:
            raise RuntimeError(
                "Oracle count missing"
            )

        # TEST gold use is allowed ONLY for M4.
        return set(ranked[:gold_count])

    raise ValueError(method)


def evaluate(
    graphs,
    scores_map,
    heads,
    mode,
    method,
    settings,
    inferred_map,
    seed,
    split,
):
    rows = []

    for g in graphs:
        gold = set(g.query_gold[0])
        scores = scores_map[(g.id, 0)]

        inferred = (
            inferred_map.get(g.id, set())
            if inferred_map is not None
            else set()
        )

        ranked = candidate_order(
            g, scores, mode, inferred
        )

        scope = set(ranked)

        p_null, p_count = heads[g.id]

        predicted = decode(
            method=method,
            ranked=ranked,
            scores=scores,
            p_null=p_null,
            p_count=p_count,
            threshold=settings["threshold"],
            cap=settings["cap"],
            null_threshold=settings["null_threshold"],
            count_bias=settings["count_bias"],
            gold_count=(
                len(gold)
                if method == "M4" else None
            ),
        )

        rows.append({
            "seed": seed,
            "split": split,
            "mode": mode,
            "method": method,
            "graph_id": g.id,
            "gold_count": len(gold),
            "pred_count": len(predicted),
            "candidate_count": len(ranked),
            "gold_reachable": int(
                gold <= scope
            ),
            "exact": int(
                predicted == gold
            ),
            "tp": len(gold & predicted),
            "fp": len(predicted - gold),
            "fn": len(gold - predicted),
            "null_probability": p_null,
            "count_probability": json.dumps(
                [round(float(p), 6) for p in p_count]
            ),
            "gold_ids": json.dumps(
                sorted(gold)
            ),
            "pred_ids": json.dumps(
                sorted(predicted)
            ),
        })

    return pd.DataFrame(rows)


def summarize(df):
    empty = df[df.gold_count == 0]
    nonempty = df[df.gold_count > 0]
    multi = df[df.gold_count >= 2]
    large = df[df.gold_count >= 3]

    tp = int(df.tp.sum())
    fp = int(df.fp.sum())
    fn = int(df.fn.sum())

    pred_empty = df.pred_count == 0
    true_empty = df.gold_count == 0

    null_tp = int((pred_empty & true_empty).sum())
    null_fp = int((pred_empty & ~true_empty).sum())
    null_fn = int((~pred_empty & true_empty).sum())

    def mean(sub, column):
        return (
            float(sub[column].mean())
            if len(sub)
            else np.nan
        )

    return {
        "exact": mean(df, "exact"),
        "empty_exact": mean(empty, "exact"),
        "nonempty_exact": mean(nonempty, "exact"),
        "multi_exact": mean(multi, "exact"),
        "gold_ge3_exact": mean(large, "exact"),
        "origin_f1": 2*tp/max(
            1, 2*tp+fp+fn
        ),
        "count_mae": float(
            np.abs(
                df.pred_count-df.gold_count
            ).mean()
        ),
        "null_precision": null_tp/max(
            1, null_tp+null_fp
        ),
        "null_recall": null_tp/max(
            1, null_tp+null_fn
        ),
        "over_rate": float(
            (df.pred_count > df.gold_count).mean()
        ),
        "under_rate": float(
            (df.pred_count < df.gold_count).mean()
        ),
        "gold_reachability": mean(
            df, "gold_reachable"
        ),
    }


def validation_objective(stats):
    """
    Explicitly balance empty, nonempty,
    multi-origin and source-level performance.

    Prevent an all-empty predictor from winning
    simply by increasing overall exact.
    """
    values = [
        stats["empty_exact"],
        stats["nonempty_exact"],
        stats["multi_exact"],
    ]

    values = [
        0.0 if not np.isfinite(x) else x
        for x in values
    ]

    return (
        0.25*values[0]
        +0.40*values[1]
        +0.25*values[2]
        +0.10*stats["origin_f1"]
    )


def tune_baseline(graphs, scores, heads, seed):
    best = None

    for threshold in np.linspace(
        0.05, 0.95, 19
    ):
        for cap in (1, 2, 3, 5):
            cfg = {
                "threshold": float(threshold),
                "cap": int(cap),
                "null_threshold": 1.0,
                "count_bias": 0.0,
            }

            frame = evaluate(
                graphs, scores, heads,
                "observed", "M0", cfg,
                None, seed, "val",
            )

            stat = summarize(frame)

            # Keep original E7-V1 selection objective.
            key = (
                stat["nonempty_exact"],
                stat["origin_f1"],
                stat["exact"],
                -cap,
            )

            if best is None or key > best[0]:
                best = (key, cfg)

    return best[1]


def tune_method(
    method,
    graphs,
    scores,
    heads,
    seed,
    baseline_cfg,
):
    if method in ("M0", "M4"):
        return dict(baseline_cfg)

    if method == "M1":
        options = [
            (t, 0.0)
            for t in np.linspace(0.15, 0.9, 16)
        ]

    elif method == "M2":
        options = [
            (1.0, b)
            for b in np.linspace(-1.0, 1.0, 9)
        ]

    else:
        options = [
            (t, b)
            for t in np.linspace(0.15, 0.9, 16)
            for b in np.linspace(-1.0, 1.0, 9)
        ]

    best = None

    for null_threshold, count_bias in options:
        cfg = dict(baseline_cfg)
        cfg["null_threshold"] = float(
            null_threshold
        )
        cfg["count_bias"] = float(count_bias)

        frame = evaluate(
            graphs, scores, heads,
            "observed", method, cfg,
            None, seed, "val",
        )

        stat = summarize(frame)

        score = validation_objective(stat)

        key = (
            score,
            stat["nonempty_exact"],
            stat["origin_f1"],
            -abs(count_bias),
        )

        if best is None or key > best[0]:
            best = (key, cfg, stat)

    return best[1]


def bootstrap(cases, methods, seeds):
    """
    Paired graph-level bootstrap.

    Compare each method with M0 using matched
    graph IDs and seeds, within each graph mode.
    """
    graph_ids = sorted(
        cases.graph_id.unique()
    )

    graph_to_i = {
        g:i for i,g in enumerate(graph_ids)
    }
    seed_to_i = {
        s:i for i,s in enumerate(seeds)
    }

    rng = np.random.default_rng(20261109)

    weights = np.zeros(
        (1501, len(graph_ids))
    )
    weights[0] = 1

    for i in range(1, 1501):
        choices = rng.integers(
            0, len(graph_ids),
            len(graph_ids)
        )
        weights[i] = np.bincount(
            choices,
            minlength=len(graph_ids),
        )

    outcomes = {}

    filters = {
        "exact": lambda d: np.ones(
            len(d), dtype=bool
        ),
        "nonempty_exact": lambda d: (
            d.gold_count.to_numpy() > 0
        ),
        "multi_exact": lambda d: (
            d.gold_count.to_numpy() >= 2
        ),
        "empty_exact": lambda d: (
            d.gold_count.to_numpy() == 0
        ),
        "gold_ge3_exact": lambda d: (
            d.gold_count.to_numpy() >= 3
        ),
    }

    for (mode, method), frame in cases.groupby(
        ["mode", "method"]
    ):
        for metric, filt in filters.items():
            sub = frame.loc[filt(frame)]

            arr = np.zeros(
                (len(seeds), len(graph_ids), 2)
            )

            for r in sub.itertuples(index=False):
                si = seed_to_i[r.seed]
                gi = graph_to_i[r.graph_id]

                arr[si,gi,0] += r.exact
                arr[si,gi,1] += 1

            outcomes[(mode,method,metric)] = arr

    rows = []

    for mode in MODES:
        for method in methods:
            if method == "M0":
                continue

            for metric in filters:
                a = outcomes[(mode,method,metric)]
                b = outcomes[(mode,"M0",metric)]

                aa = np.einsum(
                    "dg,sgk->dsk", weights,a
                )
                bb = np.einsum(
                    "dg,sgk->dsk", weights,b
                )

                ar = np.divide(
                    aa[:,:,0],aa[:,:,1],
                    out=np.full(
                        aa[:,:,0].shape,np.nan
                    ),
                    where=aa[:,:,1]>0,
                )

                br = np.divide(
                    bb[:,:,0],bb[:,:,1],
                    out=np.full(
                        bb[:,:,0].shape,np.nan
                    ),
                    where=bb[:,:,1]>0,
                )

                diff = np.nanmean(
                    ar-br,axis=1
                )

                valid = diff[1:][
                    np.isfinite(diff[1:])
                ]

                low, high = np.quantile(
                    valid,[.025,.975]
                )

                rows.append({
                    "mode":mode,
                    "comparison":method+"_minus_M0",
                    "metric":metric,
                    "delta":float(diff[0]),
                    "ci95_low":float(low),
                    "ci95_high":float(high),
                    "graphs":len(graph_ids),
                })

    return pd.DataFrame(rows)


def run(seeds):
    global COUNTS

    groups = U.load_dataset()
    views = U.build_views(groups)

    validate_views(views)

    # Dynamic cardinality support.
    #
    # Output vocabulary is determined by the
    # observable maximum candidate count, NOT
    # the maximum TEST gold count.
    #
    # This supports 0 through N possible origins.
    max_candidates = max(
        len(g.candidates)
        for split in ("train", "val", "test")
        for g in views[split]
    )

    COUNTS = list(range(max_candidates + 1))

    print(
        "[CARDINALITY] Supported counts:",
        COUNTS[0],
        "through",
        COUNTS[-1],
        flush=True,
    )

    # TF-IDF fitted only on TRAIN.
    fb = U.FeatureBuilder(
        views["train"]
    )

    all_cases=[]
    config_rows=[]
    head_rows=[]

    for seed in seeds:
        log(
            "\n"+"="*75,
            "\nE7-V2 SEED",seed,
            "\n"+"="*75
        )

        model_packages = {}

        for kind in ("linear","nonlinear"):
            log("[TRAIN]",kind,"OOF")

            X,yn,yc = oof_features(
                views["train"],fb,kind,seed
            )

            null,count=fit_heads(
                X,yn,yc,seed
            )

            log("[TRAIN]",kind,"FULL RANKER")

            ranker=fit_origin(
                kind,views["train"],fb,seed
            )

            val_scores=origin_scores(
                views["val"],fb,ranker
            )

            test_scores=origin_scores(
                views["test"],fb,ranker
            )

            val_heads=head_predictions(
                views["val"],
                val_scores,null,count
            )

            test_heads=head_predictions(
                views["test"],
                test_scores,null,count
            )

            model_packages[kind]={
                "val_scores":val_scores,
                "test_scores":test_scores,
                "val_heads":val_heads,
                "test_heads":test_heads,
            }

            log("[TRAIN]",kind,"READY")

        # Preserve the original E7-V1
        # missing-edge model and tuning protocol.
        edge_model,edge_threshold=(
            U.tune_edge_threshold(
                views,fb,seed
            )
        )

        edge_scores=U.edge_scores(
            views["test"],fb,edge_model
        )

        inferred={
            g.id:U.infer_edges(
                g,
                edge_scores[g.id],
                edge_threshold,
            )
            for g in views["test"]
        }

        # The old baseline and M1-M4 share
        # exactly the same linear origin ranker.
        linear=model_packages["linear"]

        baseline_cfg=tune_baseline(
            views["val"],
            linear["val_scores"],
            linear["val_heads"],
            seed,
        )

        configs={}

        for method in METHODS:
            kind=(
                "nonlinear"
                if method=="M5"
                else "linear"
            )

            pkg=model_packages[kind]

            configs[method]=tune_method(
                method,
                views["val"],
                pkg["val_scores"],
                pkg["val_heads"],
                seed,
                baseline_cfg,
            )

            config_rows.append({
                "seed":seed,
                "method":method,
                "ranker":kind,
                **configs[method],
                "edge_threshold":edge_threshold,
            })

        for method in METHODS:
            kind=(
                "nonlinear"
                if method=="M5"
                else "linear"
            )

            pkg=model_packages[kind]

            for mode in MODES:
                inferred_map=(
                    inferred
                    if mode=="augmented"
                    else None
                )

                frame=evaluate(
                    views["test"],
                    pkg["test_scores"],
                    pkg["test_heads"],
                    mode,
                    method,
                    configs[method],
                    inferred_map,
                    seed,
                    "test",
                )

                all_cases.append(frame)

                stat=summarize(frame)

                head_rows.append({
                    "seed":seed,
                    "method":method,
                    "ranker":kind,
                    "mode":mode,
                    **stat,
                })

                log(
                    "[TEST]",
                    method,
                    mode,
                    "exact",round(
                        stat["exact"],4
                    ),
                    "empty",round(
                        stat["empty_exact"],4
                    ),
                    "nonempty",round(
                        stat["nonempty_exact"],4
                    ),
                    "multi",round(
                        stat["multi_exact"],4
                    ),
                    "count_mae",round(
                        stat["count_mae"],4
                    ),
                )

        pd.concat(
            all_cases,ignore_index=True
        ).to_csv(
            OUT/"mug_e7v2_cases.csv",
            index=False,
        )

        pd.DataFrame(head_rows).to_csv(
            OUT/"mug_e7v2_seed_results.csv",
            index=False,
        )

        pd.DataFrame(config_rows).to_csv(
            OUT/"mug_e7v2_val_configs.csv",
            index=False,
        )

        log("[SEED COMPLETE]",seed)

    cases=pd.concat(
        all_cases,ignore_index=True
    )

    results=pd.DataFrame(head_rows)

    summary=(
        results.groupby(
            ["method","mode"],
            as_index=False,
        )
        .agg(
            exact=("exact","mean"),
            empty_exact=("empty_exact","mean"),
            nonempty_exact=(
                "nonempty_exact","mean"
            ),
            multi_exact=("multi_exact","mean"),
            gold_ge3_exact=(
                "gold_ge3_exact","mean"
            ),
            origin_f1=("origin_f1","mean"),
            count_mae=("count_mae","mean"),
            null_precision=(
                "null_precision","mean"
            ),
            null_recall=("null_recall","mean"),
            over_rate=("over_rate","mean"),
            under_rate=("under_rate","mean"),
            gold_reachability=(
                "gold_reachability","mean"
            ),
        )
    )

    summary.to_csv(
        OUT/"mug_e7v2_summary.csv",
        index=False
    )

    bucket_rows=[]

    for (method,mode,seed,gold_n),g in (
        cases.groupby([
            "method","mode","seed","gold_count"
        ])
    ):
        bucket_rows.append({
            "method":method,
            "mode":mode,
            "seed":seed,
            "gold_count":gold_n,
            "graphs":len(g),
            "exact":float(g.exact.mean()),
            "mean_pred_count":float(
                g.pred_count.mean()
            ),
            "count_mae":float(
                abs(g.pred_count-g.gold_count)
                .mean()
            ),
        })

    pd.DataFrame(bucket_rows).to_csv(
        OUT/"mug_e7v2_cardinality_buckets.csv",
        index=False,
    )

    boot=bootstrap(
        cases,METHODS,seeds
    )

    boot.to_csv(
        OUT/"mug_e7v2_bootstrap.csv",
        index=False,
    )

    log("\n========== E7-V2 SUMMARY ==========")
    log(
        summary.to_string(
            index=False,
            float_format=lambda x:f"{x:.5f}"
        )
    )

    log("\n========== E7-V2 BOOTSTRAP ==========")
    log(
        boot[
            boot["mode"]=="observed"
        ].to_string(index=False)
    )

    log(
        "\n[WARNING] M4 is an Oracle diagnostic, "
        "not a deployable model."
    )

    log(
        "[WARNING] Target-level origin union only; "
        "not yet fact-conditioned."
    )

    log(
        "[WARNING] V5 Test has been inspected "
        "in previous experiments."
    )

    log("\n[DONE] E7-V2 completed successfully")


def main():
    global SEEDS
    parser=argparse.ArgumentParser()

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=SEEDS,
    )

    args=parser.parse_args()

    # Bootstrap uses this run's fixed seed list.
    SEEDS=list(args.seeds)

    run(SEEDS)


if __name__=="__main__":
    main()
