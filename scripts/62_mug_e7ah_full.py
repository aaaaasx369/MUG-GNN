#!/usr/bin/env python3
"""E7-AH: controlled error isolation and graph contribution.

Uses saved AG fact/count predictions to freeze E2E decisions.
Re-trains origin and edge models on V6 train split.
Uses validation ONLY for selecting graph-score hyperparameters.
No test gold information is used for prediction or tuning.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RATES = (0.0, 0.25, 0.50, 0.75)
MODES = (
    "temporal",
    "soft_path",
    "degree_norm",
    "corrupted_path",
)

def log(*args):
    print(*args, flush=True)

def module(name, path):
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj

def save(rows, path):
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    log("[SAVED]", path, "rows=", len(df))
    return df

def stable_seed(*values):
    raw = "|".join(map(str, values)).encode()
    return int.from_bytes(
        hashlib.sha256(raw).digest()[:4],
        "little"
    )

def safe_float(x, default=0.0):
    try:
        y = float(x)
        return y if np.isfinite(y) else default
    except (ValueError, TypeError):
        return default

def metric_summary(y, pred):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return dict(tp=tp, fp=fp, fn=fn,
                precision=precision, recall=recall, f1=f1)

def detector_audit(S, AG, views, ag_dir, out, model_id, batch):
    existing = pd.read_csv(
        ag_dir / "ag_semantic_error_cases.csv"
    )
    chosen = json.loads(
        (ag_dir / "ag_detector_selection.json").read_text()
    )
    model_name = chosen["chosen"]
    threshold = float(chosen["threshold"])
    errors = existing[existing.model == model_name].copy()

    save(
        errors[errors.category == "FP"].sort_values(
            ["fact", "graph_id"]
        ),
        out / "ah_detector_false_positives.csv"
    )
    save(
        errors[errors.category == "FN"].sort_values(
            ["fact", "graph_id"]
        ),
        out / "ah_detector_false_negatives.csv"
    )

    fp = errors[errors.category == "FP"]
    revenue = fp[fp.fact == "u_revenue"].copy()
    save(revenue, out / "ah_revenue_fp.csv")

    # Load the same sentence-level NLI, with existing cache.
    nli = AG.nli_matrix(
        S, views, model_id, batch, ag_dir
    )
    baseline = {
        split: AG.baseline_probabilities(
            S, graphs, nli[split]
        )
        for split, graphs in views.items()
    }

    evidence = []
    test_graphs = {
        g.id: g for g in views["test"]
    }

    for r in revenue.itertuples(index=False):
        entries = nli["test"][r.graph_id]["u_revenue"]
        ranked = sorted(
            entries,
            key=lambda e: -safe_float(e["e"])
        )
        for idx, e in enumerate(ranked):
            evidence.append(dict(
                graph_id=r.graph_id,
                rank=idx + 1,
                target_text=test_graphs[r.graph_id].target_text,
                sentence=e["s"],
                entailment=e["e"],
                contradiction=e["c"],
                neutral=e["n"],
                negation_keyword=e["neg"],
                hedge_keyword=e["hedge"],
                selected_fact_probability=r.prob,
            ))
    save(evidence, out / "ah_revenue_fp_evidence.csv")

    # Validation-only class-specific threshold.
    val = views["val"]
    test = views["test"]
    candidates = np.round(
        np.linspace(0.05, 0.99, 95), 4
    )
    thresholds = {}

    for fact in S.FACTS:
        best = None
        for t in candidates:
            truth = [int(fact in g.gold) for g in val]
            preds = [
                int(baseline["val"][g.id][fact] >= t)
                for g in val
            ]
            m = metric_summary(truth, preds)
            key = (
                m["f1"],
                m["recall"],
                -abs(t - threshold),
            )
            if best is None or key > best[0]:
                best = (key, float(t))
        thresholds[fact] = best[1]

    all_rows = []
    graph_rows = []
    for split, graphs in (("val", val), ("test", test)):
        for g in graphs:
            gold_set = set(g.gold)
            pred_fixed = {
                f for f in S.FACTS
                if baseline[split][g.id][f] >= threshold
            }
            pred_cal = {
                f for f in S.FACTS
                if baseline[split][g.id][f] >= thresholds[f]
            }
            graph_rows.append(dict(
                split=split,
                graph_id=g.id,
                gold_k=len(gold_set),
                fixed_exact=int(pred_fixed == gold_set),
                per_fact_exact=int(pred_cal == gold_set),
                fixed_nonempty_pred=int(bool(pred_fixed)),
                calibrated_nonempty_pred=int(bool(pred_cal)),
            ))
            for f in S.FACTS:
                for method, guess in (
                    ("fixed", pred_fixed),
                    ("per_fact_val", pred_cal),
                ):
                    all_rows.append(dict(
                        split=split,
                        method=method,
                        fact=f,
                        graph_id=g.id,
                        gold=int(f in gold_set),
                        pred=int(f in guess),
                        probability=baseline[split][g.id][f],
                    ))
    audit = pd.DataFrame(all_rows)
    save(audit, out / "ah_detector_threshold_cases.csv")
    save(graph_rows, out / "ah_detector_graph_cases.csv")

    metrics = []
    for (split, method, fact), group in audit.groupby(
        ["split", "method", "fact"]
    ):
        metrics.append(dict(
            split=split, method=method, fact=fact,
            threshold=(
                threshold if method == "fixed"
                else thresholds[fact]
            ),
            **metric_summary(group.gold, group.pred)
        ))
    save(metrics, out / "ah_per_fact_threshold_comparison.csv")

    save([dict(fact=f, validation_threshold=t)
          for f, t in thresholds.items()],
         out / "ah_validation_fact_thresholds.csv")

    return chosen

def count_audit(ag_dir, out):
    df = pd.read_csv(ag_dir / "ag_fact_cases.csv")

    # Fix identical instances for both conditional and E2E views.
    df = df[
        (df["mode"] == "temporal")
        & (df["gold_active"] == 1)
    ].copy()

    df["conditional_count_success"] = np.where(
        df.pred_active == 1,
        df.conditional_count_exact,
        np.nan
    )
    df["count_e2e_success"] = (
        (df.pred_active == 1)
        & (df.requested_k == df.gold_k)
    ).astype(int)
    df["detector_success"] = (
        df.pred_active == 1
    ).astype(int)

    save(df, out / "ah_fixed_count_cases.csv")

    rows = []
    for (rate, k), sub in df.groupby(
        ["drop_rate", "gold_k"]
    ):
        eligible = sub[sub.pred_active == 1]
        rows.append(dict(
            drop_rate=rate,
            gold_count=k,
            gold_fact_seed_instances=len(sub),
            detected_instances=len(eligible),
            detector_recall=sub.detector_success.mean(),
            count_given_detected=(
                eligible.conditional_count_success.mean()
                if len(eligible) else np.nan
            ),
            count_e2e_exact=sub.count_e2e_success.mean(),
            mean_requested_count=sub.requested_k.mean(),
            count_bias=sub.requested_k.mean()-k,
        ))
    save(rows, out / "ah_count_fair_summary.csv")

    # Three diagnostic components on the same instances.
    error_rows = []
    for r in df.itertuples(index=False):
        error_rows.append(dict(
            graph_id=r.graph_id,
            fact=r.fact,
            seed=r.seed,
            drop_rate=r.drop_rate,
            gold_k=r.gold_k,
            requested_k=r.requested_k,
            detector_miss=int(r.pred_active == 0),
            count_under=int(
                r.pred_active == 1
                and r.requested_k < r.gold_k
            ),
            count_over=int(
                r.pred_active == 1
                and r.requested_k > r.gold_k
            ),
            count_correct=int(
                r.pred_active == 1
                and r.requested_k == r.gold_k
            ),
        ))
    save(error_rows, out / "ah_count_error_attribution.csv")
    return df

def frozen_ag_predictions(ag_dir):
    df = pd.read_csv(ag_dir / "ag_fact_cases.csv")
    df = df[df["mode"] == "temporal"].copy()
    lookup = {}
    for r in df.itertuples(index=False):
        key = (
            int(r.seed),
            round(float(r.drop_rate), 2),
            str(r.graph_id),
            str(r.fact),
        )
        if key in lookup:
            raise RuntimeError(
                f"Duplicate AG count prediction: {key}"
            )
        lookup[key] = (
            int(r.pred_active),
            int(r.requested_k),
        )
    return lookup

def degree_prior(g):
    nodes = list(g.candidates)
    indegree = {n: 0 for n in nodes}
    for source, dest in g.observed:
        if dest in indegree:
            indegree[dest] += 1
    return {
        n: 1.0 / (1.0 + indegree[n])
        for n in nodes
    }

def priors_for_graph(S, graph, features, edge_model,
                     edge_t, seed, rate):
    edges = S.edge_scores(
        graph, features, edge_model
    )
    path = S.soft_paths(
        graph, edges, edge_t
    )
    nodes = sorted(graph.candidates, key=str)

    path = {
        n: max(0.0, safe_float(path.get(n, 0.0)))
        for n in nodes
    }
    degree = degree_prior(graph)

    # Negative control: permute node-aligned path scores.
    vals = np.array(
        [path[n] for n in nodes], dtype=float
    )
    rng = np.random.default_rng(
        stable_seed(seed, rate, graph.id, "path_null")
    )
    permuted = rng.permutation(vals)
    corrupted = {
        n: float(v)
        for n, v in zip(nodes, permuted)
    }
    return {
        "soft_path": path,
        "degree_norm": degree,
        "corrupted_path": corrupted,
    }

def order_candidates(g, origin_score, prior, alpha,
                     epsilon, mode):
    def value(n):
        p = max(
            0.0, safe_float(origin_score[n])
        )
        if mode == "temporal":
            return p
        q = max(
            0.0, safe_float(prior[n])
        )
        return p * (
            epsilon + (1.0-epsilon)*q
        ) ** alpha

    return sorted(
        g.candidates,
        key=lambda n: (
            -value(n),
            str(g.nodes[n]["time"]),
            str(n),
        )
    )

def tune_graph_params(S, val, features, ranker, edge_model,
                      seed, edge_t, epsilon):
    # Controlled diagnostic:
    # Validation gold facts/counts allowed for parameter selection,
    # but NEVER used for Test K selection.
    grid = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
    stats = {
        mode: {a: [] for a in grid}
        for mode in MODES
    }

    for rate in (0.25, 0.50, 0.75):
        for g in val:
            g.observed = S.dropout(g, rate, seed)
        ranks = S.origin_predict(
            val, features, ranker
        )

        for g in val:
            prior_maps = priors_for_graph(
                S, g, features, edge_model,
                edge_t, seed, rate
            )
            for fact, gold in g.gold.items():
                gold = set(gold)
                if not gold:
                    continue
                k = len(gold)
                rank = ranks[g.id, fact]
                for mode in MODES:
                    prior = (
                        prior_maps.get(mode, {})
                    )
                    for alpha in grid:
                        predicted = set(
                            order_candidates(
                                g, rank, prior, alpha,
                                epsilon, mode
                            )[:k]
                        )
                        stats[mode][alpha].append(
                            int(predicted == gold)
                        )

    selected = {}
    rows = []
    for mode in MODES:
        best = None
        for alpha in grid:
            values = stats[mode][alpha]
            exact = (
                float(np.mean(values))
                if values else 0.0
            )
            rows.append(dict(
                seed=seed, mode=mode,
                alpha=alpha,
                val_oracle_k_origin_exact=exact,
                cases=len(values),
            ))
            # Prefer zero graph weight when tied.
            key = (exact, -alpha)
            if best is None or key > best[0]:
                best = (key, alpha)
        selected[mode] = float(best[1])

    return selected, rows

def evaluate_graph(S, test, ranks, prior_by_graph,
                   frozen, selected, seed, rate,
                   epsilon, out_cases):
    graph_rows = []

    for mode in MODES:
        predictions = {}

        for g in test:
            predicted_facts = {}
            priors = prior_by_graph[g.id].get(mode, {})

            for fact in S.FACTS:
                key = (
                    seed, round(rate, 2),
                    str(g.id), str(fact)
                )
                active, k = frozen.get(key, (0, 0))
                if not active or k <= 0:
                    continue

                order = order_candidates(
                    g, ranks[g.id, fact],
                    priors,
                    selected[mode],
                    epsilon,
                    mode
                )
                selected_origins = set(order[:k])
                if selected_origins:
                    predicted_facts[fact] = selected_origins

                gold = set(g.gold.get(fact, set()))
                out_cases.append(dict(
                    seed=seed,
                    drop_rate=rate,
                    mode=mode,
                    graph_id=g.id,
                    fact=fact,
                    gold_active=int(bool(gold)),
                    selected_k=len(selected_origins),
                    requested_k=k,
                    gold_k=len(gold),
                    gold_origin_exact=int(
                        bool(gold)
                        and selected_origins == gold
                    ),
                    topk_gold_recall=(
                        len(selected_origins & gold)/len(gold)
                        if gold else np.nan
                    ),
                ))
            predictions[g.id] = predicted_facts

            gold_map = {
                f: set(o)
                for f, o in g.gold.items() if o
            }
            pred_map = {
                f: set(o)
                for f, o in predicted_facts.items() if o
            }
            graph_rows.append(dict(
                graph_id=g.id,
                seed=seed,
                drop_rate=rate,
                mode=mode,
                graph_exact=int(gold_map == pred_map),
                nonempty=int(bool(gold_map)),
            ))
    return graph_rows

def paired_bootstrap(df, first, second, rate,
                     repetitions, seed):
    filtered = df[df.drop_rate == rate]
    a = filtered[
        filtered["mode"] == first
    ].set_index(["graph_id", "seed"]).graph_exact
    b = filtered[
        filtered["mode"] == second
    ].set_index(["graph_id", "seed"]).graph_exact

    delta = (a-b).unstack("seed")
    if delta.empty or delta.isna().any().any():
        raise RuntimeError(
            "Bootstrap requires complete paired graph-seed data"
        )
    arr = delta.to_numpy(dtype=float)
    rng = np.random.default_rng(
        stable_seed(seed, rate, first, second)
    )
    draws = []
    for _ in range(repetitions):
        ids = rng.integers(0, len(arr), size=len(arr))
        draws.append(float(arr[ids].mean()))
    low, high = np.percentile(draws, [2.5, 97.5])
    return dict(
        drop_rate=rate,
        comparison=f"{first}_minus_{second}",
        delta=float(arr.mean()),
        ci95_low=float(low),
        ci95_high=float(high),
        graph_clusters=len(arr),
        seeds=arr.shape[1],
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",
        default="results/mug_e7aabc/data")
    ap.add_argument("--ag-dir",
        default="results/mug_e7ag")
    ap.add_argument("--out",
        default="results/mug_e7ah")
    ap.add_argument("--seeds", nargs="+", type=int,
                    default=[11,22,33])
    ap.add_argument("--nli-model",
        default="cross-encoder/nli-distilroberta-base")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--epsilon", type=float, default=0.1)
    ap.add_argument("--edge-t", type=float, default=0.85)
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ag_dir = Path(args.ag_dir)

    S = module(
        "e7ah_v6",
        ROOT/"scripts/55_mug_e7aabc_full.py"
    )
    AF = module(
        "e7ah_af",
        ROOT/"scripts/59_mug_e7af_fixed.py"
    )
    AG = module(
        "e7ah_ag",
        ROOT/"scripts/61_mug_e7ag_full.py"
    )

    views = AF.load_graphs(
        S, Path(args.data_dir)
    )
    train, val, test = (
        views[x] for x in ("train","val","test")
    )

    log("[DATA]", {
        name: len(graphs)
        for name, graphs in views.items()
    })

    detector_choice = detector_audit(
        S, AG, views, ag_dir, out,
        args.nli_model, args.batch
    )
    log("[DETECTOR]", detector_choice)

    count_audit(ag_dir, out)

    if args.audit_only:
        log("[DONE] E7-AH audit only")
        return

    frozen = frozen_ag_predictions(ag_dir)
    config_rows = []
    tuning_rows = []
    graph_rows = []
    origin_rows = []

    for seed in args.seeds:
        log("[SEED START]", seed)

        for g in train + val:
            g.observed = S.dropout(
                g, 0.35, seed
            )

        features = S.TextFeatures(train)
        ranker = S.origin_train(
            train, features, seed
        )
        edge_model = S.edge_train(
            train, features, seed
        )

        selected, tuning = tune_graph_params(
            S, val, features, ranker,
            edge_model, seed,
            args.edge_t, args.epsilon
        )
        tuning_rows.extend(tuning)
        log("[SELECTED GRAPH WEIGHTS]", seed, selected)

        for mode in MODES:
            config_rows.append(dict(
                seed=seed,
                mode=mode,
                alpha=selected[mode],
                epsilon=args.epsilon,
                edge_t=args.edge_t,
                candidate_policy="all_temporal",
                count_policy="frozen_AG_test_predictions",
            ))

        for rate in RATES:
            for g in test:
                g.observed = S.dropout(
                    g, rate, seed
                )

            ranks = S.origin_predict(
                test, features, ranker
            )
            priors = {
                g.id: priors_for_graph(
                    S, g, features,
                    edge_model, args.edge_t,
                    seed, rate
                )
                for g in test
            }

            cases = evaluate_graph(
                S, test, ranks, priors,
                frozen, selected, seed,
                rate, args.epsilon,
                origin_rows
            )
            graph_rows.extend(cases)

            frame = pd.DataFrame(cases)
            results = frame.groupby("mode").graph_exact.mean()
            log("[EVAL]", "seed=", seed,
                "rate=", rate, results.to_dict())

        save(config_rows, out/"ah_graph_configs.csv")
        save(tuning_rows, out/"ah_validation_graph_tuning.csv")
        save(graph_rows, out/"ah_graph_cases.csv")
        save(origin_rows, out/"ah_origin_cases.csv")
        log("[SEED COMPLETE]", seed)

    graphs = pd.DataFrame(graph_rows)
    summary = graphs.groupby(
        ["drop_rate","mode"], as_index=False
    ).agg(
        graph_exact=("graph_exact","mean"),
        graph_seed_instances=("graph_id","size")
    )

    nonempty = graphs[graphs.nonempty == 1].groupby(
        ["drop_rate","mode"], as_index=False
    ).agg(
        nonempty_graph_exact=("graph_exact","mean")
    )
    summary = summary.merge(
        nonempty, on=["drop_rate","mode"],
        how="left"
    )
    save(summary, out/"ah_graph_summary.csv")

    contrasts = []
    for rate in RATES:
        for first, second in [
            ("soft_path","temporal"),
            ("soft_path","corrupted_path"),
            ("degree_norm","temporal"),
            ("corrupted_path","temporal"),
            ("soft_path","degree_norm"),
        ]:
            contrasts.append(
                paired_bootstrap(
                    graphs, first, second, rate,
                    args.bootstrap, 20261109
                )
            )
    save(contrasts, out/"ah_graph_bootstrap.csv")

    # A controlled rank-only analysis:
    # compares selected top-K against the same gold origins.
    origins = pd.DataFrame(origin_rows)
    positive = origins[
        origins.gold_active == 1
    ]
    origin_summary = positive.groupby(
        ["drop_rate","mode"], as_index=False
    ).agg(
        gold_origin_exact=("gold_origin_exact","mean"),
        topk_gold_recall=("topk_gold_recall","mean"),
        evaluated_positive_predictions=("fact","size")
    )
    save(origin_summary, out/"ah_origin_summary.csv")

    log("[DONE] E7-AH completed")


if __name__ == "__main__":
    main()
