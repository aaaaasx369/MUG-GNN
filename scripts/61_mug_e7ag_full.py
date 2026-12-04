#!/usr/bin/env python3
"""E7-AG: Semantic Repair, Count Attribution, Candidate Recall,
Adaptive Graph Reasoning and Paired Evaluation.

Validation-only model/threshold selection.
Test labels are used only for reporting and oracle diagnostics.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]

NEG = re.compile(
    r"\b(?:not|never|no|denies|denied|deny|rejects|"
    r"rejected|disputes|disputed|false|untrue|without|"
    r"cannot|can't|didn't|doesn't|isn't|wasn't)\b",
    re.I,
)
HEDGE = re.compile(
    r"\b(?:may|might|could|possibly|perhaps|allegedly|"
    r"uncertain|unconfirmed|speculat(?:e|ion|ive)|"
    r"rumou?r|questioned|suggests?)\b",
    re.I,
)
SENT = re.compile(r"(?<=[.!?])\s+")

MODES = ("observed", "hard", "soft", "temporal", "adaptive")
RATES = (0.0, 0.25, 0.50, 0.75)


def say(*args):
    print(*args, flush=True)


def load_module(name, path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required project script missing: {path}"
        )
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sentences(text):
    return [
        x.strip()
        for x in SENT.split(str(text))
        if x.strip()
    ]


def nli_label_order(model):
    raw = model.model.config.id2label
    mapping = {}

    for k, v in raw.items():
        for label in ("contradiction", "entailment", "neutral"):
            if label in str(v).lower():
                mapping[label] = int(k)

    if len(mapping) != 3:
        raise RuntimeError(
            f"Cannot verify NLI label order: {raw}"
        )
    return mapping


def softmax(a):
    z = a - a.max(axis=1, keepdims=True)
    z = np.exp(z)
    return z / z.sum(axis=1, keepdims=True)


def nli_matrix(S, views, model_id, batch, cache_dir):
    from sentence_transformers import CrossEncoder

    signature = hashlib.sha256(
        json.dumps(
            {
                "model": model_id,
                "graphs": [
                    (sp, g.id, g.target_text)
                    for sp, gs in views.items()
                    for g in gs
                ],
                "hypotheses": [
                    (f, S.FACTS[f][1])
                    for f in S.FACTS
                ],
                "version": "e7ag-v2",
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:18]

    cache_path = cache_dir / f"nli_{signature}.json"

    if cache_path.exists():
        say("[NLI CACHE]", cache_path)
        return json.loads(cache_path.read_text())

    say("[NLI] Loading model:", model_id)

    model = CrossEncoder(model_id)
    order = nli_label_order(model)

    say("[NLI LABEL ORDER]", model.model.config.id2label)

    pairs = []
    meta = []

    for split, graphs in views.items():
        for g in graphs:
            for fact in S.FACTS:
                hypo = S.FACTS[fact][1]

                for sentence in sentences(g.target_text):
                    pairs.append((sentence, hypo))
                    meta.append(
                        (split, g.id, fact, sentence)
                    )

    raw = np.asarray(
        model.predict(
            pairs,
            batch_size=batch,
            show_progress_bar=False,
        ),
        dtype=float,
    )

    if raw.shape != (len(meta), 3):
        raise RuntimeError(
            f"Unexpected NLI output shape: {raw.shape}"
        )

    probs = softmax(raw)
    result = {split: {} for split in views}

    for (split, gid, fact, sentence), prob in zip(
        meta, probs
    ):
        result[split].setdefault(gid, {}).setdefault(
            fact, []
        ).append(
            {
                "s": sentence,
                "e": float(prob[order["entailment"]]),
                "c": float(prob[order["contradiction"]]),
                "n": float(prob[order["neutral"]]),
                "neg": int(bool(NEG.search(sentence))),
                "hedge": int(bool(HEDGE.search(sentence))),
            }
        )

    cache_path.write_text(
        json.dumps(result, ensure_ascii=False)
    )

    say("[NLI CACHED]", cache_path)
    return result


def semantic_features(rows):
    if not rows:
        return np.zeros(16, dtype=float)

    e = np.array([x["e"] for x in rows])
    c = np.array([x["c"] for x in rows])
    n = np.array([x["n"] for x in rows])
    neg = np.array([x["neg"] for x in rows])
    hedge = np.array([x["hedge"] for x in rows])

    clean = (neg == 0) & (hedge == 0)
    no_neg = neg == 0

    return np.array(
        [
            e.max(),
            e.mean(),
            e.min(),
            c.max(),
            c.mean(),
            n.max(),
            e[clean].max() if clean.any() else 0.0,
            e[no_neg].max() if no_neg.any() else 0.0,
            c[clean].max() if clean.any() else 0.0,
            float(neg.any()),
            float(hedge.any()),
            float(len(rows)),
            float(clean.sum()),
            float(np.sum(e >= 0.5)),
            float(np.sum(e[clean] >= 0.5)),
            float(np.max(e - c)),
        ],
        dtype=float,
    )


def baseline_probabilities(S, graphs, nli):
    result = {}

    for g in graphs:
        result[g.id] = {}

        for fact in S.FACTS:
            scores = [
                row["e"]
                for row in nli[g.id][fact]
                if not row["neg"]
            ]
            result[g.id][fact] = float(
                max(scores, default=0.0)
            )

    return result


def train_semantic_calibrator(S, train, nli, seed=11):
    X = []
    y = []

    for g in train:
        for fact in S.FACTS:
            X.append(semantic_features(nli[g.id][fact]))
            y.append(int(fact in g.gold))

    model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=1500,
        random_state=seed,
    )
    model.fit(np.asarray(X), np.asarray(y))
    return model


def calibrated_probabilities(S, graphs, nli, model):
    result = {}

    for g in graphs:
        result[g.id] = {}

        for fact in S.FACTS:
            x = semantic_features(
                nli[g.id][fact]
            )[None, :]
            result[g.id][fact] = float(
                model.predict_proba(x)[0, 1]
            )

    return result


def detector_metrics(S, graphs, probs, threshold):
    y = np.array(
        [
            [int(f in g.gold) for f in S.FACTS]
            for g in graphs
        ]
    )
    pred = np.array(
        [
            [
                int(probs[g.id][f] >= threshold)
                for f in S.FACTS
            ]
            for g in graphs
        ]
    )

    nonempty = y.sum(axis=1) > 0
    exact = np.all(y == pred, axis=1)

    per_fact = []

    for j, fact in enumerate(S.FACTS):
        precision, recall, f1, _ = (
            precision_recall_fscore_support(
                y[:, j],
                pred[:, j],
                average="binary",
                zero_division=0,
            )
        )

        per_fact.append(
            {
                "fact": fact,
                "positives": int(y[:, j].sum()),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "fp": int(
                    ((pred[:, j] == 1) & (y[:, j] == 0)).sum()
                ),
                "fn": int(
                    ((pred[:, j] == 0) & (y[:, j] == 1)).sum()
                ),
            }
        )

    metrics = {
        "fact_f1": float(
            f1_score(
                y.ravel(),
                pred.ravel(),
                zero_division=0,
            )
        ),
        "fact_set_exact": float(exact.mean()),
        "nonempty_fact_set_exact": (
            float(exact[nonempty].mean())
            if nonempty.any() else float("nan")
        ),
        "null_graph_exact": (
            float(exact[~nonempty].mean())
            if (~nonempty).any() else float("nan")
        ),
        "graph_count": len(graphs),
    }
    return metrics, per_fact


def tune_threshold(S, graphs, probabilities):
    best = None

    for threshold in np.round(
        np.linspace(0.05, 0.95, 19), 5
    ):
        metrics, _ = detector_metrics(
            S, graphs, probabilities, float(threshold)
        )

        key = (
            metrics["nonempty_fact_set_exact"],
            metrics["fact_set_exact"],
            metrics["fact_f1"],
            -abs(threshold - 0.5),
        )

        if best is None or key > best[0]:
            best = (key, float(threshold))

    return best[1]


def semantic_errors(
    S, graphs, probabilities, threshold, nli, model_name
):
    rows = []

    for g in graphs:
        gold = set(g.gold)

        for fact in S.FACTS:
            pred = int(
                probabilities[g.id][fact] >= threshold
            )
            target = int(fact in gold)

            if pred == 1 and target == 1:
                category = "TP"
            elif pred == 0 and target == 0:
                category = "TN"
            elif pred == 1:
                category = "FP"
            else:
                category = "FN"

            evidence = nli[g.id][fact]

            rows.append(
                {
                    "model": model_name,
                    "graph_id": g.id,
                    "fact": fact,
                    "gold": target,
                    "pred": pred,
                    "prob": probabilities[g.id][fact],
                    "category": category,
                    "negation_present": int(
                        any(x["neg"] for x in evidence)
                    ),
                    "hedge_present": int(
                        any(x["hedge"] for x in evidence)
                    ),
                    "multi_fact": int(len(gold) >= 2),
                    "target_text": g.target_text,
                }
            )

    return rows


def write_csv(data, path):
    pd.DataFrame(data).to_csv(path, index=False)
    say("[SAVED]", path)


def minimal_pair_audit(
    S, thresholds, calibrator, model_id,
    batch, data_dir, out
):
    path = data_dir.parent / "aa_minimal_pairs.csv"

    if not path.exists():
        say("[MINIMAL PAIRS] Not found:", path)
        return

    df = pd.read_csv(path)

    required = {
        "pair_id", "fact", "gold_positive", "text"
    }

    if not required.issubset(df.columns):
        say(
            "[MINIMAL PAIRS] Missing columns:",
            required - set(df.columns)
        )
        return

    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_id)
    order = nli_label_order(model)

    pairs = [
        (str(r.text), S.FACTS[r.fact][1])
        for r in df.itertuples(index=False)
    ]

    raw = np.asarray(
        model.predict(
            pairs,
            batch_size=batch,
            show_progress_bar=False,
        ),
        dtype=float,
    )
    probs = softmax(raw)
    rows = []

    for r, p in zip(df.itertuples(index=False), probs):
        entry = {
            "s": str(r.text),
            "e": float(p[order["entailment"]]),
            "c": float(p[order["contradiction"]]),
            "n": float(p[order["neutral"]]),
            "neg": int(bool(NEG.search(str(r.text)))),
            "hedge": int(bool(HEDGE.search(str(r.text)))),
        }

        baseline = (
            0.0 if entry["neg"] else entry["e"]
        )

        calibrated = float(
            calibrator.predict_proba(
                semantic_features([entry])[None, :]
            )[0, 1]
        )

        scores = {
            "nli_scoped": baseline,
            "nli_graph_calibrated": calibrated,
        }

        for name, score in scores.items():
            prediction = int(
                score >= thresholds[name]
            )

            rows.append(
                {
                    "model": name,
                    "pair_id": r.pair_id,
                    "fact": r.fact,
                    "text": r.text,
                    "gold": int(r.gold_positive),
                    "probability": score,
                    "pred": prediction,
                    "negation_present": entry["neg"],
                    "hedge_present": entry["hedge"],
                }
            )

    cases = pd.DataFrame(rows)
    cases["correct"] = (
        cases.gold == cases.pred
    ).astype(int)

    cases["both_correct"] = (
        cases.groupby(["model", "pair_id"])
        .correct.transform("min")
    )

    write_csv(
        cases,
        out / "ag_minimal_pair_cases.csv"
    )

    summary = (
        cases.groupby("model", as_index=False)
        .agg(
            sentence_accuracy=("correct", "mean"),
            pair_accuracy=("both_correct", "mean"),
            evaluated_sentences=("correct", "size"),
            unique_pairs=("pair_id", "nunique"),
        )
    )

    write_csv(
        summary,
        out / "ag_minimal_pair_summary.csv"
    )


def graph_scopes(S, graph, edge_scores, edge_t):
    observed = (
        set(graph.ancestors(graph.observed))
        & set(graph.candidates)
    )

    hard_edges = (
        graph.observed
        | S.inferred_edges(edge_scores, edge_t)
    )

    hard = (
        set(graph.ancestors(hard_edges))
        & set(graph.candidates)
    )

    paths = S.soft_paths(
        graph, edge_scores, edge_t
    )

    soft = {
        n for n in graph.candidates
        if paths.get(n, 0.0) > 0
    }

    return {
        "observed": observed,
        "hard": hard,
        "soft": soft,
        "temporal": set(graph.candidates),
    }, paths


def candidate_order(graph, rank):
    return sorted(
        graph.candidates,
        key=lambda n: (
            -float(rank[n]),
            graph.nodes[n]["time"],
            str(n),
        ),
    )


def adaptive_candidates(
    graph, scopes, ranked, k, budget
):
    scope = set(scopes["soft"])
    outside = [
        n for n in ranked
        if n not in scope
    ]

    need = max(0, k - len(scope))

    scope.update(
        outside[:max(need, budget)]
    )

    return scope


def select_origins(
    graph, rank, scope, paths,
    k, mode, alpha, epsilon
):
    if not scope or k <= 0:
        return set()

    def value(node):
        base = float(rank[node])

        if mode in ("soft", "adaptive"):
            prior = (
                epsilon
                + (1.0 - epsilon)
                * float(paths.get(node, 0.0))
            )
            return (
                base
                * max(prior, 1e-8) ** alpha
            )

        return base

    ranked = sorted(
        scope,
        key=lambda n: (
            -value(n),
            graph.nodes[n]["time"],
            str(n),
        ),
    )

    return set(ranked[:k])


def decode(
    S, AF, graphs, detector, ranks,
    count_head, edge_model, features,
    config, seed, rate, mode,
    oracle_facts=False, oracle_count=False
):
    outputs = {}
    details = []

    for graph in graphs:
        graph.observed = S.dropout(
            graph, rate, seed
        )

        edge_scores = S.edge_scores(
            graph, features, edge_model
        )

        scopes, paths = graph_scopes(
            S, graph, edge_scores,
            config["edge_t"]
        )

        result = {}

        for fact in S.FACTS:
            gold_set = set(
                graph.gold.get(fact, set())
            )

            detected = (
                fact in graph.gold
                if oracle_facts
                else detector[graph.id][fact]
                >= config["fact_t"]
            )

            rank = ranks[graph.id, fact]

            count_probs = AF.count_prob(
                S,
                graph,
                fact,
                rank,
                detector[graph.id][fact],
                count_head,
            )

            if detected:
                k = (
                    len(gold_set)
                    if oracle_count
                    else AF.choose_count(
                        count_probs,
                        config["bias"],
                    )
                )
            else:
                k = 0

            ranked = candidate_order(
                graph, rank
            )

            if mode == "adaptive":
                scope = adaptive_candidates(
                    graph,
                    scopes,
                    ranked,
                    k,
                    config["budget"],
                )
            else:
                scope = scopes[mode]

            selected = (
                select_origins(
                    graph, rank, scope,
                    paths, k, mode,
                    config["alpha"],
                    config["epsilon"],
                )
                if detected else set()
            )

            if selected:
                result[fact] = selected

            if gold_set or detected:
                conditional_exact = (
                    int(k == len(gold_set))
                    if gold_set and detected
                    else np.nan
                )

                details.append(
                    {
                        "graph_id": graph.id,
                        "seed": seed,
                        "drop_rate": rate,
                        "mode": mode,
                        "fact": fact,
                        "gold_active": int(
                            bool(gold_set)
                        ),
                        "pred_active": int(
                            detected
                        ),
                        "gold_k": len(gold_set),
                        "requested_k": k,
                        "pred_k": len(selected),
                        "conditional_count_exact":
                            conditional_exact,
                        "e2e_count_exact": (
                            int(
                                len(selected) == len(gold_set)
                                and detected
                            )
                            if gold_set
                            else int(not detected)
                        ),
                        "origin_exact": int(
                            selected == gold_set
                        ),
                        "eligible_gold_recall": (
                            len(gold_set & scope)
                            / len(gold_set)
                            if gold_set else np.nan
                        ),
                        "eligible_gold_full": (
                            int(gold_set <= scope)
                            if gold_set else np.nan
                        ),
                        "candidate_count":
                            len(scope),
                        "temporal_candidates":
                            len(scopes["temporal"]),
                        "scope_equal_temporal":
                            int(
                                scope
                                == scopes["temporal"]
                            ),
                        "detector_missed": int(
                            bool(gold_set)
                            and not detected
                        ),
                    }
                )

        outputs[graph.id] = result

    return outputs, details


def graph_metrics(S, graphs, predictions):
    stats, _ = S.evaluate(
        graphs, predictions
    )

    cases = []

    for graph in graphs:
        gold = {
            f: set(nodes)
            for f, nodes in graph.gold.items()
            if nodes
        }

        pred = {
            f: set(nodes)
            for f, nodes in
            predictions[graph.id].items()
            if nodes
        }

        cases.append(
            {
                "graph_id": graph.id,
                "graph_exact": int(
                    gold == pred
                ),
                "gold_fact_count": len(gold),
                "pred_fact_count": len(pred),
            }
        )

    return stats, cases


def tune_adaptive(
    S, AF, val, detector, count_head,
    ranker, edge_model, features,
    bias, edge_t, threshold, seed
):
    best = None

    for budget in (0, 1, 2, 4):
        for alpha in (0.0, 0.5, 1.0):
            config = {
                "fact_t": threshold,
                "bias": bias,
                "edge_t": edge_t,
                "budget": budget,
                "alpha": alpha,
                "epsilon": 0.1,
            }

            scores = []

            for rate in (0.25, 0.50, 0.75):
                for graph in val:
                    graph.observed = S.dropout(
                        graph, rate, seed
                    )

                ranks = S.origin_predict(
                    val, features, ranker
                )

                pred, _ = decode(
                    S, AF, val, detector,
                    ranks, count_head,
                    edge_model, features,
                    config, seed, rate,
                    "adaptive",
                )

                stat, _ = graph_metrics(
                    S, val, pred
                )

                scores.append(stat)

            key = (
                float(np.mean([
                    x["nonempty_exact"]
                    for x in scores
                ])),
                float(np.mean([
                    x["origin_f1"]
                    for x in scores
                ])),
                -budget,
                -alpha,
            )

            if best is None or key > best[0]:
                best = (key, config)

    return best[1]


def paired_bootstrap(
    graph_df, first, second,
    rate, reps, seed=20261109
):
    part = graph_df[
        graph_df.drop_rate == rate
    ]

    index = ["graph_id", "seed"]

    a = (
        part[part["mode"] == first]
        .set_index(index)
        .graph_exact
    )

    b = (
        part[part["mode"] == second]
        .set_index(index)
        .graph_exact
    )

    matrix = (a - b).unstack("seed")

    if matrix.isna().any().any():
        raise RuntimeError(
            "Unpaired graph-seed results"
        )

    arr = matrix.to_numpy()
    rng = np.random.default_rng(
        seed + int(rate * 100)
    )

    means = []

    for _ in range(reps):
        indices = rng.integers(
            0, len(arr), len(arr)
        )
        means.append(
            float(arr[indices].mean())
        )

    return {
        "drop_rate": rate,
        "comparison":
            f"{first}_minus_{second}",
        "delta": float(arr.mean()),
        "ci95_low":
            float(np.percentile(means, 2.5)),
        "ci95_high":
            float(np.percentile(means, 97.5)),
        "graphs": len(arr),
        "seeds": arr.shape[1],
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        default="results/mug_e7aabc/data",
    )
    parser.add_argument(
        "--out",
        default="results/mug_e7ag",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[11, 22, 33],
    )
    parser.add_argument(
        "--nli-model",
        default="cross-encoder/nli-distilroberta-base",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
    )

    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    S = load_module(
        "e7ag_v6",
        ROOT / "scripts/55_mug_e7aabc_full.py",
    )

    AF = load_module(
        "e7ag_af",
        ROOT / "scripts/59_mug_e7af_fixed.py",
    )

    views = AF.load_graphs(
        S, Path(args.data_dir)
    )

    train = views["train"]
    val = views["val"]
    test = views["test"]

    nli = nli_matrix(
        S,
        views,
        args.nli_model,
        args.batch,
        out,
    )

    baseline = {
        split: baseline_probabilities(
            S, graphs, nli[split]
        )
        for split, graphs in views.items()
    }

    calibrator = train_semantic_calibrator(
        S, train, nli["train"]
    )

    repaired = {
        split: calibrated_probabilities(
            S,
            graphs,
            nli[split],
            calibrator,
        )
        for split, graphs in views.items()
    }

    models = {
        "nli_scoped": baseline,
        "nli_graph_calibrated": repaired,
    }

    detector_rows = []
    fact_rows = []
    error_rows = []
    thresholds = {}

    for name, probabilities in models.items():
        threshold = tune_threshold(
            S,
            val,
            probabilities["val"],
        )
        thresholds[name] = threshold

        for split, graphs in [
            ("val", val),
            ("test", test),
        ]:
            metrics, per_fact = detector_metrics(
                S,
                graphs,
                probabilities[split],
                threshold,
            )

            detector_rows.append(
                {
                    "model": name,
                    "split": split,
                    "threshold": threshold,
                    **metrics,
                }
            )

            for row in per_fact:
                fact_rows.append(
                    {
                        "model": name,
                        "split": split,
                        **row,
                    }
                )

            if split == "test":
                error_rows.extend(
                    semantic_errors(
                        S,
                        graphs,
                        probabilities[split],
                        threshold,
                        nli[split],
                        name,
                    )
                )

    write_csv(
        detector_rows,
        out / "ag_detector_summary.csv",
    )

    write_csv(
        fact_rows,
        out / "ag_detector_per_fact.csv",
    )

    write_csv(
        error_rows,
        out / "ag_semantic_error_cases.csv",
    )

    minimal_pair_audit(
        S,
        thresholds,
        calibrator,
        args.nli_model,
        args.batch,
        Path(args.data_dir),
        out,
    )

    # Model selection uses Validation only.
    def validation_key(name):
        row = next(
            x for x in detector_rows
            if x["model"] == name
            and x["split"] == "val"
        )
        return (
            row["nonempty_fact_set_exact"],
            row["fact_set_exact"],
            row["fact_f1"],
        )

    chosen = max(
        models,
        key=validation_key,
    )

    threshold = thresholds[chosen]
    detector = models[chosen]

    selection = {
        "chosen": chosen,
        "threshold": threshold,
        "selection_split": "val",
        "test_labels_used_for_selection": False,
        "nli_model": args.nli_model,
    }

    (
        out / "ag_detector_selection.json"
    ).write_text(json.dumps(selection, indent=2))

    say("[AG DETECTOR]", selection)

    errors_df = pd.DataFrame(error_rows)

    breakdown = (
        errors_df.groupby(
            [
                "model",
                "category",
                "negation_present",
                "hedge_present",
                "multi_fact",
            ],
            as_index=False,
        )
        .size()
        .rename(
            columns={"size": "instances"}
        )
    )

    write_csv(
        breakdown,
        out / "ag_semantic_error_breakdown.csv",
    )

    if args.audit_only:
        say("[DONE] E7-AG semantic audit only")
        return

    configs = []
    metrics = []
    graph_cases = []
    origin_cases = []
    oracle_rows = []

    for seed in args.seeds:
        say("[SEED]", seed)

        for graph in train + val:
            graph.observed = S.dropout(
                graph, 0.35, seed
            )

        features = S.TextFeatures(train)

        count_head, count_distribution = (
            AF.oof_count(S, train, seed)
        )

        for graph in train + val:
            graph.observed = S.dropout(
                graph, 0.35, seed
            )

        ranker = S.origin_train(
            train, features, seed
        )

        val_ranks = S.origin_predict(
            val, features, ranker
        )

        edge_model = S.edge_train(
            train, features, seed
        )

        edge_t = max(
            (0.4, 0.55, 0.7, 0.85),
            key=lambda t: S.edge_measure(
                val, features, edge_model, t
            ),
        )

        bias, count_validation = (
            AF.balanced_count_tune(
                S,
                val,
                detector["val"],
                val_ranks,
                count_head,
                threshold,
            )
        )

        config = tune_adaptive(
            S,
            AF,
            val,
            detector["val"],
            count_head,
            ranker,
            edge_model,
            features,
            bias,
            edge_t,
            threshold,
            seed,
        )

        configs.append(
            {
                "seed": seed,
                "detector": chosen,
                **config,
                "validation_count_balanced":
                    count_validation["balanced_accuracy"],
                "count_train_distribution":
                    json.dumps(count_distribution),
            }
        )

        say("[CONFIG]", configs[-1])

        for rate in RATES:
            for graph in test:
                graph.observed = S.dropout(
                    graph, rate, seed
                )

            ranks = S.origin_predict(
                test, features, ranker
            )

            for mode in MODES:
                predictions, details = decode(
                    S,
                    AF,
                    test,
                    detector["test"],
                    ranks,
                    count_head,
                    edge_model,
                    features,
                    config,
                    seed,
                    rate,
                    mode,
                )

                stat, cases = graph_metrics(
                    S, test, predictions
                )

                metrics.append(
                    {
                        "seed": seed,
                        "drop_rate": rate,
                        "mode": mode,
                        **stat,
                    }
                )

                graph_cases.extend(
                    {
                        "seed": seed,
                        "drop_rate": rate,
                        "mode": mode,
                        **case,
                    }
                    for case in cases
                )

                origin_cases.extend(details)

                say(
                    "[EVAL]",
                    f"seed={seed}",
                    f"drop={rate:.2f}",
                    f"mode={mode}",
                    f"exact={stat['graph_exact']:.5f}",
                    f"origin_f1={stat['origin_f1']:.5f}",
                )

            # Diagnostics only. Never participate in
            # model selection or actual performance.
            for label, oracle_facts, oracle_count in [
                ("gold_facts", True, False),
                ("gold_facts_and_count", True, True),
            ]:
                predictions, _ = decode(
                    S,
                    AF,
                    test,
                    detector["test"],
                    ranks,
                    count_head,
                    edge_model,
                    features,
                    config,
                    seed,
                    rate,
                    "temporal",
                    oracle_facts,
                    oracle_count,
                )

                stat, _ = graph_metrics(
                    S, test, predictions
                )

                oracle_rows.append(
                    {
                        "seed": seed,
                        "drop_rate": rate,
                        "diagnostic": label,
                        **stat,
                    }
                )

        # Checkpoint after each seed.
        write_csv(
            configs,
            out / "ag_configs.csv",
        )
        write_csv(
            metrics,
            out / "ag_seed_metrics.csv",
        )
        write_csv(
            graph_cases,
            out / "ag_graph_cases.csv",
        )
        write_csv(
            origin_cases,
            out / "ag_fact_cases.csv",
        )
        write_csv(
            oracle_rows,
            out / "ag_oracle_diagnostics.csv",
        )

        say("[SEED COMPLETE]", seed)

    graph_df = pd.DataFrame(graph_cases)
    fact_df = pd.DataFrame(origin_cases)

    summary = (
        pd.DataFrame(metrics)
        .groupby(
            ["drop_rate", "mode"],
            as_index=False,
        )
        .mean(numeric_only=True)
        .drop(columns=["seed"], errors="ignore")
    )

    write_csv(
        summary,
        out / "ag_summary.csv",
    )

    # Both conditional and end-to-end count.
    # Positive gold facts missed by the detector
    # remain in the end-to-end denominator.
    gold = fact_df[
        fact_df.gold_active == 1
    ].copy()

    gold["conditional_eligible"] = (
        gold.pred_active.astype(bool)
    )

    count_all = (
        gold.groupby(
            ["drop_rate", "mode", "gold_k"],
            as_index=False,
        )
        .agg(
            gold_fact_instances=("fact", "size"),
            detector_recall=(
                "conditional_eligible", "mean"
            ),
            end_to_end_count_exact=(
                "e2e_count_exact", "mean"
            ),
            gold_candidate_coverage=(
                "eligible_gold_full", "mean"
            ),
            mean_candidate_recall=(
                "eligible_gold_recall", "mean"
            ),
        )
    )

    count_conditional = (
        gold[gold.conditional_eligible]
        .groupby(
            ["drop_rate", "mode", "gold_k"],
            as_index=False,
        )
        .agg(
            conditional_instances=("fact", "size"),
            conditional_count_exact=(
                "conditional_count_exact", "mean"
            ),
        )
    )

    count_summary = count_all.merge(
        count_conditional,
        on=["drop_rate", "mode", "gold_k"],
        how="left",
    )

    write_csv(
        count_summary,
        out / "ag_count_and_reachability.csv",
    )

    scope_summary = (
        fact_df.groupby(
            ["drop_rate", "mode"],
            as_index=False,
        )
        .agg(
            temporal_scope_equal_fraction=(
                "scope_equal_temporal", "mean"
            ),
            mean_candidate_count=(
                "candidate_count", "mean"
            ),
        )
    )

    write_csv(
        scope_summary,
        out / "ag_scope_diagnostics.csv",
    )

    bootstrap_rows = []

    for rate in RATES:
        for first, second in [
            ("soft", "hard"),
            ("adaptive", "soft"),
            ("adaptive", "temporal"),
            ("adaptive", "observed"),
            ("temporal", "observed"),
        ]:
            bootstrap_rows.append(
                paired_bootstrap(
                    graph_df,
                    first,
                    second,
                    rate,
                    args.bootstrap,
                )
            )

    write_csv(
        bootstrap_rows,
        out / "ag_paired_bootstrap.csv",
    )

    say("[DONE] E7-AG finished")


if __name__ == "__main__":
    main()
