#!/usr/bin/env python3
"""E7-W: text-predicted fact queries and fact-specific first origins.

E2E: target text -> predicted fact IDs -> origin set for each fact.
OracleFact: gold fact IDs -> origin set (diagnostic only).

No test gold or synthetic hidden fields enter E2E features.
"""
import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEEDS = [11, 22, 33, 44, 55]
MODES = ["observed", "augmented", "temporal", "true_oracle"]


def load_u():
    path = ROOT / "scripts/45_mug_e7u_fact_origin.py"
    spec = importlib.util.spec_from_file_location("e7u_for_w", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


U = load_u()


def fact_vocab(graphs):
    # Gold is used only on TRAIN to define supervised labels.
    return sorted({f for g in graphs for f in g.gold})


def make_prototypes(train, vec, facts):
    """
    Fact prototypes are computed from TRAIN gold origins
    only. They are fixed before validation/test.
    """
    texts = defaultdict(list)
    for g in train:
        for fact, origins in g.gold.items():
            for node_id in origins:
                if node_id in g.nodes:
                    texts[fact].append(g.nodes[node_id]["text"])

    proto = {}
    for fact in facts:
        origin_texts = texts[fact]
        if origin_texts:
            matrix = vec.transform(origin_texts)
            proto[fact] = matrix.mean(axis=0)
        else:
            proto[fact] = None

    # Sparse matrices mean() return matrix type;
    # represent all profiles as dense normalized vectors.
    result = {}
    for fact, p in proto.items():
        if p is None:
            result[fact] = np.zeros(
                len(vec.get_feature_names_out()), dtype=np.float32
            )
        else:
            a = np.asarray(p).ravel().astype(np.float32)
            norm = np.linalg.norm(a)
            result[fact] = a / max(norm, 1e-9)
    return result


def sparse_dense_dot(row, profile):
    return float(row.dot(profile).reshape(-1)[0])


def train_fact_detector(train, facts, seed):
    """
    Text-only multi-label fact detector.
    Learns from TRAIN target texts and TRAIN gold fact IDs.
    No test gold facts are used to enumerate predictions.
    """
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=12000,
        sublinear_tf=True,
    )

    X = vectorizer.fit_transform([
        g.nodes[g.target]["text"] for g in train
    ])

    models = {}
    for fact in facts:
        y = np.array([
            int(fact in g.gold) for g in train
        ], dtype=int)

        if len(np.unique(y)) < 2:
            models[fact] = ("constant", float(y.mean()))
            continue

        model = LogisticRegression(
            max_iter=900,
            class_weight="balanced",
            random_state=seed,
        )
        model.fit(X, y)
        models[fact] = ("model", model)

    return vectorizer, models


def fact_probabilities(graphs, vectorizer, models):
    X = vectorizer.transform([
        g.nodes[g.target]["text"] for g in graphs
    ])

    result = {}
    for i, graph in enumerate(graphs):
        probs = {}
        for fact, (kind, value) in models.items():
            if kind == "constant":
                p = value
            else:
                p = value.predict_proba(X[i])[0, 1]
            probs[fact] = float(p)
        result[graph.id] = probs
    return result


class FactRankerFeatures:
    def __init__(self, train):
        self.base = U.FeatureBuilder(train)

        train_texts = [
            node["text"]
            for g in train for node in g.nodes.values()
        ]

        self.vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=12000,
            sublinear_tf=True,
        )
        self.vec.fit(train_texts)
        self.facts = fact_vocab(train)
        self.prototypes = make_prototypes(
            train, self.vec, self.facts
        )

    def graph_cache(self, g):
        node_ids = list(g.nodes)
        texts = [g.nodes[n]["text"] for n in node_ids]
        mat = self.vec.transform(texts)
        index = {n: i for i, n in enumerate(node_ids)}
        base = self.base.transform_graph(g)

        parents = defaultdict(list)
        for a, b in g.observed:
            parents[b].append(a)

        return node_ids, mat, index, base, parents

    def features(self, g, fact, node, cache):
        if fact not in self.prototypes:
            raise ValueError(f"Unknown training fact: {fact}")

        node_ids, mat, index, base, parents = cache
        profile = self.prototypes[fact]
        nidx = index[node]

        node_sim = sparse_dense_dot(
            mat[nidx], profile
        )
        target_sim = sparse_dense_dot(
            mat[index[g.target]], profile
        )

        direct = parents[node]
        inherited = (
            max(
                sparse_dense_dot(mat[index[p]], profile)
                for p in direct
            )
            if direct else 0.0
        )

        earlier = [
            n for n in g.candidates
            if g.nodes[n]["time"] < g.nodes[node]["time"]
        ]
        prior_sim = (
            max(
                sparse_dense_dot(mat[index[p]], profile)
                for p in earlier
            )
            if earlier else 0.0
        )

        # Base origin features use observable data only.
        baseline = self.base.node_features(
            g, node, 0, base
        )

        extras = np.asarray([
            node_sim,
            target_sim,
            inherited,
            prior_sim,
            node_sim - inherited,
            node_sim - prior_sim,
            max(0., node_sim - inherited),
            node_sim * (1.-inherited),
            float(node == g.target),
        ], dtype=np.float32)

        return np.concatenate([baseline, extras])


def train_origin_ranker(graphs, feature_builder, seed):
    rng = np.random.default_rng(seed)
    X, y = [], []

    for g in graphs:
        cache = feature_builder.graph_cache(g)

        for fact, gold_list in g.gold.items():
            if fact not in feature_builder.facts:
                continue

            gold = set(gold_list)
            positives, negatives = [], []

            for n in g.candidates:
                x = feature_builder.features(
                    g, fact, n, cache
                )
                if n in gold:
                    positives.append(x)
                else:
                    negatives.append(x)

            X.extend(positives)
            y.extend([1] * len(positives))

            if negatives:
                count = min(
                    len(negatives),
                    max(5, 5 * len(positives))
                )
                ix = rng.choice(
                    len(negatives), count, replace=False
                )
                X.extend(negatives[j] for j in ix)
                y.extend([0] * count)

    if len(set(y)) < 2:
        raise RuntimeError(
            "Fact-origin training needs both classes"
        )

    model = ExtraTreesClassifier(
        n_estimators=220,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=4,
    )
    model.fit(np.stack(X), np.array(y))
    return model


def fact_origin_scores(
    g, fact, fb, model, cache,
):
    if fact not in fb.facts:
        return {}

    X = np.stack([
        fb.features(g, fact, n, cache)
        for n in g.candidates
    ])

    p = model.predict_proba(X)[:, 1]
    return {
        n: float(v)
        for n, v in zip(g.candidates, p)
    }


def score_origin_sets(graphs, fb, model, facts_for_graph):
    """
    facts_for_graph is supplied by:
      - E2E: text-only fact detector predictions
      - OracleFact: gold fact IDs (diagnostic ONLY)
    """
    scores = {}

    for g in graphs:
        cache = fb.graph_cache(g)
        for fact in facts_for_graph[g.id]:
            scores[(g.id, fact)] = fact_origin_scores(
                g, fact, fb, model, cache
            )
    return scores


def select_origins(
    g, scores, mode, inferred, threshold, cap,
):
    scope = g.candidate_scope(mode, inferred)
    ranked = sorted(
        [
            (n, p) for n, p in scores.items()
            if n in scope and p >= threshold
        ],
        key=lambda item: (
            -item[1],
            g.nodes[item[0]]["time"],
            str(item[0]),
        ),
    )
    return set(n for n, _ in ranked[:cap])


def predict_maps(
    graphs,
    fact_probs,
    origin_scores,
    mode,
    detector_threshold,
    origin_threshold,
    cap,
    inferred_map,
    oracle_fact=False,
):
    output = {}

    for g in graphs:
        if oracle_fact:
            # DIAGNOSTIC, never called for E2E.
            selected_facts = list(g.gold.keys())
        else:
            selected_facts = [
                fact for fact, p in fact_probs[g.id].items()
                if p >= detector_threshold
            ]

        inferred = (
            inferred_map.get(g.id, set())
            if inferred_map else set()
        )

        predicted = {}

        for fact in selected_facts:
            scores = origin_scores.get((g.id, fact), {})
            predicted[fact] = select_origins(
                g, scores, mode,
                inferred, origin_threshold, cap
            )

        output[g.id] = predicted

    return output


def evaluate(graphs, predicted_maps, training_facts):
    rows, graph_rows = [], []

    tp_node = fp_node = fn_node = 0
    fact_tp = fact_fp = fact_fn = 0

    for g in graphs:
        gold = {
            fact: set(origins)
            for fact, origins in g.gold.items()
        }
        pred = predicted_maps[g.id]

        gold_facts = set(gold)
        pred_facts = set(pred)

        fact_tp += len(gold_facts & pred_facts)
        fact_fp += len(pred_facts - gold_facts)
        fact_fn += len(gold_facts - pred_facts)

        all_facts = gold_facts | pred_facts

        for fact in all_facts:
            gt = gold.get(fact, set())
            pr = pred.get(fact, set())

            tp = len(gt & pr)
            fp = len(pr - gt)
            fn = len(gt - pr)

            tp_node += tp
            fp_node += fp
            fn_node += fn

            rows.append({
                "graph_id": g.id,
                "fact_id": fact,
                "gold_fact_present": int(fact in gold),
                "pred_fact_present": int(fact in pred),
                "seen_fact_type": int(fact in training_facts),
                "gold_count": len(gt),
                "pred_count": len(pr),
                "fact_origin_exact": int(
                    fact in gold
                    and fact in pred
                    and pr == gt
                ),
                "gold_origin_ids": json.dumps(sorted(gt)),
                "pred_origin_ids": json.dumps(sorted(pr)),
            })

        graph_rows.append({
            "graph_id": g.id,
            "graph_exact": int(gold == pred),
            "empty_graph": int(not gold),
            "fact_tp": len(gold_facts & pred_facts),
            "fact_fp": len(pred_facts - gold_facts),
            "fact_fn": len(gold_facts - pred_facts),
            "unseen_gold_facts": len(
                gold_facts - set(training_facts)
            ),
            "gold_facts": len(gold_facts),
            "pred_facts": len(pred_facts),
        })

    frame = pd.DataFrame(rows)
    graph = pd.DataFrame(graph_rows)

    gold_frame = frame[
        frame.gold_fact_present == 1
    ] if len(frame) else frame

    def safe_mean(f, col):
        return float(f[col].mean()) if len(f) else np.nan

    def f1(tp, fp, fn):
        return float(2*tp / max(1, 2*tp+fp+fn))

    empty = graph[graph.empty_graph == 1]
    nonempty = graph[graph.empty_graph == 0]

    stats = {
        "graphs": len(graph),
        "graph_exact": safe_mean(graph, "graph_exact"),
        "empty_graph_exact": safe_mean(empty, "graph_exact"),
        "nonempty_graph_exact": safe_mean(nonempty, "graph_exact"),
        "fact_detection_precision": (
            fact_tp / max(1, fact_tp+fact_fp)
        ),
        "fact_detection_recall": (
            fact_tp / max(1, fact_tp+fact_fn)
        ),
        "fact_detection_f1": f1(
            fact_tp, fact_fp, fact_fn
        ),
        "gold_fact_origin_exact": safe_mean(
            gold_frame, "fact_origin_exact"
        ),
        "fact_node_f1": f1(
            tp_node, fp_node, fn_node
        ),
        "unseen_gold_fact_instances": int(
            graph.unseen_gold_facts.sum()
        ),
    }
    return stats, frame, graph


def tune_fact_threshold(graphs, probabilities):
    gold = {
        g.id: set(g.gold)
        for g in graphs
    }
    best = None

    for t in np.linspace(.1, .9, 17):
        tp = fp = fn = 0
        for g in graphs:
            detected = {
                fact
                for fact, p in probabilities[g.id].items()
                if p >= t
            }
            tp += len(detected & gold[g.id])
            fp += len(detected - gold[g.id])
            fn += len(gold[g.id] - detected)

        f1 = 2*tp/max(1, 2*tp+fp+fn)
        key = (f1, -fp, -abs(t-.5))

        if best is None or key > best[0]:
            best = (key, float(t))

    return best[1]


def tune_origin_threshold(
    graphs,
    origin_scores,
    mode,
    inferred,
):
    """
    Conditional gold-fact validation tuning.
    Validation labels only.
    Threshold then fixed for held-out test.
    """
    best = None

    for threshold in np.linspace(.1, .9, 17):
        for cap in (1, 2, 3, 5, 8, 16):
            predictions = {}
            for g in graphs:
                e = inferred.get(g.id, set()) if inferred else set()
                predictions[g.id] = {
                    fact: select_origins(
                        g,
                        origin_scores.get((g.id, fact), {}),
                        mode, e, float(threshold), cap
                    )
                    for fact in g.gold
                }

            stats, _, _ = evaluate(
                graphs, predictions, set(
                    fact for g in graphs for fact in g.gold
                )
            )

            key = (
                stats["gold_fact_origin_exact"],
                stats["fact_node_f1"],
                -cap,
            )

            if best is None or key > best[0]:
                best = (key, float(threshold), cap)

    return best[1], best[2]


def run(seeds):
    groups = U.load_dataset()
    views = U.build_views(groups)

    train, val, test = (
        views["train"], views["val"], views["test"]
    )

    vocabulary = fact_vocab(train)

    if not vocabulary:
        raise RuntimeError("No train fact vocabulary")

    print(
        "[W] Known train fact types:", len(vocabulary),
        flush=True
    )

    fb = FactRankerFeatures(train)
    results, cases, graph_cases, configs = [], [], [], []

    for seed in seeds:
        print(f"\n========== E7-W SEED {seed} ==========",
              flush=True)

        detector_vec, detector_models = train_fact_detector(
            train, vocabulary, seed
        )
        ranker = train_origin_ranker(train, fb, seed)

        val_probs = fact_probabilities(
            val, detector_vec, detector_models
        )
        test_probs = fact_probabilities(
            test, detector_vec, detector_models
        )

        fact_threshold = tune_fact_threshold(
            val, val_probs
        )

        # Score all TRAIN-known facts at evaluation time;
        # this is label-independent but more expensive.
        query_all_val = {
            g.id: vocabulary for g in val
        }
        query_all_test = {
            g.id: vocabulary for g in test
        }

        val_scores = score_origin_sets(
            val, fb, ranker, query_all_val
        )
        test_scores = score_origin_sets(
            test, fb, ranker, query_all_test
        )

        edge_model, edge_t = U.tune_edge_threshold(
            views, fb.base, seed
        )
        edge_raw = U.edge_scores(
            val+test, fb.base, edge_model
        )
        inferred = {
            g.id: U.infer_edges(g, edge_raw[g.id], edge_t)
            for g in val+test
        }

        for mode in MODES:
            val_inferred = (
                inferred if mode == "augmented" else None
            )

            orig_t, cap = tune_origin_threshold(
                val, val_scores, mode, val_inferred
            )

            configs.append({
                "seed": seed,
                "mode": mode,
                "fact_threshold": fact_threshold,
                "origin_threshold": orig_t,
                "origin_cap": cap,
                "edge_threshold": edge_t,
            })

            for setting in ["E2E", "OracleFact"]:
                pred = predict_maps(
                    test,
                    test_probs,
                    test_scores,
                    mode,
                    fact_threshold,
                    orig_t,
                    cap,
                    inferred if mode == "augmented" else None,
                    oracle_fact=(setting == "OracleFact"),
                )

                stat, fc, gc = evaluate(
                    test, pred, vocabulary
                )

                results.append({
                    "seed": seed,
                    "mode": mode,
                    "setting": setting,
                    **stat,
                })

                fc["seed"] = seed
                fc["mode"] = mode
                fc["setting"] = setting
                gc["seed"] = seed
                gc["mode"] = mode
                gc["setting"] = setting

                cases.append(fc)
                graph_cases.append(gc)

                print(
                    "[W]", mode, setting,
                    "graph_exact=",
                    round(stat["graph_exact"], 4),
                    "fact_f1=",
                    round(stat["fact_detection_f1"], 4),
                    "fact_origin_exact=",
                    round(stat["gold_fact_origin_exact"], 4),
                    flush=True,
                )

        pd.DataFrame(results).to_csv(
            OUT / "mug_e7w_seed_results.csv", index=False
        )
        pd.DataFrame(configs).to_csv(
            OUT / "mug_e7w_val_configs.csv", index=False
        )
        pd.concat(cases, ignore_index=True).to_csv(
            OUT / "mug_e7w_fact_predictions.csv", index=False
        )
        pd.concat(graph_cases, ignore_index=True).to_csv(
            OUT / "mug_e7w_graph_predictions.csv", index=False
        )
        print("[W SEED COMPLETE]", seed, flush=True)

    df = pd.DataFrame(results)
    numeric = [
        "graph_exact", "empty_graph_exact",
        "nonempty_graph_exact",
        "fact_detection_precision", "fact_detection_recall",
        "fact_detection_f1", "gold_fact_origin_exact",
        "fact_node_f1", "unseen_gold_fact_instances"
    ]
    summary = df.groupby(
        ["mode", "setting"], as_index=False
    )[numeric].mean()

    summary.to_csv(
        OUT / "mug_e7w_summary.csv", index=False
    )

    print("\n========== E7-W SUMMARY ==========", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(
        "\n[WARNING] OracleFact uses test gold fact IDs "
        "for QUERY SELECTION and is not deployable.",
        flush=True,
    )
    print(
        "[WARNING] E2E predicts fact IDs from text, "
        "but the IDs and prototypes are supervised "
        "using TRAIN synthetic labels.",
        flush=True,
    )
    print(
        "[WARNING] First-introduction features are "
        "semantic proxies, not proof of unsupportedness.",
        flush=True,
    )
    print(
        "[WARNING] V5 test has been previously inspected; "
        "results are exploratory.",
        flush=True,
    )
    print("\n[DONE] E7-W completed successfully", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=SEEDS
    )
    args = parser.parse_args()
    run(args.seeds)


if __name__ == "__main__":
    main()
