#!/usr/bin/env python3
"""E7-Z: OOF fact-cardinality + probabilistic path decoder."""
import argparse
import importlib.util
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

SEEDS = [11, 22, 33, 44, 55]
MODES = ["observed", "hard_augmented", "temporal", "soft_edge"]


def load(name, filename):
    p = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


X = load("e7x_z", "51_mug_e7x_leakage_selective.py")
W = load("e7w_z", "49_mug_e7w_fact_level.py")
U = load("e7u_z", "45_mug_e7u_fact_origin.py")


def graph_feature(g, fact, scores, fact_p):
    """
    Observable features only: text-derived scores,
    observed graph topology and fact probability.
    """
    values = sorted(
        [float(v) for v in scores.values()],
        reverse=True,
    )
    values += [0.] * max(0, 8-len(values))

    observed = g.ancestors(g.observed)

    obs_values = sorted([
        float(scores.get(n, 0))
        for n in observed
    ], reverse=True)
    obs_values += [0.] * max(0, 5-len(obs_values))

    return np.asarray([
        float(fact_p),
        len(g.nodes)/40.,
        len(g.observed)/80.,
        len(observed)/40.,
        len(g.nodes[g.target]["text"])/700.,
        np.mean(values[:max(1, len(scores))]),
        np.std(list(scores.values())) if scores else 0.,
        *values[:8],
        *obs_values[:5],
        values[0]-values[1],
        values[1]-values[2],
        values[2]-values[3],
        sum(v >= .3 for v in scores.values())/20.,
        sum(v >= .5 for v in scores.values())/20.,
        sum(v >= .7 for v in scores.values())/20.,
    ], dtype=np.float32)


def make_scores(graphs, fb, ranker, vocabulary):
    result = {}
    for g in graphs:
        cache = fb.graph_cache(g)
        for f in vocabulary:
            if f not in fb.facts:
                result[(g.id, f)] = {}
            else:
                result[(g.id, f)] = W.fact_origin_scores(
                    g, f, fb, ranker, cache
                )
    return result


def train_oof_heads(train, vocabulary, seed):
    """
    All out-of-fold features are obtained from models
    fitted WITHOUT that graph. Prototypes and text
    detector are also fitted inside each fold.
    """
    splitter = KFold(
        n_splits=4,
        shuffle=True,
        random_state=seed,
    )
    all_x, all_y = [], []

    for fold, (fit_idx, held_idx) in enumerate(
        splitter.split(np.arange(len(train))), 1
    ):
        fit = [train[i] for i in fit_idx]
        held = [train[i] for i in held_idx]

        fb = W.FactRankerFeatures(fit)
        ranker = W.train_origin_ranker(
            fit, fb, seed + 100*fold
        )
        vec, detectors = W.train_fact_detector(
            fit, W.fact_vocab(fit), seed + 100*fold
        )
        probs = W.fact_probabilities(
            held, vec, detectors
        )
        scores = make_scores(
            held, fb, ranker, vocabulary
        )

        for g in held:
            for fact in vocabulary:
                s = scores[(g.id, fact)]
                p = probs[g.id].get(fact, 0.0)
                all_x.append(
                    graph_feature(g, fact, s, p)
                )
                all_y.append(
                    len(set(g.gold.get(fact, [])))
                )

        print(f"[OOF] seed={seed} fold={fold}/4", flush=True)

    return np.stack(all_x), np.asarray(all_y, dtype=int)


def fit_count_head(X, y, seed):
    model = ExtraTreesClassifier(
        n_estimators=260,
        max_features=0.9,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=seed,
        n_jobs=4,
    )
    model.fit(X, y)
    return model


def count_distribution(model, x, max_count):
    probs = np.zeros(max_count+1, dtype=float)
    raw = model.predict_proba(x.reshape(1, -1))[0]
    for cls, p in zip(model.classes_, raw):
        if int(cls) <= max_count:
            probs[int(cls)] = p
    return probs


def predict_count(probs, bias, oracle=None):
    if oracle is not None:
        return int(oracle)

    logits = np.log(np.maximum(probs, 1e-9))
    logits += bias * np.arange(len(probs))
    return int(np.argmax(logits))


def weighted_path(g, edge_records, edge_t):
    """
    Maximum product path confidence from source to target.
    Observed edges have weight 1; inferred edges have
    learned probabilities. Does not use TRUE graph.
    """
    parents = defaultdict(list)

    for a, b in g.observed:
        parents[b].append((a, 1.0))

    for a, b, p in edge_records:
        if p >= edge_t and (a, b) not in g.observed:
            parents[b].append((a, float(p)))

    confidence = {n: 0. for n in g.nodes}
    confidence[g.target] = 1.

    order = sorted(
        g.nodes,
        key=lambda n: g.nodes[n]["time"],
        reverse=True,
    )

    for child in order:
        current = confidence[child]
        if current <= 0:
            continue
        for parent, prob in parents[child]:
            confidence[parent] = max(
                confidence[parent],
                current*prob,
            )

    return confidence


def decode(g, fact, scores, count_model, fact_p,
           mode, inferred, edge_records,
           count_bias, edge_t, alpha,
           oracle_count=None):
    feat = graph_feature(g, fact, scores, fact_p)
    probs = count_distribution(
        count_model, feat, len(g.candidates)
    )
    k = predict_count(
        probs, count_bias, oracle_count
    )

    if k <= 0:
        return set(), k

    if mode == "observed":
        scope = g.ancestors(g.observed)
        path_conf = {n: 1.0 for n in scope}

    elif mode == "hard_augmented":
        scope = g.ancestors(g.observed | inferred)
        path_conf = {n: 1.0 for n in scope}

    elif mode == "temporal":
        scope = set(g.candidates)
        path_conf = {n: 1.0 for n in scope}

    elif mode == "soft_edge":
        path_conf = weighted_path(
            g, edge_records, edge_t
        )
        scope = {
            n for n, p in path_conf.items()
            if p > 0
        }

    else:
        raise ValueError(mode)

    ranked = sorted(
        (n for n in scores if n in scope),
        key=lambda n: (
            -(
                scores[n]
                * max(
                    path_conf.get(n, 0.), 1e-8
                )**alpha
            ),
            g.nodes[n]["time"],
            str(n),
        )
    )

    return set(ranked[:k]), k


def run_predictions(
    graphs, vocabulary, fact_probs, origin_scores,
    count_model, edge_scores, edge_t,
    config, mode, oracle_fact=False,
    oracle_count=False,
):
    predicted = {}
    count_rows = []

    for g in graphs:
        hard = U.infer_edges(
            g, edge_scores[g.id], edge_t
        )
        selected = (
            list(g.gold)
            if oracle_fact else
            [
                f for f in vocabulary
                if fact_probs[g.id].get(f, 0.)
                >= config["fact_t"]
            ]
        )
        output = {}
        for fact in selected:
            s = origin_scores[(g.id, fact)]
            p = fact_probs[g.id].get(fact, 0.)

            gold_k = (
                len(set(g.gold.get(fact, [])))
                if oracle_count else None
            )

            origins, k = decode(
                g, fact, s, count_model, p,
                mode, hard, edge_scores[g.id],
                config["count_bias"],
                edge_t, config["alpha"],
                oracle_count=gold_k
            )

            if origins or oracle_fact:
                output[fact] = origins

            count_rows.append({
                "graph_id": g.id,
                "fact_id": fact,
                "mode": mode,
                "oracle_fact": int(oracle_fact),
                "oracle_count": int(oracle_count),
                "gold_count": len(
                    set(g.gold.get(fact, []))
                ),
                "predicted_count": len(origins),
                "requested_count": k,
            })

        predicted[g.id] = output

    return predicted, pd.DataFrame(count_rows)


def tune_count_bias(
    graphs, vocab, fact_probs, origin_scores,
    count_head, edge_scores, edge_t, fact_t,
):
    best = None
    for bias in np.linspace(-1.5, 1.5, 13):
        cfg = {
            "fact_t": fact_t,
            "count_bias": float(bias),
            "alpha": 0.0,
        }
        pred, _ = run_predictions(
            graphs, vocab, fact_probs, origin_scores,
            count_head, edge_scores, edge_t,
            cfg, "observed"
        )
        stat, _, _ = W.evaluate(graphs, pred, set(vocab))
        score = (
            stat["nonempty_graph_exact"],
            stat["graph_exact"],
            stat["fact_node_f1"],
        )
        if best is None or score > best[0]:
            best = (score, float(bias))
    return best[1]


def tune_soft(
    graphs, vocab, fact_probs, origin_scores,
    count_head, edge_scores, edge_t, config,
):
    best = None
    for alpha in (0.0, 0.5, 1.0, 2.0):
        cfg = dict(config)
        cfg["alpha"] = alpha
        pred, _ = run_predictions(
            graphs, vocab, fact_probs, origin_scores,
            count_head, edge_scores, edge_t,
            cfg, "soft_edge"
        )
        stat, _, _ = W.evaluate(graphs, pred, set(vocab))
        score = (
            stat["nonempty_graph_exact"],
            stat["graph_exact"],
            stat["fact_node_f1"],
            -alpha,
        )
        if best is None or score > best[0]:
            best = (score, alpha)
    return best[1]


def evaluate_all(graphs, predictions, vocabulary):
    stat, facts, graph = W.evaluate(
        graphs, predictions, set(vocabulary)
    )

    # Measure all GOLD instances, including missed facts.
    gold_instances = facts[
        facts.gold_fact_present == 1
    ] if len(facts) else facts

    multi = gold_instances[
        gold_instances.gold_count >= 2
    ]
    ge3 = gold_instances[
        gold_instances.gold_count >= 3
    ]

    stat["multi_fact_instances"] = len(multi)
    stat["multi_fact_exact"] = (
        float(multi.fact_origin_exact.mean())
        if len(multi) else np.nan
    )
    stat["ge3_fact_instances"] = len(ge3)
    stat["ge3_fact_exact"] = (
        float(ge3.fact_origin_exact.mean())
        if len(ge3) else np.nan
    )
    return stat, facts, graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=SEEDS
    )
    args = parser.parse_args()

    views = X.build_group_split(X.load_all_graphs())
    train, val, test = (
        views["train"], views["val"], views["test"]
    )
    vocabulary = W.fact_vocab(train)

    rows, fact_rows, graph_rows = [], [], []
    count_rows, configs = [], []

    for seed in args.seeds:
        print(f"\n========== E7-Z SEED {seed} ==========",
              flush=True)

        oof_x, oof_y = train_oof_heads(
            train, vocabulary, seed
        )
        count_head = fit_count_head(
            oof_x, oof_y, seed
        )

        fb = W.FactRankerFeatures(train)
        ranker = W.train_origin_ranker(train, fb, seed)
        detector_vec, detectors = W.train_fact_detector(
            train, vocabulary, seed
        )

        val_probs = W.fact_probabilities(
            val, detector_vec, detectors
        )
        test_probs = W.fact_probabilities(
            test, detector_vec, detectors
        )
        fact_t = W.tune_fact_threshold(
            val, val_probs
        )

        val_scores = make_scores(
            val, fb, ranker, vocabulary
        )
        test_scores = make_scores(
            test, fb, ranker, vocabulary
        )

        edge_model, edge_t = U.tune_edge_threshold(
            views, fb.base, seed
        )
        all_edges = U.edge_scores(
            val+test, fb.base, edge_model
        )

        config = {
            "fact_t": fact_t,
            "count_bias": 0.,
            "alpha": 0.,
        }

        config["count_bias"] = tune_count_bias(
            val, vocabulary, val_probs, val_scores,
            count_head, all_edges, edge_t, fact_t
        )

        config["alpha"] = tune_soft(
            val, vocabulary, val_probs, val_scores,
            count_head, all_edges, edge_t, config
        )

        configs.append({
            "seed": seed,
            "edge_t": edge_t,
            **config,
        })

        for mode in MODES:
            for setting, oracle_fact, oracle_count in [
                ("E2E", False, False),
                ("OracleFact", True, False),
                ("OracleCount", False, True),
            ]:
                predictions, counts = run_predictions(
                    test, vocabulary, test_probs,
                    test_scores, count_head,
                    all_edges, edge_t, config, mode,
                    oracle_fact, oracle_count
                )
                stat, fact, graph = evaluate_all(
                    test, predictions, vocabulary
                )

                rows.append({
                    "seed": seed,
                    "mode": mode,
                    "setting": setting,
                    **stat,
                })

                for frame in (fact, graph, counts):
                    frame["seed"] = seed
                    frame["mode"] = mode
                    frame["setting"] = setting

                fact_rows.append(fact)
                graph_rows.append(graph)
                count_rows.append(counts)

                print(
                    "[TEST]", mode, setting,
                    "graph_exact=",
                    round(stat["graph_exact"], 4),
                    "fact_origin_exact=",
                    round(stat["gold_fact_origin_exact"], 4),
                    "multi_fact_exact=",
                    round(stat["multi_fact_exact"], 4),
                    flush=True,
                )

        pd.DataFrame(rows).to_csv(
            OUT/"mug_e7z_seed_results.csv", index=False
        )
        pd.DataFrame(configs).to_csv(
            OUT/"mug_e7z_val_configs.csv", index=False
        )
        pd.concat(fact_rows, ignore_index=True).to_csv(
            OUT/"mug_e7z_fact_cases.csv", index=False
        )
        pd.concat(graph_rows, ignore_index=True).to_csv(
            OUT/"mug_e7z_graph_cases.csv", index=False
        )
        pd.concat(count_rows, ignore_index=True).to_csv(
            OUT/"mug_e7z_count_cases.csv", index=False
        )
        print("[SEED COMPLETE]", seed, flush=True)

    df = pd.DataFrame(rows)
    columns = [
        "graph_exact", "empty_graph_exact",
        "nonempty_graph_exact",
        "gold_fact_origin_exact", "fact_node_f1",
        "multi_fact_exact", "ge3_fact_exact",
        "fact_detection_f1",
    ]

    summary = df.groupby(
        ["mode", "setting"], as_index=False
    )[columns].mean()

    summary.to_csv(
        OUT/"mug_e7z_summary.csv", index=False
    )

    print("\n========== E7-Z SUMMARY ==========")
    print(summary.to_string(index=False))
    print(
        "\n[NOTE] OracleFact and OracleCount "
        "use gold labels for diagnostic purposes only."
    )
    print(
        "[NOTE] Grouped V5 results remain exploratory."
    )
    print("\n[DONE] E7-Z completed successfully")


if __name__ == "__main__":
    main()
