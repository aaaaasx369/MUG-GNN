#!/usr/bin/env python3
"""
E7-X
Leakage-Controlled Fact Localization and
Selective Missing-Edge Augmentation.

X1: Group-disjoint synthetic V5 evaluation
X2: Fact-conditioned selective edge completion

No test gold labels enter model training,
validation tuning, selection, or input features.

The new split is exploratory, not an independent
newly generated test benchmark.
"""

import argparse
import importlib.util
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
DATA = ROOT / "data/processed"

OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [11, 22, 33, 44, 55]
MODES = [
    "observed",
    "hard_augmented",
    "selective_augmented",
    "temporal",
]


def log(*args):
    print(*args, flush=True)


def load_module(name, filename):
    path = ROOT / "scripts" / filename

    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name, path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


U = load_module(
    "e7u_for_e7x",
    "45_mug_e7u_fact_origin.py",
)

W = load_module(
    "e7w_for_e7x",
    "49_mug_e7w_fact_level.py",
)


def normalize(text):
    return " ".join(
        str(text).casefold().split()
    )


def template_signature(text):
    s = normalize(text)
    s = re.sub(
        r"\b\d+(?:\.\d+)?\b",
        "<NUM>",
        s,
    )
    return s


def load_all_graphs():
    graphs = []
    ids = set()

    for split in ("train", "val", "test"):
        path = DATA / (
            f"benchmark_v5_{split}.json"
        )

        loaded = json.loads(
            path.read_text(encoding="utf-8")
        )

        for graph in loaded:
            gid = graph["graph_id"]

            if gid in ids:
                raise RuntimeError(
                    f"Duplicate graph ID: {gid}"
                )

            ids.add(gid)
            graphs.append(graph)

    return graphs


def target_text(graph):
    nodes = {
        n["id"]: n
        for n in graph["claims"]
    }

    return nodes[
        graph["target"]
    ]["text"]


def source_group_audit(graphs, indexes, name):
    texts = []
    templates = []

    for i in indexes:
        t = target_text(graphs[i])

        texts.append(normalize(t))
        templates.append(template_signature(t))

    return {
        "split": name,
        "graphs": len(indexes),
        "unique_texts": len(set(texts)),
        "unique_templates": len(set(templates)),
        "facts": sum(
            len(graphs[i][
                "gold_target_fact_origins"
            ])
            for i in indexes
        ),
    }


def build_group_split(graphs, seed=20261109):
    """
    Group by delexicalized target text.

    This enforces:
      no identical target text across splits
      no identical digit-masked template across splits

    Uses one deterministic pre-specified partition
    and does not optimize it on TEST performance.
    """
    groups = np.asarray([
        template_signature(target_text(g))
        for g in graphs
    ])

    indices = np.arange(len(graphs))

    first = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=seed,
    )

    trainval_i, test_i = next(
        first.split(
            indices,
            groups=groups,
        )
    )

    second = GroupShuffleSplit(
        n_splits=1,
        test_size=0.1764705882,
        random_state=seed+1,
    )

    tr_local, va_local = next(
        second.split(
            trainval_i,
            groups=groups[trainval_i],
        )
    )

    train_i = trainval_i[tr_local]
    val_i = trainval_i[va_local]

    partitions = {
        "train": train_i.tolist(),
        "val": val_i.tolist(),
        "test": test_i.tolist(),
    }

    group_sets = {}

    for split, members in partitions.items():
        group_sets[split] = {
            groups[i]
            for i in members
        }

    for a, b in [
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ]:
        if group_sets[a] & group_sets[b]:
            raise RuntimeError(
                f"Target template overlap: {a}, {b}"
            )

    if any(
        len(partitions[k]) == 0
        for k in partitions
    ):
        raise RuntimeError(
            "Empty split"
        )

    # Every evaluation fact class must have
    # appeared in TRAIN for closed-vocab inference.
    train_vocab = {
        f
        for i in partitions["train"]
        for f in graphs[i][
            "gold_target_fact_origins"
        ]
    }

    other_vocab = {
        f
        for split in ("val", "test")
        for i in partitions[split]
        for f in graphs[i][
            "gold_target_fact_origins"
        ]
    }

    missing = other_vocab - train_vocab

    if missing:
        raise RuntimeError(
            "Unseen fact classes in group split: "
            + str(sorted(missing))
            + ". Do not silently remove them."
        )

    manifest = {
        split: [
            graphs[i]["graph_id"]
            for i in members
        ]
        for split, members in partitions.items()
    }

    (OUT / "mug_e7x_split.json").write_text(
        json.dumps(
            {
                "grouping": "numeric_masked_target_text",
                "seed": seed,
                "splits": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = pd.DataFrame([
        source_group_audit(
            graphs, members, split
        )
        for split, members in partitions.items()
    ])

    summary.to_csv(
        OUT / "mug_e7x_split_audit.csv",
        index=False,
    )

    log(
        "\n========== GROUP-DISJOINT SPLIT =========="
    )
    log(summary.to_string(index=False))

    return {
        split: [
            U.GraphView(graphs[i])
            for i in members
        ]
        for split, members in partitions.items()
    }


def evaluate_detector(graphs, scores, vocabulary, threshold):
    tp = fp = fn = 0
    exact = 0
    rows = []

    for g in graphs:
        gold = set(g.gold)
        predicted = {
            f for f in vocabulary
            if scores[g.id].get(f, 0.0)
            >= threshold
        }

        tp += len(gold & predicted)
        fp += len(predicted - gold)
        fn += len(gold - predicted)

        exact += int(gold == predicted)

        rows.append({
            "graph_id": g.id,
            "gold_facts": json.dumps(
                sorted(gold)
            ),
            "predicted_facts": json.dumps(
                sorted(predicted)
            ),
            "correct": int(gold == predicted),
        })

    return {
        "fact_precision": tp / max(1, tp+fp),
        "fact_recall": tp / max(1, tp+fn),
        "fact_f1": 2*tp / max(1, 2*tp+fp+fn),
        "fact_set_exact": exact/max(1, len(graphs)),
    }, pd.DataFrame(rows)


def score_all_fact_origins(
    graphs,
    fb,
    origin_model,
    vocabulary,
):
    """
    Score every train-known fact ID.

    Which facts are ultimately queried is decided
    ONLY by the text-only detector.
    """
    result = {}

    for g in graphs:
        cache = fb.graph_cache(g)

        for fact in vocabulary:
            result[(g.id, fact)] = (
                W.fact_origin_scores(
                    g,
                    fact,
                    fb,
                    origin_model,
                    cache,
                )
            )

    return result


def edge_probability_records(graphs, fb, edge_model):
    return U.edge_scores(
        graphs,
        fb.base,
        edge_model,
    )


def select_hard_edges(
    g,
    records,
    threshold,
    max_per_node=3,
):
    return U.infer_edges(
        g,
        records,
        threshold,
        max_per_node=max_per_node,
    )


def selective_edges(
    g,
    edges,
    origin_scores,
    edge_threshold,
    origin_threshold,
    max_per_node,
):
    """
    Fact-specific selective provenance completion.

    Only use:
      - observed graph
      - learned edge probabilities
      - learned fact-specific origin scores
      - node timestamps

    Missing edges are added only if:
      a) edge confidence passes threshold
      b) origin likelihood of source passes threshold
      c) destination is currently reachable to target

    Propagate iteratively to recover multi-hop paths.
    """
    eligible = [
        (a, b, float(p))
        for a, b, p in edges
        if p >= edge_threshold
        and origin_scores.get(a, 0.0)
        >= origin_threshold
    ]

    eligible.sort(
        key=lambda row: (
            -(row[2] * origin_scores[row[0]]),
            row[0],
            row[1],
        )
    )

    inferred = set()

    for _ in range(len(g.nodes)):
        reachable = g.ancestors(
            g.observed | inferred
        )

        additions = []
        counts = Counter(
            b for _, b in inferred
        )

        for a, b, p in eligible:
            if (a, b) in inferred:
                continue

            if a in reachable:
                continue

            if b not in reachable:
                continue

            if counts[b] >= max_per_node:
                continue

            additions.append((a, b))
            counts[b] += 1

        if not additions:
            break

        inferred.update(additions)

    return inferred


def choose_origin_set(
    g,
    scores,
    scope,
    threshold,
    cap,
):
    ranked = sorted(
        [
            (n, p)
            for n, p in scores.items()
            if n in scope and p >= threshold
        ],
        key=lambda x: (
            -x[1],
            g.nodes[x[0]]["time"],
            x[0],
        ),
    )

    return {
        n for n, _ in ranked[:cap]
    }


def predict_maps(
    graphs,
    vocabulary,
    fact_probabilities,
    origin_probabilities,
    edge_records,
    mode,
    fact_threshold,
    origin_threshold,
    origin_cap,
    hard_edge_threshold,
    selective_edge_threshold,
    selective_origin_gate,
    selective_max_edges,
):
    predictions = {}
    diagnostics = []

    for g in graphs:
        selected_facts = [
            f for f in vocabulary
            if fact_probabilities[g.id].get(f, 0.0)
            >= fact_threshold
        ]

        graph_predictions = {}

        hard_edges = select_hard_edges(
            g,
            edge_records[g.id],
            hard_edge_threshold,
        )

        observed_scope = g.ancestors(
            g.observed
        )

        for fact in selected_facts:
            scores = origin_probabilities[
                (g.id, fact)
            ]

            if mode == "observed":
                inferred = set()
                scope = observed_scope

            elif mode == "hard_augmented":
                inferred = hard_edges
                scope = g.ancestors(
                    g.observed | inferred
                )

            elif mode == "selective_augmented":
                inferred = selective_edges(
                    g,
                    edge_records[g.id],
                    scores,
                    selective_edge_threshold,
                    selective_origin_gate,
                    selective_max_edges,
                )
                scope = g.ancestors(
                    g.observed | inferred
                )

            elif mode == "temporal":
                inferred = set()
                scope = set(g.candidates)

            else:
                raise ValueError(mode)

            graph_predictions[fact] = (
                choose_origin_set(
                    g,
                    scores,
                    scope,
                    origin_threshold,
                    origin_cap,
                )
            )

            diagnostics.append({
                "graph_id": g.id,
                "fact_id": fact,
                "mode": mode,
                "observed_candidates": len(
                    observed_scope
                ),
                "selected_candidates": len(scope),
                "added_candidates": len(
                    scope - observed_scope
                ),
                "inferred_edges": len(inferred),
                "pred_origin_count": len(
                    graph_predictions[fact]
                ),
            })

        predictions[g.id] = graph_predictions

    return predictions, pd.DataFrame(diagnostics)


def summarize_predictions(
    graphs,
    predicted,
    vocabulary,
):
    stats, fact_frame, graph_frame = W.evaluate(
        graphs,
        predicted,
        set(vocabulary),
    )

    # Extra strict metrics for rare multi-origin facts.
    multi_gold = fact_frame[
        (fact_frame.gold_fact_present == 1)
        & (fact_frame.gold_count >= 2)
    ]

    if len(multi_gold):
        multi_exact = float(
            multi_gold.fact_origin_exact.mean()
        )
    else:
        multi_exact = np.nan

    result = dict(stats)
    result["multi_origin_fact_exact"] = multi_exact
    result["multi_origin_fact_instances"] = (
        int(len(multi_gold))
    )

    return result, fact_frame, graph_frame


def tune_origin_decoder(
    graphs,
    vocabulary,
    fact_probabilities,
    origin_probabilities,
    edge_records,
    fact_threshold,
    hard_edge_threshold,
):
    """
    Tune ONCE on observed validation graphs.

    Same origin threshold/cap then applies to
    every graph expansion mode.
    """
    best = None

    for t in np.linspace(
        0.1, 0.9, 17
    ):
        for cap in (1, 2, 3, 5, 8, 16):
            pred, _ = predict_maps(
                graphs,
                vocabulary,
                fact_probabilities,
                origin_probabilities,
                edge_records,
                mode="observed",
                fact_threshold=fact_threshold,
                origin_threshold=float(t),
                origin_cap=cap,
                hard_edge_threshold=hard_edge_threshold,
                selective_edge_threshold=0.8,
                selective_origin_gate=0.5,
                selective_max_edges=2,
            )

            stats, _, _ = summarize_predictions(
                graphs,
                pred,
                vocabulary,
            )

            key = (
                stats["nonempty_graph_exact"],
                stats["graph_exact"],
                stats["fact_node_f1"],
                -cap,
            )

            if best is None or key > best[0]:
                best = (
                    key,
                    float(t),
                    int(cap),
                )

    return best[1], best[2]


def tune_selective(
    graphs,
    vocabulary,
    fact_probabilities,
    origin_probabilities,
    edge_records,
    fact_threshold,
    origin_threshold,
    origin_cap,
    hard_edge_threshold,
):
    """
    Validation-only selective gate search.

    Selective must not sacrifice observed
    validation exact by default.
    """
    best = None
    audit = []

    for edge_t in (0.5, 0.7, 0.85, 0.95):
        for origin_gate in (0.2, 0.4, 0.6, 0.8):
            for max_edges in (1, 2):
                pred, _ = predict_maps(
                    graphs,
                    vocabulary,
                    fact_probabilities,
                    origin_probabilities,
                    edge_records,
                    "selective_augmented",
                    fact_threshold,
                    origin_threshold,
                    origin_cap,
                    hard_edge_threshold,
                    edge_t,
                    origin_gate,
                    max_edges,
                )

                stats, _, _ = summarize_predictions(
                    graphs,
                    pred,
                    vocabulary,
                )

                # Validation-selected objective.
                # Prefer nonempty performance first.
                key = (
                    stats["nonempty_graph_exact"],
                    stats["graph_exact"],
                    stats["fact_node_f1"],
                    -max_edges,
                    edge_t,
                )

                audit.append({
                    "edge_threshold": edge_t,
                    "origin_gate": origin_gate,
                    "max_edges": max_edges,
                    "val_graph_exact": stats["graph_exact"],
                    "val_nonempty_exact":
                        stats["nonempty_graph_exact"],
                    "val_fact_node_f1":
                        stats["fact_node_f1"],
                })

                if best is None or key > best[0]:
                    best = (
                        key,
                        edge_t,
                        origin_gate,
                        max_edges,
                    )

    return (
        best[1],
        best[2],
        best[3],
        pd.DataFrame(audit),
    )


def baseline_literal_detector(graphs, vocabulary):
    """
    A deliberately simple non-ML baseline.
    Fact topic tokens appear verbatim in target.
    """
    result = {}

    for g in graphs:
        tokens = set(
            re.findall(
                r"[a-z0-9]+",
                g.nodes[g.target]["text"].casefold(),
            )
        )

        result[g.id] = {}

        for fact in vocabulary:
            topic = fact.split("_", 1)[-1]

            words = set(
                re.findall(
                    r"[a-z0-9]+",
                    topic.replace("_", " "),
                )
            )

            result[g.id][fact] = float(
                bool(words)
                and words <= tokens
            )

    return result


def bootstrap(
    graph_cases,
    seeds,
    metric="graph_exact",
    reps=1500,
):
    graph_ids = sorted(
        graph_cases.graph_id.unique()
    )

    n_graphs = len(graph_ids)

    rows = []

    for (seed, mode), frame in graph_cases.groupby(
        ["seed", "mode"]
    ):
        if len(frame) != n_graphs:
            raise RuntimeError(
                f"Missing graph results: {seed}/{mode}"
            )

    rng = np.random.default_rng(
        20261109
    )

    weights = np.ones(
        (reps+1, n_graphs),
        dtype=float,
    )

    for i in range(1, reps+1):
        sample = rng.integers(
            0, n_graphs, n_graphs
        )

        weights[i] = np.bincount(
            sample, minlength=n_graphs
        )

    def outcome(mode, nonempty):
        matrix = np.full(
            (len(seeds), n_graphs),
            np.nan,
        )

        for si, seed in enumerate(seeds):
            sub = graph_cases[
                (graph_cases.seed == seed)
                & (graph_cases["mode"] == mode)
            ].set_index("graph_id")

            for gi, gid in enumerate(graph_ids):
                row = sub.loc[gid]

                if (
                    nonempty
                    and row["empty_graph"] == 1
                ):
                    continue

                matrix[si,gi] = row[metric]

        return matrix

    for mode in (
        "hard_augmented",
        "selective_augmented",
        "temporal",
    ):
        for nonempty in (False, True):
            a = outcome(mode, nonempty)
            b = outcome("observed", nonempty)

            valid = np.isfinite(a) & np.isfinite(b)

            diffs = np.where(
                valid, a-b, 0.0
            )

            numerator = np.einsum(
                "dg,sg->ds",
                weights,
                diffs,
            )

            denominator = np.einsum(
                "dg,sg->ds",
                weights,
                valid.astype(float),
            )

            per_seed = np.divide(
                numerator,
                denominator,
                out=np.full_like(
                    numerator, np.nan
                ),
                where=denominator > 0,
            )

            draw = np.nanmean(
                per_seed, axis=1
            )

            good = draw[1:][
                np.isfinite(draw[1:])
            ]

            low, high = np.quantile(
                good, [0.025, 0.975]
            )

            rows.append({
                "comparison":
                    f"{mode}_minus_observed",
                "metric":
                    "nonempty_graph_exact"
                    if nonempty else "graph_exact",
                "delta": draw[0],
                "ci95_low": low,
                "ci95_high": high,
                "graphs": n_graphs,
                "reps": reps,
            })

    return pd.DataFrame(rows)


def run(seeds):
    all_graphs = load_all_graphs()

    views = build_group_split(
        all_graphs
    )

    train = views["train"]
    val = views["val"]
    test = views["test"]

    vocabulary = W.fact_vocab(train)

    if not vocabulary:
        raise RuntimeError(
            "Empty training fact vocabulary"
        )

    log(
        "[FACT VOCAB]",
        len(vocabulary),
        vocabulary,
    )

    fb = W.FactRankerFeatures(train)

    seed_results = []
    all_graph_cases = []
    all_fact_cases = []
    all_edge_diagnostics = []
    val_configs = []
    literal_results = []

    for seed in seeds:
        log(
            "\n========== E7-X SEED",
            seed,
            "=========="
        )

        detector_vec, detector_models = (
            W.train_fact_detector(
                train, vocabulary, seed
            )
        )

        ranker = W.train_origin_ranker(
            train, fb, seed
        )

        val_probs = W.fact_probabilities(
            val,
            detector_vec,
            detector_models,
        )

        test_probs = W.fact_probabilities(
            test,
            detector_vec,
            detector_models,
        )

        fact_t = W.tune_fact_threshold(
            val,
            val_probs,
        )

        fact_val_stats, _ = evaluate_detector(
            val, val_probs, vocabulary, fact_t
        )

        fact_test_stats, fact_test_cases = (
            evaluate_detector(
                test, test_probs, vocabulary, fact_t
            )
        )

        fact_test_cases["seed"] = seed

        fact_test_cases.to_csv(
            OUT / (
                f"mug_e7x_fact_detection_seed{seed}.csv"
            ),
            index=False,
        )

        literal_probs = baseline_literal_detector(
            test, vocabulary
        )

        literal_stats, _ = evaluate_detector(
            test,
            literal_probs,
            vocabulary,
            0.5,
        )

        literal_results.append({
            "seed": seed,
            "method": "literal_topic",
            **literal_stats,
        })

        literal_results.append({
            "seed": seed,
            "method": "text_classifier",
            **fact_test_stats,
        })

        log(
            "[FACT DETECTOR]",
            "val_F1=",
            round(fact_val_stats["fact_f1"], 4),
            "test_F1=",
            round(fact_test_stats["fact_f1"], 4),
            "literal_F1=",
            round(literal_stats["fact_f1"], 4),
        )

        val_scores = score_all_fact_origins(
            val, fb, ranker, vocabulary
        )

        test_scores = score_all_fact_origins(
            test, fb, ranker, vocabulary
        )

        edge_model, edge_t = (
            U.tune_edge_threshold(
                views,
                fb.base,
                seed,
            )
        )

        val_edges = edge_probability_records(
            val, fb, edge_model
        )

        test_edges = edge_probability_records(
            test, fb, edge_model
        )

        origin_t, origin_cap = (
            tune_origin_decoder(
                val,
                vocabulary,
                val_probs,
                val_scores,
                val_edges,
                fact_t,
                edge_t,
            )
        )

        sel_edge_t, gate, max_edges, grid = (
            tune_selective(
                val,
                vocabulary,
                val_probs,
                val_scores,
                val_edges,
                fact_t,
                origin_t,
                origin_cap,
                edge_t,
            )
        )

        grid["seed"] = seed
        grid.to_csv(
            OUT / (
                f"mug_e7x_val_grid_seed{seed}.csv"
            ),
            index=False,
        )

        val_configs.append({
            "seed": seed,
            "fact_threshold": fact_t,
            "origin_threshold": origin_t,
            "origin_cap": origin_cap,
            "hard_edge_threshold": edge_t,
            "selective_edge_threshold": sel_edge_t,
            "selective_origin_gate": gate,
            "selective_max_edges": max_edges,
        })

        for mode in MODES:
            predicted, edge_diag = predict_maps(
                test,
                vocabulary,
                test_probs,
                test_scores,
                test_edges,
                mode,
                fact_t,
                origin_t,
                origin_cap,
                edge_t,
                sel_edge_t,
                gate,
                max_edges,
            )

            stats, fc, gc = summarize_predictions(
                test,
                predicted,
                vocabulary,
            )

            seed_results.append({
                "seed": seed,
                "mode": mode,
                **stats,
            })

            fc["seed"] = seed
            fc["mode"] = mode

            gc["seed"] = seed
            gc["mode"] = mode

            edge_diag["seed"] = seed

            all_fact_cases.append(fc)
            all_graph_cases.append(gc)
            all_edge_diagnostics.append(edge_diag)

            log(
                "[TEST]",
                mode,
                "graph_exact=",
                round(stats["graph_exact"], 4),
                "nonempty=",
                round(
                    stats["nonempty_graph_exact"], 4
                ),
                "fact_origin=",
                round(
                    stats["gold_fact_origin_exact"], 4
                ),
                "fact_node_F1=",
                round(stats["fact_node_f1"], 4),
            )

        pd.DataFrame(seed_results).to_csv(
            OUT / "mug_e7x_seed_results.csv",
            index=False,
        )

        pd.DataFrame(val_configs).to_csv(
            OUT / "mug_e7x_val_configs.csv",
            index=False,
        )

        pd.DataFrame(literal_results).to_csv(
            OUT / "mug_e7x_detector_baselines.csv",
            index=False,
        )

        pd.concat(
            all_graph_cases, ignore_index=True
        ).to_csv(
            OUT / "mug_e7x_graph_cases.csv",
            index=False,
        )

        pd.concat(
            all_fact_cases, ignore_index=True
        ).to_csv(
            OUT / "mug_e7x_fact_cases.csv",
            index=False,
        )

        pd.concat(
            all_edge_diagnostics, ignore_index=True
        ).to_csv(
            OUT / "mug_e7x_edge_diagnostics.csv",
            index=False,
        )

        log("[SEED COMPLETE]", seed)

    df = pd.DataFrame(seed_results)

    cols = [
        "graph_exact",
        "empty_graph_exact",
        "nonempty_graph_exact",
        "fact_detection_f1",
        "gold_fact_origin_exact",
        "fact_node_f1",
        "multi_origin_fact_exact",
        "unseen_gold_fact_instances",
    ]

    summary = df.groupby(
        "mode", as_index=False
    )[cols].mean()

    summary.to_csv(
        OUT / "mug_e7x_summary.csv",
        index=False,
    )

    graph_cases = pd.concat(
        all_graph_cases,
        ignore_index=True,
    )

    boot = bootstrap(
        graph_cases,
        seeds,
    )

    boot.to_csv(
        OUT / "mug_e7x_paired_bootstrap.csv",
        index=False,
    )

    detector_summary = (
        pd.DataFrame(literal_results)
        .groupby("method", as_index=False)
        [[
            "fact_precision",
            "fact_recall",
            "fact_f1",
            "fact_set_exact",
        ]]
        .mean()
    )

    detector_summary.to_csv(
        OUT / "mug_e7x_detector_summary.csv",
        index=False,
    )

    log(
        "\n========== E7-X DETECTOR =========="
    )
    log(detector_summary.to_string(index=False))

    log(
        "\n========== E7-X LOCALIZATION =========="
    )
    log(summary.to_string(index=False))

    log(
        "\n========== E7-X BOOTSTRAP =========="
    )
    log(boot.to_string(index=False))

    log(
        "\n[CAUTION] Regrouped V5 remains exploratory."
    )
    log(
        "[CAUTION] Closed-vocabulary fact detection."
    )
    log(
        "[CAUTION] Very few single-fact multi-origin cases."
    )

    log(
        "\n[DONE] E7-X completed successfully"
    )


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
