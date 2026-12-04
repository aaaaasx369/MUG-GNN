#!/usr/bin/env python3
"""
E7-U: Fact-Conditioned Multi-Origin Localization

U1: Fact-level label and graph audit
U2: Empty / single / multi-origin decoder
U3: Fact-conditioned origin classifier
U4: Observed, true-graph oracle and temporal coverage
U5: Missing-edge classifier and graph completion

Input: benchmark_v5_{train,val,test}.json

No test gold labels, introduced_unsupported,
unsupported_lineage or true_parents enter model features.
"""

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results"

SEEDS = [11, 22, 33, 44, 55]
SPLITS = ("train", "val", "test")
EPS = 1e-9

OUT.mkdir(parents=True, exist_ok=True)


def log(*args):
    print(*args, flush=True)


def text_tokens(text):
    return set(
        re.findall(
            r"[a-z0-9]+",
            str(text).casefold(),
        )
    )


def split_sentences(text):
    parts = re.split(
        r"(?<=[.!?])\s+|[\n;]+",
        str(text).strip(),
    )
    return [
        p.strip()
        for p in parts
        if p.strip()
    ]


def overlap(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def cosine(a, b):
    # Sparse TF-IDF vectors.
    return float(a.multiply(b).sum())


def sigmoid(x):
    x = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x))


def load_dataset():
    groups = {}
    all_ids = []

    for split in SPLITS:
        path = DATA / f"benchmark_v5_{split}.json"

        if not path.exists():
            raise FileNotFoundError(path)

        graphs = json.loads(
            path.read_text(encoding="utf-8")
        )

        groups[split] = graphs

        for graph in graphs:
            all_ids.append(graph["graph_id"])

        log("[LOAD]", split, len(graphs))

    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError(
            "Graph IDs overlap across splits"
        )

    return groups


class GraphView:
    def __init__(self, graph):
        self.graph = graph
        self.id = graph["graph_id"]
        self.target = graph["target"]
        self.nodes = {
            n["id"]: n
            for n in graph["claims"]
        }

        if len(self.nodes) != len(graph["claims"]):
            raise RuntimeError(
                f"{self.id}: duplicate node"
            )

        if self.target not in self.nodes:
            raise RuntimeError(
                f"{self.id}: missing target"
            )

        self.observed = {
            tuple(e)
            for e in graph["observed_edges"]
        }

        self.true = {
            tuple(e)
            for e in graph["true_edges"]
        }

        for kind, edges in [
            ("observed", self.observed),
            ("true", self.true),
        ]:
            for a, b in edges:
                if a not in self.nodes or b not in self.nodes:
                    raise RuntimeError(
                        f"{self.id}: unknown {kind} node"
                    )

                if (
                    self.nodes[a]["time"]
                    >= self.nodes[b]["time"]
                ):
                    raise RuntimeError(
                        f"{self.id}: invalid {kind} time"
                    )

        self.gold = graph.get(
            "gold_target_fact_origins", {}
        )

        if not isinstance(self.gold, dict):
            raise RuntimeError(
                f"{self.id}: invalid gold mapping"
            )

        for fact, origins in self.gold.items():
            if not isinstance(origins, list):
                raise RuntimeError(
                    f"{self.id}: {fact} origins not a list"
                )

            if any(o not in self.nodes for o in origins):
                raise RuntimeError(
                    f"{self.id}: unknown gold origin"
                )

        self.target_time = self.nodes[
            self.target
        ]["time"]

        # These are observable node candidates.
        # They do not depend on gold edges.
        self.candidates = sorted(
            [
                n for n in self.nodes
                if self.nodes[n]["time"]
                <= self.target_time
            ],
            key=lambda n: (
                self.nodes[n]["time"],
                n,
            ),
        )

        # E7-U PATCH:
        # Use the full observable target text.
        # No gold fact IDs enter model inputs.
        self.queries = [
            self.nodes[self.target]["text"]
        ]

        if not self.queries:
            raise RuntimeError(
                f"{self.id}: target has no query text"
            )

        self.query_gold, self.unmatched = (
            self.map_gold_to_queries()
        )

    def map_gold_to_queries(self):
        """
        Target-level supervision.

        Union of all unsupported fact origins.
        Used ONLY as training labels or evaluation gold.

        This does NOT claim fact-to-sentence alignment.
        No gold fields are passed to model features.
        """
        origin_union = set()

        for origins in self.gold.values():
            origin_union.update(origins)

        return [origin_union], []

    def ancestors(self, edges):
        parents = defaultdict(list)

        for a, b in edges:
            parents[b].append(a)

        found = {self.target}
        stack = [self.target]

        while stack:
            current = stack.pop()

            for p in parents[current]:
                if p not in found:
                    found.add(p)
                    stack.append(p)

        return found

    def candidate_scope(self, mode, inferred=None):
        if mode == "observed":
            return self.ancestors(self.observed)

        if mode == "augmented":
            return self.ancestors(
                self.observed | (inferred or set())
            )

        if mode == "temporal":
            return set(self.candidates)

        if mode == "true_oracle":
            return self.ancestors(self.true)

        raise ValueError(mode)


def build_views(groups):
    return {
        split: [GraphView(g) for g in groups[split]]
        for split in SPLITS
    }


def audit(views):
    graph_rows = []
    fact_rows = []
    query_rows = []

    for split, graphs in views.items():
        for g in graphs:
            observed = g.ancestors(g.observed)
            true = g.ancestors(g.true)

            gold_union = set().union(
                *(set(v) for v in g.gold.values())
            ) if g.gold else set()

            graph_rows.append({
                "split": split,
                "graph_id": g.id,
                "nodes": len(g.nodes),
                "true_edges": len(g.true),
                "observed_edges": len(g.observed),
                "unexpected_observed_edges": len(
                    g.observed - g.true
                ),
                "unsupported_fact_count": len(g.gold),
                "unique_origins": len(gold_union),
                "all_true_reachable": int(
                    gold_union <= true
                ),
                "all_observed_reachable": int(
                    gold_union <= observed
                ),
                "unassigned_gold_facts": len(g.unmatched),
                "target_query_available": int(
                    not g.unmatched
                ),
            })

            for fact, origins in g.gold.items():
                topic = text_tokens(
                    str(fact)
                    .split("_", 1)[-1]
                    .replace("_", " ")
                )

                matching_queries = [
                    j for j, text in enumerate(g.queries)
                    if topic
                    and topic <= text_tokens(text)
                ]

                for origin in origins:
                    introduced = g.nodes[origin].get(
                        "introduced_unsupported", []
                    )

                    fact_rows.append({
                        "split": split,
                        "graph_id": g.id,
                        "fact_id": fact,
                        "gold_origin": origin,
                        "origin_time": g.nodes[origin]["time"],
                        "topic_literal_match": int(
                            bool(matching_queries)
                        ),
                        "introduced_at_origin": int(
                            isinstance(introduced, list)
                            and fact in introduced
                        ),
                        "true_reachable": int(
                            origin in true
                        ),
                        "observed_reachable": int(
                            origin in observed
                        ),
                    })

            for q, sentence in enumerate(g.queries):
                query_rows.append({
                    "split": split,
                    "graph_id": g.id,
                    "query_id": q,
                    "query_text": sentence,
                    "gold_origin_count": len(
                        g.query_gold[q]
                    ),
                })

    gd = pd.DataFrame(graph_rows)
    fd = pd.DataFrame(fact_rows)
    qd = pd.DataFrame(query_rows)

    gd.to_csv(
        OUT / "mug_e7u_graph_audit.csv",
        index=False
    )

    fd.to_csv(
        OUT / "mug_e7u_fact_audit.csv",
        index=False
    )

    qd.to_csv(
        OUT / "mug_e7u_queries.csv",
        index=False
    )

    summary = gd.groupby(
        "split", as_index=False
    ).agg(
        graphs=("graph_id", "count"),
        multi_origin_graphs=(
            "unique_origins",
            lambda x: int((x >= 2).sum())
        ),
        fully_observed_reachable=(
            "all_observed_reachable", "mean"
        ),
        fully_true_reachable=(
            "all_true_reachable", "mean"
        ),
        target_query_available=(
            "target_query_available", "mean"
        ),
        unassigned_gold_facts=(
            "unassigned_gold_facts", "sum"
        ),
    )

    summary.to_csv(
        OUT / "mug_e7u_audit_summary.csv",
        index=False
    )

    log("\n========== U1 AUDIT ==========")
    log(summary.to_string(index=False))

    if len(fd):
        log(
            "[U1] Fact introduction agreement:",
            round(
                float(
                    fd["introduced_at_origin"].mean()
                ), 4
            )
        )

    unmatched = gd["unassigned_gold_facts"].sum()

    if unmatched:
        raise RuntimeError(
            f"Found {unmatched} unmapped gold fact IDs. "
            "Inspect mug_e7u_fact_audit.csv and "
            "mug_e7u_queries.csv before training. "
            "No gold facts will be silently dropped."
        )

    return gd, fd


class FeatureBuilder:
    def __init__(self, train_graphs):
        texts = []

        for g in train_graphs:
            texts.extend([
                n["text"]
                for n in g.nodes.values()
            ])
            texts.extend(g.queries)

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            max_features=12000,
            sublinear_tf=True,
        )

        self.vectorizer.fit(texts)

    def transform_graph(self, g):
        node_ids = list(g.nodes)

        texts = [
            g.nodes[n]["text"]
            for n in node_ids
        ]

        node_matrix = self.vectorizer.transform(
            texts
        )

        query_matrix = self.vectorizer.transform(
            g.queries
        )

        index = {
            n: i for i, n in enumerate(node_ids)
        }

        return node_matrix, query_matrix, index

    def node_features(
        self, g, node_id, q, matrices
    ):
        node_mat, query_mat, index = matrices

        node = g.nodes[node_id]
        target = g.nodes[g.target]

        qvec = query_mat[q]
        node_vec = node_mat[index[node_id]]
        target_vec = node_mat[index[g.target]]

        parents = [
            a for a, b in g.observed
            if b == node_id
        ]

        children = [
            b for a, b in g.observed
            if a == node_id
        ]

        query_tokens = text_tokens(g.queries[q])
        node_tokens = text_tokens(node["text"])

        parent_text = " ".join(
            g.nodes[p]["text"]
            for p in parents
        )

        parent_tokens = text_tokens(parent_text)

        # Did this particular sentence appear in a
        # directly observed parent? Not gold-based.
        parent_support = (
            max(
                cosine(
                    qvec,
                    node_mat[index[p]]
                )
                for p in parents
            )
            if parents else 0.0
        )

        earlier = [
            n for n in g.candidates
            if g.nodes[n]["time"] < node["time"]
        ]

        earlier_match = (
            max(
                cosine(
                    qvec,
                    node_mat[index[n]]
                )
                for n in earlier
            )
            if earlier else 0.0
        )

        sim = cosine(qvec, node_vec)

        time_fraction = (
            (node["time"] - 1)
            / max(1, g.target_time - 1)
        )

        novelty = 1.0 - parent_support

        return np.array([
            sim,
            cosine(node_vec, target_vec),
            overlap(query_tokens, node_tokens),
            overlap(query_tokens, parent_tokens),
            parent_support,
            earlier_match,
            sim - earlier_match,
            sim * novelty,
            novelty,
            time_fraction,
            (g.target_time - node["time"])
            / max(1, g.target_time),
            min(len(parents), 8) / 8.0,
            min(len(children), 8) / 8.0,
            float(node_id == g.target),
            float(node_id in g.ancestors(g.observed)),
        ], dtype=np.float32)

    def edge_features(self, g, a, b, matrices):
        node_mat, _, index = matrices

        ta = text_tokens(g.nodes[a]["text"])
        tb = text_tokens(g.nodes[b]["text"])

        delta = (
            g.nodes[b]["time"]
            - g.nodes[a]["time"]
        )

        return np.array([
            cosine(
                node_mat[index[a]],
                node_mat[index[b]],
            ),
            overlap(ta, tb),
            len(ta & tb) / max(1, len(tb)),
            len(ta & tb) / max(1, len(ta)),
            min(delta, 30) / 30.0,
            1.0 / max(1, delta),
            len(ta) / 100.0,
            len(tb) / 100.0,
        ], dtype=np.float32)


def graph_temporal_pairs(g):
    nodes = g.candidates

    for a in nodes:
        for b in nodes:
            if g.nodes[a]["time"] < g.nodes[b]["time"]:
                yield a, b


def build_edge_training(views, fb, seed):
    rng = np.random.default_rng(seed)

    xs = []
    ys = []

    for g in views["train"]:
        matrices = fb.transform_graph(g)

        positives = []
        negatives = []

        for a, b in graph_temporal_pairs(g):
            if (a, b) in g.observed:
                continue

            x = fb.edge_features(
                g, a, b, matrices
            )

            if (a, b) in g.true:
                positives.append(x)
            else:
                negatives.append(x)

        if positives:
            xs.extend(positives)
            ys.extend([1] * len(positives))

        if negatives:
            count = min(
                len(negatives),
                max(4, len(positives) * 4)
            )

            chosen = rng.choice(
                len(negatives),
                count,
                replace=False,
            )

            xs.extend(
                negatives[j] for j in chosen
            )

            ys.extend([0] * count)

    if len(set(ys)) < 2:
        raise RuntimeError(
            "Missing-edge training has only one class"
        )

    return np.stack(xs), np.asarray(ys)


def edge_scores(graphs, fb, model):
    records = {}

    for g in graphs:
        matrices = fb.transform_graph(g)
        pairs = [
            (a, b)
            for a, b in graph_temporal_pairs(g)
            if (a, b) not in g.observed
        ]

        if not pairs:
            records[g.id] = []
            continue

        X = np.stack([
            fb.edge_features(
                g, a, b, matrices
            )
            for a, b in pairs
        ])

        probabilities = model.predict_proba(X)[:, 1]

        records[g.id] = [
            (a, b, float(p))
            for (a, b), p
            in zip(pairs, probabilities)
        ]

    return records


def infer_edges(g, scores, threshold, max_per_node=3):
    by_destination = defaultdict(list)

    for a, b, score in scores:
        if score >= threshold:
            by_destination[b].append(
                (score, a, b)
            )

    inferred = set()

    for b, ranked in by_destination.items():
        ranked.sort(
            key=lambda row: (
                -row[0], row[1]
            )
        )

        for _, a, b in ranked[:max_per_node]:
            inferred.add((a, b))

    return inferred


def edge_quality(graphs, score_map, threshold):
    tp = fp = fn = 0

    rows = []

    for g in graphs:
        inferred = infer_edges(
            g, score_map[g.id], threshold
        )

        gold_missing = g.true - g.observed

        a = len(inferred & gold_missing)
        b = len(inferred - gold_missing)
        c = len(gold_missing - inferred)

        tp += a
        fp += b
        fn += c

        rows.append({
            "graph_id": g.id,
            "missing_true_edges": len(gold_missing),
            "predicted_missing_edges": len(inferred),
            "missing_edge_tp": a,
            "missing_edge_fp": b,
            "missing_edge_fn": c,
        })

    return {
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2*tp + fp + fn),
    }, pd.DataFrame(rows)


def tune_edge_threshold(graphs, fb, seed):
    X, y = build_edge_training(
        {"train": graphs["train"]},
        fb,
        seed,
    )

    model = LogisticRegression(
        max_iter=600,
        class_weight="balanced",
        random_state=seed,
    )

    model.fit(X, y)

    val_scores = edge_scores(
        graphs["val"], fb, model
    )

    best = None

    for threshold in np.linspace(
        0.1, 0.95, 18
    ):
        stats, _ = edge_quality(
            graphs["val"],
            val_scores,
            threshold,
        )

        objective = (
            stats["f1"],
            stats["precision"],
            threshold,
        )

        if best is None or objective > best[0]:
            best = (
                objective,
                float(threshold)
            )

    return model, best[1]


def build_origin_train(graphs, fb, seed):
    rng = np.random.default_rng(seed)

    X = []
    y = []

    for g in graphs:
        matrices = fb.transform_graph(g)

        for q, gold in enumerate(g.query_gold):
            positive = []
            negative = []

            for n in g.candidates:
                features = fb.node_features(
                    g, n, q, matrices
                )

                if n in gold:
                    positive.append(features)
                else:
                    negative.append(features)

            X.extend(positive)
            y.extend([1] * len(positive))

            if negative:
                count = (
                    min(len(negative), max(5, 5*len(positive)))
                    if positive else min(5, len(negative))
                )

                selected = rng.choice(
                    len(negative),
                    count,
                    replace=False,
                )

                X.extend(
                    negative[i]
                    for i in selected
                )

                y.extend([0] * count)

    if len(set(y)) < 2:
        raise RuntimeError(
            "Origin training has only one class"
        )

    return np.stack(X), np.asarray(y)


def predict_probabilities(graphs, fb, model):
    result = {}

    for g in graphs:
        matrices = fb.transform_graph(g)

        for q in range(len(g.queries)):
            X = np.stack([
                fb.node_features(
                    g, n, q, matrices
                )
                for n in g.candidates
            ])

            scores = model.predict_proba(X)[:, 1]

            result[(g.id, q)] = {
                n: float(p)
                for n, p
                in zip(g.candidates, scores)
            }

    return result


def decode(g, probabilities, mode, threshold, cap, inferred):
    available = g.candidate_scope(
        mode, inferred
    )

    ranked = sorted(
        (
            (n, p)
            for n, p in probabilities.items()
            if n in available and p >= threshold
        ),
        key=lambda item: (
            -item[1],
            g.nodes[item[0]]["time"],
            item[0]
        ),
    )

    # Empty set is always permitted.
    return {
        n for n, _ in ranked[:cap]
    }


def evaluate(
    graphs,
    probabilities,
    mode,
    threshold,
    cap,
    inferred_map=None,
    seed=None,
):
    rows = []

    for g in graphs:
        inferred = (
            inferred_map.get(g.id, set())
            if inferred_map else set()
        )

        scope = g.candidate_scope(
            mode, inferred
        )

        for q, gold in enumerate(g.query_gold):
            prediction = decode(
                g,
                probabilities[(g.id, q)],
                mode,
                threshold,
                cap,
                inferred,
            )

            tp = len(prediction & gold)
            fp = len(prediction - gold)
            fn = len(gold - prediction)

            rows.append({
                "graph_id": g.id,
                "query_id": q,
                "query_text": g.queries[q],
                "mode": mode,
                "seed": seed,
                "gold_count": len(gold),
                "pred_count": len(prediction),
                "gold_reachable": int(
                    gold <= scope
                ),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "exact": int(
                    prediction == gold
                ),
                "gold_origin_ids": json.dumps(
                    sorted(gold)
                ),
                "pred_origin_ids": json.dumps(
                    sorted(prediction)
                ),
            })

    df = pd.DataFrame(rows)

    tp = df["tp"].sum()
    fp = df["fp"].sum()
    fn = df["fn"].sum()

    nonempty = df[
        df["gold_count"] > 0
    ]

    multi = df[
        df["gold_count"] >= 2
    ]

    return {
        "queries": len(df),
        "exact": float(df["exact"].mean()),
        "nonempty_exact": (
            float(nonempty["exact"].mean())
            if len(nonempty) else np.nan
        ),
        "multi_exact": (
            float(multi["exact"].mean())
            if len(multi) else np.nan
        ),
        "origin_f1": float(
            2*tp/max(1, 2*tp + fp + fn)
        ),
        "count_mae": float(
            (
                df["pred_count"]
                - df["gold_count"]
            ).abs().mean()
        ),
        "empty_prediction_rate": float(
            (df["pred_count"] == 0).mean()
        ),
        "gold_reachability": float(
            df["gold_reachable"].mean()
        ),
    }, df


def tune_decoder(
    graphs, probabilities,
    mode, inferred_map=None
):
    best = None

    for threshold in np.linspace(
        0.05, 0.95, 19
    ):
        for cap in (1, 2, 3, 5, 8):
            stats, _ = evaluate(
                graphs,
                probabilities,
                mode,
                float(threshold),
                cap,
                inferred_map,
            )

            objective = (
                stats["nonempty_exact"]
                if np.isfinite(
                    stats["nonempty_exact"]
                ) else -1,
                stats["origin_f1"],
                stats["exact"],
                -cap,
            )

            if best is None or objective > best[0]:
                best = (
                    objective,
                    float(threshold),
                    cap,
                    stats,
                )

    return best[1], best[2], best[3]


def graph_reachability(graphs, inferred_map=None):
    rows = []

    for g in graphs:
        gold_union = set().union(
            *(set(x) for x in g.gold.values())
        ) if g.gold else set()

        obs = g.candidate_scope("observed")
        true = g.candidate_scope("true_oracle")
        aug = g.candidate_scope(
            "augmented",
            inferred_map.get(g.id, set())
            if inferred_map else set()
        )

        rows.append({
            "graph_id": g.id,
            "nonempty": int(bool(gold_union)),
            "multi": int(len(gold_union) >= 2),
            "obs_full": int(gold_union <= obs),
            "aug_full": int(gold_union <= aug),
            "true_full": int(gold_union <= true),
        })

    return pd.DataFrame(rows)


def run_experiment(views, seeds):
    fb = FeatureBuilder(views["train"])

    all_results = []
    all_cases = []
    edge_results = []
    graph_results = []
    tuning_results = []

    for seed in seeds:
        log("\n========== E7-U SEED", seed, "==========")

        edge_model, edge_threshold = (
            tune_edge_threshold(views, fb, seed)
        )

        val_edge_scores = edge_scores(
            views["val"], fb, edge_model
        )

        test_edge_scores = edge_scores(
            views["test"], fb, edge_model
        )

        val_inferred = {
            g.id: infer_edges(
                g,
                val_edge_scores[g.id],
                edge_threshold,
            )
            for g in views["val"]
        }

        test_inferred = {
            g.id: infer_edges(
                g,
                test_edge_scores[g.id],
                edge_threshold,
            )
            for g in views["test"]
        }

        edge_stats, edge_detail = edge_quality(
            views["test"],
            test_edge_scores,
            edge_threshold,
        )

        edge_results.append({
            "seed": seed,
            "threshold": edge_threshold,
            **edge_stats,
        })

        edge_detail["seed"] = seed

        edge_detail.to_csv(
            OUT / f"mug_e7u_missing_edges_seed{seed}.csv",
            index=False,
        )

        X, y = build_origin_train(
            views["train"], fb, seed
        )

        model = LogisticRegression(
            max_iter=900,
            class_weight="balanced",
            random_state=seed,
        )

        model.fit(X, y)

        val_p = predict_probabilities(
            views["val"], fb, model
        )

        test_p = predict_probabilities(
            views["test"], fb, model
        )

        for mode in (
            "observed",
            "augmented",
            "temporal",
            "true_oracle",
        ):
            val_inferred_for_mode = (
                val_inferred
                if mode == "augmented"
                else None
            )

            test_inferred_for_mode = (
                test_inferred
                if mode == "augmented"
                else None
            )

            # Oracle is diagnostic; never use test truth
            # for fitting or validation selection.
            threshold, cap, val_stats = tune_decoder(
                views["val"],
                val_p,
                mode,
                val_inferred_for_mode,
            )

            stats, cases = evaluate(
                views["test"],
                test_p,
                mode,
                threshold,
                cap,
                test_inferred_for_mode,
                seed,
            )

            all_results.append({
                "seed": seed,
                "mode": mode,
                "threshold": threshold,
                "cap": cap,
                **stats,
            })

            tuning_results.append({
                "seed": seed,
                "mode": mode,
                "threshold": threshold,
                "cap": cap,
                "val_nonempty_exact": (
                    val_stats["nonempty_exact"]
                ),
            })

            all_cases.append(cases)

            log(
                "[U RESULT]",
                mode,
                "exact=", round(stats["exact"], 4),
                "nonempty=", round(
                    stats["nonempty_exact"], 4
                ),
                "multi=", round(
                    stats["multi_exact"], 4
                ),
                "F1=", round(
                    stats["origin_f1"], 4
                ),
            )

        gr = graph_reachability(
            views["test"], test_inferred
        )

        gr["seed"] = seed
        graph_results.append(gr)

        pd.DataFrame(all_results).to_csv(
            OUT / "mug_e7u_seed_results.csv",
            index=False
        )

        pd.concat(
            all_cases, ignore_index=True
        ).to_csv(
            OUT / "mug_e7u_query_predictions.csv",
            index=False
        )

    result_df = pd.DataFrame(all_results)

    summary = (
        result_df.groupby(
            "mode", as_index=False
        ).agg(
            exact=("exact", "mean"),
            nonempty_exact=(
                "nonempty_exact", "mean"
            ),
            multi_exact=("multi_exact", "mean"),
            origin_f1=("origin_f1", "mean"),
            count_mae=("count_mae", "mean"),
            empty_prediction_rate=(
                "empty_prediction_rate", "mean"
            ),
            gold_reachability=(
                "gold_reachability", "mean"
            ),
        )
    )

    summary.to_csv(
        OUT / "mug_e7u_summary.csv",
        index=False
    )

    pd.DataFrame(edge_results).to_csv(
        OUT / "mug_e7u_missing_edge_summary.csv",
        index=False
    )

    pd.DataFrame(tuning_results).to_csv(
        OUT / "mug_e7u_val_configs.csv",
        index=False
    )

    reach = pd.concat(
        graph_results, ignore_index=True
    )

    reach.to_csv(
        OUT / "mug_e7u_reachability_cases.csv",
        index=False
    )

    reach_summary = (
        reach.groupby("seed", as_index=False)
        .agg(
            observed=("obs_full", "mean"),
            augmented=("aug_full", "mean"),
            true_oracle=("true_full", "mean"),
        )
    )

    reach_summary.to_csv(
        OUT / "mug_e7u_reachability_summary.csv",
        index=False
    )


    # Efficient paired graph-cluster bootstrap.
    # Keep all queries within each graph together.
    cases = pd.concat(all_cases, ignore_index=True)

    graph_ids = sorted({
        g.id for g in views["test"]
    })

    graph_index = {
        gid: j for j, gid in enumerate(graph_ids)
    }

    seed_index = {
        seed: i for i, seed in enumerate(seeds)
    }

    metric_filters = {
        "all_exact": lambda x: np.ones(
            len(x), dtype=bool
        ),
        "nonempty_exact": lambda x: (
            x["gold_count"].to_numpy() > 0
        ),
        "multi_exact": lambda x: (
            x["gold_count"].to_numpy() >= 2
        ),
    }

    matrices = {}

    for mode in (
        "observed", "augmented", "temporal"
    ):
        frame = cases[cases["mode"] == mode]

        for metric, filtering in metric_filters.items():
            selected = frame.loc[filtering(frame)]

            matrix = np.zeros(
                (len(seeds), len(graph_ids), 2),
                dtype=np.float64,
            )

            for row in selected.itertuples(index=False):
                si = seed_index[row.seed]
                gi = graph_index[row.graph_id]

                matrix[si, gi, 0] += row.exact
                matrix[si, gi, 1] += 1

            matrices[(mode, metric)] = matrix

    rng = np.random.default_rng(20261109)

    # Counts of sampled graph IDs per bootstrap draw.
    weights = np.zeros(
        (1501, len(graph_ids)),
        dtype=np.float64,
    )

    weights[0, :] = 1.0

    for rep in range(1, 1501):
        sampled = rng.integers(
            0, len(graph_ids), len(graph_ids)
        )
        weights[rep] = np.bincount(
            sampled,
            minlength=len(graph_ids),
        )

    bootstrap_rows = []

    for candidate_mode in ("augmented", "temporal"):
        for metric in metric_filters:
            a = matrices[(candidate_mode, metric)]
            b = matrices[("observed", metric)]

            # Shape: bootstrap_draws x seeds x {sum,count}
            aa = np.einsum("dg,sgk->dsk", weights, a)
            bb = np.einsum("dg,sgk->dsk", weights, b)

            ar = np.divide(
                aa[:, :, 0],
                aa[:, :, 1],
                out=np.full(
                    aa[:, :, 0].shape, np.nan
                ),
                where=aa[:, :, 1] > 0,
            )

            br = np.divide(
                bb[:, :, 0],
                bb[:, :, 1],
                out=np.full(
                    bb[:, :, 0].shape, np.nan
                ),
                where=bb[:, :, 1] > 0,
            )

            differences = np.nanmean(
                ar - br, axis=1
            )

            valid = differences[1:][
                np.isfinite(differences[1:])
            ]

            if len(valid) < 100:
                raise RuntimeError(
                    "Too few valid bootstrap samples"
                )

            lo, hi = np.quantile(
                valid, [0.025, 0.975]
            )

            bootstrap_rows.append({
                "comparison": (
                    candidate_mode + "_minus_observed"
                ),
                "metric": metric,
                "delta": float(differences[0]),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
                "graphs": len(graph_ids),
                "bootstrap_reps": 1500,
            })

    boot = pd.DataFrame(bootstrap_rows)

    boot.to_csv(
        OUT / "mug_e7u_paired_bootstrap.csv",
        index=False
    )

    log("\n========== E7-U SUMMARY ==========")
    log(summary.to_string(index=False))

    log("\n========== E7-U REACHABILITY ==========")
    log(reach_summary.to_string(index=False))

    log("\n========== E7-U MISSING EDGE ==========")
    log(pd.DataFrame(edge_results).to_string(index=False))

    log("\n========== E7-U BOOTSTRAP ==========")
    log(boot.to_string(index=False))

    log(
        "\n[NOTE] Exploratory results. "
        "The V5 test set has already been examined."
    )

    log("\n[DONE] E7-U completed successfully")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audit-only",
        action="store_true",
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=SEEDS,
    )

    args = parser.parse_args()

    groups = load_dataset()
    views = build_views(groups)

    audit(views)

    if args.audit_only:
        log("\n[DONE] U1 audit only")
        return

    run_experiment(
        views,
        args.seeds,
    )


if __name__ == "__main__":
    main()
