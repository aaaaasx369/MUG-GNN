#!/usr/bin/env python3
"""
E7-AA / AB / AC

AA: V6 semantic challenge with unseen template families,
    lexical collision and minimal-pair polarity tests.

AB: Independently generated multi-origin provenance DAGs,
    graph-level out-of-fold cardinality training,
    nonlinear fact-origin ranking and Oracle Count audit.

AC: Matched edge-dropout evaluation at 0, 25, 50, 75%.
    Observed, Hard, Soft and Temporal candidate modes.
    Graph-cluster paired bootstrap.

Synthetic labels are programmatically generated.
They are NOT human-validated semantic annotations.
"""

import argparse
import json
import re
import hashlib

from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score


FACTS = {
    "u_demand": (
        "demand",
        "demand unexpectedly rose"
    ),
    "u_production": (
        "production",
        "production unexpectedly accelerated"
    ),
    "u_revenue": (
        "revenue",
        "revenue unexpectedly increased"
    ),
    "u_sales": (
        "sales",
        "sales unexpectedly surged"
    ),
    "u_numeric": (
        "measurements",
        "measurements were unexpectedly revised"
    ),
    "u_causal": (
        "the causal link",
        "the causal link was newly asserted"
    ),
}

# Different target clause families by split.
# Positive and negative variants retain the same
# fact-specific surface phrase.

CLAUSES = {
    "train": [
        (
            "The briefing states that {claim}.",
            "The briefing does not state that {claim}."
        ),
        (
            "Analysts report that {claim}.",
            "Analysts reject the assertion that {claim}."
        ),
    ],
    "val": [
        (
            "The note contends {claim}.",
            "The note denies the contention that {claim}."
        ),
    ],
    "test": [
        (
            "According to the dispatch, {claim}.",
            "Contrary to the dispatch, it is false that {claim}."
        ),
        (
            "The record maintains {claim}.",
            "The record explicitly disputes that {claim}."
        ),
    ],
}

ORIGINS = {
    "train": [
        "A source bulletin asserted: {claim}.",
        "In a field report, investigators stated: {claim}.",
    ],
    "val": [
        "The early dispatch alleged: {claim}.",
    ],
    "test": [
        "A witness statement reported: {claim}.",
        "Initial correspondence suggested: {claim}.",
    ],
}

RELAYS = {
    "train": [
        "A later report repeated the claim that {claim}.",
        "The downstream digest echoed: {claim}.",
    ],
    "val": [
        "The following summary circulated: {claim}.",
    ],
    "test": [
        "A retrospective memo reiterated: {claim}.",
        "A subsequent notice passed along: {claim}.",
    ],
}


def stable_seed(*values):
    raw = "|".join(map(str, values)).encode()
    return int(
        hashlib.sha256(raw).hexdigest()[:8],
        16
    )


def make_graph(split, index, seed):
    rng = np.random.default_rng(
        stable_seed("graph", seed, split, index)
    )

    facts = list(FACTS)

    n_active = int(
        rng.choice(
            [0, 1, 2, 3],
            p=[0.18, 0.34, 0.30, 0.18]
        )
    )

    active = list(
        rng.choice(
            facts,
            size=n_active,
            replace=False
        )
    )

    nodes = []
    edges = []
    gold = {}
    node_number = 0

    def add_node(text):
        nonlocal node_number

        node_id = f"n{node_number:03d}"
        node_number += 1

        nodes.append({
            "id": node_id,
            "time": node_number,
            "text": text,
        })

        return node_id

    incoming = []

    for fact in active:
        claim = FACTS[fact][1]

        # Independent first-introduction sources.
        k = int(
            rng.choice(
                [1, 2, 3],
                p=[0.35, 0.40, 0.25]
            )
        )

        gold[fact] = []

        for _ in range(k):
            origin_text = str(
                rng.choice(ORIGINS[split])
            ).format(claim=claim)

            origin = add_node(origin_text)
            gold[fact].append(origin)

            previous = origin

            # Each source propagates through a chain.
            for _ in range(
                int(rng.integers(1, 3))
            ):
                relay_text = str(
                    rng.choice(RELAYS[split])
                ).format(claim=claim)

                relay = add_node(relay_text)

                edges.append([
                    previous,
                    relay
                ])

                previous = relay

            incoming.append(previous)

    # Add distractors involving related fact words,
    # but without introducing an active target fact.

    others = [
        f for f in facts
        if f not in active
    ]

    if others:
        n_distractors = min(
            len(others),
            int(rng.integers(1, 4))
        )

        distractors = rng.choice(
            others,
            size=n_distractors,
            replace=False
        )

        for fact in distractors:
            claim = FACTS[fact][1]

            first = add_node(
                "A separate note disputes the claim "
                f"that {claim}."
            )

            if rng.random() < 0.5:
                last = add_node(
                    "The appendix mentions "
                    f"{FACTS[fact][0]} without "
                    "endorsing the change."
                )

                edges.append([first, last])
                incoming.append(last)
            else:
                incoming.append(first)

    # Construct target with positive and negative
    # facts sharing much of the same vocabulary.

    negative_facts = (
        list(
            rng.choice(
                others,
                size=min(len(others), 2),
                replace=False
            )
        )
        if others else []
    )

    sentences = []

    for fact in active + negative_facts:
        positive, negative = CLAUSES[split][
            int(rng.integers(len(CLAUSES[split])))
        ]

        template = (
            positive
            if fact in active
            else negative
        )

        sentences.append(
            template.format(
                claim=FACTS[fact][1]
            )
        )

    rng.shuffle(sentences)

    if not sentences:
        sentences = [
            "The review provides no revised "
            "measurements or assertions."
        ]

    target = add_node(" ".join(sentences))

    for parent in incoming:
        edges.append([parent, target])

    return {
        "graph_id": f"v6_{split}_{index:05d}",
        "target": target,
        "claims": nodes,
        "true_edges": edges,
        "gold_target_fact_origins": gold,
        "split": split,
        "generation_seed": seed,
        "benchmark_version": "v6_controlled_synthetic",
    }


class Graph:
    def __init__(self, graph):
        self.id = graph["graph_id"]

        self.nodes = {
            n["id"]: n
            for n in graph["claims"]
        }

        self.target = graph["target"]

        self.true = {
            tuple(edge)
            for edge in graph["true_edges"]
        }

        self.gold = {
            fact: set(origins)
            for fact, origins
            in graph["gold_target_fact_origins"].items()
        }

        self.candidates = sorted(
            self.nodes,
            key=lambda node: (
                self.nodes[node]["time"],
                node
            ),
        )

        self.observed = set(self.true)

    def ancestors(self, edges):
        parents = defaultdict(list)

        for source, destination in edges:
            parents[destination].append(source)

        visited = {self.target}
        stack = [self.target]

        while stack:
            current = stack.pop()

            for parent in parents[current]:
                if parent not in visited:
                    visited.add(parent)
                    stack.append(parent)

        return visited

    @property
    def target_text(self):
        return self.nodes[self.target]["text"]


def write_data(out, n_train, n_val, n_test, seed):
    data_dir = out / "data"
    data_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    views = {}

    for split, n in [
        ("train", n_train),
        ("val", n_val),
        ("test", n_test),
    ]:
        graphs = [
            make_graph(
                split,
                index,
                seed
            )
            for index in range(n)
        ]

        path = data_dir / f"v6_{split}.json"

        path.write_text(
            json.dumps(
                graphs,
                indent=2
            ),
            encoding="utf-8",
        )

        views[split] = [
            Graph(g)
            for g in graphs
        ]

    all_ids = [
        g.id
        for split in views
        for g in views[split]
    ]

    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError(
            "Duplicate graph IDs across splits"
        )

    return views


def dropout(graph, rate, seed):
    # Same random stream for every dropout rate.
    # Higher dropout rates have nested missing edges.

    rng = np.random.default_rng(
        stable_seed(
            "drop",
            seed,
            graph.id
        )
    )

    edges = sorted(graph.true)

    return {
        edge
        for edge in edges
        if rng.random() >= rate
    }


class TextFeatures:
    def __init__(self, train_graphs):
        texts = [
            node["text"]
            for graph in train_graphs
            for node in graph.nodes.values()
        ]

        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=1,
            max_features=16000,
        )

        self.vectorizer.fit(texts)

    def cache(self, graph):
        names = list(graph.nodes)

        matrix = self.vectorizer.transform([
            graph.nodes[n]["text"]
            for n in names
        ])

        index = {
            name: i
            for i, name in enumerate(names)
        }

        return matrix, index

    def node_vec(self, graph, fact, node, cache):
        matrix, index = cache

        topic = FACTS[fact][0].lower()
        claim = FACTS[fact][1]

        node_text = (
            graph.nodes[node]["text"].lower()
        )

        query = self.vectorizer.transform([
            claim
        ])

        similarity = float(
            matrix[index[node]]
            .multiply(query)
            .sum()
        )

        parents = [
            a for a, b in graph.observed
            if b == node
        ]

        parent_scores = [
            float(
                matrix[index[parent]]
                .multiply(query)
                .sum()
            )
            for parent in parents
        ]

        earlier = [
            candidate
            for candidate in graph.candidates
            if graph.nodes[candidate]["time"]
            < graph.nodes[node]["time"]
        ]

        earlier_max = max(
            (
                float(
                    matrix[index[p]]
                    .multiply(query)
                    .sum()
                )
                for p in earlier
            ),
            default=0.0,
        )

        inherited = max(
            parent_scores,
            default=0.0
        )

        target_similarity = float(
            matrix[index[node]]
            .multiply(
                matrix[index[graph.target]]
            )
            .sum()
        )

        return np.array([
            similarity,
            target_similarity,
            inherited,
            earlier_max,
            similarity - inherited,
            similarity - earlier_max,
            float(topic in node_text),
            float(
                "disput" in node_text
                or "reject" in node_text
            ),
            float(
                "repeat" in node_text
                or "echo" in node_text
                or "reiterat" in node_text
            ),
            float(
                "assert" in node_text
                or "alleg" in node_text
                or "report" in node_text
            ),
            graph.nodes[node]["time"]
            / max(1, len(graph.nodes)),
            len(parents) / 8.0,
            sum(
                a == node
                for a, b in graph.observed
            ) / 8.0,
            float(node == graph.target),
            float(
                node in graph.ancestors(
                    graph.observed
                )
            ),
            len(node_text) / 250.0,
        ], dtype=np.float32)

    def edge_vec(
        self,
        graph,
        source,
        destination,
        cache
    ):
        matrix, index = cache

        source_tokens = set(
            re.findall(
                r"\w+",
                graph.nodes[source]["text"].lower()
            )
        )

        destination_tokens = set(
            re.findall(
                r"\w+",
                graph.nodes[destination]["text"].lower()
            )
        )

        intersection = len(
            source_tokens & destination_tokens
        )

        return np.array([
            float(
                matrix[index[source]]
                .multiply(
                    matrix[index[destination]]
                )
                .sum()
            ),
            intersection / max(
                1,
                len(
                    source_tokens | destination_tokens
                )
            ),
            intersection / max(
                1,
                len(destination_tokens)
            ),
            (
                graph.nodes[destination]["time"]
                - graph.nodes[source]["time"]
            ) / max(1, len(graph.nodes)),
            float(destination == graph.target),
            len(source_tokens) / 35.0,
            len(destination_tokens) / 35.0,
        ], dtype=np.float32)


def origin_train(graphs, features, seed):
    rng = np.random.default_rng(seed)

    X, y = [], []

    for graph in graphs:
        cache = features.cache(graph)

        for fact in FACTS:
            positives = []
            negatives = []

            for node in graph.candidates:
                x = features.node_vec(
                    graph,
                    fact,
                    node,
                    cache
                )

                if node in graph.gold.get(
                    fact, set()
                ):
                    positives.append(x)
                else:
                    negatives.append(x)

            X.extend(positives)
            y.extend(
                [1] * len(positives)
            )

            if negatives:
                count = min(
                    len(negatives),
                    max(5, 4 * len(positives))
                )

                indices = rng.choice(
                    len(negatives),
                    size=count,
                    replace=False,
                )

                X.extend(
                    negatives[j]
                    for j in indices
                )

                y.extend([0] * count)

    model = ExtraTreesClassifier(
        n_estimators=70,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=3,
        random_state=seed,
    )

    model.fit(
        np.stack(X),
        np.asarray(y)
    )

    return model


def origin_predict(graphs, features, model):
    result = {}

    for graph in graphs:
        cache = features.cache(graph)

        for fact in FACTS:
            X = np.stack([
                features.node_vec(
                    graph,
                    fact,
                    node,
                    cache
                )
                for node in graph.candidates
            ])

            positive_index = list(
                model.classes_
            ).index(1)

            probability = (
                model.predict_proba(X)[
                    :, positive_index
                ]
            )

            result[(graph.id, fact)] = {
                node: float(p)
                for node, p in zip(
                    graph.candidates,
                    probability
                )
            }

    return result


def detector_fit(train):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=12000,
        sublinear_tf=True,
    )

    X = vectorizer.fit_transform([
        g.target_text
        for g in train
    ])

    models = {}

    for fact in FACTS:
        y = np.array([
            int(fact in g.gold)
            for g in train
        ])

        if len(set(y)) < 2:
            models[fact] = float(y[0])
            continue

        model = LogisticRegression(
            max_iter=600,
            class_weight="balanced",
        )

        model.fit(X, y)
        models[fact] = model

    return vectorizer, models


def detector_scores(graphs, vectorizer, models):
    matrix = vectorizer.transform([
        g.target_text
        for g in graphs
    ])

    result = {}

    for i, graph in enumerate(graphs):
        values = {}

        for fact, model in models.items():
            if isinstance(model, float):
                p = model
            else:
                p = model.predict_proba(
                    matrix[i]
                )[0, 1]

            values[fact] = float(p)

        result[graph.id] = values

    return result


def fact_f1(graphs, probabilities, threshold):
    tp = fp = fn = exact = 0

    for graph in graphs:
        predicted = {
            fact
            for fact, p
            in probabilities[graph.id].items()
            if p >= threshold
        }

        gold = set(graph.gold)

        tp += len(predicted & gold)
        fp += len(predicted - gold)
        fn += len(gold - predicted)

        exact += int(predicted == gold)

    return (
        2 * tp / max(1, 2 * tp + fp + fn),
        exact / len(graphs),
    )


def count_features(graph, fact, scores, fact_probability):
    ranked = sorted(
        scores.values(),
        reverse=True
    )

    ranked += [0.0] * max(
        0,
        7 - len(ranked)
    )

    observed = graph.ancestors(
        graph.observed
    )

    observed_scores = sorted(
        [
            scores[node]
            for node in observed
        ],
        reverse=True
    )

    observed_scores += [0.0] * max(
        0,
        3 - len(observed_scores)
    )

    return np.array([
        fact_probability,
        len(graph.nodes) / 40.0,
        len(graph.observed) / 70.0,
        len(observed) / 40.0,
        np.mean(list(scores.values())),
        np.std(list(scores.values())),
        *ranked[:7],
        *observed_scores[:3],
        ranked[0] - ranked[1],
        ranked[1] - ranked[2],
        ranked[2] - ranked[3],
        sum(
            v > 0.3
            for v in scores.values()
        ) / 20.0,
        sum(
            v > 0.6
            for v in scores.values()
        ) / 20.0,
    ], dtype=np.float32)


def oof_count(train, seed):
    splitter = KFold(
        n_splits=3,
        shuffle=True,
        random_state=seed,
    )

    X, y = [], []

    for fold, (train_idx, held_idx) in enumerate(
        splitter.split(train),
        start=1,
    ):
        fit = [
            train[i]
            for i in train_idx
        ]

        held = [
            train[j]
            for j in held_idx
        ]

        features = TextFeatures(fit)

        ranker = origin_train(
            fit,
            features,
            seed + fold * 101
        )

        detector_vec, detectors = (
            detector_fit(fit)
        )

        fact_probs = detector_scores(
            held,
            detector_vec,
            detectors
        )

        origin_probs = origin_predict(
            held,
            features,
            ranker
        )

        for graph in held:
            for fact in FACTS:
                X.append(
                    count_features(
                        graph,
                        fact,
                        origin_probs[
                            (graph.id, fact)
                        ],
                        fact_probs[graph.id][fact],
                    )
                )

                y.append(
                    len(
                        graph.gold.get(
                            fact, set()
                        )
                    )
                )

        print(
            f"[AB OOF] seed={seed} "
            f"fold={fold}/3",
            flush=True
        )

    model = ExtraTreesClassifier(
        n_estimators=100,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=3,
        random_state=seed,
    )

    model.fit(
        np.stack(X),
        y
    )

    return model


def edge_train(graphs, features, seed):
    rng = np.random.default_rng(seed)

    X, y = [], []

    for graph in graphs:
        cache = features.cache(graph)

        positives = []
        negatives = []

        for source in graph.candidates:
            for destination in graph.candidates:
                delta = (
                    graph.nodes[destination]["time"]
                    - graph.nodes[source]["time"]
                )

                if delta <= 0:
                    continue

                if (source, destination) in graph.observed:
                    continue

                if delta > 7 and destination != graph.target:
                    continue

                x = features.edge_vec(
                    graph,
                    source,
                    destination,
                    cache
                )

                if (source, destination) in graph.true:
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

            indices = rng.choice(
                len(negatives),
                size=count,
                replace=False
            )

            X.extend(
                negatives[j]
                for j in indices
            )

            y.extend([0] * count)

    model = LogisticRegression(
        max_iter=700,
        class_weight="balanced",
        random_state=seed,
    )

    model.fit(
        np.stack(X),
        np.array(y)
    )

    return model


def edge_scores(graph, features, model):
    cache = features.cache(graph)

    pairs = []
    X = []

    for source in graph.candidates:
        for destination in graph.candidates:
            delta = (
                graph.nodes[destination]["time"]
                - graph.nodes[source]["time"]
            )

            if delta <= 0:
                continue

            if (source, destination) in graph.observed:
                continue

            if delta > 7 and destination != graph.target:
                continue

            pairs.append(
                (source, destination)
            )

            X.append(
                features.edge_vec(
                    graph,
                    source,
                    destination,
                    cache
                )
            )

    if not pairs:
        return []

    probabilities = (
        model.predict_proba(
            np.stack(X)
        )[:, 1]
    )

    return [
        (source, destination, float(p))
        for (source, destination), p
        in zip(pairs, probabilities)
    ]


def inferred_edges(records, threshold, max_in=3):
    grouped = defaultdict(list)

    for source, destination, probability in records:
        if probability >= threshold:
            grouped[destination].append(
                (source, destination, probability)
            )

    inferred = set()

    for destination, items in grouped.items():
        ranked = sorted(
            items,
            key=lambda row: -row[2]
        )

        for source, destination, _ in ranked[:max_in]:
            inferred.add(
                (source, destination)
            )

    return inferred


def edge_measure(graphs, features, model, threshold):
    tp = fp = fn = 0

    for graph in graphs:
        predicted = inferred_edges(
            edge_scores(
                graph,
                features,
                model
            ),
            threshold,
        )

        gold = (
            graph.true
            - graph.observed
        )

        tp += len(predicted & gold)
        fp += len(predicted - gold)
        fn += len(gold - predicted)

    return (
        2 * tp
        / max(1, 2 * tp + fp + fn)
    )


def soft_paths(graph, records, threshold):
    parents = defaultdict(list)

    for source, destination in graph.observed:
        parents[destination].append(
            (source, 1.0)
        )

    for source, destination, p in records:
        if (
            p >= threshold
            and (source, destination)
            not in graph.observed
        ):
            parents[destination].append(
                (source, p)
            )

    confidence = {
        node: 0.0
        for node in graph.nodes
    }

    confidence[graph.target] = 1.0

    reverse_time = sorted(
        graph.nodes,
        key=lambda node: -graph.nodes[node]["time"]
    )

    for child in reverse_time:
        for parent, p in parents[child]:
            confidence[parent] = max(
                confidence[parent],
                confidence[child] * p,
            )

    return confidence


# Reuse predicted edge probabilities across
# validation parameter searches and graph modes.
EDGE_CACHE = {}


def predictions(
    graphs,
    scores,
    detector_probabilities,
    count_model,
    edge_model,
    features,
    config,
    mode,
    rate,
    seed,
    oracle_count=False,
):
    result = {}
    count_rows = []

    for graph in graphs:
        graph.observed = dropout(
            graph,
            rate,
            seed
        )

        key = (
            id(edge_model),
            graph.id,
            rate,
            seed,
        )

        if key not in EDGE_CACHE:
            EDGE_CACHE[key] = edge_scores(
                graph,
                features,
                edge_model
            )

        records = EDGE_CACHE[key]

        hard_scope = graph.ancestors(
            graph.observed
            | inferred_edges(
                records,
                config["edge_t"]
            )
        )

        observed_scope = graph.ancestors(
            graph.observed
        )

        path_confidence = soft_paths(
            graph,
            records,
            config["edge_t"]
        )

        if mode == "observed":
            pool = observed_scope

        elif mode == "hard":
            pool = hard_scope

        elif mode == "soft":
            pool = {
                node
                for node, confidence
                in path_confidence.items()
                if confidence > 0
            }

        elif mode == "temporal":
            pool = set(graph.candidates)

        else:
            raise ValueError(mode)

        selected_facts = {}

        for fact in FACTS:
            p_fact = detector_probabilities[
                graph.id
            ][fact]

            if p_fact < config["fact_t"]:
                continue

            origin_scores = scores[
                (graph.id, fact)
            ]

            count_x = count_features(
                graph,
                fact,
                origin_scores,
                p_fact,
            )

            raw_probs = (
                count_model.predict_proba(
                    count_x[None, :]
                )[0]
            )

            count_probs = np.full(
                len(graph.candidates) + 1,
                1e-10,
            )

            for count_class, probability in zip(
                count_model.classes_,
                raw_probs
            ):
                if int(count_class) < len(count_probs):
                    count_probs[
                        int(count_class)
                    ] = probability

            logits = (
                np.log(
                    np.maximum(
                        count_probs,
                        1e-10
                    )
                )
                + config["bias"]
                * np.arange(len(count_probs))
            )

            requested_count = int(
                np.argmax(logits)
            )

            # Oracle Count is diagnostic only.
            if oracle_count:
                requested_count = len(
                    graph.gold.get(
                        fact,
                        set()
                    )
                )

            ranked = sorted(
                [
                    node
                    for node in graph.candidates
                    if node in pool
                ],
                key=lambda node: (
                    -origin_scores[node]
                    * (
                        max(
                            path_confidence[node],
                            1e-8
                        ) ** config["alpha"]
                        if mode == "soft"
                        else 1.0
                    ),
                    graph.nodes[node]["time"],
                    node,
                ),
            )

            selected_origins = set(
                ranked[:requested_count]
            )

            if selected_origins:
                selected_facts[fact] = selected_origins

            count_rows.append({
                "graph_id": graph.id,
                "fact_id": fact,
                "mode": mode,
                "drop_rate": rate,
                "seed": seed,
                "gold_count": len(
                    graph.gold.get(
                        fact, set()
                    )
                ),
                "pred_count": len(selected_origins),
                "requested_count": requested_count,
            })

        result[graph.id] = selected_facts

    return result, count_rows


def evaluate(graphs, predicted):
    tp = fp = fn = 0
    fact_tp = fact_fp = fact_fn = 0

    exact_values = []
    nonempty_values = []
    multi_values = []
    by_count = []
    case_rows = []

    for graph in graphs:
        gold = graph.gold
        pred = predicted[graph.id]

        exact = int(gold == pred)
        exact_values.append(exact)

        if gold:
            nonempty_values.append(exact)

        fact_tp += len(
            set(gold) & set(pred)
        )

        fact_fp += len(
            set(pred) - set(gold)
        )

        fact_fn += len(
            set(gold) - set(pred)
        )

        for fact in set(gold) | set(pred):
            actual = gold.get(
                fact, set()
            )

            selected = pred.get(
                fact, set()
            )

            tp += len(actual & selected)
            fp += len(selected - actual)
            fn += len(actual - selected)

            if actual:
                matched = int(
                    actual == selected
                )

                by_count.append(
                    (len(actual), matched)
                )

                if len(actual) >= 2:
                    multi_values.append(matched)

        case_rows.append({
            "graph_id": graph.id,
            "graph_exact": exact,
            "nonempty": int(bool(gold)),
        })

    def count_exact(k):
        values = [
            matched
            for count, matched in by_count
            if (
                count == k
                if k == 2
                else count >= 3
            )
        ]

        return (
            float(np.mean(values))
            if values else np.nan
        )

    stats = {
        "graph_exact": float(
            np.mean(exact_values)
        ),
        "nonempty_exact": (
            float(np.mean(nonempty_values))
            if nonempty_values else np.nan
        ),
        "fact_f1": (
            2 * fact_tp
            / max(
                1,
                2 * fact_tp + fact_fp + fact_fn
            )
        ),
        "origin_f1": (
            2 * tp
            / max(
                1,
                2 * tp + fp + fn
            )
        ),
        "multi_fact_exact": (
            float(np.mean(multi_values))
            if multi_values else np.nan
        ),
        "count2_exact": count_exact(2),
        "count3_exact": count_exact(3),
    }

    return stats, case_rows


def bootstrap(rows, n_reps=1000):
    df = pd.DataFrame(rows)

    graph_ids = sorted(
        df.graph_id.unique()
    )

    seeds = sorted(
        df.seed.unique()
    )

    output = []

    for rate in sorted(df.drop_rate.unique()):
        subset = df[
            df.drop_rate == rate
        ]

        comparisons = [
            ("hard", "observed"),
            ("soft", "observed"),
            ("temporal", "observed"),
            ("soft", "hard"),
        ]

        for model_a, model_b in comparisons:
            a = (
                subset[
                    subset["mode"] == model_a
                ]
                .set_index([
                    "seed",
                    "graph_id"
                ])["graph_exact"]
            )

            b = (
                subset[
                    subset["mode"] == model_b
                ]
                .set_index([
                    "seed",
                    "graph_id"
                ])["graph_exact"]
            )

            differences = (
                a.subtract(b)
                .unstack(0)
                .reindex(graph_ids)
                .to_numpy()
            )

            if (
                differences.shape
                != (len(graph_ids), len(seeds))
            ):
                raise RuntimeError(
                    "Incomplete paired bootstrap data"
                )

            if not np.isfinite(
                differences
            ).all():
                raise RuntimeError(
                    "Missing graph-seed comparison"
                )

            rng = np.random.default_rng(
                stable_seed(
                    "bootstrap",
                    rate,
                    model_a,
                    model_b,
                )
            )

            samples = []

            for _ in range(n_reps):
                selected = rng.integers(
                    0,
                    len(graph_ids),
                    len(graph_ids),
                )

                samples.append(
                    float(
                        differences[selected].mean()
                    )
                )

            low, high = np.quantile(
                samples,
                [0.025, 0.975]
            )

            output.append({
                "drop_rate": rate,
                "comparison": (
                    f"{model_a}_minus_{model_b}"
                ),
                "delta": float(
                    differences.mean()
                ),
                "ci95_low": float(low),
                "ci95_high": float(high),
                "graphs": len(graph_ids),
                "seeds": len(seeds),
                "bootstrap_reps": n_reps,
            })

    return pd.DataFrame(output)


def aa_challenge(views, out):
    train = views["train"]
    val = views["val"]
    test = views["test"]

    vectorizer, models = detector_fit(train)

    validation_probs = detector_scores(
        val,
        vectorizer,
        models
    )

    fact_threshold = max(
        np.linspace(0.1, 0.9, 17),
        key=lambda t: fact_f1(
            val,
            validation_probs,
            t
        )[0],
    )

    test_probs = detector_scores(
        test,
        vectorizer,
        models
    )

    test_f1, test_exact = fact_f1(
        test,
        test_probs,
        fact_threshold,
    )

    results = [{
        "condition": "unseen_template_test",
        "fact_f1": test_f1,
        "fact_set_exact": test_exact,
        "graphs": len(test),
    }]

    # Construct controlled minimal pairs.
    # Only polarity changes; fact vocabulary is fixed.
    # Labels are deterministic synthetic rules.

    challenges = []

    fact_list = list(FACTS)

    pair_count = (
        len(fact_list)
        * len(CLAUSES["test"])
    )

    for i in range(pair_count):
        fact = fact_list[
            i // len(CLAUSES["test"])
        ]

        claim = FACTS[fact][1]

        positive, negative = (
            CLAUSES["test"][
                i % len(CLAUSES["test"])
            ]
        )

        for is_positive, template in [
            (1, positive),
            (0, negative),
        ]:
            challenges.append({
                "pair_id": i,
                "fact": fact,
                "gold_positive": is_positive,
                "text": template.format(
                    claim=claim
                ),
            })

    challenge_matrix = (
        vectorizer.transform([
            r["text"]
            for r in challenges
        ])
    )

    challenge_probs = {}

    for fact, model in models.items():
        if isinstance(model, float):
            challenge_probs[fact] = np.full(
                challenge_matrix.shape[0],
                model,
            )
        else:
            challenge_probs[fact] = (
                model.predict_proba(
                    challenge_matrix
                )[:, 1]
            )

    for i, record in enumerate(challenges):
        p = challenge_probs[
            record["fact"]
        ][i]

        record["pred_probability"] = float(p)

        record["pred_positive"] = int(
            p >= fact_threshold
        )

        record["correct"] = int(
            record["pred_positive"]
            == record["gold_positive"]
        )

        record["review_status"] = (
            "synthetic_rule_only_not_human_verified"
        )

    challenge_df = pd.DataFrame(
        challenges
    )

    challenge_df.to_csv(
        out / "aa_minimal_pairs.csv",
        index=False,
    )

    results.append({
        "condition": "minimal_pair_polarity",
        "fact_f1": float(
            f1_score(
                challenge_df.gold_positive,
                challenge_df.pred_positive,
                zero_division=0,
            )
        ),
        "fact_set_exact": float(
            challenge_df.correct.mean()
        ),
        "graphs": len(challenge_df),
    })

    pd.DataFrame(results).to_csv(
        out / "aa_semantic_results.csv",
        index=False,
    )

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out",
        default="results/mug_e7aabc",
    )

    parser.add_argument(
        "--train",
        type=int,
        default=360,
    )

    parser.add_argument(
        "--val",
        type=int,
        default=90,
    )

    parser.add_argument(
        "--test",
        type=int,
        default=90,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[11, 22, 33],
    )

    args = parser.parse_args()

    out = Path(
        args.out
    ).expanduser().resolve()

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    # =============================================
    # New independent synthetic DAG generation
    # =============================================

    views = write_data(
        out,
        args.train,
        args.val,
        args.test,
        20261109,
    )

    print(
        "[DATA] V6 splits:",
        [
            (split, len(graphs))
            for split, graphs in views.items()
        ],
        flush=True,
    )

    # =============================================
    # AA: semantic challenge
    # =============================================

    aa_results = aa_challenge(
        views,
        out
    )

    print(
        "[AA]",
        aa_results,
        flush=True,
    )

    train = views["train"]
    val = views["val"]
    test = views["test"]

    results = []
    graph_cases = []
    count_cases = []
    val_configs = []
    oracle_results = []

    # =============================================
    # AB / AC: 3 independent model seeds
    # =============================================

    for seed in args.seeds:
        print(
            f"\n========== AB SEED {seed} ==========",
            flush=True,
        )

        # Train/validation graph observations.
        # Test dropout is controlled separately.

        for graph in train:
            graph.observed = dropout(
                graph,
                0.35,
                seed
            )

        for graph in val:
            graph.observed = dropout(
                graph,
                0.35,
                seed
            )

        features = TextFeatures(train)

        # Count Head receives graph-level OOF
        # features from independently fitted rankers.

        count_model = oof_count(
            train,
            seed,
        )

        ranker = origin_train(
            train,
            features,
            seed,
        )

        detector_vec, detector_models = (
            detector_fit(train)
        )

        validation_facts = detector_scores(
            val,
            detector_vec,
            detector_models,
        )

        test_facts = detector_scores(
            test,
            detector_vec,
            detector_models,
        )

        fact_t = max(
            np.linspace(0.1, 0.9, 17),
            key=lambda t: fact_f1(
                val,
                validation_facts,
                t
            )[0],
        )

        validation_origin_scores = (
            origin_predict(
                val,
                features,
                ranker,
            )
        )

        edge_model = edge_train(
            train,
            features,
            seed,
        )

        edge_threshold = max(
            [0.4, 0.55, 0.7, 0.85],
            key=lambda t: edge_measure(
                val,
                features,
                edge_model,
                t,
            ),
        )

        # =========================================
        # Validation ONLY:
        # Count bias and Soft-Edge path strength
        # =========================================

        best = None

        for bias in [-0.6, 0.0, 0.6]:
            for alpha in [0.0, 0.5, 1.0]:
                config = {
                    "fact_t": float(fact_t),
                    "bias": float(bias),
                    "alpha": float(alpha),
                    "edge_t": float(edge_threshold),
                }

                predicted, _ = predictions(
                    val,
                    validation_origin_scores,
                    validation_facts,
                    count_model,
                    edge_model,
                    features,
                    config,
                    mode="soft",
                    rate=0.35,
                    seed=seed,
                )

                stats, _ = evaluate(
                    val,
                    predicted
                )

                # Encourage multi-origin success,
                # but do not use TEST to select config.

                multi = stats[
                    "multi_fact_exact"
                ]

                if not np.isfinite(multi):
                    multi = 0.0

                objective = (
                    stats["nonempty_exact"]
                    + 0.4 * multi,
                    stats["graph_exact"],
                    stats["origin_f1"],
                )

                if (
                    best is None
                    or objective > best[0]
                ):
                    best = (
                        objective,
                        config,
                    )

        selected_config = best[1]

        val_configs.append({
            "seed": seed,
            **selected_config,
        })

        print(
            "[AB] Validation config:",
            selected_config,
            flush=True,
        )

        # =========================================
        # AC: matched missing-edge stress test
        # =========================================

        for rate in [
            0.0,
            0.25,
            0.50,
            0.75,
        ]:
            for graph in test:
                graph.observed = dropout(
                    graph,
                    rate,
                    seed
                )

            test_origin_scores = (
                origin_predict(
                    test,
                    features,
                    ranker,
                )
            )

            for mode in [
                "observed",
                "hard",
                "soft",
                "temporal",
            ]:
                predicted, counts = predictions(
                    test,
                    test_origin_scores,
                    test_facts,
                    count_model,
                    edge_model,
                    features,
                    selected_config,
                    mode,
                    rate,
                    seed,
                )

                stats, cases = evaluate(
                    test,
                    predicted,
                )

                results.append({
                    "seed": seed,
                    "drop_rate": rate,
                    "mode": mode,
                    **stats,
                })

                for case in cases:
                    graph_cases.append({
                        "seed": seed,
                        "drop_rate": rate,
                        "mode": mode,
                        **case,
                    })

                count_cases.extend(counts)

                print(
                    f"[AC] seed={seed} "
                    f"missing={rate:.2f} "
                    f"{mode}: "
                    f"exact={stats['graph_exact']:.4f} "
                    f"multi={stats['multi_fact_exact']:.4f}",
                    flush=True,
                )

                # Oracle Count is NOT deployable.
                # Used only to decompose count errors.

                if mode == "soft":
                    oracle_pred, _ = predictions(
                        test,
                        test_origin_scores,
                        test_facts,
                        count_model,
                        edge_model,
                        features,
                        selected_config,
                        mode,
                        rate,
                        seed,
                        oracle_count=True,
                    )

                    oracle_stats, _ = evaluate(
                        test,
                        oracle_pred
                    )

                    oracle_results.append({
                        "seed": seed,
                        "drop_rate": rate,
                        **oracle_stats,
                    })

        # Incremental save after each seed.

        pd.DataFrame(results).to_csv(
            out / "ab_ac_seed_results.csv",
            index=False,
        )

        pd.DataFrame(graph_cases).to_csv(
            out / "ab_ac_graph_cases.csv",
            index=False,
        )

        pd.DataFrame(count_cases).to_csv(
            out / "ab_count_cases.csv",
            index=False,
        )

        pd.DataFrame(val_configs).to_csv(
            out / "ab_val_configs.csv",
            index=False,
        )

        pd.DataFrame(oracle_results).to_csv(
            out / "ab_oracle_count_diagnostic.csv",
            index=False,
        )

        print(
            "[SEED COMPLETE]",
            seed,
            flush=True,
        )

    # =============================================
    # Final aggregate evaluation
    # =============================================

    result_df = pd.DataFrame(
        results
    )

    metric_columns = [
        "graph_exact",
        "nonempty_exact",
        "fact_f1",
        "origin_f1",
        "multi_fact_exact",
        "count2_exact",
        "count3_exact",
    ]

    summary = (
        result_df
        .groupby(
            ["drop_rate", "mode"],
            as_index=False,
        )[metric_columns]
        .mean()
    )

    summary.to_csv(
        out / "ab_ac_summary.csv",
        index=False,
    )

    boot = bootstrap(
        graph_cases,
        n_reps=1000,
    )

    boot.to_csv(
        out / "ac_paired_bootstrap.csv",
        index=False,
    )

    counts = pd.DataFrame(
        count_cases
    )

    counts["count_error"] = (
        counts["pred_count"]
        - counts["gold_count"]
    ).abs()

    counts["count_correct"] = (
        counts["count_error"] == 0
    ).astype(int)

    count_buckets = (
        counts
        .groupby(
            [
                "mode",
                "drop_rate",
                "gold_count",
            ],
            as_index=False,
        )
        .agg(
            instances=(
                "count_correct",
                "size",
            ),
            count_exact=(
                "count_correct",
                "mean",
            ),
            count_mae=(
                "count_error",
                "mean",
            ),
        )
    )

    count_buckets.to_csv(
        out / "ab_count_buckets.csv",
        index=False,
    )

    print(
        "\n========== E7-AA ==========",
        flush=True,
    )

    print(
        pd.DataFrame(aa_results).to_string(
            index=False
        ),
        flush=True,
    )

    print(
        "\n========== E7-AB / E7-AC ==========",
        flush=True,
    )

    print(
        summary.to_string(
            index=False,
        ),
        flush=True,
    )

    print(
        "\n========== PAIRED BOOTSTRAP ==========",
        flush=True,
    )

    print(
        boot.to_string(
            index=False,
        ),
        flush=True,
    )

    print(
        "\n[CAUTION] Synthetic rule-generated labels, "
        "not human-validated semantic annotations.",
        flush=True,
    )

    print(
        "[CAUTION] Test data are held out from "
        "training and hyperparameter selection.",
        flush=True,
    )

    print(
        "[CAUTION] The new benchmark still requires "
        "shortcut and external-validity auditing.",
        flush=True,
    )

    print(
        "[DONE] E7-AA/AB/AC successfully completed",
        flush=True,
    )


if __name__ == "__main__":
    main()
