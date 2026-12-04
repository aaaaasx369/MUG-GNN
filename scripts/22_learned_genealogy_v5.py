import json
import random
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_SEEDS = list(range(20))
K_VALUES = [1, 2, 3]


def load(split):
    path = DATA / f"benchmark_v5_{split}.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


train = load("train")
val = load("val")
test = load("test")

train_texts = [
    c["text"]
    for item in train
    for c in item["claims"]
]

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=10000
)
vectorizer.fit(train_texts)


def graph_features(item):
    claims = sorted(
        item["claims"],
        key=lambda c: c["time"]
    )

    ids = [c["id"] for c in claims]
    times = {c["id"]: c["time"] for c in claims}

    observed = set(
        map(tuple, item["observed_edges"])
    )
    true_edges = set(
        map(tuple, item["true_edges"])
    )

    assert observed <= true_edges

    g = nx.DiGraph()
    g.add_nodes_from(ids)
    g.add_edges_from(observed)

    texts = [c["text"] for c in claims]
    tfidf = vectorizer.transform(texts)
    sims = cosine_similarity(tfidf)

    # Binary word-set similarity: additional
    # semantic overlap diagnostic.
    word_sets = [
        set(
            text.lower().replace(".", "").split()
        )
        for text in texts
    ]

    rows = []
    X = []
    y = []

    n = len(ids)

    for i, source in enumerate(ids):
        for j, target in enumerate(ids):
            if times[source] >= times[target]:
                continue

            pair = (source, target)

            if pair in observed:
                continue

            words_a = word_sets[i]
            words_b = word_sets[j]

            intersection = len(words_a & words_b)
            union = len(words_a | words_b)

            jaccard = (
                intersection / union
                if union else 0.0
            )

            gap = (
                times[target] - times[source]
            ) / n

            reachable = int(
                nx.has_path(g, source, target)
            )

            common_parents = len(
                set(g.predecessors(source))
                & set(g.predecessors(target))
            ) / n

            X.append([
                sims[i, j],
                jaccard,
                gap,
                g.out_degree(source) / n,
                g.in_degree(target) / n,
                reachable,
                common_parents,
                len(words_a) / 100.0,
                len(words_b) / 100.0,
            ])

            label = int(pair in true_edges)
            y.append(label)

            rows.append({
                "graph_id": item["graph_id"],
                "source": source,
                "target": target,
                "label": label,
            })

    return X, y, rows


def build_samples(dataset):
    X, y, rows = [], [], []

    for item in dataset:
        features, labels, metadata = graph_features(
            item
        )
        X.extend(features)
        y.extend(labels)
        rows.extend(metadata)

    return (
        np.asarray(X, dtype=float),
        np.asarray(y, dtype=int),
        pd.DataFrame(rows),
    )


X_train, y_train, m_train = build_samples(train)
X_val, y_val, m_val = build_samples(val)
X_test, y_test, m_test = build_samples(test)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=42
    )
)

model.fit(X_train, y_train)

val_prob = model.predict_proba(X_val)[:, 1]
test_prob = model.predict_proba(X_test)[:, 1]


def edge_metrics(y, scores):
    return {
        "ap": average_precision_score(y, scores),
        "auc": roc_auc_score(y, scores),
        "prevalence": float(y.mean()),
    }


def top_k_edges(frame, k):
    selected = (
        frame.sort_values(
            ["score", "source"],
            ascending=[False, True]
        )
        .groupby(["graph_id", "target"])
        .head(k)
    )

    return {
        graph_id: set(
            zip(part["source"], part["target"])
        )
        for graph_id, part in selected.groupby("graph_id")
    }


def threshold_edges(frame, threshold):
    selected = frame[
        frame["score"] >= threshold
    ]

    return {
        graph_id: set(
            zip(part["source"], part["target"])
        )
        for graph_id, part in selected.groupby("graph_id")
    }


def trace_origins(graph, facts, target, fact):
    stack = [target]
    visited = set()
    origins = set()

    while stack:
        node = stack.pop()

        if node in visited:
            continue
        visited.add(node)

        if fact not in facts[node]:
            continue

        parents = [
            p for p in graph.predecessors(node)
            if fact in facts[p]
        ]

        if not parents:
            origins.add(node)
        else:
            stack.extend(parents)

    return origins


def attribution(dataset, additions=None, mode="observed"):
    tp = fp = fn = 0
    exact = 0
    total = 0
    nonempty_graphs = 0
    exact_nonempty_graphs = 0

    add_tp = add_fp = 0

    additions = additions or {}

    for item in dataset:
        claims = {
            c["id"]: c
            for c in item["claims"]
        }

        times = {
            n: c["time"]
            for n, c in claims.items()
        }

        # Gold atomic facts are used only in
        # this downstream structural oracle.
        facts = {
            n: set(c["facts"])
            for n, c in claims.items()
        }

        observed = set(
            map(tuple, item["observed_edges"])
        )
        true_edges = set(
            map(tuple, item["true_edges"])
        )

        if mode == "oracle":
            edges = true_edges
            added = true_edges - observed

        elif mode == "earliest":
            edges = set()
            added = set()

        else:
            added = additions.get(
                item["graph_id"], set()
            )
            edges = observed | added

        assert all(
            times[u] < times[v]
            for u, v in edges
        )

        add_tp += len(added & (true_edges - observed))
        add_fp += len(added - true_edges)

        g = nx.DiGraph()
        g.add_nodes_from(claims)
        g.add_edges_from(edges)

        assert nx.is_directed_acyclic_graph(g)

        gold = {
            fact: set(origins)
            for fact, origins in item[
                "gold_target_fact_origins"
            ].items()
        }

        graph_correct = True

        if gold:
            nonempty_graphs += 1

        for fact, gold_set in gold.items():
            if mode == "earliest":
                carriers = [
                    n for n in claims
                    if fact in facts[n]
                ]
                min_time = min(
                    times[n] for n in carriers
                )
                predicted = {
                    n for n in carriers
                    if times[n] == min_time
                }
            else:
                predicted = trace_origins(
                    g, facts, item["target"], fact
                )

            tp += len(predicted & gold_set)
            fp += len(predicted - gold_set)
            fn += len(gold_set - predicted)

            is_exact = predicted == gold_set
            exact += int(is_exact)
            total += 1
            graph_correct &= is_exact

        if gold:
            exact_nonempty_graphs += int(
                graph_correct
            )

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "origin_precision": precision,
        "origin_recall": recall,
        "origin_f1": f1,
        "origin_fact_exact": exact / total if total else np.nan,
        "origin_graph_exact_nonempty": (
            exact_nonempty_graphs / nonempty_graphs
            if nonempty_graphs else np.nan
        ),
        "added_tp": add_tp,
        "added_fp": add_fp,
        "added_precision": (
            add_tp / (add_tp + add_fp)
            if add_tp + add_fp else np.nan
        ),
    }


def frame_with_scores(meta, scores):
    df = meta.copy()
    df["score"] = scores
    return df


val_df = frame_with_scores(m_val, val_prob)
test_df = frame_with_scores(m_test, test_prob)


def select_threshold():
    # Select based on downstream
    # attribution F1 using VAL only.
    thresholds = np.linspace(0.10, 0.90, 33)

    outcomes = []

    for threshold in thresholds:
        additions = threshold_edges(
            val_df, threshold
        )

        result = attribution(
            val, additions
        )

        outcomes.append(
            (result["origin_f1"], threshold)
        )

    # Tie-break toward fewer predicted edges:
    # larger threshold.
    best = max(
        outcomes,
        key=lambda x: (x[0], x[1])
    )

    return float(best[1])


def random_budget(dataset, learned_additions, seed):
    result = {}

    for item in dataset:
        graph_id = item["graph_id"]
        claims = item["claims"]

        observed = set(
            map(tuple, item["observed_edges"])
        )

        times = {
            c["id"]: c["time"]
            for c in claims
        }

        candidates = sorted({
            (u, v)
            for u in times
            for v in times
            if times[u] < times[v]
            and (u, v) not in observed
        })

        # Match the number of added
        # edges per graph, not per target.
        # This is an edge-count control.
        budget = len(
            learned_additions.get(graph_id, set())
        )

        rng = random.Random(
            f"{graph_id}:{seed}"
        )

        result[graph_id] = set(
            rng.sample(
                candidates,
                min(budget, len(candidates))
            )
        )

    return result


def main():
    print("\n========== V5 EDGE DATA ==========")
    print(
        "TRAIN:",
        len(y_train),
        "positive=", int(y_train.sum())
    )
    print(
        "VAL:",
        len(y_val),
        "positive=", int(y_val.sum())
    )
    print(
        "TEST:",
        len(y_test),
        "positive=", int(y_test.sum())
    )

    print("\n========== EDGE RANKING ==========")

    for name, labels, scores in [
        ("VAL", y_val, val_prob),
        ("TEST", y_test, test_prob),
    ]:
        metrics = edge_metrics(labels, scores)
        print(
            f"{name}: "
            f"Prevalence={metrics['prevalence']:.4f} "
            f"AP={metrics['ap']:.4f} "
            f"AUC={metrics['auc']:.4f}"
        )

    threshold = select_threshold()

    print(
        "\nValidation-selected threshold:",
        f"{threshold:.4f}"
    )

    results = []

    def record(name, result, split="test", seed=-1):
        results.append({
            "split": split,
            "method": name,
            "seed": seed,
            **result
        })

    record(
        "observed",
        attribution(test)
    )

    record(
        "earliest_carrier",
        attribution(test, mode="earliest")
    )

    record(
        "true_graph_oracle",
        attribution(test, mode="oracle")
    )

    threshold_additions = threshold_edges(
        test_df, threshold
    )

    record(
        "learned_threshold",
        attribution(
            test, threshold_additions
        )
    )

    for k in K_VALUES:
        learned = top_k_edges(test_df, k)

        record(
            f"learned_top{k}",
            attribution(test, learned)
        )

        for seed in RANDOM_SEEDS:
            random_edges = random_budget(
                test, learned, seed
            )

            record(
                f"random_budget_top{k}",
                attribution(test, random_edges),
                seed=seed
            )

    result_df = pd.DataFrame(results)
    result_path = (
        OUT / "v5_learned_genealogy_runs.csv"
    )
    result_df.to_csv(result_path, index=False)

    summary = (
        result_df.groupby(
            ["split", "method"], as_index=False
        )
        .agg(
            runs=("seed", "count"),
            mean_origin_f1=("origin_f1", "mean"),
            std_origin_f1=("origin_f1", "std"),
            mean_fact_exact=("origin_fact_exact", "mean"),
            mean_graph_exact=(
                "origin_graph_exact_nonempty", "mean"
            ),
            mean_added_tp=("added_tp", "mean"),
            mean_added_fp=("added_fp", "mean"),
            mean_added_precision=(
                "added_precision", "mean"
            ),
        )
    )

    summary["std_origin_f1"] = (
        summary["std_origin_f1"].fillna(0)
    )

    summary_path = (
        OUT / "v5_learned_genealogy_summary.csv"
    )
    summary.to_csv(summary_path, index=False)

    print("\n========== V5 TEST RECONSTRUCTION ==========")

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    lookup = summary.set_index("method")

    assert abs(
        lookup.loc["observed", "mean_origin_f1"]
        - 0.7000
    ) < 1e-8

    assert abs(
        lookup.loc["earliest_carrier", "mean_origin_f1"]
        - 0.7931
    ) < 0.0001

    assert abs(
        lookup.loc["true_graph_oracle", "mean_origin_f1"]
        - 1.0
    ) < 1e-10

    print("\n[PASS] All reference endpoints")
    print("[SAVED]", result_path)
    print("[SAVED]", summary_path)


if __name__ == "__main__":
    main()
