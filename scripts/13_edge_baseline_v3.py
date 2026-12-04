import json
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_fscore_support
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)


def load(split):
    path = DATA / f"benchmark_v3_{split}.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


train = load("train")
val = load("val")
test = load("test")

# Fit vocabulary using TRAIN text only.
train_texts = [
    c["text"]
    for item in train
    for c in item["claims"]
]

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    lowercase=True,
    max_features=10000
)
vectorizer.fit(train_texts)


def make_samples(dataset):
    features = []
    labels = []
    metadata = []

    for item in dataset:
        claims = sorted(
            item["claims"],
            key=lambda c: c["time"]
        )

        ids = [c["id"] for c in claims]
        times = {c["id"]: c["time"] for c in claims}

        texts = [c["text"] for c in claims]
        matrix = vectorizer.transform(texts)
        similarity = cosine_similarity(matrix)

        true_edges = set(
            map(tuple, item["true_edges"])
        )
        observed_edges = set(
            map(tuple, item["observed_edges"])
        )

        assert observed_edges <= true_edges

        g = nx.DiGraph()
        g.add_nodes_from(ids)
        g.add_edges_from(observed_edges)

        assert nx.is_directed_acyclic_graph(g)

        max_time = max(times.values())
        n = len(ids)

        for i, source in enumerate(ids):
            for j, target in enumerate(ids):

                if times[source] >= times[target]:
                    continue

                pair = (source, target)

                # Only predict currently missing edges.
                if pair in observed_edges:
                    continue

                gap = (
                    times[target] - times[source]
                ) / max_time

                same_component_path = int(
                    nx.has_path(g, source, target)
                )

                common_parents = len(
                    set(g.predecessors(source))
                    & set(g.predecessors(target))
                )

                features.append([
                    float(similarity[i, j]),
                    gap,
                    g.out_degree(source) / n,
                    g.in_degree(target) / n,
                    same_component_path,
                    common_parents / n,
                ])

                labels.append(
                    int(pair in true_edges)
                )

                metadata.append({
                    "graph_id": item["graph_id"],
                    "source": source,
                    "target": target,
                    "label": int(pair in true_edges),
                })

    return (
        np.asarray(features, dtype=float),
        np.asarray(labels, dtype=int),
        pd.DataFrame(metadata)
    )


X_train, y_train, m_train = make_samples(train)
X_val, y_val, m_val = make_samples(val)
X_test, y_test, m_test = make_samples(test)

assert y_train.sum() > 0
assert len(np.unique(y_train)) == 2

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    )
)

model.fit(X_train, y_train)

val_scores = model.predict_proba(X_val)[:, 1]
test_scores = model.predict_proba(X_test)[:, 1]


def score_at_threshold(y, scores, threshold):
    pred = (scores >= threshold).astype(int)

    p, r, f1, _ = precision_recall_fscore_support(
        y,
        pred,
        average="binary",
        zero_division=0
    )

    return float(p), float(r), float(f1)


# Choose the classification threshold using VAL only.
thresholds = np.linspace(0.05, 0.95, 91)

best_threshold = max(
    thresholds,
    key=lambda t: score_at_threshold(
        y_val, val_scores, t
    )[2]
)


def recall_at_k(y, scores, meta, k=3):
    """
    Ranking quality among currently unobserved
    parent candidates, evaluated per target.

    Only targets with at least one hidden true
    parent are included.
    """
    df = meta.copy()
    df["score"] = scores
    df["label"] = y

    recalls = []

    for _, group in df.groupby(
        ["graph_id", "target"]
    ):
        positives = int(group["label"].sum())

        if positives == 0:
            continue

        top = group.nlargest(k, "score")
        retrieved = int(top["label"].sum())
        recalls.append(retrieved / positives)

    return (
        float(np.mean(recalls))
        if recalls else float("nan")
    )


def report(name, y, scores, meta):
    p, r, f1 = score_at_threshold(
        y, scores, best_threshold
    )

    ap = average_precision_score(y, scores)

    auc = (
        roc_auc_score(y, scores)
        if len(np.unique(y)) == 2
        else float("nan")
    )

    r3 = recall_at_k(y, scores, meta, k=3)

    print(f"\n========== {name} ==========")
    print("Candidate pairs:", len(y))
    print("Hidden positive edges:", int(y.sum()))
    print("Positive prevalence:", round(y.mean(), 4))
    print("Average Precision:", round(ap, 4))
    print("ROC-AUC:", round(auc, 4))
    print("Precision:", round(p, 4))
    print("Recall:", round(r, 4))
    print("F1:", round(f1, 4))
    print("Recall@3:", round(r3, 4))

    return {
        "split": name.lower(),
        "candidate_pairs": len(y),
        "positive_edges": int(y.sum()),
        "positive_prevalence": float(y.mean()),
        "average_precision": float(ap),
        "roc_auc": float(auc),
        "precision": p,
        "recall": r,
        "f1": f1,
        "recall_at_3": r3,
        "threshold": float(best_threshold)
    }


print("========== TRAIN ==========")
print("Candidate pairs:", len(y_train))
print("Hidden positive edges:", int(y_train.sum()))

print("\nSelected VAL threshold:",
      round(float(best_threshold), 4))

results = [
    report("VAL", y_val, val_scores, m_val),
    report("TEST", y_test, test_scores, m_test)
]

pd.DataFrame(results).to_csv(
    OUT / "edge_baseline_v3_summary.csv",
    index=False
)

predictions = m_test.copy()
predictions["predicted_probability"] = test_scores
predictions["predicted_label"] = (
    test_scores >= best_threshold
).astype(int)

predictions.to_csv(
    OUT / "edge_baseline_v3_test_predictions.csv",
    index=False
)

print("\n========== MOST CONFIDENT TEST EDGES ==========")
print(
    predictions.nlargest(
        15, "predicted_probability"
    ).to_string(index=False)
)

print("\n[SAVED] results/edge_baseline_v3_summary.csv")
print("[SAVED] results/edge_baseline_v3_test_predictions.csv")
