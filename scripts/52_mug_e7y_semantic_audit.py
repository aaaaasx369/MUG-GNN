#!/usr/bin/env python3
"""E7-Y: grouped fact generalization and hard contrastive audit."""
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def load_module(name, filename):
    p = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


X = load_module("e7x_y", "51_mug_e7x_leakage_selective.py")
W = load_module("e7w_y", "49_mug_e7w_fact_level.py")


def target(g):
    return g.nodes[g.target]["text"]


def label_matrix(graphs, vocabulary):
    return np.array([
        [int(f in g.gold) for f in vocabulary]
        for g in graphs
    ], dtype=int)


def performance(y, pred):
    return {
        "fact_f1": float(
            f1_score(y, pred, average="micro", zero_division=0)
        ),
        "fact_macro_f1": float(
            f1_score(y, pred, average="macro", zero_division=0)
        ),
        "fact_set_exact": float(
            np.all(y == pred, axis=1).mean()
        ),
    }


def train_detector(train, vocab):
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=12000,
        sublinear_tf=True,
    )
    Xtr = vec.fit_transform([target(g) for g in train])
    Ytr = label_matrix(train, vocab)
    models = []

    for j in range(len(vocab)):
        if len(np.unique(Ytr[:, j])) == 1:
            models.append(float(Ytr[0, j]))
        else:
            clf = LogisticRegression(
                max_iter=900,
                class_weight="balanced",
                random_state=11,
            )
            clf.fit(Xtr, Ytr[:, j])
            models.append(clf)

    return vec, models


def probabilities(texts, vec, models):
    matrix = vec.transform(texts)
    columns = []

    for model in models:
        if isinstance(model, float):
            columns.append(
                np.full(len(texts), model, dtype=float)
            )
        else:
            columns.append(model.predict_proba(matrix)[:, 1])

    return np.column_stack(columns)


def mask_topics(text):
    # This is a destructive stress test, not a
    # meaning-preserving paraphrase.
    terms = (
        "revenue", "sales", "demand", "production",
        "causal", "numeric", "number", "figures",
        "orders", "output", "income", "profit",
    )
    expr = r"\b(?:" + "|".join(terms) + r")\b"
    return re.sub(expr, "[MASK]", text, flags=re.I)


def main():
    graphs = X.load_all_graphs()
    views = X.build_group_split(graphs)
    train, val, test = (
        views["train"], views["val"], views["test"]
    )
    vocab = W.fact_vocab(train)

    vec, models = train_detector(train, vocab)
    val_probs = probabilities(
        [target(g) for g in val], vec, models
    )
    yval = label_matrix(val, vocab)

    threshold = max(
        np.linspace(.1, .9, 17),
        key=lambda t: performance(
            yval, (val_probs >= t).astype(int)
        )["fact_f1"],
    )

    test_texts = [target(g) for g in test]
    ytest = label_matrix(test, vocab)

    regular_probs = probabilities(test_texts, vec, models)
    regular_pred = (regular_probs >= threshold).astype(int)

    masked_probs = probabilities(
        [mask_topics(t) for t in test_texts],
        vec, models,
    )
    masked_pred = (masked_probs >= threshold).astype(int)

    # A deliberately simple, independent literal baseline.
    literal = np.zeros_like(ytest)
    for i, text in enumerate(test_texts):
        tokens = set(
            re.findall(r"[a-z0-9]+", text.lower())
        )
        for j, fact in enumerate(vocab):
            topic = fact.split("_", 1)[-1]
            words = set(re.findall(r"[a-z0-9]+", topic))
            literal[i, j] = int(
                bool(words) and words <= tokens
            )

    result = []
    for name, pred in (
        ("tfidf_original", regular_pred),
        ("tfidf_topic_masked_stress", masked_pred),
        ("literal_topic", literal),
    ):
        result.append({
            "method": name,
            "test_graphs": len(test),
            "threshold": float(threshold),
            **performance(ytest, pred),
        })

    pd.DataFrame(result).to_csv(
        OUT / "mug_e7y_detector_summary.csv",
        index=False,
    )

    # Genuine labels from different original graphs.
    # Identify highly similar, different-label texts.
    # These are hard comparisons, NOT generated labels.
    pair_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=12000,
    )
    train_texts = [target(g) for g in train]
    pair_vec.fit(train_texts)

    A = pair_vec.transform(test_texts)
    B = pair_vec.transform(train_texts)
    sims = (A @ B.T).toarray()

    train_labels = label_matrix(train, vocab)
    hard_rows = []

    for i, g in enumerate(test):
        different = np.any(
            train_labels != ytest[i], axis=1
        )
        indices = np.flatnonzero(different)
        if len(indices) == 0:
            continue
        j = indices[np.argmax(sims[i, indices])]

        hard_rows.append({
            "test_graph_id": g.id,
            "train_graph_id": train[j].id,
            "cosine_similarity": float(sims[i, j]),
            "test_text": target(g),
            "train_text": target(train[j]),
            "test_fact_ids": json.dumps(
                sorted(g.gold)
            ),
            "train_fact_ids": json.dumps(
                sorted(train[j].gold)
            ),
            "test_prediction": json.dumps([
                vocab[k] for k in range(len(vocab))
                if regular_pred[i, k]
            ]),
            "test_fact_set_correct": int(
                np.array_equal(
                    regular_pred[i], ytest[i]
                )
            ),
            "human_semantic_review": "",
        })

    hard = pd.DataFrame(hard_rows)
    hard.to_csv(
        OUT / "mug_e7y_hard_contrastive_pairs.csv",
        index=False,
    )

    # High similarity subgroup defined before seeing
    # classifier success, using a fixed threshold.
    hard_high = hard[
        hard.cosine_similarity >= 0.6
    ] if len(hard) else hard

    diagnostics = {
        "test_graphs": len(test),
        "hard_pairs": len(hard),
        "high_similarity_pairs": len(hard_high),
        "high_similarity_threshold": 0.6,
        "high_similarity_fact_set_accuracy": (
            float(
                hard_high.test_fact_set_correct.mean()
            )
            if len(hard_high) else None
        ),
        "fact_vocabulary": vocab,
        "note": (
            "Topic masking is not meaning-preserving. "
            "Contrastive labels are original V5 labels. "
            "Human-reviewed semantic challenge data "
            "must be validated separately."
        ),
    }

    (OUT / "mug_e7y_audit.json").write_text(
        json.dumps(diagnostics, indent=2),
        encoding="utf-8",
    )

    print("\n========== E7-Y FACT DETECTION ==========")
    print(pd.DataFrame(result).to_string(index=False))
    print("\n========== E7-Y HARD PAIRS ==========")
    print(json.dumps(diagnostics, indent=2))
    print("\n[DONE] E7-Y completed successfully")


if __name__ == "__main__":
    main()
