#!/usr/bin/env python3
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)


def normalize(text):
    return " ".join(str(text).casefold().split())


def read(split):
    path = ROOT / f"data/processed/benchmark_v5_{split}.json"
    graphs = json.loads(path.read_text(encoding="utf-8"))
    records = []

    for graph in graphs:
        nodes = {n["id"]: n for n in graph["claims"]}
        target = nodes[graph["target"]]
        gold = graph["gold_target_fact_origins"]

        records.append({
            "split": split,
            "graph_id": graph["graph_id"],
            "text": normalize(target["text"]),
            "facts": frozenset(gold.keys()),
            "origin_counts": {
                k: len(set(v)) for k, v in gold.items()
            },
        })

    return records


train = read("train")
val = read("val")
test = read("test")

all_records = train + val + test
vocab = sorted(set().union(*(r["facts"] for r in train)))

print("========== DATASET ==========")
print("Train:", len(train))
print("Validation:", len(val))
print("Test:", len(test))
print("Train fact vocabulary:", len(vocab))


def duplicate_analysis(a, b, name):
    lookup = defaultdict(set)

    for r in a:
        lookup[r["text"]].add(r["facts"])

    repeated = [r for r in b if r["text"] in lookup]

    conflicting = [
        r for r in repeated
        if r["facts"] not in lookup[r["text"]]
    ]

    print(
        f"{name}: exact target duplicates "
        f"{len(repeated)}/{len(b)}, "
        f"conflicting labels={len(conflicting)}"
    )


print("\n========== CROSS-SPLIT OVERLAP ==========")
duplicate_analysis(train, val, "Train -> Val")
duplicate_analysis(train, test, "Train -> Test")
duplicate_analysis(train + val, test, "Train+Val -> Test")

print("\n========== TEXT/LABEL TEMPLATE AUDIT ==========")
by_text = defaultdict(set)

for r in all_records:
    by_text[r["text"]].add(r["facts"])

print("Unique target texts:", len(by_text))
print(
    "Repeated target text templates:",
    sum(
        1 for text in by_text
        if sum(r["text"] == text for r in all_records) > 1
    )
)
print(
    "Same text with conflicting fact labels:",
    sum(len(labels) > 1 for labels in by_text.values())
)

print("\n========== FACT LABEL AUDIT ==========")

rows = []

for split, records in [
    ("train", train), ("val", val), ("test", test)
]:
    total = sum(len(r["facts"]) for r in records)
    literal = 0
    multi_origin_fact = 0
    unseen = 0

    for r in records:
        tokens = set(re.findall(r"[a-z0-9]+", r["text"]))

        for fact in r["facts"]:
            topic = fact.split("_", 1)[-1]
            topic_tokens = set(
                re.findall(r"[a-z0-9]+", topic.replace("_", " "))
            )

            literal += int(
                bool(topic_tokens) and topic_tokens <= tokens
            )

            multi_origin_fact += int(
                r["origin_counts"][fact] >= 2
            )

            unseen += int(fact not in vocab)

    rows.append({
        "split": split,
        "fact_instances": total,
        "literal_topic_match": literal,
        "literal_match_rate": literal / max(1, total),
        "multi_origin_fact_instances": multi_origin_fact,
        "unseen_fact_instances": unseen,
    })

fact_audit = pd.DataFrame(rows)
print(fact_audit.to_string(index=False))

print("\n========== TEXT-ONLY FACT CLASSIFIER ==========")

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=12000,
    sublinear_tf=True,
)

X_train = vectorizer.fit_transform([r["text"] for r in train])
X_val = vectorizer.transform([r["text"] for r in val])
X_test = vectorizer.transform([r["text"] for r in test])

models = []

for fact in vocab:
    y = np.array([int(fact in r["facts"]) for r in train])

    if len(set(y)) == 1:
        models.append(float(y[0]))
    else:
        m = LogisticRegression(
            max_iter=900,
            class_weight="balanced",
            random_state=11,
        )
        m.fit(X_train, y)
        models.append(m)


def probabilities(X):
    cols = []

    for model in models:
        if isinstance(model, float):
            cols.append(np.full(X.shape[0], model))
        else:
            cols.append(model.predict_proba(X)[:, 1])

    return np.column_stack(cols)


def truth(records):
    return np.array([
        [int(f in r["facts"]) for f in vocab]
        for r in records
    ])


Y_val = truth(val)
Y_test = truth(test)

P_val = probabilities(X_val)
P_test = probabilities(X_test)


def micro_f1(y, pred):
    tp = np.logical_and(y == 1, pred == 1).sum()
    fp = np.logical_and(y == 0, pred == 1).sum()
    fn = np.logical_and(y == 1, pred == 0).sum()

    return float(2 * tp / max(1, 2*tp + fp + fn))


thresholds = np.linspace(0.1, 0.9, 17)

threshold = max(
    thresholds,
    key=lambda t: micro_f1(Y_val, P_val >= t)
)

actual = micro_f1(Y_test, P_test >= threshold)

rng = np.random.default_rng(20261109)
shuffled = []

for _ in range(30):
    permutation = rng.permutation(len(test))
    shuffled.append(
        micro_f1(
            Y_test,
            P_test[permutation] >= threshold
        )
    )

print("Validation selected threshold:", round(float(threshold), 4))
print("Actual Test Fact Detection F1:", round(actual, 5))
print("Shuffled Test Text F1 mean:", round(float(np.mean(shuffled)), 5))
print("Shuffled Test Text F1 max:", round(float(np.max(shuffled)), 5))

print("\n========== FACT DISTRIBUTION ==========")

for split, records in [("train", train), ("val", val), ("test", test)]:
    counts = Counter(
        f for r in records for f in r["facts"]
    )

    print(f"\n[{split}]")
    print("Number of fact types:", len(counts))
    print("Fact counts:", dict(counts))

fact_audit.to_csv(
    OUT / "mug_e7w_leakage_audit.csv", index=False
)

print("\n[DONE] E7-W leakage audit complete")
