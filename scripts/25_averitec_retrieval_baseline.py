import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

with open(DATA / "averitec_evidence_train.json", encoding="utf-8") as f:
    train = json.load(f)

with open(DATA / "averitec_evidence_dev.json", encoding="utf-8") as f:
    dev = json.load(f)


def normalize(s):
    return re.sub(r"\s+", " ", str(s or "")).strip()


def evidence_text(e):
    # Incorporate the question because answers such
    # as "No" are meaningless without their question.
    return normalize(
        e.get("question", "") + " " +
        e.get("answer", "")
    )


# Fit IDF on training claims/evidence only.
train_corpus = []
for item in train:
    train_corpus.append(normalize(item["claim"]))
    for evidence in item["evidence"]:
        text = evidence_text(evidence)
        if text:
            train_corpus.append(text)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    lowercase=True,
    min_df=2,
    max_features=50000,
    sublinear_tf=True
)
vectorizer.fit(train_corpus)

# Build one evidence index using DEV annotations.
# This is a closed-pool retrieval diagnostic, not
# retrieval from the open web.
documents = []
owners = []

for item in dev:
    gid = item["graph_id"]
    for e in item["evidence"]:
        text = evidence_text(e)
        if text:
            documents.append(text)
            owners.append(gid)

queries = [normalize(item["claim"]) for item in dev]
query_ids = [item["graph_id"] for item in dev]

if not documents:
    raise RuntimeError("No evidence documents found.")

q_matrix = vectorizer.transform(queries)
d_matrix = vectorizer.transform(documents)

# Sparse cosine similarity because TF-IDF uses
# L2 normalization by default.
scores = linear_kernel(q_matrix, d_matrix)

owner_to_indices = {}
for idx, gid in enumerate(owners):
    owner_to_indices.setdefault(gid, set()).add(idx)

KS = [1, 3, 5, 10, 20]
records = []
examples = []

for qi, gid in enumerate(query_ids):
    gold = owner_to_indices.get(gid, set())
    if not gold:
        continue

    ranking = np.argsort(-scores[qi], kind="stable")

    record = {
        "graph_id": gid,
        "gold_evidence_count": len(gold),
    }

    for k in KS:
        found = len(
            set(ranking[:k].tolist()) & gold
        )
        record[f"recall_at_{k}"] = found / len(gold)
        record[f"hit_at_{k}"] = int(found > 0)

    records.append(record)

    if len(examples) < 5:
        top = ranking[:5]
        examples.append({
            "claim": queries[qi],
            "top5": [
                {
                    "score": round(float(scores[qi, j]), 4),
                    "same_claim_gold": owners[j] == gid,
                    "evidence": documents[j][:400]
                }
                for j in top
            ]
        })

df = pd.DataFrame(records)
df.to_csv(
    OUT / "averitec_retrieval_dev_details.csv",
    index=False
)

print("\n========== E7-A AVERITEC RETRIEVAL ==========")
print("Train claims:", len(train))
print("Dev claims:", len(dev))
print("Indexed dev evidence:", len(documents))
print("Evaluated dev claims:", len(df))

for k in KS:
    print(
        f"Recall@{k}: "
        f"{df[f'recall_at_{k}'].mean():.4f} | "
        f"Hit@{k}: "
        f"{df[f'hit_at_{k}'].mean():.4f}"
    )

print("\n========== EXAMPLES ==========")
for ex in examples:
    print("\nCLAIM:", ex["claim"])
    for result in ex["top5"]:
        print(
            f"  score={result['score']:.4f} "
            f"gold={result['same_claim_gold']}"
        )
        print("  ", result["evidence"][:220])

print("\n[SAVED] results/averitec_retrieval_dev_details.csv")
