import os
import json
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
)
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

INPUT = DATA / "trove_multi_en_aligned.json"
SPLIT = OUT / "trove_group_split.json"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"

LEXICAL_K = 50
SEMANTIC_K = 20
KS = [1, 3, 5, 10]

BATCH_EMBED = 64
BATCH_CROSS = 32

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("DEVICE:", DEVICE, flush=True)


def load_data():
    with INPUT.open(encoding="utf-8") as f:
        cases = json.load(f)

    with SPLIT.open(encoding="utf-8") as f:
        split = json.load(f)

    # The saved split is the source of truth.
    split_ids = {
        name: set(split[name]["case_ids"])
        for name in ("train", "val", "test")
    }

    assert not (split_ids["train"] & split_ids["val"])
    assert not (split_ids["train"] & split_ids["test"])
    assert not (split_ids["val"] & split_ids["test"])

    all_ids = [c["case_id"] for c in cases]
    assert len(all_ids) == len(set(all_ids))
    assert set(all_ids) == set.union(*split_ids.values())

    result = {
        name: [
            c for c in cases
            if c["case_id"] in split_ids[name]
        ]
        for name in split_ids
    }

    for name in result:
        expected_groups = set(
            split[name]["document_ids"]
        )

        actual_groups = {
            c["document_id"]
            for c in result[name]
        }

        assert expected_groups == actual_groups

        for c in result[name]:
            assert set(c["global_gold"]) <= set(
                c["global_candidates"]
            )

    return result


def train_tfidf(train):
    corpus = [c["target_text"] for c in train]

    texts = []
    for c in train:
        texts.extend(c["global_candidates"].values())

    # Deterministic sample to limit IDF fitting cost.
    if len(texts) > 80000:
        rng = np.random.default_rng(42)
        indices = rng.choice(
            len(texts), size=80000, replace=False
        )
        texts = [texts[int(i)] for i in indices]

    corpus.extend(texts)

    model = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        min_df=2,
        max_features=50000,
        sublinear_tf=True,
        dtype=np.float32,
    )

    model.fit(corpus)
    return model


def lexical_shortlist(cases, tfidf):
    output = []

    for c in tqdm(cases, desc="TF-IDF shortlist"):
        ids = list(c["global_candidates"])
        texts = [
            c["global_candidates"][sid]
            for sid in ids
        ]

        q = tfidf.transform([c["target_text"]])
        d = tfidf.transform(texts)
        scores = linear_kernel(q, d).ravel()

        ordering = sorted(
            range(len(ids)),
            key=lambda i: (-float(scores[i]), ids[i])
        )

        shortlist = ordering[:LEXICAL_K]

        output.append({
            "case": c,
            "ids": ids,
            "texts": texts,
            "lexical_scores": scores,
            "lexical_order": ordering,
            "shortlist": shortlist,
        })

    return output


def batch_encode(model, texts, prefix=""):
    # The BGE model accepts ordinary sentences.
    # Its encode normalization makes dot product cosine.
    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    return model.encode(
        texts,
        batch_size=BATCH_EMBED,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)


def embed_shortlists(entries, model):
    """
    Encode each unique text once per split.
    Only shortlisted source texts are encoded.
    """
    unique = {}
    for entry in entries:
        text = entry["case"]["target_text"]
        unique.setdefault(text, len(unique))

        for i in entry["shortlist"]:
            text = entry["texts"][i]
            unique.setdefault(text, len(unique))

    all_texts = list(unique)
    print("Unique texts to encode:", len(all_texts), flush=True)

    vectors = batch_encode(model, all_texts)

    for entry in entries:
        q = vectors[
            unique[entry["case"]["target_text"]]
        ]
        indices = entry["shortlist"]

        source_vectors = np.stack([
            vectors[unique[entry["texts"][i]]]
            for i in indices
        ])

        sims = source_vectors @ q

        entry["semantic_index_scores"] = {
            int(i): float(s)
            for i, s in zip(indices, sims)
        }

        # Preserve lexical order outside shortlist
        # strictly below all semantic candidates.
        n = len(entry["ids"])
        scores = np.full(n, -10.0, dtype=float)

        for rank, i in enumerate(
            entry["lexical_order"]
        ):
            scores[i] = -5.0 - rank / max(n, 1)

        for i, score in entry[
            "semantic_index_scores"
        ].items():
            scores[i] = score

        entry["semantic_scores"] = scores

        semantic_order = sorted(
            indices,
            key=lambda i: (
                -entry["semantic_index_scores"][i],
                entry["ids"][i]
            )
        )

        entry["semantic_top"] = (
            semantic_order[:SEMANTIC_K]
        )


def cross_rerank(entries, model):
    """
    Rerank only the semantic Top-20.

    Cross-encoder raw scores are retained for
    validation threshold selection.

    Non-reranked candidates stay below Top-20.
    """
    pairs = []
    positions = []

    for ei, entry in enumerate(entries):
        q = entry["case"]["target_text"]

        for i in entry["semantic_top"]:
            pairs.append((q, entry["texts"][i]))
            positions.append((ei, i))

    print("Cross-encoder pairs:", len(pairs), flush=True)

    raw_scores = model.predict(
        pairs,
        batch_size=BATCH_CROSS,
        show_progress_bar=True,
        convert_to_numpy=True,
        apply_softmax=False,
    )

    raw_scores = np.asarray(
        raw_scores, dtype=float
    ).reshape(-1)

    for entry in entries:
        entry["cross_raw_scores"] = {}
        # Ranking scores put the cross-reranked
        # top-20 strictly above other candidates.
        scores = entry["semantic_scores"].copy()

        order = sorted(
            entry["shortlist"],
            key=lambda i: (
                -entry["semantic_scores"][i],
                entry["ids"][i]
            )
        )

        for rank, i in enumerate(order):
            scores[i] = -2.0 - rank / max(
                len(order), 1
            )

        entry["cross_scores"] = scores

    for (ei, i), score in zip(
        positions, raw_scores
    ):
        entries[ei]["cross_raw_scores"][i] = (
            float(score)
        )

    for entry in entries:
        selected = sorted(
            entry["cross_raw_scores"],
            key=lambda i: (
                -entry["cross_raw_scores"][i],
                entry["ids"][i]
            )
        )

        # Cross-encoder rank above other candidates.
        # Use rank-based values because raw
        # cross-encoder logits are uncalibrated.
        for rank, i in enumerate(selected):
            entry["cross_scores"][i] = (
                3.0 - rank / max(len(selected), 1)
            )


def choose_threshold(entries, method):
    """
    Optimize validation micro edge F1,
    using only candidates eligible for selection.
    """
    scores = []
    labels = []

    for e in entries:
        if method == "semantic":
            idx = e["shortlist"]
            values = [
                e["semantic_index_scores"][i]
                for i in idx
            ]
        elif method == "cross":
            idx = e["semantic_top"]
            values = [
                e["cross_raw_scores"][i]
                for i in idx
            ]
        else:
            raise ValueError(method)

        gold = set(e["case"]["global_gold"])

        for i, value in zip(idx, values):
            scores.append(value)
            labels.append(int(e["ids"][i] in gold))

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)

    precision, recall, thresholds = (
        precision_recall_curve(labels, scores)
    )

    f1 = (
        2 * precision[:-1] * recall[:-1] /
        np.maximum(
            precision[:-1] + recall[:-1],
            1e-12
        )
    )

    best = np.flatnonzero(
        np.isclose(f1, f1.max())
    )[-1]

    return float(thresholds[best])


def selected_sources(entry, method, threshold):
    if method == "semantic":
        return {
            entry["ids"][i]
            for i, score in entry[
                "semantic_index_scores"
            ].items()
            if score >= threshold
        }

    if method == "cross":
        return {
            entry["ids"][i]
            for i, score in entry[
                "cross_raw_scores"
            ].items()
            if score >= threshold
        }

    raise ValueError(method)


def evaluate(entries, method, threshold):
    rows = []
    all_labels = []
    all_scores = []
    tp = fp = fn = 0
    rel_total = Counter()
    rel_hit = Counter()

    lexical_gold = 0
    semantic_gold = 0
    gold_total = 0

    for e in entries:
        c = e["case"]
        ids = e["ids"]
        gold = set(c["global_gold"])

        scores = e[f"{method}_scores"]

        ordering = sorted(
            range(len(ids)),
            key=lambda i: (
                -float(scores[i]), ids[i]
            )
        )

        ranked = [ids[i] for i in ordering]
        predicted = selected_sources(
            e, method, threshold
        )

        correct = len(predicted & gold)

        tp += correct
        fp += len(predicted - gold)
        fn += len(gold - predicted)

        gold_total += len(gold)

        lexical_set = {
            ids[i] for i in e["shortlist"]
        }
        semantic_set = {
            ids[i] for i in e["semantic_top"]
        }

        lexical_gold += len(gold & lexical_set)
        semantic_gold += len(gold & semantic_set)

        row = {
            "case_id": c["case_id"],
            "document_id": c["document_id"],
            "gold_count": len(gold),
            "pred_count": len(predicted),
            "set_exact": int(predicted == gold),
        }

        for k in KS:
            top = set(ranked[:k])
            hit = len(top & gold)

            row[f"recall_at_{k}"] = (
                hit / len(gold)
                if gold else np.nan
            )
            row[f"hit_at_{k}"] = (
                int(hit > 0)
                if gold else np.nan
            )
            row[f"precision_at_{k}"] = (
                hit / min(k, len(ids))
            )

        top5 = set(ranked[:5])
        for sid, relation in c[
            "global_gold"
        ].items():
            rel_total[relation] += 1
            rel_hit[relation] += int(
                sid in top5
            )

        rows.append(row)

        labels = np.asarray([
            int(sid in gold) for sid in ids
        ])

        all_labels.append(labels)
        all_scores.append(scores)

    labels = np.concatenate(all_labels)
    scores = np.concatenate(all_scores)
    frame = pd.DataFrame(rows)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    nonempty = frame[
        frame["gold_count"] > 0
    ]

    metrics = {
        "method": method,
        "cases": len(entries),
        "pairs": len(labels),
        "gold_links": int(labels.sum()),
        "prevalence": float(labels.mean()),
        "micro_ap": average_precision_score(
            labels, scores
        ),
        "threshold": threshold,
        "edge_precision": precision,
        "edge_recall": recall,
        "edge_f1": f1,
        "set_exact": frame["set_exact"].mean(),
        "set_exact_nonempty": (
            nonempty["set_exact"].mean()
            if len(nonempty) else np.nan
        ),
        "lexical_top50_gold_coverage": (
            lexical_gold / gold_total
            if gold_total else np.nan
        ),
        "semantic_top20_gold_coverage": (
            semantic_gold / gold_total
            if gold_total else np.nan
        ),
    }

    for k in KS:
        metrics[f"recall_at_{k}"] = (
            frame[f"recall_at_{k}"].mean()
        )
        metrics[f"hit_at_{k}"] = (
            frame[f"hit_at_{k}"].mean()
        )

    relations = [
        {
            "method": method,
            "relation": relation,
            "gold_links": count,
            "found_at_5": rel_hit[relation],
            "recall_at_5": (
                rel_hit[relation] / count
            ),
        }
        for relation, count in sorted(
            rel_total.items()
        )
    ]

    return metrics, frame, relations


def main():
    splits = load_data()

    print("\n========== SPLIT VERIFICATION ==========")
    for split in ("train", "val", "test"):
        print(
            split,
            "cases=", len(splits[split]),
            "groups=", len({
                c["document_id"]
                for c in splits[split]
            })
        )

    print("\n========== FIT TF-IDF (TRAIN ONLY) ==========")
    tfidf = train_tfidf(splits["train"])

    entries = {}

    for split in ("val", "test"):
        print(f"\n========== {split.upper()} ==========")
        entries[split] = lexical_shortlist(
            splits[split], tfidf
        )

    print("\n========== LOAD EMBEDDING MODEL ==========")
    embedder = SentenceTransformer(
        EMBED_MODEL,
        device=DEVICE
    )

    for split in ("val", "test"):
        print(
            f"\n========== ENCODE {split.upper()} =========="
        )
        embed_shortlists(entries[split], embedder)

    del embedder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n========== LOAD CROSS-ENCODER ==========")
    cross = CrossEncoder(
        CROSS_MODEL,
        device=DEVICE
    )

    for split in ("val", "test"):
        print(
            f"\n========== RERANK {split.upper()} =========="
        )
        cross_rerank(entries[split], cross)

    print("\n========== SELECT VAL THRESHOLDS ==========")
    thresholds = {
        method: choose_threshold(
            entries["val"], method
        )
        for method in ("semantic", "cross")
    }

    for method, threshold in thresholds.items():
        print(method, "threshold=", threshold)

    print("\n========== TEST RESULTS ==========")

    summary = []
    relation_rows = []

    for method in ("semantic", "cross"):
        result, details, relations = evaluate(
            entries["test"],
            method,
            thresholds[method]
        )

        summary.append(result)
        relation_rows.extend(relations)

        details.to_csv(
            OUT / f"trove_e7d_{method}_test.csv",
            index=False
        )

    df = pd.DataFrame(summary)
    rdf = pd.DataFrame(relation_rows)

    df.to_csv(
        OUT / "trove_e7d_summary.csv",
        index=False
    )

    rdf.to_csv(
        OUT / "trove_e7d_relation_recall.csv",
        index=False
    )

    cols = [
        "method",
        "micro_ap",
        "recall_at_1",
        "recall_at_3",
        "recall_at_5",
        "recall_at_10",
        "edge_precision",
        "edge_recall",
        "edge_f1",
        "set_exact",
        "set_exact_nonempty",
        "lexical_top50_gold_coverage",
        "semantic_top20_gold_coverage",
    ]

    print(
        df[cols].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n========== RELATION RECALL@5 ==========")
    print(
        rdf.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n========== E7-C PREVIOUS BASELINES ==========")

    previous = OUT / "trove_e7c_summary.csv"

    if previous.exists():
        old = pd.read_csv(previous)
        cols_old = [
            "method", "micro_ap",
            "recall_at_5", "edge_f1",
            "set_exact_nonempty"
        ]
        print(old[cols_old].to_string(index=False))

    print("\n[SAVED] results/trove_e7d_summary.csv")
    print("[SAVED] results/trove_e7d_relation_recall.csv")


if __name__ == "__main__":
    main()
