import json
import gc
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

EMBED_NAME = "BAAI/bge-small-en-v1.5"
CROSS_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TOP = 50
KS = [1, 3, 5, 10, 20, 50, 100]
BATCH_EMBED = 64 if DEVICE == "cuda" else 16
BATCH_CROSS = 32 if DEVICE == "cuda" else 8


def load():
    with (DATA / "trove_multi_en_aligned.json").open() as f:
        all_cases = json.load(f)

    with (OUT / "trove_group_split.json").open() as f:
        split = json.load(f)

    ids = {
        s: set(split[s]["case_ids"])
        for s in ("train", "val", "test")
    }

    assert not (ids["train"] & ids["val"])
    assert not (ids["train"] & ids["test"])
    assert not (ids["val"] & ids["test"])

    cases = {
        s: [c for c in all_cases if c["case_id"] in ids[s]]
        for s in ids
    }

    for s in cases:
        assert len(cases[s]) == len(ids[s])
        for c in cases[s]:
            assert set(c["global_gold"]) <= set(c["global_candidates"])

    return cases


def fit_tfidf(cases):
    texts = [c["target_text"] for c in cases]
    sources = [
        t for c in cases
        for t in c["global_candidates"].values()
    ]

    if len(sources) > 80000:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(sources), 80000, replace=False)
        sources = [sources[int(i)] for i in idx]

    texts.extend(sources)

    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        min_df=2,
        max_features=50000,
        sublinear_tf=True,
        dtype=np.float32
    )
    tfidf.fit(texts)
    return tfidf


def prepare(cases, tfidf, embedder):
    entries = []

    for c in tqdm(cases, desc="Full-pool embedding"):
        ids = list(c["global_candidates"])
        texts = [c["global_candidates"][i] for i in ids]
        gold = set(c["global_gold"])

        if not ids:
            raise ValueError(f"Empty global pool: {c['case_id']}")

        q = tfidf.transform([c["target_text"]])
        d = tfidf.transform(texts)
        lex = np.asarray(linear_kernel(q, d)).ravel()

        # Full-pool: no lexical prefilter.
        v = embedder.encode(
            [c["target_text"]] + texts,
            batch_size=BATCH_EMBED,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        sem = np.asarray(v[1:] @ v[0], dtype=np.float32)

        assert len(lex) == len(ids) == len(sem)
        assert np.isfinite(sem).all()

        entries.append({
            "case": c,
            "ids": ids,
            "gold": gold,
            "lex": lex.astype(np.float32),
            "sem": sem,
        })

    return entries


def ordered(entry, score):
    return sorted(
        range(len(entry["ids"])),
        key=lambda i: (
            -float(score[i]),
            entry["ids"][i]
        )
    )


def run_cross(entries, cross, base_name, result_name):
    """
    Cross-rerank top 50 of one base method.
    Untouched candidates retain original base ordering.

    Predicted edges are restricted to reranked top 50;
    full-pool ranking still includes fallback candidates.
    """
    pending = []
    positions = []

    for ei, e in enumerate(entries):
        base = e[base_name]
        top = ordered(e, base)[:TOP]
        e[f"{result_name}_top"] = top
        e[f"{result_name}_raw"] = {}

        for i in top:
            pending.append((
                e["case"]["target_text"],
                e["case"]["global_candidates"][e["ids"][i]]
            ))
            positions.append((ei, i))

    print(
        f"{result_name} cross pairs: {len(pending)}",
        flush=True
    )

    # Batch instead of passing tens of thousands
    # of strings to the model at once.
    for start in tqdm(
        range(0, len(pending), BATCH_CROSS),
        desc=result_name
    ):
        batch = pending[start:start + BATCH_CROSS]
        logits = cross.predict(
            batch,
            batch_size=BATCH_CROSS,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        logits = np.asarray(logits, dtype=float).reshape(-1)

        for (ei, i), value in zip(
            positions[start:start + BATCH_CROSS],
            logits
        ):
            entries[ei][f"{result_name}_raw"][i] = (
                float(value)
            )

    for e in entries:
        base_order = ordered(e, e[base_name])
        n = len(base_order)

        # All reranked items outrank fallback items.
        score = np.full(n, -2.0, dtype=np.float32)

        for rank, i in enumerate(base_order):
            score[i] = -1.0 - rank / max(n, 1)

        reranked = sorted(
            e[f"{result_name}_raw"],
            key=lambda i: (
                -e[f"{result_name}_raw"][i],
                e["ids"][i]
            )
        )

        for rank, i in enumerate(reranked):
            score[i] = 1.0 - rank / max(len(reranked), 1)

        e[result_name] = score


def eligible(entry, method):
    if method in ("lex", "sem"):
        return {
            i: float(value)
            for i, value in enumerate(entry[method])
        }
    return entry[f"{method}_raw"]


def choose_threshold(entries, method):
    """
    Val micro edge F1, counting ALL gold links,
    including those outside cross-encoder shortlist.
    """
    values, labels = [], []
    n_gold = 0

    for e in entries:
        n_gold += len(e["gold"])

        for i, score in eligible(e, method).items():
            values.append(score)
            labels.append(int(e["ids"][i] in e["gold"]))

    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=int)

    if not len(values):
        raise ValueError("No selectable candidates")

    order = np.argsort(-values, kind="stable")
    ranked_scores = values[order]
    ranked_y = labels[order]

    cum_tp = np.cumsum(ranked_y)
    # Last index of each score group, so ties are
    # always selected together.
    boundaries = np.r_[
        np.flatnonzero(np.diff(ranked_scores) != 0),
        len(ranked_scores) - 1
    ]

    selected = boundaries + 1
    tp = cum_tp[boundaries]
    f1 = 2 * tp / (selected + n_gold)

    best = int(np.argmax(f1))
    return float(ranked_scores[boundaries[best]])


def evaluate(entries, method, threshold):
    rows = []
    all_gold, all_score = [], []
    tp = fp = fn = 0
    relation_totals = Counter()
    relation_hits = Counter()

    for e in entries:
        c = e["case"]
        gold = e["gold"]
        ids = e["ids"]
        rank = ordered(e, e[method])
        ranked_ids = [ids[i] for i in rank]

        selected = {
            ids[i]
            for i, s in eligible(e, method).items()
            if s >= threshold
        }

        tp += len(selected & gold)
        fp += len(selected - gold)
        fn += len(gold - selected)

        row = {
            "case_id": c["case_id"],
            "document_id": c["document_id"],
            "gold_count": len(gold),
            "predicted_count": len(selected),
            "set_exact": int(selected == gold)
        }

        for k in KS:
            found = len(set(ranked_ids[:k]) & gold)
            row[f"recall_at_{k}"] = (
                found / len(gold) if gold else np.nan
            )

        for sid, relation in c["global_gold"].items():
            relation_totals[relation] += 1
            relation_hits[relation] += int(
                sid in ranked_ids[:5]
            )

        rows.append(row)

        all_gold.append(np.asarray(
            [int(i in gold) for i in ids], dtype=np.int8
        ))
        all_score.append(e[method])

    df = pd.DataFrame(rows)
    y = np.concatenate(all_gold)
    scores = np.concatenate(all_score)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0

    nonempty = df[df.gold_count > 0]

    result = {
        "method": method,
        "cases": len(entries),
        "gold_links": int(y.sum()),
        "micro_ap": float(average_precision_score(y, scores)),
        "threshold": threshold,
        "edge_precision": precision,
        "edge_recall": recall,
        "edge_f1": f1,
        "set_exact": float(df.set_exact.mean()),
        "set_exact_nonempty": float(
            nonempty.set_exact.mean()
        ) if len(nonempty) else np.nan
    }

    for k in KS:
        result[f"recall_at_{k}"] = float(
            df[f"recall_at_{k}"].mean()
        )

    relations = [
        {
            "method": method,
            "relation": relation,
            "gold_links": total,
            "recall_at_5": relation_hits[relation] / total
        }
        for relation, total in sorted(
            relation_totals.items()
        )
    ]

    return result, df, relations


def coverage(entries):
    records = []

    for e in entries:
        gold = e["gold"]
        for method in ("lex", "sem"):
            rank = ordered(e, e[method])
            for k in (10, 20, 50, 100):
                selected = {
                    e["ids"][i] for i in rank[:k]
                }
                records.append({
                    "case_id": e["case"]["case_id"],
                    "method": method,
                    "k": k,
                    "gold_count": len(gold),
                    "found": len(selected & gold)
                })

    df = pd.DataFrame(records)
    result = (
        df.groupby(["method", "k"], as_index=False)
        .agg(
            gold_links=("gold_count", "sum"),
            found=("found", "sum")
        )
    )
    result["coverage"] = (
        result["found"] / result["gold_links"]
    )
    return result


def main():
    splits = load()

    print("========== GROUPED DATA ==========")
    for s in ("train", "val", "test"):
        print(
            s.upper(),
            "cases=", len(splits[s]),
            "groups=", len({
                c["document_id"] for c in splits[s]
            })
        )

    print("\n========== TRAIN-ONLY TF-IDF ==========")
    tfidf = fit_tfidf(splits["train"])

    print("\n========== FULL-POOL EMBEDDINGS ==========")
    embedder = SentenceTransformer(
        EMBED_NAME, device=DEVICE
    )

    entries = {}

    for split in ("val", "test"):
        print(f"\n[{split.upper()}] Embedding")
        entries[split] = prepare(
            splits[split], tfidf, embedder
        )

    del embedder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n========== LOAD CROSS-ENCODER ==========")
    cross = CrossEncoder(
        CROSS_NAME, device=DEVICE
    )

    for split in ("val", "test"):
        for base, name in [
            ("lex", "lex_cross"),
            ("sem", "sem_cross"),
        ]:
            print(
                f"\n[{split.upper()}] {name}",
                flush=True
            )
            run_cross(entries[split], cross, base, name)

    print("\n========== VALIDATION THRESHOLDS ==========")
    methods = ["lex", "sem", "lex_cross", "sem_cross"]

    thresholds = {
        m: choose_threshold(entries["val"], m)
        for m in methods
    }

    for m, t in thresholds.items():
        print(f"{m}: {t:.6f}")

    print("\n========== TEST COVERAGE ==========")
    cov = coverage(entries["test"])
    print(
        cov.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )
    cov.to_csv(
        OUT / "trove_e7e_coverage.csv",
        index=False
    )

    metrics, relations = [], []

    for m in methods:
        result, details, relation = evaluate(
            entries["test"], m, thresholds[m]
        )
        metrics.append(result)
        relations.extend(relation)

        details.to_csv(
            OUT / f"trove_e7e_{m}_test.csv",
            index=False
        )

    summary = pd.DataFrame(metrics)
    rdf = pd.DataFrame(relations)

    summary.to_csv(
        OUT / "trove_e7e_summary.csv",
        index=False
    )
    rdf.to_csv(
        OUT / "trove_e7e_relations.csv",
        index=False
    )

    print("\n========== E7-E TEST RESULTS ==========")
    cols = [
        "method", "micro_ap",
        "recall_at_1", "recall_at_3",
        "recall_at_5", "recall_at_10",
        "edge_precision", "edge_recall",
        "edge_f1", "set_exact_nonempty"
    ]
    print(
        summary[cols].to_string(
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

    print("\n[SAVED] results/trove_e7e_summary.csv")
    print("[SAVED] results/trove_e7e_coverage.csv")
    print("[SAVED] results/trove_e7e_relations.csv")


if __name__ == "__main__":
    main()
