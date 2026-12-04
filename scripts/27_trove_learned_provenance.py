import json
import re
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    precision_recall_curve,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/trove_multi_en_aligned.json"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
KS = [1, 3, 5, 10]
NEG_PER_POS = 8
MAX_FIT_CANDIDATES = 80000

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
FEATURE_NAMES = [
    "tfidf_cosine",
    "token_jaccard",
    "source_coverage",
    "target_coverage",
    "length_ratio",
    "shared_token_count",
    "target_token_count",
    "source_token_count",
]


def load_cases():
    with SOURCE.open(encoding="utf-8") as f:
        cases = json.load(f)

    if not isinstance(cases, list) or not cases:
        raise ValueError("Empty or invalid TROVE data")

    required = [
        "case_id", "document_id",
        "target_text", "global_candidates",
        "global_gold"
    ]

    for c in cases:
        for key in required:
            if key not in c:
                raise KeyError(
                    f"{c.get('case_id')} missing {key}"
                )

        missing = (
            set(c["global_gold"])
            - set(c["global_candidates"])
        )
        if missing:
            raise ValueError(
                f"Gold candidates missing: {missing}"
            )

    return cases


def stable_seed(value):
    digest = hashlib.sha256(
        str(value).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "little")


def split_by_document(cases):
    documents = sorted({
        c["document_id"] for c in cases
    })

    rng = np.random.default_rng(SEED)
    rng.shuffle(documents)

    n = len(documents)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    group_sets = {
        "train": set(documents[:n_train]),
        "val": set(
            documents[n_train:n_train + n_val]
        ),
        "test": set(documents[n_train + n_val:])
    }

    for a in group_sets:
        for b in group_sets:
            if a != b:
                assert not (
                    group_sets[a] & group_sets[b]
                )

    splits = {
        split: [
            c for c in cases
            if c["document_id"] in group_ids
        ]
        for split, group_ids in group_sets.items()
    }

    all_ids = [
        c["case_id"] for c in cases
    ]
    assert len(set(all_ids)) == len(all_ids), (
        "Duplicate case_id detected"
    )

    assert sum(
        len(v) for v in splits.values()
    ) == len(cases)

    return splits, group_sets


def tokens(text):
    return set(TOKEN_RE.findall(text.lower()))


def fit_vectorizer(train_cases):
    corpus = [
        c["target_text"]
        for c in train_cases
    ]

    # Fit IDF only with training text.
    # Candidate cap limits memory use.
    candidates = []

    for c in train_cases:
        candidates.extend(
            c["global_candidates"].values()
        )

    if len(candidates) > MAX_FIT_CANDIDATES:
        rng = np.random.default_rng(SEED)
        indices = rng.choice(
            len(candidates),
            MAX_FIT_CANDIDATES,
            replace=False
        )
        candidates = [
            candidates[int(i)] for i in indices
        ]

    corpus.extend(candidates)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        sublinear_tf=True,
        min_df=2,
        max_features=50000,
        dtype=np.float32
    )
    vectorizer.fit(corpus)

    print(
        "TF-IDF fit documents:", len(corpus),
        "| vocabulary:", len(vectorizer.vocabulary_)
    )

    return vectorizer


def prepare_case(case, vectorizer):
    ids = list(case["global_candidates"])
    texts = [
        case["global_candidates"][sid]
        for sid in ids
    ]

    if not ids:
        raise ValueError(
            f"Empty global candidates: {case['case_id']}"
        )

    q = vectorizer.transform(
        [case["target_text"]]
    )
    d = vectorizer.transform(texts)

    similarity = np.asarray(
        linear_kernel(q, d)
    ).reshape(-1)

    target_tokens = tokens(case["target_text"])
    nt = len(target_tokens)

    features = []

    for i, source_text in enumerate(texts):
        source_tokens = tokens(source_text)
        ns = len(source_tokens)

        intersection = len(
            source_tokens & target_tokens
        )
        union = len(
            source_tokens | target_tokens
        )

        features.append([
            float(similarity[i]),
            intersection / max(union, 1),
            intersection / max(ns, 1),
            intersection / max(nt, 1),
            min(ns, nt) / max(ns, nt, 1),
            np.log1p(intersection),
            np.log1p(nt),
            np.log1p(ns),
        ])

    X = np.asarray(
        features, dtype=np.float32
    )
    y = np.asarray([
        int(sid in case["global_gold"])
        for sid in ids
    ], dtype=np.int8)

    return ids, X, y


def make_cache(cases, vectorizer):
    return [
        {
            "case": c,
            "ids": ids,
            "X": X,
            "y": y,
        }
        for c in cases
        for ids, X, y in [
            prepare_case(c, vectorizer)
        ]
    ]


def training_matrix(cache):
    X_list, y_list = [], []
    rng = np.random.default_rng(SEED)

    for entry in cache:
        pos = np.where(entry["y"] == 1)[0]
        neg = np.where(entry["y"] == 0)[0]

        neg_budget = max(
            5,
            len(pos) * NEG_PER_POS
        )

        selected_neg = rng.choice(
            neg,
            size=min(len(neg), neg_budget),
            replace=False
        )

        keep = np.concatenate([
            pos, selected_neg
        ])

        X_list.append(entry["X"][keep])
        y_list.append(entry["y"][keep])

    return (
        np.vstack(X_list),
        np.concatenate(y_list)
    )


def score_cache(cache, model=None, method="learned"):
    result = []

    for entry in cache:
        if method == "learned":
            scores = model.predict_proba(
                entry["X"]
            )[:, 1]
        elif method == "tfidf":
            scores = entry["X"][:, 0].astype(float)
        elif method == "random":
            rng = np.random.default_rng(
                stable_seed(entry["case"]["case_id"])
            )
            scores = rng.random(len(entry["ids"]))
        else:
            raise ValueError(method)

        result.append({
            **entry,
            "scores": np.asarray(
                scores, dtype=float
            ),
        })

    return result


def select_threshold(scored):
    """
    Select one global threshold on VAL,
    optimizing pair-level micro F1.
    Never use TEST labels for selection.
    """
    y = np.concatenate([
        e["y"] for e in scored
    ])
    p = np.concatenate([
        e["scores"] for e in scored
    ])

    precision, recall, thresholds = (
        precision_recall_curve(y, p)
    )

    if not len(thresholds):
        return 1.0

    p0 = precision[:-1]
    r0 = recall[:-1]
    f1 = (
        2 * p0 * r0 /
        np.maximum(p0 + r0, 1e-12)
    )

    max_f1 = float(f1.max())
    candidates = np.where(
        np.isclose(f1, max_f1)
    )[0]

    # Prefer the higher threshold on ties.
    index = int(candidates[-1])
    return float(thresholds[index])


def evaluate(scored, method, threshold=None):
    all_y = []
    all_scores = []
    all_pred = []
    rows = []
    relation_totals = Counter()
    relation_hits = Counter()

    for entry in scored:
        case = entry["case"]
        ids = entry["ids"]
        y = entry["y"]
        scores = entry["scores"]

        order = np.lexsort((
            np.asarray(ids, dtype=str),
            -scores
        ))
        ranked = [ids[int(i)] for i in order]
        gold = set(case["global_gold"])

        row = {
            "case_id": case["case_id"],
            "document_id": case["document_id"],
            "method": method,
            "gold_count": len(gold),
            "candidate_count": len(ids),
        }

        for k in KS:
            top = set(ranked[:k])
            hits = len(top & gold)

            row[f"recall_at_{k}"] = (
                hits / len(gold)
                if gold else np.nan
            )
            row[f"hit_at_{k}"] = (
                float(hits > 0)
                if gold else np.nan
            )
            row[f"precision_at_{k}"] = (
                hits / min(k, len(ids))
                if ids else np.nan
            )

        top5 = set(ranked[:5])
        for sid, relation in (
            case["global_gold"].items()
        ):
            relation_totals[relation] += 1
            relation_hits[relation] += int(
                sid in top5
            )

        if threshold is not None:
            selected = {
                ids[i]
                for i in range(len(ids))
                if scores[i] >= threshold
            }
            pred = (scores >= threshold).astype(
                np.int8
            )
            row["set_exact"] = int(
                selected == gold
            )
            row["predicted_count"] = len(selected)
            all_pred.append(pred)
        else:
            row["set_exact"] = np.nan
            row["predicted_count"] = np.nan

        rows.append(row)
        all_y.append(y)
        all_scores.append(scores)

    df = pd.DataFrame(rows)
    labels = np.concatenate(all_y)
    scores = np.concatenate(all_scores)

    metrics = {
        "method": method,
        "cases": len(df),
        "candidate_pairs": len(labels),
        "positive_pairs": int(labels.sum()),
        "prevalence": float(labels.mean()),
        "micro_ap": average_precision_score(
            labels, scores
        ),
    }

    for k in KS:
        metrics[f"recall_at_{k}"] = (
            df[f"recall_at_{k}"].mean()
        )
        metrics[f"hit_at_{k}"] = (
            df[f"hit_at_{k}"].mean()
        )
        metrics[f"precision_at_{k}"] = (
            df[f"precision_at_{k}"].mean()
        )

    if threshold is not None:
        preds = np.concatenate(all_pred)
        precision, recall, f1, _ = (
            precision_recall_fscore_support(
                labels,
                preds,
                average="binary",
                zero_division=0
            )
        )

        metrics.update({
            "threshold": threshold,
            "edge_precision": precision,
            "edge_recall": recall,
            "edge_f1": f1,
            "set_exact": df["set_exact"].mean(),
        })

        # Separate empty/nonempty gold cases.
        for name, mask in [
            ("nonempty", df["gold_count"] > 0),
            ("empty", df["gold_count"] == 0)
        ]:
            part = df.loc[mask]
            metrics[f"set_exact_{name}"] = (
                part["set_exact"].mean()
                if len(part) else np.nan
            )
    else:
        metrics.update({
            "threshold": np.nan,
            "edge_precision": np.nan,
            "edge_recall": np.nan,
            "edge_f1": np.nan,
            "set_exact": np.nan,
            "set_exact_nonempty": np.nan,
            "set_exact_empty": np.nan,
        })

    relation_rows = []

    for relation in sorted(relation_totals):
        total = relation_totals[relation]
        relation_rows.append({
            "method": method,
            "relation": relation,
            "gold_links": total,
            "found_at_5": relation_hits[relation],
            "recall_at_5": (
                relation_hits[relation] / total
            ),
        })

    return metrics, df, relation_rows


def main():
    cases = load_cases()
    splits, groups = split_by_document(cases)

    print("========== GROUP SPLIT ==========")
    for split in ("train", "val", "test"):
        data = splits[split]
        print(
            split.upper(),
            "groups=", len(groups[split]),
            "cases=", len(data),
            "gold_links=", sum(
                len(c["global_gold"]) for c in data
            )
        )

    split_info = {
        split: {
            "document_ids": sorted(groups[split]),
            "case_ids": [
                c["case_id"] for c in splits[split]
            ]
        }
        for split in splits
    }

    (OUT / "trove_group_split.json").write_text(
        json.dumps(
            split_info,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    vectorizer = fit_vectorizer(
        splits["train"]
    )

    print("\n========== BUILD FEATURES ==========")
    caches = {}

    for split in ("train", "val", "test"):
        caches[split] = make_cache(
            splits[split], vectorizer
        )
        print(
            split.upper(),
            "pairs=", sum(
                len(x["y"]) for x in caches[split]
            ),
            "positive=", sum(
                int(x["y"].sum())
                for x in caches[split]
            )
        )

    X_train, y_train = training_matrix(
        caches["train"]
    )

    print("\n========== TRAIN MODEL ==========")
    print(
        "Sampled training pairs:", len(y_train),
        "positive:", int(y_train.sum()),
        "negative:", int((y_train == 0).sum())
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=SEED
        )
    )
    model.fit(X_train, y_train)

    coefficients = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "coefficient": (
            model.named_steps[
                "logisticregression"
            ].coef_[0]
        )
    })
    print("\nLearned coefficients:")
    print(
        coefficients.to_string(
            index=False,
            float_format=lambda v: f"{v:.4f}"
        )
    )

    # Thresholds are selected on validation only.
    val_tfidf = score_cache(
        caches["val"], method="tfidf"
    )
    val_learned = score_cache(
        caches["val"],
        model=model,
        method="learned"
    )

    thresholds = {
        "tfidf": select_threshold(val_tfidf),
        "learned": select_threshold(val_learned)
    }

    print("\n========== VAL THRESHOLDS ==========")
    for key, value in thresholds.items():
        print(f"{key}: {value:.6f}")

    metrics_rows = []
    relation_rows = []

    print("\n========== TEST EVALUATION ==========")

    for method in ("random", "tfidf", "learned"):
        scored = score_cache(
            caches["test"],
            model=model,
            method=method
        )

        threshold = thresholds.get(method)

        metrics, details, relations = evaluate(
            scored, method, threshold
        )

        metrics_rows.append(metrics)
        relation_rows.extend(relations)

        details.to_csv(
            OUT / f"trove_e7c_{method}_test.csv",
            index=False
        )

        print(
            f"\n{method.upper()}: "
            f"AP={metrics['micro_ap']:.4f} "
            f"R@5={metrics['recall_at_5']:.4f} "
            f"R@10={metrics['recall_at_10']:.4f}"
        )

        if threshold is not None:
            print(
                f"Edge F1={metrics['edge_f1']:.4f} "
                f"Set Exact={metrics['set_exact']:.4f} "
                f"Nonempty Set Exact="
                f"{metrics['set_exact_nonempty']:.4f}"
            )

    summary = pd.DataFrame(metrics_rows)
    relations = pd.DataFrame(relation_rows)

    summary.to_csv(
        OUT / "trove_e7c_summary.csv",
        index=False
    )
    relations.to_csv(
        OUT / "trove_e7c_relation_recall.csv",
        index=False
    )

    print("\n========== FINAL SUMMARY ==========")
    columns = [
        "method",
        "prevalence",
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
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda v: f"{v:.4f}"
        )
    )

    print("\n========== RELATION RECALL@5 ==========")
    print(
        relations.to_string(
            index=False,
            float_format=lambda v: f"{v:.4f}"
        )
    )

    print("\n========== SAVED ==========")
    for name in [
        "trove_group_split.json",
        "trove_e7c_summary.csv",
        "trove_e7c_relation_recall.csv",
        "trove_e7c_random_test.csv",
        "trove_e7c_tfidf_test.csv",
        "trove_e7c_learned_test.csv",
    ]:
        print(OUT / name)


if __name__ == "__main__":
    main()
