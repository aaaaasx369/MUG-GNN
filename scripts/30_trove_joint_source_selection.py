import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/trove_multi_en_aligned.json"
SPLIT = ROOT / "results/trove_group_split.json"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
POOL_K = 30
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")

MIN_SCORES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
MAX_PARENTS = [1, 2, 3, 4, 5]
RATIOS = [0.50, 0.65, 0.80, 0.90]
REDUNDANCY_WEIGHTS = [0.10, 0.25, 0.40]
COMPLEMENT_WEIGHTS = [0.05, 0.15, 0.30]


def tokenize(text):
    return set(TOKEN_RE.findall(str(text).lower()))


def load_splits():
    cases = json.loads(INPUT.read_text(encoding="utf-8"))
    split = json.loads(SPLIT.read_text(encoding="utf-8"))

    groups = {
        s: set(split[s]["document_ids"])
        for s in ("train", "val", "test")
    }
    ids = {
        s: set(split[s]["case_ids"])
        for s in groups
    }

    assert not (groups["train"] & groups["val"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["val"] & groups["test"])
    assert not (ids["train"] & ids["val"])
    assert not (ids["train"] & ids["test"])
    assert not (ids["val"] & ids["test"])

    result = {
        s: [c for c in cases if c["case_id"] in ids[s]]
        for s in groups
    }

    for s in result:
        assert len(result[s]) == len(ids[s])
        assert {c["document_id"] for c in result[s]} == groups[s]

    print("========== SPLIT VERIFICATION ==========", flush=True)
    for s in ("train", "val", "test"):
        print(
            s.upper(),
            "groups=", len(groups[s]),
            "cases=", len(result[s]),
            "gold=", sum(len(c["global_gold"]) for c in result[s]),
            flush=True,
        )

    return result


def train_tfidf(train):
    # Same deterministic training-only fitting
    # procedure as E7-C/E7-E.
    corpus = [c["target_text"] for c in train]
    sources = [
        t for c in train
        for t in c["global_candidates"].values()
    ]

    if len(sources) > 80000:
        rng = np.random.default_rng(SEED)
        indices = rng.choice(
            len(sources), size=80000, replace=False
        )
        sources = [sources[int(i)] for i in indices]

    corpus.extend(sources)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        min_df=2,
        max_features=50000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    vectorizer.fit(corpus)

    print(
        "TF-IDF vocabulary:",
        len(vectorizer.vocabulary_),
        flush=True,
    )

    return vectorizer


def build_cache(cases, tfidf, split_name):
    cache = []

    for count, case in enumerate(cases, 1):
        ids = list(case["global_candidates"])
        texts = [case["global_candidates"][i] for i in ids]
        gold = set(case["global_gold"])

        if not ids:
            raise ValueError("Empty candidates: " + case["case_id"])

        if not gold <= set(ids):
            raise ValueError("Gold missing: " + case["case_id"])

        q = tfidf.transform([case["target_text"]])
        d = tfidf.transform(texts)
        scores = np.asarray(linear_kernel(q, d)).ravel()

        order = sorted(
            range(len(ids)),
            key=lambda i: (-float(scores[i]), ids[i])
        )[:POOL_K]

        short_ids = [ids[i] for i in order]
        short_texts = [texts[i] for i in order]
        short_scores = np.asarray(
            [scores[i] for i in order],
            dtype=float
        )

        # Pairwise source similarity used for
        # redundancy-aware selection only.
        source_matrix = d[order]
        pair_sim = np.asarray(
            linear_kernel(source_matrix, source_matrix)
        )

        target_tokens = tokenize(case["target_text"])
        source_tokens = [
            tokenize(t) & target_tokens
            for t in short_texts
        ]

        cache.append({
            "case_id": case["case_id"],
            "document_id": case["document_id"],
            "gold": gold,
            "ids": short_ids,
            "scores": short_scores,
            "pair_sim": pair_sim,
            "target_tokens": target_tokens,
            "source_tokens": source_tokens,
            "full_gold_count": len(gold),
            "reachable_gold_count": len(gold & set(short_ids)),
        })

        if count % 100 == 0:
            print(
                f"[{split_name}] features: "
                f"{count}/{len(cases)}",
                flush=True
            )

    return cache


def choose(entry, config):
    method = config["method"]
    scores = entry["scores"]
    ids = entry["ids"]
    n = len(ids)

    minimum = config["min_score"]
    kmax = config.get("max_parents", n)
    ratio = config.get("ratio", 0.0)
    penalty = config.get("penalty", 0.0)
    bonus = config.get("bonus", 0.0)

    if method == "independent":
        return {
            ids[i] for i in range(n)
            if scores[i] >= minimum
        }

    if n == 0:
        return set()

    selected = []
    remaining = set(range(n))
    covered = set()
    target_size = max(1, len(entry["target_tokens"]))
    top_score = float(scores[0])

    for _ in range(min(kmax, n)):
        best_index = None
        best_value = -float("inf")

        for i in remaining:
            base = float(scores[i])

            if method == "dynamic":
                adjusted = base

            else:
                redundancy = (
                    max(
                        float(entry["pair_sim"][i, j])
                        for j in selected
                    )
                    if selected else 0.0
                )

                novelty = len(
                    entry["source_tokens"][i] - covered
                ) / target_size

                adjusted = base - penalty * redundancy

                if method == "complementarity":
                    adjusted += bonus * novelty

            if adjusted > best_value:
                best_index = i
                best_value = adjusted

        if best_index is None:
            break

        # First parent must pass the absolute threshold.
        # Later parents must also pass a relative score
        # threshold against the best initial candidate.
        if float(scores[best_index]) < minimum:
            break

        if selected and best_value < ratio * top_score:
            break

        selected.append(best_index)
        remaining.remove(best_index)
        covered |= entry["source_tokens"][best_index]

    return {ids[i] for i in selected}


def compute_metrics(cache, config):
    tp = fp = fn = 0
    exact_all = 0
    exact_nonempty = 0
    n_nonempty = 0
    pred_count = 0
    rows = []

    for e in cache:
        gold = e["gold"]
        pred = choose(e, config)

        a = len(pred & gold)
        b = len(pred - gold)
        c = len(gold - pred)

        tp += a
        fp += b
        fn += c
        pred_count += len(pred)

        correct = int(pred == gold)
        exact_all += correct

        if gold:
            n_nonempty += 1
            exact_nonempty += correct

        rows.append({
            "case_id": e["case_id"],
            "document_id": e["document_id"],
            "gold_count": len(gold),
            "predicted_count": len(pred),
            "tp": a,
            "fp": b,
            "fn": c,
            "set_exact": correct,
        })

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if (2 * tp + fp + fn) else 0.0
    )

    metrics = {
        "precision": precision,
        "recall": recall,
        "edge_f1": f1,
        "set_exact": exact_all / len(cache),
        "set_exact_nonempty": (
            exact_nonempty / n_nonempty
            if n_nonempty else 0.0
        ),
        "mean_predicted_parents": pred_count / len(cache),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }

    return metrics, pd.DataFrame(rows)


def make_grid(method):
    for minimum in MIN_SCORES:
        if method == "independent":
            yield {
                "method": method,
                "min_score": minimum,
            }
            continue

        for kmax in MAX_PARENTS:
            for ratio in RATIOS:
                base = {
                    "method": method,
                    "min_score": minimum,
                    "max_parents": kmax,
                    "ratio": ratio,
                }

                if method == "dynamic":
                    yield base

                elif method == "redundancy":
                    for penalty in REDUNDANCY_WEIGHTS:
                        yield {**base, "penalty": penalty}

                elif method == "complementarity":
                    for penalty in REDUNDANCY_WEIGHTS:
                        for bonus in COMPLEMENT_WEIGHTS:
                            yield {
                                **base,
                                "penalty": penalty,
                                "bonus": bonus,
                            }


def select_on_validation(cache, method):
    best = None
    trials = 0

    for config in make_grid(method):
        metrics, _ = compute_metrics(cache, config)
        trials += 1

        # Primary objective: nonempty source-set exact.
        # Secondary: edge F1.
        # No test information enters this decision.
        objective = (
            metrics["set_exact_nonempty"],
            metrics["edge_f1"],
            -metrics["mean_predicted_parents"],
        )

        if best is None or objective > best["objective"]:
            best = {
                "config": config,
                "metrics": metrics,
                "objective": objective,
            }

    print(
        f"[VAL] {method}: trials={trials} "
        f"nonempty_exact="
        f"{best['metrics']['set_exact_nonempty']:.4f} "
        f"edge_f1={best['metrics']['edge_f1']:.4f}",
        flush=True,
    )

    return best


def main():
    splits = load_splits()

    print("\n========== TF-IDF FIT ==========", flush=True)
    tfidf = train_tfidf(splits["train"])

    print("\n========== BUILD CANDIDATE POOLS ==========", flush=True)
    val = build_cache(splits["val"], tfidf, "VAL")
    test = build_cache(splits["test"], tfidf, "TEST")

    for name, cache in [("VAL", val), ("TEST", test)]:
        gold_count = sum(e["full_gold_count"] for e in cache)
        retrieved = sum(
            e["reachable_gold_count"] for e in cache
        )
        print(
            f"{name} Top-{POOL_K} gold coverage: "
            f"{retrieved}/{gold_count}="
            f"{retrieved / gold_count:.4f}",
            flush=True,
        )

    methods = [
        "independent",
        "dynamic",
        "redundancy",
        "complementarity",
    ]

    print("\n========== VALIDATION SELECTION ==========", flush=True)
    selected_configs = {
        m: select_on_validation(val, m)
        for m in methods
    }

    (OUT / "trove_e7f_val_configs.json").write_text(
        json.dumps(
            {
                m: {
                    "config": v["config"],
                    "val_metrics": v["metrics"],
                }
                for m, v in selected_configs.items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = []

    print("\n========== TEST RESULTS ==========", flush=True)

    for method in methods:
        config = selected_configs[method]["config"]
        metrics, details = compute_metrics(test, config)

        summary.append({
            "method": method,
            **metrics,
        })

        details.to_csv(
            OUT / f"trove_e7f_{method}_test.csv",
            index=False,
        )

        print(
            f"{method:18s} "
            f"F1={metrics['edge_f1']:.4f} "
            f"NonemptyExact="
            f"{metrics['set_exact_nonempty']:.4f} "
            f"AllExact={metrics['set_exact']:.4f}",
            flush=True,
        )

    result = pd.DataFrame(summary)

    result.to_csv(
        OUT / "trove_e7f_summary.csv",
        index=False,
    )

    print("\n========== FINAL SUMMARY ==========", flush=True)
    print(
        result.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        ),
        flush=True,
    )

    print("\n========== CONFIGURATIONS ==========", flush=True)
    for m, value in selected_configs.items():
        print(m, json.dumps(value["config"]), flush=True)

    print("\n[DONE] E7-F completed successfully", flush=True)
    print("[SAVED] results/trove_e7f_summary.csv", flush=True)
    print("[SAVED] results/trove_e7f_val_configs.json", flush=True)


if __name__ == "__main__":
    main()
