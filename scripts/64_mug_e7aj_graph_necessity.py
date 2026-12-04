#!/usr/bin/env python3
"""
MUG-GNN E7-AJ | Phase 1: Graph-Necessity Diagnostic

Uses the original V6 train/val/test split.
Does not modify V6 labels, models, or data.
No test-set tuning.

Models:
  Temporal: textual + temporal features
  Graph: Temporal + observed-graph features
  Shuffled: fixed Graph model, graph features permuted
  Corrupted: fixed Graph model, missing/rewired graph edges

This is an observational diagnostic, NOT a proof of
causal graph necessity.
"""

import argparse
import importlib.util
import json
import re
import hashlib
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/55_mug_e7aabc_full.py"

TEXT_FEATURES = [
    "cosine", "jaccard", "containment",
    "length_ratio", "node_word_count",
    "time_rank", "time_position",
    "candidate_count"
]

GRAPH_FEATURES = [
    "reachable", "in_degree", "out_degree",
    "total_degree", "ancestor_count",
    "descendant_count", "degree_rank",
    "graph_density"
]

ALL_FEATURES = TEXT_FEATURES + GRAPH_FEATURES


def load_source():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    spec = importlib.util.spec_from_file_location(
        "mug_e7aj_source", SOURCE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stable_seed(*parts):
    raw = "|".join(map(str, parts)).encode()
    return int.from_bytes(
        hashlib.sha256(raw).digest()[:4], "little"
    )


def node_text(node):
    if isinstance(node, str):
        return node
    if not isinstance(node, dict):
        return ""
    for key in (
        "text", "claim", "content", "sentence",
        "claim_text", "body", "statement"
    ):
        v = node.get(key)
        if isinstance(v, str) and v.strip():
            return v
    return ""


def tokens(s):
    return set(re.findall(r"\w+", str(s).lower()))


def parse_time(v):
    if isinstance(v, (int, float)):
        return float(v)
    try:
        t = pd.to_datetime(v, utc=True)
        if not pd.isna(t):
            return float(t.value / 1e9)
    except (ValueError, TypeError, OverflowError):
        pass
    return float("nan")


def canonical_edges(edges, valid):
    result = set()
    for e in edges:
        if not isinstance(e, (tuple, list)) or len(e) < 2:
            continue
        a, b = str(e[0]), str(e[1])
        if a != b and a in valid and b in valid:
            result.add((a, b))
    return result


def graph_features(graph, candidates, edges):
    valid = set(map(str, graph.nodes))
    edges = canonical_edges(edges, valid)

    incoming = defaultdict(set)
    outgoing = defaultdict(set)

    for a, b in edges:
        outgoing[a].add(b)
        incoming[b].add(a)

    def traverse(start, links):
        seen = set()
        stack = list(links.get(start, ()))
        while stack:
            x = stack.pop()
            if x == start or x in seen:
                continue
            seen.add(x)
            stack.extend(links.get(x, ()))
        return seen

    degrees = {
        x: len(incoming[x]) + len(outgoing[x])
        for x in valid
    }
    ranked = sorted(
        candidates,
        key=lambda x: (-degrees.get(x, 0), str(x))
    )
    degree_ranks = {
        x: i / max(len(ranked) - 1, 1)
        for i, x in enumerate(ranked)
    }

    try:
        reachable = set(map(
            str, graph.ancestors(edges)
        ))
    except Exception:
        reachable = set()

    density = len(edges) / max(len(valid) * (len(valid) - 1), 1)

    result = {}
    for n in candidates:
        result[n] = [
            float(n in reachable),
            float(len(incoming[n])),
            float(len(outgoing[n])),
            float(degrees[n]),
            float(len(traverse(n, incoming))),
            float(len(traverse(n, outgoing))),
            float(degree_ranks[n]),
            float(density)
        ]
    return result


def corrupt_edges(graph, rate, seed, mode):
    valid = set(map(str, graph.nodes))
    original = sorted(canonical_edges(graph.observed, valid))
    rng = np.random.default_rng(seed)

    if mode == "clean" or rate == 0:
        return set(original)

    if not original:
        return set()

    if mode == "drop":
        return {
            e for e in original
            if rng.random() >= rate
        }

    if mode != "rewire":
        raise ValueError(mode)

    # Preserve edge count when a valid alternative exists.
    nodes = sorted(valid)
    times = {
        n: parse_time(graph.nodes[n].get("time"))
        if isinstance(graph.nodes[n], dict)
        else float("nan")
        for n in nodes
    }

    result = set(original)

    for a, b in original:
        if rng.random() >= rate:
            continue

        alternatives = [
            n for n in nodes
            if n != a and (a, n) not in result
            and (
                np.isnan(times[a])
                or np.isnan(times[n])
                or times[a] < times[n]
            )
        ]

        if alternatives:
            result.remove((a, b))
            result.add((
                a,
                alternatives[int(rng.integers(len(alternatives)))]
            ))

    return result


def load_split(source, directory, split):
    path = directory / f"v6_{split}.json"
    if not path.exists():
        raise FileNotFoundError(path)

    raw = json.loads(path.read_text())
    graphs = [source.Graph(x) for x in raw]
    print(f"[LOAD] {split}: {len(graphs)} graphs", flush=True)
    return graphs


def extract_cases(graphs, source):
    cases = []
    missing_gold = 0

    for g in graphs:
        candidates = sorted(map(str, g.candidates))
        if len(candidates) < 2:
            continue

        times = {
            n: parse_time(g.nodes[n].get("time"))
            if isinstance(g.nodes[n], dict)
            else float("nan")
            for n in candidates
        }

        ordered = sorted(
            candidates,
            key=lambda x: (
                np.isnan(times[x]),
                times[x] if np.isfinite(times[x]) else 0,
                x
            )
        )

        time_rank = {
            n: i / max(len(ordered) - 1, 1)
            for i, n in enumerate(ordered)
        }

        for fact, gold_nodes in g.gold.items():
            gold = set(map(str, gold_nodes))
            if not gold:
                continue

            if not gold.issubset(set(candidates)):
                missing_gold += 1

            # Match the existing fact-conditioned origin
            # localization task; no oracle label is a feature.
            valid_gold = gold.intersection(candidates)
            if not valid_gold:
                continue

            target = getattr(g, "target_text", "")
            cases.append({
                "case_id": f"{g.id}::{fact}",
                "graph_id": str(g.id),
                "graph": g,
                "fact": str(fact),
                "target": str(target),
                "candidates": candidates,
                "gold": valid_gold,
                "times": times,
                "time_rank": time_rank
            })

    print(
        f"[CASES] {len(cases)} usable; "
        f"{missing_gold} incomplete-gold cases",
        flush=True
    )
    return cases


def fit_vectorizer(train_cases):
    texts = []
    for case in train_cases:
        texts.append(case["target"])
        for n in case["candidates"]:
            texts.append(
                node_text(case["graph"].nodes[n])
            )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_features=35000,
        sublinear_tf=True,
        dtype=np.float32
    )
    vectorizer.fit(texts)
    return vectorizer


def make_rows(cases, vectorizer, mode="clean",
              rate=0, seed=11, shuffle=False):
    rows = []
    metadata = []

    # Cache embeddings within this call.
    text_cache = {}

    def vec(text):
        if text not in text_cache:
            text_cache[text] = vectorizer.transform([text])
        return text_cache[text]

    for case in cases:
        g = case["graph"]
        candidates = case["candidates"]
        target = case["target"]
        target_tokens = tokens(target)

        edges = corrupt_edges(
            g, rate,
            stable_seed(seed, case["case_id"], mode, rate),
            mode
        )

        gf = graph_features(g, candidates, edges)

        if shuffle:
            rng = np.random.default_rng(
                stable_seed(seed, case["case_id"], "shuffle")
            )
            perm = rng.permutation(len(candidates))
            values = [gf[n] for n in candidates]
            gf = {
                n: values[int(perm[i])]
                for i, n in enumerate(candidates)
            }

        finite_times = [
            v for v in case["times"].values()
            if np.isfinite(v)
        ]
        t_min = min(finite_times) if finite_times else 0
        t_max = max(finite_times) if finite_times else 0
        t_span = max(t_max - t_min, 1)

        for n in candidates:
            text = node_text(g.nodes[n])
            words = tokens(text)
            common = len(target_tokens & words)

            cosine = float(
                cosine_similarity(vec(target), vec(text))[0, 0]
            )

            t = case["times"][n]
            time_pos = (
                (t - t_min) / t_span
                if np.isfinite(t) else 0.5
            )

            text_features = [
                cosine,
                common / max(len(target_tokens | words), 1),
                common / max(len(words), 1),
                min(len(words), len(target_tokens))
                / max(max(len(words), len(target_tokens)), 1),
                np.log1p(len(words)),
                case["time_rank"][n],
                float(time_pos),
                np.log1p(len(candidates))
            ]

            values = text_features + gf[n]

            rows.append(values)
            metadata.append({
                "case_id": case["case_id"],
                "graph_id": case["graph_id"],
                "fact": case["fact"],
                "candidate": n,
                "label": int(n in case["gold"]),
                "gold_count": len(case["gold"]),
                "candidate_count": len(candidates)
            })

    return (
        pd.DataFrame(rows, columns=ALL_FEATURES).fillna(0),
        pd.DataFrame(metadata)
    )


def fit_model(X, meta, columns, seed):
    y = meta["label"].to_numpy(dtype=int)
    if len(set(y)) != 2:
        raise RuntimeError("Training labels need both classes.")

    model = ExtraTreesClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        max_features=0.85,
        class_weight="balanced_subsample",
        n_jobs=4,
        random_state=seed
    )
    model.fit(X[columns], y)
    return model


def predict(model, X, columns):
    return model.predict_proba(X[columns])[:, 1]


def case_predictions(meta, scores, method):
    df = meta.copy()
    df["score"] = scores

    records = []
    for case_id, part in df.groupby("case_id", sort=False):
        part = part.sort_values(
            ["score", "candidate"],
            ascending=[False, True]
        )

        k = int(part["gold_count"].iloc[0])
        top = part.head(k)
        gold = set(part.loc[part.label == 1, "candidate"])
        pred = set(top["candidate"])

        tp = len(gold & pred)
        exact = int(gold == pred)
        f1 = 2 * tp / max(len(gold) + len(pred), 1)

        ranked_labels = part["label"].to_numpy()
        first_positive = np.flatnonzero(ranked_labels == 1)
        rr = (
            1 / (int(first_positive[0]) + 1)
            if len(first_positive) else 0
        )

        sorted_scores = part["score"].to_numpy()
        margin = (
            float(sorted_scores[0] - sorted_scores[1])
            if len(sorted_scores) > 1 else 1
        )

        records.append({
            "case_id": case_id,
            "method": method,
            "exact": exact,
            "f1": f1,
            "recall": tp / max(len(gold), 1),
            "mrr": rr,
            "margin": margin,
            "gold_count": len(gold),
            "candidate_count": len(part)
        })

    return pd.DataFrame(records)


def summary(preds):
    return (
        preds.groupby(["stratum", "method"], dropna=False)
        .agg(
            cases=("exact", "size"),
            exact=("exact", "mean"),
            f1=("f1", "mean"),
            recall=("recall", "mean"),
            mrr=("mrr", "mean")
        )
        .reset_index()
    )


def bootstrap_delta(preds, a, b, stratum, seed, nboot=2000):
    sub = preds[preds.stratum == stratum]
    x = sub[sub.method == a].set_index("case_id")
    y = sub[sub.method == b].set_index("case_id")

    ids = sorted(set(x.index) & set(y.index))
    if not ids:
        return None

    d = (
        x.loc[ids, "exact"].to_numpy(dtype=float)
        - y.loc[ids, "exact"].to_numpy(dtype=float)
    )

    rng = np.random.default_rng(seed)
    samples = rng.choice(d, (nboot, len(d)), replace=True)
    means = samples.mean(axis=1)

    return {
        "stratum": stratum,
        "comparison": f"{a} - {b}",
        "cases": len(d),
        "delta_exact": float(d.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
        "positive_ci": bool(np.quantile(means, 0.025) > 0)
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-dir",
        default="results/mug_e7aabc/data"
    )
    ap.add_argument(
        "--out",
        default="results/mug_e7aj"
    )
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument(
        "--corruption",
        nargs="+",
        type=float,
        default=[0.25, 0.50, 0.75]
    )
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    source = load_source()
    directory = ROOT / args.data_dir

    splits = {
        name: extract_cases(
            load_split(source, directory, name), source
        )
        for name in ("train", "val", "test")
    }

    for name, cases in splits.items():
        if not cases:
            raise RuntimeError(f"No usable cases in {name}")

    ids = {
        name: set(c["graph_id"] for c in cases)
        for name, cases in splits.items()
    }
    for a, b in (
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ):
        assert not (ids[a] & ids[b]), (
            f"Graph-ID leakage: {a}/{b}"
        )

    vectorizer = fit_vectorizer(splits["train"])
    features = {}
    metas = {}

    for name in ("train", "val", "test"):
        features[name], metas[name] = make_rows(
            splits[name], vectorizer, seed=args.seed
        )
        print(
            f"[FEATURES] {name}: {len(metas[name])} rows",
            flush=True
        )

    temporal = fit_model(
        features["train"], metas["train"],
        TEXT_FEATURES, args.seed
    )
    graph_model = fit_model(
        features["train"], metas["train"],
        ALL_FEATURES, args.seed + 1
    )

    val_temp = case_predictions(
        metas["val"],
        predict(temporal, features["val"], TEXT_FEATURES),
        "Temporal"
    )

    # Choose strata on validation WITHOUT using gold labels
    # to determine the threshold.
    margin_threshold = float(val_temp["margin"].median())

    print(
        f"[VALIDATION] Temporal margin threshold="
        f"{margin_threshold:.6f}",
        flush=True
    )

    evaluations = []

    test_meta = metas["test"]
    test_X = features["test"]

    test_temporal = case_predictions(
        test_meta,
        predict(temporal, test_X, TEXT_FEATURES),
        "Temporal"
    )

    test_graph = case_predictions(
        test_meta,
        predict(graph_model, test_X, ALL_FEATURES),
        "Graph"
    )

    shuffled_X, shuffled_meta = make_rows(
        splits["test"], vectorizer,
        seed=args.seed, shuffle=True
    )

    assert shuffled_meta.equals(test_meta)

    test_shuffled = case_predictions(
        test_meta,
        predict(graph_model, shuffled_X, ALL_FEATURES),
        "Shuffled"
    )

    # Stratum is fixed using the non-graph model only.
    # These are observational difficulty strata, NOT
    # counterfactually verified graph necessity classes.
    strata = {}
    for row in test_temporal.itertuples():
        strata[row.case_id] = (
            "low_temporal_confidence"
            if row.margin <= margin_threshold
            else "high_temporal_confidence"
        )

    for frame in (
        test_temporal, test_graph, test_shuffled
    ):
        frame["stratum"] = frame.case_id.map(strata)
        evaluations.append(frame)

    for mode in ("drop", "rewire"):
        for rate in args.corruption:
            X_corrupt, meta_corrupt = make_rows(
                splits["test"], vectorizer,
                mode=mode,
                rate=rate,
                seed=args.seed
            )
            assert meta_corrupt.equals(test_meta)

            label = f"{mode}_{rate:.2f}"
            result = case_predictions(
                test_meta,
                predict(graph_model, X_corrupt, ALL_FEATURES),
                label
            )
            result["stratum"] = result.case_id.map(strata)
            evaluations.append(result)

            print(f"[CORRUPTION] {label} done", flush=True)

    result = pd.concat(evaluations, ignore_index=True)

    overall = result.copy()
    overall["stratum"] = "all"
    all_results = pd.concat(
        [result, overall], ignore_index=True
    )

    table = summary(all_results)

    comparisons = []
    methods = list(result.method.unique())

    for stratum in (
        "all",
        "low_temporal_confidence",
        "high_temporal_confidence"
    ):
        for method in methods:
            if method == "Temporal":
                continue
            r = bootstrap_delta(
                all_results, method, "Temporal",
                stratum, args.seed
            )
            if r is not None:
                comparisons.append(r)

        for method in methods:
            if method in ("Graph", "Temporal"):
                continue
            r = bootstrap_delta(
                all_results, "Graph", method,
                stratum, args.seed
            )
            if r is not None:
                comparisons.append(r)

    paired = pd.DataFrame(comparisons)

    importance = pd.DataFrame({
        "feature": ALL_FEATURES,
        "importance": graph_model.feature_importances_
    }).sort_values("importance", ascending=False)

    # Leakage audit: graph overlap, text overlap, coverage.
    train_text = set(
        c["target"] for c in splits["train"]
    )
    audits = []
    for name in ("val", "test"):
        cases = splits[name]
        audits.append({
            "split": name,
            "cases": len(cases),
            "target_exact_overlap_with_train": sum(
                c["target"] in train_text for c in cases
            ),
            "target_overlap_rate": np.mean([
                c["target"] in train_text for c in cases
            ]),
            "gold_within_candidate_count": sum(
                len(c["gold"]) for c in cases
            )
        })

    # Record graph-feature variation without using labels.
    variation = (
        features["test"]
        .groupby(test_meta["case_id"])
        [GRAPH_FEATURES]
        .std()
        .fillna(0)
        .mean(axis=1)
    )
    graph_variation_rate = float((variation > 0).mean())

    all_results.to_csv(
        out / "aj_case_predictions.csv", index=False
    )
    table.to_csv(
        out / "aj_summary.csv", index=False
    )
    paired.to_csv(
        out / "aj_paired_bootstrap.csv", index=False
    )
    importance.to_csv(
        out / "aj_feature_importance.csv", index=False
    )
    pd.DataFrame(audits).to_csv(
        out / "aj_leakage_audit.csv", index=False
    )

    config = {
        "seed": args.seed,
        "data_dir": str(directory),
        "margin_threshold": margin_threshold,
        "corruption_rates": args.corruption,
        "test_graph_feature_variation_rate":
            graph_variation_rate,
        "fact_conditioning": "oracle positive fact IDs",
        "top_k": "oracle gold cardinality",
        "strata": "temporal confidence only",
        "test_tuning": False,
        "causal_necessity_proven": False
    }

    (out / "aj_config.json").write_text(
        json.dumps(config, indent=2)
    )

    print("\n" + "=" * 88)
    print("E7-AJ | GRAPH-NECESSITY DIAGNOSTIC")
    print("=" * 88)

    print("\n=== OVERALL + TEMPORAL DIFFICULTY STRATA ===")
    print(table.to_string(index=False, float_format="%.5f"))

    print("\n=== PAIRED BOOTSTRAP ===")
    print(paired.to_string(index=False, float_format="%.5f"))

    print("\n=== FEATURE IMPORTANCE ===")
    print(importance.to_string(index=False, float_format="%.5f"))

    print("\n=== LEAKAGE AUDIT ===")
    print(pd.DataFrame(audits).to_string(index=False))

    print(
        f"\nGraph-feature variation rate: "
        f"{graph_variation_rate:.4f}"
    )

    print("\n=== INTERPRETATION ===")
    print(
        "This run measures incremental predictive signal "
        "and corruption sensitivity."
    )
    print(
        "Low temporal confidence is NOT proof that "
        "graph structure is causally necessary."
    )
    print(
        "The next step is controlled matched "
        "counterfactual graph pairs."
    )

    print(f"\n[DONE] {out}", flush=True)


if __name__ == "__main__":
    main()
