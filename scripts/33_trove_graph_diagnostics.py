#!/usr/bin/env python3
# ============================================================
# E7-I: Cardinality, Graph Quality, Difficulty, Leakage
# Reuses E7-G cache and E7-H trained checkpoints.
# No new model training. Selection tuning uses VAL only.
# ============================================================

import os
import re
import json
import random
import importlib.util
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SCRIPTS = ROOT / "scripts"
DATA = ROOT / "data/processed/trove_multi_en_aligned.json"
SPLIT = OUT / "trove_group_split.json"
CACHE = OUT / "trove_e7g_features.npz"

SEEDS = [11, 22, 33, 44, 55]
METHODS = [
    "independent_mlp",
    "parameter_matched_mlp",
    "real_graph_gnn",
    "shuffled_graph_gnn",
]
GRAPH_COMPARISONS = [
    ("real_graph_gnn", "independent_mlp"),
    ("real_graph_gnn", "parameter_matched_mlp"),
    ("real_graph_gnn", "shuffled_graph_gnn"),
]

NEAR_THRESHOLD = 0.90
BOOTSTRAPS = 1500
RNG_SEED = 20261108

torch.set_num_threads(min(4, os.cpu_count() or 1))
OUT.mkdir(parents=True, exist_ok=True)


def log(*args):
    print(*args, flush=True)


def norm(s):
    return " ".join(str(s).casefold().split())


def tokens(s):
    return set(re.findall(
        r"[a-z0-9]+(?:'[a-z0-9]+)?",
        norm(s)
    ))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(
        name, str(path)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Load original implementations to ensure exact architecture
# and candidate ordering. No main() is executed.
H = load_module(
    "e7h_original",
    SCRIPTS / "32_trove_graph_robustness.py"
)
G = load_module(
    "e7g_original",
    SCRIPTS / "31_trove_graph_ablation.py"
)


def load_data():
    groups = H.load_groups()
    features = H.load_features(groups)

    log("\n========== RECONSTRUCT CANDIDATE IDS ==========")
    entries = G.shortlist(groups)

    for split in ("train", "val", "test"):
        assert len(entries[split]) == len(groups[split])

        for i, (entry, case) in enumerate(
            zip(entries[split], groups[split])
        ):
            if entry["case_id"] != case["case_id"]:
                raise RuntimeError("Case ordering mismatch")

            labels = np.asarray([
                int(cid in case["global_gold"])
                for cid in entry["ids"]
            ])

            observed = features[split]["y"][
                i, :len(labels)
            ].astype(int)

            if not np.array_equal(labels, observed):
                raise RuntimeError(
                    f"Candidate/feature mismatch: "
                    f"{split}/{case['case_id']}"
                )

            if len(entry["ids"]) != int(
                features[split]["mask"][i].sum()
            ):
                raise RuntimeError("Candidate count mismatch")

    log("[OK] All candidate IDs and cached labels aligned.")
    return groups, features, entries


# ============================================================
# LEAKAGE: CASE-LEVEL, TRAIN-REFERENCED
# ============================================================

def near_match_scores(reference, queries, label):
    ref = sorted(set(reference))
    que = list(queries)

    if not ref or not que:
        return np.zeros(len(que), dtype=float)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_features=60000,
        dtype=np.float32,
    )

    X = vectorizer.fit_transform(ref + que)
    A = X[:len(ref)]
    B = X[len(ref):]

    maximum = np.zeros(len(que), dtype=np.float32)

    for start in range(0, len(que), 128):
        block = B[start:start+128] @ A.T
        for j in range(block.shape[0]):
            row = block.getrow(j)
            maximum[start+j] = (
                float(row.data.max()) if row.nnz else 0.0
            )

    log(
        f"[NEAR] {label}: "
        f">={NEAR_THRESHOLD} "
        f"{int((maximum >= NEAR_THRESHOLD).sum())}"
        f"/{len(maximum)}"
    )
    return maximum


def leakage_flags(groups):
    train = groups["train"]
    test = groups["test"]

    train_targets = {
        norm(c["target_text"]) for c in train
    }
    train_gold = {
        norm(c["global_candidates"][sid])
        for c in train
        for sid in c["global_gold"]
    }
    train_all = {
        norm(t)
        for c in train
        for t in c["global_candidates"].values()
    }

    test_target_texts = [
        norm(c["target_text"]) for c in test
    ]

    test_gold_lists = [
        [
            norm(c["global_candidates"][sid])
            for sid in c["global_gold"]
        ]
        for c in test
    ]

    flat_gold = [
        t for group in test_gold_lists for t in group
    ]

    target_sim = near_match_scores(
        train_targets,
        test_target_texts,
        "test targets vs train targets",
    )

    gold_sim_flat = near_match_scores(
        train_gold,
        flat_gold,
        "test gold sources vs train gold sources",
    )

    gold_sim_by_case = []
    cursor = 0

    for source_list in test_gold_lists:
        n = len(source_list)
        values = gold_sim_flat[cursor:cursor+n]
        gold_sim_by_case.append(
            float(values.max()) if n else 0.0
        )
        cursor += n

    rows = []

    for i, case in enumerate(test):
        target = test_target_texts[i]
        gold_texts = test_gold_lists[i]
        all_texts = [
            norm(t)
            for t in case["global_candidates"].values()
        ]

        target_exact = target in train_targets
        gold_exact = any(
            t in train_gold for t in gold_texts
        )
        candidate_exact = any(
            t in train_all for t in all_texts
        )

        target_near = target_sim[i] >= NEAR_THRESHOLD
        gold_near = (
            gold_sim_by_case[i] >= NEAR_THRESHOLD
        )

        # Clean here means no near-duplicate target or
        # gold-source text with TRAIN under this audit.
        # It does NOT prove absence of all leakage.
        clean = not (target_near or gold_near)

        rows.append({
            "case_id": case["case_id"],
            "document_id": str(case["document_id"]),
            "target_exact_train": int(target_exact),
            "gold_source_exact_train": int(gold_exact),
            "any_candidate_exact_train": int(candidate_exact),
            "target_max_similarity": float(target_sim[i]),
            "gold_max_similarity": gold_sim_by_case[i],
            "target_near_train": int(target_near),
            "gold_near_train": int(gold_near),
            "clean_primary": int(clean),
            "clean_strict_candidate": int(
                clean and not candidate_exact
            ),
        })

    df = pd.DataFrame(rows)
    df.to_csv(
        OUT / "trove_e7i_leakage_case_flags.csv",
        index=False,
    )

    log("\n========== CASE-LEVEL LEAKAGE ==========")
    for col in [
        "target_exact_train",
        "gold_source_exact_train",
        "any_candidate_exact_train",
        "target_near_train",
        "gold_near_train",
        "clean_primary",
        "clean_strict_candidate",
    ]:
        log(f"{col}: {int(df[col].sum())}/{len(df)}")

    return df


# ============================================================
# SOURCE GRAPH QUALITY
# ============================================================

def graph_quality(groups, features, entries):
    rows = []
    pair_rows = []

    for split in ["val", "test"]:
        data = features[split]

        for i, case in enumerate(groups[split]):
            entry = entries[split][i]
            ids = entry["ids"]
            texts = entry["texts"]
            n = len(ids)

            s = data["s"][i, :n]
            adj = data["adj"][i, :n, :n]
            gold = set(case["global_gold"])

            graph_pairs = []
            all_pairs = []

            source_tokens = [tokens(t) for t in texts]

            for a in range(n):
                for b in range(a+1, n):
                    ta = source_tokens[a]
                    tb = source_tokens[b]
                    union = ta | tb

                    jaccard = (
                        len(ta & tb) / len(union)
                        if union else 0.0
                    )

                    cosine = float(
                        np.dot(s[a], s[b])
                    )

                    both_gold = int(
                        ids[a] in gold and ids[b] in gold
                    )

                    one_gold = int(
                        (ids[a] in gold) != (ids[b] in gold)
                    )

                    connected = bool(
                        adj[a, b] > 0 or adj[b, a] > 0
                    )

                    pair = {
                        "cosine": cosine,
                        "jaccard": jaccard,
                        "both_gold": both_gold,
                        "one_gold": one_gold,
                        "connected": int(connected),
                    }

                    all_pairs.append(pair)

                    if connected:
                        graph_pairs.append(pair)

            def mean(pairs, key):
                return (
                    float(np.mean([p[key] for p in pairs]))
                    if pairs else np.nan
                )

            def number(pairs, key):
                return int(sum(p[key] for p in pairs))

            graph_gold_pairs = number(
                graph_pairs, "both_gold"
            )
            total_gold_pairs = number(
                all_pairs, "both_gold"
            )

            positive_positions = [
                j for j, cid in enumerate(ids)
                if cid in gold
            ]

            # Average similarity among gold candidates.
            gold_cosines = [
                float(np.dot(s[a], s[b]))
                for a_idx, a in enumerate(positive_positions)
                for b in positive_positions[a_idx+1:]
            ]

            # These are proxies, not entailment/NLI labels.
            rows.append({
                "split": split,
                "case_id": case["case_id"],
                "document_id": str(case["document_id"]),
                "gold_count": len(gold),
                "reachable_gold": len(positive_positions),
                "candidate_count": n,
                "graph_edges": len(graph_pairs),
                "all_candidate_pairs": len(all_pairs),
                "graph_density": (
                    len(graph_pairs) / len(all_pairs)
                    if all_pairs else np.nan
                ),
                "edge_mean_cosine": mean(
                    graph_pairs, "cosine"
                ),
                "all_mean_cosine": mean(
                    all_pairs, "cosine"
                ),
                "edge_mean_token_jaccard": mean(
                    graph_pairs, "jaccard"
                ),
                "all_mean_token_jaccard": mean(
                    all_pairs, "jaccard"
                ),
                "edge_both_gold_rate": mean(
                    graph_pairs, "both_gold"
                ),
                "all_both_gold_rate": mean(
                    all_pairs, "both_gold"
                ),
                "gold_pair_connected_count": graph_gold_pairs,
                "gold_pair_total": total_gold_pairs,
                "gold_pair_recall": (
                    graph_gold_pairs / total_gold_pairs
                    if total_gold_pairs else np.nan
                ),
                "gold_mean_cosine": (
                    float(np.mean(gold_cosines))
                    if gold_cosines else np.nan
                ),
            })

            if split == "test":
                pair_rows.extend([
                    {
                        "case_id": case["case_id"],
                        "connected": p["connected"],
                        "both_gold": p["both_gold"],
                        "one_gold": p["one_gold"],
                        "cosine": p["cosine"],
                        "jaccard": p["jaccard"],
                    }
                    for p in all_pairs
                ])

    quality = pd.DataFrame(rows)

    quality.to_csv(
        OUT / "trove_e7i_graph_quality.csv",
        index=False,
    )

    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(
        OUT / "trove_e7i_graph_pairs_test.csv",
        index=False,
    )

    log("\n========== GRAPH NEIGHBORHOOD QUALITY ==========")

    test = quality[quality["split"] == "test"]

    for col in [
        "graph_density",
        "edge_mean_cosine",
        "all_mean_cosine",
        "edge_mean_token_jaccard",
        "all_mean_token_jaccard",
        "edge_both_gold_rate",
        "all_both_gold_rate",
        "gold_pair_recall",
    ]:
        log(f"{col}: {test[col].mean():.5f}")

    # Pooled counts are reported separately from
    # macro averages above.
    connected = pairs[pairs["connected"] == 1]

    log(
        "Graph-connected candidate pairs:",
        len(connected)
    )
    log(
        "All candidate pairs:",
        len(pairs)
    )
    log(
        "Gold-gold connected:",
        int(connected["both_gold"].sum()),
        "/",
        int(pairs["both_gold"].sum())
    )

    return quality


# ============================================================
# LOAD ALL 20 TRAINED MODELS
# ============================================================

def load_predictions(groups, features):
    all_predictions = {}
    records = []

    for seed in SEEDS:
        shuffled = H.make_shuffled_graphs(
            features, seed
        )

        for method in METHODS:
            path = OUT / (
                f"trove_e7h_{method}_seed{seed}.pt"
            )

            if not path.exists():
                raise FileNotFoundError(path)

            try:
                checkpoint = torch.load(
                    path,
                    map_location="cpu",
                    weights_only=True,
                )
            except TypeError:
                checkpoint = torch.load(
                    path,
                    map_location="cpu",
                )

            if (
                checkpoint["method"] != method
                or int(checkpoint["seed"]) != seed
            ):
                raise RuntimeError(
                    f"Wrong checkpoint metadata: {path}"
                )

            d = features["train"]["s"].shape[-1]

            model = H.EdgePredictor(method, d)
            model.load_state_dict(
                checkpoint["state_dict"],
                strict=True
            )

            source = (
                shuffled if method == "shuffled_graph_gnn"
                else features
            )

            val_scores = H.predict(
                model, source["val"]
            )
            test_scores = H.predict(
                model, source["test"]
            )

            all_predictions[(method, seed)] = {
                "val": val_scores,
                "test": test_scores,
                "data": source,
            }

            records.append({
                "method": method,
                "seed": seed,
                "val_AP_checkpoint": float(
                    checkpoint["val_ap"]
                ),
                "test_AP_top30": float(
                    H.average_precision_score(
                        source["test"]["y"][
                            source["test"]["mask"]
                        ],
                        test_scores[
                            source["test"]["mask"]
                        ],
                    )
                ),
            })

            log(
                f"[INFERENCE] {method} seed={seed} done"
            )

            del model

    pd.DataFrame(records).to_csv(
        OUT / "trove_e7i_inference_audit.csv",
        index=False,
    )

    # Verify checkpoint reconstruction against E7-H.
    original = pd.read_csv(
        OUT / "trove_e7h_seed_results.csv"
    )

    for row in records:
        expected = original[
            (original["method"] == row["method"])
            & (original["seed"] == row["seed"])
        ]

        if len(expected) != 1:
            raise RuntimeError("Missing E7-H result")

        difference = abs(
            row["test_AP_top30"]
            - float(expected.iloc[0]["AP_top30"])
        )

        if difference > 1e-5:
            raise RuntimeError(
                f"Model reconstruction mismatch: {row}"
            )

    log("[OK] All 20 test AP scores match E7-H.")
    return all_predictions


# ============================================================
# CARDINALITY SELECTION: VALIDATION ONLY
# ============================================================

def select_mask(scores, mask, config):
    method = config["strategy"]
    threshold = config.get("threshold", 0.5)
    cap = int(config.get("cap", 5))

    output = np.zeros_like(mask, dtype=bool)

    for i in range(len(scores)):
        valid = np.where(mask[i])[0]
        ranked = sorted(
            valid,
            key=lambda j: (-float(scores[i, j]), j)
        )

        if not ranked:
            continue

        top = float(scores[i, ranked[0]])

        if method == "threshold":
            chosen = [
                j for j in ranked
                if scores[i, j] >= threshold
            ][:cap]

        elif method == "relative":
            ratio = config["ratio"]
            chosen = [
                j for j in ranked
                if (
                    scores[i, j] >= threshold
                    and scores[i, j] >= ratio * top
                )
            ][:cap]

        elif method == "gap":
            gap = config["gap"]
            chosen = []

            if top >= threshold:
                chosen.append(ranked[0])

                for previous, current in zip(
                    ranked[:-1], ranked[1:]
                ):
                    if len(chosen) >= cap:
                        break
                    if scores[i, current] < threshold:
                        break
                    if (
                        float(scores[i, previous])
                        - float(scores[i, current])
                    ) > gap:
                        break
                    chosen.append(current)

        elif method == "fixed_topk":
            if top >= threshold:
                chosen = ranked[:cap]
            else:
                chosen = []
        else:
            raise ValueError(method)

        output[i, chosen] = True

    return output


def score_selection(scores, data, cases, config):
    predicted = select_mask(
        scores, data["mask"], config
    )
    y = data["y"].astype(bool)

    tp = np.sum(predicted & y, axis=1)
    fp = np.sum(predicted & ~y, axis=1)
    gold_count = np.asarray([
        len(c["global_gold"]) for c in cases
    ])

    fn = gold_count - tp
    exact = (fp == 0) & (fn == 0)
    nonempty = gold_count > 0

    TP = int(tp.sum())
    FP = int(fp.sum())
    FN = int(fn.sum())

    return {
        "precision": TP / max(1, TP+FP),
        "recall": TP / max(1, TP+FN),
        "edge_f1": 2*TP / max(1, 2*TP+FP+FN),
        "set_exact": float(exact.mean()),
        "set_exact_nonempty": (
            float(exact[nonempty].mean())
            if nonempty.any() else 0.0
        ),
        "tp": TP,
        "fp": FP,
        "fn": FN,
    }, predicted


def tune_strategy(
    scores, data, cases, strategy
):
    valid_scores = scores[data["mask"]]

    thresholds = np.unique(
        np.quantile(
            valid_scores,
            np.linspace(0.40, 0.999, 35)
        )
    )

    best = None

    if strategy == "threshold":
        configs = [
            {
                "strategy": strategy,
                "threshold": float(t),
                "cap": k,
            }
            for t in thresholds
            for k in range(1, 6)
        ]

    elif strategy == "fixed_topk":
        configs = [
            {
                "strategy": strategy,
                "threshold": float(t),
                "cap": k,
            }
            for t in thresholds
            for k in range(1, 6)
        ]

    elif strategy == "relative":
        configs = [
            {
                "strategy": strategy,
                "threshold": float(t),
                "cap": k,
                "ratio": r,
            }
            for t in thresholds
            for k in range(1, 6)
            for r in (0.65, 0.80, 0.90, 0.97)
        ]

    elif strategy == "gap":
        configs = [
            {
                "strategy": strategy,
                "threshold": float(t),
                "cap": k,
                "gap": gap,
            }
            for t in thresholds
            for k in range(1, 6)
            for gap in (0.02, 0.05, 0.10, 0.20)
        ]

    else:
        raise ValueError(strategy)

    for config in configs:
        stats, _ = score_selection(
            scores, data, cases, config
        )

        objective = (
            stats["set_exact_nonempty"],
            stats["edge_f1"],
            -config["cap"],
        )

        if best is None or objective > best[0]:
            best = (objective, config, stats)

    return best[1], best[2]


def run_cardinality(groups, features, predictions):
    log("\n========== CARDINALITY CALIBRATION ==========")

    old = pd.read_csv(
        OUT / "trove_e7h_seed_results.csv"
    )

    results = []
    cases_rows = []
    selected_configs = []

    for method in METHODS:
        for seed in SEEDS:
            info = predictions[(method, seed)]
            val_scores = info["val"]
            test_scores = info["test"]

            val_data = info["data"]["val"]
            test_data = info["data"]["test"]

            reference = old[
                (old["method"] == method)
                & (old["seed"] == seed)
            ].iloc[0]

            configs = {
                "original_e7h": {
                    "strategy": "threshold",
                    "threshold": float(
                        reference["threshold"]
                    ),
                    "cap": int(
                        reference["max_parents"]
                    ),
                }
            }

            for strategy in [
                "threshold",
                "fixed_topk",
                "relative",
                "gap",
            ]:
                config, val_stats = tune_strategy(
                    val_scores,
                    val_data,
                    groups["val"],
                    strategy,
                )

                configs[strategy] = config

                selected_configs.append({
                    "method": method,
                    "seed": seed,
                    "strategy": strategy,
                    "config": json.dumps(config),
                    "val_nonempty_exact": (
                        val_stats["set_exact_nonempty"]
                    ),
                    "val_edge_f1": val_stats["edge_f1"],
                })

            for strategy, config in configs.items():
                stats, picked = score_selection(
                    test_scores,
                    test_data,
                    groups["test"],
                    config,
                )

                results.append({
                    "method": method,
                    "seed": seed,
                    "strategy": strategy,
                    **stats,
                })

                for i, case in enumerate(
                    groups["test"]
                ):
                    gold_n = len(case["global_gold"])
                    pred_n = int(picked[i].sum())

                    y = test_data["y"][i].astype(bool)

                    tp = int(
                        (picked[i] & y).sum()
                    )
                    fp = pred_n - tp
                    fn = gold_n - tp

                    cases_rows.append({
                        "method": method,
                        "seed": seed,
                        "strategy": strategy,
                        "case_id": case["case_id"],
                        "document_id": str(
                            case["document_id"]
                        ),
                        "gold_count": gold_n,
                        "predicted_count": pred_n,
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "exact": int(
                            fp == 0 and fn == 0
                        ),
                    })

            log(
                f"[CARDINALITY] {method} "
                f"seed={seed} complete"
            )

    result = pd.DataFrame(results)
    detail = pd.DataFrame(cases_rows)
    cfg = pd.DataFrame(selected_configs)

    result.to_csv(
        OUT / "trove_e7i_cardinality_results.csv",
        index=False
    )

    detail.to_csv(
        OUT / "trove_e7i_case_predictions.csv",
        index=False
    )

    cfg.to_csv(
        OUT / "trove_e7i_val_selection.csv",
        index=False
    )

    summary = (
        result.groupby(["method", "strategy"], as_index=False)
        [["edge_f1", "set_exact", "set_exact_nonempty"]]
        .agg(["mean", "std"])
    )

    summary.to_csv(
        OUT / "trove_e7i_cardinality_summary.csv"
    )

    log("\n========== CARDINALITY RESULTS ==========")
    log(
        result.groupby(
            ["method", "strategy"]
        )[["edge_f1", "set_exact_nonempty"]]
        .mean()
        .round(4)
        .to_string()
    )

    return detail


# ============================================================
# DIFFICULTY-BASED ANALYSIS
# ============================================================

def create_difficulty(groups, quality, leakage):
    q = quality[quality["split"] == "test"].copy()

    q = q.merge(
        leakage[
            [
                "case_id",
                "clean_primary",
                "clean_strict_candidate",
                "target_exact_train",
                "gold_source_exact_train",
            ]
        ],
        on="case_id",
        validate="one_to_one",
    )

    relation_rows = []

    for case in groups["test"]:
        relations = set(
            case["global_gold"].values()
        )

        relation_rows.append({
            "case_id": case["case_id"],
            "has_inference": int(
                "Inference" in relations
            ),
            "has_compression": int(
                "Compression" in relations
            ),
            "has_quotation": int(
                "Quotation" in relations
            ),
            "has_negation": int(
                "Negation" in relations
            ),
        })

    q = q.merge(
        pd.DataFrame(relation_rows),
        on="case_id",
        validate="one_to_one",
    )

    def count_group(n):
        if n == 0:
            return "0"
        if n == 1:
            return "1"
        if n == 2:
            return "2"
        if n == 3:
            return "3"
        return "4+"

    q["gold_count_bucket"] = (
        q["gold_count"].map(count_group)
    )

    valid = q["gold_mean_cosine"].dropna()

    if len(valid):
        cutoff = float(valid.median())
    else:
        cutoff = 0.5

    q["gold_similarity_bucket"] = q[
        "gold_mean_cosine"
    ].map(
        lambda x: (
            "not_multi_retrieved"
            if pd.isna(x)
            else (
                "high_similarity"
                if x >= cutoff else "low_similarity"
            )
        )
    )

    # For interpretation: cutoff is descriptive,
    # not used to tune or select the model.
    log(
        "[DIFFICULTY] Gold pair cosine median:",
        cutoff
    )

    q.to_csv(
        OUT / "trove_e7i_case_difficulty.csv",
        index=False
    )

    return q


def per_bucket_metrics(df, column):
    output = []

    for (method, seed, strategy, bucket), g in (
        df.groupby(
            ["method", "seed", "strategy", column],
            dropna=False,
        )
    ):
        TP = g["tp"].sum()
        FP = g["fp"].sum()
        FN = g["fn"].sum()

        output.append({
            "method": method,
            "seed": seed,
            "strategy": strategy,
            "bucket_type": column,
            "bucket": str(bucket),
            "cases": len(g),
            "edge_f1": (
                2*TP / (2*TP+FP+FN)
                if (2*TP+FP+FN) else 0.0
            ),
            "set_exact": g["exact"].mean(),
            "mean_gold_parents": g["gold_count"].mean(),
            "mean_predicted_parents": (
                g["predicted_count"].mean()
            ),
        })

    return pd.DataFrame(output)


def difficulty_analysis(detail, difficulty):
    # Avoid duplicate gold_count columns during merge.
    # Both tables contain the same ground-truth count.
    data = detail.merge(
        difficulty.drop(columns=["gold_count"]),
        on=["case_id", "document_id"],
        validate="many_to_one",
    )

    columns = [
        "gold_count_bucket",
        "gold_similarity_bucket",
        "has_inference",
        "has_compression",
        "has_quotation",
        "has_negation",
        "clean_primary",
        "clean_strict_candidate",
    ]

    results = pd.concat(
        [per_bucket_metrics(data, col) for col in columns],
        ignore_index=True
    )

    results.to_csv(
        OUT / "trove_e7i_difficulty_by_seed.csv",
        index=False
    )

    aggregated = (
        results.groupby(
            [
                "method",
                "strategy",
                "bucket_type",
                "bucket",
            ],
            as_index=False
        )
        .agg(
            mean_edge_f1=("edge_f1", "mean"),
            mean_set_exact=("set_exact", "mean"),
            mean_cases=("cases", "mean"),
            mean_gold_parents=(
                "mean_gold_parents", "mean"
            ),
            mean_predicted_parents=(
                "mean_predicted_parents", "mean"
            ),
        )
    )

    aggregated.to_csv(
        OUT / "trove_e7i_difficulty_summary.csv",
        index=False
    )

    # Gold/predicted cardinality confusion matrix,
    # pooled across 5 seeds, separately by method.
    d = data.copy()

    def count_bucket(x):
        n = int(x)
        return str(n) if n < 4 else "4+"

    d["gold_bucket"] = d["gold_count"].map(
        count_bucket
    )
    d["pred_bucket"] = d["predicted_count"].map(
        count_bucket
    )

    confusion = (
        d.groupby(
            [
                "method",
                "strategy",
                "gold_bucket",
                "pred_bucket",
            ],
            as_index=False
        )
        .size()
        .rename(columns={"size": "count"})
    )

    confusion.to_csv(
        OUT / "trove_e7i_cardinality_confusion.csv",
        index=False
    )

    log("\n========== GOLD CARDINALITY DISTRIBUTION ==========")
    log(
        difficulty["gold_count_bucket"]
        .value_counts()
        .to_string()
    )

    return data


# ============================================================
# CLEAN TEST PAIRED BOOTSTRAP
# ============================================================

def aggregate_metric(g):
    TP = float(g["tp"].sum())
    FP = float(g["fp"].sum())
    FN = float(g["fn"].sum())
    f1 = 2*TP/max(1, 2*TP+FP+FN)

    nonempty = g[g["gold_count"] > 0]

    return {
        "edge_f1": f1,
        "set_exact": float(g["exact"].mean()),
        "set_exact_nonempty": (
            float(nonempty["exact"].mean())
            if len(nonempty) else 0.0
        ),
    }


def bootstrap_comparisons(data):
    log("\n========== CLEAN TEST COMPARISONS ==========")

    rng = np.random.default_rng(RNG_SEED)
    output = []
    subset_stats = []

    # Clean subset definitions fixed before comparison.
    subset_filters = {
        "all_test": np.ones(len(data), dtype=bool),
        "clean_primary": (
            data["clean_primary"] == 1
        ).to_numpy(),
        "clean_strict_candidate": (
            data["clean_strict_candidate"] == 1
        ).to_numpy(),
    }

    for subset_name, flags in subset_filters.items():
        sub = data.loc[flags].copy()

        for strategy in [
            "original_e7h",
            "threshold",
            "fixed_topk",
            "relative",
            "gap",
        ]:
            sub_strategy = sub[
                sub["strategy"] == strategy
            ]

            if sub_strategy.empty:
                continue

            for method in METHODS:
                method_data = sub_strategy[
                    sub_strategy["method"] == method
                ]

                scores = [
                    aggregate_metric(
                        method_data[
                            method_data["seed"] == seed
                        ]
                    )
                    for seed in SEEDS
                ]

                subset_stats.append({
                    "subset": subset_name,
                    "strategy": strategy,
                    "method": method,
                    "cases": int(
                        method_data["case_id"].nunique()
                    ),
                    "documents": int(
                        method_data["document_id"].nunique()
                    ),
                    **{
                        metric: float(np.mean([
                            x[metric] for x in scores
                        ]))
                        for metric in [
                            "edge_f1",
                            "set_exact",
                            "set_exact_nonempty",
                        ]
                    },
                })

            if strategy != "original_e7h":
                continue

            for first, second in GRAPH_COMPARISONS:
                by_method_seed = {}

                first_frame = sub_strategy[
                    sub_strategy["method"] == first
                ]
                docs = sorted(
                    first_frame["document_id"].unique()
                )

                if not docs:
                    continue

                for method in [first, second]:
                    for seed in SEEDS:
                        frame = sub_strategy[
                            (sub_strategy["method"] == method)
                            & (sub_strategy["seed"] == seed)
                        ]
                        by_method_seed[(method, seed)] = {
                            doc: frame[
                                frame["document_id"] == doc
                            ]
                            for doc in docs
                        }

                samples = [docs] + [
                    list(
                        rng.choice(
                            docs, size=len(docs),
                            replace=True
                        )
                    )
                    for _ in range(BOOTSTRAPS)
                ]

                differences = defaultdict(list)

                for sampled_docs in samples:
                    mean_metrics = {}

                    for method in [first, second]:
                        seed_metrics = []

                        for seed in SEEDS:
                            frame = pd.concat(
                                [
                                    by_method_seed[
                                        (method, seed)
                                    ][doc]
                                    for doc in sampled_docs
                                ],
                                ignore_index=True
                            )
                            seed_metrics.append(
                                aggregate_metric(frame)
                            )

                        mean_metrics[method] = {
                            k: float(np.mean([
                                m[k] for m in seed_metrics
                            ]))
                            for k in [
                                "edge_f1",
                                "set_exact",
                                "set_exact_nonempty",
                            ]
                        }

                    for metric in [
                        "edge_f1",
                        "set_exact",
                        "set_exact_nonempty",
                    ]:
                        differences[metric].append(
                            mean_metrics[first][metric]
                            - mean_metrics[second][metric]
                        )

                for metric, values in differences.items():
                    values = np.asarray(values)
                    low, high = np.quantile(
                        values[1:],
                        [0.025, 0.975]
                    )

                    output.append({
                        "subset": subset_name,
                        "model_a": first,
                        "model_b": second,
                        "metric": metric,
                        "delta": float(values[0]),
                        "ci95_low": float(low),
                        "ci95_high": float(high),
                        "ci_excludes_zero": bool(
                            low > 0 or high < 0
                        ),
                        "documents": len(docs),
                        "bootstrap_reps": BOOTSTRAPS,
                    })

                log(
                    f"[BOOTSTRAP] {subset_name}: "
                    f"{first} vs {second}"
                )

    summary = pd.DataFrame(subset_stats)
    comparison = pd.DataFrame(output)

    summary.to_csv(
        OUT / "trove_e7i_clean_subset_summary.csv",
        index=False
    )
    comparison.to_csv(
        OUT / "trove_e7i_clean_bootstrap.csv",
        index=False
    )

    return summary, comparison


# ============================================================
# MAIN
# ============================================================

def main():
    for path in [
        DATA, SPLIT, CACHE,
        SCRIPTS / "31_trove_graph_ablation.py",
        SCRIPTS / "32_trove_graph_robustness.py",
        OUT / "trove_e7h_seed_results.csv",
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    log("=============================================")
    log("E7-I GRAPH UTILITY DIAGNOSTICS")
    log("=============================================")

    groups, features, entries = load_data()

    leakage = leakage_flags(groups)

    quality = graph_quality(
        groups, features, entries
    )

    predictions = load_predictions(
        groups, features
    )

    detail = run_cardinality(
        groups, features, predictions
    )

    difficulty = create_difficulty(
        groups, quality, leakage
    )

    merged = difficulty_analysis(
        detail, difficulty
    )

    summary, comparison = bootstrap_comparisons(
        merged
    )

    log("\n========== CLEAN SUBSET MODEL RESULTS ==========")

    log(
        summary[
            (summary["strategy"] == "original_e7h")
            & (summary["subset"].isin([
                "all_test", "clean_primary"
            ]))
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    log("\n========== CLEAN SUBSET GRAPH CI ==========")

    log(
        comparison[
            comparison["metric"] == "set_exact_nonempty"
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    log("\n========== RESULTS ==========")

    for filename in [
        "trove_e7i_leakage_case_flags.csv",
        "trove_e7i_graph_quality.csv",
        "trove_e7i_graph_pairs_test.csv",
        "trove_e7i_inference_audit.csv",
        "trove_e7i_val_selection.csv",
        "trove_e7i_cardinality_results.csv",
        "trove_e7i_cardinality_summary.csv",
        "trove_e7i_case_predictions.csv",
        "trove_e7i_case_difficulty.csv",
        "trove_e7i_difficulty_summary.csv",
        "trove_e7i_cardinality_confusion.csv",
        "trove_e7i_clean_subset_summary.csv",
        "trove_e7i_clean_bootstrap.csv",
    ]:
        log(str(OUT / filename))

    log("\n[DONE] E7-I completed successfully")


if __name__ == "__main__":
    main()
