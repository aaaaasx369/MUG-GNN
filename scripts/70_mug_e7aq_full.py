#!/usr/bin/env python3
"""
E7-AQ: Four-module MUG-GNN prototype.

M1: Learned numerical semantic support.
M2: Learned candidate-edge probabilities.
M3: Directed GraphSAGE origin localization.
M4: Validation-calibrated selective prediction.

Uses existing E7-AP functions and V7.1 dataset.
"""

import argparse
import csv
import importlib.util
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]


def load_ap():
    path = ROOT / "scripts/69_mug_e7ap_learned_reasoning.py"
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("mug_ap", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def visible(x):
    """Strict input allowlist to prevent hidden-graph leakage."""
    return {
        "case_id": x["case_id"],
        "nodes": x["nodes"],
        "target": x["target"],
        "observed_edges": x["observed_edges"],
    }


def claim(ap, text):
    return ap.parse_claim(text)


def ordered(nodes):
    return sorted(
        nodes,
        key=lambda n: (nodes[n]["time"], n)
    )


def parent_map(edges):
    incoming = defaultdict(list)
    for a, b in edges:
        incoming[b].append(a)
    return incoming


# ======================================================
# M1 — SEMANTIC SUPPORT
# ======================================================

def support_features(ap, nodes, child, parents, support):
    kind, value = claim(ap, nodes[child]["text"])

    parsed = [
        (p, *claim(ap, nodes[p]["text"]))
        for p in parents
    ]

    units = [v for _, k, v in parsed if k == "units"]
    prices = [v for _, k, v in parsed if k == "price"]

    revenue_parents = [
        p for p, k, v in parsed
        if k == "revenue" and v == value
    ]

    products = [
        u * p for u in units for p in prices
    ]

    exact_joint = any(v == value for v in products)

    supported_copy = max(
        [support.get(p, 0.0) for p in revenue_parents],
        default=0.0
    )

    unsupported_copy = max(
        [1 - support.get(p, 0.0) for p in revenue_parents],
        default=0.0
    )

    return np.array([
        float(kind == "revenue"),
        min(len(parents), 8) / 8,
        min(len(units), 4) / 4,
        min(len(prices), 4) / 4,
        min(len(revenue_parents), 4) / 4,
        float(exact_joint),
        float(bool(products)),
        min(
            [abs(v - value) / max(value, 1)
             for v in products],
            default=2.0
        ),
        supported_copy,
        unsupported_copy,
        np.log1p(value) / 10,
    ], dtype=np.float32)


def symbolic_support(ap, nodes, edges):
    """Training/evaluation oracle; not used as model input."""
    incoming = parent_map(edges)
    state = {}

    for n in ordered(nodes):
        kind, value = claim(ap, nodes[n]["text"])

        if kind != "revenue":
            state[n] = 0.0
            continue

        parsed = [
            (p, *claim(ap, nodes[p]["text"]))
            for p in incoming[n]
        ]

        units = [v for _, k, v in parsed if k == "units"]
        prices = [v for _, k, v in parsed if k == "price"]

        joint = any(
            u * p == value
            for u in units for p in prices
        )

        same = [
            p for p, k, v in parsed
            if k == "revenue" and v == value
        ]

        supported = any(state[p] >= 0.5 for p in same)
        unsupported = any(state[p] < 0.5 for p in same)

        state[n] = float(
            (joint or supported) and not unsupported
        )

    return state


def train_support(ap, train, seed):
    X, Y = [], []
    seen = set()

    for x, y in train:
        if y["condition"] not in (
            "informative", "uninformative"
        ):
            continue

        key = (y["family"], y["condition"], y["side"])
        if key in seen:
            continue
        seen.add(key)

        nodes = x["nodes"]
        edges = y["true_edges"]
        incoming = parent_map(edges)

        state = symbolic_support(ap, nodes, edges)

        for n in ordered(nodes):
            if claim(ap, nodes[n]["text"])[0] != "revenue":
                continue

            X.append(support_features(
                ap, nodes, n, incoming[n], state
            ))
            Y.append(int(state[n] >= 0.5))

            # Perturb parent sets to learn sensitivity
            # to missing joint-support evidence.
            if len(incoming[n]) > 1:
                for parent in incoming[n][:2]:
                    reduced = [
                        e for e in edges
                        if tuple(e) != (parent, n)
                    ]
                    state2 = symbolic_support(
                        ap, nodes, reduced
                    )
                    remaining = [
                        p for p in incoming[n]
                        if p != parent
                    ]
                    X.append(support_features(
                        ap, nodes, n, remaining, state2
                    ))
                    Y.append(int(state2[n] >= 0.5))

    if len(set(Y)) != 2:
        raise RuntimeError("M1 has only one label class")

    clf = ExtraTreesClassifier(
        n_estimators=180,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=seed,
        n_jobs=4
    )
    clf.fit(np.asarray(X), Y)
    return clf, len(Y)


def predict_support(ap, model, nodes, edges):
    incoming = parent_map(edges)
    state = {}

    for n in ordered(nodes):
        if claim(ap, nodes[n]["text"])[0] != "revenue":
            state[n] = 0.0
            continue

        f = support_features(
            ap, nodes, n, incoming[n], state
        )
        state[n] = float(
            model.predict_proba(f[None, :])[0, 1]
        )

    return state


# ======================================================
# M2 — UNCERTAIN GENEALOGY
# ======================================================

def candidate_edges(nodes):
    ids = ordered(nodes)
    return [
        (a, b)
        for a in ids for b in ids
        if nodes[a]["time"] < nodes[b]["time"]
    ]


def edge_features(ap, nodes, a, b, observed):
    ka, va = claim(ap, nodes[a]["text"])
    kb, vb = claim(ap, nodes[b]["text"])
    dt = nodes[b]["time"] - nodes[a]["time"]

    return np.array([
        float((a, b) in observed),
        dt / 10,
        float(ka == "revenue"),
        float(ka == "units"),
        float(ka == "price"),
        float(kb == "revenue"),
        float(ka == kb),
        float(ka == kb and va == vb),
        abs(va - vb) / max(va, vb, 1),
        np.log1p(va) / 10,
        np.log1p(vb) / 10,
    ], dtype=np.float32)


def train_edge_model(ap, train, seed):
    X, Y = [], []
    seen = set()

    for original, y in train:
        if y["condition"] not in (
            "informative", "uninformative"
        ):
            continue

        key = (y["family"], y["condition"], y["side"])
        if key in seen:
            continue
        seen.add(key)

        x = visible(original)
        nodes = x["nodes"]
        observed = set(map(tuple, x["observed_edges"]))
        gold = set(map(tuple, y["true_edges"]))

        for a, b in candidate_edges(nodes):
            X.append(edge_features(
                ap, nodes, a, b, observed
            ))
            Y.append(int((a, b) in gold))

    model = ExtraTreesClassifier(
        n_estimators=220,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=4
    )
    model.fit(np.asarray(X), Y)
    return model, len(Y)


def predict_edges(ap, model, x):
    nodes = x["nodes"]
    observed = set(map(tuple, x["observed_edges"]))
    pairs = candidate_edges(nodes)

    features = np.asarray([
        edge_features(ap, nodes, a, b, observed)
        for a, b in pairs
    ])

    prob = model.predict_proba(features)[:, 1]

    return {
        edge: float(p)
        for edge, p in zip(pairs, prob)
    }


# ======================================================
# M3 — MUTATION-AWARE GRAPH FEATURES
# ======================================================

def build_dataset(
    ap, inputs, labels, vectorizer,
    max_nodes, support_model, edge_model
):
    xs = [visible(x) for x in inputs]

    X, A, M, Y, info = ap.build_features(
        xs, labels, vectorizer, max_nodes
    )

    extra = np.zeros(
        (len(xs), max_nodes, 3),
        dtype=np.float32
    )

    weighted = np.zeros_like(A)

    for i, x in enumerate(xs):
        ids = info[i]["ids"]
        idx = {n: j for j, n in enumerate(ids)}

        support = predict_support(
            ap, support_model,
            x["nodes"], x["observed_edges"]
        )

        edge_probs = predict_edges(
            ap, edge_model, x
        )

        incoming = defaultdict(list)
        outgoing = defaultdict(list)

        for (a, b), p in edge_probs.items():
            weighted[i, idx[a], idx[b]] = p
            incoming[b].append(p)
            outgoing[a].append(p)

        for n, j in idx.items():
            extra[i, j] = [
                support[n],
                max(incoming[n], default=0),
                max(outgoing[n], default=0),
            ]

    X = np.concatenate([X, extra], axis=-1)

    D = np.stack([
        z["degree"] for z in info
    ]).astype(np.float32)

    return {
        "X": X,
        "observed": A,
        "predicted": weighted,
        "M": M,
        "Y": Y,
        "D": D,
        "info": info,
    }


def as_tensors(ds, selected, edge_mode):
    indices = [
        i for i, z in enumerate(ds["info"])
        if z["condition"] in selected
    ]

    A = ds[
        "predicted" if edge_mode == "predicted"
        else "observed"
    ]

    return (
        ds["X"][indices],
        A[indices],
        ds["M"][indices],
        ds["Y"][indices],
        ds["D"][indices],
    )


# ======================================================
# M4 — CALIBRATION AND ABSTENTION
# ======================================================

def choose_threshold(rows, method, target_risk):
    data = [
        r for r in rows
        if r["method"] == method
    ]

    thresholds = sorted(
        {0.0, 1.000001} |
        {r["confidence"] for r in data}
    )

    feasible = []

    for t in thresholds:
        selected = [
            r for r in data
            if r["confidence"] >= t
        ]

        coverage = len(selected) / len(data)

        risk = (
            1 - sum(r["correct"] for r in selected)
            / len(selected)
            if selected else 0
        )

        if risk <= target_risk:
            feasible.append((
                coverage, -risk, -t, t
            ))

    return (
        max(feasible)[-1]
        if feasible else 1.000001
    )


def summarize(rows):
    groups = defaultdict(list)

    for r in rows:
        groups[
            (r["split"], r["condition"], r["method"])
        ].append(r)

    output = []

    for (split, condition, method), group in sorted(
        groups.items()
    ):
        answered = [
            r for r in group if r["accepted"]
        ]

        output.append({
            "split": split,
            "condition": condition,
            "method": method,
            "cases": len(group),
            "exact": sum(
                r["correct"] for r in group
            ) / len(group),
            "coverage": len(answered) / len(group),
            "selective_risk": (
                1 - sum(r["correct"] for r in answered)
                / len(answered)
                if answered else None
            ),
            "mean_confidence": float(np.mean([
                r["confidence"] for r in group
            ])),
        })

    return output


def pair_summary(rows):
    groups = defaultdict(dict)

    for r in rows:
        if r["condition"] != "informative":
            continue

        groups[
            (r["split"], r["method"], r["family"])
        ][r["side"]] = r

    result = []

    for (split, method, family), pair in groups.items():
        assert set(pair) == {"A", "B"}

        result.append({
            "split": split,
            "method": method,
            "family": family,
            "both_correct": int(
                pair["A"]["correct"]
                and pair["B"]["correct"]
            ),
            "prediction_changes": int(
                pair["A"]["prediction"]
                != pair["B"]["prediction"]
            ),
        })

    return result


# ======================================================
# MAIN
# ======================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        default="results/mug_e7ao/data"
    )
    parser.add_argument(
        "--out",
        default="results/mug_e7aq"
    )
    parser.add_argument("--seed", type=int, default=1109)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--target-risk", type=float, default=0.15
    )

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)

    ap = load_ap()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    raw = {
        s: ap.load(ROOT / args.data_dir, s)
        for s in ("train", "val", "test")
    }

    families = {
        s: {y["family"] for y in labels.values()}
        for s, (_, labels) in raw.items()
    }

    for a, b in (
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ):
        assert families[a].isdisjoint(families[b])

    training = [
        (x, raw["train"][1][x["case_id"]])
        for x in raw["train"][0]
    ]

    support_model, n_support = train_support(
        ap, training, args.seed
    )
    edge_model, n_edges = train_edge_model(
        ap, training, args.seed + 1
    )

    print(
        f"[M1] Support training examples: {n_support}",
        flush=True
    )
    print(
        f"[M2] Edge training examples: {n_edges}",
        flush=True
    )

    # Evaluate M1/M2 using held-out ground truth.
    # Ground truth is NEVER passed to origin inference.
    support_rows = []
    edge_rows = []
    joint_rows = []

    for split in ("val", "test"):
        for original in raw[split][0]:
            x = visible(original)
            y = raw[split][1][x["case_id"]]

            nodes = x["nodes"]
            true_edges = y["true_edges"]

            truth = symbolic_support(
                ap, nodes, true_edges
            )
            predicted = predict_support(
                ap, support_model, nodes, true_edges
            )

            incoming = parent_map(true_edges)

            for n in nodes:
                kind, _ = claim(ap, nodes[n]["text"])
                if kind != "revenue":
                    continue

                row = {
                    "split": split,
                    "condition": y["condition"],
                    "case_id": x["case_id"],
                    "node": n,
                    "gold": int(truth[n] >= 0.5),
                    "prob": predicted[n],
                    "pred": int(predicted[n] >= 0.5),
                }
                support_rows.append(row)

                parent_types = {
                    claim(ap, nodes[p]["text"])[0]
                    for p in incoming[n]
                }
                if {"units", "price"}.issubset(parent_types):
                    joint_rows.append(row)

            probs = predict_edges(ap, edge_model, x)
            true_set = set(map(tuple, true_edges))
            observed = set(map(tuple, x["observed_edges"]))

            for edge, p in probs.items():
                edge_rows.append({
                    "split": split,
                    "condition": y["condition"],
                    "case_id": x["case_id"],
                    "gold": int(edge in true_set),
                    "prob": p,
                    "observed": int(edge in observed),
                })

    save_csv(out / "aq_support.csv", support_rows)
    save_csv(out / "aq_multi_parent.csv", joint_rows)
    save_csv(out / "aq_edges.csv", edge_rows)

    for split in ("val", "test"):
        sr = [
            r for r in support_rows
            if r["split"] == split
        ]
        er = [
            r for r in edge_rows
            if r["split"] == split
        ]
        jr = [
            r for r in joint_rows
            if r["split"] == split
        ]

        sf1 = f1_score(
            [r["gold"] for r in sr],
            [r["pred"] for r in sr],
            zero_division=0
        )
        eap = average_precision_score(
            [r["gold"] for r in er],
            [r["prob"] for r in er]
        )
        brier = brier_score_loss(
            [r["gold"] for r in er],
            [r["prob"] for r in er]
        )
        observed_ap = average_precision_score(
            [r["gold"] for r in er],
            [r["observed"] for r in er]
        )

        joint_acc = (
            np.mean([
                r["gold"] == r["pred"] for r in jr
            ])
            if jr else float("nan")
        )

        print(
            f"[M1] {split} SupportF1={sf1:.4f} "
            f"JointAccuracy={joint_acc:.4f} "
            f"joint_n={len(jr)}",
            flush=True
        )
        print(
            f"[M2] {split} EdgeAP={eap:.4f} "
            f"ObservedEdgeAP={observed_ap:.4f} "
            f"Brier={brier:.4f}",
            flush=True
        )

    # Train-only text vocabulary.
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=128,
        sublinear_tf=True
    )

    vectorizer.fit([
        v["text"]
        for x in raw["train"][0]
        for v in x["nodes"].values()
    ])

    max_nodes = max(
        len(x["nodes"])
        for xs, _ in raw.values()
        for x in xs
    )

    data = {
        split: build_dataset(
            ap, xs, labels,
            vectorizer, max_nodes,
            support_model, edge_model
        )
        for split, (xs, labels) in raw.items()
    }

    specifications = [
        ("text", "text", "observed"),
        ("degree", "degree", "observed"),
        ("graph_observed", "graph", "observed"),
        ("graph_predicted", "graph", "predicted"),
    ]

    models = {}

    for i, (name, kind, edge_mode) in enumerate(
        specifications
    ):
        train = as_tensors(
            data["train"],
            {"informative", "uninformative"},
            edge_mode
        )
        val = as_tensors(
            data["val"],
            {"informative", "uninformative"},
            edge_mode
        )

        # No graph-derived M1/M2 signals in non-graph models.
        if kind in ("text", "degree"):
            train = (
                np.concatenate(
                    [train[0][..., :-3],
                     np.zeros_like(train[0][..., -3:])],
                    axis=-1
                ),
                *train[1:]
            )
            val = (
                np.concatenate(
                    [val[0][..., :-3],
                     np.zeros_like(val[0][..., -3:])],
                    axis=-1
                ),
                *val[1:]
            )

        model, best = ap.fit(
            kind,
            train,
            val,
            args.seed + i,
            args.epochs,
            args.batch,
            0.0015,
            args.device
        )

        torch.save({
            "state_dict": model.state_dict(),
            "mode": kind,
            "edge_mode": edge_mode,
            "feature_dim": train[0].shape[-1],
            "vocab": vectorizer.vocabulary_,
        }, out / f"aq_{name}.pt")

        models[name] = (model, edge_mode)

        print(
            f"[M3] {name} "
            f"best_val_clean_exact={best:.4f}",
            flush=True
        )

    # Predictions on untouched Val/Test.
    predictions = []

    for split in ("val", "test"):
        ds = data[split]

        for name, (model, edge_mode) in models.items():
            adjacency = ds[
                "predicted"
                if edge_mode == "predicted"
                else "observed"
            ]

            features = ds["X"].copy()
            if name in ("text", "degree"):
                features[..., -3:] = 0.0

            tensors = (
                features, adjacency,
                ds["M"], ds["Y"], ds["D"]
            )

            pred, confidence = ap.evaluate_model(
                model, tensors,
                args.device, args.batch
            )

            for i, z in enumerate(ds["info"]):
                predictions.append({
                    "split": split,
                    "method": name,
                    "case_id": z["case_id"],
                    "family": z["family"],
                    "condition": z["condition"],
                    "side": z["side"],
                    "gold": z["ids"][int(ds["Y"][i])],
                    "prediction": z["ids"][int(pred[i])],
                    "correct": int(
                        pred[i] == ds["Y"][i]
                    ),
                    "confidence": float(confidence[i]),
                })

    # M4: threshold calibration exclusively on Validation.
    thresholds = {}

    for name in models:
        val_rows = [
            r for r in predictions
            if r["split"] == "val"
        ]
        thresholds[name] = choose_threshold(
            val_rows, name, args.target_risk
        )

    for r in predictions:
        r["accepted"] = int(
            r["confidence"] >= thresholds[r["method"]]
        )

    save_csv(
        out / "aq_predictions.csv", predictions
    )
    save_csv(
        out / "aq_summary.csv", summarize(predictions)
    )
    save_csv(
        out / "aq_pairs.csv", pair_summary(predictions)
    )
    save_csv(
        out / "aq_thresholds.csv", [
            {
                "method": k,
                "threshold": v,
                "target_risk": args.target_risk
            }
            for k, v in thresholds.items()
        ]
    )

    print("\n========== E7-AQ TEST SUMMARY ==========")
    for r in summarize(predictions):
        if r["split"] == "test":
            print(r)

    print("\n========== E7-AQ INFORMATIVE PAIRS ==========")
    pairs = pair_summary(predictions)

    for name in models:
        group = [
            r for r in pairs
            if r["split"] == "test"
            and r["method"] == name
        ]
        print(
            name,
            "both_correct=",
            sum(r["both_correct"] for r in group),
            "/",
            len(group)
        )

    print("\n========== E7-AQ THRESHOLDS ==========")
    print(thresholds)

    print("\nLIMITATIONS:")
    print("- Semantic support uses controlled numeric parsing.")
    print("- M1 true-parent F1 is isolated, not end-to-end.")
    print("- M2 does not independently authenticate edges.")
    print("- M3 uses synthetic supervised origin labels.")
    print("- M4 cannot identify observationally identical")
    print("  informative/corrupted cases without new evidence.")
    print("- This is a prototype, not a real-world NLI system.")

    print("\n[DONE] E7-AQ", flush=True)


if __name__ == "__main__":
    main()
