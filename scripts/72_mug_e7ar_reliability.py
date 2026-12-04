#!/usr/bin/env python3
"""
E7-AR: Evidence Reliability and Uncertain Origin Inference

AR1: Edge recovery and false-observation identification
AR2: Noisy independent provenance-witness simulation
AR3: Approximate possible-world origin posterior, calibrated
     on validation only, followed by selective prediction.

Important:
- Synthetic controlled experiment.
- Numeric semantic rules, not arbitrary-language NLI.
- The simulator reads true edges to produce noisy witnesses.
- The predictor never receives true edges, origin labels,
  condition labels, or precomputed possible_edge_sets.
- Supports the V7.1 two-world relay-to-sink family.
- No neural-network retraining in this experiment.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]


def load_v71():
    path = ROOT / "scripts/68_mug_e7ao_v71.py"
    spec = importlib.util.spec_from_file_location("v71", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V71 = load_v71()


def stable_rng(*parts):
    h = hashlib.sha256(
        "|".join(map(str, parts)).encode()
    ).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_split(root, split):
    inputs = json.loads(
        (root / f"v71_{split}_inputs.json").read_text()
    )
    labels = {
        y["case_id"]: y
        for y in json.loads(
            (root / f"v71_{split}_labels.json").read_text()
        )
    }
    assert len(inputs) == len(labels)
    return inputs, labels


def visible(raw):
    # A strict input allowlist, excluding all hidden fields.
    return {
        "case_id": raw["case_id"],
        "nodes": raw["nodes"],
        "target": raw["target"],
        "observed_edges": raw["observed_edges"],
    }


def claim(text):
    return V71.parse(text)


# ==========================================================
# Candidate-world construction from visible observations
# ==========================================================

def reconstruct(x):
    """
    Find two possible relay-to-sink assignments.

    No access to true edges or precomputed possible worlds.

    This is specifically for the V7.1 two-channel family.
    It is not a general-purpose genealogy reconstructor.
    """
    nodes = x["nodes"]
    target = x["target"]
    target_time = nodes[target]["time"]
    target_claim = claim(nodes[target]["text"])

    sinks = sorted([
        n for n in nodes
        if nodes[n]["time"] == target_time
        and claim(nodes[n]["text"])[0] == "revenue"
    ])

    if target not in sinks or len(sinks) != 2:
        raise RuntimeError(
            f"Unexpected V7.1 sinks: {x['case_id']}"
        )

    other = next(n for n in sinks if n != target)

    matching = [
        n for n in nodes
        if nodes[n]["time"] < target_time
        and claim(nodes[n]["text"]) == target_claim
    ]

    if not matching:
        raise RuntimeError("No target-compatible relay")

    latest = max(nodes[n]["time"] for n in matching)

    relays = sorted([
        n for n in matching
        if nodes[n]["time"] == latest
    ])

    observed = set(map(tuple, x["observed_edges"]))

    if len(relays) == 1:
        # A negative-control case: only one compatible
        # relay remains. Retain the observed graph.
        return [sorted(observed)], []

    if len(relays) != 2:
        raise RuntimeError(
            f"Expected two relay candidates, got {len(relays)}"
        )

    r0, r1 = relays

    critical = [
        (r0, target),
        (r1, other),
        (r0, other),
        (r1, target),
    ]

    # Do not assume observed critical edges are correct.
    base = observed.difference(critical)

    worlds = [
        sorted(base | {
            (r0, target),
            (r1, other),
        }),
        sorted(base | {
            (r0, other),
            (r1, target),
        })
    ]

    assert worlds[0] != worlds[1]

    # Preserve all node in/out degrees between worlds.
    assert V71.degrees(
        nodes, worlds[0]
    ) == V71.degrees(
        nodes, worlds[1]
    )

    return worlds, critical


# ==========================================================
# AR2: Synthetic independent witness generation
# ==========================================================

def generate_witnesses(x, label, seed, silent_rate):
    """
    Independent noisy measurements of four critical edges.

    The simulator observes the ground-truth transmission
    event and samples three imperfect witness channels.

    Each channel:
      P(hit | true edge) = 0.80
      P(hit | false edge) = 0.15

    A proportion of families have no witness records.

    All cases from one family/side share witness generation;
    condition is not used as a witness-generation feature.
    """
    worlds, critical = reconstruct(x)

    if not critical:
        return []

    family = label["family"]
    side = label["side"]

    silent = stable_rng(
        seed, family, "witness_availability"
    ).random() < silent_rate

    if silent:
        return []

    true_edges = set(map(tuple, label["true_edges"]))

    records = []

    for a, b in critical:
        hits = []
        for channel in range(3):
            r = stable_rng(
                seed, family, side, a, b, channel
            )
            p = 0.80 if (a, b) in true_edges else 0.15
            hits.append(int(r.random() < p))

        records.append({
            "source": a,
            "destination": b,
            "hits": hits,
        })

    return records


def evidence_lookup(witnesses):
    return {
        (w["source"], w["destination"]): w["hits"]
        for w in witnesses
    }


def edge_features(x, edge, witnesses):
    obs = set(map(tuple, x["observed_edges"]))
    lookup = evidence_lookup(witnesses)

    hits = lookup.get(edge, [0, 0, 0])

    a, b = edge
    time_gap = float(
        x["nodes"][b]["time"] - x["nodes"][a]["time"]
    )

    return np.array([
        float(edge in obs),
        float(sum(hits)),
        float(hits[0]),
        float(hits[1]),
        float(hits[2]),
        time_gap / 10.0,
    ], dtype=np.float64)


def fit_edge_models(train):
    X = []
    y = []

    for x, witnesses, label in train:
        _, critical = reconstruct(x)
        true_edges = set(map(tuple, label["true_edges"]))

        for edge in critical:
            X.append(edge_features(x, edge, witnesses))
            y.append(int(edge in true_edges))

    X = np.stack(X)
    y = np.asarray(y)

    assert set(y) == {0, 1}

    models = {}

    for name, columns in (
        ("evidence_only", [1, 2, 3, 4, 5]),
        ("combined", [0, 1, 2, 3, 4, 5]),
    ):
        model = LogisticRegression(
            C=1.0,
            max_iter=1500,
            random_state=1109
        )
        model.fit(X[:, columns], y)
        models[name] = (model, columns)

    return models


def predict_edge(models, name, features):
    if name == "observed_only":
        return float(features[0])

    model, cols = models[name]
    return float(
        model.predict_proba(
            features[cols][None, :]
        )[0, 1]
    )


def edge_records(dataset, models):
    rows = []

    for x, witnesses, label in dataset:
        _, critical = reconstruct(x)

        if not critical:
            continue

        true_edges = set(map(tuple, label["true_edges"]))
        observed = set(map(tuple, x["observed_edges"]))

        for edge in critical:
            f = edge_features(x, edge, witnesses)

            truth = int(edge in true_edges)
            obs = int(edge in observed)

            category = (
                "TP_observed" if truth and obs
                else "Missing_true" if truth
                else "False_observed" if obs
                else "TN_unobserved"
            )

            for method in (
                "observed_only",
                "evidence_only",
                "combined"
            ):
                rows.append({
                    "case_id": x["case_id"],
                    "family": label["family"],
                    "condition": label["condition"],
                    "method": method,
                    "category": category,
                    "gold": truth,
                    "observed": obs,
                    "prob": predict_edge(
                        models, method, f
                    ),
                    "has_witness": int(bool(witnesses)),
                })

    return rows


def select_edge_threshold(rows):
    best = None

    for t in np.linspace(0.05, 0.95, 19):
        pred = [
            int(r["prob"] >= t)
            for r in rows
        ]

        _, _, f1, _ = precision_recall_fscore_support(
            [r["gold"] for r in rows],
            pred,
            average="binary",
            zero_division=0
        )

        key = (f1, -abs(t - .5))

        if best is None or key > best[0]:
            best = (key, float(t))

    return best[1]


def ece(y, p, bins=10):
    y = np.asarray(y)
    p = np.asarray(p)
    result = 0.0

    for i in range(bins):
        lo = i / bins
        hi = (i + 1) / bins
        mask = (p >= lo) & (
            p < hi if i < bins-1 else p <= hi
        )

        if mask.any():
            result += mask.mean() * abs(
                y[mask].mean() - p[mask].mean()
            )

    return float(result)


def edge_metrics(rows, threshold):
    if not rows:
        return None

    y = np.asarray([r["gold"] for r in rows])
    p = np.asarray([r["prob"] for r in rows])
    pred = (p >= threshold).astype(int)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y, pred, average="binary",
            zero_division=0
        )
    )

    return {
        "n": len(rows),
        "positives": int(y.sum()),
        "ap": (
            float(average_precision_score(y, p))
            if len(set(y)) == 2 else None
        ),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p),
    }


# ==========================================================
# AR3: Approximate origin posterior across worlds
# ==========================================================

def world_distribution(x, witnesses, models, temp=1.0):
    worlds, critical = reconstruct(x)

    if len(worlds) == 1:
        origins = V71.origin(
            x["nodes"], worlds[0], x["target"]
        )
        return {tuple(origins): 1.0}

    scores = []

    for world in worlds:
        edge_set = set(world)
        total = 0.0

        for edge in critical:
            f = edge_features(x, edge, witnesses)
            p = predict_edge(models, "combined", f)

            p = min(max(p, 1e-6), 1 - 1e-6)

            if edge in edge_set:
                total += math.log(p)
            else:
                total += math.log1p(-p)

        scores.append(total / temp)

    scores = np.asarray(scores, dtype=np.float64)
    scores = np.exp(scores - max(scores))
    scores /= scores.sum()

    posterior = defaultdict(float)

    for world, probability in zip(worlds, scores):
        origins = tuple(V71.origin(
            x["nodes"], world, x["target"]
        ))
        posterior[origins] += float(probability)

    return dict(posterior)


def posterior_prediction(x, witnesses, models, temp):
    posterior = world_distribution(
        x, witnesses, models, temp
    )

    ordered_post = sorted(
        posterior.items(),
        key=lambda z: (-z[1], z[0])
    )

    best, conf = ordered_post[0]

    candidate_origins = sorted({
        n
        for origin_set, p in posterior.items()
        if p > 1e-8
        for n in origin_set
    })

    return {
        "prediction": list(best),
        "confidence": float(conf),
        "posterior": {
            "|".join(k): v
            for k, v in posterior.items()
        },
        "candidate_set": candidate_origins,
    }


def tune_temperature(val, models):
    best = None

    for temp in (
        0.5, 0.75, 1.0, 1.5,
        2.0, 3.0, 5.0, 8.0
    ):
        losses = []

        for x, witnesses, label in val:
            result = posterior_prediction(
                x, witnesses, models, temp
            )
            gold = "|".join(sorted(label["gold"]))
            probability = result["posterior"].get(
                gold, 0.0
            )
            losses.append(
                -math.log(max(probability, 1e-8))
            )

        score = float(np.mean(losses))
        key = (score, abs(temp - 1))

        if best is None or key < best[0]:
            best = (key, temp)

    return best[1]


def raw_origin_rows(dataset, models, temperature):
    rows = []

    for x, witnesses, label in dataset:
        r = posterior_prediction(
            x, witnesses, models, temperature
        )

        gold = sorted(label["gold"])
        pred = sorted(r["prediction"])

        rows.append({
            "case_id": x["case_id"],
            "family": label["family"],
            "condition": label["condition"],
            "side": label["side"],
            "gold": "|".join(gold),
            "prediction": "|".join(pred),
            "exact": int(pred == gold),
            "confidence": r["confidence"],
            "candidate_set": "|".join(r["candidate_set"]),
            "candidate_set_size": len(r["candidate_set"]),
            "candidate_hit": int(
                set(gold).issubset(r["candidate_set"])
            ),
            "has_witness": int(bool(witnesses)),
        })

    return rows


def calibrate_decision(val_rows, target_risk):
    """
    Select maximal validation coverage subject to empirical
    selective risk <= target_risk.

    Validation risk is not a distribution-free guarantee.
    """
    best = None

    for threshold in np.linspace(.50, 1.000001, 101):
        selected = [
            r for r in val_rows
            if r["confidence"] >= threshold
        ]

        coverage = len(selected) / len(val_rows)

        risk = (
            1 - np.mean([r["exact"] for r in selected])
            if selected else 0.0
        )

        if risk <= target_risk:
            key = (coverage, -risk, -threshold)
            if best is None or key > best[0]:
                best = (key, float(threshold))

    return best[1] if best else 1.000001


def apply_decisions(rows, threshold, set_min=.55):
    for r in rows:
        if r["confidence"] >= threshold:
            action = "ANSWER"
        elif (
            r["confidence"] >= set_min
            and r["candidate_set_size"] > 1
        ):
            action = "CANDIDATE_SET"
        else:
            action = "ABSTAIN"

        r["action"] = action

    return rows


def aurc(rows):
    if not rows:
        return None

    ordered_rows = sorted(
        rows, key=lambda r: -r["confidence"]
    )

    correct = np.asarray(
        [r["exact"] for r in ordered_rows]
    )

    risk = 1 - np.cumsum(correct) / np.arange(
        1, len(correct)+1
    )

    return float(risk.mean())


def origin_metrics(rows):
    n = len(rows)
    answered = [
        r for r in rows if r["action"] == "ANSWER"
    ]
    sets = [
        r for r in rows if r["action"] == "CANDIDATE_SET"
    ]

    return {
        "cases": n,
        "forced_exact": float(np.mean([
            r["exact"] for r in rows
        ])),
        "answer_coverage": len(answered) / n,
        "answer_risk": (
            1 - float(np.mean([
                r["exact"] for r in answered
            ]))
            if answered else None
        ),
        "set_coverage": len(sets) / n,
        "set_gold_recall": (
            float(np.mean([
                r["candidate_hit"] for r in sets
            ]))
            if sets else None
        ),
        "mean_set_size": (
            float(np.mean([
                r["candidate_set_size"] for r in sets
            ]))
            if sets else None
        ),
        "abstention": sum(
            r["action"] == "ABSTAIN"
            for r in rows
        ) / n,
        "aurc": aurc(rows),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-dir",
        default="results/mug_e7ao/data"
    )
    ap.add_argument(
        "--out",
        default="results/mug_e7ar"
    )
    ap.add_argument("--seed", type=int, default=1109)
    ap.add_argument(
        "--silent-rate",
        type=float, default=.30
    )
    ap.add_argument(
        "--target-risk",
        type=float, default=.10
    )
    args = ap.parse_args()

    assert 0 <= args.silent_rate <= 1
    assert 0 <= args.target_risk <= 1

    data_dir = ROOT / args.data_dir
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    data = {}
    all_families = {}

    # AR2: Generate witnesses separately from model inputs.
    for split in ("train", "val", "test"):
        inputs, labels = read_split(data_dir, split)

        records = []
        witness_archive = []

        for raw in inputs:
            x = visible(raw)
            y = labels[x["case_id"]]

            w = generate_witnesses(
                x, y, args.seed, args.silent_rate
            )

            records.append((x, w, y))
            witness_archive.append({
                "case_id": x["case_id"],
                "witnesses": w
            })

        data[split] = records
        all_families[split] = {
            y["family"] for _, _, y in records
        }

        write_json(
            out / f"ar_{split}_witnesses.json",
            witness_archive
        )

        print(
            f"[AR2] {split}: {len(records)} cases, "
            f"{len(all_families[split])} families",
            flush=True
        )

    for a, b in (
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ):
        assert all_families[a].isdisjoint(all_families[b])

    models = fit_edge_models(data["train"])

    # AR1: tune edge decision threshold on VAL only.
    edge_val = edge_records(data["val"], models)
    edge_test = edge_records(data["test"], models)

    thresholds = {}

    for method in (
        "observed_only",
        "evidence_only",
        "combined"
    ):
        selected = [
            r for r in edge_val
            if r["method"] == method
        ]
        thresholds[method] = select_edge_threshold(selected)

    edge_summary = []

    for method in thresholds:
        selected = [
            r for r in edge_test
            if r["method"] == method
        ]

        groups = {
            "all": selected,
            "missing_true": [
                r for r in selected
                if not r["observed"]
            ],
            "false_observed": [
                r for r in selected
                if r["observed"]
            ],
            "with_witness": [
                r for r in selected
                if r["has_witness"]
            ],
            "without_witness": [
                r for r in selected
                if not r["has_witness"]
            ],
        }

        for name, group in groups.items():
            result = edge_metrics(
                group, thresholds[method]
            )
            if result:
                edge_summary.append({
                    "method": method,
                    "stratum": name,
                    "threshold": thresholds[method],
                    **result
                })

    edge_category = []

    for method in thresholds:
        for category in (
            "TP_observed",
            "Missing_true",
            "False_observed",
            "TN_unobserved"
        ):
            group = [
                r for r in edge_test
                if r["method"] == method
                and r["category"] == category
            ]

            if not group:
                continue

            t = thresholds[method]
            edge_category.append({
                "method": method,
                "category": category,
                "n": len(group),
                "mean_probability": float(np.mean([
                    r["prob"] for r in group
                ])),
                "predicted_edge_rate": float(np.mean([
                    r["prob"] >= t for r in group
                ])),
                "target_edge_rate": float(np.mean([
                    r["gold"] for r in group
                ])),
            })

    write_csv(out / "ar_edge_predictions.csv", edge_test)
    write_csv(out / "ar_edge_summary.csv", edge_summary)
    write_csv(out / "ar_edge_categories.csv", edge_category)

    # AR3: Calibrate the world posterior on VAL.
    temperature = tune_temperature(
        data["val"], models
    )

    val_rows = raw_origin_rows(
        data["val"], models, temperature
    )

    test_rows = raw_origin_rows(
        data["test"], models, temperature
    )

    # Validate only on difficult cases for risk selection.
    difficult_val = [
        r for r in val_rows
        if r["condition"] != "uninformative"
    ]

    threshold = calibrate_decision(
        difficult_val, args.target_risk
    )

    apply_decisions(val_rows, threshold)
    apply_decisions(test_rows, threshold)

    write_csv(
        out / "ar_origin_predictions.csv",
        test_rows
    )

    origin_summary = []

    for name in (
        "all",
        "informative",
        "uninformative",
        "missing",
        "corrupted"
    ):
        group = (
            test_rows
            if name == "all"
            else [
                r for r in test_rows
                if r["condition"] == name
            ]
        )

        origin_summary.append({
            "condition": name,
            **origin_metrics(group)
        })

    write_csv(
        out / "ar_origin_summary.csv",
        origin_summary
    )

    witness_summary = []
    for condition in (
        "informative",
        "missing",
        "corrupted",
        "uninformative"
    ):
        group = [
            r for r in test_rows
            if r["condition"] == condition
        ]

        witness_summary.append({
            "condition": condition,
            "cases": len(group),
            "witness_coverage": float(np.mean([
                r["has_witness"] for r in group
            ])),
            "forced_exact_with_witness": (
                float(np.mean([
                    r["exact"] for r in group
                    if r["has_witness"]
                ]))
                if any(r["has_witness"] for r in group)
                else None
            ),
            "forced_exact_without_witness": (
                float(np.mean([
                    r["exact"] for r in group
                    if not r["has_witness"]
                ]))
                if any(not r["has_witness"] for r in group)
                else None
            ),
        })

    write_csv(
        out / "ar_witness_audit.csv",
        witness_summary
    )

    write_json(out / "ar_config.json", {
        "seed": args.seed,
        "silent_rate": args.silent_rate,
        "target_risk": args.target_risk,
        "world_temperature": temperature,
        "origin_answer_threshold": threshold,
        "edge_thresholds": thresholds,
        "model_input_excludes": [
            "true_edges",
            "gold",
            "condition",
            "possible_edge_sets"
        ],
        "synthetic_noisy_witnesses": True,
        "real_world_validation": False,
        "posterior_type": "approximate_edge_factorization",
    })

    print("\n========== E7-AR1 EDGE RECOVERY ==========")
    for row in edge_summary:
        if row["stratum"] in (
            "all", "missing_true", "false_observed"
        ):
            print(row)

    print("\n========== E7-AR1 EDGE CATEGORIES ==========")
    for row in edge_category:
        print(row)

    print("\n========== E7-AR2 WITNESS AUDIT ==========")
    for row in witness_summary:
        print(row)

    print("\n========== E7-AR3 ORIGIN DECISION ==========")
    for row in origin_summary:
        print(row)

    print("\n========== VALIDATION CALIBRATION ==========")
    print("World temperature:", temperature)
    print("Answer threshold:", threshold)
    print("Target empirical validation risk:", args.target_risk)

    print("\nLIMITATIONS:")
    print("- Witnesses are synthetic noisy measurements.")
    print("- World reconstruction is restricted to V7.1")
    print("  two-relay counterfactual families.")
    print("- World probabilities are approximate.")
    print("- Validation risk is not a formal guarantee.")
    print("- Natural-language and real-world validation")
    print("  are not yet completed.")

    print("\n[DONE] E7-AR", flush=True)


if __name__ == "__main__":
    main()
