#!/usr/bin/env python3
"""
E7-AS: MUG-GNN Robustness and Generalization

AS1: Multi-seed evaluation and family bootstrap
AS2: Four-category edge reliability audit
AS3: Origin posterior, candidate sets, selective risk
AS4: Posterior-weighted end-to-end GraphSAGE
AS5: OOD three-branch, three-sink provenance DAG

Requires:
  scripts/68_mug_e7ao_v71.py
  scripts/69_mug_e7ap_learned_reasoning.py
  results/mug_e7ao/data/v71_{train,val,test}_*.json

No ground-truth graph or gold origin is passed to inference.
True edges are used only to simulate noisy independent
witnesses, train the edge model, and evaluate predictions.
"""

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import random

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
)
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, filename):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rng(*parts):
    digest = hashlib.sha256(
        "|".join(map(str, parts)).encode()
    ).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def mean_rate(rows, fn):
    if not rows:
        return float("nan")
    return float(np.mean([fn(r) for r in rows]))


def sanitize(x):
    return {
        k: x[k]
        for k in (
            "case_id",
            "family",
            "nodes",
            "target",
            "observed_edges",
        )
    }


def load_data(root, split):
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
    return [
        (sanitize(x), labels[x["case_id"]])
        for x in inputs
    ]


# ==========================================================
# AS5: OOD THREE-BRANCH PROVENANCE GENERATOR
# ==========================================================

def generate_ood(v71, nfamilies, seed):
    cases = []

    for i in range(nfamilies):
        r = rng("ood", seed, i)
        fid = f"OOD_{i:05d}"

        length = r.randint(1, 5)
        units = r.randint(4, 27)
        price = r.randint(5, 35)
        correct = units * price
        wrong = correct + r.randint(3, 17)

        roles = {}

        def add(name, t, text):
            roles[name] = {
                "time": t,
                "text": text,
            }

        add("units", 0, f"Units: {units}. Ledger source.")
        add("price", 0, f"Price: {price}. Contract source.")
        add(
            "merge", 1,
            f"Revenue: {correct}. Verified joint computation."
        )

        for s in range(3):
            add(
                f"m{s}", 2,
                f"Revenue: {wrong}. Revised projection circulated."
            )

            for k in range(length):
                add(
                    f"r{s}_{k}", 3+k,
                    f"Revenue: {wrong}. Forwarded report."
                )

            add(
                f"ctx{s}", 0,
                f"Context: independent source {s}."
            )
            add(
                f"sink{s}", length+3,
                f"Revenue: {wrong}. Final consolidated report."
            )

        nd = r.randint(2, 6)
        for j in range(nd):
            add(f"d{j}a", 0, f"Context: unrelated note {j}.")
            add(f"d{j}b", 1, f"Context: unrelated follow-up {j}.")

        names = list(roles)
        aliases = [f"z{k:03d}" for k in range(len(names))]
        r.shuffle(aliases)

        ids = dict(zip(names, aliases))
        nodes = {ids[k]: v for k, v in roles.items()}

        common = [
            ("units", "merge"),
            ("price", "merge"),
        ]

        relays = []
        sinks = []

        for s in range(3):
            common.extend([
                ("merge", f"m{s}"),
                (f"ctx{s}", f"sink{s}"),
            ])

            previous = f"m{s}"

            for k in range(length):
                nxt = f"r{s}_{k}"
                common.append((previous, nxt))
                previous = nxt

            relays.append(ids[previous])
            sinks.append(ids[f"sink{s}"])

        for j in range(nd):
            common.append((f"d{j}a", f"d{j}b"))

        common = [
            (ids[a], ids[b])
            for a, b in common
        ]

        worlds = []

        for offset in range(3):
            final_edges = [
                (relays[s], sinks[(s+offset) % 3])
                for s in range(3)
            ]
            worlds.append(sorted(common + final_edges))

        for graph in worlds[1:]:
            assert v71.degrees(
                nodes, graph
            ) == v71.degrees(
                nodes, worlds[0]
            )

        for side in range(3):
            true_edges = worlds[side]
            target = sinks[0]

            gold = v71.origin(
                nodes, true_edges, target
            )

            assert len(gold) == 1
            assert gold[0] in {
                ids[f"m{s}"] for s in range(3)
            }

            for condition in (
                "informative",
                "missing",
                "corrupted",
            ):
                if condition == "informative":
                    observed = true_edges
                elif condition == "missing":
                    observed = common
                else:
                    observed = worlds[(side+1) % 3]

                cid = hashlib.sha256(
                    f"{seed}|{fid}|{side}|{condition}".encode()
                ).hexdigest()[:16]

                x = {
                    "case_id": cid,
                    "family": fid,
                    "nodes": nodes,
                    "target": target,
                    "observed_edges": sorted(observed),
                }

                y = {
                    "case_id": cid,
                    "family": fid,
                    "side": str(side),
                    "condition": condition,
                    "gold": gold,
                    "true_edges": true_edges,
                }

                cases.append((x, y))

    return cases


# ==========================================================
# WORLD RECONSTRUCTION FROM VISIBLE DATA
# ==========================================================

def reconstruct_worlds(x, v71):
    nodes = x["nodes"]
    target = x["target"]

    target_time = nodes[target]["time"]
    target_claim = v71.parse(nodes[target]["text"])

    sinks = sorted(
        n for n in nodes
        if nodes[n]["time"] == target_time
        and v71.parse(nodes[n]["text"]) == target_claim
    )

    earlier = [
        n for n in nodes
        if nodes[n]["time"] < target_time
        and v71.parse(nodes[n]["text"]) == target_claim
    ]

    if not earlier:
        raise ValueError("No compatible relay")

    latest_time = max(nodes[n]["time"] for n in earlier)

    relays = sorted(
        n for n in earlier
        if nodes[n]["time"] == latest_time
    )

    observed = set(map(tuple, x["observed_edges"]))

    if len(sinks) == 1:
        return [sorted(observed)], []

    if len(relays) != len(sinks):
        raise ValueError("Relay / sink count mismatch")

    if len(sinks) not in (2, 3):
        raise ValueError("Unsupported DAG family")

    critical = list(itertools.product(relays, sinks))
    base = observed.difference(critical)

    worlds = [
        sorted(base | set(zip(relays, permutation)))
        for permutation in itertools.permutations(sinks)
    ]

    assert len(worlds) in (2, 6)

    return worlds, critical


# ==========================================================
# AS2: INDEPENDENT NOISY WITNESSES
# ==========================================================

def generate_witnesses(
    x, y, v71, seed,
    silent_rate=0.30,
    sensitivity=0.80,
    false_positive_rate=0.15,
):
    _, critical = reconstruct_worlds(x, v71)

    if not critical:
        return {}

    silent = rng(
        seed, x["family"], "availability"
    ).random() < silent_rate

    if silent:
        return {}

    true_edges = set(map(tuple, y["true_edges"]))
    result = {}

    for edge in critical:
        p = (
            sensitivity
            if edge in true_edges
            else false_positive_rate
        )

        result[edge] = tuple(
            int(
                rng(
                    seed,
                    x["family"],
                    y["side"],
                    *edge,
                    j
                ).random() < p
            )
            for j in range(3)
        )

    return result


def edge_features(x, edge, witness):
    a, b = edge

    observed = set(map(tuple, x["observed_edges"]))
    hits = witness.get(edge, (0, 0, 0))

    gap = (
        x["nodes"][b]["time"]
        - x["nodes"][a]["time"]
    )

    return np.array([
        float(edge in observed),
        float(bool(witness)),
        float(sum(hits)),
        float(hits[0]),
        float(hits[1]),
        float(hits[2]),
        min(gap / 10, 10),
    ], dtype=np.float64)


# ==========================================================
# AS1/AS2: LEARNED EDGE RELIABILITY
# ==========================================================

def fit_edge_models(data, v71, seed):
    X = []
    Y = []

    for x, y, witness in data:
        _, critical = reconstruct_worlds(x, v71)
        true_edges = set(map(tuple, y["true_edges"]))

        for edge in critical:
            X.append(edge_features(x, edge, witness))
            Y.append(int(edge in true_edges))

    X = np.asarray(X)
    Y = np.asarray(Y)

    assert len(set(Y)) == 2

    models = {}

    specs = {
        "evidence": [1, 2, 3, 4, 5, 6],
        "combined": list(range(7)),
    }

    for name, cols in specs.items():
        model = LogisticRegression(
            C=1,
            max_iter=1200,
            random_state=seed,
        )

        model.fit(X[:, cols], Y)
        models[name] = (model, cols)

    return models


def edge_probability(x, edge, witness, models, method):
    if method == "observed":
        return float(
            edge in set(map(tuple, x["observed_edges"]))
        )

    model, columns = models[method]
    features = edge_features(x, edge, witness)

    return float(
        model.predict_proba(
            features[columns][None, :]
        )[0, 1]
    )


def audit_edges(data, v71, models, seed, split):
    rows = []

    for x, y, witness in data:
        _, critical = reconstruct_worlds(x, v71)

        truth = set(map(tuple, y["true_edges"]))
        observed = set(map(tuple, x["observed_edges"]))

        for edge in critical:
            is_true = edge in truth
            is_observed = edge in observed

            if is_true and is_observed:
                category = "TP_observed"
            elif is_true:
                category = "Missing_true"
            elif is_observed:
                category = "False_observed"
            else:
                category = "TN_unobserved"

            for method in (
                "observed",
                "evidence",
                "combined",
            ):
                rows.append({
                    "split": split,
                    "seed": seed,
                    "case_id": x["case_id"],
                    "family": y["family"],
                    "condition": y["condition"],
                    "method": method,
                    "category": category,
                    "gold": int(is_true),
                    "prob": edge_probability(
                        x, edge, witness, models, method
                    ),
                    "has_witness": int(bool(witness)),
                })

    return rows


def select_edge_threshold(rows, method):
    group = [
        r for r in rows
        if r["method"] == method
    ]

    y = np.asarray([r["gold"] for r in group])
    p = np.asarray([r["prob"] for r in group])

    scores = []

    for t in np.linspace(0.05, 0.95, 19):
        f1 = f1_score(
            y, p >= t,
            zero_division=0
        )

        scores.append((
            f1,
            -abs(t - 0.5),
            float(t),
        ))

    return max(scores)[-1]


def ece(y, p, bins=10):
    total = 0.0

    for j in range(bins):
        lo = j / bins
        hi = (j+1) / bins

        mask = (p >= lo) & (
            p < hi if j < bins-1 else p <= hi
        )

        if mask.any():
            total += mask.mean() * abs(
                y[mask].mean() - p[mask].mean()
            )

    return float(total)


def edge_metrics(rows, thresholds):
    result = []

    groups = grouped(
        rows,
        ("split", "seed", "condition", "method")
    )

    categories = (
        "TP_observed",
        "Missing_true",
        "False_observed",
        "TN_unobserved",
    )

    for (split, seed, condition, method), group in groups.items():
        y = np.asarray([
            r["gold"] for r in group
        ])
        p = np.asarray([
            r["prob"] for r in group
        ])

        threshold = thresholds[method]
        predicted = p >= threshold

        by_category = {
            name: [
                r for r in group
                if r["category"] == name
            ]
            for name in categories
        }

        def category_rate(name):
            return mean_rate(
                by_category[name],
                lambda r: r["prob"] >= threshold
            )

        result.append({
            "split": split,
            "seed": seed,
            "condition": condition,
            "method": method,
            "n": len(group),
            "ap": (
                average_precision_score(y, p)
                if len(set(y)) == 2
                else float("nan")
            ),
            "f1": f1_score(
                y, predicted, zero_division=0
            ),
            "brier": brier_score_loss(y, p),
            "ece": ece(y, p),
            "threshold": threshold,
            "tp_recall": category_rate("TP_observed"),
            "missing_recall": category_rate("Missing_true"),
            "false_edge_accept_rate": category_rate(
                "False_observed"
            ),
            "tn_false_accept_rate": category_rate(
                "TN_unobserved"
            ),
            "witness_coverage": mean_rate(
                group,
                lambda r: r["has_witness"]
            ),
        })

    return result


# ==========================================================
# AS3: POSSIBLE-WORLD ORIGIN POSTERIOR
# ==========================================================

def compute_posterior(
    x, witness, v71, models, temperature=1.0
):
    worlds, critical = reconstruct_worlds(x, v71)

    if len(worlds) == 1:
        origins = tuple(v71.origin(
            x["nodes"], worlds[0], x["target"]
        ))
        return (
            {origins: 1.0},
            {tuple(e): 1.0 for e in worlds[0]},
        )

    probabilities = {
        edge: np.clip(
            edge_probability(
                x, edge, witness, models, "combined"
            ),
            1e-6,
            1 - 1e-6,
        )
        for edge in critical
    }

    log_scores = []

    for world in worlds:
        existing = set(map(tuple, world))
        score = 0.0

        for edge in critical:
            p = probabilities[edge]
            score += (
                math.log(p)
                if edge in existing
                else math.log1p(-p)
            )

        log_scores.append(score / temperature)

    scores = np.asarray(log_scores)
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()

    origin_posterior = defaultdict(float)
    edge_posterior = defaultdict(float)

    for world, weight in zip(worlds, weights):
        origins = tuple(sorted(v71.origin(
            x["nodes"], world, x["target"]
        )))

        origin_posterior[origins] += float(weight)

        for edge in world:
            edge_posterior[tuple(edge)] += float(weight)

    return (
        dict(origin_posterior),
        dict(edge_posterior),
    )


def credible_origin_set(posterior, target_mass=0.90):
    ranked = sorted(
        posterior.items(),
        key=lambda z: (-z[1], z[0])
    )

    selected = set()
    mass = 0.0

    for origins, probability in ranked:
        selected.update(origins)
        mass += probability

        if mass >= target_mass - 1e-12:
            break

    return sorted(selected)


def posterior_row(
    x, y, witness,
    v71, models, temperature,
    seed, dataset
):
    posterior, _ = compute_posterior(
        x, witness, v71, models, temperature
    )

    ranking = sorted(
        posterior.items(),
        key=lambda z: (-z[1], z[0])
    )

    best, confidence = ranking[0]
    gold = tuple(sorted(y["gold"]))

    candidates = credible_origin_set(posterior)

    return {
        "seed": seed,
        "dataset": dataset,
        "case_id": x["case_id"],
        "family": y["family"],
        "condition": y["condition"],
        "side": y["side"],
        "method": "world_posterior",
        "gold": "|".join(gold),
        "prediction": "|".join(best),
        "exact": int(best == gold),
        "confidence": float(confidence),
        "has_witness": int(bool(witness)),
        "candidate": "|".join(candidates),
        "candidate_size": len(candidates),
        "candidate_hit": int(
            set(gold).issubset(candidates)
        ),
    }


def tune_temperature(val, v71, models):
    temperatures = (
        0.5, 0.75, 1.0, 1.5,
        2.0, 3.0, 5.0,
    )

    best = None

    for temperature in temperatures:
        losses = []

        for x, y, witness in val:
            posterior, _ = compute_posterior(
                x, witness, v71,
                models, temperature
            )

            probability = posterior.get(
                tuple(sorted(y["gold"])), 0.0
            )

            losses.append(
                -math.log(max(probability, 1e-9))
            )

        key = (
            float(np.mean(losses)),
            abs(temperature - 1),
        )

        if best is None or key < best[0]:
            best = (key, temperature)

    return best[1]


def calibrate_threshold(rows, target_risk):
    best = None

    for threshold in np.linspace(
        0.5, 1.000001, 201
    ):
        answered = [
            r for r in rows
            if r["confidence"] >= threshold
        ]

        coverage = len(answered) / len(rows)

        risk = (
            1 - mean_rate(
                answered, lambda r: r["exact"]
            )
            if answered else 0.0
        )

        if risk <= target_risk:
            key = (
                coverage,
                -risk,
                -threshold,
            )

            if best is None or key > best[0]:
                best = (key, float(threshold))

    return best[1] if best else 1.000001


def apply_decision(rows, threshold):
    for r in rows:
        if r["confidence"] >= threshold:
            r["action"] = "ANSWER"
        elif (
            r["has_witness"]
            and r["candidate_size"] > 1
        ):
            r["action"] = "CANDIDATE_SET"
        else:
            r["action"] = "ABSTAIN"

    return rows


# ==========================================================
# AS4: END-TO-END GRAPH NEURAL RANKER
# ==========================================================

def build_neural_data(
    ap, data, vectorizer, max_nodes,
    edge_models, v71
):
    xs = [x for x, y, w in data]

    labels = {
        x["case_id"]: y
        for x, y, w in data
    }

    X, observed, mask, gold, info = ap.build_features(
        xs, labels, vectorizer, max_nodes
    )

    degree = np.stack([
        z["degree"] for z in info
    ]).astype(np.float32)

    predicted = np.zeros_like(observed)

    for i, (x, y, witness) in enumerate(data):
        _, edge_post = compute_posterior(
            x, witness, v71, edge_models
        )

        idx = {
            n: j for j, n in enumerate(info[i]["ids"])
        }

        for (a, b), probability in edge_post.items():
            predicted[i, idx[a], idx[b]] = probability

    return {
        "X": X,
        "observed": observed,
        "predicted": predicted,
        "mask": mask,
        "gold": gold,
        "degree": degree,
        "info": info,
    }


def fit_gnns(
    ap, training, validation,
    vectorizer, max_nodes,
    edge_models, v71,
    seed, epochs, batch, device
):
    data = {
        "train": build_neural_data(
            ap, training, vectorizer, max_nodes,
            edge_models, v71
        ),
        "val": build_neural_data(
            ap, validation, vectorizer, max_nodes,
            edge_models, v71
        ),
    }

    specifications = [
        ("text", "text"),
        ("degree", "degree"),
        ("observed_gnn", "graph"),
        ("posterior_gnn", "graph"),
    ]

    models = {}

    for j, (name, mode) in enumerate(specifications):

        def extract(split):
            d = data[split]

            adj = (
                d["predicted"]
                if name == "posterior_gnn"
                else d["observed"]
            )

            return (
                d["X"],
                adj,
                d["mask"],
                d["gold"],
                d["degree"],
            )

        train = extract("train")
        val = extract("val")

        if name == "observed_gnn":
            def clean_only(split, values):
                indices = [
                    i for i, z in enumerate(data[split]["info"])
                    if z["condition"] in (
                        "informative",
                        "uninformative",
                    )
                ]
                return tuple(v[indices] for v in values)

            train = clean_only("train", train)
            val = clean_only("val", val)

        model, score = ap.fit(
            mode,
            train,
            val,
            seed+j,
            epochs,
            batch,
            0.0015,
            device,
        )

        models[name] = model

        print(
            f"[FIT] seed={seed} {name} "
            f"best_val={score:.4f}",
            flush=True
        )

    return models


def neural_predictions(
    ap, data, edge_models, neural_models,
    vectorizer, max_nodes, v71,
    seed, dataset_name, device, batch,
    thresholds
):
    d = build_neural_data(
        ap, data, vectorizer, max_nodes,
        edge_models, v71
    )

    results = []

    for name, model in neural_models.items():
        adjacency = (
            d["predicted"]
            if name == "posterior_gnn"
            else d["observed"]
        )

        prediction, confidence = ap.evaluate_model(
            model,
            (
                d["X"],
                adjacency,
                d["mask"],
                d["gold"],
                d["degree"],
            ),
            device,
            batch,
        )

        for i, (x, y, witness) in enumerate(data):
            predicted_id = d["info"][i]["ids"][
                int(prediction[i])
            ]

            row = {
                "seed": seed,
                "dataset": dataset_name,
                "case_id": x["case_id"],
                "family": y["family"],
                "condition": y["condition"],
                "side": y["side"],
                "method": name,
                "gold": "|".join(sorted(y["gold"])),
                "prediction": predicted_id,
                "exact": int(
                    len(y["gold"]) == 1
                    and predicted_id == y["gold"][0]
                ),
                "confidence": float(confidence[i]),
                "has_witness": int(bool(witness)),
                "candidate": "",
                "candidate_size": 0,
                "candidate_hit": 0,
            }

            row["action"] = (
                "ANSWER"
                if row["confidence"] >= thresholds[name]
                else "ABSTAIN"
            )

            results.append(row)

    return results


def tune_neural_thresholds(
    ap, val, edge_models, neural_models,
    vectorizer, max_nodes, v71,
    seed, device, batch, target_risk
):
    preliminary = neural_predictions(
        ap, val, edge_models, neural_models,
        vectorizer, max_nodes, v71,
        seed, "val", device, batch,
        {name: 0 for name in neural_models},
    )

    return {
        name: calibrate_threshold(
            [
                r for r in preliminary
                if r["method"] == name
            ],
            target_risk
        )
        for name in neural_models
    }


# ==========================================================
# REPORTING
# ==========================================================

def summarize(rows):
    result = []

    groups = grouped(
        rows,
        ("seed", "dataset", "condition", "method")
    )

    for (seed, dataset, condition, method), group in groups.items():
        answered = [
            r for r in group
            if r["action"] == "ANSWER"
        ]

        sets = [
            r for r in group
            if r["action"] == "CANDIDATE_SET"
        ]

        ranked = sorted(
            group,
            key=lambda r: -r["confidence"]
        )

        errors = np.array([
            1 - r["exact"]
            for r in ranked
        ])

        aurc = float(np.mean(
            np.cumsum(errors) /
            np.arange(1, len(group)+1)
        ))

        result.append({
            "seed": seed,
            "dataset": dataset,
            "condition": condition,
            "method": method,
            "cases": len(group),
            "exact": mean_rate(
                group, lambda r: r["exact"]
            ),
            "answer_coverage": len(answered) / len(group),
            "selective_risk": (
                1 - mean_rate(
                    answered, lambda r: r["exact"]
                )
                if answered else float("nan")
            ),
            "set_coverage": len(sets) / len(group),
            "set_recall": mean_rate(
                sets, lambda r: r["candidate_hit"]
            ),
            "mean_set_size": mean_rate(
                sets, lambda r: r["candidate_size"]
            ),
            "abstention": mean_rate(
                group,
                lambda r: r["action"] == "ABSTAIN"
            ),
            "aurc": aurc,
        })

    return result


def family_bootstrap(rows, nboot=1200):
    results = []

    groups = grouped(
        rows,
        ("seed", "dataset", "condition", "method")
    )

    for (seed, dataset, condition, method), group in groups.items():
        families = grouped(group, ("family",))
        keys = list(families)

        generator = rng(
            "bootstrap", seed, dataset, condition, method
        )

        means = []

        for _ in range(nboot):
            selected = [
                families[keys[
                    generator.randrange(len(keys))
                ]]
                for _ in keys
            ]

            sampled = [
                r
                for block in selected
                for r in block
            ]

            means.append(
                mean_rate(
                    sampled, lambda r: r["exact"]
                )
            )

        results.append({
            "seed": seed,
            "dataset": dataset,
            "condition": condition,
            "method": method,
            "families": len(keys),
            "exact": mean_rate(
                group, lambda r: r["exact"]
            ),
            "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)),
        })

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        default="results/mug_e7ao/data"
    )
    parser.add_argument(
        "--out",
        default="results/mug_e7as"
    )
    parser.add_argument(
        "--seeds",
        default="1109,1117,1123,1139,1151"
    )
    parser.add_argument(
        "--ood-families",
        type=int, default=45
    )
    parser.add_argument(
        "--epochs",
        type=int, default=18
    )
    parser.add_argument(
        "--batch",
        type=int, default=48
    )
    parser.add_argument(
        "--target-risk",
        type=float, default=0.10
    )
    parser.add_argument(
        "--silent-rate",
        type=float, default=0.30
    )
    parser.add_argument(
        "--device",
        default="cpu"
    )

    args = parser.parse_args()

    seeds = [
        int(s.strip())
        for s in args.seeds.split(",")
        if s.strip()
    ]

    assert len(set(seeds)) == len(seeds)
    assert 0 <= args.target_risk <= 1

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    v71 = load_module(
        "v71_as",
        "68_mug_e7ao_v71.py"
    )

    ap = load_module(
        "ap_as",
        "69_mug_e7ap_learned_reasoning.py"
    )

    original = {
        split: load_data(
            ROOT / args.data_dir, split
        )
        for split in ("train", "val", "test")
    }

    family_sets = {
        split: {
            y["family"] for x, y in records
        }
        for split, records in original.items()
    }

    assert family_sets["train"].isdisjoint(
        family_sets["val"]
    )
    assert family_sets["train"].isdisjoint(
        family_sets["test"]
    )
    assert family_sets["val"].isdisjoint(
        family_sets["test"]
    )

    ood = generate_ood(
        v71,
        args.ood_families,
        987654
    )

    print(
        "[DATA]",
        {k: len(v) for k, v in original.items()},
        "OOD:", len(ood),
        flush=True
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=128,
        sublinear_tf=True,
    )

    vectorizer.fit([
        node["text"]
        for x, y in original["train"]
        for node in x["nodes"].values()
    ])

    max_nodes = max(
        len(x["nodes"])
        for dataset in list(original.values()) + [ood]
        for x, y in dataset
    )

    all_predictions = []
    all_edges = []
    all_edge_metrics = []
    calibration = []

    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(4)

        print(
            f"\n========== RUN SEED {seed} ==========",
            flush=True
        )

        def prepare(dataset):
            return [
                (
                    x,
                    y,
                    generate_witnesses(
                        x, y, v71, seed,
                        args.silent_rate
                    )
                )
                for x, y in dataset
            ]

        train = prepare(original["train"])
        val = prepare(original["val"])
        test = prepare(original["test"])
        ood_test = prepare(ood)

        edge_models = fit_edge_models(
            train, v71, seed
        )

        val_edges = audit_edges(
            val, v71, edge_models, seed, "val"
        )

        edge_thresholds = {
            method: select_edge_threshold(
                val_edges, method
            )
            for method in (
                "observed",
                "evidence",
                "combined"
            )
        }

        for split, dataset in (
            ("test", test),
            ("ood", ood_test),
        ):
            edge_rows = audit_edges(
                dataset,
                v71,
                edge_models,
                seed,
                split
            )

            all_edges.extend(edge_rows)

            all_edge_metrics.extend(
                edge_metrics(
                    edge_rows,
                    edge_thresholds
                )
            )

        temperature = tune_temperature(
            val, v71, edge_models
        )

        validation_posterior = [
            posterior_row(
                x, y, witness,
                v71, edge_models, temperature,
                seed, "val"
            )
            for x, y, witness in val
        ]

        posterior_threshold = calibrate_threshold(
            validation_posterior,
            args.target_risk
        )

        neural_models = fit_gnns(
            ap,
            train,
            val,
            vectorizer,
            max_nodes,
            edge_models,
            v71,
            seed,
            args.epochs,
            args.batch,
            args.device,
        )

        neural_thresholds = tune_neural_thresholds(
            ap,
            val,
            edge_models,
            neural_models,
            vectorizer,
            max_nodes,
            v71,
            seed,
            args.device,
            args.batch,
            args.target_risk,
        )

        calibration.append({
            "seed": seed,
            "temperature": temperature,
            "posterior_threshold": posterior_threshold,
            **{
                f"{name}_threshold": t
                for name, t in neural_thresholds.items()
            },
        })

        for split, dataset in (
            ("test", test),
            ("ood", ood_test),
        ):
            posterior_rows = [
                posterior_row(
                    x, y, witness,
                    v71,
                    edge_models,
                    temperature,
                    seed,
                    split,
                )
                for x, y, witness in dataset
            ]

            apply_decision(
                posterior_rows,
                posterior_threshold
            )

            neural_rows = neural_predictions(
                ap,
                dataset,
                edge_models,
                neural_models,
                vectorizer,
                max_nodes,
                v71,
                seed,
                split,
                args.device,
                args.batch,
                neural_thresholds,
            )

            symbolic_rows = []

            for x, y, witness in dataset:
                guesses = v71.origin(
                    x["nodes"],
                    x["observed_edges"],
                    x["target"]
                )

                guess = (
                    guesses[0]
                    if len(guesses) == 1
                    else ""
                )

                symbolic_rows.append({
                    "seed": seed,
                    "dataset": split,
                    "case_id": x["case_id"],
                    "family": y["family"],
                    "condition": y["condition"],
                    "side": y["side"],
                    "method": "symbolic_observed",
                    "gold": "|".join(sorted(y["gold"])),
                    "prediction": guess,
                    "exact": int(guesses == y["gold"]),
                    "confidence": float(bool(guess)),
                    "has_witness": int(bool(witness)),
                    "candidate": "",
                    "candidate_size": 0,
                    "candidate_hit": 0,
                    "action": (
                        "ANSWER" if guess else "ABSTAIN"
                    ),
                })

            all_predictions.extend(
                posterior_rows
                + neural_rows
                + symbolic_rows
            )

        print(
            f"[RUN DONE] seed={seed}",
            flush=True
        )

        # Checkpoint reports after each seed.
        save_csv(
            out / "as_predictions.csv",
            all_predictions
        )
        save_csv(
            out / "as_edge_predictions.csv",
            all_edges
        )
        save_csv(
            out / "as_edge_metrics.csv",
            all_edge_metrics
        )
        save_csv(
            out / "as_calibration.csv",
            calibration
        )

    summaries = summarize(all_predictions)
    bootstraps = family_bootstrap(all_predictions)

    save_csv(
        out / "as_summary.csv",
        summaries
    )
    save_csv(
        out / "as_bootstrap.csv",
        bootstraps
    )

    pairs = []

    informative = [
        r for r in all_predictions
        if r["condition"] == "informative"
    ]

    groups = grouped(
        informative,
        ("seed", "dataset", "method", "family")
    )

    for (seed, dataset, method, family), group in groups.items():
        pairs.append({
            "seed": seed,
            "dataset": dataset,
            "method": method,
            "family": family,
            "n": len(group),
            "all_correct": int(
                all(r["exact"] for r in group)
            ),
        })

    save_csv(
        out / "as_pairs.csv",
        pairs
    )

    cross_seed = []

    groups = grouped(
        summaries,
        ("dataset", "condition", "method")
    )

    for (dataset, condition, method), group in groups.items():
        exact = np.array([
            r["exact"] for r in group
        ])

        coverage = np.array([
            r["answer_coverage"]
            for r in group
        ])

        cross_seed.append({
            "dataset": dataset,
            "condition": condition,
            "method": method,
            "seeds": len(group),
            "exact_mean": float(exact.mean()),
            "exact_sd": (
                float(exact.std(ddof=1))
                if len(exact) > 1 else 0.0
            ),
            "coverage_mean": float(coverage.mean()),
            "coverage_sd": (
                float(coverage.std(ddof=1))
                if len(coverage) > 1 else 0.0
            ),
        })

    save_csv(
        out / "as_cross_seed.csv",
        cross_seed
    )

    print("\n========== CROSS-SEED PERFORMANCE ==========")

    for r in cross_seed:
        print(r, flush=True)

    print("\n========== OOD COUNTERFACTUAL GROUPS ==========")

    ood_pairs = [
        r for r in pairs
        if r["dataset"] == "ood"
    ]

    for (_, method), group in grouped(
        ood_pairs,
        ("dataset", "method")
    ).items():
        print(
            method,
            "all_correct=",
            round(mean_rate(
                group,
                lambda r: r["all_correct"]
            ), 4),
            "families=", len(group),
            flush=True
        )

    print("\nIMPORTANT LIMITATIONS:")
    print("- V7.1 remains a synthetic numeric task.")
    print("- OOD tests three-way matching, not arbitrary DAGs.")
    print("- Witnesses are synthetic noisy measurements.")
    print("- Same original V7.1 families across seeds.")
    print("- Validation risk is empirical, not guaranteed.")
    print("- Posterior graph weights are approximate.")
    print("- No real-world NLI evaluation is claimed.")

    print("\n[DONE] E7-AS", flush=True)


if __name__ == "__main__":
    main()
