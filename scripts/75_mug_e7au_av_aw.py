#!/usr/bin/env python3
"""
E7-AU / AV / AW
================

AU:
  Conflict-aware edge denoising
  Missing-edge recovery and false-edge rejection
  Constrained possible-world reconstruction

AV:
  World Posterior vs learned GraphSAGE
  Two-branch ID and three-branch OOD
  New asymmetric DAG with multiple origin labels
  Pairwise incremental-value audit

AW:
  Separate tuning and calibration families
  Family-level conformal origin candidate sets
  ANSWER / CANDIDATE_SET / ABSTAIN
  Coverage, selective risk, set recall, set size

Controlled numeric synthetic benchmark only.

The predictor does not receive true_edges, gold,
condition, or stored possible_edge_sets.
"""

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import random
import time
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


def module(filename, name):
    path = ROOT / "scripts" / filename
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(
        name, path
    )
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


V71 = module("68_mug_e7ao_v71.py", "v71_au")
AP = module("69_mug_e7ap_learned_reasoning.py", "ap_au")
AS = module("73_mug_e7as_robustness.py", "as_au")


def random_from(*args):
    digest = hashlib.sha256(
        "|".join(map(str, args)).encode()
    ).digest()
    return random.Random(
        int.from_bytes(digest[:8], "big")
    )


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def group(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def average(values):
    values = list(values)
    if not values:
        return float("nan")
    return float(np.mean(values))


def visible(raw):
    """Only these fields may reach the inference models."""
    x = {
        k: raw[k]
        for k in (
            "case_id", "nodes", "target",
            "observed_edges"
        )
    }
    if "family" in raw:
        x["family"] = raw["family"]
    if "relay_slots" in raw:
        x["relay_slots"] = raw["relay_slots"]
    return x


def read_id(split):
    root = ROOT / "results/mug_e7ao/data"
    xs = json.loads(
        (root / f"v71_{split}_inputs.json").read_text()
    )
    ys = {
        y["case_id"]: y
        for y in json.loads(
            (root / f"v71_{split}_labels.json").read_text()
        )
    }
    return [(visible(x), ys[x["case_id"]]) for x in xs]


# ==========================================================
# NEW ASYMMETRIC MULTI-ORIGIN DAG
# ==========================================================

def generate_multi(families, seed):
    """
    Three branches, nonidentical internal path lengths.

    Two independently mutated branches contribute
    to the target. The gold answer is a SET of
    two first unsupported mutation origins.

    Every candidate world has two relay edges into T
    and one into D. Three matching worlds exist.
    """
    output = []

    for fid in range(families):
        r = random_from("multi", seed, fid)
        family = f"MULTI_{fid:05d}"

        u = r.randint(5, 30)
        p = r.randint(5, 35)
        correct = u * p
        wrong = correct + r.randint(2, 17)

        roles = {}

        def add(name, t, text):
            roles[name] = {
                "time": t,
                "text": text
            }

        add("u", 0, f"Units: {u}. Ledger entry.")
        add("p", 0, f"Price: {p}. Contract entry.")
        add(
            "merge", 1,
            f"Revenue: {correct}. Joint computation."
        )

        common = [
            ("u", "merge"),
            ("p", "merge")
        ]

        last = []
        mutation = []

        # Different path lengths, same final relay time.
        lengths = r.sample([1, 2, 3, 4, 5], 3)

        for side, length in enumerate(lengths):
            m = f"m{side}"
            mutation.append(m)

            add(
                m, 2,
                f"Revenue: {wrong}. Revised forecast."
            )
            common.append(("merge", m))

            previous = m

            for j in range(length-1):
                name = f"r{side}_{j}"
                t = 3 + j
                add(
                    name, t,
                    f"Revenue: {wrong}. Forwarded report."
                )
                common.append((previous, name))
                previous = name

            tail = f"tail{side}"
            add(
                tail, 8,
                f"Revenue: {wrong}. Forwarded report."
            )
            common.append((previous, tail))
            last.append(tail)

        add(
            "ctxT", 0,
            "Context: external target report."
        )
        add(
            "ctxD", 0,
            "Context: external decoy report."
        )

        add(
            "T", 9,
            f"Revenue: {wrong}. Final consolidated report."
        )
        add(
            "D", 9,
            f"Revenue: {wrong}. Final consolidated report."
        )

        common += [
            ("ctxT", "T"),
            ("ctxD", "D"),
        ]

        for j in range(r.randint(1, 5)):
            a, b = f"x{j}a", f"x{j}b"
            add(a, 0, f"Context: independent note {j}.")
            add(b, 1, f"Context: unrelated follow-up {j}.")
            common.append((a, b))

        names = list(roles)
        aliases = [f"n{i:03d}" for i in range(len(names))]
        r.shuffle(aliases)
        ren = dict(zip(names, aliases))

        nodes = {
            ren[k]: v
            for k, v in roles.items()
        }

        base = {
            (ren[a], ren[b])
            for a, b in common
        }

        target = ren["T"]
        decoy = ren["D"]

        true_worlds = []

        for excluded in range(3):
            edges = set(base)

            for side in range(3):
                sink = (
                    decoy if side == excluded
                    else target
                )
                edges.add((ren[last[side]], sink))

            true_worlds.append(sorted(edges))

        for side, true_edges in enumerate(true_worlds):
            gold = sorted(
                V71.origin(nodes, true_edges, target)
            )
            assert len(gold) == 2, gold

            for condition in (
                "informative", "missing", "corrupted"
            ):
                if condition == "informative":
                    observed = true_edges
                elif condition == "missing":
                    observed = sorted(base)
                else:
                    observed = true_worlds[(side + 1) % 3]

                case_id = hashlib.sha256(
                    f"{family}|{side}|{condition}|{seed}".encode()
                ).hexdigest()[:16]

                x = {
                    "case_id": case_id,
                    "family": family,
                    "nodes": nodes,
                    "target": target,
                    "observed_edges": observed,
                    "relay_slots": {
                        target: 2,
                        decoy: 1
                    }
                }

                y = {
                    "case_id": case_id,
                    "family": family,
                    "side": str(side),
                    "condition": condition,
                    "gold": gold,
                    "true_edges": true_edges
                }

                output.append((x, y))

    return output


# ==========================================================
# GENERIC CONSTRAINED WORLD RECONSTRUCTION
# ==========================================================

def candidate_worlds(x):
    """
    Reconstruct candidate relay/sink assignments
    using visible text, time, and public constraints.

    No gold, true_edges, condition or precomputed
    possible_edge_sets are used.
    """
    nodes = x["nodes"]
    target = x["target"]

    target_time = nodes[target]["time"]
    target_claim = V71.parse(nodes[target]["text"])

    sinks = sorted([
        n for n in nodes
        if nodes[n]["time"] == target_time
        and V71.parse(nodes[n]["text"]) == target_claim
    ])

    candidates = [
        n for n in nodes
        if nodes[n]["time"] < target_time
        and V71.parse(nodes[n]["text"]) == target_claim
    ]

    if not candidates:
        raise ValueError(
            "No compatible provenance relay"
        )

    latest = max(
        nodes[n]["time"] for n in candidates
    )

    relays = sorted([
        n for n in candidates
        if nodes[n]["time"] == latest
    ])

    observed = set(map(tuple, x["observed_edges"]))

    if len(relays) == 1:
        return [sorted(observed)], []

    if len(sinks) not in (2, 3):
        raise ValueError(
            f"Unsupported sink count: {len(sinks)}"
        )

    slots = x.get(
        "relay_slots",
        {sink: 1 for sink in sinks}
    )

    if set(slots) != set(sinks):
        raise ValueError("Invalid public relay slots")

    if sum(slots.values()) != len(relays):
        raise ValueError("Relay capacity mismatch")

    critical = list(
        itertools.product(relays, sinks)
    )

    base = observed.difference(critical)
    worlds = []

    for assignment in itertools.product(
        sinks, repeat=len(relays)
    ):
        counts = {
            sink: assignment.count(sink)
            for sink in sinks
        }

        if counts != slots:
            continue

        world = sorted(
            base | set(zip(relays, assignment))
        )
        worlds.append(world)

    if not worlds:
        raise RuntimeError("No feasible graph worlds")

    # All worlds have matching degree sequences.
    d0 = V71.degrees(nodes, worlds[0])

    for world in worlds[1:]:
        assert V71.degrees(nodes, world) == d0

    return worlds, critical


# ==========================================================
# SYNTHETIC INDEPENDENT EVIDENCE
# ==========================================================

def make_witness(x, y, seed, silence=.30):
    _, critical = candidate_worlds(x)

    if not critical:
        return {}

    family = y["family"]
    side = y["side"]

    available = (
        random_from(
            seed, family, "availability"
        ).random() >= silence
    )

    if not available:
        return {}

    truth = set(map(tuple, y["true_edges"]))

    sensitivities = (.90, .75, .80)
    false_rates = (.07, .20, .15)

    witness = {}

    for edge in critical:
        hits = []

        for channel in range(3):
            probability = (
                sensitivities[channel]
                if edge in truth
                else false_rates[channel]
            )

            hit = random_from(
                seed, family, side,
                edge[0], edge[1], channel
            ).random() < probability

            hits.append(int(hit))

        witness[edge] = tuple(hits)

    return witness


def features(x, edge, witness):
    a, b = edge

    observed = set(map(tuple, x["observed_edges"]))
    obs = int(edge in observed)

    available = bool(witness)
    hits = witness.get(edge, (0, 0, 0))
    n = sum(hits)

    negative_conflict = int(
        available and obs and n == 0
    )

    positive_conflict = int(
        available and not obs and n >= 2
    )

    gap = (
        x["nodes"][b]["time"]
        - x["nodes"][a]["time"]
    )

    return np.array([
        obs,
        int(available),
        hits[0],
        hits[1],
        hits[2],
        n / 3,
        negative_conflict,
        positive_conflict,
        float(gap) / 10,
    ], dtype=np.float64)


# ==========================================================
# AU: CONFLICT-AWARE EDGE LEARNING
# ==========================================================

def fit_edges(train, seed):
    X = []
    Y = []
    W = []

    for x, y, witness in train:
        _, critical = candidate_worlds(x)

        true_edges = set(
            map(tuple, y["true_edges"])
        )

        observed = set(
            map(tuple, x["observed_edges"])
        )

        for edge in critical:
            is_true = edge in true_edges
            is_observed = edge in observed

            X.append(features(x, edge, witness))
            Y.append(int(is_true))

            # Cost-sensitive emphasis:
            # missing true positives and observed false edges.
            weight = (
                2.0 if is_true and not is_observed
                else 4.0 if not is_true and is_observed
                else 1.0
            )
            W.append(weight)

    X = np.asarray(X)
    Y = np.asarray(Y)

    assert len(set(Y)) == 2

    models = {}

    configurations = {
        "observed": None,
        "evidence": [1, 2, 3, 4, 5, 8],
        "combined": [0, 1, 2, 3, 4, 5, 8],
        "conflict": list(range(9))
    }

    for name, cols in configurations.items():
        if cols is None:
            continue

        model = LogisticRegression(
            C=.7,
            max_iter=1800,
            random_state=seed
        )

        model.fit(
            X[:, cols],
            Y,
            sample_weight=np.asarray(W)
        )

        models[name] = (model, cols)

    return models


def edge_probability(x, edge, witness, models, method):
    if method == "observed":
        return float(
            edge in set(map(tuple, x["observed_edges"]))
        )

    model, cols = models[method]
    f = features(x, edge, witness)

    return float(
        model.predict_proba(
            f[cols][None, :]
        )[0, 1]
    )


def edge_predictions(data, models, dataset, seed):
    result = []

    for x, y, witness in data:
        _, critical = candidate_worlds(x)

        true_edges = set(
            map(tuple, y["true_edges"])
        )

        observed = set(
            map(tuple, x["observed_edges"])
        )

        for edge in critical:
            gold = int(edge in true_edges)
            obs = int(edge in observed)

            category = (
                "TP_observed" if gold and obs
                else "Missing_true" if gold
                else "False_observed" if obs
                else "TN_unobserved"
            )

            for method in (
                "observed",
                "evidence",
                "combined",
                "conflict"
            ):
                result.append({
                    "dataset": dataset,
                    "seed": seed,
                    "family": y["family"],
                    "case_id": x["case_id"],
                    "condition": y["condition"],
                    "method": method,
                    "category": category,
                    "gold": gold,
                    "prob": edge_probability(
                        x, edge, witness, models, method
                    ),
                    "has_witness": int(bool(witness))
                })

    return result


def tune_edge_threshold(rows, method, min_recall=.85):
    subset = [
        r for r in rows if r["method"] == method
    ]

    candidates = []

    for t in np.linspace(.05, .95, 91):
        missing = [
            r for r in subset
            if r["category"] == "Missing_true"
        ]

        false = [
            r for r in subset
            if r["category"] == "False_observed"
        ]

        recall = average(
            r["prob"] >= t for r in missing
        )

        false_accept = average(
            r["prob"] >= t for r in false
        )

        if np.isnan(recall):
            recall = 0

        if np.isnan(false_accept):
            false_accept = 1

        # Choose lowest false acceptance while
        # retaining the minimum missing-edge recall.
        if recall >= min_recall:
            candidates.append((
                false_accept,
                -recall,
                -t,
                float(t)
            ))

    if candidates:
        return min(candidates)[-1]

    return .5


def edge_audit(rows, thresholds):
    summary = []

    groups = group(
        rows,
        ("dataset", "seed", "condition", "method")
    )

    categories = (
        "TP_observed",
        "Missing_true",
        "False_observed",
        "TN_unobserved"
    )

    for key, subset in groups.items():
        dataset, seed, condition, method = key
        threshold = thresholds[method]

        y = np.array([
            r["gold"] for r in subset
        ])
        p = np.array([
            r["prob"] for r in subset
        ])

        detail = {}

        for category in categories:
            rows_cat = [
                r for r in subset
                if r["category"] == category
            ]

            detail[category] = average(
                r["prob"] >= threshold
                for r in rows_cat
            )

        summary.append({
            "dataset": dataset,
            "seed": seed,
            "condition": condition,
            "method": method,
            "n": len(subset),
            "ap": (
                float(average_precision_score(y, p))
                if len(set(y)) == 2 else float("nan")
            ),
            "f1": float(f1_score(
                y, p >= threshold, zero_division=0
            )),
            "brier": float(brier_score_loss(y, p)),
            "tp_recall": detail["TP_observed"],
            "missing_recall": detail["Missing_true"],
            "false_edge_accept": detail["False_observed"],
            "false_edge_reject": (
                1 - detail["False_observed"]
                if not np.isnan(
                    detail["False_observed"]
                ) else float("nan")
            ),
            "tn_false_accept": detail["TN_unobserved"],
            "threshold": threshold
        })

    return summary


# ==========================================================
# WORLD POSTERIOR / STRUCTURAL CONSTRAINTS
# ==========================================================

def posterior(x, witness, models, temp, method="conflict"):
    worlds, critical = candidate_worlds(x)

    if len(worlds) == 1:
        gold_set = tuple(sorted(
            V71.origin(
                x["nodes"], worlds[0], x["target"]
            )
        ))
        return {gold_set: 1.0}, {
            tuple(e): 1.0
            for e in worlds[0]
        }

    edge_probs = {
        edge: float(np.clip(
            edge_probability(
                x, edge, witness, models, method
            ),
            1e-5, 1 - 1e-5
        ))
        for edge in critical
    }

    scores = []

    for world in worlds:
        world_edges = set(map(tuple, world))
        score = 0.0

        for edge, p in edge_probs.items():
            score += (
                math.log(p)
                if edge in world_edges
                else math.log1p(-p)
            )

        scores.append(score / temp)

    scores = np.asarray(scores)
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()

    origins = defaultdict(float)
    edge_marginals = defaultdict(float)

    for world, weight in zip(worlds, weights):
        origin_set = tuple(sorted(
            V71.origin(
                x["nodes"], world, x["target"]
            )
        ))

        origins[origin_set] += float(weight)

        for e in world:
            edge_marginals[tuple(e)] += float(weight)

    return dict(origins), dict(edge_marginals)


def node_marginals(origin_post):
    result = defaultdict(float)

    for origins, probability in origin_post.items():
        for n in origins:
            result[n] += probability

    return dict(result)


def tune_temp(data, models):
    best = None

    for t in (.5, .75, 1, 1.5, 2, 3, 5):
        losses = []

        for x, y, witness in data:
            post, _ = posterior(
                x, witness, models, t
            )
            gold = tuple(sorted(y["gold"]))

            losses.append(
                -math.log(max(
                    post.get(gold, 0), 1e-10
                ))
            )

        score = average(losses)

        if best is None or score < best[0]:
            best = (score, t)

    return best[1]


def posterior_rows(data, models, temp, dataset, seed):
    rows = []

    for x, y, witness in data:
        start = time.perf_counter()
        post, edge_post = posterior(
            x, witness, models, temp
        )
        elapsed = time.perf_counter() - start

        ranked = sorted(
            post.items(),
            key=lambda z: (-z[1], z[0])
        )

        prediction = ranked[0][0]
        confidence = float(ranked[0][1])
        gold = tuple(sorted(y["gold"]))

        nm = node_marginals(post)

        rows.append({
            "dataset": dataset,
            "seed": seed,
            "case_id": x["case_id"],
            "family": y["family"],
            "condition": y["condition"],
            "side": str(y["side"]),
            "method": "world_posterior",
            "gold": "|".join(gold),
            "prediction": "|".join(prediction),
            "exact": int(prediction == gold),
            "confidence": confidence,
            "has_witness": int(bool(witness)),
            "node_marginals": json.dumps(nm),
            "world_count": len(candidate_worlds(x)[0]),
            "runtime_ms": elapsed * 1000
        })

    return rows


# ==========================================================
# AW: FAMILY-LEVEL SET CALIBRATION
# ==========================================================

def split_tune_cal(data, seed):
    family_ids = sorted({
        y["family"] for x, y, witness in data
    })
    random_from(seed, "cal_split").shuffle(family_ids)

    cut = max(1, len(family_ids) // 2)

    tune_ids = set(family_ids[:cut])
    cal_ids = set(family_ids[cut:])

    assert tune_ids.isdisjoint(cal_ids)
    assert cal_ids

    return (
        [z for z in data if z[1]["family"] in tune_ids],
        [z for z in data if z[1]["family"] in cal_ids]
    )


def conformal_quantile(scores, alpha):
    values = sorted(scores)
    n = len(values)

    index = math.ceil(
        (n + 1) * (1 - alpha)
    ) - 1

    if index >= n:
        return 1.0

    return float(values[max(index, 0)])


def calibrate_sets(cal_rows, alpha=.10):
    """
    Conservative family-level score:
    max over all cases in each calibration family.

    Score = 1 - min node marginal of any true origin.

    Family-disjoint exchangeability is required
    for formal in-distribution coverage claims.
    """
    scores_by_family = defaultdict(list)

    for row in cal_rows:
        marg = json.loads(row["node_marginals"])
        gold = [
            n for n in row["gold"].split("|") if n
        ]

        score = 1 - min(
            marg.get(n, 0.0)
            for n in gold
        )

        scores_by_family[row["family"]].append(score)

    family_scores = [
        max(scores)
        for scores in scores_by_family.values()
    ]

    return conformal_quantile(
        family_scores, alpha
    ), len(family_scores)


def tune_answer(rows, target_risk=.10):
    best = None

    for threshold in np.linspace(
        .5, 1.000001, 201
    ):
        selected = [
            r for r in rows
            if r["confidence"] >= threshold
        ]

        coverage = len(selected) / len(rows)

        risk = (
            1 - average(
                r["exact"] for r in selected
            )
            if selected else 0.0
        )

        if risk <= target_risk:
            key = (
                coverage,
                -risk,
                -threshold
            )

            if best is None or key > best[0]:
                best = (key, float(threshold))

    return (
        best[1]
        if best else 1.000001
    )


def apply_aw(rows, answer_threshold, q, max_set):
    result = []

    for row in rows:
        r = dict(row)
        marg = json.loads(r["node_marginals"])
        cutoff = max(0.0, 1.0 - q)

        members = sorted([
            n for n, p in marg.items()
            if p + 1e-12 >= cutoff
        ])

        if not members and marg:
            members = [
                max(
                    marg,
                    key=lambda n: (marg[n], n)
                )
            ]

        gold = set(r["gold"].split("|"))

        r["candidate"] = "|".join(members)
        r["candidate_size"] = len(members)
        r["candidate_hit"] = int(
            gold.issubset(set(members))
        )

        if (
            r["confidence"] >= answer_threshold
            and len(r["prediction"].split("|")) == 1
            and len(members) == 1
        ):
            r["action"] = "ANSWER"
        elif 1 <= len(members) <= max_set:
            r["action"] = "CANDIDATE_SET"
        else:
            r["action"] = "ABSTAIN"

        result.append(r)

    return result


# ==========================================================
# AV: LEARNED GRAPH BASELINES
# ==========================================================

def vectorizer_for(train):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=128,
        sublinear_tf=True
    )
    vectorizer.fit([
        node["text"]
        for x, y, w in train
        for node in x["nodes"].values()
    ])
    return vectorizer


def neural_data(data, vectorizer, max_nodes,
                models, temp):
    xs = [visible(x) for x, y, w in data]
    labels = {
        x["case_id"]: y for x, y, w in data
    }

    X, A, M, Y, info = AP.build_features(
        xs, labels, vectorizer, max_nodes
    )

    D = np.stack([
        z["degree"] for z in info
    ]).astype(np.float32)

    weighted = np.zeros_like(A)

    for i, (x, y, witness) in enumerate(data):
        _, epost = posterior(
            x, witness, models, temp
        )

        ids = {
            n: j for j, n in enumerate(
                info[i]["ids"]
            )
        }

        for (a, b), p in epost.items():
            weighted[i, ids[a], ids[b]] = p

    return {
        "X": X, "observed": A,
        "weighted": weighted,
        "M": M, "Y": Y,
        "D": D, "info": info
    }


def tensors(d, method):
    A = (
        d["weighted"]
        if method == "posterior_gnn"
        else d["observed"]
    )
    return (
        d["X"], A, d["M"],
        d["Y"], d["D"]
    )


def fit_neural(train, tune, models, temp,
               vectorizer, max_nodes,
               seed, epochs, batch, device):
    train_data = neural_data(
        train, vectorizer, max_nodes, models, temp
    )
    tune_data = neural_data(
        tune, vectorizer, max_nodes, models, temp
    )

    specifications = [
        ("text", "text"),
        ("degree", "degree"),
        ("observed_gnn", "graph"),
        ("posterior_gnn", "graph")
    ]

    trained = {}

    for i, (name, kind) in enumerate(specifications):
        tr = tensors(train_data, name)
        va = tensors(tune_data, name)

        if name == "observed_gnn":
            def clean(d, values):
                keep = [
                    k for k, info in enumerate(d["info"])
                    if info["condition"] in (
                        "informative", "uninformative"
                    )
                ]
                return tuple(
                    v[keep] for v in values
                )
            tr = clean(train_data, tr)
            va = clean(tune_data, va)

        net, best = AP.fit(
            kind, tr, va,
            seed + i, epochs,
            batch, .0015, device
        )

        trained[name] = net
        print(
            f"[AV TRAIN] {name} "
            f"best_val={best:.4f}",
            flush=True
        )

    return trained


def neural_predict(data, vectorizer,
                   max_nodes, models, temp,
                   nets, seed, dataset,
                   device, batch):
    d = neural_data(
        data, vectorizer, max_nodes, models, temp
    )
    output = []

    for name, net in nets.items():
        start = time.perf_counter()

        pred, conf = AP.evaluate_model(
            net, tensors(d, name), device, batch
        )

        runtime = (
            (time.perf_counter() - start)
            * 1000 / max(len(data), 1)
        )

        for i, (x, y, witness) in enumerate(data):
            prediction = d["info"][i]["ids"][
                int(pred[i])
            ]

            output.append({
                "dataset": dataset,
                "seed": seed,
                "case_id": x["case_id"],
                "family": y["family"],
                "condition": y["condition"],
                "side": str(y["side"]),
                "method": name,
                "gold": "|".join(sorted(y["gold"])),
                "prediction": prediction,
                "exact": int(
                    len(y["gold"]) == 1
                    and y["gold"][0] == prediction
                ),
                "confidence": float(conf[i]),
                "runtime_ms": runtime
            })

    return output


def symbolic_baseline(data, seed, dataset):
    output = []

    for x, y, witness in data:
        start = time.perf_counter()

        origins = sorted(
            V71.origin(
                x["nodes"],
                x["observed_edges"],
                x["target"]
            )
        )

        elapsed = time.perf_counter() - start

        output.append({
            "dataset": dataset,
            "seed": seed,
            "case_id": x["case_id"],
            "family": y["family"],
            "condition": y["condition"],
            "side": str(y["side"]),
            "method": "symbolic_observed",
            "gold": "|".join(sorted(y["gold"])),
            "prediction": "|".join(origins),
            "exact": int(origins == sorted(y["gold"])),
            "confidence": float(bool(origins)),
            "runtime_ms": elapsed * 1000
        })

    return output


def paired_incremental(rows):
    left = {
        (r["dataset"], r["seed"], r["case_id"]): r
        for r in rows
        if r["method"] == "world_posterior"
    }

    right = {
        (r["dataset"], r["seed"], r["case_id"]): r
        for r in rows
        if r["method"] == "posterior_gnn"
    }

    assert set(left) == set(right)

    detail = []

    for key in left:
        a, b = left[key], right[key]

        detail.append({
            "dataset": a["dataset"],
            "seed": a["seed"],
            "family": a["family"],
            "case_id": a["case_id"],
            "condition": a["condition"],
            "agreement": int(
                a["prediction"] == b["prediction"]
            ),
            "world_correct": a["exact"],
            "gnn_correct": b["exact"],
            "gnn_only": int(
                b["exact"] and not a["exact"]
            ),
            "world_only": int(
                a["exact"] and not b["exact"]
            ),
            "delta": b["exact"] - a["exact"]
        })

    return detail


# ==========================================================
# METRICS
# ==========================================================

def evaluate_decisions(rows):
    summary = []

    groups = group(
        rows, ("dataset", "seed", "condition")
    )

    for (dataset, seed, condition), subset in groups.items():
        answered = [
            r for r in subset
            if r["action"] == "ANSWER"
        ]
        sets = [
            r for r in subset
            if r["action"] == "CANDIDATE_SET"
        ]

        summary.append({
            "dataset": dataset,
            "seed": seed,
            "condition": condition,
            "cases": len(subset),
            "forced_exact": average(
                r["exact"] for r in subset
            ),
            "answer_coverage": len(answered) / len(subset),
            "answer_risk": (
                1 - average(r["exact"] for r in answered)
                if answered else float("nan")
            ),
            "set_coverage": len(sets) / len(subset),
            "set_recall": average(
                r["candidate_hit"] for r in sets
            ),
            "mean_set_size": average(
                r["candidate_size"] for r in sets
            ),
            "abstention": average(
                r["action"] == "ABSTAIN"
                for r in subset
            ),
            "all_set_recall": average(
                r["candidate_hit"] for r in subset
            )
        })

    return summary


def family_bootstrap(rows, seed, replicates=500):
    rng = random_from("bootstrap", seed)
    families = group(rows, ("family",))
    keys = list(families)

    if not keys:
        return (float("nan"), float("nan"))

    means = []

    for _ in range(replicates):
        sampled = [
            r
            for j in range(len(keys))
            for r in families[
                keys[rng.randrange(len(keys))]
            ]
        ]
        means.append(average(r["exact"] for r in sampled))

    return tuple(
        float(np.percentile(means, p))
        for p in (2.5, 97.5)
    )


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out",
        default="results/mug_e7au_av_aw"
    )
    parser.add_argument(
        "--seeds",
        default="1109,1117,1123,1139,1151"
    )
    parser.add_argument(
        "--ood-families",
        type=int, default=65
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
        "--device",
        default="cpu"
    )
    parser.add_argument(
        "--alpha",
        type=float, default=.10
    )
    parser.add_argument(
        "--target-risk",
        type=float, default=.10
    )
    parser.add_argument(
        "--silent-rate",
        type=float, default=.30
    )

    args = parser.parse_args()

    seeds = [
        int(s.strip())
        for s in args.seeds.split(",")
        if s.strip()
    ]

    assert seeds
    assert 0 < args.alpha < 1
    assert args.ood_families >= 25

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    original = {
        s: read_id(s)
        for s in ("train", "val", "test")
    }

    family_ids = {
        s: {
            y["family"] for x, y in records
        }
        for s, records in original.items()
    }

    assert family_ids["train"].isdisjoint(
        family_ids["val"]
    )
    assert family_ids["train"].isdisjoint(
        family_ids["test"]
    )
    assert family_ids["val"].isdisjoint(
        family_ids["test"]
    )

    # Three-branch single-origin OOD.
    ood_all = [
        (visible(x), y)
        for x, y in AS.generate_ood(
            V71, args.ood_families, 987654
        )
    ]

    # Asymmetric multi-origin OOD.
    multi_all = generate_multi(
        args.ood_families, 876543
    )

    def ood_split(records):
        family_names = sorted({
            y["family"]
            for x, y in records
        })

        cal = set(family_names[:20])
        test = set(family_names[20:])

        return (
            [z for z in records if z[1]["family"] in cal],
            [z for z in records if z[1]["family"] in test]
        )

    ood_cal, ood_test = ood_split(ood_all)
    multi_cal, multi_test = ood_split(multi_all)

    all_node_sets = [
        original["train"],
        original["val"],
        original["test"],
        ood_test,
    ]

    max_nodes = max(
        len(x["nodes"])
        for dataset in all_node_sets
        for x, y in dataset
    )

    results_edges = []
    results_edge_audit = []
    results_posterior = []
    results_neural = []
    results_aw = []
    results_incremental = []
    results_calibration = []

    for seed in seeds:
        print(
            f"\n========== SEED {seed} ==========",
            flush=True
        )

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(4)

        def prepare(records):
            return [
                (
                    x, y,
                    make_witness(
                        x, y, seed, args.silent_rate
                    )
                )
                for x, y in records
            ]

        train = prepare(original["train"])
        val = prepare(original["val"])
        test = prepare(original["test"])
        ocal = prepare(ood_cal)
        otest = prepare(ood_test)
        mcal = prepare(multi_cal)
        mtest = prepare(multi_test)

        tune, calibration = split_tune_cal(
            val, seed
        )

        # -------------------------------
        # AU: Edge denoising
        # -------------------------------
        edge_models = fit_edges(train, seed)

        edge_val = edge_predictions(
            tune, edge_models, "val_tune", seed
        )

        thresholds = {
            method: tune_edge_threshold(
                edge_val, method
            )
            for method in (
                "observed", "evidence",
                "combined", "conflict"
            )
        }

        for dataset_name, dataset in (
            ("test", test),
            ("ood", otest),
            ("multi_ood", mtest)
        ):
            edge_rows = edge_predictions(
                dataset,
                edge_models,
                dataset_name,
                seed
            )

            results_edges.extend(edge_rows)
            results_edge_audit.extend(
                edge_audit(edge_rows, thresholds)
            )

        # -------------------------------
        # AV: Posterior and GraphSAGE
        # -------------------------------
        temperature = tune_temp(
            tune, edge_models
        )

        vectorizer = vectorizer_for(train)

        networks = fit_neural(
            train, tune,
            edge_models, temperature,
            vectorizer, max_nodes,
            seed, args.epochs,
            args.batch, args.device
        )

        # -------------------------------
        # AW: Separate conformal calibration
        # -------------------------------
        id_cal_rows = posterior_rows(
            calibration,
            edge_models,
            temperature,
            "id_cal",
            seed
        )

        # OOD calibration is separate: the ID threshold
        # is NOT assumed valid under topology shift.
        ood_cal_rows = posterior_rows(
            ocal,
            edge_models,
            temperature,
            "ood_cal",
            seed
        )

        multi_cal_rows = posterior_rows(
            mcal,
            edge_models,
            temperature,
            "multi_cal",
            seed
        )

        q_id, n_id = calibrate_sets(
            id_cal_rows, args.alpha
        )
        q_ood, n_ood = calibrate_sets(
            ood_cal_rows, args.alpha
        )
        q_multi, n_multi = calibrate_sets(
            multi_cal_rows, args.alpha
        )

        tuned_post = posterior_rows(
            tune,
            edge_models,
            temperature,
            "tune",
            seed
        )

        answer_threshold = tune_answer(
            tuned_post, args.target_risk
        )

        results_calibration.append({
            "seed": seed,
            "temperature": temperature,
            "answer_threshold": answer_threshold,
            "q_id": q_id,
            "q_ood": q_ood,
            "q_multi": q_multi,
            "id_cal_families": n_id,
            "ood_cal_families": n_ood,
            "multi_cal_families": n_multi,
            "alpha": args.alpha
        })

        for dataset_name, dataset, q, max_set in (
            ("test", test, q_id, 2),
            ("ood", otest, q_ood, 3),
            ("multi_ood", mtest, q_multi, 3)
        ):
            post = posterior_rows(
                dataset,
                edge_models,
                temperature,
                dataset_name,
                seed
            )

            decided = apply_aw(
                post,
                answer_threshold,
                q,
                max_set
            )

            results_posterior.extend(post)
            results_aw.extend(decided)

            symbolic = symbolic_baseline(
                dataset, seed, dataset_name
            )

            results_neural.extend(symbolic)

            # Existing AP ranker has SINGLE-GOLD loss.
            # Never coerce multi-origin gold into one label.
            if dataset_name != "multi_ood":
                neural = neural_predict(
                    dataset,
                    vectorizer,
                    max_nodes,
                    edge_models,
                    temperature,
                    networks,
                    seed,
                    dataset_name,
                    args.device,
                    args.batch
                )

                results_neural.extend(neural)

                results_incremental.extend(
                    paired_incremental(
                        post + neural
                    )
                )

        # Store checkpoint after every seed.
        write_csv(
            out / "au_edge_predictions.csv",
            results_edges
        )
        write_csv(
            out / "au_edge_metrics.csv",
            results_edge_audit
        )
        write_csv(
            out / "av_posterior.csv",
            results_posterior
        )
        write_csv(
            out / "av_baselines.csv",
            results_neural
        )
        write_csv(
            out / "av_incremental.csv",
            results_incremental
        )
        write_csv(
            out / "aw_decisions.csv",
            results_aw
        )
        write_csv(
            out / "aw_calibration.csv",
            results_calibration
        )

        print(
            f"[SEED COMPLETE] {seed}",
            flush=True
        )

    aw_summary = evaluate_decisions(results_aw)

    write_csv(
        out / "aw_summary.csv", aw_summary
    )

    all_av = []

    for row in results_posterior:
        all_av.append({
            k: row[k]
            for k in (
                "dataset", "seed",
                "case_id", "family",
                "condition", "side",
                "method", "gold",
                "prediction", "exact",
                "confidence", "runtime_ms"
            )
        })

    all_av.extend(results_neural)

    av_summary = []

    groups = group(
        all_av,
        ("dataset", "condition", "method")
    )

    for (dataset, condition, method), subset in groups.items():
        seed_groups = group(subset, ("seed",))

        seed_rates = [
            average(r["exact"] for r in rows)
            for rows in seed_groups.values()
        ]

        av_summary.append({
            "dataset": dataset,
            "condition": condition,
            "method": method,
            "seeds": len(seed_groups),
            "cases": len(subset),
            "exact_mean": average(seed_rates),
            "exact_sd": (
                float(np.std(seed_rates, ddof=1))
                if len(seed_rates) > 1 else 0
            ),
            "runtime_ms_per_case": average(
                r["runtime_ms"] for r in subset
            )
        })

    write_csv(
        out / "av_summary.csv", av_summary
    )

    increment_summary = []

    for (dataset, condition), subset in group(
        results_incremental,
        ("dataset", "condition")
    ).items():
        increment_summary.append({
            "dataset": dataset,
            "condition": condition,
            "cases": len(subset),
            "agreement": average(
                r["agreement"] for r in subset
            ),
            "gnn_only": sum(
                r["gnn_only"] for r in subset
            ),
            "world_only": sum(
                r["world_only"] for r in subset
            ),
            "delta_exact": average(
                r["delta"] for r in subset
            )
        })

    write_csv(
        out / "av_increment_summary.csv",
        increment_summary
    )

    print("\n========== AU EDGE DENOISING ==========")
    for row in results_edge_audit:
        if (
            row["dataset"] == "test"
            and row["method"] in (
                "observed", "conflict"
            )
        ):
            print(row)

    print("\n========== AV MODEL SUMMARY ==========")
    for row in av_summary:
        print(row)

    print("\n========== AV INCREMENTAL VALUE ==========")
    for row in increment_summary:
        print(row)

    print("\n========== AW CANDIDATE SET ==========")
    for row in aw_summary:
        print(row)

    print("\nIMPORTANT LIMITATIONS:")
    print("- Numeric synthetic semantics, not general NLI.")
    print("- Witnesses simulated from true transmission edges.")
    print("- Structural constraints are known to the model.")
    print("- Multi-origin OOD is evaluated with world posterior")
    print("  and symbolic search, not single-label GraphSAGE.")
    print("- Family conformal claims require exchangeability.")
    print("- OOD calibration uses separate OOD calibration families.")
    print("- Reported timing is environment dependent.")

    print("\n[DONE] E7-AU / AV / AW", flush=True)


if __name__ == "__main__":
    main()
