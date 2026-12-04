#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 104 — Learned Graph Trust Gate

M0: Text-only uninformative baseline
M1: Trained graph expert
M2: Trained evidence expert
M3: Trained adaptive graph/evidence gate

Train:
    INFORMATIVE
    UNINFORMATIVE
    CORRUPT_A

Test includes:
    CORRUPT_B_UNSEEN

Evidence train:
    CLEAN, MISSING, PARTIAL_CORRUPT

Evidence test also includes:
    FULL_CORRUPT_UNSEEN

5-fold case-disjoint evaluation.
Each fold has independent train/validation/test cases.

All origins and graphs are controlled simulations.
Not a real-world Gold evaluation.
Not a GNN architecture.
"""

import argparse
import csv
import hashlib
import json
import random

from pathlib import Path
from collections import defaultdict

import numpy as np


GRAPH = [
    "INFORMATIVE",
    "UNINFORMATIVE",
    "CORRUPT_A",
    "CORRUPT_B_UNSEEN",
]

EVID = [
    "CLEAN",
    "MISSING",
    "PARTIAL_CORRUPT",
    "FULL_CORRUPT_UNSEEN",
]

ROOT = Path("outputs/mug_gnn_real")


def seed(*xs):
    raw = "|".join(map(str, xs))
    digest = hashlib.sha256(
        raw.encode()
    ).digest()

    return int.from_bytes(
        digest[:8], "big"
    ) % (2 ** 32)


def softmax(x):
    x = x - np.max(
        x, axis=1, keepdims=True
    )

    values = np.exp(x)

    return values / values.sum(
        axis=1, keepdims=True
    )


def sigmoid(x):
    return 1 / (
        1 + np.exp(
            -np.clip(x, -30, 30)
        )
    )


def make(case, rep, gmode, emode, base):

    # IMPORTANT:
    # Same underlying gold origin across
    # all graph/evidence counterfactuals.
    latent_rng = random.Random(
        seed(
            base,
            case["chain_id"],
            rep,
            "LATENT",
        )
    )

    gold = latent_rng.randrange(3)

    others = [
        j for j in range(3)
        if j != gold
    ]

    latent_rng.shuffle(others)

    a, b = others

    # Evidence randomness is independent
    # of graph condition.
    r = random.Random(
        seed(
            base,
            case["chain_id"],
            rep,
            "EVIDENCE",
            emode,
        )
    )

    # -1 denotes a known source/root.
    # Remaining nodes are candidate
    # information-transmission nodes.

    if gmode == "INFORMATIVE":

        edges = [
            (-1, gold),
            (gold, a),
            (gold, b),
        ]

    elif gmode == "CORRUPT_A":

        # Seen adversary:
        # rewires the source to a decoy
        # and makes a false star structure.
        edges = [
            (-1, a),
            (a, gold),
            (a, b),
        ]

    elif gmode == "CORRUPT_B_UNSEEN":

        # Unseen adversary:
        # creates a fabricated forwarding chain.
        edges = [
            (-1, b),
            (b, a),
            (a, gold),
        ]

    elif gmode == "UNINFORMATIVE":

        edges = []

    else:
        raise ValueError(gmode)

    # Only observed graph statistics.
    # No true-edge flag or oracle trust label.
    graph = np.zeros(
        (3, 4),
        dtype=float,
    )

    for u, v in edges:

        if u == -1:
            graph[v, 0] += 1

        else:
            graph[v, 1] += 1
            graph[u, 2] += 1

    graph[:, 3] = (
        graph[:, 0]
        + graph[:, 1]
        + graph[:, 2]
    ) / 3

    # Simulated independent-source evidence.
    #
    # Witness scores are drawn from overlapping
    # distributions, conditioned on synthetic
    # truth. They are NOT real document evidence.
    #
    # Audit scores indicate noisy source quality,
    # not oracle authentication of graph edges.

    witnesses = np.zeros((3, 3))
    audits = np.zeros(3)

    for source in range(3):

        if emode == "MISSING":
            continue

        corrupt = (
            (
                emode == "PARTIAL_CORRUPT"
                and source == 0
            )
            or emode == "FULL_CORRUPT_UNSEEN"
        )

        if corrupt:
            audits[source] = r.betavariate(
                2.5, 4.5
            )
        else:
            audits[source] = r.betavariate(
                4.5, 2.5
            )

        for node in range(3):

            positive = node == gold

            if corrupt:
                positive = not positive

            if positive:
                witnesses[
                    node, source
                ] = r.betavariate(
                    4.0, 2.5
                )
            else:
                witnesses[
                    node, source
                ] = r.betavariate(
                    2.5, 4.0
                )

    evidence = np.concatenate(
        [
            witnesses,
            witnesses * audits[None, :],
        ],
        axis=1,
    )

    return {
        "case_id": case["chain_id"],
        "rep": rep,
        "gmode": gmode,
        "emode": emode,

        # Evaluation/training target.
        # Never used in test-time features.
        "gold": gold,

        "graph": graph,
        "evid": evidence,
        "audit": audits,

        "available": float(
            emode != "MISSING"
        ),
    }


def dataset(
    cases,
    repeats,
    gmodes,
    emodes,
    base,
    offset=0,
):
    return [
        make(
            case,
            offset + i,
            g,
            e,
            base,
        )
        for case in cases
        for i in range(repeats)
        for g in gmodes
        for e in emodes
    ]


def train_ranker(
    X,
    y,
    steps=350,
    lr=0.05,
):
    """
    Train a shared candidate-scoring model
    with multiclass softmax cross-entropy.
    """

    n, k, d = X.shape

    weights = np.zeros(d)
    momentum = np.zeros(d)
    variance = np.zeros(d)

    for t in range(1, steps + 1):

        logits = np.einsum(
            "nkd,d->nk",
            X,
            weights,
        )

        p = softmax(logits)

        delta = p.copy()
        delta[np.arange(n), y] -= 1
        delta /= n

        gradient = np.einsum(
            "nkd,nk->d",
            X,
            delta,
        )

        gradient += (
            0.0002 * weights
        )

        momentum = (
            0.9 * momentum
            + 0.1 * gradient
        )

        variance = (
            0.999 * variance
            + 0.001 * gradient ** 2
        )

        weights -= (
            lr
            * (
                momentum
                / (1 - 0.9 ** t)
            )
            / (
                np.sqrt(
                    variance
                    / (1 - 0.999 ** t)
                )
                + 1e-8
            )
        )

    return weights


def pack(rows, key):
    X = np.stack([
        r[key] for r in rows
    ])

    y = np.array([
        r["gold"] for r in rows
    ], dtype=int)

    return X, y


def get_prob(rows, key, weights):

    X = np.stack([
        r[key] for r in rows
    ])

    return softmax(
        np.einsum(
            "nkd,d->nk",
            X,
            weights,
        )
    )


def gate_features(rows, pg, pe):
    """
    Observable gate features only.

    Graph mode, evidence mode,
    true edges, and gold origin
    are not model inputs.
    """

    result = []

    for i, row in enumerate(rows):

        graph_present = float(
            row["graph"][:, 0].sum() > 0
        )

        available = row["available"]

        graph_choice = int(
            np.argmax(pg[i])
        )

        evidence_choice = int(
            np.argmax(pe[i])
        )

        evidence_agreement = float(
            pe[i, graph_choice]
        )

        sorted_evidence = np.sort(
            pe[i]
        )

        evidence_margin = float(
            sorted_evidence[-1]
            - sorted_evidence[-2]
        )

        disagreement = float(
            graph_choice != evidence_choice
        )

        result.append([
            1.0,
            graph_present,
            available,
            graph_present * available,
            evidence_agreement,
            float(np.max(pe[i])),
            evidence_margin,
            float(np.mean(row["audit"])),
            float(np.std(row["audit"])),
            (
                disagreement
                * graph_present
                * available
            ),
        ])

    return np.asarray(
        result,
        dtype=float,
    )


def train_gate(
    rows,
    pg,
    pe,
    valid,
    vpg,
    vpe,
    steps=450,
    lr=0.035,
):
    """
    Learn:

      alpha = sigmoid(F @ theta)

      P_final =
          alpha * P_graph
          + (1-alpha) * P_evidence

    Gate is optimized by training-label
    cross-entropy. Validation chooses
    the checkpoint.

    Test gold labels are never used.
    """

    F = gate_features(rows, pg, pe)
    VF = gate_features(
        valid, vpg, vpe
    )

    y = np.array([
        r["gold"] for r in rows
    ])

    vy = np.array([
        r["gold"] for r in valid
    ])

    n = len(y)

    theta = np.zeros(F.shape[1])
    momentum = np.zeros_like(theta)
    variance = np.zeros_like(theta)

    best_theta = theta.copy()
    best_val_loss = float("inf")
    bad_steps = 0

    for t in range(1, steps + 1):

        alpha = sigmoid(
            F @ theta
        )

        prediction = (
            alpha[:, None] * pg
            + (1 - alpha[:, None]) * pe
        )

        numerator = (
            pg[np.arange(n), y]
            - pe[np.arange(n), y]
        )

        denominator = np.maximum(
            prediction[np.arange(n), y],
            1e-9,
        )

        factor = (
            -numerator
            / denominator
            * alpha
            * (1 - alpha)
        )

        gradient = (
            F.T @ factor
        ) / n

        gradient += 0.002 * theta

        momentum = (
            0.9 * momentum
            + 0.1 * gradient
        )

        variance = (
            0.999 * variance
            + 0.001 * gradient ** 2
        )

        theta -= (
            lr
            * (
                momentum
                / (1 - 0.9 ** t)
            )
            / (
                np.sqrt(
                    variance
                    / (1 - 0.999 ** t)
                )
                + 1e-8
            )
        )

        if t % 10 == 0:

            validation_alpha = sigmoid(
                VF @ theta
            )

            vp = (
                validation_alpha[:, None] * vpg
                + (
                    1 - validation_alpha[:, None]
                ) * vpe
            )

            loss = -np.log(
                np.maximum(
                    vp[
                        np.arange(len(vy)),
                        vy,
                    ],
                    1e-9,
                )
            ).mean()

            if loss < best_val_loss - 1e-5:

                best_val_loss = float(loss)
                best_theta = theta.copy()
                bad_steps = 0

            else:
                bad_steps += 1

            if bad_steps >= 12:
                break

    return best_theta, best_val_loss


def evaluate(
    rows,
    pg,
    pe,
    gate,
    fold,
):
    F = gate_features(
        rows, pg, pe
    )

    alpha = sigmoid(
        F @ gate
    )

    fused = (
        alpha[:, None] * pg
        + (1 - alpha[:, None]) * pe
    )

    text_baseline = (
        np.ones_like(pg) / 3
    )

    methods = [
        ("M0_TEXT", text_baseline),
        ("M1_GRAPH", pg),
        ("M2_EVIDENCE", pe),
        ("M3_LEARNED_GATE", fused),
    ]

    result = []

    for name, probs in methods:

        for i, row in enumerate(rows):

            prediction = int(
                np.argmax(probs[i])
            )

            confidence = float(
                np.max(probs[i])
            )

            correct = int(
                prediction == row["gold"]
            )

            answered = int(
                confidence >= 0.65
            )

            result.append({
                "fold": fold,
                "case_id": row["case_id"],
                "rep": row["rep"],
                "graph": row["gmode"],
                "evidence": row["emode"],
                "model": name,
                "prediction": prediction,
                "correct": correct,
                "confidence": confidence,
                "gate_alpha": (
                    float(alpha[i])
                    if name == "M3_LEARNED_GATE"
                    else ""
                ),
                "answered_at_0_65": answered,
                "correct_at_0_65": (
                    answered * correct
                ),
            })

    return result


def write_csv(path, rows):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-repeats",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--validation-repeats",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--test-repeats",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1042026,
    )

    args = parser.parse_args()

    out = ROOT / "step104"

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    source = (
        ROOT
        / "step100a/review_priority.csv"
    )

    with source.open(
        encoding="utf-8-sig",
        newline="",
    ) as f:

        cases = list(
            csv.DictReader(f)
        )

    if len({
        r["chain_id"] for r in cases
    }) < 10:

        raise RuntimeError(
            "Need 10 distinct case anchors"
        )

    rng = random.Random(args.seed)
    rng.shuffle(cases)

    folds = [
        cases[i::5]
        for i in range(5)
    ]

    train_graph = [
        "INFORMATIVE",
        "UNINFORMATIVE",
        "CORRUPT_A",
    ]

    train_evidence = [
        "CLEAN",
        "MISSING",
        "PARTIAL_CORRUPT",
    ]

    all_results = []
    manifest = []

    print("=" * 80)
    print("MUG-GNN STEP 104")
    print("LEARNED GRAPH TRUST GATE")
    print("=" * 80)

    for fold in range(5):

        test_cases = folds[fold]

        validation_cases = folds[
            (fold + 1) % 5
        ]

        train_cases = [
            c
            for j, group in enumerate(folds)
            if j not in (
                fold,
                (fold + 1) % 5,
            )
            for c in group
        ]

        train = dataset(
            train_cases,
            args.train_repeats,
            train_graph,
            train_evidence,
            args.seed,
            offset=0,
        )

        validation = dataset(
            validation_cases,
            args.validation_repeats,
            train_graph,
            train_evidence,
            args.seed,
            offset=100000,
        )

        test = dataset(
            test_cases,
            args.test_repeats,
            GRAPH,
            EVID,
            args.seed,
            offset=200000,
        )

        groups = [
            {
                r["case_id"]
                for r in rows
            }
            for rows in (
                train,
                validation,
                test,
            )
        ]

        assert not (
            groups[0] & groups[1]
            or groups[0] & groups[2]
            or groups[1] & groups[2]
        ), "Case leakage detected"

        # Held-out corruption must not
        # appear in training or validation.
        assert all(
            row["gmode"] != "CORRUPT_B_UNSEEN"
            and row["emode"] != "FULL_CORRUPT_UNSEEN"
            for row in train + validation
        )

        # Graph expert:
        # intentionally trained using
        # normal / uninformative structures.
        #
        # This tests whether the subsequent
        # gate can protect a graph expert
        # against seen and unseen corruption.
        clean_graph_train = [
            row
            for row in train
            if row["gmode"] in (
                "INFORMATIVE",
                "UNINFORMATIVE",
            )
        ]

        Xg, yg = pack(
            clean_graph_train,
            "graph",
        )

        graph_weights = train_ranker(
            Xg, yg
        )

        # Evidence expert:
        # trained on noisy witness evidence.
        Xe, ye = pack(
            train,
            "evid",
        )

        evidence_weights = train_ranker(
            Xe, ye
        )

        pg = get_prob(
            train,
            "graph",
            graph_weights,
        )

        pe = get_prob(
            train,
            "evid",
            evidence_weights,
        )

        vpg = get_prob(
            validation,
            "graph",
            graph_weights,
        )

        vpe = get_prob(
            validation,
            "evid",
            evidence_weights,
        )

        gate_weights, val_loss = train_gate(
            train,
            pg,
            pe,
            validation,
            vpg,
            vpe,
        )

        tpg = get_prob(
            test,
            "graph",
            graph_weights,
        )

        tpe = get_prob(
            test,
            "evid",
            evidence_weights,
        )

        results = evaluate(
            test,
            tpg,
            tpe,
            gate_weights,
            fold + 1,
        )

        all_results.extend(
            results
        )

        np.savez(
            out / (
                f"fold{fold + 1}_trained.npz"
            ),
            graph_weights=graph_weights,
            evidence_weights=evidence_weights,
            gate_weights=gate_weights,
        )

        manifest.append({
            "fold": fold + 1,
            "train_cases": sorted(
                groups[0]
            ),
            "validation_cases": sorted(
                groups[1]
            ),
            "test_cases": sorted(
                groups[2]
            ),
            "heldout_graph": (
                "CORRUPT_B_UNSEEN"
            ),
            "heldout_evidence": (
                "FULL_CORRUPT_UNSEEN"
            ),
            "gate_validation_nll": val_loss,
        })

        print(
            f"[FOLD {fold + 1}/5] "
            f"train={len(train)} "
            f"val={len(validation)} "
            f"test={len(test)} "
            f"val_nll={val_loss:.4f}",
            flush=True,
        )

    write_csv(
        out / "predictions.csv",
        all_results,
    )

    groups = defaultdict(list)

    for row in all_results:

        key = (
            row["graph"],
            row["evidence"],
            row["model"],
        )

        groups[key].append(row)

    metrics = []

    for (
        graph,
        evidence,
        model,
    ), rows in sorted(groups.items()):

        n = len(rows)

        correct = sum(
            row["correct"]
            for row in rows
        )

        covered = sum(
            row["answered_at_0_65"]
            for row in rows
        )

        selective = (
            sum(
                row["correct_at_0_65"]
                for row in rows
            ) / covered
            if covered
            else ""
        )

        mean_alpha = (
            sum(
                float(row["gate_alpha"])
                for row in rows
            ) / n
            if model == "M3_LEARNED_GATE"
            else ""
        )

        metrics.append({
            "graph": graph,
            "evidence": evidence,
            "model": model,
            "n": n,
            "origin_em": correct / n,
            "error_rate": 1 - correct / n,
            "coverage_at_0_65": (
                covered / n
            ),
            "selective_accuracy_at_0_65": (
                selective
            ),
            "mean_gate_alpha": (
                mean_alpha
            ),
        })

    write_csv(
        out / "metrics.csv",
        metrics,
    )

    (
        out / "fold_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    limitations = {
        "real_gold_cases": 0,
        "trained_gnn": False,
        "architecture": (
            "Learned linear rankers "
            "and logistic mixture gate"
        ),
        "synthetic_graphs": True,
        "synthetic_evidence": True,
        "real_text_case_anchors": len(cases),
        "train_corruption": "CORRUPT_A",
        "heldout_corruption": (
            "CORRUPT_B_UNSEEN"
        ),
        "heldout_evidence": (
            "FULL_CORRUPT_UNSEEN"
        ),
        "case_disjoint": True,
        "condition_labels_used_as_features": False,
        "gold_used_as_test_features": False,
    }

    (
        out / "limitations.json"
    ).write_text(
        json.dumps(
            limitations,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 80)
    print("STEP 104 CORE RESULTS")
    print("=" * 80)

    for evidence in EVID:

        print(
            "\nEVIDENCE:",
            evidence,
        )

        for graph in GRAPH:

            print(
                "\nGRAPH:",
                graph,
            )

            for model in [
                "M0_TEXT",
                "M1_GRAPH",
                "M2_EVIDENCE",
                "M3_LEARNED_GATE",
            ]:

                row = next(
                    r for r in metrics
                    if (
                        r["graph"] == graph
                        and r["evidence"] == evidence
                        and r["model"] == model
                    )
                )

                print(
                    f"{model:<22}"
                    f"EM={row['origin_em']:.3f} "
                    f"ERROR={row['error_rate']:.3f} "
                    f"COVERAGE={row['coverage_at_0_65']:.3f}"
                )

    print()
    print(
        "[PASS] Case-disjoint "
        "train/validation/test"
    )

    print(
        "[PASS] Unseen corruption "
        "excluded from training"
    )

    print(
        "[DONE] STEP 104 COMPLETE"
    )


if __name__ == "__main__":
    main()
