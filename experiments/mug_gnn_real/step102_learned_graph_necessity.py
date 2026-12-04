#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MUG-GNN STEP 102
Learned Origin Localization / Graph Necessity

Three TRAINED ranking baselines:
    M0: TEXT
    M1: TEXT + GRAPH
    M2: TEXT + GRAPH + NOISY EVIDENCE

Evaluation:
    Five-fold GROUP cross-validation by real case.
    Graph: INFORMATIVE / UNINFORMATIVE / MISLEADING.
    Evidence: CORRECT / MISSING / CORRUPTED.

IMPORTANT:
    This is a controlled simulated propagation benchmark.
    It is NOT a trained GNN.
    It is NOT a frozen MUG-GNN evaluation.
    Synthetic origins are generated privately.

    No graph mode, evidence mode, real case ID,
    or gold origin is provided as a model feature.
"""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np


SOURCE = Path(
    "outputs/mug_gnn_real/step100a/review_priority.csv"
)
OUT = Path(
    "outputs/mug_gnn_real/step102"
)

GRAPH_MODES = [
    "INFORMATIVE",
    "UNINFORMATIVE",
    "MISLEADING",
]

EVIDENCE_MODES = [
    "CORRECT",
    "MISSING",
    "CORRUPTED",
]

MODELS = {
    "M0_TEXT": 5,
    "M1_TEXT_GRAPH": 9,
    "M2_TEXT_GRAPH_EVIDENCE": 25,
}

FEATURE_NAMES = [
    # Text-related features.
    "novel_claim_indicator",
    "case_text_hash_1",
    "case_text_hash_2",
    "case_text_hash_3",
    "case_text_hash_4",

    # Observed graph features.
    "incoming_from_anchor",
    "incoming_from_novel",
    "outgoing_to_novel",
    "observed_degree",

    # Independent noisy witness evidence.
    "witness_0",
    "witness_1",
    "witness_2",

    # Observable source-quality audits.
    "audit_0",
    "audit_1",
    "audit_2",

    # Interactions: audited witnesses.
    "audited_witness_0",
    "audited_witness_1",
    "audited_witness_2",

    # Graph/evidence agreement.
    "anchor_in_x_witness_mean",
    "anchor_in_x_audited_mean",
    "novel_out_x_audited_mean",

    # Evidence consistency.
    "witness_mean",
    "witness_spread",
    "audit_mean",
    "evidence_available",
]

assert len(FEATURE_NAMES) == 25


def stable_seed(*parts):
    value = "|".join(map(str, parts))
    digest = hashlib.sha256(
        value.encode("utf-8")
    ).digest()
    return int.from_bytes(
        digest[:8], "big"
    ) % (2**32)


def read_cases():
    with SOURCE.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    cases = []
    seen = set()

    for row in rows:
        case_id = row["chain_id"]

        if case_id in seen:
            continue

        seen.add(case_id)

        cases.append({
            "case_id": case_id,
            "page": row["page"],
            "claim": row["claim"],
        })

    if len(cases) < 5:
        raise RuntimeError(
            "Need at least five distinct cases"
        )

    return cases


def text_hash_features(claim):
    """
    Stable textual context representation.

    All three novel-claim nodes in the same
    sample contain the same text, so these
    features alone cannot reveal the origin.
    """
    values = []

    for i in range(4):
        h = stable_seed(
            "TEXT", i, claim
        )
        values.append(
            (h / (2**32 - 1)) * 2 - 1
        )

    return values


def beta_signal(rng, positive):
    """
    Overlapping noisy distributions.
    Neither class has a deterministic score.
    """
    if positive:
        return rng.betavariate(4.5, 2.5)

    return rng.betavariate(2.5, 4.5)


def make_one(
    case, repetition, graph_mode,
    evidence_mode, seed
):
    rng = random.Random(
        stable_seed(
            seed,
            case["case_id"],
            repetition
        )
    )

    # Private simulated roles, not model inputs.
    roles = [
        "ORIGIN",
        "COPY_1",
        "COPY_2",
    ]

    rng.shuffle(roles)

    gold_index = roles.index("ORIGIN")
    decoy_index = roles.index("COPY_1")

    # All novel-claim candidates contain
    # identical visible claim text.
    graph = {
        "incoming_anchor": [0.0] * 3,
        "incoming_novel": [0.0] * 3,
        "outgoing_novel": [0.0] * 3,
    }

    if graph_mode == "INFORMATIVE":
        graph["incoming_anchor"][
            gold_index
        ] = 1.0

        graph["outgoing_novel"][
            gold_index
        ] = 2.0

        graph["incoming_novel"][
            roles.index("COPY_1")
        ] = 1.0

        graph["incoming_novel"][
            roles.index("COPY_2")
        ] = 1.0

    elif graph_mode == "MISLEADING":
        graph["incoming_anchor"][
            decoy_index
        ] = 1.0

        graph["outgoing_novel"][
            decoy_index
        ] = 1.0

        graph["incoming_novel"][
            gold_index
        ] = 1.0

        graph["outgoing_novel"][
            gold_index
        ] = 1.0

        graph["incoming_novel"][
            roles.index("COPY_2")
        ] = 1.0

    elif graph_mode != "UNINFORMATIVE":
        raise ValueError(graph_mode)

    # Evidence sources have observable audits.
    # Source 0 becomes unreliable in CORRUPTED.
    #
    # The audit is a noisy score, NOT a binary
    # oracle flag saying which edge is true.
    audits = []

    for source in range(3):
        if evidence_mode == "MISSING":
            audit = 0.0

        elif (
            evidence_mode == "CORRUPTED"
            and source == 0
        ):
            audit = rng.betavariate(
                2.0, 5.0
            )

        else:
            audit = rng.betavariate(
                5.0, 2.0
            )

        audits.append(audit)

    x = []

    text_features = text_hash_features(
        case["claim"]
    )

    for node_idx, role in enumerate(roles):

        is_origin = (
            role == "ORIGIN"
        )

        witnesses = []

        for source in range(3):

            if evidence_mode == "MISSING":
                signal = 0.0

            else:
                positive = is_origin

                # One source produces inverted,
                # misleading witness information.
                if (
                    evidence_mode == "CORRUPTED"
                    and source == 0
                ):
                    positive = not positive

                signal = beta_signal(
                    rng, positive
                )

            witnesses.append(signal)

        available = float(
            evidence_mode != "MISSING"
        )

        anchor_in = graph[
            "incoming_anchor"
        ][node_idx]

        novel_in = graph[
            "incoming_novel"
        ][node_idx]

        novel_out = graph[
            "outgoing_novel"
        ][node_idx] / 2.0

        degree = (
            anchor_in
            + novel_in
            + novel_out * 2
        ) / 3.0

        audited = [
            witnesses[i] * audits[i]
            for i in range(3)
        ]

        w_mean = sum(witnesses) / 3.0
        a_mean = sum(audited) / 3.0

        spread = (
            max(witnesses)
            - min(witnesses)
        )

        vector = [
            1.0,
            *text_features,

            anchor_in,
            novel_in,
            novel_out,
            degree,

            *witnesses,
            *audits,
            *audited,

            anchor_in * w_mean,
            anchor_in * a_mean,
            novel_out * a_mean,

            w_mean,
            spread,
            sum(audits) / 3.0,
            available,
        ]

        assert len(vector) == 25

        x.append(vector)

    return {
        "case_id": case["case_id"],
        "page": case["page"],
        "repetition": repetition,
        "graph_mode": graph_mode,
        "evidence_mode": evidence_mode,

        # This is the only answer field.
        # It is withheld from feature arrays.
        "gold_index": gold_index,

        "X": np.array(
            x, dtype=np.float64
        ),
    }


def make_dataset(
    cases, repeats, seed,
    repetition_offset=0
):
    rows = []

    for case in cases:
        for r in range(repeats):

            rep = repetition_offset + r

            for gm in GRAPH_MODES:
                for em in EVIDENCE_MODES:
                    rows.append(
                        make_one(
                            case, rep,
                            gm, em, seed
                        )
                    )

    return rows


def stack_dataset(rows):
    X = np.stack([
        r["X"] for r in rows
    ])

    y = np.array([
        r["gold_index"]
        for r in rows
    ], dtype=np.int64)

    return X, y


def softmax(z):
    z = z - z.max(
        axis=1, keepdims=True
    )
    p = np.exp(z)
    return p / p.sum(
        axis=1, keepdims=True
    )


def train_ranker(
    X, y, dim,
    iterations,
    lr,
    seed,
):
    """
    Train a shared linear candidate scorer:

      score(node) = feature(node) @ weights

    Softmax cross-entropy is computed
    across all three candidate nodes.

    This is genuinely fitted using labels,
    but it is NOT neural graph message passing.
    """

    rng = np.random.default_rng(seed)

    W = rng.normal(
        0, 0.02, dim
    )

    m = np.zeros(dim)
    v = np.zeros(dim)

    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    l2 = 0.0001

    n = len(y)
    row_index = np.arange(n)

    losses = []

    for step in range(
        1, iterations + 1
    ):

        logits = (
            X[:, :, :dim] @ W
        )

        p = softmax(logits)

        loss = -np.log(
            np.maximum(
                p[row_index, y],
                1e-12
            )
        ).mean()

        loss += (
            0.5 * l2
            * np.dot(W, W)
        )

        delta = p.copy()

        delta[row_index, y] -= 1.0
        delta /= n

        grad = np.einsum(
            "ncd,nc->d",
            X[:, :, :dim],
            delta,
        )

        grad += l2 * W

        m = (
            beta1 * m
            + (1 - beta1) * grad
        )

        v = (
            beta2 * v
            + (1 - beta2) * grad**2
        )

        m_hat = m / (
            1 - beta1**step
        )

        v_hat = v / (
            1 - beta2**step
        )

        W -= lr * m_hat / (
            np.sqrt(v_hat) + eps
        )

        if (
            step == 1
            or step % 100 == 0
            or step == iterations
        ):
            losses.append({
                "step": step,
                "loss": float(loss),
            })

    return W, losses


def evaluate(
    test_rows,
    X_test,
    y_test,
    W,
    dim,
    fold,
    model_name,
):
    logits = (
        X_test[:, :, :dim] @ W
    )

    p = softmax(logits)

    predictions = p.argmax(
        axis=1
    )

    results = []

    for i, row in enumerate(test_rows):
        pred = int(predictions[i])
        gold = int(y_test[i])

        results.append({
            "fold": fold,
            "model": model_name,
            "case_id": row["case_id"],
            "page": row["page"],
            "repetition": row[
                "repetition"
            ],
            "graph_mode": row[
                "graph_mode"
            ],
            "evidence_mode": row[
                "evidence_mode"
            ],
            "predicted_index": pred,
            "gold_index": gold,
            "correct": int(
                pred == gold
            ),
            "confidence": float(
                p[i, pred]
            ),
        })

    return results


def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def save_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )
        writer.writeheader()
        writer.writerows(rows)


def calculate_metrics(predictions):
    grouped = defaultdict(list)

    for row in predictions:
        key = (
            row["model"],
            row["graph_mode"],
            row["evidence_mode"],
        )

        grouped[key].append(row)

    metrics = []

    for (
        model, graph_mode, evidence_mode
    ), group in sorted(grouped.items()):

        n = len(group)

        correct = sum(
            r["correct"]
            for r in group
        )

        metrics.append({
            "model": model,
            "graph_mode": graph_mode,
            "evidence_mode": evidence_mode,
            "n": n,
            "origin_em": correct / n,
            "error_rate": 1 - correct / n,
            "mean_confidence": sum(
                r["confidence"]
                for r in group
            ) / n,
        })

    return metrics


def print_metrics(metrics):
    for evidence in EVIDENCE_MODES:

        print()
        print("=" * 85)
        print(
            "EVIDENCE:",
            evidence
        )
        print("=" * 85)

        print(
            f'{"GRAPH":<16}'
            f'{"MODEL":<27}'
            f'{"N":>8}'
            f'{"EM":>12}'
            f'{"ERROR":>12}'
        )

        print("-" * 85)

        for row in metrics:

            if row[
                "evidence_mode"
            ] != evidence:
                continue

            print(
                f'{row["graph_mode"]:<16}'
                f'{row["model"]:<27}'
                f'{row["n"]:>8}'
                f'{row["origin_em"]:>12.3f}'
                f'{row["error_rate"]:>12.3f}'
            )


def audit_no_label_leakage(
    rows
):
    """
    Check that public features omit labels
    and explicit experimental condition IDs.

    The evidence signals are correlated
    with origin by synthetic construction;
    that is the intended learning problem.
    """

    X, y = stack_dataset(rows)

    assert X.ndim == 3
    assert X.shape[1:] == (3, 25)
    assert len(y) == len(X)

    assert np.all(
        np.isfinite(X)
    )

    assert np.all(
        (y >= 0) & (y < 3)
    )

    # Same textual context across candidate
    # nodes: no lexical origin leakage.
    assert np.allclose(
        X[:, 0, :5],
        X[:, 1, :5],
    )

    assert np.allclose(
        X[:, 1, :5],
        X[:, 2, :5],
    )

    # M0 has no candidate-specific signal.
    assert np.allclose(
        X[:, :, :5],
        X[:, :1, :5],
    )

    # Any observation with missing evidence
    # must have no witness/audit measurements.
    missing = [
        i for i, r in enumerate(rows)
        if r[
            "evidence_mode"
        ] == "MISSING"
    ]

    if missing:
        assert np.allclose(
            X[missing, :, 9:],
            0.0,
        )

    print(
        "[PASS] Feature and leakage audit"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-repeats",
        type=int,
        default=80,
    )

    parser.add_argument(
        "--test-repeats",
        type=int,
        default=80,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20261117,
    )

    args = parser.parse_args()

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    cases = read_cases()

    random.Random(
        args.seed
    ).shuffle(cases)

    folds = [
        cases[i::5]
        for i in range(5)
    ]

    all_predictions = []
    training_logs = []
    fold_manifest = []

    print("=" * 85)
    print(
        "MUG-GNN STEP 102"
    )
    print(
        "LEARNED GRAPH NECESSITY"
    )
    print("=" * 85)

    print(
        "Distinct real text cases:",
        len(cases)
    )

    print(
        "Train repeats:",
        args.train_repeats
    )

    print(
        "Test repeats:",
        args.test_repeats
    )

    print(
        "Models:",
        list(MODELS)
    )

    for fold in range(5):

        test_cases = folds[fold]

        train_cases = [
            c
            for c in cases
            if c not in test_cases
        ]

        train_ids = set(
            c["case_id"]
            for c in train_cases
        )

        test_ids = set(
            c["case_id"]
            for c in test_cases
        )

        assert (
            train_ids.isdisjoint(
                test_ids
            )
        )

        print()
        print("=" * 85)
        print(
            f"FOLD {fold + 1}/5"
        )
        print("=" * 85)

        print(
            "Train cases:",
            len(train_cases)
        )

        print(
            "Test cases:",
            len(test_cases)
        )

        train_rows = make_dataset(
            train_cases,
            args.train_repeats,
            args.seed,
            repetition_offset=0,
        )

        test_rows = make_dataset(
            test_cases,
            args.test_repeats,
            args.seed + 91831,
            repetition_offset=100000,
        )

        audit_no_label_leakage(
            train_rows
        )

        X_train, y_train = stack_dataset(
            train_rows
        )

        X_test, y_test = stack_dataset(
            test_rows
        )

        print(
            "Train samples:",
            len(X_train)
        )

        print(
            "Test samples:",
            len(X_test)
        )

        fold_manifest.append({
            "fold": fold + 1,
            "train_case_ids": sorted(
                train_ids
            ),
            "test_case_ids": sorted(
                test_ids
            ),
        })

        for model_name, dim in (
            MODELS.items()
        ):

            W, losses = train_ranker(
                X_train,
                y_train,
                dim,
                args.iterations,
                args.lr,
                stable_seed(
                    args.seed,
                    fold,
                    model_name,
                ),
            )

            np.savez(
                OUT / (
                    f"fold{fold + 1}_"
                    f"{model_name}.npz"
                ),
                weights=W,
                feature_names=np.array(
                    FEATURE_NAMES[:dim]
                ),
            )

            test_predictions = evaluate(
                test_rows,
                X_test,
                y_test,
                W,
                dim,
                fold + 1,
                model_name,
            )

            all_predictions.extend(
                test_predictions
            )

            training_logs.append({
                "fold": fold + 1,
                "model": model_name,
                "losses": losses,
            })

            mean_em = np.mean([
                r["correct"]
                for r in test_predictions
            ])

            print(
                f"  {model_name:<27}"
                f"EM={mean_em:.4f}"
                f"  loss={losses[-1]['loss']:.4f}"
            )

    metrics = calculate_metrics(
        all_predictions
    )

    save_csv(
        OUT / "test_predictions.csv",
        all_predictions
    )

    save_csv(
        OUT / "metrics.csv",
        metrics
    )

    save_json(
        OUT / "fold_manifest.json",
        fold_manifest
    )

    save_json(
        OUT / "training_logs.json",
        training_logs
    )

    save_json(
        OUT / "feature_manifest.json",
        {
            "feature_names": FEATURE_NAMES,
            "model_dimensions": MODELS,
            "trained_architecture": (
                "LINEAR_CANDIDATE_RANKER"
            ),
            "real_text_cases": len(cases),
            "model_is_gnn": False,
            "model_is_frozen_mug_gnn": False,
            "gold_type": (
                "SYNTHETIC_CONTROLLED_ORIGIN"
            ),
            "real_gold_cases": 0,
            "condition_ids_used_as_features": False,
            "true_edges_used_as_features": False,
            "oracle_authentication_used": False,
            "noisy_witness_generated_from": (
                "Synthetic latent origin. "
                "Overlapping distributions "
                "with imperfect source audits."
            ),
        }
    )

    print_metrics(metrics)

    print()
    print("=" * 85)
    print("STEP 102 FINAL SUMMARY")
    print("=" * 85)

    print(
        "Total predictions:",
        len(all_predictions)
    )

    print(
        "Unique real cases:",
        len(cases)
    )

    print(
        "Group folds:",
        5
    )

    print(
        "Train/test case overlap:",
        0
    )

    print(
        "Verified real gold:",
        0
    )

    print(
        "Saved to:",
        OUT
    )

    print(
        "[DONE] STEP 102 COMPLETE"
    )


if __name__ == "__main__":
    main()
