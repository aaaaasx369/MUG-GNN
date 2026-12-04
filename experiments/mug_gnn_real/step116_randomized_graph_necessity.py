#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 116: Randomized Graph Necessity.

Reuses Step 115 GraphModel and training functions.

Two fundamentally different interventions:

1. GRAPH_COUNTERFACTUAL
   Node features remain identical.
   Graph edges change.
   Graph-defined gold changes accordingly.

2. ATTACK_REWIRE
   Node features remain identical.
   Observed graph edges change.
   Latent gold remains unchanged.

All labels and transmission edges are synthetic.
Case anchors are real Wikipedia chain identifiers.
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import step115_graph_necessity as s


METHODS = (
    "M0_TEXT_TIME",
    "M1_LOCAL_DEGREE",
    "M2_ONE_HOP",
    "M3_TWO_HOP",
    "M4_EVIDENCE_ONLY",
    "M5_TWO_HOP_PLUS_EVIDENCE",
)

CONDITIONS = (
    "CLEAN",
    "NO_WITNESS",
    "GRAPH_COUNTERFACTUAL",
    "ATTACK_REWIRE",
)

EVIDENCE = (
    "CLEAN",
    "MISSING",
)


def shuffled(rng):
    values = [0, 1, 2]
    rng.shuffle(values)
    return values


def make_adjacency(candidate_relay, witness_relay):
    """
    Candidate i receives from relay candidate_relay[i].
    Relay witness_relay[j] receives from witness j.

    Two-hop witness-to-candidate message passing.
    """

    a = np.zeros(
        (10, 10),
        dtype=np.float32,
    )

    for candidate in range(3):
        relay = candidate_relay[candidate]

        a[candidate, 3 + relay] = 1
        a[candidate, 9] = 1

    for witness in range(3):
        relay = witness_relay[witness]
        a[3 + relay, 6 + witness] = 1

    a /= np.maximum(
        a.sum(axis=1, keepdims=True),
        1,
    )

    return a


def gold_from_graph(
    flagged_witness,
    candidate_relay,
    witness_relay,
):
    relay = witness_relay[flagged_witness]

    return candidate_relay.index(relay)


def create_pair(case, rep, seed, evidence_mode):
    """
    Create clean graph and counterfactual graph
    from identical node features.

    Candidate, relay, witness assignments are
    randomly permuted for every sample.
    """

    rng = random.Random(
        s.stable_seed(
            seed,
            case,
            rep,
            "GRAPH116",
        )
    )

    candidate_relay = shuffled(rng)
    witness_relay = shuffled(rng)

    flagged = rng.randrange(3)

    gold = gold_from_graph(
        flagged,
        candidate_relay,
        witness_relay,
    )

    # Swap the relay destination of the flagged
    # witness with another witness.
    other = rng.choice([
        i for i in range(3)
        if i != flagged
    ])

    changed_witness_relay = witness_relay[:]

    (
        changed_witness_relay[flagged],
        changed_witness_relay[other],
    ) = (
        changed_witness_relay[other],
        changed_witness_relay[flagged],
    )

    changed_gold = gold_from_graph(
        flagged,
        candidate_relay,
        changed_witness_relay,
    )

    assert gold != changed_gold

    clean_a = make_adjacency(
        candidate_relay,
        witness_relay,
    )

    changed_a = make_adjacency(
        candidate_relay,
        changed_witness_relay,
    )

    assert np.array_equal(
        clean_a.sum(axis=1),
        changed_a.sum(axis=1),
    )

    x = np.zeros(
        (10, 9),
        dtype=np.float32,
    )

    x[:3, 0] = 1
    x[3:6, 1] = 1
    x[6:9, 2] = 1
    x[9, 3] = 1

    x[:3, 5] = 0
    x[3:6, 5] = 0.5
    x[6:9, 5] = 1

    x[6 + flagged, 4] = 1

    background = (
        s.stable_seed(
            case,
            "BACKGROUND"
        ) % 1001
    ) / 1000 - 0.5

    x[:, 8] = background

    evidence_rng = random.Random(
        s.stable_seed(
            seed,
            case,
            rep,
            "EVIDENCE116",
        )
    )

    if evidence_mode == "CLEAN":
        for i in range(3):
            if i == gold:
                x[i, 6] = evidence_rng.betavariate(
                    3.8, 2.3
                )
            else:
                x[i, 6] = evidence_rng.betavariate(
                    2.3, 3.8
                )

        x[:3, 7] = 1

    elif evidence_mode != "MISSING":
        raise ValueError(evidence_mode)

    result = {}

    for condition in CONDITIONS:

        row_x = x.copy()

        if condition == "NO_WITNESS":
            row_x[6:9, 4] = 0

        if condition in (
            "GRAPH_COUNTERFACTUAL",
            "ATTACK_REWIRE",
        ):
            adjacency = changed_a.copy()
        else:
            adjacency = clean_a.copy()

        # The graph-ground-truth counterfactual
        # changes its gold. The observation attack
        # keeps the original latent gold.
        target = (
            changed_gold
            if condition == "GRAPH_COUNTERFACTUAL"
            else gold
        )

        result[condition] = {
            "case": case,
            "rep": rep,
            "mode": condition,
            "evidence": evidence_mode,
            "gold": target,
            "original_gold": gold,
            "x": row_x,
            "a": adjacency,
        }

    clean = result["CLEAN"]
    cf = result["GRAPH_COUNTERFACTUAL"]
    attack = result["ATTACK_REWIRE"]

    assert np.array_equal(
        clean["x"], cf["x"]
    )

    assert np.array_equal(
        clean["x"], attack["x"]
    )

    assert np.array_equal(
        cf["a"], attack["a"]
    )

    assert clean["gold"] != cf["gold"]
    assert clean["gold"] == attack["gold"]

    return result


def dataset(
    cases,
    repeats,
    seed,
    conditions,
    evidences,
    offset,
):
    rows = []

    for case in cases:
        for rep in range(
            offset,
            offset + repeats,
        ):
            for evidence in evidences:

                pair = create_pair(
                    case,
                    rep,
                    seed,
                    evidence,
                )

                for condition in conditions:
                    rows.append(
                        pair[condition]
                    )

    return rows


def write_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )
        w.writeheader()
        w.writerows(rows)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seeds",
        default="17,42",
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--train-repeats",
        type=int,
        default=40,
    )

    parser.add_argument(
        "--test-repeats",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    out = Path(
        "outputs/mug_gnn_real/step116"
    )
    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    cases = s.read_cases(
        "outputs/mug_gnn_real/"
        "step99c/revision_chains.jsonl"
    )

    all_predictions = []
    all_interventions = []
    split_manifest = []

    for seed in [
        int(x)
        for x in args.seeds.split(",")
    ]:

        shuffled_cases = cases[:]

        random.Random(seed).shuffle(
            shuffled_cases
        )

        folds = [
            shuffled_cases[i::args.folds]
            for i in range(args.folds)
        ]

        for fold in range(args.folds):

            test_cases = folds[fold]
            val_cases = folds[
                (fold + 1) % args.folds
            ]

            train_cases = [
                c
                for j, group
                in enumerate(folds)
                if j not in (
                    fold,
                    (fold + 1) % args.folds
                )
                for c in group
            ]

            assert (
                set(train_cases).isdisjoint(
                    test_cases
                )
                and set(val_cases).isdisjoint(
                    test_cases
                )
            )

            split_manifest.append({
                "seed": seed,
                "fold": fold + 1,
                "train_cases": train_cases,
                "validation_cases": val_cases,
                "test_cases": test_cases,
            })

            train = dataset(
                train_cases,
                args.train_repeats,
                seed,
                ("CLEAN", "NO_WITNESS"),
                ("CLEAN", "MISSING"),
                0,
            )

            validation = dataset(
                val_cases,
                args.test_repeats,
                seed,
                ("CLEAN", "NO_WITNESS"),
                ("CLEAN", "MISSING"),
                10000,
            )

            test = dataset(
                test_cases,
                args.test_repeats,
                seed,
                CONDITIONS,
                EVIDENCE,
                20000,
            )

            for method in METHODS:

                torch.manual_seed(
                    s.stable_seed(
                        seed,
                        fold,
                        method,
                    )
                )

                model = s.GraphModel(
                    method
                )

                s.train_model(
                    model,
                    train,
                    validation,
                    args.epochs,
                    s.stable_seed(
                        seed,
                        fold,
                        method,
                        "TRAIN",
                    ),
                    args.device,
                )

                probs = s.predict(
                    model,
                    test,
                    args.device,
                )

                paired = defaultdict(dict)

                for row, p in zip(test, probs):
                    prediction = int(
                        np.argmax(p)
                    )

                    all_predictions.append({
                        "seed": seed,
                        "fold": fold + 1,
                        "case_id": row["case"],
                        "rep": row["rep"],
                        "condition": row["mode"],
                        "evidence": row["evidence"],
                        "method": method,
                        "gold": row["gold"],
                        "prediction": prediction,
                        "correct": int(
                            prediction == row["gold"]
                        ),
                        "confidence": float(
                            np.max(p)
                        ),
                    })

                    paired[
                        (
                            row["case"],
                            row["rep"],
                            row["evidence"],
                        )
                    ][row["mode"]] = (
                        prediction,
                        row["gold"],
                    )

                for (
                    case,
                    rep,
                    evidence,
                ), conditions in paired.items():

                    clean_pred, clean_gold = (
                        conditions["CLEAN"]
                    )

                    cf_pred, cf_gold = (
                        conditions[
                            "GRAPH_COUNTERFACTUAL"
                        ]
                    )

                    attack_pred, attack_gold = (
                        conditions["ATTACK_REWIRE"]
                    )

                    assert clean_gold != cf_gold
                    assert clean_gold == attack_gold

                    all_interventions.append({
                        "seed": seed,
                        "fold": fold + 1,
                        "case_id": case,
                        "rep": rep,
                        "evidence": evidence,
                        "method": method,
                        "clean_prediction": clean_pred,
                        "counterfactual_prediction": cf_pred,
                        "attack_prediction": attack_pred,
                        "clean_gold": clean_gold,
                        "counterfactual_gold": cf_gold,
                        "counterfactual_tracks_new_gold": int(
                            cf_pred == cf_gold
                        ),
                        "attack_wrong": int(
                            attack_pred != attack_gold
                        ),
                        "prediction_changed": int(
                            clean_pred != cf_pred
                        ),
                    })

                print(
                    f"[TRAINED] seed={seed} "
                    f"fold={fold+1} "
                    f"method={method}",
                    flush=True,
                )

    write_csv(
        out / "predictions.csv",
        all_predictions,
    )

    write_csv(
        out / "paired_interventions.csv",
        all_interventions,
    )

    metric_groups = defaultdict(list)

    for r in all_predictions:
        metric_groups[
            (
                r["condition"],
                r["evidence"],
                r["method"],
            )
        ].append(r)

    metrics = []

    for (
        condition,
        evidence,
        method,
    ), rows in sorted(metric_groups.items()):

        metrics.append({
            "condition": condition,
            "evidence": evidence,
            "method": method,
            "n": len(rows),
            "accuracy": round(
                sum(
                    r["correct"] for r in rows
                ) / len(rows),
                5,
            ),
        })

    write_csv(
        out / "metrics.csv",
        metrics,
    )

    (
        out / "splits.json"
    ).write_text(
        json.dumps(
            split_manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    (
        out / "limitations.json"
    ).write_text(
        json.dumps({
            "synthetic_gold": True,
            "real_origin_gold": 0,
            "real_propagation_dag": 0,
            "case_anchors": len(cases),
            "node_role_positions_still_fixed": True,
            "within_role_connectivity_randomized": True,
            "counterfactual_gold_changes": True,
            "attack_gold_fixed": True,
            "external_evidence_synthetic": True,
            "note": (
                "Tests the need for multi-hop "
                "connectivity in a synthetic "
                "graph-defined task. Does not "
                "prove real unsupported-origin "
                "localization or robust graph trust."
            ),
        }, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 84)
    print("STEP 116 — RANDOMIZED GRAPH NECESSITY")
    print("=" * 84)

    for condition in CONDITIONS:
        print()
        print("CONDITION:", condition)

        for evidence in EVIDENCE:
            print("EVIDENCE:", evidence)

            for method in METHODS:

                match = next(
                    r for r in metrics
                    if (
                        r["condition"] == condition
                        and r["evidence"] == evidence
                        and r["method"] == method
                    )
                )

                print(
                    f"  {method:<29}"
                    f"ACC={match['accuracy']:.3f}"
                )

    print()
    print("PAIRED INTERVENTION SENSITIVITY")

    for method in METHODS:
        for evidence in EVIDENCE:

            rows = [
                r for r in all_interventions
                if (
                    r["method"] == method
                    and r["evidence"] == evidence
                )
            ]

            n = len(rows)

            print(
                f"{method:<29}"
                f"EVIDENCE={evidence:<8}"
                f"TRACK_NEW_GOLD="
                f"{sum(r['counterfactual_tracks_new_gold'] for r in rows)/n:.3f} "
                f"ATTACK_WRONG="
                f"{sum(r['attack_wrong'] for r in rows)/n:.3f} "
                f"PRED_CHANGED="
                f"{sum(r['prediction_changed'] for r in rows)/n:.3f}"
            )

    print()
    print("[DONE] STEP 116 COMPLETE")


if __name__ == "__main__":
    main()
