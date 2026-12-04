#!/usr/bin/env python3
import sys
import csv
import random
from pathlib import Path
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(
    Path("experiments/mug_gnn_real").resolve()
))
import step102_learned_graph_necessity as s

OUT = Path("outputs/mug_gnn_real/step103")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261117
REPEATS = 80

cases = s.read_cases()
random.Random(SEED).shuffle(cases)

folds = [cases[i::5] for i in range(5)]
results = []
manifest = []

for fold in range(5):
    test_cases = folds[fold]
    test_ids = {c["case_id"] for c in test_cases}
    train_cases = [
        c for c in cases
        if c["case_id"] not in test_ids
    ]
    train_ids = {c["case_id"] for c in train_cases}
    assert train_ids.isdisjoint(test_ids)

    train_all = s.make_dataset(
        train_cases, REPEATS, SEED, 0
    )

    # Strictly exclude both adversarial conditions
    # from the training distribution.
    train_rows = [
        r for r in train_all
        if r["graph_mode"] in (
            "INFORMATIVE", "UNINFORMATIVE"
        )
        and r["evidence_mode"] in (
            "CORRECT", "MISSING"
        )
    ]

    test_rows = s.make_dataset(
        test_cases, REPEATS, SEED + 91831, 100000
    )

    assert all(
        r["graph_mode"] != "MISLEADING"
        and r["evidence_mode"] != "CORRUPTED"
        for r in train_rows
    )

    X_train, y_train = s.stack_dataset(train_rows)
    X_test, y_test = s.stack_dataset(test_rows)

    s.audit_no_label_leakage(train_rows)

    manifest.append({
        "fold": fold + 1,
        "train_cases": sorted(train_ids),
        "test_cases": sorted(test_ids),
        "train_conditions": [
            "INFORMATIVE/CORRECT",
            "INFORMATIVE/MISSING",
            "UNINFORMATIVE/CORRECT",
            "UNINFORMATIVE/MISSING",
        ],
        "held_out_conditions": [
            "MISLEADING",
            "CORRUPTED",
        ],
    })

    print(f"\nFOLD {fold+1}/5", flush=True)

    for model_name, dim in s.MODELS.items():
        W, losses = s.train_ranker(
            X_train, y_train, dim, 500, 0.05,
            s.stable_seed(SEED, fold, model_name)
        )

        np.savez(
            OUT / f"fold{fold+1}_{model_name}.npz",
            weights=W,
            feature_names=np.array(
                s.FEATURE_NAMES[:dim]
            ),
        )

        rows = s.evaluate(
            test_rows, X_test, y_test, W, dim,
            fold + 1, model_name
        )

        results.extend(rows)
        print(
            model_name,
            "EM =", round(np.mean(
                [r["correct"] for r in rows]
            ), 4),
            "loss =", round(
                losses[-1]["loss"], 4
            ),
            flush=True,
        )

metrics = s.calculate_metrics(results)

s.save_csv(OUT / "predictions.csv", results)
s.save_csv(OUT / "metrics.csv", metrics)
s.save_json(OUT / "fold_manifest.json", manifest)

print("\n" + "=" * 78)
print("STEP 103: UNSEEN CORRUPTION RESULTS")
print("=" * 78)

for evidence in s.EVIDENCE_MODES:
    print(f"\nEVIDENCE: {evidence}")

    for graph in s.GRAPH_MODES:
        print(f"  GRAPH: {graph}")

        for model in s.MODELS:
            match = next(
                r for r in metrics
                if r["model"] == model
                and r["graph_mode"] == graph
                and r["evidence_mode"] == evidence
            )

            print(
                f"    {model:<26}"
                f"EM={match['origin_em']:.3f} "
                f"ERROR={match['error_rate']:.3f}"
            )

print("\nTrain/test case overlap: 0")
print("Unseen misleading graphs in training: 0")
print("Unseen corrupted evidence in training: 0")
print("Verified real gold cases: 0")
print("Trained GNN: No")
print("[DONE] STEP 103 COMPLETE")
