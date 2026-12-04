#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 107: Independent Provenance Audit

Research question:
Can an independent source-checking channel
reduce confident origin-localization errors
under simultaneous graph/evidence corruption?

Important:
- Reuses Step 105 trained checkpoints.
- Does not retrain neural models.
- The external auditor is SIMULATED.
- Audit outputs depend probabilistically on
  synthetic ground truth at DATA GENERATION time.
- Ground truth is never supplied to a deployed policy.
- This does NOT demonstrate real provenance checking.

Compare:
1. BASE_GNN
2. EVIDENCE_ONLY
3. VERIFY_ALL
4. CHALLENGE_ON_DISAGREEMENT
5. AUDIT_ALL
6. RANDOM_AUDIT_CONTROL

Audit accuracy ablation:
chance (1/3), 0.65, 0.85.
"""

import argparse
import csv
import json
import random
import sys

from pathlib import Path
from collections import defaultdict

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import step105_full_validation as s


METHODS = [
    "BASE_GNN",
    "EVIDENCE_ONLY",
    "VERIFY_ALL",
    "CHALLENGE_ON_DISAGREEMENT",
    "AUDIT_ALL",
    "RANDOM_AUDIT_CONTROL",
]

FOCUS = [
    ("CLEAN", "CLEAN"),
    ("ATTACK_A", "CLEAN"),
    ("ATTACK_B_UNSEEN", "CLEAN"),
    ("ATTACK_B_UNSEEN", "MISSING"),
    ("ATTACK_B_UNSEEN", "FULL_SPOOF_UNSEEN"),
]


def simulated_external_audit(
    seed,
    case_id,
    rep,
    gold,
    accuracy,
    availability,
):
    """
    Return:
        candidate or None

    This imitates acquiring independent provenance.

    It is NOT a real provenance observation.
    The simulator uses synthetic gold to generate
    the auditor's noisy observation.

    For any given case_id + rep, the audit result
    is shared across graph/evidence counterfactuals.

    Availability is independent of correctness.
    """

    rng = random.Random(
        s.stable_seed(
            "INDEPENDENT_AUDIT",
            seed,
            case_id,
            rep,
        )
    )

    if rng.random() >= availability:
        return None

    if rng.random() < accuracy:
        return int(gold)

    incorrect = [
        j for j in range(3)
        if j != int(gold)
    ]

    return rng.choice(incorrect)


def random_audit_control(
    seed,
    case_id,
    rep,
    availability,
):
    """
    Negative control with the same availability
    as the real simulated audit.

    The result is independent of origin.
    """

    rng = random.Random(
        s.stable_seed(
            "INDEPENDENT_AUDIT",
            seed,
            case_id,
            rep,
        )
    )

    if rng.random() >= availability:
        return None

    return rng.randrange(3)


def decide(
    method,
    pg,
    pe,
    pgnn,
    audit,
    random_audit,
):
    """
    Return:
        prediction or None,
        whether an audit was requested.

    None means ABSTAIN.

    No access to the gold label.
    """

    graph_prediction = int(np.argmax(pg))
    evidence_prediction = int(np.argmax(pe))
    gnn_prediction = int(np.argmax(pgnn))

    if method == "BASE_GNN":
        return gnn_prediction, False

    if method == "EVIDENCE_ONLY":
        return evidence_prediction, False

    if method == "VERIFY_ALL":
        # Answer only if the GNN prediction
        # independently matches the audit.
        if (
            audit is not None
            and audit == gnn_prediction
        ):
            return gnn_prediction, True

        return None, True

    if method == "CHALLENGE_ON_DISAGREEMENT":
        # Audit only when the graph and evidence
        # experts disagree.
        #
        # If both agree on the same wrong answer,
        # this policy may fail. That is intentional:
        # we want to measure this failure mode.

        if graph_prediction == evidence_prediction:
            return gnn_prediction, False

        if audit is None:
            return None, True

        return audit, True

    if method == "AUDIT_ALL":
        # Trust the independent channel when
        # it is available; otherwise abstain.
        return audit, True

    if method == "RANDOM_AUDIT_CONTROL":
        return random_audit, True

    raise ValueError(method)


def load_models_and_predict(args):
    """
    Reconstruct the held-out Step 105 test sets
    using its original manifest and checkpoints.

    No training or test-label optimization.
    """

    root = Path(args.step105)

    with (
        root / "manifest.json"
    ).open(encoding="utf-8") as f:
        manifest = json.load(f)

    case_list = s.read_cases(args.cases)

    case_map = {
        case["chain_id"]: case
        for case in case_list
    }

    all_records = []

    for entry in manifest:

        seed = int(entry["seed"])
        fold = int(entry["fold"])

        checkpoint = (
            root / f"seed{seed}_fold{fold}.pt"
        )

        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)

        test_cases = [
            case_map[case_id]
            for case_id in entry["test_case_ids"]
        ]

        test_rows = s.build_dataset(
            test_cases,
            args.test_repeats,
            s.GRAPH_MODES,
            s.EVIDENCE_MODES,
            seed,
            20000,
            add_unidentifiable=False,
        )

        data = s.to_tensors(
            test_rows,
            args.device,
        )

        model = s.MUGTrustNetwork().to(
            args.device
        )

        model.load_state_dict(
            torch.load(
                checkpoint,
                map_location=args.device,
                weights_only=True,
            )
        )

        model.eval()

        with torch.no_grad():
            (
                pg,
                pe,
                _edge_trust,
                _edge_logits,
                alpha,
                _mixed,
                mixed_gnn,
                _pgnn,
            ) = model(data)

        pg = pg.cpu().numpy()
        pe = pe.cpu().numpy()
        mixed_gnn = mixed_gnn.cpu().numpy()
        alpha = alpha.cpu().numpy()

        for i, row in enumerate(test_rows):

            all_records.append({
                "seed": seed,
                "fold": fold,
                "case_id": row["case_id"],
                "rep": int(row["rep"]),
                "graph": row["graph_mode"],
                "evidence": row["evidence_mode"],
                "gold": int(row["gold"]),
                "pg": pg[i].tolist(),
                "pe": pe[i].tolist(),
                "pgnn": mixed_gnn[i].tolist(),
                "alpha": float(alpha[i]),
            })

        print(
            f"[LOADED] seed={seed} fold={fold} "
            f"samples={len(test_rows)}",
            flush=True,
        )

    return all_records


def evaluate(records, accuracy, availability):

    predictions = []

    for row in records:

        audit = simulated_external_audit(
            row["seed"],
            row["case_id"],
            row["rep"],
            row["gold"],
            accuracy,
            availability,
        )

        random_audit = random_audit_control(
            row["seed"],
            row["case_id"],
            row["rep"],
            availability,
        )

        for method in METHODS:

            prediction, requested = decide(
                method,
                np.asarray(row["pg"]),
                np.asarray(row["pe"]),
                np.asarray(row["pgnn"]),
                audit,
                random_audit,
            )

            answered = prediction is not None

            correct = (
                int(prediction == row["gold"])
                if answered
                else 0
            )

            predictions.append({
                "audit_accuracy": accuracy,
                "seed": row["seed"],
                "fold": row["fold"],
                "case_id": row["case_id"],
                "rep": row["rep"],
                "graph": row["graph"],
                "evidence": row["evidence"],
                "model": method,
                "gold": row["gold"],
                "prediction": (
                    prediction
                    if answered
                    else "ABSTAIN"
                ),
                "answered": int(answered),
                "correct": correct,
                "audit_requested": int(requested),
                "audit_available": int(
                    audit is not None
                ),
                "alpha": row["alpha"],
            })

    return predictions


def make_metrics(predictions):

    grouped = defaultdict(list)

    for r in predictions:

        key = (
            r["audit_accuracy"],
            r["graph"],
            r["evidence"],
            r["model"],
        )

        grouped[key].append(r)

    result = []

    for key, rows in sorted(grouped.items()):

        accuracy, graph, evidence, model = key

        n = len(rows)

        answered = sum(
            r["answered"] for r in rows
        )

        correct = sum(
            r["correct"] for r in rows
        )

        requests = sum(
            r["audit_requested"]
            for r in rows
        )

        errors = answered - correct

        result.append({
            "audit_accuracy": accuracy,
            "graph": graph,
            "evidence": evidence,
            "model": model,
            "n": n,
            "coverage": round(answered / n, 5),
            "correct_answer_rate": round(
                correct / n, 5
            ),
            "selective_accuracy": (
                round(correct / answered, 5)
                if answered else ""
            ),
            "selective_risk": (
                round(errors / answered, 5)
                if answered else ""
            ),
            "audit_requests_per_case": round(
                requests / n, 5
            ),
        })

    return result


def save_csv(path, rows):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:

        w = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )

        w.writeheader()
        w.writerows(rows)


def print_summary(metrics, accuracy):

    print("\n" + "=" * 96)
    print(
        f"STEP 107 — INDEPENDENT AUDIT "
        f"ACCURACY={accuracy:.3f}"
    )
    print("=" * 96)

    for graph, evidence in FOCUS:

        print(
            f"\nGRAPH={graph} | "
            f"EVIDENCE={evidence}"
        )

        for model in METHODS:

            matching = [
                r for r in metrics
                if (
                    float(r["audit_accuracy"]) == accuracy
                    and r["graph"] == graph
                    and r["evidence"] == evidence
                    and r["model"] == model
                )
            ]

            if not matching:
                continue

            r = matching[0]

            print(
                f"{model:<28} "
                f"COVERAGE={r['coverage']:.3f} "
                f"CORRECT_ALL={r['correct_answer_rate']:.3f} "
                f"RISK={str(r['selective_risk']):<7} "
                f"AUDIT_COST={r['audit_requests_per_case']:.3f}"
            )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--step105",
        default="outputs/mug_gnn_real/step105",
    )

    parser.add_argument(
        "--cases",
        default=(
            "outputs/mug_gnn_real/"
            "step100a/review_priority.csv"
        ),
    )

    parser.add_argument(
        "--out",
        default="outputs/mug_gnn_real/step107",
    )

    parser.add_argument(
        "--test-repeats",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--audit-accuracies",
        default="0.3333333333333333,0.65,0.85",
    )

    parser.add_argument(
        "--audit-availability",
        type=float,
        default=0.80,
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    args = parser.parse_args()

    if not 0 <= args.audit_availability <= 1:
        raise ValueError(
            "Audit availability must be in [0,1]"
        )

    torch.set_num_threads(2)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print("MUG-GNN STEP 107")
    print("INDEPENDENT PROVENANCE AUDIT SIMULATION")
    print("=" * 96)

    records = load_models_and_predict(args)

    accuracies = [
        float(v)
        for v in args.audit_accuracies.split(",")
    ]

    all_predictions = []
    all_metrics = []

    for accuracy in accuracies:

        if not 0 <= accuracy <= 1:
            raise ValueError(
                f"Invalid accuracy: {accuracy}"
            )

        predictions = evaluate(
            records,
            accuracy,
            args.audit_availability,
        )

        metrics = make_metrics(predictions)

        all_predictions.extend(predictions)
        all_metrics.extend(metrics)

        print_summary(metrics, accuracy)

    save_csv(
        out / "predictions.csv",
        all_predictions,
    )

    save_csv(
        out / "metrics.csv",
        all_metrics,
    )

    limitations = {
        "experiment": "Step 107",
        "trained_checkpoints_reused": True,
        "model_retraining": False,
        "real_provenance_audit": False,
        "synthetic_external_audit": True,
        "real_origin_gold": False,
        "synthetic_gold_used_to_generate_audit": True,
        "gold_used_as_policy_input": False,
        "attack_A_seen_in_step105_training": True,
        "attack_B_unseen_in_step105_training": True,
        "full_spoof_unseen_in_step105_training": True,
        "audit_availability": args.audit_availability,
        "audit_accuracies": accuracies,
        "interpretation": (
            "Tests whether adding an independently "
            "generated audit signal can improve "
            "decisions under coordinated corruption. "
            "It does not establish that such "
            "independent provenance is accessible "
            "in real-world datasets."
        ),
    }

    (
        out / "limitations.json"
    ).write_text(
        json.dumps(
            limitations,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 96)
    print("IMPORTANT INTERPRETATION")
    print("=" * 96)
    print(
        "Independent audit is simulated, "
        "not retrieved from real history."
    )
    print(
        "Correct-answer rate includes abstentions "
        "as non-correct."
    )
    print(
        "Selective risk is error rate "
        "among answered cases only."
    )
    print(
        "Audit cost counts requested audits "
        "per input case."
    )
    print(
        "A policy with zero coverage "
        "has undefined selective risk."
    )
    print("[DONE] STEP 107 COMPLETE")


if __name__ == "__main__":
    main()
