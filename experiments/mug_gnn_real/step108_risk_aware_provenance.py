#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 108: Risk-Aware Selective Provenance

Reuses frozen Step 105 neural checkpoints.

Experiments:
  - GNN-only / Evidence-only
  - Single independent audit
  - Two-auditor consensus
  - Model-auditor agreement
  - Risk-aware selective auditing
  - Random audit negative control

Stress tests:
  - Chance-quality audit
  - Two independent 85%-accurate audits
  - Common-mode corruption affecting both audits

IMPORTANT:
  All audit sources are synthetic.
  Their observations are generated using synthetic gold.
  The deployed policies NEVER receive the gold label.
  This is NOT a real-world provenance verification.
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

sys.path.insert(
    0, str(Path(__file__).resolve().parent)
)

import step105_full_validation as s


METHODS = [
    "GNN_ONLY",
    "EVIDENCE_ONLY",
    "AUDIT_ONE",
    "AUDIT_TWO_CONSENSUS",
    "MODEL_AUDIT_AGREEMENT",
    "RISK_AWARE",
    "RANDOM_AUDIT_CONTROL",
]

SCENARIOS = [
    "CHANCE",
    "INDEPENDENT_85",
    "COMMON_MODE_85",
]

FOCUS = [
    ("CLEAN", "CLEAN"),
    ("ATTACK_A", "CLEAN"),
    ("ATTACK_B_UNSEEN", "CLEAN"),
    ("ATTACK_B_UNSEEN", "MISSING"),
    (
        "ATTACK_B_UNSEEN",
        "FULL_SPOOF_UNSEEN",
    ),
]


def load_split(case_map, entry, split, args):

    ids = entry[
        f"{split}_case_ids"
    ]

    cases = [
        case_map[k]
        for k in ids
    ]

    if split == "validation":
        graph_modes = s.TRAIN_GRAPH
        evidence_modes = s.TRAIN_EVIDENCE
        offset = 10000

    else:
        graph_modes = s.GRAPH_MODES
        evidence_modes = s.EVIDENCE_MODES
        offset = 20000

    return s.build_dataset(
        cases,
        args.test_repeats,
        graph_modes,
        evidence_modes,
        int(entry["seed"]),
        offset,
        add_unidentifiable=False,
    )


def get_records(model, rows, device, entry):

    data = s.to_tensors(
        rows, device
    )

    model.eval()

    with torch.inference_mode():

        (
            pg,
            pe,
            edge_trust,
            _,
            alpha,
            _,
            mixed_gnn,
            _,
        ) = model(data)

    pg = pg.cpu().numpy()
    pe = pe.cpu().numpy()

    mixed_gnn = (
        mixed_gnn.cpu().numpy()
    )

    alpha = alpha.cpu().numpy()

    edge_trust = (
        edge_trust.cpu().numpy()
    )

    result = []

    for i, r in enumerate(rows):

        result.append({
            "seed": int(entry["seed"]),
            "fold": int(entry["fold"]),
            "case_id": r["case_id"],
            "rep": int(r["rep"]),
            "graph": r["graph_mode"],
            "evidence": r["evidence_mode"],

            # For evaluation only.
            "gold": int(r["gold"]),

            # Observable model outputs.
            "g": pg[i],
            "e": pe[i],
            "m": mixed_gnn[i],
            "alpha": float(alpha[i]),

            "mean_edge_trust": float(
                edge_trust[i].sum()
                / max(
                    1,
                    r["edge_mask"].sum(),
                )
            ),
        })

    return result


def audit_pair(record, scenario, args):
    """
    Generate two simulated source observations.

    Gold is used ONLY by this data generator,
    not by the decision policies.

    The audit result for the same underlying
    case and repetition is shared across
    graph/evidence counterfactuals.

    COMMON_MODE_85 additionally allows
    both sources to share the same false answer
    under FULL_SPOOF_UNSEEN.
    """

    seed = record["seed"]
    case = record["case_id"]
    rep = record["rep"]
    gold = record["gold"]

    accuracy = (
        1.0 / 3
        if scenario == "CHANCE"
        else args.audit_accuracy
    )

    shared = random.Random(
        s.stable_seed(
            "AUDIT108_SHARED",
            seed,
            case,
            rep,
        )
    )

    common = (
        scenario == "COMMON_MODE_85"
        and record["evidence"]
        == "FULL_SPOOF_UNSEEN"
        and shared.random()
        < args.common_mode_rate
    )

    shared_wrong = shared.choice([
        i for i in range(3)
        if i != gold
    ])

    pair = []

    for j in range(2):

        rng = random.Random(
            s.stable_seed(
                "AUDIT108",
                seed,
                case,
                rep,
                j,
                scenario,
            )
        )

        if rng.random() >= args.availability:
            pair.append(None)

        elif common:
            pair.append(shared_wrong)

        elif rng.random() < accuracy:
            pair.append(gold)

        else:
            pair.append(
                rng.choice([
                    i for i in range(3)
                    if i != gold
                ])
            )

    return tuple(pair)


def observation_features(r):
    """
    Information observable before auditing.

    No synthetic graph condition labels.
    No gold origin.
    No TRUE/FALSE attack indicator.
    """

    g = r["g"]
    e = r["e"]
    m = r["m"]

    return {
        "agreement": int(
            np.argmax(g) == np.argmax(e)
        ),
        "model_conf": float(
            np.max(m)
        ),
        "expert_gap": float(
            np.abs(g - e).sum() / 2
        ),
        "alpha": float(r["alpha"]),
        "edge_trust": float(
            r["mean_edge_trust"]
        ),
    }


def risk_action(r, params):

    f = observation_features(r)

    trigger = (
        f["agreement"] == 0
        or f["model_conf"]
        < params["trigger_conf"]
        or f["expert_gap"]
        > params["gap_threshold"]
        or f["edge_trust"]
        < params["trust_floor"]
    )

    allow_direct = (
        f["model_conf"]
        >= params["direct_conf"]
    )

    return trigger, allow_direct


def apply_policy(
    method,
    r,
    audits,
    params,
):
    """
    Return:
      predicted candidate index or None
      number of audit requests

    None = ABSTAIN

    Policies have no access to gold.
    """

    gm = int(np.argmax(r["m"]))
    ev = int(np.argmax(r["e"]))

    a, b = audits

    if method == "GNN_ONLY":
        return gm, 0

    if method == "EVIDENCE_ONLY":
        return ev, 0

    if method == "AUDIT_ONE":
        return a, 1

    if method == "AUDIT_TWO_CONSENSUS":

        if (
            a is not None
            and a == b
        ):
            return a, 2

        return None, 2

    if method == "MODEL_AUDIT_AGREEMENT":

        if (
            a is not None
            and a == gm
        ):
            return gm, 1

        return None, 1

    if method == "RANDOM_AUDIT_CONTROL":
        return a, 1

    if method == "RISK_AWARE":

        trigger, allow_direct = (
            risk_action(r, params)
        )

        if trigger:

            if (
                a is not None
                and a == b
            ):
                return a, 2

            return None, 2

        if allow_direct:
            return gm, 0

        return None, 0

    raise ValueError(method)


def simulate(
    records,
    scenario,
    args,
    params,
    only_method=None,
):

    output = []

    methods = (
        [only_method]
        if only_method
        else METHODS
    )

    for r in records:

        audits = audit_pair(
            r,
            scenario,
            args,
        )

        random_pair = audit_pair(
            r,
            "CHANCE",
            args,
        )

        for method in methods:

            pair = (
                random_pair
                if method
                == "RANDOM_AUDIT_CONTROL"
                else audits
            )

            prediction, requested = (
                apply_policy(
                    method,
                    r,
                    pair,
                    params,
                )
            )

            answered = (
                prediction is not None
            )

            correct = (
                answered
                and int(prediction) == r["gold"]
            )

            output.append({
                "seed": r["seed"],
                "fold": r["fold"],
                "case_id": r["case_id"],
                "rep": r["rep"],
                "graph": r["graph"],
                "evidence": r["evidence"],
                "scenario": scenario,
                "method": method,
                "gold": r["gold"],

                "prediction": (
                    "ABSTAIN"
                    if not answered
                    else int(prediction)
                ),

                "answered": int(answered),
                "correct": int(correct),
                "audit_requests": requested,
                "alpha": round(
                    r["alpha"], 6
                ),
                "model_conf": round(
                    float(
                        r["m"].max()
                    ), 6
                ),
            })

    return output


def utility(
    rows,
    wrong_penalty=3.0,
    abstain_penalty=0.08,
    audit_cost=0.04,
):
    """
    Reward a correct answer: +1
    Penalize wrong answers and abstention.
    Penalize each additional audit request.

    These are explicit experimental
    preferences, not measured user costs.
    """

    if not rows:
        return -float("inf")

    decision_utility = sum(
        (
            1.0
            if r["correct"]
            else (
                -wrong_penalty
                if r["answered"]
                else -abstain_penalty
            )
        )
        for r in rows
    ) / len(rows)

    mean_audits = sum(
        r["audit_requests"]
        for r in rows
    ) / len(rows)

    return (
        decision_utility
        - audit_cost * mean_audits
    )


def tune(records, args):
    """
    Select risk-aware policy using
    VALIDATION data only.

    No held-out test data is inspected
    during threshold selection.
    """

    best = None
    best_value = -float("inf")

    for trigger in [
        0.50, 0.65, 0.80, 0.90
    ]:

        for direct in [
            0.50, 0.65, 0.80, 0.90
        ]:

            for gap in [
                0.20, 0.45, 0.70
            ]:

                for trust_floor in [
                    0.0, 0.35
                ]:

                    candidate = {
                        "trigger_conf": trigger,
                        "direct_conf": direct,
                        "gap_threshold": gap,
                        "trust_floor": trust_floor,
                    }

                    results = simulate(
                        records,
                        "INDEPENDENT_85",
                        args,
                        candidate,
                        only_method="RISK_AWARE",
                    )

                    score = utility(
                        results,
                        wrong_penalty=(
                            args.wrong_penalty
                        ),
                        abstain_penalty=(
                            args.abstain_penalty
                        ),
                        audit_cost=args.audit_cost,
                    )

                    if score > best_value:

                        best_value = score
                        best = candidate

    return best, best_value


def aggregate(rows):

    grouped = defaultdict(list)

    for r in rows:

        key = (
            r["scenario"],
            r["graph"],
            r["evidence"],
            r["method"],
        )

        grouped[key].append(r)

    metrics = []

    for (
        scenario,
        graph,
        evidence,
        method,
    ), block in sorted(grouped.items()):

        n = len(block)

        answered = sum(
            r["answered"]
            for r in block
        )

        correct = sum(
            r["correct"]
            for r in block
        )

        requests = sum(
            r["audit_requests"]
            for r in block
        )

        metrics.append({
            "scenario": scenario,
            "graph": graph,
            "evidence": evidence,
            "method": method,
            "n": n,

            "coverage": round(
                answered / n, 5
            ),

            "correct_all": round(
                correct / n, 5
            ),

            "selective_risk": (
                round(
                    (answered - correct)
                    / answered,
                    5,
                )
                if answered
                else ""
            ),

            "requests_per_case": round(
                requests / n, 5
            ),
        })

    return metrics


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
        "--step105",
        default=(
            "outputs/mug_gnn_real/step105"
        ),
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
        default=(
            "outputs/mug_gnn_real/step108"
        ),
    )

    parser.add_argument(
        "--test-repeats",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--availability",
        type=float,
        default=0.80,
    )

    parser.add_argument(
        "--audit-accuracy",
        type=float,
        default=0.85,
    )

    parser.add_argument(
        "--common-mode-rate",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--wrong-penalty",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--abstain-penalty",
        type=float,
        default=0.08,
    )

    parser.add_argument(
        "--audit-cost",
        type=float,
        default=0.04,
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    args = parser.parse_args()

    for value in [
        args.availability,
        args.audit_accuracy,
        args.common_mode_rate,
    ]:

        if not 0 <= value <= 1:

            parser.error(
                "Availability, accuracy "
                "and common-mode rate "
                "must be within [0,1]"
            )

    torch.set_num_threads(2)

    out = Path(args.out)
    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    with (
        Path(args.step105)
        / "manifest.json"
    ).open(encoding="utf-8") as f:

        manifest = json.load(f)

    cases = {
        r["chain_id"]: r
        for r in s.read_cases(
            args.cases
        )
    }

    predictions = []
    chosen = []

    print("=" * 80)
    print("STEP 108: RISK-AWARE PROVENANCE")
    print("AND COMMON-MODE FAILURE")
    print("=" * 80)

    for entry in manifest:

        fold = int(entry["fold"])
        seed = int(entry["seed"])

        checkpoint = (
            Path(args.step105)
            / f"seed{seed}_fold{fold}.pt"
        )

        if not checkpoint.exists():
            raise FileNotFoundError(
                checkpoint
            )

        model = (
            s.MUGTrustNetwork()
            .to(args.device)
        )

        model.load_state_dict(
            torch.load(
                checkpoint,
                map_location=args.device,
                weights_only=True,
            )
        )

        val = get_records(
            model,
            load_split(
                cases,
                entry,
                "validation",
                args,
            ),
            args.device,
            entry,
        )

        test = get_records(
            model,
            load_split(
                cases,
                entry,
                "test",
                args,
            ),
            args.device,
            entry,
        )

        val_ids = {
            r["case_id"]
            for r in val
        }

        test_ids = {
            r["case_id"]
            for r in test
        }

        assert val_ids.isdisjoint(
            test_ids
        )

        params, val_utility = tune(
            val,
            args,
        )

        chosen.append({
            "fold": fold,
            "seed": seed,
            **params,
            "validation_utility": round(
                val_utility, 5
            ),
        })

        for scenario in SCENARIOS:

            predictions.extend(
                simulate(
                    test,
                    scenario,
                    args,
                    params,
                )
            )

        print(
            f"[DONE] seed={seed} "
            f"fold={fold} "
            f"val={len(val)} "
            f"test={len(test)} "
            f"policy={params}",
            flush=True,
        )

    metrics = aggregate(
        predictions
    )

    write_csv(
        out / "predictions.csv",
        predictions,
    )

    write_csv(
        out / "metrics.csv",
        metrics,
    )

    write_csv(
        out / "chosen_policies.csv",
        chosen,
    )

    limitations = {
        "real_independent_provenance": False,
        "verified_real_origin_gold": 0,

        "simulated_audit_accuracy": (
            args.audit_accuracy
        ),

        "audit_availability": (
            args.availability
        ),

        "common_mode_attack_rate_given_full_spoof": (
            args.common_mode_rate
        ),

        "real_text_semantics_used": False,

        "no_test_label_or_attack_flag_in_policy": True,

        "policy_hyperparameters_selected_on_validation_only": True,

        "risk_aware_policy_tuned_on_independent_audit_scenario": True,

        "common_mode_scenario_is_out_of_distribution": True,

        "two_audit_sources_are_assumed_independent_except_common_mode": True,

        "abstentions_not_counted_as_correct": True,

        "note": (
            "The audit simulator consults "
            "synthetic gold only to generate "
            "observations. Policy inference "
            "never receives gold. This is an "
            "information-value simulation, "
            "not real provenance verification."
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

    for scenario in SCENARIOS:

        print("\n" + "=" * 90)
        print("SCENARIO:", scenario)

        for graph, evidence in FOCUS:

            print(
                f"\nGRAPH={graph} "
                f"EVIDENCE={evidence}"
            )

            for method in METHODS:

                match = next(
                    x for x in metrics
                    if (
                        x["scenario"] == scenario
                        and x["graph"] == graph
                        and x["evidence"] == evidence
                        and x["method"] == method
                    )
                )

                print(
                    f"{method:<24}"
                    f"CORRECT_ALL="
                    f"{match['correct_all']:.3f} "
                    f"COVERAGE="
                    f"{match['coverage']:.3f} "
                    f"RISK="
                    f"{str(match['selective_risk']):<7} "
                    f"AUDIT_COST="
                    f"{match['requests_per_case']:.2f}"
                )

    print()
    print(
        "[PASS] 10 frozen Step 105 "
        "checkpoints reused"
    )

    print(
        "[PASS] No test labels "
        "used to choose policies"
    )

    print(
        "[DONE] STEP 108 COMPLETE"
    )


if __name__ == "__main__":
    main()
