#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 109A — Paired Counterfactual Audit

Uses the original Step 108 experiment runner,
but replaces its audit simulator.

Properties:
  1. The independent/common scenarios share
     the same baseline audit observations.
  2. Only the common-mode intervention changes
     the affected observations.
  3. Non-target conditions must be identical.
  4. Paired differences are reported.
  5. Case-cluster bootstrap is exploratory.

No model retraining.
No test gold in inference policies.
All audits remain synthetic.
"""

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import step108_risk_aware_provenance as original

OUT = Path(
    "outputs/mug_gnn_real/step109a"
)
OUT.mkdir(parents=True, exist_ok=True)


def paired_audit_pair(record, scenario, args):
    """
    Paired audit intervention.

    The base observations are EXACTLY the same
    in INDEPENDENT_85 and COMMON_MODE_85.

    When common-mode contamination is activated,
    both available auditors receive the same
    fabricated incorrect candidate.

    Gold is used only for generating synthetic
    observations, never inside the policy.
    """

    seed = record["seed"]
    case_id = record["case_id"]
    rep = record["rep"]
    gold = int(record["gold"])

    accuracy = (
        1 / 3
        if scenario == "CHANCE"
        else args.audit_accuracy
    )

    base_pair = []

    for source in range(2):
        rng = random.Random(
            original.s.stable_seed(
                "STEP109A_BASE",
                seed,
                case_id,
                rep,
                source,
                "CHANCE" if scenario == "CHANCE"
                else "MAIN",
            )
        )

        if rng.random() >= args.availability:
            base_pair.append(None)
            continue

        if rng.random() < accuracy:
            base_pair.append(gold)
        else:
            wrong = [
                i for i in range(3)
                if i != gold
            ]
            base_pair.append(rng.choice(wrong))

    if scenario != "COMMON_MODE_85":
        return tuple(base_pair)

    # Intervention is restricted to simultaneous
    # corruption of graph/evidence conditions.
    if record["evidence"] != "FULL_SPOOF_UNSEEN":
        return tuple(base_pair)

    rng = random.Random(
        original.s.stable_seed(
            "STEP109A_INTERVENTION",
            seed,
            case_id,
            rep,
        )
    )

    if rng.random() >= args.common_mode_rate:
        return tuple(base_pair)

    wrong = rng.choice(
        [i for i in range(3) if i != gold]
    )

    # Preserve the original availability masks.
    return tuple(
        None if value is None else wrong
        for value in base_pair
    )


def load_rows(path):
    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return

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


def run_original_experiment():
    """
    Original Step 108 main() remains responsible
    for loading checkpoints and tuning on
    validation only.

    The only replacement is audit_pair().
    """

    original.audit_pair = paired_audit_pair

    sys.argv = [
        "step108_risk_aware_provenance.py",
        "--out", str(OUT),
        "--test-repeats", "20",
        "--availability", "0.80",
        "--audit-accuracy", "0.85",
        "--common-mode-rate", "0.50",
        "--wrong-penalty", "3.0",
        "--abstain-penalty", "0.08",
        "--audit-cost", "0.04",
        "--device", "cpu",
    ]

    original.main()


def summary(block):
    n = len(block)
    if not n:
        return {
            "correct_all": float("nan"),
            "coverage": float("nan"),
            "risk": float("nan"),
            "audits": float("nan"),
        }

    correct = sum(int(x["correct"]) for x in block)
    answered = sum(int(x["answered"]) for x in block)

    return {
        "correct_all": correct / n,
        "coverage": answered / n,
        "risk": (
            (answered - correct) / answered
            if answered else float("nan")
        ),
        "audits": (
            sum(int(x["audit_requests"]) for x in block)
            / n
        ),
    }


def bootstrap_case_delta(pairs, metric, repeats=2000):
    """
    Cluster bootstrap over case_id.

    This accounts for repeated counterfactual
    samples belonging to the same case.

    With only ~10 independent case anchors,
    results are exploratory.
    """

    grouped = defaultdict(list)

    for a, b in pairs:
        grouped[a["case_id"]].append((a, b))

    cases = sorted(grouped)

    if len(cases) < 2:
        return float("nan"), float("nan")

    rng = np.random.default_rng(1092026)

    deltas = []

    for _ in range(repeats):
        sampled = rng.choice(
            cases,
            size=len(cases),
            replace=True,
        )

        chosen = [
            item
            for case in sampled
            for item in grouped[case]
        ]

        a = [x[0] for x in chosen]
        b = [x[1] for x in chosen]

        va = summary(a)[metric]
        vb = summary(b)[metric]

        if np.isfinite(va) and np.isfinite(vb):
            deltas.append(vb - va)

    if not deltas:
        return float("nan"), float("nan")

    return (
        float(np.percentile(deltas, 2.5)),
        float(np.percentile(deltas, 97.5)),
    )


def main():
    run_original_experiment()

    rows = load_rows(
        OUT / "predictions.csv"
    )

    index = defaultdict(dict)

    for row in rows:
        key = (
            row["seed"],
            row["fold"],
            row["case_id"],
            row["rep"],
            row["graph"],
            row["evidence"],
            row["method"],
        )

        scenario = row["scenario"]

        if scenario in (
            "INDEPENDENT_85",
            "COMMON_MODE_85",
        ):
            if scenario in index[key]:
                raise AssertionError(
                    "Duplicate paired prediction"
                )
            index[key][scenario] = row

    pairs = []

    for key, value in index.items():
        if set(value) != {
            "INDEPENDENT_85",
            "COMMON_MODE_85",
        }:
            raise AssertionError(
                f"Missing counterfactual: {key}"
            )

        pairs.append((
            value["INDEPENDENT_85"],
            value["COMMON_MODE_85"],
        ))

    unaffected = [
        (a, b)
        for a, b in pairs
        if a["evidence"] != "FULL_SPOOF_UNSEEN"
    ]

    for a, b in unaffected:
        for field in (
            "prediction",
            "answered",
            "correct",
            "audit_requests",
        ):
            if a[field] != b[field]:
                raise AssertionError(
                    "Unintended change in "
                    f"{field}: {a['graph']} / "
                    f"{a['evidence']}"
                )

    print()
    print("=" * 90)
    print("STEP 109A PAIRED VALIDATION")
    print("=" * 90)

    print(
        "[PASS] Matched pairs:",
        len(pairs)
    )

    print(
        "[PASS] Unaffected pairs exactly equal:",
        len(unaffected)
    )

    grouped = defaultdict(list)

    for a, b in pairs:
        key = (
            a["graph"],
            a["evidence"],
            a["method"],
        )
        grouped[key].append((a, b))

    output = []

    for (graph, evidence, method), block in sorted(
        grouped.items()
    ):
        independent = [x[0] for x in block]
        common = [x[1] for x in block]

        a = summary(independent)
        b = summary(common)

        changed = sum(
            x["prediction"] != y["prediction"]
            for x, y in block
        )

        ci_low, ci_high = bootstrap_case_delta(
            block,
            "correct_all",
        )

        output.append({
            "graph": graph,
            "evidence": evidence,
            "method": method,
            "n": len(block),
            "changed_predictions": changed,
            "independent_correct_all": round(
                a["correct_all"], 6
            ),
            "common_correct_all": round(
                b["correct_all"], 6
            ),
            "delta_correct_all": round(
                b["correct_all"] - a["correct_all"],
                6,
            ),
            "delta_ci95_low": round(ci_low, 6),
            "delta_ci95_high": round(ci_high, 6),
            "independent_coverage": round(
                a["coverage"], 6
            ),
            "common_coverage": round(
                b["coverage"], 6
            ),
            "independent_risk": round(
                a["risk"], 6
            ) if np.isfinite(a["risk"]) else "",
            "common_risk": round(
                b["risk"], 6
            ) if np.isfinite(b["risk"]) else "",
            "independent_audits": round(
                a["audits"], 6
            ),
            "common_audits": round(
                b["audits"], 6
            ),
        })

    write_csv(
        OUT / "paired_effects.csv",
        output,
    )

    print()
    print("=" * 90)
    print("PAIRED COMMON-MODE EFFECT")
    print("Graph=ATTACK_B_UNSEEN")
    print("Evidence=FULL_SPOOF_UNSEEN")
    print("=" * 90)

    for row in output:
        if (
            row["graph"] == "ATTACK_B_UNSEEN"
            and row["evidence"] == "FULL_SPOOF_UNSEEN"
        ):
            print(
                f"{row['method']:<26}"
                f"before={row['independent_correct_all']:.3f} "
                f"after={row['common_correct_all']:.3f} "
                f"delta={row['delta_correct_all']:+.3f} "
                f"CI=[{row['delta_ci95_low']:+.3f},"
                f"{row['delta_ci95_high']:+.3f}]"
            )

    print()
    print(
        "Only synthetic common-mode interventions "
        "differ between paired conditions."
    )
    print(
        "Bootstrap uncertainty is case-clustered "
        "and exploratory."
    )
    print("[DONE] STEP 109A COMPLETE")


if __name__ == "__main__":
    main()
