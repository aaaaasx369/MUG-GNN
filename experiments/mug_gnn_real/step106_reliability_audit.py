#!/usr/bin/env python3
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

SOURCE = Path(
    "outputs/mug_gnn_real/step105/predictions.csv"
)
OUT = Path("outputs/mug_gnn_real/step106")
OUT.mkdir(parents=True, exist_ok=True)

with SOURCE.open(
    encoding="utf-8-sig", newline=""
) as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise RuntimeError("No Step 105 predictions found")

models = [
    "M1_GRAPH",
    "M2_EVIDENCE",
    "M3_FIXED_50",
    "M4_RELIABILITY_GATE",
    "M5_EDGE_TRUST_GNN",
]

conditions = [
    ("CLEAN", "CLEAN"),
    ("ATTACK_A", "CLEAN"),
    ("ATTACK_B_UNSEEN", "CLEAN"),
    ("ATTACK_B_UNSEEN", "MISSING"),
    ("ATTACK_B_UNSEEN", "FULL_SPOOF_UNSEEN"),
    ("IDENTICAL_OBSERVATION", "MISSING"),
]

thresholds = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

results = []

print("=" * 90)
print("STEP 106A — RELIABILITY / SELECTIVE RISK AUDIT")
print("=" * 90)

for graph, evidence in conditions:

    print(f"\nGRAPH={graph} | EVIDENCE={evidence}")
    print("-" * 90)

    for model in models:
        group = [
            r for r in rows
            if r["graph"] == graph
            and r["evidence"] == evidence
            and r["model"] == model
        ]

        if not group:
            continue

        correct = [
            int(r["correct"])
            for r in group
        ]

        conf = [
            float(r["confidence"])
            for r in group
        ]

        n = len(group)
        em = sum(correct) / n

        mean_correct_conf = (
            sum(c for c, y in zip(conf, correct) if y)
            / max(1, sum(correct))
        )

        mean_wrong_conf = (
            sum(c for c, y in zip(conf, correct) if not y)
            / max(1, n - sum(correct))
        )

        print(
            f"{model:<24}"
            f"EM={em:.3f} "
            f"CONF_CORRECT={mean_correct_conf:.3f} "
            f"CONF_WRONG={mean_wrong_conf:.3f}"
        )

        for threshold in thresholds:
            selected = [
                i for i, c in enumerate(conf)
                if c >= threshold
            ]

            coverage = len(selected) / n

            risk = (
                sum(1 - correct[i] for i in selected)
                / len(selected)
                if selected else None
            )

            results.append({
                "graph": graph,
                "evidence": evidence,
                "model": model,
                "threshold": threshold,
                "n": n,
                "em": em,
                "coverage": coverage,
                "selective_risk": risk,
                "mean_correct_confidence": mean_correct_conf,
                "mean_wrong_confidence": mean_wrong_conf,
            })

        if model in {
            "M4_RELIABILITY_GATE",
            "M5_EDGE_TRUST_GNN",
        }:
            alphas = [
                float(r["gate_alpha"])
                for r in group
                if r["gate_alpha"] != ""
            ]

            if alphas:
                print(
                    "  ALPHA:",
                    f"min={min(alphas):.3f}",
                    f"mean={sum(alphas)/len(alphas):.3f}",
                    f"max={max(alphas):.3f}",
                )

output = OUT / "risk_coverage.csv"

with output.open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )
    writer.writeheader()
    writer.writerows(results)

print()
print("=" * 90)
print("KEY SAFETY CHECK")
print("=" * 90)

for model in [
    "M2_EVIDENCE",
    "M4_RELIABILITY_GATE",
    "M5_EDGE_TRUST_GNN",
]:
    print(f"\nMODEL: {model}")

    for threshold in [0.7, 0.8, 0.9]:
        matching = [
            r for r in results
            if r["model"] == model
            and r["graph"] == "ATTACK_B_UNSEEN"
            and r["evidence"] == "FULL_SPOOF_UNSEEN"
            and r["threshold"] == threshold
        ]

        if not matching:
            continue

        r = matching[0]

        risk = r["selective_risk"]

        print(
            f"threshold={threshold:.2f} "
            f"coverage={r['coverage']:.3f} "
            f"risk={risk if risk is not None else 'N/A'}"
        )

print()
print("Saved:", output)
print("[DONE] STEP 106A COMPLETE")
