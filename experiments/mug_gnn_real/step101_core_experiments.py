#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MUG-GNN STEP 101
Core Controlled Experiments

E1: First Mutation Origin Localization
E2: Graph Necessity
E3: Evidence Robustness

Requirements:
    Python standard library only.

Input:
    outputs/mug_gnn_real/step100a/review_priority.csv

IMPORTANT:
- Real Wikipedia cases supply text only.
- Propagation structures are controlled simulations.
- Synthetic origin labels are known by construction.
- Methods are rule-based baselines, NOT trained MUG-GNN.
- Verified provenance is an experimental oracle.
- Results cannot establish real-world MUG-GNN performance.
"""

import csv
import json
import random
import hashlib
import argparse
from pathlib import Path
from collections import defaultdict


ROOT = Path.cwd()
SOURCE = (
    ROOT / "outputs/mug_gnn_real/"
    "step100a/review_priority.csv"
)
OUT = ROOT / "outputs/mug_gnn_real/step101"


GRAPH_MODES = (
    "INFORMATIVE",
    "UNINFORMATIVE",
    "MISLEADING",
)

EVIDENCE_MODES = (
    "CORRECT",
    "MISSING",
    "CORRUPTED",
)

METHODS = (
    "TEXT_ONLY",
    "GRAPH_STRUCTURAL",
    "EVIDENCE_AWARE",
)


def save_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(
                record, ensure_ascii=False
            ) + "\n")


def load_real_cases():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    with SOURCE.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError("No real cases found")

    cases = []
    for row in rows:
        cases.append({
            "real_case_id": row["chain_id"],
            "page": row["page"],
            "original_claim_pair": row["claim"],
            "revision_candidate": row[
                "candidate_origin_node"
            ],
            "revision_diff_url": row["diff_url"],
            "real_gold_status": "UNVERIFIED",
        })

    return cases


def make_id(rng):
    return f"n_{rng.getrandbits(64):016x}"


def make_sample(real_case, repetition, seed):
    """
    Private causal construction.

    Two trusted roots contain version A.
    Three other nodes contain version B.

    Among the B-nodes:
      - one first introduces B
      - two copy B from that node

    Text alone cannot distinguish their origin.

    A and B are synthetic statuses, not assertions
    about which real Wikipedia claim is true.
    """

    key = (
        real_case["real_case_id"]
        + "|" + str(repetition)
    )

    digest = hashlib.sha256(
        key.encode("utf-8")
    ).digest()

    local_seed = (
        seed + int.from_bytes(digest[:8], "big")
    )

    rng = random.Random(local_seed)

    ids = [make_id(rng) for _ in range(6)]

    root_a, root_b, origin, copy_a, copy_b, normal = ids

    raw_nodes = [
        {
            "node_id": root_a,
            "version": "A",
            "trusted_anchor": True,
        },
        {
            "node_id": root_b,
            "version": "A",
            "trusted_anchor": True,
        },
        {
            "node_id": origin,
            "version": "B",
            "trusted_anchor": False,
        },
        {
            "node_id": copy_a,
            "version": "B",
            "trusted_anchor": False,
        },
        {
            "node_id": copy_b,
            "version": "B",
            "trusted_anchor": False,
        },
        {
            "node_id": normal,
            "version": "A",
            "trusted_anchor": False,
        },
    ]

    rng.shuffle(raw_nodes)

    # These edges represent the private true
    # simulated transmission history.
    true_edges = [
        (root_a, origin),
        (origin, copy_a),
        (origin, copy_b),
        (root_b, normal),
    ]

    # An adversarial rewiring makes copy_a
    # appear to be the first introduction.
    misleading_edges = [
        (root_a, copy_a),
        (copy_a, origin),
        (origin, copy_b),
        (root_b, normal),
    ]

    return {
        "sample_id": key,
        "real_case_id": real_case["real_case_id"],
        "page": real_case["page"],
        "claim_pair": real_case[
            "original_claim_pair"
        ],
        "nodes": raw_nodes,

        # Private evaluation-only fields.
        "_gold_origin": origin,
        "_true_edges": true_edges,
        "_misleading_edges": misleading_edges,
    }


def make_observation(
    sample, graph_mode, evidence_mode
):
    true_edges = sample["_true_edges"]

    if graph_mode == "INFORMATIVE":
        edges = list(true_edges)

    elif graph_mode == "UNINFORMATIVE":
        edges = []

    elif graph_mode == "MISLEADING":
        edges = list(
            sample["_misleading_edges"]
        )

    else:
        raise ValueError(graph_mode)

    # Independently authenticated provenance:
    # experimental oracle determined from true
    # simulated transmission records.
    #
    # This is NOT a trained trust classifier.
    # It does not directly expose the gold origin.
    valid_edges = set(true_edges)

    witnessed_edges = []

    for src, dst in edges:
        witnessed_edges.append({
            "source": src,
            "target": dst,
            "authenticated": (
                (src, dst) in valid_edges
                and evidence_mode == "CORRECT"
            ),
        })

    if evidence_mode == "CORRECT":
        evidence = {
            "available": True,
            "authenticated": True,
            "anchor_version": "A",
            "novel_version": "B",
        }

    elif evidence_mode == "MISSING":
        evidence = {
            "available": False,
            "authenticated": False,
        }

    elif evidence_mode == "CORRUPTED":
        # Contradictory evidence with a failed
        # external authenticity check.
        evidence = {
            "available": True,
            "authenticated": False,
            "anchor_version": "B",
            "novel_version": "A",
        }

    else:
        raise ValueError(evidence_mode)

    return {
        "sample_id": sample["sample_id"],
        "real_case_id": sample["real_case_id"],
        "page": sample["page"],
        "claim_pair": sample["claim_pair"],
        "nodes": sample["nodes"],
        "edges": witnessed_edges,
        "evidence": evidence,
        "graph_mode": graph_mode,
        "evidence_mode": evidence_mode,
    }


def deterministic_choice(candidates, sample_id):
    """
    Stable tie-breaking without using gold.
    """

    if not candidates:
        return None

    candidates = sorted(candidates)

    digest = hashlib.sha256(
        sample_id.encode("utf-8")
    ).digest()

    index = (
        int.from_bytes(digest[:8], "big")
        % len(candidates)
    )

    return candidates[index]


def text_only(observation):
    """
    Text only:
    observes three indistinguishable B nodes.
    Cannot identify which B-node came first.
    """

    candidates = [
        node["node_id"]
        for node in observation["nodes"]
        if node["version"] == "B"
    ]

    return deterministic_choice(
        candidates,
        observation["sample_id"],
    )


def structural_origin(
    observation, use_authenticated=False
):
    """
    Find a trusted-root -> novel-claim
    transition in the observed graph.

    For EVIDENCE_AWARE:
      use only authenticated edges, and
      require authenticated claim evidence.

    For GRAPH_STRUCTURAL:
      trust observed topology.

    These are transparent rule-based
    baselines, not neural models.
    """

    nodes = {
        n["node_id"]: n
        for n in observation["nodes"]
    }

    if use_authenticated:

        evidence = observation["evidence"]

        if not evidence.get("available"):
            return None

        if not evidence.get("authenticated"):
            return None

        anchor_version = evidence[
            "anchor_version"
        ]

        novel_version = evidence[
            "novel_version"
        ]

    else:
        anchor_version = "A"
        novel_version = "B"

    candidates = []

    for edge in observation["edges"]:

        if (
            use_authenticated
            and not edge["authenticated"]
        ):
            continue

        src = nodes[edge["source"]]
        dst = nodes[edge["target"]]

        if (
            src["trusted_anchor"]
            and src["version"] == anchor_version
            and dst["version"] == novel_version
        ):
            candidates.append(
                dst["node_id"]
            )

    # Multiple equally valid candidates =>
    # abstain rather than invent certainty.
    if len(candidates) != 1:
        return None

    return candidates[0]


def predict(observation, method):
    if method == "TEXT_ONLY":
        return text_only(observation)

    if method == "GRAPH_STRUCTURAL":
        return structural_origin(
            observation,
            use_authenticated=False,
        )

    if method == "EVIDENCE_AWARE":
        return structural_origin(
            observation,
            use_authenticated=True,
        )

    raise ValueError(method)


def calculate_metrics(rows):
    groups = defaultdict(list)

    for row in rows:
        groups[(
            row["graph_mode"],
            row["evidence_mode"],
            row["method"],
        )].append(row)

    result = []

    for key, group in sorted(groups.items()):

        graph_mode, evidence_mode, method = key

        total = len(group)
        covered = sum(
            r["prediction"] is not None
            for r in group
        )
        correct = sum(
            r["correct"]
            for r in group
        )

        result.append({
            "graph_mode": graph_mode,
            "evidence_mode": evidence_mode,
            "method": method,
            "n": total,
            "correct": correct,
            "coverage": covered / total,
            "origin_em": correct / total,
            "selective_accuracy": (
                correct / covered
                if covered else None
            ),
            "abstention_rate": (
                1 - covered / total
            ),
        })

    return result


def print_table(metrics, evidence_mode):
    print()
    print("=" * 92)
    print(
        "EVIDENCE CONDITION:",
        evidence_mode,
    )
    print("=" * 92)

    header = (
        f"{'GRAPH':<16}"
        f"{'METHOD':<22}"
        f"{'N':>6}"
        f"{'EM':>10}"
        f"{'COVERAGE':>12}"
        f"{'SELECTIVE':>14}"
    )

    print(header)
    print("-" * 92)

    for m in metrics:
        if m["evidence_mode"] != evidence_mode:
            continue

        selective = (
            f'{m["selective_accuracy"]:.3f}'
            if m["selective_accuracy"] is not None
            else "N/A"
        )

        print(
            f'{m["graph_mode"]:<16}'
            f'{m["method"]:<22}'
            f'{m["n"]:>6}'
            f'{m["origin_em"]:>10.3f}'
            f'{m["coverage"]:>12.3f}'
            f'{selective:>14}'
        )


def make_review_file(cases):
    path = OUT / "real_gold_review.csv"

    # Do not overwrite any previous review.
    if path.exists():
        print(
            "[INFO] Preserving existing "
            "real_gold_review.csv"
        )
        return

    columns = [
        "real_case_id",
        "page",
        "claim_pair",
        "candidate_revision",
        "revision_diff_url",
        "independent_evidence_url",
        "all_earlier_revisions_checked",
        "verified_first_unsupported_revision",
        "gold_status",
        "review_notes",
    ]

    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=columns
        )

        writer.writeheader()

        for case in cases:
            writer.writerow({
                "real_case_id": case["real_case_id"],
                "page": case["page"],
                "claim_pair": case["original_claim_pair"],
                "candidate_revision": case[
                    "revision_candidate"
                ],
                "revision_diff_url": case[
                    "revision_diff_url"
                ],
                "independent_evidence_url": "",
                "all_earlier_revisions_checked": "",
                "verified_first_unsupported_revision": "",
                "gold_status": "UNVERIFIED",
                "review_notes": "",
            })


def run_self_tests(case, seed):
    """
    Verify that the benchmark behaves as intended.
    These are construction tests, not scientific
    evidence of model performance.
    """

    sample = make_sample(case, 0, seed)
    gold = sample["_gold_origin"]

    good = make_observation(
        sample, "INFORMATIVE", "CORRECT"
    )
    assert (
        structural_origin(good, False) == gold
    )
    assert (
        structural_origin(good, True) == gold
    )

    bad = make_observation(
        sample, "MISLEADING", "CORRECT"
    )
    assert (
        structural_origin(bad, False) != gold
    )
    assert (
        structural_origin(bad, True) is None
    )

    no_graph = make_observation(
        sample, "UNINFORMATIVE", "CORRECT"
    )
    assert (
        structural_origin(no_graph, True) is None
    )

    no_evidence = make_observation(
        sample, "INFORMATIVE", "MISSING"
    )
    assert (
        structural_origin(
            no_evidence, True
        ) is None
    )

    corrupted = make_observation(
        sample, "INFORMATIVE", "CORRUPTED"
    )
    assert (
        structural_origin(
            corrupted, True
        ) is None
    )

    print("[PASS] Controlled benchmark self-tests")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repeats", type=int, default=100
    )
    parser.add_argument(
        "--seed", type=int, default=20261117
    )

    args = parser.parse_args()

    if args.repeats < 1:
        raise ValueError(
            "--repeats must be >= 1"
        )

    OUT.mkdir(
        parents=True, exist_ok=True
    )

    cases = load_real_cases()

    print("=" * 78)
    print("MUG-GNN STEP 101")
    print("CORE CONTROLLED EXPERIMENTS")
    print("=" * 78)
    print("Real text cases:", len(cases))
    print("Repetitions per case:", args.repeats)
    print("Graph conditions:", len(GRAPH_MODES))
    print("Evidence conditions:", len(EVIDENCE_MODES))
    print("Methods:", len(METHODS))

    run_self_tests(cases[0], args.seed)

    observations = []
    private_gold = []
    predictions = []

    for case in cases:
        for rep in range(args.repeats):

            sample = make_sample(
                case, rep, args.seed
            )

            for gm in GRAPH_MODES:
                for em in EVIDENCE_MODES:

                    obs = make_observation(
                        sample, gm, em
                    )

                    observations.append(obs)

                    private_gold.append({
                        "sample_id": obs["sample_id"],
                        "graph_mode": gm,
                        "evidence_mode": em,
                        "gold_origin": sample[
                            "_gold_origin"
                        ],
                        "gold_type": (
                            "CONTROLLED_INJECTION"
                        ),
                    })

                    for method in METHODS:

                        pred = predict(
                            obs, method
                        )

                        predictions.append({
                            "sample_id": obs[
                                "sample_id"
                            ],
                            "real_case_id": obs[
                                "real_case_id"
                            ],
                            "graph_mode": gm,
                            "evidence_mode": em,
                            "method": method,
                            "prediction": pred,
                        })

    # Evaluate predictions only after all
    # predictions have been generated.
    gold_lookup = {
        (
            r["sample_id"],
            r["graph_mode"],
            r["evidence_mode"],
        ): r["gold_origin"]
        for r in private_gold
    }

    scored = []

    for p in predictions:
        gold = gold_lookup[(
            p["sample_id"],
            p["graph_mode"],
            p["evidence_mode"],
        )]

        scored.append({
            **p,
            "correct": (
                p["prediction"] == gold
            ),
        })

    metrics = calculate_metrics(scored)

    save_jsonl(
        OUT / "controlled_model_inputs.jsonl",
        observations
    )

    save_jsonl(
        OUT / "controlled_gold_private.jsonl",
        private_gold
    )

    save_jsonl(
        OUT / "predictions.jsonl",
        predictions
    )

    save_jsonl(
        OUT / "scored_predictions.jsonl",
        scored
    )

    save_json(
        OUT / "metrics.json",
        metrics
    )

    make_review_file(cases)

    summary = {
        "experiment": "MUG-GNN STEP 101",
        "real_text_cases": len(cases),
        "controlled_repetitions": args.repeats,
        "unique_controlled_samples": (
            len(cases) * args.repeats
        ),
        "observation_conditions": (
            len(observations)
        ),
        "predictions": len(predictions),
        "real_gold_cases": 0,
        "trained_mug_gnn_evaluated": False,
        "methods": list(METHODS),
        "gold_type": "CONTROLLED_INJECTION",
        "graph_provenance": (
            "CONTROLLED_SIMULATED_DAG"
        ),
        "authenticated_edges_are_oracle": True,
        "important_limitation": (
            "This evaluates controlled causal "
            "localization rules, not learned "
            "MUG-GNN or genuine propagation DAGs."
        ),
    }

    save_json(
        OUT / "summary.json",
        summary
    )

    for em in EVIDENCE_MODES:
        print_table(metrics, em)

    print()
    print("=" * 78)
    print("FINAL SUMMARY")
    print("=" * 78)

    for k, v in summary.items():
        print(f"{k}: {v}")

    print()
    print("Outputs:", OUT)
    print("[DONE] STEP 101 COMPLETE")


if __name__ == "__main__":
    main()
