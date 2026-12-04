#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MUG-GNN STEP 100A

Real Revision Origin Benchmark Preparation

Input:
    step99c/revision_chains.jsonl
    step99c/review_candidates.csv

Output:
    step100a/provisional_benchmark.jsonl
    step100a/review_priority.csv
    step100a/adjudication.csv
    step100a/model_inventory.json
    step100a/summary.json
    step100a/review_report.txt

Important:
    Structural Silver != Verified Unsupported Origin.
    No Qwen or LLM is required.
    No frozen-model predictions are fabricated.
"""

import csv
import json
import re
import os
import collections
from pathlib import Path


ROOT = Path.cwd()

BASE = ROOT / "outputs/mug_gnn_real"

CHAIN_FILE = (
    BASE / "step99c/revision_chains.jsonl"
)

REVIEW_FILE = (
    BASE / "step99c/review_candidates.csv"
)

OUT = BASE / "step100a"
OUT.mkdir(parents=True, exist_ok=True)


# Priority cases identified through actual
# Wikipedia revision differences.
#
# These are candidate positions, not Gold truth.

KNOWN_CANDIDATES = {
    "5ebbf32ac9e77c0009294e95": {
        "edge": 3,
        "kind": "BIRTH_YEAR_CHANGE_AND_REVERSION",
        "description": "1988 -> 1973 -> 1988",
    },

    "5ebbf32bc9e77c00092951e6": {
        "edge": 3,
        "kind": "HISTORICAL_DATE_CHANGE_AND_REVERSION",
        "description": "1839-1841 -> 2000-2013 -> original",
    },

    "5ea2d97dc9e77c0009cdae67": {
        "edge": 4,
        "kind": "SUSPECTED_ENTITY_SUBSTITUTION",
        "description": "Sebastian Vettel -> Mario Balotelli",
    },

    "5ec5598ec9e77c000842c6d7": {
        "edge": 3,
        "kind": "SUSPECTED_PAGE_VANDALISM",
        "description": "American -> Indian plus unrelated inserted text",
    },
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            obj,
            f,
            ensure_ascii=False,
            indent=2,
        )


def write_csv(path, rows, columns):
    with open(
        path,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=columns,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)


def read_review_candidates():
    if not REVIEW_FILE.exists():
        return {}

    with open(
        REVIEW_FILE,
        encoding="utf-8-sig",
        newline="",
    ) as f:
        rows = list(csv.DictReader(f))

    result = {}

    for row in rows:
        key = (
            row["chain_id"],
            int(row["edge_index"]),
        )

        result[key] = row

    return result


def discover_models():
    """
    Discover model files and relevant source code.

    Inventory only:
    Does not load arbitrary checkpoints or assume
    that filenames prove model identity.
    """

    search_roots = [
        ROOT / "experiments",
        ROOT / "outputs",
        ROOT / "models",
        ROOT / "checkpoints",
    ]

    ckpts = []
    sources = []

    seen = set()

    for search_root in search_roots:

        if not search_root.exists():
            continue

        for directory, subdirs, files in os.walk(
            search_root
        ):

            subdirs[:] = [
                name for name in subdirs
                if name not in {
                    ".git",
                    "site-packages",
                    "__pycache__",
                    "node_modules",
                    "wiki_cache",
                }
            ]

            for filename in files:

                path = Path(directory) / filename

                try:
                    relative = str(
                        path.relative_to(ROOT)
                    )
                except ValueError:
                    continue

                if relative in seen:
                    continue

                seen.add(relative)

                low = relative.lower()

                if path.suffix.lower() in {
                    ".pt", ".pth", ".ckpt"
                }:
                    ckpts.append(relative)

                elif path.suffix == ".py":

                    if any(
                        word in low
                        for word in [
                            "mug",
                            "gnn",
                            "origin",
                            "mutation",
                        ]
                    ):
                        sources.append(relative)

    return {
        "checkpoints": sorted(ckpts),
        "source_files": sorted(sources),
        "checkpoint_count": len(ckpts),
        "source_file_count": len(sources),
        "checkpoint_loaded": False,
        "frozen_inference_completed": False,
    }


def find_candidate(chain, review_index):
    case_id = chain["case_id"]
    cid = chain["chain_id"]

    if case_id in KNOWN_CANDIDATES:

        info = KNOWN_CANDIDATES[case_id]
        edge_number = info["edge"]

        if edge_number <= len(chain["edges"]):

            return {
                "edge_index": edge_number,
                "source": chain["edges"][
                    edge_number - 1
                ]["source"],
                "target": chain["edges"][
                    edge_number - 1
                ]["target"],
                "candidate_type": info["kind"],
                "reason": info["description"],
                "selection_method": (
                    "PREVIOUSLY_OBSERVED_REVISION_DIFF"
                ),
                "requires_independent_verification": True,
            }

    # For other cases, use previous automated
    # ranking as a source of REVIEW candidates.
    #
    # We only use candidates explicitly marked
    # with a text-level reversal.
    # Such reversal does not imply factual error.

    options = []

    for index, edge in enumerate(
        chain["edges"], 1
    ):
        row = review_index.get(
            (cid, index)
        )

        if row is None:
            continue

        reverted = str(
            row.get("exact_next_revert", "")
        ).lower() == "true"

        if not reverted:
            continue

        try:
            score = float(
                row.get("priority_score", 0)
            )
        except ValueError:
            score = 0

        options.append((score, index, edge))

    if not options:
        return None

    options.sort(
        key=lambda x: (
            -x[0], x[1]
        )
    )

    _, index, edge = options[0]

    return {
        "edge_index": index,
        "source": edge["source"],
        "target": edge["target"],
        "candidate_type": (
            "TEXTUAL_REVERSION_CANDIDATE"
        ),
        "reason": (
            "A subsequent revision appears "
            "to restore previous text. "
            "Factual support is unverified."
        ),
        "selection_method": (
            "AUTOMATED_REVERSION_HEURISTIC"
        ),
        "requires_independent_verification": True,
    }


def main():

    chains = list(
        read_jsonl(CHAIN_FILE)
    )

    review_index = read_review_candidates()

    provisional = []
    priority = []
    adjudication = []

    total_nodes = 0
    total_edges = 0

    status_counter = collections.Counter()

    report = [
        "=" * 75,
        "MUG-GNN STEP 100A",
        "REAL ORIGIN BENCHMARK PREPARATION",
        "=" * 75,
        "",
    ]

    for chain in chains:

        cid = chain["chain_id"]
        case_id = chain["case_id"]

        if not chain.get(
            "is_verified_revision_chain", False
        ):
            raise RuntimeError(
                f"Unverified revision chain: {cid}"
            )

        nodes = chain["nodes"]
        edges = chain["edges"]

        if len(nodes) < 3:
            raise RuntimeError(
                f"Chain too short: {cid}"
            )

        if len(edges) != len(nodes) - 1:
            raise RuntimeError(
                f"Invalid chain topology: {cid}"
            )

        if not all(
            edge.get("verified", False)
            for edge in edges
        ):
            raise RuntimeError(
                f"Unverified edge in: {cid}"
            )

        total_nodes += len(nodes)
        total_edges += len(edges)

        candidate = find_candidate(
            chain, review_index
        )

        if candidate is None:

            candidate_status = (
                "NO_AUTOMATIC_CANDIDATE"
            )

            candidate_ids = None

        else:

            candidate_status = (
                "STRUCTURAL_CANDIDATE_UNVERIFIED"
            )

            candidate_ids = [
                candidate["target"]
            ]

            source_rev = candidate[
                "source"
            ].rsplit("rev_", 1)[-1]

            target_rev = candidate[
                "target"
            ].rsplit("rev_", 1)[-1]

            diff_url = (
                "https://en.wikipedia.org/"
                "w/index.php?"
                f"diff={target_rev}"
                f"&oldid={source_rev}"
            )

            priority.append({
                "chain_id": cid,
                "case_id": case_id,
                "page": chain["page"],
                "claim": " || ".join(
                    chain["claim_values"]
                ),
                "candidate_edge_index": (
                    candidate["edge_index"]
                ),
                "candidate_origin_node": (
                    candidate["target"]
                ),
                "candidate_type": (
                    candidate["candidate_type"]
                ),
                "reason": candidate["reason"],
                "diff_url": diff_url,
                "evidence_url": "",
                "reviewer": "",
                "review_notes": "",
                "verification_status": "UNKNOWN",
            })

        status_counter[
            candidate_status
        ] += 1

        provisional.append({
            "case_id": cid,
            "split": chain["split"],
            "page": chain["page"],
            "claims": chain["claim_values"],

            "nodes": [
                {
                    "node_id": n["node_id"],
                    "revision_id": n["revision_id"],
                    "timestamp": n["timestamp"],
                }
                for n in nodes
            ],

            "edges": [
                {
                    "source": e["source"],
                    "target": e["target"],
                    "verified": e["verified"],
                    "relation": (
                        "WIKIPEDIA_PARENT_REVISION"
                    ),
                }
                for e in edges
            ],

            "candidate": candidate,
            "provisional_origin_node_ids": (
                candidate_ids
            ),
            "candidate_status": (
                candidate_status
            ),

            # These fields are intentionally
            # unverified and must not be treated
            # as accuracy ground truth.
            "gold_origin_node_ids": None,
            "verified_gold": False,
            "independent_evidence_verified": False,
            "is_propagation_dag": False,
        })

        for index, edge in enumerate(
            edges, 1
        ):

            row = review_index.get(
                (cid, index), {}
            )

            source_rev = edge[
                "source"
            ].rsplit("rev_", 1)[-1]

            target_rev = edge[
                "target"
            ].rsplit("rev_", 1)[-1]

            adjudication.append({
                "chain_id": cid,
                "split": chain["split"],
                "case_id": case_id,
                "claim": " || ".join(
                    chain["claim_values"]
                ),
                "source_node": edge["source"],
                "target_node": edge["target"],
                "source_revision": source_rev,
                "target_revision": target_rev,
                "source_time": nodes[
                    index - 1
                ]["timestamp"],
                "target_time": nodes[
                    index
                ]["timestamp"],
                "diff_excerpt": row.get(
                    "diff_preview",
                    " | ".join(
                        edge.get("diff_excerpt", [])
                    ),
                )[:2000],

                # Never fabricate these fields.
                "label": "UNKNOWN",
                "evidence_url": "",
                "reviewer": "",
                "review_notes": "",
            })

        report.extend([
            "-" * 75,
            f"CASE: {cid}",
            f"PAGE: {chain['page']}",
            f"NODES: {len(nodes)}",
            f"EDGES: {len(edges)}",
            f"STATUS: {candidate_status}",
        ])

        if candidate:
            report.extend([
                "CANDIDATE EDGE: "
                + str(candidate["edge_index"]),
                "CANDIDATE NODE: "
                + candidate["target"],
                "REASON: "
                + candidate["reason"],
            ])

        report.append("")

    model_inventory = discover_models()

    write_jsonl(
        OUT / "provisional_benchmark.jsonl",
        provisional,
    )

    priority_columns = [
        "chain_id",
        "case_id",
        "page",
        "claim",
        "candidate_edge_index",
        "candidate_origin_node",
        "candidate_type",
        "reason",
        "diff_url",
        "evidence_url",
        "reviewer",
        "review_notes",
        "verification_status",
    ]

    write_csv(
        OUT / "review_priority.csv",
        priority,
        priority_columns,
    )

    adjudication_columns = [
        "chain_id",
        "split",
        "case_id",
        "claim",
        "source_node",
        "target_node",
        "source_revision",
        "target_revision",
        "source_time",
        "target_time",
        "diff_excerpt",
        "label",
        "evidence_url",
        "reviewer",
        "review_notes",
    ]

    # Preserve manually edited review work.
    target = OUT / "adjudication.csv"

    if not target.exists():
        write_csv(
            target,
            adjudication,
            adjudication_columns,
        )

    write_json(
        OUT / "model_inventory.json",
        model_inventory,
    )

    summary = {
        "experiment": "MUG-GNN Step 100A",
        "verified_revision_chains": len(chains),
        "revision_nodes": total_nodes,
        "verified_revision_edges": total_edges,
        "structural_candidate_cases": len(
            priority
        ),
        "candidate_status_distribution": dict(
            status_counter
        ),
        "verified_gold_origin_cases": 0,
        "frozen_inference_completed": False,
        "model_checkpoints_found": (
            model_inventory["checkpoint_count"]
        ),
        "model_source_files_found": (
            model_inventory["source_file_count"]
        ),
    }

    write_json(
        OUT / "summary.json",
        summary,
    )

    (OUT / "review_report.txt").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("STEP 100A FINAL SUMMARY")
    print("=" * 75)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\n========== CHECKPOINTS ==========")

    for path in model_inventory[
        "checkpoints"
    ][:80]:
        print(path)

    print("\n========== MODEL SOURCE FILES ==========")

    for path in model_inventory[
        "source_files"
    ][:80]:
        print(path)

    print("\n[DONE] STEP 100A COMPLETE")


if __name__ == "__main__":
    main()
