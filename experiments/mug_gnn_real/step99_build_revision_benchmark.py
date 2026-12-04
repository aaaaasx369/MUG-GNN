#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MUG-GNN Step 99
Real VitaminC Contrastive Revision Benchmark

Purpose:
    1. Audit real VitaminC revision cases.
    2. Build evidence contrast pairs.
    3. Preserve known identifiers.
    4. Detect label changes and text differences.
    5. Avoid inventing chronological/provenance edges.
    6. Keep unsupported origin labels UNKNOWN.

Outputs:
    audit_summary.json
    case_records.jsonl
    contrastive_pairs.jsonl
    candidate_nodes.jsonl
    candidate_edges.jsonl
    origin_candidates.jsonl
    unknown_reasons.json
    examples.txt

No GNN training is performed.
"""

import argparse
import collections
import difflib
import hashlib
import json
import re
from itertools import combinations
from pathlib import Path


VALID_LABELS = {
    "SUPPORTS",
    "REFUTES",
    "NOT ENOUGH INFO",
}

LABEL_TO_ID = {
    "SUPPORTS": 0,
    "REFUTES": 1,
    "NOT ENOUGH INFO": 2,
}


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            obj,
            f,
            ensure_ascii=False,
            indent=2,
        )


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def load_jsonl(path):
    result = []

    with open(
        path,
        "r",
        encoding="utf-8",
        errors="replace",
    ) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()

            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON: {path}:{line_no}"
                ) from exc

            if not isinstance(obj, dict):
                raise RuntimeError(
                    f"Expected object: {path}:{line_no}"
                )

            result.append(obj)

    return result


def normalize_text(text):
    return " ".join(str(text or "").split())


def tokenize(text):
    return re.findall(
        r"\w+|[^\w\s]",
        normalize_text(text),
        flags=re.UNICODE,
    )


def text_hash(text):
    return hashlib.sha256(
        normalize_text(text).encode("utf-8")
    ).hexdigest()


def get_text_change(a, b):
    ta = tokenize(a)
    tb = tokenize(b)

    matcher = difflib.SequenceMatcher(
        None,
        ta,
        tb,
        autojunk=False,
    )

    operations = []
    changed_tokens = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        before = " ".join(ta[i1:i2])
        after = " ".join(tb[j1:j2])

        operations.append({
            "operation": tag,
            "before": before,
            "after": after,
        })

        changed_tokens += max(i2 - i1, j2 - j1)

    similarity = matcher.ratio()

    return {
        "token_similarity": round(similarity, 6),
        "changed_token_count": changed_tokens,
        "operations": operations,
        "note": (
            "Lexical edit between evidence texts; "
            "not a verified chronological mutation."
        ),
    }


def validate_row(row, split, line_number):
    required = [
        "unique_id",
        "case_id",
        "wiki_revision_id",
        "label",
        "claim",
        "evidence",
        "page",
        "revision_type",
    ]

    missing = [
        key
        for key in required
        if key not in row
    ]

    if missing:
        raise ValueError(
            f"{split}:{line_number} missing {missing}"
        )

    label = normalize_text(row["label"]).upper()

    if label not in VALID_LABELS:
        raise ValueError(
            f"{split}:{line_number} bad label {label}"
        )

    cleaned = {
        "unique_id": str(row["unique_id"]),
        "case_id": str(row["case_id"]),
        "wiki_revision_id": str(
            row.get("wiki_revision_id", "")
        ),
        "label": label,
        "claim": normalize_text(row["claim"]),
        "evidence": normalize_text(row["evidence"]),
        "page": normalize_text(row["page"]),
        "revision_type": normalize_text(
            row["revision_type"]
        ).lower(),
        "FEVER_id": str(row.get("FEVER_id", "")),
        "split": split,
        "source_line": line_number,
    }

    if not cleaned["case_id"]:
        raise ValueError(
            f"{split}:{line_number} empty case_id"
        )

    if not cleaned["unique_id"]:
        raise ValueError(
            f"{split}:{line_number} empty unique_id"
        )

    return cleaned


def make_node(row):
    node_id = (
        f'{row["split"]}::{row["unique_id"]}'
    )

    return {
        "node_id": node_id,
        "split": row["split"],
        "case_id": row["case_id"],
        "unique_id": row["unique_id"],
        "page": row["page"],
        "wiki_revision_id": row["wiki_revision_id"],
        "revision_type": row["revision_type"],
        "claim": row["claim"],
        "evidence": row["evidence"],
        "evidence_sha256": text_hash(row["evidence"]),

        # Ground truth for label evaluation only.
        # Never provide this field as model input.
        "gold_support_label": row["label"],
        "gold_support_label_id": LABEL_TO_ID[
            row["label"]
        ],

        # No verified timestamp or source edge.
        "verified_timestamp": None,
        "verified_parent_revision_id": None,
        "provenance_verified": False,
        "is_verified_origin": False,
    }


def make_pair(a, b):
    assert a["split"] == b["split"]
    assert a["case_id"] == b["case_id"]

    edit = get_text_change(
        a["evidence"],
        b["evidence"],
    )

    same_claim = a["claim"] == b["claim"]
    same_page = a["page"] == b["page"]

    same_revision_id = (
        bool(a["wiki_revision_id"])
        and a["wiki_revision_id"]
        == b["wiki_revision_id"]
    )

    label_changed = a["label"] != b["label"]

    same_evidence = (
        text_hash(a["evidence"])
        == text_hash(b["evidence"])
    )

    real_pair = (
        a["revision_type"] == "real"
        and b["revision_type"] == "real"
    )

    evidence_changed = not same_evidence

    eligible = (
        real_pair
        and same_claim
        and same_page
        and same_revision_id
        and label_changed
        and evidence_changed
    )

    return {
        "pair_id": (
            f'{a["split"]}::{a["case_id"]}::'
            f'{a["unique_id"]}::{b["unique_id"]}'
        ),
        "split": a["split"],
        "case_id": a["case_id"],
        "page": a["page"],
        "claim": a["claim"],
        "wiki_revision_id": (
            a["wiki_revision_id"]
            if same_revision_id
            else None
        ),
        "node_a": make_node(a)["node_id"],
        "node_b": make_node(b)["node_id"],
        "unique_id_a": a["unique_id"],
        "unique_id_b": b["unique_id"],
        "evidence_a": a["evidence"],
        "evidence_b": b["evidence"],
        "gold_label_a": a["label"],
        "gold_label_b": b["label"],
        "label_changed": label_changed,
        "same_claim": same_claim,
        "same_page": same_page,
        "same_revision_id": same_revision_id,
        "both_real": real_pair,
        "text_changed": evidence_changed,
        "contrastive_eligible": eligible,
        "edit": edit,

        # Important methodological distinctions:
        "pair_relation": "CONTRASTIVE_PAIR",
        "temporal_direction": "UNKNOWN",
        "verified_provenance_edge": False,
        "verified_first_unsupported_origin": False,
        "silver_origin_label": "UNKNOWN",
    }


def build(args):
    output_dir = Path(args.output)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    data_dir = Path(args.data)

    splits = args.splits

    all_rows = []
    row_counts = {}

    for split in splits:
        path = data_dir / f"{split}.jsonl"

        if not path.exists():
            raise FileNotFoundError(path)

        raw_rows = load_jsonl(path)

        cleaned = [
            validate_row(row, split, i)
            for i, row in enumerate(raw_rows, 1)
        ]

        all_rows.extend(cleaned)
        row_counts[split] = len(cleaned)

    # Split-aware grouping prevents accidental leakage
    # across development and test data.
    groups = collections.defaultdict(list)

    for row in all_rows:
        key = (
            row["split"],
            row["case_id"],
        )
        groups[key].append(row)

    nodes = []
    cases = []
    pairs = []
    origin_candidates = []
    candidate_edges = []

    counts = collections.Counter()
    unknown_reasons = collections.Counter()

    for group_key in sorted(groups):
        group = sorted(
            groups[group_key],
            key=lambda x: x["unique_id"],
        )

        split, case_id = group_key

        for row in group:
            nodes.append(make_node(row))

        labels = sorted({
            row["label"]
            for row in group
        })

        revision_ids = sorted({
            row["wiki_revision_id"]
            for row in group
            if row["wiki_revision_id"]
        })

        pages = sorted({
            row["page"]
            for row in group
        })

        claims = sorted({
            row["claim"]
            for row in group
        })

        revision_types = sorted({
            row["revision_type"]
            for row in group
        })

        case_pairs = []

        # All within-case evidence combinations.
        # This creates contrast pairs, NOT time edges.
        for a, b in combinations(group, 2):
            pair = make_pair(a, b)
            pairs.append(pair)
            case_pairs.append(pair)

            if pair["contrastive_eligible"]:
                counts["eligible_pairs"] += 1

                candidate_edges.append({
                    "source_node_id": pair["node_a"],
                    "target_node_id": pair["node_b"],
                    "relation": "CONTRASTIVE_PAIR",
                    "directed": False,
                    "is_temporal_edge": False,
                    "is_provenance_edge": False,
                    "verified": True,
                    "verification_scope": (
                        "Dataset co-membership and "
                        "matching revision identifier only"
                    ),
                    "pair_id": pair["pair_id"],
                })

            if pair["label_changed"]:
                counts["label_changed_pairs"] += 1

            if pair["both_real"]:
                counts["real_pairs"] += 1

        eligible_pairs = [
            pair
            for pair in case_pairs
            if pair["contrastive_eligible"]
        ]

        is_real = (
            len(revision_types) == 1
            and revision_types[0] == "real"
        )

        case = {
            "case_key": f"{split}::{case_id}",
            "split": split,
            "case_id": case_id,
            "page_values": pages,
            "claim_values": claims,
            "revision_ids": revision_ids,
            "revision_types": revision_types,
            "labels": labels,
            "num_nodes": len(group),
            "num_contrastive_pairs": len(
                case_pairs
            ),
            "num_eligible_pairs": len(
                eligible_pairs
            ),
            "all_real": is_real,
            "has_label_transition": (
                len(labels) > 1
            ),
            "verified_revision_chain": False,
            "verified_provenance_dag": False,
            "first_unsupported_origin": "UNKNOWN",
        }

        cases.append(case)

        if eligible_pairs:
            counts["eligible_cases"] += 1

        if len(group) >= 3:
            counts["cases_3plus_rows"] += 1

        if not is_real:
            reason = "NOT_ALL_REAL"
        elif not eligible_pairs:
            reason = "NO_ELIGIBLE_CONTRASTIVE_PAIR"
        else:
            reason = "CHRONOLOGY_AND_ORIGIN_UNVERIFIED"

        unknown_reasons[reason] += 1

        origin_candidates.append({
            "case_key": case["case_key"],
            "case_id": case_id,
            "split": split,
            "candidate_node_ids": [
                make_node(r)["node_id"]
                for r in group
            ],
            "eligible_pair_ids": [
                p["pair_id"]
                for p in eligible_pairs
            ],
            "first_unsupported_mutation_origin": None,
            "origin_label_status": "UNKNOWN",
            "unknown_reason": reason,
            "verified_revision_order": False,
            "verified_provenance": False,
            "notes": (
                "Contrastive evidence does not "
                "establish a first unsupported "
                "mutation origin."
            ),
        })

    # Check split contamination by case_id.
    case_to_splits = collections.defaultdict(set)

    for row in all_rows:
        case_to_splits[row["case_id"]].add(
            row["split"]
        )

    overlapping_case_ids = sorted([
        case_id
        for case_id, split_set
        in case_to_splits.items()
        if len(split_set) > 1
    ])

    # Some pages occur in multiple splits. Record
    # this separately because page-level leakage
    # matters for future train/test experiments.
    page_to_splits = collections.defaultdict(set)

    for row in all_rows:
        page_to_splits[row["page"]].add(
            row["split"]
        )

    overlapping_pages = sorted([
        page
        for page, split_set
        in page_to_splits.items()
        if len(split_set) > 1
    ])

    label_distribution = dict(
        collections.Counter(
            row["label"]
            for row in all_rows
        )
    )

    revision_type_distribution = dict(
        collections.Counter(
            row["revision_type"]
            for row in all_rows
        )
    )

    pair_transition_counts = dict(
        collections.Counter(
            " | ".join(
                sorted([
                    p["gold_label_a"],
                    p["gold_label_b"],
                ])
            )
            for p in pairs
            if p["contrastive_eligible"]
        )
    )

    summary = {
        "experiment": "MUG-GNN Step 99",
        "dataset": "VitaminC",
        "benchmark_type": (
            "Real Contrastive Evidence Revision"
        ),
        "source_splits": splits,
        "rows_by_split": row_counts,
        "total_rows": len(all_rows),
        "total_cases": len(cases),
        "total_candidate_nodes": len(nodes),
        "total_contrastive_pairs": len(pairs),
        "eligible_real_contrastive_pairs": counts[
            "eligible_pairs"
        ],
        "eligible_real_cases": counts[
            "eligible_cases"
        ],
        "cases_with_3plus_rows": counts[
            "cases_3plus_rows"
        ],
        "label_changed_pairs": counts[
            "label_changed_pairs"
        ],
        "real_pairs": counts["real_pairs"],
        "verified_contrastive_edges": len(
            candidate_edges
        ),
        "verified_temporal_edges": 0,
        "verified_provenance_edges": 0,
        "verified_first_unsupported_origins": 0,
        "origin_unknown_cases": len(cases),
        "label_distribution": label_distribution,
        "revision_type_distribution": (
            revision_type_distribution
        ),
        "eligible_pair_label_combinations": (
            pair_transition_counts
        ),
        "cross_split_case_overlap_count": len(
            overlapping_case_ids
        ),
        "cross_split_case_overlap_examples": (
            overlapping_case_ids[:20]
        ),
        "cross_split_page_overlap_count": len(
            overlapping_pages
        ),
        "cross_split_page_overlap_examples": (
            overlapping_pages[:20]
        ),
        "unknown_reasons": dict(
            unknown_reasons
        ),
        "methodological_warning": [
            "Contrastive evidence is not provenance.",
            "Unique ID suffix is not chronology.",
            "Wiki revision ID alone is not an edge.",
            "REFUTES is not an origin label.",
            "NEI is not automatically false.",
            "No verified origin is produced here.",
            "Gold support labels must not be "
            "used as model input features.",
            "The pair graph is not a propagation DAG.",
        ],
    }

    write_json(
        output_dir / "audit_summary.json",
        summary,
    )

    write_jsonl(
        output_dir / "case_records.jsonl",
        cases,
    )

    write_jsonl(
        output_dir / "contrastive_pairs.jsonl",
        pairs,
    )

    write_jsonl(
        output_dir / "candidate_nodes.jsonl",
        nodes,
    )

    write_jsonl(
        output_dir / "candidate_edges.jsonl",
        candidate_edges,
    )

    write_jsonl(
        output_dir / "origin_candidates.jsonl",
        origin_candidates,
    )

    write_json(
        output_dir / "unknown_reasons.json",
        dict(unknown_reasons),
    )

    # Generate readable examples for research audit.
    example_lines = []

    eligible = [
        p for p in pairs
        if p["contrastive_eligible"]
    ]

    eligible.sort(
        key=lambda x: (
            x["split"],
            x["case_id"],
            x["pair_id"],
        )
    )

    for i, p in enumerate(
        eligible[:args.examples], 1
    ):
        example_lines.extend([
            "=" * 80,
            f"EXAMPLE {i}",
            f"Split: {p['split']}",
            f"Case: {p['case_id']}",
            f"Page: {p['page']}",
            f"Revision ID: {p['wiki_revision_id']}",
            f"Claim: {p['claim']}",
            "",
            f"Evidence A [{p['gold_label_a']}]:",
            p["evidence_a"],
            "",
            f"Evidence B [{p['gold_label_b']}]:",
            p["evidence_b"],
            "",
            "LEXICAL CHANGES:",
        ])

        for op in p["edit"]["operations"]:
            example_lines.append(
                f"  [{op['operation']}] "
                f"{op['before']!r} -> "
                f"{op['after']!r}"
            )

        example_lines.extend([
            "",
            "Temporal direction: UNKNOWN",
            "Provenance edge: NOT VERIFIED",
            "First unsupported origin: UNKNOWN",
            "",
        ])

    (output_dir / "examples.txt").write_text(
        "\n".join(example_lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("MUG-GNN STEP 99 — REAL REVISION AUDIT")
    print("=" * 75)

    print(f"Total rows: {len(all_rows)}")
    print(f"Total cases: {len(cases)}")
    print(f"Candidate nodes: {len(nodes)}")
    print(f"Contrastive pairs: {len(pairs)}")

    print(
        "Eligible real contrastive pairs:",
        counts["eligible_pairs"],
    )

    print(
        "Eligible real cases:",
        counts["eligible_cases"],
    )

    print(
        "Cases with >=3 rows:",
        counts["cases_3plus_rows"],
    )

    print(
        "Verified contrastive associations:",
        len(candidate_edges),
    )

    print("Verified temporal edges: 0")
    print("Verified provenance edges: 0")
    print("Verified origin labels: 0")

    print(
        "Cross-split case overlap:",
        len(overlapping_case_ids),
    )

    print(
        "Cross-split page overlap:",
        len(overlapping_pages),
    )

    print("\nLABEL DISTRIBUTION")
    for key, value in sorted(
        label_distribution.items()
    ):
        print(f"  {key}: {value}")

    print("\nELIGIBLE PAIR LABEL COMBINATIONS")
    for key, value in sorted(
        pair_transition_counts.items()
    ):
        print(f"  {key}: {value}")

    print("\nUNKNOWN ORIGIN REASONS")
    for key, value in sorted(
        unknown_reasons.items()
    ):
        print(f"  {key}: {value}")

    print("\nOUTPUT FILES")
    for path in sorted(output_dir.iterdir()):
        if path.is_file():
            print(f"  {path}")

    print("\n[DONE] Step 99 audit complete.")
    print(
        "[NEXT] Verify revision direction "
        "and construct chronology."
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="data/mug_gnn_real/vitaminc",
    )

    parser.add_argument(
        "--output",
        default="outputs/mug_gnn_real/step99",
    )

    parser.add_argument(
        "--splits",
        nargs="+",
        default=["dev", "test"],
    )

    parser.add_argument(
        "--examples",
        type=int,
        default=20,
    )

    args = parser.parse_args()

    build(args)


if __name__ == "__main__":
    main()
