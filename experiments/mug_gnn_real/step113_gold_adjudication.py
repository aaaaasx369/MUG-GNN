#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import json
from pathlib import Path
from collections import Counter

ROOT = Path("outputs/mug_gnn_real/step113")
SOURCE = Path(
    "outputs/mug_gnn_real/step112/"
    "all_local_candidates.csv"
)

LABELS = {
    "SUPPORTED",
    "UNSUPPORTED",
    "INSUFFICIENT_EVIDENCE",
    "NON_FACTUAL_CHANGE",
}

REQUIRED = [
    "candidate_id",
    "title",
    "old_context",
    "new_context",
    "old_numbers",
    "new_numbers",
    "diff_url",
    "citation_urls_unverified",
]

REVIEW_FIELDS = [
    "reviewer_1",
    "reviewer_1_label",
    "reviewer_2",
    "reviewer_2_label",
    "claim_under_review",
    "source_url_verified",
    "source_publication_date",
    "source_support_excerpt",
    "source_supports_claim",
    "claim_scope_checked",
    "first_appearance_checked",
    "review_notes",
]


def read_csv(path):
    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore"
        )
        w.writeheader()
        w.writerows(rows)


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)

    rows = read_csv(SOURCE)

    if not rows:
        raise RuntimeError(
            "No Step 112 candidates found."
        )

    for key in REQUIRED:
        if key not in rows[0]:
            raise KeyError(
                f"Missing column: {key}"
            )

    selected = [
        r.copy()
        for r in rows
        if (
            r["category"]
            == "NUMERIC_REPLACEMENT"
            and float(
                r["alignment_similarity"]
            ) >= 0.80
            and r["old_numbers"].strip()
            and r["new_numbers"].strip()
            and r["old_numbers"].strip()
            != r["new_numbers"].strip()
            and r["markup_line"] == "0"
        )
    ]

    selected.sort(
        key=lambda r: (
            r["title"] != "Dragon Con",
            -int(r["priority"]),
            -float(r["alignment_similarity"])
        )
    )

    selected = selected[:30]

    for r in selected:
        for key in REVIEW_FIELDS:
            r[key] = ""

        r["origin_gold"] = "UNVERIFIED"

    fields = (
        list(selected[0].keys())
        if selected
        else list(rows[0].keys()) + REVIEW_FIELDS
    )

    write_csv(
        ROOT / "adjudication.csv",
        selected,
        fields
    )

    print("=" * 70)
    print("STEP 113 — FIRST GOLD REVIEW QUEUE")
    print("=" * 70)
    print("Candidates:", len(selected))

    for i, r in enumerate(selected[:15], 1):
        print()
        print(f"[{i}] {r['title']}")
        print("OLD:", r["old_numbers"])
        print("NEW:", r["new_numbers"])
        print("CONTEXT:", r["new_context"][:180])
        print(
            "SOURCE:",
            r["citation_urls_unverified"][:160]
        )
        print("DIFF:", r["diff_url"])

    print()
    print("[DONE] STEP 113 REVIEW QUEUE")


def finalize():
    path = ROOT / "adjudication.csv"

    rows = read_csv(path)
    verified = []
    unresolved = []
    stats = Counter()

    for r in rows:
        a = r["reviewer_1_label"].strip().upper()
        b = r["reviewer_2_label"].strip().upper()

        reviewer_1 = r["reviewer_1"].strip()
        reviewer_2 = r["reviewer_2"].strip()

        distinct = (
            reviewer_1
            and reviewer_2
            and reviewer_1 != reviewer_2
        )

        labels_agree = (
            a == b
            and a in LABELS
        )

        source_checked = (
            bool(r["source_url_verified"].strip())
            and bool(
                r["source_support_excerpt"].strip()
            )
        )

        status = (
            r["source_supports_claim"]
            .strip().upper()
        )

        scope_checked = (
            r["claim_scope_checked"]
            .strip().upper() == "YES"
        )

        first_checked = (
            r["first_appearance_checked"]
            .strip().upper() == "YES"
        )

        # Unsupported requires actual
        # cited source contradiction or
        # independently documented failure
        # of support, not merely lack of citation.
        if a == "UNSUPPORTED":
            evidence_consistent = (
                status in {
                    "NO",
                    "CONTRADICTS",
                    "NOT_ESTABLISHED",
                }
            )
        elif a == "SUPPORTED":
            evidence_consistent = (
                status == "YES"
            )
        else:
            evidence_consistent = True

        accepted = bool(
            distinct
            and labels_agree
            and source_checked
            and scope_checked
            and evidence_consistent
        )

        if accepted:
            item = r.copy()
            item["adjudicated_label"] = a
            item["revision_first_appearance_verified"] = (
                "YES" if first_checked else "NO"
            )
            item["propagation_origin_gold"] = "NO"
            verified.append(item)
            stats[a] += 1
        else:
            unresolved.append(r)
            stats["UNRESOLVED"] += 1

    if verified:
        write_csv(
            ROOT / "verified_revision_claims.csv",
            verified,
            list(verified[0].keys())
        )

    if unresolved:
        write_csv(
            ROOT / "unresolved_claims.csv",
            unresolved,
            list(unresolved[0].keys())
        )

    summary = {
        "review_rows": len(rows),
        "accepted_reviewed_claims": len(verified),
        "labels": dict(stats),
        "verified_unsupported_revisions": (
            stats["UNSUPPORTED"]
        ),
        "verified_propagation_origins": 0,
        "warning": (
            "Source-based review is not "
            "proof of historical information "
            "propagation. The reviewers must "
            "independently substantiate each "
            "decision."
        )
    }

    (
        ROOT / "adjudication_summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument(
        "--mode",
        choices=["prepare", "finalize"],
        default="prepare"
    )

    args = p.parse_args()

    if args.mode == "prepare":
        prepare()
    else:
        finalize()
