#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 126 — CLAIM-LEVEL ORIGIN ADJUDICATION

Stages:
  prepare  -> create prioritized review packets
  finalize -> validate reviewer labels, evidence,
              chronology, and candidate origin

No synthetic data.
No automatic truth labels.
No root-as-gold shortcut.
No assumption that REPLY_TO = transmission.

Uses existing Step 123-125 outputs.

Scope:
  First introduction of an unsupported claim
  within the observed conversation.

This is not the global first misinformation
origin, and not necessarily propagation origin.
"""

import argparse
import csv
import json
import re
from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path


SRC = Path(
    "outputs/mug_gnn_real/step123_125"
)

OUT = Path(
    "outputs/mug_gnn_real/step126"
)

OUT.mkdir(parents=True, exist_ok=True)

STATUSES = {
    "INTRODUCES_UNSUPPORTED",
    "REPEATS_UNSUPPORTED",
    "SUPPORTED_CLAIM",
    "CHALLENGES_CLAIM",
    "NOT_CLAIM",
    "UNKNOWN",
}

RELATIONS = {
    "REPEATS_PARENT_CLAIM",
    "EXPLICITLY_QUOTES_PARENT",
    "CHALLENGES_PARENT",
    "RELATED_BUT_NOT_TRANSMISSION",
    "UNRELATED",
    "UNKNOWN",
}

REVIEW_COLUMNS = [
    "thread_id",
    "event",
    "claim_id",
    "claim_statement",
    "claim_confirmed",
    "tweet_id",
    "parent_id",
    "is_root",
    "depth",
    "created_at",
    "text",
    "original_support",
    "original_certainty",
    "original_evidentiality",
    "thread_misinformation",
    "thread_true",
    "reviewer1",
    "reviewer1_status",
    "reviewer2",
    "reviewer2_status",
    "evidence_url",
    "evidence_excerpt",
    "evidence_published_at",
    "historical_content_verified",
    "independent_source_verified",
    "evidence_reviewer1",
    "evidence_reviewer2",
    "notes",
]

EDGE_COLUMNS = [
    "thread_id",
    "claim_id",
    "parent_id",
    "child_id",
    "parent_text",
    "child_text",
    "reviewer1",
    "reviewer1_relation",
    "reviewer2",
    "reviewer2_relation",
    "explicit_dependency_evidence",
    "notes",
]


def read_csv(path):
    with path.open(
        newline="",
        encoding="utf-8-sig",
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns):
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def parse_time(value):
    value = str(value or "").strip()

    if not value:
        return None

    try:
        dt = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

        if dt.tzinfo is None:
            return None

        return dt.astimezone(
            timezone.utc
        )

    except ValueError:
        return None


def is_yes(value):
    return str(value).strip().upper() == "YES"


def normalize(value):
    return str(value or "").strip().upper()


def clean_text(value):
    return re.sub(
        r"\s+", " ", str(value or "")
    ).strip()


def same_reviewers(row, prefix="reviewer"):
    p1 = str(
        row.get(prefix + "1", "")
    ).strip()

    p2 = str(
        row.get(prefix + "2", "")
    ).strip()

    return (
        bool(p1)
        and bool(p2)
        and p1 != p2
    )


def review_status(row):
    a = normalize(
        row.get("reviewer1_status")
    )

    b = normalize(
        row.get("reviewer2_status")
    )

    if not same_reviewers(row):
        return "UNKNOWN"

    if a != b or a not in STATUSES:
        return "UNKNOWN"

    return a


def evidence_ready(row):
    """
    Check recorded attestations.

    The program cannot independently establish
    that a webpage is factually correct.
    """

    url = str(
        row.get("evidence_url", "")
    ).strip()

    if not url.startswith(
        ("http://", "https://")
    ):
        return False

    if not clean_text(
        row.get("evidence_excerpt")
    ):
        return False

    if not is_yes(
        row.get("historical_content_verified")
    ):
        return False

    if not is_yes(
        row.get("independent_source_verified")
    ):
        return False

    p1 = str(
        row.get("evidence_reviewer1", "")
    ).strip()

    p2 = str(
        row.get("evidence_reviewer2", "")
    ).strip()

    if not p1 or not p2 or p1 == p2:
        return False

    published = parse_time(
        row.get("evidence_published_at")
    )

    observed = parse_time(
        row.get("created_at")
    )

    if not published or not observed:
        return False

    # "Unsupported at the time" requires
    # contemporaneously available evidence.
    # Later refutations cannot be silently
    # substituted for earlier evidence.
    return published <= observed


def select_threads(nodes, audits, limit):
    eligible = {
        a["thread_id"]: a
        for a in audits
        if a["eligible_for_review"] == "1"
    }

    by_thread = defaultdict(list)

    for node in nodes:
        tid = node["thread_id"]

        if tid in eligible:
            by_thread[tid].append(node)

    scored = []

    for tid, group in by_thread.items():
        a = eligible[tid]

        size = len(group)

        if size < 10:
            continue

        # Prefer manageable, branching conversations.
        # Source annotations are never used as Gold.
        score = (
            int(a["branch_nodes"]) * 3
            + int(a["max_depth"]) * 2
            + min(size, 40)
            - max(0, size - 40) * 2
        )

        scored.append((
            score,
            tid,
            group,
        ))

    scored.sort(
        key=lambda x: (-x[0], x[1])
    )

    selected = []
    event_counts = Counter()

    # Event-diverse first pass.
    for score, tid, group in scored:
        event = group[0]["event"]

        if event_counts[event] == 0:
            selected.append((tid, group))
            event_counts[event] += 1

        if len(selected) >= limit:
            return selected

    selected_ids = {
        tid for tid, _ in selected
    }

    # Fill remaining slots.
    for score, tid, group in scored:
        if tid not in selected_ids:
            selected.append((tid, group))
            selected_ids.add(tid)

        if len(selected) >= limit:
            break

    return selected


def prepare(args):
    nodes = read_csv(
        SRC / "real_nodes.csv"
    )

    edges = read_csv(
        SRC / "real_reply_edges.csv"
    )

    audits = read_csv(
        SRC / "graph_integrity_audit.csv"
    )

    selected = select_threads(
        nodes,
        audits,
        args.threads,
    )

    review_path = OUT / "claim_review_queue.csv"
    edge_path = OUT / "claim_dependency_review.csv"

    existing = {}

    if review_path.exists():
        existing = {
            (
                r["thread_id"],
                r["tweet_id"],
            ): r
            for r in read_csv(review_path)
        }

    existing_edges = {}

    if edge_path.exists():
        existing_edges = {
            (
                r["thread_id"],
                r["parent_id"],
                r["child_id"],
            ): r
            for r in read_csv(edge_path)
        }

    review_rows = []
    dependency_rows = []
    thread_packets = []

    for tid, group in selected:
        group = sorted(
            group,
            key=lambda r: (
                r["created_at"],
                r["tweet_id"],
            )
        )

        root = next(
            (
                r for r in group
                if str(r["is_root"]) == "1"
            ),
            None,
        )

        if root is None:
            continue

        # Candidate topic, not verified claim.
        candidate_statement = clean_text(
            root["text"]
        )[:500]

        claim_id = f"{tid}::CLAIM_001"

        by_id = {
            r["tweet_id"]: r
            for r in group
        }

        for node in group:
            key = (
                tid,
                node["tweet_id"],
            )

            old = existing.get(key, {})

            row = {
                "thread_id": tid,
                "event": node["event"],
                "claim_id": old.get(
                    "claim_id",
                    claim_id,
                ),
                "claim_statement": old.get(
                    "claim_statement",
                    candidate_statement,
                ),
                "claim_confirmed": old.get(
                    "claim_confirmed", ""
                ),
                "tweet_id": node["tweet_id"],
                "parent_id": node["parent_id"],
                "is_root": node["is_root"],
                "depth": node["depth"],
                "created_at": node["created_at"],
                "text": node["text"],
                "original_support": (
                    node["support"]
                ),
                "original_certainty": (
                    node["certainty"]
                ),
                "original_evidentiality": (
                    node["evidentiality"]
                ),
                "thread_misinformation": (
                    node["thread_misinformation"]
                ),
                "thread_true": (
                    node["thread_true"]
                ),
            }

            editable = REVIEW_COLUMNS[
                REVIEW_COLUMNS.index("reviewer1"):
            ]

            for field in editable:
                row[field] = old.get(field, "")

            review_rows.append(row)

        for edge in edges:
            if edge["thread_id"] != tid:
                continue

            p = edge["parent_id"]
            c = edge["child_id"]

            if p not in by_id or c not in by_id:
                continue

            key = (tid, p, c)
            old = existing_edges.get(key, {})

            dependency_rows.append({
                "thread_id": tid,
                "claim_id": claim_id,
                "parent_id": p,
                "child_id": c,
                "parent_text": by_id[p]["text"],
                "child_text": by_id[c]["text"],
                "reviewer1": old.get(
                    "reviewer1", ""
                ),
                "reviewer1_relation": old.get(
                    "reviewer1_relation", ""
                ),
                "reviewer2": old.get(
                    "reviewer2", ""
                ),
                "reviewer2_relation": old.get(
                    "reviewer2_relation", ""
                ),
                "explicit_dependency_evidence": (
                    old.get(
                        "explicit_dependency_evidence",
                        "",
                    )
                ),
                "notes": old.get("notes", ""),
            })

        thread_packets.append({
            "thread_id": tid,
            "event": root["event"],
            "nodes": len(group),
            "candidate_claim": candidate_statement,
            "claim_confirmed": False,
            "root_tweet_id": root["tweet_id"],
            "origin_gold": "UNKNOWN",
        })

    write_csv(
        review_path,
        review_rows,
        REVIEW_COLUMNS,
    )

    write_csv(
        edge_path,
        dependency_rows,
        EDGE_COLUMNS,
    )

    write_json(
        OUT / "selected_threads.json",
        thread_packets,
    )

    summary = {
        "selected_threads": len(thread_packets),
        "review_rows": len(review_rows),
        "dependency_edges_to_review": (
            len(dependency_rows)
        ),
        "claim_statement_verified": 0,
        "unsupported_origin_gold": 0,
        "automatic_truth_labels": 0,
        "reviewer_statuses": sorted(STATUSES),
        "dependency_relations": sorted(RELATIONS),
    }

    write_json(
        OUT / "prepare_summary.json",
        summary,
    )

    print("=" * 75)
    print("STEP 126 — REVIEW PACKETS")
    print("=" * 75)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print()
    print("SELECTED THREADS")

    for item in thread_packets:
        print(
            item["thread_id"],
            item["event"],
            "nodes=",
            item["nodes"],
        )

    print()
    print("[DONE] REVIEW PACKETS CREATED")


def finalize(args):
    rows = read_csv(
        OUT / "claim_review_queue.csv"
    )

    edges = read_csv(
        OUT / "claim_dependency_review.csv"
    )

    groups = defaultdict(list)

    for row in rows:
        groups[
            (
                row["thread_id"],
                row["claim_id"],
            )
        ].append(row)

    decisions = []
    origins = []

    for (tid, claim_id), group in groups.items():
        group.sort(
            key=lambda r: (
                r["created_at"],
                r["tweet_id"],
            )
        )

        reason = ""
        origin = None

        if not all(
            is_yes(r["claim_confirmed"])
            for r in group
        ):
            reason = "CLAIM_NOT_CONFIRMED"

        elif len({
            clean_text(r["claim_statement"])
            for r in group
        }) != 1:
            reason = "CLAIM_STATEMENTS_INCONSISTENT"

        elif not clean_text(
            group[0]["claim_statement"]
        ):
            reason = "EMPTY_CLAIM_STATEMENT"

        elif any(
            parse_time(r["created_at"]) is None
            for r in group
        ):
            reason = "INVALID_TIMESTAMPS"

        else:
            statuses = {
                r["tweet_id"]: review_status(r)
                for r in group
            }

            candidates = [
                r for r in group
                if statuses[r["tweet_id"]]
                == "INTRODUCES_UNSUPPORTED"
            ]

            if not candidates:
                reason = "NO_INTRODUCER_ADJUDICATED"

            else:
                candidates.sort(
                    key=lambda r: (
                        r["created_at"],
                        r["tweet_id"],
                    )
                )

                first = candidates[0]
                first_time = parse_time(
                    first["created_at"]
                )

                earlier = [
                    r for r in group
                    if parse_time(r["created_at"])
                    <= first_time
                ]

                if any(
                    statuses[r["tweet_id"]]
                    == "UNKNOWN"
                    for r in earlier
                ):
                    reason = "EARLIER_NODES_UNREVIEWED"

                elif any(
                    r["tweet_id"] != first["tweet_id"]
                    and statuses[r["tweet_id"]]
                    in {
                        "INTRODUCES_UNSUPPORTED",
                        "REPEATS_UNSUPPORTED",
                    }
                    for r in earlier
                ):
                    reason = "EARLIER_UNSUPPORTED_CLAIM"

                elif sum(
                    parse_time(r["created_at"])
                    == first_time
                    and statuses[r["tweet_id"]]
                    == "INTRODUCES_UNSUPPORTED"
                    for r in group
                ) > 1:
                    reason = "TIED_FIRST_INTRODUCERS"

                elif not evidence_ready(first):
                    reason = "HISTORICAL_EVIDENCE_NOT_VERIFIED"

                else:
                    origin = first
                    reason = "REVIEWER_ATTESTED"

        decisions.append({
            "thread_id": tid,
            "claim_id": claim_id,
            "status": (
                "REVIEWER_ATTESTED"
                if origin else "UNKNOWN"
            ),
            "origin_tweet_id": (
                origin["tweet_id"]
                if origin else ""
            ),
            "reason": reason,
        })

        if origin:
            origins.append({
                "thread_id": tid,
                "event": origin["event"],
                "claim_id": claim_id,
                "claim_statement": (
                    origin["claim_statement"]
                ),
                "origin_tweet_id": (
                    origin["tweet_id"]
                ),
                "is_root": origin["is_root"],
                "origin_timestamp": (
                    origin["created_at"]
                ),
                "evidence_url": (
                    origin["evidence_url"]
                ),
                "evidence_published_at": (
                    origin["evidence_published_at"]
                ),
                "gold_scope": (
                    "FIRST_OBSERVED_UNSUPPORTED_"
                    "CLAIM_INTRODUCTION"
                ),
                "certification": (
                    "REVIEWER_ATTESTED"
                ),
                "transmission_gold": "UNKNOWN",
            })

    dependency_status = []

    for row in edges:
        a = normalize(
            row["reviewer1_relation"]
        )
        b = normalize(
            row["reviewer2_relation"]
        )

        reviewers_ok = same_reviewers(row)

        accepted = (
            reviewers_ok
            and a == b
            and a in {
                "REPEATS_PARENT_CLAIM",
                "EXPLICITLY_QUOTES_PARENT",
            }
            and bool(clean_text(
                row["explicit_dependency_evidence"]
            ))
        )

        dependency_status.append({
            "thread_id": row["thread_id"],
            "parent_id": row["parent_id"],
            "child_id": row["child_id"],
            "reviewer_agreement": int(
                reviewers_ok and a == b
            ),
            "claim_dependency_candidate": int(
                accepted
            ),
            "relation": a if reviewers_ok and a == b
            else "UNKNOWN",
            "verified_propagation_transmission": 0,
        })

    write_csv(
        OUT / "origin_adjudication.csv",
        decisions,
        [
            "thread_id",
            "claim_id",
            "status",
            "origin_tweet_id",
            "reason",
        ],
    )

    write_csv(
        OUT / "origin_gold_candidates.csv",
        origins,
        [
            "thread_id",
            "event",
            "claim_id",
            "claim_statement",
            "origin_tweet_id",
            "is_root",
            "origin_timestamp",
            "evidence_url",
            "evidence_published_at",
            "gold_scope",
            "certification",
            "transmission_gold",
        ],
    )

    write_csv(
        OUT / "dependency_adjudication.csv",
        dependency_status,
        [
            "thread_id",
            "parent_id",
            "child_id",
            "reviewer_agreement",
            "claim_dependency_candidate",
            "relation",
            "verified_propagation_transmission",
        ],
    )

    reasons = Counter(
        r["reason"]
        for r in decisions
    )

    root_origins = sum(
        r["is_root"] == "1"
        for r in origins
    )

    summary = {
        "claim_tasks": len(groups),
        "reviewer_attested_origin_candidates": (
            len(origins)
        ),
        "root_origin_candidates": root_origins,
        "non_root_origin_candidates": (
            len(origins) - root_origins
        ),
        "reviewed_dependency_candidates": sum(
            r["claim_dependency_candidate"]
            for r in dependency_status
        ),
        "verified_claim_transmission_edges": 0,
        "external_source_contents_machine_verified": False,
        "global_origin_gold": 0,
        "blocked_reasons": dict(reasons),
    }

    write_json(
        OUT / "finalize_summary.json",
        summary,
    )

    print("=" * 75)
    print("STEP 126 — ORIGIN GOLD READINESS")
    print("=" * 75)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print()
    print("[DONE] ADJUDICATION AUDIT")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=["prepare", "finalize"],
        required=True,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if args.stage == "prepare":
        prepare(args)
    else:
        finalize(args)


if __name__ == "__main__":
    main()
