#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 132 — TEMPORAL ORIGIN AND ROOT-SHORTCUT AUDIT

Inputs:
  Step131/node_review.csv
  Step131/real_reply_edges.csv

Outputs:
  timeline.csv
  priority_claim_nodes.csv
  evidence_timing_review.csv
  case_diagnostics.json

No artificial truth labels.
No root-as-gold assumption.
No use of later evidence as contemporaneous proof.
Python standard library only.
"""

import csv
import json
import re
from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path

SRC = Path("outputs/mug_gnn_real/step131")
OUT = Path("outputs/mug_gnn_real/step132")
OUT.mkdir(parents=True, exist_ok=True)

PRIORITY_IDS = {
    "P002_GERMANWINGS": {
        "581293286268129280":
            "ROOT_UNVERIFIED_ASSERTION",
        "581298293168295936":
            "ATTRIBUTED_RESTATEMENT_CANDIDATE",
        "581300449237667840":
            "CHALLENGE_CANDIDATE",
        "581313996940296192":
            "RESTATEMENT_AND_NEW_CLAIM_CANDIDATE",
        "581314247738687488":
            "RESTATEMENT_CANDIDATE",
        "581424557740916736":
            "DENIAL_CANDIDATE",
    },
    "P003_BANKSY": {
        "553152395371630592":
            "CORRECTIVE_ROOT_CANDIDATE",
        "553170581282377729":
            "QUOTED_CORRECTION_WITH_QUESTION",
        "553171130757173249":
            "QUOTED_CORRECTION",
        "553171137782620160":
            "QUOTED_CORRECTION",
        "553171006244663297":
            "QUESTIONS_ATTRIBUTION",
    },
}

# Article dates are discovery leads, NOT verified
# first-publication timestamps or archived text.
EVIDENCE_LEADS = [
    {
        "case_id": "P002_GERMANWINGS",
        "publisher": "Clash Daily",
        "url": (
            "https://clashdaily.com/2015/03/"
            "germanwings-murder-crash-despite-alarming-"
            "reports-no-proof-yet-co-pilot-andreas-"
            "lubitz-converted-to-islam/"
        ),
        "reported_date": "2015-03-27",
        "evidence_role": "CONTEMPORARY_CHALLENGE_LEAD",
    },
    {
        "case_id": "P002_GERMANWINGS",
        "publisher": "Washington Examiner",
        "url": (
            "https://www.washingtonexaminer.com/news/"
            "1448688/the-germanwings-co-pilots-"
            "non-existent-muslim-conversion/"
        ),
        "reported_date": "2015-03-28",
        "evidence_role": "SOURCE_CRITICISM_LEAD",
    },
    {
        "case_id": "P003_BANKSY",
        "publisher": "Los Angeles Times",
        "url": (
            "https://www.latimes.com/world/europe/"
            "la-et-paris-attack-banksy-french-artist-"
            "20150108-htmlstory.html"
        ),
        "reported_date": "2015-01-08",
        "evidence_role": "CORRECTIVE_ATTRIBUTION_LEAD",
    },
    {
        "case_id": "P003_BANKSY",
        "publisher": "Fast Company",
        "url": (
            "https://www.fastcompany.com/3040652/"
            "banksy-tribute-to-charlie-hebdo-not-"
            "actually-by-banksy-but-still-resonates"
        ),
        "reported_date": "2015-01-08",
        "evidence_role": "CORRECTIVE_ATTRIBUTION_LEAD",
    },
]


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_time(value):
    value = str(value or "").strip()
    if not value:
        return None

    if value.endswith("Z"):
        value = value[:-1] + "+00:00"

    try:
        result = datetime.fromisoformat(value)
        if result.tzinfo is not None:
            return result.astimezone(timezone.utc)
    except ValueError:
        pass

    try:
        return datetime.strptime(
            value, "%a %b %d %H:%M:%S %z %Y"
        ).astimezone(timezone.utc)
    except ValueError:
        return None


def to_iso(dt):
    return dt.isoformat().replace("+00:00", "Z") if dt else ""


def ancestor_path(node_id, parents):
    result = []
    seen = set()
    cur = node_id

    while cur:
        if cur in seen:
            raise ValueError("Cycle detected")
        seen.add(cur)
        result.append(cur)
        cur = parents.get(cur, "")

    return list(reversed(result))


def main():
    nodes = read_csv(SRC / "node_review.csv")
    edges = read_csv(SRC / "real_reply_edges.csv")

    by_case = defaultdict(list)
    edge_by_case = defaultdict(list)

    for node in nodes:
        by_case[node["case_id"]].append(node)

    for edge in edges:
        edge_by_case[edge["case_id"]].append(edge)

    timeline = []
    priority = []
    diagnostics = {}
    evidence_rows = []

    for case_id, group in sorted(by_case.items()):
        group = sorted(
            group,
            key=lambda r: (
                parse_time(r["created_at"])
                or datetime.max.replace(tzinfo=timezone.utc),
                r["tweet_id"],
            ),
        )

        lookup = {r["tweet_id"]: r for r in group}
        parents = {}
        children = defaultdict(list)

        for e in edge_by_case[case_id]:
            p = e["parent_id"]
            c = e["child_id"]

            if p not in lookup or c not in lookup:
                raise RuntimeError(
                    f"Missing edge endpoint in {case_id}"
                )

            if c in parents:
                raise RuntimeError(
                    f"Multiple reply parents for {c}"
                )

            parents[c] = p
            children[p].append(c)

        roots = [
            r for r in group if r["tweet_id"] not in parents
        ]

        if len(roots) != 1:
            raise RuntimeError(
                f"{case_id}: expected 1 root, found {len(roots)}"
            )

        root = roots[0]
        root_time = parse_time(root["created_at"])

        if not root_time:
            raise RuntimeError(f"Missing root time: {case_id}")

        priority_count = 0

        for node in group:
            tid = node["tweet_id"]
            posted = parse_time(node["created_at"])

            if posted is None:
                raise RuntimeError(f"Missing tweet time: {tid}")

            path = ancestor_path(tid, parents)
            role = PRIORITY_IDS.get(case_id, {}).get(
                tid, "NOT_PRESELECTED"
            )

            record = {
                "case_id": case_id,
                "claim_id": node["claim_id"],
                "tweet_id": tid,
                "root_id": root["tweet_id"],
                "is_root": int(tid == root["tweet_id"]),
                "parent_id": parents.get(tid, ""),
                "depth_from_real_edges": len(path) - 1,
                "posted_utc": to_iso(posted),
                "minutes_since_root": round(
                    (posted-root_time).total_seconds()/60, 3
                ),
                "reply_path": " -> ".join(path),
                "child_count": len(children[tid]),
                "candidate_role": role,
                "actual_text": node["text"],
                "node_gold": "UNKNOWN",
            }
            timeline.append(record)

            if role != "NOT_PRESELECTED":
                priority.append(record)
                priority_count += 1

        diagnostics[case_id] = {
            "real_nodes": len(group),
            "real_reply_edges": len(edge_by_case[case_id]),
            "root_id": root["tweet_id"],
            "root_time_utc": to_iso(root_time),
            "root_text": root["text"],
            "priority_nodes": priority_count,
            "non_root_origin_gold": 0,
            "verified_origin_gold": 0,
            "allow_no_observed_origin": True,
            "claim_transmission_verified": 0,
            "observed_first_origin": "UNKNOWN",
        }

        for lead in EVIDENCE_LEADS:
            if lead["case_id"] != case_id:
                continue

            date = lead["reported_date"]

            # Calendar-day comparison is only a
            # preliminary check, not exact chronology.
            article_day = datetime.strptime(
                date, "%Y-%m-%d"
            ).date()

            tweet_day = root_time.date()

            if article_day < tweet_day:
                relation = "EARLIER_CALENDAR_DAY_ONLY"
            elif article_day > tweet_day:
                relation = "LATER_CALENDAR_DAY"
            else:
                relation = "SAME_DAY_EXACT_TIME_REQUIRED"

            evidence_rows.append({
                **lead,
                "root_tweet_id": root["tweet_id"],
                "root_posted_utc": to_iso(root_time),
                "date_relation": relation,
                "verified_publication_timestamp_utc": "",
                "archived_capture_url": "",
                "archived_capture_timestamp_utc": "",
                "historical_text_verified": "NO",
                "claim_support_at_root_post": "UNKNOWN",
                "notes": "",
            })

    timeline_fields = [
        "case_id", "claim_id", "tweet_id", "root_id",
        "is_root", "parent_id", "depth_from_real_edges",
        "posted_utc", "minutes_since_root", "reply_path",
        "child_count", "candidate_role",
        "actual_text", "node_gold"
    ]

    save_csv(
        OUT / "timeline.csv",
        timeline,
        timeline_fields
    )
    save_csv(
        OUT / "priority_claim_nodes.csv",
        priority,
        timeline_fields
    )
    save_csv(
        OUT / "evidence_timing_review.csv",
        evidence_rows,
        list(evidence_rows[0]) if evidence_rows else [
            "case_id"
        ]
    )

    (OUT / "case_diagnostics.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("=" * 78)
    print("STEP 132 — REAL TEMPORAL ORIGIN AUDIT")
    print("=" * 78)

    for case_id, info in diagnostics.items():
        print()
        print("CASE:", case_id)
        print("ROOT:", info["root_id"])
        print("ROOT_TIME:", info["root_time_utc"])
        print("NODES:", info["real_nodes"])
        print("EDGES:", info["real_reply_edges"])
        print("ORIGIN_GOLD:", info["observed_first_origin"])

        case_priority = [
            r for r in priority if r["case_id"] == case_id
        ]

        for r in case_priority:
            print()
            print("  TWEET:", r["tweet_id"])
            print("  ROLE:", r["candidate_role"])
            print("  TIME:", r["posted_utc"])
            print("  MINUTES_FROM_ROOT:", r["minutes_since_root"])
            print("  PATH:", r["reply_path"])
            print("  TEXT:", r["actual_text"][:260])

    print()
    print("EVIDENCE TIMING LEADS")
    for row in evidence_rows:
        print(
            row["case_id"],
            row["publisher"],
            row["date_relation"]
        )

    print()
    print("[DONE] Step 132")
    print("No unsupported-origin Gold was inferred.")


if __name__ == "__main__":
    main()
