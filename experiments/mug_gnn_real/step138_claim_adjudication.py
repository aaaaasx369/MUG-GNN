#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 138 — ATOMIC CLAIM ADJUDICATION

Real PHEME conversations:
  Ferguson: 500279160795721728
  Ottawa:   524932935137628160

Goal:
  Establish claim-level, within-thread first-introduction
  candidates and contemporaneous evidence review.

Stages:
  prepare  - Produce complete review materials
  finalize - Check two independent reviewers and evidence

No synthetic labels.
No automatic misinfo truth labels.
No unsupported-origin gold inferred from replies.
No retrospective evidence treated as contemporaneous.
No root shortcut.

Standard library only.
"""

import argparse
import csv
import json
import re
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

BASE = Path("outputs/mug_gnn_real")
SRC = BASE / "step123_125"
OUT = BASE / "step138"
OUT.mkdir(parents=True, exist_ok=True)

THREADS = {
    "FERGUSON": "500279160795721728",
    "OTTAWA": "524932935137628160",
}

CLAIMS = [
    {
        "claim_id": "F1_FAKE_PHOTOS",
        "case": "FERGUSON",
        "anchor_id": "500302889429241856",
        "canonical_claim": (
            "The robbery-related photographs "
            "circulating during the Ferguson incident "
            "were fabricated."
        ),
        "keywords": [
            "pics", "fake", "photo", "robbery",
            "video", "surveillance",
        ],
    },
    {
        "claim_id": "F2_NO_ROBBERY_REPORT",
        "case": "FERGUSON",
        "anchor_id": "500302889429241856",
        "canonical_claim": (
            "No robbery report had been made "
            "to the police regarding the convenience "
            "store incident."
        ),
        "keywords": [
            "robbery", "reported", "report",
            "called", "police", "911",
        ],
    },
    {
        "claim_id": "F3_RELEASED_VIDEO",
        "case": "FERGUSON",
        "anchor_id": "500302378931716096",
        "canonical_claim": (
            "Police publicly released robbery-related "
            "surveillance images or video."
        ),
        "keywords": [
            "pics", "robbery", "police",
            "video", "released",
        ],
    },
    {
        "claim_id": "O1_NO_OFFICIAL_CONFIRM",
        "case": "OTTAWA",
        "anchor_id": "524936650087231488",
        "canonical_claim": (
            "At the posting time, authorities had not "
            "officially confirmed that the gunman "
            "was neutralized."
        ),
        "keywords": [
            "confirmation", "confirmed", "gunman",
            "neutralized", "down", "police",
        ],
    },
    {
        "claim_id": "O2_NEUTRALIZED_REPORTED",
        "case": "OTTAWA",
        "anchor_id": "524941900223381504",
        "canonical_claim": (
            "A report had stated that the gunman "
            "was neutralized."
        ),
        "keywords": [
            "gunman", "neutralized", "reported",
            "stated", "down",
        ],
    },
    {
        "claim_id": "O3_OTHER_SUSPECTS",
        "case": "OTTAWA",
        "anchor_id": "524941900223381504",
        "canonical_claim": (
            "Other shooting suspects remained "
            "at large during the Ottawa incident."
        ),
        "keywords": [
            "suspects", "gunmen",
            "gunman", "at large",
            "searching", "multiple",
        ],
    },
]

# Discovery leads, not verified evidence.
# Precise first-publication times are deliberately blank.
LEADS = [
    {
        "case": "FERGUSON",
        "publisher": "Washington Post",
        "url": (
            "https://www.washingtonpost.com/news/"
            "post-nation/wp/2014/08/15/"
            "this-is-what-ferguson-police-say-"
            "occurred-in-the-minutes-leading-up-"
            "to-michael-browns-death/"
        ),
        "publication_date": "2014-08-15",
        "note": (
            "Contemporaneous article about the "
            "police robbery report and imagery."
        ),
    },
    {
        "case": "FERGUSON",
        "publisher": "Los Angeles Times",
        "url": (
            "https://www.latimes.com/nation/nationnow/"
            "la-nn-na-watch-video-michael-brown-"
            "robbery-20140815-story.html"
        ),
        "publication_date": "2014-08-15",
        "note": (
            "Contemporaneous article on police "
            "release of surveillance video."
        ),
    },
    {
        "case": "OTTAWA",
        "publisher": "RCMP After Action Review",
        "url": (
            "https://rcmp.ca/en/corporate-information/"
            "publications-and-manuals/"
            "external-engagement-and-coordination-"
            "parliament-hill-incident-october-22nd-"
            "2014-after-action-review"
        ),
        "publication_date": "",
        "note": (
            "Retrospective report with an event-time "
            "chronology. Internal information is NOT "
            "necessarily publicly available at that time."
        ),
    },
    {
        "case": "OTTAWA",
        "publisher": "Radio Canada International",
        "url": (
            "https://www.rcinet.ca/en/2014/10/22/"
            "soldier-shot-at-war-memorial-in-capital/"
        ),
        "publication_date": "2014-10-22",
        "note": (
            "Contemporaneous coverage. Verify exact "
            "publication and update times."
        ),
    },
]

NODE_FIELDS = [
    "claim_id", "case", "thread_id", "tweet_id",
    "anchor_id", "is_anchor", "is_root",
    "parent_id", "depth", "tweet_time_utc",
    "is_before_anchor", "is_ancestor",
    "path_from_root", "matched_keywords",
    "text", "canonical_claim",
    "reviewer1", "reviewer1_relation",
    "reviewer2", "reviewer2_relation", "notes",
]

EVIDENCE_FIELDS = [
    "evidence_id", "case", "publisher",
    "url", "reported_publication_date",
    "source_note",
    "verified_first_publication_utc",
    "version_verified_as_of_utc",
    "historical_capture_url",
    "exact_evidence_excerpt",
    "reviewed_claim_id",
    "evidence_relation",
    "publicly_available_at_time",
    "historical_version_verified",
    "reviewer1", "reviewer1_checked",
    "reviewer2", "reviewer2_checked",
    "notes",
]

CLAIM_FIELDS = [
    "claim_id", "case", "anchor_id",
    "canonical_claim",
    "reviewer1", "reviewer1_role",
    "reviewer2", "reviewer2_role",
    "reviewer1_status", "reviewer2_status",
    "reviewer1_first_in_thread",
    "reviewer2_first_in_thread",
    "notes",
]

RELATIONS = {
    "ASSERTS", "QUOTES", "DENIES",
    "QUESTIONS", "CORRECTS", "MENTIONS",
    "UNRELATED", "UNKNOWN",
}

STATUSES = {
    "SUPPORTED_AT_TIME",
    "UNSUPPORTED_AT_TIME",
    "CONTRADICTED_AT_TIME",
    "UNKNOWN",
}

EVIDENCE_RELATIONS = {
    "SUPPORTS", "CONTRADICTS",
    "DOCUMENTS_UNSUPPORTED",
    "CONTEXT_ONLY", "UNKNOWN",
}


def load_csv(path):
    if not path.exists():
        return []
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def save_csv(path, rows, columns):
    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(
            f, fieldnames=columns,
            extrasaction="ignore"
        )
        w.writeheader()
        w.writerows(rows)


def save_json(path, value):
    path.write_text(
        json.dumps(
            value, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )


def parse_time(s):
    s = str(s or "").strip()
    if not s:
        return None

    try:
        t = datetime.fromisoformat(
            s.replace("Z", "+00:00")
        )
        if t.tzinfo is not None:
            return t.astimezone(timezone.utc)
    except ValueError:
        pass

    try:
        return datetime.strptime(
            s, "%a %b %d %H:%M:%S %z %Y"
        ).astimezone(timezone.utc)
    except ValueError:
        return None


def iso(t):
    return t.isoformat().replace(
        "+00:00", "Z"
    )


def yes(v):
    return str(v or "").strip().upper() == "YES"


def consensus(row, suffix, allowed):
    p1 = row.get("reviewer1", "").strip()
    p2 = row.get("reviewer2", "").strip()

    a = row.get(
        "reviewer1_" + suffix, ""
    ).strip().upper()

    b = row.get(
        "reviewer2_" + suffix, ""
    ).strip().upper()

    if (
        not p1 or not p2 or p1 == p2
        or a != b or a not in allowed
    ):
        return "UNKNOWN"

    return a


def read_thread(tid):
    all_nodes = load_csv(
        SRC / "real_nodes.csv"
    )
    all_edges = load_csv(
        SRC / "real_reply_edges.csv"
    )

    nodes = {
        x["tweet_id"]: x
        for x in all_nodes
        if x["thread_id"] == tid
    }

    if not nodes:
        raise RuntimeError(
            "Missing thread " + tid
        )

    edge_rows = [
        e for e in all_edges
        if e["thread_id"] == tid
    ]

    parents = {}
    children = defaultdict(list)

    for e in edge_rows:
        p = e["parent_id"]
        c = e["child_id"]

        if p not in nodes or c not in nodes:
            raise RuntimeError(
                "Unresolved reply endpoint"
            )

        if c in parents:
            raise RuntimeError(
                "Two parents for " + c
            )

        parents[c] = p
        children[p].append(c)

    roots = [
        node_id for node_id in nodes
        if node_id not in parents
    ]

    if len(roots) != 1:
        raise RuntimeError(
            f"Expected 1 root: {roots}"
        )

    root = roots[0]

    depths = {root: 0}
    paths = {root: [root]}
    q = deque([root])

    while q:
        p = q.popleft()

        for child in children[p]:
            if child in depths:
                raise RuntimeError(
                    "Cycle in reply tree"
                )

            depths[child] = depths[p] + 1
            paths[child] = paths[p] + [child]
            q.append(child)

    if len(depths) != len(nodes):
        raise RuntimeError(
            "Unreachable reply nodes"
        )

    times = {}

    for nid, node in nodes.items():
        t = parse_time(node["created_at"])

        if not t:
            raise RuntimeError(
                "Invalid time for " + nid
            )

        times[nid] = t

    for e in edge_rows:
        p = e["parent_id"]
        c = e["child_id"]

        if times[p] > times[c]:
            raise RuntimeError(
                f"Chronology inversion: {p}->{c}"
            )

    return {
        "nodes": nodes,
        "parents": parents,
        "root": root,
        "paths": paths,
        "depths": depths,
        "times": times,
        "edge_count": len(edge_rows),
    }


def prepare():
    existing_nodes = {
        (r["claim_id"], r["tweet_id"]): r
        for r in load_csv(
            OUT / "claim_node_review.csv"
        )
    }

    existing_claims = {
        r["claim_id"]: r
        for r in load_csv(
            OUT / "claim_decision_review.csv"
        )
    }

    existing_evidence = {
        r["evidence_id"]: r
        for r in load_csv(
            OUT / "evidence_review.csv"
        )
    }

    graphs = {
        case: read_thread(tid)
        for case, tid in THREADS.items()
    }

    node_rows = []
    claim_rows = []
    evidence_rows = []

    for config in CLAIMS:
        cid = config["claim_id"]
        case = config["case"]
        tid = THREADS[case]

        graph = graphs[case]
        nodes = graph["nodes"]
        times = graph["times"]

        anchor = config["anchor_id"]

        if anchor not in nodes:
            raise RuntimeError(
                f"Anchor {anchor} not found in {tid}"
            )

        anchor_time = times[anchor]

        for nid, node in sorted(
            nodes.items(),
            key=lambda kv: (
                times[kv[0]], kv[0]
            )
        ):
            if times[nid] > anchor_time:
                continue

            text = node["text"]

            hits = [
                keyword for keyword in config["keywords"]
                if keyword.lower() in text.lower()
            ]

            row = {
                "claim_id": cid,
                "case": case,
                "thread_id": tid,
                "tweet_id": nid,
                "anchor_id": anchor,
                "is_anchor": int(nid == anchor),
                "is_root": int(
                    nid == graph["root"]
                ),
                "parent_id": graph[
                    "parents"
                ].get(nid, ""),
                "depth": graph["depths"][nid],
                "tweet_time_utc": iso(times[nid]),
                "is_before_anchor": int(
                    times[nid] < anchor_time
                ),
                "is_ancestor": int(
                    nid in graph["paths"][anchor][:-1]
                ),
                "path_from_root": " -> ".join(
                    graph["paths"][nid]
                ),
                "matched_keywords": "|".join(hits),
                "text": text,
                "canonical_claim": (
                    config["canonical_claim"]
                ),
            }

            old = existing_nodes.get(
                (cid, nid), {}
            )

            for field in NODE_FIELDS:
                if field not in row:
                    row[field] = old.get(
                        field, ""
                    )

            node_rows.append(row)

        old = existing_claims.get(cid, {})

        item = {
            "claim_id": cid,
            "case": case,
            "anchor_id": anchor,
            "canonical_claim": (
                config["canonical_claim"]
            ),
        }

        for field in CLAIM_FIELDS:
            if field not in item:
                item[field] = old.get(
                    field, ""
                )

        claim_rows.append(item)

    for i, lead in enumerate(LEADS, 1):
        eid = f"E{i:02d}"

        item = {
            "evidence_id": eid,
            "case": lead["case"],
            "publisher": lead["publisher"],
            "url": lead["url"],
            "reported_publication_date": (
                lead["publication_date"]
            ),
            "source_note": lead["note"],
        }

        old = existing_evidence.get(eid, {})

        for field in EVIDENCE_FIELDS:
            if field not in item:
                item[field] = old.get(
                    field, ""
                )

        evidence_rows.append(item)

    save_csv(
        OUT / "claim_node_review.csv",
        node_rows,
        NODE_FIELDS,
    )

    save_csv(
        OUT / "claim_decision_review.csv",
        claim_rows,
        CLAIM_FIELDS,
    )

    save_csv(
        OUT / "evidence_review.csv",
        evidence_rows,
        EVIDENCE_FIELDS,
    )

    print("=" * 76)
    print("STEP 138 — ATOMIC CLAIM REVIEW PREPARE")
    print("=" * 76)

    for case, graph in graphs.items():
        print()
        print("CASE:", case)
        print("ROOT:", graph["root"])
        print("NODES:", len(graph["nodes"]))
        print("REAL REPLY EDGES:", graph["edge_count"])

    for config in CLAIMS:
        cid = config["claim_id"]

        rows = [
            r for r in node_rows
            if r["claim_id"] == cid
        ]

        anchor = next(
            r for r in rows
            if r["is_anchor"] == 1
        )

        print("\n" + "-" * 76)
        print("CLAIM:", cid)
        print("CANONICAL:", config["canonical_claim"])
        print("ANCHOR:", config["anchor_id"])
        print("ANCHOR TIME:", anchor["tweet_time_utc"])
        print("ANCHOR TEXT:", anchor["text"])
        print("PRIOR OR TIED NODES:", len(rows))
        print(
            "PRIOR NODES OTHER THAN ANCHOR:",
            len(rows) - 1
        )

        # Rank for inspection only.
        relevant = [
            r for r in rows
            if r["matched_keywords"]
            and str(r["is_anchor"]) == "0"
        ]

        relevant.sort(
            key=lambda r: (
                -len(
                    r["matched_keywords"].split("|")
                ),
                r["tweet_time_utc"],
            )
        )

        print("TOP RELATED PRIOR TEXTS:")

        for r in relevant[:5]:
            print(
                " ", r["tweet_id"],
                ":", r["text"][:220]
            )

    print()
    print("TOTAL NODE-CLAIM REVIEW ROWS:", len(node_rows))
    print("EVIDENCE LEADS:", len(evidence_rows))
    print("FIRST UNSUPPORTED ORIGIN GOLD: 0")
    print("[DONE]")


def first_gate(cid, rows, claim):
    blockers = []

    anchor_id = claim["anchor_id"]

    anchor_row = next(
        (
            r for r in rows
            if r["tweet_id"] == anchor_id
        ),
        None,
    )

    if anchor_row is None:
        return [
            "ANCHOR_NOT_FOUND"
        ], None

    if anchor_row["is_root"] == "1":
        blockers.append(
            "ANCHOR_IS_ROOT"
        )

    anchor_role = consensus(
        claim, "role", RELATIONS
    )

    if anchor_role != "ASSERTS":
        blockers.append(
            "ANCHOR_NOT_DOUBLE_CONFIRMED_ASSERTION"
        )

    actual_anchor_relation = consensus(
        anchor_row, "relation", RELATIONS
    )

    if actual_anchor_relation != "ASSERTS":
        blockers.append(
            "ANCHOR_NODE_RELATION_UNREVIEWED"
        )

    earlier = [
        r for r in rows
        if r["tweet_id"] != anchor_id
    ]

    before_roles = [
        consensus(
            r, "relation", RELATIONS
        )
        for r in earlier
    ]

    if "UNKNOWN" in before_roles:
        blockers.append(
            "ALL_PRIOR_NODES_NOT_DOUBLE_REVIEWED"
        )

    if any(
        x in {
            "ASSERTS", "QUOTES",
            "DENIES", "QUESTIONS",
            "CORRECTS", "MENTIONS"
        }
        for x in before_roles
    ):
        blockers.append(
            "SAME_PROPOSITION_REFERENCED_EARLIER"
        )

    if consensus(
        claim,
        "first_in_thread",
        {"YES", "NO"}
    ) != "YES":
        blockers.append(
            "FIRST_INTRODUCTION_NOT_DOUBLE_CONFIRMED"
        )

    return blockers, anchor_row


def evidence_gate(
    claim,
    anchor_time,
    evidence_rows
):
    blockers = []
    eligible = []

    for row in evidence_rows:
        if row["case"] != claim["case"]:
            continue

        if row["reviewed_claim_id"] != claim["claim_id"]:
            continue

        pub = parse_time(
            row["verified_first_publication_utc"]
        )

        version = parse_time(
            row["version_verified_as_of_utc"]
        )

        if pub is None or version is None:
            continue

        if pub > anchor_time or version > anchor_time:
            continue

        if not (
            yes(row["publicly_available_at_time"])
            and yes(row["historical_version_verified"])
            and yes(row["reviewer1_checked"])
            and yes(row["reviewer2_checked"])
        ):
            continue

        a = row["reviewer1"].strip()
        b = row["reviewer2"].strip()

        if not a or not b or a == b:
            continue

        if not (
            row["exact_evidence_excerpt"].strip()
            and row["historical_capture_url"].strip()
        ):
            continue

        if row["evidence_relation"] not in (
            EVIDENCE_RELATIONS - {"UNKNOWN"}
        ):
            continue

        eligible.append(row)

    support = [
        e for e in eligible
        if e["evidence_relation"] == "SUPPORTS"
    ]

    challenges = [
        e for e in eligible
        if e["evidence_relation"] in {
            "CONTRADICTS",
            "DOCUMENTS_UNSUPPORTED",
        }
    ]

    if support:
        blockers.append(
            "PRIOR_PUBLIC_SUPPORT_EXISTS"
        )

    status = consensus(
        claim,
        "status",
        STATUSES,
    )

    if status not in {
        "UNSUPPORTED_AT_TIME",
        "CONTRADICTED_AT_TIME",
    }:
        blockers.append(
            "NOT_DOUBLE_ADJUDICATED_UNSUPPORTED"
        )

    if not challenges:
        blockers.append(
            "NO_VERIFIED_CONTEMPORANEOUS_CHALLENGE"
        )

    if not eligible:
        blockers.append(
            "NO_ELIGIBLE_HISTORICAL_EVIDENCE"
        )

    return blockers, eligible


def finalize():
    rows = load_csv(
        OUT / "claim_node_review.csv"
    )

    claims = load_csv(
        OUT / "claim_decision_review.csv"
    )

    evidence = load_csv(
        OUT / "evidence_review.csv"
    )

    by_claim = defaultdict(list)

    for row in rows:
        by_claim[row["claim_id"]].append(row)

    decisions = []
    certified = []

    for claim in claims:
        cid = claim["claim_id"]

        blockers, anchor = first_gate(
            cid,
            by_claim[cid],
            claim,
        )

        eligible = []

        if anchor:
            t = parse_time(
                anchor["tweet_time_utc"]
            )

            if t is None:
                blockers.append(
                    "INVALID_ANCHOR_TIME"
                )
            else:
                b, eligible = evidence_gate(
                    claim, t, evidence
                )
                blockers.extend(b)

        blockers = sorted(set(blockers))

        status = (
            "REVIEWER_ATTESTED_CANDIDATE"
            if not blockers
            else "UNKNOWN"
        )

        decision = {
            "claim_id": cid,
            "case": claim["case"],
            "anchor_id": claim["anchor_id"],
            "status": status,
            "blockers": "|".join(blockers),
            "eligible_historical_evidence": len(
                eligible
            ),
        }

        decisions.append(decision)

        if not blockers:
            certified.append({
                **decision,
                "scope": (
                    "FIRST_WITHIN_OBSERVED_THREAD"
                ),
                "certification": (
                    "DOUBLE_REVIEW_ATTESTED_ONLY"
                ),
                "independent_external_audit": (
                    "NOT_DONE"
                ),
            })

    save_csv(
        OUT / "gold_decisions.csv",
        decisions,
        [
            "claim_id", "case",
            "anchor_id", "status",
            "blockers",
            "eligible_historical_evidence",
        ],
    )

    save_csv(
        OUT / "reviewer_attested_candidates.csv",
        certified,
        [
            "claim_id", "case",
            "anchor_id", "status",
            "blockers",
            "eligible_historical_evidence",
            "scope", "certification",
            "independent_external_audit",
        ],
    )

    summary = {
        "atomic_claims": len(claims),
        "reviewer_attested_candidates": len(
            certified
        ),
        "independently_verified_gold": 0,
        "decisions": decisions,
    }

    save_json(
        OUT / "gold_readiness.json",
        summary,
    )

    print("=" * 76)
    print("STEP 138 — GOLD ELIGIBILITY")
    print("=" * 76)

    for d in decisions:
        print()
        print("CLAIM:", d["claim_id"])
        print("ANCHOR:", d["anchor_id"])
        print("STATUS:", d["status"])
        print("BLOCKERS:", d["blockers"])
        print(
            "ELIGIBLE EVIDENCE:",
            d["eligible_historical_evidence"]
        )

    print()
    print(
        "REVIEWER-ATTESTED:",
        len(certified)
    )
    print("INDEPENDENT VERIFIED GOLD: 0")
    print("[DONE]")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        required=True,
        choices=["prepare", "finalize"],
    )

    args = parser.parse_args()

    if args.stage == "prepare":
        prepare()
    else:
        finalize()


if __name__ == "__main__":
    main()
