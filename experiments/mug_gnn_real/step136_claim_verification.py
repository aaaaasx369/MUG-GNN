#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 136 — REAL NON-ROOT CLAIM VERIFICATION

Goal:
  Test whether 3 real PHEME non-root nodes
  qualify as observed first unsupported origins.

Stages:
  prepare:
    - Load real observed conversations
    - Rebuild complete reply graph
    - Verify parent/child chronology
    - Compare ALL earlier nodes, including siblings
    - Generate review queue and evidence ledger
    - Preserve prior reviewer work on reruns

  finalize:
    - Require independent double review
    - Check ALL prior nodes for same claim
    - Check timestamp and historical evidence
    - Block retrospective-only evidence
    - Generate decisions; no automatic truth

Only standard-library dependencies.

IMPORTANT:
  Lexical similarity is a discovery cue,
  not semantic-equivalence Gold.
  Historical evidence is not verified by
  typing a URL or publication date.
  Reviewer attestations are not proof
  of exhaustive Internet-wide absence.
"""

import argparse
import csv
import json
import re
import html

from collections import defaultdict, Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from difflib import SequenceMatcher

ROOT = Path("outputs/mug_gnn_real")
SRC = ROOT / "step123_125"
OUT = ROOT / "step136"

OUT.mkdir(parents=True, exist_ok=True)

CASES = {
    "GW_AUTOPILOT": {
        "event": "germanwings-crash",
        "thread_id": "580325090367315968",
        "target_id": "581075660690575360",
        "claim": (
            "Flight 4U9525 autopilot selected altitude "
            "was changed from 38,000 feet to 100 feet "
            "at approximately 09:30:55 UTC."
        ),
        "source_leads": [
            {
                "publisher": "Flightradar24 reporting / Yahoo",
                "url": (
                    "https://www.yahoo.com/news/"
                    "germanwings-pilot-ordered-jet-down-"
                    "100-feet-trackers-172624949--finance.html"
                ),
                "reported_date": "2015-03-26",
                "reported_time_utc": "2015-03-26T17:26:00Z",
                "position": "PRIOR_SUPPORT_LEAD",
                "note": (
                    "Report attributes the 38000-to-100 "
                    "observation to Flightradar24. "
                    "Exact timestamp and historical text "
                    "require reviewer verification."
                ),
            },
        ],
    },
    "SYDNEY_EMPLOYEES": {
        "event": "sydneysiege",
        "thread_id": "544309275141885952",
        "target_id": "544311985999867905",
        "claim": (
            "A company spokesperson reported "
            "approximately ten Lindt Cafe employees "
            "were present during the Sydney siege."
        ),
        "source_leads": [
            {
                "publisher": "Euronews",
                "url": (
                    "https://www.euronews.com/2014/12/15/"
                    "australia-two-hostages-and-gunman-"
                    "killed-as-police-storm-sydney-siege-cafe"
                ),
                "reported_date": "2014-12-15",
                "reported_time_utc": "",
                "position": "POSSIBLE_PRIOR_SUPPORT_LEAD",
                "note": (
                    "Article reports an approximate "
                    "staff estimate; version and exact "
                    "time need checking."
                ),
            },
            {
                "publisher": "NSW Coroner (retrospective)",
                "url": (
                    "https://coroners.nsw.gov.au/documents/"
                    "findings/2017/"
                    "lindt_cafe_findings-and-recommendations.pdf"
                ),
                "reported_date": "2017",
                "reported_time_utc": "",
                "position": "RETROSPECTIVE_FINDING",
                "note": (
                    "Later official findings are not "
                    "contemporaneous evidence."
                ),
            },
        ],
    },
    "FERGUSON_BELMAR": {
        "event": "ferguson",
        "thread_id": "500307001629745152",
        "target_id": "500405555282726912",
        "claim": (
            "Police Chief Jon Belmar reported "
            "a shot fired in the vehicle and "
            "Michael Brown being shot approximately "
            "35 feet from the vehicle."
        ),
        "source_leads": [
            {
                "publisher": "ABC News",
                "url": (
                    "https://www-cdn.abcnews.com/US/"
                    "witness-missouri-teens-hands-cop-shot/"
                    "story?id=24920358"
                ),
                "reported_date": "2014-08-10",
                "reported_time_utc": "",
                "position": "PRIOR_SUPPORT_LEAD",
                "note": (
                    "Contemporaneous reporting of "
                    "Belmar's statement, not necessarily "
                    "independent proof of underlying events."
                ),
            },
            {
                "publisher": "Washington Post",
                "url": (
                    "https://www.washingtonpost.com/"
                    "news/post-nation/wp/2014/08/12/"
                    "ferguson-police-wont-identify-officer-"
                    "who-shot-and-killed-michael-brown/"
                ),
                "reported_date": "2014-08-12",
                "reported_time_utc": "",
                "position": "PRIOR_SUPPORT_LEAD",
                "note": (
                    "Check publication time, version, "
                    "and fidelity to the attributed claim."
                ),
            },
        ],
    },
}

NODE_STATUSES = {
    "ASSERTS_SAME_CLAIM",
    "QUOTES_SAME_CLAIM",
    "DENIES_SAME_CLAIM",
    "QUESTIONS_SAME_CLAIM",
    "DIFFERENT_CLAIM",
    "UNKNOWN",
}

EVIDENCE_POSITIONS = {
    "SUPPORTS_AS_REPORTED",
    "CONTRADICTS_AT_TIME",
    "DOCUMENTS_UNSUBSTANTIATED_AT_TIME",
    "NOT_RELEVANT",
    "UNKNOWN",
}

TARGET_STATUSES = {
    "SUPPORTED_AT_TIME",
    "UNSUPPORTED_AT_TIME",
    "CONTRADICTED_AT_TIME",
    "UNKNOWN",
}

NODE_COLUMNS = [
    "case_id", "event", "thread_id",
    "target_tweet_id", "tweet_id", "is_target",
    "is_root", "parent_id", "depth",
    "tweet_time_utc", "minutes_before_target",
    "ancestor_of_target", "same_branch_as_target",
    "raw_text", "target_claim",
    "lexical_overlap", "shared_contiguous_tokens",
    "heuristic_review_priority",
    "reviewer1", "reviewer1_relation",
    "reviewer2", "reviewer2_relation",
    "notes",
]

EVIDENCE_COLUMNS = [
    "case_id", "claim",
    "target_tweet_id", "target_time_utc",
    "publisher", "url",
    "reported_date", "reported_time_utc",
    "lead_position", "lead_note",
    "verified_published_time_utc",
    "historical_capture_url",
    "historical_capture_time_utc",
    "historical_excerpt",
    "reviewed_position",
    "reviewer1", "reviewer2",
    "reviewer1_checked",
    "reviewer2_checked",
    "historical_content_verified",
    "independence_checked",
    "notes",
]

TARGET_COLUMNS = [
    "case_id", "thread_id",
    "target_tweet_id", "target_time_utc",
    "canonical_claim",
    "reviewer1", "reviewer1_role",
    "reviewer2", "reviewer2_role",
    "reviewer1_support",
    "reviewer2_support",
    "historical_evidence_ids",
    "review_notes",
]


def read_csv(path):
    if not path.exists():
        return []

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns):
    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=columns,
            extrasaction="ignore",
        )
        w.writeheader()
        w.writerows(rows)


def write_json(path, value):
    path.write_text(
        json.dumps(
            value, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )


def load_jsonl(path):
    rows = []
    if not path.exists():
        return rows

    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def parse_time(value):
    s = str(value or "").strip()

    if not s:
        return None

    try:
        d = datetime.fromisoformat(
            s.replace("Z", "+00:00")
        )

        if d.tzinfo is not None:
            return d.astimezone(timezone.utc)

    except ValueError:
        pass

    try:
        return datetime.strptime(
            s, "%a %b %d %H:%M:%S %z %Y"
        ).astimezone(timezone.utc)

    except ValueError:
        return None


def iso(value):
    d = parse_time(value)

    if d is None:
        return ""

    return d.isoformat().replace(
        "+00:00", "Z"
    )


def tokenize(text):
    text = html.unescape(
        str(text or "")
    ).lower()

    text = re.sub(
        r"https?://\S+|@\w+",
        " ", text
    )

    return re.findall(
        r"[a-z0-9]+",
        text
    )


def similarity(a, b):
    aa = set(tokenize(a))
    bb = set(tokenize(b))

    if not aa or not bb:
        return 0.0

    return len(aa & bb) / max(
        1, min(len(aa), len(bb))
    )


def longest_span(a, b):
    aa = tokenize(a)
    bb = tokenize(b)

    m = SequenceMatcher(
        None, aa, bb,
        autojunk=False
    ).find_longest_match(
        0, len(aa), 0, len(bb)
    )

    return m.size


def is_yes(value):
    return str(value or "").strip().upper() == "YES"


def norm(value):
    return str(value or "").strip().upper()


def two_reviewers(r, field):
    p1 = str(
        r.get("reviewer1", "")
    ).strip()

    p2 = str(
        r.get("reviewer2", "")
    ).strip()

    a = norm(
        r.get("reviewer1_" + field, "")
    )

    b = norm(
        r.get("reviewer2_" + field, "")
    )

    if (
        not p1
        or not p2
        or p1 == p2
        or a != b
    ):
        return "UNKNOWN"

    return a


def load_thread(case):
    nodes = read_csv(
        SRC / "real_nodes.csv"
    )

    edges = read_csv(
        SRC / "real_reply_edges.csv"
    )

    tid = case["thread_id"]

    local_nodes = [
        n for n in nodes
        if n["thread_id"] == tid
    ]

    local_edges = [
        e for e in edges
        if e["thread_id"] == tid
    ]

    if not local_nodes:
        raise RuntimeError(
            "Thread missing from Step123: " + tid
        )

    by_id = {
        n["tweet_id"]: n
        for n in local_nodes
    }

    if len(by_id) != len(local_nodes):
        raise RuntimeError(
            "Duplicate tweet IDs"
        )

    parents = {}
    children = defaultdict(list)

    for e in local_edges:
        p = e["parent_id"]
        c = e["child_id"]

        if p not in by_id or c not in by_id:
            raise RuntimeError(
                "Missing real graph endpoint"
            )

        if c in parents:
            raise RuntimeError(
                "Multiple real reply parents"
            )

        parents[c] = p
        children[p].append(c)

    roots = [
        node for node in by_id
        if node not in parents
    ]

    if len(roots) != 1:
        raise RuntimeError(
            f"Expected one root; got {roots}"
        )

    depths = {roots[0]: 0}
    queue = deque([roots[0]])

    while queue:
        current = queue.popleft()

        for child in children[current]:
            if child in depths:
                raise RuntimeError(
                    "Cycle in real reply graph"
                )

            depths[child] = (
                depths[current] + 1
            )

            queue.append(child)

    if len(depths) != len(by_id):
        raise RuntimeError(
            "Unreachable real graph nodes"
        )

    for edge in local_edges:
        p = edge["parent_id"]
        c = edge["child_id"]

        pt = parse_time(
            by_id[p]["created_at"]
        )
        ct = parse_time(
            by_id[c]["created_at"]
        )

        if pt is None or ct is None:
            raise RuntimeError(
                "Unparseable timestamp on "
                f"{p}->{c}"
            )

        if pt > ct:
            raise RuntimeError(
                "True chronological inversion on "
                f"{p}->{c}"
            )

    return (
        by_id, parents, depths, roots[0],
        local_edges
    )


def ancestors_of(tid, parents):
    ancestors = set()
    current = parents.get(tid)

    while current:
        if current in ancestors:
            raise RuntimeError(
                "Cycle while tracing ancestors"
            )

        ancestors.add(current)
        current = parents.get(current)

    return ancestors


def prepare():
    existing_nodes = {
        (r["case_id"], r["tweet_id"]): r
        for r in read_csv(
            OUT / "all_prior_node_review.csv"
        )
    }

    existing_evidence = {
        (r["case_id"], r["url"]): r
        for r in read_csv(
            OUT / "historical_evidence_review.csv"
        )
    }

    existing_targets = {
        r["case_id"]: r
        for r in read_csv(
            OUT / "target_decisions_review.csv"
        )
    }

    node_rows = []
    evidence_rows = []
    targets = []
    diagnostics = []

    for case_id, config in CASES.items():
        by_id, parents, depths, root, edges = (
            load_thread(config)
        )

        target_id = config["target_id"]

        if target_id not in by_id:
            raise RuntimeError(
                "Target missing: " + target_id
            )

        target = by_id[target_id]
        target_time = parse_time(
            target["created_at"]
        )

        if target_time is None:
            raise RuntimeError(
                "Unparseable target timestamp"
            )

        target_ancestors = ancestors_of(
            target_id, parents
        )

        prior = [
            n for n in by_id.values()
            if parse_time(n["created_at"])
            and parse_time(n["created_at"])
            <= target_time
        ]

        prior.sort(
            key=lambda r: (
                parse_time(r["created_at"]),
                r["tweet_id"],
            )
        )

        for n in prior:
            tweet_id = n["tweet_id"]

            row = {
                "case_id": case_id,
                "event": config["event"],
                "thread_id": config["thread_id"],
                "target_tweet_id": target_id,
                "tweet_id": tweet_id,
                "is_target": int(
                    tweet_id == target_id
                ),
                "is_root": int(
                    tweet_id == root
                ),
                "parent_id": parents.get(
                    tweet_id, ""
                ),
                "depth": depths[tweet_id],
                "tweet_time_utc": iso(
                    n["created_at"]
                ),
                "minutes_before_target": round(
                    (
                        target_time
                        - parse_time(n["created_at"])
                    ).total_seconds() / 60,
                    3,
                ),
                "ancestor_of_target": int(
                    tweet_id in target_ancestors
                ),
                "same_branch_as_target": int(
                    tweet_id in target_ancestors
                    or tweet_id == target_id
                ),
                "raw_text": n["text"],
                "target_claim": config["claim"],
                "lexical_overlap": round(
                    similarity(
                        config["claim"],
                        n["text"]
                    ), 4
                ),
                "shared_contiguous_tokens": (
                    longest_span(
                        config["claim"],
                        n["text"]
                    )
                ),
            }

            row["heuristic_review_priority"] = (
                round(
                    row["lexical_overlap"] * 100
                    + row["shared_contiguous_tokens"] * 2
                    + (
                        20 if tweet_id == target_id
                        else 0
                    ),
                    2,
                )
            )

            old = existing_nodes.get(
                (case_id, tweet_id), {}
            )

            for key in [
                "reviewer1",
                "reviewer1_relation",
                "reviewer2",
                "reviewer2_relation",
                "notes",
            ]:
                row[key] = old.get(key, "")

            node_rows.append(row)

        for lead in config["source_leads"]:
            old = existing_evidence.get(
                (case_id, lead["url"]), {}
            )

            row = {
                "case_id": case_id,
                "claim": config["claim"],
                "target_tweet_id": target_id,
                "target_time_utc": iso(
                    target["created_at"]
                ),
                "publisher": lead["publisher"],
                "url": lead["url"],
                "reported_date": lead["reported_date"],
                "reported_time_utc": lead[
                    "reported_time_utc"
                ],
                "lead_position": lead["position"],
                "lead_note": lead["note"],
            }

            for key in EVIDENCE_COLUMNS:
                if key not in row:
                    row[key] = old.get(key, "")

            evidence_rows.append(row)

        previous = existing_targets.get(
            case_id, {}
        )

        target_row = {
            "case_id": case_id,
            "thread_id": config["thread_id"],
            "target_tweet_id": target_id,
            "target_time_utc": iso(
                target["created_at"]
            ),
            "canonical_claim": config["claim"],
        }

        for field in TARGET_COLUMNS:
            if field not in target_row:
                target_row[field] = (
                    previous.get(field, "")
                )

        targets.append(target_row)

        diagnostics.append({
            "case_id": case_id,
            "event": config["event"],
            "target_tweet_id": target_id,
            "root_id": root,
            "target_is_non_root": (
                target_id != root
            ),
            "total_real_nodes": len(by_id),
            "total_real_reply_edges": len(edges),
            "earlier_or_tied_nodes": len(prior),
            "prior_nodes_on_ancestor_path": len(
                target_ancestors
            ),
            "other_branch_nodes_to_check": sum(
                n["tweet_id"]
                not in target_ancestors
                and n["tweet_id"] != target_id
                for n in prior
            ),
            "target_time_utc": iso(
                target["created_at"]
            ),
            "gold": "UNKNOWN",
        })

    write_csv(
        OUT / "all_prior_node_review.csv",
        node_rows,
        NODE_COLUMNS,
    )

    write_csv(
        OUT / "historical_evidence_review.csv",
        evidence_rows,
        EVIDENCE_COLUMNS,
    )

    write_csv(
        OUT / "target_decisions_review.csv",
        targets,
        TARGET_COLUMNS,
    )

    write_csv(
        OUT / "case_diagnostics.csv",
        diagnostics,
        list(diagnostics[0]),
    )

    print("=" * 78)
    print("STEP 136 — HISTORICAL CLAIM VERIFICATION")
    print("=" * 78)

    for d in diagnostics:
        print()
        print("CASE:", d["case_id"])

        for k, v in d.items():
            print(f"{k}: {v}")

    print()
    print("TOTAL PRIOR NODE REVIEW ROWS:",
          len(node_rows))
    print("HISTORICAL SOURCE LEADS:",
          len(evidence_rows))
    print("ALL GOLD REMAINS UNKNOWN")


def evidence_gate(row, target_time):
    """
    Reviewer-attested historical evidence.

    Even if this gate passes, independent audit
    of the historical content remains necessary.
    """

    if not (
        is_yes(row["reviewer1_checked"])
        and is_yes(row["reviewer2_checked"])
        and is_yes(row["historical_content_verified"])
        and is_yes(row["independence_checked"])
    ):
        return False, "SOURCE_NOT_DOUBLE_VERIFIED"

    p1 = row["reviewer1"].strip()
    p2 = row["reviewer2"].strip()

    if not p1 or not p2 or p1 == p2:
        return False, "SOURCE_REVIEWERS_NOT_INDEPENDENT"

    if not row["historical_excerpt"].strip():
        return False, "SOURCE_EXCERPT_MISSING"

    published = parse_time(
        row["verified_published_time_utc"]
    )

    if published is None:
        return False, "PRECISE_PUBLICATION_TIME_MISSING"

    if published > target_time:
        return False, "SOURCE_PUBLISHED_AFTER_TWEET"

    # If a historical capture is supplied, the
    # capture itself must not be future-dated.
    capture = row[
        "historical_capture_time_utc"
    ].strip()

    if capture:
        ct = parse_time(capture)

        if ct is None:
            return False, "INVALID_CAPTURE_TIMESTAMP"

        if ct > target_time:
            return False, "CAPTURE_AFTER_TARGET"

    if norm(row["reviewed_position"]) not in (
        EVIDENCE_POSITIONS
    ):
        return False, "SOURCE_POSITION_NOT_REVIEWED"

    if norm(row["reviewed_position"]) == "UNKNOWN":
        return False, "SOURCE_POSITION_UNKNOWN"

    return True, "ATTESTED_HISTORICAL_EVIDENCE"


def finalize():
    node_rows = read_csv(
        OUT / "all_prior_node_review.csv"
    )

    evidence_rows = read_csv(
        OUT / "historical_evidence_review.csv"
    )

    targets = read_csv(
        OUT / "target_decisions_review.csv"
    )

    grouped_nodes = defaultdict(list)
    grouped_evidence = defaultdict(list)

    for r in node_rows:
        grouped_nodes[r["case_id"]].append(r)

    for r in evidence_rows:
        grouped_evidence[r["case_id"]].append(r)

    decisions = []
    candidates = []

    for target in targets:
        case_id = target["case_id"]
        target_id = target[
            "target_tweet_id"
        ]

        target_time = parse_time(
            target["target_time_utc"]
        )

        reasons = []

        if target_time is None:
            reasons.append(
                "INVALID_TARGET_TIME"
            )

        rows = grouped_nodes[case_id]

        if not rows:
            reasons.append(
                "NO_NODE_REVIEW_ROWS"
            )

        reviewed = {}

        for r in rows:
            status = two_reviewers(
                r, "relation"
            )

            if status not in NODE_STATUSES:
                status = "UNKNOWN"

            reviewed[r["tweet_id"]] = status

        target_relation = reviewed.get(
            target_id, "UNKNOWN"
        )

        if target_relation != "ASSERTS_SAME_CLAIM":
            reasons.append(
                "TARGET_NOT_ADJUDICATED_AS_ASSERTION"
            )

        earlier = [
            r for r in rows
            if r["tweet_id"] != target_id
        ]

        if any(
            reviewed[r["tweet_id"]]
            == "UNKNOWN"
            for r in earlier
        ):
            reasons.append(
                "EARLIER_NODES_NOT_DOUBLE_REVIEWED"
            )

        if any(
            reviewed[r["tweet_id"]]
            in (
                "ASSERTS_SAME_CLAIM",
                "QUOTES_SAME_CLAIM",
            )
            for r in earlier
        ):
            reasons.append(
                "SAME_CLAIM_APPEARED_EARLIER"
            )

        # A prior denial/question about the same
        # proposition makes "first mention"
        # ambiguous. Treat it conservatively.
        if any(
            reviewed[r["tweet_id"]]
            in (
                "DENIES_SAME_CLAIM",
                "QUESTIONS_SAME_CLAIM",
            )
            for r in earlier
        ):
            reasons.append(
                "CLAIM_REFERENCED_EARLIER"
            )

        role = two_reviewers(
            target, "role"
        )

        support = two_reviewers(
            target, "support"
        )

        if role != "ASSERTS_SAME_CLAIM":
            reasons.append(
                "TARGET_ROLE_NOT_DOUBLE_CONFIRMED"
            )

        if support not in TARGET_STATUSES - {
            "UNKNOWN"
        }:
            reasons.append(
                "TARGET_HISTORICAL_STATUS_UNKNOWN"
            )

        valid_sources = []
        source_diagnostics = []

        if target_time is not None:
            for source in grouped_evidence[case_id]:
                valid, reason = evidence_gate(
                    source, target_time
                )

                source_diagnostics.append({
                    "url": source["url"],
                    "valid": valid,
                    "reason": reason,
                })

                if valid:
                    valid_sources.append(source)

        supporting_sources = [
            source for source in valid_sources
            if norm(
                source["reviewed_position"]
            ) == "SUPPORTS_AS_REPORTED"
        ]

        contradiction_sources = [
            source for source in valid_sources
            if norm(
                source["reviewed_position"]
            ) in (
                "CONTRADICTS_AT_TIME",
                "DOCUMENTS_UNSUBSTANTIATED_AT_TIME",
            )
        ]

        if supporting_sources:
            reasons.append(
                "PRIOR_PUBLIC_SUPPORT_EXISTS"
            )

        if support not in (
            "UNSUPPORTED_AT_TIME",
            "CONTRADICTED_AT_TIME"
        ):
            reasons.append(
                "NOT_ADJUDICATED_UNSUPPORTED"
            )

        if not contradiction_sources:
            reasons.append(
                "NO_VERIFIED_CONTEMPORANEOUS_"
                "UNSUPPORTED_EVIDENCE"
            )

        if not valid_sources:
            reasons.append(
                "NO_VERIFIED_HISTORICAL_EVIDENCE"
            )

        accepted = (
            not reasons
            and target_time is not None
        )

        if accepted:
            candidates.append({
                "case_id": case_id,
                "thread_id": target["thread_id"],
                "origin_tweet_id": target_id,
                "claim": target["canonical_claim"],
                "origin_time_utc": (
                    target["target_time_utc"]
                ),
                "certification": (
                    "DOUBLE_REVIEW_ATTESTED_"
                    "NOT_INDEPENDENTLY_VERIFIED"
                ),
                "scope": (
                    "FIRST_WITHIN_OBSERVED_THREAD"
                ),
                "global_origin": False,
            })

        decisions.append({
            "case_id": case_id,
            "target_tweet_id": target_id,
            "decision": (
                "REVIEWER_ATTESTED_CANDIDATE"
                if accepted else "UNKNOWN"
            ),
            "reason_codes": (
                "|".join(sorted(set(reasons)))
                if reasons else "NONE"
            ),
            "reviewed_prior_nodes": sum(
                reviewed.get(
                    r["tweet_id"]
                ) != "UNKNOWN"
                for r in earlier
            ),
            "total_prior_nodes": len(earlier),
            "historically_eligible_sources": len(
                valid_sources
            ),
            "prior_support_sources": len(
                supporting_sources
            ),
            "contemporaneous_challenge_sources": len(
                contradiction_sources
            ),
            "source_diagnostics": (
                json.dumps(
                    source_diagnostics,
                    ensure_ascii=False
                )
            ),
        })

    decision_fields = [
        "case_id",
        "target_tweet_id",
        "decision",
        "reason_codes",
        "reviewed_prior_nodes",
        "total_prior_nodes",
        "historically_eligible_sources",
        "prior_support_sources",
        "contemporaneous_challenge_sources",
        "source_diagnostics",
    ]

    candidate_fields = [
        "case_id",
        "thread_id",
        "origin_tweet_id",
        "claim",
        "origin_time_utc",
        "certification",
        "scope",
        "global_origin",
    ]

    write_csv(
        OUT / "gold_decisions.csv",
        decisions,
        decision_fields,
    )

    write_csv(
        OUT / "origin_gold_candidates.csv",
        candidates,
        candidate_fields,
    )

    summary = {
        "cases": len(targets),
        "reviewer_attested_candidates": len(
            candidates
        ),
        "independently_verified_gold": 0,
        "global_origins": 0,
        "decisions": decisions,
        "important": (
            "Finalized candidates remain reviewer "
            "attestations. This program cannot "
            "prove the historical absence of "
            "all other sources."
        ),
    }

    write_json(
        OUT / "gold_readiness.json",
        summary
    )

    print("=" * 78)
    print("STEP 136 — GOLD ELIGIBILITY")
    print("=" * 78)

    for d in decisions:
        print()
        print("CASE:", d["case_id"])
        print("DECISION:", d["decision"])
        print(
            "PRIOR NODES:",
            d["reviewed_prior_nodes"],
            "/",
            d["total_prior_nodes"],
        )
        print(
            "VALID HISTORICAL SOURCES:",
            d["historically_eligible_sources"],
        )
        print(
            "PRIOR SUPPORT SOURCES:",
            d["prior_support_sources"],
        )
        print(
            "BLOCKERS:",
            d["reason_codes"]
        )

    print()
    print(
        "REVIEWER-ATTESTED CANDIDATES:",
        len(candidates)
    )
    print(
        "INDEPENDENTLY VERIFIED GOLD: 0"
    )
    print("[DONE]")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=["prepare", "finalize"],
        required=True,
    )

    args = parser.parse_args()

    if args.stage == "prepare":
        prepare()
    else:
        finalize()


if __name__ == "__main__":
    main()
