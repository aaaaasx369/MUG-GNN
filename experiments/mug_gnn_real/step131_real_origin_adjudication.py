#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 131 — TWO REAL PHEME CASES

P002: Germanwings religious-conversion rumor
P003: Banksy / Lucille Clerc attribution rumor

Input:
  outputs/mug_gnn_real/step130/top_case_dossiers.json

Stages:
  prepare  - claim-aligned review and evidence leads
  finalize - strict evidence/reviewer audit

No synthetic data.
No automatically assigned unsupported gold.
No root-as-gold shortcut.
No assumption that reply = propagation.

All outputs use Python standard library.
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("outputs/mug_gnn_real")
INPUT = ROOT / "step130/top_case_dossiers.json"
OUT = ROOT / "step131"
OUT.mkdir(parents=True, exist_ok=True)

CASES = {
    "581293286268129280": {
        "case_id": "P002_GERMANWINGS",
        "claim_id": "GW_COPILOT_MUSLIM_CONVERT",
        "statement": (
            "Germanwings Flight 9525 co-pilot "
            "Andreas Lubitz converted to Islam."
        ),
        "subject": "Andreas Lubitz",
        "keywords": [
            "muslim", "islam", "convert",
            "converted", "copilot", "co-pilot",
            "lubitz",
        ],
        "evidence_leads": [
            {
                "publisher": "Washington Examiner",
                "url": (
                    "https://www.washingtonexaminer.com/"
                    "news/1448688/the-germanwings-co-"
                    "pilots-non-existent-muslim-conversion/"
                ),
                "reported_date": "2015-03-28",
            },
            {
                "publisher": "Ya Libnan",
                "url": (
                    "https://yalibnan.com/2015/03/29/"
                    "no-proof-that-co-pilot-of-germanwings-"
                    "flight-9525-was-a-muslim-convert/"
                ),
                "reported_date": "2015-03-29",
            },
        ],
    },
    "553152395371630592": {
        "case_id": "P003_BANKSY",
        "claim_id": "BANKSY_CHARLIE_ARTWORK",
        "statement": (
            "The Charlie Hebdo tribute illustration "
            "with three red pencils was created by Banksy."
        ),
        "subject": "Charlie Hebdo tribute artwork",
        "keywords": [
            "banksy", "lucille", "clerc",
            "cartoon", "artist", "drawn",
            "illustration", "tribute",
        ],
        "evidence_leads": [
            {
                "publisher": "Fast Company",
                "url": (
                    "https://www.fastcompany.com/3040652/"
                    "banksy-tribute-to-charlie-hebdo-"
                    "not-actually-by-banksy-but-still-resonates"
                ),
                "reported_date": "2015-01-08",
            },
            {
                "publisher": "Los Angeles Times",
                "url": (
                    "https://www.latimes.com/world/europe/"
                    "la-et-paris-attack-banksy-french-artist-"
                    "20150108-htmlstory.html"
                ),
                "reported_date": "2015-01-08",
            },
        ],
    },
}

LABELS = {
    "ASSERTS",
    "REPEATS",
    "QUOTES_ONLY",
    "DENIES",
    "QUESTIONS",
    "OTHER",
    "UNKNOWN",
}

SUPPORT = {
    "SUPPORTED_AT_TIME",
    "UNSUPPORTED_AT_TIME",
    "CONTRADICTED_AT_TIME",
    "NOT_APPLICABLE",
    "UNKNOWN",
}

FIELDS = [
    "case_id", "thread_id", "event",
    "claim_id", "claim_statement",
    "tweet_id", "parent_id",
    "depth", "is_root",
    "created_at", "text",
    "heuristic_role", "review_priority",
    "reviewer1", "reviewer1_role",
    "reviewer2", "reviewer2_role",
    "reviewer1_support",
    "reviewer2_support",
    "evidence_url",
    "evidence_excerpt",
    "evidence_published_at",
    "historical_snapshot_url",
    "historical_content_verified",
    "source_independence_verified",
    "reviewer1_evidence_checked",
    "reviewer2_evidence_checked",
    "notes",
]


def parse_time(value):
    value = str(value or "").strip()

    if not value:
        return None

    try:
        value = value.replace("Z", "+00:00")
        dt = datetime.fromisoformat(value)

        if dt.tzinfo is None:
            return None

        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def read_csv(path):
    if not path.exists():
        return []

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
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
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


def yes(value):
    return str(value).strip().upper() == "YES"


def heuristic(text, cfg):
    """
    Candidate preannotation only.
    Not a ground-truth claim role.
    """

    lower = text.lower()
    hits = sum(
        keyword in lower
        for keyword in cfg["keywords"]
    )

    denial = bool(re.search(
        r"\b(?:not true|isn't true|"
        r"false|fake|hoax|"
        r"not by|is not by|"
        r"actually by|no proof|"
        r"never converted|"
        r"not a muslim|"
        r"not banksy)\b",
        lower
    ))

    quote = bool(re.search(
        r'\brt\s+@\w+|'
        r'\bvia\s+@\w+|'
        r'["“]\s*@\w+\s*:',
        lower
    ))

    if denial:
        return "DENIAL_CANDIDATE", 90

    if quote and hits >= 1:
        return "QUOTATION_CANDIDATE", 80

    if hits >= 2:
        return "CLAIM_MENTION_CANDIDATE", 70

    if hits >= 1:
        return "TOPIC_RELATED", 40

    return "LOW_RELEVANCE", 10


def get_dossiers():
    if not INPUT.exists():
        raise RuntimeError(
            "Missing Step130 top_case_dossiers.json"
        )

    data = json.loads(
        INPUT.read_text(encoding="utf-8")
    )

    lookup = {
        str(d["thread_id"]): d
        for d in data
    }

    missing = set(CASES) - set(lookup)

    if missing:
        raise RuntimeError(
            "Missing selected thread: "
            + ", ".join(sorted(missing))
        )

    return lookup


def prepare():
    dossiers = get_dossiers()

    path = OUT / "node_review.csv"

    previous = {
        (r["thread_id"], r["tweet_id"]): r
        for r in read_csv(path)
    }

    rows = []
    edges = []
    leads = []
    summaries = []

    for tid, cfg in CASES.items():
        dossier = dossiers[tid]

        nodes = sorted(
            dossier["nodes"],
            key=lambda n: (
                n["created_at"],
                n["tweet_id"],
            )
        )

        node_ids = {
            n["tweet_id"]
            for n in nodes
        }

        for node in nodes:
            role, score = heuristic(
                node["text"], cfg
            )

            old = previous.get(
                (tid, node["tweet_id"]), {}
            )

            record = {
                "case_id": cfg["case_id"],
                "thread_id": tid,
                "event": dossier["event"],
                "claim_id": cfg["claim_id"],
                "claim_statement": cfg["statement"],
                "tweet_id": node["tweet_id"],
                "parent_id": node["parent_id"],
                "depth": node["depth"],
                "is_root": int(node["is_root"]),
                "created_at": node["created_at"],
                "text": node["text"],
                "heuristic_role": role,
                "review_priority": score,
            }

            for field in FIELDS:
                if field not in record:
                    record[field] = old.get(
                        field, ""
                    )

            rows.append(record)

        for edge in dossier["reply_edges"]:
            p = edge["parent"]
            c = edge["child"]

            if p not in node_ids or c not in node_ids:
                raise RuntimeError(
                    "Missing real edge endpoint"
                )

            edges.append({
                "case_id": cfg["case_id"],
                "thread_id": tid,
                "parent_id": p,
                "child_id": c,
                "relation": "REPLY_TO",
                "observed": 1,
                "claim_transmission_gold": "UNKNOWN",
            })

        for source in cfg["evidence_leads"]:
            leads.append({
                "case_id": cfg["case_id"],
                "claim_id": cfg["claim_id"],
                "publisher": source["publisher"],
                "url": source["url"],
                "reported_publication_date": (
                    source["reported_date"]
                ),
                "verified_publication_date": "",
                "historical_snapshot_url": "",
                "historical_snapshot_timestamp": "",
                "exact_relevant_excerpt": "",
                "source_claim_position": "UNKNOWN",
                "historical_content_verified": "NO",
                "independent_from_social_claim": (
                    "UNKNOWN"
                ),
                "reviewer1": "",
                "reviewer2": "",
                "notes": "",
            })

        summaries.append({
            "case_id": cfg["case_id"],
            "claim_id": cfg["claim_id"],
            "real_nodes": len(nodes),
            "real_reply_edges": len(
                dossier["reply_edges"]
            ),
            "root_text": dossier["root_text"],
            "unverified_evidence_leads": len(
                cfg["evidence_leads"]
            ),
            "certified_origin_gold": 0,
        })

    write_csv(
        path,
        rows,
        FIELDS,
    )

    write_csv(
        OUT / "real_reply_edges.csv",
        edges,
        [
            "case_id", "thread_id",
            "parent_id", "child_id",
            "relation", "observed",
            "claim_transmission_gold",
        ],
    )

    write_csv(
        OUT / "historical_evidence_review.csv",
        leads,
        list(leads[0]),
    )

    write_json(
        OUT / "prepare_summary.json",
        summaries,
    )

    print("=" * 75)
    print("STEP 131 — REAL ORIGIN REVIEW")
    print("=" * 75)

    for s in summaries:
        for k, v in s.items():
            print(f"{k}: {v}")
        print("-" * 75)

    print("REVIEW ROWS:", len(rows))
    print("REAL EDGES:", len(edges))

    print()
    print("PRIORITY NODE CANDIDATES")

    for row in sorted(
        rows,
        key=lambda r: (
            -int(r["review_priority"]),
            r["case_id"],
            r["created_at"],
        ),
    )[:20]:
        print()
        print(
            row["case_id"],
            row["tweet_id"],
            row["heuristic_role"],
        )
        print(row["text"][:320])

    print()
    print("[DONE] REVIEW MATERIAL READY")


def consensus(row, suffix, allowed):
    r1 = row["reviewer1"].strip()
    r2 = row["reviewer2"].strip()

    a = row["reviewer1_" + suffix].strip().upper()
    b = row["reviewer2_" + suffix].strip().upper()

    if (
        not r1 or not r2
        or r1 == r2
        or a != b
        or a not in allowed
    ):
        return "UNKNOWN"

    return a


def evidence_ready(row):
    """
    Mechanical review completeness only.
    Not automatic verification of source truth.
    """

    if not (
        yes(row["historical_content_verified"])
        and yes(row["source_independence_verified"])
        and yes(row["reviewer1_evidence_checked"])
        and yes(row["reviewer2_evidence_checked"])
    ):
        return False

    if not (
        row["evidence_url"].startswith(
            ("https://", "http://")
        )
        and row["evidence_excerpt"].strip()
        and row["historical_snapshot_url"].startswith(
            ("https://", "http://")
        )
    ):
        return False

    published = parse_time(
        row["evidence_published_at"]
    )

    posted = parse_time(
        row["created_at"]
    )

    return bool(
        published and posted and published <= posted
    )


def finalize():
    rows = read_csv(
        OUT / "node_review.csv"
    )

    by_case = defaultdict(list)

    for row in rows:
        by_case[row["case_id"]].append(row)

    decisions = []
    gold = []

    for case_id, group in by_case.items():
        group.sort(
            key=lambda r: (
                r["created_at"],
                r["tweet_id"],
            )
        )

        roles = {
            r["tweet_id"]: consensus(
                r, "role", LABELS
            )
            for r in group
        }

        supports = {
            r["tweet_id"]: consensus(
                r, "support", SUPPORT
            )
            for r in group
        }

        reasons = []

        if any(
            parse_time(r["created_at"]) is None
            for r in group
        ):
            reasons.append("INVALID_TIME")

        candidates = [
            r for r in group
            if (
                roles[r["tweet_id"]] == "ASSERTS"
                and supports[r["tweet_id"]]
                in {
                    "UNSUPPORTED_AT_TIME",
                    "CONTRADICTED_AT_TIME",
                }
                and evidence_ready(r)
            )
        ]

        selected = None

        if not candidates:
            reasons.append(
                "NO_EVIDENCE_VERIFIED_UNSUPPORTED_ASSERTION"
            )

        else:
            candidates.sort(
                key=lambda r: (
                    r["created_at"],
                    r["tweet_id"],
                )
            )

            earliest = candidates[0]
            t0 = parse_time(
                earliest["created_at"]
            )

            preceding = [
                r for r in group
                if parse_time(r["created_at"])
                and parse_time(r["created_at"]) <= t0
            ]

            if any(
                roles[r["tweet_id"]] == "UNKNOWN"
                for r in preceding
            ):
                reasons.append(
                    "EARLIER_NODES_NOT_REVIEWED"
                )

            elif any(
                (
                    r["tweet_id"]
                    != earliest["tweet_id"]
                    and roles[r["tweet_id"]]
                    in {"ASSERTS", "REPEATS"}
                    and supports[r["tweet_id"]]
                    in {
                        "UNSUPPORTED_AT_TIME",
                        "CONTRADICTED_AT_TIME",
                    }
                )
                for r in preceding
            ):
                reasons.append(
                    "EARLIER_UNSUPPORTED_MENTION"
                )

            elif sum(
                roles[r["tweet_id"]] == "ASSERTS"
                and parse_time(r["created_at"]) == t0
                for r in preceding
            ) > 1:
                reasons.append(
                    "TIED_FIRST_ASSERTIONS"
                )

            else:
                selected = earliest

        decision = {
            "case_id": case_id,
            "claim_id": group[0]["claim_id"],
            "origin_tweet_id": (
                selected["tweet_id"]
                if selected else ""
            ),
            "status": (
                "REVIEWER_ATTESTED"
                if selected else "UNKNOWN"
            ),
            "reasons": (
                "|".join(reasons)
                if reasons else "NONE"
            ),
        }

        decisions.append(decision)

        if selected:
            gold.append({
                "case_id": case_id,
                "claim_id": selected["claim_id"],
                "origin_tweet_id": selected["tweet_id"],
                "origin_is_root": selected["is_root"],
                "gold_scope": (
                    "FIRST_WITHIN_OBSERVED_THREAD"
                ),
                "certification": (
                    "REVIEWER_ATTESTED_NOT_INDEPENDENTLY_VERIFIED"
                ),
            })

    write_csv(
        OUT / "origin_decisions.csv",
        decisions,
        [
            "case_id", "claim_id",
            "origin_tweet_id",
            "status", "reasons",
        ],
    )

    write_csv(
        OUT / "origin_gold_candidates.csv",
        gold,
        [
            "case_id", "claim_id",
            "origin_tweet_id",
            "origin_is_root",
            "gold_scope", "certification",
        ],
    )

    print("=" * 75)
    print("STEP 131 — GOLD READINESS")
    print("=" * 75)

    for row in decisions:
        print(row)

    print()
    print("REVIEWER-ATTESTED CANDIDATES:", len(gold))
    print("INDEPENDENTLY VERIFIED GOLD: NOT ESTABLISHED")
    print("[DONE]")


LABELS = {
    "ASSERTS",
    "REPEATS",
    "QUOTES_ONLY",
    "DENIES",
    "QUESTIONS",
    "OTHER",
    "UNKNOWN",
}

SUPPORT = {
    "SUPPORTED_AT_TIME",
    "UNSUPPORTED_AT_TIME",
    "CONTRADICTED_AT_TIME",
    "NOT_APPLICABLE",
    "UNKNOWN",
}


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
