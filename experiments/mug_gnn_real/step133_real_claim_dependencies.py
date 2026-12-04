#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 133 — REAL PHEME CLAIM DEPENDENCY AUDIT

Uses Step131 real tweets and reply edges.
Uses Step132 historical evidence leads.

Produces observable text reuse, conservative
role candidates, and gold readiness blockers.

No artificial graph edges.
No automated factual truth gold.
No root-only gold.
Python standard library only.
"""

import csv
import json
import re
import html
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict
from difflib import SequenceMatcher

BASE = Path("outputs/mug_gnn_real")
SRC = BASE / "step131"
PREV = BASE / "step132"
OUT = BASE / "step133"
OUT.mkdir(parents=True, exist_ok=True)

CLAIMS = {
    "P002_GERMANWINGS": {
        "claim_id": "GW_COPILOT_MUSLIM_CONVERT",
        "claim_text": (
            "The Germanwings co-pilot "
            "converted to Islam."
        ),
        "phrases": [
            "co-pilot of germanwings airbus was muslim convert",
            "was muslim convert",
            "muslim convert",
            "converted to islam",
        ],
        "denial": [
            r"\bnot true\b",
            r"\byou start these lies\b",
            r"\bno proof\b",
            r"\bnot a muslim\b",
            r"\bnever converted\b",
        ],
    },
    "P003_BANKSY": {
        "claim_id": "BANKSY_CHARLIE_ARTWORK",
        "claim_text": (
            "Banksy created the Charlie Hebdo "
            "tribute drawing."
        ),
        "phrases": [
            "not banksy",
            "not by banksy",
            "by lucille clerc",
            "actually by lucille clerc",
            "banksy",
        ],
        "denial": [
            r"\bnot banksy\b",
            r"\bnot by banksy\b",
            r"\bby lucille clerc\b",
            r"\bactually by\b",
        ],
    },
}


def read_csv(path):
    with path.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def norm(text):
    s = html.unescape(str(text or "")).lower()
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"@\w+", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def parse_time(s):
    """
    Accept both ISO 8601 and original Twitter dates.
    Return UTC-aware datetime, or None if invalid.
    """
    s = str(s or "").strip()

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

    for fmt in (
        "%a %b %d %H:%M:%S %z %Y",
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            d = datetime.strptime(s, fmt)

            if d.tzinfo is None:
                # Do not silently assume a timezone.
                return None

            return d.astimezone(timezone.utc)
        except ValueError:
            continue

    return None


def has_denial(text, cfg):
    s = norm(text)
    return any(
        re.search(pattern, s)
        for pattern in cfg["denial"]
    )


def quote_markers(text):
    return bool(re.search(
        r'\bRT\s*@\w+|'
        r'\bvia\s*["\']?\s*@\w+|'
        r'["“]\s*@\w+\s*:|'
        r'\b@\w+\s*:\s*GERMAN NEWS',
        html.unescape(text),
        re.I,
    ))


def match_phrases(text, cfg):
    s = norm(text)
    matched = []
    for phrase in cfg["phrases"]:
        if norm(phrase) in s:
            matched.append(phrase)
    return matched


def role(text, cfg, root=False):
    """
    Candidate only; never a factual label.
    Denial checked before mention.
    """
    if has_denial(text, cfg):
        return "DENIAL_OR_CORRECTION_CANDIDATE"

    matched = match_phrases(text, cfg)

    if matched:
        if quote_markers(text):
            return "ATTRIBUTED_REUSE_CANDIDATE"
        if "?" in text:
            return "QUESTION_OR_SPECULATION_CANDIDATE"
        return (
            "ROOT_ASSERTION_CANDIDATE"
            if root
            else "CLAIM_MENTION_CANDIDATE"
        )

    if "?" in text:
        return "OTHER_QUESTION_OR_UNCLEAR"

    return "OTHER_OR_UNCLEAR"


def core_shared(a, b, cfg):
    a = norm(a)
    b = norm(b)

    return [
        p for p in cfg["phrases"]
        if norm(p) in a and norm(p) in b
    ]


def token_similarity(a, b):
    a = set(norm(a).split())
    b = set(norm(b).split())
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main():
    nodes = read_csv(SRC / "node_review.csv")
    edges = read_csv(SRC / "real_reply_edges.csv")
    leads = read_csv(
        PREV / "evidence_timing_review.csv"
    )

    by_id = {
        (n["case_id"], n["tweet_id"]): n
        for n in nodes
    }

    parent = {}
    for e in edges:
        key = (e["case_id"], e["child_id"])
        if key in parent:
            raise RuntimeError(
                "Multiple parents for one child: " + str(key)
            )
        parent[key] = e["parent_id"]

    node_rows = []
    for n in nodes:
        cfg = CLAIMS[n["case_id"]]
        text = n["text"]

        node_rows.append({
            "case_id": n["case_id"],
            "claim_id": cfg["claim_id"],
            "tweet_id": n["tweet_id"],
            "parent_id": n["parent_id"],
            "is_root": n["is_root"],
            "created_at": n["created_at"],
            "text": text,
            "candidate_role": role(
                text, cfg, n["is_root"] == "1"
            ),
            "matched_phrases": json.dumps(
                match_phrases(text, cfg),
                ensure_ascii=False
            ),
            "reviewed_role": "UNKNOWN",
            "historical_claim_support": "UNKNOWN",
            "first_unsupported_gold": "UNKNOWN",
        })

    provenance = []
    for e in edges:
        case = e["case_id"]
        cfg = CLAIMS[case]
        p = by_id[(case, e["parent_id"])]
        c = by_id[(case, e["child_id"])]

        pt = parse_time(p["created_at"])
        ct = parse_time(c["created_at"])

        if pt is None or ct is None:
            raise RuntimeError(
                "UNPARSEABLE TIMESTAMP: "
                f"case={case} "
                f"parent={p['tweet_id']} "
                f"parent_raw={p['created_at']!r} "
                f"child={c['tweet_id']} "
                f"child_raw={c['created_at']!r}"
            )

        if pt > ct:
            raise RuntimeError(
                "TRUE CHRONOLOGICAL INVERSION: "
                f"case={case} "
                f"parent={p['tweet_id']} "
                f"parent_time={pt.isoformat()} "
                f"child={c['tweet_id']} "
                f"child_time={ct.isoformat()}"
            )

        shared = core_shared(
            p["text"], c["text"], cfg
        )
        quoted = quote_markers(c["text"])
        denied = has_denial(c["text"], cfg)

        # Text reuse (not truth or unverified
        # source-to-source transmission).
        observed_reuse = bool(
            quoted and shared
        )

        if denied:
            relation = "CHALLENGE_CANDIDATE"
        elif observed_reuse:
            relation = "EXPLICIT_TEXT_REUSE"
        elif shared:
            relation = "SHARED_CLAIM_WORDING"
        else:
            relation = "REPLY_NO_VERIFIED_REUSE"

        provenance.append({
            "case_id": case,
            "parent_id": p["tweet_id"],
            "child_id": c["tweet_id"],
            "parent_time": p["created_at"],
            "child_time": c["created_at"],
            "reply_edge_observed": 1,
            "parent_text": p["text"],
            "child_text": c["text"],
            "child_has_quote_marker": int(quoted),
            "shared_distinctive_phrase": (
                "|".join(shared)
            ),
            "shared_text_similarity": round(
                token_similarity(
                    p["text"], c["text"]
                ), 4
            ),
            "dependency_candidate": relation,
            "explicit_text_reuse_observed": int(
                observed_reuse
            ),
            "independent_claim_transmission_gold": 0,
            "historical_unsupported_gold": 0,
        })

    # Review original publication time. Calendar-day
    # matches cannot prove evidence predates tweets.
    evidence_rows = []
    for lead in leads:
        case = lead["case_id"]
        roots = [
            n for n in nodes
            if n["case_id"] == case
            and n["is_root"] == "1"
        ]
        if len(roots) != 1:
            raise RuntimeError(
                "Expected exactly one root"
            )
        rt = parse_time(
            roots[0]["created_at"]
        )

        reported = lead["reported_date"]

        if reported > rt.date().isoformat():
            timing = "LATER_CALENDAR_DAY"
        elif reported == rt.date().isoformat():
            timing = "EXACT_PUBLICATION_TIME_REQUIRED"
        else:
            timing = "EARLIER_DATE_CONTENT_UNVERIFIED"

        evidence_rows.append({
            "case_id": case,
            "publisher": lead["publisher"],
            "url": lead["url"],
            "root_posted_utc": roots[0]["created_at"],
            "reported_article_date": reported,
            "preliminary_timing": timing,
            "verified_article_timestamp_utc": "",
            "archive_capture_timestamp_utc": "",
            "archive_capture_url": "",
            "claim_relevant_historical_excerpt": "",
            "historical_source_content_verified": "NO",
            "independent_source_verified": "NO",
            "usable_at_root_post_time": "UNKNOWN",
        })

    write_csv(
        OUT / "claim_node_candidates.csv",
        node_rows,
        list(node_rows[0])
    )
    write_csv(
        OUT / "textual_provenance.csv",
        provenance,
        list(provenance[0])
    )
    write_csv(
        OUT / "historical_evidence_gate.csv",
        evidence_rows,
        list(evidence_rows[0])
    )

    summary = {}

    for case in CLAIMS:
        nr = [
            r for r in node_rows
            if r["case_id"] == case
        ]
        er = [
            r for r in provenance
            if r["case_id"] == case
        ]

        counts = Counter(
            r["dependency_candidate"]
            for r in er
        )

        summary[case] = {
            "real_nodes": len(nr),
            "real_reply_edges": len(er),
            "dependency_candidates": dict(counts),
            "observable_text_reuse_edges": sum(
                r["explicit_text_reuse_observed"]
                for r in er
            ),
            "reviewed_node_claim_labels": 0,
            "verified_contemporaneous_evidence": 0,
            "first_unsupported_origin_gold": 0,
            "no_observed_origin_gold": 0,
            "gold_blockers": [
                "Node-level claim status unreviewed",
                "Historical evidence content not verified",
                "Source independence and temporal eligibility unreviewed",
                "Full thread first-origin certification absent",
            ],
        }

    (
        OUT / "gold_readiness.json"
    ).write_text(
        json.dumps(
            summary, ensure_ascii=False, indent=2
        ),
        encoding="utf-8"
    )

    print("=" * 72)
    print("STEP 133 — REAL CLAIM DEPENDENCY AUDIT")
    print("=" * 72)

    for case, info in summary.items():
        print("\nCASE:", case)
        for key, value in info.items():
            print(f"{key}: {value}")

        print("\nTEXT REUSE / CHALLENGE CANDIDATES")
        for e in provenance:
            if (
                e["case_id"] == case
                and e["dependency_candidate"]
                in {
                    "EXPLICIT_TEXT_REUSE",
                    "CHALLENGE_CANDIDATE"
                }
            ):
                print(
                    e["parent_id"],
                    "->", e["child_id"],
                    e["dependency_candidate"]
                )
                print(
                    "  ",
                    e["child_text"][:220]
                )

    print("\n[DONE] Gold remains UNKNOWN until reviewed.")


if __name__ == "__main__":
    main()
