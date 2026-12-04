#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 129 — REAL TEXTUAL PROVENANCE AUDIT

Checks whether child tweets explicitly reuse
the source tweet's target claim.

Outputs:
  quote_edge_audit.csv
  claim_provenance_candidates.csv
  summary.json

Does not infer:
  - unsupported factual truth
  - global first origin
  - verified external-source dependency

Python standard library only.
"""

import csv
import json
import re
import html
from pathlib import Path
from datetime import datetime, timezone
from difflib import SequenceMatcher


ROOT = Path("outputs/mug_gnn_real")
SRC = ROOT / "step128"
OUT = ROOT / "step129"
OUT.mkdir(parents=True, exist_ok=True)

THREAD = "544309275141885952"

PHRASES = [
    "approximately 50 hostages",
    "50 hostages may be held captive",
]

def read_csv(path):
    with path.open(
        newline="",
        encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        w = csv.DictWriter(
            f, fieldnames=fields,
            extrasaction="ignore"
        )
        w.writeheader()
        w.writerows(rows)


def normalize(text):
    text = html.unescape(str(text or ""))
    text = text.lower()

    text = re.sub(
        r"https?://\S+", " ",
        text
    )

    text = re.sub(
        r"@\w+", " ",
        text
    )

    text = re.sub(
        r"[^a-z0-9 ]+", " ",
        text
    )

    return " ".join(text.split())


def contains_core_phrase(text):
    value = normalize(text)

    return any(
        normalize(phrase) in value
        for phrase in PHRASES
    )


def attributable_quote(text):
    return bool(
        re.search(
            r'(?:\bRT\s*@RT_com\b|'
            r'\bVia\s*["\']?\s*@RT_com\b|'
            r'["“]\s*@RT_com\s*:)',
            html.unescape(text),
            re.I
        )
    )


def parse_time(value):
    try:
        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        ).astimezone(timezone.utc)
    except (ValueError, AttributeError):
        return None


def main():
    nodes = read_csv(
        SRC / "node_claim_audit.csv"
    )
    edges = read_csv(
        SRC / "provenance_edges.csv"
    )

    by_id = {
        r["tweet_id"]: r
        for r in nodes
    }

    root = by_id[THREAD]

    if not contains_core_phrase(root["text"]):
        raise RuntimeError(
            "Root does not contain expected claim"
        )

    root_time = parse_time(
        root["created_at"]
    )

    if root_time is None:
        raise RuntimeError(
            "Root timestamp unavailable"
        )

    records = []
    candidates = []

    for edge in edges:
        parent = by_id[edge["parent_id"]]
        child = by_id[edge["child_id"]]

        pt = parse_time(parent["created_at"])
        ct = parse_time(child["created_at"])

        if pt is None or ct is None:
            raise RuntimeError(
                "Missing tweet timestamp"
            )

        if pt > ct:
            raise RuntimeError(
                "Reply precedes parent"
            )

        child_text = child["text"]

        direct_quote = attributable_quote(
            child_text
        )

        core_match = contains_core_phrase(
            child_text
        )

        # Similarity is supporting diagnostics,
        # not sufficient to verify a dependency.
        similarity = SequenceMatcher(
            None,
            normalize(root["text"]),
            normalize(child_text),
        ).ratio()

        # Strict text-level attribution:
        # explicit source attribution plus
        # repeated distinctive claim phrase.
        textual_reuse = (
            direct_quote
            and core_match
        )

        row = {
            "thread_id": THREAD,
            "parent_id": edge["parent_id"],
            "child_id": edge["child_id"],
            "parent_timestamp": (
                parent["created_at"]
            ),
            "child_timestamp": (
                child["created_at"]
            ),
            "reply_edge_observed": 1,
            "mentions_original_source": int(
                direct_quote
            ),
            "reuses_core_claim_phrase": int(
                core_match
            ),
            "root_text_similarity": round(
                similarity, 4
            ),
            "explicit_text_reuse_verified": int(
                textual_reuse
            ),
            "claim_dependency_adjudicated": 0,
            "external_source_content_verified": 0,
            "unsupported_origin_gold": 0,
            "parent_text": parent["text"],
            "child_text": child_text,
        }

        records.append(row)

        if textual_reuse:
            candidates.append({
                "source_tweet_id": THREAD,
                "target_tweet_id": (
                    child["tweet_id"]
                ),
                "relation": (
                    "EXPLICIT_TEXT_REUSE"
                ),
                "evidence": (
                    child_text[:500]
                ),
                "observed_reply_parent": (
                    edge["parent_id"]
                ),
                "direct_reply_to_root": int(
                    edge["parent_id"] == THREAD
                ),
                "textual_reuse_verified": 1,
                "claim_transmission_verified": 0,
                "unsupported_claim_gold": (
                    "UNKNOWN"
                ),
            })

    write_csv(
        OUT / "quote_edge_audit.csv",
        records,
        list(records[0])
    )

    write_csv(
        OUT / "claim_provenance_candidates.csv",
        candidates,
        [
            "source_tweet_id",
            "target_tweet_id",
            "relation",
            "evidence",
            "observed_reply_parent",
            "direct_reply_to_root",
            "textual_reuse_verified",
            "claim_transmission_verified",
            "unsupported_claim_gold",
        ]
    )

    summary = {
        "case_id": THREAD,
        "real_reply_edges": len(edges),
        "attributable_text_reuse_edges": len(
            candidates
        ),
        "text_reuse_targets": [
            r["target_tweet_id"]
            for r in candidates
        ],
        "claim_dependency_adjudicated": 0,
        "historical_claim_support_verified": False,
        "unsupported_origin_gold": 0,
        "global_first_origin_gold": 0,
        "interpretation": (
            "Explicit source-attributed textual reuse "
            "is observable, but this is not proof "
            "that the reused claim was unsupported "
            "or that the source tweet was its "
            "first origin."
        ),
    }

    (
        OUT / "summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("=" * 80)
    print("STEP 129 — REAL CLAIM TEXT REUSE")
    print("=" * 80)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print()
    print("VERIFIED TEXTUAL REUSE CANDIDATES")

    for row in candidates:
        print()
        print(
            "SOURCE:",
            row["source_tweet_id"]
        )
        print(
            "TARGET:",
            row["target_tweet_id"]
        )
        print(
            "DIRECT REPLY:",
            row["direct_reply_to_root"]
        )
        print(
            "TEXT:",
            row["evidence"]
        )

    print()
    print("[DONE] STEP 129 COMPLETE")


if __name__ == "__main__":
    main()
