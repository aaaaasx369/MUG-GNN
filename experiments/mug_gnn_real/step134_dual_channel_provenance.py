#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 134 — DUAL-CHANNEL REAL PROVENANCE

A. Textual reuse:
   Real reply edges + exact shared contiguous wording
   + explicit source attribution.

B. Claim stance:
   Assertion, correction, denial, challenge, etc.
   Separate from textual reuse.

Input:
  Step131/node_review.csv
  Step131/real_reply_edges.csv

Output:
  node_dual_channel.csv
  edge_dual_channel.csv
  confirmed_text_reuse_candidates.csv
  summary.json

No synthetic graph.
No automatic misinformation Gold.
No automatic unsupported-origin Gold.
No automatic source-to-source causal inference.

Python standard library only.
"""

import csv
import json
import re
import html
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path


BASE = Path("outputs/mug_gnn_real")

SRC = BASE / "step131"
OUT = BASE / "step134"

OUT.mkdir(parents=True, exist_ok=True)

CASE_CONFIG = {
    "P002_GERMANWINGS": {
        "claim_id": "GW_COPILOT_MUSLIM_CONVERT",
        "claim_text": (
            "The Germanwings co-pilot converted to Islam."
        ),
    },
    "P003_BANKSY": {
        "claim_id": "BANKSY_CHARLIE_ARTWORK",
        "claim_text": (
            "Banksy created the Charlie Hebdo tribute."
        ),
    },
}


def read_csv(path):
    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_time(value):
    value = str(value or "").strip()

    try:
        dt = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
        if dt.tzinfo is not None:
            return dt.astimezone(timezone.utc)
    except ValueError:
        pass

    try:
        return datetime.strptime(
            value,
            "%a %b %d %H:%M:%S %z %Y",
        ).astimezone(timezone.utc)
    except ValueError:
        return None


def normalized_tokens(text):
    """
    Remove URLs and @mentions for content comparison,
    but keep original text separately for attribution.
    """
    text = html.unescape(
        str(text or "")
    ).lower()

    text = re.sub(
        r"https?://\S+",
        " ",
        text,
    )

    text = re.sub(
        r"@\w+",
        " ",
        text,
    )

    return re.findall(
        r"[a-z0-9]+",
        text,
    )


def normalize(text):
    return " ".join(
        normalized_tokens(text)
    )


def longest_common_span(parent, child):
    a = normalized_tokens(parent)
    b = normalized_tokens(child)

    if not a or not b:
        return "", 0, 0.0

    matcher = SequenceMatcher(
        None,
        a,
        b,
        autojunk=False,
    )

    match = matcher.find_longest_match(
        0, len(a), 0, len(b)
    )

    shared = a[
        match.a:match.a + match.size
    ]

    ratio = match.size / max(
        1,
        min(len(a), len(b))
    )

    return (
        " ".join(shared),
        match.size,
        ratio,
    )


def has_attribution(text):
    """
    Recognize:
      RT @user:
      Via @user:
      Wow @user:
      "@user: ..."
      @user: <claim>

    A mention alone is not attribution.
    """
    text = html.unescape(
        str(text or "")
    )

    patterns = [
        r"\bRT\s+@\w+\s*:?",
        r"\bvia\s+[\"“']?\s*@\w+\s*:?",
        r"@\w+\s*:\s*",
    ]

    return any(
        re.search(
            pattern,
            text,
            re.I
        )
        for pattern in patterns
    )


def stance_candidate(text, case_id):
    """
    Topic-specific heuristic candidates.
    Not expert adjudication, not truth Gold.
    """

    s = html.unescape(
        str(text or "")
    ).lower()

    if case_id == "P002_GERMANWINGS":
        denial = bool(
            re.search(
                r"\bnot true\b|"
                r"\bstart these lies\b|"
                r"\bno proof\b|"
                r"\bnever converted\b|"
                r"\bnot a muslim\b",
                s,
            )
        )

        mentions = bool(
            re.search(
                r"\bmuslim convert\b|"
                r"\bconverted to islam\b|"
                r"\bco-pilot.*muslim\b",
                s,
            )
        )

        if denial:
            return "CHALLENGES_CONVERSION_CANDIDATE"

        if mentions and "?" in s:
            return "ASSERTION_OR_QUESTION_AMBIGUOUS"

        if mentions:
            return "ASSERTS_OR_QUOTES_CONVERSION"

        return "OTHER_OR_UNCLEAR"

    if case_id == "P003_BANKSY":
        correction = bool(
            re.search(
                r"\bnot\s+(?:by\s+)?#?banksy\b|"
                r"\bby\s+@?lucilleclerc\b|"
                r"\bactually\s+by\b",
                s,
            )
        )

        if correction:
            if "or is it" in s or "how do you know" in s:
                return "QUOTED_CORRECTION_QUESTIONED"

            return "CORRECTS_BANKSY_ATTRIBUTION"

        if "banksy" in s and "?" in s:
            return "QUESTIONS_ATTRIBUTION"

        if "banksy" in s:
            return "MENTIONS_BANKSY_AMBIGUOUS"

        return "OTHER_OR_UNCLEAR"

    return "UNKNOWN"


def main():
    nodes = read_csv(
        SRC / "node_review.csv"
    )

    edges = read_csv(
        SRC / "real_reply_edges.csv"
    )

    lookup = {
        (
            n["case_id"],
            n["tweet_id"],
        ): n
        for n in nodes
    }

    if len(lookup) != len(nodes):
        raise RuntimeError(
            "Duplicate (case_id, tweet_id)"
        )

    node_rows = []

    for n in nodes:
        case = n["case_id"]

        node_rows.append({
            "case_id": case,
            "claim_id": CASE_CONFIG[case]["claim_id"],
            "tweet_id": n["tweet_id"],
            "parent_id": n["parent_id"],
            "is_root": n["is_root"],
            "created_at": n["created_at"],
            "text": n["text"],
            "stance_candidate": stance_candidate(
                n["text"],
                case,
            ),
            "stance_gold": "UNKNOWN",
            "historical_support_gold": "UNKNOWN",
            "first_unsupported_origin_gold": "UNKNOWN",
        })

    edge_rows = []
    reuse_rows = []

    for e in edges:
        case = e["case_id"]
        parent_id = e["parent_id"]
        child_id = e["child_id"]

        parent = lookup[(case, parent_id)]
        child = lookup[(case, child_id)]

        pt = parse_time(
            parent["created_at"]
        )

        ct = parse_time(
            child["created_at"]
        )

        if pt is None or ct is None:
            raise RuntimeError(
                "Timestamp parse failure: "
                f"{case} {parent_id}->{child_id}"
            )

        if pt > ct:
            raise RuntimeError(
                "True chronology inversion: "
                f"{case} {parent_id}->{child_id}"
            )

        shared, common_len, ratio = (
            longest_common_span(
                parent["text"],
                child["text"],
            )
        )

        attribution = has_attribution(
            child["text"]
        )

        # High-precision wording reuse threshold.
        # It verifies shared wording, not causal origin.
        substantial_reuse = (
            common_len >= 6
            and ratio >= 0.35
        )

        attributed_reuse = (
            substantial_reuse
            and attribution
        )

        parent_stance = stance_candidate(
            parent["text"],
            case,
        )

        child_stance = stance_candidate(
            child["text"],
            case,
        )

        if attributed_reuse:
            text_relation = (
                "ATTRIBUTED_TEXT_REUSE"
            )

        elif substantial_reuse:
            text_relation = (
                "SUBSTANTIAL_TEXT_REUSE"
            )

        elif common_len >= 3:
            text_relation = (
                "PARTIAL_WORDING_OVERLAP"
            )

        else:
            text_relation = (
                "NO_SUBSTANTIAL_TEXT_REUSE"
            )

        row = {
            "case_id": case,
            "claim_id": CASE_CONFIG[case]["claim_id"],
            "parent_id": parent_id,
            "child_id": child_id,
            "parent_timestamp": parent["created_at"],
            "child_timestamp": child["created_at"],
            "minutes_after_parent": round(
                (ct - pt).total_seconds() / 60,
                3,
            ),
            "reply_edge_observed": 1,
            "parent_stance_candidate": parent_stance,
            "child_stance_candidate": child_stance,
            "child_has_attribution": int(
                attribution
            ),
            "longest_common_tokens": common_len,
            "common_span_fraction": round(
                ratio, 4
            ),
            "common_text": shared,
            "text_relation": text_relation,
            "substantial_text_reuse": int(
                substantial_reuse
            ),
            "attributed_text_reuse": int(
                attributed_reuse
            ),
            "claim_dependency_gold": "UNKNOWN",
            "historical_unsupported_gold": "UNKNOWN",
            "causal_transmission_gold": "UNKNOWN",
            "parent_text": parent["text"],
            "child_text": child["text"],
        }

        edge_rows.append(row)

        if substantial_reuse:
            reuse_rows.append(row)

    edge_fields = [
        "case_id",
        "claim_id",
        "parent_id",
        "child_id",
        "parent_timestamp",
        "child_timestamp",
        "minutes_after_parent",
        "reply_edge_observed",
        "parent_stance_candidate",
        "child_stance_candidate",
        "child_has_attribution",
        "longest_common_tokens",
        "common_span_fraction",
        "common_text",
        "text_relation",
        "substantial_text_reuse",
        "attributed_text_reuse",
        "claim_dependency_gold",
        "historical_unsupported_gold",
        "causal_transmission_gold",
        "parent_text",
        "child_text",
    ]

    write_csv(
        OUT / "node_dual_channel.csv",
        node_rows,
        [
            "case_id",
            "claim_id",
            "tweet_id",
            "parent_id",
            "is_root",
            "created_at",
            "text",
            "stance_candidate",
            "stance_gold",
            "historical_support_gold",
            "first_unsupported_origin_gold",
        ],
    )

    write_csv(
        OUT / "edge_dual_channel.csv",
        edge_rows,
        edge_fields,
    )

    write_csv(
        OUT / "confirmed_text_reuse_candidates.csv",
        reuse_rows,
        edge_fields,
    )

    summary = {}

    for case in CASE_CONFIG:
        ns = [
            n for n in node_rows
            if n["case_id"] == case
        ]

        es = [
            e for e in edge_rows
            if e["case_id"] == case
        ]

        rs = [
            e for e in reuse_rows
            if e["case_id"] == case
        ]

        summary[case] = {
            "real_nodes": len(ns),
            "real_reply_edges": len(es),
            "text_relation_counts": dict(
                Counter(
                    e["text_relation"]
                    for e in es
                )
            ),
            "substantial_text_reuse_edges": len(rs),
            "attributed_text_reuse_edges": sum(
                e["attributed_text_reuse"]
                for e in rs
            ),
            "stance_candidate_counts": dict(
                Counter(
                    n["stance_candidate"]
                    for n in ns
                )
            ),
            "claim_dependency_gold": 0,
            "first_unsupported_origin_gold": 0,
            "causal_transmission_gold": 0,
        }

    (
        OUT / "summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("=" * 76)
    print("STEP 134 — DUAL-CHANNEL REAL PROVENANCE")
    print("=" * 76)

    for case, info in summary.items():
        print("\nCASE:", case)

        for key, value in info.items():
            print(f"{key}: {value}")

        print("\nSUBSTANTIAL TEXT REUSE EDGES")

        for e in reuse_rows:
            if e["case_id"] != case:
                continue

            print()
            print(
                e["parent_id"],
                "->",
                e["child_id"],
            )

            print(
                "RELATION:",
                e["text_relation"]
            )

            print(
                "CHILD STANCE:",
                e["child_stance_candidate"]
            )

            print(
                "SHARED TOKENS:",
                e["longest_common_tokens"]
            )

            print(
                "COMMON TEXT:",
                e["common_text"][:250]
            )

    print()
    print("[DONE] Step 134 completed")
    print("Origin Gold remains UNKNOWN.")


if __name__ == "__main__":
    main()
