#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 139 — HISTORICAL CLAIM GOLD CASE GATE

1. Search an exact fact-checkable Ferguson claim:
   surveillance footage dated June 9 instead of Aug 9.

2. Check whether the original cited tweets occur
   in the observed PHEME reply graphs.

3. If no usable non-root graph candidate exists,
   switch to other factual non-root candidates.

All results remain candidates, not Gold.

Inputs:
  step123_125/real_nodes.csv
  step123_125/real_reply_edges.csv
  step130/top_case_dossiers.json
  step135/ranked_nonroot_claim_candidates.csv

No synthetic nodes, invented reply edges,
or automatic unsupported-origin labels.
"""

import csv
import json
import re
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

BASE = Path("outputs/mug_gnn_real")
OUT = BASE / "step139"
OUT.mkdir(parents=True, exist_ok=True)

TARGET_IDS = {
    "500302812459589632": "JUNE_9_SOURCE_1",
    "500306132670627842": "JUNE_9_SOURCE_2",
    "500318109241450496": "JUNE_9_SOURCE_3",
}

F4_PATTERNS = [
    r"\bjune\b",
    r"\bjun\b",
    r"\b06/09\b",
    r"\b6/9/2014\b",
    r"\b6[-/]9\b",
    r"\bmonths?\s+old\b",
    r"\bdate\s*stamp\b",
    r"\btimestamp\b",
]

F4_CONTEXT = re.compile(
    r"robbery|surveillance|footage|"
    r"video|photo|picture|ferguson|"
    r"brown|camera|june|date",
    re.I,
)

FALLBACK_PATTERNS = {
    "VIDEO_OR_DOCUMENT": (
        r"fake\s+(?:video|photo|pics|report)|"
        r"fabricated|forged|doctored|"
        r"surveillance|dispatch|911"
    ),
    "SPECIFIC_EVENT_CLAIM": (
        r"gunman|gunmen|suspect|hostage|"
        r"neutralized|evacuated|"
        r"arrested|shot|killed|"
        r"converted"
    ),
    "NUMBER_OR_DATE": (
        r"\b\d{1,4}\b|"
        r"\b(?:january|february|march|"
        r"april|may|june|july|august|"
        r"september|october|november|"
        r"december)\b"
    ),
}

FALSE_POSITIVE = re.compile(
    r"^(?:why|how|what|who|when|where)\b|"
    r"\b(?:i wish|i hope|"
    r"what if|if only)\b",
    re.I,
)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )
        w.writeheader()
        w.writerows(rows)


def snowflake_time(tweet_id):
    value = int(tweet_id)
    ms = (value >> 22) + 1288834974657
    return datetime.fromtimestamp(
        ms / 1000, timezone.utc
    ).isoformat()


def main():
    nodes = read_csv(
        BASE / "step123_125/real_nodes.csv"
    )
    edges = read_csv(
        BASE / "step123_125/real_reply_edges.csv"
    )

    node_lookup = {}
    parent_lookup = {}

    for n in nodes:
        key = (
            str(n["thread_id"]),
            str(n["tweet_id"]),
        )
        node_lookup[key] = {
            "event": n.get("event", ""),
            "text": n.get("text", ""),
            "created_at": n.get("created_at", ""),
        }

    for e in edges:
        parent_lookup[
            (
                str(e["thread_id"]),
                str(e["child_id"]),
            )
        ] = str(e["parent_id"])

    dossier_path = (
        BASE / "step130/top_case_dossiers.json"
    )

    if dossier_path.exists():
        dossiers = json.loads(
            dossier_path.read_text(
                encoding="utf-8"
            )
        )

        for d in dossiers:
            tid = str(d["thread_id"])

            for n in d["nodes"]:
                key = (
                    tid, str(n["tweet_id"])
                )

                node_lookup[key] = {
                    "event": d.get("event", ""),
                    "text": n.get("text", ""),
                    "created_at": n.get(
                        "created_at", ""
                    ),
                }

            for e in d["reply_edges"]:
                parent_lookup[
                    (
                        tid, str(e["child"])
                    )
                ] = str(e["parent"])

    f4_rows = []
    exact_ids = []

    for (tid, nid), node in node_lookup.items():
        text = node["text"]

        if nid in TARGET_IDS:
            exact_ids.append({
                "thread_id": tid,
                "tweet_id": nid,
                "label": TARGET_IDS[nid],
                "is_nonroot": int(
                    (tid, nid) in parent_lookup
                ),
                "time": node["created_at"],
                "text": text,
            })

        matches = [
            p for p in F4_PATTERNS
            if re.search(p, text, re.I)
        ]

        if not matches:
            continue

        if not F4_CONTEXT.search(text):
            continue

        f4_rows.append({
            "thread_id": tid,
            "event": node["event"],
            "tweet_id": nid,
            "parent_id": parent_lookup.get(
                (tid, nid), ""
            ),
            "is_nonroot": int(
                (tid, nid) in parent_lookup
            ),
            "time": node["created_at"],
            "matches": "|".join(matches),
            "text": text,
            "same_F4_claim_gold": "UNKNOWN",
            "unsupported_at_time": "UNKNOWN",
        })

    f4_rows.sort(
        key=lambda r: (
            r["time"], r["tweet_id"]
        )
    )

    write_csv(
        OUT / "f4_graph_mentions.csv",
        f4_rows,
        [
            "thread_id", "event",
            "tweet_id", "parent_id",
            "is_nonroot", "time",
            "matches", "text",
            "same_F4_claim_gold",
            "unsupported_at_time",
        ],
    )

    write_csv(
        OUT / "original_source_ids_in_graph.csv",
        exact_ids,
        [
            "thread_id", "tweet_id",
            "label", "is_nonroot",
            "time", "text",
        ],
    )

    # Fallback uses existing non-root candidate pool.
    candidates = read_csv(
        BASE /
        "step135/ranked_nonroot_claim_candidates.csv"
    )

    fallback = []

    for row in candidates:
        txt = row["claim_fragment"]

        categories = [
            name
            for name, pattern in FALLBACK_PATTERNS.items()
            if re.search(pattern, txt, re.I)
        ]

        if not categories:
            continue

        if FALSE_POSITIVE.search(
            txt.strip()
        ):
            continue

        if row.get("question_signal") == "1":
            continue

        if row.get("quote_signal") == "1":
            continue

        if row.get("challenge_signal") == "1":
            continue

        score = (
            float(row["selection_score"])
            + (
                25 if "VIDEO_OR_DOCUMENT"
                in categories else 0
            )
            + (
                12 if "SPECIFIC_EVENT_CLAIM"
                in categories else 0
            )
            + (
                5 if "NUMBER_OR_DATE"
                in categories else 0
            )
        )

        fallback.append({
            "rank": 0,
            "event": row["event"],
            "thread_id": row["thread_id"],
            "tweet_id": row["tweet_id"],
            "parent_id": row["parent_id"],
            "depth": row["depth"],
            "tweet_time": row["tweet_time"],
            "score": round(score, 2),
            "category": "|".join(categories),
            "claim_fragment": txt,
            "full_tweet": row["full_tweet"],
            "parent_text": row["parent_text"],
            "historical_evidence": "UNREVIEWED",
            "first_in_observed_thread": "UNKNOWN",
            "unsupported_origin_gold": "UNKNOWN",
        })

    fallback.sort(
        key=lambda r: (
            -r["score"],
            r["thread_id"],
            r["tweet_id"],
        )
    )

    # Prefer different threads; avoid repeatedly
    # selecting the same conversation.
    selected = []
    thread_counts = defaultdict(int)
    seen = set()

    for row in fallback:
        key = (
            row["thread_id"], row["tweet_id"]
        )

        if key in seen:
            continue

        if thread_counts[
            row["thread_id"]
        ] >= 2:
            continue

        row["rank"] = len(selected) + 1
        selected.append(row)
        seen.add(key)

        thread_counts[
            row["thread_id"]
        ] += 1

        if len(selected) >= 20:
            break

    fallback_fields = [
        "rank", "event", "thread_id",
        "tweet_id", "parent_id",
        "depth", "tweet_time",
        "score", "category",
        "claim_fragment",
        "full_tweet", "parent_text",
        "historical_evidence",
        "first_in_observed_thread",
        "unsupported_origin_gold",
    ]

    write_csv(
        OUT / "fallback_review_queue.csv",
        selected,
        fallback_fields,
    )

    summary = {
        "local_graph_nodes": len(node_lookup),
        "F4_original_tweets_found_in_graph": len(
            exact_ids
        ),
        "F4_keyword_mentions": len(f4_rows),
        "F4_nonroot_mentions": sum(
            r["is_nonroot"]
            for r in f4_rows
        ),
        "fallback_candidates": len(
            selected
        ),
        "verified_gold": 0,
        "warning": (
            "Keyword matches and historical reports "
            "do not establish first unsupported origin."
        ),
    }

    (
        OUT / "summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 76)
    print("STEP 139 — GOLD CASE GATE")
    print("=" * 76)

    for k, v in summary.items():
        print(f"{k}: {v}")

    print("\nHISTORICAL F4 SOURCE TWEETS")
    for tid, label in TARGET_IDS.items():
        print(
            label, tid,
            snowflake_time(tid)
        )

    print("\nEXACT SOURCE TWEETS IN GRAPH")
    for r in exact_ids:
        print(r)

    print("\nF4 GRAPH MENTIONS")
    for r in f4_rows[:20]:
        print("\n", r["tweet_id"])
        print("THREAD:", r["thread_id"])
        print("NONROOT:", r["is_nonroot"])
        print("TEXT:", r["text"][:350])

    print("\nFALLBACK — TOP 12")
    for r in selected[:12]:
        print("\n" + "-" * 70)
        print(
            "RANK:", r["rank"],
            "EVENT:", r["event"]
        )
        print(
            "THREAD:", r["thread_id"],
            "TWEET:", r["tweet_id"],
            "DEPTH:", r["depth"]
        )
        print("CLAIM:", r["claim_fragment"])
        print("PARENT:", r["parent_text"][:220])

    print()
    print("[DONE] No Gold automatically assigned.")


if __name__ == "__main__":
    main()
