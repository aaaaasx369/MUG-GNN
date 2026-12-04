#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 128 — SYDNEY CLAIM PROVENANCE AUDIT

Inputs:
  Step123-125 real_nodes.csv
  Step123-125 real_reply_edges.csv
  Step127 claim_alignment.csv
  PHEME original source/reaction tweet JSON

Outputs:
  node_claim_audit.csv
  provenance_edges.csv
  original_url_evidence.csv
  review_priority.csv
  summary.json

No synthetic edges.
No automatic factual Gold.
No conversion of replies into transmission.
No classification of uncertainty as falsehood.
"""

import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path("outputs/mug_gnn_real")
SRC = ROOT / "step123_125"
OUT = ROOT / "step128"
OUT.mkdir(parents=True, exist_ok=True)

THREAD = "544309275141885952"
CLAIM = "SYDNEY_HOSTAGE_COUNT_APPROX_50"

ROOT_TWEET = THREAD

# Load previously implemented PHEME cache helpers.
sys.path.insert(
    0, str(Path("experiments/mug_gnn_real").resolve())
)

import step123_125_pheme_pipeline as pheme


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
            f, fieldnames=columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def normalize(text):
    text = str(text or "")
    text = text.replace("&amp;", "&")
    text = text.replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def remove_links_mentions(text):
    text = normalize(text).lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    return normalize(text)


def contains_50(text):
    return bool(
        re.search(r"\b50\b|\bfifty\b", text, re.I)
    )


def explicitly_denies_50(text):
    text = remove_links_mentions(text)
    patterns = [
        r"\bnot\s+(?:approximately\s+)?50\b",
        r"\bno\s+50\s+hostages\b",
        r"\bthere\s+(?:are|were)\s+not\s+50\b",
        r"\b(?:isn't|wasn't|aren't|weren't)\s+50\b",
        r"\bexaggerat(?:ion|ed|e)\b",
        r"\bget\s+your\s+facts\s+right\b",
        r"\bstop\s+spreading\s+speculation\b",
        r"\bcloser\s+to\s+13\b",
    ]
    return any(re.search(p, text) for p in patterns)


def contains_quote_signal(text):
    return bool(
        re.search(
            r'\bRT\s+@\w+|\bvia\s+["\']?\s*@\w+'
            r'|["“][^"”]*50\s+hostages?'
            r'|@\w+:\s*approximately\s+50',
            text,
            re.I,
        )
    )


def role_candidate(text, is_root):
    """
    Preannotation, not factual verification.
    Explicit denials take priority over counts.
    """

    cleaned = remove_links_mentions(text)

    if is_root:
        return "ROOT_REPORTED_ESTIMATE"

    if explicitly_denies_50(text):
        return "REJECTS_OR_CHALLENGES_50"

    if contains_50(cleaned):
        if contains_quote_signal(text):
            return "EXPLICIT_QUOTATION_CANDIDATE"

        if "?" in cleaned or "😂" in text:
            return "AMBIGUOUS_QUESTION_OR_SARCASM"

        return "MENTIONS_50_UNATTRIBUTED"

    if re.search(
        r"\bhostages?\b|\bcaptive\b",
        cleaned,
        re.I,
    ):
        return "RELATED_WITHOUT_50"

    return "OTHER_OR_UNRELATED"


def extract_urls(tweet):
    result = []

    entities = tweet.get("entities") or {}

    for entity in entities.get("urls", []):
        if not isinstance(entity, dict):
            continue

        result.append({
            "short_url": entity.get("url", ""),
            "expanded_url": entity.get(
                "expanded_url", ""
            ),
            "display_url": entity.get(
                "display_url", ""
            ),
            "source": "ORIGINAL_TWEET_ENTITIES",
        })

    # Extended Tweet compatibility.
    extended = tweet.get("extended_tweet") or {}
    ext_entities = extended.get("entities") or {}

    for entity in ext_entities.get("urls", []):
        if not isinstance(entity, dict):
            continue

        result.append({
            "short_url": entity.get("url", ""),
            "expanded_url": entity.get(
                "expanded_url", ""
            ),
            "display_url": entity.get(
                "display_url", ""
            ),
            "source": "EXTENDED_TWEET_ENTITIES",
        })

    return result


def load_original_tweets():
    inventory = pheme.inventory()
    thread_path = None

    for path in inventory:
        if path.endswith(
            "/" + THREAD + "/structure.json"
        ):
            thread_path = path.rsplit("/", 1)[0]
            break

    if thread_path is None:
        raise RuntimeError(
            "Thread not found in PHEME repository inventory"
        )

    tweet_paths = [
        p for p in inventory
        if p.startswith(thread_path + "/")
        and p.endswith(".json")
        and (
            "/source-tweets/" in p
            or "/source-tweet/" in p
            or "/reactions/" in p
        )
    ]

    tweets = {}
    errors = []

    for path in tweet_paths:
        try:
            tweet = pheme.get_repo_file(path)

            tid = str(
                tweet.get("id_str")
                or tweet.get("id")
                or ""
            )

            if tid:
                tweets[tid] = tweet

        except Exception as exc:
            errors.append({
                "path": path,
                "error": str(exc)[:250],
            })

    return tweets, errors


def wayback_lookup(url):
    """
    Discovery only:
    closest capture to 2014-12-15.
    A capture after the tweet cannot establish
    what the linked page said at posting time.
    """

    endpoint = (
        "https://archive.org/wayback/available?"
        + urllib.parse.urlencode({
            "url": url,
            "timestamp": "20141215",
        })
    )

    req = urllib.request.Request(
        endpoint,
        headers={
            "User-Agent": "MUG-GNN-Historical-Audit/1.0",
            "Accept": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(
            req, timeout=12
        ) as response:
            data = json.load(response)

        closest = data.get(
            "archived_snapshots", {}
        ).get("closest", {})

        return {
            "snapshot_url": closest.get("url", ""),
            "snapshot_timestamp": closest.get(
                "timestamp", ""
            ),
            "snapshot_status": closest.get(
                "status", ""
            ),
            "lookup_error": "",
        }

    except Exception as exc:
        return {
            "snapshot_url": "",
            "snapshot_timestamp": "",
            "snapshot_status": "",
            "lookup_error": str(exc)[:200],
        }


def main():
    rows = [
        r for r in read_csv(
            SRC / "real_nodes.csv"
        )
        if r["thread_id"] == THREAD
    ]

    edges = [
        r for r in read_csv(
            SRC / "real_reply_edges.csv"
        )
        if r["thread_id"] == THREAD
    ]

    if not rows or not edges:
        raise RuntimeError(
            "Missing Step123 real thread data"
        )

    nodes = {
        r["tweet_id"]: r for r in rows
    }

    original, errors = load_original_tweets()

    role_rows = []
    source_rows = []

    for row in sorted(
        rows,
        key=lambda r: (
            r["created_at"],
            r["tweet_id"],
        ),
    ):
        tid = row["tweet_id"]
        text = row["text"]

        role = role_candidate(
            text,
            row["is_root"] == "1",
        )

        role_rows.append({
            "thread_id": THREAD,
            "claim_id": CLAIM,
            "tweet_id": tid,
            "parent_id": row["parent_id"],
            "is_root": row["is_root"],
            "created_at": row["created_at"],
            "text": text,
            "role_candidate": role,
            "mentions_50": int(contains_50(text)),
            "has_quote_signal": int(
                contains_quote_signal(text)
            ),
            "pheme_support": row["support"],
            "reviewer1": "",
            "reviewer1_role": "",
            "reviewer2": "",
            "reviewer2_role": "",
            "claim_support_at_posting": "UNKNOWN",
            "historical_evidence_verified": "NO",
            "review_notes": "",
        })

        tweet = original.get(tid, {})

        for url in extract_urls(tweet):
            source_rows.append({
                "tweet_id": tid,
                "tweet_timestamp": row["created_at"],
                **url,
                "wayback_snapshot_url": "",
                "wayback_snapshot_timestamp": "",
                "historical_text_verified": "NO",
                "claim_50_present_in_source": "UNKNOWN",
                "claim_13_present_in_source": "UNKNOWN",
                "claim_dependency_verified": "NO",
                "lookup_error": "",
            })

    role_map = {
        r["tweet_id"]: r["role_candidate"]
        for r in role_rows
    }

    provenance = []

    for edge in edges:
        parent = edge["parent_id"]
        child = edge["child_id"]

        text = nodes[child]["text"]
        role = role_map[child]

        if role == "EXPLICIT_QUOTATION_CANDIDATE":
            candidate = "EXPLICIT_TEXT_QUOTATION"

        elif role == "REJECTS_OR_CHALLENGES_50":
            candidate = "CHALLENGE_NOT_PROPAGATION"

        elif role == "MENTIONS_50_UNATTRIBUTED":
            candidate = "POSSIBLE_REPETITION"

        else:
            candidate = "NOT_ESTABLISHED"

        provenance.append({
            "thread_id": THREAD,
            "claim_id": CLAIM,
            "parent_id": parent,
            "child_id": child,
            "parent_role": role_map[parent],
            "child_role": role,
            "candidate_relation": candidate,
            "reply_edge_observed": 1,
            "textual_dependency_candidate": int(
                candidate == "EXPLICIT_TEXT_QUOTATION"
            ),
            "claim_transmission_verified": 0,
            "reviewer1": "",
            "reviewer1_relation": "",
            "reviewer2": "",
            "reviewer2_relation": "",
            "direct_quote_excerpt": "",
            "notes": "",
        })

    # Check a small bounded set of expanded
    # historical URLs, prioritizing the root.
    chosen = []
    seen = set()

    for item in sorted(
        source_rows,
        key=lambda x: (
            x["tweet_id"] != ROOT_TWEET,
            x["tweet_id"],
        ),
    ):
        url = (
            item["expanded_url"]
            or item["short_url"]
        )

        if url and url not in seen:
            seen.add(url)
            chosen.append(url)

        if len(chosen) >= 5:
            break

    snapshots = {}

    for url in chosen:
        snapshots[url] = wayback_lookup(url)
        time.sleep(0.3)

    for item in source_rows:
        url = (
            item["expanded_url"]
            or item["short_url"]
        )

        match = snapshots.get(url)

        if match:
            item["wayback_snapshot_url"] = (
                match["snapshot_url"]
            )
            item["wayback_snapshot_timestamp"] = (
                match["snapshot_timestamp"]
            )
            item["lookup_error"] = match[
                "lookup_error"
            ]

    write_csv(
        OUT / "node_claim_audit.csv",
        role_rows,
        list(role_rows[0]),
    )

    write_csv(
        OUT / "provenance_edges.csv",
        provenance,
        list(provenance[0]),
    )

    url_fields = [
        "tweet_id",
        "tweet_timestamp",
        "short_url",
        "expanded_url",
        "display_url",
        "source",
        "wayback_snapshot_url",
        "wayback_snapshot_timestamp",
        "historical_text_verified",
        "claim_50_present_in_source",
        "claim_13_present_in_source",
        "claim_dependency_verified",
        "lookup_error",
    ]

    write_csv(
        OUT / "original_url_evidence.csv",
        source_rows,
        url_fields,
    )

    priority = [
        r for r in role_rows
        if r["role_candidate"] not in (
            "OTHER_OR_UNRELATED",
        )
    ]

    priority.sort(
        key=lambda r: (
            r["is_root"] != "1",
            r["created_at"],
            r["tweet_id"],
        )
    )

    write_csv(
        OUT / "review_priority.csv",
        priority,
        list(role_rows[0]),
    )

    counts = Counter(
        r["role_candidate"]
        for r in role_rows
    )

    report = {
        "case_id": THREAD,
        "claim_id": CLAIM,
        "real_nodes": len(rows),
        "real_reply_edges": len(edges),
        "original_tweet_json_recovered": len(original),
        "original_tweet_errors": len(errors),
        "url_entity_records": len(source_rows),
        "archive_urls_checked": len(snapshots),
        "role_candidate_counts": dict(counts),
        "explicit_quote_candidates": sum(
            r["candidate_relation"]
            == "EXPLICIT_TEXT_QUOTATION"
            for r in provenance
        ),
        "challenge_candidates": sum(
            r["candidate_relation"]
            == "CHALLENGE_NOT_PROPAGATION"
            for r in provenance
        ),
        "verified_historical_source_support": 0,
        "verified_claim_transmission_edges": 0,
        "verified_first_unsupported_origin_gold": 0,
        "important_limitation": (
            "A quote can establish textual reuse "
            "but not first global origin. "
            "A later archived capture is not "
            "evidence of earlier source content. "
            "Historical unsupported status "
            "requires independent adjudication."
        ),
    }

    (
        OUT / "summary.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("=" * 80)
    print("STEP 128 — REAL CLAIM PROVENANCE")
    print("=" * 80)

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nTARGET-RELATED NODES")

    for r in priority:
        print()
        print("ID:", r["tweet_id"])
        print("ROLE:", r["role_candidate"])
        print("TEXT:", r["text"][:320])

    print("\nROOT SOURCE URL EVIDENCE")

    for r in source_rows:
        if r["tweet_id"] == ROOT_TWEET:
            print(
                "SHORT:", r["short_url"],
                "\nEXPANDED:", r["expanded_url"],
                "\nWAYBACK:", r["wayback_snapshot_url"],
                "\nSNAPSHOT DATE:",
                r["wayback_snapshot_timestamp"],
                "\nERROR:", r["lookup_error"],
            )

    print("\n[DONE] STEP 128")


if __name__ == "__main__":
    main()
