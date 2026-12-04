#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 117 — REAL ORIGIN PILOT

Case:
  Rahim Redcar / Christine and the Queens
  Birth-year modification 1988 -> 1973 -> 1988

Uses real cached Wikipedia revisions.

Produces:
  case_metadata.json
  revision_claim_states.csv
  observed_revision_edges.csv
  external_evidence_review.csv
  gold_readiness.json

No synthetic graphs.
No generated gold labels.
No inference that Wikipedia editing equals
cross-source information propagation.

Python standard library only.
"""

import argparse
import csv
import gzip
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path


ROOT = Path("outputs/mug_gnn_real")
OUT = ROOT / "step117"

CHAINS = (
    ROOT / "step99c/revision_chains.jsonl"
)

CACHE = ROOT / "step110/revision_cache"

TARGET_REVISIONS = {
    "906862816",
    "906864138",
}

API = "https://en.wikipedia.org/w/api.php"

SOURCES = [
    {
        "source_id": "S1",
        "publisher": "Universal Music France",
        "url": (
            "https://www.universalmusic.fr/"
            "artistes/31179523370"
        ),
        "reported_year": "1988",
    },
    {
        "source_id": "S2",
        "publisher": "AllMusic",
        "url": (
            "https://www.allmusic.com/"
            "artist/christine-and-the-queens-mn0003106289"
        ),
        "reported_year": "1988",
    },
    {
        "source_id": "S3",
        "publisher": "France Rocks",
        "url": (
            "https://www.francerocks.com/"
            "artist/christine-and-the-queens/"
        ),
        "reported_year": "1988",
    },
]


def write_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)


def read_cache(revid):
    path = CACHE / f"{revid}.json.gz"

    if not path.exists():
        return None

    with gzip.open(
        path,
        "rt",
        encoding="utf-8",
    ) as f:
        value = json.load(f)

    if str(value.get("revid")) != revid:
        raise RuntimeError(
            f"Cache revision mismatch: {revid}"
        )

    content = value.get("content")

    if not isinstance(content, str):
        return None

    actual_hash = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

    if actual_hash != value.get(
        "content_sha256"
    ):
        raise RuntimeError(
            f"Cached content hash mismatch: {revid}"
        )

    return value


def get_target_chains():
    matches = []

    with CHAINS.open(
        encoding="utf-8"
    ) as f:
        for line in f:
            if not line.strip():
                continue

            chain = json.loads(line)

            ids = {
                str(node.get("revision_id"))
                for node in chain.get("nodes", [])
            }

            if ids & TARGET_REVISIONS:
                matches.append(chain)

    return matches


def birth_state(wikitext):
    """
    Extract the birth-year claim only from
    text explicitly referring to birth.

    This is an extraction heuristic.
    It does NOT determine truth.
    """

    patterns = [
        r"\bborn\s+(?:on\s+)?"
        r"(?:\d{1,2}\s+)?"
        r"(?:June\s+\d{1,2},?\s*|"
        r"June\s+)?"
        r"(?:1\s+June\s+)?"
        r"(19\d{2}|20\d{2})",

        r"\bbirth_date\s*=\s*"
        r"[^\n|}]{0,80}?"
        r"(19\d{2}|20\d{2})",

        r"\{\{\s*birth\s+date"
        r"[^\n}]{0,100}?"
        r"(19\d{2}|20\d{2})",
    ]

    # Strip references and unnecessary line breaks.
    sample = re.sub(
        r"<ref\b[^>]*>.*?</ref>",
        " ",
        wikitext[:18000],
        flags=re.I | re.S,
    )

    found = set()

    for pattern in patterns:
        for match in re.finditer(
            pattern,
            sample,
            flags=re.I,
        ):
            found.add(match.group(1))

    if len(found) == 1:
        return next(iter(found)), "EXTRACTED"

    if len(found) > 1:
        return (
            " | ".join(sorted(found)),
            "AMBIGUOUS_MULTIPLE_YEARS",
        )

    return "", "NOT_EXTRACTED"


def get_api_metadata(ids, user_agent):
    params = {
        "action": "query",
        "prop": "revisions",
        "revids": "|".join(ids),
        "rvprop": (
            "ids|timestamp|user|comment|tags"
        ),
        "format": "json",
        "formatversion": "2",
        "maxlag": "5",
    }

    url = API + "?" + urllib.parse.urlencode(
        params
    )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/json",
        },
    )

    with urllib.request.urlopen(
        request,
        timeout=25,
    ) as response:
        result = json.load(response)

    if "error" in result:
        raise RuntimeError(
            str(result["error"])
        )

    output = {}

    for page in result.get(
        "query", {}
    ).get("pages", []):

        for rev in page.get(
            "revisions", []
        ):
            output[
                str(rev["revid"])
            ] = {
                "parentid": rev.get("parentid"),
                "timestamp": rev.get("timestamp", ""),
                "user": rev.get("user", ""),
                "comment": rev.get("comment", ""),
                "tags": rev.get("tags", []),
            }

    return output


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--offline",
        action="store_true",
    )

    p.add_argument(
        "--user-agent",
        default=(
            "MUG-GNN-Research/0.3 "
            "(historical evidence pilot)"
        ),
    )

    args = p.parse_args()

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    matches = get_target_chains()

    if not matches:
        raise RuntimeError(
            "Target revisions not found "
            "in Step99C chains."
        )

    if len(matches) != 1:
        raise RuntimeError(
            "Target revisions occur in "
            "multiple chains; inspect manually."
        )

    chain = matches[0]
    nodes = chain["nodes"]

    metadata = {}
    metadata_error = ""

    if not args.offline:
        try:
            metadata = get_api_metadata(
                [
                    str(node["revision_id"])
                    for node in nodes
                ],
                args.user_agent,
            )
        except Exception as error:
            metadata_error = str(error)
            print(
                "[WARNING] API metadata unavailable:",
                metadata_error,
            )

    revisions = []

    for ordinal, node in enumerate(nodes):
        rid = str(node["revision_id"])
        cached = read_cache(rid)

        api = metadata.get(rid, {})

        if cached is None:
            year = ""
            status = "CONTENT_UNAVAILABLE"
            content_hash = ""
        else:
            year, status = birth_state(
                cached["content"]
            )
            content_hash = cached[
                "content_sha256"
            ]

        revisions.append({
            "ordinal": ordinal,
            "revision_id": rid,
            "parent_revision_id": str(
                node.get(
                    "parent_revision_id", ""
                )
            ),
            "timestamp": str(
                node.get("timestamp", "")
            ),
            "birth_year": year,
            "extraction_status": status,
            "content_sha256": content_hash,
            "api_parent_id": str(
                api.get("parentid", "")
            ),
            "api_timestamp": str(
                api.get("timestamp", "")
            ),
            "api_user": str(
                api.get("user", "")
            ),
            "api_comment": str(
                api.get("comment", "")
            ),
            "api_tags": json.dumps(
                api.get("tags", []),
                ensure_ascii=False,
            ),
            "revision_url": (
                "https://en.wikipedia.org/"
                "w/index.php?oldid=" + rid
            ),
        })

    edges = []

    for previous, current in zip(
        revisions,
        revisions[1:],
    ):
        parent_matches = (
            current["parent_revision_id"]
            == previous["revision_id"]
        )

        api_verified = (
            bool(current["api_parent_id"])
            and current["api_parent_id"]
            == previous["revision_id"]
        )

        edges.append({
            "source_revision": previous["revision_id"],
            "target_revision": current["revision_id"],
            "relation": "WIKIPEDIA_REVISION_PARENT",
            "original_parent_matches": int(
                parent_matches
            ),
            "api_parent_verified": int(
                api_verified
            ),
            "source_year": previous["birth_year"],
            "target_year": current["birth_year"],
            "year_changed": int(
                bool(
                    previous["birth_year"]
                    and current["birth_year"]
                )
                and previous["birth_year"]
                != current["birth_year"]
            ),
            "cross_source_transmission_verified": 0,
            "diff_url": (
                "https://en.wikipedia.org/"
                "w/index.php?diff="
                + current["revision_id"]
                + "&oldid="
                + previous["revision_id"]
            ),
        })

    source_rows = []

    for item in SOURCES:
        source_rows.append({
            **item,
            "source_currently_supports_1988": (
                "RESEARCH_LEAD"
            ),
            "historical_snapshot_url": "",
            "snapshot_timestamp": "",
            "historical_text_excerpt": "",
            "historical_presence_verified": "NO",
            "source_independent_of_wikipedia": (
                "UNVERIFIED"
            ),
            "reviewer_1": "",
            "reviewer_1_decision": "",
            "reviewer_2": "",
            "reviewer_2_decision": "",
            "notes": "",
        })

    write_csv(
        OUT / "revision_claim_states.csv",
        revisions,
    )

    write_csv(
        OUT / "observed_revision_edges.csv",
        edges,
    )

    write_csv(
        OUT / "external_evidence_review.csv",
        source_rows,
    )

    timeline = [
        row["birth_year"]
        if row["birth_year"]
        else "UNKNOWN"
        for row in revisions
    ]

    change_events = [
        row
        for row in edges
        if row["year_changed"]
    ]

    metadata_complete = all(
        r["api_parent_id"]
        for r in revisions[1:]
    )

    report = {
        "case_id": "P001_RAHIM_REDCAR",
        "scope": "WIKIPEDIA_REVISION_LINEAGE",
        "chain_id": chain.get("chain_id"),
        "revision_count": len(revisions),
        "observed_parent_edges": len(edges),
        "api_verified_parent_edges": sum(
            e["api_parent_verified"]
            for e in edges
        ),
        "birth_year_sequence": timeline,
        "observed_birth_year_changes": len(
            change_events
        ),
        "all_claim_states_extracted": all(
            r["extraction_status"] == "EXTRACTED"
            for r in revisions
        ),
        "revision_metadata_complete": (
            metadata_complete
        ),
        "external_source_leads": len(
            source_rows
        ),
        "historically_verified_sources": 0,
        "verified_unsupported_revision_gold": 0,
        "verified_first_unsupported_origin_gold": 0,
        "verified_cross_source_propagation_edges": 0,
        "api_metadata_error": metadata_error,
        "limitations": [
            "Source support is not yet temporally adjudicated.",
            "The first observed chain change may not be the global first occurrence.",
            "Revision-parent edges are not proof of cross-source claim propagation.",
            "No Gold is assigned automatically.",
        ],
    }

    (
        OUT / "case_metadata.json"
    ).write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    (
        OUT / "gold_readiness.json"
    ).write_text(
        json.dumps({
            "revision_content": all(
                r["extraction_status"] == "EXTRACTED"
                for r in revisions
            ),
            "temporal_source_support": False,
            "first_observed_change_audited": False,
            "real_cross_source_propagation": False,
            "gold_ready": False,
        }, indent=2),
        encoding="utf-8",
    )

    print("=" * 78)
    print("STEP 117 — REAL ORIGIN PILOT")
    print("=" * 78)

    for key, value in report.items():
        print(f"{key}: {value}")

    print()
    print("REVISION TIMELINE")

    for row in revisions:
        print(
            f"{row['ordinal']}: "
            f"{row['revision_id']} | "
            f"{row['birth_year'] or 'UNKNOWN'} | "
            f"{row['timestamp']} | "
            f"{row['extraction_status']}"
        )

    print()
    print(
        "[DONE] STEP 117 CASE DOSSIER CREATED"
    )


if __name__ == "__main__":
    main()
