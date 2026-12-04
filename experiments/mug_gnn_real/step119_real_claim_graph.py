#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 119 — Real Claim-Level Evidence Graph

Input:
  Step 117 revision_claim_states.csv
  Step 117 observed_revision_edges.csv
  Step 110 cached Wikipedia Wikitext

Output:
  claim_nodes.csv
  claim_edges.csv
  contradictions.csv
  claim_transition_audit.csv
  gold_readiness.json

Gold remains UNVERIFIED.
No invented propagation edges.
"""

import csv
import gzip
import hashlib
import json
import re

from collections import defaultdict
from pathlib import Path


ROOT = Path("outputs/mug_gnn_real")
INPUT = ROOT / "step117"
CACHE = ROOT / "step110/revision_cache"
OUT = ROOT / "step119"

OUT.mkdir(parents=True, exist_ok=True)

YEAR = r"(?:18|19|20)\d{2}"

LEAD_PATTERN = re.compile(
    r"\bborn\s+(?:on\s+)?"
    r"(?:\d{1,2}\s+)?"
    r"(?:[A-Za-z]+\s+)?"
    r"(" + YEAR + r")\b",
    re.I,
)

BIRTH_DATE_PATTERN = re.compile(
    r"\|\s*birth_date\s*=\s*"
    r"([^\n]{0,250})",
    re.I,
)

EARLY_BIRTH_PATTERN = re.compile(
    r"\bborn\s+(?:on\s+)?"
    r"(?:\d{1,2}\s+)?"
    r"(?:[A-Za-z]+\s+)?"
    r"(" + YEAR + r")\b",
    re.I,
)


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


def load_revision(rid):
    path = CACHE / f"{rid}.json.gz"

    with gzip.open(
        path,
        "rt",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    if str(data["revid"]) != rid:
        raise RuntimeError(
            f"Revision mismatch: {rid}"
        )

    text = data["content"]

    digest = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

    if digest != data["content_sha256"]:
        raise RuntimeError(
            f"Content hash mismatch: {rid}"
        )

    return text


def separate_sections(content):
    sections = defaultdict(list)
    current = "LEAD"

    for number, line in enumerate(
        content.splitlines(), 1
    ):
        heading = re.match(
            r"^\s*={2,6}\s*(.*?)\s*={2,6}\s*$",
            line,
        )

        if heading:
            current = heading.group(1).strip()

        sections[current].append(
            (number, line)
        )

    return sections


def extract_years(raw, pattern):
    return [
        m.group(1)
        for m in pattern.finditer(raw)
    ]


def extract_claims(content):
    sections = separate_sections(content)
    claims = []

    # Infobox: field may have a date template.
    for number, line in sections["LEAD"]:
        match = BIRTH_DATE_PATTERN.search(line)

        if match:
            value = match.group(1)
            years = re.findall(
                r"\b" + YEAR + r"\b",
                value,
            )

            for year in years:
                claims.append({
                    "field": "INFOBOX_BIRTH_DATE",
                    "year": year,
                    "line": number,
                    "raw_text": line[:1000],
                })

        if "born" in line.lower():
            # Some lead lines are very long.
            # Find only year directly following
            # a birth expression.
            for year in extract_years(
                line, LEAD_PATTERN
            ):
                claims.append({
                    "field": "LEAD_BIRTH_YEAR",
                    "year": year,
                    "line": number,
                    "raw_text": line[:1000],
                })

    for name, lines in sections.items():
        if name.lower().strip() not in {
            "early life",
            "early life and education",
        }:
            continue

        for number, line in lines:
            for year in extract_years(
                line, EARLY_BIRTH_PATTERN
            ):
                claims.append({
                    "field": "EARLY_LIFE_BIRTH_YEAR",
                    "year": year,
                    "line": number,
                    "raw_text": line[:1000],
                })

    # Deduplicate exact observations.
    unique = {}

    for claim in claims:
        key = (
            claim["field"],
            claim["year"],
            claim["line"],
        )
        unique[key] = claim

    return list(unique.values())


def main():
    revision_rows = read_csv(
        INPUT / "revision_claim_states.csv"
    )

    parent_rows = read_csv(
        INPUT / "observed_revision_edges.csv"
    )

    nodes = []
    edges = []
    contradictions = []
    transitions = []

    claims_by_revision = defaultdict(list)

    for revision in revision_rows:
        rid = revision["revision_id"]
        content = load_revision(rid)

        claims = extract_claims(content)

        for claim in claims:
            node_id = (
                f"CLAIM:{rid}:"
                f"{claim['field']}:"
                f"{claim['year']}:"
                f"{claim['line']}"
            )

            node = {
                "node_id": node_id,
                "revision_id": rid,
                "timestamp": revision["timestamp"],
                "field": claim["field"],
                "predicate": "BIRTH_YEAR",
                "value": claim["year"],
                "line": claim["line"],
                "raw_text": claim["raw_text"],
                "source_url": (
                    "https://en.wikipedia.org/"
                    "w/index.php?oldid=" + rid
                ),
                "fact_support_gold": "UNVERIFIED",
                "origin_gold": "UNVERIFIED",
            }

            nodes.append(node)
            claims_by_revision[rid].append(node)

        # Contradictions are within the
        # same revision and same subject.
        claims_here = claims_by_revision[rid]

        for i in range(len(claims_here)):
            for j in range(i + 1, len(claims_here)):
                a = claims_here[i]
                b = claims_here[j]

                if a["value"] == b["value"]:
                    continue

                edge = {
                    "source": a["node_id"],
                    "target": b["node_id"],
                    "relation": "CONTRADICTS",
                    "evidence": (
                        "Same subject and birth-year "
                        "predicate, conflicting years"
                    ),
                    "verified": 1,
                    "propagation_edge": 0,
                }

                edges.append(edge)

                contradictions.append({
                    "revision_id": rid,
                    "timestamp": revision["timestamp"],
                    "field_a": a["field"],
                    "year_a": a["value"],
                    "field_b": b["field"],
                    "year_b": b["value"],
                    "node_a": a["node_id"],
                    "node_b": b["node_id"],
                })

    for row in parent_rows:
        edges.append({
            "source": (
                "REVISION:"
                + row["source_revision"]
            ),
            "target": (
                "REVISION:"
                + row["target_revision"]
            ),
            "relation": "REVISION_PARENT",
            "evidence": row["diff_url"],
            "verified": int(
                row["api_parent_verified"]
            ),
            "propagation_edge": 0,
        })

    for before, after in zip(
        revision_rows,
        revision_rows[1:],
    ):
        rid_a = before["revision_id"]
        rid_b = after["revision_id"]

        a = claims_by_revision[rid_a]
        b = claims_by_revision[rid_b]

        fields = sorted({
            x["field"] for x in a + b
        })

        for field in fields:
            old = sorted({
                x["value"]
                for x in a
                if x["field"] == field
            })

            new = sorted({
                x["value"]
                for x in b
                if x["field"] == field
            })

            transitions.append({
                "from_revision": rid_a,
                "to_revision": rid_b,
                "field": field,
                "old_years": " | ".join(old),
                "new_years": " | ".join(new),
                "changed": int(old != new),
                "evidence": (
                    "https://en.wikipedia.org/"
                    "w/index.php?diff="
                    + rid_b
                    + "&oldid="
                    + rid_a
                ),
                "unsupported_gold": "UNVERIFIED",
            })

    write_csv(
        OUT / "claim_nodes.csv",
        nodes,
        [
            "node_id",
            "revision_id",
            "timestamp",
            "field",
            "predicate",
            "value",
            "line",
            "raw_text",
            "source_url",
            "fact_support_gold",
            "origin_gold",
        ],
    )

    write_csv(
        OUT / "claim_edges.csv",
        edges,
        [
            "source",
            "target",
            "relation",
            "evidence",
            "verified",
            "propagation_edge",
        ],
    )

    write_csv(
        OUT / "contradictions.csv",
        contradictions,
        [
            "revision_id",
            "timestamp",
            "field_a",
            "year_a",
            "field_b",
            "year_b",
            "node_a",
            "node_b",
        ],
    )

    write_csv(
        OUT / "claim_transition_audit.csv",
        transitions,
        [
            "from_revision",
            "to_revision",
            "field",
            "old_years",
            "new_years",
            "changed",
            "evidence",
            "unsupported_gold",
        ],
    )

    target = "906862816"

    target_nodes = [
        n for n in nodes
        if n["revision_id"] == target
    ]

    target_contradictions = [
        r for r in contradictions
        if r["revision_id"] == target
    ]

    report = {
        "case_id": "P001_RAHIM_REDCAR",
        "real_claim_nodes": len(nodes),
        "real_observed_relations": len(edges),
        "verified_revision_parent_edges": sum(
            e["relation"] == "REVISION_PARENT"
            and e["verified"] == 1
            for e in edges
        ),
        "within_revision_contradictions": (
            len(contradictions)
        ),
        "target_revision": target,
        "target_claims": [
            {
                "field": n["field"],
                "year": n["value"],
            }
            for n in target_nodes
        ],
        "target_contradictions": (
            len(target_contradictions)
        ),
        "verified_historical_external_support": False,
        "first_unsupported_revision_gold": False,
        "cross_source_transmission_edges": 0,
        "first_unsupported_propagation_origin_gold": False,
        "note": (
            "Revision-parent and contradiction "
            "relations are evidence structure, "
            "not verified transmission edges. "
            "Gold is not assigned."
        ),
    }

    (
        OUT / "gold_readiness.json"
    ).write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 78)
    print("STEP 119 — REAL CLAIM GRAPH")
    print("=" * 78)

    for key, value in report.items():
        print(f"{key}: {value}")

    print()
    print("TARGET REVISION CLAIMS")

    for node in target_nodes:
        print(
            node["field"],
            "=",
            node["value"],
        )

    print()
    print("CHANGED BIRTH-YEAR CLAIMS")

    for row in transitions:
        if row["changed"]:
            print(
                row["from_revision"],
                "->",
                row["to_revision"],
                "|",
                row["field"],
                "|",
                row["old_years"],
                "->",
                row["new_years"],
            )

    print()
    print("[DONE] STEP 119 COMPLETE")


if __name__ == "__main__":
    main()
