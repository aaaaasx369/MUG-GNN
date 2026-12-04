#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 118
Real claim extraction and historical evidence audit.

Case:
  Christine and the Queens / Rahim Redcar
  Birth-year dispute, 2019-07-18.

Inputs:
  Step 110 real Wikipedia revision cache
  Step 117 revision_claim_states.csv

Outputs:
  claim_mentions.csv
  revision_states.csv
  paired_claim_changes.csv
  historical_source_leads.csv
  origin_readiness.json

No synthetic graphs.
No automatic unsupported-origin Gold.
No unverified cross-source propagation edges.
"""

import csv
import gzip
import json
import re

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


BASE = Path("outputs/mug_gnn_real")
OUT = BASE / "step118"
CACHE = BASE / "step110/revision_cache"

TIMELINE = (
    BASE / "step117/revision_claim_states.csv"
)

TARGET = "906862816"

# These are research leads grounded in
# externally located public sources.
# Content must be independently verified
# before formal adjudication.

SOURCES = [
    {
        "source_id": "H001",
        "publisher": "Le Progrès",
        "publication_date": "2018-09-30",
        "reported_birth_year": "1988",
        "reported_date": "1 June 1988",
        "url": (
            "https://www.leprogres.fr/"
            "france-monde/2018/09/30/"
            "christine-and-the-queens-nous-les-"
            "femmes-nous-sommes-nees-dans-metoo"
        ),
        "source_kind": "NEWS_ARTICLE",
    },
    {
        "source_id": "H002",
        "publisher": "Global Publicity",
        "publication_date": "2015-10-15",
        "reported_birth_year": "1988",
        "reported_date": "1988",
        "url": (
            "https://www.globalpublicity.co.uk/"
            "christine-queens-announced-winner-"
            "european-border-breakers-awards/"
        ),
        "source_kind": "PUBLICITY_ANNOUNCEMENT",
    },
]

# The date assigned to H002 above is not
# independently established by its URL.
# Treat it only as a placeholder requiring
# confirmation; never as verified chronology.

YEAR_RE = re.compile(
    r"\b(19[0-9]{2}|20[0-2][0-9])\b"
)

BIRTH_RE = re.compile(
    r"\b(born|birth|naissance|née|né)\b",
    re.IGNORECASE,
)


def read_csv(path):
    with path.open(
        newline="",
        encoding="utf-8-sig",
    ) as f:
        return list(csv.DictReader(f))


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


def load_revision(revid):
    path = CACHE / f"{revid}.json.gz"

    with gzip.open(
        path, "rt", encoding="utf-8"
    ) as f:
        value = json.load(f)

    if str(value.get("revid")) != str(revid):
        raise RuntimeError(
            "Revision cache ID mismatch"
        )

    return value["content"]


def clean_markup(text):
    text = re.sub(
        r"<ref\b[^>]*>.*?</ref>",
        " ",
        text,
        flags=re.I | re.S,
    )

    text = re.sub(
        r"\[\[([^\]|]+)\|([^\]]+)\]\]",
        r"\2",
        text,
    )

    text = re.sub(
        r"\[\[([^\]]+)\]\]",
        r"\1",
        text,
    )

    text = re.sub(
        r"\{\{[^{}]{0,300}\}\}",
        " ",
        text,
    )

    return re.sub(
        r"\s+", " ", text
    ).strip()


def split_sections(content):
    """
    Split original Wikitext into labeled sections.

    The lead section is explicitly separated.
    This avoids mixing a lead birth-year claim
    with an unrelated body mention.
    """

    sections = defaultdict(list)
    current = "LEAD"

    for line_number, line in enumerate(
        content.splitlines(), 1
    ):
        heading = re.match(
            r"^\s*={2,6}\s*"
            r"([^=]+?)"
            r"\s*={2,6}\s*$",
            line,
        )

        if heading:
            current = heading.group(1).strip()

        sections[current].append(
            (line_number, line)
        )

    return sections


def extract_mentions(content):
    mentions = []

    sections = split_sections(content)

    for section, lines in sections.items():
        for line_no, raw in lines:

            if not BIRTH_RE.search(raw):
                continue

            normalized = clean_markup(raw)

            # Retain both the raw and cleaned
            # line for independent inspection.
            years = sorted(set(
                YEAR_RE.findall(normalized)
            ))

            # If normalization removed an
            # important template value, keep
            # the raw years too.
            raw_years = sorted(set(
                YEAR_RE.findall(raw)
            ))

            if not raw_years and not years:
                continue

            mentions.append({
                "section": section,
                "line_number": line_no,
                "years_clean": " | ".join(years),
                "years_raw": " | ".join(raw_years),
                "text_clean": normalized[:1200],
                "text_raw": raw[:1800],
            })

    return mentions


def parse_time(value):
    if not value:
        return None

    try:
        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except ValueError:
        return None


def main():
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    timeline = read_csv(TIMELINE)

    all_mentions = []
    revision_states = []

    for row in timeline:
        rid = row["revision_id"]
        content = load_revision(rid)

        mentions = extract_mentions(
            content
        )

        for mention in mentions:
            all_mentions.append({
                "revision_id": rid,
                "timestamp": row["timestamp"],
                **mention,
            })

        lead_mentions = [
            m for m in mentions
            if m["section"] == "LEAD"
        ]

        lead_years = sorted({
            year
            for mention in lead_mentions
            for year in mention[
                "years_raw"
            ].split(" | ")
            if year
        })

        all_years = sorted({
            year
            for mention in mentions
            for year in mention[
                "years_raw"
            ].split(" | ")
            if year
        })

        revision_states.append({
            "revision_id": rid,
            "timestamp": row["timestamp"],
            "lead_years": (
                " | ".join(lead_years)
            ),
            "all_birth_related_years": (
                " | ".join(all_years)
            ),
            "lead_mention_count": len(
                lead_mentions
            ),
            "total_mention_count": len(
                mentions
            ),
            "lead_status": (
                "SINGLE_YEAR"
                if len(lead_years) == 1
                else "MULTIPLE_YEARS"
                if len(lead_years) > 1
                else "NOT_FOUND"
            ),
        })

    paired = []

    for before, after in zip(
        revision_states,
        revision_states[1:],
    ):
        old = before["lead_years"]
        new = after["lead_years"]

        paired.append({
            "from_revision": before["revision_id"],
            "to_revision": after["revision_id"],
            "old_lead_years": old,
            "new_lead_years": new,
            "lead_changed": int(
                old != new
            ),
            "target_timestamp": after["timestamp"],
            "diff_url": (
                "https://en.wikipedia.org/"
                "w/index.php?diff="
                + after["revision_id"]
                + "&oldid="
                + before["revision_id"]
            ),
        })

    target = next(
        row for row in timeline
        if row["revision_id"] == TARGET
    )

    target_date = parse_time(
        target["timestamp"]
    )

    source_rows = []

    for source in SOURCES:
        item = source.copy()

        # Not every source has a verified
        # publication date. Do not promote
        # placeholders to historical proof.
        if item["source_id"] == "H002":
            item["publication_date"] = ""

        pub = parse_time(
            item["publication_date"]
            + "T00:00:00+00:00"
        ) if item["publication_date"] else None

        item["published_before_revision"] = (
            "YES_BASED_ON_REPORTED_DATE"
            if (
                pub is not None
                and target_date is not None
                and pub < target_date
            )
            else "NOT_ESTABLISHED"
        )

        item["archived_snapshot_url"] = ""
        item["snapshot_timestamp"] = ""
        item["source_excerpt_verified"] = ""
        item["independent_of_wikipedia"] = (
            "UNVERIFIED"
        )
        item["reviewer_1"] = ""
        item["reviewer_1_decision"] = ""
        item["reviewer_2"] = ""
        item["reviewer_2_decision"] = ""
        item["notes"] = ""

        source_rows.append(item)

    write_csv(
        OUT / "claim_mentions.csv",
        all_mentions,
    )

    write_csv(
        OUT / "revision_states.csv",
        revision_states,
    )

    write_csv(
        OUT / "paired_claim_changes.csv",
        paired,
    )

    write_csv(
        OUT / "historical_source_leads.csv",
        source_rows,
    )

    target_state = next(
        r for r in revision_states
        if r["revision_id"] == TARGET
    )

    report = {
        "case_id": "P001_RAHIM_REDCAR",
        "target_revision": TARGET,
        "target_timestamp": (
            target["timestamp"]
        ),
        "revision_count": len(timeline),
        "target_lead_years": (
            target_state["lead_years"]
        ),
        "target_all_birth_related_years": (
            target_state[
                "all_birth_related_years"
            ]
        ),
        "target_lead_extraction_status": (
            target_state["lead_status"]
        ),
        "source_leads": len(source_rows),
        "verified_historical_source_snapshots": 0,
        "verified_source_independence": 0,
        "verified_unsupported_revision_gold": 0,
        "verified_cross_source_origin_gold": 0,
        "research_status": (
            "REAL_REVISION_CANDIDATE_"
            "SOURCE_REVIEW_PENDING"
        ),
        "limitations": [
            "Birth-year extraction is heuristic.",
            "Current page text is not necessarily a historical snapshot.",
            "A publication date alone does not prove archived content is unchanged.",
            "No independent reviewer adjudication is recorded.",
            "Wikipedia parent edges do not establish cross-source propagation.",
        ],
    }

    (
        OUT / "origin_readiness.json"
    ).write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 78)
    print("STEP 118 — REAL CLAIM EVIDENCE AUDIT")
    print("=" * 78)

    for r in revision_states:
        print(
            r["revision_id"],
            "| LEAD:",
            r["lead_years"] or "UNKNOWN",
            "| ALL:",
            r["all_birth_related_years"]
            or "UNKNOWN",
            "| STATUS:",
            r["lead_status"],
        )

    print()
    print("TARGET REVISION MENTIONS")

    for mention in all_mentions:
        if mention["revision_id"] == TARGET:
            print()
            print(
                "SECTION:",
                mention["section"]
            )
            print(
                "YEARS:",
                mention["years_raw"]
            )
            print(
                "TEXT:",
                mention["text_clean"][:500]
            )

    print()
    print("HISTORICAL SOURCE LEADS")

    for source in source_rows:
        print(
            source["source_id"],
            source["publisher"],
            source["reported_birth_year"],
            source["published_before_revision"],
        )

    print()
    print(
        "[DONE] STEP 118 COMPLETE"
    )


if __name__ == "__main__":
    main()
