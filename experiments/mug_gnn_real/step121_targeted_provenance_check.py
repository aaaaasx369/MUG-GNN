#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 121 — Targeted Provenance Verification

1. Diagnose Step120 API failures.
2. Fix exturlusage euquery (no URL scheme).
3. Inspect up to 3 source leads.
4. Fetch historical Wikipedia revisions.
5. Check target-claim context.
6. Do NOT infer transmission from citation alone.

Python standard library only.
"""

import csv
import json
import re
import time
import urllib.parse
import urllib.request
import urllib.error

from pathlib import Path
from datetime import datetime


ROOT = Path("outputs/mug_gnn_real")
OUT = ROOT / "step121"
OUT.mkdir(parents=True, exist_ok=True)

API = "https://en.wikipedia.org/w/api.php"
CUTOFF = "2019-07-18T19:43:19Z"

SOURCES = [
    "www.music-story.com/christine-and-the-queens/biographie",
    "www.globalpublicity.co.uk/christine-queens-announced-winner-european-border-breakers-awards/",
    "www.leprogres.fr/france-monde/2018/09/30/christine-and-the-queens-nous-les-femmes-nous-sommes-nees-dans-metoo",
]

USER_AGENT = (
    "MUG-GNN-Research/0.5 "
    "(historical provenance research; "
    "https://www.mediawiki.org/)"
)

SUBJECT_RE = re.compile(
    r"Letissier|Christine and the Queens|Rahim Redcar",
    re.I
)

BIRTH_RE = re.compile(
    r"born|birth|née|né|naissance",
    re.I
)

YEAR_RE = re.compile(
    r"\b(?:1973|1988)\b"
)


def write_csv(path, rows, fields):
    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def api_request(params):
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "maxlag": "5",
        **params,
    }

    url = API + "?" + urllib.parse.urlencode(
        params
    )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
    )

    with urllib.request.urlopen(
        request,
        timeout=20
    ) as response:
        data = json.loads(
            response.read().decode("utf-8")
        )

    if "error" in data:
        raise RuntimeError(str(data["error"]))

    return data


def inspect_previous_errors():
    path = ROOT / "step120/api_errors.csv"

    if not path.exists():
        return []

    with path.open(
        encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))


def discover_pages(source):
    """
    MediaWiki exturlusage:
    euquery excludes http:// and https://.
    """

    parsed = urllib.parse.urlsplit(
        "https://" + source
    )

    # Search full host/path first.
    query = parsed.netloc + parsed.path

    data = api_request({
        "list": "exturlusage",
        "euquery": query,
        "eunamespace": "0",
        "eulimit": "10",
    })

    pages = []

    for item in data.get(
        "query", {}
    ).get("exturlusage", []):

        title = item.get("title", "")

        if title and title not in pages:
            pages.append(title)

    return pages


def historical_page(title):
    data = api_request({
        "prop": "revisions",
        "titles": title,
        "rvstart": CUTOFF,
        "rvdir": "older",
        "rvlimit": "1",
        "rvslots": "main",
        "rvprop": "ids|timestamp|content",
    })

    for page in data.get(
        "query", {}
    ).get("pages", []):

        if page.get("missing"):
            continue

        for revision in page.get(
            "revisions", []
        ):

            text = revision.get(
                "slots", {}
            ).get(
                "main", {}
            ).get("content")

            if not isinstance(text, str):
                continue

            return {
                "title": page.get("title", title),
                "revid": str(revision["revid"]),
                "timestamp": revision.get(
                    "timestamp", ""
                ),
                "text": text,
            }

    return None


def relevant_passages(text):
    """
    Candidate contexts only.
    Does not classify truth or transmission.
    """

    contexts = []

    for match in YEAR_RE.finditer(text):
        begin = max(0, match.start() - 500)
        end = min(len(text), match.end() + 500)

        context = text[begin:end]

        subject = bool(
            SUBJECT_RE.search(context)
        )

        birth = bool(
            BIRTH_RE.search(context)
        )

        if subject and birth:
            contexts.append({
                "year": match.group(),
                "context": re.sub(
                    r"\s+", " ", context
                )[:850],
            })

    return contexts[:8]


def main():
    previous = inspect_previous_errors()

    print("STEP 120 API ERRORS")
    for item in previous[:10]:
        print(
            item.get("stage", ""),
            item.get("source", "")[:90],
            item.get("error", "")[:250]
        )

    results = []
    failures = []

    for source in SOURCES:
        print("\nSOURCE:", source, flush=True)

        try:
            pages = discover_pages(source)
            print(
                "CURRENT-INDEX CANDIDATES:",
                len(pages),
                flush=True
            )

        except Exception as error:
            failures.append({
                "source": source,
                "stage": "DISCOVERY",
                "error": str(error)[:400],
            })
            print(
                "[ERROR]", error,
                flush=True
            )
            continue

        for title in pages[:10]:

            try:
                historical = historical_page(
                    title
                )

                if historical is None:
                    continue

                if (
                    historical["timestamp"]
                    > CUTOFF
                ):
                    continue

                contexts = relevant_passages(
                    historical["text"]
                )

                for context in contexts:
                    results.append({
                        "source_query": source,
                        "page": historical["title"],
                        "revision_id": (
                            historical["revid"]
                        ),
                        "timestamp": (
                            historical["timestamp"]
                        ),
                        "year": context["year"],
                        "context": (
                            context["context"]
                        ),
                        "revision_url": (
                            "https://en.wikipedia.org/"
                            "w/index.php?oldid="
                            + historical["revid"]
                        ),
                        "claim_support_verified": 0,
                        "transmission_verified": 0,
                    })

            except Exception as error:
                failures.append({
                    "source": source,
                    "stage": "HISTORICAL_FETCH",
                    "error": str(error)[:400],
                })

            time.sleep(0.5)

    fields = [
        "source_query",
        "page",
        "revision_id",
        "timestamp",
        "year",
        "context",
        "revision_url",
        "claim_support_verified",
        "transmission_verified",
    ]

    write_csv(
        OUT / "target_claim_candidates.csv",
        results,
        fields,
    )

    write_csv(
        OUT / "api_errors.csv",
        failures,
        ["source", "stage", "error"],
    )

    summary = {
        "case_id": "P001_RAHIM_REDCAR",
        "cutoff": CUTOFF,
        "source_queries": len(SOURCES),
        "historical_claim_mentions": len(results),
        "api_errors": len(failures),
        "verified_claim_support_edges": 0,
        "verified_claim_transmission_edges": 0,
        "verified_propagation_origin_gold": 0,
        "discovery_is_exhaustive": False,
        "note": (
            "Historical mention candidates are "
            "not evidence of transmission. "
            "Current URL-index absence cannot "
            "prove historical absence."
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

    print("\n" + "=" * 70)
    print("STEP 121 — TARGETED PROVENANCE")
    print("=" * 70)

    for key, value in summary.items():
        print(f"{key}: {value}")

    for row in results[:10]:
        print(
            "\nPAGE:", row["page"],
            "\nYEAR:", row["year"],
            "\nCONTEXT:", row["context"][:300],
            "\nREVISION:", row["revision_url"]
        )

    print("\n[DONE] STEP 121 COMPLETE")


if __name__ == "__main__":
    main()
