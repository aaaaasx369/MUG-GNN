#!/usr/bin/env python3
"""
MUG-GNN Real Claim Dossier Builder

Reads:
  data/real_claims/averitec_candidates/
    candidates.jsonl
    provenance_priority.csv

Writes:
  results/mug_real_dossiers/
    case_dossiers.md
    source_audit.csv
    provenance_screening.csv
    dossier_summary.json

This script does NOT fabricate:
  - propagation edges
  - timestamps
  - mutation gold labels
  - source verification conclusions
"""

import argparse
import csv
import json
import re
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent

DATA = (
    ROOT
    / "data/real_claims/averitec_candidates"
)

OUT = ROOT / "results/mug_real_dossiers"


def clean(s):
    return " ".join(str(s or "").split())


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns):
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(rows)


def safe_url(url):
    if not isinstance(url, str):
        return False

    parsed = urlparse(url.strip())

    return (
        parsed.scheme in ("http", "https")
        and bool(parsed.netloc)
    )


def audit_url(url, timeout=6):
    """
    Diagnostic network accessibility check only.

    HTTP 200 is NOT treated as proof of:
      factual correctness,
      provenance,
      citation direction,
      or temporal order.
    """
    if not safe_url(url):
        return {
            "status": "INVALID_OR_MISSING",
            "http_status": "",
            "final_url": "",
            "content_type": "",
        }

    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 "
                    "MUG-GNN-Academic-Source-Review"
                )
            },
            method="GET"
        )

        with urllib.request.urlopen(
            req, timeout=timeout
        ) as response:
            # Do not download entire documents.
            response.read(2048)

            return {
                "status": "ACCESSIBLE",
                "http_status": response.status,
                "final_url": response.geturl(),
                "content_type": response.headers.get(
                    "Content-Type", ""
                ),
            }

    except urllib.error.HTTPError as e:
        return {
            "status": "HTTP_ERROR",
            "http_status": e.code,
            "final_url": url,
            "content_type": "",
        }

    except Exception as e:
        return {
            "status": "NOT_CONFIRMED",
            "http_status": "",
            "final_url": url,
            "content_type": type(e).__name__,
        }


def md(s):
    return clean(s).replace("|", r"\|")


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--top", type=int, default=10
    )
    p.add_argument(
        "--check-urls", action="store_true"
    )
    p.add_argument(
        "--timeout", type=int, default=6
    )

    args = p.parse_args()

    OUT.mkdir(
        parents=True, exist_ok=True
    )

    candidate_file = (
        DATA / "candidates.jsonl"
    )

    priority_file = (
        DATA / "provenance_priority.csv"
    )

    cases = {}

    for line in candidate_file.read_text(
        encoding="utf-8"
    ).splitlines():
        if line.strip():
            case = json.loads(line)
            cases[case["case_id"]] = case

    priority = read_csv(priority_file)

    selected = priority[:args.top]

    if not selected:
        raise RuntimeError(
            "No candidate cases selected"
        )

    missing = [
        r["case_id"]
        for r in selected
        if r["case_id"] not in cases
    ]

    if missing:
        raise ValueError(
            "Missing candidate records: "
            + str(missing)
        )

    lines = [
        "# MUG-GNN Real Claim / Evidence Dossiers",
        "",
        "## Research scope",
        "",
        "These are real claim-verification candidates.",
        "They are NOT verified provenance DAGs.",
        "No First Unsupported Mutation Gold has been assigned.",
        "",
        "A fact-check verdict does not identify the first "
        "unsupported mutation in an information chain.",
        "",
    ]

    source_rows = []
    screening_rows = []
    url_cache = {}

    for rank, entry in enumerate(
        selected, start=1
    ):
        case = cases[entry["case_id"]]

        cid = case["case_id"]
        claim = clean(case["claim"])

        original = clean(
            case.get("original_claim_url", "")
        )

        factcheck = clean(
            case.get("fact_checking_article", "")
        )

        evidence = case.get(
            "evidence", []
        )

        lines.extend([
            "---",
            "",
            f"## Case {rank:02d}: {cid}",
            "",
            "### Claim",
            "",
            claim,
            "",
            "### Dataset information",
            "",
            f"- AVeriTeC verdict: "
            f"**{md(case.get('dataset_label'))}**",
            f"- Evidence items: {len(evidence)}",
            f"- Original Claim URL: "
            f"{original or 'NOT AVAILABLE'}",
            f"- Fact-check URL: "
            f"{factcheck or 'NOT AVAILABLE'}",
            "",
            "### Existing evidence",
            "",
        ])

        urls = []

        for label, url in (
            ("original_claim", original),
            ("fact_check", factcheck)
        ):
            if safe_url(url):
                urls.append((label, url))

        for j, e in enumerate(
            evidence, start=1
        ):
            question = clean(
                e.get("question", "")
            )

            answer = clean(
                e.get("answer", "")
            )

            url = clean(
                e.get("source_url", "")
            )

            lines.extend([
                f"#### Evidence {j}",
                "",
                f"**Question:** {question}",
                "",
                f"**Answer:** {answer}",
                "",
                f"**Source:** {url or 'MISSING'}",
                "",
            ])

            if safe_url(url):
                urls.append(("evidence", url))

        unique_urls = list(
            dict.fromkeys(url for _, url in urls)
        )

        for label, url in urls:
            if url not in url_cache:
                if args.check_urls:
                    url_cache[url] = audit_url(
                        url, timeout=args.timeout
                    )
                else:
                    url_cache[url] = {
                        "status": "NOT_CHECKED",
                        "http_status": "",
                        "final_url": "",
                        "content_type": "",
                    }

            result = url_cache[url]

            source_rows.append({
                "case_id": cid,
                "source_type": label,
                "url": url,
                **result,
                "content_matches_claim": "UNREVIEWED",
                "timestamp_verified": "UNREVIEWED",
                "transmission_link_verified": "UNREVIEWED",
            })

        lines.extend([
            "### Provenance screening",
            "",
            "- [ ] Original publication can be identified",
            "- [ ] Original Claim text can be verified",
            "- [ ] At least one genuine downstream reuse "
            "or citation can be demonstrated",
            "- [ ] Source-to-source direction can be verified",
            "- [ ] Publication or revision ordering can "
            "be verified",
            "- [ ] Claim-to-evidence support can "
            "be independently assessed",
            "- [ ] First unsupported change can "
            "be localized, or marked UNKNOWN",
            "",
            "**Review decision:** PENDING",
            "",
            "**Gold Origin:** NOT_ANNOTATED",
            "",
            "**Notes:**",
            "",
        ])

        screening_rows.append({
            "rank": rank,
            "case_id": cid,
            "claim": claim,
            "dataset_verdict": case.get(
                "dataset_label", ""
            ),
            "evidence_items": len(evidence),
            "distinct_urls": len(unique_urls),
            "original_claim_url_present": (
                bool(original)
            ),
            "factcheck_url_present": (
                bool(factcheck)
            ),
            "original_text_verified": "PENDING",
            "actual_transmission_found": "PENDING",
            "chronology_verified": "PENDING",
            "semantic_support_reviewed": "PENDING",
            "provenance_dag_eligible": "UNDETERMINED",
            "origin_gold": "NOT_ANNOTATED",
            "reviewer": "",
            "notes": "",
        })

        print(
            f"[CASE] {rank:02d}/{len(selected)} "
            f"{cid} evidence={len(evidence)} "
            f"urls={len(unique_urls)}",
            flush=True
        )

    (OUT / "case_dossiers.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    write_csv(
        OUT / "source_audit.csv",
        source_rows,
        [
            "case_id",
            "source_type",
            "url",
            "status",
            "http_status",
            "final_url",
            "content_type",
            "content_matches_claim",
            "timestamp_verified",
            "transmission_link_verified",
        ]
    )

    write_csv(
        OUT / "provenance_screening.csv",
        screening_rows,
        list(screening_rows[0])
    )

    summary = {
        "selected_cases": len(selected),
        "total_source_rows": len(source_rows),
        "unique_urls": len(url_cache),
        "source_status": dict(Counter(
            r["status"]
            for r in source_rows
        )),
        "verified_provenance_dags": 0,
        "annotated_mutation_origins": 0,
        "warning": (
            "Network accessibility is not provenance "
            "verification. Gold remains unannotated."
        ),
    }

    (OUT / "dossier_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(
        "\n========== DOSSIER SUMMARY =========="
    )
    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        )
    )

    print(
        "\n[DONE] REAL CLAIM DOSSIERS"
    )
    print("Output:", OUT)


if __name__ == "__main__":
    main()
