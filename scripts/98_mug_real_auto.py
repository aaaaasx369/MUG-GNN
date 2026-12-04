#!/usr/bin/env python3
"""
MUG-GNN Step 98
Automated real-evidence and revision-provenance audit.

Produces:
 - claim_verification.csv
 - wikipedia_revision_chains.jsonl
 - revision_changes.csv
 - automatic_summary.json

No fabricated provenance links.
No fabricated first-mutation labels.
Dataset verdicts are external reference annotations.
LLM decisions are automatic predictions, not gold.
"""

import argparse
import csv
import difflib
import json
import re
import time
import urllib.parse
import urllib.request
import urllib.error
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/real_claims/averitec_candidates"
OUT = ROOT / "results/mug_real_auto"

API = "https://en.wikipedia.org/w/api.php"

LABELS = [
    "Supported",
    "Refuted",
    "Not Enough Evidence",
    "Conflicting Evidence/Cherry-picking",
]

HEADERS = {
    "User-Agent": "MUG-GNN-Research/1.0 (academic revision audit)",
    "Accept": "application/json",
}


def http_json(url, payload=None, timeout=30):
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=data,
        headers={
            **HEADERS,
            **({"Content-Type": "application/json"}
               if data is not None else {})
        },
    )

    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def read_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(path)

    records = []
    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def write_csv(path, rows, fields):
    with path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(
            f, fieldnames=fields,
            extrasaction="ignore"
        )
        w.writeheader()
        w.writerows(rows)


def wiki_title(url):
    try:
        p = urllib.parse.urlparse(url)
        host = (p.hostname or "").lower()

        if host != "en.wikipedia.org":
            return None

        if not p.path.startswith("/wiki/"):
            return None

        title = urllib.parse.unquote(
            p.path[len("/wiki/"):]
        ).replace("_", " ").strip()

        if not title or ":" in title:
            return None

        return title
    except (ValueError, TypeError):
        return None


def get_revisions(title, limit=5):
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "prop": "revisions",
        "titles": title,
        "rvlimit": str(limit),
        "rvprop": "ids|timestamp|content|sha1",
        "rvslots": "main",
    }

    url = API + "?" + urllib.parse.urlencode(params)
    result = http_json(url, timeout=35)

    pages = result.get(
        "query", {}
    ).get("pages", [])

    if not pages or pages[0].get("missing"):
        return []

    output = []

    for revision in pages[0].get("revisions", []):
        slots = revision.get("slots", {})
        main = slots.get("main", {})

        content = main.get("content", "")

        if not content:
            content = main.get("*", "")

        if not isinstance(content, str):
            continue

        output.append({
            "revision_id": revision.get("revid"),
            "parent_id": revision.get("parentid"),
            "timestamp": revision.get("timestamp"),
            "sha1": revision.get("sha1"),
            "text": content,
        })

    return sorted(
        output,
        key=lambda x: (
            x["timestamp"] or "",
            x["revision_id"] or 0
        )
    )


def shortened_diff(a, b, limit=1400):
    before = a.splitlines()
    after = b.splitlines()

    difference = "\n".join(
        difflib.unified_diff(
            before,
            after,
            fromfile="previous",
            tofile="current",
            lineterm=""
        )
    )

    return difference[:limit]


def query_ollama(model, claim, evidence, endpoint):
    prompt = (
        "You are evaluating a factual claim using ONLY "
        "the evidence supplied below.\n"
        "Choose exactly one verdict from:\n"
        + " | ".join(LABELS)
        + "\nIf evidence is insufficient, choose "
        "Not Enough Evidence.\n"
        "A source's existence does not prove its claims.\n"
        "Return JSON only with keys: verdict, rationale.\n\n"
        "CLAIM:\n"
        + claim[:3000]
        + "\n\nEVIDENCE:\n"
        + evidence[:12000]
    )

    result = http_json(
        endpoint.rstrip("/") + "/api/generate",
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "num_predict": 300,
            },
        },
        timeout=180
    )

    raw = result.get("response", "")
    output = json.loads(raw)

    verdict = str(
        output.get("verdict", "")
    ).strip()

    if verdict not in LABELS:
        verdict = "UNKNOWN"

    return verdict, str(
        output.get("rationale", "")
    ).strip()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model", default=""
    )
    parser.add_argument(
        "--ollama-url",
        default="http://127.0.0.1:11434"
    )
    parser.add_argument(
        "--revisions",
        type=int, default=5
    )
    parser.add_argument(
        "--max-pages",
        type=int, default=30
    )
    parser.add_argument(
        "--no-wiki",
        action="store_true"
    )

    args = parser.parse_args()

    OUT.mkdir(
        parents=True, exist_ok=True
    )

    cases = read_jsonl(
        DATA / "candidates.jsonl"
    )

    if not cases:
        raise ValueError("No cases available")

    claim_rows = []
    page_to_cases = {}

    for case in cases:
        cid = case["case_id"]
        claim = case["claim"]
        reference = case.get(
            "dataset_label", ""
        )

        evidence = case.get(
            "evidence", []
        )

        evidence_lines = []
        source_urls = []

        for entry in evidence:
            question = str(
                entry.get("question", "")
            )
            answer = str(
                entry.get("answer", "")
            )
            url = str(
                entry.get("source_url", "")
            )

            evidence_lines.append(
                f"Question: {question}\n"
                f"Answer: {answer}\n"
                f"Source: {url}"
            )

            source_urls.append(url)

        for key in (
            "original_claim_url",
            "fact_checking_article"
        ):
            value = case.get(key, "")
            if value:
                source_urls.append(value)

        # Wikipedia pages are discovered ONLY
        # from actual case-associated URLs.
        # Never claim arbitrary related pages
        # are the transmission source.
        for url in source_urls:
            title = wiki_title(url)
            if title:
                page_to_cases.setdefault(
                    title, set()
                ).add(cid)

        verdict = "NOT_RUN"
        rationale = ""
        status = "NOT_RUN"

        if args.model:
            try:
                verdict, rationale = query_ollama(
                    args.model,
                    claim,
                    "\n\n".join(evidence_lines),
                    args.ollama_url,
                )
                status = "OK"
            except Exception as exc:
                verdict = "UNKNOWN"
                rationale = str(exc)[:400]
                status = "ERROR"

        claim_rows.append({
            "case_id": cid,
            "claim": claim,
            "reference_verdict": reference,
            "automatic_verdict": verdict,
            "automatic_rationale": rationale,
            "model_status": status,
            "agreement": (
                int(reference == verdict)
                if verdict in LABELS else ""
            ),
            "evidence_items": len(evidence),
            "gold_first_origin": "NOT_AVAILABLE",
            "provenance_verified": "NO",
        })

        print(
            f"[CLAIM] {cid} "
            f"reference={reference} "
            f"automatic={verdict}",
            flush=True
        )

    write_csv(
        OUT / "claim_verification.csv",
        claim_rows,
        [
            "case_id", "claim",
            "reference_verdict",
            "automatic_verdict",
            "automatic_rationale",
            "model_status", "agreement",
            "evidence_items",
            "gold_first_origin",
            "provenance_verified",
        ]
    )

    revision_records = []
    change_rows = []
    errors = []

    if not args.no_wiki:
        pages = sorted(
            page_to_cases
        )[:args.max_pages]

        for title in pages:
            try:
                revisions = get_revisions(
                    title, args.revisions
                )

                if len(revisions) < 2:
                    errors.append({
                        "page": title,
                        "error": "FEWER_THAN_TWO_REVISIONS"
                    })
                    continue

                linked_cases = sorted(
                    page_to_cases[title]
                )

                revision_records.append({
                    "page_title": title,
                    "related_case_ids": linked_cases,
                    "chain_type": (
                        "VERIFIED_PAGE_REVISION_ORDER"
                    ),
                    "cross_site_provenance": False,
                    "revision_count": len(revisions),
                    "revisions": [
                        {
                            k: v
                            for k, v in r.items()
                            if k != "text"
                        }
                        for r in revisions
                    ]
                })

                for previous, current in zip(
                    revisions, revisions[1:]
                ):
                    change_rows.append({
                        "page_title": title,
                        "related_case_ids": "|".join(
                            linked_cases
                        ),
                        "from_revision": previous[
                            "revision_id"
                        ],
                        "to_revision": current[
                            "revision_id"
                        ],
                        "from_timestamp": previous[
                            "timestamp"
                        ],
                        "to_timestamp": current[
                            "timestamp"
                        ],
                        "content_changed": int(
                            previous["sha1"]
                            != current["sha1"]
                        ),
                        "text_diff_preview": shortened_diff(
                            previous["text"],
                            current["text"]
                        ),
                        "semantic_support": "UNKNOWN",
                        "first_unsupported_origin": "UNKNOWN",
                        "verified_revision_order": True,
                        "note": (
                            "Chronological revision is not "
                            "proof of unsupported mutation."
                        ),
                    })

                print(
                    f"[REVISION] {title}: "
                    f"{len(revisions)} versions",
                    flush=True
                )

            except Exception as exc:
                errors.append({
                    "page": title,
                    "error": str(exc)[:300]
                })

            # Respect public API rate limits.
            time.sleep(0.3)

    with (
        OUT / "wikipedia_revision_chains.jsonl"
    ).open("w", encoding="utf-8") as file:
        for record in revision_records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    write_csv(
        OUT / "revision_changes.csv",
        change_rows,
        [
            "page_title", "related_case_ids",
            "from_revision", "to_revision",
            "from_timestamp", "to_timestamp",
            "content_changed", "text_diff_preview",
            "semantic_support",
            "first_unsupported_origin",
            "verified_revision_order", "note"
        ]
    )

    checked = [
        x for x in claim_rows
        if x["model_status"] == "OK"
        and x["automatic_verdict"] in LABELS
    ]

    matches = sum(
        x["agreement"] == 1
        for x in checked
    )

    summary = {
        "claim_cases": len(cases),
        "automatic_claim_judgments": len(checked),
        "reference_agreements": matches,
        "agreement_rate": (
            matches / len(checked)
            if checked else None
        ),
        "wikipedia_pages_found_in_source_urls": len(
            page_to_cases
        ),
        "revision_chains_retrieved": len(
            revision_records
        ),
        "revision_transitions": len(
            change_rows
        ),
        "first_unsupported_origins_verified": 0,
        "real_multi_source_dags_verified": 0,
        "errors": errors,
        "interpretation": {
            "claim_verification": (
                "Automated predictions compared to "
                "existing AVeriTeC reference labels."
            ),
            "revision_chains": (
                "Authentic page version histories, "
                "not verified semantic mutation chains."
            ),
            "origin_gold": (
                "Unavailable unless independent "
                "support evidence establishes it."
            ),
        },
    }

    (OUT / "automatic_summary.json").write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n========== STEP 98 SUMMARY ==========")
    for key, value in summary.items():
        if key not in ("errors", "interpretation"):
            print(f"{key}: {value}")

    print("[DONE] AUTOMATED REAL-EVIDENCE AUDIT")
    print("Output:", OUT)


if __name__ == "__main__":
    main()
