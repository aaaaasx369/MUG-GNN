#!/usr/bin/env python3
"""
AVeriTeC -> MUG-GNN real claim candidate curation.

Outputs:
  candidates.jsonl
  candidate_review.csv
  candidate_evidence.csv
  curation_summary.json

These are NOT evaluated provenance DAGs.
No unsupported-mutation origins are fabricated.
Standard-library only.
"""

import argparse
import csv
import hashlib
import json
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/real_claims/averitec_candidates"

SOURCE = (
    "https://raw.githubusercontent.com/"
    "MichSchli/AVeriTeC/main/data/dev.json"
)


def valid_url(value):
    if not isinstance(value, str):
        return False
    try:
        p = urlsplit(value.strip())
        return p.scheme in ("http", "https") and bool(p.netloc)
    except ValueError:
        return False


def clean(value):
    return " ".join(str(value or "").split())


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def download_or_load(local_file):
    if local_file:
        path = Path(local_file)
        return json.loads(path.read_text(encoding="utf-8"))

    OUT.mkdir(parents=True, exist_ok=True)
    cached = OUT / "averitec_dev_original.json"

    if not cached.exists():
        req = urllib.request.Request(
            SOURCE,
            headers={"User-Agent": "MUG-GNN-Research/1.0"}
        )
        with urllib.request.urlopen(req, timeout=45) as response:
            data = response.read()
        obj = json.loads(data)
        if not isinstance(obj, list):
            raise ValueError("Expected AVeriTeC JSON list")
        cached.write_bytes(data)

    return json.loads(cached.read_text(encoding="utf-8"))


def evidence_entries(row):
    entries = []
    for qi, q in enumerate(row.get("questions") or []):
        question = clean(q.get("question"))
        for ai, a in enumerate(q.get("answers") or []):
            answer = clean(a.get("answer"))
            url = clean(
                a.get("source_url")
                or a.get("cached_source_url")
            )
            if question and answer and valid_url(url):
                entries.append({
                    "question_index": qi,
                    "answer_index": ai,
                    "question": question,
                    "answer": answer,
                    "source_url": url,
                    "cached_source_url": clean(
                        a.get("cached_source_url")
                    ),
                    "answer_type": clean(a.get("answer_type")),
                })
    return entries


def prepare(source_rows, n, seed):
    if not isinstance(source_rows, list):
        raise ValueError("Input must be a JSON array")

    candidate_rows = []

    for index, row in enumerate(source_rows):
        if not isinstance(row, dict):
            continue

        claim = clean(row.get("claim"))
        label = clean(row.get("label"))
        evidence = evidence_entries(row)

        if not claim or len(evidence) < 2:
            continue

        # Distinct evidence sources make review more useful.
        urls = {e["source_url"] for e in evidence}
        if len(urls) < 2:
            continue

        original_url = clean(row.get("original_claim_url"))
        factcheck_url = clean(row.get("fact_checking_article"))

        uid = hashlib.sha256(
            (claim + "|" + str(index)).encode("utf-8")
        ).hexdigest()[:12]

        candidate_rows.append({
            "case_id": f"AV_{uid}",
            "source_index": index,
            "claim": claim,
            "dataset_label": label,
            "original_claim_url": (
                original_url if valid_url(original_url) else ""
            ),
            "fact_checking_article": (
                factcheck_url if valid_url(factcheck_url) else ""
            ),
            "justification": clean(row.get("justification")),
            "claim_date": clean(row.get("claim_date")),
            "evidence": evidence,
            "n_evidence": len(evidence),
            "n_urls": len(urls),
            "benchmark_source": "AVeriTeC",
            "benchmark_split": "dev",
            "mutation_gold_status": "NOT_ANNOTATED",
            "provenance_status": "NOT_VERIFIED",
        })

    if len(candidate_rows) < n:
        raise RuntimeError(
            f"Only {len(candidate_rows)} candidates satisfy "
            f"the basic source criteria; requested {n}."
        )

    rng = random.Random(seed)

    by_label = defaultdict(list)
    for c in candidate_rows:
        by_label[c["dataset_label"]].append(c)

    for group in by_label.values():
        rng.shuffle(group)

    # Round-robin across the AVeriTeC verdict classes.
    selected = []
    labels = sorted(by_label)

    while len(selected) < n:
        progressed = False
        for label in labels:
            if by_label[label] and len(selected) < n:
                selected.append(by_label[label].pop())
                progressed = True
        if not progressed:
            break

    if len(selected) != n:
        raise RuntimeError("Unable to create requested sample")

    review = []
    evidence_rows = []

    for c in selected:
        review.append({
            "case_id": c["case_id"],
            "claim": c["claim"],
            "dataset_verdict_reference": c["dataset_label"],
            "original_claim_url": c["original_claim_url"],
            "fact_checking_article": c["fact_checking_article"],
            "review_status": "PENDING",
            "evidence_checked": "",
            "verified_provenance_chain": "",
            "origin_node_ids": "",
            "origin_count": "",
            "unsupported_vs_unknown": "",
            "reviewer_1": "",
            "reviewer_2": "",
            "adjudication": "",
            "notes": "",
        })

        for e in c["evidence"]:
            evidence_rows.append({
                "case_id": c["case_id"],
                "question": e["question"],
                "answer": e["answer"],
                "source_url": e["source_url"],
                "answer_type": e["answer_type"],
                "source_verified": "",
                "source_timestamp_verified": "",
                "is_actual_transmission_edge": "",
                "review_notes": "",
            })

    OUT.mkdir(parents=True, exist_ok=True)

    with (OUT / "candidates.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for c in selected:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    write_csv(
        OUT / "candidate_review.csv",
        review,
        list(review[0])
    )

    write_csv(
        OUT / "candidate_evidence.csv",
        evidence_rows,
        list(evidence_rows[0])
    )

    summary = {
        "dataset": "AVeriTeC",
        "source_url": SOURCE,
        "seed": seed,
        "selected": len(selected),
        "available_after_filter": len(candidate_rows),
        "label_distribution": dict(Counter(
            c["dataset_label"] for c in selected
        )),
        "evidence_rows": len(evidence_rows),
        "mutation_origins_annotated": 0,
        "verified_provenance_chains": 0,
        "warning": (
            "Verdict labels do not identify first mutation origins. "
            "The evidence URLs are not verified transmission edges."
        ),
    }

    (OUT / "curation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("========== REAL CLAIM CANDIDATES ==========")
    print("Selected:", len(selected))
    print("Available:", len(candidate_rows))
    print("Verdict labels:", summary["label_distribution"])
    print("Evidence links:", len(evidence_rows))
    print("Verified mutation origins: 0")
    print("Verified transmission DAGs: 0")
    print("[DONE] CANDIDATE CURATION")
    print("Output:", OUT)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=20261116)
    p.add_argument("--local-json", default=None)
    args = p.parse_args()

    prepare(
        download_or_load(args.local_json),
        args.n,
        args.seed
    )


if __name__ == "__main__":
    main()
