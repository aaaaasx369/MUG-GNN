#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import collections
import csv
import difflib
import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path

import mwparserfromhell
import requests


API = "https://en.wikipedia.org/w/api.php"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(
                row, ensure_ascii=False
            ) + "\n")


def norm(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\ufffd", " ")
    text = text.casefold()
    return " ".join(
        re.sub(r"[^\w]+", " ", text).split()
    )


def clean_wiki(text):
    try:
        return mwparserfromhell.parse(
            text
        ).strip_code(
            normalize=True,
            collapse=True,
        )
    except Exception:
        return text


def sha(text):
    return hashlib.sha256(
        str(text).encode("utf-8")
    ).hexdigest()


def evidence_match(evidence, content):
    a = norm(evidence)
    b = norm(content)

    return bool(a) and a in b


def diff_summary(before, after, limit=12):
    before_lines = [
        norm(x)
        for x in before.splitlines()
        if norm(x)
    ]

    after_lines = [
        norm(x)
        for x in after.splitlines()
        if norm(x)
    ]

    diff = difflib.unified_diff(
        before_lines,
        after_lines,
        n=0,
    )

    changed = [
        line[:500]
        for line in diff
        if line.startswith(("+", "-"))
        and not line.startswith(("+++", "---"))
    ]

    return changed[:limit]


class Wiki:

    def __init__(self, cache, delay):
        self.cache = Path(cache)
        self.cache.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.delay = delay

        self.session = requests.Session()

        self.session.headers.update({
            "User-Agent": (
                "MUGGNN-RevisionResearch/1.0 "
                "(research; "
                "contact: research@example.org)"
            )
        })

    def fetch(self, revid):
        revid = str(revid)

        path = (
            self.cache /
            f"revision_{revid}.json"
        )

        if path.exists():
            return json.loads(
                path.read_text(encoding="utf-8")
            )

        params = {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "prop": "revisions",
            "revids": revid,
            "rvprop": "ids|timestamp|content",
            "rvslots": "main",
        }

        error = None

        for attempt in range(6):
            try:
                response = self.session.get(
                    API,
                    params=params,
                    timeout=45,
                )

                response.raise_for_status()

                data = response.json()

                if "error" in data:
                    raise RuntimeError(
                        str(data["error"])
                    )

                result = None

                for page in data.get(
                    "query", {}
                ).get("pages", []):
                    for rev in page.get(
                        "revisions", []
                    ):
                        if str(
                            rev.get("revid")
                        ) != revid:
                            continue

                        result = {
                            "revid": rev.get("revid"),
                            "parentid": rev.get(
                                "parentid"
                            ),
                            "timestamp": rev.get(
                                "timestamp"
                            ),
                            "pageid": page.get(
                                "pageid"
                            ),
                            "title": page.get(
                                "title"
                            ),
                            "content": rev.get(
                                "slots", {}
                            ).get(
                                "main", {}
                            ).get("content"),
                        }

                if result is None:
                    raise RuntimeError(
                        f"Revision {revid} not found"
                    )

                path.write_text(
                    json.dumps(
                        result,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

                time.sleep(self.delay)

                return result

            except Exception as exc:
                error = str(exc)
                time.sleep(
                    min(30, 2 ** attempt)
                )

        raise RuntimeError(error)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--step99b",
        default=(
            "outputs/mug_gnn_real/step99b/"
            "revision_results.jsonl"
        ),
    )

    parser.add_argument(
        "--step99",
        default=(
            "outputs/mug_gnn_real/step99/"
            "contrastive_pairs.jsonl"
        ),
    )

    parser.add_argument(
        "--output",
        default="outputs/mug_gnn_real/step99c",
    )

    parser.add_argument(
        "--depth",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--max-cases",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
    )

    args = parser.parse_args()

    if args.depth < 3:
        parser.error("--depth must be >= 3")

    out = Path(args.output)

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache = Wiki(
        out / "wiki_cache",
        args.delay,
    )

    # Reuse existing Step 99B downloaded revisions.
    old_cache = Path(
        "outputs/mug_gnn_real/step99b/wiki_cache"
    )

    if old_cache.exists():
        import shutil

        for path in old_cache.glob(
            "revision_*.json"
        ):
            dst = cache.cache / path.name

            if not dst.exists():
                shutil.copy2(path, dst)

    audit = list(
        read_jsonl(args.step99b)
    )

    pairs = collections.defaultdict(list)

    for p in read_jsonl(args.step99):
        pairs[
            (p["split"], p["case_id"])
        ].append(p)

    eligible = [
        x for x in audit
        if x.get("status")
        == "TEMPORAL_EVIDENCE_ALIGNED"
    ]

    eligible = eligible[:args.max_cases]

    chains = []
    review_rows = []
    failures = []

    print("=" * 75)
    print("STEP 99C — REAL MULTI-STEP REVISION CHAINS")
    print("=" * 75)

    for index, case in enumerate(
        eligible, 1
    ):
        split = case["split"]
        case_id = case["case_id"]

        key = (split, case_id)

        print(
            f"\n[{index}/{len(eligible)}] "
            f"{split}::{case_id}",
            flush=True,
        )

        try:
            revisions = []

            current_id = case["revision_id"]

            for step in range(args.depth):
                revision = cache.fetch(
                    current_id
                )

                if not revision.get("content"):
                    raise RuntimeError(
                        "Missing revision content"
                    )

                revisions.append(revision)

                parent_id = revision.get(
                    "parentid"
                )

                if not parent_id:
                    break

                current_id = parent_id

            revisions.reverse()

            nodes = []
            edges = []

            case_pairs = [
                p for p in pairs[key]
                if p.get(
                    "contrastive_eligible"
                )
            ]

            # Deduplicate evidence strings.
            evidence_map = {}

            for p in case_pairs:
                for side in ["a", "b"]:
                    evidence = p[
                        f"evidence_{side}"
                    ]

                    evidence_map[
                        sha(norm(evidence))
                    ] = evidence

            for j, rev in enumerate(revisions):
                text = clean_wiki(
                    rev["content"]
                )

                node_id = (
                    f"{split}::{case_id}::"
                    f"rev_{rev['revid']}"
                )

                matched = []

                for evidence in evidence_map.values():
                    if evidence_match(
                        evidence, text
                    ):
                        matched.append({
                            "evidence": evidence,
                            "evidence_sha256": sha(
                                norm(evidence)
                            ),
                        })

                node = {
                    "node_id": node_id,
                    "revision_id": str(
                        rev["revid"]
                    ),
                    "parent_revision_id": str(
                        rev.get("parentid", "")
                    ),
                    "timestamp": rev["timestamp"],
                    "pageid": rev["pageid"],
                    "title": rev["title"],
                    "content_sha256": sha(
                        rev["content"]
                    ),
                    "matched_evidence": matched,
                    "matched_evidence_count": len(
                        matched
                    ),
                    "review_status": "UNREVIEWED",
                    "unsupported_status": "UNKNOWN",
                }

                nodes.append(node)

                if j > 0:
                    prev = revisions[j - 1]

                    verified = (
                        str(
                            rev.get("parentid")
                        )
                        == str(prev["revid"])
                        and rev["pageid"]
                        == prev["pageid"]
                        and prev["timestamp"]
                        < rev["timestamp"]
                    )

                    before_text = clean_wiki(
                        prev["content"]
                    )

                    edges.append({
                        "source": nodes[j - 1][
                            "node_id"
                        ],
                        "target": node_id,
                        "relation": (
                            "WIKIPEDIA_PARENT_REVISION"
                        ),
                        "verified": verified,
                        "diff_excerpt": diff_summary(
                            before_text,
                            text,
                        ),
                        "mutation_support": "UNKNOWN",
                    })

            chain_verified = (
                len(nodes) >= 3
                and all(
                    e["verified"]
                    for e in edges
                )
            )

            claim_values = sorted({
                p["claim"]
                for p in case_pairs
            })

            chain_id = (
                f"{split}::{case_id}"
            )

            chain = {
                "chain_id": chain_id,
                "split": split,
                "case_id": case_id,
                "claim_values": claim_values,
                "page": case.get("page"),
                "num_nodes": len(nodes),
                "num_edges": len(edges),
                "is_verified_revision_chain": (
                    chain_verified
                ),
                "is_propagation_dag": False,
                "origin_label": "UNKNOWN",
                "origin_node_ids": None,
                "nodes": nodes,
                "edges": edges,
            }

            chains.append(chain)

            # Review one row per transition.
            # Reviewer must inspect the actual diff
            # and independent supporting evidence.
            for j, edge in enumerate(edges):
                review_rows.append({
                    "chain_id": chain_id,
                    "split": split,
                    "case_id": case_id,
                    "claim": (
                        claim_values[0]
                        if len(claim_values) == 1
                        else ""
                    ),
                    "source_node": edge["source"],
                    "target_node": edge["target"],
                    "source_revision": nodes[j][
                        "revision_id"
                    ],
                    "target_revision": nodes[j + 1][
                        "revision_id"
                    ],
                    "source_time": nodes[j][
                        "timestamp"
                    ],
                    "target_time": nodes[j + 1][
                        "timestamp"
                    ],
                    "diff_excerpt": " | ".join(
                        edge["diff_excerpt"]
                    ),
                    "label": "UNKNOWN",
                    "evidence_url": "",
                    "reviewer": "",
                    "review_notes": "",
                })

            print(
                "  Versions:",
                len(nodes),
            )

            print(
                "  Verified chain:",
                chain_verified,
            )

            print(
                "  Evidence matches:",
                [
                    n["matched_evidence_count"]
                    for n in nodes
                ],
            )

        except Exception as exc:
            failures.append({
                "split": split,
                "case_id": case_id,
                "error": str(exc),
            })

            print(
                "  ERROR:",
                str(exc),
                flush=True,
            )

        # Save progress after every case.
        write_jsonl(
            out / "revision_chains.jsonl",
            chains,
        )

        write_jsonl(
            out / "failures.jsonl",
            failures,
        )

    fields = [
        "chain_id",
        "split",
        "case_id",
        "claim",
        "source_node",
        "target_node",
        "source_revision",
        "target_revision",
        "source_time",
        "target_time",
        "diff_excerpt",
        "label",
        "evidence_url",
        "reviewer",
        "review_notes",
    ]

    with (
        out / "adjudication_template.csv"
    ).open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(review_rows)

    summary = {
        "cases_attempted": len(eligible),
        "chains_built": len(chains),
        "verified_3plus_revision_chains": sum(
            c["is_verified_revision_chain"]
            for c in chains
        ),
        "total_revision_nodes": sum(
            len(c["nodes"])
            for c in chains
        ),
        "total_revision_edges": sum(
            len(c["edges"])
            for c in chains
        ),
        "verified_parent_edges": sum(
            e["verified"]
            for c in chains
            for e in c["edges"]
        ),
        "verified_propagation_dags": 0,
        "verified_first_unsupported_origins": 0,
        "failed_cases": len(failures),
    }

    (out / "summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("STEP 99C CHAIN SUMMARY")
    print("=" * 75)

    for k, v in summary.items():
        print(f"{k}: {v}")

    print("\n[DONE] Step 99C chain extraction.")


if __name__ == "__main__":
    main()
