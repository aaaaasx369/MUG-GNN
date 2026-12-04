#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import collections
import difflib
import json
import random
import re
import time
import unicodedata
from pathlib import Path

import mwparserfromhell
import requests


API = "https://en.wikipedia.org/w/api.php"

TARGET_CASES = [
    "5ea2d97bc9e77c0009cda36d",
    "5ed4de07c9e77c000848a180",
]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\ufffd", " ")
    text = text.casefold()
    text = re.sub(r"[^\w]+", " ", text)
    return " ".join(text.split())


def clean_wikitext(text):
    try:
        parsed = mwparserfromhell.parse(text)
        return parsed.strip_code(
            normalize=True,
            collapse=True,
        )
    except Exception:
        return text


def get_segments(text):
    # Split the rendered-like text into lines and
    # sentence candidates. This is only a lexical
    # approximation, not a full MediaWiki renderer.
    segments = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        segments.append(line)

        for segment in re.split(r"(?<=[.!?])\s+", line):
            segment = segment.strip()
            if segment:
                segments.append(segment)

    return segments


def best_match(evidence, article_text):
    needle = normalize(evidence)

    if not needle:
        return {
            "score": 0.0,
            "exact": False,
            "matched_text": "",
        }

    haystack = normalize(article_text)

    if needle in haystack:
        return {
            "score": 1.0,
            "exact": True,
            "matched_text": evidence,
        }

    segments = get_segments(article_text)

    target_words = set(needle.split())
    candidates = []

    for segment in segments:
        norm = normalize(segment)

        if not norm:
            continue

        words = set(norm.split())

        if not words:
            continue

        overlap = len(target_words & words)

        # Cheap first-stage candidate filter.
        recall = overlap / max(1, len(target_words))

        if recall < 0.35:
            continue

        candidates.append((recall, segment))

    candidates.sort(
        key=lambda x: x[0],
        reverse=True,
    )

    best_score = 0.0
    best_text = ""

    for _, segment in candidates[:40]:
        candidate = normalize(segment)

        score = difflib.SequenceMatcher(
            None,
            needle,
            candidate,
            autojunk=False,
        ).ratio()

        if score > best_score:
            best_score = score
            best_text = segment

    return {
        "score": round(best_score, 5),
        "exact": False,
        "matched_text": best_text[:1000],
    }


class WikiClient:

    def __init__(self, cache_dir, delay=1.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.delay = delay
        self.session = requests.Session()

        self.session.headers.update({
            "User-Agent": (
                "MUGGNN-Research-Audit/0.1 "
                "(academic research; "
                "contact: research@example.org)"
            ),
            "Accept": "application/json",
        })

    def api_request(self, params):
        params = {
            "format": "json",
            "formatversion": 2,
            **params,
        }

        last_error = None

        for attempt in range(5):
            try:
                response = self.session.get(
                    API,
                    params=params,
                    timeout=45,
                )

                if response.status_code in {
                    429, 500, 502, 503, 504
                }:
                    raise requests.HTTPError(
                        f"HTTP {response.status_code}"
                    )

                response.raise_for_status()
                result = response.json()

                if "error" in result:
                    raise RuntimeError(
                        str(result["error"])
                    )

                time.sleep(self.delay)
                return result

            except (
                requests.RequestException,
                ValueError,
            ) as exc:
                last_error = exc
                time.sleep(min(30, 2 ** attempt + 1))

        raise RuntimeError(
            f"MediaWiki API failed: {last_error}"
        )

    def fetch_revision(self, revision_id):
        revision_id = str(revision_id)

        cache_file = (
            self.cache_dir /
            f"revision_{revision_id}.json"
        )

        if cache_file.exists():
            return json.loads(
                cache_file.read_text(encoding="utf-8")
            )

        data = self.api_request({
            "action": "query",
            "prop": "revisions",
            "revids": revision_id,
            "rvprop": "ids|timestamp|content",
            "rvslots": "main",
        })

        pages = data.get("query", {}).get(
            "pages", []
        )

        result = None

        for page in pages:
            for revision in page.get(
                "revisions", []
            ):
                if str(revision.get("revid")) != revision_id:
                    continue

                slots = revision.get("slots", {})
                main = slots.get("main", {})

                content = main.get("content", "")

                result = {
                    "revid": revision.get("revid"),
                    "parentid": revision.get("parentid"),
                    "timestamp": revision.get(
                        "timestamp"
                    ),
                    "pageid": page.get("pageid"),
                    "title": page.get("title"),
                    "content": content,
                    "content_model": main.get(
                        "contentmodel"
                    ),
                }

        if result is None:
            result = {
                "revid": revision_id,
                "missing": True,
            }

        cache_file.write_text(
            json.dumps(
                result,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        return result


def unique_cases(pairs, max_cases, seed):
    grouped = collections.defaultdict(list)

    for pair in pairs:
        if not pair.get("contrastive_eligible"):
            continue

        if not pair.get("wiki_revision_id"):
            continue

        key = (
            pair["split"],
            pair["case_id"],
        )
        grouped[key].append(pair)

    selected = []
    used = set()

    # Always inspect the two examples first.
    for target in TARGET_CASES:
        for key in sorted(grouped):
            if key[1] == target and key not in used:
                selected.append((key, grouped[key]))
                used.add(key)

    # Prioritize label flips that have both
    # SUPPORTS and REFUTES.
    remaining = []

    for key, values in grouped.items():
        if key in used:
            continue

        has_strong_transition = any(
            {p["gold_label_a"], p["gold_label_b"]}
            == {"SUPPORTS", "REFUTES"}
            for p in values
        )

        remaining.append(
            (key, values, has_strong_transition)
        )

    rng = random.Random(seed)
    rng.shuffle(remaining)

    remaining.sort(
        key=lambda x: not x[2]
    )

    selected.extend(
        (key, values)
        for key, values, _ in remaining
        [:max(0, max_cases - len(selected))]
    )

    return selected[:max_cases]


def analyze_case(key, pairs, client):
    split, case_id = key

    revision_ids = sorted({
        str(pair["wiki_revision_id"])
        for pair in pairs
    })

    if len(revision_ids) != 1:
        return {
            "split": split,
            "case_id": case_id,
            "status": "AMBIGUOUS_REVISION_IDS",
            "verified_origin": False,
            "pairs": [],
        }

    revision_id = revision_ids[0]

    target = client.fetch_revision(revision_id)

    if target.get("missing"):
        return {
            "split": split,
            "case_id": case_id,
            "revision_id": revision_id,
            "status": "REVISION_NOT_FOUND",
            "verified_origin": False,
            "pairs": [],
        }

    parentid = target.get("parentid")

    if not parentid:
        return {
            "split": split,
            "case_id": case_id,
            "revision_id": revision_id,
            "status": "PARENT_NOT_FOUND",
            "verified_origin": False,
            "pairs": [],
        }

    parent = client.fetch_revision(parentid)

    if parent.get("missing"):
        return {
            "split": split,
            "case_id": case_id,
            "revision_id": revision_id,
            "status": "PARENT_REVISION_NOT_FOUND",
            "verified_origin": False,
            "pairs": [],
        }

    # Check actual parent relation and timestamps.
    metadata_verified = (
        str(target["parentid"])
        == str(parent["revid"])
        and target.get("pageid")
        == parent.get("pageid")
        and bool(target.get("timestamp"))
        and bool(parent.get("timestamp"))
        and parent["timestamp"]
        < target["timestamp"]
    )

    parent_text = clean_wikitext(
        parent.get("content", "")
    )

    target_text = clean_wikitext(
        target.get("content", "")
    )

    all_evidence = {}

    for pair in pairs:
        all_evidence[pair["node_a"]] = (
            pair["evidence_a"]
        )

        all_evidence[pair["node_b"]] = (
            pair["evidence_b"]
        )

    matches = {}

    for node_id, evidence in all_evidence.items():
        matches[node_id] = {
            "parent": best_match(
                evidence,
                parent_text,
            ),
            "target": best_match(
                evidence,
                target_text,
            ),
        }

    pair_results = []

    for pair in pairs:
        a = pair["node_a"]
        b = pair["node_b"]

        ma = matches[a]
        mb = matches[b]

        # Both evidence strings must be found
        # exactly in opposite revisions.
        # Cross-matches are rejected to avoid
        # ambiguous chronology assignments.
        a_parent_b_target = (
            ma["parent"]["exact"]
            and mb["target"]["exact"]
            and not ma["target"]["exact"]
            and not mb["parent"]["exact"]
        )

        b_parent_a_target = (
            mb["parent"]["exact"]
            and ma["target"]["exact"]
            and not mb["target"]["exact"]
            and not ma["parent"]["exact"]
        )

        if (
            metadata_verified
            and a_parent_b_target
        ):
            alignment = "EXACT_PARENT_A_TARGET_B"
            before_node = a
            after_node = b

        elif (
            metadata_verified
            and b_parent_a_target
        ):
            alignment = "EXACT_PARENT_B_TARGET_A"
            before_node = b
            after_node = a

        else:
            alignment = "UNVERIFIED"
            before_node = None
            after_node = None

        pair_results.append({
            "pair_id": pair["pair_id"],
            "label_a": pair["gold_label_a"],
            "label_b": pair["gold_label_b"],
            "evidence_a": pair["evidence_a"],
            "evidence_b": pair["evidence_b"],
            "alignment": alignment,
            "verified_temporal_evidence_edge": (
                alignment != "UNVERIFIED"
            ),
            "before_node": before_node,
            "after_node": after_node,
            "match_a": ma,
            "match_b": mb,
            "first_unsupported_origin": "UNKNOWN",
        })

    verified_pair_count = sum(
        p["verified_temporal_evidence_edge"]
        for p in pair_results
    )

    status = (
        "TEMPORAL_EVIDENCE_ALIGNED"
        if verified_pair_count > 0
        else (
            "METADATA_ONLY"
            if metadata_verified
            else "METADATA_UNVERIFIED"
        )
    )

    return {
        "split": split,
        "case_id": case_id,
        "page": target.get("title"),
        "revision_id": revision_id,
        "parent_revision_id": parentid,
        "parent_timestamp": parent.get("timestamp"),
        "revision_timestamp": target.get(
            "timestamp"
        ),
        "metadata_verified": metadata_verified,
        "status": status,
        "verified_temporal_pair_count": (
            verified_pair_count
        ),
        "verified_origin": False,
        "origin_status": "UNKNOWN",
        "pairs": pair_results,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default=(
            "outputs/mug_gnn_real/step99/"
            "contrastive_pairs.jsonl"
        ),
    )

    parser.add_argument(
        "--output",
        default="outputs/mug_gnn_real/step99b",
    )

    parser.add_argument(
        "--max-cases",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
    )

    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    pairs = list(read_jsonl(args.input))

    cases = unique_cases(
        pairs,
        max_cases=args.max_cases,
        seed=args.seed,
    )

    client = WikiClient(
        cache_dir=output / "wiki_cache",
        delay=args.delay,
    )

    results = []

    print("=" * 72)
    print("MUG-GNN STEP 99B")
    print("REAL WIKIPEDIA REVISION VERIFICATION")
    print("=" * 72)

    for index, (key, values) in enumerate(
        cases, 1
    ):
        print(
            f"\n[{index}/{len(cases)}] "
            f"{key[0]}::{key[1]}",
            flush=True,
        )

        try:
            result = analyze_case(
                key,
                values,
                client,
            )

        except Exception as exc:
            result = {
                "split": key[0],
                "case_id": key[1],
                "status": "API_OR_PROCESSING_ERROR",
                "error": str(exc),
                "metadata_verified": False,
                "verified_origin": False,
                "pairs": [],
            }

        results.append(result)

        print(
            "  Status:",
            result["status"],
            flush=True,
        )

        if result.get("parent_timestamp"):
            print(
                "  Parent:",
                result["parent_revision_id"],
                result["parent_timestamp"],
            )

            print(
                "  Target:",
                result["revision_id"],
                result["revision_timestamp"],
            )

        verified_pairs = [
            p for p in result.get("pairs", [])
            if p["verified_temporal_evidence_edge"]
        ]

        print(
            "  Verified evidence alignments:",
            len(verified_pairs),
            flush=True,
        )

        for p in verified_pairs[:3]:
            print(
                "   ",
                p["alignment"],
                p["label_a"],
                "/",
                p["label_b"],
            )

        # Incremental checkpoint.
        write_jsonl(
            output / "revision_results.jsonl",
            results,
        )

    statuses = dict(
        collections.Counter(
            r["status"]
            for r in results
        )
    )

    verified_metadata = sum(
        bool(r.get("metadata_verified"))
        for r in results
    )

    verified_cases = sum(
        r["status"] == "TEMPORAL_EVIDENCE_ALIGNED"
        for r in results
    )

    verified_pairs = sum(
        r.get("verified_temporal_pair_count", 0)
        for r in results
    )

    summary = {
        "experiment": "MUG-GNN Step 99B",
        "cases_requested": args.max_cases,
        "cases_processed": len(results),
        "metadata_verified_cases": verified_metadata,
        "temporal_evidence_aligned_cases": (
            verified_cases
        ),
        "verified_temporal_evidence_pairs": (
            verified_pairs
        ),
        "verified_propagation_dags": 0,
        "verified_first_unsupported_origins": 0,
        "status_distribution": statuses,
        "important_distinction": (
            "A temporal evidence alignment proves "
            "an evidence change associated with a "
            "Wikipedia parent-child revision. "
            "It does not prove an unsupported "
            "mutation or propagation origin."
        ),
    }

    (output / "summary.json").write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("STEP 99B FINAL SUMMARY")
    print("=" * 72)

    for key, value in summary.items():
        if key == "important_distinction":
            continue

        print(f"{key}: {value}")

    print("\n[DONE] Step 99B complete.")


if __name__ == "__main__":
    main()
