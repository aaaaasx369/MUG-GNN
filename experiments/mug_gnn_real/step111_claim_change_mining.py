#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 111: Claim-Oriented Revision Mining

Input:
  Step 99C revision_chains.jsonl
  Step 110 cached Wikipedia revisions

Outputs:
  step111/all_transition_candidates.csv
  step111/review_priority.csv
  step111/recovery_failures.csv (if any)
  step111/summary.json

Important:
  Change detection is heuristic.
  Candidate classification is NOT a truth label.
  No automatic unsupported-origin Gold assignment.
"""

import argparse
import csv
import difflib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import step110_recover_wikipedia_revisions as step110


ROOT = Path("outputs/mug_gnn_real")
OUT = ROOT / "step111"
CACHE = ROOT / "step110/revision_cache"
CHAINS = ROOT / "step99c/revision_chains.jsonl"


TOKEN_RE = re.compile(
    r"\d[\d,]*(?:\.\d+)?"
    r"|[A-Za-z]+(?:[-'][A-Za-z]+)*"
    r"|[^\w\s]",
    re.UNICODE,
)

NUMBER_RE = re.compile(
    r"(?<!\w)\d[\d,]*(?:\.\d+)?"
)


def save_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)


def flatten_strings(value):
    result = []

    if isinstance(value, str):
        if value.strip():
            result.append(value.strip())

    elif isinstance(value, (int, float)):
        result.append(str(value))

    elif isinstance(value, list):
        for item in value:
            result.extend(flatten_strings(item))

    elif isinstance(value, dict):
        for item in value.values():
            result.extend(flatten_strings(item))

    return result


def normalize(text):
    """
    Lightweight Wikitext normalization.

    The raw original remains in cache.
    This normalization is for ranking only.
    """

    text = re.sub(
        r"<!--.*?-->",
        " ",
        text,
        flags=re.S,
    )

    text = re.sub(
        r"<ref\b[^>]*>.*?</ref\s*>",
        " ",
        text,
        flags=re.S | re.I,
    )

    text = re.sub(
        r"<ref\b[^>]*/>",
        " ",
        text,
        flags=re.I,
    )

    text = re.sub(
        r"\[\[(?:File|Image):[^\]]+\]\]",
        " ",
        text,
        flags=re.I,
    )

    text = re.sub(
        r"\{\{[^{}]{0,300}\}\}",
        " ",
        text,
    )

    # Keep display text of simple wiki links.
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
        r"'{2,}",
        "",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def tokens(text):
    return TOKEN_RE.findall(text)


def word_diff(before, after):
    a = tokens(normalize(before))
    b = tokens(normalize(after))

    matcher = difflib.SequenceMatcher(
        None,
        a,
        b,
        autojunk=True,
    )

    removed = []
    added = []

    for tag, i1, i2, j1, j2 in (
        matcher.get_opcodes()
    ):
        if tag in ("delete", "replace"):
            removed.extend(a[i1:i2])

        if tag in ("insert", "replace"):
            added.extend(b[j1:j2])

    return (
        " ".join(removed),
        " ".join(added),
    )


def number_set(text):
    return {
        x.replace(",", "")
        for x in NUMBER_RE.findall(text)
    }


def source_links(text):
    urls = re.findall(
        r"https?://[^\s<>{}\[\]|]+",
        text,
    )

    return {
        url.rstrip(".,;:'\")")
        for url in urls
    }


def claim_matching(before, after, values):
    matches = []

    before_norm = normalize(before).lower()
    after_norm = normalize(after).lower()

    for value in values:
        v = normalize(value).lower()

        if len(v) < 5:
            continue

        if v in before_norm or v in after_norm:
            matches.append(value[:160])

    return matches[:8]


def classify(
    raw_before,
    raw_after,
    removed,
    added,
):
    if not raw_before or not raw_after:
        return "CONTENT_UNAVAILABLE", 0

    if raw_before == raw_after:
        return "NO_CHANGE", 0

    before_clean = normalize(raw_before)
    after_clean = normalize(raw_after)

    if before_clean == after_clean:
        return "FORMATTING_ONLY", 0

    old_nums = number_set(removed)
    new_nums = number_set(added)

    new_refs = (
        source_links(raw_after)
        - source_links(raw_before)
    )

    changed_words = (
        len(re.findall(r"[A-Za-z]", removed))
        + len(re.findall(r"[A-Za-z]", added))
    )

    if old_nums != new_nums and (
        old_nums or new_nums
    ):
        return "NUMERIC_CHANGE", 5

    if changed_words >= 20:
        return "SUBSTANTIVE_TEXT_CANDIDATE", 3

    if new_refs:
        return "SOURCE_CHANGE", 2

    if changed_words > 0:
        return "SHORT_TEXT_CHANGE", 1

    return "FORMATTING_OR_PUNCTUATION", 0


def recover_missing(chains, args):
    ids = sorted({
        str(node["revision_id"])
        for chain in chains
        for node in chain.get("nodes", [])
        if str(
            node.get("revision_id", "")
        ).isdigit()
    }, key=int)

    recovered = {}
    missing = []

    for rid in ids:
        cached = step110.read_cache(
            rid, CACHE
        )

        if cached is None:
            missing.append(rid)
        else:
            recovered[rid] = cached

    print(
        f"[CACHE] recovered={len(recovered)} "
        f"missing={len(missing)}",
        flush=True,
    )

    failures = []

    if args.offline:
        return recovered, [
            {
                "revision_id": rid,
                "reason": "Offline mode"
            }
            for rid in missing
        ]

    # Retry individually, so a failed revision
    # cannot cause its entire batch to fail.
    for index, rid in enumerate(missing, 1):

        success = False
        last_error = ""

        for attempt in range(3):
            try:
                found = step110.fetch_batch(
                    [rid],
                    args.user_agent,
                    args.timeout,
                )

                revision = found.get(rid)

                if revision is None:
                    last_error = (
                        "No accessible content returned"
                    )
                    break

                step110.save_cache(
                    revision,
                    CACHE,
                )

                recovered[rid] = revision
                success = True
                break

            except Exception as e:
                last_error = str(e)[:300]
                time.sleep(
                    1.5 * (attempt + 1)
                )

        if not success:
            failures.append({
                "revision_id": rid,
                "reason": last_error,
            })

        print(
            f"[RECOVERY] {index}/{len(missing)} "
            f"success={success}",
            flush=True,
        )

        time.sleep(args.pause)

    return recovered, failures


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--offline",
        action="store_true",
    )

    p.add_argument(
        "--timeout",
        type=int,
        default=20,
    )

    p.add_argument(
        "--pause",
        type=float,
        default=0.5,
    )

    p.add_argument(
        "--user-agent",
        default=(
            "MUG-GNN-Research/0.2 "
            "(academic historical revision analysis)"
        ),
    )

    args = p.parse_args()

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    chains = step110.read_chains(
        CHAINS
    )

    recovered, failures = recover_missing(
        chains,
        args,
    )

    if failures:
        save_csv(
            OUT / "recovery_failures.csv",
            failures,
        )

    all_rows = []

    for chain in chains:
        cid = chain.get("chain_id", "")
        title = step110.get_title(chain)

        values = flatten_strings(
            chain.get("claim_values", [])
        )

        nodes = chain.get("nodes", [])

        for ordinal in range(
            1, len(nodes)
        ):
            prev = nodes[ordinal - 1]
            curr = nodes[ordinal]

            prev_id = str(
                prev.get("revision_id", "")
            )

            curr_id = str(
                curr.get("revision_id", "")
            )

            a = recovered.get(prev_id)
            b = recovered.get(curr_id)

            before = (
                a.get("content", "")
                if a else ""
            )

            after = (
                b.get("content", "")
                if b else ""
            )

            removed, added = word_diff(
                before,
                after,
            )

            category, weight = classify(
                before,
                after,
                removed,
                added,
            )

            matches = claim_matching(
                before,
                after,
                values,
            )

            original_evidence = (
                curr.get("matched_evidence", [])
            )

            # Original matched_evidence is metadata,
            # not independently verified support.
            evidence_count = (
                len(original_evidence)
                if isinstance(
                    original_evidence,
                    list,
                )
                else int(
                    bool(original_evidence)
                )
            )

            refs_added = sorted(
                source_links(after)
                - source_links(before)
            ) if before and after else []

            score = (
                weight
                + min(3, len(matches) * 2)
                + min(2, len(refs_added))
                + int(evidence_count > 0)
            )

            all_rows.append({
                "chain_id": cid,
                "title": title,
                "ordinal": ordinal,
                "previous_revision": prev_id,
                "current_revision": curr_id,
                "timestamp": (
                    curr.get("timestamp", "")
                ),
                "category": category,
                "priority_score": score,
                "original_claim_values": (
                    " | ".join(values)[:500]
                ),
                "claim_value_matches": (
                    " | ".join(matches)
                ),
                "original_matched_evidence_count": (
                    evidence_count
                ),
                "old_phrase_excerpt": (
                    removed[:550]
                ),
                "new_phrase_excerpt": (
                    added[:550]
                ),
                "new_source_urls_unverified": (
                    " | ".join(refs_added[:5])
                ),
                "revision_url": (
                    "https://en.wikipedia.org/"
                    "w/index.php?oldid="
                    + curr_id
                ),
                "diff_url": (
                    "https://en.wikipedia.org/"
                    "w/index.php?diff="
                    + curr_id
                    + "&oldid="
                    + prev_id
                ),
                "review_label": "",
                "source_checked": "",
                "review_notes": "",
            })

    all_rows.sort(
        key=lambda r: (
            -r["priority_score"],
            r["chain_id"],
            r["ordinal"],
        )
    )

    # Select top candidates per chain,
    # without claiming unsupported gold.
    groups = defaultdict(list)

    for row in all_rows:
        if row["category"] in {
            "CONTENT_UNAVAILABLE",
            "NO_CHANGE",
            "FORMATTING_ONLY",
            "FORMATTING_OR_PUNCTUATION",
        }:
            continue

        groups[row["chain_id"]].append(
            row
        )

    priority = []

    for cid, rows in sorted(groups.items()):
        priority.extend(
            rows[:3]
        )

    priority.sort(
        key=lambda r: (
            -r["priority_score"],
            r["chain_id"],
        )
    )

    save_csv(
        OUT / "all_transition_candidates.csv",
        all_rows,
    )

    save_csv(
        OUT / "review_priority.csv",
        priority,
    )

    counts = Counter(
        r["category"]
        for r in all_rows
    )

    summary = {
        "chains": len(chains),
        "revisions_recovered": len(recovered),
        "revisions_missing_after_retry": (
            len(failures)
        ),
        "total_transitions": len(all_rows),
        "categories": dict(counts),
        "priority_candidates": len(priority),
        "verified_unsupported_revisions": 0,
        "verified_propagation_origins": 0,
        "note": (
            "Prioritization is heuristic; "
            "not factual verification."
        ),
    }

    (OUT / "summary.json").write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 75)
    print("STEP 111 — CLAIM CHANGE MINING")
    print("=" * 75)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print()
    print("TOP 10 CANDIDATES")

    for r in priority[:10]:
        print()
        print(
            r["title"],
            "|",
            r["category"],
            "| score",
            r["priority_score"],
        )
        print(
            "Old:",
            r["old_phrase_excerpt"][:180],
        )
        print(
            "New:",
            r["new_phrase_excerpt"][:180],
        )
        print(
            "Diff:",
            r["diff_url"],
        )

    print()
    print(
        "[DONE] STEP 111 COMPLETE"
    )


if __name__ == "__main__":
    main()
