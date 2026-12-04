#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import difflib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import mwparserfromhell


BASE = Path("outputs/mug_gnn_real/step99c")
CHAIN_FILE = BASE / "revision_chains.jsonl"
CACHE = BASE / "wiki_cache"

OUTPUT = BASE / "review_candidates.csv"
REPORT = BASE / "priority_review.txt"

PRIORITY_CASES = {
    "5ebbf32ac9e77c0009294e95": "Birth-year reversal",
    "5ebbf32bc9e77c00092951e6": "Historical-date reversal",
    "5ea2d97dc9e77c0009cdae67": "Suspected entity substitution",
}

STOPWORDS = {
    "the", "a", "an", "is", "was", "are", "were",
    "of", "to", "in", "on", "and", "or", "for",
    "with", "by", "at", "from", "that", "than",
    "more", "less", "under", "over", "has",
    "had", "have", "after", "before", "he",
    "she", "it", "they", "his", "her", "their",
}


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()
    text = re.sub(r"[^\w]+", " ", text)
    return " ".join(text.split())


def tokens(text):
    return normalize(text).split()


def clean_wiki(raw):
    try:
        return mwparserfromhell.parse(raw).strip_code(
            normalize=True,
            collapse=True,
        )
    except Exception:
        return raw


def load_revision(revid):
    candidates = [
        CACHE / f"revision_{revid}.json",
        Path("outputs/mug_gnn_real/step99b/wiki_cache")
        / f"revision_{revid}.json",
    ]

    for path in candidates:
        if path.exists():
            obj = json.loads(
                path.read_text(encoding="utf-8")
            )
            return obj.get("content") or ""

    raise FileNotFoundError(
        f"Revision cache missing: {revid}"
    )


def relevant_words(claims):
    result = set()

    for claim in claims:
        result.update(
            w for w in tokens(claim)
            if w not in STOPWORDS and len(w) >= 3
        )

    return result


def text_diff(before, after, claim_words):
    old = tokens(before)
    new = tokens(after)

    matcher = difflib.SequenceMatcher(
        None, old, new, autojunk=False
    )

    edits = []
    changed_words = set()

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        left = old[i1:i2]
        right = new[j1:j2]

        changed_words.update(left)
        changed_words.update(right)

        edits.append({
            "operation": tag,
            "before": " ".join(left[:35]),
            "after": " ".join(right[:35]),
        })

    overlap = claim_words & changed_words

    return edits, overlap


def window_match(before, after, claims):
    # Lexical similarity indicator only.
    # Never interpreted as evidence support.
    words = relevant_words(claims)

    if not words:
        return 0

    old = set(tokens(before))
    new = set(tokens(after))

    return len(words & (old | new))


def main():
    if not CHAIN_FILE.exists():
        raise FileNotFoundError(CHAIN_FILE)

    chains = [
        json.loads(line)
        for line in CHAIN_FILE.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    rows = []
    errors = []

    for chain in chains:
        cid = chain["chain_id"]
        case_id = chain["case_id"]
        claims = chain.get("claim_values", [])
        claim_words = relevant_words(claims)

        texts = []
        revisions = chain["nodes"]

        try:
            for node in revisions:
                raw = load_revision(
                    node["revision_id"]
                )
                texts.append(clean_wiki(raw))
        except Exception as exc:
            errors.append({
                "chain_id": cid,
                "error": str(exc),
            })
            continue

        for i, edge in enumerate(chain["edges"]):
            old = texts[i]
            new = texts[i + 1]

            edits, overlap = text_diff(
                old, new, claim_words
            )

            # Detect A -> B -> A approximately,
            # by comparing the neighboring complete
            # cleaned revisions.
            reverted_next = False

            if i + 2 < len(texts):
                a = normalize(old)
                b = normalize(new)
                c = normalize(texts[i + 2])

                if a and b and c and a != b:
                    reverted_next = a == c

            priority = 0
            reasons = []

            if case_id in PRIORITY_CASES:
                priority += 100
                reasons.append(
                    PRIORITY_CASES[case_id]
                )

            if overlap:
                priority += min(
                    30, len(overlap) * 5
                )
                reasons.append("Claim token overlap")

            if reverted_next:
                priority += 35
                reasons.append("Exact subsequent revert")

            if edits:
                priority += 5

            if not edits:
                reasons.append(
                    "No rendered-text changes detected"
                )

            source_revision = revisions[i][
                "revision_id"
            ]
            target_revision = revisions[i + 1][
                "revision_id"
            ]

            diff_url = (
                "https://en.wikipedia.org/w/index.php?"
                f"diff={target_revision}"
                f"&oldid={source_revision}"
            )

            preview = " | ".join(
                f"{e['operation']}: "
                f"{e['before'][:120]} "
                f"=> {e['after'][:120]}"
                for e in edits[:8]
            )

            rows.append({
                "chain_id": cid,
                "case_id": case_id,
                "page": chain.get("page", ""),
                "claims": " || ".join(claims),
                "edge_index": i + 1,
                "source_node": edge["source"],
                "target_node": edge["target"],
                "source_revision": source_revision,
                "target_revision": target_revision,
                "diff_url": diff_url,
                "priority_score": priority,
                "priority_reasons": "; ".join(
                    reasons
                ),
                "changed_claim_words": ", ".join(
                    sorted(overlap)
                ),
                "exact_next_revert": reverted_next,
                "edit_count": len(edits),
                "diff_preview": preview,
                "label": "UNKNOWN",
                "evidence_url": "",
                "reviewer": "",
                "review_notes": "",
            })

    rows.sort(
        key=lambda r: (
            -r["priority_score"],
            r["chain_id"],
            r["edge_index"],
        )
    )

    if rows:
        with OUTPUT.open(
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

    lines = [
        "=" * 75,
        "STEP 99C — CLAIM-AWARE MUTATION REVIEW",
        "=" * 75,
        f"Total chains: {len(chains)}",
        f"Edges reviewed by script: {len(rows)}",
        f"Cache errors: {len(errors)}",
        "",
        "IMPORTANT: Candidate ranking is NOT a Gold Label.",
        "All support labels remain UNKNOWN.",
        "",
    ]

    for rank, row in enumerate(rows[:30], 1):
        lines.extend([
            "=" * 75,
            f"RANK {rank} | Score {row['priority_score']}",
            f"Page: {row['page']}",
            f"Case: {row['case_id']}",
            f"Edge: {row['edge_index']}",
            f"Revision: {row['source_revision']} "
            f"-> {row['target_revision']}",
            f"Reason: {row['priority_reasons']}",
            f"Claim: {row['claims']}",
            f"Diff URL: {row['diff_url']}",
            f"Change: {row['diff_preview'][:1600]}",
            "",
        ])

    if errors:
        lines.append("CACHE ERRORS:")
        lines.extend(str(x) for x in errors)

    REPORT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n".join(lines))

    print("\n========== OUTPUT ==========")
    print(OUTPUT)
    print(REPORT)

    print("\n[DONE] Candidate review prepared.")


if __name__ == "__main__":
    main()
