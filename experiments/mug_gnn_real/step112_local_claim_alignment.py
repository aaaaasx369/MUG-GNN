#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 112: Local Claim Alignment

Inputs:
- Step 99C revision_chains.jsonl
- Step 110 cached Wikipedia Wikitext

Outputs:
- all_local_candidates.csv
- review_priority.csv
- transition_audit.csv
- summary.json

No unsupported or propagation-origin Gold is assigned.
"""

import argparse
import csv
import difflib
import gzip
import hashlib
import json
import re

from collections import Counter, defaultdict
from pathlib import Path


BASE = Path("outputs/mug_gnn_real")
INPUT = BASE / "step99c/revision_chains.jsonl"
CACHE = BASE / "step110/revision_cache"
OUT = BASE / "step112"

REF_RE = re.compile(
    r"<ref\b[^>]*>.*?</ref\s*>|<ref\b[^>]*/>",
    re.I | re.S,
)

URL_RE = re.compile(
    r"""https?://[^\s<>\]\[|{}"']+""",
    re.I,
)

NUM_RE = re.compile(
    r"(?<![\w])\d[\d,]*(?:\.\d+)?(?![\w])"
)

TAG_RE = re.compile(
    r"<[^>]{1,150}>"
)

SPACE_RE = re.compile(r"\s+")


def clean(text):
    text = re.sub(
        r"<!--.*?-->",
        " ",
        text,
        flags=re.S,
    )

    text = REF_RE.sub(" ", text)

    text = re.sub(
        r"\[\[(?:File|Image):[^\]]{0,500}\]\]",
        " ",
        text,
        flags=re.I,
    )

    text = re.sub(
        r"\{\{[^{}]{0,400}\}\}",
        " ",
        text,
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
        r"\[(https?://[^\s\]]+)\s+([^\]]+)\]",
        r"\2",
        text,
    )

    text = TAG_RE.sub(" ", text)

    text = text.replace("'''", "")
    text = text.replace("''", "")

    return SPACE_RE.sub(" ", text).strip()


def numbers(text):
    return [
        x.replace(",", "")
        for x in NUM_RE.findall(text)
    ]


def read_cached(revid, cache_dir):
    path = cache_dir / f"{revid}.json.gz"

    if not path.exists():
        return None

    try:
        with gzip.open(
            path,
            "rt",
            encoding="utf-8",
        ) as f:
            data = json.load(f)

        if str(data.get("revid")) != str(revid):
            return None

        if not isinstance(
            data.get("content"),
            str,
        ):
            return None

        return data

    except (
        OSError,
        ValueError,
        TypeError,
    ):
        return None


def lines_of(content):
    result = []

    for line_number, raw in enumerate(
        content.splitlines(), 1
    ):
        normalized = clean(raw)

        if len(normalized) < 12:
            continue

        result.append((
            line_number,
            raw,
            normalized,
        ))

    return result


def skeleton(text):
    text = NUM_RE.sub(
        "#",
        text.lower(),
    )

    return SPACE_RE.sub(
        " ", text
    ).strip()


def similarity(a, b):
    return difflib.SequenceMatcher(
        None,
        skeleton(a),
        skeleton(b),
        autojunk=False,
    ).ratio()


def local_numeric(old, new):
    old_values = set(numbers(old))
    new_values = set(numbers(new))

    removed = sorted(
        old_values - new_values
    )

    added = sorted(
        new_values - old_values
    )

    return removed, added


def words_changed(old, new):
    a = old.split()
    b = new.split()

    matcher = difflib.SequenceMatcher(
        None,
        a,
        b,
        autojunk=False,
    )

    removed = []
    added = []

    for op, i1, i2, j1, j2 in (
        matcher.get_opcodes()
    ):
        if op in ("delete", "replace"):
            removed.extend(a[i1:i2])

        if op in ("insert", "replace"):
            added.extend(b[j1:j2])

    return (
        " ".join(removed)[:300],
        " ".join(added)[:300],
    )


def refs_in_line(raw):
    urls = []

    # Restrict extraction to the changed line.
    # Do not borrow unrelated page references.

    for ref in REF_RE.findall(raw):
        for url in URL_RE.findall(ref):
            url = url.rstrip(".,;:)")

            if url not in urls:
                urls.append(url)

    return urls[:6]


def best_pairs(old_lines, new_lines):
    """
    Only align similar neighboring lines.

    Large insertions/deletions remain ambiguous.
    Do not use whole-document token matching
    to manufacture numeric replacements.
    """

    before = [
        row[2] for row in old_lines
    ]

    after = [
        row[2] for row in new_lines
    ]

    matcher = difflib.SequenceMatcher(
        None,
        before,
        after,
        autojunk=False,
    )

    pairs = []
    ambiguous = 0

    for op, i1, i2, j1, j2 in (
        matcher.get_opcodes()
    ):
        if op == "equal":
            continue

        old_block = old_lines[i1:i2]
        new_block = new_lines[j1:j2]

        if (
            op == "replace"
            and len(old_block) <= 12
            and len(new_block) <= 12
        ):
            available = set(
                range(len(new_block))
            )

            for old_row in old_block:
                ranked = sorted(
                    (
                        (
                            similarity(
                                old_row[2],
                                new_block[k][2],
                            ),
                            k,
                        )
                        for k in available
                    ),
                    reverse=True,
                )

                if not ranked:
                    continue

                score, k = ranked[0]

                if score >= 0.55:
                    pairs.append((
                        old_row,
                        new_block[k],
                        score,
                    ))

                    available.remove(k)

                else:
                    ambiguous += 1

            ambiguous += len(available)

        else:
            ambiguous += max(
                len(old_block),
                len(new_block),
            )

    return pairs, ambiguous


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


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default=str(INPUT),
    )

    parser.add_argument(
        "--cache",
        default=str(CACHE),
    )

    parser.add_argument(
        "--out",
        default=str(OUT),
    )

    parser.add_argument(
        "--top-per-chain",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_dir = Path(args.cache)

    chains = [
        json.loads(line)
        for line in Path(args.input)
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    rows = []
    status = []
    summary = Counter()

    for chain in chains:
        cid = chain.get("chain_id", "")

        page = chain.get("page", {})

        title = (
            page.get("title", "")
            if isinstance(page, dict)
            else str(page)
        )

        values = chain.get(
            "claim_values", []
        )

        nodes = chain.get("nodes", [])

        for ordinal in range(1, len(nodes)):
            previous = nodes[ordinal - 1]
            current = nodes[ordinal]

            prev_id = str(
                previous.get("revision_id", "")
            )

            curr_id = str(
                current.get("revision_id", "")
            )

            a = read_cached(
                prev_id, cache_dir
            )

            b = read_cached(
                curr_id, cache_dir
            )

            if not a or not b:
                status.append({
                    "chain_id": cid,
                    "title": title,
                    "ordinal": ordinal,
                    "revision_id": curr_id,
                    "status": "CONTENT_UNAVAILABLE",
                    "aligned_lines": 0,
                    "ambiguous_lines": 0,
                })

                summary["missing_transition"] += 1
                continue

            before = a["content"]
            after = b["content"]

            if before == after:
                status.append({
                    "chain_id": cid,
                    "title": title,
                    "ordinal": ordinal,
                    "revision_id": curr_id,
                    "status": "NO_CHANGE",
                    "aligned_lines": 0,
                    "ambiguous_lines": 0,
                })
                continue

            pairs, ambiguous = best_pairs(
                lines_of(before),
                lines_of(after),
            )

            status.append({
                "chain_id": cid,
                "title": title,
                "ordinal": ordinal,
                "revision_id": curr_id,
                "status": "EXAMINED",
                "aligned_lines": len(pairs),
                "ambiguous_lines": ambiguous,
            })

            summary[
                "ambiguous_unmatched_lines"
            ] += ambiguous

            for old_row, new_row, score in pairs:
                old_text = old_row[2]
                new_text = new_row[2]

                removed_numbers, added_numbers = (
                    local_numeric(
                        old_text,
                        new_text,
                    )
                )

                removed, added = words_changed(
                    old_text,
                    new_text,
                )

                if old_text == new_text:
                    continue

                if removed_numbers and added_numbers:
                    category = "NUMERIC_REPLACEMENT"

                elif removed_numbers or added_numbers:
                    category = "NUMBER_ADDED_OR_REMOVED"

                elif len(removed) + len(added) > 5:
                    category = "TEXT_CLAIM_CANDIDATE"

                else:
                    continue

                markup = bool(
                    re.match(
                        r"^\s*[{|!]",
                        new_row[1],
                    )
                )

                refs = refs_in_line(
                    new_row[1]
                )

                value_match = any(
                    value.lower()
                    in (
                        old_text + " " + new_text
                    ).lower()
                    for value in (
                        values
                        if isinstance(values, list)
                        else []
                    )
                    if (
                        isinstance(value, str)
                        and len(value) > 4
                    )
                )

                priority = (
                    (
                        5 if category
                        == "NUMERIC_REPLACEMENT"
                        else 3 if category
                        == "NUMBER_ADDED_OR_REMOVED"
                        else 1
                    )
                    + int(score > 0.85)
                    + int(bool(refs))
                    + 2 * int(value_match)
                    - 2 * int(markup)
                )

                key = (
                    f"{cid}|{prev_id}|{curr_id}|"
                    f"{old_row[0]}|{new_row[0]}"
                )

                candidate_id = hashlib.sha256(
                    key.encode()
                ).hexdigest()[:16]

                rows.append({
                    "candidate_id": candidate_id,
                    "chain_id": cid,
                    "title": title,
                    "ordinal": ordinal,
                    "previous_revision": prev_id,
                    "current_revision": curr_id,
                    "old_line": old_row[0],
                    "new_line": new_row[0],
                    "alignment_similarity": round(
                        score, 4
                    ),
                    "category": category,
                    "priority": priority,
                    "old_numbers": " | ".join(
                        removed_numbers
                    ),
                    "new_numbers": " | ".join(
                        added_numbers
                    ),
                    "old_change": removed,
                    "new_change": added,
                    "old_context": old_text[:650],
                    "new_context": new_text[:650],
                    "citation_urls_unverified": (
                        " | ".join(refs)
                    ),
                    "claim_value_match": int(
                        value_match
                    ),
                    "markup_line": int(markup),
                    "diff_url": (
                        "https://en.wikipedia.org/"
                        "w/index.php?diff="
                        + curr_id
                        + "&oldid="
                        + prev_id
                    ),
                    "reviewer_1": "",
                    "reviewer_1_label": "",
                    "reviewer_2": "",
                    "reviewer_2_label": "",
                    "source_url_verified": "",
                    "source_support_excerpt": "",
                    "support_status": "",
                    "origin_gold": "UNVERIFIED",
                })

    rows.sort(
        key=lambda r: (
            -r["priority"],
            -r["alignment_similarity"],
            r["chain_id"],
            r["ordinal"],
        )
    )

    by_chain = defaultdict(list)

    for row in rows:
        by_chain[
            row["chain_id"]
        ].append(row)

    top = [
        row
        for cid in sorted(by_chain)
        for row in by_chain[cid][
            :args.top_per_chain
        ]
    ]

    top.sort(
        key=lambda r: (
            -r["priority"],
            -r["alignment_similarity"],
        )
    )

    fields = (
        list(rows[0])
        if rows
        else [
            "candidate_id",
            "chain_id",
            "title",
            "category",
            "priority",
            "origin_gold",
        ]
    )

    write_csv(
        out / "all_local_candidates.csv",
        rows,
        fields,
    )

    write_csv(
        out / "review_priority.csv",
        top,
        fields,
    )

    write_csv(
        out / "transition_audit.csv",
        status,
        [
            "chain_id",
            "title",
            "ordinal",
            "revision_id",
            "status",
            "aligned_lines",
            "ambiguous_lines",
        ],
    )

    result = {
        "chains": len(chains),
        "transitions": len(status),
        "claim_candidates": len(rows),
        "review_priority": len(top),
        "categories": dict(
            Counter(
                x["category"] for x in rows
            )
        ),
        "transitions_missing_content": (
            summary["missing_transition"]
        ),
        "unmatched_lines_requiring_manual_review": (
            summary["ambiguous_unmatched_lines"]
        ),
        "verified_unsupported_gold": 0,
        "verified_propagation_origin_gold": 0,
        "note": (
            "Local text alignment and source URLs "
            "are candidates only. No external "
            "source support has been verified."
        ),
    }

    (
        out / "summary.json"
    ).write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 75)
    print("STEP 112 — LOCAL CLAIM ALIGNMENT")
    print("=" * 75)

    for k, v in result.items():
        print(f"{k}: {v}")

    print()
    print("TOP 10 CANDIDATES")

    for r in top[:10]:
        print()
        print(
            r["title"],
            "|",
            r["category"],
            "| priority",
            r["priority"],
            "| similarity",
            r["alignment_similarity"],
        )
        print("OLD:", r["old_change"][:130])
        print("NEW:", r["new_change"][:130])
        print("URL:", r["diff_url"])

    print("[DONE] STEP 112 COMPLETE")


if __name__ == "__main__":
    main()
