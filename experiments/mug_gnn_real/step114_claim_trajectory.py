#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import json
import re
import hashlib
import difflib
from pathlib import Path
from collections import defaultdict, Counter

SOURCE = Path(
    "outputs/mug_gnn_real/step112/"
    "all_local_candidates.csv"
)

OUT = Path("outputs/mug_gnn_real/step114")
OUT.mkdir(parents=True, exist_ok=True)

VOLATILE = [
    "rotten tomatoes",
    "metacritic",
    "approval rating",
    "based on",
    "reviews",
    "box office",
    "weekly chart",
]

NUMBER = re.compile(
    r"(?<!\w)\d[\d,]*(?:\.\d+)?(?!\w)"
)

SPACE = re.compile(r"\s+")


def normalize(text):
    text = NUMBER.sub("#", text.lower())
    text = re.sub(r"[^\w# ]", " ", text)
    return SPACE.sub(" ", text).strip()


def tokens(text):
    return set(normalize(text).split())


def similarity(a, b):
    x, y = tokens(a), tokens(b)

    overlap = (
        len(x & y) / len(x | y)
        if x and y else 0
    )

    sequence = difflib.SequenceMatcher(
        None,
        normalize(a)[:500],
        normalize(b)[:500],
        autojunk=False,
    ).ratio()

    return 0.6 * overlap + 0.4 * sequence


def single_value(text):
    items = [
        x.strip()
        for x in text.split("|")
        if x.strip()
    ]
    return items[0] if len(items) == 1 else None


def load():
    with SOURCE.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0]) if rows else []

    if not fields:
        return

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    source_rows = load()

    candidates = []

    for row in source_rows:

        if row.get("category") != "NUMERIC_REPLACEMENT":
            continue

        old = single_value(
            row.get("old_numbers", "")
        )
        new = single_value(
            row.get("new_numbers", "")
        )

        if not old or not new or old == new:
            continue

        context = (
            row.get("old_context", "")
            + " "
            + row.get("new_context", "")
        ).strip()

        low = context.lower()

        row = dict(row)
        row["_old"] = old
        row["_new"] = new
        row["_context"] = context
        row["_volatile"] = int(
            any(term in low for term in VOLATILE)
        )

        candidates.append(row)

    # Group by actual page/article, not by
    # candidate_id or individual revision.
    by_page = defaultdict(list)

    for row in candidates:
        by_page[row["title"]].append(row)

    trajectories = []

    for title, rows in sorted(by_page.items()):

        clusters = []

        # Greedy semantic clustering.
        # Cluster membership remains heuristic.
        for row in sorted(
            rows,
            key=lambda x: (
                -float(x["alignment_similarity"]),
                int(x["current_revision"]),
            ),
        ):
            best_cluster = None
            best_score = 0

            for cluster in clusters:
                score = max(
                    similarity(
                        row["_context"],
                        existing["_context"],
                    )
                    for existing in cluster
                )

                if score > best_score:
                    best_score = score
                    best_cluster = cluster

            if best_cluster is not None and best_score >= 0.72:
                best_cluster.append(row)
            else:
                clusters.append([row])

        for cluster in clusters:

            # The same revision can update several
            # lines of the same claim. Preserve every
            # candidate, but avoid double-counting
            # identical old->new changes.
            ordered = sorted(
                cluster,
                key=lambda x: (
                    int(x["current_revision"]),
                    int(x["ordinal"]),
                    x["candidate_id"],
                ),
            )

            changes = []
            seen = set()

            for row in ordered:
                key = (
                    row["current_revision"],
                    row["_old"],
                    row["_new"],
                )

                if key in seen:
                    continue

                seen.add(key)
                changes.append(row)

            if not changes:
                continue

            reversals = 0

            # Count consecutive A->B followed by
            # B->A in aligned claim transitions.
            for previous, current in zip(
                changes, changes[1:]
            ):
                if (
                    previous["_old"] == current["_new"]
                    and previous["_new"] == current["_old"]
                ):
                    reversals += 1

            # Do not merge inconsistent transitions
            # into an invented continuous timeline.
            discontinuities = sum(
                a["_new"] != b["_old"]
                for a, b in zip(
                    changes, changes[1:]
                )
            )

            revisions = [
                str(r["current_revision"])
                for r in changes
            ]

            sequence = (
                [changes[0]["_old"]]
                + [r["_new"] for r in changes]
            )

            is_volatile = any(
                r["_volatile"] for r in changes
            )

            score = (
                4 * reversals
                + 2 * (len(changes) >= 2)
                + max(
                    int(r["priority"])
                    for r in changes
                )
                - 3 * int(is_volatile)
                - 2 * discontinuities
            )

            raw_id = (
                title
                + "|"
                + "|".join(revisions)
                + "|"
                + "|".join(sequence)
            )

            trajectory_id = hashlib.sha256(
                raw_id.encode()
            ).hexdigest()[:16]

            trajectories.append({
                "trajectory_id": trajectory_id,
                "title": title,
                "num_changes": len(changes),
                "reversals": reversals,
                "discontinuities": discontinuities,
                "volatile_metric": int(is_volatile),
                "priority_score": score,
                "values_sequence": (
                    " -> ".join(sequence)
                ),
                "revision_ids": (
                    " | ".join(revisions)
                ),
                "candidate_ids": (
                    " | ".join(
                        r["candidate_id"]
                        for r in changes
                    )
                ),
                "diff_urls": (
                    " | ".join(
                        r["diff_url"]
                        for r in changes
                    )
                ),
                "source_urls_unverified": (
                    " | ".join(sorted({
                        url.strip()
                        for r in changes
                        for url in r.get(
                            "citation_urls_unverified", ""
                        ).split("|")
                        if url.strip()
                    }))
                ),
                "review_status": "UNREVIEWED",
                "unsupported_gold": "UNVERIFIED",
                "propagation_origin_gold": "UNVERIFIED",
                "claim_scope": "",
                "source_evidence": "",
                "review_notes": "",
            })

    trajectories.sort(
        key=lambda x: (
            -x["priority_score"],
            -x["reversals"],
            x["title"],
        )
    )

    write_csv(
        OUT / "claim_trajectories.csv",
        trajectories,
    )

    high_priority = [
        r for r in trajectories
        if (
            r["reversals"] > 0
            and r["volatile_metric"] == 0
            and r["discontinuities"] == 0
        )
    ]

    write_csv(
        OUT / "reversal_review_queue.csv",
        high_priority,
        fields=(
            list(trajectories[0])
            if trajectories else []
        ),
    )

    summary = {
        "input_local_candidates": len(source_rows),
        "single_value_numeric_replacements": (
            len(candidates)
        ),
        "claim_trajectories": len(trajectories),
        "reversal_trajectories": sum(
            r["reversals"] > 0
            for r in trajectories
        ),
        "high_priority_reversal_queue": (
            len(high_priority)
        ),
        "volatile_trajectories": sum(
            r["volatile_metric"] == 1
            for r in trajectories
        ),
        "verified_unsupported_gold": 0,
        "verified_propagation_origin_gold": 0,
        "limitations": (
            "Semantic clustering is heuristic. "
            "Multiple edits to the same fact may "
            "remain in separate clusters, and "
            "related facts may be merged. "
            "Revision IDs are used as an ordering "
            "proxy; the sequence must be checked "
            "against revision timestamps. "
            "No factual support is established."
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

    print("=" * 75)
    print("STEP 114 — CLAIM TRAJECTORY RECONSTRUCTION")
    print("=" * 75)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print()
    print("TOP TRAJECTORIES")

    for row in trajectories[:15]:
        print()
        print(
            row["title"],
            "| reversals:",
            row["reversals"],
            "| volatile:",
            row["volatile_metric"],
            "| discontinuities:",
            row["discontinuities"],
        )
        print(
            "VALUES:",
            row["values_sequence"]
        )
        print(
            "REVISIONS:",
            row["revision_ids"]
        )

    print()
    print("[DONE] STEP 114 COMPLETE")


if __name__ == "__main__":
    main()
