#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 109B
Real Wikipedia revision-chain evidence preparation.

Modes:
  prepare:
      Inspect the local Step 99C revision chains.
      Extract observed version metadata and
      text transitions.
      Create human adjudication templates.

  finalize:
      Read completed review CSV.
      Require independent reviewer agreement.
      Require source evidence for unsupported claims.
      Verify that earlier transitions were reviewed.
      Export revision-level findings only.

No automatic first-unsupported gold labels.
No assumed social propagation edges.
No remote Wikipedia requests.
"""

import argparse
import csv
import difflib
import hashlib
import json
import re

from collections import Counter
from pathlib import Path


DEFAULT_INPUT = Path(
    "outputs/mug_gnn_real/step99c/"
    "revision_chains.jsonl"
)

DEFAULT_OUT = Path(
    "outputs/mug_gnn_real/step109b"
)

TEXT_KEYS = [
    "claim_text",
    "revision_text",
    "sentence",
    "claim",
    "statement",
    "content",
    "text",
    "snippet",
    "wikitext",
    "body",
]

ID_KEYS = [
    "revid",
    "rev_id",
    "revision_id",
    "revisionid",
    "oldid",
    "id",
]

TIME_KEYS = [
    "timestamp",
    "revision_timestamp",
    "rev_timestamp",
    "time",
    "date",
]

TITLE_KEYS = [
    "page_title",
    "title",
    "article",
    "page",
    "entity",
    "subject",
]

NODE_KEYS = [
    "revisions",
    "nodes",
    "revision_chain",
    "chain",
    "history",
    "entries",
    "versions",
]

VALID = {
    "SUPPORTED",
    "UNSUPPORTED",
    "INSUFFICIENT_EVIDENCE",
}


def short_hash(value):
    return hashlib.sha256(
        str(value).encode("utf-8")
    ).hexdigest()[:14]


def scalar(value):
    return isinstance(
        value,
        (str, int, float),
    )


def field(record, keys):
    """
    Read direct keys first, then one nested level.
    Do not invent missing source text.
    """

    if not isinstance(record, dict):
        return ""

    for key in keys:
        value = record.get(key)
        if scalar(value) and str(value).strip():
            return str(value).strip()

    for nested in record.values():
        if not isinstance(nested, dict):
            continue
        for key in keys:
            value = nested.get(key)
            if scalar(value) and str(value).strip():
                return str(value).strip()

    return ""


def candidate_lists(obj, path="root", depth=0):
    """
    Discover list-of-dict revision structures.
    Supports several common JSONL schemas.
    """

    if depth > 5:
        return []

    candidates = []

    if isinstance(obj, dict):
        for key, val in obj.items():

            if isinstance(val, list):
                if (
                    len(val) >= 2
                    and all(
                        isinstance(x, dict)
                        for x in val
                    )
                ):
                    matched = sum(
                        bool(
                            field(
                                x,
                                ID_KEYS + TIME_KEYS + TEXT_KEYS
                            )
                        )
                        for x in val
                    )

                    if matched:
                        priority = (
                            100
                            if key in NODE_KEYS
                            else 0
                        )

                        candidates.append((
                            priority + matched,
                            f"{path}.{key}",
                            val,
                        ))

                for i, child in enumerate(val[:5]):
                    if isinstance(child, (dict, list)):
                        candidates.extend(
                            candidate_lists(
                                child,
                                f"{path}.{key}[{i}]",
                                depth + 1,
                            )
                        )

            elif isinstance(val, dict):
                candidates.extend(
                    candidate_lists(
                        val,
                        f"{path}.{key}",
                        depth + 1,
                    )
                )

    elif isinstance(obj, list):
        for i, child in enumerate(obj[:5]):
            candidates.extend(
                candidate_lists(
                    child,
                    f"{path}[{i}]",
                    depth + 1,
                )
            )

    return candidates


def extract_nodes(record):
    candidates = candidate_lists(record)

    if not candidates:
        return [], "NO_REVISION_NODE_LIST"

    candidates.sort(
        key=lambda x: (
            x[0],
            len(x[2]),
        ),
        reverse=True,
    )

    _, path, nodes = candidates[0]

    return nodes, path


def read_jsonl(path):
    records = []

    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                raise RuntimeError(
                    f"Invalid JSON at line {line_number}"
                ) from e

            records.append(record)

    return records


def excerpt(value, limit=400):
    value = re.sub(
        r"\s+",
        " ",
        str(value),
    ).strip()

    return value[:limit]


def extract_delta(before, after):
    """
    A bounded textual diff.
    Not a semantic entailment judgement.
    """

    if not before or not after:
        return "", "TEXT_MISSING"

    if before == after:
        return "", "NO_TEXT_CHANGE"

    old = before.splitlines()
    new = after.splitlines()

    delta = list(
        difflib.unified_diff(
            old,
            new,
            n=1,
            lineterm="",
        )
    )

    added = [
        x[1:]
        for x in delta
        if x.startswith("+")
        and not x.startswith("+++")
    ]

    if not added:
        # Some records store text as one line.
        matcher = difflib.SequenceMatcher(
            None,
            before,
            after,
            autojunk=False,
        )

        added = [
            after[j1:j2]
            for op, i1, i2, j1, j2
            in matcher.get_opcodes()
            if op in ("replace", "insert")
        ]

    return (
        excerpt(" | ".join(added), 600),
        "TEXT_CHANGED",
    )


def prepare(source, out):

    records = read_jsonl(source)

    print(
        "[INFO] Input chain records:",
        len(records)
    )

    transitions = []
    inventory = []
    schema = []

    for index, record in enumerate(records):

        if not isinstance(record, dict):
            record = {
                "raw_record": record
            }

        chain_id = field(
            record,
            ["chain_id", "case_id", "id"],
        ) or f"chain_{index:04d}"

        title = field(
            record,
            TITLE_KEYS,
        )

        nodes, location = extract_nodes(record)

        inventory.append({
            "chain_id": chain_id,
            "title": title,
            "node_count": len(nodes),
            "node_location": location,
            "has_extractable_nodes": int(
                len(nodes) >= 2
            ),
        })

        if index < 5:
            schema.append({
                "chain_id": chain_id,
                "top_level_keys": (
                    list(record.keys())
                ),
                "detected_node_location": location,
                "first_node_keys": (
                    list(nodes[0].keys())
                    if nodes else []
                ),
            })

        if len(nodes) < 2:
            continue

        normalized = []

        for j, node in enumerate(nodes):
            normalized.append({
                "ordinal": j,
                "revision_id": field(
                    node,
                    ID_KEYS,
                ),
                "timestamp": field(
                    node,
                    TIME_KEYS,
                ),
                "text": field(
                    node,
                    TEXT_KEYS,
                ),
                "parent_revision_id": field(
                    node,
                    [
                        "parentid",
                        "parent_id",
                        "parent_revision_id",
                    ],
                ),
            })

        for j in range(1, len(normalized)):

            prev = normalized[j - 1]
            curr = normalized[j]

            delta, status = extract_delta(
                prev["text"],
                curr["text"],
            )

            transition_id = short_hash(
                (
                    chain_id,
                    prev["revision_id"],
                    curr["revision_id"],
                    j,
                )
            )

            revision_link = ""

            # This is a proposed Wikipedia permalink.
            # It has NOT been fetched or verified.
            if curr["revision_id"].isdigit():
                revision_link = (
                    "https://en.wikipedia.org/"
                    "w/index.php?oldid="
                    + curr["revision_id"]
                )

            transitions.append({
                "transition_id": transition_id,
                "chain_id": chain_id,
                "title": title,
                "ordinal": j,
                "prev_revision_id": (
                    prev["revision_id"]
                ),
                "revision_id": (
                    curr["revision_id"]
                ),
                "prev_timestamp": (
                    prev["timestamp"]
                ),
                "timestamp": (
                    curr["timestamp"]
                ),
                "parent_revision_id": (
                    curr["parent_revision_id"]
                ),
                "proposed_revision_url_unverified": (
                    revision_link
                ),
                "text_status": status,
                "prev_text_excerpt": excerpt(
                    prev["text"]
                ),
                "new_text_excerpt": excerpt(
                    curr["text"]
                ),
                "added_excerpt": delta,
                "prev_text_hash": (
                    short_hash(prev["text"])
                    if prev["text"] else ""
                ),
                "new_text_hash": (
                    short_hash(curr["text"])
                    if curr["text"] else ""
                ),
            })

    write_csv(
        out / "chain_inventory.csv",
        inventory,
    )

    if transitions:
        write_csv(
            out / "revision_transitions.csv",
            transitions,
        )

    review_rows = []

    for t in transitions:
        review_rows.append({
            **t,
            "reviewer_1": "",
            "reviewer_1_label": "",
            "reviewer_2": "",
            "reviewer_2_label": "",
            "source_url": "",
            "evidence_excerpt": "",
            "reasoning": "",
            "independent_source_verified": "",
            "notes": "",
        })

    if review_rows:
        write_csv(
            out / "adjudication_template.csv",
            review_rows,
        )

    (out / "schema_preview.json").write_text(
        json.dumps(
            schema,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    complete_text = sum(
        r["text_status"] != "TEXT_MISSING"
        for r in transitions
    )

    changed = sum(
        r["text_status"] == "TEXT_CHANGED"
        for r in transitions
    )

    status = {
        "input_chains": len(records),
        "extractable_chains": sum(
            x["has_extractable_nodes"]
            for x in inventory
        ),
        "transitions": len(transitions),
        "transitions_with_comparable_text": complete_text,
        "detected_text_changes": changed,
        "verified_unsupported_origins": 0,
        "verified_real_propagation_dags": 0,
        "automatic_gold_assignment": False,
    }

    (out / "preparation_summary.json").write_text(
        json.dumps(
            status,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("========== STEP 109B PREPARE ==========")

    for k, v in status.items():
        print(f"{k}: {v}")

    if not transitions:
        print(
            "[WARNING] No structured revision "
            "list could be extracted."
        )
        print(
            "Review schema_preview.json before "
            "adapting the input-field mapping."
        )

    print("[DONE] STEP 109B PREPARATION")


def write_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )
        w.writeheader()
        w.writerows(rows)


def finalize(review_path, out):
    """
    Adjudicate revision-level evidence.

    To confirm an earliest unsupported revision:
      - Two distinct reviewers agree.
      - A concrete source URL is supplied.
      - An evidence excerpt is supplied.
      - Independent source verification = YES.
      - Every earlier transition in that chain
        was reviewed and marked SUPPORTED
        (or textually unchanged).

    Results are revision-level only.
    They are not propagation-origin Gold.
    """

    with review_path.open(
        newline="",
        encoding="utf-8-sig",
    ) as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError(
            "Review CSV contains no rows"
        )

    grouped = defaultdict(list)

    for r in rows:
        grouped[r["chain_id"]].append(r)

    verified = []
    incomplete = []

    for chain_id, chain_rows in grouped.items():

        chain_rows.sort(
            key=lambda r: int(r["ordinal"])
        )

        status = []

        for r in chain_rows:

            a = r["reviewer_1_label"].strip().upper()
            b = r["reviewer_2_label"].strip().upper()

            reviewer1 = r["reviewer_1"].strip()
            reviewer2 = r["reviewer_2"].strip()

            distinct = (
                reviewer1
                and reviewer2
                and reviewer1 != reviewer2
            )

            agreed = (
                distinct
                and a == b
                and a in VALID
            )

            has_source = bool(
                r["source_url"].strip()
                and r["evidence_excerpt"].strip()
            )

            independent = (
                r["independent_source_verified"]
                .strip().upper() == "YES"
            )

            if (
                r["text_status"] == "NO_TEXT_CHANGE"
                and not a
                and not b
            ):
                label = "NO_TEXT_CHANGE"

            elif (
                agreed
                and has_source
                and independent
            ):
                label = a

            else:
                label = "UNREVIEWED"

            status.append((r, label))

        earliest = next(
            (
                i
                for i, (r, label) in enumerate(status)
                if label == "UNSUPPORTED"
            ),
            None,
        )

        if earliest is None:
            incomplete.append({
                "chain_id": chain_id,
                "status": (
                    "NO_VERIFIED_UNSUPPORTED_TRANSITION"
                ),
            })
            continue

        earlier = [
            label
            for _, label in status[:earliest]
        ]

        if not all(
            label in (
                "SUPPORTED",
                "NO_TEXT_CHANGE",
            )
            for label in earlier
        ):
            incomplete.append({
                "chain_id": chain_id,
                "status": (
                    "EARLIER_TRANSITIONS_NOT_CLEARED"
                ),
            })
            continue

        target = status[earliest][0]

        verified.append({
            "chain_id": chain_id,
            "title": target["title"],
            "first_verified_unsupported_transition": (
                target["transition_id"]
            ),
            "revision_id": target["revision_id"],
            "timestamp": target["timestamp"],
            "source_url": target["source_url"],
            "reviewers": (
                target["reviewer_1"]
                + " | "
                + target["reviewer_2"]
            ),
            "label_scope": (
                "REVISION_LEVEL_UNSUPPORTED_CHANGE"
            ),
            "social_propagation_origin_gold": "NO",
        })

    if verified:
        write_csv(
            out / "verified_revision_findings.csv",
            verified,
        )

    if incomplete:
        write_csv(
            out / "incomplete_reviews.csv",
            incomplete,
        )

    print()
    print("========== STEP 109B FINALIZE ==========")
    print(
        "Confirmed revision-level findings:",
        len(verified)
    )
    print(
        "Incomplete or unsupported chains:",
        len(incomplete)
    )
    print(
        "Confirmed social propagation origins:",
        0
    )
    print(
        "[DONE] STEP 109B ADJUDICATION"
    )


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--mode",
        choices=["prepare", "finalize"],
        default="prepare",
    )

    p.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
    )

    p.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
    )

    p.add_argument(
        "--reviews",
        default=str(
            DEFAULT_OUT / "adjudication_template.csv"
        ),
    )

    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.mode == "prepare":
        prepare(
            Path(args.input),
            out,
        )

    else:
        finalize(
            Path(args.reviews),
            out,
        )


if __name__ == "__main__":
    main()
