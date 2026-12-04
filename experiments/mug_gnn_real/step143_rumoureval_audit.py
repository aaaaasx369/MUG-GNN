#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 143 — RumourEval 2019 Original Data Audit

Official Figshare file ID:
  16188500

Goals:
  - Download and validate official archive
  - Inspect actual archive paths
  - Find original post/reply JSON files
  - Find conversation structures
  - Find task-A stance keys
  - Inspect timestamp availability
  - Report feasibility before building Gold

This script does NOT:
  - fabricate Gold
  - infer stance labels from text
  - build invented graph edges
  - train a model

Standard library only.
"""

import json
import os
import tarfile
import urllib.request

from pathlib import Path
from collections import Counter


BASE = Path("outputs/mug_gnn_real/step143")
BASE.mkdir(parents=True, exist_ok=True)

URL = (
    "https://ndownloader.figshare.com/"
    "files/16188500"
)

ARCHIVE = BASE / "rumoureval2019.tar.bz2"

REPORT = BASE / "archive_audit.json"
MANIFEST = BASE / "archive_manifest.txt"

MAX_JSON_BYTES = 5 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024


def download():
    if ARCHIVE.exists():
        try:
            with tarfile.open(
                ARCHIVE, "r:bz2"
            ) as tar:
                tar.getmembers()

            print(
                "[CACHE] Valid archive:",
                ARCHIVE
            )
            return

        except Exception:
            print(
                "[WARN] Existing archive invalid."
            )
            ARCHIVE.unlink()

    temp = Path(str(ARCHIVE) + ".partial")

    print("[DOWNLOAD]", URL, flush=True)

    req = urllib.request.Request(
        URL,
        headers={
            "User-Agent": "Research-Audit/1.0"
        },
    )

    total = 0

    try:
        with urllib.request.urlopen(
            req, timeout=90
        ) as response:
            with temp.open("wb") as f:
                while True:
                    block = response.read(
                        1024 * 1024
                    )

                    if not block:
                        break

                    total += len(block)

                    if total > MAX_DOWNLOAD_BYTES:
                        raise RuntimeError(
                            "Download exceeded safety limit"
                        )

                    f.write(block)

        with tarfile.open(
            temp, "r:bz2"
        ) as tar:
            tar.getmembers()

        os.replace(temp, ARCHIVE)

    except Exception:
        if temp.exists():
            temp.unlink()
        raise

    print(
        "[PASS] Archive downloaded:",
        round(total / 1024**2, 2),
        "MiB",
        flush=True
    )


def classify(name):
    n = name.lower()

    if "structure" in n:
        return "STRUCTURE"

    if (
        "key" in n
        or "label" in n
        or "annotation" in n
    ):
        return "LABEL_OR_KEY"

    if "source" in n:
        return "SOURCE"

    if "reaction" in n or "reply" in n:
        return "REPLY"

    if n.endswith(".json"):
        return "OTHER_JSON"

    return "OTHER"


def read_json(tar, member):
    if member.size > MAX_JSON_BYTES:
        return None, "TOO_LARGE"

    fileobj = tar.extractfile(member)

    if fileobj is None:
        return None, "NOT_READABLE"

    try:
        raw = fileobj.read(
            MAX_JSON_BYTES + 1
        )

        if len(raw) > MAX_JSON_BYTES:
            return None, "TOO_LARGE"

        return json.loads(
            raw.decode("utf-8-sig")
        ), "OK"

    except Exception as e:
        return None, (
            type(e).__name__ + ": " + str(e)[:120]
        )


def preview(value, limit=700):
    s = json.dumps(
        value,
        ensure_ascii=False,
        default=str,
    )

    if len(s) > limit:
        return s[:limit] + "..."

    return s


def summarize_json(value):
    if isinstance(value, dict):
        keys = list(value.keys())

        out = {
            "type": "dict",
            "keys": keys[:30],
            "key_count": len(keys),
        }

        for key in [
            "id",
            "id_str",
            "text",
            "full_text",
            "created_at",
            "timestamp",
            "in_reply_to_status_id",
            "in_reply_to_status_id_str",
            "data",
            "subtaskaenglish",
            "subtaskbenglish",
        ]:
            if key in value:
                out[key] = preview(
                    value[key], 300
                )

        if "data" in value and isinstance(
            value["data"], dict
        ):
            out["data_keys"] = list(
                value["data"].keys()
            )[:20]

        return out

    if isinstance(value, list):
        return {
            "type": "list",
            "length": len(value),
            "first_item": preview(
                value[0], 450
            ) if value else None,
        }

    return {
        "type": type(value).__name__,
        "preview": preview(value),
    }


def main():
    print("=" * 76)
    print("STEP 143 — RUMOUREVAL DATA AUDIT")
    print("=" * 76)

    download()

    file_rows = []
    grouped = Counter()

    # Samples are drawn across file categories.
    sampled = Counter()
    samples = []

    with tarfile.open(
        ARCHIVE, "r:bz2"
    ) as tar:

        members = [
            m for m in tar
            if m.isfile()
        ]

        print(
            "\nARCHIVE FILE COUNT:",
            len(members)
        )

        for member in members:
            category = classify(
                member.name
            )

            grouped[category] += 1

            file_rows.append({
                "path": member.name,
                "category": category,
                "size_bytes": member.size,
            })

        MANIFEST.write_text(
            "\n".join(
                r["path"]
                for r in file_rows
            ),
            encoding="utf-8"
        )

        print("\nFILE CATEGORY COUNTS")

        for category, count in sorted(
            grouped.items()
        ):
            print(
                f"{category}: {count}"
            )

        print("\nTOP-LEVEL PATHS")

        top = Counter(
            r["path"].split("/")[0]
            for r in file_rows
        )

        for name, count in top.most_common(25):
            print(name, count)

        print("\nSAMPLE ORIGINAL FILES")

        samples_per_category = {
            "STRUCTURE": 3,
            "LABEL_OR_KEY": 6,
            "SOURCE": 3,
            "REPLY": 3,
            "OTHER_JSON": 2,
        }

        for member in members:
            category = classify(
                member.name
            )

            if category not in (
                samples_per_category
            ):
                continue

            if (
                sampled[category]
                >= samples_per_category[category]
            ):
                continue

            if not member.name.lower().endswith(
                ".json"
            ):
                continue

            value, status = read_json(
                tar, member
            )

            item = {
                "path": member.name,
                "category": category,
                "read_status": status,
            }

            if status == "OK":
                item["schema"] = summarize_json(
                    value
                )

            samples.append(item)
            sampled[category] += 1

            print("\n" + "-" * 60)
            print("PATH:", item["path"])
            print("TYPE:", category)
            print("STATUS:", status)

            if "schema" in item:
                print(
                    "SCHEMA:",
                    preview(item["schema"], 1100)
                )

    structures = [
        r for r in file_rows
        if r["category"] == "STRUCTURE"
    ]

    keys = [
        r for r in file_rows
        if r["category"] == "LABEL_OR_KEY"
    ]

    sources = [
        r for r in file_rows
        if r["category"] == "SOURCE"
    ]

    replies = [
        r for r in file_rows
        if r["category"] == "REPLY"
    ]

    report = {
        "source": URL,
        "archive": str(ARCHIVE),
        "archive_file_count": len(
            file_rows
        ),
        "categories": dict(grouped),
        "structure_file_count": len(
            structures
        ),
        "label_key_file_count": len(
            keys
        ),
        "source_file_count": len(
            sources
        ),
        "reply_file_count": len(
            replies
        ),
        "sample_schemas": samples,
        "gold_status": (
            "NOT_YET_BUILT"
        ),
        "audit_limitations": [
            "Filenames do not prove graph validity.",
            "Stance keys must be joined to actual nodes.",
            "Time fields need validation.",
            "Earliest label must not be inferred by position.",
            "No future node information can enter a "
            "point-in-time prediction.",
        ],
    }

    REPORT.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 76)
    print("DATA READINESS")
    print("=" * 76)

    print(
        "structure_files:",
        len(structures)
    )

    print(
        "label_or_key_files:",
        len(keys)
    )

    print(
        "source_files:",
        len(sources)
    )

    print(
        "reply_files:",
        len(replies)
    )

    print(
        "gold_status: NOT_YET_BUILT"
    )

    print(
        "report:",
        REPORT
    )

    print(
        "manifest:",
        MANIFEST
    )

    print("\n[DONE] STEP 143")


if __name__ == "__main__":
    main()
