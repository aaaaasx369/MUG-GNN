#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 144 — RumourEval 2019 Nested Archive Audit

Reads:
 outputs/mug_gnn_real/step143/rumoureval2019.tar.bz2

Inspects:
  TAR -> ZIP -> JSON
  source posts
  replies
  conversation structures
  stance annotations

Does not assign new labels or invent edges.
Standard library only.
"""

import io
import json
import tarfile
import zipfile

from pathlib import Path
from collections import Counter

ARCHIVE = Path(
    "outputs/mug_gnn_real/step143/"
    "rumoureval2019.tar.bz2"
)

OUT = Path(
    "outputs/mug_gnn_real/step144"
)

OUT.mkdir(parents=True, exist_ok=True)

MAX_ZIP_BYTES = 200 * 1024 * 1024
MAX_JSON_BYTES = 8 * 1024 * 1024


def preview(obj, limit=650):
    text = json.dumps(
        obj,
        ensure_ascii=False,
        default=str
    )
    return text[:limit]


def summarize(obj):
    if isinstance(obj, dict):
        result = {
            "type": "dict",
            "keys": list(obj)[:20],
            "items": len(obj),
        }

        for k in [
            "id", "id_str",
            "text", "full_text",
            "created_at",
            "in_reply_to_status_id_str",
            "structure",
        ]:
            if k in obj:
                result[k] = preview(
                    obj[k], 250
                )

        return result

    if isinstance(obj, list):
        return {
            "type": "list",
            "length": len(obj),
            "first": preview(
                obj[0], 350
            ) if obj else None,
        }

    return {
        "type": type(obj).__name__,
        "value": preview(obj),
    }


def examine_json(name, raw):
    try:
        obj = json.loads(
            raw.decode("utf-8-sig")
        )
    except Exception as exc:
        return {
            "path": name,
            "status": "ERROR",
            "error": str(exc),
        }

    return {
        "path": name,
        "status": "OK",
        "schema": summarize(obj),
    }


def main():
    if not ARCHIVE.exists():
        raise FileNotFoundError(ARCHIVE)

    print("=" * 76)
    print("STEP 144 — RUMOUREVAL NESTED DATA AUDIT")
    print("=" * 76)

    report = {
        "outer_files": [],
        "nested_zip_files": [],
        "inner_file_counts": {},
        "samples": [],
    }

    counts = Counter()
    samples = Counter()

    with tarfile.open(
        ARCHIVE, "r:bz2"
    ) as tar:

        members = [
            m for m in tar
            if m.isfile()
        ]

        print("\nOUTER TAR FILES")

        for member in members:
            print(
                member.name,
                f"({member.size / 1024**2:.2f} MiB)"
            )

            report["outer_files"].append({
                "name": member.name,
                "bytes": member.size,
            })

            if not member.name.lower().endswith(
                ".zip"
            ):
                continue

            if member.size > MAX_ZIP_BYTES:
                print(
                    "[SKIP] ZIP exceeds safety limit"
                )
                continue

            fp = tar.extractfile(member)

            if fp is None:
                continue

            data = fp.read(
                MAX_ZIP_BYTES + 1
            )

            if len(data) > MAX_ZIP_BYTES:
                print(
                    "[SKIP] ZIP too large"
                )
                continue

            if not zipfile.is_zipfile(
                io.BytesIO(data)
            ):
                print(
                    "[ERROR] Invalid ZIP:",
                    member.name
                )
                continue

            print("\n" + "=" * 76)
            print("INNER ZIP:", member.name)
            print("=" * 76)

            with zipfile.ZipFile(
                io.BytesIO(data)
            ) as z:

                files = [
                    f for f in z.infolist()
                    if not f.is_dir()
                ]

                print(
                    "INNER FILES:",
                    len(files)
                )

                report[
                    "nested_zip_files"
                ].append({
                    "name": member.name,
                    "file_count": len(files),
                })

                categories = Counter()

                for f in files:
                    path = f.filename.lower()

                    if "structure" in path:
                        cat = "STRUCTURE"

                    elif (
                        "key" in path
                        or "label" in path
                    ):
                        cat = "KEY"

                    elif (
                        "/source" in path
                        or "source-tweet" in path
                        or "source-reddit" in path
                    ):
                        cat = "SOURCE"

                    elif (
                        "/reaction" in path
                        or "/replies" in path
                        or "/reply" in path
                    ):
                        cat = "REPLY"

                    elif path.endswith(".json"):
                        cat = "OTHER_JSON"

                    else:
                        cat = "OTHER"

                    categories[cat] += 1
                    counts[cat] += 1

                    max_samples = {
                        "STRUCTURE": 2,
                        "KEY": 2,
                        "SOURCE": 2,
                        "REPLY": 2,
                        "OTHER_JSON": 1,
                    }.get(cat, 0)

                    if (
                        not path.endswith(".json")
                        or samples[
                            (member.name, cat)
                        ] >= max_samples
                        or f.file_size > MAX_JSON_BYTES
                    ):
                        continue

                    raw = z.read(f)

                    item = examine_json(
                        member.name
                        + "::"
                        + f.filename,
                        raw
                    )

                    item["category"] = cat

                    report["samples"].append(
                        item
                    )

                    samples[
                        (member.name, cat)
                    ] += 1

                report[
                    "inner_file_counts"
                ][member.name] = dict(
                    categories
                )

                print("\nCATEGORY COUNTS")

                for cat, n in sorted(
                    categories.items()
                ):
                    print(f"  {cat}: {n}")

                print("\nFIRST 25 PATHS")

                for f in files[:25]:
                    print(" ", f.filename)

                print("\nSTRUCTURE / KEY PATHS")

                important = [
                    f.filename
                    for f in files
                    if (
                        "structure" in f.filename.lower()
                        or "key" in f.filename.lower()
                        or "label" in f.filename.lower()
                    )
                ]

                for name in important[:30]:
                    print(" ", name)

    print("\n" + "=" * 76)
    print("SAMPLED JSON SCHEMAS")
    print("=" * 76)

    for item in report["samples"]:
        print("\nPATH:", item["path"])
        print("CATEGORY:", item["category"])
        print("STATUS:", item["status"])

        if "schema" in item:
            print(
                "SCHEMA:",
                preview(item["schema"], 1000)
            )

    output = OUT / "nested_archive_audit.json"

    output.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 76)
    print("TOTAL INNER DATA INVENTORY")
    print("=" * 76)

    for cat, n in sorted(counts.items()):
        print(f"{cat}: {n}")

    print("\nREPORT:", output)
    print("[DONE] STEP 144")


if __name__ == "__main__":
    main()
