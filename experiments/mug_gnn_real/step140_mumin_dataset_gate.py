#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 140 — MUMIN DATASET FEASIBILITY GATE

Source:
University of Bristol official MuMiN archive.

Evaluate:
- Fact-checked claims
- Tweet -> claim relations
- Reply -> tweet relations
- Reply -> reply support
- Text availability
- Structural requirements for origin localization

No synthetic graph.
No unsupported-origin gold is fabricated.
No Twitter API required for metadata inspection.

WARNING:
Pickle files must come from a trusted archive.
This script uses only the specified official URL.
"""

import argparse
import csv
import json
import shutil
import urllib.request
import zipfile

from pathlib import Path


OUT = Path(
    "outputs/mug_gnn_real/step140"
)

OUT.mkdir(parents=True, exist_ok=True)

DATASET_URL = (
    "https://data.bris.ac.uk/datasets/"
    "23yv276we2mll25fjakkfim2ml/mumin.zip"
)

ARCHIVE = OUT / "mumin.zip"

MAX_PICKLE_BYTES = 350 * 1024 * 1024

EXPECTED = [
    "claim",
    "tweet",
    "reply",
    "tweet_discusses_claim",
    "reply_reply_to_tweet",
    "reply_quote_of_tweet",
    "article_discusses_claim",
]

MIN_FREE_BYTES = 500 * 1024 * 1024


def save_json(name, value):
    (OUT / name).write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def download():
    if (
        ARCHIVE.exists()
        and zipfile.is_zipfile(ARCHIVE)
    ):
        print(
            "[CACHE] Official archive already exists:",
            ARCHIVE,
        )
        return

    free = shutil.disk_usage(OUT).free

    if free < MIN_FREE_BYTES:
        raise RuntimeError(
            "Insufficient free disk space "
            "for official MuMiN archive."
        )

    partial = OUT / "mumin.zip.partial"

    if partial.exists():
        partial.unlink()

    print("[SOURCE]", DATASET_URL)
    print("[DOWNLOAD] Official MuMiN archive")

    request = urllib.request.Request(
        DATASET_URL,
        headers={
            "User-Agent": "MUG-GNN-Research/1.0"
        },
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=120,
        ) as response:
            with partial.open("wb") as f:
                while True:
                    block = response.read(
                        4 * 1024 * 1024
                    )

                    if not block:
                        break

                    f.write(block)

        if not zipfile.is_zipfile(partial):
            raise RuntimeError(
                "Downloaded file is not a ZIP. "
                "Check the official resource URL."
            )

        with zipfile.ZipFile(partial) as z:
            bad = z.testzip()

            if bad is not None:
                raise RuntimeError(
                    "Corrupted ZIP member: " + bad
                )

        partial.replace(ARCHIVE)

        print(
            "[PASS] Downloaded:",
            ARCHIVE,
        )

    except Exception:
        if partial.exists():
            partial.unlink()
        raise


def find_member(names, target):
    matches = [
        name for name in names
        if Path(name).name == target
    ]

    if len(matches) != 1:
        return None

    return matches[0]


def read_small_pickle(z, member, label):
    if member is None:
        return None, "MISSING"

    info = z.getinfo(member)

    if info.file_size > MAX_PICKLE_BYTES:
        return None, (
            "SKIPPED_LARGE_UNCOMPRESSED_FILE"
        )

    try:
        import pandas as pd

        with z.open(member) as f:
            frame = pd.read_pickle(
                f,
                compression="xz",
            )

        return frame, "READ_OK"

    except ImportError:
        return None, "PANDAS_NOT_INSTALLED"

    except Exception as exc:
        return None, (
            "READ_ERROR: " + str(exc)[:200]
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Inspect ZIP only; skip pickle parsing",
    )

    args = parser.parse_args()

    download()

    manifest = []
    tables = {}

    with zipfile.ZipFile(ARCHIVE) as z:
        names = z.namelist()

        print()
        print("=" * 75)
        print("STEP 140 — OFFICIAL MUMIN AUDIT")
        print("=" * 75)

        print("ARCHIVE MEMBERS:", len(names))

        for info in z.infolist():
            if info.is_dir():
                continue

            manifest.append({
                "member": info.filename,
                "compressed_bytes": (
                    info.compress_size
                ),
                "uncompressed_bytes": (
                    info.file_size
                ),
            })

        for expected in EXPECTED:
            member = find_member(
                names,
                expected,
            )

            if member is None:
                print(
                    "[MISSING]",
                    expected,
                )

                tables[expected] = {
                    "found": False,
                }
                continue

            info = z.getinfo(member)

            print()
            print("[FOUND]", expected)
            print("  PATH:", member)
            print(
                "  UNCOMPRESSED_BYTES:",
                info.file_size,
            )

            details = {
                "found": True,
                "archive_member": member,
                "uncompressed_bytes": (
                    info.file_size
                ),
                "columns": [],
                "rows": None,
                "read_status": (
                    "METADATA_ONLY"
                    if args.metadata_only
                    else "NOT_READ"
                ),
            }

            if not args.metadata_only:
                # The claim table is the highest priority.
                # Huge relation tables are protected
                # by an uncompressed-size threshold.
                if expected in {
                    "claim",
                    "tweet_discusses_claim",
                    "reply_reply_to_tweet",
                }:
                    df, status = read_small_pickle(
                        z,
                        member,
                        expected,
                    )

                    details[
                        "read_status"
                    ] = status

                    if df is not None:
                        details["rows"] = len(df)

                        details["columns"] = [
                            str(c)
                            for c in df.columns
                        ]

                        print(
                            "  ROWS:",
                            len(df),
                        )

                        print(
                            "  COLUMNS:",
                            details["columns"],
                        )

                        if expected == "claim":
                            if "label" in df.columns:
                                counts = (
                                    df["label"]
                                    .astype(str)
                                    .value_counts()
                                    .to_dict()
                                )

                                details[
                                    "label_counts"
                                ] = counts

                                print(
                                    "  CLAIM LABELS:",
                                    counts,
                                )

                            if "reviewers" in df.columns:
                                n = sum(
                                    bool(x)
                                    for x in df["reviewers"]
                                )
                                details[
                                    "claims_with_reviewers"
                                ] = n

                                print(
                                    "  CLAIMS WITH REVIEWERS:",
                                    n,
                                )

                        if (
                            expected
                            == "tweet_discusses_claim"
                            and {"src", "tgt"}
                            .issubset(df.columns)
                        ):
                            details[
                                "unique_source_tweets"
                            ] = int(
                                df["src"].nunique()
                            )

                            details[
                                "unique_claims"
                            ] = int(
                                df["tgt"].nunique()
                            )

                        if (
                            expected
                            == "reply_reply_to_tweet"
                            and {"src", "tgt"}
                            .issubset(df.columns)
                        ):
                            details[
                                "unique_reply_nodes"
                            ] = int(
                                df["src"].nunique()
                            )

                            details[
                                "unique_parent_tweets"
                            ] = int(
                                df["tgt"].nunique()
                            )

                        del df

                    else:
                        print(
                            "  READ STATUS:",
                            status,
                        )

            tables[expected] = details

    # Explicit graph-structure audit.
    has_claims = tables.get(
        "claim", {}
    ).get("found", False)

    has_claim_links = tables.get(
        "tweet_discusses_claim", {}
    ).get("found", False)

    has_reply_links = tables.get(
        "reply_reply_to_tweet", {}
    ).get("found", False)

    reply_to_reply_members = [
        m["member"]
        for m in manifest
        if (
            "reply_to_reply" in m["member"]
            or "reply_reply_to_reply" in m["member"]
        )
    ]

    # Presence of a reply->tweet relation does NOT
    # prove multi-hop conversational provenance.
    multi_hop_verified = False

    # Raw MuMiN contains Twitter IDs and relations;
    # it does not contain rehydrated tweet text.
    raw_tweet_text_available = False

    summary = {
        "dataset": "MuMiN official raw",
        "archive": str(ARCHIVE),
        "archive_members": len(manifest),
        "tables": tables,
        "fact_checked_claim_table_present": (
            has_claims
        ),
        "tweet_claim_relation_present": (
            has_claim_links
        ),
        "reply_tweet_relation_present": (
            has_reply_links
        ),
        "reply_reply_relation_members": (
            reply_to_reply_members
        ),
        "multi_hop_reply_tree_verified": (
            multi_hop_verified
        ),
        "raw_tweet_text_available": (
            raw_tweet_text_available
        ),
        "twitter_rehydration_required": True,
        "nonroot_origin_gold_available": False,
        "overall_status": (
            "PARTIAL_DATA_ONLY"
        ),
        "next_gate": (
            "Need original text, timestamps, "
            "and complete verified conversational "
            "dependencies before origin gold."
        ),
    }

    save_json(
        "dataset_feasibility.json",
        summary,
    )

    with (
        OUT / "archive_manifest.csv"
    ).open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "member",
                "compressed_bytes",
                "uncompressed_bytes",
            ],
        )

        writer.writeheader()
        writer.writerows(manifest)

    print()
    print("=" * 75)
    print("MUG-GNN DATASET ELIGIBILITY")
    print("=" * 75)

    for key in [
        "fact_checked_claim_table_present",
        "tweet_claim_relation_present",
        "reply_tweet_relation_present",
        "reply_reply_relation_members",
        "multi_hop_reply_tree_verified",
        "raw_tweet_text_available",
        "twitter_rehydration_required",
        "nonroot_origin_gold_available",
        "overall_status",
    ]:
        print(
            f"{key}: {summary[key]}"
        )

    print()
    print(
        "[REPORT]",
        OUT / "dataset_feasibility.json",
    )

    print(
        "[IMPORTANT] Dataset metadata is not "
        "unsupported-origin ground truth."
    )


if __name__ == "__main__":
    main()
