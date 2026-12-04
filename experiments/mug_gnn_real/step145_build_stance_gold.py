#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import io
import json
import tarfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BASE = Path("outputs/mug_gnn_real")
ARCHIVE = BASE / "step143/rumoureval2019.tar.bz2"
OUT = BASE / "step145"
OUT.mkdir(parents=True, exist_ok=True)

VALID_STANCES = {
    "support", "deny", "query", "comment"
}

NODE_FIELDS = [
    "split", "platform", "thread_id",
    "node_id", "parent_id", "is_root",
    "time_utc", "time_source", "stance",
    "text",
]

EDGE_FIELDS = [
    "split", "platform", "thread_id",
    "parent_id", "child_id",
]

GOLD_FIELDS = [
    "split", "platform", "thread_id",
    "task", "has_target",
    "gold_node_id", "gold_time_utc",
    "node_count", "edge_count",
    "target_count",
    "gold_scope",
]

AUDIT_FIELDS = [
    "split", "platform", "thread_id",
    "node_count", "edge_count",
    "labeled_count",
    "missing_labels",
    "missing_times",
    "missing_structure_nodes",
    "invalid_edges",
    "time_inversions",
    "parse_errors",
    "eligible",
    "reason",
]


def write_csv(path, rows, fields):
    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def load_json(z, name):
    with z.open(name) as f:
        return json.load(f)


def parse_time(value):
    if value is None or value == "":
        return None

    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(
                float(value), timezone.utc
            )
        except (ValueError, OverflowError, OSError):
            return None

    s = str(value).strip()

    for fmt in [
        "%a %b %d %H:%M:%S %z %Y",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S",
    ]:
        try:
            dt = datetime.strptime(s, fmt)

            if dt.tzinfo is None:
                dt = dt.replace(
                    tzinfo=timezone.utc
                )

            return dt.astimezone(timezone.utc)

        except ValueError:
            pass

    try:
        dt = datetime.fromisoformat(
            s.replace("Z", "+00:00")
        )

        if dt.tzinfo is None:
            dt = dt.replace(
                tzinfo=timezone.utc
            )

        return dt.astimezone(timezone.utc)

    except ValueError:
        return None


def snowflake_time(tweet_id):
    try:
        value = int(tweet_id)

        if value <= 0:
            return None

        ms = (value >> 22) + 1288834974657

        dt = datetime.fromtimestamp(
            ms / 1000, timezone.utc
        )

        if dt.year < 2010 or dt.year > 2035:
            return None

        return dt

    except (ValueError, TypeError, OverflowError, OSError):
        return None


def node_data(raw, platform, expected_id):
    if platform == "reddit":
        data = raw.get("data", raw)

        node_id = str(
            data.get("id", expected_id)
        )

        text = (
            data.get("body")
            or data.get("selftext")
            or data.get("title")
            or ""
        )

        created = parse_time(
            data.get("created_utc")
        )

        source = (
            "reddit_created_utc"
            if created else ""
        )

    else:
        data = raw

        node_id = str(
            data.get(
                "id_str",
                data.get("id", expected_id)
            )
        )

        text = (
            data.get("full_text")
            or data.get("text")
            or ""
        )

        created = parse_time(
            data.get("created_at")
        )

        source = (
            "twitter_created_at"
            if created else ""
        )

        if created is None:
            created = snowflake_time(node_id)

            if created:
                source = "twitter_snowflake"

    return {
        "node_id": node_id,
        "text": str(text),
        "time": created,
        "time_source": source,
    }


def flatten_structure(structure):
    """
    RumourEval nested structure:
    {root_id: {child_id: {...}}}

    Returns actual directed parent-child edges.
    """

    edges = []
    seen = set()

    def visit(node, parent=None):
        if not isinstance(node, dict):
            raise ValueError(
                "Unexpected structure node"
            )

        for nid, children in node.items():
            nid = str(nid)

            if nid in seen:
                raise ValueError(
                    "Duplicate node or cycle: " + nid
                )

            seen.add(nid)

            if parent is not None:
                edges.append((parent, nid))

            # RumourEval uses empty lists for some
            # leaf nodes, rather than empty dicts.
            if children is None or children == []:
                continue

            if isinstance(children, dict):
                visit(children, nid)
                continue

            # Do not silently discard nonempty
            # unknown structures or invent edges.
            raise ValueError(
                "Unexpected children format for "
                + nid
                + ": "
                + type(children).__name__
                + " "
                + repr(children)[:180]
            )

    visit(structure)

    return seen, edges


def detect_split(name):
    n = name.lower()

    if "test-data" in n:
        return "test"

    if "dev-data" in n:
        return "dev"

    if "training-data" in n:
        return "train"

    return "unknown"


def detect_platform(name):
    if "reddit-" in name.lower():
        return "reddit"

    return "twitter"


def load_keys(outer, inner_zip):
    """
    Align split labels from:
      train-key.json
      dev-key.json
      final-eval-key.json
    """

    maps = {}

    for split, filename in [
        ("train", "train-key.json"),
        ("dev", "dev-key.json"),
    ]:
        matches = [
            name for name in inner_zip.namelist()
            if name.endswith("/" + filename)
        ]

        if len(matches) != 1:
            maps[split] = {}
            continue

        obj = load_json(
            inner_zip, matches[0]
        )

        maps[split] = {
            str(k): str(v).lower()
            for k, v in obj.get(
                "subtaskaenglish", {}
            ).items()
        }

    outer_matches = [
        x for x in outer.getmembers()
        if x.name.endswith(
            "/final-eval-key.json"
        )
    ]

    if len(outer_matches) == 1:
        f = outer.extractfile(
            outer_matches[0]
        )

        obj = json.load(f)

        maps["test"] = {
            str(k): str(v).lower()
            for k, v in obj.get(
                "subtaskaenglish", {}
            ).items()
        }

    else:
        maps["test"] = {}

    return maps


def main():
    all_nodes = []
    all_edges = []
    all_gold = []
    all_audits = []

    with tarfile.open(
        ARCHIVE, "r:bz2"
    ) as outer:

        zip_members = [
            m for m in outer.getmembers()
            if m.isfile()
            and m.name.endswith(".zip")
        ]

        if not zip_members:
            raise RuntimeError(
                "No nested ZIP found"
            )

        # Load train and test separately.
        test_keys = {}

        final_member = next(
            (
                m for m in outer.getmembers()
                if m.name.endswith(
                    "/final-eval-key.json"
                )
            ),
            None
        )

        if final_member is not None:
            f = outer.extractfile(
                final_member
            )

            data = json.load(f)

            test_keys = {
                str(k): str(v).lower()
                for k, v in data.get(
                    "subtaskaenglish", {}
                ).items()
            }

        for zip_member in zip_members:
            print(
                "[READ ZIP]",
                zip_member.name,
                flush=True
            )

            f = outer.extractfile(
                zip_member
            )

            with zipfile.ZipFile(
                io.BytesIO(f.read())
            ) as z:

                names = z.namelist()

                keys = {
                    "train": {},
                    "dev": {},
                    "test": test_keys,
                }

                for split, filename in [
                    ("train", "train-key.json"),
                    ("dev", "dev-key.json"),
                ]:
                    matches = [
                        n for n in names
                        if n.endswith(
                            "/" + filename
                        )
                    ]

                    if len(matches) == 1:
                        data = load_json(
                            z, matches[0]
                        )

                        keys[split] = {
                            str(k): str(v).lower()
                            for k, v in data.get(
                                "subtaskaenglish", {}
                            ).items()
                        }

                structures = sorted(
                    n for n in names
                    if n.endswith(
                        "/structure.json"
                    )
                )

                for struct_name in structures:
                    thread_dir = (
                        struct_name.rsplit(
                            "/", 1
                        )[0]
                    )

                    thread_id = (
                        thread_dir.rsplit(
                            "/", 1
                        )[-1]
                    )

                    split = detect_split(
                        struct_name
                    )

                    platform = detect_platform(
                        struct_name
                    )

                    errors = []

                    try:
                        structure = load_json(
                            z, struct_name
                        )

                        node_ids, edges = (
                            flatten_structure(
                                structure
                            )
                        )

                    except Exception as exc:
                        all_audits.append({
                            "split": split,
                            "platform": platform,
                            "thread_id": thread_id,
                            "node_count": 0,
                            "edge_count": 0,
                            "labeled_count": 0,
                            "missing_labels": 0,
                            "missing_times": 0,
                            "missing_structure_nodes": 0,
                            "invalid_edges": 0,
                            "time_inversions": 0,
                            "parse_errors": 1,
                            "eligible": 0,
                            "reason": str(exc),
                        })

                        continue

                    files = [
                        n for n in names
                        if n.startswith(
                            thread_dir + "/"
                        )
                        and n.endswith(".json")
                        and (
                            "/source-tweet/" in n
                            or "/replies/" in n
                        )
                    ]

                    parsed = {}

                    for path in files:
                        expected_id = (
                            Path(path).stem
                        )

                        try:
                            raw = load_json(
                                z, path
                            )

                            node = node_data(
                                raw,
                                platform,
                                expected_id,
                            )

                            if node["node_id"] != (
                                expected_id
                            ):
                                errors.append(
                                    "ID mismatch: " + path
                                )

                            parsed[
                                expected_id
                            ] = node

                        except Exception as exc:
                            errors.append(
                                path + ": " + str(exc)
                            )

                    parents = {}

                    for p, c in edges:
                        if c in parents:
                            errors.append(
                                "Multiple parents: " + c
                            )

                        parents[c] = p

                    roots = (
                        node_ids - set(parents)
                    )

                    if (
                        len(roots) != 1
                        or thread_id not in roots
                    ):
                        errors.append(
                            "Invalid or mismatched root"
                        )

                    missing_ids = (
                        node_ids - set(parsed)
                    )

                    extra_ids = (
                        set(parsed) - node_ids
                    )

                    if extra_ids:
                        errors.append(
                            "Files outside structure: "
                            + str(len(extra_ids))
                        )

                    missing_times = sum(
                        1 for nid in node_ids
                        if (
                            nid in parsed
                            and parsed[nid]["time"]
                            is None
                        )
                    )

                    time_inversions = 0

                    for p, c in edges:
                        if (
                            p not in parsed
                            or c not in parsed
                        ):
                            continue

                        pt = parsed[p]["time"]
                        ct = parsed[c]["time"]

                        if (
                            pt is not None
                            and ct is not None
                            and pt > ct
                        ):
                            time_inversions += 1

                    stance_map = keys.get(
                        split, {}
                    )

                    labels = {
                        nid: stance_map.get(
                            nid, ""
                        )
                        for nid in node_ids
                    }

                    missing_labels = sum(
                        x not in VALID_STANCES
                        for x in labels.values()
                    )

                    eligible = (
                        not errors
                        and not missing_ids
                        and not extra_ids
                        and not missing_times
                        and not missing_labels
                        and not time_inversions
                        and len(edges) ==
                        len(node_ids) - 1
                    )

                    audit = {
                        "split": split,
                        "platform": platform,
                        "thread_id": thread_id,
                        "node_count": len(node_ids),
                        "edge_count": len(edges),
                        "labeled_count": (
                            len(node_ids)
                            - missing_labels
                        ),
                        "missing_labels": (
                            missing_labels
                        ),
                        "missing_times": (
                            missing_times
                        ),
                        "missing_structure_nodes": (
                            len(missing_ids)
                        ),
                        "invalid_edges": (
                            abs(
                                len(edges)
                                - len(node_ids) + 1
                            )
                        ),
                        "time_inversions": (
                            time_inversions
                        ),
                        "parse_errors": (
                            len(errors)
                        ),
                        "eligible": int(eligible),
                        "reason": (
                            "|".join(errors[:5])
                            if errors else (
                                "PASS" if eligible
                                else "INCOMPLETE"
                            )
                        ),
                    }

                    all_audits.append(audit)

                    for nid in sorted(node_ids):
                        if nid not in parsed:
                            continue

                        node = parsed[nid]

                        all_nodes.append({
                            "split": split,
                            "platform": platform,
                            "thread_id": thread_id,
                            "node_id": nid,
                            "parent_id": (
                                parents.get(nid, "")
                            ),
                            "is_root": int(
                                nid in roots
                            ),
                            "time_utc": (
                                node["time"]
                                .isoformat()
                                if node["time"]
                                else ""
                            ),
                            "time_source": (
                                node["time_source"]
                            ),
                            "stance": labels[nid],
                            "text": node["text"],
                        })

                    for p, c in edges:
                        all_edges.append({
                            "split": split,
                            "platform": platform,
                            "thread_id": thread_id,
                            "parent_id": p,
                            "child_id": c,
                        })

                    if not eligible:
                        continue

                    for target in [
                        "deny", "query"
                    ]:
                        candidates = [
                            nid
                            for nid in node_ids
                            if (
                                nid not in roots
                                and labels[nid] == target
                            )
                        ]

                        candidates.sort(
                            key=lambda nid: (
                                parsed[nid]["time"],
                                nid
                            )
                        )

                        winner = (
                            candidates[0]
                            if candidates else ""
                        )

                        all_gold.append({
                            "split": split,
                            "platform": platform,
                            "thread_id": thread_id,
                            "task": (
                                "first_" + target
                            ),
                            "has_target": int(
                                bool(winner)
                            ),
                            "gold_node_id": winner,
                            "gold_time_utc": (
                                parsed[winner]["time"]
                                .isoformat()
                                if winner else ""
                            ),
                            "node_count": (
                                len(node_ids)
                            ),
                            "edge_count": (
                                len(edges)
                            ),
                            "target_count": (
                                len(candidates)
                            ),
                            "gold_scope": (
                                "FIRST_WITHIN_"
                                "OBSERVED_THREAD"
                            ),
                        })

    write_csv(
        OUT / "real_nodes.csv",
        all_nodes,
        NODE_FIELDS
    )

    write_csv(
        OUT / "real_edges.csv",
        all_edges,
        EDGE_FIELDS
    )

    write_csv(
        OUT / "conversation_audit.csv",
        all_audits,
        AUDIT_FIELDS
    )

    write_csv(
        OUT / "first_stance_gold.csv",
        all_gold,
        GOLD_FIELDS
    )

    eligible_audits = [
        r for r in all_audits
        if r["eligible"] == 1
    ]

    positive_gold = [
        r for r in all_gold
        if r["has_target"] == 1
    ]

    print()
    print("=" * 75)
    print("STEP 145 — STANCE LOCALIZATION GOLD")
    print("=" * 75)

    print(
        "TOTAL THREADS:",
        len(all_audits)
    )
    print(
        "TOTAL NODES:",
        len(all_nodes)
    )
    print(
        "REAL EDGES:",
        len(all_edges)
    )
    print(
        "ELIGIBLE THREADS:",
        len(eligible_audits)
    )
    print(
        "INELIGIBLE THREADS:",
        len(all_audits)
        - len(eligible_audits)
    )
    print(
        "GOLD ROWS:",
        len(all_gold)
    )
    print(
        "POSITIVE GOLD ROWS:",
        len(positive_gold)
    )

    for task in ["first_deny", "first_query"]:
        rows = [
            r for r in all_gold
            if r["task"] == task
        ]

        print()
        print("TASK:", task)
        print("ELIGIBLE:", len(rows))
        print(
            "POSITIVE:",
            sum(
                r["has_target"]
                for r in rows
            )
        )
        print(
            "NEGATIVE:",
            sum(
                not r["has_target"]
                for r in rows
            )
        )

    print()
    print("SPLIT COVERAGE:")

    for split in [
        "train", "dev", "test"
    ]:
        records = [
            r for r in eligible_audits
            if r["split"] == split
        ]

        print(
            split,
            "eligible_threads:",
            len(records)
        )

    print()
    print("INELIGIBLE EXAMPLES:")

    for row in all_audits:
        if row["eligible"]:
            continue

        print(
            row["thread_id"],
            row["platform"],
            "missing_labels=",
            row["missing_labels"],
            "missing_nodes=",
            row["missing_structure_nodes"],
            "missing_times=",
            row["missing_times"],
            "reason=",
            row["reason"][:150]
        )

        if sum(
            not r["eligible"]
            for r in all_audits[
                :all_audits.index(row) + 1
            ]
        ) >= 10:
            break

    print()
    print(
        "NOTE: Stance Gold != "
        "Unsupported-Origin Gold"
    )
    print("[DONE] STEP 145")


if __name__ == "__main__":
    main()
