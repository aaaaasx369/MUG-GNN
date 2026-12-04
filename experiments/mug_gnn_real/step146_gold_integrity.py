#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import json
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime

BASE = Path("outputs/mug_gnn_real")
SRC = BASE / "step145"
OUT = BASE / "step146"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261130


def read(name):
    with (SRC / name).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write(name, rows, fields):
    with (OUT / name).open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)


def timestamp(s):
    return datetime.fromisoformat(
        s.replace("Z", "+00:00")
    )


def thread_key(r):
    return (
        r["split"],
        r["platform"],
        r["thread_id"],
    )


def main():
    nodes = read("real_nodes.csv")
    edges = read("real_edges.csv")
    audits = read("conversation_audit.csv")
    gold = read("first_stance_gold.csv")

    eligible = {
        thread_key(r)
        for r in audits
        if r["eligible"] == "1"
    }

    by_thread = defaultdict(dict)
    by_edges = defaultdict(list)
    by_gold = defaultdict(list)

    for n in nodes:
        key = thread_key(n)
        nid = n["node_id"]

        if nid in by_thread[key]:
            raise RuntimeError(
                f"Duplicate node {key}: {nid}"
            )

        by_thread[key][nid] = n

    for e in edges:
        by_edges[thread_key(e)].append(e)

    for g in gold:
        by_gold[thread_key(g)].append(g)

    errors = []
    rows = []
    event_groups = defaultdict(set)

    for key in sorted(eligible):
        split, platform, tid = key

        ns = by_thread[key]
        es = by_edges[key]
        gs = by_gold[key]

        if len(gs) != 2:
            errors.append(
                f"{key}: expected 2 gold tasks"
            )
            continue

        roots = [
            n for n in ns.values()
            if n["is_root"] == "1"
        ]

        if len(roots) != 1:
            errors.append(
                f"{key}: invalid root count"
            )
            continue

        root = roots[0]["node_id"]

        parents = {}

        for e in es:
            p = e["parent_id"]
            c = e["child_id"]

            if p not in ns or c not in ns:
                errors.append(
                    f"{key}: unresolved edge"
                )
                continue

            if c in parents:
                errors.append(
                    f"{key}: multiple parents"
                )

            parents[c] = p

        depths = {root: 0}
        pending = [root]

        while pending:
            p = pending.pop(0)

            for c, parent in parents.items():
                if parent != p:
                    continue

                if c in depths:
                    errors.append(
                        f"{key}: cycle"
                    )
                    continue

                depths[c] = depths[p] + 1
                pending.append(c)

        if len(depths) != len(ns):
            errors.append(
                f"{key}: unreachable nodes"
            )

        if len(es) != len(ns) - 1:
            errors.append(
                f"{key}: edge-count mismatch"
            )

        for task in ["first_deny", "first_query"]:
            subset = [
                g for g in gs
                if g["task"] == task
            ]

            if len(subset) != 1:
                errors.append(
                    f"{key}: duplicate/missing {task}"
                )
                continue

            g = subset[0]
            stance = task.removeprefix("first_")

            candidates = sorted(
                [
                    n for n in ns.values()
                    if n["is_root"] == "0"
                    and n["stance"] == stance
                ],
                key=lambda n: (
                    timestamp(n["time_utc"]),
                    n["node_id"]
                )
            )

            expected = (
                candidates[0]["node_id"]
                if candidates else ""
            )

            if g["gold_node_id"] != expected:
                errors.append(
                    f"{key}: wrong {task} gold"
                )

            if int(g["has_target"]) != int(
                bool(expected)
            ):
                errors.append(
                    f"{key}: wrong {task} flag"
                )

            if int(g["target_count"]) != len(
                candidates
            ):
                errors.append(
                    f"{key}: wrong target count"
                )

            if expected:
                actual_time = timestamp(
                    ns[expected]["time_utc"]
                )

                if (
                    not g["gold_time_utc"]
                    or timestamp(
                        g["gold_time_utc"]
                    ) != actual_time
                ):
                    errors.append(
                        f"{key}: wrong gold time"
                    )

        rows.append({
            "original_split": split,
            "platform": platform,
            "thread_id": tid,
            "node_count": len(ns),
            "edge_count": len(es),
            "max_depth": (
                max(depths.values())
                if depths else -1
            ),
            "nodes_depth_ge_2": sum(
                d >= 2 for d in depths.values()
            ),
            "deny_count": sum(
                n["stance"] == "deny"
                and n["is_root"] == "0"
                for n in ns.values()
            ),
            "query_count": sum(
                n["stance"] == "query"
                and n["is_root"] == "0"
                for n in ns.values()
            ),
        })

    # Prevent exact thread duplication across splits.
    splits_per_thread = defaultdict(set)

    for row in rows:
        identifier = (
            row["platform"],
            row["thread_id"]
        )
        splits_per_thread[identifier].add(
            row["original_split"]
        )

    overlaps = [
        (key, splits)
        for key, splits in splits_per_thread.items()
        if len(splits) > 1
    ]

    if overlaps:
        errors.append(
            f"Cross-split thread overlap: {overlaps[:5]}"
        )

    # Dev split only from original training data.
    # Group by event when Twitter directory labels are
    # unavailable in Step145: use normalized root text
    # as a conservative proxy; distinct threads with
    # the same root text cannot split across train/dev.
    root_text = {}

    for key in eligible:
        roots = [
            n for n in by_thread[key].values()
            if n["is_root"] == "1"
        ]

        if len(roots) == 1:
            root_text[key] = (
                " ".join(
                    roots[0]["text"].lower().split()
                )
            )

    group_to_threads = defaultdict(list)

    for row in rows:
        if row["original_split"] != "train":
            continue

        key = (
            "train",
            row["platform"],
            row["thread_id"]
        )

        root = root_text.get(key, "")

        group = hashlib.sha256(
            root.encode("utf-8")
        ).hexdigest()[:16]

        group_to_threads[
            (row["platform"], group)
        ].append(row)

    groups = sorted(group_to_threads)

    random.Random(SEED).shuffle(groups)

    target_dev = round(
        sum(
            len(v)
            for v in group_to_threads.values()
        ) * 0.2
    )

    dev_groups = set()
    dev_size = 0

    for group in groups:
        if dev_size >= target_dev:
            break

        dev_groups.add(group)
        dev_size += len(
            group_to_threads[group]
        )

    group_assignment = {}

    for group, group_rows in group_to_threads.items():
        destination = (
            "dev_internal"
            if group in dev_groups
            else "train_internal"
        )

        for row in group_rows:
            group_assignment[
                (row["platform"],
                 row["thread_id"])
            ] = destination

    for row in rows:
        if row["original_split"] == "train":
            row["model_split"] = (
                group_assignment[
                    (row["platform"],
                     row["thread_id"])
                ]
            )
        else:
            row["model_split"] = (
                row["original_split"]
            )

    summary = {
        "eligible_threads": len(rows),
        "total_gold_tasks": len(gold),
        "gold_integrity_errors": len(errors),
        "errors": errors[:50],
        "max_depth_distribution": dict(
            sorted(Counter(
                r["max_depth"]
                for r in rows
            ).items())
        ),
        "threads_with_depth_ge_2": sum(
            r["max_depth"] >= 2
            for r in rows
        ),
        "threads_with_depth_ge_3": sum(
            r["max_depth"] >= 3
            for r in rows
        ),
        "model_splits": dict(
            Counter(
                r["model_split"]
                for r in rows
            )
        ),
        "cross_split_thread_overlaps": (
            len(overlaps)
        ),
        "warning": (
            "Root-text grouping is not a full "
            "event-level leakage guarantee. "
            "True event IDs should be recovered "
            "from original archive paths."
        )
    }

    fields = [
        "original_split",
        "model_split",
        "platform",
        "thread_id",
        "node_count",
        "edge_count",
        "max_depth",
        "nodes_depth_ge_2",
        "deny_count",
        "query_count",
    ]

    write(
        "eligible_graph_summary.csv",
        rows,
        fields
    )

    (OUT / "integrity_report.json").write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("=" * 72)
    print("STEP 146 — GOLD INTEGRITY & GRAPH AUDIT")
    print("=" * 72)

    for k, v in summary.items():
        print(f"{k}: {v}")

    print("\nGOLD EXAMPLES")

    printed = 0

    for g in gold:
        if g["has_target"] != "1":
            continue

        key = thread_key(g)
        ns = by_thread[key]

        winner = ns.get(
            g["gold_node_id"]
        )

        if winner is None:
            continue

        print("\n" + "-" * 60)
        print(
            "TASK:", g["task"],
            "SPLIT:", g["split"]
        )
        print(
            "THREAD:", g["thread_id"]
        )
        print(
            "GOLD NODE:", g["gold_node_id"]
        )
        print(
            "TIME:", g["gold_time_utc"]
        )
        print(
            "STANCE:", winner["stance"]
        )
        print(
            "TEXT:", winner["text"][:400]
        )

        printed += 1

        if printed >= 5:
            break

    print()
    print(
        "INTEGRITY:",
        "PASS" if not errors else "FAIL"
    )
    print("[DONE] STEP 146")


if __name__ == "__main__":
    main()
