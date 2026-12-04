#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 122 — PHEME REAL GRAPH PILOT

Read one real conversation thread from an
existing public GitHub dataset mirror.

Never create synthetic edges or gold labels.

Outputs:
  github_inventory.json
  real_nodes.csv
  real_reply_edges.csv
  pilot_summary.json

If complete data is unavailable, exit clearly.
Python standard library only.
"""

import csv
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

OUT = Path("outputs/mug_gnn_real/step122")
OUT.mkdir(parents=True, exist_ok=True)

OWNER = "Cukeo"
REPO = "dynamic-community-rumor-detection"
BRANCH = "main"

PREFIX = "dataset/pheme-rumour-scheme-dataset/"

HEADERS = {
    "User-Agent": "MUG-GNN-Academic-Research",
    "Accept": "application/vnd.github+json",
}

token = os.environ.get("GITHUB_TOKEN")
if token:
    HEADERS["Authorization"] = f"Bearer {token}"


def request_json(url, max_bytes=12_000_000):
    req = urllib.request.Request(
        url,
        headers=HEADERS,
    )

    with urllib.request.urlopen(
        req,
        timeout=30,
    ) as response:
        data = response.read(max_bytes + 1)

    if len(data) > max_bytes:
        raise RuntimeError(
            "Response too large for safe inspection"
        )

    return json.loads(data.decode("utf-8"))


def download_json(path):
    quoted = urllib.parse.quote(
        path, safe="/"
    )

    url = (
        "https://raw.githubusercontent.com/"
        f"{OWNER}/{REPO}/{BRANCH}/{quoted}"
    )

    data = request_json(
        url, max_bytes=2_000_000
    )

    if not isinstance(data, dict):
        raise ValueError(
            f"Unexpected JSON type: {path}"
        )

    return data


def csv_write(path, rows, columns):
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=columns,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)


def flatten_structure(value, parent=None):
    """
    PHEME structure.json typically represents
    parent tweet ID -> nested child tweet IDs.

    The function creates only explicit parent
    relationships found in the structure.
    """

    edges = []

    if isinstance(value, dict):
        for key, children in value.items():
            node_id = str(key)

            if parent is not None:
                edges.append(
                    (str(parent), node_id)
                )

            edges.extend(
                flatten_structure(
                    children, node_id
                )
            )

    elif isinstance(value, list):
        for child in value:
            if isinstance(child, (str, int)):
                if parent is not None:
                    edges.append(
                        (str(parent), str(child))
                    )
            else:
                edges.extend(
                    flatten_structure(
                        child, parent
                    )
                )

    return edges


def main():
    api = (
        "https://api.github.com/repos/"
        f"{OWNER}/{REPO}/git/trees/{BRANCH}"
        "?recursive=1"
    )

    inventory = request_json(api)

    if inventory.get("truncated"):
        raise RuntimeError(
            "GitHub tree truncated; full inventory "
            "cannot be verified."
        )

    paths = {
        item["path"]: item
        for item in inventory.get("tree", [])
        if item.get("type") == "blob"
    }

    relevant = sorted(
        p for p in paths
        if p.startswith(PREFIX)
    )

    structures = [
        p for p in relevant
        if p.endswith("/structure.json")
    ]

    report = {
        "repository": f"{OWNER}/{REPO}",
        "files_under_dataset_prefix": len(relevant),
        "conversation_structures_found": len(structures),
        "selected_structure": (
            structures[0] if structures else None
        ),
        "inventory_complete": True,
    }

    (
        OUT / "github_inventory.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("=" * 72)
    print("STEP 122 — PHEME REAL DATA INVENTORY")
    print("=" * 72)

    for k, v in report.items():
        print(f"{k}: {v}")

    if not structures:
        print()
        print(
            "[BLOCKED] Mirror does not expose "
            "individual conversation structure files."
        )
        print(
            "Use the official Figshare dataset "
            "or another verified mirror."
        )
        return

    # Pick a thread with explicit branching
    # among the first 30 accessible structures.

    selected = None

    for path in structures[:30]:
        try:
            structure = download_json(path)
            edges = flatten_structure(structure)

            children = defaultdict(set)

            for parent, child in edges:
                children[parent].add(child)

            has_branch = any(
                len(kids) >= 2
                for kids in children.values()
            )

            if has_branch and edges:
                selected = (
                    path, structure, edges
                )
                break

        except Exception as error:
            print(
                "[SKIP]",
                path,
                str(error)[:120],
            )

    if selected is None:
        print(
            "[BLOCKED] No accessible branched "
            "conversation found in inspected files."
        )
        return

    structure_path, structure, edges = selected

    thread_folder = structure_path.rsplit(
        "/", 1
    )[0]

    root_candidates = set(
        parent for parent, _ in edges
    ) - set(
        child for _, child in edges
    )

    nodes = set()
    for a, b in edges:
        nodes.add(a)
        nodes.add(b)

    # Download the JSON objects that belong to
    # this exact thread. No fabricated tweet text.
    text_by_id = {}

    for path in relevant:
        if not path.startswith(
            thread_folder + "/"
        ):
            continue

        if not (
            "/source-tweets/" in path
            or "/source-tweet/" in path
            or "/reactions/" in path
        ):
            continue

        if not path.endswith(".json"):
            continue

        try:
            tweet = download_json(path)

            tweet_id = str(
                tweet.get("id_str")
                or tweet.get("id")
                or ""
            )

            if tweet_id not in nodes:
                continue

            text_by_id[tweet_id] = {
                "text": (
                    tweet.get("full_text")
                    or tweet.get("text")
                    or ""
                ),
                "created_at": tweet.get(
                    "created_at", ""
                ),
                "in_reply_to_status_id": str(
                    tweet.get(
                        "in_reply_to_status_id_str"
                    ) or ""
                ),
            }

        except Exception:
            continue

    rows = []

    for node_id in sorted(nodes):
        meta = text_by_id.get(
            node_id, {}
        )

        rows.append({
            "tweet_id": node_id,
            "text": meta.get("text", ""),
            "created_at": meta.get(
                "created_at", ""
            ),
            "is_observed_root": int(
                node_id in root_candidates
            ),
            "text_recovered": int(
                bool(meta.get("text"))
            ),
            "unsupported_gold": "UNVERIFIED",
            "first_origin_gold": "UNVERIFIED",
        })

    edge_rows = [
        {
            "parent_tweet_id": parent,
            "child_tweet_id": child,
            "relation": "REPLY_TO",
            "observed_structure": 1,
            "claim_transmission_verified": 0,
        }
        for parent, child in sorted(set(edges))
    ]

    csv_write(
        OUT / "real_nodes.csv",
        rows,
        [
            "tweet_id",
            "text",
            "created_at",
            "is_observed_root",
            "text_recovered",
            "unsupported_gold",
            "first_origin_gold",
        ],
    )

    csv_write(
        OUT / "real_reply_edges.csv",
        edge_rows,
        [
            "parent_tweet_id",
            "child_tweet_id",
            "relation",
            "observed_structure",
            "claim_transmission_verified",
        ],
    )

    branching = defaultdict(set)
    for edge in edge_rows:
        branching[
            edge["parent_tweet_id"]
        ].add(edge["child_tweet_id"])

    summary = {
        "dataset": "PHEME_RUMOUR_SCHEME",
        "selected_thread_path": thread_folder,
        "real_nodes": len(nodes),
        "real_reply_edges": len(edge_rows),
        "branching_nodes": sum(
            len(x) >= 2
            for x in branching.values()
        ),
        "tweet_texts_recovered": len(
            text_by_id
        ),
        "observed_roots": len(
            root_candidates
        ),
        "verified_unsupported_gold": 0,
        "verified_first_unsupported_origin_gold": 0,
        "verified_claim_transmission_edges": 0,
        "limitations": [
            "Reply edges are not necessarily retransmission.",
            "Observed conversation roots are not necessarily global misinformation origins.",
            "Tweet-level truth labels require separate adjudication.",
            "No synthetic nodes or edges were added.",
        ],
    }

    (
        OUT / "pilot_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 72)
    print("STEP 122 — REAL BRANCHED CONVERSATION")
    print("=" * 72)

    for k, v in summary.items():
        print(f"{k}: {v}")

    print()
    print("[DONE] STEP 122 PILOT")


if __name__ == "__main__":
    main()
