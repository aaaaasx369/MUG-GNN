#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 130 — PHEME REAL CASE DISCOVERY

Objective:
Identify promising REAL rumor conversations
for First Unsupported Origin research.

Prioritize:
- PHEME misinformation label
- turnaround / correction
- externally cited evidence
- real branching reply graph
- quotation, challenge, and repetition signals

Never:
- assign unsupported origin from root position
- equate stance with truth
- fabricate graph edges
- label replies as transmission automatically

Uses existing Step123 HTTP cache and inventory.
Downloads only selected real repository objects.

Python standard library only.
"""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path


HERE = Path("experiments/mug_gnn_real").resolve()
sys.path.insert(0, str(HERE))

import step123_125_pheme_pipeline as pheme


ROOT = Path("outputs/mug_gnn_real")
OLD = ROOT / "step123_125"
OUT = ROOT / "step130"

OUT.mkdir(parents=True, exist_ok=True)


def save_json(name, obj):
    (OUT / name).write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def save_csv(name, rows):
    if not rows:
        return

    with (OUT / name).open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def text_value(value):
    return str(
        value if value is not None else ""
    ).strip()


def is_one(value):
    return value is True or text_value(value) == "1"


def is_zero(value):
    return value is False or text_value(value) == "0"


def normalize(text):
    return re.sub(
        r"\s+", " ",
        str(text or "")
    ).strip()


def content_tokens(text):
    text = re.sub(
        r"https?://\S+|@\w+",
        " ",
        text.lower(),
    )

    stop = {
        "the", "and", "are", "was",
        "you", "for", "that", "this",
        "with", "from", "they",
        "have", "has", "not",
        "but", "who", "what",
        "when", "were", "about",
        "rt", "com",
    }

    return {
        t for t in re.findall(
            r"[a-z0-9]+", text
        )
        if len(t) >= 3 and t not in stop
    }


def overlap(a, b):
    a = content_tokens(a)
    b = content_tokens(b)

    if not a or not b:
        return 0.0

    return len(a & b) / max(
        1, min(len(a), len(b))
    )


def challenge_signal(text):
    return bool(
        re.search(
            r"\b(?:false|fake|hoax|"
            r"not true|isn't true|"
            r"untrue|debunked|"
            r"incorrect|wrong|"
            r"no evidence|"
            r"not confirmed|"
            r"unconfirmed|"
            r"that's not|"
            r"that is not|"
            r"actually|"
            r"exaggerat\w*|"
            r"stop spreading)\b",
            text,
            re.I,
        )
    )


def quote_signal(text):
    return bool(
        re.search(
            r"\bRT\s+@\w+|"
            r"\bvia\s+@\w+|"
            r'["“]\s*@\w+\s*:',
            text,
            re.I,
        )
    )


def classify_thread(annotation):
    misinformation = annotation.get(
        "misinformation"
    )
    truth = annotation.get("true")

    if (
        is_one(misinformation)
        and is_zero(truth)
    ):
        return "PHEME_FALSE"

    if (
        is_zero(misinformation)
        and is_one(truth)
    ):
        return "PHEME_TRUE"

    if (
        is_zero(misinformation)
        and is_zero(truth)
    ):
        return "PHEME_UNVERIFIED"

    return "LABEL_NOT_ESTABLISHED"


def extract_source_links(annotation):
    links = annotation.get(
        "links", []
    )

    if isinstance(links, list):
        return links

    if isinstance(links, dict):
        return [links]

    return []


def candidate_score(item):
    score = 0

    if item["pheme_status"] == "PHEME_FALSE":
        score += 100

    if item["turnaround"] == 1:
        score += 35

    if item["external_links"] > 0:
        score += 20

    score += min(
        item["external_links"], 5
    ) * 3

    if item["nodes"] >= 10:
        score += 12

    if item["nodes"] >= 20:
        score += 8

    if item["branching_nodes"] >= 1:
        score += 10

    if item["branching_nodes"] >= 2:
        score += 10

    if item["max_depth"] >= 2:
        score += 10

    if item["max_depth"] >= 3:
        score += 5

    if item["language"] == "en":
        score += 5

    # Reduce candidates with too little graph structure.
    if item["nodes"] < 5:
        score -= 35

    return score


def get_root_tweet(folder, inventory):
    candidates = [
        path
        for path in inventory
        if path.startswith(
            folder + "/"
        )
        and path.endswith(".json")
        and (
            "/source-tweets/" in path
            or "/source-tweet/" in path
        )
    ]

    for path in sorted(candidates):
        try:
            data = pheme.get_repo_file(path)

            if isinstance(data, dict):
                return data
        except Exception:
            continue

    return {}


def load_thread_dossier(item, inventory):
    folder = item["folder"]

    structure_path = (
        folder + "/structure.json"
    )

    structure = pheme.get_repo_file(
        structure_path
    )

    edges = pheme.edges_from_structure(
        structure
    )

    props = pheme.graph_properties(
        edges
    )

    tweet_paths = [
        p for p in inventory
        if p.startswith(folder + "/")
        and p.endswith(".json")
        and (
            "/source-tweets/" in p
            or "/source-tweet/" in p
            or "/reactions/" in p
        )
    ]

    tweets = {}
    errors = []

    for path in tweet_paths:
        try:
            tweet = pheme.get_repo_file(path)

            tid = text_value(
                tweet.get("id_str")
                or tweet.get("id")
            )

            if tid:
                tweets[tid] = tweet

        except Exception as exc:
            errors.append({
                "path": path,
                "error": str(exc)[:200],
            })

    parent = {}

    for p, c in edges:
        parent[c] = p

    root_ids = set(
        props["roots"]
    )

    node_rows = []

    for tweet_id in sorted(
        props["nodes"]
    ):
        tweet = tweets.get(
            tweet_id, {}
        )

        text = normalize(
            tweet.get("full_text")
            or tweet.get("text")
            or ""
        )

        node_rows.append({
            "tweet_id": tweet_id,
            "parent_id": parent.get(
                tweet_id, ""
            ),
            "is_root": (
                tweet_id in root_ids
            ),
            "depth": props["depths"].get(
                tweet_id, -1
            ),
            "created_at": text_value(
                tweet.get("created_at")
            ),
            "text": text,
        })

    roots = [
        r for r in node_rows
        if r["is_root"]
    ]

    root_text = (
        roots[0]["text"]
        if len(roots) == 1
        else ""
    )

    quotes = []
    challenges = []

    for node in node_rows:
        if node["is_root"]:
            continue

        text = node["text"]

        if (
            quote_signal(text)
            and overlap(
                root_text, text
            ) >= 0.30
        ):
            quotes.append(node)

        if challenge_signal(text):
            challenges.append(node)

    complete = (
        props["acyclic_reachable"]
        and len(root_ids) == 1
        and len(node_rows) == item["nodes"]
        and all(
            bool(r["text"])
            for r in node_rows
        )
    )

    return {
        "thread_id": item["thread_id"],
        "event": item["event"],
        "language": item["language"],
        "pheme_status": item["pheme_status"],
        "turnaround": item["turnaround"],
        "category": item["category"],
        "thread_annotation": item[
            "annotation"
        ],
        "source_links": item[
            "source_links"
        ],
        "real_nodes": len(node_rows),
        "real_reply_edges": len(edges),
        "branching_nodes": props[
            "branch_nodes"
        ],
        "max_depth": props[
            "max_depth"
        ],
        "complete_graph_and_text": complete,
        "download_errors": errors,
        "root_text": root_text,
        "quote_candidates": quotes,
        "challenge_candidates": challenges,
        "nodes": node_rows,
        "reply_edges": [
            {
                "parent": p,
                "child": c,
                "relation": "REPLY_TO",
                "claim_transmission_gold": "UNKNOWN",
            }
            for p, c in edges
        ],
        "verified_unsupported_origin_gold": False,
        "verified_claim_transmission_gold": False,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--top",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--exclude",
        default=(
            "544309275141885952,"
            "580325090367315968,"
            "524927281048080385,"
            "552806309540528128,"
            "500298752469770240"
        ),
    )

    args = parser.parse_args()

    excluded = {
        x.strip()
        for x in args.exclude.split(",")
        if x.strip()
    }

    inventory = pheme.inventory()

    structures = sorted(
        path for path in inventory
        if path.endswith("/structure.json")
        and "/threads/" in path
    )

    ranked = []
    failures = []

    for index, path in enumerate(
        structures, 1
    ):
        folder = path.rsplit("/", 1)[0]

        try:
            language, event = (
                pheme.thread_event_from_path(path)
            )

            tid = pheme.thread_id_from_path(
                path
            )

            structure = (
                pheme.get_repo_file(path)
            )

            edges = (
                pheme.edges_from_structure(
                    structure
                )
            )

            graph = (
                pheme.graph_properties(edges)
            )

            annotation = (
                pheme.get_repo_file(
                    folder + "/annotation.json"
                )
            )

            if not isinstance(
                annotation, dict
            ):
                annotation = {}

            status = classify_thread(
                annotation
            )

            source_links = (
                extract_source_links(
                    annotation
                )
            )

            row = {
                "thread_id": tid,
                "event": event,
                "language": language,
                "pheme_status": status,
                "misinformation_raw": text_value(
                    annotation.get(
                        "misinformation"
                    )
                ),
                "true_raw": text_value(
                    annotation.get("true")
                ),
                "turnaround": int(
                    is_one(
                        annotation.get(
                            "is_turnaround"
                        )
                    )
                ),
                "category": normalize(
                    annotation.get(
                        "category", ""
                    )
                ),
                "external_links": len(
                    source_links
                ),
                "nodes": len(
                    graph["nodes"]
                ),
                "real_reply_edges": len(
                    edges
                ),
                "branching_nodes": (
                    graph["branch_nodes"]
                ),
                "max_depth": (
                    graph["max_depth"]
                ),
                "valid_tree": int(
                    graph["acyclic_reachable"]
                    and len(
                        graph["roots"]
                    ) == 1
                ),
                "excluded": int(
                    tid in excluded
                ),
                "folder": folder,
                "annotation": annotation,
                "source_links": source_links,
            }

            row["selection_score"] = (
                candidate_score(row)
            )

            ranked.append(row)

        except Exception as exc:
            failures.append({
                "path": path,
                "error": str(exc)[:300],
            })

        if index % 30 == 0:
            print(
                "[SCAN]",
                index,
                "/",
                len(structures),
                flush=True,
            )

    ranked.sort(
        key=lambda r: (
            -r["selection_score"],
            -r["branching_nodes"],
            -r["nodes"],
            r["thread_id"],
        )
    )

    public_rows = []

    for r in ranked:
        public_rows.append({
            key: value
            for key, value in r.items()
            if key not in (
                "annotation",
                "source_links",
            )
        })

    save_csv(
        "ranked_threads.csv",
        public_rows,
    )

    # Prioritize confirmed false threads,
    # but never assume that their root tweet
    # is a verified first unsupported origin.

    eligible = [
        r for r in ranked
        if (
            not r["excluded"]
            and r["valid_tree"]
            and r["pheme_status"] == "PHEME_FALSE"
            and r["nodes"] >= 10
            and r["branching_nodes"] >= 1
        )
    ]

    dossiers = []

    for candidate in eligible:
        if len(dossiers) >= args.top:
            break

        try:
            dossier = load_thread_dossier(
                candidate,
                inventory,
            )

            if not dossier[
                "complete_graph_and_text"
            ]:
                continue

            dossiers.append(dossier)

            print()
            print("=" * 75)
            print(
                "[CASE]",
                len(dossiers),
                candidate["thread_id"],
            )
            print(
                "EVENT:",
                candidate["event"],
            )
            print(
                "PHEME:",
                candidate["pheme_status"],
            )
            print(
                "TURNAROUND:",
                candidate["turnaround"],
            )
            print(
                "CATEGORY:",
                candidate["category"][:300],
            )
            print(
                "NODES:",
                dossier["real_nodes"],
            )
            print(
                "BRANCHES:",
                dossier["branching_nodes"],
            )
            print(
                "SOURCE LINKS:",
                len(
                    dossier["source_links"]
                ),
            )
            print(
                "QUOTATIONS:",
                len(
                    dossier[
                        "quote_candidates"
                    ]
                ),
            )
            print(
                "CHALLENGES:",
                len(
                    dossier[
                        "challenge_candidates"
                    ]
                ),
            )
            print(
                "ROOT CLAIM:",
                dossier["root_text"][:600],
            )

            for child in dossier[
                "challenge_candidates"
            ][:3]:
                print(
                    "CHALLENGE:",
                    child["text"][:260],
                )

            for child in dossier[
                "quote_candidates"
            ][:3]:
                print(
                    "QUOTE:",
                    child["text"][:260],
                )

        except Exception as exc:
            failures.append({
                "path": candidate["folder"],
                "error": str(exc)[:300],
            })

    save_json(
        "top_case_dossiers.json",
        dossiers,
    )

    save_csv(
        "scan_errors.csv",
        failures,
    )

    summary = {
        "structures_found": len(structures),
        "threads_scanned": len(ranked),
        "PHEME_false_threads": sum(
            r["pheme_status"]
            == "PHEME_FALSE"
            for r in ranked
        ),
        "PHEME_false_turnaround_threads": sum(
            r["pheme_status"]
            == "PHEME_FALSE"
            and r["turnaround"] == 1
            for r in ranked
        ),
        "eligible_real_graphs": len(
            eligible
        ),
        "full_dossiers_created": len(
            dossiers
        ),
        "candidate_ids": [
            d["thread_id"]
            for d in dossiers
        ],
        "scan_errors": len(
            failures
        ),
        "verified_first_unsupported_origin_gold": 0,
        "verified_claim_transmission_gold": 0,
        "important": (
            "PHEME_FALSE is a thread-level "
            "retrospective label, NOT evidence "
            "that its root was unsupported "
            "at posting time."
        ),
    }

    save_json(
        "next_case_summary.json",
        summary,
    )

    print()
    print("=" * 75)
    print("STEP 130 — REAL CASE DISCOVERY")
    print("=" * 75)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print()
    print("[DONE] STEP 130 COMPLETE")


if __name__ == "__main__":
    main()
