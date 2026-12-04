#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MUG-GNN STEP 123-125
PHEME REAL CONVERSATION ORIGIN PIPELINE

Stages:
  collect   -> discover and download real conversations
  audit     -> validate graph and annotation integrity
  review    -> create double-review adjudication queue
  finalize  -> certify observed first unsupported origins
  train     -> compare text-only with message-passing GNN

Important:
- Does not generate synthetic conversations.
- Does not fabricate unsupported-origin labels.
- Thread-level misinformation is NOT node-level gold.
- Tweet stance is NOT factual truth.
- A reply edge is NOT automatically claim transmission.
- Gold requires two agreeing reviewers and evidence.
- Insufficient evidence -> UNKNOWN.
- Model training is blocked without adequate gold.

Requires:
  Python standard library
  PyTorch only for train stage.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import urllib.error

from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


OWNER = "Cukeo"
REPO = "dynamic-community-rumor-detection"
BRANCH = "main"

PREFIX = "dataset/pheme-rumour-scheme-dataset/"

BASE = Path("outputs/mug_gnn_real/step123_125")
CACHE = BASE / "http_cache"

API = (
    "https://api.github.com/repos/"
    + OWNER + "/" + REPO
)

RAW = (
    "https://raw.githubusercontent.com/"
    + OWNER + "/" + REPO
    + "/" + BRANCH + "/"
)

ANNOTATION_PATHS = [
    PREFIX + "annotations/en-scheme-annotations.json",
    PREFIX + "annotations/de-scheme-annotations.json",
]

URL_RE = re.compile(
    r"https?://[^\s<>\[\]\"']+",
    re.I,
)

STATUS_SET = {
    "NOT_CLAIM",
    "SUPPORTED",
    "UNSUPPORTED",
    "REFUTED",
    "UNKNOWN",
}

NODE_FIELDS = [
    "thread_id", "event", "language",
    "tweet_id", "parent_id", "depth",
    "created_at", "text",
    "has_text", "has_timestamp",
    "support", "certainty", "evidentiality",
    "is_root", "urls",
    "thread_is_rumour",
    "thread_misinformation",
    "thread_true",
    "thread_category",
    "thread_is_turnaround",
]

EDGE_FIELDS = [
    "thread_id", "parent_id", "child_id",
    "relation", "observed",
    "claim_transmission_verified",
]

REVIEW_FIELDS = [
    "thread_id", "event", "tweet_id",
    "parent_id", "created_at", "text",
    "support", "certainty", "evidentiality",
    "thread_misinformation", "thread_true",
    "tweet_urls", "thread_source_links",
    "claim_id",
    "claim_statement",
    "reviewer1", "reviewer1_status",
    "reviewer2", "reviewer2_status",
    "evidence_url",
    "evidence_excerpt",
    "evidence_published_at",
    "evidence_archived_url",
    "historical_content_verified",
    "independent_source_verified",
    "notes",
]


def mkdirs():
    BASE.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            data, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )


def read_json(path, default=None):
    if not path.exists():
        return default
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    if not path.exists():
        return []

    with path.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(
                    row, ensure_ascii=False
                ) + "\n"
            )


def read_jsonl(path):
    if not path.exists():
        return []

    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def http_get(url, max_bytes=3000000):
    headers = {
        "User-Agent": (
            "MUG-GNN-Research/1.0 "
            "(PHEME academic audit)"
        ),
        "Accept": "application/json",
    }

    token = os.getenv("GITHUB_TOKEN", "")
    if token and "api.github.com" in url:
        headers["Authorization"] = "Bearer " + token

    last_error = None

    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url, headers=headers
            )

            with urllib.request.urlopen(
                req, timeout=30
            ) as response:
                data = response.read(max_bytes + 1)

            if len(data) > max_bytes:
                raise RuntimeError(
                    "HTTP object exceeds size limit"
                )

            return data

        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(min(2 ** attempt, 6))

    raise RuntimeError(
        f"HTTP failure for {url}: {last_error}"
    )


def get_repo_file(path, max_bytes=3000000):
    """
    Cache each real repository object.
    No changes are made to source content.
    """
    mkdirs()

    key = hashlib.sha256(
        path.encode("utf-8")
    ).hexdigest()

    target = CACHE / (key + ".json.gz")

    if target.exists():
        with gzip.open(
            target, "rt", encoding="utf-8"
        ) as f:
            return json.load(f)

    url = RAW + urllib.parse.quote(
        path, safe="/"
    )

    raw = http_get(url, max_bytes=max_bytes)
    parsed = json.loads(raw.decode("utf-8"))

    with gzip.open(
        target, "wt", encoding="utf-8"
    ) as f:
        json.dump(parsed, f, ensure_ascii=False)

    return parsed


def inventory():
    mkdirs()
    path = BASE / "github_tree.json"

    if path.exists():
        tree = read_json(path)
    else:
        data = json.loads(
            http_get(
                API + "/git/trees/"
                + BRANCH + "?recursive=1",
                max_bytes=12000000,
            )
        )

        if data.get("truncated"):
            raise RuntimeError(
                "GitHub repository tree truncated"
            )

        tree = data.get("tree", [])
        save_json(path, tree)

    return {
        item["path"]: item
        for item in tree
        if (
            item.get("type") == "blob"
            and item["path"].startswith(PREFIX)
        )
    }


def edges_from_structure(structure):
    """
    PHEME nested structure:
      parent_id -> {child_id: {...}}

    Every edge comes from structure.json.
    """
    edges = []

    def visit(value, parent=None):
        if isinstance(value, dict):
            for key, children in value.items():
                node = str(key)

                if parent is not None:
                    edges.append((parent, node))

                visit(children, node)

        elif isinstance(value, list):
            for child in value:
                if isinstance(child, (int, str)):
                    if parent is not None:
                        edges.append(
                            (parent, str(child))
                        )
                else:
                    visit(child, parent)

    visit(structure)

    return sorted(set(edges))


def graph_properties(edges):
    nodes = set()
    children = defaultdict(list)
    indegree = Counter()

    for parent, child in edges:
        nodes.add(parent)
        nodes.add(child)
        children[parent].append(child)
        indegree[child] += 1

    roots = sorted(
        node for node in nodes
        if indegree[node] == 0
    )

    depths = {}

    queue = deque(
        (r, 0) for r in roots
    )

    while queue:
        node, depth = queue.popleft()

        if node in depths:
            continue

        depths[node] = depth

        for child in children[node]:
            queue.append((child, depth + 1))

    return {
        "nodes": nodes,
        "roots": roots,
        "depths": depths,
        "max_depth": max(
            depths.values(), default=0
        ),
        "branch_nodes": sum(
            len(set(children[n])) >= 2
            for n in nodes
        ),
        "acyclic_reachable": (
            len(depths) == len(nodes)
            and len(edges) == len(nodes) - len(roots)
            and all(v == 1 for v in indegree.values())
        ),
    }


def load_annotations():
    """
    Original files are JSON-lines with comments.
    Primary join key: threadid + tweetid.
    """
    mapping = {}

    for path in ANNOTATION_PATHS:
        raw = RAW + path

        # Cache original text separately.
        cache_name = (
            "annotation_"
            + ("en" if "/en-" in path else "de")
            + ".txt"
        )
        cache_path = BASE / cache_name

        if cache_path.exists():
            text = cache_path.read_text(
                encoding="utf-8"
            )
        else:
            text = http_get(
                raw, max_bytes=4000000
            ).decode("utf-8")

            cache_path.write_text(
                text, encoding="utf-8"
            )

        for line in text.splitlines():
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            if not isinstance(record, dict):
                continue

            thread = str(
                record.get("threadid", "")
            )
            tweet = str(
                record.get("tweetid", "")
            )

            if thread and tweet:
                mapping[(thread, tweet)] = record

    return mapping


def source_links(annotation):
    if not isinstance(annotation, dict):
        return []

    links = annotation.get("links", [])

    if isinstance(links, list):
        return links

    return []


def find_urls(tweet):
    urls = set()

    text = (
        tweet.get("full_text")
        or tweet.get("text")
        or ""
    )

    for url in URL_RE.findall(text):
        urls.add(
            url.rstrip(".,;:)]}")
        )

    entities = tweet.get("entities") or {}

    for item in entities.get("urls", []):
        value = (
            item.get("expanded_url")
            or item.get("url")
        )

        if value:
            urls.add(str(value))

    return sorted(urls)


def timestamp(value):
    if not value:
        return None

    if isinstance(value, datetime):
        return value

    for fmt in [
        "%a %b %d %H:%M:%S %z %Y",
        "%Y-%m-%dT%H:%M:%SZ",
    ]:
        try:
            dt = datetime.strptime(
                str(value), fmt
            )
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            pass

    try:
        dt = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )
        if dt.tzinfo is None:
            return None
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def iso(value):
    dt = timestamp(value)
    return (
        dt.isoformat().replace("+00:00", "Z")
        if dt else ""
    )


def thread_id_from_path(path):
    return path.split("/")[-2]


def thread_event_from_path(path):
    parts = path.split("/")

    i = parts.index("threads")
    language = parts[i + 1]
    event = parts[i + 2]

    return language, event


def collect(args):
    paths = inventory()
    annotations = load_annotations()

    structures = sorted(
        p for p in paths
        if p.endswith("/structure.json")
        and "/threads/" in p
    )

    print(
        "[INVENTORY] total structures:",
        len(structures),
        flush=True,
    )

    errors = []
    candidates = []

    def inspect(path):
        structure = get_repo_file(path)
        edges = edges_from_structure(structure)
        props = graph_properties(edges)

        language, event = (
            thread_event_from_path(path)
        )

        folder = path.rsplit("/", 1)[0]

        tweet_paths = [
            p for p in paths
            if p.startswith(folder + "/")
            and p.endswith(".json")
            and (
                "/source-tweets/" in p
                or "/source-tweet/" in p
                or "/reactions/" in p
            )
        ]

        return {
            "thread_id": thread_id_from_path(path),
            "language": language,
            "event": event,
            "path": path,
            "folder": folder,
            "nodes": len(props["nodes"]),
            "edges": len(edges),
            "max_depth": props["max_depth"],
            "branch_nodes": props["branch_nodes"],
            "valid_tree": props["acyclic_reachable"],
            "tweet_json_files": len(tweet_paths),
            "_tweet_paths": tweet_paths,
            "_structure_edges": edges,
            "_properties": props,
        }

    with ThreadPoolExecutor(
        max_workers=args.workers
    ) as pool:
        futures = {
            pool.submit(inspect, p): p
            for p in structures
        }

        for future in as_completed(futures):
            try:
                candidates.append(future.result())
            except Exception as exc:
                errors.append({
                    "path": futures[future],
                    "error": str(exc)[:250],
                })

    candidates.sort(
        key=lambda r: (
            -int(
                r["valid_tree"]
                and r["nodes"] >= args.min_nodes
                and r["branch_nodes"] >= 2
                and r["max_depth"] >= 2
            ),
            -min(r["nodes"], args.max_nodes),
            -r["branch_nodes"],
            -r["max_depth"],
            r["thread_id"],
        )
    )

    inventory_fields = [
        "thread_id", "language", "event",
        "path", "nodes", "edges",
        "max_depth", "branch_nodes",
        "valid_tree", "tweet_json_files",
    ]

    write_csv(
        BASE / "all_330_thread_inventory.csv",
        candidates,
        inventory_fields,
    )

    # Select reasonably sized, multi-level,
    # branched real conversations.
    eligible = [
        c for c in candidates
        if (
            c["valid_tree"]
            and args.min_nodes <= c["nodes"] <= args.max_nodes
            and c["branch_nodes"] >= 2
            and c["max_depth"] >= 2
        )
    ]

    # Round-robin events to reduce concentration.
    by_event = defaultdict(list)

    for candidate in eligible:
        by_event[candidate["event"]].append(
            candidate
        )

    selected = []

    while len(selected) < args.threads:
        advanced = False

        for event in sorted(by_event):
            if by_event[event] and len(selected) < args.threads:
                selected.append(
                    by_event[event].pop(0)
                )
                advanced = True

        if not advanced:
            break

    all_nodes = []
    all_edges = []
    threads = []
    missing_files = []

    for index, candidate in enumerate(selected, 1):
        tid = candidate["thread_id"]
        folder = candidate["folder"]

        annotation_path = (
            folder + "/annotation.json"
        )

        try:
            thread_annotation = get_repo_file(
                annotation_path
            )
        except Exception as exc:
            thread_annotation = {}
            missing_files.append({
                "thread_id": tid,
                "file": annotation_path,
                "reason": str(exc)[:200],
            })

        tweets = {}

        with ThreadPoolExecutor(
            max_workers=args.workers
        ) as pool:
            futures = {
                pool.submit(get_repo_file, path): path
                for path in candidate["_tweet_paths"]
            }

            for future in as_completed(futures):
                path = futures[future]

                try:
                    data = future.result()
                    tweet_id = str(
                        data.get("id_str")
                        or data.get("id")
                        or ""
                    )

                    if tweet_id:
                        tweets[tweet_id] = data

                except Exception as exc:
                    missing_files.append({
                        "thread_id": tid,
                        "file": path,
                        "reason": str(exc)[:200],
                    })

        graph_nodes = candidate[
            "_properties"
        ]["nodes"]

        graph_roots = set(
            candidate["_properties"]["roots"]
        )

        depths = candidate[
            "_properties"
        ]["depths"]

        parents = {}

        for parent, child in candidate[
            "_structure_edges"
        ]:
            parents[child] = parent

        recovered = 0

        for tweet_id in sorted(graph_nodes):
            tweet = tweets.get(tweet_id, {})
            txt = (
                tweet.get("full_text")
                or tweet.get("text")
                or ""
            )

            if txt.strip():
                recovered += 1

            label = annotations.get(
                (tid, tweet_id), {}
            )

            all_nodes.append({
                "thread_id": tid,
                "event": candidate["event"],
                "language": candidate["language"],
                "tweet_id": tweet_id,
                "parent_id": parents.get(tweet_id, ""),
                "depth": depths.get(tweet_id, -1),
                "created_at": iso(
                    tweet.get("created_at")
                ),
                "text": txt,
                "has_text": int(bool(txt.strip())),
                "has_timestamp": int(
                    bool(timestamp(tweet.get("created_at")))
                ),
                "support": label.get("support", ""),
                "certainty": label.get("certainty", ""),
                "evidentiality": label.get(
                    "evidentiality", ""
                ),
                "is_root": int(
                    tweet_id in graph_roots
                ),
                "urls": json.dumps(
                    find_urls(tweet),
                    ensure_ascii=False,
                ),
                "thread_is_rumour": (
                    thread_annotation.get(
                        "is_rumour", ""
                    )
                ),
                "thread_misinformation": (
                    thread_annotation.get(
                        "misinformation", ""
                    )
                ),
                "thread_true": (
                    thread_annotation.get(
                        "true", ""
                    )
                ),
                "thread_category": (
                    thread_annotation.get(
                        "category", ""
                    )
                ),
                "thread_is_turnaround": (
                    thread_annotation.get(
                        "is_turnaround", ""
                    )
                ),
            })

        for parent, child in candidate[
            "_structure_edges"
        ]:
            all_edges.append({
                "thread_id": tid,
                "parent_id": parent,
                "child_id": child,
                "relation": "REPLY_TO",
                "observed": 1,
                "claim_transmission_verified": 0,
            })

        threads.append({
            "thread_id": tid,
            "event": candidate["event"],
            "language": candidate["language"],
            "nodes": candidate["nodes"],
            "edges": candidate["edges"],
            "max_depth": candidate["max_depth"],
            "branch_nodes": candidate["branch_nodes"],
            "texts_recovered": recovered,
            "text_coverage": round(
                recovered / max(candidate["nodes"], 1), 4
            ),
            "thread_annotation": thread_annotation,
            "raw_source_links": source_links(
                thread_annotation
            ),
            "repository_folder": folder,
        })

        print(
            f"[COLLECT {index}/{len(selected)}] "
            f"event={candidate['event']} "
            f"thread={tid} "
            f"nodes={candidate['nodes']} "
            f"texts={recovered}",
            flush=True,
        )

    write_csv(
        BASE / "real_nodes.csv",
        all_nodes,
        NODE_FIELDS,
    )

    write_csv(
        BASE / "real_reply_edges.csv",
        all_edges,
        EDGE_FIELDS,
    )

    write_jsonl(
        BASE / "real_threads.jsonl",
        threads,
    )

    write_csv(
        BASE / "download_errors.csv",
        missing_files + errors,
        ["thread_id", "file", "reason", "path", "error"],
    )

    summary = {
        "inventory_threads": len(structures),
        "structure_files_read": len(candidates),
        "eligible_threads": len(eligible),
        "selected_threads": len(threads),
        "real_nodes": len(all_nodes),
        "real_reply_edges": len(all_edges),
        "texts_recovered": sum(
            int(r["has_text"]) for r in all_nodes
        ),
        "node_stance_annotations": sum(
            bool(r["support"]) for r in all_nodes
        ),
        "thread_annotation_files": len(threads),
        "download_errors": (
            len(missing_files) + len(errors)
        ),
        "verified_origin_gold": 0,
        "verified_claim_transmission_edges": 0,
    }

    save_json(
        BASE / "collection_summary.json",
        summary,
    )

    print_summary(
        "STEP 123 — COLLECTION",
        summary,
    )


def print_summary(title, values):
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)

    for key, value in values.items():
        print(f"{key}: {value}")


def audit(args):
    nodes = read_csv(BASE / "real_nodes.csv")
    edges = read_csv(BASE / "real_reply_edges.csv")
    threads = read_jsonl(
        BASE / "real_threads.jsonl"
    )

    by_thread = defaultdict(list)
    edge_by_thread = defaultdict(list)

    for node in nodes:
        by_thread[node["thread_id"]].append(node)

    for edge in edges:
        edge_by_thread[
            edge["thread_id"]
        ].append(edge)

    audit_rows = []

    for thread in threads:
        tid = thread["thread_id"]
        ns = by_thread[tid]
        es = edge_by_thread[tid]

        ids = {
            r["tweet_id"] for r in ns
        }

        pairs = [
            (e["parent_id"], e["child_id"])
            for e in es
        ]

        prop = graph_properties(pairs)

        missing_endpoint = sum(
            p not in ids or c not in ids
            for p, c in pairs
        )

        missing_text = sum(
            not r["text"].strip()
            for r in ns
        )

        missing_time = sum(
            not timestamp(r["created_at"])
            for r in ns
        )

        inversions = 0
        times = {
            r["tweet_id"]: timestamp(
                r["created_at"]
            )
            for r in ns
        }

        for p, c in pairs:
            if (
                times.get(p)
                and times.get(c)
                and times[p] > times[c]
            ):
                inversions += 1

        valid = (
            prop["acyclic_reachable"]
            and len(prop["roots"]) == 1
            and not missing_endpoint
            and not missing_text
            and not missing_time
            and not inversions
            and len(ns) >= args.min_nodes
        )

        audit_rows.append({
            "thread_id": tid,
            "event": thread["event"],
            "nodes": len(ns),
            "edges": len(es),
            "roots": len(prop["roots"]),
            "max_depth": prop["max_depth"],
            "branch_nodes": prop["branch_nodes"],
            "missing_text": missing_text,
            "missing_timestamp": missing_time,
            "missing_edge_endpoint": missing_endpoint,
            "time_inversions": inversions,
            "graph_valid": int(
                prop["acyclic_reachable"]
            ),
            "eligible_for_review": int(valid),
        })

    write_csv(
        BASE / "graph_integrity_audit.csv",
        audit_rows,
        list(audit_rows[0]) if audit_rows else [
            "thread_id"
        ],
    )

    summary = {
        "threads_checked": len(audit_rows),
        "structurally_valid": sum(
            r["graph_valid"] for r in audit_rows
        ),
        "eligible_for_review": sum(
            r["eligible_for_review"]
            for r in audit_rows
        ),
        "total_missing_texts": sum(
            r["missing_text"] for r in audit_rows
        ),
        "total_time_inversions": sum(
            r["time_inversions"]
            for r in audit_rows
        ),
    }

    save_json(
        BASE / "audit_summary.json",
        summary,
    )

    print_summary(
        "STEP 123 — GRAPH AUDIT",
        summary,
    )


def review(args):
    nodes = read_csv(BASE / "real_nodes.csv")
    audit_rows = read_csv(
        BASE / "graph_integrity_audit.csv"
    )
    threads = {
        x["thread_id"]: x
        for x in read_jsonl(
            BASE / "real_threads.jsonl"
        )
    }

    eligible = {
        r["thread_id"]
        for r in audit_rows
        if r["eligible_for_review"] == "1"
    }

    # Preserve any reviewer entries on reruns.
    previous_path = BASE / "origin_review_queue.csv"

    previous = {
        (r["thread_id"], r["tweet_id"]): r
        for r in read_csv(previous_path)
    }

    output = []

    for node in nodes:
        if node["thread_id"] not in eligible:
            continue

        tid = node["thread_id"]

        existing = previous.get(
            (tid, node["tweet_id"]), {}
        )

        thread = threads[tid]

        row = {
            "thread_id": tid,
            "event": node["event"],
            "tweet_id": node["tweet_id"],
            "parent_id": node["parent_id"],
            "created_at": node["created_at"],
            "text": node["text"],
            "support": node["support"],
            "certainty": node["certainty"],
            "evidentiality": node["evidentiality"],
            "thread_misinformation": (
                node["thread_misinformation"]
            ),
            "thread_true": node["thread_true"],
            "tweet_urls": node["urls"],
            "thread_source_links": json.dumps(
                thread["raw_source_links"],
                ensure_ascii=False,
            ),
        }

        editable = REVIEW_FIELDS[
            REVIEW_FIELDS.index("claim_id"):
        ]

        for field in editable:
            row[field] = existing.get(field, "")

        output.append(row)

    output.sort(
        key=lambda r: (
            r["thread_id"],
            r["created_at"],
            r["tweet_id"],
        )
    )

    write_csv(
        previous_path,
        output,
        REVIEW_FIELDS,
    )

    summary = {
        "rows_requiring_review": len(output),
        "eligible_threads": len({
            r["thread_id"] for r in output
        }),
        "two_reviewers_required": True,
        "unsupported_gold_automatically_assigned": 0,
        "statuses": sorted(STATUS_SET),
    }

    print_summary(
        "STEP 124 — REVIEW QUEUE",
        summary,
    )


def reviewed_status(row):
    a = row.get(
        "reviewer1_status", ""
    ).strip().upper()

    b = row.get(
        "reviewer2_status", ""
    ).strip().upper()

    p1 = row.get("reviewer1", "").strip()
    p2 = row.get("reviewer2", "").strip()

    if (
        not p1 or not p2
        or p1 == p2
        or a not in STATUS_SET
        or b not in STATUS_SET
        or a != b
    ):
        return "UNKNOWN"

    return a


def evidence_qualified(row):
    """
    Mechanical completeness check for reviewers'
    historical evidence attestations.

    This CANNOT verify an external webpage's
    factual content by itself.
    """

    if not row.get("evidence_url", "").startswith(
        ("https://", "http://")
    ):
        return False

    if not row.get(
        "evidence_excerpt", ""
    ).strip():
        return False

    if row.get(
        "historical_content_verified", ""
    ).strip().upper() != "YES":
        return False

    if row.get(
        "independent_source_verified", ""
    ).strip().upper() != "YES":
        return False

    published = timestamp(
        row.get("evidence_published_at")
    )

    posted = timestamp(
        row.get("created_at")
    )

    if not published or not posted:
        return False

    return published <= posted


def finalize(args):
    rows = read_csv(
        BASE / "origin_review_queue.csv"
    )

    if not rows:
        raise RuntimeError(
            "Run collect, audit, review first"
        )

    by_thread = defaultdict(list)
    for row in rows:
        by_thread[
            row["thread_id"]
        ].append(row)

    certified = []
    decisions = []

    for tid, group in by_thread.items():
        group.sort(
            key=lambda r: (
                r["created_at"],
                r["tweet_id"],
            )
        )

        claim_ids = sorted({
            r["claim_id"].strip()
            for r in group
            if r["claim_id"].strip()
        })

        for claim_id in claim_ids:
            relevant = [
                r for r in group
                if r["claim_id"].strip() == claim_id
            ]

            status_by_id = {
                r["tweet_id"]: reviewed_status(r)
                for r in relevant
            }

            candidates = [
                r for r in relevant
                if status_by_id[r["tweet_id"]]
                in ("UNSUPPORTED", "REFUTED")
                and evidence_qualified(r)
            ]

            candidates.sort(
                key=lambda r: (
                    r["created_at"],
                    r["tweet_id"],
                )
            )

            chosen = None
            reason = ""

            if not candidates:
                reason = "NO_EVIDENCE_QUALIFIED_CANDIDATE"

            else:
                candidate = candidates[0]
                candidate_time = timestamp(
                    candidate["created_at"]
                )

                # To claim FIRST within the observed
                # thread, every earlier node must be
                # reviewed for this SAME claim.
                earlier = [
                    r for r in group
                    if timestamp(r["created_at"])
                    and timestamp(r["created_at"])
                    <= candidate_time
                ]

                earlier_ids = {
                    r["tweet_id"]
                    for r in earlier
                }

                reviewed_ids = {
                    r["tweet_id"]
                    for r in relevant
                    if reviewed_status(r) != "UNKNOWN"
                }

                if not earlier_ids.issubset(
                    reviewed_ids
                ):
                    reason = (
                        "EARLIER_NODES_NOT_ADJUDICATED"
                    )

                elif any(
                    (
                        status_by_id.get(
                            r["tweet_id"]
                        ) in (
                            "UNSUPPORTED",
                            "REFUTED",
                        )
                        and r["tweet_id"]
                        != candidate["tweet_id"]
                    )
                    for r in earlier
                ):
                    reason = (
                        "EARLIER_OR_TIED_UNSUPPORTED"
                    )

                elif any(
                    status_by_id.get(
                        r["tweet_id"]
                    ) == "UNKNOWN"
                    for r in earlier
                ):
                    reason = "UNKNOWN_EARLIER_STATE"

                else:
                    chosen = candidate
                    reason = (
                        "REVIEWER_ATTESTED_"
                        "OBSERVED_FIRST"
                    )

            decisions.append({
                "thread_id": tid,
                "claim_id": claim_id,
                "origin_tweet_id": (
                    chosen["tweet_id"]
                    if chosen else ""
                ),
                "status": (
                    "REVIEWER_ATTESTED"
                    if chosen else "UNKNOWN"
                ),
                "reason": reason,
            })

            if chosen:
                certified.append({
                    "thread_id": tid,
                    "event": chosen["event"],
                    "claim_id": claim_id,
                    "claim_statement": chosen[
                        "claim_statement"
                    ],
                    "origin_tweet_id": (
                        chosen["tweet_id"]
                    ),
                    "origin_timestamp": (
                        chosen["created_at"]
                    ),
                    "evidence_url": (
                        chosen["evidence_url"]
                    ),
                    "evidence_excerpt": (
                        chosen["evidence_excerpt"]
                    ),
                    "evidence_published_at": (
                        chosen[
                            "evidence_published_at"
                        ]
                    ),
                    "certification": (
                        "REVIEWER_ATTESTED"
                    ),
                    "scope": (
                        "FIRST_WITHIN_OBSERVED_THREAD"
                    ),
                })

    write_csv(
        BASE / "origin_adjudication_decisions.csv",
        decisions,
        [
            "thread_id",
            "claim_id",
            "origin_tweet_id",
            "status",
            "reason",
        ],
    )

    write_csv(
        BASE / "certified_origin_candidates.csv",
        certified,
        [
            "thread_id",
            "event",
            "claim_id",
            "claim_statement",
            "origin_tweet_id",
            "origin_timestamp",
            "evidence_url",
            "evidence_excerpt",
            "evidence_published_at",
            "certification",
            "scope",
        ],
    )

    summary = {
        "reviewed_threads": len(by_thread),
        "claim_tasks": len(decisions),
        "reviewer_attested_origins": len(certified),
        "unknown_claim_tasks": sum(
            r["status"] == "UNKNOWN"
            for r in decisions
        ),
        "external_evidence_machine_verified": False,
        "global_first_origin_claimed": False,
        "claim_transmission_verified": 0,
    }

    save_json(
        BASE / "gold_readiness.json",
        summary,
    )

    print_summary(
        "STEP 125 — ORIGIN ADJUDICATION",
        summary,
    )


def training_data():
    nodes = read_csv(BASE / "real_nodes.csv")
    edges = read_csv(
        BASE / "real_reply_edges.csv"
    )
    gold = read_csv(
        BASE / "certified_origin_candidates.csv"
    )

    by_nodes = defaultdict(list)
    by_edges = defaultdict(list)

    for row in nodes:
        by_nodes[
            row["thread_id"]
        ].append(row)

    for edge in edges:
        by_edges[
            edge["thread_id"]
        ].append(edge)

    # One task per (thread, claim).
    examples = []

    for item in gold:
        if item["certification"] != "REVIEWER_ATTESTED":
            continue

        tid = item["thread_id"]
        ordered = sorted(
            by_nodes[tid],
            key=lambda r: (
                r["created_at"], r["tweet_id"]
            )
        )

        ids = [
            r["tweet_id"] for r in ordered
        ]

        if item["origin_tweet_id"] not in ids:
            continue

        if not all(
            r["text"].strip() and r["created_at"]
            for r in ordered
        ):
            continue

        index = {
            tid_: i
            for i, tid_ in enumerate(ids)
        }

        pairs = [
            (
                index[e["parent_id"]],
                index[e["child_id"]],
            )
            for e in by_edges[tid]
            if (
                e["parent_id"] in index
                and e["child_id"] in index
            )
        ]

        examples.append({
            "thread_id": tid,
            "event": item["event"],
            "claim_id": item["claim_id"],
            "gold": index[
                item["origin_tweet_id"]
            ],
            "texts": [
                r["text"] for r in ordered
            ],
            "times": [
                r["created_at"] for r in ordered
            ],
            "edges": pairs,
        })

    return examples


def features(example, dimension=128):
    import numpy as np

    texts = example["texts"]
    n = len(texts)

    x = np.zeros(
        (n, dimension + 2),
        dtype=np.float32,
    )

    for i, text in enumerate(texts):
        tokens = re.findall(
            r"(?u)\b\w+\b",
            text.lower()
        )

        for token in tokens:
            digest = hashlib.sha256(
                token.encode("utf-8")
            ).digest()

            bucket = (
                int.from_bytes(
                    digest[:4], "big"
                ) % dimension
            )

            x[i, bucket] += 1

        norm = np.linalg.norm(
            x[i, :dimension]
        )

        if norm:
            x[i, :dimension] /= norm

    times = [
        timestamp(t) for t in example["times"]
    ]

    t0 = min(times)
    offsets = [
        (t - t0).total_seconds()
        for t in times
    ]

    max_offset = max(max(offsets), 1)

    for i, offset in enumerate(offsets):
        x[i, dimension] = (
            offset / max_offset
        )

        # Text length, not Gold-derived.
        x[i, dimension + 1] = min(
            len(texts[i]) / 280, 1
        )

    a = np.zeros(
        (n, n), dtype=np.float32
    )

    # Undirected reply neighborhood for a
    # two-layer message-passing comparison.
    for p, c in example["edges"]:
        a[p, c] = 1
        a[c, p] = 1

    degree = a.sum(
        axis=1, keepdims=True
    )

    a /= np.maximum(degree, 1)

    return x, a


def train(args):
    try:
        import numpy as np
        import torch
        from torch import nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError(
            "Train stage requires PyTorch and numpy "
            "in existing .venv-drl"
        ) from exc

    examples = training_data()

    events = sorted({
        x["event"] for x in examples
    })

    if (
        len(examples) < args.min_gold
        or len(events) < 3
    ):
        print_summary(
            "TRAINING BLOCKED — INSUFFICIENT GOLD",
            {
                "eligible_claim_tasks": len(examples),
                "independent_events": len(events),
                "minimum_claim_tasks": args.min_gold,
                "minimum_events": 3,
                "reason": (
                    "No fabricated or weak-label Gold "
                    "is permitted in formal training."
                ),
            },
        )
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(2)

    # Event-disjoint split to limit leakage
    # from near-identical event-specific claims.
    rng = random.Random(args.seed)
    rng.shuffle(events)

    test_event = events[0]
    val_event = events[1]

    train_ex = [
        e for e in examples
        if e["event"] not in (
            test_event, val_event
        )
    ]

    val_ex = [
        e for e in examples
        if e["event"] == val_event
    ]

    test_ex = [
        e for e in examples
        if e["event"] == test_event
    ]

    if not (
        train_ex and val_ex and test_ex
    ):
        print(
            "[BLOCKED] Empty event-disjoint split"
        )
        return

    class RankNet(nn.Module):
        def __init__(self, graph=False):
            super().__init__()
            self.graph = graph
            self.enc = nn.Linear(130, 64)
            self.self1 = nn.Linear(64, 64)
            self.neigh1 = nn.Linear(
                64, 64, bias=False
            )
            self.self2 = nn.Linear(64, 64)
            self.neigh2 = nn.Linear(
                64, 64, bias=False
            )
            self.head = nn.Linear(64, 1)

        def forward(self, x, a):
            h = F.relu(self.enc(x))

            if self.graph:
                h = F.relu(
                    self.self1(h)
                    + self.neigh1(a @ h)
                )
                h = F.relu(
                    self.self2(h)
                    + self.neigh2(a @ h)
                )

            return self.head(h).squeeze(-1)

    def tensors(ex):
        x, a = features(ex)
        return (
            torch.from_numpy(x),
            torch.from_numpy(a),
            torch.tensor(
                [ex["gold"]],
                dtype=torch.long,
            ),
        )

    prepared = {
        id(ex): tensors(ex)
        for ex in examples
    }

    results = []
    model_results = {}

    for name, use_graph in [
        ("TEXT_TIME", False),
        ("TWO_HOP_GNN", True),
    ]:
        torch.manual_seed(args.seed)

        model = RankNet(
            graph=use_graph
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.002,
            weight_decay=0.001,
        )

        best_val = float("inf")
        best_weights = None

        for epoch in range(args.epochs):
            model.train()

            shuffled = train_ex[:]
            rng.shuffle(shuffled)

            for ex in shuffled:
                x, a, y = prepared[id(ex)]

                score = model(x, a).unsqueeze(0)

                loss = F.cross_entropy(
                    score, y
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            model.eval()

            with torch.no_grad():
                losses = []

                for ex in val_ex:
                    x, a, y = prepared[id(ex)]

                    loss = F.cross_entropy(
                        model(x, a).unsqueeze(0),
                        y,
                    )

                    losses.append(float(loss))

                val_loss = sum(losses) / len(losses)

            if val_loss < best_val:
                best_val = val_loss

                best_weights = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }

        model.load_state_dict(best_weights)
        model.eval()

        correct = 0

        with torch.no_grad():
            for ex in test_ex:
                x, a, y = prepared[id(ex)]

                scores = model(x, a)
                probs = F.softmax(
                    scores, dim=0
                )

                pred = int(
                    scores.argmax()
                )

                correct += int(
                    pred == ex["gold"]
                )

                results.append({
                    "model": name,
                    "event": ex["event"],
                    "thread_id": ex["thread_id"],
                    "claim_id": ex["claim_id"],
                    "gold": ex["gold"],
                    "predicted": pred,
                    "correct": int(
                        pred == ex["gold"]
                    ),
                    "confidence": float(
                        probs.max()
                    ),
                })

        model_results[name] = {
            "test_accuracy": (
                correct / len(test_ex)
            ),
            "test_examples": len(test_ex),
            "validation_loss": best_val,
        }

    write_csv(
        BASE / "model_predictions.csv",
        results,
        [
            "model", "event",
            "thread_id", "claim_id",
            "gold", "predicted",
            "correct", "confidence",
        ],
    )

    summary = {
        "gold_tasks": len(examples),
        "events": len(events),
        "train_tasks": len(train_ex),
        "validation_tasks": len(val_ex),
        "test_tasks": len(test_ex),
        "test_event": test_event,
        "validation_event": val_event,
        "models": model_results,
        "note": (
            "Exploratory supervised results. "
            "One event-disjoint split only; "
            "do not claim statistical superiority."
        ),
    }

    save_json(
        BASE / "training_summary.json",
        summary,
    )

    print_summary(
        "STEP 125 — GNN EXPERIMENT",
        summary,
    )


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--stage",
        choices=[
            "collect",
            "audit",
            "review",
            "finalize",
            "train",
        ],
        required=True,
    )

    p.add_argument(
        "--threads", type=int, default=30
    )

    p.add_argument(
        "--min-nodes", type=int, default=10
    )

    p.add_argument(
        "--max-nodes", type=int, default=100
    )

    p.add_argument(
        "--workers", type=int, default=4
    )

    p.add_argument(
        "--min-gold", type=int, default=20
    )

    p.add_argument(
        "--epochs", type=int, default=30
    )

    p.add_argument(
        "--seed", type=int, default=42
    )

    args = p.parse_args()
    mkdirs()

    if args.stage == "collect":
        collect(args)

    elif args.stage == "audit":
        audit(args)

    elif args.stage == "review":
        review(args)

    elif args.stage == "finalize":
        finalize(args)

    elif args.stage == "train":
        train(args)


if __name__ == "__main__":
    main()
