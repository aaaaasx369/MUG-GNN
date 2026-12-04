#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 110
Recover real Wikipedia revision content.

Input:
  outputs/mug_gnn_real/step99c/revision_chains.jsonl

Output:
  step110/revision_cache/*.json.gz
  step110/revision_inventory.csv
  step110/real_revision_diffs.csv
  step110/real_evidence_review.csv
  step110/download_failures.csv (when applicable)
  step110/summary.json

Does NOT assign unsupported-origin Gold.
No new pip packages required.
"""

import argparse
import csv
import difflib
import gzip
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from collections import Counter
from pathlib import Path


API = "https://en.wikipedia.org/w/api.php"

BASE = Path("outputs/mug_gnn_real/step110")

INPUT = Path(
    "outputs/mug_gnn_real/step99c/"
    "revision_chains.jsonl"
)


def digest(value):
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def write_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def get_title(chain):
    page = chain.get("page", {})

    if isinstance(page, dict):
        return (
            page.get("title")
            or page.get("page_title")
            or ""
        )

    return str(page or "")


def read_chains(path):
    chains = []

    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chains.append(json.loads(line))

    return chains


def read_cache(revid, cache_dir):
    path = cache_dir / f"{revid}.json.gz"

    if not path.exists():
        return None

    try:
        with gzip.open(
            path, "rt", encoding="utf-8"
        ) as f:
            data = json.load(f)

        if str(data.get("revid")) != str(revid):
            return None

        if not isinstance(data.get("content"), str):
            return None

        return data

    except (OSError, ValueError, TypeError):
        return None


def save_cache(revision, cache_dir):
    path = cache_dir / (
        f"{revision['revid']}.json.gz"
    )

    tmp = path.with_suffix(".tmp")

    with gzip.open(
        tmp, "wt", encoding="utf-8"
    ) as f:

        json.dump(
            revision,
            f,
            ensure_ascii=False,
        )

    tmp.replace(path)


def fetch_batch(ids, user_agent, timeout):
    params = {
        "action": "query",
        "prop": "revisions",
        "revids": "|".join(map(str, ids)),
        "rvprop": "ids|timestamp|content|sha1",
        "rvslots": "main",
        "format": "json",
        "formatversion": "2",
        "maxlag": "5",
    }

    url = API + "?" + urllib.parse.urlencode(
        params
    )

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/json",
        },
    )

    with urllib.request.urlopen(
        req,
        timeout=timeout,
    ) as response:

        raw = response.read(
            20 * 1024 * 1024 + 1
        )

    if len(raw) > 20 * 1024 * 1024:
        raise RuntimeError(
            "Response exceeded 20 MiB safety limit"
        )

    data = json.loads(
        raw.decode("utf-8")
    )

    if "error" in data:
        raise RuntimeError(
            str(data["error"])
        )

    found = {}

    for page in data.get(
        "query", {}
    ).get("pages", []):

        for rev in page.get("revisions", []):

            content = rev.get(
                "slots", {}
            ).get(
                "main", {}
            ).get("content")

            if content is None:
                content = rev.get("*")

            if not isinstance(content, str):
                continue

            revid = str(rev["revid"])

            found[revid] = {
                "revid": revid,
                "parentid": rev.get("parentid"),
                "timestamp": rev.get("timestamp"),
                "title": page.get("title"),
                "pageid": page.get("pageid"),
                "api_sha1": rev.get("sha1"),
                "content": content,
                "content_sha256": digest(content),
                "source_api": API,
                "url": (
                    "https://en.wikipedia.org/"
                    "w/index.php?oldid=" + revid
                ),
            }

    return found


def retrieve(
    ids,
    cache_dir,
    user_agent,
    timeout,
    pause,
):
    recovered = {}
    failures = []

    missing = []

    for revid in ids:
        cached = read_cache(
            revid, cache_dir
        )

        if cached is not None:
            recovered[revid] = cached
        else:
            missing.append(revid)

    print(
        f"[CACHE] {len(recovered)}/{len(ids)}",
        flush=True,
    )

    # Use small batches to avoid large historical
    # page responses and API request failures.
    batch_size = 5

    for start in range(
        0, len(missing), batch_size
    ):

        batch = missing[
            start:start + batch_size
        ]

        try:
            found = None

            for attempt in range(3):
                try:
                    found = fetch_batch(
                        batch,
                        user_agent,
                        timeout,
                    )
                    break

                except Exception as e:
                    if attempt == 2:
                        raise

                    time.sleep(
                        2 * (attempt + 1)
                    )

            for revid, revision in found.items():
                save_cache(
                    revision, cache_dir
                )
                recovered[revid] = revision

            for revid in batch:
                if revid not in found:
                    failures.append({
                        "revision_id": revid,
                        "reason": (
                            "API did not return "
                            "visible revision content"
                        ),
                    })

        except Exception as e:

            for revid in batch:
                failures.append({
                    "revision_id": revid,
                    "reason": str(e)[:350],
                })

        finished = min(
            start + batch_size,
            len(missing),
        )

        print(
            f"[FETCH] {finished}/{len(missing)} "
            f"recovered={len(recovered)} "
            f"failed={len(failures)}",
            flush=True,
        )

        if start + batch_size < len(missing):
            time.sleep(pause)

    return recovered, failures


def diff_content(before, after):
    if before == after:
        return {
            "status": "NO_CHANGE",
            "added": "",
            "removed": "",
            "added_count": 0,
            "removed_count": 0,
        }

    before_lines = before.splitlines()
    after_lines = after.splitlines()

    matcher = difflib.SequenceMatcher(
        None,
        before_lines,
        after_lines,
        autojunk=False,
    )

    added = []
    removed = []

    for tag, a1, a2, b1, b2 in (
        matcher.get_opcodes()
    ):
        if tag in ("replace", "delete"):
            removed.extend(
                before_lines[a1:a2]
            )

        if tag in ("replace", "insert"):
            added.extend(
                after_lines[b1:b2]
            )

    return {
        "status": "TEXT_CHANGED",
        "added": "\n".join(added)[:1600],
        "removed": "\n".join(removed)[:1200],
        "added_count": len(added),
        "removed_count": len(removed),
    }


def candidate_sources(text):
    urls = re.findall(
        r"https?://[^\s<>{}\[\]|]+",
        text,
    )

    cleaned = []

    for url in urls:
        url = url.rstrip(".,;:'\")")

        if url not in cleaned:
            cleaned.append(url)

    return " | ".join(
        cleaned[:8]
    )


def process(chains, recovered, out):

    inventory = []
    transitions = []
    review = []

    for chain in chains:
        cid = chain.get("chain_id", "")
        title = get_title(chain)
        nodes = chain.get("nodes", [])

        for i, node in enumerate(nodes):

            rid = str(
                node.get("revision_id", "")
            )

            current = recovered.get(rid)

            supplied_hash = str(
                node.get(
                    "content_sha256", ""
                )
            ).lower()

            if current:
                retrieved_hash = current[
                    "content_sha256"
                ]

                if not supplied_hash:
                    hash_status = "NO_ORIGINAL_HASH"

                elif supplied_hash == retrieved_hash:
                    hash_status = "MATCH"

                else:
                    hash_status = (
                        "MISMATCH_OR_DIFFERENT_"
                        "CONTENT_NORMALIZATION"
                    )

            else:
                retrieved_hash = ""
                hash_status = "CONTENT_UNAVAILABLE"

            inventory.append({
                "chain_id": cid,
                "title": title,
                "ordinal": i,
                "revision_id": rid,
                "original_timestamp": (
                    node.get("timestamp", "")
                ),
                "retrieved_timestamp": (
                    current.get("timestamp", "")
                    if current else ""
                ),
                "original_sha256": supplied_hash,
                "retrieved_sha256": retrieved_hash,
                "hash_status": hash_status,
                "retrieved": int(
                    current is not None
                ),
                "url": (
                    current["url"]
                    if current else ""
                ),
            })

        for i in range(1, len(nodes)):

            previous = nodes[i - 1]
            current = nodes[i]

            prev_id = str(
                previous.get("revision_id", "")
            )

            curr_id = str(
                current.get("revision_id", "")
            )

            a = recovered.get(prev_id)
            b = recovered.get(curr_id)

            if a is None or b is None:
                status = "CONTENT_UNAVAILABLE"
                delta = {
                    "added": "",
                    "removed": "",
                    "added_count": 0,
                    "removed_count": 0,
                }

            else:
                delta = diff_content(
                    a["content"],
                    b["content"],
                )

                status = delta["status"]

            parent_id = str(
                current.get(
                    "parent_revision_id", ""
                )
            )

            if not parent_id:
                parent_status = "NOT_RECORDED"

            elif parent_id == prev_id:
                parent_status = "MATCH"

            else:
                parent_status = "MISMATCH"

            tid = digest(
                f"{cid}|{prev_id}|{curr_id}|{i}"
            )[:16]

            row = {
                "transition_id": tid,
                "chain_id": cid,
                "title": title,
                "ordinal": i,
                "previous_revision": prev_id,
                "current_revision": curr_id,
                "parent_chain_status": parent_status,
                "content_status": status,
                "added_line_count": delta["added_count"],
                "removed_line_count": delta["removed_count"],
                "added_excerpt": delta["added"],
                "removed_excerpt": delta["removed"],
                "source_candidates_unverified": (
                    candidate_sources(
                        delta["added"]
                    )
                ),
                "previous_url": (
                    a["url"] if a else ""
                ),
                "current_url": (
                    b["url"] if b else ""
                ),
                "diff_url": (
                    "https://en.wikipedia.org/"
                    "w/index.php?diff="
                    + curr_id
                    + "&oldid="
                    + prev_id
                ),
            }

            transitions.append(row)

            review.append({
                **row,
                "claim_under_review": "",
                "reviewer_1": "",
                "reviewer_1_label": "",
                "reviewer_2": "",
                "reviewer_2_label": "",
                "verified_source_url": "",
                "source_evidence_excerpt": "",
                "source_supports_claim": "",
                "first_appearance_verified": "",
                "independent_provenance_verified": "",
                "review_notes": "",
            })

    write_csv(
        out / "revision_inventory.csv",
        inventory
    )

    write_csv(
        out / "real_revision_diffs.csv",
        transitions
    )

    write_csv(
        out / "real_evidence_review.csv",
        review
    )

    counts = Counter(
        row["content_status"]
        for row in transitions
    )

    hash_counts = Counter(
        row["hash_status"]
        for row in inventory
    )

    result = {
        "chains": len(chains),
        "revision_occurrences": len(inventory),
        "unique_revisions_requested": len({
            r["revision_id"]
            for r in inventory
        }),
        "unique_revisions_recovered": len({
            r["revision_id"]
            for r in inventory
            if r["retrieved"]
        }),
        "total_transitions": len(transitions),
        "transition_status": dict(counts),
        "hash_status": dict(hash_counts),
        "verified_unsupported_gold": 0,
        "verified_propagation_origin_gold": 0,
        "automatic_gold_assignment": False,
        "note": (
            "Observed textual differences do not "
            "establish unsupported claims or "
            "information propagation origins."
        ),
    }

    (out / "summary.json").write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input", default=str(INPUT)
    )

    parser.add_argument(
        "--out", default=str(BASE)
    )

    parser.add_argument(
        "--user-agent",
        default=(
            "MUG-GNN-Research/0.1 "
            "(academic revision-history analysis)"
        ),
    )

    parser.add_argument(
        "--timeout", type=int, default=25
    )

    parser.add_argument(
        "--pause", type=float, default=1.0
    )

    parser.add_argument(
        "--offline",
        action="store_true"
    )

    args = parser.parse_args()

    out = Path(args.out)
    cache = out / "revision_cache"

    cache.mkdir(
        parents=True,
        exist_ok=True
    )

    chains = read_chains(
        Path(args.input)
    )

    ids = sorted({
        str(node["revision_id"])
        for chain in chains
        for node in chain.get("nodes", [])
        if str(
            node.get("revision_id", "")
        ).isdigit()
    }, key=int)

    print(
        "[INFO] Chains:",
        len(chains),
        flush=True
    )

    print(
        "[INFO] Unique revision IDs:",
        len(ids),
        flush=True
    )

    if args.offline:

        recovered = {
            rid: read_cache(rid, cache)
            for rid in ids
        }

        recovered = {
            k: v
            for k, v in recovered.items()
            if v is not None
        }

        failures = []

    else:
        recovered, failures = retrieve(
            ids,
            cache,
            args.user_agent,
            args.timeout,
            args.pause,
        )

    if failures:
        write_csv(
            out / "download_failures.csv",
            failures
        )

    result = process(
        chains,
        recovered,
        out
    )

    print()
    print("=" * 75)
    print("STEP 110 — REAL REVISION CONTENT RECOVERY")
    print("=" * 75)

    for key, value in result.items():
        print(f"{key}: {value}")

    print()
    print(
        "[INFO] Download failures:",
        len(failures)
    )

    print(
        "[INFO] Gold labels created:",
        0
    )

    if result["unique_revisions_recovered"] == 0:
        print(
            "[WARNING] No revision content "
            "was recovered."
        )
        print(
            "Check download_failures.csv "
            "and Wikipedia API access."
        )

    print("[DONE] STEP 110 COMPLETE")


if __name__ == "__main__":
    main()
