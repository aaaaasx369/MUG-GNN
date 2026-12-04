#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 120 — Real Provenance Branch Discovery

Objective:
Find verifiable shared-source citation relationships
in historical Wikipedia revisions.

Sources:
1. Cached real revisions from Step 110.
2. Historical Wikipedia versions discovered using
   current external-link usage (discovery only).

Strict constraints:
- Citation edges require URLs in actual historical text.
- Only historical revisions at/before cutoff are used.
- Source sharing is NOT claim transmission.
- Same text is NOT sufficient to prove transmission.
- Do not generate unsupported-origin gold.

Python standard library only.
"""

import argparse
import csv
import gzip
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request

from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("outputs/mug_gnn_real")
OUT = ROOT / "step120"
CHAINS = ROOT / "step99c/revision_chains.jsonl"
CACHE = ROOT / "step110/revision_cache"

API = "https://en.wikipedia.org/w/api.php"

CUTOFF = "2019-07-18T19:43:19Z"

URL_RE = re.compile(
    r"""https?://[^\s<>\[\]|{}"']+""",
    re.I,
)

BIRTH_RE = re.compile(
    r"\b(?:born|birth_date|birth|née|né)\b",
    re.I,
)

SUBJECT_RE = re.compile(
    r"(?:Letissier|Christine and the Queens|"
    r"Rahim Redcar)",
    re.I,
)

SEED_URLS = [
    (
        "https://www.leprogres.fr/france-monde/"
        "2018/09/30/christine-and-the-queens-nous-"
        "les-femmes-nous-sommes-nees-dans-metoo"
    ),
    (
        "https://www.globalpublicity.co.uk/"
        "christine-queens-announced-winner-"
        "european-border-breakers-awards/"
    ),
    (
        "https://www.universalmusic.fr/"
        "artistes/31179523370"
    ),
    (
        "http://www.music-story.com/"
        "christine-and-the-queens/biographie"
    ),
]


def write_csv(path, rows, fields=None):
    if fields is None:
        if not rows:
            return
        fields = list(rows[0])

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def normalize_url(url):
    """
    Normalizes host and trailing slash.
    Does NOT infer redirects or equivalence
    of archives to their original sources.
    """

    url = url.strip().rstrip(
        ".,;:)]}\"'"
    )

    try:
        parsed = urllib.parse.urlsplit(url)

        host = (
            parsed.hostname or ""
        ).lower()

        if host.startswith("www."):
            host = host[4:]

        path = urllib.parse.unquote(
            parsed.path or "/"
        )

        path = path.rstrip("/") or "/"

        if not host:
            return ""

        # Query is retained because it may identify
        # a distinct article or citation.
        query = (
            "?" + parsed.query
            if parsed.query
            else ""
        )

        return host + path + query

    except (ValueError, TypeError):
        return ""


def url_occurrences(content):
    """
    Locate explicit hyperlinks and report
    whether they are near birth-related text.

    Nearness is a heuristic, not source support.
    """

    output = []

    for match in URL_RE.finditer(content):

        raw = match.group(0).rstrip(
            ".,;:)]}\"'"
        )

        normalized = normalize_url(raw)

        if not normalized:
            continue

        start = match.start()
        end = match.end()

        near = content[
            max(0, start - 400):
            min(len(content), end + 400)
        ]

        birth_near = bool(
            BIRTH_RE.search(near)
        )

        subject_near = bool(
            SUBJECT_RE.search(near)
        )

        output.append({
            "raw_url": raw,
            "normalized_url": normalized,
            "near_birth": int(birth_near),
            "near_subject": int(subject_near),
            "context": re.sub(
                r"\s+", " ", near
            )[:550],
        })

    # Deduplicate within this revision.
    unique = {}

    for item in output:
        key = item["normalized_url"]

        if key not in unique:
            unique[key] = item

        else:
            old = unique[key]

            if (
                item["near_birth"]
                + item["near_subject"]
                > old["near_birth"]
                + old["near_subject"]
            ):
                unique[key] = item

    return list(unique.values())


def read_chains():
    with CHAINS.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def load_cache(revid):
    path = CACHE / (
        str(revid) + ".json.gz"
    )

    if not path.exists():
        return None

    try:
        with gzip.open(
            path, "rt",
            encoding="utf-8"
        ) as f:
            data = json.load(f)

        content = data.get("content")

        if not isinstance(content, str):
            return None

        actual = hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

        if data.get("content_sha256") != actual:
            return None

        return data

    except (
        OSError,
        ValueError,
        TypeError,
    ):
        return None


def api_get(params, agent, timeout=25):
    params = dict(params)
    params.update({
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "maxlag": "5",
    })

    url = API + "?" + urllib.parse.urlencode(
        params
    )

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": agent,
            "Accept": "application/json",
        },
    )

    with urllib.request.urlopen(
        req, timeout=timeout
    ) as response:
        raw = response.read(
            8 * 1024 * 1024 + 1
        )

    if len(raw) > 8 * 1024 * 1024:
        raise RuntimeError(
            "API response exceeds 8 MiB"
        )

    data = json.loads(
        raw.decode("utf-8")
    )

    if "error" in data:
        raise RuntimeError(
            str(data["error"])
        )

    return data


def external_link_usage(
    url,
    agent,
    limit,
    pause,
):
    """
    Current URL usage is only a discovery source.
    Historical verification follows separately.
    """

    titles = []
    continuation = {}

    for _ in range(5):

        params = {
            "list": "exturlusage",
            "euquery": url,
            "eulimit": min(50, limit),
            **continuation,
        }

        data = api_get(
            params, agent
        )

        for item in data.get(
            "query", {}
        ).get("exturlusage", []):

            title = item.get("title", "")

            if title and title not in titles:
                titles.append(title)

        if len(titles) >= limit:
            break

        continuation = data.get(
            "continue", {}
        )

        if not continuation:
            break

        time.sleep(pause)

    return titles[:limit]


def historical_revision(
    title,
    agent,
    cutoff,
):
    """
    Get newest revision at/before cutoff.

    Returns actual 2019-era Wikitext;
    not today's content.
    """

    data = api_get({
        "prop": "revisions",
        "titles": title,
        "rvstart": cutoff,
        "rvdir": "older",
        "rvlimit": 1,
        "rvslots": "main",
        "rvprop": (
            "ids|timestamp|content"
        ),
    }, agent)

    for page in data.get(
        "query", {}
    ).get("pages", []):

        if page.get("missing"):
            continue

        revisions = page.get(
            "revisions", []
        )

        if not revisions:
            continue

        rev = revisions[0]

        content = rev.get(
            "slots", {}
        ).get(
            "main", {}
        ).get("content")

        if not isinstance(content, str):
            continue

        return {
            "title": page.get(
                "title", title
            ),
            "revision_id": str(
                rev["revid"]
            ),
            "timestamp": rev.get(
                "timestamp", ""
            ),
            "content": content,
        }

    return None


def timestamp_ok(value, cutoff):
    try:
        a = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
        b = datetime.fromisoformat(
            cutoff.replace("Z", "+00:00")
        )

        return a <= b

    except (ValueError, TypeError):
        return False


def scan_local(chains, cutoff):
    observed = []

    seen = set()

    for chain in chains:
        page = chain.get("page", {})

        title = (
            page.get("title", "")
            if isinstance(page, dict)
            else str(page)
        )

        for node in chain.get(
            "nodes", []
        ):

            rid = str(
                node.get("revision_id", "")
            )

            if rid in seen:
                continue

            seen.add(rid)

            data = load_cache(rid)

            if data is None:
                continue

            timestamp = data.get(
                "timestamp", ""
            )

            if not timestamp_ok(
                timestamp, cutoff
            ):
                continue

            for link in url_occurrences(
                data["content"]
            ):

                observed.append({
                    "document_id": (
                        "WIKI_REVISION:" + rid
                    ),
                    "document_title": title,
                    "revision_id": rid,
                    "timestamp": timestamp,
                    "source_url": link["raw_url"],
                    "source_key": link[
                        "normalized_url"
                    ],
                    "near_birth": link[
                        "near_birth"
                    ],
                    "near_subject": link[
                        "near_subject"
                    ],
                    "context": link["context"],
                    "discovery": (
                        "LOCAL_HISTORICAL_CACHE"
                    ),
                    "historical_link_verified": 1,
                    "claim_support_verified": 0,
                    "transmission_verified": 0,
                })

    return observed


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--offline",
        action="store_true",
    )

    p.add_argument(
        "--cutoff",
        default=CUTOFF,
    )

    p.add_argument(
        "--max-pages-per-source",
        type=int,
        default=15,
    )

    p.add_argument(
        "--max-remote-pages",
        type=int,
        default=40,
    )

    p.add_argument(
        "--pause",
        type=float,
        default=1.0,
    )

    p.add_argument(
        "--user-agent",
        default=(
            "MUG-GNN-Research/0.4 "
            "(historical citation analysis)"
        ),
    )

    args = p.parse_args()

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    chains = read_chains()

    observations = scan_local(
        chains, args.cutoff
    )

    local_count = len(observations)

    # Begin with known source leads.
    seeds = list(SEED_URLS)

    # Add citation URLs from the actual
    # target article's historical revision.
    target = load_cache(
        "906862816"
    )

    if target:

        for link in url_occurrences(
            target["content"]
        ):

            if (
                link["near_birth"]
                or link["near_subject"]
            ):
                seeds.append(
                    link["raw_url"]
                )

    # Deduplicate source discovery queries.
    unique_seeds = {}
    for seed in seeds:
        key = normalize_url(seed)
        if key:
            unique_seeds.setdefault(
                key, seed
            )

    source_seeds = list(
        unique_seeds.values()
    )

    # Prioritize known leads. Limit API load.
    source_seeds = source_seeds[:20]

    discovery = []
    errors = []
    remote_count = 0
    scanned = set()

    if not args.offline:

        for source in source_seeds:

            try:
                titles = external_link_usage(
                    source,
                    args.user_agent,
                    args.max_pages_per_source,
                    args.pause,
                )

            except Exception as exc:
                errors.append({
                    "stage": "EXTERNAL_LINK_USAGE",
                    "source": source,
                    "error": str(exc)[:300],
                })
                continue

            discovery.append({
                "source_url": source,
                "pages_found_current_index": (
                    len(titles)
                ),
                "historical_verification": (
                    "REQUIRED"
                ),
            })

            for title in titles:

                if remote_count >= (
                    args.max_remote_pages
                ):
                    break

                if title in scanned:
                    continue

                scanned.add(title)
                remote_count += 1

                try:
                    revision = historical_revision(
                        title,
                        args.user_agent,
                        args.cutoff,
                    )

                    if revision is None:
                        continue

                    if not timestamp_ok(
                        revision["timestamp"],
                        args.cutoff,
                    ):
                        continue

                    for link in url_occurrences(
                        revision["content"]
                    ):
                        observations.append({
                            "document_id": (
                                "WIKI_REVISION:"
                                + revision[
                                    "revision_id"
                                ]
                            ),
                            "document_title": (
                                revision["title"]
                            ),
                            "revision_id": (
                                revision[
                                    "revision_id"
                                ]
                            ),
                            "timestamp": (
                                revision["timestamp"]
                            ),
                            "source_url": (
                                link["raw_url"]
                            ),
                            "source_key": (
                                link[
                                    "normalized_url"
                                ]
                            ),
                            "near_birth": (
                                link["near_birth"]
                            ),
                            "near_subject": (
                                link["near_subject"]
                            ),
                            "context": (
                                link["context"]
                            ),
                            "discovery": (
                                "API_HISTORICAL_REVISION"
                            ),
                            "historical_link_verified": 1,
                            "claim_support_verified": 0,
                            "transmission_verified": 0,
                        })

                except Exception as exc:
                    errors.append({
                        "stage": "HISTORICAL_REVISION",
                        "source": title,
                        "error": str(exc)[:300],
                    })

                time.sleep(
                    args.pause
                )

            if remote_count >= (
                args.max_remote_pages
            ):
                break

    # Deduplicate exact historical observations.
    unique_obs = {}

    for item in observations:
        key = (
            item["document_id"],
            item["source_key"],
        )
        unique_obs[key] = item

    observations = list(
        unique_obs.values()
    )

    # Build explicit citation edges.
    edges = []

    for r in observations:
        edges.append({
            "source": (
                "SOURCE_URL:"
                + r["source_key"]
            ),
            "target": r["document_id"],
            "relation": "CITES_SOURCE",
            "evidence_type": (
                "HISTORICAL_DOCUMENT_LINK"
            ),
            "document_title": (
                r["document_title"]
            ),
            "revision_id": r["revision_id"],
            "timestamp": r["timestamp"],
            "source_url": r["source_url"],
            "historical_link_verified": 1,
            "claim_support_verified": 0,
            "claim_transmission_verified": 0,
        })

    # A real citation branch requires >=2
    # distinct document titles citing one URL.
    # Different revisions of the same article
    # do NOT count as separate branches.
    by_source = defaultdict(list)

    for r in observations:
        by_source[
            r["source_key"]
        ].append(r)

    branches = []

    for key, rows in by_source.items():

        titles = sorted({
            r["document_title"]
            for r in rows
        })

        if len(titles) < 2:
            continue

        relevant = any(
            r["near_birth"]
            and r["near_subject"]
            for r in rows
        )

        branches.append({
            "source_key": key,
            "distinct_pages": len(titles),
            "historical_revisions": len(rows),
            "near_target_birth_claim": int(
                relevant
            ),
            "titles": " | ".join(
                titles[:12]
            ),
            "sample_source_url": (
                rows[0]["source_url"]
            ),
            "citation_branch_verified": 1,
            "claim_support_verified": 0,
            "claim_transmission_verified": 0,
        })

    branches.sort(
        key=lambda r: (
            -r["near_target_birth_claim"],
            -r["distinct_pages"],
            -r["historical_revisions"],
        )
    )

    write_csv(
        OUT / "historical_citations.csv",
        observations,
        fields=[
            "document_id",
            "document_title",
            "revision_id",
            "timestamp",
            "source_url",
            "source_key",
            "near_birth",
            "near_subject",
            "context",
            "discovery",
            "historical_link_verified",
            "claim_support_verified",
            "transmission_verified",
        ],
    )

    write_csv(
        OUT / "citation_edges.csv",
        edges,
        fields=[
            "source",
            "target",
            "relation",
            "evidence_type",
            "document_title",
            "revision_id",
            "timestamp",
            "source_url",
            "historical_link_verified",
            "claim_support_verified",
            "claim_transmission_verified",
        ],
    )

    write_csv(
        OUT / "verified_citation_branches.csv",
        branches,
        fields=[
            "source_key",
            "distinct_pages",
            "historical_revisions",
            "near_target_birth_claim",
            "titles",
            "sample_source_url",
            "citation_branch_verified",
            "claim_support_verified",
            "claim_transmission_verified",
        ],
    )

    write_csv(
        OUT / "discovery_log.csv",
        discovery,
        fields=[
            "source_url",
            "pages_found_current_index",
            "historical_verification",
        ],
    )

    write_csv(
        OUT / "api_errors.csv",
        errors,
        fields=[
            "stage",
            "source",
            "error",
        ],
    )

    report = {
        "case_id": "P001_RAHIM_REDCAR",
        "cutoff": args.cutoff,
        "historical_local_observations": (
            local_count
        ),
        "remote_pages_checked": (
            remote_count
        ),
        "unique_historical_citation_edges": (
            len(edges)
        ),
        "shared_source_citation_branches": (
            len(branches)
        ),
        "target_relevant_citation_branches": sum(
            r["near_target_birth_claim"]
            for r in branches
        ),
        "verified_claim_support_edges": 0,
        "verified_claim_transmission_edges": 0,
        "verified_first_unsupported_origin_gold": 0,
        "api_errors": len(errors),
        "limitations": [
            "A citation is not proof of claim support.",
            "Shared citations do not prove information transmission.",
            "URL discovery from a current index is not historically exhaustive.",
            "Historical URL references are only verified by historical Wikitext.",
            "Exact URL matching may miss redirects and archive variants.",
            "No unsupported-origin gold is created automatically.",
        ],
    }

    (
        OUT / "summary.json"
    ).write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 80)
    print("STEP 120 — REAL PROVENANCE BRANCH DISCOVERY")
    print("=" * 80)

    for key, value in report.items():
        print(f"{key}: {value}")

    print()
    print("TOP SHARED-SOURCE CITATION BRANCHES")

    for item in branches[:12]:
        print()
        print(
            "SOURCE:",
            item["source_key"],
        )
        print(
            "PAGES:",
            item["distinct_pages"],
        )
        print(
            "TARGET_RELEVANCE:",
            item["near_target_birth_claim"],
        )
        print(
            "TITLES:",
            item["titles"],
        )

    print()
    print("[DONE] STEP 120 COMPLETE")


if __name__ == "__main__":
    main()
