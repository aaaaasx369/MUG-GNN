#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 135
REAL NON-ROOT CLAIM INTRODUCTION DISCOVERY

Research goal:
Find candidate claims first introduced by
non-root nodes in REAL PHEME conversations.

Inputs:
  Step123-125:
    real_nodes.csv
    real_reply_edges.csv
    real_threads.jsonl

  Step130:
    top_case_dossiers.json

Optional:
  --scope all
  Read the 330 real PHEME conversations from
  the existing GitHub inventory/cache,
  downloading missing JSON as necessary.

Outputs:
  all_nonroot_claim_candidates.csv
  ranked_nonroot_claim_candidates.csv
  review_queue.csv
  thread_diagnostics.csv
  summary.json

Crucial safeguards:
  - No fabricated nodes or edges
  - No thread veracity -> node truth conversion
  - No root-as-origin shortcut
  - No automatic unsupported labels
  - No claim of global information origin
  - Parent/ancestor relations are genuine PHEME edges
  - Heuristic novelty is NOT verified factual novelty

Standard-library only.
"""

import argparse
import csv
import json
import re
import html
import sys

from pathlib import Path
from collections import (
    defaultdict,
    Counter,
    deque,
)
from datetime import datetime, timezone
from difflib import SequenceMatcher


BASE = Path("outputs/mug_gnn_real")

SRC = BASE / "step123_125"
DOSSIERS = BASE / "step130/top_case_dossiers.json"

OUT = BASE / "step135"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(
    0,
    str(
        Path(
            "experiments/mug_gnn_real"
        ).resolve()
    )
)

import step123_125_pheme_pipeline as pheme


STOP = set("""
the and for that with this from have has were
been being their they them your you are was
would should could about what when where how
there here into then than some just also
its it's his her she he him our who why
not but can any all very much only now
will had did does after before get got
rt com http https www amp
""".split())


CLAIM_WORDS = re.compile(
    r"\b(?:"
    r"was|were|is|are|has|have|had|"
    r"confirmed|reported|found|"
    r"killed|died|arrested|"
    r"shot|attacked|injured|"
    r"identified|suspected|"
    r"caused|claimed|"
    r"converted|involved|"
    r"responsible|connected|"
    r"released|happened|"
    r"announced|discovered|"
    r"said|says"
    r")\b",
    re.I,
)

QUESTION = re.compile(
    r"\?|"
    r"\b(?:who|what|why|where|when|how)\b"
    r".{0,25}\?",
    re.I,
)

CHALLENGE = re.compile(
    r"\b(?:"
    r"not true|false|fake|hoax|"
    r"no evidence|no proof|"
    r"this is wrong|that's wrong|"
    r"you are lying|you start these lies|"
    r"debunked|stop spreading|"
    r"not confirmed|unconfirmed"
    r")\b",
    re.I,
)

ATTRIBUTION = re.compile(
    r"\bRT\s*@\w+|"
    r"\bvia\s*['\"“]?\s*@\w+|"
    r"@\w+\s*:",
    re.I,
)

URL = re.compile(
    r"https?://[^\s<>\"']+",
    re.I,
)

TOKEN_RE = re.compile(
    r"[a-z0-9]+",
    re.I,
)

FIELDS = [
    "thread_id",
    "event",
    "language",
    "tweet_id",
    "parent_id",
    "root_id",
    "depth",
    "tweet_time",
    "claim_fragment",
    "full_tweet",
    "parent_text",
    "ancestor_ids",
    "ancestor_count",
    "max_ancestor_overlap",
    "max_ancestor_contiguous_tokens",
    "best_matching_ancestor",
    "contains_number",
    "contains_url",
    "contains_assertion_signal",
    "question_signal",
    "challenge_signal",
    "quote_signal",
    "content_token_count",
    "novelty_candidate",
    "selection_score",
    "thread_label",
    "evidence_status",
    "unsupported_at_posting",
    "first_origin_gold",
]


def read_csv(path):
    if not path.exists():
        return []

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def parse_time(value):
    s = str(value or "").strip()

    if not s:
        return None

    try:
        d = datetime.fromisoformat(
            s.replace("Z", "+00:00")
        )

        if d.tzinfo is not None:
            return d.astimezone(timezone.utc)

    except ValueError:
        pass

    try:
        return datetime.strptime(
            s, "%a %b %d %H:%M:%S %z %Y"
        ).astimezone(timezone.utc)

    except ValueError:
        return None


def norm(text):
    s = html.unescape(
        str(text or "")
    )

    s = URL.sub(" ", s)
    s = re.sub(r"@\w+", " ", s)
    s = re.sub(r"#", "", s)

    s = re.sub(
        r"\s+",
        " ",
        s,
    )

    return s.strip()


def tokens(text):
    s = norm(text).lower()

    return [
        t for t in TOKEN_RE.findall(s)
        if len(t) >= 3
        and t not in STOP
    ]


def token_set(text):
    return set(tokens(text))


def similarity(a, b):
    aa = token_set(a)
    bb = token_set(b)

    if not aa or not bb:
        return 0.0

    return len(aa & bb) / max(
        1, min(len(aa), len(bb))
    )


def longest_shared(a, b):
    aa = tokens(a)
    bb = tokens(b)

    if not aa or not bb:
        return 0

    m = SequenceMatcher(
        None,
        aa,
        bb,
        autojunk=False,
    ).find_longest_match(
        0,
        len(aa),
        0,
        len(bb),
    )

    return m.size


def fragment(text):
    """
    Candidate factual clause, not semantic
    claim extraction Gold.

    Remove common Twitter preamble and URLs.
    """

    s = norm(text)

    s = re.sub(
        r"^(?:RT\s+)?@\w+\s*:\s*",
        "",
        s,
        flags=re.I,
    )

    parts = re.split(
        r"[.!?;\n]+",
        s,
    )

    candidates = [
        p.strip(" '\"“”")
        for p in parts
        if len(tokens(p)) >= 4
    ]

    if not candidates:
        return s[:240]

    # Prefer segments with an assertion signal.
    candidates.sort(
        key=lambda p: (
            -int(bool(CLAIM_WORDS.search(p))),
            -int(bool(re.search(r"\d", p))),
            -min(len(tokens(p)), 35),
        )
    )

    return candidates[0][:240]


def load_existing():
    nodes = read_csv(
        SRC / "real_nodes.csv"
    )

    edges = read_csv(
        SRC / "real_reply_edges.csv"
    )

    grouped = defaultdict(
        lambda: {
            "nodes": {},
            "edges": [],
            "event": "",
            "language": "",
            "thread_label": "",
        }
    )

    for n in nodes:
        tid = n["thread_id"]
        g = grouped[tid]

        g["nodes"][n["tweet_id"]] = {
            "id": n["tweet_id"],
            "text": n["text"],
            "time": n["created_at"],
        }

        g["event"] = n["event"]
        g["language"] = n["language"]

        mis = str(
            n.get("thread_misinformation", "")
        ).strip()

        tru = str(
            n.get("thread_true", "")
        ).strip()

        if mis == "1" and tru == "0":
            g["thread_label"] = "PHEME_FALSE"
        elif mis == "0" and tru == "1":
            g["thread_label"] = "PHEME_TRUE"
        else:
            g["thread_label"] = "OTHER_OR_UNKNOWN"

    for e in edges:
        grouped[
            e["thread_id"]
        ]["edges"].append(
            (
                e["parent_id"],
                e["child_id"],
            )
        )

    if DOSSIERS.exists():
        dossiers = json.loads(
            DOSSIERS.read_text(
                encoding="utf-8"
            )
        )

        for dossier in dossiers:
            tid = str(
                dossier["thread_id"]
            )

            if tid in grouped:
                continue

            g = grouped[tid]

            g["event"] = dossier["event"]
            g["language"] = dossier["language"]
            g["thread_label"] = dossier.get(
                "pheme_status", ""
            )

            for n in dossier["nodes"]:
                g["nodes"][str(n["tweet_id"])] = {
                    "id": str(n["tweet_id"]),
                    "text": n["text"],
                    "time": n["created_at"],
                }

            for e in dossier["reply_edges"]:
                g["edges"].append(
                    (
                        str(e["parent"]),
                        str(e["child"]),
                    )
                )

    return grouped


def load_all(grouped):
    """
    Optional complete corpus scan.
    Reuse Step123 cached repository objects.

    Missing JSON files may be fetched.
    """

    inventory = pheme.inventory()

    structures = sorted(
        p for p in inventory
        if p.endswith("/structure.json")
        and "/threads/" in p
    )

    for i, path in enumerate(
        structures, 1
    ):
        tid = pheme.thread_id_from_path(
            path
        )

        if tid in grouped:
            continue

        folder = path.rsplit("/", 1)[0]

        try:
            structure = pheme.get_repo_file(
                path
            )

            edges = pheme.edges_from_structure(
                structure
            )

            properties = pheme.graph_properties(
                edges
            )

            if (
                not properties["acyclic_reachable"]
                or len(properties["roots"]) != 1
            ):
                continue

            language, event = (
                pheme.thread_event_from_path(path)
            )

            annotation = pheme.get_repo_file(
                folder + "/annotation.json"
            )

            label = "OTHER_OR_UNKNOWN"

            if isinstance(annotation, dict):
                mis = annotation.get(
                    "misinformation"
                )
                truth = annotation.get(
                    "true"
                )

                if str(mis) == "1" and str(truth) == "0":
                    label = "PHEME_FALSE"

                elif str(mis) == "0" and str(truth) == "1":
                    label = "PHEME_TRUE"

            text_paths = [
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

            for text_path in text_paths:
                data = pheme.get_repo_file(
                    text_path
                )

                xid = str(
                    data.get("id_str")
                    or data.get("id")
                    or ""
                )

                if xid:
                    tweets[xid] = {
                        "id": xid,
                        "text": (
                            data.get("full_text")
                            or data.get("text")
                            or ""
                        ),
                        "time": data.get(
                            "created_at", ""
                        ),
                    }

            if not properties["nodes"].issubset(
                set(tweets)
            ):
                continue

            grouped[tid] = {
                "event": event,
                "language": language,
                "thread_label": label,
                "nodes": {
                    k: tweets[k]
                    for k in properties["nodes"]
                },
                "edges": edges,
            }

        except Exception as exc:
            print(
                "[SKIP]",
                tid,
                str(exc)[:150],
                flush=True,
            )

        if i % 30 == 0:
            print(
                "[FULL SCAN]",
                i,
                "/",
                len(structures),
                flush=True,
            )

    return grouped


def build_graph(nodes, edges):
    ids = set(nodes)

    parents = {}
    children = defaultdict(list)

    for p, c in edges:
        if p not in ids or c not in ids:
            raise ValueError(
                "Missing graph endpoint"
            )

        if c in parents:
            raise ValueError(
                "Multiple parents"
            )

        parents[c] = p
        children[p].append(c)

    roots = [
        n for n in ids
        if n not in parents
    ]

    if len(roots) != 1:
        raise ValueError(
            f"Expected 1 root; got {len(roots)}"
        )

    root = roots[0]

    depths = {root: 0}
    queue = deque([root])

    while queue:
        node = queue.popleft()

        for child in children[node]:
            if child in depths:
                raise ValueError(
                    "Cycle or repeated traversal"
                )

            depths[child] = depths[node] + 1
            queue.append(child)

    if len(depths) != len(ids):
        raise ValueError(
            "Unreachable nodes or cycle"
        )

    return (
        root,
        parents,
        children,
        depths,
    )


def ancestors_of(node, parents):
    result = []
    seen = set()

    cur = parents.get(node)

    while cur:
        if cur in seen:
            raise ValueError(
                "Ancestor cycle"
            )

        seen.add(cur)
        result.append(cur)
        cur = parents.get(cur)

    return list(reversed(result))


def analyze_thread(tid, group):
    nodes = group["nodes"]
    edges = group["edges"]

    root, parents, children, depths = (
        build_graph(nodes, edges)
    )

    time_by_id = {}

    for node_id, node in nodes.items():
        t = parse_time(node["time"])

        if t is None or not node["text"].strip():
            raise ValueError(
                "Missing text or timestamp"
            )

        time_by_id[node_id] = t

    for p, c in edges:
        if time_by_id[p] > time_by_id[c]:
            raise ValueError(
                "Chronological inversion"
            )

    rows = []

    for node_id, node in nodes.items():
        if node_id == root:
            continue

        ancestors = ancestors_of(
            node_id,
            parents,
        )

        text = node["text"]

        frag = fragment(text)

        if not frag:
            continue

        candidate_tokens = tokens(frag)

        if len(candidate_tokens) < 4:
            continue

        matches = []

        for aid in ancestors:
            ancestor_text = nodes[aid]["text"]

            matches.append(
                (
                    similarity(
                        frag,
                        ancestor_text,
                    ),
                    longest_shared(
                        frag,
                        ancestor_text,
                    ),
                    aid,
                )
            )

        best_overlap, longest, best_id = (
            max(
                matches,
                default=(0.0, 0, ""),
            )
        )

        has_number = bool(
            re.search(
                r"\b\d+(?:,\d+)*\b",
                frag,
            )
        )

        has_url = bool(
            URL.search(text)
        )

        assertion = bool(
            CLAIM_WORDS.search(
                frag
            )
        )

        question = bool(
            QUESTION.search(
                frag
            )
        )

        challenge = bool(
            CHALLENGE.search(
                frag
            )
        )

        quote = bool(
            ATTRIBUTION.search(
                text
            )
        )

        # These are selection heuristics,
        # not confirmed claim-level semantics.
        novel = (
            best_overlap < 0.45
            and longest < 6
        )

        score = 0

        score += 20 if novel else 0
        score += 12 if assertion else 0
        score += 8 if has_number else 0
        score += 5 if has_url else 0

        score += min(
            len(candidate_tokens), 25
        )

        score += min(
            depths[node_id] * 3,
            12,
        )

        score += 6 if children[node_id] else 0

        score -= 16 if question else 0
        score -= 23 if challenge else 0
        score -= 18 if quote else 0

        score -= int(
            best_overlap * 20
        )

        row = {
            "thread_id": tid,
            "event": group["event"],
            "language": group["language"],
            "tweet_id": node_id,
            "parent_id": parents[node_id],
            "root_id": root,
            "depth": depths[node_id],
            "tweet_time": time_by_id[
                node_id
            ].isoformat(),
            "claim_fragment": frag,
            "full_tweet": text,
            "parent_text": nodes[
                parents[node_id]
            ]["text"],
            "ancestor_ids": "|".join(
                ancestors
            ),
            "ancestor_count": len(
                ancestors
            ),
            "max_ancestor_overlap": round(
                best_overlap, 4
            ),
            "max_ancestor_contiguous_tokens": longest,
            "best_matching_ancestor": best_id,
            "contains_number": int(
                has_number
            ),
            "contains_url": int(
                has_url
            ),
            "contains_assertion_signal": int(
                assertion
            ),
            "question_signal": int(
                question
            ),
            "challenge_signal": int(
                challenge
            ),
            "quote_signal": int(
                quote
            ),
            "content_token_count": len(
                candidate_tokens
            ),
            "novelty_candidate": int(
                novel
            ),
            "selection_score": score,
            "thread_label": group[
                "thread_label"
            ],
            "evidence_status": "UNKNOWN",
            "unsupported_at_posting": "UNKNOWN",
            "first_origin_gold": "UNKNOWN",
        }

        rows.append(row)

    return rows, {
        "thread_id": tid,
        "event": group["event"],
        "language": group["language"],
        "nodes": len(nodes),
        "edges": len(edges),
        "root_id": root,
        "branch_nodes": sum(
            len(children[n]) >= 2
            for n in nodes
        ),
        "nonroot_candidates": len(rows),
        "novel_candidate_count": sum(
            r["novelty_candidate"]
            for r in rows
        ),
        "thread_label": group[
            "thread_label"
        ],
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scope",
        choices=["existing", "all"],
        default="existing",
    )

    parser.add_argument(
        "--top",
        type=int,
        default=40,
    )

    parser.add_argument(
        "--max-per-thread",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    groups = load_existing()

    if args.scope == "all":
        groups = load_all(groups)

    all_rows = []
    diagnostics = []
    errors = []

    for tid, group in sorted(
        groups.items()
    ):
        try:
            rows, info = analyze_thread(
                tid,
                group,
            )

            all_rows.extend(rows)
            diagnostics.append(info)

        except Exception as exc:
            errors.append({
                "thread_id": tid,
                "error": str(exc),
            })

    all_rows.sort(
        key=lambda r: (
            -r["selection_score"],
            r["thread_id"],
            r["tweet_id"],
        )
    )

    filtered = [
        r for r in all_rows
        if (
            r["novelty_candidate"] == 1
            and r["contains_assertion_signal"] == 1
            and r["question_signal"] == 0
            and r["challenge_signal"] == 0
            and r["quote_signal"] == 0
        )
    ]

    # Diversify threads and events instead of
    # returning many near-duplicates.
    per_thread = Counter()
    per_event = Counter()

    shortlist = []

    for r in sorted(
        filtered,
        key=lambda x: (
            -x["selection_score"]
            + per_event[x["event"]] * 0,
            x["thread_id"],
        ),
    ):
        if len(shortlist) >= args.top:
            break

        if per_thread[
            r["thread_id"]
        ] >= args.max_per_thread:
            continue

        shortlist.append(r)
        per_thread[
            r["thread_id"]
        ] += 1
        per_event[
            r["event"]
        ] += 1

    # Reorder shortlist for review priority.
    shortlist.sort(
        key=lambda r: (
            -r["selection_score"],
            r["thread_id"],
        )
    )

    review = []

    for index, r in enumerate(
        shortlist, 1
    ):
        review.append({
            "priority": index,
            **r,
            "claim_id": "",
            "canonical_claim": "",
            "is_factual_assertion": "UNREVIEWED",
            "actually_novel_in_thread": "UNREVIEWED",
            "reviewer1": "",
            "reviewer2": "",
            "reviewer1_status": "",
            "reviewer2_status": "",
            "evidence_url": "",
            "evidence_timestamp_utc": "",
            "historical_evidence_verified": "NO",
            "claim_support_at_posting": "UNKNOWN",
            "observed_first_origin_gold": "UNKNOWN",
            "review_notes": "",
        })

    write_csv(
        OUT / "all_nonroot_claim_candidates.csv",
        all_rows,
        FIELDS,
    )

    write_csv(
        OUT / "ranked_nonroot_claim_candidates.csv",
        filtered,
        FIELDS,
    )

    review_fields = (
        ["priority"]
        + FIELDS
        + [
            "claim_id",
            "canonical_claim",
            "is_factual_assertion",
            "actually_novel_in_thread",
            "reviewer1",
            "reviewer2",
            "reviewer1_status",
            "reviewer2_status",
            "evidence_url",
            "evidence_timestamp_utc",
            "historical_evidence_verified",
            "claim_support_at_posting",
            "observed_first_origin_gold",
            "review_notes",
        ]
    )

    write_csv(
        OUT / "review_queue.csv",
        review,
        review_fields,
    )

    write_csv(
        OUT / "thread_diagnostics.csv",
        diagnostics,
        [
            "thread_id",
            "event",
            "language",
            "nodes",
            "edges",
            "root_id",
            "branch_nodes",
            "nonroot_candidates",
            "novel_candidate_count",
            "thread_label",
        ],
    )

    write_csv(
        OUT / "errors.csv",
        errors,
        ["thread_id", "error"],
    )

    summary = {
        "scope": args.scope,
        "threads_available": len(groups),
        "threads_analyzed": len(
            diagnostics
        ),
        "threads_failed": len(errors),
        "real_nodes_analyzed": sum(
            r["nodes"]
            for r in diagnostics
        ),
        "real_edges_analyzed": sum(
            r["edges"]
            for r in diagnostics
        ),
        "nonroot_claim_fragments": len(
            all_rows
        ),
        "nonroot_novelty_candidates": sum(
            r["novelty_candidate"]
            for r in all_rows
        ),
        "assertive_novel_nonroot_candidates": len(
            filtered
        ),
        "shortlisted_review_tasks": len(
            review
        ),
        "shortlist_distinct_threads": len(
            {r["thread_id"] for r in review}
        ),
        "shortlist_distinct_events": len(
            {r["event"] for r in review}
        ),
        "verified_nonroot_unsupported_origins": 0,
        "verified_global_origins": 0,
        "graph_necessity_demonstrated": False,
        "limitations": [
            "Novelty is lexical and may miss paraphrases.",
            "Fragments may contain multiple claims.",
            "A novel assertion is not necessarily false.",
            "PHEME False applies at the thread level.",
            "Every first-origin label requires independent review.",
        ],
    }

    save_json(
        OUT / "summary.json",
        summary,
    )

    print("=" * 80)
    print("STEP 135 — NON-ROOT ORIGIN DISCOVERY")
    print("=" * 80)

    for k, v in summary.items():
        print(f"{k}: {v}")

    print("\nTOP NON-ROOT CLAIM CANDIDATES")

    for row in shortlist[:20]:
        print("\n" + "-" * 75)
        print(
            "EVENT:", row["event"],
            "| THREAD:", row["thread_id"]
        )
        print(
            "TWEET:", row["tweet_id"],
            "| DEPTH:", row["depth"],
            "| SCORE:", row["selection_score"],
        )
        print(
            "CLAIM CANDIDATE:",
            row["claim_fragment"],
        )
        print(
            "PARENT:",
            row["parent_text"][:220],
        )
        print(
            "ANCESTOR OVERLAP:",
            row["max_ancestor_overlap"],
        )

    print()
    print("[DONE] Step 135")
    print(
        "All unsupported-origin Gold remains UNKNOWN."
    )


if __name__ == "__main__":
    main()
