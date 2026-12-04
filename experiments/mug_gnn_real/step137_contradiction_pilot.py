#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import json
import re
from pathlib import Path
from collections import defaultdict, Counter

BASE = Path("outputs/mug_gnn_real")
OUT = BASE / "step137"
OUT.mkdir(parents=True, exist_ok=True)

def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def save(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

nodes = load(BASE / "step123_125/real_nodes.csv")
edges = load(BASE / "step123_125/real_reply_edges.csv")
candidates = load(
    BASE / "step135/ranked_nonroot_claim_candidates.csv"
)

# Include already inspected additional dossiers.
dossier_path = BASE / "step130/top_case_dossiers.json"

lookup = {}
parents = {}

for n in nodes:
    lookup[(n["thread_id"], n["tweet_id"])] = {
        "text": n["text"],
        "time": n["created_at"]
    }

for e in edges:
    parents[(e["thread_id"], e["child_id"])] = e["parent_id"]

if dossier_path.exists():
    dossiers = json.loads(
        dossier_path.read_text(encoding="utf-8")
    )

    for d in dossiers:
        tid = str(d["thread_id"])
        for n in d["nodes"]:
            lookup[(tid, str(n["tweet_id"]))] = {
                "text": n["text"],
                "time": n["created_at"]
            }
        for e in d["reply_edges"]:
            parents[(tid, str(e["child"]))] = str(e["parent"])

children = defaultdict(list)

for (tid, child), parent in parents.items():
    children[(tid, parent)].append(child)

STOP = {
    "the", "and", "that", "this", "with", "have",
    "from", "they", "them", "your", "their", "were",
    "what", "when", "where", "would", "could",
    "about", "there", "here", "been", "into",
    "just", "because", "will", "https", "http",
    "com", "www", "are", "was", "you", "for",
    "not", "but", "who", "why", "how", "can",
}

DENIAL = re.compile(
    r"\bnot true\b|"
    r"\bthat's false\b|"
    r"\bthis is false\b|"
    r"\bthat's wrong\b|"
    r"\bnot correct\b|"
    r"\bno evidence\b|"
    r"\bno proof\b|"
    r"\bsource\??\b|"
    r"\bprove it\b|"
    r"\bdebunked\b|"
    r"\bmisinformation\b|"
    r"\brumou?r\b|"
    r"\bfake\b|"
    r"\blies\b|"
    r"\bincorrect\b|"
    r"\bactually\b|"
    r"\bunconfirmed\b",
    re.I
)

def tokens(text):
    text = re.sub(
        r"https?://\S+|@\w+",
        " ",
        str(text).lower()
    )
    return {
        t for t in re.findall(r"[a-z0-9]+", text)
        if len(t) >= 3 and t not in STOP
    }

def descendants(tid, start):
    queue = [(start, 0)]
    seen = {start}

    while queue:
        node, depth = queue.pop(0)

        if depth >= 8:
            continue

        for child in children.get((tid, node), []):
            if child in seen:
                continue
            seen.add(child)
            yield child, depth + 1
            queue.append((child, depth + 1))

rows = []

for c in candidates:
    tid = c["thread_id"]
    origin = c["tweet_id"]
    key = (tid, origin)

    if key not in lookup:
        continue

    claim_text = c["claim_fragment"]
    claim_tokens = tokens(claim_text)

    if len(claim_tokens) < 3:
        continue

    for child, hops in descendants(tid, origin):
        response = lookup.get((tid, child))

        if response is None:
            continue

        response_text = response["text"]

        if not DENIAL.search(response_text):
            continue

        shared = claim_tokens & tokens(response_text)
        overlap = len(shared) / len(claim_tokens)

        # The threshold is only a triage heuristic.
        if len(shared) < 2 and overlap < 0.2:
            continue

        score = (
            float(c["selection_score"])
            + min(len(shared), 8) * 5
            + max(0, 10 - hops * 2)
        )

        rows.append({
            "event": c["event"],
            "thread_id": tid,
            "candidate_origin_id": origin,
            "candidate_depth": c["depth"],
            "candidate_time": c["tweet_time"],
            "candidate_claim": claim_text,
            "candidate_full_text": c["full_tweet"],
            "response_id": child,
            "response_time": response["time"],
            "response_hops": hops,
            "response_text": response_text,
            "shared_words": "|".join(sorted(shared)),
            "lexical_overlap": round(overlap, 4),
            "review_score": round(score, 2),
            "candidate_role_gold": "UNKNOWN",
            "response_role_gold": "UNKNOWN",
            "historical_support_gold": "UNKNOWN",
            "origin_gold": "UNKNOWN",
        })

rows.sort(
    key=lambda r: (
        -r["review_score"],
        r["thread_id"],
        r["candidate_origin_id"]
    )
)

fields = [
    "event", "thread_id", "candidate_origin_id",
    "candidate_depth", "candidate_time",
    "candidate_claim", "candidate_full_text",
    "response_id", "response_time", "response_hops",
    "response_text", "shared_words",
    "lexical_overlap", "review_score",
    "candidate_role_gold", "response_role_gold",
    "historical_support_gold", "origin_gold"
]

save(
    OUT / "contradiction_candidates.csv",
    rows,
    fields
)

summary = {
    "input_assertive_nonroot_candidates": len(candidates),
    "challenge_pair_candidates": len(rows),
    "distinct_candidate_nodes": len({
        (r["thread_id"], r["candidate_origin_id"])
        for r in rows
    }),
    "distinct_threads": len({
        r["thread_id"] for r in rows
    }),
    "verified_unsupported_origin_gold": 0,
    "warning": (
        "A reply containing denial words is NOT "
        "proof of falsity or actual contradiction."
    )
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("=" * 76)
print("STEP 137 — REAL NON-ROOT CHALLENGE PAIRS")
print("=" * 76)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nTOP 20 REVIEW PAIRS")

for r in rows[:20]:
    print("\n" + "-" * 72)
    print("EVENT:", r["event"])
    print("THREAD:", r["thread_id"])
    print("CANDIDATE:", r["candidate_origin_id"])
    print("DEPTH:", r["candidate_depth"])
    print("CLAIM:", r["candidate_claim"])
    print("RESPONSE:", r["response_id"])
    print("HOPS:", r["response_hops"])
    print("RESPONSE TEXT:", r["response_text"][:350])
    print("SHARED WORDS:", r["shared_words"])

print("\n[DONE] Gold remains UNKNOWN.")
