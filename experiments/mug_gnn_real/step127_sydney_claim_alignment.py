#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 127 — SYDNEY SIEGE CLAIM ALIGNMENT

Real data:
  PHEME Step 123-125 collected tweets and reply edges.

Target:
  Allegation that approximately 50 people were
  held hostage at Lindt Café, Sydney, Dec 2014.

Outputs:
  claim_alignment.csv
  dependency_candidates.csv
  evidence_registry.csv
  case_readiness.json

Automatic labels are CANDIDATES, not Gold.

Important distinction:
  RETROSPECTIVE_FALSE:
      Later authoritative evidence contradicts claim.

  UNSUPPORTED_AT_POSTING_TIME:
      Requires historical evidence audit.

Neither is assigned automatically.

Standard-library only.
"""

import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(
    "outputs/mug_gnn_real/step123_125"
)

OUT = Path(
    "outputs/mug_gnn_real/step127"
)

OUT.mkdir(parents=True, exist_ok=True)

THREAD_ID = "544309275141885952"

CLAIM_ID = "SYDNEY_SIEGE_HOSTAGES_50"

CLAIM = (
    "Approximately 50 hostages were being held "
    "at the Lindt Café during the Sydney siege."
)

EVIDENCE = [
    {
        "evidence_id": "E001",
        "publisher": (
            "Coroners Court of New South Wales"
        ),
        "title": (
            "Inquest into the deaths arising "
            "from the Lindt Café siege"
        ),
        "url": (
            "https://coroners.nsw.gov.au/documents/"
            "findings/2017/"
            "lindt_cafe_findings-and-recommendations.pdf"
        ),
        "publication_year": "2017",
        "reported_hostages": "18",
        "evidence_type": (
            "RETROSPECTIVE_OFFICIAL_FINDING"
        ),
        "contemporaneous_to_tweet": "NO",
        "historical_public_availability_verified": "NO",
        "claim_support_status": (
            "CONTRADICTS_50_RETROSPECTIVELY"
        ),
        "review_required": "YES",
    }
]


def read_csv(path):
    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore"
        )
        w.writeheader()
        w.writerows(rows)


def normalize(text):
    return re.sub(
        r"\s+", " ", str(text)
    ).strip()


def text_tokens(text):
    text = text.lower()
    text = text.replace("&amp;", "&")

    return set(
        re.findall(
            r"[a-z0-9]+",
            text
        )
    )


def numerical_mentions(text):
    """
    Extract hostage-related numerical mentions.
    Not all numbers in the tweet refer to hostages.
    """

    result = []

    patterns = [
        r"\b(?:50|fifty)\s+hostages?\b",
        r"\b(?:13|thirteen)\s+hostages?\b",
        r"\b(?:18|eighteen)\s+hostages?\b",
        r"\bhostages?\b[^\n.!?]{0,45}"
        r"\b(?:50|13|18)\b",
        r"\b(?:50|13|18)\b[^\n.!?]{0,45}"
        r"\b(?:held|captive|people)\b",
    ]

    for pattern in patterns:
        for m in re.finditer(
            pattern, text, re.I
        ):
            result.append(
                normalize(m.group(0))
            )

    return list(dict.fromkeys(result))


def classification(text):
    """
    Heuristic pre-annotation only.
    Never returns truth or Gold.
    """

    lower = text.lower()

    mentions = numerical_mentions(
        text
    )

    tokens = text_tokens(
        text
    )

    directly_about_hostages = (
        "hostage" in lower
        or "hostages" in lower
        or "captive" in lower
    )

    mentions_50 = bool(
        re.search(
            r"\b50\b|\bfifty\b",
            lower
        )
    )

    mentions_13 = bool(
        re.search(
            r"\b13\b|\bthirteen\b",
            lower
        )
    )

    mentions_18 = bool(
        re.search(
            r"\b18\b|\beighteen\b",
            lower
        )
    )

    challenges = bool(
        re.search(
            r"\b(exaggerat(?:ion|ed|e)|"
            r"wrong|false|not true|"
            r"get your facts right|"
            r"closer to|only|"
            r"don't believe|do not believe)\b",
            lower
        )
    )

    questions = "?" in text

    related = (
        directly_about_hostages
        or mentions_50
        or "lindt" in lower
    )

    if not related:
        label = "LOW_RELEVANCE"

    elif challenges and (
        mentions_50
        or mentions_13
        or mentions_18
        or directly_about_hostages
    ):
        label = "CHALLENGE_CANDIDATE"

    elif mentions_50 and directly_about_hostages:
        label = "REPEAT_50_CANDIDATE"

    elif mentions_13 or mentions_18:
        label = "ALTERNATIVE_NUMBER_CANDIDATE"

    elif questions:
        label = "QUESTION_CANDIDATE"

    else:
        label = "RELATED_UNRESOLVED"

    return {
        "suggested_role": label,
        "mentions_50": int(mentions_50),
        "mentions_13": int(mentions_13),
        "mentions_18": int(mentions_18),
        "numeric_spans": json.dumps(
            mentions,
            ensure_ascii=False
        ),
        "related_to_hostages": int(related),
        "question_mark": int(questions),
    }


def lexical_similarity(a, b):
    ta = text_tokens(a)
    tb = text_tokens(b)

    # Remove mentions and common noise.
    stop = {
        "rt", "com", "the", "a", "an",
        "to", "is", "at", "on", "of",
        "and", "it", "in", "for",
        "you", "they", "are", "be",
    }

    ta -= stop
    tb -= stop

    if not ta or not tb:
        return 0.0

    return len(ta & tb) / len(ta | tb)


def main():

    nodes = [
        r for r in read_csv(
            SRC / "real_nodes.csv"
        )
        if r["thread_id"] == THREAD_ID
    ]

    edges = [
        r for r in read_csv(
            SRC / "real_reply_edges.csv"
        )
        if r["thread_id"] == THREAD_ID
    ]

    if not nodes:
        raise RuntimeError(
            "Sydney thread missing. "
            "Run Step123 collect first."
        )

    ids = {
        r["tweet_id"] for r in nodes
    }

    for edge in edges:
        if (
            edge["parent_id"] not in ids
            or edge["child_id"] not in ids
        ):
            raise RuntimeError(
                "Observed graph contains missing endpoint"
            )

    if len(nodes) != len(ids):
        raise RuntimeError(
            "Duplicate tweet IDs"
        )

    index = {
        r["tweet_id"]: r
        for r in nodes
    }

    aligned = []

    for node in sorted(
        nodes,
        key=lambda x: (
            x["created_at"],
            x["tweet_id"]
        )
    ):
        proposed = classification(
            node["text"]
        )

        aligned.append({
            "thread_id": THREAD_ID,
            "claim_id": CLAIM_ID,
            "claim_statement": CLAIM,
            "tweet_id": node["tweet_id"],
            "parent_id": node["parent_id"],
            "is_root": node["is_root"],
            "depth": node["depth"],
            "created_at": node["created_at"],
            "text": node["text"],
            "pheme_support": node["support"],
            "pheme_certainty": node["certainty"],
            "pheme_evidentiality": (
                node["evidentiality"]
            ),
            **proposed,
            "introduces_new_claim": "UNREVIEWED",
            "repeats_target_claim": "UNREVIEWED",
            "challenges_target_claim": "UNREVIEWED",
            "historical_support": "UNKNOWN",
            "retrospective_veracity": "UNKNOWN",
            "reviewer1": "",
            "reviewer1_decision": "",
            "reviewer2": "",
            "reviewer2_decision": "",
            "review_evidence_url": "",
            "review_notes": "",
        })

    deps = []

    for edge in edges:
        p = index[edge["parent_id"]]
        c = index[edge["child_id"]]

        similarity = lexical_similarity(
            p["text"],
            c["text"]
        )

        child_role = classification(
            c["text"]
        )["suggested_role"]

        if similarity >= 0.45:
            suggestion = (
                "LEXICALLY_SIMILAR_CANDIDATE"
            )
        elif child_role == "CHALLENGE_CANDIDATE":
            suggestion = (
                "POSSIBLE_CHALLENGE"
            )
        elif child_role == "REPEAT_50_CANDIDATE":
            suggestion = (
                "POSSIBLE_REPETITION"
            )
        else:
            suggestion = "RELATION_UNDETERMINED"

        deps.append({
            "thread_id": THREAD_ID,
            "claim_id": CLAIM_ID,
            "parent_id": p["tweet_id"],
            "child_id": c["tweet_id"],
            "parent_text": p["text"],
            "child_text": c["text"],
            "lexical_jaccard": round(
                similarity, 4
            ),
            "suggested_dependency": suggestion,
            "reply_edge_verified": 1,
            "claim_transmission_verified": 0,
            "reviewer1": "",
            "reviewer1_relation": "",
            "reviewer2": "",
            "reviewer2_relation": "",
            "evidence_for_dependency": "",
        })

    write_csv(
        OUT / "claim_alignment.csv",
        aligned,
        list(aligned[0])
    )

    write_csv(
        OUT / "dependency_candidates.csv",
        deps,
        list(deps[0])
    )

    write_csv(
        OUT / "evidence_registry.csv",
        EVIDENCE,
        list(EVIDENCE[0])
    )

    counts = Counter(
        r["suggested_role"]
        for r in aligned
    )

    report = {
        "case_id": THREAD_ID,
        "claim_id": CLAIM_ID,
        "claim": CLAIM,
        "real_nodes": len(aligned),
        "real_reply_edges": len(deps),
        "original_tweet_texts_complete": all(
            bool(r["text"].strip())
            for r in aligned
        ),
        "preannotation_counts": dict(counts),
        "target_claim_verified": False,
        "retrospective_evidence_leads": len(EVIDENCE),
        "historical_evidence_verified": False,
        "claim_transmission_edges_verified": 0,
        "first_unsupported_origin_gold": False,
        "global_origin_gold": False,
        "limits": [
            "Heuristic suggested roles are not Gold.",
            "2017 evidence is retrospective to 2014 tweets.",
            "Root is not assumed to be misinformation origin.",
            "Reply edges do not automatically transmit claims.",
            "Claim-level double review is required.",
        ],
    }

    (
        OUT / "case_readiness.json"
    ).write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("=" * 79)
    print("STEP 127 — SYDNEY REAL CLAIM ALIGNMENT")
    print("=" * 79)

    for k, v in report.items():
        print(f"{k}: {v}")

    print()
    print("HIGH-PRIORITY POST CANDIDATES")

    interesting = [
        r for r in aligned
        if r["suggested_role"] in (
            "CHALLENGE_CANDIDATE",
            "REPEAT_50_CANDIDATE",
            "ALTERNATIVE_NUMBER_CANDIDATE",
        )
    ]

    for row in interesting:
        print()
        print("ID:", row["tweet_id"])
        print("ROLE:", row["suggested_role"])
        print("DEPTH:", row["depth"])
        print("TEXT:", row["text"][:350])

    print()
    print("[DONE] STEP 127 COMPLETE")


if __name__ == "__main__":
    main()
