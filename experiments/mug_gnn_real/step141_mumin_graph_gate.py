#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 141 — MuMiN Graph Feasibility Audit

Input:
  outputs/mug_gnn_real/step140/mumin.zip

Audit:
  1. Actual node schemas
  2. Tweet -> Claim links
  3. Reply -> Tweet links
  4. Fact-checked claim coverage
  5. Availability of tweet/reply text and time
  6. Whether multi-hop reply propagation is available

No fabricated edges.
No automatic origin gold.

IMPORTANT:
  MuMiN files contain pandas pickles.
  Only load the archive already obtained from
  the trusted University of Bristol source.
"""

import json
import re
import zipfile
from pathlib import Path

import pandas as pd


BASE = Path("outputs/mug_gnn_real")
ARCHIVE = BASE / "step140/mumin.zip"
OUT = BASE / "step141"
OUT.mkdir(parents=True, exist_ok=True)

TABLES = [
    "claim",
    "tweet",
    "reply",
    "tweet_discusses_claim",
    "reply_reply_to_tweet",
    "reply_quote_of_tweet",
]

TEXT_NAMES = {
    "text", "full_text", "text_en",
    "content", "body", "tweet_text",
    "reply_text",
}

TIME_NAMES = {
    "date", "created_at", "timestamp",
    "created", "time", "tweet_date",
    "reply_date",
}

ID_NAMES = {
    "id", "id_str", "tweet_id",
    "reply_id", "twitter_id",
}


def save(name, obj):
    (OUT / name).write_text(
        json.dumps(
            obj, ensure_ascii=False,
            indent=2, default=str
        ),
        encoding="utf-8"
    )


def find_member(z, name):
    matches = [
        n for n in z.namelist()
        if Path(n).name == name
    ]
    return matches[0] if len(matches) == 1 else None


def load_table(z, name):
    member = find_member(z, name)

    if member is None:
        return None

    with z.open(member) as f:
        return pd.read_pickle(
            f, compression="xz"
        )


def schema_report(df):
    if df is None:
        return {"exists": False}

    columns = [str(c) for c in df.columns]
    lower = {c.lower() for c in columns}

    return {
        "exists": True,
        "rows": len(df),
        "columns": columns,
        "text_columns": sorted(
            lower & TEXT_NAMES
        ),
        "time_columns": sorted(
            lower & TIME_NAMES
        ),
        "id_columns": sorted(
            lower & ID_NAMES
        ),
    }


def clean_keys(series):
    # Normalize IDs without converting integer IDs
    # through floating-point arithmetic.
    return series.astype("string").str.strip()


def main():
    if not ARCHIVE.exists():
        raise SystemExit(
            "Missing step140/mumin.zip"
        )

    print("=" * 76)
    print("STEP 141 — MUMIN REAL GRAPH GATE")
    print("=" * 76)

    schemas = {}
    summary = {}

    with zipfile.ZipFile(ARCHIVE) as z:

        # Read node schemas first.
        for name in ["claim", "tweet", "reply"]:
            print("\n[READ]", name, flush=True)
            df = load_table(z, name)

            schemas[name] = schema_report(df)

            print(
                "ROWS:",
                schemas[name].get("rows")
            )
            print(
                "COLUMNS:",
                schemas[name].get("columns")
            )
            print(
                "TEXT COLUMNS:",
                schemas[name].get("text_columns")
            )
            print(
                "TIME COLUMNS:",
                schemas[name].get("time_columns")
            )

            if name == "claim":
                if "label" in df.columns:
                    summary["claim_labels"] = (
                        df["label"]
                        .astype(str)
                        .value_counts()
                        .to_dict()
                    )

                if "reviewers" in df.columns:
                    summary[
                        "claims_with_reviewer_links"
                    ] = int(
                        df["reviewers"]
                        .notna().sum()
                    )

                if "id" in df.columns:
                    claim_info = df[
                        ["id", "label"]
                    ].copy()

                    claim_info["id"] = clean_keys(
                        claim_info["id"]
                    )
                else:
                    claim_info = None

            if name == "tweet":
                if "id" in df.columns:
                    tweet_ids = set(
                        clean_keys(
                            df["id"]
                        ).dropna()
                    )
                else:
                    tweet_ids = set()

            if name == "reply":
                if "id" in df.columns:
                    reply_ids = set(
                        clean_keys(
                            df["id"]
                        ).dropna()
                    )
                else:
                    reply_ids = set()

            del df

        # Load actual relationship tables.
        print(
            "\n[READ] tweet_discusses_claim",
            flush=True
        )
        tc = load_table(
            z, "tweet_discusses_claim"
        )

        print(
            "[READ] reply_reply_to_tweet",
            flush=True
        )
        rt = load_table(
            z, "reply_reply_to_tweet"
        )

        print(
            "[READ] reply_quote_of_tweet",
            flush=True
        )
        qt = load_table(
            z, "reply_quote_of_tweet"
        )

        for name, df in [
            ("tweet_discusses_claim", tc),
            ("reply_reply_to_tweet", rt),
            ("reply_quote_of_tweet", qt),
        ]:
            schemas[name] = schema_report(df)

            print(
                name,
                "ROWS:",
                schemas[name].get("rows")
            )
            print(
                "COLUMNS:",
                schemas[name].get("columns")
            )

        if tc is None or rt is None:
            raise RuntimeError(
                "Required relationship table missing"
            )

        required = {"src", "tgt"}

        if not required.issubset(tc.columns):
            raise RuntimeError(
                "Tweet-claim relation has unexpected schema"
            )

        if not required.issubset(rt.columns):
            raise RuntimeError(
                "Reply-tweet relation has unexpected schema"
            )

        tc = tc[["src", "tgt"]].copy()
        rt = rt[["src", "tgt"]].copy()

        for df in [tc, rt]:
            df["src"] = clean_keys(df["src"])
            df["tgt"] = clean_keys(df["tgt"])

        # Directed relations are interpreted exactly
        # according to their published names:
        #
        # tweet_discusses_claim:
        #   src = Tweet, tgt = Claim
        #
        # reply_reply_to_tweet:
        #   src = Reply, tgt = Tweet

        claim_tweets = tc.groupby(
            "tgt", sort=False
        )["src"].nunique()

        tweet_replies = rt.groupby(
            "tgt", sort=False
        )["src"].nunique()

        claim_edges = tc.merge(
            tweet_replies.rename(
                "reply_count"
            ),
            left_on="src",
            right_index=True,
            how="left",
        )

        claim_edges["reply_count"] = (
            claim_edges["reply_count"]
            .fillna(0)
            .astype(int)
        )

        claim_reply_summary = (
            claim_edges
            .groupby("tgt", sort=False)
            .agg(
                linked_tweets=(
                    "src", "nunique"
                ),
                tweets_with_replies=(
                    "reply_count",
                    lambda x: int(
                        (x > 0).sum()
                    )
                ),
                attached_reply_edges=(
                    "reply_count", "sum"
                ),
            )
            .reset_index()
        )

        claim_reply_summary = (
            claim_reply_summary.rename(
                columns={"tgt": "claim_id"}
            )
        )

        if claim_info is not None:
            claim_reply_summary = (
                claim_reply_summary.merge(
                    claim_info.rename(
                        columns={
                            "id": "claim_id"
                        }
                    ),
                    on="claim_id",
                    how="left",
                )
            )

        if "label" in claim_reply_summary:
            misinfo = claim_reply_summary[
                claim_reply_summary["label"]
                == "misinformation"
            ]
        else:
            misinfo = claim_reply_summary.iloc[0:0]

        summary.update({
            "linked_claims": int(
                tc["tgt"].nunique()
            ),
            "linked_tweets": int(
                tc["src"].nunique()
            ),
            "reply_edges": len(rt),
            "replies_attached_to_claim_tweets": int(
                claim_edges[
                    "reply_count"
                ].sum()
            ),
            "claims_with_reply_edges": int(
                (
                    claim_reply_summary[
                        "attached_reply_edges"
                    ] > 0
                ).sum()
            ),
            "misinformation_claims_with_reply_edges": int(
                (
                    misinfo[
                        "attached_reply_edges"
                    ] > 0
                ).sum()
            ),
            "claims_with_at_least_5_reply_edges": int(
                (
                    claim_reply_summary[
                        "attached_reply_edges"
                    ] >= 5
                ).sum()
            ),
            "claims_with_at_least_20_reply_edges": int(
                (
                    claim_reply_summary[
                        "attached_reply_edges"
                    ] >= 20
                ).sum()
            ),
            "tweet_node_id_count": len(
                tweet_ids
            ),
            "reply_node_id_count": len(
                reply_ids
            ),
            "tweet_claim_src_ids_present_in_tweet_table": int(
                tc["src"].isin(tweet_ids).sum()
            ),
            "reply_relation_src_ids_present_in_reply_table": int(
                rt["src"].isin(reply_ids).sum()
            ),
            "reply_relation_tgt_ids_present_in_tweet_table": int(
                rt["tgt"].isin(tweet_ids).sum()
            ),
            "multi_hop_reply_propagation_verified": False,
            "first_unsupported_origin_gold": 0,
        })

        # Save a claim-level ranking by available
        # graph size, not by assumed misinformation.
        ranked = claim_reply_summary.sort_values(
            "attached_reply_edges",
            ascending=False,
        ).head(100)

        ranked.to_csv(
            OUT / "top_claim_reply_graphs.csv",
            index=False,
            encoding="utf-8-sig",
        )

    save("raw_schemas.json", schemas)
    save("graph_coverage.json", summary)

    print("\n" + "=" * 76)
    print("GRAPH COVERAGE")
    print("=" * 76)

    for k, v in summary.items():
        print(f"{k}: {v}")

    has_tweet_text = bool(
        schemas["tweet"].get("text_columns")
    )

    has_reply_text = bool(
        schemas["reply"].get("text_columns")
    )

    has_tweet_time = bool(
        schemas["tweet"].get("time_columns")
    )

    has_reply_time = bool(
        schemas["reply"].get("time_columns")
    )

    print("\n" + "=" * 76)
    print("ORIGIN DATA GATE")
    print("=" * 76)

    print(
        "tweet_text_column_present:",
        has_tweet_text
    )
    print(
        "reply_text_column_present:",
        has_reply_text
    )
    print(
        "tweet_time_column_present:",
        has_tweet_time
    )
    print(
        "reply_time_column_present:",
        has_reply_time
    )
    print(
        "real_multi_hop_reply_chain_verified:",
        False
    )
    print(
        "verified_first_unsupported_origin_gold:",
        0
    )

    if not (
        has_tweet_text
        and has_reply_text
        and has_tweet_time
        and has_reply_time
    ):
        print(
            "\nDECISION: NOT YET ELIGIBLE "
            "FOR CLAIM-LEVEL ORIGIN GOLD"
        )
        print(
            "Missing original text or timestamps. "
            "Need rehydration or another verified "
            "data source."
        )
    else:
        print(
            "\nDECISION: NODE FEATURES PRESENT; "
            "MULTI-HOP STRUCTURE AND CLAIM "
            "PROVENANCE STILL NEED REVIEW"
        )

    print("\n[DONE] Step 141")


if __name__ == "__main__":
    main()
