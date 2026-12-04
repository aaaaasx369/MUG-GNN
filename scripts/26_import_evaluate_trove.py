import json
import re
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "data/external/TROVE/"
    "Part4_evaluation_data/multi_en_files.jsonl"
)

DATA = ROOT / "data/processed"
RESULTS = ROOT / "results"

DATA.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

KS = [1, 2, 3, 5, 10]


def parse_candidates(prompt):
    """
    Extract candidate IDs and text from the
    [Content] section only.

    Supports:
      Candidate Sentence [5]:
      Candidate Sentence [1-23]:
    """
    marker = '[Content]="""'

    if marker not in prompt:
        raise ValueError("Missing Content marker")

    content = prompt.split(marker, 1)[1]
    content = content.split('"""', 1)[0]

    pattern = re.compile(
        r"^Candidate Sentence "
        r"\[([^\]\r\n]+)\]:[ \t]*"
        r"(.*?)"
        r"(?=^Candidate Sentence "
        r"\[[^\]\r\n]+\]:|\Z)",
        re.MULTILINE | re.DOTALL,
    )

    result = {}

    for match in pattern.finditer(content):
        cid = match.group(1).strip()
        text = " ".join(match.group(2).split())

        if not cid or not text:
            raise ValueError(
                "Empty candidate ID or sentence"
            )

        if cid in result:
            raise ValueError(
                f"Duplicate candidate ID: {cid}"
            )

        result[cid] = text

    # An empty candidate pool is valid for coverage auditing.
    # We retain the case rather than dropping it.
    return result


def normalize_mapping(raw):
    return {
        str(k): str(v)
        for k, v in (
            raw.get("global2local_id") or {}
        ).items()
    }


def local_coverage(
    global_gold,
    local_candidates,
    mapping,
):
    """
    Only assess whether GLOBAL gold sources
    are reachable in the LOCAL pool.

    Do not fabricate or drop source labels.
    """
    reachable = {}
    unreachable = {}

    for gid, label in global_gold.items():
        lid = mapping.get(gid)

        if lid is not None and lid in local_candidates:
            if lid in reachable and reachable[lid] != label:
                raise ValueError(
                    f"Conflicting mapped labels: {lid}"
                )
            reachable[lid] = label
        else:
            unreachable[gid] = {
                "relation": label,
                "mapped_local_id": lid
            }

    return reachable, unreachable


def import_cases():
    cases = []
    errors = []

    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)

    with SOURCE.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                raw = json.loads(line)

                global_candidates = parse_candidates(
                    raw["prompt_global"]
                )

                local_candidates = parse_candidates(
                    raw["prompt_local"]
                )

                global_gold = {
                    str(k): str(v)
                    for k, v in (
                        raw.get("ground_truth_global")
                        or {}
                    ).items()
                }

                reported_local_gold = {
                    str(k): str(v)
                    for k, v in (
                        raw.get("ground_truth_local")
                        or {}
                    ).items()
                }

                mapping = normalize_mapping(raw)

                reachable_local, unreachable_local = (
                    local_coverage(
                        global_gold,
                        local_candidates,
                        mapping
                    )
                )

                missing_global = sorted(
                    set(global_gold)
                    - set(global_candidates)
                )

                cases.append({
                    "case_id": (
                        f"{raw['id']}:{raw['target_id']}"
                    ),
                    "document_id": str(raw["id"]),
                    "target_id": raw["target_id"],
                    "target_text": raw["target_sent"],

                    "global_candidates": global_candidates,
                    "global_gold": global_gold,

                    "local_candidates": local_candidates,
                    "reported_local_gold": reported_local_gold,
                    "mapped_local_gold": reachable_local,

                    "global2local_id": mapping,
                    "missing_global_gold": missing_global,
                    "unreachable_local_gold": unreachable_local,
                })

            except Exception as exc:
                errors.append({
                    "line": line_number,
                    "error": repr(exc)
                })

    if errors:
        path = RESULTS / "trove_parse_errors.json"

        path.write_text(
            json.dumps(
                errors, ensure_ascii=False, indent=2
            ),
            encoding="utf-8"
        )

        print("Parsing errors:", len(errors))
        print("First errors:", errors[:10])
        print("[SAVED]", path)

        raise RuntimeError(
            "Structural parsing errors detected. "
            "No cases silently excluded."
        )

    path = DATA / "trove_multi_en_aligned.json"

    path.write_text(
        json.dumps(
            cases, ensure_ascii=False, indent=2
        ),
        encoding="utf-8"
    )

    return cases


def audit(cases):
    gold_links = sum(
        len(c["global_gold"]) for c in cases
    )

    global_reachable = sum(
        len(
            set(c["global_gold"])
            & set(c["global_candidates"])
        )
        for c in cases
    )

    local_reachable = sum(
        len(c["mapped_local_gold"])
        for c in cases
    )

    local_unreachable = sum(
        len(c["unreachable_local_gold"])
        for c in cases
    )

    mixed_local_ids = sum(
        any("-" in str(k)
            for k in c["reported_local_gold"])
        for c in cases
    )

    labels = Counter(
        label
        for c in cases
        for label in c["global_gold"].values()
    )

    print("\n========== TROVE IMPORT ==========")
    print("Cases:", len(cases))
    print(
        "Unique document IDs:",
        len({c["document_id"] for c in cases})
    )
    print(
        "Global candidate pairs:",
        sum(len(c["global_candidates"]) for c in cases)
    )
    print("Gold source links:", gold_links)
    print("Gold relation labels:", dict(labels))

    print("\n========== EMPTY CANDIDATE AUDIT ==========")
    print(
        "Empty global candidate cases:",
        sum(not c["global_candidates"] for c in cases)
    )
    print(
        "Empty local candidate cases:",
        sum(not c["local_candidates"] for c in cases)
    )
    print(
        "Empty global with gold:",
        sum(
            not c["global_candidates"] and bool(c["global_gold"])
            for c in cases
        )
    )
    print(
        "Empty local with gold:",
        sum(
            not c["local_candidates"] and bool(c["global_gold"])
            for c in cases
        )
    )

    print("\n========== COVERAGE AUDIT ==========")
    print("Global gold reachable:", global_reachable)
    print("Global gold unreachable:",
          gold_links - global_reachable)

    print("Local gold reachable:", local_reachable)
    print("Local gold unreachable:", local_unreachable)

    print(
        "Cases with hyphenated reported local gold:",
        mixed_local_ids
    )

    print(
        "Global coverage:",
        round(
            global_reachable / gold_links, 4
        ) if gold_links else None
    )

    print(
        "Local coverage:",
        round(
            local_reachable / gold_links, 4
        ) if gold_links else None
    )

    print(
        "[SAVED]",
        DATA / "trove_multi_en_aligned.json"
    )

    audit_rows = []

    for c in cases:
        audit_rows.append({
            "case_id": c["case_id"],
            "gold_count": len(c["global_gold"]),
            "global_candidates": len(c["global_candidates"]),
            "local_candidates": len(c["local_candidates"]),
            "global_missing": len(c["missing_global_gold"]),
            "local_missing": len(c["unreachable_local_gold"]),
            "reported_local_has_global_ids": any(
                "-" in k
                for k in c["reported_local_gold"]
            )
        })

    audit_path = RESULTS / "trove_coverage_audit.csv"
    pd.DataFrame(audit_rows).to_csv(
        audit_path, index=False
    )

    print("[SAVED]", audit_path)


def evaluate_global(cases):
    corpus = []

    for c in cases:
        corpus.append(c["target_text"])
        corpus.extend(c["global_candidates"].values())

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        sublinear_tf=True,
        max_features=50000
    )

    # This is an unsupervised transductive TF-IDF
    # evaluation: corpus-level IDF uses Part4 text.
    # No gold labels are used to fit the vectorizer.
    vectorizer.fit(corpus)

    records = []
    examples = []

    for c in cases:
        ids = list(c["global_candidates"])
        gold = set(c["global_gold"])

        q = vectorizer.transform(
            [c["target_text"]]
        )
        d = vectorizer.transform(
            [c["global_candidates"][i] for i in ids]
        )

        scores = linear_kernel(q, d)[0]

        order = sorted(
            range(len(ids)),
            key=lambda i: (
                -float(scores[i]),
                ids[i]
            )
        )

        ranked = [ids[i] for i in order]
        reachable_gold = gold & set(ids)

        row = {
            "case_id": c["case_id"],
            "gold_count": len(gold),
            "reachable_gold_count": len(reachable_gold),
            "candidate_count": len(ids)
        }

        for k in KS:
            top = set(ranked[:k])
            hits = len(top & gold)

            # Full gold denominator:
            # missing candidates still count as missed.
            row[f"recall_at_{k}"] = (
                hits / len(gold)
                if gold else np.nan
            )

            row[f"hit_at_{k}"] = (
                int(hits > 0)
                if gold else np.nan
            )

            row[f"precision_at_{k}"] = (
                hits / min(k, len(ids))
                if ids else np.nan
            )

        records.append(row)

        if len(examples) < 3 and gold:
            examples.append({
                "target": c["target_text"],
                "gold": c["global_gold"],
                "top5": [
                    {
                        "id": ids[i],
                        "score": round(
                            float(scores[i]), 4
                        ),
                        "label": c["global_gold"].get(
                            ids[i], "UNLABELED"
                        ),
                        "text": c["global_candidates"][
                            ids[i]
                        ][:250]
                    }
                    for i in order[:5]
                ]
            })

    df = pd.DataFrame(records)

    path = RESULTS / "trove_global_tfidf_details.csv"
    df.to_csv(path, index=False)

    print("\n========== TROVE GLOBAL TF-IDF ==========")
    print("Cases:", len(df))
    print(
        "Cases with gold:",
        int((df["gold_count"] > 0).sum())
    )

    for k in KS:
        print(
            f"K={k:<2} "
            f"Recall={df[f'recall_at_{k}'].mean():.4f} "
            f"Precision={df[f'precision_at_{k}'].mean():.4f} "
            f"Hit={df[f'hit_at_{k}'].mean():.4f}"
        )

    print("\n========== FIRST EXAMPLES ==========")

    for ex in examples:
        print("\nTARGET:", ex["target"][:350])
        print("GOLD:", ex["gold"])

        for p in ex["top5"]:
            print(
                f"  ID={p['id']} "
                f"score={p['score']:.4f} "
                f"label={p['label']}"
            )
            print(" ", p["text"])

    print("\n[SAVED]", path)


if __name__ == "__main__":
    cases = import_cases()
    audit(cases)
    evaluate_global(cases)
