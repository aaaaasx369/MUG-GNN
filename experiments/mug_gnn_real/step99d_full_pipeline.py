#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MUG-GNN Step 99D
Qwen-assisted Evidence Adjudication and Benchmark Preparation

Input:
    Step 99C revision_chains.jsonl
    Step 99C Wikipedia revision cache

Outputs:
    edge_judgments.jsonl
    review_queue.csv
    adjudication.csv (created only if absent)
    silver_candidates.jsonl
    silver_summary.json
    model_input.jsonl
    model_manifest.json

IMPORTANT:
    Qwen judgments are provisional, NOT verified truth.
    Wikipedia edit history is not independent evidence.
    No frozen GNN predictions are fabricated.
"""

import argparse
import collections
import csv
import difflib
import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

import mwparserfromhell
import requests
from tqdm import tqdm


ALLOWED = {
    "LIKELY_UNSUPPORTED",
    "LIKELY_SUPPORTED",
    "NO_RELEVANT_CHANGE",
    "UNKNOWN",
}

REVIEW_LABELS = {
    "SUPPORTED_CHANGE",
    "UNSUPPORTED_CHANGE",
    "NO_RELEVANT_CHANGE",
    "UNKNOWN",
}

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were",
    "and", "or", "on", "at", "of", "to", "from",
    "with", "by", "for", "in", "it", "they",
    "he", "she", "his", "her", "their", "has",
    "have", "had", "be", "been", "that", "this",
    "more", "less", "than", "under", "over",
    "before", "after", "during", "who", "which",
}


def read_jsonl(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                yield json.loads(line)
            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSONL {path}:{line_number}"
                ) from exc


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(
                    record, ensure_ascii=False
                ) + "\n"
            )


def write_json(path, value):
    Path(path).write_text(
        json.dumps(
            value, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )


def normalize(text):
    text = unicodedata.normalize(
        "NFKC", str(text or "")
    )
    text = text.replace("\ufffd", " ")
    text = text.casefold()
    text = re.sub(r"[^\w]+", " ", text)
    return " ".join(text.split())


def sha(text):
    return hashlib.sha256(
        str(text).encode("utf-8")
    ).hexdigest()


def clean_wiki(text):
    try:
        return mwparserfromhell.parse(
            text
        ).strip_code(
            normalize=True,
            collapse=True,
        )
    except Exception:
        return text


def get_revision(cache_dirs, revision_id):
    filename = f"revision_{revision_id}.json"

    for cache in cache_dirs:
        path = Path(cache) / filename

        if not path.exists():
            continue

        obj = json.loads(
            path.read_text(encoding="utf-8")
        )

        if obj.get("content"):
            return obj

    raise FileNotFoundError(
        f"Revision content unavailable: {revision_id}"
    )


def get_paragraphs(text):
    result = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        pieces = re.split(
            r"(?<=[.!?])\s+",
            line,
        )

        for piece in pieces:
            piece = piece.strip()

            if piece:
                result.append(piece)

    return result


def claim_terms(claims):
    terms = set()

    for claim in claims:
        terms.update(
            word
            for word in normalize(claim).split()
            if word not in STOPWORDS
            and len(word) >= 3
        )

    return terms


def find_relevant_edits(before, after, claims):
    """
    Paragraph-level changes, rather than whole-document
    token SequenceMatcher.

    Matching is heuristic. It ranks edit candidates
    but never establishes factual correctness.
    """

    before_parts = get_paragraphs(before)
    after_parts = get_paragraphs(after)

    before_normalized = [
        normalize(x) for x in before_parts
    ]
    after_normalized = [
        normalize(x) for x in after_parts
    ]

    matcher = difflib.SequenceMatcher(
        None,
        before_normalized,
        after_normalized,
        autojunk=False,
    )

    terms = claim_terms(claims)
    edits = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        old = " ".join(before_parts[i1:i2])
        new = " ".join(after_parts[j1:j2])

        old_words = set(normalize(old).split())
        new_words = set(normalize(new).split())

        changed = old_words ^ new_words
        overlap = terms & (old_words | new_words)
        direct_overlap = terms & changed

        score = (
            3 * len(direct_overlap)
            + len(overlap)
        )

        edits.append({
            "operation": tag,
            "before": old[:1800],
            "after": new[:1800],
            "claim_overlap": sorted(overlap),
            "changed_claim_terms": sorted(
                direct_overlap
            ),
            "relevance_score": score,
        })

    edits.sort(
        key=lambda x: x["relevance_score"],
        reverse=True,
    )

    return edits


def extract_reference_urls(raw, limit=15):
    """
    Reference candidates from Wikipedia source.
    Their presence DOES NOT independently verify
    a claim or the contents of a source.
    """

    pattern = r"https?://[^\s\]\[<>{}|\"']+"

    urls = re.findall(pattern, raw)

    result = []
    seen = set()

    for url in urls:
        url = url.rstrip(".,;:)]")

        try:
            parsed = urlparse(url)

            if parsed.scheme not in {"http", "https"}:
                continue

            if not parsed.netloc:
                continue

        except Exception:
            continue

        if url in seen:
            continue

        seen.add(url)
        result.append(url)

        if len(result) >= limit:
            break

    return result


class OllamaJudge:

    def __init__(
        self,
        base_url,
        model,
        timeout,
        retries,
    ):
        self.url = (
            base_url.rstrip("/")
            + "/api/chat"
        )

        self.model = model
        self.timeout = timeout
        self.retries = retries

        self.session = requests.Session()

    def ask(self, payload):
        system = """
You are an evidence-auditing research assistant.

Your task is to assess whether a Wikipedia edit
changes factual content relevant to target claims.

The Wikipedia revision itself is not independent
evidence of factual truth.

Do not assume that:
- reverted content was necessarily false;
- a numerical update is unsupported;
- VitaminC claims are ground truth;
- a revision diff proves misinformation;
- missing citations prove a statement is false.

Return one JSON object with EXACTLY these fields:

{
  "label": "LIKELY_UNSUPPORTED |
            LIKELY_SUPPORTED |
            NO_RELEVANT_CHANGE |
            UNKNOWN",
  "claim_relevant": true,
  "before_proposition": "...",
  "after_proposition": "...",
  "reason": "...",
  "independent_evidence_required": true,
  "suggested_verification": "...",
  "confidence": 0.0
}

For factual support decisions, absent verified
independent evidence, prefer UNKNOWN.

LIKELY_UNSUPPORTED is only a provisional suspicion.
LIKELY_SUPPORTED is only a provisional suspicion.

Use NO_RELEVANT_CHANGE only when reasonably
confident the target factual propositions did
not change.

Do not invent sources or claim to have visited URLs.
Do not output Markdown.
"""

        body = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "think": False,
            "options": {
                "temperature": 0,
                "num_ctx": 8192,
                "num_predict": 650,
            },
            "messages": [
                {
                    "role": "system",
                    "content": system,
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        payload,
                        ensure_ascii=False,
                    ),
                },
            ],
        }

        last_error = None

        for attempt in range(self.retries):
            try:
                response = self.session.post(
                    self.url,
                    json=body,
                    timeout=self.timeout,
                )

                response.raise_for_status()

                data = response.json()

                content = data.get(
                    "message", {}
                ).get("content", "")

                obj = json.loads(content)

                label = str(
                    obj.get("label", "UNKNOWN")
                ).upper().strip()

                if label not in ALLOWED:
                    label = "UNKNOWN"

                confidence = float(
                    obj.get("confidence", 0)
                )

                confidence = max(
                    0.0,
                    min(1.0, confidence),
                )

                return {
                    "label": label,
                    "claim_relevant": (
                        obj.get("claim_relevant")
                        is True
                    ),
                    "before_proposition": str(
                        obj.get(
                            "before_proposition", ""
                        )
                    )[:1200],
                    "after_proposition": str(
                        obj.get(
                            "after_proposition", ""
                        )
                    )[:1200],
                    "reason": str(
                        obj.get("reason", "")
                    )[:2000],
                    "independent_evidence_required": True,
                    "suggested_verification": str(
                        obj.get(
                            "suggested_verification",
                            "",
                        )
                    )[:1500],
                    "confidence": confidence,
                }

            except Exception as exc:
                last_error = str(exc)

                time.sleep(
                    min(15, 2 ** attempt)
                )

        return {
            "label": "UNKNOWN",
            "claim_relevant": False,
            "before_proposition": "",
            "after_proposition": "",
            "reason": (
                "LLM processing failed: "
                + str(last_error)
            ),
            "independent_evidence_required": True,
            "suggested_verification": "",
            "confidence": 0.0,
        }


def make_edge_key(chain_id, edge):
    return (
        chain_id
        + "||"
        + edge["source"]
        + "||"
        + edge["target"]
    )


def build_silver(chains, judgments):
    silver = []

    for chain in chains:
        chain_id = chain["chain_id"]

        labels = []
        confidences = []
        complete = True

        for edge in chain["edges"]:
            key = make_edge_key(chain_id, edge)
            row = judgments.get(key)

            if row is None:
                complete = False
                break

            label = row["qwen_label"]

            if label == "UNKNOWN":
                complete = False

            labels.append(label)
            confidences.append(
                row["confidence"]
            )

        unsupported_positions = [
            i + 1
            for i, label in enumerate(labels)
            if label == "LIKELY_UNSUPPORTED"
        ]

        # Only a full sequence without UNKNOWN
        # may create a provisional first origin.
        if not complete:
            origin_ids = None
            status = "UNKNOWN"

        elif unsupported_positions:
            first = min(unsupported_positions)

            origin_ids = [
                chain["nodes"][first][
                    "node_id"
                ]
            ]

            status = "SILVER_PROVISIONAL_POSITIVE"

        else:
            origin_ids = []
            status = "SILVER_PROVISIONAL_NEGATIVE"

        silver.append({
            "case_id": chain_id,
            "split": chain["split"],
            "page": chain["page"],
            "num_nodes": len(chain["nodes"]),
            "num_edges": len(chain["edges"]),
            "edge_judgments": labels,
            "provisional_origin_node_ids": (
                origin_ids
            ),
            "status": status,
            "minimum_qwen_confidence": (
                min(confidences)
                if confidences else 0.0
            ),
            "independent_evidence_verified": False,
            "verified_gold": False,
            "is_global_propagation_origin": False,
            "interpretation": (
                "First suspected unsupported edit "
                "within the audited revision chain; "
                "not an independently verified origin."
            ),
        })

    return silver


def make_model_input(chains):
    """
    Export only observable information.
    Gold labels and Qwen labels are excluded.
    """

    data = []

    for chain in chains:
        nodes = []

        for i, node in enumerate(chain["nodes"]):
            nodes.append({
                "node_id": node["node_id"],
                "position": i,
                "revision_id": node["revision_id"],
                "timestamp": node["timestamp"],
                "page": node["title"],
                "matched_evidence_count": node.get(
                    "matched_evidence_count", 0
                ),
            })

        edges = [
            {
                "source": edge["source"],
                "target": edge["target"],
                "relation": (
                    "WIKIPEDIA_PARENT_REVISION"
                ),
                "verified": edge["verified"],
            }
            for edge in chain["edges"]
        ]

        data.append({
            "case_id": chain["chain_id"],
            "split": chain["split"],
            "page": chain["page"],
            "claims": chain["claim_values"],
            "nodes": nodes,
            "edges": edges,
            "task": (
                "FIRST_UNSUPPORTED_MUTATION_"
                "WITHIN_AUDITED_CHAIN"
            ),
        })

    return data


def make_review_rows(chains, judgments):
    rows = []

    for chain in chains:
        cid = chain["chain_id"]

        for edge in chain["edges"]:
            key = make_edge_key(cid, edge)
            q = judgments.get(key, {})

            row = {
                "chain_id": cid,
                "split": chain["split"],
                "case_id": chain["case_id"],
                "claim": " || ".join(
                    chain["claim_values"]
                ),
                "source_node": edge["source"],
                "target_node": edge["target"],
                "source_revision": (
                    edge["source"].rsplit(
                        "rev_", 1
                    )[-1]
                ),
                "target_revision": (
                    edge["target"].rsplit(
                        "rev_", 1
                    )[-1]
                ),
                "source_time": "",
                "target_time": "",
                "diff_excerpt": q.get(
                    "diff_preview", ""
                ),
                # NEVER auto-fill Gold annotations.
                "label": "UNKNOWN",
                "evidence_url": "",
                "reviewer": "",
                "review_notes": "",
                "qwen_candidate": q.get(
                    "qwen_label", "UNKNOWN"
                ),
                "qwen_confidence": q.get(
                    "confidence", 0
                ),
                "qwen_reason": q.get(
                    "reason", ""
                ),
                "verification_suggestion": q.get(
                    "suggested_verification", ""
                ),
                "wikipedia_diff_url": (
                    q.get("wikipedia_diff_url", "")
                ),
            }

            rows.append(row)

    return rows


def write_csv(path, rows):
    if not rows:
        return

    with Path(path).open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--chains",
        default=(
            "outputs/mug_gnn_real/step99c/"
            "revision_chains.jsonl"
        ),
    )

    parser.add_argument(
        "--output",
        default=(
            "outputs/mug_gnn_real/step99d"
        ),
    )

    parser.add_argument(
        "--model",
        default="qwen3.5:27b",
    )

    parser.add_argument(
        "--ollama-url",
        default="http://127.0.0.1:11434",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=240,
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--max-cases",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_dirs = [
        "outputs/mug_gnn_real/step99c/wiki_cache",
        "outputs/mug_gnn_real/step99b/wiki_cache",
    ]

    chains = list(read_jsonl(args.chains))

    if args.max_cases > 0:
        chains = chains[:args.max_cases]

    judge = OllamaJudge(
        args.ollama_url,
        args.model,
        args.timeout,
        args.retries,
    )

    result_path = (
        out / "edge_judgments.jsonl"
    )

    judgments = {}

    if result_path.exists() and not args.force:
        for row in read_jsonl(result_path):
            judgments[row["edge_key"]] = row

    total_edges = sum(
        len(c["edges"])
        for c in chains
    )

    print("=" * 75)
    print("MUG-GNN STEP 99D")
    print("=" * 75)
    print("Chains:", len(chains))
    print("Edges:", total_edges)
    print("LLM:", args.model)
    print("Cached judgments:", len(judgments))

    for chain in tqdm(chains, desc="Chains"):
        cid = chain["chain_id"]
        claims = chain["claim_values"]

        for edge in chain["edges"]:
            key = make_edge_key(cid, edge)

            if key in judgments and not args.force:
                continue

            source_id = edge["source"].rsplit(
                "rev_", 1
            )[-1]

            target_id = edge["target"].rsplit(
                "rev_", 1
            )[-1]

            try:
                before_raw = get_revision(
                    cache_dirs, source_id
                )["content"]

                after_raw = get_revision(
                    cache_dirs, target_id
                )["content"]

                before = clean_wiki(before_raw)
                after = clean_wiki(after_raw)

                # Fast mode: reuse verified Step 99C
                # revision diff excerpts.
                edits = [
                    {
                        "operation": "revision_diff_excerpt",
                        "before": "",
                        "after": str(change)[:500],
                        "claim_overlap": [],
                        "changed_claim_terms": [],
                        "relevance_score": 0,
                    }
                    for change in edge.get(
                        "diff_excerpt", []
                    )[:6]
                ]

                preview = " | ".join(
                    f"{e['operation']}: "
                    f"{e['before'][:180]} "
                    f"=> {e['after'][:180]}"
                    for e in edits[:6]
                )

                refs = extract_reference_urls(
                    after_raw
                )

                payload = {
                    "case_id": cid,
                    "page": chain["page"],
                    "claims": claims,
                    "source_revision": source_id,
                    "target_revision": target_id,
                    "changed_excerpts": edits[:6],
                    "reference_url_candidates": refs,
                    "warning": (
                        "Reference URLs have not been "
                        "opened or verified. Do not "
                        "treat as independent evidence."
                    ),
                }

                judgment = judge.ask(payload)

                record = {
                    "edge_key": key,
                    "chain_id": cid,
                    "split": chain["split"],
                    "case_id": chain["case_id"],
                    "source_node": edge["source"],
                    "target_node": edge["target"],
                    "qwen_label": judgment["label"],
                    "claim_relevant": judgment[
                        "claim_relevant"
                    ],
                    "confidence": judgment[
                        "confidence"
                    ],
                    "before_proposition": judgment[
                        "before_proposition"
                    ],
                    "after_proposition": judgment[
                        "after_proposition"
                    ],
                    "reason": judgment["reason"],
                    "suggested_verification": judgment[
                        "suggested_verification"
                    ],
                    "independent_evidence_verified": False,
                    "reference_url_candidates": refs,
                    "diff_preview": preview,
                    "wikipedia_diff_url": (
                        "https://en.wikipedia.org/"
                        "w/index.php?"
                        f"diff={target_id}"
                        f"&oldid={source_id}"
                    ),
                    "status": "QWEN_CANDIDATE",
                }

            except Exception as exc:
                record = {
                    "edge_key": key,
                    "chain_id": cid,
                    "split": chain["split"],
                    "case_id": chain["case_id"],
                    "source_node": edge["source"],
                    "target_node": edge["target"],
                    "qwen_label": "UNKNOWN",
                    "claim_relevant": False,
                    "confidence": 0.0,
                    "before_proposition": "",
                    "after_proposition": "",
                    "reason": str(exc),
                    "suggested_verification": "",
                    "independent_evidence_verified": False,
                    "reference_url_candidates": [],
                    "diff_preview": "",
                    "wikipedia_diff_url": "",
                    "status": "ERROR",
                }

            judgments[key] = record

            # Incremental checkpoint after every edge.
            write_jsonl(
                result_path,
                judgments.values(),
            )

    silver = build_silver(
        chains, judgments
    )

    write_jsonl(
        out / "silver_candidates.jsonl",
        silver,
    )

    model_input = make_model_input(
        chains
    )

    write_jsonl(
        out / "model_input.jsonl",
        model_input,
    )

    review_rows = make_review_rows(
        chains, judgments
    )

    # Recreated automatically: suggestions only.
    write_csv(
        out / "review_queue.csv",
        review_rows,
    )

    # Never overwrite human review progress.
    adjudication_path = (
        out / "adjudication.csv"
    )

    if not adjudication_path.exists():
        write_csv(
            adjudication_path,
            review_rows,
        )

    counts = dict(
        collections.Counter(
            x["qwen_label"]
            for x in judgments.values()
        )
    )

    silver_counts = dict(
        collections.Counter(
            x["status"]
            for x in silver
        )
    )

    summary = {
        "experiment": "Step 99D",
        "qwen_model": args.model,
        "total_chains": len(chains),
        "total_edges": total_edges,
        "judged_edges": sum(
            make_edge_key(c["chain_id"], e)
            in judgments
            for c in chains
            for e in c["edges"]
        ),
        "qwen_label_distribution": counts,
        "silver_status_distribution": silver_counts,
        "verified_gold_origins": 0,
        "frozen_model_predictions": 0,
    }

    write_json(
        out / "silver_summary.json",
        summary,
    )

    write_json(
        out / "model_manifest.json",
        {
            "task": (
                "FIRST_UNSUPPORTED_MUTATION_"
                "WITHIN_AUDITED_CHAIN"
            ),
            "cases": len(model_input),
            "frozen_models": [
                "M0", "M3R", "M3E"
            ],
            "model_input_path": str(
                out / "model_input.jsonl"
            ),
            "model_checkpoint_status": (
                "NOT_CONNECTED"
            ),
            "model_feature_adapter_status": (
                "NOT_CONNECTED"
            ),
            "contains_gold_labels": False,
            "contains_qwen_labels": False,
            "warning": (
                "Requires original MUG-GNN feature "
                "builder and frozen checkpoints. "
                "Do not treat this JSONL as directly "
                "compatible with the trained models."
            ),
        },
    )

    print("\n" + "=" * 75)
    print("STEP 99D FINAL SUMMARY")
    print("=" * 75)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nOUTPUTS:")
    for path in sorted(out.iterdir()):
        if path.is_file():
            print(" ", path)

    print("\n[DONE] Step 99D pipeline complete.")


if __name__ == "__main__":
    main()
