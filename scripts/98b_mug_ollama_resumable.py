#!/usr/bin/env python3

import argparse
import csv
import json
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT = (
    ROOT
    / "data/real_claims/averitec_candidates/candidates.jsonl"
)

OUT = ROOT / "results/mug_real_auto"
OUT.mkdir(parents=True, exist_ok=True)

LABELS = {
    "supported": "Supported",
    "refuted": "Refuted",
    "notenoughevidence": "Not Enough Evidence",
    "conflictingevidencecherrypicking":
        "Conflicting Evidence/Cherrypicking",
}

FIELDS = [
    "case_id",
    "model",
    "reference_verdict",
    "automatic_verdict",
    "status",
    "rationale",
    "raw_response",
    "elapsed_seconds",
    "first_token_seconds",
    "prompt_eval_seconds",
    "eval_seconds",
    "error",
]


def normalize(value):
    key = re.sub(
        r"[^a-z0-9]+", "",
        str(value).lower()
    )
    return LABELS.get(key, "UNKNOWN")


def load_cases():
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    return [
        json.loads(line)
        for line in INPUT.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def load_previous(path):
    if not path.exists():
        return {}

    with path.open(
        encoding="utf-8",
        newline=""
    ) as f:
        return {
            row["case_id"]: row
            for row in csv.DictReader(f)
        }


def save(path, records):
    temp = path.with_suffix(".tmp")

    with temp.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS
        )
        writer.writeheader()
        writer.writerows(records.values())

    temp.replace(path)


def build_prompt(case):
    evidence_lines = []

    for e in case.get("evidence", []):
        evidence_lines.append(
            "Question: "
            + str(e.get("question", ""))
            + "\nAnswer: "
            + str(e.get("answer", ""))
            + "\nSource: "
            + str(e.get("source_url", ""))
        )

    evidence = "\n\n".join(evidence_lines)

    prompt = f"""
You are a fact verification assistant.

Evaluate the following claim using ONLY
the provided evidence.

Choose exactly one of these labels:

Supported
Refuted
Not Enough Evidence
Conflicting Evidence/Cherrypicking

Rules:
1. Do not use external knowledge.
2. If evidence is insufficient, use Not Enough Evidence.
3. Return valid JSON only.
4. Include "verdict" and "rationale".

CLAIM:
{case["claim"]}

EVIDENCE:
{evidence[:5500]}
"""

    return prompt


def infer(case, args):
    payload = {
        "model": args.model,
        "prompt": build_prompt(case),
        "stream": True,
        "format": "json",
        "think": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": 512
        }
    }

    req = urllib.request.Request(
        args.url.rstrip("/") + "/api/generate",
        data=json.dumps(
            payload
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        }
    )

    start = time.monotonic()
    first_token = None
    chunks = []
    final = {}

    with urllib.request.urlopen(
        req,
        timeout=args.timeout
    ) as response:
        for line in response:
            if not line.strip():
                continue

            item = json.loads(line)

            if item.get("error"):
                raise RuntimeError(
                    str(item["error"])
                )

            token = item.get("response", "")

            if token:
                if first_token is None:
                    first_token = (
                        time.monotonic() - start
                    )

                chunks.append(token)

            if item.get("done"):
                final = item
                break

    if not final.get("done"):
        raise RuntimeError(
            "Ollama stream did not finish"
        )

    raw = "".join(chunks).strip()

    if not raw:
        raise RuntimeError(
            "EMPTY_RESPONSE: "
            f"done_reason={final.get('done_reason')} "
            f"eval_count={final.get('eval_count')} "
            f"thinking_chars={len(final.get('thinking', ''))}"
        )

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"INVALID_JSON: {exc}; "
            f"raw_preview={raw[:500]!r}"
        ) from exc

    if not isinstance(parsed, dict):
        raise ValueError(
            "Ollama did not return a JSON object"
        )

    verdict = normalize(
        parsed.get(
            "verdict",
            parsed.get("label", "")
        )
    )

    return {
        "automatic_verdict": verdict,
        "status": (
            "OK"
            if verdict != "UNKNOWN"
            else "UNRECOGNIZED_LABEL"
        ),
        "rationale": str(
            parsed.get("rationale", "")
        ),
        "raw_response": raw,
        "elapsed_seconds": round(
            time.monotonic() - start,
            2
        ),
        "first_token_seconds": (
            round(first_token, 2)
            if first_token is not None
            else ""
        ),
        "prompt_eval_seconds": round(
            final.get(
                "prompt_eval_duration", 0
            ) / 1e9,
            2
        ),
        "eval_seconds": round(
            final.get(
                "eval_duration", 0
            ) / 1e9,
            2
        ),
        "error": "",
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="qwen3.6:27b"
    )
    parser.add_argument(
        "--url",
        default="http://140.113.87.164:11434"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=30
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=900
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2
    )

    args = parser.parse_args()

    safe_model = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        args.model
    )

    result_path = (
        OUT
        / f"claim_verification_{safe_model}.csv"
    )

    records = load_previous(result_path)
    cases = load_cases()[:args.limit]

    for i, case in enumerate(cases, 1):
        cid = case["case_id"]

        if records.get(
            cid, {}
        ).get("status") == "OK":
            print(
                f"[SKIP] {i}/{len(cases)} {cid}",
                flush=True
            )
            continue

        row = {
            field: ""
            for field in FIELDS
        }

        row["case_id"] = cid
        row["model"] = args.model

        row["reference_verdict"] = case.get(
            "dataset_label",
            ""
        )

        for attempt in range(
            args.retries + 1
        ):
            try:
                result = infer(
                    case,
                    args
                )

                row.update(result)
                break

            except Exception as exc:
                row["status"] = "API_ERROR"
                row["automatic_verdict"] = ""
                row["error"] = (
                    f"{type(exc).__name__}: {exc}"
                )[:1000]

                print(
                    f"[RETRY] {cid} "
                    f"attempt={attempt + 1} "
                    f"error={row['error']}",
                    flush=True
                )

                if attempt < args.retries:
                    time.sleep(5)

        records[cid] = row
        save(result_path, records)

        print(
            f"[CLAIM] {i}/{len(cases)} "
            f"{cid} "
            f"status={row['status']} "
            f"verdict={row['automatic_verdict']} "
            f"elapsed={row['elapsed_seconds']}s "
            f"first_token={row['first_token_seconds']}s",
            flush=True
        )

    valid = [
        r for r in records.values()
        if r["status"] == "OK"
    ]

    print("\n========== SUMMARY ==========")
    print("Model:", args.model)
    print("Total selected:", len(cases))
    print("Successful:", len(valid))
    print("Output:", result_path)

    print(
        "[DONE] REAL CLAIM VERIFICATION",
        flush=True
    )


if __name__ == "__main__":
    main()
