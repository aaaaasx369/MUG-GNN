#!/usr/bin/env python3
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = (
    ROOT
    / "data/processed/mug_v5_temporal_dag_eval.jsonl"
)
R = ROOT / "results"

MODEL_ID = "cross-encoder/nli-MiniLM2-L6-H768"

torch.set_num_threads(
    min(4, __import__("os").cpu_count() or 1)
)


def log(*args):
    print(*args, flush=True)


def validate_case(case):
    required = [
        "case_id",
        "split",
        "first_unsupported_node_id",
        "nodes",
    ]

    for key in required:
        if key not in case:
            raise RuntimeError(
                f"Missing required field: {key}"
            )

    if case["split"] not in (
        "train", "val", "test"
    ):
        raise RuntimeError(
            "Invalid split: " + case["split"]
        )

    nodes = case["nodes"]

    if not isinstance(nodes, list) or not nodes:
        raise RuntimeError(
            "Empty DAG: " + case["case_id"]
        )

    node_map = {}

    for node in nodes:
        for key in [
            "node_id",
            "time",
            "text",
            "parent_ids",
        ]:
            if key not in node:
                raise RuntimeError(
                    f"Missing node field {key}"
                )

        node_id = node["node_id"]

        if node_id in node_map:
            raise RuntimeError(
                "Duplicate node ID: " + node_id
            )

        if not isinstance(
            node["parent_ids"], list
        ):
            raise RuntimeError(
                "parent_ids must be a list"
            )

        node_map[node_id] = node

    for node in nodes:
        for parent_id in node["parent_ids"]:
            if parent_id not in node_map:
                raise RuntimeError(
                    "Missing parent: " + str(parent_id)
                )

            if (
                node_map[parent_id]["time"]
                >= node["time"]
            ):
                raise RuntimeError(
                    "Temporal order violation: "
                    + case["case_id"]
                )

    gold = case["first_unsupported_node_id"]

    if gold not in node_map:
        raise RuntimeError(
            "Gold mutation node not found"
        )

    if not node_map[gold]["parent_ids"]:
        raise RuntimeError(
            "Gold mutation is a root node; "
            "first unsupported mutation requires "
            "a node with parents"
        )

    return node_map


def load_dataset():
    if not DATA.exists():
        raise FileNotFoundError(
            "\nE7-R requires a real labeled DAG dataset.\n"
            "Expected: " + str(DATA) + "\n"
            "Do not create synthetic evaluation scores "
            "without the actual V5 labels."
        )

    cases = []

    with open(DATA, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))

    if not cases:
        raise RuntimeError("DAG file is empty")

    case_ids = [
        case["case_id"]
        for case in cases
    ]

    if len(case_ids) != len(set(case_ids)):
        raise RuntimeError(
            "Duplicate case_id"
        )

    for case in cases:
        validate_case(case)

    for split in ("val", "test"):
        if not any(
            c["split"] == split for c in cases
        ):
            raise RuntimeError(
                "Required split missing: " + split
            )

    log(
        "[DAG]",
        len(cases),
        "cases validated"
    )

    return cases


def load_nli():
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(MODEL_ID)
        .eval()
    )

    labels = {
        str(value).lower(): int(key)
        for key, value in model.config.id2label.items()
    }

    if "entailment" not in labels:
        raise RuntimeError(
            "NLI entailment label missing"
        )

    return (
        tokenizer,
        model,
        labels["entailment"],
    )


def calculate_support(cases):
    tokenizer, model, entail_id = load_nli()

    rows = []
    pairs = []

    for case in cases:
        nodes = validate_case(case)

        for node in case["nodes"]:
            parents = node["parent_ids"]

            if not parents:
                continue

            premise = " ".join(
                nodes[parent]["text"]
                for parent in parents
            )

            pairs.append((
                premise,
                node["text"],
            ))

            rows.append({
                "case_id": case["case_id"],
                "split": case["split"],
                "node_id": node["node_id"],
                "time": node["time"],
                "parent_count": len(parents),
                "gold_node": case[
                    "first_unsupported_node_id"
                ],
            })

    probabilities = []
    truncations = []

    for start in range(0, len(pairs), 16):
        block = pairs[start:start+16]

        lengths = [
            len(tokenizer(
                premise,
                hypothesis,
                add_special_tokens=True,
                truncation=False,
            )["input_ids"])
            for premise, hypothesis in block
        ]

        truncations.extend([
            int(n > 256)
            for n in lengths
        ])

        batch = tokenizer(
            [p[0] for p in block],
            [p[1] for p in block],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )

        with torch.no_grad():
            output = (
                model(**batch)
                .logits
                .softmax(dim=-1)
                .numpy()
            )

        probabilities.extend(
            output[:, entail_id].tolist()
        )

        if start % 800 == 0:
            log(
                "[R NLI]",
                start,
                "/",
                len(pairs)
            )

    frame = pd.DataFrame(rows)

    frame["entailment"] = probabilities
    frame["truncated"] = truncations

    frame.to_csv(
        R / "mug_e7r_node_support.csv",
        index=False
    )

    log(
        "[R] Paired-input truncation rate:",
        round(
            frame["truncated"].mean(),
            4,
        )
    )

    return frame


def first_unsupported(subset, threshold):
    ordered = subset.sort_values(
        ["time", "node_id"]
    )

    unsupported = ordered[
        ordered["entailment"] < threshold
    ]

    if len(unsupported):
        return unsupported.iloc[0]["node_id"]

    # Abstention rather than inventing a mutation.
    return None


def score_threshold(frame, threshold, split):
    rows = []

    data = frame[
        frame["split"] == split
    ]

    for case_id, group in data.groupby("case_id"):
        prediction = first_unsupported(
            group, threshold
        )

        gold = group.iloc[0]["gold_node"]

        rows.append({
            "case_id": case_id,
            "split": split,
            "gold_node": gold,
            "predicted_node": prediction,
            "correct": int(prediction == gold),
            "abstained": int(prediction is None),
        })

    return pd.DataFrame(rows)


def main():
    cases = load_dataset()

    frame = calculate_support(cases)

    candidates = np.linspace(
        0.05, 0.95, 19
    )

    scores = []

    for threshold in candidates:
        result = score_threshold(
            frame, threshold, "val"
        )

        scores.append({
            "threshold": float(threshold),
            "val_exact": float(
                result["correct"].mean()
            ),
            "val_abstain": float(
                result["abstained"].mean()
            ),
        })

    validation = pd.DataFrame(scores)

    validation.to_csv(
        R / "mug_e7r_validation_thresholds.csv",
        index=False
    )

    # Tune only on validation.
    selected = validation.sort_values(
        ["val_exact", "val_abstain", "threshold"],
        ascending=[False, True, True],
    ).iloc[0]

    threshold = float(
        selected["threshold"]
    )

    test = score_threshold(
        frame, threshold, "test"
    )

    test.to_csv(
        R / "mug_e7r_test_cases.csv",
        index=False
    )

    summary = pd.DataFrame([{
        "model": "nli_temporal_baseline",
        "selected_threshold": threshold,
        "test_cases": len(test),
        "exact_localization": float(
            test["correct"].mean()
        ),
        "abstention_rate": float(
            test["abstained"].mean()
        ),
    }])

    summary.to_csv(
        R / "mug_e7r_summary.csv",
        index=False
    )

    log("\n========== E7-R LOCALIZATION ==========")
    log(summary.to_string(index=False))
    log("\n[DONE] E7-R completed")


if __name__ == "__main__":
    main()
