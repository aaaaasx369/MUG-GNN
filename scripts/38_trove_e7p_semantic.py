#!/usr/bin/env python3
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
torch.set_num_threads(min(4, __import__("os").cpu_count() or 1))


def load_module(name, filename):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(
        name, path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E = load_module("e7n_p", "35_trove_hard_negative_sets.py")
G = load_module("e7g_p", "31_trove_graph_ablation.py")


def log(*args):
    print(*args, flush=True)


def load_nli():
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
    )

    model_id = "cross-encoder/nli-MiniLM2-L6-H768"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = (
        AutoModelForSequenceClassification
        .from_pretrained(model_id)
        .eval()
    )

    labels = {
        str(value).lower(): int(key)
        for key, value in model.config.id2label.items()
    }

    if "entailment" not in labels:
        raise RuntimeError(
            "NLI entailment label unavailable: "
            + str(model.config.id2label)
        )

    return tokenizer, model, labels["entailment"]


def score_pairs(
    tokenizer, model, entailment_id, pairs
):
    scores = []
    truncated = []

    for start in range(0, len(pairs), 16):
        block = pairs[start:start+16]

        texts_a = [x[0] for x in block]
        texts_b = [x[1] for x in block]

        # Record actual paired-input truncation
        # using tokenizer's untruncated lengths.
        lengths = [
            len(tokenizer(
                a, b,
                add_special_tokens=True,
                truncation=False,
            )["input_ids"])
            for a, b in block
        ]

        truncated.extend(
            [int(n > 256) for n in lengths]
        )

        batch = tokenizer(
            texts_a,
            texts_b,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )

        with torch.no_grad():
            probability = (
                model(**batch)
                .logits
                .softmax(dim=-1)
                .numpy()
            )

        scores.extend(
            probability[:, entailment_id].tolist()
        )

        if start % 1600 == 0:
            log(
                "[P NLI]",
                start,
                "/",
                len(pairs),
            )

    return np.asarray(scores), np.asarray(truncated)


def build_candidate_sets(
    records, entries, cases,
    max_sets
):
    rows = []
    pairs = []

    for i, row in enumerate(records):
        assert entries[i]["case_id"] == cases[i]["case_id"]

        # Scores are from the existing E7-N model.
        base = (
            row["edge"]
            + 0.6 * row["count"]
            + row["bonus"]
        )

        ranked = list(
            np.argsort(-base)[:max_sets]
        )

        empty = next(
            (
                j for j, subset
                in enumerate(row["sets"])
                if not subset
            ),
            None,
        )

        if empty is not None and empty not in ranked:
            ranked.append(empty)

        for candidate_id in ranked:
            subset = row["sets"][candidate_id]

            source_texts = [
                entries[i]["texts"][j]
                for j in subset
            ]

            evidence = (
                " ".join(source_texts)
                if source_texts
                else "No evidence is provided."
            )

            pairs.append((
                evidence,
                cases[i]["target_text"],
            ))

            rows.append({
                "case_index": i,
                "case_id": cases[i]["case_id"],
                "candidate_id": candidate_id,
                "baseline_score": float(
                    base[candidate_id]
                ),
                "size": len(subset),
                "subset": subset,
            })

    return rows, pairs


def evaluate_selected(frame, records, data, cases, weight):
    selections = np.zeros(
        data["mask"].shape,
        dtype=bool,
    )

    for i, group in frame.groupby("case_index"):
        score = (
            group["baseline_score"]
            + weight
            * np.log(
                group["nli_entailment"]
                .to_numpy() + 1e-6
            )
        )

        best_index = int(
            np.argmax(score)
        )

        subset = group.iloc[
            best_index
        ]["subset"]

        selections[i, list(subset)] = True

    stats, detail = E.evaluate(
        selections, data, cases
    )

    return stats, detail


def gold_negative_diagnostic(
    entries, cases, features, tokenizer, model, eid
):
    rows = []
    pairs = []

    for i, case in enumerate(cases):
        entry = entries[i]
        source_ids = entry["ids"]
        gold = set(case["global_gold"])

        if len(gold) < 2:
            continue

        selected = {
            j for j, sid in enumerate(source_ids)
            if sid in gold
        }

        if len(selected) != len(gold):
            continue

        outsiders = [
            j for j in range(len(source_ids))
            if j not in selected
        ]

        chosen = sorted(selected)
        candidate_sets = {
            "gold": chosen,
            "remove": chosen[:-1],
        }

        if outsiders:
            candidate_sets["add"] = sorted(
                selected | {outsiders[0]}
            )
            candidate_sets["replace"] = sorted(
                (selected - {chosen[-1]})
                | {outsiders[0]}
            )

        for variant, subset in candidate_sets.items():
            evidence = (
                " ".join(
                    entry["texts"][j]
                    for j in subset
                )
                if subset
                else "No evidence is provided."
            )

            pairs.append((
                evidence,
                case["target_text"],
            ))

            rows.append({
                "case_id": case["case_id"],
                "document_id": str(case["document_id"]),
                "variant": variant,
                "gold_count": len(gold),
                "set_size": len(subset),
            })

    if not pairs:
        log("[P] No fully covered multi-parent cases")
        return

    scores, truncated = score_pairs(
        tokenizer, model, eid, pairs
    )

    df = pd.DataFrame(rows)
    df["nli_entailment"] = scores
    df["truncated"] = truncated

    df.to_csv(
        R / "trove_e7p_gold_negative_nli.csv",
        index=False,
    )

    wide = df.pivot(
        index="case_id",
        columns="variant",
        values="nli_entailment",
    )

    summary = []

    for variant in ["remove", "add", "replace"]:
        if variant not in wide:
            continue

        paired = wide[
            ["gold", variant]
        ].dropna()

        summary.append({
            "negative_type": variant,
            "cases": len(paired),
            "gold_beats_negative": float(
                (
                    paired["gold"]
                    > paired[variant]
                ).mean()
            ),
            "mean_gold_minus_negative": float(
                (
                    paired["gold"]
                    - paired[variant]
                ).mean()
            ),
        })

    pd.DataFrame(summary).to_csv(
        R / "trove_e7p_nli_diagnostic_summary.csv",
        index=False,
    )

    log("\n========== E7-P GOLD VS NEGATIVE NLI ==========")
    log(pd.DataFrame(summary).to_string(index=False))
    log(
        "[P] Fraction truncated:",
        round(float(truncated.mean()), 4)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed",
        type=int,
        default=11,
    )
    parser.add_argument(
        "--max-sets",
        type=int,
        default=12,
    )
    args = parser.parse_args()

    groups, features = E.load_data()

    entries = G.shortlist(groups)

    # Recheck that reconstructed candidates align.
    for split in ("val", "test"):
        for i, case in enumerate(groups[split]):
            expected = np.array([
                float(sid in case["global_gold"])
                for sid in entries[split][i]["ids"]
            ])

            if not np.array_equal(
                expected,
                features[split]["y"][i, :len(expected)]
            ):
                raise RuntimeError(
                    "Candidate-to-text alignment mismatch"
                )

    ckpt_path = (
        R
        / f"trove_e7n_hard_negative_set_seed{args.seed}.pt"
    )

    ckpt = torch.load(
        ckpt_path, map_location="cpu", weights_only=True
    )

    network = E.SetReasoner(
        features["train"]["s"].shape[-1]
    )
    network.load_state_dict(ckpt["state_dict"])
    network.eval()

    tokenizer, nli, eid = load_nli()

    all_frames = {}

    for split in ("val", "test"):
        log("[P] Precomputing source sets:", split)

        records = E.precompute_sets(
            network, features[split]
        )

        rows, pairs = build_candidate_sets(
            records,
            entries[split],
            groups[split],
            args.max_sets,
        )

        scores, truncation = score_pairs(
            tokenizer, nli, eid, pairs
        )

        frame = pd.DataFrame(rows)
        frame["nli_entailment"] = scores
        frame["truncated"] = truncation

        all_frames[split] = frame

        frame.drop(
            columns=["subset"]
        ).to_csv(
            R / f"trove_e7p_{split}_candidate_nli.csv",
            index=False
        )

        log(
            f"[P] {split}: truncation rate "
            f"{truncation.mean():.4f}"
        )

    best = None

    # Lambda is selected on validation ONLY.
    for weight in [
        0.0, 0.5, 1.0, 2.0, 4.0, 8.0
    ]:
        stat, _ = evaluate_selected(
            all_frames["val"],
            None,
            features["val"],
            groups["val"],
            weight,
        )

        objective = (
            stat["nonempty_exact"],
            stat["edge_f1"],
            -weight,
        )

        if best is None or objective > best[0]:
            best = (
                objective,
                weight,
                stat,
            )

    log(
        "[P] Validation-selected NLI weight:",
        best[1]
    )

    output = []

    for weight in [0.0, best[1]]:
        stat, detail = evaluate_selected(
            all_frames["test"],
            None,
            features["test"],
            groups["test"],
            weight,
        )

        output.append({
            "seed": args.seed,
            "nli_weight": weight,
            **stat,
        })

    report = pd.DataFrame(output)
    report.to_csv(
        R / "trove_e7p_reranking_summary.csv",
        index=False
    )

    log("\n========== E7-P NLI RERANKING ==========")
    log(report.to_string(index=False))

    gold_negative_diagnostic(
        entries["test"],
        groups["test"],
        features["test"],
        tokenizer,
        nli,
        eid,
    )

    log("\n[DONE] E7-P completed")


if __name__ == "__main__":
    main()
