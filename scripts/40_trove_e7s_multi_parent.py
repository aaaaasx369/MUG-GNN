#!/usr/bin/env python3
"""
E7-S: multi-parent weighted hard-negative source-set learning.
Requires existing E7-N and E7-M outputs.
Does not alter previous checkpoints.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SEEDS = (11, 22, 33, 44, 55)

torch.set_num_threads(min(4, os.cpu_count() or 1))


def log(*x):
    print(*x, flush=True)


def load_e7n():
    file = ROOT / "scripts/35_trove_hard_negative_sets.py"
    spec = importlib.util.spec_from_file_location(
        "e7n_for_e7s", file
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E = load_e7n()


def bucket(n):
    return str(n) if n < 6 else "6+"


def load():
    # Reuse the audited E7-N loader.
    groups, features = E.load_data()

    for split in ("train", "val", "test"):
        gold = np.array([
            len(case["global_gold"])
            for case in groups[split]
        ])

        assert np.all(
            features[split]["y"].sum(axis=1) <= gold
        )

        assert features[split]["mask"].shape[1] == E.POOL

    return groups, features


def case_negatives(y, mask, source, target):
    """
    Static hard negatives from TRAIN labels.
    No validation/test gold is used for training.
    """

    valid = np.flatnonzero(mask)
    positive = set(np.flatnonzero(y > 0.5))

    negative = [
        i for i in valid
        if i not in positive
    ]

    similarities = source @ target

    pos_order = sorted(
        positive,
        key=lambda j: (float(similarities[j]), j)
    )

    neg_order = sorted(
        negative,
        key=lambda j: (-float(similarities[j]), j)
    )

    candidates = []

    # Missing required evidence.
    for j in pos_order[:2]:
        candidates.append((
            "remove",
            tuple(sorted(positive - {j}))
        ))

    # Additional false evidence.
    for j in neg_order[:2]:
        candidates.append((
            "add",
            tuple(sorted(positive | {j}))
        ))

    # Replace a true source with a plausible false source.
    for j in pos_order[:2]:
        for k in neg_order[:2]:
            candidates.append((
                "replace",
                tuple(sorted(
                    (positive - {j}) | {k}
                ))
            ))

    # Explicit same-cardinality corruption.
    for j in pos_order[:2]:
        for k in neg_order[:2]:
            candidates.append((
                "same_card",
                tuple(sorted(
                    (positive - {j}) | {k}
                ))
            ))

    if len(pos_order) >= 2 and len(neg_order) >= 2:
        candidates.append((
            "same_card",
            tuple(sorted(
                (positive - set(pos_order[:2]))
                | set(neg_order[:2])
            ))
        ))

    gold = tuple(sorted(positive))

    # Deduplicate within each negative type.
    # Replace and same_card can share a candidate set.
    seen = set()
    output = []

    for typ, indices in candidates:
        key = (typ, indices)

        if indices == gold:
            continue

        if key not in seen:
            seen.add(key)
            output.append((typ, indices))

    return gold, output


def generate_bank(groups, features):
    data = features["train"]
    items = []

    for i, case in enumerate(groups["train"]):
        gold_count = len(case["global_gold"])
        reachable = int(data["y"][i].sum())

        # Set-level supervision requires all gold parents
        # to be represented in the candidate pool.
        if reachable != gold_count or gold_count > 8:
            items.append(None)
            continue

        items.append(
            case_negatives(
                data["y"][i],
                data["mask"][i],
                data["s"][i],
                data["t"][i],
            )
        )

    log(
        "[BANK] Fully-observed training cases:",
        sum(item is not None for item in items)
    )

    log(
        "[BANK] Hard negative pairs:",
        sum(len(item[1]) for item in items if item)
    )

    return items


def teacher_prefs(groups, features, bank):
    """
    Frozen NLI teacher for TRAIN only.

    NLI determines a relative semantic-support weight,
    not historical provenance ground truth.
    """

    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
    )
    import transformers

    model_id = "cross-encoder/nli-MiniLM2-L6-H768"

    digest = hashlib.sha256()

    for path in [
        ROOT / "data/processed/trove_multi_en_aligned.json",
        R / "trove_e7m_leakage_connected_split.json",
    ]:
        with path.open("rb") as stream:
            for part in iter(
                lambda: stream.read(1024 * 1024),
                b""
            ):
                digest.update(part)

    digest.update(model_id.encode())
    digest.update(transformers.__version__.encode())
    digest.update(b"E7S_NLI_V2")

    for item in bank:
        digest.update(repr(item).encode())

    cache = R / (
        "trove_e7s_nli_teacher_"
        + digest.hexdigest()[:18]
        + ".json"
    )

    if cache.exists():
        result = json.loads(
            cache.read_text(encoding="utf-8")
        )
        log("[NLI] Reused cache:", cache.name)
        return result

    # Reconstruct and verify candidate source texts.
    path = ROOT / "scripts/31_trove_graph_ablation.py"

    spec = importlib.util.spec_from_file_location(
        "e7g_for_e7s", path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    entries = module.shortlist(groups)

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(model_id)
        .eval()
    )

    label_map = {
        str(value).lower(): int(index)
        for index, value
        in model.config.id2label.items()
    }

    if "entailment" not in label_map:
        raise RuntimeError(
            "Cannot identify entailment label: "
            + str(model.config.id2label)
        )

    entail_id = label_map["entailment"]

    pairs = []
    positions = []
    values = {}

    for i, item in enumerate(bank):
        if item is None or not item[1]:
            continue

        case = groups["train"][i]
        entry = entries["train"][i]

        if entry["case_id"] != case["case_id"]:
            raise RuntimeError("Case ordering mismatch")

        expected = np.array([
            float(source_id in case["global_gold"])
            for source_id in entry["ids"]
        ])

        observed = features["train"]["y"][
            i, :len(expected)
        ]

        if not np.array_equal(expected, observed):
            raise RuntimeError(
                "NLI source text / feature label mismatch"
            )

        gold, negatives = item

        sets = [gold] + [
            indices for _, indices in negatives
        ]

        values[str(i)] = [None] * len(sets)

        for j, subset in enumerate(sets):
            evidence = " ".join(
                entry["texts"][k]
                for k in subset
            )

            if not evidence:
                evidence = "No evidence is provided."

            pairs.append((
                evidence,
                case["target_text"]
            ))

            positions.append((i, j))

    truncated = 0

    for start in range(0, len(pairs), 24):
        batch = pairs[start:start + 24]

        lengths = [
            len(tokenizer(
                a, b,
                truncation=False
            )["input_ids"])
            for a, b in batch
        ]

        truncated += sum(n > 256 for n in lengths)

        inputs = tokenizer(
            [x[0] for x in batch],
            [x[1] for x in batch],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )

        with torch.no_grad():
            scores = (
                model(**inputs)
                .logits
                .softmax(dim=-1)[:, entail_id]
                .cpu()
                .numpy()
            )

        for j, score in enumerate(scores):
            case_i, set_i = positions[start + j]
            values[str(case_i)][set_i] = float(score)

        if start % 2400 == 0:
            log(
                "[NLI]",
                start,
                "/",
                len(pairs)
            )

    result = {
        "values": values,
        "pair_count": len(pairs),
        "truncated_fraction": (
            truncated / max(1, len(pairs))
        ),
        "model_id": model_id,
    }

    cache.write_text(
        json.dumps(result),
        encoding="utf-8"
    )

    log(
        "[NLI] Truncated fraction:",
        result["truncated_fraction"]
    )

    return result


def train_model(
    variant, seed, groups, features, bank, teacher=None
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train = features["train"]
    val = features["val"]

    model = E.SetReasoner(
        train["s"].shape[-1]
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.001,
    )

    positives = float(train["y"].sum())
    negatives = float(train["mask"].sum()) - positives

    pos_weight = min(
        20.0,
        max(
            1.0,
            negatives / max(positives, 1.0)
        )
    )

    bce = torch.nn.BCEWithLogitsLoss(
        reduction="none",
        pos_weight=torch.tensor(pos_weight),
    )

    gold_counts = np.asarray([
        len(case["global_gold"])
        for case in groups["train"]
    ])

    best_ap = -1.0
    best_state = None
    best_epoch = 0
    bad_epochs = 0

    rng = np.random.default_rng(seed)

    for epoch in range(1, 19):
        model.train()

        order = rng.permutation(
            len(gold_counts)
        )

        losses = []

        for start in range(0, len(order), 32):
            indices = order[start:start + 32]

            source, target, lex, mask, labels = (
                E.batch_tensors(train, indices)
            )

            edge, count, hidden = model(
                source, target, lex, mask
            )

            edge_loss = (
                (bce(edge, labels) * mask)
                .sum(dim=1)
                / mask.sum(dim=1).clamp(min=1)
            )

            reachable = (
                labels.sum(dim=1)
                .long()
                .clamp(max=E.MAX_COUNT)
            )

            count_loss = F.cross_entropy(
                count,
                reachable,
                reduction="none",
            )

            if variant == "edge_baseline":
                weights = torch.ones(len(indices))
            else:
                weights = torch.tensor([
                    2.5 if gold_counts[i] >= 2 else 1.0
                    for i in indices
                ])

            loss = (
                ((edge_loss + 0.4 * count_loss) * weights)
                .sum()
                / weights.sum()
            )

            if variant != "edge_baseline":
                ranking_losses = []
                ranking_weights = []

                for b, original_i in enumerate(indices):
                    item = bank[original_i]

                    if item is None:
                        continue

                    gold, negatives_for_case = item

                    if variant == "same_card":
                        selected = [
                            (j, typ, subset)
                            for j, (typ, subset)
                            in enumerate(negatives_for_case)
                            if typ == "same_card"
                        ]
                    else:
                        selected = [
                            (j, typ, subset)
                            for j, (typ, subset)
                            in enumerate(negatives_for_case)
                        ]

                    if not selected:
                        continue

                    sets = [gold] + [
                        subset
                        for _, _, subset in selected
                    ]

                    masks = E.make_masks(sets)

                    a, c, bonus = model.set_components(
                        source[b],
                        hidden[b],
                        edge[b],
                        count[b],
                        mask[b],
                        masks,
                    )

                    joint = a + 0.6 * c + bonus

                    terms = F.softplus(
                        0.5 + joint[1:] - joint[0]
                    )

                    if variant == "nli_guided":
                        if teacher is None:
                            raise RuntimeError(
                                "NLI teacher cache missing"
                            )

                        nli_scores = teacher[
                            "values"
                        ].get(str(original_i))

                        if nli_scores is None:
                            continue

                        gold_support = nli_scores[0]

                        semantic_weights = [
                            1.0 + 2.0 * max(
                                0.0,
                                gold_support
                                - nli_scores[j + 1]
                            )
                            for j, _, _ in selected
                        ]

                        semantic_weights = torch.tensor(
                            semantic_weights,
                            dtype=torch.float32,
                        )

                        terms = (
                            terms * semantic_weights
                            / semantic_weights.mean()
                            .clamp(min=1)
                        )

                    ranking_losses.append(
                        terms.mean()
                    )

                    ranking_weights.append(
                        2.5 if gold_counts[original_i] >= 2
                        else 1.0
                    )

                if ranking_losses:
                    rank_weights = torch.tensor(
                        ranking_weights
                    )

                    loss = loss + 0.3 * (
                        (
                            torch.stack(ranking_losses)
                            * rank_weights
                        ).sum()
                        / rank_weights.sum()
                    )

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            optimizer.step()

            losses.append(float(loss.item()))

        val_logits, _ = E.infer_logits(
            model, val
        )

        valid = val["mask"]

        val_probability = (
            1.0 / (
                1.0 + np.exp(
                    -np.clip(
                        val_logits[valid],
                        -30,
                        30,
                    )
                )
            )
        )

        val_ap = float(
            average_precision_score(
                val["y"][valid],
                val_probability,
            )
        )

        log(
            "[TRAIN]",
            variant,
            "seed=", seed,
            "epoch=", epoch,
            "loss=", round(np.mean(losses), 4),
            "valAP=", round(val_ap, 4),
        )

        if val_ap > best_ap + 1e-5:
            best_ap = val_ap
            best_state = copy.deepcopy(
                model.state_dict()
            )
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1

            if bad_epochs >= 4:
                break

    model.load_state_dict(best_state)
    model.eval()

    torch.save(
        {
            "variant": variant,
            "seed": seed,
            "val_ap": best_ap,
            "epoch": best_epoch,
            "state_dict": best_state,
        },
        R / f"trove_e7s_{variant}_seed{seed}.pt"
    )

    return model, best_ap


def detailed_metrics(prediction, data, cases):
    gold = np.asarray([
        len(c["global_gold"])
        for c in cases
    ])

    y = data["y"].astype(bool)
    mask = data["mask"]

    prediction = prediction & mask

    tp = np.sum(prediction & y, axis=1)
    fp = np.sum(prediction & ~y, axis=1)
    fn = gold - tp

    exact = (fp == 0) & (fn == 0)

    reachable = y.sum(axis=1)
    covered = reachable == gold

    rows = []

    for i, case in enumerate(cases):
        relations = set(
            case["global_gold"].values()
        )

        rows.append({
            "case_id": case["case_id"],
            "document_id": str(case["document_id"]),
            "gold_count": int(gold[i]),
            "gold_bucket": bucket(int(gold[i])),
            "covered": int(covered[i]),
            "has_inference": int(
                "Inference" in relations
            ),
            "pred_count": int(prediction[i].sum()),
            "tp": int(tp[i]),
            "fp": int(fp[i]),
            "fn": int(fn[i]),
            "exact": int(exact[i]),
        })

    detail = pd.DataFrame(rows)

    nonempty = gold > 0
    multi = gold >= 2
    covered_multi = multi & covered

    inference = np.asarray([
        row["has_inference"] == 1
        for row in rows
    ])

    covered_inference = inference & covered

    def mean_selected(values, selection):
        return (
            float(values[selection].mean())
            if selection.any()
            else float("nan")
        )

    stats = {
        "edge_f1": float(
            2 * tp.sum()
            / max(
                1,
                2 * tp.sum() + fp.sum() + fn.sum()
            )
        ),
        "all_exact": float(exact.mean()),
        "nonempty_exact": mean_selected(
            exact, nonempty
        ),
        "multi_exact": mean_selected(
            exact, multi
        ),
        "covered_multi_exact": mean_selected(
            exact, covered_multi
        ),
        "inference_exact": mean_selected(
            exact, inference
        ),
        "covered_inference_exact": mean_selected(
            exact, covered_inference
        ),
        "mean_pred_count": float(
            prediction.sum(axis=1).mean()
        ),
        "gold_ge2_pred_le1": mean_selected(
            prediction.sum(axis=1) <= 1,
            multi,
        ),
    }

    return stats, detail


def tune(model, groups, features):
    """
    Validation-only selection.
    Primary: fully-covered multi-parent exact.
    """

    records = E.precompute_sets(
        model,
        features["val"],
    )

    options = []

    for beta in [0.0, 0.5, 1.0, 2.0]:
        for gamma in [0.0, 0.5, 1.0, 2.0]:
            for cap in [5, 8]:
                prediction = E.select_records(
                    records,
                    beta,
                    gamma,
                    cap,
                )

                stats, _ = detailed_metrics(
                    prediction,
                    features["val"],
                    groups["val"],
                )

                objective = (
                    stats["covered_multi_exact"],
                    stats["multi_exact"],
                    stats["edge_f1"],
                    -cap,
                    -gamma,
                )

                options.append((
                    objective,
                    {
                        "beta": beta,
                        "gamma": gamma,
                        "cap": cap,
                    },
                    stats,
                ))

    best = max(
        options,
        key=lambda item: item[0]
    )

    return best[1], best[2]


def bootstrap(rows):
    """
    Paired document-cluster bootstrap.
    Exploratory inference only.
    """

    frame = pd.DataFrame(rows)

    variants = [
        "edge_baseline",
        "weighted_mixed",
        "same_card",
        "nli_guided",
    ]

    variants = [
        name for name in variants
        if name in frame["variant"].unique()
    ]

    docs = sorted(
        frame["document_id"].unique()
    )

    doc_index = {
        doc: i
        for i, doc in enumerate(docs)
    }

    conditions = {
        "all": lambda row: True,
        "multi": lambda row: row.gold_count >= 2,
        "covered_multi": lambda row: (
            row.gold_count >= 2
            and row.covered == 1
        ),
        "inference": lambda row: (
            row.has_inference == 1
        ),
    }

    matrices = {}

    for variant in variants:
        sub = frame[
            frame["variant"] == variant
        ]

        for metric, condition in conditions.items():
            arr = np.zeros(
                (len(SEEDS), len(docs), 2),
                dtype=np.float64,
            )

            for row in sub.itertuples(index=False):
                if not condition(row):
                    continue

                a = SEEDS.index(int(row.seed))
                b = doc_index[row.document_id]

                arr[a, b, 0] += row.exact
                arr[a, b, 1] += 1

            matrices[(variant, metric)] = arr

    rng = np.random.default_rng(20261109)

    draws = np.vstack([
        np.arange(len(docs)),
        rng.integers(
            0,
            len(docs),
            size=(1500, len(docs)),
        ),
    ])

    output = []

    for variant in variants:
        if variant == "edge_baseline":
            continue

        for metric in conditions:
            a = matrices[(variant, metric)]
            b = matrices[("edge_baseline", metric)]

            a_sum = a[:, draws].sum(axis=2)
            b_sum = b[:, draws].sum(axis=2)

            a_rate = np.divide(
                a_sum[:, :, 0],
                a_sum[:, :, 1],
                out=np.full_like(
                    a_sum[:, :, 0],
                    np.nan
                ),
                where=a_sum[:, :, 1] > 0,
            )

            b_rate = np.divide(
                b_sum[:, :, 0],
                b_sum[:, :, 1],
                out=np.full_like(
                    b_sum[:, :, 0],
                    np.nan
                ),
                where=b_sum[:, :, 1] > 0,
            )

            differences = np.nanmean(
                a_rate - b_rate,
                axis=0,
            )

            low, high = np.nanquantile(
                differences[1:],
                [0.025, 0.975],
            )

            output.append({
                "variant": variant,
                "metric": metric,
                "delta": float(differences[0]),
                "ci95_low": float(low),
                "ci95_high": float(high),
                "documents": len(docs),
                "bootstrap_reps": 1500,
            })

    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--nli",
        action="store_true",
        help="Enable NLI-guided training",
    )

    parser.add_argument(
        "--exploratory-test",
        action="store_true",
        help=(
            "Evaluate on repeatedly examined E7-M test. "
            "Never treat as independent confirmation."
        ),
    )

    args = parser.parse_args()

    groups, features = load()
    bank = generate_bank(groups, features)

    teacher = (
        teacher_prefs(groups, features, bank)
        if args.nli else None
    )

    variants = [
        "edge_baseline",
        "weighted_mixed",
        "same_card",
    ]

    if args.nli:
        variants.append("nli_guided")

    split = (
        "test"
        if args.exploratory_test
        else "val"
    )

    log(
        "[EVALUATION]",
        split,
        "EXPLORATORY, NOT INDEPENDENT CONFIRMATION"
    )

    summaries = []
    all_rows = []
    configs = []

    for variant in variants:
        for seed in SEEDS:
            model, val_ap = train_model(
                variant,
                seed,
                groups,
                features,
                bank,
                teacher,
            )

            config, val_stats = tune(
                model,
                groups,
                features,
            )

            records = E.precompute_sets(
                model,
                features[split],
            )

            prediction = E.select_records(
                records,
                config["beta"],
                config["gamma"],
                config["cap"],
            )

            stats, details = detailed_metrics(
                prediction,
                features[split],
                groups[split],
            )

            details["variant"] = variant
            details["seed"] = seed

            all_rows.extend(
                details.to_dict("records")
            )

            summaries.append({
                "variant": variant,
                "seed": seed,
                "val_ap": val_ap,
                "evaluation_split": split,
                **stats,
            })

            configs.append({
                "variant": variant,
                "seed": seed,
                **config,
                "val_covered_multi_exact": (
                    val_stats["covered_multi_exact"]
                ),
                "val_multi_exact": (
                    val_stats["multi_exact"]
                ),
            })

            pd.DataFrame(summaries).to_csv(
                R / f"trove_e7s_{split}_seed_results.csv",
                index=False,
            )

            pd.DataFrame(all_rows).to_csv(
                R / f"trove_e7s_{split}_case_results.csv",
                index=False,
            )

            pd.DataFrame(configs).to_csv(
                R / "trove_e7s_val_configs.csv",
                index=False,
            )

            log(
                "[RESULT]",
                variant,
                "seed=", seed,
                "covered_multi=", round(
                    stats["covered_multi_exact"], 4
                ),
                "multi=", round(
                    stats["multi_exact"], 4
                ),
                "F1=", round(
                    stats["edge_f1"], 4
                ),
            )

            del model

    report = (
        pd.DataFrame(summaries)
        .groupby("variant", as_index=False)
        .agg({
            key: "mean"
            for key in [
                "val_ap",
                "edge_f1",
                "all_exact",
                "nonempty_exact",
                "multi_exact",
                "covered_multi_exact",
                "inference_exact",
                "covered_inference_exact",
                "mean_pred_count",
                "gold_ge2_pred_le1",
            ]
        })
    )

    report.to_csv(
        R / f"trove_e7s_{split}_summary.csv",
        index=False,
    )

    detail = pd.DataFrame(all_rows)

    confusion = (
        detail.groupby([
            "variant",
            "gold_bucket",
            "pred_count",
        ], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )

    confusion.to_csv(
        R / f"trove_e7s_{split}_cardinality_confusion.csv",
        index=False,
    )

    if args.exploratory_test:
        ci = bootstrap(all_rows)

        ci.to_csv(
            R / "trove_e7s_exploratory_cluster_ci.csv",
            index=False,
        )

        log(
            "[CAUTION] Bootstrap CIs are exploratory. "
            "This test set has been examined repeatedly."
        )

        log(ci.to_string(index=False))

    log("\n========== E7-S SUMMARY ==========")
    log(report.to_string(index=False))
    log("\n[DONE] E7-S completed successfully")


if __name__ == "__main__":
    main()
