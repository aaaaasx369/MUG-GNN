#!/usr/bin/env python3
"""
E7-J/K/L/M
J: Candidate cardinality and coverage ceiling
K: Cardinality-aware source selection
L: Set attention + NLI + set-loss ablations
M: Leakage-connected split, refitting and retraining
"""

import argparse
import collections
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score

P = Path(__file__).resolve().parents[1]
R = P / "results"
DATA = P / "data/processed/trove_multi_en_aligned.json"
SPLIT = R / "trove_group_split.json"
CACHE = R / "trove_e7g_features.npz"

SEEDS = [11, 22, 33, 44, 55]
K = 30
DEVICE = "cpu"

torch.set_num_threads(min(4, os.cpu_count() or 1))


def say(*args):
    print(*args, flush=True)


def norm(text):
    return " ".join(str(text).casefold().split())


def load():
    cases = json.loads(DATA.read_text(encoding="utf-8"))
    spec = json.loads(SPLIT.read_text(encoding="utf-8"))
    by_id = {c["case_id"]: c for c in cases}

    groups = {}
    for split in ("train", "val", "test"):
        ids = set(spec[split]["case_ids"])
        groups[split] = [
            by_id[c["case_id"]]
            for c in cases
            if c["case_id"] in ids
        ]

    with np.load(CACHE, allow_pickle=False) as saved:
        features = {}
        for split in groups:
            features[split] = {
                key: saved[f"{split}_{key}"].copy()
                for key in (
                    "s", "t", "lex",
                    "adj", "y", "mask"
                )
            }

    for split in groups:
        assert len(groups[split]) == len(
            features[split]["y"]
        )

        for i, case in enumerate(groups[split]):
            assert int(
                features[split]["y"][i].sum()
            ) <= len(case["global_gold"])

        say(
            "[LOAD]",
            split,
            "cases=", len(groups[split]),
            "gold=", sum(
                len(c["global_gold"])
                for c in groups[split]
            )
        )

    return groups, features


def metrics(prediction, y, mask, gold_count):
    prediction = np.asarray(prediction, bool) & mask

    tp = np.sum(
        prediction & (y > 0),
        axis=1
    )
    fp = np.sum(
        prediction & (y == 0),
        axis=1
    )
    fn = gold_count - tp

    assert np.all(fn >= 0)

    TP = int(tp.sum())
    FP = int(fp.sum())
    FN = int(fn.sum())

    exact = (fp + fn) == 0
    nonempty = gold_count > 0

    result = {
        "edge_f1": float(
            2 * TP / max(1, 2 * TP + FP + FN)
        ),
        "precision": float(
            TP / max(1, TP + FP)
        ),
        "recall": float(
            TP / max(1, TP + FN)
        ),
        "set_exact": float(exact.mean()),
        "nonempty_exact": (
            float(exact[nonempty].mean())
            if nonempty.any() else 0.0
        ),
        "tp": TP,
        "fp": FP,
        "fn": FN,
    }

    return result, exact


def choose(scores, mask, counts):
    output = np.zeros(mask.shape, dtype=bool)

    for i in range(len(mask)):
        indices = np.where(mask[i])[0]

        indices = sorted(
            indices,
            key=lambda j: (
                -float(scores[i, j]),
                j
            )
        )

        count = int(
            max(0, min(counts[i], len(indices)))
        )

        output[i, indices[:count]] = True

    return output


def threshold(scores, mask, value, cap):
    output = np.zeros(mask.shape, dtype=bool)

    for i in range(len(scores)):
        indices = np.where(
            mask[i] & (scores[i] >= value)
        )[0]

        indices = sorted(
            indices,
            key=lambda j: (
                -float(scores[i, j]),
                j
            )
        )[:cap]

        output[i, indices] = True

    return output


# ============================================================
# E7-J: CANDIDATE COVERAGE CEILING
# ============================================================

def stage_j(groups, features):
    rows = []

    for split, cases in groups.items():
        y = features[split]["y"]
        mask = features[split]["mask"]

        for i, case in enumerate(cases):
            gold = len(case["global_gold"])
            reachable = int(y[i].sum())
            candidates = int(mask[i].sum())

            rows.append({
                "split": split,
                "case_id": case["case_id"],
                "document_id": str(
                    case["document_id"]
                ),
                "gold": gold,
                "reachable": reachable,
                "candidates": candidates,
                "full_coverage": int(
                    reachable == gold
                ),
                "maximum_exact_with_cap5": int(
                    reachable == gold and gold <= 5
                ),
                "bucket": (
                    str(gold) if gold <= 5 else "6+"
                ),
            })

    df = pd.DataFrame(rows)

    df.to_csv(
        R / "trove_e7j_cases.csv",
        index=False
    )

    summary = (
        df.groupby(
            ["split", "bucket"],
            as_index=False
        )
        .agg(
            cases=("case_id", "count"),
            full_coverage_rate=(
                "full_coverage", "mean"
            ),
            cap5_exact_ceiling=(
                "maximum_exact_with_cap5", "mean"
            ),
            avg_reachable=("reachable", "mean"),
        )
    )

    summary.to_csv(
        R / "trove_e7j_ceiling.csv",
        index=False
    )

    say("\n========== E7-J CEILING ==========")
    say(summary.to_string(index=False))


# ============================================================
# SHARED MODEL
# ============================================================

class Model(nn.Module):
    def __init__(
        self,
        dim,
        kind,
        use_nli=False,
    ):
        super().__init__()

        self.kind = kind
        self.use_nli = use_nli

        input_dim = (
            4 * dim + 2 + (3 if use_nli else 0)
        )

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        if kind == "set":
            self.attention = nn.MultiheadAttention(
                embed_dim=128,
                num_heads=4,
                batch_first=True,
            )
            self.layer_norm = nn.LayerNorm(128)

        self.edge_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        self.cardinality_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, K + 1),
        )

    def forward(
        self,
        source,
        target,
        lex,
        mask,
        nli=None,
    ):
        target = target[:, None, :].expand_as(
            source
        )

        features = [
            source,
            target,
            torch.abs(source - target),
            source * target,
            lex,
        ]

        if self.use_nli:
            if nli is None:
                raise RuntimeError(
                    "NLI features are required"
                )
            features.append(nli)

        h = self.encoder(
            torch.cat(features, dim=-1)
        )

        h = h * mask.unsqueeze(-1)

        if self.kind == "set":
            attended, _ = self.attention(
                h, h, h,
                key_padding_mask=~mask,
                need_weights=False,
            )

            h = self.layer_norm(
                h + attended
            )

            h = h * mask.unsqueeze(-1)

        edge_logits = (
            self.edge_head(h).squeeze(-1)
        )

        pooled = (
            h.sum(dim=1)
            / mask.sum(
                dim=1,
                keepdim=True
            ).clamp(min=1)
        )

        count_logits = self.cardinality_head(
            pooled
        )

        return edge_logits, count_logits


def get_batch(data, indices, nli=None):
    args = [
        torch.as_tensor(
            data[key][indices],
            dtype=torch.float32,
        )
        for key in ("s", "t", "lex")
    ]

    mask = torch.as_tensor(
        data["mask"][indices],
        dtype=torch.bool,
    )

    labels = torch.as_tensor(
        data["y"][indices],
        dtype=torch.float32,
    )

    nli_tensor = (
        None if nli is None
        else torch.as_tensor(
            nli[indices],
            dtype=torch.float32,
        )
    )

    return args, mask, labels, nli_tensor


@torch.no_grad()
def infer(model, data, nli=None):
    model.eval()

    edge_scores = []
    count_scores = []

    for start in range(
        0, len(data["y"]), 32
    ):
        indices = np.arange(
            start,
            min(start + 32, len(data["y"]))
        )

        args, mask, _, nli_tensor = get_batch(
            data, indices, nli
        )

        edges, counts = model(
            *args,
            mask,
            nli_tensor,
        )

        edge_scores.append(
            torch.sigmoid(edges).cpu().numpy()
        )

        count_scores.append(
            torch.softmax(
                counts, dim=-1
            ).cpu().numpy()
        )

    return (
        np.concatenate(edge_scores),
        np.concatenate(count_scores),
    )


# ============================================================
# NLI FEATURES
# ============================================================

def load_nli(groups, enabled):
    if not enabled:
        return {
            split: None
            for split in groups
        }

    path = R / "trove_e7l_nli_features.npz"

    if not path.exists():
        raise RuntimeError(
            "NLI cache missing. "
            "Run --stage nli first."
        )

    with np.load(
        path,
        allow_pickle=False
    ) as saved:
        arrays = {
            split: saved[split].copy()
            for split in groups
        }

    for split in groups:
        if arrays[split].shape != (
            len(groups[split]), K, 3
        ):
            raise RuntimeError(
                "NLI cache shape mismatch: "
                + split
            )

    say("[NLI] Loaded cached features")
    return arrays


def build_nli(groups):
    import importlib.util

    path = (
        P / "scripts/31_trove_graph_ablation.py"
    )

    spec = importlib.util.spec_from_file_location(
        "e7g_source",
        path
    )

    module = importlib.util.module_from_spec(
        spec
    )
    spec.loader.exec_module(module)

    entries = module.shortlist(groups)

    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
    )

    model_name = (
        "cross-encoder/nli-MiniLM2-L6-H768"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(model_name)
        .to("cpu")
        .eval()
    )

    labels = {
        str(name).lower(): int(index)
        for index, name
        in model.config.id2label.items()
    }

    required = [
        "contradiction",
        "entailment",
        "neutral",
    ]

    if not all(
        label in labels
        for label in required
    ):
        raise RuntimeError(
            "Cannot safely map NLI labels: "
            + str(model.config.id2label)
        )

    output = {}

    for split, cases in groups.items():
        pairs = []
        positions = []

        for i, entry in enumerate(entries[split]):
            assert (
                entry["case_id"]
                == cases[i]["case_id"]
            )

            for j, source in enumerate(
                entry["texts"]
            ):
                pairs.append(
                    (source, entry["target"])
                )
                positions.append((i, j))

        values = np.zeros(
            (len(cases), K, 3),
            dtype=np.float32,
        )

        for start in range(
            0, len(pairs), 24
        ):
            chunk = pairs[start:start + 24]

            batch = tokenizer(
                [pair[0] for pair in chunk],
                [pair[1] for pair in chunk],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )

            with torch.no_grad():
                probabilities = (
                    model(**batch)
                    .logits
                    .softmax(dim=-1)
                    .numpy()
                )

            for j, row in enumerate(
                probabilities
            ):
                case_i, source_j = positions[
                    start + j
                ]

                values[
                    case_i, source_j
                ] = [
                    row[labels[label]]
                    for label in required
                ]

            if start % 2400 == 0:
                say(
                    "[NLI]",
                    split,
                    start,
                    "/",
                    len(pairs)
                )

        output[split] = values

    np.savez_compressed(
        R / "trove_e7l_nli_features.npz",
        **output,
    )

    say("[NLI] Cache saved")


# ============================================================
# TRAINING
# ============================================================

def train(
    model,
    train_data,
    val_data,
    seed,
    train_nli=None,
    val_nli=None,
    weight_count=1.0,
    weight_set=0.0,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    positives = float(
        train_data["y"].sum()
    )

    negatives = (
        float(train_data["mask"].sum())
        - positives
    )

    positive_weight = min(
        20.0,
        max(
            1.0,
            negatives / max(1.0, positives)
        )
    )

    bce = nn.BCEWithLogitsLoss(
        reduction="none",
        pos_weight=torch.tensor(
            positive_weight
        ),
    )

    ce = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.001,
    )

    best_ap = -1.0
    best_state = None
    bad_epochs = 0

    for epoch in range(1, 21):
        model.train()

        order = np.random.permutation(
            len(train_data["y"])
        )

        losses = []

        for start in range(
            0, len(order), 32
        ):
            indices = order[start:start + 32]

            args, mask, labels, nli_tensor = (
                get_batch(
                    train_data,
                    indices,
                    train_nli
                )
            )

            edge_logits, count_logits = model(
                *args,
                mask,
                nli_tensor,
            )

            edge_loss = (
                (bce(edge_logits, labels) * mask)
                .sum()
                / mask.sum().clamp(min=1)
            )

            count_labels = torch.clamp(
                labels.sum(dim=1).long(),
                max=K,
            )

            loss = (
                edge_loss
                + weight_count
                * ce(
                    count_logits,
                    count_labels
                )
            )

            if weight_set > 0:
                # Auxiliary differentiable gold-set
                # likelihood. It does not itself prove
                # joint semantic entailment.
                per_case = (
                    nn.functional
                    .binary_cross_entropy_with_logits(
                        edge_logits,
                        labels,
                        reduction="none",
                    )
                    * mask
                ).sum(dim=1)

                per_case = (
                    per_case
                    / mask.sum(
                        dim=1
                    ).clamp(min=1)
                )

                loss = (
                    loss
                    + weight_set
                    * per_case.mean()
                )

            optimizer.zero_grad()
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            optimizer.step()
            losses.append(loss.item())

        val_scores, _ = infer(
            model,
            val_data,
            val_nli,
        )

        valid = val_data["mask"]

        val_ap = average_precision_score(
            val_data["y"][valid],
            val_scores[valid],
        )

        say(
            f"[TRAIN] epoch={epoch:02d} "
            f"loss={np.mean(losses):.4f} "
            f"val_AP={val_ap:.4f}"
        )

        if val_ap > best_ap + 1e-5:
            best_ap = val_ap

            best_state = {
                key: value.clone()
                for key, value
                in model.state_dict().items()
            }

            bad_epochs = 0

        else:
            bad_epochs += 1

            if bad_epochs >= 4:
                break

    model.load_state_dict(best_state)

    return model, best_ap


# ============================================================
# VALIDATION-ONLY CARDINALITY SELECTION
# ============================================================

def optimize(
    scores,
    count_scores,
    val_data,
    val_cases,
    mode,
):
    mask = val_data["mask"]

    gold_counts = np.asarray([
        len(case["global_gold"])
        for case in val_cases
    ])

    labels = val_data["y"]

    best = None

    for threshold_value in [
        0.15, 0.25, 0.35, 0.45,
        0.55, 0.65, 0.75, 0.85,
    ]:
        for cap in [3, 5, 8, 12, 30]:

            weights = (
                [0.0, 0.5, 1.0]
                if mode == "count"
                else [0.0]
            )

            for count_weight in weights:
                if mode == "count":
                    expected = np.argmax(
                        count_scores,
                        axis=1,
                    )

                    predicted_counts = np.minimum(
                        expected,
                        cap,
                    )

                    predicted_counts = np.where(
                        scores.max(axis=1)
                        < threshold_value,
                        0,
                        predicted_counts,
                    )

                    if count_weight < 1.0:
                        threshold_counts = (
                            (scores >= threshold_value)
                            & mask
                        ).sum(axis=1)

                        predicted_counts = np.rint(
                            count_weight
                            * predicted_counts
                            + (1.0 - count_weight)
                            * np.minimum(
                                threshold_counts,
                                cap,
                            )
                        ).astype(int)

                    prediction = choose(
                        scores,
                        mask,
                        predicted_counts,
                    )

                else:
                    prediction = threshold(
                        scores,
                        mask,
                        threshold_value,
                        cap,
                    )

                result, _ = metrics(
                    prediction,
                    labels,
                    mask,
                    gold_counts,
                )

                objective = (
                    result["nonempty_exact"],
                    result["edge_f1"],
                    -cap,
                )

                if (
                    best is None
                    or objective > best[0]
                ):
                    best = (
                        objective,
                        {
                            "mode": mode,
                            "t": threshold_value,
                            "cap": cap,
                            "count_weight": count_weight,
                        },
                        result,
                    )

    return best[1], best[2]


def apply_selection(
    scores,
    count_scores,
    mask,
    config,
):
    value = config["t"]
    cap = config["cap"]

    if config["mode"] == "threshold":
        return threshold(
            scores, mask, value, cap
        )

    predicted_counts = np.minimum(
        np.argmax(count_scores, axis=1),
        cap,
    )

    predicted_counts = np.where(
        scores.max(axis=1) < value,
        0,
        predicted_counts,
    )

    weight = config["count_weight"]

    if weight < 1.0:
        threshold_counts = (
            (scores >= value) & mask
        ).sum(axis=1)

        predicted_counts = np.rint(
            weight * predicted_counts
            + (1.0 - weight)
            * np.minimum(
                threshold_counts,
                cap,
            )
        ).astype(int)

    return choose(
        scores,
        mask,
        predicted_counts,
    )


# ============================================================
# E7-K / E7-L / E7-M RETRAINING
# ============================================================

def run_models(
    groups,
    features,
    stage,
    nli_enabled=False,
):
    nli = load_nli(
        groups,
        nli_enabled,
    )

    if stage in ("K", "MK"):
        experiments = [
            ("matched_edge", "independent", False, 0),
            ("cardinality", "independent", False, 1),
        ]

    else:
        experiments = [
            ("set_base", "set", False, 0),
            ("set_count", "set", False, 1),
            ("set_count_setloss", "set", False, 2),
            ("set_count_nli", "set", True, 1),
            ("set_full", "set", True, 2),
        ]

        if not nli_enabled:
            experiments = [
                exp for exp in experiments
                if not exp[2]
            ]

            say(
                "[NOTICE] NLI variants skipped. "
                "Run --stage nli, then "
                "--stage L --nli."
            )

    records = []
    case_records = []

    for name, kind, uses_nli, style in experiments:
        for seed in SEEDS:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

            model = Model(
                features["train"]["s"].shape[-1],
                kind,
                uses_nli,
            )

            say(
                "\n==========",
                stage,
                name,
                "seed",
                seed,
                "=========="
            )

            model, val_ap = train(
                model,
                features["train"],
                features["val"],
                seed,
                nli["train"] if uses_nli else None,
                nli["val"] if uses_nli else None,
                weight_count=(
                    0.5 if style else 0.0
                ),
                weight_set=(
                    0.2 if style == 2 else 0.0
                ),
            )

            val_scores, val_counts = infer(
                model,
                features["val"],
                nli["val"] if uses_nli else None,
            )

            test_scores, test_counts = infer(
                model,
                features["test"],
                nli["test"] if uses_nli else None,
            )

            test_gold_counts = np.asarray([
                len(c["global_gold"])
                for c in groups["test"]
            ])

            for mode in ("threshold", "count"):
                config, validation = optimize(
                    val_scores,
                    val_counts,
                    features["val"],
                    groups["val"],
                    mode,
                )

                predictions = apply_selection(
                    test_scores,
                    test_counts,
                    features["test"]["mask"],
                    config,
                )

                result, exact = metrics(
                    predictions,
                    features["test"]["y"],
                    features["test"]["mask"],
                    test_gold_counts,
                )

                test_mask = (
                    features["test"]["mask"]
                )

                test_ap = average_precision_score(
                    features["test"]["y"][
                        test_mask
                    ],
                    test_scores[test_mask],
                )

                records.append({
                    "stage": stage,
                    "model": name,
                    "seed": seed,
                    "decision": mode,
                    "val_ap": val_ap,
                    "test_ap_top30": test_ap,
                    **result,
                    "config": json.dumps(
                        config
                    ),
                })

                for i, case in enumerate(
                    groups["test"]
                ):
                    case_records.append({
                        "stage": stage,
                        "model": name,
                        "seed": seed,
                        "decision": mode,
                        "case_id": case["case_id"],
                        "document_id": str(
                            case["document_id"]
                        ),
                        "gold_count": int(
                            test_gold_counts[i]
                        ),
                        "predicted_count": int(
                            predictions[i].sum()
                        ),
                        "exact": int(exact[i]),
                    })

            torch.save(
                {
                    "kind": kind,
                    "use_nli": uses_nli,
                    "state_dict": (
                        model.state_dict()
                    ),
                },
                R / (
                    f"trove_e7{stage.lower()}_"
                    f"{name}_seed{seed}.pt"
                ),
            )

            pd.DataFrame(records).to_csv(
                R / (
                    f"trove_e7{stage.lower()}"
                    "_results.csv"
                ),
                index=False,
            )

            say(
                "[DONE RUN]",
                name,
                seed
            )

    result_df = pd.DataFrame(records)

    summary = (
        result_df.groupby(
            ["model", "decision"],
            as_index=False
        )
        .agg(
            ap=("test_ap_top30", "mean"),
            edge_f1=("edge_f1", "mean"),
            nonempty_exact=(
                "nonempty_exact", "mean"
            ),
            all_exact=("set_exact", "mean"),
        )
    )

    summary.to_csv(
        R / (
            f"trove_e7{stage.lower()}_summary.csv"
        ),
        index=False,
    )

    pd.DataFrame(
        case_records
    ).to_csv(
        R / (
            f"trove_e7{stage.lower()}_case.csv"
        ),
        index=False,
    )

    say(
        "\n==========",
        stage,
        "SUMMARY =========="
    )

    say(summary.to_string(index=False))


# ============================================================
# E7-M: LEAKAGE CONNECTED COMPONENT SPLIT
# ============================================================

def stage_m(groups):
    all_cases = [
        case
        for split in ("train", "val", "test")
        for case in groups[split]
    ]

    document_ids = sorted({
        str(c["document_id"])
        for c in all_cases
    })

    parent = {
        doc: doc
        for doc in document_ids
    }

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a = root(a)
        b = root(b)

        if a != b:
            parent[max(a, b)] = min(a, b)

    seen = {}

    for case in all_cases:
        doc = str(case["document_id"])

        texts = [
            norm(case["target_text"])
        ]

        texts.extend([
            norm(
                case["global_candidates"][sid]
            )
            for sid in case["global_gold"]
        ])

        for text in texts:
            if len(text) < 4:
                continue

            if text in seen:
                union(
                    doc,
                    seen[text]
                )
            else:
                seen[text] = doc

    components = collections.defaultdict(list)

    for doc in document_ids:
        components[root(doc)].append(doc)

    doc_cases = collections.defaultdict(list)

    for case in all_cases:
        doc_cases[
            str(case["document_id"])
        ].append(case)

    ordered = []

    for root_id, docs in components.items():
        size = sum(
            len(doc_cases[doc])
            for doc in docs
        )

        ordered.append(
            (root_id, docs, size)
        )

    ordered.sort(
        key=lambda x: (-x[2], x[0])
    )

    allocation = {
        split: []
        for split in ("train", "val", "test")
    }

    counts = {
        split: 0
        for split in allocation
    }

    total = len(all_cases)

    target = {
        "train": 0.70 * total,
        "val": 0.15 * total,
        "test": 0.15 * total,
    }

    for _, docs, size in ordered:
        chosen = max(
            counts,
            key=lambda split: (
                target[split] - counts[split]
            )
        )

        allocation[chosen].extend(docs)
        counts[chosen] += size

    mapping = {
        doc: split
        for split, docs in allocation.items()
        for doc in docs
    }

    output = {}

    for split in allocation:
        output[split] = {
            "document_ids": sorted(
                allocation[split]
            ),
            "case_ids": [
                c["case_id"]
                for c in all_cases
                if mapping[
                    str(c["document_id"])
                ] == split
            ],
        }

    new_split_path = (
        R / "trove_e7m_leakage_connected_split.json"
    )

    new_split_path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    table = pd.DataFrame([
        {
            "split": split,
            "cases": len(
                output[split]["case_ids"]
            ),
            "documents": len(
                output[split]["document_ids"]
            ),
            "components": sum(
                bool(
                    set(docs)
                    & set(allocation[split])
                )
                for _, docs, _ in ordered
            ),
        }
        for split in allocation
    ])

    table.to_csv(
        R / "trove_e7m_split_summary.csv",
        index=False,
    )

    say(
        "\n========== E7-M NEW SPLIT =========="
    )
    say(table.to_string(index=False))

    say(
        "[IMPORTANT] Existing E7-G features "
        "cannot be treated as a leakage-free "
        "new-split evaluation."
    )

    # External dataset schema audit.
    external = P / "data/external"

    if external.exists():
        for file in sorted(
            external.rglob("*.jsonl")
        ):
            name = str(file).lower()

            if (
                "feverous" not in name
                and "hover" not in name
            ):
                continue

            try:
                with open(
                    file,
                    encoding="utf-8"
                ) as stream:
                    example = json.loads(
                        next(stream)
                    )

                say(
                    "[EXTERNAL SCHEMA]",
                    file,
                    "keys=",
                    list(example.keys())
                )

                if "feverous" in name:
                    say(
                        "FEVEROUS evidence may "
                        "contain Wikipedia element IDs. "
                        "Resolve source text first."
                    )
                else:
                    say(
                        "HoVer supporting facts are "
                        "multi-hop evidence, not "
                        "historical provenance edges."
                    )

            except Exception as error:
                say(
                    "[EXTERNAL ERROR]",
                    file,
                    repr(error)
                )

    say(
        "[E7-M] External transfer score "
        "is not produced without "
        "text-resolved evidence and "
        "compatible label mapping."
    )


# ============================================================
# E7-M: REBUILD FEATURES + RETRAIN
# ============================================================

def stage_m_retrain(original_groups):
    path = (
        R / "trove_e7m_leakage_connected_split.json"
    )

    new_split = json.loads(
        path.read_text(encoding="utf-8")
    )

    all_cases = [
        case
        for group in original_groups.values()
        for case in group
    ]

    new_groups = {}

    for split in ("train", "val", "test"):
        ids = set(
            new_split[split]["case_ids"]
        )

        new_groups[split] = [
            case
            for case in all_cases
            if case["case_id"] in ids
        ]

        if not new_groups[split]:
            raise RuntimeError(
                "New split has empty partition: "
                + split
            )

        say(
            "[M CLEAN SPLIT]",
            split,
            len(new_groups[split]),
            "cases"
        )

    clean_cache = (
        R / "trove_e7m_clean_features.npz"
    )

    if clean_cache.exists():
        with np.load(
            clean_cache,
            allow_pickle=False
        ) as saved:
            new_features = {
                split: {
                    key: saved[
                        f"{split}_{key}"
                    ].copy()
                    for key in (
                        "s", "t", "lex",
                        "adj", "y", "mask"
                    )
                }
                for split in new_groups
            }

        for split in new_groups:
            if (
                len(new_features[split]["y"])
                != len(new_groups[split])
            ):
                raise RuntimeError(
                    "M cache size mismatch. "
                    "Inspect/remove the outdated "
                    "M cache before retrying."
                )

    else:
        import importlib.util

        original_file = (
            P / "scripts/31_trove_graph_ablation.py"
        )

        spec = importlib.util.spec_from_file_location(
            "e7g_m_clean",
            original_file,
        )

        module = importlib.util.module_from_spec(
            spec
        )
        spec.loader.exec_module(module)

        # TF-IDF is refitted on NEW TRAIN.
        entries = module.shortlist(
            new_groups
        )

        # New Top-30 pools are embedded again.
        new_features = module.build_features(
            entries
        )

        np.savez_compressed(
            clean_cache,
            **{
                f"{split}_{key}": value
                for split, data
                in new_features.items()
                for key, value
                in data.items()
            }
        )

    say(
        "[M] Rebuilt/refitted features ready"
    )

    # New split, separate filenames.
    run_models(
        new_groups,
        new_features,
        "MK",
        False,
    )

    run_models(
        new_groups,
        new_features,
        "ML",
        False,
    )

    say(
        "[M] New split retraining completed."
    )
    say(
        "[M] Cross-dataset testing remains "
        "separate until external evidence "
        "texts and task-specific labels "
        "are available."
    )


# ============================================================
# ENTRYPOINT
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=[
            "J", "K", "L",
            "M", "M_train",
            "nli", "all",
        ],
        default="all",
    )

    parser.add_argument(
        "--nli",
        action="store_true",
    )

    args = parser.parse_args()

    groups, features = load()

    stages = (
        ["J", "K", "L", "M"]
        if args.stage == "all"
        else [args.stage]
    )

    for stage in stages:
        if stage == "J":
            stage_j(groups, features)

        elif stage == "K":
            run_models(
                groups,
                features,
                "K",
            )

        elif stage == "L":
            run_models(
                groups,
                features,
                "L",
                args.nli,
            )

        elif stage == "M":
            stage_m(groups)

        elif stage == "M_train":
            stage_m_retrain(groups)

        elif stage == "nli":
            build_nli(groups)

    say(
        "\n[DONE] Requested stages completed"
    )


if __name__ == "__main__":
    main()
