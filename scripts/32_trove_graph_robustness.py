#!/usr/bin/env python3

import os
import json
import re
import copy
import random
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch

from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score
from scipy.stats import t as student_t


# ============================================================
# E7-H CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"

DATA_PATH = (
    ROOT / "data/processed/trove_multi_en_aligned.json"
)
SPLIT_PATH = OUT / "trove_group_split.json"
FEATURE_PATH = OUT / "trove_e7g_features.npz"

SEEDS = [11, 22, 33, 44, 55]
METHODS = [
    "independent_mlp",
    "parameter_matched_mlp",
    "real_graph_gnn",
    "shuffled_graph_gnn",
]

DEVICE = "cpu"
BATCH_SIZE = 32
EPOCHS = 20
PATIENCE = 5
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.001
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261108

POOL_K = 30
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

OUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(
    min(4, os.cpu_count() or 1)
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ============================================================
# 1. UTILITIES
# ============================================================

def log(*args):
    print(*args, flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize(text):
    text = str(text).casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def verify_inputs():
    required = [
        DATA_PATH,
        SPLIT_PATH,
        FEATURE_PATH,
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file missing: {path}"
            )


# ============================================================
# 2. GROUP SPLIT
# ============================================================

def load_groups():
    cases = load_json(DATA_PATH)
    spec = load_json(SPLIT_PATH)

    names = ["train", "val", "test"]

    split_ids = {
        name: set(spec[name]["case_ids"])
        for name in names
    }

    split_documents = {
        name: set(spec[name]["document_ids"])
        for name in names
    }

    for i, first in enumerate(names):
        for second in names[i + 1:]:
            assert not (
                split_ids[first] & split_ids[second]
            ), "Case leakage"

            assert not (
                split_documents[first]
                & split_documents[second]
            ), "Document leakage"

    all_ids = [
        c["case_id"] for c in cases
    ]
    assert len(all_ids) == len(set(all_ids))
    assert set(all_ids) == set.union(
        *split_ids.values()
    )

    groups = {
        name: [
            c for c in cases
            if c["case_id"] in split_ids[name]
        ]
        for name in names
    }

    for name in names:
        group = groups[name]

        assert len(group) == len(split_ids[name])

        documents = {
            c["document_id"]
            for c in group
        }

        assert documents == split_documents[name]

        for case in group:
            assert set(
                case["global_gold"]
            ) <= set(
                case["global_candidates"]
            )

        log(
            f"[SPLIT] {name.upper()}: "
            f"cases={len(group)} "
            f"documents={len(documents)} "
            f"gold={sum(len(c['global_gold']) for c in group)}"
        )

    return groups


# ============================================================
# 3. EXACT + NEAR-DUPLICATE LEAKAGE AUDIT
# ============================================================

def collect_text(cases, field):
    if field == "target":
        return {
            normalize(c["target_text"])
            for c in cases
            if normalize(c["target_text"])
        }

    if field == "gold_source":
        values = set()

        for c in cases:
            for source_id in c["global_gold"]:
                text = normalize(
                    c["global_candidates"][source_id]
                )
                if text:
                    values.add(text)

        return values

    if field == "all_source":
        return {
            normalize(text)
            for c in cases
            for text in c["global_candidates"].values()
            if normalize(text)
        }

    raise ValueError(field)


def near_duplicate_stats(
    train_texts,
    test_texts,
    label,
):
    """
    Word 1-2gram TF-IDF near-duplicate diagnostic.
    Not a definitive semantic leakage detector.
    """

    train_texts = list(sorted(train_texts))
    test_texts = list(sorted(test_texts))

    if not train_texts or not test_texts:
        return {
            "label": label,
            "test_unique": len(test_texts),
            "near_080": 0,
            "near_090": 0,
            "near_095": 0,
        }

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_features=60000,
        dtype=np.float32,
    )

    matrix = vectorizer.fit_transform(
        train_texts + test_texts
    )

    train_mat = matrix[:len(train_texts)]
    test_mat = matrix[len(train_texts):]

    best_scores = []
    best_indices = []

    # Sparse multiplication limits memory usage.
    for start in range(0, len(test_texts), 128):
        block = test_mat[start:start + 128]
        similarity = block @ train_mat.T

        for i in range(block.shape[0]):
            row = similarity.getrow(i)

            if row.nnz == 0:
                best_scores.append(0.0)
                best_indices.append(-1)
            else:
                best_pos = int(np.argmax(row.data))
                best_scores.append(
                    float(row.data[best_pos])
                )
                best_indices.append(
                    int(row.indices[best_pos])
                )

    scores = np.asarray(best_scores)

    examples = []

    for i in np.argsort(-scores)[:20]:
        if scores[i] < 0.80:
            break

        train_index = best_indices[int(i)]

        examples.append({
            "audit": label,
            "similarity": float(scores[i]),
            "test_text": test_texts[int(i)],
            "train_text": (
                train_texts[train_index]
                if train_index >= 0 else ""
            ),
        })

    pd.DataFrame(
        examples,
        columns=[
            "audit", "similarity",
            "test_text", "train_text",
        ],
    ).to_csv(
        OUT / f"trove_e7h_near_{label}.csv",
        index=False,
    )

    return {
        "label": label,
        "test_unique": len(test_texts),
        "near_080": int((scores >= 0.80).sum()),
        "near_090": int((scores >= 0.90).sum()),
        "near_095": int((scores >= 0.95).sum()),
    }


def leakage_audit(groups):
    log("\n========== E7-H LEAKAGE AUDIT ==========")

    records = []

    for train_name, test_name in [
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ]:
        a = groups[train_name]
        b = groups[test_name]

        for field in [
            "target",
            "gold_source",
            "all_source",
        ]:
            a_text = collect_text(a, field)
            b_text = collect_text(b, field)

            overlap = a_text & b_text

            records.append({
                "first_split": train_name,
                "second_split": test_name,
                "field": field,
                "first_unique": len(a_text),
                "second_unique": len(b_text),
                "exact_overlap": len(overlap),
                "second_overlap_rate": (
                    len(overlap) / max(1, len(b_text))
                ),
            })

            log(
                f"[AUDIT] {train_name}->{test_name} "
                f"{field}: overlap={len(overlap)} "
                f"of {len(b_text)}"
            )

    pd.DataFrame(records).to_csv(
        OUT / "trove_e7h_leakage_exact.csv",
        index=False,
    )

    near_records = []

    for field in ["target", "gold_source"]:
        near_records.append(
            near_duplicate_stats(
                collect_text(groups["train"], field),
                collect_text(groups["test"], field),
                f"train_test_{field}",
            )
        )

    near_df = pd.DataFrame(near_records)

    near_df.to_csv(
        OUT / "trove_e7h_leakage_near.csv",
        index=False,
    )

    log("\n[NEAR DUPLICATES]")
    log(near_df.to_string(index=False))

    # A repeated source sentence is a leakage risk to
    # investigate, not automatically proof of label leakage.
    # We do not silently remove examples here.


# ============================================================
# 4. LOAD AND VALIDATE E7-G FEATURE CACHE
# ============================================================

def expected_signature():
    data_hash = hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()

    split_hash = hashlib.sha256(
        SPLIT_PATH.read_bytes()
    ).hexdigest()

    return hashlib.sha256(
        (
            data_hash
            + split_hash
            + str(POOL_K)
            + EMBED_MODEL
            + "|v1"
        ).encode()
    ).hexdigest()


def load_features(groups):
    with np.load(
        FEATURE_PATH,
        allow_pickle=False,
    ) as saved:

        found_signature = str(
            saved["signature"].item()
        )

        if found_signature != expected_signature():
            raise RuntimeError(
                "E7-G feature cache signature mismatch. "
                "Do not mix changed data or splits."
            )

        features = {}

        for name in ["train", "val", "test"]:
            features[name] = {
                key: saved[f"{name}_{key}"].copy()
                for key in [
                    "s", "t", "lex",
                    "adj", "y", "mask",
                ]
            }

    for name, data in features.items():
        n = len(groups[name])

        assert data["s"].shape[0] == n
        assert data["t"].shape[0] == n
        assert data["y"].shape == (n, POOL_K)
        assert data["mask"].shape == (n, POOL_K)
        assert data["adj"].shape == (
            n, POOL_K, POOL_K
        )

        assert np.all(
            data["y"][~data["mask"]] == 0
        )

        total_gold = sum(
            len(c["global_gold"])
            for c in groups[name]
        )

        cached_gold = float(data["y"].sum())

        assert cached_gold <= total_gold

        log(
            f"[CACHE] {name}: "
            f"cases={n} "
            f"reachable_gold={int(cached_gold)} "
            f"full_gold={total_gold}"
        )

    return features


# ============================================================
# 5. GRAPH SHUFFLING CONTROL
# ============================================================

def make_shuffled_graphs(
    features,
    seed,
):
    """
    Apply a deterministic node permutation to each
    candidate graph, WITHOUT permuting text embeddings.

    A' = P A P^T.

    Preserves each graph's weighted topology,
    degree sequence as a multiset, and edge weights,
    but breaks correspondence between candidate
    sentences and their graph positions.
    """

    rng = np.random.default_rng(seed)
    result = {}

    for split in ["train", "val", "test"]:
        original = features[split]
        data = dict(original)

        shuffled = original["adj"].copy()
        mask = original["mask"]

        for case_i in range(len(shuffled)):
            count = int(mask[case_i].sum())

            permutation = rng.permutation(count)

            original_adj = original["adj"][
                case_i, :count, :count
            ]

            shuffled[
                case_i, :count, :count
            ] = original_adj[
                np.ix_(
                    permutation,
                    permutation,
                )
            ]

        data["adj"] = shuffled
        result[split] = data

    return result


# ============================================================
# 6. FOUR CONTROLLED MODEL ARCHITECTURES
# ============================================================

class EdgePredictor(nn.Module):
    def __init__(self, mode, embedding_dim):
        super().__init__()

        self.mode = mode

        input_dim = embedding_dim * 4 + 2
        hidden_dim = 128

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
        )

        if mode != "independent_mlp":
            self.self_layer = nn.Linear(
                hidden_dim,
                hidden_dim,
            )

            self.context_layer = nn.Linear(
                hidden_dim,
                hidden_dim,
            )

        self.output = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        source,
        target,
        lex,
        adj,
    ):
        target = target[:, None, :].expand_as(
            source
        )

        x = torch.cat(
            [
                source,
                target,
                torch.abs(source - target),
                source * target,
                lex,
            ],
            dim=-1,
        )

        h = self.encoder(x)

        if self.mode == "independent_mlp":
            pass

        elif self.mode == "parameter_matched_mlp":
            # Same parameter count as graph models.
            # No cross-candidate message passing.
            h = torch.relu(
                self.self_layer(h)
                + self.context_layer(
                    torch.relu(h)
                )
            )

        elif self.mode in [
            "real_graph_gnn",
            "shuffled_graph_gnn",
        ]:
            messages = torch.bmm(adj, h)

            h = torch.relu(
                self.self_layer(h)
                + self.context_layer(messages)
            )

        else:
            raise ValueError(self.mode)

        return self.output(h).squeeze(-1)


def parameter_count(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ============================================================
# 7. TRAINING UTILITIES
# ============================================================

def make_batch(data, indices):
    arrays = []

    for key in [
        "s", "t", "lex",
        "adj", "y", "mask",
    ]:
        value = torch.from_numpy(
            data[key][indices]
        )

        arrays.append(value.to(DEVICE))

    return arrays


@torch.no_grad()
def predict(model, data):
    model.eval()

    all_scores = []

    for start in range(
        0,
        len(data["y"]),
        BATCH_SIZE,
    ):
        indices = np.arange(
            start,
            min(
                start + BATCH_SIZE,
                len(data["y"]),
            ),
        )

        s, t, lex, adj, _, mask = make_batch(
            data,
            indices,
        )

        logits = model(s, t, lex, adj)

        scores = torch.sigmoid(
            logits
        ).cpu().numpy()

        all_scores.append(scores)

    return np.concatenate(
        all_scores,
        axis=0,
    )


def train_one(
    mode,
    seed,
    train_data,
    val_data,
):
    set_seed(seed)

    embedding_dim = train_data["s"].shape[-1]

    model = EdgePredictor(
        mode,
        embedding_dim,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    positives = float(
        train_data["y"].sum()
    )

    negatives = float(
        train_data["mask"].sum()
        - positives
    )

    pos_weight = min(
        20.0,
        max(
            1.0,
            negatives / max(positives, 1),
        ),
    )

    criterion = nn.BCEWithLogitsLoss(
        reduction="none",
        pos_weight=torch.tensor(
            pos_weight,
            dtype=torch.float32,
            device=DEVICE,
        ),
    )

    best_ap = -1.0
    best_epoch = 0
    best_state = None
    bad_epochs = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()

        permutation = np.random.permutation(
            len(train_data["y"])
        )

        losses = []

        for start in range(
            0,
            len(permutation),
            BATCH_SIZE,
        ):
            indices = permutation[
                start:start + BATCH_SIZE
            ]

            s, t, lex, adj, y, mask = make_batch(
                train_data,
                indices,
            )

            logits = model(
                s, t, lex, adj
            )

            loss_matrix = criterion(
                logits,
                y,
            )

            loss = (
                (loss_matrix * mask).sum()
                / mask.sum().clamp(min=1)
            )

            optimizer.zero_grad()
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            optimizer.step()

            losses.append(float(loss.item()))

        val_scores = predict(
            model,
            val_data,
        )

        valid = val_data["mask"]

        val_ap = average_precision_score(
            val_data["y"][valid],
            val_scores[valid],
        )

        log(
            f"[TRAIN] {mode} "
            f"seed={seed} "
            f"epoch={epoch:02d} "
            f"loss={np.mean(losses):.4f} "
            f"val_AP={val_ap:.4f}"
        )

        if val_ap > best_ap + 1e-5:
            best_ap = val_ap
            best_epoch = epoch
            best_state = copy.deepcopy(
                model.state_dict()
            )
            bad_epochs = 0

        else:
            bad_epochs += 1

            if bad_epochs >= PATIENCE:
                break

    assert best_state is not None

    model.load_state_dict(best_state)

    model_path = OUT / (
        f"trove_e7h_{mode}_seed{seed}.pt"
    )

    torch.save(
        {
            "method": mode,
            "seed": seed,
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "val_ap": best_ap,
            "embedding_dim": embedding_dim,
        },
        model_path,
    )

    return model, best_epoch, best_ap


# ============================================================
# 8. SELECTION + FULL-GOLD METRICS
# ============================================================

def predictions_from_scores(
    scores,
    mask,
    threshold,
    max_parents,
):
    # Stable ordering resolves tied scores consistently.
    ordering = np.argsort(
        -scores,
        axis=1,
        kind="stable",
    )

    ranks = np.empty_like(
        ordering
    )

    rows = np.arange(
        scores.shape[0]
    )[:, None]

    ranks[rows, ordering] = np.arange(
        scores.shape[1]
    )[None, :]

    predicted = (
        mask
        & (scores >= threshold)
        & (ranks < max_parents)
    )

    return predicted


def evaluate(
    scores,
    data,
    cases,
    threshold,
    max_parents,
    include_ap=True,
):
    mask = data["mask"]
    y = data["y"].astype(bool)

    predicted = predictions_from_scores(
        scores,
        mask,
        threshold,
        max_parents,
    )

    tp = (
        predicted & y
    ).sum(axis=1).astype(np.int64)

    fp = (
        predicted & ~y
    ).sum(axis=1).astype(np.int64)

    gold_count = np.asarray(
        [
            len(c["global_gold"])
            for c in cases
        ],
        dtype=np.int64,
    )

    fn = gold_count - tp

    if np.any(fn < 0):
        raise RuntimeError(
            "Predicted TP exceeds full gold count"
        )

    exact = (
        (fp == 0)
        & (fn == 0)
    ).astype(np.int64)

    nonempty = gold_count > 0

    TP = int(tp.sum())
    FP = int(fp.sum())
    FN = int(fn.sum())

    precision = (
        TP / (TP + FP)
        if TP + FP else 0.0
    )

    recall = (
        TP / (TP + FN)
        if TP + FN else 0.0
    )

    f1 = (
        2 * TP / (2 * TP + FP + FN)
        if 2 * TP + FP + FN else 0.0
    )

    metrics = {
        "precision": precision,
        "recall": recall,
        "edge_f1": f1,
        "set_exact": float(exact.mean()),
        "set_exact_nonempty": (
            float(exact[nonempty].mean())
            if np.any(nonempty) else 0.0
        ),
        "tp": TP,
        "fp": FP,
        "fn": FN,
        "predicted_edges": TP + FP,
    }

    if include_ap:
        metrics["AP_top30"] = (
            average_precision_score(
                data["y"][mask],
                scores[mask],
            )
        )

    per_case = pd.DataFrame({
        "case_id": [
            c["case_id"]
            for c in cases
        ],
        "document_id": [
            str(c["document_id"])
            for c in cases
        ],
        "gold_count": gold_count,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "exact": exact,
        "nonempty": nonempty.astype(int),
    })

    return metrics, per_case


# ============================================================
# 9. VALIDATION-ONLY THRESHOLD SELECTION
# ============================================================

def tune_selection(
    val_scores,
    val_data,
    val_cases,
):
    valid_scores = val_scores[
        val_data["mask"]
    ]

    thresholds = np.unique(
        np.quantile(
            valid_scores,
            np.linspace(
                0.40,
                0.999,
                60,
            ),
        )
    )

    best = None

    for threshold in thresholds:
        for cap in [1, 2, 3, 4, 5]:

            metrics, _ = evaluate(
                val_scores,
                val_data,
                val_cases,
                float(threshold),
                cap,
                include_ap=False,
            )

            objective = (
                metrics["set_exact_nonempty"],
                metrics["edge_f1"],
                -cap,
                float(threshold),
            )

            if (
                best is None
                or objective > best["objective"]
            ):
                best = {
                    "objective": objective,
                    "threshold": float(threshold),
                    "max_parents": cap,
                    "val_metrics": metrics,
                }

    return best


# ============================================================
# 10. ONE COMPLETE EXPERIMENT RUN
# ============================================================

def run_experiments(
    groups,
    original_features,
):
    records = []
    all_details = []

    for seed in SEEDS:
        log(
            "\n=========================================="
        )
        log(f"========== RANDOM SEED {seed} ==========")
        log(
            "=========================================="
        )

        shuffled_features = make_shuffled_graphs(
            original_features,
            seed,
        )

        for method in METHODS:
            log(
                f"\n========== {method} "
                f"| SEED {seed} =========="
            )

            if method == "shuffled_graph_gnn":
                data = shuffled_features
            else:
                data = original_features

            model, best_epoch, val_ap = train_one(
                method,
                seed,
                data["train"],
                data["val"],
            )

            val_scores = predict(
                model,
                data["val"],
            )

            selection = tune_selection(
                val_scores,
                data["val"],
                groups["val"],
            )

            threshold = selection["threshold"]
            cap = selection["max_parents"]

            log(
                f"[VAL SELECT] "
                f"threshold={threshold:.6f} "
                f"max_parents={cap} "
                f"nonempty_exact="
                f"{selection['val_metrics']['set_exact_nonempty']:.4f}"
            )

            # Test set is evaluated only after
            # both model and selection are fixed.
            test_scores = predict(
                model,
                data["test"],
            )

            metrics, details = evaluate(
                test_scores,
                data["test"],
                groups["test"],
                threshold,
                cap,
                include_ap=True,
            )

            record = {
                "method": method,
                "seed": seed,
                "parameters": parameter_count(model),
                "best_epoch": best_epoch,
                "val_AP": val_ap,
                "threshold": threshold,
                "max_parents": cap,
                **metrics,
            }

            records.append(record)

            details.insert(
                0, "method", method
            )

            details.insert(
                1, "seed", seed
            )

            all_details.append(details)

            log(
                f"[TEST] {method} seed={seed} "
                f"AP30={metrics['AP_top30']:.4f} "
                f"F1={metrics['edge_f1']:.4f} "
                f"ExactNonempty="
                f"{metrics['set_exact_nonempty']:.4f} "
                f"TP={metrics['tp']} "
                f"FP={metrics['fp']} "
                f"FN={metrics['fn']}"
            )

            # Persist intermediate results after every run.
            pd.DataFrame(records).to_csv(
                OUT / "trove_e7h_seed_results.csv",
                index=False,
            )

            pd.concat(
                all_details,
                ignore_index=True,
            ).to_csv(
                OUT / "trove_e7h_case_results.csv",
                index=False,
            )

            del model

    return (
        pd.DataFrame(records),
        pd.concat(
            all_details,
            ignore_index=True,
        ),
    )


# ============================================================
# 11. FIVE-SEED CONFIDENCE INTERVALS
# ============================================================

def seed_summary(seed_results):
    columns = [
        "AP_top30",
        "precision",
        "recall",
        "edge_f1",
        "set_exact",
        "set_exact_nonempty",
    ]

    rows = []

    for method, group in seed_results.groupby(
        "method",
        sort=False,
    ):
        row = {
            "method": method,
            "seeds": len(group),
            "parameters": int(
                group["parameters"].iloc[0]
            ),
        }

        n = len(group)

        for metric in columns:
            values = group[
                metric
            ].to_numpy(dtype=float)

            mean = float(values.mean())

            sd = float(
                values.std(ddof=1)
            ) if n > 1 else 0.0

            if n > 1:
                margin = (
                    float(
                        student_t.ppf(
                            0.975, n - 1
                        )
                    )
                    * sd
                    / np.sqrt(n)
                )
            else:
                margin = np.nan

            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
            row[f"{metric}_ci_low"] = mean - margin
            row[f"{metric}_ci_high"] = mean + margin

        rows.append(row)

    summary = pd.DataFrame(rows)

    summary.to_csv(
        OUT / "trove_e7h_seed_summary.csv",
        index=False,
    )

    return summary


# ============================================================
# 12. PAIRED DOCUMENT-CLUSTER BOOTSTRAP
# ============================================================

def metric_from_subset(frame, selected_documents):
    """
    Resample documents, not individual sentences.

    Each selected document contributes all its cases.
    A sampled document can appear more than once.
    """

    docs = frame["document_id"].to_numpy()

    tp = frame["tp"].to_numpy(dtype=float)
    fp = frame["fp"].to_numpy(dtype=float)
    fn = frame["fn"].to_numpy(dtype=float)
    exact = frame["exact"].to_numpy(dtype=float)
    nonempty = frame["nonempty"].to_numpy(dtype=float)

    doc_to_indices = {}

    for document in np.unique(docs):
        doc_to_indices[document] = np.where(
            docs == document
        )[0]

    indices = np.concatenate(
        [
            doc_to_indices[doc]
            for doc in selected_documents
        ]
    )

    TP = tp[indices].sum()
    FP = fp[indices].sum()
    FN = fn[indices].sum()

    denom = 2 * TP + FP + FN

    f1 = (
        2 * TP / denom
        if denom > 0 else 0.0
    )

    exact_rate = exact[indices].mean()

    nonempty_total = nonempty[indices].sum()

    nonempty_exact = (
        (exact[indices] * nonempty[indices]).sum()
        / nonempty_total
        if nonempty_total > 0 else 0.0
    )

    return {
        "edge_f1": float(f1),
        "set_exact": float(exact_rate),
        "set_exact_nonempty": float(
            nonempty_exact
        ),
    }


def paired_bootstrap(details):
    log(
        "\n========== PAIRED CLUSTER BOOTSTRAP =========="
    )

    docs = sorted(
        details["document_id"].unique()
    )

    log(
        "Unique test document groups:",
        len(docs),
    )

    # Keep all four methods and all seeds paired
    # on exactly the same sampled document groups.

    lookup = {}

    for method in METHODS:
        for seed in SEEDS:
            frame = details[
                (details["method"] == method)
                & (details["seed"] == seed)
            ].copy()

            assert len(frame) > 0

            lookup[(method, seed)] = frame

            assert set(frame["document_id"]) == set(docs)

    comparisons = [
        (
            "real_graph_gnn",
            "independent_mlp",
        ),
        (
            "real_graph_gnn",
            "parameter_matched_mlp",
        ),
        (
            "real_graph_gnn",
            "shuffled_graph_gnn",
        ),
        (
            "parameter_matched_mlp",
            "independent_mlp",
        ),
    ]

    metrics_to_test = [
        "edge_f1",
        "set_exact_nonempty",
        "set_exact",
    ]

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    # Generate bootstrap samples once and reuse
    # for every model comparison.
    bootstrap_indices = rng.integers(
        0,
        len(docs),
        size=(
            BOOTSTRAP_REPS,
            len(docs),
        ),
    )

    bootstrap_samples = [
        [docs[i] for i in row]
        for row in bootstrap_indices
    ]

    # Include original document sample for
    # point estimates.
    samples = [docs] + bootstrap_samples

    cached_metrics = {}

    for method in METHODS:
        log(
            "[BOOTSTRAP] Computing:",
            method,
        )

        per_sample = []

        for sample_docs in samples:
            seed_values = []

            for seed in SEEDS:
                frame = lookup[
                    (method, seed)
                ]

                seed_values.append(
                    metric_from_subset(
                        frame,
                        sample_docs,
                    )
                )

            mean_values = {
                key: float(
                    np.mean(
                        [
                            row[key]
                            for row in seed_values
                        ]
                    )
                )
                for key in metrics_to_test
            }

            per_sample.append(mean_values)

        cached_metrics[method] = per_sample

    rows = []

    for first, second in comparisons:
        for metric in metrics_to_test:
            differences = np.asarray(
                [
                    cached_metrics[first][i][metric]
                    - cached_metrics[second][i][metric]
                    for i in range(len(samples))
                ]
            )

            point_estimate = float(
                differences[0]
            )

            bootstrap_dist = differences[1:]

            lower, upper = np.quantile(
                bootstrap_dist,
                [0.025, 0.975],
            )

            rows.append({
                "model_a": first,
                "model_b": second,
                "metric": metric,
                "delta_a_minus_b": point_estimate,
                "ci95_low": float(lower),
                "ci95_high": float(upper),
                "bootstrap_reps": BOOTSTRAP_REPS,
                "document_groups": len(docs),
                "ci_excludes_zero": bool(
                    lower > 0 or upper < 0
                ),
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUT / "trove_e7h_paired_bootstrap.csv",
        index=False,
    )

    return result


# ============================================================
# 13. FINAL REPORT
# ============================================================

def main():
    verify_inputs()

    log(
        "=========================================="
    )
    log(
        "E7-H GRAPH CONTRIBUTION VERIFICATION"
    )
    log(
        "=========================================="
    )

    log(
        "[CONFIG] Seeds:", SEEDS
    )
    log(
        "[CONFIG] Models:", METHODS
    )
    log(
        "[CONFIG] Device:", DEVICE
    )
    log(
        "[CONFIG] Bootstrap reps:",
        BOOTSTRAP_REPS,
    )

    groups = load_groups()

    leakage_audit(groups)

    features = load_features(groups)

    log(
        "\n========== PARAMETER COUNT =========="
    )

    d = features["train"]["s"].shape[-1]

    for method in METHODS:
        model = EdgePredictor(method, d)

        log(
            f"{method:25s}: "
            f"{parameter_count(model):,}"
        )

    seed_results, case_results = run_experiments(
        groups,
        features,
    )

    summary = seed_summary(
        seed_results
    )

    bootstrap = paired_bootstrap(
        case_results
    )

    log(
        "\n========== E7-H FIVE-SEED SUMMARY =========="
    )

    print(
        summary[
            [
                "method",
                "parameters",
                "AP_top30_mean",
                "edge_f1_mean",
                "set_exact_mean",
                "set_exact_nonempty_mean",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        ),
        flush=True,
    )

    log(
        "\n========== GRAPH CONTRIBUTION 95% CI =========="
    )

    print(
        bootstrap[
            [
                "model_a",
                "model_b",
                "metric",
                "delta_a_minus_b",
                "ci95_low",
                "ci95_high",
                "ci_excludes_zero",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        ),
        flush=True,
    )

    log(
        "\n========== SAVED OUTPUTS =========="
    )

    for filename in [
        "trove_e7h_leakage_exact.csv",
        "trove_e7h_leakage_near.csv",
        "trove_e7h_seed_results.csv",
        "trove_e7h_case_results.csv",
        "trove_e7h_seed_summary.csv",
        "trove_e7h_paired_bootstrap.csv",
    ]:
        log(OUT / filename)

    log(
        "\n[DONE] E7-H completed successfully"
    )


if __name__ == "__main__":
    main()
