import os
import json
import re
import hashlib
import copy
import random

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch

from torch import nn
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.metrics import average_precision_score


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = (
    ROOT / "data/processed/trove_multi_en_aligned.json"
)

SPLIT = ROOT / "results/trove_group_split.json"

OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

CACHE = OUT / "trove_e7g_features.npz"

SEED = 42
K = 30
DIM = 384
EPOCHS = 15
BATCH = 32

EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# CPU avoids the current server's CUDA-driver mismatch.
DEVICE = "cpu"

torch.set_num_threads(
    min(4, os.cpu_count() or 1)
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# 1. LOAD DATA + VERIFY GROUP SPLIT
# ============================================================

def normalize(s):
    return " ".join(str(s).casefold().split())


def load():
    cases = json.loads(
        DATA.read_text(encoding="utf-8")
    )

    spec = json.loads(
        SPLIT.read_text(encoding="utf-8")
    )

    names = ("train", "val", "test")

    ids = {
        name: set(spec[name]["case_ids"])
        for name in names
    }

    assert not (ids["train"] & ids["val"])
    assert not (ids["train"] & ids["test"])
    assert not (ids["val"] & ids["test"])

    all_case_ids = [
        c["case_id"] for c in cases
    ]

    assert len(set(all_case_ids)) == len(cases)
    assert set(all_case_ids) == set.union(
        *ids.values()
    )

    groups = {
        name: [
            c for c in cases
            if c["case_id"] in ids[name]
        ]
        for name in names
    }

    for name, group in groups.items():
        assert len(group) == len(ids[name])

        document_ids = {
            c["document_id"]
            for c in group
        }

        assert document_ids == set(
            spec[name]["document_ids"]
        )

        for c in group:
            assert set(
                c["global_gold"]
            ) <= set(
                c["global_candidates"]
            )

        print(
            f"[SPLIT] {name}: "
            f"cases={len(group)}, "
            f"documents={len(document_ids)}",
            flush=True
        )

    return groups


# ============================================================
# 2. LEAKAGE AUDIT
# ============================================================

def audit(groups):
    print(
        "\n========== LEAKAGE AUDIT ==========",
        flush=True
    )

    def text_set(cases, field):
        if field == "target":
            return {
                normalize(c["target_text"])
                for c in cases
            }

        return {
            normalize(text)
            for c in cases
            for text in c["global_candidates"].values()
        }

    train = groups["train"]
    test = groups["test"]

    train_targets = text_set(train, "target")
    test_targets = text_set(test, "target")

    train_sources = text_set(train, "source")
    test_sources = text_set(test, "source")

    duplicate_targets = (
        train_targets & test_targets
    )

    duplicate_sources = (
        train_sources & test_sources
    )

    print(
        "Exact duplicate targets:",
        len(duplicate_targets),
        flush=True
    )

    print(
        "Exact duplicate sources:",
        len(duplicate_sources),
        flush=True
    )

    print(
        "Test sources occurring in train:",
        f"{len(duplicate_sources)}/{len(test_sources)}",
        flush=True
    )

    # Near-duplicate target audit.
    # This is a diagnostic, not a learned predictor.

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_features=30000
    )

    train_texts = [
        c["target_text"] for c in train
    ]

    test_texts = [
        c["target_text"] for c in test
    ]

    matrix = vectorizer.fit_transform(
        train_texts + test_texts
    )

    similarity = linear_kernel(
        matrix[len(train_texts):],
        matrix[:len(train_texts)]
    )

    max_similarity = similarity.max(axis=1)

    print(
        "Near-duplicate targets >= 0.90:",
        int((max_similarity >= 0.90).sum()),
        "/",
        len(test),
        flush=True
    )

    print(
        "Near-duplicate targets >= 0.80:",
        int((max_similarity >= 0.80).sum()),
        "/",
        len(test),
        flush=True
    )

    records = []

    for name in ("train", "val", "test"):
        records.append({
            "split": name,
            "cases": len(groups[name]),
            "unique_targets": len(
                text_set(groups[name], "target")
            ),
            "unique_sources": len(
                text_set(groups[name], "source")
            )
        })

    pd.DataFrame(records).to_csv(
        OUT / "trove_e7g_leakage_summary.csv",
        index=False
    )


# ============================================================
# 3. FIXED TF-IDF TOP-30 CANDIDATE POOL
# ============================================================

def shortlist(groups):
    train = groups["train"]

    corpus = [
        c["target_text"]
        for c in train
    ]

    sources = [
        text
        for c in train
        for text in c["global_candidates"].values()
    ]

    if len(sources) > 80000:
        rng = np.random.default_rng(SEED)

        indices = rng.choice(
            len(sources),
            80000,
            replace=False
        )

        sources = [
            sources[int(i)]
            for i in indices
        ]

    corpus.extend(sources)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=50000,
        sublinear_tf=True,
        dtype=np.float32
    )

    vectorizer.fit(corpus)

    data = {}

    for split, cases in groups.items():
        entries = []

        for c in cases:
            ids = list(
                c["global_candidates"]
            )

            texts = [
                c["global_candidates"][sid]
                for sid in ids
            ]

            query_vector = vectorizer.transform(
                [c["target_text"]]
            )

            source_vectors = vectorizer.transform(
                texts
            )

            scores = np.asarray(
                linear_kernel(
                    query_vector,
                    source_vectors
                )
            ).ravel()

            ordering = sorted(
                range(len(ids)),
                key=lambda i: (
                    -float(scores[i]),
                    ids[i]
                )
            )[:K]

            entries.append({
                "case_id": c["case_id"],
                "target": c["target_text"],
                "ids": [
                    ids[i] for i in ordering
                ],
                "texts": [
                    texts[i] for i in ordering
                ],
                "lex": [
                    float(scores[i])
                    for i in ordering
                ],
                "gold": c["global_gold"]
            })

        data[split] = entries

        gold_count = sum(
            len(e["gold"])
            for e in entries
        )

        found_count = sum(
            len(
                set(e["ids"]) & set(e["gold"])
            )
            for e in entries
        )

        print(
            f"[POOL] {split}: "
            f"Top-{K} gold coverage="
            f"{found_count}/{gold_count} "
            f"({found_count/max(gold_count, 1):.4f})",
            flush=True
        )

    return data


# ============================================================
# 4. SHARED BGE EMBEDDINGS + CANDIDATE GRAPH
# ============================================================

def build_features(entries):
    unique_texts = dict.fromkeys(
        text
        for split in entries
        for e in entries[split]
        for text in [e["target"]] + e["texts"]
    )

    print(
        "[EMBED] Unique strings:",
        len(unique_texts),
        flush=True
    )

    encoder = SentenceTransformer(
        EMBED_MODEL,
        device=DEVICE
    )

    keys = list(unique_texts)

    vectors = encoder.encode(
        keys,
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    ).astype(np.float32)

    assert vectors.shape[1] == DIM

    lookup = {
        text: i
        for i, text in enumerate(keys)
    }

    result = {}

    for split, group in entries.items():
        n = len(group)

        S = np.zeros(
            (n, K, DIM),
            dtype=np.float32
        )

        T = np.zeros(
            (n, DIM),
            dtype=np.float32
        )

        L = np.zeros(
            (n, K, 2),
            dtype=np.float32
        )

        A = np.zeros(
            (n, K, K),
            dtype=np.float32
        )

        Y = np.zeros(
            (n, K),
            dtype=np.float32
        )

        M = np.zeros(
            (n, K),
            dtype=bool
        )

        for ci, e in enumerate(group):
            count = len(e["ids"])

            T[ci] = vectors[
                lookup[e["target"]]
            ]

            S[ci, :count] = vectors[
                [
                    lookup[text]
                    for text in e["texts"]
                ]
            ]

            M[ci, :count] = True

            L[ci, :count, 0] = np.asarray(
                e["lex"],
                dtype=np.float32
            )

            L[ci, :count, 1] = (
                np.arange(
                    count,
                    dtype=np.float32
                ) / max(count - 1, 1)
            )

            Y[ci, :count] = [
                float(sid in e["gold"])
                for sid in e["ids"]
            ]

            # Candidate graph from text similarity only.
            # No gold provenance edges are used.

            if count > 1:
                similarity = (
                    S[ci, :count]
                    @ S[ci, :count].T
                )

                np.fill_diagonal(
                    similarity,
                    -np.inf
                )

                for i in range(count):
                    neighbors = np.argsort(
                        -similarity[i]
                    )[:min(5, count - 1)]

                    for j in neighbors:
                        if similarity[i, j] >= 0.25:
                            A[ci, i, j] = max(
                                0.0,
                                float(similarity[i, j])
                            )

                subgraph = A[ci, :count, :count]

                subgraph = np.maximum(
                    subgraph,
                    subgraph.T
                )

                row_sums = subgraph.sum(
                    axis=1,
                    keepdims=True
                )

                A[ci, :count, :count] = (
                    subgraph / np.maximum(
                        row_sums,
                        1e-8
                    )
                )

        result[split] = {
            "s": S,
            "t": T,
            "lex": L,
            "adj": A,
            "y": Y,
            "mask": M
        }

        print(
            f"[FEATURES] {split}: "
            f"shape={S.shape}, "
            f"positives={int(Y.sum())}",
            flush=True
        )

    return result


# ============================================================
# 5. FEATURE CACHE
# ============================================================

def get_features(groups):
    data_hash = hashlib.sha256(
        DATA.read_bytes()
    ).hexdigest()

    split_hash = hashlib.sha256(
        SPLIT.read_bytes()
    ).hexdigest()

    signature = hashlib.sha256(
        (
            data_hash
            + split_hash
            + str(K)
            + EMBED_MODEL
            + "|v1"
        ).encode()
    ).hexdigest()

    if CACHE.exists():
        with np.load(
            CACHE,
            allow_pickle=False
        ) as saved:

            if (
                str(saved["signature"].item())
                == signature
            ):
                print(
                    "[CACHE] Loading existing features",
                    flush=True
                )

                return {
                    split: {
                        key: saved[
                            f"{split}_{key}"
                        ]
                        for key in (
                            "s", "t", "lex",
                            "adj", "y", "mask"
                        )
                    }
                    for split in (
                        "train", "val", "test"
                    )
                }

        print(
            "[CACHE] Signature changed; rebuilding",
            flush=True
        )

    entries = shortlist(groups)
    arrays = build_features(entries)

    flattened = {
        "signature": np.asarray(signature)
    }

    for split, data in arrays.items():
        for key, value in data.items():
            flattened[
                f"{split}_{key}"
            ] = value

    np.savez_compressed(
        CACHE,
        **flattened
    )

    print(
        "[CACHE] Saved:",
        CACHE,
        flush=True
    )

    return arrays


# ============================================================
# 6. INDEPENDENT MLP VS CANDIDATE-GRAPH GNN
# ============================================================

class Predictor(nn.Module):
    def __init__(self, graph=False):
        super().__init__()

        self.graph = graph

        self.encoder = nn.Sequential(
            nn.Linear(DIM * 4 + 2, 128),
            nn.ReLU(),
            nn.Dropout(0.15)
        )

        if graph:
            self.self_layer = nn.Linear(
                128, 128
            )

            self.neighbor_layer = nn.Linear(
                128, 128
            )

        self.output = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, s, t, lex, adj):
        t = t[:, None, :].expand_as(s)

        x = torch.cat(
            [
                s,
                t,
                torch.abs(s - t),
                s * t,
                lex
            ],
            dim=-1
        )

        h = self.encoder(x)

        if self.graph:
            neighbor_messages = torch.bmm(
                adj, h
            )

            h = torch.relu(
                self.self_layer(h)
                + self.neighbor_layer(
                    neighbor_messages
                )
            )

        return self.output(h).squeeze(-1)


def tensors(data, indices):
    return tuple(
        torch.from_numpy(
            data[key][indices]
        ).to(DEVICE)
        for key in (
            "s", "t", "lex",
            "adj", "y", "mask"
        )
    )


@torch.no_grad()
def predict(model, data):
    model.eval()

    scores = []

    for start in range(
        0,
        len(data["y"]),
        BATCH
    ):
        indices = np.arange(
            start,
            min(
                start + BATCH,
                len(data["y"])
            )
        )

        s, t, lex, adj, y, mask = tensors(
            data,
            indices
        )

        probability = torch.sigmoid(
            model(s, t, lex, adj)
        )

        scores.append(
            probability.cpu().numpy()
        )

    return np.concatenate(scores)


# ============================================================
# 7. TRAINING
# ============================================================

def train(model, data, val, name):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.001
    )

    positives = float(
        data["y"].sum()
    )

    negatives = float(
        data["mask"].sum() - positives
    )

    positive_weight = min(
        20.0,
        max(
            1.0,
            negatives / max(positives, 1)
        )
    )

    criterion = nn.BCEWithLogitsLoss(
        reduction="none",
        pos_weight=torch.tensor(
            positive_weight,
            device=DEVICE
        )
    )

    best_ap = -1
    best_state = None
    patience = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()

        order = np.random.permutation(
            len(data["y"])
        )

        losses = []

        for start in range(
            0,
            len(order),
            BATCH
        ):
            indices = order[
                start:start + BATCH
            ]

            s, t, lex, adj, y, mask = tensors(
                data,
                indices
            )

            logits = model(
                s, t, lex, adj
            )

            loss_matrix = criterion(
                logits, y
            )

            loss = (
                (loss_matrix * mask).sum()
                / mask.sum().clamp(min=1)
            )

            optimizer.zero_grad()
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            losses.append(
                float(loss.detach())
            )

        val_scores = predict(
            model, val
        )

        val_mask = val["mask"]
        val_y = val["y"]

        val_ap = average_precision_score(
            val_y[val_mask],
            val_scores[val_mask]
        )

        print(
            f"[TRAIN {name}] "
            f"epoch={epoch:02d} "
            f"loss={np.mean(losses):.4f} "
            f"val_AP={val_ap:.4f}",
            flush=True
        )

        if val_ap > best_ap + 1e-5:
            best_ap = val_ap

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience = 0

        else:
            patience += 1

            if patience >= 4:
                break

    model.load_state_dict(
        best_state
    )

    torch.save(
        {
            "model": name,
            "state_dict": best_state,
            "val_ap": best_ap
        },
        OUT / f"trove_e7g_{name}.pt"
    )

    return model


# ============================================================
# 8. SOURCE SET SELECTION
# ============================================================

def select(
    scores,
    mask,
    threshold,
    max_parents
):
    outputs = []

    for i in range(len(scores)):
        indices = np.where(
            mask[i]
            & (scores[i] >= threshold)
        )[0]

        indices = sorted(
            indices,
            key=lambda j: (
                -float(scores[i, j]),
                j
            )
        )[:max_parents]

        outputs.append(
            set(indices)
        )

    return outputs


# ============================================================
# 9. FULL GOLD EVALUATION
# ============================================================

def evaluate_full(
    scores,
    data,
    cases,
    candidate_ids,
    threshold,
    max_parents
):
    predictions = select(
        scores,
        data["mask"],
        threshold,
        max_parents
    )

    tp = fp = fn = 0
    exact_all = 0
    exact_nonempty = 0
    nonempty_count = 0

    relation_total = Counter()
    relation_hit = Counter()

    rows = []

    for i, (case, selected_indices) in enumerate(
        zip(cases, predictions)
    ):
        ids = candidate_ids[i]

        predicted = {
            ids[j]
            for j in selected_indices
        }

        gold = set(
            case["global_gold"]
        )

        a = len(predicted & gold)
        b = len(predicted - gold)
        c = len(gold - predicted)

        tp += a
        fp += b
        fn += c

        correct = int(
            predicted == gold
        )

        exact_all += correct

        if gold:
            nonempty_count += 1
            exact_nonempty += correct

        # Rank only valid candidate positions.
        valid = np.where(
            data["mask"][i]
        )[0]

        ordering = sorted(
            valid,
            key=lambda j: (
                -float(scores[i, j]),
                ids[j]
            )
        )

        top5 = {
            ids[j]
            for j in ordering[:5]
        }

        for sid, relation in (
            case["global_gold"].items()
        ):
            relation_total[relation] += 1

            relation_hit[relation] += int(
                sid in top5
            )

        rows.append({
            "case_id": case["case_id"],
            "gold_count": len(gold),
            "predicted_count": len(predicted),
            "tp": a,
            "fp": b,
            "fn": c,
            "set_exact": correct
        })

    mask = data["mask"]
    y = data["y"]
    p = scores

    result = {
        "AP_top30": average_precision_score(
            y[mask],
            p[mask]
        ),
        "precision": tp / max(
            1, tp + fp
        ),
        "recall": tp / max(
            1, tp + fn
        ),
        "edge_f1": (
            2 * tp
            / max(1, 2 * tp + fp + fn)
        ),
        "set_exact": (
            exact_all / len(cases)
        ),
        "set_exact_nonempty": (
            exact_nonempty / max(
                1, nonempty_count
            )
        ),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "threshold": threshold,
        "max_parents": max_parents
    }

    relations = []

    for relation, count in sorted(
        relation_total.items()
    ):
        relations.append({
            "relation": relation,
            "gold_links": count,
            "found_at_5": relation_hit[relation],
            "recall_at_5": (
                relation_hit[relation] / count
            )
        })

    return (
        result,
        pd.DataFrame(rows),
        relations
    )


# ============================================================
# 10. MAIN EXPERIMENT
# ============================================================

def main():
    groups = load()

    audit(groups)

    arrays = get_features(groups)

    # Recreate exact TF-IDF shortlist IDs.
    # Verify alignment against cached gold labels.
    lists = shortlist(groups)

    for split in ("train", "val", "test"):
        assert len(lists[split]) == len(
            arrays[split]["y"]
        )

        for i, entry in enumerate(
            lists[split]
        ):
            expected = np.asarray(
                [
                    float(sid in entry["gold"])
                    for sid in entry["ids"]
                ]
            )

            actual = arrays[split]["y"][
                i, :len(expected)
            ]

            assert np.array_equal(
                actual,
                expected
            ), (
                f"Cached label mismatch: "
                f"{split} case {i}"
            )

    summary = []
    relation_records = []

    experiments = [
        ("independent_mlp", False),
        ("candidate_gnn", True)
    ]

    for name, use_graph in experiments:
        torch.manual_seed(SEED)
        np.random.seed(SEED)

        model = Predictor(
            graph=use_graph
        ).to(DEVICE)

        model = train(
            model,
            arrays["train"],
            arrays["val"],
            name
        )

        val_scores = predict(
            model,
            arrays["val"]
        )

        val_mask = arrays["val"]["mask"]

        candidate_thresholds = np.unique(
            np.quantile(
                val_scores[val_mask],
                np.linspace(
                    0.40, 0.999, 60
                )
            )
        )

        best = None

        # Validation only:
        # Optimize nonempty exact accuracy,
        # tie-break by edge F1.

        val_candidate_ids = [
            entry["ids"]
            for entry in lists["val"]
        ]

        for threshold in candidate_thresholds:
            for cap in (1, 2, 3, 4, 5):
                stats, _, _ = evaluate_full(
                    val_scores,
                    arrays["val"],
                    groups["val"],
                    val_candidate_ids,
                    float(threshold),
                    cap
                )

                objective = (
                    stats["set_exact_nonempty"],
                    stats["edge_f1"],
                    -cap,
                    float(threshold)
                )

                if (
                    best is None
                    or objective > best[0]
                ):
                    best = (
                        objective,
                        float(threshold),
                        cap
                    )

        _, threshold, cap = best

        print(
            f"[VAL SELECT] {name} "
            f"threshold={threshold:.6f} "
            f"max_parents={cap}",
            flush=True
        )

        test_scores = predict(
            model,
            arrays["test"]
        )

        test_candidate_ids = [
            entry["ids"]
            for entry in lists["test"]
        ]

        stats, details, relations = evaluate_full(
            test_scores,
            arrays["test"],
            groups["test"],
            test_candidate_ids,
            threshold,
            cap
        )

        summary.append({
            "method": name,
            **stats
        })

        details.to_csv(
            OUT / f"trove_e7g_{name}_details.csv",
            index=False
        )

        relation_records.extend([
            {
                "method": name,
                **record
            }
            for record in relations
        ])

        print(
            f"[TEST] {name}: "
            f"AP30={stats['AP_top30']:.4f} "
            f"F1={stats['edge_f1']:.4f} "
            f"NonemptyExact="
            f"{stats['set_exact_nonempty']:.4f}",
            flush=True
        )

    summary_df = pd.DataFrame(
        summary
    )

    relations_df = pd.DataFrame(
        relation_records
    )

    summary_df.to_csv(
        OUT / "trove_e7g_summary.csv",
        index=False
    )

    relations_df.to_csv(
        OUT / "trove_e7g_relations.csv",
        index=False
    )

    print(
        "\n========== E7-G FINAL SUMMARY ==========",
        flush=True
    )

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        ),
        flush=True
    )

    print(
        "\n========== RELATION RECALL@5 ==========",
        flush=True
    )

    print(
        relations_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        ),
        flush=True
    )

    print(
        "\n[DONE] E7-G completed",
        flush=True
    )


if __name__ == "__main__":
    main()
