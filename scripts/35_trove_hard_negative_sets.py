#!/usr/bin/env python3
import os
import json
import copy
import random
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SCRIPTS = ROOT / "scripts"
DATA = ROOT / "data/processed/trove_multi_en_aligned.json"
SPLIT = OUT / "trove_e7m_leakage_connected_split.json"
CACHE = OUT / "trove_e7m_clean_features.npz"

SEEDS = [11, 22, 33, 44, 55]
METHODS = ["edge_count", "hard_negative_set"]
POOL = 30
MAX_COUNT = 8
TOP_CANDIDATES = 15
EPOCHS = 18
PATIENCE = 4
BATCH_SIZE = 32
BOOTSTRAPS = 1500
DEVICE = "cpu"

torch.set_num_threads(min(4, os.cpu_count() or 1))
OUT.mkdir(parents=True, exist_ok=True)


def log(*args):
    print(*args, flush=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_external_module(name, filename):
    spec = importlib.util.spec_from_file_location(
        name, SCRIPTS / filename
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_data():
    for path in [DATA, SPLIT, CACHE]:
        if not path.exists():
            raise FileNotFoundError(path)

    source_cases = json.loads(
        DATA.read_text(encoding="utf-8")
    )

    # E7-M constructed its new split from the original
    # train -> val -> test ordering, not raw JSON ordering.
    original_spec_path = (
        OUT / "trove_group_split.json"
    )

    original_spec = json.loads(
        original_spec_path.read_text(encoding="utf-8")
    )

    ordered_cases = []

    for original_split in ["train", "val", "test"]:
        original_ids = set(
            original_spec[original_split]["case_ids"]
        )

        ordered_cases.extend([
            case for case in source_cases
            if case["case_id"] in original_ids
        ])

    assert len(ordered_cases) == len(source_cases)
    assert len({
        case["case_id"] for case in ordered_cases
    }) == len(source_cases)

    split_spec = json.loads(
        SPLIT.read_text(encoding="utf-8")
    )

    groups = {}

    for split in ["train", "val", "test"]:
        wanted = set(split_spec[split]["case_ids"])

        groups[split] = [
            case for case in ordered_cases
            if case["case_id"] in wanted
        ]

        assert len(groups[split]) == len(wanted)

    all_ids = [
        set(split_spec[s]["case_ids"])
        for s in ["train", "val", "test"]
    ]

    assert not (all_ids[0] & all_ids[1])
    assert not (all_ids[0] & all_ids[2])
    assert not (all_ids[1] & all_ids[2])

    with np.load(CACHE, allow_pickle=False) as z:
        features = {
            split: {
                key: z[f"{split}_{key}"].copy()
                for key in [
                    "s", "t", "lex",
                    "adj", "y", "mask"
                ]
            }
            for split in groups
        }

    # E7-M cache does not contain a split signature.
    # Reconstruct candidate IDs and verify labels.
    G = load_external_module(
        "e7g_checker",
        "31_trove_graph_ablation.py"
    )

    log("[AUDIT] Reconstructing E7-M candidate pools")
    entries = G.shortlist(groups)

    for split in groups:
        data = features[split]
        assert len(data["y"]) == len(groups[split])

        for i, case in enumerate(groups[split]):
            entry = entries[split][i]

            assert entry["case_id"] == case["case_id"]

            expected = np.array([
                float(source_id in case["global_gold"])
                for source_id in entry["ids"]
            ])

            cached = data["y"][i, :len(expected)]

            if not np.array_equal(expected, cached):
                raise RuntimeError(
                    "E7-M cache alignment mismatch: "
                    + str(case["case_id"])
                )

            assert int(data["mask"][i].sum()) == len(
                entry["ids"]
            )

        log(
            f"[DATA] {split}: "
            f"cases={len(groups[split])}, "
            f"gold={sum(len(c['global_gold']) for c in groups[split])}, "
            f"reachable={int(data['y'].sum())}"
        )

    return groups, features


class SetReasoner(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(embedding_dim * 4 + 2, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
        )

        self.edge_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        self.count_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, MAX_COUNT + 1),
        )

        # Same set head exists in both models.
        # Only hard_negative_set trains it.
        self.set_head = nn.Sequential(
            nn.Linear(128 * 3 + 2, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, source, target, lex, mask):
        repeated_target = (
            target[:, None, :].expand_as(source)
        )

        x = torch.cat([
            source,
            repeated_target,
            torch.abs(source - repeated_target),
            source * repeated_target,
            lex,
        ], dim=-1)

        h = self.encoder(x)
        h = h * mask.unsqueeze(-1)

        edge_logits = (
            self.edge_head(h).squeeze(-1)
        )

        all_mean = (
            h.sum(dim=1)
            / mask.sum(
                dim=1, keepdim=True
            ).clamp(min=1)
        )

        count_logits = self.count_head(all_mean)
        return edge_logits, count_logits, h

    def set_components(
        self,
        source,
        h,
        edge_logits,
        count_logits,
        valid_mask,
        candidate_sets,
    ):
        """
        candidate_sets: [num_sets, 30] float tensor.
        Returns edge sum, count log probability,
        learned set compatibility.
        """

        sets = candidate_sets.float()
        counts = sets.sum(dim=1)

        selected_mean = (
            sets @ h
        ) / counts[:, None].clamp(min=1)

        full_mean = (
            h * valid_mask[:, None]
        ).sum(dim=0) / valid_mask.sum().clamp(min=1)

        full_mean = full_mean.unsqueeze(0).expand(
            len(sets), -1
        )

        similarities = source @ source.T

        pair_masks = (
            sets[:, :, None]
            * sets[:, None, :]
        )

        pair_sum = (
            pair_masks * similarities.unsqueeze(0)
        ).sum(dim=(1, 2)) - counts

        pair_count = counts * (counts - 1)

        pair_mean = (
            pair_sum
            / pair_count.clamp(min=1)
        )

        pair_mean = torch.where(
            counts >= 2,
            pair_mean,
            torch.zeros_like(pair_mean)
        )

        representation = torch.cat([
            selected_mean,
            full_mean,
            torch.abs(selected_mean - full_mean),
            (counts / MAX_COUNT)[:, None],
            pair_mean[:, None],
        ], dim=1)

        set_bonus = (
            self.set_head(representation)
            .squeeze(-1)
        )

        edge_sum = sets @ edge_logits

        count_ids = counts.long().clamp(
            max=MAX_COUNT
        )

        count_logp = F.log_softmax(
            count_logits, dim=-1
        )[count_ids]

        return edge_sum, count_logp, set_bonus


def batch_tensors(data, indices):
    source = torch.tensor(
        data["s"][indices], dtype=torch.float32
    )
    target = torch.tensor(
        data["t"][indices], dtype=torch.float32
    )
    lex = torch.tensor(
        data["lex"][indices], dtype=torch.float32
    )
    mask = torch.tensor(
        data["mask"][indices], dtype=torch.bool
    )
    labels = torch.tensor(
        data["y"][indices], dtype=torch.float32
    )
    return source, target, lex, mask, labels


def negative_sets(gold, logits, valid, rng):
    """
    Four hard-negative operations.
    Gold must be a fully observed source set.
    """

    positives = set(np.where(gold > 0.5)[0])
    available = set(np.where(valid)[0])
    outsiders = available - positives

    ranked_outside = sorted(
        outsiders,
        key=lambda j: -float(logits[j])
    )

    negatives = []

    if positives:
        # Remove a required parent.
        remove = min(
            positives,
            key=lambda j: float(logits[j])
        )
        negatives.append(positives - {remove})

    if ranked_outside:
        # Add a plausible but incorrect parent.
        negatives.append(
            positives | {ranked_outside[0]}
        )

    if positives and ranked_outside:
        # Replace a true parent with a hard false parent.
        remove = min(
            positives,
            key=lambda j: float(logits[j])
        )
        negatives.append(
            (positives - {remove})
            | {ranked_outside[0]}
        )

    # Same-cardinality hard negative.
    if positives and ranked_outside:
        ordered = sorted(
            available,
            key=lambda j: -float(logits[j])
        )
        k = len(positives)

        wrong = set(ordered[:k])

        if wrong == positives:
            wrong = (
                positives
                - {next(iter(positives))}
            ) | {ranked_outside[0]}

        negatives.append(wrong)

    # Randomized additional corruption.
    if len(available) > 1:
        for _ in range(3):
            wrong = set(positives)

            if wrong and rng.random() < 0.7:
                wrong.remove(
                    rng.choice(sorted(wrong))
                )

            outside = sorted(available - wrong)

            if outside:
                wrong.add(rng.choice(outside))

            negatives.append(wrong)

    unique = []
    seen = {tuple(sorted(positives))}

    for subset in negatives:
        key = tuple(sorted(subset))

        if key not in seen:
            seen.add(key)
            unique.append(subset)

    return unique[:6]


def make_masks(subsets, n=POOL):
    x = np.zeros(
        (len(subsets), n), dtype=np.float32
    )
    for i, subset in enumerate(subsets):
        for j in subset:
            x[i, j] = 1.0
    return torch.from_numpy(x)


def train_model(method, seed, groups, features):
    seed_all(seed)

    train = features["train"]
    val = features["val"]

    model = SetReasoner(
        train["s"].shape[-1]
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.001
    )

    positives = float(train["y"].sum())
    negatives = float(
        train["mask"].sum() - positives
    )

    pos_weight = min(
        20.0,
        max(1.0, negatives / max(positives, 1))
    )

    bce = nn.BCEWithLogitsLoss(
        reduction="none",
        pos_weight=torch.tensor(pos_weight)
    )

    rng = np.random.default_rng(seed)
    best_ap = -1.0
    best_state = None
    best_epoch = 0
    patience = 0

    full_counts = np.array([
        len(c["global_gold"])
        for c in groups["train"]
    ])

    for epoch in range(1, EPOCHS + 1):
        model.train()
        permutation = rng.permutation(
            len(train["y"])
        )

        epoch_losses = []

        for start in range(
            0, len(permutation), BATCH_SIZE
        ):
            indices = permutation[
                start:start + BATCH_SIZE
            ]

            source, target, lex, mask, labels = (
                batch_tensors(train, indices)
            )

            edge, count, h = model(
                source, target, lex, mask
            )

            edge_loss = (
                (bce(edge, labels) * mask)
                .sum()
                / mask.sum().clamp(min=1)
            )

            count_labels = labels.sum(
                dim=1
            ).long().clamp(max=MAX_COUNT)

            count_loss = F.cross_entropy(
                count, count_labels
            )

            loss = edge_loss + 0.4 * count_loss

            if method == "hard_negative_set":
                ranking_losses = []

                for b, original_index in enumerate(
                    indices
                ):
                    gold_count = int(
                        full_counts[original_index]
                    )

                    reachable = int(
                        labels[b].sum().item()
                    )

                    # Exclude incomplete-gold examples
                    # from set-ranking supervision.
                    if (
                        gold_count != reachable
                        or gold_count > MAX_COUNT
                    ):
                        continue

                    score_np = (
                        edge[b].detach().numpy()
                    )

                    gold_np = (
                        labels[b].detach().numpy()
                    )

                    valid_np = (
                        mask[b].detach().numpy()
                    )

                    negatives_for_case = negative_sets(
                        gold_np,
                        score_np,
                        valid_np,
                        rng
                    )

                    if not negatives_for_case:
                        continue

                    positive_set = set(
                        np.where(gold_np > 0.5)[0]
                    )

                    masks = make_masks(
                        [positive_set]
                        + negatives_for_case
                    )

                    e, c, bonus = model.set_components(
                        source[b],
                        h[b],
                        edge[b],
                        count[b],
                        mask[b],
                        masks,
                    )

                    joint = e + 0.6*c + bonus

                    # Positive set is at index zero.
                    ranking_losses.append(
                        F.softplus(
                            0.5
                            + joint[1:]
                            - joint[0]
                        ).mean()
                    )

                if ranking_losses:
                    loss = (
                        loss
                        + 0.3 * torch.stack(
                            ranking_losses
                        ).mean()
                    )

            optimizer.zero_grad()
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()
            epoch_losses.append(
                float(loss.item())
            )

        val_edge, _ = infer_logits(model, val)

        valid = val["mask"]

        val_ap = average_precision_score(
            val["y"][valid],
            1/(1+np.exp(-np.clip(
                val_edge[valid], -30, 30
            )))
        )

        log(
            f"[TRAIN] {method} seed={seed} "
            f"epoch={epoch:02d} "
            f"loss={np.mean(epoch_losses):.4f} "
            f"valAP={val_ap:.4f}"
        )

        if val_ap > best_ap + 1e-5:
            best_ap = val_ap
            best_epoch = epoch
            best_state = copy.deepcopy(
                model.state_dict()
            )
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break

    model.load_state_dict(best_state)

    torch.save({
        "method": method,
        "seed": seed,
        "best_epoch": best_epoch,
        "val_ap": best_ap,
        "state_dict": best_state,
    }, OUT / (
        f"trove_e7n_{method}_seed{seed}.pt"
    ))

    return model, best_ap, best_epoch


@torch.no_grad()
def infer_logits(model, data):
    model.eval()
    edges = []
    counts = []

    for start in range(
        0, len(data["y"]), BATCH_SIZE
    ):
        indices = np.arange(
            start,
            min(start+BATCH_SIZE, len(data["y"]))
        )

        s, t, lex, mask, _ = batch_tensors(
            data, indices
        )

        e, c, _ = model(
            s, t, lex, mask
        )

        edges.append(e.numpy())
        counts.append(c.numpy())

    return np.concatenate(edges), np.concatenate(counts)


def candidate_sets(edge_logits, valid):
    """
    Beam-like candidate enumeration:
    Top-k sets plus one-swap alternatives.
    Uses predicted scores only, never gold.
    """
    valid_ids = np.where(valid)[0]
    ordered = sorted(
        valid_ids,
        key=lambda j: (
            -float(edge_logits[j]), j
        )
    )

    ordered = ordered[:TOP_CANDIDATES]

    sets = {tuple()}

    for k in range(
        1, min(MAX_COUNT, len(ordered)) + 1
    ):
        base = tuple(sorted(ordered[:k]))
        sets.add(base)

        for remove in ordered[:k]:
            for add in ordered[k:]:
                changed = set(base)
                changed.remove(remove)
                changed.add(add)

                sets.add(
                    tuple(sorted(changed))
                )

    return sorted(
        sets,
        key=lambda v: (len(v), v)
    )


@torch.no_grad()
def precompute_sets(model, data):
    """
    Compute candidate-set score components once.
    Validation tuning never reruns the network.
    """
    model.eval()
    records = []

    for i in range(len(data["y"])):
        source, target, lex, mask, _ = (
            batch_tensors(data, [i])
        )

        edge, count, hidden = model(
            source, target, lex, mask
        )

        possibilities = candidate_sets(
            edge[0].numpy(),
            mask[0].numpy()
        )

        masks = make_masks(possibilities)

        e, c, bonus = model.set_components(
            source[0],
            hidden[0],
            edge[0],
            count[0],
            mask[0],
            masks,
        )

        records.append({
            "sets": possibilities,
            "edge": e.numpy(),
            "count": c.numpy(),
            "bonus": bonus.numpy(),
            "sizes": np.array([
                len(subset)
                for subset in possibilities
            ]),
        })

        if (i+1) % 100 == 0:
            log(
                f"[SET INFERENCE] "
                f"{i+1}/{len(data['y'])}"
            )

    return records


def select_records(records, beta, gamma, cap):
    predictions = np.zeros(
        (len(records), POOL), dtype=bool
    )

    for i, row in enumerate(records):
        scores = (
            row["edge"]
            + beta*row["count"]
            + gamma*row["bonus"]
        )

        eligible = np.where(
            row["sizes"] <= cap
        )[0]

        best = eligible[
            int(np.argmax(scores[eligible]))
        ]

        predictions[i, list(
            row["sets"][best]
        )] = True

    return predictions


def evaluate(predictions, data, cases):
    gold_count = np.array([
        len(c["global_gold"])
        for c in cases
    ])

    y = data["y"].astype(bool)
    mask = data["mask"]

    predictions = predictions & mask

    tp = (predictions & y).sum(axis=1)
    fp = (predictions & ~y).sum(axis=1)
    fn = gold_count - tp

    TP = int(tp.sum())
    FP = int(fp.sum())
    FN = int(fn.sum())

    exact = (fp == 0) & (fn == 0)
    nonempty = gold_count > 0

    reachable = y.sum(axis=1)
    fully_covered = reachable == gold_count

    def safe_mean(x):
        return float(x.mean()) if len(x) else 0.0

    return {
        "edge_f1": (
            2*TP/max(1, 2*TP+FP+FN)
        ),
        "precision": TP/max(1, TP+FP),
        "recall": TP/max(1, TP+FN),
        "set_exact": safe_mean(exact),
        "nonempty_exact": safe_mean(
            exact[nonempty]
        ),
        "fully_covered_exact": safe_mean(
            exact[fully_covered]
        ),
        "fully_covered_nonempty_exact": safe_mean(
            exact[fully_covered & nonempty]
        ),
        "tp": TP,
        "fp": FP,
        "fn": FN,
    }, pd.DataFrame({
        "case_id": [
            c["case_id"] for c in cases
        ],
        "document_id": [
            str(c["document_id"]) for c in cases
        ],
        "gold_count": gold_count,
        "reachable": reachable,
        "predicted_count": predictions.sum(axis=1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "exact": exact.astype(int),
        "fully_covered": fully_covered.astype(int),
    })


def tune_val(records, data, cases, method):
    gammas = (
        [0.0]
        if method == "edge_count"
        else [0.0, 0.5, 1.0, 2.0]
    )

    best = None

    for beta in [0.0, 0.5, 1.0, 2.0]:
        for gamma in gammas:
            for cap in [5, 8]:
                pred = select_records(
                    records, beta, gamma, cap
                )

                result, _ = evaluate(
                    pred, data, cases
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
                        beta,
                        gamma,
                        cap,
                        result,
                    )

    return {
        "beta": best[1],
        "gamma": best[2],
        "cap": best[3],
        "val_metrics": best[4],
    }


def summarize_bootstrap(details):
    """
    Paired document-cluster bootstrap for two models,
    averaging seed-specific metrics within each draw.
    """

    test_docs = sorted(
        details["document_id"].unique()
    )

    lookup = {}

    for method in METHODS:
        for seed in SEEDS:
            frame = details[
                (details["method"] == method)
                & (details["seed"] == seed)
            ]

            lookup[(method, seed)] = {
                doc: frame[
                    frame["document_id"] == doc
                ]
                for doc in test_docs
            }

    rng = np.random.default_rng(20261109)
    samples = [test_docs] + [
        list(rng.choice(
            test_docs,
            len(test_docs),
            replace=True
        ))
        for _ in range(BOOTSTRAPS)
    ]

    def metric(frame, name):
        if name in [
            "nonempty_exact",
            "fully_covered_nonempty_exact"
        ]:
            chosen = frame[
                frame["gold_count"] > 0
            ]

            if name.startswith("fully"):
                chosen = chosen[
                    chosen["fully_covered"] == 1
                ]

            return (
                float(chosen["exact"].mean())
                if len(chosen) else np.nan
            )

        TP = frame["tp"].sum()
        FP = frame["fp"].sum()
        FN = frame["fn"].sum()

        return float(
            2*TP/max(1, 2*TP+FP+FN)
        )

    rows = []

    for metric_name in [
        "edge_f1",
        "nonempty_exact",
        "fully_covered_nonempty_exact",
    ]:
        differences = []

        for sampled in samples:
            means = {}

            for method in METHODS:
                seed_values = []

                for seed in SEEDS:
                    sampled_frame = pd.concat([
                        lookup[(method, seed)][doc]
                        for doc in sampled
                    ], ignore_index=True)

                    seed_values.append(
                        metric(
                            sampled_frame,
                            metric_name
                        )
                    )

                means[method] = np.nanmean(
                    seed_values
                )

            differences.append(
                means["hard_negative_set"]
                - means["edge_count"]
            )

        values = np.array(differences)

        valid = values[1:][
            np.isfinite(values[1:])
        ]

        low, high = np.quantile(
            valid, [0.025, 0.975]
        )

        rows.append({
            "metric": metric_name,
            "delta_set_minus_baseline": values[0],
            "ci95_low": low,
            "ci95_high": high,
            "ci_excludes_zero": bool(
                low > 0 or high < 0
            ),
            "documents": len(test_docs),
            "bootstrap_reps": BOOTSTRAPS,
        })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUT / "trove_e7n_paired_bootstrap.csv",
        index=False
    )

    return result


def main():
    log("========== E7-N HARD NEGATIVE SET REASONING ==========")

    groups, features = load_data()

    results = []
    all_details = []

    for seed in SEEDS:
        for method in METHODS:
            log(
                f"\n========== {method} SEED={seed} =========="
            )

            model, val_ap, epoch = train_model(
                method, seed, groups, features
            )

            log("[VAL] Generating candidate sets")
            val_records = precompute_sets(
                model, features["val"]
            )

            chosen = tune_val(
                val_records,
                features["val"],
                groups["val"],
                method,
            )

            log(
                "[VAL SELECT]",
                method,
                "beta=", chosen["beta"],
                "gamma=", chosen["gamma"],
                "cap=", chosen["cap"],
                "nonempty_exact=",
                round(
                    chosen["val_metrics"]["nonempty_exact"],
                    4
                )
            )

            log("[TEST] Generating candidate sets")
            test_records = precompute_sets(
                model, features["test"]
            )

            test_predictions = select_records(
                test_records,
                chosen["beta"],
                chosen["gamma"],
                chosen["cap"],
            )

            stats, details = evaluate(
                test_predictions,
                features["test"],
                groups["test"],
            )

            test_edge, _ = infer_logits(
                model, features["test"]
            )

            valid = features["test"]["mask"]

            scores = 1/(1+np.exp(
                -np.clip(
                    test_edge[valid],
                    -30, 30
                )
            ))

            ap = average_precision_score(
                features["test"]["y"][valid],
                scores
            )

            results.append({
                "method": method,
                "seed": seed,
                "best_epoch": epoch,
                "val_AP": val_ap,
                "test_AP_top30": ap,
                "beta": chosen["beta"],
                "gamma": chosen["gamma"],
                "max_parents": chosen["cap"],
                **stats,
            })

            details.insert(0, "method", method)
            details.insert(1, "seed", seed)

            all_details.append(details)

            pd.DataFrame(results).to_csv(
                OUT / "trove_e7n_seed_results.csv",
                index=False
            )

            pd.concat(
                all_details,
                ignore_index=True
            ).to_csv(
                OUT / "trove_e7n_case_results.csv",
                index=False
            )

            log(
                f"[TEST] {method} seed={seed} "
                f"F1={stats['edge_f1']:.4f} "
                f"NonemptyExact={stats['nonempty_exact']:.4f} "
                f"CoveredExact="
                f"{stats['fully_covered_nonempty_exact']:.4f}"
            )

            del model

    frame = pd.DataFrame(results)
    cases = pd.concat(
        all_details,
        ignore_index=True
    )

    summary = (
        frame.groupby("method", as_index=False)
        .agg(
            AP_top30=("test_AP_top30", "mean"),
            edge_f1=("edge_f1", "mean"),
            nonempty_exact=("nonempty_exact", "mean"),
            fully_covered_nonempty_exact=(
                "fully_covered_nonempty_exact",
                "mean"
            ),
            all_exact=("set_exact", "mean"),
        )
    )

    summary.to_csv(
        OUT / "trove_e7n_summary.csv",
        index=False
    )

    bootstrap = summarize_bootstrap(cases)

    log("\n========== E7-N SUMMARY ==========")
    log(summary.to_string(index=False))

    log("\n========== PAIRED BOOTSTRAP ==========")
    log(bootstrap.to_string(index=False))

    log("\n[DONE] E7-N completed successfully")


if __name__ == "__main__":
    main()
