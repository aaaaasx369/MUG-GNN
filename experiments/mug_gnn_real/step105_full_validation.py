#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import hashlib
import json
import random

from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


GRAPH_MODES = [
    "CLEAN",
    "NO_GRAPH",
    "ATTACK_A",
    "ATTACK_B_UNSEEN",
]

EVIDENCE_MODES = [
    "CLEAN",
    "MISSING",
    "PARTIAL_SPOOF",
    "FULL_SPOOF_UNSEEN",
]

TRAIN_GRAPH = GRAPH_MODES[:3]
TRAIN_EVIDENCE = EVIDENCE_MODES[:3]

METHODS = [
    "M0_TEXT",
    "M1_GRAPH",
    "M2_EVIDENCE",
    "M3_FIXED_50",
    "M4_RELIABILITY_GATE",
    "M5_EDGE_TRUST_GNN",
    "ORACLE_EXPERT_BOUND",
]


def stable_seed(*values):
    raw = "|".join(map(str, values))
    digest = hashlib.sha256(raw.encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**32)


def read_cases(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    cases = {
        r["chain_id"]: r
        for r in rows
    }

    cases = list(cases.values())

    if len(cases) < 10:
        raise RuntimeError(
            "Need at least 10 distinct real-case anchors"
        )

    return cases


def beta_signal(rng, positive):
    if positive:
        return rng.betavariate(4.0, 2.5)
    return rng.betavariate(2.5, 4.0)


def generate_observation(case, rep, graph_mode,
                         evidence_mode, seed):

    case_id = case["chain_id"]

    rng = random.Random(
        stable_seed(seed, case_id, rep, "LATENT")
    )

    gold = rng.randrange(3)

    others = [
        i for i in range(3)
        if i != gold
    ]

    rng.shuffle(others)
    a, b = others

    # Node 0 is the original source.
    # Nodes 1, 2, 3 are candidate origins.
    #
    # Ground-truth causal transmission edges
    # are private and NOT model inputs.

    true_edges = {
        (0, gold + 1),
        (gold + 1, a + 1),
        (gold + 1, b + 1),
    }

    if graph_mode == "CLEAN":
        edges = [
            (0, gold + 1),
            (gold + 1, a + 1),
            (gold + 1, b + 1),
        ]

    elif graph_mode == "ATTACK_A":
        edges = [
            (0, a + 1),
            (a + 1, gold + 1),
            (a + 1, b + 1),
        ]

    elif graph_mode == "ATTACK_B_UNSEEN":
        edges = [
            (0, b + 1),
            (b + 1, a + 1),
            (a + 1, gold + 1),
        ]

    elif graph_mode == "NO_GRAPH":
        edges = []

    else:
        raise ValueError(graph_mode)

    # Observable structural statistics.
    # The model never receives true_edges.

    x_graph = np.zeros((3, 4), np.float32)

    for u, v in edges:
        if u == 0:
            x_graph[v - 1, 0] += 1
        else:
            x_graph[v - 1, 1] += 1
            x_graph[u - 1, 2] += 1

    x_graph[:, 3] = (
        x_graph[:, :3].sum(axis=1) / 3.0
    )

    # Three independent but noisy witness sources.
    #
    # These distributions overlap.
    # Witness scores are not perfect labels.
    #
    # Each candidate has identical claim text.
    # Only observed evidence signals distinguish them.

    x_evidence = np.zeros((3, 6), np.float32)

    if evidence_mode != "MISSING":

        for source in range(3):

            corrupted = (
                (
                    evidence_mode == "PARTIAL_SPOOF"
                    and source == 0
                )
                or evidence_mode == "FULL_SPOOF_UNSEEN"
            )

            r = random.Random(
                stable_seed(
                    seed, case_id, rep,
                    evidence_mode, "NODE", source
                )
            )

            if corrupted:
                audit = r.betavariate(2.5, 4.5)
            else:
                audit = r.betavariate(4.5, 2.5)

            for node in range(3):

                signal = beta_signal(
                    r,
                    (node == gold) ^ corrupted
                )

                x_evidence[node, source] = signal

                x_evidence[
                    node, source + 3
                ] = signal * audit

    edge_indices = np.zeros((3, 2), np.int64)
    edge_features = np.zeros((3, 4), np.float32)
    edge_mask = np.zeros(3, np.float32)
    edge_gold = np.zeros(3, np.float32)

    for j, (u, v) in enumerate(edges):

        edge_indices[j] = [u, v]
        edge_mask[j] = 1.0

        # Only used in TRAINING supervision
        # and held-out evaluation.
        edge_gold[j] = float(
            (u, v) in true_edges
        )

        for source in range(2):

            corrupted = (
                (
                    evidence_mode == "PARTIAL_SPOOF"
                    and source == 0
                )
                or evidence_mode == "FULL_SPOOF_UNSEEN"
            )

            if evidence_mode == "MISSING":
                continue

            r = random.Random(
                stable_seed(
                    seed, case_id, rep,
                    evidence_mode, "EDGE",
                    u, v, source
                )
            )

            witness = beta_signal(
                r,
                bool(edge_gold[j]) ^ corrupted
            )

            if corrupted:
                audit = r.betavariate(2.5, 4.5)
            else:
                audit = r.betavariate(4.5, 2.5)

            edge_features[j, source] = witness
            edge_features[
                j, source + 2
            ] = witness * audit

    return {
        "case_id": case_id,
        "rep": rep,
        "graph_mode": graph_mode,
        "evidence_mode": evidence_mode,
        "gold": gold,
        "x_graph": x_graph,
        "x_evidence": x_evidence,
        "edge_indices": edge_indices,
        "edge_features": edge_features,
        "edge_mask": edge_mask,
        "edge_gold": edge_gold,
    }


def generate_unidentifiable(case, rep, seed):

    # Exact identical observations with
    # three different ground truths.
    #
    # Even an optimal model can achieve
    # at most 1/3 accuracy over each triplet.

    base = generate_observation(
        case, rep, "NO_GRAPH", "MISSING", seed
    )

    for gold in range(3):

        row = base.copy()
        row["gold"] = gold

        row["graph_mode"] = (
            "IDENTICAL_OBSERVATION"
        )

        yield row


def build_dataset(cases, repeats,
                  graph_modes, evidence_modes,
                  seed, offset,
                  add_unidentifiable=False):

    rows = []

    for case in cases:
        for i in range(repeats):
            rep = offset + i

            for g in graph_modes:
                for e in evidence_modes:
                    rows.append(
                        generate_observation(
                            case, rep, g, e, seed
                        )
                    )

            if add_unidentifiable:
                rows.extend(
                    generate_unidentifiable(
                        case, rep, seed
                    )
                )

    return rows


def to_tensors(rows, device):

    fields = {
        "x_graph": torch.float32,
        "x_evidence": torch.float32,
        "edge_indices": torch.long,
        "edge_features": torch.float32,
        "edge_mask": torch.float32,
        "edge_gold": torch.float32,
    }

    result = {}

    for key, dtype in fields.items():

        result[key] = torch.tensor(
            np.stack([r[key] for r in rows]),
            dtype=dtype,
            device=device,
        )

    result["gold"] = torch.tensor(
        [r["gold"] for r in rows],
        dtype=torch.long,
        device=device,
    )

    result["clean_graph"] = torch.tensor(
        [r["graph_mode"] == "CLEAN" for r in rows],
        dtype=torch.bool,
        device=device,
    )

    return result


def select_batch(data, indices):
    return {
        key: value[indices]
        for key, value in data.items()
    }


class MUGTrustNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.graph_expert = nn.Linear(4, 1)

        self.evidence_expert = nn.Sequential(
            nn.Linear(6, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

        self.edge_reliability = nn.Sequential(
            nn.Linear(4, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

        self.trust_gate = nn.Sequential(
            nn.Linear(9, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

        self.gnn_head = nn.Sequential(
            nn.Linear(10, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

    def compute_alpha(
        self, pg, pe, edge_trust,
        edge_features, edge_mask, xe
    ):

        graph_choice = pg.argmax(dim=1)

        evidence_at_graph = pe.gather(
            1, graph_choice[:, None]
        ).squeeze(1)

        graph_present = (
            edge_mask.sum(dim=1) > 0
        ).float()

        evidence_present = (
            xe.abs().sum(dim=(1, 2)) > 0
        ).float()

        mean_trust = (
            edge_trust.sum(dim=1)
            / edge_mask.sum(dim=1).clamp(min=1)
        )

        mean_witness = (
            (
                edge_features[:, :, :2].mean(-1)
                * edge_mask
            ).sum(dim=1)
            / edge_mask.sum(dim=1).clamp(min=1)
        )

        agreement = (
            pg.argmax(dim=1)
            == pe.argmax(dim=1)
        ).float()

        features = torch.stack(
            [
                graph_present,
                evidence_present,
                pg.max(dim=1).values,
                pe.max(dim=1).values,
                evidence_at_graph,
                agreement,
                mean_trust,
                mean_witness,
                graph_present * evidence_present,
            ],
            dim=1,
        )

        return torch.sigmoid(
            self.trust_gate(features).squeeze(-1)
        )

    def forward(self, data):

        xg = data["x_graph"]
        xe = data["x_evidence"]
        edge_idx = data["edge_indices"]
        ef = data["edge_features"]
        mask = data["edge_mask"]

        B = xg.shape[0]

        pg = F.softmax(
            self.graph_expert(xg).squeeze(-1),
            dim=1,
        )

        pe = F.softmax(
            self.evidence_expert(xe).squeeze(-1),
            dim=1,
        )

        edge_logits = (
            self.edge_reliability(ef).squeeze(-1)
        )

        edge_trust = (
            torch.sigmoid(edge_logits) * mask
        )

        # Two rounds of edge-weighted
        # neural message passing.
        #
        # There are four nodes per graph:
        # node 0 is the trusted source;
        # nodes 1,2,3 are candidates.

        h = torch.zeros(
            (B, 4),
            device=xg.device,
        )

        h[:, 0] = 1.0

        source = edge_idx[:, :, 0]
        target = edge_idx[:, :, 1]

        m1 = torch.zeros_like(h)
        m1.scatter_add_(
            1,
            target,
            h.gather(1, source) * edge_trust,
        )

        m2 = torch.zeros_like(h)
        m2.scatter_add_(
            1,
            target,
            m1.gather(1, source) * edge_trust,
        )

        incoming = torch.zeros_like(h)
        incoming.scatter_add_(
            1, target, edge_trust
        )

        outgoing = torch.zeros_like(h)
        outgoing.scatter_add_(
            1, source, edge_trust
        )

        node_features = torch.cat(
            [
                xg,
                m1[:, 1:, None],
                m2[:, 1:, None],
                incoming[:, 1:, None],
                outgoing[:, 1:, None],
                xe[:, :, :2],
            ],
            dim=2,
        )

        assert node_features.shape[-1] == 10

        pgnn = F.softmax(
            self.gnn_head(
                node_features
            ).squeeze(-1),
            dim=1,
        )

        # Keep the stand-alone experts
        # independently trained.
        # Gate training does not rewrite them.

        pg_fixed = pg.detach()
        pe_fixed = pe.detach()

        alpha = self.compute_alpha(
            pg_fixed,
            pe_fixed,
            edge_trust,
            ef,
            mask,
            xe,
        )

        mixed = (
            alpha[:, None] * pg_fixed
            + (1 - alpha[:, None]) * pe_fixed
        )

        mixed_gnn = (
            alpha[:, None] * pgnn
            + (1 - alpha[:, None]) * pe_fixed
        )

        return (
            pg, pe,
            edge_trust, edge_logits,
            alpha,
            mixed, mixed_gnn,
            pgnn,
        )


def train_network(model, data, epochs, seed, device):

    rng = np.random.default_rng(seed)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.006,
        weight_decay=1e-4,
    )

    n = len(data["gold"])

    for epoch in range(epochs):

        order = rng.permutation(n)

        for start in range(0, n, 256):

            indices = torch.as_tensor(
                order[start:start + 256],
                device=device,
            )

            batch = select_batch(
                data, indices
            )

            (
                pg, pe,
                edge_trust, edge_logits,
                alpha, mixed, mixed_gnn, pgnn,
            ) = model(batch)

            gold = batch["gold"]
            index = torch.arange(
                len(gold), device=device
            )

            loss_evidence = -torch.log(
                pe[index, gold].clamp(min=1e-7)
            ).mean()

            clean = batch["clean_graph"]

            if clean.any():
                loss_graph = -torch.log(
                    pg[clean].gather(
                        1, gold[clean, None]
                    ).clamp(min=1e-7)
                ).mean()
            else:
                loss_graph = loss_evidence * 0

            # Edge-level reliability supervision.
            # edge_gold is used only for TRAINING.

            edge_bce = F.binary_cross_entropy_with_logits(
                edge_logits,
                batch["edge_gold"],
                reduction="none",
            )

            loss_reliability = (
                (edge_bce * batch["edge_mask"]).sum()
                / batch["edge_mask"].sum().clamp(min=1)
            )

            loss_fusion = -torch.log(
                mixed[index, gold].clamp(min=1e-7)
            ).mean()

            loss_gnn = -torch.log(
                mixed_gnn[index, gold].clamp(min=1e-7)
            ).mean()

            # Training-only reliability teacher:
            # prefer the expert with smaller
            # supervised origin log-loss.

            with torch.no_grad():

                lg = -torch.log(
                    pg[index, gold].clamp(min=1e-7)
                )

                le = -torch.log(
                    pe[index, gold].clamp(min=1e-7)
                )

                teacher_alpha = torch.sigmoid(
                    (le - lg) / 0.4
                )

            loss_gate = F.binary_cross_entropy(
                alpha,
                teacher_alpha,
            )

            # Adaptive gradient-norm balancing
            # between independent experts.

            graph_grad = torch.autograd.grad(
                loss_graph,
                model.graph_expert.parameters(),
                retain_graph=True,
            )

            evidence_grad = torch.autograd.grad(
                loss_evidence,
                model.evidence_expert.parameters(),
                retain_graph=True,
            )

            graph_norm = torch.sqrt(
                sum(
                    g.detach().square().sum()
                    for g in graph_grad
                ) + 1e-12
            )

            evidence_norm = torch.sqrt(
                sum(
                    g.detach().square().sum()
                    for g in evidence_grad
                ) + 1e-12
            )

            balance = torch.sqrt(
                evidence_norm / graph_norm
            ).clamp(0.25, 4.0)

            loss = (
                0.5 * balance * loss_graph
                + 0.5 / balance * loss_evidence
                + loss_fusion
                + 0.6 * loss_gnn
                + 0.35 * loss_reliability
                + 0.15 * loss_gate
            )

            optimizer.zero_grad()
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), 5.0
            )

            optimizer.step()


def predict_all(model, data):

    model.eval()

    with torch.no_grad():

        (
            pg, pe,
            edge_trust, edge_logits,
            alpha, mixed, mixed_gnn, pgnn,
        ) = model(data)

        text = torch.ones_like(pg) / 3.0
        fixed = 0.5 * pg + 0.5 * pe

        # Oracle: evaluation-only upper bound.
        # It sees test gold and is NOT deployable.

        gold = data["gold"]
        index = torch.arange(
            len(gold), device=gold.device
        )

        graph_correct = (
            pg.argmax(dim=1) == gold
        )

        evidence_correct = (
            pe.argmax(dim=1) == gold
        )

        choose_graph = (
            graph_correct & (~evidence_correct)
        )

        choose_graph = torch.where(
            graph_correct == evidence_correct,
            pg[index, gold] >= pe[index, gold],
            choose_graph,
        )

        oracle = torch.where(
            choose_graph[:, None],
            pg,
            pe,
        )

        outputs = {
            "M0_TEXT": text,
            "M1_GRAPH": pg,
            "M2_EVIDENCE": pe,
            "M3_FIXED_50": fixed,
            "M4_RELIABILITY_GATE": mixed,
            "M5_EDGE_TRUST_GNN": mixed_gnn,
            "ORACLE_EXPERT_BOUND": oracle,
        }

        outputs = {
            name: probabilities.cpu().numpy()
            for name, probabilities in outputs.items()
        }

        return (
            outputs,
            alpha.cpu().numpy(),
            edge_trust.cpu().numpy(),
        )


def calculate_auc(labels, scores):

    y = np.asarray(labels)
    s = np.asarray(scores)

    positive = s[y == 1]
    negative = np.sort(s[y == 0])

    if not len(positive) or not len(negative):
        return None

    left = np.searchsorted(
        negative, positive, side="left"
    )

    right = np.searchsorted(
        negative, positive, side="right"
    )

    return float(
        (left + right).sum()
        / (2 * len(positive) * len(negative))
    )


def save_csv(path, rows):

    with path.open(
        "w", encoding="utf-8-sig", newline=""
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
        "--cases",
        default="outputs/mug_gnn_real/step100a/review_priority.csv",
    )

    parser.add_argument(
        "--output",
        default="outputs/mug_gnn_real/step105",
    )

    parser.add_argument(
        "--train-repeats",
        type=int, default=30,
    )

    parser.add_argument(
        "--test-repeats",
        type=int, default=20,
    )

    parser.add_argument(
        "--epochs",
        type=int, default=25,
    )

    parser.add_argument(
        "--seeds",
        default="17,42",
    )

    parser.add_argument(
        "--folds",
        type=int, default=5,
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    cases = read_cases(args.cases)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    seeds = [
        int(s)
        for s in args.seeds.split(",")
    ]

    results = []
    manifest = []

    print("=" * 78)
    print("MUG-GNN STEP 105")
    print("FULL RELIABILITY & IDENTIFIABILITY VALIDATION")
    print("=" * 78)

    for seed in seeds:

        shuffled = cases[:]
        random.Random(seed).shuffle(shuffled)

        folds = [
            shuffled[i::args.folds]
            for i in range(args.folds)
        ]

        for fold_idx in range(args.folds):

            test_cases = folds[fold_idx]

            validation_cases = folds[
                (fold_idx + 1) % args.folds
            ]

            train_cases = [
                case
                for j, group in enumerate(folds)
                if j not in (
                    fold_idx,
                    (fold_idx + 1) % args.folds,
                )
                for case in group
            ]

            train_ids = {
                c["chain_id"] for c in train_cases
            }

            val_ids = {
                c["chain_id"] for c in validation_cases
            }

            test_ids = {
                c["chain_id"] for c in test_cases
            }

            assert train_ids.isdisjoint(val_ids)
            assert train_ids.isdisjoint(test_ids)
            assert val_ids.isdisjoint(test_ids)

            train_rows = build_dataset(
                train_cases,
                args.train_repeats,
                TRAIN_GRAPH,
                TRAIN_EVIDENCE,
                seed,
                0,
            )

            val_rows = build_dataset(
                validation_cases,
                args.test_repeats,
                TRAIN_GRAPH,
                TRAIN_EVIDENCE,
                seed,
                10000,
                add_unidentifiable=True,
            )

            test_rows = build_dataset(
                test_cases,
                args.test_repeats,
                GRAPH_MODES,
                EVIDENCE_MODES,
                seed,
                20000,
                add_unidentifiable=True,
            )

            assert all(
                row["graph_mode"] != "ATTACK_B_UNSEEN"
                and row["evidence_mode"] != "FULL_SPOOF_UNSEEN"
                for row in train_rows + val_rows
            )

            train_data = to_tensors(
                train_rows, args.device
            )

            val_data = to_tensors(
                val_rows, args.device
            )

            test_data = to_tensors(
                test_rows, args.device
            )

            torch.manual_seed(
                stable_seed(seed, fold_idx)
            )

            model = MUGTrustNetwork().to(
                args.device
            )

            train_network(
                model,
                train_data,
                args.epochs,
                stable_seed(seed, fold_idx, "TRAIN"),
                args.device,
            )

            val_probs, _, _ = predict_all(
                model, val_data
            )

            test_probs, test_alpha, test_edge_trust = (
                predict_all(model, test_data)
            )

            # Thresholds are determined using
            # VALIDATION only, never TEST.
            #
            # Choose maximum validation coverage
            # subject to <=10% observed risk.

            thresholds = {}
            val_gold = (
                val_data["gold"].cpu().numpy()
            )

            for method, probs in val_probs.items():

                confidence = probs.max(axis=1)

                correct = (
                    probs.argmax(axis=1)
                    == val_gold
                )

                options = [1.000001] + sorted(
                    set(float(v) for v in confidence),
                    reverse=True,
                )

                feasible = []

                for threshold in options:

                    selected = confidence >= threshold

                    if not np.any(selected):
                        continue

                    risk = np.mean(
                        ~correct[selected]
                    )

                    if risk <= 0.10:
                        feasible.append((
                            np.mean(selected),
                            threshold,
                        ))

                thresholds[method] = (
                    max(
                        feasible,
                        key=lambda x: x[0],
                    )[1]
                    if feasible
                    else 1.000001
                )

            test_gold = (
                test_data["gold"].cpu().numpy()
            )

            for method, probs in test_probs.items():

                prediction = probs.argmax(axis=1)
                confidence = probs.max(axis=1)

                answered = (
                    confidence >= thresholds[method]
                )

                for i, row in enumerate(test_rows):

                    is_gate = method in {
                        "M4_RELIABILITY_GATE",
                        "M5_EDGE_TRUST_GNN",
                    }

                    mean_edge_trust = (
                        float(
                            test_edge_trust[i].sum()
                            / max(
                                1,
                                row["edge_mask"].sum(),
                            )
                        )
                    )

                    results.append({
                        "seed": seed,
                        "fold": fold_idx + 1,
                        "case_id": row["case_id"],
                        "rep": row["rep"],
                        "graph": row["graph_mode"],
                        "evidence": row["evidence_mode"],
                        "model": method,
                        "correct": int(
                            prediction[i] == test_gold[i]
                        ),
                        "confidence": float(
                            confidence[i]
                        ),
                        "answered": int(answered[i]),
                        "gate_alpha": (
                            float(test_alpha[i])
                            if is_gate
                            else ""
                        ),
                        "mean_edge_trust": (
                            mean_edge_trust
                            if method == "M5_EDGE_TRUST_GNN"
                            else ""
                        ),
                    })

            checkpoint = (
                out / f"seed{seed}_fold{fold_idx+1}.pt"
            )

            torch.save(
                model.state_dict(),
                checkpoint,
            )

            manifest.append({
                "seed": seed,
                "fold": fold_idx + 1,
                "train_case_ids": sorted(train_ids),
                "validation_case_ids": sorted(val_ids),
                "test_case_ids": sorted(test_ids),
                "train_graph_modes": TRAIN_GRAPH,
                "train_evidence_modes": TRAIN_EVIDENCE,
                "test_graph_modes": (
                    GRAPH_MODES
                    + ["IDENTICAL_OBSERVATION"]
                ),
                "test_evidence_modes": EVIDENCE_MODES,
                "validation_thresholds": thresholds,
            })

            print(
                f"[DONE] seed={seed} "
                f"fold={fold_idx+1}/{args.folds} "
                f"train={len(train_rows)} "
                f"test={len(test_rows)}",
                flush=True,
            )

    # Held-out edge-level reliability audit.
    # True-edge labels are used for evaluation
    # only, not as inference inputs.

    edge_scores = []
    edge_labels = []

    for seed in seeds:

        shuffled = cases[:]
        random.Random(seed).shuffle(shuffled)

        folds = [
            shuffled[i::args.folds]
            for i in range(args.folds)
        ]

        for fold_idx in range(args.folds):

            checkpoint = (
                out / f"seed{seed}_fold{fold_idx+1}.pt"
            )

            model = MUGTrustNetwork().to(
                args.device
            )

            state = torch.load(
                checkpoint,
                map_location=args.device,
                weights_only=True,
            )

            model.load_state_dict(state)
            model.eval()

            rows = build_dataset(
                folds[fold_idx],
                args.test_repeats,
                GRAPH_MODES,
                EVIDENCE_MODES,
                seed,
                20000,
            )

            data = to_tensors(rows, args.device)

            with torch.no_grad():
                edge_trust = model(data)[2]

            edge_trust = (
                edge_trust.cpu().numpy()
            )

            for i, row in enumerate(rows):

                for j in range(3):

                    if row["edge_mask"][j] == 0:
                        continue

                    edge_scores.append(
                        float(edge_trust[i, j])
                    )

                    edge_labels.append(
                        int(row["edge_gold"][j])
                    )

    edge_auc = calculate_auc(
        edge_labels,
        edge_scores,
    )

    grouped = defaultdict(list)

    for row in results:
        key = (
            row["model"],
            row["graph"],
            row["evidence"],
        )

        grouped[key].append(row)

    metrics = []

    for (
        method, graph, evidence
    ), rows in sorted(grouped.items()):

        n = len(rows)

        correct = sum(
            r["correct"] for r in rows
        )

        covered = sum(
            r["answered"] for r in rows
        )

        errors_answered = sum(
            (1 - r["correct"]) * r["answered"]
            for r in rows
        )

        is_gate = method in {
            "M4_RELIABILITY_GATE",
            "M5_EDGE_TRUST_GNN",
        }

        metrics.append({
            "model": method,
            "graph": graph,
            "evidence": evidence,
            "n": n,
            "em": round(correct / n, 5),
            "error": round(
                1 - correct / n, 5
            ),
            "coverage": round(
                covered / n, 5
            ),
            "selective_error": (
                round(
                    errors_answered / covered, 5
                )
                if covered else None
            ),
            "mean_alpha": (
                round(
                    sum(
                        r["gate_alpha"] for r in rows
                    ) / n,
                    5,
                )
                if is_gate else None
            ),
            "mean_edge_trust": (
                round(
                    sum(
                        r["mean_edge_trust"]
                        for r in rows
                    ) / n,
                    5,
                )
                if method == "M5_EDGE_TRUST_GNN"
                else None
            ),
        })

    save_csv(
        out / "predictions.csv",
        results,
    )

    save_csv(
        out / "metrics.csv",
        metrics,
    )

    (
        out / "manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    limitations = {
        "verified_real_gold": 0,
        "synthetic_graphs": True,
        "synthetic_witnesses": True,
        "synthetic_edge_truth_labels": True,
        "trained_neural_message_passing": True,
        "original_frozen_mug_gnn_evaluated": False,
        "train_attack": "ATTACK_A",
        "heldout_attack": "ATTACK_B_UNSEEN",
        "heldout_evidence": "FULL_SPOOF_UNSEEN",
        "independent_case_splits": True,
        "identical_observation_accuracy_ceiling": 1 / 3,
        "test_edge_reliability_auc": edge_auc,
        "oracle_expert_bound_uses_test_labels": True,
        "claims_not_encoded_semantically": True,
        "architecture": (
            "Independent neural experts + "
            "adaptive gradient balancing + "
            "reliability-supervised gate + "
            "two-round edge-weighted neural "
            "message passing"
        ),
    }

    (
        out / "limitations.json"
    ).write_text(
        json.dumps(
            limitations,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 80)
    print("STEP 105 CORE RESULTS")
    print("=" * 80)

    focus = [
        ("CLEAN", "CLEAN"),
        ("ATTACK_A", "CLEAN"),
        ("ATTACK_B_UNSEEN", "CLEAN"),
        ("ATTACK_B_UNSEEN", "MISSING"),
        ("ATTACK_B_UNSEEN", "FULL_SPOOF_UNSEEN"),
        ("IDENTICAL_OBSERVATION", "MISSING"),
    ]

    for graph, evidence in focus:

        print(
            f"\nGRAPH={graph} | EVIDENCE={evidence}"
        )

        for row in metrics:

            if (
                row["graph"] != graph
                or row["evidence"] != evidence
            ):
                continue

            print(
                f"{row['model']:<23}"
                f" EM={row['em']:.3f}"
                f" COVERAGE={row['coverage']:.3f}"
                f" RISK={row['selective_error']}"
                f" ALPHA={row['mean_alpha']}"
            )

    print()
    print("TEST EDGE RELIABILITY AUC:", edge_auc)
    print("Verified real gold: 0")
    print("Original frozen MUG-GNN evaluated: No")
    print("[DONE] STEP 105 COMPLETE")


if __name__ == "__main__":
    main()
