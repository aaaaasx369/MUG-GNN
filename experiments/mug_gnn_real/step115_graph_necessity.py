#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 115 — MULTI-HOP GRAPH NECESSITY

Goal:
Evaluate whether message-passing GNNs actually use
multi-hop graph connectivity for source localization.

Models:
M0 TEXT + TIME
M1 LOCAL DEGREE / NODE FEATURES
M2 ONE-HOP GNN
M3 TWO-HOP GNN
M4 EVIDENCE-ONLY
M5 TWO-HOP GNN + EVIDENCE

Test conditions:
CLEAN
UNINFORMATIVE
MISLEADING_FLAG
UNSEEN_REWIRE

All graph conditions preserve the latent gold origin.

Critical limitations:
- Synthetic transmission graphs and gold labels
- Real Step99C chains used only as case-group anchors
- No verified real unsupported-origin gold
- No verified real propagation DAG
- This is a controlled graph-necessity positive control
"""

import argparse
import csv
import hashlib
import json
import random

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from torch import nn
import torch.nn.functional as F


MODES = (
    "CLEAN",
    "UNINFORMATIVE",
    "MISLEADING_FLAG",
    "UNSEEN_REWIRE",
)

MODELS = (
    "M0_TEXT_TIME",
    "M1_LOCAL_DEGREE",
    "M2_ONE_HOP",
    "M3_TWO_HOP",
    "M4_EVIDENCE_ONLY",
    "M5_TWO_HOP_PLUS_EVIDENCE",
)

NODES = 10
DIM = 9


def stable_seed(*args):
    raw = "|".join(map(str, args))

    return int.from_bytes(
        hashlib.sha256(
            raw.encode()
        ).digest()[:8],
        "big",
    ) % (2 ** 32)


def read_cases(path):
    cases = []
    seen = set()

    with open(path, encoding="utf-8") as f:
        for line in f:

            if not line.strip():
                continue

            record = json.loads(line)

            case_id = str(
                record.get("chain_id", "")
            )

            if case_id and case_id not in seen:
                seen.add(case_id)
                cases.append(case_id)

    if len(cases) < 10:
        raise RuntimeError(
            "At least 10 unique Step99C chains required"
        )

    return sorted(cases)


def generate(
    case,
    rep,
    seed,
    mode,
    evidence_mode="CLEAN",
):
    """
    Nodes:
    0-2: candidate origins
    3-5: relay nodes
    6-8: downstream witness nodes
    9: shared root

    Every candidate has the same:
      - text-related features
      - time
      - local degree
      - role

    Clean propagation:
      root -> candidate_i -> relay_i -> witness_i

    A flagged downstream witness identifies the
    associated candidate through a two-hop path.

    The actual gold origin is kept unchanged
    in every graph counterfactual.

    WARNING:
    The clean-label relationship is a synthetic
    rule defined by the generator.
    """

    rng = random.Random(
        stable_seed(
            seed,
            case,
            rep,
            "LATENT",
        )
    )

    gold = rng.randrange(3)

    decoys = [
        i for i in range(3)
        if i != gold
    ]

    rng.shuffle(decoys)

    decoy = decoys[0]

    x = np.zeros(
        (NODES, DIM),
        dtype=np.float32,
    )

    # Observable node roles.
    x[:3, 0] = 1
    x[3:6, 1] = 1
    x[6:9, 2] = 1
    x[9, 3] = 1

    # Same observable time for all candidates.
    x[:3, 5] = 0.0
    x[3:6, 5] = 0.5
    x[6:9, 5] = 1.0
    x[9, 5] = 0.0

    # Shared case background; not a truth label.
    background = (
        stable_seed(case, "BACKGROUND") % 1001
    ) / 1000 - 0.5

    x[:, 8] = background

    # Downstream witness signal.
    flagged = gold

    if mode == "UNINFORMATIVE":
        flagged = None

    elif mode == "MISLEADING_FLAG":
        flagged = decoy

    if flagged is not None:
        x[6 + flagged, 4] = 1.0

    # Adjacency uses:
    # A[receiver, source] = 1
    #
    # Messages travel backward from observed
    # descendants toward candidate origins.

    pairs = []

    for i in range(3):
        pairs.append((i, 9))
        pairs.append((i, 3 + i))

    permutation = list(range(3))

    if mode == "UNSEEN_REWIRE":

        # A cyclic, degree-preserving rewiring
        # never seen in model training.
        permutation = [
            (i + 1) % 3
            for i in range(3)
        ]

    for i in range(3):

        pairs.append((
            3 + permutation[i],
            6 + i,
        ))

    adjacency = np.zeros(
        (NODES, NODES),
        dtype=np.float32,
    )

    for receiver, source in pairs:
        adjacency[receiver, source] = 1.0

    row_sum = adjacency.sum(
        axis=1,
        keepdims=True,
    )

    adjacency /= np.maximum(
        row_sum,
        1,
    )

    # Separate synthetic independent-evidence
    # channel. Never available to Graph-only
    # models M0/M1/M2/M3.

    evidence_rng = random.Random(
        stable_seed(
            seed,
            case,
            rep,
            "AUDIT",
            evidence_mode,
        )
    )

    if evidence_mode == "CLEAN":

        for i in range(3):
            if i == gold:
                x[i, 6] = evidence_rng.betavariate(
                    3.8, 2.3
                )
            else:
                x[i, 6] = evidence_rng.betavariate(
                    2.3, 3.8
                )

        x[:3, 7] = 1.0

    elif evidence_mode == "SPOOF":

        for i in range(3):
            if i == decoy:
                x[i, 6] = evidence_rng.betavariate(
                    3.8, 2.3
                )
            else:
                x[i, 6] = evidence_rng.betavariate(
                    2.3, 3.8
                )

        x[:3, 7] = 1.0

    elif evidence_mode == "MISSING":
        pass

    else:
        raise ValueError(evidence_mode)

    return {
        "case": case,
        "rep": rep,
        "mode": mode,
        "evidence": evidence_mode,
        "gold": gold,
        "decoy": decoy,
        "x": x,
        "a": adjacency,
    }


def generate_dataset(
    cases,
    repeats,
    seed,
    modes,
    evidence_modes,
    offset,
):
    return [
        generate(
            case,
            offset + rep,
            seed,
            mode,
            evidence,
        )
        for case in cases
        for rep in range(repeats)
        for mode in modes
        for evidence in evidence_modes
    ]


class GraphModel(nn.Module):

    def __init__(self, kind, hidden=24):
        super().__init__()

        self.kind = kind

        self.encoder = nn.Linear(
            DIM, hidden
        )

        self.self1 = nn.Linear(
            hidden, hidden
        )

        self.neighbor1 = nn.Linear(
            hidden, hidden, bias=False
        )

        self.self2 = nn.Linear(
            hidden, hidden
        )

        self.neighbor2 = nn.Linear(
            hidden, hidden, bias=False
        )

        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, adjacency):

        x = x.clone()

        if self.kind == "M0_TEXT_TIME":

            # Text/time background only.
            x[:, :, :8] = 0

        elif self.kind in (
            "M1_LOCAL_DEGREE",
            "M2_ONE_HOP",
            "M3_TWO_HOP",
        ):

            # Do not provide external evidence.
            x[:, :, 6:8] = 0

            if self.kind == "M1_LOCAL_DEGREE":

                # Cannot inspect witness flag
                # or message passing.
                x[:, :, 4] = 0

        elif self.kind == "M4_EVIDENCE_ONLY":

            # Evidence-only: candidate features
            # but no graph message passing.
            x[:, :, 4] = 0

        h = F.relu(
            self.encoder(x)
        )

        if self.kind in (
            "M2_ONE_HOP",
            "M3_TWO_HOP",
            "M5_TWO_HOP_PLUS_EVIDENCE",
        ):

            message = torch.bmm(
                adjacency, h
            )

            h = F.relu(
                self.self1(h)
                + self.neighbor1(message)
            )

        if self.kind in (
            "M3_TWO_HOP",
            "M5_TWO_HOP_PLUS_EVIDENCE",
        ):

            message = torch.bmm(
                adjacency, h
            )

            h = F.relu(
                self.self2(h)
                + self.neighbor2(message)
            )

        # Candidate ranking.
        return self.head(
            h[:, :3]
        ).squeeze(-1)


def train_model(
    model,
    train_rows,
    validation_rows,
    epochs,
    seed,
    device,
):
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.008,
        weight_decay=1e-4,
    )

    def tensors(rows):

        x = torch.tensor(
            np.stack([
                r["x"] for r in rows
            ]),
            device=device,
        )

        a = torch.tensor(
            np.stack([
                r["a"] for r in rows
            ]),
            device=device,
        )

        y = torch.tensor(
            [
                r["gold"] for r in rows
            ],
            dtype=torch.long,
            device=device,
        )

        return x, a, y

    tx, ta, ty = tensors(
        train_rows
    )

    vx, va, vy = tensors(
        validation_rows
    )

    rng = np.random.default_rng(
        seed
    )

    best_loss = float("inf")
    best_state = None

    patience = 0

    for epoch in range(epochs):

        model.train()

        order = rng.permutation(
            len(train_rows)
        )

        batches = np.array_split(
            order,
            max(
                1,
                int(np.ceil(
                    len(order) / 128
                ))
            ),
        )

        for indices in batches:

            idx = torch.as_tensor(
                indices,
                device=device,
            )

            logits = model(
                tx[idx],
                ta[idx],
            )

            loss = F.cross_entropy(
                logits,
                ty[idx],
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()

        with torch.no_grad():

            validation_loss = float(
                F.cross_entropy(
                    model(vx, va),
                    vy,
                )
            )

        if (
            validation_loss
            < best_loss - 1e-4
        ):

            best_loss = validation_loss

            best_state = {
                key: value.detach()
                .cpu().clone()
                for key, value
                in model.state_dict().items()
            }

            patience = 0

        else:
            patience += 1

        if patience >= 10:
            break

    model.load_state_dict(
        best_state
    )

    return best_loss


def predict(model, rows, device):

    x = torch.tensor(
        np.stack([
            r["x"] for r in rows
        ]),
        device=device,
    )

    a = torch.tensor(
        np.stack([
            r["a"] for r in rows
        ]),
        device=device,
    )

    model.eval()

    with torch.no_grad():

        probabilities = F.softmax(
            model(x, a),
            dim=1,
        )

    return probabilities.cpu().numpy()


def save_csv(path, rows):

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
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
        "--input",
        default=(
            "outputs/mug_gnn_real/"
            "step99c/revision_chains.jsonl"
        ),
    )

    parser.add_argument(
        "--out",
        default=(
            "outputs/mug_gnn_real/step115"
        ),
    )

    parser.add_argument(
        "--seeds",
        default="17,42",
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--train-repeats",
        type=int,
        default=40,
    )

    parser.add_argument(
        "--test-repeats",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    device = args.device

    out = Path(args.out)

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    cases = read_cases(
        args.input
    )

    records = []
    paired_results = []
    splits = []

    for seed in [
        int(s)
        for s in args.seeds.split(",")
    ]:

        shuffled = cases[:]

        random.Random(
            seed
        ).shuffle(shuffled)

        folds = [
            shuffled[i::args.folds]
            for i in range(args.folds)
        ]

        for fold in range(args.folds):

            test_cases = folds[fold]

            val_cases = folds[
                (fold + 1) % args.folds
            ]

            train_cases = [
                case
                for j, group
                in enumerate(folds)
                if j not in (
                    fold,
                    (fold + 1) % args.folds
                )
                for case in group
            ]

            assert not (
                set(train_cases) & set(test_cases)
                or set(val_cases) & set(test_cases)
                or set(train_cases) & set(val_cases)
            )

            train = generate_dataset(
                train_cases,
                args.train_repeats,
                seed,
                ("CLEAN", "UNINFORMATIVE"),
                ("CLEAN",),
                0,
            )

            validation = generate_dataset(
                val_cases,
                args.test_repeats,
                seed,
                ("CLEAN", "UNINFORMATIVE"),
                ("CLEAN",),
                10000,
            )

            test = generate_dataset(
                test_cases,
                args.test_repeats,
                seed,
                MODES,
                ("CLEAN", "MISSING", "SPOOF"),
                20000,
            )

            # Paired counterfactual consistency.
            gold_map = defaultdict(set)

            for row in test:

                gold_map[
                    (
                        row["case"],
                        row["rep"],
                    )
                ].add(
                    row["gold"]
                )

            assert all(
                len(values) == 1
                for values in gold_map.values()
            )

            splits.append({
                "seed": seed,
                "fold": fold + 1,
                "train_cases": train_cases,
                "validation_cases": val_cases,
                "test_cases": test_cases,
                "trained_graph_modes": [
                    "CLEAN",
                    "UNINFORMATIVE",
                ],
                "heldout_graph_modes": [
                    "MISLEADING_FLAG",
                    "UNSEEN_REWIRE",
                ],
            })

            for kind in MODELS:

                model_seed = stable_seed(
                    seed, fold, kind
                )

                torch.manual_seed(
                    model_seed
                )

                model = GraphModel(
                    kind
                )

                validation_loss = train_model(
                    model,
                    train,
                    validation,
                    args.epochs,
                    stable_seed(
                        seed,
                        fold,
                        kind,
                        "TRAIN",
                    ),
                    device,
                )

                probabilities = predict(
                    model,
                    test,
                    device,
                )

                paired = defaultdict(dict)

                for row, probs in zip(
                    test, probabilities
                ):

                    prediction = int(
                        np.argmax(probs)
                    )

                    records.append({
                        "seed": seed,
                        "fold": fold + 1,
                        "case_id": row["case"],
                        "rep": row["rep"],
                        "mode": row["mode"],
                        "evidence": row["evidence"],
                        "model": kind,
                        "gold": row["gold"],
                        "prediction": prediction,
                        "correct": int(
                            prediction == row["gold"]
                        ),
                        "confidence": float(
                            np.max(probs)
                        ),
                    })

                    if row["evidence"] == "CLEAN":

                        paired[
                            (
                                row["case"],
                                row["rep"],
                            )
                        ][row["mode"]] = prediction

                for (case, rep), group in paired.items():

                    paired_results.append({
                        "seed": seed,
                        "fold": fold + 1,
                        "case_id": case,
                        "rep": rep,
                        "model": kind,
                        "clean_prediction": (
                            group["CLEAN"]
                        ),
                        "rewire_prediction": (
                            group["UNSEEN_REWIRE"]
                        ),
                        "misleading_prediction": (
                            group["MISLEADING_FLAG"]
                        ),
                        "rewire_changed": int(
                            group["CLEAN"]
                            != group["UNSEEN_REWIRE"]
                        ),
                        "misleading_changed": int(
                            group["CLEAN"]
                            != group["MISLEADING_FLAG"]
                        ),
                    })

                print(
                    f"[TRAINED] seed={seed} "
                    f"fold={fold+1} "
                    f"{kind} "
                    f"val_loss={validation_loss:.4f}",
                    flush=True,
                )

    save_csv(
        out / "predictions.csv",
        records,
    )

    save_csv(
        out / "paired_graph_interventions.csv",
        paired_results,
    )

    grouped = defaultdict(list)

    for row in records:

        grouped[
            (
                row["mode"],
                row["evidence"],
                row["model"],
            )
        ].append(row)

    metrics = []

    for key, rows in sorted(
        grouped.items()
    ):

        mode, evidence, kind = key

        metrics.append({
            "mode": mode,
            "evidence": evidence,
            "model": kind,
            "n": len(rows),
            "em": round(
                sum(
                    r["correct"]
                    for r in rows
                ) / len(rows),
                4,
            ),
            "mean_confidence": round(
                sum(
                    r["confidence"]
                    for r in rows
                ) / len(rows),
                4,
            ),
        })

    save_csv(
        out / "metrics.csv",
        metrics,
    )

    (
        out / "splits.json"
    ).write_text(
        json.dumps(
            splits,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    limitations = {
        "simulation_only": True,
        "verified_unsupported_origin_gold": 0,
        "verified_propagation_dag": 0,
        "real_claim_text_used_for_truth": False,
        "gold_mechanism": (
            "Synthetic downstream witness flag "
            "identifies its candidate branch "
            "in the clean observed graph."
        ),
        "candidate_degree_matched": True,
        "candidate_text_time_identical": True,
        "attack_modes_unseen_at_training": True,
        "independent_evidence_is_synthetic": True,
        "uses_neural_message_passing": True,
        "limitation": (
            "Tests multi-hop graph usage in a "
            "controlled synthetic origin proxy, "
            "not real unsupported-origin localization."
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
    print("STEP 115 — MULTI-HOP GRAPH NECESSITY")
    print("=" * 80)

    for mode in MODES:

        for evidence in (
            "CLEAN",
            "MISSING",
            "SPOOF",
        ):

            print()
            print(
                f"GRAPH={mode} "
                f"EVIDENCE={evidence}"
            )

            for kind in MODELS:

                row = next(
                    r for r in metrics
                    if (
                        r["mode"] == mode
                        and r["evidence"] == evidence
                        and r["model"] == kind
                    )
                )

                print(
                    f"{kind:<30}"
                    f"EM={row['em']:.3f} "
                    f"CONF={row['mean_confidence']:.3f}"
                )

    print()
    print("PAIRED GRAPH SENSITIVITY")
    print("Evidence=CLEAN")

    for kind in MODELS:

        group = [
            r for r in paired_results
            if r["model"] == kind
        ]

        rewire = sum(
            r["rewire_changed"]
            for r in group
        ) / len(group)

        misleading = sum(
            r["misleading_changed"]
            for r in group
        ) / len(group)

        print(
            f"{kind:<30}"
            f"REWIRE_CHANGED={rewire:.3f} "
            f"MISLEADING_CHANGED={misleading:.3f}"
        )

    print()
    print("[DONE] STEP 115 COMPLETE")


if __name__ == "__main__":
    main()
