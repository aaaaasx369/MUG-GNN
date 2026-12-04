#!/usr/bin/env python3
"""
MUG-GNN — Evidence-Validated Message Passing (M3E)

Research task:
  First Unsupported Mutation Localization in
  incomplete / corrupted provenance DAGs.

Reuses frozen data pipeline:
  90_mug_final.py
  91_mug_mixed_final.py
  92_mug_corruption_robust.py

Model:
  Evidence-supervised edge encoder
  Directed weighted graph message passing
  Node-level origin prediction
  Learned origin-set cardinality
  Multi-view corruption-robust training

Outputs:
  predictions.csv
  summary.csv
  necessity.csv
  necessity_summary.csv
  training.csv
  history.csv
  edge_audit.csv
  incremental_ci.csv
  condition_ci.csv

Strict rules:
  No test gold / true_edges / condition in forward()
  No test-based checkpoint or hyperparameter selection
  No oracle K at inference
  Family-disjoint multi-origin train/val/test
  No modification of previous experiments
"""

import argparse
import csv
import hashlib
import importlib.util
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent


def load_script(filename, name):
    path = ROOT / "scripts" / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name, path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R = load_script(
    "92_mug_corruption_robust.py", "mug_previous_92"
)

OLD = R.OLD
B = R.B
SCENARIOS = tuple(R.SCENARIOS)
METHOD = "M3E"


def stable_seed(*values):
    content = "|".join(
        str(v) for v in values
    ).encode("utf-8")

    digest = hashlib.sha256(content).digest()

    return int.from_bytes(
        digest[:8], "big"
    ) % (2**32)


def write_csv(path, rows):
    if not rows:
        return

    path = Path(path)
    path.parent.mkdir(
        parents=True, exist_ok=True
    )
    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)

    os.replace(temp, path)


def validate_graph_inputs(g):
    """Allow supervision tensors in training batches.

    Only x, obs, cand and witness may be consumed
    by the model's forward computation.

    labels and truth are used exclusively by
    supervised loss functions.
    """
    observable = {"x", "obs", "cand", "witness"}
    supervision = {"labels", "truth"}

    keys = set(g)

    if not observable.issubset(keys):
        raise RuntimeError(
            "Missing observable input fields: "
            + str(observable - keys)
        )

    unexpected = keys - observable - supervision
    if unexpected:
        raise RuntimeError(
            "Unexpected input fields: "
            + str(unexpected)
        )


class EvidenceMutationGNN(B.MutationGNN):
    """
    M3E.

    Each candidate edge receives a learned support
    probability from observable information.

    Unlike M3R, an observed edge does not receive
    an unconditional positive propagation multiplier.

    The auxiliary edge classifier is supervised by
    train-only true edges.

    At inference, true edges and gold are excluded.
    """

    def __init__(
        self,
        hidden=64,
        layers=3,
        dropout=.15,
        max_origins=5
    ):
        super().__init__(
            mode="M3",
            hidden=hidden,
            layers=layers,
            dropout=dropout,
            max_origins=max_origins
        )
        self.mode = METHOD

        # Pair representations:
        # src, dst, |src-dst|, src*dst.
        #
        # Observable scalar evidence:
        # observed, witness, cosine,
        # two-hop support, reciprocal support,
        # out-degree, in-degree.
        scalar_features = 7

        self.evidence_encoder = nn.Sequential(
            nn.Linear(
                4*hidden + scalar_features,
                hidden
            ),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

        self.evidence_message_scale = nn.Parameter(
            torch.tensor(0.0)
        )

    def forward(self, g):
        validate_graph_inputs(g)

        x = g["x"]
        observed = g["obs"]
        candidate = g["cand"]
        witness = g["witness"]

        h0 = self.project(x)
        n = h0.shape[0]

        src = h0[:, None, :].expand(n, n, -1)
        dst = h0[None, :, :].expand(n, n, -1)

        cosine = F.cosine_similarity(
            src, dst, dim=-1
        )

        # Two-hop observed-path consistency.
        # Does not use true graph.
        path2 = observed @ observed
        path2 = torch.clamp(
            path2, 0.0, 1.0
        )

        reciprocal = (
            observed * observed.T
        )

        log_out = torch.log1p(
            observed.sum(dim=1)
        )
        log_in = torch.log1p(
            observed.sum(dim=0)
        )

        out_feature = (
            log_out[:, None].expand(n, n)
        )
        in_feature = (
            log_in[None, :].expand(n, n)
        )

        evidence = torch.stack(
            (
                observed,
                witness,
                cosine,
                path2,
                reciprocal,
                out_feature,
                in_feature
            ),
            dim=-1
        )

        edge_features = torch.cat(
            (
                src,
                dst,
                torch.abs(src-dst),
                src*dst,
                evidence
            ),
            dim=-1
        )

        edge_logits = self.evidence_encoder(
            edge_features
        ).squeeze(-1)

        edge_probability = torch.sigmoid(
            edge_logits
        )

        # Edge selection is supervised on TRAIN only.
        # No hard-coded boost for observed edges.
        adjacency = (
            candidate * edge_probability
        )

        # Prevent non-candidate and self-loop edges.
        identity = torch.eye(
            n, device=x.device, dtype=x.dtype
        )

        adjacency = adjacency * (
            1.0 - identity
        )

        adjacency = (
            torch.sigmoid(
                self.evidence_message_scale
            ) * adjacency
        )

        h = h0

        for layer in self.layers:
            h = layer(h, adjacency)
            h = F.dropout(
                h,
                p=self.dropout,
                training=self.training
            )

        origin_logits = self.origin_head(
            h
        ).squeeze(-1)

        target_index = int(
            torch.argmax(
                x[:, B.DIM]
            ).item()
        )

        pooled = torch.cat(
            (
                h.mean(dim=0),
                h[target_index]
            ),
            dim=0
        )

        count_logits = self.count_head(
            pooled
        )

        return (
            origin_logits,
            count_logits,
            edge_logits
        )


def edge_supervision_loss(
    batch, edge_logits
):
    """
    Train-only supervised edge evidence objective.

    Candidate edge labels are taken from true_edges
    on TRAIN.

    Never evaluate this loss using test truth.
    """

    mask = batch["cand"].bool()

    if mask.sum().item() == 0:
        return edge_logits.sum()*0

    labels = batch["truth"][mask]
    logits = edge_logits[mask]

    positive = float(labels.sum().item())
    negative = float(
        labels.numel()-positive
    )

    weight = torch.tensor(
        min(
            15.0,
            max(
                1.0,
                negative/max(positive, 1.0)
            )
        ),
        device=logits.device
    )

    return F.binary_cross_entropy_with_logits(
        logits,
        labels,
        pos_weight=weight
    )


def localization_loss(
    model, batch, output
):
    node_logits, count_logits, _ = output

    labels = batch["labels"]

    positives = float(
        labels.sum().item()
    )
    negatives = float(
        len(labels)-positives
    )

    pos_weight = torch.tensor(
        min(
            15.0,
            max(
                1.0,
                negatives/max(positives, 1.0)
            )
        ),
        device=labels.device
    )

    node_loss = (
        F.binary_cross_entropy_with_logits(
            node_logits,
            labels,
            pos_weight=pos_weight
        )
    )

    k = int(positives)

    if not 1 <= k <= model.max_origins:
        raise ValueError(
            f"Invalid train gold K={k}"
        )

    k_target = torch.tensor(
        [k-1],
        device=labels.device
    )

    count_loss = F.cross_entropy(
        count_logits.unsqueeze(0),
        k_target
    )

    return node_loss + .5*count_loss


def complete_supervised_loss(
    model, batch, outputs, edge_weight
):
    main = localization_loss(
        model, batch, outputs
    )
    edge = edge_supervision_loss(
        batch, outputs[2]
    )

    return (
        main + edge_weight*edge
    )


def perturb_observed(
    graph, rng, strength
):
    """
    Training-only removal and substitution.

    This operation does not inspect:
      gold
      true_edges
      condition
      family

    The true origin set is unchanged because only
    observed graph measurements are perturbed.
    """

    modified = dict(graph)

    obs = np.array(
        graph["obs"], copy=True
    )
    cand = graph["cand"]

    existing = np.argwhere(
        obs > 0
    )

    available = np.argwhere(
        (cand > 0)
        & (obs == 0)
    )

    if len(existing):
        removal = rng.random(
            len(existing)
        ) < strength

        removed_count = int(
            removal.sum()
        )

        for u, v in existing[removal]:
            obs[u, v] = 0

        if len(available) and removed_count:
            count = min(
                removed_count,
                len(available)
            )

            choices = rng.choice(
                len(available),
                size=count,
                replace=False
            )

            for u, v in available[choices]:
                obs[u, v] = 1

    modified["obs"] = obs
    return modified


def dataset_split(args):
    """
    Uses exactly the same split configuration as
    the previous M3R experiment.
    """
    return R.make_splits(args)


def prepare(raw, seed, scenario, args):
    return OLD.prepare_graphs(
        raw, seed, scenario, args
    )


def group_validation_accuracy(rows):
    by_condition = defaultdict(list)
    by_origin_count = defaultdict(list)

    for row in rows:
        by_condition[
            row["condition"]
        ].append(float(row["exact"]))

        by_origin_count[
            int(row["gold_count"])
        ].append(float(row["exact"]))

    condition_scores = {
        name: float(np.mean(values))
        for name, values in by_condition.items()
    }

    count_scores = {
        k: float(np.mean(values))
        for k, values in by_origin_count.items()
    }

    macro = float(np.mean(
        list(condition_scores.values())
    ))

    return (
        macro,
        condition_scores,
        count_scores
    )


def train_model(
    args,
    prepared,
    validation,
    seed,
    device,
    checkpoint
):
    B.seed_all(seed + 9300)

    model = EvidenceMutationGNN(
        hidden=args.hidden,
        layers=args.layers,
        max_origins=args.max_origins
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    OLD.check_alignment(prepared)

    n = len(prepared["original"])

    best_score = -1e20
    best_epoch = 0
    stale = 0
    history = []

    for epoch in range(
        1, args.epochs+1
    ):
        model.train()

        rng = np.random.default_rng(
            stable_seed(
                seed, "M3E", epoch
            )
        )

        order = rng.permutation(n)
        losses = []

        for idx in order:
            # Training scenarios may be sampled.
            # Their labels are never passed forward.
            scenario = SCENARIOS[
                int(rng.integers(
                    0, len(SCENARIOS)
                ))
            ]

            graph = prepared[
                scenario
            ][int(idx)]

            strength = float(
                rng.choice(
                    [0.0, .15, .30, .45]
                )
            )

            changed = perturb_observed(
                graph, rng, strength
            )

            batch0 = B.tensor_graph(
                graph,
                device,
                training=True
            )

            batch1 = B.tensor_graph(
                changed,
                device,
                training=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            output0 = model(batch0)
            output1 = model(batch1)

            loss0 = complete_supervised_loss(
                model, batch0, output0,
                args.edge_weight
            )

            loss1 = complete_supervised_loss(
                model, batch1, output1,
                args.edge_weight
            )

            # Consistency across controlled views
            # of exactly the same training example.
            #
            # Supervised localization and edge losses
            # remain present in both views.
            p0 = torch.sigmoid(
                output0[0]
            )
            p1 = torch.sigmoid(
                output1[0]
            )

            node_consistency = F.mse_loss(
                p0, p1
            )

            k0 = F.softmax(
                output0[1], dim=0
            )
            k1 = F.softmax(
                output1[1], dim=0
            )

            count_consistency = F.mse_loss(
                k0, k1
            )

            loss = (
                loss0
                + args.aug_weight*loss1
                + args.consistency_weight*(
                    node_consistency
                    + .5*count_consistency
                )
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Nonfinite M3E loss"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.0
            )

            optimizer.step()

            losses.append(
                float(loss.item())
            )

        # Validation only: ID val + multi val.
        # No held-out/test gold is used to choose
        # checkpoint or tune hyperparameters.
        rows = B.evaluate(
            model,
            validation,
            device,
            seed,
            "validation",
            "original"
        )

        val_exact = float(np.mean(
            [r["exact"] for r in rows]
        ))
        val_f1 = float(np.mean(
            [r["f1"] for r in rows]
        ))

        macro, conditions, counts = (
            group_validation_accuracy(rows)
        )

        # Balance mean performance and hard
        # corruption cases on validation.
        score = (
            .45*macro
            + .35*val_exact
            + .20*val_f1
        )

        record = {
            "seed": seed,
            "epoch": epoch,
            "train_loss": float(
                np.mean(losses)
            ),
            "val_exact": val_exact,
            "val_f1": val_f1,
            "val_macro_exact": macro,
            "selection_score": score,
            "val_corrupted": conditions.get(
                "corrupted", np.nan
            ),
            "val_missing": conditions.get(
                "missing", np.nan
            ),
            "val_informative": conditions.get(
                "informative", np.nan
            ),
            "val_k1": counts.get(
                1, np.nan
            ),
            "val_k2": counts.get(
                2, np.nan
            ),
        }

        history.append(record)

        print(
            f"[TRAIN] seed={seed} "
            f"epoch={epoch:02d} "
            f"loss={record['train_loss']:.4f} "
            f"exact={val_exact:.4f} "
            f"macro={macro:.4f} "
            f"corrupted={record['val_corrupted']:.4f} "
            f"k2={record['val_k2']:.4f}",
            flush=True
        )

        if score > best_score+1e-6:
            best_score = score
            best_epoch = epoch
            stale = 0

            torch.save(
                {
                    "state": model.state_dict(),
                    "seed": seed,
                    "epoch": epoch,
                    "validation_score": score,
                    "args": vars(args),
                },
                checkpoint
            )
        else:
            stale += 1

        if stale >= args.patience:
            break

    payload = torch.load(
        checkpoint,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        payload["state"]
    )
    model.eval()

    return (
        model,
        history,
        {
            "seed": seed,
            "method": METHOD,
            "best_epoch": best_epoch,
            "validation_score": best_score,
            "checkpoint": str(checkpoint),
        }
    )


def evaluate_model(
    model, graphs, device,
    seed, domain, scenario
):
    result = B.evaluate(
        model, graphs, device,
        seed, domain, scenario
    )

    for row in result:
        row["method"] = METHOD

    return result


def evaluate_edge_audit(
    model, graphs, device,
    seed, domain, scenario
):
    """
    Diagnostic only.
    Ground-truth edges are inspected AFTER forward
    for calculating held-out edge metrics.

    They are not fed to the neural network.
    """

    records = []

    for graph in graphs:
        model.eval()

        with torch.no_grad():
            batch = B.tensor_graph(
                graph,
                device,
                training=False
            )

            output = model(batch)

            probs = torch.sigmoid(
                output[2]
            ).cpu().numpy()

        mask = graph["cand"] > 0
        truth = graph["truth"][mask]
        prediction = probs[mask]

        if len(prediction) == 0:
            continue

        positive = truth == 1
        negative = truth == 0

        # This is a diagnostic score, not
        # a per-edge accuracy claim.
        records.append({
            "seed": seed,
            "domain": domain,
            "scenario": scenario,
            "condition": graph["condition"],
            "family": graph["family"],
            "case_id": graph["case_id"],
            "candidate_edges": int(
                mask.sum()
            ),
            "true_candidate_edges": int(
                positive.sum()
            ),
            "mean_positive_score": (
                float(prediction[positive].mean())
                if positive.any() else np.nan
            ),
            "mean_negative_score": (
                float(prediction[negative].mean())
                if negative.any() else np.nan
            ),
        })

    return records


def graph_ablation(
    model, graphs, device,
    seed, domain, scenario
):
    records = []

    for graph in graphs:
        before, _, _, _ = B.predict_one(
            model, graph, device
        )

        gold = graph["gold"]

        for intervention in (
            "remove_observed",
            "remove_witness",
            "remove_all_structure"
        ):
            modified = dict(graph)

            if intervention in (
                "remove_observed",
                "remove_all_structure"
            ):
                modified["obs"] = (
                    np.zeros_like(
                        graph["obs"]
                    )
                )

            if intervention in (
                "remove_witness",
                "remove_all_structure"
            ):
                modified["witness"] = (
                    np.zeros_like(
                        graph["witness"]
                    )
                )

            if intervention == (
                "remove_all_structure"
            ):
                modified["cand"] = (
                    np.zeros_like(
                        graph["cand"]
                    )
                )

            after, _, _, _ = B.predict_one(
                model, modified, device
            )

            records.append({
                "seed": seed,
                "domain": domain,
                "scenario": scenario,
                "condition": graph["condition"],
                "family": graph["family"],
                "case_id": graph["case_id"],
                "method": METHOD,
                "intervention": intervention,
                "before_exact": int(
                    before == gold
                ),
                "after_exact": int(
                    after == gold
                ),
                "prediction_changed": int(
                    before != after
                ),
                "accuracy_drop": (
                    int(before == gold)
                    - int(after == gold)
                ),
            })

    return records


def prediction_key(row):
    return (
        int(row["seed"]),
        str(row["domain"]),
        str(row["scenario"]),
        str(row["condition"]),
        str(row["family"]),
        str(row["case_id"])
    )


def compare_to_frozen(
    new_rows,
    baseline_paths,
    seeds,
    iterations=2000
):
    """
    Reads previous predictions only.

    Requires exact one-to-one pairing across
    all frozen baseline methods.

    No old checkpoints or retraining required.
    """

    methods = ("M0", "M1", "M2", "M3", "M3R")
    old_rows = []

    for path in baseline_paths:
        frame = pd.read_csv(
            path,
            keep_default_na=False
        )

        old_rows.extend(
            frame.to_dict("records")
        )

    index = defaultdict(dict)

    for row in old_rows:
        if int(row["seed"]) not in seeds:
            continue

        method = str(row["method"])

        if method not in methods:
            continue

        key = prediction_key(row)

        if method in index[key]:
            raise ValueError(
                "Duplicate frozen prediction: "
                + str((key, method))
            )

        index[key][method] = row

    new_keys = set()

    for row in new_rows:
        key = prediction_key(row)

        if key in new_keys:
            raise ValueError(
                "Duplicate new prediction: "
                + str(key)
            )

        new_keys.add(key)

        found = set(index[key])
        missing = set(methods)-found

        if missing:
            raise ValueError(
                "Frozen prediction pairing failed. "
                f"key={key}, missing={missing}"
            )

        # Ensure comparison is about the SAME gold.
        for method in methods:
            old = index[key][method]

            if (
                str(old["gold"]) != str(row["gold"])
                or int(old["gold_count"])
                != int(row["gold_count"])
            ):
                raise ValueError(
                    "Gold mismatch: "
                    + str((key, method))
                )

    comparison_rows = []
    condition_rows = []

    domains = sorted({
        row["domain"] for row in new_rows
    })

    for domain in domains:
        for scenario in SCENARIOS:
            subset = [
                row for row in new_rows
                if row["domain"] == domain
                and row["scenario"] == scenario
            ]

            for baseline in methods:
                family_deltas = defaultdict(list)
                family_deltas_by_condition = (
                    defaultdict(
                        lambda: defaultdict(list)
                    )
                )

                n_pairs = 0

                for row in subset:
                    key = prediction_key(row)
                    old = index[key][baseline]

                    delta = (
                        float(row["exact"])
                        - float(old["exact"])
                    )

                    family = str(row["family"])
                    condition = str(row["condition"])

                    family_deltas[
                        family
                    ].append(delta)

                    family_deltas_by_condition[
                        condition
                    ][family].append(delta)

                    n_pairs += 1

                if not family_deltas:
                    continue

                def bootstrap(grouped, salt):
                    values = np.asarray([
                        float(np.mean(v))
                        for v in grouped.values()
                    ])

                    rng = np.random.default_rng(
                        stable_seed(
                            domain, scenario,
                            baseline, salt
                        )
                    )

                    boot = np.empty(iterations)

                    for b in range(iterations):
                        ix = rng.integers(
                            0, len(values),
                            size=len(values)
                        )
                        boot[b] = values[ix].mean()

                    return (
                        float(values.mean()),
                        float(np.quantile(
                            boot, .025
                        )),
                        float(np.quantile(
                            boot, .975
                        ))
                    )

                mean, lo, hi = bootstrap(
                    family_deltas, "all"
                )

                comparison_rows.append({
                    "domain": domain,
                    "scenario": scenario,
                    "baseline": baseline,
                    "challenger": METHOD,
                    "families": len(family_deltas),
                    "paired_cases": n_pairs,
                    "delta_exact": mean,
                    "ci_low": lo,
                    "ci_high": hi
                })

                for condition, grouped in (
                    family_deltas_by_condition.items()
                ):
                    mean, lo, hi = bootstrap(
                        grouped, condition
                    )

                    condition_rows.append({
                        "domain": domain,
                        "scenario": scenario,
                        "condition": condition,
                        "baseline": baseline,
                        "challenger": METHOD,
                        "families": len(grouped),
                        "delta_exact": mean,
                        "ci_low": lo,
                        "ci_high": hi
                    })

    return comparison_rows, condition_rows


def aggregate(rows, keys):
    groups = defaultdict(list)

    for row in rows:
        key = tuple(
            row[k] for k in keys
        )
        groups[key].append(row)

    result = []

    for key, subset in sorted(
        groups.items()
    ):
        record = dict(zip(keys, key))
        record["n"] = len(subset)
        record["families"] = len({
            r["family"] for r in subset
        })

        for metric in (
            "exact", "f1",
            "precision", "recall",
            "top3_recall"
        ):
            record[metric] = float(np.mean([
                r[metric] for r in subset
            ]))

        record["count_accuracy"] = (
            float(np.mean([
                r["gold_count"]
                == r["predicted_count"]
                for r in subset
            ]))
        )

        result.append(record)

    return result


def necessity_aggregate(rows):
    groups = defaultdict(list)

    for row in rows:
        key = (
            row["domain"],
            row["scenario"],
            row["condition"],
            row["intervention"]
        )
        groups[key].append(row)

    result = []

    for key, group in sorted(
        groups.items()
    ):
        result.append({
            "domain": key[0],
            "scenario": key[1],
            "condition": key[2],
            "intervention": key[3],
            "n": len(group),
            "before_exact": float(np.mean([
                r["before_exact"]
                for r in group
            ])),
            "after_exact": float(np.mean([
                r["after_exact"]
                for r in group
            ])),
            "accuracy_drop": float(np.mean([
                r["accuracy_drop"]
                for r in group
            ])),
            "prediction_changed": float(np.mean([
                r["prediction_changed"]
                for r in group
            ]))
        })

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out",
        default="results/mug_evidence_final"
    )
    parser.add_argument(
        "--seeds",
        default="1109,1117,1123,1139,1151"
    )
    parser.add_argument(
        "--multi-families",
        type=int, default=240
    )
    parser.add_argument(
        "--ood-families",
        type=int, default=110
    )
    parser.add_argument(
        "--epochs", type=int, default=20
    )
    parser.add_argument(
        "--patience", type=int, default=5
    )
    parser.add_argument(
        "--hidden", type=int, default=64
    )
    parser.add_argument(
        "--layers", type=int, default=3
    )
    parser.add_argument(
        "--lr", type=float, default=.001
    )
    parser.add_argument(
        "--max-nodes",
        type=int, default=512
    )
    parser.add_argument(
        "--max-origins",
        type=int, default=5
    )
    parser.add_argument(
        "--silent-rate",
        type=float, default=.30
    )
    parser.add_argument(
        "--edge-weight",
        type=float, default=.30
    )
    parser.add_argument(
        "--aug-weight",
        type=float, default=.50
    )
    parser.add_argument(
        "--consistency-weight",
        type=float, default=.10
    )
    parser.add_argument(
        "--compare-frozen",
        action="store_true"
    )
    parser.add_argument(
        "--device", default="auto"
    )

    args = parser.parse_args()

    if args.max_origins < 2:
        raise ValueError(
            "M3E needs max_origins >= 2"
        )

    seeds = [
        int(x)
        for x in args.seeds.split(",")
    ]

    out = ROOT / args.out
    out.mkdir(
        parents=True, exist_ok=True
    )

    checkpoint_dir = out / "checkpoints"
    checkpoint_dir.mkdir(
        exist_ok=True
    )

    if args.device == "auto":
        device = (
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )
    else:
        device = args.device

    torch.set_num_threads(
        min(4, os.cpu_count() or 1)
    )

    train_raw, val_raw, test_sets = (
        dataset_split(args)
    )

    OLD.check_overlap({
        "train": train_raw,
        "validation": val_raw,
        **test_sets
    })

    print(
        "[DATA]",
        f"train={len(train_raw)}",
        f"val={len(val_raw)}",
        f"test={ {k:len(v) for k,v in test_sets.items()} }",
        f"device={device}",
        flush=True
    )

    train_gold_counts = {
        len(B.as_items(y["gold"]))
        for _, y in train_raw
    }

    if not {1, 2}.issubset(
        train_gold_counts
    ):
        raise ValueError(
            "Training requires both K=1 and K=2"
        )

    predictions = []
    necessity = []
    edge_audit = []
    training = []
    history = []

    for seed in seeds:
        print(
            f"\n[SEED START] {seed}",
            flush=True
        )

        B.seed_all(seed)

        prepared = {
            scenario: prepare(
                train_raw, seed, scenario, args
            )
            for scenario in SCENARIOS
        }

        OLD.check_alignment(prepared)

        validation = prepare(
            val_raw, seed, "original", args
        )

        checkpoint = (
            checkpoint_dir /
            f"M3E_seed{seed}.pt"
        )

        model, hist, info = train_model(
            args,
            prepared,
            validation,
            seed,
            device,
            checkpoint
        )

        history.extend(hist)
        training.append(info)

        for domain, raw in (
            test_sets.items()
        ):
            for scenario in SCENARIOS:
                graphs = prepare(
                    raw, seed, scenario, args
                )

                predictions.extend(
                    evaluate_model(
                        model, graphs, device,
                        seed, domain, scenario
                    )
                )

                # Structural interventions using
                # original-quality witness setting.
                if scenario == "original":
                    necessity.extend(
                        graph_ablation(
                            model, graphs, device,
                            seed, domain, scenario
                        )
                    )

                    edge_audit.extend(
                        evaluate_edge_audit(
                            model, graphs, device,
                            seed, domain, scenario
                        )
                    )

                print(
                    f"[EVAL] seed={seed} "
                    f"domain={domain} "
                    f"scenario={scenario} "
                    f"n={len(graphs)}",
                    flush=True
                )

        write_csv(
            out/"predictions.csv",
            predictions
        )
        write_csv(
            out/"necessity.csv",
            necessity
        )
        write_csv(
            out/"edge_audit.csv",
            edge_audit
        )
        write_csv(
            out/"training.csv",
            training
        )
        write_csv(
            out/"history.csv",
            history
        )

        write_csv(
            out/"summary.csv",
            aggregate(
                predictions,
                (
                    "domain",
                    "scenario",
                    "condition",
                    "method"
                )
            )
        )

        print(
            f"[SEED COMPLETE] {seed}",
            flush=True
        )

    write_csv(
        out/"necessity_summary.csv",
        necessity_aggregate(necessity)
    )

    if args.compare_frozen:
        baseline_paths = [
            ROOT /
            "results/mug_mixed_final/predictions.csv",
            ROOT /
            "results/mug_robust_final/m3r_predictions.csv"
        ]

        incremental, condition = (
            compare_to_frozen(
                predictions,
                baseline_paths,
                seeds
            )
        )

        write_csv(
            out/"incremental_ci.csv",
            incremental
        )

        write_csv(
            out/"condition_ci.csv",
            condition
        )

        print(
            "[PASS] All frozen models paired",
            flush=True
        )

    print("\n===== M3E EXACT MATCH =====")

    for domain in test_sets:
        for condition in (
            "informative",
            "missing",
            "corrupted"
        ):
            subset = [
                r for r in predictions
                if r["domain"] == domain
                and r["scenario"] == "original"
                and r["condition"] == condition
            ]

            if subset:
                print(
                    f"{domain:15s} "
                    f"{condition:12s} "
                    f"Exact={np.mean([r['exact'] for r in subset]):.5f} "
                    f"F1={np.mean([r['f1'] for r in subset]):.5f}",
                    flush=True
                )

    print(
        "[DONE] EVIDENCE-VALIDATED MUG-GNN",
        flush=True
    )


if __name__ == "__main__":
    main()
