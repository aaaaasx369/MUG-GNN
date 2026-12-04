#!/usr/bin/env python3
"""
MUG-GNN Corruption-Robust Final (M3R)

Requires:
  scripts/90_mug_final.py
  scripts/91_mug_mixed_final.py
  results/mug_mixed_final/predictions.csv

Main goals:
  1. First Unsupported Mutation Localization
  2. Multi-Origin localization with predicted K
  3. Robustness to incomplete/corrupted DAG
  4. Graph necessity and structural ablation
  5. Paired comparison against frozen M0-M3

No test gold, true edges or gold count is passed
to model.forward().

Only train true_edges are used for an auxiliary
edge-supervision loss. OOD and held-out sets are
never used for optimization or model selection.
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

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OLD = load_script("91_mug_mixed_final.py", "mug_previous_91")
B = OLD.B

SCENARIOS = OLD.SCENARIOS
BASELINE_METHODS = ("M0", "M1", "M2", "M3")


def stable_seed(*values):
    raw = hashlib.sha256(
        "|".join(map(str, values)).encode()
    ).digest()
    return int.from_bytes(raw[:8], "big") % (2**32)


def write_csv(path, rows):
    if not rows:
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(".tmp")

    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    os.replace(tmp, path)


def make_splits(args):
    # Same benchmark configuration and family partition
    # as 91_mug_mixed_final.py.

    id_train = OLD.namespace(
        B.AU.read_id("train"), "ID"
    )
    id_val = OLD.namespace(
        B.AU.read_id("val"), "ID"
    )
    id_test = OLD.namespace(
        B.AU.read_id("test"), "ID"
    )

    multi_all = OLD.namespace(
        B.AU.generate_multi(
            args.multi_families, 20261111
        ),
        "MULTI"
    )

    multi_train, multi_val, multi_test = (
        OLD.family_partition(
            multi_all, seed=20261111
        )
    )

    ood = OLD.namespace([
        (B.AU.visible(x), y)
        for x, y in B.AU.AS.generate_ood(
            B.AU.V71,
            args.ood_families,
            987654
        )
    ], "OOD")

    OLD.check_overlap({
        "id_train": id_train,
        "id_val": id_val,
        "id_test": id_test,
        "multi_train": multi_train,
        "multi_val": multi_val,
        "multi_test": multi_test,
    })

    return (
        id_train + multi_train,
        id_val + multi_val,
        {
            "id_test": id_test,
            "multi_heldout": multi_test,
            "single_ood": ood,
        }
    )


class RobustMutationGNN(B.MutationGNN):
    """
    Graph model with learned edge reliability.

    Edge weight is learned from observable:
      node features
      node-pair features
      observed edge indicator
      candidate indicator
      witness evidence
      observed in/out degrees

    It is NOT given the true corruption condition
    or the true adjacency at test time.
    """

    def __init__(
        self, hidden=64, layers=3,
        dropout=.15, max_origins=5
    ):
        super().__init__(
            mode="M3",
            hidden=hidden,
            layers=layers,
            dropout=dropout,
            max_origins=max_origins
        )

        self.reliability_net = nn.Sequential(
            nn.Linear(hidden * 4 + 5, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1)
        )

        self.graph_scale = nn.Parameter(
            torch.tensor(0.0)
        )

    def forward(self, g):
        x = g["x"]
        observed = g["obs"]
        candidate = g["cand"]
        witness = g["witness"]

        h0 = self.project(x)
        n = h0.shape[0]

        src = h0[:, None, :].expand(
            n, n, -1
        )
        dst = h0[None, :, :].expand(
            n, n, -1
        )

        indeg = observed.sum(dim=0)
        outdeg = observed.sum(dim=1)

        src_degree = (
            torch.log1p(outdeg)[:, None]
            .expand(n, n)
        )
        dst_degree = (
            torch.log1p(indeg)[None, :]
            .expand(n, n)
        )

        edge_input = torch.cat([
            src,
            dst,
            torch.abs(src-dst),
            src*dst,
            observed[..., None],
            candidate[..., None],
            witness[..., None],
            src_degree[..., None],
            dst_degree[..., None],
        ], dim=-1)

        edge_logits = self.reliability_net(
            edge_input
        ).squeeze(-1)

        reliability = torch.sigmoid(
            edge_logits
        )

        # Candidate edges are an admissible search
        # space, NOT assumed to be ground-truth edges.
        #
        # The observed indicator can support or harm
        # an edge, but cannot force it to be accepted.
        #
        # The model must learn how to use the signals.
        adjacency = (
            candidate
            * reliability
            * (0.35 + 0.65*observed)
        )

        # Witness observations are noisy, not gold.
        adjacency = adjacency + (
            0.20 * candidate * witness
        )

        adjacency = torch.clamp(
            adjacency, 0.0, 1.0
        )

        # Learned overall structural contribution.
        adjacency = (
            torch.sigmoid(self.graph_scale)
            * adjacency
        )

        h = h0

        for layer in self.layers:
            h = layer(h, adjacency)
            h = F.dropout(
                h,
                p=self.dropout,
                training=self.training
            )

        node_logits = self.origin_head(
            h
        ).squeeze(-1)

        target_idx = int(
            torch.argmax(
                x[:, B.DIM]
            ).item()
        )

        pooled = torch.cat([
            h.mean(dim=0),
            h[target_idx],
        ], dim=0)

        count_logits = self.count_head(
            pooled
        )

        return node_logits, count_logits, edge_logits


def perturb_graph(graph, rng, drop_rate=.25,
                  replace_rate=.25):
    """
    Train-only perturbation using OBSERVABLE edges.

    No true_edges / gold are consulted to choose
    which observed edges are removed or inserted.
    """
    modified = dict(graph)

    observed = np.array(
        graph["obs"], copy=True
    )
    candidate = graph["cand"]

    existing = np.argwhere(observed > 0)
    absent = np.argwhere(
        (candidate > 0) & (observed == 0)
    )

    if len(existing):
        remove = rng.random(
            len(existing)
        ) < drop_rate

        for u, v in existing[remove]:
            observed[u, v] = 0.

    if len(absent):
        count = min(
            len(absent),
            int(round(
                len(existing)*replace_rate
            ))
        )

        if count > 0:
            indices = rng.choice(
                len(absent),
                size=count,
                replace=False
            )

            for u, v in absent[indices]:
                observed[u, v] = 1.

    modified["obs"] = observed
    return modified


def train_one(args, train_data, val_data,
              seed, device, checkpoint):

    B.seed_all(seed)

    model = RobustMutationGNN(
        hidden=args.hidden,
        layers=args.layers,
        max_origins=args.max_origins
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    best_score = -float("inf")
    best_epoch = 0
    stale = 0
    history = []

    original = train_data["original"]
    n = len(original)

    for scenario in SCENARIOS:
        if len(train_data[scenario]) != n:
            raise ValueError(
                "Scenario alignment mismatch"
            )

    for epoch in range(1, args.epochs+1):
        model.train()

        rng = np.random.default_rng(
            stable_seed(seed, epoch, "training")
        )
        order = rng.permutation(n)

        losses = []

        for i in order:
            scenario = SCENARIOS[
                int(rng.integers(
                    len(SCENARIOS)
                ))
            ]

            graph = train_data[scenario][int(i)]

            # Original training observation.
            g0 = B.tensor_graph(
                graph, device,
                training=True
            )

            # Additional graph corruption / missingness.
            noise_level = float(
                rng.choice(
                    [0.0, 0.15, 0.30, 0.45]
                )
            )

            augmented = perturb_graph(
                graph,
                rng,
                drop_rate=noise_level,
                replace_rate=noise_level
            )

            g1 = B.tensor_graph(
                augmented, device,
                training=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            out0 = model(g0)
            out1 = model(g1)

            supervised0 = B.loss_fn(
                model, g0, out0
            )
            supervised1 = B.loss_fn(
                model, g1, out1
            )

            # Consistency only between controlled
            # perturbations of the SAME train example.
            # Supervised loss prevents trivial collapse.
            p0 = torch.sigmoid(out0[0])
            p1 = torch.sigmoid(out1[0])

            consistency = F.mse_loss(
                p0, p1
            )

            k0 = F.softmax(out0[1], dim=0)
            k1 = F.softmax(out1[1], dim=0)

            count_consistency = F.mse_loss(
                k0, k1
            )

            loss = (
                supervised0
                + args.aug_weight*supervised1
                + args.consistency_weight*consistency
                + 0.05*count_consistency
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Nonfinite loss seed={seed}"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.0
            )
            optimizer.step()

            losses.append(
                float(loss.item())
            )

        # Validation uses held-out ID + multi
        # families only; no test/ood tuning.
        model.eval()

        val_rows = B.evaluate(
            model,
            val_data,
            device,
            seed,
            "validation",
            "original"
        )

        # Treat corruption groups fairly during
        # checkpoint selection, instead of optimizing
        # only easy informative cases.
        condition_exact = defaultdict(list)

        for row in val_rows:
            condition_exact[
                row["condition"]
            ].append(float(row["exact"]))

        macro_exact = float(np.mean([
            np.mean(v)
            for v in condition_exact.values()
        ]))

        overall_exact = float(np.mean([
            r["exact"]
            for r in val_rows
        ]))

        overall_f1 = float(np.mean([
            r["f1"]
            for r in val_rows
        ]))

        score = (
            0.55*macro_exact
            + 0.30*overall_exact
            + 0.15*overall_f1
        )

        record = {
            "seed": seed,
            "epoch": epoch,
            "train_loss": float(
                np.mean(losses)
            ),
            "val_macro_exact": macro_exact,
            "val_exact": overall_exact,
            "val_f1": overall_f1,
            "selection_score": score,
        }

        for condition, values in (
            condition_exact.items()
        ):
            record[
                "val_" + condition
            ] = float(np.mean(values))

        history.append(record)

        print(
            f"[TRAIN] seed={seed} "
            f"epoch={epoch:02d} "
            f"loss={record['train_loss']:.4f} "
            f"val_exact={overall_exact:.4f} "
            f"macro={macro_exact:.4f} "
            f"f1={overall_f1:.4f}",
            flush=True
        )

        if score > best_score+1e-6:
            best_score = score
            best_epoch = epoch
            stale = 0

            torch.save({
                "state": model.state_dict(),
                "seed": seed,
                "epoch": epoch,
                "score": score,
                "args": vars(args),
            }, checkpoint)
        else:
            stale += 1

        if stale >= args.patience:
            break

    state = torch.load(
        checkpoint,
        map_location=device,
        weights_only=False
    )
    model.load_state_dict(state["state"])
    model.eval()

    return model, history, {
        "seed": seed,
        "method": "M3R",
        "best_epoch": best_epoch,
        "validation_score": best_score,
        "checkpoint": str(checkpoint),
    }


def evaluate_robust(
    model, graphs, device,
    seed, domain, scenario
):
    rows = B.evaluate(
        model, graphs, device,
        seed, domain, scenario
    )

    for row in rows:
        row["method"] = "M3R"

    return rows


def graph_ablation(
    model, graph, device,
    seed, domain, scenario
):
    original, _, _, _ = B.predict_one(
        model, graph, device
    )

    gold = graph["gold"]
    rows = []

    for action in (
        "remove_observed",
        "remove_all_structure",
        "remove_witness",
    ):
        changed = dict(graph)

        if action in (
            "remove_observed",
            "remove_all_structure"
        ):
            changed["obs"] = np.zeros_like(
                graph["obs"]
            )

        if action in (
            "remove_witness",
            "remove_all_structure"
        ):
            changed["witness"] = np.zeros_like(
                graph["witness"]
            )

        if action == "remove_all_structure":
            changed["cand"] = np.zeros_like(
                graph["cand"]
            )

        prediction, _, _, _ = B.predict_one(
            model, changed, device
        )

        rows.append({
            "seed": seed,
            "domain": domain,
            "scenario": scenario,
            "condition": graph["condition"],
            "family": graph["family"],
            "case_id": graph["case_id"],
            "method": "M3R",
            "intervention": action,
            "before_exact": int(
                original == gold
            ),
            "after_exact": int(
                prediction == gold
            ),
            "prediction_changed": int(
                prediction != original
            ),
            "accuracy_drop": (
                int(original == gold)
                - int(prediction == gold)
            ),
        })

    return rows


def key_of(row):
    return (
        int(row["seed"]),
        str(row["domain"]),
        str(row["scenario"]),
        str(row["condition"]),
        str(row["family"]),
        str(row["case_id"]),
    )


def load_baselines(path, seeds):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            "Previous final baseline missing: "
            + str(path)
        )

    rows = pd.read_csv(
        path,
        keep_default_na=False
    ).to_dict("records")

    return [
        r for r in rows
        if int(r["seed"]) in seeds
        and r["method"] in BASELINE_METHODS
    ]


def comparison(rows, baseline_methods,
               iterations=1500):
    index = defaultdict(dict)

    for row in rows:
        index[key_of(row)][
            str(row["method"])
        ] = row

    summary = []

    domains = sorted({
        r["domain"]
        for r in rows
        if r["method"] == "M3R"
    })

    for domain in domains:
        for scenario in SCENARIOS:
            for baseline in baseline_methods:
                grouped = defaultdict(list)
                pairs = 0

                for key, methods in index.items():
                    if (
                        key[1] != domain
                        or key[2] != scenario
                    ):
                        continue

                    if (
                        baseline not in methods
                        or "M3R" not in methods
                    ):
                        continue

                    old = methods[baseline]
                    new = methods["M3R"]

                    difference = (
                        float(new["exact"])
                        - float(old["exact"])
                    )

                    grouped[
                        str(new["family"])
                    ].append(difference)
                    pairs += 1

                if not grouped:
                    raise ValueError(
                        "No paired predictions for "
                        + domain + "/" + scenario
                        + "/" + baseline
                    )

                values = np.asarray([
                    np.mean(v)
                    for v in grouped.values()
                ])

                rng = np.random.default_rng(
                    stable_seed(
                        domain, scenario,
                        baseline, "M3R"
                    )
                )

                boot = np.empty(iterations)

                for i in range(iterations):
                    sample = rng.integers(
                        0, len(values),
                        size=len(values)
                    )
                    boot[i] = values[sample].mean()

                summary.append({
                    "domain": domain,
                    "scenario": scenario,
                    "baseline": baseline,
                    "challenger": "M3R",
                    "n_families": len(values),
                    "paired_cases": pairs,
                    "delta_exact": float(
                        values.mean()
                    ),
                    "ci_low": float(
                        np.quantile(boot, .025)
                    ),
                    "ci_high": float(
                        np.quantile(boot, .975)
                    ),
                })

    return summary


def report_summary(rows):
    groups = defaultdict(list)

    for row in rows:
        key = (
            row["domain"],
            row["scenario"],
            row["condition"],
            row["method"]
        )
        groups[key].append(row)

    records = []

    for key, group in sorted(groups.items()):
        records.append({
            "domain": key[0],
            "scenario": key[1],
            "condition": key[2],
            "method": key[3],
            "n": len(group),
            "exact": float(np.mean([
                float(r["exact"])
                for r in group
            ])),
            "f1": float(np.mean([
                float(r["f1"])
                for r in group
            ])),
            "count_accuracy": float(np.mean([
                int(r["gold_count"])
                == int(r["predicted_count"])
                for r in group
            ])),
        })

    return records


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--out",
        default="results/mug_robust_final"
    )
    p.add_argument(
        "--baseline",
        default="results/mug_mixed_final/predictions.csv"
    )
    p.add_argument(
        "--seeds",
        default="1109,1117,1123,1139,1151"
    )
    p.add_argument(
        "--multi-families",
        type=int, default=240
    )
    p.add_argument(
        "--ood-families",
        type=int, default=110
    )
    p.add_argument(
        "--epochs",
        type=int, default=20
    )
    p.add_argument(
        "--patience",
        type=int, default=5
    )
    p.add_argument(
        "--hidden",
        type=int, default=64
    )
    p.add_argument(
        "--layers",
        type=int, default=3
    )
    p.add_argument(
        "--lr",
        type=float, default=.001
    )
    p.add_argument(
        "--max-nodes",
        type=int, default=512
    )
    p.add_argument(
        "--max-origins",
        type=int, default=5
    )
    p.add_argument(
        "--silent-rate",
        type=float, default=.30
    )
    p.add_argument(
        "--aug-weight",
        type=float, default=.5
    )
    p.add_argument(
        "--consistency-weight",
        type=float, default=.10
    )
    p.add_argument(
        "--device", default="auto"
    )

    args = p.parse_args()

    seeds = [
        int(x)
        for x in args.seeds.split(",")
    ]

    output = ROOT / args.out
    output.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)

    if args.device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    else:
        device = args.device

    torch.set_num_threads(
        min(4, os.cpu_count() or 1)
    )

    train_raw, val_raw, test_sets = (
        make_splits(args)
    )

    baselines = load_baselines(
        ROOT / args.baseline,
        seeds
    )

    print(
        "[SPLITS]",
        "train=", len(train_raw),
        "validation=", len(val_raw),
        "test=", {
            k: len(v)
            for k, v in test_sets.items()
        },
        "device=", device,
        flush=True
    )

    print(
        "[BASELINE]",
        len(baselines),
        "frozen predictions loaded",
        flush=True
    )

    all_predictions = []
    all_necessity = []
    all_training = []
    all_history = []

    for seed in seeds:
        print(
            f"\n[SEED START] {seed}",
            flush=True
        )

        prepared = {
            scenario: OLD.prepare_graphs(
                train_raw,
                seed,
                scenario,
                args
            )
            for scenario in SCENARIOS
        }

        OLD.check_alignment(prepared)

        validation = OLD.prepare_graphs(
            val_raw,
            seed,
            "original",
            args
        )

        checkpoint = checkpoints / (
            f"M3R_seed{seed}.pt"
        )

        model, history, training = (
            train_one(
                args,
                prepared,
                validation,
                seed,
                device,
                checkpoint
            )
        )

        all_training.append(training)
        all_history.extend(history)

        for domain, raw in test_sets.items():
            for scenario in SCENARIOS:
                graphs = OLD.prepare_graphs(
                    raw,
                    seed,
                    scenario,
                    args
                )

                predictions = evaluate_robust(
                    model,
                    graphs,
                    device,
                    seed,
                    domain,
                    scenario
                )

                all_predictions.extend(
                    predictions
                )

                if scenario == "original":
                    for graph in graphs:
                        all_necessity.extend(
                            graph_ablation(
                                model,
                                graph,
                                device,
                                seed,
                                domain,
                                scenario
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
            output / "m3r_predictions.csv",
            all_predictions
        )
        write_csv(
            output / "m3r_necessity.csv",
            all_necessity
        )
        write_csv(
            output / "m3r_training.csv",
            all_training
        )
        write_csv(
            output / "m3r_history.csv",
            all_history
        )

        print(
            f"[SEED COMPLETE] {seed}",
            flush=True
        )

    # Require every new prediction to have a
    # matching frozen baseline for each M0-M3.
    baseline_index = defaultdict(set)

    for row in baselines:
        baseline_index[
            key_of(row)
        ].add(row["method"])

    for row in all_predictions:
        found = baseline_index.get(
            key_of(row), set()
        )
        missing = (
            set(BASELINE_METHODS)-found
        )

        if missing:
            raise ValueError(
                "Baseline pairing mismatch: "
                + str(key_of(row))
                + " missing "
                + str(missing)
            )

    joined = baselines + all_predictions

    write_csv(
        output / "comparison_summary.csv",
        report_summary(joined)
    )

    write_csv(
        output / "incremental_ci.csv",
        comparison(
            joined,
            BASELINE_METHODS
        )
    )

    necessity_summary = []

    grouped = defaultdict(list)

    for row in all_necessity:
        key = (
            row["domain"],
            row["condition"],
            row["intervention"]
        )
        grouped[key].append(row)

    for key, rows in sorted(grouped.items()):
        necessity_summary.append({
            "domain": key[0],
            "condition": key[1],
            "intervention": key[2],
            "n": len(rows),
            "before_exact": float(np.mean([
                r["before_exact"] for r in rows
            ])),
            "after_exact": float(np.mean([
                r["after_exact"] for r in rows
            ])),
            "accuracy_drop": float(np.mean([
                r["accuracy_drop"] for r in rows
            ])),
            "prediction_change": float(np.mean([
                r["prediction_changed"] for r in rows
            ])),
        })

    write_csv(
        output / "necessity_summary.csv",
        necessity_summary
    )

    print(
        "\n===== M3R FINAL RESULTS ====="
    )

    for domain in test_sets:
        for condition in (
            "informative",
            "missing",
            "corrupted"
        ):
            rows = [
                r for r in all_predictions
                if r["domain"] == domain
                and r["scenario"] == "original"
                and r["condition"] == condition
            ]

            if rows:
                print(
                    f"{domain:15s} "
                    f"{condition:12s} "
                    f"Exact={np.mean([r['exact'] for r in rows]):.5f} "
                    f"F1={np.mean([r['f1'] for r in rows]):.5f}",
                    flush=True
                )

    print(
        "[DONE] CORRUPTION-ROBUST MUG-GNN",
        flush=True
    )


if __name__ == "__main__":
    main()
