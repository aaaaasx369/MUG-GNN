#!/usr/bin/env python3
"""
MUG-GNN Mixed-Origin Final

Train:
  - ID single-origin
  - family-disjoint multi-origin
  - learned origin cardinality K

Evaluate:
  - ID test
  - held-out multi-origin
  - single-origin OOD
  - missing / corrupted / informative
  - witness quality
  - graph ablation
  - paired family bootstrap

Reuses:
  90_mug_final.py
  75_mug_e7au_av_aw.py
  78_mug_e7az.py

Never passes test gold, gold count or true edges
to the neural network forward pass.
"""

import argparse
import csv
import hashlib
import importlib.util
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
BASE_PATH = ROOT / "scripts/90_mug_final.py"

if not BASE_PATH.exists():
    raise FileNotFoundError(BASE_PATH)

spec = importlib.util.spec_from_file_location(
    "mug_final_existing_90", BASE_PATH
)
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

MODES = ("M0", "M1", "M2", "M3")
SCENARIOS = (
    "original", "weak", "inverted", "no_witness"
)


def strict_tensor_graph(graph, device, training=False):
    fields = ("x", "obs", "cand", "witness")

    if training:
        fields += ("labels", "truth")

    return {
        field: torch.as_tensor(
            graph[field],
            dtype=torch.float32,
            device=device
        )
        for field in fields
    }


# Force strict inference separation.
B.tensor_graph = strict_tensor_graph


def stable_seed(*values):
    raw = hashlib.sha256(
        "|".join(map(str, values)).encode()
    ).digest()

    return int.from_bytes(
        raw[:8], "little"
    ) % (2**32)


def family_key(record):
    return str(record[1]["family"])


def namespace(records, prefix):
    result = []

    for x, y in records:
        yy = dict(y)
        yy["family"] = (
            prefix + "::" + str(y["family"])
        )
        result.append((x, yy))

    return result


def family_partition(
    records,
    train_ratio=0.60,
    val_ratio=0.20,
    seed=20261111
):
    families = sorted({
        family_key(record)
        for record in records
    })

    if len(families) < 5:
        raise ValueError(
            "Need at least 5 multi-origin families"
        )

    rng = np.random.default_rng(seed)
    rng.shuffle(families)

    a = max(
        1, int(len(families) * train_ratio)
    )
    b = max(
        a + 1,
        int(len(families) * (
            train_ratio + val_ratio
        ))
    )
    b = min(b, len(families) - 1)

    groups = [
        set(families[:a]),
        set(families[a:b]),
        set(families[b:])
    ]

    parts = [
        [
            record
            for record in records
            if family_key(record) in names
        ]
        for names in groups
    ]

    if any(not part for part in parts):
        raise ValueError(
            "Empty multi-origin split"
        )

    return parts


def check_overlap(groups):
    family_sets = {
        name: {
            family_key(record)
            for record in records
        }
        for name, records in groups.items()
    }

    for name, records in groups.items():
        if not records:
            raise ValueError(
                f"Empty dataset: {name}"
            )

    names = list(groups)

    for i, first in enumerate(names):
        for second in names[i + 1:]:
            common = (
                family_sets[first]
                & family_sets[second]
            )

            if common:
                raise ValueError(
                    f"Family leakage: "
                    f"{first} / {second}"
                )


def prepare_graphs(records, seed, scenario, args):
    items = B.AZ.prepare(
        B.AU,
        records,
        seed,
        scenario,
        args.silent_rate
    )

    graphs = [
        B.make_graph(
            x, y, witness,
            args.max_nodes
        )
        for x, y, witness in items
    ]

    for graph in graphs:
        if len(graph["gold"]) > args.max_origins:
            raise ValueError(
                "Gold count exceeds max_origins"
            )

    return graphs


def check_alignment(prepared):
    keys = lambda rows: [
        (
            g["family"],
            g["case_id"],
            g["condition"]
        )
        for g in rows
    ]

    reference = keys(prepared["original"])

    for scenario, graphs in prepared.items():
        if keys(graphs) != reference:
            raise RuntimeError(
                "Witness preparation misaligned: "
                + scenario
            )


def train_one(
    mode,
    prepared,
    validation,
    seed,
    device,
    args,
    checkpoint
):
    B.seed_all(
        seed + 100 * MODES.index(mode)
    )

    model = B.MutationGNN(
        mode=mode,
        hidden=args.hidden,
        layers=args.layers,
        max_origins=args.max_origins
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    best = -1.0
    best_epoch = 0
    stale = 0

    for epoch in range(1, args.epochs + 1):
        model.train()

        rng = np.random.default_rng(
            stable_seed(seed, mode, epoch)
        )

        indices = rng.permutation(
            len(prepared["original"])
        )

        losses = []

        for index in indices:
            if mode == "M3":
                scenario = SCENARIOS[
                    int(rng.integers(
                        0, len(SCENARIOS)
                    ))
                ]
            else:
                scenario = "original"

            graph = prepared[scenario][int(index)]

            batch = B.tensor_graph(
                graph,
                device,
                training=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            outputs = model(batch)
            loss = B.loss_fn(
                model, batch, outputs
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Invalid loss: {mode}"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.0
            )

            optimizer.step()
            losses.append(float(loss.item()))

        validation_rows = B.evaluate(
            model,
            validation,
            device,
            seed,
            "validation",
            "original"
        )

        exact = float(np.mean([
            r["exact"]
            for r in validation_rows
        ]))

        f1 = float(np.mean([
            r["f1"]
            for r in validation_rows
        ]))

        score = 0.7 * exact + 0.3 * f1

        print(
            f"[TRAIN] seed={seed} "
            f"mode={mode} epoch={epoch:02d} "
            f"loss={np.mean(losses):.4f} "
            f"val_exact={exact:.4f} "
            f"val_f1={f1:.4f}",
            flush=True
        )

        if score > best + 1e-6:
            best = score
            best_epoch = epoch
            stale = 0

            torch.save({
                "state": model.state_dict(),
                "seed": seed,
                "mode": mode,
                "best_epoch": best_epoch,
                "validation_score": best,
                "args": vars(args)
            }, checkpoint)

        else:
            stale += 1

        if stale >= args.patience:
            break

    payload = torch.load(
        checkpoint,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(payload["state"])
    model.eval()

    return model, {
        "seed": seed,
        "method": mode,
        "best_epoch": best_epoch,
        "validation_score": float(best),
        "checkpoint": str(checkpoint)
    }


def write_csv(path, rows):
    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp = path.with_suffix(".tmp")

    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    os.replace(temp, path)


def summarize(rows, fields):
    groups = defaultdict(list)

    for row in rows:
        key = tuple(
            row[field]
            for field in fields
        )
        groups[key].append(row)

    output = []

    for key, group in sorted(groups.items()):
        record = dict(zip(fields, key))

        record["n"] = len(group)
        record["n_families"] = len({
            r["family"] for r in group
        })

        for metric in (
            "exact",
            "f1",
            "precision",
            "recall",
            "top3_recall"
        ):
            record[metric] = float(np.mean([
                r[metric] for r in group
            ]))

        record["count_accuracy"] = float(
            np.mean([
                r["gold_count"]
                == r["predicted_count"]
                for r in group
            ])
        )

        output.append(record)

    return output


def paired_bootstrap(
    rows,
    metric="exact",
    iterations=2000
):
    index = defaultdict(dict)

    for row in rows:
        key = (
            row["seed"],
            row["domain"],
            row["scenario"],
            row["condition"],
            row["family"],
            row["case_id"]
        )
        index[key][row["method"]] = row

    result = []

    domains = sorted({
        r["domain"] for r in rows
    })

    for domain in domains:
        for scenario in SCENARIOS:

            for baseline, challenger in (
                ("M0", "M1"),
                ("M1", "M2"),
                ("M2", "M3"),
                ("M0", "M3")
            ):
                by_family = defaultdict(list)

                for key, predictions in index.items():
                    if (
                        key[1] != domain
                        or key[2] != scenario
                    ):
                        continue

                    if (
                        baseline not in predictions
                        or challenger not in predictions
                    ):
                        continue

                    difference = (
                        predictions[challenger][metric]
                        - predictions[baseline][metric]
                    )

                    by_family[key[4]].append(
                        float(difference)
                    )

                if not by_family:
                    continue

                values = np.asarray([
                    np.mean(group)
                    for group in by_family.values()
                ])

                rng = np.random.default_rng(
                    stable_seed(
                        domain,
                        scenario,
                        baseline,
                        challenger
                    )
                )

                bootstrap = np.empty(iterations)

                for i in range(iterations):
                    indices = rng.integers(
                        0,
                        len(values),
                        size=len(values)
                    )

                    bootstrap[i] = values[
                        indices
                    ].mean()

                result.append({
                    "domain": domain,
                    "scenario": scenario,
                    "baseline": baseline,
                    "challenger": challenger,
                    "metric": metric,
                    "families": len(values),
                    "paired_cases": sum(
                        len(v)
                        for v in by_family.values()
                    ),
                    "delta": float(values.mean()),
                    "ci_low": float(
                        np.quantile(bootstrap, 0.025)
                    ),
                    "ci_high": float(
                        np.quantile(bootstrap, 0.975)
                    )
                })

    return result


def origin_count_table(rows):
    groups = defaultdict(list)

    for row in rows:
        if row["scenario"] != "original":
            continue

        key = (
            row["domain"],
            row["method"],
            row["gold_count"],
            row["predicted_count"]
        )
        groups[key].append(row)

    output = []

    for key, group in sorted(groups.items()):
        output.append({
            "domain": key[0],
            "method": key[1],
            "gold_k": key[2],
            "predicted_k": key[3],
            "n": len(group),
            "exact": float(np.mean([
                r["exact"] for r in group
            ])),
            "f1": float(np.mean([
                r["f1"] for r in group
            ]))
        })

    return output


def graph_ablation(
    model,
    graph,
    device,
    seed,
    domain,
    scenario
):
    before, _, _, _ = B.predict_one(
        model, graph, device
    )

    gold = graph["gold"]

    base = {
        "seed": seed,
        "domain": domain,
        "scenario": scenario,
        "method": model.mode,
        "condition": graph["condition"],
        "family": graph["family"],
        "case_id": graph["case_id"],
        "before_exact": int(
            before == gold
        )
    }

    results = []

    for intervention in (
        "remove_observed",
        "remove_all_structure"
    ):
        modified = dict(graph)

        modified["obs"] = np.zeros_like(
            graph["obs"]
        )

        if intervention == "remove_all_structure":
            modified["cand"] = np.zeros_like(
                graph["cand"]
            )
            modified["witness"] = np.zeros_like(
                graph["witness"]
            )

        after, _, _, _ = B.predict_one(
            model,
            modified,
            device
        )

        results.append({
            **base,
            "intervention": intervention,
            "after_exact": int(
                after == gold
            ),
            "prediction_changed": int(
                before != after
            ),
            "delta_exact": (
                int(before == gold)
                - int(after == gold)
            )
        })

    return results


def necessity_summary(rows):
    groups = defaultdict(list)

    for row in rows:
        key = (
            row["domain"],
            row["scenario"],
            row["method"],
            row["intervention"]
        )
        groups[key].append(row)

    output = []

    for key, group in sorted(groups.items()):
        output.append({
            "domain": key[0],
            "scenario": key[1],
            "method": key[2],
            "intervention": key[3],
            "n": len(group),
            "families": len({
                r["family"] for r in group
            }),
            "before_exact": float(np.mean([
                r["before_exact"]
                for r in group
            ])),
            "after_exact": float(np.mean([
                r["after_exact"]
                for r in group
            ])),
            "prediction_change": float(np.mean([
                r["prediction_changed"]
                for r in group
            ])),
            "accuracy_drop": float(np.mean([
                r["delta_exact"]
                for r in group
            ]))
        })

    return output


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out",
        default="results/mug_mixed_final"
    )
    parser.add_argument(
        "--seeds",
        default="1109,1117,1123,1139,1151"
    )
    parser.add_argument(
        "--multi-families",
        type=int,
        default=240
    )
    parser.add_argument(
        "--ood-families",
        type=int,
        default=110
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5
    )
    parser.add_argument(
        "--hidden",
        type=int,
        default=64
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=3
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=512
    )
    parser.add_argument(
        "--max-origins",
        type=int,
        default=5
    )
    parser.add_argument(
        "--silent-rate",
        type=float,
        default=0.30
    )
    parser.add_argument(
        "--device",
        default="auto"
    )

    args = parser.parse_args()

    if args.max_origins < 2:
        raise ValueError(
            "Mixed-origin requires max_origins >= 2"
        )

    if args.multi_families < 5:
        raise ValueError(
            "Use at least 5 multi-origin families"
        )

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

    # Original single-origin ID splits.
    id_train = namespace(
        B.AU.read_id("train"), "ID"
    )
    id_val = namespace(
        B.AU.read_id("val"), "ID"
    )
    id_test = namespace(
        B.AU.read_id("test"), "ID"
    )

    # Generate multi-origin data ONCE.
    # Split by family before constructing witnesses.
    multi_all = namespace(
        B.AU.generate_multi(
            args.multi_families,
            20261111
        ),
        "MULTI"
    )

    multi_train, multi_val, multi_test = (
        family_partition(
            multi_all,
            seed=20261111
        )
    )

    # Single-origin synthetic OOD.
    single_ood = namespace([
        (B.AU.visible(x), y)
        for x, y in B.AU.AS.generate_ood(
            B.AU.V71,
            args.ood_families,
            987654
        )
    ], "OOD")

    check_overlap({
        "id_train": id_train,
        "id_val": id_val,
        "id_test": id_test,
        "multi_train": multi_train,
        "multi_val": multi_val,
        "multi_test": multi_test
    })

    training_raw = (
        id_train + multi_train
    )

    validation_raw = (
        id_val + multi_val
    )

    test_sets = {
        "id_test": id_test,
        "multi_heldout": multi_test,
        "single_ood": single_ood
    }

    # Persist the split so every seed uses the
    # same families and test examples.
    manifest = []

    datasets = {
        "id_train": id_train,
        "id_val": id_val,
        "id_test": id_test,
        "multi_train": multi_train,
        "multi_val": multi_val,
        "multi_heldout": multi_test,
        "single_ood": single_ood
    }

    for split_name, records in datasets.items():
        for x, y in records:
            manifest.append({
                "split": split_name,
                "family": str(y["family"]),
                "case_id": str(x["case_id"]),
                "gold_count": len(
                    B.as_items(y["gold"])
                )
            })

    write_csv(
        output / "split_manifest.csv",
        manifest
    )

    print(
        "[SPLITS]",
        {
            name: len(records)
            for name, records in datasets.items()
        },
        "device=", device,
        flush=True
    )

    for name, records in (
        ("train", training_raw),
        ("validation", validation_raw),
        ("multi_test", multi_test)
    ):
        counts = Counter(
            len(B.as_items(y["gold"]))
            for _, y in records
        )

        print(
            "[GOLD COUNT]",
            name,
            dict(counts),
            flush=True
        )

    training_counts = {
        len(B.as_items(y["gold"]))
        for _, y in training_raw
    }

    if not {1, 2}.issubset(training_counts):
        raise ValueError(
            "Training must include K=1 and K=2"
        )

    all_predictions = []
    all_necessity = []
    training_records = []

    seeds = [
        int(s)
        for s in args.seeds.split(",")
    ]

    for seed in seeds:
        B.seed_all(seed)

        print(
            f"\n[SEED START] {seed}",
            flush=True
        )

        prepared = {
            scenario: prepare_graphs(
                training_raw,
                seed,
                scenario,
                args
            )
            for scenario in SCENARIOS
        }

        check_alignment(prepared)

        validation = prepare_graphs(
            validation_raw,
            seed,
            "original",
            args
        )

        models = {}

        for mode in MODES:
            checkpoint = checkpoints / (
                f"{mode}_seed{seed}.pt"
            )

            model, info = train_one(
                mode,
                prepared,
                validation,
                seed,
                device,
                args,
                checkpoint
            )

            models[mode] = model
            training_records.append(info)

        for domain, raw in test_sets.items():
            for scenario in SCENARIOS:

                graphs = prepare_graphs(
                    raw,
                    seed,
                    scenario,
                    args
                )

                for mode in MODES:
                    all_predictions.extend(
                        B.evaluate(
                            models[mode],
                            graphs,
                            device,
                            seed,
                            domain,
                            scenario
                        )
                    )

                if scenario in (
                    "original", "inverted"
                ):
                    for graph in graphs:
                        for mode in (
                            "M1", "M2", "M3"
                        ):
                            all_necessity.extend(
                                graph_ablation(
                                    models[mode],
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

        # Atomic checkpoints after each seed.
        write_csv(
            output / "predictions.csv",
            all_predictions
        )

        write_csv(
            output / "necessity_raw.csv",
            all_necessity
        )

        write_csv(
            output / "training.csv",
            training_records
        )

        write_csv(
            output / "summary.csv",
            summarize(
                all_predictions,
                (
                    "seed",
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
        output / "incremental_ci.csv",
        paired_bootstrap(
            all_predictions
        )
    )

    write_csv(
        output / "count_confusion.csv",
        origin_count_table(
            all_predictions
        )
    )

    write_csv(
        output / "necessity_summary.csv",
        necessity_summary(
            all_necessity
        )
    )

    print(
        "\n========== FINAL RESULTS =========="
    )

    for domain in test_sets:
        for mode in MODES:
            rows = [
                r for r in all_predictions
                if r["domain"] == domain
                and r["scenario"] == "original"
                and r["method"] == mode
            ]

            exact = np.mean([
                r["exact"] for r in rows
            ])

            f1 = np.mean([
                r["f1"] for r in rows
            ])

            count_accuracy = np.mean([
                r["gold_count"]
                == r["predicted_count"]
                for r in rows
            ])

            print(
                f"{domain:15s} {mode} "
                f"n={len(rows):5d} "
                f"Exact={exact:.5f} "
                f"F1={f1:.5f} "
                f"CountAcc={count_accuracy:.5f}"
            )

    print(
        "[DONE] MUG-GNN MIXED-ORIGIN FINAL",
        flush=True
    )


if __name__ == "__main__":
    main()
