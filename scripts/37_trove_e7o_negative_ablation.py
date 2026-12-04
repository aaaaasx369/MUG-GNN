#!/usr/bin/env python3
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SAVE = R / "trove_e7o_negative_checkpoints"
SAVE.mkdir(parents=True, exist_ok=True)

SEEDS = [11, 22, 33, 44, 55]


def log(*x):
    print(*x, flush=True)


def import_e7n():
    path = ROOT / "scripts/35_trove_hard_negative_sets.py"
    spec = importlib.util.spec_from_file_location(
        "e7n_o3", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E = import_e7n()


def make_negative_generator(kind):
    def generate(gold, logits, valid, rng):
        positive = set(
            np.flatnonzero(gold > 0.5)
        )
        allowed = set(
            np.flatnonzero(valid)
        )
        negative = allowed - positive

        sorted_positive = sorted(
            positive,
            key=lambda j: (float(logits[j]), j)
        )

        sorted_negative = sorted(
            negative,
            key=lambda j: (-float(logits[j]), j)
        )

        output = []

        if kind in ("remove", "mixed"):
            for j in sorted_positive[:3]:
                output.append(positive - {j})

        if kind in ("add", "mixed"):
            for j in sorted_negative[:3]:
                output.append(positive | {j})

        if kind in ("replace", "mixed"):
            for j in sorted_positive[:2]:
                for k in sorted_negative[:2]:
                    output.append(
                        (positive - {j}) | {k}
                    )

            if (
                len(sorted_positive) >= 2
                and len(sorted_negative) >= 2
            ):
                output.append(
                    (
                        positive
                        - set(sorted_positive[:2])
                    )
                    | set(sorted_negative[:2])
                )

        seen = {tuple(sorted(positive))}
        unique = []

        for subset in output:
            key = tuple(sorted(subset))

            if key not in seen:
                seen.add(key)
                unique.append(subset)

        return unique[:6]

    return generate


def main():
    groups, features = E.load_data()
    rows = []
    cases = []

    original_out = E.OUT
    original_negatives = E.negative_sets

    variants = ["remove", "add", "replace", "mixed"]

    for variant in variants:
        E.negative_sets = make_negative_generator(
            variant
        )

        for seed in SEEDS:
            if variant == "mixed":
                # Keep the already completed E7-N mixed
                # model as the pre-registered reference.
                ckpt_path = (
                    R / f"trove_e7n_hard_negative_set_seed{seed}.pt"
                )

                if not ckpt_path.exists():
                    raise FileNotFoundError(ckpt_path)

                ckpt = torch.load(
                    ckpt_path,
                    map_location="cpu",
                    weights_only=True,
                )

                model = E.SetReasoner(
                    features["train"]["s"].shape[-1]
                )

                model.load_state_dict(
                    ckpt["state_dict"]
                )

                val_ap = ckpt["val_ap"]

            else:
                E.OUT = SAVE

                log(
                    f"[O3 TRAIN] variant={variant} seed={seed}"
                )

                model, val_ap, epoch = E.train_model(
                    "hard_negative_set",
                    seed,
                    groups,
                    features,
                )

                source = (
                    SAVE
                    / f"trove_e7n_hard_negative_set_seed{seed}.pt"
                )

                destination = (
                    SAVE
                    / f"trove_e7o_{variant}_seed{seed}.pt"
                )

                source.replace(destination)

                E.OUT = original_out

            val_records = E.precompute_sets(
                model, features["val"]
            )

            chosen = E.tune_val(
                val_records,
                features["val"],
                groups["val"],
                "hard_negative_set",
            )

            test_records = E.precompute_sets(
                model, features["test"]
            )

            pred = E.select_records(
                test_records,
                chosen["beta"],
                chosen["gamma"],
                chosen["cap"],
            )

            stats, detail = E.evaluate(
                pred,
                features["test"],
                groups["test"],
            )

            rows.append({
                "variant": variant,
                "seed": seed,
                "val_ap": val_ap,
                "beta": chosen["beta"],
                "gamma": chosen["gamma"],
                "cap": chosen["cap"],
                **stats,
            })

            detail.insert(0, "variant", variant)
            detail.insert(1, "seed", seed)
            cases.append(detail)

            pd.DataFrame(rows).to_csv(
                R / "trove_e7o_negative_seed.csv",
                index=False,
            )

            pd.concat(
                cases,
                ignore_index=True,
            ).to_csv(
                R / "trove_e7o_negative_cases.csv",
                index=False,
            )

            log(
                f"[O3 TEST] {variant} seed={seed} "
                f"nonempty={stats['nonempty_exact']:.4f} "
                f"covered={stats['fully_covered_nonempty_exact']:.4f}"
            )

            del model

    E.OUT = original_out
    E.negative_sets = original_negatives

    df = pd.DataFrame(rows)

    summary = (
        df.groupby("variant", as_index=False)
        .agg(
            edge_f1=("edge_f1", "mean"),
            nonempty_exact=("nonempty_exact", "mean"),
            covered_nonempty_exact=(
                "fully_covered_nonempty_exact", "mean"
            ),
            all_exact=("set_exact", "mean"),
        )
    )

    summary.to_csv(
        R / "trove_e7o_negative_summary.csv",
        index=False,
    )

    log("\n========== E7-O3 NEGATIVE TYPE ABLATION ==========")
    log(summary.to_string(index=False))
    log("\n[DONE] E7-O3 completed")


if __name__ == "__main__":
    main()
