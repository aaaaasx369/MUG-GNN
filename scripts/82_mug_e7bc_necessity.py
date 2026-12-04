#!/usr/bin/env python3
"""Independent E7-BC graph-necessity audit."""

import argparse
import json
from collections import defaultdict

import numpy as np

from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "bc_necessity_source",
    ROOT / "scripts/81_mug_e7bc_single_gate.py"
)
BC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BC)

AU = BC.AU
BB = BC.BB


def intervention(x, y, supportive):
    worlds, critical = AU.candidate_worlds(x)

    if len(worlds) < 2:
        return None

    critical_set = set(critical)
    true_edges = set(map(tuple, y["true_edges"]))
    original = set(map(tuple, x["observed_edges"]))
    common = original - critical_set

    options = []

    for world in worlds:
        edges = set(map(tuple, world))
        correct = (
            edges & critical_set
            == true_edges & critical_set
        )
        if correct == supportive:
            options.append(
                common | (edges & critical_set)
            )

    if not options:
        return None

    changed = dict(x)
    changed["observed_edges"] = sorted(options[0])

    return changed


def infer(x, witness, gp, rates, gate):
    keys, expert = BC.compatible_experts(
        x, witness, gp, rates
    )

    feat = BC.visible_features(
        x, witness, keys, expert, gp, rates
    )

    gw = BC.gate_weights(gate, feat)

    probabilities = {
        "graph_only": expert[0],
        "witness_only": expert[1],
        "fixed_joint": expert[2],
        "single_gate": gw @ expert,
    }

    result = {}

    for method, p in probabilities.items():
        result[method] = {
            "posterior": {
                tuple(k): float(v)
                for k, v in zip(keys, p)
            },
            "weights": gw,
        }

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out",
        default="results/mug_e7bc"
    )
    parser.add_argument(
        "--seeds",
        default="1109,1117,1123,1139,1151"
    )
    parser.add_argument(
        "--ood-families",
        type=int,
        default=360
    )
    parser.add_argument(
        "--silent-rate",
        type=float,
        default=.30
    )
    args = parser.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    domains = {
        "ood": [
            (AU.visible(x), y)
            for x, y in AU.AS.generate_ood(
                AU.V71, args.ood_families,
                987654
            )
        ],
        "multi_ood": AU.generate_multi(
            args.ood_families, 876543
        )
    }

    records = []

    for seed in [
        int(x) for x in args.seeds.split(",")
    ]:
        for domain, data in domains.items():
            n = len({
                y["family"] for x, y in data
            })

            (
                audit_raw,
                gate_raw,
                tune_raw,
                risk_raw,
                set_raw,
                test_raw
            ) = BC.partitions(
                data,
                [30, 100, 50, 60, 30, n-270],
                BC.stable_seed(
                    domain, "fixed_split"
                )
            )

            prepared = {}
            models = {}

            for scenario in BC.SCENARIOS:
                audited = BC.prepare(
                    audit_raw, seed, scenario,
                    args.silent_rate
                )
                gp, rates, unused = BC.audit_params(
                    audited
                )

                train = BC.prepare(
                    gate_raw, seed, scenario,
                    args.silent_rate
                )

                examples = BC.build_examples(
                    train, gp, rates,
                    seed, domain, scenario
                )

                prepared[scenario] = {
                    "gp": gp,
                    "rates": rates,
                    "training": examples,
                    "test": BC.prepare(
                        test_raw, seed, scenario,
                        args.silent_rate
                    )
                }

            for mode in (
                "pooled",
                "leave_inverted_out"
            ):
                qualities = (
                    BC.SCENARIOS
                    if mode == "pooled"
                    else (
                        "original",
                        "weak",
                        "no_witness"
                    )
                )

                gate = BC.train_gate(
                    [
                        e
                        for scenario in qualities
                        for e in prepared[
                            scenario
                        ]["training"]
                    ],
                    BC.stable_seed(
                        seed, domain, mode
                    )
                )

                for scenario in BC.SCENARIOS:
                    gp = prepared[scenario]["gp"]
                    rates = prepared[scenario]["rates"]

                    for x, y, witness in prepared[
                        scenario
                    ]["test"]:
                        base = infer(
                            x, witness, gp,
                            rates, gate
                        )
                        gold = tuple(sorted(y["gold"]))

                        for kind in (
                            "supportive",
                            "misleading"
                        ):
                            changed = intervention(
                                x, y,
                                supportive=(
                                    kind == "supportive"
                                )
                            )

                            if changed is None:
                                continue

                            altered = infer(
                                changed, witness,
                                gp, rates, gate
                            )

                            for method in (
                                "graph_only",
                                "witness_only",
                                "fixed_joint",
                                "single_gate"
                            ):
                                p0 = base[
                                    method
                                ]["posterior"]
                                p1 = altered[
                                    method
                                ]["posterior"]

                                keys = set(p0) | set(p1)

                                tv = .5*sum(
                                    abs(
                                        p0.get(k, 0)
                                        - p1.get(k, 0)
                                    )
                                    for k in keys
                                )

                                w0 = base[
                                    method
                                ]["weights"]
                                w1 = altered[
                                    method
                                ]["weights"]

                                records.append({
                                    "seed": seed,
                                    "domain": domain,
                                    "gate_training": mode,
                                    "scenario": scenario,
                                    "condition": y["condition"],
                                    "family": y["family"],
                                    "case_id": x["case_id"],
                                    "method": method,
                                    "intervention": kind,
                                    "posterior_tv": float(tv),
                                    "gold_prob_delta": (
                                        p1.get(gold, 0.)
                                        - p0.get(gold, 0.)
                                    ),
                                    "before_correct": int(
                                        max(p0, key=p0.get)
                                        == gold
                                    ),
                                    "after_correct": int(
                                        max(p1, key=p1.get)
                                        == gold
                                    ),
                                    "graph_weight_before": (
                                        float(w0[0])
                                        if method == "single_gate"
                                        else float("nan")
                                    ),
                                    "graph_weight_after": (
                                        float(w1[0])
                                        if method == "single_gate"
                                        else float("nan")
                                    ),
                                })

            print(
                "[NECESSITY SEED COMPLETE]",
                seed, domain,
                flush=True
            )

            BC.save_csv(
                out/"bc_necessity.csv",
                records
            )

    BC.save_csv(
        out/"bc_necessity.csv",
        records
    )

    summary = []

    for key, values in BC.grouped(
        records,
        ("domain", "gate_training",
         "scenario", "method", "intervention")
    ).items():
        summary.append({
            "domain": key[0],
            "gate_training": key[1],
            "scenario": key[2],
            "method": key[3],
            "intervention": key[4],
            "n": len(values),
            "posterior_tv": BC.mean(
                r["posterior_tv"] for r in values
            ),
            "gold_prob_delta": BC.mean(
                r["gold_prob_delta"] for r in values
            ),
            "before_exact": BC.mean(
                r["before_correct"] for r in values
            ),
            "after_exact": BC.mean(
                r["after_correct"] for r in values
            ),
            "graph_weight_delta": BC.mean([
                r["graph_weight_after"]
                - r["graph_weight_before"]
                for r in values
                if r["method"] == "single_gate"
            ]),
        })

    BC.save_csv(
        out/"bc_necessity_summary.csv",
        summary
    )

    print("[DONE] E7-BC NECESSITY", flush=True)


if __name__ == "__main__":
    main()
