#!/usr/bin/env python3
"""
E7-BA: Joint Graph-Witness Reliability Inference.

BA1 graph_only
BA2 witness_only
BA3 joint_point / joint_bayesian
BA4 calibrated Answer / Set / Abstain
BA5 observed-edge counterfactual audit

Assumptions:
- Known candidate-world constraints (V7.1 family)
- Numeric synthetic semantic-support rules
- Family-disjoint audited labels
- Latent graph observation regime
- Condition labels NEVER supplied at test inference
- Test gold/true_edges used ONLY for evaluation
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REGIMES = ("informative", "missing", "corrupted")
METHODS = (
    "prior_only",
    "graph_only",
    "witness_only",
    "joint_point",
    "joint_bayesian",
)


def import_file(filename, name):
    p = ROOT / "scripts" / filename
    if not p.exists():
        raise FileNotFoundError(p)
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AZ = import_file("78_mug_e7az.py", "az_for_ba")
AU = AZ.load_au()


def seed_for(*parts):
    digest = hashlib.sha256(
        "|".join(map(str, parts)).encode()
    ).digest()
    return int.from_bytes(digest[:8], "big") % (2**32)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values = list(values)
    return (
        float(np.mean(values))
        if values else float("nan")
    )


def split_by_family(records, sizes, seed):
    return AZ.family_partition(records, sizes, seed)


def simulate(records, seed, scenario, silent):
    return AZ.prepare(
        AU, records, seed, scenario, silent
    )


# =====================================================
# BA1: Learn reliability of OBSERVED EDGES
# =====================================================

def graph_audit(records):
    """
    Estimate P(observed edge | true edge, regime).

    Regime is known ONLY in labeled audit data.
    During test inference, regime is marginalized out.

    Beta(2,2) on rates; Dirichlet(1,1,1)
    on latent regime prior.

    Deduplicate cases by case_id.
    """
    counts = {
        z: {
            "tp_hit": 0, "tp_n": 0,
            "fp_hit": 0, "fp_n": 0,
            "cases": 0
        }
        for z in REGIMES
    }

    seen = set()

    for x, y, witness in records:
        if x["case_id"] in seen:
            continue
        seen.add(x["case_id"])

        z = y["condition"]
        if z not in counts:
            continue

        true_edges = set(
            map(tuple, y["true_edges"])
        )
        observed = set(
            map(tuple, x["observed_edges"])
        )

        _, critical = AU.candidate_worlds(x)

        counts[z]["cases"] += 1

        for edge in critical:
            truth = edge in true_edges
            hit = edge in observed

            if truth:
                counts[z]["tp_n"] += 1
                counts[z]["tp_hit"] += int(hit)
            else:
                counts[z]["fp_n"] += 1
                counts[z]["fp_hit"] += int(hit)

    return counts


def graph_draws(counts, seed, n):
    """
    Shape:
      tpr, fpr: [draws, 3 regimes]
      prior: [draws, 3 regimes]
    """
    rng = np.random.default_rng(seed)

    tpr = np.zeros((n, 3))
    fpr = np.zeros((n, 3))
    regime_alpha = []

    for j, z in enumerate(REGIMES):
        c = counts[z]

        tpr[:, j] = rng.beta(
            2 + c["tp_hit"],
            2 + c["tp_n"] - c["tp_hit"],
            size=n
        )

        fpr[:, j] = rng.beta(
            2 + c["fp_hit"],
            2 + c["fp_n"] - c["fp_hit"],
            size=n
        )

        regime_alpha.append(
            1 + c["cases"]
        )

    prior = rng.dirichlet(
        regime_alpha,
        size=n
    )

    return {
        "tpr": tpr,
        "fpr": fpr,
        "prior": prior,
    }


def graph_diagnostics(draws, counts, seed, domain):
    rows = []

    for j, z in enumerate(REGIMES):
        rows.append({
            "seed": seed,
            "domain": domain,
            "regime": z,
            "audit_cases": counts[z]["cases"],
            "positive_edges": counts[z]["tp_n"],
            "negative_edges": counts[z]["fp_n"],
            "tpr_mean": float(
                draws["tpr"][:, j].mean()
            ),
            "fpr_mean": float(
                draws["fpr"][:, j].mean()
            ),
            "tpr_low": float(
                np.quantile(draws["tpr"][:, j], .025)
            ),
            "tpr_high": float(
                np.quantile(draws["tpr"][:, j], .975)
            ),
            "fpr_low": float(
                np.quantile(draws["fpr"][:, j], .025)
            ),
            "fpr_high": float(
                np.quantile(draws["fpr"][:, j], .975)
            ),
            "regime_prior": float(
                draws["prior"][:, j].mean()
            ),
        })

    return rows


# =====================================================
# BA2: Witness reliability
# =====================================================

def witness_audit(records):
    # AZ already deduplicates family/side/edge.
    return AZ.audit_reliability(records)


def witness_draws(params, seed, n):
    return AZ.reliability_draws(
        params, seed, n
    )


# =====================================================
# BA3: Joint posterior over possible worlds
# =====================================================

def world_inference(
    x,
    witnesses,
    graph_params,
    witness_params,
    method,
):
    worlds, critical = AU.candidate_worlds(x)

    origin_keys = [
        tuple(sorted(AU.V71.origin(
            x["nodes"], world, x["target"]
        )))
        for world in worlds
    ]

    unique_origins = set(origin_keys)

    if len(worlds) == 1:
        return {
            origin_keys[0]: 1.0
        }, len(worlds), len(unique_origins)

    if method in ("joint_point", "graph_only"):
        gtpr = graph_params["tpr"].mean(
            axis=0, keepdims=True
        )
        gfpr = graph_params["fpr"].mean(
            axis=0, keepdims=True
        )
        gprior = graph_params["prior"].mean(
            axis=0, keepdims=True
        )
    else:
        gtpr = graph_params["tpr"]
        gfpr = graph_params["fpr"]
        gprior = graph_params["prior"]

    if method in ("joint_point", "witness_only"):
        wtpr = witness_params[0].mean(
            axis=0, keepdims=True
        )
        wfpr = witness_params[1].mean(
            axis=0, keepdims=True
        )
    else:
        wtpr, wfpr = witness_params

    if method == "joint_bayesian":
        n = len(gtpr)
    else:
        n = 1

    if method == "prior_only":
        n = 1

    observed = set(
        map(tuple, x["observed_edges"])
    )

    # World-by-edge truth membership.
    world_edges = [
        set(map(tuple, w))
        for w in worlds
    ]

    membership = np.array([
        [edge in g for edge in critical]
        for g in world_edges
    ], dtype=bool)

    # Graph observation likelihood, marginalizing
    # unknown clean/missing/corrupted regime.
    log_graph = np.zeros(
        (n, len(worlds))
    )

    if method in (
        "graph_only",
        "joint_point",
        "joint_bayesian"
    ):
        log_by_regime = np.zeros(
            (n, len(worlds), 3)
        )

        for k, edge in enumerate(critical):
            hit = edge in observed

            for z in range(3):
                pt = np.clip(
                    gtpr[:, z], 1e-7, 1-1e-7
                )
                pf = np.clip(
                    gfpr[:, z], 1e-7, 1-1e-7
                )

                ll_true = (
                    np.log(pt)
                    if hit else np.log1p(-pt)
                )
                ll_false = (
                    np.log(pf)
                    if hit else np.log1p(-pf)
                )

                log_by_regime[:, :, z] += np.where(
                    membership[None, :, k],
                    ll_true[:, None],
                    ll_false[:, None],
                )

        log_mix = (
            log_by_regime
            + np.log(
                np.clip(
                    gprior[:, None, :],
                    1e-12, 1
                )
            )
        )

        largest = log_mix.max(
            axis=2, keepdims=True
        )

        log_graph = (
            largest[:, :, 0]
            + np.log(
                np.exp(log_mix-largest).sum(axis=2)
            )
        )

    # Witness conditional likelihood.
    log_witness = np.zeros(
        (n, len(worlds))
    )

    if method in (
        "witness_only",
        "joint_point",
        "joint_bayesian",
    ):
        edge_index = {
            e: i for i, e in enumerate(critical)
        }

        for edge, hits in witnesses.items():
            if edge not in edge_index:
                continue

            k = edge_index[edge]

            for channel, hit in enumerate(hits):
                pt = np.clip(
                    wtpr[:, channel], 1e-7, 1-1e-7
                )
                pf = np.clip(
                    wfpr[:, channel], 1e-7, 1-1e-7
                )

                ll_true = (
                    np.log(pt)
                    if hit else np.log1p(-pt)
                )
                ll_false = (
                    np.log(pf)
                    if hit else np.log1p(-pf)
                )

                log_witness += np.where(
                    membership[None, :, k],
                    ll_true[:, None],
                    ll_false[:, None],
                )

    if method == "prior_only":
        probs = np.full(
            len(worlds), 1 / len(worlds)
        )
    else:
        scores = log_graph + log_witness
        scores -= scores.max(
            axis=1, keepdims=True
        )

        weights = np.exp(scores)
        weights /= weights.sum(
            axis=1, keepdims=True
        )

        # Model averaging integrates over reliability
        # uncertainty, NOT plug-in edge probabilities.
        probs = weights.mean(axis=0)

    origins = defaultdict(float)

    for origin, probability in zip(
        origin_keys, probs
    ):
        origins[origin] += float(probability)

    return (
        dict(origins),
        len(worlds),
        len(unique_origins),
    )


def predict_dataset(
    records,
    graph_params,
    witness_params,
    method,
    seed,
    domain,
    scenario,
):
    output = []

    for x, y, witnesses in records:
        distribution, nworlds, norigins = (
            world_inference(
                x, witnesses,
                graph_params,
                witness_params,
                method,
            )
        )

        ranking = sorted(
            distribution.items(),
            key=lambda item: (-item[1], item[0])
        )

        prediction, confidence = ranking[0]

        node_probs = defaultdict(float)

        for origin, probability in distribution.items():
            for node in origin:
                node_probs[node] += probability

        gold = tuple(sorted(y["gold"]))

        output.append({
            "seed": seed,
            "domain": domain,
            "scenario": scenario,
            "method": method,
            "family": y["family"],
            "case_id": x["case_id"],
            "condition": y["condition"],
            "gold": "|".join(gold),
            "prediction": "|".join(prediction),
            "correct": int(prediction == gold),
            "confidence": float(confidence),
            "map_origin_count": len(prediction),
            "possible_origin_sets": norigins,
            "world_count": nworlds,
            "has_witness": int(bool(witnesses)),
            "node_marginals": json.dumps(
                dict(node_probs)
            ),
            "origin_distribution": json.dumps({
                "|".join(k): v
                for k, v in distribution.items()
            }),
        })

    return output


# =====================================================
# BA4: Family-disjoint calibration
# =====================================================

def calibration_q(rows, alpha):
    grouped = defaultdict(list)

    for r in rows:
        marginal = json.loads(
            r["node_marginals"]
        )
        gold = r["gold"].split("|")

        score = 1 - min(
            marginal.get(n, 0)
            for n in gold
        )
        grouped[r["family"]].append(score)

    scores = sorted(
        max(g) for g in grouped.values()
    )

    n = len(scores)
    k = math.ceil(
        (n+1) * (1-alpha)
    )

    return (
        1.0 if k > n else float(scores[k-1]),
        n,
    )


def tune_answer(rows, risk_target):
    options = []

    for threshold in np.r_[
        np.linspace(.33, 1.0, 269),
        1.000001
    ]:
        accepted = [
            r for r in rows
            if r["confidence"] >= threshold
            and r["map_origin_count"] == 1
        ]

        risk = (
            1 - mean(
                r["correct"] for r in accepted
            )
            if accepted else 0
        )

        coverage = len(accepted) / len(rows)

        if risk <= risk_target:
            options.append((
                coverage,
                -risk,
                -threshold,
                float(threshold),
            ))

    if not options:
        return 1.000001

    return max(options)[-1]


def make_decisions(rows, q, threshold, max_set):
    decisions = []

    for raw in rows:
        r = dict(raw)

        marginal = json.loads(
            r["node_marginals"]
        )
        cutoff = max(0, 1-q)

        candidate = sorted([
            node for node, probability
            in marginal.items()
            if probability >= cutoff-1e-10
        ])

        # If marginal threshold generates no candidate,
        # output full support rather than arbitrary argmax.
        if not candidate:
            candidate = sorted(marginal)

        # Without witnesses and without structural
        # identifiability, avoid pretending the model
        # has distinguished every possible origin.
        if (
            not r["has_witness"]
            and r["possible_origin_sets"] > 1
        ):
            candidate = sorted(marginal)

        gold = set(r["gold"].split("|"))

        r["candidate"] = "|".join(candidate)
        r["candidate_size"] = len(candidate)
        r["candidate_hit"] = int(
            gold.issubset(set(candidate))
        )

        structurally_certain = (
            r["possible_origin_sets"] == 1
            and r["map_origin_count"] == 1
        )

        supported_answer = (
            r["map_origin_count"] == 1
            and len(candidate) == 1
            and r["confidence"] >= threshold
            and r["has_witness"]
        )

        if structurally_certain or supported_answer:
            r["action"] = "ANSWER"
        elif 1 < len(candidate) <= max_set:
            r["action"] = "CANDIDATE_SET"
        else:
            r["action"] = "ABSTAIN"

        decisions.append(r)

    return decisions


def summarize(rows):
    groups = defaultdict(list)

    for r in rows:
        key = (
            r["seed"],
            r["domain"],
            r["scenario"],
            r["method"],
            r["condition"],
        )
        groups[key].append(r)

    output = []

    for key, cases in sorted(groups.items()):
        (
            seed, domain, scenario,
            method, condition
        ) = key

        answered = [
            r for r in cases
            if r["action"] == "ANSWER"
        ]

        sets = [
            r for r in cases
            if r["action"] == "CANDIDATE_SET"
        ]

        output.append({
            "seed": seed,
            "domain": domain,
            "scenario": scenario,
            "method": method,
            "condition": condition,
            "n": len(cases),
            "forced_exact": mean(
                r["correct"] for r in cases
            ),
            "answer_coverage": (
                len(answered) / len(cases)
            ),
            "answer_risk": (
                1-mean(r["correct"] for r in answered)
                if answered else float("nan")
            ),
            "set_coverage": (
                len(sets) / len(cases)
            ),
            "set_recall": mean(
                r["candidate_hit"] for r in sets
            ),
            "mean_set_size": mean(
                r["candidate_size"] for r in sets
            ),
            "abstention": mean(
                r["action"] == "ABSTAIN"
                for r in cases
            ),
        })

    return output


# =====================================================
# BA5: Counterfactual graph interventions
# =====================================================

def counterfactual_graph(
    x,
    seed,
):
    worlds, critical = AU.candidate_worlds(x)

    if len(worlds) <= 1:
        return None

    original_observed = set(
        map(tuple, x["observed_edges"])
    )

    critical_set = set(critical)
    common = original_observed-critical_set

    # Choose a different valid observable assignment;
    # this changes ONLY the critical observed edges.
    alternatives = []

    for world in worlds:
        proposed = common | (
            set(map(tuple, world)) & critical_set
        )

        if proposed != original_observed:
            alternatives.append(
                sorted(proposed)
            )

    if not alternatives:
        return None

    idx = seed_for(
        seed, x["case_id"], "cf"
    ) % len(alternatives)

    changed = dict(x)
    changed["observed_edges"] = alternatives[idx]

    return changed


def counterfactual_audit(
    records,
    graph_params,
    witness_params,
    seed,
    domain,
    scenario,
):
    rows = []

    for x, y, witness in records:
        changed = counterfactual_graph(x, seed)

        if changed is None:
            continue

        gold = tuple(sorted(y["gold"]))

        for method in (
            "graph_only",
            "witness_only",
            "joint_point",
            "joint_bayesian",
        ):
            original, _, _ = world_inference(
                x, witness,
                graph_params,
                witness_params,
                method,
            )

            altered, _, _ = world_inference(
                changed, witness,
                graph_params,
                witness_params,
                method,
            )

            keys = set(original) | set(altered)

            total_variation = .5 * sum(
                abs(
                    original.get(k, 0)
                    - altered.get(k, 0)
                )
                for k in keys
            )

            original_pred = max(
                original,
                key=original.get
            )
            altered_pred = max(
                altered,
                key=altered.get
            )

            rows.append({
                "seed": seed,
                "domain": domain,
                "scenario": scenario,
                "condition": y["condition"],
                "family": y["family"],
                "case_id": x["case_id"],
                "method": method,
                "has_witness": int(bool(witness)),
                "posterior_tv": total_variation,
                "prediction_changed": int(
                    original_pred != altered_pred
                ),
                "before_correct": int(
                    original_pred == gold
                ),
                "after_correct": int(
                    altered_pred == gold
                ),
                "gold_prob_change": (
                    altered.get(gold, 0)
                    - original.get(gold, 0)
                ),
            })

    return rows


def paired_comparison(predictions):
    grouped = defaultdict(dict)

    for r in predictions:
        key = (
            r["seed"],
            r["domain"],
            r["scenario"],
            r["case_id"]
        )
        grouped[key][r["method"]] = r

    result = []

    for key, methods in grouped.items():
        for baseline in (
            "graph_only",
            "witness_only"
        ):
            if (
                "joint_bayesian" not in methods
                or baseline not in methods
            ):
                continue

            joint = methods["joint_bayesian"]
            base = methods[baseline]

            result.append({
                "seed": key[0],
                "domain": key[1],
                "scenario": key[2],
                "family": joint["family"],
                "case_id": key[3],
                "condition": joint["condition"],
                "baseline": baseline,
                "joint_correct": joint["correct"],
                "baseline_correct": base["correct"],
                "joint_only": int(
                    joint["correct"]
                    and not base["correct"]
                ),
                "baseline_only": int(
                    base["correct"]
                    and not joint["correct"]
                ),
                "delta_exact": (
                    joint["correct"]-base["correct"]
                ),
            })

    return result


# =====================================================
# MAIN
# =====================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out",
        default="results/mug_e7ba"
    )
    parser.add_argument(
        "--seeds",
        default="1109,1117,1123,1139,1151"
    )
    parser.add_argument(
        "--ood-families",
        type=int, default=110
    )
    parser.add_argument(
        "--draws",
        type=int, default=64
    )
    parser.add_argument(
        "--silent-rate",
        type=float, default=.30
    )
    parser.add_argument(
        "--alpha",
        type=float, default=.10
    )
    parser.add_argument(
        "--target-risk",
        type=float, default=.10
    )

    args = parser.parse_args()

    if args.ood_families < 100:
        raise ValueError(
            "--ood-families must be at least 100"
        )

    if args.draws < 8:
        raise ValueError(
            "--draws must be at least 8"
        )

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    train = AU.read_id("train")
    val = AU.read_id("val")
    test = AU.read_id("test")

    families = [
        {y["family"] for x, y in data}
        for data in (train, val, test)
    ]

    for i in range(3):
        for j in range(i+1, 3):
            assert families[i].isdisjoint(
                families[j]
            )

    ood = [
        (AU.visible(x), y)
        for x, y in AU.AS.generate_ood(
            AU.V71,
            args.ood_families,
            987654
        )
    ]

    multi = AU.generate_multi(
        args.ood_families,
        876543
    )

    seeds = [
        int(s.strip())
        for s in args.seeds.split(",")
        if s.strip()
    ]

    all_predictions = []
    all_graph_stats = []
    all_witness_stats = []
    all_thresholds = []
    all_counterfactuals = []

    for seed in seeds:
        print(
            f"\n========== E7-BA SEED {seed} ==========",
            flush=True
        )

        id_parts = split_by_family(
            val,
            [15, 15, 15],
            seed_for(seed, "id_families")
        )

        ood_parts = split_by_family(
            ood,
            [20, 20, 25, args.ood_families-65],
            seed_for("ood_families")
        )

        multi_parts = split_by_family(
            multi,
            [20, 20, 25, args.ood_families-65],
            seed_for("multi_families")
        )

        domains = {
            "test": (*id_parts, test),
            "ood": tuple(ood_parts),
            "multi_ood": tuple(multi_parts),
        }

        for domain, (
            audit_raw,
            tune_raw,
            calibration_raw,
            heldout_raw,
        ) in domains.items():

            for scenario in AZ.SCENARIOS:
                audit = simulate(
                    audit_raw, seed, scenario,
                    args.silent_rate
                )
                tune = simulate(
                    tune_raw, seed, scenario,
                    args.silent_rate
                )
                calibration = simulate(
                    calibration_raw, seed, scenario,
                    args.silent_rate
                )
                heldout = simulate(
                    heldout_raw, seed, scenario,
                    args.silent_rate
                )

                # Graph reliability inferred ONLY from
                # audited families. Condition is latent
                # and marginalized for held-out cases.
                gc = graph_audit(audit)
                gd = graph_draws(
                    gc,
                    seed_for(
                        seed, domain,
                        "graph_draws"
                    ),
                    args.draws
                )

                # Witness channel reliability: audited
                # records only, deduplicated by family.
                wc = witness_audit(audit)
                wd = witness_draws(
                    wc,
                    seed_for(
                        seed, domain, scenario,
                        "witness_draws"
                    ),
                    args.draws
                )

                all_graph_stats.extend(
                    graph_diagnostics(
                        gd, gc, seed, domain
                    )
                    if scenario == "original"
                    else []
                )

                for ch in range(3):
                    all_witness_stats.append({
                        "seed": seed,
                        "domain": domain,
                        "scenario": scenario,
                        "channel": ch,
                        "audited_pos": wc["npos"],
                        "audited_neg": wc["nneg"],
                        "tpr_mean": float(
                            wd[0][:, ch].mean()
                        ),
                        "fpr_mean": float(
                            wd[1][:, ch].mean()
                        ),
                        "inversion_probability": float(
                            np.mean(
                                wd[0][:, ch]
                                < wd[1][:, ch]
                            )
                        ),
                    })

                for method in METHODS:
                    tune_rows = predict_dataset(
                        tune, gd, wd, method,
                        seed, domain, scenario
                    )
                    calibration_rows = predict_dataset(
                        calibration, gd, wd, method,
                        seed, domain, scenario
                    )
                    test_rows = predict_dataset(
                        heldout, gd, wd, method,
                        seed, domain, scenario
                    )

                    q, ncal = calibration_q(
                        calibration_rows,
                        args.alpha
                    )

                    threshold = tune_answer(
                        tune_rows,
                        args.target_risk
                    )

                    max_set = (
                        2 if domain == "test"
                        else 3
                    )

                    all_predictions.extend(
                        make_decisions(
                            test_rows,
                            q,
                            threshold,
                            max_set
                        )
                    )

                    all_thresholds.append({
                        "seed": seed,
                        "domain": domain,
                        "scenario": scenario,
                        "method": method,
                        "q": q,
                        "answer_threshold": threshold,
                        "cal_families": ncal,
                        "audit_families": len({
                            y["family"]
                            for x, y, w in audit
                        }),
                    })

                # Paired graph intervention with the
                # SAME text, witness, gold, and family.
                all_counterfactuals.extend(
                    counterfactual_audit(
                        heldout,
                        gd,
                        wd,
                        seed,
                        domain,
                        scenario
                    )
                )

                print(
                    "[COMPLETE]",
                    f"domain={domain}",
                    f"scenario={scenario}",
                    f"cases={len(heldout)}",
                    flush=True
                )

        # Checkpoint after each seed.
        write_csv(
            out / "ba_predictions.csv",
            all_predictions
        )
        write_csv(
            out / "ba_graph_reliability.csv",
            all_graph_stats
        )
        write_csv(
            out / "ba_witness_reliability.csv",
            all_witness_stats
        )
        write_csv(
            out / "ba_thresholds.csv",
            all_thresholds
        )
        write_csv(
            out / "ba_counterfactual.csv",
            all_counterfactuals
        )
        write_csv(
            out / "ba_summary.csv",
            summarize(all_predictions)
        )
        write_csv(
            out / "ba_incremental.csv",
            paired_comparison(all_predictions)
        )

        print(
            f"[SEED COMPLETE] {seed}",
            flush=True
        )

    print("\n========== SCIENTIFIC LIMITATIONS ==========")
    print("- Synthetic numeric propagation only.")
    print("- Audited graph regimes use labeled audit families.")
    print("- Test regime labels are NOT supplied to inference.")
    print("- Known candidate-world search space.")
    print("- Beta/Dirichlet and conditional-independence assumptions.")
    print("- Same family/side across conditions is not independent.")
    print("- Selective risk is empirical, not guaranteed.")
    print("- Counterfactual graph intervention does not change gold.")
    print("- No newly trained GNN in BA.")
    print("\n[DONE] E7-BA", flush=True)


if __name__ == "__main__":
    main()
