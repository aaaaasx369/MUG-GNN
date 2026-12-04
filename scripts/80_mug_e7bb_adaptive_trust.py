#!/usr/bin/env python3
"""
E7-BB: Adaptive Evidence Trust
BB1 exact graph observation channel
BB2 adaptive graph/witness fusion
BB3 independent selective-risk certification
BB4 supportive vs misleading graph interventions
BB5 family-cluster paired bootstrap

Dependencies: numpy, scipy, scripts/75_mug_e7au_av_aw.py,
scripts/78_mug_e7az.py.

Synthetic numeric provenance, known candidate worlds.
Test true_edges and gold are used only by the evaluator
and the simulation generator, never by the predictor.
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
from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parents[1]
METHODS = (
    "prior_only",
    "graph_only",
    "witness_only",
    "fixed_joint",
    "adaptive_joint",
)
SCENARIOS = ("original", "weak", "inverted", "no_witness")


def import_module(filename, name):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AU = import_module("75_mug_e7au_av_aw.py", "bb_au")
AZ = import_module("78_mug_e7az.py", "bb_az")


def stable_seed(*args):
    b = hashlib.sha256(
        "|".join(map(str, args)).encode()
    ).digest()
    return int.from_bytes(b[:8], "big") % (2**32)


def dump(path, records):
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)


def avg(values):
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def groups(records, keys):
    d = defaultdict(list)
    for r in records:
        d[tuple(r[k] for k in keys)].append(r)
    return d


def parts(records, fractions, seed):
    names = sorted({y["family"] for x, y in records})
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    n = len(names)
    sizes = [int(v) for v in fractions]
    if sum(sizes) != n:
        raise ValueError(
            f"Family partition mismatch: {sizes} vs {n}"
        )
    result = []
    k = 0
    for size in sizes:
        chosen = set(names[k:k + size])
        result.append([
            (x, y) for x, y in records
            if y["family"] in chosen
        ])
        k += size
    return result


def simulate(records, seed, scenario, silent):
    return AZ.prepare(AU, records, seed, scenario, silent)


# BB1: Explicit whole-graph observation channel.
#
# For K possible worlds:
# clean: observed critical edges = true world's critical edges
# missing: observed critical edges = empty
# corrupted: observed critical edges = one of the OTHER
#            complete candidate worlds, uniformly (K-1 choices).
#
# The corruption mechanism is an approximation for
# existing cyclic corruption in multi-origin OOD.
def graph_channel(x, worlds, critical, prior):
    observed = set(map(tuple, x["observed_edges"]))
    critical_set = set(critical)
    obs = frozenset(observed & critical_set)
    patterns = [
        frozenset(
            set(map(tuple, w)) & critical_set
        )
        for w in worlds
    ]

    k = len(patterns)
    if k == 1:
        return np.array([1.0])

    scores = np.zeros(k, dtype=float)

    for i in range(k):
        clean = float(obs == patterns[i])
        missing = float(len(obs) == 0)
        other = sum(
            obs == patterns[j]
            for j in range(k) if j != i
        )
        corrupted = other / (k-1)

        scores[i] = (
            prior[0] * clean
            + prior[1] * missing
            + prior[2] * corrupted
        )

    return scores


def audit_graph_regimes(data):
    # Only labeled AUDIT families.
    counts = np.ones(3, dtype=float)

    seen = set()
    mapping = {
        "informative": 0,
        "missing": 1,
        "corrupted": 2,
    }
    for x, y, witness in data:
        if x["case_id"] in seen:
            continue
        seen.add(x["case_id"])
        if y["condition"] in mapping:
            counts[mapping[y["condition"]]] += 1
    return counts / counts.sum()


def audit_witness(data):
    return AZ.audit_reliability(data)


def witness_rates(params):
    tpr = (
        params["tpr_a"]
        / (params["tpr_a"] + params["tpr_b"])
    )
    fpr = (
        params["fpr_a"]
        / (params["fpr_a"] + params["fpr_b"])
    )
    return tpr, fpr


def normalize(v):
    v = np.asarray(v, dtype=float)
    total = v.sum()
    return (
        v / total
        if total > 0
        else np.full(len(v), 1/len(v))
    )


def softmax(logits):
    logits = np.asarray(logits, dtype=float)
    values = np.exp(logits - np.max(logits))
    return values / values.sum()


def posteriors(x, witness, graph_prior, w_rates):
    worlds, critical = AU.candidate_worlds(x)
    edge_sets = [set(map(tuple, w)) for w in worlds]
    origin_sets = [
        tuple(sorted(
            AU.V71.origin(
                x["nodes"], w, x["target"]
            )
        ))
        for w in worlds
    ]

    k = len(worlds)
    if k == 1:
        return origin_sets, np.array([1.]), np.array([1.])

    glike = graph_channel(
        x, worlds, critical, graph_prior
    )
    graph = normalize(glike)

    tpr, fpr = w_rates
    wlog = np.zeros(k)

    for edge, hits in witness.items():
        for j, h in enumerate(hits):
            for i, edges in enumerate(edge_sets):
                p = tpr[j] if edge in edges else fpr[j]
                p = np.clip(p, 1e-8, 1-1e-8)
                wlog[i] += (
                    math.log(p) if h
                    else math.log1p(-p)
                )

    return origin_sets, graph, softmax(wlog)


def to_origin(origin_sets, world_prob):
    result = defaultdict(float)
    for origin, p in zip(origin_sets, world_prob):
        result[origin] += float(p)
    return dict(result)


def fusion(
    origin_sets, graph, witness, method,
    scale=1.0, suppression=0.0,
    has_witness=True
):
    eps = 1e-12

    conflict = 0.0
    if has_witness:
        g = int(np.argmax(graph))
        w = int(np.argmax(witness))
        margin = (
            np.sort(witness)[-1]
            - np.sort(witness)[-2]
            if len(witness) > 1 else 0
        )
        conflict = float(
            g != w and margin >= .15
        )

    if method == "prior_only":
        p = np.full(
            len(graph), 1 / len(graph)
        )
        trust = 0.0
    elif method == "graph_only":
        p = graph
        trust = 1.0
    elif method == "witness_only":
        p = witness
        trust = 0.0
    else:
        trust = (
            1.0
            if method == "fixed_joint"
            else scale * (
                1.0 - suppression*conflict
            )
        )
        trust = max(0., trust)
        p = softmax(
            trust*np.log(graph+eps)
            + np.log(witness+eps)
        )

    return to_origin(origin_sets, p), trust, conflict


def predict(
    dataset, graph_prior, w_rates,
    method, seed, domain, scenario,
    scale=1., suppression=0.
):
    rows = []

    for x, y, witness in dataset:
        origin_sets, gp, wp = posteriors(
            x, witness, graph_prior, w_rates
        )
        post, trust, conflict = fusion(
            origin_sets, gp, wp, method,
            scale, suppression, bool(witness)
        )
        ranked = sorted(
            post.items(),
            key=lambda v: (-v[1], v[0])
        )
        best, conf = ranked[0]
        gold = tuple(sorted(y["gold"]))
        marginals = defaultdict(float)

        for origin, prob in post.items():
            for node in origin:
                marginals[node] += prob

        rows.append({
            "seed": seed,
            "domain": domain,
            "scenario": scenario,
            "method": method,
            "family": y["family"],
            "case_id": x["case_id"],
            "condition": y["condition"],
            "gold": "|".join(gold),
            "prediction": "|".join(best),
            "correct": int(best == gold),
            "confidence": float(conf),
            "num_origin_sets": len(post),
            "map_size": len(best),
            "has_witness": int(bool(witness)),
            "trust": float(trust),
            "conflict": float(conflict),
            "distribution": json.dumps({
                "|".join(k): float(v)
                for k, v in post.items()
            }),
            "marginals": json.dumps(
                dict(marginals)
            )
        })

    return rows


# BB2: Only gate-training families determine trust.
def train_gate(dataset, graph_prior, w_rates,
               seed, domain, scenario):
    candidates = [
        (s, d)
        for s in (0., .25, .5, 1., 1.5, 2.)
        for d in (0., .5, 1.)
    ]
    best = None

    for scale, suppression in candidates:
        results = predict(
            dataset, graph_prior, w_rates,
            "adaptive_joint", seed, domain, scenario,
            scale, suppression
        )
        family_nll = defaultdict(list)
        for r in results:
            post = json.loads(r["distribution"])
            p = post.get(r["gold"], 0.)
            family_nll[r["family"]].append(
                -math.log(max(p, 1e-12))
            )
        score = avg(
            avg(vals)
            for vals in family_nll.values()
        )
        # Prefer simpler/lower graph reliance if tied.
        key = (score, scale, suppression)
        if best is None or key < best[0]:
            best = (key, scale, suppression)

    return best[1], best[2], best[0][0]


# BB3: Family-level selective risk certification.
def chosen_for_answer(r, threshold):
    return (
        r["map_size"] == 1
        and r["confidence"] >= threshold
    )


def select_threshold(tune, target):
    # Selection only on GATE-TUNING families.
    options = []
    for t in np.r_[
        np.linspace(.34, 1., 265), 1.000001
    ]:
        selected = [
            r for r in tune
            if chosen_for_answer(r, t)
        ]
        coverage = len(selected) / len(tune)
        risk = (
            1-avg(r["correct"] for r in selected)
            if selected else 0
        )
        if risk <= target:
            options.append(
                (coverage, -risk, -t, float(t))
            )
    return max(options)[-1] if options else 1.000001


def certify_threshold(rows, threshold,
                      risk_target, delta):
    # Independent RISK-CERTIFICATION families.
    # Family is one statistical unit; a family is
    # wrong if ANY accepted prediction is wrong.
    f = defaultdict(list)
    for r in rows:
        if chosen_for_answer(r, threshold):
            f[r["family"]].append(r)

    n = len(f)
    failures = sum(
        any(not r["correct"] for r in vals)
        for vals in f.values()
    )

    if n == 0:
        upper = 1.
    elif failures == n:
        upper = 1.
    else:
        upper = float(
            beta_dist.ppf(
                1-delta,
                failures+1,
                n-failures
            )
        )

    return {
        "risk_families": n,
        "failed_families": failures,
        "family_error_upper": upper,
        "certified": bool(
            n > 0 and upper <= risk_target
        )
    }


def set_calibration(rows, alpha):
    family_scores = defaultdict(list)
    for r in rows:
        marg = json.loads(r["marginals"])
        gold = r["gold"].split("|")
        score = 1.0 - min(
            marg.get(node, 0.)
            for node in gold
        )
        family_scores[r["family"]].append(
            score
        )
    scores = sorted(
        max(vals) for vals in family_scores.values()
    )
    n = len(scores)
    k = math.ceil(
        (n+1)*(1-alpha)
    )
    q = (
        1.0 if k > n
        else float(scores[k-1])
    )
    return q, n


def decisions(rows, threshold, certified,
              q, max_size):
    output = []

    for source in rows:
        r = dict(source)
        marg = json.loads(r["marginals"])
        cutoff = max(0., 1.-q)
        candidate = sorted(
            node for node, p in marg.items()
            if p >= cutoff-1e-12
        )
        if not candidate:
            candidate = sorted(marg)

        # Never invent identifiability.
        if (
            not r["has_witness"]
            and r["num_origin_sets"] > 1
        ):
            candidate = sorted(marg)

        gold = set(r["gold"].split("|"))
        r["candidate"] = "|".join(candidate)
        r["set_size"] = len(candidate)
        r["set_hit"] = int(
            gold.issubset(set(candidate))
        )

        structural = (
            r["num_origin_sets"] == 1
            and r["map_size"] == 1
        )

        # "Structural" is valid only relative to
        # the enumerated candidate-world model.
        if structural:
            action = "ANSWER"
        elif (
            certified
            and chosen_for_answer(r, threshold)
            and len(candidate) == 1
        ):
            action = "ANSWER"
        elif 1 < len(candidate) <= max_size:
            action = "CANDIDATE_SET"
        else:
            action = "ABSTAIN"

        r["action"] = action
        output.append(r)

    return output


# BB4: Evaluation-only graph interventions.
def graph_interventions(x, y):
    worlds, critical = AU.candidate_worlds(x)
    if len(worlds) <= 1:
        return []

    true_edges = set(map(tuple, y["true_edges"]))
    critical_set = set(critical)
    common = (
        set(map(tuple, x["observed_edges"]))
        - critical_set
    )

    variants = []
    for world in worlds:
        candidate = set(map(tuple, world))
        is_truth = (
            candidate & critical_set
        ) == (
            true_edges & critical_set
        )
        obs = sorted(
            common | (candidate & critical_set)
        )
        changed = dict(x)
        changed["observed_edges"] = obs
        variants.append((
            "supportive" if is_truth
            else "misleading",
            changed
        ))
    return variants


def counterfactual_audit(
    dataset, graph_prior, w_rates,
    scales, seed, domain, scenario
):
    result = []

    for x, y, witness in dataset:
        origins, gp, wp = posteriors(
            x, witness, graph_prior, w_rates
        )
        gold = tuple(sorted(y["gold"]))

        for method in (
            "graph_only",
            "witness_only",
            "fixed_joint",
            "adaptive_joint"
        ):
            scale, suppression = (
                scales if method == "adaptive_joint"
                else (1., 0.)
            )
            before, _, _ = fusion(
                origins, gp, wp, method,
                scale, suppression, bool(witness)
            )

            for intervention, changed in graph_interventions(
                x, y
            ):
                oi, g2, w2 = posteriors(
                    changed, witness,
                    graph_prior, w_rates
                )
                after, _, _ = fusion(
                    oi, g2, w2, method,
                    scale, suppression, bool(witness)
                )
                keys = set(before) | set(after)
                tv = .5*sum(
                    abs(before.get(k, 0.)-after.get(k, 0.))
                    for k in keys
                )
                result.append({
                    "seed": seed,
                    "domain": domain,
                    "scenario": scenario,
                    "method": method,
                    "family": y["family"],
                    "case_id": x["case_id"],
                    "condition": y["condition"],
                    "intervention": intervention,
                    "posterior_tv": float(tv),
                    "gold_probability_delta": float(
                        after.get(gold, 0.)
                        - before.get(gold, 0.)
                    ),
                    "before_correct": int(
                        max(before, key=before.get) == gold
                    ),
                    "after_correct": int(
                        max(after, key=after.get) == gold
                    ),
                })
    return result


def paired(predictions):
    per_case = defaultdict(dict)
    for r in predictions:
        per_case[
            (r["seed"], r["domain"],
             r["scenario"], r["case_id"])
        ][r["method"]] = r

    output = []
    for key, methods in per_case.items():
        if "adaptive_joint" not in methods:
            continue
        a = methods["adaptive_joint"]
        for baseline in (
            "graph_only",
            "witness_only",
            "fixed_joint"
        ):
            if baseline not in methods:
                continue
            b = methods[baseline]
            output.append({
                "seed": key[0],
                "domain": key[1],
                "scenario": key[2],
                "family": a["family"],
                "case_id": key[3],
                "condition": a["condition"],
                "baseline": baseline,
                "adaptive_correct": a["correct"],
                "baseline_correct": b["correct"],
                "adaptive_only": int(
                    a["correct"] and not b["correct"]
                ),
                "baseline_only": int(
                    b["correct"] and not a["correct"]
                ),
                "delta": a["correct"]-b["correct"],
            })
    return output


def bootstrap_paired(rows, iterations=400):
    # Average within each family first, then
    # resample families. Do not treat 3 conditions
    # from the same family as independent.
    by_family = groups(rows, ("family",))
    values = np.array([
        avg(r["delta"] for r in v)
        for v in by_family.values()
    ])
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(56781)
    idx = rng.integers(
        0, len(values),
        size=(iterations, len(values))
    )
    means = values[idx].mean(axis=1)
    return (
        float(np.quantile(means, .025)),
        float(np.quantile(means, .975))
    )


def summarize(predictions):
    output = []
    for key, cases in groups(
        predictions,
        ("seed", "domain", "scenario",
         "method", "condition")
    ).items():
        answered = [
            r for r in cases
            if r["action"] == "ANSWER"
        ]
        sets = [
            r for r in cases
            if r["action"] == "CANDIDATE_SET"
        ]
        output.append({
            "seed": key[0],
            "domain": key[1],
            "scenario": key[2],
            "method": key[3],
            "condition": key[4],
            "n": len(cases),
            "forced_exact": avg(
                r["correct"] for r in cases
            ),
            "answer_coverage": len(answered)/len(cases),
            "answer_risk": (
                1-avg(r["correct"] for r in answered)
                if answered else float("nan")
            ),
            "set_coverage": len(sets)/len(cases),
            "set_recall": avg(
                r["set_hit"] for r in sets
            ),
            "mean_set_size": avg(
                r["set_size"] for r in sets
            ),
            "abstention": avg(
                r["action"] == "ABSTAIN" for r in cases
            ),
        })
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out", default="results/mug_e7bb"
    )
    ap.add_argument(
        "--seeds", default="1109,1117,1123,1139,1151"
    )
    ap.add_argument(
        "--ood-families", type=int, default=200
    )
    ap.add_argument(
        "--silent-rate", type=float, default=.30
    )
    ap.add_argument(
        "--target-risk", type=float, default=.10
    )
    ap.add_argument(
        "--risk-delta", type=float, default=.05
    )
    ap.add_argument(
        "--alpha", type=float, default=.10
    )
    args = ap.parse_args()

    if args.ood_families < 180:
        raise ValueError("Use at least 180 OOD families")
    if not 0 < args.target_risk < 1:
        raise ValueError("Invalid target risk")

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    tr = AU.read_id("train")
    va = AU.read_id("val")
    te = AU.read_id("test")

    fams = [
        {y["family"] for x, y in dataset}
        for dataset in (tr, va, te)
    ]
    assert not (fams[0] & fams[1])
    assert not (fams[0] & fams[2])
    assert not (fams[1] & fams[2])

    ood = [
        (AU.visible(x), y)
        for x, y in AU.AS.generate_ood(
            AU.V71, args.ood_families, 987654
        )
    ]
    multi = AU.generate_multi(
        args.ood_families, 876543
    )

    all_preds = []
    all_cf = []
    all_params = []
    all_regimes = []

    seeds = [
        int(x) for x in args.seeds.split(",")
    ]

    for seed in seeds:
        print(
            f"\n========== BB SEED {seed} ==========",
            flush=True
        )

        # Audit / gate tune / risk certify /
        # set calibrate / final held-out.
        # ID has independent original Test families.
        idparts = parts(
            va, [12, 11, 11, 11],
            stable_seed(seed, "id")
        )
        oodparts = parts(
            ood,
            [30, 40, 50, 40, args.ood_families-160],
            stable_seed("ood")
        )
        multiparts = parts(
            multi,
            [30, 40, 50, 40, args.ood_families-160],
            stable_seed("multi")
        )

        domains = {
            "test": (*idparts, te),
            "ood": tuple(oodparts),
            "multi_ood": tuple(multiparts),
        }

        for domain, datasets in domains.items():
            audit_raw, tune_raw, risk_raw, cal_raw, test_raw = datasets

            # Regime inference uses only audited labels.
            graph_audit_data = simulate(
                audit_raw, seed, "original",
                args.silent_rate
            )
            graph_prior = audit_graph_regimes(
                graph_audit_data
            )

            for scenario in SCENARIOS:
                audit = simulate(
                    audit_raw, seed, scenario,
                    args.silent_rate
                )
                tune = simulate(
                    tune_raw, seed, scenario,
                    args.silent_rate
                )
                risk = simulate(
                    risk_raw, seed, scenario,
                    args.silent_rate
                )
                calibration = simulate(
                    cal_raw, seed, scenario,
                    args.silent_rate
                )
                final = simulate(
                    test_raw, seed, scenario,
                    args.silent_rate
                )

                rates = witness_rates(
                    audit_witness(audit)
                )

                scale, suppression, gate_nll = train_gate(
                    tune, graph_prior, rates,
                    seed, domain, scenario
                )

                all_regimes.append({
                    "seed": seed,
                    "domain": domain,
                    "scenario": scenario,
                    "prior_clean": graph_prior[0],
                    "prior_missing": graph_prior[1],
                    "prior_corrupted": graph_prior[2],
                    "witness_tpr": json.dumps(rates[0].tolist()),
                    "witness_fpr": json.dumps(rates[1].tolist()),
                })

                for method in METHODS:
                    opts = (
                        (scale, suppression)
                        if method == "adaptive_joint"
                        else (1., 0.)
                    )

                    tuned = predict(
                        tune, graph_prior, rates,
                        method, seed, domain, scenario,
                        *opts
                    )
                    checked = predict(
                        risk, graph_prior, rates,
                        method, seed, domain, scenario,
                        *opts
                    )
                    calibrated = predict(
                        calibration, graph_prior, rates,
                        method, seed, domain, scenario,
                        *opts
                    )
                    tested = predict(
                        final, graph_prior, rates,
                        method, seed, domain, scenario,
                        *opts
                    )

                    threshold = select_threshold(
                        tuned, args.target_risk
                    )
                    certificate = certify_threshold(
                        checked, threshold,
                        args.target_risk,
                        args.risk_delta
                    )
                    q, ncal = set_calibration(
                        calibrated, args.alpha
                    )

                    max_set = (
                        2 if domain == "test" else 3
                    )
                    all_preds.extend(
                        decisions(
                            tested, threshold,
                            certificate["certified"],
                            q, max_set
                        )
                    )

                    all_params.append({
                        "seed": seed,
                        "domain": domain,
                        "scenario": scenario,
                        "method": method,
                        "scale": opts[0],
                        "suppression": opts[1],
                        "gate_nll": gate_nll,
                        "threshold": threshold,
                        "risk_families": certificate[
                            "risk_families"
                        ],
                        "failed_families": certificate[
                            "failed_families"
                        ],
                        "family_error_upper": certificate[
                            "family_error_upper"
                        ],
                        "certified": int(
                            certificate["certified"]
                        ),
                        "set_q": q,
                        "set_cal_families": ncal,
                    })

                all_cf.extend(
                    counterfactual_audit(
                        final, graph_prior, rates,
                        (scale, suppression),
                        seed, domain, scenario
                    )
                )

                print(
                    "[SCENARIO COMPLETE]",
                    domain, scenario,
                    f"gate=({scale},{suppression})",
                    f"cases={len(final)}",
                    flush=True
                )

        # Checkpoint after every seed.
        dump(out/"bb_predictions.csv", all_preds)
        dump(out/"bb_parameters.csv", all_params)
        dump(out/"bb_regimes.csv", all_regimes)
        dump(out/"bb_counterfactual.csv", all_cf)
        dump(out/"bb_summary.csv", summarize(all_preds))
        dump(out/"bb_paired.csv", paired(all_preds))

        print(
            f"[SEED COMPLETE] {seed}",
            flush=True
        )

    comparisons = []
    for key, sub in groups(
        paired(all_preds),
        ("domain", "scenario", "baseline")
    ).items():
        lo, hi = bootstrap_paired(sub)
        comparisons.append({
            "domain": key[0],
            "scenario": key[1],
            "baseline": key[2],
            "cases": len(sub),
            "adaptive_only": sum(
                r["adaptive_only"] for r in sub
            ),
            "baseline_only": sum(
                r["baseline_only"] for r in sub
            ),
            "delta_exact": avg(
                r["delta"] for r in sub
            ),
            "bootstrap_low": lo,
            "bootstrap_high": hi,
        })
    dump(out/"bb_incremental_summary.csv", comparisons)

    print("\nLIMITATIONS:")
    print("- Synthetic numeric provenance.")
    print("- Known candidate-world constraints.")
    print("- Corrupted graph is modeled as uniform")
    print("  replacement with a different valid world.")
    print("- Original synthetic multi-OOD corruption")
    print("  is cyclic, so channel is approximate.")
    print("- Risk certificate assumes independent")
    print("  held-out families and a fixed selected threshold.")
    print("- Family error bound is NOT an exact")
    print("  conditional answer-risk guarantee.")
    print("- Model selection and calibration are separated.")
    print("- No newly trained GNN in BB.")
    print("\n[DONE] E7-BB", flush=True)


if __name__ == "__main__":
    main()
