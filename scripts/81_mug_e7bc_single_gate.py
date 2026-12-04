#!/usr/bin/env python3
"""
E7-BC: Identifiable Evidence Trust / Single Gate

BC1 - Single mixed-quality reliability gate
BC2 - Graph/Witness conflict attribution
BC3 - Source-selective posterior fusion
BC4 - Family-level risk and set calibration
BC5 - Leave-One-Quality-Out / graph necessity /
      family-cluster paired bootstrap

Reuses BB:
    scripts/80_mug_e7bb_adaptive_trust.py

Important:
1. The gate NEVER receives scenario or gold as features.
2. Audit labels are independent of gate/tune/test families.
3. Witness quality is estimated from audited anchors for
   each evaluation batch (audit-assisted adaptation).
4. All test-family gold labels are evaluator-only.
5. No GNN is trained in this experiment.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scipy.stats import beta as beta_dist
from scipy.special import softmax

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]

METHODS = (
    "graph_only",
    "witness_only",
    "fixed_joint",
    "single_gate",
)

SCENARIOS = (
    "original",
    "weak",
    "inverted",
    "no_witness",
)


def import_module(filename, name):
    path = ROOT / "scripts" / filename

    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


BB = import_module(
    "80_mug_e7bb_adaptive_trust.py",
    "mug_bb_for_bc",
)

AU = BB.AU
AZ = BB.AZ


def stable_seed(*parts):
    data = hashlib.sha256(
        "|".join(map(str, parts)).encode()
    ).digest()

    return int.from_bytes(data[:8], "big") % (2**32)


def save_csv(path, rows):
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values = list(values)

    return (
        float(np.mean(values))
        if values
        else float("nan")
    )


def grouped(rows, keys):
    result = defaultdict(list)

    for r in rows:
        key = tuple(r[k] for k in keys)
        result[key].append(r)

    return result


def partitions(records, sizes, seed):
    names = sorted({
        y["family"]
        for x, y in records
    })

    if sum(sizes) != len(names):
        raise ValueError(
            f"Partition mismatch {sizes} != {len(names)}"
        )

    rng = np.random.default_rng(seed)
    rng.shuffle(names)

    result = []
    start = 0

    for count in sizes:
        selected = set(names[start:start + count])
        start += count

        result.append([
            (x, y)
            for x, y in records
            if y["family"] in selected
        ])

    family_sets = [
        {
            y["family"]
            for x, y in section
        }
        for section in result
    ]

    for i in range(len(family_sets)):
        for j in range(i + 1, len(family_sets)):
            assert family_sets[i].isdisjoint(
                family_sets[j]
            )

    return result


def prepare(records, seed, scenario, silent):
    return AZ.prepare(
        AU,
        records,
        seed,
        scenario,
        silent,
    )


# ----------------------------------------------------
# BC1: Reliability rates from independent audit
# ----------------------------------------------------

def audit_params(data):
    graph_prior = BB.audit_graph_regimes(data)
    witness = AZ.audit_reliability(data)

    tpr, fpr = BB.witness_rates(witness)

    return graph_prior, (tpr, fpr), witness


# ----------------------------------------------------
# BC2: Observable expert disagreement features
# ----------------------------------------------------

def entropy(p):
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 1e-12, 1.)

    return float(-np.sum(p * np.log(p)))


def js_divergence(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    midpoint = .5 * (a + b)

    def kl(x, y):
        mask = x > 0
        return float(np.sum(
            x[mask] * np.log(
                x[mask] / np.maximum(y[mask], 1e-12)
            )
        ))

    return .5 * (
        kl(a, midpoint)
        + kl(b, midpoint)
    )


def origin_distribution(origin_sets, world_prob):
    origin_prob = defaultdict(float)

    for origin, p in zip(origin_sets, world_prob):
        origin_prob[tuple(origin)] += float(p)

    return dict(origin_prob)


def compatible_experts(x, witness, graph_prior, rates):
    """
    Returns all three expert posteriors on the SAME
    origin-set support.

    No gold, condition or scenario used here.
    """
    origin_sets, graph, witness_prob = (
        BB.posteriors(
            x, witness, graph_prior, rates
        )
    )

    g = origin_distribution(
        origin_sets, graph
    )
    w = origin_distribution(
        origin_sets, witness_prob
    )

    # BB fixed joint uses product-of-experts.
    joint_world = softmax(
        np.log(np.clip(graph, 1e-12, 1))
        + np.log(np.clip(witness_prob, 1e-12, 1))
    )

    j = origin_distribution(
        origin_sets, joint_world
    )

    keys = sorted(set(g) | set(w) | set(j))

    probabilities = np.asarray([
        [expert.get(k, 0.) for k in keys]
        for expert in (g, w, j)
    ])

    probabilities = probabilities / (
        probabilities.sum(axis=1, keepdims=True)
    )

    return keys, probabilities


def visible_features(
    x,
    witness,
    keys,
    experts,
    graph_prior,
    rates,
):
    """
    Only information observable at inference time.

    No scenario/condition/family ID or gold.
    """
    g, w, j = experts

    _, critical = AU.candidate_worlds(x)

    observed = set(map(
        tuple, x["observed_edges"]
    ))

    n_critical = len(critical)

    observed_critical = sum(
        e in observed for e in critical
    )

    all_hits = [
        hit
        for hits in witness.values()
        for hit in hits
    ]

    per_channel = [
        [hits[c] for hits in witness.values()]
        for c in range(3)
    ]

    tpr, fpr = rates

    discrepancy = float(
        np.argmax(g) != np.argmax(w)
    )

    witness_margin = float(
        np.sort(w)[-1] - np.sort(w)[-2]
        if len(w) >= 2 else 1.
    )

    graph_margin = float(
        np.sort(g)[-1] - np.sort(g)[-2]
        if len(g) >= 2 else 1.
    )

    features = [
        math.log1p(len(keys)),
        float(bool(witness)),
        float(len(witness)),
        float(n_critical),
        float(observed_critical),
        observed_critical / max(1, n_critical),
        float(np.max(g)),
        float(np.max(w)),
        float(np.max(j)),
        entropy(g),
        entropy(w),
        entropy(j),
        graph_margin,
        witness_margin,
        discrepancy,
        js_divergence(g, w),
        float(np.sum(np.abs(g-w))) / 2,
        float(np.sum(g*w)),
        mean(all_hits) if all_hits else 0.,
        *[
            mean(v) if v else 0.
            for v in per_channel
        ],
        *list(np.asarray(tpr)-np.asarray(fpr)),
        float(
            np.mean(np.asarray(tpr)-np.asarray(fpr))
        ),
        *list(graph_prior),
    ]

    return np.asarray(features, dtype=float)


def build_examples(
    records,
    graph_prior,
    rates,
    seed,
    domain,
    scenario,
):
    examples = []

    for x, y, witness in records:
        keys, experts = compatible_experts(
            x, witness, graph_prior, rates
        )

        features = visible_features(
            x, witness, keys, experts,
            graph_prior, rates
        )

        gold = tuple(sorted(y["gold"]))

        examples.append({
            "seed": seed,
            "domain": domain,
            "scenario": scenario,
            "condition": y["condition"],
            "family": y["family"],
            "case_id": x["case_id"],
            "keys": keys,
            "experts": experts,
            "features": features,
            "gold": gold,
            "has_witness": int(bool(witness)),
            "graph_observed": int(bool(
                x["observed_edges"]
            )),
        })

    return examples


# ----------------------------------------------------
# BC3: One source-selection gate
# ----------------------------------------------------

def train_gate(examples, seed):
    """
    Three-class expert-choice learner.

    Pseudo-label is expert with highest gold-origin
    probability. This label uses ONLY gate-train gold.

    IMPORTANT:
      That is not proof of causal source reliability.
      Held-out gain is the scientific test.
    """
    X = []
    Y = []
    weights = []

    counts = Counter(
        e["family"] for e in examples
    )

    for e in examples:
        if e["gold"] not in e["keys"]:
            continue

        idx = e["keys"].index(e["gold"])
        probabilities = e["experts"][:, idx]

        winner = int(np.argmax(probabilities))

        X.append(e["features"])
        Y.append(winner)

        weights.append(
            1 / counts[e["family"]]
        )

    X = np.asarray(X)
    Y = np.asarray(Y)
    weights = np.asarray(weights)

    if len(X) < 20:
        raise RuntimeError(
            "Too few gate training examples"
        )

    classes = sorted(set(Y))

    if len(classes) < 2:
        return {
            "constant": classes[0],
            "model": None,
            "classes": classes,
            "train_n": len(X),
        }

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=.20,
            max_iter=2000,
            random_state=seed,
            class_weight=None,
        ),
    )

    model.fit(
        X, Y,
        logisticregression__sample_weight=weights
    )

    return {
        "constant": None,
        "model": model,
        "classes": classes,
        "train_n": len(X),
    }


def gate_weights(model_bundle, features):
    weights = np.zeros(3, dtype=float)

    if model_bundle["model"] is None:
        weights[model_bundle["constant"]] = 1.
    else:
        probs = model_bundle["model"].predict_proba(
            features.reshape(1, -1)
        )[0]

        classes = model_bundle["model"].named_steps[
            "logisticregression"
        ].classes_

        for label, p in zip(classes, probs):
            weights[int(label)] = float(p)

    return weights / weights.sum()


def predictions(examples, gate, model_name):
    rows = []

    for e in examples:
        if model_name == "graph_only":
            weights = np.array([1., 0., 0.])
        elif model_name == "witness_only":
            weights = np.array([0., 1., 0.])
        elif model_name == "fixed_joint":
            weights = np.array([0., 0., 1.])
        else:
            weights = gate_weights(
                gate, e["features"]
            )

        posterior = weights @ e["experts"]
        posterior /= posterior.sum()

        ranked = sorted(
            zip(e["keys"], posterior),
            key=lambda z: (-z[1], z[0])
        )

        best, confidence = ranked[0]

        gold = e["gold"]

        post_dict = {
            "|".join(k): float(p)
            for k, p in zip(e["keys"], posterior)
        }

        rows.append({
            "seed": e["seed"],
            "domain": e["domain"],
            "scenario": e["scenario"],
            "condition": e["condition"],
            "family": e["family"],
            "case_id": e["case_id"],
            "method": model_name,
            "gold": "|".join(gold),
            "prediction": "|".join(best),
            "correct": int(best == gold),
            "confidence": float(confidence),
            "origin_support": len(e["keys"]),
            "has_witness": e["has_witness"],
            "gate_graph": float(weights[0]),
            "gate_witness": float(weights[1]),
            "gate_joint": float(weights[2]),
            "posterior": json.dumps(post_dict),
        })

    return rows


# ----------------------------------------------------
# BC4: Family-disjoint calibration
# ----------------------------------------------------

def choose_threshold(rows, target_risk):
    options = []

    for threshold in np.r_[
        np.linspace(.35, 1., 261),
        1.000001
    ]:
        chosen = [
            r for r in rows
            if r["confidence"] >= threshold
        ]

        risk = (
            1-mean(r["correct"] for r in chosen)
            if chosen else 0.
        )

        coverage = len(chosen)/len(rows)

        if risk <= target_risk:
            options.append((
                coverage, -risk, -threshold,
                float(threshold)
            ))

    return (
        max(options)[-1]
        if options else 1.000001
    )


def certificate(rows, threshold, target, delta):
    """
    Clopper-Pearson upper confidence bound for
    family-level any-error among accepted families.

    This does not certify arbitrary OOD shifts.
    """
    families = defaultdict(list)

    for r in rows:
        if r["confidence"] >= threshold:
            families[r["family"]].append(r)

    n = len(families)

    failures = sum(
        any(not r["correct"] for r in group)
        for group in families.values()
    )

    upper = (
        1.
        if n == 0 or failures == n
        else float(beta_dist.ppf(
            1-delta,
            failures+1,
            n-failures
        ))
    )

    return {
        "accepted_families": n,
        "failed_families": failures,
        "family_error_upper": upper,
        "certified": int(
            n > 0 and upper <= target
        ),
    }


def conformal_q(rows, alpha):
    family_scores = defaultdict(list)

    for r in rows:
        p = json.loads(r["posterior"])
        score = 1-p.get(r["gold"], 0.)

        family_scores[r["family"]].append(
            score
        )

    values = sorted(
        max(v)
        for v in family_scores.values()
    )

    n = len(values)
    k = math.ceil((n+1)*(1-alpha))

    q = 1.0 if k > n else float(values[k-1])

    return q, n


def apply_decisions(rows, threshold, cert, q):
    output = []

    for source in rows:
        r = dict(source)

        posterior = json.loads(r["posterior"])
        cutoff = max(0., 1-q)

        candidates = sorted(
            origin for origin, p in posterior.items()
            if p >= cutoff-1e-12
        )

        if not candidates:
            candidates = sorted(posterior)

        # Preserve all indistinguishable worlds when
        # no witness supports discrimination.
        if (
            not r["has_witness"]
            and r["origin_support"] > 1
        ):
            candidates = sorted(posterior)

        structural = (
            r["origin_support"] == 1
        )

        can_answer = (
            structural
            or (
                bool(cert["certified"])
                and r["confidence"] >= threshold
                and len(candidates) == 1
            )
        )

        if can_answer:
            action = "ANSWER"
        elif len(candidates) > 1:
            action = "CANDIDATE_SET"
        else:
            action = "ABSTAIN"

        r["action"] = action
        r["candidate_set"] = ";".join(candidates)
        r["set_size"] = len(candidates)
        r["set_hit"] = int(
            r["gold"] in candidates
        )

        output.append(r)

    return output


# ----------------------------------------------------
# BC5: paired and family bootstrap
# ----------------------------------------------------

def pairwise(rows):
    cases = defaultdict(dict)

    for r in rows:
        key = (
            r["seed"],
            r["domain"],
            r["scenario"],
            r["case_id"],
        )
        cases[key][r["method"]] = r

    results = []

    for key, methods in cases.items():
        a = methods.get("single_gate")

        if a is None:
            continue

        for baseline in (
            "graph_only",
            "witness_only",
            "fixed_joint",
        ):
            b = methods.get(baseline)

            if b is None:
                continue

            results.append({
                "seed": a["seed"],
                "domain": a["domain"],
                "scenario": a["scenario"],
                "family": a["family"],
                "condition": a["condition"],
                "case_id": a["case_id"],
                "baseline": baseline,
                "gate_correct": a["correct"],
                "baseline_correct": b["correct"],
                "gate_only": int(
                    a["correct"] and not b["correct"]
                ),
                "baseline_only": int(
                    b["correct"] and not a["correct"]
                ),
                "delta": a["correct"]-b["correct"],
            })

    return results


def bootstrap_ci(rows, seed, iterations=500):
    """
    Resamples UNIQUE families, retaining all seeds
    and all conditions of the selected family.
    """
    families = grouped(rows, ("family",))

    values = np.asarray([
        mean(r["delta"] for r in group)
        for group in families.values()
    ])

    if not len(values):
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)

    index = rng.integers(
        0,
        len(values),
        size=(iterations, len(values)),
    )

    scores = values[index].mean(axis=1)

    return (
        float(np.quantile(scores, .025)),
        float(np.quantile(scores, .975)),
    )


def summarize(rows):
    results = []

    for key, cases in grouped(
        rows,
        ("seed", "domain", "gate_training",
         "scenario", "method")
    ).items():
        answered = [
            r for r in cases
            if r["action"] == "ANSWER"
        ]
        sets = [
            r for r in cases
            if r["action"] == "CANDIDATE_SET"
        ]

        results.append({
            "seed": key[0],
            "domain": key[1],
            "gate_training": key[2],
            "scenario": key[3],
            "method": key[4],
            "n": len(cases),
            "forced_exact": mean(
                r["correct"] for r in cases
            ),
            "answer_coverage": len(answered)/len(cases),
            "answer_risk": (
                1-mean(r["correct"] for r in answered)
                if answered else float("nan")
            ),
            "set_coverage": len(sets)/len(cases),
            "set_recall": mean(
                r["set_hit"] for r in sets
            ),
            "mean_set_size": mean(
                r["set_size"] for r in sets
            ),
            "abstention": mean(
                r["action"] == "ABSTAIN"
                for r in cases
            ),
            "gate_graph": mean(
                r["gate_graph"] for r in cases
            ),
            "gate_witness": mean(
                r["gate_witness"] for r in cases
            ),
            "gate_joint": mean(
                r["gate_joint"] for r in cases
            ),
        })

    return results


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
    parser.add_argument(
        "--target-risk",
        type=float,
        default=.10
    )
    parser.add_argument(
        "--risk-delta",
        type=float,
        default=.05
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=.10
    )

    args = parser.parse_args()

    if args.ood_families < 300:
        raise ValueError(
            "At least 300 OOD families required"
        )

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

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
    all_gate_parameters = []
    all_certificates = []

    for seed in seeds:
        print(
            f"\n========== BC SEED {seed} ==========",
            flush=True
        )

        for domain, source in (
            ("ood", ood),
            ("multi_ood", multi),
        ):
            n = len({
                y["family"] for x, y in source
            })

            # Audit / gate / tune / risk /
            # set calibration / final test.
            sizes = [
                30, 100, 50, 60, 30,
                n-270
            ]

            (
                audit_raw,
                gate_raw,
                tune_raw,
                risk_raw,
                set_raw,
                test_raw,
            ) = partitions(
                source,
                sizes,
                stable_seed(domain, "fixed_split")
            )

            scenario_cache = {}

            for scenario in SCENARIOS:
                audit = prepare(
                    audit_raw, seed,
                    scenario, args.silent_rate
                )
                graph_prior, rates, audit_w = (
                    audit_params(audit)
                )

                split_examples = {}

                for name, records in (
                    ("gate", gate_raw),
                    ("tune", tune_raw),
                    ("risk", risk_raw),
                    ("set", set_raw),
                    ("test", test_raw),
                ):
                    dataset = prepare(
                        records, seed,
                        scenario, args.silent_rate
                    )

                    split_examples[name] = build_examples(
                        dataset,
                        graph_prior, rates,
                        seed, domain, scenario
                    )

                scenario_cache[scenario] = {
                    "examples": split_examples,
                    "audit_positive": audit_w["npos"],
                    "audit_negative": audit_w["nneg"],
                }

            for mode in (
                "pooled",
                "leave_inverted_out",
            ):
                training_qualities = (
                    SCENARIOS
                    if mode == "pooled"
                    else (
                        "original",
                        "weak",
                        "no_witness",
                    )
                )

                gate_training = [
                    e
                    for scenario in training_qualities
                    for e in scenario_cache[
                        scenario
                    ]["examples"]["gate"]
                ]

                gate = train_gate(
                    gate_training,
                    stable_seed(seed, domain, mode)
                )

                def predict_split(name, method, qualities):
                    return [
                        r
                        for scenario in qualities
                        for r in predictions(
                            scenario_cache[scenario][
                                "examples"
                            ][name],
                            gate,
                            method,
                        )
                    ]

                # Gate model selection and risk calibration
                # are SEPARATE from test evaluation.
                for method in METHODS:
                    tune_rows = predict_split(
                        "tune",
                        method,
                        training_qualities
                    )

                    threshold = choose_threshold(
                        tune_rows,
                        args.target_risk
                    )

                    risk_rows = predict_split(
                        "risk",
                        method,
                        training_qualities
                    )

                    cert = certificate(
                        risk_rows,
                        threshold,
                        args.target_risk,
                        args.risk_delta,
                    )

                    set_rows = predict_split(
                        "set",
                        method,
                        training_qualities
                    )

                    q, ncal = conformal_q(
                        set_rows,
                        args.alpha
                    )

                    all_certificates.append({
                        "seed": seed,
                        "domain": domain,
                        "gate_training": mode,
                        "method": method,
                        "threshold": threshold,
                        "set_q": q,
                        "set_families": ncal,
                        **cert,
                    })

                    for scenario in SCENARIOS:
                        test_examples = (
                            scenario_cache[scenario][
                                "examples"
                            ]["test"]
                        )

                        result = predictions(
                            test_examples,
                            gate,
                            method
                        )

                        result = apply_decisions(
                            result,
                            threshold,
                            cert,
                            q,
                        )

                        for row in result:
                            row["gate_training"] = mode

                        all_predictions.extend(result)

                for scenario in SCENARIOS:
                    all_gate_parameters.append({
                        "seed": seed,
                        "domain": domain,
                        "gate_training": mode,
                        "evaluated_scenario": scenario,
                        "quality_seen_by_gate": int(
                            scenario in training_qualities
                        ),
                        "train_examples": gate["train_n"],
                        "audit_positive": scenario_cache[
                            scenario
                        ]["audit_positive"],
                        "audit_negative": scenario_cache[
                            scenario
                        ]["audit_negative"],
                    })

                print(
                    "[MODE COMPLETE]",
                    seed, domain, mode,
                    flush=True
                )

        save_csv(
            out/"bc_predictions.csv",
            all_predictions
        )
        save_csv(
            out/"bc_gate_training.csv",
            all_gate_parameters
        )
        save_csv(
            out/"bc_certificates.csv",
            all_certificates
        )
        save_csv(
            out/"bc_summary.csv",
            summarize(all_predictions)
        )

        print(
            f"[SEED COMPLETE] {seed}",
            flush=True
        )

    pairs = []

    # Keep training mode in paired comparison keys.
    for mode in ("pooled", "leave_inverted_out"):
        subset = [
            r for r in all_predictions
            if r["gate_training"] == mode
        ]
        for r in pairwise(subset):
            r["gate_training"] = mode
            pairs.append(r)

    save_csv(out/"bc_paired.csv", pairs)

    comparisons = []

    for key, rows in grouped(
        pairs,
        ("domain", "gate_training",
         "scenario", "baseline")
    ).items():
        lo, hi = bootstrap_ci(
            rows,
            stable_seed(*key),
        )

        comparisons.append({
            "domain": key[0],
            "gate_training": key[1],
            "scenario": key[2],
            "baseline": key[3],
            "cases": len(rows),
            "gate_only": sum(
                r["gate_only"] for r in rows
            ),
            "baseline_only": sum(
                r["baseline_only"] for r in rows
            ),
            "delta_exact": mean(
                r["delta"] for r in rows
            ),
            "ci_low": lo,
            "ci_high": hi,
        })

    save_csv(
        out/"bc_incremental.csv",
        comparisons,
    )

    print("\n[SCIENTIFIC LIMITATIONS]")
    print("- Synthetic provenance, known world constraints")
    print("- Witness rates require independently verified audit anchors")
    print("- No scenario identifier passed to gate")
    print("- LOO gate test still uses target-quality audit anchors")
    print("- Risk certificate applies to selected families only")
    print("- Conformal guarantee requires exchangeable families")
    print("- Mixed scenarios from one family are correlated")
    print("- Graph/Witness experts may share synthetic assumptions")
    print("- GNN incremental performance remains untested in BC")
    print("\n[DONE] E7-BC", flush=True)


if __name__ == "__main__":
    main()
