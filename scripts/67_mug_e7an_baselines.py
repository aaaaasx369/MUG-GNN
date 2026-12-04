#!/usr/bin/env python3
"""
MUG-GNN E7-AN
Matched Graph-Necessity Baseline Evaluation

All models share controlled fact-state observations.
GraphSearch is a symbolic oracle, NOT a trained GNN.
Evaluation is paired at family level.
"""

import argparse
import csv
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

METHODS = [
    "TextTemporal",
    "DegreeOnly",
    "GraphSearch",
    "GraphSearchShuffled",
    "GraphSearchTrustGate",
]


def load_cases(data_dir, split):
    path = data_dir / f"v7_{split}.json"
    cases = json.loads(path.read_text())
    assert len({c["graph_id"] for c in cases}) == len(cases)
    return cases


def incoming_map(edges):
    incoming = defaultdict(set)
    for a, b in edges:
        incoming[b].add(a)
    return incoming


def ancestors(target, edges):
    incoming = incoming_map(edges)
    visited = set()
    stack = [target]

    while stack:
        n = stack.pop()
        if n in visited:
            continue
        visited.add(n)
        stack.extend(incoming[n])

    return visited


def derive_gold(nodes, edges, target, fact):
    incoming = incoming_map(edges)
    relevant = ancestors(target, edges)

    result = []
    for n in sorted(relevant):
        if nodes[n]["states"][fact] != "U":
            continue
        if not any(
            nodes[p]["states"][fact] == "U"
            for p in incoming[n]
        ):
            result.append(n)

    return result


def candidates(case):
    """
    Candidate retrieval using controlled fact states.

    Restricts to pre-target nodes having U state,
    preceded by at least one S-state parent.

    This is intentionally an oracle-assisted diagnostic.
    """
    nodes = case["claims"]
    fact = case["target_fact"]
    target = case["target"]
    target_time = nodes[target]["time"]

    # Build a candidate set from the stable observed
    # portion; no gold_origin fields are accessed.
    edges = case["observed_edges"]
    incoming = incoming_map(edges)

    result = []

    for n, attrs in nodes.items():
        if attrs["time"] >= target_time:
            continue
        if attrs["states"][fact] != "U":
            continue

        parents = incoming[n]
        if not parents:
            continue

        if any(
            nodes[p]["states"][fact] == "S"
            for p in parents
        ):
            result.append(n)

    return sorted(result)


def degree_features(nodes, edges):
    indeg = Counter()
    outdeg = Counter()

    for a, b in edges:
        outdeg[a] += 1
        indeg[b] += 1

    return {
        n: (indeg[n], outdeg[n])
        for n in nodes
    }


def text_temporal(case, pool):
    if not pool:
        return None

    nodes = case["claims"]

    # Deterministic non-graph ranking.
    # Equal text/time -> fixed tie break.
    return min(
        pool,
        key=lambda n: (
            nodes[n]["time"],
            nodes[n]["text"],
            n
        )
    )


def degree_only(case, pool):
    if not pool:
        return None

    nodes = case["claims"]
    deg = degree_features(
        nodes, case["observed_edges"]
    )

    return min(
        pool,
        key=lambda n: (
            -deg[n][1],
            deg[n][0],
            nodes[n]["time"],
            n
        )
    )


def swapped_observation(case):
    """
    Controlled structural negative test:
    interchange relay-to-sink wiring.

    The complete informative matched pair is
    used; this is NOT a general graph shuffler.
    """
    edges = [tuple(e) for e in case["observed_edges"]]
    side = case["counterfactual_side"]

    if side not in ("A", "B"):
        return edges

    old = (
        [("rA", "T"), ("rB", "D")]
        if side == "A"
        else [("rA", "D"), ("rB", "T")]
    )
    new = (
        [("rA", "D"), ("rB", "T")]
        if side == "A"
        else [("rA", "T"), ("rB", "D")]
    )

    if not all(e in edges for e in old):
        return edges

    result = [e for e in edges if e not in old]
    result.extend(new)
    return result


def graph_search(case, pool, shuffled=False):
    edges = (
        swapped_observation(case)
        if shuffled
        else [tuple(e) for e in case["observed_edges"]]
    )

    found = derive_gold(
        case["claims"],
        edges,
        case["target"],
        case["target_fact"]
    )

    result = sorted(set(found) & set(pool))

    # We only return a unique answer. Otherwise abstain.
    return result[0] if len(result) == 1 else None


def predict(case, method, pool):
    if method == "TextTemporal":
        return text_temporal(case, pool)

    if method == "DegreeOnly":
        return degree_only(case, pool)

    if method == "GraphSearch":
        return graph_search(case, pool)

    if method == "GraphSearchShuffled":
        return graph_search(case, pool, shuffled=True)

    if method == "GraphSearchTrustGate":
        # IMPORTANT: This explicit flag is privileged
        # metadata, not a learned reliability estimator.
        if case["edge_trust"] != "verified":
            return None
        return graph_search(case, pool)

    raise ValueError(method)


def evaluate(cases, split):
    records = []

    for case in cases:
        fact = case["target_fact"]
        gold = set(case["gold_target_fact_origins"][fact])
        pool = candidates(case)

        assert gold
        assert gold.issubset(set(pool)), (
            case["graph_id"], gold, pool
        )

        for method in METHODS:
            p = predict(case, method, pool)
            answered = p is not None
            correct = answered and p in gold

            records.append({
                "split": split,
                "graph_id": case["graph_id"],
                "family_id": case["family_id"],
                "pair_id": case["pair_id"] or "",
                "side": case["counterfactual_side"] or "",
                "condition": case["condition"],
                "method": method,
                "prediction": p or "",
                "gold": "|".join(sorted(gold)),
                "answered": int(answered),
                "correct": int(correct),
                "abstained": int(not answered),
                "identifiable": int(
                    case["identifiable_from_observation"]
                ),
                "n_candidates": len(pool)
            })

    return records


def metrics(rows):
    n = len(rows)
    answers = [r for r in rows if r["answered"]]
    correct = sum(r["correct"] for r in rows)

    return {
        "cases": n,
        "coverage": len(answers) / n,
        "overall_accuracy": correct / n,
        "answered_accuracy": (
            correct / len(answers)
            if answers else None
        ),
        "abstention_rate": (
            sum(r["abstained"] for r in rows) / n
        ),
    }


def summarize(rows):
    groups = defaultdict(list)

    for r in rows:
        groups[
            (r["split"], r["condition"], r["method"])
        ].append(r)

    result = []

    for (split, condition, method), group in sorted(
        groups.items()
    ):
        result.append({
            "split": split,
            "condition": condition,
            "method": method,
            **metrics(group)
        })

    return result


def pair_audit(rows):
    groups = defaultdict(dict)

    for r in rows:
        if r["condition"] != "informative":
            continue

        key = (
            r["split"],
            r["method"],
            r["pair_id"]
        )
        groups[key][r["side"]] = r

    output = []

    for (split, method, pair_id), pair in groups.items():
        assert set(pair) == {"A", "B"}

        a, b = pair["A"], pair["B"]

        output.append({
            "split": split,
            "method": method,
            "pair_id": pair_id,
            "both_correct": int(
                a["correct"] and b["correct"]
            ),
            "prediction_changes": int(
                a["prediction"] != b["prediction"]
            ),
            "both_answered": int(
                a["answered"] and b["answered"]
            )
        })

    return output


def bootstrap_pair_delta(pair_rows, split, a, b,
                         seed=1109, nboot=3000):
    by_method = defaultdict(dict)

    for r in pair_rows:
        if r["split"] != split:
            continue
        by_method[r["method"]][r["pair_id"]] = (
            r["both_correct"]
        )

    pa = by_method[a]
    pb = by_method[b]

    keys = sorted(set(pa) & set(pb))

    diff = [pa[k] - pb[k] for k in keys]

    if not diff:
        return None

    rng = random.Random(seed)
    means = []

    for _ in range(nboot):
        sampled = [
            diff[rng.randrange(len(diff))]
            for _ in diff
        ]
        means.append(statistics.mean(sampled))

    means.sort()

    return {
        "split": split,
        "comparison": f"{a} - {b}",
        "pairs": len(keys),
        "delta_both_correct": statistics.mean(diff),
        "ci_low": means[int(0.025 * (nboot - 1))],
        "ci_high": means[int(0.975 * (nboot - 1))]
    }


def write_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def print_table(title, rows, cols):
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)

    for row in rows:
        print(" | ".join(
            f"{col}={row.get(col)}"
            for col in cols
        ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-dir",
        default="results/mug_e7am/data"
    )
    ap.add_argument(
        "--out",
        default="results/mug_e7an"
    )
    ap.add_argument("--seed", type=int, default=1109)
    args = ap.parse_args()

    data_dir = ROOT / args.data_dir
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    cases_by_split = {
        split: load_cases(data_dir, split)
        for split in ("train", "val", "test")
    }

    family_sets = {
        split: {c["family_id"] for c in cases}
        for split, cases in cases_by_split.items()
    }

    for a, b in [
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ]:
        assert family_sets[a].isdisjoint(family_sets[b])

    all_rows = []

    for split, cases in cases_by_split.items():
        records = evaluate(cases, split)
        all_rows.extend(records)
        print(
            f"[EVALUATED] {split}: "
            f"{len(cases)} cases",
            flush=True
        )

    summary = summarize(all_rows)
    pairs = pair_audit(all_rows)

    pair_summary = []

    for split in ("val", "test"):
        for method in METHODS:
            group = [
                r for r in pairs
                if r["split"] == split
                and r["method"] == method
            ]

            pair_summary.append({
                "split": split,
                "method": method,
                "pairs": len(group),
                "both_correct_rate": statistics.mean(
                    r["both_correct"] for r in group
                ),
                "prediction_flip_rate": statistics.mean(
                    r["prediction_changes"] for r in group
                )
            })

    comparisons = []

    for split in ("val", "test"):
        for baseline in (
            "TextTemporal",
            "DegreeOnly",
            "GraphSearchShuffled"
        ):
            result = bootstrap_pair_delta(
                pairs,
                split,
                "GraphSearch",
                baseline,
                seed=args.seed
            )
            if result:
                comparisons.append(result)

    write_csv(out / "an_predictions.csv", all_rows)
    write_csv(out / "an_summary.csv", summary)
    write_csv(out / "an_pair_details.csv", pairs)
    write_csv(out / "an_pair_summary.csv", pair_summary)
    write_csv(out / "an_pair_bootstrap.csv", comparisons)

    print_table(
        "E7-AN TEST SUMMARY",
        [r for r in summary if r["split"] == "test"],
        [
            "condition", "method", "cases",
            "coverage", "overall_accuracy",
            "answered_accuracy"
        ]
    )

    print_table(
        "E7-AN MATCHED COUNTERFACTUAL PAIRS",
        [r for r in pair_summary if r["split"] == "test"],
        [
            "method", "pairs",
            "both_correct_rate",
            "prediction_flip_rate"
        ]
    )

    print_table(
        "E7-AN PAIRED BOOTSTRAP",
        [r for r in comparisons if r["split"] == "test"],
        [
            "comparison", "pairs",
            "delta_both_correct",
            "ci_low", "ci_high"
        ]
    )

    print("\nIMPORTANT LIMITATIONS:")
    print("- Fact states are provided by a symbolic oracle.")
    print("- This experiment does not train MUG-GNN.")
    print("- TrustGate reads explicit unverified-edge metadata.")
    print("- DegreeOnly is a deterministic heuristic.")
    print("- Missing and corrupted cases cannot be")
    print("  solved uniquely without additional assumptions.")
    print("- Fixed graph templates may create shortcuts.")
    print("- Bootstrap is clustered by matched family.")

    print(f"\n[DONE] E7-AN: {out}", flush=True)


if __name__ == "__main__":
    main()
