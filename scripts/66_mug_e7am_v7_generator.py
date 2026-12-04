#!/usr/bin/env python3
"""
MUG-GNN E7-AM: V7 Graph-Necessity Benchmark
------------------------------------------------
Controlled proof-of-concept benchmark.

Properties:
1. Non-root unsupported mutation origins
2. Multi-parent target
3. Matched graph counterfactuals
4. Per-node identical in/out degrees within pairs
5. Gold derived from true parent-child propagation
6. Missing-edge ambiguity and abstention
7. Corrupted edge stress test
8. Family-level train/val/test isolation

No pretrained model is required.
No original V6 files are modified.
"""

import argparse
import json
import random
import hashlib
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(obj):
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(s.encode()).hexdigest()


def ancestors(target, edges):
    incoming = defaultdict(list)
    for a, b in edges:
        incoming[b].append(a)

    visited = set()
    stack = [target]

    while stack:
        n = stack.pop()
        if n in visited:
            continue
        visited.add(n)
        stack.extend(incoming[n])

    return visited


def degree_signature(nodes, edges):
    indeg = Counter()
    outdeg = Counter()

    for a, b in edges:
        outdeg[a] += 1
        indeg[b] += 1

    return {
        n: (indeg[n], outdeg[n])
        for n in sorted(nodes)
    }


def validate_dag(nodes, edges):
    ids = set(nodes)
    assert len(edges) == len(set(map(tuple, edges)))

    for a, b in edges:
        assert a in ids and b in ids and a != b
        assert nodes[a]["time"] < nodes[b]["time"]

    # Strict time ordering guarantees no directed cycles.
    return True


def derive_gold(nodes, edges, target, fact):
    """
    Controlled semantic support rule:

    U means a fact is present but unsupported.
    S means it is not present as an unsupported fact.

    An unsupported fact is first introduced at v when:
      state(v) == U
      and no parent of v already carries U.

    Return target-relevant first-introduction nodes only.

    Note: This is a symbolic controlled oracle.
    It is not an NLI semantic entailment model.
    """
    assert nodes[target]["states"][fact] == "U"

    incoming = defaultdict(list)
    for a, b in edges:
        incoming[b].append(a)

    relevant = ancestors(target, edges)
    gold = []

    for n in sorted(relevant):
        if nodes[n]["states"][fact] != "U":
            continue

        parents = incoming[n]
        inherited = any(
            nodes[p]["states"][fact] == "U"
            for p in parents
        )

        if not inherited:
            gold.append(n)

    return gold


def make_nodes(family):
    fact = f"unsupported_projection_{family:05d}"
    topic = f"sector_{family:05d}"

    # The two channels deliberately have matched text,
    # timestamps and local node attributes.
    specs = [
        ("sA", 0, "S", f"{topic}: verified historical report."),
        ("sB", 0, "S", f"{topic}: verified historical report."),
        ("mA", 1, "U", f"{topic}: unverified projection introduced."),
        ("mB", 1, "U", f"{topic}: unverified projection introduced."),
        ("rA", 2, "U", f"{topic}: unverified projection repeated."),
        ("rB", 2, "U", f"{topic}: unverified projection repeated."),
        ("T",  3, "U", f"{topic}: unverified projection in final report."),
        ("D",  3, "U", f"{topic}: unverified projection in final report."),
    ]

    nodes = {}
    for n, time, state, text in specs:
        nodes[n] = {
            "node_id": n,
            "time": time,
            "text": text,
            "states": {fact: state},
            "source_type": (
                "original" if n.startswith("s")
                else "derived"
            )
        }

    return fact, nodes


def edges_for(side):
    # Both potential mutation origins have actual parents.
    fixed = [
        ("sA", "mA"),
        ("sB", "mB"),
        ("mA", "rA"),
        ("mB", "rB"),
        # Target has two parents; one contains only
        # supported information about the earlier report.
        ("sA", "T"),
        ("sB", "D"),
    ]

    if side == "A":
        switched = [
            ("rA", "T"),
            ("rB", "D"),
        ]
    elif side == "B":
        switched = [
            ("rA", "D"),
            ("rB", "T"),
        ]
    else:
        raise ValueError(side)

    return sorted(fixed + switched)


def make_case(family, side, condition, seed):
    fact, nodes = make_nodes(family)
    true_edges = edges_for(side)

    assert validate_dag(nodes, true_edges)
    gold = derive_gold(nodes, true_edges, "T", fact)

    # We always compute the label from TRUE provenance.
    assert len(gold) == 1
    assert gold[0] in ("mA", "mB")

    # All valid origins must be non-roots.
    indeg = Counter(b for a, b in true_edges)
    assert all(indeg[n] > 0 for n in gold)

    # True graph has an actual multi-parent target.
    assert indeg["T"] >= 2

    observed = list(true_edges)
    edge_trust = "verified"
    identifiable = True
    compatible = list(gold)

    if condition == "informative":
        pass

    elif condition == "missing":
        # Hide BOTH diagnostic relay-to-sink edges.
        # Both counterfactual worlds now produce
        # precisely the same observed graph.
        observed = [
            e for e in true_edges
            if e[0] not in ("rA", "rB")
        ]
        edge_trust = "incomplete"
        identifiable = False

        possible = set()
        for alternative in ("A", "B"):
            alternative_edges = edges_for(alternative)
            possible.update(
                derive_gold(nodes, alternative_edges, "T", fact)
            )
        compatible = sorted(possible)

    elif condition == "corrupted":
        # Exactly the opposite, internally plausible
        # relay wiring is shown as the observation.
        opposite = "B" if side == "A" else "A"
        observed = edges_for(opposite)

        # This trust flag is an EXPLICIT experimental
        # assumption. The wrong graph cannot be detected
        # from topology alone in these matched pairs.
        edge_trust = "unverified"
        identifiable = False
        compatible = ["mA", "mB"]

    else:
        raise ValueError(condition)

    case = {
        "benchmark_version": "v7_e7am",
        "graph_id": (
            f"v7_{family:05d}_{side}_{condition}"
        ),
        "pair_id": f"pair_{family:05d}",
        "family_id": family,
        "condition": condition,
        "counterfactual_side": side,
        "target": "T",
        "target_fact": fact,
        "claims": nodes,
        "true_edges": [list(x) for x in true_edges],
        "observed_edges": [list(x) for x in observed],
        "gold_target_fact_origins": {fact: gold},
        "compatible_origins": compatible,
        "identifiable_from_observation": identifiable,
        "edge_trust": edge_trust,
        "generation_seed": seed,
        "gold_derivation": "target_ancestor_first_U_transition"
    }

    return case


def make_uninformative(family, seed):
    """
    A distinct setting where target/source text identifies
    the relevant unsupported assertion.

    This is a negative control for graph necessity.
    """
    fact, nodes = make_nodes(family)

    # Only the A channel contains unsupported content.
    for n in ("mB", "rB", "D"):
        nodes[n]["states"][fact] = "S"
        nodes[n]["text"] = (
            f"sector_{family:05d}: independently verified summary."
        )

    nodes["mA"]["text"] += " Unique unsupported estimate ALPHA."
    nodes["T"]["text"] += " Cites estimate ALPHA."

    edges = edges_for("A")
    gold = derive_gold(nodes, edges, "T", fact)
    assert gold == ["mA"]

    return {
        "benchmark_version": "v7_e7am",
        "graph_id": f"v7_{family:05d}_uninformative",
        "pair_id": None,
        "family_id": family,
        "condition": "uninformative",
        "counterfactual_side": None,
        "target": "T",
        "target_fact": fact,
        "claims": nodes,
        "true_edges": [list(x) for x in edges],
        "observed_edges": [list(x) for x in edges],
        "gold_target_fact_origins": {fact: gold},
        "compatible_origins": gold,
        "identifiable_from_observation": True,
        "edge_trust": "verified",
        "generation_seed": seed,
        "gold_derivation": "target_ancestor_first_U_transition"
    }


def assert_case(c):
    nodes = c["claims"]
    fact = c["target_fact"]
    edges = [tuple(x) for x in c["true_edges"]]

    validate_dag(nodes, edges)

    gold = derive_gold(nodes, edges, c["target"], fact)
    recorded = c["gold_target_fact_origins"][fact]

    assert gold == recorded
    assert gold, "Gold origin must be nonempty"

    indeg = Counter(b for a, b in edges)
    assert all(indeg[n] > 0 for n in gold)
    assert indeg[c["target"]] >= 2

    if c["condition"] == "informative":
        assert c["identifiable_from_observation"]
        assert set(map(tuple, c["observed_edges"])) == set(map(tuple, c["true_edges"]))

    if c["condition"] == "missing":
        assert not c["identifiable_from_observation"]
        assert set(gold).issubset(c["compatible_origins"])

    if c["condition"] == "corrupted":
        assert c["edge_trust"] == "unverified"
        assert set(map(tuple, c["observed_edges"])) != set(map(tuple, c["true_edges"]))

    return True


def assert_pairs(cases):
    groups = defaultdict(dict)

    for c in cases:
        if c["condition"] != "informative":
            continue
        groups[c["pair_id"]][c["counterfactual_side"]] = c

    for pid, pair in groups.items():
        assert set(pair) == {"A", "B"}, pid
        a, b = pair["A"], pair["B"]

        # Same exact node content, timing, and fact states.
        assert a["claims"] == b["claims"]
        assert a["target"] == b["target"]
        assert a["target_fact"] == b["target_fact"]

        # Identical node degree, though connectivity differs.
        da = degree_signature(
            a["claims"], a["true_edges"]
        )
        db = degree_signature(
            b["claims"], b["true_edges"]
        )
        assert da == db, pid

        ga = a["gold_target_fact_origins"][a["target_fact"]]
        gb = b["gold_target_fact_origins"][b["target_fact"]]
        assert ga != gb, pid

        assert a["true_edges"] != b["true_edges"]

    return len(groups)


def predicted_from_observed(c):
    nodes = c["claims"]
    fact = c["target_fact"]
    observed = [tuple(x) for x in c["observed_edges"]]

    # A topology-only oracle, using controlled node states.
    # For incomplete/untrusted evidence it must not
    # force a single origin.
    if c["edge_trust"] != "verified":
        return {
            "prediction": None,
            "action": "ABSTAIN",
            "reason": "incomplete_or_unverified_provenance"
        }

    pred = derive_gold(
        nodes, observed, c["target"], fact
    )

    return {
        "prediction": pred,
        "action": "ANSWER",
        "reason": "verified_provenance"
    }


def run_audit(cases):
    rows = []

    for c in cases:
        assert_case(c)
        fact = c["target_fact"]
        gold = c["gold_target_fact_origins"][fact]
        pred = predicted_from_observed(c)

        true_degrees = degree_signature(
            c["claims"], c["true_edges"]
        )

        rows.append({
            "graph_id": c["graph_id"],
            "family_id": c["family_id"],
            "pair_id": c["pair_id"],
            "condition": c["condition"],
            "side": c["counterfactual_side"],
            "gold": "|".join(gold),
            "prediction": (
                "|".join(pred["prediction"])
                if pred["prediction"] is not None else ""
            ),
            "action": pred["action"],
            "correct_if_answered": (
                int(pred["prediction"] == gold)
                if pred["prediction"] is not None else None
            ),
            "n_nodes": len(c["claims"]),
            "n_true_edges": len(c["true_edges"]),
            "n_observed_edges": len(c["observed_edges"]),
            "target_indegree": true_degrees["T"][0],
            "gold_is_nonroot": all(
                true_degrees[n][0] > 0 for n in gold
            ),
            "identifiable": c["identifiable_from_observation"],
            "compatible_count": len(c["compatible_origins"])
        })

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1109)
    ap.add_argument(
        "--out",
        default="results/mug_e7am/data"
    )
    args = ap.parse_args()

    assert args.families >= 10

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    family_ids = list(range(args.families))
    rng.shuffle(family_ids)

    ntrain = int(0.70 * args.families)
    nval = int(0.15 * args.families)

    splits = {
        "train": family_ids[:ntrain],
        "val": family_ids[ntrain:ntrain + nval],
        "test": family_ids[ntrain + nval:]
    }

    all_rows = []

    for split, families in splits.items():
        cases = []

        for family in families:
            # Matched pair for each condition.
            for side in ("A", "B"):
                for condition in (
                    "informative", "missing", "corrupted"
                ):
                    cases.append(
                        make_case(
                            family, side, condition, args.seed
                        )
                    )

            cases.append(
                make_uninformative(family, args.seed)
            )

        for c in cases:
            c["split"] = split

        n_pairs = assert_pairs(cases)
        rows = run_audit(cases)
        all_rows.extend(rows)

        path = out / f"v7_{split}.json"
        path.write_text(
            json.dumps(cases, indent=2, ensure_ascii=False)
        )

        print(
            f"[SPLIT] {split}: "
            f"families={len(families)}, "
            f"cases={len(cases)}, "
            f"informative_pairs={n_pairs}",
            flush=True
        )

    import csv

    report = out.parent / "am_audit.csv"
    with report.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(all_rows[0])
        )
        writer.writeheader()
        writer.writerows(all_rows)

    by_condition = defaultdict(list)
    for r in all_rows:
        by_condition[r["condition"]].append(r)

    print("\n" + "=" * 80)
    print("E7-AM | V7 GRAPH-NECESSITY VALIDATION")
    print("=" * 80)

    for condition, rows in sorted(by_condition.items()):
        answers = [r for r in rows if r["action"] == "ANSWER"]
        abstentions = [r for r in rows if r["action"] == "ABSTAIN"]

        accuracy = (
            sum(r["correct_if_answered"] for r in answers)
            / len(answers) if answers else None
        )

        print(
            f"{condition:15s} "
            f"cases={len(rows):5d} "
            f"answered={len(answers):5d} "
            f"abstained={len(abstentions):5d} "
            f"accuracy_when_answered={accuracy}"
        )

    # Global split isolation checks.
    sets = [set(x) for x in splits.values()]
    assert not (sets[0] & sets[1])
    assert not (sets[0] & sets[2])
    assert not (sets[1] & sets[2])

    assert all(r["gold_is_nonroot"] for r in all_rows)

    # Matched informative pairs are necessarily ambiguous
    # to deterministic text/time-only predictors.
    # Under balanced pair-level evaluation the theoretical
    # best exact accuracy is 0.5 without graph evidence.
    paired_text_only_bound = 0.5

    config = {
        "version": "v7_e7am",
        "seed": args.seed,
        "families": args.families,
        "cases_per_family": 7,
        "text_time_pair_exact_upper_bound":
            paired_text_only_bound,
        "split_family_counts": {
            k: len(v) for k, v in splits.items()
        },
        "symbolic_support_oracle": True,
        "real_world_semantics_validated": False,
        "graph_necessity_beyond_controlled_setting_proven":
            False,
        "dataset_hash": digest([
            (r["graph_id"], r["gold"])
            for r in all_rows
        ])
    }

    (out.parent / "am_config.json").write_text(
        json.dumps(config, indent=2)
    )

    print("\n[CHECK] Family split leakage: PASS")
    print("[CHECK] Non-root mutation: PASS")
    print("[CHECK] Target multi-parent: PASS")
    print("[CHECK] Gold recomputation: PASS")
    print("[CHECK] Matched node attributes: PASS")
    print("[CHECK] Matched in/out degree: PASS")
    print("[CHECK] Different counterfactual gold: PASS")
    print("[CHECK] Missing-edge abstention: PASS")
    print("[CHECK] Corrupted-edge trust handling: PASS")
    print("\n[IMPORTANT] Symbolic proof-of-concept only.")
    print("[IMPORTANT] V7 requires semantic and realism validation.")
    print(f"\n[DONE] {out.parent}", flush=True)


if __name__ == "__main__":
    main()
