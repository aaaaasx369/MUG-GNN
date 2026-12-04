#!/usr/bin/env python3
"""
E7-AO V7.1
Controlled Graph-Necessity Benchmark and Baselines.

Features:
- Hidden semantic labels
- Arithmetic multi-parent support
- Non-root mutation
- Matched counterfactual graphs
- Variable chain length, numeric claims, node IDs, distractors
- Identical degrees within matched pairs
- Missing and corrupted provenance
- Independent edge receipts
- Possible-world inference and abstention
- Family-disjoint train/val/test
"""

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


def H(*x):
    return hashlib.sha256(
        "|".join(map(str, x)).encode()
    ).hexdigest()[:16]


def parse(s):
    """Extract a structured claim from visible text."""
    p = re.search(
        r'\b(units|price|revenue)\s*[:=]\s*(\d+)\b',
        s.lower()
    )
    if not p:
        return (None, None)

    return (p.group(1), int(p.group(2)))


def ancestors(target, edges):
    inc = defaultdict(set)
    for a, b in edges:
        inc[b].add(a)

    seen = set()
    stack = [target]

    while stack:
        x = stack.pop()
        if x in seen:
            continue

        seen.add(x)
        stack.extend(inc[x])

    return seen


def degrees(nodes, edges):
    inc = Counter(b for a, b in edges)
    out = Counter(a for a, b in edges)

    return {
        n: (inc[n], out[n])
        for n in nodes
    }


def sem(nodes, edges):
    """
    Symbolic semantic verification.

    Revenue is supported if:
    1. Two parents jointly provide units and price
       whose product equals the claimed revenue, or
    2. A supported parent provides the same revenue.

    Copying an unsupported revenue remains unsupported.

    This is a controlled semantic rule, not a pretrained NLI.
    """
    inc = defaultdict(list)

    for a, b in edges:
        inc[b].append(a)

    z = {
        n: parse(v["text"])
        for n, v in nodes.items()
    }

    flag = {}

    ordered = sorted(
        nodes.items(),
        key=lambda x: (x[1]["time"], x[0])
    )

    for n, v in ordered:
        kind, num = z[n]

        if kind != "revenue":
            flag[n] = False
            continue

        parent_units = {
            z[p][1] for p in inc[n]
            if z[p][0] == "units"
        }

        parent_prices = {
            z[p][1] for p in inc[n]
            if z[p][0] == "price"
        }

        joint = any(
            u * p == num
            for u in parent_units
            for p in parent_prices
        )

        supported_copy = any(
            z[p] == ("revenue", num)
            and not flag[p]
            for p in inc[n]
        )

        unsupported_copy = any(
            z[p] == ("revenue", num)
            and flag[p]
            for p in inc[n]
        )

        flag[n] = (
            unsupported_copy
            or not (joint or supported_copy)
        )

    return flag, z


def origin(nodes, edges, target):
    """Derive first unsupported introductions relevant to target."""
    flags, z = sem(nodes, edges)

    inc = defaultdict(list)
    for a, b in edges:
        inc[b].append(a)

    relevant = ancestors(target, edges)

    if not flags[target]:
        return []

    origins = []

    for n in sorted(relevant):
        if not flags[n]:
            continue

        inherited = any(
            flags[p] and z[p] == z[n]
            for p in inc[n]
        )

        if not inherited:
            origins.append(n)

    return origins


def make_family(fid, seed):
    rng = random.Random(int(H(fid, seed), 16))

    chain_length = rng.randint(1, 4)
    n_distractors = rng.randint(0, 5)

    units = rng.randint(4, 30)
    price = rng.randint(5, 40)

    correct = units * price
    wrong = correct + rng.choice([-1, 1]) * rng.randint(2, 15)

    if wrong <= 0:
        wrong = correct + 7

    roles = {}

    def add(key, time, text):
        roles[key] = {
            "time": time,
            "text": text
        }

    add("u", 0, f"Units: {units}. Verified ledger entry.")
    add("p", 0, f"Price: {price}. Verified contract entry.")

    add(
        "merge", 1,
        f"Revenue: {correct}. Computed from ledger and contract."
    )

    for side in ("A", "B"):
        add(
            "m" + side, 2,
            f"Revenue: {wrong}. Revised projection circulated."
        )

        for j in range(chain_length):
            add(
                f"{side}{j}", 3 + j,
                f"Revenue: {wrong}. Forwarded report."
            )

    add("ctxT", 0, "Context: independent source for report T.")
    add("ctxD", 0, "Context: independent source for report D.")

    add(
        "T", 3 + chain_length,
        f"Revenue: {wrong}. Final consolidated report."
    )
    add(
        "D", 3 + chain_length,
        f"Revenue: {wrong}. Final consolidated report."
    )

    for i in range(n_distractors):
        add(f"x{i}a", 0, f"Context: unrelated note {i}.")
        add(f"x{i}b", 1, f"Context: unrelated follow-up {i}.")

    # Randomize node identifiers.
    keys = list(roles)
    ids = [f"v{i:03d}" for i in range(len(keys))]
    rng.shuffle(ids)

    rename = dict(zip(keys, ids))
    nodes = {
        rename[k]: v
        for k, v in roles.items()
    }

    common = [
        ("u", "merge"),
        ("p", "merge"),
        ("merge", "mA"),
        ("merge", "mB"),
        ("ctxT", "T"),
        ("ctxD", "D")
    ]

    for side in ("A", "B"):
        prev = "m" + side

        for j in range(chain_length):
            nxt = f"{side}{j}"
            common.append((prev, nxt))
            prev = nxt

    for i in range(n_distractors):
        common.append((f"x{i}a", f"x{i}b"))

    ra = f"A{chain_length-1}"
    rb = f"B{chain_length-1}"

    endings = {
        "A": [
            (ra, "T"),
            (rb, "D")
        ],
        "B": [
            (ra, "D"),
            (rb, "T")
        ]
    }

    common = [
        (rename[a], rename[b])
        for a, b in common
    ]

    worlds = {
        side: sorted(
            common + [
                (rename[a], rename[b])
                for a, b in endings[side]
            ]
        )
        for side in ("A", "B")
    }

    # Counterfactual pairing checks.
    assert degrees(nodes, worlds["A"]) == degrees(nodes, worlds["B"])

    assert all(
        nodes[a]["time"] < nodes[b]["time"]
        for E in worlds.values()
        for a, b in E
    )

    assert origin(
        nodes, worlds["A"], rename["T"]
    ) == [rename["mA"]]

    assert origin(
        nodes, worlds["B"], rename["T"]
    ) == [rename["mB"]]

    # Joint support must require both parents.
    assert not sem(nodes, worlds["A"])[0][rename["merge"]]

    without_price = [
        e for e in worlds["A"]
        if e != (rename["p"], rename["merge"])
    ]

    assert sem(
        nodes, without_price
    )[0][rename["merge"]]

    return (
        nodes, rename, worlds, common, correct, wrong
    )


def make_cases(fid, seed, split):
    nodes, nm, worlds, common, correct, wrong = make_family(
        fid, seed
    )

    records = []

    for condition in (
        "informative",
        "missing",
        "corrupted"
    ):
        for side in ("A", "B"):

            if condition == "informative":
                observed = worlds[side]
            elif condition == "missing":
                observed = common
            else:
                opposite = "B" if side == "A" else "A"
                observed = worlds[opposite]

            # Independent receipts provide actual evidence
            # about propagation, not a gold-origin label.
            receipts = (
                [e for e in worlds[side] if e not in common]
                if condition == "informative"
                else []
            )

            x = {
                "case_id": H(seed, fid, condition, side),
                "family": fid,
                "nodes": nodes,
                "target": nm["T"],
                "observed_edges": observed,
                "possible_edge_sets": [
                    worlds["A"], worlds["B"]
                ],
                "independent_receipts": receipts
            }

            gold = origin(
                nodes, worlds[side], nm["T"]
            )

            y = {
                "case_id": x["case_id"],
                "family": fid,
                "split": split,
                "condition": condition,
                "side": side,
                "gold": gold,
                "true_edges": worlds[side]
            }

            records.append((x, y))

    # Graph-uninformative negative control.
    # Only branch A contains the unsupported value.
    n2 = json.loads(json.dumps(nodes))

    branch_b = [
        nm["mB"],
        *[
            nm[f"B{j}"]
            for j in range(
                len([
                    k for k in nm
                    if re.fullmatch(r"B\d+", k)
                ])
            )
        ],
        nm["D"]
    ]

    for key in branch_b:
        n2[key]["text"] = (
            f"Revenue: {correct}. "
            "Supported ledger-derived report."
        )

    x = {
        "case_id": H(seed, fid, "uninformative"),
        "family": fid,
        "nodes": n2,
        "target": nm["T"],
        "observed_edges": worlds["A"],
        "possible_edge_sets": [worlds["A"]],
        "independent_receipts": []
    }

    y = {
        "case_id": x["case_id"],
        "family": fid,
        "split": split,
        "condition": "uninformative",
        "side": "A",
        "gold": origin(
            n2, worlds["A"], nm["T"]
        ),
        "true_edges": worlds["A"]
    }

    assert y["gold"] == [nm["mA"]]
    records.append((x, y))

    return records


def compatible_worlds(x):
    """
    Possible-world inference.

    Independent receipts constrain plausible graphs.
    Observation-only edges may be incorrect.

    No gold or true_edges are accessed.
    """
    receipts = {
        tuple(e)
        for e in x["independent_receipts"]
    }

    return [
        E for E in x["possible_edge_sets"]
        if receipts.issubset(set(map(tuple, E)))
    ]


def model(x, method):
    nodes = x["nodes"]
    target = x["target"]

    if method == "text_time":
        flags, z = sem(
            nodes, x["observed_edges"]
        )

        value = z[target]

        pool = [
            n for n in nodes
            if n != target
            and nodes[n]["time"] < nodes[target]["time"]
            and z[n] == value
        ]

        if not pool:
            return []

        return [
            min(
                pool,
                key=lambda n: (
                    nodes[n]["time"], n
                )
            )
        ]

    if method == "degree_only":
        flags, z = sem(
            nodes, x["observed_edges"]
        )

        value = z[target]
        d = degrees(
            nodes, x["observed_edges"]
        )

        pool = [
            n for n in nodes
            if n != target
            and nodes[n]["time"] < nodes[target]["time"]
            and z[n] == value
        ]

        if not pool:
            return []

        return [
            min(
                pool,
                key=lambda n: (
                    -d[n][1],
                    d[n][0],
                    nodes[n]["time"],
                    n
                )
            )
        ]

    if method == "naive_graph":
        return origin(
            nodes,
            x["observed_edges"],
            target
        )

    if method == "possible_worlds":
        worlds = compatible_worlds(x)

        answers = {
            tuple(origin(nodes, E, target))
            for E in worlds
        }

        # Answer only if all possible worlds agree.
        if len(answers) == 1:
            return list(next(iter(answers)))

        return []

    raise ValueError(method)


def validate_pair(pair):
    a, b = pair

    for key in (
        "nodes",
        "target",
        "possible_edge_sets"
    ):
        assert a[key] == b[key]

    assert degrees(
        a["nodes"], a["observed_edges"]
    ) == degrees(
        b["nodes"], b["observed_edges"]
    )


def create(out, families, seed):
    rng = random.Random(seed)

    ids = list(range(families))
    rng.shuffle(ids)

    ntrain = int(0.70 * families)
    nval = int(0.15 * families)

    splits = {
        "train": ids[:ntrain],
        "val": ids[ntrain:ntrain+nval],
        "test": ids[ntrain+nval:]
    }

    for split, family_ids in splits.items():
        inputs = []
        labels = []

        for fid in family_ids:
            records = make_cases(
                fid, seed, split
            )

            informative = [
                x for x, y in records
                if y["condition"] == "informative"
            ]

            validate_pair(informative)

            inputs.extend(
                x for x, y in records
            )
            labels.extend(
                y for x, y in records
            )

        (out / f"v71_{split}_inputs.json").write_text(
            json.dumps(inputs, indent=2)
        )

        (out / f"v71_{split}_labels.json").write_text(
            json.dumps(labels, indent=2)
        )

        print(
            f"[DATA] {split}: "
            f"{len(family_ids)} families, "
            f"{len(inputs)} cases",
            flush=True
        )


def evaluate(out):
    rows = []

    methods = [
        "text_time",
        "degree_only",
        "naive_graph",
        "possible_worlds"
    ]

    for split in ("train", "val", "test"):
        inputs = json.loads(
            (out / f"v71_{split}_inputs.json").read_text()
        )

        labels = {
            y["case_id"]: y
            for y in json.loads(
                (out / f"v71_{split}_labels.json").read_text()
            )
        }

        for x in inputs:
            y = labels[x["case_id"]]
            gold = y["gold"]

            for name in methods:
                pred = model(x, name)

                rows.append({
                    "split": split,
                    "condition": y["condition"],
                    "side": y["side"],
                    "family": y["family"],
                    "method": name,
                    "case_id": x["case_id"],
                    "gold": "|".join(gold),
                    "prediction": "|".join(pred),
                    "answered": int(bool(pred)),
                    "exact": int(pred == gold)
                })

    csv_path = out.parent / "ao_predictions.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n========== TEST SUMMARY ==========")

    for condition in (
        "informative",
        "uninformative",
        "missing",
        "corrupted"
    ):
        for name in methods:
            group = [
                r for r in rows
                if r["split"] == "test"
                and r["condition"] == condition
                and r["method"] == name
            ]

            n = len(group)
            coverage = sum(
                z["answered"] for z in group
            ) / n

            accuracy = sum(
                z["exact"] for z in group
            ) / n

            print(
                f"{condition:14} {name:16} "
                f"n={n:3} "
                f"coverage={coverage:.3f} "
                f"exact={accuracy:.3f}"
            )

    print("\n========== TEST INFORMATIVE PAIRS ==========")

    for name in methods:
        groups = defaultdict(dict)

        for r in rows:
            if (
                r["split"] == "test"
                and r["condition"] == "informative"
                and r["method"] == name
            ):
                groups[r["family"]][r["side"]] = r["exact"]

        both = sum(
            v["A"] and v["B"]
            for v in groups.values()
        )

        print(
            f"{name:16} "
            f"both_correct={both}/{len(groups)}"
        )

    print("\n[DONE] E7-AO", flush=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--families",
        type=int,
        default=300
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1109
    )

    parser.add_argument(
        "--out",
        default="results/mug_e7ao/data"
    )

    args = parser.parse_args()

    assert args.families >= 20

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    create(out, args.families, args.seed)
    evaluate(out)


if __name__ == "__main__":
    main()
