import json
import random
from pathlib import Path
from collections import defaultdict, Counter

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
DATA.mkdir(parents=True, exist_ok=True)

RNG = random.Random(20261102)

N_GRAPHS = 500
MISSING_RATE = 0.30

BASE_FACTS = {
    "b_revenue": "Revenue may increase next year.",
    "b_demand": "Demand may strengthen next year.",
    "b_sales": "Sales may improve next year.",
    "b_production": "Production may increase next year.",
}

UNSUPPORTED_FACTS = {
    "u_revenue": "Revenue will definitely increase next year.",
    "u_demand": "Demand will definitely strengthen next year.",
    "u_sales": "Sales will definitely improve next year.",
    "u_production": "Production will definitely increase next year.",
    "u_causal": "Marketing spending caused the sales increase.",
    "u_numeric": "Revenue growth will exceed 40 percent.",
}

ALL_TEXT = {**BASE_FACTS, **UNSUPPORTED_FACTS}


def ordered(values):
    return sorted(set(values))


def generate_graph(index):
    n = RNG.randint(12, 20)
    nodes = [f"v{i}" for i in range(n)]

    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)

    # Two independent initial sources.
    for i in range(2, n):
        max_k = min(3, i)
        choices = list(range(1, max_k + 1))
        weights = [0.30, 0.50, 0.20][:max_k]

        k = RNG.choices(
            choices, weights=weights, k=1
        )[0]

        parents = RNG.sample(nodes[:i], k)

        for p in parents:
            graph.add_edge(p, nodes[i])

    assert nx.is_directed_acyclic_graph(graph)

    states = {}
    lineages = {}
    claims = []

    for i, node in enumerate(nodes):
        parents = sorted(graph.predecessors(node))

        if not parents:
            facts = set(BASE_FACTS)
            origins = {}
            introduced = set()
            inherited = set()

        else:
            parent_union = set()

            for p in parents:
                parent_union.update(states[p])

            # The child selects which parent facts
            # to retain; not all events propagate.
            facts = {
                fact for fact in parent_union
                if RNG.random() < 0.80
            }

            # Keep at least one supported statement
            # when any parent evidence exists.
            if not facts and parent_union:
                facts.add(RNG.choice(sorted(parent_union)))

            inherited = facts & parent_union
            introduced = set()
            origins = {}

            # Provenance for a retained fact follows
            # only parents actually carrying that fact.
            for fact in inherited:
                carriers = [
                    p for p in parents
                    if fact in states[p]
                ]

                if fact.startswith("u_"):
                    origins[fact] = set()

                    for p in carriers:
                        origins[fact].update(
                            lineages[p][fact]
                        )

            # A new unsupported assertion may be
            # introduced independently in multiple
            # unrelated branches.
            if RNG.random() < 0.38:
                possible = [
                    f for f in UNSUPPORTED_FACTS
                    if f not in parent_union
                ]

                if possible:
                    new_fact = RNG.choice(possible)

                    facts.add(new_fact)
                    introduced.add(new_fact)
                    origins[new_fact] = {node}

        states[node] = facts
        lineages[node] = origins

        text = " ".join(
            ALL_TEXT[f] for f in sorted(facts)
        )

        if not text:
            text = "No substantive claim is made."

        claims.append({
            "id": node,
            "time": i + 1,
            "text": text,

            # GOLD ANNOTATIONS:
            # Never feed these to the learned model.
            "facts": ordered(facts),
            "true_parents": parents,
            "supported_inherited": ordered(inherited),
            "introduced_unsupported": ordered(introduced),
            "unsupported_lineage": {
                f: ordered(origins[f])
                for f in origins
            },
        })

    target = nodes[-1]

    target_lineage = lineages[target]

    # A fact may have multiple independent origins.
    gold = {
        fact: ordered(origins)
        for fact, origins in sorted(
            target_lineage.items()
        )
    }

    true_edges = sorted(
        [list(edge) for edge in graph.edges()]
    )

    observed_edges = [
        edge for edge in true_edges
        if RNG.random() >= MISSING_RATE
    ]

    return {
        "graph_id": f"v5_graph_{index:05d}",
        "target": target,
        "claims": claims,
        "true_edges": true_edges,
        "observed_edges": observed_edges,
        "gold_target_fact_origins": gold,
        "benchmark_version": "v5_atomic_provenance",
    }


def validate(item):
    claims = {
        c["id"]: c for c in item["claims"]
    }

    graph = nx.DiGraph()
    graph.add_nodes_from(claims)
    graph.add_edges_from(item["true_edges"])

    assert nx.is_directed_acyclic_graph(graph)

    # Verify gold provenance from the actual
    # parent-to-child fact transmission.
    expected_lineages = {}

    for node in nx.topological_sort(graph):
        c = claims[node]
        parents = list(graph.predecessors(node))
        facts = set(c["facts"])

        parent_union = set()

        for p in parents:
            parent_union.update(
                claims[p]["facts"]
            )

        if not parents:
            assert facts == set(BASE_FACTS)
            assert not c["introduced_unsupported"]
            expected_lineages[node] = {}
            continue

        inherited = facts & parent_union

        introduced = (
            facts - parent_union
        ) & set(UNSUPPORTED_FACTS)

        assert set(c["supported_inherited"]) == inherited
        assert set(c["introduced_unsupported"]) == introduced

        assert not (
            facts - parent_union - set(UNSUPPORTED_FACTS)
        )

        lineage = {}

        for fact in facts & set(UNSUPPORTED_FACTS):
            if fact in introduced:
                lineage[fact] = {node}
            else:
                origin_set = set()

                for p in parents:
                    if fact in claims[p]["facts"]:
                        origin_set.update(
                            expected_lineages[p][fact]
                        )

                lineage[fact] = origin_set

        actual = {
            f: set(v)
            for f, v in c["unsupported_lineage"].items()
        }

        assert lineage == actual
        expected_lineages[node] = lineage

        # The text must reflect exactly
        # the declared atomic facts.
        expected_text = " ".join(
            ALL_TEXT[f] for f in sorted(facts)
        )

        assert c["text"] == (
            expected_text
            or "No substantive claim is made."
        )

    target = item["target"]

    assert {
        f: set(origins)
        for f, origins in item[
            "gold_target_fact_origins"
        ].items()
    } == expected_lineages[target]

    return True


def earliest_carrier_prediction(item):
    """
    Shortcut baseline, explicitly using
    privileged facts. Diagnostic only.
    """
    claims = item["claims"]
    gold_facts = item["gold_target_fact_origins"]

    pred = {}

    for fact in gold_facts:
        carriers = [
            c for c in claims
            if fact in c["facts"]
        ]

        if carriers:
            first_time = min(
                c["time"] for c in carriers
            )

            pred[fact] = {
                c["id"] for c in carriers
                if c["time"] == first_time
            }

    return pred


def evaluate_shortcut(graphs):
    exact = 0
    total = 0
    graphs_with_errors = 0

    for item in graphs:
        pred = earliest_carrier_prediction(item)

        graph_correct = True

        for fact, origins in item[
            "gold_target_fact_origins"
        ].items():
            gold_set = set(origins)
            pred_set = pred.get(fact, set())

            correct = pred_set == gold_set
            exact += int(correct)
            total += 1

            if not correct:
                graph_correct = False

        if not graph_correct:
            graphs_with_errors += 1

    return {
        "event_exact": (
            exact / total if total else None
        ),
        "total": total,
        "incorrect_graphs": graphs_with_errors,
    }


def main():
    graphs = [
        generate_graph(i)
        for i in range(N_GRAPHS)
    ]

    for item in graphs:
        validate(item)

    RNG.shuffle(graphs)

    splits = {
        "train": graphs[:350],
        "val": graphs[350:425],
        "test": graphs[425:],
    }

    for split, items in splits.items():
        path = DATA / f"benchmark_v5_{split}.json"

        path.write_text(
            json.dumps(
                items,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        print(
            f"[{split.upper()}] "
            f"Validated: {len(items)}"
        )

    multi_parent = 0
    independent_origin = 0
    multi_origin_targets = 0
    mutations = 0
    omitted_unsupported = 0

    for item in graphs:
        claims = item["claims"]

        for c in claims:
            multi_parent += (
                len(c["true_parents"]) >= 2
            )
            mutations += len(
                c["introduced_unsupported"]
            )

            if c["true_parents"]:
                for parent in c["true_parents"]:
                    p = next(
                        x for x in claims
                        if x["id"] == parent
                    )

                    if set(
                        p["facts"]
                    ) & set(UNSUPPORTED_FACTS) - set(
                        c["facts"]
                    ):
                        omitted_unsupported += 1
                        break

        fact_origins = defaultdict(set)

        for c in claims:
            for f in c[
                "introduced_unsupported"
            ]:
                fact_origins[f].add(c["id"])

        independent_origin += sum(
            len(origins) > 1
            for origins in fact_origins.values()
        )

        multi_origin_targets += sum(
            len(origins) > 1
            for origins in item[
                "gold_target_fact_origins"
            ].values()
        )

    print("\n========== V5 DATASET SUMMARY ==========")
    print("Graphs:", len(graphs))
    print("Multi-parent claims:", multi_parent)
    print("Unsupported introductions:", mutations)
    print(
        "Independently reintroduced fact types:",
        independent_origin
    )
    print(
        "Target facts with multiple origins:",
        multi_origin_targets
    )
    print(
        "Parent-child links with omitted "
        "unsupported content:",
        omitted_unsupported
    )

    test_shortcut = evaluate_shortcut(
        splits["test"]
    )

    print("\n========== V5 SHORTCUT AUDIT ==========")
    print(
        "Test target-fact instances:",
        test_shortcut["total"]
    )
    print(
        "Earliest-carrier exact:",
        test_shortcut["event_exact"]
    )
    print(
        "Graphs with shortcut errors:",
        test_shortcut["incorrect_graphs"]
    )

    print("\n[PASS] Provenance validation")
    print("[SAVED] benchmark_v5_train/val/test.json")


if __name__ == "__main__":
    main()
