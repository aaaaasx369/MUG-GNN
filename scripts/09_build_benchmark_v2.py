import json
import random
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

RNG = random.Random(42)
N_GRAPHS = 100
MISSING_RATE = 0.30

EVENT_TYPES = [
    ("NUMERIC", "An unsupported numerical forecast is introduced."),
    ("MODALITY", "A tentative prediction becomes a definite claim."),
    ("CAUSAL", "An unsupported causal relationship is asserted."),
]


def build_graph(index):
    n = RNG.randint(8, 14)
    nodes = [f"v{i}" for i in range(n)]

    G = nx.DiGraph()
    G.add_nodes_from(nodes)

    # Construct a chronological multi-parent DAG.
    for i in range(2, n):
        max_k = min(3, i)
        weights = [0.40, 0.45, 0.15][:max_k]
        population = list(range(1, max_k + 1))

        k = RNG.choices(
            population,
            weights=weights,
            k=1
        )[0]

        for parent in RNG.sample(nodes[:i], k):
            G.add_edge(parent, nodes[i])

    assert nx.is_directed_acyclic_graph(G)

    events = {}
    active = {}
    claims = []

    for i, node in enumerate(nodes):
        parents = sorted(G.predecessors(node))

        # The child inherits all active mutation events
        # from its true parents.
        inherited = set()

        for parent in parents:
            inherited.update(active[parent])

        introduced = set()

        # Only non-root claims can introduce
        # new transmission mutations.
        if parents and RNG.random() < 0.30:
            event_id = f"event_{index:04d}_{i:02d}"

            kind, description = RNG.choice(EVENT_TYPES)

            events[event_id] = {
                "event_id": event_id,
                "origin": node,
                "type": kind,
                "description": description
            }

            introduced.add(event_id)

        # Important: inherited events are not counted
        # again as new mutation events.
        active[node] = inherited | introduced

        # The current text is a schematic placeholder.
        # Event annotations remain separate from the text.
        text = (
            "The company may experience revenue growth."
        )

        claims.append({
            "id": node,
            "text": text,
            "time": i + 1,
            "true_parents": parents,
            "introduced_events": sorted(introduced),
            "inherited_events": sorted(inherited),
            "active_events": sorted(active[node]),
            "local_mutation": int(bool(introduced)),
            "inherited_unsupported": int(bool(inherited))
        })

    target = nodes[-1]

    # Only events actually transmitted to the
    # target are attribution targets.
    target_events = sorted(active[target])

    first_mutation_gt = {
        event_id: events[event_id]["origin"]
        for event_id in target_events
    }

    true_edges = [
        [u, v] for u, v in G.edges()
    ]

    observed_edges = [
        [u, v]
        for u, v in true_edges
        if RNG.random() >= MISSING_RATE
    ]

    return {
        "graph_id": f"graph_{index:04d}",
        "target": target,
        "claims": claims,
        "events": events,
        "true_edges": true_edges,
        "observed_edges": observed_edges,
        "target_events": target_events,
        "first_mutation_ground_truth": first_mutation_gt
    }


def validate(item):
    claims = {
        c["id"]: c for c in item["claims"]
    }

    G = nx.DiGraph()
    G.add_nodes_from(claims)
    G.add_edges_from(item["true_edges"])

    assert nx.is_directed_acyclic_graph(G)

    # Check each claim's actual inherited state.
    for node in nx.topological_sort(G):
        c = claims[node]
        parents = list(G.predecessors(node))

        expected = set()

        for parent in parents:
            expected.update(
                claims[parent]["active_events"]
            )

        introduced = set(c["introduced_events"])
        inherited = set(c["inherited_events"])
        active = set(c["active_events"])

        assert inherited == expected
        assert introduced.isdisjoint(inherited)
        assert active == inherited | introduced

    # Verify target events and origins.
    target = item["target"]
    target_events = set(
        claims[target]["active_events"]
    )

    assert target_events == set(item["target_events"])

    ancestors = nx.ancestors(G, target) | {target}

    for event_id in target_events:
        origin = item["events"][event_id]["origin"]

        assert origin in ancestors
        assert event_id in claims[origin][
            "introduced_events"
        ]

        assert (
            item["first_mutation_ground_truth"][event_id]
            == origin
        )

    return True


def main():
    dataset = [
        build_graph(i) for i in range(N_GRAPHS)
    ]

    for item in dataset:
        validate(item)

    RNG.shuffle(dataset)

    splits = {
        "train": dataset[:70],
        "val": dataset[70:85],
        "test": dataset[85:]
    }

    for name, items in splits.items():
        path = OUT / f"benchmark_v2_{name}.json"

        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                items,
                f,
                indent=2,
                ensure_ascii=False
            )

        print(f"[{name.upper()}] validated={len(items)}")

    print("\n========== BENCHMARK V2 ==========")
    print("Graphs:", len(dataset))
    print(
        "Events reaching targets:",
        sum(len(x["target_events"]) for x in dataset)
    )
    print(
        "Graphs with target mutations:",
        sum(bool(x["target_events"]) for x in dataset)
    )
    print(
        "Multi-parent nodes:",
        sum(
            sum(
                len(c["true_parents"]) > 1
                for c in x["claims"]
            )
            for x in dataset
        )
    )
    print("Event propagation validation: PASS")
    print("==================================")


if __name__ == "__main__":
    main()
