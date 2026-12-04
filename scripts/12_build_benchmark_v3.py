import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

SPLITS = ["train", "val", "test"]

BASE = {
    "NUMERIC": (
        "Unit {i} expects approximately 10 percent "
        "revenue growth."
    ),
    "MODALITY": (
        "Unit {i} may expand its operations next year."
    ),
    "CAUSAL": (
        "Unit {i} reports that marketing spending "
        "and sales increased during the same period."
    ),
}

MUTATED = {
    "NUMERIC": (
        "Unit {i} expects approximately 20 percent "
        "revenue growth."
    ),
    "MODALITY": (
        "Unit {i} guarantees that it will expand "
        "its operations next year."
    ),
    "CAUSAL": (
        "Unit {i} reports that increased marketing "
        "spending caused its sales growth."
    ),
}


def slot_number(event_id):
    # event_0031_02 -> Unit 2
    return int(event_id.rsplit("_", 1)[-1])


def build_text(event_catalog, active_ids):
    active = set(active_ids)
    sentences = []

    for eid, event in sorted(
        event_catalog.items(),
        key=lambda x: slot_number(x[0])
    ):
        kind = event["type"]
        unit = slot_number(eid)

        template = (
            MUTATED[kind] if eid in active
            else BASE[kind]
        )

        sentences.append(template.format(i=unit))

    # All nodes retain a common contextual statement.
    sentences.insert(
        0,
        "The following statements summarize "
        "the company's operating outlook."
    )

    return " ".join(sentences)


def validate_graph(item):
    catalog = item["events"]
    claims = {c["id"]: c for c in item["claims"]}

    all_ids = set(catalog)

    for node, claim in claims.items():
        active = set(claim["active_events"])
        introduced = set(claim["introduced_events"])
        inherited = set(claim["inherited_events"])

        assert active <= all_ids
        assert introduced | inherited == active

        expected_text = build_text(catalog, active)

        assert claim["text"] == expected_text

        # For each event, the corresponding clause
        # must match the gold active state.
        for eid, event in catalog.items():
            kind = event["type"]
            unit = slot_number(eid)

            baseline = BASE[kind].format(i=unit)
            changed = MUTATED[kind].format(i=unit)

            assert (changed in claim["text"]) == (eid in active)
            assert (baseline in claim["text"]) == (eid not in active)

    return True


def main():
    all_graphs = []
    text_lengths = []

    for split in SPLITS:
        source = DATA / f"benchmark_v2_{split}.json"
        destination = DATA / f"benchmark_v3_{split}.json"

        if not source.exists():
            raise FileNotFoundError(source)

        with open(source, encoding="utf-8") as f:
            graphs = json.load(f)

        for item in graphs:
            for claim in item["claims"]:
                claim["text"] = build_text(
                    item["events"],
                    claim["active_events"]
                )
                text_lengths.append(len(claim["text"].split()))

            item["benchmark_version"] = "v3_semantic_controlled"
            validate_graph(item)

        with open(destination, "w", encoding="utf-8") as f:
            json.dump(
                graphs,
                f,
                ensure_ascii=False,
                indent=2
            )

        print(f"[{split.upper()}] validated={len(graphs)}")
        print(f"[SAVED] {destination}")

        all_graphs.extend(graphs)

    print("\n========== BENCHMARK V3 ==========")
    print("Graphs:", len(all_graphs))
    print(
        "Target events:",
        sum(len(x["target_events"]) for x in all_graphs)
    )
    print(
        "Average words per claim:",
        round(sum(text_lengths) / len(text_lengths), 1)
    )
    print("Semantic-state consistency: PASS")

    example = next(
        item for item in all_graphs
        if item["target_events"]
    )

    print("\n========== EXAMPLE ==========")
    print("Graph:", example["graph_id"])
    print("Target:", example["target"])
    print("Target events:", example["target_events"])

    for claim in example["claims"][:3]:
        print("\nCLAIM:", claim["id"])
        print("Active events:", claim["active_events"])
        print("Text:", claim["text"])

    print("================================")


if __name__ == "__main__":
    main()
