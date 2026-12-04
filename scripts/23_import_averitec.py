import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/external/AVeriTeC/data"
OUT = ROOT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)


def read_records(path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            return [
                json.loads(line)
                for line in f if line.strip()
            ]

    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ("data", "claims", "records"):
            if isinstance(data.get(key), list):
                return data[key]

    return []


def convert(record, index, split):
    claim = record.get("claim", "")
    if not isinstance(claim, str) or not claim.strip():
        return None

    nodes = [{
        "id": "claim",
        "type": "claim",
        "text": claim,
        "date": record.get("claim_date")
    }]

    evidence_links = []
    evidence_metadata = []

    for qi, question in enumerate(
        record.get("questions") or []
    ):
        if not isinstance(question, dict):
            continue

        for ai, answer in enumerate(
            question.get("answers") or []
        ):
            if not isinstance(answer, dict):
                continue

            text = answer.get("answer") or ""
            if not isinstance(text, str) or not text.strip():
                continue

            eid = f"e_{qi}_{ai}"

            nodes.append({
                "id": eid,
                "type": "evidence_answer",
                "text": text,
                "question": question.get("question", ""),
                "source_url": answer.get("source_url"),
                "source_medium": answer.get("source_medium")
            })

            evidence_links.append([eid, "claim"])

            evidence_metadata.append({
                "evidence_id": eid,
                "question": question.get("question", ""),
                "answer": text,
                "source_url": answer.get("source_url")
            })

    return {
        "graph_id": f"averitec_{split}_{index:06d}",
        "dataset": "AVeriTeC",
        "claim": claim,
        "label": record.get("label"),
        "justification": record.get("justification"),
        "claim_date": record.get("claim_date"),
        "original_claim_url": record.get("original_claim_url"),
        "nodes": nodes,
        "evidence_links": evidence_links,
        "evidence": evidence_metadata,

        # Not historical parent edges.
        "true_provenance_edges": None,
        "first_mutation_ground_truth": None
    }


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Dataset directory missing: {SOURCE}"
        )

    files = sorted(
        p for p in SOURCE.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".json", ".jsonl"}
        and p.stem.lower() in {
            "train", "dev", "validation"
        }
    )

    print("========== FOUND DATASETS ==========")

    for p in files:
        print(p.relative_to(SOURCE))

    if not files:
        raise RuntimeError(
            "Could not find train/dev JSON. "
            "Inspect the repository's data folder."
        )

    for path in files:
        split = path.stem
        raw = read_records(path)

        graphs = []

        for i, record in enumerate(raw):
            if not isinstance(record, dict):
                continue

            graph = convert(record, i, split)

            if graph is not None:
                graphs.append(graph)

        destination = (
            OUT / f"averitec_evidence_{split}.json"
        )

        destination.write_text(
            json.dumps(
                graphs, ensure_ascii=False, indent=2
            ),
            encoding="utf-8"
        )

        labels = Counter(
            str(g["label"]) for g in graphs
        )

        edge_count = sum(
            len(g["evidence_links"])
            for g in graphs
        )

        multi_evidence = sum(
            len(g["evidence_links"]) >= 2
            for g in graphs
        )

        print(f"\n========== {split.upper()} ==========")
        print("Claims:", len(graphs))
        print("Evidence links:", edge_count)
        print("Multi-evidence claims:", multi_evidence)
        print("Labels:", dict(labels))
        print("[SAVED]", destination)

        if graphs:
            example = graphs[0]
            print("\nExample claim:")
            print(example["claim"][:400])
            print("\nEvidence examples:")
            for evidence in example["evidence"][:2]:
                print("-", evidence["answer"][:250])


if __name__ == "__main__":
    main()
