import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
TROVE = ROOT / "data/external/TROVE"

PARTS = [
    "Part1_origin_data",
    "Part2_human_annotated",
    "Part3_annotated_result",
    "Part4_evaluation_data",
]


def load_preview(path):
    suffix = path.suffix.lower()

    if suffix == ".json":
        with path.open(encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            return len(data), data[0] if data else None

        if isinstance(data, dict):
            return len(data), dict(
                list(data.items())[:5]
            )

        return 1, data

    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    return None, json.loads(line)

    if suffix == ".csv":
        import csv
        with path.open(
            encoding="utf-8-sig", newline=""
        ) as f:
            reader = csv.DictReader(f)
            return None, next(reader, None)

    if suffix in (".xlsx", ".xls"):
        return None, (
            "Spreadsheet detected: "
            "inspect columns separately"
        )

    return None, None


def main():
    if not TROVE.exists():
        raise FileNotFoundError(TROVE)

    print("========== TROVE PARTS ==========")

    for name in PARTS:
        folder = TROVE / name
        print(
            name,
            "FOUND" if folder.exists() else "MISSING"
        )

    extensions = {
        ".json", ".jsonl", ".csv",
        ".xlsx", ".xls"
    }

    for name in PARTS:
        folder = TROVE / name

        if not folder.exists():
            continue

        files = sorted(
            p for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in extensions
        )

        print(f"\n========== {name} ==========")
        print("Data files:", len(files))

        for path in files[:8]:
            print(
                "\nFILE:",
                path.relative_to(TROVE)
            )

            try:
                count, example = load_preview(path)

                if count is not None:
                    print("Records/container size:", count)

                if isinstance(example, dict):
                    print("Fields:", list(example))

                    print(
                        "Preview:",
                        json.dumps(
                            example,
                            ensure_ascii=False,
                            default=str
                        )[:1200]
                    )
                else:
                    print("Preview:", str(example)[:300])

            except Exception as e:
                print("Inspection error:", repr(e))

    if not (TROVE / "Part4_evaluation_data").exists():
        print(
            "\n[WARNING] Part4 evaluation data "
            "was not found."
        )
        print(
            "The GitHub repository alone does "
            "not include the complete dataset."
        )


if __name__ == "__main__":
    main()
