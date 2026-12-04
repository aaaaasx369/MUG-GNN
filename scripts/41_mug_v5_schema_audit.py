#!/usr/bin/env python3
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

KEYWORDS = [
    "v5", "synthetic", "dag",
    "mutation", "genealogy", "provenance"
]

SKIP_DIRS = {
    ".git", ".venv", ".venv-drl",
    "node_modules", "__pycache__",
}

MAX_SIZE = 50 * 1024 * 1024


def describe(obj):
    if isinstance(obj, dict):
        result = {
            "type": "dict",
            "keys": list(obj.keys())[:50],
        }

        for key, value in obj.items():
            if isinstance(value, list):
                result[f"{key}_length"] = len(value)

                if value and isinstance(value[0], dict):
                    result[f"{key}_item_keys"] = list(
                        value[0].keys()
                    )[:50]

        return result

    if isinstance(obj, list):
        result = {
            "type": "list",
            "length": len(obj),
        }

        if obj and isinstance(obj[0], dict):
            result["item_keys"] = list(
                obj[0].keys()
            )[:50]

        return result

    return {"type": type(obj).__name__}


def inspect(path):
    try:
        if path.suffix.lower() == ".jsonl":
            with path.open(encoding="utf-8") as stream:
                first = next(
                    line for line in stream
                    if line.strip()
                )
                obj = json.loads(first)
        else:
            with path.open(encoding="utf-8") as stream:
                obj = json.load(stream)

        return describe(obj)

    except Exception as error:
        return {"error": str(error)}


def main():
    found = []

    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue

        if any(
            part in SKIP_DIRS
            for part in path.relative_to(ROOT).parts
        ):
            continue

        if path.suffix.lower() not in (
            ".json", ".jsonl"
        ):
            continue

        if not any(
            word in path.name.lower()
            for word in KEYWORDS
        ):
            continue

        size = path.stat().st_size

        if size > MAX_SIZE:
            found.append({
                "path": str(path.relative_to(ROOT)),
                "size_bytes": size,
                "status": "large_file_not_parsed",
            })
            continue

        found.append({
            "path": str(path.relative_to(ROOT)),
            "size_bytes": size,
            "schema": inspect(path),
        })

    destination = (
        ROOT / "results/mug_v5_schema_audit.json"
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    destination.write_text(
        json.dumps(
            found,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n========== V5 DAG SCHEMA AUDIT ==========")

    for item in found:
        print("\nFILE:", item["path"])
        print(
            json.dumps(
                item.get("schema", item.get("status")),
                indent=2,
                ensure_ascii=False,
            )
        )

    print("\nCandidate files found:", len(found))
    print("Report:", destination)

    if not found:
        print(
            "[NOTICE] No matching JSON/JSONL filename. "
            "The dataset may use another name or format."
        )

    print(
        "[NOTICE] This is schema discovery only; "
        "DAG labels have not yet been validated."
    )


if __name__ == "__main__":
    main()
