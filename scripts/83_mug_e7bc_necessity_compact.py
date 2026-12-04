#!/usr/bin/env python3
"""
E7-BC Necessity compact output.

Reuses original script 82 without changing the
experiment, inference, gate, seed, or evaluation.

Skips repeated huge raw CSV writes.
Writes only final compact summary.
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

script = ROOT / "scripts/82_mug_e7bc_necessity.py"

if not script.exists():
    raise FileNotFoundError(
        f"Original necessity script missing: {script}"
    )

spec = importlib.util.spec_from_file_location(
    "e7bc_necessity_original",
    script
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

original_save = module.BC.save_csv


def compact_save(path, rows):
    path = Path(path)

    if path.name == "bc_necessity.csv":
        print(
            f"[SKIP RAW CSV] {len(rows)} records",
            flush=True
        )
        return

    print(
        f"[SAVE SUMMARY] {path}",
        flush=True
    )

    original_save(path, rows)


module.BC.save_csv = compact_save

if __name__ == "__main__":
    module.main()
