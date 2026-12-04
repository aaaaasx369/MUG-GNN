from pathlib import Path
import argparse
import csv
import shutil
import hashlib

parser = argparse.ArgumentParser()
parser.add_argument("asset_directory", type=Path)
parser.add_argument("--include-history", action="store_true")
args = parser.parse_args()

root = Path(__file__).resolve().parents[1]

def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

with (root / "manifests/file_manifest.csv").open(
    encoding="utf-8"
) as f:
    rows = list(csv.DictReader(f))

allowed = {"assets"}
if args.include_history:
    allowed.add("history")

restored = missing = conflicts = 0

for row in rows:
    if row["category"] not in allowed:
        continue

    src = args.asset_directory / row["path"]
    dst = root / row["path"]

    if not src.is_file():
        missing += 1
        continue

    if digest(src) != row["source_sha256"]:
        raise RuntimeError(f"Invalid checksum: {src}")

    if dst.exists():
        if digest(dst) != row["source_sha256"]:
            print("[CONFLICT]", dst)
            conflicts += 1
        continue

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    restored += 1

print("Restored:", restored)
print("Missing in supplied asset directory:", missing)
print("Conflicts:", conflicts)
