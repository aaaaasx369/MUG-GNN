from pathlib import Path
import ast
import csv
import hashlib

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

errors = 0
warnings = 0

for row in rows:

    if row["category"] != "repository":
        continue

    p = root / row["path"]

    if not p.is_file():
        print("[MISSING]", row["path"])
        errors += 1
        continue

    if digest(p) != row["export_sha256"]:
        print("[CHANGED]", row["path"])
        warnings += 1

    if p.stat().st_size > 40 * 1024**2:
        print("[LARGE]", row["path"])
        errors += 1

    if p.suffix != ".py":
        continue

    source = p.read_text(
        encoding="utf-8", errors="replace"
    )

    try:
        ast.parse(source)
    except SyntaxError as e:
        print("[SYNTAX ERROR]", row["path"], e)
        errors += 1

    for n, line in enumerate(source.splitlines(), 1):
        if any(k in line for k in [
            "/home/doralin",
            "Path.home()",
            "FinRL-Trading",
            "~/MUG-GNN"
        ]):
            print("[PORTABILITY REVIEW]", row["path"], n)
            warnings += 1

print("Static errors:", errors)
print("Review warnings:", warnings)
print("Runtime execution is not established by static checks.")
