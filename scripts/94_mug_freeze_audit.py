#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/mug_research_final"
OUT.mkdir(parents=True, exist_ok=True)

sources = {
    "M0-M3": ROOT / "results/mug_mixed_final/predictions.csv",
    "M3R": ROOT / "results/mug_robust_final/m3r_predictions.csv",
    "M3E": ROOT / "results/mug_evidence_final/predictions.csv",
}

frames = []
manifest = []

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def register(path):
    if path.is_file():
        manifest.append({
            "file": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })

keys = [
    "seed", "domain", "scenario",
    "condition", "family", "case_id"
]

for label, path in sources.items():
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, keep_default_na=False)
    if df.empty:
        raise RuntimeError(f"Empty predictions: {path}")
    frames.append(df)
    register(path)

all_df = pd.concat(frames, ignore_index=True)

expected_methods = {"M0", "M1", "M2", "M3", "M3R", "M3E"}
found = set(all_df["method"].unique())

if found != expected_methods:
    raise RuntimeError(
        f"Methods mismatch: expected={expected_methods}, found={found}"
    )

if all_df.duplicated(keys + ["method"]).any():
    raise RuntimeError("Duplicate prediction records")

expected_seeds = {1109, 1117, 1123, 1139, 1151}
if set(all_df.seed.astype(int)) != expected_seeds:
    raise RuntimeError("Seed set incomplete")

# Check every case has one prediction from every method.
counts = all_df.groupby(keys)["method"].nunique()
if (counts != len(expected_methods)).any():
    raise RuntimeError("Some cases lack a frozen baseline")

# Check that reference labels match between methods.
for field in ("gold", "gold_count"):
    conflicts = all_df.groupby(keys)[field].nunique()
    if (conflicts != 1).any():
        raise RuntimeError(
            f"Gold mismatch between frozen methods: {field}"
        )

original = all_df[all_df.scenario == "original"].copy()

def aggregate(df, grouping):
    return df.groupby(grouping, as_index=False).agg(
        cases=("exact", "size"),
        families=("family", "nunique"),
        exact=("exact", "mean"),
        f1=("f1", "mean"),
        top3_recall=("top3_recall", "mean"),
    )

main = aggregate(
    original, ["domain", "method"]
)
conditions = aggregate(
    original, ["domain", "condition", "method"]
)

main.to_csv(OUT / "frozen_main.csv", index=False)
conditions.to_csv(OUT / "frozen_conditions.csv", index=False)

# Count accuracy: predicted origin cardinality, not oracle K.
cardinality = original.assign(
    count_correct=(
        original.gold_count.astype(int)
        == original.predicted_count.astype(int)
    )
).groupby(
    ["domain", "method"], as_index=False
).agg(
    count_accuracy=("count_correct", "mean"),
    cases=("count_correct", "size"),
)
cardinality.to_csv(
    OUT / "frozen_cardinality.csv", index=False
)

# M3E paired error cases, preserving all three graph conditions.
pivot = original.pivot(
    index=keys,
    columns="method",
    values="exact",
).reset_index()

m3e = original[original.method == "M3E"].copy()

failure = m3e[m3e.exact.astype(float) == 0].merge(
    pivot[keys + ["M0", "M3", "M3R"]],
    on=keys,
    validate="one_to_one",
)

failure["baseline_beats_m3e"] = (
    (failure[["M0", "M3", "M3R"]].astype(float) == 1)
    .any(axis=1)
)

failure = failure.sort_values(
    ["domain", "condition", "family", "seed", "case_id"]
)

failure.to_csv(OUT / "m3e_failure_cases.csv", index=False)

corrupted = failure[
    failure.condition == "corrupted"
].copy()

corrupted.to_csv(
    OUT / "corrupted_failure_cases.csv", index=False
)

# Family-level aggregate avoids interpreting repeated examples
# from five seeds as independent family samples.
family_errors = m3e.groupby(
    ["domain", "condition", "family"],
    as_index=False,
).agg(
    n=("exact", "size"),
    exact=("exact", "mean"),
)
family_errors["error_rate"] = 1 - family_errors.exact
family_errors.to_csv(
    OUT / "family_error_rates.csv", index=False
)

# Preserve all trained configurations and source-file hashes.
artifacts = [
    "scripts/75_mug_e7au_av_aw.py",
    "scripts/78_mug_e7az.py",
    "scripts/90_mug_final.py",
    "scripts/91_mug_mixed_final.py",
    "scripts/92_mug_corruption_robust.py",
    "scripts/93_mug_evidence_validated.py",
    "results/mug_mixed_final/split_manifest.csv",
    "results/mug_mixed_final/training.csv",
    "results/mug_robust_final/m3r_training.csv",
    "results/mug_evidence_final/training.csv",
    "results/mug_evidence_final/incremental_ci.csv",
    "results/mug_evidence_final/condition_ci.csv",
    "results/mug_evidence_final/necessity_summary.csv",
]

for item in artifacts:
    register(ROOT / item)

for directory in [
    ROOT / "results/mug_mixed_final/checkpoints",
    ROOT / "results/mug_robust_final/checkpoints",
    ROOT / "results/mug_evidence_final/checkpoints",
]:
    if directory.is_dir():
        for path in sorted(directory.glob("*.pt")):
            register(path)

(OUT / "frozen_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

def markdown_table(df):
    """Generate Markdown tables without tabulate."""
    columns = [str(c) for c in df.columns]

    def format_cell(value):
        import pandas as pd
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.5f}"
        return str(value).replace("|", r"\|").replace("\\n", " ")

    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(
        ["---"] * len(columns)
    ) + " |"

    rows = [
        "| " + " | ".join(
            format_cell(value) for value in row
        ) + " |"
        for row in df.itertuples(index=False, name=None)
    ]

    return chr(10).join([header, separator] + rows)

ci_path = ROOT / "results/mug_evidence_final/condition_ci.csv"
ci = pd.read_csv(ci_path)
ci = ci[
    (ci.scenario == "original")
    & ci.baseline.isin(["M0", "M3R"])
][
    ["domain", "condition", "baseline",
     "delta_exact", "ci_low", "ci_high"]
]

report = [
    "# MUG-GNN Frozen Synthetic Benchmark Report",
    "",
    "## Scope",
    "First Unsupported Mutation Localization on synthetic provenance DAGs.",
    "Frozen predictions only; no retraining or test-based model selection.",
    "",
    "## Main results",
    markdown_table(main),
    "",
    "## Informative / Missing / Corrupted",
    markdown_table(conditions),
    "",
    "## Predicted origin-count accuracy",
    markdown_table(cardinality),
    "",
    "## M3E condition-specific paired family bootstrap",
    markdown_table(ci),
    "",
    "## Failure audit",
    f"- M3E incorrect records: {len(failure)}",
    f"- Corrupted incorrect records: {len(corrupted)}",
    "- Records are correlated across seeds and repeated family cases.",
    "- Case-level CSVs are for analysis, not independent-sample inference.",
    "",
    "## Limits on interpretation",
    "- Synthetic provenance does not establish real semantic entailment.",
    "- Candidate graph and witness channels are part of the benchmark.",
    "- Removing all structure also removes candidate/witness information.",
    "- Corrupted gains coexist with informative/missing trade-offs.",
    "- A confidence interval excluding zero is not proof of general real-world validity.",
    "",
    "## Reproducibility",
    "All available source/checkpoint/input SHA-256 values are recorded",
    "in frozen_manifest.json.",
    "",
]

(OUT / "frozen_report.md").write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n========== FROZEN MAIN RESULTS ==========")
print(main.to_string(index=False))
print("\n========== M3E CORRUPTED FAILURES ==========")
print(
    corrupted.groupby(
        ["domain", "baseline_beats_m3e"]
    ).size().to_string()
)
print("\n[PASS] Six frozen models paired")
print("[PASS] Gold agreement checked")
print("[PASS] Source / checkpoint hashes recorded")
print("[DONE] FROZEN MUG-GNN AUDIT")
print("Output:", OUT)
