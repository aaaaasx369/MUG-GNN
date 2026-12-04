import csv
import json

from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

ROOT = Path.cwd()

BASE = ROOT / "outputs/mug_gnn_real/step147"

GOLD = ROOT / (
    "outputs/mug_gnn_real/step145/"
    "first_stance_gold.csv"
)

MAPPING = BASE / "thread_event_mapping.csv"
REPORT = BASE / "event_recovery_report.json"

with REPORT.open(encoding="utf-8") as f:
    recovery = json.load(f)

with MAPPING.open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

print("=" * 76)
print("STEP 147 — EVENT-LEVEL SPLIT")
print("=" * 76)

# ---------------------------------------------------------
# 1. Strict validation
# ---------------------------------------------------------

if (
    recovery["unresolved_threads"] > 0
    or recovery["conflicts"]
    or len(rows) != 240
):

    print("[BLOCKED] Event mapping is incomplete")
    print("Resolved:", len(rows))
    print("Unresolved:", recovery["unresolved_threads"])
    print("Conflicts:", len(recovery["conflicts"]))
    print("No strict split generated.")

    raise SystemExit(1)

assert len({
    r["thread_id"] for r in rows
}) == 240

assert all(r["event_id"] for r in rows)

# ---------------------------------------------------------
# 2. Preserve official Test
# ---------------------------------------------------------

test_rows = [
    r for r in rows
    if r["original_split"].lower() == "test"
]

train_pool = [
    r for r in rows
    if r["original_split"].lower() in {
        "train",
        "training",
        "dev",
        "development"
    }
]

if len(test_rows) != 56:
    raise RuntimeError(
        f"Expected 56 official Test threads, "
        f"found {len(test_rows)}"
    )

if len(train_pool) != 184:
    raise RuntimeError(
        f"Expected 184 development threads, "
        f"found {len(train_pool)}"
    )

test_events = {
    r["event_id"] for r in test_rows
}

# Remove official training examples belonging
# to the same events as official Test.

excluded = [
    r for r in train_pool
    if r["event_id"] in test_events
]

clean_pool = [
    r for r in train_pool
    if r["event_id"] not in test_events
]

print("Official test threads:", len(test_rows))
print("Official test events:", sorted(test_events))
print("Excluded overlapping threads:", len(excluded))
print("Remaining development pool:", len(clean_pool))

# ---------------------------------------------------------
# 3. Select Dev events
# ---------------------------------------------------------

event_threads = defaultdict(list)

for row in clean_pool:
    event_threads[row["event_id"]].append(row)

events = sorted(event_threads)

if len(events) < 2:

    print("[BLOCKED] Insufficient non-test events")
    print("Cannot create separate Train and Dev events")

    raise SystemExit(1)

target_dev_size = 0.20 * len(clean_pool)

# Balance only by number of threads, not Gold labels.

best_dev = min(
    (
        set(group)
        for k in range(1, len(events))
        for group in combinations(events, k)
    ),
    key=lambda group: (
        abs(
            sum(
                len(event_threads[e])
                for e in group
            ) - target_dev_size
        ),
        len(group),
        tuple(sorted(group))
    )
)

train_events = set(events) - best_dev

final = []

for row in rows:

    event = row["event_id"]
    old_split = row["original_split"].lower()

    if old_split == "test":
        new_split = "test"

    elif event in test_events:
        new_split = "excluded"

    elif event in best_dev:
        new_split = "dev"

    elif event in train_events:
        new_split = "train"

    else:
        raise RuntimeError("Unassigned thread")

    final.append({
        "thread_id": row["thread_id"],
        "event_id": event,
        "original_split": row["original_split"],
        "split": new_split
    })

# ---------------------------------------------------------
# 4. Verify leakage
# ---------------------------------------------------------

event_sets = {
    split: {
        r["event_id"]
        for r in final
        if r["split"] == split
    }
    for split in ["train", "dev", "test"]
}

for a, b in combinations(event_sets, 2):

    overlap = event_sets[a] & event_sets[b]

    print(f"{a} / {b} event overlap:", len(overlap))

    assert not overlap, (
        f"Event leakage: {a} / {b}: {overlap}"
    )

assert len(final) == 240

split_counts = Counter(
    r["split"] for r in final
)

assert split_counts["test"] == 56
assert split_counts["train"] > 0
assert split_counts["dev"] > 0

# ---------------------------------------------------------
# 5. Save split
# ---------------------------------------------------------

with (BASE / "event_split.csv").open(
    "w", encoding="utf-8", newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "thread_id",
            "event_id",
            "original_split",
            "split"
        ]
    )

    writer.writeheader()
    writer.writerows(final)

split_report = {
    "total_threads": len(final),
    "split_counts": dict(split_counts),
    "event_sets": {
        key: sorted(value)
        for key, value in event_sets.items()
    },
    "official_test_preserved": True,
    "event_overlap": 0,
    "excluded_threads": [
        r["thread_id"] for r in final
        if r["split"] == "excluded"
    ]
}

with (BASE / "event_split_report.json").open(
    "w", encoding="utf-8"
) as f:

    json.dump(
        split_report,
        f,
        indent=2,
        ensure_ascii=False
    )

print("\nFINAL SPLIT:")

for split in ["train", "dev", "test", "excluded"]:
    print(
        f"{split:10s}:",
        split_counts[split]
    )

print("\nEVENT GROUPS:")

for split, values in event_sets.items():
    print(split, sorted(values))

print("\n[PASS] ZERO CROSS-SPLIT EVENT OVERLAP")
print("[PASS] OFFICIAL TEST PRESERVED")
print("[DONE] EVENT-LEVEL SPLIT")
