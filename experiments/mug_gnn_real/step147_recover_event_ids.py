import csv
import io
import json
import re
import tarfile
import zipfile

from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict

ROOT = Path.cwd()

ARCHIVE = ROOT / (
    "outputs/mug_gnn_real/step143/"
    "rumoureval2019.tar.bz2"
)

GOLD = ROOT / (
    "outputs/mug_gnn_real/step145/"
    "first_stance_gold.csv"
)

OUT = ROOT / "outputs/mug_gnn_real/step147"
OUT.mkdir(parents=True, exist_ok=True)

assert ARCHIVE.is_file(), f"Missing archive: {ARCHIVE}"
assert GOLD.is_file(), f"Missing gold: {GOLD}"

print("=" * 76)
print("STEP 147 — RECOVER ORIGINAL EVENT IDS")
print("=" * 76)

# ---------------------------------------------------------
# 1. Load existing Gold
# ---------------------------------------------------------

with GOLD.open(encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    gold_columns = reader.fieldnames
    gold = list(reader)

print("\nGOLD FILE:", GOLD)
print("GOLD COLUMNS:", gold_columns)
print("GOLD ROWS:", len(gold))

if gold:
    print("FIRST GOLD RECORD:")
    print(json.dumps(gold[0], indent=2, ensure_ascii=False))


def choose_column(options):
    for col in options:
        if col in gold_columns:
            return col
    return None


thread_col = choose_column([
    "thread_id",
    "root_id",
    "conversation_id",
    "source_id",
    "source_tweet_id"
])

split_col = choose_column([
    "split",
    "original_split",
    "dataset_split",
    "source_split"
])

if thread_col is None:
    raise RuntimeError("Gold thread column not found")

gold_threads = {
    str(row[thread_col]).strip()
    for row in gold
}

assert len(gold) == 480, "Unexpected Gold row count"
assert len(gold_threads) == 240, "Unexpected thread count"

thread_splits = defaultdict(set)

if split_col:
    for row in gold:
        tid = str(row[thread_col]).strip()
        thread_splits[tid].add(
            str(row[split_col]).strip()
        )

print("UNIQUE GOLD THREADS:", len(gold_threads))
print("ORIGINAL SPLIT COLUMN:", split_col)

# ---------------------------------------------------------
# 2. Search archive paths
# ---------------------------------------------------------

source_markers = {
    "source-tweet",
    "source-tweets",
    "source_tweet",
    "source_tweets",
    "source-post",
    "source-posts",
    "source_post",
    "source_posts"
}

category_markers = {
    "rumours",
    "rumors",
    "non-rumours",
    "non-rumors",
    "rumour",
    "rumor"
}

generic_markers = {
    "twitter",
    "twitter-english",
    "twitter-data",
    "twitter-test-data",
    "reddit",
    "reddit-data",
    "reddit-test-data",
    "train",
    "training",
    "dev",
    "development",
    "test",
    "training-data",
    "test-data",
    "rumoureval2019",
    "rumoureval-2019-training-data",
    "rumoureval-2019-test-data",
    "rumoureval-2019",
    "data",
    "threads"
}

# Only accept recognizable event directories.
# Unknown directories are NOT assigned guessed event IDs.

event_aliases = {
    "charliehebdo": "charliehebdo",
    "charlie-hebdo": "charliehebdo",
    "ferguson": "ferguson",
    "germanwings-crash": "germanwings-crash",
    "germanwings": "germanwings-crash",
    "ottawashooting": "ottawashooting",
    "ottawa-shooting": "ottawashooting",
    "sydneysiege": "sydneysiege",
    "sydney-siege": "sydneysiege",
    "gurlitt": "gurlitt",
    "ebola-essien": "ebola-essien",
    "prince-toronto": "prince-toronto",
    "putinmissing": "putinmissing",
    "putin-missing": "putinmissing",
}

evidence = defaultdict(list)
archive_examples = []
archive_counts = Counter()


def normalize(value):
    return value.lower().replace("_", "-").strip()


def identify_event(prefix_parts):

    # Explicit named event directories.
    for part in reversed(prefix_parts):

        name = normalize(part)

        name = re.sub(
            r"-all-rnr-threads$",
            "",
            name
        )

        if name in event_aliases:
            return event_aliases[name], "NAMED_EVENT"

    # PHEME-style:
    # event / rumours / thread_id
    for i, part in enumerate(prefix_parts):

        if normalize(part) in category_markers and i > 0:

            candidate = normalize(prefix_parts[i - 1])

            candidate = re.sub(
                r"-all-rnr-threads$",
                "",
                candidate
            )

            if (
                candidate
                and candidate not in generic_markers
                and not candidate.endswith(".zip")
                and not candidate.endswith(".tar")
                and not candidate.isdigit()
            ):
                return (
                    event_aliases.get(candidate, candidate),
                    "PHEME_EVENT_DIRECTORY"
                )

    return None, "UNRESOLVED"


def inspect_path(member_path, archive_name):

    member_path = member_path.replace("\\", "/")
    parts = PurePosixPath(member_path).parts

    if len(archive_examples) < 30:
        if member_path.endswith(".json"):
            archive_examples.append(
                f"{archive_name}::{member_path}"
            )

    matches = []

    for i, part in enumerate(parts):

        if part in gold_threads:
            matches.append((i, part))

    # Some archive entries may contain a thread ID
    # only in the JSON filename.
    if not matches and parts:

        stem = Path(parts[-1]).stem

        if stem in gold_threads:
            matches.append(
                (len(parts) - 1, stem)
            )

    for index, tid in matches:

        prefix = parts[:index]

        event_id, method = identify_event(prefix)

        item = {
            "thread_id": tid,
            "event_id": event_id,
            "method": method,
            "archive": archive_name,
            "member_path": member_path
        }

        # Retain paths for auditing.
        if len(evidence[tid]) < 30:
            evidence[tid].append(item)

        # Keep resolved evidence even if path limit reached.
        elif event_id and not any(
            x["event_id"] == event_id
            for x in evidence[tid]
        ):
            evidence[tid].append(item)


def inspect_zip(raw_bytes, archive_name):

    print("[READ ZIP]", archive_name)

    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as z:

        members = z.namelist()

        archive_counts[archive_name] += len(members)

        for name in members:
            inspect_path(name, archive_name)


print("\n========== ARCHIVE INSPECTION ==========")

with tarfile.open(ARCHIVE, "r:*") as tar:

    for member in tar:

        if not member.isfile():
            continue

        archive_counts[ARCHIVE.name] += 1

        inspect_path(member.name, ARCHIVE.name)

        if member.name.lower().endswith(".zip"):

            file_obj = tar.extractfile(member)

            if file_obj is None:
                continue

            inspect_zip(
                file_obj.read(),
                member.name
            )

# ---------------------------------------------------------
# 3. Resolve and audit Event IDs
# ---------------------------------------------------------

mapping = []
unresolved = []
conflicts = []

for tid in sorted(gold_threads):

    items = evidence.get(tid, [])

    events = sorted({
        item["event_id"]
        for item in items
        if item["event_id"] is not None
    })

    original_split = "|".join(
        sorted(thread_splits.get(tid, set()))
    )

    if len(events) == 1:

        event_id = events[0]

        proof = next(
            item for item in items
            if item["event_id"] == event_id
        )

        mapping.append({
            "thread_id": tid,
            "event_id": event_id,
            "original_split": original_split,
            "method": proof["method"],
            "archive": proof["archive"],
            "member_path": proof["member_path"]
        })

    elif len(events) > 1:

        conflicts.append({
            "thread_id": tid,
            "event_ids": events,
            "original_split": original_split,
            "evidence": items
        })

    else:

        unresolved.append({
            "thread_id": tid,
            "original_split": original_split,
            "found_in_archive": bool(items),
            "example_paths": [
                item["member_path"]
                for item in items[:5]
            ]
        })


def save_csv(name, rows, columns):

    with (OUT / name).open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv(
    "thread_event_mapping.csv",
    mapping,
    [
        "thread_id",
        "event_id",
        "original_split",
        "method",
        "archive",
        "member_path"
    ]
)

save_csv(
    "unresolved_threads.csv",
    unresolved,
    [
        "thread_id",
        "original_split",
        "found_in_archive",
        "example_paths"
    ]
)

event_counts = Counter(
    row["event_id"] for row in mapping
)

resolved_by_split = Counter(
    row["original_split"] for row in mapping
)

unresolved_by_split = Counter(
    row["original_split"] for row in unresolved
)

report = {
    "gold_rows": len(gold),
    "gold_threads": len(gold_threads),
    "archive_member_counts": dict(archive_counts),
    "threads_found_in_archive": len(evidence),
    "resolved_threads": len(mapping),
    "unresolved_threads": len(unresolved),
    "conflicts": conflicts,
    "unique_events": len(event_counts),
    "event_counts": dict(event_counts),
    "resolved_by_original_split": dict(
        resolved_by_split
    ),
    "unresolved_by_original_split": dict(
        unresolved_by_split
    ),
    "unresolved_examples": unresolved[:20],
    "archive_path_examples": archive_examples
}

with (OUT / "event_recovery_report.json").open(
    "w", encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=2,
        ensure_ascii=False
    )

with (OUT / "thread_path_evidence.json").open(
    "w", encoding="utf-8"
) as f:

    json.dump(
        dict(evidence),
        f,
        indent=2,
        ensure_ascii=False
    )

# ---------------------------------------------------------
# 4. Print concise report
# ---------------------------------------------------------

print("\n" + "=" * 76)
print("EVENT RECOVERY RESULTS")
print("=" * 76)

print("Gold threads:", len(gold_threads))
print("Found in archive:", len(evidence))
print("Resolved:", len(mapping))
print("Unresolved:", len(unresolved))
print("Conflicts:", len(conflicts))
print("Unique events:", len(event_counts))

print("\nEVENT DISTRIBUTION:")

for event, count in event_counts.most_common():
    print(f"  {event:30s} {count:4d}")

print("\nRESOLVED BY ORIGINAL SPLIT:")
print(dict(resolved_by_split))

print("\nUNRESOLVED BY ORIGINAL SPLIT:")
print(dict(unresolved_by_split))

print("\nRESOLVED EXAMPLES:")

for item in mapping[:5]:
    print(item)

print("\nUNRESOLVED EXAMPLES:")

for item in unresolved[:10]:
    print(json.dumps(item, ensure_ascii=False))

print("\nOUTPUT DIRECTORY:", OUT)

if conflicts:
    print("[FAIL] Conflicting event IDs")

elif unresolved:
    print("[PARTIAL] Some event IDs remain unresolved")
    print("Do not claim full event-level separation yet.")

elif len(event_counts) < 3:
    print("[FAIL] Insufficient distinct events")

else:
    print("[PASS] All Gold threads have recovered Event IDs")

print("[DONE] EVENT RECOVERY")
