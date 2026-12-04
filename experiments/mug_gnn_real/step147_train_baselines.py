import io
import re
import json
import copy
import random
import tarfile
import zipfile

from pathlib import Path, PurePosixPath
from itertools import combinations
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score


# =========================================================
# CONFIGURATION
# =========================================================

SEED = 42
MAX_FEATURES = 1024
HIDDEN = 64
EPOCHS = 150
PATIENCE = 20
LEARNING_RATE = 0.003

TASKS = ["first_deny", "first_query"]

ROOT = Path.cwd()

BASE = ROOT / "outputs/mug_gnn_real"
OUT = BASE / "step147"

OUT.mkdir(parents=True, exist_ok=True)

ARCHIVE = BASE / "step143/rumoureval2019.tar.bz2"
GOLD_FILE = BASE / "step145/first_stance_gold.csv"
NODE_FILE = BASE / "step145/real_nodes.csv"
EDGE_FILE = BASE / "step145/real_edges.csv"
SUMMARY_FILE = BASE / "step146/eligible_graph_summary.csv"

DEVICE = torch.device("cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

print("=" * 76)
print("STEP 147 — EVENT SPLIT AND MODEL BASELINES")
print("=" * 76)
print("Device:", DEVICE)
print("Seed:", SEED)


def read_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


def save_json(path, obj):

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            obj,
            f,
            indent=2,
            ensure_ascii=False
        )


gold = read_csv(GOLD_FILE)
nodes = read_csv(NODE_FILE)
edges = read_csv(EDGE_FILE)
summary = read_csv(SUMMARY_FILE)

gold_threads = set(gold["thread_id"])

assert len(gold) == 480
assert len(gold_threads) == 240

nodes = nodes[
    nodes["thread_id"].isin(gold_threads)
].copy()

edges = edges[
    edges["thread_id"].isin(gold_threads)
].copy()

print("\n========== DATASET ==========")
print("Eligible threads:", len(gold_threads))
print("Eligible nodes:", len(nodes))
print("Eligible edges:", len(edges))
print("Gold tasks:", len(gold))

depth_map = dict(zip(
    summary["thread_id"],
    summary["max_depth"].astype(int)
))


# =========================================================
# PART 1 — RECOVER EVENT IDS DIRECTLY FROM ARCHIVE
# =========================================================

print("\n========== EVENT RECOVERY ==========")

event_candidates = defaultdict(set)
event_evidence = {}

PLATFORM_DIRS = {
    "twitter-english",
    "twitter-en-test-data"
}


def normalize_event(name):

    name = name.lower().strip()
    name = name.replace("_", "-")

    name = re.sub(
        r"-all-rnr-threads$",
        "",
        name
    )

    aliases = {
        "charlie-hebdo": "charliehebdo",
        "germanwings": "germanwings-crash",
        "ottawa-shooting": "ottawashooting",
        "sydney-siege": "sydneysiege",
        "putin-missing": "putinmissing"
    }

    return aliases.get(name, name)


with tarfile.open(ARCHIVE, "r:*") as tar:

    for member in tar:

        if not member.isfile():
            continue

        if not member.name.lower().endswith(".zip"):
            continue

        print("[READ ZIP]", member.name)

        raw = tar.extractfile(member).read()

        with zipfile.ZipFile(io.BytesIO(raw)) as z:

            for path in z.namelist():

                parts = PurePosixPath(path).parts

                # Only use original structure.json paths.
                # Expected:
                # platform/event/thread_id/structure.json

                if len(parts) < 4:
                    continue

                if parts[-1] != "structure.json":
                    continue

                tid = parts[-2]

                if tid not in gold_threads:
                    continue

                event_dir = parts[-3]
                platform_dir = parts[-4]

                if platform_dir not in PLATFORM_DIRS:
                    continue

                event_id = normalize_event(event_dir)

                if not event_id or event_id.isdigit():
                    continue

                event_candidates[tid].add(event_id)

                event_evidence[(tid, event_id)] = {
                    "archive": member.name,
                    "member_path": path
                }


unresolved = sorted(
    gold_threads - set(event_candidates)
)

conflicts = {
    tid: sorted(values)
    for tid, values in event_candidates.items()
    if len(values) != 1
}

print("Resolved:", len(event_candidates))
print("Unresolved:", len(unresolved))
print("Conflicts:", len(conflicts))

if unresolved or conflicts:

    print("Unresolved examples:", unresolved[:10])
    print("Conflicts:", conflicts)

    raise RuntimeError(
        "Event recovery incomplete. "
        "No strict split or training performed."
    )

event_map = {
    tid: next(iter(values))
    for tid, values in event_candidates.items()
}

original_split = {}

for tid, group in gold.groupby("thread_id"):

    values = set(group["split"])

    assert len(values) == 1

    original_split[tid] = next(iter(values))

mapping_rows = []

for tid in sorted(gold_threads):

    event = event_map[tid]

    proof = event_evidence[(tid, event)]

    mapping_rows.append({
        "thread_id": tid,
        "event_id": event,
        "original_split": original_split[tid],
        **proof
    })

pd.DataFrame(mapping_rows).to_csv(
    OUT / "thread_event_mapping.csv",
    index=False
)

print("\nEVENT DISTRIBUTION:")

for event, count in Counter(
    event_map.values()
).most_common():

    print(f"{event:30s} {count:4d}")

print("[PASS] ALL THREADS MAPPED")


# =========================================================
# PART 2 — STRICT EVENT-LEVEL SPLIT
# =========================================================

print("\n========== EVENT-LEVEL SPLIT ==========")

test_threads = {
    tid for tid in gold_threads
    if original_split[tid] == "test"
}

development_threads = {
    tid for tid in gold_threads
    if original_split[tid] in {"train", "dev"}
}

assert len(test_threads) == 56
assert len(development_threads) == 184

test_events = {
    event_map[tid]
    for tid in test_threads
}

excluded_threads = {
    tid for tid in development_threads
    if event_map[tid] in test_events
}

clean_pool = development_threads - excluded_threads

event_counts = Counter(
    event_map[tid]
    for tid in clean_pool
)

development_events = sorted(event_counts)

assert len(development_events) >= 2

target_dev = 0.20 * len(clean_pool)

# Choose Dev events by thread counts only.
# Do not use Gold outcome distributions.

dev_events = min(
    (
        set(group)
        for k in range(1, len(development_events))
        for group in combinations(
            development_events, k
        )
    ),
    key=lambda group: (
        abs(
            sum(
                event_counts[e]
                for e in group
            ) - target_dev
        ),
        len(group),
        tuple(sorted(group))
    )
)

train_events = set(
    development_events
) - dev_events

train_threads = {
    tid for tid in clean_pool
    if event_map[tid] in train_events
}

dev_threads = {
    tid for tid in clean_pool
    if event_map[tid] in dev_events
}

assert train_threads
assert dev_threads

splits = {
    "train": train_threads,
    "dev": dev_threads,
    "test": test_threads
}

split_events = {
    name: {
        event_map[tid]
        for tid in tids
    }
    for name, tids in splits.items()
}

for a, b in combinations(splits, 2):

    assert not splits[a] & splits[b]

    overlap = (
        split_events[a] &
        split_events[b]
    )

    print(
        f"{a}/{b} event overlap:",
        len(overlap)
    )

    assert not overlap

split_rows = []

for name, tids in splits.items():

    print(f"\n{name.upper()}:")
    print("Threads:", len(tids))
    print("Events:", sorted(split_events[name]))

    for tid in sorted(tids):

        split_rows.append({
            "thread_id": tid,
            "event_id": event_map[tid],
            "original_split": original_split[tid],
            "split": name
        })

for tid in sorted(excluded_threads):

    split_rows.append({
        "thread_id": tid,
        "event_id": event_map[tid],
        "original_split": original_split[tid],
        "split": "excluded"
    })

assert len(split_rows) == 240

pd.DataFrame(split_rows).to_csv(
    OUT / "event_split.csv",
    index=False
)

save_json(
    OUT / "event_split_report.json",
    {
        "split_counts": {
            k: len(v)
            for k, v in splits.items()
        },
        "events": {
            k: sorted(v)
            for k, v in split_events.items()
        },
        "excluded_threads": sorted(
            excluded_threads
        ),
        "official_test_preserved": True,
        "archive_event_group_overlap": 0
    }
)

print("\nExcluded threads:", len(excluded_threads))
print("[PASS] EVENT GROUP ISOLATION")


# =========================================================
# PART 3 — PREPARE FEATURES
# =========================================================

print("\n========== FEATURE PREPARATION ==========")

nodes["parsed_time"] = pd.to_datetime(
    nodes["time_utc"],
    utc=True,
    errors="raise"
)

assert not nodes["parsed_time"].isna().any()

train_node_mask = nodes["thread_id"].isin(
    train_threads
)

# Vocabulary and IDF are fitted ONLY on training data.

vectorizer = TfidfVectorizer(
    max_features=MAX_FEATURES,
    ngram_range=(1, 2),
    min_df=1,
    sublinear_tf=True,
    lowercase=True,
    dtype=np.float32
)

vectorizer.fit(
    nodes.loc[
        train_node_mask,
        "text"
    ].fillna("").tolist()
)

TEXT_DIM = len(vectorizer.vocabulary_)

print("TF-IDF dimension:", TEXT_DIM)
print(
    "Vocabulary fitted on training nodes:",
    int(train_node_mask.sum())
)

gold_lookup = {}

for row in gold.to_dict("records"):

    key = (
        row["thread_id"],
        row["task"]
    )

    assert key not in gold_lookup

    gold_lookup[key] = row

node_groups = {
    tid: group.copy()
    for tid, group in nodes.groupby("thread_id")
}

edge_groups = {
    tid: group.copy()
    for tid, group in edges.groupby("thread_id")
}


# =========================================================
# PART 4 — BUILD SEPARATE GRAPH FOR EACH SPLIT
# =========================================================

def build_split(tids):

    text_rows = []
    time_rows = []
    parent_indices = []
    all_edges = []

    thread_info = []

    offset = 0

    for tid in sorted(tids):

        group = node_groups[tid].copy()

        group = group.sort_values(
            ["parsed_time", "node_id"]
        ).reset_index(drop=True)

        ids = group["node_id"].tolist()

        assert len(ids) == len(set(ids))

        local = {
            nid: offset + i
            for i, nid in enumerate(ids)
        }

        root_rows = group[
            group["is_root"] == "1"
        ]

        assert len(root_rows) == 1

        root_time = root_rows.iloc[0][
            "parsed_time"
        ]

        root_id = root_rows.iloc[0]["node_id"]

        parent_of = {}

        for e in edge_groups.get(
            tid,
            pd.DataFrame()
        ).to_dict("records"):

            parent = e["parent_id"]
            child = e["child_id"]

            assert parent in local
            assert child in local

            assert child not in parent_of

            parent_of[child] = parent

            # Bidirectional message passing.
            all_edges.append(
                (local[parent], local[child])
            )

            all_edges.append(
                (local[child], local[parent])
            )

        assert len(parent_of) == len(ids) - 1

        candidates = []
        candidate_ids = []
        candidate_times = []

        reply_count = len(group) - 1

        assert reply_count > 0

        for i, row in group.iterrows():

            nid = row["node_id"]

            is_root = row["is_root"] == "1"

            text_rows.append(
                str(row["text"])
            )

            elapsed = (
                row["parsed_time"] - root_time
            ).total_seconds()

            assert elapsed >= 0

            # Relative time, not absolute dates.
            time_rows.append([
                np.log1p(elapsed / 60.0) / 15.0,
                i / max(len(group) - 1, 1)
            ])

            if is_root:

                assert nid == root_id

                parent_indices.append(-1)

            else:

                assert nid in parent_of

                parent_indices.append(
                    local[parent_of[nid]]
                )

                candidates.append(local[nid])
                candidate_ids.append(nid)

                candidate_times.append(
                    row["parsed_time"].isoformat()
                )

        targets = []

        for task in TASKS:

            g = gold_lookup[(tid, task)]

            assert int(g["node_count"]) == len(ids)

            if g["has_target"] == "1":

                gid = g["gold_node_id"]

                if gid not in candidate_ids:

                    raise RuntimeError(
                        f"Gold not in candidate set: "
                        f"{tid} {task} {gid}"
                    )

                targets.append(
                    candidate_ids.index(gid)
                )

            else:

                assert not g["gold_node_id"]

                # -1 represents NO_EVENT.
                targets.append(-1)

        thread_info.append({
            "thread_id": tid,
            "event_id": event_map[tid],
            "max_depth": depth_map[tid],
            "candidates": candidates,
            "candidate_ids": candidate_ids,
            "candidate_times": candidate_times,
            "targets": targets
        })

        offset += len(group)

    text = torch.tensor(
        vectorizer.transform(
            text_rows
        ).toarray(),
        dtype=torch.float32
    )

    time = torch.tensor(
        np.asarray(time_rows),
        dtype=torch.float32
    )

    parent_text = torch.zeros_like(text)

    for i, p in enumerate(parent_indices):

        if p >= 0:
            parent_text[i] = text[p]

    edge_index = torch.tensor(
        all_edges,
        dtype=torch.long
    ).reshape(-1, 2).T.contiguous()

    max_candidates = max(
        len(t["candidates"])
        for t in thread_info
    )

    indices = torch.zeros(
        (len(thread_info), max_candidates),
        dtype=torch.long
    )

    mask = torch.zeros(
        (len(thread_info), max_candidates),
        dtype=torch.bool
    )

    targets = torch.full(
        (len(thread_info), len(TASKS)),
        max_candidates,
        dtype=torch.long
    )

    for i, t in enumerate(thread_info):

        count = len(t["candidates"])

        indices[i, :count] = torch.tensor(
            t["candidates"],
            dtype=torch.long
        )

        mask[i, :count] = True

        for j, target in enumerate(t["targets"]):

            if target >= 0:

                targets[i, j] = target

    return {
        "text": text.to(DEVICE),
        "time": time.to(DEVICE),
        "parent_text": parent_text.to(DEVICE),
        "edge_index": edge_index.to(DEVICE),
        "indices": indices.to(DEVICE),
        "mask": mask.to(DEVICE),
        "targets": targets.to(DEVICE),
        "thread_info": thread_info
    }


datasets = {
    name: build_split(tids)
    for name, tids in splits.items()
}

for name, data in datasets.items():

    print(
        name,
        "nodes=", len(data["text"]),
        "threads=", len(data["thread_info"]),
        "directed_edges=",
        data["edge_index"].shape[1]
    )

print("[PASS] SEPARATE GRAPHS BUILT")
print("[PASS] GOLD CANDIDATE INTEGRITY")


# =========================================================
# PART 5 — MODEL DEFINITIONS
# =========================================================

class MeanSAGE(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.self_linear = nn.Linear(dim, dim)

        self.neighbor_linear = nn.Linear(
            dim,
            dim,
            bias=False
        )

    def forward(self, x, edge_index):

        src, dst = edge_index

        aggregate = torch.zeros_like(x)

        aggregate.index_add_(
            0,
            dst,
            x[src]
        )

        degree = torch.zeros(
            len(x),
            dtype=x.dtype,
            device=x.device
        )

        degree.index_add_(
            0,
            dst,
            torch.ones(
                len(dst),
                dtype=x.dtype,
                device=x.device
            )
        )

        aggregate = (
            aggregate /
            degree.clamp(min=1).unsqueeze(1)
        )

        return (
            self.self_linear(x)
            + self.neighbor_linear(aggregate)
        )


class LocalizationModel(nn.Module):

    def __init__(self, mode):

        super().__init__()

        self.mode = mode

        input_dim = TEXT_DIM

        if mode in {
            "text_time",
            "text_parent",
            "graphsage"
        }:
            input_dim += 2

        if mode in {
            "text_parent",
            "graphsage"
        }:
            input_dim += TEXT_DIM

        self.encoder = nn.Linear(
            input_dim,
            HIDDEN
        )

        self.dropout = nn.Dropout(0.20)

        if mode == "graphsage":

            self.sage1 = MeanSAGE(HIDDEN)
            self.sage2 = MeanSAGE(HIDDEN)

        # Two task-specific scores per candidate.
        self.head = nn.Linear(
            HIDDEN,
            len(TASKS)
        )

        # A learned NO_EVENT score for each task.
        self.null_score = nn.Parameter(
            torch.zeros(len(TASKS))
        )

    def forward(self, data):

        features = [data["text"]]

        if self.mode in {
            "text_time",
            "text_parent",
            "graphsage"
        }:
            features.append(data["time"])

        if self.mode in {
            "text_parent",
            "graphsage"
        }:
            features.append(
                data["parent_text"]
            )

        x = torch.cat(features, dim=1)

        h = self.dropout(
            F.relu(self.encoder(x))
        )

        if self.mode == "graphsage":

            h = h + self.dropout(
                F.relu(
                    self.sage1(
                        h,
                        data["edge_index"]
                    )
                )
            )

            h = h + self.dropout(
                F.relu(
                    self.sage2(
                        h,
                        data["edge_index"]
                    )
                )
            )

        node_scores = self.head(h)

        scores = node_scores[
            data["indices"]
        ]

        # [threads, tasks, candidates]
        scores = scores.permute(0, 2, 1)

        scores = scores.masked_fill(
            ~data["mask"].unsqueeze(1),
            -1e9
        )

        null = self.null_score.view(
            1, len(TASKS), 1
        ).expand(
            scores.shape[0], -1, -1
        )

        # Last candidate represents NO_EVENT.
        return torch.cat(
            [scores, null],
            dim=2
        )


def loss_fn(logits, data):

    return F.cross_entropy(
        logits.reshape(
            -1, logits.shape[-1]
        ),
        data["targets"].reshape(-1)
    )


# =========================================================
# PART 6 — EVALUATION
# =========================================================

def predictions_from_logits(
    model_name,
    split_name,
    logits,
    data
):

    probabilities = torch.softmax(
        logits,
        dim=-1
    ).detach().cpu().numpy()

    logits = logits.detach().cpu().numpy()

    rows = []

    for i, t in enumerate(
        data["thread_info"]
    ):

        n = len(t["candidate_ids"])

        for j, task in enumerate(TASKS):

            true_target = t["targets"][j]

            node_scores = logits[i, j, :n]

            null_score = logits[i, j, -1]

            # Stable ranking. Exact score ties use
            # node ID, not Gold or stance labels.
            order = sorted(
                range(n),
                key=lambda k: (
                    -float(node_scores[k]),
                    t["candidate_ids"][k]
                )
            )

            top = order[0]

            pred_none = (
                null_score >= node_scores[top]
            )

            pred_target = (
                -1 if pred_none else top
            )

            rank = (
                order.index(true_target) + 1
                if true_target >= 0
                else None
            )

            rows.append({
                "model": model_name,
                "split": split_name,
                "thread_id": t["thread_id"],
                "event_id": t["event_id"],
                "task": task,
                "max_depth": t["max_depth"],
                "candidate_count": n,
                "has_target": int(
                    true_target >= 0
                ),
                "gold_node_id": (
                    t["candidate_ids"][true_target]
                    if true_target >= 0
                    else ""
                ),
                "pred_node_id": (
                    t["candidate_ids"][pred_target]
                    if pred_target >= 0
                    else ""
                ),
                "pred_has_target": int(
                    not pred_none
                ),
                "rank": rank,
                "exact": int(
                    true_target == pred_target
                ),
                "no_event_probability": float(
                    probabilities[i, j, -1]
                )
            })

    return rows


def simple_baseline(
    model_name,
    split_name,
    data
):

    rng = np.random.default_rng(SEED)

    rows = []

    for t in data["thread_info"]:

        n = len(t["candidate_ids"])

        for j, task in enumerate(TASKS):

            target = t["targets"][j]

            if model_name == "B0_Random":

                order = rng.permutation(n).tolist()

            else:

                order = sorted(
                    range(n),
                    key=lambda k: (
                        t["candidate_times"][k],
                        t["candidate_ids"][k]
                    )
                )

            rank = (
                order.index(target) + 1
                if target >= 0
                else None
            )

            rows.append({
                "model": model_name,
                "split": split_name,
                "thread_id": t["thread_id"],
                "event_id": t["event_id"],
                "task": task,
                "max_depth": t["max_depth"],
                "candidate_count": n,
                "has_target": int(target >= 0),
                "gold_node_id": (
                    t["candidate_ids"][target]
                    if target >= 0
                    else ""
                ),
                "pred_node_id": (
                    t["candidate_ids"][order[0]]
                ),
                "pred_has_target": 1,
                "rank": rank,
                "exact": int(
                    target == order[0]
                ),
                "no_event_probability": 0.0
            })

    return rows


def calculate_metrics(rows):

    df = pd.DataFrame(rows)

    if df.empty:
        return None

    pos = df[df["has_target"] == 1]

    n_pos = len(pos)

    ranks = pos["rank"].astype(float)

    true_none = (
        df["has_target"].to_numpy() == 0
    ).astype(int)

    pred_none = (
        df["pred_has_target"].to_numpy() == 0
    ).astype(int)

    return {
        "tasks": int(len(df)),
        "threads": int(
            df["thread_id"].nunique()
        ),
        "positive_tasks": int(n_pos),
        "negative_tasks": int(len(df) - n_pos),

        "Hits@1": (
            float((ranks <= 1).mean())
            if n_pos else None
        ),

        "Hits@3": (
            float((ranks <= 3).mean())
            if n_pos else None
        ),

        "Hits@5": (
            float((ranks <= 5).mean())
            if n_pos else None
        ),

        "MRR": (
            float((1.0 / ranks).mean())
            if n_pos else None
        ),

        "positive_exact": (
            float(pos["exact"].mean())
            if n_pos else None
        ),

        "end_to_end_accuracy": float(
            df["exact"].mean()
        ),

        "event_detection_f1": float(
            f1_score(
                df["has_target"],
                df["pred_has_target"],
                zero_division=0
            )
        ),

        "no_event_f1": (
            float(
                f1_score(
                    true_none,
                    pred_none,
                    zero_division=0
                )
            )
            if true_none.sum() else None
        )
    }


# =========================================================
# PART 7 — TRAIN MODELS
# =========================================================

print("\n========== BASELINE TRAINING ==========")

all_predictions = []
training_history = []

for model_name in [
    "B0_Random",
    "B1_Earliest"
]:

    for split_name in ["dev", "test"]:

        all_predictions.extend(
            simple_baseline(
                model_name,
                split_name,
                datasets[split_name]
            )
        )


model_configs = {
    "B2_Text": "text",
    "B3_TextTime": "text_time",
    "B4_TextTimeParent": "text_parent",
    "B5_GraphSAGE": "graphsage"
}


for model_name, mode in model_configs.items():

    print("\n" + "-" * 76)
    print("TRAINING:", model_name)
    print("-" * 76)

    torch.manual_seed(SEED)

    model = LocalizationModel(
        mode
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    best_dev_loss = float("inf")

    best_state = None
    best_epoch = 0
    stale = 0

    for epoch in range(1, EPOCHS + 1):

        model.train()

        optimizer.zero_grad()

        train_logits = model(
            datasets["train"]
        )

        train_loss = loss_fn(
            train_logits,
            datasets["train"]
        )

        train_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            5.0
        )

        optimizer.step()

        model.eval()

        with torch.no_grad():

            dev_logits = model(
                datasets["dev"]
            )

            dev_loss = loss_fn(
                dev_logits,
                datasets["dev"]
            ).item()

        training_history.append({
            "model": model_name,
            "epoch": epoch,
            "train_loss": float(
                train_loss.item()
            ),
            "dev_loss": float(dev_loss)
        })

        if dev_loss < best_dev_loss - 1e-6:

            best_dev_loss = dev_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch
            stale = 0

        else:

            stale += 1

        if epoch == 1 or epoch % 10 == 0:

            print(
                f"epoch={epoch:03d} "
                f"train_loss={train_loss.item():.5f} "
                f"dev_loss={dev_loss:.5f}"
            )

        if stale >= PATIENCE:

            print("Early stopping:", epoch)
            break

    assert best_state is not None

    model.load_state_dict(best_state)

    print("Best epoch:", best_epoch)
    print("Best Dev loss:", best_dev_loss)

    torch.save(
        {
            "mode": mode,
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "text_dim": TEXT_DIM,
            "hidden": HIDDEN,
            "seed": SEED
        },
        OUT / f"{model_name}.pt"
    )

    model.eval()

    for split_name in ["dev", "test"]:

        with torch.no_grad():

            logits = model(
                datasets[split_name]
            )

        all_predictions.extend(
            predictions_from_logits(
                model_name,
                split_name,
                logits,
                datasets[split_name]
            )
        )

    dev_rows = [
        r for r in all_predictions
        if r["model"] == model_name
        and r["split"] == "dev"
    ]

    print(
        "DEV METRICS:",
        json.dumps(
            calculate_metrics(dev_rows),
            indent=2
        )
    )


# =========================================================
# PART 8 — SAVE ALL RESULTS
# =========================================================

pred_df = pd.DataFrame(all_predictions)

pred_df.to_csv(
    OUT / "all_predictions.csv",
    index=False
)

pd.DataFrame(training_history).to_csv(
    OUT / "training_history.csv",
    index=False
)

import pickle

with open(
    OUT / "train_only_tfidf.pkl",
    "wb"
) as f:

    pickle.dump(vectorizer, f)


metric_rows = []

for (model_name, split_name), group in (
    pred_df.groupby(["model", "split"])
):

    subsets = {
        "ALL": group,

        "DEPTH_1": group[
            group["max_depth"] == 1
        ],

        "DEPTH_GE_2": group[
            group["max_depth"] >= 2
        ],

        "DEPTH_GE_3": group[
            group["max_depth"] >= 3
        ]
    }

    for subset_name, subset in subsets.items():

        for task in ["ALL"] + TASKS:

            selected = (
                subset
                if task == "ALL"
                else subset[
                    subset["task"] == task
                ]
            )

            metrics = calculate_metrics(
                selected.to_dict("records")
            )

            if metrics is None:
                continue

            metric_rows.append({
                "model": model_name,
                "split": split_name,
                "subset": subset_name,
                "task": task,
                **metrics
            })

metrics_df = pd.DataFrame(metric_rows)

metrics_df.to_csv(
    OUT / "baseline_metrics.csv",
    index=False
)


# =========================================================
# PART 9 — PRINT RESULTS
# =========================================================

display_columns = [
    "model",
    "tasks",
    "positive_tasks",
    "Hits@1",
    "Hits@3",
    "MRR",
    "positive_exact",
    "end_to_end_accuracy",
    "no_event_f1"
]

print("\n" + "=" * 100)
print("FINAL TEST RESULTS — ALL THREADS")
print("=" * 100)

test_all = metrics_df[
    (metrics_df["split"] == "test")
    & (metrics_df["subset"] == "ALL")
    & (metrics_df["task"] == "ALL")
]

print(
    test_all[
        display_columns
    ].round(4).to_string(index=False)
)

test_all.to_csv(
    OUT / "test_model_comparison.csv",
    index=False
)

for subset in [
    "DEPTH_1",
    "DEPTH_GE_2",
    "DEPTH_GE_3"
]:

    print("\n" + "=" * 100)
    print("FINAL TEST RESULTS —", subset)
    print("=" * 100)

    selected = metrics_df[
        (metrics_df["split"] == "test")
        & (metrics_df["subset"] == subset)
        & (metrics_df["task"] == "ALL")
    ]

    print(
        selected[
            display_columns
        ].round(4).to_string(index=False)
    )


for task in TASKS:

    print("\n" + "=" * 100)
    print("FINAL TEST RESULTS —", task)
    print("=" * 100)

    selected = metrics_df[
        (metrics_df["split"] == "test")
        & (metrics_df["subset"] == "ALL")
        & (metrics_df["task"] == task)
    ]

    print(
        selected[
            display_columns
        ].round(4).to_string(index=False)
    )


audit = {
    "seed": SEED,
    "eligible_threads": len(gold_threads),
    "gold_tasks": len(gold),
    "resolved_event_ids": len(event_map),
    "event_mapping_conflicts": len(conflicts),
    "archive_event_group_overlap": 0,
    "official_test_preserved": True,
    "excluded_threads": len(excluded_threads),
    "train_threads": len(train_threads),
    "dev_threads": len(dev_threads),
    "test_threads": len(test_threads),
    "tfidf_fit": "TRAIN_ONLY",
    "graph_cross_split_message_passing": False,
    "gold_node_as_feature": False,
    "stance_label_as_feature": False,
    "model_selection": "DEV_LISTWISE_LOSS",
    "test_used_for_model_selection": False,
    "task_scope": "RETROSPECTIVE_OBSERVED_THREAD",
    "candidate_scope": "NON_ROOT_REPLIES",
    "no_event_handling": "LEARNED_NULL_CANDIDATE",
    "models": [
        "B0_Random",
        "B1_Earliest",
        *model_configs.keys()
    ]
}

save_json(
    OUT / "step147_final_audit.json",
    audit
)

print("\n========== FINAL AUDIT ==========")
print(json.dumps(audit, indent=2))

print("\nOUTPUT DIRECTORY:", OUT)
print("[DONE] STEP 147")
