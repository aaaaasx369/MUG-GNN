import copy
import json
import random
import warnings

from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, balanced_accuracy_score

warnings.filterwarnings("ignore", category=UserWarning)

# =====================================================
# CONFIG
# =====================================================

BASE = Path("outputs/mug_gnn_real")
OUT = BASE / "step148"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]
TASKS = ["first_deny", "first_query"]

MODES = [
    "TextTime",
    "TextTimeParent",
    "GraphReal",
    "GraphShuffled"
]

MAX_FEATURES = 1024
HIDDEN = 64
EPOCHS = 100
PATIENCE = 15
LR = 0.002

torch.set_num_threads(4)

print("=" * 80)
print("STEP 148 — GRAPH NECESSITY")
print("=" * 80)


def read(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


gold = read(BASE / "step145/first_stance_gold.csv")
nodes = read(BASE / "step145/real_nodes.csv")
edges = read(BASE / "step145/real_edges.csv")
summary = read(BASE / "step146/eligible_graph_summary.csv")
mapping = read(BASE / "step147/thread_event_mapping.csv")

# Official Test remains untouched.
gold = gold[gold["split"] == "train"].copy()

tids = set(gold["thread_id"])

nodes = nodes[nodes["thread_id"].isin(tids)].copy()
edges = edges[edges["thread_id"].isin(tids)].copy()
summary = summary[summary["thread_id"].isin(tids)].copy()
mapping = mapping[mapping["thread_id"].isin(tids)].copy()

assert len(tids) == 184
assert len(gold) == 368
assert mapping["thread_id"].nunique() == 184
assert len(mapping) == 184

event_map = dict(zip(
    mapping["thread_id"],
    mapping["event_id"]
))

depth_map = dict(zip(
    summary["thread_id"],
    summary["max_depth"].astype(int)
))

assert set(event_map) == tids
assert set(depth_map) == tids

events = sorted(set(event_map.values()))
assert len(events) == 8

nodes["parsed_time"] = pd.to_datetime(
    nodes["time_utc"],
    utc=True,
    errors="raise"
)

assert not nodes["parsed_time"].isna().any()

node_groups = {
    tid: g.copy()
    for tid, g in nodes.groupby("thread_id")
}

edge_groups = {
    tid: g.copy()
    for tid, g in edges.groupby("thread_id")
}

gold_lookup = {
    (r["thread_id"], r["task"]): r
    for r in gold.to_dict("records")
}

print("Threads:", len(tids))
print("Gold tasks:", len(gold))
print("Events:", len(events))
print("Event distribution:", dict(Counter(event_map.values())))
print("Depth 1:", sum(v == 1 for v in depth_map.values()))
print("Depth >= 2:", sum(v >= 2 for v in depth_map.values()))
print("Official Test excluded: PASS")

# =====================================================
# GRAPH SHUFFLE
#
# Permute parent assignments among children
# at the same depth, preserving:
# - node identities
# - number of edges
# - node depths
# - parent out-degree
# - connected rooted-tree structure
#
# No parent may occur later than its child.
#
# Original parent-text feature is retained in all
# parent-aware models. Only message-passing topology
# is shuffled in GraphShuffled.
# =====================================================

def shuffle_parents(parent_of, depths, times, rng):

    result = dict(parent_of)

    groups = defaultdict(list)

    for child in parent_of:
        groups[depths[child]].append(child)

    for depth, children in groups.items():

        children = sorted(children)

        if len(children) < 2:
            continue

        original = [
            parent_of[c]
            for c in children
        ]

        if len(set(original)) < 2:
            continue

        best = original.copy()
        best_changed = 0

        for _ in range(64):

            perm = original.copy()
            rng.shuffle(perm)

            if any(
                times[p] > times[c]
                for c, p in zip(children, perm)
            ):
                continue

            changed = sum(
                a != b
                for a, b in zip(original, perm)
            )

            if changed > best_changed:
                best = perm
                best_changed = changed

        for child, parent in zip(children, best):
            result[child] = parent

    assert Counter(result.values()) == Counter(
        parent_of.values()
    )

    assert set(result) == set(parent_of)

    for child, parent in result.items():

        assert depths[parent] + 1 == depths[child]
        assert times[parent] <= times[child]

    changed = sum(
        result[c] != parent_of[c]
        for c in parent_of
    )

    return result, changed


def calculate_depths(root, parents):

    depths = {root: 0}

    def visit(node):

        if node not in depths:
            depths[node] = visit(parents[node]) + 1

        return depths[node]

    for node in parents:
        visit(node)

    return depths


# =====================================================
# BUILD DATA
# =====================================================

def build_data(thread_ids, vectorizer, seed):

    rng = random.Random(seed)

    texts = []
    times_features = []
    parent_indices = []

    real_edges = []
    shuffled_edges = []

    infos = []
    offset = 0

    for tid in sorted(thread_ids):

        g = node_groups[tid].sort_values(
            ["parsed_time", "node_id"]
        ).reset_index(drop=True)

        ids = g["node_id"].tolist()

        roots = g[g["is_root"] == "1"]

        assert len(roots) == 1

        root = roots.iloc[0]["node_id"]
        root_time = roots.iloc[0]["parsed_time"]

        local = {
            nid: offset + i
            for i, nid in enumerate(ids)
        }

        parent_of = {}

        for e in edge_groups[tid].to_dict("records"):

            child = e["child_id"]
            parent = e["parent_id"]

            assert child not in parent_of
            assert child in local
            assert parent in local

            parent_of[child] = parent

        assert len(parent_of) == len(ids) - 1

        depths = calculate_depths(root, parent_of)

        assert max(depths.values()) == depth_map[tid]

        times = dict(zip(
            g["node_id"],
            g["parsed_time"]
        ))

        shuffled, changed = shuffle_parents(
            parent_of,
            depths,
            times,
            rng
        )

        for target_edges, parents in [
            (real_edges, parent_of),
            (shuffled_edges, shuffled)
        ]:

            for child, parent in parents.items():

                target_edges.append(
                    (local[parent], local[child])
                )

                target_edges.append(
                    (local[child], local[parent])
                )

        candidate_ids = []
        candidates = []

        for i, row in g.iterrows():

            nid = row["node_id"]

            texts.append(row["text"])

            elapsed = (
                row["parsed_time"] - root_time
            ).total_seconds()

            assert elapsed >= 0

            times_features.append([
                np.log1p(elapsed / 60) / 15,
                i / max(1, len(g) - 1)
            ])

            if nid == root:

                parent_indices.append(-1)

            else:

                parent_indices.append(
                    local[parent_of[nid]]
                )

                candidate_ids.append(nid)
                candidates.append(local[nid])

        assert candidates

        targets = []

        for task in TASKS:

            target = gold_lookup[(tid, task)]

            if target["has_target"] == "1":

                assert target["gold_node_id"] in candidate_ids

                targets.append(
                    candidate_ids.index(
                        target["gold_node_id"]
                    )
                )

            else:
                targets.append(-1)

        infos.append({
            "thread_id": tid,
            "event_id": event_map[tid],
            "depth": depth_map[tid],
            "candidate_ids": candidate_ids,
            "candidates": candidates,
            "targets": targets,
            "changed_edges": changed,
            "total_edges": len(parent_of)
        })

        offset += len(ids)

    text = torch.tensor(
        vectorizer.transform(texts).toarray(),
        dtype=torch.float32
    )

    time = torch.tensor(
        np.asarray(times_features),
        dtype=torch.float32
    )

    parent_text = torch.zeros_like(text)

    for i, p in enumerate(parent_indices):
        if p >= 0:
            parent_text[i] = text[p]

    def make_edge_tensor(values):

        return torch.tensor(
            values,
            dtype=torch.long
        ).reshape(-1, 2).T.contiguous()

    max_n = max(
        len(x["candidates"])
        for x in infos
    )

    indices = torch.zeros(
        len(infos), max_n,
        dtype=torch.long
    )

    mask = torch.zeros(
        len(infos), max_n,
        dtype=torch.bool
    )

    targets = torch.full(
        (len(infos), 2),
        -1,
        dtype=torch.long
    )

    for i, info in enumerate(infos):

        n = len(info["candidates"])

        indices[i, :n] = torch.tensor(
            info["candidates"]
        )

        mask[i, :n] = True

        targets[i] = torch.tensor(
            info["targets"]
        )

    return {
        "text": text,
        "time": time,
        "parent": parent_text,
        "real_edges": make_edge_tensor(real_edges),
        "shuffled_edges": make_edge_tensor(shuffled_edges),
        "indices": indices,
        "mask": mask,
        "targets": targets,
        "info": infos
    }


# =====================================================
# MODEL
# =====================================================

class SAGE(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.self_linear = nn.Linear(dim, dim)
        self.neighbor_linear = nn.Linear(dim, dim)

    def forward(self, x, edges):

        src, dst = edges

        aggregate = torch.zeros_like(x)

        aggregate.index_add_(
            0, dst, x[src]
        )

        degree = torch.zeros(
            len(x),
            dtype=x.dtype
        )

        degree.index_add_(
            0,
            dst,
            torch.ones(
                len(dst),
                dtype=x.dtype
            )
        )

        aggregate = aggregate / (
            degree.clamp(min=1).unsqueeze(1)
        )

        return (
            self.self_linear(x)
            + self.neighbor_linear(aggregate)
        )


class Model(nn.Module):

    def __init__(self, mode, text_dim):

        super().__init__()

        self.mode = mode

        input_dim = text_dim + 2

        if mode != "TextTime":
            input_dim += text_dim

        self.encoder = nn.Linear(
            input_dim,
            HIDDEN
        )

        self.dropout = nn.Dropout(0.25)

        if mode.startswith("Graph"):

            self.layer1 = SAGE(HIDDEN)
            self.layer2 = SAGE(HIDDEN)

        # Separate localization and detection heads.
        self.rank_head = nn.Linear(HIDDEN, 2)

        self.detect_head = nn.Sequential(
            nn.Linear(HIDDEN * 2, HIDDEN),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(HIDDEN, 2)
        )

    def forward(self, data):

        features = [
            data["text"],
            data["time"]
        ]

        if self.mode != "TextTime":

            features.append(data["parent"])

        h = self.dropout(
            F.relu(
                self.encoder(
                    torch.cat(features, dim=1)
                )
            )
        )

        if self.mode.startswith("Graph"):

            edge_key = (
                "real_edges"
                if self.mode == "GraphReal"
                else "shuffled_edges"
            )

            edge_index = data[edge_key]

            h = h + self.dropout(
                F.relu(
                    self.layer1(h, edge_index)
                )
            )

            h = h + self.dropout(
                F.relu(
                    self.layer2(h, edge_index)
                )
            )

        candidate_h = h[data["indices"]]

        mask = data["mask"].unsqueeze(-1)

        mean_h = (
            (candidate_h * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

        max_h = candidate_h.masked_fill(
            ~mask,
            -1e9
        ).max(dim=1).values

        detection = self.detect_head(
            torch.cat(
                [mean_h, max_h],
                dim=1
            )
        )

        ranking = self.rank_head(
            candidate_h
        ).permute(0, 2, 1)

        ranking = ranking.masked_fill(
            ~data["mask"].unsqueeze(1),
            -1e9
        )

        return detection, ranking


# =====================================================
# TWO-HEAD LOSS
# =====================================================

def model_loss(model, data):

    detect, rank = model(data)

    targets = data["targets"]
    positive = targets >= 0

    detection_loss = F.binary_cross_entropy_with_logits(
        detect,
        positive.float()
    )

    if positive.any():

        localization_loss = F.cross_entropy(
            rank[positive],
            targets[positive]
        )

    else:

        localization_loss = detection_loss * 0

    total = detection_loss + localization_loss

    return total


# =====================================================
# TRAINING AND DEV-ONLY THRESHOLD
# =====================================================

def train_model(mode, train, dev, seed):

    torch.manual_seed(seed)

    model = Model(
        mode,
        train["text"].shape[1]
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    best = None
    best_loss = float("inf")
    best_epoch = 0
    stale = 0

    for epoch in range(1, EPOCHS + 1):

        model.train()
        optimizer.zero_grad()

        loss = model_loss(model, train)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            5
        )

        optimizer.step()

        model.eval()

        with torch.no_grad():

            val_loss = model_loss(
                model, dev
            ).item()

        if val_loss < best_loss - 1e-6:

            best_loss = val_loss
            best_epoch = epoch

            best = copy.deepcopy(
                model.state_dict()
            )

            stale = 0

        else:

            stale += 1

        if stale >= PATIENCE:
            break

    assert best is not None

    model.load_state_dict(best)
    model.eval()

    # Dev-only threshold search.
    # A common detection threshold is used for both tasks.
    with torch.no_grad():

        detect, _ = model(dev)

        probs = torch.sigmoid(
            detect
        ).numpy().ravel()

        labels = (
            dev["targets"].numpy().ravel() >= 0
        ).astype(int)

    thresholds = np.linspace(
        0.05, 0.95, 19
    )

    if len(set(labels)) == 2:

        threshold = max(
            thresholds,
            key=lambda t: (
                balanced_accuracy_score(
                    labels,
                    (probs >= t).astype(int)
                ),
                -abs(t - 0.5)
            )
        )

    else:
        threshold = 0.5

    return model, float(threshold), best_epoch


# =====================================================
# EVALUATION
# =====================================================

def evaluate(model, data, threshold, fold, seed, mode):

    model.eval()

    with torch.no_grad():

        detection, ranking = model(data)

        probabilities = torch.sigmoid(
            detection
        ).numpy()

        ranking = ranking.numpy()

    rows = []

    for i, info in enumerate(data["info"]):

        n = len(info["candidates"])

        for j, task in enumerate(TASKS):

            target = info["targets"][j]

            order = sorted(
                range(n),
                key=lambda k: (
                    -float(ranking[i, j, k]),
                    info["candidate_ids"][k]
                )
            )

            pred_positive = (
                probabilities[i, j] >= threshold
            )

            pred = order[0] if pred_positive else -1

            rank = (
                order.index(target) + 1
                if target >= 0
                else np.nan
            )

            rows.append({
                "fold": fold,
                "seed": seed,
                "model": mode,
                "thread_id": info["thread_id"],
                "event_id": info["event_id"],
                "task": task,
                "depth": info["depth"],
                "candidate_count": n,
                "changed_edges": info["changed_edges"],
                "total_edges": info["total_edges"],
                "has_target": int(target >= 0),
                "pred_has_target": int(pred_positive),
                "probability": float(probabilities[i, j]),
                "threshold": threshold,
                "rank": rank,
                "exact": int(pred == target),
                "gold_node_id": (
                    info["candidate_ids"][target]
                    if target >= 0 else ""
                ),
                "pred_node_id": (
                    info["candidate_ids"][pred]
                    if pred >= 0 else ""
                )
            })

    return rows


def metrics(g):

    pos = g[g["has_target"] == 1]

    y = g["has_target"].to_numpy()
    pred = g["pred_has_target"].to_numpy()

    return {
        "tasks": len(g),
        "positive_tasks": len(pos),

        "Hits@1": (
            (pos["rank"] <= 1).mean()
            if len(pos) else np.nan
        ),

        "Hits@3": (
            (pos["rank"] <= 3).mean()
            if len(pos) else np.nan
        ),

        "MRR": (
            (1 / pos["rank"]).mean()
            if len(pos) else np.nan
        ),

        "positive_exact": (
            pos["exact"].mean()
            if len(pos) else np.nan
        ),

        "accuracy": g["exact"].mean(),

        "event_f1": f1_score(
            y, pred, zero_division=0
        ),

        "no_event_f1": f1_score(
            1-y, 1-pred, zero_division=0
        ),

        "predicted_positive_rate": pred.mean()
    }


# =====================================================
# LEAVE-ONE-EVENT-OUT
# =====================================================

all_rows = []
split_audit = []
shuffle_audit = []

for fold, test_event in enumerate(events):

    # Pick next event cyclically, using event names only.
    dev_event = events[(fold + 1) % len(events)]

    train_events = set(events) - {
        test_event, dev_event
    }

    train_ids = {
        tid for tid in tids
        if event_map[tid] in train_events
    }

    dev_ids = {
        tid for tid in tids
        if event_map[tid] == dev_event
    }

    test_ids = {
        tid for tid in tids
        if event_map[tid] == test_event
    }

    assert not train_ids & dev_ids
    assert not train_ids & test_ids
    assert not dev_ids & test_ids

    assert train_ids | dev_ids | test_ids == tids

    split_audit.append({
        "fold": fold,
        "train_events": sorted(train_events),
        "dev_event": dev_event,
        "test_event": test_event,
        "train_threads": len(train_ids),
        "dev_threads": len(dev_ids),
        "test_threads": len(test_ids)
    })

    print("\n" + "=" * 80)
    print("FOLD", fold + 1, "/", len(events))
    print("TEST EVENT:", test_event)
    print("DEV EVENT:", dev_event)
    print(
        "Train/Dev/Test:",
        len(train_ids),
        len(dev_ids),
        len(test_ids)
    )
    print(
        "Deep Test Threads:",
        sum(depth_map[t] >= 2 for t in test_ids)
    )

    # Fit text features exclusively on fold training data.
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        sublinear_tf=True,
        dtype=np.float32
    )

    vectorizer.fit(
        nodes[
            nodes["thread_id"].isin(train_ids)
        ]["text"].tolist()
    )

    for seed in SEEDS:

        train = build_data(
            train_ids, vectorizer, seed
        )

        dev = build_data(
            dev_ids, vectorizer, seed + 1000
        )

        test = build_data(
            test_ids, vectorizer, seed + 2000
        )

        for split_name, data in [
            ("train", train),
            ("dev", dev),
            ("test", test)
        ]:

            for info in data["info"]:

                shuffle_audit.append({
                    "fold": fold,
                    "seed": seed,
                    "split": split_name,
                    "thread_id": info["thread_id"],
                    "depth": info["depth"],
                    "changed_edges": info["changed_edges"],
                    "total_edges": info["total_edges"]
                })

        changed_graphs = sum(
            x["changed_edges"] > 0
            for x in test["info"]
        )

        print(
            "\nSEED:", seed,
            "| Changed test graphs:", changed_graphs
        )

        for mode in MODES:

            model, threshold, epoch = train_model(
                mode,
                train,
                dev,
                seed
            )

            rows = evaluate(
                model,
                test,
                threshold,
                fold,
                seed,
                mode
            )

            all_rows.extend(rows)

            m = metrics(pd.DataFrame(rows))

            print(
                f"{mode:20s} "
                f"epoch={epoch:3d} "
                f"threshold={threshold:.2f} "
                f"Hits@1={m['Hits@1']:.4f} "
                f"MRR={m['MRR']:.4f} "
                f"EventF1={m['event_f1']:.4f}"
            )

        # Save progress after every seed.
        pd.DataFrame(all_rows).to_csv(
            OUT / "all_predictions.csv",
            index=False
        )


# =====================================================
# COMPLETE EVALUATION
# =====================================================

df = pd.DataFrame(all_rows)

assert not df.duplicated([
    "seed", "model", "thread_id", "task"
]).any()

assert len(df) == (
    len(SEEDS) * len(MODES) * len(gold)
)

for (seed, mode), group in df.groupby(
    ["seed", "model"]
):

    assert len(group) == 368
    assert group["thread_id"].nunique() == 184

reports = []

for (seed, mode), g in df.groupby(
    ["seed", "model"]
):

    subsets = {
        "ALL": g,

        "DEPTH_1": g[
            g["depth"] == 1
        ],

        "DEPTH_GE_2": g[
            g["depth"] >= 2
        ],

        "DEPTH_GE_3": g[
            g["depth"] >= 3
        ],

        "SHUFFLE_CHANGED": g[
            g["changed_edges"] > 0
        ]
    }

    for subset, sub in subsets.items():

        if sub.empty:
            continue

        for task in ["ALL"] + TASKS:

            selected = (
                sub
                if task == "ALL"
                else sub[sub["task"] == task]
            )

            if selected.empty:
                continue

            reports.append({
                "seed": seed,
                "model": mode,
                "subset": subset,
                "task": task,
                **metrics(selected)
            })

report = pd.DataFrame(reports)

report.to_csv(
    OUT / "metrics_by_seed.csv",
    index=False
)

metric_columns = [
    "tasks",
    "positive_tasks",
    "Hits@1",
    "Hits@3",
    "MRR",
    "positive_exact",
    "accuracy",
    "event_f1",
    "no_event_f1",
    "predicted_positive_rate"
]

mean_report = report.groupby(
    ["model", "subset", "task"]
)[metric_columns].mean().reset_index()

std_report = report.groupby(
    ["model", "subset", "task"]
)[metric_columns].std().reset_index()

mean_report.to_csv(
    OUT / "mean_metrics.csv",
    index=False
)

std_report.to_csv(
    OUT / "std_metrics.csv",
    index=False
)

shuffle_df = pd.DataFrame(shuffle_audit)

shuffle_df.to_csv(
    OUT / "shuffle_audit.csv",
    index=False
)

shuffle_test = shuffle_df[
    shuffle_df["split"] == "test"
]

print("\n" + "=" * 100)
print("SHUFFLE AUDIT")
print("=" * 100)

for seed, g in shuffle_test.groupby("seed"):

    deep = g[g["depth"] >= 2]

    print(
        "Seed:", seed,
        "| Deep threads:", len(deep),
        "| Actually changed:",
        int((deep["changed_edges"] > 0).sum()),
        "| Changed edges:",
        int(deep["changed_edges"].sum())
    )

display = [
    "model",
    "tasks",
    "positive_tasks",
    "Hits@1",
    "Hits@3",
    "MRR",
    "positive_exact",
    "event_f1",
    "no_event_f1",
    "predicted_positive_rate"
]

for subset in [
    "ALL",
    "DEPTH_1",
    "DEPTH_GE_2",
    "DEPTH_GE_3",
    "SHUFFLE_CHANGED"
]:

    selected = mean_report[
        (mean_report["subset"] == subset)
        & (mean_report["task"] == "ALL")
    ]

    print("\n" + "=" * 110)
    print("MEAN RESULTS:", subset)
    print("=" * 110)

    if selected.empty:
        print("No eligible examples")
        continue

    print(
        selected[display]
        .round(4)
        .to_string(index=False)
    )


# =====================================================
# PAIRED GRAPH COMPARISON
# =====================================================

paired = df[
    (df["model"].isin([
        "GraphReal",
        "GraphShuffled"
    ]))
    & (df["has_target"] == 1)
    & (df["depth"] >= 2)
    & (df["changed_edges"] > 0)
].pivot(
    index=[
        "seed",
        "event_id",
        "thread_id",
        "task"
    ],
    columns="model",
    values="rank"
).dropna().reset_index()

if not paired.empty:

    paired["delta_hits1"] = (
        (paired["GraphReal"] == 1).astype(float)
        - (paired["GraphShuffled"] == 1).astype(float)
    )

    paired["delta_mrr"] = (
        1 / paired["GraphReal"]
        - 1 / paired["GraphShuffled"]
    )

    paired.to_csv(
        OUT / "paired_graph_comparison.csv",
        index=False
    )

    print("\n========== PAIRED GRAPH COMPARISON ==========")

    print(
        "Unique paired positive tasks:",
        paired[[
            "thread_id", "task"
        ]].drop_duplicates().shape[0]
    )

    print(
        paired.groupby("seed")[
            ["delta_hits1", "delta_mrr"]
        ].mean().round(4)
    )

    print(
        "Mean Delta Hits@1:",
        paired.groupby("seed")[
            "delta_hits1"
        ].mean().mean()
    )

    print(
        "Mean Delta MRR:",
        paired.groupby("seed")[
            "delta_mrr"
        ].mean().mean()
    )

else:

    print("[WARNING] No valid changed positive graphs")


audit = {
    "threads": len(tids),
    "unique_gold_tasks": len(gold),
    "events": len(events),
    "folds": len(events),
    "seeds": SEEDS,
    "models": MODES,
    "official_test_excluded": True,
    "event_group_overlap_per_fold": 0,
    "tfidf_fit": "FOLD_TRAIN_ONLY",
    "threshold_selection": "DEV_ONLY",
    "gold_features": False,
    "stance_features": False,
    "shuffle_preserves_depth": True,
    "shuffle_preserves_parent_outdegree": True,
    "shuffle_preserves_time_order": True,
    "parent_text_fixed_during_shuffle": True,
    "task_scope": "RETROSPECTIVE_LOCALIZATION",
    "evaluation_scope": "EXPLORATORY_EVENT_HELD_OUT",
    "prediction_rows": len(df),
    "fold_details": split_audit
}

with open(
    OUT / "step148_audit.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(audit, f, indent=2)

print("\n========== FINAL AUDIT ==========")
print(json.dumps(audit, indent=2))

print("\nOUTPUT:", OUT)
print("[DONE] STEP 148")
