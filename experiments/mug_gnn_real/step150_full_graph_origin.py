import json
import copy
import hashlib
import random
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    average_precision_score
)

# ============================================================
# CONFIGURATION
# ============================================================

BASE = Path("outputs/mug_gnn_real")
SOURCE = BASE / "step149/controlled_cases.jsonl"
OUT = BASE / "step150"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]

HIDDEN = 32
EPOCHS = 100
LR = 0.003

MODES = [
    "NodeOnly",
    "ParentOnly",
    "GlobalBag",
    "PathGRU",
    "EdgeGNN_2",
    "EdgeGNN_4",
    "EdgeGNN_6"
]

ROLES = [
    "BG",
    "ROOT_OLD",
    "EVIDENCE_OLD",
    "EVIDENCE_NEW",
    "CLAIM_NEW"
]

ROLE_ID = {
    role: i for i, role in enumerate(ROLES)
}

ROLE_TEXT = {
    "ROOT_OLD": "Initial claim: the reported value is 100.",
    "EVIDENCE_OLD": "Supporting record: the value is 100.",
    "EVIDENCE_NEW": "Supporting record: the value is 200.",
    "CLAIM_NEW": "The reported value is 200."
}

torch.set_num_threads(4)

print("=" * 80)
print("STEP 150 — FULL GRAPH UNSUPPORTED ORIGIN")
print("=" * 80)


def save_json(name, data):

    with (OUT / name).open("w", encoding="utf-8") as f:

        json.dump(
            data, f,
            ensure_ascii=False,
            indent=2
        )


def stable_seed(value):

    return int(
        hashlib.sha256(
            str(value).encode()
        ).hexdigest()[:8],
        16
    )


# ============================================================
# PART 1 — LOAD STEP 149
# ============================================================

assert SOURCE.is_file(), f"Missing: {SOURCE}"

with SOURCE.open(encoding="utf-8") as f:

    original_cases = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

assert original_cases

# Use original real topologies only.
# Evidence-swap A is sufficient as the base motif.
# This avoids duplicating the same motif through
# both Step 149 intervention protocols.

base_cases = [
    c for c in original_cases
    if c["protocol"] == "EVIDENCE_SWAP"
    and c["variant"] == "A"
    and c["graph_is_original"]
]

print("Step149 cases:", len(original_cases))
print("Original topology base motifs:", len(base_cases))

assert base_cases


# ============================================================
# PART 2 — GRAPH UTILITIES
# ============================================================

def ancestors(node, parent):

    path = []
    visited = {node}

    while node in parent:

        node = parent[node]

        assert node not in visited

        visited.add(node)
        path.append(node)

    return path


def descendants(node, parent):

    children = defaultdict(list)

    for c, p in parent.items():

        children[p].append(c)

    result = []
    queue = list(children[node])

    while queue:

        current = queue.pop(0)

        result.append(current)

        queue.extend(children[current])

    return result


def node_order(case, node):

    return (
        case["timestamps"][node],
        node
    )


# ============================================================
# PART 3 — DEFINE UNSUPPORTED STATE AND ORIGIN
#
# Supported:
#   CLAIM_NEW has EVIDENCE_NEW on its ancestor path.
#
# Unsupported origin:
#   CLAIM_NEW has no supporting evidence and
#   no earlier unsupported CLAIM_NEW ancestor.
#
# Propagation:
#   CLAIM_NEW is unsupported but repeats an
#   earlier unsupported claim on its path.
#
# These are controlled experimental definitions.
# ============================================================

def derive_labels(case):

    parent = case["parent"]
    roles = case["roles"]

    unsupported = set()

    for n in case["node_ids"]:

        if roles[n] != "CLAIM_NEW":
            continue

        path = ancestors(n, parent)

        supported = any(
            roles[a] == "EVIDENCE_NEW"
            for a in path
        )

        if not supported:
            unsupported.add(n)

    origins = set()
    propagation = set()

    for n in unsupported:

        path = ancestors(n, parent)

        if any(
            a in unsupported
            for a in path
        ):

            propagation.add(n)

        else:

            origins.add(n)

    first = (
        min(
            origins,
            key=lambda n: node_order(case, n)
        )
        if origins else None
    )

    return origins, propagation, first


# ============================================================
# PART 4 — GENERATE DIFFICULT FULL-GRAPH CASES
# ============================================================

records = []
generation_audit = []

for base in base_cases:

    root = base["root_id"]
    ids = base["node_ids"]
    parent = base["parent"]

    c1, c2 = base["candidates"]

    anchor_pool = set(base["anchor_nodes"])

    assert c1 != c2
    assert len(anchor_pool) == 2

    # Recover actual candidate-anchor alignment.
    # Candidate order was randomized in Step149.

    path1 = set(ancestors(c1, parent))
    path2 = set(ancestors(c2, parent))

    matched1 = path1 & anchor_pool
    matched2 = path2 & anchor_pool

    assert len(matched1) == 1, (
        f"Candidate 1 anchor ambiguity: "
        f"{base['pair_id']} {matched1}"
    )

    assert len(matched2) == 1, (
        f"Candidate 2 anchor ambiguity: "
        f"{base['pair_id']} {matched2}"
    )

    a1 = next(iter(matched1))
    a2 = next(iter(matched2))

    assert a1 != a2

    assert a1 in path1
    assert a2 in path2

    assert a1 not in path2
    assert a2 not in path1

    # Check exact evidence distances.

    assert (
        ancestors(c1, parent).index(a1) + 1
        == base["evidence_hops"]
    )

    assert (
        ancestors(c2, parent).index(a2) + 1
        == base["evidence_hops"]
    )

    # Four matched variants:
    # NONE : both branches supported
    # ONE_A: only first branch unsupported
    # ONE_B: only second branch unsupported
    # TWO  : both branches unsupported

    configurations = {
        "NONE": (
            "EVIDENCE_NEW",
            "EVIDENCE_NEW"
        ),
        "ONE_A": (
            "EVIDENCE_OLD",
            "EVIDENCE_NEW"
        ),
        "ONE_B": (
            "EVIDENCE_NEW",
            "EVIDENCE_OLD"
        ),
        "TWO": (
            "EVIDENCE_OLD",
            "EVIDENCE_OLD"
        )
    }

    # Propagation is injected symmetrically into
    # descendants, wherever the original graph permits.
    #
    # This prevents propagation count from directly
    # revealing whether the source is supported.

    propagation_nodes = set()

    for c in [c1, c2]:

        available = [
            n for n in descendants(c, parent)
            if base["roles"][n] == "BG"
        ]

        available.sort(
            key=lambda n: node_order(base, n)
        )

        propagation_nodes.update(
            available[:3]
        )

    for scenario, evidence_roles in (
        configurations.items()
    ):

        case = copy.deepcopy(base)

        case["family_id"] = base["pair_id"]

        case["case_id"] = (
            base["pair_id"]
            + "_"
            + scenario
        )

        case["scenario"] = scenario

        case["roles"][a1] = evidence_roles[0]
        case["roles"][a2] = evidence_roles[1]

        for n in propagation_nodes:

            case["roles"][n] = "CLAIM_NEW"

        # Full graph search: every non-root node.
        case["candidates"] = [
            n for n in ids
            if n != root
        ]

        # Keep all variants of the same family in
        # identical candidate ordering.

        rng = random.Random(
            stable_seed(case["family_id"])
        )

        rng.shuffle(case["candidates"])

        origins, propagation, first = (
            derive_labels(case)
        )

        expected_count = {
            "NONE": 0,
            "ONE_A": 1,
            "ONE_B": 1,
            "TWO": 2
        }[scenario]

        assert len(origins) == expected_count

        # Independent construction check.
        expected_origins = {
            "NONE": set(),
            "ONE_A": {c1},
            "ONE_B": {c2},
            "TWO": {c1, c2}
        }[scenario]

        if origins != expected_origins:

            print("\n========== GOLD MISMATCH ==========")
            print("Family:", base["pair_id"])
            print("Scenario:", scenario)
            print("Candidate 1:", c1)
            print("Candidate 2:", c2)
            print("Anchor 1:", a1)
            print("Anchor 2:", a2)
            print("Anchor 1 role:", case["roles"][a1])
            print("Anchor 2 role:", case["roles"][a2])
            print("Expected origins:", expected_origins)
            print("Derived origins:", origins)
            print("Propagation:", propagation)

            for node in [c1, c2]:

                print("Candidate:", node)

                print("Ancestor path:", [
                    (a, case["roles"][a])
                    for a in ancestors(node, parent)
                ])

            raise AssertionError(
                "Controlled Ground Truth mismatch"
            )

        assert not origins & propagation

        case["gold_origins"] = sorted(origins)

        case["gold_propagation"] = sorted(
            propagation
        )

        case["gold_first_origin"] = first

        case["gold_origin_count"] = len(origins)

        case["controlled_text"] = {

            n: ROLE_TEXT.get(
                case["roles"][n],
                case["original_text"][n]
            )

            for n in ids
        }

        # Every graph edge remains original.
        assert case["parent"] == base["parent"]

        # Remove obsolete Step149 answer fields.
        # They must never enter Step150 models.

        for key in [
            "gold_node_id",
            "gold_edge",
            "anchor_nodes",
            "variant"
        ]:

            case.pop(key, None)

        records.append(case)

        generation_audit.append({
            "case_id": case["case_id"],
            "family_id": case["family_id"],
            "event_id": case["event_id"],
            "thread_id": case["thread_id"],
            "scenario": scenario,
            "nodes": len(ids),
            "candidates": len(case["candidates"]),
            "gold_origins": len(origins),
            "gold_propagation": len(propagation),
            "has_propagation": int(
                bool(propagation)
            ),
            "original_topology": True
        })


assert records

assert len({
    c["case_id"] for c in records
}) == len(records)

assert len(records) == len(base_cases) * 4

with (OUT / "full_graph_cases.jsonl").open(
    "w", encoding="utf-8"
) as f:

    for case in records:

        f.write(
            json.dumps(
                case,
                ensure_ascii=False
            ) + "\n"
        )

generation_df = pd.DataFrame(
    generation_audit
)

generation_df.to_csv(
    OUT / "generation_audit.csv",
    index=False
)

events = sorted({
    c["event_id"] for c in records
})

assert len(events) >= 3

dataset_audit = {
    "base_motifs": len(base_cases),
    "cases": len(records),
    "source_threads": len({
        c["thread_id"] for c in records
    }),
    "events": len(events),
    "scenarios": dict(Counter(
        c["scenario"] for c in records
    )),
    "cases_with_propagation": int(
        generation_df["has_propagation"].sum()
    ),
    "total_candidate_instances": int(
        generation_df["candidates"].sum()
    ),
    "mean_candidates": float(
        generation_df["candidates"].mean()
    ),
    "max_candidates": int(
        generation_df["candidates"].max()
    ),
    "all_graphs_original": True,
    "scope": "CONTROLLED_STRUCTURED_INPUT",
    "natural_language_extraction": False
}

save_json(
    "dataset_audit.json",
    dataset_audit
)

print("\n========== DATASET AUDIT ==========")
print(json.dumps(dataset_audit, indent=2))


# ============================================================
# PART 5 — BUILD MODEL INPUT
#
# Model receives:
#   node role features
#   graph edges (graph models)
#   ancestor paths (PathGRU)
#
# Model never receives:
#   gold IDs
#   scenario
#   origin counts
#   evidence hop number
#   original stance labels
#   event ID
# ============================================================

def build_batch(cases):

    xs = []
    edge_list = []

    parent_indices = []
    path_indices = []

    candidate_indices = []
    target_labels = []
    graph_indices = []
    graph_bags = []

    meta = []
    offset = 0

    for gi, case in enumerate(cases):

        ids = case["node_ids"]
        parent = case["parent"]

        local = {
            n: offset + i
            for i, n in enumerate(ids)
        }

        counts = np.zeros(
            len(ROLES),
            dtype=np.float32
        )

        for n in ids:

            role = case["roles"][n]

            x = np.zeros(
                len(ROLES),
                dtype=np.float32
            )

            x[ROLE_ID[role]] = 1

            xs.append(x)
            counts += x

            p = parent.get(n)

            if p is None:

                parent_indices.append(-1)

            else:

                parent_indices.append(local[p])

                edge_list.append(
                    (local[p], local[n])
                )

        graph_bags.append(counts / len(ids))

        start = len(candidate_indices)

        for n in case["candidates"]:

            candidate_indices.append(local[n])

            graph_indices.append(gi)

            # 0 = neither origin nor propagation
            # 1 = unsupported origin
            # 2 = unsupported propagation

            if n in case["gold_origins"]:

                target_labels.append(1)

            elif n in case["gold_propagation"]:

                target_labels.append(2)

            else:

                target_labels.append(0)

            path = list(reversed(
                ancestors(n, parent)
            )) + [n]

            path_indices.append([
                local[a] for a in path
            ])

        meta.append({
            "case": case,
            "start": start,
            "end": len(candidate_indices)
        })

        offset += len(ids)

    x = torch.tensor(
        np.asarray(xs),
        dtype=torch.float32
    )

    p_x = torch.zeros_like(x)

    for i, p in enumerate(parent_indices):

        if p >= 0:

            p_x[i] = x[p]

    max_path = max(
        len(p) for p in path_indices
    )

    paths = torch.zeros(
        len(path_indices),
        max_path,
        dtype=torch.long
    )

    lengths = []

    for i, path in enumerate(path_indices):

        paths[i, :len(path)] = torch.tensor(path)

        lengths.append(len(path))

    return {
        "x": x,
        "parent_x": p_x,
        "edges": torch.tensor(
            edge_list,
            dtype=torch.long
        ).reshape(-1, 2).T.contiguous(),
        "candidate_indices": torch.tensor(
            candidate_indices,
            dtype=torch.long
        ),
        "target": torch.tensor(
            target_labels,
            dtype=torch.long
        ),
        "graph_indices": torch.tensor(
            graph_indices,
            dtype=torch.long
        ),
        "bag": torch.tensor(
            np.asarray(graph_bags),
            dtype=torch.float32
        ),
        "paths": paths,
        "path_lengths": torch.tensor(
            lengths,
            dtype=torch.long
        ),
        "meta": meta
    }


# ============================================================
# PART 6 — EDGE-AWARE MESSAGE PASSING
# ============================================================

class EdgeLayer(nn.Module):

    def __init__(self):

        super().__init__()

        self.message = nn.Sequential(
            nn.Linear(HIDDEN * 4, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN)
        )

        self.update = nn.Sequential(
            nn.Linear(HIDDEN * 2, HIDDEN),
            nn.ReLU()
        )

        self.norm = nn.LayerNorm(HIDDEN)

    def forward(self, h, edges):

        src, dst = edges

        p = h[src]
        c = h[dst]

        relation = torch.cat([
            p,
            c,
            torch.abs(p - c),
            p * c
        ], dim=-1)

        msg = self.message(relation)

        aggregate = torch.zeros_like(h)

        aggregate.index_add_(
            0, dst, msg
        )

        degree = torch.zeros(
            len(h),
            dtype=h.dtype
        )

        degree.index_add_(
            0,
            dst,
            torch.ones(
                len(dst),
                dtype=h.dtype
            )
        )

        aggregate = aggregate / (
            degree.clamp(min=1).unsqueeze(1)
        )

        updated = self.update(
            torch.cat(
                [h, aggregate],
                dim=-1
            )
        )

        return self.norm(h + updated)


# ============================================================
# PART 7 — MODEL DEFINITIONS
# ============================================================

class OriginModel(nn.Module):

    def __init__(self, mode):

        super().__init__()

        self.mode = mode

        input_dim = len(ROLES)

        if mode in [
            "ParentOnly",
            "GlobalBag"
        ]:

            input_dim *= 2

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, HIDDEN),
            nn.ReLU()
        )

        if mode.startswith("EdgeGNN"):

            layers = int(
                mode.split("_")[-1]
            )

            self.layers = nn.ModuleList([
                EdgeLayer()
                for _ in range(layers)
            ])

        if mode == "PathGRU":

            self.gru = nn.GRU(
                input_size=len(ROLES),
                hidden_size=HIDDEN,
                batch_first=True
            )

        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, 3)
        )

    def forward(self, data):

        x = data["x"]

        idx = data["candidate_indices"]

        if self.mode == "NodeOnly":

            h = self.encoder(x[idx])

        elif self.mode == "ParentOnly":

            h = self.encoder(
                torch.cat([
                    x[idx],
                    data["parent_x"][idx]
                ], dim=-1)
            )

        elif self.mode == "GlobalBag":

            bag = data["bag"][
                data["graph_indices"]
            ]

            h = self.encoder(
                torch.cat(
                    [x[idx], bag],
                    dim=-1
                )
            )

        elif self.mode == "PathGRU":

            sequence = x[data["paths"]]

            packed = nn.utils.rnn.pack_padded_sequence(
                sequence,
                data["path_lengths"].cpu(),
                batch_first=True,
                enforce_sorted=False
            )

            _, h_final = self.gru(packed)

            h = h_final[-1]

        else:

            h_all = self.encoder(x)

            for layer in self.layers:

                h_all = layer(
                    h_all,
                    data["edges"]
                )

            h = h_all[idx]

        return self.classifier(h)


# ============================================================
# PART 8 — TRAINING
#
# Fixed epochs.
# Class weights are derived from training only.
# No test event used for parameter selection.
# ============================================================

def fit_model(mode, batch, seed):

    torch.manual_seed(seed)

    model = OriginModel(mode)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    counts = torch.bincount(
        batch["target"],
        minlength=3
    ).float()

    weights = counts.sum() / (
        counts.clamp(min=1) * 3
    )

    weights = weights.clamp(
        max=30.0
    )

    for epoch in range(EPOCHS):

        model.train()
        optimizer.zero_grad()

        logits = model(batch)

        loss = F.cross_entropy(
            logits,
            batch["target"],
            weight=weights
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            5.0
        )

        optimizer.step()

    model.eval()

    return model, float(loss.item())


# ============================================================
# PART 9 — FULL-GRAPH DECODING
#
# NO_EVENT if no candidate is classified as origin.
# Otherwise predict earliest predicted origin.
#
# Timestamp is used only for deterministic final
# first-origin decoding, not GNN feature learning.
# ============================================================

def evaluate_predictions(
    batch,
    probabilities,
    labels,
    model_name,
    seed
):

    case_rows = []
    node_rows = []

    for item in batch["meta"]:

        case = item["case"]

        start = item["start"]
        end = item["end"]

        candidates = case["candidates"]

        p = probabilities[start:end]
        y = labels[start:end]

        gold_origins = set(
            case["gold_origins"]
        )

        pred_origins = {
            n for n, label in zip(candidates, y)
            if label == 1
        }

        pred_propagation = {
            n for n, label in zip(candidates, y)
            if label == 2
        }

        pred_first = (
            min(
                pred_origins,
                key=lambda n: node_order(case, n)
            )
            if pred_origins else None
        )

        gold_first = case["gold_first_origin"]

        rank_order = sorted(
            range(len(candidates)),
            key=lambda i: (
                -float(p[i, 1]),
                candidates[i]
            )
        )

        rank = None

        if gold_first is not None:

            rank = rank_order.index(
                candidates.index(gold_first)
            ) + 1

        case_rows.append({
            "seed": seed,
            "model": model_name,
            "case_id": case["case_id"],
            "family_id": case["family_id"],
            "thread_id": case["thread_id"],
            "event_id": case["event_id"],
            "scenario": case["scenario"],
            "evidence_hops": case["evidence_hops"],
            "candidate_count": len(candidates),
            "gold_origin_count": len(gold_origins),
            "pred_origin_count": len(pred_origins),
            "has_target": int(bool(gold_origins)),
            "pred_has_target": int(bool(pred_origins)),
            "gold_first": gold_first or "",
            "pred_first": pred_first or "",
            "first_exact": int(
                gold_first == pred_first
            ),
            "origin_set_exact": int(
                gold_origins == pred_origins
            ),
            "propagation_set_exact": int(
                set(case["gold_propagation"])
                == pred_propagation
            ),
            "has_propagation": int(
                bool(case["gold_propagation"])
            ),
            "rank": rank
        })

        for i, n in enumerate(candidates):

            if n in gold_origins:

                target = 1

            elif n in case["gold_propagation"]:

                target = 2

            else:

                target = 0

            node_rows.append({
                "seed": seed,
                "model": model_name,
                "case_id": case["case_id"],
                "thread_id": case["thread_id"],
                "event_id": case["event_id"],
                "scenario": case["scenario"],
                "node_id": n,
                "gold_label": target,
                "pred_label": int(y[i]),
                "origin_probability": float(p[i, 1])
            })

    return case_rows, node_rows


# ============================================================
# PART 10 — EVENT HELD OUT
# ============================================================

all_cases = []
all_nodes = []
fold_audit = []

for fold, test_event in enumerate(events):

    train_cases = [
        c for c in records
        if c["event_id"] != test_event
    ]

    test_cases = [
        c for c in records
        if c["event_id"] == test_event
    ]

    train_threads = {
        c["thread_id"] for c in train_cases
    }

    test_threads = {
        c["thread_id"] for c in test_cases
    }

    train_families = {
        c["family_id"] for c in train_cases
    }

    test_families = {
        c["family_id"] for c in test_cases
    }

    assert not train_threads & test_threads
    assert not train_families & test_families

    train = build_batch(train_cases)
    test = build_batch(test_cases)

    fold_audit.append({
        "fold": fold,
        "test_event": test_event,
        "train_cases": len(train_cases),
        "test_cases": len(test_cases),
        "thread_overlap": 0,
        "family_overlap": 0
    })

    print("\n" + "=" * 80)
    print("FOLD:", fold + 1, "/", len(events))
    print("TEST EVENT:", test_event)
    print("Train cases:", len(train_cases))
    print("Test cases:", len(test_cases))

    for seed in SEEDS:

        # Rule-based path reference.
        # Recompute from graph and roles rather
        # than reading stored labels.

        symbolic_labels = []

        for item in test["meta"]:

            case = item["case"]

            origins, prop, _ = derive_labels(case)

            for n in case["candidates"]:

                symbolic_labels.append(
                    1 if n in origins
                    else 2 if n in prop
                    else 0
                )

        symbolic_labels = np.asarray(
            symbolic_labels
        )

        symbolic_probs = np.eye(3)[
            symbolic_labels
        ]

        cr, nr = evaluate_predictions(
            test,
            symbolic_probs,
            symbolic_labels,
            "SymbolicPath",
            seed
        )

        all_cases.extend(cr)
        all_nodes.extend(nr)

        # Always-NO_EVENT sanity baseline.

        none_labels = np.zeros(
            len(symbolic_labels),
            dtype=int
        )

        cr, nr = evaluate_predictions(
            test,
            np.eye(3)[none_labels],
            none_labels,
            "AlwaysNone",
            seed
        )

        all_cases.extend(cr)
        all_nodes.extend(nr)

        for mode in MODES:

            model, loss = fit_model(
                mode, train, seed
            )

            with torch.no_grad():

                logits = model(test)

                probabilities = torch.softmax(
                    logits, dim=-1
                ).numpy()

                labels = probabilities.argmax(
                    axis=-1
                )

            cr, nr = evaluate_predictions(
                test,
                probabilities,
                labels,
                mode,
                seed
            )

            all_cases.extend(cr)
            all_nodes.extend(nr)

            acc = np.mean([
                r["first_exact"]
                for r in cr
            ])

            set_acc = np.mean([
                r["origin_set_exact"]
                for r in cr
            ])

            print(
                f"seed={seed} "
                f"{mode:15s} "
                f"loss={loss:.4f} "
                f"first_exact={acc:.4f} "
                f"set_exact={set_acc:.4f}"
            )

    pd.DataFrame(all_cases).to_csv(
        OUT / "case_predictions.csv",
        index=False
    )

    pd.DataFrame(all_nodes).to_csv(
        OUT / "node_predictions.csv",
        index=False
    )


# ============================================================
# PART 11 — METRICS
# ============================================================

case_df = pd.DataFrame(all_cases)
node_df = pd.DataFrame(all_nodes)

assert not case_df.duplicated([
    "seed", "model", "case_id"
]).any()

assert not node_df.duplicated([
    "seed", "model", "case_id", "node_id"
]).any()

for (_, _), group in case_df.groupby(
    ["seed", "model"]
):

    assert len(group) == len(records)


def calculate_metrics(c, n):

    positive = c[c["has_target"] == 1]

    negative = c[c["has_target"] == 0]

    origin_y = (
        n["gold_label"] == 1
    ).astype(int)

    origin_pred = (
        n["pred_label"] == 1
    ).astype(int)

    propagation_y = (
        n["gold_label"] == 2
    ).astype(int)

    propagation_pred = (
        n["pred_label"] == 2
    ).astype(int)

    propagation_nodes = n[
        n["gold_label"] == 2
    ]

    return {
        "cases": len(c),
        "positive_cases": len(positive),

        "FirstExact": float(
            c["first_exact"].mean()
        ),

        "PositiveFirstExact": (
            float(
                positive["first_exact"].mean()
            )
            if len(positive) else np.nan
        ),

        "NoEventAccuracy": (
            float(
                negative["first_exact"].mean()
            )
            if len(negative) else np.nan
        ),

        "OriginSetExact": float(
            c["origin_set_exact"].mean()
        ),

        "MRR": (
            float(
                (1 / positive["rank"]).mean()
            )
            if len(positive) else np.nan
        ),

        "OriginPrecision": float(
            precision_score(
                origin_y,
                origin_pred,
                zero_division=0
            )
        ),

        "OriginRecall": float(
            recall_score(
                origin_y,
                origin_pred,
                zero_division=0
            )
        ),

        "OriginF1": float(
            f1_score(
                origin_y,
                origin_pred,
                zero_division=0
            )
        ),

        "OriginAP": (
            float(
                average_precision_score(
                    origin_y,
                    n["origin_probability"]
                )
            )
            if origin_y.sum() else np.nan
        ),

        "PropagationF1": (
            float(
                f1_score(
                    propagation_y,
                    propagation_pred,
                    zero_division=0
                )
            )
            if propagation_y.sum() else np.nan
        ),

        "PropagationAsOriginRate": (
            float(
                (
                    propagation_nodes["pred_label"]
                    == 1
                ).mean()
            )
            if len(propagation_nodes) else np.nan
        ),

        "EventF1": float(
            f1_score(
                c["has_target"],
                c["pred_has_target"],
                zero_division=0
            )
        ),

        "NoEventF1": float(
            f1_score(
                1-c["has_target"],
                1-c["pred_has_target"],
                zero_division=0
            )
        )
    }


metrics = []

for (seed, model), c in case_df.groupby(
    ["seed", "model"]
):

    n = node_df[
        (node_df["seed"] == seed)
        & (node_df["model"] == model)
    ]

    subsets = {
        "ALL": c,
        "NONE": c[c["scenario"] == "NONE"],
        "ONE": c[c["scenario"].isin([
            "ONE_A", "ONE_B"
        ])],
        "TWO": c[c["scenario"] == "TWO"],
        "HAS_PROPAGATION": c[
            c["has_propagation"] == 1
        ]
    }

    for hop in [2, 3, 4]:

        subsets[f"HOP_{hop}"] = c[
            c["evidence_hops"] == hop
        ]

    for subset, sub in subsets.items():

        if sub.empty:
            continue

        selected_nodes = n[
            n["case_id"].isin(sub["case_id"])
        ]

        metrics.append({
            "seed": seed,
            "model": model,
            "subset": subset,
            **calculate_metrics(
                sub, selected_nodes
            )
        })

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    OUT / "metrics_by_seed.csv",
    index=False
)

mean_metrics = metrics_df.groupby([
    "model", "subset"
]).mean(
    numeric_only=True
).drop(
    columns=["seed"]
).reset_index()

std_metrics = metrics_df.groupby([
    "model", "subset"
]).std(
    numeric_only=True
).drop(
    columns=["seed"]
).reset_index()

mean_metrics.to_csv(
    OUT / "mean_metrics.csv",
    index=False
)

std_metrics.to_csv(
    OUT / "std_metrics.csv",
    index=False
)


# ============================================================
# PART 12 — MATCHED FAMILY EVALUATION
#
# All four variants must have the correct origin set.
# ============================================================

family_rows = []

for (seed, model, family), g in (
    case_df.groupby([
        "seed", "model", "family_id"
    ])
):

    assert len(g) == 4

    family_rows.append({
        "seed": seed,
        "model": model,
        "family_id": family,
        "event_id": g["event_id"].iloc[0],
        "thread_id": g["thread_id"].iloc[0],
        "FamilyExact": int(
            g["origin_set_exact"].min() == 1
        )
    })

family_df = pd.DataFrame(family_rows)

family_df.to_csv(
    OUT / "family_predictions.csv",
    index=False
)

family_summary = family_df.groupby([
    "seed", "model"
])["FamilyExact"].mean().reset_index()

family_summary.to_csv(
    OUT / "family_metrics.csv",
    index=False
)


# ============================================================
# PART 13 — FINAL RESULTS
# ============================================================

columns = [
    "model",
    "cases",
    "FirstExact",
    "PositiveFirstExact",
    "NoEventAccuracy",
    "OriginSetExact",
    "OriginF1",
    "OriginAP",
    "PropagationF1",
    "PropagationAsOriginRate"
]

for subset in [
    "ALL",
    "NONE",
    "ONE",
    "TWO",
    "HAS_PROPAGATION",
    "HOP_2",
    "HOP_3",
    "HOP_4"
]:

    print("\n" + "=" * 110)
    print("RESULTS:", subset)
    print("=" * 110)

    selected = mean_metrics[
        mean_metrics["subset"] == subset
    ]

    if selected.empty:

        print("No eligible cases")
        continue

    print(
        selected[columns]
        .round(4)
        .to_string(index=False)
    )

print("\n========== FAMILY EXACT ==========")

print(
    family_summary.groupby(
        "model"
    )["FamilyExact"].agg([
        "mean", "std"
    ]).round(4)
)

symbolic = case_df[
    case_df["model"] == "SymbolicPath"
]

assert symbolic["first_exact"].mean() == 1
assert symbolic["origin_set_exact"].mean() == 1

final_audit = {
    **dataset_audit,
    "seeds": SEEDS,
    "event_held_out": True,
    "folds": len(events),
    "training_epochs_fixed": EPOCHS,
    "all_nonroot_candidates": True,
    "no_event_cases": True,
    "multiple_origin_cases": True,
    "propagation_labels": True,
    "path_gru_baseline": True,
    "gold_as_feature": False,
    "scenario_as_feature": False,
    "original_text_as_model_input": False,
    "test_parameter_selection": False,
    "case_prediction_rows": len(case_df),
    "node_prediction_rows": len(node_df),
    "fold_details": fold_audit
}

save_json(
    "step150_final_audit.json",
    final_audit
)

print("\n========== FINAL AUDIT ==========")

print(json.dumps(final_audit, indent=2))

print("\nOUTPUT:", OUT)
print("[DONE] STEP 150")
