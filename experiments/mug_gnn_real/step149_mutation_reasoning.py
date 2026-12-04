import json
import random
import hashlib
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# CONFIGURATION
# ============================================================

BASE = Path("outputs/mug_gnn_real")
OUT = BASE / "step149"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]

HIDDEN = 32
EPOCHS = 60
LR = 0.003

MAX_PAIRS_PER_THREAD_PER_HOP = 4
HOPS = [2, 3, 4]

torch.set_num_threads(4)

print("=" * 80)
print("STEP 149 — CONTROLLED MUTATION LOCALIZATION")
print("=" * 80)


def read_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


def save_json(name, obj):
    with (OUT / name).open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            obj,
            f,
            indent=2,
            ensure_ascii=False
        )


def stable_seed(value):
    return int(
        hashlib.sha256(
            str(value).encode()
        ).hexdigest()[:8],
        16
    )


# ============================================================
# PART 1 — LOAD EXISTING REAL CONVERSATION GRAPHS
# ============================================================

nodes = read_csv(
    BASE / "step145/real_nodes.csv"
)

edges = read_csv(
    BASE / "step145/real_edges.csv"
)

gold = read_csv(
    BASE / "step145/first_stance_gold.csv"
)

mapping = read_csv(
    BASE / "step147/thread_event_mapping.csv"
)

summary = read_csv(
    BASE / "step146/eligible_graph_summary.csv"
)

# Preserve official Test as a separate historical experiment.
# Controlled benchmark uses only the original training pool.

eligible = set(
    gold.loc[
        gold["split"] == "train",
        "thread_id"
    ]
)

nodes = nodes[
    nodes["thread_id"].isin(eligible)
].copy()

edges = edges[
    edges["thread_id"].isin(eligible)
].copy()

event_map = dict(zip(
    mapping["thread_id"],
    mapping["event_id"]
))

depth_map = dict(zip(
    summary["thread_id"],
    summary["max_depth"].astype(int)
))

nodes["parsed_time"] = pd.to_datetime(
    nodes["time_utc"],
    utc=True,
    errors="raise"
)

assert len(eligible) == 184

assert not nodes["parsed_time"].isna().any()

node_groups = {
    tid: g.copy()
    for tid, g in nodes.groupby("thread_id")
}

edge_groups = {
    tid: g.copy()
    for tid, g in edges.groupby("thread_id")
}

print("\n========== SOURCE DATA ==========")
print("Original training threads:", len(eligible))
print(
    "Deep threads:",
    sum(depth_map[t] >= 2 for t in eligible)
)
print(
    "Depth >= 3:",
    sum(depth_map[t] >= 3 for t in eligible)
)


# ============================================================
# PART 2 — GRAPH UTILITIES
# ============================================================

def ancestor(node, parent, hops):

    for _ in range(hops):

        if node not in parent:
            return None

        node = parent[node]

    return node


def ancestors(node, parent):

    result = []
    visited = {node}

    while node in parent:

        node = parent[node]

        if node in visited:
            raise RuntimeError("Cycle detected")

        visited.add(node)
        result.append(node)

    return result


def calculate_depths(root, parent):

    depths = {root: 0}

    for node in parent:

        path = ancestors(node, parent)

        assert path
        assert path[-1] == root

        depths[node] = len(path)

    return depths


def validate_graph(root, ids, parent, timestamps):

    assert root not in parent
    assert set(parent) == set(ids) - {root}
    assert len(parent) == len(ids) - 1

    for child, p in parent.items():

        assert p in ids
        assert child in ids
        assert child != p

        assert timestamps[p] <= timestamps[child]

    return calculate_depths(root, parent)


# ============================================================
# PART 3 — CONTROLLED CLAIM AND EVIDENCE STATES
#
# These are explicit experimental annotations.
# They are NOT naturally observed evidence judgments.
#
# BG:
#   Background / neutral communication.
#
# ROOT_OLD:
#   Initial claim value = 100.
#
# EVIDENCE_OLD:
#   Branch-local supporting evidence for value 100.
#
# EVIDENCE_NEW:
#   Branch-local supporting evidence for value 200.
#
# CLAIM_NEW:
#   Candidate claim value = 200.
#
# Rule:
#   A candidate is supported only if evidence for
#   value 200 occurs on its ancestor path.
# ============================================================

ROLES = [
    "BG",
    "ROOT_OLD",
    "EVIDENCE_OLD",
    "EVIDENCE_NEW",
    "CLAIM_NEW"
]

ROLE_TO_ID = {
    role: i
    for i, role in enumerate(ROLES)
}

ROLE_TEXT = {
    "ROOT_OLD": "Initial claim: the reported value is 100.",
    "EVIDENCE_OLD": "Supporting record: the value is 100.",
    "EVIDENCE_NEW": "Supporting record: the value is 200.",
    "CLAIM_NEW": "The reported value is 200."
}


def is_supported(node, parent, roles):

    path = ancestors(node, parent)

    return any(
        roles.get(a) == "EVIDENCE_NEW"
        for a in path
    )


def unsupported_candidates(
    candidates,
    parent,
    roles
):

    return [
        c for c in candidates
        if roles[c] == "CLAIM_NEW"
        and not is_supported(c, parent, roles)
    ]


# ============================================================
# PART 4 — BUILD COUNTERFACTUAL PAIRS
#
# Two protocols:
#
# TOPOLOGY_SWAP:
#   Same node content and timestamps.
#   Swap the two candidate incoming edges.
#   Gold must change.
#
# EVIDENCE_SWAP:
#   Same original real graph.
#   Swap evidence placement between branches.
#   Gold must change.
#
# These protocols are reported separately.
# ============================================================

records = []
pair_audit = []

source_coverage = Counter()
hop_coverage = Counter()
protocol_coverage = Counter()

seen_pair_ids = set()


def make_record(
    pair_id,
    variant,
    protocol,
    tid,
    hop,
    root,
    ids,
    timestamps,
    original_text,
    parent,
    roles,
    candidates,
    anchors,
    original_parent
):

    depths = validate_graph(
        root,
        ids,
        parent,
        timestamps
    )

    bad = unsupported_candidates(
        candidates,
        parent,
        roles
    )

    assert len(bad) == 1

    gold_node = bad[0]

    gold_edge = {
        "parent_id": parent[gold_node],
        "child_id": gold_node
    }

    changed_edges = sum(
        parent[c] != original_parent[c]
        for c in parent
    )

    return {
        "pair_id": pair_id,
        "variant": variant,
        "protocol": protocol,
        "thread_id": tid,
        "event_id": event_map[tid],
        "evidence_hops": hop,
        "root_id": root,
        "node_ids": ids,
        "timestamps": timestamps,
        "parent": parent,
        "roles": roles,
        "original_text": original_text,
        "controlled_text": {
            nid: ROLE_TEXT.get(
                roles[nid],
                original_text[nid]
            )
            for nid in ids
        },
        "candidates": candidates,
        "anchor_nodes": anchors,
        "gold_node_id": gold_node,
        "gold_edge": gold_edge,
        "max_depth": max(depths.values()),
        "changed_edges": changed_edges,
        "graph_is_original": (
            changed_edges == 0
        ),
        "scope": (
            "CONTROLLED_BRANCH_LOCAL_EVIDENCE"
        )
    }


for tid in sorted(eligible):

    if depth_map[tid] < 3:
        continue

    g = node_groups[tid].sort_values(
        ["parsed_time", "node_id"]
    ).reset_index(drop=True)

    ids = g["node_id"].tolist()

    roots = g[g["is_root"] == "1"]

    assert len(roots) == 1

    root = roots.iloc[0]["node_id"]

    timestamps = {
        r["node_id"]: r["parsed_time"].timestamp()
        for r in g.to_dict("records")
    }

    original_text = dict(zip(
        g["node_id"],
        g["text"]
    ))

    parent = {}

    for e in edge_groups[tid].to_dict("records"):

        c = e["child_id"]
        p = e["parent_id"]

        assert c not in parent

        parent[c] = p

    depths = validate_graph(
        root,
        ids,
        parent,
        timestamps
    )

    assert max(depths.values()) == depth_map[tid]

    rng = random.Random(stable_seed(tid))

    by_depth = defaultdict(list)

    for node in ids:
        by_depth[depths[node]].append(node)

    for hop in HOPS:

        pool = []

        for depth, candidates_at_depth in by_depth.items():

            # Evidence anchor cannot be the common root.
            if depth < hop + 1:
                continue

            for c1, c2 in combinations(
                sorted(candidates_at_depth), 2
            ):

                p1 = parent[c1]
                p2 = parent[c2]

                if p1 == p2:
                    continue

                a1 = ancestor(c1, parent, hop)
                a2 = ancestor(c2, parent, hop)

                if a1 is None or a2 is None:
                    continue

                if a1 == a2:
                    continue

                if root in {a1, a2}:
                    continue

                path1 = set(
                    ancestors(c1, parent)[:hop]
                )

                path2 = set(
                    ancestors(c2, parent)[:hop]
                )

                # Require distinct local evidence paths.
                if path1 & path2:
                    continue

                swap_feasible = (
                    timestamps[p1] <= timestamps[c2]
                    and
                    timestamps[p2] <= timestamps[c1]
                )

                pool.append({
                    "candidates": [c1, c2],
                    "anchors": [a1, a2],
                    "parents": [p1, p2],
                    "swap_feasible": swap_feasible
                })

        rng.shuffle(pool)

        # Prioritize valid topology interventions.
        pool.sort(
            key=lambda item: not item["swap_feasible"]
        )

        selected = pool[
            :MAX_PAIRS_PER_THREAD_PER_HOP
        ]

        for i, motif in enumerate(selected):

            c1, c2 = motif["candidates"]
            a1, a2 = motif["anchors"]
            p1, p2 = motif["parents"]

            roles_a = {
                node: "BG"
                for node in ids
            }

            roles_a[root] = "ROOT_OLD"

            roles_a[c1] = "CLAIM_NEW"
            roles_a[c2] = "CLAIM_NEW"

            # Randomize which branch has supporting evidence.
            if rng.random() < 0.5:

                roles_a[a1] = "EVIDENCE_OLD"
                roles_a[a2] = "EVIDENCE_NEW"

            else:

                roles_a[a1] = "EVIDENCE_NEW"
                roles_a[a2] = "EVIDENCE_OLD"

            candidates = [c1, c2]

            # Randomize candidate ordering once per pair.
            rng.shuffle(candidates)

            protocols = ["EVIDENCE_SWAP"]

            if motif["swap_feasible"]:
                protocols.append("TOPOLOGY_SWAP")

            for protocol in protocols:

                pair_id = (
                    f"{tid}_h{hop}_m{i}_{protocol}"
                )

                assert pair_id not in seen_pair_ids
                seen_pair_ids.add(pair_id)

                parent_b = dict(parent)
                roles_b = dict(roles_a)

                if protocol == "TOPOLOGY_SWAP":

                    parent_b[c1] = p2
                    parent_b[c2] = p1

                else:

                    roles_b[a1], roles_b[a2] = (
                        roles_b[a2],
                        roles_b[a1]
                    )

                A = make_record(
                    pair_id,
                    "A",
                    protocol,
                    tid,
                    hop,
                    root,
                    ids,
                    timestamps,
                    original_text,
                    dict(parent),
                    dict(roles_a),
                    candidates.copy(),
                    [a1, a2],
                    parent
                )

                B = make_record(
                    pair_id,
                    "B",
                    protocol,
                    tid,
                    hop,
                    root,
                    ids,
                    timestamps,
                    original_text,
                    parent_b,
                    roles_b,
                    candidates.copy(),
                    [a1, a2],
                    parent
                )

                assert (
                    A["gold_node_id"]
                    != B["gold_node_id"]
                )

                assert (
                    A["node_ids"]
                    == B["node_ids"]
                )

                assert (
                    A["timestamps"]
                    == B["timestamps"]
                )

                assert (
                    A["candidates"]
                    == B["candidates"]
                )

                # Same depth and parent out-degree.
                assert calculate_depths(
                    root, A["parent"]
                ) == calculate_depths(
                    root, B["parent"]
                )

                assert Counter(
                    A["parent"].values()
                ) == Counter(
                    B["parent"].values()
                )

                # Candidates and immediate parents must
                # be indistinguishable in controlled role.
                for variant in [A, B]:

                    for c in candidates:

                        assert (
                            variant["roles"][c]
                            == "CLAIM_NEW"
                        )

                        assert (
                            variant["roles"][
                                variant["parent"][c]
                            ] == "BG"
                        )

                # For topology intervention,
                # all node-level features remain identical.
                if protocol == "TOPOLOGY_SWAP":

                    assert A["roles"] == B["roles"]

                    assert (
                        A["controlled_text"]
                        == B["controlled_text"]
                    )

                    assert B["changed_edges"] == 2

                else:

                    assert (
                        A["parent"] == B["parent"]
                    )

                    assert B["changed_edges"] == 0

                # Verify that evidence is exactly the
                # intended number of hops away.
                for variant in [A, B]:

                    for c in candidates:

                        a = ancestor(
                            c,
                            variant["parent"],
                            hop
                        )

                        assert a in {a1, a2}

                records.extend([A, B])

                pair_audit.append({
                    "pair_id": pair_id,
                    "thread_id": tid,
                    "event_id": event_map[tid],
                    "protocol": protocol,
                    "evidence_hops": hop,
                    "gold_a": A["gold_node_id"],
                    "gold_b": B["gold_node_id"],
                    "gold_flip": True,
                    "node_text_identical": (
                        A["controlled_text"]
                        == B["controlled_text"]
                    ),
                    "changed_edges_b": B["changed_edges"]
                })

                source_coverage[tid] += 1
                hop_coverage[hop] += 1
                protocol_coverage[protocol] += 1


# ============================================================
# PART 5 — SAVE AND AUDIT BENCHMARK
# ============================================================

if not records:

    raise RuntimeError(
        "No valid controlled motifs found. "
        "Do not fabricate additional graph structures."
    )

with (OUT / "controlled_cases.jsonl").open(
    "w", encoding="utf-8"
) as f:

    for record in records:

        f.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )

pd.DataFrame(pair_audit).to_csv(
    OUT / "pair_audit.csv",
    index=False
)

case_events = sorted({
    r["event_id"]
    for r in records
})

event_pair_counts = Counter(
    r["event_id"]
    for r in records
    if r["variant"] == "A"
)

dataset_audit = {
    "source_pool_threads": len(eligible),
    "usable_source_threads": len(source_coverage),
    "pairs": len(pair_audit),
    "cases": len(records),
    "events": len(case_events),
    "pairs_by_protocol": dict(protocol_coverage),
    "pairs_by_hop": dict(hop_coverage),
    "pairs_by_event": dict(event_pair_counts),
    "gold_flip_errors": 0,
    "graph_validation_errors": 0,
    "candidate_integrity_errors": 0,
    "original_text_preserved_for_audit": True,
    "input_scope": "STRUCTURED_CONTROLLED_ROLE_FEATURES",
    "natural_unsupported_origin_labels": False,
    "official_test_excluded": True
}

save_json(
    "dataset_audit.json",
    dataset_audit
)

print("\n========== BENCHMARK AUDIT ==========")
print(json.dumps(dataset_audit, indent=2))

assert len(records) == len(pair_audit) * 2

assert len(case_events) >= 3, (
    "Too few independent event groups "
    "for meaningful event-held-out evaluation"
)

print("[PASS] CONTROLLED BENCHMARK INTEGRITY")


# ============================================================
# PART 6 — BATCH DATA
#
# Only controlled role features enter the model.
# Gold IDs, protocol, variant, event name, original
# stance labels and evidence hop number are not features.
# ============================================================

def build_batch(cases):

    features = []
    parent_indices = []
    edge_list = []

    candidate_indices = []
    targets = []

    bag_features = []

    offset = 0

    for case in cases:

        ids = case["node_ids"]

        local = {
            nid: offset + i
            for i, nid in enumerate(ids)
        }

        counts = np.zeros(
            len(ROLES),
            dtype=np.float32
        )

        for nid in ids:

            role = case["roles"][nid]

            x = np.zeros(
                len(ROLES),
                dtype=np.float32
            )

            x[ROLE_TO_ID[role]] = 1.0

            features.append(x)
            counts += x

            p = case["parent"].get(nid)

            if p is None:

                parent_indices.append(-1)

            else:

                parent_indices.append(local[p])

                # Direction: parent -> child.
                edge_list.append(
                    (local[p], local[nid])
                )

        candidates = case["candidates"]

        candidate_indices.append([
            local[c] for c in candidates
        ])

        targets.append(
            candidates.index(
                case["gold_node_id"]
            )
        )

        bag_features.append(
            counts / len(ids)
        )

        offset += len(ids)

    x = torch.tensor(
        np.asarray(features),
        dtype=torch.float32
    )

    p_features = torch.zeros_like(x)

    for i, p in enumerate(parent_indices):

        if p >= 0:
            p_features[i] = x[p]

    return {
        "x": x,
        "parent_x": p_features,
        "edges": torch.tensor(
            edge_list,
            dtype=torch.long
        ).reshape(-1, 2).T.contiguous(),
        "candidates": torch.tensor(
            candidate_indices,
            dtype=torch.long
        ),
        "target": torch.tensor(
            targets,
            dtype=torch.long
        ),
        "bag": torch.tensor(
            np.asarray(bag_features),
            dtype=torch.float32
        ),
        "cases": cases
    }


# ============================================================
# PART 7 — EDGE-CONDITIONED MESSAGE PASSING
# ============================================================

class EdgeMessageLayer(nn.Module):

    def __init__(self, hidden):

        super().__init__()

        self.message = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden)
        )

        self.update = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU()
        )

        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, edges):

        src, dst = edges

        p = h[src]
        c = h[dst]

        relation = torch.cat([
            p,
            c,
            torch.abs(p - c),
            p * c
        ], dim=1)

        message = self.message(relation)

        aggregate = torch.zeros_like(h)

        aggregate.index_add_(
            0, dst, message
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

        update = self.update(
            torch.cat(
                [h, aggregate],
                dim=1
            )
        )

        return self.norm(
            h + update
        )


class MutationModel(nn.Module):

    def __init__(self, mode):

        super().__init__()

        self.mode = mode

        if mode == "NodeOnly":

            dim = len(ROLES)

        elif mode in {
            "ParentOnly",
            "GlobalBag"
        }:

            dim = len(ROLES) * 2

        else:

            dim = len(ROLES)

        self.encoder = nn.Sequential(
            nn.Linear(dim, HIDDEN),
            nn.ReLU()
        )

        if mode.startswith("EdgeGNN"):

            hops = int(
                mode.split("_")[-1]
            )

            self.layers = nn.ModuleList([
                EdgeMessageLayer(HIDDEN)
                for _ in range(hops)
            ])

        self.scorer = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, 1)
        )

    def forward(self, data):

        idx = data["candidates"]
        x = data["x"]

        if self.mode == "NodeOnly":

            candidate_x = x[idx]

            h = self.encoder(candidate_x)

        elif self.mode == "ParentOnly":

            candidate_x = torch.cat([
                x[idx],
                data["parent_x"][idx]
            ], dim=-1)

            h = self.encoder(candidate_x)

        elif self.mode == "GlobalBag":

            bag = data["bag"].unsqueeze(1)
            bag = bag.expand(-1, 2, -1)

            candidate_x = torch.cat([
                x[idx],
                bag
            ], dim=-1)

            h = self.encoder(candidate_x)

        else:

            h_all = self.encoder(x)

            for layer in self.layers:

                h_all = layer(
                    h_all,
                    data["edges"]
                )

            h = h_all[idx]

        # Each candidate corresponds to its incoming edge.
        # Scoring the child identifies that edge uniquely
        # in a rooted tree.
        return self.scorer(h).squeeze(-1)


# ============================================================
# PART 8 — BASELINES AND EVALUATION
# ============================================================

MODES = [
    "NodeOnly",
    "ParentOnly",
    "GlobalBag",
    "EdgeGNN_1",
    "EdgeGNN_2",
    "EdgeGNN_4"
]


def prediction_record(
    case,
    pred_index,
    model,
    seed
):

    pred_node = case["candidates"][pred_index]

    return {
        "seed": seed,
        "model": model,
        "pair_id": case["pair_id"],
        "variant": case["variant"],
        "protocol": case["protocol"],
        "thread_id": case["thread_id"],
        "event_id": case["event_id"],
        "evidence_hops": case["evidence_hops"],
        "gold_node_id": case["gold_node_id"],
        "pred_node_id": pred_node,
        "gold_parent_id": case["gold_edge"]["parent_id"],
        "pred_parent_id": case["parent"][pred_node],
        "exact": int(
            pred_node == case["gold_node_id"]
        ),
        "rank": (
            1 if pred_node == case["gold_node_id"]
            else 2
        )
    }


def evaluate_model(
    model,
    batch,
    name,
    seed
):

    model.eval()

    with torch.no_grad():

        logits = model(batch)

        predictions = logits.argmax(
            dim=1
        ).tolist()

    return [
        prediction_record(
            case,
            pred,
            name,
            seed
        )
        for case, pred in zip(
            batch["cases"],
            predictions
        )
    ]


def evaluate_simple(cases, seed):

    result = []

    for case in cases:

        # Random baseline uses same seed and pair ID,
        # therefore same choice for both pair variants.

        rng = random.Random(
            stable_seed(
                f"{seed}_{case['pair_id']}"
            )
        )

        random_pred = rng.randrange(2)

        earliest_pred = min(
            range(2),
            key=lambda i: (
                case["timestamps"][
                    case["candidates"][i]
                ],
                case["candidates"][i]
            )
        )

        symbolic_bad = unsupported_candidates(
            case["candidates"],
            case["parent"],
            case["roles"]
        )

        assert len(symbolic_bad) == 1

        symbolic_pred = case[
            "candidates"
        ].index(symbolic_bad[0])

        for name, pred in [
            ("Random", random_pred),
            ("Temporal", earliest_pred),
            ("SymbolicPath", symbolic_pred)
        ]:

            result.append(
                prediction_record(
                    case,
                    pred,
                    name,
                    seed
                )
            )

    return result


def fit_model(mode, train, seed):

    torch.manual_seed(seed)

    model = MutationModel(mode)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    # Fixed training budget.
    # No held-out event is used for early stopping
    # or parameter selection.

    for epoch in range(EPOCHS):

        model.train()
        optimizer.zero_grad()

        logits = model(train)

        loss = F.cross_entropy(
            logits,
            train["target"]
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            5.0
        )

        optimizer.step()

    return model, float(loss.item())


# ============================================================
# PART 9 — EVENT-HELD-OUT TRAINING
#
# All paired variants and all motifs derived from
# the same source event stay within the same fold.
# ============================================================

all_predictions = []
fold_audit = []

for fold, test_event in enumerate(case_events):

    train_cases = [
        r for r in records
        if r["event_id"] != test_event
    ]

    test_cases = [
        r for r in records
        if r["event_id"] == test_event
    ]

    train_threads = {
        r["thread_id"]
        for r in train_cases
    }

    test_threads = {
        r["thread_id"]
        for r in test_cases
    }

    train_pairs = {
        r["pair_id"]
        for r in train_cases
    }

    test_pairs = {
        r["pair_id"]
        for r in test_cases
    }

    assert not train_threads & test_threads
    assert not train_pairs & test_pairs

    assert train_cases
    assert test_cases

    fold_audit.append({
        "fold": fold,
        "test_event": test_event,
        "train_cases": len(train_cases),
        "test_cases": len(test_cases),
        "train_threads": len(train_threads),
        "test_threads": len(test_threads),
        "pair_overlap": 0,
        "thread_overlap": 0
    })

    train = build_batch(train_cases)
    test = build_batch(test_cases)

    print("\n" + "=" * 80)
    print("FOLD:", fold + 1, "/", len(case_events))
    print("TEST EVENT:", test_event)
    print("Train cases:", len(train_cases))
    print("Test cases:", len(test_cases))

    for seed in SEEDS:

        all_predictions.extend(
            evaluate_simple(
                test_cases,
                seed
            )
        )

        for mode in MODES:

            model, loss = fit_model(
                mode,
                train,
                seed
            )

            predictions = evaluate_model(
                model,
                test,
                mode,
                seed
            )

            all_predictions.extend(
                predictions
            )

            exact = np.mean([
                r["exact"]
                for r in predictions
            ])

            print(
                f"seed={seed} "
                f"{mode:15s} "
                f"loss={loss:.4f} "
                f"exact={exact:.4f}"
            )

            # Topology corruption at inference:
            # feed the opposite variant's graph,
            # retain the original case's Gold.
            #
            # Only valid for TOPOLOGY_SWAP pairs,
            # where every node feature is identical.

            if mode == "EdgeGNN_4":

                topo_cases = [
                    c for c in test_cases
                    if c["protocol"] == "TOPOLOGY_SWAP"
                ]

                if topo_cases:

                    lookup = {
                        (
                            c["pair_id"],
                            c["variant"]
                        ): c
                        for c in topo_cases
                    }

                    corrupted_cases = []

                    for c in topo_cases:

                        other_variant = (
                            "B"
                            if c["variant"] == "A"
                            else "A"
                        )

                        other = lookup[
                            (
                                c["pair_id"],
                                other_variant
                            )
                        ]

                        corrupted = dict(c)

                        corrupted["parent"] = (
                            other["parent"]
                        )

                        assert (
                            corrupted["roles"]
                            == other["roles"]
                        )

                        corrupted_cases.append(
                            corrupted
                        )

                    corrupt_batch = build_batch(
                        corrupted_cases
                    )

                    model.eval()

                    with torch.no_grad():

                        logits = model(
                            corrupt_batch
                        )

                        indices = logits.argmax(
                            dim=1
                        ).tolist()

                    # Score against the original Gold,
                    # not the corrupted graph's new Gold.

                    for c, i in zip(
                        topo_cases,
                        indices
                    ):

                        all_predictions.append(
                            prediction_record(
                                c,
                                i,
                                "EdgeGNN_4_WrongGraph",
                                seed
                            )
                        )

        pd.DataFrame(
            all_predictions
        ).to_csv(
            OUT / "all_predictions.csv",
            index=False
        )


# ============================================================
# PART 10 — METRICS
# ============================================================

df = pd.DataFrame(all_predictions)

assert not df.duplicated([
    "seed",
    "model",
    "pair_id",
    "variant"
]).any()


def calculate_metrics(g):

    pair_scores = g.pivot(
        index="pair_id",
        columns="variant",
        values="exact"
    )

    assert {"A", "B"}.issubset(
        pair_scores.columns
    )

    assert not pair_scores.isna().any().any()

    pair_predictions = g.pivot(
        index="pair_id",
        columns="variant",
        values="pred_node_id"
    )

    pair_exact = (
        (pair_scores["A"] == 1)
        &
        (pair_scores["B"] == 1)
    ).mean()

    prediction_flip = (
        pair_predictions["A"]
        != pair_predictions["B"]
    ).mean()

    return {
        "cases": len(g),
        "pairs": len(pair_scores),
        "source_threads": g["thread_id"].nunique(),
        "events": g["event_id"].nunique(),
        "Exact": float(g["exact"].mean()),
        "MRR": float((1 / g["rank"]).mean()),
        "PairExact": float(pair_exact),
        "PredictionFlipRate": float(prediction_flip)
    }


metric_rows = []

for (seed, model), g in df.groupby([
    "seed",
    "model"
]):

    subsets = {
        "ALL": g,

        "TOPOLOGY_SWAP": g[
            g["protocol"] == "TOPOLOGY_SWAP"
        ],

        "EVIDENCE_SWAP": g[
            g["protocol"] == "EVIDENCE_SWAP"
        ]
    }

    for protocol in [
        "TOPOLOGY_SWAP",
        "EVIDENCE_SWAP"
    ]:

        for hop in HOPS:

            subsets[
                f"{protocol}_HOP_{hop}"
            ] = g[
                (g["protocol"] == protocol)
                &
                (g["evidence_hops"] == hop)
            ]

    for subset, sub in subsets.items():

        if sub.empty:
            continue

        metric_rows.append({
            "seed": seed,
            "model": model,
            "subset": subset,
            **calculate_metrics(sub)
        })

metrics = pd.DataFrame(metric_rows)

metrics.to_csv(
    OUT / "metrics_by_seed.csv",
    index=False
)

metric_columns = [
    "cases",
    "pairs",
    "source_threads",
    "events",
    "Exact",
    "MRR",
    "PairExact",
    "PredictionFlipRate"
]

mean_metrics = metrics.groupby([
    "model",
    "subset"
])[metric_columns].mean().reset_index()

std_metrics = metrics.groupby([
    "model",
    "subset"
])[metric_columns].std().reset_index()

mean_metrics.to_csv(
    OUT / "mean_metrics.csv",
    index=False
)

std_metrics.to_csv(
    OUT / "std_metrics.csv",
    index=False
)

# Compare against the full-path symbolic reference.
# Since symbolic labels follow the injection rule,
# 100% symbolic performance is an integrity check,
# not independent empirical discovery.

symbolic = df[
    df["model"] == "SymbolicPath"
]

assert symbolic["exact"].mean() == 1.0

# Feature-blind methods should be unable
# to solve both pair variants.

blind = metrics[
    metrics["model"].isin([
        "NodeOnly",
        "ParentOnly",
        "GlobalBag",
        "Temporal",
        "Random"
    ])
]

assert np.allclose(
    blind["PairExact"], 0.0
)

assert np.allclose(
    blind["Exact"], 0.5
)

print("\n[PASS] COUNTERFACTUAL SHORTCUT CONTROL")


# ============================================================
# PART 11 — EVENT-LEVEL RESULTS
# ============================================================

event_reports = []

for (
    seed,
    model,
    event,
    protocol
), g in df.groupby([
    "seed",
    "model",
    "event_id",
    "protocol"
]):

    event_reports.append({
        "seed": seed,
        "model": model,
        "event_id": event,
        "protocol": protocol,
        **calculate_metrics(g)
    })

pd.DataFrame(event_reports).to_csv(
    OUT / "metrics_by_event.csv",
    index=False
)

# Paired correct-graph vs wrong-graph comparison.

topo = df[
    (df["protocol"] == "TOPOLOGY_SWAP")
    &
    df["model"].isin([
        "EdgeGNN_4",
        "EdgeGNN_4_WrongGraph"
    ])
]

if not topo.empty:

    paired = topo.pivot(
        index=[
            "seed",
            "event_id",
            "thread_id",
            "pair_id",
            "variant"
        ],
        columns="model",
        values="exact"
    ).dropna().reset_index()

    paired["delta_exact"] = (
        paired["EdgeGNN_4"]
        -
        paired["EdgeGNN_4_WrongGraph"]
    )

    paired.to_csv(
        OUT / "paired_topology_effect.csv",
        index=False
    )

    print("\n========== TOPOLOGY EFFECT ==========")

    print(
        paired.groupby("seed")[
            "delta_exact"
        ].mean()
    )

    print(
        "Mean delta exact:",
        paired.groupby("seed")[
            "delta_exact"
        ].mean().mean()
    )


# ============================================================
# PART 12 — FINAL RESULTS
# ============================================================

display_columns = [
    "model",
    "cases",
    "pairs",
    "source_threads",
    "Exact",
    "MRR",
    "PairExact",
    "PredictionFlipRate"
]

for subset in [
    "ALL",
    "TOPOLOGY_SWAP",
    "EVIDENCE_SWAP",
    "TOPOLOGY_SWAP_HOP_2",
    "TOPOLOGY_SWAP_HOP_3",
    "TOPOLOGY_SWAP_HOP_4",
    "EVIDENCE_SWAP_HOP_2",
    "EVIDENCE_SWAP_HOP_3",
    "EVIDENCE_SWAP_HOP_4"
]:

    selected = mean_metrics[
        mean_metrics["subset"] == subset
    ]

    print("\n" + "=" * 110)
    print("RESULTS:", subset)
    print("=" * 110)

    if selected.empty:

        print(
            "No valid cases for this subset."
        )

        continue

    print(
        selected[display_columns]
        .round(4)
        .to_string(index=False)
    )


final_audit = {
    **dataset_audit,
    "seeds": SEEDS,
    "folds": len(case_events),
    "models": MODES,
    "training_epochs_fixed": EPOCHS,
    "event_held_out": True,
    "test_used_for_parameter_selection": False,
    "source_thread_overlap": 0,
    "counterfactual_pair_overlap": 0,
    "original_stance_as_feature": False,
    "gold_as_feature": False,
    "event_id_as_feature": False,
    "node_ids_as_feature": False,
    "timestamps_as_gnn_feature": False,
    "natural_language_extraction_tested": False,
    "candidate_scope": "TWO_CONTROLLED_CLAIM_NODES",
    "all_node_search_tested": False,
    "no_event_cases_tested": False,
    "single_unsupported_origin_per_case": True,
    "graph_intervention_scope": "CONTROLLED",
    "prediction_rows": len(df),
    "fold_details": fold_audit
}

save_json(
    "step149_final_audit.json",
    final_audit
)

print("\n========== FINAL AUDIT ==========")

print(
    json.dumps(
        final_audit,
        indent=2
    )
)

print("\nOUTPUT DIRECTORY:", OUT)
print("[DONE] STEP 149")
