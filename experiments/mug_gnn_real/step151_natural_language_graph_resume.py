import argparse
import copy
import json
import hashlib
import random
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    f1_score,
    average_precision_score
)

# ============================================================
# CONFIGURATION
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--build-only",
    action="store_true"
)

parser.add_argument(
    "--smoke",
    action="store_true"
)

parser.add_argument(
    "--protocol",
    choices=[
        "event",
        "event_type_template",
        "event_rule"
    ],
    default="event"
)

parser.add_argument(
    "--epochs",
    type=int,
    default=40
)

parser.add_argument(
    "--seeds",
    nargs="+",
    type=int,
    default=[42, 43, 44]
)

args = parser.parse_args()

BASE = Path("outputs/mug_gnn_real")

SOURCE = BASE / "step150/full_graph_cases.jsonl"

OUT = BASE / "step151"

OUT.mkdir(
    parents=True,
    exist_ok=True
)

RUN = OUT / (
    args.protocol
    + ("_smoke" if args.smoke else "")
)

RUN.mkdir(
    parents=True,
    exist_ok=True
)


RECOVERY_SOURCE = OUT / "event_type_template"

RUN = OUT / "event_type_template_resume"

RUN.mkdir(parents=True, exist_ok=True)

assert args.protocol == "event_type_template"
assert not args.smoke
assert not args.build_only

import shutil

def atomic_csv(rows, path):
    free = shutil.disk_usage(RUN).free

    if free < 3 * 1024**3:
        raise RuntimeError(
            "Less than 3 GiB disk space remains."
        )

    temp = path.with_suffix(".csv.tmp")

    pd.DataFrame(rows).to_csv(
        temp,
        index=False
    )

    temp.replace(path)

HIDDEN = 64
LR = 0.001
BATCH_SIZE = 12

SEEDS = args.seeds

if args.smoke:
    SEEDS = [42]

EPOCHS = 2 if args.smoke else args.epochs

MODES = [
    "NodeText",
    "ParentText",
    "PathGRU",
    "EvidenceGRU",
    "EvidenceTransformer",
    "EdgeGNN_2",
    "EdgeGNN_4",
    "EdgeGNN_6"
]

if args.smoke:

    MODES = [
        "NodeText",
        "PathGRU",
        "EvidenceGRU",
        "EvidenceTransformer",
        "EdgeGNN_2",
        "EdgeGNN_6"
    ]

torch.set_num_threads(4)

DEVICE = torch.device("cpu")


def stable_seed(value):

    return int(
        hashlib.sha256(
            str(value).encode()
        ).hexdigest()[:8],
        16
    )


def save_json(path, value):

    with Path(path).open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            value,
            f,
            ensure_ascii=False,
            indent=2
        )


print("=" * 80)
print("STEP 151 — NATURAL LANGUAGE GRAPH REASONING")
print("=" * 80)

print("Protocol:", args.protocol)
print("Smoke mode:", args.smoke)
print("Epochs:", EPOCHS)
print("Seeds:", SEEDS)
print("Output:", RUN)


# ============================================================
# PART 1 — LOAD STEP 150
# ============================================================

assert SOURCE.exists(), (
    f"Missing source: {SOURCE}"
)

with SOURCE.open(
    encoding="utf-8"
) as f:

    source_cases = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

assert len(source_cases) == 704

families = defaultdict(list)

for case in source_cases:

    families[
        case["family_id"]
    ].append(case)

assert len(families) == 176

for family, group in families.items():

    assert len(group) == 4

    assert {
        x["scenario"] for x in group
    } == {
        "NONE", "ONE_A", "ONE_B", "TWO"
    }

print("Step150 cases:", len(source_cases))
print("Source families:", len(families))


# ============================================================
# PART 2 — GRAPH UTILITIES
# ============================================================

def order_key(case, node):

    return (
        case["timestamps"][node],
        node
    )


def ancestors(node, parent):

    result = []
    visited = {node}

    while node in parent:

        node = parent[node]

        assert node not in visited

        visited.add(node)

        result.append(node)

    return result


def get_incoming(case, include_evidence=True):

    incoming = defaultdict(list)

    for child, parent in (
        case["parent"].items()
    ):

        incoming[child].append(
            (parent, 0)
        )

    if include_evidence:

        for source, target in (
            case["evidence_edges"]
        ):

            incoming[target].append(
                (source, 1)
            )

    return incoming


def get_reachable(
    node,
    incoming
):

    result = set()
    stack = [
        n for n, _ in incoming[node]
    ]

    while stack:

        current = stack.pop()

        if current in result:
            continue

        result.add(current)

        stack.extend([
            n for n, _ in incoming[current]
        ])

    return result


def validate_dag(case):

    ids = set(case["node_ids"])

    incoming = get_incoming(case)

    state = {}

    def visit(n):

        if state.get(n) == 1:

            raise RuntimeError(
                f"Cycle: {case['case_id']}"
            )

        if state.get(n) == 2:
            return

        state[n] = 1

        for p, relation in incoming[n]:

            assert p in ids
            assert p != n

            assert (
                case["timestamps"][p]
                <= case["timestamps"][n]
            )

            visit(p)

        state[n] = 2

    for n in ids:
        visit(n)


# ============================================================
# PART 3 — CONTROLLED NATURAL LANGUAGE GENERATOR
# ============================================================

MUTATION_TYPES = [
    "NUMERIC",
    "TEMPORAL",
    "LOCATION",
    "ENTITY",
    "STATUS"
]

VALUE_BANK = {

    "NUMERIC": [
        ("100 units", "200 units"),
        ("35 percent", "65 percent"),
        ("12 items", "27 items"),
        ("450 dollars", "720 dollars")
    ],

    "TEMPORAL": [
        ("September 12", "September 18"),
        ("March 3", "March 19"),
        ("Monday", "Thursday"),
        ("2021", "2024")
    ],

    "LOCATION": [
        ("Toronto", "Vancouver"),
        ("Berlin", "Munich"),
        ("Osaka", "Kyoto"),
        ("Boston", "Chicago")
    ],

    "ENTITY": [
        ("Company Aster", "Company Birch"),
        ("Team North", "Team West"),
        ("Project Cedar", "Project Maple"),
        ("Agency Orion", "Agency Vega")
    ],

    "STATUS": [
        ("approved", "rejected"),
        ("open", "closed"),
        ("completed", "cancelled"),
        ("available", "unavailable")
    ]
}

# These are controlled language templates.
# No "unsupported origin" or propagation label
# is included in model input.

TEMPLATES = {

    "train": {

        "ROOT": [
            "The initial report gives {}.",
            "The original statement specifies {}.",
            "According to the first announcement, the result is {}."
        ],

        "EVIDENCE": [
            "The supporting document records {}.",
            "The source record confirms {}.",
            "The available record lists {}."
        ],

        "CLAIM": [
            "The reported result is {}.",
            "The updated information says {}.",
            "The result should be reported as {}."
        ],

        "BACKGROUND": [
            "Following this discussion.",
            "Thanks for sharing this update.",
            "I am reading the previous messages."
        ]
    },

    "unseen": {

        "ROOT": [
            "At the outset, the announced outcome was {}.",
            "The earliest published account identified {}."
        ],

        "EVIDENCE": [
            "An independent record gives the following entry: {}.",
            "The documented observation identifies {}."
        ],

        "CLAIM": [
            "The current account identifies {}.",
            "The latest stated outcome is {}."
        ],

        "BACKGROUND": [
            "Continuing to follow the exchange.",
            "I have seen the preceding discussion."
        ]
    }
}

RULE_TEXT = {

    "ANY": (
        "For this controlled reporting task, one "
        "matching evidence record is sufficient."
    ),

    "ALL_TWO": (
        "For this controlled reporting task, two "
        "distinct matching evidence records are required."
    )
}


def render_text(
    case,
    mutation_type,
    template_bank
):

    # Family-specific value assignment.
    # Matched variants share claim values.

    value_rng = random.Random(
        stable_seed(
            case["family_id"]
            + mutation_type
        )
    )

    old, new = value_rng.choice(
        VALUE_BANK[mutation_type]
    )

    bank = TEMPLATES[template_bank]

    texts = {}

    for node in case["node_ids"]:

        role = case["roles"][node]

        # Identical node-specific template choices
        # across matched intervention variants.

        rng = random.Random(
            stable_seed(
                case["family_id"]
                + node
                + mutation_type
                + template_bank
            )
        )

        if role == "ROOT_OLD":

            text = rng.choice(
                bank["ROOT"]
            ).format(old)

            text += (
                " "
                + RULE_TEXT[
                    case["evidence_rule"]
                ]
            )

        elif role in {
            "EVIDENCE_OLD",
            "EVIDENCE_NEW"
        }:

            value = (
                old
                if role == "EVIDENCE_OLD"
                else new
            )

            text = rng.choice(
                bank["EVIDENCE"]
            ).format(value)

        elif role == "CLAIM_NEW":

            text = rng.choice(
                bank["CLAIM"]
            ).format(new)

        else:

            # Preserve real background posts.
            # They are contextual distractors only;
            # their factual status is not annotated.

            text = str(
                case["original_text"].get(
                    node, ""
                )
            ).strip()

            if not text:

                text = rng.choice(
                    bank["BACKGROUND"]
                )

        texts[node] = text

    return texts


# ============================================================
# PART 4 — INDEPENDENT CONTROLLED LABEL DEFINITION
#
# Evidence:
#   reachable through directed reply/reference edges.
#
# ANY:
#   at least one matching evidence node.
#
# ALL_TWO:
#   at least two distinct matching evidence nodes.
#
# Origin vs propagation:
#   determined using the ORIGINAL reply ancestry.
# ============================================================

def derive_labels(case):

    incoming = get_incoming(
        case,
        include_evidence=True
    )

    roles = case["roles"]

    unsupported = set()

    requirement = (
        1
        if case["evidence_rule"] == "ANY"
        else 2
    )

    for node in case["node_ids"]:

        if roles[node] != "CLAIM_NEW":
            continue

        reachable = get_reachable(
            node,
            incoming
        )

        matching = {
            a for a in reachable
            if roles[a] == "EVIDENCE_NEW"
        }

        if len(matching) < requirement:

            unsupported.add(node)

    origins = set()
    propagation = set()

    for node in unsupported:

        reply_ancestors = ancestors(
            node,
            case["parent"]
        )

        if any(
            a in unsupported
            for a in reply_ancestors
        ):

            propagation.add(node)

        else:

            origins.add(node)

    first = (
        min(
            origins,
            key=lambda n: order_key(case, n)
        )
        if origins else None
    )

    return origins, propagation, first


# ============================================================
# PART 5 — CROSS-BRANCH EVIDENCE GENERATION
# ============================================================

records = []

for family_id, group in sorted(
    families.items()
):

    for base in sorted(
        group,
        key=lambda c: c["scenario"]
    ):

        parent = base["parent"]

        claim_nodes = [
            n for n in base["node_ids"]
            if base["roles"][n] == "CLAIM_NEW"
        ]

        # Recover the original two controlled claims
        # without using their origin status.

        primary_claims = [

            n for n in claim_nodes

            if not any(
                base["roles"][a] == "CLAIM_NEW"

                for a in ancestors(n, parent)
            )
        ]

        assert len(primary_claims) == 2, (
            f"Unexpected primary claim count: "
            f"{family_id}"
        )

        evidence_nodes = [
            n for n in base["node_ids"]
            if base["roles"][n] in {
                "EVIDENCE_OLD",
                "EVIDENCE_NEW"
            }
        ]

        assert len(evidence_nodes) == 2

        potential_cross = []

        for claim in primary_claims:

            path = set(
                ancestors(claim, parent)
            )

            for evidence in evidence_nodes:

                if evidence in path:
                    continue

                # Strictly earlier evidence only.
                if (
                    base["timestamps"][evidence]
                    >= base["timestamps"][claim]
                ):
                    continue

                # Prevent graph cycles.
                if claim in ancestors(
                    evidence, parent
                ):
                    continue

                potential_cross.append(
                    [evidence, claim]
                )

        potential_cross.sort()

        cross_options = {
            "LOCAL": []
        }

        if potential_cross:

            # Single-reference matched variants.
            cross_options["CROSS_ONE"] = [
                potential_cross[0]
            ]

            if len(potential_cross) >= 2:

                cross_options["CROSS_OTHER"] = [
                    potential_cross[1]
                ]

        for rule in [
            "ANY",
            "ALL_TWO"
        ]:

            for condition, ref_edges in (
                cross_options.items()
            ):

                case = copy.deepcopy(base)

                case["case_id"] = (
                    base["case_id"]
                    + "_"
                    + rule
                    + "_"
                    + condition
                )

                case["evidence_rule"] = rule

                case["condition"] = condition

                case["evidence_edges"] = (
                    copy.deepcopy(ref_edges)
                )

                validate_dag(case)

                origins, propagation, first = (
                    derive_labels(case)
                )

                case["gold_origins"] = sorted(
                    origins
                )

                case["gold_propagation"] = sorted(
                    propagation
                )

                case["gold_first_origin"] = first

                case["gold_origin_count"] = len(
                    origins
                )

                # Verify original reply edges remain intact.
                assert case["parent"] == base["parent"]

                assert not origins & propagation

                assert set(
                    case["candidates"]
                ) == (
                    set(case["node_ids"])
                    - {case["root_id"]}
                )

                # Original Step150 labels must be reproduced
                # in the local, one-evidence setting.
                if (
                    rule == "ANY"
                    and condition == "LOCAL"
                ):

                    assert origins == set(
                        base["gold_origins"]
                    )

                    assert propagation == set(
                        base["gold_propagation"]
                    )

                case["scope"] = (
                    "CONTROLLED_NATURAL_LANGUAGE"
                )

                records.append(case)


assert records

assert len({
    c["case_id"] for c in records
}) == len(records)


# ============================================================
# PART 6 — COUNTERFACTUAL AUDIT
# ============================================================

matched = defaultdict(dict)

for case in records:

    key = (
        case["family_id"],
        case["scenario"],
        case["evidence_rule"]
    )

    matched[key][
        case["condition"]
    ] = case

counterfactual_pairs = []

for key, group in matched.items():

    local = group["LOCAL"]

    for name, cross in group.items():

        if name == "LOCAL":
            continue

        assert (
            local["roles"]
            == cross["roles"]
        )

        assert (
            local["parent"]
            == cross["parent"]
        )

        assert (
            local["timestamps"]
            == cross["timestamps"]
        )

        changed = (
            set(local["gold_origins"])
            != set(cross["gold_origins"])
        )

        if changed:

            counterfactual_pairs.append({
                "local_case_id": local["case_id"],
                "cross_case_id": cross["case_id"],
                "family_id": local["family_id"],
                "thread_id": local["thread_id"],
                "event_id": local["event_id"],
                "rule": local["evidence_rule"]
            })

# Only gold-changing pairs count toward
# counterfactual intervention accuracy.

assert counterfactual_pairs, (
    "No valid gold-changing cross-reference pairs"
)

pd.DataFrame(
    counterfactual_pairs
).to_csv(
    OUT / "counterfactual_pairs.csv",
    index=False
)

with (
    OUT / "natural_language_cases.jsonl"
).open(
    "w", encoding="utf-8"
) as f:

    for case in records:

        f.write(
            json.dumps(
                case,
                ensure_ascii=False
            ) + "\n"
        )

events = sorted({
    c["event_id"] for c in records
})

dataset_audit = {

    "source_step150_cases": len(source_cases),

    "source_families": len(families),

    "source_threads": len({
        c["thread_id"] for c in records
    }),

    "events": len(events),

    "generated_cases": len(records),

    "conditions": dict(Counter(
        c["condition"] for c in records
    )),

    "rules": dict(Counter(
        c["evidence_rule"] for c in records
    )),

    "origin_counts": dict(Counter(
        c["gold_origin_count"]
        for c in records
    )),

    "gold_changing_counterfactual_pairs": len(
        counterfactual_pairs
    ),

    "cases_with_propagation": sum(
        bool(c["gold_propagation"])
        for c in records
    ),

    "reply_topology_preserved": True,

    "reference_edges_controlled": True,

    "natural_language_templates_controlled": True,

    "natural_real_world_origin_gold": False,

    "mutation_types": MUTATION_TYPES
}

save_json(
    OUT / "dataset_audit.json",
    dataset_audit
)

print("\n========== DATASET AUDIT ==========")

print(
    json.dumps(
        dataset_audit,
        indent=2
    )
)

print("[PASS] GENERATION AND INTEGRITY")


if args.build_only:

    print("[DONE] BUILD ONLY")

    raise SystemExit(0)


# ============================================================
# PART 7 — FROZEN SEMANTIC ENCODER
#
# No role one-hot vectors enter model input.
# ============================================================

from sentence_transformers import SentenceTransformer

print("\nLoading semantic encoder...")

semantic_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

semantic_model.eval()

embedding_cache = {}

TEXT_DIM = (
    semantic_model
    .get_sentence_embedding_dimension()
)

print("Embedding dimension:", TEXT_DIM)


def encode_texts(texts):

    missing = sorted({
        text for text in texts
        if text not in embedding_cache
    })

    if missing:

        values = semantic_model.encode(
            missing,
            batch_size=128,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        ).astype(np.float32)

        for text, value in zip(
            missing, values
        ):

            embedding_cache[text] = value

    return np.stack([
        embedding_cache[t]
        for t in texts
    ])


# ============================================================
# PART 8 — RENDER EACH EVALUATION FOLD
# ============================================================

def prepare_cases(
    cases,
    types,
    template_bank
):

    result = []

    all_texts = []

    for case in cases:

        r = dict(case)

        mutation_type = types[
            stable_seed(
                case["family_id"]
            ) % len(types)
        ]

        r["mutation_type"] = mutation_type

        r["template_bank"] = template_bank

        r["texts"] = render_text(
            case,
            mutation_type,
            template_bank
        )

        all_texts.extend(
            r["texts"].values()
        )

        result.append(r)

    # Encode once and cache.
    encode_texts(
        list(set(all_texts))
    )

    for r in result:

        r["features"] = encode_texts([
            r["texts"][n]
            for n in r["node_ids"]
        ])

    return result


# ============================================================
# PART 9 — EVIDENCE PATH ENUMERATION
#
# EvidenceGRU and EvidenceTransformer receive
# all reachable directed evidence paths.
#
# Relation 0 = reply
# Relation 1 = reference
# Relation 2 = path start
# ============================================================

def paths_to(node, incoming, memo):

    if node in memo:

        return memo[node]

    previous = incoming[node]

    if not previous:

        result = [
            [(node, 2)]
        ]

    else:

        result = []

        for parent, relation in previous:

            for path in paths_to(
                parent,
                incoming,
                memo
            ):

                result.append(
                    path + [(node, relation)]
                )

    memo[node] = result

    return result


# ============================================================
# PART 10 — BUILD MODEL INPUT
# ============================================================

def make_batch(
    cases,
    wrong_graph=False,
    path_kind=None
):

    features = []

    edges = []
    edge_types = []

    candidate_indices = []
    candidate_root_indices = []
    parent_indices = []
    labels = []

    all_paths = []
    path_owners = []

    metas = []

    offset = 0

    for gi, case in enumerate(cases):

        ids = case["node_ids"]

        local = {
            n: offset + i
            for i, n in enumerate(ids)
        }

        features.extend(case["features"])

        parent = case["parent"]

        for child, p in parent.items():

            edges.append(
                (local[p], local[child])
            )

            edge_types.append(0)

        if not wrong_graph:

            for p, child in case[
                "evidence_edges"
            ]:

                edges.append(
                    (local[p], local[child])
                )

                edge_types.append(1)

        incoming = get_incoming(
            case,
            include_evidence=(
                not wrong_graph
                and path_kind == "evidence"
            )
        )

        path_memo = {}

        start = len(candidate_indices)

        gold = set(
            case["gold_origins"]
        )

        prop = set(
            case["gold_propagation"]
        )

        for n in case["candidates"]:

            candidate_position = len(
                candidate_indices
            )

            candidate_indices.append(
                local[n]
            )

            candidate_root_indices.append(
                local[case["root_id"]]
            )

            parent_indices.append(
                local[parent[n]]
            )

            labels.append(
                1 if n in gold
                else 2 if n in prop
                else 0
            )

            if path_kind is not None:

                paths = paths_to(
                    n,
                    incoming,
                    path_memo
                )

                for path in paths:

                    all_paths.append([
                        (local[a], relation)
                        for a, relation in path
                    ])

                    path_owners.append(
                        candidate_position
                    )

        metas.append({
            "case": case,
            "start": start,
            "end": len(candidate_indices)
        })

        offset += len(ids)

    result = {

        "x": torch.tensor(
            np.asarray(features),
            dtype=torch.float32
        ),

        "edges": torch.tensor(
            edges,
            dtype=torch.long
        ).reshape(-1, 2).T.contiguous(),

        "edge_types": torch.tensor(
            edge_types,
            dtype=torch.long
        ),

        "candidates": torch.tensor(
            candidate_indices,
            dtype=torch.long
        ),

        "roots": torch.tensor(
            candidate_root_indices,
            dtype=torch.long
        ),

        "parents": torch.tensor(
            parent_indices,
            dtype=torch.long
        ),

        "labels": torch.tensor(
            labels,
            dtype=torch.long
        ),

        "meta": metas
    }

    if all_paths:

        max_len = max(
            len(path) for path in all_paths
        )

        path_nodes = torch.zeros(
            len(all_paths),
            max_len,
            dtype=torch.long
        )

        path_relations = torch.full(
            (len(all_paths), max_len),
            2,
            dtype=torch.long
        )

        lengths = []

        for i, path in enumerate(all_paths):

            lengths.append(len(path))

            for j, (node, relation) in enumerate(
                path
            ):

                path_nodes[i, j] = node

                path_relations[i, j] = relation

        result.update({

            "path_nodes": path_nodes,

            "path_relations": path_relations,

            "path_lengths": torch.tensor(
                lengths,
                dtype=torch.long
            ),

            "path_owners": torch.tensor(
                path_owners,
                dtype=torch.long
            )
        })

    return result


# ============================================================
# PART 11 — RELATION-AWARE EDGE GNN
# ============================================================

class RelationLayer(nn.Module):

    def __init__(self):

        super().__init__()

        self.relation = nn.Embedding(
            2, HIDDEN
        )

        self.message = nn.Sequential(

            nn.Linear(
                HIDDEN * 5,
                HIDDEN
            ),

            nn.GELU(),

            nn.Linear(
                HIDDEN,
                HIDDEN
            )
        )

        self.update = nn.Sequential(

            nn.Linear(
                HIDDEN * 3,
                HIDDEN
            ),

            nn.GELU()
        )

        self.norm = nn.LayerNorm(HIDDEN)

    def forward(
        self,
        h,
        edges,
        relation_ids
    ):

        src, dst = edges

        p = h[src]
        c = h[dst]

        relation = self.relation(
            relation_ids
        )

        message = self.message(
            torch.cat([
                p,
                c,
                torch.abs(p - c),
                p * c,
                relation
            ], dim=-1)
        )

        # Separate aggregation for
        # reply and reference relations.

        aggregates = []

        for relation_type in [0, 1]:

            selected = (
                relation_ids == relation_type
            )

            aggregate = torch.zeros_like(h)

            aggregate.index_add_(
                0,
                dst[selected],
                message[selected]
            )

            degree = torch.zeros(
                len(h),
                dtype=h.dtype
            )

            degree.index_add_(
                0,
                dst[selected],
                torch.ones(
                    int(selected.sum()),
                    dtype=h.dtype
                )
            )

            aggregate = (
                aggregate
                / degree.clamp(
                    min=1
                ).unsqueeze(1)
            )

            aggregates.append(aggregate)

        update = self.update(
            torch.cat(
                [h] + aggregates,
                dim=-1
            )
        )

        return self.norm(
            h + update
        )


# ============================================================
# PART 12 — ALL MODELS
# ============================================================

def path_kind_for(mode):

    if mode == "PathGRU":

        return "reply"

    if mode in {
        "EvidenceGRU",
        "EvidenceTransformer"
    }:

        return "evidence"

    return None


class OriginModel(nn.Module):

    def __init__(self, mode):

        super().__init__()

        self.mode = mode

        self.encoder = nn.Sequential(

            nn.Linear(
                TEXT_DIM,
                HIDDEN
            ),

            nn.LayerNorm(HIDDEN),

            nn.GELU()
        )

        self.dropout = nn.Dropout(0.10)

        if mode == "ParentText":

            self.parent_combine = nn.Linear(
                HIDDEN * 4,
                HIDDEN
            )

        if mode.startswith("EdgeGNN"):

            layers = int(
                mode.split("_")[-1]
            )

            self.layers = nn.ModuleList([
                RelationLayer()
                for _ in range(layers)
            ])

        if mode in {
            "PathGRU",
            "EvidenceGRU",
            "EvidenceTransformer"
        }:

            self.path_relation = nn.Embedding(
                3,
                HIDDEN
            )

        if mode in {
            "PathGRU",
            "EvidenceGRU"
        }:

            self.gru = nn.GRU(
                HIDDEN,
                HIDDEN,
                batch_first=True
            )

        if mode == "EvidenceTransformer":

            self.position = nn.Embedding(
                512,
                HIDDEN
            )

            layer = nn.TransformerEncoderLayer(
                d_model=HIDDEN,
                nhead=4,
                dim_feedforward=HIDDEN * 2,
                dropout=0.10,
                batch_first=True
            )

            self.transformer = (
                nn.TransformerEncoder(
                    layer,
                    num_layers=2
                )
            )

        # All learned models receive the root's
        # language-defined reporting policy.

        self.classifier = nn.Sequential(

            nn.Linear(
                HIDDEN * 2,
                HIDDEN
            ),

            nn.GELU(),

            nn.Dropout(0.10),

            nn.Linear(
                HIDDEN,
                3
            )
        )


    def encode_paths(self, h, data):

        tokens = (

            h[data["path_nodes"]]

            + self.path_relation(
                data["path_relations"]
            )
        )

        lengths = data["path_lengths"]

        if self.mode in {
            "PathGRU",
            "EvidenceGRU"
        }:

            packed = (
                nn.utils.rnn
                .pack_padded_sequence(
                    tokens,
                    lengths.cpu(),
                    batch_first=True,
                    enforce_sorted=False
                )
            )

            _, state = self.gru(packed)

            path_h = state[-1]

        else:

            width = tokens.shape[1]

            assert width <= 512

            positions = torch.arange(
                width
            ).unsqueeze(0)

            mask = (
                positions
                >= lengths.unsqueeze(1)
            )

            tokens = (
                tokens
                + self.position(positions)
            )

            output = self.transformer(
                tokens,
                src_key_padding_mask=mask
            )

            path_h = output[
                torch.arange(len(output)),
                lengths - 1
            ]

        # Pool all directed paths ending at each
        # candidate. These baselines see the same
        # reachable evidence as graph models.

        owners = data["path_owners"]

        count = len(
            data["candidates"]
        )

        pooled = torch.zeros(
            count,
            HIDDEN,
            dtype=path_h.dtype
        )

        pooled.index_add_(
            0,
            owners,
            path_h
        )

        degree = torch.zeros(
            count,
            dtype=path_h.dtype
        )

        degree.index_add_(
            0,
            owners,
            torch.ones(
                len(owners),
                dtype=path_h.dtype
            )
        )

        return (
            pooled
            / degree.clamp(
                min=1
            ).unsqueeze(1)
        )


    def forward(self, data):

        h = self.encoder(
            data["x"]
        )

        idx = data["candidates"]

        root = h[data["roots"]]

        if self.mode == "NodeText":

            candidate = h[idx]

        elif self.mode == "ParentText":

            child = h[idx]

            parent = h[
                data["parents"]
            ]

            candidate = self.parent_combine(
                torch.cat([

                    child,
                    parent,
                    torch.abs(child-parent),
                    child * parent

                ], dim=-1)
            )

        elif self.mode in {
            "PathGRU",
            "EvidenceGRU",
            "EvidenceTransformer"
        }:

            candidate = self.encode_paths(
                h,
                data
            )

        else:

            for layer in self.layers:

                h = layer(
                    h,
                    data["edges"],
                    data["edge_types"]
                )

            candidate = h[idx]

        return self.classifier(
            torch.cat([
                self.dropout(candidate),
                root
            ], dim=-1)
        )


# ============================================================
# PART 13 — TRAINING
# ============================================================

def train_model(
    mode,
    cases,
    seed
):

    torch.manual_seed(seed)

    rng = random.Random(seed)

    model = OriginModel(mode)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    counts = np.zeros(3)

    for case in cases:

        origins = len(
            case["gold_origins"]
        )

        propagation = len(
            case["gold_propagation"]
        )

        counts[0] += (
            len(case["candidates"])
            - origins
            - propagation
        )

        counts[1] += origins

        counts[2] += propagation

    weights = torch.tensor(

        counts.sum()
        / (
            3 * np.maximum(counts, 1)
        ),

        dtype=torch.float32

    ).clamp(max=30)

    path_kind = path_kind_for(mode)

    losses = []

    for epoch in range(EPOCHS):

        order = list(
            range(len(cases))
        )

        rng.shuffle(order)

        model.train()

        epoch_loss = []

        for start in range(
            0,
            len(order),
            BATCH_SIZE
        ):

            selected = [

                cases[i]

                for i in order[
                    start:start+BATCH_SIZE
                ]
            ]

            batch = make_batch(
                selected,
                path_kind=path_kind
            )

            optimizer.zero_grad()

            logits = model(batch)

            loss = F.cross_entropy(

                logits,
                batch["labels"],
                weight=weights
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0
            )

            optimizer.step()

            epoch_loss.append(
                loss.item()
            )

        losses.append(
            float(np.mean(epoch_loss))
        )

        if (
            epoch == 0
            or (epoch + 1) % 10 == 0
            or epoch + 1 == EPOCHS
        ):

            print(
                f"  epoch={epoch+1:03d} "
                f"loss={losses[-1]:.4f}"
            )

    return model.eval(), losses


# ============================================================
# PART 14 — EVALUATION
# ============================================================

def decode(
    batch,
    probabilities,
    labels,
    name,
    seed,
    fold
):

    case_rows = []
    node_rows = []

    for item in batch["meta"]:

        case = item["case"]

        start = item["start"]
        end = item["end"]

        ids = case["candidates"]

        predicted = labels[start:end]

        probs = probabilities[start:end]

        origins = {

            n for n, label in zip(
                ids, predicted
            )

            if label == 1
        }

        prop = {

            n for n, label in zip(
                ids, predicted
            )

            if label == 2
        }

        gold = set(
            case["gold_origins"]
        )

        gold_prop = set(
            case["gold_propagation"]
        )

        pred_first = (

            min(
                origins,
                key=lambda n: order_key(
                    case, n
                )
            )

            if origins else None
        )

        gold_first = case[
            "gold_first_origin"
        ]

        rank = np.nan

        if gold_first is not None:

            ordered = sorted(

                range(len(ids)),

                key=lambda i: (
                    -float(probs[i, 1]),
                    ids[i]
                )
            )

            rank = (
                ordered.index(
                    ids.index(gold_first)
                )
                + 1
            )

        # Determine whether cross evidence
        # actually changes the controlled answer.

        without_cross = dict(case)

        without_cross[
            "evidence_edges"
        ] = []

        local_origins, _, _ = derive_labels(
            without_cross
        )

        cross_needed = (
            local_origins != gold
        )

        case_rows.append({

            "fold": fold,

            "seed": seed,

            "model": name,

            "case_id": case["case_id"],

            "family_id": case["family_id"],

            "thread_id": case["thread_id"],

            "event_id": case["event_id"],

            "scenario": case["scenario"],

            "rule": case["evidence_rule"],

            "condition": case["condition"],

            "mutation_type": case[
                "mutation_type"
            ],

            "template_bank": case[
                "template_bank"
            ],

            "cross_needed": int(cross_needed),

            "has_target": int(bool(gold)),

            "pred_has_target": int(bool(origins)),

            "first_exact": int(
                pred_first == gold_first
            ),

            "set_exact": int(
                origins == gold
            ),

            "propagation_set_exact": int(
                prop == gold_prop
            ),

            "gold_first": gold_first or "",

            "pred_first": pred_first or "",

            "gold_origin_count": len(gold),

            "pred_origin_count": len(origins),

            "rank": rank
        })

        for i, node in enumerate(ids):

            true_label = (

                1 if node in gold

                else 2 if node in gold_prop

                else 0
            )

            node_rows.append({

                "fold": fold,

                "seed": seed,

                "model": name,

                "case_id": case["case_id"],

                "thread_id": case["thread_id"],

                "event_id": case["event_id"],

                "node_id": node,

                "gold_label": true_label,

                "pred_label": int(
                    predicted[i]
                ),

                "origin_probability": float(
                    probs[i, 1]
                )
            })

    return case_rows, node_rows


def evaluate(
    model,
    cases,
    mode,
    seed,
    fold,
    wrong_graph=False
):

    case_rows = []
    node_rows = []

    name = (
        mode + "_WrongGraph"
        if wrong_graph
        else mode
    )

    for start in range(
        0,
        len(cases),
        BATCH_SIZE
    ):

        selected = cases[
            start:start+BATCH_SIZE
        ]

        batch = make_batch(

            selected,

            wrong_graph=wrong_graph,

            path_kind=path_kind_for(mode)
        )

        if mode == "SymbolicOracle":

            oracle_labels = []

            for case in selected:

                origins, propagation, _ = (
                    derive_labels(case)
                )

                for node in case["candidates"]:

                    oracle_labels.append(

                        1 if node in origins

                        else 2 if node in propagation

                        else 0
                    )

            labels = np.asarray(
                oracle_labels
            )

            probs = np.eye(3)[labels]

        else:

            with torch.no_grad():

                logits = model(batch)

                probs = torch.softmax(
                    logits,
                    dim=-1
                ).numpy()

            labels = probs.argmax(axis=-1)

        cr, nr = decode(
            batch,
            probs,
            labels,
            name,
            seed,
            fold
        )

        case_rows.extend(cr)
        node_rows.extend(nr)

    return case_rows, node_rows


# ============================================================
# PART 15 — EVALUATION PROTOCOLS
#
# event:
#   held-out source event only
#
# event_type_template:
#   held-out source event
#   held-out mutation type
#   held-out natural-language templates
#
# event_rule:
#   held-out source event
#   held-out evidence rule
#
# No test event used in training.
# ============================================================


# =====================================================
# RESUME SUPPORT
# =====================================================

def load_existing(name):

    latest = RUN / name

    original = RECOVERY_SOURCE / name

    path = latest if latest.exists() else original

    if not path.exists():

        print("[MISSING]", path)

        return pd.DataFrame()

    print("[RECOVERY LOAD]", path)

    try:

        df = pd.read_csv(
            path,
            dtype={
                "case_id": str,
                "node_id": str,
                "thread_id": str,
                "family_id": str,
                "gold_first": str,
                "pred_first": str
            },
            on_bad_lines="skip",
            low_memory=False
        )

        print("[LOADED]", len(df))

        return df

    except Exception as e:

        print("[RECOVERY ERROR]", str(e))

        return pd.DataFrame()


old_cases = load_existing(
    "case_predictions.csv"
)

old_nodes = load_existing(
    "node_predictions.csv"
)

old_history = load_existing(
    "training_history.csv"
)


def select_group(df, fold, seed):

    if df.empty:
        return df

    return df[
        (df["fold"] == fold)
        &
        (df["seed"] == seed)
    ].copy()


def restore_group(fold, seed, test):

    c = select_group(
        old_cases, fold, seed
    )

    n = select_group(
        old_nodes, fold, seed
    )

    h = select_group(
        old_history, fold, seed
    )

    if c.empty or n.empty or h.empty:
        return None

    expected = {
        x["case_id"]: set(x["candidates"])
        for x in test
    }

    cross_expected = {
        x["case_id"]: set(x["candidates"])
        for x in test
        if x["evidence_edges"]
    }

    expected_models = (
        MODES + ["SymbolicOracle"]
    )

    if cross_expected:

        expected_models += [
            "EdgeGNN_6_WrongGraph"
        ]

    if set(c["model"]) != set(expected_models):
        return None

    if set(n["model"]) != set(expected_models):
        return None

    if set(h["model"]) != set(MODES):
        return None

    # Reject duplicate or incomplete records.

    if c.duplicated([
        "model", "case_id"
    ]).any():
        return None

    if n.duplicated([
        "model", "case_id", "node_id"
    ]).any():
        return None

    if h.duplicated([
        "model", "epoch"
    ]).any():
        return None

    required_case = [
        "first_exact",
        "set_exact",
        "propagation_set_exact",
        "gold_origin_count",
        "pred_origin_count"
    ]

    required_node = [
        "gold_label",
        "pred_label",
        "origin_probability"
    ]

    if c[required_case].isna().any().any():
        return None

    if n[required_node].isna().any().any():
        return None

    if h["loss"].isna().any():
        return None

    if not n["gold_label"].isin([0, 1, 2]).all():
        return None

    if not n["pred_label"].isin([0, 1, 2]).all():
        return None

    if not n["origin_probability"].between(0, 1).all():
        return None

    for model in expected_models:

        target = (
            cross_expected
            if model == "EdgeGNN_6_WrongGraph"
            else expected
        )

        mc = c[c["model"] == model]

        mn = n[n["model"] == model]

        if set(mc["case_id"]) != set(target):
            return None

        actual_nodes = {
            cid: set(g["node_id"])
            for cid, g in mn.groupby("case_id")
        }

        if actual_nodes != target:
            return None

    for model in MODES:

        mh = h[h["model"] == model]

        if set(mh["epoch"]) != set(
            range(1, EPOCHS + 1)
        ):
            return None

    for col in ["gold_first", "pred_first"]:

        c[col] = c[col].fillna("")

    return (
        c.to_dict("records"),
        n.to_dict("records"),
        h.to_dict("records")
    )


print("[RECOVERY READY]")


all_cases = []
all_nodes = []
fold_audit = []
history = []

selected_events = (
    events[:1]
    if args.smoke
    else events
)

for fold, test_event in enumerate(
    selected_events
):

    train = [
        c for c in records
        if c["event_id"] != test_event
    ]

    test = [
        c for c in records
        if c["event_id"] == test_event
    ]

    train_types = MUTATION_TYPES.copy()

    test_types = MUTATION_TYPES.copy()

    train_templates = "train"

    test_templates = "train"

    heldout_type = None

    heldout_rule = None

    if args.protocol == "event_type_template":

        heldout_type = MUTATION_TYPES[
            fold % len(MUTATION_TYPES)
        ]

        train_types = [
            t for t in MUTATION_TYPES
            if t != heldout_type
        ]

        test_types = [heldout_type]

        test_templates = "unseen"

    if args.protocol == "event_rule":

        heldout_rule = (
            "ANY"
            if fold % 2 == 0
            else "ALL_TWO"
        )

        train = [
            c for c in train
            if c["evidence_rule"]
            != heldout_rule
        ]

        test = [
            c for c in test
            if c["evidence_rule"]
            == heldout_rule
        ]

    assert train and test

    train_threads = {
        c["thread_id"] for c in train
    }

    test_threads = {
        c["thread_id"] for c in test
    }

    train_families = {
        c["family_id"] for c in train
    }

    test_families = {
        c["family_id"] for c in test
    }

    assert not (
        train_threads & test_threads
    )

    assert not (
        train_families & test_families
    )

    if args.smoke:

        # Preserve full matched families when
        # reducing the training workload.

        small_families = sorted(
            train_families
        )[:12]

        train = [
            c for c in train
            if c["family_id"]
            in small_families
        ]

    fold_audit.append({

        "fold": fold,

        "test_event": test_event,

        "train_cases": len(train),

        "test_cases": len(test),

        "heldout_type": heldout_type,

        "heldout_rule": heldout_rule,

        "train_templates": train_templates,

        "test_templates": test_templates,

        "thread_overlap": 0,

        "family_overlap": 0
    })

    print("\n" + "=" * 80)

    print(
        "FOLD:",
        fold + 1,
        "/",
        len(selected_events)
    )

    print("Test event:", test_event)

    print("Train cases:", len(train))

    print("Test cases:", len(test))

    print("Held-out type:", heldout_type)

    print("Held-out rule:", heldout_rule)

    train = prepare_cases(

        train,
        train_types,
        train_templates
    )

    test = prepare_cases(

        test,
        test_types,
        test_templates
    )

    if args.protocol == "event_type_template":

        assert not {

            c["mutation_type"]
            for c in train

        } & {

            c["mutation_type"]
            for c in test
        }


    for seed in SEEDS:

        recovered = restore_group(
            fold,
            seed,
            test
        )

        if recovered is not None:

            cr, nr, hr = recovered

            all_cases.extend(cr)

            all_nodes.extend(nr)

            history.extend(hr)

            print(
                "[RESUME SKIP]",
                "fold=", fold + 1,
                "seed=", seed,
                "models=", len(MODES),
                "cases=", len(cr),
                "nodes=", len(nr)
            )

            continue

        print(
            "[RESUME TRAIN]",
            "fold=", fold + 1,
            "seed=", seed
        )

        cr, nr = evaluate(
            None,
            test,
            "SymbolicOracle",
            seed,
            fold
        )

        assert all(
            r["first_exact"] == 1
            for r in cr
        )

        all_cases.extend(cr)

        all_nodes.extend(nr)

        for mode in MODES:

            print(
                "\nTRAIN:",
                mode,
                "SEED:",
                seed
            )

            model, losses = train_model(
                mode,
                train,
                seed
            )

            for epoch, value in enumerate(
                losses,
                start=1
            ):

                history.append({

                    "fold": fold,

                    "seed": seed,

                    "model": mode,

                    "epoch": epoch,

                    "loss": value
                })

            cr, nr = evaluate(

                model,
                test,
                mode,
                seed,
                fold
            )

            all_cases.extend(cr)

            all_nodes.extend(nr)

            exact = np.mean([
                r["first_exact"]
                for r in cr
            ])

            print(
                f"{mode}: "
                f"FirstExact={exact:.4f}"
            )

            # Controlled inference intervention:
            # remove injected reference edges,
            # keep original labels for evaluation.

            if mode == "EdgeGNN_6":

                cross_cases = [
                    c for c in test
                    if c["evidence_edges"]
                ]

                if cross_cases:

                    cr, nr = evaluate(

                        model,

                        cross_cases,

                        mode,

                        seed,

                        fold,

                        wrong_graph=True
                    )

                    all_cases.extend(cr)

                    all_nodes.extend(nr)

        atomic_csv(all_cases, RUN / "case_predictions.csv")

        atomic_csv(all_nodes, RUN / "node_predictions.csv")

        atomic_csv(history, RUN / "training_history.csv")


# ============================================================
# PART 16 — METRICS
# ============================================================


print("[SAVING FINAL RECOVERED RESULTS]")

atomic_csv(
    all_cases,
    RUN / "case_predictions.csv"
)

atomic_csv(
    all_nodes,
    RUN / "node_predictions.csv"
)

atomic_csv(
    history,
    RUN / "training_history.csv"
)

case_df = pd.DataFrame(all_cases)

node_df = pd.DataFrame(all_nodes)

assert not case_df.duplicated([
    "seed",
    "model",
    "case_id"
]).any()


def calculate_metrics(c, n):

    pos = c[
        c["has_target"] == 1
    ]

    neg = c[
        c["has_target"] == 0
    ]

    oy = (
        n["gold_label"] == 1
    ).astype(int)

    op = (
        n["pred_label"] == 1
    ).astype(int)

    py = (
        n["gold_label"] == 2
    ).astype(int)

    pp = (
        n["pred_label"] == 2
    ).astype(int)

    propagation = n[
        n["gold_label"] == 2
    ]

    return {

        "cases": len(c),

        "source_threads": c[
            "thread_id"
        ].nunique(),

        "FirstExact": c[
            "first_exact"
        ].mean(),

        "PositiveFirstExact": pos[
            "first_exact"
        ].mean(),

        "NoEventAccuracy": neg[
            "first_exact"
        ].mean(),

        "OriginSetExact": c[
            "set_exact"
        ].mean(),

        "OriginF1": f1_score(
            oy,
            op,
            zero_division=0
        ),

        "OriginAP": (
            average_precision_score(
                oy,
                n["origin_probability"]
            )
            if oy.sum()
            else np.nan
        ),

        "PropagationF1": (
            f1_score(
                py,
                pp,
                zero_division=0
            )
            if py.sum()
            else np.nan
        ),

        "PropagationAsOriginRate": (

            (
                propagation["pred_label"]
                == 1
            ).mean()

            if len(propagation)
            else np.nan
        ),

        "MRR": (
            (1 / pos["rank"]).mean()
            if len(pos)
            else np.nan
        )
    }


reports = []

for (seed, model), c in (
    case_df.groupby(["seed", "model"])
):

    n = node_df[

        (node_df["seed"] == seed)

        &

        (node_df["model"] == model)
    ]

    subsets = {

        "ALL": c,

        "LOCAL": c[
            c["condition"] == "LOCAL"
        ],

        "CROSS": c[
            c["condition"] != "LOCAL"
        ],

        "CROSS_NEEDED": c[
            c["cross_needed"] == 1
        ],

        "ANY": c[
            c["rule"] == "ANY"
        ],

        "ALL_TWO": c[
            c["rule"] == "ALL_TWO"
        ]
    }

    for kind in MUTATION_TYPES:

        subsets[kind] = c[
            c["mutation_type"] == kind
        ]

    for name, sub in subsets.items():

        if sub.empty:
            continue

        ns = n[
            n["case_id"].isin(
                sub["case_id"]
            )
        ]

        reports.append({

            "seed": seed,

            "model": model,

            "subset": name,

            **calculate_metrics(
                sub,
                ns
            )
        })

metrics = pd.DataFrame(reports)

metrics.to_csv(

    RUN / "metrics_by_seed.csv",

    index=False
)

mean = metrics.groupby([

    "model",
    "subset"

]).mean(
    numeric_only=True

).drop(

    columns=["seed"]

).reset_index()

mean.to_csv(

    RUN / "mean_metrics.csv",

    index=False
)


# ============================================================
# PART 17 — MATCHED COUNTERFACTUAL PERFORMANCE
# ============================================================

pair_rows = []

for (seed, model), group in (
    case_df.groupby(["seed", "model"])
):

    lookup = group.set_index(
        "case_id"
    )

    for pair in counterfactual_pairs:

        a = pair["local_case_id"]

        b = pair["cross_case_id"]

        if (
            a not in lookup.index
            or b not in lookup.index
        ):
            continue

        first = lookup.loc[a]

        second = lookup.loc[b]

        pair_rows.append({

            "seed": seed,

            "model": model,

            "family_id": pair["family_id"],

            "thread_id": pair["thread_id"],

            "event_id": pair["event_id"],

            "rule": pair["rule"],

            "PairSetExact": int(

                first["set_exact"] == 1

                and second["set_exact"] == 1
            )
        })

pair_df = pd.DataFrame(pair_rows)

if not pair_df.empty:

    pair_df.to_csv(

        RUN / "counterfactual_predictions.csv",

        index=False
    )

    pair_report = pair_df.groupby([

        "seed",
        "model"

    ])["PairSetExact"].mean().reset_index()

    pair_report.to_csv(

        RUN / "counterfactual_metrics.csv",

        index=False
    )

    print("\n========== COUNTERFACTUAL ==========")

    print(

        pair_report.groupby(
            "model"
        )["PairSetExact"].agg([

            "mean",
            "std"

        ]).round(4)
    )


# ============================================================
# PART 18 — MATCHED GRAPH INTERVENTION
# ============================================================

gnn = case_df[
    case_df["model"] == "EdgeGNN_6"
]

wrong = case_df[
    case_df["model"]
    == "EdgeGNN_6_WrongGraph"
]

if not wrong.empty:

    paired = gnn.merge(

        wrong,

        on=[
            "seed",
            "case_id"
        ],

        suffixes=(
            "_correct",
            "_wrong"
        )
    )

    paired["delta_first"] = (

        paired["first_exact_correct"]

        - paired["first_exact_wrong"]
    )

    paired["delta_set"] = (

        paired["set_exact_correct"]

        - paired["set_exact_wrong"]
    )

    paired.to_csv(

        RUN / "paired_graph_effect.csv",

        index=False
    )

    print("\n========== GRAPH INTERVENTION ==========")

    print(

        paired.groupby("seed")[[

            "delta_first",
            "delta_set"

        ]].mean().round(4)
    )

    necessary = paired[
        paired["cross_needed_correct"] == 1
    ]

    if not necessary.empty:

        print("\nCROSS_NEEDED ONLY")

        print(

            necessary.groupby(
                "seed"
            )[[

                "delta_first",
                "delta_set"

            ]].mean().round(4)
        )


# ============================================================
# PART 19 — FINAL REPORT
# ============================================================

columns = [

    "model",
    "cases",
    "FirstExact",
    "PositiveFirstExact",
    "NoEventAccuracy",
    "OriginSetExact",
    "OriginF1",
    "PropagationF1",
    "MRR"
]

for subset in [

    "ALL",
    "LOCAL",
    "CROSS",
    "CROSS_NEEDED",
    "ANY",
    "ALL_TWO",

    *MUTATION_TYPES
]:

    result = mean[
        mean["subset"] == subset
    ]

    if result.empty:
        continue

    print("\n" + "=" * 100)

    print("RESULTS:", subset)

    print("=" * 100)

    print(

        result[columns]
        .round(4)
        .to_string(index=False)
    )

oracle = case_df[
    case_df["model"] == "SymbolicOracle"
]

assert oracle["first_exact"].mean() == 1

assert oracle["set_exact"].mean() == 1

audit = {

    **dataset_audit,

    "protocol": args.protocol,

    "smoke": args.smoke,

    "models": MODES,

    "seeds": SEEDS,

    "epochs": EPOCHS,

    "completed_folds": len(
        selected_events
    ),

    "encoder": (
        "sentence-transformers/all-MiniLM-L6-v2"
    ),

    "frozen_encoder": True,

    "artificial_role_as_model_input": False,

    "gold_as_model_input": False,

    "scenario_as_model_input": False,

    "mutation_type_as_model_input": False,

    "rule_supplied_as_natural_language": True,

    "test_parameter_selection": False,

    "pretraining_data_overlap": "UNKNOWN",

    "evidence_gru_receives_cross_paths": True,

    "transformer_receives_cross_paths": True,

    "original_reply_graph_preserved": True,

    "injected_reference_edges": True,

    "independent_real_world_gold": False,

    "prediction_rows": len(case_df),

    "node_prediction_rows": len(node_df),

    "fold_details": fold_audit
}

save_json(

    RUN / "final_audit.json",

    audit
)

print("\n========== FINAL AUDIT ==========")

print(
    json.dumps(audit, indent=2)
)

print("\nOUTPUT:", RUN)

print("[DONE] STEP 151")
