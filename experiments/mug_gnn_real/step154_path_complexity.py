import ast
import gc
import json
import time
import random

from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================================
# CONFIGURATION
# ==========================================================

OUT = Path("outputs/mug_gnn_real/step154")

OUT.mkdir(parents=True, exist_ok=True)

SOURCE = Path(
    "experiments/mug_gnn_real/"
    "step151_natural_language_graph.py"
)

assert SOURCE.exists(), SOURCE

HIDDEN = 64
TEXT_DIM = 384

SIZES = [25, 100, 200]

DENSITIES = [1, 2, 3, 4, 6, 8]

SEEDS = [42, 43, 44]

WARMUP = 1
REPEATS = 3

torch.set_num_threads(4)

DEVICE = "cpu"

MODES = [
    "EdgeGNN_4",
    "EvidenceGRU",
    "EvidenceGRU_Shared",
    "EvidenceTransformer"
]

print("=" * 80)
print("STEP 154 — EVIDENCE PATH COMPLEXITY STRESS TEST")
print("=" * 80)

print("Device:", DEVICE)
print("CPU threads:", torch.get_num_threads())
print("Graph sizes:", SIZES)
print("Requested evidence fan-in:", DENSITIES)
print("Seeds:", SEEDS)


# ==========================================================
# PART 1 — REUSE STEP151 MODEL DEFINITIONS
#
# Extract definitions without executing the original
# training script.
# ==========================================================

tree = ast.parse(SOURCE.read_text())

required = {
    "get_incoming",
    "paths_to",
    "make_batch",
    "path_kind_for",
    "RelationLayer",
    "OriginModel"
}

selected = []

for node in tree.body:

    if isinstance(
        node,
        (ast.FunctionDef, ast.ClassDef)
    ):

        if node.name in required:

            selected.append(node)

assert {x.name for x in selected} == required

module = ast.Module(
    body=selected,
    type_ignores=[]
)

exec(
    compile(
        module,
        str(SOURCE),
        "exec"
    ),
    globals()
)

print("[PASS] Original Step151 architectures loaded")


# ==========================================================
# PART 2 — SYNTHETIC SCALABILITY GRAPHS
#
# Fixed maximum depth = 4.
# Vary graph size and reference-edge density.
#
# Each edge points from an earlier layer
# to the next layer.
#
# Synthetic graphs are for computational benchmarking,
# not real-world origin localization accuracy.
# ==========================================================

def build_graph(size, density, seed):

    fan_in = int(density)

    assert fan_in in [1, 2, 3, 4, 6, 8]

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    root = "root"

    layers = [[root]]

    remaining = size - 1

    for d in range(4):

        width = (
            remaining // 4
            + int(d < remaining % 4)
        )

        layers.append([
            f"layer{d+1}_node{i}"
            for i in range(width)
        ])

    ids = [
        node
        for layer in layers
        for node in layer
    ]

    assert len(ids) == size

    parent = {}
    references = []
    timestamps = {root: 0.0}

    for d in range(1, len(layers)):

        previous = layers[d-1]

        for i, node in enumerate(layers[d]):

            # Preserve one reply parent per node.

            p = previous[i % len(previous)]

            parent[node] = p
            timestamps[node] = float(d)

            # Add distinct evidence parents.

            available = [
                x for x in previous
                if x != p
            ]

            effective_fan_in = min(
                fan_in,
                len(previous)
            )

            # Same randomized ordering across fan-in
            # conditions gives nested edge sets.

            local_rng = random.Random(
                seed * 1000003 + d * 10007 + i
            )

            local_rng.shuffle(available)

            extra_parents = available[
                :effective_fan_in - 1
            ]

            for extra in extra_parents:

                references.append([
                    extra,
                    node
                ])

    # Same node features across fan-in conditions.

    features = np_rng.normal(
        size=(size, TEXT_DIM)
    ).astype(np.float32)

    features /= np.maximum(
        np.linalg.norm(
            features,
            axis=1,
            keepdims=True
        ),
        1e-8
    )

    case = {

        "case_id":
            f"N{size}_K{fan_in}_S{seed}",

        "node_ids": ids,
        "root_id": root,
        "parent": parent,
        "evidence_edges": references,
        "timestamps": timestamps,
        "features": features,
        "candidates": ids[1:],

        # Placeholder labels only.
        # No task accuracy evaluation.

        "gold_origins": [],
        "gold_propagation": [],
        "gold_first_origin": None
    }

    assert len(parent) == size - 1

    assert len({
        tuple(edge)
        for edge in references
    }) == len(references)

    incoming_count = defaultdict(int)

    for child, p in parent.items():

        assert timestamps[p] < timestamps[child]
        incoming_count[child] += 1

    for p, child in references:

        assert timestamps[p] < timestamps[child]

        assert parent[child] != p

        incoming_count[child] += 1

    # Verify actual incoming degree.

    for d in range(1, len(layers)):

        expected = min(
            fan_in,
            len(layers[d-1])
        )

        for node in layers[d]:

            assert incoming_count[node] == expected

    return case, layers



# ==========================================================
# PART 3 — GRAPH COMPUTATIONAL WORKLOAD
#
# Count the exact number of directed paths and
# total path tokens without enumerating them.
# ==========================================================

def workload(case):

    incoming = get_incoming(
        case,
        include_evidence=True
    )

    path_count = {}

    token_count = {}

    for node in case["node_ids"]:

        parents = incoming[node]

        if not parents:

            path_count[node] = 1

            token_count[node] = 1

        else:

            path_count[node] = sum(

                path_count[p]

                for p, _ in parents
            )

            token_count[node] = sum(

                token_count[p]
                + path_count[p]

                for p, _ in parents
            )

    candidates = case["candidates"]

    paths = sum(

        path_count[n]

        for n in candidates
    )

    tokens = sum(

        token_count[n]

        for n in candidates
    )

    # Each distinct path prefix is encoded once
    # by the shared GRU.

    shared_steps = sum(
        path_count.values()
    )

    edges = (

        len(case["parent"])

        + len(case["evidence_edges"])
    )

    return {

        "nodes": len(case["node_ids"]),

        "reply_edges": len(case["parent"]),

        "reference_edges":
            len(case["evidence_edges"]),

        "total_edges": edges,

        "evidence_paths": paths,

        "path_tokens": tokens,

        "shared_gru_steps": shared_steps,

        "gnn_message_count": edges * 4,

        "max_paths_per_candidate": max(

            path_count[n]

            for n in candidates
        )
    }


# ==========================================================
# PART 4 — SHARED PREFIX GRU
#
# A stronger efficiency baseline.
#
# Reuse hidden states of shared path prefixes.
# Preserve every distinct path state, rather than
# merging paths before applying the GRU.
# ==========================================================

def build_shared_plan(case, layers):

    incoming = get_incoming(
        case,
        include_evidence=True
    )

    ids = case["node_ids"]

    index = {
        n: i for i, n in enumerate(ids)
    }

    previous_map = {
        case["root_id"]: [0]
    }

    plan = []

    for layer in layers[1:]:

        parent_state_indices = []

        node_indices = []

        relation_indices = []

        owners = []

        current_map = {}

        position = 0

        for node in layer:

            state_ids = []

            for parent, relation in incoming[node]:

                for previous in previous_map[parent]:

                    parent_state_indices.append(
                        previous
                    )

                    node_indices.append(
                        index[node]
                    )

                    relation_indices.append(
                        relation
                    )

                    owners.append(
                        index[node] - 1
                    )

                    state_ids.append(position)

                    position += 1

            current_map[node] = state_ids

        plan.append({

            "previous": torch.tensor(
                parent_state_indices,
                dtype=torch.long
            ),

            "nodes": torch.tensor(
                node_indices,
                dtype=torch.long
            ),

            "relations": torch.tensor(
                relation_indices,
                dtype=torch.long
            ),

            "owners": torch.tensor(
                owners,
                dtype=torch.long
            )
        })

        previous_map = current_map

    return plan


def shared_gru_forward(model, batch, plan):

    h = model.encoder(batch["x"])

    root_token = (

        h[0]

        + model.path_relation(
            torch.tensor(2)
        )
    ).reshape(1, 1, HIDDEN)

    _, state = model.gru(root_token)

    n = len(batch["candidates"])

    pooled = torch.zeros(
        n,
        HIDDEN,
        dtype=h.dtype
    )

    counts = torch.zeros(
        n,
        dtype=h.dtype
    )

    for layer in plan:

        tokens = (

            h[layer["nodes"]]

            + model.path_relation(
                layer["relations"]
            )
        ).unsqueeze(1)

        initial = state[
            :, layer["previous"], :
        ].contiguous()

        _, state = model.gru(
            tokens,
            initial
        )

        representations = state[0]

        pooled.index_add_(

            0,

            layer["owners"],

            representations
        )

        counts.index_add_(

            0,

            layer["owners"],

            torch.ones(
                len(layer["owners"]),
                dtype=h.dtype
            )
        )

    pooled /= counts.clamp(
        min=1
    ).unsqueeze(1)

    root = h[batch["roots"]]

    return model.classifier(

        torch.cat(
            [pooled, root],
            dim=-1
        )
    )


# ==========================================================
# PART 5 — MODEL PREPARATION
# ==========================================================

def create_models(seed):

    torch.manual_seed(seed)

    gnn = OriginModel(
        "EdgeGNN_4"
    ).eval()

    gru = OriginModel(
        "EvidenceGRU"
    ).eval()

    transformer = OriginModel(
        "EvidenceTransformer"
    ).eval()

    # Same GRU weights in both implementations.

    return {

        "EdgeGNN_4": gnn,

        "EvidenceGRU": gru,

        "EvidenceGRU_Shared": gru,

        "EvidenceTransformer": transformer
    }


def prepare_input(mode, case, layers):

    if mode == "EvidenceGRU_Shared":

        batch = make_batch(

            [case],

            path_kind=None
        )

        plan = build_shared_plan(
            case,
            layers
        )

        return batch, plan

    path_kind = path_kind_for(mode)

    batch = make_batch(

        [case],

        path_kind=path_kind
    )

    return batch, None


def forward_model(mode, model, prepared):

    batch, plan = prepared

    if mode == "EvidenceGRU_Shared":

        return shared_gru_forward(
            model,
            batch,
            plan
        )

    return model(batch)


# ==========================================================
# PART 6 — TIMING FUNCTIONS
# ==========================================================

def benchmark(fn):

    for _ in range(WARMUP):

        fn()

    elapsed = []

    for _ in range(REPEATS):

        start = time.perf_counter()

        result = fn()

        end = time.perf_counter()

        elapsed.append(

            (end - start) * 1000

        )

        del result

    return {

        "median_ms":
            float(np.median(elapsed)),

        "mean_ms":
            float(np.mean(elapsed)),

        "std_ms":
            float(np.std(elapsed))
    }


# ==========================================================
# PART 7 — BENCHMARK EXPERIMENTS
# ==========================================================

results = []

audits = []

for seed in SEEDS:

    models = create_models(seed)

    for size in SIZES:

        for density in DENSITIES:

            case, layers = build_graph(
                size,
                density,
                seed
            )

            info = workload(case)

            expected_max_paths = 1

            for depth_index in range(2, len(layers)):

                expected_max_paths *= min(
                    int(density),
                    len(layers[depth_index - 1])
                )

            assert (
                info["max_paths_per_candidate"]
                == expected_max_paths
            ), (
                size,
                density,
                expected_max_paths,
                info["max_paths_per_candidate"]
            )


            print("\n" + "-" * 80)

            print(
                f"Seed={seed} "
                f"Nodes={size} "
                f"FanIn={density}"
            )

            print(
                f"Edges={info['total_edges']} "
                f"Paths={info['evidence_paths']} "
                f"PathTokens={info['path_tokens']}"
            )

            # Validate that shared prefix computation
            # reproduces the original EvidenceGRU output.

            with torch.inference_mode():

                original_input = prepare_input(

                    "EvidenceGRU",

                    case,

                    layers
                )

                shared_input = prepare_input(

                    "EvidenceGRU_Shared",

                    case,

                    layers
                )

                original_logits = forward_model(

                    "EvidenceGRU",

                    models["EvidenceGRU"],

                    original_input
                )

                shared_logits = forward_model(

                    "EvidenceGRU_Shared",

                    models["EvidenceGRU_Shared"],

                    shared_input
                )

                max_error = (

                    original_logits
                    - shared_logits

                ).abs().max().item()

                assert torch.allclose(

                    original_logits,

                    shared_logits,

                    atol=1e-5,

                    rtol=1e-4

                ), (
                    "Shared GRU mismatch",
                    max_error
                )

                actual_tokens = int(

                    original_input[0][
                        "path_lengths"
                    ].sum().item()
                )

                assert actual_tokens == info[
                    "path_tokens"
                ]

                actual_paths = len(

                    original_input[0][
                        "path_lengths"
                    ]
                )

                assert actual_paths == info[
                    "evidence_paths"
                ]

            audits.append({

                "seed": seed,

                "size": size,

                "density": density,

                "shared_gru_max_error":
                    max_error,

                "path_count_verified": True,

                "shared_gru_equivalent": True
            })

            del original_input
            del shared_input
            del original_logits
            del shared_logits

            # Randomize benchmarking order to reduce
            # systematic timing-order effects.

            order = MODES.copy()

            random.Random(
                seed + size + int(density * 100)
            ).shuffle(order)

            for mode in order:

                model = models[mode]

                gc.collect()

                prepared = prepare_input(
                    mode,
                    case,
                    layers
                )

                with torch.inference_mode():

                    prep_time = benchmark(

                        lambda:
                        prepare_input(
                            mode,
                            case,
                            layers
                        )
                    )

                    forward_time = benchmark(

                        lambda:
                        forward_model(
                            mode,
                            model,
                            prepared
                        )
                    )

                    total_time = benchmark(

                        lambda:
                        forward_model(

                            mode,

                            model,

                            prepare_input(
                                mode,
                                case,
                                layers
                            )
                        )
                    )

                    logits = forward_model(
                        mode,
                        model,
                        prepared
                    )

                    assert logits.shape == (

                        size - 1,

                        3
                    )

                    assert torch.isfinite(
                        logits
                    ).all()

                row = {

                    "seed": seed,

                    "size": size,

                    "density": density,

                    "model": mode,

                    **info,

                    "parameters": sum(

                        p.numel()

                        for p in model.parameters()
                    ),

                    "prepare_ms":
                        prep_time["median_ms"],

                    "forward_ms":
                        forward_time["median_ms"],

                    "total_ms":
                        total_time["median_ms"],

                    "total_std_ms":
                        total_time["std_ms"],

                    "nodes_per_second":

                        (size - 1)
                        * 1000
                        / total_time["median_ms"]
                }

                results.append(row)

                print(

                    f"{mode:24s} "

                    f"Prep={row['prepare_ms']:8.3f} ms "

                    f"Forward={row['forward_ms']:8.3f} ms "

                    f"Total={row['total_ms']:8.3f} ms"
                )

                del prepared
                del logits

            pd.DataFrame(results).to_csv(

                OUT / "benchmark_results.csv",

                index=False
            )


# ==========================================================
# PART 8 — FINAL COMPARISON
# ==========================================================

df = pd.DataFrame(results)

expected = (

    len(SEEDS)

    * len(SIZES)

    * len(DENSITIES)

    * len(MODES)
)

assert len(df) == expected

summary = df.groupby([

    "size",

    "density",

    "model"

])[[
    "prepare_ms",
    "forward_ms",
    "total_ms",
    "nodes_per_second",
    "parameters",
    "total_edges",
    "reference_edges",
    "evidence_paths",
    "path_tokens",
    "shared_gru_steps",
    "gnn_message_count"

]].mean().reset_index()

summary.to_csv(

    OUT / "mean_benchmark_results.csv",

    index=False
)

latency = summary.pivot_table(

    index=["size", "density"],

    columns="model",

    values="total_ms"
)

for baseline in [

    "EvidenceGRU",

    "EvidenceGRU_Shared",

    "EvidenceTransformer"
]:

    latency[
        "GNN_speedup_vs_" + baseline
    ] = (

        latency[baseline]

        / latency["EdgeGNN_4"]
    )

latency.to_csv(

    OUT / "speedup_summary.csv"
)

# Compare growth from 25 to 1000 nodes.

growth_rows = []

for density in DENSITIES:

    for model in MODES:

        g = summary[

            (summary["density"] == density)

            &

            (summary["model"] == model)

        ].set_index("size")

        small = g.loc[min(SIZES), "total_ms"]

        large = g.loc[max(SIZES), "total_ms"]

        growth_rows.append({

            "density": density,

            "model": model,

            "latency_smallest_graph": small,

            "latency_largest_graph": large,

            "graph_growth": max(SIZES) / min(SIZES),

            "latency_growth": large / small
        })

growth = pd.DataFrame(growth_rows)

growth.to_csv(

    OUT / "scalability_growth.csv",

    index=False
)

work = df[

    df["model"] == "EdgeGNN_4"

].groupby([

    "size",

    "density"

])[[
    "total_edges",
    "reference_edges",
    "evidence_paths",
    "path_tokens",
    "shared_gru_steps",
    "gnn_message_count",
    "max_paths_per_candidate"

]].mean().reset_index()

work["path_prefix_reuse_ratio"] = (

    work["path_tokens"]

    / work["shared_gru_steps"]
)

work.to_csv(

    OUT / "computational_workload.csv",

    index=False
)


# ==========================================================
# PART 9 — AUDIT
# ==========================================================

pd.DataFrame(audits).to_csv(

    OUT / "equivalence_audit.csv",

    index=False
)

audit = {

    "completed_benchmarks": len(df),

    "expected_benchmarks": expected,

    "models": MODES,

    "sizes": SIZES,

    "densities": DENSITIES,

    "seeds": SEEDS,

    "cpu_threads": torch.get_num_threads(),

    "hidden_dimension": HIDDEN,

    "text_dimension": TEXT_DIM,

    "warmup": WARMUP,

    "timed_repeats": REPEATS,

    "maximum_graph_depth": 4,

    "random_initialized_weights": True,

    "new_model_training": False,

    "same_graph_inputs_across_models": True,

    "shared_gru_output_equivalence_verified": True,

    "maximum_shared_gru_error": max(

        x["shared_gru_max_error"]

        for x in audits
    ),

    "includes_input_preparation": True,

    "includes_text_embedding_time": False,

    "accuracy_evaluated": False,

    "peak_memory_evaluated": False,

    "synthetic_scalability_graphs": True
}

(OUT / "final_audit.json").write_text(

    json.dumps(
        audit,
        indent=2
    )
)



# ==========================================================
# ADDITIONAL ANALYSIS — PATH COMPLEXITY
# ==========================================================

complexity = []

for size in SIZES:

    for mode in MODES:

        g = summary[
            (summary["size"] == size)
            &
            (summary["model"] == mode)
        ].set_index("density")

        baseline = float(
            g.loc[1, "total_ms"]
        )

        for fan_in in DENSITIES:

            current = float(
                g.loc[fan_in, "total_ms"]
            )

            complexity.append({

                "size": size,

                "fan_in": fan_in,

                "model": mode,

                "latency_ms": current,

                "latency_growth_vs_tree":
                    current / baseline,

                "evidence_paths": float(
                    g.loc[fan_in, "evidence_paths"]
                ),

                "total_edges": float(
                    g.loc[fan_in, "total_edges"]
                ),

                "path_tokens": float(
                    g.loc[fan_in, "path_tokens"]
                ),

                "shared_gru_steps": float(
                    g.loc[fan_in, "shared_gru_steps"]
                ),

                "gnn_message_count": float(
                    g.loc[fan_in, "gnn_message_count"]
                )
            })

complexity_df = pd.DataFrame(complexity)

complexity_df.to_csv(
    OUT / "path_complexity_results.csv",
    index=False
)

# Paired comparisons across the same graph seeds.

keys = ["seed", "size", "density"]

gnn = df[
    df["model"] == "EdgeGNN_4"
][keys + ["total_ms"]]

shared = df[
    df["model"] == "EvidenceGRU_Shared"
][keys + ["total_ms"]]

paired = gnn.merge(
    shared,
    on=keys,
    suffixes=("_gnn", "_shared"),
    validate="one_to_one"
)

assert len(paired) == (
    len(SEEDS) * len(SIZES) * len(DENSITIES)
)

paired["speedup_vs_shared"] = (
    paired["total_ms_shared"]
    /
    paired["total_ms_gnn"]
)

paired["gnn_faster"] = (
    paired["total_ms_gnn"]
    <
    paired["total_ms_shared"]
)

paired.to_csv(
    OUT / "paired_speedup_vs_shared.csv",
    index=False
)

paired_summary = paired.groupby(
    ["size", "density"]
).agg(

    gnn_ms=("total_ms_gnn", "mean"),

    shared_gru_ms=("total_ms_shared", "mean"),

    mean_paired_speedup=(
        "speedup_vs_shared", "mean"
    ),

    min_paired_speedup=(
        "speedup_vs_shared", "min"
    ),

    max_paired_speedup=(
        "speedup_vs_shared", "max"
    ),

    gnn_wins=("gnn_faster", "sum"),

    tested_seeds=("seed", "count")

).reset_index()

paired_summary = paired_summary.rename(
    columns={"density": "fan_in"}
)

paired_summary.to_csv(
    OUT / "shared_gru_comparison.csv",
    index=False
)

print("\n========== PATH COMPLEXITY RESULTS ==========")

print(
    complexity_df.round(3).to_string(index=False)
)

print("\n========== GNN VS SHARED GRU ==========")

print(
    paired_summary.round(3).to_string(index=False)
)

# Clarify the meaning of the experimental parameter.

audit["experiment"] = "path_complexity_stress_test"

audit["fan_in_levels"] = DENSITIES

audit["density_column_meaning"] = (
    "requested incoming edges per node, "
    "clipped by previous-layer width"
)

audit["nested_evidence_edge_sets"] = True

audit["same_features_across_fan_in"] = True

audit["task_accuracy_evaluated"] = False

audit["path_counts_verified"] = True

(OUT / "final_audit.json").write_text(
    json.dumps(audit, indent=2)
)


# ==========================================================
# PART 10 — PRINT REPORT
# ==========================================================

print("\n" + "=" * 100)

print("COMPUTATIONAL WORKLOAD")

print("=" * 100)

print(

    work.round(3).to_string(
        index=False
    )
)

print("\n" + "=" * 100)

print("SPEEDUP COMPARISON")

print("=" * 100)

print(

    latency.round(3).to_string()
)

print("\n" + "=" * 100)

print("SCALABILITY GROWTH")

print("=" * 100)

print(

    growth.round(3).to_string(
        index=False
    )
)

print("\n========== FINAL AUDIT ==========")

print(
    json.dumps(audit, indent=2)
)

print("\n[DONE] STEP 154")
print("Output:", OUT)
