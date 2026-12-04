import gc
import json
import time
import random

from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F

# ==========================================================
# CONFIGURATION
# ==========================================================

OUT = Path("outputs/mug_gnn_real/step155")
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = Path(
    "experiments/mug_gnn_real/"
    "step154_path_complexity.py"
)

assert SOURCE.exists(), SOURCE

SEEDS = [42, 43, 44]

TRAIN_SIZES = [33, 49]
TEST_SIZES = [49, 100, 200]

FAN_INS = [1, 2, 3, 4, 6, 8]

TRAIN_GRAPHS_PER_FAN = 6
TEST_GRAPHS_PER_CONDITION = 6

EPOCHS = 12
LR = 0.003

HIDDEN = 64
TEXT_DIM = 384

VALUE_DIM = 32

WARMUP = 1
REPEATS = 3

MODELS = [
    "EdgeGNN_4",
    "EvidenceGRU_Shared"
]

torch.set_num_threads(4)

# ==========================================================
# PART 1 — REUSE VERIFIED STEP154 ARCHITECTURES
#
# Execute definitions only.
# Do not execute Step154 benchmark loops.
# ==========================================================

source_code = SOURCE.read_text()

marker = "# PART 7 — BENCHMARK EXPERIMENTS"

assert source_code.count(marker) == 1

prefix = source_code.split(marker)[0]

prefix = prefix.replace(
    "outputs/mug_gnn_real/step154",
    "outputs/mug_gnn_real/step155"
)

namespace = {
    "__name__": "step154_reused"
}

exec(
    compile(prefix, str(SOURCE), "exec"),
    namespace
)

OriginModel = namespace["OriginModel"]

build_graph = namespace["build_graph"]

prepare_input = namespace["prepare_input"]

forward_model = namespace["forward_model"]

workload = namespace["workload"]

print("[PASS] Step154 architectures loaded")

# ==========================================================
# PART 2 — STRUCTURED SEMANTIC FEATURES
#
# Input features:
#
#   ROOT
#   EVIDENCE
#   CLAIM
#   BACKGROUND
#
#   Observed categorical claim value.
#
# Origin and propagation labels are NOT input features.
# ==========================================================

ROLE_ROOT = 0
ROLE_EVIDENCE = 1
ROLE_CLAIM = 2
ROLE_BG = 3

LABEL_NORMAL = 0
LABEL_ORIGIN = 1
LABEL_PROPAGATION = 2


def make_features(roles, values, ids):

    x = np.zeros(
        (len(ids), TEXT_DIM),
        dtype=np.float32
    )

    for i, node in enumerate(ids):

        role = roles[node]

        x[i, role] = 1.0

        value = values.get(node)

        if value is not None:

            assert 0 <= value < VALUE_DIM

            x[i, 4 + value] = 1.0

    x /= np.maximum(
        np.linalg.norm(
            x,
            axis=1,
            keepdims=True
        ),
        1e-8
    )

    return x


# ==========================================================
# PART 3 — GOLD LABEL GENERATION
#
# A claim is supported if a matching evidence value
# is reachable through reply/reference edges.
#
# An unsupported claim is propagation if an earlier
# unsupported same-value claim exists on its reply path.
#
# Otherwise it is an independent unsupported origin.
# ==========================================================

def incoming_edges(case):

    incoming = defaultdict(list)

    for child, parent in case["parent"].items():

        incoming[child].append(parent)

    for parent, child in case["evidence_edges"]:

        incoming[child].append(parent)

    return incoming


def gold_by_backward_search(case, roles, values):

    incoming = incoming_edges(case)

    unsupported = set()

    for node in case["node_ids"]:

        if roles[node] != ROLE_CLAIM:
            continue

        stack = list(incoming[node])

        seen = set()

        supported = False

        while stack:

            parent = stack.pop()

            if parent in seen:
                continue

            seen.add(parent)

            if (
                roles[parent] == ROLE_EVIDENCE
                and
                values[parent] == values[node]
            ):

                supported = True
                break

            stack.extend(incoming[parent])

        if not supported:

            unsupported.add(node)

    origins = set()
    propagation = set()

    for node in unsupported:

        parent = case["parent"].get(node)

        inherited = False

        while parent is not None:

            if (
                parent in unsupported
                and
                values[parent] == values[node]
            ):

                inherited = True
                break

            parent = case["parent"].get(parent)

        if inherited:

            propagation.add(node)

        else:

            origins.add(node)

    return origins, propagation


# ==========================================================
# PART 4 — CREATE LABELED GRAPH CASES
#
# Features stay identical across fan-in conditions.
# Additional reference edges are nested.
#
# Graph seeds determine separate train/test graphs.
# ==========================================================

def make_case(size, fan_in, graph_seed):

    case, layers = build_graph(
        size,
        fan_in,
        graph_seed
    )

    rng = random.Random(
        graph_seed + 91731
    )

    ids = case["node_ids"]

    roles = {
        n: ROLE_BG for n in ids
    }

    values = {}

    root = case["root_id"]

    roles[root] = ROLE_ROOT

    # Unique deterministic timestamps.

    case["timestamps"] = {
        n: float(i)
        for i, n in enumerate(ids)
    }

    # Evidence values sampled independently
    # of reference-edge density.

    evidence_pool = rng.sample(
        list(range(VALUE_DIM)),
        8
    )

    absent_pool = [
        v for v in range(VALUE_DIM)
        if v not in evidence_pool
    ]

    for node in layers[1]:

        roles[node] = ROLE_EVIDENCE

        values[node] = rng.choice(
            evidence_pool
        )

    # Three case scenarios.
    #
    # 0: locally supported claims.
    # 1: mixed evidence support.
    # 2: unsupported values.
    #
    # Scenario is used only for generation.

    scenario = graph_seed % 3

    def local_evidence_value(node):

        p = case["parent"].get(node)

        while p is not None:

            if roles[p] == ROLE_EVIDENCE:

                return values[p]

            p = case["parent"].get(p)

        raise RuntimeError(
            "Missing reply ancestor evidence"
        )

    for layer in layers[3:]:

        for node in layer:

            roles[node] = ROLE_CLAIM

            local_value = local_evidence_value(
                node
            )

            parent = case["parent"][node]

            if scenario == 0:

                value = local_value

            elif scenario == 2:

                if (
                    roles[parent] == ROLE_CLAIM
                    and rng.random() < 0.50
                ):

                    value = values[parent]

                else:

                    value = rng.choice(absent_pool)

            else:

                r = rng.random()

                if (
                    r < 0.25
                    and roles[parent] == ROLE_CLAIM
                ):

                    value = values[parent]

                elif r < 0.50:

                    value = local_value

                elif r < 0.85:

                    value = rng.choice(
                        evidence_pool
                    )

                else:

                    value = rng.choice(
                        absent_pool
                    )

            values[node] = value

    case["features"] = make_features(
        roles,
        values,
        ids
    )

    origins, propagation = (
        gold_by_backward_search(
            case,
            roles,
            values
        )
    )

    case["gold_origins"] = sorted(origins)

    case["gold_propagation"] = sorted(
        propagation
    )

    case["gold_first_origin"] = (

        min(
            origins,
            key=lambda n:
                case["timestamps"][n]
        )

        if origins else None
    )

    assert not (
        origins & propagation
    )

    labels = []

    for node in case["candidates"]:

        if node in origins:

            labels.append(LABEL_ORIGIN)

        elif node in propagation:

            labels.append(LABEL_PROPAGATION)

        else:

            labels.append(LABEL_NORMAL)

    case["target"] = torch.tensor(
        labels,
        dtype=torch.long
    )

    case["graph_seed"] = graph_seed
    case["size"] = size
    case["fan_in"] = fan_in
    case["scenario"] = scenario

    assert len(labels) == size - 1

    return case, layers


# ==========================================================
# PART 5 — DIFFERENTIABLE SHARED GRU
#
# Same path-prefix reuse as Step154.
# Use out-of-place operations for backpropagation.
# ==========================================================

def shared_forward(model, prepared):

    batch, plan = prepared

    h = model.encoder(batch["x"])

    root_token = (

        h[0]

        + model.path_relation(
            torch.tensor(
                2,
                dtype=torch.long
            )
        )

    ).reshape(1, 1, HIDDEN)

    _, state = model.gru(root_token)

    n = len(batch["candidates"])

    pooled = h.new_zeros(
        (n, HIDDEN)
    )

    counts = h.new_zeros(n)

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

        pooled = pooled.index_add(

            0,

            layer["owners"],

            state[0]
        )

        counts = counts.index_add(

            0,

            layer["owners"],

            h.new_ones(
                len(layer["owners"])
            )
        )

    pooled = pooled / counts.clamp(
        min=1
    ).unsqueeze(1)

    root = h[batch["roots"]]

    return model.classifier(

        torch.cat(
            [pooled, root],
            dim=-1
        )
    )


def run_model(mode, model, prepared):

    if mode == "EvidenceGRU_Shared":

        return shared_forward(
            model,
            prepared
        )

    return forward_model(
        mode,
        model,
        prepared
    )


# ==========================================================
# PART 6 — SYMBOLIC REASONER
#
# Uses only observable semantic input features
# and graph edges.
#
# Does not use generator roles, gold origins,
# gold propagation, scenario or target labels.
#
# Independent implementation from gold generation.
# ==========================================================

def symbolic_reasoner(case):

    ids = case["node_ids"]

    x = case["features"]

    roles = {}

    values = {}

    for i, node in enumerate(ids):

        roles[node] = int(
            np.argmax(x[i, :4])
        )

        v = x[i, 4:4 + VALUE_DIM]

        if v.max() > 0:

            values[node] = int(
                np.argmax(v)
            )

    incoming = incoming_edges(case)

    available = {}

    unsupported_reply_values = {}

    pred = {}

    for node in ids:

        evidence = set()

        for p in incoming[node]:

            evidence.update(
                available[p]
            )

        if roles[node] == ROLE_EVIDENCE:

            evidence.add(values[node])

        available[node] = evidence

        parent = case["parent"].get(node)

        prior = set(

            unsupported_reply_values.get(
                parent,
                set()
            )
        )

        label = LABEL_NORMAL

        if roles[node] == ROLE_CLAIM:

            value = values[node]

            if value not in evidence:

                if value in prior:

                    label = LABEL_PROPAGATION

                else:

                    label = LABEL_ORIGIN

                prior.add(value)

        unsupported_reply_values[node] = prior

        pred[node] = label

    return np.array([

        pred[node]

        for node in case["candidates"]

    ], dtype=np.int64)


# ==========================================================
# PART 7 — EVALUATION METRICS
# ==========================================================

def evaluate(case, pred):

    gold = case["target"].numpy()

    pred = np.asarray(pred)

    assert pred.shape == gold.shape

    candidates = case["candidates"]

    gold_origins = {

        n for n, y in zip(
            candidates,
            gold
        )

        if y == LABEL_ORIGIN
    }

    pred_origins = {

        n for n, y in zip(
            candidates,
            pred
        )

        if y == LABEL_ORIGIN
    }

    pred_first = (

        min(
            pred_origins,

            key=lambda n:
                case["timestamps"][n]
        )

        if pred_origins else None
    )

    tp = len(
        gold_origins & pred_origins
    )

    fp = len(
        pred_origins - gold_origins
    )

    fn = len(
        gold_origins - pred_origins
    )

    return {

        "first_exact": int(

            pred_first
            ==
            case["gold_first_origin"]
        ),

        "set_exact": int(

            pred_origins
            ==
            gold_origins
        ),

        "has_origin": int(
            bool(gold_origins)
        ),

        "gold_origin_count":
            len(gold_origins),

        "pred_origin_count":
            len(pred_origins),

        "origin_tp": tp,
        "origin_fp": fp,
        "origin_fn": fn,

        "node_accuracy": float(

            (pred == gold).mean()
        ),

        "propagation_tp": int(

            (
                (pred == LABEL_PROPAGATION)
                &
                (gold == LABEL_PROPAGATION)
            ).sum()
        ),

        "propagation_fp": int(

            (
                (pred == LABEL_PROPAGATION)
                &
                (gold != LABEL_PROPAGATION)
            ).sum()
        ),

        "propagation_fn": int(

            (
                (pred != LABEL_PROPAGATION)
                &
                (gold == LABEL_PROPAGATION)
            ).sum()
        )
    }


# ==========================================================
# PART 8 — BUILD TRAIN AND TEST DATASETS
# ==========================================================

train_data = []

for fan in FAN_INS:

    for i in range(
        TRAIN_GRAPHS_PER_FAN
    ):

        size = TRAIN_SIZES[
            i % len(TRAIN_SIZES)
        ]

        graph_seed = 100000 + i

        case, layers = make_case(
            size,
            fan,
            graph_seed
        )

        train_data.append(
            (case, layers)
        )


test_data = []

for size in TEST_SIZES:

    for fan in FAN_INS:

        for i in range(
            TEST_GRAPHS_PER_CONDITION
        ):

            graph_seed = (
                200000 + size * 100 + i
            )

            case, layers = make_case(
                size,
                fan,
                graph_seed
            )

            test_data.append(
                (case, layers)
            )


train_ids = {
    c["graph_seed"]
    for c, _ in train_data
}

test_ids = {
    c["graph_seed"]
    for c, _ in test_data
}

assert not (
    train_ids & test_ids
)

# Verify identical features and reply topology
# across fan-in variants.

groups = defaultdict(list)

for case, _ in train_data + test_data:

    key = (
        case["size"],
        case["graph_seed"]
    )

    groups[key].append(case)

for variants in groups.values():

    variants.sort(
        key=lambda c: c["fan_in"]
    )

    base = variants[0]

    previous_refs = set()

    for case in variants:

        assert np.array_equal(

            base["features"],

            case["features"]
        )

        assert (
            base["parent"]
            ==
            case["parent"]
        )

        current_refs = {

            tuple(e)

            for e in case["evidence_edges"]
        }

        assert previous_refs.issubset(
            current_refs
        )

        previous_refs = current_refs

# Independent symbolic gold validation.

for case, _ in train_data + test_data:

    pred = symbolic_reasoner(case)

    assert np.array_equal(

        pred,

        case["target"].numpy()
    ), case["case_id"]

print("\n" + "=" * 80)
print("STEP 155 — ACCURACY–EFFICIENCY TRADE-OFF")
print("=" * 80)

print("Training graphs:", len(train_data))
print("Testing graphs:", len(test_data))

print("Train base graphs:", len(train_ids))
print("Test base graphs:", len(test_ids))

print("Train sizes:", TRAIN_SIZES)
print("Test sizes:", TEST_SIZES)
print("Fan-in levels:", FAN_INS)

print("[PASS] No train/test graph-seed overlap")
print("[PASS] Nested reference edges")
print("[PASS] Same features across fan-in")
print("[PASS] Symbolic gold agreement")

# ==========================================================
# PART 9 — TRAINING
# ==========================================================

history = []

results = []

train_labels = torch.cat([

    c["target"]

    for c, _ in train_data
])

counts = torch.bincount(
    train_labels,
    minlength=3
).float()

assert (counts > 0).all(), counts

weights = (

    counts.sum()

    / (3 * counts)

).clamp(max=10.0)

print("Training class counts:", counts.tolist())
print("Class weights:", weights.tolist())


def train_model(mode, seed):

    torch.manual_seed(seed)

    name = (

        "EvidenceGRU"

        if mode == "EvidenceGRU_Shared"

        else mode
    )

    model = OriginModel(name)

    model.train()

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=LR
    )

    prepared_train = []

    for case, layers in train_data:

        prepared = prepare_input(
            mode,
            case,
            layers
        )

        prepared_train.append(

            (case, prepared)
        )

    print("\n" + "=" * 80)

    print(
        "TRAIN:",
        mode,
        "SEED:",
        seed
    )

    for epoch in range(1, EPOCHS + 1):

        order = list(
            range(len(prepared_train))
        )

        random.Random(

            seed * 1000 + epoch

        ).shuffle(order)

        losses = []

        correct = 0
        total = 0

        start = time.perf_counter()

        for i in order:

            case, prepared = prepared_train[i]

            y = case["target"]

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = run_model(

                mode,

                model,

                prepared
            )

            assert logits.shape == (

                len(y),

                3
            )

            loss = F.cross_entropy(

                logits,

                y,

                weight=weights
            )

            assert torch.isfinite(loss)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                max_norm=5.0
            )

            optimizer.step()

            losses.append(loss.item())

            correct += int(

                (
                    logits.argmax(dim=1)
                    ==
                    y
                ).sum().item()
            )

            total += len(y)

        row = {

            "seed": seed,

            "model": mode,

            "epoch": epoch,

            "loss": float(
                np.mean(losses)
            ),

            "train_node_accuracy":
                correct / total,

            "epoch_seconds":
                time.perf_counter() - start
        }

        history.append(row)

        print(

            f"epoch={epoch:03d} "

            f"loss={row['loss']:.4f} "

            f"train_acc="
            f"{row['train_node_accuracy']:.4f} "

            f"seconds="
            f"{row['epoch_seconds']:.2f}"
        )

    pd.DataFrame(history).to_csv(

        OUT / "training_history.csv",

        index=False
    )

    # Save trained weights for reproducibility.

    torch.save(

        model.state_dict(),

        OUT / f"{mode}_seed{seed}.pt"
    )

    del prepared_train

    gc.collect()

    return model.eval()


# ==========================================================
# PART 10 — TIMED INFERENCE
#
# Includes input preparation, forward and argmax.
# Excludes semantic feature extraction.
# ==========================================================

def timed(fn):

    for _ in range(WARMUP):

        fn()

    elapsed = []

    pred = None

    for _ in range(REPEATS):

        start = time.perf_counter()

        pred = fn()

        elapsed.append(

            (
                time.perf_counter()
                -
                start
            ) * 1000
        )

    return pred, float(
        np.median(elapsed)
    )


def predict_learned(
    mode,
    model,
    case,
    layers
):

    prepared = prepare_input(

        mode,

        case,

        layers
    )

    logits = run_model(

        mode,

        model,

        prepared
    )

    return (

        logits.argmax(dim=1)

        .cpu()

        .numpy()
    )


def validate_shared_gru(model):

    for size, fan in [
        (49, 1),
        (49, 8),
        (200, 8)
    ]:

        case, layers = make_case(

            size,

            fan,

            900001
        )

        original = prepare_input(

            "EvidenceGRU",

            case,

            layers
        )

        shared = prepare_input(

            "EvidenceGRU_Shared",

            case,

            layers
        )

        with torch.inference_mode():

            a = forward_model(

                "EvidenceGRU",

                model,

                original
            )

            b = shared_forward(

                model,

                shared
            )

            error = float(

                (a - b).abs().max()
            )

            assert torch.allclose(

                a,

                b,

                atol=1e-5,

                rtol=1e-4
            ), error

        print(

            "[PASS] Trained Shared GRU equivalence",

            "size=", size,

            "fan=", fan,

            "max_error=", error
        )


# ==========================================================
# PART 11 — FORMAL EXPERIMENT
# ==========================================================

for seed in SEEDS:

    learned = {}

    for mode in MODELS:

        learned[mode] = train_model(
            mode,
            seed
        )

    validate_shared_gru(

        learned["EvidenceGRU_Shared"]
    )

    for i, (case, layers) in enumerate(
        test_data
    ):

        order = MODELS + [
            "SymbolicReasoner"
        ]

        random.Random(
            seed + i * 17
        ).shuffle(order)

        info = workload(case)

        for mode in order:

            with torch.inference_mode():

                if mode == "SymbolicReasoner":

                    pred, latency = timed(

                        lambda:
                            symbolic_reasoner(case)
                    )

                else:

                    model = learned[mode]

                    pred, latency = timed(

                        lambda:
                            predict_learned(

                                mode,

                                model,

                                case,

                                layers
                            )
                    )

            metrics = evaluate(
                case,
                pred
            )

            if mode == "SymbolicReasoner":

                assert metrics[
                    "first_exact"
                ] == 1

                assert metrics[
                    "set_exact"
                ] == 1

            results.append({

                "seed": seed,

                "model": mode,

                "case_id": case["case_id"],

                "graph_seed":
                    case["graph_seed"],

                "size": case["size"],

                "fan_in":
                    case["fan_in"],

                "scenario":
                    case["scenario"],

                "latency_ms": latency,

                "edges":
                    info["total_edges"],

                "paths":
                    info["evidence_paths"],

                **metrics
            })

        if (i + 1) % 6 == 0:

            print(

                "[TEST PROGRESS]",

                "seed=", seed,

                f"{i+1}/{len(test_data)}",

                "size=", case["size"],

                "fan_in=", case["fan_in"]
            )

            pd.DataFrame(results).to_csv(

                OUT / "case_results.csv",

                index=False
            )

    del learned

    gc.collect()


# ==========================================================
# PART 12 — FINAL ACCURACY AND EFFICIENCY TABLES
# ==========================================================

df = pd.DataFrame(results)

expected = (

    len(SEEDS)

    * len(test_data)

    * 3
)

assert len(df) == expected

assert not df.duplicated([

    "seed",

    "model",

    "case_id"

]).any()


def safe_f1(tp, fp, fn):

    denominator = (
        2 * tp + fp + fn
    )

    if denominator == 0:

        return np.nan

    return 2 * tp / denominator


summary = []

for keys, g in df.groupby([

    "size",

    "fan_in",

    "model"

]):

    size, fan, model = keys

    positive = g[
        g["has_origin"] == 1
    ]

    negative = g[
        g["has_origin"] == 0
    ]

    seed_acc = g.groupby("seed")[
        "first_exact"
    ].mean()

    summary.append({

        "size": size,

        "fan_in": fan,

        "model": model,

        "cases_per_seed":
            g["case_id"].nunique(),

        "FirstExact":
            g["first_exact"].mean(),

        "FirstExact_seed_std":
            seed_acc.std(),

        "PositiveFirstExact":
            positive["first_exact"].mean(),

        "NoEventAccuracy":
            negative["first_exact"].mean(),

        "OriginSetExact":
            g["set_exact"].mean(),

        "OriginF1": safe_f1(

            g["origin_tp"].sum(),

            g["origin_fp"].sum(),

            g["origin_fn"].sum()
        ),

        "PropagationF1": safe_f1(

            g["propagation_tp"].sum(),

            g["propagation_fp"].sum(),

            g["propagation_fn"].sum()
        ),

        "NodeAccuracy":
            g["node_accuracy"].mean(),

        "Latency_ms":
            g["latency_ms"].mean(),

        "MedianLatency_ms":
            g["latency_ms"].median(),

        "Edges":
            g["edges"].mean(),

        "Paths":
            g["paths"].mean()
    })


summary_df = pd.DataFrame(summary)

summary_df.to_csv(

    OUT / "accuracy_efficiency_summary.csv",

    index=False
)


# ==========================================================
# PART 13 — DIRECT PAIRED COMPARISON
# ==========================================================

keys = [
    "seed",
    "case_id",
    "size",
    "fan_in"
]

cols = keys + [

    "first_exact",

    "set_exact",

    "latency_ms"
]

a = df[
    df["model"] == "EdgeGNN_4"
][cols]

b = df[
    df["model"] == "EvidenceGRU_Shared"
][cols]

paired = a.merge(

    b,

    on=keys,

    suffixes=("_gnn", "_gru"),

    validate="one_to_one"
)

assert len(paired) == (
    len(SEEDS) * len(test_data)
)

paired["speedup"] = (

    paired["latency_ms_gru"]

    / paired["latency_ms_gnn"]
)

paired["first_delta"] = (

    paired["first_exact_gnn"]

    - paired["first_exact_gru"]
)

paired["set_delta"] = (

    paired["set_exact_gnn"]

    - paired["set_exact_gru"]
)

paired["gnn_faster"] = (

    paired["latency_ms_gnn"]

    < paired["latency_ms_gru"]
)

paired.to_csv(

    OUT / "paired_results.csv",

    index=False
)

tradeoff = []

for keys, g in paired.groupby([

    "size",

    "fan_in"

]):

    size, fan = keys

    gnn_acc = g[
        "first_exact_gnn"
    ].mean()

    gru_acc = g[
        "first_exact_gru"
    ].mean()

    gnn_set = g[
        "set_exact_gnn"
    ].mean()

    gru_set = g[
        "set_exact_gru"
    ].mean()

    gnn_time = g[
        "latency_ms_gnn"
    ].mean()

    gru_time = g[
        "latency_ms_gru"
    ].mean()

    # Exploratory descriptive rule:
    # comparable accuracy means a difference
    # no worse than two percentage points
    # on BOTH origin metrics.
    #
    # This is not a statistical
    # non-inferiority test.

    comparable = (

        gnn_acc >= gru_acc - 0.02

        and

        gnn_set >= gru_set - 0.02
    )

    tradeoff.append({

        "size": size,

        "fan_in": fan,

        "GNN_FirstExact": gnn_acc,

        "GRU_FirstExact": gru_acc,

        "FirstExact_delta_pp":

            100 * (gnn_acc - gru_acc),

        "GNN_OriginSetExact": gnn_set,

        "GRU_OriginSetExact": gru_set,

        "OriginSetExact_delta_pp":

            100 * (gnn_set - gru_set),

        "GNN_ms": gnn_time,

        "SharedGRU_ms": gru_time,

        "Speedup":
            gru_time / gnn_time,

        "MeanPairedSpeedup":
            g["speedup"].mean(),

        "GNN_faster_rate":
            g["gnn_faster"].mean(),

        "ComparableAccuracy":

            bool(comparable),

        "ComparableAccuracyAndFaster":

            bool(

                comparable

                and

                gnn_time < gru_time
            )
    })

tradeoff_df = pd.DataFrame(tradeoff)

tradeoff_df.to_csv(

    OUT / "final_tradeoff.csv",

    index=False
)

# ==========================================================
# PART 14 — DATASET AUDIT
# ==========================================================

dataset_rows = []

for split, data in [
    ("train", train_data),
    ("test", test_data)
]:

    for case, _ in data:

        dataset_rows.append({

            "split": split,

            "case_id":
                case["case_id"],

            "graph_seed":
                case["graph_seed"],

            "size": case["size"],

            "fan_in": case["fan_in"],

            "scenario": case["scenario"],

            "origin_count":
                len(case["gold_origins"]),

            "propagation_count":
                len(case["gold_propagation"])
        })

pd.DataFrame(dataset_rows).to_csv(

    OUT / "dataset_audit.csv",

    index=False
)

audit = {

    "train_cases": len(train_data),

    "test_cases": len(test_data),

    "train_base_graph_seeds": len(train_ids),

    "test_base_graph_seeds": len(test_ids),

    "train_test_seed_overlap": 0,

    "train_sizes": TRAIN_SIZES,

    "test_sizes": TEST_SIZES,

    "fan_in_levels": FAN_INS,

    "seeds": SEEDS,

    "epochs": EPOCHS,

    "learned_models": MODELS,

    "completed_model_training_runs":
        len(SEEDS) * len(MODELS),

    "completed_prediction_rows": len(df),

    "expected_prediction_rows": expected,

    "same_graphs_for_all_models": True,

    "structured_semantic_features": True,

    "natural_language_evaluation": False,

    "gold_origin_as_feature": False,

    "gold_propagation_as_feature": False,

    "scenario_as_feature": False,

    "same_features_across_fan_in": True,

    "nested_reference_edges": True,

    "symbolic_gold_agreement": True,

    "trained_shared_gru_equivalence": True,

    "accuracy_and_latency_same_cases": True,

    "includes_input_preparation": True,

    "includes_language_encoding": False,

    "peak_memory_evaluated": False,

    "test_based_parameter_selection": False,

    "synthetic_labeled_graphs": True,

    "comparable_accuracy_margin_pp": 2,

    "margin_is_exploratory": True
}

(OUT / "final_audit.json").write_text(

    json.dumps(
        audit,
        indent=2
    )
)

# ==========================================================
# PART 15 — FINAL REPORT
# ==========================================================

print("\n========== ACCURACY AND EFFICIENCY ==========")

print(

    summary_df.round(4).to_string(
        index=False
    )
)

print("\n========== FINAL TRADEOFF ==========")

print(

    tradeoff_df.round(4).to_string(
        index=False
    )
)

print("\n========== HIGH COMPLEXITY ==========")

print(

    tradeoff_df[

        tradeoff_df["fan_in"] >= 6

    ].round(4).to_string(
        index=False
    )
)

print("\n========== FINAL AUDIT ==========")

print(
    json.dumps(audit, indent=2)
)

print("\n[DONE] STEP 155")

print("Output:", OUT)

