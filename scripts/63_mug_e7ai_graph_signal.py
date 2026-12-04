#!/usr/bin/env python3
"""
E7-AI: Graph Signal Identifiability Test

Question:
Does provenance graph structure add information beyond
semantic/temporal origin ranking, under a fixed candidate set
and fixed predicted fact counts?

Main evaluation:
  temporal
  observed_graph
  rewired_observed
  soft_edge
  shuffled_soft

Oracle diagnostic only:
  true_oracle
  rewired_true_oracle

Validation chooses alpha independently for each method.
Test evaluates both validation-selected alpha and a fixed
nonzero alpha grid. No Test labels are used for tuning.

Rewiring uses degree-preserving directed edge swaps,
subject to strict node-time order and absence of duplicates.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
RATES = (0.0, 0.25, 0.50, 0.75)

REAL_MODES = (
    "temporal",
    "observed_graph",
    "rewired_observed",
    "soft_edge",
    "shuffled_soft",
)

ORACLE_MODES = (
    "true_oracle",
    "rewired_true_oracle",
)

ALL_MODES = REAL_MODES + ORACLE_MODES


def log(*args):
    print(*args, flush=True)


def load_module(name, path):
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name, path
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def stable_seed(*items):
    s = "|".join(map(str, items))
    digest = hashlib.sha256(
        s.encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "little")


def save(rows, path):
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    log("[SAVED]", path, "rows=", len(df))
    return df


def safe_float(x, default=0.0):
    try:
        x = float(x)
        return x if np.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def node_time(g, n):
    return str(g.nodes[n]["time"])


def strict_temporal_edge(g, a, b):
    return (
        a != b
        and node_time(g, a) < node_time(g, b)
    )


def rewire_degree_preserving(g, edges, seed,
                             swap_multiplier=20):
    """
    Swap (a,b),(c,d) -> (a,d),(c,b).

    Preserves in-degree and out-degree of every node.
    Keeps strict temporal direction.
    Does not add duplicated edges.

    Returned statistics measure actual edge changes,
    not just attempted swaps.
    """
    original = set(map(tuple, edges))
    current = set(original)

    if len(current) < 2:
        return current, {
            "edge_count": len(current),
            "successful_swaps": 0,
            "edge_change_fraction": 0.0,
            "jaccard": 1.0,
        }

    rng = np.random.default_rng(seed)
    attempts = max(
        50, swap_multiplier * len(current)
    )
    successful = 0

    for _ in range(attempts):
        ordered = sorted(
            current,
            key=lambda e: (str(e[0]), str(e[1]))
        )
        idx = rng.choice(
            len(ordered), size=2, replace=False
        )

        a, b = ordered[int(idx[0])]
        c, d = ordered[int(idx[1])]

        old1 = (a, b)
        old2 = (c, d)
        new1 = (a, d)
        new2 = (c, b)

        if len({a, b, c, d}) < 4:
            continue

        if not (
            strict_temporal_edge(g, *new1)
            and strict_temporal_edge(g, *new2)
        ):
            continue

        if new1 == new2:
            continue

        if new1 in current or new2 in current:
            continue

        current.remove(old1)
        current.remove(old2)
        current.add(new1)
        current.add(new2)
        successful += 1

    intersection = len(
        original & current
    )
    union = len(
        original | current
    )

    stats = {
        "edge_count": len(original),
        "successful_swaps": successful,
        "edge_change_fraction": (
            len(original - current) / len(original)
            if original else 0.0
        ),
        "jaccard": (
            intersection / union
            if union else 1.0
        ),
    }

    assert len(original) == len(current)

    # Verify exact preservation of every node's degrees.
    def degrees(edge_set):
        incoming = {}
        outgoing = {}

        for a, b in edge_set:
            outgoing[a] = outgoing.get(a, 0) + 1
            incoming[b] = incoming.get(b, 0) + 1

        return incoming, outgoing

    assert degrees(original) == degrees(current)

    return current, stats


def graph_path_prior(g, edges):
    """
    Calculate a topology-based relevance prior for
    reaching the target.

    All candidate nodes remain eligible for ranking.
    Reachability affects scores but not eligibility.

    The prior is a decreasing function of shortest
    directed-hop distance to the target.
    """
    incoming = {}

    for a, b in edges:
        incoming.setdefault(b, []).append(a)

    distance = {g.target: 0}
    queue = deque([g.target])

    while queue:
        current = queue.popleft()

        for parent in incoming.get(current, []):
            if parent not in distance:
                distance[parent] = (
                    distance[current] + 1
                )
                queue.append(parent)

    return {
        n: (
            float(
                np.exp(
                    -0.5 * (distance[n] - 1)
                )
            )
            if n in distance and distance[n] >= 1
            else 0.0
        )
        for n in g.candidates
    }


def make_prior_maps(
    S, g, features, edge_model,
    edge_threshold, seed, rate
):
    observed_edges = set(
        map(tuple, g.observed)
    )
    true_edges = set(
        map(tuple, g.true)
    )

    observed_prior = graph_path_prior(
        g, observed_edges
    )

    rewired_observed, obs_info = (
        rewire_degree_preserving(
            g,
            observed_edges,
            stable_seed(
                "observed", seed, rate, g.id
            ),
        )
    )

    rewired_prior = graph_path_prior(
        g, rewired_observed
    )

    scores = S.edge_scores(
        g, features, edge_model
    )

    soft = S.soft_paths(
        g, scores, edge_threshold
    )

    soft_prior = {
        n: min(
            1.0,
            max(
                0.0,
                safe_float(
                    soft.get(n, 0.0)
                )
            )
        )
        for n in g.candidates
    }

    # Path-score shuffle: secondary negative control.
    nodes = sorted(
        g.candidates, key=str
    )
    values = np.array(
        [soft_prior[n] for n in nodes],
        dtype=float,
    )

    rng = np.random.default_rng(
        stable_seed(
            "soft_shuffle", seed, rate, g.id
        )
    )

    shuffled = rng.permutation(values)

    shuffled_prior = {
        n: float(x)
        for n, x in zip(nodes, shuffled)
    }

    true_prior = graph_path_prior(
        g, true_edges
    )

    rewired_true, true_info = (
        rewire_degree_preserving(
            g,
            true_edges,
            stable_seed(
                "true", seed, rate, g.id
            ),
        )
    )

    rewired_true_prior = graph_path_prior(
        g, rewired_true
    )

    priors = {
        "temporal": {
            n: 1.0 for n in g.candidates
        },
        "observed_graph": observed_prior,
        "rewired_observed": rewired_prior,
        "soft_edge": soft_prior,
        "shuffled_soft": shuffled_prior,
        "true_oracle": true_prior,
        "rewired_true_oracle": rewired_true_prior,
    }

    stats = {
        "graph_id": g.id,
        "seed": seed,
        "drop_rate": rate,
        "temporal_candidate_count":
            len(g.candidates),
        "observed_edge_count":
            len(observed_edges),
        "true_edge_count":
            len(true_edges),
        "observed_rewire_fraction":
            obs_info["edge_change_fraction"],
        "true_rewire_fraction":
            true_info["edge_change_fraction"],
        "observed_successful_swaps":
            obs_info["successful_swaps"],
        "true_successful_swaps":
            true_info["successful_swaps"],
        "observed_rewire_jaccard":
            obs_info["jaccard"],
        "true_rewire_jaccard":
            true_info["jaccard"],
        "observed_reachable_fraction":
            float(np.mean(
                [x > 0 for x in observed_prior.values()]
            )),
        "soft_reachable_fraction":
            float(np.mean(
                [x > 0 for x in soft_prior.values()]
            )),
    }

    return priors, stats


def rank_nodes(g, rank, prior, alpha, epsilon):
    """
    Exact same candidate set for every mode.

    A nonzero alpha changes ranking only when the
    graph prior varies sufficiently among nodes.
    """
    def score(n):
        base = max(
            0.0,
            safe_float(rank[n])
        )
        q = max(
            0.0,
            safe_float(
                prior.get(n, 0.0)
            )
        )

        return base * (
            epsilon + (1.0-epsilon)*q
        )**alpha

    return sorted(
        g.candidates,
        key=lambda n: (
            -score(n),
            node_time(g, n),
            str(n),
        ),
    )


def frozen_fact_count(ag_dir, seeds, rates):
    """
    Use the E7-AG formal Test predictions.
    No test oracle K is used for selecting origins.
    """
    df = pd.read_csv(
        ag_dir / "ag_fact_cases.csv"
    )

    df = df[
        df["mode"] == "temporal"
    ].copy()

    lookup = {}

    for r in df.itertuples(index=False):
        key = (
            int(r.seed),
            round(float(r.drop_rate), 2),
            str(r.graph_id),
            str(r.fact),
        )

        if key in lookup:
            raise RuntimeError(
                f"Duplicate frozen prediction: {key}"
            )

        lookup[key] = {
            "active": int(r.pred_active),
            "count": int(r.requested_k),
        }

    log(
        "[FROZEN AG PREDICTIONS]",
        len(lookup),
    )

    for seed in seeds:
        for rate in rates:
            count = sum(
                1 for key in lookup
                if key[0] == seed
                and key[1] == round(rate, 2)
            )
            if count == 0:
                raise RuntimeError(
                    "Missing AG predictions for "
                    f"seed={seed}, rate={rate}"
                )

    return lookup


def predicted_map(g, ranks, priors, mode,
                  alpha, epsilon, frozen,
                  seed, rate, all_facts):
    output = {}

    for fact in all_facts:
        key = (
            seed,
            round(rate, 2),
            str(g.id),
            str(fact),
        )

        info = frozen.get(key)

        if info is None:
            continue

        if not info["active"]:
            continue

        k = info["count"]

        if k <= 0:
            continue

        order = rank_nodes(
            g,
            ranks[g.id, fact],
            priors[mode],
            alpha,
            epsilon,
        )

        selected = set(order[:k])

        if selected:
            output[fact] = selected

    return output


def evaluate_graph(g, pred):
    gold = {
        f: set(v)
        for f, v in g.gold.items()
        if v
    }

    return {
        "graph_exact": int(
            gold == pred
        ),
        "nonempty": int(
            bool(gold)
        ),
    }


def oracle_k_validation(
    graphs, contexts, alpha, mode,
    epsilon, all_facts
):
    """
    Validation diagnostic: known validation fact/count
    may be used to measure ranking identifiability.

    This function is NOT used on Test.
    """
    correct = []
    flips = []

    for g, ranks, priors in contexts:
        for fact in all_facts:
            gold = set(
                g.gold.get(fact, set())
            )
            if not gold:
                continue

            k = len(gold)

            temporal = set(
                rank_nodes(
                    g, ranks[g.id, fact],
                    priors["temporal"],
                    0.0,
                    epsilon,
                )[:k]
            )

            selected = set(
                rank_nodes(
                    g, ranks[g.id, fact],
                    priors[mode],
                    alpha,
                    epsilon,
                )[:k]
            )

            correct.append(
                int(selected == gold)
            )
            flips.append(
                int(selected != temporal)
            )

    return {
        "oracle_k_origin_exact":
            float(np.mean(correct))
            if correct else np.nan,
        "topk_flip_rate":
            float(np.mean(flips))
            if flips else np.nan,
        "n": len(correct),
    }


def validation_configs(
    S, val, features, ranker,
    edge_model, seed, edge_t,
    epsilon, rates
):
    rows = []
    contexts = []

    for rate in rates:
        for g in val:
            g.observed = S.dropout(
                g, rate, seed
            )

        ranks = S.origin_predict(
            val, features, ranker
        )

        for g in val:
            priors, _ = make_prior_maps(
                S, g,
                features,
                edge_model,
                edge_t,
                seed,
                rate,
            )

            contexts.append(
                (g, ranks, priors)
            )

    selected = {}

    for mode in ALL_MODES:
        best = None

        for alpha in ALPHAS:
            metric = oracle_k_validation(
                val,
                contexts,
                alpha,
                mode,
                epsilon,
                S.FACTS,
            )

            row = {
                "seed": seed,
                "mode": mode,
                "alpha": alpha,
                **metric,
            }
            rows.append(row)

            key = (
                metric["oracle_k_origin_exact"],
                -alpha,
            )

            if best is None or key > best[0]:
                best = (key, alpha)

        selected[mode] = float(
            best[1]
        )

    return selected, rows


def test_evaluation(
    S, test, ranks, priors_by_graph,
    frozen, seed, rate, epsilon,
    selected_alpha
):
    graph_rows = []
    fact_rows = []

    for mode in ALL_MODES:
        alphas = sorted(
            set(
                ALPHAS
                + (selected_alpha[mode],)
            )
        )

        for alpha in alphas:
            for g in test:
                priors = priors_by_graph[g.id]

                predicted = predicted_map(
                    g,
                    ranks,
                    priors,
                    mode,
                    alpha,
                    epsilon,
                    frozen,
                    seed,
                    rate,
                    S.FACTS,
                )

                temporal_pred = predicted_map(
                    g,
                    ranks,
                    priors,
                    "temporal",
                    0.0,
                    epsilon,
                    frozen,
                    seed,
                    rate,
                    S.FACTS,
                )

                em = evaluate_graph(
                    g, predicted
                )

                graph_rows.append(
                    {
                        "seed": seed,
                        "drop_rate": rate,
                        "graph_id": g.id,
                        "mode": mode,
                        "alpha": alpha,
                        "selected_by_val": int(
                            alpha == selected_alpha[mode]
                        ),
                        "is_oracle": int(
                            mode in ORACLE_MODES
                        ),
                        "graph_exact":
                            em["graph_exact"],
                        "nonempty":
                            em["nonempty"],
                        "prediction_changed": int(
                            predicted != temporal_pred
                        ),
                    }
                )

                for fact in S.FACTS:
                    gold = set(
                        g.gold.get(fact, set())
                    )

                    key = (
                        seed,
                        round(rate, 2),
                        str(g.id),
                        str(fact),
                    )

                    info = frozen.get(
                        key, {"active": 0, "count": 0}
                    )

                    if not info["active"]:
                        continue

                    k = int(info["count"])

                    temporal_order = rank_nodes(
                        g,
                        ranks[g.id, fact],
                        priors["temporal"],
                        0.0,
                        epsilon,
                    )

                    other_order = rank_nodes(
                        g,
                        ranks[g.id, fact],
                        priors[mode],
                        alpha,
                        epsilon,
                    )

                    selected_nodes = set(
                        other_order[:k]
                    )
                    temporal_nodes = set(
                        temporal_order[:k]
                    )

                    # Gold-origin ranks are reported only,
                    # never used to select a Test method.
                    gold_ranks = [
                        other_order.index(n) + 1
                        for n in gold
                        if n in other_order
                    ]

                    temporal_ranks = [
                        temporal_order.index(n) + 1
                        for n in gold
                        if n in temporal_order
                    ]

                    fact_rows.append(
                        {
                            "seed": seed,
                            "drop_rate": rate,
                            "graph_id": g.id,
                            "mode": mode,
                            "alpha": alpha,
                            "selected_by_val": int(
                                alpha == selected_alpha[mode]
                            ),
                            "is_oracle": int(
                                mode in ORACLE_MODES
                            ),
                            "fact": fact,
                            "gold_k": len(gold),
                            "predicted_k": k,
                            "topk_flip": int(
                                selected_nodes != temporal_nodes
                            ),
                            "gold_origin_exact": int(
                                bool(gold)
                                and selected_nodes == gold
                            ),
                            "gold_origin_recall": (
                                len(
                                    selected_nodes & gold
                                ) / len(gold)
                                if gold else np.nan
                            ),
                            "mean_gold_rank": (
                                float(np.mean(gold_ranks))
                                if gold_ranks else np.nan
                            ),
                            "temporal_mean_gold_rank": (
                                float(np.mean(temporal_ranks))
                                if temporal_ranks else np.nan
                            ),
                        }
                    )

    return graph_rows, fact_rows


def paired_bootstrap(
    graph_df, mode_a, mode_b,
    rate, metric, reps, seed
):
    part = graph_df[
        (graph_df.drop_rate == rate)
        & (graph_df.selected_by_val == 1)
    ]

    keys = ["graph_id", "seed"]

    a = part[
        part["mode"] == mode_a
    ].set_index(keys)[metric]

    b = part[
        part["mode"] == mode_b
    ].set_index(keys)[metric]

    delta = (
        a - b
    ).unstack("seed")

    if (
        delta.empty
        or delta.isna().any().any()
    ):
        raise RuntimeError(
            "Unpaired bootstrap comparison: "
            f"{mode_a} vs {mode_b}"
        )

    arr = delta.to_numpy(dtype=float)

    rng = np.random.default_rng(
        stable_seed(
            "bootstrap",
            rate,
            mode_a,
            mode_b,
            seed,
        )
    )

    samples = []

    for _ in range(reps):
        ids = rng.integers(
            0, len(arr), len(arr)
        )
        samples.append(
            float(arr[ids].mean())
        )

    low, high = np.quantile(
        samples, [0.025, 0.975]
    )

    return {
        "drop_rate": rate,
        "comparison":
            f"{mode_a}_minus_{mode_b}",
        "delta": float(arr.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_graphs": len(arr),
        "seeds": arr.shape[1],
    }


def finalize(out, reps):
    graphs = pd.read_csv(
        out / "ai_graph_cases.csv"
    )
    facts = pd.read_csv(
        out / "ai_fact_cases.csv"
    )
    rewire = pd.read_csv(
        out / "ai_rewiring_audit.csv"
    )

    selected = graphs[
        graphs.selected_by_val == 1
    ].copy()

    selected_summary = (
        selected.groupby(
            ["drop_rate", "mode"],
            as_index=False,
        )
        .agg(
            graph_exact=(
                "graph_exact", "mean"
            ),
            prediction_change_rate=(
                "prediction_changed", "mean"
            ),
            n_graph_seed=(
                "graph_id", "size"
            ),
        )
    )

    save(
        selected_summary,
        out / "ai_selected_test_summary.csv"
    )

    # Forced alpha grid is a diagnostic exploration.
    fixed = (
        graphs.groupby(
            ["drop_rate", "mode", "alpha"],
            as_index=False,
        )
        .agg(
            graph_exact=("graph_exact", "mean"),
            graph_flip_rate=(
                "prediction_changed", "mean"
            ),
        )
    )

    save(
        fixed,
        out / "ai_forced_alpha_grid.csv"
    )

    origin_summary = (
        facts.groupby(
            ["drop_rate", "mode", "alpha"],
            as_index=False,
        )
        .agg(
            topk_flip_rate=(
                "topk_flip", "mean"
            ),
            gold_origin_exact=(
                "gold_origin_exact", "mean"
            ),
            mean_gold_origin_recall=(
                "gold_origin_recall", "mean"
            ),
            mean_gold_rank=(
                "mean_gold_rank", "mean"
            ),
            mean_temporal_gold_rank=(
                "temporal_mean_gold_rank",
                "mean"
            ),
        )
    )

    origin_summary["gold_rank_improvement"] = (
        origin_summary[
            "mean_temporal_gold_rank"
        ] - origin_summary["mean_gold_rank"]
    )

    save(
        origin_summary,
        out / "ai_origin_rank_diagnostics.csv"
    )

    bootstrap_rows = []

    pairs = [
        ("observed_graph", "temporal"),
        ("observed_graph", "rewired_observed"),
        ("soft_edge", "temporal"),
        ("soft_edge", "shuffled_soft"),
        ("true_oracle", "temporal"),
        ("true_oracle", "rewired_true_oracle"),
    ]

    for rate in sorted(
        selected.drop_rate.unique()
    ):
        for a, b in pairs:
            bootstrap_rows.append(
                paired_bootstrap(
                    graphs,
                    a, b, rate,
                    "graph_exact",
                    reps,
                    seed=20261109,
                )
            )

    bootstrap = save(
        bootstrap_rows,
        out / "ai_paired_bootstrap.csv"
    )

    rewire_summary = (
        rewire.groupby(
            "drop_rate",
            as_index=False,
        )
        .agg(
            mean_observed_rewire_fraction=(
                "observed_rewire_fraction",
                "mean"
            ),
            mean_true_rewire_fraction=(
                "true_rewire_fraction",
                "mean"
            ),
            mean_observed_swaps=(
                "observed_successful_swaps",
                "mean"
            ),
            mean_true_swaps=(
                "true_successful_swaps",
                "mean"
            ),
        )
    )

    save(
        rewire_summary,
        out / "ai_rewiring_summary.csv"
    )

    # Decision indicators, not a formal causal proof.
    decisions = []

    for rate in (0.25, 0.50, 0.75):
        def row(a, b):
            label = f"{a}_minus_{b}"
            match = bootstrap[
                (bootstrap.drop_rate == rate)
                & (bootstrap.comparison == label)
            ]
            return (
                match.iloc[0]
                if len(match)
                else None
            )

        graph_vs_time = row(
            "observed_graph", "temporal"
        )
        graph_vs_rewired = row(
            "observed_graph",
            "rewired_observed",
        )
        soft_vs_time = row(
            "soft_edge", "temporal"
        )
        soft_vs_shuffle = row(
            "soft_edge", "shuffled_soft"
        )

        observed_ok = (
            graph_vs_time is not None
            and graph_vs_rewired is not None
            and graph_vs_time.ci95_low > 0
            and graph_vs_rewired.ci95_low > 0
        )

        soft_ok = (
            soft_vs_time is not None
            and soft_vs_shuffle is not None
            and soft_vs_time.ci95_low > 0
            and soft_vs_shuffle.ci95_low > 0
        )

        decisions.append({
            "drop_rate": rate,
            "observed_graph_incremental_signal":
                bool(observed_ok),
            "soft_edge_incremental_signal":
                bool(soft_ok),
            "interpretation": (
                "PROMISING_EXPLORATORY"
                if observed_ok or soft_ok
                else "NOT_ESTABLISHED"
            ),
        })

    save(
        decisions,
        out / "ai_decision_indicators.csv"
    )

    log("\n========== FINAL SUMMARY ==========")
    log(
        selected_summary.to_string(
            index=False
        )
    )

    log("\n========== DECISION ==========")
    log(
        pd.DataFrame(decisions).to_string(
            index=False
        )
    )

    log(
        "\nNOTE: True-graph results are "
        "ORACLE DIAGNOSTICS ONLY."
    )
    log(
        "NOTE: Forced alpha grids are "
        "exploratory and must not be "
        "treated as preselected Test results."
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        default="results/mug_e7aabc/data",
    )
    parser.add_argument(
        "--ag-dir",
        default="results/mug_e7ag",
    )
    parser.add_argument(
        "--out",
        default="results/mug_e7ai",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[11, 22, 33],
    )
    parser.add_argument(
        "--rates",
        nargs="+",
        type=float,
        default=list(RATES),
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--edge-threshold",
        type=float,
        default=0.85,
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--finalize-only",
        action="store_true",
    )

    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(
        parents=True, exist_ok=True
    )

    if args.finalize_only:
        finalize(
            out, args.bootstrap
        )
        return

    S = load_module(
        "e7ai_v6",
        ROOT / "scripts/55_mug_e7aabc_full.py",
    )

    AF = load_module(
        "e7ai_af",
        ROOT / "scripts/59_mug_e7af_fixed.py",
    )

    views = AF.load_graphs(
        S,
        Path(args.data_dir),
    )

    train = views["train"]
    val = views["val"]
    test = views["test"]

    log(
        "[DATA]",
        "train", len(train),
        "val", len(val),
        "test", len(test),
    )

    frozen = frozen_fact_count(
        Path(args.ag_dir),
        args.seeds,
        args.rates,
    )

    configuration_rows = []
    validation_rows = []
    graph_rows = []
    fact_rows = []
    rewire_rows = []

    for seed in args.seeds:
        log(
            "\n========== SEED ==========",
            seed
        )

        for g in train + val:
            g.observed = S.dropout(
                g, 0.35, seed
            )

        features = S.TextFeatures(train)

        ranker = S.origin_train(
            train,
            features,
            seed,
        )

        edge_model = S.edge_train(
            train,
            features,
            seed,
        )

        chosen, val_rows = validation_configs(
            S,
            val,
            features,
            ranker,
            edge_model,
            seed,
            args.edge_threshold,
            args.epsilon,
            [r for r in args.rates if r > 0],
        )

        validation_rows.extend(
            val_rows
        )

        log(
            "[VALIDATION SELECTED]",
            chosen
        )

        for mode in ALL_MODES:
            configuration_rows.append({
                "seed": seed,
                "mode": mode,
                "alpha": chosen[mode],
                "candidate_policy":
                    "all_temporal",
                "fact_count_policy":
                    "frozen_AG",
                "uses_test_true_graph": int(
                    mode in ORACLE_MODES
                ),
            })

        for rate in args.rates:
            log(
                "[TEST RATE]",
                seed, rate
            )

            for g in test:
                g.observed = S.dropout(
                    g, rate, seed
                )

            ranks = S.origin_predict(
                test,
                features,
                ranker,
            )

            priors = {}

            for g in test:
                prior_map, audit = make_prior_maps(
                    S,
                    g,
                    features,
                    edge_model,
                    args.edge_threshold,
                    seed,
                    rate,
                )

                priors[g.id] = prior_map
                rewire_rows.append(audit)

            new_graphs, new_facts = (
                test_evaluation(
                    S,
                    test,
                    ranks,
                    priors,
                    frozen,
                    seed,
                    rate,
                    args.epsilon,
                    chosen,
                )
            )

            graph_rows.extend(
                new_graphs
            )
            fact_rows.extend(
                new_facts
            )

            # Persist after each rate.
            save(
                graph_rows,
                out / "ai_graph_cases.csv",
            )
            save(
                fact_rows,
                out / "ai_fact_cases.csv",
            )
            save(
                rewire_rows,
                out / "ai_rewiring_audit.csv",
            )

            log(
                "[RATE COMPLETE]",
                seed, rate
            )

        save(
            configuration_rows,
            out / "ai_selected_configs.csv",
        )
        save(
            validation_rows,
            out / "ai_validation_alpha_grid.csv",
        )

        log(
            "[SEED COMPLETE]",
            seed
        )

    finalize(
        out,
        args.bootstrap,
    )

    log(
        "[DONE] E7-AI finished"
    )


if __name__ == "__main__":
    main()
