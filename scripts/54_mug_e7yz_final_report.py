#!/usr/bin/env python3
"""Final paired-bootstrap and cardinality audit for E7-Z."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"

GRAPHS = OUT / "mug_e7z_graph_cases.csv"
FACTS = OUT / "mug_e7z_fact_cases.csv"
COUNTS = OUT / "mug_e7z_count_cases.csv"

for p in (GRAPHS, FACTS, COUNTS):
    if not p.exists():
        raise FileNotFoundError(p)

g = pd.read_csv(GRAPHS)
f = pd.read_csv(FACTS)
c = pd.read_csv(COUNTS)

g = g[g.setting == "E2E"].copy()
f = f[f.setting == "E2E"].copy()
c = c[c.setting == "E2E"].copy()

seeds = sorted(g.seed.unique())
graph_ids = sorted(g.graph_id.unique())

modes = [
    "observed",
    "hard_augmented",
    "temporal",
    "soft_edge",
]

expected = len(seeds) * len(graph_ids)

for mode in modes:
    d = g[g["mode"] == mode]
    if len(d) != expected:
        raise RuntimeError(
            f"Incomplete mode {mode}: "
            f"{len(d)} vs {expected}"
        )

    if d.duplicated(["seed", "graph_id"]).any():
        raise RuntimeError(
            f"Duplicate graph rows: {mode}"
        )

rows = []

for mode in modes:
    df = g[g["mode"] == mode]

    for seed in seeds:
        part = df[df.seed == seed]
        for bucket, selector in (
            ("all", part.index),
            ("empty", part[
                part.empty_graph == 1
            ].index),
            ("nonempty", part[
                part.empty_graph == 0
            ].index),
        ):
            subset = part.loc[selector]
            rows.append({
                "mode": mode,
                "seed": seed,
                "bucket": bucket,
                "graphs": len(subset),
                "graph_exact": (
                    subset.graph_exact.mean()
                    if len(subset) else np.nan
                ),
            })

bucket = pd.DataFrame(rows)
bucket.to_csv(
    OUT/"mug_e7z_graph_buckets.csv",
    index=False,
)

count_rows = []

for (mode, seed, gold_n), d in c.groupby(
    ["mode", "seed", "gold_count"]
):
    count_rows.append({
        "mode": mode,
        "seed": seed,
        "gold_count": gold_n,
        "instances": len(d),
        "count_exact": float(
            (d.gold_count == d.predicted_count).mean()
        ),
        "count_mae": float(
            abs(d.gold_count-d.predicted_count).mean()
        ),
        "mean_predicted_count": float(
            d.predicted_count.mean()
        ),
    })

pd.DataFrame(count_rows).to_csv(
    OUT/"mug_e7z_count_buckets.csv",
    index=False,
)

rng = np.random.default_rng(20261109)
n = len(graph_ids)

weights = np.zeros((1501, n), dtype=float)
weights[0] = 1

for r in range(1, 1501):
    drawn = rng.integers(0, n, n)
    weights[r] = np.bincount(
        drawn, minlength=n
    )

lookup = {
    gid:i for i,gid in enumerate(graph_ids)
}

arrays = {}

for mode in modes:
    a = np.zeros(
        (len(seeds), n, 3), dtype=float
    )

    for i, seed in enumerate(seeds):
        sub = g[
            (g["mode"] == mode)
            & (g.seed == seed)
        ]

        for row in sub.itertuples(index=False):
            j = lookup[row.graph_id]
            a[i,j,0] = row.graph_exact
            a[i,j,1] = (
                row.graph_exact
                if row.empty_graph == 0 else 0
            )
            a[i,j,2] = int(
                row.empty_graph == 0
            )

    arrays[mode] = a


def boot_rate(mode, nonempty):
    a = arrays[mode]
    numerator = (
        a[:,:,1] if nonempty else a[:,:,0]
    )
    denominator = (
        a[:,:,2] if nonempty
        else np.ones((len(seeds),n))
    )

    num = np.einsum(
        "dg,sg->ds", weights, numerator
    )
    den = np.einsum(
        "dg,sg->ds", weights, denominator
    )

    return np.nanmean(
        np.divide(
            num, den,
            out=np.full_like(num, np.nan),
            where=den > 0,
        ),
        axis=1,
    )


boots = []

for mode in modes:
    if mode == "observed":
        continue

    for nonempty in (False, True):
        diff = (
            boot_rate(mode, nonempty)
            - boot_rate("observed", nonempty)
        )

        valid = diff[1:][
            np.isfinite(diff[1:])
        ]

        lo, hi = np.quantile(
            valid, [.025, .975]
        )

        boots.append({
            "comparison": mode+"_minus_observed",
            "metric": (
                "nonempty_graph_exact"
                if nonempty else "graph_exact"
            ),
            "delta": diff[0],
            "ci95_low": lo,
            "ci95_high": hi,
            "graphs": n,
            "reps": 1500,
        })

boot = pd.DataFrame(boots)

boot.to_csv(
    OUT/"mug_e7z_paired_bootstrap.csv",
    index=False,
)

print("\n========== CARDINALITY AUDIT ==========")
print(
    pd.DataFrame(count_rows)
    .groupby(["mode","gold_count"],as_index=False)
    [["count_exact","count_mae","mean_predicted_count"]]
    .mean()
    .to_string(index=False)
)

print("\n========== GRAPH BUCKETS ==========")
print(
    bucket.groupby(["mode","bucket"],as_index=False)
    ["graph_exact"].mean().to_string(index=False)
)

print("\n========== PAIRED BOOTSTRAP ==========")
print(boot.to_string(index=False))

print("\n[DONE] E7-YZ final report complete")
