#!/usr/bin/env python3
"""
E7-AP: Learned Provenance Reasoning

Trainable models:
  1. Text + Temporal
  2. Text + Degree
  3. Directed GraphSAGE

Uses only:
  nodes, target, observed_edges

Hidden true edges and possible-world sets are excluded
from inference.

Gold labels are used only for supervised training,
validation, and evaluation.

Outputs:
  ap_predictions.csv
  ap_summary.csv
  ap_pairs.csv
  ap_thresholds.csv
  ap_selective.csv
  ap_text.pt
  ap_degree.pt
  ap_graph.pt
"""

import argparse
import csv
import json
import random
import re

from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]


# ==========================================================
# 1. DATA LOADING
# ==========================================================

def load(data, split):
    xs = json.loads(
        (data / f"v71_{split}_inputs.json").read_text()
    )

    ys = json.loads(
        (data / f"v71_{split}_labels.json").read_text()
    )

    labels = {
        y["case_id"]: y
        for y in ys
    }

    assert len(xs) == len(labels)
    assert len(xs) == len({
        x["case_id"] for x in xs
    })

    for x in xs:
        assert x["case_id"] in labels
        assert set(
            labels[x["case_id"]]["gold"]
        ).issubset(x["nodes"])

    return xs, labels


def parse_claim(txt):
    """
    Parse numeric claim from visible text.

    Does not read oracle U/S states.
    This is not arbitrary natural-language NLI.
    """
    m = re.search(
        r"\b(units|price|revenue)\s*[:=]\s*(\d+)\b",
        str(txt).lower()
    )

    if not m:
        return ("other", 0)

    return (m.group(1), int(m.group(2)))


# ==========================================================
# 2. FEATURE CONSTRUCTION
# ==========================================================

def build_features(records, labels, vectorizer, N):

    F = len(vectorizer.get_feature_names_out()) + 10

    X = np.zeros(
        (len(records), N, F),
        np.float32
    )

    A = np.zeros(
        (len(records), N, N),
        np.float32
    )

    M = np.zeros(
        (len(records), N),
        bool
    )

    Y = np.zeros(
        len(records),
        np.int64
    )

    info = []

    for i, x in enumerate(records):

        nodes = x["nodes"]
        target = x["target"]
        tg = nodes[target]

        target_kind, target_num = parse_claim(
            tg["text"]
        )

        ids = sorted(
            nodes,
            key=lambda n: (
                float(nodes[n]["time"]),
                str(n)
            )
        )

        idx = {
            n: j
            for j, n in enumerate(ids)
        }

        assert len(ids) <= N

        texts = [
            nodes[n]["text"]
            for n in ids
        ]

        tf = vectorizer.transform(
            texts
        ).toarray().astype(np.float32)

        target_vec = vectorizer.transform(
            [tg["text"]]
        ).toarray()[0]

        max_t = max(
            float(nodes[n]["time"])
            for n in ids
        )

        min_t = min(
            float(nodes[n]["time"])
            for n in ids
        )

        span = max(max_t - min_t, 1.0)

        indeg = Counter()
        outdeg = Counter()

        # Directed message passing:
        # information travels from child toward parent.
        for a, b in x["observed_edges"]:

            if a not in idx or b not in idx:
                raise ValueError(
                    "Unknown edge endpoint"
                )

            assert (
                float(nodes[a]["time"])
                <
                float(nodes[b]["time"])
            )

            A[i, idx[a], idx[b]] = 1

            indeg[b] += 1
            outdeg[a] += 1

        candidates = []

        for j, n in enumerate(ids):

            kind, num = parse_claim(
                nodes[n]["text"]
            )

            t = float(nodes[n]["time"])
            is_target = int(n == target)

            has_value = int(
                kind == "revenue"
                and num == target_num
            )

            X[i, j, :tf.shape[1]] = tf[j]

            X[i, j, tf.shape[1]:] = [
                (t - min_t) / span,
                float(is_target),
                float(has_value),
                float(kind == "revenue"),
                float(kind == "units"),
                float(kind == "price"),
                np.log1p(num) / 9,
                np.log1p(target_num) / 9,
                float(
                    np.dot(tf[j], target_vec)
                ),
                float(t < float(tg["time"]))
            ]

            # Identical candidate pool across models.
            # Candidate selection uses only visible text/time.
            if (
                n != target
                and t < float(tg["time"])
                and kind == "revenue"
                and num == target_num
            ):
                candidates.append(j)

        assert candidates, x["case_id"]

        M[i, candidates] = True

        gold = labels[
            x["case_id"]
        ]["gold"]

        if len(gold) != 1:
            raise ValueError(
                f"Expected one gold: {x['case_id']} {gold}"
            )

        Y[i] = idx[gold[0]]

        assert M[i, Y[i]], (
            "Gold not in visible candidate pool: "
            + x["case_id"]
        )

        degree = np.zeros(
            (N, 2),
            np.float32
        )

        for n, j in idx.items():
            degree[j] = [
                indeg[n] / max(len(ids), 1),
                outdeg[n] / max(len(ids), 1)
            ]

        info.append({
            "case_id": x["case_id"],
            "family": labels[
                x["case_id"]
            ]["family"],
            "condition": labels[
                x["case_id"]
            ]["condition"],
            "side": labels[
                x["case_id"]
            ]["side"],
            "ids": ids,
            "degree": degree
        })

    return X, A, M, Y, info


# ==========================================================
# 3. LEARNED MODELS
# ==========================================================

class Ranker(nn.Module):

    def __init__(
        self,
        dim,
        mode,
        hidden=64,
        layers=6
    ):
        super().__init__()

        self.mode = mode
        self.layers = layers

        entry_dim = dim + (
            2 if mode == "degree" else 0
        )

        self.entry = nn.Sequential(
            nn.Linear(entry_dim, hidden),
            nn.ReLU()
        )

        if mode == "graph":

            self.up = nn.ModuleList([
                nn.Linear(
                    hidden, hidden, bias=False
                )
                for _ in range(layers)
            ])

            self.down = nn.ModuleList([
                nn.Linear(
                    hidden, hidden, bias=False
                )
                for _ in range(layers)
            ])

            self.self_layers = nn.ModuleList([
                nn.Linear(hidden, hidden)
                for _ in range(layers)
            ])

            self.readout = nn.Sequential(
                nn.Linear(
                    hidden * (layers + 1),
                    hidden
                ),
                nn.ReLU(),
                nn.Linear(hidden, 1)
            )

        else:

            self.readout = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1)
            )

    def forward(
        self,
        x,
        adj,
        deg,
        mask
    ):

        if self.mode == "degree":
            x = torch.cat(
                [x, deg],
                dim=-1
            )

        z = self.entry(x)

        if self.mode == "graph":

            states = [z]

            up = adj / (
                adj.sum(
                    -1, keepdim=True
                ).clamp(min=1)
            )

            down = adj.transpose(1, 2)

            down = down / (
                down.sum(
                    -1, keepdim=True
                ).clamp(min=1)
            )

            for k in range(self.layers):

                z = torch.relu(
                    self.self_layers[k](z)
                    +
                    self.up[k](
                        torch.bmm(up, z)
                    )
                    +
                    self.down[k](
                        torch.bmm(down, z)
                    )
                )

                states.append(z)

            # Jumping Knowledge aggregation.
            z = torch.cat(
                states,
                dim=-1
            )

        logits = self.readout(
            z
        ).squeeze(-1)

        return logits.masked_fill(
            ~mask,
            -1e8
        )


# ==========================================================
# 4. TRAINING
# ==========================================================

@torch.no_grad()
def evaluate_model(
    model,
    data,
    device,
    batch=128
):

    x, a, m, y, d = data

    model.eval()

    pred = []
    conf = []

    for i in range(0, len(x), batch):

        bx = torch.from_numpy(
            x[i:i+batch]
        ).to(device)

        ba = torch.from_numpy(
            a[i:i+batch]
        ).to(device)

        bd = torch.from_numpy(
            d[i:i+batch]
        ).to(device)

        bm = torch.from_numpy(
            m[i:i+batch]
        ).to(device)

        logits = model(
            bx, ba, bd, bm
        )

        p = torch.softmax(
            logits,
            dim=-1
        )

        pred.extend(
            p.argmax(-1).cpu().tolist()
        )

        conf.extend(
            p.max(-1).values.cpu().tolist()
        )

    return (
        np.asarray(pred),
        np.asarray(conf)
    )


def fit(
    mode,
    train,
    val,
    seed,
    epochs,
    batch,
    lr,
    device
):

    torch.manual_seed(seed)

    xx, aa, mm, yy, dd = train

    model = Ranker(
        xx.shape[-1],
        mode
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4
    )

    tensors = [
        torch.from_numpy(z)
        for z in (
            xx, aa, dd, mm, yy
        )
    ]

    loader = DataLoader(
        TensorDataset(*tensors),
        batch_size=batch,
        shuffle=True
    )

    best = -1
    state = None
    patience = 0

    for epoch in range(epochs):

        model.train()
        losses = []

        for bx, ba, bd, bm, by in loader:

            bx, ba, bd, bm, by = [
                z.to(device)
                for z in (
                    bx, ba, bd, bm, by
                )
            ]

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                bx, ba, bd, bm
            )

            loss = (
                nn.functional.cross_entropy(
                    logits, by
                )
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                2.0
            )

            optimizer.step()

            losses.append(
                float(loss.item())
            )

        pred, conf = evaluate_model(
            model,
            val,
            device,
            batch
        )

        val_exact = float(
            (pred == val[3]).mean()
        )

        if val_exact > best + 1e-7:

            best = val_exact

            state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            patience = 0

        else:
            patience += 1

        if (
            epoch == 0
            or (epoch + 1) % 5 == 0
        ):

            print(
                f"[TRAIN] {mode:6} "
                f"epoch={epoch+1:02d} "
                f"loss={np.mean(losses):.4f} "
                f"val_clean_exact={val_exact:.4f}",
                flush=True
            )

        if patience >= 9:
            break

    model.load_state_dict(state)

    return model, best


# ==========================================================
# 5. OUTPUT HELPERS
# ==========================================================

def write_csv(path, rows):

    if not rows:
        return

    with path.open(
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


# ==========================================================
# 6. MAIN EXPERIMENT
# ==========================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--data-dir",
        default="results/mug_e7ao/data"
    )

    ap.add_argument(
        "--out",
        default="results/mug_e7ap"
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=1109
    )

    ap.add_argument(
        "--epochs",
        type=int,
        default=25
    )

    ap.add_argument(
        "--batch",
        type=int,
        default=48
    )

    ap.add_argument(
        "--lr",
        type=float,
        default=0.0015
    )

    ap.add_argument(
        "--device",
        default="cpu"
    )

    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    torch.set_num_threads(4)

    data = ROOT / args.data_dir
    out = ROOT / args.out

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    raw = {
        sp: load(data, sp)
        for sp in (
            "train", "val", "test"
        )
    }

    families = {
        sp: {
            y["family"]
            for y in labels.values()
        }
        for sp, (_, labels)
        in raw.items()
    }

    for a, b in (
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ):
        assert not (
            families[a] & families[b]
        ), "Family split leakage!"

    for sp, (xs, ys) in raw.items():

        print(
            f"[LOAD] {sp}: "
            f"{len(xs)} cases / "
            f"{len(families[sp])} families",
            flush=True
        )

    # Train-only vocabulary.
    texts = [
        v["text"]
        for x in raw["train"][0]
        for v in x["nodes"].values()
    ]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=128,
        sublinear_tf=True
    )

    vectorizer.fit(texts)

    N = max(
        len(x["nodes"])
        for sp in raw
        for x in raw[sp][0]
    )

    full = {
        sp: build_features(
            *raw[sp],
            vectorizer,
            N
        )
        for sp in raw
    }

    def subset(sp, selected):

        X, A, M, Y, info = full[sp]

        ix = [
            i for i, z in enumerate(info)
            if z["condition"] in selected
        ]

        D = np.stack([
            z["degree"]
            for z in info
        ]).astype(np.float32)

        return (
            X[ix],
            A[ix],
            M[ix],
            Y[ix],
            D[ix]
        )

    # Train on reliable informative and
    # uninformative cases.
    train = subset(
        "train",
        {"informative", "uninformative"}
    )

    val = subset(
        "val",
        {"informative", "uninformative"}
    )

    print(
        f"[DATA] train={len(train[0])}, "
        f"val_clean={len(val[0])}, "
        f"max_nodes={N}, "
        f"feature_dim={train[0].shape[-1]}",
        flush=True
    )

    outputs = []
    summary = []

    # Three learnable models.
    for mi, mode in enumerate(
        ("text", "degree", "graph")
    ):

        model, val_score = fit(
            mode,
            train,
            val,
            args.seed + mi,
            args.epochs,
            args.batch,
            args.lr,
            args.device
        )

        torch.save({
            "state_dict": model.state_dict(),
            "feature_dim": train[0].shape[-1],
            "mode": mode,
            "vocab": vectorizer.vocabulary_
        }, out / f"ap_{mode}.pt")

        for sp in ("val", "test"):

            X, A, M, Y, info = full[sp]

            D = np.stack([
                z["degree"]
                for z in info
            ]).astype(np.float32)

            pred, conf = evaluate_model(
                model,
                (X, A, M, Y, D),
                args.device,
                args.batch
            )

            for i, z in enumerate(info):

                outputs.append({
                    "split": sp,
                    "method": mode,
                    "case_id": z["case_id"],
                    "family": z["family"],
                    "condition": z["condition"],
                    "side": z["side"],
                    "gold": z["ids"][Y[i]],
                    "prediction": z["ids"][pred[i]],
                    "correct": int(
                        Y[i] == pred[i]
                    ),
                    "confidence": round(
                        float(conf[i]), 6
                    )
                })

        print(
            f"[FIT] {mode} "
            f"val_clean_exact={val_score:.4f}",
            flush=True
        )

    # =====================================================
    # 7. VALIDATION-BASED SELECTIVE PREDICTION
    # =====================================================

    thresholds = []

    for mode in (
        "text", "degree", "graph"
    ):

        val_rows = [
            z for z in outputs
            if z["split"] == "val"
            and z["method"] == mode
        ]

        cs = sorted({
            float(z["confidence"])
            for z in val_rows
        })

        threshold_candidates = (
            [0.0] + cs + [1.000001]
        )

        best = None

        for threshold in threshold_candidates:

            selected = [
                z for z in val_rows
                if z["confidence"] >= threshold
            ]

            coverage = (
                len(selected) / len(val_rows)
            )

            if coverage < 0.25:
                continue

            utility = (
                sum(
                    1 if z["correct"] else -1
                    for z in selected
                )
                / len(val_rows)
            )

            key = (
                utility,
                coverage,
                -threshold
            )

            if best is None or key > best[0]:
                best = (
                    key, threshold
                )

        threshold = best[1]

        thresholds.append({
            "method": mode,
            "threshold": threshold,
            "val_utility": best[0][0],
            "val_coverage": best[0][1]
        })

        for z in outputs:

            if z["method"] == mode:

                z["selective_answered"] = int(
                    z["confidence"] >= threshold
                )

                z["selective_correct"] = int(
                    z["correct"]
                    and z["selective_answered"]
                )

    write_csv(
        out / "ap_thresholds.csv",
        thresholds
    )

    write_csv(
        out / "ap_predictions.csv",
        outputs
    )

    # =====================================================
    # 8. ACCURACY SUMMARY
    # =====================================================

    group_keys = sorted({
        (
            z["split"],
            z["condition"],
            z["method"]
        )
        for z in outputs
    })

    for sp, cond, mode in group_keys:

        group = [
            z for z in outputs
            if z["split"] == sp
            and z["condition"] == cond
            and z["method"] == mode
        ]

        summary.append({
            "split": sp,
            "condition": cond,
            "method": mode,
            "cases": len(group),
            "exact": (
                sum(
                    z["correct"]
                    for z in group
                ) / len(group)
            ),
            "mean_confidence": (
                sum(
                    z["confidence"]
                    for z in group
                ) / len(group)
            )
        })

    write_csv(
        out / "ap_summary.csv",
        summary
    )

    # =====================================================
    # 9. SELECTIVE RISK
    # =====================================================

    selective = []

    for sp, cond, mode in group_keys:

        group = [
            z for z in outputs
            if z["split"] == sp
            and z["condition"] == cond
            and z["method"] == mode
        ]

        answered = sum(
            z["selective_answered"]
            for z in group
        )

        correct = sum(
            z["selective_correct"]
            for z in group
        )

        selective.append({
            "split": sp,
            "condition": cond,
            "method": mode,
            "cases": len(group),
            "coverage": answered / len(group),
            "risk": (
                (answered - correct) / answered
                if answered else None
            ),
            "answered_accuracy": (
                correct / answered
                if answered else None
            ),
            "abstained": len(group) - answered
        })

    write_csv(
        out / "ap_selective.csv",
        selective
    )

    # =====================================================
    # 10. MATCHED PAIR EVALUATION
    # =====================================================

    pairs = []

    for sp in ("val", "test"):

        for mode in (
            "text", "degree", "graph"
        ):

            groups = defaultdict(dict)

            for z in outputs:

                if (
                    z["split"] == sp
                    and z["method"] == mode
                    and z["condition"] == "informative"
                ):

                    groups[z["family"]][
                        z["side"]
                    ] = z

            for family, pair in groups.items():

                assert set(pair) == {
                    "A", "B"
                }

                pairs.append({
                    "split": sp,
                    "method": mode,
                    "family": family,
                    "both_correct": int(
                        pair["A"]["correct"]
                        and pair["B"]["correct"]
                    ),
                    "prediction_changes": int(
                        pair["A"]["prediction"]
                        != pair["B"]["prediction"]
                    )
                })

    write_csv(
        out / "ap_pairs.csv",
        pairs
    )

    # =====================================================
    # 11. TERMINAL REPORT
    # =====================================================

    print(
        "\n=== E7-AP TEST SUMMARY ==="
    )

    for z in summary:

        if z["split"] != "test":
            continue

        print(
            f"{z['condition']:14} "
            f"{z['method']:7} "
            f"n={z['cases']:3} "
            f"exact={z['exact']:.4f} "
            f"confidence={z['mean_confidence']:.4f}"
        )

    print(
        "\n=== E7-AP INFORMATIVE MATCHED PAIRS ==="
    )

    for mode in (
        "text", "degree", "graph"
    ):

        g = [
            z for z in pairs
            if z["split"] == "test"
            and z["method"] == mode
        ]

        print(
            f"{mode:7}: "
            f"both_correct="
            f"{sum(z['both_correct'] for z in g)}/{len(g)} "
            f"flip="
            f"{sum(z['prediction_changes'] for z in g)}/{len(g)}"
        )

    print(
        "\n=== E7-AP SELECTIVE TEST ==="
    )

    for z in selective:

        if z["split"] != "test":
            continue

        risk = (
            "NA" if z["risk"] is None
            else f"{z['risk']:.4f}"
        )

        print(
            f"{z['condition']:14} "
            f"{z['method']:7} "
            f"coverage={z['coverage']:.4f} "
            f"risk={risk}"
        )

    print("\nLIMITATIONS:")
    print(
        "- Numeric semantics use regex parsing."
    )
    print(
        "- Topology families remain synthetic."
    )
    print(
        "- Missing/corrupted graphs may be "
        "observationally indistinguishable."
    )
    print(
        "- Confidence threshold is validation-tuned, "
        "not a proven corruption detector."
    )

    print(
        f"\n[DONE] {out}",
        flush=True
    )


if __name__ == "__main__":
    main()
