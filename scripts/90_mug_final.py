#!/usr/bin/env python3
"""
MUG-GNN FINAL: First Unsupported Mutation Localization

Models
------
M0: Node-feature-only (no graph)
M1: Observed Graph GNN
M2: Reconstructed Graph GNN
M3: Full MUG-GNN (graph + reconstruction + witnesses)

Primary metrics:
  exact origin-set match
  top-3 origin recall
  event-level precision/recall/F1

Evaluation:
  ID test / OOD / multi-origin OOD
  informative / missing / corrupted
  original / weak / inverted / no_witness

Training:
  family-disjoint ID splits
  no test gold or true edges passed to predictor
  learned edge reconstruction, trained on train truth only
  learned origin cardinality, no gold count at test
  semantic/node features without gold/true edge labels

This is a real PyTorch message-passing model.
No PyTorch Geometric dependency.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
DIM = 96
MODES = ("M0", "M1", "M2", "M3")
SCENARIOS = (
    "original", "weak", "inverted", "no_witness"
)

# Never turn these fields into predictive features.
FORBIDDEN = {
    "gold", "label", "labels", "truth", "true_edges",
    "origin", "unsupported", "is_mutation",
    "mutation_origin", "condition", "scenario",
    "family", "case_id", "answer", "target_label",
    "correct", "source_gold", "ground_truth",
}


def load_script(filename, name):
    path = ROOT / "scripts" / filename
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(
        name, path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AU = load_script("75_mug_e7au_av_aw.py", "final_au")
AZ = load_script("78_mug_e7az.py", "final_az")


def stable_seed(*args):
    raw = hashlib.sha256(
        "|".join(map(str, args)).encode()
    ).digest()
    return int.from_bytes(raw[:8], "big") % (2**32)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_csv(path, records):
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)
    os.replace(temp, path)


def as_items(value):
    if value is None:
        return []
    if isinstance(value, (set, list, tuple)):
        return list(value)
    return [value]


def node_records(nodes):
    if isinstance(nodes, dict):
        ids = [str(k) for k in nodes]
        attrs = list(nodes.values())
    elif isinstance(nodes, (list, tuple)):
        ids = []
        attrs = []
        for i, obj in enumerate(nodes):
            if isinstance(obj, dict):
                ident = obj.get(
                    "id", obj.get(
                        "node_id", obj.get("name", i)
                    )
                )
            else:
                ident = obj
            ids.append(str(ident))
            attrs.append(obj)
    else:
        raise TypeError(
            f"Unsupported nodes type: {type(nodes)}"
        )
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate node IDs")
    return ids, attrs


def safe_text(obj, depth=0):
    if depth > 3:
        return ""
    if isinstance(obj, dict):
        chunks = []
        for key, value in obj.items():
            if str(key).lower() in FORBIDDEN:
                continue
            if str(key).lower() in (
                "id", "node_id", "uuid",
                "name", "index"
            ):
                continue
            chunks.append(str(key))
            chunks.append(safe_text(value, depth + 1))
        return " ".join(chunks)
    if isinstance(obj, (list, tuple)):
        return " ".join(
            safe_text(v, depth + 1)
            for v in obj[:30]
        )
    if isinstance(obj, (int, float, bool)):
        return str(obj)
    if isinstance(obj, str):
        return obj[:1000]
    return ""


def hashed_text(text):
    vec = np.zeros(DIM, dtype=np.float32)
    tokens = re.findall(
        r"[\w.\-]+", text.lower()
    )[:256]
    for token in tokens:
        raw = hashlib.blake2b(
            token.encode("utf-8"),
            digest_size=8
        ).digest()
        code = int.from_bytes(raw, "little")
        idx = code % DIM
        sign = 1 if (code >> 8) % 2 else -1
        vec[idx] += sign
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec, len(tokens)


def endpoints(edge):
    if not isinstance(edge, (list, tuple)):
        return None
    if len(edge) < 2:
        return None
    return str(edge[0]), str(edge[1])


def observed_edges(x):
    return [
        ep for ep in (
            endpoints(edge)
            for edge in x.get("observed_edges", [])
        )
        if ep is not None
    ]


def candidates(x, observed):
    # Candidate worlds define the allowable edge search
    # space, not the answer. Gold is never used here.
    worlds, critical = AU.candidate_worlds(x)
    union = set(observed)
    for world in worlds:
        union.update(
            ep for ep in (
                endpoints(edge) for edge in world
            )
            if ep is not None
        )
    union.update(
        ep for ep in (
            endpoints(edge) for edge in critical
        )
        if ep is not None
    )
    return union


def make_graph(x, y, witness, max_nodes):
    ids, attrs = node_records(x["nodes"])
    n = len(ids)
    if not n:
        raise ValueError("Graph has no nodes")
    if n > max_nodes:
        raise ValueError(
            f"Graph has {n} nodes, max={max_nodes}; "
            "increase --max-nodes (no silent truncation)"
        )

    index = {name: i for i, name in enumerate(ids)}
    target = str(x["target"])
    if target not in index:
        raise ValueError(
            f"Target node not found: {target}"
        )

    features = np.zeros(
        (n, DIM + 3), dtype=np.float32
    )
    token_count = 0

    for i, obj in enumerate(attrs):
        text = safe_text(obj)
        h, count = hashed_text(text)
        features[i, :DIM] = h
        features[i, DIM] = float(i == index[target])
        features[i, DIM + 1] = math.log1p(count) / 6
        features[i, DIM + 2] = 1.0
        token_count += count

    observed = set(observed_edges(x))
    possible = candidates(x, observed)

    obs = np.zeros((n, n), dtype=np.float32)
    cand = np.zeros_like(obs)
    truth = np.zeros_like(obs)
    wit = np.zeros_like(obs)

    def put(matrix, edge, val):
        ep = endpoints(edge)
        if ep and ep[0] in index and ep[1] in index:
            u, v = index[ep[0]], index[ep[1]]
            if u != v:
                matrix[u, v] = val

    for edge in observed:
        put(obs, edge, 1.)

    for edge in possible:
        put(cand, edge, 1.)

    # Ground truth used ONLY by supervised trainer and
    # evaluator. Never forwarded to model at test time.
    for edge in y.get("true_edges", []):
        put(truth, edge, 1.)

    for edge, hits in witness.items():
        # Witness evidence is a noisy observation, NOT
        # a gold-supported edge indicator.
        vals = as_items(hits)
        if not vals:
            continue
        rate = sum(bool(v) for v in vals) / len(vals)
        put(wit, edge, rate)

    gold = set(
        str(z) for z in as_items(y["gold"])
    )
    if not gold.issubset(index):
        raise ValueError(
            f"Gold nodes missing from graph: {gold-set(index)}"
        )

    label = np.array(
        [float(name in gold) for name in ids],
        dtype=np.float32
    )

    return {
        "ids": ids,
        "x": features,
        "obs": obs,
        "cand": cand,
        "truth": truth,
        "witness": wit,
        "labels": label,
        "gold": gold,
        "family": str(y["family"]),
        "condition": str(y["condition"]),
        "case_id": str(x["case_id"]),
        "target": target,
        "token_count": token_count,
    }


def tensor_graph(graph, device):
    result = {}
    for name in (
        "x", "obs", "cand",
        "witness", "labels", "truth"
    ):
        result[name] = torch.as_tensor(
            graph[name],
            dtype=torch.float32,
            device=device,
        )
    return result


class MessageLayer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.self_proj = nn.Linear(hidden, hidden)
        self.in_proj = nn.Linear(hidden, hidden)
        self.out_proj = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, adj):
        incoming = adj.T @ h / (
            adj.sum(dim=0)[:, None] + 1
        )
        outgoing = adj @ h / (
            adj.sum(dim=1)[:, None] + 1
        )
        update = (
            self.self_proj(h)
            + self.in_proj(incoming)
            + self.out_proj(outgoing)
        )
        return self.norm(F.relu(update) + h)


class MutationGNN(nn.Module):
    def __init__(self, mode, hidden=64,
                 layers=3, dropout=.15,
                 max_origins=5):
        super().__init__()
        self.mode = mode
        self.max_origins = max_origins

        self.project = nn.Sequential(
            nn.Linear(DIM + 3, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden)
        )
        self.layers = nn.ModuleList(
            MessageLayer(hidden)
            for _ in range(layers)
        )
        self.edge_head = nn.Sequential(
            nn.Linear(2*hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )
        self.origin_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1)
        )
        self.count_head = nn.Sequential(
            nn.Linear(hidden*2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, max_origins)
        )
        self.dropout = dropout

    def forward(self, g):
        h0 = self.project(g["x"])
        n = len(h0)

        a = h0[:, None, :].expand(
            n, n, -1
        )
        b = h0[None, :, :].expand(
            n, n, -1
        )
        edge_logits = self.edge_head(
            torch.cat((a, b), dim=-1)
        ).squeeze(-1)

        edge_prob = torch.sigmoid(edge_logits)
        obs = g["obs"]
        possible = g["cand"]

        if self.mode == "M0":
            adj = torch.zeros_like(obs)
        elif self.mode == "M1":
            adj = obs
        elif self.mode == "M2":
            adj = (
                .65*obs
                + .35*edge_prob*possible
            )
        else:
            # Witness is a noisy edge observation.
            # No hidden scenario ID or gold is provided.
            adj = (
                .50*obs
                + .30*edge_prob*possible
                + .20*g["witness"]*possible
            )

        h = h0
        if self.mode == "M0":
            for _ in range(len(self.layers)):
                h = F.relu(h)
                h = F.dropout(
                    h,
                    self.dropout,
                    self.training
                )
        else:
            for layer in self.layers:
                h = layer(h, adj)
                h = F.dropout(
                    h,
                    self.dropout,
                    self.training
                )

        node_logits = self.origin_head(
            h
        ).squeeze(-1)

        target_mask = g["x"][:, DIM]
        target_idx = int(
            torch.argmax(target_mask).item()
        )
        global_embed = torch.cat((
            h.mean(dim=0),
            h[target_idx],
        ))

        count_logits = self.count_head(
            global_embed
        )

        return node_logits, count_logits, edge_logits


def loss_fn(model, batch, outputs):
    node_logits, count_logits, edge_logits = outputs
    labels = batch["labels"]
    positives = float(labels.sum().item())
    negatives = float(len(labels)-positives)

    pos_weight = torch.tensor(
        min(15., max(1., negatives/max(positives, 1.))),
        device=labels.device
    )

    node_loss = F.binary_cross_entropy_with_logits(
        node_logits, labels, pos_weight=pos_weight
    )

    gold_count = int(positives)
    if gold_count > model.max_origins:
        raise ValueError(
            f"Gold origin count {gold_count} exceeds "
            f"--max-origins {model.max_origins}"
        )
    count_target = torch.tensor(
        [max(0, gold_count-1)],
        device=labels.device
    )
    count_loss = F.cross_entropy(
        count_logits[None, :],
        count_target
    )

    edge_loss = torch.zeros(
        (), device=labels.device
    )

    if model.mode in ("M2", "M3"):
        mask = batch["cand"].bool()
        edge_labels = batch["truth"][mask]
        edge_values = edge_logits[mask]

        if edge_values.numel():
            npos = float(edge_labels.sum().item())
            nneg = float(len(edge_labels)-npos)
            edge_weight = torch.tensor(
                min(10., max(1., nneg/max(1., npos))),
                device=labels.device
            )
            edge_loss = F.binary_cross_entropy_with_logits(
                edge_values,
                edge_labels,
                pos_weight=edge_weight
            )

    return (
        node_loss
        + .5*count_loss
        + .25*edge_loss
    )


def predict_one(model, graph, device):
    model.eval()
    with torch.no_grad():
        batch = tensor_graph(graph, device)
        nlogit, clogit, elogit = model(batch)

        scores = torch.sigmoid(
            nlogit
        ).cpu().numpy()

        k = int(torch.argmax(
            clogit
        ).item()) + 1

        k = min(k, len(scores))
        order = np.argsort(
            -scores, kind="stable"
        )
        selected = {
            graph["ids"][int(i)]
            for i in order[:k]
        }
        top3 = {
            graph["ids"][int(i)]
            for i in order[:min(3, len(order))]
        }

        confidence = float(
            torch.softmax(clogit, dim=0).max().item()
        )

        # Edge reconstruction evaluation only;
        # never substitutes test true_edges into input.
        edge_scores = torch.sigmoid(
            elogit
        ).cpu().numpy()

    return selected, top3, confidence, edge_scores


def evaluate(model, data, device,
             seed, domain, scenario):
    rows = []

    for graph in data:
        pred, top3, confidence, edge_scores = (
            predict_one(model, graph, device)
        )

        gold = graph["gold"]
        tp = len(pred & gold)
        prec = tp/max(1, len(pred))
        recall = tp/max(1, len(gold))
        f1 = (
            2*prec*recall/(prec+recall)
            if prec+recall else 0.
        )

        rows.append({
            "seed": seed,
            "domain": domain,
            "scenario": scenario,
            "method": model.mode,
            "condition": graph["condition"],
            "family": graph["family"],
            "case_id": graph["case_id"],
            "n_nodes": len(graph["ids"]),
            "gold_count": len(gold),
            "predicted_count": len(pred),
            "exact": int(pred == gold),
            "top3_recall": len(top3 & gold)/max(1, len(gold)),
            "precision": prec,
            "recall": recall,
            "f1": f1,
            "confidence": confidence,
            "gold": "|".join(sorted(gold)),
            "prediction": "|".join(sorted(pred)),
        })

    return rows


def summarise(rows):
    out = []
    groups = defaultdict(list)
    keys = (
        "seed", "domain", "scenario",
        "method", "condition"
    )

    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)

    for key, group in sorted(groups.items()):
        result = dict(zip(keys, key))
        result.update({
            "n": len(group),
            "exact": float(np.mean(
                [r["exact"] for r in group]
            )),
            "top3_recall": float(np.mean(
                [r["top3_recall"] for r in group]
            )),
            "precision": float(np.mean(
                [r["precision"] for r in group]
            )),
            "recall": float(np.mean(
                [r["recall"] for r in group]
            )),
            "f1": float(np.mean(
                [r["f1"] for r in group]
            )),
        })
        out.append(result)

    return out


def family_bootstrap(rows, reference,
                     challenger, iterations=1000):
    """
    Cluster bootstrap by unique family.
    Multiple seeds/conditions stay in the cluster.
    """
    by_case = defaultdict(dict)
    for r in rows:
        key = (
            r["seed"], r["domain"],
            r["scenario"], r["case_id"]
        )
        by_case[key][r["method"]] = r

    family_values = defaultdict(list)
    paired = []

    for key, models in by_case.items():
        if reference not in models or challenger not in models:
            continue

        base = models[reference]
        full = models[challenger]
        delta = full["exact"]-base["exact"]
        family_values[full["family"]].append(delta)

        paired.append({
            "seed": full["seed"],
            "domain": full["domain"],
            "scenario": full["scenario"],
            "condition": full["condition"],
            "family": full["family"],
            "baseline": reference,
            "challenger": challenger,
            "delta_exact": delta,
            "challenger_only": int(
                full["exact"] and not base["exact"]
            ),
            "baseline_only": int(
                base["exact"] and not full["exact"]
            ),
        })

    vals = np.array([
        np.mean(v) for v in family_values.values()
    ])
    if len(vals) == 0:
        return None, paired

    rng = np.random.default_rng(
        stable_seed(reference, challenger, len(vals))
    )
    sampled = rng.integers(
        0, len(vals),
        size=(iterations, len(vals))
    )
    boot = vals[sampled].mean(axis=1)

    return {
        "baseline": reference,
        "challenger": challenger,
        "n_families": len(vals),
        "n_pairs": len(paired),
        "mean_delta": float(np.mean(vals)),
        "ci_low": float(np.quantile(boot, .025)),
        "ci_high": float(np.quantile(boot, .975)),
    }, paired


def prepare_split(raw, seed, scenario,
                  silent_rate, max_nodes):
    prepared = AZ.prepare(
        AU, raw, seed, scenario, silent_rate
    )
    return [
        make_graph(x, y, witness, max_nodes)
        for x, y, witness in prepared
    ]


def train_model(mode, train_by_scenario, validation,
                seed, device, args, checkpoint):
    seed_all(seed + MODES.index(mode)*100)

    model = MutationGNN(
        mode=mode,
        hidden=args.hidden,
        layers=args.layers,
        max_origins=args.max_origins
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    if mode == "M3":
        base = train_by_scenario["original"]
        n = len(base)
        assert all(
            len(train_by_scenario[s]) == n
            for s in SCENARIOS
        )
    else:
        base = train_by_scenario["original"]

    best_score = -1.
    best_epoch = 0
    patience_count = 0

    for epoch in range(1, args.epochs+1):
        model.train()

        rng = np.random.default_rng(
            stable_seed(seed, mode, epoch)
        )
        indices = rng.permutation(len(base))
        losses = []

        for i in indices:
            if mode == "M3":
                scenario = SCENARIOS[
                    (epoch+int(i)) % len(SCENARIOS)
                ]
                graph = train_by_scenario[scenario][int(i)]
            else:
                graph = base[int(i)]

            batch = tensor_graph(graph, device)
            optimizer.zero_grad(set_to_none=True)

            outputs = model(batch)
            loss = loss_fn(model, batch, outputs)

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Nonfinite loss: {mode} epoch {epoch}"
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.
            )
            optimizer.step()
            losses.append(loss.item())

        val_rows = evaluate(
            model, validation, device,
            seed, "val", "original"
        )
        val_exact = float(np.mean(
            [r["exact"] for r in val_rows]
        ))
        val_f1 = float(np.mean(
            [r["f1"] for r in val_rows]
        ))
        score = .7*val_exact + .3*val_f1

        print(
            f"[TRAIN] seed={seed} mode={mode} "
            f"epoch={epoch:02d} "
            f"loss={np.mean(losses):.4f} "
            f"val_exact={val_exact:.4f} "
            f"val_f1={val_f1:.4f}",
            flush=True
        )

        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch
            patience_count = 0

            torch.save({
                "state": model.state_dict(),
                "mode": mode,
                "seed": seed,
                "epoch": epoch,
                "val_score": score,
                "args": vars(args),
            }, checkpoint)
        else:
            patience_count += 1

        if patience_count >= args.patience:
            break

    checkpoint_data = torch.load(
        checkpoint,
        map_location=device,
        weights_only=False
    )
    model.load_state_dict(checkpoint_data["state"])
    model.eval()
    return model, best_epoch, best_score


def graph_necessity(models, data, device,
                    seed, domain, scenario):
    """
    Hold ALL node features / witnesses / gold fixed.
    Compare observed graph against removing edges.

    Tests model dependence on graph, not whether
    model can identify which graph is truthful.
    """
    results = []

    for graph in data:
        for mode in ("M1", "M2", "M3"):
            model = models[mode]
            before, _, _, _ = predict_one(
                model, graph, device
            )
            no_graph = dict(graph)
            no_graph["obs"] = np.zeros_like(
                graph["obs"]
            )
            after, _, _, _ = predict_one(
                model, no_graph, device
            )

            gold = graph["gold"]
            results.append({
                "seed": seed,
                "domain": domain,
                "scenario": scenario,
                "condition": graph["condition"],
                "family": graph["family"],
                "case_id": graph["case_id"],
                "method": mode,
                "before_exact": int(before == gold),
                "after_exact": int(after == gold),
                "prediction_changed": int(before != after),
                "delta_exact": int(after == gold)-int(before == gold),
            })

    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out", default="results/mug_final"
    )
    p.add_argument(
        "--seeds", default="1109,1117,1123,1139,1151"
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--max-nodes", type=int, default=512)
    p.add_argument("--max-origins", type=int, default=5)
    p.add_argument("--ood-families", type=int, default=110)
    p.add_argument("--silent-rate", type=float, default=.30)
    p.add_argument(
        "--device", default="auto"
    )
    args = p.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = out/"checkpoints"
    checkpoints.mkdir(exist_ok=True)

    device = (
        "cuda"
        if args.device == "auto"
        and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )

    torch.set_num_threads(
        min(4, os.cpu_count() or 1)
    )

    train_raw = AU.read_id("train")
    val_raw = AU.read_id("val")
    test_raw = AU.read_id("test")

    family_sets = [
        {str(y["family"]) for x, y in records}
        for records in (
            train_raw, val_raw, test_raw
        )
    ]
    for i in range(3):
        for j in range(i+1, 3):
            if family_sets[i] & family_sets[j]:
                raise ValueError(
                    "ID train/val/test family leakage"
                )

    ood_raw = [
        (AU.visible(x), y)
        for x, y in AU.AS.generate_ood(
            AU.V71, args.ood_families, 987654
        )
    ]
    multi_raw = AU.generate_multi(
        args.ood_families, 876543
    )

    seeds = [
        int(s) for s in args.seeds.split(",")
    ]

    all_predictions = []
    all_necessity = []
    training_info = []
    feature_audit = []

    print(
        "[DATA]",
        f"train={len(train_raw)}",
        f"val={len(val_raw)}",
        f"test={len(test_raw)}",
        f"ood={len(ood_raw)}",
        f"multi={len(multi_raw)}",
        f"device={device}",
        flush=True
    )

    for seed in seeds:
        print(
            f"\n========== FINAL SEED {seed} ==========",
            flush=True
        )
        seed_all(seed)

        training = {
            scenario: prepare_split(
                train_raw, seed, scenario,
                args.silent_rate, args.max_nodes
            )
            for scenario in SCENARIOS
        }
        val = prepare_split(
            val_raw, seed, "original",
            args.silent_rate, args.max_nodes
        )

        feature_audit.append({
            "seed": seed,
            "train_cases": len(training["original"]),
            "train_nodes_with_text_tokens": sum(
                bool(g["token_count"])
                for g in training["original"]
            ),
            "average_tokens_per_graph": float(np.mean([
                g["token_count"]
                for g in training["original"]
            ])),
        })

        models = {}

        for mode in MODES:
            checkpoint = checkpoints / (
                f"{mode}_seed{seed}.pt"
            )
            model, best_epoch, val_score = train_model(
                mode, training, val, seed,
                device, args, checkpoint
            )
            models[mode] = model
            training_info.append({
                "seed": seed,
                "method": mode,
                "best_epoch": best_epoch,
                "validation_score": val_score,
                "checkpoint": str(checkpoint)
            })

        for domain, raw in (
            ("test", test_raw),
            ("ood", ood_raw),
            ("multi_ood", multi_raw)
        ):
            for scenario in SCENARIOS:
                data = prepare_split(
                    raw, seed, scenario,
                    args.silent_rate, args.max_nodes
                )

                for mode in MODES:
                    all_predictions.extend(evaluate(
                        models[mode], data,
                        device, seed, domain, scenario
                    ))

                # Main graph necessity: original-quality
                # witnesses, plus inverted stress test.
                if scenario in (
                    "original", "inverted", "no_witness"
                ):
                    all_necessity.extend(
                        graph_necessity(
                            models, data, device,
                            seed, domain, scenario
                        )
                    )

                print(
                    f"[EVAL] seed={seed} "
                    f"domain={domain} "
                    f"scenario={scenario} "
                    f"n={len(data)}",
                    flush=True
                )

        write_csv(
            out/"final_predictions.csv",
            all_predictions
        )
        write_csv(
            out/"final_summary.csv",
            summarise(all_predictions)
        )
        write_csv(
            out/"final_necessity.csv",
            all_necessity
        )
        write_csv(
            out/"final_training.csv",
            training_info
        )
        write_csv(
            out/"final_features.csv",
            feature_audit
        )
        print(
            f"[SEED COMPLETE] {seed}",
            flush=True
        )

    comparisons = []
    paired_rows = []

    # Avoid pooling different test distributions.
    for domain in ("test", "ood", "multi_ood"):
        for scenario in SCENARIOS:
            subset = [
                r for r in all_predictions
                if r["domain"] == domain
                and r["scenario"] == scenario
            ]

            for base, challenger in (
                ("M0", "M1"),
                ("M1", "M2"),
                ("M2", "M3"),
                ("M0", "M3"),
            ):
                stat, pairs = family_bootstrap(
                    subset, base, challenger
                )
                if stat is not None:
                    stat["domain"] = domain
                    stat["scenario"] = scenario
                    comparisons.append(stat)
                    paired_rows.extend(pairs)

    write_csv(
        out/"final_incremental.csv",
        comparisons
    )
    write_csv(
        out/"final_paired.csv",
        paired_rows
    )

    print("\n========== FINAL EVALUATION ==========")

    summary = summarise(all_predictions)
    for domain in ("test", "ood", "multi_ood"):
        for mode in MODES:
            cases = [
                r for r in summary
                if r["domain"] == domain
                and r["scenario"] == "original"
                and r["method"] == mode
            ]
            if not cases:
                continue
            print(
                f"{domain:10s} {mode} "
                f"Exact={np.mean([r['exact'] for r in cases]):.4f} "
                f"F1={np.mean([r['f1'] for r in cases]):.4f} "
                f"Top3={np.mean([r['top3_recall'] for r in cases]):.4f}"
            )

    print("\n[SCIENTIFIC LIMITATIONS]")
    print("- Synthetic benchmark, not natural-language")
    print("  semantic-entailment validation.")
    print("- Node attributes may contain limited text.")
    print("- Candidate-world generator is a common")
    print("  constraint source for M2/M3.")
    print("- Reconstruction labels used in TRAIN only.")
    print("- Witnesses are simulated using known")
    print("  ground truth, not real external sources.")
    print("- No test gold/count/true edges enter forward().")
    print("- No formal selective-risk guarantee claimed.")
    print("- Synthetic OOD does not establish real-world OOD.")
    print("\n[DONE] MUG-GNN FINAL", flush=True)


if __name__ == "__main__":
    main()
