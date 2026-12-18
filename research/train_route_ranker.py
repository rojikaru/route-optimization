"""Train a graph ranker and its feature-matched non-graph control on sealed labels."""

import argparse
import json
from copy import deepcopy
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gtfs_optimization.ranking import evaluate_pool, summarize_pools

SEEDS = (901, 902, 903)
BATCH = 24
EPOCHS = 35
WIDTH = 24


@dataclass
class ModelData:
    parent: torch.Tensor
    edit: torch.Tensor
    scalar: torch.Tensor
    focus: torch.Tensor
    pool_index: torch.Tensor
    feasible: torch.Tensor
    target: torch.Tensor
    edge: torch.Tensor
    weight: torch.Tensor

    def batch(self, index):
        return (
            torch.cat([self.parent[self.pool_index[index]], self.edit[index]], dim=-1),
            self.focus[index],
            self.scalar[index],
        )


def standardize(values: np.ndarray, fit: np.ndarray) -> tuple[np.ndarray, list, list]:
    population = values[fit].reshape(-1, values.shape[-1])
    center = population.mean(axis=0)
    spread = np.maximum(population.std(axis=0), 1e-6)
    return np.clip((values - center) / spread, -12, 12), center.tolist(), spread.tolist()


def load_tensor_data(raw, train, device):
    target = raw["delta_att"]
    is_feasible = raw["feasible"]
    usable = train[is_feasible[train] & np.isfinite(target[train])]
    if not len(usable):
        raise ValueError("Training trajectories contain no feasible finite label")
    mean = float(target[usable].mean())
    scale = max(1e-4, float(target[usable].std()))
    names = ("pool_features", "edit_features", "scalars")
    indices = (np.unique(raw["pool_index"][train]), train, train)
    normalized, normalizers = [], {}
    for name, subset in zip(names, indices, strict=True):
        value, center, spread = standardize(raw[name], subset)
        normalized.append(torch.as_tensor(value, device=device, dtype=torch.float32))
        normalizers[name] = {"mean": center, "std": spread}
    focus = raw["edit_features"][:, :, :2].any(axis=-1)
    data = ModelData(
        *normalized,
        torch.as_tensor(focus, device=device),
        torch.as_tensor(raw["pool_index"], device=device, dtype=torch.long),
        torch.as_tensor(is_feasible, device=device, dtype=torch.float32),
        torch.as_tensor(np.nan_to_num((target - mean) / scale), device=device, dtype=torch.float32),
        torch.as_tensor(raw["edges"], device=device, dtype=torch.long),
        torch.as_tensor(raw["edge_weight"], device=device, dtype=torch.float32),
    )
    return data, mean, scale, normalizers


class RouteRanker(nn.Module):
    edges: torch.Tensor
    edge_weights: torch.Tensor
    in_weight: torch.Tensor
    out_weight: torch.Tensor

    def __init__(self, data: ModelData, use_graph: bool):
        super().__init__()
        dim = data.parent.shape[-1] + data.edit.shape[-1]
        self.use_graph = use_graph
        self.register_buffer("edges", data.edge)
        self.register_buffer("edge_weights", data.weight)
        n = data.parent.shape[1]
        self.register_buffer("in_weight", self._normalizer(data.edge[:, 1], data.weight, n))
        self.register_buffer("out_weight", self._normalizer(data.edge[:, 0], data.weight, n))
        self.layers = nn.ModuleList([nn.Linear(3 * dim, WIDTH), nn.Linear(3 * WIDTH, WIDTH)])
        self.output = nn.Sequential(
            nn.Linear(2 * WIDTH + data.scalar.shape[-1], WIDTH), nn.ReLU(), nn.Linear(WIDTH, 2)
        )

    @staticmethod
    def _normalizer(dst: torch.Tensor, weights: torch.Tensor, n: int) -> torch.Tensor:
        total = weights.new_zeros(n)
        total.index_add_(0, dst, weights)
        return total.clamp(min=1e-12).view(1, n, 1)

    def _message(self, x, src, dst, denom):
        source_data = x.index_select(1, src) * self.edge_weights.view(1, -1, 1)
        return torch.zeros_like(x).index_add_(1, dst, source_data) / denom

    def forward(self, x, focus, scalars):
        src, dst = self.edges[:, 0], self.edges[:, 1]
        for layer in self.layers:
            if self.use_graph:
                incoming = self._message(x, src, dst, self.in_weight)
                outgoing = self._message(x, dst, src, self.out_weight)
            else:
                incoming = outgoing = x
            x = torch.relu(layer(torch.cat((x, incoming, outgoing), dim=-1)))
        which = focus.unsqueeze(-1)
        local = (x * which).sum(dim=1) / which.sum(dim=1).clamp(min=1)
        return self.output(torch.cat([local, x.mean(dim=1), scalars], dim=-1))


def ranked_rows(raw, indices, scores, cost_weight):
    rows = []
    for group in np.unique(raw["pool_index"][indices]):
        take = np.flatnonzero(raw["pool_index"][indices] == group)
        examples = indices[take]
        result = evaluate_pool(
            raw["delta_att"][examples],
            raw["scalars"][examples, 0],
            raw["feasible"][examples],
            np.argsort(scores[take], kind="stable"),
            cost_weight,
        )
        rows.append({"pool": int(group), "seed": int(raw["seed"][examples[0]]), **result})
    return rows


def score_model(model, data, indices, mean, scale, cost_weight, operator_delta):
    model.eval()
    tensor = torch.as_tensor(indices, device=data.parent.device, dtype=torch.long)
    begin = monotonic()
    predictions = []
    with torch.inference_mode():
        for batch in tensor.split(BATCH):
            logits = model(*data.batch(batch))
            time = logits[:, 0] * scale + mean
            infeasible_penalty = 2 * scale * torch.sigmoid(-logits[:, 1])
            predictions.append((time + infeasible_penalty).cpu().numpy())
    return np.concatenate(predictions) + cost_weight * operator_delta, monotonic() - begin


def train_epoch(data, model, optimizer, permutation):
    model.train()
    for batch in permutation.split(BATCH):
        logits = model(*data.batch(batch))
        feasible = data.feasible[batch]
        arrival = F.smooth_l1_loss(logits[:, 0], data.target[batch], reduction="none")
        loss = (arrival * feasible).sum() / feasible.sum().clamp(min=1)
        loss += F.binary_cross_entropy_with_logits(logits[:, 1], feasible)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def fit(raw, data, train, validation, mean, scale, cost_weight, use_graph, seed):
    torch.manual_seed(seed)
    model = RouteRanker(data, use_graph).to(data.parent.device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.003)
    start = monotonic()
    volume = torch.as_tensor(train, device=data.parent.device, dtype=torch.long)
    best, state, epoch_at_best = (float("inf"), float("inf")), None, 0
    for epoch in range(1, EPOCHS + 1):
        order = torch.randperm(len(volume), device=volume.device)
        train_epoch(data, model, optim, volume[order])
        if epoch % 5:
            continue
        score, _ = score_model(
            model, data, validation, mean, scale, cost_weight, raw["scalars"][validation, 0]
        )
        sample = summarize_pools(ranked_rows(raw, validation, score, cost_weight))
        regret = sample["top3_regret_mean_s"]
        key = (1 - sample["top3_feasible_rate"], regret if regret is not None else float("inf"))
        if key < best:
            best, state, epoch_at_best = key, deepcopy(model.state_dict()), epoch
    if state is None:
        raise ValueError("Validation split contains no scorable pools")
    model.load_state_dict(state)
    return model, {
        "train_seed": seed,
        "validation_epoch": epoch_at_best,
        "training_seconds": monotonic() - start,
        "validation_top3_feasible_rate": 1 - best[0],
        "validation_top3_regret_mean_s": best[1],
    }


def baseline_scores(raw, test):
    local_demand = raw["scalars"][test, 2]
    cost = raw["scalars"][test, 0]
    cheap = -local_demand / (1 + np.abs(cost))
    random = np.random.default_rng(4520).random((200, len(test)))
    return cheap, random


def result_entry(rows):
    return {
        "overall": summarize_pools(rows),
        "by_trajectory": {
            str(s): summarize_pools([r for r in rows if r["seed"] == s])
            for s in sorted({r["seed"] for r in rows})
        },
    }


def later_decision(metrics):
    graph = metrics["gnn"]["by_trajectory"]
    for seed, score in graph.items():
        controls = [
            metrics[name]["by_trajectory"][seed]
            for name in (
                "mlp",
                "hand_heuristic",
                "uniform_expected",
            )
        ]
        best = max(controls, key=lambda row: (row["first_pareto_rate"], row["first_feasible_rate"]))
        if not (
            score["first_pareto_rate"] > best["first_pareto_rate"]
            and score["first_feasible_rate"] >= best["first_feasible_rate"]
        ):
            return False
    return True


def learning_results(raw, device, cost_weight, out):
    groups = {
        name: np.flatnonzero(raw["split"] == name) for name in ("train", "validation", "test")
    }
    seal = {
        name: set(raw["candidate"][ids]) | set(raw["parent"][ids]) for name, ids in groups.items()
    }
    if any(
        seal[a] & seal[b]
        for a, b in (("train", "test"), ("train", "validation"), ("validation", "test"))
    ):
        raise ValueError("A route topology overlaps learning splits")
    data, mean, scale, normalizers = load_tensor_data(raw, groups["train"], device)
    test = groups["test"]
    metrics = {}
    cheap, random_scores = baseline_scores(raw, test)
    metrics["hand_heuristic"] = result_entry(ranked_rows(raw, test, cheap, cost_weight))
    metrics["uniform_expected"] = result_entry(
        [pool for score in random_scores for pool in ranked_rows(raw, test, score, cost_weight)]
    )
    uniform = metrics["uniform_expected"]
    for score in [uniform["overall"], *uniform["by_trajectory"].values()]:
        score["pools"] //= len(random_scores)
        score["with_feasible"] //= len(random_scores)
    uniform["random_rankings_per_pool"] = len(random_scores)
    for method, graph in (("mlp", False), ("gnn", True)):
        outputs, repetitions = [], []
        for seed in SEEDS:
            model, row = fit(
                raw,
                data,
                groups["train"],
                groups["validation"],
                mean,
                scale,
                cost_weight,
                graph,
                seed,
            )
            score, inference_time = score_model(
                model, data, test, mean, scale, cost_weight, raw["scalars"][test, 0]
            )
            outputs.append(score)
            repetitions.append(
                {
                    **row,
                    "inference_seconds": inference_time,
                    **result_entry(ranked_rows(raw, test, score, cost_weight)),
                }
            )
            state = {
                name: value.detach().cpu().numpy() for name, value in model.state_dict().items()
            }
            np.savez_compressed(out / f"{method}-{seed}.npz", **state)
            print(method, seed, row["validation_epoch"], repetitions[-1]["overall"], flush=True)
        metrics[method] = {
            **result_entry(ranked_rows(raw, test, np.mean(outputs, axis=0), cost_weight)),
            "repetitions": repetitions,
        }
    return {
        "device": str(device),
        "torch": torch.__version__,
        "hidden_width": WIDTH,
        "seed_groups": {
            name: sorted(set(map(int, raw["seed"][ids]))) for name, ids in groups.items()
        },
        "target_scale_s": scale,
        "target_mean_s": mean,
        "economic_weight": cost_weight,
        "normalizers": normalizers,
        "results": metrics,
        "advance_to_k4": later_decision(metrics),
    }


def main(args):
    with np.load(args.labels, allow_pickle=False) as data:
        raw = {key: data[key] for key in data.files}
    config = json.loads(args.labels.with_suffix(".json").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    gpu_available = torch.cuda.is_available()
    choice = ("cuda" if gpu_available else "cpu") if args.device == "auto" else args.device
    if choice == "cuda" and not gpu_available:
        raise ValueError("Requested CUDA is unavailable")
    start = monotonic()
    result = learning_results(raw, torch.device(choice), config["cost_weight"], args.out)
    with args.labels.open("rb") as file:
        result["labels_sha256"] = file_digest(file, "sha256").hexdigest()
    result["seconds"] = monotonic() - start
    result["label_generation_seconds"] = config["elapsed_seconds"]
    (args.out / "ranking.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("out/gnn-pilot/labels.npz"))
    parser.add_argument("--out", type=Path, default=Path("out/gnn-pilot/ranking"))
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    main(parser.parse_args())
