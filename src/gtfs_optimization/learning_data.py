"""Exact labels and pre-edit features for the exploratory Lviv ranking experiment."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import pairwise
from random import Random
from typing import TYPE_CHECKING

import numpy as np

from .evaluate import additions
from .routes import Network, Route
from .search import mutated

if TYPE_CHECKING:
    from .cli import Study

MODES = ("А", "Т", "Тр")
SPLITS = {
    **dict.fromkeys(range(701, 707), "train"),
    **dict.fromkeys(range(707, 709), "validation"),
    **dict.fromkeys(range(709, 711), "test"),
}
POOL_LIMIT = 12
POOL_SIZE = 8
COST_WEIGHT = 0.003  # seconds of passenger time per additional route-minute
STATIC_FEATURES = (
    "origin_demand",
    "destination_demand",
    "in_degree",
    "out_degree",
    "in_link_seconds",
    "out_link_seconds",
    "mandatory_station",
)
PARENT_FEATURES = ("bus_service", "trolley_service", "tram_service", "sole_protected_locations")
EDIT_FEATURES = ("added_edge_ends", "removed_edge_ends", "bus_edit", "trolley_edit", "tram_edit")
SCALARS = ("delta_route_minutes", "minimum_new_link_count", "net_focus_demand")


@dataclass
class LabelledPool:
    seed: int
    parent: str
    candidates: list[str]
    node_features: np.ndarray
    edit_features: np.ndarray
    scalars: np.ndarray
    delta_att: np.ndarray
    feasible: np.ndarray


def digest(network: Network) -> str:
    lines = sorted((r.mode, *sorted(r.paths)) for r in network)
    return sha256(repr(lines).encode()).hexdigest()


def static_graph(study: Study) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    weights = study.evaluator.weights
    edges = np.array(sorted(weights), dtype=np.int32)
    seconds = np.array([weights[u, v] for u, v in edges], dtype=np.float32)
    demand = study.evaluator.demand
    n = len(demand)
    incoming = np.bincount(edges[:, 1], minlength=n)
    outgoing = np.bincount(edges[:, 0], minlength=n)
    fixed = np.column_stack(
        [
            demand.sum(axis=1),
            demand.sum(axis=0),
            incoming,
            outgoing,
            np.bincount(edges[:, 1], weights=seconds, minlength=n) / np.maximum(incoming, 1),
            np.bincount(edges[:, 0], weights=seconds, minlength=n) / np.maximum(outgoing, 1),
            np.isin(np.arange(n), list(study.evaluator.access.mandatory)),
        ]
    ).astype(np.float32)
    return fixed, edges, 1 / (30 + seconds)


def network_features(study: Study, network: Network, fixed: np.ndarray) -> np.ndarray:
    evaluator = study.evaluator
    modes = np.zeros((evaluator.n, len(MODES)), dtype=np.float32)
    for line in network:
        modes[list(line.stations), MODES.index(line.mode)] += 1
    mask = evaluator.active_stations(network)
    protected = evaluator.access.protected
    sole = protected.T @ (protected @ mask == 1) * mask
    return np.column_stack([fixed, modes, sole]).astype(np.float32)


def edit_features(study: Study, old: Route, new: Route) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros((study.evaluator.n, len(EDIT_FEATURES)), dtype=np.float32)
    extra = additions(old, new)
    gone = additions(new, old)
    for axis, edges in enumerate((extra, gone)):
        for a, b in edges:
            out[a, axis] += 1
            out[b, axis] += 1
    focus = out[:, :2].any(axis=1)
    out[focus, 2 + MODES.index(old.mode)] = 1
    weights = study.evaluator.weights
    delta = (_cycle_seconds(new, weights) - _cycle_seconds(old, weights)) / 60
    source_support = min((study.samples.get(edge, 0) for edge in extra), default=0)
    demand = study.evaluator.demand.sum(axis=0) + study.evaluator.demand.sum(axis=1)
    local_shift = float(demand @ (out[:, 0] - out[:, 1]))
    return out, np.array([delta, source_support, local_shift], np.float32)


def _cycle_seconds(line: Route, weights: dict[tuple[int, int], float]) -> float:
    return sum(weights[edge] for path in line.paths for edge in pairwise(path))


def candidates(study: Study, parent: Network, rng: Random) -> list[tuple[Route, Route, Network]]:
    operators = study.operators
    options = []
    seen = set()
    for old in parent:
        for _, new in operators.terminal(old):
            child = operators.replace(parent, (old,), (new,))
            if child != parent and child not in seen:
                options.append((old, new, child))
                seen.add(child)
    return rng.sample(options, min(POOL_SIZE, len(options)))


def warm_start(study: Study, rng: Random) -> Network:
    evaluator = study.evaluator
    origin = study.operators.baseline
    # Independent short trajectories off the original network before labeling.
    for _ in range(20):
        candidate = mutated(origin, study.operators, rng, rng.randint(2, 5))
        if candidate != origin and not evaluator.evaluate(candidate).violation(evaluator, True):
            return candidate
    return origin


def label(
    study: Study,
    seed: int,
    parent: Network,
    options: list[tuple[Route, Route, Network]],
    fixed: np.ndarray,
) -> LabelledPool:
    evaluator = study.evaluator
    base = evaluator.evaluate(parent)
    features, scalars, timings, valid = [], [], [], []
    for old, new, current in options:
        row, context = edit_features(study, old, new)
        outcome = evaluator.evaluate(current)
        if abs(float(context[0]) - (outcome.cost - base.cost)) > 1e-4:
            raise ValueError("Cheap route cost change disagrees with exact network cost")
        ok = outcome.violation(evaluator, True) == 0
        features.append(row)
        scalars.append(context)
        timings.append(60 * (outcome.att - base.att) if np.isfinite(outcome.att) else np.nan)
        valid.append(ok)
    return LabelledPool(
        seed,
        digest(parent),
        [digest(child) for _, _, child in options],
        network_features(study, parent, fixed),
        np.stack(features),
        np.stack(scalars),
        np.array(timings, np.float32),
        np.array(valid, bool),
    )


def trajectory(study: Study, seed: int) -> tuple[list[LabelledPool], dict]:
    rng = Random(seed)
    fixed, _, _ = static_graph(study)
    evaluator = study.evaluator
    evaluator.evaluate.cache_clear()
    parent = warm_start(study, rng)
    pools = []
    visited = set()
    for _ in range(POOL_LIMIT):
        options = candidates(study, parent, rng)
        if len(options) < 2 or parent in visited:
            break
        visited.add(parent)
        pool = label(study, seed, parent, options, fixed)
        pools.append(pool)
        next_steps = [
            child
            for (_, _, child), ok in zip(options, pool.feasible, strict=True)
            if ok and child not in visited
        ]
        if not next_steps:
            break
        parent = rng.choice(next_steps)
    return pools, {
        "seed": seed,
        "pools": len(pools),
        "label_calls": sum(len(p.candidates) for p in pools),
        "exact_evaluations_with_warmup": evaluator.evaluate.cache_info().misses,
        "cache_hits": evaluator.evaluate.cache_info().hits,
    }


def split_pools(
    pools: list[LabelledPool],
) -> tuple[list[tuple[str, LabelledPool, np.ndarray]], dict]:
    current = set()
    accepted = []
    counts = Counter()
    # Keep the held-out splits intact when a state overlaps a later split.
    for split in ("test", "validation", "train"):
        owned = set()
        for pool in sorted(pools, key=lambda row: row.seed):
            if SPLITS[pool.seed] != split or pool.parent in current:
                continue
            indices = np.array(
                [i for i, candidate in enumerate(pool.candidates) if candidate not in current],
                dtype=int,
            )
            if len(indices) < 2:
                continue
            accepted.append((split, pool, indices))
            owned.add(pool.parent)
            owned.update(pool.candidates[i] for i in indices)
            counts[f"{split}_pools"] += 1
            counts[f"{split}_candidates"] += len(indices)
        current |= owned
    return accepted, dict(counts)
