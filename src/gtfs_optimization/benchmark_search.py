"""Keep the benchmark topology and passenger model distinct from Lviv's GTFS case."""

from functools import lru_cache
from heapq import heappop, heappush
from itertools import pairwise
from random import Random

import numpy as np

from .access import incidence
from .benchmark_instances import BenchmarkInstance
from .evaluate import Evaluator
from .routes import Network, Operators, Path, Route, served

MODE = "B"
TRANSFER_SECONDS = 300
INVALID = float("inf")


def route(path: Path) -> Route:
    a, b = path, path[::-1]
    return Route(MODE, *sorted((a, b)))


def cover_access(nodes: int):
    # One finite access option per vertex enforces all-stop coverage.
    # The final dummy row keeps Evaluation's site normalizer defined;
    # it is satisfied whenever any vertex is served.
    point = np.full((nodes + 1, nodes), np.inf)
    np.fill_diagonal(point[:nodes], 0)
    point[-1] = 0
    return incidence(point, np.arange(nodes), np.ones(nodes))


class BenchmarkEvaluator(Evaluator):
    """Shortest paths on stop-to-stop rides, checked against the route-position graph."""

    def __init__(self, instance: BenchmarkInstance, baseline: Network):
        self.transit_weights = instance.weights
        self.radix = instance.nodes + 1
        self.solver_nodes = instance.nodes
        self.ride = lru_cache(maxsize=2048)(self._ride)
        super().__init__(
            baseline, instance.weights, (), instance.demand, cover_access(instance.nodes)
        )

    def _ride(self, path: Path):
        indices = np.ix_(path, path)
        position = np.r_[0, np.cumsum([self.transit_weights[e] for e in pairwise(path)])]
        time = np.abs(position[:, None] - position[None, :])
        return indices, (time + TRANSFER_SECONDS) * self.radix + 1

    def paths(self, network: Network):
        size = self.solver_nodes
        dist = np.full((size, size), INVALID)
        for line in network:
            where, rides = self.ride(line.forward)
            dist[where] = np.minimum(dist[where], rides)
        np.fill_diagonal(dist, 0)
        # All costs are integers within float64 exact range. Each ride adds
        # a boarding; use the low-order term to break equal-duration ties.
        scratch = np.empty_like(dist)
        for k in range(size):
            np.add(dist[:, k : k + 1], dist[k : k + 1, :], out=scratch)
            np.minimum(dist, scratch, out=dist)
        finite = np.isfinite(dist) & ~np.eye(size, dtype=bool)
        boards = np.zeros((size, size), dtype=int)
        boards[finite] = dist[finite] % self.radix
        dist[finite] = (dist[finite] // self.radix - TRANSFER_SECONDS) / 60
        return dist, boards


class BenchmarkOperators(Operators):
    def __init__(self, instance: BenchmarkInstance, baseline: Network):
        super().__init__(
            baseline,
            {edge: float(time) for edge, time in instance.weights.items()},
            {MODE: set(instance.weights)},
        )
        self.count_bounds = {MODE: (instance.routes, instance.routes)}
        self.minimum = instance.min_stops
        self.maximum = instance.max_stops

    def legal(self, route: Route) -> bool:
        path = route.forward
        return (
            route.mode == MODE
            and route.reverse == path[::-1]
            and self.minimum <= len(path) <= self.maximum
            and len(path) == len(set(path))
            and all(edge in self.allowed[MODE] for edge in pairwise(path))
        )

    def mutate(self, network: Network, rng: Random) -> Network:
        old = rng.choice(network)
        kind = rng.randrange(4)
        if kind < 2:
            name = ("extend", "trim")[kind]
            choices = [edit for move, edit in self.terminal(old) if move == name]
            new = route(rng.choice(choices).forward) if choices else old
        else:
            direction = rng.choice(old.paths)
            path = (
                self.relocate(MODE, direction, rng)
                if kind == 2
                else self.reroute(MODE, direction, rng)
            )
            new = route(path)
        return self.replace(network, (old,), (new,))

    @staticmethod
    def crossover(father: Network, mother: Network, priority: frozenset[int]) -> Network:
        """One-mode specialization of the shared route-coverage crossover."""
        masks = {r: sum(1 << v for v in r.stations & priority) for r in set(father) | set(mother)}
        pools = dict.fromkeys(father), dict.fromkeys(mother)
        child = []
        covered = 0
        for i in range(len(father)):
            preferred = pools[i % 2] or pools[(i + 1) % 2]
            choice = max(preferred, key=lambda r: (masks[r] & ~covered).bit_count())
            child.append(choice)
            covered |= masks[choice]
            for pool in pools:
                pool.pop(choice, None)
        return tuple(sorted(child))


def grow(adjacency: dict[int, list[int]], start: int, length: int, rng: Random) -> Path:
    path = (start,)
    while len(path) < length:
        options = [v for v in adjacency[path[-1]] if v not in path]
        if not options:
            break
        path += (rng.choice(options),)
    return path


def shortest_routes(instance: BenchmarkInstance, source: int, adjacency: dict[int, list[int]]):
    """One deterministic shortest path to every vertex, keeping legal lengths."""
    queue: list[tuple[int, Path]] = [(0, (source,))]
    visited: set[int] = set()
    while queue:
        time, path = heappop(queue)
        u = path[-1]
        if u in visited:
            continue
        visited.add(u)
        if source < u and instance.min_stops <= len(path) <= instance.max_stops:
            yield route(path)
        for v in adjacency[u]:
            if v not in visited:
                heappush(queue, (time + instance.weights[u, v], (*path, v)))


def path_pool(
    instance: BenchmarkInstance, rng: Random, shortest: bool = False
) -> tuple[Route, ...]:
    adjacency = Operators._successors({MODE: set(instance.weights)})[MODE]
    options = set()
    for start in range(instance.nodes):
        if shortest:
            options.update(shortest_routes(instance, start, adjacency))
        for _ in range(60):
            path = grow(adjacency, start, rng.randint(instance.min_stops, instance.max_stops), rng)
            if len(path) >= instance.min_stops:
                options.add(route(path))
    return tuple(sorted(options))


def cover_routes(
    pool: tuple[Route, ...],
    size: int,
    count: int,
    rng: Random,
    quality: list[float] | None = None,
) -> Network:
    # Connected greedy cover with random ties. Masks make the repeated
    # coverage check cheap on the larger instances.
    masks = [sum(1 << v for v in r.forward) for r in pool]
    all_stops = (1 << size) - 1
    for _ in range(20):
        chosen: set[int] = set()
        active = 0
        for _ in range(count):
            choices = [
                i
                for i, mask in enumerate(masks)
                if i not in chosen and (not active or active & mask)
            ]
            if not choices:
                break
            choice = _choose_route(choices, masks, active, all_stops, rng, quality)
            chosen.add(choice)
            active |= masks[choice]
        if len(chosen) == count and active == all_stops:
            return tuple(sorted(pool[i] for i in chosen))
    raise ValueError(f"Cannot build a connected cover with {count} simple routes")


def _choose_route(
    choices: list[int],
    masks: list[int],
    active: int,
    goal: int,
    rng: Random,
    quality: list[float] | None,
) -> int:
    if active != goal:
        gain = [((masks[i] & ~active).bit_count(), i) for i in choices]
        best = max(points for points, _ in gain)
        choices = [i for points, i in gain if points == best]
    if quality:
        ordered = sorted(choices, key=quality.__getitem__, reverse=True)
        choices = ordered[: max(1, min(12, len(ordered) // 5))]
    return rng.choice(choices)


def make_benchmark(
    instance: BenchmarkInstance,
    seed: int,
    initializer: str = "quality",
) -> tuple[BenchmarkOperators, BenchmarkEvaluator]:
    rng = Random(seed)
    enhanced = initializer == "quality"
    pool = path_pool(instance, rng, shortest=enhanced)
    quality = (
        [
            float(instance.demand[np.ix_(r.forward, r.forward)].sum())
            / sum(instance.weights[edge] for edge in pairwise(r.forward))
            for r in pool
        ]
        if enhanced
        else None
    )
    baseline = cover_routes(pool, instance.nodes, instance.routes, rng, quality)
    operators = BenchmarkOperators(instance, baseline)
    evaluator = BenchmarkEvaluator(instance, baseline)
    if not all(map(operators.legal, baseline)) or served(baseline) != set(range(instance.nodes)):
        raise ValueError("Invalid initial network")
    if evaluator.reference_pairs != instance.nodes * (instance.nodes - 1):
        raise ValueError("Disconnected benchmark initializer")
    return operators, evaluator
