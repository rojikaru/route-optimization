"""Immutable directional routes and shared search operators (Chapter 2)."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, floor
from random import Random

from .feed import mode
from .network import duration

Path = tuple[int, ...]


@dataclass(frozen=True, slots=True, order=True)
class Route:
    mode: str
    forward: Path
    reverse: Path

    @property
    def paths(self) -> tuple[Path, Path]:
        return self.forward, self.reverse

    @property
    def stations(self) -> set[int]:
        return set(self.forward) | set(self.reverse)


Network = tuple[Route, ...]


def from_patterns(patterns: dict[str, Path]) -> Network:
    names = sorted(key.rsplit("/", 1)[0] for key in patterns if key.endswith("/0"))
    if len(names) * 2 != len(patterns):
        raise ValueError("Expected exactly two directional patterns per route")
    return tuple(
        sorted(Route(mode(name), patterns[f"{name}/0"], patterns[f"{name}/1"]) for name in names)
    )


def served(network: Network) -> frozenset[int]:
    return frozenset(v for route in network for path in route.paths for v in path)


def cost(network: Network, weights: dict[tuple[int, int], float]) -> float:
    return sum(duration(path, weights) for route in network for path in route.paths)


class Operators:
    """Share the feasible topology and the move library across all arms."""

    def __init__(
        self,
        baseline: Network,
        weights: dict[tuple[int, int], float],
        allowed: dict[str, set[tuple[int, int]]],
    ):
        self.weights = weights
        self.baseline = baseline
        self.allowed = allowed
        self.successors = self._successors(allowed)
        counts = Counter(route.mode for route in baseline)
        self.count_bounds = {key: (floor(0.8 * n), ceil(1.2 * n)) for key, n in counts.items()}
        times = defaultdict(list)
        for route in baseline:
            times[route.mode].extend(duration(path, weights) for path in route.paths)
        self.time_bounds = {key: (min(t), max(t)) for key, t in times.items()}

    @staticmethod
    def _successors(allowed):
        adjacency = {}
        for key, edges in allowed.items():
            outgoing = defaultdict(list)
            for u, v in sorted(edges):
                outgoing[u].append(v)
            adjacency[key] = dict(outgoing)
        return adjacency

    def legal(self, route: Route) -> bool:
        low, high = self.time_bounds[route.mode]
        edges = self.allowed[route.mode]
        return all(
            len(path) > 1
            and len(path) == len(set(path))
            and all(edge in edges for edge in pairwise(path))
            and low - 1e-8 <= duration(path, self.weights) <= high + 1e-8
            for path in route.paths
        )

    def reverse(self, path: Path, key: str) -> Path:
        result = (path[-1],)
        for u, v in pairwise(path[::-1]):
            arc = (u, v)
            segment = (u, v) if arc in self.allowed[key] else self.shortest(key, u, v)
            if not segment:
                return ()
            result += segment[1:]
        return result

    def shortest(
        self,
        key: str,
        start: int,
        stop: int,
        omit: frozenset[tuple[int, int]] = frozenset(),
    ) -> Path:
        from heapq import heappop, heappush

        queue: list[tuple[float, Path]] = [(0.0, (start,))]
        visited: set[int] = set()
        while queue:
            value, path = heappop(queue)
            u = path[-1]
            if u == stop:
                return path
            if u in visited:
                continue
            visited.add(u)
            for v in self.successors[key].get(u, ()):
                if v not in visited and (u, v) not in omit:
                    heappush(queue, (value + self.weights[u, v], (*path, v)))
        return ()

    def terminal(self, route: Route):
        """Deterministic paired one-stop edits. Preserve the observed interior."""
        if min(map(len, route.paths)) < 2:
            return
        for left in (False, True):
            a, b = route.paths if not left else route.paths[::-1]
            if a[-1] != b[0]:
                continue
            possible = [("trim", a[:-1], b[1:])] if a[-2] == b[1] else []
            for end in self.successors[route.mode].get(a[-1], ()):
                if (end, b[0]) in self.allowed[route.mode]:
                    possible.append(("extend", (*a, end), (end, *b)))
            for name, fwd, rev in possible:
                candidate = Route(route.mode, fwd, rev) if not left else Route(route.mode, rev, fwd)
                if self.legal(candidate):
                    yield name, candidate

    def relocate(self, key: str, path: Path, rng: Random) -> Path:
        end = path[-1]
        targets = {end}
        for _ in range(3):
            targets |= {v for u in targets for v in self.successors[key].get(u, ())}
        targets -= set(path)
        if not targets:
            return ()
        pivot = max(0, len(path) - rng.randint(2, min(len(path), 4)))
        tail = self.shortest(key, path[pivot], rng.choice(sorted(targets)))
        return path[:pivot] + tail if tail else ()

    def reroute(self, key: str, path: Path, rng: Random) -> Path:
        a, b = sorted(rng.sample(range(len(path)), 2))
        omit = frozenset(pairwise(path[a : b + 1]))
        segment = self.shortest(key, path[a], path[b], omit)
        return path[:a] + segment + path[b + 1 :] if segment else ()

    def merge(self, key: str, first: Path, second: Path) -> Path:
        if first[-1] == second[0]:
            return first + second[1:]
        if (first[-1], second[0]) in self.allowed[key]:
            return first + second
        return ()

    def path_edit(self, kind, network, selected, rng):
        key, path = selected.mode, selected.forward
        removed = (selected,)
        if kind == 2:
            paths = (self.relocate(key, path, rng),)
        elif kind == 3:
            peers = [r for r in network if r != selected and r.mode == key]
            if not peers:
                return removed, ()
            other = rng.choice(peers)
            removed = selected, other
            paths = (self.merge(key, path, other.forward),)
        elif kind == 4 and len(path) < 3:
            return removed, ()
        elif kind == 4:
            split = rng.randrange(1, len(path) - 1)
            paths = (path[: split + 1], path[split:])
        else:
            paths = (self.reroute(key, path, rng),)
        added = tuple(Route(key, p, self.reverse(p, key)) for p in paths if len(p) > 1)
        return removed, added if len(added) == len(paths) else ()

    def mutate(self, network: Network, rng: Random) -> Network:
        selected = rng.choice(network)
        kind = rng.randrange(6)
        if kind < 2:
            name = ("extend", "trim")[kind]
            options = [r for move, r in self.terminal(selected) if move == name]
            removed, added = (selected,), (rng.choice(options),) if options else ()
        else:
            removed, added = self.path_edit(kind, network, selected, rng)
        return self.replace(network, removed, added)

    def replace(self, network: Network, removed: Network, added: Network) -> Network:
        if not added or not all(map(self.legal, added)):
            return network
        candidate = tuple(sorted([r for r in network if r not in removed] + list(added)))
        low, high = self.count_bounds[removed[0].mode]
        count = sum(r.mode == removed[0].mode for r in candidate)
        return (
            candidate if low <= count <= high and len(set(candidate)) == len(candidate) else network
        )

    @staticmethod
    def crossover(father: Network, mother: Network, priority: frozenset[int]) -> Network:
        """Alternate parents and maximize new priority stations within each mode quota."""
        child: list[Route] = []
        covered: set[int] = set()
        for key, count in sorted(Counter(r.mode for r in father).items()):
            for step in range(count):
                pools = (father, mother) if step % 2 == 0 else (mother, father)
                choices = [r for r in pools[0] if r.mode == key and r not in child]
                if not choices:
                    choices = [r for r in pools[1] if r.mode == key and r not in child]
                chosen = max(choices, key=lambda r: len((r.stations & priority) - covered))
                child.append(chosen)
                covered |= chosen.stations
        return tuple(sorted(child))
