"""Exact network scoring. The baseline pair set and demand never change."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import numpy as np

from .access import Access
from .network import score, travel
from .routes import Network, cost, served


@dataclass(frozen=True)
class Evaluation:
    cost: float
    metrics: dict
    cells_lost: int
    sites_lost: int
    people_lost: float
    coverage: float

    @property
    def att(self) -> float:
        value = self.metrics["att"]
        return float(value) if value is not None else float("inf")

    def violation(self, evaluator: "Evaluator", protect: bool) -> float:
        pairs = self.metrics["lost_pairs"] / evaluator.reference_pairs
        if protect:
            cells = self.cells_lost / evaluator.access.cell_count
            sites = self.sites_lost / (
                evaluator.access.protected.shape[0] - evaluator.access.cell_count
            )
            return pairs + cells + sites
        return pairs


class Evaluator:
    def __init__(self, baseline: Network, weights, walks, demand: np.ndarray, access: Access):
        self.weights, self.walks, self.demand, self.access = weights, walks, demand, access
        self.n = len(demand)
        self.reference, _ = self.paths(baseline)
        self.reference_pairs = int(np.isfinite(self.reference).sum()) - self.n
        self.evaluate = lru_cache(maxsize=4096)(self._evaluate)
        self.baseline = self.evaluate(baseline)
        if self.baseline.violation(self, True):
            raise ValueError("K0 must satisfy its own walking and connectivity constraints")

    def paths(self, network: Network):
        return travel(self.n, [p for r in network for p in r.paths], self.weights, self.walks)

    def active_stations(self, network: Network) -> np.ndarray:
        active = np.zeros(self.n, dtype=np.int32)
        active[list(served(network))] = 1
        return active

    def _evaluate(self, network: Network) -> Evaluation:
        times, boardings = self.paths(network)
        active = self.active_stations(network)
        cells, sites, people = self.access.failures(active)
        return Evaluation(
            cost(network, self.weights),
            score(times, boardings, self.demand, self.reference),
            cells,
            sites,
            people,
            self.access.coverage(active),
        )


def additions(old, new):
    """Edges newly used by this route, even when used by other routes in K0."""
    before = {edge for path in old.paths for edge in pairwise(path)}
    return {edge for path in new.paths for edge in pairwise(path)} - before
