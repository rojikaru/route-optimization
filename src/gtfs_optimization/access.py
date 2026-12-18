"""Pointwise walking protection from Chapter 2, equations 2.5 and 2.13–2.14."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

HEALTH = {
    "amenity=hospital",
    "amenity=clinic",
    "amenity=doctors",
    "healthcare=hospital",
    "healthcare=centre",
    "healthcare=doctor",
    "healthcare=rehabilitation",
    "healthcare=birthing_centre",
}
SOCIAL = {
    "amenity=social_facility",
    "amenity=social_centre",
    "amenity=townhall",
    "amenity=community_centre",
}


@dataclass(frozen=True)
class Access:
    protected: csr_matrix
    within_limit: csr_matrix
    population: np.ndarray
    cell_count: int
    coverage_population: np.ndarray

    @property
    def mandatory(self) -> frozenset[int]:
        single = np.diff(self.protected.indptr) == 1
        return frozenset(self.protected.indices[self.protected.indptr[:-1][single]].tolist())

    def failures(self, served: np.ndarray) -> tuple[int, int, float]:
        lost = np.asarray(self.protected @ served) == 0
        cells = lost[: self.cell_count]
        return (
            int(cells.sum()),
            int(lost[self.cell_count :].sum()),
            float(self.population[cells].sum()),
        )

    def coverage(self, served: np.ndarray) -> float:
        reached = np.asarray(self.within_limit @ served) > 0
        return float(100 * self.coverage_population[reached].sum() / self.coverage_population.sum())


def incidence(
    distances: np.ndarray,
    baseline: np.ndarray,
    population: np.ndarray,
) -> Access:
    """Distance rows are all positive-population cells followed by social facilities."""
    n = len(population)
    threshold = np.r_[np.full(n, 400), np.full(len(distances) - n, 300)]
    tolerance = 1e-7  # retain equal-distance alternatives
    nearest = distances[:, baseline].min(axis=1)
    if not np.isfinite(nearest).all():
        raise ValueError("Walking protection requires a finite baseline path")
    cap = np.maximum(nearest, threshold)
    qualifying = np.r_[population >= 1, np.ones(len(distances) - n, bool)]
    protected = distances[qualifying] <= cap[qualifying, None] + tolerance
    return Access(
        csr_matrix(protected, dtype=np.int32),
        csr_matrix(distances[:n] <= threshold[:n, None] + tolerance, dtype=np.int32),
        population[population >= 1],
        int((population >= 1).sum()),
        population,
    )
