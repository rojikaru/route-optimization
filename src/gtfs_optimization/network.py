"""Two-layer passenger graph and deterministic, coverage-preserving reroutes."""

from itertools import pairwise

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist


def walking(xy):
    distances = cdist(xy, xy)
    a, b = np.where((distances <= 400) & ~np.eye(len(xy), dtype=bool))
    return [(i, j, distances[i, j] * 1.49 / 1.2) for i, j in zip(a, b, strict=True)]


def travel(n, paths, weights, walks=(), penalty=5):
    """Times in minutes, directed movement and walking weights in seconds.

    A boarding adds one low-order unit, so ties at millisecond precision
    favor fewer boardings. A simple path visits at most V vertices.
    """
    paths = tuple(paths)
    size = 2 * n + sum(map(len, paths))
    radix = size + 1
    edges = []

    def edge(i, j, seconds, boarding=0):
        edges.append((i, j, round(seconds * 1000) * radix + boarding))

    for i, j, seconds in walks:
        edge(i, j, seconds)
        edge(i + n, j + n, seconds)
    k = 2 * n
    for path in paths:
        for idx, i in enumerate(path):
            edge(i, k, 0, 1)
            edge(i + n, k, penalty * 60, 1)
            edge(k, i + n, 0)
            if idx:
                edge(k - 1, k, weights[path[idx - 1], i])
            k += 1
    graph = csr_matrix((size, size), dtype=float)
    if edges:
        rows, cols, values = zip(*edges, strict=True)
        graph = csr_matrix((values, (rows, cols)), shape=(size, size), dtype=float)
    result = dijkstra(graph, directed=True, indices=np.arange(n))
    best = np.minimum(result[:, :n], result[:, n : 2 * n])
    finite = np.isfinite(best)
    counts = np.zeros((n, n), dtype=int)
    counts[finite] = best[finite] % radix
    best[finite] = (best[finite] // radix) / 60000
    return best, counts


def duration(path, weights):
    return sum(weights[e] for e in pairwise(path)) / 60


def score(minutes, boardings, demand, base):
    reachable = np.isfinite(base) & ~np.eye(len(base), dtype=bool)
    served = np.isfinite(minutes) & ~np.eye(len(base), dtype=bool)
    lost = reachable & ~served
    comparable = reachable & served
    difference = minutes[comparable] - base[comparable]
    weights = demand[comparable]
    transfers = np.minimum(3, np.maximum(0, boardings[served] - 1))
    total = demand.sum()
    original = demand[reachable].sum()
    # An infeasible network has no comparable ATT under equation 2.21.
    att = float(weights @ minutes[comparable] / original) if not lost.any() else None
    return {
        "att": att,
        "gain_s": float(-60 * (weights @ difference) / original) if att is not None else None,
        "faster": float(100 * weights[difference < -1e-9].sum() / original),
        "slower": float(100 * weights[difference > 1e-9].sum() / original),
        "shares": (
            100 * np.bincount(transfers, weights=demand[served], minlength=4) / total
        ).tolist(),
        "walk_only": float(100 * demand[served & (boardings == 0)].sum() / total),
        "unserved": float(100 * demand[~np.isfinite(minutes)].sum() / total),
        "reachable": int(served.sum()),
        "lost_pairs": int(lost.sum()),
    }
