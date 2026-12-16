"""Cross-check the two-layer graph without walking on a published Mandl route set."""

from itertools import pairwise

import numpy as np
import pandas as pd

from .network import duration, travel


def mandl(folder):
    links = pd.read_csv(folder / "mandl1_links.txt")
    pairs = pd.read_csv(folder / "mandl1_demand.txt")
    source = (folder / "literature_solutions_for_mandl1_20181025.txt").read_text(encoding="latin1")
    title, count, *rows = source.splitlines()
    lines = [tuple(int(i) - 1 for i in row.split("-")) for row in rows[: int(count)]]
    paths = lines + [line[::-1] for line in lines]
    weights = {(a - 1, b - 1): 60 * t for a, b, t in links.itertuples(index=False, name=None)}
    n = len(pd.read_csv(folder / "mandl1_nodes.txt"))
    demand = np.zeros((n, n))
    for a, b, amount in pairs.itertuples(index=False, name=None):
        demand[a - 1, b - 1] = amount
    minutes, _ = travel(n, paths, weights)
    # Independent representation: ride from i to any downstream j for a
    # single boarding. Floyd-Warshall; subtract the first boarding penalty.
    direct = np.full((n, n), np.inf)
    for path in paths:
        for i, origin in enumerate(path):
            total = 5
            for u, v in pairwise(path[i:]):
                total += weights[u, v] / 60
                direct[origin, v] = min(direct[origin, v], total)
    for k in range(n):
        direct = np.minimum(direct, direct[:, [k]] + direct[[k], :])
    direct -= 5
    np.fill_diagonal(direct, 0)
    if not np.isfinite(minutes).all() or not np.array_equal(direct, minutes):
        raise ValueError("Inconsistent Mandl shortest paths")
    return {
        "source": title,
        "pairs": n * (n - 1),
        "att": float(np.average(minutes, weights=demand)),
        "demand": int(demand.sum()),
        "route_minutes_one_way": sum(duration(line, weights) for line in lines),
        "max_difference": float(abs(direct - minutes).max()),
    }
