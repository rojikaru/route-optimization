"""Run-level H1–H3 summaries. The budget and seeds are part of the result."""

from itertools import combinations
from math import comb

import numpy as np


def rank_comparison(treatment: list[float], control: list[float]) -> dict:
    """Exact one-sided rank-sum permutation test, with average ranks for ties."""
    m, n = len(treatment), len(control)
    if not m or not n or m + n > 20:
        raise ValueError("Expected 1–20 total runs with both arms represented")
    values = treatment + control
    ranks2 = [1 + sum(a < b for a in values) * 2 + sum(a == b for a in values) for b in values]
    observed = sum(ranks2[:m])
    extreme = sum(sum(group) >= observed for group in combinations(ranks2, m))
    u = observed / 2 - m * (m + 1) / 2
    return {"p_larger": extreme / comb(m + n, m), "a12": u / (m * n), "n": [m, n]}


def paired_gap(protected: dict[int, float], relaxed: dict[int, float], baseline: float) -> dict:
    if protected.keys() != relaxed.keys() or not protected:
        raise ValueError("H2 needs one matched pair per seed")
    seeds = sorted(protected)
    gap = np.array([100 * (protected[seed] - relaxed[seed]) / baseline for seed in seeds])
    rng = np.random.default_rng(20261216)
    medians = np.median(rng.choice(gap, size=(20_000, len(gap)), replace=True), axis=1)
    return {
        "seeds": seeds,
        "gap_pct": gap.tolist(),
        "median_pct": float(np.median(gap)),
        "bootstrap95_pct": np.quantile(medians, [0.025, 0.975]).tolist(),
        "upper_order_pct": float(np.sort(gap)[8]) if len(gap) == 10 else None,
    }


def summarize(runs: list[dict], baseline: float) -> dict:
    groups = {}
    for row in runs:
        groups.setdefault(row["configuration"], []).append(row)
    k2 = groups["K2"]
    improved = [baseline - row["best"]["metrics"]["att"] > 1e-9 for row in k2]
    paired = {
        arm: {r["seed"]: r["best"]["metrics"]["att"] for r in groups[arm]}
        for arm in ("K2-general", "K3")
    }
    return {
        "budget": k2[0]["budget"],
        "H1": {"improved": sum(improved), "n": len(improved)},
        "H2": paired_gap(paired["K2-general"], paired["K3"], baseline),
        "H3": rank_comparison(
            [row["trace"][-1]["hv"] for row in k2],
            [row["trace"][-1]["hv"] for row in groups["K1"]],
        ),
    }
