"""Pool-level ranking metrics with exact feasibility and utility labels."""

import numpy as np


def evaluate_pool(
    delta_att: np.ndarray,
    delta_cost: np.ndarray,
    feasible: np.ndarray,
    ranks: np.ndarray,
    cost_weight: float,
    top_k: int = 3,
) -> dict:
    positive = np.flatnonzero(feasible)
    if not len(positive):
        return {"has_feasible": False}
    utility = delta_att + cost_weight * delta_cost
    first = int(ranks[0])
    picked = ranks[:top_k]
    valid_picks = picked[feasible[picked]]
    best = float(min(utility[positive]))
    dominated = (delta_att[positive] <= delta_att[first]) & (
        delta_cost[positive] <= delta_cost[first]
    )
    strict = (delta_att[positive] < delta_att[first]) | (delta_cost[positive] < delta_cost[first])
    return {
        "has_feasible": True,
        "first_feasible": bool(feasible[first]),
        "first_pareto": bool(feasible[first] and not np.any(dominated & strict)),
        "top_k_feasible": bool(len(valid_picks)),
        "top_k_regret_s": max(0.0, float(min(utility[valid_picks])) - best)
        if len(valid_picks)
        else None,
        "oracle_utility_s": best,
    }


def summarize_pools(rows: list[dict]) -> dict:
    valid = [r for r in rows if r["has_feasible"]]
    regrets = [r["top_k_regret_s"] for r in valid if r["top_k_feasible"]]
    return {
        "pools": len(rows),
        "with_feasible": len(valid),
        "first_feasible_rate": float(np.mean([r["first_feasible"] for r in valid]))
        if valid
        else None,
        "first_pareto_rate": float(np.mean([r["first_pareto"] for r in valid])) if valid else None,
        "top3_feasible_rate": float(np.mean([r["top_k_feasible"] for r in valid]))
        if valid
        else None,
        "top3_regret_mean_s": float(np.mean(regrets)) if regrets else None,
    }
