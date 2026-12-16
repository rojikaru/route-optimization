"""Read the public author supplement as data and certify compatible scoring."""

from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark_instances import BenchmarkInstance, input_hash
from .benchmark_search import BenchmarkEvaluator, BenchmarkOperators, route
from .network import travel
from .routes import Network


def check_scores(
    instance: BenchmarkInstance, network: Network, evaluator: BenchmarkEvaluator
) -> dict:
    expected_time, expected_boardings = travel(
        instance.nodes,
        [p for r in network for p in r.paths],
        instance.weights,
    )
    actual_time, actual_boardings = evaluator.paths(network)
    if not np.array_equal(expected_time, actual_time):
        raise ValueError(f"Shortest path evaluator disagreement on {instance.name}")
    if not np.array_equal(expected_boardings, actual_boardings):
        raise ValueError(f"Transfer count evaluator disagreement on {instance.name}")
    result = evaluator.evaluate(network)
    return {
        "att_min": result.att,
        "one_way_cost_min": result.cost / 2,
        "transfer_shares_pct": result.metrics["shares"],
        "unserved_pct": result.metrics["unserved"],
        "verified_ordered_pairs": evaluator.reference_pairs,
    }


def _matrices(instance: BenchmarkInstance, times: Path, demand: Path) -> None:
    local = np.full((instance.nodes, instance.nodes), np.inf)
    np.fill_diagonal(local, 0)
    for (a, b), seconds in instance.weights.items():
        local[a, b] = seconds / 60
    if not np.array_equal(local, np.loadtxt(times)):
        raise ValueError(f"Different link times in the author supplement for {instance.name}")
    if not np.array_equal(instance.demand, np.loadtxt(demand)):
        raise ValueError(f"Different demand matrix in the author supplement for {instance.name}")


def read_wens(root: Path, instance: BenchmarkInstance) -> dict:
    stem = instance.name.capitalize()
    times = root / "MumfordNetworks" / f"{stem}TravelTimes.txt"
    demand = root / "MumfordNetworks" / f"{stem}Demand.txt"
    routes = root / "Results" / f"{stem}finalnetworks.csv"
    _matrices(instance, times, demand)
    values = pd.read_csv(routes, index_col=0).to_numpy(dtype=int)
    paths = values.reshape(-1, instance.routes, instance.max_stops)[0]
    network = tuple(sorted(route(tuple(map(int, p))) for p in paths))
    operators = BenchmarkOperators(instance, network)
    if not all(map(operators.legal, network)) or len(set(network)) != instance.routes:
        raise ValueError(f"Author supplement route constraints disagree for {instance.name}")
    evaluator = BenchmarkEvaluator(instance, network)
    if evaluator.reference_pairs != instance.nodes * (instance.nodes - 1):
        raise ValueError(f"Disconnected reference network for {instance.name}")
    return {
        "paper_best_att_min": instance.reference_att,
        "supplement_standard_network": check_scores(instance, network, evaluator),
        "source_hashes": {str(p.relative_to(root)): input_hash(p) for p in (times, demand, routes)},
        "zero_based_routes": [r.forward for r in network],
    }
