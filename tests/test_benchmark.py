import numpy as np

from gtfs_optimization.benchmark_instances import BenchmarkInstance
from gtfs_optimization.benchmark_search import BenchmarkEvaluator, BenchmarkOperators, route
from gtfs_optimization.network import travel
from gtfs_optimization.routes import Operators


def instance():
    edges = {(0, 1): 60, (1, 2): 60, (2, 3): 60, (0, 2): 420}
    weights = edges | {(v, u): value for (u, v), value in edges.items()}
    return BenchmarkInstance("tiny", 2, 2, 4, weights, np.ones((4, 4)) - np.eye(4), None, {})


def test_stop_to_stop_solver_agrees_with_route_positions():
    case = instance()
    base = (route((0, 1, 2)), route((2, 3)))
    evaluator = BenchmarkEvaluator(case, base)
    tied = (route((0, 1, 2, 3)), route((0, 2)))
    disconnected = (route((0, 1)), route((2, 3)))
    for network in (base, tied, disconnected):
        times, boards = evaluator.paths(network)
        reference_times, reference_boards = travel(
            case.nodes, [p for r in network for p in r.paths], case.weights
        )
        np.testing.assert_array_equal(times, reference_times)
        np.testing.assert_array_equal(boards, reference_boards)
    assert evaluator.evaluate(disconnected).metrics["att"] is None


def test_benchmark_crossover_keeps_shared_rule_and_route_quota():
    case = instance()
    father = (route((0, 1, 2)), route((2, 3)))
    mother = (route((0, 1)), route((1, 2, 3)))
    operators = BenchmarkOperators(case, father)
    for priority in (frozenset((0, 1)), frozenset(range(case.nodes)), frozenset()):
        actual = operators.crossover(father, mother, priority)
        assert actual == Operators.crossover(father, mother, priority)
        assert len(actual) == case.routes and all(map(operators.legal, actual))
