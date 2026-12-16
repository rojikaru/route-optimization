import numpy as np
import pytest

from gtfs_optimization.access import incidence
from gtfs_optimization.evaluate import Evaluator
from gtfs_optimization.routes import Operators, Route
from gtfs_optimization.search import CONFIGURATIONS, hypervolume, optimize


def fixture():
    base = (Route("A", (0, 1), (1, 0)), Route("A", (1, 2, 3), (3, 2, 1)))
    weights = {(0, 1): 60, (1, 0): 60, (1, 2): 60, (2, 1): 60, (2, 3): 60, (3, 2): 60}
    distances = np.array([[0.0, 300.0, 900.0, 900.0], [900.0, 900.0, 100.0, 320.0]])
    access = incidence(distances, np.arange(4), np.array([1.0]))
    demand = np.ones((4, 4)) - np.eye(4)
    return Operators(base, weights, {"A": set(weights)}), Evaluator(
        base, weights, (), demand, access
    )


@pytest.mark.parametrize("arm", sorted(CONFIGURATIONS))
def test_search_budget_and_archive_are_repeatable(arm):
    operators, evaluator = fixture()
    first = optimize(arm, operators, evaluator, 100, 3)
    second = optimize(arm, operators, evaluator, 100, 3)
    assert first.evaluations == 100
    assert first.trace == second.trace
    assert first.archive == second.archive
    assert all(row.violation == 0 for row in first.archive)
    assert any(row.score.cost <= evaluator.baseline.cost for row in first.archive)


def test_matched_arms_hold_crossover_constant():
    family, protect, priority = CONFIGURATIONS["K2-general"]
    assert protect
    assert CONFIGURATIONS["K3"] == (family, False, priority)
    assert CONFIGURATIONS["K2"] == (family, True, "mandatory")
    assert hypervolume([(1.0, 1.0), (0.9, 1.05), (1.0, 1.04)]) == pytest.approx(0.015)


def test_rank_test_and_paired_gap():
    from gtfs_optimization.statistics import paired_gap, rank_comparison

    assert rank_comparison([1, 1], [1, 1]) == {"p_larger": 1.0, "a12": 0.5, "n": [2, 2]}
    assert rank_comparison([3, 4], [1, 2])["p_larger"] == pytest.approx(1 / 6)
    gap = paired_gap({1: 29.0, 2: 29.0}, {1: 28.0, 2: 28.0}, 30.0)
    assert gap["median_pct"] == pytest.approx(10 / 3)
    assert gap["bootstrap95_pct"] == pytest.approx([10 / 3, 10 / 3])
    with pytest.raises(ValueError, match="paired|matched"):
        paired_gap({1: 1.0}, {2: 1.0}, 1.0)
