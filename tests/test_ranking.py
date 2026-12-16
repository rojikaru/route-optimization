import numpy as np
import pytest

from gtfs_optimization.ranking import evaluate_pool, summarize_pools


def test_ranking_ignores_infeasible_edits_and_computes_exact_regret():
    time = np.array([-20.0, 3.0, -2.0, -1.0])
    cost = np.array([-50.0, 2.0, 1.0, 4.0])
    feasible = np.array([False, True, True, True])
    row = evaluate_pool(time, cost, feasible, np.array([0, 1, 3, 2]), 0.5)
    assert row["first_feasible"] is False
    assert row["first_pareto"] is False
    assert row["top_k_regret_s"] == pytest.approx(2.5)
    best = evaluate_pool(time, cost, feasible, np.array([2, 0, 1, 3]), 0.5)
    assert best["first_pareto"] is True and best["top_k_regret_s"] == 0
    missing = evaluate_pool(time, cost, np.zeros(4, bool), np.arange(4), 0.5)
    counts = summarize_pools([row, best, missing])
    assert counts["with_feasible"] == 2 and counts["first_feasible_rate"] == 0.5


def test_gnn_split_removes_overlapping_parents_and_candidates():
    from gtfs_optimization.learning_data import LabelledPool, split_pools

    empty = np.zeros(1)

    def pool(seed, parent, candidates):
        return LabelledPool(seed, parent, candidates, empty, empty, empty, empty, empty)

    selected, _ = split_pools(
        [
            pool(701, "seen-in-test", ["train-A", "train-B"]),
            pool(702, "train-parent", ["test-A", "train-C", "train-D"]),
            pool(707, "valid", ["valid-A", "valid-B"]),
            pool(709, "seen-in-test", ["test-A", "test-B"]),
        ]
    )
    assert [(name, row.seed, indices.tolist()) for name, row, indices in selected] == [
        ("test", 709, [0, 1]),
        ("validation", 707, [0, 1]),
        ("train", 702, [1, 2]),
    ]
