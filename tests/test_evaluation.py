import numpy as np
import pytest

from gtfs_optimization.access import incidence
from gtfs_optimization.network import score, travel


def test_access_uses_baseline_exception_and_redundant_sets():
    distances = np.array([[100.0, 200.0, 500.0], [750.0, 510.0, 530.0], [250.0, 290.0, 600.0]])
    access = incidence(distances, np.array([0, 1, 2]), np.array([10.0, 1.0]))
    assert access.mandatory == {1}
    assert access.failures(np.array([0, 1, 0])) == (0, 0, 0.0)
    assert access.failures(np.array([0, 0, 1])) == (2, 1, 11.0)
    assert access.coverage(np.array([1, 0, 0])) == pytest.approx(1000 / 11)


def test_trip_optima_charge_only_transfers():
    paths = ((0, 1), (1, 2), (0, 3, 2))
    weights = {(0, 1): 60, (1, 2): 60, (0, 3): 180, (3, 2): 240}
    times, boards = travel(4, paths, weights)
    assert times[0, 1] == 1.0
    assert times[0, 2] == 7.0
    assert boards[0, 2] == 1  # equal-duration direct route wins
    assert np.isinf(times[2, 0])
    fast, transfers = travel(4, paths, weights, penalty=3)
    assert fast[0, 2] == 5.0
    assert transfers[0, 2] == 2


def test_walking_before_first_boarding_and_all_demand_denominator():
    walks = ((0, 1, 60),)
    times, boards = travel(3, ((1, 2),), {(1, 2): 60}, walks)
    assert times[0, 1] == 1.0
    assert boards[0, 1] == 0
    assert times[0, 2] == 2.0
    demand = np.ones((3, 3)) - np.eye(3)
    result = score(times, boards, demand, times)
    assert sum(result["shares"]) + result["unserved"] == pytest.approx(100.0)
    assert result["unserved"] == 50.0
    assert result["walk_only"] == pytest.approx(100 / 6)
    bad, bad_boards = travel(3, (), {}, walks)
    invalid = score(bad, bad_boards, demand, times)
    assert invalid["lost_pairs"] == 2
    assert invalid["att"] is None
