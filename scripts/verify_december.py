"""Independently rescore frozen pilot winners and measure held-out day sensitivity."""

import argparse
import json
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

from review_indicators import terminal_indicators

from gtfs_optimization.cli import prepare, write_json
from gtfs_optimization.evaluate import Evaluator
from gtfs_optimization.feed import (
    TEST,
    _daily_observations,
    _daytime,
    _links,
    _read,
    _trips,
    read_feed,
    stations,
)
from gtfs_optimization.routes import Route
from gtfs_optimization.search import CONFIGURATIONS


def restore(entry):
    return Route(entry["mode"], tuple(entry["forward"]), tuple(entry["reverse"]))


def winners(runs):
    for arm in CONFIGURATIONS:
        group = (row for row in runs if row["configuration"] == arm)
        yield min(
            group, key=lambda row: (row["best"]["metrics"]["att"], row["best"]["cost"], row["seed"])
        )


def reconstruct(baseline, best):
    removed = {restore(row) for row in best["removed"]}
    if not removed <= set(baseline):
        raise ValueError("A saved route change does not match the baseline")
    return tuple(
        sorted([r for r in baseline if r not in removed] + [restore(row) for row in best["added"]])
    )


def weights_by_day(root, initial):
    gtfs = root / "data/gtfs"
    reference = gtfs / "2026-11-18"
    _, _, links, _ = read_feed(reference)
    scheduled = links.groupby(["u", "v"]).plan.median()
    index, _ = stations(_read(reference, "stops"))
    daily = dict(zip(TEST, _daily_observations(root / "rt-week", gtfs, TEST), strict=True))
    for day, frame in daily.items():
        path = gtfs / f"2026-11-{day:02}"
        edge = ["u", "v"]
        new = scheduled.copy()
        new.update(_daytime(_links(path, index, _trips(path))).groupby(edge).plan.median())
        stats = frame.groupby(edge)["observed"].agg(["median", "size"])
        new.update(stats.loc[stats["size"] >= 5, "median"])
        yield day, {**initial, **new.to_dict()}


def changed_edges(network, baseline):
    old = {r: set(pairwise(r.forward)) | set(pairwise(r.reverse)) for r in baseline}
    added = {
        r: set(pairwise(r.forward)) | set(pairwise(r.reverse)) for r in set(network) - set(baseline)
    }
    # Links already used by another route have observational support and stay marked as route additions.
    return set().union(*added.values()) - set().union(
        *(edges for r, edges in old.items() if r not in network)
    )


def verify(root, data):
    study = prepare(root)
    if study.manifest["inputs_sha256"] != data["inputs_sha256"]:
        raise ValueError("Raw input digests changed since the experiment")
    evaluator = study.evaluator
    baseline = study.operators.baseline
    frozen = []
    for winner in winners(data["search"]["runs"]):
        network = reconstruct(baseline, winner["best"])
        rescored = evaluator.evaluate(network)
        if abs(rescored.att - winner["best"]["metrics"]["att"]) > 1e-9:
            raise ValueError(f"ATT rescore differs for {winner['configuration']}")
        if abs(rescored.cost - winner["best"]["cost"]) > 1e-8:
            raise ValueError(f"Route cost rescore differs for {winner['configuration']}")
        edges = changed_edges(network, baseline)
        supports = [int(study.samples.get(edge, 0)) for edge in edges]
        frozen.append(
            (
                winner,
                network,
                {
                    "new_links": len(edges),
                    "under_5": sum(n < 5 for n in supports),
                    "under_20": sum(n < 20 for n in supports),
                },
            )
        )
    records = []
    for day, weights in weights_by_day(root, evaluator.weights):
        current = Evaluator(baseline, weights, evaluator.walks, evaluator.demand, evaluator.access)
        for row, network, support in frozen:
            checked = current.evaluate(network)
            records.append(
                {
                    "day": day,
                    "configuration": row["configuration"],
                    "seed": row["seed"],
                    "delta_cost": checked.cost - current.baseline.cost,
                    "support": support,
                    "baseline": asdict(current.baseline),
                    "scenario": asdict(checked),
                }
            )
    return records, terminal_indicators(root, data, study)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--root", type=Path, default=Path("tmp"))
    args = parser.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    records, indicators = verify(args.root, results)
    write_json(args.results.with_name("indicators.json"), indicators)
    write_json(args.results.with_name("verification.json"), records)
