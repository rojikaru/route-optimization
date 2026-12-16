"""Re-evaluate frozen December Lviv winners under Chapter 2 sensitivity settings."""

import argparse
import json
from hashlib import file_digest
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
from verify_december import reconstruct, winners

from gtfs_optimization.cli import inputs, write_json
from gtfs_optimization.demand import calibrate, zones
from gtfs_optimization.feed import TRAIN, _daily_observations, _daytime, estimate, read_feed
from gtfs_optimization.network import score, travel, walking
from gtfs_optimization.routes import Network, cost, from_patterns, served

CASES = ("original", "beta_half", "beta_double", "population_only", "transfer_10_min", "peak_16_19")


def gravity(area, beta: float, alpha_enabled: bool = True) -> np.ndarray:
    pop, objects, _, km, _ = area
    attractions = pop + objects * (pop.sum() / objects.sum()) if alpha_enabled else pop
    mass = pop[:, None] * attractions[None, :]
    mass = (mass + mass.T) / 2
    np.fill_diagonal(mass, 0)
    mass *= np.exp(-beta * km * (60 / 16.6))
    return mass / mass.sum()


def peak_times(root, links, default):
    window = (16, 19)
    reference = pd.Series(default)
    key = ["u", "v"]
    archived = pd.concat(_daily_observations(root / "rt-week", root / "data/gtfs", TRAIN, window))
    observations = archived.groupby(key)["observed"].agg(["median", "size"])
    reference.update(_daytime(links, window).groupby(key).plan.median())
    medians = observations.loc[observations["size"] >= 5, "median"]
    reference.update(medians)
    return reference.to_dict(), {"fit_segments": len(archived), "supported_edges": len(medians)}


def scenario_rows(networks, n, weights, walks, demand, penalty, case):
    base = networks[0][2]
    time, board = travel(n, chain.from_iterable(r.paths for r in base), weights, walks, penalty)
    baseline = score(time, board, demand, time)
    original_cost = cost(base, weights)
    out = []
    for name, seed, network in networks[1:]:
        times, boards = travel(
            n, chain.from_iterable(r.paths for r in network), weights, walks, penalty
        )
        result = score(times, boards, demand, time)
        scenario_cost = cost(network, weights)
        gain = result["gain_s"]
        out.append(
            {
                "case": case,
                "configuration": name,
                "seed": seed,
                "baseline_att_min": baseline["att"],
                "scenario_att_min": result["att"],
                "passenger_gain_s": gain,
                "change_route_minutes": scenario_cost - original_cost,
                "cost_cap_and_gain": bool(
                    gain is not None and gain > 1e-7 and scenario_cost <= original_cost + 1e-9
                ),
                "lost_pairs": result["lost_pairs"],
                "worse_off_pct": result["slower"],
            }
        )
    return out


def run(root: Path, result_path: Path):
    frozen = json.loads(result_path.read_text(encoding="utf-8"))
    if dict(inputs(root)) != frozen["inputs_sha256"]:
        raise ValueError("Input files differ from the frozen December run")
    feed = root / "data/gtfs"
    nodes, patterns, links, _ = read_feed(feed / "2026-11-18")
    baseline = from_patterns(patterns)
    weights, _, _ = estimate(root / "rt-week", links, feed)
    xy = nodes[["x", "y"]].to_numpy()
    walks = walking(xy)
    area, _ = zones(root / "data", xy, np.array(sorted(served(baseline)), dtype=int))
    times, boards = travel(len(nodes), patterns.values(), weights, walks)
    original, stats = calibrate(area, times, boards)
    assert abs(frozen["zones"]["beta"] - stats["beta"]) < 1e-9
    beta = stats["beta"]
    networks: list[tuple[str, int, Network]] = [("K0", 0, baseline)]
    for row in winners(frozen["search"]["runs"]):
        networks.append((row["configuration"], row["seed"], reconstruct(baseline, row["best"])))
    peak_weights, peak = peak_times(root, links, weights)
    grid = (
        (original, weights, 5),
        (gravity(area, beta / 2), weights, 5),
        (gravity(area, beta * 2), weights, 5),
        (gravity(area, beta, alpha_enabled=False), weights, 5),
        (original, weights, 10),
        (original, peak_weights, 5),
    )
    rows = []
    for name, (demand, edges, penalty) in zip(CASES, grid, strict=True):
        rows += scenario_rows(networks, len(nodes), edges, walks, demand, penalty, name)
    for row in (item for item in rows if item["case"] == "original"):
        ref = next(
            r
            for r in winners(frozen["search"]["runs"])
            if r["configuration"] == row["configuration"]
        )
        if abs(row["scenario_att_min"] - ref["best"]["metrics"]["att"]) > 1e-9:
            raise ValueError("Original sensitivity case failed to reproduce the outcome")
    with result_path.open("rb") as file:
        return {
            "frozen_results_sha256": file_digest(file, "sha256").hexdigest(),
            "rows": rows,
            "peak_training": peak,
            "beta": beta,
            "setting": "fixed winners; no new optimization",
        }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("tmp"))
    cli.add_argument("--results", type=Path, default=Path("out/december-research/results.json"))
    cli.add_argument("--out", type=Path, default=Path("out/lviv-sensitivity.json"))
    args = cli.parse_args()
    write_json(args.out, run(args.root, args.results))
