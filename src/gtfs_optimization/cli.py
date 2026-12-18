"""Run the December experiment and save aggregate results for the notebook."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from .benchmark import mandl
from .demand import calibrate, zones
from .evaluate import Evaluator, additions
from .feed import TEST, TRAIN, estimate, read_feed
from .network import duration, travel, walking
from .routes import Network, Operators, from_patterns, served
from .search import CONFIGURATIONS, optimize


@dataclass
class Study:
    operators: Operators
    evaluator: Evaluator
    samples: dict
    patterns: dict
    stations: pd.DataFrame
    manifest: dict


_STUDY: Study | None = None


def write_json(path, result):
    temp = path.with_suffix(".part")
    temp.write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
    )
    temp.replace(path)


def inputs(root):
    files = [
        *(root / "data/gtfs").glob("2026-11-*/routes.txt"),
        *(root / "data/gtfs").glob("2026-11-*/trips.txt"),
        *(root / "data/gtfs").glob("2026-11-*/stop_times.txt"),
        *(root / "data/gtfs/2026-11-18").glob("*.txt"),
        *(root / "rt-week" / f"positions_2026-11-{day:02}.parquet" for day in TRAIN + TEST),
        *(root / "data/osm" / name for name in ("boundaries.geojson", "pois.parquet", "walk.osm")),
        root / "data/worldpop/ukr_pop_2026_CN_100m_R2025A_v1.tif",
        *(root / "data/benchmarks/Mandl/Mandl1").glob("*.txt"),
    ]
    selected_days = {f"2026-11-{day:02}" for day in TRAIN + TEST}
    for path in sorted(set(files)):
        if "gtfs" in path.parts and path.parent.name not in selected_days:
            continue
        with path.open("rb") as file:
            yield str(path.relative_to(root)), hashlib.file_digest(file, "sha256").hexdigest()


def prepare(root: Path) -> Study:
    data = root / "data"
    check = mandl(data / "benchmarks/Mandl/Mandl1")
    if round(check["att"], 2) != 10.79 or check["route_minutes_one_way"] != 146:
        raise ValueError(f"Mandl reference failed: {check}")
    nodes, patterns, links, trips = read_feed(data / "gtfs/2026-11-18")
    baseline = from_patterns(patterns)
    weights, samples, validation = estimate(root / "rt-week", links, data / "gtfs")
    print(
        f"Mandl {check['att']:.5f} min. GTFS-RT test {validation['metrics'][0]['n']} segments.",
        flush=True,
    )
    allowed = {
        mode: set(zip(group.u, group.v, strict=True)) for mode, group in links.groupby("mode")
    }
    allowed["А"] |= allowed["Тр"]
    xy = nodes[["x", "y"]].to_numpy()
    walks = walking(xy)
    active = np.array(sorted(served(baseline)), dtype=int)
    area, access = zones(data, xy, active)
    minutes, boardings = travel(len(nodes), patterns.values(), weights, walks)
    demand, area_stats = calibrate(area, minutes, boardings)
    evaluator = Evaluator(baseline, weights, walks, demand, access)
    if not np.array_equal(evaluator.reference, minutes):
        raise ValueError("Changing representation changed the K0 shortest paths")
    schedule = links.groupby(["u", "v"]).plan.median().to_dict()
    manifest = {
        "validation": validation,
        "mandl": check,
        "zones": area_stats,
        "stations": nodes.reset_index().to_dict("records"),
        "patterns": patterns,
        "trips": trips,
        "served": len(active),
        "edges": len(weights),
        "edge_seconds": [[u, v, value] for (u, v), value in sorted(weights.items())],
        "scheduled_cost": sum(duration(path, schedule) for path in patterns.values()),
        "baseline": asdict(evaluator.baseline),
        "inputs_sha256": dict(inputs(root)),
    }
    print(
        f"K0 ATT {evaluator.baseline.att:.3f} min. C {evaluator.baseline.cost:.1f} min. Access {area_stats}",
        flush=True,
    )
    return Study(
        Operators(baseline, weights, allowed), evaluator, samples, patterns, nodes, manifest
    )


def route_changes(baseline: Network, variant: Network):
    return {
        "removed": [asdict(r) for r in sorted(set(baseline) - set(variant))],
        "added": [asdict(r) for r in sorted(set(variant) - set(baseline))],
    }


def terminal_moves(study):
    for route in study.operators.baseline:
        for name, edit in study.operators.terminal(route):
            edges = additions(route, edit)
            support = min((study.samples.get(edge, 0) for edge in edges), default=None)
            yield name, route, edit, support


def bounded(study, limit, min_samples):
    eligible, weak = [], []
    for label, route, edit, support in terminal_moves(study):
        if support is not None and support < min_samples:
            weak.append(
                {"move": label, "route": asdict(route), "edit": asdict(edit), "support": support}
            )
        else:
            eligible.append((label, route, edit, support))
    # Even coverage across the deterministic route list when the limit binds.
    indices = np.linspace(0, len(eligible), min(limit, len(eligible)), endpoint=False, dtype=int)
    options = []
    started = monotonic()
    for index in indices:
        label, route, edit, support = eligible[index]
        network = study.operators.replace(study.operators.baseline, (route,), (edit,))
        if network == study.operators.baseline:
            continue
        result = study.evaluator.evaluate(network)
        options.append(
            {
                "move": label,
                "route": asdict(route),
                "edit": asdict(edit),
                "support": support,
                **asdict(result),
                "protected_feasible": result.violation(study.evaluator, True) == 0.0,
                "relaxed_feasible": result.violation(study.evaluator, False) == 0.0,
            }
        )
    return {
        "eligible": len(eligible),
        "unsupported": weak,
        "options": options,
        "seconds": monotonic() - started,
        "min_samples": min_samples,
    }


def search_job(job):
    config, seed, budget = job
    study = _STUDY
    if study is None:
        raise RuntimeError("Fork workers only after loading inputs")
    evaluator, operators = study.evaluator, study.operators
    start = monotonic()
    evaluator.evaluate.cache_clear()
    ledger = optimize(config, operators, evaluator, budget, seed)
    after = evaluator.evaluate.cache_info()
    archive = sorted(ledger.archive, key=lambda row: row.objectives)
    best = next(a for a in archive if a.score.cost <= evaluator.baseline.cost + 1e-9)
    return {
        "configuration": config,
        "seed": seed,
        "budget": budget,
        "evaluations": ledger.evaluations,
        "seconds": monotonic() - start,
        "exact_calls": after.misses,
        "cache_hits": after.hits,
        "early_rejections": ledger.rejections,
        "trace": ledger.trace,
        "archive": [asdict(a.score) for a in archive],
        "best": {**asdict(best.score), **route_changes(operators.baseline, best.network)},
    }


def run_search(study, args):
    global _STUDY
    _STUDY = study
    jobs = [
        (cfg, seed, args.budget)
        for seed, cfg in product(
            range(args.first_seed, args.first_seed + args.seeds), CONFIGURATIONS
        )
    ]
    started = monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as pool:
        futures = {pool.submit(search_job, job): job for job in jobs}
        for future in as_completed(futures):
            config, seed, _ = futures[future]
            row = future.result()
            write_json(args.out / f"{config}-{seed:02}.json", row)
            rows.append(row)
            print(
                f"{config} seed {seed}: {row['exact_calls']} fresh scores, {row['seconds']:.1f}s",
                flush=True,
            )
    study.manifest["search"] = {
        "budget": args.budget,
        "seeds": args.seeds,
        "workers": args.workers,
        "seconds": monotonic() - started,
        "runs": sorted(rows, key=lambda row: (row["configuration"], row["seed"])),
    }


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("tmp"))
    parser.add_argument("--out", type=Path, default=Path("out/december"))
    parser.add_argument("--terminal-limit", type=int, default=256)
    parser.add_argument("--min-new-samples", type=int, default=5)
    parser.add_argument(
        "--budget", type=int, default=0, help="per search run, 0 for terminal study only"
    )
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--first-seed", type=int, default=1)
    args = parser.parse_args()
    if args.terminal_limit < 1 or args.min_new_samples < 0 or args.seeds < 1 or args.workers < 1:
        parser.error("Invalid move limit, evidence threshold, seed count or worker count")
    if args.budget and args.budget < 100:
        parser.error("Budget must be zero or at least 100")
    if (args.out / "results.json").exists():
        parser.error("An experiment is already saved there. Select a fresh --out directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    study = prepare(args.root)
    write_json(args.out / "baseline.json", study.manifest)
    study.manifest["terminal"] = bounded(study, args.terminal_limit, args.min_new_samples)
    write_json(args.out / "results.json", study.manifest)
    print(
        f"Bounded search finished in {study.manifest['terminal']['seconds']:.1f}s. {args.out}",
        flush=True,
    )
    if args.budget:
        run_search(study, args)
        write_json(args.out / "results.json", study.manifest)
    pd.DataFrame(study.manifest["validation"]["metrics"]).to_csv(
        args.out / "errors.csv", index=False
    )
