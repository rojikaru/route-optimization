"""Run the frozen Mandl/Mumford experiment and retain all complete seed records."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from statistics import median, quantiles
from time import monotonic

from gtfs_optimization.benchmark import mandl
from gtfs_optimization.benchmark_instances import CONSTRAINTS, REFERENCE, SOURCE, load_instance
from gtfs_optimization.benchmark_reference import check_scores, read_wens
from gtfs_optimization.benchmark_search import make_benchmark
from gtfs_optimization.cli import write_json
from gtfs_optimization.routes import served
from gtfs_optimization.search import optimize

METHODS = ("K1", "K2")
CASES = {"development": ("mandl4", "mumford0"), "holdout": ("mumford1", "mumford2", "mumford3")}
BENCHMARK_DATA = Path("tmp/data/benchmarks")
SUPPLEMENT = Path("out/mumford-sources/wens")


def manifest(args):
    runs = list(range(args.first_seed, args.first_seed + args.seeds))
    names = CASES[args.stage]
    references = {}
    for name in names:
        instance = load_instance(args.root, name)
        references[name] = (
            read_wens(args.supplement, instance)
            if name != "mandl4"
            else mandl(args.root / "Mandl/Mandl1")
        )
        references[name]["instance_hashes"] = instance.source_hashes
        references[name]["settings"] = {
            "route_count": instance.routes,
            "min_stops": instance.min_stops,
            "max_stops": instance.max_stops,
            "nodes": instance.nodes,
        }
    return {
        "stage": args.stage,
        "instances": names,
        "methods": METHODS,
        "seeds": runs,
        "budget": args.budget,
        "workers": args.workers,
        "initialization": "connected coverage with shortest paths, random paths and demand per route minute",
        "objective": "minimize demand-weighted ATT and one-direction route minutes",
        "transfer_penalty_min": 5,
        "all_ordered_pairs_required": True,
        "walking": False,
        "reference_cutoff_pct": 5,
        "reference_comparison": "absolute gap to the named publication",
        "sources": {
            "datasets": SOURCE,
            "limits": CONSTRAINTS,
            "published_best": REFERENCE,
            "supplement": "https://gitlab.kuleuven.be/ITSCreaLab/publications/2024wens",
        },
        "reference_audit": references,
    }


def run_one(job):
    root, name, method, seed, budget = job
    started = monotonic()
    instance = load_instance(root, name)
    operators, evaluator = make_benchmark(instance, seed, initializer="quality")
    before = evaluator.evaluate.cache_info()
    ledger = optimize(method, operators, evaluator, budget, seed)
    after = evaluator.evaluate.cache_info()
    winner = min(ledger.archive, key=lambda item: item.objectives)
    if (
        winner.violation
        or not all(map(operators.legal, winner.network))
        or len(winner.network) != instance.routes
        or len(served(winner.network)) != instance.nodes
    ):
        raise ValueError(f"Invalid winner from {name} {method} seed {seed}")
    checked = check_scores(instance, winner.network, evaluator)
    return {
        "instance": name,
        "method": method,
        "seed": seed,
        "charged_slots": ledger.evaluations,
        "fresh_evaluations": after.misses - before.misses,
        "cache_hits": after.hits - before.hits,
        "pre_score_rejections": ledger.rejections,
        "seconds": monotonic() - started,
        "start": {
            "att_min": evaluator.baseline.att,
            "one_way_cost_min": evaluator.baseline.cost / 2,
        },
        "winner": checked,
        "winner_routes_zero_based": [r.forward for r in winner.network],
        "archived_points": [[row.score.att, row.score.cost / 2] for row in ledger.archive],
        "trace": ledger.trace,
    }


def summarize(rows, design):
    summaries = []
    for name, method in product(design["instances"], METHODS):
        group = [item for item in rows if item["instance"] == name and item["method"] == method]
        atts = [item["winner"]["att_min"] for item in group]
        best = min(group, key=lambda row: row["winner"]["att_min"])
        ref = design["reference_audit"][name].get("paper_best_att_min")
        signed_gap = (best["winner"]["att_min"] / ref - 1) * 100 if ref else None
        summaries.append(
            {
                "instance": name,
                "method": method,
                "n": len(group),
                "best_seed": best["seed"],
                "best_att_min": best["winner"]["att_min"],
                "median_att_min": median(atts),
                "att_quartiles_min": [quantiles(atts, n=4, method="inclusive")[i] for i in (0, 2)]
                if len(atts) > 1
                else [atts[0], atts[0]],
                "start_median_att_min": median(row["start"]["att_min"] for row in group),
                "published_best_att_min": ref,
                "signed_gap_pct": signed_gap,
                "within_abs_5_pct": abs(signed_gap) <= 5 if signed_gap is not None else None,
            }
        )
    return summaries


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "protocol.json"
    if path.exists():
        raise ValueError("Use a fresh experiment directory")
    design = manifest(args)
    write_json(path, design)
    print("Fixed references audited:", ", ".join(design["instances"]), flush=True)
    jobs = [
        (args.root, name, method, seed, args.budget)
        for name, seed, method in product(
            design["instances"],
            design["seeds"],
            METHODS,
        )
    ]
    since = monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        for future in as_completed(futures):
            item = future.result()
            filename = "{instance}-{method}-{seed}.json".format_map(item)
            write_json(args.out / filename, item)
            rows.append(item)
            print(
                f"{len(rows)}/{len(jobs)} {filename} ATT {item['winner']['att_min']:.5f}",
                flush=True,
            )
    rows.sort(key=lambda row: (row["instance"], row["method"], row["seed"]))
    write_json(
        args.out / "results.json",
        {
            "protocol": design,
            "wall_seconds": monotonic() - since,
            "summary": summarize(rows, design),
            "runs": rows,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=CASES)
    parser.add_argument("--root", type=Path, default=BENCHMARK_DATA)
    parser.add_argument("--supplement", type=Path, default=SUPPLEMENT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=10_000)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=301)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if min(args.seeds, args.workers) < 1 or args.budget < 100:
        parser.error("Invalid seeds, worker count, or budget")
    run(args)
