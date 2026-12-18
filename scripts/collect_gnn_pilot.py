"""Collect and seal separate Lviv trajectories before learning any model."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np

from gtfs_optimization.cli import Study, prepare, write_json
from gtfs_optimization.learning_data import (
    COST_WEIGHT,
    EDIT_FEATURES,
    PARENT_FEATURES,
    SCALARS,
    SPLITS,
    STATIC_FEATURES,
    split_pools,
    static_graph,
    trajectory,
)

_STUDY: Study | None = None


def job(seed: int):
    if _STUDY is None:
        raise RuntimeError("Initialize study before forking")
    return trajectory(_STUDY, seed)


def collect(study, workers):
    global _STUDY
    _STUDY = study
    raw, ledger = [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as executor:
        futures = [executor.submit(job, seed) for seed in SPLITS]
        for future in as_completed(futures):
            pools, row = future.result()
            raw.extend(pools)
            ledger.append(row)
            print(row, flush=True)
    # Take identical ordering regardless of worker completion order.
    raw.sort(key=lambda pool: pool.seed)
    return raw, sorted(ledger, key=lambda row: row["seed"])


def features(study, pools):
    result = {
        key: []
        for key in (
            "pool_features",
            "pool_index",
            "edit_features",
            "scalars",
            "candidate",
            "parent",
            "split",
            "seed",
            "delta_att",
            "feasible",
        )
    }
    for num, (split, pool, indices) in enumerate(pools):
        result["pool_features"].append(pool.node_features)
        result["pool_index"].extend([num] * len(indices))
        result["edit_features"].extend(pool.edit_features[indices])
        result["scalars"].extend(pool.scalars[indices])
        result["candidate"].extend(pool.candidates[i] for i in indices)
        result["parent"].extend([pool.parent] * len(indices))
        result["split"].extend([split] * len(indices))
        result["seed"].extend([pool.seed] * len(indices))
        result["delta_att"].extend(pool.delta_att[indices])
        result["feasible"].extend(pool.feasible[indices])
    _, edges, weights = static_graph(study)
    return {
        **{key: np.asarray(value) for key, value in result.items()},
        "edges": edges,
        "edge_weight": weights,
    }


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    data_path = args.out / "labels.npz"
    if data_path.exists():
        raise ValueError("Choose a fresh label collection directory")
    start = monotonic()
    study = prepare(args.root)
    raw, ledger = collect(study, args.workers)
    pools, counts = split_pools(raw)
    summaries = {
        split: sorted({pool.seed for name, pool, _ in pools if name == split})
        for split in ("train", "validation", "test")
    }
    if any(
        set(summaries[name]) != {seed for seed, f in SPLITS.items() if f == name}
        for name in summaries
    ):
        raise ValueError(f"Topology deduplication eliminated an entire trajectory: {summaries}")
    values = features(study, pools)
    np.savez_compressed(data_path, **values)
    write_json(
        args.out / "labels.json",
        {
            "elapsed_seconds": monotonic() - start,
            "splits": summaries,
            "counts": counts,
            "ledger": ledger,
            "cost_weight": COST_WEIGHT,
            "nodes": study.evaluator.n,
            "features": {
                "static": STATIC_FEATURES,
                "parent": PARENT_FEATURES,
                "edit": EDIT_FEATURES,
                "scalars": SCALARS,
            },
            "input_hashes": study.manifest["inputs_sha256"],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("tmp"))
    parser.add_argument("--out", type=Path, default=Path("out/gnn-pilot"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("At least one worker is required")
    main(args)
