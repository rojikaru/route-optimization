"""Export tabular views of the aggregate results without raw vehicle records."""

import argparse
import csv
import json
from pathlib import Path


def write_table(destination, rows):
    if rows:
        with destination.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def export(path, output):
    data = json.loads(path.read_text(encoding="utf-8"))
    base_cost = data["baseline"]["cost"]
    routes = {tuple(v): k.split("/")[0] for k, v in data["patterns"].items()}
    terminal = []
    for row in data["terminal"]["options"]:
        terminal.append(
            {
                "route": routes[tuple(row["route"]["forward"])],
                "move": row["move"],
                "new_edge_min_sample": row["support"],
                "delta_route_minutes": row["cost"] - base_cost,
                "att_minutes": row["metrics"]["att"],
                "att_gain_seconds": row["metrics"]["gain_s"],
                "lost_pairs": row["metrics"]["lost_pairs"],
                "protected_cells_lost": row["cells_lost"],
                "protected_sites_lost": row["sites_lost"],
                "protected_feasible": row["protected_feasible"],
            }
        )
    write_table(output / "terminal-edits.csv", terminal)
    write_table(output / "time-model-errors.csv", data["validation"]["metrics"])
    search = [
        {
            "configuration": row["configuration"],
            "seed": row["seed"],
            "scored_slots": row["evaluations"],
            "fresh_scores": row["exact_calls"],
            "cache_hits": row["cache_hits"],
            "wall_seconds": row["seconds"],
            "att_minutes_at_cap": row["best"]["metrics"]["att"],
            "cost_minutes": row["best"]["cost"],
            "hv": row["trace"][-1]["hv"],
            "hv_at_cap": row["trace"][-1]["hv_capped"],
            "protected_cells_lost": row["best"]["cells_lost"],
            "protected_sites_lost": row["best"]["sites_lost"],
        }
        for row in data.get("search", {}).get("runs", [])
    ]
    write_table(output / "search-runs.csv", search)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.results, args.output)
