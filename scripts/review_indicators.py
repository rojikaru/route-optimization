"""Chapter 2 supplementary indicators for the baseline and selected terminal edit."""

from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]  # public SciPy re-export

from gtfs_optimization.feed import PROJECT, _read, _trips, stations

ASSESSMENT = {"Доступні": 2, "Частково доступні": 1, "Не доступні": 0}


def _coordinates(table, lon, lat):
    x, y = PROJECT.transform(table[lon].to_numpy(), table[lat].to_numpy())
    return np.column_stack([x, y])


def station_grades(root):
    survey_file = root / "data/lviv-opendata/stops_accessibility_2024.utf8.csv"
    survey = pd.read_csv(survey_file, sep=";", dtype=str)
    for column in ("lon", "lat"):
        survey[column] = pd.to_numeric(
            survey[column].str.replace(",", ".", regex=False), errors="coerce"
        )
    survey = survey.dropna(subset=["lon", "lat"]).reset_index(drop=True)
    rank = survey.accessibilityAssessment.map(ASSESSMENT).fillna(-1).to_numpy(int)
    stops = _read(root / "data/gtfs/2026-11-18", "stops")
    platform, table = stations(stops)
    ref = _coordinates(survey, "lon", "lat")
    xy = _coordinates(stops, "stop_lon", "stop_lat")
    distance, nearest = cKDTree(ref).query(xy)
    by_code = survey.groupby("codeStop").indices
    matched = np.full(len(stops), -1, dtype=int)
    codes = stops.stop_code.astype("string").str.strip()
    for i, code in enumerate(codes):
        if code in by_code:
            choices = by_code[code]
            dist = np.linalg.norm(xy[i] - ref[choices], axis=1)
            if dist.min() <= 50:
                matched[i] = choices[int(dist.argmin())]
        if matched[i] < 0 and distance[i] <= 25:
            matched[i] = nearest[i]
    found = matched >= 0
    grades = np.full(len(table), -1, dtype=int)
    np.maximum.at(grades, stops.stop_id.map(platform).to_numpy()[found], rank[matched[found]])
    return grades, int(found.sum()), survey_file


def scheduled_headways(root):
    path = root / "data/gtfs/2026-11-18"
    cal = _read(path, "calendar")
    active = set(cal.query("start_date <= 20261118 <= end_date and wednesday == 1").service_id)
    for item in _read(path, "calendar_dates").query("date == 20261118").itertuples():
        (active.add if item.exception_type == 1 else active.discard)(item.service_id)
    trips = _trips(path).query("service_id in @active")
    times = _read(path, "stop_times")
    first = times.sort_values(["trip_id", "stop_sequence"]).drop_duplicates("trip_id")
    frame = first.join(trips[["line", "direction_id"]], on="trip_id", how="inner")
    frame["dep"] = pd.to_timedelta(frame.departure_time).dt.total_seconds() / 60
    frame = frame[frame.dep.between(7 * 60, 20 * 60, inclusive="left")].sort_values("dep")
    frame["interval"] = frame.groupby(["line", "direction_id"]).dep.diff()
    return frame[frame.interval > 0].groupby("line").interval.median().to_dict()


def station_proxy(evaluator, served, grades):
    reachable = np.isfinite(evaluator.reference) & ~np.eye(evaluator.n, dtype=bool)
    stations_used = np.zeros(evaluator.n, dtype=bool)
    stations_used[list(served)] = True
    eligible = (grades >= 1) & stations_used
    use = reachable & eligible[:, None] & eligible[None, :]
    return float(100 * evaluator.demand[use].sum() / evaluator.demand[reachable].sum())


def terminal_indicators(root, data, study):
    from hashlib import file_digest

    from gtfs_optimization.routes import served

    base = study.operators.baseline
    evaluator = study.evaluator
    weights = evaluator.weights
    candidates = [
        x
        for x in data["terminal"]["options"]
        if x["protected_feasible"] and x["cost"] <= evaluator.baseline.cost + 1e-9
    ]
    selected = min(candidates, key=lambda row: row["metrics"]["att"])
    routes = {tuple(v): k.split("/")[0] for k, v in data["patterns"].items()}

    def cycle(paths):
        return sum(weights[u, v] for p in paths for u, v in pairwise(p)) / 60

    intervals = scheduled_headways(root)
    fleet = sum(
        cycle([path]) / intervals[key.split("/")[0]] for key, path in data["patterns"].items()
    )
    route_name = routes[tuple(selected["route"]["forward"])]
    route_delta = selected["cost"] - evaluator.baseline.cost
    old_route = selected["route"]
    old_paths = (tuple(old_route["forward"]), tuple(old_route["reverse"]))
    edit = selected["edit"]
    remaining = [r for r in base if r.paths != old_paths]
    active = served(tuple(remaining)) | set(edit["forward"]) | set(edit["reverse"])
    grades, matches, source = station_grades(root)
    with source.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    return {
        "route": route_name,
        "matched_platforms": matches,
        "survey_sha256": digest,
        "fleet_baseline": fleet,
        "fleet_scenario": fleet + route_delta / intervals[route_name],
        "fleet_ratio": (fleet + route_delta / intervals[route_name]) / fleet,
        "station_proxy_baseline_pct": station_proxy(evaluator, served(base), grades),
        "station_proxy_scenario_pct": station_proxy(evaluator, active, grades),
        "surveyed_stations": int((grades >= 0).sum()),
    }
