"""Rebuild the November 2026 Lviv pilot from the archived feed and daily positions."""

from collections import Counter
from collections.abc import Hashable
from itertools import groupby

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.cluster.hierarchy import fclusterdata

PROJECT = Transformer.from_crs(4326, 32635, always_xy=True)
TRAIN = (11, 12, 13)
TEST = (16, 17, 18, 19, 20)
# Partial hours found in the collection audit (appendix A), local Kyiv time.
INCOMPLETE = {11: range(15), 17: range(6, 12), 20: (6, 7, 8, 10)}


def stations(stops):
    frame = stops.copy()
    frame["x"], frame["y"] = PROJECT.transform(frame.stop_lon, frame.stop_lat)
    frame["name"] = frame.stop_name.str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip()
    labels = np.empty(len(frame), int)
    offset = 0
    for _, group in frame.groupby("name"):
        ids = (
            np.ones(1, int)
            if len(group) == 1
            else fclusterdata(group[["x", "y"]], 50, criterion="distance", method="complete")
        )
        labels[group.index] = ids + offset - 1
        offset += ids.max()
    frame["station"] = labels
    return frame.set_index("stop_id").station, frame.groupby("station").agg(
        name=("name", "first"), x=("x", "mean"), y=("y", "mean")
    )


def mode(name):
    return "Тр" if name.startswith("Тр") else name[0]


def _read(path, name):
    dtypes: dict[Hashable, str] = {
        key: "string" for key in ("stop_id", "trip_id", "route_id", "service_id")
    }
    return pd.read_csv(path / (name + ".txt"), dtype=dtypes)


def _links(path, index, trips):
    times = _read(path, "stop_times").sort_values(["trip_id", "stop_sequence"])
    times["u"] = times.stop_id.map(index)
    times["dep"] = pd.to_timedelta(times.departure_time).dt.total_seconds().astype(int)
    times["mode"] = times.trip_id.map(trips["mode"])
    group = times.groupby("trip_id")
    times["v"] = group.u.shift(-1)
    times["plan"] = group.dep.shift(-1) - times.dep
    times["stop_seq"] = group.stop_sequence.shift(-1)
    return times


def _trips(path):
    routes = _read(path, "routes").set_index("route_id").route_short_name
    trips = _read(path, "trips").set_index("trip_id")
    trips["line"] = trips.route_id.map(routes)
    trips["mode"] = trips.line.map(mode)
    return trips


def read_feed(path):
    def read(name):
        return _read(path, name)

    index, nodes = stations(read("stops"))
    trips = _trips(path)
    cal = read("calendar")
    active = set(cal.query("start_date <= 20261118 <= end_date and wednesday == 1").service_id)
    for ex in read("calendar_dates").query("date == 20261118").itertuples():
        (active.add if ex.exception_type == 1 else active.discard)(ex.service_id)
    weekday = trips[trips.service_id.isin(active)]
    times = _links(path, index, trips)
    group = times.groupby("trip_id")
    paths = group.u.agg(lambda seq: tuple(k for k, _ in groupby(seq)))
    lines = {}
    for (line, direction), g in weekday.groupby(["line", "direction_id"]):
        lines[f"{line}/{direction}"] = Counter(paths.loc[g.index]).most_common(1)[0][0]
    links = times.loc[times.v.notna() & times.u.ne(times.v)].copy()
    links["v"] = links.v.astype(int)
    if links.plan.min() < 0 or links.u.isna().any():
        raise ValueError("Invalid schedule or unmatched stops")
    return nodes, lines, links, len(weekday)


def passages(rt, day, links):
    date = f"2026-11-{day:02}"
    pos = pd.read_parquet(
        rt / f"positions_{date}.parquet",
        columns=["vehicle_id", "ts", "trip_id", "start_date", "stop_seq"],
    )
    hour = (pos.ts // 3600 + 2) % 24  # UTC+02 in November
    ok = pos.start_date.eq(date.replace("-", "")) & ~hour.isin(INCOMPLETE.get(day, ()))
    keys = ["vehicle_id", "trip_id", "stop_seq"]
    first = pos[ok].groupby(keys, as_index=False).ts.min()
    nxt = first.copy()
    nxt["stop_seq"] -= 1
    data = first.merge(nxt, on=keys, suffixes=("", "_next"))
    data["observed"] = data.ts_next - data.ts
    data = data[data.observed.between(1, 1800)]
    return data.merge(links, on=["trip_id", "stop_seq"], validate="m:1").assign(day=day)


def _daytime(links, hours: tuple[int, int] = (7, 20)):
    departure = links.dep + links.plan
    cols = ["trip_id", "stop_seq", "u", "v", "mode", "plan"]
    return links.loc[
        departure.between(hours[0] * 3600, hours[1] * 3600, inclusive="left")
        & links.plan.gt(0)
        & links.u.notna()
        & links.v.notna()
        & links.u.ne(links.v)
        & links.stop_seq.eq(links.stop_sequence + 1),
        cols,
    ].astype({"u": "int32", "v": "int32"})


def _daily_observations(rt, gtfs, days=TRAIN + TEST, hours: tuple[int, int] = (7, 20)):
    index, _ = stations(_read(gtfs / "2026-11-18", "stops"))
    for day in days:
        path = gtfs / f"2026-11-{day:02}"
        table = _daytime(_links(path, index, _trips(path)), hours)
        yield passages(rt, day, table)


def estimate(rt, links, gtfs):
    data = pd.concat(_daily_observations(rt, gtfs), ignore_index=True)
    edge = ["u", "v"]
    train = data[data.day.isin(TRAIN)].groupby(edge)["observed"].agg(["size", "median"])
    med = train.loc[train["size"] >= 5, "median"]
    test = data[data.day.isin(TEST)].join(med.rename("pred"), on=edge)
    fallback = int(test.pred.isna().sum())
    test["pred"] = test.pred.fillna(test.plan)
    summary = []
    for label, g in [("Усі", test), *test.groupby("mode"), *test.groupby("day")]:
        row = {"group": str(label), "n": len(g)}
        for predictor in ("plan", "pred"):
            error = (g[predictor] - g.observed).abs()
            row[f"mae_{predictor}"] = float(error.mean())
            row[f"mdape_{predictor}"] = float((100 * error / g.observed).median())
            row[f"p90_{predictor}"] = float(error.quantile(0.90))
        summary.append(row)
    weights = links.groupby(edge).plan.median()
    weights.update(_daytime(links).groupby(edge).plan.median())
    weights.update(med)
    return (
        weights.to_dict(),
        train["size"].to_dict(),
        dict(
            train=int(data.day.isin(TRAIN).sum()),
            fitted=len(med),
            fallback=fallback,
            metrics=summary,
        ),
    )
