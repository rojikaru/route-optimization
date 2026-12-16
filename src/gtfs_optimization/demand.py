"""Walking access and demand for the Lviv case study (sections 2.1.6 and 2.2.3)."""

import json

import numpy as np
import osmnx as ox
import pandas as pd
import rasterio
from rasterio.mask import mask
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]  # SciPy re-exports the class.
from shapely import contains_xy
from shapely.geometry import shape

from .access import HEALTH, SOCIAL, incidence
from .feed import PROJECT


def pedestrian_graph(path):
    graph = ox.graph_from_xml(path, bidirectional=True, simplify=True, retain_all=False)
    ids = {key: i for i, key in enumerate(graph)}
    longitude, latitude = zip(*[(v["x"], v["y"]) for _, v in graph.nodes(data=True)], strict=True)
    xy = np.column_stack(PROJECT.transform(longitude, latitude))
    # Parallel pedestrian links are alternatives, not cumulative distances.
    lengths = {}
    for a, b, length in graph.edges(data="length"):
        key = ids[a], ids[b]
        lengths[key] = min(lengths.get(key, np.inf), length)
    a, b = zip(*lengths, strict=True)
    return xy, csr_matrix((list(lengths.values()), (a, b)), shape=(len(ids), len(ids)))


def zones(root, stations, served):
    osm = root / "osm"
    boundary = next(
        f["geometry"]
        for f in json.loads((osm / "boundaries.geojson").read_text())["features"]
        if f["properties"]["osm"] == "r12219469"
    )
    with rasterio.open(root / "worldpop/ukr_pop_2026_CN_100m_R2025A_v1.tif") as src:
        grid, affine = mask(src, [boundary], crop=True, filled=False, indexes=1)
        row, col = np.where(grid.filled(0) > 0)
        pop = grid[row, col].data.astype(float)
        cells = np.column_stack(PROJECT.transform(*rasterio.transform.xy(affine, row, col)))
    pois = pd.read_parquet(osm / "pois.parquet")
    tags = {
        "amenity=" + name
        for name in (
            "hospital",
            "clinic",
            "doctors",
            "social_facility",
            "townhall",
            "community_centre",
            "school",
            "university",
            "college",
            "marketplace",
        )
    }
    tags.update(HEALTH | SOCIAL)
    tags.update(
        {
            "shop=supermarket",
            "shop=mall",
            "shop=department_store",
            "landuse=industrial",
            "landuse=commercial",
            "landuse=retail",
        }
    )
    pois = pois[pois.tag.isin(tags) & contains_xy(shape(boundary), pois.lon, pois.lat)]
    objects = np.column_stack(PROJECT.transform(pois.lon, pois.lat))
    xy, graph = pedestrian_graph(osm / "walk.osm")
    tree = cKDTree(xy)
    sn = tree.query(stations)[1]
    # Some platforms share a walking node. Resolve ties by station index.
    sources, order = np.unique(sn[served], return_index=True)
    distance, _, source = dijkstra(graph, indices=sources, min_only=True, return_predecessors=True)
    nearest = np.full(len(xy), -1, int)
    nearest[sources] = served[order]
    offset, cn = tree.query(cells)
    walk = distance[cn] + offset
    zone = nearest[source[cn]]
    poi_zone = nearest[source[tree.query(objects)[1]]]
    n = len(stations)
    population = np.bincount(zone, weights=pop, minlength=n)
    attractions = np.bincount(poi_zone, minlength=n)
    access = np.bincount(zone, weights=pop * walk, minlength=n) / np.maximum(population, 1e-9) / 72
    # Limit peak memory by keeping only station columns from each batch.
    social = objects[pois.tag.isin(HEALTH | SOCIAL)]
    facility_offsets, facility_nodes = tree.query(social)
    locations = np.r_[cn, facility_nodes]
    distances = np.empty((len(locations), n))
    km = np.empty((n, n))
    for i in range(0, n, 12):
        batch = slice(i, i + 12)
        lengths = dijkstra(graph, indices=sn[batch])
        distances[:, batch] = lengths[:, locations].T
        km[batch] = lengths[:, sn] / 1000
    distances += np.r_[offset, facility_offsets][:, None]
    access_sets = incidence(distances, served, pop)
    stats = dict(
        cells=len(pop),
        residents=float(pop.sum()),
        objects=len(objects),
        walk_nodes=len(xy),
        covered=float(100 * pop[walk <= 400].sum() / pop.sum()),
        straight=float(
            100 * pop[cKDTree(stations[served]).query(cells)[0] <= 400].sum() / pop.sum()
        ),
    )
    stats.update(
        facilities=len(social),
        protected_cells=access_sets.cell_count,
        mandatory=len(access_sets.mandatory),
    )
    return (population, attractions, access, km, stats), access_sets


def calibrate(zones_data, minutes, boardings, penalty=5):
    population, objects, access, km, stats = zones_data
    attraction = population + objects * (population.sum() / objects.sum())
    mass = population[:, None] * attraction[None, :]
    mass = (mass + mass.T) / 2
    np.fill_diagonal(mass, 0)
    door = (
        minutes
        - penalty * np.maximum(boardings - 1, 0)
        + 10.4 * boardings
        + access[:, None]
        + access[None, :]
    )
    short = door <= 30
    impedance = km * (60 / 16.6)

    def evaluate(beta):
        weights = mass * np.exp(-beta * impedance)
        return weights, float(weights[short].sum() / weights.sum())

    for upper in np.arange(0.01, 1.01, 0.01):
        if evaluate(upper)[1] >= 0.475:
            break
    else:
        raise ValueError("No bracket for the survey target")
    lower = upper - 0.01
    if evaluate(lower)[1] > 0.475:
        raise ValueError("Demand share exceeds the target at zero decay")
    for _ in range(30):
        middle = (lower + upper) / 2
        if evaluate(middle)[1] < 0.475:
            lower = middle
        else:
            upper = middle
    demand, share = evaluate(upper)
    return demand / demand.sum(), dict(stats, beta=float(upper), share=share)
