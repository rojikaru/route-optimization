"""Published Mandl and Mumford constraints and their CSV input validation."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = "https://github.com/RenatoArbex/TransitNetworkDesign"
CONSTRAINTS = "https://eprints.lancs.ac.uk/128805/1/EJOR_UTRP.pdf#page=18"
REFERENCE = "https://lirias.kuleuven.be/retrieve/514374e5-d61c-4067-b4a3-efff422ed3cd#page=14"
SPECS = {
    "mandl4": ("Mandl/Mandl1", "mandl1", 15, 21, 4, 2, 8, 15570, None),
    "mumford0": ("Mumford/Mumford0", "mumford0", 30, 90, 12, 2, 15, 342160, 13.95),
    "mumford1": ("Mumford/Mumford1", "mumford1", 70, 210, 15, 10, 30, 1926170, 21.50),
    "mumford2": ("Mumford/Mumford2", "mumford2", 110, 385, 56, 10, 22, 4847900, 24.22),
    "mumford3": ("Mumford/Mumford3", "mumford3", 127, 425, 60, 12, 25, 6394950, 26.92),
}


@dataclass(frozen=True)
class BenchmarkInstance:
    name: str
    routes: int
    min_stops: int
    max_stops: int
    weights: dict[tuple[int, int], int]
    demand: np.ndarray
    reference_att: float | None
    source_hashes: dict[str, str]

    @property
    def nodes(self) -> int:
        return len(self.demand)


def input_hash(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _weights(table: pd.DataFrame, nodes: int, edges: int) -> dict[tuple[int, int], int]:
    rows = [tuple(map(int, row)) for row in table.itertuples(index=False, name=None)]
    weights = {(a - 1, b - 1): 60 * t for a, b, t in rows}
    if len(rows) != len(weights) or len(weights) != 2 * edges:
        raise ValueError("Wrong number of distinct directed edges")
    for (a, b), time in weights.items():
        if not 0 <= a < nodes or not 0 <= b < nodes or a == b or time <= 0:
            raise ValueError(f"Invalid benchmark edge {(a, b)}")
        if weights.get((b, a)) != time:
            raise ValueError(f"Asymmetric benchmark edge {(a, b)}")
    return weights


def _demand(table: pd.DataFrame, nodes: int, total: int) -> np.ndarray:
    data = np.zeros((nodes, nodes), dtype=np.int64)
    seen = set()
    for row in table.itertuples(index=False, name=None):
        a, b, count = map(int, row)
        if not 1 <= a <= nodes or not 1 <= b <= nodes or a == b or count < 0 or (a, b) in seen:
            raise ValueError(f"Invalid benchmark demand row {row}")
        seen.add((a, b))
        data[a - 1, b - 1] = count
    if not np.array_equal(data, data.T) or data.sum() != total:
        raise ValueError(f"Unexpected symmetric demand total {data.sum()} (expected {total})")
    return data


def load_instance(root: Path, name: str) -> BenchmarkInstance:
    folder, stem, nodes, edges, routes, low, high, total, reference = SPECS[name]
    files = {part: root / folder / f"{stem}_{part}.txt" for part in ("nodes", "links", "demand")}
    if pd.read_csv(files["nodes"]).id.tolist() != list(range(1, nodes + 1)):
        raise ValueError(f"Unexpected node IDs in {name}")
    return BenchmarkInstance(
        name,
        routes,
        low,
        high,
        _weights(pd.read_csv(files["links"]), nodes, edges),
        _demand(pd.read_csv(files["demand"]), nodes, total),
        reference,
        {str(path.relative_to(root)): input_hash(path) for path in files.values()},
    )
