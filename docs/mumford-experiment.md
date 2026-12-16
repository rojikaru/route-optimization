# Mandl and Mumford benchmark protocol

The course prototype used Mandl to check passenger assignment. This follow-up
evaluates the search algorithms under the published benchmark constraints.
The GTFS results and chapter files remain in their completed course package.

| Instance | Role | Routes | Stops per route | Published ATT, min |
| --- | --- | ---: | --- | ---: |
| Mandl4 | Development | 4 | 2–8 | |
| Mumford0 | Development | 12 | 2–15 | 13.95 |
| Mumford1 | Holdout | 15 | 10–30 | 21.50 |
| Mumford2 | Holdout | 56 | 10–22 | 24.22 |
| Mumford3 | Holdout | 60 | 12–25 | 26.92 |

The input files come from the [Arbex benchmark mirror](https://github.com/RenatoArbex/TransitNetworkDesign).
Route constraints follow [Ahmed et al., Table 2](https://eprints.lancs.ac.uk/128805/1/EJOR_UTRP.pdf#page=18).
The named literature reference is [Wens and Vansteenwegen, Table 4](https://lirias.kuleuven.be/retrieve/514374e5-d61c-4067-b4a3-efff422ed3cd#page=14).
The [author supplement](https://gitlab.kuleuven.be/ITSCreaLab/publications/2024wens/-/tree/e3707892e91a1aa4c959d6fd19d3842cfd69832d)
contains the original matrices and a standard-objective network for each
Mumford instance. The verifier uses the CSVs as data and tests matrix
equality, all-pairs reachability and agreement of independent passenger
scorers. The exported network is a representative run. The paper table
reports the best of five runs.

## Frozen full benchmark

Both methods start from the same deterministic per-seed connected route
cover. The route pool contains simple random paths and shortest paths.
The initialization prefers coverage and then route demand divided by
running time. I compared it to the random-pool initializer only on Mandl4
and Mumford0 at 1,000 slots and seeds 201–203. Median final ATT changed
from 10.817 to 10.769 minutes on Mandl and from 17.365 to 16.721 minutes on
Mumford0 in these development runs. The richer initializer is frozen for
all cases. Small smoke runs checked construction and scoring on every case.

Run K1 and original K2 with **10,000 charged score slots each**. Use ten
seeds 301–310 for development and ten new seeds 401–410 for the holdouts.
Keep every completed run and report the best, median and quartiles. The
constraints require bidirectional service, simple routes, all stops
covered and all ordered station pairs reachable. There is no walking and
each transfer costs five minutes. Fixed route counts leave extension,
trim, endpoint relocation and rerouting available. K2 prioritizes all
stations since all are required. The same Lviv optimizer logic and archive
policy apply within the benchmark representation.

For H4, compare K2's **best feasible ATT without a cost cap** against
each named literature result using the absolute percentage gap. The
operator cost is reported as one-direction route minutes. Scored repeats
consume a slot and fresh calls are reported. This study exercises the
Chapter 2 search under equal internal budgets. Published methods used
their own budgets.

```sh
git clone https://gitlab.kuleuven.be/ITSCreaLab/publications/2024wens.git out/mumford-sources/wens
git -C out/mumford-sources/wens checkout e3707892e91a1aa4c959d6fd19d3842cfd69832d
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python scripts/run_mumford.py development \
  --out out/mumford-development --first-seed 301
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python scripts/run_mumford.py holdout \
  --out out/mumford-holdout --first-seed 401
```
