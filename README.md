# Graph-based optimization of public transit route redesign using GTFS and accessibility constraints

This is my bachelor's thesis work that researches how public transit networks
may be optimized in big cities that annotate their network using GTFS.

## Excerpt from my thesis

Поточний темп зростання кількості міського населення несе за собою ріст тиску
на існуючу інфраструктуру міст, в тому числі транспорту.
В Україні західні та центральні міста (в тому числі м. Львів)
зіткнулись з різким збільшенням попиту та різкою зміною звичного способу
користування у зв’язку з прийняттям великої кількості внутрішньо переміщених
осіб після початку повномасштабного вторгнення у 2022 році [26].
Щоденно містяни та гості міста повинні долати дорогу до місць роботи
та/або навчання, використовуючи транспортну інфраструктуру,
яка не була розрахована на поточну кількість пасажирів,
змінену географію поїздок, зростання часу очікування та проїзду, тощо.

Національна стратегія зі створення безбар'єрного простору до 2030 року
ставить вимоги до фізичної та інформаційної безбар’єрності [25],
а запит на доступність перестав бути абстрактним планом,
оскільки кількість людей з інвалідністю, зокрема серед ветеранів, зростає [27].

Наявні програмні рішення дають або аналіз мережі без оптимізації,
або ручне проєктування з оцінюванням наслідків,
а сучасні методи автоматичного редизайну перевіряють переважно
на синтетичних тестових мережах [2, 6-11].

Метою роботи є підвищення доступності та скорочення узагальненого часу поїздки
в мережі громадського транспорту за незмінного обсягу транспортної роботи
шляхом розроблення графової моделі та програмного засобу оптимізації
редизайну маршрутів на основі відкритих даних GTFS.

### Порівняльна таблиця

| **Рішення** | **Відкритість** | **GTFS** | **Аналіз / оптимізація** | **Доступність** | **Масштабованість** |
| :-: | :-: | :-: | :-: | :-: | :-: |
| Remix | SaaS | так | сценарії, мережу змінює людина | демографія, ізохрони | так |
| Optibus | SaaS | так | розклади і зміни водіїв | ізохрони, демографія | так |
| Conveyal Analysis | SaaS | так | сценарії поїздок | так | так |
| OpenTripPlanner | LGPL | так | планування поїздок | для крісел колісних | так |
| R5 | MIT | так | матриці часу, доступність | так | так |
| Esri Public Transit Tools | Apache 2.0 | так | доступність, час поїздки | так | так |
| partritge | MIT | так | GTFS-фід | ні | так |
| peartree | MIT | так | GTFS → граф NetworkX | ні | так |
| UrbanAccess | AGPL-3.0 | так | пішохідно-транспортна мережа | так | так |
| Запропоноване рішення | так | так | оптимізація мережі на графі | так | так |

## December research prototype

Use Python 3.14 on Linux. The workflow uses the existing local archives and
writes aggregate artifacts under `out/`. It has no server or network
dependency after setup.

```sh
uv sync --locked --inexact --group notebook
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync gtfs-optimization \
  --root tmp --out out/terminal
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync gtfs-optimization \
  --root tmp --out out/comparison --budget 500 --seeds 10 --first-seed 101 --workers 6
```

Use a fresh `--out` directory for each experiment. Inputs are the dated GTFS
snapshots under `tmp/data/gtfs`, eight GTFS-RT Parquets in `tmp/rt-week`, the
WorldPop raster, OSM extract and Mandl fixture under `tmp/data`. The result
includes SHA-256 digests of the actual source files. Search runs are
checkpointed individually in JSON. The unit of replication is a complete
run. The budget counts all scored slots, including cache hits. Every run
starts with a fresh cache. Keep exact-call counts and elapsed time alongside
the shared budget.

| Configuration | Search | Crossover priority | Walking protection |
| --- | --- | --- | --- |
| K0 | Existing network | | Baseline |
| K1 | Weighted annealing | | Enforced |
| K2 | NSGA-II | Mandatory stations | Enforced |
| K2-general | NSGA-II | All baseline served stations | Enforced |
| K3 | NSGA-II | All baseline served stations | Measured |

H1 and H3 continue to use original K2. H2 pairs K2-general and K3 by the
same initial population. K2 versus K2-general isolates crossover preference.
A 500-slot run is a pilot of the protocol. The original study calls for
10,000 slots per arm per seed. The deterministic terminal study additionally
screens new links with fewer than five November training observations.

| Chapter 2 | Code | Checks |
| --- | --- | --- |
| 2.3 time estimator | `feed.py` | Dated feeds, held-out segments and schedule errors |
| 2.5, 2.13–2.14 walking protection | `access.py`, `demand.py` | Redundant coverage and beyond-threshold baseline exceptions |
| 2.7–2.12 routes, cost and reachability | `routes.py`, `evaluate.py` | Directed K0 round-trip and exact rescoring |
| 2.15–2.22 demand, times and transfers | `demand.py`, `network.py` | Calibration to 47.5%, known Mandl routes and small directed graph fixtures |
| 2.23–2.28 search and hypervolume | `search.py`, `statistics.py` | Matched arms, budget and seed repeatability, archive and exact rank tests |

### Notebook and local checks

Run `notebooks/december.ipynb` from a kernel with the notebook dependencies
installed. Set `DECEMBER_RESULTS` to the absolute path to `results.json`.
The executed notebook and exported HTML can accompany the aggregate result.
They use embedded static figures and do not load map tiles. The supplementary
indicators use scheduled headways and the stop-accessibility survey under
`tmp/data/lviv-opendata`.

```sh
uv run --no-sync ruff format --check src tests
uv run --no-sync ruff check src tests
uv run --no-sync ty check src
uv run --no-sync pytest --cov --cov-report=term-missing --cov-report=xml
```

The Ruff gate covers imports, unused names, common Python mistakes and
McCabe cyclomatic complexity up to 10. The tests focus on scientific
invariants. End-to-end verification uses the real local data. The
coverage report includes unused CLI and ingestion branches. A local
SonarQube Community Build can import `coverage.xml` and inspect smells and
duplication on its main analysis. The project checks run independently of
the SonarQube server.

### Research follow-up

- [Mandl and Mumford benchmark protocol](docs/mumford-experiment.md)
- [Lviv graph ranker pilot](docs/gnn-pilot.md)
- Run `uv run --no-sync python scripts/check_lviv_scenarios.py` to re-score
  the four frozen December winners under the five alternative settings.
