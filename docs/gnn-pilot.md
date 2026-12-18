# Lviv route-edit ranking pilot

The question is whether message passing improves the choice of a terminal
edit from a small pool under the exact Lviv scoring rules. A later search arm
would keep the exact evaluator. The December experiment is a ranking pilot
on two held-out trajectories from a single city.

The idea builds on learned route edits in [Morozov et al.](https://doi.org/10.3390/smartcities9110191)
and a comparison with a non-neural heuristic in
[Holliday et al., §5.3.2](https://arxiv.org/html/2404.05894v6#S5.SS3.SSS2).

## Frozen protocol

- The generator uses independent random seeds 701–710. It labels at most
  12 pools per trajectory and eight structurally legal edits per pool.
  Competitive pools need at least two options. A random feasible edit
  advances the trajectory. Both the full walking-access check and baseline
  reachability are evaluated for every exact label.
- Seeds 701–706 train, 707–708 validate, and 709–710 test. If route states
  overlap across splits, preserve test before validation before training.
  Drop remaining partial pools with fewer than two options. Keep
  preprocessing and scale estimation restricted to the training split.
- The graph uses directed physical-station adjacency with edge weights
  inversely related to observed or timetable running time. Both learned
  controls receive the same features and width. The GNN aggregates incoming
  and outgoing neighbors twice. The MLP repeats each node’s own features
  in the corresponding positions. Both use the same local and global readout.
- Learn exact feasibility and change in passenger travel time. Only feasible
  moves contribute to the travel-time loss. Ranking combines predicted
  passenger-time change, 0.003 seconds per added route-minute, and a
  feasibility penalty from the classifier. This weight is a pilot convention
  for comparing trade-offs.
- Compare 200 uniform rankings per pool, demand change divided by one plus
  absolute operating-time change, the feature-matched MLP, and the GNN.
  Final learned rankings average three independently initialized models.
  Report first-choice feasibility and Pareto membership, plus top-three hit
  rate and regret conditional on a feasible hit. Treat each test trajectory
  as one descriptive unit.
- Advance to a search experiment only if graph models beat the strongest
  control on first-choice Pareto membership on both test trajectories
  without losing first-choice feasibility. Keep ground-truth scoring for
  every selected edit. Track label generation, training, and inference costs.

## Reproduce

The optional PyTorch environment is separate from the course prototype.
Install the CUDA wheel from the [PyTorch wheel index documentation](https://pytorch.org/get-started/previous-versions/),
or the CPU wheel if no compatible GPU is available.

```sh
UV_CACHE_DIR=/tmp/gtfs-uv uv venv --python 3.14 out/gnn-venv
uv pip install --python out/gnn-venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu130 'torch==2.14.1'
uv pip install --python out/gnn-venv/bin/python 'numpy==2.5.3'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python scripts/collect_gnn_pilot.py
PYTHONPATH=src CUBLAS_WORKSPACE_CONFIG=:4096:8 out/gnn-venv/bin/python research/train_route_ranker.py
```
