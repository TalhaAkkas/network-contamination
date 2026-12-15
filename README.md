# Network Contamination

Simulation code, the synthetic graph and the full run tables for the manuscript

> M. T. Büyükakkaşlar. *Network Contamination: Copy Time and the Spread Threshold of Self-Replicating AI Agents.*

A host is **contaminated** when it runs an unauthorised copy of a self-replicating AI agent. The
manuscript models the spread of contamination with a compartmental system that has a compute-limited
host pool and a transfer stage, and asks how the time a copy takes enters the threshold and the growth
rate under different transfer mechanics.

**This repository contains no replication technique.** It holds a population model with rates and
probabilities, a synthetic graph that was drawn for this study, and the numerical results reported in
the manuscript. All parameter values are illustrative choices and not measurements; the simulations
describe how the model behaves and do not estimate the risk posed by any existing system.

## Layout

```
code/sim/      simulation engines, experiment runners, table and figure scripts
model/         the synthetic graph: 847 nodes, 1309 edges
results/       the outcome of every run reported in the manuscript
```

| Path | What it holds |
| --- | --- |
| `code/sim/netcontam.py` | engine of manuscript v0.2: self-contained transfers, parallel sources (mechanics M0) |
| `code/sim/netcontam2.py` | engine from v0.3 on: every transfer is tracked with its source and its progress; mechanics M0–M3, M1r, M3r |
| `code/sim/checks_v04.py` | Monte Carlo and numerical checks of the closed forms and of the endemic equilibrium |
| `code/sim/make_tables_v03.py`, `make_tables_v04.py` | the LaTeX tables and numbers of the manuscript |
| `code/sim/figures_v03.py` | the figures of the manuscript |
| `code/sim/run.sh`, `run_v03.sh`, `run_v04.sh` | every experiment with its seeds |
| `model/internet_graph_nodes.csv`, `internet_graph_edges.csv` | the graph as node and edge lists; `internet_graph_approx.graphml` is the same graph |
| `results/v0.2`, `v0.3`, `v0.4` | one row per run, plus the summaries and the threshold quantities |

The program that generated the graph is not part of this repository; the graph itself is.

## Requirements

Python 3.9 or later. `netcontam.py` and `netcontam2.py` need NumPy only; the checks need SciPy and the
figures need Matplotlib as well.

```
pip install -r requirements.txt
```

## Reproducing the results

Each script takes the number of worker processes, an output folder and, optionally, the model folder.
Every seed is fixed in the scripts, so a rerun reproduces the tables in `results/`.

```bash
bash code/sim/run.sh     4 results-new/v0.2    # v0.2: baseline, threshold map, bandwidth
bash code/sim/run_v03.sh 4 results-new/v0.3    # v0.3: four transfer mechanics, sensitivity
bash code/sim/run_v04.sh 4 results-new/v0.4    # v0.4: 300 runs per condition, independent seeds, checks
```

`run_v04.sh` took about 17 minutes with four workers on the machine used; the earlier two take longer,
`run_v03.sh` alone being 11,520 runs. Then

```bash
python3 code/sim/make_tables_v04.py results-new/v0.3 results-new/v0.4 gen
python3 code/sim/figures_v03.py     results-new/v0.4 fig v04
```

write the tables and the figures of the manuscript.

## Mechanics

| Name | Transfers | Sources | Interrupted transfer |
| --- | --- | --- | --- |
| M0 | self-contained | parallel | lost |
| M1 | source-dependent | parallel | lost |
| M2 | source-dependent | serial | lost |
| M3 | source-dependent, shared links | serial | lost |
| M1r, M3r | as M1, M3 | as M1, M3 | resumed at rate ν = 0.25/h |

## Licence

The code is under the MIT licence (`LICENSE`). The graph and the result tables are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Citation

This repository is archived at [doi:10.5281/zenodo.25244417](https://doi.org/10.5281/zenodo.25244417)
(release `v0.1`). See `CITATION.cff`.
