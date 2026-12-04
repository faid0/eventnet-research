# EventNet — Event-Driven Adaptive Neural Computation

EventNet is an independent, exploratory machine learning project. I started it to see whether a recurrent network could learn **where to update its state and when to stop**. Graph reachability provides a controlled setting for that question because examples can require different numbers of propagation steps, and the same graph can contain several places worth updating next. The longer-term motivation is to understand whether selective computation could support more capable reasoning or reduce computational cost.

## How it works

Each graph node has a hidden state. A shared, leaky GRU update combines that state with node features and messages aggregated from adjacent nodes. A classifier reads the target node's state. In dense recurrence, every valid node of a live example updates at each step. EventNet starts at the source, maintains a set of eligible nodes, and uses a top-k scheduler to decide which hidden states to update. The two versions use different rules for generating new events and ending inference.

```mermaid
flowchart LR
    M["Aggregate graph messages"] --> D["Dense update of all live, valid nodes"]
    M --> E["Event-driven ranking and up to k updates"]
    D --> R["Read target state and check stopping rule"]
    E --> F["Wake neighboring nodes"]
    F --> R
    R -->|Continue| M
```

In training, the learned router uses hard top-k choices in the forward pass and a continuous surrogate in the backward pass. **Logical updates** count the node states selected for an update. Message aggregation and scheduler scoring still use dense tensors, and several paths compute a recurrent proposal for every node. The counts measure the algorithm's update budget. Hardware FLOPs, memory use and wall-clock latency require separate measurements.

## Experiments

### V0.1 · Directed chains

V0.1 trains on chain lengths 1–8 and evaluates freshly generated graphs up to length 32. It compares an eight-step dense baseline, dense recurrence with learned halting, and event-driven recurrence in which changes to a selected node's state wake its outgoing neighbors. The [standalone V0.1 notebook](notebooks/EventNet_V01_Colab.ipynb) swaps learned, priority-only and random scores on the same weights, sweeps top-k, and tests the dense adaptive model with a full 64-step budget. The [command-line implementation](run_v01.py) also supports path parity and has its own halting and latency diagnostics.

The reachability task has a narrow frontier by construction. In the default source-only, forward propagation setting, there is at most one advancing chain node plus four distractors. All eligible nodes fit the default `top_k=6` budget. A comparison with dense recurrence therefore mixes propagation and stopping effects and cannot establish a benefit from the learned ranking.

### V0.2 · Randomized grid mazes

The [V0.2 notebook](notebooks/EventNet_V02_Colab.ipynb) uses permuted, four-neighbor maze graphs with balanced reachable and unreachable pairs. It generates separate training, validation and held-out test sets on 6×6 through 8×8 grids, selects checkpoints on validation, and evaluates extrapolation on 10×10 and 12×12 grids. The event model expands each node at most once and can stop at an empty frontier or, during inference, after expanding the target. Dense adaptive recurrence uses a learned completion head.

An eligible frontier larger than `k` creates **routing competition**. The notebook measures how often that happens and compares learned, `priority`, random and all-active routing on shared weights. It also includes a top-k sweep, a full-budget dense halting control, multi-seed replication, and a separate forward-pass latency diagnostic. In the current code, `priority` uses event priority for eligibility and passes tied scores to top-k selection.

### Evidence and status

The repository contains no verified benchmark results for either version. The current notebooks and archived V0.1 notebook have empty output cells. The V0.2 framework implements the main comparisons, routing and halting audits, replication, and timing protocol. Completion and empirical results for those studies remain unverified. The V0.1 frontier bound is a property of the generator and event rules.

This is a research snapshot. If I revisit it, I would start by checking for generator shortcuts and comparing routing policies trained under matched budgets. A separate systems study could ask whether the logical update savings carry over to actual hardware.

## Run locally

The code uses PyTorch, pandas and Matplotlib. The package floors are in [requirements.txt](requirements.txt). The CPU smoke tests ran on Linux with Python 3.12.3 and PyTorch 2.2.2 and 2.7.1. The model code automatically selects CUDA when PyTorch reports it available. CUDA execution and hosted Colab were outside this validation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests_v01.py
```

On Linux, you can install the CPU-only PyTorch wheel first with `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`. For CUDA, select the wheel for your platform and driver using the [PyTorch installation guide](https://docs.pytorch.org/get-started/).

```bash
python eventnet_v01.py                     # Small, one-epoch CPU demonstration
python run_v01.py --help
python run_v01.py --quick --output outputs_v01/quick
python run_v01.py --output outputs_v01/full
```

The last two commands train all three models. Quick mode uses 7,000 training examples and 7 epochs per model. The full preset uses 30,000 examples and 14 epochs. `--epochs` changes the epoch limit and retains the selected preset's data sizes. The default `outputs_v01/` contains model checkpoints, configuration, per-model histories, evaluation and latency CSVs, and plots.

## Run in Google Colab

Upload either [V0.1](notebooks/EventNet_V01_Colab.ipynb) or [V0.2](notebooks/EventNet_V02_Colab.ipynb) to Colab. Each notebook contains its own implementation and uses the runtime's PyTorch, pandas and Matplotlib. Run through **Scheduler stability check** for a lightweight check. To run the experiment, set `QUICK_MODE` in **Experiment settings** and continue in order from a fresh runtime. V0.2 enables `RUN_MULTI_SEED` in both presets. Setting it to `False` skips the additional replication runs.

Each notebook writes to a fresh `run-*/` directory under `/content/eventnet_v01_outputs/` or `/content/eventnet_v02_results/`. A local notebook session uses the same directory names under its working directory. The final cell bundles the files inside `artifacts/` into a ZIP beside that folder.

## Repository map

| Path | Contents |
| --- | --- |
| [`eventnet_v01.py`](eventnet_v01.py) | Importable V0.1 data, models and training helpers |
| [`run_v01.py`](run_v01.py) and [`tests_v01.py`](tests_v01.py) | V0.1 command-line experiment and smoke tests |
| [`notebooks/`](notebooks/) | Standalone Colab workflows for both versions |
| [`notebooks/archive/`](notebooks/archive/) | Original V0.1 audited Colab package |
| [`docs/experiments.md`](docs/experiments.md) | Presets, methodology, artifact provenance and interpretation |
