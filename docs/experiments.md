# EventNet experiment notes

## What is available

The repository contains runnable experiment code and an archived V0.1 notebook. Both current notebooks and the archived notebook have empty output cells. The available Git history also contains notebook assembly fragments, temporary patch scripts and workflows, and earlier qualitative notes. The notes mention promising long-depth V0.1 propagation and early dense halting, but provide no run manifest, tables, plots or checkpoints that tie those observations to a specific implementation and configuration. There are no verified numerical benchmark findings or hardware timings to report.

The V0.1 depth sweep, scheduler and halting audits, top-k sweep, command-line parity run and timing all have code. The V0.2 single-seed comparisons, held-out tests, ablations, latency diagnostic and multi-seed replication also have code. Their research runs and outcomes remain unverified. Local smoke tests exercise the implementation at small scale.

## Presets and entry points

| Workflow | Mode | Train / validation / ID test | Examples per sweep point | Epochs per model | Hidden size / batch |
| --- | --- | --- | ---: | ---: | --- |
| [V0.1 CLI](../run_v01.py) | `--quick` | 7,000 / 1,200 / — | 500 | 7 | 48 / 128 |
| V0.1 CLI | default | 30,000 / 4,000 / — | 1,500 | 14 | 64 / 192 |
| [V0.1 Colab](../notebooks/EventNet_V01_Colab.ipynb) | quick | 6,000 / 1,000 / — | 400 | 6 | 48 / 128 |
| V0.1 Colab | full | 30,000 / 4,000 / — | 1,500 | 15 | 64 / 192 |
| [V0.2 Colab](../notebooks/EventNet_V02_Colab.ipynb) | quick | 3,500 / 700 / 700 | 300 | up to 5 | 48 / 64 |
| V0.2 Colab | full | 10,000 / 1,500 / 1,500 | 800 | up to 10 | 64 / 64 |

Quick presets still train multiple models and run evaluation sweeps. For lightweight validation, run `python tests_v01.py`, use the small CPU demonstration in `python eventnet_v01.py`, or stop an active notebook after its **Scheduler stability check**. Choose a fresh CLI `--output` directory per benchmark, because repeated invocations can overwrite files. Each current notebook creates a fresh run directory. CPU execution is supported. A CUDA-enabled runtime is selected automatically when available, and results can vary by PyTorch version, device and seed.

The following trainable parameter counts come from model initialization. The fixed and adaptive dense baselines have identical counts within a workflow. Some of these parameters, such as the V0.2 event model's completion head, do not receive a training gradient in the corresponding experiment.

| Workflow | Quick dense / event | Full dense / event |
| --- | ---: | ---: |
| V0.1 CLI | 31,203 / 39,556 | 54,915 / 69,636 |
| V0.1 Colab | 31,203 / 38,404 | 54,915 / 67,588 |
| V0.2 Colab | 32,163 / 40,756 | 56,195 / 71,236 |

## V0.1 · Directed chains

### Data and comparisons

The generator permutes a directed chain and adds four distractor nodes. Distractors can receive branches and connect to each other, with no route back into the chain. Reachability negatives reverse one chain edge. The CLI additionally implements `--task path_parity` on unbroken chains. Both use separate seeds 101 and 102 for training and validation, with hops sampled from 1–8. The main evaluation uses seed `1000 + hops` on exact depths `1, 2, 4, 6, 8, 10, 12, 16, 24, 32`. The depths above 8 show size and path-length shift together.

The fixed dense baseline runs eight steps in the main preset. The adaptive dense model learns a separate completion head and uses threshold and patience at evaluation. CLI dynamic models train for a random 8–32 steps per batch and can evaluate for up to 64. The CLI event model propagates priorities from the magnitude of state changes. It stops on quiescence, learned completion or the runtime cap. The CLI compares standard halting against a fixed runtime for dense adaptive and against quiescence alone for event-driven recurrence. Its CSV labels the standard evaluation `learned` for all three models, including the fixed eight-step baseline.

The V0.1 Colab notebook is a separate implementation of the chain benchmark. It uses a different distractor edge probability and draw order, a smaller scheduler with a sigmoid straight-through surrogate, a training runtime of 8–24 steps for the adaptive models, and validation accuracy alone for checkpoint selection. Its event model trains a completion head for the auxiliary loss but stops inference after the whole batch becomes quiet or the limit is reached. The CLI uses per-example quiescence, a softmax-based scheduler surrogate, and checkpoint selection by validation accuracy minus `1e-5 × mean logical updates`. Weights, histories and reported step counts belong to their specific implementation.

The notebook compares learned, priority-only and random scores at depths 8, 16, 24 and 32. The random branch retains the event-priority bias. The dense ablation compares learned stopping with 64 steps on the same weights, and the top-k audit tries `1, 2, 4, 6, 8, 12`. These comparisons measure inference-time sensitivity on weights trained using the primary policy.

### What the benchmark can resolve

- **Propagation.** Source-only forward events can wake at most one advancing chain node plus the four distractors. Under the default `top_k=6`, the scheduler can update every eligible node, so routing comparisons at that budget provide little evidence about ranking. A difference versus dense recurrence can reflect the structural bias toward source-connected paths.
- **Halting.** Completion supervision uses one plus the farthest source-reachable graph distance, with an additional margin for the halt target. This is a graph-derived training signal. Quiescence or a reliable-looking halt score can still end a rollout before a useful answer. The full-budget dense control can help diagnose premature learned stopping.
- **Parity.** At an exact evaluation depth, the parity target is constant. The number of valid nodes also encodes chain length because the distractor count is fixed. Accuracy at a single depth is weak evidence that the recurrent core learned to count along a path.
- **Logical versus physical work.** The CLI event inference path gathers the top-k rows before the local GRU proposal. Message aggregation, scoring, event propagation and some readouts remain dense. CLI training and standalone notebook inference also form dense recurrent proposals before selecting which states to change.

### Historical package

[`EventNet_V01_Audited_Colab.zip`](../notebooks/archive/EventNet_V01_Audited_Colab.zip) is the original package, preserved byte-for-byte. It contains one self-contained notebook with the depth sweep, scheduler comparison, dense-halting audit and export code. It predates the standalone top-k audit and has its own per-example quiescence and score clipping details. The historical notebook targets Colab's `/content` paths and clears its prior output directory before running. The current standalone notebook is the entry point for a routine V0.1 Colab run.

## V0.2 · Grid mazes

### Generation and split protocol

Each maze becomes an undirected, four-neighbor graph of open cells. The generator samples an obstacle fraction from 0.30–0.44, fixes the rounded obstacle count, and rejection-samples the specified reachability label. Labels alternate within each split and breadth-first search verifies them. A minimum source–target Manhattan separation avoids trivially close pairs. Each maze permutes node IDs and supplies source and target indicators, normalized coordinates, and offsets and Manhattan distance to the target. Graph tensors are padded to the largest grid size, including smaller training graphs.

The main train, validation and ID test seeds are 101, 102 and 103 on mixed 6×6 through 8×8 mazes. The fixed-size evaluation uses seed `1000 + grid size` across 6×6, 8×8, 10×10 and 12×12. Only 10×10 and 12×12 are outside the training size range. Early stopping restores the checkpoint selected by validation accuracy minus `1e-6 × mean logical updates`, with three epochs of patience and a minimum score improvement of `1e-4`. The training data audit reports summary statistics for possible shortcuts. Independently seeded splits separate the evaluation from optimization, but the code does not deduplicate equivalent graphs across splits or test for every shortcut left by conditional maze sampling.

### Models, stopping and routing

The fixed dense baseline runs 12 steps. Dense adaptive draws an 8–24 step training budget in quick mode and 8–32 in full mode, with an evaluation cap of 96. It uses intermediate answer supervision and a learned completion head trained against shortest path length on positives or farthest source-reachable distance on negatives, plus offsets from the implementation. The full-budget audit disables that head at inference and uses all 96 steps.

The main event model trains at `k=2` under the full 24- or 32-step training cap. Each selected node goes into a closed set, and only its previously unexpanded neighbors can become candidates. Inference also stops once the target is expanded. Target expansion is graph-derived evidence that a source-to-target path exists. The classifier still predicts from the target state. If the frontier never reaches the target, its state stays at initialization, so the classifier can use the target's input features even when no search state arrives. Routing and stopping comparisons should account for this coupling.

The event loss uses final classification and a small expansion penalty whose gradients pass through the straight-through gate. The forward value of that penalty counts hard expansions. Task and compute gradients reach scheduler scores via a soft surrogate, with no route labels or differentiable graph expansion. Empty rows are excluded from the softmax and the gate sanitizes non-finite scores. The surrogate can saturate and yield weak or zero task gradients on particular examples. The scheduler and event recurrent core also use different learning rates from the dense baselines.

| Routing mode | What it selects |
| --- | --- |
| `learned` | Top-k by learned score plus a log-priority bias |
| `priority` | Top-k among threshold-eligible nodes with tied scores. The actual priority values do not order the candidates |
| `random` | Top-k by random scores |
| `all_active` | Every candidate, without a top-k cap |

The single-seed audit uses one trained checkpoint for all four policies. A separate sensitivity sweep changes its inference budget to `k=1, 2, 4, 8` on 8×8, 10×10 and 12×12 mazes. The notebook reports the mean eligible candidate count and fraction of active steps with more than `k` candidates, averaged per example. All-active competition is measured against the reference `k`, even though all candidates are selected. Score-free top-k, random ranking and all-active routing are inference controls on trained weights. The event model also has extra scheduler parameters, and architectures use different stopping rules, training objectives and effective budgets. These comparisons do not control for all of those factors.

The replication uses seeds `[1, 7]` in quick mode and `[1, 7, 19, 42, 73]` in full mode. Per seed, it generates new train, validation, ID test and larger-grid datasets and separately trains dense adaptive and learned event models at `k=2` and `k=4`. It evaluates the `k=4` weights under learned, random and all-active routing. The notebook exports per-seed rows and means and standard deviations when replication is enabled. Explicit seeds control data generation, initialization and the random routing diagnostics in their respective code paths. The implementation does not require deterministic kernels or guarantee identical results across devices.

### Metrics and caveats

- The historical V0.2 evaluator adds each batch's categorical cross-entropy twice. `cross_entropy` and `val_cross_entropy` are twice the mean cross-entropy. The training objective, accuracy, logical updates and checkpoint selection do not use that double-counted value.
- `positive_target_reach` measures actual target expansion on positive event-model examples. Dense rows emit a zero default because dense models do not expose that diagnostic. The same applies to dense rows for the frontier metrics.
- The latency diagnostic warms up and synchronizes the device as needed, then times forward passes on preloaded batches at the largest grid size. It excludes data generation, loading and transfer to the device. V0.2 uses dense adjacency, message aggregation, scheduler scoring and recurrent proposals, even when logical updates are sparse. A systems comparison would need hardware measurements under matched workloads.
- Feature-only controls, duplicate checks and grouping by difficulty would help assess shortcuts if the experiments are revisited. Separately trained policy controls at comparable budgets and parameter counts would help isolate the value of ranking, especially when competition is sustained.

## Artifacts and provenance

The CLI writes `config.json`, `history_*.csv`, checkpoints, `extrapolation_results.csv`, `latency_results.csv` and plots to the chosen output directory. In the notebooks, the analogous files live under `artifacts/` in each run, with additional audit tables, a text summary and a sibling ZIP. V0.2 also writes the training data audit and sample maze, `id_test_results.csv`, and, when enabled, `multiseed_raw.csv` and `multiseed_summary.csv`. The V0.2 timing table is `latency.csv`.

The exported config describes the model and rollout settings. Preset sample counts, epoch overrides and some replication settings are defined in the entry points. To associate a future ZIP with a run, record the source revision, entry point, preset, overrides, and exact Python, PyTorch and device versions along with the files.
