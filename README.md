# EventNet V0.1

Research prototype for selective recurrent/event-driven computation on variable-depth graph tasks.

## Current Colab workflow

The current simple inline-code notebook is:

- `EventNet_V01_Colab.ipynb`

The audited package is:

- `EventNet_V01_Audited_Colab.zip`

The audited package contains `EventNet_V01_Colab_audited.ipynb`, which adds:

- scheduler ablation: learned vs priority-only vs random routing;
- dense halting ablation: learned halting vs forced full 64-step computation;
- CSV export for main results and audits;
- PNG plots;
- training-history CSVs;
- model checkpoints;
- `config.json` and `summary.txt`;
- automatic creation/download of `eventnet_v01_results.zip` after a run.

For the serious comparison, set:

```python
QUICK_MODE = False
```

Run the notebook top-to-bottom. At the end, send back the generated `eventnet_v01_results.zip`; it contains everything needed to inspect the run without copying notebook output manually.

## Why the audit matters

The original reachability benchmark strongly favors event-driven frontier propagation. On a mostly chain-shaped graph, updating one node naturally wakes its outgoing neighbor, and `top_k=6` often leaves the learned scheduler with little real choice.

Therefore the current strong long-depth result should be interpreted primarily as evidence for **sparse event-driven recurrent propagation**, not yet as proof that the learned scheduler itself is superior.

The scheduler and dense-halting audits are intended to separate those effects.

## Main models

- `fixed_8`: fixed-depth dense recurrent baseline.
- `dense_adaptive`: dense recurrent model with learned halting.
- `event_learned`: sparse event-driven recurrent model with a learned scheduler.

## Important implementation detail

Logical update counts are architectural measurements, not equivalent GPU FLOPs. Message construction and scheduler scoring are still dense in V0.1, so wall-clock optimization is a later engineering stage.

## Next research gate

Before adding plastic weights or continual learning, the model should survive a harder benchmark with many simultaneous candidate nodes, decoy branches, cycles, and alternative routes. That benchmark will test whether learned routing really decides **where computation is worth spending** rather than simply propagating an event down a chain.
