from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from eventnet_v01 import (
    AdaptiveDenseGNN,
    Config,
    LearnedEventGNN,
    benchmark_latency,
    count_parameters,
    evaluate,
    make_dataset,
    make_default_models,
    make_loader,
    seed_everything,
    train_model,
)


def args_parser():
    p = argparse.ArgumentParser(
        description="Train and evaluate the EventNet V0.1 models."
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="use the smaller training and evaluation preset",
    )
    p.add_argument(
        "--task", choices=["reachability", "path_parity"], default="reachability"
    )
    p.add_argument(
        "--epochs", type=int, default=None, help="override the preset's epoch count"
    )
    p.add_argument(
        "--output",
        default="outputs_v01",
        help="output directory (default: outputs_v01)",
    )
    return p.parse_args()


def eval_with_halt_modes(name, model, loader, cfg):
    rows = []
    normal = evaluate(model, loader, cfg.device, cfg.test_max_steps)
    rows.append({"model": name, "halt_mode": "learned", **normal})

    if isinstance(model, (AdaptiveDenseGNN, LearnedEventGNN)):
        old = model.halt_threshold
        model.halt_threshold = 2.0
        no_learned = evaluate(model, loader, cfg.device, cfg.test_max_steps)
        model.halt_threshold = old
        label = (
            "quiescence_only" if isinstance(model, LearnedEventGNN) else "max_budget"
        )
        rows.append({"model": name, "halt_mode": label, **no_learned})
    return rows


def main():
    args = args_parser()
    seed_everything(7)
    if args.quick:
        train_n, val_n, eval_n, epochs, hidden, batch = 7000, 1200, 500, 7, 48, 128
    else:
        train_n, val_n, eval_n, epochs, hidden, batch = 30000, 4000, 1500, 14, 64, 192
    if args.epochs is not None:
        epochs = args.epochs

    cfg = Config(
        task=args.task,
        hidden_dim=hidden,
        batch_size=batch,
        top_k=6,
        train_min_steps=8,
        train_max_steps=32,
        test_max_steps=64,
        bidirectional_events=False,
        wake_target=False,
    )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str))
    print(json.dumps(asdict(cfg), indent=2, default=str))

    tr = make_dataset(train_n, 1, cfg.train_max_hops, cfg, 101)
    va = make_dataset(val_n, 1, cfg.train_max_hops, cfg, 102)
    trl = make_loader(tr, cfg.batch_size, True, cfg.device)
    val = make_loader(va, cfg.batch_size, False, cfg.device)

    models = make_default_models(cfg)
    trained, histories = {}, {}
    for i, (name, model) in enumerate(models.items()):
        seed_everything(cfg.seed + i)
        print(f"\n=== {name}: {count_parameters(model):,} parameters ===")
        model, hist = train_model(model, trl, val, cfg, epochs=epochs)
        trained[name] = model
        histories[name] = hist
        torch.save(model.state_dict(), out / f"{name}.pt")
        pd.DataFrame(hist).to_csv(out / f"history_{name}.csv", index=False)

    hop_grid = [1, 2, 4, 6, 8, 10, 12, 16, 24, 32]
    rows = []
    for hops in hop_grid:
        ds = make_dataset(eval_n, hops, hops, cfg, 1000 + hops, exact_hops=hops)
        dl = make_loader(ds, cfg.batch_size, False, cfg.device)
        for name, model in trained.items():
            for row in eval_with_halt_modes(name, model, dl, cfg):
                rows.append({"hops": hops, **row})
    results = pd.DataFrame(rows)
    results.to_csv(out / "extrapolation_results.csv", index=False)
    print("\n", results.to_string(index=False))

    primary = results[results.halt_mode == "learned"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, grp in primary.groupby("model"):
        ax.plot(grp.hops, grp.accuracy, marker="o", label=name)
    ax.axvline(cfg.train_max_hops, linestyle="--", alpha=0.5)
    ax.set(
        xlabel="Required reasoning depth",
        ylabel="Accuracy",
        title=f"V0.1 {cfg.task}: extrapolation",
    )
    ax.set_ylim(0.45, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "accuracy_vs_hops.png", dpi=170)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, grp in primary.groupby("model"):
        ax.plot(grp.hops, grp.avg_updates, marker="o", label=name)
    ax.set(
        xlabel="Required reasoning depth",
        ylabel="Logical state updates",
        title="Logical compute",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "updates_vs_hops.png", dpi=170)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, grp in primary.groupby("model"):
        ax.plot(grp.hops, grp.avg_steps, marker="o", label=name)
    ax.set(
        xlabel="Required reasoning depth",
        ylabel="Internal steps",
        title="Adaptive runtime",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "steps_vs_hops.png", dpi=170)

    fig, ax = plt.subplots(figsize=(8, 5))
    for (name, halt_mode), grp in results.groupby(["model", "halt_mode"]):
        if name == "fixed_8":
            continue
        ax.plot(grp.hops, grp.accuracy, marker="o", label=f"{name}/{halt_mode}")
    ax.set(
        xlabel="Required reasoning depth", ylabel="Accuracy", title="Halting diagnosis"
    )
    ax.set_ylim(0.45, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "halting_diagnosis.png", dpi=170)

    ds = make_dataset(max(768, eval_n), 16, 16, cfg, 4444, exact_hops=16)
    dl = make_loader(ds, cfg.batch_size, False, cfg.device)
    lat = []
    for name, model in trained.items():
        m = benchmark_latency(model, dl, cfg.device, cfg.test_max_steps, max_batches=10)
        lat.append({"model": name, **m})
    pd.DataFrame(lat).to_csv(out / "latency_results.csv", index=False)

    torch.save(
        {
            "config": asdict(cfg),
            "models": {k: v.state_dict() for k, v in trained.items()},
            "histories": histories,
        },
        out / "all_models_and_config.pt",
    )
    print("\nSaved:", out.resolve())


if __name__ == "__main__":
    main()
