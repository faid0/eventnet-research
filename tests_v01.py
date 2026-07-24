import torch
from eventnet_v01 import Config, make_dataset, make_default_models, make_loader, move_batch, compute_training_loss


def main():
    cfg = Config(
        hidden_dim=16,
        top_k=3,
        train_min_steps=6,
        train_max_steps=8,
        test_max_steps=12,
        train_max_hops=5,
        test_max_hops=8,
        batch_size=8,
        device="cpu",
    )
    ds = make_dataset(32, 1, 5, cfg, seed=123)
    batch = move_batch(next(iter(make_loader(ds, 8, False, "cpu"))), "cpu")

    for name, model in make_default_models(cfg).items():
        model.train()
        runtime = None if name == "fixed_8" else 8
        logits, diag = model(batch, max_steps_override=runtime, return_aux=True)
        assert logits.shape == (8, 2), (name, logits.shape)
        assert torch.isfinite(logits).all(), name
        assert "halt_logits" in diag
        loss, _ = compute_training_loss(logits, diag, batch, cfg)
        loss.backward()
        assert torch.isfinite(loss), name

        if name == "event_learned":
            sched_grad = sum(
                float(p.grad.abs().sum())
                for p in model.scheduler.parameters()
                if p.grad is not None
            )
            assert sched_grad > 0.0, "scheduler received no task gradient"
            assert (diag["logical_updates"] <= cfg.top_k * 8 + 1e-6).all()

    assert (batch["completion_steps"] >= 1).all()
    print("All V0.1 smoke tests passed.")


if __name__ == "__main__":
    main()
