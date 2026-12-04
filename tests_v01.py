import torch
from eventnet_v01 import (
    Config,
    compute_training_loss,
    make_dataset,
    make_default_models,
    make_loader,
    move_batch,
    seed_everything,
)


def test_event_optimizer_stability():
    cfg = Config(
        hidden_dim=24,
        batch_size=32,
        top_k=4,
        train_min_steps=8,
        train_max_steps=16,
        test_max_steps=20,
        train_max_hops=8,
        test_max_hops=16,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    seed_everything(cfg.seed)
    ds = make_dataset(256, 1, 8, cfg, seed=321)
    loader = make_loader(ds, cfg.batch_size, True, cfg.device)
    model = make_default_models(cfg)["event_learned"].to(cfg.device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    model.train()

    for step, batch in enumerate(loader):
        if step >= 6:
            break
        batch = move_batch(batch, cfg.device)
        opt.zero_grad(set_to_none=True)
        logits, diag = model(batch, max_steps_override=12, return_aux=True)
        loss, _ = compute_training_loss(logits, diag, batch, cfg)

        assert torch.isfinite(loss), f"loss became non-finite at step {step}"
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"non-finite grad in {name}"

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        assert (
            diag["logical_updates"].mean().item() > 0.0
        ), "router collapsed to zero updates"


def test_seeded_datasets():
    cfg = Config(test_max_hops=8)
    for task in ("reachability", "path_parity"):
        first = make_dataset(8, 1, 5, cfg, seed=123, task=task)
        second = make_dataset(8, 1, 5, cfg, seed=123, task=task)
        for sample, repeated in zip(first, second):
            assert all(
                torch.equal(value, repeated[key]) for key, value in sample.items()
            )
            assert sample["completion_steps"] >= 1


def test_model_forward_and_backward():
    cfg = Config(
        hidden_dim=16,
        top_k=1,
        train_min_steps=6,
        train_max_steps=8,
        test_max_steps=12,
        train_max_hops=5,
        test_max_hops=8,
        batch_size=8,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    seed_everything(cfg.seed)
    ds = make_dataset(32, 1, 5, cfg, seed=123)
    batch = move_batch(next(iter(make_loader(ds, 8, False, cfg.device))), cfg.device)

    for name, model in make_default_models(cfg).items():
        model = model.to(cfg.device)
        model.train()
        runtime = None if name == "fixed_8" else 8
        logits, diag = model(batch, max_steps_override=runtime, return_aux=True)
        assert logits.shape == (8, 2), (name, logits.shape)
        assert torch.isfinite(logits).all(), name
        expected_steps = cfg.train_max_hops if runtime is None else runtime
        assert diag["halt_logits"].shape == (8, expected_steps), name
        assert diag["step_logits"].shape == (8, expected_steps, 2), name

        if name == "event_learned":
            # A tight budget creates competition. Test the classification gradient
            # separately from scheduler regularization.
            answer_loss = torch.nn.functional.cross_entropy(logits, batch["label"])
            gradients = torch.autograd.grad(
                answer_loss, tuple(model.scheduler.parameters()), retain_graph=True
            )
            assert any(
                grad.count_nonzero().item() for grad in gradients
            ), "the scheduler received no classification gradient under competition"
            assert (diag["logical_updates"] <= cfg.top_k * expected_steps).all()

        loss, _ = compute_training_loss(logits, diag, batch, cfg)
        assert torch.isfinite(loss), name
        loss.backward()
        assert all(
            p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
        ), name


def main():
    test_seeded_datasets()
    test_model_forward_and_backward()
    test_event_optimizer_stability()
    print("All V0.1 smoke tests passed.")


if __name__ == "__main__":
    main()
