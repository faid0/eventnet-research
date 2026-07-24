import json
from pathlib import Path

p = Path('EventNet_V02_Colab.ipynb')
nb = json.loads(p.read_text())

def src(c): return ''.join(c.get('source', []))
def setsrc(c, s): c['source'] = s.splitlines(keepends=True)
def find_code(needle):
    for c in nb['cells']:
        if c.get('cell_type') == 'code' and needle in src(c):
            return c
    raise RuntimeError(needle)
def find_md(needle):
    for c in nb['cells']:
        if c.get('cell_type') == 'markdown' and needle in src(c):
            return c
    raise RuntimeError(needle)

# Config: separate EventNet learning rates and slightly more patience.
c = find_code('class Config:')
s = src(c)
s = s.replace('    lr: float = 2e-3\n    weight_decay: float = 1e-5\n',
              '    lr: float = 2e-3\n    event_core_lr_scale: float = 0.50\n    event_scheduler_lr_scale: float = 0.25\n    weight_decay: float = 1e-5\n')
s = s.replace('    early_stopping_patience: int = 2\n', '    early_stopping_patience: int = 3\n')
setsrc(c, s)

# Evaluation: expose CE explicitly.
c = find_code('def evaluate(')
s = src(c)
s = s.replace('    updates = steps = cand = comp = target_hits = 0.0\n',
              '    updates = steps = cand = comp = target_hits = 0.0\n    ce_sum = 0.0\n')
s = s.replace('        pred = logits.argmax(dim=-1)\n',
              '        pred = logits.argmax(dim=-1)\n        ce_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()\n')
s = s.replace('        "accuracy": correct / max(total, 1),\n',
              '        "accuracy": correct / max(total, 1),\n        "cross_entropy": ce_sum / max(total, 1),\n')

# Training: explicit train metrics, stable Event runtime, lower Event scheduler LR.
start = s.index('def train_model(')
end = s.index('\n\n@torch.no_grad()\ndef benchmark_latency', start)
old = s[start:end]
new = '''def train_model(\n    model: nn.Module,\n    train_loader: DataLoader,\n    val_loader: DataLoader,\n    cfg: Config,\n    epochs: int,\n    verbose: bool = True,\n) -> Tuple[nn.Module, List[Dict[str, float]]]:\n    model = model.to(cfg.device)\n\n    if isinstance(model, EventFrontier):\n        scheduler_params = list(model.scheduler.parameters())\n        scheduler_ids = {id(p) for p in scheduler_params}\n        core_params = [p for p in model.parameters() if id(p) not in scheduler_ids]\n        opt = torch.optim.AdamW([\n            {"params": core_params, "lr": cfg.lr * cfg.event_core_lr_scale},\n            {"params": scheduler_params, "lr": cfg.lr * cfg.event_scheduler_lr_scale},\n        ], weight_decay=cfg.weight_decay)\n    else:\n        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)\n\n    best_score = -1e9\n    best_state = None\n    best_epoch = 0\n    stale_epochs = 0\n    history: List[Dict[str, float]] = []\n    runtime_rng = random.Random(cfg.seed + 991)\n\n    for epoch in range(1, epochs + 1):\n        model.train()\n        total_loss = 0.0\n        total = 0\n        train_correct = 0\n\n        for batch in train_loader:\n            batch = move_batch(batch, cfg.device)\n            opt.zero_grad(set_to_none=True)\n\n            # Dense adaptive keeps random-runtime training. EventNet does not:\n            # its frontier already determines how much computation is needed, and\n            # random truncation injects avoidable label/routing noise.\n            if isinstance(model, FixedDense):\n                runtime = None\n            elif isinstance(model, EventFrontier):\n                runtime = cfg.train_max_steps\n            else:\n                runtime = runtime_rng.randint(cfg.train_min_steps, cfg.train_max_steps)\n\n            logits, diag = model(batch, runtime, return_aux=True)\n            loss = compute_loss(model, logits, diag, batch, cfg)\n            if not torch.isfinite(loss):\n                raise RuntimeError(f"Non-finite loss in {type(model).__name__}")\n            loss.backward()\n            for name, p in model.named_parameters():\n                if p.grad is not None and not torch.isfinite(p.grad).all():\n                    raise RuntimeError(f"Non-finite gradient: {type(model).__name__}.{name}")\n            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)\n            opt.step()\n\n            n = batch["label"].numel()\n            total_loss += loss.item() * n\n            total += n\n            train_correct += (logits.argmax(dim=-1) == batch["label"]).sum().item()\n\n        val = evaluate(model, val_loader, cfg, cfg.test_max_steps)\n        row = {\n            "epoch": epoch,\n            "train_objective": total_loss / max(total, 1),\n            "train_accuracy": train_correct / max(total, 1),\n            "val_cross_entropy": val["cross_entropy"],\n            "val_accuracy": val["accuracy"],\n            # Backward-compatible aliases used by older plotting cells.\n            "loss": total_loss / max(total, 1),\n            **val,\n        }\n        history.append(row)\n\n        score = val["accuracy"] - 1e-6 * val["avg_updates"]\n        improved = score > best_score + cfg.early_stopping_min_delta\n        if improved:\n            best_score = score\n            best_epoch = epoch\n            stale_epochs = 0\n            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}\n        else:\n            stale_epochs += 1\n        row["is_best"] = bool(improved)\n        row["best_epoch_so_far"] = best_epoch\n\n        if verbose:\n            print(\n                f"epoch {epoch:02d} "\n                f"train_obj={row['train_objective']:.4f} "\n                f"train_acc={row['train_accuracy']:.4f} | "\n                f"val_ce={row['val_cross_entropy']:.4f} "\n                f"val_acc={row['val_accuracy']:.4f} "\n                f"pos={row['positive_accuracy']:.4f} "\n                f"neg={row['negative_accuracy']:.4f} | "\n                f"updates={row['avg_updates']:.1f} "\n                f"steps={row['avg_steps']:.1f} "\n                f"candidates={row['avg_candidates']:.1f} "\n                f"competition={row['competition_fraction']:.2f} "\n                f"{'* BEST' if improved else ''}"\n            )\n\n        if stale_epochs >= cfg.early_stopping_patience:\n            if verbose:\n                print(f"early stop: no validation improvement for {stale_epochs} epochs; restoring epoch {best_epoch}")\n            break\n\n    if best_state is not None:\n        model.load_state_dict(best_state)\n    if verbose:\n        print(f"selected validation checkpoint: epoch {best_epoch}")\n    return model, history\n'''
s = s[:start] + new + s[end:]
setsrc(c, s)

# Make training-history plots explicit.
c = find_code('fig = plt.figure(figsize=(8, 5))')
s = src(c)
if '## 11. Training histories' in src(find_md('## 11. Training histories')):
    s = s.replace('ax.plot(h["epoch"], h["loss"], marker="o", label=name)',
                  'ax.plot(h["epoch"], h["train_objective"], marker="o", label=name)')
    s = s.replace('ax.set_ylabel("Training loss")', 'ax.set_ylabel("Training objective")')
    s = s.replace('ax.set_title("Training loss")', 'ax.set_title("Training objective")')
    s = s.replace('ax.plot(h["epoch"], h["accuracy"], marker="o", label=name)',
                  'ax.plot(h["epoch"], h["val_accuracy"], marker="o", label=name)')
setsrc(c, s)

# Make test timing unmistakable.
c = find_code('id_test_rows = []')
s = src(c)
s = 'print("HELD-OUT ID TEST — evaluated only after validation-based checkpoint selection")\n' + s
setsrc(c, s)

md = find_md('## 10. Held-out in-distribution test')
setsrc(md, '''## 10. Held-out in-distribution test\n\nThis set is **not evaluated during training**. That is intentional: looking at test performance every epoch would leak test information into model development. Training prints train + validation metrics every epoch; this held-out test is evaluated once after validation has selected the checkpoint.\n''')

# Add short training-stability note.
md = find_md('## 5. Losses, training, evaluation, and latency')
setsrc(md, src(md) + '''\n\n### Training stability\n\nDense adaptive keeps random-runtime training. EventNet uses the full training budget and stops naturally when its frontier is exhausted. Randomly truncating EventNet at different budgets was removed because it can turn an otherwise solvable example into inconsistent routing supervision. EventNet also uses a smaller learning rate for the scheduler than for its recurrent core, because small scheduler-score changes can abruptly change the hard top-k route.\n''')

# Compile every code cell before writing.
for i, c in enumerate(nb['cells']):
    if c.get('cell_type') == 'code':
        compile(src(c), f'<cell {i}>', 'exec')
p.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
print('patched', len(nb['cells']), 'cells')
