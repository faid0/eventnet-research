import base64
import json
import os
import urllib.request

repo = os.environ["REPO"]
branch = os.environ["BRANCH"]
token = os.environ["GH_TOKEN"]
headers = {
    "Authorization": f"Bearer {token}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
}
path = "EventNet_V02_Colab.ipynb"


def request_json(url, data=None, method=None):
    req = urllib.request.Request(url, data=data, method=method, headers=headers if data is None else {**headers, "Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


current = request_json(f"https://api.github.com/repos/{repo}/contents/{path}?ref={branch}")
nb = json.loads(base64.b64decode(current["content"]))
assert len(nb["cells"]) == 37


def text(cell):
    return "".join(cell.get("source", []))


def set_text(cell, value):
    cell["source"] = value.splitlines(keepends=True)


def code_cell(needle):
    return next(c for c in nb["cells"] if c.get("cell_type") == "code" and needle in text(c))


def md_cell(needle):
    return next(c for c in nb["cells"] if c.get("cell_type") == "markdown" and needle in text(c))


# Config: early stopping.
c = code_cell("class Config:")
s = text(c)
s = s.replace(
    "    grad_clip: float = 1.0\n    batch_size: int = 64\n",
    "    grad_clip: float = 1.0\n    batch_size: int = 64\n    early_stopping_patience: int = 2\n    early_stopping_min_delta: float = 1e-4\n",
)
set_text(c, s)

# Training: keep best validation checkpoint and stop after no improvement.
c = code_cell("def train_model(")
s = text(c)
s = s.replace(
    "    best_state = None\n    history: List[Dict[str, float]] = []\n",
    "    best_state = None\n    best_epoch = 0\n    stale_epochs = 0\n    history: List[Dict[str, float]] = []\n",
)
s = s.replace(
    "        if score > best_score:\n            best_score = score\n            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}\n",
    "        improved = score > best_score + cfg.early_stopping_min_delta\n        if improved:\n            best_score = score\n            best_epoch = epoch\n            stale_epochs = 0\n            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}\n        else:\n            stale_epochs += 1\n        row[\"is_best\"] = bool(improved)\n        row[\"best_epoch_so_far\"] = best_epoch\n",
)
s = s.replace(
    "                f\"competition={row['competition_fraction']:.2f}\"\n            )\n\n    if best_state is not None:\n",
    "                f\"competition={row['competition_fraction']:.2f} \"\n                f\"{'* BEST' if improved else ''}\"\n            )\n\n        if stale_epochs >= cfg.early_stopping_patience:\n            if verbose:\n                print(f\"early stop: no validation improvement for {stale_epochs} epochs; restoring epoch {best_epoch}\")\n            break\n\n    if best_state is not None:\n",
)
s = s.replace(
    "    return model, history\n",
    "    if verbose:\n        print(f\"selected validation checkpoint: epoch {best_epoch}\")\n    return model, history\n",
    1,
)
set_text(c, s)

# Experiment sizes and replication seeds.
c = code_cell("QUICK_MODE = True")
s = text(c)
s = s.replace("    VAL_SAMPLES = 700\n    EVAL_SAMPLES_PER_GRID = 300\n", "    VAL_SAMPLES = 700\n    TEST_SAMPLES = 700\n    EVAL_SAMPLES_PER_GRID = 300\n")
s = s.replace("    VAL_SAMPLES = 1_500\n    EVAL_SAMPLES_PER_GRID = 800\n", "    VAL_SAMPLES = 1_500\n    TEST_SAMPLES = 1_500\n    EVAL_SAMPLES_PER_GRID = 800\n")
s += "\nRUN_MULTI_SEED = True\nMULTI_SEEDS = [1, 7] if QUICK_MODE else [1, 7, 19, 42, 73]\nprint(\"multi-seed replication:\", MULTI_SEEDS if RUN_MULTI_SEED else \"disabled\")\n"
set_text(c, s)

# Explicit train / validation / held-out ID test.
md = md_cell("## 8. Generate data and audit obvious label leakage")
set_text(md, text(md) + "\n\n### Data protocol\n\n- **Train:** gradient updates only.\n- **Validation:** checkpoint selection and early stopping only.\n- **ID test:** held-out 6×6–8×8 mazes, evaluated only after model selection.\n- **OOD test:** held-out 10×10 and 12×12 mazes, never used for checkpoint selection.\n")
c = code_cell("train_ds = MazeDataset(")
s = text(c)
anchor = "val_ds = MazeDataset(\n    VAL_SAMPLES,\n    cfg.train_grid_min,\n    cfg.train_grid_max,\n    cfg,\n    seed=102,\n)\n\n"
s = s.replace(anchor, anchor + "test_ds = MazeDataset(\n    TEST_SAMPLES,\n    cfg.train_grid_min,\n    cfg.train_grid_max,\n    cfg,\n    seed=103,\n)\n\n")
s = s.replace("val_loader = make_loader(val_ds, cfg.batch_size, False, cfg.device)\n", "val_loader = make_loader(val_ds, cfg.batch_size, False, cfg.device)\ntest_loader = make_loader(test_ds, cfg.batch_size, False, cfg.device)\n")
set_text(c, s)

# Held-out ID test section.
train_idx = next(i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code" and "models = make_models(cfg)" in text(c))
id_md = {"cell_type": "markdown", "metadata": {}, "source": ["## 10. Held-out in-distribution test\n", "\n", "This set is not used for gradients, checkpoint selection, or early stopping.\n"]}
id_code = """id_test_rows = []
for name, model in trained.items():
    override = None if name == "fixed_dense" else cfg.test_max_steps
    id_test_rows.append({"model": name, **evaluate(model, test_loader, cfg, override)})
id_test_results = pd.DataFrame(id_test_rows)
id_test_results.to_csv(OUT / "id_test_results.csv", index=False)
display(id_test_results)
"""
id_cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": id_code.splitlines(keepends=True)}
nb["cells"][train_idx + 1:train_idx + 1] = [id_md, id_cell]

# Renumber headings.
replacements = {
    "## 10. Training histories": "## 11. Training histories",
    "## 11. OOD grid-size extrapolation": "## 12. OOD grid-size extrapolation",
    "## 12. Main plots": "## 13. Main plots",
    "## 13. Critical scheduler audit": "## 14. Critical scheduler audit",
    "## 14. Top-k audit": "## 15. Top-k audit",
    "## 15. Dense-halting audit": "## 16. Dense-halting audit",
    "## 16. Wall-clock latency": "## 18. Wall-clock latency",
    "## 17. Save everything and download one ZIP": "## 19. Save everything and download one ZIP",
}
for cell in nb["cells"]:
    if cell.get("cell_type") == "markdown":
        s = text(cell)
        for a, b in replacements.items():
            s = s.replace(a, b)
        set_text(cell, s)

# Explain candidates and competition.
md = md_cell("## 14. Critical scheduler audit")
set_text(md, """## 14. Critical scheduler audit

### What candidates and competition mean

At each EventNet step, **candidates** are frontier nodes that are currently awake and eligible to receive an update: their event priority passes the threshold and they have not been exhausted.

If `candidate_count <= top_k`, every eligible node can run and routing quality barely matters. **Competition** is a step with `candidate_count > top_k`; the scheduler must rank the candidates and choose only a subset.

- `avg_candidates`: mean eligible frontier nodes per active search step.
- `competition_fraction`: fraction of active search steps where `candidate_count > top_k`.

A learned scheduler is only meaningfully tested when competition is common.

Same trained EventNet weights, same test data, different routing policy.
""")

# Multi-seed replication section.
latency_idx = next(i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "markdown" and "## 18. Wall-clock latency" in text(c))
ms_md = """## 17. Multi-seed replication

A single seed is only a hypothesis generator. Full mode repeats the core experiment for seeds `[1, 7, 19, 42, 73]`; quick mode uses two seeds as a smoke test.

Each seed gets independent train, validation, ID-test, and OOD-test datasets. We train dense adaptive, EventNet `k=2`, and EventNet `k=4`. The `k=4` weights are additionally evaluated with random and all-active routing. Only validation selects checkpoints; all reported replication metrics come from untouched test sets.
"""
ms_code = r'''multiseed_raw = []
if RUN_MULTI_SEED:
    for rep_seed in MULTI_SEEDS:
        print("\n" + "#" * 100)
        print("MULTI-SEED REPLICATION:", rep_seed)
        rep_cfg = copy.deepcopy(cfg)
        rep_cfg.seed = rep_seed
        rep_train = MazeDataset(TRAIN_SAMPLES, rep_cfg.train_grid_min, rep_cfg.train_grid_max, rep_cfg, seed=10_000 + 100 * rep_seed + 1)
        rep_val = MazeDataset(VAL_SAMPLES, rep_cfg.train_grid_min, rep_cfg.train_grid_max, rep_cfg, seed=10_000 + 100 * rep_seed + 2)
        rep_test = MazeDataset(TEST_SAMPLES, rep_cfg.train_grid_min, rep_cfg.train_grid_max, rep_cfg, seed=10_000 + 100 * rep_seed + 3)
        rep_train_loader = make_loader(rep_train, rep_cfg.batch_size, True, rep_cfg.device)
        rep_val_loader = make_loader(rep_val, rep_cfg.batch_size, False, rep_cfg.device)
        rep_test_loader = make_loader(rep_test, rep_cfg.batch_size, False, rep_cfg.device)
        rep_ood = {}
        for g in [10, 12]:
            ds = MazeDataset(EVAL_SAMPLES_PER_GRID, g, g, rep_cfg, seed=20_000 + 100 * rep_seed + g, exact_grid=g)
            rep_ood[g] = make_loader(ds, rep_cfg.batch_size, False, rep_cfg.device)

        def record(label, model, split, grid_size, loader, routing=None):
            if isinstance(model, EventFrontier) and routing is not None:
                model.mode = routing
                torch.manual_seed(30_000 + 100 * rep_seed + grid_size)
            metrics = evaluate(model, loader, rep_cfg, rep_cfg.test_max_steps)
            multiseed_raw.append({"seed": rep_seed, "model": label, "split": split, "grid_size": grid_size, **metrics})

        seed_everything(rep_seed * 100 + 1)
        dense = DenseAdaptive(rep_cfg)
        dense, _ = train_model(dense, rep_train_loader, rep_val_loader, rep_cfg, EPOCHS, verbose=False)
        record("dense_adaptive", dense, "id_test", 0, rep_test_loader)
        for g, ld in rep_ood.items(): record("dense_adaptive", dense, "ood_test", g, ld)
        del dense
        if torch.cuda.is_available(): torch.cuda.empty_cache()

        rep_cfg2 = copy.deepcopy(rep_cfg); rep_cfg2.top_k = 2
        seed_everything(rep_seed * 100 + 2)
        event2 = EventFrontier(rep_cfg2)
        event2, _ = train_model(event2, rep_train_loader, rep_val_loader, rep_cfg2, EPOCHS, verbose=False)
        record("event_learned_k2", event2, "id_test", 0, rep_test_loader, "learned")
        for g, ld in rep_ood.items(): record("event_learned_k2", event2, "ood_test", g, ld, "learned")
        del event2
        if torch.cuda.is_available(): torch.cuda.empty_cache()

        rep_cfg4 = copy.deepcopy(rep_cfg); rep_cfg4.top_k = 4
        seed_everything(rep_seed * 100 + 4)
        event4 = EventFrontier(rep_cfg4)
        event4, _ = train_model(event4, rep_train_loader, rep_val_loader, rep_cfg4, EPOCHS, verbose=False)
        for routing, label in [("learned", "event_learned_k4"), ("random", "event_random_k4"), ("all_active", "event_all_active")]:
            record(label, event4, "id_test", 0, rep_test_loader, routing)
            for g, ld in rep_ood.items(): record(label, event4, "ood_test", g, ld, routing)
        del event4
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    multiseed_raw = pd.DataFrame(multiseed_raw)
    multiseed_raw.to_csv(OUT / "multiseed_raw.csv", index=False)
    cols = ["accuracy", "positive_accuracy", "negative_accuracy", "avg_updates", "avg_steps", "avg_candidates", "competition_fraction"]
    multiseed_summary = multiseed_raw.groupby(["model", "split", "grid_size"])[cols].agg(["mean", "std"]).reset_index()
    multiseed_summary.columns = ["_".join(str(x) for x in col if str(x)) if isinstance(col, tuple) else str(col) for col in multiseed_summary.columns]
    multiseed_summary.to_csv(OUT / "multiseed_summary.csv", index=False)
    display(multiseed_summary)
else:
    multiseed_raw = pd.DataFrame()
    multiseed_summary = pd.DataFrame()
'''
nb["cells"][latency_idx:latency_idx] = [
    {"cell_type": "markdown", "metadata": {}, "source": ms_md.splitlines(keepends=True)},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ms_code.splitlines(keepends=True)},
]

# Latency is informational only.
md = md_cell("## 18. Wall-clock latency")
set_text(md, "## 18. Wall-clock latency — diagnostic only\n\nGPU speed is not a V0.2 success criterion. The research question is whether learned selective computation can work and generalize. This benchmark remains only as engineering context for later implementation/kernel work.\n")

# Export new tables in summary; ZIP already contains all OUT files automatically.
c = code_cell("# Checkpoints")
s = text(c)
s = s.replace('summary.append("\\n\\nEXTRAPOLATION\\n" + results.to_string(index=False))\n', 'summary.append("\\n\\nID TEST\\n" + id_test_results.to_string(index=False))\nsummary.append("\\n\\nEXTRAPOLATION\\n" + results.to_string(index=False))\n')
s = s.replace('summary.append("\\n\\nLATENCY\\n" + latency.to_string(index=False))\n', 'summary.append("\\n\\nLATENCY (DIAGNOSTIC ONLY)\\n" + latency.to_string(index=False))\nif not multiseed_summary.empty:\n    summary.append("\\n\\nMULTI-SEED SUMMARY\\n" + multiseed_summary.to_string(index=False))\n')
set_text(c, s)

# Full syntactic validation.
for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") == "code":
        compile(text(cell), f"<cell {i}>", "exec")
assert len(nb["cells"]) == 41

out = (json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode()
payload = json.dumps({
    "message": "Add train-val-test protocol, early stopping, and multi-seed replication",
    "content": base64.b64encode(out).decode(),
    "sha": current["sha"],
    "branch": branch,
}).encode()
result = request_json(f"https://api.github.com/repos/{repo}/contents/{path}", data=payload, method="PUT")
print("patched", result["content"]["sha"], "cells", len(nb["cells"]))
