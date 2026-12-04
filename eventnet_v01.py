"""V0.1 synthetic graph tasks, recurrent models, and experiment helpers."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


@dataclass
class Config:
    seed: int = 7
    task: str = "reachability"
    train_max_hops: int = 8
    test_max_hops: int = 32
    distractors: int = 4

    hidden_dim: int = 64
    top_k: int = 6
    leak: float = 0.65

    # V0.1: train recurrent dynamics for much longer than the observed task depth.
    train_min_steps: int = 8
    train_max_steps: int = 32
    test_max_steps: int = 64
    completion_margin: int = 1

    # Event system.
    event_threshold: float = 1e-3
    event_decay: float = 0.15
    event_gain: float = 1.0
    bidirectional_events: bool = False
    wake_target: bool = (
        False  # source-only is the cleaner default for directed reachability
    )

    # Learned scheduler.
    scheduler_temperature: float = 0.7
    scheduler_event_bias: float = 1.0

    # Learned halting head. This is independent of answer confidence.
    halt_threshold: float = 0.90
    halt_patience: int = 2
    min_halt_steps: int = 2

    # Losses.
    final_loss_weight: float = 1.0
    anytime_loss_weight: float = 0.35
    halt_loss_weight: float = 0.20
    scheduler_entropy_weight: float = 1e-4

    batch_size: int = 192
    lr: float = 2e-3
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def max_nodes(self) -> int:
        return self.test_max_hops + 1 + self.distractors


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _max_reachable_distance(adj: torch.Tensor, source: int, valid_n: int) -> int:
    """Maximum shortest-path distance from source to any reachable node."""
    dist = {source: 0}
    queue = [source]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in torch.nonzero(adj[u, :valid_n], as_tuple=False).flatten().tolist():
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return max(dist.values()) if dist else 0


def _reachable(adj: torch.Tensor, source: int, target: int, valid_n: int) -> bool:
    seen = {source}
    stack = [source]
    while stack:
        u = stack.pop()
        if u == target:
            return True
        for v in torch.nonzero(adj[u, :valid_n], as_tuple=False).flatten().tolist():
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return False


def _build_chain_graph(
    hops: int,
    max_nodes: int,
    distractors: int,
    rng: random.Random,
    break_chain: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Return adj, x, node_mask, source, target for a permuted directed chain."""
    if hops < 1:
        raise ValueError("hops must be >= 1")
    path_n = hops + 1
    valid_n = path_n + distractors
    if valid_n > max_nodes:
        raise ValueError(f"Need {valid_n} nodes, max_nodes={max_nodes}")

    adj_small = torch.zeros(valid_n, valid_n, dtype=torch.uint8)
    break_at = rng.randrange(hops) if break_chain else None
    for i in range(hops):
        if i == break_at:
            adj_small[i + 1, i] = 1
        else:
            adj_small[i, i + 1] = 1

    first_d = path_n
    # Distractors have internal edges and receive branches from the main path, but cannot
    # create an alternate route back into the main chain.
    for u in range(first_d, valid_n):
        for v in range(first_d, valid_n):
            if u != v and rng.random() < 0.18:
                adj_small[u, v] = 1
    for p in range(path_n):
        for d in range(first_d, valid_n):
            if rng.random() < 0.10:
                adj_small[p, d] = 1

    perm = list(range(valid_n))
    rng.shuffle(perm)
    inv = [0] * valid_n
    for new_i, old_i in enumerate(perm):
        inv[old_i] = new_i

    adj_perm = adj_small[perm][:, perm]
    source = inv[0]
    target = inv[hops]

    adj = torch.zeros(max_nodes, max_nodes, dtype=torch.uint8)
    adj[:valid_n, :valid_n] = adj_perm
    node_mask = torch.zeros(max_nodes, dtype=torch.bool)
    node_mask[:valid_n] = True
    x = torch.zeros(max_nodes, 3, dtype=torch.float32)
    x[:valid_n, 2] = 1.0
    x[source, 0] = 1.0
    x[target, 1] = 1.0
    return adj, x, node_mask, source, target


def make_reachability_example(
    hops: int,
    positive: bool,
    max_nodes: int,
    distractors: int,
    rng: random.Random,
) -> Dict[str, torch.Tensor]:
    adj, x, node_mask, source, target = _build_chain_graph(
        hops, max_nodes, distractors, rng, break_chain=not positive
    )
    valid_n = hops + 1 + distractors
    truth = _reachable(adj, source, target, valid_n)
    if truth != positive:
        raise RuntimeError("Generator produced an incorrect reachability label")
    completion_steps = _max_reachable_distance(adj, source, valid_n) + 1
    return {
        "adj": adj,
        "x": x,
        "node_mask": node_mask,
        "source": torch.tensor(source, dtype=torch.long),
        "target": torch.tensor(target, dtype=torch.long),
        "label": torch.tensor(int(positive), dtype=torch.long),
        "hops": torch.tensor(hops, dtype=torch.long),
        "completion_steps": torch.tensor(completion_steps, dtype=torch.long),
    }


def make_path_parity_example(
    hops: int,
    max_nodes: int,
    distractors: int,
    rng: random.Random,
) -> Dict[str, torch.Tensor]:
    """A clean variable-depth benchmark: label is parity of the source->target distance."""
    adj, x, node_mask, source, target = _build_chain_graph(
        hops, max_nodes, distractors, rng, break_chain=False
    )
    completion_steps = _max_reachable_distance(adj, source, hops + 1 + distractors) + 1
    return {
        "adj": adj,
        "x": x,
        "node_mask": node_mask,
        "source": torch.tensor(source, dtype=torch.long),
        "target": torch.tensor(target, dtype=torch.long),
        "label": torch.tensor(hops % 2, dtype=torch.long),
        "hops": torch.tensor(hops, dtype=torch.long),
        "completion_steps": torch.tensor(completion_steps, dtype=torch.long),
    }


class SyntheticGraphDataset(Dataset):
    """Generate and store a seeded split of directed chains with distractors."""

    def __init__(
        self,
        n_samples: int,
        hop_min: int,
        hop_max: int,
        max_nodes: int,
        distractors: int,
        seed: int,
        task: str = "reachability",
        exact_hops: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.samples: List[Dict[str, torch.Tensor]] = []
        rng = random.Random(seed)
        for _ in range(n_samples):
            hops = (
                exact_hops if exact_hops is not None else rng.randint(hop_min, hop_max)
            )
            if task == "reachability":
                positive = bool(rng.getrandbits(1))
                ex = make_reachability_example(
                    hops, positive, max_nodes, distractors, rng
                )
            elif task == "path_parity":
                ex = make_path_parity_example(hops, max_nodes, distractors, rng)
            else:
                raise ValueError(f"Unknown task: {task}")
            self.samples.append(ex)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


# Backwards-compatible alias used by V0 notebooks.
ReachabilityDataset = SyntheticGraphDataset


def move_batch(batch: Dict[str, torch.Tensor], device: str) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


class SharedGraphCore(nn.Module):
    """Shared local update dynamics, answer readout, and learned completion head."""

    def __init__(self, input_dim: int, hidden_dim: int, leak: float = 0.65):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.leak = leak
        self.input_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh())
        self.cell = nn.GRUCell(hidden_dim * 2 + input_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.answer_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 2)
        )
        self.halt_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1)
        )

    def initial_state(self, x: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        return self.input_proj(x) * node_mask.unsqueeze(-1)

    def update_selected(
        self,
        h_sel: torch.Tensor,
        x_sel: torch.Tensor,
        msg_in: torch.Tensor,
        msg_out: torch.Tensor,
    ) -> torch.Tensor:
        b, k, d = h_sel.shape
        cell_in = torch.cat([msg_in, msg_out, x_sel], dim=-1)
        cand = self.cell(cell_in.reshape(b * k, -1), h_sel.reshape(b * k, d))
        cand = self.norm(cand).reshape(b, k, d)
        return (1.0 - self.leak) * h_sel + self.leak * cand

    @staticmethod
    def _gather(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        b, _, d = h.shape
        return h.gather(1, idx[:, None, None].expand(b, 1, d)).squeeze(1)

    def readout(
        self,
        h: torch.Tensor,
        source: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        source_h = self._gather(h, source)
        target_h = self._gather(h, target)
        masked = h.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        max_h = masked.max(dim=1).values
        max_h = torch.nan_to_num(max_h, neginf=0.0)
        logits = self.answer_head(target_h)
        halt_logit = self.halt_head(
            torch.cat([source_h, target_h, max_h], dim=-1)
        ).squeeze(-1)
        return logits, halt_logit


class LearnedScheduler(nn.Module):
    """Scores *where* to spend the next local update."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        sched_in = hidden_dim * 3 + input_dim + 1
        self.net = nn.Sequential(
            nn.Linear(sched_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
            nn.GELU(),
            nn.Linear(max(16, hidden_dim // 2), 1),
        )

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        msg_in: torch.Tensor,
        msg_out: torch.Tensor,
        event_priority: torch.Tensor,
    ) -> torch.Tensor:
        inp = torch.cat([h, msg_in, msg_out, x, event_priority.unsqueeze(-1)], dim=-1)
        return self.net(inp).squeeze(-1)


def graph_messages(
    adj: torch.Tensor, h: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    msg_in = torch.einsum("bij,bid->bjd", adj, h)
    msg_out = torch.einsum("bij,bjd->bid", adj, h)
    return msg_in, msg_out


def _append_trace(
    logits_seq: List[torch.Tensor],
    halt_seq: List[torch.Tensor],
    logits: torch.Tensor,
    halt_logit: torch.Tensor,
) -> None:
    logits_seq.append(logits)
    halt_seq.append(halt_logit)


class FixedDenseGNN(nn.Module):
    """Fixed-depth baseline, but with the same core/readout parameterization."""

    def __init__(self, input_dim: int, hidden_dim: int, steps: int, leak: float = 0.65):
        super().__init__()
        self.steps = steps
        self.core = SharedGraphCore(input_dim, hidden_dim, leak)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        max_steps_override: Optional[int] = None,
        return_aux: bool = False,
        return_trace: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x, mask = batch["x"], batch["node_mask"]
        adj = batch["adj"].float()
        source, target = batch["source"], batch["target"]
        h = self.core.initial_state(x, mask)
        steps = self.steps
        valid_counts = mask.sum(dim=1).float()
        logits_seq: List[torch.Tensor] = []
        halt_seq: List[torch.Tensor] = []
        delta_trace: List[torch.Tensor] = []

        for _ in range(steps):
            msg_in, msg_out = graph_messages(adj, h)
            new_h = self.core.update_selected(h, x, msg_in, msg_out)
            new_h = torch.where(mask.unsqueeze(-1), new_h, h)
            if return_trace:
                delta_trace.append((new_h - h).norm(dim=-1).mean(dim=1).detach())
            h = new_h
            if return_aux:
                lg, hl = self.core.readout(h, source, target, mask)
                _append_trace(logits_seq, halt_seq, lg, hl)

        logits, halt_logit = self.core.readout(h, source, target, mask)
        diag = {
            "logical_updates": valid_counts * float(steps),
            "steps_used": torch.full_like(valid_counts, float(steps)),
            "valid_nodes": valid_counts,
            "halt_probability": torch.sigmoid(halt_logit),
        }
        if return_aux:
            diag["step_logits"] = torch.stack(logits_seq, dim=1)
            diag["halt_logits"] = torch.stack(halt_seq, dim=1)
        if return_trace:
            diag["delta_trace"] = torch.stack(delta_trace, dim=1)
        return logits, diag


class AdaptiveDenseGNN(nn.Module):
    """Dense recurrent baseline with the same learned completion/halting mechanism."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        max_steps: int,
        leak: float = 0.65,
        halt_threshold: float = 0.90,
        halt_patience: int = 2,
        min_halt_steps: int = 2,
    ) -> None:
        super().__init__()
        self.max_steps = max_steps
        self.halt_threshold = halt_threshold
        self.halt_patience = halt_patience
        self.min_halt_steps = min_halt_steps
        self.core = SharedGraphCore(input_dim, hidden_dim, leak)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        max_steps_override: Optional[int] = None,
        return_aux: bool = False,
        return_trace: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x, mask = batch["x"], batch["node_mask"]
        adj = batch["adj"].float()
        source, target = batch["source"], batch["target"]
        h = self.core.initial_state(x, mask)
        max_steps = self.max_steps if max_steps_override is None else max_steps_override
        valid_counts = mask.sum(dim=1).float()
        live = torch.ones(x.size(0), dtype=torch.bool, device=x.device)
        stable_count = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        logical_updates = torch.zeros(x.size(0), device=x.device)
        steps_used = torch.zeros(x.size(0), device=x.device)
        logits_seq: List[torch.Tensor] = []
        halt_seq: List[torch.Tensor] = []
        live_trace: List[torch.Tensor] = []

        for step in range(max_steps):
            msg_in, msg_out = graph_messages(adj, h)
            proposed = self.core.update_selected(h, x, msg_in, msg_out)
            update_mask = mask & live[:, None]
            h = torch.where(update_mask.unsqueeze(-1), proposed, h)
            logical_updates += valid_counts * live.float()
            steps_used += live.float()

            logits, halt_logit = self.core.readout(h, source, target, mask)
            if return_aux:
                _append_trace(logits_seq, halt_seq, logits, halt_logit)
            if return_trace:
                live_trace.append(live.float().detach())

            # During training we intentionally do NOT halt: the long-horizon auxiliary
            # losses teach stable dynamics beyond the training task depth.
            if not self.training:
                halt_prob = torch.sigmoid(halt_logit)
                ready = (halt_prob >= self.halt_threshold) & (
                    steps_used >= self.min_halt_steps
                )
                stable_count = torch.where(
                    ready, stable_count + 1, torch.zeros_like(stable_count)
                )
                live = live & ~(stable_count >= self.halt_patience)
                if not bool(live.any()):
                    break

        logits, halt_logit = self.core.readout(h, source, target, mask)
        diag = {
            "logical_updates": logical_updates,
            "steps_used": steps_used,
            "valid_nodes": valid_counts,
            "halt_probability": torch.sigmoid(halt_logit),
        }
        if return_aux:
            diag["step_logits"] = torch.stack(logits_seq, dim=1)
            diag["halt_logits"] = torch.stack(halt_seq, dim=1)
        if return_trace:
            diag["live_trace"] = (
                torch.stack(live_trace, dim=1) if live_trace else torch.empty(0)
            )
        return logits, diag


class LearnedEventGNN(nn.Module):
    """Wake neighbors after state changes and route updates with a learned top-k gate.

    A separate completion head can stop inference before the frontier goes quiet.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        top_k: int,
        max_steps: int,
        leak: float = 0.65,
        event_threshold: float = 1e-3,
        event_decay: float = 0.15,
        event_gain: float = 1.0,
        bidirectional_events: bool = True,
        wake_target: bool = False,
        scheduler_temperature: float = 0.7,
        scheduler_event_bias: float = 1.0,
        halt_threshold: float = 0.90,
        halt_patience: int = 2,
        min_halt_steps: int = 2,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.max_steps = max_steps
        self.event_threshold = event_threshold
        self.event_decay = event_decay
        self.event_gain = event_gain
        self.bidirectional_events = bidirectional_events
        self.wake_target = wake_target
        self.scheduler_temperature = scheduler_temperature
        self.scheduler_event_bias = scheduler_event_bias
        self.halt_threshold = halt_threshold
        self.halt_patience = halt_patience
        self.min_halt_steps = min_halt_steps
        self.core = SharedGraphCore(input_dim, hidden_dim, leak)
        self.scheduler = LearnedScheduler(input_dim, hidden_dim)

    def _initial_priority(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        source: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        b, n, _ = x.shape
        priority = torch.zeros(b, n, device=x.device, dtype=x.dtype)
        priority.scatter_(1, source[:, None], 1.0)
        if self.wake_target:
            priority.scatter_add_(
                1, target[:, None], torch.ones(b, 1, device=x.device, dtype=x.dtype)
            )
        return priority * mask

    def _scheduler_gate(
        self, scores: torch.Tensor, candidates: torch.Tensor, live: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Numerically safe straight-through top-k scheduler.

        Rows with no live candidates never enter softmax. This avoids non-finite
        backward behavior seen on CUDA/T4 when a recurrent event frontier dies out.
        """
        b, n = scores.shape
        k = min(self.top_k, n)
        valid = candidates & live[:, None]

        safe_scores = torch.nan_to_num(
            scores, nan=0.0, posinf=30.0, neginf=-30.0
        ).clamp(-30.0, 30.0)
        hard = torch.zeros_like(safe_scores)
        soft = torch.zeros_like(safe_scores)

        has_valid = valid.any(dim=1)
        if bool(has_valid.any()):
            rows = torch.nonzero(has_valid, as_tuple=False).flatten()
            row_valid = valid.index_select(0, rows)
            row_scores = safe_scores.index_select(0, rows)
            row_masked = row_scores.masked_fill(~row_valid, -1e4)

            top_val, idx = torch.topk(row_masked, k=k, dim=1)
            row_hard = torch.zeros_like(row_scores)
            row_hard.scatter_(1, idx, (top_val > -1e3).float())
            hard = hard.index_copy(0, rows, row_hard)

            temp = max(float(self.scheduler_temperature), 1e-3)
            row_soft = torch.softmax(row_masked / temp, dim=1) * row_valid.float()
            row_soft = row_soft / row_soft.sum(dim=1, keepdim=True).clamp_min(1e-8)
            soft = soft.index_copy(0, rows, row_soft)

        soft_gate = (soft * float(k)).clamp(0.0, 1.0)
        gate = hard + soft_gate - soft_gate.detach()
        safe_soft = soft.clamp_min(1e-8)
        entropy = -(safe_soft * safe_soft.log()).sum(dim=1)
        return hard, gate, entropy

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        max_steps_override: Optional[int] = None,
        return_aux: bool = False,
        return_trace: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x, mask = batch["x"], batch["node_mask"]
        adj = batch["adj"].float()
        source, target = batch["source"], batch["target"]
        b, n, _ = x.shape
        d = self.core.hidden_dim
        max_steps = self.max_steps if max_steps_override is None else max_steps_override

        h = self.core.initial_state(x, mask)
        priority = self._initial_priority(x, mask, source, target)
        live = torch.ones(b, dtype=torch.bool, device=x.device)
        stable_count = torch.zeros(b, dtype=torch.long, device=x.device)
        logical_updates = torch.zeros(b, device=x.device)
        steps_used = torch.zeros(b, device=x.device)

        logits_seq: List[torch.Tensor] = []
        halt_seq: List[torch.Tensor] = []
        entropy_seq: List[torch.Tensor] = []
        active_trace: List[torch.Tensor] = []
        priority_trace: List[torch.Tensor] = []
        halt_trace: List[torch.Tensor] = []

        for step in range(max_steps):
            msg_in, msg_out = graph_messages(adj, h)
            learned_scores = self.scheduler(h, x, msg_in, msg_out, priority)
            # Event magnitude is a useful inductive bias, but the scheduler can reorder nodes.
            scores = learned_scores + self.scheduler_event_bias * torch.log(
                priority.clamp_min(1e-8)
            )
            candidates = (priority > self.event_threshold) & mask
            hard, gate, entropy = self._scheduler_gate(scores, candidates, live)

            if self.training:
                # Dense proposal + straight-through sparse gate: training stays differentiable.
                proposed = self.core.update_selected(h, x, msg_in, msg_out)
                new_h = h + gate.unsqueeze(-1) * (proposed - h)
                new_h = torch.where(mask.unsqueeze(-1), new_h, h)
                forward_active = hard.bool()
            else:
                # Sparse state-update path used at inference. Messages/scheduler are still dense V0.1 work.
                k = min(self.top_k, n)
                masked_scores = scores.masked_fill(~(candidates & live[:, None]), -1e9)
                top_val, idx = torch.topk(masked_scores, k=k, dim=1)
                active = top_val > -1e8
                h_sel = h.gather(1, idx[:, :, None].expand(b, k, d))
                x_sel = x.gather(1, idx[:, :, None].expand(b, k, x.size(-1)))
                mi_sel = msg_in.gather(1, idx[:, :, None].expand(b, k, d))
                mo_sel = msg_out.gather(1, idx[:, :, None].expand(b, k, d))
                proposed_sel = self.core.update_selected(h_sel, x_sel, mi_sel, mo_sel)
                new_sel = torch.where(active[:, :, None], proposed_sel, h_sel)
                new_h = h.scatter(1, idx[:, :, None].expand(b, k, d), new_sel)
                forward_active = torch.zeros_like(mask)
                forward_active.scatter_(1, idx, active)

            delta = (new_h - h).norm(dim=-1)
            h = new_h

            # Consume selected priorities and propagate new events from changed nodes.
            priority = priority * self.event_decay
            priority = torch.where(forward_active, torch.zeros_like(priority), priority)
            event_vec = delta.detach() * forward_active.float()
            propagated = torch.bmm(event_vec[:, None, :], adj).squeeze(1)
            if self.bidirectional_events:
                propagated = propagated + torch.bmm(
                    event_vec[:, None, :], adj.transpose(1, 2)
                ).squeeze(1)
            priority = (priority + self.event_gain * propagated) * mask

            used = forward_active.sum(dim=1).float()
            logical_updates += used
            steps_used += live.float()

            logits, halt_logit = self.core.readout(h, source, target, mask)
            if return_aux:
                _append_trace(logits_seq, halt_seq, logits, halt_logit)
                entropy_seq.append(entropy)
            if return_trace:
                active_trace.append(used.detach())
                priority_trace.append(priority.max(dim=1).values.detach())
                halt_trace.append(torch.sigmoid(halt_logit).detach())

            if not self.training:
                halt_prob = torch.sigmoid(halt_logit)
                ready = (halt_prob >= self.halt_threshold) & (
                    steps_used >= self.min_halt_steps
                )
                stable_count = torch.where(
                    ready, stable_count + 1, torch.zeros_like(stable_count)
                )
                quiet = priority.max(dim=1).values <= self.event_threshold
                live = live & ~(quiet | (stable_count >= self.halt_patience))
                if not bool(live.any()):
                    break

        logits, halt_logit = self.core.readout(h, source, target, mask)
        diag = {
            "logical_updates": logical_updates,
            "steps_used": steps_used,
            "valid_nodes": mask.sum(dim=1).float(),
            "halt_probability": torch.sigmoid(halt_logit),
        }
        if return_aux:
            diag["step_logits"] = torch.stack(logits_seq, dim=1)
            diag["halt_logits"] = torch.stack(halt_seq, dim=1)
            diag["scheduler_entropy"] = torch.stack(entropy_seq, dim=1)
        if return_trace:
            diag["active_trace"] = (
                torch.stack(active_trace, dim=1) if active_trace else torch.empty(0)
            )
            diag["priority_trace"] = (
                torch.stack(priority_trace, dim=1) if priority_trace else torch.empty(0)
            )
            diag["halt_trace"] = (
                torch.stack(halt_trace, dim=1) if halt_trace else torch.empty(0)
            )
        return logits, diag


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_training_loss(
    logits: torch.Tensor,
    diag: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    cfg: Config,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    y = batch["label"]
    hops = batch["hops"]
    completion_steps = batch.get("completion_steps", hops)
    final_ce = nn.functional.cross_entropy(logits, y)
    loss = cfg.final_loss_weight * final_ce

    step_logits = diag.get("step_logits")
    halt_logits = diag.get("halt_logits")
    anytime = logits.new_tensor(0.0)
    halt_loss = logits.new_tensor(0.0)
    ent_loss = logits.new_tensor(0.0)

    if step_logits is not None:
        b, t, _ = step_logits.shape
        # Train correctness only once a sample has had enough physical propagation time.
        steps = torch.arange(1, t + 1, device=logits.device)[None, :]
        ready = steps >= completion_steps[:, None]
        flat_ce = nn.functional.cross_entropy(
            step_logits.reshape(b * t, 2),
            y[:, None].expand(b, t).reshape(-1),
            reduction="none",
        ).reshape(b, t)
        anytime = (flat_ce * ready.float()).sum() / ready.float().sum().clamp_min(1.0)
        loss = loss + cfg.anytime_loss_weight * anytime

    if halt_logits is not None:
        t = halt_logits.size(1)
        steps = torch.arange(1, t + 1, device=logits.device)[None, :]
        done_target = (
            steps >= (completion_steps[:, None] + cfg.completion_margin)
        ).float()
        halt_loss = nn.functional.binary_cross_entropy_with_logits(
            halt_logits, done_target
        )
        loss = loss + cfg.halt_loss_weight * halt_loss

    if "scheduler_entropy" in diag:
        # Tiny penalty encourages decisive routing without dominating task learning.
        ent_loss = diag["scheduler_entropy"].mean()
        loss = loss + cfg.scheduler_entropy_weight * ent_loss

    return loss, {
        "final_ce": float(final_ce.detach()),
        "anytime_ce": float(anytime.detach()),
        "halt_bce": float(halt_loss.detach()),
        "scheduler_entropy": float(ent_loss.detach()),
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    epochs: int,
    verbose: bool = True,
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    model = model.to(cfg.device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    history: List[Dict[str, float]] = []
    best_score = -1e9
    best_state = None
    runtime_rng = random.Random(cfg.seed + 991)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = total = correct = 0.0
        loss_parts = {
            "final_ce": 0.0,
            "anytime_ce": 0.0,
            "halt_bce": 0.0,
            "scheduler_entropy": 0.0,
        }

        for batch in train_loader:
            batch = move_batch(batch, cfg.device)
            opt.zero_grad(set_to_none=True)
            if isinstance(model, FixedDenseGNN):
                runtime = None
            else:
                runtime = runtime_rng.randint(cfg.train_min_steps, cfg.train_max_steps)
            logits, diag = model(batch, max_steps_override=runtime, return_aux=True)
            loss, parts = compute_training_loss(logits, diag, batch, cfg)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            n = batch["label"].numel()
            total_loss += loss.item() * n
            total += n
            correct += (logits.argmax(-1) == batch["label"]).sum().item()
            for k in loss_parts:
                loss_parts[k] += parts[k] * n

        val = evaluate(
            model, val_loader, cfg.device, max_steps_override=cfg.test_max_steps
        )
        # Select by accuracy with a very small logical-compute preference.
        score = val["accuracy"] - 1e-5 * val["avg_updates"]
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total, 1),
            "train_accuracy": correct / max(total, 1),
            "val_accuracy": val["accuracy"],
            "val_avg_updates": val["avg_updates"],
            "val_avg_steps": val["avg_steps"],
            **{k: v / max(total, 1) for k, v in loss_parts.items()},
        }
        history.append(row)
        if score > best_score:
            best_score = score
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        if verbose:
            print(
                f"epoch {epoch:02d} | loss {row['train_loss']:.4f} | "
                f"train {row['train_accuracy']:.3f} | val {row['val_accuracy']:.3f} | "
                f"steps {row['val_avg_steps']:.1f} | updates {row['val_avg_updates']:.1f} | "
                f"halt {row['halt_bce']:.3f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    max_steps_override: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    total = correct = 0
    updates = step_sum = node_steps_capacity = 0.0
    pos_total = pos_correct = neg_total = neg_correct = 0
    for batch in loader:
        batch = move_batch(batch, device)
        logits, diag = model(batch, max_steps_override=max_steps_override)
        pred = logits.argmax(dim=-1)
        y = batch["label"]
        total += y.numel()
        correct += (pred == y).sum().item()
        updates += diag["logical_updates"].sum().item()
        step_sum += diag["steps_used"].sum().item()
        node_steps_capacity += (
            (diag["valid_nodes"] * diag["steps_used"].clamp_min(1)).sum().item()
        )

        pos = y == 1
        neg = ~pos
        pos_total += pos.sum().item()
        neg_total += neg.sum().item()
        pos_correct += ((pred == y) & pos).sum().item()
        neg_correct += ((pred == y) & neg).sum().item()

    return {
        "accuracy": correct / max(total, 1),
        "positive_accuracy": pos_correct / max(pos_total, 1),
        "negative_accuracy": neg_correct / max(neg_total, 1),
        "avg_updates": updates / max(total, 1),
        "avg_steps": step_sum / max(total, 1),
        "active_fraction": updates / max(node_steps_capacity, 1e-9),
    }


@torch.no_grad()
def benchmark_latency(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    max_steps_override: Optional[int] = None,
    max_batches: int = 20,
    warmup_batches: int = 3,
) -> Dict[str, float]:
    model.eval()
    batches = []
    for i, batch in enumerate(loader):
        if i >= max_batches + warmup_batches:
            break
        batches.append(move_batch(batch, device))
    for batch in batches[:warmup_batches]:
        model(batch, max_steps_override=max_steps_override)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    examples = 0
    t0 = time.perf_counter()
    for batch in batches[warmup_batches:]:
        model(batch, max_steps_override=max_steps_override)
        examples += batch["label"].numel()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "seconds": elapsed,
        "examples": float(examples),
        "ms_per_example": 1000.0 * elapsed / max(examples, 1),
    }


def make_loader(
    dataset: Dataset, batch_size: int, shuffle: bool, device: str
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.startswith("cuda"),
    )


def make_default_models(cfg: Config) -> Dict[str, nn.Module]:
    return {
        "fixed_8": FixedDenseGNN(3, cfg.hidden_dim, cfg.train_max_hops, cfg.leak),
        "dense_adaptive": AdaptiveDenseGNN(
            3,
            cfg.hidden_dim,
            cfg.train_max_steps,
            cfg.leak,
            cfg.halt_threshold,
            cfg.halt_patience,
            cfg.min_halt_steps,
        ),
        "event_learned": LearnedEventGNN(
            3,
            cfg.hidden_dim,
            cfg.top_k,
            cfg.train_max_steps,
            cfg.leak,
            cfg.event_threshold,
            cfg.event_decay,
            cfg.event_gain,
            cfg.bidirectional_events,
            cfg.wake_target,
            cfg.scheduler_temperature,
            cfg.scheduler_event_bias,
            cfg.halt_threshold,
            cfg.halt_patience,
            cfg.min_halt_steps,
        ),
    }


def make_dataset(
    n_samples: int,
    hop_min: int,
    hop_max: int,
    cfg: Config,
    seed: int,
    exact_hops: Optional[int] = None,
    task: Optional[str] = None,
) -> SyntheticGraphDataset:
    return SyntheticGraphDataset(
        n_samples,
        hop_min,
        hop_max,
        cfg.max_nodes,
        cfg.distractors,
        seed,
        task=task or cfg.task,
        exact_hops=exact_hops,
    )


if __name__ == "__main__":
    # Small CPU exercise of all three models, separate from the benchmark runner.
    cfg = Config(
        hidden_dim=24,
        batch_size=32,
        train_min_steps=8,
        train_max_steps=12,
        test_max_steps=20,
        test_max_hops=16,
        top_k=4,
        device="cpu",
    )
    seed_everything(cfg.seed)
    train_ds = make_dataset(384, 1, cfg.train_max_hops, cfg, cfg.seed)
    val_ds = make_dataset(128, 1, cfg.train_max_hops, cfg, cfg.seed + 1)
    train_loader = make_loader(train_ds, cfg.batch_size, True, cfg.device)
    val_loader = make_loader(val_ds, cfg.batch_size, False, cfg.device)
    for name, model in make_default_models(cfg).items():
        print("\n", name, count_parameters(model))
        model, _ = train_model(model, train_loader, val_loader, cfg, epochs=1)
        print(evaluate(model, val_loader, cfg.device, cfg.test_max_steps))
