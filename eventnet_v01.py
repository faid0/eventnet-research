# Auto-generated loader for the exact V0.1 source, plus CUDA-safe scheduler patch.
from pathlib import Path
import torch

_parts = sorted((Path(__file__).parent / "eventnet_src").glob("part_*.txt"))
_source = "".join(p.read_text() for p in _parts)
exec(compile(_source, __file__, "exec"), globals(), globals())


def _cuda_safe_scheduler_gate(self, scores, candidates, live):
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


# Patch the implementation loaded from eventnet_src without changing the model API.
LearnedEventGNN._scheduler_gate = _cuda_safe_scheduler_gate
