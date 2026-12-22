"""Navigation action space: per-step ``[dx, dy, dyaw]`` with quantile normalization.

Each step is the ego-frame displacement from frame ``i`` to ``i + 1``. ``[q01, q99]`` maps to
``[-1, 1]`` per dimension and is clamped; the statistics must come from the training actions
(see ``configs/data.py``), otherwise most targets clamp and the action loss flattens silently.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

RAW_ACTION_DIM = 3


@dataclass
class ActionNormalizer:
    q01: Sequence[float]
    q99: Sequence[float]
    eps: float = 1e-6

    def __post_init__(self) -> None:
        self._lo = torch.tensor(list(self.q01), dtype=torch.float32)
        self._hi = torch.tensor(list(self.q99), dtype=torch.float32)
        if self._lo.shape != (RAW_ACTION_DIM,) or self._hi.shape != (RAW_ACTION_DIM,):
            raise ValueError("q01/q99 must each have 3 values (dx, dy, dyaw)")
        if not bool((self._hi > self._lo).all()):
            raise ValueError("q99 must exceed q01 in every dimension")

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        lo, hi = self._lo.to(action), self._hi.to(action)
        return ((action - lo) / (hi - lo + self.eps) * 2.0 - 1.0).clamp(-1.0, 1.0)

    def encode(self, action: torch.Tensor, max_action_dim: int) -> torch.Tensor:
        """Normalize the three motion axes, then zero-pad the model-only channels."""
        if action.shape[-1] != RAW_ACTION_DIM or max_action_dim < RAW_ACTION_DIM:
            raise ValueError('Compass actions require three motion axes')
        return torch.nn.functional.pad(self.normalize_action(action), (0, max_action_dim - RAW_ACTION_DIM))
