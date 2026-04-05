"""
Dual-head neural network (policy + value).
Architecture paper McAleer et al. 2018 (Figure 4).

  Input(480) → Linear(4096) → ELU
             → Linear(2048) → ELU
             ├── Value head  : Linear(512) → ELU → Linear(1)
             └── Policy head : Linear(512) → ELU → Linear(12)

Optimizer : RMSProp (as in the paper, not Rprop like the C++ original).
Checkpoints : torch.save in data/*.pt.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from deepcube.cube import STATE_SIZE, N_MOVES


class DeepCubeNet(nn.Module):
    """Dual-head network: returns (value, policy_logits)."""

    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(STATE_SIZE, 4096),
            nn.ELU(),
            nn.Linear(4096, 2048),
            nn.ELU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ELU(),
            nn.Linear(512, 1),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ELU(),
            nn.Linear(512, N_MOVES),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: float tensor of shape (B, 480).
        Returns:
            value:  (B, 1)  — scalar value estimate.
            policy: (B, 12) — raw logits (no softmax).
        """
        h = self.shared(x)
        return self.value_head(h), self.policy_head(h)

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str, device: torch.device | str = "cpu") -> None:
        self.load_state_dict(torch.load(path, map_location=device, weights_only=True))
