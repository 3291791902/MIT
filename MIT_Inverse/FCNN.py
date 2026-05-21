"""Fully connected neural network for MIT inverse conductivity reconstruction."""

from __future__ import annotations

import torch
from torch import nn


class FCNN(nn.Module):
    """Simple MLP mapping sensor-value vectors to flattened conductivity grids."""

    def __init__(self, input_dim: int, output_dim: int, hidden_width: int = 256, hidden_depth: int = 2):
        super().__init__()
        if input_dim < 1:
            raise ValueError("input_dim must be positive")
        if output_dim < 1:
            raise ValueError("output_dim must be positive")
        if hidden_depth < 1:
            raise ValueError("hidden_depth must be at least 1")
        if hidden_width < 1:
            raise ValueError("hidden_width must be positive")

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for _ in range(hidden_depth):
            layers.append(nn.Linear(prev_dim, hidden_width))
            layers.append(nn.ReLU())
            prev_dim = hidden_width
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
