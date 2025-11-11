from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


@dataclass
class StudentConfig:
    in_dim: int  # latent_dim + clip_text_dim
    out_dim: int  # latent_dim (Δc)
    width: int = 1024
    depth: int = 6
    dropout: float = 0.0


class ManipulationMLP(nn.Module):
    def __init__(self, cfg: StudentConfig):
        super().__init__()
        layers = [nn.Linear(cfg.in_dim, cfg.width), nn.GELU()]
        for _ in range(cfg.depth):
            layers.append(ResidualBlock(cfg.width, cfg.dropout))
        layers.append(nn.LayerNorm(cfg.width))
        layers.append(nn.Linear(cfg.width, cfg.out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_student(latent_dim: int = 512, clip_text_dim: int = 768, width: int = 1024, depth: int = 6) -> ManipulationMLP:
    cfg = StudentConfig(in_dim=latent_dim + clip_text_dim, out_dim=latent_dim, width=width, depth=depth)
    return ManipulationMLP(cfg)




