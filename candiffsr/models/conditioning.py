"""Dual-route visual conditioning interfaces and CVC cosine loss for CanDiffSR."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels: int) -> int:
    count = min(32, int(channels))
    while channels % count:
        count -= 1
    return count


def canonical_visual_consistency_loss(
    student_tokens: torch.Tensor,
    teacher_tokens: torch.Tensor,
) -> torch.Tensor:
    """Patch-wise cosine distance to detached CLR DINOv3 patch tokens."""
    if student_tokens.shape != teacher_tokens.shape or student_tokens.ndim != 3:
        raise ValueError(
            f"Expected matching [B, N, C] tokens, got {tuple(student_tokens.shape)} and {tuple(teacher_tokens.shape)}."
        )
    return (
        1.0
        - F.cosine_similarity(
            student_tokens.float(),
            teacher_tokens.detach().float(),
            dim=-1,
            eps=1e-8,
        )
    ).mean()


class ResidualMLPConditionProjector(nn.Module):
    """Linear visual-token projector with a zero-initialized bounded residual MLP."""

    def __init__(
        self,
        input_dim: int = 768,
        output_dim: int = 1024,
        hidden_dim: int = 256,
        max_residual_scale: float = 0.25,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_residual_scale = float(max_residual_scale)

        self.base = nn.Linear(self.input_dim, self.output_dim)
        self.norm = nn.LayerNorm(self.input_dim)
        self.down = nn.Linear(self.input_dim, self.hidden_dim)
        self.up = nn.Linear(self.hidden_dim, self.output_dim)
        self.delta_norm = nn.LayerNorm(self.output_dim)
        self.alpha = nn.Parameter(torch.tensor(0.0))

        nn.init.normal_(self.up.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.up.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        base = self.base(tokens)
        delta = self.delta_norm(self.up(F.gelu(self.down(self.norm(tokens)))))
        scale = self.max_residual_scale * torch.tanh(self.alpha)
        return base + scale * delta


class SpatialConditionPyramid(nn.Module):
    """Map 2D canonical visual tokens into four zero-initialized UNet down-path residuals."""

    def __init__(
        self,
        token_dim: int = 768,
        hidden_dim: int = 128,
        output_channels: tuple[int, int, int, int] = (320, 640, 1280, 1280),
    ):
        super().__init__()
        self.token_dim = int(token_dim)
        self.hidden_dim = int(hidden_dim)
        self.output_channels = tuple(int(c) for c in output_channels)

        self.input_norm = nn.LayerNorm(self.token_dim)
        self.input_projection = nn.Sequential(
            nn.Conv2d(self.token_dim, self.hidden_dim, kernel_size=1),
            nn.GroupNorm(_group_count(self.hidden_dim), self.hidden_dim),
            nn.GELU(),
        )
        self.output_projections = nn.ModuleList(
            nn.Conv2d(self.hidden_dim, channels, kernel_size=1)
            for channels in self.output_channels
        )
        for projection in self.output_projections:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(
        self,
        patch_tokens: torch.Tensor,
        latent_size: tuple[int, int],
    ) -> list[torch.Tensor]:
        batch, num_tokens, channels = patch_tokens.shape
        grid = math.isqrt(num_tokens)
        if grid * grid != num_tokens or channels != self.token_dim:
            raise ValueError(f"Expected square [B, N, {self.token_dim}] tokens, got {tuple(patch_tokens.shape)}.")

        normalized = self.input_norm(patch_tokens.float())
        token_map = normalized.transpose(1, 2).reshape(batch, self.token_dim, grid, grid)
        hidden = self.input_projection(token_map)

        height, width = int(latent_size[0]), int(latent_size[1])
        sizes = [(max(1, height // (2**level)), max(1, width // (2**level))) for level in range(4)]

        residuals = []
        for size, projection in zip(sizes, self.output_projections):
            feat = hidden
            if feat.shape[-2:] != size:
                feat = F.interpolate(
                    feat,
                    size=size,
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
            residuals.append(projection(feat))
        return residuals
