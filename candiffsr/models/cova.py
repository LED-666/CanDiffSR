"""Symmetric Canonical Observation Visual Adapter (COVA).

Maps frozen DINOv3 patch tokens and calibrated VAE posterior means onto an
aligned 16x16 grid, refines both modalities with independent Local Residual
Blocks, applies latent-guided spatial FiLM modulation, and predicts a
zero-initialized linear residual update anchored to the raw visual patches.
"""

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


class LocalResidualBlock(nn.Module):
    """Depthwise-separable local residual block with GroupNorm and GELU."""

    def __init__(self, channels: int):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mix(x)


class SymmetricCoVA(nn.Module):
    """Latent-guided spatial FiLM visual canonicalizer (final CanDiffSR design)."""

    def __init__(
        self,
        token_dim: int = 768,
        latent_channels: int = 4,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.token_dim = int(token_dim)
        self.latent_channels = int(latent_channels)
        self.hidden_dim = int(hidden_dim)

        # Visual stem: [B, N, 768] -> [B, 128, 16, 16]
        self.token_norm = nn.LayerNorm(self.token_dim)
        self.token_projection = nn.Conv2d(self.token_dim, self.hidden_dim, kernel_size=1)
        self.visual_norm = nn.GroupNorm(_group_count(self.hidden_dim), self.hidden_dim)

        # Latent stem: [B, 4, 64, 64] -> [B, 128, 16, 16]
        self.latent_encoder = nn.Sequential(
            nn.Conv2d(self.latent_channels, self.hidden_dim // 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(_group_count(self.hidden_dim // 2), self.hidden_dim // 2),
            nn.GELU(),
            nn.Conv2d(self.hidden_dim // 2, self.hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(_group_count(self.hidden_dim), self.hidden_dim),
            nn.GELU(),
        )

        # Symmetric, independently parameterized local refinement blocks
        self.visual_refine = LocalResidualBlock(self.hidden_dim)
        self.latent_refine = LocalResidualBlock(self.hidden_dim)

        # Identity-initialized spatial FiLM modulation and zero-initialized linear head
        self.modulation = nn.Conv2d(self.hidden_dim, 2 * self.hidden_dim, kernel_size=1)
        self.output_projection = nn.Conv2d(self.hidden_dim, self.token_dim, kernel_size=1)

        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
        with torch.no_grad():
            self.modulation.bias[: self.hidden_dim].fill_(1.0)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        patch_tokens: torch.Tensor,
        canonical_mean: torch.Tensor,
    ) -> torch.Tensor:
        if patch_tokens.ndim != 3 or canonical_mean.ndim != 4:
            raise ValueError("Expected patch_tokens [B, N, C] and canonical_mean [B, 4, H, W].")
        batch, num_tokens, channels = patch_tokens.shape
        grid = math.isqrt(num_tokens)
        if grid * grid != num_tokens or channels != self.token_dim:
            raise ValueError(
                f"Expected square grid of {self.token_dim}-dim tokens, got {tuple(patch_tokens.shape)}."
            )

        raw = patch_tokens.float()
        visual = self.token_norm(raw).transpose(1, 2).reshape(batch, channels, grid, grid)
        visual = F.gelu(self.visual_norm(self.token_projection(visual)))

        latent = self.latent_encoder(canonical_mean.detach().float())
        if latent.shape[-2:] != (grid, grid):
            raise ValueError(
                f"Latent grid {tuple(latent.shape[-2:])} does not match visual grid ({grid}, {grid}). "
                "Use standard 512x512 pre-upsampled inputs (or enable --allow_pad during inference)."
            )

        hv = self.visual_refine(visual)
        hz = self.latent_refine(latent)

        gamma, beta = self.modulation(hz).chunk(2, dim=1)
        modulated = gamma * hv + beta

        delta = self.output_projection(modulated).flatten(2).transpose(1, 2).contiguous().float()
        return raw + delta
