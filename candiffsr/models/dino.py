"""Frozen DINOv3 ConvNeXt-Large backbone wrapper for conditioning and adversarial supervision."""

from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrozenDINOv3ConvNeXt(nn.Module):
    """Frozen DINOv3 ConvNeXt-Large exposing stages 1..3."""

    def __init__(self, repo_path: str, weights_path: str):
        super().__init__()
        repo_path = os.path.abspath(repo_path)
        weights_path = os.path.abspath(weights_path)
        if not os.path.isdir(repo_path):
            raise FileNotFoundError(f"DINOv3 source directory not found: {repo_path}")
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(
                f"DINOv3 ConvNeXt-Large weights not found: {weights_path}. "
                "See preset/models/README.md for download instructions."
            )
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

        from dinov3.hub import backbones

        self.model = backbones.dinov3_convnext_large(pretrained=True, weights=weights_path)
        self.model.requires_grad_(False)
        self.model.eval()

        self.channels = tuple(int(c) for c in self.model.embed_dims[:3])
        if self.channels[2] != 768:
            raise ValueError(f"Expected 768-channel third ConvNeXt stage, got {self.channels}.")

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()
        return self

    def extract_multistage(self, image: torch.Tensor) -> list[torch.Tensor]:
        """Extract stages 1..3 feature maps from an image tensor in [-1, 1] (preserves input gradients)."""
        x = image.float() * 0.5 + 0.5
        x = (x - self.mean) / self.std
        features = []
        for idx in range(3):
            x = self.model.downsample_layers[idx](x)
            x = self.model.stages[idx](x)
            features.append(x)
        return features

    @torch.no_grad()
    def extract_condition_tokens(
        self,
        image: torch.Tensor,
        image_size: int = 256,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract normalized pooled global token [B, 1, 768] and stage-3 patches [B, 256, 768]."""
        x = (image.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        if x.shape[-2:] != (image_size, image_size):
            x = F.interpolate(
                x,
                size=(image_size, image_size),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        x = (x - self.mean) / self.std

        hidden = x
        for idx in range(3):
            hidden = self.model.downsample_layers[idx](hidden)
            hidden = self.model.stages[idx](hidden)

        patches = hidden.flatten(2).transpose(1, 2)
        pooled_global = patches.mean(dim=1, keepdim=True)
        all_tokens = F.layer_norm(torch.cat([pooled_global, patches], dim=1).float(), (patches.shape[-1],))
        return all_tokens[:, :1], all_tokens[:, 1:]
